"""LLM-as-judge scoring for the realworld benchmark suite (Tier 3).

Calls an external LLM endpoint to evaluate a model response against a
task rubric.  Falls back to Tier 2 heuristic scoring when no judge
endpoint is configured or when the judge call fails.
"""

from __future__ import annotations

import json
import re
import urllib.request
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loca_llama.realworld.types import RealworldTask

# ---------------------------------------------------------------------------
# Rubric defaults
# ---------------------------------------------------------------------------

_DEFAULT_RUBRIC: dict[str, str] = {
    "accuracy": "Is the information or code factually correct and free of errors?",
    "completeness": "Does the response fully address all parts of the prompt?",
    "coherence": "Is the response well-structured, clear, and easy to follow?",
    "tone_match": "Does the tone and style match the context (e.g. technical, concise)?",
}

_DIMENSIONS: list[str] = list(_DEFAULT_RUBRIC.keys())


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def build_judge_prompt(task: RealworldTask, response: str) -> str:
    """Return the judge prompt for *task* and the model *response*.

    Uses task.rubric when provided, otherwise falls back to _DEFAULT_RUBRIC.
    Asks the judge to emit one score per dimension on a 0-10 scale.
    """
    rubric = task.rubric if task.rubric is not None else _DEFAULT_RUBRIC

    rubric_lines = "\n".join(
        f"- {dim} (0-10): {desc}" for dim, desc in rubric.items()
    )

    scoring_format = "\n".join(f"{dim}: <score>" for dim in rubric)

    return (
        "You are an expert evaluator. Score the following model response "
        "against each rubric dimension on a scale of 0-10.\n\n"
        f"## Task prompt\n{task.prompt}\n\n"
        f"## Model response\n{response}\n\n"
        f"## Rubric dimensions\n{rubric_lines}\n\n"
        "Output ONLY the scores in this exact format (one per line):\n"
        f"{scoring_format}"
    )


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

def parse_judge_response(judge_text: str) -> float:
    """Extract per-dimension scores from *judge_text* and return a 0.0-1.0 score.

    Looks for patterns like ``accuracy: 8`` or ``accuracy: 8/10``.
    Each score is capped at 10.  Returns the average divided by 10.
    If no dimension scores are found, returns 0.0.
    """
    scores: list[float] = []
    for dim in _DIMENSIONS:
        match = re.search(rf"{dim}\s*:\s*(\d+)", judge_text, re.IGNORECASE)
        if match:
            scores.append(min(float(match.group(1)), 10.0))

    if not scores:
        return 0.0

    return sum(scores) / (len(scores) * 10.0)


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------

def _call_judge(
    prompt: str,
    judge_url: str,
    judge_model: str,
    api_key: str | None,
) -> str:
    """POST *prompt* to the judge endpoint and return the assistant message.

    Sends a non-streaming chat completion request.
    Routes to Claude Code CLI when judge_url is 'cli://claude'.
    """
    if judge_url == "cli://claude":
        return _call_claude_code(prompt, judge_model)

    url = f"{judge_url.rstrip('/')}/v1/chat/completions"
    payload = json.dumps({
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    }).encode()

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())

    return data["choices"][0]["message"]["content"]


def _call_claude_code(prompt: str, model: str = "claude-sonnet-4-6") -> str:
    """Call the Claude Code CLI as a judge subprocess.

    Uses the user's existing Claude Code subscription — no API key needed.
    """
    import subprocess

    cmd = [
        "claude",
        "-p", prompt,
        "--output-format", "text",
        "--model", model,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Claude Code CLI failed: {result.stderr[:200]}")

    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Public scorer
# ---------------------------------------------------------------------------

def score_tier3(
    response: str,
    task: RealworldTask,
    judge_url: str | None,
    judge_model: str | None,
    api_key: str | None = None,
) -> float:
    """Score *response* using an LLM judge (Tier 3).

    Falls back to score_tier2 when:
    - judge_url or judge_model is None (no judge configured), or
    - the judge call raises any exception.

    Returns a float in [0.0, 1.0].
    """
    from loca_llama.realworld.scoring import score_tier2  # noqa: PLC0415

    if judge_url is None or judge_model is None:
        return score_tier2(response, task)

    try:
        prompt = build_judge_prompt(task, response)
        judge_text = _call_judge(prompt, judge_url, judge_model, api_key)
        return parse_judge_response(judge_text)
    except Exception:
        return score_tier2(response, task)
