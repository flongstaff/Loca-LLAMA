"""Task execution runner for the realworld benchmark suite.

Handles single-turn and multi-turn task execution, delegates to the
appropriate scoring tier, and returns structured RealworldTaskResult objects.
"""

from __future__ import annotations

import logging

from loca_llama.llm_client import call_openai_api
from loca_llama.realworld.loader import inject_snippets
from loca_llama.realworld.scoring import score_tier1, score_tier2
from loca_llama.realworld.judge import score_tier3
from loca_llama.realworld.types import RealworldTask, RealworldTaskResult, ScoringTier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scoring dispatcher
# ---------------------------------------------------------------------------

def _score_task(
    response: str,
    task: RealworldTask,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> float:
    """Route to the correct scoring function based on task.scoring_tier.

    Returns a float in [0.0, 1.0].
    """
    if task.scoring_tier == ScoringTier.DETERMINISTIC:
        return score_tier1(response, task)
    if task.scoring_tier == ScoringTier.HEURISTIC:
        return score_tier2(response, task)
    # ScoringTier.LLM_JUDGE
    return score_tier3(response, task, judge_url, judge_model, judge_api_key)


# ---------------------------------------------------------------------------
# Single-turn runner
# ---------------------------------------------------------------------------

def run_single_task(
    task: RealworldTask,
    base_url: str,
    model: str,
    api_key: str | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> RealworldTaskResult:
    """Execute a single-turn task against the LLM and return a scored result.

    Steps:
    1. Inject any code snippets into the task prompt.
    2. Call the LLM via call_openai_api.
    3. Score the response via the appropriate tier.
    4. On any exception, return a zero-scored result with the error message.

    Returns a fully populated RealworldTaskResult.
    """
    task = inject_snippets(task)

    try:
        response_text, tps, ttft_ms, total_ms, _prompt_tokens, _completion_tokens = (
            call_openai_api(
                base_url,
                model,
                task.prompt,
                api_key,
                max_tokens=task.max_tokens,
                system_prompt=task.system_prompt,
            )
        )
        score = _score_task(response_text, task, judge_url, judge_model, judge_api_key)
        return RealworldTaskResult(
            task_name=task.name,
            model=model,
            category=task.category,
            score=score,
            scoring_tier=int(task.scoring_tier),
            speed_tps=tps,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            response=response_text,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Task %r failed: %s", task.name, exc)
        return RealworldTaskResult(
            task_name=task.name,
            model=model,
            category=task.category,
            score=0.0,
            scoring_tier=int(task.scoring_tier),
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Multi-turn runner
# ---------------------------------------------------------------------------

def _build_conversation_prompt(messages: list[dict[str, str]]) -> str:
    """Flatten an accumulated message list into a plain-text prompt.

    Each message is formatted as ``Role: content`` separated by blank lines.
    The caller is expected to have already appended the assistant-turn trigger.
    """
    parts: list[str] = []
    for msg in messages:
        role = msg["role"].capitalize()
        parts.append(f"{role}: {msg['content']}")
    return "\n\n".join(parts)


def _score_turn_checks(
    responses: list[str],
    turn_checks: list[dict],
) -> float:
    """Score a list of LLM responses against turn_checks validation rules.

    Each check specifies a 1-based turn index and ``must_contain_any`` groups.
    Returns the fraction of checks that pass (0.0-1.0).
    """
    if not turn_checks:
        return 1.0

    checks_passed = 0
    for check in turn_checks:
        turn_idx = check.get("turn", 1) - 1  # convert 1-based to 0-based
        if turn_idx < 0 or turn_idx >= len(responses):
            continue
        response_lower = responses[turn_idx].lower()
        must_contain_any: list[list[str]] = check.get("must_contain_any", [])
        check_pass = True
        for group in must_contain_any:
            if not any(term.lower() in response_lower for term in group):
                check_pass = False
                break
        if check_pass:
            checks_passed += 1

    return checks_passed / len(turn_checks)


def run_multi_turn_task(
    task: RealworldTask,
    base_url: str,
    model: str,
    api_key: str | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> RealworldTaskResult:
    """Execute a multi-turn conversational task and return a scored result.

    Iterates through task.turns:
    - "user" turns are accumulated into the conversation history.
    - "assistant" turns trigger an LLM call with the accumulated history.

    Scoring after all turns:
    - Always evaluate turn_checks (keyword presence per turn).
    - If scoring_tier is LLM_JUDGE and a judge_url is configured, blend
      50% turn_check score + 50% judge score on the final assistant response.

    On any exception during a turn, returns a zero-scored result immediately.

    Returns a fully populated RealworldTaskResult.
    """
    task = inject_snippets(task)

    turns = task.turns or []
    messages: list[dict[str, str]] = []
    assistant_responses: list[str] = []
    tps_values: list[float] = []
    ttft_ms_total = 0.0
    total_ms_total = 0.0

    try:
        for turn in turns:
            role = turn.get("role", "user")
            if role == "user":
                messages.append({"role": "user", "content": turn["content"]})
            elif role == "assistant":
                # Build a flat prompt from accumulated messages
                prompt = _build_conversation_prompt(messages)
                response_text, tps, ttft_ms, total_ms, _pt, _ct = call_openai_api(
                    base_url,
                    model,
                    prompt,
                    api_key,
                    max_tokens=task.max_tokens,
                    system_prompt=task.system_prompt,
                )
                assistant_responses.append(response_text)
                tps_values.append(tps)
                ttft_ms_total += ttft_ms
                total_ms_total += total_ms
                # Append the assistant reply to history for subsequent turns
                messages.append({"role": "assistant", "content": response_text})

    except Exception as exc:  # noqa: BLE001
        logger.warning("Multi-turn task %r failed: %s", task.name, exc)
        return RealworldTaskResult(
            task_name=task.name,
            model=model,
            category=task.category,
            score=0.0,
            scoring_tier=int(task.scoring_tier),
            error=str(exc),
        )

    # Score using turn_checks
    turn_checks: list[dict] = task.validation.get("turn_checks", [])
    turn_score = _score_turn_checks(assistant_responses, turn_checks)

    # Optionally blend with LLM judge on the final response
    final_response = assistant_responses[-1] if assistant_responses else ""
    if task.scoring_tier == ScoringTier.LLM_JUDGE and judge_url:
        judge_score = score_tier3(final_response, task, judge_url, judge_model, judge_api_key)
        score = 0.5 * turn_score + 0.5 * judge_score
    else:
        score = turn_score

    avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0.0

    return RealworldTaskResult(
        task_name=task.name,
        model=model,
        category=task.category,
        score=score,
        scoring_tier=int(task.scoring_tier),
        speed_tps=avg_tps,
        ttft_ms=ttft_ms_total,
        total_ms=total_ms_total,
        response=final_response,
    )
