"""Scoring engine for the realworld benchmark suite.

Tier 1 — deterministic: code execution with test harness (runnable tasks)
         or must_contain checks (non-runnable tasks).
Tier 2 — heuristic: keyword gates + weighted structural regex checklist.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loca_llama.realworld.types import RealworldTask


# ---------------------------------------------------------------------------
# Think-tag stripping (for reasoning models that emit <think>…</think>)
# ---------------------------------------------------------------------------

def strip_think_tags(text: str) -> str:
    """Remove <think>…</think> blocks from *text* and return the remainder."""
    return re.sub(r"<think>.*?</think>\n?", "", text, flags=re.DOTALL).strip()


# ---------------------------------------------------------------------------
# Code-block extraction
# ---------------------------------------------------------------------------

def extract_code_block(response: str, language: str) -> str:
    """Return the code inside the first/best fenced block in *response*.

    Priority:
    1. Language-specific fence  ```{language}\\n...\\n```
    2. Generic fence  ```\\n...\\n```
    3. Plain response.strip() when no fences are found.

    When multiple blocks match, the longest one is returned.
    """
    # Language-specific fences first
    lang_pattern = re.compile(
        rf"```{re.escape(language)}\s*\n(.*?)```",
        re.DOTALL | re.IGNORECASE,
    )
    lang_matches = lang_pattern.findall(response)

    if lang_matches:
        return max(lang_matches, key=len).strip()

    # Generic fences (``` with no language tag or a different tag)
    generic_pattern = re.compile(r"```(?:\w+)?\s*\n(.*?)```", re.DOTALL)
    generic_matches = generic_pattern.findall(response)

    if generic_matches:
        return max(generic_matches, key=len).strip()

    return response.strip()


# ---------------------------------------------------------------------------
# Shared must-contain helper
# ---------------------------------------------------------------------------

def _check_must_contain(
    response: str, validation: dict
) -> tuple[float, bool]:
    """Evaluate keyword presence rules from a validation dict.

    Returns (score 0.0-1.0, has_violation).

    Rules applied (in order):
    - ``must_not_contain``: any match → (0.0, True) immediately.
    - ``must_contain``: fraction of items present in response.
    - ``must_contain_any``: list of groups; any match within a group = pass
      for that group; each group counts as one check.

    The final score is the fraction of checks that passed.
    """
    response_lower = response.lower()

    # --- must_not_contain gate ---
    for item in validation.get("must_not_contain", []):
        if item.lower() in response_lower:
            return 0.0, True

    checks_total = 0
    checks_passed = 0

    # --- must_contain ---
    must_contain: list[str] = validation.get("must_contain", [])
    for item in must_contain:
        checks_total += 1
        if item.lower() in response_lower:
            checks_passed += 1

    # --- must_contain_any (list of groups) ---
    must_contain_any: list[list[str]] = validation.get("must_contain_any", [])
    for group in must_contain_any:
        checks_total += 1
        if any(term.lower() in response_lower for term in group):
            checks_passed += 1

    if checks_total == 0:
        return 1.0, False

    return checks_passed / checks_total, False


# ---------------------------------------------------------------------------
# Tier 1 — deterministic scoring
# ---------------------------------------------------------------------------

def score_tier1(response: str, task: RealworldTask) -> float:
    """Score a Tier 1 (deterministic) task response.

    For runnable tasks the model's code is extracted, the task's
    ``test_code`` is appended, and the combined script is executed in the
    sandbox.  For non-runnable tasks we fall back to keyword checks.

    Returns a float in [0.0, 1.0].
    """
    # Lazy import: keeps module importable without sandbox deps at load time
    from loca_llama import code_sandbox  # noqa: PLC0415

    response = strip_think_tags(response)
    validation = task.validation
    is_runnable: bool = validation.get("runnable", False)

    # must_not_contain is always an instant disqualifier
    for item in validation.get("must_not_contain", []):
        if item.lower() in response.lower():
            return 0.0

    contains_score, has_violation = _check_must_contain(response, validation)
    if has_violation:
        return 0.0

    if not is_runnable:
        return contains_score

    # --- runnable path ---
    language: str = validation.get("language", "python")
    code = extract_code_block(response, language)
    test_code: str = validation.get("test_code", "")
    full_code = f"{code}\n\n{test_code}" if test_code else code

    success, stdout, _stderr = code_sandbox.run_code_safe_with_output(
        full_code, timeout=task.timeout_seconds
    )

    if success and "PASS" in stdout:
        return 1.0
    if success:
        return 0.5 * contains_score
    return 0.0


# ---------------------------------------------------------------------------
# Tier 2 — heuristic scoring
# ---------------------------------------------------------------------------

def score_tier2(response: str, task: RealworldTask) -> float:
    """Score a Tier 2 (heuristic) task response.

    Steps:
    1. ``must_not_contain`` gate: any match → 0.0.
    2. ``must_contain`` gate: ALL items must be present; any missing → 0.0.
    3. Weighted ``structural_checks``: each entry has ``pattern`` (regex),
       ``weight`` (float), and ``label`` (str).  Matched weights are summed
       and capped at 1.0.
    4. If no ``structural_checks`` defined and must_contain passed → 1.0.

    Returns a float in [0.0, 1.0].
    """
    response = strip_think_tags(response)
    validation = task.validation

    # Gate 1 — must_not_contain
    for item in validation.get("must_not_contain", []):
        if item.lower() in response.lower():
            return 0.0

    # Gate 2 — must_contain (strict: ALL required)
    must_contain: list[str] = validation.get("must_contain", [])
    response_lower = response.lower()
    for item in must_contain:
        if item.lower() not in response_lower:
            return 0.0

    # Weighted structural checks
    structural_checks: list[dict] = validation.get("structural_checks", [])
    if not structural_checks:
        return 1.0

    total_weight = 0.0
    for check in structural_checks:
        pattern: str = check.get("pattern", "")
        weight: float = float(check.get("weight", 0.0))
        if re.search(pattern, response, re.DOTALL | re.IGNORECASE):
            total_weight += weight

    return min(total_weight, 1.0)
