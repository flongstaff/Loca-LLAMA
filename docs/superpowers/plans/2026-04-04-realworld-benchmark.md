# Realworld Benchmark Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a 60-scenario real-world benchmark suite across 8 categories with hybrid scoring, contamination detection, and integration into the existing loca-llama unified report pipeline.

**Architecture:** YAML-driven scenario definitions loaded by a registry/runner, scored by a 3-tier engine (code execution, heuristics, optional LLM-judge), persisted as `BenchmarkRecord(type="realworld")`, and rendered as both a standalone HTML report and a section in the unified mega-report.

**Tech Stack:** Python 3.11+ stdlib only (zero new deps). Reuses `code_sandbox.py`, `benchmark_results.py`, `unified_report.py`, `llm_client.py`. PyYAML NOT used — scenarios defined as Python dicts to keep zero-dep.

**Spec:** `docs/superpowers/specs/2026-04-04-realworld-benchmark-design.md`

---

## File Map

### New Files (create)

| File | Responsibility |
|------|---------------|
| `loca_llama/realworld/__init__.py` | Package init, `run_realworld_benchmark()` entry point, category registry |
| `loca_llama/realworld/types.py` | `RealworldTask`, `RealworldTaskResult`, `ScoringTier` dataclasses |
| `loca_llama/realworld/loader.py` | Load scenarios from category modules, inject snippet content |
| `loca_llama/realworld/scoring.py` | 3-tier scoring engine: `score_tier1()`, `score_tier2()`, `score_tier3()` |
| `loca_llama/realworld/judge.py` | LLM-as-judge via OpenRouter, rubric prompt builder, Tier 2 fallback |
| `loca_llama/realworld/runner.py` | Single-turn and multi-turn task execution via `call_openai_api()` |
| `loca_llama/realworld/categories/__init__.py` | Category registry: name → task list mapping |
| `loca_llama/realworld/categories/dev_coding.py` | 12 dev_coding task definitions |
| `loca_llama/realworld/categories/chat_assist.py` | 6 chat_assist task definitions |
| `loca_llama/realworld/categories/reasoning.py` | 8 reasoning task definitions |
| `loca_llama/realworld/categories/sysadmin.py` | 8 sysadmin task definitions |
| `loca_llama/realworld/categories/code_review.py` | 8 code_review task definitions |
| `loca_llama/realworld/categories/data_transform.py` | 6 data_transform task definitions |
| `loca_llama/realworld/categories/game_dev.py` | 6 game_dev task definitions |
| `loca_llama/realworld/categories/contamination.py` | 6 contamination task definitions |
| `loca_llama/realworld/snippets/finance_spending.tsx` | Real code from finance-budget |
| `loca_llama/realworld/snippets/formula_cache.js` | Real code from Formula-Watch |
| `loca_llama/realworld/snippets/scanner_quant.py` | Real code from loca-llama |
| `loca_llama/realworld/snippets/config_utils.ts` | Real code from lenovocompare-ch |
| `loca_llama/realworld/snippets/force_context.tsx` | Real code from starwars-line |
| `loca_llama/realworld/snippets/ansible_packages.yml` | Real code from mac-dev-playbook |
| `loca_llama/realworld/realworld_report.py` | Standalone HTML report: heatmap, radar, contamination panel |
| `tests/test_realworld/__init__.py` | Test package init |
| `tests/test_realworld/test_types.py` | Tests for dataclasses |
| `tests/test_realworld/test_scoring.py` | Tests for all 3 scoring tiers |
| `tests/test_realworld/test_loader.py` | Tests for scenario loading + snippet injection |
| `tests/test_realworld/test_runner.py` | Tests for task execution (mocked API) |
| `tests/test_realworld/test_integration.py` | End-to-end: mock model → score → BenchmarkRecord |

### Modified Files

| File | Change |
|------|--------|
| `loca_llama/types.py:8` | Add `"realworld"` to `BenchmarkType` Literal |
| `loca_llama/unified_report.py:32-49` | Add `realworld_data` field to `ModelScorecard` |
| `loca_llama/unified_report.py:52-137` | Handle `"realworld"` type in `load_scorecards()` |
| `loca_llama/unified_report.py:140-198` | Add `"realworld": 20` to weights, rebalance others |
| `loca_llama/cli.py:251-280` | Add `realworld` subcommand with `--category`, `--judge`, `--compare-evals`, `--list` flags |

---

## Task 1: Data Types

**Files:**
- Create: `loca_llama/realworld/__init__.py`
- Create: `loca_llama/realworld/types.py`
- Test: `tests/test_realworld/__init__.py`
- Test: `tests/test_realworld/test_types.py`

- [ ] **Step 1: Create test package and write failing tests**

```python
# tests/test_realworld/__init__.py
# (empty)
```

```python
# tests/test_realworld/test_types.py
"""Tests for realworld benchmark data types."""

from loca_llama.realworld.types import (
    RealworldTask,
    RealworldTaskResult,
    ScoringTier,
    CATEGORY_WEIGHTS,
)


class TestScoringTier:
    def test_tier_values(self) -> None:
        assert ScoringTier.DETERMINISTIC == 1
        assert ScoringTier.HEURISTIC == 2
        assert ScoringTier.LLM_JUDGE == 3


class TestRealworldTask:
    def test_single_turn_task(self) -> None:
        task = RealworldTask(
            name="test-task",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write a function that adds two numbers.",
            validation={"must_contain": ["def add"], "runnable": True, "test_code": "print('PASS')"},
            max_tokens=1024,
            timeout_seconds=30,
        )
        assert task.name == "test-task"
        assert task.category == "dev_coding"
        assert task.is_multi_turn is False

    def test_multi_turn_task(self) -> None:
        task = RealworldTask(
            name="multi-turn",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="",
            validation={},
            max_tokens=1024,
            timeout_seconds=60,
            turns=[
                {"role": "user", "content": "Help me debug"},
                {"role": "assistant", "expect": "ask_clarifying"},
                {"role": "user", "content": "Here is the error"},
                {"role": "assistant", "expect": "diagnose"},
            ],
        )
        assert task.is_multi_turn is True
        assert len(task.turns) == 4

    def test_snippet_file_field(self) -> None:
        task = RealworldTask(
            name="snippet-task",
            category="code_review",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Review this code:\n{snippet}",
            validation={"must_contain": ["XSS"]},
            max_tokens=1024,
            timeout_seconds=60,
            snippet_file="snippets/formula_cache.js",
        )
        assert task.snippet_file == "snippets/formula_cache.js"
        assert "{snippet}" in task.prompt


class TestRealworldTaskResult:
    def test_default_values(self) -> None:
        result = RealworldTaskResult(
            task_name="test",
            model="qwen-9b",
            category="dev_coding",
        )
        assert result.score == 0.0
        assert result.speed_tps == 0.0
        assert result.error == ""

    def test_is_pass(self) -> None:
        result = RealworldTaskResult(
            task_name="test",
            model="qwen-9b",
            category="dev_coding",
            score=0.85,
        )
        assert result.is_pass is True

    def test_is_not_pass(self) -> None:
        result = RealworldTaskResult(
            task_name="test",
            model="qwen-9b",
            category="dev_coding",
            score=0.5,
        )
        assert result.is_pass is False


class TestCategoryWeights:
    def test_weights_sum_to_100(self) -> None:
        assert sum(CATEGORY_WEIGHTS.values()) == 100

    def test_all_categories_present(self) -> None:
        expected = {
            "dev_coding", "chat_assist", "reasoning", "sysadmin",
            "code_review", "data_transform", "game_dev", "contamination",
        }
        assert set(CATEGORY_WEIGHTS.keys()) == expected
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'loca_llama.realworld'`

- [ ] **Step 3: Create package init**

```python
# loca_llama/realworld/__init__.py
"""Realworld benchmark suite — 60 real-world scenarios across 8 categories."""
```

- [ ] **Step 4: Implement types**

```python
# loca_llama/realworld/types.py
"""Data types for the realworld benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class ScoringTier(IntEnum):
    """Scoring method for a task."""

    DETERMINISTIC = 1  # Code execution + must_contain
    HEURISTIC = 2  # Weighted checklist + syntax validation
    LLM_JUDGE = 3  # LLM evaluates against rubric (falls back to HEURISTIC)


CATEGORY_WEIGHTS: dict[str, int] = {
    "dev_coding": 25,
    "reasoning": 15,
    "code_review": 15,
    "chat_assist": 10,
    "sysadmin": 10,
    "data_transform": 10,
    "contamination": 10,
    "game_dev": 5,
}

PASS_THRESHOLD: float = 0.7


@dataclass
class RealworldTask:
    """A single realworld benchmark scenario."""

    name: str
    category: str
    difficulty: str  # "easy", "medium", "hard"
    scoring_tier: ScoringTier
    prompt: str
    validation: dict[str, Any]
    max_tokens: int = 1024
    timeout_seconds: int = 60
    snippet_file: str | None = None
    turns: list[dict[str, str]] | None = None
    rubric: dict[str, str] | None = None
    system_prompt: str = "You are a senior software engineer. Be concise and correct."

    @property
    def is_multi_turn(self) -> bool:
        return self.turns is not None and len(self.turns) > 0


@dataclass
class RealworldTaskResult:
    """Result from running a single realworld task."""

    task_name: str
    model: str
    category: str
    score: float = 0.0
    scoring_tier: int = 1
    speed_tps: float = 0.0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    response: str = ""
    error: str = ""

    @property
    def is_pass(self) -> bool:
        return self.score >= PASS_THRESHOLD
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_realworld/test_types.py -v`
Expected: All 8 tests PASS

- [ ] **Step 6: Commit**

```bash
git add loca_llama/realworld/__init__.py loca_llama/realworld/types.py tests/test_realworld/__init__.py tests/test_realworld/test_types.py
git commit -m "feat(realworld): add data types — RealworldTask, RealworldTaskResult, ScoringTier"
```

---

## Task 2: Scoring Engine

**Files:**
- Create: `loca_llama/realworld/scoring.py`
- Test: `tests/test_realworld/test_scoring.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_realworld/test_scoring.py
"""Tests for the 3-tier scoring engine."""

import textwrap

from loca_llama.realworld.scoring import score_tier1, score_tier2, extract_code_block
from loca_llama.realworld.types import RealworldTask, ScoringTier


class TestExtractCodeBlock:
    def test_extract_python_fenced(self) -> None:
        response = "Here's the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        assert extract_code_block(response, "python") == "def add(a, b):\n    return a + b"

    def test_extract_generic_fenced(self) -> None:
        response = "```\ndef add(a, b):\n    return a + b\n```"
        assert extract_code_block(response, "python") == "def add(a, b):\n    return a + b"

    def test_no_fences_returns_full(self) -> None:
        response = "def add(a, b):\n    return a + b"
        assert extract_code_block(response, "python") == response

    def test_multiple_blocks_returns_longest(self) -> None:
        response = "```python\nx = 1\n```\n```python\ndef add(a, b):\n    return a + b\n```"
        assert "def add" in extract_code_block(response, "python")


class TestScoreTier1:
    def test_runnable_pass(self) -> None:
        task = RealworldTask(
            name="add-test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write add(a, b)",
            validation={
                "must_contain": ["def add"],
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    assert add(2, 3) == 5
                    assert add(0, 0) == 0
                    assert add(-1, 1) == 0
                    print("PASS")
                """),
            },
        )
        response = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
        score = score_tier1(response, task)
        assert score == 1.0

    def test_runnable_fail(self) -> None:
        task = RealworldTask(
            name="add-test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write add(a, b)",
            validation={
                "must_contain": ["def add"],
                "runnable": True,
                "test_code": "assert add(2, 3) == 5\nprint('PASS')",
            },
        )
        response = "```python\ndef add(a, b):\n    return a * b\n```"
        score = score_tier1(response, task)
        assert score == 0.0

    def test_contains_only(self) -> None:
        task = RealworldTask(
            name="react-fix",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Fix the filter",
            validation={
                "must_contain": ["=== filterType", "filter"],
                "must_not_contain": ["= filterType"],
                "runnable": False,
            },
        )
        response = 'Change the line to `.filter((t) => !filterType || t.type === filterType)`'
        score = score_tier1(response, task)
        assert score == 1.0

    def test_contains_partial(self) -> None:
        task = RealworldTask(
            name="react-fix",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Fix the filter",
            validation={
                "must_contain": ["=== filterType", "filter", "useState"],
                "runnable": False,
            },
        )
        response = "Use `.filter((t) => t.type === filterType)`"
        score = score_tier1(response, task)
        # 2 out of 3 must_contain matched
        assert 0.5 <= score <= 0.75

    def test_must_not_contain_penalty(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write code",
            validation={
                "must_contain": ["def foo"],
                "must_not_contain": ["import os"],
                "runnable": False,
            },
        )
        response = "import os\ndef foo(): pass"
        score = score_tier1(response, task)
        assert score == 0.0


class TestScoreTier2:
    def test_weighted_checklist(self) -> None:
        task = RealworldTask(
            name="xss-review",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Review this code for security issues",
            validation={
                "structural_checks": [
                    {"pattern": "XSS|cross.site|sanitiz", "weight": 0.4, "label": "found_issue"},
                    {"pattern": "escap|encod|purif", "weight": 0.3, "label": "suggested_fix"},
                    {"pattern": "user.input|untrusted", "weight": 0.3, "label": "explained_why"},
                ],
            },
        )
        response = "This has an XSS vulnerability. User input is rendered unsanitized. Use DOMPurify to escape content."
        score = score_tier2(response, task)
        assert score == 1.0

    def test_partial_checklist(self) -> None:
        task = RealworldTask(
            name="xss-review",
            category="code_review",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Review this code",
            validation={
                "structural_checks": [
                    {"pattern": "XSS|cross.site", "weight": 0.4, "label": "found_issue"},
                    {"pattern": "escap|encod", "weight": 0.3, "label": "suggested_fix"},
                    {"pattern": "user.input|untrusted", "weight": 0.3, "label": "explained_why"},
                ],
            },
        )
        response = "There's an XSS issue here."
        score = score_tier2(response, task)
        assert 0.35 <= score <= 0.45  # Only found_issue matched (0.4)

    def test_must_contain_with_checklist(self) -> None:
        task = RealworldTask(
            name="test",
            category="sysadmin",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Write a bash script",
            validation={
                "must_contain": ["#!/bin/bash"],
                "structural_checks": [
                    {"pattern": "jq|python.*json", "weight": 0.5, "label": "json_output"},
                    {"pattern": "sort|head|tail", "weight": 0.5, "label": "data_processing"},
                ],
            },
        )
        response = "#!/bin/bash\ncat log | sort | head -10 | jq ."
        score = score_tier2(response, task)
        assert score == 1.0

    def test_must_contain_fail_zeros_score(self) -> None:
        task = RealworldTask(
            name="test",
            category="sysadmin",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Write a bash script",
            validation={
                "must_contain": ["#!/bin/bash"],
                "structural_checks": [
                    {"pattern": "jq", "weight": 1.0, "label": "json"},
                ],
            },
        )
        response = "Here's a Python script:\nimport json\njq is great"
        score = score_tier2(response, task)
        assert score == 0.0  # missing shebang → must_contain fails → 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_scoring.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement scoring engine**

```python
# loca_llama/realworld/scoring.py
"""3-tier scoring engine for realworld benchmarks."""

from __future__ import annotations

import re
from typing import Any

from loca_llama.realworld.types import RealworldTask


def extract_code_block(response: str, language: str) -> str:
    """Extract code from fenced blocks, preferring the longest match."""
    # Try language-specific fences first, then generic
    patterns = [
        rf"```{language}\s*\n(.*?)```",
        r"```\s*\n(.*?)```",
    ]
    blocks: list[str] = []
    for pat in patterns:
        blocks.extend(re.findall(pat, response, re.DOTALL))
    if blocks:
        return max(blocks, key=len).strip()
    return response.strip()


def _check_must_contain(response: str, validation: dict[str, Any]) -> tuple[float, bool]:
    """Check must_contain / must_not_contain / must_contain_any.

    Returns (score 0.0-1.0, has_must_not_violation).
    """
    lower = response.lower()

    # must_not_contain: any match → violation
    for bad in validation.get("must_not_contain", []):
        if bad.lower() in lower:
            return 0.0, True

    # must_contain: fraction matched
    must = validation.get("must_contain", [])
    must_any = validation.get("must_contain_any", [])

    total_checks = len(must) + len(must_any)
    if total_checks == 0:
        return 1.0, False

    passed = 0
    for required in must:
        if required.lower() in lower:
            passed += 1
    for group in must_any:
        if any(alt.lower() in lower for alt in group):
            passed += 1

    return passed / total_checks, False


def score_tier1(response: str, task: RealworldTask) -> float:
    """Tier 1: Deterministic scoring via code execution + must_contain."""
    validation = task.validation

    # Check must_not_contain first (instant zero)
    contains_score, violation = _check_must_contain(response, validation)
    if violation:
        return 0.0

    # If runnable, execute code
    if validation.get("runnable", False):
        from loca_llama.code_sandbox import run_code_safe_with_output

        code = extract_code_block(response, "python")
        test_code = validation.get("test_code", "")
        full_code = f"{code}\n\n{test_code}"

        timeout = task.timeout_seconds
        success, stdout, _stderr = run_code_safe_with_output(full_code, timeout=timeout)

        if success and "PASS" in stdout:
            return 1.0
        # Partial credit: code ran but test failed
        if success:
            return 0.5 * contains_score
        return 0.0

    # Non-runnable: contains_score only
    return contains_score


def score_tier2(response: str, task: RealworldTask) -> float:
    """Tier 2: Heuristic scoring via weighted checklist + structural validation."""
    validation = task.validation

    # must_contain is a gate: if it fails, score is 0
    must = validation.get("must_contain", [])
    if must:
        lower = response.lower()
        for required in must:
            if required.lower() not in lower:
                return 0.0

    # must_not_contain: any match → 0
    for bad in validation.get("must_not_contain", []):
        if bad.lower() in response.lower():
            return 0.0

    # Weighted structural checks
    checks = validation.get("structural_checks", [])
    if not checks:
        return 1.0  # No checks defined, must_contain passed

    total_score = 0.0
    for check in checks:
        pattern = check["pattern"]
        weight = check["weight"]
        if re.search(pattern, response, re.IGNORECASE):
            total_score += weight

    return min(total_score, 1.0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_realworld/test_scoring.py -v`
Expected: All 12 tests PASS

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/scoring.py tests/test_realworld/test_scoring.py
git commit -m "feat(realworld): add 3-tier scoring engine with code execution and heuristic checklist"
```

---

## Task 3: LLM Judge (Tier 3)

**Files:**
- Create: `loca_llama/realworld/judge.py`
- Test: `tests/test_realworld/test_judge.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_realworld/test_judge.py
"""Tests for the LLM-as-judge scoring (Tier 3)."""

from unittest.mock import patch

from loca_llama.realworld.judge import (
    build_judge_prompt,
    parse_judge_response,
    score_tier3,
)
from loca_llama.realworld.types import RealworldTask, ScoringTier


class TestBuildJudgePrompt:
    def test_includes_rubric_dimensions(self) -> None:
        task = RealworldTask(
            name="test",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="Explain caching to a junior",
            validation={},
            rubric={
                "accuracy": "Correctly describes Redis caching",
                "completeness": "Covers TTL, eviction, fallback",
                "coherence": "Logical flow, no jargon",
                "tone_match": "Approachable for junior devs",
            },
        )
        prompt = build_judge_prompt(task, "Redis is a key-value store...")
        assert "accuracy" in prompt
        assert "completeness" in prompt
        assert "0-10" in prompt
        assert "Redis is a key-value store" in prompt

    def test_without_rubric_uses_defaults(self) -> None:
        task = RealworldTask(
            name="test",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="Write an email",
            validation={},
        )
        prompt = build_judge_prompt(task, "Dear client...")
        assert "accuracy" in prompt
        assert "completeness" in prompt


class TestParseJudgeResponse:
    def test_parse_valid_scores(self) -> None:
        judge_text = (
            "accuracy: 8\n"
            "completeness: 7\n"
            "coherence: 9\n"
            "tone_match: 6\n"
        )
        score = parse_judge_response(judge_text)
        assert score == (8 + 7 + 9 + 6) / (4 * 10)  # 0.75

    def test_parse_with_extra_text(self) -> None:
        judge_text = (
            "The response is good.\n"
            "accuracy: 8/10\n"
            "completeness: 6/10\n"
            "coherence: 7/10\n"
            "tone_match: 9/10\n"
            "Overall solid work."
        )
        score = parse_judge_response(judge_text)
        assert score == (8 + 6 + 7 + 9) / 40

    def test_parse_missing_dimensions_returns_zero(self) -> None:
        score = parse_judge_response("This is a terrible response with no scores.")
        assert score == 0.0


class TestScoreTier3:
    def test_falls_back_to_tier2_without_api(self) -> None:
        task = RealworldTask(
            name="test",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="Write an email",
            validation={
                "structural_checks": [
                    {"pattern": "apolog|sorry", "weight": 0.5, "label": "apology"},
                    {"pattern": "timeline|deadline|by \\w+day", "weight": 0.5, "label": "timeline"},
                ],
            },
        )
        response = "I apologize for the delay. We expect delivery by Friday."
        score = score_tier3(response, task, judge_url=None, judge_model=None)
        assert score == 1.0  # Falls back to tier2 heuristic
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_judge.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement judge module**

```python
# loca_llama/realworld/judge.py
"""LLM-as-judge scoring (Tier 3) with Tier 2 fallback."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any

from loca_llama.realworld.scoring import score_tier2
from loca_llama.realworld.types import RealworldTask

_DEFAULT_RUBRIC = {
    "accuracy": "Is the response factually correct and technically sound?",
    "completeness": "Does it cover all requirements from the prompt?",
    "coherence": "Is it well-structured and logically organized?",
    "tone_match": "Does it match the requested tone and audience level?",
}

_DIMENSIONS = ["accuracy", "completeness", "coherence", "tone_match"]


def build_judge_prompt(task: RealworldTask, response: str) -> str:
    """Build the evaluation prompt for the judge model."""
    rubric = task.rubric or _DEFAULT_RUBRIC
    rubric_lines = "\n".join(
        f"- **{dim}** (0-10): {rubric.get(dim, _DEFAULT_RUBRIC.get(dim, 'Rate quality'))}"
        for dim in _DIMENSIONS
    )

    return (
        "You are an expert evaluator. Score the following response on each dimension.\n\n"
        f"## Original Task\n{task.prompt}\n\n"
        f"## Response to Evaluate\n{response}\n\n"
        f"## Rubric\n{rubric_lines}\n\n"
        "## Instructions\n"
        "Score each dimension from 0-10. Output EXACTLY in this format, one per line:\n"
        "accuracy: N\n"
        "completeness: N\n"
        "coherence: N\n"
        "tone_match: N\n"
    )


def parse_judge_response(judge_text: str) -> float:
    """Parse dimension scores from judge response, return 0.0-1.0 average."""
    scores: list[int] = []
    for dim in _DIMENSIONS:
        match = re.search(rf"{dim}\s*:\s*(\d+)", judge_text, re.IGNORECASE)
        if match:
            scores.append(min(int(match.group(1)), 10))
    if not scores:
        return 0.0
    return sum(scores) / (len(_DIMENSIONS) * 10)


def _call_judge(
    prompt: str, judge_url: str, judge_model: str, api_key: str | None = None
) -> str:
    """Call judge model via OpenAI-compatible API."""
    url = f"{judge_url}/v1/chat/completions"
    payload = json.dumps({
        "model": judge_model,
        "messages": [
            {"role": "system", "content": "You are a precise evaluator. Follow the scoring format exactly."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
    }).encode()
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return data["choices"][0]["message"]["content"]


def score_tier3(
    response: str,
    task: RealworldTask,
    judge_url: str | None,
    judge_model: str | None,
    api_key: str | None = None,
) -> float:
    """Score via LLM judge. Falls back to Tier 2 if no judge configured."""
    if not judge_url or not judge_model:
        return score_tier2(response, task)

    try:
        prompt = build_judge_prompt(task, response)
        judge_response = _call_judge(prompt, judge_url, judge_model, api_key)
        return parse_judge_response(judge_response)
    except Exception:
        return score_tier2(response, task)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_realworld/test_judge.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/judge.py tests/test_realworld/test_judge.py
git commit -m "feat(realworld): add LLM-as-judge scoring with Tier 2 fallback"
```

---

## Task 4: Snippet Extraction

**Files:**
- Create: `loca_llama/realworld/snippets/` (6 files)
- Create: `loca_llama/realworld/loader.py`
- Test: `tests/test_realworld/test_loader.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_realworld/test_loader.py
"""Tests for scenario loading and snippet injection."""

from pathlib import Path

from loca_llama.realworld.loader import (
    load_snippet,
    inject_snippets,
    load_category_tasks,
    load_all_tasks,
)
from loca_llama.realworld.types import RealworldTask


SNIPPETS_DIR = Path(__file__).resolve().parent.parent.parent / "loca_llama" / "realworld" / "snippets"


class TestLoadSnippet:
    def test_load_existing_snippet(self) -> None:
        content = load_snippet("snippets/scanner_quant.py")
        assert "QUANT_PATTERN" in content
        assert len(content) > 100

    def test_load_missing_snippet_raises(self) -> None:
        try:
            load_snippet("snippets/nonexistent.py")
            assert False, "Should have raised FileNotFoundError"
        except FileNotFoundError:
            pass


class TestInjectSnippets:
    def test_replaces_placeholder(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=1,
            prompt="Review this:\n{snippet}",
            validation={},
            snippet_file="snippets/scanner_quant.py",
        )
        injected = inject_snippets(task)
        assert "{snippet}" not in injected.prompt
        assert "QUANT_PATTERN" in injected.prompt

    def test_no_snippet_unchanged(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=1,
            prompt="Write a function",
            validation={},
        )
        injected = inject_snippets(task)
        assert injected.prompt == "Write a function"


class TestLoadCategoryTasks:
    def test_load_dev_coding(self) -> None:
        tasks = load_category_tasks("dev_coding")
        assert len(tasks) == 12
        assert all(isinstance(t, RealworldTask) for t in tasks)
        assert all(t.category == "dev_coding" for t in tasks)

    def test_load_invalid_category_raises(self) -> None:
        try:
            load_category_tasks("nonexistent_category")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestLoadAllTasks:
    def test_load_all_60(self) -> None:
        tasks = load_all_tasks()
        assert len(tasks) == 60

    def test_all_categories_present(self) -> None:
        tasks = load_all_tasks()
        categories = {t.category for t in tasks}
        expected = {
            "dev_coding", "chat_assist", "reasoning", "sysadmin",
            "code_review", "data_transform", "game_dev", "contamination",
        }
        assert categories == expected
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_loader.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Extract real snippets from ~/Developer projects**

Copy real code snippets (with minimal edits for self-containment) from the user's projects into `loca_llama/realworld/snippets/`. Each snippet should be the actual code, not a summary.

Source files to extract from:
- `~/Developer/finance-budget/app/spending/page.tsx` → `snippets/finance_spending.tsx` (lines 40-100, the state + filter chain)
- `~/Developer/Formula-Watch/backend/src/services/cache.service.js` → `snippets/formula_cache.js` (full CacheManager class)
- `~/Developer/loca-llama/loca_llama/scanner.py` → `snippets/scanner_quant.py` (QUANT_PATTERN + detect_quant + FAMILY_PATTERNS)
- `~/Developer/lenovocompare-ch/lib/configUtils.ts` → `snippets/config_utils.ts` (full file)
- `~/Developer/starwars-line/src/context/ForceContext.tsx` → `snippets/force_context.tsx` (full file)
- `~/Developer/mac-dev-playbook/tasks/extra-packages.yml` → `snippets/ansible_packages.yml` (full file)

- [ ] **Step 4: Implement loader**

```python
# loca_llama/realworld/loader.py
"""Load realworld scenarios and inject code snippets."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from loca_llama.realworld.types import RealworldTask

_PACKAGE_DIR = Path(__file__).resolve().parent


def load_snippet(snippet_path: str) -> str:
    """Load a code snippet file relative to the realworld package."""
    full_path = _PACKAGE_DIR / snippet_path
    if not full_path.exists():
        raise FileNotFoundError(f"Snippet not found: {full_path}")
    return full_path.read_text(encoding="utf-8")


def inject_snippets(task: RealworldTask) -> RealworldTask:
    """Replace {snippet} placeholder in task prompt with actual file content."""
    if not task.snippet_file:
        return task
    content = load_snippet(task.snippet_file)
    new_prompt = task.prompt.replace("{snippet}", content)
    return replace(task, prompt=new_prompt)


def load_category_tasks(category: str) -> list[RealworldTask]:
    """Load all tasks for a given category."""
    from loca_llama.realworld.categories import CATEGORY_REGISTRY

    if category not in CATEGORY_REGISTRY:
        raise ValueError(
            f"Unknown category: {category}. "
            f"Available: {', '.join(sorted(CATEGORY_REGISTRY))}"
        )
    return CATEGORY_REGISTRY[category]()


def load_all_tasks() -> list[RealworldTask]:
    """Load all 60 tasks across all categories."""
    from loca_llama.realworld.categories import CATEGORY_REGISTRY

    all_tasks: list[RealworldTask] = []
    for category in sorted(CATEGORY_REGISTRY):
        all_tasks.extend(CATEGORY_REGISTRY[category]())
    return all_tasks
```

- [ ] **Step 5: Create category registry init**

```python
# loca_llama/realworld/categories/__init__.py
"""Category registry — maps category names to task list loaders."""

from __future__ import annotations

from typing import Callable

from loca_llama.realworld.types import RealworldTask


def _lazy_registry() -> dict[str, Callable[[], list[RealworldTask]]]:
    """Build registry with lazy imports to avoid circular deps."""
    from loca_llama.realworld.categories.dev_coding import get_tasks as dev_coding
    from loca_llama.realworld.categories.chat_assist import get_tasks as chat_assist
    from loca_llama.realworld.categories.reasoning import get_tasks as reasoning
    from loca_llama.realworld.categories.sysadmin import get_tasks as sysadmin
    from loca_llama.realworld.categories.code_review import get_tasks as code_review
    from loca_llama.realworld.categories.data_transform import get_tasks as data_transform
    from loca_llama.realworld.categories.game_dev import get_tasks as game_dev
    from loca_llama.realworld.categories.contamination import get_tasks as contamination

    return {
        "dev_coding": dev_coding,
        "chat_assist": chat_assist,
        "reasoning": reasoning,
        "sysadmin": sysadmin,
        "code_review": code_review,
        "data_transform": data_transform,
        "game_dev": game_dev,
        "contamination": contamination,
    }


# Module-level registry (initialized on first access)
_registry: dict[str, Callable[[], list[RealworldTask]]] | None = None


def _get_registry() -> dict[str, Callable[[], list[RealworldTask]]]:
    global _registry
    if _registry is None:
        _registry = _lazy_registry()
    return _registry


# Public API — use this in loader.py
CATEGORY_REGISTRY: dict[str, Callable[[], list[RealworldTask]]] = {}


def __getattr__(name: str):  # type: ignore[no-untyped-def]
    if name == "CATEGORY_REGISTRY":
        return _get_registry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

Note: The `load_category_tasks` and `load_all_tasks` tests will not pass until all 8 category modules exist (Tasks 5-8). Run only `TestLoadSnippet` and `TestInjectSnippets` after this step.

- [ ] **Step 6: Run snippet and inject tests**

Run: `python3 -m pytest tests/test_realworld/test_loader.py::TestLoadSnippet tests/test_realworld/test_loader.py::TestInjectSnippets -v`
Expected: 3 tests PASS (load existing, load missing raises, inject replaces placeholder)

- [ ] **Step 7: Commit**

```bash
git add loca_llama/realworld/loader.py loca_llama/realworld/categories/__init__.py loca_llama/realworld/snippets/
git commit -m "feat(realworld): add snippet extraction and scenario loader"
```

---

## Task 5: Category Modules — dev_coding, chat_assist, reasoning

**Files:**
- Create: `loca_llama/realworld/categories/dev_coding.py`
- Create: `loca_llama/realworld/categories/chat_assist.py`
- Create: `loca_llama/realworld/categories/reasoning.py`

Each category module exports a `get_tasks() -> list[RealworldTask]` function returning fully defined tasks with prompts, validation rules, and test harnesses. All 12 + 6 + 8 = 26 tasks.

- [ ] **Step 1: Implement dev_coding.py (12 tasks)**

Create `loca_llama/realworld/categories/dev_coding.py` with all 12 tasks from the spec. Each task must have:
- Unique `name` matching the spec
- `category="dev_coding"`
- `scoring_tier` (ScoringTier.DETERMINISTIC for all)
- Full `prompt` text (with `{snippet}` placeholder for real-code tasks)
- `snippet_file` for tasks 1-6
- `validation` dict with `must_contain`, `must_not_contain`, and `test_code` for runnable tasks
- `max_tokens` and `timeout_seconds`

Tasks 1-6 use real snippets, tasks 7-12 are synthetic with runnable test harnesses.

Example structure for the file (showing first 2 tasks, all 12 must be complete):

```python
# loca_llama/realworld/categories/dev_coding.py
"""dev_coding category: 12 full-stack development tasks."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all 12 dev_coding tasks."""
    return [
        # --- Task 1: finance-debug-filter (real) ---
        RealworldTask(
            name="finance-debug-filter",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/finance_spending.tsx",
            prompt=textwrap.dedent("""\
                This React component has a bug in the transaction filter chain.
                When `filterType` is set to "income", it still shows all transactions
                instead of filtering to only income transactions.

                Find the bug and provide the corrected filter line.

                ```tsx
                {snippet}
                ```
            """),
            validation={
                "must_contain": ["=== filterType", "filter"],
                "must_not_contain": ["= filterType"],
                "runnable": False,
            },
            max_tokens=1024,
        ),
        # --- Task 2: formula-cache-extend (real) ---
        RealworldTask(
            name="formula-cache-extend",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/formula_cache.js",
            prompt=textwrap.dedent("""\
                Given this CacheManager class, add a new method `getOrSet(key, fetchFn, ttlSeconds)`
                that:
                1. Checks cache first (returns cached value if found)
                2. If not cached, calls fetchFn() to get the value
                3. Stores the result in cache with the given TTL
                4. Returns the value
                5. Must be atomic — if two callers request the same key simultaneously,
                   fetchFn should only be called once.

                Return the complete updated CacheManager class.

                ```javascript
                {snippet}
                ```
            """),
            validation={
                "must_contain": ["getOrSet", "fetchFn", "await"],
                "must_not_contain": [],
                "runnable": False,
                "structural_checks": [
                    {"pattern": "getFromCache|this\\.get", "weight": 0.3, "label": "checks_cache_first"},
                    {"pattern": "setCache|this\\.set", "weight": 0.3, "label": "stores_result"},
                    {"pattern": "Promise|pending|lock|Map", "weight": 0.4, "label": "dedup_concurrent"},
                ],
            },
            max_tokens=2048,
        ),
        # ... Tasks 3-12 follow the same pattern
        # Each with complete prompt, validation, and test_code where runnable
    ]
```

All 12 tasks must be fully defined. For runnable Python tasks (7-12), include complete `test_code` strings that print "PASS" on success.

- [ ] **Step 2: Implement chat_assist.py (6 tasks)**

Create `loca_llama/realworld/categories/chat_assist.py` with all 6 tasks. All use `ScoringTier.LLM_JUDGE` with `rubric` dicts and `validation.structural_checks` for Tier 2 fallback. Task 5 (multi-turn-debug) uses the `turns` field.

- [ ] **Step 3: Implement reasoning.py (8 tasks)**

Create `loca_llama/realworld/categories/reasoning.py` with all 8 tasks. Tasks 1-4 use `ScoringTier.DETERMINISTIC` with verifiable answers. Tasks 5-8 use `ScoringTier.HEURISTIC`.

- [ ] **Step 4: Run loader tests for these 3 categories**

Run: `python3 -m pytest tests/test_realworld/test_loader.py::TestLoadCategoryTasks::test_load_dev_coding -v`
Expected: PASS — 12 tasks loaded

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/categories/dev_coding.py loca_llama/realworld/categories/chat_assist.py loca_llama/realworld/categories/reasoning.py
git commit -m "feat(realworld): add dev_coding (12), chat_assist (6), reasoning (8) scenario definitions"
```

---

## Task 6: Category Modules — sysadmin, code_review, data_transform

**Files:**
- Create: `loca_llama/realworld/categories/sysadmin.py`
- Create: `loca_llama/realworld/categories/code_review.py`
- Create: `loca_llama/realworld/categories/data_transform.py`

- [ ] **Step 1: Implement sysadmin.py (8 tasks)**

All use `ScoringTier.HEURISTIC`. Tasks 1-2 use `snippet_file` for Ansible code. Validation uses `structural_checks` with patterns for required config elements.

- [ ] **Step 2: Implement code_review.py (8 tasks)**

All use `ScoringTier.HEURISTIC`. Each task embeds a code snippet with an injected bug directly in the `prompt` (not via snippet_file, since the bug is injected). Validation checks that the model identifies the issue type, explains it, and suggests a fix.

- [ ] **Step 3: Implement data_transform.py (6 tasks)**

All use `ScoringTier.DETERMINISTIC` with runnable Python test harnesses. Each task includes comprehensive test fixtures in `test_code`.

- [ ] **Step 4: Run category loader tests**

Run: `python3 -m pytest tests/test_realworld/test_loader.py -k "sysadmin or code_review or data_transform" -v`
Expected: Category-specific tests pass

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/categories/sysadmin.py loca_llama/realworld/categories/code_review.py loca_llama/realworld/categories/data_transform.py
git commit -m "feat(realworld): add sysadmin (8), code_review (8), data_transform (6) scenario definitions"
```

---

## Task 7: Category Modules — game_dev, contamination

**Files:**
- Create: `loca_llama/realworld/categories/game_dev.py`
- Create: `loca_llama/realworld/categories/contamination.py`

- [ ] **Step 1: Implement game_dev.py (6 tasks)**

Tasks 1-2 use `ScoringTier.HEURISTIC` for GDScript (structural checks for GDScript syntax). Tasks 3-4 and 6 use `ScoringTier.DETERMINISTIC` with Python test harnesses. Task 5 uses `ScoringTier.HEURISTIC`.

- [ ] **Step 2: Implement contamination.py (6 tasks)**

Each task mirrors a standard benchmark format but with novel content:
- gsm8k-variant: 5 math problems with `test_code` checking numeric answers
- humaneval-variant: 3 function implementations with `test_code`
- arc-variant: 5 multiple-choice with `must_contain` for correct letter
- mmlu-variant: 5 multiple-choice with `must_contain` for correct letter
- ifeval-variant: 3 format-constraint prompts with `structural_checks` counting bullets/words
- hellaswag-variant: 5 sentence completions scored by `structural_checks`

- [ ] **Step 3: Run full loader test — all 60 tasks**

Run: `python3 -m pytest tests/test_realworld/test_loader.py::TestLoadAllTasks -v`
Expected: `test_load_all_60` PASS, `test_all_categories_present` PASS

- [ ] **Step 4: Commit**

```bash
git add loca_llama/realworld/categories/game_dev.py loca_llama/realworld/categories/contamination.py
git commit -m "feat(realworld): add game_dev (6), contamination (6) — all 60 scenarios complete"
```

---

## Task 8: Runner (Task Execution)

**Files:**
- Create: `loca_llama/realworld/runner.py`
- Test: `tests/test_realworld/test_runner.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_realworld/test_runner.py
"""Tests for task execution runner."""

from unittest.mock import patch, MagicMock

from loca_llama.realworld.runner import run_single_task, run_multi_turn_task
from loca_llama.realworld.types import RealworldTask, RealworldTaskResult, ScoringTier


class TestRunSingleTask:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_basic_execution(self, mock_api: MagicMock) -> None:
        mock_api.return_value = (
            "```python\ndef add(a, b):\n    return a + b\n```",
            45.0,   # tps
            150.0,  # ttft_ms
            2200.0, # total_ms
            50,     # prompt_tokens
            30,     # completion_tokens
        )
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write add(a, b)",
            validation={"must_contain": ["def add"], "runnable": False},
        )
        result = run_single_task(
            task=task,
            base_url="http://localhost:8080",
            model="test-model",
        )
        assert isinstance(result, RealworldTaskResult)
        assert result.task_name == "test"
        assert result.model == "test-model"
        assert result.speed_tps == 45.0
        assert result.ttft_ms == 150.0
        assert result.score > 0.0

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_api_error_returns_zero_score(self, mock_api: MagicMock) -> None:
        mock_api.side_effect = Exception("Connection refused")
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write code",
            validation={"must_contain": ["def"]},
        )
        result = run_single_task(
            task=task,
            base_url="http://localhost:8080",
            model="test-model",
        )
        assert result.score == 0.0
        assert "Connection refused" in result.error


class TestRunMultiTurnTask:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_execution(self, mock_api: MagicMock) -> None:
        mock_api.side_effect = [
            ("What error message are you seeing?", 40.0, 100.0, 1500.0, 30, 15),
            ("The issue is that `data` is undefined. Add a null check.", 42.0, 120.0, 2000.0, 80, 25),
        ]
        task = RealworldTask(
            name="multi-turn",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="",
            validation={
                "turn_checks": [
                    {"turn": 1, "must_contain_any": [["error", "message", "what"]]},
                    {"turn": 2, "must_contain_any": [["undefined", "null", "check"]]},
                ],
            },
            turns=[
                {"role": "user", "content": "My app crashes on save"},
                {"role": "assistant", "expect": "ask_clarifying"},
                {"role": "user", "content": "TypeError: Cannot read 'map' of undefined"},
                {"role": "assistant", "expect": "diagnose"},
            ],
        )
        result = run_multi_turn_task(
            task=task,
            base_url="http://localhost:8080",
            model="test-model",
        )
        assert result.score > 0.0
        assert mock_api.call_count == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_runner.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: Implement runner**

```python
# loca_llama/realworld/runner.py
"""Execute realworld benchmark tasks against LLM models."""

from __future__ import annotations

from loca_llama.llm_client import call_openai_api
from loca_llama.realworld.loader import inject_snippets
from loca_llama.realworld.scoring import score_tier1, score_tier2
from loca_llama.realworld.judge import score_tier3
from loca_llama.realworld.types import (
    RealworldTask,
    RealworldTaskResult,
    ScoringTier,
)


def _score_task(
    response: str,
    task: RealworldTask,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> float:
    """Route to the correct scoring tier."""
    if task.scoring_tier == ScoringTier.DETERMINISTIC:
        return score_tier1(response, task)
    elif task.scoring_tier == ScoringTier.HEURISTIC:
        return score_tier2(response, task)
    else:
        return score_tier3(response, task, judge_url, judge_model, judge_api_key)


def run_single_task(
    task: RealworldTask,
    base_url: str,
    model: str,
    api_key: str | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> RealworldTaskResult:
    """Run a single-turn task and return scored result."""
    task = inject_snippets(task)

    try:
        response, tps, ttft_ms, total_ms, _p_tok, _c_tok = call_openai_api(
            base_url=base_url,
            model=model,
            prompt=task.prompt,
            api_key=api_key,
            max_tokens=task.max_tokens,
            system_prompt=task.system_prompt,
        )
    except Exception as e:
        return RealworldTaskResult(
            task_name=task.name,
            model=model,
            category=task.category,
            scoring_tier=task.scoring_tier,
            error=str(e),
        )

    score = _score_task(response, task, judge_url, judge_model, judge_api_key)

    return RealworldTaskResult(
        task_name=task.name,
        model=model,
        category=task.category,
        score=score,
        scoring_tier=task.scoring_tier,
        speed_tps=tps,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        response=response,
    )


def run_multi_turn_task(
    task: RealworldTask,
    base_url: str,
    model: str,
    api_key: str | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> RealworldTaskResult:
    """Run a multi-turn task, collecting assistant responses at each turn."""
    if not task.turns:
        return RealworldTaskResult(
            task_name=task.name, model=model, category=task.category,
            error="No turns defined",
        )

    messages: list[dict[str, str]] = []
    assistant_responses: list[str] = []
    total_tps = 0.0
    total_ttft = 0.0
    total_time = 0.0
    turn_count = 0

    for turn in task.turns:
        if turn["role"] == "user":
            messages.append({"role": "user", "content": turn["content"]})
        elif turn["role"] == "assistant":
            # Model generates a response
            try:
                # Build the full conversation as a single prompt
                conv_prompt = "\n\n".join(
                    f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
                    for m in messages
                )
                conv_prompt += "\n\nAssistant:"

                response, tps, ttft_ms, total_ms, _p, _c = call_openai_api(
                    base_url=base_url,
                    model=model,
                    prompt=conv_prompt,
                    api_key=api_key,
                    max_tokens=task.max_tokens,
                    system_prompt=task.system_prompt,
                )
                messages.append({"role": "assistant", "content": response})
                assistant_responses.append(response)
                total_tps += tps
                total_ttft += ttft_ms
                total_time += total_ms
                turn_count += 1
            except Exception as e:
                return RealworldTaskResult(
                    task_name=task.name, model=model, category=task.category,
                    error=f"Turn {turn_count + 1}: {e}",
                )

    # Score using turn_checks from validation
    turn_checks = task.validation.get("turn_checks", [])
    if turn_checks and assistant_responses:
        passed = 0
        for check in turn_checks:
            turn_idx = check["turn"] - 1
            if turn_idx >= len(assistant_responses):
                continue
            resp = assistant_responses[turn_idx].lower()
            groups = check.get("must_contain_any", [])
            for group in groups:
                if any(alt.lower() in resp for alt in group):
                    passed += 1
                    break
        total_checks = len(turn_checks)
        base_score = passed / total_checks if total_checks > 0 else 0.0
    else:
        base_score = 0.0

    # Optionally enhance with LLM judge
    full_response = "\n\n".join(assistant_responses)
    if task.scoring_tier == ScoringTier.LLM_JUDGE and judge_url:
        judge_score = score_tier3(full_response, task, judge_url, judge_model, judge_api_key)
        final_score = 0.5 * base_score + 0.5 * judge_score
    else:
        final_score = base_score

    avg_tps = total_tps / turn_count if turn_count > 0 else 0.0

    return RealworldTaskResult(
        task_name=task.name,
        model=model,
        category=task.category,
        score=final_score,
        scoring_tier=task.scoring_tier,
        speed_tps=avg_tps,
        ttft_ms=total_ttft / turn_count if turn_count else 0.0,
        total_ms=total_time,
        response=full_response,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_realworld/test_runner.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/runner.py tests/test_realworld/test_runner.py
git commit -m "feat(realworld): add task execution runner with single-turn and multi-turn support"
```

---

## Task 9: Main Entry Point + Result Aggregation

**Files:**
- Modify: `loca_llama/realworld/__init__.py`
- Test: `tests/test_realworld/test_integration.py`

- [ ] **Step 1: Write failing integration tests**

```python
# tests/test_realworld/test_integration.py
"""End-to-end integration tests: mock model → score → BenchmarkRecord."""

from unittest.mock import patch, MagicMock

from loca_llama.realworld import run_realworld_benchmark, results_to_record
from loca_llama.realworld.types import RealworldTaskResult, CATEGORY_WEIGHTS


class TestResultsToRecord:
    def test_aggregation(self) -> None:
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=1.0, speed_tps=40.0),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.5, speed_tps=38.0),
            RealworldTaskResult(task_name="t3", model="m1", category="reasoning", score=0.8, speed_tps=42.0),
        ]
        record = results_to_record(results, runtime_name="omlx")

        assert record.type == "realworld"
        assert record.model == "m1"
        assert record.runtime == "omlx"
        qs = record.quality_scores
        assert qs["total_tasks"] == 3
        assert "by_category" in qs
        assert "dev_coding" in qs["by_category"]
        assert qs["by_category"]["dev_coding"]["total"] == 2
        assert qs["by_category"]["dev_coding"]["avg_score"] == 0.75

    def test_pass_rate_uses_threshold(self) -> None:
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=0.9),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.3),
            RealworldTaskResult(task_name="t3", model="m1", category="dev_coding", score=0.8),
        ]
        record = results_to_record(results, runtime_name="omlx")
        # 2 out of 3 >= 0.7
        assert record.quality_scores["pass_rate"] == 2 / 3


class TestRunRealworldBenchmark:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_runs_specific_category(self, mock_api: MagicMock) -> None:
        mock_api.return_value = ("def add(a, b): return a + b", 40.0, 100.0, 2000.0, 50, 30)
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="test-model",
            categories=["dev_coding"],
            runtime_name="test",
        )
        assert len(results) == 12
        assert all(r.model == "test-model" for r in results)

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_returns_all_60_for_no_filter(self, mock_api: MagicMock) -> None:
        mock_api.return_value = ("response", 40.0, 100.0, 2000.0, 50, 30)
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="test-model",
            runtime_name="test",
        )
        assert len(results) == 60
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_realworld/test_integration.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_realworld_benchmark'`

- [ ] **Step 3: Implement entry point**

```python
# loca_llama/realworld/__init__.py
"""Realworld benchmark suite — 60 real-world scenarios across 8 categories."""

from __future__ import annotations

import time
from typing import Any

from loca_llama.benchmark_results import BenchmarkRecord, save_result, detect_hardware, load_results
from loca_llama.realworld.loader import load_category_tasks, load_all_tasks
from loca_llama.realworld.runner import run_single_task, run_multi_turn_task
from loca_llama.realworld.types import (
    CATEGORY_WEIGHTS,
    PASS_THRESHOLD,
    RealworldTask,
    RealworldTaskResult,
)


def run_realworld_benchmark(
    base_url: str,
    model: str,
    runtime_name: str = "local",
    api_key: str | None = None,
    categories: list[str] | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> list[RealworldTaskResult]:
    """Run realworld benchmark tasks and return scored results."""
    if categories:
        tasks: list[RealworldTask] = []
        for cat in categories:
            tasks.extend(load_category_tasks(cat))
    else:
        tasks = load_all_tasks()

    results: list[RealworldTaskResult] = []
    for task in tasks:
        if task.is_multi_turn:
            result = run_multi_turn_task(
                task=task, base_url=base_url, model=model,
                api_key=api_key, judge_url=judge_url,
                judge_model=judge_model, judge_api_key=judge_api_key,
            )
        else:
            result = run_single_task(
                task=task, base_url=base_url, model=model,
                api_key=api_key, judge_url=judge_url,
                judge_model=judge_model, judge_api_key=judge_api_key,
            )
        results.append(result)

    return results


def _compute_contamination_delta(
    contamination_tasks: list[dict[str, Any]], model: str
) -> dict[str, Any]:
    """Compare contamination variant scores against standard eval scores."""
    # Map variant task names to standard benchmark names
    variant_to_standard = {
        "gsm8k-variant": "gsm8k",
        "humaneval-variant": "humaneval",
        "arc-variant": "arc",
        "mmlu-variant": "mmlu",
        "ifeval-variant": "ifeval",
        "hellaswag-variant": "hellaswag",
    }
    # Load latest eval results for this model
    eval_records = load_results(type_filter="eval", model_filter=model, limit=1)
    standard_scores: dict[str, float] = {}
    if eval_records:
        for bench_name, bench_data in eval_records[0].quality_scores.items():
            if isinstance(bench_data, dict) and "score" in bench_data:
                standard_scores[bench_name.lower()] = bench_data["score"]

    detail: dict[str, dict[str, float]] = {}
    deltas: list[float] = []
    for task_info in contamination_tasks:
        name = task_info["name"]
        variant_score = task_info["score"]
        standard_key = variant_to_standard.get(name, "")
        standard_score = standard_scores.get(standard_key, 0.0)
        delta = variant_score - standard_score if standard_score > 0 else 0.0
        detail[name] = {
            "standard": standard_score,
            "variant": variant_score,
            "delta": delta,
        }
        if standard_score > 0:
            deltas.append(delta)

    avg_delta = sum(deltas) / len(deltas) if deltas else 0.0
    return {"avg_delta": avg_delta, "detail": detail}


def results_to_record(
    results: list[RealworldTaskResult],
    runtime_name: str,
) -> BenchmarkRecord:
    """Aggregate task results into a BenchmarkRecord for persistence."""
    if not results:
        raise ValueError("No results to aggregate")

    model = results[0].model

    # Group by category
    by_category: dict[str, list[RealworldTaskResult]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)

    cat_data: dict[str, dict[str, Any]] = {}
    for cat, cat_results in by_category.items():
        scores = [r.score for r in cat_results]
        cat_data[cat] = {
            "avg_score": sum(scores) / len(scores),
            "pass_count": sum(1 for s in scores if s >= PASS_THRESHOLD),
            "total": len(scores),
            "tasks": [
                {
                    "name": r.task_name,
                    "score": r.score,
                    "scoring_tier": r.scoring_tier,
                    "tps": r.speed_tps,
                    "ttft_ms": r.ttft_ms,
                    "total_ms": r.total_ms,
                    "error": r.error,
                }
                for r in cat_results
            ],
        }

    all_scores = [r.score for r in results]
    pass_count = sum(1 for s in all_scores if s >= PASS_THRESHOLD)
    avg_tps_vals = [r.speed_tps for r in results if r.speed_tps > 0]

    quality_scores: dict[str, Any] = {
        "pass_rate": pass_count / len(results),
        "avg_score": sum(all_scores) / len(all_scores),
        "total_tasks": len(results),
        "by_category": cat_data,
    }

    # Compute contamination delta if contamination category was run
    if "contamination" in cat_data:
        quality_scores["contamination_delta"] = _compute_contamination_delta(
            cat_data["contamination"]["tasks"], model
        )

    return BenchmarkRecord(
        type="realworld",
        model=model,
        runtime=runtime_name,
        hardware=detect_hardware(),
        tokens_per_second=sum(avg_tps_vals) / len(avg_tps_vals) if avg_tps_vals else 0.0,
        quality_scores=quality_scores,
    )
```

- [ ] **Step 4: Run integration tests**

Run: `python3 -m pytest tests/test_realworld/test_integration.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add loca_llama/realworld/__init__.py tests/test_realworld/test_integration.py
git commit -m "feat(realworld): add main entry point and result aggregation"
```

---

## Task 10: Unified Report Integration

**Files:**
- Modify: `loca_llama/types.py:8`
- Modify: `loca_llama/unified_report.py:32-198`

- [ ] **Step 1: Add "realworld" to BenchmarkType**

In `loca_llama/types.py`, change line 8:

```python
# Before:
BenchmarkType = Literal["speed", "quality", "monitor", "eval", "sql", "throughput", "omlx-perf", "omlx-eval"]

# After:
BenchmarkType = Literal["speed", "quality", "monitor", "eval", "sql", "throughput", "omlx-perf", "omlx-eval", "realworld"]
```

- [ ] **Step 2: Add realworld_data to ModelScorecard**

In `loca_llama/unified_report.py`, add after line 47 (`omlx_eval_data`):

```python
    realworld_data: dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 3: Handle "realworld" in load_scorecards()**

In the type-routing section of `load_scorecards()`, add:

```python
elif rec_type == "realworld":
    card.realworld_data = rec.quality_scores
```

- [ ] **Step 4: Rebalance weights in compute_overall_score()**

```python
# Before:
weights = {
    "speed": 20, "quality": 20, "eval": 25, "sql": 20, "throughput": 15,
}

# After:
weights = {
    "speed": 15, "quality": 15, "eval": 20, "sql": 15, "throughput": 10, "realworld": 25,
}
```

Add the realworld scoring block:

```python
if card.realworld_data and "pass_rate" in card.realworld_data:
    scores["realworld"] = card.realworld_data["pass_rate"]
```

- [ ] **Step 5: Run existing unified report tests to verify no regression**

Run: `python3 -m pytest tests/ -k "unified" -v`
Expected: All existing tests PASS

- [ ] **Step 6: Commit**

```bash
git add loca_llama/types.py loca_llama/unified_report.py
git commit -m "feat(realworld): integrate into unified report pipeline with 25% weight"
```

---

## Task 11: CLI Subcommand

**Files:**
- Modify: `loca_llama/cli.py`

- [ ] **Step 1: Add realworld subcommand to argparse**

After the existing benchmark subcommands in `cli.py`, add:

```python
# ── realworld benchmark ──
realworld = sub.add_parser("realworld", help="Run realworld benchmark (60 real-world scenarios)")
realworld.add_argument("--model", help="Model ID (auto-detected if omitted)")
realworld.add_argument("--category", help="Run specific category (comma-separated). Options: dev_coding,chat_assist,reasoning,sysadmin,code_review,data_transform,game_dev,contamination")
realworld.add_argument("--runtime", help="Runtime to use (auto-detected if omitted)")
realworld.add_argument("--judge", action="store_true", help="Enable LLM-as-judge scoring (requires OpenRouter API key)")
realworld.add_argument("--judge-model", default="anthropic/claude-3.5-sonnet", help="Judge model for Tier 3 scoring")
realworld.add_argument("--compare-evals", action="store_true", help="Compute contamination delta against standard eval scores")
realworld.add_argument("--list", action="store_true", dest="list_tasks", help="List available categories and task counts")
```

- [ ] **Step 2: Add handler for realworld subcommand**

In the command dispatch section:

```python
elif args.command == "realworld":
    if args.list_tasks:
        from loca_llama.realworld.loader import load_all_tasks
        from loca_llama.realworld.types import CATEGORY_WEIGHTS
        tasks = load_all_tasks()
        cats: dict[str, int] = {}
        for t in tasks:
            cats[t.category] = cats.get(t.category, 0) + 1
        print(f"\nRealworld Benchmark — {len(tasks)} scenarios\n")
        for cat in sorted(cats):
            print(f"  {cat:20s} {cats[cat]:3d} tasks  (weight: {CATEGORY_WEIGHTS[cat]}%)")
        print(f"\n  {'TOTAL':20s} {len(tasks):3d} tasks")
        return

    from loca_llama.realworld import run_realworld_benchmark, results_to_record
    from loca_llama.benchmark_results import save_result

    categories = args.category.split(",") if args.category else None
    judge_url = "https://openrouter.ai/api" if args.judge else None

    results = run_realworld_benchmark(
        base_url=base_url,
        model=model_name,
        runtime_name=runtime_name,
        api_key=api_key,
        categories=categories,
        judge_url=judge_url,
        judge_model=args.judge_model if args.judge else None,
    )

    record = results_to_record(results, runtime_name)
    path = save_result(record)
    print(f"\nResults saved to {path}")

    # Print summary
    qs = record.quality_scores
    print(f"\n{'='*60}")
    print(f"Realworld Benchmark — {record.model}")
    print(f"{'='*60}")
    print(f"Overall: {qs['avg_score']:.1%} avg | {qs['pass_rate']:.1%} pass rate | {len(results)} tasks")
    print(f"\nBy category:")
    for cat, data in sorted(qs["by_category"].items()):
        print(f"  {cat:20s} {data['avg_score']:.1%} avg  {data['pass_count']}/{data['total']} pass")
```

- [ ] **Step 3: Test CLI list command**

Run: `python3 -m loca_llama.cli realworld --list`
Expected: Prints all 8 categories with task counts summing to 60

- [ ] **Step 4: Commit**

```bash
git add loca_llama/cli.py
git commit -m "feat(realworld): add CLI subcommand with --category, --judge, --list flags"
```

---

## Task 12: Standalone HTML Report

**Files:**
- Create: `loca_llama/realworld/realworld_report.py`

- [ ] **Step 1: Implement report generator**

Create `loca_llama/realworld/realworld_report.py` that generates a self-contained HTML report with:

1. **Heatmap** — Canvas-rendered grid: categories (rows) x models (columns), cells colored green (>0.8) → yellow (0.5) → red (<0.4)
2. **Radar chart** — Canvas-rendered per-model radar showing 8 category axes
3. **Contamination panel** — Table comparing standard eval scores vs realworld variant scores with delta column
4. **Leaderboard** — Sortable table: model, overall score, each category score, pass rate

Follow the same pattern as `loca_llama/unified_report.py`: read results from `~/.loca-llama/results/`, filter for `type="realworld"`, generate self-contained HTML with inline CSS and JavaScript (no external deps).

Function signature:

```python
def generate_realworld_report(
    output_path: Path | None = None,
    models: list[str] | None = None,
) -> Path:
    """Generate standalone HTML report for realworld benchmarks.

    Returns path to the generated HTML file.
    """
```

- [ ] **Step 2: Add report CLI flag**

In `cli.py`, add to the report subcommand:

```python
elif args.report_type == "realworld":
    from loca_llama.realworld.realworld_report import generate_realworld_report
    path = generate_realworld_report()
    print(f"Report generated: {path}")
```

- [ ] **Step 3: Commit**

```bash
git add loca_llama/realworld/realworld_report.py loca_llama/cli.py
git commit -m "feat(realworld): add standalone HTML report with heatmap, radar, and contamination panel"
```

---

## Task 13: Full Test Suite + Dry Run Validation

**Files:**
- All test files
- Create: `tests/test_realworld/test_all_scenarios.py`

- [ ] **Step 1: Write comprehensive scenario validation tests**

```python
# tests/test_realworld/test_all_scenarios.py
"""Validate all 60 scenarios have required fields and consistent structure."""

import re

from loca_llama.realworld.loader import load_all_tasks, load_category_tasks
from loca_llama.realworld.types import RealworldTask, ScoringTier, CATEGORY_WEIGHTS


class TestAllScenariosValid:
    def test_total_count_is_60(self) -> None:
        tasks = load_all_tasks()
        assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"

    def test_all_tasks_have_required_fields(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            assert task.name, f"Task missing name"
            assert task.category in CATEGORY_WEIGHTS, f"Task {task.name} has invalid category {task.category}"
            assert task.difficulty in ("easy", "medium", "hard"), f"Task {task.name} has invalid difficulty {task.difficulty}"
            assert task.scoring_tier in (ScoringTier.DETERMINISTIC, ScoringTier.HEURISTIC, ScoringTier.LLM_JUDGE)
            assert task.max_tokens > 0, f"Task {task.name} has invalid max_tokens"
            assert task.timeout_seconds > 0, f"Task {task.name} has invalid timeout"

    def test_unique_names(self) -> None:
        tasks = load_all_tasks()
        names = [t.name for t in tasks]
        assert len(names) == len(set(names)), f"Duplicate task names: {[n for n in names if names.count(n) > 1]}"

    def test_category_counts_match_spec(self) -> None:
        expected = {
            "dev_coding": 12, "chat_assist": 6, "reasoning": 8,
            "sysadmin": 8, "code_review": 8, "data_transform": 6,
            "game_dev": 6, "contamination": 6,
        }
        for cat, count in expected.items():
            tasks = load_category_tasks(cat)
            assert len(tasks) == count, f"{cat}: expected {count}, got {len(tasks)}"

    def test_runnable_tasks_have_test_code(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            if task.validation.get("runnable", False):
                assert "test_code" in task.validation, f"Task {task.name} is runnable but missing test_code"
                assert len(task.validation["test_code"]) > 10, f"Task {task.name} has empty test_code"

    def test_tier2_tasks_have_structural_checks(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            if task.scoring_tier == ScoringTier.HEURISTIC:
                checks = task.validation.get("structural_checks", [])
                assert len(checks) > 0, f"Task {task.name} is HEURISTIC but has no structural_checks"
                total_weight = sum(c["weight"] for c in checks)
                assert 0.99 <= total_weight <= 1.01, f"Task {task.name} structural_checks weights sum to {total_weight}, not 1.0"

    def test_tier3_tasks_have_rubric_or_fallback(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            if task.scoring_tier == ScoringTier.LLM_JUDGE:
                has_rubric = task.rubric is not None
                has_fallback = len(task.validation.get("structural_checks", [])) > 0 or len(task.validation.get("turn_checks", [])) > 0
                assert has_rubric or has_fallback, f"Task {task.name} is LLM_JUDGE but has no rubric or fallback checks"

    def test_snippet_tasks_have_placeholder(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            if task.snippet_file:
                assert "{snippet}" in task.prompt, f"Task {task.name} has snippet_file but no {{snippet}} in prompt"

    def test_multi_turn_tasks_have_even_turns(self) -> None:
        tasks = load_all_tasks()
        for task in tasks:
            if task.is_multi_turn:
                assert len(task.turns) >= 2, f"Task {task.name} has less than 2 turns"
                # Should alternate user/assistant
                for i, turn in enumerate(task.turns):
                    expected_role = "user" if i % 2 == 0 else "assistant"
                    assert turn["role"] == expected_role, f"Task {task.name} turn {i} should be {expected_role}"
```

- [ ] **Step 2: Run full test suite**

Run: `python3 -m pytest tests/test_realworld/ -v`
Expected: ALL tests PASS

- [ ] **Step 3: Run existing tests to verify no regressions**

Run: `python3 -m pytest tests/ -v --ignore=tests/test_realworld/`
Expected: ALL existing tests PASS

- [ ] **Step 4: Commit**

```bash
git add tests/test_realworld/test_all_scenarios.py
git commit -m "test(realworld): add comprehensive scenario validation suite — all 60 tasks verified"
```

---

## Summary

| Task | Description | Files | Tests |
|------|------------|-------|-------|
| 1 | Data types | types.py, __init__.py | 8 tests |
| 2 | Scoring engine (Tier 1 + 2) | scoring.py | 12 tests |
| 3 | LLM Judge (Tier 3) | judge.py | 6 tests |
| 4 | Snippet extraction + loader | loader.py, 6 snippets, categories/__init__.py | 5 tests |
| 5 | Categories: dev_coding, chat_assist, reasoning | 3 category modules (26 tasks) | via loader |
| 6 | Categories: sysadmin, code_review, data_transform | 3 category modules (22 tasks) | via loader |
| 7 | Categories: game_dev, contamination | 2 category modules (12 tasks) | via loader |
| 8 | Runner (execution) | runner.py | 3 tests |
| 9 | Main entry point + aggregation | __init__.py | 4 tests |
| 10 | Unified report integration | types.py, unified_report.py | regression |
| 11 | CLI subcommand | cli.py | manual |
| 12 | Standalone HTML report | realworld_report.py | manual |
| 13 | Full validation + dry run | test_all_scenarios.py | 10 tests |

**Total: 13 tasks, ~48 automated tests, 60 scenarios, 27 new files, 3 modified files.**
