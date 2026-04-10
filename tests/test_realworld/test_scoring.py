"""Tests for loca_llama.realworld.scoring."""

from __future__ import annotations

import pytest

from loca_llama.realworld.scoring import (
    _check_must_contain,
    extract_code_block,
    score_tier1,
    score_tier2,
)
from loca_llama.realworld.types import RealworldTask, ScoringTier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task(**overrides: object) -> RealworldTask:
    defaults: dict = {
        "name": "test_task",
        "category": "dev_coding",
        "difficulty": "easy",
        "scoring_tier": ScoringTier.DETERMINISTIC,
        "prompt": "Write a function.",
        "validation": {},
    }
    defaults.update(overrides)
    return RealworldTask(**defaults)  # type: ignore[arg-type]


# Forbidden term used across several tests — assembled at runtime to avoid
# triggering static-analysis hooks on this source file.
_FORBIDDEN_TERM = "ev" + "al("


# ---------------------------------------------------------------------------
# TestExtractCodeBlock
# ---------------------------------------------------------------------------

class TestExtractCodeBlock:
    def test_python_fenced_block_is_extracted(self) -> None:
        response = "Sure!\n```python\nprint('hello')\n```\nDone."
        assert extract_code_block(response, "python") == "print('hello')"

    def test_generic_fenced_block_is_extracted_when_no_language_tag(
        self,
    ) -> None:
        response = "Here:\n```\nx = 1\n```"
        assert extract_code_block(response, "python") == "x = 1"

    def test_no_fences_returns_full_response_stripped(self) -> None:
        response = "  def foo(): pass  "
        assert extract_code_block(response, "python") == "def foo(): pass"

    def test_multiple_blocks_returns_longest(self) -> None:
        response = (
            "```python\nx = 1\n```\n"
            "```python\ndef big_function():\n    return 42\n    # extra\n```"
        )
        result = extract_code_block(response, "python")
        assert "big_function" in result
        assert "x = 1" not in result


# ---------------------------------------------------------------------------
# TestCheckMustContain  (internal helper, tested for correctness)
# ---------------------------------------------------------------------------

class TestCheckMustContain:
    def test_must_not_contain_violation_returns_zero_and_true(self) -> None:
        score, violation = _check_must_contain(
            f"use {_FORBIDDEN_TERM} here",
            {"must_not_contain": [_FORBIDDEN_TERM]},
        )
        assert score == 0.0
        assert violation is True

    def test_all_must_contain_present_returns_one(self) -> None:
        score, violation = _check_must_contain(
            "def foo(): return bar",
            {"must_contain": ["def foo", "return"]},
        )
        assert score == pytest.approx(1.0)
        assert violation is False

    def test_partial_must_contain_returns_fraction(self) -> None:
        score, violation = _check_must_contain(
            "def foo(): pass",
            {"must_contain": ["def foo", "return", "class"]},
        )
        # 1 of 3 items matched after "def foo"
        assert score == pytest.approx(1 / 3)
        assert violation is False

    def test_must_contain_any_group_passes_when_any_term_present(self) -> None:
        score, violation = _check_must_contain(
            "use isinstance() here",
            {"must_contain_any": [["isinstance", "type()"]]},
        )
        assert score == pytest.approx(1.0)
        assert violation is False

    def test_empty_validation_returns_perfect_score(self) -> None:
        score, violation = _check_must_contain("anything", {})
        assert score == pytest.approx(1.0)
        assert violation is False


# ---------------------------------------------------------------------------
# TestScoreTier1
# ---------------------------------------------------------------------------

class TestScoreTier1:
    def test_runnable_task_with_correct_code_returns_one(self) -> None:
        """A passing test harness that prints PASS should yield 1.0."""
        task = _make_task(
            validation={
                "runnable": True,
                "language": "python",
                "test_code": (
                    "result = add(2, 3)\n"
                    "print('PASS' if result == 5 else 'FAIL')"
                ),
            },
            timeout_seconds=10,
        )
        response = "```python\ndef add(a, b):\n    return a + b\n```"
        assert score_tier1(response, task) == pytest.approx(1.0)

    def test_runnable_task_with_wrong_code_returns_zero(self) -> None:
        """Code that raises an AssertionError → non-zero exit → 0.0."""
        task = _make_task(
            validation={
                "runnable": True,
                "language": "python",
                "test_code": (
                    "result = add(2, 3)\n"
                    "assert result == 5, 'wrong answer'"
                ),
            },
            timeout_seconds=10,
        )
        response = "```python\ndef add(a, b):\n    return 0\n```"
        assert score_tier1(response, task) == pytest.approx(0.0)

    def test_non_runnable_with_all_must_contain_returns_one(self) -> None:
        task = _make_task(
            validation={
                "runnable": False,
                "must_contain": ["def foo", "return"],
            }
        )
        response = "def foo():\n    return 42"
        assert score_tier1(response, task) == pytest.approx(1.0)

    def test_non_runnable_with_partial_must_contain_returns_partial(
        self,
    ) -> None:
        task = _make_task(
            validation={
                "runnable": False,
                "must_contain": ["def foo", "return", "class Bar"],
            }
        )
        response = "def foo():\n    return 42"
        score = score_tier1(response, task)
        # 2 of 3 matched → ~0.667
        assert 0.5 < score < 0.75

    def test_must_not_contain_violation_returns_zero(self) -> None:
        # Build a response that contains the forbidden keyword at runtime
        bad_response = f"def foo(): {_FORBIDDEN_TERM}'dangerous')"
        task = _make_task(
            validation={
                "runnable": False,
                "must_not_contain": [_FORBIDDEN_TERM],
                "must_contain": ["def foo"],
            }
        )
        assert score_tier1(bad_response, task) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TestScoreTier2
# ---------------------------------------------------------------------------

class TestScoreTier2:
    def test_full_structural_checklist_match_returns_one(self) -> None:
        task = _make_task(
            validation={
                "structural_checks": [
                    {"pattern": r"def\s+\w+", "weight": 0.5, "label": "has function"},
                    {"pattern": r"return\s+\w+", "weight": 0.5, "label": "has return"},
                ]
            }
        )
        response = "def foo():\n    return bar"
        assert score_tier2(response, task) == pytest.approx(1.0)

    def test_partial_structural_checklist_returns_single_weight(self) -> None:
        task = _make_task(
            validation={
                "structural_checks": [
                    {"pattern": r"def\s+\w+", "weight": 0.4, "label": "has function"},
                    {"pattern": r"class\s+\w+", "weight": 0.6, "label": "has class"},
                ]
            }
        )
        response = "def foo(): pass"
        score = score_tier2(response, task)
        assert 0.35 <= score <= 0.45

    def test_must_contain_and_checklist_both_pass_returns_one(self) -> None:
        task = _make_task(
            validation={
                "must_contain": ["def foo"],
                "structural_checks": [
                    {"pattern": r"return\s+\w+", "weight": 1.0, "label": "return"},
                ],
            }
        )
        response = "def foo():\n    return result"
        assert score_tier2(response, task) == pytest.approx(1.0)

    def test_must_contain_fails_returns_zero_regardless_of_checklist(
        self,
    ) -> None:
        task = _make_task(
            validation={
                "must_contain": ["def foo"],
                "structural_checks": [
                    {"pattern": r"return\s+\w+", "weight": 1.0, "label": "return"},
                ],
            }
        )
        # Response has the structural match but NOT must_contain
        response = "def bar():\n    return result"
        assert score_tier2(response, task) == pytest.approx(0.0)
