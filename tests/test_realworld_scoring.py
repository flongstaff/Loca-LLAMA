"""Unit tests for loca_llama.realworld.scoring."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from loca_llama.realworld.scoring import (
    _check_must_contain,
    extract_code_block,
    score_tier1,
    score_tier2,
    strip_think_tags,
)
from loca_llama.realworld.types import RealworldTask, ScoringTier


# =============================================================================
# strip_think_tags
# =============================================================================

class TestStripThinkTags:
    def test_should_remove_think_block(self):
        text = "<think>reasoning here</think>Final answer."
        assert strip_think_tags(text) == "Final answer."

    def test_should_handle_multiline_think_blocks(self):
        text = "<think>\nstep 1\nstep 2\n</think>\nThe answer is 42."
        assert strip_think_tags(text) == "The answer is 42."

    def test_should_return_text_unchanged_when_no_think_tags(self):
        text = "Just a normal response."
        assert strip_think_tags(text) == "Just a normal response."

    def test_should_handle_empty_string(self):
        assert strip_think_tags("") == ""


# =============================================================================
# extract_code_block
# =============================================================================

class TestExtractCodeBlock:
    def test_should_extract_language_specific_fence(self):
        response = "Here is the code:\n```python\ndef hello():\n    pass\n```"
        result = extract_code_block(response, "python")
        assert result == "def hello():\n    pass"

    def test_should_extract_generic_fence_when_language_not_matched(self):
        response = "Here:\n```\nsome code\n```"
        result = extract_code_block(response, "python")
        assert result == "some code"

    def test_should_prefer_language_specific_over_generic(self):
        response = (
            "```\ngeneric\n```\n"
            "```python\nspecific\n```"
        )
        result = extract_code_block(response, "python")
        assert result == "specific"

    def test_should_select_longest_block_when_multiple_match(self):
        response = (
            "```python\nshort\n```\n"
            "```python\ndef longer_code():\n    return True\n```"
        )
        result = extract_code_block(response, "python")
        assert "longer_code" in result

    def test_should_return_full_response_when_no_fences(self):
        response = "def hello(): pass"
        result = extract_code_block(response, "python")
        assert result == "def hello(): pass"

    def test_should_return_stripped_response_when_no_fences(self):
        response = "  some code  "
        result = extract_code_block(response, "python")
        assert result == "some code"

    def test_should_handle_empty_response(self):
        assert extract_code_block("", "python") == ""

    def test_should_match_language_case_insensitively(self):
        response = "```Python\ndef foo(): pass\n```"
        result = extract_code_block(response, "python")
        assert result == "def foo(): pass"

    def test_should_extract_javascript_fence(self):
        response = "```javascript\nconst x = 1;\n```"
        result = extract_code_block(response, "javascript")
        assert result == "const x = 1;"

    def test_should_fall_back_to_different_language_fence(self):
        response = "```js\nconst x = 1;\n```"
        result = extract_code_block(response, "python")
        assert result == "const x = 1;"


# =============================================================================
# _check_must_contain
# =============================================================================

class TestCheckMustContain:
    def test_should_return_perfect_score_when_all_present(self):
        score, violation = _check_must_contain(
            "hello world foo bar",
            {"must_contain": ["hello", "world"]},
        )
        assert score == 1.0
        assert violation is False

    def test_should_return_partial_score_when_some_missing(self):
        score, violation = _check_must_contain(
            "hello only",
            {"must_contain": ["hello", "world"]},
        )
        assert score == 0.5
        assert violation is False

    def test_should_return_perfect_score_when_list_is_empty(self):
        score, violation = _check_must_contain("anything", {})
        assert score == 1.0
        assert violation is False

    def test_should_return_zero_with_violation_when_must_not_contain_hit(self):
        score, violation = _check_must_contain(
            "contains forbidden text",
            {"must_not_contain": ["forbidden"]},
        )
        assert score == 0.0
        assert violation is True

    def test_should_be_case_insensitive(self):
        score, violation = _check_must_contain(
            "HELLO WORLD",
            {"must_contain": ["hello", "world"]},
        )
        assert score == 1.0
        assert violation is False

    def test_should_handle_must_contain_any_groups(self):
        score, violation = _check_must_contain(
            "response with func keyword",
            {"must_contain_any": [["func", "function"], ["class", "struct"]]},
        )
        assert score == 0.5
        assert violation is False

    def test_should_pass_must_contain_any_when_any_in_group_matches(self):
        score, violation = _check_must_contain(
            "has function and class",
            {"must_contain_any": [["func", "function"], ["class", "struct"]]},
        )
        assert score == 1.0
        assert violation is False

    def test_should_combine_must_contain_and_must_contain_any(self):
        score, violation = _check_must_contain(
            "hello function",
            {
                "must_contain": ["hello"],
                "must_contain_any": [["func", "function"]],
            },
        )
        assert score == 1.0
        assert violation is False


# =============================================================================
# score_tier2
# =============================================================================

class TestScoreTier2:
    def _make_task(self, validation: dict) -> RealworldTask:
        return RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="test prompt",
            validation=validation,
        )

    def test_should_return_zero_when_must_not_contain_matches(self):
        task = self._make_task({"must_not_contain": ["error"]})
        assert score_tier2("This has an error", task) == 0.0

    def test_should_return_zero_when_must_contain_missing(self):
        task = self._make_task({"must_contain": ["required_keyword"]})
        assert score_tier2("No keywords here", task) == 0.0

    def test_should_return_1_when_must_contain_passes_and_no_structural(self):
        task = self._make_task({"must_contain": ["hello"]})
        assert score_tier2("hello world", task) == 1.0

    def test_should_return_1_when_no_validation_rules(self):
        task = self._make_task({})
        assert score_tier2("anything", task) == 1.0

    def test_should_score_weighted_structural_checks(self):
        task = self._make_task({
            "structural_checks": [
                {"pattern": r"def \w+", "weight": 0.5, "label": "has_def"},
                {"pattern": r"class \w+", "weight": 0.5, "label": "has_class"},
            ],
        })
        assert score_tier2("def foo():\n    pass", task) == 0.5

    def test_should_cap_structural_score_at_1(self):
        task = self._make_task({
            "structural_checks": [
                {"pattern": r"def", "weight": 0.8, "label": "has_def"},
                {"pattern": r"pass", "weight": 0.8, "label": "has_pass"},
            ],
        })
        assert score_tier2("def foo():\n    pass", task) == 1.0

    def test_should_strip_think_tags_before_scoring(self):
        task = self._make_task({"must_contain": ["answer"]})
        response = "<think>reasoning with answer keyword</think>no keywords here"
        assert score_tier2(response, task) == 0.0

    def test_should_match_structural_patterns_case_insensitively(self):
        task = self._make_task({
            "structural_checks": [
                {"pattern": r"DEF \w+", "weight": 1.0, "label": "check"},
            ],
        })
        assert score_tier2("def hello", task) == 1.0


# =============================================================================
# score_tier1
# =============================================================================

class TestScoreTier1:
    def _make_task(self, validation: dict) -> RealworldTask:
        return RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="test prompt",
            validation=validation,
        )

    def test_should_return_zero_when_must_not_contain_matches(self):
        task = self._make_task({
            "must_not_contain": ["forbidden"],
            "runnable": False,
        })
        assert score_tier1("This is forbidden", task) == 0.0

    def test_should_return_contains_score_for_non_runnable(self):
        task = self._make_task({
            "must_contain": ["clearTimeout", "flashTimer"],
            "runnable": False,
        })
        assert score_tier1("Use clearTimeout on flashTimer", task) == 1.0

    def test_should_return_partial_contains_score_for_non_runnable(self):
        task = self._make_task({
            "must_contain": ["clearTimeout", "flashTimer"],
            "runnable": False,
        })
        assert score_tier1("Use clearTimeout only", task) == 0.5

    @patch("loca_llama.code_sandbox.run_code_safe_with_output")
    def test_should_return_1_when_runnable_passes(self, mock_run):
        mock_run.return_value = (True, "PASS", "")
        task = self._make_task({
            "runnable": True,
            "language": "python",
            "test_code": "print('PASS')",
        })
        assert score_tier1("```python\ndef foo(): pass\n```", task) == 1.0

    @patch("loca_llama.code_sandbox.run_code_safe_with_output")
    def test_should_return_zero_when_runnable_fails(self, mock_run):
        mock_run.return_value = (False, "", "Error")
        task = self._make_task({
            "runnable": True,
            "language": "python",
            "test_code": "assert False",
        })
        assert score_tier1("```python\ndef foo(): pass\n```", task) == 0.0

    @patch("loca_llama.code_sandbox.run_code_safe_with_output")
    def test_should_return_half_contains_when_success_but_no_pass(self, mock_run):
        mock_run.return_value = (True, "completed", "")
        task = self._make_task({
            "runnable": True,
            "language": "python",
            "test_code": "print('completed')",
            "must_contain": ["foo"],
        })
        result = score_tier1("```python\nfoo\n```", task)
        assert result == 0.5

    def test_should_strip_think_tags_before_scoring(self):
        task = self._make_task({
            "must_contain": ["answer"],
            "runnable": False,
        })
        response = "<think>answer is here</think>no keywords"
        assert score_tier1(response, task) == 0.0
