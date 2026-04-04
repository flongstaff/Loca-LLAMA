"""Tests for loca_llama.realworld.types."""

from __future__ import annotations

import pytest

from loca_llama.realworld.types import (
    CATEGORY_WEIGHTS,
    PASS_THRESHOLD,
    RealworldTask,
    RealworldTaskResult,
    ScoringTier,
)


class TestScoringTier:
    def test_deterministic_value_is_1(self) -> None:
        assert ScoringTier.DETERMINISTIC == 1

    def test_heuristic_value_is_2(self) -> None:
        assert ScoringTier.HEURISTIC == 2

    def test_llm_judge_value_is_3(self) -> None:
        assert ScoringTier.LLM_JUDGE == 3


class TestRealworldTask:
    def _make_task(self, **overrides: object) -> RealworldTask:
        defaults: dict = {
            "name": "test_task",
            "category": "dev_coding",
            "difficulty": "easy",
            "scoring_tier": ScoringTier.DETERMINISTIC,
            "prompt": "Write a hello world function.",
            "validation": {"type": "contains", "value": "hello"},
        }
        defaults.update(overrides)
        return RealworldTask(**defaults)  # type: ignore[arg-type]

    def test_single_turn_is_not_multi_turn_when_turns_is_none(self) -> None:
        task = self._make_task(turns=None)
        assert task.is_multi_turn is False

    def test_single_turn_is_not_multi_turn_when_turns_is_empty(self) -> None:
        task = self._make_task(turns=[])
        assert task.is_multi_turn is False

    def test_multi_turn_is_detected_when_turns_present(self) -> None:
        task = self._make_task(turns=[{"role": "user", "content": "hello"}])
        assert task.is_multi_turn is True

    def test_snippet_file_defaults_to_none(self) -> None:
        task = self._make_task()
        assert task.snippet_file is None

    def test_snippet_file_stores_path(self) -> None:
        task = self._make_task(snippet_file="snippets/foo.py")
        assert task.snippet_file == "snippets/foo.py"

    def test_default_max_tokens(self) -> None:
        task = self._make_task()
        assert task.max_tokens == 1024

    def test_default_system_prompt(self) -> None:
        task = self._make_task()
        assert "senior software engineer" in task.system_prompt


class TestRealworldTaskResult:
    def test_defaults_are_zero_and_empty(self) -> None:
        result = RealworldTaskResult(
            task_name="t", model="m", category="dev_coding"
        )
        assert result.score == 0.0
        assert result.speed_tps == 0.0
        assert result.ttft_ms == 0.0
        assert result.total_ms == 0.0
        assert result.response == ""
        assert result.error == ""
        assert result.scoring_tier == 1

    def test_is_pass_false_when_score_below_threshold(self) -> None:
        result = RealworldTaskResult(
            task_name="t", model="m", category="dev_coding", score=0.5
        )
        assert result.is_pass is False

    def test_is_pass_true_when_score_equals_threshold(self) -> None:
        result = RealworldTaskResult(
            task_name="t", model="m", category="dev_coding", score=PASS_THRESHOLD
        )
        assert result.is_pass is True

    def test_is_pass_true_when_score_above_threshold(self) -> None:
        result = RealworldTaskResult(
            task_name="t", model="m", category="dev_coding", score=1.0
        )
        assert result.is_pass is True


class TestCategoryWeights:
    def test_weights_sum_to_100(self) -> None:
        assert sum(CATEGORY_WEIGHTS.values()) == 100

    def test_all_eight_categories_present(self) -> None:
        expected = {
            "dev_coding",
            "reasoning",
            "code_review",
            "chat_assist",
            "sysadmin",
            "data_transform",
            "contamination",
            "game_dev",
        }
        assert set(CATEGORY_WEIGHTS.keys()) == expected
