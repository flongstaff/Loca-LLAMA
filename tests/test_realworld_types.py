"""Unit tests for loca_llama.realworld.types."""

from __future__ import annotations

from loca_llama.realworld.types import (
    CATEGORY_WEIGHTS,
    PASS_THRESHOLD,
    RealworldTask,
    RealworldTaskResult,
    ScoringTier,
)


# =============================================================================
# ScoringTier
# =============================================================================

class TestScoringTier:
    def test_should_have_deterministic_as_value_1(self):
        assert ScoringTier.DETERMINISTIC == 1

    def test_should_have_heuristic_as_value_2(self):
        assert ScoringTier.HEURISTIC == 2

    def test_should_have_llm_judge_as_value_3(self):
        assert ScoringTier.LLM_JUDGE == 3

    def test_should_be_comparable_as_integers(self):
        assert ScoringTier.DETERMINISTIC < ScoringTier.LLM_JUDGE

    def test_should_have_exactly_three_members(self):
        assert len(ScoringTier) == 3


# =============================================================================
# PASS_THRESHOLD
# =============================================================================

class TestPassThreshold:
    def test_should_equal_0_7(self):
        assert PASS_THRESHOLD == 0.7


# =============================================================================
# CATEGORY_WEIGHTS
# =============================================================================

class TestCategoryWeights:
    def test_should_contain_expected_categories(self):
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

    def test_should_sum_weights_to_100(self):
        assert sum(CATEGORY_WEIGHTS.values()) == 100

    def test_should_have_dev_coding_as_highest_weight(self):
        assert CATEGORY_WEIGHTS["dev_coding"] == max(CATEGORY_WEIGHTS.values())

    def test_should_have_all_positive_weights(self):
        assert all(w > 0 for w in CATEGORY_WEIGHTS.values())


# =============================================================================
# RealworldTask
# =============================================================================

class TestRealworldTask:
    def test_should_default_max_tokens_to_1024(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert task.max_tokens == 1024

    def test_should_default_timeout_to_60(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert task.timeout_seconds == 60

    def test_should_have_non_empty_default_system_prompt(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert len(task.system_prompt) > 0
        assert "senior software engineer" in task.system_prompt

    def test_should_default_snippet_file_to_none(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert task.snippet_file is None

    def test_should_default_turns_to_none(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert task.turns is None

    def test_should_report_not_multi_turn_when_turns_is_none(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
        )
        assert task.is_multi_turn is False

    def test_should_report_not_multi_turn_when_turns_is_empty(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
            turns=[],
        )
        assert task.is_multi_turn is False

    def test_should_report_multi_turn_when_turns_has_entries(self):
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Do something",
            validation={},
            turns=[{"role": "user", "content": "hello"}],
        )
        assert task.is_multi_turn is True


# =============================================================================
# RealworldTaskResult
# =============================================================================

class TestRealworldTaskResult:
    def test_should_default_score_to_zero(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
        )
        assert result.score == 0.0

    def test_should_default_error_to_empty_string(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
        )
        assert result.error == ""

    def test_should_fail_when_score_below_threshold(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
            score=0.69,
        )
        assert result.is_pass is False

    def test_should_pass_when_score_equals_threshold(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
            score=0.7,
        )
        assert result.is_pass is True

    def test_should_pass_when_score_exceeds_threshold(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
            score=1.0,
        )
        assert result.is_pass is True

    def test_should_fail_when_score_is_zero(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
            score=0.0,
        )
        assert result.is_pass is False

    def test_should_default_speed_metrics_to_zero(self):
        result = RealworldTaskResult(
            task_name="test",
            model="test-model",
            category="dev_coding",
        )
        assert result.speed_tps == 0.0
        assert result.ttft_ms == 0.0
        assert result.total_ms == 0.0
