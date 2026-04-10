"""Tests for loca_llama.realworld.runner."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from loca_llama.realworld.runner import (
    _score_task,
    _score_turn_checks,
    run_multi_turn_task,
    run_single_task,
)
from loca_llama.realworld.types import RealworldTask, RealworldTaskResult, ScoringTier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task(**overrides: object) -> RealworldTask:
    defaults: dict = {
        "name": "test",
        "category": "dev_coding",
        "difficulty": "easy",
        "scoring_tier": ScoringTier.DETERMINISTIC,
        "prompt": "Write a function.",
        "validation": {"must_contain": ["def"], "runnable": False},
    }
    defaults.update(overrides)
    return RealworldTask(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TestScoreTask
# ---------------------------------------------------------------------------

class TestScoreTask:
    def test_routes_to_tier1_for_deterministic(self) -> None:
        task = _make_task(
            scoring_tier=ScoringTier.DETERMINISTIC,
            validation={"must_contain": ["def add"], "runnable": False},
        )
        score = _score_task("def add(a, b):\n    return a + b", task)
        assert score == 1.0

    def test_routes_to_tier2_for_heuristic(self) -> None:
        task = _make_task(
            scoring_tier=ScoringTier.HEURISTIC,
            validation={"must_contain": ["def add"], "structural_checks": []},
        )
        score = _score_task("def add(a, b):\n    return a + b", task)
        assert score == 1.0

    def test_routes_to_tier3_for_llm_judge_without_judge_url_falls_back(self) -> None:
        task = _make_task(
            scoring_tier=ScoringTier.LLM_JUDGE,
            validation={"must_contain": ["def add"], "structural_checks": []},
        )
        # No judge_url → falls back to tier2 scoring
        score = _score_task("def add(a, b):\n    return a + b", task)
        assert score == 1.0

    def test_tier1_returns_zero_when_must_contain_missing(self) -> None:
        task = _make_task(
            scoring_tier=ScoringTier.DETERMINISTIC,
            validation={"must_contain": ["def add"], "runnable": False},
        )
        score = _score_task("x = 1", task)
        assert score == 0.0


# ---------------------------------------------------------------------------
# TestScoreTurnChecks
# ---------------------------------------------------------------------------

class TestScoreTurnChecks:
    def test_empty_checks_returns_full_score(self) -> None:
        assert _score_turn_checks([], []) == 1.0

    def test_single_passing_check(self) -> None:
        responses = ["What error are you seeing?"]
        checks = [{"turn": 1, "must_contain_any": [["error", "message"]]}]
        assert _score_turn_checks(responses, checks) == 1.0

    def test_single_failing_check(self) -> None:
        responses = ["I have no idea."]
        checks = [{"turn": 1, "must_contain_any": [["error", "message"]]}]
        assert _score_turn_checks(responses, checks) == 0.0

    def test_partial_check_score(self) -> None:
        responses = ["I found the error.", "No clue here."]
        checks = [
            {"turn": 1, "must_contain_any": [["error"]]},
            {"turn": 2, "must_contain_any": [["undefined", "null"]]},
        ]
        score = _score_turn_checks(responses, checks)
        assert score == 0.5

    def test_out_of_bounds_turn_index_is_skipped(self) -> None:
        responses = ["first response"]
        checks = [{"turn": 5, "must_contain_any": [["something"]]}]
        # Turn 5 doesn't exist, check is skipped, but it still counts against total
        score = _score_turn_checks(responses, checks)
        assert score == 0.0

    def test_all_groups_must_pass_within_a_check(self) -> None:
        responses = ["The error is undefined."]
        # Two groups: response contains "error" but not "null check"
        checks = [{"turn": 1, "must_contain_any": [["error"], ["null check"]]}]
        score = _score_turn_checks(responses, checks)
        assert score == 0.0

    def test_case_insensitive_matching(self) -> None:
        responses = ["TypeError: Cannot read 'map'"]
        checks = [{"turn": 1, "must_contain_any": [["typeerror", "TYPEERROR"]]}]
        assert _score_turn_checks(responses, checks) == 1.0


# ---------------------------------------------------------------------------
# TestRunSingleTask
# ---------------------------------------------------------------------------

class TestRunSingleTask:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_basic_execution_returns_result(self, mock_api: object) -> None:
        mock_api.return_value = (  # type: ignore[attr-defined]
            "def add(a, b):\n    return a + b", 45.0, 150.0, 2200.0, 50, 30
        )
        task = _make_task(
            validation={"must_contain": ["def add"], "runnable": False},
        )
        result = run_single_task(task=task, base_url="http://localhost:8080", model="test-model")

        assert isinstance(result, RealworldTaskResult)
        assert result.task_name == "test"
        assert result.model == "test-model"
        assert result.category == "dev_coding"
        assert result.speed_tps == 45.0
        assert result.ttft_ms == 150.0
        assert result.total_ms == 2200.0
        assert result.score > 0.0
        assert result.error == ""

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_scoring_tier_stored_in_result(self, mock_api: object) -> None:
        mock_api.return_value = ("def f(): pass", 30.0, 100.0, 1000.0, 10, 5)  # type: ignore[attr-defined]
        task = _make_task(scoring_tier=ScoringTier.HEURISTIC)
        result = run_single_task(task=task, base_url="http://localhost:8080", model="m")
        assert result.scoring_tier == int(ScoringTier.HEURISTIC)

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_response_text_stored_in_result(self, mock_api: object) -> None:
        mock_api.return_value = ("def f(): pass", 30.0, 100.0, 1000.0, 10, 5)  # type: ignore[attr-defined]
        task = _make_task()
        result = run_single_task(task=task, base_url="http://localhost:8080", model="m")
        assert result.response == "def f(): pass"

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_api_error_returns_zero_score(self, mock_api: object) -> None:
        mock_api.side_effect = Exception("Connection refused")  # type: ignore[attr-defined]
        task = _make_task()
        result = run_single_task(task=task, base_url="http://localhost:8080", model="test-model")

        assert result.score == 0.0
        assert "Connection refused" in result.error

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_api_error_preserves_task_metadata(self, mock_api: object) -> None:
        mock_api.side_effect = RuntimeError("timeout")  # type: ignore[attr-defined]
        task = _make_task(name="my_task", category="reasoning")
        result = run_single_task(task=task, base_url="http://localhost:8080", model="gpt-4")

        assert result.task_name == "my_task"
        assert result.model == "gpt-4"
        assert result.category == "reasoning"

    @patch("loca_llama.realworld.runner.inject_snippets")
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_inject_snippets_called_before_api(
        self, mock_api: object, mock_inject: object
    ) -> None:
        mock_inject.return_value = _make_task()  # type: ignore[attr-defined]
        mock_api.return_value = ("def f(): pass", 30.0, 100.0, 1000.0, 10, 5)  # type: ignore[attr-defined]
        task = _make_task()
        run_single_task(task=task, base_url="http://localhost:8080", model="m")
        mock_inject.assert_called_once_with(task)  # type: ignore[attr-defined]

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_task_max_tokens_forwarded_to_api(self, mock_api: object) -> None:
        mock_api.return_value = ("response", 30.0, 100.0, 1000.0, 10, 5)  # type: ignore[attr-defined]
        task = _make_task(max_tokens=512)
        run_single_task(task=task, base_url="http://localhost:8080", model="m")
        _, kwargs = mock_api.call_args  # type: ignore[attr-defined]
        assert kwargs.get("max_tokens") == 512


# ---------------------------------------------------------------------------
# TestRunMultiTurnTask
# ---------------------------------------------------------------------------

class TestRunMultiTurnTask:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_basic_execution(self, mock_api: object) -> None:
        mock_api.side_effect = [  # type: ignore[attr-defined]
            ("What error message are you seeing?", 40.0, 100.0, 1500.0, 30, 15),
            ("The issue is undefined. Add a null check with ?.", 42.0, 120.0, 2000.0, 80, 25),
        ]
        task = RealworldTask(
            name="multi",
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
                {"role": "user", "content": "App crashes on save"},
                {"role": "assistant", "expect": "ask_clarifying"},
                {"role": "user", "content": "TypeError: Cannot read 'map' of undefined"},
                {"role": "assistant", "expect": "diagnose"},
            ],
        )
        result = run_multi_turn_task(
            task=task, base_url="http://localhost:8080", model="test-model"
        )

        assert isinstance(result, RealworldTaskResult)
        assert result.score > 0.0
        assert mock_api.call_count == 2  # type: ignore[attr-defined]

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_api_called_per_assistant_turn(self, mock_api: object) -> None:
        mock_api.side_effect = [  # type: ignore[attr-defined]
            ("response one", 40.0, 100.0, 1500.0, 20, 10),
            ("response two", 38.0, 110.0, 1600.0, 30, 12),
            ("response three", 42.0, 90.0, 1400.0, 40, 15),
        ]
        task = RealworldTask(
            name="three_turns",
            category="chat_assist",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="",
            validation={"turn_checks": []},
            turns=[
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant"},
                {"role": "user", "content": "Turn 2"},
                {"role": "assistant"},
                {"role": "user", "content": "Turn 3"},
                {"role": "assistant"},
            ],
        )
        result = run_multi_turn_task(
            task=task, base_url="http://localhost:8080", model="m"
        )
        assert mock_api.call_count == 3  # type: ignore[attr-defined]
        assert result.response == "response three"

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_average_tps_computed(self, mock_api: object) -> None:
        mock_api.side_effect = [  # type: ignore[attr-defined]
            ("first", 30.0, 100.0, 1000.0, 10, 5),
            ("second", 50.0, 120.0, 1200.0, 20, 8),
        ]
        task = RealworldTask(
            name="tps_test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="",
            validation={"turn_checks": []},
            turns=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant"},
                {"role": "user", "content": "Continue"},
                {"role": "assistant"},
            ],
        )
        result = run_multi_turn_task(
            task=task, base_url="http://localhost:8080", model="m"
        )
        assert result.speed_tps == pytest.approx(40.0)

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_api_error_returns_zero(self, mock_api: object) -> None:
        mock_api.side_effect = Exception("Connection refused")  # type: ignore[attr-defined]
        task = RealworldTask(
            name="err_task",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="",
            validation={"turn_checks": []},
            turns=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant"},
            ],
        )
        result = run_multi_turn_task(
            task=task, base_url="http://localhost:8080", model="m"
        )
        assert result.score == 0.0
        assert "Connection refused" in result.error

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_no_judge_uses_turn_checks_only(self, mock_api: object) -> None:
        mock_api.return_value = (  # type: ignore[attr-defined]
            "The error is undefined, add null check", 40.0, 100.0, 1000.0, 20, 10
        )
        task = RealworldTask(
            name="no_judge",
            category="chat_assist",
            difficulty="easy",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="",
            validation={
                "turn_checks": [
                    {"turn": 1, "must_contain_any": [["undefined", "null"]]},
                ],
            },
            turns=[
                {"role": "user", "content": "Debug this"},
                {"role": "assistant"},
            ],
        )
        # No judge_url → turn_check score only
        result = run_multi_turn_task(
            task=task, base_url="http://localhost:8080", model="m"
        )
        assert result.score == 1.0

    @patch("loca_llama.realworld.runner.score_tier3")
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_multi_turn_with_judge_blends_scores(
        self, mock_api: object, mock_judge: object
    ) -> None:
        mock_api.return_value = (  # type: ignore[attr-defined]
            "null check fixes undefined", 40.0, 100.0, 1000.0, 20, 10
        )
        mock_judge.return_value = 0.8  # type: ignore[attr-defined]
        task = RealworldTask(
            name="judge_blend",
            category="chat_assist",
            difficulty="medium",
            scoring_tier=ScoringTier.LLM_JUDGE,
            prompt="",
            validation={
                "turn_checks": [
                    {"turn": 1, "must_contain_any": [["null", "undefined"]]},
                ],
            },
            turns=[
                {"role": "user", "content": "Fix this"},
                {"role": "assistant"},
            ],
        )
        result = run_multi_turn_task(
            task=task,
            base_url="http://localhost:8080",
            model="m",
            judge_url="http://judge:8080",
            judge_model="judge-model",
        )
        # turn_score=1.0, judge_score=0.8 → blend = 0.5*1.0 + 0.5*0.8 = 0.9
        assert result.score == pytest.approx(0.9)
        mock_judge.assert_called_once()  # type: ignore[attr-defined]
