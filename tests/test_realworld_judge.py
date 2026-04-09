"""Unit tests for loca_llama.realworld.judge."""

from __future__ import annotations

from unittest.mock import patch

from loca_llama.realworld.judge import (
    build_judge_prompt,
    parse_judge_response,
    score_tier3,
)
from loca_llama.realworld.types import RealworldTask, ScoringTier


def _make_task(
    scoring_tier: ScoringTier = ScoringTier.LLM_JUDGE,
    rubric: dict[str, str] | None = None,
    validation: dict | None = None,
) -> RealworldTask:
    return RealworldTask(
        name="test-judge",
        category="dev_coding",
        difficulty="medium",
        scoring_tier=scoring_tier,
        prompt="Write a hello world function.",
        validation=validation or {},
        rubric=rubric,
    )


# =============================================================================
# build_judge_prompt
# =============================================================================

class TestBuildJudgePrompt:
    def test_should_include_task_prompt(self):
        task = _make_task()
        result = build_judge_prompt(task, "def hello(): pass")
        assert "Write a hello world function." in result

    def test_should_include_model_response(self):
        task = _make_task()
        result = build_judge_prompt(task, "def hello(): print('hi')")
        assert "def hello(): print('hi')" in result

    def test_should_include_rubric_dimensions(self):
        task = _make_task()
        result = build_judge_prompt(task, "response")
        assert "accuracy" in result
        assert "completeness" in result
        assert "coherence" in result
        assert "tone_match" in result

    def test_should_include_0_to_10_scale(self):
        task = _make_task()
        result = build_judge_prompt(task, "response")
        assert "0-10" in result

    def test_should_use_custom_rubric_when_provided(self):
        custom_rubric = {"correctness": "Is the code correct?"}
        task = _make_task(rubric=custom_rubric)
        result = build_judge_prompt(task, "response")
        assert "correctness" in result
        assert "accuracy" not in result

    def test_should_include_scoring_format_instructions(self):
        task = _make_task()
        result = build_judge_prompt(task, "response")
        assert "accuracy: <score>" in result


# =============================================================================
# parse_judge_response
# =============================================================================

class TestParseJudgeResponse:
    def test_should_parse_dimension_colon_score(self):
        judge_text = (
            "accuracy: 8\n"
            "completeness: 6\n"
            "coherence: 9\n"
            "tone_match: 7\n"
        )
        result = parse_judge_response(judge_text)
        expected = (8 + 6 + 9 + 7) / 40.0
        assert result == expected

    def test_should_parse_dimension_with_slash_10(self):
        judge_text = (
            "accuracy: 7/10\n"
            "completeness: 8/10\n"
            "coherence: 9/10\n"
            "tone_match: 6/10\n"
        )
        result = parse_judge_response(judge_text)
        expected = (7 + 8 + 9 + 6) / 40.0
        assert result == expected

    def test_should_parse_dimension_with_trailing_text(self):
        judge_text = (
            "accuracy: 9 - great work\n"
            "completeness: 7 - could be better\n"
            "coherence: 8 - well structured\n"
            "tone_match: 6 - a bit verbose\n"
        )
        result = parse_judge_response(judge_text)
        expected = (9 + 7 + 8 + 6) / 40.0
        assert result == expected

    def test_should_return_average_as_0_to_1_float(self):
        judge_text = (
            "accuracy: 10\n"
            "completeness: 10\n"
            "coherence: 10\n"
            "tone_match: 10\n"
        )
        assert parse_judge_response(judge_text) == 1.0

    def test_should_return_zero_for_empty_response(self):
        assert parse_judge_response("") == 0.0

    def test_should_return_zero_for_malformed_response(self):
        assert parse_judge_response("This is not a valid score output") == 0.0

    def test_should_cap_individual_scores_at_10(self):
        judge_text = (
            "accuracy: 15\n"
            "completeness: 10\n"
            "coherence: 10\n"
            "tone_match: 10\n"
        )
        result = parse_judge_response(judge_text)
        # 15 is capped to 10
        assert result == 1.0

    def test_should_handle_partial_dimensions(self):
        judge_text = "accuracy: 8\ncompleteness: 6\n"
        result = parse_judge_response(judge_text)
        expected = (8 + 6) / 20.0
        assert result == expected

    def test_should_be_case_insensitive(self):
        judge_text = (
            "Accuracy: 8\n"
            "Completeness: 6\n"
            "Coherence: 7\n"
            "Tone_Match: 9\n"
        )
        result = parse_judge_response(judge_text)
        expected = (8 + 6 + 7 + 9) / 40.0
        assert result == expected


# =============================================================================
# score_tier3
# =============================================================================

class TestScoreTier3:
    def test_should_fall_back_to_tier2_when_judge_url_is_none(self):
        task = _make_task(validation={"must_contain": ["hello"]})
        result = score_tier3("hello world", task, judge_url=None, judge_model=None)
        # Falls back to tier2 which checks must_contain
        assert result == 1.0

    def test_should_fall_back_to_tier2_when_judge_model_is_none(self):
        task = _make_task(validation={"must_contain": ["hello"]})
        result = score_tier3(
            "hello world", task,
            judge_url="http://localhost:8080",
            judge_model=None,
        )
        assert result == 1.0

    @patch("loca_llama.realworld.judge._call_judge")
    def test_should_use_judge_when_url_and_model_provided(self, mock_call):
        mock_call.return_value = (
            "accuracy: 8\n"
            "completeness: 7\n"
            "coherence: 9\n"
            "tone_match: 8\n"
        )
        task = _make_task()
        result = score_tier3(
            "some response", task,
            judge_url="http://localhost:8080",
            judge_model="test-model",
        )
        expected = (8 + 7 + 9 + 8) / 40.0
        assert result == expected
        mock_call.assert_called_once()

    @patch("loca_llama.realworld.judge._call_judge")
    def test_should_fall_back_to_tier2_when_judge_raises(self, mock_call):
        mock_call.side_effect = ConnectionError("refused")
        task = _make_task(validation={"must_contain": ["hello"]})
        result = score_tier3(
            "hello world", task,
            judge_url="http://localhost:8080",
            judge_model="test-model",
        )
        # Falls back to tier2
        assert result == 1.0

    def test_should_strip_think_tags_before_scoring(self):
        task = _make_task(validation={"must_contain": ["answer"]})
        response = "<think>answer in reasoning</think>no keywords"
        result = score_tier3(response, task, judge_url=None, judge_model=None)
        # Falls back to tier2; think tags stripped, "answer" not in cleaned text
        assert result == 0.0
