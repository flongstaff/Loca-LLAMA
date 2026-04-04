"""Tests for loca_llama.realworld.judge."""

from __future__ import annotations

import pytest

from loca_llama.realworld.judge import (
    _DEFAULT_RUBRIC,
    _DIMENSIONS,
    build_judge_prompt,
    parse_judge_response,
    score_tier3,
)
from loca_llama.realworld.types import RealworldTask, ScoringTier


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_task(**overrides: object) -> RealworldTask:
    defaults: dict = {
        "name": "judge_test_task",
        "category": "chat_assist",
        "difficulty": "medium",
        "scoring_tier": ScoringTier.LLM_JUDGE,
        "prompt": "Explain what a mutex is.",
        "validation": {
            "must_contain": ["mutex"],
            "structural_checks": [
                {"pattern": r"lock", "weight": 0.5},
                {"pattern": r"thread", "weight": 0.5},
            ],
        },
    }
    defaults.update(overrides)
    return RealworldTask(**defaults)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# TestBuildJudgePrompt
# ---------------------------------------------------------------------------

class TestBuildJudgePrompt:
    def test_includes_rubric_dimensions(self) -> None:
        """Task with custom rubric → prompt contains all dims and '0-10'."""
        custom_rubric = {
            "accuracy": "Is it accurate?",
            "relevance": "Is it on topic?",
        }
        task = _make_task(rubric=custom_rubric)
        prompt = build_judge_prompt(task, "A mutex is a locking mechanism.")

        for dim in custom_rubric:
            assert dim in prompt, f"Expected dimension '{dim}' in prompt"
        assert "0-10" in prompt

    def test_without_rubric_uses_defaults(self) -> None:
        """Task without rubric → prompt still contains all default dimensions."""
        task = _make_task(rubric=None)
        prompt = build_judge_prompt(task, "A mutex prevents concurrent access.")

        for dim in _DIMENSIONS:
            assert dim in prompt, f"Expected default dimension '{dim}' in prompt"
        assert "0-10" in prompt


# ---------------------------------------------------------------------------
# TestParseJudgeResponse
# ---------------------------------------------------------------------------

class TestParseJudgeResponse:
    def test_parse_valid_scores(self) -> None:
        """Clean score block → returns correct average as 0.0-1.0."""
        judge_text = (
            "accuracy: 8\n"
            "completeness: 7\n"
            "coherence: 9\n"
            "tone_match: 6"
        )
        result = parse_judge_response(judge_text)
        # (8 + 7 + 9 + 6) / 40 = 0.75
        assert result == pytest.approx(0.75)

    def test_parse_with_extra_text(self) -> None:
        """Scores embedded in prose with '/10' suffix → still extracted."""
        judge_text = (
            "After careful review:\n"
            "accuracy: 9/10 — very precise.\n"
            "completeness: 8/10 — covers most points.\n"
            "coherence: 7/10 — mostly clear.\n"
            "tone_match: 10/10 — perfect tone.\n"
            "Overall a strong response."
        )
        result = parse_judge_response(judge_text)
        # (9 + 8 + 7 + 10) / 40 = 0.85
        assert result == pytest.approx(0.85)

    def test_parse_missing_dimensions_returns_zero(self) -> None:
        """No score patterns present → 0.0."""
        result = parse_judge_response("Looks good to me!")
        assert result == 0.0


# ---------------------------------------------------------------------------
# TestScoreTier3
# ---------------------------------------------------------------------------

class TestScoreTier3:
    def test_falls_back_to_tier2_without_api(self) -> None:
        """judge_url=None → falls back to score_tier2 using structural_checks."""
        task = _make_task()
        # Response contains "mutex", "lock", and "thread" → should score 1.0 via tier2
        response = "A mutex is a lock used to synchronize thread access."
        result = score_tier3(response, task, judge_url=None, judge_model=None)
        # must_contain "mutex" passes; both structural checks match → 1.0
        assert result == pytest.approx(1.0)
