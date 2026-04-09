"""Extended tests for the unified mega-report generator.

Covers boundary values, weight redistribution, realworld integration,
and report structure — without duplicating tests from test_unified_report.py.
"""

from __future__ import annotations

import pytest

from loca_llama.unified_report import (
    ModelScorecard,
    compute_overall_score,
    generate_unified_report,
    _score_class,
)


# ── Score Class Boundaries ───────────────────────────────────────────────────


class TestScoreClassBoundaries:
    """Edge-case boundary values for _score_class."""

    def test_zero_returns_score_low(self) -> None:
        assert _score_class(0.0) == "score-low"

    def test_just_below_mid_boundary_returns_score_low(self) -> None:
        assert _score_class(0.49) == "score-low"

    def test_just_below_high_boundary_returns_score_mid(self) -> None:
        assert _score_class(0.79) == "score-mid"

    def test_negative_value_returns_score_low(self) -> None:
        assert _score_class(-0.1) == "score-low"

    def test_above_one_returns_score_high(self) -> None:
        assert _score_class(1.5) == "score-high"

    def test_exactly_one_returns_score_high(self) -> None:
        assert _score_class(1.0) == "score-high"


# ── Overall Score Computation (Extended) ─────────────────────────────────────


class TestComputeOverallScoreExtended:
    """Extended tests for compute_overall_score."""

    def _make_card(self, **kwargs: object) -> ModelScorecard:
        return ModelScorecard(model="test", **kwargs)

    def test_single_category_scales_to_full_weight(self) -> None:
        """A single category with score 1.0 should yield 100 after redistribution."""
        card = self._make_card(quality_data={"pass_rate": 1.0})
        score = compute_overall_score(card, [card])
        assert score == pytest.approx(100.0)

    def test_realworld_weight_is_25_percent(self) -> None:
        """Realworld at 1.0 with quality at 0.0 should reflect proper weighting."""
        card = self._make_card(
            realworld_data={"pass_rate": 1.0},
            quality_data={"pass_rate": 0.0},
        )
        score = compute_overall_score(card, [card])
        # realworld=1.0*25 + quality=0.0*15 => 25/40 * 100 = 62.5
        assert score == pytest.approx(62.5)

    def test_all_six_categories_present(self) -> None:
        """All categories at 1.0 should yield 100."""
        card = self._make_card(
            speed_data={"tokens_per_second": 50},
            quality_data={"pass_rate": 1.0},
            eval_data={"gsm8k": {"score": 1.0}},
            sql_data={"pass_rate": 1.0},
            throughput_data={"throughput_tps": 50},
            realworld_data={"pass_rate": 1.0},
        )
        score = compute_overall_score(card, [card])
        assert score == pytest.approx(100.0)

    def test_speed_normalized_relative_to_best(self) -> None:
        """Speed score is relative: slower model gets proportional credit."""
        fast = self._make_card(speed_data={"tokens_per_second": 100})
        slow = self._make_card(speed_data={"tokens_per_second": 50})
        cards = [fast, slow]

        fast_score = compute_overall_score(fast, cards)
        slow_score = compute_overall_score(slow, cards)
        assert fast_score == pytest.approx(100.0)
        assert slow_score == pytest.approx(50.0)

    def test_throughput_normalized_relative_to_best(self) -> None:
        """Throughput score is relative to the best in the set."""
        high = self._make_card(throughput_data={"throughput_tps": 200})
        low = self._make_card(throughput_data={"throughput_tps": 100})
        cards = [high, low]

        high_score = compute_overall_score(high, cards)
        low_score = compute_overall_score(low, cards)
        assert high_score == pytest.approx(100.0)
        assert low_score == pytest.approx(50.0)

    def test_eval_averages_multiple_benchmarks(self) -> None:
        """Eval score should average across available benchmarks."""
        card = self._make_card(
            eval_data={
                "gsm8k": {"score": 0.8},
                "arc": {"score": 0.6},
                "mmlu": {"score": 1.0},
            },
        )
        # Average: (0.8 + 0.6 + 1.0) / 3 = 0.8
        # Single category -> 0.8 * 100 = 80
        score = compute_overall_score(card, [card])
        assert score == pytest.approx(80.0)

    def test_zero_speed_excluded_from_scoring(self) -> None:
        """Speed data with 0 tps should not contribute."""
        card = self._make_card(
            speed_data={"tokens_per_second": 0},
            quality_data={"pass_rate": 0.8},
        )
        # Only quality contributes
        score = compute_overall_score(card, [card])
        assert score == pytest.approx(80.0)

    def test_weight_redistribution_preserves_proportions(self) -> None:
        """With two categories, weights are redistributed proportionally."""
        card = self._make_card(
            quality_data={"pass_rate": 0.6},  # weight 15
            sql_data={"pass_rate": 0.8},       # weight 15
        )
        # (0.6*15 + 0.8*15) / (15+15) * 100 = (9+12)/30 * 100 = 70.0
        score = compute_overall_score(card, [card])
        assert score == pytest.approx(70.0)


# ── Report Generation (Extended) ─────────────────────────────────────────────


class TestGenerateReportExtended:
    """Extended tests for generate_unified_report."""

    def test_returns_html_string(self) -> None:
        card = ModelScorecard(model="test-model", runtime="omlx", overall_score=50.0)
        result = generate_unified_report([card])
        assert isinstance(result, str)
        assert "<html" in result

    def test_leaderboard_section_present(self) -> None:
        card = ModelScorecard(
            model="my-model",
            runtime="omlx",
            speed_data={"tokens_per_second": 30},
            overall_score=75.0,
        )
        result = generate_unified_report([card])
        assert "Leaderboard" in result

    def test_custom_metadata_title(self) -> None:
        card = ModelScorecard(model="m", runtime="omlx", overall_score=10.0)
        result = generate_unified_report([card], metadata={"title": "Custom Title"})
        assert "Custom Title" in result

    def test_multiple_models_in_report(self) -> None:
        cards = [
            ModelScorecard(model="model-a", runtime="omlx", overall_score=80.0),
            ModelScorecard(model="model-b", runtime="omlx", overall_score=60.0),
        ]
        result = generate_unified_report(cards)
        assert "model-a" in result
        assert "model-b" in result

    def test_report_contains_realworld_section(self) -> None:
        card = ModelScorecard(
            model="test",
            runtime="omlx",
            realworld_data={"pass_rate": 0.75, "categories": {}},
            overall_score=75.0,
        )
        result = generate_unified_report([card])
        # The report should include a realworld section
        assert "Real" in result or "realworld" in result.lower()

    def test_special_chars_in_model_name_no_crash(self) -> None:
        """Model names with special characters should not crash report generation."""
        card = ModelScorecard(
            model="model/with-special_chars.v2",
            runtime="omlx",
            overall_score=10.0,
        )
        result = generate_unified_report([card])
        assert "model/with-special_chars.v2" in result
