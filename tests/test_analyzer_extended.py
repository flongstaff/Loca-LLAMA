"""Extended tests for the core analysis engine — covers gaps not in test_analyzer.py."""

from __future__ import annotations

import pytest

from loca_llama.hardware import APPLE_SILICON_SPECS, MacSpec
from loca_llama.models import MODELS, LLMModel
from loca_llama.quantization import QUANT_FORMATS
from loca_llama.analyzer import (
    CompatibilityTier,
    ModelEstimate,
    analyze_all,
    analyze_model,
    compute_tier,
    estimate_partial_offload_speed,
    estimate_tokens_per_second,
    recommend_models,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────


@pytest.fixture
def m4_pro_48() -> MacSpec:
    return APPLE_SILICON_SPECS["M4 Pro 48GB"]


@pytest.fixture
def m1_8gb() -> MacSpec:
    return APPLE_SILICON_SPECS["M1 8GB"]


@pytest.fixture
def small_model() -> LLMModel:
    """A model under 3B params for easy-fit scenarios."""
    return next(m for m in MODELS if m.params_billion <= 3)


@pytest.fixture
def medium_model() -> LLMModel:
    """A ~7-8B model."""
    return next(m for m in MODELS if 7 <= m.params_billion <= 8)


@pytest.fixture
def large_model() -> LLMModel:
    """A 70B+ model that won't fit on small hardware."""
    return next(m for m in MODELS if m.params_billion >= 70)


@pytest.fixture
def q4km():
    return QUANT_FORMATS["Q4_K_M"]


# ── TestEstimateTokensPerSecond ────────────────────────────────────────────────


class TestEstimateTokensPerSecond:
    def test_positive_for_normal_inputs(self, m4_pro_48):
        """Should return a positive value for reasonable model size and params."""
        result = estimate_tokens_per_second(m4_pro_48, model_size_gb=10.0, params_billion=7.0)
        assert result is not None
        assert result > 0

    def test_returns_none_for_zero_model_size(self, m4_pro_48):
        """Zero model_size should return None (division by zero guard)."""
        assert estimate_tokens_per_second(m4_pro_48, model_size_gb=0.0, params_billion=7.0) is None

    def test_returns_none_for_negative_model_size(self, m4_pro_48):
        """Negative model_size should return None."""
        assert estimate_tokens_per_second(m4_pro_48, model_size_gb=-1.0, params_billion=7.0) is None

    def test_scales_inversely_with_model_size(self, m4_pro_48):
        """Smaller model should produce higher tok/s."""
        small = estimate_tokens_per_second(m4_pro_48, model_size_gb=5.0, params_billion=3.0)
        large = estimate_tokens_per_second(m4_pro_48, model_size_gb=20.0, params_billion=14.0)
        assert small is not None and large is not None
        assert small > large

    def test_scales_with_bandwidth(self):
        """Higher bandwidth hardware should produce higher tok/s for same model."""
        low_bw = APPLE_SILICON_SPECS["M1 8GB"]   # 68.25 GB/s
        high_bw = APPLE_SILICON_SPECS["M4 Pro 48GB"]  # 273 GB/s
        tok_low = estimate_tokens_per_second(low_bw, model_size_gb=10.0, params_billion=7.0)
        tok_high = estimate_tokens_per_second(high_bw, model_size_gb=10.0, params_billion=7.0)
        assert tok_low is not None and tok_high is not None
        assert tok_high > tok_low

    def test_known_value_sanity_check(self, m4_pro_48):
        """273 GB/s bandwidth / (10 * 1.1) should be approximately 24.8 tok/s."""
        result = estimate_tokens_per_second(m4_pro_48, model_size_gb=10.0, params_billion=7.0)
        expected = 273.0 / (10.0 * 1.1)  # ~24.8
        assert result is not None
        assert abs(result - expected) < 0.1


# ── TestEstimatePartialOffloadSpeed ────────────────────────────────────────────


class TestEstimatePartialOffloadSpeed:
    def test_returns_none_for_zero_model_size(self, m4_pro_48):
        assert estimate_partial_offload_speed(m4_pro_48, model_size_gb=0.0, offload_pct=50.0) is None

    def test_returns_none_for_zero_offload_pct(self, m4_pro_48):
        assert estimate_partial_offload_speed(m4_pro_48, model_size_gb=10.0, offload_pct=0.0) is None

    def test_returns_none_for_negative_model_size(self, m4_pro_48):
        assert estimate_partial_offload_speed(m4_pro_48, model_size_gb=-5.0, offload_pct=50.0) is None

    def test_positive_for_valid_inputs(self, m4_pro_48):
        result = estimate_partial_offload_speed(m4_pro_48, model_size_gb=20.0, offload_pct=60.0)
        assert result is not None
        assert result > 0

    def test_slower_than_full_gpu(self, m4_pro_48):
        """Partial offload should be slower than full GPU inference."""
        full_gpu = estimate_tokens_per_second(m4_pro_48, model_size_gb=20.0, params_billion=14.0)
        partial = estimate_partial_offload_speed(m4_pro_48, model_size_gb=20.0, offload_pct=60.0)
        assert full_gpu is not None and partial is not None
        assert full_gpu > partial

    def test_higher_offload_pct_is_faster(self, m4_pro_48):
        """More layers on GPU (higher offload_pct) should be faster."""
        low_pct = estimate_partial_offload_speed(m4_pro_48, model_size_gb=20.0, offload_pct=30.0)
        high_pct = estimate_partial_offload_speed(m4_pro_48, model_size_gb=20.0, offload_pct=80.0)
        assert low_pct is not None and high_pct is not None
        assert high_pct > low_pct


# ── TestComputeTierBoundaries ──────────────────────────────────────────────────


class TestComputeTierBoundaries:
    """Test exact boundary conditions for compute_tier.

    M4 Pro 48GB has usable_memory_gb = 44.0 GB.
    Boundaries: 75% = 33.0, 90% = 39.6, 100% = 44.0, 150% = 66.0.
    """

    @pytest.fixture
    def dummy_model(self) -> LLMModel:
        """A dummy model with 32 layers for tier testing."""
        return next(m for m in MODELS if m.params_billion <= 3)

    def test_exactly_75_pct_is_full_gpu(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 0.75  # exactly 75%
        tier, gpu_layers, offload_pct = compute_tier(m4_pro_48, 5.0, total, dummy_model)
        assert tier == CompatibilityTier.FULL_GPU

    def test_76_pct_is_comfortable(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 0.76
        tier, _, _ = compute_tier(m4_pro_48, 5.0, total, dummy_model)
        assert tier == CompatibilityTier.COMFORTABLE

    def test_exactly_90_pct_is_comfortable(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 0.90
        tier, _, _ = compute_tier(m4_pro_48, 5.0, total, dummy_model)
        assert tier == CompatibilityTier.COMFORTABLE

    def test_91_pct_is_tight_fit(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 0.91
        tier, _, _ = compute_tier(m4_pro_48, 5.0, total, dummy_model)
        assert tier == CompatibilityTier.TIGHT_FIT

    def test_exactly_100_pct_is_tight_fit(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 1.00
        tier, _, _ = compute_tier(m4_pro_48, 5.0, total, dummy_model)
        assert tier == CompatibilityTier.TIGHT_FIT

    def test_101_pct_is_partial_offload(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 1.01
        tier, gpu_layers, offload_pct = compute_tier(m4_pro_48, 30.0, total, dummy_model)
        assert tier == CompatibilityTier.PARTIAL_OFFLOAD
        assert gpu_layers is not None
        assert offload_pct is not None

    def test_150_pct_is_partial_offload(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 1.50
        tier, _, _ = compute_tier(m4_pro_48, 40.0, total, dummy_model)
        assert tier == CompatibilityTier.PARTIAL_OFFLOAD

    def test_151_pct_is_wont_fit(self, m4_pro_48, dummy_model):
        total = m4_pro_48.usable_memory_gb * 1.51
        tier, gpu_layers, offload_pct = compute_tier(m4_pro_48, 80.0, total, dummy_model)
        assert tier == CompatibilityTier.WONT_FIT
        assert gpu_layers is None
        assert offload_pct is None

    def test_zero_available_memory_is_wont_fit(self, dummy_model):
        """Hardware with zero usable memory should produce WONT_FIT."""
        zero_mem = MacSpec("Test", 8, 8, 16, 4, 100.0, 2.0)
        # usable_memory_gb = 4 - 4 = 0
        tier, _, _ = compute_tier(zero_mem, 5.0, 5.0, dummy_model)
        assert tier == CompatibilityTier.WONT_FIT

    def test_partial_offload_layers_and_pct(self, m4_pro_48):
        """Partial offload should have gpu_layers < total_layers and 0 < offload_pct < 100."""
        # Use a large model so model_size dominates and forces genuine partial offload
        big_model = next(m for m in MODELS if m.params_billion >= 70)
        model_size = 50.0  # large enough to require splitting
        total = m4_pro_48.usable_memory_gb * 1.2  # 120%
        tier, gpu_layers, offload_pct = compute_tier(m4_pro_48, model_size, total, big_model)
        assert tier == CompatibilityTier.PARTIAL_OFFLOAD
        assert gpu_layers is not None
        assert 0 < gpu_layers < big_model.num_layers
        assert offload_pct is not None
        assert 0 < offload_pct < 100


# ── TestModelEstimateProperties ────────────────────────────────────────────────


class TestModelEstimateProperties:
    def test_memory_utilization_pct(self, m4_pro_48, small_model, q4km):
        est = analyze_model(m4_pro_48, small_model, q4km)
        expected_pct = (est.total_memory_gb / est.available_memory_gb) * 100
        assert abs(est.memory_utilization_pct - expected_pct) < 0.01

    def test_rating_full_gpu(self, m4_pro_48, small_model, q4km):
        est = analyze_model(m4_pro_48, small_model, q4km)
        assert est.tier == CompatibilityTier.FULL_GPU
        assert est.rating == "Full GPU"

    def test_rating_wont_fit(self, m1_8gb, large_model, q4km):
        est = analyze_model(m1_8gb, large_model, q4km)
        assert est.tier == CompatibilityTier.WONT_FIT
        assert est.rating == "Won't fit"

    def test_tier_emoji_label_full_gpu(self, m4_pro_48, small_model, q4km):
        est = analyze_model(m4_pro_48, small_model, q4km)
        assert est.tier == CompatibilityTier.FULL_GPU
        assert est.tier_emoji_label == "[***] Full GPU"

    def test_tier_emoji_label_wont_fit(self, m1_8gb, large_model, q4km):
        est = analyze_model(m1_8gb, large_model, q4km)
        assert est.tier_emoji_label == "[x  ] Won't Fit"

    def test_is_usable_true_for_fitting(self, m4_pro_48, small_model, q4km):
        est = analyze_model(m4_pro_48, small_model, q4km)
        assert est.is_usable is True

    def test_is_usable_false_for_wont_fit(self, m1_8gb, large_model, q4km):
        est = analyze_model(m1_8gb, large_model, q4km)
        assert est.is_usable is False

    def test_is_fully_gpu_true_for_full_gpu(self, m4_pro_48, small_model, q4km):
        est = analyze_model(m4_pro_48, small_model, q4km)
        assert est.tier in (
            CompatibilityTier.FULL_GPU,
            CompatibilityTier.COMFORTABLE,
            CompatibilityTier.TIGHT_FIT,
        )
        assert est.is_fully_gpu is True

    def test_is_fully_gpu_false_for_wont_fit(self, m1_8gb, large_model, q4km):
        est = analyze_model(m1_8gb, large_model, q4km)
        assert est.is_fully_gpu is False


# ── TestAnalyzeAll ─────────────────────────────────────────────────────────────


class TestAnalyzeAll:
    def test_returns_all_combinations(self, m4_pro_48):
        """Should return one result per model x quant combination."""
        models = [m for m in MODELS if m.params_billion <= 3][:2]
        quant_names = ["Q4_K_M", "Q8_0"]
        results = analyze_all(m4_pro_48, models, quant_names=quant_names)
        assert len(results) == len(models) * len(quant_names)

    def test_only_fits_filters_to_fitting(self, m1_8gb):
        """only_fits=True should exclude models that don't fit."""
        results = analyze_all(m1_8gb, list(MODELS), quant_names=["Q4_K_M"], only_fits=True)
        for est in results:
            assert est.fits_in_memory is True

    def test_include_partial_adds_partial_offload(self, m1_8gb):
        """include_partial=True should include PARTIAL_OFFLOAD tier results."""
        without = analyze_all(
            m1_8gb, list(MODELS), quant_names=["Q4_K_M"], only_fits=True, include_partial=False,
        )
        with_partial = analyze_all(
            m1_8gb, list(MODELS), quant_names=["Q4_K_M"], only_fits=True, include_partial=True,
        )
        assert len(with_partial) >= len(without)

    def test_custom_quant_names_filter(self, m4_pro_48):
        """Should only use the specified quant formats."""
        models = [m for m in MODELS if m.params_billion <= 3][:1]
        results = analyze_all(m4_pro_48, models, quant_names=["Q4_K_M"])
        assert len(results) == 1
        assert results[0].quant.name == "Q4_K_M"

    def test_invalid_quant_name_silently_skipped(self, m4_pro_48):
        """Invalid quant names should be silently skipped."""
        models = [m for m in MODELS if m.params_billion <= 3][:1]
        results = analyze_all(m4_pro_48, models, quant_names=["NONEXISTENT", "Q4_K_M"])
        assert len(results) == 1
        assert results[0].quant.name == "Q4_K_M"

    def test_custom_context_length_applied(self, m4_pro_48):
        """Custom context_length should propagate to all results."""
        models = [m for m in MODELS if m.params_billion <= 3][:1]
        results = analyze_all(m4_pro_48, models, quant_names=["Q4_K_M"], context_length=2048)
        assert all(est.context_length == 2048 for est in results)

    def test_empty_model_list_returns_empty(self, m4_pro_48):
        results = analyze_all(m4_pro_48, [], quant_names=["Q4_K_M"])
        assert results == []

    def test_all_invalid_quants_returns_empty(self, m4_pro_48):
        """If all quant names are invalid, should return empty list."""
        models = [m for m in MODELS if m.params_billion <= 3][:1]
        results = analyze_all(m4_pro_48, models, quant_names=["FAKE1", "FAKE2"])
        assert results == []


# ── TestRecommendModels ────────────────────────────────────────────────────────


class TestRecommendModels:
    def test_returns_list_of_model_estimate(self, m4_pro_48):
        results = recommend_models(m4_pro_48)
        assert isinstance(results, list)
        assert all(isinstance(r, ModelEstimate) for r in results)

    def test_respects_top_n_limit(self, m4_pro_48):
        results = recommend_models(m4_pro_48, top_n=3)
        assert len(results) <= 3

    def test_all_results_fit_in_memory(self, m4_pro_48):
        results = recommend_models(m4_pro_48)
        for est in results:
            assert est.fits_in_memory is True
            assert est.memory_utilization_pct <= 90

    def test_sorted_by_params_descending(self, m4_pro_48):
        results = recommend_models(m4_pro_48)
        if len(results) >= 2:
            params = [r.model.params_billion for r in results]
            assert params == sorted(params, reverse=True)

    def test_coding_use_case_filters_to_coding_families(self, m4_pro_48):
        results = recommend_models(m4_pro_48, use_case="coding")
        coding_families = {"Qwen", "CodeLlama", "StarCoder", "DeepSeek"}
        for est in results:
            assert est.model.family in coding_families

    def test_small_use_case_filters_under_8b(self, m4_pro_48):
        results = recommend_models(m4_pro_48, use_case="small")
        for est in results:
            assert est.model.params_billion <= 8

    def test_general_use_case_includes_all_families(self, m4_pro_48):
        """General use case should not filter by family."""
        results = recommend_models(m4_pro_48, use_case="general")
        assert len(results) > 0

    def test_unknown_use_case_treated_as_general(self, m4_pro_48):
        """An unknown use_case should not crash and should behave like general."""
        general = recommend_models(m4_pro_48, use_case="general")
        unknown = recommend_models(m4_pro_48, use_case="totally_made_up")
        assert len(unknown) == len(general)
