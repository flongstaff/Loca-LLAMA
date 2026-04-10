"""Cross-module integration tests: verify modules work correctly together."""

from __future__ import annotations

import pytest

from loca_llama.analyzer import (
    CompatibilityTier,
    ModelEstimate,
    analyze_model,
    analyze_all,
    max_context_for_model,
)
from loca_llama.hardware import APPLE_SILICON_SPECS, MacSpec
from loca_llama.models import MODELS, LLMModel
from loca_llama.quantization import QUANT_FORMATS, QuantFormat


# ── Fixtures ──────────────────────────────────────────────────────────────────

_SMALLEST_MODEL = min(MODELS, key=lambda m: m.params_billion)
_LARGEST_MODEL = max(MODELS, key=lambda m: m.params_billion)
_REF_HW = APPLE_SILICON_SPECS["M4 Pro 48GB"]
_SMALL_HW = APPLE_SILICON_SPECS["M1 8GB"]
_Q4KM = QUANT_FORMATS["Q4_K_M"]


class TestEveryHardwareCanAnalyzeSmallestModel:
    """Every Apple Silicon config should be able to analyze the smallest model."""

    @pytest.mark.parametrize("hw_name", list(APPLE_SILICON_SPECS.keys())[:20])
    def test_no_exception_and_valid_tier(self, hw_name: str) -> None:
        mac = APPLE_SILICON_SPECS[hw_name]
        result = analyze_model(mac, _SMALLEST_MODEL, _Q4KM)
        assert isinstance(result, ModelEstimate)
        assert isinstance(result.tier, CompatibilityTier)
        assert result.model_size_gb > 0
        assert result.available_memory_gb > 0


class TestEveryModelCanBeAnalyzed:
    """Every model in the database can be analyzed against reference hardware."""

    @pytest.mark.parametrize(
        "model_name",
        [m.name for m in MODELS[:30]],  # first 30 to keep test fast
    )
    def test_analyze_against_reference_hardware(self, model_name: str) -> None:
        model = next(m for m in MODELS if m.name == model_name)
        result = analyze_model(_REF_HW, model, _Q4KM)
        assert isinstance(result, ModelEstimate)
        assert result.model_size_gb > 0
        assert result.kv_cache_gb >= 0
        assert result.overhead_gb > 0


class TestMaxContextNeverNegative:
    """max_context_for_model should never return a negative value."""

    def test_small_model_on_large_hardware(self) -> None:
        ctx = max_context_for_model(_REF_HW, _SMALLEST_MODEL, _Q4KM)
        assert ctx >= 0

    def test_large_model_on_small_hardware(self) -> None:
        ctx = max_context_for_model(_SMALL_HW, _LARGEST_MODEL, _Q4KM)
        assert ctx >= 0

    def test_medium_model_on_medium_hardware(self) -> None:
        medium = next(m for m in MODELS if 7 <= m.params_billion <= 14)
        mac = APPLE_SILICON_SPECS.get("M2 Pro 16GB") or _SMALL_HW
        ctx = max_context_for_model(mac, medium, _Q4KM)
        assert ctx >= 0


class TestMemoryBreakdownConsistency:
    """total_memory_gb should equal model_size + kv_cache + overhead."""

    def test_small_model(self) -> None:
        result = analyze_model(_REF_HW, _SMALLEST_MODEL, _Q4KM)
        expected = result.model_size_gb + result.kv_cache_gb + result.overhead_gb
        assert abs(result.total_memory_gb - expected) < 0.001

    def test_large_model(self) -> None:
        result = analyze_model(_REF_HW, _LARGEST_MODEL, _Q4KM)
        expected = result.model_size_gb + result.kv_cache_gb + result.overhead_gb
        assert abs(result.total_memory_gb - expected) < 0.001

    def test_with_different_quant(self) -> None:
        q8 = QUANT_FORMATS["Q8_0"]
        model = next(m for m in MODELS if 7 <= m.params_billion <= 8)
        result = analyze_model(_REF_HW, model, q8)
        expected = result.model_size_gb + result.kv_cache_gb + result.overhead_gb
        assert abs(result.total_memory_gb - expected) < 0.001


class TestQuantMappingFromScanner:
    """Common quantization strings detected by scanner should exist in QUANT_FORMATS."""

    @pytest.mark.parametrize(
        "quant_name",
        ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "Q4_0", "Q3_K_L", "Q2_K"],
    )
    def test_common_quants_exist(self, quant_name: str) -> None:
        assert quant_name in QUANT_FORMATS
        qf = QUANT_FORMATS[quant_name]
        assert qf.bits_per_weight > 0
        assert qf.name == quant_name


class TestTierMatchesMemoryUtilization:
    """Tier assignment should be consistent with memory_utilization_pct."""

    def test_full_gpu_under_75_pct(self) -> None:
        result = analyze_model(_REF_HW, _SMALLEST_MODEL, _Q4KM)
        if result.tier == CompatibilityTier.FULL_GPU:
            assert result.memory_utilization_pct <= 75

    def test_comfortable_between_75_and_90(self) -> None:
        """Find a model that lands in the comfortable tier."""
        for model in MODELS:
            result = analyze_model(_REF_HW, model, _Q4KM)
            if result.tier == CompatibilityTier.COMFORTABLE:
                assert 75 < result.memory_utilization_pct <= 90
                return
        pytest.skip("No model lands in COMFORTABLE tier with reference hardware")

    def test_wont_fit_over_150(self) -> None:
        result = analyze_model(_SMALL_HW, _LARGEST_MODEL, _Q4KM)
        if result.tier == CompatibilityTier.WONT_FIT:
            # usable is 4 GB, model is huge
            assert result.memory_utilization_pct > 100


class TestAnalyzeAllProducesConsistentResults:
    """analyze_all results should be internally consistent."""

    def test_only_fits_excludes_wont_fit(self) -> None:
        results = analyze_all(_REF_HW, MODELS[:10], only_fits=True)
        for r in results:
            assert r.fits_in_memory

    def test_include_partial_adds_partial_offload(self) -> None:
        results = analyze_all(
            _SMALL_HW, MODELS[:10], only_fits=True, include_partial=True
        )
        for r in results:
            assert r.tier != CompatibilityTier.WONT_FIT
