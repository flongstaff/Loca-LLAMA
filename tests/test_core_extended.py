"""Extended tests for core modules: hardware, quantization, scanner, templates."""

from __future__ import annotations

import dataclasses
from unittest.mock import patch, MagicMock

import pytest

from loca_llama.hardware import APPLE_SILICON_SPECS, MacSpec, detect_mac
from loca_llama.quantization import QUANT_FORMATS, QuantFormat, RECOMMENDED_FORMATS
from loca_llama.scanner import detect_quant, detect_family


# ══════════════════════════════════════════════════════════════════════════════
# HARDWARE
# ══════════════════════════════════════════════════════════════════════════════


class TestMacSpecProperties:
    def test_usable_memory_48gb(self):
        spec = APPLE_SILICON_SPECS["M4 Pro 48GB"]
        assert spec.usable_memory_gb == 44.0

    def test_usable_memory_8gb(self):
        spec = APPLE_SILICON_SPECS["M1 8GB"]
        assert spec.usable_memory_gb == 4.0

    def test_frozen_dataclass(self):
        spec = APPLE_SILICON_SPECS["M1 8GB"]
        with pytest.raises(dataclasses.FrozenInstanceError):
            spec.memory_gb = 999  # type: ignore[misc]

    def test_equality(self):
        a = MacSpec("Test", 8, 8, 16, 16, 100.0, 3.0)
        b = MacSpec("Test", 8, 8, 16, 16, 100.0, 3.0)
        assert a == b

    def test_hashable(self):
        spec = APPLE_SILICON_SPECS["M1 8GB"]
        d = {spec: "test"}
        assert d[spec] == "test"


class TestAppleSiliconSpecsData:
    def test_m1_family_present(self):
        assert any("M1 " in k for k in APPLE_SILICON_SPECS)

    def test_m2_family_present(self):
        assert any("M2 " in k for k in APPLE_SILICON_SPECS)

    def test_m3_family_present(self):
        assert any("M3 " in k for k in APPLE_SILICON_SPECS)

    def test_m4_family_present(self):
        assert any("M4 " in k for k in APPLE_SILICON_SPECS)

    def test_ultra_bandwidth_exceeds_max(self):
        """Ultra chips should have higher bandwidth than Max chips in same gen."""
        for gen in ["M1", "M2", "M3"]:
            ultra_keys = [k for k in APPLE_SILICON_SPECS if k.startswith(f"{gen} Ultra")]
            max_keys = [k for k in APPLE_SILICON_SPECS if k.startswith(f"{gen} Max")]
            if ultra_keys and max_keys:
                ultra_bw = max(APPLE_SILICON_SPECS[k].memory_bandwidth_gbs for k in ultra_keys)
                max_bw = max(APPLE_SILICON_SPECS[k].memory_bandwidth_gbs for k in max_keys)
                assert ultra_bw >= max_bw, f"{gen} Ultra bandwidth should >= Max"

    def test_all_specs_have_positive_bandwidth(self):
        for name, spec in APPLE_SILICON_SPECS.items():
            assert spec.memory_bandwidth_gbs > 0, f"{name} bandwidth should be > 0"

    def test_all_specs_have_positive_tflops(self):
        for name, spec in APPLE_SILICON_SPECS.items():
            assert spec.gpu_tflops > 0, f"{name} tflops should be > 0"

    def test_bandwidth_within_plausible_range(self):
        for name, spec in APPLE_SILICON_SPECS.items():
            assert 50 <= spec.memory_bandwidth_gbs <= 1000, f"{name} bandwidth out of range"


class TestDetectMac:
    @patch("loca_llama.hardware._sysctl")
    def test_apple_m4_pro_detected(self, mock_sysctl):
        def sysctl_side_effect(key):
            return {
                "machdep.cpu.brand_string": "Apple M4 Pro",
                "hw.memsize": str(48 * 1024**3),
                "hw.physicalcpu": "12",
            }.get(key, "")
        mock_sysctl.side_effect = sysctl_side_effect
        result = detect_mac()
        assert result is not None
        key, spec = result
        assert "M4 Pro" in key
        assert spec.memory_gb == 48

    @patch("loca_llama.hardware._sysctl")
    def test_non_apple_returns_none(self, mock_sysctl):
        mock_sysctl.return_value = "Intel Core i9"
        result = detect_mac()
        assert result is None

    @patch("loca_llama.hardware._sysctl")
    def test_empty_brand_returns_none(self, mock_sysctl):
        mock_sysctl.return_value = ""
        result = detect_mac()
        assert result is None

    @patch("loca_llama.hardware._sysctl")
    def test_missing_memsize_returns_none(self, mock_sysctl):
        def sysctl_side_effect(key):
            return {
                "machdep.cpu.brand_string": "Apple M4 Pro",
                "hw.memsize": "",
            }.get(key, "")
        mock_sysctl.side_effect = sysctl_side_effect
        result = detect_mac()
        assert result is None

    @patch("loca_llama.hardware._sysctl")
    def test_unknown_chip_returns_none(self, mock_sysctl):
        def sysctl_side_effect(key):
            return {
                "machdep.cpu.brand_string": "Apple M99 Ultra",
                "hw.memsize": str(1024 * 1024**3),
                "hw.physicalcpu": "64",
            }.get(key, "")
        mock_sysctl.side_effect = sysctl_side_effect
        result = detect_mac()
        assert result is None


# ══════════════════════════════════════════════════════════════════════════════
# QUANTIZATION
# ══════════════════════════════════════════════════════════════════════════════


class TestQuantFormatData:
    VALID_RATINGS = {"Low", "Fair", "Good", "Very Good", "Excellent", "Lossless"}

    def test_all_quality_ratings_from_valid_set(self):
        for name, qf in QUANT_FORMATS.items():
            assert qf.quality_rating in self.VALID_RATINGS, f"{name} has invalid rating"

    def test_fp16_has_highest_bpw(self):
        fp16 = QUANT_FORMATS["FP16"]
        for name, qf in QUANT_FORMATS.items():
            assert fp16.bits_per_weight >= qf.bits_per_weight

    def test_q2k_has_lowest_bpw(self):
        q2k = QUANT_FORMATS["Q2_K"]
        for name, qf in QUANT_FORMATS.items():
            assert q2k.bits_per_weight <= qf.bits_per_weight

    def test_fp16_is_lossless(self):
        assert QUANT_FORMATS["FP16"].quality_rating == "Lossless"

    def test_q2k_is_low(self):
        assert QUANT_FORMATS["Q2_K"].quality_rating == "Low"

    def test_frozen_dataclass(self):
        qf = QUANT_FORMATS["Q4_K_M"]
        with pytest.raises(dataclasses.FrozenInstanceError):
            qf.bits_per_weight = 99.0  # type: ignore[misc]

    def test_recommended_formats_exist(self):
        for name in RECOMMENDED_FORMATS:
            assert name in QUANT_FORMATS, f"Recommended format {name} not in QUANT_FORMATS"

    def test_all_have_positive_bpw(self):
        for name, qf in QUANT_FORMATS.items():
            assert qf.bits_per_weight > 0, f"{name} should have positive bpw"


# ══════════════════════════════════════════════════════════════════════════════
# SCANNER
# ══════════════════════════════════════════════════════════════════════════════


class TestDetectQuant:
    @pytest.mark.parametrize("filename,expected", [
        ("model-Q4_K_M.gguf", "Q4_K_M"),
        ("model-Q5_K_S.gguf", "Q5_K_S"),
        ("model-Q6_K.gguf", "Q6_K"),
        ("model-Q8_0.gguf", "Q8_0"),
        ("model-Q2_K.gguf", "Q2_K"),
        ("model-Q3_K_S.gguf", "Q3_K_S"),
        ("model-Q3_K_L.gguf", "Q3_K_L"),
        ("model-Q3_K_M.gguf", "Q3_K_M"),
        ("model-Q4_0.gguf", "Q4_0"),
        ("model-Q5_0.gguf", "Q5_0"),
        ("bartowski-Llama-3.1-8B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
    ])
    def test_standard_quants(self, filename: str, expected: str) -> None:
        assert detect_quant(filename) == expected

    def test_no_quant_in_filename(self):
        result = detect_quant("model.gguf")
        # Should return None or empty if no quant pattern found
        assert result is None or result == ""


class TestDetectFamily:
    @pytest.mark.parametrize("name,expected", [
        ("llama-3-8b", "Llama"),
        ("Qwen-2.5-14B", "Qwen"),
        ("mistral-7b-v0.1", "Mistral"),
        ("phi-3-mini", "Phi"),
        ("gemma-2-2b", "Gemma"),
    ])
    def test_known_families(self, name: str, expected: str) -> None:
        result = detect_family(name)
        assert result == expected, f"Expected {expected} for {name}, got {result}"

    def test_unknown_family(self):
        result = detect_family("totally-unknown-model-xyz")
        assert result is None or result == ""
