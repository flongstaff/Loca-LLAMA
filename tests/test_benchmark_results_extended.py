"""Extended tests for benchmark_results.py.

Covers cost estimation edge cases, hardware detection mocking,
and save/load round-trip with field verification — without duplicating
tests from test_benchmark_results.py.
"""

from __future__ import annotations

import json
import platform as _platform
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from loca_llama.benchmark_results import (
    BenchmarkRecord,
    detect_hardware_string,
    estimate_cost_cents,
    save_result,
    load_results,
)


# ── Cost Estimation (Extended) ───────────────────────────────────────────────


class TestEstimateCostCentsExtended:
    """Extended edge cases for estimate_cost_cents."""

    def test_llama_cpp_runtime_is_free(self) -> None:
        assert estimate_cost_cents(5000, 2000, "llama.cpp", "some-model") == 0.0

    def test_litellm_runtime_is_free(self) -> None:
        """litellm is in _LOCAL_RUNTIMES, should be free."""
        assert estimate_cost_cents(5000, 2000, "litellm", "gpt-4o") == 0.0

    def test_claude_opus_pricing_correct(self) -> None:
        """Verify Claude Opus pricing math: $15/1M input + $75/1M output."""
        cost = estimate_cost_cents(1_000_000, 1_000_000, "openrouter", "claude-opus")
        # (1M * 15 + 1M * 75) / 1M * 100 cents = 9000 cents
        assert cost == pytest.approx(9000.0)

    def test_deepseek_is_cheapest_known_model(self) -> None:
        cost = estimate_cost_cents(1_000_000, 1_000_000, "openrouter", "deepseek")
        # (1M * 0.14 + 1M * 0.28) / 1M * 100 = 42 cents
        assert cost == pytest.approx(42.0)

    def test_partial_model_name_match(self) -> None:
        """Model name containing a pricing key should match."""
        cost = estimate_cost_cents(1000, 500, "openrouter", "my-gpt-4o-fine-tuned")
        assert cost > 0

    def test_cost_scales_linearly(self) -> None:
        cost_1x = estimate_cost_cents(1000, 1000, "openrouter", "gpt-4o")
        cost_10x = estimate_cost_cents(10000, 10000, "openrouter", "gpt-4o")
        assert cost_10x == pytest.approx(cost_1x * 10)

    def test_completion_only_tokens(self) -> None:
        """Zero prompt tokens, only completion tokens."""
        cost = estimate_cost_cents(0, 1_000_000, "openrouter", "gpt-4o")
        # 0 + 1M * 10 / 1M * 100 = 1000 cents
        assert cost == pytest.approx(1000.0)

    def test_prompt_only_tokens(self) -> None:
        """Zero completion tokens, only prompt tokens."""
        cost = estimate_cost_cents(1_000_000, 0, "openrouter", "gpt-4o")
        # 1M * 2.5 / 1M * 100 = 250 cents
        assert cost == pytest.approx(250.0)


# ── Hardware Detection (Extended) ────────────────────────────────────────────


class TestDetectHardwareStringExtended:
    """Extended hardware detection mocking scenarios."""

    def test_returns_chip_and_memory_when_detect_mac_succeeds(self) -> None:
        """When detect_mac returns a valid spec, format as 'Chip MemGB'."""
        mock_spec = MagicMock()
        mock_spec.chip = "M4 Pro"
        mock_spec.memory_gb = 48

        with patch(
            "loca_llama.hardware.detect_mac",
            return_value=("m4_pro_48", mock_spec),
        ):
            result = detect_hardware_string()

        assert result == "M4 Pro 48GB"

    def test_returns_machine_when_detect_mac_returns_none(self) -> None:
        """When detect_mac returns None, fall back."""
        with patch(
            "loca_llama.hardware.detect_mac",
            return_value=None,
        ):
            result = detect_hardware_string()

        assert isinstance(result, str)
        assert len(result) > 0

    def test_darwin_sysctl_fallback(self) -> None:
        """On macOS, if detect_mac fails, try sysctl."""
        with (
            patch("loca_llama.hardware.detect_mac", return_value=None),
            patch(
                "loca_llama.benchmark_results.platform.system",
                return_value="Darwin",
            ),
            patch("subprocess.check_output") as mock_sysctl,
        ):
            mock_sysctl.side_effect = lambda args, **kw: {
                "machdep.cpu.brand_string": "Apple M2 Max\n",
                "hw.memsize": str(32 * 1024**3) + "\n",
            }.get(args[2], "")

            result = detect_hardware_string()
            assert result == "M2 Max 32GB"

    def test_linux_falls_back_to_platform_machine(self) -> None:
        """On Linux, detect_mac fails and no sysctl, use platform.machine()."""
        with (
            patch("loca_llama.hardware.detect_mac", side_effect=ImportError),
            patch(
                "loca_llama.benchmark_results.platform.system",
                return_value="Linux",
            ),
            patch(
                "loca_llama.benchmark_results.platform.machine",
                return_value="x86_64",
            ),
        ):
            result = detect_hardware_string()
            assert result == "x86_64"


# ── Save / Load Round-Trip (Extended) ────────────────────────────────────────


class TestSaveLoadRoundTripExtended:
    """Extended round-trip tests verifying all field types survive serialization."""

    @pytest.fixture(autouse=True)
    def _patch_results_dirs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Redirect both RESULTS_DIR and LOCAL_RESULTS_DIR to tmp_path."""
        monkeypatch.setattr("loca_llama.benchmark_results.RESULTS_DIR", tmp_path)
        monkeypatch.setattr(
            "loca_llama.benchmark_results.LOCAL_RESULTS_DIR", tmp_path
        )
        self.results_dir = tmp_path

    def _make_record(self, **kwargs: object) -> BenchmarkRecord:
        defaults: dict = dict(type="speed", model="roundtrip-model", runtime="omlx")
        defaults.update(kwargs)
        return BenchmarkRecord(**defaults)

    def test_speed_metrics_round_trip(self) -> None:
        original = self._make_record(
            tokens_per_second=42.5,
            ttft_ms=120.0,
            total_time_ms=3500.0,
            prompt_tokens=500,
            generated_tokens=200,
        )
        save_result(original)
        loaded = load_results()
        assert len(loaded) == 1
        r = loaded[0]
        assert r.tokens_per_second == 42.5
        assert r.ttft_ms == 120.0
        assert r.total_time_ms == 3500.0
        assert r.prompt_tokens == 500
        assert r.generated_tokens == 200

    def test_settings_dict_round_trip(self) -> None:
        original = self._make_record(
            settings={
                "temperature": 0.7,
                "max_tokens": 2048,
                "context_length": 8192,
                "gpu_layers": 99,
            },
        )
        save_result(original)
        loaded = load_results()
        assert loaded[0].settings["temperature"] == 0.7
        assert loaded[0].settings["max_tokens"] == 2048

    def test_speed_percentiles_round_trip(self) -> None:
        original = self._make_record(
            speed_percentiles={
                "p50_tok_per_sec": 25.0,
                "p90_tok_per_sec": 28.0,
                "p50_ttft_ms": 120.0,
            },
        )
        save_result(original)
        loaded = load_results()
        assert loaded[0].speed_percentiles["p50_tok_per_sec"] == 25.0

    def test_cloud_comparison_round_trip(self) -> None:
        original = self._make_record(
            cloud_provider="claude",
            cloud_scores={"latency_ms": 500, "quality": 0.95},
        )
        save_result(original)
        loaded = load_results()
        assert loaded[0].cloud_provider == "claude"
        assert loaded[0].cloud_scores["quality"] == 0.95

    def test_file_content_is_indented_json(self) -> None:
        """Saved file should be pretty-printed JSON."""
        original = self._make_record()
        path = save_result(original)
        content = path.read_text()
        data = json.loads(content)
        assert isinstance(data, dict)
        # Indented JSON has newlines
        assert "\n" in content

    def test_timestamp_preserved_exactly(self) -> None:
        ts = 1700000000.0
        original = self._make_record(timestamp=ts)
        save_result(original)
        loaded = load_results()
        assert loaded[0].timestamp == ts
