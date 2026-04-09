"""Tests for the interactive TUI module."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from loca_llama.analyzer import CompatibilityTier
from loca_llama.hardware import APPLE_SILICON_SPECS, MacSpec
from loca_llama.interactive import (
    bar,
    color_speed,
    format_context,
    format_size,
    source_badge,
    tier_badge,
    BOLD,
    DIM,
    GREEN,
    RED,
    RESET,
    YELLOW,
)


# ── format_size ─────────────────────────────────────────────────────────────


class TestFormatSize:
    """format_size converts GB values to human-readable strings."""

    def test_should_show_megabytes_when_under_one_gb(self):
        assert format_size(0.5) == "512 MB"

    def test_should_show_megabytes_for_small_fractions(self):
        assert format_size(0.25) == "256 MB"

    def test_should_show_gigabytes_when_at_one_gb(self):
        assert format_size(1.0) == "1.0 GB"

    def test_should_show_gigabytes_when_over_one_gb(self):
        assert format_size(7.5) == "7.5 GB"

    def test_should_show_gigabytes_for_large_values(self):
        assert format_size(48.0) == "48.0 GB"

    def test_should_show_zero_megabytes_for_zero(self):
        assert format_size(0) == "0 MB"


# ── format_context ──────────────────────────────────────────────────────────


class TestFormatContext:
    """format_context shows K notation for values >= 1024."""

    def test_should_show_k_notation_for_large_values(self):
        assert format_context(8192) == "8K"

    def test_should_show_k_notation_at_boundary(self):
        assert format_context(1024) == "1K"

    def test_should_show_raw_number_below_boundary(self):
        assert format_context(512) == "512"

    def test_should_show_raw_number_for_small_values(self):
        assert format_context(128) == "128"

    def test_should_truncate_k_notation_via_integer_division(self):
        # 4096 // 1024 == 4
        assert format_context(4096) == "4K"


# ── tier_badge ──────────────────────────────────────────────────────────────


class TestTierBadge:
    """tier_badge returns ANSI-formatted badge for each compatibility tier."""

    def test_should_return_badge_for_full_gpu(self):
        result = tier_badge(CompatibilityTier.FULL_GPU)
        assert "FULL GPU" in result

    def test_should_return_badge_for_comfortable(self):
        result = tier_badge(CompatibilityTier.COMFORTABLE)
        assert "Comfortable" in result

    def test_should_return_badge_for_tight_fit(self):
        result = tier_badge(CompatibilityTier.TIGHT_FIT)
        assert "Tight Fit" in result

    def test_should_return_badge_for_partial_offload(self):
        result = tier_badge(CompatibilityTier.PARTIAL_OFFLOAD)
        assert "Partial Offload" in result

    def test_should_return_badge_for_wont_fit(self):
        result = tier_badge(CompatibilityTier.WONT_FIT)
        assert "Won't Fit" in result

    def test_should_contain_reset_code_for_all_tiers(self):
        for tier in CompatibilityTier:
            assert RESET in tier_badge(tier)


# ── bar ─────────────────────────────────────────────────────────────────────


class TestBar:
    """bar returns a colored progress bar string."""

    def test_should_show_green_when_under_60_percent(self):
        result = bar(10, 48)
        assert GREEN in result
        assert "%" in result

    def test_should_show_yellow_when_between_60_and_80_percent(self):
        result = bar(35, 48)
        assert YELLOW in result

    def test_should_show_red_when_over_80_percent(self):
        result = bar(45, 48)
        assert RED in result

    def test_should_cap_at_100_percent(self):
        result = bar(100, 48)
        assert "100%" in result

    def test_should_handle_zero_total_gracefully(self):
        result = bar(10, 0)
        assert "0%" in result

    def test_should_contain_bar_characters(self):
        result = bar(24, 48)
        assert "█" in result
        assert "░" in result


# ── color_speed ─────────────────────────────────────────────────────────────


class TestColorSpeed:
    """color_speed returns ANSI-colored speed string based on thresholds."""

    def test_should_show_green_for_fast_speeds(self):
        result = color_speed(50.0)
        assert GREEN in result
        assert "50.0 tok/s" in result

    def test_should_show_green_at_30_boundary(self):
        result = color_speed(30.0)
        assert GREEN in result

    def test_should_show_yellow_for_medium_speeds(self):
        result = color_speed(15.0)
        assert YELLOW in result
        assert "15.0 tok/s" in result

    def test_should_show_red_for_slow_speeds(self):
        result = color_speed(5.0)
        assert RED in result
        assert "5.0 tok/s" in result

    def test_should_show_red_below_10_boundary(self):
        result = color_speed(9.9)
        assert RED in result


# ── source_badge ────────────────────────────────────────────────────────────


class TestSourceBadge:
    """source_badge returns formatted badge for known and unknown sources."""

    def test_should_return_lm_studio_badge(self):
        result = source_badge("lm-studio")
        assert "LM Studio" in result

    def test_should_return_llama_cpp_badge(self):
        result = source_badge("llama.cpp")
        assert "llama.cpp" in result

    def test_should_return_hf_badge(self):
        result = source_badge("huggingface")
        assert "HF" in result

    def test_should_return_mlx_badge(self):
        result = source_badge("mlx-community")
        assert "MLX" in result

    def test_should_return_custom_badge(self):
        result = source_badge("custom")
        assert "custom" in result

    def test_should_return_fallback_for_unknown_source(self):
        result = source_badge("ollama")
        assert "ollama" in result
        assert DIM in result


# ── select_hardware ─────────────────────────────────────────────────────────


class TestSelectHardware:
    """select_hardware handles auto-detect and manual selection flows."""

    @patch("loca_llama.interactive.prompt_yes_no", return_value=True)
    @patch("loca_llama.interactive.detect_mac")
    def test_should_return_detected_mac_when_accepted(
        self, mock_detect, mock_yes_no, capsys
    ):
        spec = APPLE_SILICON_SPECS["M4 Pro 48GB"]
        mock_detect.return_value = ("M4 Pro 48GB", spec)

        from loca_llama.interactive import select_hardware

        result = select_hardware()

        assert result is spec
        mock_detect.assert_called_once()
        mock_yes_no.assert_called_once()

    @patch("loca_llama.interactive.prompt_choice")
    @patch("loca_llama.interactive.prompt_yes_no", return_value=False)
    @patch("loca_llama.interactive.detect_mac")
    def test_should_allow_manual_selection_when_detect_declined(
        self, mock_detect, mock_yes_no, mock_choice, capsys
    ):
        spec = APPLE_SILICON_SPECS["M4 Pro 48GB"]
        mock_detect.return_value = ("M4 Pro 48GB", spec)

        # First prompt_choice picks chip family, second picks memory config
        # Return values depend on the order of families built from APPLE_SILICON_SPECS.
        # We pick index 0 for both to select the first chip and first config.
        mock_choice.side_effect = [0, 0]

        from loca_llama.interactive import select_hardware

        result = select_hardware()

        assert result is not None
        assert isinstance(result, MacSpec)

    @patch("loca_llama.interactive.prompt_choice")
    @patch("loca_llama.interactive.detect_mac", return_value=None)
    def test_should_go_to_manual_selection_when_no_detect(
        self, mock_detect, mock_choice, capsys
    ):
        mock_choice.side_effect = [0, 0]

        from loca_llama.interactive import select_hardware

        result = select_hardware()

        assert result is not None
        assert isinstance(result, MacSpec)
        mock_detect.assert_called_once()

    @patch("loca_llama.interactive.prompt_choice", return_value=None)
    @patch("loca_llama.interactive.detect_mac", return_value=None)
    def test_should_return_none_when_user_cancels(
        self, mock_detect, mock_choice
    ):
        from loca_llama.interactive import select_hardware

        result = select_hardware()

        assert result is None


# ── main_interactive ────────────────────────────────────────────────────────


class TestMainInteractive:
    """main_interactive exits cleanly when user selects Exit."""

    @patch("loca_llama.interactive.get_memory_sample")
    @patch("loca_llama.interactive.detect_all_runtimes", return_value=[])
    @patch("loca_llama.interactive.clear_screen")
    @patch("loca_llama.interactive.print_banner")
    @patch("loca_llama.interactive.prompt_choice")
    @patch("loca_llama.interactive.select_hardware")
    def test_should_exit_when_exit_option_selected(
        self,
        mock_hw,
        mock_choice,
        mock_banner,
        mock_clear,
        mock_runtimes,
        mock_memory,
        capsys,
    ):
        spec = APPLE_SILICON_SPECS["M4 Pro 48GB"]
        mock_hw.return_value = spec

        # First call in the while loop selects "Exit" (index 6)
        mock_choice.return_value = 6

        mem_sample = MagicMock()
        mem_sample.usage_pct = 50.0
        mem_sample.used_gb = 24.0
        mem_sample.total_gb = 48.0
        mock_memory.return_value = mem_sample

        from loca_llama.interactive import main_interactive

        main_interactive()

        captured = capsys.readouterr()
        assert "Goodbye" in captured.out

    @patch("loca_llama.interactive.select_hardware", return_value=None)
    @patch("loca_llama.interactive.clear_screen")
    @patch("loca_llama.interactive.print_banner")
    def test_should_exit_when_no_hardware_selected(
        self, mock_banner, mock_clear, mock_hw
    ):
        from loca_llama.interactive import main_interactive

        with pytest.raises(SystemExit) as exc_info:
            main_interactive()

        assert exc_info.value.code == 0
