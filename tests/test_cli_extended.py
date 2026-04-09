"""Extended CLI tests: list-hw, list-models, list-quants, check, detail, max-context, scan, omlx-status."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from loca_llama.cli import (
    cmd_list_hw,
    cmd_list_models,
    cmd_list_quants,
    cmd_check,
    cmd_detail,
    cmd_max_context,
    cmd_scan,
    cmd_results,
    cmd_fetch_config,
    cmd_omlx_status,
    bar,
    format_size,
    format_context,
    format_tok_s,
    color_rating,
)
from loca_llama.hardware import APPLE_SILICON_SPECS
from loca_llama.models import MODELS
from loca_llama.quantization import QUANT_FORMATS


# ── Formatting helpers ────────────────────────────────────────────────────────


class TestFormatHelpers:
    def test_format_size_under_1gb(self):
        assert "MB" in format_size(0.5)

    def test_format_size_over_1gb(self):
        assert "GB" in format_size(10.0)

    def test_format_context_over_1024(self):
        assert format_context(8192) == "8K"

    def test_format_context_under_1024(self):
        assert format_context(512) == "512"

    def test_format_tok_s_none(self):
        assert "n/a" in format_tok_s(None)

    def test_format_tok_s_high(self):
        result = format_tok_s(50.0)
        assert "50.0" in result

    def test_format_tok_s_low(self):
        result = format_tok_s(5.0)
        assert "5.0" in result

    def test_bar_low_usage(self):
        result = bar(3.0, 10.0)
        assert "30%" in result

    def test_bar_high_usage(self):
        result = bar(9.0, 10.0)
        assert "90%" in result

    def test_bar_zero_total(self):
        result = bar(0.0, 0.0)
        assert "0%" in result

    def test_color_rating_values(self):
        for rating in ["Excellent", "Good", "Tight", "Very Tight", "Barely fits", "Bad"]:
            result = color_rating(rating)
            assert rating in result


# ── list-hw ───────────────────────────────────────────────────────────────────


class TestCmdListHw:
    def test_produces_header(self, capsys):
        cmd_list_hw()
        out = capsys.readouterr().out
        assert "Supported Apple Silicon" in out

    def test_shows_column_headers(self, capsys):
        cmd_list_hw()
        out = capsys.readouterr().out
        assert "CPU" in out
        assert "GPU" in out
        assert "RAM" in out

    def test_contains_m4_pro(self, capsys):
        cmd_list_hw()
        out = capsys.readouterr().out
        assert "M4 Pro" in out

    def test_lists_all_specs(self, capsys):
        cmd_list_hw()
        out = capsys.readouterr().out
        for name in list(APPLE_SILICON_SPECS.keys())[:5]:
            assert name in out


# ── list-models ───────────────────────────────────────────────────────────────


class TestCmdListModels:
    def test_produces_header(self, capsys):
        cmd_list_models()
        out = capsys.readouterr().out
        assert "LLM Model Database" in out

    def test_shows_column_headers(self, capsys):
        cmd_list_models()
        out = capsys.readouterr().out
        assert "Params" in out
        assert "License" in out

    def test_contains_known_model(self, capsys):
        cmd_list_models()
        out = capsys.readouterr().out
        assert "Qwen" in out or "Llama" in out


# ── list-quants ───────────────────────────────────────────────────────────────


class TestCmdListQuants:
    def test_produces_header(self, capsys):
        cmd_list_quants()
        out = capsys.readouterr().out
        assert "Quantization" in out

    def test_contains_q4km(self, capsys):
        cmd_list_quants()
        out = capsys.readouterr().out
        assert "Q4_K_M" in out


# ── check ─────────────────────────────────────────────────────────────────────


class TestCmdCheck:
    def test_valid_hw_produces_output(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model=None, family=None,
            quant=None, context=None, all=False,
        )
        cmd_check(args)
        out = capsys.readouterr().out
        assert "Compatibility" in out

    def test_with_family_filter(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model=None, family="Qwen",
            quant=None, context=None, all=False,
        )
        cmd_check(args)
        out = capsys.readouterr().out
        assert "Compatibility" in out

    def test_with_model_filter(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model="Qwen 2.5", family=None,
            quant=None, context=None, all=False,
        )
        cmd_check(args)
        out = capsys.readouterr().out
        assert "Compatibility" in out

    def test_with_all_flag(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model=None, family=None,
            quant=None, context=None, all=True,
        )
        cmd_check(args)
        out = capsys.readouterr().out
        assert "Compatibility" in out

    def test_no_models_match_exits(self):
        args = Namespace(
            hw="M4 Pro 48GB", model="Nonexistent99B", family=None,
            quant=None, context=None, all=False,
        )
        with pytest.raises(SystemExit) as exc:
            cmd_check(args)
        assert exc.value.code == 1

    @patch("loca_llama.cli.resolve_hw_or_detect", return_value=None)
    def test_unknown_hw_exits(self, _mock):
        args = Namespace(
            hw="M99 Ultra 1TB", model=None, family=None,
            quant=None, context=None, all=False,
        )
        with pytest.raises(SystemExit) as exc:
            cmd_check(args)
        assert exc.value.code == 1


# ── detail ────────────────────────────────────────────────────────────────────


class TestCmdDetail:
    def test_valid_model_produces_output(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model="Qwen 2.5 32B",
            quant="Q4_K_M", context=None,
        )
        cmd_detail(args)
        out = capsys.readouterr().out
        assert "Detailed Analysis" in out
        assert "Qwen 2.5 32B" in out

    def test_unknown_model_exits(self):
        args = Namespace(
            hw="M4 Pro 48GB", model="FakeModel99B",
            quant="Q4_K_M", context=None,
        )
        with pytest.raises(SystemExit) as exc:
            cmd_detail(args)
        assert exc.value.code == 1

    def test_unknown_quant_exits(self):
        args = Namespace(
            hw="M4 Pro 48GB", model="Qwen 2.5 32B",
            quant="Q99_ZZZ", context=None,
        )
        with pytest.raises(SystemExit) as exc:
            cmd_detail(args)
        assert exc.value.code == 1


# ── max-context ───────────────────────────────────────────────────────────────


class TestCmdMaxContext:
    def test_valid_params_produces_output(self, capsys):
        args = Namespace(
            hw="M4 Pro 48GB", model="Qwen 2.5 32B", quant="Q4_K_M",
        )
        cmd_max_context(args)
        out = capsys.readouterr().out
        assert "Max Context" in out

    def test_unknown_model_exits(self):
        args = Namespace(hw="M4 Pro 48GB", model="FakeModel", quant="Q4_K_M")
        with pytest.raises(SystemExit) as exc:
            cmd_max_context(args)
        assert exc.value.code == 1

    def test_unknown_quant_exits(self):
        args = Namespace(hw="M4 Pro 48GB", model="Qwen 2.5 32B", quant="Q99")
        with pytest.raises(SystemExit) as exc:
            cmd_max_context(args)
        assert exc.value.code == 1


# ── scan ──────────────────────────────────────────────────────────────────────


class TestCmdScan:
    def test_empty_scan_shows_no_models(self, capsys):
        args = Namespace(dir=None)
        with patch("loca_llama.scanner.scan_all", return_value=[]):
            cmd_scan(args)
        out = capsys.readouterr().out
        assert "No models found" in out

    def test_scan_with_mock_models(self, capsys):
        from loca_llama.scanner import LocalModel
        mock_model = LocalModel(
            name="test-model",
            path=Path("/tmp/test.gguf"),
            size_gb=4.0,
            format="gguf",
            source="lm-studio",
            quant="Q4_K_M",
            family="Llama",
            repo_id=None,
        )
        args = Namespace(dir=None)
        with patch("loca_llama.scanner.scan_all", return_value=[mock_model]):
            cmd_scan(args)
        out = capsys.readouterr().out
        assert "Local Models" in out
        assert "test-model" in out


# ── results ───────────────────────────────────────────────────────────────────


class TestCmdResults:
    def test_empty_results(self):
        args = Namespace(
            type=None, model=None, limit=50, compare=False, export=None,
        )
        with patch("loca_llama.benchmark_results.load_results", return_value=[]) as mock_load, \
             patch("loca_llama.benchmark_results.print_results_table") as mock_print:
            cmd_results(args)
            mock_print.assert_called_once_with([])

    def test_compare_flag(self):
        args = Namespace(
            type=None, model=None, limit=50, compare=True, export=None,
        )
        with patch("loca_llama.benchmark_results.load_results", return_value=[]) as mock_load, \
             patch("loca_llama.benchmark_results.print_comparison_table") as mock_compare:
            cmd_results(args)
            mock_compare.assert_called_once()


# ── omlx-status ───────────────────────────────────────────────────────────────


class TestCmdOmlxStatus:
    @patch("loca_llama.cli._get_omlx_admin")
    def test_healthy_server(self, mock_get_admin, capsys):
        client = MagicMock()
        client.get_health.return_value = {"status": "ok", "version": "1.0"}
        client.list_models.return_value = [
            {"id": "test-model", "status": "loaded", "memory_gb": 10}
        ]
        client.get_stats.return_value = {"throughput_tps": 50}
        mock_get_admin.return_value = client

        cmd_omlx_status(Namespace())
        out = capsys.readouterr().out
        assert "ok" in out
        assert "test-model" in out

    @patch("loca_llama.cli._get_omlx_admin")
    def test_health_check_fails(self, mock_get_admin, capsys):
        client = MagicMock()
        client.get_health.side_effect = Exception("connection refused")
        mock_get_admin.return_value = client

        cmd_omlx_status(Namespace())
        out = capsys.readouterr().out
        assert "Health check failed" in out


# ── fetch-config ──────────────────────────────────────────────────────────────


class TestCmdFetchConfig:
    def test_valid_repo(self, capsys):
        config = MagicMock()
        config.architecture = "LlamaForCausalLM"
        config.model_type = "llama"
        config.num_layers = 32
        config.num_attention_heads = 32
        config.num_kv_heads = 8
        config.head_dim = 128
        config.hidden_size = 4096
        config.vocab_size = 32000
        config.max_position_embeddings = 131072
        config.temperature = None
        config.top_p = None
        config.license = "MIT"

        args = Namespace(repo="meta-llama/Llama-3.1-8B", calc=False, quant="Q4_K_M", context=4096)
        with patch("loca_llama.hf_templates.fetch_hf_model_config", return_value=config):
            cmd_fetch_config(args)
        out = capsys.readouterr().out
        assert "HuggingFace Model Config" in out
        assert "LlamaForCausalLM" in out

    def test_invalid_repo_exits(self):
        args = Namespace(repo="nonexistent/repo", calc=False, quant="Q4_K_M", context=4096)
        with patch("loca_llama.hf_templates.fetch_hf_model_config", side_effect=ValueError("Not found")):
            with pytest.raises(SystemExit) as exc:
                cmd_fetch_config(args)
            assert exc.value.code == 1
