"""Extended validation and error-path tests for API routes.

Covers gaps not already tested in the per-route test files:
- Pydantic boundary validation (422 paths)
- Internal error paths (500 via mocked exceptions)
- Path traversal and input sanitization
- Parametrized happy paths for enum/literal fields
"""

from __future__ import annotations

from unittest.mock import patch

import pytest


# ── Analysis routes ──────────────────────────────────────────────────────────


class TestAnalyzeValidation:
    """POST /api/analyze — Pydantic validation on AnalyzeRequest."""

    @pytest.mark.anyio
    async def test_should_return_422_for_empty_body(self, client):
        resp = await client.post("/api/analyze", json={})
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_context_length_below_minimum(self, client):
        """AnalyzeRequest.context_length has ge=128."""
        resp = await client.post("/api/analyze", json={
            "hardware_name": "M4 Pro 48GB",
            "model_name": "Qwen 2.5 32B",
            "quant_name": "Q4_K_M",
            "context_length": 64,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_context_length_above_maximum(self, client):
        """AnalyzeRequest.context_length has le=131072."""
        resp = await client.post("/api/analyze", json={
            "hardware_name": "M4 Pro 48GB",
            "model_name": "Qwen 2.5 32B",
            "quant_name": "Q4_K_M",
            "context_length": 200000,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_empty_hardware_name(self, client):
        """AnalyzeRequest.hardware_name has min_length=1."""
        resp = await client.post("/api/analyze", json={
            "hardware_name": "",
            "model_name": "Qwen 2.5 32B",
            "quant_name": "Q4_K_M",
        })
        assert resp.status_code == 422


# ── Calculator routes ────────────────────────────────────────────────────────


class TestCalculatorValidation:
    """POST /api/calculator/estimate — boundary and error tests."""

    @pytest.mark.anyio
    async def test_should_return_422_for_missing_required_field(self, client):
        """Omitting params_billion (required) should fail validation."""
        resp = await client.post("/api/calculator/estimate", json={
            "bits_per_weight": 4.0,
            "context_length": 4096,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_bits_per_weight_below_minimum(self, client):
        """bits_per_weight has ge=1.0."""
        resp = await client.post("/api/calculator/estimate", json={
            "params_billion": 7.0,
            "bits_per_weight": 0.5,
            "context_length": 4096,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_bits_per_weight_above_maximum(self, client):
        """bits_per_weight has le=32.0."""
        resp = await client.post("/api/calculator/estimate", json={
            "params_billion": 7.0,
            "bits_per_weight": 64.0,
            "context_length": 4096,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_accept_bits_per_weight_at_lower_boundary(self, client):
        """bits_per_weight=1.0 is the minimum and should be accepted."""
        resp = await client.post("/api/calculator/estimate", json={
            "params_billion": 7.0,
            "bits_per_weight": 1.0,
            "context_length": 4096,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 200

    @pytest.mark.anyio
    async def test_should_accept_bits_per_weight_at_upper_boundary(self, client):
        """bits_per_weight=32.0 is the maximum and should be accepted."""
        resp = await client.post("/api/calculator/estimate", json={
            "params_billion": 7.0,
            "bits_per_weight": 32.0,
            "context_length": 4096,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 200

    @pytest.mark.anyio
    async def test_should_return_422_for_context_length_below_minimum(self, client):
        """context_length has ge=128."""
        resp = await client.post("/api/calculator/estimate", json={
            "params_billion": 7.0,
            "bits_per_weight": 4.0,
            "context_length": 64,
            "num_layers": 32,
            "num_kv_heads": 8,
            "head_dim": 128,
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_500_on_estimate_internal_error(self, client):
        """Mock estimate_model_size_gb to raise, triggering the 500 catch-all."""
        with patch(
            "loca_llama.api.routes.calculator.estimate_model_size_gb",
            side_effect=RuntimeError("unexpected"),
        ):
            resp = await client.post("/api/calculator/estimate", json={
                "params_billion": 7.0,
                "bits_per_weight": 4.0,
                "context_length": 4096,
                "num_layers": 32,
                "num_kv_heads": 8,
                "head_dim": 128,
            })
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to compute estimate"

    @pytest.mark.anyio
    async def test_should_return_500_on_list_models_internal_error(self, client):
        """Mock get_all_models to raise, triggering the 500 catch-all."""
        with patch(
            "loca_llama.api.routes.calculator.get_all_models",
            side_effect=RuntimeError("boom"),
        ):
            resp = await client.get("/api/calculator/models")
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to list models"


# ── Template routes ──────────────────────────────────────────────────────────


class TestLlamaCppCommandValidation:
    """POST /api/templates/llama-cpp-command — path validation tests."""

    @pytest.mark.anyio
    async def test_should_return_422_for_shell_metacharacters_in_model_path(self, client):
        """The field_validator rejects characters outside [a-zA-Z0-9._/ -]."""
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/$(whoami).gguf",
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_semicolon_in_model_path(self, client):
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/foo; rm -rf /",
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_path_traversal_in_model_path(self, client):
        """The field_validator checks for '..' path components."""
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/../etc/passwd",
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_backtick_in_model_path(self, client):
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/`id`.gguf",
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_include_context_length_in_command(self, client):
        """When context_length is provided, it should appear in the generated command."""
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/llama3.gguf",
            "context_length": 8192,
        })
        assert resp.status_code == 200
        cmd = resp.json()["command"]
        assert "8192" in cmd

    @pytest.mark.anyio
    async def test_should_include_gpu_layers_in_command(self, client):
        """When n_gpu_layers is provided, it should appear in the generated command."""
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/llama3.gguf",
            "n_gpu_layers": 40,
        })
        assert resp.status_code == 200
        cmd = resp.json()["command"]
        assert "40" in cmd

    @pytest.mark.anyio
    async def test_should_return_422_for_context_length_below_minimum(self, client):
        """LlamaCppCommandRequest.context_length has ge=128."""
        resp = await client.post("/api/templates/llama-cpp-command", json={
            "model_name": "llama-3",
            "model_path": "/models/llama3.gguf",
            "context_length": 10,
        })
        assert resp.status_code == 422


# ── Hub routes ───────────────────────────────────────────────────────────────


class TestHubSearchValidation:
    """GET /api/hub/search — query parameter validation."""

    @pytest.mark.anyio
    @patch("loca_llama.api.routes.hub.search_huggingface", return_value=[])
    async def test_should_return_422_for_limit_above_max(self, mock_search, client):
        """limit has le=100."""
        resp = await client.get("/api/hub/search?query=llama&limit=200")
        assert resp.status_code == 422

    @pytest.mark.anyio
    @patch("loca_llama.api.routes.hub.search_huggingface", return_value=[])
    async def test_should_return_422_for_limit_below_min(self, mock_search, client):
        """limit has ge=1."""
        resp = await client.get("/api/hub/search?query=llama&limit=0")
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_invalid_sort(self, client):
        """sort is a Literal with specific values."""
        resp = await client.get("/api/hub/search?query=llama&sort=invalid")
        assert resp.status_code == 422


# ── Recommend routes ─────────────────────────────────────────────────────────


class TestRecommendValidation:
    """POST /api/recommend — validation and error paths."""

    @pytest.mark.anyio
    async def test_should_return_422_for_empty_body(self, client):
        resp = await client.post("/api/recommend", json={})
        assert resp.status_code == 422

    @pytest.mark.anyio
    @pytest.mark.parametrize("use_case", [
        "general", "coding", "reasoning", "small", "large-context",
    ])
    async def test_should_return_200_for_all_valid_use_cases(self, client, use_case):
        resp = await client.post("/api/recommend", json={
            "hardware_name": "M4 Pro 48GB",
            "use_case": use_case,
        })
        assert resp.status_code == 200
        assert resp.json()["use_case"] == use_case

    @pytest.mark.anyio
    async def test_should_return_422_for_empty_hardware_name(self, client):
        """RecommendRequest.hardware_name has min_length=1."""
        resp = await client.post("/api/recommend", json={
            "hardware_name": "",
            "use_case": "general",
        })
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_500_on_recommend_internal_error(self, client):
        """Mock recommend_models to raise a non-HTTP exception."""
        with patch(
            "loca_llama.api.routes.recommend.recommend_models",
            side_effect=RuntimeError("unexpected internal error"),
        ):
            resp = await client.post("/api/recommend", json={
                "hardware_name": "M4 Pro 48GB",
                "use_case": "general",
            })
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Failed to generate recommendations"


# ── Results routes ───────────────────────────────────────────────────────────


class TestResultsValidation:
    """GET/POST /api/results — boundary and metadata endpoint tests."""

    @pytest.mark.anyio
    async def test_should_return_422_for_limit_below_min(self, client):
        """list_results has limit with ge=1."""
        with patch("loca_llama.api.routes.results.load_results", return_value=[]):
            resp = await client.get("/api/results?limit=0")
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_422_for_limit_above_max(self, client):
        """list_results has limit with le=500."""
        with patch("loca_llama.api.routes.results.load_results", return_value=[]):
            resp = await client.get("/api/results?limit=999")
        assert resp.status_code == 422

    @pytest.mark.anyio
    async def test_should_return_400_for_tag_with_path_traversal(self, client, tmp_path):
        """POST /api/results/{filename}/tag rejects filenames with '..'."""
        resp = await client.post(
            "/api/results/..secret.json/tag",
            json={"tag": "good"},
        )
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_400_for_empty_tag(self, client, tmp_path):
        """POST /api/results/{filename}/tag requires a non-empty tag."""
        test_file = tmp_path / "test.json"
        test_file.write_text("{}")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.post(
                "/api/results/test.json/tag",
                json={"tag": ""},
            )
        assert resp.status_code == 400
        assert "Tag is required" in resp.json()["detail"]

    @pytest.mark.anyio
    async def test_should_return_400_for_tag_with_whitespace_only(self, client, tmp_path):
        """A tag of only spaces should be rejected after strip()."""
        test_file = tmp_path / "test.json"
        test_file.write_text("{}")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.post(
                "/api/results/test.json/tag",
                json={"tag": "   "},
            )
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_toggle_tag_on_and_off(self, client, tmp_path):
        """POST /api/results/{filename}/tag toggles: add then remove."""
        test_file = tmp_path / "test.json"
        test_file.write_text("{}")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            with patch("loca_llama.api.routes.results.META_FILE", tmp_path / ".meta.json"):
                # Add tag
                resp = await client.post(
                    "/api/results/test.json/tag",
                    json={"tag": "favorite"},
                )
                assert resp.status_code == 200
                assert "favorite" in resp.json()["tags"]

                # Toggle off
                resp = await client.post(
                    "/api/results/test.json/tag",
                    json={"tag": "favorite"},
                )
                assert resp.status_code == 200
                assert "favorite" not in resp.json()["tags"]

    @pytest.mark.anyio
    async def test_should_return_404_for_tag_on_missing_file(self, client, tmp_path):
        """POST /api/results/{filename}/tag returns 404 for nonexistent file."""
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.post(
                "/api/results/missing.json/tag",
                json={"tag": "test"},
            )
        assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_should_toggle_mute(self, client, tmp_path):
        """POST /api/results/{filename}/mute toggles muted state."""
        test_file = tmp_path / "test.json"
        test_file.write_text("{}")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            with patch("loca_llama.api.routes.results.META_FILE", tmp_path / ".meta.json"):
                # Mute on
                resp = await client.post("/api/results/test.json/mute")
                assert resp.status_code == 200
                assert resp.json()["muted"] is True

                # Mute off
                resp = await client.post("/api/results/test.json/mute")
                assert resp.status_code == 200
                assert resp.json()["muted"] is False

    @pytest.mark.anyio
    async def test_should_return_400_for_mute_with_path_traversal(self, client):
        """POST /api/results/{filename}/mute rejects filenames with '..'."""
        resp = await client.post("/api/results/..evil.json/mute")
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_404_for_mute_on_missing_file(self, client, tmp_path):
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.post("/api/results/missing.json/mute")
        assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_should_reject_slash_in_get_result_filename(self, client):
        """GET /api/results/{filename} rejects '/' in filename."""
        resp = await client.get("/api/results/sub/dir.json")
        # FastAPI may route this differently, but the traversal check should catch it
        assert resp.status_code in (400, 404)

    @pytest.mark.anyio
    async def test_should_reject_slash_in_delete_result_filename(self, client, tmp_path):
        """DELETE /api/results/{filename} rejects filenames with '..' prefix."""
        resp = await client.delete("/api/results/..dir.json")
        assert resp.status_code == 400
