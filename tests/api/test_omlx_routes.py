"""Integration tests for oMLX admin API routes (oMLX server mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def app():
    from loca_llama.api.app import create_app
    return create_app()


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as ac:
        yield ac


def _mock_omlx_client(
    health=None,
    models=None,
    stats=None,
    version="0.3.2",
) -> MagicMock:
    """Build a MagicMock oMLX client with sensible defaults."""
    mock = MagicMock()
    mock.get_health.return_value = health or {"status": "healthy", "version": version}
    mock.list_models.return_value = models if models is not None else [
        {"id": "Qwen3-Coder-8bit", "status": "loaded"},
    ]
    mock.get_stats.return_value = stats or {"throughput_tps": 42.0, "active_requests": 0}
    mock.get_server_version.return_value = version
    return mock


# ── GET /api/omlx/status ──────────────────────────────────────────────────────


class TestOmlxStatus:
    @pytest.mark.anyio
    async def test_should_return_200_with_health_models_stats(self, client):
        """GET /api/omlx/status returns health, models, and stats on success."""
        mock_omlx = _mock_omlx_client()
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "health" in data
        assert "models" in data
        assert "stats" in data

    @pytest.mark.anyio
    async def test_should_return_health_status_field(self, client):
        """GET /api/omlx/status health payload contains the status field."""
        mock_omlx = _mock_omlx_client(health={"status": "healthy", "version": "0.3.2"})
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/status")
        assert resp.json()["health"]["status"] == "healthy"

    @pytest.mark.anyio
    async def test_should_return_models_list(self, client):
        """GET /api/omlx/status models payload is a list."""
        mock_omlx = _mock_omlx_client(models=[{"id": "model-a"}, {"id": "model-b"}])
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/status")
        assert isinstance(resp.json()["models"], list)
        assert len(resp.json()["models"]) == 2

    @pytest.mark.anyio
    async def test_should_include_version_from_get_server_version(self, client):
        """GET /api/omlx/status version field comes from client.get_server_version()."""
        mock_omlx = _mock_omlx_client(version="1.2.3")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/status")
        assert resp.json()["version"] == "1.2.3"

    @pytest.mark.anyio
    async def test_should_return_503_when_omlx_not_available(self, client):
        """GET /api/omlx/status returns 503 when _get_omlx_client raises HTTPException."""
        with patch(
            "loca_llama.api.routes.omlx._get_omlx_client",
            side_effect=HTTPException(status_code=503, detail="oMLX not available"),
        ):
            resp = await client.get("/api/omlx/status")
        assert resp.status_code == 503

    @pytest.mark.anyio
    async def test_should_return_503_when_connection_fails(self, client):
        """GET /api/omlx/status returns 503 when oMLX server is unreachable."""
        with patch(
            "loca_llama.api.routes.omlx._get_omlx_client",
            side_effect=ConnectionRefusedError("connection refused"),
        ):
            resp = await client.get("/api/omlx/status")
        assert resp.status_code == 503

    @pytest.mark.anyio
    async def test_should_return_502_when_api_call_fails(self, client):
        """GET /api/omlx/status returns 502 when a downstream API call raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.get_health.side_effect = OmlxApiError("unexpected response")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/status")
        assert resp.status_code == 502


# ── GET /api/omlx/models ──────────────────────────────────────────────────────


class TestOmlxModels:
    @pytest.mark.anyio
    async def test_should_return_200_with_models_list(self, client):
        """GET /api/omlx/models returns 200 with a models key."""
        mock_omlx = _mock_omlx_client(models=[{"id": "model-a", "status": "loaded"}])
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/models")
        assert resp.status_code == 200
        assert "models" in resp.json()

    @pytest.mark.anyio
    async def test_should_return_all_model_entries(self, client):
        """GET /api/omlx/models returns every model the client reports."""
        model_list = [
            {"id": "model-a", "status": "loaded"},
            {"id": "model-b", "status": "unloaded"},
        ]
        mock_omlx = _mock_omlx_client(models=model_list)
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/models")
        assert len(resp.json()["models"]) == 2

    @pytest.mark.anyio
    async def test_should_return_empty_list_when_no_models(self, client):
        """GET /api/omlx/models returns an empty list when no models are registered."""
        mock_omlx = _mock_omlx_client(models=[])
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/models")
        assert resp.json()["models"] == []

    @pytest.mark.anyio
    async def test_should_return_502_when_list_models_fails(self, client):
        """GET /api/omlx/models returns 502 when the client raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.list_models.side_effect = OmlxApiError("server error")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.get("/api/omlx/models")
        assert resp.status_code == 502


# ── POST /api/omlx/models/{id}/load ──────────────────────────────────────────


class TestOmlxLoadModel:
    @pytest.mark.anyio
    async def test_should_return_200_on_successful_load(self, client):
        """POST /api/omlx/models/{id}/load returns 200 with client result."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.load_model.return_value = {"status": "loaded", "model_id": "model-a"}
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/models/model-a/load")
        assert resp.status_code == 200

    @pytest.mark.anyio
    async def test_should_pass_model_id_to_client(self, client):
        """POST /api/omlx/models/{id}/load passes the path model_id to client.load_model."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.load_model.return_value = {"status": "loaded"}
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            await client.post("/api/omlx/models/Qwen3-Coder-8bit/load")
        mock_omlx.load_model.assert_called_once_with("Qwen3-Coder-8bit")

    @pytest.mark.anyio
    async def test_should_return_400_when_load_raises_omlx_api_error(self, client):
        """POST /api/omlx/models/{id}/load returns 400 when client raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.load_model.side_effect = OmlxApiError("model not found")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/models/nonexistent/load")
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_client_result_body(self, client):
        """POST /api/omlx/models/{id}/load returns the full client result dict."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.load_model.return_value = {"status": "loaded", "vram_mb": 16000}
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/models/model-a/load")
        assert resp.json()["vram_mb"] == 16000


# ── POST /api/omlx/models/{id}/unload ────────────────────────────────────────


class TestOmlxUnloadModel:
    @pytest.mark.anyio
    async def test_should_return_200_on_successful_unload(self, client):
        """POST /api/omlx/models/{id}/unload returns 200 with client result."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.unload_model.return_value = {"status": "unloaded"}
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/models/model-a/unload")
        assert resp.status_code == 200

    @pytest.mark.anyio
    async def test_should_pass_model_id_to_client(self, client):
        """POST /api/omlx/models/{id}/unload passes the path model_id to client.unload_model."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.unload_model.return_value = {"status": "unloaded"}
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            await client.post("/api/omlx/models/Qwen3-Coder-8bit/unload")
        mock_omlx.unload_model.assert_called_once_with("Qwen3-Coder-8bit")

    @pytest.mark.anyio
    async def test_should_return_400_when_unload_raises_omlx_api_error(self, client):
        """POST /api/omlx/models/{id}/unload returns 400 when client raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.unload_model.side_effect = OmlxApiError("model not loaded")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/models/model-a/unload")
        assert resp.status_code == 400


# ── POST /api/omlx/perf ───────────────────────────────────────────────────────


class TestOmlxPerf:
    @pytest.mark.anyio
    async def test_should_return_200_with_bench_id(self, client):
        """POST /api/omlx/perf returns 200 with a bench_id field."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.return_value = "bench-abc-123"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/perf", params={"model_id": "Qwen3-Coder-8bit"})
        assert resp.status_code == 200
        assert resp.json()["bench_id"] == "bench-abc-123"

    @pytest.mark.anyio
    async def test_should_return_running_status(self, client):
        """POST /api/omlx/perf returns status 'running' immediately."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.return_value = "bench-xyz"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/perf", params={"model_id": "model-a"})
        assert resp.json()["status"] == "running"

    @pytest.mark.anyio
    async def test_should_return_model_id_in_response(self, client):
        """POST /api/omlx/perf echoes the model_id in the response."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.return_value = "bench-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/perf", params={"model_id": "qwen-32b"})
        assert resp.json()["model_id"] == "qwen-32b"

    @pytest.mark.anyio
    async def test_should_pass_generation_length_to_client(self, client):
        """POST /api/omlx/perf passes generation_length to start_perf_benchmark."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.return_value = "bench-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            await client.post(
                "/api/omlx/perf",
                params={"model_id": "model-a", "generation_length": 256},
            )
        call_args = mock_omlx.start_perf_benchmark.call_args
        assert call_args[0][2] == 256  # third positional arg = generation_length

    @pytest.mark.anyio
    async def test_should_return_400_when_start_raises_value_error(self, client):
        """POST /api/omlx/perf returns 400 when client raises ValueError."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.side_effect = ValueError("invalid prompt length")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/perf", params={"model_id": "model-a"})
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_400_when_start_raises_omlx_api_error(self, client):
        """POST /api/omlx/perf returns 400 when client raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.side_effect = OmlxApiError("benchmark already running")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post("/api/omlx/perf", params={"model_id": "model-a"})
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_503_when_client_not_available(self, client):
        """POST /api/omlx/perf returns 503 when _get_omlx_client raises HTTPException."""
        with patch(
            "loca_llama.api.routes.omlx._get_omlx_client",
            side_effect=HTTPException(status_code=503, detail="not available"),
        ):
            resp = await client.post("/api/omlx/perf", params={"model_id": "model-a"})
        assert resp.status_code == 503

    @pytest.mark.anyio
    async def test_should_use_default_prompt_lengths_when_not_specified(self, client):
        """POST /api/omlx/perf uses [1024, 4096] prompt_lengths when none are provided."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_perf_benchmark.return_value = "bench-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            await client.post("/api/omlx/perf", params={"model_id": "model-a"})
        call_args = mock_omlx.start_perf_benchmark.call_args
        assert call_args[0][1] == [1024, 4096]


# ── POST /api/omlx/intelligence ───────────────────────────────────────────────


class TestOmlxIntelligence:
    @pytest.mark.anyio
    async def test_should_return_200_with_bench_id(self, client):
        """POST /api/omlx/intelligence returns 200 with a bench_id field."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.return_value = "eval-abc-123"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "Qwen3-Coder-8bit"}
            )
        assert resp.status_code == 200
        assert resp.json()["bench_id"] == "eval-abc-123"

    @pytest.mark.anyio
    async def test_should_return_running_status(self, client):
        """POST /api/omlx/intelligence returns status 'running' immediately."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.return_value = "eval-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "model-a"}
            )
        assert resp.json()["status"] == "running"

    @pytest.mark.anyio
    async def test_should_return_model_id_in_response(self, client):
        """POST /api/omlx/intelligence echoes the model_id in the response."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.return_value = "eval-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "qwen-32b"}
            )
        assert resp.json()["model_id"] == "qwen-32b"

    @pytest.mark.anyio
    async def test_should_use_default_benchmarks_when_none_specified(self, client):
        """POST /api/omlx/intelligence uses {'mmlu': 100, 'gsm8k': 100} by default."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.return_value = "eval-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            await client.post("/api/omlx/intelligence", params={"model_id": "model-a"})
        call_args = mock_omlx.start_eval_benchmark.call_args
        assert call_args[0][1] == {"mmlu": 100, "gsm8k": 100}

    @pytest.mark.anyio
    async def test_should_pass_custom_benchmarks_to_client(self, client):
        """POST /api/omlx/intelligence forwards custom benchmarks dict to client."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.return_value = "eval-1"
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            # benchmarks is the raw body dict for this route (dict[str, int] | None)
            await client.post(
                "/api/omlx/intelligence",
                params={"model_id": "model-a"},
                content='{"arc_challenge": 50}',
                headers={"Content-Type": "application/json"},
            )
        call_args = mock_omlx.start_eval_benchmark.call_args
        assert call_args[0][1] == {"arc_challenge": 50}

    @pytest.mark.anyio
    async def test_should_return_400_when_start_raises_omlx_api_error(self, client):
        """POST /api/omlx/intelligence returns 400 when client raises OmlxApiError."""
        from loca_llama.omlx_client import OmlxApiError
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.side_effect = OmlxApiError("eval already running")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "model-a"}
            )
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_400_when_start_raises_value_error(self, client):
        """POST /api/omlx/intelligence returns 400 when client raises ValueError."""
        mock_omlx = _mock_omlx_client()
        mock_omlx.start_eval_benchmark.side_effect = ValueError("invalid benchmark name")
        with patch("loca_llama.api.routes.omlx._get_omlx_client", return_value=mock_omlx):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "model-a"}
            )
        assert resp.status_code == 400

    @pytest.mark.anyio
    async def test_should_return_503_when_client_not_available(self, client):
        """POST /api/omlx/intelligence returns 503 when oMLX is not reachable."""
        with patch(
            "loca_llama.api.routes.omlx._get_omlx_client",
            side_effect=HTTPException(status_code=503, detail="not available"),
        ):
            resp = await client.post(
                "/api/omlx/intelligence", params={"model_id": "model-a"}
            )
        assert resp.status_code == 503
