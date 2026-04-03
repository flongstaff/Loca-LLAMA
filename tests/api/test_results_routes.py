"""Tests for results API routes — list, get, delete, scorecards, path traversal."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient

from loca_llama.api.app import create_app
from loca_llama.benchmark_results import BenchmarkRecord


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as ac:
        yield ac


def _make_record(**overrides) -> BenchmarkRecord:
    defaults = {
        "type": "speed",
        "model": "test-model",
        "runtime": "omlx",
        "tokens_per_second": 42.0,
        "ttft_ms": 100.0,
        "total_time_ms": 5000.0,
        "timestamp": 1700000000.0,
        "hardware": "M4 Pro 48GB",
    }
    defaults.update(overrides)
    return BenchmarkRecord(**defaults)


# ── GET /api/results ─────────────────────────────────────────────────


class TestListResults:
    @pytest.mark.anyio
    async def test_should_return_empty_list_when_no_results(self, client):
        with patch("loca_llama.api.routes.results.load_results", return_value=[]):
            resp = await client.get("/api/results")
        assert resp.status_code == 200
        data = resp.json()
        assert data["results"] == []
        assert data["total"] == 0

    @pytest.mark.anyio
    async def test_should_return_results_with_metrics(self, client):
        rec = _make_record()
        with patch("loca_llama.api.routes.results.load_results", return_value=[rec]):
            resp = await client.get("/api/results")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        result = data["results"][0]
        assert result["model"] == "test-model"
        assert result["type"] == "speed"
        assert result["metrics"]["tokens_per_second"] == 42.0

    @pytest.mark.anyio
    async def test_should_handle_load_failure_with_500(self, client):
        with patch("loca_llama.api.routes.results.load_results", side_effect=OSError("disk error")):
            resp = await client.get("/api/results")
        assert resp.status_code == 500


# ── GET /api/results/scorecards ──────────────────────────────────────


class TestGetScorecards:
    @pytest.mark.anyio
    async def test_should_return_empty_scorecards(self, client):
        with patch("loca_llama.api.routes.results.load_scorecards", return_value=[]):
            resp = await client.get("/api/results/scorecards")
        assert resp.status_code == 200
        assert resp.json()["scorecards"] == []

    @pytest.mark.anyio
    async def test_should_handle_load_failure_with_500(self, client):
        with patch("loca_llama.api.routes.results.load_scorecards", side_effect=RuntimeError("fail")):
            resp = await client.get("/api/results/scorecards")
        assert resp.status_code == 500


# ── GET /api/results/{filename} ──────────────────────────────────────


class TestGetResult:
    @pytest.mark.anyio
    async def test_should_reject_path_traversal_with_dots(self, client):
        # Dots in filename should be rejected by the traversal check
        resp = await client.get("/api/results/..secret.json")
        assert resp.status_code == 400
        assert "Invalid filename" in resp.json()["detail"]

    @pytest.mark.anyio
    async def test_should_return_404_for_missing_file(self, client, tmp_path):
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.get("/api/results/nonexistent.json")
        assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_should_return_file_contents(self, client, tmp_path):
        test_data = {"type": "speed", "model": "test"}
        (tmp_path / "test.json").write_text(json.dumps(test_data))
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.get("/api/results/test.json")
        assert resp.status_code == 200
        assert resp.json() == test_data

    @pytest.mark.anyio
    async def test_should_reject_non_json_suffix(self, client, tmp_path):
        (tmp_path / "test.txt").write_text("hello")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.get("/api/results/test.txt")
        assert resp.status_code == 404


# ── DELETE /api/results/{filename} ───────────────────────────────────


class TestDeleteResult:
    @pytest.mark.anyio
    async def test_should_delete_existing_file(self, client, tmp_path):
        (tmp_path / "test.json").write_text("{}")
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.delete("/api/results/test.json")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"
        assert not (tmp_path / "test.json").exists()

    @pytest.mark.anyio
    async def test_should_return_404_for_missing_file(self, client, tmp_path):
        with patch("loca_llama.api.routes.results.RESULTS_DIR", tmp_path):
            resp = await client.delete("/api/results/gone.json")
        assert resp.status_code == 404

    @pytest.mark.anyio
    async def test_should_reject_path_traversal(self, client, tmp_path):
        # Dots in filename should be rejected
        resp = await client.delete("/api/results/..secret.json")
        assert resp.status_code == 400


# ── GET /api/results/models ──────────────────────────────────────────


class TestListModels:
    @pytest.mark.anyio
    async def test_should_return_empty_when_no_results(self, client):
        with patch("loca_llama.api.routes.results.load_results", return_value=[]):
            resp = await client.get("/api/results/models")
        assert resp.status_code == 200
        assert resp.json()["models"] == []

    @pytest.mark.anyio
    async def test_should_aggregate_model_info(self, client):
        records = [
            _make_record(type="speed", model="model-a"),
            _make_record(type="quality", model="model-a"),
            _make_record(type="speed", model="model-b"),
        ]
        with patch("loca_llama.api.routes.results.load_results", return_value=records):
            resp = await client.get("/api/results/models")
        data = resp.json()
        assert len(data["models"]) == 2
        model_a = next(m for m in data["models"] if m["model"] == "model-a")
        assert sorted(model_a["types"]) == ["quality", "speed"]
        assert model_a["run_count"] == 2
