"""Tests for provider discovery and management endpoints."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from loca_llama.providers import Provider


# ── Helpers ────────────────────────────────────────────────────────────────

MOCK_PREFIX = "loca_llama.api.routes.providers"


def _make_provider(name: str = "omlx", label: str = "oMLX") -> Provider:
    return Provider(
        name=name,
        label=label,
        url=f"http://localhost:8000",
        status="online",
        models=["model-a", "model-b"],
        source="local",
        port=8000,
        features={"thinking": True},
    )


# ── GET /api/providers ────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_list_providers_returns_discovered_providers(client):
    """Should return discovered providers with correct count and fields."""
    providers = [_make_provider("omlx", "oMLX"), _make_provider("ollama", "Ollama")]

    with patch(f"{MOCK_PREFIX}.discover_providers", return_value=providers):
        resp = await client.get("/api/providers")

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert len(data["providers"]) == 2

    first = data["providers"][0]
    assert first["name"] == "omlx"
    assert first["label"] == "oMLX"
    assert first["url"] == "http://localhost:8000"
    assert first["status"] == "online"
    assert first["source"] == "local"
    assert first["model_count"] == 2
    assert first["models"] == ["model-a", "model-b"]


@pytest.mark.anyio
async def test_list_providers_empty_when_none_discovered(client):
    """Should return 200 with count=0 when no providers found."""
    with patch(f"{MOCK_PREFIX}.discover_providers", return_value=[]):
        resp = await client.get("/api/providers")

    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 0
    assert data["providers"] == []


@pytest.mark.anyio
async def test_list_providers_500_on_discovery_error(client):
    """Should return 500 without leaking internal error details."""
    with patch(
        f"{MOCK_PREFIX}.discover_providers",
        side_effect=RuntimeError("socket timeout on port scan"),
    ):
        resp = await client.get("/api/providers")

    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail == "Provider discovery failed"
    assert "socket" not in detail


# ── GET /api/providers/keys ───────────────────────────────────────────────


@pytest.mark.anyio
async def test_provider_keys_returns_status(client):
    """Should return boolean status for each env key."""
    key_status = {"OPENAI_API_KEY": True, "ANTHROPIC_API_KEY": False}

    with patch(f"{MOCK_PREFIX}.get_env_key_status", return_value=key_status):
        resp = await client.get("/api/providers/keys")

    assert resp.status_code == 200
    data = resp.json()
    assert data["keys"]["OPENAI_API_KEY"] is True
    assert data["keys"]["ANTHROPIC_API_KEY"] is False


@pytest.mark.anyio
async def test_provider_keys_empty(client):
    """Should return 200 with empty dict when no keys configured."""
    with patch(f"{MOCK_PREFIX}.get_env_key_status", return_value={}):
        resp = await client.get("/api/providers/keys")

    assert resp.status_code == 200
    assert resp.json()["keys"] == {}


# ── POST /api/providers/test ──────────────────────────────────────────────


@pytest.mark.anyio
async def test_provider_test_connection_success(client):
    """Should return ok=True when provider is reachable."""
    result = {"ok": True, "models": 5, "detail": ""}

    with patch(f"{MOCK_PREFIX}.test_provider_url", return_value=result):
        resp = await client.post(
            "/api/providers/test",
            json={"api_url": "http://localhost:8000"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["models"] == 5


@pytest.mark.anyio
async def test_provider_test_connection_failure(client):
    """Should return ok=False with detail when connection fails."""
    with patch(
        f"{MOCK_PREFIX}.test_provider_url",
        side_effect=ConnectionError("Connection refused"),
    ):
        resp = await client.post(
            "/api/providers/test",
            json={"api_url": "http://localhost:9999"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is False
    assert "Connection refused" in data["detail"]


@pytest.mark.anyio
async def test_provider_test_with_api_key_env(client):
    """Should resolve env key and pass it to test_provider_url."""
    result = {"ok": True, "models": 3, "detail": ""}

    with (
        patch(
            f"{MOCK_PREFIX}.resolve_api_key",
            return_value="sk-test-123",
        ) as mock_resolve,
        patch(
            f"{MOCK_PREFIX}.test_provider_url",
            return_value=result,
        ) as mock_test,
    ):
        resp = await client.post(
            "/api/providers/test",
            json={
                "api_url": "http://api.example.com",
                "api_key_env": "MY_API_KEY",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    mock_resolve.assert_called_once_with("", "MY_API_KEY")
    mock_test.assert_called_once_with("http://api.example.com", "sk-test-123")


@pytest.mark.anyio
async def test_provider_test_missing_api_url_returns_422(client):
    """Should return 422 when api_url is missing from request body."""
    resp = await client.post("/api/providers/test", json={})
    assert resp.status_code == 422


# ── POST /api/providers/fetch-models ──────────────────────────────────────


@pytest.mark.anyio
async def test_fetch_models_returns_list(client):
    """Should return model list from provider."""
    models = [
        {"id": "llama-3-8b", "pricing": None},
        {"id": "qwen-32b", "pricing": {"prompt": "$0.01", "completion": "$0.02"}},
    ]

    with patch(f"{MOCK_PREFIX}.fetch_models_from_url", return_value=models):
        resp = await client.post(
            "/api/providers/fetch-models",
            json={"api_url": "http://localhost:8000"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert len(data["models"]) == 2
    assert data["models"][0]["id"] == "llama-3-8b"
    assert data["models"][1]["pricing"]["prompt"] == "$0.01"


@pytest.mark.anyio
async def test_fetch_models_with_api_key(client):
    """Should resolve env key and pass it to fetch_models_from_url."""
    models = [{"id": "gpt-4o", "pricing": None}]

    with (
        patch(
            f"{MOCK_PREFIX}.resolve_api_key",
            return_value="sk-cloud-key",
        ) as mock_resolve,
        patch(
            f"{MOCK_PREFIX}.fetch_models_from_url",
            return_value=models,
        ) as mock_fetch,
    ):
        resp = await client.post(
            "/api/providers/fetch-models",
            json={
                "api_url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
            },
        )

    assert resp.status_code == 200
    assert resp.json()["models"][0]["id"] == "gpt-4o"
    mock_resolve.assert_called_once_with("", "OPENAI_API_KEY")
    mock_fetch.assert_called_once_with("https://api.openai.com/v1", "sk-cloud-key")


@pytest.mark.anyio
async def test_fetch_models_502_on_error(client):
    """Should return 502 when model fetching fails."""
    with patch(
        f"{MOCK_PREFIX}.fetch_models_from_url",
        side_effect=Exception("upstream timeout"),
    ):
        resp = await client.post(
            "/api/providers/fetch-models",
            json={"api_url": "http://localhost:8000"},
        )

    assert resp.status_code == 502
    assert "Failed to fetch models" in resp.json()["detail"]


@pytest.mark.anyio
async def test_fetch_models_missing_api_url_returns_422(client):
    """Should return 422 when api_url is missing from request body."""
    resp = await client.post("/api/providers/fetch-models", json={})
    assert resp.status_code == 422
