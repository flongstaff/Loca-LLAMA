"""Provider discovery and management endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from loca_llama.providers import (
    discover_providers,
    fetch_models_from_url,
    get_env_key_status,
    resolve_api_key,
    test_provider_url,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/providers", tags=["providers"])


# ── Response models ────────────────────────────────────────────────────

class ProviderResponse(BaseModel):
    name: str
    label: str
    url: str
    status: str
    models: list[str] = Field(default_factory=list)
    source: str
    port: int | None = None
    features: dict[str, Any] = Field(default_factory=dict)
    model_count: int = 0
    auth_error: str | None = None


class ProvidersListResponse(BaseModel):
    providers: list[ProviderResponse]
    count: int


class KeyStatusResponse(BaseModel):
    keys: dict[str, bool]


class TestRequest(BaseModel):
    api_url: str
    api_key_env: str | None = None


class TestResponse(BaseModel):
    ok: bool
    models: int = 0
    detail: str = ""


class FetchModelsRequest(BaseModel):
    api_url: str
    api_key_env: str | None = None


class ModelEntry(BaseModel):
    id: str
    pricing: dict[str, str] | None = None


class FetchModelsResponse(BaseModel):
    models: list[ModelEntry]


# ── Endpoints ──────────────────────────────────────────────────────────

@router.get("", response_model=ProvidersListResponse)
async def list_providers() -> ProvidersListResponse:
    """Discover all available providers (local + cloud)."""
    try:
        providers = await asyncio.to_thread(discover_providers)
    except Exception as e:
        logger.error("Provider discovery error: %s", e)
        raise HTTPException(status_code=500, detail="Provider discovery failed")

    results = [
        ProviderResponse(**p.to_dict())
        for p in providers
    ]
    return ProvidersListResponse(providers=results, count=len(results))


@router.get("/keys", response_model=KeyStatusResponse)
async def provider_keys() -> KeyStatusResponse:
    """Check which provider API key env vars are set (never exposes values)."""
    keys = await asyncio.to_thread(get_env_key_status)
    return KeyStatusResponse(keys=keys)


@router.post("/test", response_model=TestResponse)
async def test_connection(req: TestRequest) -> TestResponse:
    """Test connectivity to a provider URL."""
    api_key = None
    if req.api_key_env:
        api_key = await asyncio.to_thread(resolve_api_key, "", req.api_key_env)

    try:
        result = await asyncio.to_thread(test_provider_url, req.api_url, api_key)
    except Exception as e:
        return TestResponse(ok=False, detail=str(e))

    return TestResponse(**result)


@router.post("/fetch-models", response_model=FetchModelsResponse)
async def fetch_models(req: FetchModelsRequest) -> FetchModelsResponse:
    """Fetch model list from a provider."""
    api_key = None
    if req.api_key_env:
        api_key = await asyncio.to_thread(resolve_api_key, "", req.api_key_env)

    try:
        models = await asyncio.to_thread(fetch_models_from_url, req.api_url, api_key)
    except Exception as e:
        logger.error("Fetch models error: %s", e)
        raise HTTPException(status_code=502, detail=f"Failed to fetch models: {e}")

    return FetchModelsResponse(
        models=[ModelEntry(**m) for m in models]
    )
