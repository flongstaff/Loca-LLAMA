"""Tests that API response shapes match frontend JS expectations.

Each test validates field presence and types for endpoints consumed
by the frontend modules (main.js, mymac.js, calculator.js, providers.js).
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import pytest

from loca_llama.hardware import APPLE_SILICON_SPECS


# ── /api/hardware/detect (main.js footer) ────────────────────────────


@pytest.mark.anyio
async def test_hardware_detect_has_detected_field(client):
    """Should return a 'detected' bool — main.js checks this first."""
    resp = await client.get("/api/hardware/detect")
    assert resp.status_code == 200
    data = resp.json()

    assert "detected" in data
    assert isinstance(data["detected"], bool)


@pytest.mark.anyio
async def test_hardware_detect_includes_chip_when_detected(client):
    """Should include chip and memory_gb when detection succeeds."""
    resp = await client.get("/api/hardware/detect")
    data = resp.json()

    if data["detected"]:
        assert isinstance(data.get("chip"), str)
        assert isinstance(data.get("memory_gb"), (int, float))


# ── /api/hardware (mymac.js stats strip) ─────────────────────────────


@pytest.mark.anyio
async def test_hardware_list_shape(client):
    """Should return hardware list with fields mymac.js renders."""
    resp = await client.get("/api/hardware")
    assert resp.status_code == 200
    data = resp.json()

    assert "hardware" in data
    assert isinstance(data["hardware"], list)
    assert len(data["hardware"]) > 0

    hw = data["hardware"][0]
    required_fields = {
        "name": str,
        "cpu_cores": int,
        "gpu_cores": int,
        "memory_gb": (int, float),
        "memory_bandwidth_gbs": (int, float),
    }
    for field_name, expected_type in required_fields.items():
        assert field_name in hw, f"Missing field: {field_name}"
        assert isinstance(hw[field_name], expected_type), (
            f"{field_name} should be {expected_type}, got {type(hw[field_name])}"
        )


# ── /api/models (models tab) ────────────────────────────────────────


@pytest.mark.anyio
async def test_models_list_shape(client):
    """Should return models with name, family, params_billion."""
    resp = await client.get("/api/models")
    assert resp.status_code == 200
    data = resp.json()

    assert "models" in data
    assert isinstance(data["models"], list)
    assert len(data["models"]) > 0

    model = data["models"][0]
    assert isinstance(model.get("name"), str)
    assert isinstance(model.get("family"), str)
    assert isinstance(model.get("params_billion"), (int, float))


# ── /api/quantizations (quantization tab) ────────────────────────────


@pytest.mark.anyio
async def test_quantization_list_shape(client):
    """Should return formats with name, bits_per_weight, quality_rating."""
    resp = await client.get("/api/quantizations")
    assert resp.status_code == 200
    data = resp.json()

    assert "formats" in data
    assert isinstance(data["formats"], list)
    assert len(data["formats"]) > 0

    fmt = data["formats"][0]
    assert isinstance(fmt.get("name"), str)
    assert isinstance(fmt.get("bits_per_weight"), (int, float))
    assert isinstance(fmt.get("quality_rating"), str)


# ── /api/calculator/models (calculator.js dropdown) ──────────────────


@pytest.mark.anyio
async def test_calculator_models_shape(client):
    """Should return models list with fields calculator.js uses for auto-fill."""
    resp = await client.get("/api/calculator/models")
    assert resp.status_code == 200
    data = resp.json()

    assert "models" in data
    assert isinstance(data["models"], list)
    assert len(data["models"]) > 0

    model = data["models"][0]
    required_fields = {
        "name": str,
        "params_billion": (int, float),
        "num_layers": int,
        "num_kv_heads": int,
        "head_dim": int,
        "default_context_length": int,
    }
    for field_name, expected_type in required_fields.items():
        assert field_name in model, f"Missing field: {field_name}"
        assert isinstance(model[field_name], expected_type), (
            f"{field_name} should be {expected_type}, got {type(model[field_name])}"
        )


# ── /api/memory/current (mymac.js live memory) ──────────────────────


@pytest.mark.anyio
async def test_memory_current_returns_response(client):
    """Memory endpoint should return 200 or 503 (no monitor), not crash."""
    resp = await client.get("/api/memory/current")
    # 200 if memory monitor running, 503 if not available — both valid
    assert resp.status_code in (200, 503)
    if resp.status_code == 200:
        data = resp.json()
        for field in ("used_gb", "free_gb", "total_gb", "pressure"):
            assert field in data, f"Missing field: {field}"


# ── /api/providers (providers.js pills) ──────────────────────────────


@pytest.mark.anyio
async def test_providers_list_shape(client):
    """Should return providers list with fields providers.js expects."""
    with patch(
        "loca_llama.api.routes.providers.discover_providers",
        return_value=[],
    ):
        resp = await client.get("/api/providers")

    assert resp.status_code == 200
    data = resp.json()

    assert "providers" in data
    assert isinstance(data["providers"], list)
    assert "count" in data
    assert isinstance(data["count"], int)


# ── /api/hardware count consistency ──────────────────────────────────


@pytest.mark.anyio
async def test_hardware_count_matches_list_length(client):
    """Should have count field matching the hardware list length."""
    resp = await client.get("/api/hardware")
    data = resp.json()

    assert data["count"] == len(data["hardware"])
    assert data["count"] == len(APPLE_SILICON_SPECS)
