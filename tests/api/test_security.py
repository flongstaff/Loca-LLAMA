"""Tests for security headers middleware."""

from __future__ import annotations

import pytest


@pytest.mark.anyio
async def test_security_headers_present(client):
    """Should include all security headers on every response."""
    resp = await client.get("/api/hardware")
    assert resp.status_code == 200

    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert "default-src" in resp.headers.get("Content-Security-Policy", "")


@pytest.mark.anyio
async def test_csp_directives(client):
    """Should include all expected CSP directives."""
    resp = await client.get("/api/hardware")
    csp = resp.headers.get("Content-Security-Policy", "")

    expected_directives = [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "img-src 'self'",
        "font-src 'self'",
        "frame-ancestors 'none'",
    ]
    for directive in expected_directives:
        assert directive in csp, f"Missing CSP directive: {directive}"


@pytest.mark.anyio
async def test_referrer_policy(client):
    """Should set Referrer-Policy header."""
    resp = await client.get("/api/hardware")
    assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"


@pytest.mark.anyio
async def test_permissions_policy(client):
    """Should restrict browser features via Permissions-Policy."""
    resp = await client.get("/api/hardware")
    policy = resp.headers.get("Permissions-Policy", "")

    assert "camera=()" in policy
    assert "microphone=()" in policy
    assert "geolocation=()" in policy


@pytest.mark.anyio
async def test_security_headers_on_error_response(client):
    """Should include security headers even on 404 responses."""
    resp = await client.get("/api/hardware/NonExistentChip999")
    assert resp.status_code == 404

    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "DENY"
    assert "default-src" in resp.headers.get("Content-Security-Policy", "")
