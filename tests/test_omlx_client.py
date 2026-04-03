"""Tests for OmlxAdminClient — admin API client for oMLX server."""

from __future__ import annotations

import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from loca_llama.omlx_client import (
    VALID_EVAL_BENCHMARKS,
    VALID_PROMPT_LENGTHS,
    OmlxAdminClient,
    OmlxApiError,
    OmlxAuthError,
)


@pytest.fixture
def client() -> OmlxAdminClient:
    return OmlxAdminClient("http://localhost:8000", api_key="test-key")


def _mock_response(data: dict | list | str, status: int = 200) -> MagicMock:
    """Create a mock HTTP response."""
    body = json.dumps(data).encode() if not isinstance(data, str) else data.encode()
    resp = MagicMock()
    resp.read.return_value = body
    resp.status = status
    resp.__enter__ = MagicMock(return_value=resp)
    resp.__exit__ = MagicMock(return_value=False)
    return resp


# ── Authentication ────────────────────────────────────────────────────


class TestLogin:
    def test_should_authenticate_with_valid_key(self, client):
        with patch.object(client._opener, "open", return_value=_mock_response({"status": "ok"})):
            client.login()
        assert client.is_authenticated

    def test_should_raise_without_api_key(self):
        c = OmlxAdminClient("http://localhost:8000")
        with pytest.raises(OmlxAuthError, match="OMLX_API_KEY not set"):
            c.login()

    def test_should_raise_on_http_error(self, client):
        import urllib.error
        with patch.object(
            client._opener, "open",
            side_effect=urllib.error.HTTPError(
                "http://localhost:8000/admin/api/login", 401, "Unauthorized", {}, BytesIO(b"")
            ),
        ):
            with pytest.raises(OmlxAuthError, match="login failed"):
                client.login()

    def test_should_not_be_authenticated_initially(self, client):
        assert not client.is_authenticated


# ── Model Management ──────────────────────────────────────────────────


class TestListModels:
    def test_should_return_models_list(self, client):
        models = [{"id": "model-a", "status": "loaded"}, {"id": "model-b", "status": "unloaded"}]
        with patch.object(client._opener, "open", return_value=_mock_response(models)):
            result = client.list_models()
        assert len(result) == 2
        assert result[0]["id"] == "model-a"

    def test_should_handle_wrapped_response(self, client):
        data = {"models": [{"id": "model-a"}]}
        with patch.object(client._opener, "open", return_value=_mock_response(data)):
            result = client.list_models()
        assert len(result) == 1


# ── Stats ─────────────────────────────────────────────────────────────


class TestStats:
    def test_should_return_stats(self, client):
        stats = {"throughput": 42.0, "memory_used_gb": 12.5}
        with patch.object(client._opener, "open", return_value=_mock_response(stats)):
            result = client.get_stats()
        assert result["throughput"] == 42.0

    def test_should_return_alltime_stats(self, client):
        stats = {"total_requests": 1000}
        with patch.object(client._opener, "open", return_value=_mock_response(stats)):
            result = client.get_alltime_stats()
        assert result["total_requests"] == 1000


# ── Performance Benchmarks ────────────────────────────────────────────


class TestPerfBenchmark:
    def test_should_start_benchmark(self, client):
        with patch.object(client._opener, "open", return_value=_mock_response({"bench_id": "abc123"})):
            bench_id = client.start_perf_benchmark("model-a", [1024, 4096])
        assert bench_id == "abc123"

    def test_should_reject_invalid_prompt_length(self, client):
        with pytest.raises(ValueError, match="Invalid prompt_length 999"):
            client.start_perf_benchmark("model-a", [999])

    def test_should_reject_invalid_batch_size(self, client):
        with pytest.raises(ValueError, match="Invalid batch_size 3"):
            client.start_perf_benchmark("model-a", batch_sizes=[3])

    def test_should_raise_on_missing_bench_id(self, client):
        with patch.object(client._opener, "open", return_value=_mock_response({"status": "ok"})):
            with pytest.raises(OmlxApiError, match="No bench_id"):
                client.start_perf_benchmark("model-a")


# ── Intelligence Benchmarks ───────────────────────────────────────────


class TestEvalBenchmark:
    def test_should_start_eval_benchmark(self, client):
        with patch.object(client._opener, "open", return_value=_mock_response({"bench_id": "eval123"})):
            bench_id = client.start_eval_benchmark("model-a", {"mmlu": 100, "gsm8k": 50})
        assert bench_id == "eval123"

    def test_should_reject_unknown_benchmark(self, client):
        with pytest.raises(ValueError, match="Unknown benchmark 'fake'"):
            client.start_eval_benchmark("model-a", {"fake": 100})

    def test_should_reject_invalid_batch_size(self, client):
        with pytest.raises(ValueError, match="Invalid batch_size 3"):
            client.start_eval_benchmark("model-a", {"mmlu": 100}, batch_size=3)

    def test_should_accept_all_valid_benchmarks(self, client):
        benchmarks = {name: 30 for name in VALID_EVAL_BENCHMARKS}
        with patch.object(client._opener, "open", return_value=_mock_response({"bench_id": "all"})):
            bench_id = client.start_eval_benchmark("model-a", benchmarks)
        assert bench_id == "all"


# ── SSE Streaming ─────────────────────────────────────────────────────


class TestSSEStreaming:
    def test_should_parse_sse_events(self, client):
        sse_data = (
            b"event: progress\n"
            b"data: {\"phase\": \"warmup\", \"current\": 1, \"total\": 3}\n"
            b"\n"
            b"event: result\n"
            b"data: {\"gen_tps\": 42.5, \"ttft_ms\": 120}\n"
            b"\n"
            b"event: done\n"
            b"data: {\"status\": \"complete\"}\n"
            b"\n"
        )
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter(sse_data.split(b"\n")))

        with patch.object(client._opener, "open", return_value=mock_resp):
            events = list(client.stream_perf_results("bench123"))

        assert len(events) == 3
        assert events[0]["event"] == "progress"
        assert events[0]["data"]["phase"] == "warmup"
        assert events[1]["event"] == "result"
        assert events[1]["data"]["gen_tps"] == 42.5
        assert events[2]["event"] == "done"

    def test_should_handle_non_json_data(self, client):
        sse_data = b"data: not-json\n\n"
        mock_resp = MagicMock()
        mock_resp.__enter__ = MagicMock(return_value=mock_resp)
        mock_resp.__exit__ = MagicMock(return_value=False)
        mock_resp.__iter__ = MagicMock(return_value=iter(sse_data.split(b"\n")))

        with patch.object(client._opener, "open", return_value=mock_resp):
            events = list(client.stream_perf_results("bench123"))

        assert len(events) == 1
        assert events[0]["data"] == "not-json"


# ── Server Info ───────────────────────────────────────────────────────


class TestServerInfo:
    def test_should_get_health(self, client):
        with patch("urllib.request.urlopen", return_value=_mock_response({"status": "healthy", "version": "0.3.2"})):
            health = client.get_health()
        assert health["status"] == "healthy"

    def test_should_get_version(self, client):
        with patch("urllib.request.urlopen", return_value=_mock_response({"status": "healthy", "version": "0.3.2"})):
            version = client.get_server_version()
        assert version == "0.3.2"

    def test_should_fallback_version_field(self, client):
        with patch("urllib.request.urlopen", return_value=_mock_response({"status": "healthy", "server_version": "0.3.1"})):
            version = client.get_server_version()
        assert version == "0.3.1"


# ── API Discovery ────────────────────────────────────────────────────


class TestApiDiscovery:
    def test_should_report_available_endpoints(self, client):
        with patch.object(client._opener, "open", return_value=_mock_response({})):
            results = client.discover_api()
        # All endpoints should be available when mocked
        assert results["/health"] is True
        assert results["/admin/api/models"] is True

    def test_should_report_unavailable_endpoints(self, client):
        import urllib.error
        def fail_on_admin(req, **kwargs):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "/admin/" in url:
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, BytesIO(b""))
            return _mock_response({})

        with patch.object(client._opener, "open", side_effect=fail_on_admin):
            results = client.discover_api()
        assert results["/health"] is True
        assert results["/admin/api/models"] is False


# ── Error Handling ────────────────────────────────────────────────────


class TestErrorHandling:
    def test_should_include_response_body_in_error(self, client):
        import urllib.error
        error_body = json.dumps({"detail": "Not authorized"}).encode()
        with patch.object(
            client._opener, "open",
            side_effect=urllib.error.HTTPError(
                "http://localhost:8000/admin/api/models", 403, "Forbidden", {}, BytesIO(error_body)
            ),
        ):
            with pytest.raises(OmlxApiError, match="403.*Forbidden.*Not authorized"):
                client.list_models()

    def test_should_handle_timeout(self, client):
        with patch.object(client._opener, "open", side_effect=TimeoutError("timed out")):
            with pytest.raises(TimeoutError):
                client.get_stats()
