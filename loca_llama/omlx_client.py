"""oMLX Admin API client for benchmark triggering, model management, and stats.

Stdlib-only implementation using urllib.request + http.cookiejar for session auth.
All admin endpoints require authentication via POST /admin/api/login.

Usage:
    client = OmlxAdminClient("http://127.0.0.1:8000", api_key="your-key")
    client.login()
    models = client.list_models()
    bench_id = client.start_perf_benchmark("Qwen3-Coder-8bit", [1024, 4096])
    for event in client.stream_perf_results(bench_id):
        print(event)
"""

from __future__ import annotations

import http.cookiejar
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# Valid values for benchmark configuration
VALID_PROMPT_LENGTHS = [1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000]
VALID_BATCH_SIZES = [2, 4, 8]
VALID_EVAL_BATCH_SIZES = [1, 2, 4, 8, 16, 32]
VALID_EVAL_BENCHMARKS = frozenset({
    "mmlu", "kmmlu", "cmmlu", "jmmlu", "hellaswag", "truthfulqa",
    "arc_challenge", "winogrande", "gsm8k", "humaneval", "mbpp", "livecodebench",
})


class OmlxAuthError(Exception):
    """Raised when admin authentication fails."""


class OmlxApiError(Exception):
    """Raised when an admin API call fails."""


@dataclass
class OmlxServerInfo:
    """Cached information about an oMLX server."""

    version: str = ""
    admin_available: bool = False
    endpoints_discovered: dict[str, bool] = field(default_factory=dict)


class OmlxAdminClient:
    """Stdlib-only client for oMLX admin API with cookie-based session auth."""

    def __init__(self, base_url: str, api_key: str | None = None, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._authenticated = False

        # Cookie jar for session management
        self._cookie_jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self._cookie_jar)
        )

    # ── Authentication ────────────────────────────────────────────────

    def login(self) -> None:
        """Authenticate with the oMLX admin API using the API key.

        Stores the session cookie for subsequent requests.
        Raises OmlxAuthError on failure.
        """
        if not self.api_key:
            raise OmlxAuthError("OMLX_API_KEY not set — cannot authenticate with admin API")

        try:
            data = self._post("/admin/api/login", {"api_key": self.api_key})
            self._authenticated = True
            logger.debug("oMLX admin login successful")
        except (urllib.error.HTTPError, urllib.error.URLError, OSError, OmlxApiError) as e:
            raise OmlxAuthError(f"oMLX admin login failed: {e}") from e

    @property
    def is_authenticated(self) -> bool:
        return self._authenticated

    # ── Model Management ──────────────────────────────────────────────

    def list_models(self) -> list[dict[str, Any]]:
        """List all models with status, memory usage, and settings.

        Returns richer info than /v1/models — includes load state, memory, settings.
        """
        data = self._get("/admin/api/models")
        return data if isinstance(data, list) else data.get("models", [])

    def load_model(self, model_id: str) -> dict[str, Any]:
        """Load a model into memory."""
        return self._post(f"/admin/api/models/{urllib.parse.quote(model_id, safe='')}/load", {})

    def unload_model(self, model_id: str) -> dict[str, Any]:
        """Unload a model from memory."""
        return self._post(f"/admin/api/models/{urllib.parse.quote(model_id, safe='')}/unload", {})

    def get_model_settings(self, model_id: str) -> dict[str, Any]:
        """Get generation config for a model."""
        return self._get(f"/admin/api/models/{urllib.parse.quote(model_id, safe='')}/generation_config")

    def update_model_settings(self, model_id: str, **settings: Any) -> dict[str, Any]:
        """Update per-model settings (temperature, max_tokens, pin, TTL, alias, etc.)."""
        return self._put(f"/admin/api/models/{urllib.parse.quote(model_id, safe='')}/settings", settings)

    def reload_models(self) -> dict[str, Any]:
        """Re-discover models from disk."""
        return self._post("/admin/api/reload", {})

    # ── Stats & Monitoring ────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Get real-time server telemetry (throughput, cache, memory, requests)."""
        return self._get("/admin/api/stats")

    def get_alltime_stats(self) -> dict[str, Any]:
        """Get all-time aggregate statistics."""
        return self._get("/admin/api/alltime-stats")

    def get_logs(self) -> str:
        """Fetch server log tail."""
        return self._get_text("/admin/api/logs")

    # ── Global Settings ───────────────────────────────────────────────

    def get_global_settings(self) -> dict[str, Any]:
        """Read current global server settings."""
        return self._get("/admin/api/global-settings")

    def update_global_settings(self, **settings: Any) -> dict[str, Any]:
        """Update global settings (memory, cache, scheduler, etc.)."""
        return self._post("/admin/api/global-settings", settings)

    # ── Performance Benchmarks ────────────────────────────────────────

    def start_perf_benchmark(
        self,
        model_id: str,
        prompt_lengths: list[int] | None = None,
        generation_length: int = 128,
        batch_sizes: list[int] | None = None,
    ) -> str:
        """Start a performance benchmark (PP/TG throughput at various context lengths).

        WARNING: This unloads ALL other models before benchmarking.

        Returns bench_id for streaming results.
        """
        payload: dict[str, Any] = {"model_id": model_id}

        if prompt_lengths:
            for pl in prompt_lengths:
                if pl not in VALID_PROMPT_LENGTHS:
                    raise ValueError(f"Invalid prompt_length {pl}. Valid: {VALID_PROMPT_LENGTHS}")
            payload["prompt_lengths"] = prompt_lengths

        payload["generation_length"] = generation_length

        if batch_sizes:
            for bs in batch_sizes:
                if bs not in VALID_BATCH_SIZES:
                    raise ValueError(f"Invalid batch_size {bs}. Valid: {VALID_BATCH_SIZES}")
            payload["batch_sizes"] = batch_sizes

        data = self._post("/admin/api/bench/start", payload)
        bench_id = data.get("bench_id", "")
        if not bench_id:
            raise OmlxApiError(f"No bench_id in response: {data}")
        return bench_id

    def stream_perf_results(self, bench_id: str) -> Iterator[dict[str, Any]]:
        """Stream performance benchmark results via SSE.

        Yields dicts with keys: {"event": str, "data": dict}
        Event types: progress, result, upload, upload_done, done, error
        """
        yield from self._stream_sse(f"/admin/api/benchmark/stream/{bench_id}")

    # ── Intelligence Benchmarks ───────────────────────────────────────

    def start_eval_benchmark(
        self,
        model_id: str,
        benchmarks: dict[str, int],
        batch_size: int = 1,
    ) -> str:
        """Start an intelligence/accuracy benchmark.

        Args:
            model_id: Model to evaluate
            benchmarks: Dict of benchmark_name → sample_count (0 = full dataset)
            batch_size: Concurrent questions (1, 2, 4, 8, 16, or 32)

        Returns bench_id for streaming results.
        """
        for name in benchmarks:
            if name not in VALID_EVAL_BENCHMARKS:
                raise ValueError(f"Unknown benchmark '{name}'. Valid: {sorted(VALID_EVAL_BENCHMARKS)}")

        if batch_size not in VALID_EVAL_BATCH_SIZES:
            raise ValueError(f"Invalid batch_size {batch_size}. Valid: {VALID_EVAL_BATCH_SIZES}")

        payload = {
            "model_id": model_id,
            "benchmarks": benchmarks,
            "batch_size": batch_size,
        }

        data = self._post("/admin/api/accuracy/start", payload)
        bench_id = data.get("bench_id", "")
        if not bench_id:
            raise OmlxApiError(f"No bench_id in response: {data}")
        return bench_id

    def stream_eval_results(self, bench_id: str) -> Iterator[dict[str, Any]]:
        """Stream intelligence benchmark results via SSE.

        Yields dicts with keys: {"event": str, "data": dict}
        Event types: progress, result, done, error
        """
        yield from self._stream_sse(f"/admin/api/accuracy/stream/{bench_id}")

    # ── Server Info ───────────────────────────────────────────────────

    def get_health(self) -> dict[str, Any]:
        """Get server health (no auth required)."""
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def get_server_version(self) -> str:
        """Extract oMLX version from health response."""
        health = self.get_health()
        return health.get("version", health.get("server_version", "unknown"))

    # ── API Discovery ─────────────────────────────────────────────────

    # All known oMLX endpoints to probe
    _KNOWN_ENDPOINTS = [
        ("GET", "/health"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/status"),
        ("GET", "/admin/api/models"),
        ("GET", "/admin/api/stats"),
        ("GET", "/admin/api/alltime-stats"),
        ("GET", "/admin/api/global-settings"),
        ("GET", "/admin/api/logs"),
    ]

    def discover_api(self) -> dict[str, bool]:
        """Probe known endpoints and return availability map."""
        results: dict[str, bool] = {}
        for method, path in self._KNOWN_ENDPOINTS:
            try:
                if method == "GET":
                    self._get(path)
                results[path] = True
            except Exception:
                results[path] = False

        return results

    def discover_and_cache(self, cache_path: Path | None = None) -> dict[str, Any]:
        """Probe endpoints, cache results, and return schema with version info.

        Cache is saved to ~/.loca-llama/omlx_api_cache.json by default.
        """
        if cache_path is None:
            cache_path = Path.home() / ".loca-llama" / "omlx_api_cache.json"

        endpoints = self.discover_api()
        version = "unknown"
        try:
            version = self.get_server_version()
        except Exception:
            pass

        schema = {
            "version": version,
            "base_url": self.base_url,
            "timestamp": time.time(),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "endpoints": endpoints,
        }

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(schema, indent=2))
        logger.debug("oMLX API schema cached to %s", cache_path)
        return schema

    def check_api_changes(self, cache_path: Path | None = None) -> list[str]:
        """Compare live API against cached baseline. Return list of changes.

        Returns empty list if no changes detected or no cache exists.
        """
        if cache_path is None:
            cache_path = Path.home() / ".loca-llama" / "omlx_api_cache.json"

        if not cache_path.exists():
            return ["No cached API schema found. Run with --refresh first."]

        try:
            cached = json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            return ["Cached schema is corrupted. Run with --refresh."]

        live_endpoints = self.discover_api()
        cached_endpoints = cached.get("endpoints", {})
        changes: list[str] = []

        # Check version change
        try:
            live_version = self.get_server_version()
        except Exception:
            live_version = "unknown"
        cached_version = cached.get("version", "unknown")
        if live_version != cached_version:
            changes.append(f"Version changed: {cached_version} -> {live_version}")

        # Check endpoint changes
        for path, available in live_endpoints.items():
            was_available = cached_endpoints.get(path)
            if was_available is None:
                changes.append(f"New endpoint discovered: {path}")
            elif was_available and not available:
                changes.append(f"Endpoint now UNAVAILABLE: {path}")
            elif not was_available and available:
                changes.append(f"Endpoint now available: {path}")

        for path in cached_endpoints:
            if path not in live_endpoints:
                changes.append(f"Endpoint no longer probed: {path}")

        return changes

    # ── Internal HTTP helpers ─────────────────────────────────────────

    def _get(self, path: str) -> Any:
        """GET request with session cookie."""
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else ""
            raise OmlxApiError(f"{e.code} {e.reason} on GET {path}: {body}") from e

    def _get_text(self, path: str) -> str:
        """GET request returning raw text."""
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.read().decode()
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else ""
            raise OmlxApiError(f"{e.code} {e.reason} on GET {path}: {body}") from e

    def _post(self, path: str, payload: dict[str, Any]) -> Any:
        """POST JSON request with session cookie."""
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                body = resp.read().decode()
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else ""
            raise OmlxApiError(f"{e.code} {e.reason} on POST {path}: {body}") from e

    def _put(self, path: str, payload: dict[str, Any]) -> Any:
        """PUT JSON request with session cookie."""
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, method="PUT")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                body = resp.read().decode()
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as e:
            body = e.read().decode() if e.fp else ""
            raise OmlxApiError(f"{e.code} {e.reason} on PUT {path}: {body}") from e

    def _stream_sse(self, path: str) -> Iterator[dict[str, Any]]:
        """Stream Server-Sent Events from an endpoint.

        Yields dicts with {"event": str, "data": dict|str}.
        Same SSE parsing pattern as llm_client.py.
        """
        url = f"{self.base_url}{path}"
        req = urllib.request.Request(url, method="GET")
        req.add_header("Accept", "text/event-stream")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")

        with self._opener.open(req, timeout=300) as resp:
            event_type = "message"
            data_lines: list[str] = []

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()

                if not line:
                    # Empty line = event boundary
                    if data_lines:
                        raw_data = "\n".join(data_lines)
                        try:
                            parsed = json.loads(raw_data)
                        except json.JSONDecodeError:
                            parsed = raw_data
                        yield {"event": event_type, "data": parsed}
                        event_type = "message"
                        data_lines = []
                    continue

                if line.startswith("event:"):
                    event_type = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())

            # Flush final event if no trailing newline
            if data_lines:
                raw_data = "\n".join(data_lines)
                try:
                    parsed = json.loads(raw_data)
                except json.JSONDecodeError:
                    parsed = raw_data
                yield {"event": event_type, "data": parsed}
