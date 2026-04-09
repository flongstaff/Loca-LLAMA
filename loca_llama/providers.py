"""
Unified provider discovery and management for local and cloud LLM runtimes.

Probes known ports for OpenAI-compatible inference servers (oMLX, Ollama,
LM Studio, SGLang, llama.cpp, LiteLLM) and loads cloud provider configs
from ~/.loca-llama/config.yml.
"""

from __future__ import annotations

import json
import os
import re
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore[assignment]

# ── Provider dataclass ─────────────────────────────────────────────────

@dataclass
class Provider:
    """Unified representation of a local or cloud LLM provider."""
    name: str
    label: str
    url: str
    status: str = "offline"          # online, offline, auth_error
    models: list[str] = field(default_factory=list)
    api_key: str | None = None
    source: str = "local"            # local, cloud, config
    port: int | None = None
    features: dict[str, Any] = field(default_factory=dict)
    auth_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "url": self.url,
            "status": self.status,
            "models": self.models,
            "source": self.source,
            "port": self.port,
            "features": self.features,
            "model_count": len(self.models),
            "auth_error": self.auth_error,
        }


# ── Known local providers ──────────────────────────────────────────────

KNOWN_LOCAL_PROVIDERS: list[dict[str, Any]] = [
    {
        "name": "omlx",
        "label": "oMLX",
        "port": 8000,
        "key_env": "OMLX_API_KEY",
        "url_env": "OMLX_URL",
        "features": {"thinking": True, "admin": True},
        "alt_ports": [],
    },
    {
        "name": "ollama",
        "label": "Ollama",
        "port": 11434,
        "key_env": "OLLAMA_API_KEY",
        "url_env": "OLLAMA_HOST",
        "features": {"thinking": True},
        "alt_ports": [],
    },
    {
        "name": "lm-studio",
        "label": "LM Studio",
        "port": 1234,
        "key_env": "LM_STUDIO_API_KEY",
        "url_env": None,
        "features": {},
        "alt_ports": [1235],
    },
    {
        "name": "sglang",
        "label": "SGLang",
        "port": 30000,
        "key_env": "SGLANG_API_KEY",
        "url_env": None,
        "features": {},
        "alt_ports": [],
    },
    {
        "name": "llama-cpp",
        "label": "llama.cpp",
        "port": 8080,
        "key_env": None,
        "url_env": None,
        "features": {},
        "alt_ports": [8081, 8082],
    },
    {
        "name": "litellm",
        "label": "LiteLLM",
        "port": 4000,
        "key_env": None,
        "url_env": None,
        "features": {},
        "alt_ports": [],
    },
]

# Provider avatars for frontend display
PROVIDER_AVATARS: dict[str, str] = {
    "omlx": "\u2B22",       # ⬢
    "ollama": "\u25CE",      # ◎
    "lm-studio": "\u25A3",   # ▣
    "sglang": "\u25C8",      # ◈
    "llama-cpp": "\u25B7",   # ▷
    "litellm": "\u25C6",     # ◆
    "anthropic": "\u2756",   # ❖
    "openrouter": "\u2740",  # ❀
    "openai": "\u25CB",      # ○
    "claude-code": "\u2726",  # ✦
}


# ── API key resolution ─────────────────────────────────────────────────

def _load_dotenv_files() -> None:
    """Load .env files from standard locations (best-effort)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    locations = [
        Path.cwd() / ".env",
        Path.home() / ".loca-llama" / ".env",
        Path.home() / ".env",
    ]
    for path in locations:
        if path.is_file():
            load_dotenv(path, override=False)


def resolve_api_key(provider_name: str, key_env: str | None = None) -> str | None:
    """Resolve API key for a provider using cascade:
    1. Provider-specific env var (e.g., OMLX_API_KEY)
    2. LLM_API_KEY fallback
    3. None
    """
    if key_env:
        val = os.environ.get(key_env)
        if val:
            return val
    fallback = os.environ.get("LLM_API_KEY")
    return fallback or None


# ── Port probing ───────────────────────────────────────────────────────

_PROBE_TIMEOUT = 2.0  # seconds


def _probe_port(host: str, port: int, api_key: str | None = None) -> tuple[str, list[str], str | None]:
    """Probe a port for OpenAI-compatible /v1/models endpoint.

    Returns (status, models, auth_error).
    """
    url = f"http://{host}:{port}/v1/models"
    req = Request(url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    try:
        resp = urlopen(req, timeout=_PROBE_TIMEOUT)
        data = json.loads(resp.read().decode())
        models = [m["id"] for m in data.get("data", []) if m.get("id")]
        return "online", models, None
    except HTTPError as e:
        if e.code in (401, 403):
            # Server is online but requires auth
            return "online", [], "auth_required"
        # Try to parse response body anyway
        try:
            body = e.read().decode()
            data = json.loads(body)
            models = [m["id"] for m in data.get("data", []) if m.get("id")]
            return "online", models, None
        except Exception:
            return "online", [], f"http_{e.code}"
    except (URLError, socket.timeout, OSError, ConnectionError):
        return "offline", [], None


def _probe_health(host: str, port: int) -> bool:
    """Quick health check via /health endpoint."""
    url = f"http://{host}:{port}/health"
    req = Request(url, method="GET")
    try:
        resp = urlopen(req, timeout=_PROBE_TIMEOUT)
        return resp.status == 200
    except Exception:
        return False


def _detect_local_provider(spec: dict[str, Any]) -> Provider | None:
    """Detect a single local provider by probing its ports."""
    name = spec["name"]
    label = spec["label"]
    key_env = spec.get("key_env")
    url_env = spec.get("url_env")
    features = spec.get("features", {})

    # Resolve URL from env var or default
    base_url = None
    if url_env:
        env_url = os.environ.get(url_env)
        if env_url:
            # Strip trailing /v1/... paths
            base_url = re.sub(r"/v1/?.*$", "", env_url.rstrip("/"))

    api_key = resolve_api_key(name, key_env)

    # Try main port first, then alternatives
    ports_to_try = [spec["port"]] + spec.get("alt_ports", [])

    for port in ports_to_try:
        host = "127.0.0.1"
        if base_url:
            # Parse host:port from URL
            match = re.match(r"https?://([^:/]+)(?::(\d+))?", base_url)
            if match:
                host = match.group(1)
                if match.group(2):
                    port = int(match.group(2))

        status, models, auth_error = _probe_port(host, port, api_key)

        if status == "online":
            return Provider(
                name=name,
                label=label,
                url=f"http://{host}:{port}",
                status="auth_error" if auth_error == "auth_required" and not api_key else "online",
                models=models,
                api_key=api_key,
                source="local",
                port=port,
                features=dict(features),
                auth_error=auth_error,
            )

    # All ports offline
    return Provider(
        name=name,
        label=label,
        url=f"http://127.0.0.1:{spec['port']}",
        status="offline",
        models=[],
        api_key=api_key,
        source="local",
        port=spec["port"],
        features=dict(features),
    )


# ── Cloud provider support ─────────────────────────────────────────────

KNOWN_CLOUD_PROVIDERS: list[dict[str, Any]] = [
    {
        "name": "anthropic",
        "label": "Anthropic",
        "api_url": "https://api.anthropic.com/v1/messages",
        "key_env": "ANTHROPIC_API_KEY",
        "features": {"thinking": True, "native_api": True},
        "fallback_models": ["claude-sonnet-4-6", "claude-haiku-4-5"],
    },
    {
        "name": "openrouter",
        "label": "OpenRouter",
        "api_url": "https://openrouter.ai/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
        "features": {"thinking": True},
        "fallback_models": [],
    },
    {
        "name": "openai",
        "label": "OpenAI",
        "api_url": "https://api.openai.com/v1/chat/completions",
        "key_env": "OPENAI_API_KEY",
        "features": {},
        "fallback_models": [],
    },
]


def _detect_cloud_provider(spec: dict[str, Any]) -> Provider:
    """Check if a cloud provider has a valid API key configured."""
    name = spec["name"]
    key_env = spec["key_env"]
    api_key = resolve_api_key(name, key_env)

    if api_key:
        return Provider(
            name=name,
            label=spec["label"],
            url=spec["api_url"],
            status="configured",
            models=spec.get("fallback_models", []),
            api_key=api_key,
            source="cloud",
            features=spec.get("features", {}),
        )
    else:
        return Provider(
            name=name,
            label=spec["label"],
            url=spec["api_url"],
            status="no_key",
            models=[],
            api_key=None,
            source="cloud",
            features=spec.get("features", {}),
        )


# ── Config file loading ────────────────────────────────────────────────

def _config_path() -> Path:
    return Path.home() / ".loca-llama" / "config.yml"


def load_config() -> dict[str, Any]:
    """Load config.yml from ~/.loca-llama/config.yml."""
    if yaml is None:
        return {}
    path = _config_path()
    if not path.is_file():
        return {}
    try:
        with open(path) as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def save_config(cfg: dict[str, Any]) -> None:
    """Save config to ~/.loca-llama/config.yml."""
    if yaml is None:
        return
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def _load_config_providers(cfg: dict[str, Any]) -> list[Provider]:
    """Load extra providers defined in config.yml."""
    providers: list[Provider] = []
    for entry in cfg.get("providers", []):
        name = entry.get("name", "")
        api_url = entry.get("api_url", "")
        key_env = entry.get("api_key_env", "")
        api_key = resolve_api_key(name, key_env) if key_env else None
        models = entry.get("models", [])

        providers.append(Provider(
            name=name,
            label=entry.get("label", name),
            url=api_url,
            status="configured" if api_key else "no_key",
            models=models,
            api_key=api_key,
            source="config",
            features=entry.get("features", {}),
        ))
    return providers


# ── Claude Code CLI detection ─────────────────────────────────────────

def _detect_claude_code() -> Provider | None:
    """Detect if the Claude Code CLI is installed and available.

    Uses `shutil.which` to find the `claude` binary on PATH.
    Returns a Provider with status 'online' if found, None otherwise.
    """
    import shutil

    claude_path = shutil.which("claude")
    if not claude_path:
        return None

    return Provider(
        name="claude-code",
        label="Claude Code",
        url="cli://claude",
        status="online",
        models=["claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5"],
        api_key=None,
        source="local",
        features={"thinking": True, "cli": True},
    )


# ── Main discovery ─────────────────────────────────────────────────────

def discover_providers(include_offline: bool = True) -> list[Provider]:
    """Discover all available providers (local + cloud + config).

    Probes local ports concurrently for fast discovery (~2s max).
    """
    _load_dotenv_files()
    cfg = load_config()

    providers: list[Provider] = []

    # Check for port overrides in config
    port_overrides: dict[str, int] = {}
    for entry in cfg.get("providers", []):
        if entry.get("port") and entry.get("name"):
            port_overrides[entry["name"]] = entry["port"]

    # Probe local providers concurrently
    local_specs = []
    for spec in KNOWN_LOCAL_PROVIDERS:
        s = dict(spec)
        if s["name"] in port_overrides:
            s["port"] = port_overrides[s["name"]]
        local_specs.append(s)

    with ThreadPoolExecutor(max_workers=len(local_specs)) as pool:
        futures = {pool.submit(_detect_local_provider, s): s for s in local_specs}
        for future in as_completed(futures):
            result = future.result()
            if result and (include_offline or result.status != "offline"):
                providers.append(result)

    # Claude Code CLI provider (uses user's subscription, no API key needed)
    claude_code = _detect_claude_code()
    if claude_code and (include_offline or claude_code.status != "offline"):
        providers.append(claude_code)

    # Cloud providers
    for spec in KNOWN_CLOUD_PROVIDERS:
        p = _detect_cloud_provider(spec)
        if include_offline or p.status not in ("no_key",):
            providers.append(p)

    # Config-defined providers (custom)
    config_providers = _load_config_providers(cfg)
    config_names = {p.name for p in config_providers}
    # Don't duplicate known providers
    existing_names = {p.name for p in providers}
    for p in config_providers:
        if p.name not in existing_names:
            providers.append(p)

    # Sort: online first, then by name
    status_order = {"online": 0, "configured": 1, "auth_error": 2, "no_key": 3, "offline": 4}
    providers.sort(key=lambda p: (status_order.get(p.status, 5), p.name))

    return providers


def get_env_key_status() -> dict[str, bool]:
    """Check which provider API key env vars are set (never exposes values)."""
    _load_dotenv_files()
    keys: dict[str, bool] = {}
    for spec in KNOWN_LOCAL_PROVIDERS:
        if spec.get("key_env"):
            keys[spec["key_env"]] = bool(os.environ.get(spec["key_env"]))
    for spec in KNOWN_CLOUD_PROVIDERS:
        if spec.get("key_env"):
            keys[spec["key_env"]] = bool(os.environ.get(spec["key_env"]))
    keys["LLM_API_KEY"] = bool(os.environ.get("LLM_API_KEY"))
    return keys


def test_provider_url(api_url: str, api_key: str | None = None) -> dict[str, Any]:
    """Test connectivity to a provider URL. Returns {ok, models, detail}."""
    # Anthropic special case
    if "anthropic.com" in api_url:
        if api_key:
            return {"ok": True, "models": 3, "detail": "API key set (3 known models)"}
        return {"ok": False, "models": 0, "detail": "ANTHROPIC_API_KEY not set"}

    # OpenAI-compatible: derive /models endpoint
    base = re.sub(r"/chat/completions.*$", "", api_url)
    models_url = base.rstrip("/") + "/models"

    req = Request(models_url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    try:
        resp = urlopen(req, timeout=5)
        data = json.loads(resp.read().decode())
        count = len(data.get("data", []))
        return {"ok": True, "models": count, "detail": f"Connected ({count} models)"}
    except HTTPError as e:
        if e.code in (401, 403):
            return {"ok": False, "models": 0, "detail": f"HTTP {e.code} — check API key"}
        return {"ok": False, "models": 0, "detail": f"HTTP {e.code}"}
    except (URLError, socket.timeout) as e:
        return {"ok": False, "models": 0, "detail": f"Connection failed: {e}"}
    except Exception as e:
        return {"ok": False, "models": 0, "detail": str(e)}


def fetch_models_from_url(api_url: str, api_key: str | None = None) -> list[dict[str, Any]]:
    """Fetch model list from a provider URL."""
    # Anthropic hardcoded
    if "anthropic.com" in api_url:
        return [
            {"id": "claude-opus-4-6", "pricing": {"prompt": "0.000015", "completion": "0.000075"}},
            {"id": "claude-sonnet-4-6", "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
            {"id": "claude-haiku-4-5", "pricing": {"prompt": "0.0000008", "completion": "0.000004"}},
        ]

    base = re.sub(r"/chat/completions.*$", "", api_url)
    models_url = base.rstrip("/") + "/models"

    req = Request(models_url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    resp = urlopen(req, timeout=30)
    data = json.loads(resp.read().decode())

    models: list[dict[str, Any]] = []
    for m in data.get("data", []):
        entry: dict[str, Any] = {"id": m.get("id", "")}
        if m.get("pricing"):
            entry["pricing"] = m["pricing"]
        models.append(entry)

    return sorted(models, key=lambda x: x["id"])


# ── Bridge to existing RuntimeInfo ─────────────────────────────────────

# ── Onboarding ─────────────────────────────────────────────────────────

_ONBOARDING_MARKER = Path.home() / ".loca-llama" / ".onboarding_done"


def is_first_run() -> bool:
    """Check if this is the first time loca-llama has been used."""
    return not _ONBOARDING_MARKER.exists()


def mark_onboarding_done() -> None:
    """Mark onboarding as complete (creates marker file)."""
    _ONBOARDING_MARKER.parent.mkdir(parents=True, exist_ok=True)
    _ONBOARDING_MARKER.touch()


# ── Bridge to existing RuntimeInfo ─────────────────────────────────────

def provider_to_runtime_info(provider: Provider) -> Any:
    """Convert a Provider to the legacy RuntimeInfo dataclass.

    Import is deferred to avoid circular imports with benchmark.py.
    """
    from loca_llama.benchmark import RuntimeInfo
    return RuntimeInfo(
        name=provider.name,
        url=provider.url,
        models=provider.models,
        version=None,
        api_key=provider.api_key,
        admin_available=provider.features.get("admin", False),
    )
