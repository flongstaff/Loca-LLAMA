"""Unit tests for loca_llama/providers.py."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import pytest

from loca_llama.providers import (
    KNOWN_CLOUD_PROVIDERS,
    KNOWN_LOCAL_PROVIDERS,
    Provider,
    _detect_cloud_provider,
    _detect_local_provider,
    _probe_port,
    discover_providers,
    fetch_models_from_url,
    get_env_key_status,
    resolve_api_key,
    test_provider_url as check_provider_url,
)


# ── Provider dataclass ────────────────────────────────────────────────────────


class TestProviderDataclass:
    def test_should_have_offline_as_default_status(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.status == "offline"

    def test_should_have_empty_models_by_default(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.models == []

    def test_should_have_local_as_default_source(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.source == "local"

    def test_should_have_none_as_default_api_key(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.api_key is None

    def test_should_have_none_as_default_port(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.port is None

    def test_should_have_empty_features_by_default(self):
        p = Provider(name="test", label="Test", url="http://localhost:8000")
        assert p.features == {}

    def test_to_dict_should_include_all_fields(self):
        p = Provider(
            name="omlx",
            label="oMLX",
            url="http://localhost:8000",
            status="online",
            models=["model-a", "model-b"],
            source="local",
            port=8000,
            features={"thinking": True},
        )
        d = p.to_dict()
        for key in ("name", "label", "url", "status", "models", "source", "port", "features"):
            assert key in d

    def test_to_dict_should_include_model_count(self):
        p = Provider(
            name="test", label="Test", url="http://localhost:8000",
            models=["a", "b", "c"],
        )
        d = p.to_dict()
        assert d["model_count"] == 3

    def test_to_dict_should_exclude_api_key(self):
        p = Provider(
            name="test", label="Test", url="http://localhost:8000",
            api_key="sk-secret-key-12345",
        )
        d = p.to_dict()
        assert "api_key" not in d
        assert "sk-secret-key-12345" not in str(d)


# ── resolve_api_key ───────────────────────────────────────────────────────────


class TestResolveApiKey:
    def test_should_return_provider_specific_env_var(self, monkeypatch):
        monkeypatch.setenv("OMLX_API_KEY", "omlx-key-123")
        result = resolve_api_key("omlx", "OMLX_API_KEY")
        assert result == "omlx-key-123"

    def test_should_fall_back_to_llm_api_key(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        monkeypatch.setenv("LLM_API_KEY", "fallback-key")
        result = resolve_api_key("omlx", "OMLX_API_KEY")
        assert result == "fallback-key"

    def test_should_return_none_when_no_keys_set(self, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        result = resolve_api_key("omlx", "OMLX_API_KEY")
        assert result is None

    def test_provider_key_should_take_precedence_over_fallback(self, monkeypatch):
        monkeypatch.setenv("OMLX_API_KEY", "provider-key")
        monkeypatch.setenv("LLM_API_KEY", "fallback-key")
        result = resolve_api_key("omlx", "OMLX_API_KEY")
        assert result == "provider-key"

    def test_should_return_fallback_when_key_env_is_none(self, monkeypatch):
        monkeypatch.setenv("LLM_API_KEY", "fallback-key")
        result = resolve_api_key("llama-cpp", None)
        assert result == "fallback-key"

    def test_should_return_none_when_key_env_is_none_and_no_fallback(self, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        result = resolve_api_key("llama-cpp", None)
        assert result is None


# ── _probe_port ───────────────────────────────────────────────────────────────


def _make_urlopen_response(data: dict[str, Any]) -> MagicMock:
    """Create a mock urlopen response with JSON body."""
    body = json.dumps(data).encode()
    mock_resp = MagicMock()
    mock_resp.read.return_value = body
    mock_resp.status = 200
    return mock_resp


class TestProbePort:
    @patch("loca_llama.providers.urlopen")
    def test_should_return_online_with_models(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({
            "data": [{"id": "model-a"}, {"id": "model-b"}]
        })
        status, models, auth_error = _probe_port("127.0.0.1", 8000)
        assert status == "online"
        assert models == ["model-a", "model-b"]
        assert auth_error is None

    @patch("loca_llama.providers.urlopen")
    def test_should_return_offline_on_url_error(self, mock_urlopen):
        mock_urlopen.side_effect = URLError("Connection refused")
        status, models, auth_error = _probe_port("127.0.0.1", 8000)
        assert status == "offline"
        assert models == []
        assert auth_error is None

    @patch("loca_llama.providers.urlopen")
    def test_should_return_auth_required_on_401(self, mock_urlopen):
        error = HTTPError(
            url="http://127.0.0.1:8000/v1/models",
            code=401,
            msg="Unauthorized",
            hdrs={},
            fp=BytesIO(b""),
        )
        mock_urlopen.side_effect = error
        status, models, auth_error = _probe_port("127.0.0.1", 8000)
        assert status == "online"
        assert auth_error == "auth_required"

    @patch("loca_llama.providers.urlopen")
    def test_should_return_auth_required_on_403(self, mock_urlopen):
        error = HTTPError(
            url="http://127.0.0.1:8000/v1/models",
            code=403,
            msg="Forbidden",
            hdrs={},
            fp=BytesIO(b""),
        )
        mock_urlopen.side_effect = error
        status, models, auth_error = _probe_port("127.0.0.1", 8000)
        assert status == "online"
        assert auth_error == "auth_required"

    @patch("loca_llama.providers.urlopen")
    def test_should_include_bearer_token_when_provided(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({"data": []})
        _probe_port("127.0.0.1", 8000, api_key="test-key")
        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        assert req.get_header("Authorization") == "Bearer test-key"

    @patch("loca_llama.providers.urlopen")
    def test_should_handle_empty_data_list(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({"data": []})
        status, models, auth_error = _probe_port("127.0.0.1", 8000)
        assert status == "online"
        assert models == []
        assert auth_error is None


# ── _detect_local_provider ────────────────────────────────────────────────────


class TestDetectLocalProvider:
    @patch("loca_llama.providers._probe_port")
    def test_should_return_online_when_port_responds(self, mock_probe, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        mock_probe.return_value = ("online", ["model-x"], None)
        spec = {
            "name": "omlx", "label": "oMLX", "port": 8000,
            "key_env": "OMLX_API_KEY", "url_env": None,
            "features": {"thinking": True}, "alt_ports": [],
        }
        result = _detect_local_provider(spec)
        assert result is not None
        assert result.status == "online"
        assert result.models == ["model-x"]
        assert result.port == 8000

    @patch("loca_llama.providers._probe_port")
    def test_should_return_offline_when_no_ports_respond(self, mock_probe, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        mock_probe.return_value = ("offline", [], None)
        spec = {
            "name": "omlx", "label": "oMLX", "port": 8000,
            "key_env": "OMLX_API_KEY", "url_env": None,
            "features": {}, "alt_ports": [8001],
        }
        result = _detect_local_provider(spec)
        assert result is not None
        assert result.status == "offline"
        assert result.models == []


# ── _detect_cloud_provider ────────────────────────────────────────────────────


class TestDetectCloudProvider:
    def test_should_return_configured_when_api_key_present(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        spec = {
            "name": "anthropic", "label": "Anthropic",
            "api_url": "https://api.anthropic.com/v1/messages",
            "key_env": "ANTHROPIC_API_KEY",
            "features": {"thinking": True},
            "fallback_models": ["claude-sonnet-4-6"],
        }
        result = _detect_cloud_provider(spec)
        assert result.status == "configured"
        assert result.api_key == "sk-ant-test"
        assert result.source == "cloud"

    def test_should_return_no_key_when_missing(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        spec = {
            "name": "anthropic", "label": "Anthropic",
            "api_url": "https://api.anthropic.com/v1/messages",
            "key_env": "ANTHROPIC_API_KEY",
            "features": {},
            "fallback_models": [],
        }
        result = _detect_cloud_provider(spec)
        assert result.status == "no_key"
        assert result.api_key is None
        assert result.models == []


# ── discover_providers ────────────────────────────────────────────────────────


class TestDiscoverProviders:
    @patch("loca_llama.providers._load_dotenv_files")
    @patch("loca_llama.providers.load_config", return_value={})
    @patch("loca_llama.providers._detect_local_provider")
    def test_should_return_list_of_providers(
        self, mock_detect_local, mock_config, mock_dotenv, monkeypatch
    ):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        mock_detect_local.return_value = Provider(
            name="omlx", label="oMLX", url="http://127.0.0.1:8000",
            status="online", models=["test-model"], source="local", port=8000,
        )
        result = discover_providers(include_offline=True)
        assert isinstance(result, list)
        assert len(result) > 0

    @patch("loca_llama.providers._load_dotenv_files")
    @patch("loca_llama.providers.load_config", return_value={})
    @patch("loca_llama.providers._detect_local_provider")
    def test_should_include_local_and_cloud(
        self, mock_detect_local, mock_config, mock_dotenv, monkeypatch
    ):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        mock_detect_local.return_value = Provider(
            name="omlx", label="oMLX", url="http://127.0.0.1:8000",
            status="online", models=["test-model"], source="local", port=8000,
        )
        result = discover_providers(include_offline=True)
        sources = {p.source for p in result}
        assert "local" in sources
        assert "cloud" in sources


# ── get_env_key_status ────────────────────────────────────────────────────────


class TestGetEnvKeyStatus:
    @patch("loca_llama.providers._load_dotenv_files")
    def test_should_return_dict_of_booleans(self, mock_dotenv, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        result = get_env_key_status()
        assert isinstance(result, dict)
        for value in result.values():
            assert isinstance(value, bool)

    @patch("loca_llama.providers._load_dotenv_files")
    def test_should_never_expose_key_values(self, mock_dotenv, monkeypatch):
        monkeypatch.setenv("OMLX_API_KEY", "super-secret-key")
        monkeypatch.setenv("LLM_API_KEY", "another-secret")
        result = get_env_key_status()
        serialized = json.dumps(result)
        assert "super-secret-key" not in serialized
        assert "another-secret" not in serialized

    @patch("loca_llama.providers._load_dotenv_files")
    def test_should_include_llm_api_key(self, mock_dotenv, monkeypatch):
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        result = get_env_key_status()
        assert "LLM_API_KEY" in result

    @patch("loca_llama.providers._load_dotenv_files")
    def test_should_reflect_set_keys_as_true(self, mock_dotenv, monkeypatch):
        monkeypatch.setenv("OMLX_API_KEY", "some-key")
        result = get_env_key_status()
        assert result["OMLX_API_KEY"] is True

    @patch("loca_llama.providers._load_dotenv_files")
    def test_should_reflect_unset_keys_as_false(self, mock_dotenv, monkeypatch):
        monkeypatch.delenv("OMLX_API_KEY", raising=False)
        result = get_env_key_status()
        assert result["OMLX_API_KEY"] is False


# ── test_provider_url ─────────────────────────────────────────────────────────


class TestTestProviderUrl:
    @patch("loca_llama.providers.urlopen")
    def test_openai_compatible_should_return_model_count(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({
            "data": [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}]
        })
        result = check_provider_url("http://localhost:8000/v1/chat/completions")
        assert result["ok"] is True
        assert result["models"] == 3

    @patch("loca_llama.providers.urlopen")
    def test_connection_failure_should_return_ok_false(self, mock_urlopen):
        mock_urlopen.side_effect = URLError("Connection refused")
        result = check_provider_url("http://localhost:9999/v1/chat/completions")
        assert result["ok"] is False
        assert result["models"] == 0

    @patch("loca_llama.providers.urlopen")
    def test_auth_error_should_return_ok_false(self, mock_urlopen):
        error = HTTPError(
            url="http://localhost:8000/v1/models",
            code=401, msg="Unauthorized", hdrs={}, fp=BytesIO(b""),
        )
        mock_urlopen.side_effect = error
        result = check_provider_url("http://localhost:8000/v1/chat/completions")
        assert result["ok"] is False
        assert "401" in result["detail"]

    def test_anthropic_with_key_should_return_ok_true(self):
        result = check_provider_url(
            "https://api.anthropic.com/v1/messages", api_key="sk-ant-test"
        )
        assert result["ok"] is True
        assert result["models"] == 3

    def test_anthropic_without_key_should_return_ok_false(self):
        result = check_provider_url("https://api.anthropic.com/v1/messages")
        assert result["ok"] is False


# ── fetch_models_from_url ─────────────────────────────────────────────────────


class TestFetchModelsFromUrl:
    @patch("loca_llama.providers.urlopen")
    def test_openai_compatible_should_parse_models(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({
            "data": [
                {"id": "zeta-model"},
                {"id": "alpha-model"},
                {"id": "beta-model", "pricing": {"prompt": "0.01"}},
            ]
        })
        result = fetch_models_from_url("http://localhost:8000/v1/chat/completions")
        assert len(result) == 3

    @patch("loca_llama.providers.urlopen")
    def test_should_sort_models_by_id(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({
            "data": [{"id": "zeta"}, {"id": "alpha"}, {"id": "mid"}]
        })
        result = fetch_models_from_url("http://localhost:8000/v1/chat/completions")
        ids = [m["id"] for m in result]
        assert ids == sorted(ids)

    @patch("loca_llama.providers.urlopen")
    def test_should_include_pricing_when_available(self, mock_urlopen):
        mock_urlopen.return_value = _make_urlopen_response({
            "data": [{"id": "model-a", "pricing": {"prompt": "0.001"}}]
        })
        result = fetch_models_from_url("http://localhost:8000/v1/chat/completions")
        assert "pricing" in result[0]

    def test_anthropic_url_should_return_hardcoded_models(self):
        result = fetch_models_from_url("https://api.anthropic.com/v1/messages")
        assert len(result) == 3
        ids = [m["id"] for m in result]
        assert "claude-opus-4-6" in ids
        assert "claude-sonnet-4-6" in ids
        assert "claude-haiku-4-5" in ids


# ── Known provider data integrity ────────────────────────────────────────────


class TestKnownProviderData:
    def test_all_local_providers_should_have_name(self):
        for spec in KNOWN_LOCAL_PROVIDERS:
            assert "name" in spec and spec["name"]

    def test_all_local_providers_should_have_label(self):
        for spec in KNOWN_LOCAL_PROVIDERS:
            assert "label" in spec and spec["label"]

    def test_all_local_providers_should_have_port(self):
        for spec in KNOWN_LOCAL_PROVIDERS:
            assert "port" in spec and isinstance(spec["port"], int)

    def test_all_cloud_providers_should_have_name(self):
        for spec in KNOWN_CLOUD_PROVIDERS:
            assert "name" in spec and spec["name"]

    def test_all_cloud_providers_should_have_label(self):
        for spec in KNOWN_CLOUD_PROVIDERS:
            assert "label" in spec and spec["label"]

    def test_all_cloud_providers_should_have_api_url(self):
        for spec in KNOWN_CLOUD_PROVIDERS:
            assert "api_url" in spec and spec["api_url"]

    def test_all_cloud_providers_should_have_key_env(self):
        for spec in KNOWN_CLOUD_PROVIDERS:
            assert "key_env" in spec and spec["key_env"]

    def test_no_duplicate_names_across_all_providers(self):
        all_names = [s["name"] for s in KNOWN_LOCAL_PROVIDERS]
        all_names += [s["name"] for s in KNOWN_CLOUD_PROVIDERS]
        assert len(all_names) == len(set(all_names))

    def test_all_local_ports_should_be_valid(self):
        for spec in KNOWN_LOCAL_PROVIDERS:
            assert 1 <= spec["port"] <= 65535
            for alt in spec.get("alt_ports", []):
                assert 1 <= alt <= 65535
