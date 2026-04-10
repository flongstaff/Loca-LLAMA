"""LLM model database with specifications."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

HF_MODELS_FILE = Path.home() / ".loca-llama" / "hf_models.json"


@dataclass(frozen=True)
class LLMModel:
    name: str
    family: str
    params_billion: float
    default_context_length: int
    max_context_length: int
    num_layers: int
    num_kv_heads: int  # for GQA models, this is the KV head count
    head_dim: int
    license: str


# Comprehensive model database
MODELS: list[LLMModel] = [
    # Llama 3.2
    LLMModel("Llama 3.2 1B", "Llama", 1.24, 4096, 131072, 16, 8, 64, "Llama 3.2"),
    LLMModel("Llama 3.2 3B", "Llama", 3.21, 4096, 131072, 28, 8, 128, "Llama 3.2"),
    # Llama 3.1
    LLMModel("Llama 3.1 8B", "Llama", 8.03, 8192, 131072, 32, 8, 128, "Llama 3.1"),
    LLMModel("Llama 3.1 70B", "Llama", 70.6, 8192, 131072, 80, 8, 128, "Llama 3.1"),
    LLMModel("Llama 3.1 405B", "Llama", 405.0, 8192, 131072, 126, 8, 128, "Llama 3.1"),
    # Llama 3.3
    LLMModel("Llama 3.3 70B", "Llama", 70.6, 8192, 131072, 80, 8, 128, "Llama 3.3"),
    # Mistral / Mixtral
    LLMModel("Mistral 7B v0.3", "Mistral", 7.25, 4096, 32768, 32, 8, 128, "Apache 2.0"),
    LLMModel("Mistral Nemo 12B", "Mistral", 12.2, 4096, 131072, 40, 8, 128, "Apache 2.0"),
    LLMModel("Mixtral 8x7B", "Mixtral", 46.7, 4096, 32768, 32, 8, 128, "Apache 2.0"),
    LLMModel("Mixtral 8x22B", "Mixtral", 141.0, 4096, 65536, 56, 8, 128, "Apache 2.0"),
    LLMModel("Mistral Small 24B", "Mistral", 24.0, 4096, 32768, 40, 8, 128, "Apache 2.0"),
    # Phi
    LLMModel("Phi-3 Mini 3.8B", "Phi", 3.82, 4096, 128000, 32, 32, 96, "MIT"),
    LLMModel("Phi-3 Small 7B", "Phi", 7.39, 4096, 128000, 32, 8, 96, "MIT"),
    LLMModel("Phi-3 Medium 14B", "Phi", 14.0, 4096, 128000, 40, 10, 128, "MIT"),
    LLMModel("Phi-4 14B", "Phi", 14.7, 4096, 16384, 40, 10, 128, "MIT"),
    # Gemma 2
    LLMModel("Gemma 2 2B", "Gemma", 2.61, 4096, 8192, 26, 4, 256, "Gemma"),
    LLMModel("Gemma 2 9B", "Gemma", 9.24, 4096, 8192, 42, 8, 256, "Gemma"),
    LLMModel("Gemma 2 27B", "Gemma", 27.23, 4096, 8192, 46, 16, 128, "Gemma"),
    # Qwen 2.5
    LLMModel("Qwen 2.5 0.5B", "Qwen", 0.49, 4096, 32768, 24, 2, 64, "Apache 2.0"),
    LLMModel("Qwen 2.5 1.5B", "Qwen", 1.54, 4096, 32768, 28, 2, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 3B", "Qwen", 3.09, 4096, 32768, 36, 2, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 7B", "Qwen", 7.62, 4096, 131072, 28, 4, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 14B", "Qwen", 14.77, 4096, 131072, 48, 4, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 32B", "Qwen", 32.76, 4096, 131072, 64, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 72B", "Qwen", 72.71, 4096, 131072, 80, 8, 128, "Qwen"),
    # Qwen 2.5 Coder
    LLMModel("Qwen 2.5 Coder 7B", "Qwen", 7.62, 4096, 131072, 28, 4, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 Coder 14B", "Qwen", 14.77, 4096, 131072, 48, 4, 128, "Apache 2.0"),
    LLMModel("Qwen 2.5 Coder 32B", "Qwen", 32.76, 4096, 131072, 64, 8, 128, "Apache 2.0"),
    # Qwen 3 (April 2025) — dense transformer models
    LLMModel("Qwen 3 0.6B", "Qwen", 0.6, 32768, 40960, 28, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 3 1.7B", "Qwen", 1.7, 32768, 40960, 28, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 3 4B", "Qwen", 4.0, 32768, 131072, 36, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 3 8B", "Qwen", 8.0, 32768, 131072, 36, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 3 14B", "Qwen", 14.0, 32768, 131072, 40, 8, 128, "Apache 2.0"),
    LLMModel("Qwen 3 32B", "Qwen", 32.0, 32768, 131072, 64, 8, 128, "Apache 2.0"),
    # Qwen 3 MoE (total params listed, active params much lower)
    LLMModel("Qwen 3 30B-A3B", "Qwen", 30.5, 32768, 131072, 48, 4, 128, "Apache 2.0"),
    LLMModel("Qwen 3 235B-A22B", "Qwen", 235.0, 32768, 131072, 94, 4, 128, "Apache 2.0"),
    # Qwen 3.5 (2025) — multimodal with mixed linear/full attention
    LLMModel("Qwen 3.5 9B", "Qwen", 9.0, 4096, 262144, 32, 4, 256, "Apache 2.0"),
    LLMModel("Qwen 3.5 27B", "Qwen", 27.0, 4096, 262144, 64, 4, 256, "Apache 2.0"),
    LLMModel("Qwen 3.5 35B-A3B", "Qwen", 35.0, 4096, 262144, 40, 2, 256, "Apache 2.0"),
    LLMModel("Qwen 3.5 122B-A10B", "Qwen", 122.0, 4096, 262144, 48, 2, 256, "Apache 2.0"),
    # DeepSeek
    LLMModel("DeepSeek-R1-Distill-Qwen-1.5B", "DeepSeek", 1.78, 4096, 131072, 28, 2, 128, "MIT"),
    LLMModel("DeepSeek-R1-Distill-Qwen-7B", "DeepSeek", 7.62, 4096, 131072, 28, 4, 128, "MIT"),
    LLMModel("DeepSeek-R1-Distill-Qwen-14B", "DeepSeek", 14.77, 4096, 131072, 48, 4, 128, "MIT"),
    LLMModel("DeepSeek-R1-Distill-Qwen-32B", "DeepSeek", 32.76, 4096, 131072, 64, 8, 128, "MIT"),
    LLMModel("DeepSeek-R1-Distill-Llama-8B", "DeepSeek", 8.03, 4096, 131072, 32, 8, 128, "MIT"),
    LLMModel("DeepSeek-R1-Distill-Llama-70B", "DeepSeek", 70.6, 4096, 131072, 80, 8, 128, "MIT"),
    LLMModel("DeepSeek V3 671B", "DeepSeek", 671.0, 4096, 131072, 61, 128, 128, "DeepSeek"),
    # Command-R
    LLMModel("Command-R 35B", "Command", 35.0, 4096, 131072, 40, 8, 128, "CC-BY-NC"),
    LLMModel("Command-R+ 104B", "Command", 104.0, 4096, 131072, 64, 8, 128, "CC-BY-NC"),
    # CodeLlama
    LLMModel("CodeLlama 7B", "CodeLlama", 6.74, 4096, 16384, 32, 32, 128, "Llama 2"),
    LLMModel("CodeLlama 13B", "CodeLlama", 13.02, 4096, 16384, 40, 40, 128, "Llama 2"),
    LLMModel("CodeLlama 34B", "CodeLlama", 33.74, 4096, 16384, 48, 8, 128, "Llama 2"),
    # Yi
    LLMModel("Yi 1.5 6B", "Yi", 6.06, 4096, 32768, 32, 4, 128, "Apache 2.0"),
    LLMModel("Yi 1.5 9B", "Yi", 8.83, 4096, 32768, 32, 4, 128, "Apache 2.0"),
    LLMModel("Yi 1.5 34B", "Yi", 34.39, 4096, 32768, 60, 8, 128, "Apache 2.0"),
    # StarCoder 2
    LLMModel("StarCoder2 3B", "StarCoder", 3.03, 4096, 16384, 30, 2, 128, "BigCode-OpenRAIL-M"),
    LLMModel("StarCoder2 7B", "StarCoder", 6.74, 4096, 16384, 32, 4, 128, "BigCode-OpenRAIL-M"),
    LLMModel("StarCoder2 15B", "StarCoder", 15.73, 4096, 16384, 40, 8, 128, "BigCode-OpenRAIL-M"),
    # Nous / Hermes
    LLMModel("Nous Hermes 2 Mistral 7B", "Nous", 7.25, 4096, 32768, 32, 8, 128, "Apache 2.0"),
    # Falcon
    LLMModel("Falcon 7B", "Falcon", 6.92, 2048, 2048, 32, 1, 64, "Apache 2.0"),
    LLMModel("Falcon 40B", "Falcon", 40.0, 2048, 2048, 60, 8, 128, "Apache 2.0"),
    # Llama 4 (April 2025) — MoE, multimodal
    LLMModel("Llama 4 Scout 109B", "Llama", 109.0, 8192, 131072, 48, 8, 128, "Llama 4"),
    LLMModel("Llama 4 Maverick 402B", "Llama", 402.0, 8192, 131072, 48, 8, 128, "Llama 4"),
    # Gemma 3 (March 2025) — multimodal, hybrid sliding/global attention
    LLMModel("Gemma 3 1B", "Gemma", 1.0, 32768, 32768, 26, 1, 256, "Gemma"),
    LLMModel("Gemma 3 4B", "Gemma", 4.3, 4096, 131072, 34, 4, 256, "Gemma"),
    LLMModel("Gemma 3 12B", "Gemma", 12.2, 4096, 131072, 48, 8, 256, "Gemma"),
    LLMModel("Gemma 3 27B", "Gemma", 27.4, 4096, 131072, 62, 16, 128, "Gemma"),
    # Gemma 4 (April 2026) — PLE, MoE, variable head_dim
    LLMModel("Gemma 4 E2B", "Gemma", 2.3, 4096, 131072, 35, 1, 256, "Apache 2.0"),
    LLMModel("Gemma 4 E4B", "Gemma", 5.1, 4096, 131072, 42, 2, 256, "Apache 2.0"),
    LLMModel("Gemma 4 26B-A4B", "Gemma", 25.2, 4096, 262144, 30, 8, 256, "Apache 2.0"),
    LLMModel("Gemma 4 31B", "Gemma", 31.0, 4096, 262144, 60, 16, 256, "Apache 2.0"),
    # Phi-4-mini (Feb 2025) — GQA, LongRoPE
    LLMModel("Phi-4-mini 3.8B", "Phi", 3.8, 4096, 131072, 32, 8, 128, "MIT"),
    # Mistral Large 2 (July 2024) — dense 123B
    LLMModel("Mistral Large 2 123B", "Mistral", 123.0, 32768, 131072, 88, 8, 128, "Mistral Research"),
    # SmolLM (HuggingFace, 2024-2025)
    LLMModel("SmolLM2 360M", "SmolLM", 0.36, 8192, 8192, 32, 5, 64, "Apache 2.0"),
    LLMModel("SmolLM2 1.7B", "SmolLM", 1.7, 8192, 8192, 24, 32, 64, "Apache 2.0"),
    LLMModel("SmolLM3 3B", "SmolLM", 3.0, 8192, 131072, 36, 4, 128, "Apache 2.0"),
    # OLMo 2 (AI2, 2024-2025) — fully open
    LLMModel("OLMo 2 7B", "OLMo", 7.0, 4096, 4096, 32, 32, 128, "Apache 2.0"),
    LLMModel("OLMo 2 13B", "OLMo", 13.0, 4096, 4096, 40, 40, 128, "Apache 2.0"),
    LLMModel("OLMo 2 32B", "OLMo", 32.0, 4096, 4096, 64, 8, 128, "Apache 2.0"),
    # InternLM 3 (Jan 2025) — aggressive GQA (32:2)
    LLMModel("InternLM3 8B", "InternLM", 8.0, 32768, 196608, 48, 2, 128, "Apache 2.0"),
    # GLM-4 (THUDM/Zhipu, 2024) — GQA (32:2)
    LLMModel("GLM-4 9B", "GLM", 9.0, 8192, 131072, 40, 2, 128, "GLM-4"),
    # Granite 3.1 (IBM, Nov 2024) — muP-style scaling
    LLMModel("Granite 3.1 2B", "Granite", 2.0, 4096, 131072, 40, 8, 64, "Apache 2.0"),
    LLMModel("Granite 3.1 8B", "Granite", 8.0, 4096, 131072, 40, 8, 128, "Apache 2.0"),
    # User's Custom Models (oMLX)
    LLMModel("Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit", "Qwen", 27.0, 4096, 262144, 64, 4, 256, "MLX"),
    LLMModel("Qwen3.5-2B-6bit", "Qwen", 2.0, 4096, 262144, 28, 4, 256, "MLX"),
    LLMModel("Qwen3.5-35B-A3B-6bit", "Qwen", 35.0, 4096, 262144, 40, 2, 256, "MLX"),
    LLMModel("gpt-oss-20b-MXFP4-Q8", "GPT-OSS", 20.0, 4096, 131072, 44, 8, 128, "MXFP4"),
]

# ── Extensible model registry (HuggingFace-fetched models) ──────────────

_extra_models: list[LLMModel] = []
_builtin_names: set[str] = {m.name for m in MODELS}


def get_all_models() -> list[LLMModel]:
    """Return built-in + HF-fetched models, deduped by name."""
    seen = set()
    result = []
    for m in MODELS + _extra_models:
        if m.name not in seen:
            seen.add(m.name)
            result.append(m)
    return result


def register_model(model: LLMModel) -> bool:
    """Add a model to the extra registry. Returns True if new."""
    existing = {m.name for m in MODELS} | {m.name for m in _extra_models}
    if model.name in existing:
        return False
    _extra_models.append(model)
    return True


def load_hf_models() -> int:
    """Load previously fetched HF models from disk. Returns count loaded."""
    global _extra_models
    if not HF_MODELS_FILE.exists():
        return 0
    try:
        data = json.loads(HF_MODELS_FILE.read_text())
        loaded = []
        existing = {m.name for m in MODELS}
        for entry in data:
            if entry["name"] not in existing:
                loaded.append(LLMModel(**entry))
        _extra_models = loaded
        logger.info("Loaded %d HF models from %s", len(loaded), HF_MODELS_FILE)
        return len(loaded)
    except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
        logger.warning("Failed to load HF models: %s", e)
        return 0


def save_hf_models() -> None:
    """Persist extra models to disk."""
    HF_MODELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = [asdict(m) for m in _extra_models]
    HF_MODELS_FILE.write_text(json.dumps(data, indent=2))
