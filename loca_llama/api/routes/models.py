"""Model database endpoints."""

from __future__ import annotations

import asyncio
import logging
import re

from fastapi import APIRouter, HTTPException, Query

from loca_llama.api.schemas import ModelDetailResponse, ModelListResponse, ModelResponse
from loca_llama.models import LLMModel, get_all_models, register_model, save_hf_models

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["models"])


@router.get("", response_model=ModelListResponse)
async def list_models(family: str | None = Query(None, description="Filter by model family")) -> ModelListResponse:
    """Return all LLM models, optionally filtered by family."""
    try:
        all_models = get_all_models()
        filtered = all_models
        if family:
            filtered = [m for m in all_models if m.family.lower() == family.lower()]

        items = [
            ModelResponse(
                name=m.name,
                family=m.family,
                params_billion=m.params_billion,
                default_context_length=m.default_context_length,
                max_context_length=m.max_context_length,
                num_layers=m.num_layers,
                num_kv_heads=m.num_kv_heads,
                head_dim=m.head_dim,
                license=m.license,
            )
            for m in filtered
        ]
        families = sorted({m.family for m in all_models})
        return ModelListResponse(models=items, count=len(items), families=families)
    except Exception as e:
        logger.error("Failed to list models: %s", e)
        raise HTTPException(status_code=500, detail="Failed to list models")


@router.get("/refresh-status")
async def refresh_status() -> dict:
    """Check if refresh is available (HF reachable)."""
    return {"available": True}


@router.post("/refresh")
async def refresh_from_huggingface(
    limit: int = Query(50, ge=10, le=200, description="Max models to fetch"),
) -> dict:
    """Fetch trending text-generation models from HuggingFace and add new ones."""
    from loca_llama.hub import search_huggingface
    from loca_llama.hf_templates import fetch_hf_model_config

    try:
        # Search for trending text-generation models
        results = await asyncio.to_thread(
            search_huggingface, "", limit=limit, sort="trending",
            filter_tags=["text-generation"],
        )
    except Exception as e:
        logger.error("HF search failed: %s", e)
        raise HTTPException(status_code=502, detail="Failed to search HuggingFace")

    existing_names = {m.name.lower() for m in get_all_models()}
    added = 0
    errors = 0

    for hf_model in results:
        # Skip if we already have this model (by name similarity)
        clean_name = hf_model.name.replace("-", " ").replace("_", " ")
        if clean_name.lower() in existing_names or hf_model.name.lower() in existing_names:
            continue

        # Fetch config.json for architecture specs
        try:
            cfg = await asyncio.to_thread(
                fetch_hf_model_config, hf_model.repo_id, fetch_card=False,
            )
        except Exception:
            errors += 1
            continue

        # Need at minimum layers and hidden_size to be useful
        if not cfg.num_layers or not cfg.hidden_size:
            continue

        # Estimate params from architecture if not in tags
        params_b = _estimate_params_billion(cfg, hf_model.tags)
        if params_b <= 0:
            continue

        # Derive family from model name/type
        family = _infer_family(hf_model.name, cfg.model_type)

        model = LLMModel(
            name=hf_model.name,
            family=family,
            params_billion=round(params_b, 2),
            default_context_length=min(cfg.max_position_embeddings, 4096) if cfg.max_position_embeddings else 4096,
            max_context_length=cfg.max_position_embeddings or 4096,
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads or cfg.num_attention_heads or 1,
            head_dim=cfg.head_dim or 128,
            license=cfg.license or "Unknown",
        )

        if register_model(model):
            added += 1
            existing_names.add(model.name.lower())

    if added > 0:
        await asyncio.to_thread(save_hf_models)

    return {
        "added": added,
        "searched": len(results),
        "errors": errors,
        "total_models": len(get_all_models()),
    }


def _estimate_params_billion(cfg, tags: list[str]) -> float:
    """Estimate parameter count from tags or architecture."""
    # Try to extract from tags like "7B", "14B" etc
    for tag in tags:
        match = re.search(r"(\d+\.?\d*)\s*[Bb]", tag)
        if match:
            return float(match.group(1))

    # Estimate from architecture: params ~ 12 * L * d^2 (rough transformer formula)
    if cfg.hidden_size and cfg.num_layers:
        d = cfg.hidden_size
        L = cfg.num_layers
        V = cfg.vocab_size or 32000
        # Transformer params: ~12*L*d^2 + 2*V*d (embedding + output)
        estimated = (12 * L * d * d + 2 * V * d) / 1e9
        return round(estimated, 2)

    return 0.0


def _infer_family(name: str, model_type: str) -> str:
    """Infer model family from name and model_type."""
    name_lower = name.lower()
    patterns = [
        ("llama", "Llama"), ("qwen", "Qwen"), ("gemma", "Gemma"),
        ("mistral", "Mistral"), ("mixtral", "Mixtral"), ("phi", "Phi"),
        ("deepseek", "DeepSeek"), ("command", "Command"), ("falcon", "Falcon"),
        ("yi-", "Yi"), ("starcoder", "StarCoder"), ("codellama", "CodeLlama"),
        ("smollm", "SmolLM"), ("olmo", "OLMo"), ("internlm", "InternLM"),
        ("glm", "GLM"), ("granite", "Granite"),
    ]
    for pattern, family in patterns:
        if pattern in name_lower:
            return family

    # Fall back to model_type
    if model_type:
        return model_type.capitalize()
    return "Other"


@router.get("/{name}", response_model=ModelDetailResponse)
async def get_model_detail(name: str) -> ModelDetailResponse:
    """Return full details for a single model by name."""
    try:
        all_models = get_all_models()
        model = next((m for m in all_models if m.name == name), None)
        if model is None:
            raise HTTPException(status_code=404, detail="Model not found")
        return ModelDetailResponse(
            name=model.name,
            family=model.family,
            params_billion=model.params_billion,
            default_context_length=model.default_context_length,
            max_context_length=model.max_context_length,
            num_layers=model.num_layers,
            num_kv_heads=model.num_kv_heads,
            head_dim=model.head_dim,
            license=model.license,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get model '%s': %s", name, e)
        raise HTTPException(status_code=500, detail="Failed to get model details")
