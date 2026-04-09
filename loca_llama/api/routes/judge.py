"""LLM-as-Judge endpoints — configure judge, score responses, re-judge results."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from loca_llama.api.routes.results import _find_result_file, _validate_filename, _validate_filename
from loca_llama.providers import load_config, save_config, resolve_api_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/judge", tags=["judge"])


# ── Models ─────────────────────────────────────────────────────────────

class JudgeConfig(BaseModel):
    url: str = ""
    model: str = ""
    api_key_env: str = ""


class ScoreRequest(BaseModel):
    task_prompt: str
    response: str
    rubric: dict[str, str] = Field(default_factory=dict)


class ScoreResponse(BaseModel):
    score: float
    dimensions: dict[str, float] = Field(default_factory=dict)
    reasoning: str = ""


# ── Config ─────────────────────────────────────────────────────────────

@router.get("/config", response_model=JudgeConfig)
async def get_judge_config() -> JudgeConfig:
    """Read judge configuration from config.yml."""
    cfg = await asyncio.to_thread(load_config)
    judge = cfg.get("judge", {})
    return JudgeConfig(
        url=judge.get("url", ""),
        model=judge.get("model", ""),
        api_key_env=judge.get("api_key_env", ""),
    )


@router.post("/config")
async def set_judge_config(req: JudgeConfig) -> dict[str, str]:
    """Save judge configuration to config.yml."""
    cfg = await asyncio.to_thread(load_config)
    cfg["judge"] = {"url": req.url, "model": req.model, "api_key_env": req.api_key_env}
    await asyncio.to_thread(save_config, cfg)
    return {"status": "ok"}


# ── Scoring ────────────────────────────────────────────────────────────

@router.post("/score", response_model=ScoreResponse)
async def score_response(req: ScoreRequest) -> ScoreResponse:
    """Score a single response using the configured judge."""
    cfg = await asyncio.to_thread(load_config)
    judge = cfg.get("judge", {})
    judge_url = judge.get("url")
    judge_model = judge.get("model")
    api_key_env = judge.get("api_key_env")

    if not judge_url or not judge_model:
        raise HTTPException(status_code=400, detail="Judge not configured. Set judge URL and model in Settings.")

    api_key = resolve_api_key("judge", api_key_env) if api_key_env else None

    try:
        from loca_llama.realworld.judge import build_judge_prompt, _call_judge, parse_judge_response

        # Build a minimal task-like structure for the judge prompt
        class _Task:
            def __init__(self, prompt: str, rubric: dict[str, str] | None):
                self.prompt = prompt
                self.rubric = rubric
                self.name = "manual_score"
                self.category = "manual"

        task = _Task(req.task_prompt, req.rubric or None)
        judge_prompt = build_judge_prompt(task, req.response)

        judge_text = await asyncio.to_thread(
            _call_judge, judge_prompt, judge_url, judge_model, api_key
        )

        score, dimensions = _parse_detailed(judge_text)
        return ScoreResponse(score=score, dimensions=dimensions, reasoning=judge_text)

    except Exception as e:
        logger.error("Judge scoring failed: %s", e)
        raise HTTPException(status_code=502, detail=f"Judge call failed: {e}")


@router.post("/rejudge/{filename}")
async def rejudge_result(filename: str) -> dict[str, Any]:
    """Re-score all tasks in a saved result using the configured judge."""
    _validate_filename(filename)
    filepath = _find_result_file(filename)
    if not filepath:
        raise HTTPException(status_code=404, detail="Result not found")

    cfg = await asyncio.to_thread(load_config)
    judge = cfg.get("judge", {})
    judge_url = judge.get("url")
    judge_model = judge.get("model")
    api_key_env = judge.get("api_key_env")

    if not judge_url or not judge_model:
        raise HTTPException(status_code=400, detail="Judge not configured")

    api_key = resolve_api_key("judge", api_key_env) if api_key_env else None

    try:
        data = json.loads(filepath.read_text())
    except (json.JSONDecodeError, OSError) as e:
        raise HTTPException(status_code=500, detail="Internal server error") from e

    from loca_llama.realworld.judge import build_judge_prompt, _call_judge

    scored = 0
    tasks = data.get("tasks", data.get("results", []))
    for task_data in tasks:
        prompt = task_data.get("prompt", task_data.get("question", ""))
        response = task_data.get("response", task_data.get("answer", ""))
        if not prompt or not response:
            continue

        class _Task:
            def __init__(self, p: str, r: dict | None):
                self.prompt = p
                self.rubric = r
                self.name = task_data.get("name", "")
                self.category = task_data.get("category", "")

        task = _Task(prompt, task_data.get("rubric"))
        judge_prompt = build_judge_prompt(task, response)

        try:
            judge_text = await asyncio.to_thread(
                _call_judge, judge_prompt, judge_url, judge_model, api_key
            )
            score, dimensions = _parse_detailed(judge_text)
            task_data["judge_score"] = score
            task_data["judge_dimensions"] = dimensions
            task_data["judge_reasoning"] = judge_text
            task_data["judge_model"] = judge_model
            scored += 1
        except Exception as e:
            logger.warning("Re-judge failed for task %s: %s", task_data.get("name", "?"), e)

    # Write back
    data["judge"] = judge_model
    data["judge_url"] = judge_url
    tmp = filepath.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.rename(filepath)

    return {"status": "ok", "scored": scored, "total": len(tasks)}


# ── Helpers ────────────────────────────────────────────────────────────

def _parse_detailed(judge_text: str) -> tuple[float, dict[str, float]]:
    """Parse judge response into (average_score_0_1, {dimension: score_0_10})."""
    import re
    dimensions: dict[str, float] = {}
    for dim in ("accuracy", "completeness", "coherence", "tone_match"):
        m = re.search(rf"{dim}\D*?(\d+(?:\.\d+)?)", judge_text, re.IGNORECASE)
        if m:
            dimensions[dim] = min(10.0, max(0.0, float(m.group(1))))

    if dimensions:
        avg = sum(dimensions.values()) / len(dimensions) / 10.0
        return round(avg, 3), dimensions

    # Fallback: look for a single score
    m = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", judge_text)
    if m:
        return round(float(m.group(1)) / 10.0, 3), {}

    return 0.0, {}
