"""Prompt authoring endpoints — LLM-assisted task generation and custom eval management."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from loca_llama.custom_evals import (
    delete_custom_task,
    load_custom_tasks,
    save_custom_task,
)
from loca_llama.providers import resolve_api_key

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/author", tags=["author"])


AUTHOR_SYSTEM_PROMPT = """You are a benchmark prompt designer. Generate a structured evaluation task.
Output ONLY valid JSON with these fields:
{
  "name": "short descriptive name",
  "category": "one of: coding, reasoning, creative, systems, general",
  "difficulty": "easy, medium, or hard",
  "prompt": "the full task prompt for the LLM to answer",
  "rubric": {
    "accuracy": "what makes a 10/10 accurate answer",
    "completeness": "what makes a 10/10 complete answer",
    "coherence": "what makes a 10/10 coherent answer"
  },
  "validation": {
    "must_contain": ["key terms the answer should include"]
  }
}"""


class GenerateRequest(BaseModel):
    objective: str
    provider_url: str
    model: str
    api_key_env: str | None = None


class SaveRequest(BaseModel):
    task: dict[str, Any]


@router.post("/generate")
async def generate_prompt(req: GenerateRequest) -> dict[str, Any]:
    """Use an LLM to generate a benchmark task from an objective description."""
    if not req.objective.strip():
        raise HTTPException(status_code=400, detail="Objective is required")
    if not req.provider_url or not req.model:
        raise HTTPException(status_code=400, detail="Provider URL and model are required")

    api_key = None
    if req.api_key_env:
        api_key = resolve_api_key("author", req.api_key_env)

    user_prompt = f"Create a benchmark evaluation task for this objective:\n\n{req.objective}"

    try:
        from loca_llama.realworld.judge import _call_judge

        # Reuse the judge HTTP client for the LLM call
        raw = await asyncio.to_thread(
            _call_judge,
            f"{AUTHOR_SYSTEM_PROMPT}\n\n{user_prompt}",
            req.provider_url,
            req.model,
            api_key,
        )

        # Parse JSON from response (strip markdown fences if present)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()

        task = json.loads(cleaned)
        return {"task": task, "raw": raw}

    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="LLM response was not valid JSON. Try again.")
    except Exception as e:
        logger.error("Prompt generation failed: %s", e)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")


@router.post("/save")
async def save_task(req: SaveRequest) -> dict[str, Any]:
    """Save a custom evaluation task."""
    try:
        path = await asyncio.to_thread(save_custom_task, req.task)
        return {"status": "ok", "filename": path.name}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Save task failed: %s", e)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/list")
async def list_tasks() -> dict[str, Any]:
    """List all custom evaluation tasks."""
    tasks = await asyncio.to_thread(load_custom_tasks)
    return {"tasks": tasks, "count": len(tasks)}


@router.delete("/{name}")
async def remove_task(name: str) -> dict[str, str]:
    """Delete a custom evaluation task by filename."""
    if ".." in name or "/" in name:
        raise HTTPException(status_code=400, detail="Invalid filename")
    deleted = await asyncio.to_thread(delete_custom_task, name)
    if not deleted:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"status": "deleted", "name": name}
