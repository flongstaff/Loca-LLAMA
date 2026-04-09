"""Realworld benchmark endpoints — 60 practical coding/sysadmin scenarios."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import BenchmarkStartResponse
from loca_llama.api.state import AppState, MAX_ACTIVE_JOBS
from loca_llama.benchmark import detect_all_runtimes
from loca_llama.benchmark_results import BenchmarkRecord, detect_hardware_name, save_result

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmark", tags=["benchmark"])

AVAILABLE_CATEGORIES = [
    "dev_coding", "code_review", "sysadmin",
    "data_transform", "game_dev", "contamination",
]


class RealworldStartRequest(BaseModel):
    runtime_name: str
    model_id: str
    categories: list[str] | None = None
    judge_url: str | None = None
    judge_model: str | None = None
    judge_api_key: str | None = None


class RealworldStatusResponse(BaseModel):
    job_id: str
    status: str
    total_tasks: int = 0
    completed_tasks: int = 0
    results: dict = {}
    error: str | None = None


@router.get("/realworld/categories")
async def list_realworld_categories() -> dict:
    """Return available realworld benchmark categories."""
    return {"categories": AVAILABLE_CATEGORIES}


@router.post("/realworld", response_model=BenchmarkStartResponse)
async def start_realworld_benchmark(
    req: RealworldStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Start realworld benchmark suite as a background task."""
    if state.active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Too many active jobs")

    # Validate categories
    if req.categories:
        invalid = [c for c in req.categories if c not in AVAILABLE_CATEGORIES]
        if invalid:
            raise HTTPException(400, f"Unknown categories: {invalid}. Available: {AVAILABLE_CATEGORIES}")

    # Validate runtime
    try:
        runtimes = await asyncio.to_thread(detect_all_runtimes)
    except Exception:
        raise HTTPException(500, "Runtime detection failed")

    rt = next((r for r in runtimes if r.name == req.runtime_name), None)
    if not rt:
        raise HTTPException(400, f"Runtime '{req.runtime_name}' not found")

    if req.model_id not in rt.models:
        raise HTTPException(400, f"Model '{req.model_id}' not loaded in {req.runtime_name}")

    job_id = _create_realworld_job(state, req)
    asyncio.create_task(_run_realworld(state, job_id, rt, req))

    return BenchmarkStartResponse(job_id=job_id, status="running")


@router.get("/realworld/{job_id}", response_model=RealworldStatusResponse)
async def realworld_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> RealworldStatusResponse:
    """Check realworld benchmark status."""
    job = state._realworld_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return RealworldStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        total_tasks=job.get("total_tasks", 0),
        completed_tasks=job.get("completed_tasks", 0),
        results=job.get("results", {}),
        error=job.get("error"),
    )


def _create_realworld_job(state: AppState, req: RealworldStartRequest) -> str:
    import uuid
    if not hasattr(state, "_realworld_jobs"):
        state._realworld_jobs = {}
    job_id = str(uuid.uuid4())
    state._realworld_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "model_id": req.model_id,
        "runtime_name": req.runtime_name,
        "total_tasks": 0,
        "completed_tasks": 0,
        "results": {},
    }
    return job_id


async def _run_realworld(
    state: AppState,
    job_id: str,
    runtime: object,
    req: RealworldStartRequest,
) -> None:
    """Run realworld benchmark in background."""
    job = state._realworld_jobs[job_id]
    try:
        from loca_llama.realworld import run_realworld_benchmark
        from loca_llama.realworld.types import RealworldTaskResult

        task_results: list[RealworldTaskResult] = await asyncio.to_thread(
            run_realworld_benchmark,
            runtime.url,
            req.model_id,
            runtime_name=runtime.name,
            api_key=runtime.api_key,
            categories=req.categories,
            judge_url=req.judge_url,
            judge_model=req.judge_model,
            judge_api_key=req.judge_api_key,
        )

        job["total_tasks"] = len(task_results)
        job["completed_tasks"] = len(task_results)

        # Aggregate by category
        by_category: dict[str, list[float]] = {}
        for r in task_results:
            by_category.setdefault(r.category, []).append(r.final_score)

        category_scores = {
            cat: sum(scores) / len(scores) * 100
            for cat, scores in by_category.items()
        }
        overall = sum(r.final_score for r in task_results) / len(task_results) * 100 if task_results else 0

        job["results"] = {
            "overall_pct": round(overall, 1),
            "by_category": {cat: round(s, 1) for cat, s in category_scores.items()},
            "total_tasks": len(task_results),
            "tasks": [
                {
                    "task_id": r.task_id,
                    "category": r.category,
                    "final_score": r.final_score,
                    "scoring_tier": r.scoring_tier,
                }
                for r in task_results
            ],
        }

        # Save to disk
        record = BenchmarkRecord(
            type="realworld",
            model=req.model_id,
            runtime=runtime.name,
            hardware=detect_hardware_name(),
            quality_scores={
                "overall_pct": round(overall, 1),
                "by_category": job["results"]["by_category"],
                "total_tasks": len(task_results),
            },
        )
        save_result(record)

        job["status"] = "complete"
    except Exception as e:
        logger.exception("Realworld benchmark failed: %s", e)
        job["status"] = "error"
        job["error"] = str(e)
