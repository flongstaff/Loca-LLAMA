"""Quality benchmark endpoints — 10 coding/reasoning tasks with code execution."""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import BenchmarkStartResponse
from loca_llama.api.state import AppState, BaseJob, MAX_ACTIVE_JOBS
from loca_llama.benchmark import detect_all_runtimes
from loca_llama.benchmark_results import BenchmarkRecord, detect_hardware_name, save_result

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


class QualityStartRequest(BaseModel):
    runtime_name: str
    model_ids: list[str] = Field(min_length=1)


class QualityStatusResponse(BaseModel):
    job_id: str
    status: str
    current_model: int = 0
    total_models: int = 0
    results: list[dict] = []
    error: str | None = None


@router.post("/quality", response_model=BenchmarkStartResponse)
async def start_quality_benchmark(
    req: QualityStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Start quality benchmark as a background task."""
    if state.active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Too many active jobs")

    # Validate runtime exists
    try:
        runtimes = await asyncio.to_thread(detect_all_runtimes)
    except Exception:
        raise HTTPException(500, "Runtime detection failed")

    rt = next((r for r in runtimes if r.name == req.runtime_name), None)
    if not rt:
        raise HTTPException(400, f"Runtime '{req.runtime_name}' not found")

    # Create a simple job tracker
    job_id = _create_quality_job(state, req.runtime_name, req.model_ids)

    asyncio.create_task(_run_quality(state, job_id, rt, req.model_ids))

    return BenchmarkStartResponse(job_id=job_id, status="running")


@router.get("/quality/{job_id}", response_model=QualityStatusResponse)
async def quality_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> QualityStatusResponse:
    """Check quality benchmark status."""
    job = state._quality_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return QualityStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        current_model=job.get("current_model", 0),
        total_models=job.get("total_models", 0),
        results=job.get("results", []),
        error=job.get("error"),
    )


def _create_quality_job(state: AppState, runtime_name: str, model_ids: list[str]) -> str:
    import uuid
    if not hasattr(state, "_quality_jobs"):
        state._quality_jobs = {}
    job_id = str(uuid.uuid4())
    state._quality_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "runtime_name": runtime_name,
        "model_ids": model_ids,
        "current_model": 0,
        "total_models": len(model_ids),
        "results": [],
    }
    return job_id


async def _run_quality(
    state: AppState,
    job_id: str,
    runtime: object,
    model_ids: list[str],
) -> None:
    """Run quality benchmark in background."""
    job = state._quality_jobs[job_id]
    try:
        from loca_llama.quality_bench import run_quality_benchmark

        for i, model_id in enumerate(model_ids):
            job["current_model"] = i + 1

            results = await asyncio.to_thread(
                run_quality_benchmark,
                runtime.url,
                [model_id],
                api_key=runtime.api_key,
                runtime_name=runtime.name,
            )

            # Build summary
            pass_count = sum(1 for r in results if r.composite_score >= 0.8)
            total = len(results)
            avg_score = sum(r.composite_score for r in results) / total if total else 0

            model_result = {
                "model": model_id,
                "pass_rate": pass_count / total if total else 0,
                "avg_score": avg_score,
                "total_tasks": total,
                "passed": pass_count,
                "tasks": [
                    {
                        "name": r.task_name,
                        "category": r.category,
                        "composite_score": r.composite_score,
                        "contains_score": r.contains_score,
                        "runnable_score": r.runnable_score,
                        "speed_tps": r.speed_tps,
                        "ttft_ms": r.ttft_ms,
                        "error": r.error,
                    }
                    for r in results
                ],
            }
            job["results"].append(model_result)

            # Save to disk
            record = BenchmarkRecord(
                type="quality",
                model=model_id,
                runtime=runtime.name,
                hardware=detect_hardware_name(),
                quality_scores={
                    "pass_rate": model_result["pass_rate"],
                    "avg_score": avg_score,
                    "tasks": model_result["tasks"],
                },
            )
            save_result(record)

        job["status"] = "complete"
    except Exception as e:
        logger.exception("Quality benchmark failed: %s", e)
        job["status"] = "error"
        job["error"] = str(e)
