"""Throughput benchmark endpoints — concurrent load testing."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import (
    BenchmarkStartResponse,
    ThroughputRequestResult,
    ThroughputResponse,
    ThroughputStartRequest,
)
from loca_llama.api.state import MAX_ACTIVE_JOBS, AppState, ThroughputJob
from loca_llama.benchmark import RuntimeInfo, detect_all_runtimes
from loca_llama.throughput import run_throughput_test

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


@router.post("/throughput", response_model=BenchmarkStartResponse)
async def start_throughput(
    req: ThroughputStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Start a concurrent throughput test as a background task."""
    if state.active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=429,
            detail=f"Too many active jobs ({MAX_ACTIVE_JOBS} max). Wait for current jobs to complete.",
        )
    try:
        runtimes = await asyncio.to_thread(detect_all_runtimes)
    except Exception:
        logger.exception("Runtime detection failed for throughput")
        raise HTTPException(status_code=500, detail="Runtime detection failed")

    runtime = next((r for r in runtimes if r.name == req.runtime_name), None)
    if runtime is None:
        raise HTTPException(
            status_code=400,
            detail=f"Runtime '{req.runtime_name}' not found. Available: {[r.name for r in runtimes]}",
        )

    if req.model_id not in runtime.models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{req.model_id}' not loaded in {req.runtime_name}.",
        )

    async with state._lock:
        job = state.create_throughput_job(req.runtime_name, req.model_id, req.concurrency, req.total_requests)

    task = asyncio.create_task(
        _run_throughput_background(state, job, runtime, req.prompt, req.max_tokens, req.concurrency, req.total_requests)
    )
    job.task = task

    return BenchmarkStartResponse(job_id=job.job_id, status=job.status)


@router.get("/throughput/{job_id}", response_model=ThroughputResponse)
async def get_throughput_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> ThroughputResponse:
    """Poll throughput test status and results."""
    job = state.throughput_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Throughput job '{job_id}' not found")

    per_request = None
    if job.result and job.result.get("per_request"):
        per_request = [
            ThroughputRequestResult(
                request_id=r.get("request_id", 0),
                success=r.get("success", False),
                tokens_generated=r.get("tokens_generated", 0),
                elapsed_ms=round(r.get("elapsed_ms", 0), 1),
                tokens_per_second=round(r.get("tokens_per_second", 0), 1),
                error=r.get("error"),
            )
            for r in job.result["per_request"]
        ]

    return ThroughputResponse(
        job_id=job.job_id,
        status=job.status,
        concurrency=job.result.get("concurrency", job.concurrency),
        total_requests=job.result.get("total_requests", job.total_requests),
        successful_requests=job.result.get("successful_requests", 0),
        failed_requests=job.result.get("failed_requests", 0),
        total_tokens=job.result.get("total_tokens", 0),
        elapsed_seconds=round(job.result.get("elapsed_seconds", 0), 2),
        throughput_tps=round(job.result.get("throughput_tps", 0), 1),
        avg_latency_ms=round(job.result.get("avg_latency_ms", 0), 1),
        min_latency_ms=round(job.result.get("min_latency_ms", 0), 1),
        max_latency_ms=round(job.result.get("max_latency_ms", 0), 1),
        error_rate=round(job.result.get("error_rate", 0), 3),
        per_request=per_request,
        error=job.error,
    )


async def _run_throughput_background(
    state: AppState,
    job: ThroughputJob,
    runtime: RuntimeInfo,
    prompt: str,
    max_tokens: int,
    concurrency: int,
    total_requests: int,
) -> None:
    """Run throughput test in background thread."""
    loop = asyncio.get_running_loop()

    def progress_callback(completed: int, total: int) -> None:
        loop.call_soon_threadsafe(setattr, job, "completed_requests", completed)

    try:
        result = await asyncio.to_thread(
            run_throughput_test,
            runtime.url,
            job.model_id,
            concurrency,
            total_requests,
            prompt,
            max_tokens,
            runtime.api_key,
            progress_callback,
        )
        # Convert dataclass to dict for storage
        from dataclasses import asdict
        job.result = asdict(result)
        job.status = "complete"
    except Exception as e:
        logger.error("Throughput job %s failed: %s", job.job_id, e)
        job.status = "error"
        job.error = "Throughput test failed — check server logs"
    finally:
        job.task = None
        state.cleanup_old_jobs()
