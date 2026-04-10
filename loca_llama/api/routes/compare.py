"""Compare benchmark endpoints — side-by-side runtime comparison."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import (
    BenchmarkAggregate,
    BenchmarkStartResponse,
    CompareResult,
    CompareResponse,
    CompareStartRequest,
)
from loca_llama.api.state import AppState, CompareJob
from loca_llama.benchmark import (
    RuntimeInfo,
    aggregate_results,
    detect_all_runtimes,
    run_benchmark_suite,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


@router.post("/compare", response_model=BenchmarkStartResponse)
async def start_compare(
    req: CompareStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Compare benchmark results between two runtimes."""
    try:
        runtimes = await asyncio.to_thread(detect_all_runtimes)
    except Exception:
        logger.exception("Runtime detection failed for compare")
        raise HTTPException(status_code=500, detail="Runtime detection failed")

    runtime_a = next((r for r in runtimes if r.name == req.runtime_a), None)
    runtime_b = next((r for r in runtimes if r.name == req.runtime_b), None)

    if runtime_a is None or runtime_b is None:
        available = [r.name for r in runtimes]
        missing = []
        if runtime_a is None:
            missing.append(req.runtime_a)
        if runtime_b is None:
            missing.append(req.runtime_b)
        raise HTTPException(
            status_code=400,
            detail=f"Runtime(s) not found: {missing}. Available: {available}",
        )

    # Model must be loaded on both
    for rt in [runtime_a, runtime_b]:
        if req.model_id not in rt.models:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{req.model_id}' not loaded in {rt.name}.",
            )

    async with state._lock:
        job = state.create_compare_job(req.runtime_a, req.runtime_b, req.model_id, req.num_runs)

    task = asyncio.create_task(
        _run_compare_background(
            state, job, runtime_a, runtime_b,
            req.prompt_type, req.max_tokens, req.context_length, req.custom_prompt,
        )
    )
    job.task = task

    return BenchmarkStartResponse(job_id=job.job_id, status=job.status)


@router.get("/compare/{job_id}", response_model=CompareResponse)
async def get_compare_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> CompareResponse:
    """Poll compare job status and results."""
    job = state.compare_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Compare job '{job_id}' not found")

    results = None
    if job.results:
        results = []
        for cr in job.results:
            agg = None
            if cr.get("aggregate"):
                a = cr["aggregate"]
                agg = BenchmarkAggregate(
                    avg_tok_per_sec=round(a.get("avg_tok_per_sec", 0), 1),
                    min_tok_per_sec=round(a.get("min_tok_per_sec", 0), 1),
                    max_tok_per_sec=round(a.get("max_tok_per_sec", 0), 1),
                    median_tok_per_sec=round(a.get("median_tok_per_sec", 0), 1),
                    p95_tok_per_sec=round(a.get("p95_tok_per_sec", 0), 1),
                    stddev_tok_per_sec=round(a.get("stddev_tok_per_sec", 0), 2),
                    avg_prefill_tok_per_sec=round(a.get("avg_prefill_tok_per_sec", 0), 1),
                    avg_ttft_ms=round(a.get("avg_ttft_ms", 0), 1),
                    avg_total_ms=round(a.get("avg_total_ms", 0), 1),
                    total_tokens_generated=a.get("total_tokens_generated", 0),
                    runs=a.get("runs", 0),
                )
            results.append(CompareResult(
                runtime_name=cr["runtime_name"],
                aggregate=agg,
            ))

    return CompareResponse(
        job_id=job.job_id,
        status=job.status,
        results=results,
        speedup_pct=round(job.speedup_pct, 1) if job.speedup_pct is not None else None,
        faster_runtime=job.faster_runtime,
        error=job.error,
    )


async def _run_compare_background(
    state: AppState,
    job: CompareJob,
    runtime_a: RuntimeInfo,
    runtime_b: RuntimeInfo,
    prompt_type: str,
    max_tokens: int,
    context_length: int,
    custom_prompt: str | None = None,
) -> None:
    """Run benchmarks on two runtimes and compare results."""
    try:
        results_a = await asyncio.to_thread(
            run_benchmark_suite,
            runtime_a, job.model_id, prompt_type, job.num_runs,
            max_tokens, context_length, None, custom_prompt,
        )
        agg_a = aggregate_results(results_a)

        results_b = await asyncio.to_thread(
            run_benchmark_suite,
            runtime_b, job.model_id, prompt_type, job.num_runs,
            max_tokens, context_length, None, custom_prompt,
        )
        agg_b = aggregate_results(results_b)

        job.results = [
            {"runtime_name": runtime_a.name, "aggregate": agg_a},
            {"runtime_name": runtime_b.name, "aggregate": agg_b},
        ]

        # Calculate speedup
        speed_a = agg_a.get("avg_tok_per_sec", 0)
        speed_b = agg_b.get("avg_tok_per_sec", 0)
        if speed_a > 0 and speed_b > 0:
            if speed_a >= speed_b:
                job.faster_runtime = runtime_a.name
                job.speedup_pct = ((speed_a - speed_b) / speed_b) * 100
            else:
                job.faster_runtime = runtime_b.name
                job.speedup_pct = ((speed_b - speed_a) / speed_a) * 100

        job.status = "complete"
    except Exception as e:
        logger.error("Compare job %s failed: %s", job.job_id, e)
        job.status = "error"
        job.error = "Runtime comparison failed — check server logs"
    finally:
        job.task = None
        state.cleanup_old_jobs()
