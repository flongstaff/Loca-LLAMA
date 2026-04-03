"""Sweep benchmark endpoints — run one prompt across multiple models."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import (
    BenchmarkAggregate,
    BenchmarkRunResult,
    BenchmarkStartRequest,
    BenchmarkStartResponse,
    SweepComboResult,
    SweepProgress,
    SweepStartRequest,
    SweepStatusResponse,
)
from loca_llama.api.state import MAX_ACTIVE_JOBS, AppState, SweepJob
from loca_llama.benchmark import (
    BENCH_PROMPTS,
    RuntimeInfo,
    detect_all_runtimes,
    run_benchmark_sweep,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


@router.post("/sweep", response_model=BenchmarkStartResponse)
async def start_sweep(
    req: SweepStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Start a sweep benchmark across multiple models."""
    if state.active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            status_code=429,
            detail=f"Too many active jobs ({MAX_ACTIVE_JOBS} max). Wait for current jobs to complete.",
        )

    # Detect runtimes and find the requested one
    try:
        runtimes = await asyncio.to_thread(detect_all_runtimes)
    except Exception as e:
        logger.error("Runtime detection error during sweep start: %s", e)
        raise HTTPException(
            status_code=500,
            detail="Runtime detection failed: check server logs for details",
        )

    runtime = next((r for r in runtimes if r.name == req.runtime_name), None)
    if runtime is None:
        available = [r.name for r in runtimes]
        raise HTTPException(
            status_code=400,
            detail=f"Runtime '{req.runtime_name}' not found. Available: {available}",
        )

    # Validate all requested models are loaded
    missing = [m for m in req.model_ids if m not in runtime.models]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Models not loaded in {req.runtime_name}: {missing}. "
            f"Available: {runtime.models}",
        )

    # Validate prompt type
    if req.prompt_type == "custom":
        if not req.custom_prompt or not req.custom_prompt.strip():
            raise HTTPException(
                status_code=400,
                detail="custom_prompt is required when prompt_type is 'custom'",
            )
    elif req.prompt_type not in BENCH_PROMPTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown prompt_type '{req.prompt_type}'. "
            f"Available: {[*BENCH_PROMPTS.keys(), 'custom']}",
        )

    # Create sweep job and launch background task
    async with state._lock:
        job = state.create_sweep_job(req.runtime_name, req.model_ids, req.num_runs)

    task = asyncio.create_task(
        _run_sweep_background(
            state, job, runtime, req.prompt_type, req.max_tokens, req.context_length,
            custom_prompt=req.custom_prompt,
        )
    )
    job.task = task

    return BenchmarkStartResponse(job_id=job.job_id, status=job.status)


@router.get("/sweep/{job_id}", response_model=SweepStatusResponse)
async def get_sweep_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> SweepStatusResponse:
    """Poll sweep job status, progress, and per-model results."""
    job = state.sweep_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Sweep job '{job_id}' not found")

    progress = SweepProgress(
        current_combo=job.current_combo,
        total_combos=job.total_combos,
        current_run_in_combo=job.current_run_in_combo,
        total_runs_per_combo=job.num_runs,
    )

    combo_results = None
    if job.combo_results:
        combo_results = []
        for cr in job.combo_results:
            runs = [
                BenchmarkRunResult(
                    run_number=r.run_number,
                    success=r.success,
                    tokens_per_second=round(r.tokens_per_second, 1),
                    prompt_tokens_per_second=round(r.prompt_tokens_per_second, 1),
                    time_to_first_token_ms=round(r.time_to_first_token_ms, 1),
                    total_time_ms=round(r.total_time_ms, 1),
                    prompt_tokens=r.prompt_tokens,
                    generated_tokens=r.generated_tokens,
                )
                for r in cr["results"]
            ] if cr.get("results") else None

            agg = None
            if cr.get("aggregate"):
                a = cr["aggregate"]
                agg = BenchmarkAggregate(
                    avg_tok_per_sec=round(a.get("avg_tok_per_sec", 0), 1),
                    min_tok_per_sec=round(a.get("min_tok_per_sec", 0), 1),
                    max_tok_per_sec=round(a.get("max_tok_per_sec", 0), 1),
                    avg_prefill_tok_per_sec=round(a.get("avg_prefill_tok_per_sec", 0), 1),
                    avg_ttft_ms=round(a.get("avg_ttft_ms", 0), 1),
                    avg_total_ms=round(a.get("avg_total_ms", 0), 1),
                    total_tokens_generated=a.get("total_tokens_generated", 0),
                    runs=a.get("runs", 0),
                )

            combo_results.append(SweepComboResult(
                model_id=cr["model_id"],
                runs=runs,
                aggregate=agg,
            ))

    return SweepStatusResponse(
        job_id=job.job_id,
        status=job.status,
        progress=progress,
        combo_results=combo_results,
        error=job.error,
    )


async def _run_sweep_background(
    state: AppState,
    job: SweepJob,
    runtime: RuntimeInfo,
    prompt_type: str,
    max_tokens: int,
    context_length: int,
    custom_prompt: str | None = None,
) -> None:
    """Run sweep benchmark in a background thread with progress updates."""

    loop = asyncio.get_running_loop()

    def combo_callback(current: int, total: int) -> None:
        loop.call_soon_threadsafe(setattr, job, "current_combo", current)

    def run_callback(current: int, total: int) -> None:
        loop.call_soon_threadsafe(setattr, job, "current_run_in_combo", current)

    try:
        results = await asyncio.to_thread(
            run_benchmark_sweep,
            runtime,
            job.model_ids,
            prompt_type,
            job.num_runs,
            max_tokens,
            context_length,
            combo_callback,
            run_callback,
            custom_prompt,
        )
        job.combo_results = results
        job.status = "complete"
    except Exception as e:
        logger.error("Sweep job %s failed: %s", job.job_id, e)
        job.status = "error"
        job.error = "Sweep run failed — check server logs for details"
    finally:
        job.task = None
        state.cleanup_old_jobs()
