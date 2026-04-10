"""Sweep benchmark endpoints — run one prompt across multiple models."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from loca_llama.api.dependencies import get_state
from loca_llama.api.schemas import (
    BenchmarkAggregate,
    BenchmarkRunResult,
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
    aggregate_results,
    detect_all_runtimes,
    run_benchmark_suite,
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


@router.get("/sweep/{job_id}/stream")
async def stream_sweep(
    job_id: str,
    state: AppState = Depends(get_state),
) -> StreamingResponse:
    """Stream sweep progress via Server-Sent Events.

    Events:
      - progress: {model, model_index, total_models, run, total_runs}
      - run_complete: {model, model_index, run, tokens_per_second, ttft_ms}
      - model_complete: {model, model_index, aggregate}
      - complete: {}
      - error: {message}
    """
    job = state.sweep_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Sweep job '{job_id}' not found")

    async def event_generator():
        cursor = 0
        try:
            while True:
                # Read new events from the append-only log
                events = job.events
                if cursor < len(events):
                    for evt in events[cursor:]:
                        event_type = evt.get("type", "progress")
                        data = json.dumps({k: v for k, v in evt.items() if k != "type"})
                        yield f"event: {event_type}\ndata: {data}\n\n"
                        if event_type in ("complete", "error"):
                            return
                    cursor = len(events)

                # Job finished but no terminal event yet — check status
                if job.status in ("complete", "error"):
                    # Final safety: if background worker set status without event
                    if cursor >= len(job.events):
                        if job.status == "error":
                            data = json.dumps({"message": job.error or "Unknown error"})
                            yield f"event: error\ndata: {data}\n\n"
                        else:
                            yield f"event: complete\ndata: {{}}\n\n"
                        return

                await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            return

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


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
    """Run sweep benchmark with per-run SSE event pushing.

    Instead of calling run_benchmark_sweep (which returns all at once),
    we inline the model loop to push events after each run and model.
    """
    loop = asyncio.get_running_loop()
    total_models = len(job.model_ids)

    def _push_event(evt: dict) -> None:
        """Thread-safe append to event log."""
        loop.call_soon_threadsafe(job.events.append, evt)

    try:
        for model_idx, model_id in enumerate(job.model_ids):
            # Update progress tracking
            loop.call_soon_threadsafe(setattr, job, "current_combo", model_idx + 1)
            loop.call_soon_threadsafe(setattr, job, "current_run_in_combo", 0)

            _push_event({
                "type": "progress",
                "model": model_id,
                "model_index": model_idx + 1,
                "total_models": total_models,
                "run": 0,
                "total_runs": job.num_runs,
            })

            # Run benchmark for this model — use a per-run callback to emit events
            run_results_for_model: list = []

            def make_run_callback(m_id: str, m_idx: int):
                """Create a closure capturing model context for the run callback."""
                def _on_run(current: int, total: int) -> None:
                    loop.call_soon_threadsafe(setattr, job, "current_run_in_combo", current)
                    _push_event({
                        "type": "progress",
                        "model": m_id,
                        "model_index": m_idx + 1,
                        "total_models": total_models,
                        "run": current,
                        "total_runs": total,
                    })
                return _on_run

            results = await asyncio.to_thread(
                run_benchmark_suite,
                runtime,
                model_id,
                prompt_type,
                job.num_runs,
                max_tokens,
                context_length,
                make_run_callback(model_id, model_idx),
                custom_prompt,
            )

            # Emit run_complete for each result
            for r in results:
                _push_event({
                    "type": "run_complete",
                    "model": model_id,
                    "model_index": model_idx + 1,
                    "run": r.run_number,
                    "success": r.success,
                    "tokens_per_second": round(r.tokens_per_second, 1),
                    "ttft_ms": round(r.time_to_first_token_ms, 1),
                })

            # Aggregate and store
            agg = aggregate_results(results)
            combo_entry = {
                "model_id": model_id,
                "results": results,
                "aggregate": agg,
            }
            loop.call_soon_threadsafe(job.combo_results.append, combo_entry)

            # Emit model_complete with aggregate summary
            _push_event({
                "type": "model_complete",
                "model": model_id,
                "model_index": model_idx + 1,
                "aggregate": {
                    "avg_tok_per_sec": round(agg.get("avg_tok_per_sec", 0), 1),
                    "min_tok_per_sec": round(agg.get("min_tok_per_sec", 0), 1),
                    "max_tok_per_sec": round(agg.get("max_tok_per_sec", 0), 1),
                    "avg_prefill_tok_per_sec": round(agg.get("avg_prefill_tok_per_sec", 0), 1),
                    "avg_ttft_ms": round(agg.get("avg_ttft_ms", 0), 1),
                    "runs": agg.get("runs", 0),
                },
            })

        job.status = "complete"
        _push_event({"type": "complete"})

    except Exception as e:
        logger.error("Sweep job %s failed: %s", job.job_id, e)
        job.status = "error"
        job.error = "Sweep run failed — check server logs for details"
        _push_event({"type": "error", "message": job.error})
    finally:
        job.task = None
        state.cleanup_old_jobs()
