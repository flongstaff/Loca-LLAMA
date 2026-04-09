"""Standard evaluation benchmark endpoints (GSM8K, ARC, HellaSwag, IFEval, HumanEval, MMLU)."""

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

AVAILABLE_BENCHMARKS = ["gsm8k", "arc", "hellaswag", "ifeval", "humaneval", "mmlu"]


class StandardEvalStartRequest(BaseModel):
    runtime_name: str
    model_id: str
    benchmarks: list[str] = Field(default_factory=lambda: AVAILABLE_BENCHMARKS[:])
    max_samples: int | None = None


class StandardEvalStatusResponse(BaseModel):
    job_id: str
    status: str
    results: dict = {}
    error: str | None = None


@router.get("/standard-eval/available")
async def list_standard_benchmarks() -> dict:
    """Return available standard benchmark names."""
    return {"benchmarks": AVAILABLE_BENCHMARKS}


@router.post("/standard-eval", response_model=BenchmarkStartResponse)
async def start_standard_eval(
    req: StandardEvalStartRequest,
    state: AppState = Depends(get_state),
) -> BenchmarkStartResponse:
    """Start standard evaluation benchmark suite as a background task."""
    if state.active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Too many active jobs")

    # Validate benchmarks
    invalid_names = [b for b in req.benchmarks if b not in AVAILABLE_BENCHMARKS]
    if invalid_names:
        raise HTTPException(400, f"Unknown benchmarks: {invalid_names}. Available: {AVAILABLE_BENCHMARKS}")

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

    job_id = _create_job(state, req)
    asyncio.create_task(_run_benchmarks(state, job_id, rt, req))

    return BenchmarkStartResponse(job_id=job_id, status="running")


@router.get("/standard-eval/{job_id}", response_model=StandardEvalStatusResponse)
async def standard_eval_status(
    job_id: str,
    state: AppState = Depends(get_state),
) -> StandardEvalStatusResponse:
    """Check standard evaluation benchmark status."""
    job = state._standard_eval_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return StandardEvalStatusResponse(
        job_id=job["job_id"],
        status=job["status"],
        results=job.get("results", {}),
        error=job.get("error"),
    )


def _create_job(state: AppState, req: StandardEvalStartRequest) -> str:
    import uuid
    if not hasattr(state, "_standard_eval_jobs"):
        state._standard_eval_jobs = {}
    job_id = str(uuid.uuid4())
    state._standard_eval_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "model_id": req.model_id,
        "runtime_name": req.runtime_name,
        "benchmarks": req.benchmarks,
        "results": {},
    }
    return job_id


async def _run_benchmarks(
    state: AppState,
    job_id: str,
    runtime: object,
    req: StandardEvalStartRequest,
) -> None:
    """Run standard evaluation benchmarks in background."""
    job = state._standard_eval_jobs[job_id]
    try:
        from loca_llama.eval_benchmarks import run_eval_suite

        results = await asyncio.to_thread(
            run_eval_suite,
            runtime.url,
            req.model_id,
            req.benchmarks,
            max_samples=req.max_samples,
            api_key=runtime.api_key,
        )

        job["results"] = results

        # Save to disk
        record = BenchmarkRecord(
            type="eval",
            model=req.model_id,
            runtime=runtime.name,
            hardware=detect_hardware_name(),
            quality_scores=results,
        )
        save_result(record)

        job["status"] = "complete"
    except Exception as e:
        logger.exception("Standard evaluation benchmark failed: %s", e)
        job["status"] = "error"
        job["error"] = str(e)
