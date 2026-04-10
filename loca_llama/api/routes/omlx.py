"""oMLX admin API integration endpoints — native benchmarks, model management, stats."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from loca_llama.benchmark_results import BenchmarkRecord, save_result, detect_hardware_string
from loca_llama.omlx_client import OmlxAdminClient, OmlxAuthError, OmlxApiError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/omlx", tags=["omlx"])


def _get_omlx_client() -> OmlxAdminClient:
    """Create and authenticate an oMLX admin client."""
    url = os.environ.get("OMLX_URL", "http://127.0.0.1:8000")
    api_key = os.environ.get("OMLX_API_KEY")
    client = OmlxAdminClient(url, api_key=api_key)
    try:
        client.login()
    except OmlxAuthError as e:
        raise HTTPException(
            status_code=503,
            detail=f"oMLX admin API not available: {e}. Set OMLX_API_KEY env var.",
        ) from e
    return client


# ── Status ────────────────────────────────────────────────────────────


@router.get("/status")
async def omlx_status() -> dict[str, Any]:
    """Get oMLX server status, loaded models, and stats."""
    try:
        client = await asyncio.to_thread(_get_omlx_client)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"oMLX not reachable: {e}") from e

    try:
        health = await asyncio.to_thread(client.get_health)
        models = await asyncio.to_thread(client.list_models)
        stats = await asyncio.to_thread(client.get_stats)
    except OmlxApiError as e:
        raise HTTPException(status_code=502, detail=f"oMLX API error: {e}") from e

    return {
        "health": health,
        "models": models,
        "stats": stats,
        "version": client.get_server_version() if health else "unknown",
    }


# ── Performance Benchmark ─────────────────────────────────────────────


@router.post("/perf")
async def start_omlx_perf(
    model_id: str,
    prompt_lengths: list[int] | None = None,
    generation_length: int = 128,
    batch_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Trigger oMLX native performance benchmark.

    WARNING: This unloads ALL other models before benchmarking.
    """
    try:
        client = await asyncio.to_thread(_get_omlx_client)
    except HTTPException:
        raise

    try:
        bench_id = await asyncio.to_thread(
            client.start_perf_benchmark,
            model_id,
            prompt_lengths or [1024, 4096],
            generation_length,
            batch_sizes,
        )
    except (OmlxApiError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return {"bench_id": bench_id, "status": "running", "model_id": model_id}


@router.get("/perf/{bench_id}/stream")
async def stream_omlx_perf(bench_id: str) -> StreamingResponse:
    """Stream oMLX performance benchmark results via SSE."""
    client = await asyncio.to_thread(_get_omlx_client)

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict | None | Exception] = asyncio.Queue()

        def _stream():
            try:
                for event in client.stream_perf_results(bench_id):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        loop.run_in_executor(None, _stream)

        while True:
            item = await queue.get()
            if item is None:
                yield "event: done\ndata: {}\n\n"
                break
            if isinstance(item, Exception):
                yield f"event: error\ndata: {json.dumps({'message': str(item)})}\n\n"
                break
            yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"

            # Save result events to unified storage
            if item["event"] == "result" and isinstance(item["data"], dict):
                try:
                    d = item["data"]
                    record = BenchmarkRecord(
                        type="omlx-perf",
                        model=d.get("model_id", "unknown"),
                        runtime="omlx",
                        tokens_per_second=d.get("gen_tps", 0),
                        ttft_ms=d.get("ttft_ms", 0),
                        total_time_ms=d.get("total_ms", 0),
                        hardware=detect_hardware_string(),
                        extra={
                            "processing_tps": d.get("processing_tps", 0),
                            "tpot_ms": d.get("tpot_ms", 0),
                            "peak_memory_bytes": d.get("peak_memory_bytes", 0),
                            "prompt_length": d.get("prompt_length", 0),
                            "batch_size": d.get("batch_size", 1),
                            "bench_id": bench_id,
                        },
                    )
                    save_result(record)
                except Exception as e:
                    logger.warning("Failed to save omlx-perf result: %s", e)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Intelligence Benchmark ────────────────────────────────────────────


@router.post("/intelligence")
async def start_omlx_intelligence(
    model_id: str,
    benchmarks: dict[str, int] | None = None,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Trigger oMLX native intelligence/accuracy benchmark."""
    try:
        client = await asyncio.to_thread(_get_omlx_client)
    except HTTPException:
        raise

    if benchmarks is None:
        benchmarks = {"mmlu": 100, "gsm8k": 100}

    try:
        bench_id = await asyncio.to_thread(
            client.start_eval_benchmark,
            model_id,
            benchmarks,
            batch_size,
        )
    except (OmlxApiError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    return {"bench_id": bench_id, "status": "running", "model_id": model_id}


@router.get("/intelligence/{bench_id}/stream")
async def stream_omlx_intelligence(bench_id: str) -> StreamingResponse:
    """Stream oMLX intelligence benchmark results via SSE."""
    client = await asyncio.to_thread(_get_omlx_client)

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict | None | Exception] = asyncio.Queue()
        accumulated_scores: dict[str, Any] = {}

        def _stream():
            try:
                for event in client.stream_eval_results(bench_id):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        loop.run_in_executor(None, _stream)

        model_id = "unknown"
        while True:
            item = await queue.get()
            if item is None:
                # Save accumulated results on completion
                if accumulated_scores:
                    try:
                        record = BenchmarkRecord(
                            type="omlx-eval",
                            model=model_id,
                            runtime="omlx",
                            hardware=detect_hardware_string(),
                            quality_scores=accumulated_scores,
                            extra={"scoring_method": "native", "bench_id": bench_id},
                        )
                        save_result(record)
                    except Exception as e:
                        logger.warning("Failed to save omlx-eval result: %s", e)
                yield "event: done\ndata: {}\n\n"
                break
            if isinstance(item, Exception):
                yield f"event: error\ndata: {json.dumps({'message': str(item)})}\n\n"
                break

            yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"

            # Accumulate results for final save
            if item["event"] == "result" and isinstance(item["data"], dict):
                d = item["data"]
                model_id = d.get("model_id", model_id)
                bench_name = d.get("benchmark", "")
                if bench_name:
                    accumulated_scores[bench_name] = {
                        "score": d.get("accuracy", d.get("score", 0)),
                        "correct": d.get("correct", 0),
                        "total": d.get("total", 0),
                    }

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Model Management ──────────────────────────────────────────────────


@router.get("/models")
async def omlx_models() -> dict[str, Any]:
    """List oMLX models with detailed status."""
    client = await asyncio.to_thread(_get_omlx_client)
    try:
        models = await asyncio.to_thread(client.list_models)
    except OmlxApiError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return {"models": models}


@router.post("/models/{model_id}/load")
async def omlx_load_model(model_id: str) -> dict[str, Any]:
    """Load a model into oMLX memory."""
    client = await asyncio.to_thread(_get_omlx_client)
    try:
        result = await asyncio.to_thread(client.load_model, model_id)
    except OmlxApiError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return result


@router.post("/models/{model_id}/unload")
async def omlx_unload_model(model_id: str) -> dict[str, Any]:
    """Unload a model from oMLX memory."""
    client = await asyncio.to_thread(_get_omlx_client)
    try:
        result = await asyncio.to_thread(client.unload_model, model_id)
    except OmlxApiError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return result
