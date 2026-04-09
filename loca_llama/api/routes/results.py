"""Saved benchmark results endpoints."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from loca_llama.benchmark_results import (
    RESULTS_DIR,
    BenchmarkRecord,
    load_results,
    categorize_model,
    detect_hardware_string,
)
from loca_llama.unified_report import load_scorecards, compute_overall_score

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/results", tags=["results"])


def _validate_filename(filename: str) -> None:
    """Reject path traversal attempts in result filenames."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")


def _find_result_file(filename: str) -> Path | None:
    """Find a result JSON file by name in the results directory."""
    path = RESULTS_DIR / filename
    if path.is_file():
        return path
    # Try with .json extension
    path_json = RESULTS_DIR / (filename + ".json")
    if path_json.is_file():
        return path_json
    return None


def _record_to_summary(rec: BenchmarkRecord, filename: str = "") -> dict[str, Any]:
    """Convert a BenchmarkRecord to a JSON-serializable summary dict."""
    summary: dict[str, Any] = {
        "filename": filename or rec.filename,
        "type": rec.type,
        "model": rec.model,
        "runtime": rec.runtime,
        "hardware": rec.hardware or detect_hardware_string(),
        "timestamp": rec.timestamp,
        "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(rec.timestamp)),
        "settings": rec.settings,
    }

    if rec.type == "speed":
        summary["metrics"] = {
            "tokens_per_second": round(rec.tokens_per_second, 1),
            "ttft_ms": round(rec.ttft_ms, 1),
            "total_time_ms": round(rec.total_time_ms, 1),
            "percentiles": rec.speed_percentiles,
        }
    elif rec.type == "quality":
        summary["metrics"] = {
            "pass_rate": rec.quality_scores.get("pass_rate", 0),
            "pass_count": rec.quality_scores.get("pass_count", 0),
            "total_runnable": rec.quality_scores.get("total_runnable", 0),
            "task_count": len(rec.quality_scores.get("tasks", [])),
        }
    elif rec.type == "eval":
        benchmarks = {}
        for k, v in rec.quality_scores.items():
            if isinstance(v, dict) and "score" in v:
                benchmarks[k] = {
                    "score": v["score"],
                    "correct": v.get("correct", 0),
                    "total": v.get("total", 0),
                }
        summary["metrics"] = {"benchmarks": benchmarks}
    elif rec.type == "sql":
        summary["metrics"] = {
            "pass_rate": rec.quality_scores.get("pass_rate", 0),
            "total_pass": rec.quality_scores.get("total_pass", 0),
            "total_questions": rec.quality_scores.get("total_questions", 0),
        }
    elif rec.type == "throughput":
        summary["metrics"] = rec.throughput_stats
    elif rec.type == "omlx-perf":
        summary["metrics"] = {
            "tokens_per_second": round(rec.tokens_per_second, 1),
            "ttft_ms": round(rec.ttft_ms, 1),
            "processing_tps": rec.extra.get("processing_tps", 0),
            "prompt_length": rec.extra.get("prompt_length", 0),
            "batch_size": rec.extra.get("batch_size", 1),
        }
    elif rec.type == "omlx-eval":
        summary["metrics"] = {"benchmarks": rec.quality_scores}
    else:
        summary["metrics"] = {}

    summary["extra"] = rec.extra
    return summary


@router.get("")
async def list_results(
    type: str | None = Query(None, description="Filter by benchmark type"),
    model: str | None = Query(None, description="Filter by model name (substring)"),
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    """List all saved benchmark results, newest first."""
    try:
        records = load_results(type_filter=type, model_filter=model, limit=limit)
    except Exception as exc:
        logger.error("Failed to load results: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    # Build summaries with filenames
    results = []
    for rec in records:
        results.append(_record_to_summary(rec))

    return {"results": results, "total": len(results)}


@router.get("/scorecards")
async def get_scorecards(
    model: str | None = Query(None, description="Filter by model name"),
) -> dict[str, Any]:
    """Aggregated per-model scorecards for leaderboard and heatmaps."""
    try:
        models_filter = [model] if model else None
        cards = load_scorecards(models=models_filter)
    except Exception as exc:
        logger.error("Failed to load scorecards: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    scorecards = []
    for card in cards:
        sc: dict[str, Any] = {
            "model": card.model,
            "runtime": card.runtime,
            "hardware": card.hardware or detect_hardware_string(),
            "overall_score": round(card.overall_score, 1),
            "category": categorize_model(card.model, card.runtime),
        }

        if card.speed_data:
            sc["speed"] = {
                "tokens_per_second": round(card.speed_data.get("tokens_per_second", 0), 1),
                "ttft_ms": round(card.speed_data.get("ttft_ms", 0), 1),
                "percentiles": card.speed_data.get("percentiles", {}),
            }

        if card.quality_data:
            sc["quality"] = {
                "pass_rate": card.quality_data.get("pass_rate", 0),
                "tasks": card.quality_data.get("tasks", []),
            }

        if card.eval_data:
            benchmarks = {}
            for k, v in card.eval_data.items():
                if isinstance(v, dict) and "score" in v:
                    benchmarks[k] = {
                        "score": v["score"],
                        "correct": v.get("correct", 0),
                        "total": v.get("total", 0),
                    }
            sc["eval"] = benchmarks

        if card.sql_data:
            sc["sql"] = {
                "pass_rate": card.sql_data.get("pass_rate", 0),
                "total_pass": card.sql_data.get("total_pass", 0),
                "total_questions": card.sql_data.get("total_questions", 0),
                "questions": card.sql_data.get("questions", []),
                "by_difficulty": card.sql_data.get("by_difficulty", {}),
            }

        if card.throughput_data:
            sc["throughput"] = card.throughput_data

        if card.omlx_perf_data:
            sc["omlx_perf"] = card.omlx_perf_data

        if card.omlx_eval_data:
            sc["omlx_eval"] = {}
            for k, v in card.omlx_eval_data.items():
                if isinstance(v, dict) and "score" in v:
                    sc["omlx_eval"][k] = {
                        "score": v["score"],
                        "correct": v.get("correct", 0),
                        "total": v.get("total", 0),
                    }

        scorecards.append(sc)

    return {"scorecards": scorecards}


@router.get("/models")
async def list_models() -> dict[str, Any]:
    """List unique models with their available benchmark types."""
    try:
        records = load_results(limit=500)
    except Exception as exc:
        logger.error("Failed to load results: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    model_info: dict[str, dict[str, Any]] = {}
    for rec in records:
        if rec.model not in model_info:
            model_info[rec.model] = {
                "model": rec.model,
                "runtime": rec.runtime,
                "category": categorize_model(rec.model, rec.runtime),
                "types": set(),
                "run_count": 0,
                "latest": rec.timestamp,
            }
        info = model_info[rec.model]
        info["types"].add(rec.type)
        info["run_count"] += 1
        info["latest"] = max(info["latest"], rec.timestamp)

    # Convert sets to lists for JSON
    models_list = []
    for info in sorted(model_info.values(), key=lambda x: x["latest"], reverse=True):
        info["types"] = sorted(info["types"])
        info["latest_date"] = time.strftime(
            "%Y-%m-%d %H:%M", time.localtime(info["latest"])
        )
        models_list.append(info)

    return {"models": models_list}


@router.get("/{filename}")
async def get_result(filename: str) -> dict[str, Any]:
    """Get full detail of a single result by filename."""
    # Prevent path traversal
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    filepath = RESULTS_DIR / filename
    if not filepath.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not filepath.exists() or not filepath.suffix == ".json":
        raise HTTPException(status_code=404, detail="Result not found")

    try:
        data = json.loads(filepath.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    return data


@router.delete("/{filename}")
async def delete_result(filename: str) -> dict[str, str]:
    """Delete a single result."""
    # Prevent path traversal (must come before existence check)
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    filepath = RESULTS_DIR / filename
    if not filepath.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not filepath.exists() or not filepath.suffix == ".json":
        raise HTTPException(status_code=404, detail="Result not found")

    try:
        filepath.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    return {"status": "deleted", "filename": filename}
