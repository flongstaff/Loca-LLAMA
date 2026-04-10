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
from loca_llama.unified_report import (
    load_scorecards,
    compute_overall_score,
    compute_category_fingerprint,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/results", tags=["results"])


def _validate_filename(filename: str) -> None:
    """Reject path traversal attempts in result filenames."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")


def _find_result_file(filename: str) -> Path | None:
    """Find a result JSON by filename across type subdirectories."""
    if not filename.endswith(".json"):
        return None
    if RESULTS_DIR.exists():
        for subdir in RESULTS_DIR.iterdir():
            if subdir.is_dir() and not subdir.name.startswith("_"):
                candidate = subdir / filename
                if candidate.exists():
                    return candidate
        # Fallback: flat file in results root
        candidate = RESULTS_DIR / filename
        if candidate.exists():
            return candidate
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
        # Skip models with zero score and no real benchmark data
        has_data = any([
            card.speed_data,
            card.quality_data,
            card.eval_data,
            card.sql_data,
            card.realworld_data,
            card.throughput_data,
        ])
        if card.overall_score == 0 and not has_data:
            continue
        if (card.overall_score == 0
                and card.speed_data
                and card.speed_data.get("tokens_per_second", 0) == 0
                and not any([card.quality_data, card.eval_data, card.sql_data, card.realworld_data])):
            continue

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

        if card.realworld_data:
            by_cat = card.realworld_data.get("by_category", {})
            sc["realworld"] = {
                "pass_rate": card.realworld_data.get("pass_rate", 0),
                "avg_score": card.realworld_data.get("avg_score", 0),
                "total_tasks": card.realworld_data.get("total_tasks", 0),
                "score_dist": card.realworld_data.get("score_dist", {}),
                "by_category": {
                    cat: data.get("avg_score", 0)
                    for cat, data in by_cat.items()
                },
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

    # If no real results, serve bundled example data
    if not scorecards:
        example_path = Path(__file__).parent.parent.parent / "data" / "example_scorecards.json"
        if example_path.exists():
            try:
                example_cards = json.loads(example_path.read_text())
                return {"scorecards": example_cards, "is_example": True}
            except Exception:
                pass

    # Merge metadata (tags, muted) into scorecards
    meta = _load_metadata()
    for sc in scorecards:
        model_meta = meta.get(sc["model"], {})
        sc["tags"] = model_meta.get("tags", [])
        sc["muted"] = model_meta.get("muted", False)

    return {"scorecards": scorecards}


# ── Result Metadata (tags, mute) ──────────────────────────────────────

_METADATA_PATH = RESULTS_DIR / "metadata.json"


def _load_metadata() -> dict[str, Any]:
    if _METADATA_PATH.exists():
        try:
            return json.loads(_METADATA_PATH.read_text())
        except Exception:
            pass
    return {}


def _save_metadata(meta: dict[str, Any]) -> None:
    _METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    _METADATA_PATH.write_text(json.dumps(meta, indent=2))


@router.post("/{model}/tag")
async def tag_result(model: str, body: dict[str, Any]) -> dict[str, Any]:
    """Add or remove a tag from a model's results."""
    tag = body.get("tag", "").strip()
    if not tag:
        raise HTTPException(status_code=400, detail="Tag is required")
    meta = _load_metadata()
    model_meta = meta.setdefault(model, {})
    tags: list[str] = model_meta.setdefault("tags", [])
    if tag in tags:
        tags.remove(tag)
    else:
        tags.append(tag)
    _save_metadata(meta)
    return {"model": model, "tags": tags}


@router.post("/{model}/mute")
async def mute_result(model: str) -> dict[str, Any]:
    """Toggle muted state for a model."""
    meta = _load_metadata()
    model_meta = meta.setdefault(model, {})
    model_meta["muted"] = not model_meta.get("muted", False)
    _save_metadata(meta)
    return {"model": model, "muted": model_meta["muted"]}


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
    _validate_filename(filename)
    filepath = _find_result_file(filename)
    if not filepath:
        raise HTTPException(status_code=404, detail="Result not found")

    try:
        data = json.loads(filepath.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    return data


@router.delete("/{filename}")
async def delete_result(filename: str) -> dict[str, str]:
    """Delete a single result."""
    _validate_filename(filename)
    filepath = _find_result_file(filename)
    if not filepath:
        raise HTTPException(status_code=404, detail="Result not found")

    try:
        filepath.unlink()
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    return {"status": "deleted", "filename": filename}


# ── Analytics ────────────────────────────────────────────────────────────


@router.get("/analytics/fingerprints")
async def get_fingerprints() -> dict[str, Any]:
    """Category fingerprints for all models (normalized 0-1 per dimension)."""
    try:
        cards = load_scorecards()
    except Exception as exc:
        logger.error("Failed to load scorecards for fingerprints: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    fingerprints = []
    for card in cards:
        fp = compute_category_fingerprint(card, cards)
        fingerprints.append({
            "model": card.model,
            "runtime": card.runtime,
            "fingerprint": fp,
            "overall_score": round(card.overall_score, 1),
        })

    return {"fingerprints": fingerprints}


@router.get("/analytics/history/{model_name:path}")
async def get_model_history(model_name: str) -> dict[str, Any]:
    """Historical benchmark results for a specific model over time."""
    try:
        records = load_results(model_filter=model_name, limit=200)
    except Exception as exc:
        logger.error("Failed to load history for %s: %s", model_name, exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    if not records:
        raise HTTPException(status_code=404, detail="No results found for model")

    by_type: dict[str, list[dict[str, Any]]] = {}
    for rec in sorted(records, key=lambda r: r.timestamp):
        entry: dict[str, Any] = {
            "timestamp": rec.timestamp,
            "date": time.strftime("%m/%d", time.localtime(rec.timestamp)),
        }
        if rec.type == "speed":
            entry["value"] = round(rec.tokens_per_second, 1)
            entry["label"] = "tok/s"
        elif rec.type == "quality":
            entry["value"] = round(rec.quality_scores.get("pass_rate", 0) * 100, 1)
            entry["label"] = "pass %"
        elif rec.type == "eval":
            es = [v["score"] for v in rec.quality_scores.values() if isinstance(v, dict) and "score" in v]
            entry["value"] = round(sum(es) / len(es) * 100, 1) if es else 0
            entry["label"] = "eval %"
        elif rec.type == "sql":
            entry["value"] = round(rec.quality_scores.get("pass_rate", 0) * 100, 1)
            entry["label"] = "sql %"
        else:
            continue
        by_type.setdefault(rec.type, []).append(entry)

    return {"model": model_name, "history": by_type}


# ── Result metadata (tags, mute) ───────────────────────────────────────

META_FILE = RESULTS_DIR / ".meta.json"


def _load_meta() -> dict[str, Any]:
    if not META_FILE.exists():
        return {}
    try:
        return json.loads(META_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _save_meta(meta: dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = META_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.rename(META_FILE)


@router.post("/{filename}/tag")
async def tag_result(filename: str, body: dict[str, Any]) -> dict[str, Any]:
    """Add or remove a tag on a result."""
    if not _find_result_file(filename):
        raise HTTPException(status_code=404, detail="Result not found")
    tag = body.get("tag", "").strip()
    if not tag:
        raise HTTPException(status_code=400, detail="Tag is required")
    meta = _load_meta()
    entry = meta.setdefault(filename, {"tags": [], "muted": False})
    tags = entry.get("tags", [])
    if tag in tags:
        tags.remove(tag)
    else:
        tags.append(tag)
    entry["tags"] = tags
    meta[filename] = entry
    _save_meta(meta)
    return {"filename": filename, "tags": tags}


@router.post("/{filename}/mute")
async def mute_result(filename: str) -> dict[str, Any]:
    """Toggle muted state of a result."""
    if ".." in filename or "/" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    filepath = RESULTS_DIR / filename
    if not filepath.exists() or not filepath.suffix == ".json":
        raise HTTPException(status_code=404, detail="Result not found")
    meta = _load_meta()
    entry = meta.setdefault(filename, {"tags": [], "muted": False})
    entry["muted"] = not entry.get("muted", False)
    meta[filename] = entry
    _save_meta(meta)
    return {"filename": filename, "muted": entry["muted"]}


@router.get("/meta/all")
async def get_all_meta() -> dict[str, Any]:
    """Get all result metadata."""
    return _load_meta()


@router.get("/summary")
async def get_results_summary() -> dict[str, Any]:
    """Quick stats for the results dashboard header."""
    try:
        cards = load_scorecards()
    except Exception as exc:
        logger.error("Failed to load scorecards for summary: %s", exc)
        raise HTTPException(status_code=500, detail="Internal server error") from exc

    # Count result files by type
    type_counts: dict[str, int] = {}
    total_files = 0
    if RESULTS_DIR.exists():
        for subdir in RESULTS_DIR.iterdir():
            if subdir.is_dir() and not subdir.name.startswith("_"):
                count = len(list(subdir.glob("*.json")))
                type_counts[subdir.name] = count
                total_files += count

    # Compute best-in-class
    best_score = 0.0
    best_score_model = ""
    fastest = 0.0
    fastest_model = ""

    for card in cards:
        if card.overall_score > best_score:
            best_score = card.overall_score
            best_score_model = card.model
        tps = card.speed_data.get("tokens_per_second", 0) if card.speed_data else 0
        if tps > fastest:
            fastest = tps
            fastest_model = card.model

    return {
        "model_count": len(cards),
        "total_results": total_files,
        "type_counts": type_counts,
        "best_overall": {
            "score": round(best_score, 1),
            "model": best_score_model,
        },
        "fastest": {
            "tokens_per_second": round(fastest, 1),
            "model": fastest_model,
        },
        "hardware": detect_hardware_string(),
    }
