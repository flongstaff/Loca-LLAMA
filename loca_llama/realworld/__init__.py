"""Realworld benchmark suite — 60 real-world scenarios across 8 categories."""

from __future__ import annotations

import time
from typing import Any

from loca_llama.benchmark_results import BenchmarkRecord, load_results
from loca_llama.realworld.loader import load_category_tasks, load_all_tasks
from loca_llama.realworld.runner import run_single_task, run_multi_turn_task
from loca_llama.realworld.types import (
    CATEGORY_WEIGHTS,
    PASS_THRESHOLD,
    RealworldTask,
    RealworldTaskResult,
)


def run_realworld_benchmark(
    base_url: str,
    model: str,
    runtime_name: str = "local",
    api_key: str | None = None,
    categories: list[str] | None = None,
    judge_url: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> list[RealworldTaskResult]:
    """Run the realworld benchmark suite and return all task results.

    If categories is provided, only those categories are loaded; otherwise all
    60 tasks are run. Progress is printed to stdout as each task runs.
    """
    if categories:
        tasks: list[RealworldTask] = []
        for cat in categories:
            tasks.extend(load_category_tasks(cat))
    else:
        tasks = load_all_tasks()

    total = len(tasks)
    results: list[RealworldTaskResult] = []

    for i, task in enumerate(tasks, start=1):
        print(f"[{i}/{total}] {task.category}/{task.name}...")
        if task.is_multi_turn:
            result = run_multi_turn_task(
                task, base_url, model, api_key, judge_url, judge_model, judge_api_key
            )
        else:
            result = run_single_task(
                task, base_url, model, api_key, judge_url, judge_model, judge_api_key
            )
        results.append(result)

    return results


def _compute_contamination_delta(
    contamination_tasks: list[dict[str, Any]],
    model: str,
) -> dict[str, Any]:
    """Compare variant benchmark scores against saved standard eval scores.

    Maps variant task names to the corresponding standard benchmark name, loads
    the latest eval record for the model, then computes the per-benchmark delta
    (variant_score - standard_score).

    Returns a dict with "avg_delta" (float) and "detail" (per-benchmark breakdown).
    """
    variant_map: dict[str, str] = {
        "gsm8k-variant": "gsm8k",
        "humaneval-variant": "humaneval",
        "arc-variant": "arc",
        "mmlu-variant": "mmlu",
        "ifeval-variant": "ifeval",
        "hellaswag-variant": "hellaswag",
    }

    # Build variant scores from the contamination task results
    variant_scores: dict[str, float] = {}
    for task in contamination_tasks:
        task_name = task.get("task_name", "")
        if task_name in variant_map:
            variant_scores[task_name] = task.get("score", 0.0)

    # Load the latest eval record for this model
    eval_records = load_results(type_filter="eval", model_filter=model, limit=1)
    standard_scores: dict[str, float] = {}
    if eval_records:
        qs = eval_records[0].quality_scores
        for bench_name in variant_map.values():
            entry = qs.get(bench_name)
            if isinstance(entry, dict) and "score" in entry:
                standard_scores[bench_name] = entry["score"]

    detail: dict[str, dict[str, float]] = {}
    deltas: list[float] = []

    for variant_name, standard_name in variant_map.items():
        if variant_name not in variant_scores:
            continue
        variant_score = variant_scores[variant_name]
        standard_score = standard_scores.get(standard_name, 0.0)
        delta = variant_score - standard_score
        detail[standard_name] = {
            "standard": standard_score,
            "variant": variant_score,
            "delta": delta,
        }
        deltas.append(delta)

    avg_delta = sum(deltas) / len(deltas) if deltas else 0.0
    return {"avg_delta": avg_delta, "detail": detail}


def results_to_record(
    results: list[RealworldTaskResult],
    runtime_name: str,
) -> BenchmarkRecord:
    """Aggregate a list of task results into a saveable BenchmarkRecord.

    Raises ValueError if results is empty.
    """
    if not results:
        raise ValueError("results must be non-empty")

    model = results[0].model

    # Group by category
    by_category: dict[str, list[RealworldTaskResult]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)

    category_summary: dict[str, Any] = {}
    contamination_tasks: list[dict[str, Any]] = []

    for cat, cat_results in by_category.items():
        avg_score = sum(r.score for r in cat_results) / len(cat_results)
        pass_count = sum(1 for r in cat_results if r.score >= PASS_THRESHOLD)
        tasks_detail = [
            {
                "task_name": r.task_name,
                "score": r.score,
                "speed_tps": r.speed_tps,
                "error": r.error,
            }
            for r in cat_results
        ]
        category_summary[cat] = {
            "avg_score": avg_score,
            "pass_count": pass_count,
            "total": len(cat_results),
            "tasks": tasks_detail,
        }
        if cat == "contamination":
            contamination_tasks = tasks_detail

    total_tasks = len(results)
    total_pass = sum(1 for r in results if r.score >= PASS_THRESHOLD)
    pass_rate = total_pass / total_tasks
    avg_score_overall = sum(r.score for r in results) / total_tasks

    score_dist = {
        "s3": sum(1 for r in results if r.score >= 0.75),
        "s2": sum(1 for r in results if 0.5 <= r.score < 0.75),
        "s1": sum(1 for r in results if 0.25 <= r.score < 0.5),
        "s0": sum(1 for r in results if r.score < 0.25),
    }

    quality_scores: dict[str, Any] = {
        "pass_rate": pass_rate,
        "avg_score": avg_score_overall,
        "total_tasks": total_tasks,
        "score_dist": score_dist,
        "by_category": category_summary,
    }

    if contamination_tasks:
        quality_scores["contamination_delta"] = _compute_contamination_delta(
            contamination_tasks, model
        )

    # Hardware detection
    hardware = ""
    try:
        from loca_llama.hardware import detect_hardware_info
        hw = detect_hardware_info()
        hardware = f"{hw.chip} {hw.total_memory_gb}GB"
    except Exception:  # noqa: BLE001
        pass

    # Average TPS from results that have a measured speed
    tps_values = [r.speed_tps for r in results if r.speed_tps > 0]
    avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0.0

    return BenchmarkRecord(
        type="realworld",  # type: ignore[arg-type]
        model=model,
        runtime=runtime_name,
        hardware=hardware,
        tokens_per_second=avg_tps,
        quality_scores=quality_scores,
    )
