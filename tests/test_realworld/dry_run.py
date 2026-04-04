"""Dry run: end-to-end validation of the realworld benchmark pipeline."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

from loca_llama.realworld.loader import load_all_tasks, inject_snippets
from loca_llama.realworld.types import ScoringTier, CATEGORY_WEIGHTS, PASS_THRESHOLD
from loca_llama.realworld.scoring import score_tier1, score_tier2, extract_code_block
from loca_llama.realworld.judge import score_tier3
from loca_llama.realworld import run_realworld_benchmark, results_to_record
from loca_llama.benchmark_results import save_result


def step1_validate_all_tasks():
    """Validate all 60 scenarios have correct structure."""
    tasks = load_all_tasks()
    assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"

    errors = []
    names = set()
    for t in tasks:
        if t.name in names:
            errors.append(f"DUPLICATE: {t.name}")
        names.add(t.name)
        if t.category not in CATEGORY_WEIGHTS:
            errors.append(f"{t.name}: bad category {t.category}")
        if t.difficulty not in ("easy", "medium", "hard"):
            errors.append(f"{t.name}: bad difficulty {t.difficulty}")
        if t.scoring_tier == ScoringTier.HEURISTIC:
            checks = t.validation.get("structural_checks", [])
            if not checks:
                errors.append(f"{t.name}: HEURISTIC but no structural_checks")
            else:
                w = sum(c["weight"] for c in checks)
                if abs(w - 1.0) > 0.02:
                    errors.append(f"{t.name}: weights sum to {w}")
        if t.validation.get("runnable") and "test_code" not in t.validation:
            errors.append(f"{t.name}: runnable but no test_code")
        if t.snippet_file and "{snippet}" not in t.prompt:
            errors.append(f"{t.name}: snippet_file but no placeholder")
        if t.is_multi_turn:
            for i, turn in enumerate(t.turns):
                expected = "user" if i % 2 == 0 else "assistant"
                if turn["role"] != expected:
                    errors.append(f"{t.name} turn {i}: expected {expected}")

    if errors:
        print("VALIDATION ERRORS:")
        for e in errors:
            print(f"  - {e}")
        return False
    print(f"[1/6] All 60 tasks validated OK")
    return True


def step2_test_snippet_injection():
    """Verify snippet files load and inject correctly."""
    tasks = load_all_tasks()
    snippet_tasks = [t for t in tasks if t.snippet_file]
    print(f"[2/6] Testing {len(snippet_tasks)} snippet-based tasks...")
    for t in snippet_tasks:
        injected = inject_snippets(t)
        assert "{snippet}" not in injected.prompt, f"{t.name}: placeholder not replaced"
        assert len(injected.prompt) > len(t.prompt.replace("{snippet}", "")), f"{t.name}: snippet not injected"
        print(f"  OK: {t.name} ({t.snippet_file})")
    print(f"[2/6] All {len(snippet_tasks)} snippet injections OK")
    return True


def step3_test_scoring_tiers():
    """Test scoring on synthetic known-good and known-bad responses."""
    from loca_llama.realworld.types import RealworldTask

    # Tier 1: runnable pass
    t1 = RealworldTask(
        name="test-t1", category="dev_coding", difficulty="easy",
        scoring_tier=ScoringTier.DETERMINISTIC, prompt="Write add",
        validation={
            "must_contain": ["def add"],
            "runnable": True,
            "test_code": "assert add(2, 3) == 5\nprint('PASS')",
        },
    )
    s = score_tier1("```python\ndef add(a, b):\n    return a + b\n```", t1)
    assert s == 1.0, f"Tier 1 pass expected 1.0, got {s}"

    # Tier 1: runnable fail
    s = score_tier1("```python\ndef add(a, b):\n    return a * b\n```", t1)
    assert s == 0.0, f"Tier 1 fail expected 0.0, got {s}"

    # Tier 2: full match
    t2 = RealworldTask(
        name="test-t2", category="code_review", difficulty="medium",
        scoring_tier=ScoringTier.HEURISTIC, prompt="Review",
        validation={
            "structural_checks": [
                {"pattern": "SQL.inject", "weight": 0.4, "label": "found"},
                {"pattern": "parameteriz", "weight": 0.3, "label": "fix"},
                {"pattern": "user.input", "weight": 0.3, "label": "why"},
            ],
        },
    )
    s = score_tier2("SQL injection found. Parameterize user input.", t2)
    assert s == 1.0, f"Tier 2 full expected 1.0, got {s}"

    # Tier 2: partial
    s = score_tier2("SQL injection found.", t2)
    assert 0.35 <= s <= 0.45, f"Tier 2 partial expected ~0.4, got {s}"

    # Tier 3: fallback to tier 2
    s = score_tier3("SQL injection found. Parameterize user input.", t2, None, None)
    assert s == 1.0, f"Tier 3 fallback expected 1.0, got {s}"

    print("[3/6] All scoring tiers working correctly")
    return True


def step4_mock_benchmark_run():
    """Run full benchmark with mocked API, verify 60 results."""
    mock_response = (
        "def add(a, b):\n    return a + b\n\nThis is a test response.",
        42.5,    # tps
        150.0,   # ttft_ms
        2500.0,  # total_ms
        100,     # prompt_tokens
        50,      # completion_tokens
    )

    with patch("loca_llama.realworld.runner.call_openai_api") as mock_api:
        mock_api.return_value = mock_response
        results = run_realworld_benchmark(
            base_url="http://mock:8080",
            model="dry-run-test",
            runtime_name="mock",
        )

    assert len(results) == 60, f"Expected 60 results, got {len(results)}"
    assert all(r.model == "dry-run-test" for r in results)

    # Check category distribution
    cats = {}
    for r in results:
        cats[r.category] = cats.get(r.category, 0) + 1
    expected = {"dev_coding": 12, "chat_assist": 6, "reasoning": 8, "sysadmin": 8,
                "code_review": 8, "data_transform": 6, "game_dev": 6, "contamination": 6}
    assert cats == expected, f"Category mismatch: {cats}"

    # Check scores are in valid range
    for r in results:
        assert 0.0 <= r.score <= 1.0, f"{r.task_name}: score {r.score} out of range"

    scored = sum(1 for r in results if r.score > 0)
    passed = sum(1 for r in results if r.score >= PASS_THRESHOLD)
    print(f"[4/6] Mock run: 60 results, {scored} scored > 0, {passed} passed (>= {PASS_THRESHOLD})")
    return results


def step5_test_aggregation(results):
    """Aggregate results into BenchmarkRecord and validate structure."""
    record = results_to_record(results, runtime_name="mock")
    assert record.type == "realworld"
    assert record.model == "dry-run-test"
    assert record.runtime == "mock"

    qs = record.quality_scores
    assert "pass_rate" in qs
    assert "avg_score" in qs
    assert "total_tasks" in qs
    assert qs["total_tasks"] == 60
    assert "by_category" in qs
    assert len(qs["by_category"]) == 8

    for cat, data in qs["by_category"].items():
        assert "avg_score" in data, f"{cat}: missing avg_score"
        assert "pass_count" in data, f"{cat}: missing pass_count"
        assert "total" in data, f"{cat}: missing total"
        assert "tasks" in data, f"{cat}: missing tasks"
        assert 0.0 <= data["avg_score"] <= 1.0, f"{cat}: avg_score {data['avg_score']} out of range"

    print(f"[5/6] Aggregation OK: {qs['avg_score']:.1%} avg, {qs['pass_rate']:.1%} pass rate")
    print(f"  By category:")
    for cat in sorted(qs["by_category"]):
        d = qs["by_category"][cat]
        print(f"    {cat:20s} {d['avg_score']:.1%} avg  {d['pass_count']}/{d['total']} pass")

    return record


def step6_test_report_generation(record):
    """Save result and generate HTML report."""
    # Save the mock result
    path = save_result(record)
    print(f"[6/6] Result saved to {path}")

    # Generate report — inject data directly to avoid sandbox path issues
    from loca_llama.realworld.realworld_report import _build_html, RealworldModelData
    import time as _time

    report_out = Path("/tmp/claude/loca-llama-reports/realworld_report.html")
    report_out.parent.mkdir(parents=True, exist_ok=True)

    qs = record.quality_scores
    by_cat = {cat: data.get("avg_score", 0.0) for cat, data in qs.get("by_category", {}).items()}
    all_tasks = [t for data in qs.get("by_category", {}).values() for t in data.get("tasks", [])]

    model_data = [RealworldModelData(
        model=record.model,
        runtime=record.runtime,
        hardware=record.hardware or "M4 Pro 48GB",
        overall_score=qs.get("avg_score", 0.0),
        pass_rate=qs.get("pass_rate", 0.0),
        by_category=by_cat,
        tasks=all_tasks,
        contamination=[],
    )]

    html = _build_html(model_data, _time.strftime("%Y-%m-%d %H:%M"))
    report_out.write_text(html, encoding="utf-8")

    assert len(html) > 1000, f"Report too short: {len(html)} bytes"
    assert "Realworld" in html or "realworld" in html, "Report missing title"
    assert "dry-run-test" in html, "Report missing model name"
    print(f"[6/6] Report generated: {report_out} ({len(html)} bytes)")
    return True


def main():
    print("=" * 60)
    print("REALWORLD BENCHMARK — DRY RUN VALIDATION")
    print("=" * 60)
    print()

    ok = step1_validate_all_tasks()
    if not ok:
        sys.exit(1)

    ok = step2_test_snippet_injection()
    if not ok:
        sys.exit(1)

    ok = step3_test_scoring_tiers()
    if not ok:
        sys.exit(1)

    results = step4_mock_benchmark_run()
    if not results:
        sys.exit(1)

    record = step5_test_aggregation(results)
    if not record:
        sys.exit(1)

    ok = step6_test_report_generation(record)
    if not ok:
        sys.exit(1)

    print()
    print("=" * 60)
    print("ALL 6 STEPS PASSED — READY FOR REAL BENCHMARKS")
    print("=" * 60)


if __name__ == "__main__":
    main()
