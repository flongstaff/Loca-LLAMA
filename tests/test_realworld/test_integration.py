"""Integration tests for loca_llama.realworld entry point and result aggregation."""

from unittest.mock import patch

import pytest

from loca_llama.realworld import run_realworld_benchmark, results_to_record
from loca_llama.realworld.types import RealworldTaskResult, PASS_THRESHOLD


class TestResultsToRecord:
    def test_aggregation(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=1.0, speed_tps=40.0),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.5, speed_tps=38.0),
            RealworldTaskResult(task_name="t3", model="m1", category="reasoning", score=0.8, speed_tps=42.0),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.type == "realworld"
        assert record.model == "m1"
        assert record.runtime == "omlx"
        qs = record.quality_scores
        assert qs["total_tasks"] == 3
        assert "by_category" in qs
        assert qs["by_category"]["dev_coding"]["total"] == 2
        assert qs["by_category"]["dev_coding"]["avg_score"] == 0.75

    def test_pass_rate(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=0.9),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.3),
            RealworldTaskResult(task_name="t3", model="m1", category="dev_coding", score=0.8),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.quality_scores["pass_rate"] == 2 / 3

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            results_to_record([], "omlx")

    def test_avg_tps_excludes_zero(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=0.9, speed_tps=0.0),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.8, speed_tps=40.0),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.tokens_per_second == 40.0

    def test_avg_tps_all_zero(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=0.9, speed_tps=0.0),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.tokens_per_second == 0.0

    def test_category_pass_count(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="reasoning", score=PASS_THRESHOLD),
            RealworldTaskResult(task_name="t2", model="m1", category="reasoning", score=PASS_THRESHOLD - 0.01),
        ]
        record = results_to_record(results, runtime_name="omlx")
        cat = record.quality_scores["by_category"]["reasoning"]
        assert cat["pass_count"] == 1
        assert cat["total"] == 2

    def test_model_taken_from_first_result(self):
        results = [
            RealworldTaskResult(task_name="t1", model="model-a", category="dev_coding", score=0.8),
            RealworldTaskResult(task_name="t2", model="model-b", category="dev_coding", score=0.9),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.model == "model-a"

    def test_overall_avg_score(self):
        results = [
            RealworldTaskResult(task_name="t1", model="m1", category="dev_coding", score=0.6),
            RealworldTaskResult(task_name="t2", model="m1", category="dev_coding", score=0.8),
        ]
        record = results_to_record(results, runtime_name="omlx")
        assert record.quality_scores["avg_score"] == pytest.approx(0.7)


class TestRunRealworldBenchmark:
    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_specific_category(self, mock_api):
        mock_api.return_value = ("def add(a, b): return a + b", 40.0, 100.0, 2000.0, 50, 30)
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="test-model",
            categories=["dev_coding"],
            runtime_name="test",
        )
        assert len(results) == 12

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_all_60(self, mock_api):
        mock_api.return_value = ("response text", 40.0, 100.0, 2000.0, 50, 30)
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="test-model",
            runtime_name="test",
        )
        assert len(results) == 60

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_results_carry_model(self, mock_api):
        mock_api.return_value = ("response text", 35.0, 90.0, 1800.0, 40, 25)
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="my-model",
            categories=["game_dev"],
            runtime_name="test",
        )
        assert all(r.model == "my-model" for r in results)

    @patch("loca_llama.realworld.runner.call_openai_api")
    def test_api_exception_yields_zero_score(self, mock_api):
        mock_api.side_effect = ConnectionError("refused")
        results = run_realworld_benchmark(
            base_url="http://localhost:8080",
            model="test-model",
            categories=["game_dev"],
            runtime_name="test",
        )
        assert all(r.score == 0.0 for r in results)
        assert all(r.error for r in results)
