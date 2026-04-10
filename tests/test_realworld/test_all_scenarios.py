"""Comprehensive validation that all 60 realworld benchmark scenarios are correctly defined."""

from __future__ import annotations

from loca_llama.realworld.loader import load_all_tasks, load_category_tasks
from loca_llama.realworld.types import RealworldTask, ScoringTier, CATEGORY_WEIGHTS


class TestAllScenariosValid:
    def test_total_count_is_60(self):
        tasks = load_all_tasks()
        assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"

    def test_all_tasks_have_required_fields(self):
        tasks = load_all_tasks()
        for task in tasks:
            assert task.name, f"Task missing name"
            assert task.category in CATEGORY_WEIGHTS, f"Task {task.name}: invalid category {task.category}"
            assert task.difficulty in ("easy", "medium", "hard"), f"Task {task.name}: invalid difficulty {task.difficulty}"
            assert task.scoring_tier in (ScoringTier.DETERMINISTIC, ScoringTier.HEURISTIC, ScoringTier.LLM_JUDGE)
            assert task.max_tokens > 0
            assert task.timeout_seconds > 0
            # Prompt must be non-empty (even multi-turn tasks should have prompt or turns)
            if not task.is_multi_turn:
                assert len(task.prompt.strip()) > 10, f"Task {task.name}: prompt too short"

    def test_unique_names(self):
        tasks = load_all_tasks()
        names = [t.name for t in tasks]
        dupes = [n for n in names if names.count(n) > 1]
        assert len(names) == len(set(names)), f"Duplicate names: {set(dupes)}"

    def test_category_counts_match_spec(self):
        expected = {
            "dev_coding": 12, "chat_assist": 6, "reasoning": 8, "sysadmin": 8,
            "code_review": 8, "data_transform": 6, "game_dev": 6, "contamination": 6,
        }
        for cat, count in expected.items():
            tasks = load_category_tasks(cat)
            assert len(tasks) == count, f"{cat}: expected {count}, got {len(tasks)}"

    def test_runnable_tasks_have_test_code(self):
        tasks = load_all_tasks()
        for task in tasks:
            if task.validation.get("runnable", False):
                assert "test_code" in task.validation, f"{task.name}: runnable but no test_code"
                assert len(task.validation["test_code"].strip()) > 10, f"{task.name}: test_code too short"

    def test_heuristic_tasks_have_structural_checks(self):
        tasks = load_all_tasks()
        for task in tasks:
            if task.scoring_tier == ScoringTier.HEURISTIC:
                checks = task.validation.get("structural_checks", [])
                assert len(checks) > 0, f"{task.name}: HEURISTIC but no structural_checks"
                total_weight = sum(c["weight"] for c in checks)
                assert abs(total_weight - 1.0) < 0.02, f"{task.name}: weights sum to {total_weight}, not 1.0"

    def test_llm_judge_tasks_have_fallback(self):
        tasks = load_all_tasks()
        for task in tasks:
            if task.scoring_tier == ScoringTier.LLM_JUDGE:
                has_rubric = task.rubric is not None
                has_structural = len(task.validation.get("structural_checks", [])) > 0
                has_turn_checks = len(task.validation.get("turn_checks", [])) > 0
                assert has_rubric or has_structural or has_turn_checks, f"{task.name}: LLM_JUDGE but no rubric/fallback"

    def test_snippet_tasks_have_placeholder(self):
        tasks = load_all_tasks()
        for task in tasks:
            if task.snippet_file:
                assert "{snippet}" in task.prompt, f"{task.name}: has snippet_file but no {{snippet}} placeholder"

    def test_multi_turn_tasks_alternate_roles(self):
        tasks = load_all_tasks()
        for task in tasks:
            if task.is_multi_turn:
                assert len(task.turns) >= 2, f"{task.name}: less than 2 turns"
                for i, turn in enumerate(task.turns):
                    expected_role = "user" if i % 2 == 0 else "assistant"
                    assert turn["role"] == expected_role, f"{task.name} turn {i}: expected {expected_role}, got {turn['role']}"

    def test_structural_check_fields(self):
        """Every structural check has pattern, weight, and label."""
        tasks = load_all_tasks()
        for task in tasks:
            for check in task.validation.get("structural_checks", []):
                assert "pattern" in check, f"{task.name}: check missing 'pattern'"
                assert "weight" in check, f"{task.name}: check missing 'weight'"
                assert "label" in check, f"{task.name}: check missing 'label'"
                assert isinstance(check["weight"], (int, float)), f"{task.name}: weight not numeric"
                assert 0.0 < check["weight"] <= 1.0, f"{task.name}: weight {check['weight']} out of range"
