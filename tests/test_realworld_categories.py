"""Unit tests for realworld benchmark category data integrity.

Validates that all category modules produce well-formed task lists
with required fields and consistent data.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import loca_llama.realworld.categories as categories_pkg
from loca_llama.realworld.types import RealworldTask, ScoringTier, CATEGORY_WEIGHTS


# ---------------------------------------------------------------------------
# Discover all category modules dynamically
# ---------------------------------------------------------------------------

def _discover_category_modules() -> list[str]:
    """Return module names for all category files (excluding __init__)."""
    return [
        name
        for _importer, name, _ispkg in pkgutil.iter_modules(categories_pkg.__path__)
        if name != "__init__"
    ]


def _load_tasks_for_module(module_name: str) -> list[RealworldTask]:
    """Import a category module and call its get_tasks() function."""
    mod = importlib.import_module(f"loca_llama.realworld.categories.{module_name}")
    return mod.get_tasks()


CATEGORY_MODULES = _discover_category_modules()

# Preload all tasks keyed by module name for parametrized tests
ALL_TASKS_BY_MODULE: dict[str, list[RealworldTask]] = {
    mod: _load_tasks_for_module(mod) for mod in CATEGORY_MODULES
}

VALID_DIFFICULTIES = {"easy", "medium", "hard"}
VALID_SCORING_TIERS = set(ScoringTier)


# =============================================================================
# TestCategoryDataIntegrity
# =============================================================================

class TestCategoryDataIntegrity:
    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_return_non_empty_task_list(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        assert len(tasks) > 0, f"Module {module_name} returned no tasks"

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_unique_task_names_within_category(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        names = [t.name for t in tasks]
        duplicates = [n for n in names if names.count(n) > 1]
        assert len(set(names)) == len(names), (
            f"Duplicate task names in {module_name}: {set(duplicates)}"
        )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_all_required_fields(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.name, f"Task missing name in {module_name}"
            assert task.category, f"Task {task.name} missing category"
            assert task.difficulty, f"Task {task.name} missing difficulty"
            assert task.scoring_tier is not None, f"Task {task.name} missing scoring_tier"
            assert task.prompt or task.is_multi_turn, (
                f"Task {task.name} has empty prompt and is not multi-turn"
            )
            assert task.validation is not None, f"Task {task.name} missing validation"

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_valid_scoring_tiers(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.scoring_tier in VALID_SCORING_TIERS, (
                f"Task {task.name} has invalid scoring_tier: {task.scoring_tier}"
            )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_valid_difficulty(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.difficulty in VALID_DIFFICULTIES, (
                f"Task {task.name} has invalid difficulty: {task.difficulty}"
            )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_non_empty_prompt_or_turns(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            if task.is_multi_turn:
                assert len(task.turns) > 0, (
                    f"Multi-turn task {task.name} has empty turns list"
                )
            else:
                assert len(task.prompt.strip()) > 10, (
                    f"Task {task.name} has suspiciously short prompt"
                )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_category_matching_module_name(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.category == module_name, (
                f"Task {task.name} category '{task.category}' "
                f"doesn't match module '{module_name}'"
            )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_positive_max_tokens(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.max_tokens > 0, (
                f"Task {task.name} has non-positive max_tokens: {task.max_tokens}"
            )

    @pytest.mark.parametrize("module_name", CATEGORY_MODULES)
    def test_should_have_positive_timeout(self, module_name: str):
        tasks = ALL_TASKS_BY_MODULE[module_name]
        for task in tasks:
            assert task.timeout_seconds > 0, (
                f"Task {task.name} has non-positive timeout: {task.timeout_seconds}"
            )


class TestCategoryRegistration:
    def test_should_have_category_module_for_each_weight(self):
        """Every category in CATEGORY_WEIGHTS should have a module."""
        for category in CATEGORY_WEIGHTS:
            assert category in CATEGORY_MODULES, (
                f"Category '{category}' in CATEGORY_WEIGHTS but no module found"
            )

    def test_should_have_unique_task_names_across_all_categories(self):
        """Task names must be globally unique across all categories."""
        all_names: list[str] = []
        for tasks in ALL_TASKS_BY_MODULE.values():
            all_names.extend(t.name for t in tasks)
        duplicates = [n for n in all_names if all_names.count(n) > 1]
        assert len(set(all_names)) == len(all_names), (
            f"Duplicate task names across categories: {set(duplicates)}"
        )

    def test_should_have_runnable_tasks_with_test_code(self):
        """Runnable tasks must have test_code in their validation."""
        for module_name, tasks in ALL_TASKS_BY_MODULE.items():
            for task in tasks:
                if task.validation.get("runnable", False):
                    assert "test_code" in task.validation, (
                        f"Runnable task {task.name} in {module_name} "
                        f"is missing test_code"
                    )
