"""Tests for realworld snippet loader and task injection."""

from __future__ import annotations

import pytest

from loca_llama.realworld.loader import load_snippet, inject_snippets
from loca_llama.realworld.types import RealworldTask, ScoringTier


class TestLoadSnippet:
    def test_load_existing_snippet(self) -> None:
        content = load_snippet("snippets/scanner_quant.py")
        assert "QUANT_PATTERN" in content
        assert len(content) > 100

    def test_load_missing_snippet_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_snippet("snippets/nonexistent.py")

    def test_load_finance_snippet(self) -> None:
        content = load_snippet("snippets/finance_spending.tsx")
        assert "useLocalStorage" in content
        assert "SpendingPage" in content

    def test_load_formula_cache_snippet(self) -> None:
        content = load_snippet("snippets/formula_cache.js")
        assert "CacheManager" in content
        assert "getFromCache" in content

    def test_load_config_utils_snippet(self) -> None:
        content = load_snippet("snippets/config_utils.ts")
        assert "ConfigState" in content
        assert "buildConfiguredModel" in content

    def test_load_force_context_snippet(self) -> None:
        content = load_snippet("snippets/force_context.tsx")
        assert "ForceProvider" in content
        assert "useForce" in content

    def test_load_ansible_packages_snippet(self) -> None:
        content = load_snippet("snippets/ansible_packages.yml")
        assert "npm_packages" in content
        assert "pip_packages" in content


class TestInjectSnippets:
    def test_replaces_placeholder(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Review this:\n{snippet}",
            validation={},
            snippet_file="snippets/scanner_quant.py",
        )
        injected = inject_snippets(task)
        assert "{snippet}" not in injected.prompt
        assert "QUANT_PATTERN" in injected.prompt

    def test_no_snippet_unchanged(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Write a function",
            validation={},
        )
        injected = inject_snippets(task)
        assert injected.prompt == "Write a function"

    def test_returns_new_instance(self) -> None:
        task = RealworldTask(
            name="test",
            category="dev_coding",
            difficulty="easy",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt="Review:\n{snippet}",
            validation={},
            snippet_file="snippets/scanner_quant.py",
        )
        injected = inject_snippets(task)
        assert injected is not task
        assert task.prompt == "Review:\n{snippet}"

    def test_inject_preserves_other_fields(self) -> None:
        task = RealworldTask(
            name="my_task",
            category="code_review",
            difficulty="hard",
            scoring_tier=ScoringTier.HEURISTIC,
            prompt="Check:\n{snippet}",
            validation={"keywords": ["bug"]},
            max_tokens=2048,
            snippet_file="snippets/formula_cache.js",
        )
        injected = inject_snippets(task)
        assert injected.name == "my_task"
        assert injected.category == "code_review"
        assert injected.difficulty == "hard"
        assert injected.scoring_tier == ScoringTier.HEURISTIC
        assert injected.max_tokens == 2048
        assert injected.validation == {"keywords": ["bug"]}
