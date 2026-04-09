"""Unit tests for loca_llama.realworld.loader."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from loca_llama.realworld.loader import inject_snippets, load_snippet
from loca_llama.realworld.types import RealworldTask, ScoringTier


# =============================================================================
# load_snippet
# =============================================================================

class TestLoadSnippet:
    def test_should_load_file_content(self, tmp_path: Path):
        snippet = tmp_path / "test_snippet.py"
        snippet.write_text("def hello(): pass", encoding="utf-8")

        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            content = load_snippet("test_snippet.py")
        assert content == "def hello(): pass"

    def test_should_raise_file_not_found_for_missing_snippet(self, tmp_path: Path):
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            with pytest.raises(FileNotFoundError, match="Snippet not found"):
                load_snippet("nonexistent.py")

    def test_should_handle_nested_path(self, tmp_path: Path):
        nested_dir = tmp_path / "snippets"
        nested_dir.mkdir()
        snippet = nested_dir / "code.tsx"
        snippet.write_text("const x = 1;", encoding="utf-8")

        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            content = load_snippet("snippets/code.tsx")
        assert content == "const x = 1;"


# =============================================================================
# inject_snippets
# =============================================================================

def _make_task(
    snippet_file: str | None = None,
    prompt: str = "Here is code:\n{snippet}\nFix it.",
) -> RealworldTask:
    return RealworldTask(
        name="test-inject",
        category="dev_coding",
        difficulty="medium",
        scoring_tier=ScoringTier.HEURISTIC,
        prompt=prompt,
        validation={},
        snippet_file=snippet_file,
    )


class TestInjectSnippets:
    def test_should_return_task_unchanged_when_no_snippet_file(self):
        task = _make_task(snippet_file=None)
        result = inject_snippets(task)
        assert result.prompt == task.prompt
        assert result is task

    def test_should_replace_placeholder_with_snippet_content(self, tmp_path: Path):
        snippet = tmp_path / "code.py"
        snippet.write_text("def foo(): return 42", encoding="utf-8")

        task = _make_task(snippet_file="code.py")
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            result = inject_snippets(task)

        assert "{snippet}" not in result.prompt
        assert "def foo(): return 42" in result.prompt

    def test_should_preserve_surrounding_prompt_text(self, tmp_path: Path):
        snippet = tmp_path / "code.py"
        snippet.write_text("INJECTED", encoding="utf-8")

        task = _make_task(snippet_file="code.py")
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            result = inject_snippets(task)

        assert result.prompt.startswith("Here is code:")
        assert result.prompt.endswith("Fix it.")

    def test_should_return_new_task_instance(self, tmp_path: Path):
        snippet = tmp_path / "code.py"
        snippet.write_text("content", encoding="utf-8")

        task = _make_task(snippet_file="code.py")
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            result = inject_snippets(task)

        assert result is not task

    def test_should_not_modify_original_task(self, tmp_path: Path):
        snippet = tmp_path / "code.py"
        snippet.write_text("new content", encoding="utf-8")

        original_prompt = "Here is code:\n{snippet}\nFix it."
        task = _make_task(snippet_file="code.py", prompt=original_prompt)
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            inject_snippets(task)

        assert task.prompt == original_prompt

    def test_should_handle_prompt_without_placeholder(self, tmp_path: Path):
        snippet = tmp_path / "code.py"
        snippet.write_text("content", encoding="utf-8")

        task = _make_task(
            snippet_file="code.py",
            prompt="No placeholder here.",
        )
        with patch("loca_llama.realworld.loader._PACKAGE_DIR", tmp_path):
            result = inject_snippets(task)

        assert result.prompt == "No placeholder here."
