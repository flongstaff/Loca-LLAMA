"""Snippet loader and task hydration for the realworld benchmark suite."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from loca_llama.realworld.types import RealworldTask

_PACKAGE_DIR = Path(__file__).resolve().parent


def load_snippet(snippet_path: str) -> str:
    """Load a code snippet file relative to the realworld package."""
    full_path = _PACKAGE_DIR / snippet_path
    if not full_path.exists():
        raise FileNotFoundError(f"Snippet not found: {full_path}")
    return full_path.read_text(encoding="utf-8")


def inject_snippets(task: RealworldTask) -> RealworldTask:
    """Replace {snippet} placeholder in task prompt with actual file content."""
    if not task.snippet_file:
        return task
    content = load_snippet(task.snippet_file)
    new_prompt = task.prompt.replace("{snippet}", content)
    return replace(task, prompt=new_prompt)


def load_category_tasks(category: str) -> list[RealworldTask]:
    """Load all tasks for a given category."""
    from loca_llama.realworld.categories import get_registry
    registry = get_registry()
    if category not in registry:
        raise ValueError(f"Unknown category: {category}. Available: {', '.join(sorted(registry))}")
    return registry[category]()


def load_all_tasks() -> list[RealworldTask]:
    """Load all 60 tasks across all categories."""
    from loca_llama.realworld.categories import get_registry
    registry = get_registry()
    all_tasks: list[RealworldTask] = []
    for category in sorted(registry):
        all_tasks.extend(registry[category]())
    return all_tasks
