"""Custom evaluation task storage — JSON files in ~/.loca-llama/custom_evals/."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

CUSTOM_EVAL_DIR = Path.home() / ".loca-llama" / "custom_evals"

REQUIRED_FIELDS = {"name", "prompt"}


def _slugify(name: str) -> str:
    """Convert task name to filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:80] or "task"


def save_custom_task(task: dict[str, Any]) -> Path:
    """Validate and save a custom evaluation task.

    Required fields: name, prompt.
    Optional: category, difficulty, rubric, validation, turns, tool_injections.
    """
    missing = REQUIRED_FIELDS - set(task.keys())
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    CUSTOM_EVAL_DIR.mkdir(parents=True, exist_ok=True)

    task.setdefault("category", "custom")
    task.setdefault("difficulty", "medium")
    task.setdefault("created", time.time())

    slug = _slugify(task["name"])
    filepath = CUSTOM_EVAL_DIR / f"{slug}.json"

    # Avoid overwrites — append timestamp if exists
    if filepath.exists():
        filepath = CUSTOM_EVAL_DIR / f"{slug}-{int(time.time())}.json"

    tmp = filepath.with_suffix(".tmp")
    tmp.write_text(json.dumps(task, indent=2))
    tmp.rename(filepath)

    return filepath


def save_multi_turn_task(task: dict[str, Any]) -> Path:
    """Save a multi-turn task with turns and optional tool injections.

    Required: name, turns (list of {role, content}).
    Optional: validation.turn_checks, tool_injections.
    """
    if "turns" not in task or not task["turns"]:
        raise ValueError("Multi-turn tasks require a 'turns' list")
    if "name" not in task:
        raise ValueError("Task requires a 'name'")

    task.setdefault("prompt", task["turns"][0].get("content", ""))
    return save_custom_task(task)


def load_custom_tasks() -> list[dict[str, Any]]:
    """Load all custom evaluation tasks, newest first."""
    if not CUSTOM_EVAL_DIR.exists():
        return []

    tasks: list[dict[str, Any]] = []
    for path in CUSTOM_EVAL_DIR.glob("*.json"):
        try:
            data = json.loads(path.read_text())
            data["_filename"] = path.name
            tasks.append(data)
        except (json.JSONDecodeError, OSError):
            continue

    tasks.sort(key=lambda t: t.get("created", 0), reverse=True)
    return tasks


def delete_custom_task(name: str) -> bool:
    """Delete a custom task by filename (slug.json)."""
    if ".." in name or "/" in name:
        return False
    filepath = CUSTOM_EVAL_DIR / name
    if not filepath.exists() or not filepath.suffix == ".json":
        return False
    filepath.unlink()
    return True


def custom_task_to_realworld(task: dict[str, Any]) -> Any:
    """Convert a custom eval dict to a RealworldTask dataclass."""
    from loca_llama.realworld.types import RealworldTask, ScoringTier

    tier = ScoringTier.LLM_JUDGE
    if task.get("validation", {}).get("must_contain"):
        tier = ScoringTier.HEURISTIC

    return RealworldTask(
        name=task["name"],
        category=task.get("category", "custom"),
        difficulty=task.get("difficulty", "medium"),
        scoring_tier=tier,
        prompt=task.get("prompt", ""),
        validation=task.get("validation"),
        max_tokens=task.get("max_tokens", 2048),
        timeout_seconds=task.get("timeout_seconds", 120),
        turns=task.get("turns"),
        rubric=task.get("rubric"),
        system_prompt=task.get("system_prompt"),
    )
