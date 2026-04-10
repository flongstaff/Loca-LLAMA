"""Core data types for the realworld benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any


class ScoringTier(IntEnum):
    """How a task's response is validated."""

    DETERMINISTIC = 1  # exact match, regex, or structural check
    HEURISTIC = 2      # keyword presence, format checks, rubric scoring
    LLM_JUDGE = 3      # another LLM evaluates the response


CATEGORY_WEIGHTS: dict[str, int] = {
    "dev_coding": 25,
    "reasoning": 15,
    "code_review": 15,
    "chat_assist": 10,
    "sysadmin": 10,
    "data_transform": 10,
    "contamination": 10,
    "game_dev": 5,
}

PASS_THRESHOLD: float = 0.7


@dataclass
class RealworldTask:
    """A single benchmark task with prompt, validation, and metadata."""

    name: str
    category: str
    difficulty: str
    scoring_tier: ScoringTier
    prompt: str
    validation: dict[str, Any]
    max_tokens: int = 1024
    timeout_seconds: int = 60
    snippet_file: str | None = None
    turns: list[dict[str, str]] | None = None
    rubric: dict[str, str] | None = None
    system_prompt: str = "You are a senior software engineer. Be concise and correct."

    @property
    def is_multi_turn(self) -> bool:
        """True if this task uses a conversation rather than a single prompt."""
        return self.turns is not None and len(self.turns) > 0


@dataclass
class RealworldTaskResult:
    """Result of running a single realworld task against a model."""

    task_name: str
    model: str
    category: str
    score: float = 0.0
    scoring_tier: int = 1
    speed_tps: float = 0.0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    response: str = ""
    error: str = ""

    @property
    def is_pass(self) -> bool:
        """True if the score meets or exceeds the pass threshold."""
        return self.score >= PASS_THRESHOLD
