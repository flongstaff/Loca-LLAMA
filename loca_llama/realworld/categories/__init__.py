"""Category registry for the realworld benchmark suite."""

from __future__ import annotations

from typing import Callable

from loca_llama.realworld.types import RealworldTask


def get_registry() -> dict[str, Callable[[], list[RealworldTask]]]:
    """Build registry mapping category names to task loaders."""
    from loca_llama.realworld.categories.dev_coding import get_tasks as dev_coding
    from loca_llama.realworld.categories.chat_assist import get_tasks as chat_assist
    from loca_llama.realworld.categories.reasoning import get_tasks as reasoning
    from loca_llama.realworld.categories.sysadmin import get_tasks as sysadmin
    from loca_llama.realworld.categories.code_review import get_tasks as code_review
    from loca_llama.realworld.categories.data_transform import get_tasks as data_transform
    from loca_llama.realworld.categories.game_dev import get_tasks as game_dev
    from loca_llama.realworld.categories.contamination import get_tasks as contamination
    return {
        "dev_coding": dev_coding,
        "chat_assist": chat_assist,
        "reasoning": reasoning,
        "sysadmin": sysadmin,
        "code_review": code_review,
        "data_transform": data_transform,
        "game_dev": game_dev,
        "contamination": contamination,
    }
