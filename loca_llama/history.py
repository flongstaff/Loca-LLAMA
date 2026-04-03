"""Unified history and change tracking for benchmarks, settings, and events.

Logs all benchmark results, settings changes, API failures, and oMLX events
to a structured JSON history file at ~/.loca-llama/history/.

Each entry is timestamped and categorized. The history can be exported
to human-readable markdown for docs/benchmark_history.md.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

HISTORY_DIR = Path.home() / ".loca-llama" / "history"

EventType = Literal[
    "benchmark_complete",
    "benchmark_failed",
    "settings_changed",
    "omlx_perf_complete",
    "omlx_eval_complete",
    "omlx_submission",
    "api_failure",
    "api_change",
    "crash",
    "note",
]


@dataclass
class HistoryEvent:
    """A single timestamped event in the project history."""

    event_type: EventType
    timestamp: float = field(default_factory=time.time)
    model: str = ""
    runtime: str = ""
    summary: str = ""  # One-line human-readable description
    data: dict[str, Any] = field(default_factory=dict)  # Structured details
    tags: list[str] = field(default_factory=list)

    @property
    def date(self) -> str:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.timestamp))


def _history_file() -> Path:
    """Get the path to the history JSON file."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return HISTORY_DIR / "events.json"


def _load_events() -> list[dict[str, Any]]:
    """Load all history events from disk."""
    path = _history_file()
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Failed to load history: %s", e)
        return []


def _save_events(events: list[dict[str, Any]]) -> None:
    """Save history events to disk."""
    path = _history_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(events, indent=2))


def log_event(event: HistoryEvent) -> None:
    """Append a history event to the log."""
    events = _load_events()
    events.append(asdict(event))
    _save_events(events)
    logger.debug("History event logged: %s — %s", event.event_type, event.summary)


# ── Convenience loggers ───────────────────────────────────────────────


def log_benchmark_complete(
    bench_type: str,
    model: str,
    runtime: str,
    score: float | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Log a successful benchmark completion."""
    summary = f"{bench_type} benchmark: {model} on {runtime}"
    if score is not None:
        summary += f" — score: {score:.1f}"
    log_event(HistoryEvent(
        event_type="benchmark_complete",
        model=model,
        runtime=runtime,
        summary=summary,
        data={"bench_type": bench_type, "score": score, **(details or {})},
        tags=[bench_type, runtime],
    ))


def log_benchmark_failed(
    bench_type: str,
    model: str,
    runtime: str,
    error: str,
) -> None:
    """Log a benchmark failure."""
    log_event(HistoryEvent(
        event_type="benchmark_failed",
        model=model,
        runtime=runtime,
        summary=f"{bench_type} FAILED: {model} — {error}",
        data={"bench_type": bench_type, "error": error},
        tags=[bench_type, runtime, "failure"],
    ))


def log_settings_changed(
    model: str,
    changes: dict[str, Any],
    source: str = "manual",
) -> None:
    """Log a model or global settings change."""
    change_desc = ", ".join(f"{k}: {v}" for k, v in changes.items())
    log_event(HistoryEvent(
        event_type="settings_changed",
        model=model,
        summary=f"Settings changed for {model}: {change_desc}",
        data={"changes": changes, "source": source},
        tags=["settings", source],
    ))


def log_api_failure(
    endpoint: str,
    error: str,
    runtime: str = "omlx",
) -> None:
    """Log an API endpoint failure."""
    log_event(HistoryEvent(
        event_type="api_failure",
        runtime=runtime,
        summary=f"API failure: {endpoint} — {error}",
        data={"endpoint": endpoint, "error": error},
        tags=["api", runtime, "failure"],
    ))


def log_api_change(changes: list[str], version: str = "") -> None:
    """Log detected API schema changes."""
    log_event(HistoryEvent(
        event_type="api_change",
        runtime="omlx",
        summary=f"API changes detected ({len(changes)} changes, version: {version})",
        data={"changes": changes, "version": version},
        tags=["api", "change"],
    ))


def log_crash(
    model: str,
    runtime: str,
    error: str,
    context: str = "",
) -> None:
    """Log a crash or unexpected error."""
    log_event(HistoryEvent(
        event_type="crash",
        model=model,
        runtime=runtime,
        summary=f"CRASH: {model} on {runtime} — {error}",
        data={"error": error, "context": context},
        tags=[runtime, "crash"],
    ))


def log_note(note: str, tags: list[str] | None = None) -> None:
    """Log a free-form note."""
    log_event(HistoryEvent(
        event_type="note",
        summary=note,
        tags=tags or ["note"],
    ))


# ── Query & Export ────────────────────────────────────────────────────


def get_events(
    event_type: str | None = None,
    model: str | None = None,
    runtime: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Query history events with optional filters."""
    events = _load_events()

    if event_type:
        events = [e for e in events if e.get("event_type") == event_type]
    if model:
        events = [e for e in events if model.lower() in e.get("model", "").lower()]
    if runtime:
        events = [e for e in events if e.get("runtime") == runtime]

    # Most recent first
    events.sort(key=lambda e: e.get("timestamp", 0), reverse=True)
    return events[:limit]


def export_markdown(limit: int = 200) -> str:
    """Export history as human-readable markdown for documentation."""
    events = _load_events()
    events.sort(key=lambda e: e.get("timestamp", 0), reverse=True)
    events = events[:limit]

    if not events:
        return "# Benchmark History\n\nNo events recorded yet.\n"

    lines = [
        "# Benchmark History (Auto-Generated)",
        "",
        f"> Generated: {time.strftime('%Y-%m-%d %H:%M')}",
        f"> Total events: {len(events)}",
        "",
        "---",
        "",
    ]

    # Group by date
    current_date = ""
    for e in events:
        ts = e.get("timestamp", 0)
        date = time.strftime("%Y-%m-%d", time.localtime(ts))
        time_str = time.strftime("%H:%M", time.localtime(ts))

        if date != current_date:
            current_date = date
            lines.append(f"## {date}")
            lines.append("")

        etype = e.get("event_type", "?")
        summary = e.get("summary", "")
        icon = {
            "benchmark_complete": "done",
            "benchmark_failed": "FAIL",
            "settings_changed": "settings",
            "omlx_perf_complete": "perf",
            "omlx_eval_complete": "intel",
            "omlx_submission": "upload",
            "api_failure": "API-ERR",
            "api_change": "API-CHG",
            "crash": "CRASH",
            "note": "note",
        }.get(etype, etype)

        lines.append(f"- **{time_str}** [{icon}] {summary}")

    lines.append("")
    return "\n".join(lines)
