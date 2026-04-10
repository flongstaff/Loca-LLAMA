"""Unit tests for loca_llama/history.py — event logging, querying, and export."""

from __future__ import annotations

import json
import time

import pytest

from loca_llama.history import (
    HistoryEvent,
    get_events,
    export_markdown,
    log_api_failure,
    log_benchmark_complete,
    log_benchmark_failed,
    log_crash,
    log_event,
    log_note,
    log_settings_changed,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _events_file(tmp_path):
    """Return the path where history.py will write events under tmp_path."""
    return tmp_path / "events.json"


# ── log_event ────────────────────────────────────────────────────────────────


class TestLogEvent:
    def test_should_create_events_file_when_none_exists(self, tmp_path, monkeypatch):
        """log_event creates events.json in HISTORY_DIR when it does not exist."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="hello"))
        assert _events_file(tmp_path).exists()

    def test_should_write_valid_json(self, tmp_path, monkeypatch):
        """log_event writes a valid JSON array to disk."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="test"))
        data = json.loads(_events_file(tmp_path).read_text())
        assert isinstance(data, list)
        assert len(data) == 1

    def test_should_persist_event_type(self, tmp_path, monkeypatch):
        """log_event stores the correct event_type field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="crash", summary="boom"))
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "crash"

    def test_should_persist_model_and_runtime(self, tmp_path, monkeypatch):
        """log_event stores model and runtime fields accurately."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", model="qwen-32b", runtime="omlx", summary="x"))
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["model"] == "qwen-32b"
        assert data[0]["runtime"] == "omlx"

    def test_should_accumulate_multiple_events(self, tmp_path, monkeypatch):
        """log_event appends each new event rather than overwriting."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="first"))
        log_event(HistoryEvent(event_type="note", summary="second"))
        log_event(HistoryEvent(event_type="note", summary="third"))
        data = json.loads(_events_file(tmp_path).read_text())
        assert len(data) == 3

    def test_should_store_timestamp(self, tmp_path, monkeypatch):
        """log_event stores a numeric timestamp close to now."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        before = time.time()
        log_event(HistoryEvent(event_type="note", summary="ts-test"))
        after = time.time()
        data = json.loads(_events_file(tmp_path).read_text())
        assert before <= data[0]["timestamp"] <= after

    def test_should_store_tags(self, tmp_path, monkeypatch):
        """log_event stores the tags list on the event dict."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="tagged", tags=["foo", "bar"]))
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["tags"] == ["foo", "bar"]

    def test_should_store_data_dict(self, tmp_path, monkeypatch):
        """log_event stores arbitrary structured data on the event."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        payload = {"score": 99.5, "runs": 3}
        log_event(HistoryEvent(event_type="note", summary="data-test", data=payload))
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["score"] == 99.5
        assert data[0]["data"]["runs"] == 3


# ── HistoryEvent.date property ────────────────────────────────────────────────


class TestHistoryEventDate:
    def test_should_return_formatted_date_string(self):
        """HistoryEvent.date returns a human-readable datetime string."""
        event = HistoryEvent(event_type="note", timestamp=1700000000.0, summary="x")
        date_str = event.date
        assert len(date_str) == len("2023-11-14 22:13:20")
        assert "-" in date_str
        assert ":" in date_str


# ── Convenience loggers ───────────────────────────────────────────────────────


class TestLogBenchmarkComplete:
    def test_should_log_benchmark_complete_event_type(self, tmp_path, monkeypatch):
        """log_benchmark_complete writes an event with type benchmark_complete."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "qwen-32b", "omlx", score=42.5)
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "benchmark_complete"

    def test_should_include_score_in_summary_when_provided(self, tmp_path, monkeypatch):
        """log_benchmark_complete includes the score in the summary string."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "qwen-32b", "omlx", score=42.5)
        data = json.loads(_events_file(tmp_path).read_text())
        assert "42.5" in data[0]["summary"]

    def test_should_omit_score_from_summary_when_none(self, tmp_path, monkeypatch):
        """log_benchmark_complete skips score in summary when score is None."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "qwen-32b", "omlx", score=None)
        data = json.loads(_events_file(tmp_path).read_text())
        assert "score" not in data[0]["summary"]

    def test_should_store_bench_type_in_data(self, tmp_path, monkeypatch):
        """log_benchmark_complete stores bench_type in the data field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("sql", "model-a", "lm-studio")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["bench_type"] == "sql"

    def test_should_merge_extra_details_into_data(self, tmp_path, monkeypatch):
        """log_benchmark_complete merges the details dict into data."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "m", "r", details={"tps": 100, "runs": 3})
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["tps"] == 100
        assert data[0]["data"]["runs"] == 3

    def test_should_tag_with_bench_type_and_runtime(self, tmp_path, monkeypatch):
        """log_benchmark_complete tags the event with bench_type and runtime."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("quality", "model-a", "lm-studio")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "quality" in data[0]["tags"]
        assert "lm-studio" in data[0]["tags"]


class TestLogBenchmarkFailed:
    def test_should_log_benchmark_failed_event_type(self, tmp_path, monkeypatch):
        """log_benchmark_failed writes an event with type benchmark_failed."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_failed("speed", "qwen-32b", "omlx", "timeout")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "benchmark_failed"

    def test_should_include_error_in_summary(self, tmp_path, monkeypatch):
        """log_benchmark_failed includes the error message in the summary."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_failed("speed", "qwen-32b", "omlx", "connection refused")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "connection refused" in data[0]["summary"]

    def test_should_tag_with_failure(self, tmp_path, monkeypatch):
        """log_benchmark_failed tags the event with 'failure'."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_failed("speed", "m", "r", "err")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "failure" in data[0]["tags"]

    def test_should_store_error_in_data(self, tmp_path, monkeypatch):
        """log_benchmark_failed stores the error string in the data field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_failed("speed", "m", "r", "disk full")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["error"] == "disk full"


class TestLogSettingsChanged:
    def test_should_log_settings_changed_event_type(self, tmp_path, monkeypatch):
        """log_settings_changed writes an event with type settings_changed."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_settings_changed("qwen-32b", {"temp": 0.7})
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "settings_changed"

    def test_should_include_change_keys_in_summary(self, tmp_path, monkeypatch):
        """log_settings_changed includes changed key names in the summary."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_settings_changed("qwen-32b", {"temperature": 0.9, "top_p": 0.95})
        data = json.loads(_events_file(tmp_path).read_text())
        assert "temperature" in data[0]["summary"]

    def test_should_store_changes_dict_in_data(self, tmp_path, monkeypatch):
        """log_settings_changed stores the full changes dict in data."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_settings_changed("m", {"ctx": 8192})
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["changes"] == {"ctx": 8192}

    def test_should_store_source_in_data(self, tmp_path, monkeypatch):
        """log_settings_changed stores the source field in data."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_settings_changed("m", {"x": 1}, source="benchmark")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["source"] == "benchmark"

    def test_should_default_source_to_manual(self, tmp_path, monkeypatch):
        """log_settings_changed defaults source to 'manual' when not provided."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_settings_changed("m", {"x": 1})
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["source"] == "manual"


class TestLogApiFailure:
    def test_should_log_api_failure_event_type(self, tmp_path, monkeypatch):
        """log_api_failure writes an event with type api_failure."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_api_failure("/admin/api/status", "500 internal server error")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "api_failure"

    def test_should_include_endpoint_in_summary(self, tmp_path, monkeypatch):
        """log_api_failure includes the endpoint path in the summary."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_api_failure("/admin/api/models", "timeout")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "/admin/api/models" in data[0]["summary"]

    def test_should_default_runtime_to_omlx(self, tmp_path, monkeypatch):
        """log_api_failure defaults runtime to 'omlx' when not specified."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_api_failure("/endpoint", "error")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["runtime"] == "omlx"

    def test_should_store_endpoint_and_error_in_data(self, tmp_path, monkeypatch):
        """log_api_failure stores endpoint and error in the data field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_api_failure("/test", "404 not found", runtime="lm-studio")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["endpoint"] == "/test"
        assert data[0]["data"]["error"] == "404 not found"


class TestLogCrash:
    def test_should_log_crash_event_type(self, tmp_path, monkeypatch):
        """log_crash writes an event with type crash."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("qwen-32b", "omlx", "segfault")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "crash"

    def test_should_include_crash_in_summary(self, tmp_path, monkeypatch):
        """log_crash prefixes the summary with CRASH."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("qwen-32b", "omlx", "OOM")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "CRASH" in data[0]["summary"]

    def test_should_tag_with_crash(self, tmp_path, monkeypatch):
        """log_crash tags the event with 'crash'."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("m", "r", "e")
        data = json.loads(_events_file(tmp_path).read_text())
        assert "crash" in data[0]["tags"]

    def test_should_store_context_in_data(self, tmp_path, monkeypatch):
        """log_crash stores the context string in the data field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("m", "r", "err", context="during prefill")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["context"] == "during prefill"

    def test_should_default_context_to_empty_string(self, tmp_path, monkeypatch):
        """log_crash defaults context to empty string when not provided."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("m", "r", "err")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["data"]["context"] == ""


class TestLogNote:
    def test_should_log_note_event_type(self, tmp_path, monkeypatch):
        """log_note writes an event with type note."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("a free-form note")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["event_type"] == "note"

    def test_should_store_note_as_summary(self, tmp_path, monkeypatch):
        """log_note stores the note text as the summary field."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("important observation")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["summary"] == "important observation"

    def test_should_use_provided_tags(self, tmp_path, monkeypatch):
        """log_note stores custom tags when provided."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("tagged note", tags=["alpha", "beta"])
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["tags"] == ["alpha", "beta"]

    def test_should_default_tags_to_note_when_none(self, tmp_path, monkeypatch):
        """log_note defaults tags to ['note'] when tags is None."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("untagged")
        data = json.loads(_events_file(tmp_path).read_text())
        assert data[0]["tags"] == ["note"]


# ── get_events ────────────────────────────────────────────────────────────────


class TestGetEvents:
    def test_should_return_empty_list_when_no_history_file(self, tmp_path, monkeypatch):
        """get_events returns [] when no events.json file exists."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        result = get_events()
        assert result == []

    def test_should_return_all_events_without_filters(self, tmp_path, monkeypatch):
        """get_events returns all logged events when no filters are applied."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("one")
        log_note("two")
        log_note("three")
        result = get_events()
        assert len(result) == 3

    def test_should_filter_by_event_type(self, tmp_path, monkeypatch):
        """get_events returns only events matching the given event_type."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("note event")
        log_benchmark_complete("speed", "m", "r")
        log_benchmark_failed("speed", "m", "r", "err")
        result = get_events(event_type="benchmark_complete")
        assert len(result) == 1
        assert result[0]["event_type"] == "benchmark_complete"

    def test_should_filter_by_model_case_insensitive(self, tmp_path, monkeypatch):
        """get_events filters by model using case-insensitive substring match."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "Qwen-32B", "omlx")
        log_benchmark_complete("speed", "llama-3-8b", "omlx")
        result = get_events(model="qwen")
        assert len(result) == 1
        assert "Qwen" in result[0]["model"]

    def test_should_filter_by_runtime(self, tmp_path, monkeypatch):
        """get_events returns only events with the matching runtime."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "m", "omlx")
        log_benchmark_complete("speed", "m", "lm-studio")
        result = get_events(runtime="omlx")
        assert len(result) == 1
        assert result[0]["runtime"] == "omlx"

    def test_should_respect_limit_parameter(self, tmp_path, monkeypatch):
        """get_events returns at most `limit` events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        for i in range(10):
            log_note(f"note {i}")
        result = get_events(limit=3)
        assert len(result) == 3

    def test_should_return_most_recent_first(self, tmp_path, monkeypatch):
        """get_events returns events sorted newest-first by timestamp."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="older", timestamp=1000.0))
        log_event(HistoryEvent(event_type="note", summary="newer", timestamp=9000.0))
        result = get_events()
        assert result[0]["summary"] == "newer"
        assert result[1]["summary"] == "older"

    def test_should_combine_multiple_filters(self, tmp_path, monkeypatch):
        """get_events applies all filters simultaneously (AND semantics)."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "qwen-32b", "omlx")
        log_benchmark_complete("speed", "qwen-32b", "lm-studio")
        log_benchmark_failed("speed", "qwen-32b", "omlx", "err")
        result = get_events(event_type="benchmark_complete", runtime="omlx")
        assert len(result) == 1
        assert result[0]["runtime"] == "omlx"
        assert result[0]["event_type"] == "benchmark_complete"

    def test_should_return_empty_list_on_corrupt_json(self, tmp_path, monkeypatch):
        """get_events returns [] and does not raise when events.json is corrupt."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "events.json").write_text("{ this is not valid json }")
        result = get_events()
        assert result == []

    def test_should_not_raise_when_events_file_is_empty(self, tmp_path, monkeypatch):
        """get_events returns [] when events.json is empty (empty string)."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        tmp_path.mkdir(parents=True, exist_ok=True)
        (tmp_path / "events.json").write_text("")
        result = get_events()
        assert result == []

    def test_should_apply_limit_after_filters(self, tmp_path, monkeypatch):
        """get_events applies limit after filtering, not before."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        for i in range(5):
            log_benchmark_complete("speed", "qwen-32b", "omlx")
        for i in range(5):
            log_benchmark_failed("speed", "qwen-32b", "omlx", "err")
        result = get_events(event_type="benchmark_complete", limit=2)
        assert len(result) == 2
        assert all(e["event_type"] == "benchmark_complete" for e in result)


# ── export_markdown ───────────────────────────────────────────────────────────


class TestExportMarkdown:
    def test_should_return_no_events_message_when_history_is_empty(self, tmp_path, monkeypatch):
        """export_markdown returns a placeholder when no events exist."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        md = export_markdown()
        assert "No events recorded yet" in md

    def test_should_return_markdown_string_starting_with_heading(self, tmp_path, monkeypatch):
        """export_markdown returns a string beginning with '# Benchmark History'."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("first note")
        md = export_markdown()
        assert md.startswith("# Benchmark History")

    def test_should_include_generated_date_in_header(self, tmp_path, monkeypatch):
        """export_markdown includes a 'Generated:' line in the output."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("event")
        md = export_markdown()
        assert "Generated:" in md

    def test_should_include_event_summary_in_output(self, tmp_path, monkeypatch):
        """export_markdown includes the summary text of logged events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("my unique note summary")
        md = export_markdown()
        assert "my unique note summary" in md

    def test_should_group_events_under_date_headings(self, tmp_path, monkeypatch):
        """export_markdown groups events under ## YYYY-MM-DD headings."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("an event")
        md = export_markdown()
        # Heading format: ## YYYY-MM-DD
        lines = md.splitlines()
        date_headings = [l for l in lines if l.startswith("## 20")]
        assert len(date_headings) >= 1

    def test_should_include_total_event_count(self, tmp_path, monkeypatch):
        """export_markdown includes 'Total events:' with the correct count."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_note("one")
        log_note("two")
        md = export_markdown()
        assert "Total events: 2" in md

    def test_should_respect_limit_parameter(self, tmp_path, monkeypatch):
        """export_markdown includes at most `limit` events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        for i in range(10):
            log_note(f"note {i}")
        md = export_markdown(limit=3)
        # Three events → Total events: 3 in header
        assert "Total events: 3" in md

    def test_should_use_done_icon_for_benchmark_complete(self, tmp_path, monkeypatch):
        """export_markdown uses 'done' icon for benchmark_complete events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_complete("speed", "model-a", "omlx")
        md = export_markdown()
        assert "[done]" in md

    def test_should_use_fail_icon_for_benchmark_failed(self, tmp_path, monkeypatch):
        """export_markdown uses 'FAIL' icon for benchmark_failed events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_benchmark_failed("speed", "model-a", "omlx", "timeout")
        md = export_markdown()
        assert "[FAIL]" in md

    def test_should_use_crash_icon_for_crash_events(self, tmp_path, monkeypatch):
        """export_markdown uses 'CRASH' icon for crash events."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_crash("model-a", "omlx", "segfault")
        md = export_markdown()
        assert "[CRASH]" in md

    def test_should_handle_empty_history_gracefully(self, tmp_path, monkeypatch):
        """export_markdown does not raise when events.json does not exist."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        md = export_markdown()
        assert isinstance(md, str)
        assert len(md) > 0

    def test_should_place_newest_events_first(self, tmp_path, monkeypatch):
        """export_markdown places most-recent events before older ones."""
        monkeypatch.setattr("loca_llama.history.HISTORY_DIR", tmp_path)
        log_event(HistoryEvent(event_type="note", summary="older-summary", timestamp=1000.0))
        log_event(HistoryEvent(event_type="note", summary="newer-summary", timestamp=9000.0))
        md = export_markdown()
        older_pos = md.index("older-summary")
        newer_pos = md.index("newer-summary")
        assert newer_pos < older_pos
