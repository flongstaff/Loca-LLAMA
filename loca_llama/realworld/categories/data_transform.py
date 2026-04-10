"""Data transformation tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all data transformation benchmark tasks."""
    return [
        # ── 1. model-name-parser ───────────────────────────────────────────
        RealworldTask(
            name="model-name-parser",
            category="data_transform",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a Python function `parse_model_name(name: str) -> dict`
                that extracts structured metadata from HuggingFace model names.

                The returned dict must have these keys (use None for missing):
                - "org": the organization/user (before the /)
                - "model": the base model name (e.g. "Qwen2.5", "Llama-2")
                - "size": parameter size string (e.g. "7B", "13B", "0.5B")
                - "quant": quantization info (e.g. "4bit", "Q4_K_M", "GPTQ")
                - "format": format/variant (e.g. "GGUF", "Instruct", "Chat")

                Handle these patterns:
                - mlx-community/Qwen2.5-7B-Instruct-4bit
                - TheBloke/Llama-2-13B-GGUF
                - microsoft/Phi-3-mini-4k-instruct
                - bartowski/gemma-2-9b-it-GGUF
                - unsloth/Mistral-7B-Instruct-v0.3
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    tests = [
                        ("mlx-community/Qwen2.5-7B-Instruct-4bit",
                         {"org": "mlx-community", "model": "Qwen2.5", "size": "7B"}),
                        ("TheBloke/Llama-2-13B-GGUF",
                         {"org": "TheBloke", "model": "Llama-2", "size": "13B"}),
                        ("microsoft/Phi-3-mini-4k-instruct",
                         {"org": "microsoft", "model": "Phi-3"}),
                        ("bartowski/gemma-2-9b-it-GGUF",
                         {"org": "bartowski", "size": "9b"}),
                        ("unsloth/Mistral-7B-Instruct-v0.3",
                         {"org": "unsloth", "model": "Mistral", "size": "7B"}),
                        ("Qwen/Qwen2.5-0.5B",
                         {"org": "Qwen", "size": "0.5B"}),
                        ("NousResearch/Meta-Llama-3-8B",
                         {"org": "NousResearch", "size": "8B"}),
                        ("mlx-community/Mistral-7B-Instruct-v0.3-4bit",
                         {"org": "mlx-community", "size": "7B"}),
                        ("TheBloke/CodeLlama-34B-GPTQ",
                         {"org": "TheBloke", "size": "34B"}),
                        ("meta-llama/Llama-2-70b-chat-hf",
                         {"org": "meta-llama", "size": "70b"}),
                    ]
                    passed = 0
                    for name, expected in tests:
                        result = parse_model_name(name)
                        ok = True
                        for key, val in expected.items():
                            got = result.get(key)
                            if got is None or val.lower() not in str(got).lower():
                                ok = False
                                break
                        if ok:
                            passed += 1
                    if passed >= 7:
                        print("PASS")
                    else:
                        print(f"FAIL: {passed}/10 cases passed")
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
        # ── 2. csv-to-schema ──────────────────────────────────────────────
        RealworldTask(
            name="csv-to-schema",
            category="data_transform",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a Python function `infer_schema(csv_text: str) -> str`
                that takes raw CSV text and returns a SQL CREATE TABLE
                statement with appropriate column types.

                Rules:
                - First row is headers (use as column names, lowercase,
                  spaces replaced with underscores)
                - Infer types: INTEGER, REAL, TEXT, DATE
                - A column is INTEGER if all non-empty values are whole numbers
                - A column is REAL if all non-empty values are numeric
                - A column is DATE if values match common date patterns
                - Otherwise TEXT
                - Columns with any empty values should be nullable
                - Table name should be "imported_data"

                Use only the Python standard library.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    csv_input = \"\"\"name,age,salary,hired_date,active
                    Alice,30,75000.50,2023-01-15,true
                    Bob,25,,2022-06-01,false
                    Charlie,35,92000.00,2021/03/20,true
                    Diana,,88000.75,,true
                    Eve,28,65000.00,2024-01-01,false\"\"\"

                    result = infer_schema(csv_input).upper()
                    checks = [
                        "CREATE TABLE" in result,
                        "IMPORTED_DATA" in result,
                        "AGE" in result,
                        "INTEGER" in result or "INT" in result,
                        "REAL" in result or "FLOAT" in result or "NUMERIC" in result,
                        "TEXT" in result or "VARCHAR" in result,
                    ]
                    if all(checks):
                        print("PASS")
                    else:
                        print(f"FAIL: {sum(checks)}/6 checks passed")
                """),
            },
            max_tokens=1536,
            timeout_seconds=60,
        ),
        # ── 3. json-flatten ────────────────────────────────────────────────
        RealworldTask(
            name="json-flatten",
            category="data_transform",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write two Python functions:

                1. `flatten(obj: dict) -> dict` — flatten a nested dict/list
                   structure into a single-level dict with dot-separated keys.
                   Use `[n]` for list indices (e.g. `items[0].name`).

                2. `unflatten(flat: dict) -> dict` — reverse the operation,
                   reconstructing the original nested structure.

                Must roundtrip: `unflatten(flatten(obj)) == obj` for any input.

                Use only the Python standard library.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    import json

                    original = {
                        "user": {
                            "name": "Alice",
                            "age": 30,
                            "tags": ["admin", "dev"],
                            "address": {
                                "city": "Portland",
                                "zip": "97201",
                            },
                        },
                        "items": [
                            {"id": 1, "name": "Widget"},
                            {"id": 2, "name": "Gadget"},
                        ],
                        "active": True,
                    }

                    flat = flatten(original)
                    checks = [
                        flat.get("user.name") == "Alice",
                        flat.get("user.tags[0]") == "admin",
                        flat.get("user.tags[1]") == "dev",
                        flat.get("items[0].name") == "Widget",
                        flat.get("items[1].id") == 2,
                        flat.get("user.address.city") == "Portland",
                        flat.get("active") is True,
                    ]
                    roundtripped = unflatten(flat)
                    checks.append(json.dumps(roundtripped, sort_keys=True)
                                  == json.dumps(original, sort_keys=True))

                    if all(checks):
                        print("PASS")
                    else:
                        print(f"FAIL: {sum(checks)}/8 checks passed")
                """),
            },
            max_tokens=1536,
            timeout_seconds=30,
        ),
        # ── 4. log-parser ──────────────────────────────────────────────────
        RealworldTask(
            name="log-parser",
            category="data_transform",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a Python function `parse_logs(lines: list[str]) ->
                list[dict]` that parses mixed-format log lines into uniform
                records.

                Each output dict must have:
                - "timestamp": ISO 8601 string (YYYY-MM-DDTHH:MM:SS)
                - "level": one of "INFO", "WARN", "ERROR", "DEBUG"
                - "message": the log message text
                - "source": "json", "syslog", or "apache"

                Handle these formats:
                1. JSON: `{"timestamp": "...", "level": "...", "msg": "..."}`
                2. Syslog: `Mar 15 14:30:00 hostname app[1234]: message`
                3. Apache: `192.168.1.1 - - [15/Mar/2024:14:30:00 +0000] "GET /api" 200`

                For Apache logs, level should be "INFO" for 2xx/3xx, "WARN"
                for 4xx, "ERROR" for 5xx. Use only the standard library.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    lines = [
                        '{"timestamp": "2024-03-15T14:30:00", "level": "ERROR", "msg": "Connection refused"}',
                        'Mar 15 14:31:00 web01 nginx[5678]: upstream timeout',
                        '10.0.0.1 - - [15/Mar/2024:14:32:00 +0000] "GET /health" 200',
                        '{"timestamp": "2024-03-15T14:33:00", "level": "INFO", "msg": "Request handled"}',
                        '10.0.0.2 - - [15/Mar/2024:14:34:00 +0000] "POST /api/data" 500',
                    ]

                    results = parse_logs(lines)
                    checks = [
                        len(results) == 5,
                        results[0]["level"] == "ERROR",
                        results[0]["source"] == "json",
                        "Connection refused" in results[0]["message"],
                        results[1]["source"] == "syslog",
                        results[2]["source"] == "apache",
                        results[2]["level"] == "INFO",
                        results[4]["level"] == "ERROR",
                        all("timestamp" in r for r in results),
                    ]

                    if all(checks):
                        print("PASS")
                    else:
                        print(f"FAIL: {sum(checks)}/9 checks passed")
                """),
            },
            max_tokens=1536,
            timeout_seconds=30,
        ),
        # ── 5. api-response-mapper ─────────────────────────────────────────
        RealworldTask(
            name="api-response-mapper",
            category="data_transform",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write two Python functions to convert between API v1 and v2
                response formats:

                1. `map_v1_to_v2(data: dict) -> dict`
                2. `map_v2_to_v1(data: dict) -> dict`

                V1 format:
                ```json
                {
                  "user_name": "alice",
                  "user_email": "alice@example.com",
                  "created_at": "2024-01-15",
                  "is_active": true,
                  "role": "admin",
                  "permissions": ["read", "write", "delete"],
                  "address_line1": "123 Main St",
                  "address_city": "Portland",
                  "address_zip": "97201"
                }
                ```

                V2 format:
                ```json
                {
                  "user": {
                    "username": "alice",
                    "email": "alice@example.com",
                    "active": true
                  },
                  "metadata": {
                    "createdAt": "2024-01-15T00:00:00Z",
                    "role": "ADMIN",
                    "permissions": ["read", "write", "delete"]
                  },
                  "address": {
                    "street": "123 Main St",
                    "city": "Portland",
                    "zipCode": "97201"
                  }
                }
                ```

                Key changes: nested grouping, camelCase dates with timezone,
                role uppercase, is_active -> active. Use only stdlib.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    v1 = {
                        "user_name": "alice",
                        "user_email": "alice@example.com",
                        "created_at": "2024-01-15",
                        "is_active": True,
                        "role": "admin",
                        "permissions": ["read", "write", "delete"],
                        "address_line1": "123 Main St",
                        "address_city": "Portland",
                        "address_zip": "97201",
                    }

                    v2 = map_v1_to_v2(v1)
                    checks_v2 = [
                        v2.get("user", {}).get("username") == "alice",
                        v2.get("user", {}).get("email") == "alice@example.com",
                        v2.get("user", {}).get("active") is True,
                        v2.get("metadata", {}).get("role") == "ADMIN",
                        "2024-01-15" in v2.get("metadata", {}).get("createdAt", ""),
                        v2.get("address", {}).get("street") == "123 Main St",
                        v2.get("address", {}).get("zipCode") == "97201",
                    ]

                    v1_back = map_v2_to_v1(v2)
                    checks_v1 = [
                        v1_back.get("user_name") == "alice",
                        v1_back.get("is_active") is True,
                        v1_back.get("role") == "admin",
                        v1_back.get("address_city") == "Portland",
                    ]

                    all_checks = checks_v2 + checks_v1
                    if all(all_checks):
                        print("PASS")
                    else:
                        print(f"FAIL: {sum(all_checks)}/{len(all_checks)} passed")
                """),
            },
            max_tokens=1536,
            timeout_seconds=30,
        ),
        # ── 6. regex-extraction ────────────────────────────────────────────
        RealworldTask(
            name="regex-extraction",
            category="data_transform",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a Python function `extract_all(text: str) -> dict` that
                extracts structured data from arbitrary text and returns:

                ```python
                {
                    "emails": [...],   # valid email addresses
                    "phones": [...],   # phone numbers (any common format)
                    "dates": [...],    # dates (YYYY-MM-DD, MM/DD/YYYY, etc.)
                    "urls": [...],     # http/https URLs
                }
                ```

                Each list should contain unique values in order of appearance.
                Use only the standard library (re module).
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    {submitted_code}

                    text = \"\"\"
                    Contact us at support@example.com or sales@company.io.
                    Call 555-123-4567 or (800) 555-0199 for help.
                    Meeting on 2024-03-15 or 01/20/2024.
                    Visit https://example.com/page or http://docs.api.io/v2.
                    Also reach out to admin@test.org. Updated 12/31/2023.
                    Website: https://shop.example.com/items?id=42&ref=home
                    Phone: +1-555-867-5309
                    \"\"\"

                    result = extract_all(text)
                    checks = [
                        "support@example.com" in result.get("emails", []),
                        "sales@company.io" in result.get("emails", []),
                        "admin@test.org" in result.get("emails", []),
                        len(result.get("emails", [])) >= 3,
                        len(result.get("phones", [])) >= 2,
                        any("2024-03-15" in d or "2024/03/15" in d
                            for d in result.get("dates", [])),
                        len(result.get("dates", [])) >= 2,
                        any("example.com" in u for u in result.get("urls", [])),
                        len(result.get("urls", [])) >= 2,
                        all(isinstance(v, list) for v in result.values()),
                    ]

                    if all(checks):
                        print("PASS")
                    else:
                        print(f"FAIL: {sum(checks)}/10 checks passed")
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
    ]
