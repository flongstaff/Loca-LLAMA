"""Dev/coding tasks for the realworld benchmark suite."""

from __future__ import annotations

import textwrap

from loca_llama.realworld.types import RealworldTask, ScoringTier


def get_tasks() -> list[RealworldTask]:
    """Return all dev/coding benchmark tasks."""
    return [
        # ── 1. finance-debug-filter (snippet-based) ──────────────────────
        RealworldTask(
            name="finance-debug-filter",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/finance_spending.tsx",
            prompt=textwrap.dedent("""\
                Below is a React spending-page component. There is a bug in
                the filter chain: when `filterType` is set to "income", the
                filter returns ALL transactions instead of only income ones.

                ```tsx
                {snippet}
                ```

                Find and fix the bug. Return the corrected `.filter(...)` chain
                with a brief explanation of the root cause.
            """),
            validation={
                "must_contain": ["=== filterType", "filter"],
                "must_not_contain": ["= filterType"],
                "runnable": False,
            },
            max_tokens=512,
            timeout_seconds=30,
        ),
        # ── 2. formula-cache-extend (snippet-based) ──────────────────────
        RealworldTask(
            name="formula-cache-extend",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/formula_cache.js",
            prompt=textwrap.dedent("""\
                ```js
                {snippet}
                ```

                Add a `getOrSet(key, fetchFn, ttlSeconds)` method to the
                CacheManager class. Requirements:

                1. Check cache first; if hit, return cached data.
                2. If miss, call `await fetchFn()` to produce the value.
                3. Store the result with the given TTL, then return it.
                4. **Atomic**: if two callers request the same key concurrently,
                   only one `fetchFn` invocation should happen (deduplicate
                   concurrent calls for the same key).

                Return the complete method implementation.
            """),
            validation={
                "must_contain": ["getOrSet", "fetchFn", "await"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"getFromCache|this\.get",
                        "weight": 0.3,
                        "label": "checks_cache",
                    },
                    {
                        "pattern": r"setCache|this\.set",
                        "weight": 0.3,
                        "label": "stores_result",
                    },
                    {
                        "pattern": r"Promise|pending|lock|Map",
                        "weight": 0.4,
                        "label": "dedup_concurrent",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 3. scanner-regex-fix (snippet-based) ─────────────────────────
        RealworldTask(
            name="scanner-regex-fix",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/scanner_quant.py",
            prompt=textwrap.dedent("""\
                ```python
                {snippet}
                ```

                The `QUANT_PATTERN` regex in the scanner module currently fails
                to match these valid quantization strings:

                  IQ2_XXS, Q6_K_L, Q3_K_XS, IQ1_M, Q4_K_XL

                Fix the regex so it matches ALL of the above while still
                matching the existing formats. Return the corrected
                `QUANT_PATTERN = re.compile(...)` line with an explanation.
            """),
            validation={
                "must_contain": ["IQ", "XS|XL|_M"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"X[SL]",
                        "weight": 0.4,
                        "label": "handles_xs_xl",
                    },
                    {
                        "pattern": r"IQ[12]",
                        "weight": 0.3,
                        "label": "handles_iq_range",
                    },
                    {
                        "pattern": r"re\.compile",
                        "weight": 0.3,
                        "label": "valid_regex",
                    },
                ],
            },
            max_tokens=512,
            timeout_seconds=30,
        ),
        # ── 4. config-utils-refactor (snippet-based) ─────────────────────
        RealworldTask(
            name="config-utils-refactor",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/config_utils.ts",
            prompt=textwrap.dedent("""\
                ```ts
                {snippet}
                ```

                Refactor `buildConfiguredModel` to handle nested config options.
                The `Gpu` type now has sub-options:

                ```ts
                interface GpuSubOptions {
                  vram: number | null;   // index into gpu.vramOptions[]
                  clockSpeed: number | null; // index into gpu.clockSpeedOptions[]
                }
                ```

                Update `ConfigState` to accept `gpu: number | GpuSubOptions | null`
                and update `buildConfiguredModel` so that:
                - If `config.gpu` is a number, it works as before (pick from gpuOptions).
                - If `config.gpu` is a `GpuSubOptions` object, apply each sub-option
                  to the selected GPU.

                Return the full updated code.
            """),
            validation={
                "must_contain": ["buildConfiguredModel", "gpu"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"GpuSubOptions|vramOptions|clockSpeed",
                        "weight": 0.4,
                        "label": "defines_sub_options",
                    },
                    {
                        "pattern": r"typeof.*===.*number|isNumber|number \|",
                        "weight": 0.3,
                        "label": "type_guards",
                    },
                    {
                        "pattern": r"ConfigState",
                        "weight": 0.3,
                        "label": "updates_config_state",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=60,
        ),
        # ── 5. force-context-memory-leak (snippet-based, injected bug) ───
        RealworldTask(
            name="force-context-memory-leak",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            snippet_file="snippets/force_context.tsx",
            prompt=textwrap.dedent("""\
                ```tsx
                {snippet}
                ```

                This React context provider has a memory leak. The component
                above sets a timeout when the user picks a side, but never
                cleans it up properly.

                ```tsx
                const setSide = useCallback((newSide: ForceSide) => {
                    setSideState(newSide);
                    setHasChosen(true);
                    localStorage.setItem(STORAGE_KEY, newSide);

                    // Trigger flash with the new side's primary color
                    setFlashColor(forceThemes[newSide].primary);
                    flashTimerRef.current = setTimeout(() => setFlashColor(null), 350);
                }, []);
                ```

                Find the memory leak and provide the fix. Explain why the
                original code leaks and how your fix prevents it.
            """),
            validation={
                "must_contain": ["clearTimeout", "flashTimer"],
                "runnable": False,
            },
            max_tokens=512,
            timeout_seconds=30,
        ),
        # ── 6. fastapi-endpoint (no snippet) ─────────────────────────────
        RealworldTask(
            name="fastapi-endpoint",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a new FastAPI endpoint following the project's patterns:

                - Route: `/api/compatibility/{model_name}`
                - Method: GET
                - Use `async def`, `APIRouter`, and try/except error handling
                - Define a Pydantic response model `CompatibilityResponse` with:
                    - model_name: str
                    - fits_in_memory: bool
                    - estimated_tps: float
                    - required_ram_gb: float
                - Return a 404 if the model is not found
                - Return a 500 with "Internal server error" on unexpected errors

                Return the complete module (imports, router, model, handler).
            """),
            validation={
                "must_contain": ["async def", "APIRouter", "model_name"],
                "runnable": False,
                "structural_checks": [
                    {
                        "pattern": r"BaseModel|Pydantic",
                        "weight": 0.25,
                        "label": "pydantic_model",
                    },
                    {
                        "pattern": r"HTTPException|status_code",
                        "weight": 0.25,
                        "label": "error_handling",
                    },
                    {
                        "pattern": r"fits_in_memory.*bool|bool.*fits_in_memory",
                        "weight": 0.25,
                        "label": "response_fields",
                    },
                    {
                        "pattern": r"try.*except|except.*Exception",
                        "weight": 0.25,
                        "label": "try_except",
                    },
                ],
            },
            max_tokens=1024,
            timeout_seconds=45,
        ),
        # ── 7. websocket-reconnect (synthetic, runnable) ─────────────────
        RealworldTask(
            name="websocket-reconnect",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a Python class `ResilientSocket` with the following API:

                - `async connect(url: str)` — establish connection
                - `async send(msg: str)` — send a message; queue if disconnected
                - `async close()` — graceful shutdown
                - Auto-reconnect with exponential backoff: 1s, 2s, 4s, ..., max 30s
                - Messages queued during disconnect are flushed on reconnect
                - `.state` property returning "connected", "connecting", or
                  "disconnected"

                Use only the Python standard library (asyncio). Simulate the
                underlying socket with an internal `_raw_send` method that can
                be overridden for testing.

                Return only the class definition, no usage example.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    import asyncio

                    # Paste the model's code above this line at runtime
                    async def test():
                        sock = ResilientSocket()
                        assert sock.state == "disconnected"

                        # Override _raw_send to track messages
                        sent = []
                        fail_count = 0
                        async def mock_send(msg):
                            nonlocal fail_count
                            if fail_count > 0:
                                fail_count -= 1
                                raise ConnectionError("down")
                            sent.append(msg)
                        sock._raw_send = mock_send

                        # Override _raw_connect
                        connected = False
                        connect_fail = 0
                        async def mock_connect(url):
                            nonlocal connected, connect_fail
                            if connect_fail > 0:
                                connect_fail -= 1
                                raise ConnectionError("refused")
                            connected = True
                        sock._raw_connect = mock_connect

                        await sock.connect("ws://test")
                        assert sock.state == "connected"

                        await sock.send("hello")
                        assert sent == ["hello"]

                        await sock.close()
                        assert sock.state == "disconnected"
                        print("PASS")

                    asyncio.run(test())
                """),
            },
            max_tokens=2048,
            timeout_seconds=60,
        ),
        # ── 8. rate-limiter (synthetic, runnable) ────────────────────────
        RealworldTask(
            name="rate-limiter",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write an async sliding-window rate limiter in Python.

                Class: `RateLimiter(max_requests: int, window_seconds: float, burst: int)`
                Method: `async def acquire(key: str) -> bool`

                - Each `key` has its own independent counter.
                - Within any sliding window of `window_seconds`, at most
                  `max_requests + burst` calls return True.
                - After that, return False until old timestamps slide out.
                - Use only the Python standard library (asyncio, time, collections).

                Return only the class definition.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    import asyncio

                    async def test():
                        rl = RateLimiter(max_requests=3, window_seconds=0.5, burst=1)
                        results = [await rl.acquire("k") for _ in range(5)]
                        assert results == [True, True, True, True, False], f"Got {results}"
                        await asyncio.sleep(0.6)
                        assert await rl.acquire("k") == True
                        assert await rl.acquire("other") == True
                        print("PASS")

                    asyncio.run(test())
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
        # ── 9. csv-streaming-parser (synthetic, runnable) ────────────────
        RealworldTask(
            name="csv-streaming-parser",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a generator function:

                ```python
                def parse_csv_stream(chunks: Iterator[str]) -> Iterator[list[str]]:
                ```

                Requirements:
                - Handles quoted fields that may contain commas, newlines, and
                  escaped quotes (`""`)
                - Handles fields that span chunk boundaries (a chunk may end in
                  the middle of a quoted field)
                - Yields one `list[str]` per CSV row
                - No external dependencies

                Return only the function definition.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent('''\
                    def test():
                        # Chunk splits mid-quoted-field
                        chunks = iter([
                            'name,desc\\n',
                            'Alice,"hello ',
                            'world"\\n',
                            'Bob,"has ""quotes""",done\\n',
                        ])
                        rows = list(parse_csv_stream(chunks))
                        assert rows[0] == ["name", "desc"], f"Header: {rows[0]}"
                        assert rows[1] == ["Alice", "hello world"], f"Row1: {rows[1]}"
                        assert rows[2] == ["Bob", 'has "quotes"', "done"], f"Row2: {rows[2]}"

                        # Single chunk, no trailing newline
                        rows2 = list(parse_csv_stream(iter(["a,b\\n1,2"])))
                        assert rows2 == [["a", "b"], ["1", "2"]], f"Simple: {rows2}"
                        print("PASS")

                    test()
                '''),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
        # ── 10. tree-diff (synthetic, runnable) ──────────────────────────
        RealworldTask(
            name="tree-diff",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a function:

                ```python
                def tree_diff(old: dict, new: dict) -> dict:
                ```

                Returns `{"added": [...], "removed": [...], "changed": [...]}`
                where each entry is a dot-notation path string (e.g. "a.b.c").

                Rules:
                - Recurse into nested dicts.
                - Lists are compared by value, not recursed into.
                - "changed" means the key exists in both but with different values.
                - Paths are sorted alphabetically in each list.

                Return only the function definition.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    def test():
                        old = {"a": 1, "b": {"c": 2, "d": 3}, "e": [1, 2]}
                        new = {"a": 1, "b": {"c": 9, "f": 4}, "e": [1, 3], "g": 5}
                        result = tree_diff(old, new)
                        assert sorted(result["added"]) == ["b.f", "g"], f"added: {result['added']}"
                        assert sorted(result["removed"]) == ["b.d"], f"removed: {result['removed']}"
                        assert sorted(result["changed"]) == ["b.c", "e"], f"changed: {result['changed']}"

                        # Empty dicts
                        assert tree_diff({}, {}) == {"added": [], "removed": [], "changed": []}
                        assert tree_diff({}, {"x": 1}) == {"added": ["x"], "removed": [], "changed": []}
                        print("PASS")

                    test()
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
        # ── 11. migration-generator (synthetic, runnable) ────────────────
        RealworldTask(
            name="migration-generator",
            category="dev_coding",
            difficulty="hard",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a function:

                ```python
                def generate_migration(before: str, after: str) -> list[str]:
                ```

                It takes two Python class definition strings (simulated
                SQLAlchemy-style models) and returns migration operations.

                Example input `before`:
                ```
                class User:
                    id = Column(Integer, primary_key=True)
                    name = Column(String(100))
                    email = Column(String(200))
                ```

                Example input `after`:
                ```
                class User:
                    id = Column(Integer, primary_key=True)
                    name = Column(String(255))
                    avatar_url = Column(String(500))
                ```

                Expected output:
                ```python
                [
                    "ALTER TABLE User DROP COLUMN email",
                    "ALTER TABLE User ADD COLUMN avatar_url String(500)",
                    "ALTER TABLE User ALTER COLUMN name String(100) -> String(255)",
                ]
                ```

                Rules:
                - Parse `Column(Type, ...)` definitions using string matching
                - Operations: ADD COLUMN, DROP COLUMN, ALTER COLUMN (type changed)
                - Sort operations: DROP, ADD, ALTER
                - Use the class name as the table name

                Return only the function definition.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    def test():
                        before = '''class User:
                        id = Column(Integer, primary_key=True)
                        name = Column(String(100))
                        email = Column(String(200))'''

                        after = '''class User:
                        id = Column(Integer, primary_key=True)
                        name = Column(String(255))
                        avatar_url = Column(String(500))'''

                        ops = generate_migration(before, after)
                        assert any("DROP COLUMN email" in op for op in ops), f"Missing drop: {ops}"
                        assert any("ADD COLUMN avatar_url" in op for op in ops), f"Missing add: {ops}"
                        assert any("ALTER COLUMN name" in op for op in ops), f"Missing alter: {ops}"
                        assert len(ops) == 3, f"Expected 3 ops, got {len(ops)}"

                        # No changes
                        assert generate_migration(before, before) == []
                        print("PASS")

                    test()
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
        # ── 12. retry-decorator (synthetic, runnable) ────────────────────
        RealworldTask(
            name="retry-decorator",
            category="dev_coding",
            difficulty="medium",
            scoring_tier=ScoringTier.DETERMINISTIC,
            prompt=textwrap.dedent("""\
                Write a `retry` decorator that works with BOTH sync and async
                functions:

                ```python
                @retry(max_attempts=3, backoff=True, on=(Exception,))
                def flaky_sync():
                    ...

                @retry(max_attempts=3, backoff=True, on=(ValueError,))
                async def flaky_async():
                    ...
                ```

                - `max_attempts`: total tries (not retries)
                - `backoff=True`: sleep 0.1 * 2^attempt between retries
                - `backoff=False`: no delay
                - `on`: tuple of exception types to catch; re-raise others
                - For async functions, use `asyncio.sleep`; for sync, `time.sleep`
                - Re-raise the last exception if all attempts fail

                Return only the decorator factory.
            """),
            validation={
                "runnable": True,
                "test_code": textwrap.dedent("""\
                    import asyncio

                    def test_sync():
                        calls = []

                        @retry(max_attempts=3, backoff=False, on=(ValueError,))
                        def fail_twice():
                            calls.append(1)
                            if len(calls) < 3:
                                raise ValueError("not yet")
                            return "ok"

                        assert fail_twice() == "ok"
                        assert len(calls) == 3

                        # Wrong exception type is not caught
                        @retry(max_attempts=3, backoff=False, on=(TypeError,))
                        def wrong_exc():
                            raise ValueError("nope")

                        try:
                            wrong_exc()
                            assert False, "Should have raised"
                        except ValueError:
                            pass

                    async def test_async():
                        calls = []

                        @retry(max_attempts=2, backoff=False, on=(RuntimeError,))
                        async def async_fail():
                            calls.append(1)
                            if len(calls) < 2:
                                raise RuntimeError("retry me")
                            return "done"

                        assert await async_fail() == "done"
                        assert len(calls) == 2

                    test_sync()
                    asyncio.run(test_async())
                    print("PASS")
                """),
            },
            max_tokens=1024,
            timeout_seconds=30,
        ),
    ]
