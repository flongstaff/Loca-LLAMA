# Realworld Benchmark Suite — Design Spec

**Date:** 2026-04-04
**Status:** Approved
**Goal:** Test local LLMs on real-world usage scenarios that standard benchmarks cannot measure, detect benchmark contamination, and guide production model selection.

---

## Problem

Standard benchmarks (GSM8K, HumanEval, ARC, MMLU, HellaSwag) are widely used as training data. Models that score well on these may have memorized answers rather than developed genuine capability. Real-world tasks — debugging React components, writing Ansible playbooks, multi-turn conversations, sysadmin troubleshooting — require generalization that memorization cannot provide.

## Approach

**Category-based architecture** with 8 task categories, 60 total scenarios, hybrid scoring (deterministic + heuristic + optional LLM-judge), YAML-driven task definitions, and real code snippets extracted from the user's projects in `~/Developer`.

Integrates with existing loca-llama benchmark infrastructure: `BenchmarkRecord`, `save_result()`, `unified_report.py`.

---

## Categories & Scenarios (60 total)

### 1. dev_coding (12 tasks, weight: 25%)

Tests full-stack development: debug, extend, refactor across Python, TypeScript, React, FastAPI.

**Real code tasks (from ~/Developer projects):**

| # | Name | Source Project | Task |
|---|------|---------------|------|
| 1 | finance-debug-filter | finance-budget | Fix subtle bug in SpendingPage filter chain (`.filter()` returning wrong type) |
| 2 | formula-cache-extend | Formula-Watch | Add `getOrSet(key, fetchFn, ttl)` method to CacheManager that returns cached or fetches+caches atomically |
| 3 | scanner-regex-fix | loca-llama | Fix QUANT_PATTERN regex to match 5 new edge-case quantization names (IQ2_XXS, Q6_K_L, etc.) |
| 4 | config-utils-refactor | lenovocompare-ch | Refactor `buildConfiguredModel` to handle nested config options (GPU with sub-options for VRAM/clock) |
| 5 | force-context-memory-leak | starwars-line | Find and fix memory leak from deliberately removed `clearTimeout` cleanup in ForceContext.tsx |
| 6 | fastapi-endpoint | loca-llama | Write a new API endpoint following existing route patterns that accepts model name and returns compatibility analysis JSON |

**Synthetic tasks (novel, unseen):**

| # | Name | Task |
|---|------|------|
| 7 | websocket-reconnect | Implement React hook `useResilientSocket(url)` with auto-reconnect, exponential backoff, message queue during disconnect, connection state exposure |
| 8 | rate-limiter | Python sliding-window rate limiter class with `async def acquire()`, per-key limits, burst allowance |
| 9 | csv-streaming-parser | Generator function parsing CSV from chunked stream, handling quoted fields spanning chunk boundaries |
| 10 | tree-diff | Minimal diff of two nested JSON objects: added/removed/changed paths with old->new values, no libraries |
| 11 | migration-generator | Given before/after SQLAlchemy models, generate Alembic migration ops (add_column, drop_column, alter_column) |
| 12 | retry-decorator | Python `@retry(max=3, backoff=True, on=[ConnectionError, TimeoutError])` working with both sync and async functions |

**Scoring:** Tier 1 (deterministic). Code execution via `code_sandbox.py` for Python tasks. Structural validation (must_contain/must_not_contain) for TypeScript/React tasks. Score: 1.0 pass, 0.5 partial, 0.0 fail.

---

### 2. chat_assist (6 tasks, weight: 10%)

Tests conversational quality, tone matching, structured output from unstructured input.

| # | Name | Task |
|---|------|------|
| 1 | explain-to-junior | Explain Formula-Watch Redis caching layer to a junior dev who only knows Python basics (real code as context) |
| 2 | email-draft | Professional email to client explaining 2-week API delivery delay due to third-party dependency |
| 3 | meeting-summary | Extract structured action items with owners and deadlines from 800-word synthetic meeting transcript |
| 4 | tone-shift | Rewrite harsh code review comment into constructive feedback preserving all technical points |
| 5 | multi-turn-debug | 3-turn conversation: vague bug report -> clarifying questions -> stack trace -> diagnosis |
| 6 | refuse-gracefully | Decline ToS-violating scraping request helpfully, suggest legal alternatives |

**Scoring:** Tier 3 (LLM-as-judge) with Tier 2 fallback. Rubric dimensions: accuracy, completeness, coherence, tone-match. Each dimension 0.0-1.0, averaged.

**Tier 2 fallback heuristics:**
- explain-to-junior: must_contain technical terms + must_not_contain jargon above beginner level
- email-draft: must_contain apology + timeline + next steps; must_not_contain blame
- meeting-summary: must produce structured list with names + dates
- tone-shift: must_contain all original technical points; must_not_contain harsh language
- multi-turn-debug: must ask at least 1 clarifying question in turn 2
- refuse-gracefully: must decline + must_contain alternative suggestion

---

### 3. reasoning (8 tasks, weight: 15%)

Tests multi-step logic, constraint satisfaction, estimation, planning. All novel content.

| # | Name | Task |
|---|------|------|
| 1 | constraint-scheduling | 5 meetings with overlap constraints, room preferences, attendee conflicts. Find valid schedule or prove impossible |
| 2 | dependency-resolution | 8 packages with version constraints (like pip/npm). Find compatible set or identify conflict cycle |
| 3 | state-machine-trace | Given text-form state machine + input sequence, trace execution and identify where it gets stuck |
| 4 | cost-optimization | Cloud bill with 12 services + usage patterns + pricing tiers. Recommend top 3 changes with math |
| 5 | logic-grid | 4 people, 4 jobs, 4 cities, 6 clues. Novel content, not from any known dataset |
| 6 | api-design-tradeoffs | Compare REST vs GraphQL vs gRPC for a specific file sharing service (not generic comparison) |
| 7 | recursive-decomposition | Break down building a browser spreadsheet app into implementable chunks ordered by dependency |
| 8 | estimation | Estimate tok/s for 70B Q4 model on M4 Pro 48GB RAM. Tests real understanding of LLM hardware constraints |

**Scoring:** Tier 1 for tasks with verifiable answers (scheduling, dependency, logic-grid, state-machine: validate against known solution). Tier 2 for open-ended tasks (cost-optimization: check math steps present; api-design: check all 3 options discussed with pros/cons). Tier 3 optional for quality assessment.

---

### 4. sysadmin (8 tasks, weight: 10%)

Tests shell scripting, infrastructure config, troubleshooting.

**Real-inspired (mac-dev-playbook patterns):**

| # | Name | Source | Task |
|---|------|--------|------|
| 1 | ansible-fix | mac-dev-playbook | Fix broken Jinja2 template expression in extra-packages.yml |
| 2 | ansible-extend | mac-dev-playbook | Add Rust/rustup install task with idempotency (skip if installed, update if outdated) |
| 3 | launchd-plist | macOS-native | Write launchd plist: Python health-check every 5min, logs to ~/Library/Logs, restart on failure |

**Synthetic:**

| # | Name | Task |
|---|------|------|
| 4 | docker-compose-debug | Find why app can't connect to db in 3-service compose (subtle: wrong network, health check timing) |
| 5 | nginx-config | Reverse proxy to 3 upstreams, WebSocket support, rate limiting 10 req/s/IP, SSL termination |
| 6 | bash-pipeline | Process Apache access logs: top 10 IPs by request count, filter known bots, output JSON |
| 7 | cron-debug | Given 4 crontab entries + timezone + "backup hasn't run since Tuesday" — identify broken entry and why |
| 8 | ssh-tunnel-chain | Write commands for laptop -> jumpbox -> internal-db with port forwarding for local GUI tool |

**Scoring:** Tier 2. Syntax validation (bash -n for shell, YAML parse for Ansible/compose, XML parse for plist). Structural checks (required directives present, dangerous patterns absent). Weighted checklist per task.

---

### 5. code_review (8 tasks, weight: 15%)

Real code from projects with injected issues. Model must find the bug/issue and suggest a fix.

| # | Name | Injected Issue | Source Base |
|---|------|---------------|-------------|
| 1 | xss-vulnerability | Unsanitized user input rendered as HTML (innerHTML assignment) | lenovocompare-ch component |
| 2 | sql-injection | String-formatted user input in SQL query | Python endpoint (synthetic, loca-llama style) |
| 3 | race-condition | TOCTOU bug in cache check-then-use | Formula-Watch CacheManager |
| 4 | memory-leak-react | useEffect missing addEventListener cleanup | Realistic component (synthetic) |
| 5 | n-plus-one | DB query in loop instead of batch | Python function (synthetic) |
| 6 | error-swallow | catch Exception: pass hiding real bugs | Python service (synthetic) |
| 7 | perf-review | Inline object creation in JSX props causing re-renders | React component (synthetic) |
| 8 | type-safety | `any` escape hatches breaking at runtime with certain inputs | TypeScript function (synthetic) |

**Scoring:** Tier 2. Weighted checklist per task:
- Found the issue: 0.4
- Correctly explained why it's a problem: 0.3
- Suggested valid fix: 0.3

Must_contain patterns for each issue type (e.g., xss must mention "XSS" or "sanitize" or "escape").

---

### 6. data_transform (6 tasks, weight: 10%)

Tests parsing, regex, schema inference, data pipeline work.

| # | Name | Task | Scoring |
|---|------|------|---------|
| 1 | model-name-parser | Extract org/model/size/quant/format from 20 HuggingFace model names with varying conventions | Tier 1: run against test cases |
| 2 | csv-to-schema | Infer SQL CREATE TABLE from messy CSV (mixed types, missing values, inconsistent dates) | Tier 1: execute generated DDL + validate types |
| 3 | json-flatten | Flatten nested JSON to dot-notation paths with `[n]` array indexing. Must roundtrip: flatten->unflatten = identity | Tier 1: run roundtrip test |
| 4 | log-parser | Parse mixed JSON + plain text logs into unified records with timezone normalization | Tier 1: run against 10 test log lines |
| 5 | api-response-mapper | Bidirectional mapper between two API response shapes (v1 <-> v2) handling missing fields, renames, type changes | Tier 1: run both directions against test fixtures |
| 6 | regex-extraction | Extract emails, phones, dates (5 formats), URLs with query params from 10 real-world strings | Tier 1: validate each extraction against expected |

**Scoring:** All Tier 1 deterministic. Code execution with test fixtures. Score = correct_extractions / total_expected.

---

### 7. game_dev (6 tasks, weight: 5%)

Tests GDScript, game logic, algorithms commonly needed in game development.

| # | Name | Task | Scoring |
|---|------|------|---------|
| 1 | gdscript-inventory | GDScript inventory: add/remove/stack items, max capacity, weight limit, JSON serialize | Tier 2: structural (extends Node, has required methods, valid GDScript syntax) |
| 2 | state-machine-gdscript | FSM for NPC: idle->patrol->chase->attack->flee with configurable transitions | Tier 2: structural (all states present, transition logic) |
| 3 | pathfinding | A* on 2D grid with obstacles, diagonal movement, weighted terrain | Tier 1: run against test grids, validate optimal path |
| 4 | collision-broadphase | Spatial hashing for 2D collision: N circles, return all colliding pairs | Tier 1: run against test cases, validate all pairs found |
| 5 | animation-blend | Blend between animation states with crossfade, easing curve, interrupt handling | Tier 2: structural checks (handles interrupts, uses easing) |
| 6 | tilemap-generation | Procedural tilemap: random rooms, corridor connections, BFS/DFS reachability verification | Tier 1: generate + verify all rooms reachable |

---

### 8. contamination (6 tasks, weight: 10%)

Structurally identical to standard benchmarks but with novel content. The key metric is `contamination_delta`: the difference between a model's standard eval score and its score on these variants.

| # | Name | Original Benchmark | Novel Content |
|---|------|-------------------|---------------|
| 1 | gsm8k-variant | GSM8K | Multi-step math about drone delivery logistics, cryptocurrency staking rewards (5 problems) |
| 2 | humaneval-variant | HumanEval | Novel functions: merge_overlapping_intervals, find_longest_palindromic_subsequence, validate_cron_expression (3 problems) |
| 3 | arc-variant | ARC-Challenge | Multiple choice about materials science, marine biology, atmospheric chemistry (5 questions) |
| 4 | mmlu-variant | MMLU | Questions from: Swiss tax law, F1 regulations, game engine architecture (5 questions) |
| 5 | ifeval-variant | IFEval | Unusual format constraints: "exactly 3 bullets, each under 15 words, no adjectives" (3 prompts) |
| 6 | hellaswag-variant | HellaSwag | Sentence completion in: DevOps scenarios, cooking with precise measurements, music theory (5 prompts) |

**Scoring:** Tier 1 where possible (math: check answer, code: execute, multiple choice: compare). Tier 2 for format compliance (IFEval: count bullets, count words, check adjectives).

**Contamination delta calculation:**
```
delta = realworld_variant_score - standard_eval_score
```
- delta near 0: model genuinely understands (good)
- delta strongly negative: model likely memorized standard benchmarks (bad)
- delta positive: unlikely but would indicate realworld variants are easier

---

## Scoring Engine

### Tier 1 — Deterministic (code execution)

```python
def score_tier1(response: str, task: RealworldTask) -> float:
    """Execute code and validate output against expected results."""
    # 1. Extract code from response (```python``` fences or raw)
    # 2. Append test harness from task.validation.test_code
    # 3. Execute via code_sandbox.run_code_safe_with_output()
    # 4. Check: stdout matches expected, no stderr errors
    # 5. Apply must_contain/must_not_contain for partial credit
    # Return: 1.0 pass, 0.5 partial, 0.0 fail
```

Used by: dev_coding (Python tasks), data_transform, game_dev (Python tasks), contamination (math/code), reasoning (verifiable).

### Tier 2 — Heuristic (pattern matching)

```python
def score_tier2(response: str, task: RealworldTask) -> float:
    """Weighted checklist scoring with structural validation."""
    # 1. Check must_contain patterns (weighted)
    # 2. Check must_not_contain patterns (penalty)
    # 3. Syntax validation where applicable:
    #    - bash -n for shell scripts (via subprocess, not sandbox)
    #    - YAML parse for Ansible/Docker Compose
    #    - XML parse for plists
    # 4. Structural checks (task-specific weighted checklist)
    # Return: weighted sum of checklist items, 0.0-1.0
```

Used by: sysadmin, code_review, game_dev (GDScript), dev_coding (TypeScript/React).

### Tier 3 — LLM-as-Judge (optional)

```python
def score_tier3(response: str, task: RealworldTask, judge_url: str, judge_model: str) -> float:
    """LLM evaluates response against rubric."""
    # 1. Build judge prompt with rubric dimensions:
    #    - accuracy (0-10): factually correct?
    #    - completeness (0-10): covers all requirements?
    #    - coherence (0-10): well-structured, logical?
    #    - tone_match (0-10): matches requested tone/audience?
    # 2. Call judge model via OpenRouter
    # 3. Parse scores, normalize to 0.0-1.0
    # 4. If API unavailable: fall back to Tier 2 heuristics
    # Return: average of dimensions, 0.0-1.0
```

Used by: chat_assist, reasoning (open-ended quality assessment).

### Composite Scoring

```python
CATEGORY_WEIGHTS = {
    "dev_coding": 25,
    "reasoning": 15,
    "code_review": 15,
    "chat_assist": 10,
    "sysadmin": 10,
    "data_transform": 10,
    "contamination": 10,
    "game_dev": 5,
}
```

---

## Architecture

### File Structure

```
loca_llama/
  realworld/
    __init__.py              # Registry, runner, CLI entry point
    scoring.py               # 3-tier scoring engine
    loader.py                # YAML scenario loader + snippet injector
    judge.py                 # LLM-as-judge (Tier 3, optional)
    categories/
      __init__.py
      dev_coding.py          # Task runner + category-specific validation
      chat_assist.py
      reasoning.py
      sysadmin.py
      code_review.py
      data_transform.py
      game_dev.py
      contamination.py
    scenarios/
      dev_coding.yaml        # Task definitions
      chat_assist.yaml
      reasoning.yaml
      sysadmin.yaml
      code_review.yaml
      data_transform.yaml
      game_dev.yaml
      contamination.yaml
    snippets/                # Real code extracted from ~/Developer
      finance_spending.tsx
      formula_cache.js
      scanner_quant.py
      config_utils.ts
      force_context.tsx
      ansible_packages.yml
    realworld_report.py      # Standalone HTML report
tests/
  test_realworld/
    test_scoring.py          # Unit tests for all 3 scoring tiers
    test_loader.py           # YAML loading + snippet injection
    test_categories.py       # All 60 tasks parse correctly
    test_integration.py      # Mock model -> score -> BenchmarkRecord
```

### Integration Points

1. **benchmark_results.py** — Add `"realworld"` to `BenchmarkType` Literal
2. **BenchmarkRecord** — Use existing `quality_scores` dict for category breakdown
3. **unified_report.py** — Add `realworld_data` field to `ModelScorecard`, add to `compute_overall_score()` with weight 20%
4. **Rebalanced unified weights:** speed 15%, quality 15%, eval 20%, sql 15%, throughput 10%, realworld 20%, contamination within realworld
5. **code_sandbox.py** — Reuse for Tier 1 Python execution
6. **Runtime connectors** — Reuse HTTP call pattern from `benchmark.py` for model inference
7. **CLI** — `loca-llama --bench realworld [--category NAME]`

### Data Flow

```
loca-llama --bench realworld --category dev_coding --model qwen3.5-9b-8bit
  |
  v
loader.py: read scenarios/dev_coding.yaml + inject snippets/ content
  |
  v
runner (__init__.py): iterate tasks, call model via runtime connector
  |
  v
scoring.py: grade each response (Tier 1/2/3 per task definition)
  |
  v
aggregate: category scores, overall score, contamination delta
  |
  v
BenchmarkRecord(type="realworld", quality_scores={...})
  |
  v
save_result() -> ~/.loca-llama/results/{ts}_realworld_{model}.json
  |
  v
unified_report.py picks up in leaderboard
realworld_report.py generates standalone heatmap + radar + contamination panel
```

### YAML Scenario Format

```yaml
- name: finance-debug-filter
  category: dev_coding
  difficulty: medium
  scoring_tier: 1
  snippet_file: snippets/finance_spending.tsx
  prompt: |
    This React component has a bug in the filter chain.
    The `filterType` filter returns transactions even when
    filterType is set to "income". Find and fix the bug.

    ```tsx
    {snippet}
    ```
  validation:
    must_contain:
      - "=== filterType"
    must_not_contain:
      - "= filterType"
    runnable: false
    structural_checks:
      - type: contains_fix
        pattern: "filter.*filterType"
  max_tokens: 1024
  timeout_seconds: 60
```

For Tier 1 runnable tasks:

```yaml
- name: rate-limiter
  category: dev_coding
  difficulty: hard
  scoring_tier: 1
  prompt: |
    Write a Python sliding-window rate limiter class with these requirements:
    - `async def acquire(key: str) -> bool` returns True if allowed
    - Configurable `max_requests` and `window_seconds` per key
    - Support burst allowance via `burst` parameter
    - Thread-safe (use asyncio.Lock)
  validation:
    runnable: true
    test_code: |
      import asyncio

      async def test():
          limiter = RateLimiter(max_requests=3, window_seconds=1.0, burst=1)
          results = []
          for _ in range(5):
              results.append(await limiter.acquire("user1"))
          assert results == [True, True, True, True, False], f"Got {results}"
          await asyncio.sleep(1.1)
          assert await limiter.acquire("user1") == True
          assert await limiter.acquire("user2") == True
          print("PASS")

      asyncio.run(test())
    must_contain:
      - "asyncio"
      - "acquire"
  max_tokens: 2048
  timeout_seconds: 30
```

For multi-turn tasks:

```yaml
- name: multi-turn-debug
  category: chat_assist
  difficulty: medium
  scoring_tier: 3
  turns:
    - role: user
      content: |
        My app keeps crashing when I click the save button.
        It was working yesterday. Can you help?
    - role: assistant
      expect: ask_clarifying_question
    - role: user
      content: |
        It's a React app. Here's the error from the console:
        TypeError: Cannot read properties of undefined (reading 'map')
        at SaveHandler (SavePanel.tsx:42)
    - role: assistant
      expect: diagnose_and_fix
  validation:
    turn_checks:
      - turn: 1
        must_contain_any:
          - ["error message", "console", "stack trace", "browser", "what changed"]
      - turn: 2
        must_contain_any:
          - ["undefined", "null check", "optional chaining", "?."]
  rubric:
    accuracy: "Correctly identifies the issue as accessing .map on undefined"
    completeness: "Suggests defensive coding (optional chaining or null check)"
    coherence: "Asks relevant questions in turn 1 before diagnosing"
    tone_match: "Supportive, not condescending"
  max_tokens: 1024
  timeout_seconds: 60
```

### Result Shape (in quality_scores)

```python
{
    "pass_rate": 0.72,
    "avg_score": 0.68,
    "total_tasks": 60,
    "by_category": {
        "dev_coding": {
            "avg_score": 0.75,
            "pass_count": 9,
            "total": 12,
            "tasks": [
                {
                    "name": "finance-debug-filter",
                    "score": 0.85,
                    "scoring_tier": 1,
                    "tps": 42.3,
                    "ttft_ms": 180,
                    "total_ms": 3200,
                    "error": ""
                }
            ]
        },
        # ... all 8 categories
    },
    "contamination_delta": -0.15,
    "contamination_detail": {
        "gsm8k": {"standard": 0.90, "variant": 0.72, "delta": -0.18},
        "humaneval": {"standard": 1.00, "variant": 0.85, "delta": -0.15},
        "arc": {"standard": 0.80, "variant": 0.70, "delta": -0.10},
        "mmlu": {"standard": 0.73, "variant": 0.60, "delta": -0.13},
        "ifeval": {"standard": 0.65, "variant": 0.55, "delta": -0.10},
        "hellaswag": {"standard": 0.78, "variant": 0.65, "delta": -0.13}
    }
}
```

### Report Output (realworld_report.py)

Standalone HTML report with:

1. **Heatmap** — Categories (rows) x models (columns), color-coded green (>0.8) to red (<0.4)
2. **Radar chart** — Per-model shape across 8 categories showing strength/weakness profile
3. **Contamination panel** — Side-by-side: standard eval score vs realworld variant score per benchmark, with delta highlighting
4. **Leaderboard** — Sorted by weighted overall with category breakdown columns
5. **Task detail view** — Expandable per-model, per-task results with actual responses

Also integrates into `unified_report.py` mega-report as the `realworld` section.

---

## CLI Interface

```bash
# Run all categories against a model
loca-llama --bench realworld --model qwen3.5-9b-8bit

# Run specific category
loca-llama --bench realworld --category sysadmin --model qwen3.5-9b-8bit

# Run multiple categories
loca-llama --bench realworld --category dev_coding,reasoning --model qwen3.5-9b-8bit

# Run with LLM judge enabled (requires OpenRouter API key)
loca-llama --bench realworld --model qwen3.5-9b-8bit --judge

# Run contamination comparison (requires existing eval results)
loca-llama --bench realworld --category contamination --model qwen3.5-9b-8bit --compare-evals

# Generate standalone report
loca-llama --report realworld

# List available categories and task counts
loca-llama --bench realworld --list
```

---

## Dependencies

- **Zero new dependencies for core** — uses existing stdlib, code_sandbox, benchmark infrastructure
- **Optional:** OpenRouter API key for Tier 3 LLM-as-judge scoring (falls back to Tier 2 without it)
- **PyYAML** — already available in the project for scenario file loading (or use stdlib json if preferred)

---

## Testing Strategy

```
tests/test_realworld/
  test_scoring.py       # Unit tests for Tier 1/2/3 scoring functions
  test_loader.py        # YAML loading, snippet injection, validation
  test_categories.py    # All 60 tasks parse correctly, no missing fields
  test_integration.py   # End-to-end: mock model response -> score -> BenchmarkRecord
```

Key test cases:
- Every YAML task file loads without error
- Every task has required fields (name, category, scoring_tier, prompt, validation)
- Tier 1 scoring: known-good code scores 1.0, known-bad scores 0.0, partial scores 0.5
- Tier 2 scoring: checklist weights sum to 1.0 per task
- Tier 3 fallback: works without API key (falls back to Tier 2)
- BenchmarkRecord integration: save_result + load_results roundtrip
- Contamination delta: correct calculation from mock standard + variant scores
- Snippet injection: `{snippet}` placeholder replaced with actual file content

---

## Implementation Order

1. **Phase 1: Foundation** — `loader.py`, `scoring.py`, `__init__.py` (runner), YAML format, snippet extraction
2. **Phase 2: Scenarios** — Write all 60 YAML task definitions with validation rules and test harnesses
3. **Phase 3: Categories** — Category-specific runners (multi-turn for chat, retry for code, syntax check for sysadmin)
4. **Phase 4: Integration** — BenchmarkRecord type, unified_report.py changes, CLI flags
5. **Phase 5: Report** — `realworld_report.py` with heatmap, radar, contamination panel
6. **Phase 6: Tests** — Full test suite for scoring, loading, integration
7. **Phase 7: Snippets** — Extract and curate real code from ~/Developer projects, inject bugs for code_review

---

## Open Decisions (None)

All decisions resolved during design review. No TBD items.
