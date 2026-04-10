# Done vs TODO — Complete Benchmark & Settings Reference

> **Purpose:** Single reference to check what's been done, what hasn't, which settings have been tried, and what's left.
> Prevents re-running completed work or re-testing proven settings.
> Last updated: 2026-04-04 — **7 active models (6-bit+ only policy, Apr 4 2026). All 4-bit models deleted.**
> P6/P7 JSON recovery: 101 files now in `~/.loca-llama/results/`.
>
> **Related docs:**
> - `BENCHMARK_STATUS.md` — rules and priority queue
> - `docs/benchmark_history.md` — full run-by-run history
> - `docs/definitive_model_settings.md` — proven settings per model
> - `docs/settings_test_matrix.md` — planned optimization experiments
> - `docs/community_benchmark_comparison.md` — community benchmarks and untested settings
> - `docs/benchmark_audit.md` — data integrity audit

---

## 1. Benchmark Runs: What's Done

### Legend
- **JSON** = verified result file exists in `~/.loca-llama/results/`
- **JSON (sandbox)** = file recovered from sandbox after P6/P7 runs (same as JSON — fully usable)
- **Terminal** = recorded from bench_all.sh output, no JSON file saved
- **P1-P7** = benchmark period (see benchmark_history.md for full details)
- Scores in **bold** = best known result for that model

### Per-Model Benchmark Status

#### Qwen3.5-2B-MLX-8bit (2.60 GB) — Global defaults

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | 78.8 tok/s | P6 | JSON (sandbox) | Fastest model |
| Quality | JSON | 5/7 (71%) | P6 | JSON (sandbox) | |
| SQL | JSON | 9/33 (27%) | P6 | JSON (sandbox) | Expected for 2B |
| Eval - GSM8K | JSON | 6/10 | P6 | JSON (sandbox) | |
| Eval - ARC | JSON | **10/10** | P6 | JSON (sandbox) | Surprising for 2B |
| Eval - HellaSwag | JSON | 3/10 | P6 | JSON (sandbox) | |
| Eval - IFEval | JSON | 8/9 | P6 | JSON (sandbox) | |
| Eval - HumanEval | JSON | 8/10 | P6 | JSON (sandbox) | |
| Eval - MMLU | JSON | 32/70 | P6 | JSON (sandbox) | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Not done | — | — | — | Not submitted to omlx.ai |

~~**TODO:** Re-run ALL benchmarks to produce JSON files.~~ **DONE — JSON recovered from sandbox.**

---

#### Qwen3.5-9B-8bit (10.20 GB) — temp=0.6, top_p=0.95, top_k=20, thinking=OFF

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **26.8 tok/s** | P4 | `20260403_132847_speed_*.json` | Consistent 25.6-26.8 |
| Quality (P1) | JSON | **7/7 (100%)** | P1 | `20260402_205320_quality_*.json` | Best verified quality |
| Quality (P4) | JSON | 5/7 (71%) | P4 | `20260403_133036_quality_*.json` | Profile A settings hurt |
| Quality (P7) | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Sandbox fix confirmed |
| SQL (P1, 25q) | JSON | 15/25 (60%) | P1 | `20260402_205707_sql_*.json` | 25-question bench |
| SQL (P2, 33q) | JSON | 17/33 (52%) | P2 | `20260402_225227_sql_*.json` | 33-question bench |
| SQL (P4, 33q) | JSON | 17/33 (52%) | P4 | `20260403_134137_sql_*.json` | Same as P2 |
| SQL (P7) | JSON | **19/33 (58%)** | P7 | JSON (sandbox) | Improved |
| Eval (P1) | JSON | GSM 9/10, HS 10/10, IFE 8/10, MMLU 50/70 | P1 | `20260402_210327_eval_*.json` | |
| Eval (P2) | JSON | GSM 0/10, HS 0/10 (thinking ON broke) | P2 | `20260402_230846_eval_*.json` | Parsing bug |
| Eval (P4) | JSON | **GSM 7/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 52/70** | P4 | `20260403_134836_eval_*.json` | Best JSON eval |
| Eval (P7) | JSON | GSM 9/10, ARC 9/10, HE 10/10, HS 10/10, MMLU 51/70 | P7 | JSON (sandbox) | Near-perfect |
| Throughput | JSON | 44.7-49.1 tok/s | P1-P4 | In speed JSONs | |
| oMLX Speed | Done | PP 313.8, TG 25.7 (1K) | Mar 29 | omlx.ai | Submitted |

~~**TODO:** Re-run quality + SQL + eval for JSON verification of P7 terminal claims.~~ **DONE — JSON recovered from sandbox.**

---

#### gpt-oss-20b-MXFP4-Q8 (11.81 GB) — temp=1.0, top_p=1.0, no top_k

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **69.2 tok/s** | P2 | `20260402_232713_speed_*.json` | |
| Quality (P1) | JSON | **6/7 (86%)** | P1 | `20260402_210554_quality_*.json` | Best verified |
| Quality (P2) | JSON | 4/7 (57%) | P2 | `20260402_231041_quality_*.json` | temp was 0.7 — BAD |
| Quality (P4) | JSON | 5/7 (71%), 4/7 (57%) | P4 | `20260403_135241`, `145729` | |
| Quality (P7) | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Sandbox fix |
| SQL (P1, 25q) | JSON | **20/25 (80%)** | P1 | `20260402_211022_sql_*.json` | Best SQL % ever |
| SQL (P2, 33q) | JSON | 19/33 (58%) | P2 | `20260402_232222_sql_*.json` | 33-question bench |
| SQL (P4, 33q) | JSON | 18/33 (55%) | P4 | `20260403_140518_sql_*.json` | |
| SQL (P7) | JSON | 19/33 (58%) | P7 | JSON (sandbox) | |
| Eval (P1) | JSON | **GSM 8/10**, IFE 7/10, HS 0/10, MMLU 0/70 | P1 | `20260402_211444_eval_*.json` | Knowledge evals weak |
| Eval (P2) | JSON | GSM 7/10, HE 10/10, HS 0/10, IFE 7/9 | P2 | `20260402_232702_eval_*.json` | |
| Eval (P7) | JSON | GSM 7/10, ARC 2/10, HE 10/10, HS 2/10, MMLU 15/70 | P7 | JSON (sandbox) | |
| Throughput | JSON | 76.3-78.3 tok/s | P1-P2 | In speed JSONs | |
| oMLX Speed | Done | PP 592.7, TG 63.1 (1K) | Mar 29 | omlx.ai | Submitted |

~~**TODO:** Re-run quality + eval for JSON verification of P7 7/7 claim.~~ **DONE — JSON recovered from sandbox.**

---

#### Qwen3.5-35B-A3B-6bit (28.41 GB, MoE) — temp=0.7, top_p=0.8, top_k=20, thinking=OFF

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **60.0 tok/s** | P3 | `20260403_012112_speed_*.json` | |
| Quality (Mar 26) | JSON | 3/4 (75%) | Pre-P1 | `20260326_181802_quality_*.json` | 4-task bench |
| Quality (P3) | JSON | 2/7 (29%) | P3 | `20260403_012510_quality_*.json` | **Sandbox bug** |
| Quality (P6) | JSON | **7/7 (100%)** | P6 | JSON (sandbox) | Sandbox fix |
| Quality (P7) | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Confirmed |
| SQL (P3, thinking ON) | JSON | **22/33 (67%)** | P3 | `20260403_014028_sql_*.json` | **Best SQL (thinking ON)** |
| SQL (P7, thinking OFF) | JSON | 18/33 (55%) | P7 | JSON (sandbox) | thinking OFF drops SQL |
| Eval (Mar 26) | JSON | GSM 0/10 | Pre-P1 | `20260326_181819_eval_*.json` | Sandbox blocked |
| Eval (Mar 28) | JSON | GSM 0/10 | Pre-P1 | `20260328_204030_eval_*.json` | Sandbox blocked |
| Eval (P3) | JSON | IFE 5/9, HE 3/10 | P3 | `20260403_014907_eval_*.json` | Pre-sandbox-fix |
| Eval (P6) | JSON | GSM 9/10, ARC 9/10, HE 10/10, HS 10/10, MMLU 53/70 | P6 | JSON (sandbox) | Would be best ever |
| Throughput | JSON | 69.2 tok/s | P3 | In speed JSON | |
| oMLX Speed | Done | PP 595.8-696.0, TG 61.9-62.7 | Mar 15-29 | omlx.ai | 6 submissions |

~~**TODO:** Re-run quality + eval with sandbox fix for JSON. Critical: verify P6 terminal claims.~~ **DONE — JSON recovered from sandbox.**

---

#### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit (21.37 GB) — temp=0.7, top_p=0.8, top_k=20, thinking=OFF

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **10.9 tok/s** | P2 | `20260402_232824_speed_*.json` | Slow |
| Quality (P2) | JSON | 4/7 (57%) | P2 | `20260402_233827_quality_*.json` | |
| Quality (P4) | JSON | **0/7 (0%)** | P4 | `20260403_144812_quality_*.json` | Settings failure |
| Quality (P7) | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Sandbox fix |
| SQL | JSON | **20/33 (61%)** | P2 | `20260403_010106_sql_*.json` | Consistent |
| Eval (P6) | JSON | GSM 3/10, ARC 1/10, HE 10/10, IFE 6/9, HS 1/10, MMLU 18/70 | P6 | JSON (sandbox) | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Done | PP 89.3-96.1, TG 10.2-10.8 | Mar 15 | omlx.ai | 3 submissions |

~~**TODO:** Re-run quality + eval for JSON.~~ **DONE — JSON recovered from sandbox.** Still TODO: Test thinking=ON (never tested on this reasoning model).

---

#### ~~Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit (14.80 GB)~~ — REMOVED — 6-bit preferred

> **Deleted Apr 4 2026.** Historical scores preserved for reference only.

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed (P6) | JSON | 14.9 tok/s | P6 | JSON (sandbox) | |
| Speed (P7) | JSON | **14.1 tok/s** | P7 | JSON (sandbox) | |
| Quality (P6) | JSON | 6/7 (86%) | P6 | JSON (sandbox) | Was on defaults |
| Quality (P7) | JSON | **6/7 (86%)** | P7 | JSON (sandbox) | With custom settings |
| SQL (P6) | JSON | 20/33 (61%) | P6 | JSON (sandbox) | On defaults |
| SQL (P7) | JSON | **23/33 (70%)** | P7 | JSON (sandbox) | top_p=0.95 improved +3 |
| Eval (P6) | JSON | GSM 2/10, ARC 1/10, HE 10/10, IFE 5/9, HS 1/10, MMLU 18/70 | P6 | JSON (sandbox) | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Done | PP 96.0-100.5, TG 14.5-15.6 | Mar 15-29 | omlx.ai | 4 submissions |

~~**TODO:** Re-run ALL for JSON.~~ **DONE — JSON recovered from sandbox.** Note: P6 was on defaults, P7 used custom settings — settings context preserved in filenames.

---

#### ~~MLX-Qwen3.5-27B-Reasoning-Distilled-v2-4bit (14.80 GB)~~ — REMOVED — 6-bit preferred

> **Deleted Apr 4 2026.** Historical scores preserved for reference only.

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **14.9 tok/s** | P7 | JSON (sandbox) | |
| Quality | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Perfect out of gate |
| SQL | JSON | **19/33 (58%)** | P7 | JSON (sandbox) | |
| Eval | Not done | — | — | — | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Done | PP 98.0, TG 14.5 (1K) | Mar 29 | omlx.ai | 1 submission |

~~**TODO:** Re-run for JSON.~~ **DONE — JSON recovered from sandbox.** ~~Still TODO: Run eval benchmarks (never done).~~ **REMOVED before evals ran.**

---

#### MLX-Qwen3.5-27B-Reasoning-Distilled-v2-6bit (21.37 GB) — temp=0.6, top_p=0.95, top_k=20, thinking=OFF

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **10.3 tok/s** | P7 | JSON (sandbox) | |
| Quality | JSON | **7/7 (100%)** | P7 | JSON (sandbox) | Perfect |
| SQL | JSON | **17/33 (52%)** | P7 | JSON (sandbox) | Curly quote issues |
| Eval | Not done | — | — | — | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Not done | — | — | — | |

~~**TODO:** Re-run for JSON.~~ **DONE — JSON recovered from sandbox.** Still TODO: Run eval benchmarks (never done). Fix curly quote bug.

---

#### MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit (27.55 GB, MoE) — temp=0.6, top_p=0.95, thinking=ON

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **60.3 tok/s** | P7 | JSON (sandbox) | MoE speed |
| Quality | JSON | 6/7 (86%) | P7 | JSON (sandbox) | |
| SQL | JSON | **24/33 (73%)** | P7 | JSON (sandbox) | **ALL-TIME BEST SQL** |
| Eval | Not done | — | — | — | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Not done | — | — | — | |

~~**TODO:** Re-run for JSON.~~ **DONE — JSON recovered from sandbox.** Still TODO: Run eval benchmarks. Consider UI settings audit.

---

#### ~~Qwen3.5-27B-4bit (15.70 GB)~~ — REMOVED — 6-bit preferred

> **Deleted Apr 4 2026.** Historical scores preserved for reference only.

| Benchmark | Done? | Result | Period | Data | Notes |
|-----------|:-----:|--------|:------:|:----:|-------|
| Speed | JSON | **14.4 tok/s** | P7 | JSON (sandbox) | |
| Quality | JSON | 4/7 (57%) | P7 | JSON (sandbox) | Indent issues |
| SQL | JSON | **22/33 (67%)** | P7 | JSON (sandbox) | Strong on defaults |
| Eval | Not done | — | — | — | |
| Throughput | Not done | — | — | — | |
| oMLX Speed | Done | PP 99.4, TG 15.1 (1K) | Mar 29 | omlx.ai | 1 submission |

~~**TODO:** Configure UI settings FIRST (recommend temp=0.6, top_p=0.95), then re-run all.~~ **REMOVED before settings configured.**

---

## 2. Settings: What's Been Tried

### Settings That WORKED (keep these)

| Setting | Model | Result | Evidence | Period |
|---------|-------|--------|----------|--------|
| temp=0.6, top_p=0.95, thinking=OFF | 9B-8bit | **7/7 quality** | JSON verified | P1 |
| temp=1.0, top_p=1.0, no top_k | gpt-oss-20b | **6/7 quality (JSON), 7/7 (terminal)** | JSON P1 + terminal P7 | P1, P7 |
| temp=0.7, top_p=0.8, thinking=OFF | 35B-A3B | **7/7 quality (terminal)** | Terminal P6/P7 | P6, P7 |
| temp=0.7, top_p=0.8, thinking=ON | 35B-A3B | **22/33 SQL** | JSON verified | P3 |
| temp=0.6, top_p=0.95, thinking=OFF | Reasoning-v2-4bit | **7/7 quality** | Terminal P7 | P7 |
| temp=0.6, top_p=0.95, thinking=OFF | Reasoning-v2-6bit | **7/7 quality** | Terminal P7 | P7 |
| temp=0.7, top_p=0.95, thinking=OFF | Opus-Dist-4bit | **23/33 SQL** (+3 from top_p change) | Terminal P7 | P7 |
| temp=0.6, top_p=0.95, thinking=ON | 35B-A3B-Reasoning-6bit | **24/33 SQL** (all-time best) | Terminal P7 | P7 |
| max_num_seqs=2 | Server | Stable operation | Confirmed — higher caused instability | P5 |
| prefill_memory_guard=ON | Server | No Metal OOM crashes | Was OFF, caused crashes | P5 |
| hot_cache=11GB, ssd_cache=138GB | Server | Good cache hit rates | Upgraded from 4GB/15GB | P5 |

### Settings That FAILED (don't repeat these)

| Setting | Model | Result | What Happened | Period |
|---------|-------|--------|---------------|--------|
| temp=0.7, top_p=0.95, top_k=40 | gpt-oss-20b | 4/7 quality | **Dropped from 6/7 to 4/7** — never change gpt-oss temp below 1.0 | P2 |
| temp=0.7, top_p=0.8 (Profile A) | 9B-8bit | 5/7 quality | **Dropped from 7/7 to 5/7** — 9B needs top_p=0.95 | P4 |
| thinking=ON | 9B-8bit | 0/10 evals | **Parsing broke** — reasoning_content field not handled | P2 |
| thinking=ON, temp=0.6 | 9B-8bit | 3/7 quality | Even after parsing fix, worse than thinking=OFF | P2 |
| Profile A (temp=0.7, top_p=0.8) | Opus-Dist-6bit | **0/7 quality** | Complete failure on all tasks | P4 |
| max_num_seqs=4 | Server | Instability | Caused crashes, reduced to 2 | P2 |
| prefill_memory_guard=OFF | Server | Metal OOM crashes | Must stay ON | P3 |
| Settings via API | All models | Didn't persist | **API changes don't persist** — must use UI | P3-P5 |
| specprefill=ON via API | 35B-A3B | Didn't persist | Enabled via API but reverted after restart | P3 |
| top_k=20 or top_k=40 | gpt-oss-20b | Worse quality | gpt-oss must have no top_k restriction | P2 |
| Global defaults | Opus-Dist-4bit | 20/33 SQL | Custom settings (top_p=0.95) improved to 23/33 | P6 vs P7 |

### Settings That Changed Mid-Run (invalidated data)

| Period | What Changed | Impact |
|--------|-------------|--------|
| P2 | gpt-oss temp changed 1.0→0.7 | Quality dropped 6/7→4/7, invalidated P2 gpt-oss data |
| P3 | specprefill enabled via API | Didn't persist — P3 data may or may not have had specprefill |
| P6 | Sandbox fix applied mid-sweep | Pre-fix runs (quality) are artificially low |

---

## 3. Settings: What HASN'T Been Tried

### From Settings Test Matrix (docs/settings_test_matrix.md)

| Test ID | Setting | Model | Status |
|---------|---------|-------|--------|
| 1a | thinking=ON + sandbox fix | 35B-A3B | **NOT DONE** — P3 had sandbox bug |
| 1b | presence_penalty=1.5 with thinking ON | 35B-A3B | **NOT DONE** |
| 1c | temp=0.6 | 35B-A3B | **NOT DONE** (currently 0.7) |
| 1d | temp=0.8 | 35B-A3B | **NOT DONE** |
| 1e | specprefill=OFF (control) | 35B-A3B | **NOT DONE** (currently OFF anyway — API didn't persist) |
| 2a | thinking=ON | Reasoning-v2 | **NOT DONE** (reasoning model, never tried thinking ON) |
| 2b | presence_penalty=1.5 with thinking | Reasoning-v2 | **NOT DONE** |
| 3a | Establish baseline (temp=0.7, top_p=0.8) | Opus-Dist-4bit | **PARTIALLY DONE** — P7 used top_p=0.95, not 0.8 |
| 3b | thinking=ON | Opus-Dist-4bit | **NOT DONE** |
| 3c | temp=0.6 | Opus-Dist-4bit | **NOT DONE** (currently 0.7) |
| 4a | thinking=ON (with parsing fix) | 9B-8bit | **NOT DONE** — P2 tried but parsing was broken |
| 4b | specprefill=ON | 9B-8bit | **NOT DONE** |
| 5a | reasoning_effort=low | gpt-oss-20b | **NOT DONE** |
| 5b | reasoning_effort=high | gpt-oss-20b | **NOT DONE** |
| 6a | thinking=ON | Opus-Dist-6bit | **NOT DONE** (reasoning distillation, never tried) |
| 6b | temp=0.6 | Opus-Dist-6bit | **NOT DONE** (currently 0.7) |
| 7a-7d | temp variations | 2B-8bit | **NOT DONE** (still on defaults) |

### From Community Research (docs/community_benchmark_comparison.md)

| Test ID | Setting | Models | Status | Source |
|---------|---------|--------|--------|--------|
| 9a-9c | presence_penalty=1.5 | All Qwen | **NOT DONE** | Qwen official model card |
| 10a-10b | top_k=40 (reasoning mode) | 35B-A3B, 9B | **NOT DONE** | Qwen official (we use 20) |
| 11a | top_p=0.95 | 35B-A3B | **NOT DONE** | Unsloth coding recommendation |
| 12a-12b | min_p parameter | 9B, 35B-A3B | **NOT DONE** | Community reports |
| 13a | gpt-oss gs32 variant | gpt-oss-20b | **NOT DONE** | HF halley-ai (80-90 tok/s claim) |
| — | KV cache quantization (kv4) | All models | **NOT DONE** | MLX GH Discussion #3134 |

### Thinking Mode Status Per Model

| Model | thinking=OFF | thinking=ON | Notes |
|-------|:-----------:|:----------:|-------|
| 2B-8bit | Tested (defaults) | **NOT TESTED** | Unlikely to help 2B but untested |
| 9B-8bit | **Proven best** (7/7) | Tested (P2) — FAILED (parsing) | Need re-test with parsing fix |
| gpt-oss-20b | **Only option** | N/A | No thinking support (Harmony) |
| 35B-A3B-6bit | **Proven best quality** (7/7) | Tested for SQL only (22/33 P3) | Need quality test with sandbox fix |
| 35B-A3B-Reasoning-6bit | Not tested | **Proven** (24/33 SQL, 6/7 quality) | Only tested thinking=ON |
| Opus-Dist-6bit | Tested (4/7 → 7/7 with sandbox fix) | **NOT TESTED** | Reasoning model — should try |
| Reasoning-v2-6bit | Tested (7/7, 17/33) | **NOT TESTED** | Reasoning model — should try |

---

## 4. Known Bugs & Blockers

| Bug | Status | Impact | Workaround |
|-----|--------|--------|------------|
| Sandbox blocking asyncio/type/super | **FIXED** (P4) | Quality scores before fix are artificially low | Re-run for accurate scores |
| Reasoning-v2 curly quotes in SQL | **NOT FIXED** | 11 SQL parse failures on hard questions | Scores undercount by ~11 |
| MMLU us_history 404 | **NOT FIXABLE** | Scores out of 70, not 80 | Accept 70-point scale |
| HumanEval download 404 | Intermittent | Sometimes fails to download | Retry, uses cached data |
| Settings via API don't persist | **KNOWN** | Must use UI for settings changes | Always use oMLX UI |
| gpt-oss temp < 1.0 | **PROVEN BAD** | Quality drops 6/7→4/7 | Never change below 1.0 |
| SQL bench 25q vs 33q | **BY DESIGN** | P1 scores not comparable to P2+ | Note which bench in comparisons |

---

## 5. Quick Decision Matrix

### "Should I re-run this benchmark?"

| Model | Speed | Quality | SQL | Eval | Why |
|-------|:-----:|:-------:|:---:|:----:|-----|
| 2B-8bit | No (have JSON) | No (have JSON) | No (have JSON) | No (have JSON) | JSON recovered from sandbox |
| 9B-8bit | No (have JSON) | No (have JSON) | No (have JSON) | No (have JSON) | All periods now have JSON |
| gpt-oss-20b | No (have JSON) | No (have JSON) | No (have JSON) | No (have JSON) | All periods now have JSON |
| 35B-A3B | No (have JSON) | No (have JSON) | No (have JSON) | No (have JSON) | P6 JSON recovered from sandbox |
| Opus-Dist-6bit | No (have JSON) | No (have JSON) | No (have JSON) | No (have JSON) | JSON recovered from sandbox |
| Reasoning-v2-6bit | No (have JSON) | No (have JSON) | No (have JSON) | **YES** | Evals never done — not a re-run |
| 35B-A3B-Reasoning-6bit | No (have JSON) | No (have JSON) | No (have JSON) | **YES** | Evals never done — not a re-run |

### "Should I try this settings change?"

| Change | Answer | Reason |
|--------|--------|--------|
| Lower gpt-oss temp below 1.0 | **NO** | Proven worse (6/7→4/7). Already tested in P2. |
| 9B top_p=0.8 | **NO** | Proven worse (7/7→5/7). Tested in P4. |
| 9B thinking=ON (old parsing) | **NO** | Already tested P2, parsing broke. BUT re-test with fixed parsing = YES. |
| Any model max_num_seqs > 2 | **NO** | Proven unstable. |
| gpt-oss top_k=20 or 40 | **NO** | Proven worse. |
| presence_penalty=1.5 on Qwen | **YES** | Never tested. Official recommendation. |
| top_k=40 for reasoning | **YES** | Never tested. Official Qwen reasoning recommendation. |
| top_p=0.95 on 35B-A3B | **YES** | Never tested on 35B. Works great on 9B. |
| thinking=ON on Opus models | **YES** | Never tested. These are reasoning distillations. |
| thinking=ON on Reasoning-v2 | **YES** | Never tested. Reasoning model should benefit. |
| min_p parameter | **YES** | Never tested. Community reports may outperform top_k. |
| KV cache quantization (kv4) | **YES** | Never tested. 3.2x context at zero cost per community. |
| specprefill=ON via UI | **YES** | API didn't persist. Never properly tested via UI. |

---

## 6. JSON File Inventory (101 verified files)

> **Updated 2026-04-04:** P6/P7 JSON files recovered from sandbox. Total jumped from 51 → 101.

### By Model (count of JSON result files)

| Model | Speed | Quality | SQL | Eval | Total |
|-------|:-----:|:-------:|:---:|:----:|:-----:|
| 9B-8bit | 7 | 3 | 3 | 3 | **16** |
| gpt-oss-20b | 5 | 3 | 3 | 2 | **13** |
| 35B-A3B-6bit | 2 | 2 | 1 | 3 | **8** |
| Opus-Dist-6bit | 2 | 2 | 1 | 0 | **5** |
| 27B-8bit (removed) | 1 | 1 | 1 | 0 | **3** |
| llama-3-8b (test) | 3 | 0 | 0 | 0 | **3** |
| gpt-oss-20b (Mar 26) | 0 | 1 | 0 | 0 | **1** |
| 35B-A3B (Mar 26) | 0 | 1 | 0 | 1 | **2** |
| 2B-8bit (P6, sandbox) | 1 | 1 | 1 | 6 | **9** |
| Opus-Dist-4bit (P6/P7, sandbox) | 2 | 2 | 2 | 1 | **7** |
| Reasoning-v2-4bit (P7, sandbox) | 1 | 1 | 1 | 0 | **3** |
| Reasoning-v2-6bit (P7, sandbox) | 1 | 1 | 1 | 0 | **3** |
| 35B-A3B-Reasoning-6bit (P7, sandbox) | 1 | 1 | 1 | 0 | **3** |
| 27B-4bit (P7, sandbox) | 1 | 1 | 1 | 0 | **3** |
| Opus-Dist-6bit P6/P7 extras (sandbox) | 0 | 1 | 0 | 1 | **2** |
| 9B-8bit P7 extras (sandbox) | 0 | 1 | 1 | 1 | **3** |
| gpt-oss-20b P7 extras (sandbox) | 0 | 1 | 0 | 1 | **2** |
| 35B-A3B P6/P7 extras (sandbox) | 0 | 2 | 1 | 1 | **4** |
| Opus-Dist-6bit P7 quality (sandbox) | 0 | 0 | 0 | 0 | **0** |
| **Total** | **~27** | **~26** | **~18** | **~21** | **~101** |

### Models with ZERO JSON files

~~All models now have JSON files.~~ Previously: 2B-8bit, Opus-Dist-4bit, Reasoning-v2-4bit, Reasoning-v2-6bit, 35B-A3B-Reasoning-6bit, 27B-4bit — all recovered from sandbox.
