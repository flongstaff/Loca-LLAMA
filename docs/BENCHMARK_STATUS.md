# Benchmark Status — READ THIS FIRST

> **STOP.** Before running ANY benchmark, check this file.
> If a model+benchmark combo is marked DONE or HAS DATA, do NOT re-run it.
> Only run what is marked TODO below.
>
> Last updated: 2026-04-05 (Period 9) — 5 active models. 27B-6bit replaced by 27B-4bit (50% faster, 30% smaller, virtually identical quality). 35B-A3B is best quality/speed (83.8% at 50 tok/s). 27B-4bit is opus-class (14.9 tok/s). Scoring bugs fixed.

---

## Key Directories & Files

### oMLX (server runtime)
| Path | What | Notes |
|------|------|-------|
| `~/.omlx/settings.json` | Global server settings (memory, cache, scheduler, sampling) | Source of truth for server config |
| `~/.omlx/model_settings.json` | Per-model settings (temp, top_p, thinking, etc.) | Source of truth for model config |
| `~/.omlx/model_settings.json.bak.*` | Settings backups by date | Historical snapshots (original, opt) |
| `~/.omlx/settings.json.bak.*` | Server settings backups | Historical snapshots |
| `~/.omlx/stats.json` | All-time usage stats per model (requests, tokens, durations) | Cumulative, not per-run |
| `~/.omlx/models/` | Downloaded model weights | Active: 7 models (6-bit+). Deleted: 3 × 4-bit 27B models |
| `~/.omlx/cache/` | SSD KV cache (currently ~1 GB, limit 138 GB) | Auto-managed |
| `~/.omlx/logs/server.log*` | Server logs by date (Mar 22 — Apr 3) | Cache evolution, errors, loading times |
| `~/.omlx/mcp.json` | MCP server config for oMLX | |
| **oMLX Admin API** | `http://127.0.0.1:8000/admin/api/` | Live settings, stats, model management |
| **oMLX API key** | `$OMLX_API_KEY` env var | Required for admin API access |

### loca-llama (this project)
| Path | What | Notes |
|------|------|-------|
| `~/.loca-llama/results/` | Benchmark JSON files (129 files + 10 crashed) | One file per benchmark run. **Source of truth for results.** |
| `~/.loca-llama/eval_data/` | Cached eval datasets (GSM8K, ARC, HumanEval, etc.) | Downloaded from HuggingFace |
| `bench_all.sh` | Runner script (runs all 5 benchmarks across models) | At project root, gitignored |
| `loca_llama/omlx_client.py` | Python client for oMLX admin API | Use for programmatic access |

### Documentation (this project)
| Path | What |
|------|------|
| `BENCHMARK_STATUS.md` | **This file** — start here |
| `docs/benchmark_history.md` | Complete run history, settings timeline, all data |
| `docs/benchmark_audit.md` | Data integrity audit, JSON vs terminal tracking |
| `docs/definitive_model_settings.md` | Proven settings per model, research notes |
| `docs/settings_snapshot_period6.md` | Current UI settings snapshot |
| `docs/omlx_api_reference.md` | Full oMLX API reference |
| `docs/omlx_optimization_guide.md` | Tuning reference for oMLX |
| `docs/benchmark_comparison.md` | Comparison with sql-benchmark.nicklothian.com |
| `docs/settings_test_matrix.md` | Planning doc for systematic optimization |
| `docs/model_settings_guide.md` | Community research, HF model card notes |
| `docs/unsloth_tool_calling_research.md` | Unsloth/tool-calling research |
| `docs/community_benchmark_comparison.md` | Community benchmarks from other M4 Pro users, settings to try |
| `docs/done_vs_todo.md` | **What's done, what hasn't been tried** — quick reference to avoid duplicating work |
| `docs/gemma4_settings_research.md` | Gemma4 research (not in current lineup) |

### External
| Resource | What |
|----------|------|
| https://omlx.ai/my/a4ba64b14fed2c02e22efa23e81735c844c57b2f3fd2072f43b5b9cf13d22b1e | oMLX speed benchmark submissions (19 submissions, Mar 15-29) |

### oMLX All-Time Stats (from ~/.omlx/stats.json, Apr 4)

Total: 4,576 requests, 9.6M prompt tokens, 1.3M completion tokens, 7.1M cached tokens.

| Model | Requests | Avg Gen tok/s | Notes |
|-------|:---:|:---:|---|
| gpt-oss-20b | 955 | 61.6 | Most-used model |
| 9B-8bit | 894 | 25.1 | Second most-used |
| 35B-A3B-6bit | 813 | 45.3 | Default model |
| Opus-Distilled-6bit | 289 | 10.3 | |
| 2B-MLX-8bit | 263 | 42.9 | |
| Reasoning-v2-8bit (removed) | 283 | 7.5 | |
| 27B-4bit (deleted) | 150 | 14.1 | |
| Reasoning-v2-4bit (deleted) | 151 | 12.6 | |
| 27B-8bit (removed) | 113 | 8.1 | |
| 35B-A3B-Opus-Distilled-6bit | 105 | 57.7 | Fast MoE |
| Reasoning-v2-6bit | 103 | 8.6 | |
| Opus-Distilled-4bit (deleted) | 50 | 13.7 | Least-used with custom settings |
| 2B-6bit (not in lineup) | 41 | 102.7 | Draft model |
| Huihui-abliterated-4bit | 3 | 13.5 | Test only |

---

## Current Model Lineup (5 models in oMLX — Period 9)

Settings are LOCKED. Do NOT change any settings via API or UI during benchmarks.

| # | Model ID | Size | Settings | Realworld | Quality | SQL |
|---|----------|------|----------|:---------:|:---:|:---:|
| 1 | Qwen3.5-2B-MLX-8bit | 2.60 GB | Defaults (draft model) | 66.1% (36/60) | 5/7 | 9/33 |
| 2 | Qwen3.5-9B-8bit | 10.20 GB | P8 profile | 76.2% (45/60) | 7/7 | 19/33 |
| 3 | gpt-oss-20b-MXFP4-Q8 | 11.81 GB | OpenAI defaults | 81.2% (47/60) | 7/7 | 19/33 |
| 4 | **Qwen3.5-27B-4bit** | 15.70 GB | P8 Qwen profile | TBD | **7/7** | 19/33 |
| 5 | **Qwen3.5-35B-A3B-6bit** | 28.41 GB | P8 profile (DEFAULT) | **83.8% (51/60)** | **7/7** | 20/33 |

### Removed Models

Historical benchmark JSON results retained in `~/.loca-llama/results/` and `loca-llama-results/`.

| Model ID | Size | When | Why Removed |
|----------|------|------|-------------|
| **Qwen3.5-27B-6bit** | 22.27 GB | Apr 5 | Replaced by 27B-4bit: 50% faster (14.9 vs 9.9 tok/s), 30% smaller (15.7 vs 22.3 GB), virtually identical quality (7/7, 19-20/33 SQL, 82.5% vs 83.8% MMLU). Historical: realworld 84.6% (51/60), quality 7/7, SQL 20/33, evals GSM8K 9/10, ARC 10/10, HellaSwag 10/10, IFEval 8/8, HumanEval 10/10, MMLU 67/80 (83.8%) |
| gemma-4-26b-a4b-8bit | 27.34 GB | Apr 5 | Realworld 74.7% (43/60) — dominated by 35B-A3B (83.8% at similar speed) |
| Reasoning-v2-6bit | 21.37 GB | Apr 5 | Realworld 80.6% — dominated by base 27B-6bit (84.6%, better SQL, same speed) |
| Opus-Distilled-MLX-6bit | 21.37 GB | Apr 5 | Realworld 78.6% — dominated by base 27B-6bit and 35B-A3B |
| 35B-A3B-Reasoning-6bit | 27.55 GB | Apr 5 | 8K context limit from LoRA fine-tuning |
| gemma-4-31b-8bit | 33.02 GB | Apr 5 | 6.7 tok/s, 32 GB — slower than 27B dense, unusable |
| Reasoning-v2-8bit | — | Apr 4 | Replaced by 6-bit |
| 27B-8bit | — | Apr 4 | Too slow (8.2 tok/s) |
| All other 4-bit models (3) | 14-16 GB | Apr 4 | 6-bit preferred (KLD 66% closer to FP16) |

---

## What is DONE (DO NOT RE-RUN)

### JSON-verified results (files exist in ~/.loca-llama/results/)

Includes original JSON results plus all P6/P7 files recovered from sandbox.

| Model | Speed | Quality | SQL | Eval | Realworld (P9) | Notes |
|-------|:---:|:---:|:---:|:---:|:---:|---|
| **35B-A3B-6bit** | 60.0 tok/s (P3) / 50.1 (P9) | **7/7** (P7) | **22/33** (P3, thinking ON) / 20/33 (P8) | GSM8K 9/10, ARC 9/10, HE 10/10, IFE 8/8, HS 10/10, MMLU 53/70 | **83.8% (51/60)** | **Best quality/speed.** DEFAULT |
| **gpt-oss-20b** | 69.2 tok/s (P1) / 58.4 (P9) | **7/7** (P7) | 20/25 (P1) / 19/33 (P2,P7) | GSM8K 7/10, ARC 2/10, HE 10/10, IFE 5/9, HS 2/10, MMLU 15/70 | **81.2% (47/60)** | Code review 100%, game_dev 97% |
| **9B-8bit** | 26.8 tok/s (P4) / 22.6 (P9) | **7/7** (P7) | 17/33 (P4) / 19/33 (P7) | GSM8K 9/10, ARC 9/10, HE 10/10, IFE 8/8, HS 10/10, MMLU 51/70 | **76.2% (45/60)** | Game_dev 100%, reasoning 100% |
| **2B-8bit** | 78.8 tok/s / 82.5 (P9) | 5/7 | 9/33 | ARC 10/10, HE 8/10, GSM 6/10, IFE 8/9, HS 3/10, MMLU 32/70 | **66.1% (36/60)** | Fastest. Reasoning 97%, chat 91% |
| **27B-4bit** | 14.9 tok/s | **7/7** | 19/33 | GSM8K 9/10, ARC 10/10, HellaSwag 10/10, IFEval 8/8, HumanEval 10/10, MMLU 66/80 (82.5%) | TBD | P8 Qwen profile. Realworld TBD |
| **~~27B-6bit~~** | 9.9 tok/s | **7/7** | 20/33 | GSM8K 9/10, ARC 10/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 67/80 (83.8%) | ~~84.6% (51/60)~~ | **REMOVED Apr 5** — replaced by 27B-4bit (50% faster, 30% smaller, same quality) |
| **~~gemma-4-26b~~** | 40.5 tok/s | TBD | TBD | TBD | ~~74.7% (43/60)~~ | **REMOVED Apr 5** — dominated by 35B-A3B |
| **~~Reasoning-v2-6bit~~** | 9.7 tok/s | **7/7** | 17/33 | — | ~~80.6% (48/60)~~ | **REMOVED** — dominated by base 27B-6bit |
| **~~Opus-Dist-6bit~~** | 10.9 tok/s | **7/7** (P7) | 22/33 (P8) | GSM8K 3/10, ARC 1/10, HE 10/10, IFE 6/9, HS 1/10, MMLU 18/70 | ~~78.6% (46/60)~~ | **REMOVED** — dominated by base 27B-6bit + 35B |
| **35B-A3B-Reasoning-6bit** | 60.3 tok/s | 6/7 | **24/33** | — | — | thinking=ON, **SQL CHAMPION all-time**. REMOVED (8K ctx) |
| **27B-8bit** | 8.2 tok/s | 6/7 | 19/33 | — | — | **REMOVED** — data kept for reference |

### Removed models (historical data — JSON kept, models deleted)

These 4-bit models were deleted on 2026-04-04. JSON results are retained. Do not re-run or configure.

| Model | Speed | Quality | SQL | Eval | Notes |
|-------|:---:|:---:|:---:|:---:|---|
| **Opus-Dist-4bit** | 14.1 tok/s | 6/7 | **23/33** | HE 10/10 | top_p=0.95 improved SQL +3. **DELETED — 6-bit preferred** |
| **Reasoning-v2-4bit** | 14.9 tok/s | **7/7** | 19/33 | — | First benchmark run. **DELETED — 6-bit preferred** |
| **27B-4bit** | 14.4 tok/s | 4/7 | 22/33 | — | On defaults (no UI config applied). **DELETED — 6-bit preferred** |

### Previously terminal-only results (now JSON-verified)

All P6/P7 results that were previously terminal-only have had their JSON files recovered from the sandbox. The JSON-verified table above is now the single source of truth — no models remain in a terminal-only state.

### oMLX speed benchmarks (on omlx.ai — DO NOT re-submit)

All models already have oMLX leaderboard speed submissions from Mar 15-29. Do not re-run these.

---

## What NEEDS TO BE DONE (TODO list, in order)

### Priority 1: Re-run needed for settings changes only — JSON recovery is DONE

~~Re-run models that have terminal-only data (need JSON files)~~ — **DONE.** P6/P7 JSON files have been recovered from the sandbox. All previously terminal-only models now have JSON files in `~/.loca-llama/results/`.

Remaining re-runs are required only for models where settings need to change:

| Model | Run | Why |
|-------|-----|-----|
| ~~27B-4bit~~ | ~~quality + sql + eval~~ | **DELETED** — model removed on 2026-04-04. No further benchmarking needed. |

### Priority 2: Needs UI config FIRST, then re-benchmark

| Model | Run | Prerequisite |
|-------|-----|---|
| ~~35B-A3B-Reasoning-6bit~~ | ~~evals only~~ | **REMOVED** — 8K context limit. |
| **27B-4bit** | realworld | Download complete. P8 Qwen profile applied. Run realworld benchmark. |

### Priority 3: Optional experiments (after all above done)

| Experiment | Why |
|------------|-----|
| 35B-A3B with thinking=ON | Best SQL was 22/33 with thinking ON. Current settings have thinking OFF. |
| Opus models with thinking=ON | These are reasoning distillations — thinking may help significantly |
| SpecPrefill=ON for 35B-A3B via UI | Currently OFF (API change didn't persist). Re-enable via UI. |

### Priority 4: Community-sourced settings experiments (from `docs/community_benchmark_comparison.md`)

These settings were identified from community benchmarks and official model cards but have NOT been tested locally:

| Experiment | Models | Source | Why |
|------------|--------|--------|-----|
| `presence_penalty=1.5` | All Qwen models | Qwen official model card | Reduces repetition in long outputs, compensates MoE routing repetition |
| `min_p` parameter | 9B, 35B-A3B | r/LocalLLaMA community | May outperform fixed top_k for quality — alternative sampling strategy |
| `top_k=40` for reasoning | 35B-A3B, 9B | Qwen official (reasoning mode) | We use 20, official recommends 40 for reasoning/eval tasks |
| `top_p=0.95` on 35B-A3B | 35B-A3B-6bit | Unsloth coding recommendation | Our 9B matches Unsloth at 0.95 and gets 7/7; 35B uses 0.8 |
| KV cache quantization (kv4) | 35B-A3B, 27B models | MLX GitHub Discussion #3134 | 3.2x more context, zero speed cost (verified on M4 Pro 64GB) |
| gpt-oss gs32 variant | gpt-oss-20b | HF halley-ai | Claims 80-90 tok/s on M4 Pro vs our 69.2 — needs quality verification |

---

## Rules for the benchmark session

1. **Read this file first** — don't re-run what's already done
2. **Never change settings** — they are locked in oMLX UI. If you need to change, ask the user.
3. **Check for JSON output** — after each benchmark, verify the JSON file was saved to `~/.loca-llama/results/`
4. **Update this file** — after completing a benchmark, move it from TODO to DONE
5. **Update docs** — after all benchmarks, update `docs/benchmark_history.md` and `docs/benchmark_audit.md`
6. **One model at a time** — warm up, run all benchmarks, then move to next model
7. **Don't re-submit to oMLX** — speed benchmarks already uploaded

---

## Known Issues (avoid these pitfalls)

- **Reasoning-v2 curly quotes:** Generates \u201c/\u201d in SQL, causing parse failures. Not fixed yet.
- **MMLU us_history 404:** Skip expected — MMLU scores will be out of 70, not 80.
- **HumanEval download:** Intermittent 404 from HuggingFace. Retry if it fails.
- **gpt-oss temp:** NEVER change below 1.0 — quality drops from 6/7 to 4/7.
- **SQL expanded:** Period 1 had 25 questions, Period 2+ has 33. Not comparable.
