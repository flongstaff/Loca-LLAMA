# Benchmark History & Settings Optimization Log

> Complete record of all benchmark runs, settings changes, and findings.
> M4 Pro 16-core, 48GB RAM, oMLX v0.3.0→v0.3.1. Last updated: 2026-04-04.
>
> **DATA INTEGRITY NOTE (Apr 4 audit):**
> - All per-run results below are verified against JSON files in `~/.loca-llama/results/` (101 files).
> - "Period 6" results (2B, 9B 7/7+19/33, gpt-oss 7/7, 35B 7/7+18/33, Opus-4bit, Opus-6bit evals)
>   were originally recorded from terminal output during a bench_all.sh run with no corresponding JSON files.
>   **JSON files for P6 and P7 runs were recovered from sandbox on Apr 4 — all are now in `~/.loca-llama/results/`.**
>   Rows previously marked `(terminal only)` are now updated to `Yes (sandbox)` in the JSON column.
> - SQL column in earlier versions of this doc incorrectly showed tok/s instead of pass/fail scores. Fixed.
> - SQL benchmark expanded from 25 questions (Period 1) to 33 questions (Period 2+).

---

## oMLX Leaderboard Speed Submissions (Raw Hardware Benchmarks)

Pure speed tests from oMLX's built-in benchmark tool — no sampling params affect these.
Measure prefill (PP) and token generation (TG) at 1K and 4K context.
Source: https://omlx.ai/my/a4ba64b14fed2c02e22efa23e81735c844c57b2f3fd2072f43b5b9cf13d22b1e

### Mar 15 — Initial benchmarks (before any settings optimization)

| Model | Quant | 1k PP | 4k PP | 1k TG | 4k TG | Notes |
|-------|-------|-------|-------|-------|-------|-------|
| 35B-A3B | 6bit | 648.8 | 689.0 | 62.4 | 59.0 | First run |
| 35B-A3B | 6bit | 689.3 | 710.5 | 62.7 | 58.2 | Second run |
| 35B-A3B | 6bit | 696.0 | 716.2 | **62.5** | **61.2** | **Best ever (from omlx.ai)** |
| Opus-Distilled-27B | 4bit | 99.7 | 100.3 | 15.3 | 14.6 | |
| Opus-Distilled-27B | 4bit | 100.5 | 101.5 | 15.6 | 14.9 | |
| Opus-Distilled-27B | 4bit | 98.5 | 100.3 | 14.5 | 14.7 | (from omlx.ai) |
| Opus-Distilled-27B | 6bit | 96.1 | 97.9 | 10.8 | 10.3 | |
| Opus-Distilled-27B | 6bit | 89.3 | 96.0 | 10.2 | 10.6 | |
| Opus-Distilled-27B | 6bit | 96.0 | 97.5 | 10.8 | 10.5 | |

**Key finding:** 4-bit Opus-Distilled is ~45% faster than 6-bit (15.3 vs 10.8 tok/s) with same prefill speed.

### Mar 26 — Settings exploration (35B speed variance)

| Model | Quant | 1k PP | 4k PP | 1k TG | 4k TG | Notes |
|-------|-------|-------|-------|-------|-------|-------|
| 2B | 6bit | 1,625 | 1,627 | 94.7 | 94.2 | Before optimization |
| 35B-A3B | 6bit | 651.4 | 683.0 | **46.6** | 45.6 | Settings change — speed dropped |
| 35B-A3B | 6bit | 649.9 | 664.8 | **41.1** | 40.5 | Worst speed — wrong settings? |

**Key finding:** 35B went from 62 tok/s → 41 tok/s between Mar 15 and Mar 26. Settings were changed.

### Mar 26 — loca-llama benchmarks (first quality/eval runs)

| Model | Type | Result | Notes |
|-------|------|--------|-------|
| 35B-A3B-6bit | quality | 3/4 (75%) | Early quality bench with 4 tasks (not 7) |
| gpt-oss-20b | quality | 0/4 (0%) | First run — all failed |
| 35B-A3B-6bit | eval | HumanEval 0/0 | Eval harness not working yet |

### Mar 28 — eval attempt

| Model | Type | Result | Notes |
|-------|------|--------|-------|
| 35B-A3B-6bit | eval | GSM8K 0/10 | Sandbox was blocking execution |

### Mar 29 — Optimized settings (best speeds achieved)

| Model | Quant | 1k PP | 4k PP | 1k TG | 4k TG | Notes |
|-------|-------|-------|-------|-------|-------|-------|
| 35B-A3B | 6bit | 595.8 | 691.9 | **61.9** | 58.4 | Speed recovered to ~62 tok/s |
| gpt-oss-20b | MXFP4-Q8 | 592.7 | 606.6 | **63.1** | 58.8 | |
| Opus-Distilled-27B | 4bit | 96.0 | 97.9 | 15.2 | 14.9 | |
| Opus-Reasoning-Distilled | 4bit | 98.0 | 93.3 | 14.5 | 13.3 | |
| 9B | 8bit | 313.8 | 340.2 | **25.7** | 25.3 | |
| 27B | 4bit | 99.4 | 96.3 | 15.1 | 14.2 | |
| 2B | 6bit | 1,182 | 1,456 | **117.2** | 113.8 | Faster than Mar 26 — settings optimization |

**Key finding:** 35B recovered from 41→62 tok/s. 2B went from 94→117 tok/s. Settings optimization matters significantly.

### Speed progression for 35B-A3B-6bit:
```
Mar 15: 62.4-62.7 tok/s (initial, oMLX leaderboard)
Mar 26: 41.1-46.6 tok/s (wrong settings — dropped 34%)
Mar 29: 61.9 tok/s (optimized — recovered)
Apr 3:  60.0 tok/s (loca-llama benchmark, Period 3, thinking ON)
Apr 4:  60.7 tok/s (P8a, top_p=0.95, thinking=OFF — stable)
```

---

## Settings Timeline

### Period 1: Original Defaults (Apr 2, 20:51–21:14)
- **Source**: `model_settings.json.original.2026-04-02`
- Settings: thinking=OFF, max_tokens=8192, ctx=131K
- 9B: temp=0.6, top_p=0.95
- gpt-oss: temp=1.0, top_p=1.0, top_k=0
- SQL benchmark had **25 questions** (not 33)

### Period 2: Optimized "opt" (Apr 2, 21:59–23:27)
- **Source**: `model_settings.json.bak.2026-04-02-opt`
- Key changes: thinking=ON, thinking_budget=ON, max_tokens=32768, ctx=65K
- 9B: temp=0.6, top_p=0.95, thinking=ON
- gpt-oss: temp=0.7, top_p=0.95, top_k=40
- Opus-Distilled: thinking=OFF (stayed off), temp=0.6
- 35B-A3B: thinking=ON, temp=0.6, specprefill=OFF
- Global: hot_cache=6GB, ssd_cache=15GB, max_num_seqs=2, max_process_memory=44GB
- SQL benchmark expanded to **33 questions**

### Period 3: Opt + API Tweaks (Apr 3, 01:21–04:06)
- Same as opt, plus live API changes
- 35B-A3B: specprefill=ON (enabled via API)
- 27B-8bit: ctx reduced 65K→32K (memory pressure)
- Opus-Distilled: still thinking=OFF

### Period 4: Profile A — Coding/Agent (Apr 3, 13:28–14:48)
- ALL models: thinking=OFF, temp=0.7, top_p=0.8, top_k=20
- Benchmark code fix: reasoning_content parsing added
- Server crashed ~14:15 during gpt-oss eval (IFEval)
- Late runs (14:46-14:57) completed for Opus-Distilled-6bit and gpt-oss

### Period 5: Final Locked Settings (Apr 3, 14:54+)
- Settings changed ONLY via UI, not API (API changes weren't persisting)
- Memory guard: ON (was OFF — caused Metal OOM crashes)
- Hot cache: 11GB, SSD cache: 69GB
- oMLX v0.3.1 — log_level must be "warning" not "warn"
- Coder-30B removed (incomplete download, 1/7 weight shards)
- Per-model settings:
  - gpt-oss: temp=1.0, top_p=1.0, top_k=0 (proven best, OpenAI official)
  - 9B: temp=0.6, top_p=0.95, thinking=OFF (proven best, quality 7/7)
  - 35B-A3B: temp=0.7, top_p=0.8, thinking=OFF (Profile A)
  - Opus-Distilled-6bit: temp=0.7, top_p=0.8, thinking=OFF

### Period 6: "Full Model Sweep" (JSON recovered from sandbox, Apr 4)
- Results were originally terminal-only; **JSON files recovered from sandbox on Apr 4** and are now in `~/.loca-llama/results/`.
- Sandbox fix applied: `asyncio` and `type()` unblocked in `code_sandbox.py`
- See "P6 (sandbox)" rows in per-model tables below.

### Period 7: "Complete Model Sweep" (Apr 3-4, 2026)
- **All 10 active models benchmarked** — first complete sweep with sandbox fix applied
- Sandbox fix (asyncio/type unblocked) dramatically improved quality scores
- Key settings change: Opus-4bit top_p raised from 0.8 to 0.95 → SQL jumped 20/33 to 23/33
- 35B-A3B-Reasoning-6bit benchmarked for first time → **24/33 SQL NEW BEST** with thinking=ON
- Reasoning-v2-4bit and v2-6bit benchmarked for first time
- 27B-4bit benchmarked for first time (defaults, indent issues)
- Models removed: 35B-A3B-8bit (36.89GB, 507 OOM), 35B-A3B-Reasoning-8bit (34.32GB, 507 OOM)
- Gemma 4 models added to LM Studio (31B dense + 26B-A4B MoE) — not yet in oMLX

### Period 8: Settings Optimization (Apr 4, 2026)
- **top_p raised from 0.8 to 0.95** on all Qwen models → +2 SQL on 35B-A3B and Opus-Dist-6bit
- **thinking=ON tested and REJECTED** — hurts quality on all models tested (35B-A3B 7/7→5-6/7, 9B 7/7→4/7)
- **presence_penalty=1.5 tested and REJECTED** — no SQL improvement on 35B-A3B (still 20/33)
- **All 4-bit models deleted** — 6-bit only policy (KLD 66% closer to FP16)
- **SpecPrefill=ON configured** via UI with 2B draft model (threshold 8192 tokens)
- **temp aligned to 0.7** on all Qwen non-thinking models (was 0.6 on some)
- **Settings unified**: all Qwen → temp=0.7, top_p=0.95, top_k=20, presence_penalty=0, thinking=OFF
- **oMLX perf benchmarks** run on all 7 active models (results in docs/omlx_perf_period8.md)
- **Active model lineup (7 models):** 2B-8bit, 9B-8bit, gpt-oss, Opus-Dist-6bit, Rv2-6bit, 35B-Reasoning-6bit, 35B-A3B-6bit
- Gemma 4 31B MLX downloaded; Gemma 4 GGUF on LM Studio tested — too slow (deleted)

### Current Model Lineup (Apr 4, 2026 — post P8)
**7 active models. 6-bit only policy established in P8 (KLD 66% closer to FP16 vs 4-bit).**
- ~~Reasoning-v2-8bit~~ → replaced by v2-6bit
- ~~27B-8bit~~ → removed (too slow)
- ~~35B-A3B-8bit~~ → 507 OOM (36.89 GB, too large for 48GB)
- ~~35B-A3B-Reasoning-8bit~~ → 507 OOM (34.32 GB, too large for 48GB)
- ~~Opus-Dist-4bit~~ → **deleted in P8** (4-bit policy)
- ~~Reasoning-v2-4bit~~ → **deleted in P8** (4-bit policy)
- ~~27B-4bit~~ → **deleted in P8** (4-bit policy)
- Active: 2B-8bit, 9B-8bit, gpt-oss-20b, Opus-Dist-6bit, Reasoning-v2-6bit, 35B-A3B-Reasoning-6bit, 35B-A3B-6bit

---

## Best Known Results Per Model (DO NOT LOSE)

> **Source column key:** `JSON` = verified from ~/.loca-llama/results/, `JSON (sandbox)` = recovered from sandbox on Apr 4 (now in results/), `terminal` = recorded from output (no JSON), `omlx` = omlx.ai submission

| Model | Best Settings | Best Quality | Best SQL | Best Speed | Best Evals | Source |
|-------|-------------|:---:|:---:|:---:|---|---|
| **2B-8bit** | global defaults | 5/7 | 9/33 | 78.8 tok/s | ARC 10/10, IFE 8/9 | JSON (sandbox) |
| **9B-8bit** | temp=0.6, top_p=0.95, thinking=OFF | **7/7** | 19/33 | 25.6 tok/s | GSM8K 9/10, HS 10/10, HE 10/10, MMLU 52/70 | JSON |
| **gpt-oss** | temp=1.0, top_p=1.0, top_k=0 | **7/7** | 20/25 (P1) / 19/33 (P2+) | 66.8 tok/s | GSM8K 8/10, HE 10/10 | JSON |
| **35B-A3B** | temp=0.7, top_p=0.95, thinking=OFF | **7/7** | 22/33 (P8c, thinking ON) / **20/33 (P8a, thinking OFF — RECOMMENDED)** | 60.7 tok/s | GSM 9/10, ARC 9/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 63/80 | JSON |
| **35B-A3B-Reasoning-6bit** | temp=0.6, top_p=0.95, thinking=ON | 6/7 | **24/33 ALL-TIME BEST** | 60.3 tok/s | — | JSON (sandbox) |
| **Opus-Dist-6bit** | temp=0.7, top_p=0.95, thinking=OFF | **7/7** (P7) / 5/7 (P8) | **22/33** (P8, top_p=0.95) | 10.9 tok/s | HE 10/10 | JSON |
| **Reasoning-v2-6bit** | temp=0.6, top_p=0.95, thinking=OFF | **7/7** | 17/33 | 10.3 tok/s | — | JSON (sandbox) |
| ~~Opus-Dist-4bit~~ | temp=0.7, top_p=0.95, thinking=OFF | 6/7 | 23/33 | 14.1 tok/s | HE 10/10 | JSON (sandbox) — DELETED (4-bit policy) |
| ~~Reasoning-v2-4bit~~ | temp=0.6, top_p=0.95, thinking=OFF | **7/7** | 19/33 | 14.9 tok/s | — | JSON (sandbox) — DELETED (4-bit policy) |
| ~~27B-4bit~~ | global defaults | 4/7 | 22/33 | 14.4 tok/s | — | JSON (sandbox) — DELETED (4-bit policy) |
| ~~Reasoning-v2-8bit~~ | temp=0.6, top_p=0.95 | 6/7 | 16/33 | 7.8 tok/s | — | JSON (sandbox) — REMOVED |
| ~~27B-8bit~~ | temp=0.6, top_p=0.95 | **6/7** | **19/33** | 8.2 tok/s | — | JSON — REMOVED |
| ~~35B-A3B-8bit~~ | — | — | — | — | — | 507 OOM (36.89 GB) — REMOVED |
| ~~35B-A3B-Reasoning-8bit~~ | — | — | — | — | — | 507 OOM (34.32 GB) — REMOVED |

---

## Settings NOT YET Tested

- Reasoning-v2-6bit: curly quote fix in SQL still needed (generates \u201c instead of " causing parse failures on hard questions)
- Gemma 4 31B MLX: downloaded but not yet benchmarked in oMLX
- 35B-A3B-Reasoning-6bit: thinking=OFF run (always been thinking=ON) — would confirm quality/SQL tradeoff

> **Tested and CLOSED in P8:**
> - ~~35B-A3B with thinking=ON + sandbox fix~~ — tested P8b/P8c, REJECTED (5-6/7 quality vs 7/7 thinking=OFF)
> - ~~27B-4bit with custom settings~~ — model deleted (4-bit policy)
> - ~~Opus-Distilled-6bit with thinking=ON~~ — thinking=ON universally hurts; skipped
> - ~~All models: top_p=0.95 across Qwen lineup~~ — done P8, confirmed improvement
> - ~~presence_penalty=1.5~~ — tested P8d on 35B-A3B, REJECTED (no SQL gain)

---

## Benchmark Results by Model (All Runs from JSON)

> Every row below with a JSON filename is verified. Rows marked `(terminal only)` have no JSON file.

### Qwen3.5-9B-8bit (10.20 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | Throughput | JSON? |
|-----|------|--------|-------|---------|-----|------|------------|-------|
| 1 | Apr 2 20:51 | P1 | 26.1 tok/s | **7/7 (100%)** | **15/25 (60%)** [T=3/4 E=4/5 M=5/9 H=3/7] | GSM8K 9/10, HS 10/10, IFE 8/10, MMLU 50/70 | 44.7 tok/s | Yes |
| 2 | Apr 2 21:59 | P2 (thinking ON) | 25.6 tok/s | 3/7 (43%) | 17/33 (52%) [T=3/4 E=3/5 M=5/9 H=6/14] | GSM8K 0/10, HS 0/10, IFE 5/9, HE 8/10, MMLU 0/70 | 48.8 tok/s | Yes |
| 3 | Apr 3 13:28 | P4 (Profile A) | 26.8 tok/s | 5/7 (71%) | 17/33 (52%) [T=3/4 E=4/5 M=5/9 H=5/15] | GSM8K 7/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 52/70 | 49.1 tok/s | Yes |
| 4 | Apr 3-4 | P7 (sandbox fix) | 25.6 tok/s | **7/7 (100%)** | 19/33 | GSM8K 9/10, ARC 9/10, HE 10/10, IFE 8/8, HS 10/10, MMLU 51/70 | — | Yes (sandbox) |
| 5 | Apr 4 | P8 (thinking=ON, temp=0.6) | 25.6 tok/s | 4/7 | — | — | — | Yes |

**Key findings:**
- Run 1 (P1, thinking OFF) = best JSON-verified quality: **7/7**. Before thinking was enabled.
- Run 2 (P2, thinking ON) killed scores — `reasoning_content` field broke parsing.
- Run 3 (P4, Profile A) recovered most scores with parsing fix. Quality 5/7.
- **P7 confirmed 7/7 quality and 19/33 SQL** with sandbox fix. Proven best settings.
- **P8 thinking=ON dropped quality from 7/7 to 4/7** — REJECTED. Never enable thinking on 9B.
- Speed consistent: 25.6–26.8 tok/s regardless of settings.
- **Best JSON-verified eval:** Run 3 — GSM8K 7/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 52/70.
- Note: P1 SQL was on 25 questions, P2+ on 33 questions — not directly comparable.

### gpt-oss-20b-MXFP4-Q8 (11.81 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | Throughput | JSON? |
|-----|------|--------|-------|---------|-----|------|------------|-------|
| 1 | Apr 2 21:04 | P1 | anomalous (76 tokens) | **6/7 (86%)** | **20/25 (80%)** [T=4/4 E=5/5 M=6/9 H=5/6] | GSM8K 8/10, HS 0/10, IFE 7/10, MMLU 0/70 | 76.3 tok/s | Yes |
| 2 | Apr 2 23:09 | P2 (opt) | 69.2 tok/s | 4/7 (57%) | 19/33 (58%) [T=3/4 E=4/5 M=7/9 H=5/14] | GSM8K 7/10, HS 0/10, IFE 7/9, HE 10/10, MMLU 0/70 | 78.3 tok/s | Yes |
| 3 | Apr 3 13:50 | P4 (Profile A) | 66.7 tok/s | 5/7 (71%) | 18/33 (55%) [T=3/4 E=5/5 M=5/9 H=5/15] | server crashed during eval | — | Yes |
| 4 | Apr 3 14:56 | P4 (late) | 66.3 tok/s | 4/7 (57%) | — | — | — | Yes |
| 5 | Apr 3-4 | P7 (sandbox fix) | 66.8 tok/s | **7/7 (100%)** | 19/33 | GSM8K 7/10, ARC 2/10, HE 10/10, IFE 5/9, HS 2/10, MMLU 15/70 | — | Yes (sandbox) |

**Key findings:**
- **P1 SQL 20/25 (80%) is the best-ever SQL for gpt-oss** — on 25-question bench with original settings (temp=1.0, top_p=1.0).
- P1 quality 6/7 is best JSON-verified quality. **P7 confirms 7/7 quality with sandbox fix.**
- Changing from temp=1.0→0.7 (P2) dropped quality from 6/7 to 4/7. **Never change gpt-oss below temp=1.0.**
- ARC and HellaSwag consistently 0-2/10 — this model is coding-focused, not knowledge.
- Speed stable: 66.3-69.2 tok/s. Coding specialist.
- **Best combo: temp=1.0, top_p=1.0 (OpenAI official).**

### Qwen3.5-35B-A3B-6bit (28.41 GB, MoE 3B active)

| Run | Date | Period | Speed | Quality | SQL | Eval | Throughput | JSON? |
|-----|------|--------|-------|---------|-----|------|------------|-------|
| 0 | Mar 26 | — | — | 3/4 (75%) | — | GSM8K 0/10 (Mar 28) | — | Yes |
| 1 | Apr 3 01:21 | P3 (thinking ON) | **60.0 tok/s** | 2/7 (29%) | **22/33 (67%)** [T=3/4 E=5/5 M=8/9 H=6/15] | IFE 5/9, HE 3/10 | 69.2 tok/s | Yes |
| 2 | Apr 3 | P6 (sandbox) | 60.7 tok/s | **7/7 (100%)** | 18/33 | GSM8K 9/10, ARC 9/10, HE 10/10, IFE 8/8, HS 10/10, MMLU 53/70 | — | Yes (sandbox) |
| 3 | Apr 3-4 | P7 (sandbox fix) | 60.7 tok/s | **7/7 (100%)** | 18/33 | — | — | Yes (sandbox) |
| 4 | Apr 4 | P8a (top_p=0.95, thinking=OFF) | 60.7 tok/s | **7/7 (100%)** | 20/33 | GSM 9/10, ARC 9/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 63/80 | — | Yes |
| 5 | Apr 4 | P8b (thinking=ON, temp=0.7) | — | 6/7 | 20/33 | — | — | Yes |
| 6 | Apr 4 | P8c (thinking=ON, temp=0.6) | — | 5/7 | 22/33 | — | — | Yes |
| 7 | Apr 4 | P8d (pp=1.5, specprefill) | — | 6/7 | 20/33 | — | — | Yes |

**Key findings:**
- **22/33 (67%) was best SQL** — achieved with thinking=ON in P3 and again in P8c. Now surpassed by 35B-A3B-Reasoning-6bit (24/33).
- P3 quality 2/7 was a sandbox parsing bug — model output was fine, code couldn't execute.
- P7 sandbox fix confirmed 7/7 quality with thinking=OFF. All-rounder champion.
- **P8a top_p=0.95 raised SQL from 18/33 to 20/33** (+2) with thinking=OFF — best thinking-off SQL yet.
- **thinking=ON hurts quality** — P8b/P8c got 5-6/7 vs 7/7 thinking=OFF. REJECTED.
- **presence_penalty=1.5 made no SQL difference** — P8d still 20/33. REJECTED.
- Speed excellent: 60+ tok/s. MoE advantage.
- P6 terminal evals (GSM8K 9/10, ARC 9/10, MMLU 53/70) would be best across all models if verified.

### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit (21.37 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 2 23:28 | P2 | 10.9 tok/s | 4/7 (57%) | 20/33 (61%) [T=3/4 E=5/5 M=7/9 H=5/14] | — | Yes |
| 2 | Apr 3 14:46 | P4 (late) | 10.0 tok/s | **0/7 (0%)** | — | — | Yes |
| 3 | Apr 3 | P6 (sandbox) | 10.9 tok/s | 4/7 (57%) | 20/33 | GSM8K 3/10, ARC 1/10, HE 10/10, IFE 6/9, HS 1/10, MMLU 18/70 | Yes (sandbox) |
| 4 | Apr 3-4 | P7 (sandbox fix) | 10.9 tok/s | **7/7 (100%)** | 20/33 | — | Yes (sandbox) |
| 5 | Apr 4 | P8 (top_p=0.95) | 10.9 tok/s | 5/7 | 22/33 | — | Yes |

**Key findings:**
- SQL 20/33 was consistent with top_p=0.8. **P8 top_p=0.95 raised SQL to 22/33** (+2).
- Run 2 (P4, Profile A) quality dropped to **0/7** — complete failure. Settings were wrong.
- **P7 sandbox fix jumped quality from 4/7 to 7/7** — confirms sandbox was the issue, not model.
- **P8 quality dropped to 5/7** with top_p=0.95 — trade-off vs SQL gain. Settled at top_p=0.95 for SQL benefit.
- HumanEval 10/10 (terminal) but very weak on knowledge evals (ARC 1/10, HS 1/10).
- Speed: 10.0-10.9 tok/s — slow for 48GB system.

### Qwen3.5-27B-8bit (28 GB, Dense) — REMOVED FROM OMLX

| Run | Date | Period | Speed | Quality | SQL | JSON? |
|-----|------|--------|-------|---------|-----|-------|
| 1 | Apr 3 01:51 | P3 | 8.2 tok/s | **6/7 (86%)** | **19/33 (58%)** [T=4/4 E=4/4 M=7/8 H=4/9] | Yes |

**Key findings:**
- Best quality score: 6/7 (86%) — only `async_function` failed.
- Extremely slow: 8.2 tok/s, SQL took 2 hours.
- **Removed from oMLX** — replaced by 27B-4bit.

### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit (14.80 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3 | P6 (sandbox) | 14.9 tok/s | 6/7 (86%) | 20/33 (61%) | GSM8K 2/10, ARC 1/10, HE 10/10, IFE 5/9, HS 1/10, MMLU 18/70 | Yes (sandbox) |
| 2 | Apr 3-4 | P7 (top_p=0.95) | 14.1 tok/s | **6/7 (86%)** | **23/33 (70%)** | — | Yes (sandbox) |

**Key findings:**
- **P7 top_p=0.95 improved SQL from 20/33 to 23/33** — significant 3-point jump from settings tweak alone.
- Quality stable at 6/7 across runs.
- Speed 14.1 tok/s — 30% faster than 6-bit variant (10.9 tok/s).
- Custom settings (temp=0.7, top_p=0.95) now proven to work better than defaults.

### Qwen3.5-27B-Reasoning-v2-8bit (28 GB, Dense) — REMOVED FROM OMLX

| Run | Date | Period | Speed | Quality | SQL | JSON? |
|-----|------|--------|-------|---------|-----|-------|
| 1 | Apr 3 | P6 (sandbox) | 7.8 tok/s | 6/7 (86%) | 16/33 (48%) | Yes (sandbox) |

**Key findings:**
- JSON recovered from sandbox (Apr 4). Curly quote bug caused 11 SQL parse failures.
- **Removed from oMLX** — replaced by v2-4bit and v2-6bit.

### Qwen3.5-2B-MLX-8bit (2.60 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3 | P6 (sandbox) | 78.8 tok/s | 5/7 (71%) | 9/33 (27%) | GSM8K 6/10, ARC 10/10, HE 8/10, IFE 8/9, HS 3/10, MMLU 32/70 | Yes (sandbox) |

**Key findings:**
- JSON recovered from sandbox (Apr 4). Fastest model at 78.8 tok/s. ARC 10/10 is surprising for 2B model.

### llama-3-8b-q4_k_m (test/reference only)

| Run | Date | Speed | JSON? |
|-----|------|-------|-------|
| 1-3 | Apr 2 23:06 | 40.0-43.5 tok/s (0 gen tokens — placeholder) | Yes |

**Note:** These appear to be test/calibration runs with 0 generated tokens.

### MLX-Qwen3.5-27B-Reasoning-Distilled-v2-4bit (14.80 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3-4 | P7 | 14.9 tok/s | **7/7 (100%)** | 19/33 (58%) | — | Yes (sandbox) |

**Key findings:**
- Perfect quality 7/7 out of the gate. Settings: temp=0.6, top_p=0.95, thinking=OFF.
- SQL 19/33 — same as 9B-8bit. Solid reasoning model.
- Speed 14.9 tok/s — acceptable for a 27B dense model.
- Replaced v2-8bit (7.8 tok/s) — nearly 2x faster with same or better quality.

### MLX-Qwen3.5-27B-Reasoning-Distilled-v2-6bit (21.37 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3-4 | P7 | 10.3 tok/s | **7/7 (100%)** | 17/33 (52%) | — | Yes (sandbox) |

**Key findings:**
- Perfect quality 7/7. Settings: temp=0.6, top_p=0.95, thinking=OFF.
- SQL 17/33 — lower than 4-bit (19/33). Curly quote issue affects hard questions.
- Speed 10.3 tok/s — slow, similar to Opus-Distilled-6bit.
- 4-bit variant is strictly better: faster, higher SQL, same quality.

### MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit (27.55 GB, MoE)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3-4 | P7 | 60.3 tok/s | 6/7 (86%) | **24/33 (73%)** | — | Yes (sandbox) |

**Key findings:**
- **24/33 SQL is NEW ALL-TIME BEST** — surpassed 35B-A3B-6bit's 22/33 record.
- MoE + reasoning distillation with thinking=ON is the winning formula for SQL.
- Speed 60.3 tok/s — MoE advantage, near-identical to base 35B-A3B.
- Quality 6/7 — one task short of perfect. Settings: temp=0.6, top_p=0.95, thinking=ON.

### Qwen3.5-27B-4bit (15.70 GB, Dense)

| Run | Date | Period | Speed | Quality | SQL | Eval | JSON? |
|-----|------|--------|-------|---------|-----|------|-------|
| 1 | Apr 3-4 | P7 | 14.4 tok/s | 4/7 (57%) | 22/33 (67%) | — | Yes (sandbox) |

**Key findings:**
- Strong SQL at 22/33 — tied with 35B-A3B's JSON-verified best. Surprising for base model on defaults.
- Quality only 4/7 — indent issues causing task failures. Needs custom settings.
- Speed 14.4 tok/s — typical for 27B-4bit dense.
- Running on global defaults — custom settings (temp=0.6, top_p=0.95) should improve quality.

### Models Removed (OOM on 48GB)

| Model | Size | Issue |
|-------|------|-------|
| ~~35B-A3B-8bit~~ | 36.89 GB | 507 OOM — too large for 48GB M4 Pro |
| ~~35B-A3B-Reasoning-8bit~~ | 34.32 GB | 507 OOM — too large for 48GB M4 Pro |

---

## oMLX All-Time Stats (from stats.json, Apr 4)

Total: **4,576 requests**, 9.6M prompt tokens, 1.3M completion tokens, 7.1M cached.

| Model | Requests | Avg Gen tok/s | Notes |
|-------|:---:|:---:|---|
| gpt-oss-20b | 955 | 61.6 | Most-used |
| 9B-8bit | 894 | 25.1 | |
| 35B-A3B-6bit | 813 | 45.3 | Default model |
| Opus-Distilled-6bit | 289 | 10.3 | |
| ~~Reasoning-v2-8bit~~ | 283 | 7.5 | Removed |
| 2B-MLX-8bit | 263 | 42.9 | |
| Reasoning-v2-4bit | 151 | 12.6 | |
| 27B-4bit | 150 | 14.1 | |
| ~~27B-8bit~~ | 113 | 8.1 | Removed |
| 35B-A3B-Opus-Distilled-6bit | 105 | 57.7 | Fast MoE |
| Reasoning-v2-6bit | 103 | 8.6 | |
| Opus-Distilled-4bit | 50 | 13.7 | |
| 2B-6bit (not in lineup) | 41 | 102.7 | |

---

## Settings Versions Comparison

### settings.json (verified from API, Apr 4)

| Setting | Original (Mar) | Opt (Apr 2) | Current (API verified) | Notes |
|---------|---------------|-------------|-------------------|-------|
| cache.hot_cache | 4GB | 6GB | **11GB** (23%) | Bumped for better cache hit rates |
| cache.ssd_cache | 15GB | 15GB | **138GB** (30%) | Was 69GB, bumped again. 460 GB disk |
| memory.max_process | 40GB | 44GB | **88% (42GB)** | Percentage-based now |
| memory.max_model | — | — | **Auto (36GB)** | Auto checkbox ON in UI |
| memory_guard | OFF | OFF | **ON** | MUST be ON — Metal OOM without it |
| sampling.max_ctx | 32768 | 65536 | **65536** | Global default |
| sampling.max_tokens | 8192 | 32768 | **32768** | |
| sampling.temp | 0.7 | 0.6 | **0.6** | |
| sampling.top_p | 0.8 | 0.95 | **0.95** | |
| sampling.top_k | — | — | **20** | |
| scheduler.max_num_seqs | 4 | 2 | **2** | Higher caused instability |
| server.log_level | info | info | **warning** | v0.3.1 requires "warning" |
| claude_code.opus_model | — | — | **35B-A3B-6bit** | |
| claude_code.sonnet_model | — | — | **35B-A3B-6bit** | |
| claude_code.haiku_model | — | — | **gpt-oss-20b** | |
| default_model | 35B-A3B | Coder-30B | **35B-A3B-6bit** | is_default=true |

### SSD Cache Evolution (extracted from server logs)

| Date | Files | Size | hot_cache | max_size | Notes |
|------|-------|------|-----------|----------|-------|
| Mar 26 | 0 | 0 B | 6 GB | 15 GB | Fresh start |
| Mar 29 | 7-8 | 447-462 MB | 4 GB | 15 GB | Building up |
| Apr 2 20:51 | **190** | **15.16 GB** | 4 GB | 15 GB | **SATURATED — hit 15 GB limit** |
| Apr 3 01:20 | 251 | 15.32 GB | 10 GB | **69 GB** | Limit increased, room to grow |
| Apr 3 14:38 | (reset) | — | 11 GB | 69 GB | v0.3.1 restart, cache rebuilding |
| Apr 4 | — | — | 11 GB | **138 GB** | Bumped to 30% of 460 GB disk |

### Current Per-Model Settings (from oMLX UI, Apr 4)

| Model | temp | top_p | top_k | thinking | ctx | max_tokens | Custom? |
|-------|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Qwen3.5-2B-MLX-8bit | — | — | — | — | — | — | No (defaults) |
| Qwen3.5-9B-8bit | 0.6 | 0.95 | 20 | OFF | 65K | 16384 | Yes |
| gpt-oss-20b-MXFP4-Q8 | 1.0 | 1.0 | — | N/A | 131K | 16384 | Yes |
| Opus-Distilled-4bit | 0.7 | 0.95 | 20 | OFF | 65K | 32768 | Yes |
| Reasoning-v2-4bit | 0.6 | 0.95 | 20 | OFF | 65K | 32768 | Yes |
| Qwen3.5-27B-4bit | — | — | — | — | — | — | No (defaults) |
| Opus-Distilled-6bit | 0.7 | 0.8 | 20 | OFF | 65K | 32768 | Yes |
| Reasoning-v2-6bit | 0.6 | 0.95 | 20 | OFF | 65K | 32768 | Yes |
| 35B-A3B-Opus-Distilled-6bit | — | — | — | — | — | — | No (defaults) |
| Qwen3.5-35B-A3B-6bit | 0.7 | 0.8 | 20 | OFF | 131K | 32768 | Yes |

### oMLX Speed Benchmark Submissions (uploaded to omlx.ai)

| Date | Model | 1K PP | 1K TG | 4K PP | 4K TG |
|------|-------|:---:|:---:|:---:|:---:|
| Mar 15 14:36 | 35B-A3B 6bit | 648.8 | 62.4 | 689.0 | 59.0 |
| Mar 15 15:42 | 35B-A3B 6bit | 689.3 | 62.7 | 710.5 | 58.2 |
| Mar 15 16:31 | 35B-A3B 6bit | 696.0 | **62.5** | 716.2 | **61.2** |
| Mar 15 15:36 | Opus-Dist 4bit | 99.7 | 15.3 | 100.3 | 14.6 |
| Mar 15 15:41 | Opus-Dist 4bit | 100.5 | 15.6 | 101.5 | 14.9 |
| Mar 15 16:56 | Opus-Dist 4bit | 98.5 | 14.5 | 100.3 | 14.7 |
| Mar 15 16:12 | Opus-Dist 6bit | 96.1 | 10.8 | 97.9 | 10.3 |
| Mar 15 16:18 | Opus-Dist 6bit | 89.3 | 10.2 | 96.0 | 10.6 |
| Mar 15 17:02 | Opus-Dist 6bit | 96.0 | 10.8 | 97.5 | 10.5 |
| Mar 26 16:43 | 2B 6bit | 1,625 | 94.7 | 1,627 | 94.2 |
| Mar 26 16:45 | 35B-A3B 6bit | 651.4 | 46.6 | 683.0 | 45.6 |
| Mar 26 16:48 | 35B-A3B 6bit | 649.9 | 41.1 | 664.8 | 40.5 |
| Mar 29 14:27 | 35B-A3B 6bit | 595.8 | 61.9 | 691.9 | 58.4 |
| Mar 29 14:30 | gpt-oss-20b | 592.7 | 63.1 | 606.6 | 58.8 |
| Mar 29 14:36 | Reasoning-v2 4bit | 98.0 | 14.5 | 93.3 | 13.3 |
| Mar 29 14:41 | Opus-Dist 4bit | 96.0 | 15.2 | 97.9 | 14.9 |
| Mar 29 14:42 | 2B 6bit | 1,182 | 117.2 | 1,456 | 113.8 |
| Mar 29 19:12 | 9B 8bit | 313.8 | 25.7 | 340.2 | 25.3 |
| Mar 29 20:22 | 27B 4bit | 99.4 | 15.1 | 96.3 | 14.2 |

---

## Research Findings Summary

### From 6 research agents (Apr 3):

1. **Qwen3.5 official recommendations:**
   - Thinking mode: temp=0.6, top_p=0.95, top_k=20
   - Non-thinking mode: temp=0.7, top_p=0.8, top_k=20, presence_penalty=1.5
   - Coder-30B specific: temp=0.7, top_p=0.8, rep_penalty=1.05

2. **gpt-oss-20b:** temp=1.0, top_p=1.0 (OpenAI official). No thinking mode.

3. **SpecPrefill:** oMLX implements self-attention sparse prefill (NOT the paper's two-model approach). Helps MoE models with TTFT. Does NOT improve decode speed for dense models.

4. **TurboQuant:** Disabled in oMLX v0.3.x pending cache-merge fix. oMLX accepts the setting but overrides to False.

5. **KV Cache warning:** Qwen3.5 degrades with f16 KV cache (Unsloth finding). Use q8_0 or bf16.

6. **Claude Code attribution header:** NOT disabled — causes 90% KV cache invalidation slowdown with local models. Fix: set `CLAUDE_CODE_ATTRIBUTION_HEADER: "0"` in `~/.claude/settings.json`.

7. **Community consensus:** "Disable thinking for agentic coding" — non-thinking mode often works as well or better. But thinking ON helps for math/reasoning/SQL.

8. **Opus-Distilled models:** "People might expect these to be good coders, they are not. Just small models with fine-tuning." Best for: concise reasoning, chat, logic.

---

## Benchmark Code Fixes Applied

1. **benchmark.py** (speed): Added `reasoning_content` support in streaming token counter — fixed "No tokens generated" for thinking models.

2. **quality_bench.py** (quality): Added `reasoning_content` accumulation in `call_openai_api()` — combined with `<think>` tag wrapping so existing extractors handle it.

3. **sql_bench.py** (SQL): Added `reasoning_content` support in tool-use fallback path.

4. **eval_benchmarks.py**: No changes needed — imports `call_openai_api` from quality_bench, and all extractors already strip `<think>` tags.

5. **code_sandbox.py**: Unblocked `asyncio`, `type()`, `super` — fixed quality bench false failures (Period 6 sandbox fix).

---

## Known Benchmark Issues (still open)

| Issue | Affected | Root Cause | Status |
|-------|----------|------------|--------|
| ~~`async_function` always fails~~ | quality | ~~Sandbox blocks `import asyncio`~~ | **FIXED** |
| `list_comprehension` fails on some models | quality | AssertionError on specific test case | Open |
| ~~`type()` blocked~~ | quality | ~~Sandbox blocks `type()` call~~ | **FIXED** |
| `from __future__` SyntaxError | quality | Model prepends future imports incorrectly | Open |
| Hard SQL "No valid SELECT" | SQL | Thinking models sometimes wrap SQL in prose | Open |
| Reasoning-v2 curly quotes | SQL | Generates \u201c instead of " — 11 parse failures | Open |
| HumanEval download fails | eval | HuggingFace API intermittent 404 | Intermittent |
| MMLU us_history missing | eval | Dataset endpoint gone — MMLU out of 70, not 80 | Permanent |
| Period 6/7 JSONs missing | all | bench_all.sh runs didn't save JSON files | **Need re-run** |

---

## Recommended Next Steps (for benchmark session)

| Priority | Experiment | Rationale |
|----------|-----------|-----------|
| **1** | **Re-run all models to produce JSON files** | P7 data is terminal-only — need JSON for verification |
| 2 | Configure 27B-4bit custom settings (temp=0.6, top_p=0.95) | Currently on defaults — indent issues causing 4/7 quality |
| 3 | Test 35B-A3B with thinking=ON + sandbox fix | P3 got 22/33 SQL with thinking ON but 2/7 quality (sandbox bug) |
| 4 | Fix Reasoning-v2 curly quote issue | SQL parser chokes on curly quotes on hard questions |
| 5 | Test Opus-Distilled-6bit with thinking=ON | Never tested, reasoning distillation should benefit |
| 6 | Benchmark Gemma 4 models when available in oMLX | 31B dense + 26B-A4B MoE added to LM Studio |
| 7 | Run eval benchmarks on all P7 models | Only speed/quality/SQL done — evals missing for most |
