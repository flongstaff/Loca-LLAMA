# TODO — Master Task List (Apr 4, 2026)

> 7 active models (6-bit+ only). 4 new models downloading.
> All settings applied in UI. Benchmarks ready to run when instructed.

---

## Period 8 Proven Settings (as of Apr 4, 2026)

Two profiles — non-thinking (6 models) and thinking (1 model):

**Non-thinking profile (Unsloth coding agent):**

| Parameter | Value | Notes |
|-----------|-------|-------|
| temp | 0.7 | Unsloth instruct/coding. P8 proven. |
| top_p | 0.95 | Confirmed +2 SQL on Opus + 35B |
| top_k | 20 | Qwen official |
| pp (presence_penalty) | 0 | Tested 1.5, rejected — no improvement |
| thinking | OFF | Tested ON — hurts quality on non-reasoning models |
| SpecPrefill | ON | Draft: 2B-8bit |

**Thinking profile (35B-A3B-Reasoning-6bit only — SQL champion):**

| Parameter | Value | Notes |
|-----------|-------|-------|
| temp | 0.6 | Unsloth thinking-mode coding profile |
| top_p | 0.95 | Same as non-thinking |
| top_k | 20 | Same |
| pp (presence_penalty) | 0 | Same |
| thinking | **ON** | Reasoning distillation — thinking=ON is its strength (24/33 SQL) |
| SpecPrefill | ON | Draft: 2B-8bit |

---

## Current Model Lineup

### Active (7 models on oMLX)

| # | Model | Size | Speed | Quality | SQL | Settings Status |
|---|-------|------|------:|:---:|:---:|-----------------|
| 1 | 2B-8bit | 2.60 GB | 78.8 | 5/7 | 9/33 | Defaults (draft model) |
| 2 | 9B-8bit | 10.20 GB | 25.6 | **7/7** | 19/33 | temp=0.7, top_p=0.95, top_k=20, pp=0, thinking=OFF, SpecPrefill=ON |
| 3 | gpt-oss-20b | 11.81 GB | 66.8 | **7/7** | 19/33 | Proven optimal |
| 4 | Opus-Dist-6bit | 21.37 GB | 10.9 | **7/7** | 22/33 | temp=0.7, top_p=0.95, top_k=20, pp=0, thinking=OFF, SpecPrefill=ON |
| 5 | Reasoning-v2-6bit | 21.37 GB | 10.3 | **7/7** | 17/33 | temp=0.7, top_p=0.95, top_k=20, pp=0, thinking=OFF, SpecPrefill=ON |
| 6 | 35B-A3B-Reasoning-6bit | 27.55 GB | 60.3 | 6/7 | **24/33** | **temp=0.6, thinking=ON** (SQL champion), top_p=0.95, top_k=20, pp=0, SpecPrefill=ON |
| 7 | 35B-A3B-6bit | 28.41 GB | 60.7 | **7/7** | 20/33 | temp=0.7, top_p=0.95, top_k=20, pp=0, thinking=OFF, SpecPrefill=ON |

> SQL scores for Opus (+2) and 35B (+2) reflect Batch 1 top_p=0.95 results. 9B, Rv2, 35B-Reasoning pending re-run with final settings.

### Downloading (4 new models)

| Model | Format | Size | Status | Notes |
|-------|--------|------|--------|-------|
| gemma-4-31b-8bit | MLX | ~31.4 GB | 76% downloading | Dense, Google recommended: temp=1.0, top_k=64 |
| gemma-4-26b-a4b-8bit | MLX | ~30.2 GB | Pending | MoE (4B active), same settings as 31B |
| Qwen3.5-27B-6bit | MLX | ~21 GB | Pending | Base Qwen (not distilled), replaces deleted 27B-4bit |
| Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit | MLX | ~21.37 GB | Pending | Already have this — may be a re-download? |

---

## Pending Tasks (priority order)

### Benchmarking — Settings Optimization

#### 1. ~~Batch 1: top_p=0.95 test~~ — DONE
- **Opus-Dist-6bit**: top_p 0.8 → 0.95, thinking=OFF — +2 SQL (20→22)
- **35B-A3B-6bit**: top_p 0.8 → 0.95, thinking=OFF — +2 SQL (18→20)
- Result: confirmed improvement, top_p=0.95 locked in for all models

#### 2. ~~Batch 2: thinking=ON test~~ — DONE
- **9B-8bit**: tested thinking=ON — hurts quality, reverted OFF
- **Reasoning-v2-6bit**: tested thinking=ON — no improvement, reverted OFF
- Result: thinking=OFF for all models

#### 3. ~~Batch 3: thinking=ON on Batch 1 models~~ — DONE
- **Opus-Dist-6bit**: tested thinking=ON after top_p=0.95 — same result
- **35B-A3B-6bit**: tested thinking=ON after top_p=0.95 — same result
- Result: thinking=OFF confirmed universally

#### 4. ~~presence_penalty=1.5~~ — DONE (no improvement)
- Tested on Qwen models per Qwen official recommendation
- No SQL or quality improvement observed
- Reverted to pp=0 on all models

#### 5. ~~SpecPrefill=ON~~ — CONFIGURED
- Enabled ON with 2B draft model in UI
- Applied to all Qwen models

#### 6. ~~thinking_budget parameter~~ — SKIPPED
- Moot: thinking is OFF across all models

#### 7. Run quality + SQL on remaining models with final settings
- **9B-8bit**: needs re-run with P8 final settings (temp 0.6→0.7, pp reverted, SpecPrefill added)
- **Reasoning-v2-6bit**: needs re-run (pp reverted, SpecPrefill added)
- **35B-A3B-Reasoning-6bit**: needs re-run (pp reverted, SpecPrefill added)
- Final settings: temp=0.7, top_p=0.95, top_k=20, pp=0, thinking=OFF, SpecPrefill=ON

#### 8. ~~oMLX native perf benchmarks~~ — DONE
- All 7 models benchmarked with omlx-perf
- Results saved and documented

### New Models — Setup & Benchmark

#### 9. Benchmark Gemma 4 MLX on oMLX (when downloads complete)
- gemma-4-31b-8bit (dense, ~31 GB) — downloaded
- gemma-4-26b-a4b-8bit (MoE 4B active, ~30 GB) — pending download
- gemma-4-27b-6bit (MLX) — pending download
- Settings: temp=1.0, top_p=0.95, top_k=64, repeat_penalty=1.0 (Google official)
- Research: `docs/gemma4_settings_research.md`
- Run speed + quality + SQL for all three
- **Memory concern:** 31B at 8-bit is ~31 GB in 38.7 GB max — may be tight

#### 10. ~~Benchmark Gemma 4 GGUF on LM Studio~~ — CANCELLED (too slow)
- Tested by user — performance not acceptable
- Deleted from LM Studio

#### 11. Configure and benchmark Qwen3.5-27B-6bit (when download completes)
- Base Qwen, not distilled — different from Opus-Dist-6bit
- Settings: temp=0.7, top_p=0.95, top_k=20 (Period 8 proven profile)
- Run full benchmark suite (speed + quality + SQL)

#### 11b. Verify Opus-Dist-6bit download isn't a duplicate
- Opus-Dist-6bit already exists in the active lineup
- Check if this is a re-download or different version

### Intelligence Benchmarks

#### 12. oMLX intelligence benchmarks — IN PROGRESS (user running in UI)
- omlx-intel command on all active models
- Standardized comparison against community submissions on omlx.ai

#### 13. Run loca-llama eval benchmarks (never done on these models)
- **35B-A3B-Reasoning-6bit**: speed/quality/SQL have JSON, evals never run
- **Reasoning-v2-6bit**: evals never run

### Settings Experiments

#### 14. reasoning_effort on gpt-oss (never tested)
- Harmony format supports reasoning_effort=low/high via system prompt
- May improve SQL/eval scores
- Never tested — open experiment

#### 15. min_p parameter test
- Community reports may outperform fixed top_k
- From LM Studio presets — check if oMLX supports min_p
- Test on 9B and 35B-A3B if available

#### 16. top_k=40 for reasoning mode
- Qwen official recommends 40, we use 20
- Deferred: thinking is OFF, lower priority now

#### 17. Real-world benchmark plan — user creating
- Planned by user: real-world tasks beyond SQL/quality/eval
- Details TBD

### Infrastructure & Maintenance

#### 18. ~~Fix Reasoning-v2 curly quote SQL bug~~ — DONE
- Added `_normalize_curly_quotes()` to sql_bench.py
- Replaces " " ' ' → straight quotes before comparison

#### 19. ~~Update pi.dev model routing~~ — DONE (prior session, tasks #47-50)

#### 20. ~~Update settings_snapshot doc~~ — DONE
- Updated to Period 8 with all current UI settings
- top_p=0.95, thinking=ON/OFF changes captured

#### 21. ~~Clean up stale docs~~ — DONE
- BENCHMARK_STATUS.md: 10→7 models
- done_vs_todo.md: 4-bit sections marked removed
- settings_test_matrix.md: deleted model tests marked N/A

#### 22. Copy /tmp/claude/ results to ~/.loca-llama/results/
- All benchmark JSON files generated in sandbox need to be copied
- Required before next unified report generation

#### 23. Generate new unified HTML report
- After remaining benchmark runs complete (task #7)
- Include all new results with Period 8 settings noted

#### 24. Unsloth tool-calling profile benchmark test
- Research completed (docs/unsloth_tool_calling_research.md) — temp=0.15 for tool calling
- Actual benchmark test never run
- Test on gpt-oss (Harmony tool format) and 35B-A3B (Qwen tool format)

#### 25. Run throughput benchmarks
- Concurrent load testing never done on most models
- Run throughput.py on top 3 models (35B-A3B, gpt-oss, 9B)

### Research & Future

#### 26. Research KV cache quantization (kv4)
- 3.2x more context at zero speed cost (community data on M4 Pro 64GB)
- TurboQuant disabled in oMLX v0.3.x — check if kv4 is separate
- Would help 27B models fit longer contexts

#### 27. Test gpt-oss gs32 variant
- HF halley-ai/gpt-oss-20b-MLX-4bit-gs32 claims 80-90 tok/s
- Currently getting 66.8 tok/s with MXFP4-Q8
- Download and compare speed + quality

#### 28. Research oMLX updates
- Check for v0.3.2+ releases
- TurboQuant fix status
- New features that could help benchmarks

---

## Quick Reference

| What | Path |
|------|------|
| Status + rules | `BENCHMARK_STATUS.md` |
| Proven settings | `docs/definitive_model_settings.md` |
| What's done vs not | `docs/done_vs_todo.md` |
| Test matrix | `docs/settings_test_matrix.md` |
| Gemma 4 research | `docs/gemma4_settings_research.md` |
| Settings snapshot | `docs/settings_snapshot_period6.md` |

---

## Why 6-bit Only

**Unsloth Qwen3.5-27B measurements:**
- KL Divergence: Q4=0.0192, Q6=0.0065 → **6-bit is 66% closer to FP16**
- Tail KLD (99.9%): Q4=0.55, Q6=0.22 → far fewer extreme deviations
- Qwen models more sensitive to quantization than LLaMA
- MLX uniform quantization makes 4-bit worse than GGUF Q4_K_M
- Coding/reasoning tasks show largest practical quality gap
