# Settings Test Matrix -- Optimization Phase

> Planning document for systematic, one-variable-at-a-time settings optimization.
> Each test changes ONE setting from the proven baseline, runs all 4 benchmarks, and compares.
> Last updated: 2026-04-03.
>
> **Updated 2026-04-04 -- 4-bit models removed, 6-bit only policy.**
> All 4-bit and 8-bit 27B+ dense models have been deleted. Tests #2, #3, and #8 are not applicable.
> Opus-Distilled-6bit quality baseline corrected to 7/7 (was 4/7 before sandbox fix).

---

## Rules

1. Change **ONE setting at a time** via oMLX UI (API changes don't persist reliably)
2. Run **all 4 benchmarks** per change: speed (3 runs), quality (10 tasks), SQL (33 questions), eval (6 suites)
3. Compare against current baseline in `docs/definitive_model_settings.md`
4. Only **keep changes that improve results** without regressing other metrics
5. Document **every result** in `docs/benchmark_history.md` -- even negative results
6. Never change settings mid-benchmark
7. Unload/reload model after each settings change

---

## Test Matrix

### 1. Qwen3.5-35B-A3B-6bit -- PRIMARY MODEL

**Priority: HIGH** -- Main all-rounder, best eval scores, fast MoE inference

| Baseline | Value |
|----------|-------|
| Speed | 60.7 tok/s |
| Quality | 7/7 (100%) |
| SQL | 18/33 (thinking OFF), 22/33 (thinking ON) |
| Evals | GSM8K 9/10, ARC 9/10, HellaSwag 10/10, IFEval 8/8, HumanEval 10/10, MMLU 53/70 |
| Settings | temp=0.7, top_p=0.8, top_k=20, thinking=OFF, specprefill=ON |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| 1a | thinking ON | enable_thinking | false | true | SQL should improve (22/33 vs 18/33 historically). Quality may hold at 7/7 now that parsing is fixed. | SQL, quality |
| 1b | presence_penalty with thinking | presence_penalty | 0.0 | 1.5 | Qwen official recommends 1.5 with thinking ON. May reduce MoE routing repetition. **Requires 1a first.** | SQL, quality |
| 1c | temp 0.6 | temperature | 0.7 | 0.6 | More deterministic output, may improve eval scores. Risk: may reduce creativity on quality tasks. | Evals, quality |
| 1d | temp 0.8 | temperature | 0.7 | 0.8 | Higher diversity, may improve quality variety. Risk: may hurt eval precision. | Quality, evals |
| 1e | specprefill OFF | specprefill_enabled | true | false | Control test -- confirm specprefill helps TTFT on MoE without hurting quality. | TTFT, speed |

**Test order:** 1a -> 1b (if 1a helps) -> 1c -> 1d -> 1e

---

### ~~2. MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-8bit -- REASONING MODEL~~ -- MODEL REMOVED

> **MODEL REMOVED** (2026-04-04) -- 8-bit 27B dense model deleted as part of 4-bit/8-bit 27B+ cleanup. 6-bit only policy.
> Historical data preserved for reference only. Do not run these tests.

~~**Priority: HIGH**~~ -- N/A

| Baseline | Value |
|----------|-------|
| Speed | 7.8 tok/s |
| Quality | 6/7 (async_function was blocked by sandbox) |
| SQL | 16/33 (curly quote issue causes 11 hard failures) |
| Settings | temp=0.6, top_p=0.95, top_k=20, thinking=OFF |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| ~~2a~~ | ~~thinking ON~~ | ~~enable_thinking~~ | ~~false~~ | ~~true~~ | ~~This is a REASONING model -- it was distilled with reasoning. Thinking ON should be its natural mode. Expect quality and SQL improvement.~~ | ~~Quality, SQL~~ |
| ~~2b~~ | ~~presence_penalty with thinking~~ | ~~presence_penalty~~ | ~~0.0~~ | ~~1.5~~ | ~~Qwen official setting for thinking mode. **Requires 2a first.**~~ | ~~Quality, SQL~~ |

~~**Test order:** 2a -> 2b (if 2a helps)~~

~~**Note:** Fix curly quote SQL issue before benchmarking SQL to get accurate comparison.~~

---

### ~~3. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit -- FAST REASONING~~ -- MODEL REMOVED

> **MODEL REMOVED** (2026-04-04) -- 4-bit 27B model deleted as part of 4-bit/8-bit 27B+ cleanup. 6-bit only policy.
> Historical data preserved for reference only. Do not run these tests.

~~**Priority: HIGH**~~ -- N/A

| Baseline | Value |
|----------|-------|
| Speed | 14.9 tok/s |
| Quality | 6/7 |
| SQL | 20/33 |
| Settings | ALL DEFAULTS (no custom settings configured) |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| ~~3a~~ | ~~configure baseline~~ | ~~all settings~~ | ~~defaults~~ | ~~temp=0.7, top_p=0.8, top_k=20~~ | ~~Match 6-bit settings for fair comparison. This IS the baseline test.~~ | ~~All metrics~~ |
| ~~3b~~ | ~~thinking ON~~ | ~~enable_thinking~~ | ~~false~~ | ~~true~~ | ~~Distilled from Claude, may benefit from thinking. Compare against 3a baseline.~~ | ~~Quality, SQL~~ |
| ~~3c~~ | ~~temp 0.6~~ | ~~temperature~~ | ~~0.7~~ | ~~0.6~~ | ~~More deterministic, may improve coding and SQL.~~ | ~~SQL, evals~~ |

~~**Test order:** 3a (establish baseline first) -> 3b -> 3c~~

---

### 4. Qwen3.5-9B-8bit -- PROVEN FAST REASONING

**Priority: MEDIUM** -- Already optimal quality (7/7), strong evals

| Baseline | Value |
|----------|-------|
| Speed | 25.6 tok/s |
| Quality | 7/7 (100%) |
| SQL | not recorded separately |
| Evals | GSM8K 9/10, ARC 9/10, HellaSwag 10/10, IFEval 8/8, HumanEval 10/10, MMLU 51/70 |
| Settings | temp=0.6, top_p=0.95, top_k=20, thinking=OFF |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| 4a | thinking ON | enable_thinking | false | true | Previous test showed thinking ON caused 0% eval scores due to parsing, but parsing is now fixed. Worth retesting. | Evals, quality |
| 4b | specprefill ON | specprefill_enabled | false | true | Should improve TTFT (~490ms currently). Dense model so expect 1.2-1.3x speedup per oMLX docs. | TTFT, speed |

**Test order:** 4a -> 4b

---

### 5. gpt-oss-20b-MXFP4-Q8 -- CODING SPECIALIST

**Priority: MEDIUM** -- Already 7/7 quality, unique Harmony format

| Baseline | Value |
|----------|-------|
| Speed | 66.8 tok/s |
| Quality | 7/7 (100%) |
| SQL | not recorded separately |
| Evals | HumanEval 10/10, GSM8K 7/10, ARC/HellaSwag/MMLU weak |
| Settings | temp=1.0, top_p=1.0, top_k=0, thinking=N/A (uses Harmony) |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| 5a | reasoning_effort low | system prompt | medium (default) | low | Faster responses with less internal reasoning. May hurt GSM8K but speed up generation. | Speed, GSM8K |
| 5b | reasoning_effort high | system prompt | medium (default) | high | More chain-of-thought. Should improve GSM8K (7/10 -> higher?). May slow generation. | GSM8K, speed |
| 5c | temp 0.8 | temperature | 1.0 | 0.8 | Lower temp may improve eval consistency. **CAUTION:** previous data says "do NOT lower temp below 1.0 -- quality drops." Test anyway to verify. | Quality, evals |

**Test order:** 5a -> 5b -> 5c (5c is lowest priority, may skip if 5a/5b are conclusive)

**Critical warning:** Do NOT change top_k from 0. Proven worse with top_k=20 or top_k=40.

---

### 6. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit

**Priority: MEDIUM** -- Now the only Opus-Distilled quantization (4-bit removed)

| Baseline | Value |
|----------|-------|
| Speed | 10.9 tok/s |
| Quality | 7/7 (corrected 2026-04-04 -- was 4/7 before sandbox fix) |
| SQL | 20/33 |
| Evals | HumanEval 10/10, GSM8K 3/10, ARC 1/10 |
| Settings | temp=0.7, top_p=0.8, top_k=20, thinking=OFF |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| 6a | thinking ON | enable_thinking | false | true | Quality baseline is now 7/7 post-sandbox fix. Thinking may further improve SQL and evals since this is a reasoning distillation. | SQL, evals |
| 6b | temp 0.6 | temperature | 0.7 | 0.6 | More deterministic, may help with the weak eval scores (GSM8K 3/10, ARC 1/10). | Evals, quality |

**Test order:** 6a -> 6b

**Note:** 4-bit model (#3) has been removed. This is now the definitive Opus-Distilled variant.

---

### 7. Qwen3.5-2B-MLX-8bit -- DRAFT MODEL

**Priority: LOW** -- Speed-focused draft model, quality secondary

| Baseline | Value |
|----------|-------|
| Speed | 78.8 tok/s |
| Quality | 5/7 |
| SQL | 9/33 |
| Evals | ARC 10/10, HumanEval 8/10, GSM8K 6/10 |
| Settings | Global defaults (no custom settings) |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| 7a | temp 0.4 | temperature | default | 0.4 | More deterministic for commits/drafts. Quality may improve for structured tasks. | Quality |
| 7b | temp 0.6 | temperature | default | 0.6 | Moderate reduction in randomness. | Quality |
| 7c | temp 0.8 | temperature | default | 0.8 | More creative output. | Quality |
| 7d | thinking ON | enable_thinking | false | true | Can thinking help a 2B model? Unlikely but worth one test. May just slow it down. | Quality, speed |

**Test order:** 7b -> 7a -> 7c -> 7d (7d only if curious)

---

### ~~8. Qwen3.5-27B-8bit -- DEEP REASONING (SLOW)~~ -- MODEL REMOVED

> **MODEL REMOVED** (2026-04-04) -- 8-bit 27B dense model deleted as part of 4-bit/8-bit 27B+ cleanup. 6-bit only policy.
> Historical data preserved for reference only. Do not run these tests.

~~**Priority: LOW**~~ -- N/A

| Baseline | Value |
|----------|-------|
| Speed | 8.2 tok/s |
| Quality | not yet tested with current settings |
| Settings | temp=0.6, top_p=0.95, top_k=20, thinking=OFF (Qwen official) |

| # | Test | Change | From | To | Hypothesis | Metric to Watch |
|---|------|--------|------|----|------------|-----------------|
| ~~8a~~ | ~~thinking ON~~ | ~~enable_thinking~~ | ~~false~~ | ~~true~~ | ~~27B dense should be strong with thinking. But at 8 tok/s, practical value is limited.~~ | ~~Quality, SQL~~ |
| ~~8b~~ | ~~temp 0.4~~ | ~~temperature~~ | ~~0.6~~ | ~~0.4~~ | ~~Even more deterministic. At this speed, accuracy matters more than diversity.~~ | ~~Quality, evals~~ |

~~**Test order:** 8a -> 8b (only if model is kept after 4-bit comparison)~~

---

## Special Test: Unsloth Tool-Calling Profile

**Priority: MEDIUM** -- Separate from main optimization, for function calling / JSON output quality

| Setting | Value | Source |
|---------|-------|--------|
| temperature | 0.15 | Unsloth universal tool-calling profile |
| top_p | 1.0 | Only temperature controls sampling |
| top_k | -1 (disabled) | Maximum vocabulary access |
| min_p | 0.00 | No minimum probability filtering |
| repetition_penalty | 1.0 | Default, no penalty |

**Test on these models (in order):**

| # | Model | Why |
|---|-------|-----|
| T1 | Qwen3.5-35B-A3B-6bit | Primary model, MoE, best all-around |
| T2 | Qwen3.5-9B-8bit | Fast, proven quality, good control |
| T3 | gpt-oss-20b-MXFP4-Q8 | Coding specialist, test Harmony + tool calling |

**Benchmark:** Run quality bench (10 tasks) + a dedicated tool-calling/JSON output test if available. Compare JSON formatting reliability and function call accuracy against each model's proven baseline.

**Note:** oMLX may not support `top_k=-1` or `min_p`. Check UI options. If top_k cannot be set to -1, use top_k=0 (equivalent in some frameworks).

---

## Community-Sourced Tests (from `docs/community_benchmark_comparison.md`)

> These tests are based on settings identified from community benchmarks, official model cards,
> and other M4 Pro users. Added 2026-04-04.

### 9. presence_penalty = 1.5 (Qwen official recommendation)

**Priority: MEDIUM** -- Official Qwen setting, untested locally

| # | Model | Change | From | To | Hypothesis | Metric to Watch |
|---|-------|--------|------|----|------------|-----------------|
| 9a | 35B-A3B-6bit | presence_penalty | 0.0 | 1.5 | Qwen official recommends 1.5 for non-thinking mode. May reduce MoE routing repetition. | Quality, SQL |
| 9b | 9B-8bit | presence_penalty | 0.0 | 1.5 | Test on proven 7/7 model to see if it maintains quality. | Quality |
| 9c | Opus-Dist-6bit | presence_penalty | 0.0 | 1.5 | Quality baseline is 7/7 (corrected). May reduce repetition in evals (GSM8K, ARC still weak). | Quality, evals |

### 10. top_k = 40 for reasoning (Qwen official for reasoning mode)

**Priority: MEDIUM** -- We use 20, official says 40 for reasoning tasks

| # | Model | Change | From | To | Hypothesis | Metric to Watch |
|---|-------|--------|------|----|------------|-----------------|
| 10a | 35B-A3B-6bit | top_k | 20 | 40 | Doubles candidate pool. May improve eval diversity (GSM8K, ARC). | Evals, SQL |
| 10b | 9B-8bit | top_k | 20 | 40 | Test on proven baseline to measure impact. | Evals |

### 11. top_p = 0.95 on 35B-A3B (Unsloth coding recommendation)

**Priority: MEDIUM** -- Our 9B uses 0.95 and gets 7/7; 35B uses 0.8

| # | Model | Change | From | To | Hypothesis | Metric to Watch |
|---|-------|--------|------|----|------------|-----------------|
| 11a | 35B-A3B-6bit | top_p | 0.8 | 0.95 | Unsloth recommends 0.95 for coding. Our 9B matches this and achieves 7/7. May unlock better quality on 35B. | Quality, SQL |

### 12. min_p parameter (community alternative to top_k)

**Priority: LOW** -- Requires checking oMLX support first

| # | Model | Change | From | To | Hypothesis | Metric to Watch |
|---|-------|--------|------|----|------------|-----------------|
| 12a | 9B-8bit | min_p (add) | not set | 0.05 | Community reports min_p outperforms fixed top_k for some models. Test with top_k=0 to isolate effect. | Quality, evals |
| 12b | 35B-A3B-6bit | min_p (add) | not set | 0.05 | Same test on primary model. | Quality, SQL |

**Prerequisite:** Verify oMLX supports min_p in UI or model_settings.json.

### 13. gpt-oss-20b gs32 variant (community speed claim)

**Priority: LOW** -- Requires downloading new model variant

| # | Model | Change | From | To | Hypothesis | Metric to Watch |
|---|-------|--------|------|----|------------|-----------------|
| 13a | gpt-oss-20b | model variant | MXFP4-Q8 | MLX-4bit-gs32 (halley-ai) | Community claims 80-90 tok/s on M4 Pro vs our 69.2. Must verify quality holds. | Speed, quality |

**Source:** https://huggingface.co/halley-ai/gpt-oss-20b-MLX-4bit-gs32

---

## Execution Priority Summary

> Updated 2026-04-04 -- Removed deleted models (Tests #2, #3, #8). 7 runs eliminated.

| Priority | Model | Tests | Est. Runs |
|----------|-------|-------|-----------|
| **HIGH** | 35B-A3B-6bit | 1a-1e | 5 |
| ~~**HIGH**~~ | ~~Reasoning-v2-8bit~~ | ~~2a-2b~~ | ~~REMOVED~~ |
| ~~**HIGH**~~ | ~~Opus-Distilled-4bit~~ | ~~3a-3c~~ | ~~REMOVED~~ |
| **MEDIUM** | 9B-8bit | 4a-4b | 2 |
| **MEDIUM** | gpt-oss-20b | 5a-5c | 3 |
| **MEDIUM** | Opus-Distilled-6bit | 6a-6b | 2 |
| **MEDIUM** | Tool-calling profile | T1-T3 | 3 |
| **LOW** | 2B-8bit | 7a-7d | 4 |
| ~~**LOW**~~ | ~~27B-8bit~~ | ~~8a-8b~~ | ~~REMOVED~~ |
| **MEDIUM** | presence_penalty=1.5 (community) | 9a-9c | 3 |
| **MEDIUM** | top_k=40 reasoning (community) | 10a-10b | 2 |
| **MEDIUM** | top_p=0.95 on 35B (community) | 11a | 1 |
| **LOW** | min_p parameter (community) | 12a-12b | 2 |
| **LOW** | gpt-oss gs32 variant (community) | 13a | 1 |
| | **Total (active)** | | **28 test runs** |

Each run = 4 benchmarks (speed, quality, SQL, eval) = ~15-20 min per run.
Estimated total: ~7-9.5 hours of benchmarking (reduced from ~8.5-11.5h after removing deleted models).

---

## Decision Criteria

For each test, a change is **accepted** if it meets ALL of:

1. **No quality regression** -- quality score must be >= baseline
2. **No significant speed regression** -- speed must be within 5% of baseline (thinking ON exempted from speed comparison)
3. **Net positive** -- at least one metric improves meaningfully (e.g., +2 SQL, +1 eval point, or +5% speed)

A change is **rejected** if:
- Quality drops by any amount
- Speed drops >10% without offsetting quality gain
- Results are within noise (< 1 point difference across metrics)

---

## Pre-Flight Checklist

Before starting the optimization phase:

- [ ] All models loaded and verified in oMLX
- [ ] `prefill_memory_guard: true` confirmed ON
- [ ] Sandbox parsing fix verified (quality_bench scores correctly)
- [ ] Curly quote SQL fix applied (for Reasoning-v2 model)
- [ ] `bench_all.sh` updated with correct model list
- [ ] Fresh baseline run for any model not benchmarked since parsing fix
- [ ] `docs/benchmark_history.md` up to date with all prior results
