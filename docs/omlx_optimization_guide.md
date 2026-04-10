# oMLX Optimization Guide — M4 Pro 48GB

> Hardware: Apple M4 Pro · 12-core GPU · 48GB Unified Memory · 273 GB/s bandwidth
> oMLX version: v0.3.1
> Last updated: 2026-04-03 (synced with benchmark_history.md & definitive_model_settings.md)

---

## Table of Contents

1. [Hardware Fundamentals](#1-hardware-fundamentals)
2. [Server Settings Reference](#2-server-settings-reference)
3. [Model Settings Reference](#3-model-settings-reference)
4. [Quantization Guide](#4-quantization-guide)
5. [Sampling Parameters by Task](#5-sampling-parameters-by-task)
6. [Model Roster & Roles](#6-model-roster--roles)
7. [KV Cache & Memory Management](#7-kv-cache--memory-management)
8. [SpecPrefill](#8-specprefill)
9. [TurboQuant KV Cache](#9-turboquant-kv-cache)
10. [Fine-Tuning Options](#10-fine-tuning-options)
11. [Benchmark Campaign Plan](#11-benchmark-campaign-plan)
12. [Current Settings Audit](#12-current-settings-audit)
13. [Tools & Resources](#13-tools--resources)
14. [Sources](#14-sources)

---

## 1. Hardware Fundamentals

### Your M4 Pro Specs

| Component | Value |
|-----------|-------|
| CPU | M4 Pro |
| GPU Cores | 12 |
| Unified Memory | 48 GB |
| Memory Bandwidth | 273 GB/s |
| Neural Engine | 16-core |

### Why Bandwidth is Everything

LLM token generation is **memory-bandwidth-bound**, not compute-bound. Every generated
token requires reading the active model weights from memory. The formula:

```
max_tok/s ≈ bandwidth / (active_params × bytes_per_param)
```

For Qwen3.5-35B-A3B (MoE, ~3B active params, 6-bit = 0.75 bytes/param):
```
273 GB/s / (3B × 0.75) ≈ 121 tok/s theoretical ceiling
```

Your measured 62 tok/s = **51% bandwidth utilization** — typical for real-world with KV
cache reads, overhead, and system contention.

### Memory Budget

| Component | Allocation | Notes |
|-----------|-----------|-------|
| macOS + system | 4-8 GB | Varies with background apps |
| max_process_memory | 44 GB | Your current setting |
| Largest model (35B-A3B 6-bit) | ~22 GB | Weight memory |
| Hot cache | 6 GB | Current (could be higher) |
| KV cache (runtime) | 0.5-5 GB | Scales with context length |
| Headroom | ~11-16 GB | Available for ops |

---

## 2. Server Settings Reference

**File:** `~/.omlx/settings.json`

### Scheduler

| Setting | Description | Recommended | Notes |
|---------|-------------|-------------|-------|
| `max_num_seqs` | Max concurrent sequences | **2** | Higher values caused instability (proven). Keep at 2. |
| `completion_batch_size` | Tokens decoded per step across all seqs | **8** | Proven stable. 16 not yet tested. |

### Memory

| Setting | Description | Recommended | Notes |
|---------|-------------|-------------|-------|
| `max_process_memory` | Hard limit for oMLX process | **44 GB** | Proven stable at 92% of 48 GB |
| `prefill_memory_guard` | Prevents OOM during prefill | **true** | **MUST be ON** — OFF caused Metal OOM crashes |

### Cache

| Setting | Description | Recommended | Notes |
|---------|-------------|-------------|-------|
| `cache.enabled` | Enable SSD KV cache | **true** | Killer feature — drops TTFT from 30-90s to 1-3s on repeated contexts |
| `ssd_cache_max_size` | Persistent KV cache on disk | **69 GB** | User preference. Increased from 15 GB in Period 5 for better cache performance |
| `hot_cache_max_size` | In-memory KV cache | **11 GB** | Increased from 6 GB in Period 5. Improved 27B model cache rates from 0% |
| `initial_cache_blocks` | Pre-allocated cache blocks | **512** | oMLX dynamically allocates more as needed |

### Sampling (Global Defaults)

| Setting | Description | Recommended | Notes |
|---------|-------------|-------------|-------|
| `max_context_window` | Maximum input tokens | **131072** | Qwen3.5 max. Qwen3.5 supports up to 262K via YaRN |
| `max_tokens` | Maximum output tokens | **32768** | Adequate for most tasks. Thinking mode may need 81920 |
| `temperature` | Randomness | **0.6** | Good default. Per-model overrides recommended |
| `top_p` | Nucleus sampling | **0.95** | Official Qwen recommendation |
| `top_k` | Top-K sampling | **20** | Official Qwen recommendation |
| `repetition_penalty` | Anti-repetition | **1.0** | Default; override per-model (1.05 for code) |

### Claude Code Integration

| Setting | Description | Current | Notes |
|---------|-------------|---------|-------|
| `opus_model` | Primary reasoning model | Qwen3.5-35B-A3B-6bit | Correct choice |
| `sonnet_model` | Code generation model | Qwen3.5-35B-A3B-6bit | **Should be a coder model** |
| `haiku_model` | Fast/cheap model | gpt-oss-20b-MXFP4-Q8 | Correct choice |

---

## 3. Model Settings Reference

**File:** `~/.omlx/model_settings.json`

### Per-Model Settings Schema

```json
{
  "model_name": {
    "max_context_window": 131072,    // Input context limit
    "max_tokens": 32768,             // Output token limit
    "temperature": 0.7,              // Sampling temperature
    "top_p": 0.95,                   // Nucleus sampling
    "top_k": 20,                     // Top-K sampling
    "repetition_penalty": 1.0,       // Anti-repetition (1.0 = off)
    "presence_penalty": 0.0,         // Diversity (0.0 = off)
    "force_sampling": false,         // Force non-greedy
    "chat_template_kwargs": {
      "enable_thinking": false       // Thinking/reasoning tokens
    },
    "forced_ct_kwargs": ["enable_thinking"],
    "thinking_budget_enabled": false, // Token budget for thinking
    "turboquant_kv_enabled": false,   // KV cache compression
    "turboquant_kv_bits": 4,          // KV quant bits (3 or 4)
    "specprefill_enabled": false,     // Sparse prefill optimization
    "specprefill_keep_pct": 0.2,      // Token retention ratio
    "is_pinned": false,               // Prevent LRU eviction
    "is_default": false               // Default model flag
  }
}
```

---

## 4. Quantization Guide

### Quantization Levels Compared

| Quant | Bits/Weight | Memory (35B) | Speed vs Q8 | Quality Loss | Best For |
|-------|------------|-------------|-------------|-------------|----------|
| Q8 (8-bit) | 8.0 | ~38 GB | Baseline | <1% | Models <20B on 48GB |
| Q6 (6-bit) | 6.0 | ~30 GB | +10-15% | ~1% | **Sweet spot for 20-35B** |
| Q4 (4-bit) | 4.0 | ~22 GB | +30-40% | 2-5% | 35B+ dense models |
| MXFP4 | 4.25 | ~23 GB | ~Q4 | Better than Q4 | Native gpt-oss format |
| oQ4 | ~4.6 | ~20 GB | +25-35% | **1-2%** | Best quality/size (oMLX) |
| oQ6 | ~6.5 | ~28 GB | +5-10% | <1% | Near-lossless (oMLX) |

### oQ vs Standard Quantization (oMLX's Sensitivity-Driven)

oMLX's `oQ` system quantizes layers at different bit rates based on sensitivity analysis.
Dramatically outperforms uniform quantization, especially at extreme compression:

| Benchmark | oQ 2-bit | Standard 2-bit | oQ 3-bit | Standard 3-bit |
|-----------|---------|---------------|---------|---------------|
| MMLU | **64%** | 14% | **85%** | 76% |
| HumanEval | **78%** | 0% | **87%** | 85% |
| TruthfulQA | **80%** | 17% | **87%** | 82% |

### MXFP4 Findings (Unsloth Research)

- MXFP4 causes **unusually high KL Divergence** on attention gates, queries, SSM layers
- Q4_K (4.5 bits/weight) delivers **better quality** than MXFP4 (4.25 bits/weight)
- Unsloth is **retiring MXFP4** from their mixed-quant profiles
- Exception: gpt-oss-20b was **trained in MXFP4** — this is its native format, keep it

### Tensor Sensitivity (What to Quantize Aggressively vs Preserve)

| Layer Type | Sensitivity | Safe Min Bits | Notes |
|-----------|------------|--------------|-------|
| `ffn_up_exps` (MoE experts) | Low | 3-bit | Activate rarely per token |
| `ffn_gate_exps` (MoE gates) | Low | 3-bit | Same as above |
| `ffn_down_exps` | Medium | 3-4 bit | Slightly more sensitive |
| `attn_q`, `attn_k`, `attn_v` | **High** | 6-8 bit | Every token uses these |
| `attn_gate` | **High** | 6-8 bit | Especially in hybrid architectures |
| `ssm_out` | **Very High** | 8-bit+ | Dramatically increases KLD if compressed |

### Your Models — Quantization Assessment

| Model | Current Quant | Verdict | Notes |
|-------|--------------|---------|-------|
| Qwen3.5-35B-A3B | 6-bit | **Optimal** | Sweet spot at ~30 GB |
| gpt-oss-20b | MXFP4-Q8 | **Optimal** | Native training format |
| Qwen3.5-9B | 8-bit | **Optimal** | 9 GB, plenty of room |
| Qwen3.5-27B | 8-bit | Acceptable | 30 GB — fits but tight. 4-bit version also available |
| Qwen3.5-2B | 6-bit | **Optimal** | Tiny at 1.5 GB |

---

## 5. Sampling Parameters by Task

### Official Qwen3.5 Recommendations

| Task | Temperature | top_p | top_k | presence_penalty | rep_penalty | Thinking |
|------|-----------|-------|-------|-----------------|------------|---------|
| **Thinking/reasoning** | 1.0 | 0.95 | 20 | 1.5 | 1.0 | **ON** |
| **Precise coding** | 0.6 | 0.95 | 20 | 0.0 | 1.05 | OFF |
| **General chat** | 0.7 | 0.8 | 20 | 0.0 | 1.0 | OFF |
| **Creative writing** | 0.9 | 0.95 | 50 | 1.5 | 1.1 | OFF |
| **Commit messages** | 0.3 | 0.9 | 10 | 0.0 | 1.0 | OFF |

### gpt-oss-20b Official Recommendations (OpenAI)

| Parameter | Value | Notes |
|-----------|-------|-------|
| temperature | **1.0** | Official recommendation. Some prefer 0.8 for consistency |
| top_p | **1.0** | Use full distribution |
| top_k | **0 (disabled)** | HuggingFace default of 50 **hurts quality** |
| min_p | 0.05 | Alternative to top_k filtering |
| Reasoning | Via system prompt | `"Reasoning: high"` / `"medium"` / `"low"` |

### Critical Quality Rules

1. **Never use greedy decoding (temp=0) with thinking mode** — destroys reasoning quality
2. **Strip `<think>...</think>` from conversation history** — wastes tokens, confuses model
3. **Disable top_k on gpt-oss** — default top_k=50 degrades output
4. **presence_penalty=1.5 for thinking mode** — reduces repetition loops
5. **Keep presence_penalty < 2.0** — higher values cause language mixing artifacts

---

## 6. Model Roster & Roles

### Actual Model Lineup (Apr 3, Period 5)

| # | Model | Size | Type | tok/s | Role |
|---|-------|------|------|-------|------|
| 1 | Qwen3.5-2B-MLX-8bit | 2.5 GB | Dense | 103 | Draft, commits |
| 2 | Qwen3.5-9B-8bit | 9.7 GB | Dense | 26 | Fast reasoning, backup |
| 3 | gpt-oss-20b-MXFP4-Q8 | 11 GB | Dense | 67 | Fast coding, tool-calling |
| 4 | Qwen3.5-27B-Opus-Distilled-6bit | 20 GB | Dense | 11 | Reasoning |
| 5 | Qwen3.5-35B-A3B-6bit | 27 GB | MoE | 60 | Primary all-rounder |

**Removed:** Qwen3-Coder-30B-A3B (incomplete download), Qwen3.5-27B-8bit (8 tok/s impractical)
**Downloading:** Opus-Distilled-4bit, Reasoning-v2-4bit, 27B-4bit

### Benchmark Scores (Your Primary Models)

**Qwen3.5-35B-A3B:**

| Benchmark | Score |
|-----------|-------|
| MMLU-Pro | 85.3 |
| MMLU-Redux | 93.3 |
| GPQA Diamond | 84.2 |
| IFEval | 91.9 |
| SWE-bench Verified | 69.2 |
| LiveCodeBench v6 | 74.6 |

**gpt-oss-20b (at native MXFP4):**

| Benchmark | Score |
|-----------|-------|
| GPQA Diamond | 67.1 |
| AIME 2024 | 96.0 |
| AIME 2025 | 98.7 |

**Qwen3.5-9B:**

| Benchmark | Score |
|-----------|-------|
| MMLU-Pro | 82.5 |
| GPQA Diamond | 81.7 |

---

## 7. KV Cache & Memory Management

### KV Cache Scaling

KV cache grows linearly with context length. With GQA (Grouped Query Attention) models
like Qwen3.5:

| Context Length | FP16 KV Cache | kv4 (4-bit) | kv3 (TurboQuant) |
|---------------|---------------|-------------|-------------------|
| 8K | ~180 MB | ~56 MB | ~36 MB |
| 32K | ~735 MB | ~195 MB | ~140 MB |
| 64K | ~1.4 GB | ~327 MB | ~240 MB |
| 128K | ~2.7 GB | ~589 MB | ~430 MB |

### Memory Planning for 48 GB

With Qwen3.5-35B-A3B loaded (~22 GB) + 6 GB hot cache + 4 GB system:

| Context Length | KV Cache (kv4) | Total Used | Headroom |
|---------------|---------------|------------|----------|
| 32K | 195 MB | ~32 GB | **16 GB** |
| 64K | 327 MB | ~32.3 GB | **15.7 GB** |
| 128K | 589 MB | ~32.6 GB | **15.4 GB** |

You have **ample memory** for 128K context even without TurboQuant. TurboQuant becomes
critical if you want to co-load multiple models or push to 256K+ context.

### SSD Cache Strategy

oMLX's SSD cache persists KV blocks across requests — a **killer feature** for coding
agents that send similar system prompts repeatedly:

- First request with a system prompt: full prefill (30-90s at 128K)
- Subsequent requests with same prefix: **1-3s TTFT** (loaded from SSD)
- 15 GB stores KV blocks for several long coding sessions
- Bump to 20-25 GB if working across many different codebases

### Model Co-Loading

Only one large model loads at a time due to LRU eviction. Model switch latency:

| Model | Load Time (cold) | Notes |
|-------|-----------------|-------|
| 35B-A3B 6-bit (22 GB) | ~8-15s | Use `is_pinned: true` to prevent eviction |
| gpt-oss-20b (12 GB) | ~4-8s | Fast load, small footprint |
| 9B 8-bit (9 GB) | ~3-5s | Fastest load |

---

## 8. SpecPrefill

### What It Does

SpecPrefill is an **attention-based sparse prefill** that reduces prefill compute by
skipping low-attention tokens. It estimates which tokens are locally important, then only
processes those through the full model.

- System prompt tokens are **protected** from dropping (preserves instruction following)
- Up to **7x TTFT improvement** on large contexts (ICML 2025 paper)
- Most impactful on prompts **8K+ tokens**

### Configuration

```json
{
  "specprefill_enabled": true,
  "specprefill_keep_pct": 0.2    // Keep 20% of tokens (80% sparse)
}
```

### Which Models Benefit

**Important:** oMLX implements self-attention sparse prefill (NOT the paper's two-model
approach). It helps MoE models with TTFT but does NOT improve decode speed for dense models.

| Model | SpecPrefill | Notes |
|-------|------------|-------|
| Qwen3.5-35B-A3B (MoE) | **Yes** | Primary beneficiary. Was ON in Period 3, regressed to OFF in Period 5 |
| Qwen3.5-35B-A3B-Reasoning (MoE) | **Yes** | Currently ON |
| Qwen3.5-9B (dense) | Maybe | Dense model — less impactful |
| Qwen3.5-2B (dense) | No | Already blazing fast |
| gpt-oss-20b (dense) | **No** | Not a Qwen model |
| Qwen3.5-27B (dense) | Maybe | Dense, but long prefills make it worth testing |

### Known Issues

- v0.3.0 had a bug where `specprefill_threshold` didn't propagate from model_settings to
  scheduler — **fixed in v0.3.1**
- Upgrade to v0.3.1 before relying on SpecPrefill configuration

---

## 9. TurboQuant KV Cache

### What It Does

Codebook-quantized KV cache compression. Compresses key-value states to 3-bit or 4-bit
during decode:

1. Prefill runs at **full FP16 speed** (no quality loss during prompt processing)
2. At first decode token, KV cache is quantized
3. A fused 2-pass Flash Attention Metal kernel reads directly from packed indices
4. System uses random orthogonal rotation + Beta distribution codebook

### Performance Impact

**Qwen3.5-35B-A3B:**

| Metric | Without TurboQuant | With TurboQuant 4-bit | Impact |
|--------|-------------------|----------------------|--------|
| Prefill speed | 100% | 95% | -5% |
| Decode speed | 100% | 87% | **-13%** |
| KV at 128K | 2.7 GB | 0.6 GB | **-79%** |

**Qwen3.5-27B:**

| Metric | Without | With 4-bit | Impact |
|--------|---------|-----------|--------|
| Prefill | 100% | 97% | -3% |
| Decode | 100% | 95% | -5% |

### When to Enable

- **Enable** when pushing 64K+ context on 35B+ models
- **Enable** when you want to co-load models
- **Skip** on gpt-oss-20b (12 GB footprint, ample memory headroom)
- **Skip** on 2B/9B models (small KV cache anyway)

### Configuration

```json
{
  "turboquant_kv_enabled": true,
  "turboquant_kv_bits": 4          // 3 = more compression, slightly more quality loss
}
```

### Status: NON-FUNCTIONAL in oMLX v0.3.x

TurboQuant is **disabled in oMLX v0.3.x** pending a cache-merge prefill path fix.
oMLX accepts the `turboquant_kv_enabled: true` setting but **overrides it to False**
at runtime. This was confirmed through benchmarking — enabling the setting produces
no change in behavior or memory usage.

Watch for a future oMLX release that re-enables this feature.

---

## 10. Fine-Tuning Options

### Unsloth MoE Fine-Tuning

The most viable path for optimizing model quality on your hardware:

| Method | VRAM Needed | Speed | Quality Impact |
|--------|------------|-------|---------------|
| gpt-oss-20b BF16 LoRA | **12.8 GB** | 7x faster | Custom task-tuned |
| Qwen3-30B-A3B QLoRA | Not supported (BnB) | — | — |
| Qwen3.5-9B QLoRA | ~6 GB | Fast | Good for specific tasks |

**Key LoRA settings:**
- Rank = Alpha (or Alpha ≥ 2× Rank)
- Target ALL layers: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
- Use `rsLoRA` for rank-stabilized scaling
- Weight decay: 0.01–0.1
- **4-bit QLoRA for MoE is NOT recommended** (BitsAndBytes doesn't support it)

### QAT (Quantization-Aware Training)

Recovers up to **70% of lost accuracy** from quantization:
- 1-3% benchmark improvement on GPQA, MMLU Pro
- Can be combined with LoRA
- Available via Unsloth (NVIDIA GPUs only for now; MLX "coming soon")

---

## 11. Benchmark Campaign Plan

### Using loca-llama's Benchmark Suite

Your project has a comprehensive benchmark toolkit:

| Benchmark | What It Tests | Key Metrics |
|-----------|--------------|-------------|
| `benchmark.py` | Speed/throughput | tok/s, TTFT, P50/P90/P99 |
| `quality_bench.py` | 10 coding/reasoning tasks | pass_rate, execution_score |
| `eval_benchmarks.py` | MMLU, HumanEval, GSM8K, ARC, HellaSwag, IFEval | accuracy per eval |
| `sql_bench.py` | 25 SQL questions, 4 difficulty tiers | score by difficulty |
| `throughput.py` | Concurrent load testing | throughput_tps, latency P50/P90/P99 |
| `unified_report.py` | Weighted composite | Speed 20%, Quality 20%, Eval 25%, SQL 20%, Throughput 15% |

### Optimization tools:
- `gpu_optimizer.py` — calculates optimal GPU layers, compares quantizations
- `batch_optimizer.py` — grid search over batch × context combinations

### Campaign Phases

**Phase 1: Baseline** — Run all benchmarks with current settings
```bash
python -m loca_llama.benchmark --model <each_model>
python -m loca_llama.quality_bench --model <each_model>
python -m loca_llama.sql_bench --model <each_model>
python -m loca_llama.eval_benchmarks --model <each_model>
```

**Phase 2: Profile A (Coding Agent)** — thinking=OFF, temp=0.6, top_p=0.95
- Focus: quality_bench, sql_bench, HumanEval

**Phase 3: Profile B (Reasoning)** — thinking=ON, temp=1.0, presence_penalty=1.5
- Focus: quality_bench reasoning tasks, GSM8K, MMLU

**Phase 4: Server Tuning** — Test batch_size, cache sizes, TurboQuant impact

**Phase 5: Settings Matrix** — Produce model × task → optimal config mapping

---

## 12. Current Settings Audit (Synced Apr 3, Period 5)

> This section reflects the ACTUAL live config as of Period 5 (Apr 3 14:54+).
> For benchmark data backing these decisions, see `benchmark_history.md`.
> For per-model proven settings, see `definitive_model_settings.md`.

### Server Settings (`settings.json`) — Post Period 5

| Setting | Current | Optimal | Status | Notes |
|---------|---------|---------|--------|-------|
| `max_num_seqs` | **2** | 2 | OK | Higher values caused instability |
| `completion_batch_size` | **8** | 8 | OK | Proven stable |
| `max_process_memory` | **44 GB** | 44 GB | OK | 92% of 48 GB |
| `hot_cache_max_size` | **11 GB** | 11 GB | OK | Increased from 6 GB in Period 5 |
| `ssd_cache_max_size` | **69 GB** | 69 GB | OK | Increased from 15 GB in Period 5 |
| `initial_cache_blocks` | **512** | 512 | OK | |
| `prefill_memory_guard` | **true** | true | OK | **MUST be ON** — prevents Metal OOM crashes |
| `log_level` | **"warning"** | "warning" | OK | v0.3.1 requires "warning" not "warn" |
| oMLX version | **v0.3.1** | v0.3.1 | OK | Upgraded in Period 5 |

### Claude Code Integration

| Setting | Current | Ideal | Status | Notes |
|---------|---------|-------|--------|-------|
| `opus_model` | Qwen3.5-35B-A3B-6bit | Qwen3.5-35B-A3B-6bit | OK | |
| `sonnet_model` | Qwen3.5-35B-A3B-6bit | Coder-30B-A3B (if available) | **NOTE** | Coder-30B removed (incomplete download, 1/7 shards). Using 35B as fallback. |
| `haiku_model` | gpt-oss-20b-MXFP4-Q8 | gpt-oss-20b-MXFP4-Q8 | OK | |

### Per-Model Settings — Current vs Proven Best

##### Qwen3.5-35B-A3B-6bit (Default/Primary)

| Setting | Current | Proven Best | Status | Notes |
|---------|---------|-------------|--------|-------|
| `temperature` | **0.7** | **0.6** (with thinking ON) | **TESTING** | Profile A (temp=0.7, thinking OFF) — not yet proven better |
| `top_p` | **0.8** | **0.95** | **TESTING** | Profile A value. Best results came from 0.95 |
| `enable_thinking` | **false** | **true** | **TESTING** | OFF for Profile A. Best SQL (22/33) was with thinking ON |
| `thinking_budget_enabled` | **false** | **true** | **TESTING** | Should match thinking mode |
| `specprefill_enabled` | **false** | **true** | **REGRESSED** | Was ON in Period 3, now OFF. Should re-enable |
| `turboquant_kv_enabled` | **false** | false | OK | TurboQuant disabled in oMLX v0.3.x (pending fix) |
| `is_pinned` | **false** | Consider true | OPTIONAL | Most-used model (578 requests) |

**Decision needed:** 35B-A3B Profile A (thinking OFF) crashed before completing benchmarks. Need fresh run to compare vs Period 3 results (thinking ON, SQL 22/33).

##### gpt-oss-20b-MXFP4-Q8 (Haiku)

| Setting | Current | Proven Best | Status | Notes |
|---------|---------|-------------|--------|-------|
| `temperature` | **1.0** | **1.0** | OK | **Fixed** — restored to OpenAI official |
| `top_p` | **1.0** | **1.0** | OK | **Fixed** |
| `top_k` | **None/0** | **0** | OK | **Fixed** — no top_k (hurts quality) |
| `specprefill_enabled` | **false** | false | OK | Not a Qwen model |

**Benchmark-backed:** Quality 6/7 at temp=1.0 vs 4/7 at temp=0.7. GSM8K 8/10 consistent.

##### Qwen3.5-9B-8bit (Backup)

| Setting | Current | Proven Best | Status | Notes |
|---------|---------|-------------|--------|-------|
| `temperature` | **0.6** | **0.6** | OK | Proven: 7/7 quality, 9/10 GSM8K |
| `top_p` | **0.95** | **0.95** | OK | |
| `enable_thinking` | **false** | **false** | OK | Thinking ON killed scores (parsing + quality both worse) |
| `specprefill_enabled` | **false** | false | OK | Dense model, SpecPrefill less impactful here |

**Benchmark-backed:** Run 1 settings (original defaults) outperformed all other configs.

##### Qwen3.5-27B-8bit

| Setting | Current | Proven Best | Status | Notes |
|---------|---------|-------------|--------|-------|
| `temperature` | **0.6** | **0.6** | OK | Quality 6/7 |
| `thinking` | **true** | **true** | OK | Best quality with thinking ON |
| `ctx` | **32768** | **65536** | **LOW** | Reduced from 65K due to memory pressure, but could work with hot_cache=11GB now |

**Note:** 8 tok/s makes this impractical for benchmarking. Marked for removal in favor of 4-bit variants.

##### Qwen3.5-27B-Claude-Opus-Distilled-6bit

| Setting | Current | Status | Notes |
|---------|---------|--------|-------|
| `thinking` | **true** | **NEW** | Changed to ON in Period 5 (first test with thinking) |
| `temp=0.7, top_p=0.8` | Period 5 | TESTING | Only tested with thinking OFF previously (SQL 20/33) |

##### MLX-Qwen3.5-27B-Claude-Opus-Reasoning-Distilled-v2-8bit

| Setting | Current | Status | Notes |
|---------|---------|--------|-------|
| `thinking` | **true** | OK | Reasoning model — thinking ON is correct |
| `specprefill` | **false** | Could enable | Would help with long reasoning prefills |

##### MLX-Qwen3.5-35B-A3B-Claude-Opus-Reasoning-Distilled-8bit

| Setting | Current | Status | Notes |
|---------|---------|--------|-------|
| `specprefill` | **true** | OK | MoE model, correct |
| `thinking_budget` | **true** | OK | Only model with budget enabled |
| `ctx` | **32768** | Could increase | MoE model handles longer context well |

### Models Being Downloaded

| Model | Status | Expected tok/s |
|-------|--------|---------------|
| Qwen3.5-27B-Opus-Distilled-4bit | Downloading | ~13.4 (30% faster than 6-bit) |
| MLX-Reasoning-Distilled-v2-4bit | **FAILED** (no weights found) | ~15 |
| Qwen3.5-27B-4bit | Pending | ~13.6 |

### Removed Models

| Model | Reason |
|-------|--------|
| Qwen3-Coder-30B-A3B-8bit | Incomplete download (1/7 shards) |
| Qwen3.5-27B-8bit | 8 tok/s impractical (replacing with 4-bit) |

### Key Research Findings (proven by benchmarks)

1. **TurboQuant is non-functional in oMLX v0.3.x** — accepts the setting but overrides to False
2. **SpecPrefill is self-attention sparse prefill** in oMLX (NOT the two-model paper approach)
3. **Thinking mode requires parsing fix** — without it, all eval scores = 0% (output goes to `reasoning_content`)
4. **gpt-oss MUST use temp=1.0, top_p=1.0, top_k=0** — proven by benchmarks, backed by OpenAI
5. **9B's best settings are the original defaults** — temp=0.6, top_p=0.95, thinking OFF
6. **Opus-Distilled models are NOT good coders** — best for concise reasoning, chat, logic
7. **Claude Code attribution header** causes 90% KV cache invalidation — disabled in ~/.claude-local/
8. **Memory guard MUST be ON** — OFF caused Metal OOM crashes in Period 4
9. **API setting changes don't persist reliably** — always use UI

---

## 13. Tools & Resources

### MLX Ecosystem

| Tool | Purpose | URL |
|------|---------|-----|
| mlx-lm | Quantize & convert models | github.com/ml-explore/mlx-lm |
| mlx-community | 2000+ pre-converted models | huggingface.co/mlx-community |
| mlx-benchmark | Op-level Apple Silicon benchmarks | github.com/TristanBilot/mlx-benchmark |
| turboquant-thor | M4 Pro-specific KV cache compression | github.com/Gull-Stack/turboquant-thor |
| Rapid-MLX | 4.2x faster than Ollama, prompt caching | github.com/raullenchai/Rapid-MLX |
| mlx-speculative-server | Speculative decoding server | github.com/vishnualpha/mlx-speculative-server |

### Fine-Tuning

| Tool | Purpose | URL |
|------|---------|-----|
| Unsloth | MoE LoRA fine-tuning (12.8 GB for gpt-oss-20b) | unsloth.ai |
| mlx-tune | Mac-native fine-tuning (SFT, DPO, GRPO) | github.com/ARahim3/mlx-tune |
| TransformerLab | GUI for training + evaluation | github.com/transformerlab/transformerlab-app |

### Benchmarking

| Tool | Purpose |
|------|---------|
| loca-llama benchmark suite | Speed, quality, eval, SQL, throughput |
| oMLX built-in benchmarks | MMLU, HumanEval, GSM8K, ARC, HellaSwag, etc. |
| anubis-oss | Apple Silicon-specific LLM testing |

---

## 14. Sources

### oMLX
- [oMLX GitHub Repository](https://github.com/jundot/omlx)
- [oMLX Releases](https://github.com/jundot/omlx/releases)
- [oMLX oQ Quantization Docs](https://github.com/jundot/omlx/blob/main/docs/oQ_Quantization.md)
- [oMLX Official Site](https://omlx.ai/)

### MLX Framework
- [Apple MLX Research — Exploring LLMs on M5](https://machinelearning.apple.com/research/exploring-llms-mlx-m5)
- [WWDC 2025: Explore LLM on Apple Silicon](https://developer.apple.com/videos/play/wwdc2025/298/)
- [MLX KV Cache Benchmarks](https://github.com/ml-explore/mlx/discussions/3134)
- [MLX: Next Inference Engine for Apple Silicon](https://yage.ai/share/mlx-apple-silicon-en-20260331.html)
- [2026 Mac Inference Benchmark](https://macgpu.com/en/blog/2026-mac-inference-framework-vllm-mlx-ollama-llamacpp-benchmark.html)
- [Ollama MLX Integration](https://byteiota.com/ollama-mlx-integration-93-faster-ai-on-apple-silicon/)

### Quantization & Quality
- [Unsloth Dynamic 2.0 GGUFs](https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs)
- [Unsloth Qwen3.5 GGUF Benchmarks](https://unsloth.ai/docs/models/qwen3.5/gguf-benchmarks)
- [Unsloth gpt-oss Guide](https://unsloth.ai/docs/models/gpt-oss-how-to-run-and-fine-tune)
- [Unsloth QAT](https://unsloth.ai/docs/blog/quantization-aware-training-qat)
- [Red Hat 500K Quantized LLM Evaluations](https://developers.redhat.com/articles/2024/10/17/we-ran-over-half-million-evaluations-quantized-llms)
- [TurboQuant Google Research](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- [TurboQuant MLX Implementation](https://github.com/helgklaizar/turboquant_mlx)

### Model Cards
- [Qwen3.5-35B-A3B HuggingFace](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [Qwen3-Coder-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)
- [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)

### Speculative Decoding
- [SpecPrefill Paper (ICML 2025)](https://arxiv.org/html/2502.02789v2)
- [Apple ReDrafter](https://machinelearning.apple.com/research/recurrent-drafter)
- [ssd-apple-silicon (66.9 tok/s ceiling)](https://github.com/thebasedcapital/ssd-apple-silicon)

### MLX Ecosystem (awesome-mlx)
- [awesome-mlx](https://github.com/raullenchai/awesome-mlx)
- [Rapid-MLX](https://github.com/raullenchai/Rapid-MLX)
- [mlx-tune](https://github.com/ARahim3/mlx-tune)
- [turboquant-thor](https://github.com/Gull-Stack/turboquant-thor)

### Fine-Tuning
- [Unsloth LoRA Hyperparameters Guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)
- [Unsloth MoE Training](https://unsloth.ai/docs/new/faster-moe)
