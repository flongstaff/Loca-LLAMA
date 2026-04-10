# Model Cards Report — All Active Models (Apr 4, 2026)

> Research from HuggingFace model cards for all 10 models on oMLX.
> Key findings: new recommended settings discovered, context window limitations, architecture details.

---

## Architecture Summary

| Model | Type | Total Params | Active Params | Context | MLX Size | License |
|-------|------|:---:|:---:|:---:|:---:|:---:|
| Qwen3.5-2B-8bit | Dense (hybrid) | 2B | 2B | 262K | 2.5 GB | Apache 2.0 |
| Qwen3.5-9B-8bit | Dense (hybrid) | 9B | 9B | 262K (1M YaRN) | 10.4 GB | Apache 2.0 |
| gpt-oss-20b-MXFP4-Q8 | MoE | 21B | 3.6B | 128K | 12.1 GB | Apache 2.0 |
| Qwen3.5-27B-6bit (base) | Dense (hybrid) | 27B | 27B | 262K (1M YaRN) | 22.8 GB | Apache 2.0 |
| Opus-Dist-6bit (27B) | Dense (hybrid) | 27B | 27B | 262K | 20 GB | Apache 2.0 |
| Reasoning-v2-6bit (27B) | Dense (hybrid) | 28B | 28B | 262K | 21.9 GB | Apache 2.0 |
| 35B-A3B-6bit (base) | MoE | 35B | 3B | 262K (1M YaRN) | 29.1 GB | Apache 2.0 |
| 35B-A3B-Reasoning-6bit | MoE | 35.6B | ~3B | **8K** (fine-tune limit) | 28.2 GB | Apache 2.0 |
| gemma-4-31b-8bit | Dense | 30.7B | 30.7B | 256K | ~34 GB | Apache 2.0 |
| gemma-4-26b-a4b-8bit | MoE | 25.2B | 3.8B | 256K | ~28 GB | Apache 2.0 |

### Key Architecture Notes

- **All Qwen3.5 models** use hybrid GatedDeltaNet + GatedAttention architecture (linear attention + standard attention)
- **All Qwen3.5 models are multimodal** (vision + language) — we've only tested text
- **gpt-oss-20b** uses MXFP4 (Microscaling FP4) — native OpenAI quantization, NOT post-hoc. Expert weights are MXFP4, non-expert are Q8
- **35B-A3B** has 256 experts, 8 routed + 1 shared active per token
- **gemma-4-26b-a4b** has 128 experts + 1 shared, 8+1 active per token (3.8B active vs Qwen's 3B)

---

## Official Recommended Settings vs Our Settings

### Qwen3.5 Official (from model cards)

| Mode | Task | temp | top_p | top_k | presence_penalty | rep_penalty |
|------|------|:---:|:---:|:---:|:---:|:---:|
| Non-thinking | Text | 1.0 | 1.0 | 20 | 2.0 | 1.0 |
| Non-thinking | Vision | 0.7 | 0.8 | 20 | 1.5 | 1.0 |
| Thinking | General | 1.0 | 0.95 | 20 | 1.5 | 1.0 |
| Thinking | Coding | 0.6 | 0.95 | 20 | 0.0 | 1.0 |
| Non-thinking | Reasoning | 1.0 | 1.0 | 40 | 2.0 | 1.0 |

### BeastCode Recommended (for 6-bit distilled models)

| Parameter | Value | Why |
|-----------|:---:|-----|
| temp | 0.7 | Do NOT use 0 (greedy issues) |
| min_p | **0.05** | Not in our settings — NEW |
| rep_penalty | **1.15** | Essential for quantized models — prevents loops |
| rep_context_size | 64 | — |
| max_tokens | >= 4096 | Below causes infinite loops |
| enable_thinking | true | For distilled models |

### Our Proven P8 Settings

| Parameter | Value | Notes |
|-----------|:---:|-------|
| temp | 0.7 | Matches BeastCode |
| top_p | 0.95 | Between Qwen official modes |
| top_k | 20 | Matches Qwen official |
| presence_penalty | 0 | **Qwen recommends 1.5-2.0** — we tested 1.5 and saw no improvement |
| rep_penalty | 1.0 | **BeastCode recommends 1.15** for quantized — UNTESTED |
| min_p | not set | **BeastCode recommends 0.05** — UNTESTED |
| thinking | OFF | Proven to hurt quality on non-reasoning models |

### Settings Gaps Identified

| Setting | Source | Status | Priority |
|---------|--------|--------|----------|
| **rep_penalty=1.15** | BeastCode (distilled model card) | NEVER TESTED | HIGH — may prevent loops and improve quality on 6-bit |
| **min_p=0.05** | BeastCode + LM Studio presets | NEVER TESTED | HIGH — alternative to top_k |
| **presence_penalty=2.0** | Qwen official (non-thinking text) | NEVER TESTED (only tested 1.5) | LOW — 1.5 showed no improvement |
| **reasoning_effort** | gpt-oss model card | NEVER TESTED | MED — system prompt "Reasoning: low/medium/high" |
| **top_k=40** | Qwen official (non-thinking reasoning) | NEVER TESTED | LOW — only for reasoning mode |

---

## Distilled Models — Key Findings

### All from Jackrong (same creator)

All Claude-distilled models come from [Jackrong](https://huggingface.co/Jackrong) using:
- Claude 4.6 Opus reasoning trajectories
- Unsloth 2026.3.3 + LoRA SFT
- `train_on_responses_only` — loss on `<think>` sequences and solutions only

### "Distilled" vs "Reasoning-Distilled" — SAME THING

BeastCode shortened "Reasoning-Distilled" to "Distilled" when uploading Opus-Dist-6bit to mlx-community. They are the same model. There is no separate non-reasoning distillation.

### v1 vs v2 (27B Reasoning)

| Aspect | v1 (Opus-Dist) | v2 (Reasoning-v2) |
|--------|:---:|:---:|
| Training samples | ~3,950 | ~14,000 |
| HumanEval pass@1 | Not measured | 96.91% |
| MMLU-Pro | Baseline | -7.2% |
| CoT length | Longer | **24% shorter** |
| Efficiency (correct/token) | Baseline | **+31.6%** |
| Focus | Correctness-first | Efficiency-first |

**v2 trades general knowledge (-7.2% MMLU-Pro) for dramatically more efficient reasoning.**

### 35B-A3B-Reasoning — Context Window Warning

**Fine-tuned context is only 8,192 tokens** (not 131K). The LoRA training limited it. Base Qwen3.5-35B-A3B supports 262K natively, but the Jackrong fine-tune was done at 8K context.

This means:
- Long SQL prompts may be truncated
- Long coding tasks may lose context
- We've been setting ctx_window=131072 in oMLX — may work beyond 8K but with degraded quality

---

## gpt-oss-20b — Key Findings

### Harmony Format (not ChatML)

Uses OpenAI's Harmony chat format with:
- Control tokens: `<|start|>`, `<|end|>`, `<|message|>`, `<|channel|>`, `<|call|>`, `<|return|>`
- Channels: `analysis` (chain-of-thought, private) and `final` (user-visible)
- Built-in tool calling, web browsing, code execution

### Reasoning Effort (via system prompt)

```
System prompt: "Reasoning: low|medium|high"
```
- **Low:** Fast, minimal chain-of-thought
- **Medium:** Balanced
- **High:** Deep analysis, longest CoT, highest accuracy

### MXFP4 Is Native

MXFP4 is NOT post-training quantization — it's how OpenAI natively trained/deployed the model. Expert weights use Microscaling FP4 (E2M1 format with shared E8M0 scaling per 32 elements). This is why quality is better than typical 4-bit.

### gs32 Variant

| Variant | Size | PPL (WikiText-2) | Quality |
|---------|:---:|:---:|---------|
| MXFP4-Q8 (current) | 12.1 GB | — | Higher (native format) |
| 4-bit gs32 (halley-ai) | 13.1 GB | 13.70 (+27% vs 8-bit) | Lower |
| 5-bit gs32 (halley-ai) | — | 11.11 (+3.3%) | Better than 4-bit |
| 6-bit gs32 (halley-ai) | — | 10.46 (-2.7%) | Best |

**Our MXFP4-Q8 is the best variant.** The gs32 4-bit has 27% worse perplexity.

---

## Gemma 4 — Key Findings

### Benchmarks vs Qwen 3.5

| Benchmark | Gemma 4 31B | Gemma 4 26B-A4B | Qwen3.5-35B-A3B | Qwen3.5-27B |
|-----------|:---:|:---:|:---:|:---:|
| MMLU-Pro | **85.2%** | 82.6% | 85.3% | **86.1%** |
| GPQA Diamond | **84.3%** | 82.3% | 84.2% | **85.5%** |
| LiveCodeBench v6 | **80.0%** | 77.1% | 74.6% | **80.7%** |
| AIME 2026 | **89.2%** | **88.3%** | — | — |
| Codeforces ELO | **2150** | 1718 | — | 1899 |

### Speed Expectations

- **gemma-4-31b-8bit (~34 GB):** Dense, expect ~11-15 tok/s (similar to Qwen 27B dense). **Tight fit** in 38.7 GB.
- **gemma-4-26b-a4b-8bit (~28 GB):** MoE (3.8B active), expect ~40-60 tok/s. Best candidate.

### Gemma 4 Settings

| Parameter | Value |
|-----------|:---:|
| temp | 1.0 |
| top_p | 0.95 |
| top_k | **64** (not 20) |
| rep_penalty | 1.0 |

**Do NOT apply Qwen settings to Gemma 4** — different model family, different optimal settings.

### Compatibility Notes

- oMLX v0.3.2+ required (v0.3.3 has full support)
- mlx-vlm v0.4.3+ required
- Tool calling is BROKEN in mlx-lm server ([issue #1096](https://github.com/ml-explore/mlx-lm/issues/1096))
- Both models are multimodal (text + image + video, no audio)

---

## Model Lineup Recommendation

### Your constraint: 2x 27B + 2x 35B + supporting models

**27B picks (both dense, ~10 tok/s):**

| Slot | Model | Why |
|------|-------|-----|
| 27B #1 | **Opus-Dist-6bit** | Best SQL (22/33), v1 correctness-focused, most community-tested settings |
| 27B #2 | **Qwen3.5-27B-6bit (base)** | Official Qwen, no distillation artifacts, better MMLU-Pro, needs benchmarking |

*Reasoning-v2-6bit cut:* Worst SQL (17/33), -7.2% MMLU-Pro, "test version" label. v2 trades too much general knowledge for efficiency.

**35B picks (both MoE, ~60 tok/s):**

| Slot | Model | Why |
|------|-------|-----|
| 35B #1 | **35B-A3B-6bit (base)** | Best all-rounder (7/7 quality, 20/33 SQL), default model |
| 35B #2 | **35B-A3B-Reasoning-6bit** | SQL champion (24/33), thinking=ON specialist, but 8K context limit |

**Supporting models:**

| Model | Role |
|-------|------|
| gpt-oss-20b | Fast alternative, different architecture, reasoning_effort untested |
| 9B-8bit | Light tasks, 7/7 quality |
| 2B-8bit | SpecPrefill draft model |

**Gemma 4 (benchmark then decide):**
- gemma-4-26b-a4b-8bit — MoE, could replace a 27B if fast enough
- gemma-4-31b-8bit — Dense, ~34 GB, may not fit well

---

## New Settings to Test (Priority Order)

| # | Setting | Source | Test On | Expected Impact |
|---|---------|--------|---------|-----------------|
| 1 | **rep_penalty=1.15** | BeastCode model card | Opus-Dist, Rv2 (distilled 6-bit) | Prevents repetition loops, may improve quality |
| 2 | **min_p=0.05** | BeastCode + LM Studio | All Qwen models | Alternative to top_k, better tail filtering |
| 3 | **reasoning_effort=high** | gpt-oss model card | gpt-oss-20b | May boost SQL/eval scores |
| 4 | **Gemma 4 settings** | Google official | gemma-4 models | temp=1.0, top_k=64 (NOT Qwen settings) |
| 5 | **35B-Reasoning ctx=8K** | Jackrong model card | 35B-Reasoning | Verify quality degrades beyond 8K |

---

## Sources

- [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B), [9B](https://huggingface.co/Qwen/Qwen3.5-9B), [27B](https://huggingface.co/Qwen/Qwen3.5-27B), [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [mlx-community/Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit](https://huggingface.co/mlx-community/Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit)
- [Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2](https://huggingface.co/Jackrong/Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2)
- [Jackrong/MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit](https://huggingface.co/Jackrong/MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit)
- [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)
- [mlx-community/gpt-oss-20b-MXFP4-Q8](https://huggingface.co/mlx-community/gpt-oss-20b-MXFP4-Q8)
- [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it)
- [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
- [OpenAI Harmony Format](https://github.com/openai/harmony)
