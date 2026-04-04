> **DEPRECATED — DO NOT USE**
> This document is superseded by `docs/definitive_model_settings.md` (Period 8).
> Key contradiction: This doc recommends thinking=ON, but P8 benchmarks proved thinking=ON HURTS quality on all Qwen models.
> Kept for historical reference only.

# ARCHIVED -- Consolidated into definitive_model_settings.md

> **This file has been archived.** All unique content (test profiles, oMLX features, community tips,
> API commands, unbenchmarked models) has been moved into the "Research Notes" section of
> [definitive_model_settings.md](definitive_model_settings.md), which is the single source of truth
> for model settings. This file is kept for reference only. Last consolidated: 2026-04-03.

---

*Original content preserved below for reference.*

---

# oMLX Model Settings Guide (Original)

> Compiled from HuggingFace model cards, Qwen official docs, oMLX release notes,
> r/LocalLLaMA community threads, and real-world user reports. Last updated: 2026-04-03.

## Quick Reference: Current Models

| Model | Size | Type | Thinking | SpecPrefill | Best For |
|-------|------|------|----------|-------------|----------|
| Qwen3.5-9B-8bit | 9.7 GB | Dense | YES | No (dense) | Quick reasoning, small tasks |
| gpt-oss-20b-MXFP4-Q8 | 11 GB | Dense | NO | No (dense) | General coding, FastAPI-style stacks |
| Qwen3.5-27B-Opus-Distilled-6bit | 20 GB | Dense | **YES** | No (dense) | Concise reasoning, chat, logic |
| Qwen3-Coder-30B-A3B-8bit | 21 GB | MoE (3B active) | NO | **YES** | Code generation, tool-calling |
| Qwen3.5-35B-A3B-6bit | 27 GB | MoE (3B active) | YES | **YES** | All-rounder: code + reasoning |
| Qwen3.5-27B-8bit | 28 GB | Dense | YES | No (dense) | Deep reasoning, complex tasks |
| MLX-Qwen3.5-35B-A3B-Opus-Distilled-8bit | 34 GB | MoE | YES | **YES** | Reasoning (tight on 48GB) |
| MLX-Qwen3.5-27B-Opus-Distilled-v2-8bit | 28 GB | Dense | YES | No (dense) | Reasoning v2 |

---

## Test Profiles

### Profile A: Coding/Agent (Non-thinking, fast)

Best for: Claude Code, OpenCode, tool-calling, agentic workflows.
Community finding: "Non-thinking mode works as well or better for agentic coding."

```json
{
  "temperature": 0.7,
  "top_p": 0.8,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "presence_penalty": 0.0,
  "max_tokens": 32768,
  "chat_template_kwargs": {"enable_thinking": false},
  "thinking_budget_enabled": false
}
```

### Profile B: Reasoning (Thinking, precise)

Best for: math, logic, SQL generation, complex multi-step coding.
Source: Qwen official + Unsloth recommendation.

```json
{
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "presence_penalty": 0.0,
  "max_tokens": 32768,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true
}
```

### Profile C: Balanced

Middle ground for mixed workloads.

```json
{
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "presence_penalty": 0.0,
  "max_tokens": 32768,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true
}
```

---

## Per-Model Recommended Settings

### Qwen3.5-9B-8bit

- **Official:** temp=0.6 (thinking), top_p=0.95, top_k=20
- **Context:** 262K native, safe at 65K on 48GB (small model, plenty of headroom)
- **Thinking:** ON by default. Disable for speed benchmarks.
- **SpecPrefill:** OFF (dense model, no benefit)
- **TurboQuant:** Optional (KV cache not a bottleneck at 9B)

```json
{
  "max_context_window": 65536,
  "max_tokens": 16384,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true,
  "specprefill_enabled": false
}
```

### gpt-oss-20b-MXFP4-Q8

- **Official:** temp=1.0, top_p=1.0 (unusually permissive — OpenAI provides no explicit guidance)
- **Community:** "Pretty solid coding popular stacks like FastAPI; not Claude Sonnet good, but really useful."
- **Context:** 32K safe. Already has Q8 KV cache natively.
- **Thinking:** NO thinking mode. Standard generation only.
- **SpecPrefill:** OFF (not MoE)
- **TurboQuant:** OFF (already Q8 KV natively — adding 4-bit on top is redundant/harmful)

```json
{
  "max_context_window": 32768,
  "max_tokens": 16384,
  "temperature": 1.0,
  "top_p": 1.0,
  "top_k": 0,
  "repetition_penalty": 1.0,
  "chat_template_kwargs": {},
  "thinking_budget_enabled": false,
  "specprefill_enabled": false,
  "turboquant_kv_enabled": false
}
```

### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit

- **Official (Qwen3.5-27B base):** temp=0.6 (thinking), top_p=0.95, top_k=20
- **Community:** "Thinks way less and is more concise" than base. Best for chat + reasoning, not raw coding.
- **Context:** 262K native. Safe at 65K on 48GB (~20GB model).
- **Thinking:** **MUST BE ON** — this is a reasoning distillation. Currently OFF = misconfigured.
- **SpecPrefill:** OFF (dense model)
- **Warning:** "People might expect these to be good coders because it mentions 'Claude Opus', they are not."

```json
{
  "max_context_window": 65536,
  "max_tokens": 32768,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true,
  "specprefill_enabled": false
}
```

### Qwen3-Coder-30B-A3B-Instruct-MLX-8bit

- **Official:** temp=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05
- **Community:** "Crazy fast on M4 Max. Completed tasks quicker than Sonnet 4.5."
- **Context:** 262K native. 131K safe (MoE = only 3B active, low KV pressure).
- **Thinking:** **NO** — "This model supports ONLY non-thinking mode."
- **SpecPrefill:** **YES** — MoE model, significant prefill speedup.
- **Warning:** One user found instruct variant outperformed coder for some workflows.

```json
{
  "max_context_window": 131072,
  "max_tokens": 65536,
  "temperature": 0.7,
  "top_p": 0.8,
  "top_k": 20,
  "repetition_penalty": 1.05,
  "chat_template_kwargs": {"enable_thinking": false},
  "thinking_budget_enabled": false,
  "specprefill_enabled": true
}
```

### Qwen3.5-35B-A3B-6bit

- **Official:** temp=0.6 (thinking) / temp=1.0 (non-thinking), top_p=0.95, top_k=20
- **Community:** "Handles both reasoning and coding well enough to replace a multi-model setup."
- **Context:** 262K native. 131K safe (MoE, ~27GB model on 48GB).
- **Thinking:** ON by default. Test both ON and OFF.
- **SpecPrefill:** **YES** — MoE model, essential for prefill speed.
- **Non-thinking override:** temp=1.0, presence_penalty=1.5 (compensates MoE routing repetition)

```json
{
  "max_context_window": 131072,
  "max_tokens": 32768,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "presence_penalty": 0.0,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true,
  "specprefill_enabled": true
}
```

### Qwen3.5-27B-8bit

- **Official:** temp=0.6 (config) / temp=1.0 (model card), top_p=0.95, top_k=20
- **Context:** 262K native. **32K max on 48GB** — model is ~28GB, very tight.
- **Thinking:** ON by default.
- **SpecPrefill:** OFF (dense model)
- **TurboQuant:** Strongly recommended but **currently disabled** in oMLX.
- **Warning:** Monitor for SSD cache spilling. If TTFT degrades, context is paging to disk.

```json
{
  "max_context_window": 32768,
  "max_tokens": 32768,
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "repetition_penalty": 1.0,
  "chat_template_kwargs": {"enable_thinking": true},
  "thinking_budget_enabled": true,
  "specprefill_enabled": false
}
```

---

## oMLX-Specific Features

### SpecPrefill (specprefill_enabled)
- **Works with ALL transformer models** (dense AND MoE). NOT MoE-only.
- Uses a small draft model (e.g., Qwen3.5-2B at 4-bit, 1.4 GB) to score token importance.
- Keeps only top 20% of tokens for the target model's prefill phase.
- **Speedups:** MoE targets 3.7-5.5x, dense targets 1.2-1.3x.
- System prompt is protected from token dropping.
- Activates on prompts >8,192 tokens by default (configurable).
- Per-request override: `extra_body={"specprefill": true, "specprefill_keep_pct": 0.15}`
- Based on [arXiv:2502.02789](https://arxiv.org/abs/2502.02789) and [HF implementation](https://huggingface.co/Thump604/specprefill-paper).
- Key params: `specprefill_keep_pct` (0.20 default), chunk_size=32, lookahead=8 steps.

### TurboQuant KV Cache (turboquant_kv_enabled)
- Compresses KV cache 4-6x using codebook quantization.
- Near-lossless: <1% perplexity increase.
- **Currently DISABLED** in oMLX pending cache-merge prefill fix.
- When available: critical for 27B-8bit on 48GB.

### Thinking Budget (thinking_budget_enabled)
- Caps thinking tokens (separate from enable_thinking ON/OFF).
- Middle ground: some reasoning without 2000+ token chains.
- Community: "Reasoning budgets became a major tuning axis, ranging from 4096 to 16384."

### force_sampling
- Forces probabilistic sampling even at temp=0.
- Leave OFF unless debugging. For coding determinism, use low temp instead.

---

## Common Mistakes to Avoid

1. **Greedy decoding (temp=0) with thinking models** — breaks output, causes loops
2. **f16 KV cache with Qwen3.5** — degrades accuracy (use q8_0 or bf16)
3. **Including think blocks in chat history** — bloats context, degrades quality
4. **Over-quantizing MoE models** — Q2_K kills quality. Q4_K_M minimum for coding.
5. **Expecting distilled models to be coding powerhouses** — they're reasoning-tuned
6. **Using Ollama when speed matters** — MLX is 2-3x faster on Apple Silicon
7. **Not adjusting settings per task** — one config doesn't fit all use cases
8. **Setting repeat penalty too high for code** — 1.05 max for coding (Coder-30B official)
9. **Thinking mode always ON** — community finding: non-thinking often works as well for coding agents
10. **Small context window for agent workflows** — 32K minimum recommended

---

## Changing Settings via oMLX API

No restart needed — unload/load cycle applies changes:

```bash
# Login
curl -X POST http://127.0.0.1:8000/admin/api/login \
  -H "Content-Type: application/json" \
  -d '{"api_key":"YOUR_KEY"}' -c /tmp/omlx_cookies.txt

# Update model settings
curl -X PUT "http://127.0.0.1:8000/admin/api/models/{MODEL_ID}/settings" \
  -H "Content-Type: application/json" \
  -b /tmp/omlx_cookies.txt \
  -d '{"temperature": 0.6, "chat_template_kwargs": {"enable_thinking": true}, ...}'

# Unload then load to apply
curl -X POST "http://127.0.0.1:8000/admin/api/models/{MODEL_ID}/unload" \
  -b /tmp/omlx_cookies.txt
curl -X POST "http://127.0.0.1:8000/admin/api/models/{MODEL_ID}/load" \
  -b /tmp/omlx_cookies.txt
```

Or edit `~/.omlx/model_settings.json` directly (requires oMLX restart).

---

## Sources

- [Qwen3.5 Official Model Cards](https://huggingface.co/Qwen)
- [Unsloth Claude Code Guide](https://unsloth.ai/docs/basics/claude-code)
- [oMLX GitHub Releases](https://github.com/jundot/omlx/releases)
- [TurboQuant Paper](https://github.com/0xSero/turboquant)
- [SpecPrefill Paper](https://arxiv.org/html/2502.02789v2)
- [r/LocalLLaMA "Qwen3.5 Best Parameters Collection"](https://reddit.com/r/LocalLLaMA)
- [Ante Kapetanovic MLX Benchmark](https://antekapetanovic.com/blog/qwen3.5-apple-silicon-benchmark/)
- [Jan.ai Qwen3 Settings Guide](https://jan.ai/post/qwen3-settings)
- [Simon Willison's Qwen3-Coder Test](https://simonwillison.net)
