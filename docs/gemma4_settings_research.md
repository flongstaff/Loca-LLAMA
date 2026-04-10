# Gemma 4 Settings Research — Apple Silicon (M4 Pro 48GB) via LM Studio

> Research compiled 2026-04-03. Covers both models currently loaded in LM Studio.
> This is a pre-benchmark research document. Settings need validation via benchmarks.

---

## Models Under Test

| Model | Quant | Size | Type | Active Params | Context |
|-------|-------|------|------|--------------|---------|
| Gemma 4 31B Instruct | Q6_K_XL (GGUF) | 29.8 GB | Dense | 30.7B | 256K |
| Gemma 4 26B-A4B Instruct | Q8_K_XL (GGUF) | **30.2 GB** | MoE (128 experts, 8+1 active) | 3.8B | 256K |

> **Size correction (Apr 4):** 26B-A4B Q8_K_XL is 30.2 GB on disk (LM Studio verified), not ~27 GB as estimated.
> This significantly reduces KV cache headroom — context limits revised in section 6.

Both models: Vision + Tool use capable. Unsloth GGUF quantizations. 60 layers.

---

## 1. Official Google Recommended Inference Settings

Google's official recommendation (consistent across model card, NVIDIA NIM, Unsloth, Ollama):

```
temperature: 1.0
top_p: 0.95
top_k: 64
repeat_penalty: 1.0   (disabled — Google does NOT recommend repeat penalty)
```

**Key differences from Qwen models:**
- Qwen recommends temp=0.6-0.7, top_p=0.8-0.95, top_k=20
- Gemma 4 wants HIGHER temperature (1.0) and HIGHER top_k (64)
- Do NOT blindly apply Qwen settings to Gemma 4 — they are tuned differently

**Repeat penalty:** Keep at 1.0 (disabled). Gemma 4 does not exhibit the looping issues some other models have with llama.cpp. Enabling repeat penalty can hurt output quality. Only increase if you observe actual repetition problems.

**Sources:**
- [NVIDIA NIM Gemma 4 31B Model Card](https://build.nvidia.com/google/gemma-4-31b-it/modelcard)
- [Unsloth Gemma 4 Guide](https://unsloth.ai/docs/models/gemma-4)
- [Ollama Gemma 4 31B](https://ollama.com/library/gemma4:31b)

---

## 2. Unsloth-Specific Recommendations for GGUF

Unsloth provides the GGUF quantizations we're using. Key recommendations:

- **Sampling:** temperature=1.0, top_p=0.95, top_k=64 (matches Google official)
- **Repeat penalty:** Keep disabled (1.0) unless you see looping
- **Dynamic quantization:** Unsloth 2.0 Dynamic GGUF achieves superior accuracy vs standard GGUF
- **Q6_K_XL vs Q6_K:** The XL variants include the vision encoder at higher precision
- **Q8_K_XL for MoE:** At Q8, the MoE model is 30.2GB (verified) — fits in 48GB but headroom is similar to 31B dense
- **Thinking mode:** Available via `<|think|>` token in system prompt. For thinking OFF, omit the token. Do NOT include thinking content from previous turns in multi-turn conversations.

**Quantization size reference (31B dense):**

| Quant | Size | Notes |
|-------|------|-------|
| Q4_K_M | ~18 GB | Good balance for tight memory |
| Q6_K | 25.2 GB | Our pick — good quality/size tradeoff |
| Q8_0 | 32.6 GB | Maximum GGUF quality |
| BF16 | 61.4 GB | Won't fit in 48GB |

**Quantization size reference (26B-A4B MoE):**

| Quant | Size | Notes |
|-------|------|-------|
| Q4_K_M | ~17 GB | Leaves tons of headroom |
| Q8_0 | 26.9 GB | Our pick — max quality, still fits well |
| MXFP4_MOE | 16.7 GB | MoE-optimized format |
| BF16 | 50.5 GB | Won't fit |

**APEX quantizations:** Available for the MoE model — applies different precision per tensor role (routed expert, shared expert, attention). Worth testing if standard quants show quality issues.

**Sources:**
- [Unsloth Gemma 4 31B GGUF](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF)
- [Unsloth Gemma 4 26B-A4B GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)

---

## 3. LM Studio Settings for M4 Pro

LM Studio has day-one support for Gemma 4 via both llama.cpp (GGUF) and MLX backends.

### Recommended LM Studio Configuration

```yaml
# Sampling (Google official)
temperature: 1.0
top_p: 0.95
top_k: 64
repetition_penalty: 1.0
presence_penalty: 0.0

# Context & Generation
max_context_window: 32768    # Start here, see section 6 for why
max_tokens: 16384

# Thinking (start with OFF, benchmark both)
enable_thinking: false
thinking_budget_enabled: false

# Performance
specprefill_enabled: true    # Enable for MoE model especially
```

---

## 4. GPU Offload Layers — M4 Pro 48GB

**Current setting: 60 layers (ngl=60)**

This is correct. Gemma 4 31B has 60 layers total, and the 26B-A4B also has 60 layers. On Apple Silicon with unified memory, you want ALL layers on GPU.

**Recommendation:**
- **31B Q6_K_XL (29.82 GB):** Set ngl=99 (or 60). Model weights use ~30GB, leaving ~18GB for KV cache + system. All layers fit on GPU.
- **26B-A4B Q8_K_XL (30.2 GB):** Set ngl=99 (or 60). Model weights use ~30GB, leaving ~14GB for KV cache + system. All layers fit on GPU but headroom is tight — same as 31B.

**Why 99 instead of 60:** Setting ngl=99 tells llama.cpp to offload as many layers as possible. If the model has 60 layers, it offloads 60. This is safer than hardcoding 60 in case layer count changes between quants.

**Do NOT reduce ngl on 48GB.** Partial offload (CPU+GPU split) dramatically hurts throughput on Apple Silicon. With 48GB unified memory, both models fit entirely in GPU with headroom.

---

## 5. KV Cache Quantization — Q8_0 vs F16

### The Gemma 4 KV Cache Problem

**CRITICAL FINDING:** Gemma 4 31B has an "insane" KV cache VRAM requirement that the community has flagged as a major issue. The model has a fixed ~3.6GB SWA (Sliding Window Attention) KV cache overhead. Memory scales dramatically with context length:

- 4K context: ~20GB total (model + KV)
- 256K context: ~40GB+ total

### Recommendation for 48GB M4 Pro

| Setting | 31B Q6_K_XL | 26B-A4B Q8_K_XL |
|---------|-------------|------------------|
| **KV cache type** | **Q8_0** (recommended) | **Q8_0** (recommended) |
| Alternative | Q4_0 for longer context | F16 (more headroom available) |

**Why Q8_0 over F16:**
- F16 KV cache uses 2x the memory of Q8_0
- Q8_0 halves KV cache memory with "minimal quality impact" per community benchmarks
- On 48GB with a 30GB model, the ~18GB headroom is tight for long contexts at F16
- Q8_0 gives you roughly 2x the effective context length within the same memory budget

**Why NOT Q4_0 by default:**
- Q4_0 saves more memory (75% reduction) but V-cache quantization to Q4 can slightly degrade quality
- Use Q4_0 only if you need very long contexts (>64K) on the 31B model

**Flash Attention is REQUIRED:** KV cache quantization requires Flash Attention to be enabled. Without it, quantized KV cache won't work. See section 7.

---

## 6. Context Length — Practical Limits on 48GB

Gemma 4 supports 262,144 tokens (256K) but practical limits are much lower on 48GB.

### Memory Budget Calculation

```
Total memory:              48 GB
OS + system overhead:      ~4 GB
Available for LLM:         ~44 GB
```

**31B Q6_K_XL (29.82 GB model):**
```
Model weights:             ~30 GB
SWA KV cache (fixed):     ~3.6 GB
Remaining for KV cache:   ~10 GB

With Q8_0 KV cache:
  - 8K context:   ~2 GB KV    -> Total ~36 GB (comfortable)
  - 16K context:  ~4 GB KV    -> Total ~38 GB (fine)
  - 32K context:  ~8 GB KV    -> Total ~42 GB (tight but works)
  - 65K context:  ~16 GB KV   -> Total ~50 GB (EXCEEDS 48GB!)

With Q4_0 KV cache:
  - 32K context:  ~4 GB KV    -> Total ~38 GB (comfortable)
  - 65K context:  ~8 GB KV    -> Total ~42 GB (tight)
  - 128K context: ~16 GB KV   -> Total ~50 GB (EXCEEDS)
```

**Recommended max_context_window for 31B: 32768 (32K) with Q8_0 KV cache**
Can push to 65K with Q4_0 KV cache if needed.

**26B-A4B Q8_K_XL (30.2 GB model — CORRECTED from ~27 GB):**
```
Model weights:             ~30.2 GB
Remaining for KV cache:   ~13.8 GB    (was ~17 GB — 3.2 GB less than estimated!)

With Q8_0 KV cache:
  - 8K context:   ~2 GB KV    -> Total ~36 GB (comfortable)
  - 16K context:  ~4 GB KV    -> Total ~38 GB (fine)
  - 32K context:  ~8 GB KV    -> Total ~42 GB (tight)
  - 65K context:  ~16 GB KV   -> Total ~50 GB (EXCEEDS 48GB!)

With Q4_0 KV cache:
  - 32K context:  ~4 GB KV    -> Total ~38 GB (comfortable)
  - 65K context:  ~8 GB KV    -> Total ~42 GB (tight but feasible)
  - 128K context: ~16 GB KV   -> Total ~50 GB (EXCEEDS)
```

**Recommended max_context_window for 26B-A4B: 32768 (32K) with Q8_0 KV cache**
~~The MoE model's smaller weight footprint gives significantly more context headroom.~~
**CORRECTION:** At 30.2 GB, the MoE model is nearly the same size as the 31B dense model.
Both models have similar memory constraints on 48GB. Can push to 65K with Q4_0 KV cache.

**WARNING:** The 256K full context is NOT feasible on 48GB for either model. Don't set max_context_window to 262144 — it will cause swapping and crashes.

**Sources:**
- [Gemma 4 31B Context VRAM Discussion](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/discussions/2)
- [Gemma 4 Hardware Requirements Guide](https://avenchat.com/blog/gemma-4-hardware-requirements)

---

## 7. Flash Attention Compatibility

**Flash Attention is supported and RECOMMENDED for Gemma 4 on Apple Silicon.**

- llama.cpp supports Flash Attention via `--flash-attn` flag
- LM Studio: Enable in model settings (if available) or via advanced config
- Ollama: Set `OLLAMA_FLASH_ATTENTION=1`

**Benefits on Gemma 4:**
1. Required for KV cache quantization (Q8_0/Q4_0) to work
2. Reduces peak memory during attention computation
3. Enables longer context within the same memory budget
4. No quality degradation — mathematically equivalent output

**Apple Silicon Metal support:** Flash Attention works with Metal backend on Apple Silicon. One caveat: custom GGUF headers can occasionally cause JIT compilation to fall back to CPU — if you see unexpectedly slow performance, this may be the cause.

---

## 8. MoE-Specific Settings for 26B-A4B

The 26B-A4B uses a novel MoE architecture:
- **128 small routed experts**, 8 active per token
- **1 shared always-on expert**
- **3.8B active parameters** out of 25.2B total
- Achieves ~97% of the dense 31B quality at ~8x less compute per token

### MoE-Specific Recommendations

```yaml
# SpecPrefill: ENABLE for MoE models
specprefill_enabled: true

# GPU offload: ALL layers (expert weights need GPU)
ngl: 99

# KV cache: Q8_0 is fine (MoE doesn't change KV cache behavior)
# The KV cache is the same regardless of expert routing

# No special expert routing parameters exposed in llama.cpp/LM Studio
# Expert selection is handled internally by the model
```

**Performance expectations vs 31B dense:**
- Significantly faster generation (only 3.8B params active vs 30.7B)
- Similar prefill speed (all expert weights still need to be loaded)
- ~97% quality of 31B on most benchmarks
- Better tokens/watt efficiency

**APEX quantization note:** For MoE models, APEX quantization applies different precision to routed experts vs shared experts vs attention layers. This can give better quality than uniform quantization at the same file size. If quality is critical, consider testing APEX variants.

---

## 9. Tool Use / Function Calling Settings

Gemma 4 has native tool calling support with dedicated special tokens.

### Tool Calling Protocol

Gemma 4 uses 6 special tokens for tool use lifecycle:
- `<|tool_call|>` / `<tool_call|>` — begin/end tool call
- `<|"|>` — string delimiter within structured data (escapes special chars)
- Additional tokens for tool results

### Recommended Tool Calling Configuration

```yaml
# Sampling for tool calling — keep Google defaults
temperature: 1.0
top_p: 0.95
top_k: 64

# IMPORTANT: Do NOT lower temperature for tool calling
# Unlike some models that benefit from low temp for structured output,
# Gemma 4 was trained with temp=1.0 for all use cases including tools
```

### LM Studio Tool Calling Setup

1. Use the Gemma 4 chat template (LM Studio should auto-detect)
2. Define tools in the system prompt as JSON schema
3. The model responds with structured tool calls using its special tokens
4. For vLLM: use `--tool-call-parser gemma4`

### Tool Definition Format

```json
{
  "name": "get_weather",
  "description": "Get current weather for a location",
  "parameters": {
    "type": "object",
    "properties": {
      "location": {"type": "string", "description": "City name"},
      "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
    },
    "required": ["location"]
  }
}
```

**Note:** Gemma 4 also supports raw Python function definitions — it parses type hints and docstrings (Google style) to auto-generate the JSON schema.

**Sources:**
- [Google Gemma 4 Function Calling Guide](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4)
- [Gemma 4 Prompt Formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)

---

## 10. Known Issues with Gemma 4 on LM Studio / Apple Silicon

### Confirmed Issues

1. **KV cache memory explosion (31B):** The 31B model's KV cache usage is disproportionately large compared to similar-sized models. A user reported that Qwen 3.5 27B Q4 fits 190K context on a 5090, while Gemma 4 31B Q4 only fits 20K context on the same card. **Mitigation:** Use Q8_0 or Q4_0 KV cache quantization + keep context modest.

2. **26B-A4B speed concerns:** Community reports of 11 tok/s on the 26B-A4B vs 60+ tok/s on Qwen 3.5 35B-A3B on NVIDIA GPUs. Apple Silicon performance may differ significantly (unified memory helps MoE models). **Need to benchmark.**

3. **Vision encoder overhead:** The XL GGUF variants include a ~550M parameter vision encoder. This adds ~1-2GB to memory even for text-only workloads.

4. **Thinking mode parsing:** When thinking is enabled, output uses channel markers: `<|channel>thought\n...<channel|>`. Multi-turn conversations must NOT include thinking content from previous turns.

### Potential Issues (Not Yet Confirmed for Gemma 4)

5. **Metal JIT fallback:** Custom GGUF headers can cause Metal JIT compilation to fail silently, falling back to CPU. Watch for unexpectedly slow performance.

6. **Audio not supported in GGUF:** Gemma 4's audio capabilities (available in E2B/E4B) are not available in llama.cpp GGUF. Vision works fine.

---

## 11. Gemma 4 26B-A4B vs Qwen 3.5 35B-A3B — MoE Comparison

Both are small-active-parameter MoE models. Head-to-head comparison:

### Architecture

| | Gemma 4 26B-A4B | Qwen 3.5 35B-A3B |
|---|---|---|
| Total params | 25.2B | 35B |
| Active params | 3.8B | ~3B |
| Experts | 128 routed + 1 shared | MoE with shared |
| Active experts/token | 8 + 1 shared | 8 + 1 shared |
| Context | 256K | 131K |
| Vision | Yes | No |
| Tool calling | Native (special tokens) | Yes |
| License | Apache 2.0 | Apache 2.0 |

### Benchmark Scores (Official)

| Benchmark | Gemma 4 26B-A4B | Qwen 3.5 35B-A3B | Winner |
|-----------|-----------------|-------------------|--------|
| MMLU Pro | 82.6% | Higher | Qwen |
| AIME 2026 | 88.3% | — | — |
| LiveCodeBench v6 | 77.1% | Lower | **Gemma** |
| MMMU Pro | 73.8% | Slightly higher | Qwen |
| Arena AI ELO | 1441 +/- 9 | 1400 +/- 6 | **Gemma** |
| MMMLU | Higher | Lower | **Gemma** |
| Text reasoning | Lower | Higher | Qwen |
| Science reasoning | Lower | Higher | Qwen |
| Tau2 | Lower | Much higher | Qwen |

### Summary

**Qwen 3.5 35B-A3B wins on:**
- Text reasoning, science reasoning, Tau2 (large lead), MMMU-Pro (small edge)
- Inference speed on NVIDIA GPUs (dramatically faster — 60+ vs 11 tok/s reported)
- Already benchmarked and tuned in our pipeline

**Gemma 4 26B-A4B wins on:**
- Competitive coding (LiveCodeBench v6)
- Multilingual (MMMLU)
- Arena AI chat preference ELO (1441 vs 1400)
- Vision capability (Qwen 3.5 35B-A3B has no vision)
- Longer context (256K vs 131K)
- Apache 2.0 license

**Speed on Apple Silicon (M4 Pro):** Unknown — needs benchmarking. The NVIDIA speed gap (5-6x slower than Qwen) may not apply to Apple Silicon where unified memory benefits MoE models differently. Our Qwen 3.5-35B-A3B-6bit runs at 60 tok/s on M4 Pro — the Gemma 4 26B-A4B Q8 speed is the key unknown.

**Recommendation:** Both models have value. Gemma 4 26B-A4B is the better choice if you need vision, coding, or multilingual. Qwen 3.5 35B-A3B is better for general reasoning and (likely) speed. Benchmark both on our hardware to get real numbers.

**Sources:**
- [Gemma 4 vs Qwen 3.5 vs Llama 4 Comparison (ai.rs)](https://ai.rs/ai-developer/gemma-4-vs-qwen-3-5-vs-llama-4-compared)
- [Qwen 3.5 vs Gemma 4 Benchmark-by-Size (Maniac)](https://www.maniac.ai/blog/qwen-3-5-vs-gemma-4-benchmarks-by-size)
- [Gemma 4 Community Findings (DEV Community)](https://dev.to/dentity007/-gemma-4-after-24-hours-what-the-community-found-vs-what-google-promised-3a2f)

---

## 12. Proposed LM Studio Settings for Benchmarking

### Gemma 4 31B Instruct (Q6_K_XL)

```yaml
temperature: 1.0
top_p: 0.95
top_k: 64
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false        # Benchmark both ON and OFF
thinking_budget_enabled: false
max_context_window: 32768     # Conservative for 48GB with Q8_0 KV
max_tokens: 16384
specprefill_enabled: false    # Dense model — no benefit
gpu_offload_layers: 99        # All layers on GPU
# KV cache: Q8_0 (set in LM Studio advanced if available)
# Flash Attention: ON
```

### Gemma 4 26B-A4B Instruct (Q8_K_XL)

```yaml
temperature: 1.0
top_p: 0.95
top_k: 64
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false        # Benchmark both ON and OFF
thinking_budget_enabled: false
max_context_window: 32768     # CORRECTED: 30.2 GB model, same constraints as 31B
max_tokens: 16384
specprefill_enabled: true     # MoE model — enable
gpu_offload_layers: 99        # All layers on GPU
# KV cache: Q8_0
# Flash Attention: ON
```

### What to Benchmark First

1. **Speed benchmark** — tok/s gen, prefill, TTFT for both models
2. **Quality benchmark** — 7-task quality suite with Google official settings
3. **SQL benchmark** — Compare to Qwen 3.5 35B-A3B baseline (22/33 thinking ON)
4. **Test thinking ON vs OFF** — Gemma 4's thinking mode uses channel markers, verify parsing works
5. **Compare 26B-A4B speed to Qwen 3.5 35B-A3B** — The critical unknown

---

## Summary of Key Findings

| Setting | Gemma 4 Value | Notes |
|---------|--------------|-------|
| Temperature | **1.0** | Higher than Qwen (0.6-0.7). Do NOT lower. |
| Top P | **0.95** | Same as Qwen |
| Top K | **64** | Much higher than Qwen (20). Do NOT lower. |
| Repeat penalty | **1.0 (disabled)** | Do NOT enable unless looping observed |
| GPU layers | **99 (all)** | Both models fit in 48GB |
| KV cache | **Q8_0** | Required: Flash Attention ON |
| Context (31B) | **32K** | Max safe with Q8_0 KV on 48GB |
| Context (26B-A4B) | **32K** | CORRECTED: 30.2 GB model, same constraints as 31B |
| Flash Attention | **ON** | Required for KV cache quant |
| SpecPrefill | **ON for MoE only** | 26B-A4B benefits, 31B does not |
