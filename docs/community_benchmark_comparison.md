# Community Benchmark Comparison: M4 Pro 48GB

> Research date: April 4, 2026
> Hardware: Apple Silicon M4 Pro 48GB (273 GB/s bandwidth)

## Your Results vs Community (Same/Similar Hardware)

### Speed Benchmarks (Token Generation)

| Model | Your Result (oMLX) | Community M4 Pro | Community Source | Delta |
|-------|-------------------|-----------------|-----------------|-------|
| **gpt-oss-20b** | 69.2 tok/s | 54 tok/s (Ollama), 80-90 tok/s (MLX 4bit gs32) | llm.aidatatools.com, HF halley-ai | +28% vs Ollama, -14% vs gs32 variant |
| **Qwen3.5-35B-A3B** | 60.0 tok/s | 45-55 tok/s (MLX estimated), 30 tok/s (Ollama) | InsiderLLM, Reddit | +9% to +33% vs MLX est, +100% vs Ollama |
| **Qwen3.5-9B** | 26.8 tok/s | 25 tok/s (LM Studio), 25.7 tok/s (oMLX baseline) | Reddit, oMLX built-in | +4% to +7% |
| **Qwen3.5-2B** | 78.8 tok/s | 117.2 tok/s (oMLX baseline) | oMLX built-in | -33% (using loca-llama bench, not raw PP/TG) |
| **Opus-Distilled-27B 4bit** | 14.9 tok/s | 15.7 tok/s (mlx-lm raw) | HF mlx-community | -5% (close to raw) |
| **Opus-Distilled-27B 6bit** | 10.9 tok/s | 10.2 tok/s (oMLX community) | oMLX leaderboard | +7% |

### Prefill Speed (Prompt Processing)

| Model | Your Baseline (oMLX built-in) | Community M4 Pro | Source |
|-------|-------------------------------|-----------------|--------|
| **35B-A3B** | 595.8 tok/s (1k) | ~1,424 tok/s (M3 Max 40c, 4bit) | oMLX leaderboard |
| **gpt-oss-20b** | 592.7 tok/s (1k) | 615.9 tok/s (llama.cpp, similar hw) | HN |
| **9B** | 313.8 tok/s (1k) | 216.5 tok/s (M1 Max, 4bit) | oMLX leaderboard |
| **27B-Opus-Dist 4bit** | 96.0 tok/s (1k) | 86.5 tok/s (mlx-lm raw) | HF mlx-community |
| **27B-Opus-Dist 6bit** | 96.0 tok/s (1k) | 94-97 tok/s (M4 Pro 64GB) | oMLX leaderboard |

### Quality/SQL Benchmarks

| Model | Your Quality | Your SQL | Community SQL (sql-benchmark.nicklothian.com) | Notes |
|-------|-------------|---------|----------------------------------------------|-------|
| **35B-A3B** | 7/7 (100%) | 22/33 (67%) | 21/25 (84%) cloud API | Community uses 25 questions, cloud API |
| **9B** | 7/7 (100%) | 17/33 (52%) | 23/25 (92%) for Qwen3.5-27B | Different model sizes |
| **gpt-oss-20b** | 7/7 (100%) | 19/33 (58%) | No gpt-oss on leaderboard | Unique model |
| **Opus-Dist-6bit** | 4/7 (57%) | 20/33 (61%) | N/A | Distilled model, not on external benchmarks |

## Runtime Comparison (Community Data)

| Runtime | Relative Speed | Best For | Source |
|---------|---------------|----------|--------|
| **oMLX** | 1.0x (baseline) | Agentic workloads, KV cache reuse | famstack.dev |
| **mlx-lm (raw)** | ~1.1-1.3x decode | Single-shot generation | Apple official |
| **LM Studio (MLX)** | ~0.8-1.0x | Ease of use, auto model mgmt | asiai.dev |
| **llama.cpp** | ~0.5-0.7x decode | Long context (flash attention) | antekapetanovic.com |
| **Ollama (llama.cpp)** | ~0.3-0.5x decode | Simplicity, model library | antekapetanovic.com |
| **Ollama (MLX, v0.19+)** | ~0.7-0.9x | Auto-routing MLX/GGUF | ollama.com/blog |

**Key insight:** oMLX wins for repeated/agentic workloads due to SSD KV cache (30-90s TTFT → 1-3s on cache hit). llama.cpp wins for very long context (30k+) due to flash attention.

## Community Settings Comparison

### Official Qwen3.5 Recommendations vs Your Settings

| Parameter | Qwen Official (Non-Thinking) | Your 9B | Your 35B-A3B | Your gpt-oss |
|-----------|------------------------------|---------|-------------|-------------|
| temperature | 0.7 (general), 1.0 (reasoning) | **0.6** | **0.7** | **1.0** |
| top_p | 0.8 (general), 1.0 (reasoning) | **0.95** | **0.8** | **1.0** |
| top_k | 20 (general), 40 (reasoning) | **20** | **20** | none |
| min_p | 0.0 | not set | not set | not set |
| presence_penalty | 1.5 | not set | not set | 0.0 |

### Unsloth Coding Agent Recommendation vs Yours

| Parameter | Unsloth Coding | Your 9B | Your 35B-A3B |
|-----------|---------------|---------|-------------|
| temperature | 0.6 | **0.6** (match!) | 0.7 |
| top_p | 0.95 | **0.95** (match!) | 0.8 |
| top_k | 20 | **20** (match!) | **20** (match!) |
| min_p | 0.0 | not set | not set |

**Finding:** Your 9B settings perfectly match Unsloth's coding recommendation. Your 35B-A3B is slightly more conservative (lower top_p). Consider testing top_p=0.95 on 35B-A3B.

### Settings Not Yet Tested (from Community)

1. **presence_penalty = 1.5** — Qwen official recommends for reducing repetition in long outputs
2. **min_p** — Not currently used; some community members report better results than top_k
3. **top_k = 40** — Qwen recommends for reasoning tasks (you use 20)
4. **KV cache quantization (kv4)** — 3.2x more context capacity at zero performance cost (from MLX GH discussion)

## Key Gaps Identified

1. **No community model_settings.json sharing** — oMLX users don't typically export/share configs
2. **Your gpt-oss-20b outperforms Ollama users by 28%** — oMLX advantage confirmed
3. **Your 35B-A3B is competitive** — 60 tok/s vs 45-55 community estimates
4. **Opus-Distilled numbers are close to raw mlx-lm** — minimal oMLX overhead
5. **Long context performance untested** — Community reports MLX degrades at 30k+ vs llama.cpp with flash attention
6. **No tool-calling benchmarks in community** — Gap across all sources

## Suggested Experiments (from Community Insights)

1. Test `presence_penalty=1.5` on Qwen models (official recommendation)
2. Test `top_p=0.95` on 35B-A3B (match Unsloth coding config)
3. Test `top_k=40` for reasoning/eval tasks
4. Test `min_p` parameter (may outperform top_k)
5. Enable KV cache quantization (kv4) for longer context benchmarks
6. Benchmark at 16k and 32k context to measure degradation curve
7. Compare gpt-oss-20b with halley-ai MLX-4bit-gs32 variant (80-90 tok/s claimed)

## Sources

- oMLX community benchmarks: https://omlx.ai/benchmarks (59,118 submissions)
- MLX community models: https://huggingface.co/mlx-community
- SQL benchmark leaderboard: https://sql-benchmark.nicklothian.com/
- MLX vs llama.cpp analysis: https://antekapetanovic.com/blog/qwen3.5-apple-silicon-benchmark/
- MLX ecosystem analysis: https://yage.ai/share/mlx-apple-silicon-en-20260331.html
- Qwen3.5 official settings: https://huggingface.co/Qwen/Qwen3.5-27B
- Unsloth coding settings: https://unsloth.ai/docs/models/qwen3.5
- Community benchmarks: https://github.com/ivanfioravanti/benchmarks_llm_silicon
- M4 Pro vs M2 Max: https://medium.com/@andreask_75652/
- Ollama MLX integration: https://ollama.com/blog/mlx
- KV cache quantization: https://github.com/ml-explore/mlx/discussions/3134
