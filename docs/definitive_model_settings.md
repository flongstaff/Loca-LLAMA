# Definitive Model Settings — Data-Backed Only

> Every setting below is backed by benchmark data OR official model card recommendations.
> Nothing speculative. Last updated: 2026-04-03.
>
> **IMPORTANT:** When changing settings, ALWAYS update this doc and benchmark_history.md.
> Never change settings mid-benchmark. Change only via UI (API changes don't persist reliably).

---

## Final Model Lineup (sorted by size)

| # | Model | Size | Type | Role |
|---|-------|------|------|------|
| 1 | Qwen3.5-2B-MLX-8bit | 2.5 GB | Dense | Draft, commits, quick tasks |
| 2 | Qwen3.5-9B-8bit | 9.7 GB | Dense | Fast reasoning, backup |
| 3 | gpt-oss-20b-MXFP4-Q8 | 11 GB | Dense | Fast coding, tool-calling |
| 4 | Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit | 14.1 GB | Dense | Reasoning (downloading) |
| 5 | MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-4bit | ~15 GB | Dense | Reasoning v2 (downloading) |
| 6 | Qwen3.5-27B-4bit | ~15 GB | Dense | General (pending download) |
| 7 | Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit | 20 GB | Dense | Reasoning (6-bit, slower) |
| 8 | Qwen3.5-27B-8bit | 28 GB | Dense | Deep reasoning (slow, pending 4-bit comparison) |
| 9 | Qwen3.5-35B-A3B-6bit | 27 GB | MoE (3B active) | Primary all-rounder |

**Pending removal:** Qwen3.5-27B-8bit — 8 tok/s is slow. Keeping until 4-bit benchmarked for comparison.

---

## Proven Best Settings Per Model

### 1. Qwen3.5-9B-8bit
**Source:** Benchmark Run 1 (Apr 2 20:51) — Quality 7/7, GSM8K 9/10, ARC 9/10

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 16384
specprefill_enabled: false
```

**Why these work:** temp=0.6 + top_p=0.95 gave perfect quality (7/7) and 9/10 GSM8K. When we changed to temp=0.7 + top_p=0.8 (Profile A), quality dropped to 5/7 and GSM8K to 7/10. Thinking OFF is correct — thinking ON caused 0% eval scores due to parsing, and even after fixing parsing, the original thinking-OFF settings scored higher.

**Speed:** 26 tok/s gen, 75-80 tok/s prefill, TTFT ~490ms

---

### 2. gpt-oss-20b-MXFP4-Q8
**Source:** Benchmark Run 1 (Apr 2 21:04) — Quality 6/7, GSM8K 8/10
**Source:** OpenAI official model card

```
temperature: 1.0
top_p: 1.0
top_k: 0
repetition_penalty: 1.0
presence_penalty: 0.0
max_context_window: 131072
max_tokens: 16384
specprefill_enabled: false
```

**Why these work:** Original OpenAI recommendation. Quality 6/7 (best) vs 4/7 at temp=0.7. GSM8K 8/10 consistent across runs. top_k=0 is critical — HuggingFace default of 50 hurts quality (per Unsloth). No thinking mode — this model uses Harmony format with reasoning_effort via system prompt instead.

**Critical:** Do NOT set top_k=20 or top_k=40 — proven worse. Do NOT lower temp below 1.0 — quality drops.

**Speed:** 66-69 tok/s gen, 105 tok/s prefill, TTFT ~350ms

---

### 3. Qwen3.5-35B-A3B-6bit
**Source:** Benchmark (Apr 3 01:21) — SQL 22/33 (best), Speed 60 tok/s
**Source:** Qwen official model card

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: true
thinking_budget_enabled: true
max_context_window: 131072
max_tokens: 32768
specprefill_enabled: true
```

**Why these work:** Best SQL score (22/33 = 67%) across all models. 60 tok/s generation (MoE advantage). SpecPrefill ON is correct for MoE models. Thinking ON produced best SQL results — quality bench showed 2/7 but this was the parsing bug (now fixed), not the settings.

**Needs re-test:** Quality and eval with parsing fix + thinking ON to get true scores.

**Speed:** 60 tok/s gen, 86.5 tok/s prefill, TTFT ~430ms

---

### 4. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit
**Source:** Benchmark (Apr 2 23:28) — SQL 20/33, Quality 4/7
**Source:** No comparison data for thinking ON vs OFF

```
temperature: 0.7
top_p: 0.8
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: false
```

**Status:** Only tested with thinking OFF. SQL 20/33 (61%) was second-best at the time. No proof that thinking ON would be better — keep current until tested.

**Speed:** 10.9 tok/s gen, 35.7 tok/s prefill, TTFT ~1036ms

---

### 5. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit (DOWNLOADING)
**Source:** oMLX lifetime stats — 13.4 tok/s (30% faster than 6-bit)
**Source:** Previous model_settings showed rep_penalty was optimized from 1.15 → 1.0

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false (start here, test ON later)
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: false
```

**Notes:** 4-bit version of the 6-bit model above. Expect ~13.4 tok/s (vs 10.9 for 6-bit). Community says "6-bit catches subtle bugs that 4-bit misses" — benchmark both.

---

### 6. MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-4bit (DOWNLOADING)
**Source:** oMLX lifetime stats on v2-8bit — 13.7 tok/s, 66% cache hit

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: true (reasoning model)
thinking_budget_enabled: true
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: false
```

**Notes:** This is a "Reasoning" distillation (different from the standard "Distilled"). The 8-bit version had thinking=ON in settings. 4-bit should be ~15 tok/s.

---

### 7. Qwen3.5-27B-4bit (PENDING DOWNLOAD)
**Source:** oMLX lifetime stats — 13.6 tok/s (2 requests only)
**Source:** Qwen official recommendations

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: true
thinking_budget_enabled: true
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: false
```

---

## Global Server Settings (settings.json)

**Proven stable configuration:**

```json
{
  "server": {"log_level": "warning"},
  "memory": {"max_process_memory": "44GB", "prefill_memory_guard": true},
  "scheduler": {"max_num_seqs": 2, "completion_batch_size": 8},
  "cache": {"ssd_cache_max_size": "69GB", "hot_cache_max_size": "8GB", "initial_cache_blocks": 512},
  "sampling": {"max_context_window": 65536, "max_tokens": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
}
```

**Key proven values:**
- `max_num_seqs: 2` — more concurrent seqs caused instability
- `prefill_memory_guard: true` — **MUST be ON** — prevents Metal OOM crashes
- `ssd_cache: 69GB` — user preference for better cache performance
- `hot_cache: 8GB` — good balance for 48GB system

---

## Benchmark Campaign Plan

### Order (smallest → largest):
1. Qwen3.5-2B-MLX-8bit (2.5 GB) — quick baseline
2. Qwen3.5-9B-8bit (9.7 GB) — proven settings
3. gpt-oss-20b-MXFP4-Q8 (11 GB) — proven settings
4. Qwen3.5-27B-Opus-Distilled-4bit (14.1 GB) — new model
5. MLX-Reasoning-Distilled-v2-4bit (~15 GB) — new model
6. Qwen3.5-27B-4bit (~15 GB) — new model
7. Qwen3.5-27B-Opus-Distilled-6bit (20 GB) — re-test
8. Qwen3.5-35B-A3B-6bit (27 GB) — re-test with parsing fix

### Per model: 5 benchmarks
1. Speed (3 runs)
2. Quality (10 tasks)
3. SQL (33 questions)
4. Eval (GSM8K, ARC, HellaSwag, IFEval, HumanEval, MMLU — 10 samples each)
5. Throughput (4 concurrent, 8 requests)

### Rules:
- **Set all settings ONCE via UI before starting** — no API changes mid-run
- **Memory guard ON** — prevent crashes
- **Run one model at a time** — warm up, benchmark all 5, move to next
- **Never change settings during benchmarks**
- **Log everything** — `bench_all.sh 2>&1 | tee benchmark_log.txt`

---

## What to Fix in UI Before Starting

| Model | Setting | Current | Change To |
|-------|---------|---------|-----------|
| gpt-oss | temp | 0.7 | **1.0** |
| gpt-oss | top_p | 0.8 | **1.0** |
| gpt-oss | top_k | 20 | **0** |
| Memory guard | — | OFF | **ON** |

All other models are already on their proven best settings.

---

## Sources

- Benchmark results: `~/.loca-llama/results/`
- Settings history: `~/.omlx/model_settings.json.bak.*`
- Qwen3.5 official: https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- gpt-oss official: https://huggingface.co/openai/gpt-oss-20b
- Unsloth guides: https://unsloth.ai/docs/models/qwen3.5
- oMLX releases: https://github.com/jundot/omlx/releases
- r/LocalLLaMA community: Qwen3.5 Best Parameters Collection thread
- SpecPrefill paper: https://arxiv.org/abs/2502.02789
- oMLX optimization guide: docs/omlx_optimization_guide.md
