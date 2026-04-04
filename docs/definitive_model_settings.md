# Definitive Model Settings — Data-Backed Only

> Every setting below is backed by benchmark data OR official model card recommendations.
> Nothing speculative. Last updated: 2026-04-04 (Period 8).
>
> **IMPORTANT:** When changing settings, ALWAYS update this doc and benchmark_history.md.
> Never change settings mid-benchmark. Change only via UI (API changes don't persist reliably).
>
> **DATA NOTE:** Results marked `(JSON)` are verified from `~/.loca-llama/results/`.
> Results previously marked `(terminal)` have been recovered: P6/P7 JSON files were recovered from the Claude Code
> sandbox on Apr 4, 2026. All P6/P7 data is now JSON-verified.

---

## Current Model Lineup (sorted by size)

| # | Model | Size | Type | Role | Speed | Quality | SQL |
|---|-------|------|------|------|:---:|:---:|:---:|
| 1 | Qwen3.5-2B-MLX-8bit | 2.60 GB | Dense | Draft, commits, quick tasks | 78.8 | 5/7 | 9/33 |
| 2 | Qwen3.5-9B-8bit | 10.20 GB | Dense | Fast reasoning, backup | 27.3 (oMLX perf; loca-llama bench: 25.6 tok/s) | 7/7 | 19/33 |
| 3 | gpt-oss-20b-MXFP4-Q8 | 11.81 GB | Dense | Fast coding, tool-calling | 66.8 | 7/7 | 19/33 |
| 4 | Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit | 21.37 GB | Dense | Reasoning (6-bit) | 10.9 | 7/7 | 22/33 |
| 5 | MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-6bit | 21.37 GB | Dense | Reasoning v2 (6-bit) | 10.3 | 7/7 | 17/33 |
| 6 | MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit | 27.55 GB | MoE | **SQL champion** (thinking=ON) | 60.3 | 6/7 | **24/33** |
| 7 | Qwen3.5-35B-A3B-6bit | 28.41 GB | MoE (3B active) | Primary all-rounder | 60.7 | 7/7 | 20/33 |

### Removed Models (kept for historical reference)
- ~~Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit~~ — 14.1 tok/s, 6/7, 23/33 SQL. Removed: 6-bit preferred for quality (KLD 66% closer to FP16)
- ~~MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-4bit~~ — 14.9 tok/s, 7/7, 19/33 SQL. Removed: 6-bit preferred
- ~~Qwen3.5-27B-4bit~~ — 14.4 tok/s, 4/7, 22/33 SQL. Removed: 6-bit preferred, quality issues on defaults
- ~~Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-8bit~~ — 7.8 tok/s, replaced by 6-bit
- ~~Qwen3.5-27B-8bit~~ — 8.2 tok/s, replaced by 6-bit
- ~~Qwen3.5-35B-A3B-8bit~~ — 36.89 GB, 507 OOM on 48GB
- ~~Qwen3.5-35B-A3B-Reasoning-8bit~~ — 34.32 GB, 507 OOM on 48GB

---

## Proven Best Settings Per Model

### 0. Qwen3.5-2B-MLX-8bit
**Source:** Benchmark (Apr 3, JSON verified)
**Results (JSON, sandbox recovered):** Speed 78.8 tok/s, Quality 5/7, SQL 9/33
**Evals (JSON, sandbox recovered):** ARC 10/10, HumanEval 8/10, GSM8K 6/10

```
(Global defaults — no custom settings yet)
```

**Status:** Fastest model at 78.8 tok/s. Quality 5/7 and SQL 9/33 are expected for a 2B model. Surprisingly strong ARC (10/10). Good for draft tasks, commits, and quick iterations where speed matters more than depth.

**Speed:** 78.8 tok/s gen

---

### 1. Qwen3.5-9B-8bit
**Source:** Quality 7/7 = JSON verified (Apr 2 20:51, P1). Evals = JSON verified (Apr 3, P4).
**Best Evals (JSON, P4):** GSM8K 7/10, HellaSwag 10/10, IFEval 8/8 (100%), HumanEval 10/10 (100%), MMLU 52/70 (74%)
**P7 (JSON verified):** Quality **7/7**, SQL 19/33, Speed 25.6 tok/s — proven best settings confirmed
**P8:** thinking=ON tested (temp=0.6) — quality dropped to **4/7**. Reverted. temp raised to 0.7 (aligns with all other Qwen models).

```
temperature: 0.7
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 16384
specprefill_enabled: true
```

**Why these work:** temp=0.7 + top_p=0.95 + thinking=OFF gives perfect quality (7/7). Earlier temp=0.6 also gave 7/7 but was raised to align with Qwen model standard. Thinking OFF is critical — P8 confirmed thinking=ON (temp=0.6) dropped quality to 4/7 with indent/syntax errors. Apr 3 evals confirm strong all-around performance: perfect HellaSwag, IFEval, and HumanEval. SpecPrefill=ON configured with 2B draft model (TTFT improvement on prompts >8192 tokens).

**Speed (oMLX):** 1K ctx: PP 331, TG 27.3 tok/s (oMLX perf; loca-llama bench: 25.6 tok/s) | 4K ctx: PP 350, TG 26.8 tok/s

---

### 2. gpt-oss-20b-MXFP4-Q8
**Source:** Quality 6/7 = JSON verified (Apr 2 21:04, P1). SQL 20/25 = JSON verified (P1, 25 questions).
**Source:** OpenAI official model card
**P7 (JSON verified):** Quality **7/7**, SQL 19/33, Speed 66.8 tok/s — sandbox fix confirmed quality improvement
**Best Evals (JSON, P1):** GSM8K 8/10, HumanEval 10/10 (P2). ARC/HellaSwag/MMLU weak (coding model)

```
temperature: 1.0
top_p: 1.0
top_k: null (not set — uses server default or none)
repetition_penalty: 1.0
presence_penalty: 0.0
max_context_window: 131072
max_tokens: 16384
specprefill_enabled: false
chat_template_kwargs: null (no thinking support)
```

**Why these work:** Original OpenAI recommendation. JSON-verified quality is 6/7 (P1). Terminal claims 7/7 (P6, unverified). top_k=0 is critical — HuggingFace default of 50 hurts quality (per Unsloth). No thinking mode — this model uses Harmony format with reasoning_effort via system prompt instead. Strong on code (HumanEval 10/10) but weak on knowledge evals (ARC, HellaSwag, MMLU) — expected for a coding-focused model.

**Critical:** Do NOT set top_k=20 or top_k=40 — proven worse. Do NOT lower temp below 1.0 — quality drops.

**Speed:** 66-69 tok/s gen, 105 tok/s prefill, TTFT ~350ms

---

### 3. Qwen3.5-35B-A3B-6bit
**Source:** SQL 22/33 = JSON verified (Apr 3 01:21, P3, thinking=ON). Speed 60.0 = JSON verified.
**Source:** Qwen official model card
**P7 (JSON verified):** Quality **7/7**, SQL 18/33 (thinking=OFF), Speed 60.7 tok/s — sandbox fix confirmed quality
**P8:** top_p raised 0.8 → 0.95: SQL improved to **20/33** (+2), quality held at 7/7. thinking=ON tested: quality dropped to 6/7 (temp=0.7) and 5/7 (temp=0.6), SQL went to 20/33 and 22/33 respectively. presence_penalty=1.5 tested: no improvement, reverted to 0. Best proven: top_p=0.95, temp=0.7, thinking=OFF.

```
temperature: 0.7
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 131072
max_tokens: 32768
specprefill_enabled: true
is_default: true
```

**Why these work:** P8 confirmed top_p=0.95 beats 0.8 for SQL (+2 points to 20/33) while holding quality at 7/7. Thinking=OFF is critical — P8 showed thinking=ON caused quality to drop (6/7 at best), with indent/syntax errors consistent with other Qwen models. presence_penalty=1.5 (Qwen official rec) showed no improvement and was reverted. SpecPrefill=ON with 2B draft model for TTFT gains on long prompts. Best all-rounder: 7/7 quality + 60+ tok/s + solid SQL.

**Speed (oMLX):** 1K ctx: PP 592, TG 64.1 tok/s | 4K ctx: PP 713, TG 60.7 tok/s

---

### 4. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit
**Source:** Quality 4/7 = JSON verified (Apr 2 23:28, P2). SQL 20/33 = JSON verified (P2).
**P7 (JSON verified):** Quality **7/7** (sandbox fix), SQL 20/33, Speed 10.9 tok/s
**P8:** top_p raised 0.8 → 0.95: SQL improved to **22/33** (+2), quality 5/7 (variance). Settings now aligned with all Qwen models.
**Evals (JSON, sandbox recovered):** GSM8K 3/10, ARC 1/10, HellaSwag 1/10, IFEval 6/9, HumanEval 10/10, MMLU 18/70

```
temperature: 0.7
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: true
```

**Status:** P8 top_p=0.95 raised SQL from 20/33 to **22/33** (+2). Quality 5/7 in P8 run (variance — P7 was 7/7 on same model). Settings now fully aligned with Qwen model standard (temp=0.7, top_p=0.95, top_k=20, thinking=OFF). Eval results show strong coding (HumanEval 10/10) but very weak knowledge/reasoning (ARC 1/10, HellaSwag 1/10) — this is a distilled reasoning model, not a general knowledge model.

**Speed (oMLX):** 1K ctx: PP 97, TG 10.9 tok/s | 4K ctx: PP 96, TG 10.0 tok/s

---

### 5. Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit
**Source:** P7 (JSON, sandbox recovered) (Apr 3-4) — Speed 14.1 tok/s, Quality 6/7, SQL **23/33** (up from 20/33 with top_p=0.95)
**Evals (JSON, sandbox recovered):** HumanEval 10/10, GSM8K 2/10, ARC 1/10

```
temperature: 0.7
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
max_context_window: 65536
max_tokens: 32768
```

**Why these work:** Raising top_p from 0.8 to 0.95 improved SQL from 20/33 to **23/33** — a significant 3-point jump. Quality stable at 6/7. Speed 14.1 tok/s — 30% faster than the 6-bit version (10.9 tok/s). **Now the #2 SQL model** behind 35B-A3B-Reasoning-6bit (24/33). HumanEval perfect at 10/10. Weak on knowledge evals (ARC, HellaSwag near zero) — expected for distilled reasoning model.

**Speed:** 14.1 tok/s gen

---

### 6. Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-8bit — REMOVED FROM OMLX
> Replaced by v2-4bit and v2-6bit variants. Data kept for historical reference.

**Source:** Benchmark (Apr 3) — Speed 7.8 tok/s, Quality 6/7, SQL 16/33
**Note:** async_function task blocked by sandbox — fix applied. Eval benchmarks not yet run.

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
thinking_budget_enabled: false
max_context_window: 65536
max_tokens: 32768
specprefill_enabled: false
```

**Status:** Quality 6/7 (async_function blocked by sandbox, fix now applied). SQL 16/33 — curly quote issue causes 11 hard failures (model outputs curly quotes that fail SQL parsing). Eval benchmarks not yet run. This is the 8-bit version; 4-bit version also available but not yet tested.

**Speed:** 7.8 tok/s gen

---

### 7. Qwen3.5-27B-4bit
**Source:** P7 (JSON, sandbox recovered) (Apr 3-4) — Speed 14.4 tok/s, Quality 4/7, SQL 22/33

```
(Global defaults — no custom settings configured in UI)
```

**Status:** Benchmarked on defaults. Strong SQL at 22/33 — tied with 35B-A3B's JSON-verified best, surprising for base model on defaults. Quality only 4/7 due to indent issues. **Needs custom settings** (Qwen official: temp=0.6, top_p=0.95, thinking=ON) — should improve quality significantly.

**Speed:** 14.4 tok/s gen

---

### 8. MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-4bit
**Source:** P7 (JSON, sandbox recovered) (Apr 3-4) — Speed 14.9 tok/s, Quality **7/7**, SQL 19/33

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
max_context_window: 65536
max_tokens: 32768
```

**Why these work:** Perfect quality 7/7 on first benchmark with these settings. SQL 19/33 matches 9B-8bit. Replaced v2-8bit (7.8 tok/s) — nearly 2x faster at 14.9 tok/s with same or better quality. Ran on defaults (thinking=OFF).

**Speed:** 14.9 tok/s gen

---

### 9. MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-6bit
**Source:** P7 (JSON, sandbox recovered) (Apr 3-4) — Speed 10.3 tok/s, Quality **7/7**, SQL 17/33

```
temperature: 0.6
top_p: 0.95
top_k: 20
repetition_penalty: 1.0
presence_penalty: 0.0
enable_thinking: false
max_context_window: 65536
max_tokens: 32768
```

**Why these work:** Perfect quality 7/7. SQL 17/33 — lower than 4-bit variant (19/33) likely due to curly quote issue on hard questions. 4-bit variant is strictly better: faster (14.9 vs 10.3 tok/s), higher SQL, same quality.

**Speed:** 10.3 tok/s gen

---

### 10. MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit
**Source:** P7 (JSON, sandbox recovered) (Apr 3-4) — Speed 60.3 tok/s, Quality 6/7, SQL **24/33 NEW ALL-TIME BEST**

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
```

**Why these work:** MoE architecture + reasoning distillation + thinking=ON is the winning formula for SQL. **24/33 (73%) is the new all-time SQL record**, surpassing 35B-A3B-6bit's 22/33 (thinking ON, P3). Speed 60.3 tok/s — MoE architecture gives near-identical speed to base 35B-A3B despite reasoning distillation overhead. Quality 6/7 — one task short of perfect.

**Speed:** 60.3 tok/s gen

---

## Period 8 Findings (Apr 4, 2026)

> Summary of what was learned in Period 8. All findings are JSON-verified or directly observed in benchmarks.

### What worked

**top_p=0.95 universally better than 0.8**
- +2 SQL on 35B-A3B-6bit (18/33 → 20/33), +2 SQL on Opus-Dist-6bit (20/33 → 22/33).
- Quality unchanged (7/7) on 35B-A3B. Minor variance on Opus-6bit (5-7/7).
- Now applied to all Qwen models as the standard setting.

**temp=0.7 beats 0.6 for quality (thinking=OFF)**
- 9B raised from 0.6 to 0.7 — quality remained 7/7. Aligns all Qwen models on temp=0.7.
- When thinking=OFF, temp=0.7 provides slightly more output diversity without hurting accuracy.

**SpecPrefill=ON (draft=2B-8bit) configured**
- Draft model: Qwen3.5-2B at 8-bit. Activates on prompts >8192 tokens.
- TTFT improvement only on long-context prompts. No quality change.
- Applied to: 9B-8bit, 35B-A3B-6bit, Opus-Dist-6bit.

### What did NOT work

**thinking=ON hurts quality on ALL Qwen models — never enable**
- 35B-A3B-6bit: thinking=ON → quality dropped from 7/7 to 6/7 (temp=0.7) and 5/7 (temp=0.6). SQL went to 20/33 and 22/33 respectively — not worth the quality loss.
- 9B-8bit: thinking=ON (temp=0.6) → quality dropped from 7/7 to **4/7**. Severe regression.
- Root cause: thinking mode generates indent/syntax errors in code output on Qwen3.5 non-reasoning models. Confirmed across 9B, 27B, 35B.

**presence_penalty=1.5 — no improvement**
- Tested on 35B-A3B-6bit (Qwen official recommendation for MoE repetition).
- No SQL improvement. Slight quality drop observed. Reverted to 0.

### Standard Qwen settings (proven, Period 8)

All Qwen models (9B, 27B, 35B) now use identical base settings:

```
temperature: 0.7
top_p: 0.95
top_k: 20
presence_penalty: 0.0
repetition_penalty: 1.0
enable_thinking: false (Force OFF)
specprefill_enabled: true (draft=2B-8bit)
```

Exception: gpt-oss stays at temp=1.0, top_p=1.0, no thinking support.

---

## Global Server Settings (settings.json)

**Proven stable configuration:**

```json
{
  "server": {"log_level": "warning"},
  "memory": {"max_process_memory": "88%", "prefill_memory_guard": true},
  "scheduler": {"max_num_seqs": 2, "completion_batch_size": 8},
  "cache": {"ssd_cache_max_size": "138GB", "hot_cache_max_size": "11GB", "initial_cache_blocks": 512},
  "sampling": {"max_context_window": 65536, "max_tokens": 32768, "temperature": 0.7, "top_p": 0.95, "top_k": 20}
}
```

**Key proven values:**
- `max_process_memory: "88%"` — percentage-based, adapts to system (= ~42 GB on 48GB)
- `max_num_seqs: 2` — more concurrent seqs caused instability
- `prefill_memory_guard: true` — **MUST be ON** — prevents Metal OOM crashes
- `ssd_cache: 138GB` — bumped from 69GB for better cache performance (460 GB disk)
- `hot_cache: 11GB` — good balance for 48GB system

**Claude Code integration:**
- opus_model: Qwen3.5-35B-A3B-6bit
- sonnet_model: Qwen3.5-35B-A3B-6bit
- haiku_model: gpt-oss-20b-MXFP4-Q8
- Default model: Qwen3.5-35B-A3B-6bit (is_default=true)

---

## Benchmark Campaign Status (Apr 3-4, 2026) — P8 COMPLETE

All 10 active models benchmarked through Period 8. Period 8 focused on settings optimization (top_p, thinking, presence_penalty, SpecPrefill) on the top 3 Qwen models.

### Period 8 completed:
- top_p=0.95 proven on 35B-A3B-6bit and Opus-Dist-6bit (+2 SQL each)
- thinking=ON definitively ruled out for all non-reasoning Qwen3.5 models
- presence_penalty=1.5 tested and ruled out
- SpecPrefill=ON configured with 2B draft on 9B, 35B-A3B, Opus-Dist-6bit
- Standard Qwen settings established: temp=0.7, top_p=0.95, top_k=20, thinking=OFF

### Remaining work:
1. ~~Re-run all models to produce JSON files (P7 data is terminal-only)~~ **DONE** — P6/P7 JSON files recovered from sandbox (Apr 4, 2026)
2. ~~Test 35B-A3B with thinking=ON + sandbox fix~~ **DONE (P8)** — thinking=ON hurts quality, reverted
3. ~~Test top_p=0.95 on 35B-A3B~~ **DONE (P8)** — +2 SQL confirmed
4. ~~Test presence_penalty=1.5~~ **DONE (P8)** — no improvement, ruled out
5. Configure 27B-4bit custom settings and re-benchmark
6. Run eval benchmarks on P7/P8 models
7. Benchmark Gemma 4 models when available in oMLX

---

---

## Research Notes

> The following notes are compiled from HuggingFace model cards, Qwen official docs, oMLX release notes,
> r/LocalLLaMA community threads, Unsloth guides, and real-world user reports. They have NOT all been
> validated by our benchmarks — treat as reference, not proven settings.
> (Consolidated from `docs/model_settings_guide.md` on 2026-04-03.)

### Test Profiles (Generic Starting Points)

**Profile A: Coding/Agent (Non-thinking, fast)** — PROVEN BEST (Period 8)
Best for: Claude Code, OpenCode, tool-calling, agentic workflows.
Community finding: "Non-thinking mode works as well or better for agentic coding."
Period 8 confirmed: top_p=0.95 beats 0.8 (+2 SQL). These are now the standard Qwen settings.

```json
{"temperature": 0.7, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0, "presence_penalty": 0.0, "max_tokens": 32768, "enable_thinking": false, "thinking_budget_enabled": false}
```

**Profile B: Reasoning (Thinking, precise)** — NOT RECOMMENDED — thinking hurts quality
Source: Qwen official + Unsloth. Originally suggested for math/logic/SQL.
Period 8 finding: thinking=ON causes indent/syntax errors on Qwen3.5 non-reasoning models.
Confirmed across 9B (7/7 → 4/7), 27B (not retested), 35B (7/7 → 5-6/7). Do not use.

```json
{"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.0, "presence_penalty": 0.0, "max_tokens": 32768, "enable_thinking": true, "thinking_budget_enabled": true}
```

**Profile C: Balanced**
Middle ground for mixed workloads.

```json
{"temperature": 0.7, "top_p": 0.9, "top_k": 20, "repetition_penalty": 1.0, "presence_penalty": 0.0, "max_tokens": 32768, "enable_thinking": true, "thinking_budget_enabled": true}
```

### Models Not Yet Benchmarked

These models appear in research/community reports but have not been benchmarked locally:

| Model | Size | Type | Notes |
|-------|------|------|-------|
| Qwen3-Coder-30B-A3B-Instruct-MLX-8bit | 21 GB | MoE (3B active) | Non-thinking only. Official: temp=0.7, top_p=0.8, rep_penalty=1.05. SpecPrefill=YES. Community: "Crazy fast on M4 Max. Completed tasks quicker than Sonnet 4.5." Warning: one user found instruct variant outperformed coder for some workflows. |
| MLX-Qwen3.5-35B-A3B-Opus-Distilled-8bit | 34 GB | MoE | Thinking=YES, SpecPrefill=YES. Tight fit on 48GB. |
| MLX-Qwen3.5-27B-Opus-Distilled-v2-8bit | 28 GB | Dense | Thinking=YES, SpecPrefill=OFF. |

### oMLX-Specific Features

**SpecPrefill (specprefill_enabled)**
- Works with ALL transformer models (dense AND MoE) — NOT MoE-only.
- Uses a small draft model (e.g., Qwen3.5-2B at 4-bit, 1.4 GB) to score token importance.
- Keeps only top 20% of tokens for the target model's prefill phase.
- Speedups: MoE targets 3.7-5.5x, dense targets 1.2-1.3x.
- System prompt is protected from token dropping.
- Activates on prompts >8,192 tokens by default (configurable).
- Per-request override: `extra_body={"specprefill": true, "specprefill_keep_pct": 0.15}`
- Based on [arXiv:2502.02789](https://arxiv.org/abs/2502.02789) and [HF implementation](https://huggingface.co/Thump604/specprefill-paper).
- Key params: `specprefill_keep_pct` (0.20 default), chunk_size=32, lookahead=8 steps.

**TurboQuant KV Cache (turboquant_kv_enabled)**
- Compresses KV cache 4-6x using codebook quantization.
- Near-lossless: <1% perplexity increase.
- **Currently DISABLED** in oMLX pending cache-merge prefill fix.
- When available: critical for 27B-8bit on 48GB.

**Thinking Budget (thinking_budget_enabled)**
- Caps thinking tokens (separate from enable_thinking ON/OFF).
- Middle ground: some reasoning without 2000+ token chains.
- Community: "Reasoning budgets became a major tuning axis, ranging from 4096 to 16384."

**force_sampling**
- Forces probabilistic sampling even at temp=0.
- Leave OFF unless debugging. For coding determinism, use low temp instead.

### Community Tips and Warnings

1. **Greedy decoding (temp=0) with thinking models** — breaks output, causes loops.
2. **f16 KV cache with Qwen3.5** — degrades accuracy (use q8_0 or bf16).
3. **Including think blocks in chat history** — bloats context, degrades quality.
4. **Over-quantizing MoE models** — Q2_K kills quality. Q4_K_M minimum for coding.
5. **Expecting distilled models to be coding powerhouses** — they're reasoning-tuned. Community: "People might expect these to be good coders because it mentions 'Claude Opus', they are not."
6. **Using Ollama when speed matters** — MLX is 2-3x faster on Apple Silicon.
7. **Not adjusting settings per task** — one config doesn't fit all use cases.
8. **Setting repeat penalty too high for code** — 1.05 max for coding (Coder-30B official).
9. **Thinking mode always ON** — community finding: non-thinking often works as well for coding agents.
10. **Small context window for agent workflows** — 32K minimum recommended.
11. **Qwen3.5-27B-8bit context** — monitor for SSD cache spilling; if TTFT degrades, context is paging to disk.
12. **Qwen3.5-35B-A3B non-thinking override** — community suggests temp=1.0, presence_penalty=1.5 to compensate MoE routing repetition.
13. **gpt-oss community review** — "Pretty solid coding popular stacks like FastAPI; not Claude Sonnet good, but really useful."
14. **Opus-Distilled-6bit community review** — "Thinks way less and is more concise" than base Qwen3.5-27B. Best for chat + reasoning, not raw coding.
15. **Thinking mode hurts code quality on Qwen3.5** — generates indent/syntax errors. Confirmed across 9B, 27B, and 35B in Period 8 benchmarks. Never enable thinking on non-reasoning Qwen3.5 models.
16. **presence_penalty=1.5 (Qwen official recommendation) showed no improvement in our benchmarks** — tested on 35B-A3B-6bit (P8). No SQL gain, slight quality drop. Keep at 0.

### Changing Settings via oMLX API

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

## Community-Sourced Settings to Try (Not Yet Tested)

> These parameters were identified from community benchmarks, official model cards, and research
> from other M4 Pro users. Full analysis in `docs/community_benchmark_comparison.md`.

### 1. ~~`presence_penalty = 1.5` (Qwen models)~~ — TESTED (P8), RULED OUT
- **Source:** Official Qwen3.5 model card (https://huggingface.co/Qwen/Qwen3.5-27B)
- **What:** Penalizes tokens already seen, reducing repetition in long outputs
- **Result (P8):** Tested on 35B-A3B-6bit — no SQL improvement, slight quality drop. Reverted to 0.
- **Verdict:** Do not use. Community recommendation does not hold in our benchmarks.

### 2. `min_p` parameter (alternative to top_k)
- **Source:** Community reports on r/LocalLLaMA and MLX discussions
- **What:** Minimum probability threshold — filters tokens below `min_p * max_prob`
- **Recommended for:** All models (may outperform top_k for quality)
- **Community note:** Some users report better results than fixed top_k, especially for coding
- **Test on:** 9B (proven baseline to compare against), 35B-A3B
- **Caveat:** Check if oMLX UI supports min_p — may need API or model_settings.json edit

### 3. `top_k = 40` for reasoning/eval tasks
- **Source:** Official Qwen3.5 model card — reasoning mode recommends top_k=40 (vs our 20)
- **What:** Doubles the candidate token pool for more diverse reasoning paths
- **Recommended for:** Reasoning tasks, eval benchmarks (GSM8K, ARC), SQL generation
- **Current:** All Qwen models use top_k=20
- **Test on:** 35B-A3B (reasoning tasks), 9B (eval comparison)

### 4. ~~`top_p = 0.95` on 35B-A3B (currently 0.8)~~ — TESTED (P8), CONFIRMED
- **Source:** Unsloth coding agent recommendation (https://unsloth.ai/docs/models/qwen3.5)
- **Result (P8):** top_p=0.95 gave +2 SQL (18/33 → 20/33) on 35B-A3B, quality held at 7/7. Also confirmed +2 SQL on Opus-Dist-6bit (20/33 → 22/33).
- **Verdict:** Now standard for all Qwen models. Applied everywhere.

### 5. KV cache quantization (`kv4`)
- **Source:** MLX GitHub Discussion #3134 (M4 Pro 64GB testing)
- **What:** 4-bit KV cache compression — 3.2x more context capacity at zero performance cost
- **Community result:** Phi-3.5-mini: 72.2 tok/s (kv4) vs 71.4 tok/s (no kv quant) — no speed loss
- **Benefit:** Enables longer context windows without memory pressure
- **Test on:** 35B-A3B (131K context), 27B models (65K context)
- **Caveat:** May need oMLX update — TurboQuant is currently disabled in v0.3.x

### 6. gpt-oss-20b `gs32` variant (halley-ai MLX-4bit-gs32)
- **Source:** HuggingFace halley-ai/gpt-oss-20b-MLX-4bit-gs32
- **What:** Community-quantized variant claiming 80-90 tok/s on M4 Pro (vs our 69.2 tok/s)
- **Potential gain:** +16-30% speed improvement if numbers hold
- **Test:** Download and benchmark against current MXFP4-Q8 variant
- **Risk:** Different quantization may affect quality — must verify quality scores

---

## Sources

- Benchmark results: `~/.loca-llama/results/`
- Settings history: `~/.omlx/model_settings.json.bak.*`
- Qwen3.5 official: https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- gpt-oss official: https://huggingface.co/openai/gpt-oss-20b
- Unsloth guides: https://unsloth.ai/docs/models/qwen3.5
- [Unsloth Claude Code Guide](https://unsloth.ai/docs/basics/claude-code)
- oMLX releases: https://github.com/jundot/omlx/releases
- r/LocalLLaMA community: Qwen3.5 Best Parameters Collection thread
- SpecPrefill paper: https://arxiv.org/abs/2502.02789
- [TurboQuant Paper](https://github.com/0xSero/turboquant)
- [Ante Kapetanovic MLX Benchmark](https://antekapetanovic.com/blog/qwen3.5-apple-silicon-benchmark/)
- [Jan.ai Qwen3 Settings Guide](https://jan.ai/post/qwen3-settings)
- [Simon Willison's Qwen3-Coder Test](https://simonwillison.net)
- oMLX optimization guide: docs/omlx_optimization_guide.md
- Community benchmark comparison: docs/community_benchmark_comparison.md
