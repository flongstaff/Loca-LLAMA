# Benchmark History & Settings Optimization Log

> Complete record of all benchmark runs, settings changes, and findings.
> M4 Pro 16-core, 48GB RAM, oMLX v0.3.0→v0.3.1. Last updated: 2026-04-03.

---

## oMLX Leaderboard Speed Submissions (Raw Hardware Benchmarks)

These are pure speed tests from oMLX's built-in benchmark tool — no sampling params affect these.
They measure prefill (PP) and token generation (TG) at 1K and 4K context.

### Mar 15 — Initial benchmarks (before any settings optimization)

| Model | Quant | 1k PP | 4k PP | 1k TG | 4k TG | Notes |
|-------|-------|-------|-------|-------|-------|-------|
| 35B-A3B | 6bit | 648.8 | 689.0 | 62.4 | 59.0 | First run |
| 35B-A3B | 6bit | 689.3 | 710.5 | 62.7 | 58.2 | Second run |
| Opus-Distilled-27B | 4bit | 99.7 | 100.3 | 15.3 | 14.6 | |
| Opus-Distilled-27B | 4bit | 100.5 | 101.5 | 15.6 | 14.9 | |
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
Mar 15: 62.4 tok/s (initial)
Mar 26: 41.1 tok/s (wrong settings — dropped 34%)
Mar 26: 46.6 tok/s (partial fix)
Mar 29: 61.9 tok/s (optimized — recovered)
Apr 3:  60.0 tok/s (loca-llama benchmark, thinking ON)
```

---

## Settings Timeline

### Period 1: Original Defaults (Apr 2, 20:51–21:14)
- **Source**: `model_settings.json.original.2026-04-02`
- Settings: thinking=OFF, max_tokens=8192, ctx=131K
- 9B: temp=0.6, top_p=0.95
- gpt-oss: temp=1.0, top_p=1.0, top_k=0

### Period 2: Optimized "opt" (Apr 2, 21:59–23:27)
- **Source**: `model_settings.json.bak.2026-04-02-opt`
- Key changes: thinking=ON, thinking_budget=ON, max_tokens=32768, ctx=65K
- 9B: temp=0.6, top_p=0.95, thinking=ON
- gpt-oss: temp=0.7, top_p=0.95, top_k=40
- Opus-Distilled: thinking=OFF (stayed off), temp=0.6
- 35B-A3B: thinking=ON, temp=0.6, specprefill=OFF
- Global: hot_cache=6GB, ssd_cache=15GB, max_num_seqs=2, max_process_memory=44GB

### Period 3: Opt + API Tweaks (Apr 3, 01:21–04:06)
- Same as opt, plus live API changes
- 35B-A3B: specprefill=ON (enabled via API)
- 27B-8bit: ctx reduced 65K→32K (memory pressure)
- Opus-Distilled: still thinking=OFF

### Period 4: Profile A — Coding/Agent (Apr 3, 13:28–14:15)
- ALL models: thinking=OFF, temp=0.7, top_p=0.8, top_k=20
- Benchmark code fix: reasoning_content parsing added
- Server crashed ~14:15 during gpt-oss eval (IFEval)
- Opus-Distilled and 35B-A3B benchmarks failed (server down)

### Period 5: Final Locked Settings (Apr 3, 14:54 — CURRENT)
- Settings changed ONLY via UI, not API (API changes weren't persisting)
- Memory guard: ON (was OFF — caused Metal OOM crashes)
- Hot cache: 11GB, SSD cache: 69GB
- oMLX v0.3.1 — log_level must be "warning" not "warn"
- Coder-30B removed (incomplete download, 1/7 weight shards)
- Downloading: Opus-Distilled-4bit, Reasoning-v2-4bit, 27B-4bit
- Per-model settings:
  - gpt-oss: temp=1.0, top_p=1.0, top_k=0 (proven best, OpenAI official)
  - 9B: temp=0.6, top_p=0.95, thinking=OFF (proven best, quality 7/7)
  - 35B-A3B: temp=0.7, top_p=0.8, thinking=OFF (Profile A — not proven best, testing)
  - Opus-Distilled-6bit: temp=0.7, top_p=0.8, thinking=ON (first test with thinking ON)
  - Reasoning-v2-8bit: temp=0.6, top_p=0.95, thinking=ON (reasoning model)
  - 27B-8bit: temp=0.6, top_p=0.95, thinking=ON (proven best, quality 6/7)

### Best Known Settings Per Model (DO NOT LOSE)

| Model | Best Settings | Best Result | Source |
|-------|-------------|-------------|--------|
| **9B** | temp=0.6, top_p=0.95, thinking=OFF | Quality **7/7**, GSM8K 9/10, ARC 9/10 | Run 1 (Apr 2 20:51) |
| **gpt-oss** | temp=1.0, top_p=1.0, top_k=0 | Quality **6/7**, GSM8K 8/10, HE 10/10 | Run 1 (Apr 2 21:04) |
| **35B-A3B** | temp=0.6, top_p=0.95, thinking=ON, specprefill=ON | SQL **22/33**, Speed 60 tok/s | Run 1 (Apr 3 01:21) |
| **Opus-Distilled-6bit** | temp=0.7, top_p=0.8, thinking=OFF | SQL **20/33**, Quality 4/7 | Run 1 (Apr 2 23:28) |
| **27B-8bit** | temp=0.6, top_p=0.95, thinking=ON | Quality **6/7** (best overall) | Run 1 (Apr 3 01:51) |

### Settings NOT YET Tested (to do after current benchmarks)
- 35B-A3B with proven best (temp=0.6, thinking=ON) + parsing fix
- Opus-Distilled-6bit with thinking=ON (testing now in Period 5)
- Any 4-bit model (downloading)
- 9B with thinking=ON + parsing fix (Run 2 had parsing bug)

---

## Benchmark Results by Model

### Qwen3.5-9B-8bit (9.7 GB, Dense)

| Run | Date | Settings | Speed | Quality | SQL | Eval | Throughput |
|-----|------|----------|-------|---------|-----|------|------------|
| 1 | Apr 2 20:51 | Period 1 (original) | 26.1 tok/s | **7/7 (100%)** | 12.2 tok/s | GSM8K 9/10, ARC 9/10, HS 10/10, IFE 8/10, MMLU 50/70 | 44.7 tok/s |
| 2 | Apr 2 21:59 | Period 2 (opt, thinking ON) | 25.6 tok/s | 3/7 (43%) | 3.3 tok/s | GSM8K 0/10, ARC 0/10, HS 0/10, IFE 5/9, HE 8/10, MMLU 0/70 | 48.8 tok/s |
| 3 | Apr 3 13:28 | **Profile A** (thinking OFF) + parsing fix | 26.8 tok/s | 5/7 (71%) | 13.3 tok/s | **GSM8K 7/10, ARC 9/10, HS 10/10, IFE 8/8, HE 10/10, MMLU 52/70** | 49.1 tok/s |

**Key findings:**
- Run 1 (original, thinking OFF) had BEST quality: 7/7. This was before thinking was enabled.
- Run 2 (opt, thinking ON) **killed quality scores** — 3/7 quality, all eval 0% — because thinking mode puts output in `reasoning_content` field that benchmarks couldn't parse.
- Run 3 (Profile A + parsing fix) recovered most scores. Quality 5/7 (not 7/7 — `list_comprehension` and `async_function` still fail).
- **Run 1 had the best eval scores overall** (GSM8K 9/10, ARC 9/10) — these were with thinking OFF and the ORIGINAL settings.
- Speed is consistent: 25.6–26.8 tok/s regardless of settings.

### gpt-oss-20b-MXFP4-Q8 (11 GB, Dense)

| Run | Date | Settings | Speed | Quality | SQL | Eval | Throughput |
|-----|------|----------|-------|---------|-----|------|------------|
| 1 | Apr 2 21:04 | Period 1 (original) | ??? (anomalous) | **6/7 (86%)** | 10.4 tok/s | GSM8K 8/10, IFE 7/10 | 76.3 tok/s |
| 2 | Apr 2 23:09 | Period 2 (opt) | 69.2 tok/s | 4/7 (57%) | 12.4 tok/s | GSM8K 7/10, HE 10/10, IFE 7/9 | 78.3 tok/s |
| 3 | Apr 3 13:50 | **Profile A** + parsing fix | 66.7 tok/s | 5/7 (71%) | 55.6 tok/s | GSM8K 8/10, ARC 2/10, HS 2/10 (crashed) | — (crashed) |

**Key findings:**
- Run 1 had best quality (6/7) with original settings (temp=1.0, top_p=1.0).
- Run 2 (opt) reduced quality to 4/7 — changing from temp=1.0→0.7 may have hurt this model.
- Run 3 (Profile A, temp=0.7) got 5/7 quality — better than opt but not as good as original temp=1.0.
- SQL speed dramatically improved with Profile A (55.6 tok/s vs 10-12 tok/s) — likely from thinking OFF producing shorter responses.
- ARC and HellaSwag started scoring (2/10 each) with the parsing fix, but server crashed mid-eval.
- Speed: 66.7–69.2 tok/s stable. Throughput: 76-78 tok/s.
- **Best combo for gpt-oss: temp=1.0, top_p=1.0 (original OpenAI recommendation).**

### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit (20 GB, Dense)

| Run | Date | Settings | Speed | Quality | SQL | Eval | Throughput |
|-----|------|----------|-------|---------|-----|------|------------|
| 1 | Apr 2 23:28 | Period 2 (opt, thinking OFF) | 10.9 tok/s | 4/7 (57%) | 20/33 (61%) | — (stuck on IFEval) | — |
| 2 | Apr 3 14:15 | Profile A (crashed) | — | FAILED | FAILED | FAILED | FAILED |

**Key findings:**
- Only one valid run. Thinking was OFF in both periods (never turned ON).
- SQL score 20/33 (61%) was the best at that time.
- Speed: 10.9 tok/s — slowest after 27B-8bit. Dense 27B at 6-bit is heavy.
- **Thinking should be ON** for this model (it's a reasoning distillation from Claude Opus). Never tested with thinking ON.
- Need fresh benchmark with thinking=ON to see if quality improves.

### Qwen3.5-35B-A3B-6bit (27 GB, MoE 3B active)

| Run | Date | Settings | Speed | Quality | SQL | Eval | Throughput |
|-----|------|----------|-------|---------|-----|------|------------|
| 0 | Mar 26 | Old settings | — | 3/4 (75%) | — | — | — |
| 1 | Apr 3 01:21 | Period 3 (opt+specprefill) | **60.0 tok/s** | 2/7 (29%) | **22/33 (67%)** | IFE 5/9, HE 3/10 | 69.2 tok/s |
| 2 | Apr 3 14:15 | Profile A (crashed) | — | FAILED | FAILED | FAILED | FAILED |

**Key findings:**
- Speed is excellent: 60 tok/s gen, 86.5 tok/s prefill. MoE advantage.
- Quality 2/7 — worst quality score. "No code extracted" on 5/10 tasks due to thinking mode output.
- **SQL 22/33 (67%) — best SQL score across all models.**
- Eval scores poor: HumanEval 3/10 — surprising for a 35B model. May need thinking OFF + parsing fix.
- Never tested with Profile A (crashed before reaching it).
- **Need fresh run with Profile A (thinking OFF + parsing fix) — expect quality and eval to jump significantly.**

### Qwen3.5-27B-8bit (28 GB, Dense)

| Run | Date | Settings | Speed | Quality | SQL | Eval | Throughput |
|-----|------|----------|-------|---------|-----|------|------------|
| 1 | Apr 3 01:51 | Period 3 (opt, thinking ON) | 8.2 tok/s | **6/7 (86%)** | 19/33 (58%) | — (too slow) | — (too slow) |

**Key findings:**
- Best quality score: 6/7 (86%) — only `async_function` failed (code extraction bug).
- Extremely slow: 8.2 tok/s gen, 33.5 tok/s prefill. Memory-constrained at 28GB on 48GB.
- SQL took 2 hours (7392s) at 1 tok/s.
- Many "No valid SELECT statement found" errors on hard SQL — thinking mode wrapping output.
- **Not practical for benchmarking** at this speed. Consider 4-bit quantization (would be ~13.6 tok/s).

---

## oMLX Lifetime Stats (cumulative)

| Model | Requests | Gen tok/s | Prefill tok/s | Cache Hit |
|-------|----------|-----------|---------------|-----------|
| Qwen3.5-2B-6bit | 41 | 102.7 | 1,975 | 36% |
| gpt-oss-20b | 616 | 60.1 | 851 | 63% |
| Qwen3.5-35B-A3B-6bit | 578 | 44.5 | 3,900 | 88% |
| Qwen3.5-9B-8bit | 662 | 25.3 | 445 | 35% |
| Opus-Distilled-4bit | 39 | 13.4 | 150 | 46% |
| Reasoning-Distilled-4bit | 50 | 13.7 | 255 | 66% |
| Opus-Distilled-6bit | 156 | 10.3 | 144 | 0% |
| Qwen3.5-27B-8bit | 113 | 8.1 | 149 | 0% |

---

## Settings Versions Comparison (existing models only)

### settings.json (Period 5 = Current, Apr 3 14:54+)

| Setting | Original (Mar) | Opt (Apr 2) | Period 5 (Current) | Notes |
|---------|---------------|-------------|-------------------|-------|
| cache.hot_cache | 4GB | 6GB | **11GB** | Bumped for better cache hit rates |
| cache.ssd_cache | 15GB | 15GB | **69GB** | Was SATURATED at 15 GB (190 files). See cache evolution below |
| memory.max_process | 40GB | 44GB | **44GB** | |
| sampling.max_ctx | 32768 | 65536 | **131072** | |
| sampling.max_tokens | 8192 | 32768 | **32768** | |
| sampling.temp | 0.7 | 0.6 | **0.6** | |
| sampling.top_p | 0.8 | 0.95 | **0.95** | |
| scheduler.max_num_seqs | 4 | 2 | **2** | Higher caused instability |
| server.log_level | info | info | **warning** | v0.3.1 requires "warning" |
| prefill_memory_guard | OFF | OFF | **ON** | MUST be ON — Metal OOM without it |
| sonnet_model | 35B-A3B | Coder-30B | **35B-A3B** | Coder removed (incomplete download) |

### SSD Cache Evolution (extracted from server logs)

| Date | Files | Size | hot_cache | max_size | Notes |
|------|-------|------|-----------|----------|-------|
| Mar 26 | 0 | 0 B | 6 GB | 15 GB | Fresh start |
| Mar 29 | 7-8 | 447-462 MB | 4 GB | 15 GB | Building up |
| Apr 2 20:51 | **190** | **15.16 GB** | 4 GB | 15 GB | **SATURATED — hit 15 GB limit** |
| Apr 3 01:20 | 251 | 15.32 GB | 10 GB | **69 GB** | Limit increased, room to grow |
| Apr 3 14:38 | (reset) | — | 11 GB | 69 GB | v0.3.1 restart, cache rebuilding |

**Key: SSD cache was saturated at 15 GB by Apr 2** — 190 files, 15.16 GB used against 15 GB max.
New entries were evicting old ones, reducing effectiveness. The bump to 69 GB resolves this.
With ~100 GB disk free, the cache can grow to ~60 GB before needing management.

### model_settings.json (Period 5 = Current)

| Setting | 9B | gpt-oss | 35B-A3B | Opus-6b | Reason-v2-8b | 27B-8bit |
|---------|-----|---------|---------|---------|--------------|----------|
| temp | **0.6** | **1.0** | 0.7 | 0.7 | **0.6** | **0.6** |
| top_p | **0.95** | **1.0** | 0.8 | 0.8 | **0.95** | **0.95** |
| top_k | 20 | **0/None** | 20 | 20 | 20 | 20 |
| thinking | **OFF** | — | **OFF** | **ON** | **ON** | **ON** |
| budget | OFF | OFF | OFF | OFF | OFF | OFF |
| specprefill | OFF | OFF | **OFF** | OFF | OFF | OFF |
| ctx | 65K | 131K | 131K | 65K | 65K | 32K |

**Bold** = proven best or official recommendation. 35B-A3B is on Profile A (testing).

### oMLX Benchmark Submissions (uploaded to omlx.ai)

Speed-only benchmarks submitted via oMLX admin UI. Results at omlx.ai/benchmarks:

| Date | Model | Bench ID | Tests | Status |
|------|-------|----------|-------|--------|
| Mar 26 17:43 | Qwen3.5-2B-6bit | bench-74449b5f98b5 | 6 | Uploaded 2/2 |
| Mar 26 17:44 | Qwen3.5-35B-A3B-6bit | bench-472c24eee30d | 6 | Uploaded 2/2 |
| Mar 26 17:47 | Qwen3.5-35B-A3B-6bit | bench-719b86e8b695 | 6 | Uploaded 2/2 (re-run) |
| Mar 29 16:26 | Qwen3.5-35B-A3B-6bit | bench-0f6ffd36d967 | 6 | Uploaded 2/2 |
| Mar 29 16:29 | gpt-oss-20b-MXFP4-Q8 | bench-fd80e30eb212 | 6 | Uploaded 2/2 |
| Mar 29 16:31 | Reasoning-Distilled-4bit | bench-1ae641506012 | 6 | Uploaded 2/2 |
| Mar 29 16:36 | Opus-Distilled-4bit | bench-e144dc363637 | 6 | Uploaded 2/2 |
| Mar 29 16:41 | Qwen3.5-2B-6bit | bench-c66b2a3a293f | 6 | Uploaded 2/2 |
| Mar 29 21:11 | Qwen3.5-9B-8bit | bench-14e5f7b71921 | 6 | Uploaded 2/2 |
| Mar 29 22:18 | Qwen3.5-27B-4bit | bench-61b80092a23e | 6 | Uploaded 2/2 |

These produced the baseline speed numbers. Results are NOT stored locally (404 from local API).
Server settings during these benchmarks: hot_cache=4-6GB, ssd_cache=15GB, process_memory=40-42GB.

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

---

## Known Benchmark Issues (still open)

| Issue | Affected | Root Cause |
|-------|----------|------------|
| `async_function` always fails | quality | Sandbox blocks `import asyncio` |
| `list_comprehension` fails on some models | quality | AssertionError on specific test case |
| `type()` blocked | quality | Sandbox blocks `type()` call |
| `from __future__` SyntaxError | quality | Model prepends future imports incorrectly |
| Hard SQL "No valid SELECT" | SQL | Thinking models sometimes wrap SQL in prose even with parsing fix |
| HumanEval download fails | eval | HuggingFace API intermittent 404 |
| MMLU us_history missing | eval | Dataset no longer available at that endpoint |

---

## Recommended Next Steps

1. **Restore opt settings** for proven performance (thinking ON, temp=0.6, top_p=0.95)
2. **Enable thinking on Opus-Distilled** (never tested — it's a reasoning model)
3. **Re-run Profile A on 35B-A3B and Opus-Distilled** (crashed before completing)
4. **Run Profile B** (thinking ON, temp=0.6) with parsing fix — expect much better eval scores than Period 2
5. **Fix gpt-oss settings** back to temp=1.0, top_p=1.0 (original was best for this model)
6. **Set Claude Code attribution header** to prevent KV cache invalidation
7. **Consider 4-bit quant for 27B-8bit** — 8 tok/s is not practical

---

## Best Settings Per Model (based on all data)

### For Quality/Reasoning (Profile B):
| Model | temp | top_p | top_k | thinking | rep_penalty | specprefill |
|-------|------|-------|-------|----------|-------------|-------------|
| 9B | 0.6 | 0.95 | 20 | ON | 1.0 | OFF |
| gpt-oss | 1.0 | 1.0 | 0 | — | 1.0 | OFF |
| Opus-Distilled | 0.6 | 0.95 | 20 | **ON** | 1.0 | OFF |
| 35B-A3B | 0.6 | 0.95 | 20 | ON | 1.0 | ON |
| 27B-8bit | 0.6 | 0.95 | 20 | ON | 1.0 | OFF |

### For Speed/Coding Agent (Profile A):
| Model | temp | top_p | top_k | thinking | rep_penalty | specprefill |
|-------|------|-------|-------|----------|-------------|-------------|
| 9B | 0.7 | 0.8 | 20 | OFF | 1.0 | OFF |
| gpt-oss | 1.0 | 1.0 | 0 | — | 1.0 | OFF |
| Opus-Distilled | 0.7 | 0.8 | 20 | OFF | 1.0 | OFF |
| 35B-A3B | 0.7 | 0.8 | 20 | OFF | 1.0 | ON |
| 27B-8bit | 0.7 | 0.8 | 20 | OFF | 1.0 | OFF |

### Global settings.json (recommended):
```json
{
  "sampling": {"max_context_window": 65536, "max_tokens": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
  "scheduler": {"max_num_seqs": 2, "completion_batch_size": 8},
  "cache": {"hot_cache_max_size": "6GB", "ssd_cache_max_size": "15GB", "initial_cache_blocks": 512},
  "memory": {"max_process_memory": "44GB"}
}
```

---

<!-- benchmark_doc_updater:auto-summary -->
## Auto-generated Best Results Summary (2026-04-03 15:35)

Best result per model per benchmark type, extracted from `~/.loca-llama/results/` (6 models).

### Speed (tok/s gen — higher is better)

| Model                                      |  Best TPS |    TTFT | Prefill TPS | Date | Notes |
|--------------------------------------------|-----------|---------|-------------|------------|-------|
| Qwen3.5-27B-8bit                           |       8.2 |  1104ms |        33.5 | 2026-04-03 | (+0.4% vs known best) |
| Qwen3.5-27B-Claude-4.6-Opus-Distilled-M…   |      10.9 |  1036ms |        35.7 | 2026-04-02 | |
| Qwen3.5-35B-A3B-6bit                       |      60.0 |   430ms |        86.5 | 2026-04-03 | (+0.0% vs known best) |
| Qwen3.5-9B-8bit                            |      26.8 |   462ms |        80.0 | 2026-04-03 | (+2.9% vs known best) |
| gpt-oss-20b-MXFP4-Q8                       |    1443.4 |  2723ms |        14.2 | 2026-04-02 | (+2064.0% vs known best) |
| llama-3-8b-q4_k_m                          |      43.5 |   120ms |           — | 2026-04-02 | |

### Quality (coding/reasoning tasks — higher is better)

| Model                                      |      Score |  Pass % | Date | Notes |
|--------------------------------------------|------------|---------|------------|-------|
| Qwen3.5-27B-8bit                           |        6/7 |     86% | 2026-04-03 | |
| Qwen3.5-27B-Claude-4.6-Opus-Distilled-M…   |        4/7 |     57% | 2026-04-02 | |
| Qwen3.5-35B-A3B-6bit                       |        3/4 |     75% | 2026-03-26 | (+162.5% vs known best) |
| Qwen3.5-9B-8bit                            |        7/7 |    100% | 2026-04-02 | |
| gpt-oss-20b-MXFP4-Q8                       |        6/7 |     86% | 2026-04-02 | |

### SQL (25 questions across 4 difficulty tiers — higher is better)

| Model                                      |    Score |  Pass % |    T |    E |    M |    H | Date | Notes |
|--------------------------------------------|----------|---------|------|------|------|------|------------|-------|
| Qwen3.5-27B-8bit                           |    19/33 |     58% |  4/4 |  4/5 |  7/9 | 4/15 | 2026-04-03 | |
| Qwen3.5-27B-Claude-4.6-Opus-Distilled-M…   |    20/33 |     61% |  3/4 |  5/5 |  7/9 | 5/15 | 2026-04-03 | |
| Qwen3.5-35B-A3B-6bit                       |    22/33 |     67% |  3/4 |  5/5 |  8/9 | 6/15 | 2026-04-03 | |
| Qwen3.5-9B-8bit                            |    15/25 |     60% |  3/4 |  4/5 |  5/9 |  3/7 | 2026-04-02 | |
| gpt-oss-20b-MXFP4-Q8                       |    20/25 |     80% |  4/4 |  5/5 |  6/9 |  5/7 | 2026-04-02 | (+66.7% vs known best) |

### Standard Evals (score % — higher is better)

| Model                                      |     Avg |      ARC |    GSM8K | HELLASWAG | HUMANEVAL |   IFEVAL |     MMLU | Date | Notes |
|--------------------------------------------|---------|----------|----------|----------|----------|----------|----------|------------|-------|
| Qwen3.5-35B-A3B-6bit                       |     14% |   0/10  |   0/10  |   0/10  |   3/10  |   5/9   |   0/70  | 2026-04-03 | |
| Qwen3.5-9B-8bit                            |     89% |   9/10  |   7/10  |  10/10  |  10/10  |   8/8   |  52/70  | 2026-04-03 | |
| gpt-oss-20b-MXFP4-Q8                       |     41% |   0/10  |   7/10  |   0/10  |  10/10  |   7/9   |   0/70  | 2026-04-02 | |

### Improvements vs Known Best

- **Qwen3.5-35B-A3B-6bit** (speed): 60.008 (+0.0% vs known best)
- **Qwen3.5-35B-A3B-6bit** (quality): 0.750 (+162.5% vs known best)
- **gpt-oss-20b-MXFP4-Q8** (speed): 1443.403 (+2064.0% vs known best)
- **gpt-oss-20b-MXFP4-Q8** (sql): 0.800 (+66.7% vs known best)
- **Qwen3.5-9B-8bit** (speed): 26.751 (+2.9% vs known best)
- **Qwen3.5-27B-8bit** (speed): 8.230 (+0.4% vs known best)

<!-- benchmark_doc_updater:auto-summary -->
