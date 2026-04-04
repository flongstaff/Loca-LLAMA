# Settings Snapshot — Period 8 Final (Apr 4, 2026)

> **PROVEN FINAL SETTINGS** for all 7 active models.
> All settings tested via benchmarks. Thinking=ON, presence_penalty=1.5 both tested and rejected.
> SpecPrefill=ON configured with 2B draft model.

## Period 8 Changes Summary

| Change | Tested | Result | Action |
|--------|:---:|--------|--------|
| top_p 0.8→0.95 | ✓ | **+2 SQL** on 35B and Opus-6bit | **KEPT** |
| thinking=ON | ✓ | Quality drops on non-reasoning models (35B 7/7→5-6/7, 9B 7/7→4/7) | **OFF on all except 35B-A3B-Reasoning (SQL champion with ON)** |
| presence_penalty=1.5 | ✓ | No SQL improvement, quality dropped | **REVERTED** — 0 on all |
| temp 0.6 vs 0.7 | ✓ | 0.7 better for quality with thinking=OFF | **Kept 0.7** |
| SpecPrefill=ON | Configured | TTFT only, prompts >8192 tokens | **KEPT** |
| All 4-bit models | Deleted | 6-bit preferred (KLD 66% closer to FP16) | **REMOVED** |

---

## Final Proven Settings (7 models)

### gpt-oss-20b-MXFP4-Q8 (11.81 GB)
- ctx_window: 131072
- max_tokens: 16384
- temp: 1.0
- top_p: 1.0
- rep_penalty: 1.0
- presence_penalty: 0
- **No top_k, no thinking (Harmony format)**

### Qwen3.5-9B-8bit (10.20 GB)
- ctx_window: 65536
- max_tokens: 16384
- temp: **0.7** (was 0.6)
- top_p: 0.95
- top_k: 20
- rep_penalty: 1.0
- presence_penalty: **0** (was 1.5, reverted)
- enable_thinking: **false** (Force)
- specprefill_enabled: true (draft: 2B-8bit)

### Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit (21.37 GB)
- ctx_window: 65536
- max_tokens: 32768
- temp: 0.7
- top_p: **0.95** (was 0.8)
- top_k: 20
- rep_penalty: 1.0
- presence_penalty: **0** (was 1.5, reverted)
- enable_thinking: **false** (Force)
- specprefill_enabled: true (draft: 2B-8bit)

### MLX-Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-6bit (21.37 GB)
- ctx_window: 65536
- max_tokens: 32768
- temp: **0.7** (was 0.6)
- top_p: 0.95
- top_k: 20
- rep_penalty: 1.0
- presence_penalty: **0** (was 1.5, reverted)
- enable_thinking: **false** (Force)
- specprefill_enabled: true (draft: 2B-8bit)

### MLX-Qwen3.5-35B-A3B-Claude-4.6-Opus-Reasoning-Distilled-6bit (27.55 GB) — SQL CHAMPION
- ctx_window: 131072
- max_tokens: 32768
- temp: **0.6** (Unsloth thinking-mode coding profile)
- top_p: 0.95
- top_k: 20
- rep_penalty: 1.0
- presence_penalty: 0
- enable_thinking: **true** (reasoning distillation — thinking=ON is its strength, 24/33 SQL)
- specprefill_enabled: true (draft: 2B-8bit)

### Qwen3.5-35B-A3B-6bit (28.41 GB) — DEFAULT MODEL
- ctx_window: 131072
- max_tokens: 32768
- temp: 0.7
- top_p: **0.95** (was 0.8)
- top_k: 20
- rep_penalty: 1.0
- presence_penalty: **0** (was 1.5, reverted)
- enable_thinking: **false** (Force)
- specprefill_enabled: true (draft: 2B-8bit)

### Qwen3.5-2B-MLX-8bit (2.60 GB) — DRAFT MODEL
- No custom settings (global defaults)
- Used as SpecPrefill draft model for all other Qwen models

---

## Downloading (not yet configured)

- gemma-4-31b-8bit (~33 GB, MLX) — downloaded
- gemma-4-26b-a4b-8bit (~30 GB, MLX MoE) — pending
- Qwen3.5-27B-6bit (~21 GB, MLX base) — pending
