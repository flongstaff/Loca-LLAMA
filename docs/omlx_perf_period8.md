# oMLX Performance Benchmarks — Period 8 (Apr 4, 2026)

> All 7 models benchmarked via oMLX UI. Settings: top_p=0.95 on Opus-6bit + 35B-A3B.
> Thinking=ON on 9B + Reasoning-v2-6bit. Hardware: M4 Pro 16-core, 48GB.

## Results (sorted by TG speed)

| # | Model | Size | 1K PP | 1K TG | 4K PP | 4K TG | TTFT 1K | Peak Mem |
|---|-------|------|------:|------:|------:|------:|--------:|---------:|
| 1 | 2B-8bit | 2.82 GB | **1,306** | **104.7** | **1,554** | **101.0** | 784ms | 2.82 GB |
| 2 | gpt-oss-20b | 11.74 GB | 629 | **66.6** | 643 | 57.4 | 1,629ms | 11.74 GB |
| 3 | 35B-A3B-6bit | 27.32 GB | 592 | **64.1** | 713 | 60.7 | 1,730ms | 27.32 GB |
| 4 | 35B-A3B-Reasoning-6bit | 27.33 GB | 621 | **63.3** | 712 | 59.0 | 1,648ms | 27.33 GB |
| 5 | 9B-8bit | 9.91 GB | 331 | **27.3** | 350 | 26.8 | 3,093ms | 9.91 GB |
| 6 | Opus-Dist-6bit | 22.11 GB | 97 | **10.9** | 96 | 10.0 | 10,612ms | 22.11 GB |
| 7 | Reasoning-v2-6bit | 22.11 GB | 96 | **10.6** | 95 | 9.6 | 10,640ms | 22.11 GB |

## Continuous Batching (pp1024/tg128)

| Model | 1x TG | 2x TG | 4x TG | 4x Speedup |
|-------|------:|------:|------:|:----------:|
| 2B-8bit | 104.7 | 193.7 | **386.8** | 3.69x |
| gpt-oss-20b | 66.6 | 86.4 | **173.7** | 2.61x |
| 35B-A3B-6bit | 64.1 | 85.1 | **169.1** | 2.64x |
| 35B-A3B-Reasoning-6bit | 63.3 | 85.1 | **171.4** | 2.71x |
| 9B-8bit | 27.3 | 51.6 | **100.9** | 3.70x |
| Opus-Dist-6bit | 10.9 | 14.2 | **29.6** | 2.72x |
| Reasoning-v2-6bit | 10.6 | 13.7 | **28.4** | 2.68x |

## Key Findings

1. **MoE dominance:** Both 35B MoE models (27-28 GB) run at 60+ tok/s — same speed as gpt-oss (12 GB) despite being 2.3x larger. MoE routing means only 3B params active per token.

2. **27B dense bottleneck:** Opus-Dist and Reasoning-v2 (both 21 GB, 27B dense) are dramatically slower at 10-11 tok/s. The full 27B params activate every token — memory bandwidth limited.

3. **Batch scaling:** 2B and 9B scale almost linearly to 4x (3.69x, 3.70x). Larger models scale ~2.65x. Memory bandwidth saturates earlier on bigger models.

4. **TTFT gap:** 27B dense models have 10.6s TTFT vs 1.6-1.7s for MoE/gpt-oss. This is the prefill being bottlenecked on 27B dense attention.

5. **gpt-oss vs 35B-A3B:** Nearly identical TG speed (66.6 vs 64.1) despite gpt-oss being half the size. Both MoE-like in practice (gpt-oss uses MXFP4 mixed precision).

## Comparison with Previous Submissions (Mar 15-29)

| Model | Mar TG (1K) | Apr TG (1K) | Change |
|-------|:---:|:---:|:---:|
| 35B-A3B-6bit | 62.5 | 64.1 | +1.6 |
| gpt-oss-20b | 63.1 | 66.6 | +3.5 |
| 9B-8bit | 25.7 | 27.3 | +1.6 |
| 2B-8bit | 94.7 (6bit) | 104.7 (8bit) | +10.0 (different quant) |

All models faster than March — likely due to oMLX v0.3.1 optimizations and cache improvements.
