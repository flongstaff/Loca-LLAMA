# oMLX API Reference

> Complete endpoint reference for oMLX server (v0.2.20+). Used by loca-llama for inference, benchmarking, and admin integration.
> Auto-login: Set `OMLX_URL` (default `http://127.0.0.1:8000`) and `OMLX_API_KEY` env vars.

## Core Inference API

### Health & Status

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | /health | None | Health check — returns `{"status": "healthy"}` with engine pool and MCP status |
| GET | /api/status | None | Lightweight status for external tool polling |

### Models

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | /v1/models | Bearer | List available models with load status |
| GET | /v1/models/status | Bearer | Detailed model status with context windows, max_tokens |
| POST | /v1/models/{model_id}/unload | Bearer | Manually unload a model |

### Chat & Completions

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /v1/chat/completions | Bearer | OpenAI chat completions (supports streaming via SSE) |
| POST | /v1/completions | Bearer | OpenAI text completions (supports streaming) |
| POST | /v1/messages | Bearer | Anthropic Messages API compatibility |
| POST | /v1/messages/count_tokens | Bearer | Anthropic token counting |
| POST | /v1/responses | Bearer | OpenAI Responses API (Codex compatibility) |

### Embeddings & Reranking

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /v1/embeddings | Bearer | Text embeddings |
| POST | /v1/rerank | Bearer | Document reranking |

### MCP (Model Context Protocol)

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | /v1/mcp/tools | Bearer | List available MCP tools |
| GET | /v1/mcp/servers | Bearer | List MCP server status |
| POST | /v1/mcp/execute | Bearer | Execute an MCP tool |

### Audio (conditional — requires mlx-audio)

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | /v1/audio/transcriptions | Bearer | Speech-to-text |
| POST | /v1/audio/speech | Bearer | Text-to-speech |
| POST | /v1/audio/process | Bearer | Audio enhancement/source separation |

## Admin API

> All admin routes require session cookie auth. Obtain via `POST /admin/api/login`.

### Authentication

| Method | Path | Description |
|--------|------|-------------|
| POST | /admin/api/login | Login with `{"api_key": "..."}` — returns session cookie |
| POST | /admin/api/setup-api-key | Initial API key setup (first run only) |
| POST | /admin/api/logout | Clear session cookie |
| POST | /admin/api/sub-keys | Create a sub-key |
| DELETE | /admin/api/sub-keys | Delete a sub-key |

### Model Management

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin/api/models | List all models with status, memory usage, settings |
| POST | /admin/api/models/{model_id}/load | Load model into memory |
| POST | /admin/api/models/{model_id}/unload | Unload model from memory |
| PUT | /admin/api/models/{model_id}/settings | Update per-model settings (temp, max_tokens, pin, TTL, alias) |
| GET | /admin/api/models/{model_id}/generation_config | Read model config defaults |
| POST | /admin/api/reload | Re-discover models from disk |

### Global Settings

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin/api/global-settings | Read current global settings |
| POST | /admin/api/global-settings | Update global settings (memory, cache, scheduler, etc.) |

### Monitoring & Stats

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin/api/stats | Real-time server telemetry (throughput, cache, memory, requests) |
| GET | /admin/api/alltime-stats | All-time aggregate statistics |
| POST | /admin/api/stats/clear | Clear current stats |
| POST | /admin/api/clear-alltime-stats | Clear all-time stats |
| GET | /admin/api/logs | Fetch server log tail |
| POST | /admin/api/ssd-cache/clear | Clear SSD cache |

### Performance Benchmarks

| Method | Path | Description |
|--------|------|-------------|
| POST | /admin/api/bench/start | Start performance benchmark |
| GET | /admin/api/benchmark/stream/{bench_id} | Stream results via SSE |

**Request body for `POST /admin/api/bench/start`:**

```json
{
  "model_id": "model-name",
  "prompt_lengths": [1024, 4096],
  "generation_length": 128,
  "batch_sizes": [2, 4]
}
```

- `prompt_lengths`: Array from `[1024, 4096, 8192, 16384, 32768, 65536, 131072, 200000]`
- `generation_length`: Fixed at 128 tokens
- `batch_sizes`: Optional array from `[2, 4, 8]` for continuous batching tests

**WARNING:** Performance benchmarks unload ALL other models before running.

**SSE event types:**

- `progress` — `{"phase": "...", "message": "...", "current": N, "total": N}`
- `result` — `{"ttft_ms": N, "tpot_ms": N, "gen_tps": N, "processing_tps": N, "peak_memory_bytes": N}`
- `upload` / `upload_done` — Community benchmark upload status
- `done` — Final summary
- `error` — Error message

### Intelligence Benchmarks

| Method | Path | Description |
|--------|------|-------------|
| POST | /admin/api/accuracy/start | Start intelligence/eval benchmark |
| GET | /admin/api/accuracy/stream/{bench_id} | Stream results via SSE |

**Request body for `POST /admin/api/accuracy/start`:**

```json
{
  "model_id": "model-name",
  "benchmarks": {
    "mmlu": 100,
    "gsm8k": 100,
    "humaneval": 0
  },
  "batch_size": 4
}
```

- `benchmarks`: Dict of benchmark name to sample count (0 = full dataset)
- Available benchmarks: `mmlu` (57 subjects), `kmmlu` (Korean, 45), `cmmlu` (Chinese, 67), `jmmlu` (Japanese, 112), `hellaswag`, `truthfulqa` (817 full), `arc_challenge`, `winogrande`, `gsm8k`, `humaneval` (164 full), `mbpp`, `livecodebench`
- `batch_size`: `1`, `2`, `4`, `8`, `16`, or `32`
- Fixed seed sampling ensures reproducibility across models

**SSE event types:** Same pattern as performance benchmarks (progress, result with accuracy/correct/total, done, error)

### HuggingFace Integration

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin/api/hf/search | Search HuggingFace models |
| GET | /admin/api/hf/recommended | Hardware-specific model recommendations |
| POST | /admin/api/hf/download | Start async model download |
| GET | /admin/api/hf/tasks | List download tasks |
| POST | /admin/api/hf/cancel/{task_id} | Cancel download |
| POST | /admin/api/hf/retry | Retry failed download |
| POST | /admin/api/hf/upload | Upload model to HuggingFace |
| POST | /admin/api/hf/validate-token | Validate HF token |

### ModelScope Integration

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin/api/ms/search | Search ModelScope |
| POST | /admin/api/ms/download | Start download |
| GET | /admin/api/ms/tasks | List tasks |
| POST | /admin/api/ms/retry | Retry failed download |

### Quantization (oQ)

| Method | Path | Description |
|--------|------|-------------|
| POST | /admin/api/oq/start | Start quantization task |
| GET | /admin/api/oq/tasks | List quantization tasks |

### Dashboard UI

| Method | Path | Description |
|--------|------|-------------|
| GET | /admin | Login page |
| GET | /admin/dashboard | Dashboard |
| GET | /admin/chat | Built-in chat UI |
| GET | /admin/auto-login | macOS app auto-login |

## CLI

oMLX provides the `omlx` command:

```bash
omlx serve [options]          # Start inference server
omlx launch <tool> [options]  # Launch tool integration (codex, opencode, openclaw)
```

Key `omlx serve` flags: `--model-dir`, `--port`, `--host`, `--max-model-memory`, `--max-process-memory`, `--paged-ssd-cache-dir`, `--hot-cache-max-size`, `--mcp-config`, `--api-key`, `--completion-batch-size`

**No CLI command for benchmarks** — benchmarks are admin API only.

## Version History

| Version | Benchmark Features |
|---------|-------------------|
| v0.2.20 | Intelligence benchmark suite (MMLU, HumanEval, GSM8K, ARC, HellaSwag, etc.) |
| v0.3.0 | Dashboard refinements, expanded model support |
| v0.3.1 | Bug fixes |
| v0.3.2 | Gemma 4 support, TurboQuant KV cache quantization |

## loca-llama Integration

loca-llama currently uses: `/health`, `/v1/models`, `/v1/chat/completions`

Planned integration adds: `/admin/api/login`, `/admin/api/bench/start`, `/admin/api/accuracy/start`, `/admin/api/models`, `/admin/api/stats`, and SSE streaming endpoints.
