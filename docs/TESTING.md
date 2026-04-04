# Testing Guide

This guide covers both the pytest test suite and the full benchmark CLI for evaluating local LLMs on Apple Silicon.

## Running Tests (pytest)

### Quick Start

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov=loca_llama --cov-report=html
```

### Test Categories

```bash
# CLI tests
pytest tests/test_cli.py -v

# API route tests
pytest tests/api/ -v

# Analyzer tests
pytest tests/test_analyzer.py -v

# Benchmark tests
pytest tests/test_benchmark*.py -v

# SQL benchmark tests
pytest tests/test_sql_bench.py -v

# Unified report tests
pytest tests/test_unified_report.py -v

# Benchmark improvement tests (eval extraction, percentiles)
pytest tests/test_benchmark_improvements.py -v
```

---

## Benchmark Commands

All benchmarks are run via the CLI. Replace `MODEL_NAME` with the exact model ID from oMLX (see Available Models below).

```bash
# Speed benchmark (3 runs, measures tok/s, TTFT, percentiles)
python3 -m loca_llama.cli speed --model "MODEL_NAME" --runtime omlx --runs 3

# Quality benchmark (10 coding/reasoning tasks with code execution)
python3 -m loca_llama.cli quality --model "MODEL_NAME" --runtime omlx

# SQL benchmark (33 questions across 4 difficulty tiers)
python3 -m loca_llama.cli sql --model "MODEL_NAME" --runtime omlx

# Eval benchmark (GSM8K, ARC, HellaSwag, IFEval, HumanEval, MMLU — 10 samples each)
python3 -m loca_llama.cli eval --model "MODEL_NAME" --runtime omlx --samples 10

# Throughput benchmark (concurrent load testing with ramped concurrency)
python3 -m loca_llama.cli throughput --model "MODEL_NAME" --runtime omlx

# oMLX native performance benchmark (PP/TG speed via native API)
python3 -m loca_llama.cli omlx-perf --model "MODEL_NAME"

# oMLX native intelligence benchmark (model intelligence via native API)
python3 -m loca_llama.cli omlx-intel --model "MODEL_NAME"

# oMLX server status (models, stats, health)
python3 -m loca_llama.cli omlx-status

# oMLX API endpoint availability and diff
python3 -m loca_llama.cli omlx-api

# View saved benchmark results
python3 -m loca_llama.cli results --compare

# Generate unified HTML benchmark report
python3 -m loca_llama.cli report
```

---

## Available Models on oMLX

These are the models currently configured in oMLX, sorted by size:

| # | Model ID | Size | Type | Role |
|---|----------|------|------|------|
| 1 | `Qwen3.5-2B-MLX-8bit` | 2.5 GB | Dense | Draft, commits, quick tasks |
| 2 | `Qwen3.5-9B-8bit` | 9.7 GB | Dense | Fast reasoning, backup |
| 3 | `gpt-oss-20b-MXFP4-Q8` | 11 GB | Dense | Fast coding, tool-calling |
| 4 | `Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-4bit` | 14.1 GB | Dense | Reasoning (4-bit, fast) |
| 5 | `Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled-v2-8bit` | ~15 GB | Dense | Reasoning v2 |
| 6 | `Qwen3.5-27B-4bit` | ~15 GB | Dense | General purpose |
| 7 | `Qwen3.5-27B-Claude-4.6-Opus-Distilled-MLX-6bit` | 20 GB | Dense | Reasoning (6-bit) |
| 8 | `Qwen3.5-35B-A3B-6bit` | 27 GB | MoE (3B active) | Primary all-rounder |
| 9 | `Qwen3.5-27B-8bit` | 28 GB | Dense | Deep reasoning (slow) |

Use the exact model ID string when passing `--model` to benchmark commands.

---

## oMLX Setup Requirements

Before running benchmarks, ensure oMLX is properly configured:

- **oMLX v0.3.1+** running on `localhost:8000`
- **Memory guard ON** -- prevents Metal OOM crashes during large model inference
- **Settings changed via UI only** -- API changes do not persist across restarts. Always use the oMLX macOS app UI to change model settings (temperature, top_p, top_k, etc.)
- **log_level must be `"warning"`** not `"warn"` -- the wrong string causes silent config errors
- **Health check:** `curl -sf http://127.0.0.1:8000/health` should return OK
- **Model list:** `curl -s http://127.0.0.1:8000/v1/models` to verify loaded models

### Verify Server is Running

```bash
# Quick health check
curl -sf http://127.0.0.1:8000/health && echo "OK" || echo "oMLX not running"

# List available models
curl -s http://127.0.0.1:8000/v1/models | python3 -c "
import sys, json
data = json.load(sys.stdin)
for m in sorted(data['data'], key=lambda x: x['id']):
    print(f'  {m[\"id\"]}')
"
```

---

## Running Full Benchmark Suite

The `bench_all.sh` script (in the project root, gitignored) runs all 5 benchmarks across all models.

### Usage

```bash
# Make sure oMLX is running first, then:
./bench_all.sh
```

### What it does

1. Checks oMLX server health (waits up to 30s)
2. Lists available models on the server
3. Runs each model through all 5 benchmarks: **speed**, **quality**, **sql**, **eval** (10 samples), **throughput**
4. Warms up each model before benchmarking (sends a short prompt to load weights)
5. Checkpoints after every 3 models to detect newly downloaded models
6. Prints a summary of passes and failures at the end

### Key rules

- **Order: smallest models first** -- the script runs models sorted by size (fastest to slowest) to get early results quickly
- **Warm up before each model** -- the script sends a short prompt before benchmarks to ensure model weights are loaded into GPU memory
- **Never change oMLX settings mid-benchmark** -- lock settings in the UI before starting. Changing settings during a run invalidates comparisons
- **Settings are locked in UI** -- the script does not modify model settings via API

### Modifying the model list

Edit the `MODELS` array in `bench_all.sh` to add or remove models:

```bash
MODELS=(
    "gpt-oss-20b-MXFP4-Q8"
    "Qwen3.5-35B-A3B-6bit"
    "Qwen3.5-9B-8bit"
    # ... add more here
)
```

---

## Results

### Where results are saved

All benchmark results are saved as JSON files in:

```
~/.loca-llama/results/
```

Each run produces a timestamped JSON file containing model name, runtime, scores, and hardware info.

### Viewing results

```bash
# Compare results across models
python3 -m loca_llama.cli results --compare

# View benchmark history and settings changes
python3 -m loca_llama.cli history
```

### Summarizing results to docs

Use `benchmark_doc_updater.py` to generate a summary from stored results:

```bash
python3 -m loca_llama.benchmark_doc_updater
```

### Generating the unified HTML report

The unified report combines speed, quality, SQL, eval, and throughput data into a single HTML page:

```bash
python3 -m loca_llama.cli report
```

This reads all JSON files from `~/.loca-llama/results/` and produces an interactive HTML report.

---

## Documentation (Source of Truth)

Benchmark-related documentation lives in `docs/`:

| File | Purpose |
|------|---------|
| `docs/benchmark_history.md` | Complete run history, settings timeline, best known settings |
| `docs/definitive_model_settings.md` | Proven per-model settings backed by data |
| `docs/omlx_optimization_guide.md` | Comprehensive oMLX tuning reference |
| `docs/benchmark_comparison.md` | Comparison with sql-benchmark.nicklothian.com |

**Rule:** Always update these docs after benchmark runs. They are the source of truth for model settings and results.

---

## Testing the Web Interface

### Start the Development Server

```bash
# Option 1: Using the CLI entry point
loca-llama-web

# Option 2: Using uvicorn directly (with auto-reload)
uvicorn loca_llama.api.app:app --host 127.0.0.1 --port 8000 --reload

# Option 3: Using Python module
python -m loca_llama.api.app
```

Then open http://localhost:8000 in your browser.

### Manual Testing Checklist

The web interface has 8 tabs. Here's what to verify in each:

1. **Compatibility Tab** - Select hardware, quantization, and analyze model compatibility
2. **Models Tab** - Browse all models in the database
3. **Local Models Tab** - Scan for locally downloaded GGUF/MLX files
4. **HuggingFace Tab** - Search for models on HuggingFace Hub
5. **Benchmark Tab** - Run inference benchmarks (requires oMLX or llama.cpp running)
6. **Memory Tab** - View real-time memory monitoring
7. **Calculator Tab** - Estimate VRAM requirements for custom configurations
8. **Recommend Tab** - Get model recommendations based on hardware and use case

### Cross-Cutting Checks

- **Theme Toggle** - Switch between dark/light themes
- **Responsive Layout** - Test at different screen sizes (768px, 480px, 320px)
- **Console Errors** - Open DevTools and verify no JavaScript errors
- **Detect My Mac** - Auto-detect hardware (macOS only)

---

## API Endpoints

Full OpenAPI documentation is available at http://localhost:8000/docs when the server is running.

Key endpoints:

| Endpoint | Purpose |
|----------|---------|
| `GET /api/hardware` | List all hardware configs |
| `GET /api/hardware/detect` | Auto-detect current Mac (macOS only) |
| `GET /api/models` | List all models |
| `POST /api/analyze` | Run compatibility analysis |
| `POST /api/recommend` | Get model recommendations |
| `POST /api/benchmark/start` | Start speed benchmark run |
| `POST /api/benchmark/sql` | Start SQL benchmark |
| `GET /api/benchmark/sql/{id}` | Poll SQL benchmark status |
| `GET /api/benchmark/sql/{id}/report` | SQL benchmark HTML report |
| `GET /api/memory/current` | Current memory stats |

---

## Troubleshooting

- **Server won't start**: Ensure FastAPI and uvicorn are installed (`pip install -e ".[web]"`)
- **Blank page**: Check browser console for JavaScript errors
- **"Detect My Mac" fails**: Only works on macOS
- **Benchmark shows no runtimes**: You need oMLX or llama.cpp running with a model loaded
- **HuggingFace search returns nothing**: Requires internet access
- **oMLX health check fails**: Start the oMLX macOS app first, wait for it to finish loading
- **Benchmark hangs on large model**: Memory guard may have killed the inference -- check oMLX logs

---

## Writing Tests

When adding new features:

1. Add tests in the appropriate `tests/` file
2. Use pytest fixtures where applicable
3. Follow existing test patterns in the codebase
4. Ensure tests are deterministic and don't require network access (unless testing network features)

Example test structure:

```python
def test_feature_name():
    # Arrange
    # Act
    result = some_function()
    # Assert
    assert result == expected
```

## CI/CD

Tests run automatically on:
- Pull requests
- Pushes to main branch

All tests must pass before merging.
