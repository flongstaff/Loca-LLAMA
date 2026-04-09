#!/bin/bash
# Realworld benchmark — all 5 models, fastest first
# Usage: ./bench_realworld_all.sh
# Skips models that already have results in loca-llama-results/
# Results saved to loca-llama-results/ (gitignored)
# Removed: gemma-4-26b-a4b-8bit (Apr 5), Qwen3.5-27B-6bit replaced by 27B-4bit (Apr 5)

set -uo pipefail

MODELS=(
  # Fast models (>40 tok/s)
  "Qwen3.5-2B-MLX-8bit"
  "gpt-oss-20b-MXFP4-Q8"
  "Qwen3.5-35B-A3B-6bit"
  # Medium (~25 tok/s)
  "Qwen3.5-9B-8bit"
  # Slower (~15 tok/s)
  "Qwen3.5-27B-4bit"
)

RESULTS_DIR="loca-llama-results"
mkdir -p "$RESULTS_DIR"

wait_for_omlx() {
  local retries=0
  while ! curl -s http://127.0.0.1:8000/health >/dev/null 2>&1; do
    if [ $retries -ge 30 ]; then
      echo "ERROR: oMLX not responding after 60s. Start it and re-run."
      exit 1
    fi
    echo "  Waiting for oMLX... (${retries}s)"
    sleep 2
    retries=$((retries + 1))
  done
}

total=${#MODELS[@]}
done_count=0
skip_count=0
fail_count=0

echo "=========================================="
echo "  Realworld Benchmark — All 5 Models"
echo "=========================================="
echo ""

for i in "${!MODELS[@]}"; do
  model="${MODELS[$i]}"
  num=$((i + 1))

  # Check if already done
  if ls "$RESULTS_DIR"/*_realworld_"${model}".json >/dev/null 2>&1; then
    echo "[$num/$total] SKIP $model (already done)"
    skip_count=$((skip_count + 1))
    continue
  fi

  echo ""
  echo "[$num/$total] Running: $model"
  echo "-------------------------------------------"

  wait_for_omlx

  if PYTHONUNBUFFERED=1 python3 -m loca_llama.cli realworld --model "$model"; then
    done_count=$((done_count + 1))
    echo ""
    echo "[$num/$total] DONE: $model"
  else
    fail_count=$((fail_count + 1))
    echo ""
    echo "[$num/$total] FAILED: $model — check oMLX logs"
    echo "  Waiting 10s before next model..."
    sleep 10
  fi
done

echo ""
echo "=========================================="
echo "  Complete: $done_count run, $skip_count skipped, $fail_count failed"
echo "  Results in: $RESULTS_DIR/"
echo "=========================================="
