#!/bin/bash
# Warmup + quality benchmark for a single model
# Usage: ./bench_warmup_quality.sh [model_name]
# Default: Qwen3.5-27B-6bit

MODEL="${1:-Qwen3.5-27B-6bit}"

echo "Warming up $MODEL..."
python3 -c "
import urllib.request, json
data = json.dumps({'model': '$MODEL', 'messages': [{'role': 'user', 'content': 'Hi'}], 'max_tokens': 10}).encode()
req = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions', data=data, headers={'Content-Type': 'application/json'})
urllib.request.urlopen(req)
print('Warm!')
"

echo "Running quality benchmark..."
PYTHONUNBUFFERED=1 python3 -m loca_llama.cli quality --model "$MODEL"
