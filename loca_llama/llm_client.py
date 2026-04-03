"""Shared OpenAI-compatible API client for all benchmark modules.

Provides streaming (SSE) and non-streaming (tool-use) HTTP clients
that work with oMLX, LM Studio, OpenRouter, or any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)


def call_openai_api(
    base_url: str,
    model: str,
    prompt: str,
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    system_prompt: str = "You are a senior Python engineer. Write clean, correct, typed code. Be concise.",
) -> tuple[str, float, float, float, int, int]:
    """Call any OpenAI-compatible API with SSE streaming.

    Returns (response_text, tokens_per_second, ttft_ms, total_ms, prompt_tokens, completion_tokens).
    Works with oMLX, LM Studio, OpenRouter, or any OpenAI-compatible endpoint.

    Token counts are sourced from the SSE usage chunk when available (stream_options
    usage=true), falling back to counting content delta chunks.
    """
    url = f"{base_url}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "stream": True,
    }).encode()

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.monotonic()
    ttft = 0.0
    tokens_generated = 0
    response_text = ""
    reasoning_text = ""
    prompt_tokens = 0
    completion_tokens = 0

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                if "error" in chunk:
                    logger.warning("API error in SSE stream: %s", chunk["error"])
                    continue
                # Extract usage from final chunk (some providers send this)
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                delta = chunk["choices"][0].get("delta", {})
                content = delta.get("content", "")
                reasoning = delta.get("reasoning_content", "")
                # Count reasoning_content tokens (thinking models like Qwen3.5)
                if reasoning:
                    if ttft == 0.0:
                        ttft = (time.monotonic() - start) * 1000
                    reasoning_text += reasoning
                    tokens_generated += 1
                if content:
                    if ttft == 0.0:
                        ttft = (time.monotonic() - start) * 1000
                    response_text += content
                    tokens_generated += 1
            except (json.JSONDecodeError, KeyError, IndexError):
                continue

    # For thinking models: if content was empty but reasoning had text,
    # use reasoning as fallback (some models put everything there)
    if not response_text.strip() and reasoning_text.strip():
        response_text = reasoning_text
    elif reasoning_text.strip() and response_text.strip():
        # Combine both so answer extractors can see the full output.
        # Wrap reasoning in <think> tags so existing strip logic works.
        response_text = f"<think>{reasoning_text}</think>\n{response_text}"

    total_ms = (time.monotonic() - start) * 1000
    tps = tokens_generated / (total_ms / 1000) if total_ms > 0 else 0
    # Use delta-count as fallback when provider doesn't send usage chunk
    if completion_tokens == 0:
        completion_tokens = tokens_generated
    return response_text, tps, ttft, total_ms, prompt_tokens, completion_tokens


def call_openai_with_tools(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    api_key: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], int, int, float]:
    """Call OpenAI-compatible API with tool/function definitions (non-streaming).

    Returns (response_message, prompt_tokens, completion_tokens, total_ms).
    response_message is the full message dict from choices[0].message.
    """
    url = f"{base_url}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "tools": tools,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }).encode()

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.monotonic()
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")

    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())

    total_ms = (time.monotonic() - start) * 1000
    message = data["choices"][0]["message"]
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)

    return message, prompt_tokens, completion_tokens, total_ms
