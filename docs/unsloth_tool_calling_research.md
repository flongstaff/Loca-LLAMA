# Unsloth Tool-Calling Research for Qwen3.5 Models

**Date:** 2026-04-03
**Task:** #21 -- Research Unsloth tool-calling/function-calling profiles
**Status:** Research only, no code changes

---

## 1. Unsloth Tool-Calling Profile (Confirmed)

Unsloth's tool-calling guide uses a **single, consistent profile** across all tool-calling examples (story writing, math, Python code execution, terminal functions):

```
temperature = 0.15
top_p = 1.0
top_k = -1    (disabled)
min_p = 0.00
repetition_penalty = 1.0  (disabled, default)
```

**Source:** https://unsloth.ai/docs/basics/tool-calling-guide-for-local-llms

This is used in every `unsloth_inference()` call in their tutorial:
```python
unsloth_inference(messages, temperature=0.15, top_p=1.0, top_k=-1, min_p=0.00)
```

The default function signature uses different values (`temperature=0.7, top_p=0.95, top_k=40, min_p=0.01`) for general chat, but **every tool-calling invocation explicitly overrides to temp=0.15**.

### Why temp=0.15 for tool calling?

Tool calling requires **deterministic, structured output** (JSON function calls with exact parameter names and types). Lower temperature reduces randomness in token selection, making:
- Function name selection more reliable
- Parameter formatting more consistent
- JSON structure less likely to be malformed

The `top_p=1.0` and `top_k=-1` (disabled) settings mean **only temperature controls sampling** -- no nucleus or top-k filtering. This gives the model maximum vocabulary access while keeping generation focused.

---

## 2. Unsloth Devstral Profile (Confirms the Pattern)

Devstral (Mistral's agentic coding LLM) uses the **same profile** for tool calling, general chat, AND coding:

```
temperature = 0.15
min_p = 0.01
top_p = N/A (not specified)
top_k = N/A (not specified)
repetition_penalty = N/A (not specified)
```

**Source:** https://unsloth.ai/docs/models/tutorials/devstral-2

Note: Devstral uses `min_p=0.01` vs the tool-calling guide's `min_p=0.00` -- a very minor difference.

---

## 3. Qwen3.5 Official Recommended Settings (from Qwen/Unsloth)

Qwen3.5 has **four distinct profiles** published by Unsloth, none of which is a dedicated "tool calling" profile:

### Thinking Mode (reasoning enabled)

| Setting | General Tasks | Precise Coding (WebDev) |
|---------|--------------|------------------------|
| temperature | 1.0 | 0.6 |
| top_p | 0.95 | 0.95 |
| top_k | 20 | 20 |
| min_p | 0.0 | 0.0 |
| presence_penalty | 1.5 | 0.0 |
| repetition_penalty | 1.0 | 1.0 |

### Instruct (Non-Thinking) Mode

| Setting | General Tasks | Reasoning Tasks |
|---------|--------------|----------------|
| temperature | 0.7 | 1.0 |
| top_p | 0.8 | 0.95 |
| top_k | 20 | 40 |
| min_p | 0.0 | 0.0 |
| presence_penalty | 1.5 | 1.5 |
| repetition_penalty | 1.0 | 1.0 |

**Source:** https://unsloth.ai/docs/models/qwen3.5

### Qwen Official Function-Calling Settings (from qwen.readthedocs.io)

The Qwen documentation itself recommends slightly different values for function calling:

```
temperature = 0.7
top_p = 0.8
top_k = 50
min_p = 0.0
repetition_penalty = 1.05
```

**Source:** https://qwen.readthedocs.io/en/latest/framework/function_call.html

---

## 4. MoE-Specific Considerations (35B-A3B vs Dense)

### Qwen3.5-35B-A3B (MoE)
- Only ~3B parameters active per token (out of 35B total)
- **Faster inference** than dense 27B but slightly less accurate
- Same recommended settings as other Qwen3.5 models (no MoE-specific overrides)
- Unsloth improved tool-calling following chat template fixes (Mar 2026 update)
- For Qwen3.5 Small series (0.8B, 2B, 4B, 9B): reasoning is **disabled by default**

### Dense vs MoE for tool calling
- No published setting differences between MoE and dense Qwen3.5 models
- The 35B-A3B model has the same chat template and tool-calling format as 27B
- Unsloth's Mar 5 2026 update fixed tool-calling across **all** Qwen3.5 formats universally

---

## 5. Recommended Tool-Calling Profile for loca-llama

Based on the research, there are **three approaches**:

### Option A: Unsloth Universal Tool-Calling Profile
```python
# Used by Unsloth across ALL models for tool calling
temperature = 0.15
top_p = 1.0
top_k = -1       # disabled
min_p = 0.00
repetition_penalty = 1.0
```
**Pros:** Proven across many models, very deterministic, Unsloth-endorsed
**Cons:** Very low creativity, may not leverage Qwen3.5's strengths

### Option B: Qwen3.5-Specific Tool-Calling Profile
```python
# Qwen's own recommendation for function calling
temperature = 0.7
top_p = 0.8
top_k = 20
min_p = 0.0
repetition_penalty = 1.05
```
**Pros:** Officially from Qwen team, tested with Qwen models specifically
**Cons:** Higher temperature may produce less reliable tool calls

### Option C: Conservative Qwen3.5 Tool-Calling (compromise)
```python
# Blend: Unsloth's low temp with Qwen's other params
temperature = 0.15
top_p = 0.8
top_k = 20
min_p = 0.0
repetition_penalty = 1.0
```
**Pros:** Low temp for reliability, Qwen's filtering for quality
**Cons:** Untested combination

---

## 6. Coding Agent Mode Settings

For **coding agent** use (agentic coding with tool calling):

| Source | temperature | top_p | top_k | min_p | notes |
|--------|-----------|-------|-------|-------|-------|
| Unsloth (Devstral) | 0.15 | - | - | 0.01 | Same for chat, coding, tool calling |
| Qwen3.5 Thinking/Coding | 0.6 | 0.95 | 20 | 0.0 | "Precise coding tasks (e.g. WebDev)" |
| Qwen3.5 Non-Thinking/General | 0.7 | 0.8 | 20 | 0.0 | Standard instruct mode |

The **Qwen3.5 thinking mode coding profile** (temp=0.6) is the most relevant for agentic coding scenarios where the model needs to reason about code before generating tool calls.

---

## 7. gpt-oss Harmony Format

### What is Harmony?

Harmony is OpenAI's **response format** used exclusively by gpt-oss models. It defines conversation structure, reasoning output channels, and function call formatting. gpt-oss models **do not work correctly without Harmony**.

**Sources:** https://github.com/openai/harmony, https://developers.openai.com/cookbook/articles/openai-harmony

### Key Concepts

**Channels:** Every message must include a channel:
- `analysis` -- Hidden reasoning channel (like think tags in Qwen). Not shown to user.
- `commentary` -- Used for function/tool calls. All tool calls go to commentary channel.
- `final` -- Visible output to the user.

**Message Types:**
- `system` -- Contains metadata like knowledge cutoff, current date, reasoning level, valid channels
- `developer` -- The "system prompt" (instructions, tool definitions, output format)
- `user` / `assistant` -- Standard conversation roles

### System Message Format
```
Knowledge cutoff: 2024-06
Current date: 2025-08-06
Reasoning: high

# Valid channels: analysis, commentary, final. Channel must be included for every message.
```

### Reasoning Effort

The `reasoning_effort` parameter controls the model's thinking budget:
- `low` -- Minimal reasoning, faster responses
- `medium` -- Moderate reasoning (default in system message)
- `high` -- Extended chain-of-thought reasoning

### How to Set Reasoning Effort

**Method 1: Chat template kwargs (llama.cpp)**
```bash
llama-server ... --chat-template-kwargs '{"reasoning_effort": "low"}'
```

**Method 2: API parameter (vLLM / OpenAI-compatible)**
```json
{
  "model": "gpt-oss-20b",
  "messages": [...],
  "reasoning_effort": "low"
}
```

**Method 3: Transformers (apply_chat_template)**
```python
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
    reasoning_effort="low"
)
```

**Method 4: Responses API**
```python
response = client.responses.create(
    model=model,
    input="...",
    reasoning={"effort": "low", "summary": "auto"},
)
```

### Important Notes
- `reasoning_effort` is treated as a **hint** -- the model may ignore it
- There is **no way to completely disable reasoning** output
- The system message in Harmony automatically includes `Reasoning: medium` by default; the reasoning_effort parameter overrides this
- For tool calls, the commentary channel is used, not the final channel

**Sources:**
- https://huggingface.co/openai/gpt-oss-20b/discussions/47
- https://huggingface.co/openai/gpt-oss-20b/discussions/28

---

## 8. Summary Table: All Profiles

| Profile | temp | top_p | top_k | min_p | rep_pen | pres_pen | Source |
|---------|------|-------|-------|-------|---------|----------|--------|
| **Unsloth Tool Calling** | 0.15 | 1.0 | -1 | 0.00 | 1.0 | - | Unsloth docs |
| **Devstral All Modes** | 0.15 | - | - | 0.01 | - | - | Unsloth docs |
| Qwen3.5 Think/General | 1.0 | 0.95 | 20 | 0.0 | 1.0 | 1.5 | Unsloth/Qwen |
| Qwen3.5 Think/Coding | 0.6 | 0.95 | 20 | 0.0 | 1.0 | 0.0 | Unsloth/Qwen |
| Qwen3.5 Instruct/General | 0.7 | 0.8 | 20 | 0.0 | 1.0 | 1.5 | Unsloth/Qwen |
| Qwen3.5 Instruct/Reasoning | 1.0 | 0.95 | 40 | 0.0 | 1.0 | 1.5 | Unsloth/Qwen |
| Qwen Official Func-Call | 0.7 | 0.8 | 50 | 0.0 | 1.05 | - | Qwen docs |
| gpt-oss | 1.0 | 1.0 | 0 | 0.0 | - | - | OpenAI |

---

## 9. Action Items for loca-llama

1. **Add a "tool_calling" mode profile** to the model settings system with `temp=0.15, top_p=1.0, top_k=-1, min_p=0.0`
2. **Add a "coding_agent" mode profile** that uses `temp=0.6` (Qwen3.5 thinking/coding) or `temp=0.15` (Unsloth universal)
3. **Consider model-specific overrides:** Qwen3.5 may benefit from its own tool-calling profile using `top_k=20` instead of `-1`
4. **No MoE-specific settings needed** -- 35B-A3B uses the same profiles as dense models
5. **gpt-oss support:** If adding Harmony format support, `reasoning_effort` should be exposed as a parameter (separate from temperature settings)
