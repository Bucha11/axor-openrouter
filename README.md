# axor-openrouter

[![CI](https://github.com/Bucha11/axor-openrouter/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Bucha11/axor-openrouter/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/axor-openrouter?cacheSeconds=300)](https://pypi.org/project/axor-openrouter/)
[![Python](https://img.shields.io/pypi/pyversions/axor-openrouter?cacheSeconds=300)](https://pypi.org/project/axor-openrouter/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**OpenAI-compatible backend adapter for [axor-core](https://github.com/Bucha11/axor-core)** —
OpenRouter, DeepSeek, Kimi, Qwen, GLM, MiniMax, Mistral, xAI, Groq, Together,
Fireworks, Ollama, vLLM, LM Studio, or any custom OpenAI-compatible endpoint.

Runs the model as a governed agent under axor-core's governance
kernel — streaming tool use, cost/rate tracking, and a full audit trail — while
keeping all governance logic in the kernel, never in the adapter.

---

## Installation

```bash
pip install axor-openrouter
```

Requires an [OpenRouter API key](https://openrouter.ai/keys).

Optional behavioral-security observers (axor-probe / axor-sentinel):

```bash
pip install "axor-openrouter[security]"
```

---

## Quick start

```python
import asyncio
from axor_openrouter import make_session

session = make_session(
    api_key="sk-or-...",
    handlers=[MyReadHandler()],  # axor_core ToolHandlers the model may call
)

async def main():
    result = await session.run("explain this code")
    print(result.output)

asyncio.run(main())
```

Enable the optional observers (requires the `[security]` extra):

```python
session = make_session(
    api_key="sk-or-...",
    enable_sentinel=True,        # cross-session reputation (axor-sentinel)
    probe_pipeline=my_pipeline,  # behavioral drift probes (axor-probe)
)
# drain probe-flagged sessions for the sentinel audit cycle:
sessions = session.axor_security.drain_sentinel()
```

---

## Other providers

Every OpenAI-compatible chat-completions endpoint is a preset; OpenRouter is one
of them. Pick one with `make_executor` (an axor-core `Invokable`):

```python
from axor_openrouter import make_executor

executor = make_executor("deepseek", api_key=KEY, model="deepseek-chat")
executor = make_executor("qwen-intl", api_key=KEY, model="qwen-plus", thinking=True)
executor = make_executor("ollama", model="qwen3-coder")              # local, no key
executor = make_executor(
    "custom",
    base_url="https://llm.internal/v1",                              # "/chat/completions" is appended
    api_key=KEY,
    model="my-model",
    extra_headers={"X-Team": "core"},
)
```

`base_url` and `extra_headers` override the preset's for any provider (e.g. a
Model Studio workspace domain, a proxy). For a non-`Authorization` key header
build the transport yourself:
`OpenAICompatTransport(base_url, auth_header="api-key", auth_scheme="")`.

Executor options: `max_tokens`, `thinking` (Qwen `enable_thinking`, GLM
`thinking.type`; refused on presets without a documented switch),
`parallel_tool_calls` (sent where the vendor documents it, and `False` is
enforced client-side everywhere), `extra_body` (merged into every request),
`tier_mapper`, and for OpenRouter `provider_prefs`.

| id | Base URL | Verified | Quirks set by the preset |
|---|---|---|---|
| `openrouter` | `https://openrouter.ai/api/v1` | yes | `HTTP-Referer`/`X-Title` headers |
| `deepseek` | `https://api.deepseek.com` | yes | reasoning echoed back; max output 393216 |
| `kimi` / `kimi-cn` | `https://api.moonshot.ai/v1` / `https://api.moonshot.cn/v1` | yes | reasoning echoed back; no `temperature`; `max_tokens` 16000 by default |
| `qwen-intl` / `qwen-cn` | `https://dashscope-intl.aliyuncs.com/compatible-mode/v1` / `https://dashscope.aliyuncs.com/compatible-mode/v1` | yes (legacy domains; workspace domains preferred, pass `base_url`) | reasoning echoed back; `enable_thinking` |
| `glm` | `https://api.z.ai/api/paas/v4` | yes | reasoning echoed back; `thinking.type` |
| `minimax` | `https://api.minimax.io/v1` | yes | `reasoning_split: true`; reasoning echoed back; `max_completion_tokens` |
| `mistral` | `https://api.mistral.ai/v1` | yes | `parallel_tool_calls` param; `model_length` finish |
| `xai` | `https://api.x.ai/v1` | yes | `parallel_tool_calls` param |
| `groq` | `https://api.groq.com/openai/v1` | yes | — |
| `together` | `https://api.together.ai/v1` | yes | — |
| `fireworks` | `https://api.fireworks.ai/inference/v1` | yes | — |
| `ollama` | `http://localhost:11434/v1` | yes | no key |
| `vllm` | `http://localhost:8000/v1` | yes | no key (unless `--api-key`) |
| `lmstudio` | `http://localhost:1234/v1` | URL yes, keyless assumed | no key |
| `custom` | your `base_url` | — | none |

"Verified" = checked against the vendor's own docs on 2026-12-06; each preset
records its source page (`PRESETS[id].source`). Model names are never part of
a preset.

### Fail-closed normalisation

The stream is validated chunk by chunk (`StreamAccumulator`) and every tool call
again before it reaches the kernel (`OpenAICompatNormalizer`, axor-core's
`ProviderNormalizer`). Unknown shapes — legacy `delta.function_call`,
non-function tool types, non-string arguments, unknown `finish_reason`, a
non-JSON SSE line, a mid-stream `error` — raise `UnknownProviderFormatError`;
malformed calls (bad JSON arguments, missing id or name, tool calls cut off by
`length`, several calls with `parallel_tool_calls=False`) raise
`NormalizerError`. The executor turns either into one `ERROR` event and stops;
nothing is passed through.

Handled vendor differences: tool-call fragments with id/name only in the first
fragment, repeated in every fragment, or without `index`; `finish_reason`
`tool_calls`, `function_call`, or `stop` with tool calls (Ollama); usage from
`prompt_tokens_details.cached_tokens` (OpenAI/OpenRouter/Mistral),
`cache_write_tokens`, and DeepSeek `prompt_cache_hit_tokens` /
`prompt_cache_miss_tokens` (misses are uncached input, not cache writes);
usage is summed over all model calls of a run.

---

## What it does

`axor-openrouter` is a thin **adapter** (Layer 1–4 integration): it speaks the
OpenAI-compatible HTTP/streaming API and presents the model to axor-core as a governed
executor. It does **not** contain policy, capability, or intent logic — those
live in axor-core, and CI enforces this separation.

- streaming tool-use interception via axor-core's `ToolResultBus`
- provider presets for OpenAI-compatible vendors (`presets`)
- per-model cost rates fetched from OpenRouter (`rates/catalog`)
- model cascade / routing (`cascade`)
- optional `[security]` wiring of axor-probe and axor-sentinel observers

---

## License

MIT.
