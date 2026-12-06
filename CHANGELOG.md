# Changelog

## 0.2.0 — Unreleased (dated when tagged)

First PyPI release.

### Added
- Generic OpenAI-compatible adapter: `OpenAICompatTransport` (configurable base
  URL, auth header/scheme, extra headers; no auth header when the key is None),
  `OpenAICompatExecutor`, `make_executor(provider, ...)`.
- Provider presets (`presets.PRESETS`): openrouter, deepseek, kimi, kimi-cn,
  qwen-intl, qwen-cn, glm, minimax, mistral, xai, groq, together, fireworks,
  ollama, vllm, lmstudio, custom. Each records the doc page its URL and quirks
  were checked against.
- Vendor quirks: reasoning carried back on the tool-call assistant message
  (DeepSeek, Kimi, Qwen, GLM, MiniMax); Qwen `enable_thinking` and GLM
  `thinking.type`; MiniMax `reasoning_split` and `max_completion_tokens`; Kimi
  without `temperature`; `parallel_tool_calls` sent where documented and `False`
  enforced client-side; per-preset max output tokens.
- `OpenAICompatNormalizer`, an axor-core `ProviderNormalizer` for OpenAI tool calls.
- Recorded-fixture tests (`tests/fixtures/openai_compat/`, hand-written from
  vendor docs).

### Changed
- `OpenRouterTransport` and `OpenRouterExecutor` are now the OpenRouter preset
  of the generic classes (same constructor arguments).
- Fail-closed streaming: unknown chunk shapes, unknown `finish_reason`, invalid
  tool-call JSON, missing tool-call id/name, a non-JSON SSE line or a mid-stream
  error now end the run with an `ERROR` event (previously: arguments became `{}`,
  bad lines were skipped, unknown finishes counted as a stop).
- Tool-call fragments are matched by index, id, or (without either) the latest
  call; `finish_reason` `function_call` and `stop` with tool calls run the tools.
- `STOP` usage is summed over every model call of the run (was: last call only)
  and carries `finish_reason` (`stop` or `length`).
- Usage: `prompt_tokens_details.cached_tokens` / `cache_write_tokens` are read;
  DeepSeek `prompt_cache_miss_tokens` count as uncached input (were booked as
  cache writes).

### Fixed
- `make_session` works with the current axor-core contracts: it builds a
  `GovernedSession` with a `CapabilityExecutor` holding the caller's `handlers`
  (it used to pass arguments `OpenRouterExecutor` does not take and an
  `ExecutionEnvelope` with fields that do not exist, and failed with TypeError on
  every call). `task`/`context_text`/`byok`/`enable_cache`/`response_cache`/
  `policy` are gone: run with `await session.run(task)`; other keyword arguments
  go to `GovernedSession`. `model=` pins one model; without it the depth cascade
  picks.
- Depend on `axor-core>=0.8.0,<0.14` (was `<0.9`); the suite passes on every
  axor-core minor from 0.8.0 to 0.13.1.
- Depend on `httpx[http2]`: the transport opens an HTTP/2 client and failed with
  ImportError without `h2`.
