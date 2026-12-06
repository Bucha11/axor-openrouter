from __future__ import annotations

from axor_core.contracts.result import TokenUsage
from axor_core.errors.exceptions import UnknownProviderFormatError

from axor_openrouter.normalizer import PROVIDER


def decode_usage(
    or_usage: dict,
    context_tokens: int = 0,
) -> TokenUsage:
    """
    Convert an OpenAI-compatible /chat/completions usage dict to axor TokenUsage.

    Base fields (all vendors):
        prompt_tokens:     all input tokens, cached ones included
        completion_tokens: output (reasoning tokens included)

    Cache reads, first present wins:
        cache_read_input_tokens / input_cache_read_tokens   (Anthropic-style passthrough)
        prompt_cache_hit_tokens                              (DeepSeek)
        prompt_tokens_details.cached_tokens                  (OpenAI, OpenRouter, Mistral, DeepSeek)
    Cache writes, first present wins:
        cache_write_tokens / cache_creation_input_tokens
        prompt_tokens_details.cache_write_tokens             (OpenRouter)

    DeepSeek's prompt_cache_miss_tokens are ordinary uncached input
    (prompt_tokens = hit + miss), not cache writes.

    input_tokens in the result is the uncached remainder so cost maths does not
    bill cached tokens twice. A field of the wrong type raises
    UnknownProviderFormatError rather than being guessed at.
    """
    details = or_usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict):
        raise UnknownProviderFormatError(PROVIDER, "usage.prompt_tokens_details is not an object")

    prompt = _int(or_usage, "prompt_tokens")
    completion = _int(or_usage, "completion_tokens")

    cache_read = _first(
        (or_usage, "cache_read_input_tokens"),
        (or_usage, "input_cache_read_tokens"),
        (or_usage, "prompt_cache_hit_tokens"),
        (details, "cached_tokens"),
    )
    cache_write = _first(
        (or_usage, "cache_write_tokens"),
        (or_usage, "cache_creation_input_tokens"),
        (details, "cache_write_tokens"),
    )
    _int(or_usage, "prompt_cache_miss_tokens")  # type-check only; part of prompt_tokens

    uncached_input = max(0, prompt - cache_read - cache_write)

    return TokenUsage(
        input_tokens=uncached_input,
        output_tokens=completion,
        tool_tokens=0,
        context_tokens=context_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )


def _int(source: dict, key: str) -> int:
    value = source.get(key)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnknownProviderFormatError(PROVIDER, f"usage.{key} of type {type(value).__name__}")
    return value


def _first(*candidates: tuple[dict, str]) -> int:
    for source, key in candidates:
        value = _int(source, key)
        if value:
            return value
    return 0
