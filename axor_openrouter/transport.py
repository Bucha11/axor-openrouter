from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import httpx
from axor_core.errors.exceptions import NormalizerError, UnknownProviderFormatError

from axor_openrouter._version import __version__
from axor_openrouter.normalizer import PROVIDER, parse_tool_call
from axor_openrouter.presets import PRESETS

if TYPE_CHECKING:
    from axor_openrouter.presets import ProviderPreset

log = logging.getLogger("axor.openrouter.transport")

_USER_AGENT = f"axor-openrouter/{__version__}"

# finish_reason values documented by OpenAI and the vendors in presets.py
# (Mistral adds "model_length"; DeepSeek adds "insufficient_system_resource"
# and "aborted"; OpenRouter normalises to "error"). Anything else is rejected.
_TOOL_FINISH = frozenset({"tool_calls", "function_call"})
_LENGTH_FINISH = frozenset({"length", "model_length"})
_FAILED_FINISH = frozenset({"content_filter", "error", "insufficient_system_resource", "aborted"})
KNOWN_FINISH_REASONS = _TOOL_FINISH | _LENGTH_FINISH | _FAILED_FINISH | {"stop"}


class TransportError(RuntimeError):
    """Raised on non-2xx HTTP responses or network failures."""
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:200]}")


class OpenAICompatTransport:
    """
    Thin async HTTP/SSE client for any OpenAI-compatible
    ``POST {base_url}/chat/completions`` endpoint.

    The API key goes into ``auth_header`` as ``"{auth_scheme} {key}"`` (bare key
    when ``auth_scheme`` is empty); no header is sent when the key is None
    (local servers). The key is never logged.
    """

    def __init__(
        self,
        base_url: str,
        *,
        auth_header: str = "Authorization",
        auth_scheme: str = "Bearer",
        extra_headers: dict[str, str] | None = None,
        stream_usage: bool = True,
        timeout: float = 120.0,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._auth_header = auth_header
        self._auth_scheme = auth_scheme
        self._extra_headers = dict(extra_headers or {})
        self._stream_usage = stream_usage
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    @classmethod
    def from_preset(
        cls,
        preset: ProviderPreset,
        *,
        base_url: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> OpenAICompatTransport:
        return cls(
            base_url or preset.base_url,
            auth_header=preset.auth_header,
            auth_scheme=preset.auth_scheme,
            extra_headers={**preset.extra_headers, **(extra_headers or {})},
            stream_usage=preset.stream_usage,
            timeout=timeout,
        )

    @property
    def url(self) -> str:
        return self._url

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self._timeout, connect=10.0),
                http2=True,
            )
        return self._client

    def _headers(self, api_key: str | None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
            **self._extra_headers,
        }
        if api_key:
            value = f"{self._auth_scheme} {api_key}" if self._auth_scheme else api_key
            headers[self._auth_header] = value
        return headers

    async def stream(
        self,
        api_key: str | None,
        body: dict,
    ) -> AsyncIterator[dict]:
        """
        POST the body with stream=True and yield each parsed SSE data payload.

        Skips comment lines and stops at the [DONE] sentinel.
        Raises TransportError on non-2xx responses and network failures, and
        UnknownProviderFormatError on a data line that is not JSON.
        """
        payload = dict(body)
        payload["stream"] = True
        if self._stream_usage:
            payload["stream_options"] = {"include_usage": True}

        client = await self._get_client()
        try:
            async with client.stream(
                "POST",
                self._url,
                json=payload,
                headers=self._headers(api_key),
            ) as resp:
                if resp.status_code >= 400:
                    body_text = await resp.aread()
                    raise TransportError(resp.status_code, body_text.decode(errors="replace"))

                async for line in resp.aiter_lines():
                    if not line or line.startswith(":"):  # blank / SSE comment
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].lstrip(" ")
                    if data == "[DONE]":
                        break
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise UnknownProviderFormatError(
                            PROVIDER, f"non-JSON SSE data line: {data[:100]!r}"
                        ) from exc
        except httpx.TimeoutException as exc:
            raise TransportError(0, f"timeout: {exc}") from exc
        except httpx.RequestError as exc:
            raise TransportError(0, f"request error: {exc}") from exc

    async def aclose(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()


class OpenRouterTransport(OpenAICompatTransport):
    """The OpenRouter preset of :class:`OpenAICompatTransport`."""

    def __init__(
        self,
        http_referer: str = "https://github.com/Bucha11/axor-openrouter",
        x_title: str = "axor-openrouter",
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            PRESETS["openrouter"].base_url,
            extra_headers={"HTTP-Referer": http_referer, "X-Title": x_title},
            timeout=timeout,
        )


class StreamAccumulator:
    """
    Accumulates streamed chat-completion chunks into one assistant turn:
    text, reasoning, tool calls, finish_reason and usage.

    Fail-closed: a chunk whose shape is not recognised raises
    UnknownProviderFormatError; a recognised but inconsistent one raises
    NormalizerError. Unknown extra keys in a delta are ignored only when they
    carry no tool call (``delta.function_call`` is rejected).

    Tool-call fragments are matched to calls by ``index``. Vendors differ:
      - OpenAI/DeepSeek: id, type and name only in the first fragment, later
        fragments carry only ``index`` and an ``arguments`` piece;
      - some repeat id/name in every fragment (accepted when identical);
      - some omit ``index`` (matched by ``id``, else the latest call);
      - a new ``id`` on an index already in use starts a new call.
    """

    def __init__(self) -> None:
        self._text_parts: list[str] = []
        self._reasoning_parts: list[str] = []
        self._calls: list[dict] = []           # in arrival order
        self._by_index: dict[int, dict] = {}   # current call per stream index
        self._by_id: dict[str, dict] = {}
        self._finish_reason: str = ""
        self._usage: dict = {}

    def feed(self, chunk: dict) -> None:
        if not isinstance(chunk, dict):
            raise UnknownProviderFormatError(PROVIDER, type(chunk).__name__)
        if chunk.get("error") is not None:
            err = chunk["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise NormalizerError(PROVIDER, f"provider error in stream: {msg}")

        # Usage arrives in the final chunk (often with empty choices); some
        # providers send an explicit null on the others.
        usage = chunk.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise UnknownProviderFormatError(PROVIDER, f"usage of type {type(usage).__name__}")
            if usage:
                self._usage = usage

        choices = chunk.get("choices")
        if not choices:
            return
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise UnknownProviderFormatError(PROVIDER, "choices must be a one-element list")
        choice = choices[0]

        finish = choice.get("finish_reason")
        if finish is not None:
            if finish not in KNOWN_FINISH_REASONS:
                raise UnknownProviderFormatError(PROVIDER, f"finish_reason {finish!r}")
            self._finish_reason = finish

        delta = choice.get("delta")
        if delta is None:
            return
        if not isinstance(delta, dict):
            raise UnknownProviderFormatError(PROVIDER, f"delta of type {type(delta).__name__}")
        if delta.get("function_call") is not None:
            raise UnknownProviderFormatError(PROVIDER, "legacy delta.function_call")

        text = delta.get("content")
        if text is not None:
            if not isinstance(text, str):
                raise UnknownProviderFormatError(PROVIDER, f"delta.content of type {type(text).__name__}")
            self._text_parts.append(text)

        # DeepSeek/Kimi/Qwen/GLM/MiniMax: reasoning_content; OpenRouter, Ollama: reasoning
        for key in ("reasoning_content", "reasoning"):
            part = delta.get(key)
            if part is not None:
                if not isinstance(part, str):
                    raise UnknownProviderFormatError(PROVIDER, f"delta.{key} of type {type(part).__name__}")
                self._reasoning_parts.append(part)

        tool_calls = delta.get("tool_calls")
        if tool_calls is None:
            return
        if not isinstance(tool_calls, list):
            raise UnknownProviderFormatError(PROVIDER, "delta.tool_calls must be a list")
        for fragment in tool_calls:
            self._feed_tool_fragment(fragment)

    def _feed_tool_fragment(self, frag: object) -> None:
        if not isinstance(frag, dict):
            raise UnknownProviderFormatError(PROVIDER, "tool call fragment is not an object")
        if frag.get("type") not in (None, "function"):
            raise UnknownProviderFormatError(PROVIDER, f"tool call type {frag.get('type')!r}")
        fn = frag.get("function") or {}
        if not isinstance(fn, dict):
            raise UnknownProviderFormatError(PROVIDER, "tool call function is not an object")
        index = frag.get("index")
        if index is not None and not isinstance(index, int):
            raise UnknownProviderFormatError(PROVIDER, f"tool call index {index!r}")
        call_id = frag.get("id") or ""
        if not isinstance(call_id, str):
            raise UnknownProviderFormatError(PROVIDER, "tool call id is not a string")

        entry = self._find_entry(index, call_id)

        if call_id:
            entry["id"] = call_id
            self._by_id[call_id] = entry
        name = fn.get("name")
        if name:
            if not isinstance(name, str):
                raise UnknownProviderFormatError(PROVIDER, "function.name is not a string")
            if entry["name"] and entry["name"] != name:
                raise NormalizerError(
                    PROVIDER, f"tool call name changed mid-stream: {entry['name']!r} -> {name!r}"
                )
            entry["name"] = name
        args = fn.get("arguments")
        if args is not None:
            if not isinstance(args, str):
                raise UnknownProviderFormatError(
                    PROVIDER, f"function.arguments of type {type(args).__name__}"
                )
            entry["arguments"] += args

    def _find_entry(self, index: int | None, call_id: str) -> dict:
        if index is None:
            if call_id and call_id in self._by_id:
                return self._by_id[call_id]
            if call_id:
                return self._new_entry(None)
            if self._calls:
                return self._calls[-1]
            raise NormalizerError(PROVIDER, "tool call fragment without index or id")
        entry = self._by_index.get(index)
        if entry is None or (call_id and entry["id"] and entry["id"] != call_id):
            return self._new_entry(index)
        return entry

    def _new_entry(self, index: int | None) -> dict:
        entry = {"id": "", "name": "", "arguments": ""}
        self._calls.append(entry)
        if index is not None:
            self._by_index[index] = entry
        return entry

    # ── Results ───────────────────────────────────────────────────────────────

    @property
    def text(self) -> str:
        return "".join(self._text_parts)

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning_parts)

    @property
    def finish_reason(self) -> str:
        return self._finish_reason

    @property
    def usage(self) -> dict:
        return self._usage

    @property
    def tool_calls(self) -> list[dict]:
        """Accumulated tool calls in OpenAI format, in arrival order (unvalidated)."""
        return [
            {
                "id": e["id"],
                "type": "function",
                "function": {"name": e["name"], "arguments": e["arguments"]},
            }
            for e in self._calls
        ]

    def has_tool_calls(self) -> bool:
        return bool(self._calls)

    def outcome(self) -> str:
        """Classify the finished turn: "tool_calls", "stop" or "length".

        Raises NormalizerError when the turn cannot be trusted: no
        finish_reason, a tool-call finish with no tool calls, tool calls cut off
        or filtered, or a provider-side failure.
        """
        finish = self._finish_reason
        if not finish:
            raise NormalizerError(PROVIDER, "stream ended without finish_reason")
        if self._calls:
            # "stop" with tool calls: Ollama and some vLLM/llama.cpp builds.
            if finish in _TOOL_FINISH or finish == "stop":
                return "tool_calls"
            raise NormalizerError(PROVIDER, f"tool calls with finish_reason {finish!r}")
        if finish in _TOOL_FINISH:
            raise NormalizerError(PROVIDER, f"finish_reason {finish!r} without tool calls")
        if finish in _LENGTH_FINISH:
            return "length"
        if finish in _FAILED_FINISH:
            raise NormalizerError(PROVIDER, f"provider ended generation: {finish}")
        return "stop"

    def validated_tool_calls(self, parallel_tool_calls: bool | None = None) -> list[dict]:
        """Tool calls after fail-closed validation (see parse_tool_call).

        ``parallel_tool_calls=False`` rejects a turn with more than one call.
        """
        calls = self.tool_calls
        if parallel_tool_calls is False and len(calls) > 1:
            raise NormalizerError(
                PROVIDER, f"{len(calls)} tool calls in one turn with parallel_tool_calls off"
            )
        for call in calls:
            parse_tool_call(call)
        return calls
