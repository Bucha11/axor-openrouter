from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from axor_core.contracts.invokable import Invokable
from axor_core.contracts.result import ExecutorEvent, ExecutorEventKind
from axor_core.errors.exceptions import NormalizerError

if TYPE_CHECKING:
    from axor_core.contracts.envelope import ExecutionEnvelope

    from axor_openrouter.cascade.tiers import TierMapper
    from axor_openrouter.governance.adaptive_router import AdaptiveRouter
    from axor_openrouter.governance.budget_subscriber import BudgetSubscriber
    from axor_openrouter.governance.cache_health import CacheHealthMonitor
    from axor_openrouter.routing.provider_prefs import ProviderPrefs

from axor_openrouter.bus import ToolResultBus
from axor_openrouter.envelope_codec import (
    append_tool_result,
    build_messages,
    build_tool_request_messages,
)
from axor_openrouter.normalizer import parse_tool_call
from axor_openrouter.presets import PRESETS, ProviderPreset
from axor_openrouter.tools import build_tools_with_extensions
from axor_openrouter.transport import (
    OpenAICompatTransport,
    StreamAccumulator,
    TransportError,
)
from axor_openrouter.usage_codec import decode_usage

log = logging.getLogger("axor.openrouter.executor")

_USAGE_KEYS = (
    "input_tokens", "output_tokens",
    "cache_creation_input_tokens", "cache_read_input_tokens",
)


class OpenAICompatExecutor(Invokable):
    """
    axor-core Invokable backed by any OpenAI-compatible chat-completions API.

    Implements the ToolResultBus pattern:
      - wrapper.py detects get_bus() and registers a push callback
      - intent_loop executes tools and pushes results to the bus
      - this executor yields TOOL_USE events, awaits bus.wait(), loops

    Vendor quirks come from ``preset`` (see presets.py). Every chunk and tool
    call is validated fail-closed; a shape it does not recognise ends the run
    with an ERROR event instead of reaching the kernel.

    Model selection: ``tier_mapper`` picks a model by envelope depth when
    given (AdaptiveRouter can shift it); otherwise ``model`` is used.
    """

    def __init__(
        self,
        api_key: str | None,
        model: str,
        transport: OpenAICompatTransport,
        tier_mapper: TierMapper | None = None,
        budget_subscriber: BudgetSubscriber | None = None,
        adaptive_router: AdaptiveRouter | None = None,
        cache_monitor: CacheHealthMonitor | None = None,
        *,
        preset: ProviderPreset | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        parallel_tool_calls: bool | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        preset = preset or PRESETS["custom"]
        if preset.requires_api_key and not api_key:
            raise ValueError(f"{preset.name} requires an api_key")
        if thinking is not None and preset.thinking_style is None:
            raise ValueError(f"{preset.name} has no documented thinking switch")
        if (
            max_tokens is not None
            and preset.max_output_tokens is not None
            and max_tokens > preset.max_output_tokens
        ):
            raise ValueError(
                f"max_tokens {max_tokens} exceeds {preset.name}'s limit {preset.max_output_tokens}"
            )
        self._api_key          = api_key
        self._default_model    = model
        self._transport        = transport
        self._tier_mapper      = tier_mapper
        self._budget_subscriber = budget_subscriber
        self._adaptive_router  = adaptive_router
        self._cache_monitor    = cache_monitor
        self._preset           = preset
        self._max_tokens       = max_tokens
        self._thinking         = thinking
        self._parallel_tool_calls = parallel_tool_calls
        self._extra_body       = dict(extra_body or {})
        self._bus              = ToolResultBus()

    @property
    def preset(self) -> ProviderPreset:
        return self._preset

    def get_bus(self) -> ToolResultBus:
        """Called by wrapper.py to register tool result injection."""
        return self._bus

    async def stream(
        self,
        envelope: ExecutionEnvelope,
    ) -> AsyncIterator[ExecutorEvent]:
        """
        Stream governed execution.

        Yields TEXT events during streaming, TOOL_USE when tools are needed,
        and a final STOP event with usage summed over every model call. Any
        transport or normalizer failure yields one ERROR event and ends.
        """
        depth = envelope.depth or (
            envelope.lineage.depth if envelope.lineage else 0
        )
        model = self._resolve_model(depth)
        messages = build_messages(envelope)
        tools = build_tools_with_extensions(envelope)
        totals = dict.fromkeys(_USAGE_KEYS, 0)

        # record routing decision in trace
        yield ExecutorEvent(
            kind=ExecutorEventKind.TEXT,
            payload={"_routing": {"model": model, "depth": depth}},
            node_id=envelope.node_id,
        )

        loop_count = 0
        while True:
            loop_count += 1
            if loop_count > 50:
                log.warning("executor: tool loop exceeded 50 iterations, stopping")
                break

            accumulator = StreamAccumulator()
            request_body = self._build_request_body(model, messages, tools, envelope)

            try:
                async for chunk in self._transport.stream(self._api_key, request_body):
                    accumulator.feed(chunk)
                    # stream text deltas in real time (reasoning is never emitted)
                    choices = chunk.get("choices") or []
                    if choices:
                        delta_text = (choices[0].get("delta") or {}).get("content")
                        if delta_text:
                            yield ExecutorEvent(
                                kind=ExecutorEventKind.TEXT,
                                payload={"text": delta_text},
                                node_id=envelope.node_id,
                            )
                outcome = accumulator.outcome()
                tool_calls = (
                    accumulator.validated_tool_calls(self._parallel_tool_calls)
                    if outcome == "tool_calls" else []
                )
                round_usage = decode_usage(
                    accumulator.usage, context_tokens=envelope.context.token_count
                )
            except TransportError as exc:
                log.error("transport error: %s", exc)
                yield ExecutorEvent(
                    kind=ExecutorEventKind.ERROR,
                    payload={"error": str(exc), "status": exc.status},
                    node_id=envelope.node_id,
                )
                return
            except NormalizerError as exc:
                log.error("normalizer rejected provider response: %s", exc)
                yield ExecutorEvent(
                    kind=ExecutorEventKind.ERROR,
                    payload={"error": str(exc), "kind": "normalizer"},
                    node_id=envelope.node_id,
                )
                return

            for key in _USAGE_KEYS:
                totals[key] += getattr(round_usage, key)

            if outcome == "tool_calls":
                reasoning = accumulator.reasoning if self._preset.echo_reasoning else None
                messages = build_tool_request_messages(
                    messages,
                    assistant_content=accumulator.text or None,
                    tool_calls=tool_calls,
                    reasoning=reasoning,
                    reasoning_field=self._preset.reasoning_field,
                )

                # Emit TOOL_USE for each tool call; wait for results via bus
                for tc in tool_calls:
                    call_id, tool_name, args = parse_tool_call(tc)
                    yield ExecutorEvent(
                        kind=ExecutorEventKind.TOOL_USE,
                        payload={
                            "tool":        tool_name,
                            "tool_use_id": call_id,
                            "args":        args,
                        },
                        node_id=envelope.node_id,
                    )
                    # Bus.wait() returns immediately — intent_loop already pushed result
                    _, result = await self._bus.wait()
                    append_tool_result(messages, call_id, result)

                    if self._cache_monitor is not None:
                        self._cache_monitor.record_tool_call()

                continue  # next LLM call with tool results in history

            # outcome is "stop" or "length" (answer cut at the token limit)
            if self._cache_monitor is not None:
                self._cache_monitor.record_usage(
                    cache_read=round_usage.cache_read_input_tokens,
                    total_input=(round_usage.input_tokens + round_usage.cache_read_input_tokens),
                )

            yield ExecutorEvent(
                kind=ExecutorEventKind.STOP,
                payload={
                    "usage": {
                        **totals,
                        "tool_tokens":    0,
                        "context_tokens": envelope.context.token_count,
                    },
                    "finish_reason": outcome,
                },
                node_id=envelope.node_id,
            )
            break

    # ── Private ───────────────────────────────────────────────────────────────────

    def _resolve_model(self, depth: int) -> str:
        """Pick model for this depth, applying adaptive tier shift if active."""
        if self._tier_mapper is None:
            return self._default_model
        shift = 0
        if self._adaptive_router is not None:
            shift = self._adaptive_router.current_shift()
        return self._tier_mapper.resolve(depth, tier_shift=shift) or self._default_model

    def _build_request_body(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict],
        envelope: ExecutionEnvelope,
    ) -> dict:
        preset = self._preset
        body: dict = {
            **preset.extra_body,
            **self._extra_body,
            "model": model,
            "messages": messages,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
            if self._parallel_tool_calls is not None and preset.parallel_tool_calls_param:
                body["parallel_tool_calls"] = self._parallel_tool_calls

        if envelope.deterministic and preset.send_temperature:
            body["temperature"] = 0

        max_tokens = self._max_tokens or preset.default_max_tokens
        if max_tokens is not None:
            body[preset.max_tokens_param] = max_tokens

        if self._thinking is not None:
            if preset.thinking_style == "enable_thinking":
                body["enable_thinking"] = self._thinking
            elif preset.thinking_style == "thinking_type":
                body["thinking"] = {"type": "enabled" if self._thinking else "disabled"}

        return body


class OpenRouterExecutor(OpenAICompatExecutor):
    """The OpenRouter preset, plus OpenRouter's ``provider`` routing preferences."""

    def __init__(
        self,
        api_key: str,
        model: str,
        transport: OpenAICompatTransport,
        tier_mapper: TierMapper | None = None,
        provider_prefs: ProviderPrefs | None = None,
        budget_subscriber: BudgetSubscriber | None = None,
        adaptive_router: AdaptiveRouter | None = None,
        cache_monitor: CacheHealthMonitor | None = None,
        **options: Any,
    ) -> None:
        options.setdefault("preset", PRESETS["openrouter"])
        super().__init__(
            api_key, model, transport, tier_mapper,
            budget_subscriber, adaptive_router, cache_monitor,
            **options,
        )
        self._provider_prefs = provider_prefs

    def _build_request_body(self, model, messages, tools, envelope) -> dict:
        body = super()._build_request_body(model, messages, tools, envelope)
        if self._provider_prefs is not None:
            provider_dict = self._provider_prefs.to_dict()
            if provider_dict:
                body["provider"] = provider_dict
        return body
