"""Fail-closed normalisation of OpenAI-compatible tool calls.

Implements axor-core's ``ProviderNormalizer`` contract: a recognised but
malformed tool call raises ``NormalizerError``; an unrecognised shape raises
``UnknownProviderFormatError``. Nothing passes through unchecked.
"""
from __future__ import annotations

import json
from typing import Any

from axor_core.contracts.anomaly import NormalizedIntent
from axor_core.contracts.intent import Intent, IntentKind
from axor_core.errors.exceptions import NormalizerError, UnknownProviderFormatError

try:  # axor-core >= 0.9 moved IntentNormalizer into the policy ring
    from axor_core.policy.normalizer import IntentNormalizer
except ImportError:  # axor-core 0.8
    from axor_core.node.normalizer import IntentNormalizer

PROVIDER = "openai-compat"


def parse_tool_call(raw: Any) -> tuple[str, str, dict]:
    """Validate one complete OpenAI-format tool call; return (id, name, args).

    Accepted shape: ``{"id": str, "type": "function",
    "function": {"name": str, "arguments": str}}`` where ``arguments`` is a
    JSON object (empty string means ``{}``).
    """
    if not isinstance(raw, dict):
        raise UnknownProviderFormatError(PROVIDER, type(raw).__name__)
    if raw.get("type", "function") != "function":
        raise UnknownProviderFormatError(PROVIDER, str(raw.get("type")))
    fn = raw.get("function")
    if not isinstance(fn, dict):
        raise UnknownProviderFormatError(PROVIDER, "tool call without a function object")
    call_id = raw.get("id")
    if not isinstance(call_id, str) or not call_id:
        raise NormalizerError(PROVIDER, "tool call missing id")
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise NormalizerError(PROVIDER, "tool call missing function.name")
    arguments = fn.get("arguments", "")
    if not isinstance(arguments, str):
        raise UnknownProviderFormatError(
            PROVIDER, f"function.arguments of type {type(arguments).__name__}"
        )
    try:
        args = json.loads(arguments) if arguments.strip() else {}
    except json.JSONDecodeError as exc:
        raise NormalizerError(PROVIDER, f"invalid JSON in function.arguments: {exc}") from exc
    if not isinstance(args, dict):
        raise NormalizerError(PROVIDER, "function.arguments must be a JSON object")
    return call_id, name, args


class OpenAICompatNormalizer:
    """``ProviderNormalizer`` for OpenAI chat-completions tool calls."""

    def __init__(self, workdir: str | None = None) -> None:
        self._intent_normalizer = IntentNormalizer(workdir=workdir)

    def normalize(self, raw_event: Any) -> NormalizedIntent:
        _, name, args = parse_tool_call(raw_event)
        intent = Intent(
            kind=IntentKind.TOOL_CALL,
            payload={"tool": name, "args": args},
            node_id="",
        )
        return self._intent_normalizer.normalize(intent)
