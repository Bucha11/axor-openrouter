"""axor-openrouter: OpenAI-compatible backend adapter for axor-core.

OpenRouter is one preset; DeepSeek, Kimi, Qwen, GLM, MiniMax, Mistral, xAI,
Groq, Together, Fireworks, Ollama, vLLM, LM Studio and any custom
OpenAI-compatible endpoint are the others (see ``presets.PRESETS``).

Any provider
------------
    from axor_openrouter import make_executor

    executor = make_executor("deepseek", api_key="...", model="deepseek-chat")
    executor = make_executor("custom", base_url="https://llm.internal/v1", model="m")

OpenRouter session
------------------
    from axor_openrouter import make_session

    session = make_session(
        api_key="sk-or-...",
        handlers=[MyReadHandler()],   # axor_core ToolHandlers the model may call
    )
    result = await session.run("explain this code")

Without ``model`` the depth cascade picks the model (``tier_config`` or the
default tiers); with ``model`` every call uses it. Routing preferences:
``sort``, ``max_prompt_price``, ``fallback``. Other keyword arguments go to
``GovernedSession`` (``soft_token_limit``, ``mode``, ``memory_provider``, ...).
"""
from __future__ import annotations

from typing import Any

from axor_core.capability.executor import CapabilityExecutor, ToolHandler
from axor_core.worker.session import GovernedSession

from .cascade.tiers import DEFAULT_TIERS, TierMapper, load_cascade_config_if_exists
from .executor import OpenAICompatExecutor, OpenRouterExecutor
from .normalizer import OpenAICompatNormalizer
from .presets import PRESETS, ProviderPreset, get_preset
from .routing.provider_prefs import ProviderPrefs
from .security import SecurityObservers, build_observers
from .transport import OpenAICompatTransport, OpenRouterTransport

__all__ = [
    "PRESETS",
    "OpenAICompatExecutor",
    "OpenAICompatNormalizer",
    "OpenAICompatTransport",
    "OpenRouterExecutor",
    "OpenRouterTransport",
    "ProviderPreset",
    "SecurityObservers",
    "build_observers",
    "get_preset",
    "make_executor",
    "make_session",
]


def make_executor(
    provider: str,
    *,
    model: str,
    api_key: str | None = None,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    **options: Any,
) -> OpenAICompatExecutor:
    """Build an executor for a preset (``"custom"`` needs ``base_url``).

    ``base_url`` and ``extra_headers`` override/extend the preset's. Other
    keyword arguments go to the executor: ``max_tokens``, ``thinking``,
    ``parallel_tool_calls``, ``extra_body``, ``tier_mapper``, and for
    OpenRouter ``provider_prefs``.
    """
    preset = get_preset(provider)
    transport = OpenAICompatTransport.from_preset(
        preset, base_url=base_url, extra_headers=extra_headers, timeout=timeout,
    )
    cls = OpenRouterExecutor if preset.id == "openrouter" else OpenAICompatExecutor
    return cls(api_key, model, transport, preset=preset, **options)


def make_session(
    *,
    api_key: str,
    model: str | None = None,
    handlers: list[ToolHandler] | tuple[ToolHandler, ...] = (),
    # Routing / cascade
    tier_config: str | None = None,
    sort: str = "quality",
    max_prompt_price: float | None = None,
    fallback: bool = True,
    transport: OpenAICompatTransport | None = None,
    # Optional security observers (P-34: behind the [security] extra)
    probe_pipeline=None,
    enable_sentinel: bool = False,
    **session_kwargs: Any,
) -> GovernedSession:
    """Build a GovernedSession backed by OpenRouter.

    ``handlers`` are the ``ToolHandler``s the model may call; the built-in
    read/write/bash/search/glob names have OpenAI schemas here. Run it
    with ``await session.run(task)``.

    Optional security observers are wired here — the adapter is the composition
    root. Passing ``probe_pipeline`` enables an axor-probe context tap; setting
    ``enable_sentinel=True`` enables an axor-sentinel session sink. Both require
    the ``[security]`` extra (``pip install axor-openrouter[security]``) and an
    axor-core whose ``GovernedSession`` takes ``context_taps`` / ``session_sink``.
    """
    preset = PRESETS["openrouter"]
    if model is None:
        tiers = load_cascade_config_if_exists(tier_config) if tier_config else DEFAULT_TIERS
        tier_mapper: TierMapper | None = TierMapper(tiers)
        model = tiers[0].model
    else:
        tier_mapper = None

    executor = OpenRouterExecutor(
        api_key,
        model,
        transport or OpenAICompatTransport.from_preset(preset),
        tier_mapper,
        ProviderPrefs(sort=sort, max_prompt_price=max_prompt_price, allow_fallbacks=fallback),
    )

    capability_executor = CapabilityExecutor()
    for handler in handlers:
        capability_executor.register(handler)

    observers = build_observers(
        probe_pipeline=probe_pipeline,
        enable_sentinel=enable_sentinel,
    )
    if observers.context_tap is not None:
        session_kwargs["context_taps"] = [
            *(session_kwargs.get("context_taps") or []), observers.context_tap,
        ]
    if observers.session_sink is not None:
        if session_kwargs.get("session_sink") is not None:
            raise ValueError("pass either session_sink or enable_sentinel, not both")
        session_kwargs["session_sink"] = observers.session_sink

    session = GovernedSession(
        executor=executor,
        capability_executor=capability_executor,
        **session_kwargs,
    )
    session.axor_security = observers
    return session
