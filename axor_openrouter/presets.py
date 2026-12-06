"""Provider presets for OpenAI-compatible chat-completions endpoints.

A preset is data only: where to send the request, how to authenticate, and
which vendor quirks the executor must honour. Model names are never part of a
preset (they move monthly; the caller picks the model).

``verified`` means the base URL (and every quirk flag set on the preset) was
checked against the vendor's own documentation on ``checked``; ``source``
names that page. Unverified presets work the same way but should be checked
before relying on them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# How a vendor exposes a thinking on/off switch in the request body.
#   "enable_thinking": Qwen (Model Studio) — top-level ``enable_thinking: bool``
#   "thinking_type":   GLM (Z.ai)          — ``thinking: {"type": "enabled"|"disabled"}``
ThinkingStyle = Literal["enable_thinking", "thinking_type"]


@dataclass(frozen=True)
class ProviderPreset:
    id: str
    name: str
    base_url: str                     # OpenAI-style root; "/chat/completions" is appended
    verified: bool
    source: str = ""
    checked: str = ""
    auth_header: str = "Authorization"
    auth_scheme: str = "Bearer"       # "" sends the key bare (e.g. "api-key: <key>")
    requires_api_key: bool = True
    extra_headers: dict[str, str] = field(default_factory=dict)
    # Fields merged verbatim into every request body.
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Carry the model's reasoning back on the assistant tool-call message of the
    # next request. Required by DeepSeek (400 otherwise), Kimi, GLM, MiniMax;
    # recommended by Qwen.
    echo_reasoning: bool = False
    # Name of the field reasoning is echoed under.
    reasoning_field: str = "reasoning_content"
    # Vendor documents the ``parallel_tool_calls`` request parameter.
    parallel_tool_calls_param: bool = False
    thinking_style: ThinkingStyle | None = None
    # Documented hard limit for output tokens (None: not documented).
    max_output_tokens: int | None = None
    # Sent when the caller sets no max_tokens (None: send nothing).
    default_max_tokens: int | None = None
    max_tokens_param: str = "max_tokens"
    # False for vendors that fix temperature and ask callers not to send it.
    send_temperature: bool = True
    # Request usage in the final streamed chunk (stream_options.include_usage).
    stream_usage: bool = True


_CHECKED = "2026-12-06"

PRESETS: dict[str, ProviderPreset] = {p.id: p for p in (
    ProviderPreset(
        id="openrouter", name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        verified=True, checked=_CHECKED,
        source="https://openrouter.ai/docs/api/reference/overview",
        extra_headers={
            "HTTP-Referer": "https://github.com/Bucha11/axor-openrouter",
            "X-Title": "axor-openrouter",
        },
        reasoning_field="reasoning",
    ),
    ProviderPreset(
        id="deepseek", name="DeepSeek",
        base_url="https://api.deepseek.com",
        verified=True, checked=_CHECKED,
        source="https://api-docs.deepseek.com/guides/thinking_mode",
        echo_reasoning=True,
        max_output_tokens=393_216,
    ),
    ProviderPreset(
        id="kimi", name="Moonshot Kimi (global)",
        base_url="https://api.moonshot.ai/v1",
        verified=True, checked=_CHECKED,
        source="https://platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model",
        echo_reasoning=True,
        default_max_tokens=16_000,
        send_temperature=False,
    ),
    ProviderPreset(
        id="kimi-cn", name="Moonshot Kimi (China)",
        base_url="https://api.moonshot.cn/v1",
        verified=True, checked=_CHECKED,
        source="https://platform.kimi.com/docs/api/chat.md",
        echo_reasoning=True,
        default_max_tokens=16_000,
        send_temperature=False,
    ),
    # Model Studio prefers workspace domains
    # (https://{WorkspaceId}.<region>.maas.aliyuncs.com/compatible-mode/v1);
    # the legacy domains below "remain available". Pass base_url= to use yours.
    ProviderPreset(
        id="qwen-intl", name="Qwen / Model Studio (Singapore)",
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        verified=True, checked=_CHECKED,
        source="https://www.alibabacloud.com/help/en/model-studio/deep-thinking",
        echo_reasoning=True,
        thinking_style="enable_thinking",
    ),
    ProviderPreset(
        id="qwen-cn", name="Qwen / Model Studio (Beijing)",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        verified=True, checked=_CHECKED,
        source="https://www.alibabacloud.com/help/en/model-studio/deep-thinking",
        echo_reasoning=True,
        thinking_style="enable_thinking",
    ),
    ProviderPreset(
        id="glm", name="GLM (Z.ai)",
        base_url="https://api.z.ai/api/paas/v4",
        verified=True, checked=_CHECKED,
        source="https://docs.z.ai/guides/capabilities/thinking-mode",
        echo_reasoning=True,
        thinking_style="thinking_type",
    ),
    ProviderPreset(
        id="minimax", name="MiniMax",
        base_url="https://api.minimax.io/v1",
        verified=True, checked=_CHECKED,
        source="https://platform.minimax.io/docs/api-reference/text-openai-api",
        # Without reasoning_split the thinking arrives inside <think> tags in
        # content and would leak into the answer text.
        extra_body={"reasoning_split": True},
        echo_reasoning=True,
        max_tokens_param="max_completion_tokens",
    ),
    ProviderPreset(
        id="mistral", name="Mistral",
        base_url="https://api.mistral.ai/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.mistral.ai/api/endpoint/chat",
        parallel_tool_calls_param=True,
    ),
    ProviderPreset(
        id="xai", name="xAI",
        base_url="https://api.x.ai/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.x.ai/developers/rest-api-reference/inference/chat-completions.md",
        parallel_tool_calls_param=True,
    ),
    ProviderPreset(
        id="groq", name="Groq",
        base_url="https://api.groq.com/openai/v1",
        verified=True, checked=_CHECKED,
        source="https://console.groq.com/docs/openai",
    ),
    ProviderPreset(
        id="together", name="Together AI",
        base_url="https://api.together.ai/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.together.ai/docs/openai-api-compatibility",
    ),
    ProviderPreset(
        id="fireworks", name="Fireworks AI",
        base_url="https://api.fireworks.ai/inference/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.fireworks.ai/tools-sdks/openai-compatibility",
    ),
    ProviderPreset(
        id="ollama", name="Ollama (local)",
        base_url="http://localhost:11434/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.ollama.com/api/openai-compatibility",
        requires_api_key=False,
    ),
    ProviderPreset(
        id="vllm", name="vLLM (local)",
        base_url="http://localhost:8000/v1",
        verified=True, checked=_CHECKED,
        source="https://docs.vllm.ai/en/latest/getting_started/quickstart.html",
        requires_api_key=False,
    ),
    # Docs give the URL but say nothing about keys; assumed keyless locally.
    ProviderPreset(
        id="lmstudio", name="LM Studio (local)",
        base_url="http://localhost:1234/v1",
        verified=False, checked=_CHECKED,
        source="https://lmstudio.ai/docs/developer/openai-compat",
        requires_api_key=False,
    ),
    ProviderPreset(
        id="custom", name="Custom OpenAI-compatible endpoint",
        base_url="",
        verified=False,
        requires_api_key=False,
    ),
)}


def get_preset(provider: str) -> ProviderPreset:
    try:
        return PRESETS[provider]
    except KeyError:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown provider {provider!r}; known: {known}") from None
