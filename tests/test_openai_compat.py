"""Recorded-fixture tests for the OpenAI-compatible adapter and its vendor quirks.

Fixtures in tests/fixtures/openai_compat/ are hand-written from each vendor's
documented response shapes (the "source" key names the page); no real API is
ever called. Each test replays a fixture through the executor with a fake
transport and checks both the events and the request bodies sent.
"""
from __future__ import annotations

import copy
import json
import pathlib

import httpx
import pytest
import respx
from axor_core.contracts.normalizer import ProviderNormalizer
from axor_core.contracts.result import ExecutorEventKind
from axor_core.errors.exceptions import NormalizerError, UnknownProviderFormatError

from axor_openrouter import (
    PRESETS,
    OpenAICompatExecutor,
    OpenAICompatNormalizer,
    OpenAICompatTransport,
    OpenRouterExecutor,
    get_preset,
    make_executor,
)
from axor_openrouter.transport import StreamAccumulator
from axor_openrouter.usage_codec import decode_usage
from tests.conftest import _build_envelope

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "openai_compat"
TOOLS = ["read", "glob", "search", "bash"]


def load(name: str) -> list[list[dict]]:
    return json.loads((FIXTURES / f"{name}.json").read_text())["rounds"]


class FakeTransport:
    """Replays fixture rounds; records a deep copy of every request body."""

    def __init__(self, rounds: list[list[dict]]) -> None:
        self.rounds = list(rounds)
        self.bodies: list[dict] = []

    async def stream(self, api_key, body):
        self.bodies.append(copy.deepcopy(body))
        for chunk in self.rounds.pop(0):
            yield chunk


async def run(executor, envelope, results=None):
    """Drive executor.stream, answering every TOOL_USE from ``results``."""
    events = []
    results = list(results or [])
    gen = executor.stream(envelope)
    async for event in gen:
        events.append(event)
        if event.kind == ExecutorEventKind.TOOL_USE:
            executor.get_bus().push(event.payload["tool_use_id"], results.pop(0) if results else "ok")
    return events


def executor_for(provider: str, rounds, **options):
    transport = FakeTransport(rounds)
    preset = get_preset(provider)
    cls = OpenRouterExecutor if provider == "openrouter" else OpenAICompatExecutor
    ex = cls("sk-test", "some-model", transport, preset=preset, **options)
    return ex, transport


@pytest.fixture()
def env(lineage, policy):
    return _build_envelope(lineage, policy, allowed_tools=TOOLS)


def kinds(events):
    return [e.kind for e in events]


def error_of(events) -> str:
    errors = [e for e in events if e.kind == ExecutorEventKind.ERROR]
    assert errors, f"expected an ERROR event, got {kinds(events)}"
    assert ExecutorEventKind.TOOL_USE not in kinds(events)
    return errors[0].payload["error"]


# ── reasoning_content carried back (DeepSeek, Kimi, Qwen) ─────────────────────

async def test_deepseek_reasoning_content_is_sent_back_on_the_tool_turn(env):
    ex, transport = executor_for("deepseek", load("deepseek_thinking_tool_call"))
    events = await run(ex, env, ["127.0.0.1 localhost"])

    tool_use = next(e for e in events if e.kind == ExecutorEventKind.TOOL_USE)
    assert tool_use.payload == {"tool": "read", "tool_use_id": "call_00_ds1", "args": {"path": "/etc/hosts"}}

    second = transport.bodies[1]["messages"]
    assistant = next(m for m in second if m["role"] == "assistant" and "tool_calls" in m)
    assert assistant["reasoning_content"] == "The user wants the hosts file. I should call read."
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"path": "/etc/hosts"}'
    assert second[-1] == {"role": "tool", "tool_call_id": "call_00_ds1", "content": "127.0.0.1 localhost"}

    # reasoning never leaks into the answer text
    texts = [e.payload.get("text") for e in events if e.kind == ExecutorEventKind.TEXT]
    assert "".join(t for t in texts if t) == "It maps localhost."


async def test_deepseek_usage_sums_rounds_and_splits_cache_hits(env):
    ex, _ = executor_for("deepseek", load("deepseek_thinking_tool_call"))
    events = await run(ex, env)
    usage = events[-1].payload["usage"]
    assert events[-1].kind == ExecutorEventKind.STOP
    # round 1: hit 1024 / miss 176; round 2: hit 1152 / miss 148
    assert usage["cache_read_input_tokens"] == 1024 + 1152
    assert usage["input_tokens"] == 176 + 148
    assert usage["cache_creation_input_tokens"] == 0
    assert usage["output_tokens"] == 40 + 12


async def test_kimi_echoes_reasoning_omits_temperature_and_sets_max_tokens(lineage, policy):
    env = _build_envelope(lineage, policy, allowed_tools=TOOLS, deterministic=True)
    ex, transport = executor_for("kimi", load("kimi_thinking_tool_call"))
    events = await run(ex, env)

    assert kinds(events)[-1] == ExecutorEventKind.STOP
    first, second = transport.bodies
    assert "temperature" not in first
    assert first["max_tokens"] == 16_000
    assistant = next(m for m in second["messages"] if m.get("tool_calls"))
    assert assistant["reasoning_content"] == "Need to list python files."
    assert assistant["tool_calls"][0]["id"] == "glob:0"


async def test_reasoning_not_echoed_when_preset_does_not_require_it(env):
    rounds = load("deepseek_thinking_tool_call")
    ex, transport = executor_for("groq", rounds)
    await run(ex, env)
    assistant = next(m for m in transport.bodies[1]["messages"] if m.get("tool_calls"))
    assert "reasoning_content" not in assistant


# ── Qwen enable_thinking / GLM thinking / MiniMax reasoning_split ─────────────

async def test_qwen_enable_thinking_param_and_reasoning_echo(env):
    ex, transport = executor_for("qwen-intl", load("qwen_thinking_tool_call"), thinking=True)
    events = await run(ex, env)

    tool_use = next(e for e in events if e.kind == ExecutorEventKind.TOOL_USE)
    assert tool_use.payload["args"] == {"pattern": "TODO"}
    assert all(body["enable_thinking"] is True for body in transport.bodies)
    assistant = next(m for m in transport.bodies[1]["messages"] if m.get("tool_calls"))
    assert assistant["reasoning_content"] == "Search for TODOs."


async def test_qwen_enable_thinking_false_is_sent(env):
    ex, transport = executor_for("qwen-cn", load("mistral_model_length"), thinking=False)
    await run(ex, env)
    assert transport.bodies[0]["enable_thinking"] is False


async def test_glm_thinking_type_param(env):
    ex, transport = executor_for("glm", load("mistral_model_length"), thinking=True)
    await run(ex, env)
    assert transport.bodies[0]["thinking"] == {"type": "enabled"}
    assert "enable_thinking" not in transport.bodies[0]


async def test_minimax_reasoning_split_and_max_completion_tokens(env):
    ex, transport = executor_for("minimax", load("mistral_model_length"), max_tokens=2048)
    await run(ex, env)
    body = transport.bodies[0]
    assert body["reasoning_split"] is True
    assert body["max_completion_tokens"] == 2048
    assert "max_tokens" not in body


def test_thinking_on_preset_without_switch_is_refused():
    with pytest.raises(ValueError, match="thinking"):
        executor_for("mistral", [], thinking=True)


# ── streamed tool-call fragments ──────────────────────────────────────────────

async def test_parallel_calls_with_interleaved_index_only_fragments(env):
    ex, transport = executor_for("openrouter", load("openai_parallel_index_only"))
    events = await run(ex, env)
    uses = [e.payload for e in events if e.kind == ExecutorEventKind.TOOL_USE]
    assert uses == [
        {"tool": "read", "tool_use_id": "call_A", "args": {"path": "a.txt"}},
        {"tool": "glob", "tool_use_id": "call_B", "args": {"pattern": "*.md"}},
    ]
    tool_msgs = [m for m in transport.bodies[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_A", "call_B"]


async def test_fragments_without_index_follow_the_latest_call(env):
    ex, _ = executor_for("custom", load("no_index_fragments") + [load("mistral_model_length")[0]])
    events = await run(ex, env)
    uses = [e.payload for e in events if e.kind == ExecutorEventKind.TOOL_USE]
    assert [(u["tool_use_id"], u["args"]) for u in uses] == [
        ("c1", {"path": "x.py"}),
        ("c2", {"path": "y.py"}),
    ]


def test_new_id_on_a_used_index_starts_a_new_call():
    acc = StreamAccumulator()
    for cid, args in (("a", '{"path":"1"}'), ("b", '{"path":"2"}')):
        acc.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": cid, "function": {"name": "read", "arguments": args}}]}}]})
    acc.feed({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
    assert [c["id"] for c in acc.validated_tool_calls()] == ["a", "b"]


def test_name_changing_mid_call_is_rejected():
    acc = StreamAccumulator()
    acc.feed({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "a", "function": {"name": "read", "arguments": ""}}]}}]})
    with pytest.raises(NormalizerError, match="name changed"):
        acc.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "bash", "arguments": "{}"}}]}}]})


def test_fragment_with_neither_index_nor_id_first_is_rejected():
    acc = StreamAccumulator()
    with pytest.raises(NormalizerError, match="without index or id"):
        acc.feed({"choices": [{"delta": {"tool_calls": [{"function": {"arguments": "{}"}}]}}]})


# ── parallel tool calls on/off ────────────────────────────────────────────────

async def test_parallel_off_is_sent_where_documented_and_enforced(env):
    ex, transport = executor_for("mistral", load("openai_parallel_index_only"), parallel_tool_calls=False)
    events = await run(ex, env)
    assert transport.bodies[0]["parallel_tool_calls"] is False
    assert "parallel_tool_calls off" in error_of(events)


async def test_parallel_off_is_enforced_even_where_param_is_undocumented(env):
    ex, transport = executor_for("groq", load("openai_parallel_index_only"), parallel_tool_calls=False)
    events = await run(ex, env)
    assert "parallel_tool_calls" not in transport.bodies[0]
    assert "parallel_tool_calls off" in error_of(events)


async def test_parallel_on_is_sent(env):
    ex, transport = executor_for("xai", load("openai_parallel_index_only"), parallel_tool_calls=True)
    events = await run(ex, env)
    assert transport.bodies[0]["parallel_tool_calls"] is True
    assert kinds(events).count(ExecutorEventKind.TOOL_USE) == 2


# ── finish_reason variants ───────────────────────────────────────────────────

async def test_finish_function_call_with_repeated_id_and_name(env):
    ex, _ = executor_for("vllm", load("function_call_finish") + [load("mistral_model_length")[0]])
    events = await run(ex, env)
    use = next(e for e in events if e.kind == ExecutorEventKind.TOOL_USE)
    assert use.payload == {"tool": "read", "tool_use_id": "fc1", "args": {"path": "z"}}


async def test_finish_stop_with_tool_calls_still_runs_the_tools(env):
    ex, transport = executor_for("ollama", load("ollama_stop_with_tool_calls"))
    events = await run(ex, env)
    use = next(e for e in events if e.kind == ExecutorEventKind.TOOL_USE)
    assert use.payload == {"tool": "bash", "tool_use_id": "call_ol1", "args": {"command": "ls"}}
    assert len(transport.bodies) == 2
    assert kinds(events)[-1] == ExecutorEventKind.STOP


async def test_model_length_on_text_is_a_stop_marked_length(env):
    ex, _ = executor_for("mistral", load("mistral_model_length"))
    events = await run(ex, env)
    assert events[-1].kind == ExecutorEventKind.STOP
    assert events[-1].payload["finish_reason"] == "length"


@pytest.mark.parametrize("finish,match", [
    ("tool_calls", "without tool calls"),
    ("content_filter", "content_filter"),
    ("insufficient_system_resource", "insufficient_system_resource"),
    ("end_of_everything", "finish_reason 'end_of_everything'"),
])
async def test_untrusted_finish_reasons_fail_closed(env, finish, match):
    rounds = [[{"choices": [{"delta": {"content": "x"}, "finish_reason": finish}]}]]
    ex, _ = executor_for("deepseek", rounds)
    assert match in error_of(await run(ex, env))


async def test_tool_call_cut_off_by_length_fails_closed(env):
    rounds = [[
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "read", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}]},
    ]]
    ex, _ = executor_for("deepseek", rounds)
    assert "finish_reason 'length'" in error_of(await run(ex, env))


async def test_stream_without_finish_reason_fails_closed(env):
    ex, _ = executor_for("deepseek", [[{"choices": [{"delta": {"content": "x"}}]}]])
    assert "without finish_reason" in error_of(await run(ex, env))


# ── usage field names ────────────────────────────────────────────────────────

async def test_openai_cached_tokens_usage(env):
    ex, _ = executor_for("openrouter", load("openai_parallel_index_only"))
    usage = (await run(ex, env))[-1].payload["usage"]
    assert usage["cache_read_input_tokens"] == 384 + 512
    assert usage["input_tokens"] == (500 - 384) + (600 - 512)


async def test_openrouter_cache_write_tokens_usage(env):
    ex, _ = executor_for("openrouter", load("openrouter_cache_usage"))
    usage = (await run(ex, env))[-1].payload["usage"]
    assert usage["cache_read_input_tokens"] == 1500
    assert usage["cache_creation_input_tokens"] == 300
    assert usage["input_tokens"] == 200


def test_usage_of_wrong_type_is_rejected():
    with pytest.raises(UnknownProviderFormatError):
        decode_usage({"prompt_tokens": "12", "completion_tokens": 1})


# ── max output tokens per preset ─────────────────────────────────────────────

def test_max_tokens_over_documented_limit_is_refused():
    with pytest.raises(ValueError, match="393216"):
        executor_for("deepseek", [], max_tokens=400_000)


async def test_max_tokens_is_sent_under_the_preset_param(env):
    ex, transport = executor_for("deepseek", load("mistral_model_length"), max_tokens=64_000)
    await run(ex, env)
    assert transport.bodies[0]["max_tokens"] == 64_000


async def test_no_max_tokens_sent_when_neither_caller_nor_preset_sets_one(env):
    ex, transport = executor_for("together", load("mistral_model_length"))
    await run(ex, env)
    assert "max_tokens" not in transport.bodies[0]


# ── fail-closed shapes ───────────────────────────────────────────────────────

@pytest.mark.parametrize("chunk,match", [
    ({"choices": [{"delta": {"function_call": {"name": "read", "arguments": "{}"}}}]}, "function_call"),
    ({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "type": "code_interpreter"}]}}]}, "code_interpreter"),
    ({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "read", "arguments": {"path": "x"}}}]}}]}, "arguments of type dict"),
    ({"choices": [{"delta": {"content": [{"type": "text", "text": "x"}]}}]}, "delta.content"),
    ({"error": {"message": "upstream overloaded", "code": 502}}, "upstream overloaded"),
    ({"choices": "nope"}, "one-element list"),
])
async def test_unknown_or_bad_chunks_fail_closed(env, chunk, match):
    ex, _ = executor_for("openrouter", [[chunk]])
    assert match in error_of(await run(ex, env))


@pytest.mark.parametrize("call,match", [
    ({"index": 0, "id": "c", "function": {"name": "read", "arguments": "{not json"}}, "invalid JSON"),
    ({"index": 0, "id": "c", "function": {"name": "read", "arguments": "[1]"}}, "JSON object"),
    ({"index": 0, "id": "c", "function": {"arguments": "{}"}}, "missing function.name"),
    ({"index": 0, "function": {"name": "read", "arguments": "{}"}}, "missing id"),
])
async def test_malformed_tool_calls_never_reach_the_kernel(env, call, match):
    rounds = [[
        {"choices": [{"delta": {"tool_calls": [call]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]]
    ex, _ = executor_for("deepseek", rounds)
    assert match in error_of(await run(ex, env))


# ── ProviderNormalizer contract ───────────────────────────────────────────────

def test_normalizer_satisfies_the_core_protocol():
    norm = OpenAICompatNormalizer()
    assert isinstance(norm, ProviderNormalizer)
    intent = norm.normalize({"id": "c", "type": "function",
                             "function": {"name": "read", "arguments": '{"path": "a.txt"}'}})
    assert intent.tool == "read"


@pytest.mark.parametrize("raw,exc", [
    ("read a.txt", UnknownProviderFormatError),
    ({"id": "c", "type": "web_search", "function": {}}, UnknownProviderFormatError),
    ({"id": "c", "type": "function"}, UnknownProviderFormatError),
    ({"id": "c", "type": "function", "function": {"name": "read", "arguments": {"path": "a"}}}, UnknownProviderFormatError),
    ({"id": "c", "type": "function", "function": {"arguments": "{}"}}, NormalizerError),
    ({"id": "c", "type": "function", "function": {"name": "read", "arguments": "{oops"}}, NormalizerError),
])
def test_normalizer_fails_closed(raw, exc):
    with pytest.raises(exc):
        OpenAICompatNormalizer().normalize(raw)


# ── transport: base URL, auth header, extra headers ──────────────────────────

_SSE = (
    'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
    ": keep-alive\n\n"
    'data:{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)


@respx.mock
async def test_transport_uses_preset_url_auth_and_headers():
    route = respx.post("https://api.deepseek.com/chat/completions").mock(
        return_value=httpx.Response(200, text=_SSE)
    )
    t = OpenAICompatTransport.from_preset(PRESETS["deepseek"], extra_headers={"X-Team": "core"})
    chunks = [c async for c in t.stream("sk-secret", {"model": "m", "messages": []})]
    await t.aclose()

    assert [c["choices"][0]["finish_reason"] for c in chunks] == [None, "stop"]
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Bearer sk-secret"
    assert req.headers["X-Team"] == "core"
    sent = json.loads(req.content)
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}


@respx.mock
async def test_transport_custom_auth_header_and_keyless_local():
    azure = respx.post("https://gw.example/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=_SSE)
    )
    t = OpenAICompatTransport("https://gw.example/v1/", auth_header="api-key", auth_scheme="")
    [c async for c in t.stream("k1", {})]
    assert azure.calls.last.request.headers["api-key"] == "k1"
    assert "Authorization" not in azure.calls.last.request.headers

    local = respx.post("http://localhost:11434/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=_SSE)
    )
    t2 = OpenAICompatTransport.from_preset(PRESETS["ollama"])
    [c async for c in t2.stream(None, {})]
    assert "Authorization" not in local.calls.last.request.headers
    await t.aclose()
    await t2.aclose()


@respx.mock
async def test_transport_openrouter_preset_headers_and_base_url_override():
    route = respx.post("https://proxy.example/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, text=_SSE)
    )
    ex = make_executor("openrouter", api_key="sk-or", model="m", base_url="https://proxy.example/api/v1")
    assert isinstance(ex, OpenRouterExecutor)
    [c async for c in ex._transport.stream("sk-or", {})]
    headers = route.calls.last.request.headers
    assert headers["HTTP-Referer"] and headers["X-Title"] == "axor-openrouter"
    await ex._transport.aclose()


@respx.mock
async def test_transport_non_json_data_line_fails_closed():
    respx.post("https://api.x.ai/v1/chat/completions").mock(
        return_value=httpx.Response(200, text="data: <html>busy</html>\n\n")
    )
    t = OpenAICompatTransport.from_preset(PRESETS["xai"])
    with pytest.raises(UnknownProviderFormatError):
        [c async for c in t.stream("k", {})]
    await t.aclose()


# ── presets ──────────────────────────────────────────────────────────────────

def test_every_preset_is_well_formed():
    expected = {"openrouter", "deepseek", "kimi", "kimi-cn", "qwen-intl", "qwen-cn", "glm",
                "minimax", "mistral", "xai", "groq", "together", "fireworks", "ollama",
                "vllm", "lmstudio", "custom"}
    assert set(PRESETS) == expected
    for p in PRESETS.values():
        if p.id == "custom":
            continue
        local = p.base_url.startswith("http://localhost")
        assert local or p.base_url.startswith("https://"), p.id
        assert local == (not p.requires_api_key), p.id
        assert p.source.startswith("https://"), p.id
        assert not p.base_url.endswith("/chat/completions"), p.id


def test_make_executor_validation():
    with pytest.raises(ValueError, match="unknown provider"):
        make_executor("nope", model="m")
    with pytest.raises(ValueError, match="base_url"):
        make_executor("custom", model="m")
    with pytest.raises(ValueError, match="requires an api_key"):
        make_executor("deepseek", model="m")
    ex = make_executor("custom", model="m", base_url="https://llm.internal/v1")
    assert ex._transport.url == "https://llm.internal/v1/chat/completions"
    assert make_executor("vllm", model="m").preset.id == "vllm"
