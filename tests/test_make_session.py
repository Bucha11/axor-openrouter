"""make_session builds a GovernedSession that runs a tool round-trip end to end."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from axor_core.capability.executor import ToolHandler
from axor_core.worker.session import GovernedSession

from axor_openrouter import make_session


class _ReadHandler(ToolHandler):
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "read"

    async def execute(self, args: dict[str, Any]) -> Any:
        self.calls.append(args)
        return "def foo(): return 42"


def _tool_call_chunks() -> list[dict]:
    return [
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "read", "arguments": '{"path": "foo.py"}'},
        }]}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 3}},
    ]


def _answer_chunks() -> list[dict]:
    return [
        {"choices": [{"delta": {"content": "foo returns 42"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
    ]


async def test_make_session_runs_a_tool_round_trip():
    handler = _ReadHandler()
    session = make_session(api_key="sk-test", model="some/model", handlers=[handler])
    assert isinstance(session, GovernedSession)

    bodies: list[dict] = []
    replies = [_tool_call_chunks(), _answer_chunks()]

    async def fake_stream(api_key, body):
        bodies.append(body)
        for chunk in replies[len(bodies) - 1]:
            yield chunk

    transport = session._executor._transport
    with patch.object(transport, "stream", side_effect=fake_stream):
        result = await session.run("read foo.py and tell me what foo returns")

    assert handler.calls == [{"path": "foo.py"}]
    assert "foo returns 42" in result.output
    assert [b["model"] for b in bodies] == ["some/model", "some/model"]
    assert any(t["function"]["name"] == "read" for t in bodies[0]["tools"])
    tool_msgs = [m for m in bodies[1]["messages"] if m.get("role") == "tool"]
    assert tool_msgs and "42" in tool_msgs[0]["content"]


def test_make_session_without_model_uses_the_cascade():
    session = make_session(api_key="sk-test")
    assert session._executor._tier_mapper is not None


def test_make_session_forwards_session_kwargs():
    session = make_session(api_key="sk-test", model="m", soft_token_limit=1234)
    assert isinstance(session, GovernedSession)
