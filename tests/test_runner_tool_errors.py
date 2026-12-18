import json
from types import SimpleNamespace

import anyio
import pytest
from ollama import ChatResponse, Message

from agent import runner
from agent.runner import RunConfig, run_task


def reply(*calls):
    tool_calls = [Message.ToolCall(function=Message.ToolCall.Function(name=n, arguments=a)) for n, a in calls]
    return ChatResponse(message=Message(role="assistant", content="" if calls else "Done.", tool_calls=tool_calls or None),
                        prompt_eval_count=100, eval_count=10)


class FakeResult:
    def __init__(self, text, is_error=False):
        self.content = [SimpleNamespace(text=text)] if text is not None else []
        self.is_error = is_error


class FakeClient:
    def __init__(self, responses):
        self.responses = responses

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def list_tools(self):
        names = sorted(runner.LLM_TOOLS)
        return SimpleNamespace(tools=[SimpleNamespace(name=n, description="", input_schema={}) for n in names])

    async def call_tool(self, name, args):
        return self.responses[name]


def scripted(*turns):
    it = iter(turns)
    return lambda **_: next(it, reply())


@pytest.mark.parametrize("bad", [
    FakeResult(""),
    FakeResult(None),
    FakeResult("not json"),
    FakeResult("[1, 2]"),
])
def test_tool_returns_empty_or_non_json_is_fed_back_as_error(monkeypatch, bad):
    responses = {
        "new_part": FakeResult(json.dumps({"ok": True})),
        "box": bad,
        "measure": FakeResult(json.dumps({"ok": True, "state": {"bodies": {}}})),
    }
    monkeypatch.setattr(runner, "Client", lambda server: FakeClient(responses))
    chat = scripted(reply(("box", {"length": 10, "width": 10, "height": 5})), reply())
    res = anyio.run(lambda: run_task(["plate"], RunConfig(), trace_dir=None, server=object(), chat=chat))
    assert res.stop_reason == "done"
    tool = [s for s in res.spans if s["type"] == "tool"][0]
    assert not tool["ok"] and "box returned" in tool["error"]


def test_malformed_export_reply_is_a_finalization_failure(monkeypatch):
    responses = {
        "new_part": FakeResult(json.dumps({"ok": True})),
        "measure": FakeResult(json.dumps({"ok": True, "state": {"bodies": {"b1": {}}}})),
        "export": FakeResult("not json"),
    }
    monkeypatch.setattr(runner, "Client", lambda server: FakeClient(responses))
    res = anyio.run(lambda: run_task(["plate"], RunConfig(), trace_dir=None, server=object(), chat=scripted(reply())))
    assert res.stop_reason == "finalize_error: ValueError"
    assert res.files == {}
