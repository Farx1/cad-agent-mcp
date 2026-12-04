import sys
from types import SimpleNamespace

import anyio
import pytest
from ollama import ChatResponse, Message, ResponseError

from agent import runner
from agent.runner import RunConfig, run_task
from cadmcp import server
from cadmcp.state import Session


def reply(*calls):
    tool_calls = [Message.ToolCall(function=Message.ToolCall.Function(name=n, arguments=a)) for n, a in calls]
    return ChatResponse(message=Message(role="assistant", content="" if calls else "Done.", tool_calls=tool_calls or None),
                        prompt_eval_count=100, eval_count=10)


def scripted(*turns):
    it = iter(turns)
    return lambda **_: next(it, reply())


@pytest.fixture(autouse=True)
def isolated_server(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OUT_DIR", tmp_path)
    monkeypatch.setattr(server, "DB_PATH", tmp_path / "parts.db")
    monkeypatch.setattr(server, "SESSION", Session())


def run(chat, **cfg):
    return anyio.run(lambda: run_task(["plate"], RunConfig(**cfg), trace_dir=None, server=server.mcp, chat=chat))


BOX = ("box", {"length": 100, "width": 60, "height": 5})
BAD = ("hole", {"x": 500, "y": 30, "diameter": 6})


def test_success_path_records_calls_spans_and_files():
    res = run(scripted(reply(BOX), reply(("hole_grid", {"x": 10, "y": 10, "nx": 2, "ny": 2, "pitch_x": 80,
                                                        "pitch_y": 40, "thread": "M6"})), reply()))
    assert res.stop_reason == "done"
    assert [c["name"] for c in res.calls] == ["box", "hole_grid"]
    assert res.state["bodies"]["main"]["cylindrical_faces"] == 4
    assert {"step", "stl", "png"} <= set(res.files)
    assert [s["type"] for s in res.spans].count("llm") == 3


def test_error_is_fed_back_and_retried():
    res = run(scripted(reply(BOX), reply(BAD), reply(("hole", {"x": 50, "y": 30, "diameter": 6})), reply()))
    assert res.stop_reason == "done"
    assert [s["ok"] for s in res.spans if s["type"] == "tool"] == [True, False, True]


def test_no_retry_ablation_stops_at_first_error():
    res = run(scripted(reply(BOX), reply(BAD)), retries=0)
    assert res.stop_reason == "error_no_retry"


def test_repeated_failing_call_is_a_loop():
    res = run(scripted(reply(BOX), reply(BAD), reply(BAD), reply(BAD), reply(BAD)), retries=5)
    assert res.stop_reason == "loop"


def test_max_steps():
    res = run(lambda **_: reply(("measure", {})), max_steps=4)
    assert res.stop_reason == "max_steps"
    assert [s["type"] for s in res.spans].count("llm") == 4


def test_unknown_tool_is_rejected_not_executed():
    res = run(scripted(reply(("new_part", {"name": "evil"})), reply()))
    tool = [s for s in res.spans if s["type"] == "tool"][0]
    assert not tool["ok"] and "unknown tool" in tool["error"]


def test_prose_answer_without_tool_call_gets_one_reminder():
    res = run(scripted(reply(), reply(BOX), reply()))
    assert res.stop_reason == "done" and [c["name"] for c in res.calls] == ["box"]
    res = run(scripted(reply(), reply()))
    assert res.stop_reason == "done" and res.calls == []


def test_unparsable_tool_call_is_fed_back_not_a_crash():
    turns = iter([None, reply(BOX), reply()])

    def chat(**_):
        t = next(turns)
        if t is None:
            raise ResponseError("tool 'hole(diameter=10, x=20)' not found", 500)
        return t

    res = run(chat)
    assert res.stop_reason == "done" and [c["name"] for c in res.calls] == ["box"]
    assert not [s for s in res.spans if s["type"] == "llm"][0]["ok"]
    assert run(lambda **_: (_ for _ in ()).throw(ResponseError("bad", 500)), retries=0).stop_reason == "error_no_retry"


def test_model_not_found_is_raised_not_retried():
    calls = []

    def chat(**_):
        calls.append(1)
        raise ResponseError('model "nope" not found, try pulling it first', 404)

    with pytest.raises(ExceptionGroup) as exc:
        run(chat)
    assert exc.group_contains(ResponseError)
    assert len(calls) == 1


def test_undo_removes_last_recorded_call():
    res = run(scripted(reply(BOX), reply(("hole", {"x": 50, "y": 30, "diameter": 6})), reply(("undo", {})), reply()))
    assert [c["name"] for c in res.calls] == ["box"]


def test_undo_right_after_failed_call_is_refused():
    res = run(scripted(reply(BOX), reply(BAD), reply(("undo", {})), reply()))
    tool = [s for s in res.spans if s["type"] == "tool"][-1]
    assert tool["name"] == "undo" and not tool["ok"] and "undo" in tool["error"]
    assert "main" in res.state["bodies"]
    assert res.calls == [{"name": "box", "args": BOX[1]}]
    assert res.stop_reason == "done"


def test_refused_undo_counts_as_an_error():
    res = run(scripted(reply(BOX), reply(BAD), reply(("undo", {})), reply()), retries=1)
    assert res.stop_reason == "too_many_errors"


def test_repeated_refused_undo_is_a_loop():
    res = run(scripted(reply(BOX), reply(BAD), reply(("undo", {})), reply(("undo", {})), reply(("undo", {})), reply()),
              retries=5)
    assert res.stop_reason == "loop"


def stub_main(monkeypatch, stop_reason):
    async def fake_run_task(*_, **__):
        return SimpleNamespace(run_id="r1", stop_reason=stop_reason, state=None, files={}, spans=[])

    monkeypatch.setattr(sys, "argv", ["runner", "plate"])
    monkeypatch.setattr(runner, "run_task", fake_run_task)


@pytest.mark.parametrize("stop_reason", ["loop", "too_many_errors", "max_steps", "finalize_error: TimeoutError"])
def test_main_exits_1_when_run_is_blocked(monkeypatch, stop_reason):
    stub_main(monkeypatch, stop_reason)
    with pytest.raises(SystemExit) as e:
        runner.main()
    assert e.value.code == 1


def test_main_returns_normally_when_done(monkeypatch):
    stub_main(monkeypatch, "done")
    runner.main()
