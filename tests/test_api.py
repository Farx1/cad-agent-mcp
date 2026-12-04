import importlib
import logging
import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient
from ollama import ResponseError

from agent.runner import RunResult
from agent.runner import run_task as real_run_task
from api import app as api
from cadmcp import render
from cadmcp.state import Session


@pytest.fixture(autouse=True)
def isolated_out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "OUT_DIR", tmp_path)


@pytest.fixture(autouse=True)
def isolated_trace_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "TRACE_DIR", tmp_path / "traces")


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    pytest.importorskip("geomcheck")
    s = Session()
    assert s.apply("box", {"length": 20, "width": 20, "height": 20})["ok"]
    stl = render.export(s.bodies, "stl", tmp_path / "part.stl")
    volume = render._compound(s.bodies).Volume()
    result = RunResult(run_id="r1", stop_reason="done", state={"bodies": {"main": {"volume": volume}}},
                       files={"stl": str(stl)})

    async def run_task(prompts, config):
        return result

    monkeypatch.setattr(api, "run_task", run_task)
    return result


async def _sleeps_forever(prompts, cfg):
    await anyio.sleep(1)


async def _instant(prompts, cfg):
    return SimpleNamespace(run_id="r1", stop_reason="done", state=None, calls=[], files={}, spans=[])


def test_design_timeout_returns_504(monkeypatch):
    monkeypatch.setattr(api, "DESIGN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(api, "run_task", _sleeps_forever)
    r = TestClient(api.app).post("/design", json={"prompts": ["x"]})
    assert r.status_code == 504
    assert "exceeded" in r.json()["detail"]


def test_design_unknown_model_returns_502(monkeypatch):
    def chat_404(**_):
        raise ResponseError('model "nope" not found, try pulling it first', 404)

    async def wrapper(prompts, cfg):
        return await real_run_task(prompts, cfg, trace_dir=None, chat=chat_404)

    monkeypatch.setattr(api, "run_task", wrapper)
    r = TestClient(api.app).post("/design", json={"prompts": ["x"]})
    assert r.status_code == 502


def test_design_502_names_innermost_exception_and_logs(monkeypatch, caplog):
    def chat_404(**_):
        raise ResponseError('model "nope" not found, try pulling it first', 404)

    async def wrapper(prompts, cfg):
        return await real_run_task(prompts, cfg, trace_dir=None, chat=chat_404)

    monkeypatch.setattr(api, "run_task", wrapper)
    with caplog.at_level(logging.ERROR):
        r = TestClient(api.app).post("/design", json={"prompts": ["x"]})
    assert r.status_code == 502
    assert r.json()["detail"] == "agent run failed: ResponseError"
    assert "nope" not in r.text
    assert any(rec.levelno == logging.ERROR and rec.exc_info for rec in caplog.records)


def test_design_after_timeout_acquires_lock(monkeypatch):
    monkeypatch.setattr(api, "DESIGN_TIMEOUT_SECONDS", 0.05)
    c = TestClient(api.app)
    monkeypatch.setattr(api, "run_task", _sleeps_forever)
    assert c.post("/design", json={"prompts": ["x"]}).status_code == 504
    monkeypatch.setattr(api, "run_task", _instant)
    r = c.post("/design", json={"prompts": ["x"]})
    assert r.status_code == 200
    assert r.json()["run_id"] == "r1"


def test_health_and_input_validation():
    c = TestClient(api.app)
    assert c.get("/health").json()["ok"]
    assert c.post("/design", json={"prompts": []}).status_code == 422
    assert c.post("/design", json={"prompts": ["x"], "model": "bad model; rm -rf"}).status_code == 422


def test_files_endpoint_refuses_path_traversal():
    c = TestClient(api.app)
    for name in ["..%2F..%2Fsecrets.txt", "parts.db", "a.exe"]:
        assert c.get(f"/files/{name}").status_code == 404


def test_design_nominal_returns_verification(fake_run):
    body = TestClient(api.app).post("/design", json={"prompts": ["a cube"]}).json()
    assert {"run_id", "state", "files", "verification"} <= body.keys()
    assert body["run_id"] == "r1"
    assert body["files"] == {"stl": "/files/part.stl"}
    assert body["verification"]["watertight"] is True
    assert body["verification"]["relative_volume_error"] < 1e-3


def test_design_unreadable_stl_gives_null_verification(fake_run, monkeypatch):
    def broken(path):
        raise RuntimeError("bad stl")

    monkeypatch.setattr(api.geomcheck, "load_stl", broken)
    r = TestClient(api.app).post("/design", json={"prompts": ["a cube"]})
    assert r.status_code == 200
    assert r.json()["verification"] is None


def test_design_unreadable_stl_logs_warning_with_exc_info(fake_run, monkeypatch, caplog):
    def broken(path):
        raise RuntimeError("bad stl")

    monkeypatch.setattr(api.geomcheck, "load_stl", broken)
    with caplog.at_level(logging.WARNING):
        r = TestClient(api.app).post("/design", json={"prompts": ["a cube"]})
    assert r.status_code == 200
    assert r.json()["verification"] is None
    assert any(rec.levelno >= logging.WARNING and rec.exc_info for rec in caplog.records)


def test_prompt_length_limit_is_a_model_constraint(fake_run):
    c = TestClient(api.app)
    assert c.post("/design", json={"prompts": ["x" * 2000]}).status_code == 200
    r = c.post("/design", json={"prompts": ["x" * 2001]})
    assert r.status_code == 422
    assert "prompts" in r.json()["detail"][0]["loc"]


def test_blank_prompt_is_rejected_before_run_task(fake_run, monkeypatch):
    calls = []

    async def run_task(prompts, config):
        calls.append(prompts)
        return fake_run

    monkeypatch.setattr(api, "run_task", run_task)
    c = TestClient(api.app)
    for blank in ("", "   "):
        r = c.post("/design", json={"prompts": [blank]})
        assert r.status_code == 422
        assert "prompts" in r.json()["detail"][0]["loc"]
    assert calls == []
    assert c.post("/design", json={"prompts": ["a cube"]}).status_code == 200
    assert calls == [["a cube"]]


def test_design_prunes_oldest_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_RUNS", 2)
    with closing(sqlite3.connect(tmp_path / "parts.db")) as db, db:
        db.execute("CREATE TABLE parts (name TEXT PRIMARY KEY, features TEXT NOT NULL)")
    ids = iter(["r1", "r2", "r3"])

    async def run_task(prompts, cfg):
        run_id = next(ids)
        (tmp_path / f"{run_id}.stl").write_text("x")
        with closing(sqlite3.connect(tmp_path / "parts.db")) as db, db:
            db.execute("INSERT INTO parts VALUES (?, '[]')", (run_id,))
        stamp = 1000 + int(run_id[1:])
        os.utime(tmp_path / f"{run_id}.stl", (stamp, stamp))
        return SimpleNamespace(run_id=run_id, stop_reason="done", state=None, calls=[], files={}, spans=[])

    monkeypatch.setattr(api, "run_task", run_task)
    c = TestClient(api.app)
    for _ in range(3):
        assert c.post("/design", json={"prompts": ["x"]}).status_code == 200
    assert c.get("/files/r1.stl").status_code == 404
    assert c.get("/files/r2.stl").status_code == 200
    assert c.get("/files/r3.stl").status_code == 200
    with closing(sqlite3.connect(tmp_path / "parts.db")) as db:
        assert [r[0] for r in db.execute("SELECT name FROM parts ORDER BY name")] == ["r2", "r3"]


def test_design_prunes_rows_without_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_RUNS", 2)
    with closing(sqlite3.connect(tmp_path / "parts.db")) as db, db:
        db.execute("CREATE TABLE parts (name TEXT PRIMARY KEY, features TEXT NOT NULL)")
    ids = iter(["r1", "r2", "r3"])

    async def run_task(prompts, cfg):
        run_id = next(ids)
        with closing(sqlite3.connect(tmp_path / "parts.db")) as db, db:
            db.execute("INSERT INTO parts VALUES (?, '[]')", (run_id,))
        return SimpleNamespace(run_id=run_id, stop_reason="done", state=None, calls=[], files={}, spans=[])

    monkeypatch.setattr(api, "run_task", run_task)
    c = TestClient(api.app)
    for _ in range(3):
        assert c.post("/design", json={"prompts": ["x"]}).status_code == 200
    with closing(sqlite3.connect(tmp_path / "parts.db")) as db:
        assert [r[0] for r in db.execute("SELECT name FROM parts ORDER BY name")] == ["r2", "r3"]


def _write_trace(trace_dir, name, stamp):
    trace_dir.mkdir(exist_ok=True)
    (trace_dir / name).write_text("{}")
    os.utime(trace_dir / name, (stamp, stamp))


def test_design_prunes_oldest_traces(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_RUNS", 2)
    ids = iter(["r1", "r2", "r3"])

    async def run_task(prompts, cfg):
        run_id = next(ids)
        _write_trace(tmp_path / "traces", f"{run_id}.jsonl", 1000 + int(run_id[1:]))
        return SimpleNamespace(run_id=run_id, stop_reason="done", state=None, calls=[], files={}, spans=[])

    monkeypatch.setattr(api, "run_task", run_task)
    c = TestClient(api.app)
    for _ in range(3):
        assert c.post("/design", json={"prompts": ["x"]}).status_code == 200
    assert sorted(p.name for p in (tmp_path / "traces").glob("*.jsonl")) == ["r2.jsonl", "r3.jsonl"]


def test_design_prunes_failed_run_traces_and_spares_other_files(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "MAX_RUNS", 2)
    _write_trace(tmp_path / "traces", "notes.txt", 1)
    ids = iter(["f1", "r2", "r3"])

    async def run_task(prompts, cfg):
        run_id = next(ids)
        _write_trace(tmp_path / "traces", f"{run_id}.jsonl", 1000 + int(run_id[1:]))
        if run_id == "f1":
            raise RuntimeError("boom")
        return SimpleNamespace(run_id=run_id, stop_reason="done", state=None, calls=[], files={}, spans=[])

    monkeypatch.setattr(api, "run_task", run_task)
    c = TestClient(api.app)
    assert c.post("/design", json={"prompts": ["x"]}).status_code == 502
    assert c.post("/design", json={"prompts": ["x"]}).status_code == 200
    assert c.post("/design", json={"prompts": ["x"]}).status_code == 200
    assert sorted(p.name for p in (tmp_path / "traces").iterdir()) == ["notes.txt", "r2.jsonl", "r3.jsonl"]


def test_design_without_trace_dir_still_succeeds(monkeypatch):
    monkeypatch.setattr(api, "run_task", _instant)
    assert not api.TRACE_DIR.exists()
    assert TestClient(api.app).post("/design", json={"prompts": ["x"]}).status_code == 200


def test_max_runs_read_from_environment(monkeypatch):
    try:
        monkeypatch.setenv("CAD_MAX_RUNS", "5")
        importlib.reload(api)
        assert api.MAX_RUNS == 5
        monkeypatch.delenv("CAD_MAX_RUNS")
        importlib.reload(api)
        assert api.MAX_RUNS == 100
        monkeypatch.setenv("CAD_MAX_RUNS", "0")
        importlib.reload(api)
        assert api.MAX_RUNS == 1
        monkeypatch.setenv("CAD_MAX_RUNS", "abc")
        with pytest.raises(ValueError, match="CAD_MAX_RUNS"):
            importlib.reload(api)
    finally:
        monkeypatch.undo()
        importlib.reload(api)
