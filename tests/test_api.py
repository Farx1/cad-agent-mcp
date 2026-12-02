from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient

from agent.runner import RunResult
from api import app as api
from cadmcp import render
from cadmcp.state import Session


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


def test_prompt_length_limit_is_a_model_constraint(fake_run):
    c = TestClient(api.app)
    assert c.post("/design", json={"prompts": ["x" * 2000]}).status_code == 200
    r = c.post("/design", json={"prompts": ["x" * 2001]})
    assert r.status_code == 422
    assert "prompts" in r.json()["detail"][0]["loc"]
