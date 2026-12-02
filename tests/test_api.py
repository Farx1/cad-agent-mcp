from types import SimpleNamespace

import anyio
from fastapi.testclient import TestClient

from api import app as api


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
