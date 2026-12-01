from fastapi.testclient import TestClient

from api import app as api


def test_health_and_input_validation():
    c = TestClient(api.app)
    assert c.get("/health").json()["ok"]
    assert c.post("/design", json={"prompts": []}).status_code == 422
    assert c.post("/design", json={"prompts": ["x"], "model": "bad model; rm -rf"}).status_code == 422


def test_files_endpoint_refuses_path_traversal():
    c = TestClient(api.app)
    for name in ["..%2F..%2Fsecrets.txt", "parts.db", "a.exe"]:
        assert c.get(f"/files/{name}").status_code == 404
