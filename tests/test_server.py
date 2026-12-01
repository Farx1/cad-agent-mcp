"""End-to-end through the MCP protocol, with an in-memory client."""
import json

import anyio
from mcp.client.client import Client

from cadmcp import server
from cadmcp.state import Session


def test_mcp_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OUT_DIR", tmp_path)
    monkeypatch.setattr(server, "DB_PATH", tmp_path / "parts.db")
    monkeypatch.setattr(server, "SESSION", Session())  # restored after the test

    calls = [
        ("new_part", {"name": "bracket"}),
        ("box", {"length": 60, "width": 40, "height": 5}),
        ("box", {"length": 5, "width": 40, "height": 40, "body": "wall"}),
        ("boolean", {"op": "union", "tool": "wall"}),
        ("hole", {"x": 35, "y": 20, "thread": "M6"}),
        ("hole", {"x": 35, "y": 20, "thread": "M99"}),
        ("export", {"fmt": "step"}),
        ("new_part", {"name": "bracket"}),  # would overwrite the saved part
        ("new_part", {"name": "flange"}),
        ("cylinder", {"diameter": 100, "height": 10}),
        ("hole_circle", {"count": 6, "radius": 35, "thread": "M8"}),
        ("new_part", {"name": "bracket", "resume": True}),
    ]

    async def scenario():
        async with Client(server.mcp) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"new_part", "box", "cylinder", "hole", "hole_grid", "hole_circle", "fillet",
                             "chamfer", "boolean", "measure", "undo", "export"}
            # A plain `dict` return type is sent as JSON text, which is what the LLM reads.
            return [json.loads((await c.call_tool(name, args)).content[0].text) for name, args in calls]

    results = anyio.run(scenario)
    assert [r["ok"] for r in results] == [True] * 5 + [False, True, False, True, True, True, True]
    assert "M99" in results[5]["error"]
    assert "already exists" in results[7]["error"]
    assert results[10]["state"]["bodies"]["main"]["cylindrical_faces"] == 7
    assert results[11]["state"]["features"] == 4  # resumed bracket: 2 boxes, union, hole
    assert (tmp_path / "bracket.step").exists()
