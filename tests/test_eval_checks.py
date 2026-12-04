from pathlib import Path

import cadquery as cq
import pytest
import yaml

from cadmcp import render
from cadmcp.state import Session
from eval.checks import build_reference, check

TASKS = yaml.safe_load((Path(__file__).parent.parent / "eval" / "tasks.yaml").read_text(encoding="utf-8"))


def test_task_file_is_well_formed():
    ids = [t["id"] for t in TASKS]
    assert len(ids) == len(set(ids)) == 30
    assert {t["level"] for t in TASKS} == {"easy", "medium", "hard"}


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["id"])
def test_reference_builds_and_passes_its_own_check(task, tmp_path):
    s = Session()
    for op, params in task["reference"]:
        assert s.apply(op, params)["ok"]
    files = {fmt: str(render.export(s.bodies, fmt, tmp_path / f"p.{fmt}")) for fmt in ("step", "stl")}
    c = check(s.measure(), files, build_reference(task["reference"]))
    assert c["success"], c


def _agent_part(ops, tmp_path):
    s = Session()
    for op, params in ops:
        assert s.apply(op, params)["ok"]
    files = {fmt: str(render.export(s.bodies, fmt, tmp_path / f"a.{fmt}")) for fmt in ("step", "stl")}
    return s.measure(), files


PLATE = ["box", {"length": 100, "width": 60, "height": 5}]
REF = [PLATE, ["hole_grid", {"x": 10, "y": 10, "nx": 2, "ny": 2, "pitch_x": 80, "pitch_y": 40, "thread": "M6"}]]


@pytest.mark.parametrize("ops, failure", [
    ([PLATE, ["hole_circle", {"count": 4, "radius": 5, "cx": 25, "cy": 30, "diameter": 6}]], "holes"),
    ([PLATE, ["hole_grid", {"x": 10, "y": 10, "nx": 2, "ny": 2, "pitch_x": 80, "pitch_y": 40, "diameter": 6}]],
     "holes"),
    ([PLATE, ["hole_grid", {"x": 15, "y": 10, "nx": 2, "ny": 2, "pitch_x": 70, "pitch_y": 40, "thread": "M6"}]],
     "holes"),
    ([PLATE, ["hole_grid", {"x": 10, "y": 10, "nx": 2, "ny": 1, "pitch_x": 80, "thread": "M6"}],
      ["hole", {"x": 10, "y": 50, "thread": "M6"}], ["hole", {"x": 93, "y": 50, "thread": "M6"}]], "holes"),
    ([PLATE], "volume"),
    ([["box", {"length": 100, "width": 60, "height": 6}]], "bbox"),
    ([PLATE, ["box", {"length": 5, "width": 5, "height": 5, "x": 200, "body": "b2"}]], "single_body"),
])
def test_near_misses_fail_with_the_right_category(ops, failure, tmp_path):
    state, files = _agent_part(ops, tmp_path)
    c = check(state, files, build_reference(REF))
    assert not c["success"] and c["failure"] == failure, c


def test_zero_volume_step_skips_cross_check(tmp_path, monkeypatch):
    state, files = _agent_part(REF, tmp_path)
    reference = build_reference(REF)
    monkeypatch.setattr(cq.Shape, "Volume", lambda self: 0.0)
    c = check(state, files, reference)
    assert c["cross_check"] is None
    assert c["cross_check_error"] is None


def test_translated_part_still_passes(tmp_path):
    moved = [["box", {"length": 100, "width": 60, "height": 5, "x": -50, "y": -30}],
             ["hole_grid", {"x": -40, "y": -20, "nx": 2, "ny": 2, "pitch_x": 80, "pitch_y": 40, "thread": "M6"}]]
    state, files = _agent_part(moved, tmp_path)
    assert check(state, files, build_reference(REF))["success"]


def test_unreadable_stl_counts_as_watertight_failure(tmp_path):
    state, files = _agent_part(REF, tmp_path)
    bad = tmp_path / "bad.stl"
    bad.write_bytes(b"")
    c = check(state, {**files, "stl": str(bad)}, build_reference(REF))
    assert c["watertight"] is False
    assert c["cross_check"] is None
    assert c["failure"] == "watertight"
    assert not c["success"]
