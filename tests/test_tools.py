import math

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from cadmcp import render
from cadmcp.standards import clearance_diameter
from cadmcp.state import Session


def ok(res):
    assert res["ok"], res
    return res["state"]["bodies"]


def plate(s=None):
    s = s or Session()
    ok(s.apply("box", {"length": 100, "width": 60, "height": 5}))
    return s


def test_box_volume_and_bbox():
    m = ok(Session().apply("box", {"length": 100, "width": 60, "height": 5, "x": 10}))["main"]
    assert m["volume"] == pytest.approx(30000)
    assert m["bbox_min"] == [10, 0, 0] and m["bbox_size"] == [100, 60, 5]
    assert m["valid"]


def test_cylinder_volume():
    m = ok(Session().apply("cylinder", {"diameter": 20, "height": 10}))["main"]
    assert m["volume"] == pytest.approx(math.pi * 10**2 * 10, rel=1e-6)
    assert m["cylindrical_faces"] == 1


def test_plate_with_four_m6_through_holes():
    s = plate()
    m = ok(s.apply("hole_grid", {"thread": "M6", "x": 10, "y": 10,
                                 "nx": 2, "ny": 2, "pitch_x": 80, "pitch_y": 40}))["main"]
    r = clearance_diameter("M6") / 2
    assert m["volume"] == pytest.approx(30000 - 4 * math.pi * r**2 * 5, rel=1e-6)
    assert m["cylindrical_faces"] == 4


def test_blind_hole_depth():
    s = Session()
    ok(s.apply("box", {"length": 40, "width": 40, "height": 20}))
    m = ok(s.apply("hole", {"x": 20, "y": 20, "diameter": 10, "depth": 8}))["main"]
    assert m["volume"] == pytest.approx(40 * 40 * 20 - math.pi * 25 * 8, rel=1e-6)


@pytest.mark.parametrize("op, params", [
    ("hole", {"x": 50, "y": 30, "diameter": 10, "depth": 50}),
    ("hole_grid", {"diameter": 6, "x": 10, "y": 10, "nx": 2, "ny": 2, "pitch_x": 20, "pitch_y": 20, "depth": 50}),
    ("hole_circle", {"count": 4, "radius": 20, "diameter": 6, "cx": 50, "cy": 30, "depth": 50}),
])
def test_blind_hole_deeper_than_body_is_rejected(op, params):
    s = Session()
    ok(s.apply("box", {"length": 100, "width": 60, "height": 10}))
    before = s.measure()
    res = s.apply(op, params)
    assert res["ok"] is False
    assert "depth=50" in res["error"] and "height 10" in res["error"]
    assert s.measure() == before


def test_blind_hole_depth_equal_to_height_is_a_through_hole():
    blind, through = Session(), Session()
    for s in (blind, through):
        ok(s.apply("box", {"length": 40, "width": 40, "height": 20}))
    v = ok(blind.apply("hole", {"x": 20, "y": 20, "diameter": 10, "depth": 20}))["main"]["volume"]
    assert v == pytest.approx(40 * 40 * 20 - math.pi * 25 * 20, rel=1e-6)
    assert v == pytest.approx(ok(through.apply("hole", {"x": 20, "y": 20, "diameter": 10}))["main"]["volume"])


def test_bolt_circle_on_flange():
    s = Session()
    ok(s.apply("cylinder", {"diameter": 100, "height": 10}))
    m = ok(s.apply("hole_circle", {"count": 6, "radius": 35, "diameter": 8}))["main"]
    assert m["cylindrical_faces"] == 1 + 6


def test_overlapping_grid_holes_are_rejected_and_state_unchanged():
    s = plate()
    before = s.measure()
    res = s.apply("hole_grid", {"diameter": 6, "x": 10, "y": 10, "nx": 2, "ny": 1, "pitch_x": 5})
    assert res["ok"] is False
    assert "(10, 10)" in res["error"] and "(15, 10)" in res["error"]
    assert s.measure() == before


def test_overlapping_bolt_circle_holes_are_rejected():
    res = plate().apply("hole_circle", {"count": 12, "radius": 5, "diameter": 6, "cx": 50, "cy": 30})
    assert res["ok"] is False
    assert "overlap" in res["error"]


@pytest.mark.parametrize("x, y, d, accepted", [(7, 7, 4, False), (8.5, 0, 6, False), (0, 0, 4, True)])
def test_hole_must_stay_inside_cylinder_wall(x, y, d, accepted):
    s = Session()
    ok(s.apply("cylinder", {"diameter": 20, "height": 10}))
    res = s.apply("hole", {"x": x, "y": y, "diameter": d})
    assert res["ok"] is accepted, res
    if not accepted:
        assert "wall" in res["error"] or "outside the part footprint" in res["error"]


def test_fillet_and_chamfer():
    s = plate()
    before = s.measure()["bodies"]["main"]["volume"]
    after = ok(s.apply("fillet", {"radius": 5, "edges": "vertical"}))["main"]["volume"]
    assert after == pytest.approx(before - 4 * (25 - math.pi * 25 / 4) * 5, rel=1e-6)
    assert ok(s.apply("chamfer", {"size": 1, "edges": "top"}))["main"]["volume"] < after


def test_boolean_union_and_difference():
    s = plate()
    ok(s.apply("box", {"length": 10, "width": 60, "height": 40, "body": "wall"}))
    m = ok(s.apply("boolean", {"op": "union", "tool": "wall"}))
    assert list(m) == ["main"]
    assert m["main"]["volume"] == pytest.approx(30000 + 10 * 60 * 40 - 10 * 60 * 5)
    ok(s.apply("cylinder", {"diameter": 10, "height": 100, "x": 50, "y": 30, "z": -1, "body": "pin"}))
    m = ok(s.apply("boolean", {"op": "difference", "tool": "pin"}))["main"]
    assert m["cylindrical_faces"] == 1


def test_boolean_union_of_disjoint_bodies_is_rejected():
    s = Session()
    ok(s.apply("box", {"length": 10, "width": 10, "height": 10}))
    ok(s.apply("box", {"length": 10, "width": 10, "height": 10, "x": 100, "body": "b2"}))
    features, bodies = list(s.features), dict(s.bodies)
    res = s.apply("boolean", {"op": "union", "tool": "b2"})
    assert res["ok"] is False and "solids" in res["error"], res
    assert s.features == features and s.bodies == bodies


def test_boolean_difference_splitting_body_is_rejected():
    s = plate()
    ok(s.apply("box", {"length": 10, "width": 100, "height": 20, "x": 45, "y": -20, "z": -5, "body": "cut"}))
    features, bodies = list(s.features), dict(s.bodies)
    res = s.apply("boolean", {"op": "difference", "tool": "cut"})
    assert res["ok"] is False and "solids" in res["error"], res
    assert s.features == features and s.bodies == bodies


@pytest.mark.parametrize("op, params, expected", [
    ("box", {"length": -5, "width": 10, "height": 10}, "length"),
    ("box", {"length": 3000, "width": 10, "height": 10}, "length"),
    ("box", {"length": 10, "width": 10, "height": 10, "colour": "red"}, "colour"),
    ("hole", {"x": 50, "y": 30, "thread": "M99"}, "M99"),
    ("hole", {"x": 50, "y": 30, "diameter": -6}, "diameter"),
    ("hole", {"x": 50, "y": 30, "diameter": "M6"}, "thread='M6'"),
    ("hole", {"x": 50, "y": 30}, "exactly one"),
    ("hole", {"x": 50, "y": 30, "diameter": 6, "thread": "M6"}, "exactly one"),
    ("hole", {"x": 500, "y": 30, "diameter": 6}, "outside the part"),
    ("hole", {"x": 50, "y": 30, "diameter": 6, "body": "nope"}, "no body named"),
    ("hole_circle", {"diameter": 6}, "count"),
    ("hole_grid", {"diameter": 6, "x": 10, "y": 10, "nx": 2, "ny": 1}, "pitch_x"),
    ("hole_grid", {"diameter": 6, "x": 10, "y": 10, "nx": 1, "ny": 1, "count": 3}, "count"),
    ("hole_circle", {"diameter": 6, "count": 4, "radius": 10, "start_angle_deg": float("nan")}, "start_angle_deg"),
    ("fillet", {"radius": 50, "edges": "vertical"}, "smaller size"),
    ("boolean", {"op": "union", "tool": "main"}, "two different bodies"),
    ("box", {"length": 10, "width": 10, "height": 10}, "already exists"),
    ("extrude", {}, "unknown operation"),
])
def test_invalid_calls_return_actionable_errors(op, params, expected):
    s = plate()
    res = s.apply(op, params)
    assert not res["ok"]
    assert expected in res["error"]
    assert len(s.features) == 1


def test_kernel_errors_and_empty_results_are_reported_not_raised():
    s = Session()
    ok(s.apply("box", {"length": 10, "width": 10, "height": 10}))
    ok(s.apply("box", {"length": 20, "width": 20, "height": 20, "x": -5, "y": -5, "z": -5, "body": "big"}))
    res = s.apply("boolean", {"op": "difference", "tool": "big"})
    assert not res["ok"] and "main" in res["error"]
    ok(s.apply("box", {"length": 5, "width": 5, "height": 5, "x": 100, "body": "far"}))
    res = s.apply("boolean", {"op": "difference", "tool": "far"})
    assert not res["ok"] and "does not overlap" in res["error"]
    assert len(s.features) == 3


def test_fillet_on_cylinder_seam_is_explained():
    s = Session()
    ok(s.apply("cylinder", {"diameter": 20, "height": 10}))
    res = s.apply("fillet", {"radius": 1, "edges": "vertical"})
    assert not res["ok"] and "seam" in res["error"]


def test_undo():
    s = plate()
    ok(s.apply("hole", {"x": 50, "y": 30, "diameter": 10}))
    res = s.undo()
    assert res["ok"] and res["undone"] == "hole"
    assert res["state"]["bodies"]["main"]["volume"] == pytest.approx(30000)
    assert s.undo()["ok"] and s.bodies == {}
    assert not s.undo()["ok"]


def test_persistence_replays_feature_tree(tmp_path):
    db = str(tmp_path / "parts.db")
    s = plate(Session("plate", db))
    ok(s.apply("hole", {"x": 50, "y": 30, "thread": "M8"}))
    loaded = Session.load("plate", db)
    assert loaded.features == s.features
    assert loaded.measure() == s.measure()
    assert s.undo()["ok"]
    assert Session.load("plate", db).features == s.features


@pytest.mark.parametrize("fmt", ["step", "stl", "png"])
def test_export(tmp_path, fmt):
    path = render.export(plate().bodies, fmt, tmp_path / f"p.{fmt}")
    assert path.stat().st_size > 100


def test_render_png_closes_figure_on_failure(tmp_path, monkeypatch):
    def failing_savefig(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Figure, "savefig", failing_savefig)
    with pytest.raises(OSError):
        render.export(plate().bodies, "png", tmp_path / "p.png")
    assert plt.get_fignums() == []
