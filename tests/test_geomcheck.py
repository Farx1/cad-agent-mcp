import pytest

from cadmcp import render
from cadmcp.state import Session

geomcheck = pytest.importorskip("geomcheck")  # built by scripts/build_geomcheck.py

BOX = ("box", {"length": 100, "width": 60, "height": 5})
HOLE = ("hole", {"x": 50, "y": 30, "diameter": 10})
CYL = ("cylinder", {"diameter": 50, "height": 20})
WALL = ("box", {"length": 10, "width": 60, "height": 40, "body": "wall"})
FLANGE = [CYL[:1] + ({"diameter": 100, "height": 10},),
          ("hole_circle", {"count": 6, "radius": 35, "diameter": 8})]

PARTS = {
    "plain_box": [BOX],
    "thin_plate": [("box", {"length": 200, "width": 150, "height": 2})],
    "cube": [("box", {"length": 20, "width": 20, "height": 20})],
    "plate_hole": [BOX, HOLE],
    "plate_blind_hole": [BOX, ("hole", {"x": 50, "y": 30, "diameter": 10, "depth": 3})],
    "block_blind_hole": [("box", {"length": 40, "width": 40, "height": 20}),
                         ("hole", {"x": 20, "y": 20, "diameter": 10, "depth": 8})],
    "plate_thread_hole": [BOX, ("hole", {"x": 50, "y": 30, "thread": "M8"})],
    "plate_grid_holes": [BOX, ("hole_grid", {"thread": "M6", "x": 10, "y": 10,
                                             "nx": 3, "ny": 2, "pitch_x": 30, "pitch_y": 30})],
    "cylinder": [CYL],
    "tall_cylinder": [("cylinder", {"diameter": 10, "height": 100})],
    "disc": [("cylinder", {"diameter": 120, "height": 3})],
    "flange_6_holes": FLANGE,
    "flange_8_holes": [FLANGE[0], ("hole_circle", {"count": 8, "radius": 40, "diameter": 6})],
    "bracket_union": [BOX, WALL, ("boolean", {"op": "union", "tool": "wall"})],
    "bracket_wide": [("box", {"length": 80, "width": 40, "height": 6}),
                     ("box", {"length": 6, "width": 40, "height": 50, "body": "wall"}),
                     ("boolean", {"op": "union", "tool": "wall"})],
    "plate_fillet": [BOX, ("fillet", {"radius": 5, "edges": "vertical"})],
    "block_fillet": [("box", {"length": 40, "width": 40, "height": 20}),
                     ("fillet", {"radius": 3, "edges": "vertical"})],
    "plate_chamfer": [BOX, ("chamfer", {"size": 1, "edges": "top"})],
    "plate_fillet_chamfer_hole": [BOX, ("fillet", {"radius": 5, "edges": "vertical"}),
                                  ("chamfer", {"size": 1, "edges": "top"}), HOLE],
    "plate_cut_by_pin": [BOX, ("cylinder", {"diameter": 10, "height": 100, "x": 50, "y": 30, "z": -1, "body": "pin"}),
                         ("boolean", {"op": "difference", "tool": "pin"})],
}
assert len(PARTS) == 20


def test_malformed_stl_raises(tmp_path):
    bad = tmp_path / "truncated.stl"
    bad.write_bytes(b"solid x" + b"\0" * 73 + (5).to_bytes(4, "little") + b"\0" * 16)  # claims 5 triangles, has none
    with pytest.raises(RuntimeError):
        geomcheck.load_stl(str(bad))


@pytest.fixture(scope="module")
def stl_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("stl")


@pytest.mark.parametrize("name", PARTS)
def test_matches_cadquery(name, stl_dir):
    s = Session()
    for op, params in PARTS[name]:
        res = s.apply(op, params)
        assert res["ok"], res
    path = render.export(s.bodies, "stl", stl_dir / f"{name}.stl")
    shape = render._compound(s.bodies)
    mesh = geomcheck.load_stl(str(path))

    assert mesh.volume() == pytest.approx(shape.Volume(), rel=1e-3)
    lo, hi = mesh.bbox()
    bb = shape.BoundingBox()
    assert lo == pytest.approx([bb.xmin, bb.ymin, bb.zmin], abs=0.1)
    assert hi == pytest.approx([bb.xmax, bb.ymax, bb.zmax], abs=0.1)
    assert mesh.is_watertight()
