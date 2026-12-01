"""Automatic checks: agent part vs reference part.

The reference is built from the task's tool calls with the same CAD kernel.
Checks, in order (the first failing one is the failure category):
  no_geometry   the agent produced nothing
  single_body   exactly one body (all bodies combined)
  valid         OCC solid validity
  bbox          bounding-box size within 0.1 mm
  volume        volume within 1 %
  holes         same cylindrical faces (holes, fillets, bosses): radius within 0.05 mm, parallel axis,
                axis position within 0.1 mm after aligning bbox min corners
  shape         symmetric difference < 1 % of the reference volume, after aligning bbox min corners
  watertight    the exported STL is closed (C++ geomcheck, independent of CadQuery)
  cross_check   C++ volume of the STL vs CadQuery volume of the solid, relative error < 1e-3
Volume and bbox alone are not enough: a plate with holes in the wrong places,
or 6 mm holes instead of 6.6 mm M6 clearance holes, is within 1 % in volume.
"""
import cadquery as cq

from cadmcp.state import Session

try:
    import geomcheck
except ImportError:  # not compiled: the two C++ checks are skipped and reported as None
    geomcheck = None

ORDER = ["no_geometry", "single_body", "valid", "bbox", "volume", "holes", "shape", "watertight", "cross_check"]


def build_reference(ops: list) -> cq.Shape:
    s = Session()
    for op, params in ops:
        res = s.apply(op, params)
        if not res["ok"]:
            raise ValueError(f"reference step {op} {params} failed: {res['error']}")
    return cq.Compound.makeCompound([wp.val() for wp in s.bodies.values()])


def cylinders(shape: cq.Shape, offset: cq.Vector | None = None) -> list[tuple[float, cq.Vector, cq.Vector]]:
    """(radius, point on axis, axis direction) of every cylindrical face: holes, fillets, bosses."""
    offset = offset or cq.Vector()
    out = []
    for f in shape.Faces():
        if f.geomType() == "CYLINDER":
            cyl = f._geomAdaptor().Cylinder()
            ax = cyl.Axis()
            out.append((cyl.Radius(), cq.Vector(ax.Location()) + offset, cq.Vector(ax.Direction())))
    return out


def same_cylinders(agent, ref, r_tol=0.05, d_tol=0.1) -> bool:
    """One-to-one match: same radius, parallel axes, axis lines within d_tol of each other."""
    if len(agent) != len(ref):
        return False
    left = list(agent)
    for r, p, d in ref:
        for i, (ra, pa, da) in enumerate(left):
            if abs(ra - r) <= r_tol and da.cross(d).Length < 1e-6 and (pa - p).cross(d).Length <= d_tol:
                del left[i]
                break
        else:
            return False
    return True


def check(state: dict | None, files: dict, reference: cq.Shape) -> dict:
    c = {k: None for k in ORDER}
    c["no_geometry"] = bool(state and state["bodies"] and "step" in files)
    if c["no_geometry"]:
        shape = cq.Compound.makeCompound(cq.importers.importStep(files["step"]).vals())
        rb, ab = reference.BoundingBox(), shape.BoundingBox()
        c["single_body"] = len(state["bodies"]) == 1
        c["valid"] = shape.isValid()
        c["bbox"] = all(abs(a - r) <= 0.1 for a, r in zip((ab.xlen, ab.ylen, ab.zlen), (rb.xlen, rb.ylen, rb.zlen), strict=True))
        c["volume"] = abs(shape.Volume() - reference.Volume()) <= 0.01 * reference.Volume()
        offset = cq.Vector(rb.xmin - ab.xmin, rb.ymin - ab.ymin, rb.zmin - ab.zmin)  # align bbox min corners
        c["holes"] = same_cylinders(cylinders(shape, offset), cylinders(reference))
        moved = shape.translate(offset)
        try:
            sym = moved.cut(reference).Volume() + reference.cut(moved).Volume()
            c["shape_error"] = sym / reference.Volume()
            c["shape"] = c["shape_error"] < 0.01
        except Exception:  # boolean failure on a broken solid
            c["shape"] = False
        if geomcheck and "stl" in files:
            mesh = geomcheck.load_stl(files["stl"])
            c["watertight"] = mesh.is_watertight()
            c["cross_check_error"] = abs(mesh.volume() - shape.Volume()) / shape.Volume()
            c["cross_check"] = c["cross_check_error"] < 1e-3
    failed = [k for k in ORDER if c[k] is False]
    c["success"] = not failed and c["no_geometry"]
    c["failure"] = failed[0] if failed else None
    return c
