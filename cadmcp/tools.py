import math
from typing import Annotated, Literal

import cadquery as cq
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cadmcp.standards import clearance_diameter

Dim = Annotated[float, Field(ge=0.1, le=2000)]
Pos = Annotated[float, Field(ge=-2000, le=2000)]
BodyName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
EdgeSel = Literal["vertical", "top", "bottom", "all"]

EDGE_SELECTORS = {"vertical": "|Z", "top": ">Z", "bottom": "<Z", "all": None}


class ToolError(Exception):
    pass


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Box(Params):
    length: Dim
    width: Dim
    height: Dim
    x: Pos = 0
    y: Pos = 0
    z: Pos = 0
    body: BodyName = "main"


class Cylinder(Params):
    diameter: Dim
    height: Dim
    x: Pos = 0
    y: Pos = 0
    z: Pos = 0
    body: BodyName = "main"


class HoleSize(Params):
    diameter: Dim | None = None
    thread: str | None = None
    depth: Dim | None = None
    body: BodyName = "main"

    @field_validator("diameter", mode="before")
    @classmethod
    def _thread_in_diameter(cls, v):
        if isinstance(v, str) and v.strip().upper().startswith("M"):
            raise ValueError(f"diameter is a number in mm; for a screw clearance hole pass thread={v.strip()!r} "
                             "and no diameter")
        return v

    @model_validator(mode="after")
    def _one_size(self):
        if (self.diameter is None) == (self.thread is None):
            raise ValueError("give exactly one of diameter or thread")
        if self.thread is not None:
            clearance_diameter(self.thread)
        return self

    @property
    def d(self) -> float:
        return self.diameter if self.diameter is not None else clearance_diameter(self.thread)


class Hole(HoleSize):
    x: Pos
    y: Pos


class HoleGrid(HoleSize):
    x: Pos
    y: Pos
    nx: Annotated[int, Field(ge=1, le=20)]
    ny: Annotated[int, Field(ge=1, le=20)]
    pitch_x: Annotated[float, Field(ge=0, le=2000)] = 0
    pitch_y: Annotated[float, Field(ge=0, le=2000)] = 0

    @model_validator(mode="after")
    def _pitches(self):
        if self.nx > 1 and self.pitch_x < 0.1:
            raise ValueError("nx > 1 needs pitch_x (distance between hole centres along X)")
        if self.ny > 1 and self.pitch_y < 0.1:
            raise ValueError("ny > 1 needs pitch_y (distance between hole centres along Y)")
        return self

    def points(self) -> list[tuple[float, float]]:
        return [(self.x + i * self.pitch_x, self.y + j * self.pitch_y) for i in range(self.nx) for j in range(self.ny)]


class HoleCircle(HoleSize):
    count: Annotated[int, Field(ge=2, le=36)]
    radius: Dim
    cx: Pos = 0
    cy: Pos = 0
    start_angle_deg: Annotated[float, Field(ge=-360, le=360)] = 0

    def points(self) -> list[tuple[float, float]]:
        a0 = math.radians(self.start_angle_deg)
        return [(self.cx + self.radius * math.cos(a0 + 2 * math.pi * k / self.count),
                 self.cy + self.radius * math.sin(a0 + 2 * math.pi * k / self.count))
                for k in range(self.count)]


class Fillet(Params):
    radius: Dim
    edges: EdgeSel
    body: BodyName = "main"


class Chamfer(Params):
    size: Dim
    edges: EdgeSel
    body: BodyName = "main"


class Boolean(Params):
    op: Literal["union", "difference"]
    target: BodyName = "main"
    tool: BodyName


def _new_body(bodies, name, wp):
    if name in bodies:
        raise ToolError(f"body {name!r} already exists; choose another body name, then use boolean to combine")
    return {**bodies, name: wp}


def _get(bodies, name):
    if name not in bodies:
        raise ToolError(f"no body named {name!r}; existing bodies: {sorted(bodies) or 'none (create a box or cylinder first)'}")
    return bodies[name]


def box(bodies, p: Box):
    wp = cq.Workplane("XY").box(p.length, p.width, p.height, centered=False).translate((p.x, p.y, p.z))
    return _new_body(bodies, p.body, wp)


def cylinder(bodies, p: Cylinder):
    wp = cq.Workplane("XY").circle(p.diameter / 2).extrude(p.height).translate((p.x, p.y, p.z))
    return _new_body(bodies, p.body, wp)


def _drill(bodies, p: HoleSize, pts):
    wp = _get(bodies, p.body)
    bb = wp.val().BoundingBox()
    r = p.d / 2
    for x, y in pts:
        if x - r < bb.xmin - 1e-6 or x + r > bb.xmax + 1e-6 or y - r < bb.ymin - 1e-6 or y + r > bb.ymax + 1e-6:
            raise ToolError(f"hole d={p.d:g} at ({x:g}, {y:g}) is outside the part footprint "
                            f"x=[{bb.xmin:g}, {bb.xmax:g}], y=[{bb.ymin:g}, {bb.ymax:g}]")
    for i, (ax, ay) in enumerate(pts):
        for bx, by in pts[i + 1:]:
            dist = math.dist((ax, ay), (bx, by))
            if dist < p.d - 1e-6:
                raise ToolError(f"holes d={p.d:g} at ({ax:g}, {ay:g}) and ({bx:g}, {by:g}) overlap: "
                                f"centre distance {dist:g} < diameter")
    if p.depth is not None and p.depth > bb.zlen + 1e-6:
        raise ToolError(f"hole depth={p.depth:g} exceeds body height {bb.zlen:g}; "
                        "use a through hole (omit depth) or reduce depth")
    zmid = bb.zmax - 1e-3 if p.depth is not None else bb.zmin + 1e-3
    solid = wp.val()
    for x, y in pts:
        rim = (cq.Vector(x + r * math.cos(k * math.pi / 8), y + r * math.sin(k * math.pi / 8), zmid) for k in range(16))
        if not all(solid.isInside(v, 1e-6) for v in rim):
            raise ToolError(f"hole d={p.d:g} at ({x:g}, {y:g}) breaks through the part wall (leaves the material outline)")
    length = p.depth if p.depth is not None else bb.zlen + 2
    z0 = bb.zmax - length if p.depth is not None else bb.zmin - 1
    for x, y in pts:
        probe = cq.Workplane("XY").workplane(offset=z0).center(x, y).circle(r).extrude(length)
        if wp.intersect(probe).val().Volume() < 1e-6:
            raise ToolError(f"hole at ({x:g}, {y:g}) does not hit any material of body {p.body!r}")
    cutter = cq.Workplane("XY").workplane(offset=z0).pushPoints(pts).circle(r).extrude(length)
    return {**bodies, p.body: wp.cut(cutter)}


def hole(bodies, p: Hole):
    return _drill(bodies, p, [(p.x, p.y)])


def hole_grid(bodies, p: HoleGrid):
    return _drill(bodies, p, p.points())


def hole_circle(bodies, p: HoleCircle):
    return _drill(bodies, p, p.points())


def _round_edges(bodies, body, sel, size, kind):
    wp = _get(bodies, body)
    edges = wp.edges(EDGE_SELECTORS[sel]) if EDGE_SELECTORS[sel] else wp.edges()
    if not edges.vals():
        raise ToolError(f"body {body!r} has no {sel} edges")
    try:
        return {**bodies, body: edges.fillet(size) if kind == "fillet" else edges.chamfer(size)}
    except Exception as e:
        bb = wp.val().BoundingBox()
        raise ToolError(f"{kind} {size:g} on {sel} edges failed in the CAD kernel ({type(e).__name__}). "
                        f"Usual cause: size too large (smallest part dimension {min(bb.xlen, bb.ylen, bb.zlen):g}), "
                        "or edges that cannot be rounded (e.g. a cylinder seam). Try a smaller size "
                        "or another edge selection.") from None


def fillet(bodies, p: Fillet):
    return _round_edges(bodies, p.body, p.edges, p.radius, "fillet")


def chamfer(bodies, p: Chamfer):
    return _round_edges(bodies, p.body, p.edges, p.size, "chamfer")


def boolean(bodies, p: Boolean):
    if p.target == p.tool:
        raise ToolError("target and tool must be two different bodies")
    a, b = _get(bodies, p.target), _get(bodies, p.tool)
    result = a.union(b) if p.op == "union" else a.cut(b)
    if p.op == "difference" and abs(result.val().Volume() - a.val().Volume()) < 1e-6:
        raise ToolError(f"body {p.tool!r} does not overlap {p.target!r}; difference would change nothing")
    solids = len(result.val().Solids())
    if solids > 1:
        raise ToolError(f"boolean {p.op} would leave body {p.target!r} as {solids} disjoint solids; "
                        "place the bodies so they touch or overlap")
    rest = {k: v for k, v in bodies.items() if k != p.tool}
    return {**rest, p.target: result}


OPS = {
    "box": (Box, box),
    "cylinder": (Cylinder, cylinder),
    "hole": (Hole, hole),
    "hole_grid": (HoleGrid, hole_grid),
    "hole_circle": (HoleCircle, hole_circle),
    "fillet": (Fillet, fillet),
    "chamfer": (Chamfer, chamfer),
    "boolean": (Boolean, boolean),
}


def measure_body(wp) -> dict:
    shape = wp.val()
    bb = shape.BoundingBox()
    return {
        "volume": round(shape.Volume(), 3),
        "bbox_min": [round(bb.xmin, 3), round(bb.ymin, 3), round(bb.zmin, 3)],
        "bbox_size": [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)],
        "cylindrical_faces": sum(f.geomType() == "CYLINDER" for f in shape.Faces()),
        "valid": shape.isValid(),
    }
