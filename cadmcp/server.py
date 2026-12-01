import argparse
import re
from pathlib import Path
from typing import Literal

from mcp.server.mcpserver import MCPServer

from cadmcp import render
from cadmcp.state import Session

Diameter = float | str | None

OUT_DIR = Path(__file__).resolve().parent.parent / "out"
DB_PATH = OUT_DIR / "parts.db"

mcp = MCPServer(
    "cad-agent-mcp",
    instructions=(
        "Parametric CAD in millimetres. A box is placed by its minimum corner (x, y, z). "
        "A cylinder is placed by the centre of its base circle. Holes are drilled from the top face along -Z; "
        "omit depth for a through hole. Use thread='M6' for an ISO 273 clearance hole. "
        "Read the measured state returned by each tool and fix errors using the error message."
    ),
)
SESSION = Session()


def _apply(op: str, args: dict) -> dict:
    return SESSION.apply(op, {k: v for k, v in args.items() if v is not None})


@mcp.tool(description=(
    "Start a new part with an empty feature tree (millimetres only).\n"
    "resume=true reopens a saved part with that name instead."))
def new_part(name: str = "part", units: Literal["mm"] = "mm", resume: bool = False) -> dict:
    global SESSION
    if not re.fullmatch(r"[a-z0-9_-]{1,40}", name):
        return {"ok": False, "error": "name must be 1-40 chars: lowercase letters, digits, '_' or '-'"}
    OUT_DIR.mkdir(exist_ok=True)
    exists = Session.exists(name, str(DB_PATH))
    if resume:
        if not exists:
            return {"ok": False, "error": f"no saved part named {name!r}"}
        SESSION = Session.load(name, str(DB_PATH))
        return {"ok": True, "part": name, "resumed": True, "state": SESSION.measure()}
    if exists:
        return {"ok": False, "error": f"part {name!r} already exists; pick another name or pass resume=true"}
    SESSION = Session(name, str(DB_PATH))
    return {"ok": True, "part": name, "units": units}


@mcp.tool(description="Create a box (mm). (x, y, z) is its minimum corner. Dimensions 0.1-2000 mm.")
def box(length: float, width: float, height: float, x: float = 0, y: float = 0, z: float = 0,
        body: str = "main") -> dict:
    return _apply("box", locals())


@mcp.tool(description="Create a vertical cylinder (mm). (x, y, z) is the centre of its base circle.")
def cylinder(diameter: float, height: float, x: float = 0, y: float = 0, z: float = 0,
             body: str = "main") -> dict:
    return _apply("cylinder", locals())


@mcp.tool(description=(
    "Drill one hole from the top face at (x, y). Give diameter OR thread (M3-M12, ISO 273 clearance).\n"
    "Omit depth for a through hole."))
def hole(x: float, y: float, diameter: Diameter = None, thread: str | None = None,
         depth: float | None = None, body: str = "main") -> dict:
    return _apply("hole", locals())


@mcp.tool(description=(
    "Drill nx * ny holes on a rectangular grid from the top face. (x, y) is the first hole;\n"
    "pitch_x / pitch_y are the distances between hole centres. Give diameter OR thread."))
def hole_grid(x: float, y: float, nx: int, ny: int, pitch_x: float = 0, pitch_y: float = 0,
              diameter: Diameter = None, thread: str | None = None, depth: float | None = None,
              body: str = "main") -> dict:
    return _apply("hole_grid", locals())


@mcp.tool(description=(
    "Drill `count` holes evenly spaced on a bolt circle of the given radius, centred at (cx, cy),\n"
    "from the top face. Give diameter OR thread."))
def hole_circle(count: int, radius: float, cx: float = 0, cy: float = 0, start_angle_deg: float = 0,
                diameter: Diameter = None, thread: str | None = None, depth: float | None = None,
                body: str = "main") -> dict:
    return _apply("hole_circle", locals())


@mcp.tool(description="Round the selected edges with the given radius (mm).")
def fillet(radius: float, edges: Literal["vertical", "top", "bottom", "all"], body: str = "main") -> dict:
    return _apply("fillet", locals())


@mcp.tool(description="Bevel the selected edges with the given size (mm).")
def chamfer(size: float, edges: Literal["vertical", "top", "bottom", "all"], body: str = "main") -> dict:
    return _apply("chamfer", locals())


@mcp.tool(description="Combine two bodies: target = target op tool. The tool body is consumed.")
def boolean(op: Literal["union", "difference"], tool: str, target: str = "main") -> dict:
    return _apply("boolean", locals())


@mcp.tool(description="Measured state of every body: volume (mm3), bounding box, cylindrical face count, validity.")
def measure() -> dict:
    return {"ok": True, "state": SESSION.measure()}


@mcp.tool(description="Remove the last operation.")
def undo() -> dict:
    return SESSION.undo()


@mcp.tool(description="Export all bodies to out/<part>.<fmt>. The file path is chosen by the server.")
def export(fmt: Literal["step", "stl", "png"]) -> dict:
    try:
        path = render.export(SESSION.bodies, fmt, OUT_DIR / f"{SESSION.name}.{fmt}")
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "path": str(path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="streamable HTTP instead of stdio")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if args.http:
        mcp.run("streamable-http", port=args.port)
    else:
        mcp.run()
