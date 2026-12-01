"""Export bodies to STEP / STL / PNG. PNG = matplotlib view of the tessellated mesh."""
from pathlib import Path

import cadquery as cq
import matplotlib

matplotlib.use("Agg")  # no display needed (CI, Docker)
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def _compound(bodies: dict) -> cq.Shape:
    return cq.Compound.makeCompound([wp.val() for wp in bodies.values()])


def export(bodies: dict, fmt: str, path: Path) -> Path:
    if not bodies:
        raise ValueError("nothing to export: create a body first")
    path.parent.mkdir(parents=True, exist_ok=True)
    shape = _compound(bodies)
    if fmt in ("step", "stl"):
        cq.exporters.export(shape, str(path), tolerance=0.01, angularTolerance=0.1)
    elif fmt == "png":
        render_png(shape, path)
    else:
        raise ValueError(f"unknown format {fmt!r}; use step, stl or png")
    return path


def render_png(shape: cq.Shape, path: Path) -> None:
    verts, tris = shape.tessellate(0.1, 0.2)
    pts = [(v.x, v.y, v.z) for v in verts]
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection([[pts[i] for i in t] for t in tris], facecolors="#9fb3c8",
                                         linewidths=0, shade=True,
                                         lightsource=matplotlib.colors.LightSource(azdeg=225, altdeg=45)))
    bb = shape.BoundingBox()
    ax.set_box_aspect((bb.xlen or 1, bb.ylen or 1, bb.zlen or 1))
    ax.set(xlim=(bb.xmin, bb.xmax), ylim=(bb.ymin, bb.ymax), zlim=(bb.zmin, bb.zmax),
           xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.view_init(elev=30, azim=-60)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
