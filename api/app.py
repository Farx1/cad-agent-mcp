import logging
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.runner import ROOT, RunConfig, innermost_exception, run_task

try:
    import geomcheck
except ImportError:
    geomcheck = None

logger = logging.getLogger(__name__)

OUT_DIR = ROOT / "out"
TRACE_DIR = ROOT / "traces"
app = FastAPI(title="cad-agent-mcp", description="Text-to-CAD agent over a typed MCP tool server.")
LIMITER = anyio.CapacityLimiter(1)
DESIGN_TIMEOUT_SECONDS = 600


def _read_max_runs() -> int:
    raw = os.environ.get("CAD_MAX_RUNS", "100")
    try:
        return max(1, int(raw))
    except ValueError:
        raise ValueError(f"CAD_MAX_RUNS must be an integer, got {raw!r}") from None


MAX_RUNS = _read_max_runs()


Prompt = Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]


def _verify(res):
    if not (geomcheck and "stl" in res.files and res.state):
        return None
    try:
        mesh = geomcheck.load_stl(res.files["stl"])
        stl_volume = mesh.volume()
        cad_volume = sum(b["volume"] for b in res.state["bodies"].values())
        return {"watertight": mesh.is_watertight(), "stl_volume": round(stl_volume, 3),
                "cad_volume": cad_volume,
                "relative_volume_error": abs(stl_volume - cad_volume) / cad_volume if cad_volume else None}
    except Exception:
        logger.warning("geomcheck verification failed", exc_info=True)
        return None


class DesignRequest(BaseModel):
    prompts: list[Prompt] = Field(min_length=1, max_length=5, description="One or more user turns")
    model: str = Field("qwen2.5:7b", pattern=r"^[\w.:-]{1,64}$")
    seed: int = Field(0, ge=0, le=2**31 - 1)


def _prune(keep: str):
    runs: dict[str, list[Path]] = {}
    for f in OUT_DIR.glob("*"):
        if f.suffix in (".step", ".stl", ".png") and f.stem != keep.lower():
            runs.setdefault(f.stem, []).append(f)
    stale = set(sorted(runs, key=lambda stem: max(f.stat().st_mtime for f in runs[stem]), reverse=True)[MAX_RUNS - 1:])
    if (OUT_DIR / "parts.db").is_file():
        with closing(sqlite3.connect(OUT_DIR / "parts.db")) as db, db:
            try:
                names = [r[0] for r in db.execute("SELECT name FROM parts WHERE name != ? ORDER BY rowid DESC", (keep.lower(),))]
                stale.update(names[MAX_RUNS - 1:])
                db.executemany("DELETE FROM parts WHERE name = ?", [(stem,) for stem in stale])
            except sqlite3.OperationalError:
                pass
    for stem in stale:
        for f in runs.get(stem, []):
            f.unlink(missing_ok=True)
    traces = [f for f in TRACE_DIR.glob("*.jsonl") if f.stem != keep]
    for f in sorted(traces, key=lambda f: f.stat().st_mtime, reverse=True)[MAX_RUNS - 1:]:
        f.unlink(missing_ok=True)


@app.get("/health")
def health():
    return {"ok": True, "geomcheck": geomcheck is not None}


@app.post("/design")
async def design(req: DesignRequest):
    try:
        async with LIMITER:
            with anyio.fail_after(DESIGN_TIMEOUT_SECONDS):
                res = await run_task(req.prompts, RunConfig(model=req.model, seed=req.seed))
            _prune(res.run_id)
    except TimeoutError:
        raise HTTPException(504, f"agent run exceeded {DESIGN_TIMEOUT_SECONDS:g} s") from None
    except Exception as e:
        logger.exception("agent run failed")
        raise HTTPException(502, f"agent run failed: {type(innermost_exception(e)).__name__}") from None
    return {"run_id": res.run_id, "stop_reason": res.stop_reason, "state": res.state, "calls": res.calls,
            "verification": _verify(res),
            "files": {fmt: f"/files/{Path(p).name}" for fmt, p in res.files.items()},
            "trace": res.spans}


@app.get("/files/{name}")
def files(name: str):
    if not re.fullmatch(r"[a-z0-9_-]{1,60}\.(step|stl|png)", name) or not (OUT_DIR / name).is_file():
        raise HTTPException(404, "not found")
    return FileResponse(OUT_DIR / name)
