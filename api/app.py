import re
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent.runner import ROOT, RunConfig, run_task

try:
    import geomcheck
except ImportError:
    geomcheck = None

OUT_DIR = ROOT / "out"
app = FastAPI(title="cad-agent-mcp", description="Text-to-CAD agent over a typed MCP tool server.")
LIMITER = anyio.CapacityLimiter(1)
DESIGN_TIMEOUT_SECONDS = 600


Prompt = Annotated[str, Field(max_length=2000)]


def _verify(res):
    if not (geomcheck and "stl" in res.files and res.state):
        return None
    try:
        mesh = geomcheck.load_stl(res.files["stl"])
        cad_volume = sum(b["volume"] for b in res.state["bodies"].values())
        return {"watertight": mesh.is_watertight(), "stl_volume": round(mesh.volume(), 3),
                "cad_volume": cad_volume,
                "relative_volume_error": abs(mesh.volume() - cad_volume) / cad_volume if cad_volume else None}
    except Exception:
        return None


class DesignRequest(BaseModel):
    prompts: list[Prompt] = Field(min_length=1, max_length=5, description="One or more user turns")
    model: str = Field("qwen2.5:7b", pattern=r"^[\w.:-]{1,64}$")
    seed: int = Field(0, ge=0, le=2**31 - 1)


@app.get("/health")
def health():
    return {"ok": True, "geomcheck": geomcheck is not None}


@app.post("/design")
async def design(req: DesignRequest):
    try:
        async with LIMITER:
            with anyio.fail_after(DESIGN_TIMEOUT_SECONDS):
                res = await run_task(req.prompts, RunConfig(model=req.model, seed=req.seed))
    except TimeoutError:
        raise HTTPException(504, f"agent run exceeded {DESIGN_TIMEOUT_SECONDS:g} s") from None
    except Exception as e:
        raise HTTPException(502, f"agent run failed: {type(e).__name__}") from None
    return {"run_id": res.run_id, "stop_reason": res.stop_reason, "state": res.state, "calls": res.calls,
            "verification": _verify(res),
            "files": {fmt: f"/files/{Path(p).name}" for fmt, p in res.files.items()},
            "trace": res.spans}


@app.get("/files/{name}")
def files(name: str):
    if not re.fullmatch(r"[a-z0-9_-]{1,60}\.(step|stl|png)", name) or not (OUT_DIR / name).is_file():
        raise HTTPException(404, "not found")
    return FileResponse(OUT_DIR / name)
