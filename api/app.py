"""HTTP API: POST /design -> part, independent verification and trace.

Run: uvicorn api.app:app --port 8080
"""
import re
from pathlib import Path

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
# One GPU: one agent run at a time. Extra requests wait instead of piling MCP servers and CAD kernels.
LIMITER = anyio.CapacityLimiter(1)


class DesignRequest(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=5, description="One or more user turns")
    model: str = Field("qwen2.5:7b", pattern=r"^[\w.:-]{1,64}$")
    seed: int = Field(0, ge=0, le=2**31 - 1)


@app.get("/health")
def health():
    return {"ok": True, "geomcheck": geomcheck is not None}


@app.post("/design")
async def design(req: DesignRequest):
    if any(len(p) > 2000 for p in req.prompts):
        raise HTTPException(422, "each prompt must be at most 2000 characters")
    try:
        async with LIMITER:
            res = await run_task(req.prompts, RunConfig(model=req.model, seed=req.seed))
    except Exception as e:  # model missing, Ollama down, MCP server failure: a clean 502, no stack trace
        raise HTTPException(502, f"agent run failed: {type(e).__name__}") from None
    verification = None
    if geomcheck and "stl" in res.files and res.state:
        mesh = geomcheck.load_stl(res.files["stl"])
        cad_volume = sum(b["volume"] for b in res.state["bodies"].values())
        verification = {"watertight": mesh.is_watertight(), "stl_volume": round(mesh.volume(), 3),
                        "cad_volume": cad_volume,
                        "relative_volume_error": abs(mesh.volume() - cad_volume) / cad_volume if cad_volume else None}
    return {"run_id": res.run_id, "stop_reason": res.stop_reason, "state": res.state, "calls": res.calls,
            "verification": verification,
            "files": {fmt: f"/files/{Path(p).name}" for fmt, p in res.files.items()},
            "trace": res.spans}


@app.get("/files/{name}")
def files(name: str):
    # Only server-generated names are served: no path separators, known extensions.
    if not re.fullmatch(r"[a-z0-9_-]{1,60}\.(step|stl|png)", name) or not (OUT_DIR / name).is_file():
        raise HTTPException(404, "not found")
    return FileResponse(OUT_DIR / name)
