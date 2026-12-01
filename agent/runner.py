"""Agent loop: local LLM (Ollama) <-> CAD MCP server.

The LLM only sees the typed CAD tools. The runner itself opens the part,
exports the result and enforces the reliability rules:
  - max_steps LLM calls per user turn,
  - a timeout on every tool call,
  - at most `retries` consecutive failed tool calls (errors are fed back to the LLM),
  - stop when the same failing call is repeated (loop).

Run: python -m agent.runner "plate 100x60x5 mm with 4 M6 holes 10 mm from the edges"
"""
import argparse
import json
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import ollama
from mcp.client.client import Client, StdioServerParameters

from agent.memory import Memory
from agent.tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent
LLM_TOOLS = {"box", "cylinder", "hole", "hole_grid", "hole_circle", "fillet", "chamfer", "boolean", "measure", "undo"}

SYSTEM = """You are a CAD agent. You build mechanical parts only by calling the provided tools.
A new empty part is already open. Units are millimetres.
Conventions:
- box(length, width, height, x, y, z): (x, y, z) is the minimum corner; length is along X, width along Y.
- cylinder(diameter, height, x, y, z): (x, y, z) is the centre of the base circle; axis is Z.
- hole, hole_grid and hole_circle drill from the top face downwards; omit depth for a through hole;
  thread="M6" gives the ISO 273 clearance diameter.
- To add material to a part, create it as a new body (body="b2") then boolean(op="union", tool="b2").
- fillet/chamfer edges: "vertical", "top", "bottom" or "all".
Every tool returns the measured state (volume, bounding box, cylindrical faces). Check it against the request.
If a tool returns an error, read it and fix the arguments. Use undo to remove the last operation.
When the part matches the request, answer with one short sentence and no tool call."""


@dataclass
class RunConfig:
    model: str = "qwen2.5:7b"
    seed: int = 0
    temperature: float = 0.5  # > 0 so that seeds give independent samples
    max_steps: int = 15
    tool_timeout_s: float = 60
    retries: int = 2  # 0 = stop at the first failed tool call (ablation)
    memory: Memory | None = None
    memory_exclude: frozenset[str] = frozenset()  # task ids never retrieved (the task itself and its near-duplicates)
    num_ctx: int = 16384  # 3 turns x 15 steps + 2 memory examples overflow 8192


@dataclass
class RunResult:
    run_id: str
    stop_reason: str
    state: dict | None
    calls: list[dict] = field(default_factory=list)  # successful CAD calls, undo applied
    files: dict = field(default_factory=dict)
    spans: list[dict] = field(default_factory=list)


_OLLAMA = ollama.Client(timeout=180)  # a hung model call fails instead of blocking the run forever


def ollama_chat(**kwargs):
    return _OLLAMA.chat(**kwargs)


def _tool_schema(t) -> dict:
    return {"type": "function", "function": {"name": t.name, "description": t.description or "",
                                             "parameters": t.input_schema}}


async def _call(client, name, args, timeout_s):
    with anyio.fail_after(timeout_s):
        res = await client.call_tool(name, args)
    text = res.content[0].text if res.content else ""
    if res.is_error:  # rejected by the MCP layer itself (e.g. wrong argument type): plain text, not our JSON
        return {"ok": False, "error": text or f"{name} failed"}
    return json.loads(text)


async def run_task(prompts: list[str], cfg: RunConfig, trace_dir: Path | None = ROOT / "traces",
                   server=None, chat=ollama_chat) -> RunResult:
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    tracer = Tracer(trace_dir / f"{run_id}.jsonl" if trace_dir else None, run_id)
    server = server or StdioServerParameters(command=sys.executable, args=["-m", "cadmcp.server"], cwd=str(ROOT))
    result = RunResult(run_id, "done", None)

    async with Client(server) as client:
        tools = [_tool_schema(t) for t in (await client.list_tools()).tools if t.name in LLM_TOOLS]
        opened = await _call(client, "new_part", {"name": run_id.lower()}, cfg.tool_timeout_s)
        if not opened["ok"]:
            raise RuntimeError(opened["error"])

        system = SYSTEM
        if cfg.memory:
            t0 = time.perf_counter()
            hits = cfg.memory.search(" ".join(prompts), k=2, exclude=cfg.memory_exclude)
            tracer.span("memory", "search", (time.perf_counter() - t0) * 1000, hits=[h["task_id"] for h in hits])
            if hits:
                system += "\n\n" + Memory.as_prompt(hits)
        messages = [{"role": "system", "content": system}]
        errors_in_row, history = 0, []

        for prompt in prompts:
            messages.append({"role": "user", "content": prompt})
            acted = nudged = False
            for _ in range(cfg.max_steps):
                tracer.step += 1
                t0 = time.perf_counter()
                try:
                    # The Ollama client is synchronous: run it in a worker thread so the event loop (MCP client,
                    # FastAPI) stays responsive.
                    resp = await anyio.to_thread.run_sync(lambda: chat(
                        model=cfg.model, messages=messages, tools=tools,
                        options={"seed": cfg.seed, "temperature": cfg.temperature, "num_ctx": cfg.num_ctx}))
                except ollama.ResponseError as e:
                    # Ollama could not parse the model's tool call (e.g. ministral-3 writing `hole(d=10)` as text):
                    # a model error, fed back like a tool error instead of killing the run.
                    tracer.span("llm", cfg.model, (time.perf_counter() - t0) * 1000, ok=False, error=str(e)[:300])
                    messages.append({"role": "user", "content": f"Your last tool call could not be parsed ({e.error}). "
                                     "Call the tools with JSON arguments, one tool at a time."})
                    errors_in_row += 1
                    if errors_in_row > cfg.retries:
                        result.stop_reason = "too_many_errors" if cfg.retries else "error_no_retry"
                        break
                    continue
                tracer.span("llm", cfg.model, (time.perf_counter() - t0) * 1000,
                            tokens_in=resp.prompt_eval_count, tokens_out=resp.eval_count,
                            n_tool_calls=len(resp.message.tool_calls or []))
                messages.append(resp.message)
                if not resp.message.tool_calls:
                    if acted or nudged:
                        break
                    # Answered in prose without touching the part: remind once, then accept the answer.
                    nudged = True
                    messages.append({"role": "user", "content": "You have not called any tool for this request. "
                                     "Build or modify the part with the tools now."})
                    continue
                acted = True
                for tc in resp.message.tool_calls:
                    name, args = tc.function.name, dict(tc.function.arguments)
                    t0 = time.perf_counter()
                    if name not in LLM_TOOLS:
                        out = {"ok": False, "error": f"unknown tool {name!r}; available: {sorted(LLM_TOOLS)}"}
                    else:
                        try:
                            out = await _call(client, name, args, cfg.tool_timeout_s)
                        except TimeoutError:
                            out = {"ok": False, "error": f"{name} timed out after {cfg.tool_timeout_s:g} s"}
                    tracer.span("tool", name, (time.perf_counter() - t0) * 1000, ok=out["ok"],
                                args=args, error=out.get("error"))
                    messages.append({"role": "tool", "content": json.dumps(out), "tool_name": name})
                    sig = (name, json.dumps(args, sort_keys=True))
                    if out["ok"]:
                        errors_in_row = 0
                        if name == "undo" and result.calls:
                            result.calls.pop()
                        elif name not in ("undo", "measure"):
                            result.calls.append({"name": name, "args": args})
                    else:
                        errors_in_row += 1
                    history.append((sig, out["ok"]))
                    if history[-3:] == [(sig, False)] * 3:
                        result.stop_reason = "loop"
                    elif errors_in_row > cfg.retries:
                        result.stop_reason = "too_many_errors" if cfg.retries else "error_no_retry"
                    if result.stop_reason != "done":
                        break
                if result.stop_reason != "done":
                    break
            else:
                result.stop_reason = "max_steps"
            if result.stop_reason != "done":
                break

        try:
            result.state = (await _call(client, "measure", {}, cfg.tool_timeout_s))["state"]
            if result.state["bodies"]:
                for fmt in ("step", "stl", "png"):
                    out = await _call(client, "export", {"fmt": fmt}, cfg.tool_timeout_s)
                    if out["ok"]:
                        result.files[fmt] = out["path"]
        except (TimeoutError, ValueError, KeyError) as e:  # keep the spans of the run even if finalizing fails
            result.stop_reason = f"finalize_error: {type(e).__name__}"
    result.spans = tracer.spans
    return result


def main():
    ap = argparse.ArgumentParser(description="Build a part from a text request with a local LLM.")
    ap.add_argument("prompt", nargs="+", help="one or more user turns")
    ap.add_argument("--model", default=RunConfig.model)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = anyio.run(lambda: run_task(args.prompt, RunConfig(model=args.model, seed=args.seed)))
    llm = [s for s in res.spans if s["type"] == "llm"]
    tools = [s for s in res.spans if s["type"] == "tool"]
    print(f"run {res.run_id}: {res.stop_reason}, {len(llm)} LLM calls, {len(tools)} tool calls "
          f"({sum(not s['ok'] for s in tools)} failed), "
          f"{sum(s['tokens_in'] or 0 for s in llm)} tokens in / {sum(s['tokens_out'] or 0 for s in llm)} out")
    for s in tools:
        print(f"  {'ok ' if s['ok'] else 'ERR'} {s['name']}({json.dumps(s['args'])})" + (f" -> {s['error']}" if not s['ok'] else ""))
    for n, b in (res.state or {}).get("bodies", {}).items():
        print(f"  body {n}: volume {b['volume']} mm3, bbox {b['bbox_size']}, {b['cylindrical_faces']} cylindrical faces")
    print(f"  files: {res.files}\n  trace: traces/{res.run_id}.jsonl")


if __name__ == "__main__":
    main()
