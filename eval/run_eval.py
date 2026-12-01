"""Run tasks x seeds x configurations, append one JSON line per run to results/runs.jsonl.

Resumable: a (config, task, seed) already in the file is skipped, except crashes (retried).
Memory protocol: the memory bank is filled only by successful runs of the
baseline config, and a run never retrieves entries of its own task family
(`family` in tasks.yaml groups near-duplicate prompts).

Run: python -m eval.run_eval --configs qwen2.5-7b qwen2.5-7b+memory --seeds 3
"""
import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import anyio
import yaml

from agent.memory import Memory
from agent.runner import RunConfig, run_task
from eval.checks import build_reference, check

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BASELINE = "qwen2.5-7b"
CONFIGS = {
    BASELINE: RunConfig(model="qwen2.5:7b"),
    "qwen2.5-7b+memory": RunConfig(model="qwen2.5:7b"),  # memory attached at run time
    "qwen2.5-7b-no-retry": RunConfig(model="qwen2.5:7b", retries=0),
    "ministral-3": RunConfig(model="ministral-3"),
}


def summarize(spans: list[dict]) -> dict:
    llm = [s for s in spans if s["type"] == "llm"]
    tools = [s for s in spans if s["type"] == "tool"]
    return {
        "n_llm": len(llm), "n_tool": len(tools), "n_tool_err": sum(not s["ok"] for s in tools),
        "tokens_in": sum(s.get("tokens_in") or 0 for s in llm), "tokens_out": sum(s.get("tokens_out") or 0 for s in llm),
        "llm_ms": [s["latency_ms"] for s in llm], "tool_ms": [s["latency_ms"] for s in tools],
        "tool_errors": [s["error"] for s in tools if not s["ok"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", help="task ids or levels (easy/medium/hard); default all")
    ap.add_argument("--out", type=Path, default=RESULTS / "runs.jsonl")
    args = ap.parse_args()

    tasks = yaml.safe_load((ROOT / "eval" / "tasks.yaml").read_text(encoding="utf-8"))
    if args.tasks:
        tasks = [t for t in tasks if t["id"] in args.tasks or t["level"] in args.tasks]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r["config"], r["task"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines())
                if r["failure"] != "crash"}
    memory = Memory(args.out.parent / "memory_bank.jsonl")
    references = {t["id"]: build_reference(t["reference"]) for t in tasks}
    all_tasks = yaml.safe_load((ROOT / "eval" / "tasks.yaml").read_text(encoding="utf-8"))
    family = {t["id"]: frozenset(u["id"] for u in all_tasks if u.get("family", u["id"]) == t.get("family", t["id"]))
              for t in all_tasks}

    for name in args.configs:
        for seed in range(args.seeds):
            for t in tasks:
                if (name, t["id"], seed) in done:
                    continue
                # One sampling seed per (task, seed): with the same seed for every task, all tasks share one random
                # stream and their failures correlate (v2: seed 1 gave 2/30 vs 12/30 for seeds 0 and 2).
                run_seed = int(hashlib.sha256(f"{t['id']}:{seed}".encode()).hexdigest()[:8], 16)
                cfg = replace(CONFIGS[name], seed=run_seed, memory_exclude=family[t["id"]],
                              memory=memory if name.endswith("+memory") else None)
                t0 = time.perf_counter()
                try:
                    res = anyio.run(run_task, t["prompts"], cfg)
                    agent_s = time.perf_counter() - t0
                    row = {"run_id": res.run_id, "stop_reason": res.stop_reason, "agent_s": round(agent_s, 2),
                           **summarize(res.spans), **check(res.state, res.files, references[t["id"]])}
                    if name == BASELINE and row["success"]:
                        memory.add(t["id"], " ".join(t["prompts"]), res.calls)
                except Exception as e:  # infrastructure failure: recorded, never hidden, retried on resume
                    while isinstance(e, BaseExceptionGroup):  # anyio task groups wrap the real error
                        e = e.exceptions[0]
                    row = {"run_id": None, "stop_reason": f"crash: {type(e).__name__}: {str(e)[:200]}", "success": False,
                           "failure": "crash"}
                row = {"config": name, "model": cfg.model, "task": t["id"], "level": t["level"], "seed": seed,
                       "sampling_seed": run_seed,
                       "wall_s": round(time.perf_counter() - t0, 2), **row}
                with args.out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"{name:22} seed {seed} {t['id']:24} {'PASS' if row['success'] else 'FAIL ' + str(row['failure']):18}"
                      f" {row['stop_reason']:16} {row['wall_s']:6.1f} s", flush=True)


if __name__ == "__main__":
    main()
