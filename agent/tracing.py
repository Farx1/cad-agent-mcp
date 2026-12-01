"""JSON Lines traces: one span per LLM call and per tool call."""
import json
import time
from pathlib import Path


class Tracer:
    def __init__(self, path: Path | None, run_id: str):
        self.path, self.run_id, self.step = path, run_id, 0
        self.spans: list[dict] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")

    def span(self, type_: str, name: str, latency_ms: float, ok: bool = True, **fields) -> dict:
        s = {"run_id": self.run_id, "step": self.step, "type": type_, "name": name,
             "latency_ms": round(latency_ms, 1), "ok": ok, "ts": time.time(), **fields}
        self.spans.append(s)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(s, default=str) + "\n")
        return s
