"""Long-term memory: successful parts, retrieved by embedding similarity.

Each entry = request text + the tool calls that built it. At run time the two
nearest entries are injected into the system prompt as worked examples.
The caller passes the task ids to exclude (in the evaluation: the whole family
of near-duplicate tasks), so a run never sees its own answer.
"""
import json
import math
from pathlib import Path

import ollama

EMBED_MODEL = "nomic-embed-text"


def _cos(a, b):
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm or 1)


def _load(path: Path) -> list[dict]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:  # truncated last line after a crash: skip it, keep the rest
            continue
    return entries


class Memory:
    def __init__(self, path: Path, embed=None):
        self.path = path
        self.embed = embed or (lambda text: ollama.embed(model=EMBED_MODEL, input=text).embeddings[0])
        self.entries = _load(path)

    def add(self, task_id: str, request: str, calls: list[dict]) -> None:
        entry = {"task_id": task_id, "request": request, "calls": calls, "embedding": self.embed(request)}
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def search(self, request: str, k: int = 2, exclude: frozenset[str] = frozenset()) -> list[dict]:
        # shortcut: linear scan over all entries; fine for hundreds, use a vector index beyond that.
        candidates = [e for e in self.entries if e["task_id"] not in exclude]
        if not candidates:
            return []
        q = self.embed(request)
        hits, seen = [], set()
        for e in sorted(candidates, key=lambda e: -_cos(q, e["embedding"])):
            if e["task_id"] not in seen:  # one example per task: seeds of the same task are duplicates
                hits.append(e)
                seen.add(e["task_id"])
            if len(hits) == k:
                break
        return hits

    @staticmethod
    def as_prompt(hits: list[dict]) -> str:
        if not hits:
            return ""
        blocks = []
        for h in hits:
            calls = "\n".join(f"  {c['name']}({json.dumps(c['args'])})" for c in h["calls"])
            blocks.append(f"Request: {h['request']}\nTool calls that built it:\n{calls}")
        return "Similar parts built successfully before (examples, adapt the numbers):\n\n" + "\n\n".join(blocks)
