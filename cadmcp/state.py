"""Session state: the feature tree is the source of truth.

Geometry is rebuilt by replaying the features, so undo = drop the last feature
and replay, and persistence = store the feature list as JSON in SQLite.
"""
import json
import sqlite3
from contextlib import closing

from pydantic import ValidationError

from cadmcp.tools import OPS, ToolError, measure_body


def _validation_message(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, err['loc'])) or 'params'}: {err['msg']}" for err in e.errors())


def replay(features: list[dict]) -> dict:
    bodies = {}
    for f in features:
        model, fn = OPS[f["op"]]
        bodies = fn(bodies, model(**f["params"]))
    return bodies


class Session:
    def __init__(self, name: str = "part", db_path: str | None = None):
        self.name = name
        self.db_path = db_path
        self.features: list[dict] = []
        self.bodies: dict = {}

    def measure(self) -> dict:
        return {"part": self.name, "features": len(self.features),
                "bodies": {n: measure_body(wp) for n, wp in self.bodies.items()}}

    def apply(self, op: str, params: dict) -> dict:
        if op not in OPS:
            return {"ok": False, "error": f"unknown operation {op!r}; available: {sorted(OPS)}"}
        model, fn = OPS[op]
        try:
            p = model(**params)
            bodies = fn(self.bodies, p)
            for n, wp in bodies.items():
                if not wp.val().isValid() or wp.val().Volume() < 1e-6:
                    raise ToolError(f"{op} would leave body {n!r} invalid or empty; operation rejected")
        except ValidationError as e:
            return {"ok": False, "error": f"invalid arguments for {op}: {_validation_message(e)}"}
        except (ToolError, ValueError) as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # CAD kernel (OCC) errors: report them, never crash the tool call
            return {"ok": False, "error": f"{op} failed in the CAD kernel ({type(e).__name__}: {e}); "
                                         "check the dimensions and positions"}
        features = [*self.features, {"op": op, "params": p.model_dump(exclude_defaults=True)}]
        self.save(features)  # save first: if it raises, memory state is untouched
        self.features, self.bodies = features, bodies
        return {"ok": True, "op": op, "state": self.measure()}

    def undo(self) -> dict:
        if not self.features:
            return {"ok": False, "error": "nothing to undo"}
        features = self.features[:-1]
        bodies = replay(features)
        self.save(features)
        undone = self.features[-1]
        self.features, self.bodies = features, bodies
        return {"ok": True, "undone": undone["op"], "state": self.measure()}

    def save(self, features: list[dict]) -> None:
        if not self.db_path:
            return
        with closing(sqlite3.connect(self.db_path)) as db, db:  # closing() releases the file lock on Windows
            db.execute("CREATE TABLE IF NOT EXISTS parts (name TEXT PRIMARY KEY, features TEXT NOT NULL)")
            db.execute("INSERT OR REPLACE INTO parts VALUES (?, ?)", (self.name, json.dumps(features)))

    @staticmethod
    def _row(name: str, db_path: str):
        with closing(sqlite3.connect(db_path)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS parts (name TEXT PRIMARY KEY, features TEXT NOT NULL)")
            return db.execute("SELECT features FROM parts WHERE name = ?", (name,)).fetchone()

    @staticmethod
    def exists(name: str, db_path: str) -> bool:
        return Session._row(name, db_path) is not None

    @classmethod
    def load(cls, name: str, db_path: str) -> "Session":
        row = cls._row(name, db_path)
        if row is None:
            raise KeyError(f"no saved part named {name!r}")
        s = cls(name, db_path)
        s.features = json.loads(row[0])
        s.bodies = replay(s.features)
        return s
