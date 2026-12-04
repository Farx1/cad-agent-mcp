import json
import sys
from pathlib import Path

import pytest
import yaml

from agent.memory import Memory
from agent.runner import RunResult
from eval import run_eval

TASKS = yaml.safe_load((Path(run_eval.ROOT) / "eval" / "tasks.yaml").read_text(encoding="utf-8"))


def run_main(monkeypatch, tmp_path, *tasks):
    built = []
    monkeypatch.setattr(run_eval, "build_reference", lambda ref: built.append(ref))
    monkeypatch.setattr(sys, "argv", ["run_eval", "--seeds", "0", "--out", str(tmp_path / "runs.jsonl"), "--tasks", *tasks])
    run_eval.main()
    return built


def test_unknown_filter_exits_2_and_names_it(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, tmp_path, "e99")
    assert e.value.code == 2
    assert "e99" in capsys.readouterr().err


def test_tasks_yaml_read_once(monkeypatch, tmp_path):
    calls = []
    real = yaml.safe_load
    monkeypatch.setattr(run_eval.yaml, "safe_load", lambda s: calls.append(s) or real(s))
    run_main(monkeypatch, tmp_path, TASKS[0]["id"])
    assert len(calls) == 1


@pytest.mark.parametrize("pick", ["id", "level"])
def test_valid_filter_selects_same_tasks(monkeypatch, tmp_path, pick):
    key = TASKS[0][pick]
    expected = [t["reference"] for t in TASKS if t[pick] == key]
    assert run_main(monkeypatch, tmp_path, key) == expected


def test_read_runs_skips_truncated_blank_and_non_dict(tmp_path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text('{"config": "é"}\n\nnull\n{"config": "a", "ta', encoding="utf-8")
    assert run_eval.read_runs(runs) == [{"config": "é"}]


def test_resume_tolerates_truncated_last_line(tmp_path, monkeypatch):
    out = tmp_path / "runs.jsonl"
    done_row = {"config": run_eval.BASELINE, "task": "e01-plate", "seed": 0, "failure": None}
    out.write_text(json.dumps(done_row) + '\n{"config": "a", "ta', encoding="utf-8")
    calls = []

    async def fake_run_task(prompts, cfg):
        calls.append(cfg.seed)
        return RunResult(run_id="r1", stop_reason="done", state={})

    monkeypatch.setattr(run_eval, "run_task", fake_run_task)
    monkeypatch.setattr(run_eval, "build_reference", lambda spec: None)
    monkeypatch.setattr(run_eval, "check", lambda state, files, reference: {"success": True, "failure": None})
    monkeypatch.setattr(Memory, "add", lambda self, task_id, request, calls: None)
    monkeypatch.setattr(
        sys, "argv",
        ["run_eval", "--configs", run_eval.BASELINE, "--seeds", "2", "--tasks", "e01-plate", "--out", str(out)],
    )

    run_eval.main()

    assert len(calls) == 1
    rows = run_eval.read_runs(out)
    assert [r["seed"] for r in rows] == [0, 1]


def test_memory_failure_keeps_successful_baseline_row(tmp_path, monkeypatch):
    out = tmp_path / "runs.jsonl"

    async def fake_run_task(prompts, cfg):
        return RunResult(run_id="r1", stop_reason="done", state={})

    def failing_add(self, task_id, request, calls):
        raise RuntimeError("embed down")

    monkeypatch.setattr(run_eval, "run_task", fake_run_task)
    monkeypatch.setattr(run_eval, "build_reference", lambda spec: None)
    monkeypatch.setattr(run_eval, "check", lambda state, files, reference: {"success": True, "failure": None})
    monkeypatch.setattr(Memory, "add", failing_add)
    monkeypatch.setattr(
        sys, "argv",
        ["run_eval", "--configs", run_eval.BASELINE, "--seeds", "1", "--tasks", "e01-plate", "--out", str(out)],
    )

    with pytest.raises(RuntimeError, match="embed down"):
        run_eval.main()

    row = json.loads(out.read_text().splitlines()[-1])
    assert row["success"] is True
    assert row["failure"] is None
