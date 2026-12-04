import sys
from pathlib import Path

import pytest
import yaml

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
