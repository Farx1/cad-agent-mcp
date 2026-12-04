import json
import sys

import pytest

from eval import report


def test_main_ignores_truncated_line(monkeypatch, tmp_path):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(json.dumps({"config": "inconnue"}) + '\n{"config": "a", "ta', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["report", "--runs", str(runs)])
    with pytest.raises(SystemExit) as e:
        report.main()
    assert e.value.code == f"no runs in {runs}"


@pytest.mark.parametrize("content", ["", json.dumps({"config": "inconnue"}) + "\n"], ids=["empty", "unknown_config"])
def test_main_exits_1_without_known_runs_and_writes_nothing(monkeypatch, tmp_path, content):
    runs = tmp_path / "runs.jsonl"
    runs.write_text(content, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["report", "--runs", str(runs)])
    with pytest.raises(SystemExit) as e:
        report.main()
    assert e.value.code == f"no runs in {runs}"
    assert list(tmp_path.iterdir()) == [runs]
