import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import check_env


def completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(check_env, "results", [])
    monkeypatch.setattr(check_env.shutil, "which", lambda name, **kw: "/usr/bin/" + name)
    monkeypatch.setattr(check_env, "msvc_env", lambda: {})
    monkeypatch.setitem(sys.modules, "pybind11", SimpleNamespace(get_cmake_dir=lambda: "."))
    return monkeypatch


def fake_run(env, cmake_version, build):
    def run(cmd, *args, **kwargs):
        return cmake_version if "--version" in cmd else build

    env.setattr(check_env.subprocess, "run", run)


def test_cmake_version_empty_stdout_reports_failure(env):
    fake_run(env, completed(), completed())
    check_env.check_cpp()
    assert check_env.results == [("cmake", False, True)]


def test_build_failure_without_output_reports_failure(env):
    fake_run(env, completed(stdout="cmake version 3.30.0\n"), completed(returncode=1))
    check_env.check_cpp()
    assert check_env.results == [("cmake", True, True), ("pybind11 hello build", False, True)]


def test_missing_pybind11_reports_failure(env, capsys):
    fake_run(env, completed(stdout="cmake version 3.30.0\n"), completed())
    env.setitem(sys.modules, "pybind11", None)
    check_env.check_cpp()
    assert check_env.results == [("cmake", True, True), ("pybind11", False, True)]
    assert "[FAIL] pybind11: not installed: pip install pybind11" in capsys.readouterr().out


def test_cmake_version_is_reported(env, capsys):
    fake_run(env, completed(stdout="cmake version 3.30.0\nextra\n"), completed(returncode=1))
    check_env.check_cpp()
    assert "[OK  ] cmake: cmake version 3.30.0" in capsys.readouterr().out


def test_build_failure_reports_last_line(env, capsys):
    fake_run(env, completed(stdout="cmake version 3.30.0\n"), completed(returncode=1, stderr="first\nlast error\n"))
    check_env.check_cpp()
    assert "[FAIL] pybind11 hello build: last error" in capsys.readouterr().out
