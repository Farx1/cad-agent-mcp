"""Build geomcheck, run ctest, copy the compiled module into geomcheck/ (so `import geomcheck` works from the repo root).

Run: .venv\\Scripts\\python scripts\\build_geomcheck.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import pybind11

sys.path.insert(0, str(Path(__file__).parent))
from check_env import msvc_env  # noqa: E402

PKG = Path(__file__).resolve().parent.parent / "geomcheck"
BUILD = PKG / "build"


def main() -> int:
    env = msvc_env() if sys.platform == "win32" else None
    if sys.platform == "win32" and env is None:
        print("no working vcvars64.bat + cl.exe: install VS Build Tools 2022 (C++ workload)")
        return 1
    steps = [
        ["cmake", "-S", str(PKG), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
         f"-Dpybind11_DIR={pybind11.get_cmake_dir()}", f"-DPython_EXECUTABLE={sys.executable}"],
        ["cmake", "--build", str(BUILD), "--config", "Release"],  # --config/-C: needed by multi-config generators
        ["ctest", "--test-dir", str(BUILD), "-C", "Release", "--output-on-failure"],
    ]
    for cmd in steps:
        rc = subprocess.run(cmd, env=env).returncode
        if rc:
            return rc
    mods = [*BUILD.rglob("_geomcheck*.pyd"), *BUILD.rglob("_geomcheck*.so")]
    if not mods:
        print("no compiled _geomcheck module found")
        return 1
    mod = max(mods, key=lambda p: p.stat().st_mtime)  # newest: a stale Debug build may sit beside Release
    shutil.copy2(mod, PKG / mod.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
