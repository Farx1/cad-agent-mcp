"""Environment check for cad-agent-mcp.

Run: .venv\\Scripts\\python scripts\\check_env.py [model ...]
Prints one line per check (OK / FAIL / WARN) and exits 1 if a required check failed.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_MODELS = ["deepseek-r1", "qwen2.5:7b", "ministral-3", "mistral:7b", "llama3"]
EMBED_MODEL = "nomic-embed-text"

results = []  # (name, ok, required)


def report(name, ok, detail="", required=True):
    results.append((name, ok, required))
    tag = "OK  " if ok else ("FAIL" if required else "WARN")
    print(f"[{tag}] {name}: {detail}")


def check_cadquery():
    try:
        import cadquery as cq

        vol = cq.Workplane("XY").box(10, 10, 10).val().Volume()
        report("cadquery box 10x10x10", abs(vol - 1000) < 1e-6, f"volume={vol:.6f}")
    except Exception as e:
        report("cadquery box 10x10x10", False, repr(e))


# One fake CAD tool: enough to see whether the model emits a structured tool call.
BOX_TOOL = {
    "type": "function",
    "function": {
        "name": "box",
        "description": "Create a rectangular box. Dimensions in millimetres.",
        "parameters": {
            "type": "object",
            "properties": {
                "length": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"},
            },
            "required": ["length", "width", "height"],
        },
    },
}


def check_ollama(models):
    try:
        import ollama

        installed = [m.model for m in ollama.list().models]
    except Exception as e:
        report("ollama server", False, f"{e!r} (start it with `ollama serve`)")
        return
    report("ollama server", True, f"{len(installed)} models")

    def is_installed(name):
        # "llama3" matches "llama3:latest"
        return any(m == name or m.split(":")[0] == name for m in installed)

    has_embed = is_installed(EMBED_MODEL)
    report(f"embedding model {EMBED_MODEL}", has_embed,
           "installed" if has_embed else f"missing: ollama pull {EMBED_MODEL}")

    tool_models = []
    for model in models:
        if not is_installed(model):
            report(f"tool call {model}", False, "not installed", required=False)
            continue
        try:
            resp = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": "Create a box 40 mm long, 20 mm wide, 5 mm high."}],
                tools=[BOX_TOOL],
                options={"temperature": 0, "seed": 0},
            )
            calls = resp.message.tool_calls or []
            ok = bool(calls) and calls[0].function.name == "box"
            detail = (f"{calls[0].function.name}({dict(calls[0].function.arguments)})"
                      if calls else "no tool call in answer")
        except Exception as e:
            ok, detail = False, repr(e)[:120]
        report(f"tool call {model}", ok, detail, required=False)
        if ok:
            tool_models.append(model)

    report("at least one local model with tool calls", bool(tool_models),
           ", ".join(tool_models) or "none: ollama pull qwen3:8b")


HELLO_CPP = """
#include <pybind11/pybind11.h>
int add(int a, int b) { return a + b; }
PYBIND11_MODULE(hello, m) { m.def("add", &add); }
"""

HELLO_CMAKE = """
cmake_minimum_required(VERSION 3.18)
project(hello LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(hello hello.cpp)
"""


def msvc_env():
    """Environment of a 'x64 Native Tools' prompt, so CMake's NMake generator finds cl.exe.

    Works even when Visual Studio is not registered (no vswhere), where CMake's
    "Visual Studio 17 2022" generator fails. Returns None if no usable cl.exe.
    """
    roots = [Path(r"C:\Program Files\Microsoft Visual Studio"),
             Path(r"C:\Program Files (x86)\Microsoft Visual Studio")]  # Build Tools land here
    # A stray quote in a PATH entry (e.g. `C:\Program Files\WSL"`) makes vcvars64.bat crash.
    clean = {**os.environ, "PATH": os.environ.get("PATH", "").replace('"', "")}
    for vcvars in (v for root in roots for v in root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat")):
        out = subprocess.run(f'"{vcvars}" >nul && set', shell=True, capture_output=True, text=True,
                             env=clean).stdout
        env = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        path = next((v for k, v in env.items() if k.upper() == "PATH"), "")  # "Path" or "PATH"
        if shutil.which("cl", path=path):
            return env
    return None


def check_cpp():
    if not shutil.which("cmake"):
        report("cmake", False, "not on PATH")
        return
    version = subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    report("cmake", True, version)

    import pybind11

    with tempfile.TemporaryDirectory() as tmp:
        src, build = Path(tmp), Path(tmp) / "build"
        (src / "hello.cpp").write_text(HELLO_CPP)
        (src / "CMakeLists.txt").write_text(HELLO_CMAKE)
        env = msvc_env() if sys.platform == "win32" else None
        if sys.platform == "win32" and env is None:
            report("pybind11 hello build (MSVC)", False,
                   "no working vcvars64.bat + cl.exe: install VS Build Tools 2022, workload 'Desktop development with C++'")
            return
        steps = [
            ["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
             f"-Dpybind11_DIR={pybind11.get_cmake_dir()}", f"-DPython_EXECUTABLE={sys.executable}"],
            ["cmake", "--build", str(build)],
        ]
        for cmd in steps:
            p = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if p.returncode != 0:
                report("pybind11 hello build (MSVC)", False, (p.stdout + p.stderr).strip().splitlines()[-1])
                return
        pyd = next(build.rglob("hello*.pyd"), None)
        if pyd is None:
            report("pybind11 hello build (MSVC)", False, "no .pyd produced")
            return
        p = subprocess.run([sys.executable, "-c", "import hello; print(hello.add(2, 3))"],
                           cwd=pyd.parent, capture_output=True, text=True)
        out = p.stdout.strip()
        report("pybind11 hello build (MSVC)", out == "5", f"hello.add(2, 3) = {out or p.stderr.strip()}")


if __name__ == "__main__":
    check_cadquery()
    check_ollama(sys.argv[1:] or DEFAULT_MODELS)
    check_cpp()
    failed = [name for name, ok, required in results if required and not ok]
    print(f"\n{len(results)} checks, {len(failed)} required failing: {', '.join(failed) or 'none'}")
    sys.exit(1 if failed else 0)
