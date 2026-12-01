#!/usr/bin/env bash
# Tests + lint with the project's venv. Output: "OK <n> | ruff clean" or "FAIL" + failing lines.
# Usage: bash scripts/run_tests.sh [path]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# The venv lives at the main checkout root; a git worktree shares it.
MAIN="$(cd "$ROOT" && cd "$(git rev-parse --git-common-dir)/.." 2>/dev/null && pwd)"
PY=""
for cand in "$ROOT/.venv/Scripts/python.exe" "$ROOT/.venv/bin/python" "$MAIN/.venv/Scripts/python.exe" "$MAIN/.venv/bin/python"; do
  [ -x "$cand" ] && PY="$cand" && break
done
PY="${PY:-python}"

cd "$ROOT"
out="$("$PY" -m pytest ${1:+"$1"} -q --no-header 2>&1)"; code=$?
if [ "$code" -ne 0 ]; then
  echo "FAIL"
  printf '%s\n' "$out" | grep -E '^(FAILED|ERROR|E )' | head -n 20
  exit 1
fi
n="$(printf '%s' "$out" | grep -Eo '[0-9]+ passed' | head -1 | grep -Eo '[0-9]+')"
if "$PY" -m ruff check . --output-format=concise >/dev/null 2>&1; then
  echo "OK ${n:-?} | ruff clean"
else
  echo "OK ${n:-?} | RUFF:"; "$PY" -m ruff check . --output-format=concise | head -n 10
fi
