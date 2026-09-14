#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}/.."
RUNTIME="${LIGHTLX_PYTHON_RUNTIME:-}"
OUT="${1:-$ROOT/dist/wheelhouse-arm64-py312}"
LOCKFILE="$ROOT/packaging/requirements-arm64-py312.lock"

if [[ -z "$RUNTIME" || ! -x "$RUNTIME/bin/python3" ]]; then
  print -u2 "Set LIGHTLX_PYTHON_RUNTIME to a Python 3.12 arm64 runtime."
  exit 2
fi
if [[ ! -f "$LOCKFILE" ]]; then
  print -u2 "Missing lockfile: $LOCKFILE"
  exit 2
fi

mkdir -p "$OUT"
"$RUNTIME/bin/python3" -m pip download \
  --only-binary=:all: \
  --platform macosx_14_0_arm64 \
  --implementation cp \
  --python-version 312 \
  --dest "$OUT" \
  --requirement "$LOCKFILE"

print "Wheelhouse ready: $OUT"
