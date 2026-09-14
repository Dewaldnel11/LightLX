#!/bin/zsh
set -euo pipefail

RUNTIME="${LIGHTLX_PYTHON_RUNTIME:-}"
WHEELHOUSE="${LIGHTLX_WHEELHOUSE:-}"
IDENTITY="${LIGHTLX_SIGNING_IDENTITY:-}"

fail=0
if [[ -z "$RUNTIME" || ! -x "$RUNTIME/bin/python3" ]]; then print -u2 "FAIL: LIGHTLX_PYTHON_RUNTIME/bin/python3 is missing"; fail=1; fi
if [[ -z "$WHEELHOUSE" || ! -d "$WHEELHOUSE" ]]; then print -u2 "FAIL: LIGHTLX_WHEELHOUSE is missing"; fail=1; fi
if [[ -n "$WHEELHOUSE" && -d "$WHEELHOUSE" && -z "$(find "$WHEELHOUSE" -type f -name '*.whl' -print -quit)" ]]; then print -u2 "FAIL: LIGHTLX_WHEELHOUSE contains no wheels"; fail=1; fi
if [[ -n "$RUNTIME" && -x "$RUNTIME/bin/python3" ]]; then
  archs=$(file "$RUNTIME/bin/python3")
  [[ "$archs" == *arm64* ]] || { print -u2 "FAIL: Python runtime is not arm64: $archs"; fail=1; }
  version=$("$RUNTIME/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  [[ "$version" == "3.12" ]] || { print -u2 "FAIL: Python runtime must be 3.12, got $version"; fail=1; }
  if ! "$RUNTIME/bin/python3" -m pip --version >/dev/null 2>&1; then
    print -u2 "FAIL: bundled runtime has no usable pip installer"
    fail=1
  fi
fi
LOCKFILE="${0:A:h}/../packaging/requirements-arm64-py312.lock"
if [[ -f "$LOCKFILE" && -n "$WHEELHOUSE" && -d "$WHEELHOUSE" ]]; then
  while IFS= read -r requirement; do
    [[ -z "$requirement" || "$requirement" == \#* ]] && continue
    name="${requirement%%==*}"
    normalized="${name:l}"
    normalized="${normalized//-/_}"
    if ! find "$WHEELHOUSE" -type f -iname "${normalized}-*.whl" -print -quit | grep -q .; then
      print -u2 "FAIL: wheelhouse is missing $name"
      fail=1
    fi
  done < "$LOCKFILE"
fi
if [[ -z "$IDENTITY" ]]; then print -u2 "FAIL: LIGHTLX_SIGNING_IDENTITY is not set"; fail=1; fi
if ! xcrun --find notarytool >/dev/null 2>&1; then print -u2 "FAIL: notarytool unavailable"; fail=1; fi
if (( fail )); then exit 2; fi
print "release preflight: PASS"
