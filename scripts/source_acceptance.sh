#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}/.."
cd "$ROOT"

python3 -m pytest -q
python3 -m compileall -q lightlx tests scripts
python3 -m lightlx.worker --help >/dev/null
scripts/typecheck_macos.sh
scripts/swift_test_macos.sh
scripts/acceptance_worker.py
scripts/acceptance_swift_worker.sh
git diff --check

print "LightLX source acceptance: PASS"
