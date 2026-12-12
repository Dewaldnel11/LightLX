#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}/.."
SCRATCH="$(mktemp -d /private/tmp/lightlx-swift-tests.XXXXXX)"
CACHE="$(mktemp -d /private/tmp/lightlx-swift-clang-cache.XXXXXX)"
trap 'rm -rf "$SCRATCH" "$CACHE"' EXIT

CLANG_MODULE_CACHE_PATH="$CACHE" swift test \
  --disable-sandbox \
  -Xswiftc -disable-sandbox \
  --scratch-path "$SCRATCH" \
  --package-path "$ROOT/macos/LightLXWorkbench"

print "LightLX Swift tests: PASS"
