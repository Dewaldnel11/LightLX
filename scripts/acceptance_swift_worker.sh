#!/bin/zsh
set -euo pipefail
ROOT="${0:A:h}/.."
BUILD="$(mktemp -d /private/tmp/lightlx-swift-acceptance.XXXXXX)"
trap 'rm -rf "$BUILD"' EXIT
mkdir -p "$BUILD/bin"
swiftc -disable-sandbox -module-name LightLXWorkbenchCore \
  -module-cache-path "$BUILD/module-cache" \
  "$ROOT"/macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/*.swift \
  "$ROOT"/scripts/worker_client_smoke.swift \
  -o "$BUILD/bin/worker-client-smoke"
cd "$ROOT"
"$BUILD/bin/worker-client-smoke"
