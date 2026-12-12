#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}/.."
BUILD="$(mktemp -d /private/tmp/lightlx-swift-typecheck.XXXXXX)"
CACHE="$BUILD/module-cache"
trap 'rm -rf "$BUILD"' EXIT
mkdir -p "$CACHE"

# Keep this check independent of SwiftPM package caches. It is also the path
# used by the release packager when SwiftPM cannot resolve an SDK package.
swiftc -disable-sandbox -emit-module -emit-library \
  -module-name LightLXWorkbenchCore \
  -module-cache-path "$CACHE" \
  -o "$BUILD/libLightLXWorkbenchCore.dylib" \
  -emit-module-path "$BUILD/LightLXWorkbenchCore.swiftmodule" \
  "$ROOT"/macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/*.swift

swiftc -disable-sandbox -typecheck \
  -module-cache-path "$CACHE" \
  -I "$BUILD" \
  "$ROOT"/macos/LightLXWorkbench/Sources/LightLXWorkbenchApp/*.swift

print "macOS Workbench Swift typecheck: PASS"
