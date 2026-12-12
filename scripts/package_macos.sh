#!/bin/zsh
set -euo pipefail

ROOT="${0:A:h}/.."
OUT="${1:-$ROOT/dist}"
APP="$OUT/LightLX.app"
RUNTIME="${LIGHTLX_PYTHON_RUNTIME:-}"
WHEELHOUSE="${LIGHTLX_WHEELHOUSE:-}"
IDENTITY="${LIGHTLX_SIGNING_IDENTITY:-}"

if [[ -z "$RUNTIME" || ! -x "$RUNTIME/bin/python3" ]]; then
  print -u2 "Set LIGHTLX_PYTHON_RUNTIME to a self-contained arm64 Python 3.12 runtime."
  exit 2
fi
if [[ -z "$WHEELHOUSE" || ! -d "$WHEELHOUSE" ]]; then
  print -u2 "Set LIGHTLX_WHEELHOUSE to the locked arm64 wheelhouse."
  exit 2
fi

mkdir -p "$OUT"
BUILD_CACHE="$OUT/.build-cache"
mkdir -p "$BUILD_CACHE/clang-modules" "$BUILD_CACHE/swiftpm-modules"
export CLANG_MODULE_CACHE_PATH="$BUILD_CACHE/clang-modules"
export SWIFTPM_MODULECACHE_OVERRIDE="$BUILD_CACHE/swiftpm-modules"
FRAMEWORK=""
if swift build --disable-sandbox --package-path "$ROOT/macos/LightLXWorkbench" --configuration release; then
  BIN="$ROOT/macos/LightLXWorkbench/.build/arm64-apple-macosx/release/LightLXWorkbenchApp"
  [[ -x "$BIN" ]] || BIN="$ROOT/macos/LightLXWorkbench/.build/release/LightLXWorkbenchApp"
else
  DIRECT="$OUT/.swift-direct"
  mkdir -p "$DIRECT"
  mkdir -p "$DIRECT/module-cache"
  swiftc -emit-module -emit-library -O -module-name LightLXWorkbenchCore \
    -module-cache-path "$DIRECT/module-cache" \
    -o "$DIRECT/libLightLXWorkbenchCore.dylib" \
    -emit-module-path "$DIRECT/LightLXWorkbenchCore.swiftmodule" \
    "$ROOT"/macos/LightLXWorkbench/Sources/LightLXWorkbenchCore/*.swift
  BIN="$DIRECT/LightLXWorkbenchApp"
  swiftc -O -module-name LightLXWorkbenchApp \
    -module-cache-path "$DIRECT/module-cache" \
    -I "$DIRECT" -L "$DIRECT" -lLightLXWorkbenchCore \
    -Xlinker -rpath -Xlinker '@loader_path/../Frameworks' \
    "$ROOT"/macos/LightLXWorkbench/Sources/LightLXWorkbenchApp/*.swift -o "$BIN"
  FRAMEWORK="$DIRECT/libLightLXWorkbenchCore.dylib"
fi

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources/python" "$APP/Contents/Resources/wheels" "$APP/Contents/Resources/licenses"
cp "$BIN" "$APP/Contents/MacOS/LightLXWorkbenchApp"
if [[ -n "$FRAMEWORK" ]]; then
  cp "$FRAMEWORK" "$APP/Contents/Frameworks/"
  install_name_tool -id '@rpath/libLightLXWorkbenchCore.dylib' "$APP/Contents/Frameworks/libLightLXWorkbenchCore.dylib"
  install_name_tool -change "$FRAMEWORK" '@rpath/libLightLXWorkbenchCore.dylib' "$APP/Contents/MacOS/LightLXWorkbenchApp"
fi
if [[ -f "$ROOT/lightlx/csrc/fastio.c" ]] && command -v clang >/dev/null 2>&1; then
  clang -O3 -shared -fPIC -arch arm64 "$ROOT/lightlx/csrc/fastio.c" -o "$APP/Contents/Frameworks/liblightlx_fastio.dylib"
fi
cp -R "$RUNTIME"/* "$APP/Contents/Resources/python/"
cp -R "$WHEELHOUSE"/* "$APP/Contents/Resources/wheels/"
mkdir -p "$APP/Contents/Resources/python/site-packages"
LOCKFILE="$ROOT/packaging/requirements-arm64-py312.lock"
PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1 \
  "$RUNTIME/bin/python3" -m pip install \
  --ignore-installed --no-index --find-links "$WHEELHOUSE" \
  --target "$APP/Contents/Resources/python/site-packages" -r "$LOCKFILE"
cp -R "$ROOT/lightlx" "$APP/Contents/Resources/python/site-packages/"
cp "$ROOT/pyproject.toml" "$ROOT/requirements.txt" "$APP/Contents/Resources/"
cp "$ROOT/LICENSE" "$APP/Contents/Resources/licenses/LightLX-LICENSE"
PYTHONNOUSERSITE=1 PYTHONPATH="$APP/Contents/Resources/python/site-packages" \
  "$APP/Contents/Resources/python/bin/python3" -c \
  'import importlib.util; required=("huggingface_hub","mlx","mlx_lm","numpy","tokenizers","transformers","lightlx"); missing=[name for name in required if importlib.util.find_spec(name) is None]; assert not missing, f"missing bundled imports: {missing}"'
# The launched worker disables bytecode writes so the signed bundle remains
# immutable. Remove build-time bytecode before sealing the resources.
find "$APP/Contents/Resources/python" -type f -name '*.pyc' -delete
find "$APP/Contents/Resources/python" -type d -name '__pycache__' -empty -delete
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleDisplayName</key><string>LightLX</string>
<key>CFBundleExecutable</key><string>LightLXWorkbenchApp</string>
<key>CFBundleIdentifier</key><string>com.lightlx.workbench</string>
<key>CFBundleName</key><string>LightLX</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>LSArchitecturePriority</key><array><string>arm64</string></array>
</dict></plist>
PLIST

# Downloaded runtimes can carry provenance attributes that invalidate a bundle
# signature after their files are copied into the app.
xattr -cr "$APP"
# Finder can attach an otherwise-empty FinderInfo record to a new .app. The
# signing tool rejects it even when recursive attribute cleanup leaves it.
xattr -d com.apple.FinderInfo "$APP" 2>/dev/null || true

if [[ -n "$IDENTITY" ]]; then
  if [[ -f "$APP/Contents/Frameworks/liblightlx_fastio.dylib" ]]; then
    codesign --force --options runtime --timestamp --sign "$IDENTITY" "$APP/Contents/Frameworks/liblightlx_fastio.dylib"
  fi
  codesign --force --options runtime --timestamp --sign "$IDENTITY" "$APP/Contents/Resources/python/bin/python3" 2>/dev/null || true
  codesign --force --options runtime --timestamp --sign "$IDENTITY" "$APP/Contents/MacOS/LightLXWorkbenchApp"
  codesign --force --deep --options runtime --timestamp --sign "$IDENTITY" "$APP"
else
  # A coherent ad-hoc signature makes local development artifacts launchable
  # and strictly verifiable without pretending they are release-signed.
  codesign --force --deep --sign - "$APP"
fi
# Signing may recreate an empty FinderInfo record on the bundle root. It is not
# part of the signature and must be absent for strict verification.
xattr -d com.apple.FinderInfo "$APP" 2>/dev/null || true
print "Packaged $APP"
