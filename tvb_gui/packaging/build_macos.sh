#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-GNinja)
fi
cmake -S "$ROOT" -B "$ROOT/build-macos" "${GEN_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build-macos" -j"$(sysctl -n hw.ncpu)"
ctest --test-dir "$ROOT/build-macos" --output-on-failure
if [ -x "$ROOT/build-macos/tvb-studio" ]; then
  APP="$ROOT/build-macos/TVB Studio.app"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp "$ROOT/build-macos/tvb-studio" "$APP/Contents/MacOS/tvb-studio"
  if [ -f "$ROOT/packaging/TVBStudio.icns" ]; then
    cp "$ROOT/packaging/TVBStudio.icns" "$APP/Contents/Resources/TVBStudio.icns"
  fi
  cat > "$APP/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>tvb-studio</string>
  <key>CFBundleIconFile</key><string>TVBStudio</string>
  <key>CFBundleIdentifier</key><string>org.thevirtualbrain.studio</string>
  <key>CFBundleName</key><string>TVB Studio</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleVersion</key><string>1.0.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
EOF
  otool -L "$APP/Contents/MacOS/tvb-studio"
fi
if [ -x "$ROOT/build-macos/tvb-tui" ]; then
  echo "Built standalone TUI binary: $ROOT/build-macos/tvb-tui"
  otool -L "$ROOT/build-macos/tvb-tui"
fi
