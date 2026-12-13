#!/usr/bin/env bash
# End-to-end iOS build for TVB Studio:
#   1. Builds tvb_gui/build-ios/TVBGuiCore.xcframework (iphoneos + iphonesimulator arm64)
#   2. Compiles & links TVBStudioiOS.app for iphoneos (arm64) and iphonesimulator (arm64)
#
# Usage:
#   ./tvb_gui/packaging/build_ios_app.sh              # builds xcframework + device + simulator
#   ./tvb_gui/packaging/build_ios_app.sh --skip-core  # skips xcframework if already built
#   open tvb_gui/ios/TVBStudioiOS.xcodeproj           # open in Xcode to sign & run on device
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GUI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_ROOT="${TVB_IOS_BUILD_ROOT:-$GUI_DIR/build-ios}"
PROJ="$GUI_DIR/ios/TVBStudioiOS.xcodeproj"
CONFIG="${TVB_IOS_BUILD_TYPE:-Release}"

SKIP_CORE=0
for arg in "$@"; do
  case "$arg" in
    --skip-core) SKIP_CORE=1 ;;
  esac
done

if [[ "$SKIP_CORE" -eq 0 || ! -d "$BUILD_ROOT/TVBGuiCore.xcframework" ]]; then
  "$SCRIPT_DIR/build_ios_xcframework.sh"
fi

echo "==> Building TVBStudioiOS.app ($CONFIG, iphoneos arm64)"
xcodebuild \
  -project "$PROJ" \
  -target TVBStudioiOS \
  -configuration "$CONFIG" \
  -sdk iphoneos \
  ARCHS=arm64 \
  ONLY_ACTIVE_ARCH=NO \
  CODE_SIGNING_ALLOWED=NO \
  SYMROOT="$BUILD_ROOT/XcodeBuild" \
  OBJROOT="$BUILD_ROOT/XcodeObj" \
  build

echo "==> Building TVBStudioiOS.app ($CONFIG, iphonesimulator arm64)"
xcodebuild \
  -project "$PROJ" \
  -target TVBStudioiOS \
  -configuration "$CONFIG" \
  -sdk iphonesimulator \
  ARCHS=arm64 \
  ONLY_ACTIVE_ARCH=NO \
  CODE_SIGNING_ALLOWED=NO \
  SYMROOT="$BUILD_ROOT/XcodeBuild" \
  OBJROOT="$BUILD_ROOT/XcodeObj" \
  build

echo "==> Build complete:"
echo "    Device app:    $BUILD_ROOT/XcodeBuild/$CONFIG-iphoneos/TVBStudioiOS.app"
echo "    Simulator app: $BUILD_ROOT/XcodeBuild/$CONFIG-iphonesimulator/TVBStudioiOS.app"
