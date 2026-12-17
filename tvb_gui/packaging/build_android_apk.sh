#!/usr/bin/env bash
# End-to-end Android build for TVB Studio:
#   Builds tvb_gui_core (via Android NDK CMake) + libtvb_studio_jni.so + TVBStudioAndroid APK.
#
# Usage:
#   ./tvb_gui/packaging/build_android_apk.sh                  # debug APK (arm64-v8a + x86_64)
#   ./tvb_gui/packaging/build_android_apk.sh release          # release APK (arm64-v8a, minified)
#   TVB_ABIS=x86_64 ./tvb_gui/packaging/build_android_apk.sh  # single-ABI fast emulator build
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GUI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ANDROID_DIR="$GUI_DIR/android"
MODE="${1:-debug}"
ABIS="${TVB_ABIS:-arm64-v8a,x86_64}"
VULKAN_SWEEP="${TVB_VULKAN_SWEEP:-ON}"

if [[ -z "${ANDROID_HOME:-}" && -d "$HOME/Android/Sdk" ]]; then
  export ANDROID_HOME="$HOME/Android/Sdk"
fi
if [[ -z "${JAVA_HOME:-}" && -d "$HOME/Android/jdk-21" ]]; then
  export JAVA_HOME="$HOME/Android/jdk-21"
fi

cd "$ANDROID_DIR"
if [[ "$MODE" == "release" ]]; then
  ./gradlew assembleRelease "-Ptvb.vulkanSweep=$VULKAN_SWEEP"
  echo "==> Built: $ANDROID_DIR/app/build/outputs/apk/release/"
else
  ./gradlew testDebugUnitTest assembleDebug "-Ptvb.abis=$ABIS" "-Ptvb.vulkanSweep=$VULKAN_SWEEP"
  echo "==> Built: $ANDROID_DIR/app/build/outputs/apk/debug/app-debug.apk"
fi
