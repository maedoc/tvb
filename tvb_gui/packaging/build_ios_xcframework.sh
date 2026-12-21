#!/usr/bin/env bash
# Build TVBGuiCore.xcframework for iOS (iphoneos arm64 + iphonesimulator arm64).
# Produces: tvb_gui/build-ios/TVBGuiCore.xcframework
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GUI_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$GUI_DIR/.." && pwd)"
BUILD_ROOT="${TVB_IOS_BUILD_ROOT:-$GUI_DIR/build-ios}"
DEPLOY_TARGET="${TVB_IOS_DEPLOYMENT_TARGET:-17.0}"
BUILD_TYPE="${TVB_IOS_BUILD_TYPE:-Release}"
PYTHON_BIN="${PYTHON3_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in \
    "$(command -v python3 2>/dev/null || true)" \
    /opt/homebrew/bin/python3 \
    /opt/homebrew/bin/python3.* \
    /opt/homebrew/Frameworks/Python.framework/Versions/*/bin/python3* \
    /usr/local/bin/python3; do
    if [[ -n "$cand" && -x "$cand" ]] && "$cand" -c "import numpy" >/dev/null 2>&1; then
      PYTHON_BIN="$cand"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: python3 with numpy is required to generate TVB model kernels (set PYTHON3_BIN)." >&2
  exit 1
fi
echo "==> Using Python with numpy: $PYTHON_BIN"

GEN_FLAGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_FLAGS=(-G Ninja)
fi

# Reuse already-fetched source trees from build-macos/_deps when present so
# offline / repeated iOS builds do not re-download tarballs from GitHub.
DEPS_CACHE_FLAGS=()
MACOS_DEPS="$GUI_DIR/build-macos/_deps"
if [[ -d "$MACOS_DEPS/sqlite3_amalgamation-src" ]]; then
  DEPS_CACHE_FLAGS+=("-DFETCHCONTENT_SOURCE_DIR_SQLITE3_AMALGAMATION=$MACOS_DEPS/sqlite3_amalgamation-src")
fi
if [[ -d "$MACOS_DEPS/miniz_src-src" ]]; then
  DEPS_CACHE_FLAGS+=("-DFETCHCONTENT_SOURCE_DIR_MINIZ_SRC=$MACOS_DEPS/miniz_src-src")
fi
if [[ -d "$MACOS_DEPS/nlohmann_json-src" ]]; then
  DEPS_CACHE_FLAGS+=("-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=$MACOS_DEPS/nlohmann_json-src")
fi
if [[ -d "$MACOS_DEPS/hdf5_src-src" ]]; then
  DEPS_CACHE_FLAGS+=("-DFETCHCONTENT_SOURCE_DIR_HDF5_SRC=$MACOS_DEPS/hdf5_src-src")
fi

build_slice() {
  local slice_name="$1"   # iphoneos | iphonesimulator
  local sysroot="$2"      # iphoneos | iphonesimulator
  local archs="$3"        # arm64
  local slice_dir="$BUILD_ROOT/$slice_name"
  local sdk_path
  sdk_path="$(xcrun --sdk "$sysroot" --show-sdk-path)"

  echo "==> Configuring $slice_name ($archs, iOS $DEPLOY_TARGET, $BUILD_TYPE)"
  cmake -S "$GUI_DIR" -B "$slice_dir" \
    "${GEN_FLAGS[@]}" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DCMAKE_SYSTEM_NAME=iOS \
    -DCMAKE_OSX_SYSROOT="$sdk_path" \
    -DCMAKE_OSX_ARCHITECTURES="$archs" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPLOY_TARGET" \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY \
    -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO \
    -DPython3_EXECUTABLE="$PYTHON_BIN" \
    -DTVB_BUILD_GUI=OFF \
    -DTVB_BUILD_TUI=OFF \
    -DTVB_GUI_BUILD_TESTS=OFF \
    -DTVB_CPP_MULTI_ISA=OFF \
    -DHDF5_ENABLE_Z_LIB_SUPPORT=ON \
    "${DEPS_CACHE_FLAGS[@]}"

  echo "==> Building tvb_gui_core for $slice_name"
  cmake --build "$slice_dir" --target tvb_gui_core -j

  local lib_core="$slice_dir/libtvb_gui_core.a"
  local lib_sqlite="$slice_dir/libtvb_sqlite3.a"
  local lib_miniz="$slice_dir/libtvb_miniz.a"
  local lib_hdf5
  lib_hdf5="$(find "$slice_dir" -name 'libhdf5.a' -o -name 'libhdf5_debug.a' | head -n 1)"

  local sdk_libs=()
  local sdk_names=(
    libtvb_auto2000.a
    libtvb_core.a
    libtvb_models.a
    libtvb_gpu.a
    libtvb_gdist.a
    libtvb_bifurcation.a
    libtvb_sim.a
    libtvb_ml.a
    libtvb_fit.a
    libtvb_sbi.a
  )
  for name in "${sdk_names[@]}"; do
    local found
    found="$(find "$slice_dir" -name "$name" | head -n 1)"
    if [[ -z "$found" || ! -f "$found" ]]; then
      echo "ERROR: Missing expected TVB C++ SDK static archive for $slice_name: '$name'" >&2
      exit 1
    fi
    sdk_libs+=("$found")
  done

  for f in "$lib_core" "$lib_sqlite" "$lib_miniz" "$lib_hdf5"; do
    if [[ -z "$f" || ! -f "$f" ]]; then
      echo "ERROR: Missing expected static archive for $slice_name: '$f'" >&2
      exit 1
    fi
  done

  local merged="$slice_dir/libTVBGuiCore.a"
  echo "==> Merging static archives -> $merged"
  libtool -static -o "$merged" "$lib_core" "$lib_sqlite" "$lib_miniz" "$lib_hdf5" "${sdk_libs[@]}"

  # Verify no forbidden iOS App Store process/dynamic-loader symbols leaked in.
  local bad_syms
  bad_syms="$(nm -u "$merged" 2>/dev/null | grep -E ' (_fork|_execvp|_execve|_posix_spawn|_system)$' || true)"
  if [[ -n "$bad_syms" ]]; then
    echo "WARNING: Found potentially restricted symbols in $merged:" >&2
    echo "$bad_syms" >&2
  fi
}

mkdir -p "$BUILD_ROOT"
build_slice "iphoneos" "iphoneos" "arm64"
build_slice "iphonesimulator" "iphonesimulator" "arm64"

# Stage headers for XCFramework consumers (Objective-C++ bridge).
HEADERS_DIR="$BUILD_ROOT/headers"
rm -rf "$HEADERS_DIR"
mkdir -p "$HEADERS_DIR/tvb_gui" "$HEADERS_DIR/tvb_cpp" "$HEADERS_DIR/generated"

# Copy tvb_gui core headers (preserving directory structure under tvb_gui/)
(cd "$GUI_DIR/src" && find core dao io analyzers app viz workbench -name '*.hpp' -o -name '*.h' | while read -r rel; do
  mkdir -p "$HEADERS_DIR/tvb_gui/$(dirname "$rel")"
  cp "$GUI_DIR/src/$rel" "$HEADERS_DIR/tvb_gui/$rel"
done)

# Copy tvb_library C++17 SDK headers
if [[ -d "$GUI_DIR/vendor/tvb/tvb_library/cpp/include/tvb" ]]; then
  TVB_SDK_INCLUDE="$GUI_DIR/vendor/tvb/tvb_library/cpp/include/tvb"
else
  TVB_SDK_INCLUDE="$REPO_ROOT/tvb_library/cpp/include/tvb"
fi
mkdir -p "$HEADERS_DIR/tvb"
cp -R "$TVB_SDK_INCLUDE/." "$HEADERS_DIR/tvb/"

# Copy generated model headers & nlohmann/json headers
cp "$BUILD_ROOT/iphoneos/generated/models_kernels_gen.hpp" "$HEADERS_DIR/generated/"
if [[ -d "$MACOS_DEPS/nlohmann_json-src/include" ]]; then
  cp -R "$MACOS_DEPS/nlohmann_json-src/include/nlohmann" "$HEADERS_DIR/"
elif [[ -d "$BUILD_ROOT/iphoneos/_deps/nlohmann_json-src/include" ]]; then
  cp -R "$BUILD_ROOT/iphoneos/_deps/nlohmann_json-src/include/nlohmann" "$HEADERS_DIR/"
fi

XCFRAMEWORK_PATH="$BUILD_ROOT/TVBGuiCore.xcframework"
rm -rf "$XCFRAMEWORK_PATH"

echo "==> Packaging $XCFRAMEWORK_PATH"
xcodebuild -create-xcframework \
  -library "$BUILD_ROOT/iphoneos/libTVBGuiCore.a" \
  -headers "$HEADERS_DIR" \
  -library "$BUILD_ROOT/iphonesimulator/libTVBGuiCore.a" \
  -headers "$HEADERS_DIR" \
  -output "$XCFRAMEWORK_PATH"

echo "==> Success! Built $XCFRAMEWORK_PATH"
du -sh "$XCFRAMEWORK_PATH"
