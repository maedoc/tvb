#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-GNinja)
fi
cmake -S "$ROOT" -B "$ROOT/build" "${GEN_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build" -j"$(nproc)"
ctest --test-dir "$ROOT/build" --output-on-failure
if [ -x "$ROOT/build/tvb-studio" ]; then
  echo "Built standalone GUI binary: $ROOT/build/tvb-studio"
  ldd "$ROOT/build/tvb-studio"
fi
if [ -x "$ROOT/build/tvb-tui" ]; then
  echo "Built standalone TUI binary: $ROOT/build/tvb-tui"
  ldd "$ROOT/build/tvb-tui"
fi
