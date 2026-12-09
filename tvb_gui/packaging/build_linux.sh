#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cmake -S "$ROOT" -B "$ROOT/build" -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/build" -j"$(nproc)"
ctest --test-dir "$ROOT/build" --output-on-failure
echo "Built standalone GUI binary: $ROOT/build/tvb-studio"
ldd "$ROOT/build/tvb-studio"
if [ -x "$ROOT/build/tvb-tui" ]; then
  echo "Built standalone TUI binary: $ROOT/build/tvb-tui"
  ldd "$ROOT/build/tvb-tui"
fi
