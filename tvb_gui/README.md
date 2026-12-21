# TVB Studio (`tvb-gui`)

Multi-surface interactive brain network modeling, parameter sweep, continuation/bifurcation analysis, and simulation-based inference workbench powered by The Virtual Brain (`vendor/tvb`).

## Surfaces
- **Web SPA (`web/`)**: Mobile-first PWA + WebGL2 + Emscripten WebAssembly (`tvb_studio_wasm`).
- **Desktop GUI / TUI**: Native C++20/SDL3/ImGui/FTXUI builds.
- **iOS (`ios/`) & Android (`android/`)**: Native SwiftUI & Kotlin Compose apps backed by `tvb_gui_core`.

## Submodule Setup
```bash
git clone --recursive https://github.com/maedoc/tvb-gui.git
cd tvb-gui
```

## Build & Run Web SPA (Local)
```bash
./packaging/build_wasm.sh
./packaging/build_web.sh
```
