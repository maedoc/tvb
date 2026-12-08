# `tvb-studio` — Native Standalone The Virtual Brain Workbench

Pure C++17 single-binary native GUI (`tvb-studio` / `tvb-studio.exe` / `TVB Studio.app`) built on **Dear ImGui + ImPlot + static SDL2 + OpenGL 3.3**, statically embedding `tvb_library`'s multi-ISA Brain-IR simulator & SBI/CDE engine, SQLite 3, HDF5 1.14 (ZLIB DEFLATE, zero LZO), `miniz`, and `nlohmann/json`. Zero Python runtime required; datasets are downloaded on demand.

## Build & Run

```bash
cmake -S tvb_gui -B tvb_gui/build -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build tvb_gui/build -j$(nproc)
ctest --test-dir tvb_gui/build --output-on-failure
./tvb_gui/build/tvb-studio
```

Headless end-to-end verification:
```bash
SDL_VIDEODRIVER=dummy ./tvb_gui/build/tvb-studio --self-test
```

### macOS Build & Launch (Apple Silicon & Intel)

Requires only Xcode Command Line Tools (`clang++`, `make`), `cmake` (>= 3.24), and stock `python3` (no virtualenv or Python packages needed; Ninja is used automatically if installed):

```bash
./tvb_gui/packaging/build_macos.sh
./tvb_gui/build-macos/tvb-studio
# or launch the app bundle:
open "tvb_gui/build-macos/TVB Studio.app"
```

## Keyboard-First Tracker Shortcuts

| Binding | Action |
|---|---|
| `F1`..`F6` / `Ctrl+1..6` | Switch workspace (`DATA`, `MOSAIC`, `SWEEP`, `SBI/CDE`, `Shift+F5`/`Ctrl+5 ANALYZE`, `VIZ`; `Cmd` works alongside `Ctrl` on macOS) |
| `F7` / `Ctrl+I` | Toggle System Telemetry HUD (CPU / RAM / H5 Disk meters, sparklines & cache guards) |
| `F8` / `Ctrl+U` | Toggle Interactive Training Missions (`[` / `]` step nav, `[AUTO-DO STEP]`, XP ranks) |
| `Ctrl+K` or `:` | Open fuzzy Command Palette |
| `y` / `p` / `m` | Yank selected GID / Paste-Drop / Mark or Unmark dataset for Cohort batch runs |
| `Ctrl+G` | Cycle Project Data Tree grouping (`FLAT` / `SUBJ` / `TYPE` / `TAG`) |
| `F5` / `Ctrl+R` | Launch active workspace simulation / sweep / Monte Carlo / training / inference |
| `Esc` | Cancel running job (10 ms interrupt) or close modal |
| `j` / `k` / `Enter` | Navigate Project Data Tree & inspect / visualize |
| `WASD` / `Q` / `E` / `1..4` | Orbit, zoom & camera presets in 3D Brain Viewport |
| `H` / `W` / `B` / `Space` | Split hemispheres, wireframe, region borders, scrub animation |
| `Ctrl+T` / `Shift+T` | Cycle retro theme (`PHOSPHOR-CRT` / `AMBER` / `SYNTHWAVE` / `BORLAND-TUI`) / Toggle CRT bezel |
| `?` | Toggle Keyboard Command Matrix |
