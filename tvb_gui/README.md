# `tvb-studio` & `tvb-tui` — Native Standalone The Virtual Brain Workbench

Pure C++17 single-binary native GUI (`tvb-studio` / `tvb-studio.exe` / `TVB Studio.app`) built on **Dear ImGui + ImPlot + static SDL2 + OpenGL 3.3**, plus a sibling standalone terminal workbench **`tvb-tui`** built on **FTXUI + Kitty Graphics Protocol (`U+10EEEE` for Ghostty / Kitty) + 24-bit TrueColor Unicode**, sharing 100% of `tvb_gui_core` (multi-ISA Brain-IR simulator & SBI/CDE engine, SQLite 3, HDF5 1.14 ZLIB DEFLATE, `miniz`, `nlohmann/json`). Zero Python runtime required; datasets are downloaded on demand.

## Build & Run

```bash
cmake -S tvb_gui -B tvb_gui/build -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build tvb_gui/build -j$(nproc)
ctest --test-dir tvb_gui/build --output-on-failure
./tvb_gui/build/tvb-studio   # OpenGL desktop GUI
./tvb_gui/build/tvb-tui      # Terminal TUI (auto-detects Ghostty / Kitty / HalfBlock)
```

Headless end-to-end verification:
```bash
SDL_VIDEODRIVER=dummy ./tvb_gui/build/tvb-studio --self-test
./tvb_gui/build/tvb-tui --self-test
```

### Terminal TUI (`tvb-tui`) — Ghostty, Kitty & SSH / HPC

`tvb-tui` has **zero** SDL2, OpenGL, X11, or `ncurses` dependencies and renders 3D brains (CPU Z-buffer rasterizer) and 2D scientific plots (oscilloscope, FC heatmaps, SBI corner plots, cohort forest plots) directly inside your terminal:

```bash
# Headless Linux / HPC build (no OpenGL or X11 headers needed):
cmake -S tvb_gui -B tvb_gui/build-tui -GNinja -DCMAKE_BUILD_TYPE=Release -DTVB_BUILD_GUI=OFF -DTVB_BUILD_TUI=ON
cmake --build tvb_gui/build-tui -j$(nproc)

# Graphics backend selection (or press 'G' inside tvb-tui to cycle live):
./tvb_gui/build/tvb-tui --gfx auto          # Kitty U+10EEEE in Ghostty/Kitty, HalfBlock elsewhere
./tvb_gui/build/tvb-tui --gfx kitty         # Kitty Graphics Protocol (U+10EEEE + miniz o=z + q=2)
./tvb_gui/build/tvb-tui --gfx kitty-direct  # Direct cursor Kitty APC placement (WezTerm / Konsole)
./tvb_gui/build/tvb-tui --gfx halfblock     # 24-bit TrueColor Unicode half-blocks (universal)
./tvb_gui/build/tvb-tui --gfx braille       # 2x4 Unicode Braille phosphor dot matrix
```

### macOS Build & Launch (Apple Silicon & Intel)

Requires only Xcode Command Line Tools (`clang++`, `make`), `cmake` (>= 3.24), and stock `python3` (no virtualenv or Python packages needed; Ninja is used automatically if installed):

```bash
./tvb_gui/packaging/build_macos.sh
./tvb_gui/build-macos/tvb-studio
./tvb_gui/build-macos/tvb-tui               # Run inside Ghostty or Kitty
# or launch the app bundle:
open "tvb_gui/build-macos/TVB Studio.app"
```

## Keyboard-First Tracker Shortcuts

| Binding | Action |
|---|---|
| `F1`..`F6` / `Ctrl+1..6` | Switch workspace (`DATA`, `MOSAIC`, `SWEEP`, `SBI/CDE`, `Shift+F5`/`Ctrl+5 ANALYZE`, `VIZ`; `Cmd` works alongside `Ctrl` on macOS) |
| `F7` / `Ctrl+I` | Toggle System Telemetry HUD (CPU / RAM / H5 Disk meters, sparklines & cache guards) |
| `F8` / `Ctrl+U` | Toggle Interactive Training Missions (`[` / `]` step nav, `[AUTO-DO STEP]`, XP ranks) |
| `F9` / `Ctrl+J` | Toggle Background Work Queue & Live ETA Panel (FIFO reorder, cancel, history) |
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
