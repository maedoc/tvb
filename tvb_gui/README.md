# TVB Native Workbench — `tvb-studio`, `tvb-tui` & `TVBStudioiOS`

Standalone, zero-Python-runtime native applications for **The Virtual Brain**, all built on one shared C++17 reactive core (`tvb_gui_core`: multi-ISA Brain-IR simulator, vendored C11 AUTO-2000 bifurcation continuation, reverse-mode adjoint fitting, SBI/CDE posterior inference, 9 native analyzers, SQLite + HDF5 `ProjectDAO`, FIFO `JobManager`, and `SessionDAG`).

- **Desktop GUI (`tvb-studio` / `TVB Studio.app`):** Dear ImGui + ImPlot + static SDL2 + OpenGL 3.3
- **Terminal TUI (`tvb-tui`):** FTXUI + pure-Unicode `UnicodePlots.jl`-style plotting (`BrailleCanvas` + `HeatmapCanvas` + 2D Braille Brain projections), mouseable & headlessly testable over SSH/`tmux`
- **iOS (`TVBStudioiOS`):** Native SwiftUI + Metal 3D + SwiftUI `Canvas` via `TVBGuiCore.xcframework`

For the full architectural and multi-surface UX design (typed linearized DAG, latency-aware `< 1s` auto-rerun, counterfactual branching, `Plot2DScene` IR, and per-surface ergonomics), see **[docs/DESIGN_REACTIVE_WORKBENCH.md](docs/DESIGN_REACTIVE_WORKBENCH.md)**.

---

## Build & Run

### macOS (Apple Silicon & Intel)

Requires only Xcode Command Line Tools (`clang++`, `make`), `cmake` (>= 3.24), and stock `python3` (Ninja is used automatically if installed):

```bash
./tvb_gui/packaging/build_macos.sh
./tvb_gui/build-macos/tvb-studio                # Desktop GUI
open "tvb_gui/build-macos/TVB Studio.app"       # macOS app bundle
./tvb_gui/build-macos/tvb-tui                   # Mouseable pure-Unicode TUI
```

### Generic CMake / Headless Linux & HPC

```bash
# Desktop GUI + TUI:
cmake -S tvb_gui -B tvb_gui/build -GNinja -DCMAKE_BUILD_TYPE=Release
cmake --build tvb_gui/build -j
ctest --test-dir tvb_gui/build --output-on-failure

# Headless TUI-only build (zero SDL2 / OpenGL / X11 dependencies):
cmake -S tvb_gui -B tvb_gui/build-tui -GNinja -DCMAKE_BUILD_TYPE=Release \
  -DTVB_BUILD_GUI=OFF -DTVB_BUILD_TUI=ON
cmake --build tvb_gui/build-tui -j
```

### iOS (`TVBGuiCore.xcframework` + `TVBStudioiOS.app`)

```bash
./tvb_gui/packaging/build_ios_app.sh            # builds XCFramework + iphoneos + iphonesimulator
open tvb_gui/ios/TVBStudioiOS.xcodeproj         # open in Xcode to sign & deploy
```

---

## CLI Session Resume & Headless Workflows

Both `tvb-tui` and `tvb-studio` persist reactive sessions (branches, parameter chips, execution logs, and cached `Plot2DScene`s) in SQLite and print a resume hint on exit:

```bash
tvb-tui                                         # start a fresh reactive session
tvb-tui -c                                      # resume latest saved session
tvb-tui --continue <hash>                       # resume session by ID or prefix
tvb-tui --list-sessions                         # list saved sessions & short hashes
tvb-tui --run workflow.mpr_bifurcation_map      # run a workflow headlessly & save to SQLite
tvb-tui --run session.json --export out.json    # replay & export a session JSON

# Headless self-tests:
SDL_VIDEODRIVER=dummy ./tvb_gui/build-macos/tvb-studio --self-test
./tvb_gui/build-macos/tvb-tui --self-test
```

---

## Surface-Native Controls (Zero `Fn` Keys Required)

### Terminal TUI (`tvb-tui` — Vim-like Keyboard + Mouse)

| Input | Action |
|---|---|
| `j` / `k` or `↑` / `↓` | Focus next / previous cell in the session stream |
| `Tab` / `Shift+Tab` | Cycle smart parameter & input binding chips inside the focused cell |
| `h` / `l` or `-` / `+` | Scrub slider chip, cycle enum/binding, or switch multi-scene plots (`<` / `>`) |
| `a` / `i` / `/` / `:` | Open bottom fuzzy Tool & Workflow Composer (all 23 tools & 6 workflows) |
| `r` / `Enter` | Run focused cell |
| `R` | Run all `STALE` / `PENDING` cells in topological order |
| `f` / `b` | Fork branch after focused cell / Cycle active branch |
| `A` / `!` (or `W`) | Cycle auto-rerun latency threshold (`<1.0s` default) / Toggle `ALWAYS RERUN` |
| `[` / `]` | Toggle Left sidebar (Branches, Outline, Data, sticky Queue + Resource Monitor) / Right Cell Inspector |
| `Q` / `S` / `T` / `?` | Work Queue modal / Saved Sessions modal / Retro Theme / Help |
| `q` | Save session, print `--continue <hash>` banner & quit (confirms if jobs active) |
| **Mouse** | Click pills/buttons/chips, drag slider tracks (`◄━━●━━►`), wheel-scroll stream or hovered sliders |

### Desktop GUI (`tvb-studio`)

| Binding | Action |
|---|---|
| `Cmd/Ctrl+K` | Focus bottom Fuzzy Tool & Workflow Composer |
| `Cmd/Ctrl+Enter` / `Cmd/Ctrl+Shift+Enter` | Run focused cell / Run all stale cells |
| `Cmd/Ctrl+B` / `Cmd/Ctrl+Shift+B` | Toggle Left sidebar / Right Cell Inspector |
| Drag & Drop | Drag any datatype from Project Data onto a cell's Input Binding chip |
| `Cmd/Ctrl+Q` | Quit (confirms if background jobs or queued cells are active) |
