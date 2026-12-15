# TVB Reactive Workbench — Architecture & Multi-Surface UX Design

This document captures the architectural and interaction-design concepts behind **`tvb-studio`** (Desktop GUI), **`tvb-tui`** (Terminal TUI), and **`TVBStudioiOS`** (iOS SwiftUI + Metal), all powered by one shared C++17 core (`tvb_gui_core`).

---

## 1. Core Thesis: A Typed, Reactive Linearized Session-DAG

Traditional computational neuroscience workflows often bounce between two extremes:
- **Untyped notebooks (Jupyter):** flexible, linear, and easy to narrate, but untyped, prone to hidden stale state when upstream cells change, and hard to port to native desktop/mobile UIs.
- **Fixed domain tabs:** structured and discoverable, but rigid — duplicating UI/state/job logic per tab and hiding how models, bifurcations, simulations, analyzers, fitting, and SBI compose.

Our design combines the best of both into a **Typed Reactive Session-DAG** (`tvb::workbench::SessionDAG` in `src/workbench/session_dag.{hpp,cpp}`):

1. **Every "cell" is a typed tool invocation.** Rather than arbitrary untyped code, each cell references a self-describing `ToolSpec` (`tool_id`, typed parameters with ranges/enum choices/docstrings, typed `DatatypeRef` input ports, and execution mode).
2. **Linearized stream with implicit typed auto-wiring.** Users read and append cells linearly like a notebook or chat timeline. When a cell is added (e.g. `analyze.run` after `sim.run_mosaic`), the DAG walks backward along the active branch and automatically binds each `DatatypeRef` port to the nearest compatible upstream cell output (falling back to the latest compatible `ProjectDAO` record). Every binding is visible and overrideable as a chip (`mosaic ← #1 MOSA`).
3. **Typed transitions ("What can I do next?").** Because outputs carry concrete TVB datatypes (`Connectivity`, `Surface`, `MosaicNetwork`, `TimeSeries`, `MatrixAnalysis`, `SimulationBank`, `AmortizedPosterior`, `PosteriorResult`), `SessionDAG::suggest_next()` automatically promotes compatible downstream tools and workflows to the top of the bottom composer bar.
4. **Latency-aware reactivity (`AutoRerunPolicy`).** Editing a parameter chip marks downstream dependents stale, then applies a simple, predictable default rule:
   - **If a cell took `< 1.0 s` last time** (or is an unrun `Interactive` tool), **rerun it automatically** so phase planes, bifurcations, lesions, and fast sims respond live as you drag a slider.
   - **If it took `>= 1.0 s`**, mark it **`STALE`** until the user triggers **`Run Stale (N)`** — which drains the full stale dependency chain asynchronously in topological order via `JobManager`.
   - The threshold is configurable (`0.5s` / `1.0s` / `2.0s` / `5.0s` / `OFF`) alongside a visually prominent **`ALWAYS RERUN`** toggle.
5. **Zero-copy shared-prefix branching.** Any cell can be **forked** (`fork_branch`) to explore counterfactuals (e.g., `main` vs. `Branch 2 (Lesion)` inserting `data.lesion_connectivity` → `sim.run_mosaic` → `analyze.run(fc)` → `compare.diff`) without duplicating upstream cells or data.
6. **Full SQLite & JSON persistence with CLI resume.** Sessions (branches, cells, parameter values, input bindings, execution logs, and cached `Plot2DScene` JSON) are persisted in `ProjectDAO`'s `sessions` SQLite table under a short 8-char hex hash (`#<hash>`). Opening a session on Desktop, TUI, or iOS restores plots immediately with zero recomputation; exiting the TUI or Desktop CLI prints an explicit resume hint (`tvb-tui -c` / `tvb-tui --continue <hash>`).

---

## 2. Single Core, Thin Multi-Surface Projections

All numerical execution, provenance tracking, persistence, and testing live once in **`tvb_gui_core`** so we never duplicate scientific logic or test suites across three frontends:

```text
                        ┌──────────────────────────────────────────────┐
                        │           tvb_gui_core (C++17)               │
                        │  • Brain-IR multi-ISA / OpenMP / Metal       │
                        │  • vendored C11 AUTO-2000 + Dual<double> AD  │
                        │  • Reverse-mode Adjoints + CppAdamW          │
                        │  • SBI / CDE (MDN, MAF, NSF, AttnMAF)        │
                        │  • 9 Native Signal/Spectral/Graph Analyzers  │
                        │  • ProjectDAO (SQLite + HDF5) + JobManager   │
                        │  • WorkbenchSession (23 Tools, 6 Workflows)  │
                        │  • SessionDAG (Reactivity, Branching, Logs)  │
                        │  • Plot2DScene Frontend-Agnostic Render IR   │
                        └──────────┬───────────────┬──────────────┬────┘
                                   │               │              │
                     ┌─────────────▼───┐   ┌───────▼───────┐   ┌──▼───────────────┐
                     │   tvb-studio    │   │    tvb-tui    │   │   TVBStudioiOS   │
                     │ Dear ImGui +    │   │ FTXUI + pure  │   │ SwiftUI + Metal  │
                     │ ImPlot + GL 3.3 │   │ UnicodePlots  │   │ + SwiftUI Canvas │
                     └─────────────────┘   └───────────────┘   └──────────────────┘
```

### The 23 Composable Tools & 6 Workflows

| Category | Tools |
|---|---|
| **Data & Project** | `data.list_datatypes`, `data.create_synthetic_kit`, `data.import_file`, `data.lesion_connectivity`, `data.generate_cohort`, `data.download_starter_pack` |
| **Dynamics & Bifurcation** | `dyn.phase_plane_2d` (exact `Dual<double>` equilibria, marching-squares nullclines, saddle separatrices, RK4 orbits), `dyn.continue_1d` (AUTO-2000 1D + Hopf $l_1$ + limit cycles), `dyn.continue_codim2` (2D Fold/Hopf + `CP`/`BT`/`GH`/`ZH`) |
| **Model & Simulation** | `mosaic.configure`, `sim.run_mosaic`, `explore.run_sweep` |
| **Differentiable Fitting** | `fit.score_sweep`, `fit.run_adjoint` (standalone & DAO-backed saving `_fitted` `MosaicConfig`) |
| **Amortized SBI / CDE** | `sbi.sample_bank`, `sbi.train_posterior`, `sbi.calibrate_posterior`, `sbi.infer_observation`, `sbi.batch_cohort_infer` |
| **Analysis & Comparison** | `analyze.run` (all 9: `fc`, `fcd`, `xcorr`, `fourier`, `coherence`, `wavelet`, `pca`, `mse`, `graph`), `analyze.batch_cohort`, `compare.diff` (diverging `B - A` matrix diff + Pearson $r$ & $L_2$) |
| **Visualization** | `viz.brain` (structured asset binding driving OpenGL 3D / Braille 2D Ortho / Metal 3D) |

**6 Built-in Workflows** (each expands into linked, auto-wired `SessionCell`s):
1. `workflow.mpr_bifurcation_map` — PRX 2015 Phase Portrait → 1D S-Curve (`LP1`/`LP2`) → 2D Fold/Cusp Map (`CP`)
2. `workflow.hopf_portrait_and_lc` — SupHopf Phase Portrait → 1D Equilibrium + Limit-Cycle Envelope
3. `workflow.sweep_to_adjoint_fit` — Coarse SIMD Sweep Basin Scoring → Reverse-Mode Adjoint Refinement
4. `workflow.simulate_and_analyze` — Mosaic Simulation → Pearson FC → Welch PSD → Multiscale Entropy (MSE)
5. `workflow.full_sbi_pipeline` — Sample Bank → Train NSF → SBC/HPD Calibration → Posterior Inference
6. `workflow.project_sim_and_fit` — Simulate Reference TimeSeries → DAO-Backed Adjoint Fit

### Frontend-Agnostic `Plot2DScene` IR
Every tool emits zero or more `Plot2DScene` objects (axis bounds/labels, optional `PlotHeatmap`, solid/dashed `PlotPolyline`s, `PlotArrow` vector fields, and typed `PlotMarker`s with detail text). Each frontend projects the exact same IR natively:
- **Desktop GUI (`tvb-studio`):** `ImPlot` (`src/viz/plots_2d.cpp`) + `GlViewport` for `viz.brain`
- **Terminal TUI (`tvb-tui`):** `UnicodePlots.jl`-style `BrailleCanvas` (`U+2800..U+28FF`, 2×4 subpixels/cell) + `HeatmapCanvas` (`▀` `U+2580` half-blocks with vertical TrueColor colorbars) + 2D orthographic Braille brain projections (`src/tui/unicode_plots.cpp`)
- **iOS (`TVBStudioiOS`):** SwiftUI `Canvas` (`Plot2DSceneView` in `Views/PhasePlaneSheet.swift`) + hardware-accelerated Metal 3D `BrainMetalView` for `viz.brain`

---

## 3. Spatial Layout & Surface-Native Interaction Design

We intentionally share the **data model and mental model**, while letting each platform use its **native input ergonomics** instead of forcing one shortcut paradigm (and avoiding awkward `Fn` keys on modern macOS).

### 3.1 Desktop GUI (`tvb-studio`) & Terminal TUI (`tvb-tui`) — 3-Pane Adaptive Layout

```text
┌─ Top Bar: #hash | [L] | ⑂ branch ▾ | +Fork | Auto <1.0s | ALWAYS RERUN | ▶ Run Stale (N) | Queue | [R] ─┐
├─ Left Sidebar (~26 cols / 260px) ─┬─ Center Stage (flex) ───────────────────┬─ Right Inspector (~31%) ───┤
│  Scrollable top:                  │  Linearized Reactive Cell Stream:       │  Dedicated Cell Inspector: │
│   • BRANCHES                      │   ┌─ #1 dyn.phase_plane_2d ● CLEAN 2ms┐ │   • Header, category/mode  │
│   • SESSION OUTLINE (status dots) │   │  [eta: ◄━━●━━► -5] [J: ◄━━━●► 15] │ │   • DOCS (ToolSpec)        │
│   • PROJECT DATA (drag-drop GIDs) │   │  [Plot2DScene / 3D Brain]         │ │   • INPUT BINDINGS (cycle) │
│  ───────────────────────────────  │   └───────────────────────────────────┘ │   • PARAMETERS + [min..max]│
│  Sticky bottom:                   │   ...                                   │     & physiological docs   │
│   • WORK QUEUE & LIVE ETA [Q]     │  ─────────────────────────────────────  │   • OUTPUTS & MARKERS      │
│   • RESOURCE MONITOR + Sparkline  │  Next: [+analyze.run] [+fit.run_adj]    │  ────────────────────────  │
│                                   │  [ + Add tool or workflow... (fuzzy) ]  │  Sticky bottom:            │
│                                   │                                         │   • EXECUTION LOGS (N)     │
└───────────────────────────────────┴─────────────────────────────────────────┴────────────────────────────┘
```

- **Why Queue & Resource Monitor live sticky at the bottom of the Left Sidebar:** keeping operational/system context in the narrow left rail frees the **wider Right Sidebar (~31% of viewport)** to be a true Cell Inspector with room for full documentation, parameter ranges, physiological model docstrings (`ModelParamMeta::doc`), output provenance, and color-coded per-cell execution logs.
- **Responsive auto-collapse:** both sidebars can be toggled manually and automatically collapse on narrow viewports (TUI: right `< 126` cols, left `< 96` cols; GUI: right `< 1180` px, left `< 920` px) so the center cell stream and plots always stay readable.
- **Desktop GUI ergonomics (`tvb-studio`):** native desktop menus (`File`, `Session`, `View`, `Help`), standard shortcuts (`Cmd/Ctrl+K` fuzzy composer, `Cmd/Ctrl+B` / `Cmd/Ctrl+Shift+B` sidebars, `Cmd/Ctrl+Enter` run cell, `Cmd/Ctrl+Shift+Enter` run stale), ImGui drag-and-drop (`"TVB_GID"`) from Project Data onto cell input binding chips, and live interactive OpenGL 3D Brain cells.
- **Terminal TUI ergonomics (`tvb-tui`):**
  - **Pure Unicode text by default** (no fragile terminal image protocol quirks; works over SSH and is headlessly testable and snapshottable inside `tmux`).
  - **Both keyboard-first (vim-like, zero `Fn` keys) AND mouseable:** `j`/`k` cells, `Tab` chips, `h`/`l` scrub, `a`/`/` composer, `f` fork, `b` branch, `r`/`R` run/run-stale, `A` auto-threshold, `W`/`!` always-rerun, `[`/`]` sidebars, `Q` queue modal, `q` quit — plus FTXUI `reflect(Box)` mouse hit-testing for clicking buttons/chips, clicking-and-dragging numeric slider tracks (`◄━━●━━►`), and wheel-scrolling streams or hovered sliders.
  - **Reactive UI wakeups:** the interactive loop polls `SessionDAG::poll_async_completions()` and posts `ftxui::Event::Custom` whenever async jobs progress/complete, so plots and badges update live without waiting for a keypress.

### 3.2 iOS (`TVBStudioiOS`) — Touch-First Native SwiftUI Surface

On a phone screen (`390 pt` width), permanent sidebars don't fit. Instead, `TVBStudioiOS` maps the exact same reactive concepts onto thumb-friendly iOS patterns:
- **3-Tab Bottom Bar:** `Session` (primary timeline), `Data` (projects, datatypes, catalog, provenance), and `Queue` (live work queue + pending badge + thermal/memory monitor).
- **Top Bar:** Session short-hash pill (`#hash ▾` → Saved Sessions sheet), Branch switcher menu (`⑂ main ▾` + Fork), amber `Run Stale (N)` capsule when stale cells exist, and `⚡` Auto-Rerun threshold + `Always Rerun Everything` menu.
- **Vertical Card Timeline:** rounded cell cards with inline horizontal tappable parameter/binding pills (1-tap toggles/cycles for booleans/enums), embedded hardware-accelerated **Metal 3D Brain** for `viz.brain` cells, enhanced SwiftUI `Canvas` `Plot2DSceneView` (with tap-to-expand full-screen chart), and native `.contextMenu` actions.
- **Half-Sheet Cell Inspector (`.medium` / `.large` detents):** tapping `ⓘ` or any numeric chip slides up full docs, touch sliders with physiological docstrings, input binding pickers, and timestamped execution logs — leaving the live plot visible **above** the half-sheet so you watch phase portraits and curves react in real time as you drag.
- **Safe-Area Docked Bottom Composer:** horizontally scrollable `Next:` typed suggestion chips + `+ Add tool or workflow...` opening a `.searchable` fuzzy sheet across all 23 tools & 6 workflows with `✓ auto-wires` badges.

---

## 4. Extending the Workbench (Zero-UI-Boilerplate Contract)

To add a new scientific capability across **Desktop GUI, TUI, and iOS simultaneously**:
1. Implement `ToolSpec spec_my_tool()` (setting `has_range`/`min_val`/`max_val`, `enum_choices`, `datatype_filter`, and `description`) and `ToolResult run_my_tool(ctx, params, cancel)` in `tvb_gui/src/workbench/`.
2. Register it in `WorkbenchSession::register_builtin_tools()`.
3. Emit any plots as `Plot2DScene`s and store any persistent datatypes through `ctx.dao`.

The new tool automatically appears in fuzzy search, typed `Next:` suggestions, auto-wiring, inline slider/enum/bool chips, Right/Half-Sheet Inspector docs & execution logs, SQLite session persistence, CLI `--run`, and cross-branch workflows on all three surfaces with zero per-UI glue code.
