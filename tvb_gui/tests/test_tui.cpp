// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") Unit & Integration Tests.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>
#include <ftxui/screen/terminal.hpp>
#include <miniz.h>

#include "../src/tui/soft_renderer.hpp"
#include "../src/tui/term_gfx.hpp"
#include "../src/tui/tui_app.hpp"
#include "../src/tui/unicode_plots.hpp"

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #cond   \
                << "\n";                                                     \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

std::vector<fs::path>& tui_temp_dirs_to_cleanup() {
  static std::vector<fs::path> dirs;
  return dirs;
}

fs::path fresh_temp_dir(const std::string& tag) {
  const std::string uniq = tvb_gui::Uuid::generate().str().substr(0, 8);
  fs::path p = fs::temp_directory_path() / ("tvb_tui_test_" + tag + "_" + uniq);
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p, ec);
  tui_temp_dirs_to_cleanup().push_back(p);
  return p;
}

ftxui::Event make_mouse_ev(ftxui::Mouse::Button btn, ftxui::Mouse::Motion mot, int x, int y) {
  ftxui::Mouse m;
  m.button = btn;
  m.motion = mot;
  m.x = x;
  m.y = y;
  return ftxui::Event::Mouse("", m);
}

const tvb_gui::tui::HitTarget* find_hit_by_kind(
    const tvb_gui::tui::TuiApp& app, tvb_gui::tui::HitKind kind,
    const std::string& target_id = "", const std::string& param_name = "",
    int index = -1) {
  for (const auto& h : app.last_hit_targets()) {
    if (h.kind != kind) continue;
    if (!target_id.empty() && h.target_id != target_id) continue;
    if (!param_name.empty() && h.param_name != param_name) continue;
    if (index >= 0 && h.index != index) continue;
    if (h.box && !h.box->IsEmpty()) return &h;
  }
  return nullptr;
}

void test_soft_renderer_3d_and_2d() {
  std::cout << "[RUN ] soft_renderer_3d_and_2d\n";
  const auto pal = tvb_gui::tui::get_tui_palette(tvb_gui::tui::TuiTheme::PhosphorCrt);
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(8, 0.25);
  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(8, 12, 60.0);

  tvb_gui::TimeSeriesData ts;
  ts.title = "SynthTS";
  ts.shape = {32, 1, 8, 1};
  ts.sample_period = 2.0;
  ts.data.resize(32 * 8);
  for (int t = 0; t < 32; ++t) {
    for (int s = 0; s < 8; ++s) ts.data[t * 8 + s] = static_cast<float>(std::sin(0.2 * t + s));
  }
  ts.configure();

  tvb_gui::tui::SoftBrainScene sc;
  sc.conn = &conn;
  sc.surf = &surf;
  sc.ts = &ts;
  tvb_gui::tui::SoftBrainCamera cam;

  tvb_gui::tui::RgbCanvas c3d;
  c3d.resize(320, 220);
  tvb_gui::tui::render_brain_3d(c3d, sc, cam, pal);
  const uint64_t h1 = c3d.content_hash();

  std::set<uint32_t> uniq_cols;
  for (size_t i = 0; i + 2 < c3d.rgb.size(); i += 3) {
    uniq_cols.insert((uint32_t(c3d.rgb[i]) << 16) | (uint32_t(c3d.rgb[i + 1]) << 8) | c3d.rgb[i + 2]);
  }
  CHECK(uniq_cols.size() > 8u);

  cam.yaw_deg += 45.0f;
  cam.split_hemispheres = true;
  tvb_gui::tui::render_brain_3d(c3d, sc, cam, pal);
  CHECK(c3d.content_hash() != h1);

  tvb_gui::tui::RgbCanvas c2d;
  c2d.resize(320, 200);
  tvb_gui::tui::render_timeseries_plot(c2d, ts, 0, 8, 10, pal);
  CHECK(c2d.content_hash() != 0ULL);

  tvb_gui::tui::render_heatmap_plot(c2d, conn.weights.data(), 8, 8, "FC",
                                    tvb_gui::tui::ColorMap::Plasma, pal);
  CHECK(c2d.content_hash() != 0ULL);

  tvb_gui::PosteriorResultData pr;
  pr.title = "TestPost";
  pr.n_samples = 40;
  pr.param_dim = 2;
  pr.param_names = {"a", "nsig"};
  pr.samples.resize(80);
  for (int i = 0; i < 40; ++i) {
    pr.samples[i * 2 + 0] = 0.1 + 0.002 * i;
    pr.samples[i * 2 + 1] = 0.005 + 0.0001 * i;
  }
  pr.map_estimate = {0.14, 0.007};
  pr.ground_truth_theta = {0.13, 0.006};
  tvb_gui::tui::render_sbi_corner_plot(c2d, pr, pal);
  CHECK(c2d.content_hash() != 0ULL);

  std::vector<tvb_gui::tui::CohortForestItem> fitems = {
      {"sub-01", "CTRL", 0.10, 0.07, 0.13, 0.10},
      {"sub-02", "CASE", 0.18, 0.14, 0.22, 0.18},
  };
  tvb_gui::tui::render_cohort_forest_plot(c2d, "intra_a", fitems, pal);
  CHECK(c2d.content_hash() != 0ULL);
}

void test_term_gfx_kitty_and_unicode() {
  std::cout << "[RUN ] term_gfx_kitty_and_unicode\n";
  const std::string b64 = tvb_gui::tui::base64_encode(reinterpret_cast<const uint8_t*>("TVB"), 3);
  CHECK(b64 == "VFZC");

  CHECK(tvb_gui::tui::encode_utf8(0x10EEEEu) == "\xF4\x8E\xBB\xAE");
  CHECK(tvb_gui::tui::kitty_rowcol_diacritic(0) == 0x0305u);
  CHECK(tvb_gui::tui::kitty_rowcol_diacritic(1) == 0x030Du);

  const std::string pua = tvb_gui::tui::encode_utf8(0x10EEEEu);
  for (int i = 0; i < 128; ++i) {
    const std::string d = tvb_gui::tui::encode_utf8(tvb_gui::tui::kitty_rowcol_diacritic(i));
    CHECK(ftxui::string_width(pua + d + d) == 1);
  }

  tvb_gui::tui::RgbCanvas canvas;
  canvas.resize(120, 80);
  canvas.clear({10, 20, 12});
  canvas.draw_rect_filled(10, 10, 50, 40, {50, 255, 100});

  const std::string seq = tvb_gui::tui::build_kitty_upload_sequence(257, canvas, 30, 12, true, false);
  CHECK(seq.find("\033_Ga=T,U=1,q=2,i=257,f=24,s=120,v=80,c=30,r=12,o=z,") == 0u);
  CHECK(seq.find("\033\\") != std::string::npos);

  const std::string tmux_seq = tvb_gui::tui::build_kitty_upload_sequence(257, canvas, 30, 12, true, true);
  CHECK(tmux_seq.find("\033Ptmux;\033\033_G") == 0u);

  ftxui::Terminal::SetColorSupport(ftxui::Terminal::Color::TrueColor);
  tvb_gui::tui::TermGfxPresenter pres;
  {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(32), ftxui::Dimension::Fixed(12));
    auto el = pres.make_canvas_element(0, canvas, 20, 10, tvb_gui::tui::GfxMode::KittyUnicode, false);
    ftxui::Render(screen, el);
    const std::string out = screen.ToString();
    CHECK(out.find("\xF4\x8E\xBB\xAE") != std::string::npos);
    CHECK(out.find(tvb_gui::tui::encode_utf8(0x0305u)) != std::string::npos);
    CHECK(out.find(tvb_gui::tui::encode_utf8(0x030Du)) != std::string::npos);
    CHECK(out.find("38;2;0;1;1") != std::string::npos);
  }
  {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(32), ftxui::Dimension::Fixed(12));
    auto el = pres.make_canvas_element(0, canvas, 20, 10, tvb_gui::tui::GfxMode::HalfBlock, false);
    ftxui::Render(screen, el);
    CHECK(screen.ToString().find("\xE2\x96\x80") != std::string::npos);
  }
  {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(32), ftxui::Dimension::Fixed(12));
    auto el = pres.make_canvas_element(0, canvas, 20, 10, tvb_gui::tui::GfxMode::Braille, false);
    ftxui::Render(screen, el);
    CHECK(!screen.ToString().empty());
  }
}

void test_unicode_plots_and_nan_safety() {
  std::cout << "[RUN ] unicode_plots_and_nan_safety\n";
  ftxui::Terminal::SetColorSupport(ftxui::Terminal::Color::TrueColor);
  const auto pal = tvb_gui::tui::get_tui_palette(tvb_gui::tui::TuiTheme::PhosphorCrt);

  tvb_gui::tui::BrailleCanvas bc(10, 5, pal.bg_child);
  bc.set_pixel(0, 0, pal.accent, 2);
  CHECK(bc.cell(0, 0).mask == 0x01u);
  bc.set_pixel(1, 3, pal.secondary, 3);
  CHECK(bc.cell(0, 0).mask == 0x81u);
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  bc.draw_line(qnan, 0.0, pinf, 5.0, pal.accent);
  bc.draw_dashed_line(-1000.0, -1000.0, 1000.0, 1000.0, pal.secondary);
  bc.draw_marker(6, 8, "diamond", pal.warn, "LP1");
  CHECK(bc.cell(3, 2).glyph == "\xE2\x97\x86");

  auto wf = tvb::workbench::default_workbench().run_workflow("workflow.mpr_bifurcation_map");
  CHECK(wf.ok && wf.scenes.size() >= 2u);
  for (const auto& sc : wf.scenes) {
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(96), ftxui::Dimension::Fixed(28));
    ftxui::Render(screen, tvb_gui::tui::make_plot2d_scene_element(sc, pal));
    const std::string out = screen.ToString();
    CHECK(out.find("\xE2\x94\x8C") != std::string::npos);
    CHECK(out.find("\xE2\x94\x98") != std::string::npos);
    CHECK(out.find("\xF4\x8E\xBB\xAE") == std::string::npos);
  }
}

void test_session_stream_composer_and_chips() {
  std::cout << "[RUN ] session_stream_composer_and_chips\n";
  const fs::path tmp = fresh_temp_dir("composer_chips");
  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string()));
  CHECK(app.gfx_mode() == tvb_gui::tui::GfxMode::UnicodePlots);

  // Empty state renders Two-Zone welcome (Atomic Bricks + Template Workflows)
  const std::string welcome = app.render_offscreen_ansi(148, 40, false);
  CHECK(welcome.find("START FROM SCRATCH") != std::string::npos);
  CHECK(welcome.find("New Connectome") != std::string::npos);
  CHECK(welcome.find("Corticothalamic Sweep") != std::string::npos);
  CHECK(welcome.find("MPR Bifurcation Map") != std::string::npos);
  CHECK(welcome.find("Synthetic Brain Kit") != std::string::npos);
  CHECK(welcome.find("\xF4\x8E\xBB\xAE") == std::string::npos);

  // 1. Add a workflow via bottom fuzzy composer ('a' + query + Return)
  app.handle_event(ftxui::Event::Character('a'));
  CHECK(app.composer_focused());
  for (char c : std::string("mpr_bif")) {
    app.handle_event(ftxui::Event::Character(c));
  }
  const std::string drop_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(drop_frame.find("[FLOW]") != std::string::npos);
  CHECK(drop_frame.find("INSERT") != std::string::npos);

  app.handle_event(ftxui::Event::Return);
  CHECK(!app.composer_focused());
  const auto cells = app.session().active_branch_cells();
  CHECK(cells.size() == 3u);
  CHECK(cells[0]->tool_id == "dyn.phase_plane_2d");
  CHECK(cells[0]->state == tvb::workbench::CellState::Clean);
  CHECK(!cells[0]->scenes.empty());

  // 2. Focus cell #1 and scrub smart chip via keyboard (Tab + 'l')
  app.focus_cell(cells[0]->id);
  const double eta_before = cells[0]->params["params"]["eta"].get<double>();
  app.handle_event(ftxui::Event::Tab);  // focuses first chip (eta slider)
  CHECK(app.focused_chip_idx() == 0);
  app.handle_event(ftxui::Event::Character('l'));
  const double eta_after_kb = app.session().find_cell(cells[0]->id)->params["params"]["eta"].get<double>();
  CHECK(eta_after_kb > eta_before);
  CHECK(app.session().find_cell(cells[0]->id)->state == tvb::workbench::CellState::Clean);

  // 3. Add Synthetic Brain Kit + viz.brain and test simulated MOUSE CLICK & DRAG on slider chip!
  const std::string c_kit = app.session().add_cell("data.create_synthetic_kit", {}, "", true);
  const std::string c_viz = app.session().add_cell("viz.brain", {}, c_kit, true);
  CHECK(!c_kit.empty() && !c_viz.empty());
  app.focus_cell(c_viz);
  app.refresh_project_state();

  const std::string brain_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(brain_frame.find("2D BRAIN PROJ") != std::string::npos);
  CHECK(brain_frame.find("\xF4\x8E\xBB\xAE") == std::string::npos);

  // Locate yaw_deg slider chip box and simulate mouse press + drag + release
  const auto* yaw_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::ParamSlider, c_viz, "yaw_deg");
  CHECK(yaw_hit != nullptr);
  if (yaw_hit && yaw_hit->box) {
    const int y_mid = (yaw_hit->box->y_min + yaw_hit->box->y_max) / 2;
    const int x_left = yaw_hit->box->x_min + 1;
    const int x_right = yaw_hit->box->x_max - 1;

    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed, x_left, y_mid));
    const double yaw_left = app.session().find_cell(c_viz)->params["yaw_deg"].get<double>();
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Moved, x_right, y_mid));
    const double yaw_right = app.session().find_cell(c_viz)->params["yaw_deg"].get<double>();
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Released, x_right, y_mid));

    CHECK(yaw_left < 0.0);
    CHECK(yaw_right > 100.0);
    CHECK(yaw_right > yaw_left + 100.0);

    // Mouse wheel over slider nudges value down cleanly
    app.handle_event(make_mouse_ev(ftxui::Mouse::WheelDown, ftxui::Mouse::Pressed, x_right, y_mid));
    const double yaw_wheel = app.session().find_cell(c_viz)->params["yaw_deg"].get<double>();
    CHECK(yaw_wheel < yaw_right);
  }

  // Test mouse click on [ALWAYS RERUN] toggle and [▶Run] button
  const auto* always_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::ToggleAlwaysRerun);
  CHECK(always_hit != nullptr);
  CHECK(!app.session().policy().always_rerun_all);
  if (always_hit && always_hit->box) {
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                   always_hit->box->x_min + 1, always_hit->box->y_min));
    CHECK(app.session().policy().always_rerun_all);
  }
  const std::string always_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(always_frame.find("ALWAYS RERUN") != std::string::npos);

  const auto* run_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::RunCell, c_viz);
  CHECK(run_hit != nullptr);
  if (run_hit && run_hit->box) {
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                   run_hit->box->x_min + 1, run_hit->box->y_min));
    CHECK(app.session().find_cell(c_viz)->state == tvb::workbench::CellState::Clean);
  }

  app.shutdown();
}

void test_auto_rerun_stale_always_and_branching() {
  std::cout << "[RUN ] auto_rerun_stale_always_and_branching\n";
  const fs::path tmp = fresh_temp_dir("reactive_branch");
  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string()));

  // Fast cell + Queued simulation cell
  const std::string c_kit = app.session().add_cell("data.create_synthetic_kit", {}, "", true);
  const std::string c_sim = app.session().add_cell("sim.run_mosaic", {{"length_ms", 40.0}}, c_kit, true);
  CHECK(!c_kit.empty() && !c_sim.empty());

  // Under default policy (< 1.0s), Queued sim.run_mosaic stays Pending (stale_count > 0)
  CHECK(app.session().find_cell(c_kit)->state == tvb::workbench::CellState::Clean);
  CHECK(app.session().find_cell(c_sim)->state == tvb::workbench::CellState::Pending);
  CHECK(app.session().stale_count() >= 1u);

  const std::string stale_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(stale_frame.find("Run Stale") != std::string::npos);

  // Press 'R' to run stale cells
  app.handle_event(ftxui::Event::Character('R'));
  app.jobs().wait();
  const bool dirty = app.poll_jobs_and_telemetry();
  CHECK(dirty);
  CHECK(app.session().find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
  CHECK(app.session().stale_count() == 0u);

  // Mark sim as having taken 2500ms (> 1000ms threshold); editing length_ms marks STALE (not auto-rerun)
  app.session().find_cell_mut(c_sim)->last_elapsed_ms = 2500.0;
  app.session().set_cell_param(c_sim, "length_ms", 50.0);
  CHECK(app.session().find_cell(c_sim)->state == tvb::workbench::CellState::Stale);
  CHECK(app.session().stale_count() == 1u);

  // Toggle ALWAYS RERUN via '!' and edit again -> automatically queues/runs!
  app.handle_event(ftxui::Event::Character('!'));
  CHECK(app.session().policy().always_rerun_all);
  app.session().set_cell_param(c_sim, "length_ms", 45.0);
  app.jobs().wait();
  app.poll_jobs_and_telemetry();
  CHECK(app.session().find_cell(c_sim)->state == tvb::workbench::CellState::Clean);

  // Cycle auto-rerun threshold via 'A'
  app.handle_event(ftxui::Event::Character('!'));  // turn always off
  CHECK(!app.session().policy().always_rerun_all);
  app.handle_event(ftxui::Event::Character('A'));  // 1.0s -> 2.0s
  CHECK(std::fabs(app.session().policy().threshold_ms - 2000.0) < 1.0);
  app.handle_event(ftxui::Event::Character('A'));  // 2.0s -> 5.0s
  CHECK(std::fabs(app.session().policy().threshold_ms - 5000.0) < 1.0);
  app.handle_event(ftxui::Event::Character('A'));  // 5.0s -> 0.5s
  CHECK(std::fabs(app.session().policy().threshold_ms - 500.0) < 1.0);
  app.handle_event(ftxui::Event::Character('A'));  // 0.5s -> OFF
  CHECK(!app.session().policy().enabled);
  app.handle_event(ftxui::Event::Character('A'));  // OFF -> 1.0s
  CHECK(app.session().policy().enabled);
  CHECK(std::fabs(app.session().policy().threshold_ms - 1000.0) < 1.0);

  // Branch forking ('f') and switching ('b') + shared prefix delete protection
  app.focus_cell(c_sim);
  app.handle_event(ftxui::Event::Character('f'));
  CHECK(app.session().branches().size() == 2u);
  CHECK(app.session().active_branch_id() != "main");
  const std::string b2_id = app.session().active_branch_id();

  // Attempting to delete shared-prefix cell on Branch 2 must NOT delete it
  app.focus_cell(c_kit);
  app.handle_event(ftxui::Event::Character('d'));
  CHECK(app.session().find_cell(c_kit) != nullptr);

  // Add a branch-2-only cell, then switch back to main via 'b'
  const std::string c_b2 = app.session().add_cell("analyze.run", {{"kind", "fc"}}, c_sim, true);
  CHECK(!c_b2.empty());
  CHECK(app.session().active_branch_cells().size() == 3u);

  app.handle_event(ftxui::Event::Character('b'));
  CHECK(app.session().active_branch_id() == "main");
  CHECK(app.session().active_branch_cells().size() == 2u);

  // Switch back to Branch 2 and delete branch-owned cell via 'd'
  app.handle_event(ftxui::Event::Character('b'));
  CHECK(app.session().active_branch_id() == b2_id);
  app.focus_cell(c_b2);
  app.handle_event(ftxui::Event::Character('d'));
  CHECK(app.session().active_branch_cells().size() == 2u);

  app.shutdown();
}

void test_queue_quit_confirm_resume_and_responsive() {
  std::cout << "[RUN ] queue_quit_confirm_resume_and_responsive\n";
  const fs::path tmp = fresh_temp_dir("resume_modals");
  std::string saved_id;

  {
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string()));

    // Launch starter card [5] (MPR Bifurcation Map in Zone 2) via '5'
    app.handle_event(ftxui::Event::Character('5'));
    CHECK(app.session().active_branch_cells().size() == 3u);
    CHECK(!app.session().active_branch_cells()[0]->scenes.empty());

    // Verify responsive sidebar auto-collapse at 80x24 vs 148x40 + zero Kitty escapes across themes
    CHECK(app.effective_show_left(148) && app.effective_show_right(148));
    CHECK(!app.effective_show_left(80) && !app.effective_show_right(80));
    const std::string wide = app.render_offscreen_ansi(148, 40, false);
    const std::string narrow = app.render_offscreen_ansi(80, 24, false);
    CHECK(wide.find("SESSION OUTLINE") != std::string::npos);
    CHECK(wide.find("RESOURCE MONITOR") != std::string::npos);
    CHECK(wide.find("WORK QUEUE") != std::string::npos);
    CHECK(wide.find("CELL INSPECTOR") != std::string::npos);
    CHECK(wide.find("DOCS") != std::string::npos);
    CHECK(wide.find("PARAMETERS") != std::string::npos);
    CHECK(wide.find("EXECUTION LOGS") != std::string::npos);
    CHECK(!app.session().active_branch_cells()[0]->logs.empty());
    CHECK(narrow.find("SESSION OUTLINE") == std::string::npos);
    CHECK(narrow.find("CELL INSPECTOR") == std::string::npos);
    for (int t = 0; t < 4; ++t) {
      app.set_theme(static_cast<tvb_gui::tui::TuiTheme>(t));
      const std::string f = app.render_offscreen_ansi(140, 38, false);
      CHECK(f.size() > 300u);
      CHECK(f.find("\xF4\x8E\xBB\xAE") == std::string::npos);
    }

    // Modal isolation: Help modal intercepts 'd' so cell is NOT deleted
    const size_t n_cells = app.session().active_branch_cells().size();
    app.handle_event(ftxui::Event::Character('?'));
    CHECK(app.show_help);
    CHECK(app.render_offscreen_ansi(140, 38, false).find("KEYBOARD & MOUSE") != std::string::npos);
    app.handle_event(ftxui::Event::Character('d'));
    CHECK(app.session().active_branch_cells().size() == n_cells);
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.show_help);

    // 'Q' toggles Queue modal and NEVER quits
    bool quit_hit = false;
    app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
    CHECK(!quit_hit && app.show_queue);
    CHECK(app.render_offscreen_ansi(140, 38, false).find("WORK QUEUE") != std::string::npos);
    app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
    CHECK(!quit_hit && !app.show_queue);

    // 'q' opens Quit-Confirm when background job is running
    std::atomic<bool> gate{false};
    app.jobs().launch_generic_task(
        tvb_gui::app::JobKind::SingleSimulation, "BusyGateTask",
        [&](const std::atomic<bool>& cancel) {
          while (!gate.load() && !cancel.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          tvb_gui::app::JobCompletionEvent ev;
          ev.kind = tvb_gui::app::JobKind::SingleSimulation;
          ev.success = !cancel.load();
          ev.cancelled = cancel.load();
          ev.title = "BusyGateTask";
          ev.message = "done";
          return ev;
        });
    for (int i = 0; i < 40 && !app.jobs().is_busy(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    app.handle_event(ftxui::Event::Character('q'), [&]() { quit_hit = true; });
    CHECK(!quit_hit && app.show_quit_confirm);
    CHECK(app.render_offscreen_ansi(140, 38, false).find("CONFIRM QUIT") != std::string::npos);
    app.handle_event(ftxui::Event::Character('n'), [&]() { quit_hit = true; });
    CHECK(!quit_hit && !app.show_quit_confirm);

    app.handle_event(ftxui::Event::Character('q'), [&]() { quit_hit = true; });
    CHECK(app.show_quit_confirm);
    app.handle_event(ftxui::Event::Character('y'), [&]() { quit_hit = true; });
    CHECK(quit_hit);
    gate.store(true);

    saved_id = app.session().session_id();
    app.shutdown();
  }

  // Resume via -c (continue_latest)
  {
    tvb_gui::tui::TuiApp resumed_latest;
    tvb_gui::tui::TuiInitOptions opts;
    opts.storage_root = tmp.string();
    opts.continue_latest = true;
    CHECK(resumed_latest.init(opts));
    CHECK(resumed_latest.session().session_id() == saved_id);
    CHECK(resumed_latest.session().active_branch_cells().size() == 3u);
    CHECK(!resumed_latest.session().active_branch_cells()[0]->scenes.empty());
    resumed_latest.shutdown();
  }

  // Resume via --continue <4-char-prefix>
  {
    tvb_gui::tui::TuiApp resumed_prefix;
    tvb_gui::tui::TuiInitOptions opts;
    opts.storage_root = tmp.string();
    opts.continue_hash = saved_id.substr(0, 4);
    CHECK(resumed_prefix.init(opts));
    CHECK(resumed_prefix.session().session_id() == saved_id);
    CHECK(resumed_prefix.session().active_branch_cells().size() == 3u);
    CHECK(!resumed_prefix.session().active_branch_cells()[0]->scenes.empty());
    const std::string resumed_ansi = resumed_prefix.render_offscreen_ansi(140, 38, false);
    CHECK(resumed_ansi.find(saved_id) != std::string::npos);
    CHECK(resumed_ansi.find("\xF4\x8E\xBB\xAE") == std::string::npos);
    resumed_prefix.shutdown();
  }
}

void test_from_scratch_and_fuzzy_param_picker() {
  std::cout << "[RUN ] from_scratch_and_fuzzy_param_picker\n";
  const fs::path tmp = fresh_temp_dir("from_scratch_picker");
  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string()));

  // 1. Start from scratch by pressing '3' -> atomic conn.synthetic brick
  app.handle_event(ftxui::Event::Character('3'));
  CHECK(app.session().active_branch_cells().size() == 1u);
  CHECK(app.session().active_branch_cells()[0]->tool_id == "conn.synthetic");
  CHECK(app.session().active_branch_cells()[0]->state == tvb::workbench::CellState::Clean);

  const std::string after_conn = app.render_offscreen_ansi(148, 40, false);
  CHECK(after_conn.find("mosaic.add_subnetwork") != std::string::npos);

  // 2. Build 2-subnetwork corticothalamic Mosaic + 1D bifurcation + param.space + feature.pipeline + sweep
  const std::string c_conn = app.session().active_branch_cells()[0]->id;
  const std::string c_s0 = app.session().add_cell(
      "mosaic.add_subnetwork",
      {{"name", "cortex"}, {"model", "MontbrioPazoRoxin"},
       {"node_start", 0}, {"node_end", 12}, {"dt", 0.5},
       {"intra_a", 0.15}, {"noise_nsig", 0.001}, {"length_ms", 50.0}},
      c_conn, true);
  const std::string c_s1 = app.session().add_cell(
      "mosaic.add_subnetwork",
      {{"name", "thalamus"}, {"model", "Generic2dOscillator"},
       {"node_start", 12}, {"node_end", 16}, {"dt", 0.5},
       {"intra_a", 0.10}, {"noise_nsig", 0.001}, {"length_ms", 50.0}},
      c_s0, true);
  const std::string c_proj = app.session().add_cell(
      "mosaic.add_projection",
      {{"name", "c2t"}, {"src_subnet", 0}, {"tgt_subnet", 1}, {"coupling_a", 0.05}},
      c_s1, true);
  const std::string c_bif = app.session().add_cell(
      "dyn.continue_1d",
      {{"subnet_idx", 0}, {"param_name", "eta"}, {"p_min", -10.0}, {"p_max", 2.0}, {"continue_lc", false}},
      c_proj, true);
  const std::string c_ps = app.session().add_cell(
      "param.space",
      {{"seed_from_dyn", true}, {"axis0_steps", 2}, {"axis1_steps", 2}},
      c_bif, true);
  const std::string c_fp = app.session().add_cell(
      "feature.pipeline",
      {{"burn_in_ms", 10.0}, {"display_metric", "rms"}},
      c_ps, true);
  const std::string c_sw = app.session().add_cell(
      "explore.run_sweep",
      {{"length_ms", 50.0}},
      c_fp, true);

  CHECK(!c_s0.empty() && !c_s1.empty() && !c_proj.empty() && !c_bif.empty() &&
        !c_ps.empty() && !c_fp.empty() && !c_sw.empty());
  CHECK(app.session().find_cell(c_ps)->state == tvb::workbench::CellState::Clean);
  CHECK(app.session().find_cell(c_ps)->payload["parameter_space"]["seeded_from_dyn"].get<bool>());

  // 3. Focus param.space and inspect its chips + Right Inspector
  app.focus_cell(c_ps);
  app.refresh_project_state();
  const std::string ps_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(ps_frame.find("PARAMETER SPACE") != std::string::npos);
  CHECK(ps_frame.find("[BIF-SEEDED]") != std::string::npos);
  CHECK(ps_frame.find("axis0:") != std::string::npos);
  CHECK(ps_frame.find("axis1:") != std::string::npos);

  // 4. Open Fuzzy Parameter Picker via mouse click on axis1_key chip, filter for "proj0", pick it!
  const auto* ax1_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::ParamPicker, c_ps, "axis1_key");
  CHECK(ax1_hit != nullptr);
  if (ax1_hit && ax1_hit->box) {
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                   ax1_hit->box->x_min + 1, ax1_hit->box->y_min));
    CHECK(app.param_picker_open());
    const std::string picker_frame = app.render_offscreen_ansi(148, 40, false);
    CHECK(picker_frame.find("FUZZY PARAMETER PICKER") != std::string::npos);
    CHECK(picker_frame.find("PICKER") != std::string::npos);
    CHECK(picker_frame.find("none") != std::string::npos);

    for (char ch : std::string("proj0")) {
      app.handle_event(ftxui::Event::Character(ch));
    }
    CHECK(app.param_picker_query() == "proj0");
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.param_picker_open());
    const auto* ps_cell = app.session().find_cell(c_ps);
    CHECK(ps_cell->params["axis1_key"].get<std::string>() == "proj0.coupling.a");
    CHECK(ps_cell->state == tvb::workbench::CellState::Clean);
  }

  // 5. Switch axis0_dist to LogNormal via keyboard (Tab to dist0 chip + 'l')
  app.focus_cell(c_ps);
  app.handle_event(ftxui::Event::Tab);  // idx 0 = axis0_key
  app.handle_event(ftxui::Event::Tab);  // idx 1 = axis0_dist
  app.handle_event(ftxui::Event::Character('l'));
  CHECK(app.session().find_cell(c_ps)->params["axis0_dist"].get<std::string>() == "LogNormal");

  // 6. Run queued sweep via 'R' and verify clean 2D heatmap scene
  app.handle_event(ftxui::Event::Character('R'));
  app.jobs().wait();
  app.poll_jobs_and_telemetry();
  CHECK(app.session().find_cell(c_sw)->state == tvb::workbench::CellState::Clean);
  CHECK(!app.session().find_cell(c_sw)->scenes.empty());

  app.focus_cell(c_sw);
  const std::string sw_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(sw_frame.find("explore.run_sweep") != std::string::npos);
  CHECK(sw_frame.find("\xF4\x8E\xBB\xAE") == std::string::npos);

  // 7. Also verify stage badges in composer dropdown ([ANAT], [MOSA], [SPAC])
  app.handle_event(ftxui::Event::Character('a'));
  for (char ch : std::string("param.space")) {
    app.handle_event(ftxui::Event::Character(ch));
  }
  const std::string comp_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(comp_frame.find("[SPAC]") != std::string::npos);
  app.handle_event(ftxui::Event::Escape);

  app.shutdown();
}

void test_file_browser_npz_and_node_picker() {
  std::cout << "[RUN ] file_browser_npz_and_node_picker\n";
  const fs::path tmp = fresh_temp_dir("file_node_picker");

  // Create a real 8-region Connectivity .npz with labels, cortical, and hemispheres
  const fs::path conn_npz = tmp / "sample_8reg.npz";
  {
    auto make_npy = [](const std::string& descr, const std::string& shape_str,
                       const void* data, size_t nbytes) -> std::vector<uint8_t> {
      std::string hdr = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
      while ((10u + hdr.size() + 1u) % 64u != 0u) hdr.push_back(' ');
      hdr.push_back('\n');
      std::vector<uint8_t> out;
      out.insert(out.end(), {uint8_t(0x93), 'N', 'U', 'M', 'P', 'Y', 1, 0});
      const uint16_t hl = static_cast<uint16_t>(hdr.size());
      out.push_back(static_cast<uint8_t>(hl & 0xFFu));
      out.push_back(static_cast<uint8_t>((hl >> 8) & 0xFFu));
      out.insert(out.end(), hdr.begin(), hdr.end());
      const uint8_t* p = static_cast<const uint8_t*>(data);
      out.insert(out.end(), p, p + nbytes);
      return out;
    };

    std::vector<double> w(64, 0.15);
    for (int i = 0; i < 8; ++i) w[i * 8 + i] = 0.0;
    const std::vector<std::string> labels = {
        "lPFC1", "lA1", "lV1", "lTHAL", "rPFC1", "rA1", "rV1", "rTHAL"};
    std::vector<uint32_t> u4(64, 0u);
    for (int i = 0; i < 8; ++i) {
      for (size_t c = 0; c < labels[i].size(); ++c) u4[i * 8 + c] = static_cast<uint32_t>(labels[i][c]);
    }
    const std::vector<int32_t> cort = {1, 1, 1, 0, 1, 1, 1, 0};
    const std::vector<int32_t> hemi = {0, 0, 0, 0, 1, 1, 1, 1};
    auto nw = make_npy("<f8", "(8, 8)", w.data(), w.size() * sizeof(double));
    auto nl = make_npy("<U8", "(8,)", u4.data(), u4.size() * sizeof(uint32_t));
    auto nc = make_npy("<i4", "(8,)", cort.data(), cort.size() * sizeof(int32_t));
    auto nh = make_npy("<i4", "(8,)", hemi.data(), hemi.size() * sizeof(int32_t));
    mz_zip_archive zip{};
    CHECK(mz_zip_writer_init_file(&zip, conn_npz.string().c_str(), 0) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "weights.npy", nw.data(), nw.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "region_labels.npy", nl.data(), nl.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "cortical.npy", nc.data(), nc.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "hemispheres.npy", nh.data(), nh.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_finalize_archive(&zip) != 0);
    mz_zip_writer_end(&zip);
  }

  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string()));

  // 1. Welcome screen shows Load TVB 76 + Import Local File
  const std::string wframe = app.render_offscreen_ansi(148, 40, false);
  CHECK(wframe.find("Load TVB 76") != std::string::npos);
  CHECK(wframe.find("Import Local File") != std::string::npos);

  // 2. Press '2' -> adds data.import_file and automatically opens File Picker modal!
  app.handle_event(ftxui::Event::Character('2'));
  CHECK(app.file_picker_open());
  const std::string fp_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(fp_frame.find("IMPORT FILE") != std::string::npos);
  CHECK(fp_frame.find("FILE") != std::string::npos);

  // Type full path to sample_8reg.npz and press Return -> imports Connectivity + heatmap!
  for (char ch : conn_npz.string()) {
    app.handle_event(ftxui::Event::Character(ch));
  }
  app.handle_event(ftxui::Event::Return);
  CHECK(!app.file_picker_open());
  CHECK(app.session().active_branch_cells().size() == 1u);
  const auto* imp_cell = app.session().active_branch_cells()[0];
  CHECK(imp_cell->tool_id == "data.import_file");
  CHECK(imp_cell->state == tvb::workbench::CellState::Clean);
  CHECK(!imp_cell->scenes.empty());

  // 3. Add mosaic.add_subnetwork (thalamus), open Node Picker modal, select Subcortical via preset!
  const std::string c_s0 = app.session().add_cell(
      "mosaic.add_subnetwork", {{"name", "thalamus"}}, imp_cell->id, true);
  CHECK(!c_s0.empty());
  app.focus_cell(c_s0);
  app.refresh_project_state();
  (void)app.render_offscreen_ansi(148, 40, false);

  const auto* np_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::NodePicker, c_s0, "nodes");
  CHECK(np_hit != nullptr);
  if (np_hit && np_hit->box) {
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                   np_hit->box->x_min + 1, np_hit->box->y_min));
    CHECK(app.node_picker_open());
    const std::string np_frame = app.render_offscreen_ansi(148, 40, false);
    CHECK(np_frame.find("ASSIGN SUBNETWORK NODES") != std::string::npos);
    CHECK(np_frame.find("lTHAL") != std::string::npos);
    CHECK(np_frame.find("NODES") != std::string::npos);

    // Ctrl+S (Subcortical) + Return (Apply) -> assigns nodes "3,7"!
    app.handle_event(ftxui::Event::Character('\x13'));
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.node_picker_open());
    CHECK(app.session().find_cell(c_s0)->params["nodes"].get<std::string>() == "3,7");
    CHECK(app.session().find_cell(c_s0)->state == tvb::workbench::CellState::Clean);
  }

  // 4. Add 2nd subnetwork (cortex), open Node Picker, press Ctrl+U (Free/Unassigned) + Return -> "0:3,4:7"!
  const std::string c_s1 = app.session().add_cell(
      "mosaic.add_subnetwork", {{"name", "cortex"}, {"model", "MontbrioPazoRoxin"}}, c_s0, true);
  CHECK(!c_s1.empty());
  app.focus_cell(c_s1);
  app.refresh_project_state();
  app.handle_event(ftxui::Event::Tab);     // focus [name ✎] chip (idx 0)
  app.handle_event(ftxui::Event::Tab);     // focus [nodes: ... ⌕] chip (idx 1)
  app.handle_event(ftxui::Event::Return);  // open Node Picker!
  CHECK(app.node_picker_open());
  const std::string np2_frame = app.render_offscreen_ansi(148, 40, false);
  CHECK(np2_frame.find("s0:thalamus") != std::string::npos);
  app.handle_event(ftxui::Event::Character('\x15'));  // Ctrl+U: Free/Unassigned
  app.handle_event(ftxui::Event::Return);             // Apply!
  CHECK(!app.node_picker_open());
  CHECK(app.session().find_cell(c_s1)->params["nodes"].get<std::string>() == "0:3,4:7");
  CHECK(app.session().find_cell(c_s1)->state == tvb::workbench::CellState::Clean);

  app.shutdown();
}

void test_model_configure_params_editor_and_cross_session_regime() {
  std::cout << "[RUN ] model_configure_params_editor_and_cross_session_regime\n";
  const fs::path tmp = fresh_temp_dir("regime_editor");

  // Session 1: configure & label "MPR_Bistable" via TextInput + ModelParams modals
  {
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string()));

    const std::string c_reg = app.session().add_cell("model.configure", {}, "", true);
    CHECK(!c_reg.empty());
    app.focus_cell(c_reg);
    app.refresh_project_state();

    // Open [label ✎] modal (idx 1 after [preset ▾] at idx 0), type "MPR_Bistable", press Return
    app.handle_event(ftxui::Event::Tab);  // idx 0 = preset
    app.handle_event(ftxui::Event::Tab);  // idx 1 = label
    app.handle_event(ftxui::Event::Return);
    CHECK(app.text_input_open());
    CHECK(app.render_offscreen_ansi(148, 40, false).find("RENAME") != std::string::npos);
    for (char ch : std::string("MPR_Bistable")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.text_input_open());
    CHECK(app.session().find_cell(c_reg)->params["label"].get<std::string>() == "MPR_Bistable");

    // Open [params ⌕] modal (idx 3), enter exact value "1.25" on first param, press Return + Esc
    app.handle_event(ftxui::Event::Tab);  // idx 2 = model
    app.handle_event(ftxui::Event::Tab);  // idx 3 = params
    app.handle_event(ftxui::Event::Return);
    CHECK(app.model_params_open());
    const std::string mp_frame = app.render_offscreen_ansi(148, 40, false);
    CHECK(mp_frame.find("MODEL PARAMETERS") != std::string::npos);
    CHECK(mp_frame.find("PARAMS") != std::string::npos);
    for (char ch : std::string("1.25")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.model_params_open());

    const std::string frame1 = app.render_offscreen_ansi(148, 40, false);
    CHECK(frame1.find("[REGM]") != std::string::npos);
    CHECK(frame1.find("MPR_Bistable") != std::string::npos);
    app.shutdown();
  }

  // Session 2: fresh session binds saved "MPR_Bistable" from Session 1 onto mosaic.add_subnetwork!
  {
    tvb_gui::tui::TuiApp app2;
    CHECK(app2.init(tmp.string()));
    const std::string c_conn = app2.session().add_cell("conn.synthetic", {{"n_regions", 8}}, "", true);
    const std::string c_sub = app2.session().add_cell("mosaic.add_subnetwork", {}, c_conn, true);
    app2.focus_cell(c_sub);
    app2.refresh_project_state();

    // Cycle [regime←...] chip (idx 3) once -> binds "gid:<MPR_Bistable>"!
    app2.handle_event(ftxui::Event::Tab);  // 0: name
    app2.handle_event(ftxui::Event::Tab);  // 1: nodes
    app2.handle_event(ftxui::Event::Tab);  // 2: model
    app2.handle_event(ftxui::Event::Tab);  // 3: regime binding
    app2.handle_event(ftxui::Event::Character('l'));
    const std::string frame2 = app2.render_offscreen_ansi(148, 40, false);
    CHECK(frame2.find("MPR_Bistable") != std::string::npos);
    CHECK(app2.session().find_cell(c_sub)->payload["mosaic_summary"]["subnets"][0]["model"] == "MontbrioPazoRoxin");
    app2.shutdown();
  }
}

void test_project_library_provenance_and_rename() {
  std::cout << "[RUN ] project_library_provenance_and_rename\n";
  const fs::path tmp = fresh_temp_dir("proj_library");
  std::string sess1_id;

  // Session 1: name session ("Regime Study"), rename branch ("exp1"), create SupHopf_Critical preset
  {
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string()));

    // Rename session via 'N'
    app.handle_event(ftxui::Event::Character('N'));
    CHECK(app.text_input_open());
    for (char ch : std::string("Regime Study")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.text_input_open());
    CHECK(app.session().title() == "Regime Study");

    // Rename active branch via 'B'
    app.handle_event(ftxui::Event::Character('B'));
    CHECK(app.text_input_open());
    for (char ch : std::string("exp1")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.text_input_open());
    std::string bname;
    for (const auto& b : app.session().branches()) {
      if (b.id == app.session().active_branch_id()) bname = b.name;
    }
    CHECK(bname == "exp1");

    // Add model.configure and cycle [preset ▾] (idx 0) to SupHopf_Critical
    const std::string c_reg = app.session().add_cell("model.configure", {}, "", true);
    CHECK(!c_reg.empty());
    app.focus_cell(c_reg);
    app.refresh_project_state();
    app.handle_event(ftxui::Event::Tab);  // idx 0 = preset
    CHECK(app.focused_chip_idx() == 0);
    app.handle_event(ftxui::Event::Character('l'));  // MPR_Bistable
    app.handle_event(ftxui::Event::Character('l'));  // MPR_Oscillatory
    app.handle_event(ftxui::Event::Character('l'));  // SupHopf_Critical
    const auto* reg_cell = app.session().find_cell(c_reg);
    CHECK(reg_cell != nullptr);
    CHECK(reg_cell->params["preset"].get<std::string>() == "SupHopf_Critical");
    CHECK(reg_cell->payload["model"].get<std::string>() == "SupHopf");
    CHECK(reg_cell->payload["label"].get<std::string>() == "SupHopf_Critical");

    const std::string f1 = app.render_offscreen_ansi(148, 40, false);
    CHECK(f1.find("Regime Study") != std::string::npos);
    CHECK(f1.find("exp1") != std::string::npos);
    CHECK(f1.find("SupHopf_Critical") != std::string::npos);

    sess1_id = app.session().session_id();
    app.shutdown();
  }

  // Session 2: open Project Library via 'P', verify provenance, test [Rename] and [Jump] to Session 1
  {
    tvb_gui::tui::TuiApp app2;
    CHECK(app2.init(tmp.string()));
    CHECK(app2.session().session_id() != sess1_id);

    app2.handle_event(ftxui::Event::Character('P'));
    CHECK(app2.library_open());
    const std::string lib_frame = app2.render_offscreen_ansi(148, 40, false);
    CHECK(lib_frame.find("PROJECT LIBRARY") != std::string::npos);
    CHECK(lib_frame.find("LIB") != std::string::npos);
    CHECK(lib_frame.find("SupHopf_Critical") != std::string::npos);
    CHECK(lib_frame.find("#" + sess1_id) != std::string::npos);

    // Click [Rename] action button (index = 2) and rename to "SupHopf_Renamed"
    const auto* ren_hit = find_hit_by_kind(app2, tvb_gui::tui::HitKind::LibraryAction, "", "", 2);
    CHECK(ren_hit != nullptr);
    if (ren_hit && ren_hit->box) {
      app2.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                      ren_hit->box->x_min + 1, ren_hit->box->y_min));
      CHECK(app2.text_input_open());
      for (char ch : std::string("SupHopf_Renamed")) {
        app2.handle_event(ftxui::Event::Character(ch));
      }
      app2.handle_event(ftxui::Event::Return);
      CHECK(!app2.text_input_open());
      CHECK(app2.library_open());
    }
    const std::string lib_renamed = app2.render_offscreen_ansi(148, 40, false);
    CHECK(lib_renamed.find("SupHopf_Renamed") != std::string::npos);
    CHECK(lib_renamed.find("#" + sess1_id) != std::string::npos);

    // Click [Jump] action button (index = 3) -> jumps directly back to Session 1!
    const auto* jmp_hit = find_hit_by_kind(app2, tvb_gui::tui::HitKind::LibraryAction, "", "", 3);
    CHECK(jmp_hit != nullptr);
    if (jmp_hit && jmp_hit->box) {
      app2.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                      jmp_hit->box->x_min + 1, jmp_hit->box->y_min));
      CHECK(!app2.library_open());
      CHECK(app2.session().session_id() == sess1_id);
      CHECK(app2.session().title() == "Regime Study");
      std::string bname2;
      for (const auto& b : app2.session().branches()) {
        if (b.id == app2.session().active_branch_id()) bname2 = b.name;
      }
      CHECK(bname2 == "exp1");
    }

    // Re-open Project Library and press Ctrl+N -> starts dyn.phase_plane_2d bound to renamed SupHopf regime!
    app2.handle_event(ftxui::Event::Character('P'));
    CHECK(app2.library_open());
    app2.handle_event(ftxui::Event::Character('\x0E'));  // Ctrl+N
    CHECK(!app2.library_open());
    const auto* pp = app2.session().find_cell(app2.focused_cell_id());
    CHECK(pp != nullptr && pp->tool_id == "dyn.phase_plane_2d");
    CHECK(pp->state == tvb::workbench::CellState::Clean);
    CHECK(pp->payload["model"].get<std::string>() == "SupHopf");
    const std::string pp_frame = app2.render_offscreen_ansi(148, 40, false);
    CHECK(pp_frame.find("model: SupHopf") != std::string::npos);
    CHECK(pp_frame.find("regime") != std::string::npos);

    // Verify Help modal documents P, N, B
    app2.handle_event(ftxui::Event::Character('?'));
    const std::string help_frame = app2.render_offscreen_ansi(148, 40, false);
    CHECK(help_frame.find("P:Project Library") != std::string::npos);
    CHECK(help_frame.find("N:Rename Session") != std::string::npos);
    CHECK(help_frame.find("B:Rename Branch") != std::string::npos);
    app2.handle_event(ftxui::Event::Escape);

    app2.shutdown();
  }
}

void test_tui_review_regressions() {
  std::cout << "[RUN ] tui_review_regressions\n";
  const fs::path tmp = fresh_temp_dir("review_regressions");

  // 1. Empty Project Library actions + AmortizedPosterior / Surface [+New ^N] +
  //    two-step delete confirmation (Ctrl+X twice) + Jump via Ctrl+G + stale modal hit protection
  {
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string()));

    // Empty Project Library: all actions must be safe no-ops without crashing
    app.handle_event(ftxui::Event::Character('P'));
    CHECK(app.library_open());
    (void)app.render_offscreen_ansi(148, 40, false);
    app.handle_event(ftxui::Event::Return);      // Bind on empty
    app.handle_event(ftxui::Event::CtrlN);       // New on empty
    app.handle_event(ftxui::Event::CtrlR);       // Rename on empty
    app.handle_event(ftxui::Event::CtrlG);       // Jump on empty
    app.handle_event(ftxui::Event::CtrlX);       // Delete on empty
    CHECK(app.library_open());
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.library_open());

    // Store an AmortizedPosterior and a Surface in the project DAO (with origin session tag)
    const std::string sess1_id = app.session().session_id();
    tvb_gui::AmortizedPosteriorData post;
    post.gid = tvb_gui::Uuid::generate();
    post.title = "TestPosterior";
    post.tvbn_blob = {1, 2, 3, 4};
    post.loss_history = {0.4};
    post.val_loss_history = {0.5};
    post.param_dim = 1;
    post.feature_dim = 1;
    post.param_names = {"a"};
    post.feature_names = {"rms"};
    CHECK(app.dao().store_posterior(app.active_project().id, post));
    CHECK(app.dao().tag_datatype_origin_session(post.gid.str(), sess1_id));

    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(8, 12, 60.0);
    surf.title = "TestSurface";
    CHECK(app.dao().store_surface(app.active_project().id, surf));
    CHECK(app.dao().tag_datatype_origin_session(surf.gid.str(), sess1_id));

    app.refresh_project_state();
    app.save_session(nullptr);

    // Open Project Library, filter for TestPosterior -> Ctrl+N creates sbi.infer_observation bound to posterior_gid
    app.handle_event(ftxui::Event::Character('P'));
    CHECK(app.library_open());
    for (char ch : std::string("TestPosterior")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::CtrlN);
    CHECK(!app.library_open());
    const auto* post_cell = app.session().find_cell(app.focused_cell_id());
    CHECK(post_cell != nullptr);
    if (post_cell) {
      CHECK(post_cell->tool_id == "sbi.infer_observation");
      auto bit = post_cell->input_bindings.find("posterior_gid");
      CHECK(bit != post_cell->input_bindings.end() && bit->second == "gid:" + post.gid.str());
    }

    // Open Project Library, filter for TestSurface -> Ctrl+N creates viz.brain bound to surface_gid
    app.handle_event(ftxui::Event::Character('P'));
    CHECK(app.library_open());
    for (char ch : std::string("TestSurface")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::CtrlN);
    CHECK(!app.library_open());
    const auto* surf_cell = app.session().find_cell(app.focused_cell_id());
    CHECK(surf_cell != nullptr);
    if (surf_cell) {
      CHECK(surf_cell->tool_id == "viz.brain");
      auto bit = surf_cell->input_bindings.find("surface_gid");
      CHECK(bit != surf_cell->input_bindings.end() && bit->second == "gid:" + surf.gid.str());
    }

    // Stale modal hit-target protection:
    // Open library, render to record modal button coordinates, close via Esc WITHOUT re-rendering,
    // then click the recorded [+New ^N] coordinate — must NOT add a new cell!
    const size_t cells_before_stale = app.session().active_branch_cells().size();
    app.handle_event(ftxui::Event::Character('P'));
    CHECK(app.library_open());
    (void)app.render_offscreen_ansi(148, 40, false);
    const auto* new_btn = find_hit_by_kind(app, tvb_gui::tui::HitKind::LibraryAction, "", "", 1);
    CHECK(new_btn != nullptr && new_btn->box != nullptr);
    int stale_x = 0, stale_y = 0;
    if (new_btn && new_btn->box) {
      stale_x = new_btn->box->x_min + 1;
      stale_y = new_btn->box->y_min;
    }
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.library_open());
    // Send click at stale modal button coordinate with NO intermediate render
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed, stale_x, stale_y));
    CHECK(app.session().active_branch_cells().size() == cells_before_stale);

    // Two-step delete confirmation in Project Library (Ctrl+X twice)
    const size_t n_recs_before = app.records().size();
    app.handle_event(ftxui::Event::Character('P'));
    CHECK(app.library_open());
    for (char ch : std::string("TestSurface")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::CtrlX);  // First press: arm confirmation
    CHECK(app.records().size() == n_recs_before);
    const std::string confirm_frame = app.render_offscreen_ansi(148, 40, false);
    CHECK(confirm_frame.find("Confirm Del?") != std::string::npos);
    app.handle_event(ftxui::Event::CtrlX);  // Second press: permanently delete
    CHECK(app.records().size() == n_recs_before - 1u);
    app.handle_event(ftxui::Event::Escape);

    app.shutdown();

    // Jump via Ctrl+G from a second session back to sess1_id
    tvb_gui::tui::TuiApp app2;
    CHECK(app2.init(tmp.string()));
    CHECK(app2.session().session_id() != sess1_id);
    app2.handle_event(ftxui::Event::Character('P'));
    CHECK(app2.library_open());
    for (char ch : std::string("TestPosterior")) app2.handle_event(ftxui::Event::Character(ch));
    app2.handle_event(ftxui::Event::CtrlG);
    CHECK(!app2.library_open());
    CHECK(app2.session().session_id() == sess1_id);
    app2.shutdown();
  }

  // 2. Param Picker scrolling past index 12 (with >12 params)
  {
    const fs::path tmp2 = fresh_temp_dir("review_param_scroll");
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp2.string()));

    const std::string c_ps = app.session().add_cell("param.space", {}, "", /*auto_run=*/false);
    CHECK(!c_ps.empty());
    auto* ps_mut = app.session().find_cell_mut(c_ps);
    CHECK(ps_mut != nullptr);
    nlohmann::json avail = nlohmann::json::array();
    for (int i = 0; i < 16; ++i) {
      avail.push_back({
          {"key", "param_" + std::to_string(i)},
          {"description", "Synthetic sweep param #" + std::to_string(i)},
          {"default_val", 0.5},
          {"lo", 0.0},
          {"hi", 1.0},
      });
    }
    ps_mut->payload["available_params"] = avail;
    app.focus_cell(c_ps);
    (void)app.render_offscreen_ansi(148, 40, false);

    // Open Param Picker for axis0_key via Tab + Return
    app.handle_event(ftxui::Event::Tab);     // idx 0 = axis0_key
    app.handle_event(ftxui::Event::Return);  // opens fuzzy param picker
    CHECK(app.param_picker_open());

    // Step down 14 times past index 12 -> should land on "param_14"!
    for (int i = 0; i < 14; ++i) {
      app.handle_event(ftxui::Event::ArrowDown);
    }
    const std::string scrolled_frame = app.render_offscreen_ansi(148, 40, false);
    CHECK(scrolled_frame.find("param_14") != std::string::npos);
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.param_picker_open());
    CHECK(app.session().find_cell(c_ps)->params["axis0_key"].get<std::string>() == "param_14");
    app.shutdown();
  }

  // 3. Model Param Editor parser ("1.2.3" rejected, "-2.5" and "1e+2" accepted) +
  //    dyn.phase_plane_2d [model] cycling cleanly out of dyn_range-bound SupHopf to MontbrioPazoRoxin
  {
    const fs::path tmp3 = fresh_temp_dir("review_model_dyn");
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp3.string()));

    // Create SupHopf_Critical regime via model.configure
    const std::string c_reg = app.session().add_cell(
        "model.configure", {{"preset", "SupHopf_Critical"}}, "", true);
    CHECK(!c_reg.empty());
    CHECK(app.session().find_cell(c_reg)->payload["model"].get<std::string>() == "SupHopf");

    // Open Model Param Editor on c_reg (chip idx 3) and test strict number parsing
    app.focus_cell(c_reg);
    app.handle_event(ftxui::Event::Tab);  // 0: preset
    app.handle_event(ftxui::Event::Tab);  // 1: label
    app.handle_event(ftxui::Event::Tab);  // 2: model
    app.handle_event(ftxui::Event::Tab);  // 3: params
    app.handle_event(ftxui::Event::Return);
    CHECK(app.model_params_open());

    // Enter valid "-2.5" on row 0 ("a")
    for (char ch : std::string("-2.5")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(std::fabs(app.session().find_cell(c_reg)->params["params"]["a"].get<double>() - (-2.5)) < 1e-9);

    // Enter malformed "1.2.3" -> must be rejected and NOT overwrite -2.5!
    for (char ch : std::string("1.2.3")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(std::fabs(app.session().find_cell(c_reg)->params["params"]["a"].get<double>() - (-2.5)) < 1e-9);
    CHECK(app.last_toast().find("Invalid number") != std::string::npos);

    // Enter scientific notation with explicit '+' ("1e+2") -> must be accepted as 100.0!
    for (char ch : std::string("1e+2")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Return);
    CHECK(std::fabs(app.session().find_cell(c_reg)->params["params"]["a"].get<double>() - 100.0) < 1e-9);
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.model_params_open());

    // Now test dyn.phase_plane_2d bound to SupHopf regime cycling [model] -> MontbrioPazoRoxin
    const std::string c_pp = app.session().add_cell("dyn.phase_plane_2d", {}, c_reg, true);
    CHECK(!c_pp.empty());
    CHECK(app.session().find_cell(c_pp)->payload["model"].get<std::string>() == "SupHopf");
    CHECK(app.session().find_cell(c_pp)->input_bindings.count("dyn_range") > 0);

    app.focus_cell(c_pp);
    (void)app.render_offscreen_ansi(148, 40, false);
    const auto* model_hit = find_hit_by_kind(app, tvb_gui::tui::HitKind::ParamEnum, c_pp, "model");
    CHECK(model_hit != nullptr && model_hit->box != nullptr);
    if (model_hit && model_hit->box) {
      // Cycle model enum across the full 30-model catalog until it hits MontbrioPazoRoxin
      // and verify dyn_range was detached so it does NOT snap back!
      bool reached_mpr = false;
      for (int step = 0; step < 40; ++step) {
        (void)app.render_offscreen_ansi(148, 40, false);
        const auto* mh = find_hit_by_kind(app, tvb_gui::tui::HitKind::ParamEnum, c_pp, "model");
        if (!mh || !mh->box) break;
        app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                       mh->box->x_min + 1, mh->box->y_min));
        const auto* pp = app.session().find_cell(c_pp);
        if (pp && pp->params.value("model", std::string()) == "MontbrioPazoRoxin") {
          reached_mpr = true;
          CHECK(pp->input_bindings.count("dyn_range") == 0);
          CHECK(pp->payload.value("model", std::string()) == "MontbrioPazoRoxin");
          break;
        }
      }
      CHECK(reached_mpr);
    }

    // 4. TextInput whitespace-only rejection, Esc cancel, and 80x24 narrow-terminal modal rendering
    const std::string orig_title = app.session().title();
    app.handle_event(ftxui::Event::Character('N'));
    CHECK(app.text_input_open());
    app.handle_event(ftxui::Event::Character(' '));
    app.handle_event(ftxui::Event::Character(' '));
    app.handle_event(ftxui::Event::Character(' '));
    app.handle_event(ftxui::Event::Return);
    CHECK(!app.text_input_open());
    CHECK(app.session().title() == orig_title);
    CHECK(app.last_toast().find("Name cannot be empty") != std::string::npos);

    // Esc cancel must preserve original title
    app.handle_event(ftxui::Event::Character('N'));
    CHECK(app.text_input_open());
    for (char ch : std::string("CancelledTitle")) app.handle_event(ftxui::Event::Character(ch));
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.text_input_open());
    CHECK(app.session().title() == orig_title);

    // 80x24 narrow-terminal rendering across modals without crash
    app.handle_event(ftxui::Event::Character('?'));
    CHECK(!app.render_offscreen_ansi(80, 24, false).empty());
    app.handle_event(ftxui::Event::Escape);

    app.handle_event(ftxui::Event::Character('Q'));
    CHECK(!app.render_offscreen_ansi(80, 24, false).empty());
    app.handle_event(ftxui::Event::Escape);

    app.handle_event(ftxui::Event::Character('S'));
    CHECK(!app.render_offscreen_ansi(80, 24, false).empty());
    app.handle_event(ftxui::Event::Escape);

    app.handle_event(ftxui::Event::Character('P'));
    CHECK(!app.render_offscreen_ansi(80, 24, false).empty());
    app.handle_event(ftxui::Event::Escape);

    app.handle_event(ftxui::Event::Character('N'));
    CHECK(!app.render_offscreen_ansi(80, 24, false).empty());
    app.handle_event(ftxui::Event::Escape);

    app.shutdown();
  }
}

void test_tui_composer_scroll_and_sbi_workflow() {
  std::cout << "[RUN ] tui_composer_scroll_and_sbi_workflow\n";
  const fs::path tmp = fresh_temp_dir("tui_composer_scroll_sbi");
  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string()));

  // Seed Connectivity -> Mosaic -> ParamSpace -> SimulationBank (queued sync via session)
  const std::string c_conn = app.session().add_cell("conn.synthetic", {{"n_regions", 4}}, "", true);
  const std::string c_mos = app.session().add_cell(
      "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 40.0}}, c_conn, true);
  const std::string c_ps = app.session().add_cell(
      "param.space", {{"axis0_key", "s0.intra.a"}, {"axis1_key", "none"}}, c_mos, true);
  const std::string c_bank = app.session().add_cell(
      "sbi.sample_bank", {{"n_sims", 16}, {"burn_in_ms", 5.0}}, c_ps, false);
  CHECK(app.session().run_cell(c_bank, false, false));
  app.jobs().wait();
  app.poll_jobs_and_telemetry();
  const auto* bank_cell = app.session().find_cell(c_bank);
  CHECK(bank_cell != nullptr && bank_cell->state == tvb::workbench::CellState::Clean);

  // Focusing an earlier cell (c_conn) must NOT prevent composer & Next: chips from tail-anchoring on c_bank!
  app.focus_cell(c_conn);
  const std::string frame_tail_check = app.render_offscreen_ansi(148, 40, false);
  CHECK(frame_tail_check.find("+sbi.train_posterior") != std::string::npos);

  // Open bottom composer ('/') and step ArrowDown past row 8 (no 8-row clamp!)
  app.handle_event(ftxui::Event::Character('/'));
  CHECK(app.composer_focused());
  const std::string frame_top = app.render_offscreen_ansi(148, 40, false);
  CHECK(frame_top.find("(1-8 of ") != std::string::npos);

  for (int i = 0; i < 10; ++i) {
    app.handle_event(ftxui::Event::ArrowDown);
  }
  const std::string frame_scrolled = app.render_offscreen_ansi(148, 40, false);
  CHECK(frame_scrolled.find("(4-11 of ") != std::string::npos);

  // Mouse wheel down while composer focused continues advancing without closing composer
  app.handle_event(make_mouse_ev(ftxui::Mouse::WheelDown, ftxui::Mouse::Pressed, 20, 35));
  CHECK(app.composer_focused());
  const std::string frame_wheel = app.render_offscreen_ansi(148, 40, false);
  CHECK(frame_wheel.find("(5-12 of ") != std::string::npos);

  // Test Ctrl+U clears composer query without closing composer
  app.handle_event(ftxui::Event::Character('x'));
  CHECK(app.composer_query() == "x");
  app.handle_event(ftxui::Event::CtrlU);
  CHECK(app.composer_focused() && app.composer_query().empty());

  // Re-scroll past row 8 and click a visible scrolled ComposerPick hit target (index >= 8)
  for (int i = 0; i < 9; ++i) {
    app.handle_event(ftxui::Event::ArrowDown);
  }
  (void)app.render_offscreen_ansi(148, 40, false);
  const auto* pick_scrolled = find_hit_by_kind(app, tvb_gui::tui::HitKind::ComposerPick, "", "", 9);
  CHECK(pick_scrolled != nullptr && pick_scrolled->box != nullptr);
  if (pick_scrolled && pick_scrolled->box) {
    const std::string picked_id = pick_scrolled->target_id;
    app.handle_event(make_mouse_ev(ftxui::Mouse::Left, ftxui::Mouse::Pressed,
                                   pick_scrolled->box->x_min + 1, pick_scrolled->box->y_min));
    CHECK(!app.composer_focused());
    const auto cells_mid = app.session().active_branch_cells();
    CHECK(!cells_mid.empty() && cells_mid.back()->tool_id == picked_id);
  }

  // Re-open composer, type multi-token query with trailing space ("sbi 2 ") and insert Stage 2
  app.handle_event(ftxui::Event::Character('/'));
  for (char c : std::string("sbi 2 ")) {
    app.handle_event(ftxui::Event::Character(c));
  }
  CHECK(app.composer_query() == "sbi 2 ");
  const std::string frame_sbi2 = app.render_offscreen_ansi(148, 40, false);
  CHECK(frame_sbi2.find("sbi.train_posterior") != std::string::npos);

  app.handle_event(ftxui::Event::Return);
  CHECK(!app.composer_focused());
  const auto cells = app.session().active_branch_cells();
  CHECK(!cells.empty() && cells.back()->tool_id == "sbi.train_posterior");

  app.shutdown();
}

}  // namespace

int main() {
  test_soft_renderer_3d_and_2d();
  test_term_gfx_kitty_and_unicode();
  test_unicode_plots_and_nan_safety();
  test_session_stream_composer_and_chips();
  test_auto_rerun_stale_always_and_branching();
  test_queue_quit_confirm_resume_and_responsive();
  test_from_scratch_and_fuzzy_param_picker();
  test_file_browser_npz_and_node_picker();
  test_model_configure_params_editor_and_cross_session_regime();
  test_project_library_provenance_and_rename();
  test_tui_review_regressions();
  test_tui_composer_scroll_and_sbi_workflow();

  for (const auto& d : tui_temp_dirs_to_cleanup()) {
    std::error_code ec;
    fs::remove_all(d, ec);
  }
  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "All 12 TUI test suite(s) passed.\n";
  return 0;
}
