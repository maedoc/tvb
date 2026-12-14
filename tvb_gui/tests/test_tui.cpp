// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") Unit & Integration Tests.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/string.hpp>
#include <ftxui/screen/terminal.hpp>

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

  // 2D Oscilloscope + Heatmap + SBI Corner + Cohort Forest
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

  // Verify FTXUI string_width() treats U+10EEEE + ANY pair of the 128 Kitty
  // diacritics as single-column (width == 1) so Screen::ToString never skips cells.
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
    // Image ID 257 -> RGB(0, 1, 1) -> TrueColor SGR 38;2;0;1;1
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

void test_tui_app_headless_workspaces() {
  std::cout << "[RUN ] tui_app_headless_workspaces\n";
  const fs::path tmp = fresh_temp_dir("app");
  tvb_gui::tui::TuiApp app;
  CHECK(app.init(tmp.string(), tvb_gui::tui::GfxMode::HalfBlock));

  app.generate_synthetic_test_kit();
  app.poll_jobs_and_telemetry();
  CHECK(app.records().size() >= 5u);
  CHECK(app.tutorial().xp >= 100);  // Mission 01 Step 1 auto-completed!

  for (int t = 0; t < 4; ++t) {
    app.set_theme(static_cast<tvb_gui::tui::TuiTheme>(t));
    for (int ws = 0; ws < 6; ++ws) {
      app.set_workspace(ws);
      const std::string ansi = app.render_offscreen_ansi(132, 38, false);
      CHECK(ansi.size() > 300u);
    }
  }

  // Exercise Command Palette, Telemetry HUD, Work Queue [F9], Tutorial Missions, Help Matrix
  app.show_telemetry = true;
  CHECK(app.render_offscreen_ansi(132, 38, false).find("SYSTEM TELEMETRY") != std::string::npos);
  app.show_telemetry = false;
  app.handle_event(ftxui::Event::F9);
  CHECK(app.show_queue);
  CHECK(app.render_offscreen_ansi(132, 38, false).find("WORK QUEUE") != std::string::npos);
  app.handle_event(ftxui::Event::F9);
  CHECK(!app.show_queue);
  app.tutorial_mut().open = true;
  CHECK(app.render_offscreen_ansi(132, 38, false).find("TRAINING MISSIONS") != std::string::npos);
  app.tutorial_mut().open = false;
  app.show_help = true;
  CHECK(app.render_offscreen_ansi(132, 38, false).find("KEYBOARD MATRIX") != std::string::npos);
  app.show_help = false;

  // Verify Quit-Confirm modal intercepts 'q' when background work is active
  std::atomic<bool> gate{false};
  app.jobs().launch_generic_task(
      tvb_gui::app::JobKind::SingleSimulation, "GateTask",
      [&](const std::atomic<bool>& cancel) {
        while (!gate.load() && !cancel.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        tvb_gui::app::JobCompletionEvent ev;
        ev.kind = tvb_gui::app::JobKind::SingleSimulation;
        ev.success = !cancel.load();
        ev.cancelled = cancel.load();
        ev.title = "GateTask";
        ev.message = "done";
        return ev;
      });
  for (int i = 0; i < 40 && !app.jobs().is_busy(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  bool quit_called = false;
  app.handle_event(ftxui::Event::Character('q'), [&]() { quit_called = true; });
  CHECK(!quit_called);
  CHECK(app.show_quit_confirm);
  CHECK(app.render_offscreen_ansi(132, 38, false).find("CONFIRM QUIT") != std::string::npos);
  app.handle_event(ftxui::Event::Character('n'), [&]() { quit_called = true; });
  CHECK(!quit_called);
  CHECK(!app.show_quit_confirm);
  app.handle_event(ftxui::Event::Character('q'), [&]() { quit_called = true; });
  CHECK(app.show_quit_confirm);
  app.handle_event(ftxui::Event::Character('y'), [&]() { quit_called = true; });
  CHECK(quit_called);
  gate.store(true);
  app.shutdown();
}

void test_tui_hardening_regressions() {
  std::cout << "[RUN ] tui_hardening_regressions\n";
  const auto pal = tvb_gui::tui::get_tui_palette(tvb_gui::tui::TuiTheme::PhosphorCrt);

  // 1. NaN/Inf and short-buffer safety in soft_renderer (must never crash or hang)
  {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    tvb_gui::tui::RgbCanvas c;
    c.resize(16, 16);
    c.draw_line(-1000000, -1000000, 1000000, 1000000, {255, 255, 255});

    tvb_gui::ConnectivityData bad_conn;
    bad_conn.number_of_regions = 4;
    bad_conn.centres = {qnan, 0.0, 0.0};  // deliberately short + NaN
    bad_conn.weights = {1.0, qnan};       // deliberately short
    tvb_gui::SurfaceData bad_surf;
    bad_surf.number_of_vertices = 3;
    bad_surf.number_of_triangles = 1;
    bad_surf.vertices = {qnan, pinf, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
    bad_surf.triangles = {0, 1, 99};  // OOB index
    tvb_gui::TimeSeriesData nan_ts;
    nan_ts.shape = {8, 1, 2, 1};
    nan_ts.sample_period = 1.0;
    nan_ts.data.assign(16, qnan);

    tvb_gui::tui::SoftBrainScene sc;
    sc.conn = &bad_conn;
    sc.surf = &bad_surf;
    sc.ts = &nan_ts;
    tvb_gui::tui::SoftBrainCamera cam;
    for (int mode = 0; mode < 4; ++mode) {
      cam.mode = mode;
      tvb_gui::tui::render_brain_3d(c, sc, cam, pal);
    }
    tvb_gui::tui::render_timeseries_plot(c, nan_ts, 0, 4, 0, pal);
    const double hm[4] = {qnan, pinf, -pinf, 1.0};
    tvb_gui::tui::render_heatmap_plot(c, hm, 2, 2, "NAN", tvb_gui::tui::ColorMap::Diverging, pal);
    CHECK(c.content_hash() != 0ULL);

    // Generic Plot2DScene TUI rasterizer smoke test (via tvb::workbench)
    auto pp_res = tvb::workbench::default_workbench().invoke_tool(
        "dyn.phase_plane_2d", {{"model", "SupHopf"}, {"params", {{"a", 0.25}}}});
    CHECK(pp_res.ok && !pp_res.scenes.empty());
    tvb_gui::tui::RgbCanvas wb_c;
    wb_c.resize(240, 160);
    tvb_gui::tui::render_plot2d_scene(wb_c, pp_res.scenes[0], pal);
    CHECK(wb_c.content_hash() != 0ULL);
  }

  // 2. Kitty uppercase delete sequences (d=A / d=I) & !emit_to_stdout does not poison cache
  {
    CHECK(tvb_gui::tui::build_kitty_delete_sequence(257, false).find("d=I") != std::string::npos);
    CHECK(tvb_gui::tui::build_kitty_clear_all_sequence(false).find("d=A") != std::string::npos);

    tvb_gui::tui::RgbCanvas canvas;
    canvas.resize(40, 24);
    canvas.clear({5, 15, 8});
    tvb_gui::tui::TermGfxPresenter pres;
    auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(20), ftxui::Dimension::Fixed(10));
    auto el = pres.make_canvas_element(0, canvas, 12, 6, tvb_gui::tui::GfxMode::KittyUnicode, false);
    ftxui::Render(screen, el);
    // Rendering with emit_to_stdout=false must not mark any Kitty emission
    CHECK(!pres.has_emitted_kitty());
  }

  // 3. Modal key isolation: pressing 'x' while Help [?] is open must NOT delete any datatype!
  {
    const fs::path tmp = fresh_temp_dir("modal_iso");
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string(), tvb_gui::tui::GfxMode::HalfBlock));
    app.generate_synthetic_test_kit();
    app.poll_jobs_and_telemetry();
    const size_t n_before = app.records().size();
    CHECK(n_before >= 6u);  // includes ProjectionMatrixData!

    app.handle_event(ftxui::Event::Character('?'));
    CHECK(app.show_help);
    app.handle_event(ftxui::Event::Character('x'));
    app.handle_event(ftxui::Event::Character('x'));
    CHECK(app.records().size() == n_before);
    app.handle_event(ftxui::Event::Escape);
    CHECK(!app.show_help);

    // First 'x' outside modal arms confirmation, does NOT immediately delete; 'n' cancels
    app.handle_event(ftxui::Event::Character('x'));
    CHECK(app.records().size() == n_before);
    app.handle_event(ftxui::Event::Character('n'));
    CHECK(app.records().size() == n_before);
    app.shutdown();
  }
}

void test_unicode_plots_and_nitpicks() {
  std::cout << "[RUN ] unicode_plots_and_nitpicks\n";
  ftxui::Terminal::SetColorSupport(ftxui::Terminal::Color::TrueColor);
  const auto pal = tvb_gui::tui::get_tui_palette(tvb_gui::tui::TuiTheme::PhosphorCrt);

  // 1. BrailleCanvas exact 2x4 dot bitmask encoding
  {
    tvb_gui::tui::BrailleCanvas bc(10, 5, pal.bg_child);
    bc.set_pixel(0, 0, pal.accent, 2);  // dot 1 -> 0x01 -> U+2801
    CHECK(bc.cell(0, 0).mask == 0x01u);
    CHECK(bc.cell_utf8(0, 0) == tvb_gui::tui::encode_utf8(0x2801u));
    bc.set_pixel(1, 3, pal.secondary, 3);  // dot 8 -> 0x80 -> 0x81
    CHECK(bc.cell(0, 0).mask == 0x81u);
    CHECK(bc.cell_utf8(0, 0) == tvb_gui::tui::encode_utf8(0x2881u));

    // NaN/Inf safety on draw_line, draw_dashed_line, draw_arrow
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    bc.draw_line(qnan, 0.0, pinf, 5.0, pal.accent);
    bc.draw_dashed_line(-1000.0, -1000.0, 1000.0, 1000.0, pal.secondary);
    bc.draw_arrow(2.0, 2.0, 14.0, 14.0, pal.text_dim);
    bc.draw_marker(6, 8, "diamond", pal.warn, "LP1");
    CHECK(bc.cell(3, 2).glyph == "\xE2\x97\x86");  // ◆
  }

  // 2. Render full MPR Bifurcation workflow scenes via UnicodePlots (Phase Plane + 1D + 2D)
  {
    auto wf = tvb::workbench::default_workbench().run_workflow("workflow.mpr_bifurcation_map");
    CHECK(wf.ok && wf.scenes.size() >= 2u);
    for (const auto& sc : wf.scenes) {
      auto screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(96), ftxui::Dimension::Fixed(28));
      auto el = tvb_gui::tui::make_plot2d_scene_element(sc, pal);
      ftxui::Render(screen, el);
      const std::string out = screen.ToString();
      CHECK(out.find("\xE2\x94\x8C") != std::string::npos);  // ┌ UnicodePlots box border
      CHECK(out.find("\xE2\x94\x98") != std::string::npos);  // ┘
      CHECK(out.find("\xF4\x8E\xBB\xAE") == std::string::npos);  // ZERO Kitty placeholder!
    }
  }

  // 3. Heatmap half-blocks + colorbar & 2D Brain Projection across all 4 modes
  {
    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(8, 0.25);
    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(8, 12, 60.0);
    auto hm_screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(80), ftxui::Dimension::Fixed(24));
    auto hm_el = tvb_gui::tui::make_heatmap_element(
        conn.weights, 8, 8, "FC HEATMAP", "region", "region",
        tvb_gui::tui::ColorMap::Diverging, pal);
    ftxui::Render(hm_screen, hm_el);
    const std::string hm_out = hm_screen.ToString();
    CHECK(hm_out.find("\xE2\x96\x80") != std::string::npos);  // ▀ half-block
    CHECK(hm_out.find("FC HEATMAP") != std::string::npos);

    tvb_gui::tui::SoftBrainScene sc;
    sc.conn = &conn;
    sc.surf = &surf;
    tvb_gui::tui::SoftBrainCamera cam;
    for (int mode = 0; mode < 4; ++mode) {
      cam.mode = mode;
      auto b_screen = ftxui::Screen::Create(ftxui::Dimension::Fixed(72), ftxui::Dimension::Fixed(22));
      auto b_el = tvb_gui::tui::make_brain_2d_projection_element(sc, cam, pal);
      ftxui::Render(b_screen, b_el);
      const std::string b_out = b_screen.ToString();
      CHECK(b_out.find("2D BRAIN PROJ") != std::string::npos);
      CHECK(b_out.find("\xF4\x8E\xBB\xAE") == std::string::npos);
    }
  }

  // 4. Verify Default GfxMode is UnicodePlots, 'Q' toggles Queue (never quits),
  //    'b' in F6 opens Workbench Bifurcation, and poll_jobs_and_telemetry() signals dirty on completion!
  {
    const fs::path tmp = fresh_temp_dir("nitpicks");
    tvb_gui::tui::TuiApp app;
    CHECK(app.init(tmp.string(), tvb_gui::tui::GfxMode::Auto));
    CHECK(app.gfx_mode() == tvb_gui::tui::GfxMode::UnicodePlots);
    app.generate_synthetic_test_kit();
    app.poll_jobs_and_telemetry();

    // Test 'Q' in EVERY workspace (0..5): must open Queue modal and NEVER trigger quit
    for (int ws = 0; ws < 6; ++ws) {
      app.set_workspace(ws);
      bool quit_hit = false;
      app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
      CHECK(!quit_hit);
      CHECK(app.show_queue);
      app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
      CHECK(!quit_hit);
      CHECK(!app.show_queue);
    }

    // Test 'q' quits cleanly when idle
    bool quit_hit = false;
    app.handle_event(ftxui::Event::Character('q'), [&]() { quit_hit = true; });
    CHECK(quit_hit);

    // Test 'b' in F6 Viz toggles Workbench Bifurcation (must NOT be swallowed by global batch 'b'!)
    app.set_workspace(5);
    app.handle_event(ftxui::Event::Character('b'));
    const std::string wb_frame = app.render_offscreen_ansi(132, 38, false);
    CHECK(wb_frame.find("WORKBENCH DYNAMICS") != std::string::npos);

    // Test job completion triggers poll_jobs_and_telemetry() == true (auto-redraw signal!)
    app.set_workspace(1);
    app.handle_event(ftxui::Event::Character('r'));  // run single sim
    app.jobs().wait();
    const bool dirty_on_finish = app.poll_jobs_and_telemetry();
    CHECK(dirty_on_finish);
    const std::string sim_frame = app.render_offscreen_ansi(132, 38, false);
    CHECK(sim_frame.find("TIMESERIES //") != std::string::npos);

    app.shutdown();
  }
}

}  // namespace

int main() {
  test_soft_renderer_3d_and_2d();
  test_term_gfx_kitty_and_unicode();
  test_tui_app_headless_workspaces();
  test_tui_hardening_regressions();
  test_unicode_plots_and_nitpicks();
  for (const auto& d : tui_temp_dirs_to_cleanup()) {
    std::error_code ec;
    fs::remove_all(d, ec);
  }
  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "All 5 TUI test suite(s) passed.\n";
  return 0;
}
