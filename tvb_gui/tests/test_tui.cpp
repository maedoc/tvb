// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") Unit & Integration Tests.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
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

fs::path fresh_temp_dir(const std::string& tag) {
  fs::path p = fs::temp_directory_path() / ("tvb_tui_test_" + tag);
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p, ec);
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

}  // namespace

int main() {
  test_soft_renderer_3d_and_2d();
  test_term_gfx_kitty_and_unicode();
  test_tui_app_headless_workspaces();
  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "All 3 TUI test suite(s) passed.\n";
  return 0;
}
