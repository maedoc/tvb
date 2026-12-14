// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>

#include <ftxui/screen/terminal.hpp>

#include "tui_app.hpp"

namespace fs = std::filesystem;

namespace {

std::string default_storage_dir() {
  if (const char* home = std::getenv("HOME")) {
    return (fs::path(home) / ".tvb-studio").string();
  }
  return (fs::current_path() / "tvb_studio_data").string();
}

void print_help() {
  std::cout << "tvb-tui — Standalone Terminal Virtual Brain Workbench (UnicodePlots.jl + FTXUI)\n"
            << "Usage: tvb-tui [--storage <dir>] [--gfx unicode|auto|halfblock|braille|kitty|kitty-direct]\n"
            << "               [--self-test] [--help]\n";
}

int run_self_test(const std::string& storage_dir) {
  std::cout << "[TUI SELF-TEST] Storage: " << storage_dir << "\n";
  tvb_gui::tui::TuiApp app;
  std::string err;
  if (!app.init(storage_dir, tvb_gui::tui::GfxMode::UnicodePlots, &err)) {
    std::cerr << "[TUI SELF-TEST] init failed: " << err << "\n";
    return 1;
  }

  // 1. Offline Synthetic Brain Kit + Simulation + 4-Subject Cohort + Batch FC
  app.generate_synthetic_test_kit();
  app.set_workspace(1);
  app.handle_event(ftxui::Event::Character('r'));
  app.jobs().wait();
  app.poll_jobs_and_telemetry();

  app.jobs().launch_synthetic_cohort_generation(app.dao(), app.active_project().id, 4, "STUDY", 80.0);
  app.jobs().wait();
  app.poll_jobs_and_telemetry();

  const auto cts = app.resolve_cohort_timeseries_gids();
  if (cts.size() < 4u) {
    std::cerr << "[TUI SELF-TEST] Expected >=4 cohort TimeSeries, got " << cts.size() << "\n";
    return 1;
  }
  app.jobs().launch_cohort_analyzer(app.dao(), app.active_project().id, cts, 0);
  app.jobs().wait();
  app.poll_jobs_and_telemetry();

  // 2. Render all 6 workspaces + Workbench Bifurcation + Modals in UnicodePlots, HalfBlock, Braille, Kitty
  const tvb_gui::tui::GfxMode modes[4] = {
      tvb_gui::tui::GfxMode::UnicodePlots,
      tvb_gui::tui::GfxMode::HalfBlock,
      tvb_gui::tui::GfxMode::Braille,
      tvb_gui::tui::GfxMode::KittyUnicode,
  };
  for (auto m : modes) {
    app.set_gfx_mode(m);
    for (int ws = 0; ws < 6; ++ws) {
      app.set_workspace(ws);
      const std::string ansi = app.render_offscreen_ansi(132, 38, false);
      if (ansi.size() < 200u) {
        std::cerr << "[TUI SELF-TEST] Short ANSI frame on ws " << ws << "\n";
        return 1;
      }
      if (m == tvb_gui::tui::GfxMode::UnicodePlots &&
          ansi.find("\xF4\x8E\xBB\xAE") != std::string::npos) {
        std::cerr << "[TUI SELF-TEST] Unexpected Kitty placeholder in UnicodePlots mode.\n";
        return 1;
      }
      if (m == tvb_gui::tui::GfxMode::KittyUnicode && ws == 5 &&
          ansi.find("\xF4\x8E\xBB\xAE") == std::string::npos) {
        std::cerr << "[TUI SELF-TEST] Missing U+10EEEE placeholder in KittyUnicode Viz frame.\n";
        return 1;
      }
    }
  }

  // 3. Verify Workbench Bifurcation view via 'B' shortcut in UnicodePlots mode
  app.set_gfx_mode(tvb_gui::tui::GfxMode::UnicodePlots);
  app.handle_event(ftxui::Event::Character('B'));
  const std::string wb_ansi = app.render_offscreen_ansi(132, 38, false);
  if (wb_ansi.find("WORKBENCH") == std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Workbench Bifurcation view failed to render.\n";
    return 1;
  }

  // 4. Verify 'Q' opens Queue modal (does NOT quit)
  bool quit_hit = false;
  app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
  if (quit_hit || !app.show_queue) {
    std::cerr << "[TUI SELF-TEST] Pressing 'Q' must open Queue modal, not quit.\n";
    return 1;
  }
  app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
  if (app.show_queue) {
    std::cerr << "[TUI SELF-TEST] Second 'Q' failed to close Queue modal.\n";
    return 1;
  }

  app.show_telemetry = true;
  if (app.render_offscreen_ansi(132, 38, false).find("SYSTEM TELEMETRY") == std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Telemetry modal failed to render.\n";
    return 1;
  }
  app.show_telemetry = false;
  app.tutorial_mut().open = true;
  if (app.render_offscreen_ansi(132, 38, false).find("TRAINING MISSIONS") == std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Missions modal failed to render.\n";
    return 1;
  }

  app.shutdown();
  std::cout << "[TUI SELF-TEST] ALL 6 WORKSPACES + UNICODEPLOTS + WORKBENCH BIFURCATION + COHORTS PASSED.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string storage_dir = default_storage_dir();
  bool storage_explicit = false;
  tvb_gui::tui::GfxMode gfx_mode = tvb_gui::tui::GfxMode::Auto;
  bool self_test = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_help();
      return 0;
    } else if (arg == "--self-test") {
      self_test = true;
    } else if (arg == "--storage" && i + 1 < argc) {
      storage_dir = argv[++i];
      storage_explicit = true;
    } else if (arg == "--gfx" && i + 1 < argc) {
      gfx_mode = tvb_gui::tui::parse_gfx_mode(argv[++i]);
    }
  }

  // Ensure 24-bit TrueColor SGR is always emitted (required for Kitty U+10EEEE
  // image IDs >= 256 and HalfBlock RGB, even over SSH without COLORTERM).
  ftxui::Terminal::SetColorSupport(ftxui::Terminal::Color::TrueColor);

  if (self_test) {
    if (!storage_explicit) {
      const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
      std::random_device rd;
      const uint32_t rnd = rd();
      const fs::path tmp_dir = fs::temp_directory_path() /
          ("tvb_tui_selftest_" + std::to_string(ticks) + "_" + std::to_string(rnd));
      std::error_code ec;
      fs::create_directories(tmp_dir, ec);
      const int rc = run_self_test(tmp_dir.string());
      fs::remove_all(tmp_dir, ec);
      return rc;
    }
    return run_self_test(storage_dir);
  }

  tvb_gui::tui::TuiApp app;
  std::string err;
  if (!app.init(storage_dir, gfx_mode, &err)) {
    std::cerr << "tvb-tui init error: " << err << "\n";
    return 1;
  }
  const int rc = app.run_interactive();
  app.shutdown();
  return rc;
}
