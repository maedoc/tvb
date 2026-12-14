// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") — CLI Resume & Reactive Session-Stream Entrypoint.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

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
  std::cout
      << "tvb-tui — Reactive Session-Stream Terminal Workbench (UnicodePlots.jl + FTXUI)\n"
      << "Usage:\n"
      << "  tvb-tui [--storage <dir>] [-c | --continue [<hash>]]\n"
      << "  tvb-tui [--storage <dir>] --run <session.json | workflow_id | tool_id> [--export <out.json>]\n"
      << "  tvb-tui [--storage <dir>] --list-sessions\n"
      << "  tvb-tui [--storage <dir>] [-c [<hash>]] --export <out.json>\n"
      << "  tvb-tui [--storage <dir>] --self-test\n"
      << "\nOptions:\n"
      << "  --storage <dir>            Project storage directory (default: ~/.tvb-studio)\n"
      << "  -c, --continue [<hash>]    Resume latest session or session matching hash prefix\n"
      << "  --run <file|workflow|tool> Run headlessly, save to DAO, and print resume hash\n"
      << "  --list-sessions            List saved sessions in ProjectDao\n"
      << "  --export <path.json>       Export session JSON to file\n"
      << "  --self-test                Run headless end-to-end verification suite\n"
      << "  -h, --help                 Show this help message\n";
}

void print_session_saved_banner(const tvb_gui::tui::TuiApp& app) {
  const auto& dag = app.session();
  const size_t n_cells = dag.active_branch_cells().size();
  std::string branch_name = dag.active_branch_id();
  for (const auto& b : dag.branches()) {
    if (b.id == dag.active_branch_id()) {
      branch_name = b.name;
      break;
    }
  }
  std::cout << "Session saved (" << dag.session_id() << ", " << n_cells
            << (n_cells == 1u ? " cell" : " cells") << ", branch: " << branch_name << ").\n"
            << "Continue later with:\n"
            << "  tvb-tui -c\n"
            << "  tvb-tui --continue " << dag.session_id() << "\n";
}

int run_list_sessions(const std::string& storage_dir) {
  tvb_gui::dao::ProjectDao dao(storage_dir);
  std::string err;
  if (!dao.open(&err)) {
    std::cerr << "tvb-tui error opening storage: " << err << "\n";
    return 1;
  }
  const auto proj = dao.ensure_default_project();
  auto sessions = dao.list_sessions(proj.id);
  if (sessions.empty()) sessions = dao.list_sessions(0);
  dao.close();

  if (sessions.empty()) {
    std::cout << "No saved sessions in " << storage_dir << ".\n";
    return 0;
  }

  std::cout << std::left << std::setw(12) << "HASH" << std::setw(14) << "BRANCH"
            << std::setw(22) << "UPDATED" << "TITLE\n";
  std::cout << std::string(72, '-') << "\n";
  for (const auto& s : sessions) {
    const std::string ts = s.updated_at.size() > 19u ? s.updated_at.substr(0, 19) : s.updated_at;
    std::cout << std::left << std::setw(12) << s.id << std::setw(14) << s.active_branch
              << std::setw(22) << ts << s.title << "\n";
  }
  return 0;
}

int run_headless_target(const std::string& storage_dir, const std::string& target,
                        const std::string& export_path) {
  tvb_gui::tui::TuiApp app;
  tvb_gui::tui::TuiInitOptions opts;
  opts.storage_root = storage_dir;
  opts.session_title = "Run: " + target;

  std::string err;
  if (!app.init(opts, &err)) {
    std::cerr << "tvb-tui init error: " << err << "\n";
    return 1;
  }

  const bool looks_like_json =
      (target.size() >= 5u && target.compare(target.size() - 5u, 5u, ".json") == 0) ||
      fs::is_regular_file(target);

  if (looks_like_json) {
    if (!app.session().load_from_file(target, &err)) {
      std::cerr << "tvb-tui --run failed to load file '" << target << "': " << err << "\n";
      app.shutdown();
      return 1;
    }
  } else if (const auto* wf = app.workbench().find_workflow(target)) {
    // If workflow needs project datatypes (e.g. MosaicConfig) and none exist yet, seed a kit first.
    if (!wf->steps.empty()) {
      if (const auto* first_tool = app.workbench().find_tool(wf->steps[0].tool_id)) {
        bool needs_ref = false;
        std::string filter;
        for (const auto& p : first_tool->params) {
          if (p.kind == tvb::workbench::ParamKind::DatatypeRef && !p.datatype_filter.empty()) {
            needs_ref = true;
            filter = p.datatype_filter;
            break;
          }
        }
        if (needs_ref) {
          bool has_match = false;
          for (const auto& r : app.records()) {
            if (tvb::workbench::datatype_matches_filter(r.type, filter)) {
              has_match = true;
              break;
            }
          }
          if (!has_match) {
            app.session().add_cell("data.create_synthetic_kit", nlohmann::json::object(), "", false);
          }
        }
      }
    }
    app.session().add_workflow(target, "", /*auto_run=*/false);
  } else if (app.workbench().find_tool(target)) {
    app.session().add_cell(target, nlohmann::json::object(), "", /*auto_run=*/false);
  } else {
    std::cerr << "tvb-tui --run unknown file, workflow, or tool: '" << target << "'\n";
    app.shutdown();
    return 1;
  }

  const bool all_ok = app.session().run_all_blocking();
  app.refresh_project_state();
  app.save_session(nullptr);

  double total_ms = 0.0;
  for (const auto* c : app.session().active_branch_cells()) {
    total_ms += c->last_elapsed_ms;
    std::cout << "  #" << c->seq_num << " " << c->tool_id << " ["
              << tvb::workbench::cell_state_name(c->state) << ", "
              << static_cast<int>(c->last_elapsed_ms) << "ms] "
              << (c->state == tvb::workbench::CellState::Error ? c->error : c->summary) << "\n";
  }

  if (!export_path.empty()) {
    if (!app.session().save_to_file(export_path, &err)) {
      std::cerr << "tvb-tui --export failed: " << err << "\n";
      app.shutdown();
      return 1;
    }
    std::cout << "Exported session JSON to: " << export_path << "\n";
  }

  print_session_saved_banner(app);
  app.shutdown();
  return all_ok ? 0 : 1;
}

int run_self_test(const std::string& storage_dir) {
  std::cout << "[TUI SELF-TEST] Storage: " << storage_dir << "\n";
  tvb_gui::tui::TuiApp app;
  tvb_gui::tui::TuiInitOptions opts;
  opts.storage_root = storage_dir;
  opts.session_title = "SelfTest Session";
  std::string err;
  if (!app.init(opts, &err)) {
    std::cerr << "[TUI SELF-TEST] init failed: " << err << "\n";
    return 1;
  }

  // 1. Add MPR Bifurcation workflow via bottom fuzzy composer
  app.handle_event(ftxui::Event::Character('a'));
  for (char c : std::string("mpr_bif")) {
    app.handle_event(ftxui::Event::Character(c));
  }
  app.handle_event(ftxui::Event::Return);
  if (app.session().active_branch_cells().size() < 3u) {
    std::cerr << "[TUI SELF-TEST] Expected >=3 MPR workflow cells.\n";
    return 1;
  }

  // 2. Add Synthetic Brain Kit + viz.brain cell and verify live Braille rendering
  const std::string c_kit = app.session().add_cell("data.create_synthetic_kit", {}, "", true);
  const std::string c_viz = app.session().add_cell("viz.brain", {}, c_kit, true);
  if (c_kit.empty() || c_viz.empty()) {
    std::cerr << "[TUI SELF-TEST] Failed adding brain kit + viz.brain cells.\n";
    return 1;
  }
  app.focus_cell(c_viz);
  app.refresh_project_state();

  // 3. Render responsive frames at 148x40 and 80x24 with ZERO Kitty placeholders
  const std::string wide = app.render_offscreen_ansi(148, 40, false);
  const std::string narrow = app.render_offscreen_ansi(80, 24, false);
  if (wide.size() < 300u || narrow.size() < 200u) {
    std::cerr << "[TUI SELF-TEST] Offscreen ANSI frame too short.\n";
    return 1;
  }
  if (wide.find("\xF4\x8E\xBB\xAE") != std::string::npos ||
      narrow.find("\xF4\x8E\xBB\xAE") != std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Unexpected Kitty graphics escape in pure-Unicode TUI.\n";
    return 1;
  }
  if (wide.find("SESSION OUTLINE") == std::string::npos ||
      wide.find("CELL INSPECTOR") == std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Sidebars missing at 148x40.\n";
    return 1;
  }
  if (narrow.find("SESSION OUTLINE") != std::string::npos ||
      narrow.find("CELL INSPECTOR") != std::string::npos) {
    std::cerr << "[TUI SELF-TEST] Sidebars failed to auto-collapse at 80x24.\n";
    return 1;
  }

  // 4. Verify 'Q' opens Queue modal (never quits) & Fork branch works
  bool quit_hit = false;
  app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
  if (quit_hit || !app.show_queue) {
    std::cerr << "[TUI SELF-TEST] 'Q' must toggle Queue modal, never quit.\n";
    return 1;
  }
  app.handle_event(ftxui::Event::Character('Q'), [&]() { quit_hit = true; });
  app.handle_event(ftxui::Event::Character('f'));
  if (app.session().branches().size() < 2u) {
    std::cerr << "[TUI SELF-TEST] Branch fork failed.\n";
    return 1;
  }

  // 5. Save and resume via 4-char hash prefix
  const std::string saved_id = app.session().session_id();
  app.save_session(nullptr);
  app.shutdown();

  tvb_gui::tui::TuiApp resumed;
  tvb_gui::tui::TuiInitOptions ropts;
  ropts.storage_root = storage_dir;
  ropts.continue_hash = saved_id.substr(0, 4);
  if (!resumed.init(ropts, &err)) {
    std::cerr << "[TUI SELF-TEST] Resume by hash prefix failed: " << err << "\n";
    return 1;
  }
  if (resumed.session().session_id() != saved_id ||
      resumed.session().active_branch_cells().size() < 5u) {
    std::cerr << "[TUI SELF-TEST] Resumed session cells mismatch.\n";
    return 1;
  }
  resumed.shutdown();

  std::cout << "[TUI SELF-TEST] REACTIVE SESSION-STREAM + COMPOSER + BRAILLE BRAIN + RESUME PASSED.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string storage_dir = default_storage_dir();
  bool storage_explicit = false;
  bool self_test = false;
  bool list_sessions = false;
  bool continue_latest = false;
  std::string continue_hash;
  std::string run_target;
  std::string export_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_help();
      return 0;
    } else if (arg == "--self-test") {
      self_test = true;
    } else if (arg == "--list-sessions") {
      list_sessions = true;
    } else if (arg == "--storage" && i + 1 < argc) {
      storage_dir = argv[++i];
      storage_explicit = true;
    } else if (arg == "-c" || arg == "--continue") {
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        continue_hash = argv[++i];
      } else {
        continue_latest = true;
      }
    } else if (arg == "--run" && i + 1 < argc) {
      run_target = argv[++i];
    } else if (arg == "--export" && i + 1 < argc) {
      export_path = argv[++i];
    }
  }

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

  if (list_sessions) {
    return run_list_sessions(storage_dir);
  }

  if (!run_target.empty()) {
    return run_headless_target(storage_dir, run_target, export_path);
  }

  tvb_gui::tui::TuiInitOptions opts;
  opts.storage_root = storage_dir;
  opts.continue_latest = continue_latest;
  opts.continue_hash = continue_hash;

  tvb_gui::tui::TuiApp app;
  std::string err;
  if (!app.init(opts, &err)) {
    std::cerr << "tvb-tui init error: " << err << "\n";
    return 1;
  }

  if (!export_path.empty()) {
    if (!app.session().save_to_file(export_path, &err)) {
      std::cerr << "tvb-tui --export error: " << err << "\n";
      app.shutdown();
      return 1;
    }
    std::cout << "Exported session " << app.session().session_id() << " to " << export_path << "\n";
    app.shutdown();
    return 0;
  }

  const int rc = app.run_interactive();
  app.save_session(nullptr);
  const std::string sid = app.session().session_id();
  const size_t n_cells = app.session().active_branch_cells().size();
  std::string branch_name = app.session().active_branch_id();
  for (const auto& b : app.session().branches()) {
    if (b.id == app.session().active_branch_id()) {
      branch_name = b.name;
      break;
    }
  }
  app.shutdown();

  std::cout << "Session saved (" << sid << ", " << n_cells
            << (n_cells == 1u ? " cell" : " cells") << ", branch: " << branch_name << ").\n"
            << "Continue later with:\n"
            << "  tvb-tui -c\n"
            << "  tvb-tui --continue " << sid << "\n";
  return rc;
}
