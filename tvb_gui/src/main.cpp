// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <SDL.h>
#include <SDL_opengl.h>
#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl2.h>
#include <implot.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>

#include "analyzers/native_analyzers.hpp"
#include "app/studio_app.hpp"
#include "ui/theme.hpp"
#include "viz/gl_loader.hpp"

namespace fs = std::filesystem;

namespace {

std::string default_storage_dir() {
  if (const char* home = std::getenv("HOME")) {
    if (*home != '\0') return (fs::path(home) / ".tvb-studio").string();
  }
  if (const char* userprofile = std::getenv("USERPROFILE")) {
    if (*userprofile != '\0') return (fs::path(userprofile) / ".tvb-studio").string();
  }
  return (fs::current_path() / "tvb_studio_data").string();
}

void print_help() {
  std::cout
      << "tvb-studio — Native Standalone The Virtual Brain Reactive Workbench\n"
      << "Usage:\n"
      << "  tvb-studio [--storage <dir>] [-c | --continue [<hash>]]\n"
      << "  tvb-studio [--storage <dir>] --run <session.json | workflow_id | tool_id> [--export <out.json>]\n"
      << "  tvb-studio [--storage <dir>] --list-sessions\n"
      << "  tvb-studio [--storage <dir>] --self-test\n"
      << "\nOptions:\n"
      << "  --storage <dir>            Project storage directory (default: ~/.tvb-studio)\n"
      << "  -c, --continue [<hash>]    Resume latest session or session matching hash prefix\n"
      << "  --list-sessions            List saved sessions in ProjectDao\n"
      << "  --run <file|workflow|tool> Run headlessly, save to DAO, and print resume hash\n"
      << "  --export <path.json>       Export session JSON to file\n"
      << "  --headless                 Run offscreen via hidden 2880x1800 OpenGL FBO (no window/focus steal)\n"
      << "  --headless-size <WxH>      Logical size for --headless mode (default: 1440x900)\n"
      << "  --self-test                Run headless end-to-end verification suite\n"
      << "  -h, --help                 Show this help message\n";
}

void print_session_resume_banner(const tvb::workbench::SessionDAG& dag) {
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
            << "  tvb-studio -c\n"
            << "  tvb-studio --continue " << dag.session_id() << "\n";
}

int run_list_sessions(const std::string& storage_dir) {
  tvb_gui::dao::ProjectDao dao(storage_dir);
  std::string err;
  if (!dao.open(&err)) {
    std::cerr << "tvb-studio error opening storage: " << err << "\n";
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
  tvb_gui::app::StudioApp app;
  tvb_gui::app::StudioInitOptions opts;
  opts.storage_root = storage_dir;
  opts.session_title = "Run: " + target;

  std::string err;
  if (!app.init(opts, &err)) {
    std::cerr << "tvb-studio init error: " << err << "\n";
    return 1;
  }

  auto& ctx = app.context();
  const bool looks_like_json =
      (target.size() >= 5u && target.compare(target.size() - 5u, 5u, ".json") == 0) ||
      fs::is_regular_file(target);

  if (looks_like_json) {
    if (!ctx.session.load_from_file(target, &err)) {
      std::cerr << "tvb-studio --run failed to load file '" << target << "': " << err << "\n";
      app.shutdown();
      return 1;
    }
  } else if (const auto* wf = ctx.workbench.find_workflow(target)) {
    if (!wf->steps.empty()) {
      if (const auto* first_tool = ctx.workbench.find_tool(wf->steps[0].tool_id)) {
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
          for (const auto& r : ctx.project_records) {
            if (tvb::workbench::datatype_matches_filter(r.type, filter)) {
              has_match = true;
              break;
            }
          }
          if (!has_match) {
            ctx.session.add_cell("data.create_synthetic_kit", nlohmann::json::object(), "", false);
          }
        }
      }
    }
    ctx.session.add_workflow(target, "", /*auto_run=*/false);
  } else if (ctx.workbench.find_tool(target)) {
    ctx.session.add_cell(target, nlohmann::json::object(), "", /*auto_run=*/false);
  } else {
    std::cerr << "tvb-studio --run unknown file, workflow, or tool: '" << target << "'\n";
    app.shutdown();
    return 1;
  }

  const bool all_ok = ctx.session.run_all_blocking();
  ctx.refresh_project_state();
  app.save_session(nullptr);

  for (const auto* c : ctx.session.active_branch_cells()) {
    std::cout << "  #" << c->seq_num << " " << c->tool_id << " ["
              << tvb::workbench::cell_state_name(c->state) << ", "
              << static_cast<int>(c->last_elapsed_ms) << "ms] "
              << (c->state == tvb::workbench::CellState::Error ? c->error : c->summary) << "\n";
  }

  if (!export_path.empty()) {
    if (!ctx.session.save_to_file(export_path, &err)) {
      std::cerr << "tvb-studio --export failed: " << err << "\n";
      app.shutdown();
      return 1;
    }
    std::cout << "Exported session JSON to: " << export_path << "\n";
  }

  print_session_resume_banner(ctx.session);
  app.shutdown();
  return all_ok ? 0 : 1;
}

int run_self_test(const std::string& storage_dir) {
  std::cout << "[SELF-TEST] Storage: " << storage_dir << "\n";
  tvb_gui::app::StudioApp app;
  std::string err;
  if (!app.init(storage_dir, &err)) {
    std::cerr << "[SELF-TEST] Failed init: " << err << "\n";
    return 1;
  }
  auto& ctx = app.context();

  // 1. Offline synthetic brain kit (Connectivity + Surface + RegionMapping + SensorsEEG + ProjEEG + Mosaic)
  ctx.generate_synthetic_test_kit();
  if (!ctx.active_conn || !ctx.editing_mosaic) {
    std::cerr << "[SELF-TEST] Failed synthetic brain kit.\n";
    return 1;
  }

  // 2. Single Simulation -> TimeSeriesRegion
  ctx.editing_mosaic->simulation_length_ms = 60.0;
  if (!ctx.jobs.launch_single_simulation(*ctx.dao, ctx.active_project.id,
                                         *ctx.editing_mosaic, *ctx.active_conn)) {
    std::cerr << "[SELF-TEST] Failed to start SingleSimulation.\n";
    return 1;
  }
  ctx.jobs.wait();
  for (const auto& ev : ctx.jobs.poll_completed()) {
    if (!ev.success) {
      std::cerr << "[SELF-TEST] SingleSimulation failed: " << ev.message << "\n";
      return 1;
    }
    if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
  }
  if (!ctx.active_ts) {
    std::cerr << "[SELF-TEST] TimeSeriesRegion not loaded.\n";
    return 1;
  }

  // 3. SIMD Parameter Sweep (2x2 grid)
  {
    const auto avail = ctx.editing_mosaic->available_sweep_params();
    tvb_gui::app::SweepJobSpec sw;
    sw.mosaic = *ctx.editing_mosaic;
    sw.conn = *ctx.active_conn;
    sw.axis_targets = {avail[0], avail[2]};
    sw.axes = {
        {avail[0].key, {0.08, 0.16}},
        {avail[2].key, {0.001, 0.004}},
    };
    sw.inputs = {sw.mosaic.gid.str()};
    ctx.jobs.launch_parameter_sweep(*ctx.dao, ctx.active_project.id, std::move(sw));
    ctx.jobs.wait();
    for (const auto& ev : ctx.jobs.poll_completed()) {
      if (!ev.success) {
        std::cerr << "[SELF-TEST] Sweep failed: " << ev.message << "\n";
        return 1;
      }
      if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
    }
  }

  // 4. SBI Monte Carlo Bank (48 sims)
  {
    const auto avail = ctx.editing_mosaic->available_sweep_params();
    tvb_gui::app::MonteCarloJobSpec mc;
    mc.mosaic = *ctx.editing_mosaic;
    mc.conn = *ctx.active_conn;
    mc.prior.dims = {
        tvb::infer::PriorSpec1D::box_uniform(0.05, 0.25, avail[0].key),
        tvb::infer::PriorSpec1D::box_uniform(0.0005, 0.01, avail[2].key),
    };
    mc.targets = {
        {avail[0].target, avail[0].target_idx, avail[0].param_idx, avail[0].node_idx, avail[0].stim_idx},
        {avail[2].target, avail[2].target_idx, avail[2].param_idx, avail[2].node_idx, avail[2].stim_idx},
    };
    mc.param_names = {avail[0].key, avail[2].key};
    mc.feature_names = {"mean", "std", "rms", "average_power"};
    mc.burn_in_ms = 10.0;
    mc.n_sims = 48;
    mc.inputs = {mc.mosaic.gid.str()};
    ctx.jobs.launch_monte_carlo_bank(*ctx.dao, ctx.active_project.id, std::move(mc));
    ctx.jobs.wait();
    for (const auto& ev : ctx.jobs.poll_completed()) {
      if (!ev.success) {
        std::cerr << "[SELF-TEST] MC Bank failed: " << ev.message << "\n";
        return 1;
      }
      if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
    }
  }
  if (!ctx.active_bank) {
    std::cerr << "[SELF-TEST] Missing SimulationBank.\n";
    return 1;
  }

  // 5. Train NSF AmortizedPosterior
  {
    tvb_gui::app::TrainPosteriorJobSpec tp;
    tp.bank = *ctx.active_bank;
    tp.cde_kind = tvb::cde::CdeKind::NSF;
    tp.estimator_name = "NSF";
    tp.est_params.hidden_dims = {16, 16};
    tp.est_params.n_blocks = 2;
    tp.est_params.ensemble_size = 1;
    tp.train_cfg.hidden_dims = {16, 16};
    tp.train_cfg.n_epochs = 12;
    tp.train_cfg.batch_size = 16;
    tp.inputs = {tp.bank.gid.str()};
    ctx.jobs.launch_cde_training(*ctx.dao, ctx.active_project.id, std::move(tp));
    ctx.jobs.wait();
    for (const auto& ev : ctx.jobs.poll_completed()) {
      if (!ev.success) {
        std::cerr << "[SELF-TEST] Train CDE failed: " << ev.message << "\n";
        return 1;
      }
      if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
    }
  }
  if (!ctx.active_posterior) {
    std::cerr << "[SELF-TEST] Missing AmortizedPosterior.\n";
    return 1;
  }

  // 6. Calibration Report
  {
    tvb_gui::app::CalibrationJobSpec cal;
    cal.posterior = *ctx.active_posterior;
    cal.heldout_or_bank = *ctx.active_bank;
    cal.n_cal = 12;
    cal.n_post_samples = 100;
    cal.inputs = {cal.posterior.gid.str(), cal.heldout_or_bank.gid.str()};
    ctx.jobs.launch_calibration(*ctx.dao, ctx.active_project.id, std::move(cal));
    ctx.jobs.wait();
    for (const auto& ev : ctx.jobs.poll_completed()) {
      if (!ev.success) {
        std::cerr << "[SELF-TEST] Calibration failed: " << ev.message << "\n";
        return 1;
      }
      if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
    }
  }

  // 7. Amortized Inference + Active Subspace
  {
    tvb_gui::app::InferenceJobSpec inf;
    inf.posterior = *ctx.active_posterior;
    inf.simulator_gid = ctx.editing_mosaic->gid.str();
    const int F = static_cast<int>(ctx.active_bank->feature_dim);
    const int D = static_cast<int>(ctx.active_bank->param_dim);
    inf.x_obs.resize(static_cast<size_t>(F));
    inf.ground_truth_theta.resize(static_cast<size_t>(D));
    for (int f = 0; f < F; ++f) inf.x_obs[static_cast<size_t>(f)] = ctx.active_bank->features[static_cast<size_t>(f)];
    for (int d = 0; d < D; ++d) inf.ground_truth_theta[static_cast<size_t>(d)] = ctx.active_bank->theta[static_cast<size_t>(d)];
    inf.n_samples = 200;
    inf.inputs = {inf.posterior.gid.str()};
    ctx.jobs.launch_inference(*ctx.dao, ctx.active_project.id, std::move(inf));
    ctx.jobs.wait();
    for (const auto& ev : ctx.jobs.poll_completed()) {
      if (!ev.success) {
        std::cerr << "[SELF-TEST] Inference failed: " << ev.message << "\n";
        return 1;
      }
      if (!ev.created_gids.empty()) ctx.select_and_load_gid(ev.created_gids[0]);
    }
  }

  // 8. Native Analyzers
  {
    auto fc = tvb_gui::analyzers::compute_pearson_fc(*ctx.active_ts);
    ctx.dao->store_matrix_analysis(ctx.active_project.id, fc, 0, {ctx.active_ts->gid.str()});
    ctx.active_analysis = std::move(fc);
  }

  // 9. Reactive SessionDAG End-to-End Check:
  //    workflow.mpr_bifurcation_map + data.create_synthetic_kit + sim.run_mosaic + analyze.run(fc) + viz.brain
  {
    const auto mpr_ids = ctx.session.add_workflow("workflow.mpr_bifurcation_map", "", /*auto_run=*/false);
    if (mpr_ids.size() < 3u) {
      std::cerr << "[SELF-TEST] SessionDAG workflow.mpr_bifurcation_map expected >=3 cells.\n";
      return 1;
    }
    const std::string c_kit = ctx.session.add_cell("data.create_synthetic_kit", {}, mpr_ids.back(), false);
    const std::string c_sim = ctx.session.add_cell("sim.run_mosaic", {{"length_ms", 60.0}}, c_kit, false);
    const std::string c_fc = ctx.session.add_cell("analyze.run", {{"metric", "fc"}}, c_sim, false);
    const std::string c_viz = ctx.session.add_cell("viz.brain", {}, c_fc, false);
    if (c_kit.empty() || c_sim.empty() || c_fc.empty() || c_viz.empty()) {
      std::cerr << "[SELF-TEST] SessionDAG failed adding pipeline cells.\n";
      return 1;
    }
    if (!ctx.session.run_all_blocking()) {
      std::cerr << "[SELF-TEST] SessionDAG run_all_blocking reported cell failure.\n";
      for (const auto* c : ctx.session.active_branch_cells()) {
        if (c->state == tvb::workbench::CellState::Error) {
          std::cerr << "  Cell #" << c->seq_num << " (" << c->tool_id << "): " << c->error << "\n";
        }
      }
      return 1;
    }
    const auto* fc_cell = ctx.session.find_cell(c_fc);
    if (!fc_cell || fc_cell->state != tvb::workbench::CellState::Clean || fc_cell->scenes.empty()) {
      std::cerr << "[SELF-TEST] SessionDAG analyze.run(fc) missing clean heatmap scene.\n";
      return 1;
    }
    ctx.focused_cell_id = c_viz;
  }

  ctx.refresh_project_state();
  ctx.resource_monitor.force_sample(
      ctx.estimate_loaded_cache_bytes(), 0ULL, ctx.cached_total_tvb_bytes, storage_dir);
  std::cout << "[SELF-TEST] Persisted " << ctx.project_records.size() << " datatypes, "
            << ctx.session.active_branch_cells().size() << " SessionDAG cells.\n";

  // 10. Headless SDL2 + Dear ImGui + ImPlot Reactive Session Workspace Render Pass
  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
    std::cerr << "[SELF-TEST] SDL_Init failed: " << SDL_GetError() << "\n";
    return 1;
  }
  ImGui::CreateContext();
  ImPlot::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
  io.IniFilename = nullptr;
  io.DisplaySize = ImVec2(1440.0f, 900.0f);
  io.DeltaTime = 1.0f / 60.0f;

  unsigned char* pixels = nullptr;
  int w = 0, h = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
  io.Fonts->SetTexID(static_cast<ImTextureID>(1ULL));

  ctx.show_telemetry_panel = true;
  ctx.show_queue_panel = true;
  const tvb_gui::ui::ThemePreset themes[4] = {
      tvb_gui::ui::ThemePreset::PhosphorCrt,
      tvb_gui::ui::ThemePreset::AmberTerminal,
      tvb_gui::ui::ThemePreset::Synthwave,
      tvb_gui::ui::ThemePreset::BorlandTui,
  };

  // Render across all 4 themes and multiple viewport widths (wide / medium / narrow)
  const ImVec2 sizes[4] = {
      ImVec2(1440.0f, 900.0f),
      ImVec2(1280.0f, 760.0f),
      ImVec2(1050.0f, 720.0f),
      ImVec2(820.0f, 640.0f),
  };
  for (int i = 0; i < 4; ++i) {
    tvb_gui::ui::apply_theme(themes[i]);
    io.DisplaySize = sizes[i];
    ImGui::NewFrame();
    app.render_frame();
    ImGui::Render();
    ImDrawData* dd = ImGui::GetDrawData();
    if (!dd || dd->CmdListsCount == 0) {
      std::cerr << "[SELF-TEST] Empty ImGui draw list on render pass " << i << "\n";
      return 1;
    }
  }
  if (ctx.show_left_sidebar || ctx.show_right_sidebar) {
    std::cerr << "[SELF-TEST] Expected sidebars to auto-collapse at 820px width.\n";
    return 1;
  }

  // 11. Save SessionDAG to DAO & reload by 4-char hash prefix in a fresh StudioApp
  const std::string saved_id = ctx.session.session_id();
  const size_t saved_cells = ctx.session.active_branch_cells().size();
  if (!app.save_session(&err)) {
    std::cerr << "[SELF-TEST] save_session failed: " << err << "\n";
    return 1;
  }
  app.shutdown();

  tvb_gui::app::StudioApp resumed;
  tvb_gui::app::StudioInitOptions ropts;
  ropts.storage_root = storage_dir;
  ropts.continue_hash = saved_id.substr(0, std::min<size_t>(4u, saved_id.size()));
  if (!resumed.init(ropts, &err)) {
    std::cerr << "[SELF-TEST] SessionDAG reload by hash prefix failed: " << err << "\n";
    return 1;
  }
  if (resumed.context().session.session_id() != saved_id ||
      resumed.context().session.active_branch_cells().size() != saved_cells) {
    std::cerr << "[SELF-TEST] Reloaded session mismatch (expected id=" << saved_id
              << " cells=" << saved_cells << ", got id="
              << resumed.context().session.session_id() << " cells="
              << resumed.context().session.active_branch_cells().size() << ").\n";
    resumed.shutdown();
    return 1;
  }
  resumed.shutdown();

  ImPlot::DestroyContext();
  ImGui::DestroyContext();
  SDL_Quit();
  std::cout << "[SELF-TEST] REACTIVE SESSIONDAG + DESKTOP UI + FULL PIPELINE + RESUME PASSED.\n";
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
  bool headless = false;
  if (const char* env_hl = std::getenv("TVB_HEADLESS")) {
    if (std::string(env_hl) == "1") headless = true;
  }
  int headless_logical_w = 1440;
  int headless_logical_h = 900;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_help();
      return 0;
    } else if (arg == "--self-test") {
      self_test = true;
    } else if (arg == "--list-sessions") {
      list_sessions = true;
    } else if (arg == "--headless") {
      headless = true;
    } else if (arg == "--headless-size" && i + 1 < argc) {
      const std::string sz = argv[++i];
      const auto xp = sz.find('x');
      if (xp != std::string::npos) {
        const int lw = std::atoi(sz.substr(0, xp).c_str());
        const int lh = std::atoi(sz.substr(xp + 1).c_str());
        if (lw >= 640 && lh >= 400) {
          headless_logical_w = std::clamp(lw, 640, 3840);
          headless_logical_h = std::clamp(lh, 400, 2160);
        }
      }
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

  if (self_test) {
    if (!storage_explicit) {
      const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
      std::random_device rd;
      const uint32_t rnd = rd();
      const fs::path tmp_dir = fs::temp_directory_path() /
          ("tvb_studio_selftest_" + std::to_string(ticks) + "_" + std::to_string(rnd));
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

  if (headless) {
    SDL_SetHint(SDL_HINT_MAC_BACKGROUND_APP, "1");
    SDL_SetHint(SDL_HINT_VIDEO_ALLOW_SCREENSAVER, "1");
  }

  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
    std::cerr << "SDL_Init Error: " << SDL_GetError() << "\n";
    return 1;
  }

#if defined(__APPLE__)
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
#else
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, 0);
#endif
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
  SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
  SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);

  Uint32 win_flags = SDL_WINDOW_OPENGL | SDL_WINDOW_ALLOW_HIGHDPI;
  if (headless) {
    win_flags |= SDL_WINDOW_HIDDEN;
  } else {
    win_flags |= SDL_WINDOW_RESIZABLE;
  }

  SDL_Window* window = SDL_CreateWindow(
      "TVB-STUDIO // Native Virtual Brain Workbench",
      SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
      headless ? headless_logical_w : 1440,
      headless ? headless_logical_h : 900,
      win_flags);
  if (!window) {
    std::cerr << "SDL_CreateWindow Error: " << SDL_GetError() << "\n";
    SDL_Quit();
    return 1;
  }

  SDL_GLContext gl_context = SDL_GL_CreateContext(window);
  if (!gl_context) {
    std::cerr << "SDL_GL_CreateContext Error: " << SDL_GetError() << "\n";
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 1;
  }
  SDL_GL_MakeCurrent(window, gl_context);
  SDL_GL_SetSwapInterval(headless ? 0 : 1);
  tvb_gui::viz::init_gl_functions();

  int ww = headless_logical_w, wh = headless_logical_h;
  int dw_init = headless_logical_w * 2, dh_init = headless_logical_h * 2;
  float dpi_scale = 2.0f;
  GLuint headless_fbo = 0, headless_tex = 0, headless_rbo = 0;
  int headless_fb_w = headless_logical_w * 2;
  int headless_fb_h = headless_logical_h * 2;

  if (headless) {
    auto& gl = tvb_gui::viz::gl_procs();
    if (!gl.loaded) {
      std::cerr << "tvb-studio --headless: OpenGL FBO extensions unavailable.\n";
      SDL_GL_DeleteContext(gl_context);
      SDL_DestroyWindow(window);
      SDL_Quit();
      return 1;
    }
    gl.GenFramebuffers(1, &headless_fbo);
    gl.BindFramebuffer(GL_FRAMEBUFFER, headless_fbo);
    glGenTextures(1, &headless_tex);
    glBindTexture(GL_TEXTURE_2D, headless_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, headless_fb_w, headless_fb_h, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, headless_tex, 0);

    gl.GenRenderbuffers(1, &headless_rbo);
    gl.BindRenderbuffer(GL_RENDERBUFFER, headless_rbo);
    gl.RenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, headless_fb_w, headless_fb_h);
    gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, headless_rbo);

    if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      std::cerr << "tvb-studio --headless: offscreen FBO incomplete.\n";
      gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
      glDeleteTextures(1, &headless_tex);
      gl.DeleteRenderbuffers(1, &headless_rbo);
      gl.DeleteFramebuffers(1, &headless_fbo);
      SDL_GL_DeleteContext(gl_context);
      SDL_DestroyWindow(window);
      SDL_Quit();
      return 1;
    }
    gl.BindFramebuffer(GL_FRAMEBUFFER, 0);
  } else {
    SDL_GetWindowSize(window, &ww, &wh);
    SDL_GL_GetDrawableSize(window, &dw_init, &dh_init);
    dpi_scale = (ww > 0 && dw_init > ww)
                    ? std::clamp(std::round(static_cast<float>(dw_init) / static_cast<float>(ww)), 1.0f, 4.0f)
                    : 1.0f;
  }

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImPlot::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
  io.IniFilename = nullptr;
  ImFontConfig font_cfg;
  font_cfg.SizePixels = 13.5f * dpi_scale;
  font_cfg.OversampleH = 2;
  font_cfg.OversampleV = 2;
  font_cfg.PixelSnapH = true;

  static const ImWchar kGlyphRanges[] = {
      0x0020, 0x00FF,  // Basic Latin + Latin Supplement (middle dot, multiplication sign)
      0x0370, 0x03FF,  // Greek & Coptic (Delta, etc.)
      0x2000, 0x206F,  // General Punctuation (em-dash, etc.)
      0x2190, 0x21FF,  // Arrows
      0x2200, 0x22FF,  // Math Operators
      0x2440, 0x245F,  // Optical Character Recognition (branch icon U+2442)
      0x25A0, 0x25FF,  // Geometric Shapes (play, circles, dots)
      0x2600, 0x27BF,  // Misc Symbols & Dingbats (checkmark, heavy cross)
      0,
  };
  static const char* kPrimaryMonoFonts[] = {
      "/System/Library/Fonts/SFNSMono.ttf",
      "/System/Library/Fonts/Menlo.ttc",
      "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
      "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
      "C:\\Windows\\Fonts\\consola.ttf",
  };
  static const char* kSymbolFallbackFonts[] = {
      "/System/Library/Fonts/Apple Symbols.ttf",
      "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
      "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
      "C:\\Windows\\Fonts\\seguisym.ttf",
  };
  std::error_code f_ec;
  ImFont* loaded_font = nullptr;
  for (const char* fp : kPrimaryMonoFonts) {
    if (fs::exists(fp, f_ec)) {
      loaded_font = io.Fonts->AddFontFromFileTTF(fp, 13.5f * dpi_scale, &font_cfg, kGlyphRanges);
      if (loaded_font) break;
    }
  }
  if (loaded_font) {
    for (const char* sp : kSymbolFallbackFonts) {
      if (fs::exists(sp, f_ec)) {
        ImFontConfig merge_cfg = font_cfg;
        merge_cfg.MergeMode = true;
        merge_cfg.PixelSnapH = true;
        io.Fonts->AddFontFromFileTTF(sp, 13.0f * dpi_scale, &merge_cfg, kGlyphRanges);
      }
    }
  } else {
    font_cfg.OversampleH = 1;
    font_cfg.OversampleV = 1;
    font_cfg.SizePixels = 13.0f * dpi_scale;
    io.Fonts->AddFontDefault(&font_cfg);
  }
  io.FontGlobalScale = 1.0f / dpi_scale;

  tvb_gui::ui::apply_theme(tvb_gui::ui::ThemePreset::PhosphorCrt);

  ImGui_ImplSDL2_InitForOpenGL(window, gl_context);
  ImGui_ImplOpenGL3_Init("#version 330 core");

  tvb_gui::app::StudioInitOptions init_opts;
  init_opts.storage_root = storage_dir;
  init_opts.continue_latest = continue_latest;
  init_opts.continue_hash = continue_hash;

  tvb_gui::app::StudioApp app;
  app.set_interactive_gui(true);
  std::string init_err;
  if (!app.init(init_opts, &init_err)) {
    std::cerr << "StudioApp init error: " << init_err << "\n";
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL2_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    SDL_GL_DeleteContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();
    return 1;
  }

  SDL_EventState(SDL_DROPFILE, SDL_ENABLE);
  while (!app.should_quit()) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      ImGui_ImplSDL2_ProcessEvent(&event);
      if (event.type == SDL_QUIT) {
        app.request_quit();
      } else if (event.type == SDL_WINDOWEVENT &&
                 event.window.event == SDL_WINDOWEVENT_CLOSE &&
                 event.window.windowID == SDL_GetWindowID(window)) {
        app.request_quit();
      } else if (event.type == SDL_DROPFILE) {
        if (event.drop.file) {
          app.handle_dropped_file(event.drop.file);
          SDL_free(event.drop.file);
        }
      }
    }

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL2_NewFrame();
    if (headless) {
      io.DisplaySize = ImVec2(static_cast<float>(headless_logical_w),
                              static_cast<float>(headless_logical_h));
      io.DisplayFramebufferScale = ImVec2(dpi_scale, dpi_scale);
    }
    ImGui::NewFrame();

    app.render_frame();

    ImGui::Render();
    int dw = 0, dh = 0;
    const bool use_fbo = headless && headless_fbo != 0;
    if (use_fbo) {
      tvb_gui::viz::gl_procs().BindFramebuffer(GL_FRAMEBUFFER, headless_fbo);
      dw = headless_fb_w;
      dh = headless_fb_h;
    } else {
      SDL_GL_GetDrawableSize(window, &dw, &dh);
    }
    glViewport(0, 0, dw, dh);
    const auto& bg = tvb_gui::ui::active_palette().bg_dark;
    glClearColor(bg.x, bg.y, bg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    app.capture_pending_gl_snapshot(dw, dh, use_fbo);
    if (use_fbo) {
      glFlush();
      tvb_gui::viz::gl_procs().BindFramebuffer(GL_FRAMEBUFFER, 0);
      std::this_thread::sleep_for(std::chrono::milliseconds(16));
    } else {
      SDL_GL_SwapWindow(window);
    }
  }

  app.save_session(nullptr);
  if (!export_path.empty()) {
    std::string eerr;
    app.context().session.save_to_file(export_path, &eerr);
  }
  print_session_resume_banner(app.context().session);

  app.shutdown();
  if (headless_fbo != 0) {
    auto& gl = tvb_gui::viz::gl_procs();
    if (headless_tex) glDeleteTextures(1, &headless_tex);
    if (headless_rbo) gl.DeleteRenderbuffers(1, &headless_rbo);
    gl.DeleteFramebuffers(1, &headless_fbo);
  }
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplSDL2_Shutdown();
  ImPlot::DestroyContext();
  ImGui::DestroyContext();
  SDL_GL_DeleteContext(gl_context);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}
