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
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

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
  std::cout << "tvb-studio — Native Standalone The Virtual Brain Workbench\n"
            << "Usage: tvb-studio [--storage <dir>] [--self-test] [--help]\n";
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

  ctx.refresh_project_state();
  ctx.resource_monitor.force_sample(
      ctx.estimate_loaded_cache_bytes(), 0ULL, ctx.cached_total_tvb_bytes, storage_dir);
  std::cout << "[SELF-TEST] Persisted " << ctx.project_records.size() << " datatypes.\n";

  // 9. Headless SDL2 + Dear ImGui + ImPlot 6-Workspace + Telemetry/Tutorial UI Render Pass
  if (SDL_Init(SDL_INIT_VIDEO | SDL_INIT_TIMER) != 0) {
    std::cerr << "[SELF-TEST] SDL_Init failed: " << SDL_GetError() << "\n";
    return 1;
  }
  ImGui::CreateContext();
  ImPlot::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
  io.DisplaySize = ImVec2(1280.0f, 720.0f);
  io.DeltaTime = 1.0f / 60.0f;

  unsigned char* pixels = nullptr;
  int w = 0, h = 0;
  io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
  io.Fonts->SetTexID(static_cast<ImTextureID>(1ULL));

  ctx.tutorial.open = true;
  ctx.show_telemetry_panel = true;
  ctx.show_queue_panel = true;
  const tvb_gui::ui::ThemePreset themes[4] = {
      tvb_gui::ui::ThemePreset::PhosphorCrt,
      tvb_gui::ui::ThemePreset::AmberTerminal,
      tvb_gui::ui::ThemePreset::Synthwave,
      tvb_gui::ui::ThemePreset::BorlandTui,
  };

  for (int ws = 0; ws < 6; ++ws) {
    tvb_gui::ui::apply_theme(themes[ws % 4]);
    if (ws == 0) ctx.data_subtab = 1;  // Exercise Projects & Cohort Matrix tab
    app.set_workspace(static_cast<tvb_gui::ui::WorkspaceId>(ws));
    ImGui::NewFrame();
    app.render_frame();
    ImGui::Render();
    ImDrawData* dd = ImGui::GetDrawData();
    if (!dd || dd->CmdListsCount == 0) {
      std::cerr << "[SELF-TEST] Empty ImGui draw list on workspace " << ws << "\n";
      return 1;
    }
  }
  ctx.data_subtab = 2;  // Exercise Provenance DAG tab
  app.set_workspace(tvb_gui::ui::WorkspaceId::Data);
  ImGui::NewFrame();
  app.render_frame();
  ImGui::Render();

  app.shutdown();
  ImPlot::DestroyContext();
  ImGui::DestroyContext();
  SDL_Quit();
  std::cout << "[SELF-TEST] ALL 6 WORKSPACES + FULL PIPELINE PASSED.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string storage_dir = default_storage_dir();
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
    }
  }

  if (self_test) {
    return run_self_test(storage_dir);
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

  SDL_Window* window = SDL_CreateWindow(
      "TVB-STUDIO // Native Virtual Brain Workbench",
      SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
      1440, 900,
      SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE | SDL_WINDOW_ALLOW_HIGHDPI);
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
  SDL_GL_SetSwapInterval(1);
  tvb_gui::viz::init_gl_functions();

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImPlot::CreateContext();
  ImGuiIO& io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_DockingEnable;
  io.IniFilename = nullptr;  // programmatic F1..F6 workspace dock layouts stay clean
  int ww = 1, wh = 1, dw_init = 1, dh_init = 1;
  SDL_GetWindowSize(window, &ww, &wh);
  SDL_GL_GetDrawableSize(window, &dw_init, &dh_init);
  const float dpi_scale = (ww > 0 && dw_init > ww)
                              ? std::clamp(std::round(static_cast<float>(dw_init) / static_cast<float>(ww)), 1.0f, 4.0f)
                              : 1.0f;
  ImFontConfig font_cfg;
  font_cfg.SizePixels = 13.0f * dpi_scale;
  font_cfg.OversampleH = 1;
  font_cfg.OversampleV = 1;
  font_cfg.PixelSnapH = true;
  io.Fonts->AddFontDefault(&font_cfg);
  io.FontGlobalScale = 1.0f / dpi_scale;

  tvb_gui::ui::apply_theme(tvb_gui::ui::ThemePreset::PhosphorCrt);

  ImGui_ImplSDL2_InitForOpenGL(window, gl_context);
  ImGui_ImplOpenGL3_Init("#version 330 core");

  tvb_gui::app::StudioApp app;
  app.set_interactive_gui(true);
  std::string init_err;
  if (!app.init(storage_dir, &init_err)) {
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
    ImGui::NewFrame();

    app.render_frame();

    ImGui::Render();
    int dw = 0, dh = 0;
    SDL_GL_GetDrawableSize(window, &dw, &dh);
    glViewport(0, 0, dw, dh);
    const auto& bg = tvb_gui::ui::active_palette().bg_dark;
    glClearColor(bg.x, bg.y, bg.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    SDL_GL_SwapWindow(window);
  }

  app.shutdown();
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplSDL2_Shutdown();
  ImPlot::DestroyContext();
  ImGui::DestroyContext();
  SDL_GL_DeleteContext(gl_context);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}
