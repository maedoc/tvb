// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "tutorial.hpp"

#include <imgui.h>

#include <algorithm>
#include <set>
#include <string>

#include "../app/studio_app.hpp"
#include "../workspaces/workspaces.hpp"
#include "theme.hpp"

namespace tvb_gui {
namespace ui {

namespace {

int count_bits(uint32_t mask, int n_steps) {
  int c = 0;
  for (int i = 0; i < n_steps; ++i) {
    if ((mask & (1u << i)) != 0u) ++c;
  }
  return c;
}

int distinct_subject_count(const app::AppContext& ctx) {
  std::set<std::string> subjs;
  for (const auto& r : ctx.project_records) {
    if (!r.subject.empty() && r.subject != "John Doe") subjs.insert(r.subject);
  }
  return static_cast<int>(subjs.size());
}

bool has_cohort_mean_analysis(const app::AppContext& ctx) {
  for (const auto& r : ctx.project_records) {
    if (r.subject == "COHORT_MEAN" || r.title.find("CohortMean_") != std::string::npos) {
      return true;
    }
  }
  return false;
}

int count_cohort_posterior_subjects(const app::AppContext& ctx) {
  std::set<std::string> subjs;
  for (const auto& r : ctx.project_records) {
    if (r.type.find("PosteriorResult") != std::string::npos) {
      subjs.insert(r.subject.empty() ? r.gid : r.subject);
    }
  }
  return static_cast<int>(subjs.size());
}

const char* pilot_rank_for_xp(int xp) {
  if (xp >= 1200) return "VIRTUAL BRAIN ACE";
  if (xp >= 700) return "ARCHITECT";
  if (xp >= 300) return "OPERATOR";
  return "CADET";
}

struct MissionStepInfo {
  const char* title;
  const char* objective;
  const char* hotkey_hint;
  std::optional<WorkspaceId> target_ws;
};

struct MissionInfo {
  const char* code;
  const char* title;
  int n_steps;
  const MissionStepInfo* steps;
};

constexpr MissionStepInfo kM1Steps[4] = {
    {"Acquire Connectome & Surface",
     "Load starter data or click SYNTHETIC BRAIN KIT in F1:DATA.",
     "Press [F1] / [Cmd+1], click GENERATE SYNTHETIC BRAIN KIT",
     WorkspaceId::Data},
    {"Inspect Mosaic Subnetworks",
     "Open the Mosaic Builder & inspect neural mass + noise settings.",
     "Press [F2] / [Cmd+2]",
     WorkspaceId::Mosaic},
    {"Fire Whole-Brain Simulation",
     "Simulate the active Mosaic into a TimeSeriesRegion dataset.",
     "Press [F5] or [Cmd+R] in F2:MOSAIC",
     WorkspaceId::Mosaic},
    {"3D Brain & Oscilloscope Viz",
     "Inspect the simulated activity in the interactive 3D Brain Viewport.",
     "Press [F6] / [Cmd+6]; orbit with [WASD], zoom [Q/E], [Space] animate",
     WorkspaceId::Viz},
};

constexpr MissionStepInfo kM2Steps[3] = {
    {"Yank a Datatype GID",
     "Select any Mosaic/Connectivity in the tree and yank its GID.",
     "Move tree with [j/k] and press [y] to yank GID",
     std::nullopt},
    {"Arm Sweep Parameter Axes",
     "Add >=1 Mosaic/Noise parameter axis in Parameter Space Exploration.",
     "Press [F3] / [Cmd+3] and click + ADD SWEEP AXIS",
     WorkspaceId::Sweep},
    {"Execute Multi-Lane SIMD Grid",
     "Run parallel SweepRunner across your parameter grid.",
     "Press [F5] or [Cmd+R] in F3:SWEEP",
     WorkspaceId::Sweep},
};

constexpr MissionStepInfo kM3Steps[4] = {
    {"Monte Carlo Prior Bank",
     "Simulate a parameter/feature bank across your Prior.",
     "Press [F4] Stage 1 -> LAUNCH MONTE CARLO BANK",
     WorkspaceId::Sbi},
    {"Train Neural Density Estimator",
     "Fit an NSF/MDN/MAF AmortizedPosterior on the SimulationBank.",
     "Switch to Stage 2 -> TRAIN POSTERIOR [F5]",
     WorkspaceId::Sbi},
    {"SBC & HPD Calibration",
     "Verify posterior empirical coverage and Simulation-Based Calibration ranks.",
     "Switch to Stage 3 -> RUN SBC & HPD CALIBRATION",
     WorkspaceId::Sbi},
    {"Amortized Posterior & Subspace",
     "Draw posterior samples and inspect Active Subspace + Corner Pair-Plot.",
     "Switch to Stage 4 -> SYNTHESIZE TEST OBS & INFER",
     WorkspaceId::Sbi},
};

constexpr MissionStepInfo kM4Steps[4] = {
    {"Assemble Multi-Subject Cohort",
     "Import a BIDS folder or generate >= 3 subjects in F1:DATA.",
     "Open F1:DATA -> PROJECTS & COHORT MATRIX -> GENERATE SYNTHETIC COHORT",
     WorkspaceId::Data},
    {"Group Tree & Mark Datasets",
     "Group Project Data Tree BY SUBJECT and mark cohort items.",
     "Press [Ctrl/Cmd+G] for BY SUBJECT and [m] to mark items",
     std::nullopt},
    {"Batch Cohort Connectivity & Mean",
     "Run Pearson FC / PSD across marked subjects and store COHORT_MEAN.",
     "Press [Shift+F5] / [Cmd+5] ANALYZE -> BATCH RUN ON COHORT",
     WorkspaceId::Analyze},
    {"Cohort SBI Forest Plot",
     "Batch-infer >= 2 subjects' TimeSeries to unlock the Cohort Forest Plot.",
     "Open F4:SBI Stage 4 -> BATCH INFER COHORT",
     WorkspaceId::Sbi},
};

constexpr MissionInfo kMissions[4] = {
    {"MISSION 01", "FIRST CONTACT — BRAIN & MOSAIC", 4, kM1Steps},
    {"MISSION 02", "TRACKER PARAMETER SWEEP (PSE)", 3, kM2Steps},
    {"MISSION 03", "AMORTIZED SBI / CDE INFERENCE", 4, kM3Steps},
    {"MISSION 04", "COHORT & MULTI-SUBJECT SCALE", 4, kM4Steps},
};

bool is_step_done(const app::AppContext& ctx, int m, int s) {
  switch (m) {
    case 0:
      switch (s) {
        case 0: return ctx.active_conn.has_value();
        case 1: return ctx.active_workspace == WorkspaceId::Mosaic && ctx.editing_mosaic.has_value();
        case 2: return ctx.active_ts.has_value();
        case 3: return ctx.active_workspace == WorkspaceId::Viz && ctx.active_ts.has_value();
        default: return false;
      }
    case 1:
      switch (s) {
        case 0: return !ctx.yanked_gid.empty();
        case 1: return ctx.active_workspace == WorkspaceId::Sweep && !ctx.sweep_ui.pinned_targets.empty();
        case 2: return ctx.active_pse.has_value();
        default: return false;
      }
    case 2:
      switch (s) {
        case 0: return ctx.active_bank.has_value();
        case 1: return ctx.active_posterior.has_value();
        case 2: return ctx.active_calibration.has_value();
        case 3: return ctx.active_posterior_result.has_value();
        default: return false;
      }
    case 3:
      switch (s) {
        case 0: return distinct_subject_count(ctx) >= 3;
        case 1: return ctx.tree_group_mode == app::AppContext::TreeGroupMode::BySubject || !ctx.marked_gids.empty();
        case 2: return has_cohort_mean_analysis(ctx);
        case 3: return count_cohort_posterior_subjects(ctx) >= 2;
        default: return false;
      }
    default:
      return false;
  }
}

void trigger_auto_step(app::AppContext& ctx, int m, int s) {
  if (ctx.jobs.is_busy()) {
    ctx.toast("Wait for active background job to finish.");
    return;
  }
  switch (m) {
    case 0:
      if (s == 0) {
        ctx.active_workspace = WorkspaceId::Data;
        ctx.request_layout_rebuild = true;
        ctx.generate_synthetic_test_kit();
      } else if (s == 1) {
        if (!ctx.active_conn) ctx.generate_synthetic_test_kit();
        if (!ctx.editing_mosaic && ctx.active_conn) {
          ctx.editing_mosaic = MosaicConfigData::make_default_for_connectivity(*ctx.active_conn);
        }
        ctx.active_workspace = WorkspaceId::Mosaic;
        ctx.request_layout_rebuild = true;
      } else if (s == 2) {
        if (!ctx.active_conn) ctx.generate_synthetic_test_kit();
        ctx.active_workspace = WorkspaceId::Mosaic;
        ctx.request_layout_rebuild = true;
        workspaces::run_mosaic_workspace_primary(ctx);
      } else if (s == 3) {
        ctx.active_workspace = WorkspaceId::Viz;
        ctx.request_layout_rebuild = true;
      }
      break;

    case 1:
      if (s == 0) {
        for (const auto& r : ctx.project_records) {
          if (r.type.find("Mosaic") != std::string::npos ||
              r.type.find("Connectivity") != std::string::npos) {
            ctx.yanked_gid = r.gid;
            ctx.yanked_type = r.type;
            ctx.yanked_title = r.title;
            ctx.toast("Auto-yanked [" + r.title + "] for [p] paste-drop.");
            break;
          }
        }
        if (ctx.yanked_gid.empty()) {
          ctx.generate_synthetic_test_kit();
          if (ctx.editing_mosaic) {
            ctx.yanked_gid = ctx.editing_mosaic->gid.str();
            ctx.yanked_type = "MosaicNetworkIndex";
            ctx.yanked_title = ctx.editing_mosaic->title;
          }
        }
      } else if (s == 1) {
        if (!ctx.active_conn) ctx.generate_synthetic_test_kit();
        if (ctx.editing_mosaic && ctx.sweep_ui.pinned_targets.empty()) {
          const auto avail = ctx.editing_mosaic->available_sweep_params();
          if (!avail.empty()) ctx.pin_to_sweep(avail[0]);
          if (avail.size() >= 3) ctx.pin_to_sweep(avail[2]);
        }
        ctx.active_workspace = WorkspaceId::Sweep;
        ctx.request_layout_rebuild = true;
      } else if (s == 2) {
        if (!ctx.active_conn) ctx.generate_synthetic_test_kit();
        ctx.active_workspace = WorkspaceId::Sweep;
        ctx.request_layout_rebuild = true;
        workspaces::run_sweep_workspace_primary(ctx);
      }
      break;

    case 2:
      if (!ctx.active_conn) ctx.generate_synthetic_test_kit();
      ctx.active_workspace = WorkspaceId::Sbi;
      ctx.request_layout_rebuild = true;
      ctx.sbi_ui.subtab = s;
      if (s == 0) {
        ctx.sbi_ui.n_sims = std::min<int64_t>(ctx.sbi_ui.n_sims, 64);
        workspaces::run_sbi_workspace_primary(ctx);
      } else if (s == 1) {
        if (ctx.active_bank) workspaces::run_sbi_workspace_primary(ctx);
        else ctx.toast("Run Stage 1 Monte Carlo Bank first.");
      } else if (s == 2) {
        if (ctx.active_posterior && ctx.active_bank) workspaces::run_sbi_workspace_primary(ctx);
        else ctx.toast("Train an AmortizedPosterior in Stage 2 first.");
      } else if (s == 3) {
        if (ctx.active_posterior && ctx.active_bank && ctx.active_bank->n_valid > 0) {
          const int D = static_cast<int>(ctx.active_bank->param_dim);
          const int F = static_cast<int>(ctx.active_bank->feature_dim);
          const int row = static_cast<int>(ctx.active_bank->n_valid - 1);
          ctx.sbi_ui.obs_x.resize(static_cast<size_t>(F));
          ctx.sbi_ui.ground_truth_theta.resize(static_cast<size_t>(D));
          for (int f = 0; f < F; ++f) {
            ctx.sbi_ui.obs_x[static_cast<size_t>(f)] =
                ctx.active_bank->features[static_cast<size_t>(row * F + f)];
          }
          for (int d = 0; d < D; ++d) {
            ctx.sbi_ui.ground_truth_theta[static_cast<size_t>(d)] =
                ctx.active_bank->theta[static_cast<size_t>(row * D + d)];
          }
          workspaces::run_sbi_workspace_primary(ctx);
        } else {
          ctx.toast("Train an AmortizedPosterior & Bank in Stages 1-2 first.");
        }
      }
      break;

    case 3:
      if (s == 0) {
        ctx.active_workspace = WorkspaceId::Data;
        ctx.data_subtab = 1;
        ctx.request_layout_rebuild = true;
        ctx.jobs.launch_synthetic_cohort_generation(*ctx.dao, ctx.active_project.id, 4, "");
      } else if (s == 1) {
        ctx.tree_group_mode = app::AppContext::TreeGroupMode::BySubject;
        for (const auto& r : ctx.project_records) {
          if (r.type.find("TimeSeries") != std::string::npos) ctx.marked_gids.insert(r.gid);
        }
        ctx.toast("Grouped tree BY SUBJECT and marked cohort TimeSeries.");
      } else if (s == 2) {
        ctx.active_workspace = WorkspaceId::Analyze;
        ctx.request_layout_rebuild = true;
        const auto ts_gids = ctx.resolve_cohort_timeseries_gids();
        if (!ts_gids.empty()) {
          ctx.jobs.launch_cohort_analyzer(*ctx.dao, ctx.active_project.id, ts_gids, 0);
        } else {
          ctx.toast("Generate or import cohort TimeSeries first (Step 1).");
        }
      } else if (s == 3) {
        if (!ctx.active_posterior) {
          for (const auto& r : ctx.project_records) {
            if (r.type.find("AmortizedPosterior") != std::string::npos) {
              ctx.select_and_load_gid(r.gid);
              break;
            }
          }
        }
        const auto ts_gids = ctx.resolve_cohort_timeseries_gids();
        if (ctx.active_posterior && !ts_gids.empty()) {
          ctx.active_workspace = WorkspaceId::Sbi;
          ctx.sbi_ui.subtab = 3;
          ctx.request_layout_rebuild = true;
          ctx.jobs.launch_cohort_inference(
              *ctx.dao, ctx.active_project.id, *ctx.active_posterior, ts_gids,
              ctx.sbi_ui.inf_samples, ctx.sbi_ui.burn_in_ms,
              ctx.active_conn ? &(*ctx.active_conn) : nullptr);
        } else {
          ctx.active_workspace = WorkspaceId::Sbi;
          ctx.sbi_ui.subtab = 0;
          ctx.request_layout_rebuild = true;
          ctx.toast("Complete Mission 03 (Stages 1-2) to train a Posterior first, then re-run Step 4.");
        }
      }
      break;
  }
}

}  // namespace

void tick_tutorial(app::AppContext& ctx) {
  auto& tut = ctx.tutorial;
  tut.mission_idx = std::clamp(tut.mission_idx, 0, 3);
  const auto& mis = kMissions[tut.mission_idx];
  tut.step_idx = std::clamp(tut.step_idx, 0, mis.n_steps - 1);

  bool newly_completed_cur = false;
  for (int m = 0; m < 4; ++m) {
    for (int s = 0; s < kMissions[m].n_steps; ++s) {
      const uint32_t bit = 1u << s;
      if ((tut.completed_masks[static_cast<size_t>(m)] & bit) == 0u && is_step_done(ctx, m, s)) {
        tut.completed_masks[static_cast<size_t>(m)] |= bit;
        tut.xp += 100;
        if (m == tut.mission_idx && s == tut.step_idx) newly_completed_cur = true;
        if (tut.open) {
          ctx.toast("MISSION STEP COMPLETE [+100 XP]: " + std::string(kMissions[m].steps[s].title));
        }
      }
    }
  }
  if (newly_completed_cur && tut.step_idx + 1 < mis.n_steps) {
    ++tut.step_idx;
  }
}

std::optional<WorkspaceId> tutorial_target_workspace(const app::AppContext& ctx) {
  const auto& tut = ctx.tutorial;
  if (!tut.open) return std::nullopt;
  const int m = std::clamp(tut.mission_idx, 0, 3);
  const auto& mis = kMissions[m];
  const int s = std::clamp(tut.step_idx, 0, mis.n_steps - 1);
  if ((tut.completed_masks[static_cast<size_t>(m)] & (1u << s)) != 0u) return std::nullopt;
  return mis.steps[s].target_ws;
}

void render_tutorial_window(app::AppContext& ctx) {
  auto& tut = ctx.tutorial;
  if (!tut.open) return;

  const auto& pal = active_palette();
  ImGui::SetNextWindowSize(ImVec2(560.0f, 380.0f), ImGuiCond_FirstUseEver);
  if (ImGui::Begin("TRAINING MISSIONS [F8]", &tut.open)) {
    draw_section_banner("ACADEMY", "Interactive TVB Research Operator Missions");
    ImGui::SameLine();
    ImGui::TextColored(pal.secondary, "  PILOT RANK: %s  (%d XP)", pilot_rank_for_xp(tut.xp), tut.xp);

    // Mission selector tabs
    for (int m = 0; m < 4; ++m) {
      if (m > 0) ImGui::SameLine();
      const bool cur = (tut.mission_idx == m);
      const int done_cnt = count_bits(tut.completed_masks[static_cast<size_t>(m)], kMissions[m].n_steps);
      char mbuf[48];
      std::snprintf(mbuf, sizeof(mbuf), "M%02d (%d/%d)", m + 1, done_cnt, kMissions[m].n_steps);
      if (cur) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.32f));
      if (ImGui::SmallButton(mbuf)) {
        tut.mission_idx = m;
        tut.step_idx = 0;
      }
      if (cur) ImGui::PopStyleColor();
    }

    const int m = std::clamp(tut.mission_idx, 0, 3);
    const auto& mis = kMissions[m];
    tut.step_idx = std::clamp(tut.step_idx, 0, mis.n_steps - 1);
    const int done_steps = count_bits(tut.completed_masks[static_cast<size_t>(m)], mis.n_steps);

    ImGui::Spacing();
    ImGui::TextColored(pal.accent, "%s // %s", mis.code, mis.title);
    char pov[48];
    std::snprintf(pov, sizeof(pov), "%d / %d OBJECTIVES", done_steps, mis.n_steps);
    draw_stepped_progress_bar(static_cast<double>(done_steps) / static_cast<double>(mis.n_steps),
                              ImVec2(-1.0f, 18.0f), pov);

    ImGui::Spacing();
    ImGui::BeginChild("##tut_steps", ImVec2(0, 155.0f), ImGuiChildFlags_Borders);
    for (int s = 0; s < mis.n_steps; ++s) {
      const bool done = (tut.completed_masks[static_cast<size_t>(m)] & (1u << s)) != 0u;
      const bool active = (tut.step_idx == s);
      ImGui::PushID(s);
      draw_led_badge(done ? "OK " : (active ? ">> " : "-- "), done ? pal.accent : (active ? pal.secondary : pal.text_dim), done || active);
      ImGui::SameLine();
      if (ImGui::Selectable(mis.steps[s].title, active)) {
        tut.step_idx = s;
      }
      ImGui::PopID();
    }
    ImGui::EndChild();

    const auto& cur_step = mis.steps[tut.step_idx];
    ImGui::BeginChild("##tut_brief", ImVec2(0, 74.0f), ImGuiChildFlags_Borders);
    ImGui::TextWrapped("OBJECTIVE: %s", cur_step.objective);
    ImGui::TextColored(pal.secondary, "KEY / ACTION: %s", cur_step.hotkey_hint);
    ImGui::EndChild();

    if (ImGui::Button("< PREV [ [ ]")) {
      tut.step_idx = std::max(0, tut.step_idx - 1);
    }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
    if (ImGui::Button("AUTO-DO STEP")) {
      trigger_auto_step(ctx, m, tut.step_idx);
    }
    ImGui::PopStyleColor();
    ImGui::SameLine();
    if (ImGui::Button("NEXT [ ] ] >")) {
      if (tut.step_idx + 1 < mis.n_steps) ++tut.step_idx;
      else if (tut.mission_idx + 1 < 4) { ++tut.mission_idx; tut.step_idx = 0; }
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("RESET MISSION")) {
      tut.completed_masks[static_cast<size_t>(m)] = 0u;
      tut.step_idx = 0;
    }
  }
  ImGui::End();
}

}  // namespace ui
}  // namespace tvb_gui
