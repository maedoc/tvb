// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "../core/resource_monitor.hpp"
#include "../ui/theme.hpp"

namespace tvb_gui {
namespace workspaces {

namespace {

using json = nlohmann::json;

std::vector<std::string> collect_selected_features(const app::SbiUiState& s) {
  std::vector<std::string> out;
  if (s.feat_mean) out.push_back("mean");
  if (s.feat_std) out.push_back("std");
  if (s.feat_rms) out.push_back("rms");
  if (s.feat_kurtosis) out.push_back("kurtosis");
  if (s.feat_avg_power) out.push_back("average_power");
  if (s.feat_fc_summary) out.push_back("fc_summary");
  if (s.feat_fcd_summary) out.push_back("fcd_summary");
  if (s.feat_kuramoto) out.push_back("kuramoto_sync");
  if (out.empty()) out.push_back("mean");
  return out;
}

void reset_prior_defaults_for_kind(app::PriorPinItem& pin) {
  const double dlo = pin.target.domain.has_domain ? pin.target.domain.lo : pin.target.default_val * 0.5;
  const double dhi = pin.target.domain.has_domain ? pin.target.domain.hi : pin.target.default_val * 1.5;
  const double lo = (dhi > dlo) ? dlo : (pin.target.default_val - 0.5);
  const double hi = (dhi > dlo) ? dhi : (pin.target.default_val + 0.5);
  const double mid = 0.5 * (lo + hi);
  const double sd = std::max(1e-2, (hi - lo) / 4.0);
  switch (pin.kind_idx) {
    case 1:  // Normal(mu, sigma)
      pin.p0 = mid;
      pin.p1 = sd;
      break;
    case 2:  // TruncNormal(mu, sigma, lo, hi)
      pin.p0 = mid;
      pin.p1 = sd;
      pin.p2 = lo;
      pin.p3 = hi;
      break;
    case 3:  // LogNormal(log_mu, log_sigma)
      pin.p0 = std::log(std::max(1e-3, std::fabs(mid)));
      pin.p1 = 0.35;
      break;
    case 4:  // Gamma(alpha, beta)
      pin.p0 = 2.0;
      pin.p1 = std::max(0.1, 2.0 / std::max(1e-3, std::fabs(mid)));
      break;
    case 0:
    default:  // BoxUniform(lo, hi)
      pin.p0 = lo;
      pin.p1 = hi;
      break;
  }
}

tvb::infer::PriorSpec1D make_prior_1d(const app::PriorPinItem& pin) {
  switch (pin.kind_idx) {
    case 1:
      return tvb::infer::PriorSpec1D::normal(pin.p0, std::max(1e-3, pin.p1), pin.target.key);
    case 2:
      return tvb::infer::PriorSpec1D::truncated_normal(
          pin.p0, std::max(1e-3, pin.p1), pin.p2, std::max(pin.p2 + 1e-3, pin.p3), pin.target.key);
    case 3:
      return tvb::infer::PriorSpec1D::log_normal(pin.p0, std::max(1e-3, pin.p1), pin.target.key);
    case 4:
      return tvb::infer::PriorSpec1D::gamma(std::max(0.2, pin.p0), std::max(1e-3, pin.p1), pin.target.key);
    default:
      return tvb::infer::PriorSpec1D::box_uniform(
          pin.p0, std::max(pin.p0 + 1e-4, pin.p1), pin.target.key);
  }
}

void run_stage1_mc(app::AppContext& ctx) {
  auto& sbi = ctx.sbi_ui;
  sbi.n_sims = std::clamp<int64_t>(sbi.n_sims, 8, 1000000);
  sbi.burn_in_ms = std::max(0.0, sbi.burn_in_ms);
  if (!ctx.editing_mosaic && !sbi.mosaic_gid.empty()) {
    ctx.editing_mosaic = ctx.dao->load_mosaic(sbi.mosaic_gid);
  }
  if (ctx.editing_mosaic && !ctx.editing_mosaic->connectivity_gid.is_null() &&
      (!ctx.active_conn || ctx.editing_mosaic->connectivity_gid != ctx.active_conn->gid)) {
    if (auto c = ctx.dao->load_connectivity(ctx.editing_mosaic->connectivity_gid.str())) {
      ctx.active_conn = *c;
    }
  }
  if (!ctx.editing_mosaic || !ctx.active_conn) {
    ctx.toast("Stage 1 requires MosaicNetwork + Connectivity.");
    return;
  }
  std::string err;
  if (!ctx.editing_mosaic->validate(&err) ||
      !ctx.editing_mosaic->validate_partition(ctx.active_conn->number_of_regions, &err)) {
    ctx.toast("Mosaic validation failed: " + err);
    return;
  }
  if (sbi.prior_pins.empty()) {
    const auto avail = ctx.editing_mosaic->available_sweep_params();
    if (!avail.empty()) ctx.pin_to_prior(avail[0]);
    if (avail.size() >= 3) ctx.pin_to_prior(avail[2]);
  }
  if (sbi.prior_pins.empty()) return;

  app::MonteCarloJobSpec job;
  job.mosaic = *ctx.editing_mosaic;
  job.conn = *ctx.active_conn;
  if (ctx.active_surf) job.surf = *ctx.active_surf;
  if (ctx.active_rm) job.rm = *ctx.active_rm;
  if (ctx.active_proj) job.proj = *ctx.active_proj;
  if (ctx.active_sensors) job.sensors = *ctx.active_sensors;

  for (const auto& pin : sbi.prior_pins) {
    job.prior.dims.push_back(make_prior_1d(pin));
    tvb::infer::McOverrideTarget mt;
    mt.target = pin.target.target;
    mt.target_idx = pin.target.target_idx;
    mt.param_idx = pin.target.param_idx;
    mt.node_idx = pin.target.node_idx;
    mt.stim_idx = pin.target.stim_idx;
    job.targets.push_back(mt);
    job.param_names.push_back(pin.target.key);
  }
  job.feature_names = collect_selected_features(sbi);
  job.burn_in_ms = sbi.burn_in_ms;
  job.n_sims = sbi.n_sims;
  job.master_seed = sbi.mc_seed;
  job.inputs = {job.mosaic.gid.str(), job.conn.gid.str()};
  job.feature_config_json = json({
      {"feature_names", job.feature_names},
      {"burn_in_ms", job.burn_in_ms},
      {"spatial_reduction", "MeanStd"},
  }).dump();

  ctx.jobs.launch_monte_carlo_bank(*ctx.dao, ctx.active_project.id, std::move(job));
}

void run_stage2_train(app::AppContext& ctx) {
  auto& sbi = ctx.sbi_ui;
  sbi.hidden_w = std::clamp(sbi.hidden_w, 4, 1024);
  sbi.n_blocks = std::clamp(sbi.n_blocks, 1, 32);
  sbi.n_bins = std::clamp(sbi.n_bins, 2, 64);
  sbi.ensemble_size = std::clamp(sbi.ensemble_size, 1, 16);
  sbi.n_epochs = std::clamp(sbi.n_epochs, 5, 5000);
  sbi.lr = std::clamp(sbi.lr, 1e-6f, 1.0f);
  if (!ctx.active_bank && !sbi.bank_gid.empty()) {
    ctx.active_bank = ctx.dao->load_simulation_bank(sbi.bank_gid);
  }
  if (!ctx.active_bank) {
    ctx.toast("Drop or select a SimulationBank first.");
    return;
  }
  app::TrainPosteriorJobSpec job;
  job.bank = *ctx.active_bank;
  const tvb::cde::CdeKind kinds[4] = {
      tvb::cde::CdeKind::MDN, tvb::cde::CdeKind::MAF,
      tvb::cde::CdeKind::NSF, tvb::cde::CdeKind::AttnMAF};
  const char* knames[4] = {"MDN", "MAF", "NSF", "AttnMAF"};
  const int ki = std::clamp(sbi.est_kind_idx, 0, 3);
  job.cde_kind = kinds[ki];
  job.estimator_name = knames[ki];
  job.est_params.n_blocks = sbi.n_blocks;
  job.est_params.n_bins = sbi.n_bins;
  job.est_params.hidden_dims = {sbi.hidden_w, sbi.hidden_w};
  job.est_params.ensemble_size = std::max(1, sbi.ensemble_size);
  if (job.cde_kind == tvb::cde::CdeKind::AttnMAF) {
    job.est_params.seq_len = 1;
    job.est_params.token_dim = static_cast<int>(job.bank.feature_dim);
  }
  job.train_cfg.hidden_dims = {sbi.hidden_w, sbi.hidden_w};
  job.train_cfg.n_epochs = std::max(5, sbi.n_epochs);
  job.train_cfg.learning_rate = static_cast<double>(sbi.lr);
  job.train_cfg.batch_size = std::min(128, std::max(16, static_cast<int>(job.bank.n_valid / 2)));
  job.inputs = {job.bank.gid.str()};
  ctx.jobs.launch_cde_training(*ctx.dao, ctx.active_project.id, std::move(job));
}

void run_stage3_cal(app::AppContext& ctx) {
  auto& sbi = ctx.sbi_ui;
  sbi.n_cal = std::clamp(sbi.n_cal, 4, 10000);
  sbi.n_post_samples = std::clamp(sbi.n_post_samples, 10, 50000);
  if (!ctx.active_posterior && !sbi.post_gid.empty()) {
    ctx.active_posterior = ctx.dao->load_posterior(sbi.post_gid);
  }
  if (!ctx.active_bank && !sbi.cal_bank_gid.empty()) {
    ctx.active_bank = ctx.dao->load_simulation_bank(sbi.cal_bank_gid);
  }
  if (!ctx.active_posterior || !ctx.active_bank) {
    ctx.toast("Calibration requires AmortizedPosterior + SimulationBank.");
    return;
  }
  app::CalibrationJobSpec job;
  job.posterior = *ctx.active_posterior;
  job.heldout_or_bank = *ctx.active_bank;
  job.n_cal = sbi.n_cal;
  job.n_post_samples = sbi.n_post_samples;
  job.inputs = {job.posterior.gid.str(), job.heldout_or_bank.gid.str()};
  ctx.jobs.launch_calibration(*ctx.dao, ctx.active_project.id, std::move(job));
}

void run_stage4_infer(app::AppContext& ctx) {
  auto& sbi = ctx.sbi_ui;
  sbi.inf_samples = std::clamp(sbi.inf_samples, 50, 100000);
  if (!ctx.active_posterior && !sbi.post_gid.empty()) {
    ctx.active_posterior = ctx.dao->load_posterior(sbi.post_gid);
  }
  if (!ctx.active_posterior || !ctx.active_posterior->ensure_hydrated()) {
    ctx.toast("Assign a valid AmortizedPosterior first.");
    return;
  }
  if (sbi.obs_x.size() != static_cast<size_t>(ctx.active_posterior->runtime_posterior->feature_dim())) {
    if (ctx.active_bank && ctx.active_bank->n_valid > 0 &&
        ctx.active_bank->feature_dim == ctx.active_posterior->runtime_posterior->feature_dim()) {
      // Pick first held-out sample from active SimulationBank if no TimeSeries dropped
      const int D = static_cast<int>(ctx.active_bank->param_dim);
      const int F = static_cast<int>(ctx.active_bank->feature_dim);
      sbi.obs_x.resize(static_cast<size_t>(F));
      for (int f = 0; f < F; ++f) sbi.obs_x[static_cast<size_t>(f)] = ctx.active_bank->features[static_cast<size_t>(f)];
      sbi.ground_truth_theta.resize(static_cast<size_t>(D));
      for (int d = 0; d < D; ++d) sbi.ground_truth_theta[static_cast<size_t>(d)] = ctx.active_bank->theta[static_cast<size_t>(d)];
    } else {
      ctx.toast("Drop a matching TimeSeries or SimulationBank observation row.");
      return;
    }
  }
  app::InferenceJobSpec job;
  job.posterior = *ctx.active_posterior;
  job.x_obs = sbi.obs_x;
  job.ground_truth_theta = sbi.ground_truth_theta;
  job.n_samples = sbi.inf_samples;
  job.inputs = {job.posterior.gid.str()};
  if (!sbi.obs_ts_gid.empty()) job.inputs.push_back(sbi.obs_ts_gid);
  ctx.jobs.launch_inference(*ctx.dao, ctx.active_project.id, std::move(job));
}

}  // namespace

void run_sbi_workspace_primary(app::AppContext& ctx) {
  switch (ctx.sbi_ui.subtab) {
    case 0: run_stage1_mc(ctx); break;
    case 1: run_stage2_train(ctx); break;
    case 2: run_stage3_cal(ctx); break;
    default: run_stage4_infer(ctx); break;
  }
}

void render_sbi_workspace(app::AppContext& ctx) {
  const auto& pal = ui::active_palette();
  auto& sbi = ctx.sbi_ui;

  if (ImGui::Begin("SBI / CDE INFERENCE COCKPIT [F4]")) {
    ui::draw_section_banner("SBI/CDE", "Amortized Posterior Neural Density Estimation Cockpit");

    const char* stages[4] = {
        "1: PRIOR + MC BANK", "2: TRAIN CDE", "3: SBC CALIBRATION", "4: INFER + SUBSPACE"};
    for (int i = 0; i < 4; ++i) {
      if (i > 0) ImGui::SameLine();
      const bool active = (sbi.subtab == i);
      if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.35f));
      if (ImGui::Button(stages[i])) sbi.subtab = i;
      if (active) ImGui::PopStyleColor();
    }
    ImGui::Separator();

    // ------------------------- STAGE 1 -------------------------
    if (sbi.subtab == 0) {
      if (ctx.accept_gid_slot("MosaicNetwork", {"MosaicNetwork"}, sbi.mosaic_gid)) {
        if (auto m = ctx.dao->load_mosaic(sbi.mosaic_gid)) ctx.editing_mosaic = *m;
      }
      if (ctx.editing_mosaic) {
        const auto avail = ctx.editing_mosaic->available_sweep_params();
        static int pin_sel = 0;
        pin_sel = std::clamp(pin_sel, 0, std::max(0, static_cast<int>(avail.size()) - 1));
        if (!avail.empty()) {
          ImGui::SetNextItemWidth(240.0f);
          if (ImGui::BeginCombo("##prior_add", avail[static_cast<size_t>(pin_sel)].key.c_str())) {
            for (size_t i = 0; i < avail.size(); ++i) {
              if (ImGui::Selectable(avail[i].key.c_str(), static_cast<int>(i) == pin_sel))
                pin_sel = static_cast<int>(i);
            }
            ImGui::EndCombo();
          }
          ImGui::SameLine();
          if (ImGui::Button("+ PIN TO PRIOR")) ctx.pin_to_prior(avail[static_cast<size_t>(pin_sel)]);
        }
      }

      ImGui::SetNextItemWidth(110.0f);
      ImGui::InputScalar("n_sims", ImGuiDataType_S64, &sbi.n_sims);
      sbi.n_sims = std::clamp<int64_t>(sbi.n_sims, 8, 1000000);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(100.0f);
      ImGui::InputDouble("Burn-In (ms)", &sbi.burn_in_ms, 25.0, 100.0, "%.0f");
      sbi.burn_in_ms = std::max(0.0, sbi.burn_in_ms);
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      if (ImGui::Button("RUN MONTE CARLO BANK [F5]")) run_stage1_mc(ctx);
      ImGui::PopStyleColor();
      if (ctx.editing_mosaic && ctx.active_conn) {
        const double mon_p = ctx.editing_mosaic->monitors.empty()
            ? 10.0 : ctx.editing_mosaic->monitors[0].period;
        const auto est = core::estimate_workload(
            ctx.active_conn->number_of_regions,
            ctx.editing_mosaic->simulation_length_ms, mon_p,
            std::max<int64_t>(1, sbi.n_sims), ctx.resource_monitor.snapshot());
        ImGui::SameLine();
        ImGui::TextColored(
            (est.ram_warning || est.disk_warning) ? pal.warn : pal.text_dim,
            "Est RAM: %s | Est Disk: %s",
            core::format_bytes(est.est_working_ram_bytes).c_str(),
            core::format_bytes(est.est_output_disk_bytes).c_str());
      }

      ImGui::Text("Features:"); ImGui::SameLine();
      ImGui::Checkbox("mean", &sbi.feat_mean); ImGui::SameLine();
      ImGui::Checkbox("std", &sbi.feat_std); ImGui::SameLine();
      ImGui::Checkbox("rms", &sbi.feat_rms); ImGui::SameLine();
      ImGui::Checkbox("avg_power", &sbi.feat_avg_power); ImGui::SameLine();
      ImGui::Checkbox("kurtosis", &sbi.feat_kurtosis); ImGui::SameLine();
      ImGui::Checkbox("fc", &sbi.feat_fc_summary); ImGui::SameLine();
      ImGui::Checkbox("fcd", &sbi.feat_fcd_summary); ImGui::SameLine();
      ImGui::Checkbox("kuramoto", &sbi.feat_kuramoto);

      const char* p_kinds[5] = {"BoxUniform", "Normal", "TruncNormal", "LogNormal", "Gamma"};
      if (ImGui::BeginTable("prior_tbl", 6, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                            ImVec2(0, -80.0f))) {
        ImGui::TableSetupColumn("Param", ImGuiTableColumnFlags_WidthFixed, 160.0f);
        ImGui::TableSetupColumn("Distribution", ImGuiTableColumnFlags_WidthFixed, 115.0f);
        ImGui::TableSetupColumn("p0 (lo/mu/k)", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("p1 (hi/sd/th)", ImGuiTableColumnFlags_WidthFixed, 90.0f);
        ImGui::TableSetupColumn("Bounds [p2, p3]", ImGuiTableColumnFlags_WidthFixed, 170.0f);
        ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < sbi.prior_pins.size(); ++i) {
          auto& pin = sbi.prior_pins[i];
          ImGui::PushID(static_cast<int>(i));
          ImGui::TableNextRow();
          ImGui::TableSetColumnIndex(0); ImGui::TextColored(pal.accent, "%s", pin.target.key.c_str());
          ImGui::TableSetColumnIndex(1); ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::Combo("##dist", &pin.kind_idx, p_kinds, 5)) {
            reset_prior_defaults_for_kind(pin);
          }
          ImGui::TableSetColumnIndex(2); ImGui::SetNextItemWidth(-1.0f); ImGui::InputDouble("##p0", &pin.p0, 0.05, 0.2, "%.3g");
          ImGui::TableSetColumnIndex(3); ImGui::SetNextItemWidth(-1.0f); ImGui::InputDouble("##p1", &pin.p1, 0.05, 0.2, "%.3g");
          ImGui::TableSetColumnIndex(4);
          if (pin.kind_idx == 2) {
            ImGui::SetNextItemWidth(76.0f); ImGui::InputDouble("##p2", &pin.p2, 0.05, 0.2, "%.3g");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(76.0f); ImGui::InputDouble("##p3", &pin.p3, 0.05, 0.2, "%.3g");
          } else {
            ImGui::TextDisabled("-");
          }
          ImGui::TableSetColumnIndex(5);
          if (ImGui::SmallButton("DEL")) {
            sbi.prior_pins.erase(sbi.prior_pins.begin() + static_cast<long>(i));
            ImGui::PopID();
            break;
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }
      const auto snap = ctx.jobs.live_snapshot();
      if (snap.sim_attempted > 0) {
        ImGui::TextColored(pal.accent, "MC Counter: %lld valid / %lld attempted",
                           static_cast<long long>(snap.sim_valid),
                           static_cast<long long>(snap.sim_attempted));
      } else if (ctx.active_bank) {
        ImGui::TextColored(pal.accent, "Active SimulationBank: %s (%lld valid, D=%lld, F=%lld)",
                           ctx.active_bank->title.c_str(),
                           static_cast<long long>(ctx.active_bank->n_valid),
                           static_cast<long long>(ctx.active_bank->param_dim),
                           static_cast<long long>(ctx.active_bank->feature_dim));
      }
    }

    // ------------------------- STAGE 2 -------------------------
    else if (sbi.subtab == 1) {
      if (ctx.accept_gid_slot("SimulationBank", {"SimulationBank"}, sbi.bank_gid)) {
        if (auto b = ctx.dao->load_simulation_bank(sbi.bank_gid)) ctx.active_bank = *b;
      }
      const char* ests[4] = {"MDN", "MAF", "NSF (Neural Spline Flow)", "AttnMAF"};
      ImGui::SetNextItemWidth(200.0f); ImGui::Combo("Estimator", &sbi.est_kind_idx, ests, 4);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Hidden", &sbi.hidden_w);
      sbi.hidden_w = std::clamp(sbi.hidden_w, 4, 1024);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Blocks", &sbi.n_blocks);
      sbi.n_blocks = std::clamp(sbi.n_blocks, 1, 32);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Ensemble", &sbi.ensemble_size);
      sbi.ensemble_size = std::clamp(sbi.ensemble_size, 1, 16);
      ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Epochs", &sbi.n_epochs);
      sbi.n_epochs = std::clamp(sbi.n_epochs, 5, 5000);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(100.0f); ImGui::InputFloat("LR", &sbi.lr, 1e-4f, 1e-3f, "%.1e");
      sbi.lr = std::clamp(sbi.lr, 1e-6f, 1.0f);
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      if (ImGui::Button("TRAIN AMORTIZED POSTERIOR [F5]")) run_stage2_train(ctx);
      ImGui::PopStyleColor();

      if (ctx.active_posterior && !ctx.active_posterior->loss_history.empty()) {
        const auto& ap = *ctx.active_posterior;
        ImGui::TextColored(pal.accent, "Trained %s (ensemble=%lld, blob=%zu KB)",
                           ap.estimator_kind.c_str(),
                           static_cast<long long>(ap.ensemble_size),
                           ap.tvbn_blob.size() / 1024);
        const float h = std::max(180.0f, ImGui::GetContentRegionAvail().y - 10.0f);
        if (ImPlot::BeginPlot("CDE Training / Validation Loss", ImVec2(-1.0f, h))) {
          ImPlot::SetupAxes("Epoch", "Negative Log-Likelihood");
          ImPlot::PlotLine("Train NLL", ap.loss_history.data(), static_cast<int>(ap.loss_history.size()),
                           1.0, 1.0,
                           ImPlotSpec(ImPlotProp_LineColor, pal.accent, ImPlotProp_LineWeight, 2.0f));
          if (!ap.val_loss_history.empty()) {
            ImPlot::PlotLine("Val NLL", ap.val_loss_history.data(),
                             static_cast<int>(ap.val_loss_history.size()),
                             1.0, 1.0,
                             ImPlotSpec(ImPlotProp_LineColor, pal.secondary, ImPlotProp_LineWeight, 2.0f));
          }
          ImPlot::EndPlot();
        }
      } else {
        ImGui::TextDisabled("Drop a SimulationBank and click TRAIN AMORTIZED POSTERIOR.");
      }
    }

    // ------------------------- STAGE 3 -------------------------
    else if (sbi.subtab == 2) {
      if (ctx.accept_gid_slot("AmortizedPosterior", {"AmortizedPosterior"}, sbi.post_gid)) {
        if (auto p = ctx.dao->load_posterior(sbi.post_gid)) ctx.active_posterior = *p;
      }
      if (ctx.accept_gid_slot("Calibration Bank", {"SimulationBank"}, sbi.cal_bank_gid)) {
        if (auto b = ctx.dao->load_simulation_bank(sbi.cal_bank_gid)) ctx.active_bank = *b;
      }
      ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("n_cal", &sbi.n_cal);
      sbi.n_cal = std::clamp(sbi.n_cal, 4, 10000);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(100.0f); ImGui::InputInt("samples/trial", &sbi.n_post_samples);
      sbi.n_post_samples = std::clamp(sbi.n_post_samples, 10, 50000);
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      if (ImGui::Button("RUN SBC & HPD CALIBRATION [F5]")) run_stage3_cal(ctx);
      ImGui::PopStyleColor();

      if (ctx.active_calibration) {
        const auto& cal = *ctx.active_calibration;
        const int D = static_cast<int>(cal.param_dim);
        const int L = static_cast<int>(cal.coverage_levels.size());
        const float h = std::max(200.0f, ImGui::GetContentRegionAvail().y - 10.0f);
        const float w3 = std::max(180.0f, (ImGui::GetContentRegionAvail().x - 20.0f) / 3.0f);

        // 1. Expected Central & HPD Coverage
        if (L > 0 && ImPlot::BeginPlot("Expected Coverage", ImVec2(w3, h))) {
          ImPlot::SetupAxes("Nominal Level", "Empirical Coverage");
          ImPlot::SetupAxesLimits(0.0, 1.0, 0.0, 1.0, ImPlotCond_Once);
          const double diag[2] = {0.0, 1.0};
          ImPlot::PlotLine("Ideal (y=x)", diag, diag, 2,
                           ImPlotSpec(ImPlotProp_LineColor, pal.text_dim));
          if (cal.hpd_coverage.size() == static_cast<size_t>(L)) {
            ImPlot::PlotLine("Joint HPD", cal.coverage_levels.data(), cal.hpd_coverage.data(), L,
                             ImPlotSpec(ImPlotProp_LineColor, pal.secondary, ImPlotProp_LineWeight, 2.0f,
                                        ImPlotProp_Marker, ImPlotMarker_Circle));
          }
          if (D > 0 && cal.central_coverage.size() == static_cast<size_t>(L * D)) {
            std::vector<double> c0(static_cast<size_t>(L));
            for (int l = 0; l < L; ++l) c0[static_cast<size_t>(l)] = cal.central_coverage[static_cast<size_t>(l * D)];
            ImPlot::PlotLine("Central (d=0)", cal.coverage_levels.data(), c0.data(), L,
                             ImPlotSpec(ImPlotProp_LineColor, pal.accent, ImPlotProp_LineWeight, 2.0f));
          }
          ImPlot::EndPlot();
        }
        ImGui::SameLine();

        // 2. SBC Rank Histogram (dim 0)
        if (D > 0 && cal.n_calibration > 0 &&
            cal.sbc_ranks.size() >= static_cast<size_t>(cal.n_calibration) * static_cast<size_t>(D) &&
            ImPlot::BeginPlot("SBC Ranks (dim 0)", ImVec2(w3, h))) {
          ImPlot::SetupAxes("Posterior Rank", "Count");
          std::vector<double> ranks_d0(static_cast<size_t>(cal.n_calibration));
          for (int64_t i = 0; i < cal.n_calibration; ++i) {
            ranks_d0[static_cast<size_t>(i)] = static_cast<double>(cal.sbc_ranks[static_cast<size_t>(i * D)]);
          }
          ImPlot::PlotHistogram("SBC", ranks_d0.data(), static_cast<int>(cal.n_calibration), 10, 1.0,
                                ImPlotRange(0.0, static_cast<double>(cal.n_posterior_samples)),
                                ImPlotSpec(ImPlotProp_FillColor, pal.accent));
          ImPlot::EndPlot();
        }
        ImGui::SameLine();

        // 3. Shrinkage vs Z-score
        if (!cal.shrinkage.empty() && !cal.zscore.empty() &&
            ImPlot::BeginPlot("Shrinkage vs Z-Score", ImVec2(w3, h))) {
          ImPlot::SetupAxes("Z-Score", "Posterior Shrinkage");
          const int pts = static_cast<int>(std::min(cal.shrinkage.size(), cal.zscore.size()));
          ImPlot::PlotScatter("Trials", cal.zscore.data(), cal.shrinkage.data(), pts,
                              ImPlotSpec(ImPlotProp_Marker, ImPlotMarker_Circle,
                                         ImPlotProp_MarkerFillColor, pal.secondary));
          ImPlot::EndPlot();
        }
      } else {
        ImGui::TextDisabled("Drop AmortizedPosterior + Bank and click RUN SBC & HPD CALIBRATION.");
      }
    }

    // ------------------------- STAGE 4 -------------------------
    else {
      if (ctx.accept_gid_slot("AmortizedPosterior", {"AmortizedPosterior"}, sbi.post_gid)) {
        if (auto p = ctx.dao->load_posterior(sbi.post_gid)) ctx.active_posterior = *p;
      }
      if (ctx.accept_gid_slot("Observed TimeSeries", {"TimeSeries"}, sbi.obs_ts_gid)) {
        if (auto ts = ctx.dao->load_timeseries(sbi.obs_ts_gid)) {
          ctx.active_ts = *ts;
          std::vector<std::string> fnames = {"mean", "std", "rms", "average_power"};
          double burn = sbi.burn_in_ms;
          if (ctx.active_posterior && !ctx.active_posterior->feature_config_json.empty()) {
            json fj = json::parse(ctx.active_posterior->feature_config_json, nullptr, false);
            if (fj.is_object()) {
              if (fj.contains("feature_names") && fj["feature_names"].is_array()) {
                fnames = fj["feature_names"].get<std::vector<std::string>>();
              }
              burn = fj.value("burn_in_ms", burn);
            }
          }
          std::optional<ConnectivityData> ts_conn;
          const ConnectivityData* conn_ptr = ctx.active_conn ? &(*ctx.active_conn) : nullptr;
          if (!ts->connectivity_gid.is_null()) {
            ts_conn = ctx.dao->load_connectivity(ts->connectivity_gid.str());
            if (ts_conn) conn_ptr = &(*ts_conn);
          }
          std::string ferr;
          sbi.obs_x = app::extract_ts_summary_features(*ts, fnames, burn, conn_ptr, &ferr);
          sbi.ground_truth_theta.clear();
          if (sbi.obs_x.empty() && !ferr.empty()) {
            ctx.toast("Feature extraction failed: " + ferr);
          } else {
            ctx.toast("Extracted " + std::to_string(sbi.obs_x.size()) + " summary features from TimeSeries.");
          }
        }
      }

      ImGui::SetNextItemWidth(100.0f); ImGui::InputInt("Posterior Draws", &sbi.inf_samples);
      sbi.inf_samples = std::clamp(sbi.inf_samples, 50, 100000);
      ImGui::SameLine();
      if (ImGui::Button("SYNTHESIZE TEST OBS & INFER") && ctx.active_bank && ctx.active_bank->n_valid > 0) {
        const int row = static_cast<int>(ctx.active_bank->n_valid - 1);
        const int D = static_cast<int>(ctx.active_bank->param_dim);
        const int F = static_cast<int>(ctx.active_bank->feature_dim);
        sbi.obs_x.resize(static_cast<size_t>(F));
        sbi.ground_truth_theta.resize(static_cast<size_t>(D));
        for (int f = 0; f < F; ++f) sbi.obs_x[static_cast<size_t>(f)] = ctx.active_bank->features[static_cast<size_t>(row * F + f)];
        for (int d = 0; d < D; ++d) sbi.ground_truth_theta[static_cast<size_t>(d)] = ctx.active_bank->theta[static_cast<size_t>(row * D + d)];
        run_stage4_infer(ctx);
      }
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      if (ImGui::Button("SAMPLE POSTERIOR [F5]")) run_stage4_infer(ctx);
      ImGui::PopStyleColor();

      const auto cohort_ts = ctx.resolve_cohort_timeseries_gids();
      ImGui::SameLine();
      char cbtn[96];
      std::snprintf(cbtn, sizeof(cbtn), "BATCH INFER COHORT (%zu TS)", cohort_ts.size());
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.25f));
      if (ImGui::Button(cbtn) && !cohort_ts.empty()) {
        if (!ctx.active_posterior && !sbi.post_gid.empty()) {
          ctx.active_posterior = ctx.dao->load_posterior(sbi.post_gid);
        }
        if (ctx.active_posterior) {
          ctx.jobs.launch_cohort_inference(
              *ctx.dao, ctx.active_project.id, *ctx.active_posterior, cohort_ts,
              sbi.inf_samples, sbi.burn_in_ms,
              ctx.active_conn ? &(*ctx.active_conn) : nullptr);
        } else {
          ctx.toast("Assign or train an AmortizedPosterior first.");
        }
      }
      ImGui::PopStyleColor();

      std::vector<dao::DataTypeRecord> pr_recs;
      for (const auto& r : ctx.project_records) {
        if (r.type.find("PosteriorResult") != std::string::npos) pr_recs.push_back(r);
      }
      static int stage4_view = 0;  // 0=Single Corner Plot, 1=Cohort Forest Plot
      if (pr_recs.size() >= 2) {
        ImGui::SameLine();
        if (ImGui::SmallButton(stage4_view == 0 ? "VIEW: COHORT FOREST PLOT" : "VIEW: SINGLE CORNER PLOT")) {
          stage4_view = (stage4_view == 0) ? 1 : 0;
        }
      } else {
        stage4_view = 0;
      }

      if (stage4_view == 1 && pr_recs.size() >= 2) {
        auto& forest_cache = ctx.forest_cache;
        static int forest_dim = 0;
        if (forest_cache.size() > 128) forest_cache.clear();

        struct ForestEntry {
          std::string gid;
          std::string label;
          std::string tag;
          const PosteriorResultData* pr = nullptr;
        };
        std::vector<ForestEntry> entries;
        for (const auto& rec : pr_recs) {
          auto it = forest_cache.find(rec.gid);
          if (it == forest_cache.end()) {
            if (auto loaded = ctx.dao->load_posterior_result(rec.gid)) {
              it = forest_cache.emplace(rec.gid, std::move(*loaded)).first;
            }
          }
          if (it != forest_cache.end() && it->second.param_dim > 0) {
            std::string lbl = (!rec.subject.empty() && rec.subject != "John Doe")
                ? rec.subject : rec.title;
            entries.push_back({rec.gid, lbl, rec.user_tags[0], &it->second});
          }
        }

        if (!entries.empty()) {
          const int max_d = static_cast<int>(entries[0].pr->param_dim);
          forest_dim = std::clamp(forest_dim, 0, std::max(0, max_d - 1));
          const std::string p_name =
              (forest_dim < static_cast<int>(entries[0].pr->param_names.size()))
                  ? entries[0].pr->param_names[static_cast<size_t>(forest_dim)]
                  : ("theta_" + std::to_string(forest_dim));
          ImGui::SetNextItemWidth(160.0f);
          if (ImGui::BeginCombo("Forest Parameter", p_name.c_str())) {
            for (int d = 0; d < max_d; ++d) {
              const std::string nm =
                  (d < static_cast<int>(entries[0].pr->param_names.size()))
                      ? entries[0].pr->param_names[static_cast<size_t>(d)]
                      : ("theta_" + std::to_string(d));
              if (ImGui::Selectable(nm.c_str(), d == forest_dim)) forest_dim = d;
            }
            ImGui::EndCombo();
          }

          const int cnt = static_cast<int>(entries.size());
          std::vector<double> xs(static_cast<size_t>(cnt)), ys(static_cast<size_t>(cnt));
          std::vector<double> neg(static_cast<size_t>(cnt)), pos(static_cast<size_t>(cnt));
          std::vector<const char*> tick_lbls(static_cast<size_t>(cnt));
          for (int i = 0; i < cnt; ++i) {
            const auto* pr = entries[static_cast<size_t>(i)].pr;
            const size_t d = static_cast<size_t>(std::min<int64_t>(forest_dim, pr->param_dim - 1));
            xs[static_cast<size_t>(i)] = static_cast<double>(i);
            const double mu = (d < pr->posterior_mean.size()) ? pr->posterior_mean[d] : 0.0;
            const double q05 = (d < pr->posterior_q05.size()) ? pr->posterior_q05[d] : mu;
            const double q95 = (d < pr->posterior_q95.size()) ? pr->posterior_q95[d] : mu;
            ys[static_cast<size_t>(i)] = mu;
            neg[static_cast<size_t>(i)] = std::max(0.0, mu - q05);
            pos[static_cast<size_t>(i)] = std::max(0.0, q95 - mu);
            tick_lbls[static_cast<size_t>(i)] = entries[static_cast<size_t>(i)].label.c_str();
          }

          const float avail_w = ImGui::GetContentRegionAvail().x;
          const float avail_h = std::max(220.0f, ImGui::GetContentRegionAvail().y - 8.0f);
          if (ImPlot::BeginPlot(("COHORT FOREST PLOT // " + p_name).c_str(),
                                ImVec2(avail_w * 0.56f, avail_h))) {
            ImPlot::SetupAxes("Subject", p_name.c_str(), ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
            ImPlot::SetupAxisTicks(ImAxis_X1, xs.data(), cnt, tick_lbls.data());
            ImPlot::PlotErrorBars("90% CI", xs.data(), ys.data(), neg.data(), pos.data(), cnt,
                                  ImPlotSpec(ImPlotProp_LineColor, pal.secondary, ImPlotProp_LineWeight, 2.0f));
            ImPlot::PlotScatter("Mean", xs.data(), ys.data(), cnt,
                                ImPlotSpec(ImPlotProp_Marker, ImPlotMarker_Circle,
                                           ImPlotProp_MarkerSize, 6.0f,
                                           ImPlotProp_MarkerFillColor, pal.accent));
            ImPlot::EndPlot();
          }
          ImGui::SameLine();
          if (ImGui::BeginTable("forest_tbl", 5,
                                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                                ImVec2(0, avail_h))) {
            ImGui::TableSetupColumn("Subject");
            ImGui::TableSetupColumn("Tag");
            ImGui::TableSetupColumn("MAP");
            ImGui::TableSetupColumn("Mean+-Std");
            ImGui::TableSetupColumn("[q05, q95]");
            ImGui::TableHeadersRow();
            for (const auto& e : entries) {
              const size_t d = static_cast<size_t>(std::min<int64_t>(forest_dim, e.pr->param_dim - 1));
              ImGui::PushID(e.gid.c_str());
              ImGui::TableNextRow();
              ImGui::TableSetColumnIndex(0);
              if (ImGui::Selectable(e.label.c_str(), e.gid == ctx.selected_gid)) {
                ctx.select_and_load_gid(e.gid);
              }
              ImGui::TableSetColumnIndex(1); ImGui::TextColored(pal.secondary, "%s", e.tag.c_str());
              const double map_v = (d < e.pr->map_estimate.size()) ? e.pr->map_estimate[d] : 0.0;
              const double mean_v = (d < e.pr->posterior_mean.size()) ? e.pr->posterior_mean[d] : 0.0;
              const double std_v = (d < e.pr->posterior_std.size()) ? e.pr->posterior_std[d] : 0.0;
              const double q05_v = (d < e.pr->posterior_q05.size()) ? e.pr->posterior_q05[d] : mean_v;
              const double q95_v = (d < e.pr->posterior_q95.size()) ? e.pr->posterior_q95[d] : mean_v;
              ImGui::TableSetColumnIndex(2); ImGui::Text("%.3g", map_v);
              ImGui::TableSetColumnIndex(3); ImGui::Text("%.3g+-%.2g", mean_v, std_v);
              ImGui::TableSetColumnIndex(4); ImGui::Text("[%.3g, %.3g]", q05_v, q95_v);
              ImGui::PopID();
            }
            ImGui::EndTable();
          }
        }
      } else if (ctx.active_posterior_result) {
        const auto& res = *ctx.active_posterior_result;
        const int D = static_cast<int>(std::min<int64_t>(5, std::max<int64_t>(0, res.param_dim)));
        const int64_t avail_n = (res.param_dim > 0)
            ? static_cast<int64_t>(res.samples.size() / static_cast<size_t>(res.param_dim))
            : 0;
        const int N = static_cast<int>(std::min<int64_t>(std::max<int64_t>(0, res.n_samples), avail_n));

        const float avail_w = ImGui::GetContentRegionAvail().x;
        const float avail_h = std::max(220.0f, ImGui::GetContentRegionAvail().y - 8.0f);

        // Left: Corner Pair-Plot (DxD)
        if (D >= 1 && N >= 1 && ImPlot::BeginSubplots("Posterior Corner Plot", D, D,
                                                      ImVec2(avail_w * 0.56f, avail_h),
                                                      ImPlotSubplotFlags_NoLegend)) {
          for (int row = 0; row < D; ++row) {
            for (int col = 0; col < D; ++col) {
              if (col > row) {
                // Upper triangle placeholder empty plot
                if (ImPlot::BeginPlot("##empty", ImVec2(), ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs)) {
                  ImPlot::EndPlot();
                }
                continue;
              }
              std::vector<double> xc(static_cast<size_t>(N)), yr(static_cast<size_t>(N));
              for (int i = 0; i < N; ++i) {
                xc[static_cast<size_t>(i)] = res.samples[static_cast<size_t>(i * res.param_dim + col)];
                yr[static_cast<size_t>(i)] = res.samples[static_cast<size_t>(i * res.param_dim + row)];
              }
              const std::string lbl = (col < static_cast<int>(res.param_names.size()))
                  ? res.param_names[static_cast<size_t>(col)] : ("p" + std::to_string(col));
              if (row == col) {
                if (ImPlot::BeginPlot(lbl.c_str())) {
                  ImPlot::PlotHistogram(lbl.c_str(), xc.data(), N, 18, 1.0, ImPlotRange(),
                                        ImPlotSpec(ImPlotProp_FillColor, pal.accent,
                                                   ImPlotProp_Flags, ImPlotHistogramFlags_Density));
                  if (col < static_cast<int>(res.map_estimate.size())) {
                    double mx = res.map_estimate[static_cast<size_t>(col)];
                    ImPlot::PlotInfLines("MAP", &mx, 1, ImPlotSpec(ImPlotProp_LineColor, pal.secondary, ImPlotProp_LineWeight, 2.0f));
                  }
                  if (col < static_cast<int>(res.ground_truth_theta.size())) {
                    double gx = res.ground_truth_theta[static_cast<size_t>(col)];
                    ImPlot::PlotInfLines("GT", &gx, 1, ImPlotSpec(ImPlotProp_LineColor, pal.warn, ImPlotProp_LineWeight, 2.0f));
                  }
                  ImPlot::EndPlot();
                }
              } else {
                if (ImPlot::BeginPlot("")) {
                  ImPlot::PlotHistogram2D("2D", xc.data(), yr.data(), N, 18, 18);
                  if (col < static_cast<int>(res.ground_truth_theta.size()) &&
                      row < static_cast<int>(res.ground_truth_theta.size())) {
                    double gx = res.ground_truth_theta[static_cast<size_t>(col)];
                    double gy = res.ground_truth_theta[static_cast<size_t>(row)];
                    ImPlot::PlotScatter("GT", &gx, &gy, 1,
                                        ImPlotSpec(ImPlotProp_Marker, ImPlotMarker_Cross,
                                                   ImPlotProp_MarkerSize, 7.0f,
                                                   ImPlotProp_MarkerLineColor, pal.warn));
                  }
                  ImPlot::EndPlot();
                }
              }
            }
          }
          ImPlot::EndSubplots();
        }

        ImGui::SameLine();
        ImGui::BeginChild("##sbi_right", ImVec2(0, avail_h), ImGuiChildFlags_Borders);
        ImGui::TextColored(pal.secondary, "CREDIBLE INTERVAL SUMMARY (90%% CI)");
        if (ImGui::BeginTable("ci_tbl", 5, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
          ImGui::TableSetupColumn("Param");
          ImGui::TableSetupColumn("MAP");
          ImGui::TableSetupColumn("Mean+-Std");
          ImGui::TableSetupColumn("[q05, q95]");
          ImGui::TableSetupColumn("Truth");
          ImGui::TableHeadersRow();
          for (int d = 0; d < static_cast<int>(res.param_dim); ++d) {
            const size_t du = static_cast<size_t>(d);
            const double map_v = (du < res.map_estimate.size()) ? res.map_estimate[du] : 0.0;
            const double mean_v = (du < res.posterior_mean.size()) ? res.posterior_mean[du] : 0.0;
            const double std_v = (du < res.posterior_std.size()) ? res.posterior_std[du] : 0.0;
            const double q05_v = (du < res.posterior_q05.size()) ? res.posterior_q05[du] : mean_v;
            const double q95_v = (du < res.posterior_q95.size()) ? res.posterior_q95[du] : mean_v;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(du < res.param_names.size() ? res.param_names[du].c_str() : "theta");
            ImGui::TableSetColumnIndex(1); ImGui::Text("%.3g", map_v);
            ImGui::TableSetColumnIndex(2); ImGui::Text("%.3g+-%.2g", mean_v, std_v);
            ImGui::TableSetColumnIndex(3); ImGui::Text("[%.3g, %.3g]", q05_v, q95_v);
            ImGui::TableSetColumnIndex(4);
            if (du < res.ground_truth_theta.size())
              ImGui::TextColored(pal.warn, "%.3g", res.ground_truth_theta[du]);
            else
              ImGui::TextDisabled("-");
          }
          ImGui::EndTable();
        }
        ImGui::Spacing();
        if (!res.active_eigenvalues.empty() && ImPlot::BeginPlot("Active Subspace Eigenvalues", ImVec2(-1.0f, -1.0f))) {
          ImPlot::SetupAxes("Mode", "Eigenvalue");
          ImPlot::PlotBars("lambda", res.active_eigenvalues.data(),
                           static_cast<int>(res.active_eigenvalues.size()), 0.65, 1.0,
                           ImPlotSpec(ImPlotProp_FillColor, pal.secondary));
          ImPlot::EndPlot();
        }
        ImGui::EndChild();
      } else {
        ImGui::TextDisabled("Select AmortizedPosterior + Bank/TimeSeries and click SYNTHESIZE or SAMPLE POSTERIOR.");
      }
    }
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
