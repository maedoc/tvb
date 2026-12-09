// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../ui/theme.hpp"

namespace tvb_gui {
namespace workspaces {

namespace {

const char* monitor_kind_label(tvb::ir::MonitorKind k) {
  using MK = tvb::ir::MonitorKind;
  switch (k) {
    case MK::Raw: return "Raw";
    case MK::SubSample: return "SubSample";
    case MK::TemporalAverage: return "TemporalAvg";
    case MK::GlobalAverage: return "GlobalAvg";
    case MK::SpatialAverage: return "SpatialAvg";
    case MK::AfferentCoupling: return "AfferentCpl";
    case MK::AfferentCouplingTemporalAverage: return "AfferentTAvg";
    case MK::Projection: return "Projection";
    case MK::EEG: return "EEG";
    case MK::MEG: return "MEG";
    case MK::iEEG: return "iEEG";
    case MK::Bold: return "BOLD";
    case MK::BoldRegionROI: return "BOLD_ROI";
    case MK::BalloonWindkessel: return "BOLD(BW)";
  }
  return "Monitor";
}

}  // namespace

void run_mosaic_workspace_primary(app::AppContext& ctx) {
  if (!ctx.editing_mosaic || !ctx.active_conn) {
    ctx.toast("Assign Connectivity + Mosaic before running simulation.");
    return;
  }
  const ConnectivityData* cptr = &(*ctx.active_conn);
  if (!ctx.editing_mosaic->connectivity_gid.is_null() &&
      ctx.editing_mosaic->connectivity_gid != ctx.active_conn->gid) {
    if (auto c = ctx.dao->load_connectivity(ctx.editing_mosaic->connectivity_gid.str())) {
      ctx.active_conn = *c;
      cptr = &(*ctx.active_conn);
    }
  }
  std::string err;
  if (!ctx.editing_mosaic->validate(&err) ||
      !ctx.editing_mosaic->validate_partition(cptr->number_of_regions, &err)) {
    ctx.toast("Mosaic validation failed: " + err);
    return;
  }
  ctx.jobs.launch_single_simulation(
      *ctx.dao, ctx.active_project.id, *ctx.editing_mosaic, *cptr,
      ctx.active_surf ? &(*ctx.active_surf) : nullptr,
      ctx.active_rm ? &(*ctx.active_rm) : nullptr,
      ctx.active_proj ? &(*ctx.active_proj) : nullptr,
      ctx.active_sensors ? &(*ctx.active_sensors) : nullptr,
      {ctx.editing_mosaic->gid.str(), cptr->gid.str()});
}

void render_mosaic_workspace(app::AppContext& ctx) {
  const auto& pal = ui::active_palette();
  if (ImGui::Begin("MOSAIC BUILDER & SIMULATOR [F2]")) {
    ui::draw_section_banner("MOSAIC", "Heterogeneous Multi-Rate Subnetwork & Simulator Workbench");

    std::string conn_gid_s = ctx.active_conn ? ctx.active_conn->gid.str() : "";
    if (ctx.accept_gid_slot("Connectivity", {"Connectivity"}, conn_gid_s)) {
      if (auto c = ctx.dao->load_connectivity(conn_gid_s)) {
        ctx.active_conn = *c;
        if (!ctx.editing_mosaic || ctx.editing_mosaic->connectivity_gid != c->gid) {
          ctx.editing_mosaic = MosaicConfigData::make_default_for_connectivity(*c);
        }
      }
    }

    if (!ctx.active_conn) {
      ImGui::TextDisabled("Select or drop a Connectivity datatype (F1 -> Generate Kit or Starter Pack).");
      ImGui::End();
      return;
    }
    if (!ctx.editing_mosaic) {
      ctx.editing_mosaic = MosaicConfigData::make_default_for_connectivity(*ctx.active_conn);
    }

    auto& mos = *ctx.editing_mosaic;
    const int64_t N = ctx.active_conn->number_of_regions;

    // Action Bar
    if (ImGui::Button("SAVE MOSAIC.H5")) {
      std::string err;
      if (mos.validate(&err) && mos.validate_partition(N, &err)) {
        mos.gid = Uuid::generate();
        if (ctx.dao->store_mosaic(ctx.active_project.id, mos, &(*ctx.active_conn), 0,
                                  {ctx.active_conn->gid.str()}, &err)) {
          ctx.refresh_project_state();
          ctx.toast("Saved MosaicNetwork: " + mos.title);
        } else {
          ctx.toast("Failed saving MosaicNetwork: " + err);
        }
      } else {
        ctx.toast("Invalid Mosaic: " + err);
      }
    }
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
    const char* sim_btn = ctx.jobs.is_busy() ? "+ QUEUE SIMULATION [F5]" : "RUN SIMULATION [F5]";
    if (ImGui::Button(sim_btn)) run_mosaic_workspace_primary(ctx);
    ImGui::PopStyleColor();
    ImGui::SameLine();
    if (ImGui::Button("SPLIT LH / RH SUBNETWORKS")) {
      mos.subnets.clear();
      SubnetworkConfig lh, rh;
      lh.name = "LH_Cortex"; rh.name = "RH_Cortex";
      lh.dt = 0.5; rh.dt = 1.0;
      lh.apply_model_defaults("Generic2dOscillator");
      rh.apply_model_defaults("Generic2dOscillator");
      for (int64_t r = 0; r < N; ++r) {
        if (static_cast<size_t>(r) < ctx.active_conn->hemispheres.size() &&
            ctx.active_conn->hemispheres[static_cast<size_t>(r)] != 0) {
          rh.node_indices.push_back(static_cast<int32_t>(r));
        } else {
          lh.node_indices.push_back(static_cast<int32_t>(r));
        }
      }
      if (!lh.node_indices.empty()) mos.subnets.push_back(std::move(lh));
      if (!rh.node_indices.empty()) mos.subnets.push_back(std::move(rh));
      if (mos.subnets.size() == 2) {
        InterProjectionConfig p01{"LH->RH", 0, 1, 0, 0, tvb::ir::CouplingKind::Linear, 0.12, 0.0, 1.0};
        InterProjectionConfig p10{"RH->LH", 1, 0, 0, 0, tvb::ir::CouplingKind::Linear, 0.12, 0.0, 1.0};
        mos.inter_projections = {p01, p10};
      }
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(110.0f);
    ImGui::InputDouble("Length (ms)", &mos.simulation_length_ms, 100.0, 500.0, "%.0f");
    mos.simulation_length_ms = std::max(1.0, mos.simulation_length_ms);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f);
    ImGui::InputDouble("Speed", &mos.conduction_speed, 0.5, 2.0, "%.2f");
    mos.conduction_speed = std::max(0.05, mos.conduction_speed);

    double master_dt = 1e9;
    for (const auto& sn : mos.subnets) master_dt = std::min(master_dt, sn.dt);

    const float pane_w = ImGui::GetContentRegionAvail().x;
    ImGui::BeginChild("##sub_list", ImVec2(pane_w * 0.28f, -150.0f), ImGuiChildFlags_Borders);
    ImGui::TextColored(pal.secondary, "SUBNETWORKS (%zu)", mos.subnets.size());
    for (size_t s = 0; s < mos.subnets.size(); ++s) {
      const auto& sn = mos.subnets[s];
      const int K = static_cast<int>(std::llround(sn.dt / std::max(1e-6, master_dt)));
      char buf[128];
      std::snprintf(buf, sizeof(buf), "%s [K=%d, %zu nodes]##sub%zu",
                    sn.name.c_str(), K, sn.node_indices.size(), s);
      if (ImGui::Selectable(buf, ctx.active_subnet_idx == static_cast<int>(s))) {
        ctx.active_subnet_idx = static_cast<int>(s);
      }
    }
    ImGui::Separator();
    ImGui::TextColored(pal.secondary, "INTER-PROJECTIONS (%zu)", mos.inter_projections.size());
    for (size_t e = 0; e < mos.inter_projections.size(); ++e) {
      auto& ip = mos.inter_projections[e];
      ImGui::PushID(static_cast<int>(1000 + e));
      ImGui::Text("s%d -> s%d", ip.src_subnet, ip.tgt_subnet);
      ImGui::SameLine();
      ImGui::SetNextItemWidth(70.0f);
      ImGui::InputDouble("a", &ip.coupling_a, 0.01, 0.1, "%.3f");
      ImGui::PopID();
    }
    ImGui::Separator();
    ImGui::TextColored(pal.secondary, "MONITORS (%zu)", mos.monitors.size());
    if (ImGui::SmallButton("+TemporalAvg")) {
      mos.monitors.push_back({tvb::ir::MonitorKind::TemporalAverage, 5.0, {0}});
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("+BOLD(BW)")) {
      mos.monitors.push_back({tvb::ir::MonitorKind::BalloonWindkessel, 500.0, {0}});
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("+EEG")) {
      MonitorConfig m{tvb::ir::MonitorKind::EEG, 2.0, {0}};
      if (ctx.active_proj) m.projection_gid = ctx.active_proj->gid;
      if (ctx.active_sensors) m.sensors_gid = ctx.active_sensors->gid;
      mos.monitors.push_back(std::move(m));
    }
    for (size_t m = 0; m < mos.monitors.size(); ++m) {
      ImGui::PushID(static_cast<int>(2000 + m));
      ImGui::TextColored(pal.accent, "%s", monitor_kind_label(mos.monitors[m].kind));
      ImGui::SameLine();
      ImGui::SetNextItemWidth(75.0f);
      ImGui::InputDouble("Period", &mos.monitors[m].period, 1.0, 10.0, "%.1f");
      mos.monitors[m].period = std::max(1e-3, mos.monitors[m].period);
      ImGui::SameLine();
      if (mos.monitors.size() > 1 && ImGui::SmallButton("X")) {
        mos.monitors.erase(mos.monitors.begin() + static_cast<long>(m));
        ImGui::PopID();
        break;
      }
      ImGui::PopID();
    }
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("##sub_edit", ImVec2(0.0f, -150.0f), ImGuiChildFlags_Borders);
    if (!mos.subnets.empty()) {
      ctx.active_subnet_idx = std::clamp(ctx.active_subnet_idx, 0, static_cast<int>(mos.subnets.size()) - 1);
      auto& sn = mos.subnets[static_cast<size_t>(ctx.active_subnet_idx)];

      char name_buf[64]{};
      std::snprintf(name_buf, sizeof(name_buf), "%s", sn.name.c_str());
      ImGui::SetNextItemWidth(160.0f);
      if (ImGui::InputText("Subnet Name", name_buf, sizeof(name_buf))) sn.name = name_buf;
      ImGui::SameLine();
      ImGui::SetNextItemWidth(200.0f);
      if (ImGui::BeginCombo("Neural Mass Model", sn.model_name.c_str())) {
        for (const auto& entry : builtin_model_catalog()) {
          if (ImGui::Selectable(entry.name.c_str(), entry.name == sn.model_name)) {
            sn.apply_model_defaults(entry.name);
          }
        }
        ImGui::EndCombo();
      }
      ImGui::SameLine();
      ImGui::SetNextItemWidth(90.0f);
      ImGui::InputDouble("dt (ms)", &sn.dt, 0.05, 0.25, "%.3f");
      sn.dt = std::max(1e-3, sn.dt);

      ImGui::SetNextItemWidth(110.0f);
      ImGui::InputDouble("Noise nsig", &sn.noise_nsig, 0.001, 0.01, "%.4f");
      sn.noise_nsig = std::max(0.0, sn.noise_nsig);
      if (sn.noise_nsig > 0.0) {
        if (sn.integrator == tvb::ir::IntegratorKind::Euler)
          sn.integrator = tvb::ir::IntegratorKind::EulerStochastic;
        else if (sn.integrator == tvb::ir::IntegratorKind::Heun)
          sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
        else if (sn.integrator == tvb::ir::IntegratorKind::Identity)
          sn.integrator = tvb::ir::IntegratorKind::IdentityStochastic;
      }
      ImGui::SameLine();
      ImGui::SetNextItemWidth(100.0f);
      ImGui::InputDouble("Intra Coupling a", &sn.intra_a, 0.01, 0.1, "%.3f");
      ImGui::SameLine();
      ImGui::Checkbox("Pulse Stimulus", &sn.stim_enabled);
      if (sn.stim_enabled) {
        ImGui::SetNextItemWidth(85.0f); ImGui::InputDouble("Amp", &sn.stim_amp, 0.05, 0.5, "%.2f");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(85.0f); ImGui::InputDouble("Onset", &sn.stim_onset, 10.0, 50.0, "%.0f");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(85.0f); ImGui::InputDouble("Period", &sn.stim_period, 20.0, 100.0, "%.0f");
      }

      ImGui::Separator();
      const auto* cat = find_model_catalog_entry(sn.model_name);
      const auto sweep_targets = mos.available_sweep_params();
      if (cat && ImGui::BeginTable("mparams_tbl", 4, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, 180.0f))) {
        ImGui::TableSetupColumn("Param", ImGuiTableColumnFlags_WidthFixed, 120.0f);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Range", ImGuiTableColumnFlags_WidthFixed, 110.0f);
        ImGui::TableSetupColumn("Pin", ImGuiTableColumnFlags_WidthFixed, 70.0f);
        ImGui::TableHeadersRow();
        for (size_t pi = 0; pi < cat->params.size(); ++pi) {
          const auto& mp = cat->params[pi];
          double& val = sn.model_params[mp.name];
          ImGui::PushID(static_cast<int>(pi));
          ImGui::TableNextRow();
          ImGui::TableSetColumnIndex(0);
          ImGui::TextUnformatted(mp.name.c_str());
          if (ImGui::IsItemHovered() && !mp.doc.empty()) ImGui::SetTooltip("%s", mp.doc.c_str());
          ImGui::TableSetColumnIndex(1);
          ImGui::SetNextItemWidth(-1.0f);
          ImGui::InputDouble("##v", &val, mp.step, mp.step * 10.0, "%.4g");
          ImGui::TableSetColumnIndex(2);
          ImGui::TextColored(pal.text_dim, "[%.2g..%.2g]", mp.lo, mp.hi);
          ImGui::TableSetColumnIndex(3);
          const std::string key = "s" + std::to_string(ctx.active_subnet_idx) + ".param." + mp.name;
          if (ImGui::SmallButton("S")) {
            for (const auto& st : sweep_targets) if (st.key == key) ctx.pin_to_sweep(st);
          }
          ImGui::SameLine();
          if (ImGui::SmallButton("P")) {
            for (const auto& st : sweep_targets) if (st.key == key) ctx.pin_to_prior(st);
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }
    }
    ImGui::EndChild();

    // Live streaming simulation preview panel
    const auto snap = ctx.jobs.live_snapshot();
    ImGui::BeginChild("##live_sim_osc", ImVec2(0, 0), ImGuiChildFlags_Borders);
    if (snap.n_time > 1 && snap.n_chan > 0) {
      if (ImPlot::BeginPlot("LIVE MULTI-CHANNEL TRACE MONITOR", ImVec2(-1.0f, -1.0f))) {
        ImPlot::SetupAxes("Sample", "Signal");
        std::vector<double> ys(static_cast<size_t>(snap.n_time));
        for (int c = 0; c < std::min(6, snap.n_chan); ++c) {
          for (int t = 0; t < snap.n_time; ++t) {
            ys[static_cast<size_t>(t)] = static_cast<double>(
                snap.trace_samples[static_cast<size_t>(t * snap.n_chan + c)]) + c * 1.5;
          }
          const std::string lbl = "R" + std::to_string(c);
          ImPlot::PlotLine(lbl.c_str(), ys.data(), snap.n_time);
        }
        ImPlot::EndPlot();
      }
    } else if (ctx.active_ts) {
      ImGui::TextColored(pal.accent, "Last Simulated TimeSeries: %s [%lldx%lldx%lld] (Open in F6:VIZ)",
                         ctx.active_ts->title.c_str(),
                         static_cast<long long>(ctx.active_ts->shape[0]),
                         static_cast<long long>(ctx.active_ts->shape[1]),
                         static_cast<long long>(ctx.active_ts->shape[2]));
    } else {
      ImGui::TextDisabled("Press RUN SIMULATION [F5] to watch real-time streaming traces.");
    }
    ImGui::EndChild();
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
