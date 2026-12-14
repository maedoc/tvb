// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>

#include <algorithm>

#include "../ui/theme.hpp"
#include "../viz/gl_viewport.hpp"
#include "../viz/plots_2d.hpp"

namespace tvb_gui {
namespace workspaces {

void render_viz_workspace(app::AppContext& ctx) {
  static int viz_tab = 0;  // 0=3D Brain, 1=TimeSeries/EEG, 2=Connectivity2D, 3=PhasePlane, 4=Topomap, 5=Analysis, 6=NIfTI
  const auto& pal = ui::active_palette();

  if (ImGui::Begin("3D & 2D VISUALIZATION STUDIO [F6]")) {
    const char* tabs[8] = {
        "3D BRAIN VIEWPORT", "TIME SERIES / EEG", "CONNECTIVITY 2D / LESION",
        "PHASE PLANE (30 MODELS)", "SCALP TOPOMAP", "ANALYSIS MATRIX/PSD",
        "MRI SLICES", "BIFURCATION & WORKFLOWS"};
    for (int i = 0; i < 8; ++i) {
      if (i > 0) ImGui::SameLine();
      const bool active = (viz_tab == i);
      if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.35f));
      if (ImGui::SmallButton(tabs[i])) viz_tab = i;
      if (active) ImGui::PopStyleColor();
    }
    ImGui::Separator();

    if (viz_tab == 0) {
      viz::BrainSceneInput scene;
      scene.surface = ctx.active_surf ? &(*ctx.active_surf) : nullptr;
      scene.region_mapping = ctx.active_rm ? &(*ctx.active_rm) : nullptr;
      scene.connectivity = ctx.active_conn ? &(*ctx.active_conn) : nullptr;
      scene.sensors = ctx.active_sensors ? &(*ctx.active_sensors) : nullptr;
      scene.tracts = ctx.active_tracts ? &(*ctx.active_tracts) : nullptr;
      scene.timeseries = ctx.active_ts ? &(*ctx.active_ts) : nullptr;
      scene.mosaic = ctx.editing_mosaic ? &(*ctx.editing_mosaic) : nullptr;
      ctx.gl_viewport.render("brain_3d", scene);
    } else if (viz_tab == 1) {
      if (ctx.active_ts) {
        viz::render_timeseries_viewer(
            "viz_ts", *ctx.active_ts, ctx.ts_plot,
            ctx.overlay_ts_b ? &(*ctx.overlay_ts_b) : nullptr,
            ctx.overlay_ts_c ? &(*ctx.overlay_ts_c) : nullptr);
      } else {
        ImGui::TextDisabled("Select or simulate a TimeSeries dataset first.");
      }
    } else if (viz_tab == 2) {
      if (ctx.active_conn) {
        viz::render_connectivity_2d_editor(
            "viz_conn", *ctx.active_conn, ctx.conn_plot,
            ctx.editing_mosaic ? &(*ctx.editing_mosaic) : nullptr,
            [&](const ConnectivityData& edited) {
              std::string err;
              if (ctx.dao->store_connectivity(ctx.active_project.id, edited, 0,
                                              {edited.parent_connectivity}, &err)) {
                ctx.active_conn = edited;
                ctx.refresh_project_state();
                ctx.toast("Saved branched Connectivity: " + edited.title);
              }
            });
      } else {
        ImGui::TextDisabled("Select a Connectivity dataset first.");
      }
    } else if (viz_tab == 3) {
      const SubnetworkConfig* sn = nullptr;
      if (ctx.editing_mosaic && !ctx.editing_mosaic->subnets.empty()) {
        const size_t idx = static_cast<size_t>(
            std::clamp(ctx.active_subnet_idx, 0, static_cast<int>(ctx.editing_mosaic->subnets.size() - 1)));
        sn = &ctx.editing_mosaic->subnets[idx];
      }
      viz::render_phase_plane_explorer("viz_phase", ctx.phase_plane, sn);
    } else if (viz_tab == 4) {
      if (ctx.active_sensors) {
        viz::render_scalp_topomap("viz_topo", *ctx.active_sensors,
                                  ctx.active_ts ? &(*ctx.active_ts) : nullptr,
                                  ctx.gl_viewport.scrub_time_idx);
      } else {
        ImGui::TextDisabled("Select an EEG/MEG Sensors dataset first (F1 -> Generate Kit or Starter Pack).");
      }
    } else if (viz_tab == 5) {
      if (ctx.active_analysis) {
        viz::render_matrix_analysis_viewer("viz_mat", *ctx.active_analysis, 0);
      } else {
        ImGui::TextDisabled("Run an analyzer in ANALYZE workspace first.");
      }
    } else if (viz_tab == 6) {
      if (ctx.active_vol) {
        viz::render_nifti_orthogonal_viewer("viz_mri", *ctx.active_vol, ctx.nifti_plot);
      } else {
        ImGui::TextDisabled("Import a .nii / .nii.gz VolumeMRI file first.");
      }
    } else {
      static viz::WorkbenchPanelState wb_state;
      const SubnetworkConfig* sn = nullptr;
      if (ctx.editing_mosaic && !ctx.editing_mosaic->subnets.empty()) {
        const size_t idx = static_cast<size_t>(
            std::clamp(ctx.active_subnet_idx, 0, static_cast<int>(ctx.editing_mosaic->subnets.size() - 1)));
        sn = &ctx.editing_mosaic->subnets[idx];
      }
      viz::render_workbench_panel(
          "viz_workbench", wb_state, ctx.workbench, ctx.project_records, sn,
          [&]() { ctx.refresh_project_state(); });
    }
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
