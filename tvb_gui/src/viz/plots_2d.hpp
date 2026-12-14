// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/datatypes.hpp"
#include "../dao/project_dao.hpp"
#include "../workbench/workbench_session.hpp"

namespace tvb_gui {
namespace viz {

struct TimeSeriesPlotState {
  int voi = 0;
  int mode = 0;
  int max_channels = 12;
  int first_channel = 0;
  float channel_spacing = 2.0f;
  float gain = 1.0f;
  double brush_t0 = 0.0;
  double brush_t1 = 0.0;
  bool brush_initialized = false;
  bool normalize_per_channel = false;
};

void render_timeseries_viewer(const char* id,
                              const TimeSeriesData& ts,
                              TimeSeriesPlotState& state,
                              const TimeSeriesData* overlay_b = nullptr,
                              const TimeSeriesData* overlay_c = nullptr);

struct ConnectivityPlotState {
  int view_tab = 0;  // 0=Weights Heatmap, 1=Tract Lengths, 2=Circular Ring
  int selected_src = -1;
  int selected_tgt = -1;
  float edge_threshold = 0.05f;
  float scale_factor = 1.0f;
  bool editable = true;
};

void render_connectivity_2d_editor(
    const char* id,
    ConnectivityData& conn,
    ConnectivityPlotState& state,
    const MosaicConfigData* mosaic = nullptr,
    const std::function<void(const ConnectivityData&)>& on_save_copy = nullptr);

struct PhasePlaneState {
  std::string model_name = "Generic2dOscillator";
  int svar_x = 0;
  int svar_y = 1;
  double x_min = -4.0;
  double x_max = 4.0;
  double y_min = -6.0;
  double y_max = 6.0;
  float tonic_coupling = 0.0f;
  std::vector<float> param_values;
  std::vector<float> extra_svars;
  int grid_res = 28;
  double dt_traj = 0.1;
  int traj_steps = 400;
  std::vector<std::vector<std::pair<double, double>>> trajectories;

  // P1#4: cached G×G dfun grid evaluation + its invalidation key, so the
  // expensive dispatch + scratch allocations are skipped when the model/vars/
  // params/view-window are unchanged between consecutive ImGui frames.
  std::vector<double> cached_fx;
  std::vector<double> cached_fy;
  std::string cache_model_name;
  int cache_svar_x = -1;
  int cache_svar_y = -1;
  int cache_grid_res = -1;
  float cache_tonic = 0.0f;
  double cache_x_min = 0.0;
  double cache_x_max = 0.0;
  double cache_y_min = 0.0;
  double cache_y_max = 0.0;
  std::vector<float> cache_params;
  std::vector<float> cache_extra;
  bool cache_valid = false;

  void invalidate_dfun_cache() {
    cache_valid = false;
    cache_model_name.clear();
    cache_svar_x = -1;
    cache_svar_y = -1;
    cache_grid_res = -1;
    cache_tonic = 0.0f;
    cache_x_min = cache_x_max = cache_y_min = cache_y_max = 0.0;
    cache_params.clear();
    cache_extra.clear();
    cached_fx.clear();
    cached_fy.clear();
  }

  bool dfun_cache_valid(int n_grid) const {
    if (!cache_valid)
      return false;
    if (cache_model_name != model_name)
      return false;
    if (cache_svar_x != svar_x || cache_svar_y != svar_y)
      return false;
    if (cache_grid_res != grid_res)
      return false;
    if (cache_tonic != tonic_coupling)
      return false;
    if (cache_x_min != x_min || cache_x_max != x_max)
      return false;
    if (cache_y_min != y_min || cache_y_max != y_max)
      return false;
    if (cache_params.size() != param_values.size() ||
        !(cache_params == param_values))
      return false;
    if (cache_extra.size() != extra_svars.size() ||
        !(cache_extra == extra_svars))
      return false;
    return cached_fx.size() == static_cast<size_t>(n_grid) &&
           cached_fy.size() == static_cast<size_t>(n_grid);
  }
};

void render_phase_plane_explorer(const char* id,
                                 PhasePlaneState& state,
                                 const SubnetworkConfig* sync_from_subnet = nullptr);

void render_matrix_analysis_viewer(const char* id, const MatrixAnalysisData& mat,
                                   int slice_idx = 0);

void render_scalp_topomap(const char* id, const SensorsData& sensors,
                          const TimeSeriesData* ts = nullptr, int time_idx = 0);

struct NiftiSliceState {
  int ix = 0;
  int iy = 0;
  int iz = 0;
  int it = 0;
  bool initialized = false;
  float win_min = 0.0f;
  float win_max = 1.0f;
};

void render_nifti_orthogonal_viewer(const char* id, const VolumeMriData& vol,
                                    NiftiSliceState& state);

// Generic frontend-agnostic Plot2DScene ImPlot renderer + thin Workbench panel
void render_plot2d_scene(const char* id,
                         const tvb::workbench::Plot2DScene& scene,
                         float height = 340.0f,
                         const std::function<void(double, double)>& on_click = nullptr);

struct WorkbenchPanelState {
  int sub_tab = 0;  // 0=Universal Tool Studio, 1=Composed Workflows, 2=Interactive Dynamics (AD+AUTO2000)
  int dyn_mode = 0; // 0=Phase Plane, 1=1D Bifurcation, 2=2D Codim-2
  int cat_filter_idx = 0;
  std::string selected_tool_id = "dyn.phase_plane_2d";
  std::unordered_map<std::string, nlohmann::json> tool_param_values;
  std::string model_name = "MontbrioPazoRoxin";
  std::string param1 = "eta";
  std::string param2 = "J";
  float p1_min = -10.0f;
  float p1_max = 2.0f;
  float p2_min = 0.0f;
  float p2_max = 22.0f;
  int state_var = 0;
  bool continue_lc = true;
  bool show_separatrices = true;
  int selected_workflow_idx = 0;
  int selected_scene_idx = 0;
  std::vector<std::pair<double, double>> orbit_seeds;
  tvb::workbench::ToolResult last_tool;
  tvb::workbench::WorkflowResult last_workflow;
  bool initialized = false;
};

void render_workbench_panel(
    const char* id, WorkbenchPanelState& state,
    tvb::workbench::WorkbenchSession& wb,
    const std::vector<dao::DataTypeRecord>& project_records,
    const SubnetworkConfig* sync_from_subnet = nullptr,
    const std::function<void()>& on_datatypes_created = nullptr);

}  // namespace viz
}  // namespace tvb_gui
