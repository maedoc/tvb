// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <functional>
#include <string>
#include <vector>

#include "../core/datatypes.hpp"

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

}  // namespace viz
}  // namespace tvb_gui
