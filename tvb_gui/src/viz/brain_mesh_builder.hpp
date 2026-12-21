// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "../core/datatypes.hpp"

namespace tvb_gui {
namespace viz {

enum class BrainMeshMode : int {
  SurfaceActivity = 0,
  Connectome3D = 1,
  Sensors3D = 2,
  Tracts3D = 3,
};

struct BrainMeshScene {
  const SurfaceData* surface = nullptr;
  const RegionMappingData* region_mapping = nullptr;
  const ConnectivityData* connectivity = nullptr;
  const SensorsData* sensors = nullptr;
  const TractsData* tracts = nullptr;
  const TimeSeriesData* timeseries = nullptr;
  const MosaicConfigData* mosaic = nullptr;
  const std::vector<float>* scalar_overlay = nullptr;
};

struct BrainMeshOptions {
  BrainMeshMode mode = BrainMeshMode::SurfaceActivity;
  bool split_hemispheres = false;
  bool show_edges = true;
  bool show_region_borders = true;
  float edge_threshold_norm = 0.2f;
  int scrub_time_idx = 0;
  int state_var_idx = 0;
  int selected_region = -1;
};

// Packed 9-float interleaved vertex layout:
//   [px, py, pz, nx, ny, nz, r, g, b]
// Compatible with both OpenGL VBOs and Metal vertex descriptors.
struct BrainMeshOutput {
  std::vector<float> tri_vertices;
  std::vector<uint32_t> tri_indices;
  std::vector<float> line_vertices;
  std::array<float, 3> center{0.0f, 0.0f, 0.0f};
  float bounding_radius = 100.0f;
  float ts_min = -1.0f;
  float ts_max = 1.0f;
};

// Maps a normalized value in [0, 1] to an RGB triple (viridis/plasma-inspired TVB scale).
std::array<float, 3> brain_value_to_rgb(float norm01);

// Computes global [min, max] of a TimeSeriesData array (finite values only).
void compute_timeseries_range(const TimeSeriesData* ts, float& out_min, float& out_max);

// Samples a single scalar value at (time_idx, state_var_idx, space_idx, mode=0).
float sample_timeseries_scalar(const TimeSeriesData* ts, int t_idx, int var_idx, int space_idx);

// Builds full triangle + line buffers for the requested scene and display options.
// If precomputed_ts_min < precomputed_ts_max, those bounds are reused instead of rescanning.
void build_brain_mesh(const BrainMeshScene& scene,
                      const BrainMeshOptions& opt,
                      BrainMeshOutput& out,
                      float precomputed_ts_min = 0.0f,
                      float precomputed_ts_max = 0.0f);

// Fast-path color refresh for 60/120 Hz TimeSeries playback on an existing SurfaceActivity
// or Connectome3D mesh when only scrub_time_idx / state_var_idx / selected_region changes.
// Returns false if topology does not match and a full build_brain_mesh() is required.
bool update_brain_mesh_colors(const BrainMeshScene& scene,
                              const BrainMeshOptions& opt,
                              BrainMeshOutput& out);

// Ray-casts against the active brain scene (surface mesh or connectivity region spheres)
// and returns the picked region index, or -1 if no region was hit.
int pick_brain_region_from_ray(const BrainMeshScene& scene,
                               const BrainMeshOptions& opt,
                               const std::array<float, 3>& ray_origin,
                               const std::array<float, 3>& ray_dir);

}  // namespace viz
}  // namespace tvb_gui
