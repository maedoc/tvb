// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <imgui.h>

#include <string>
#include <vector>

#include "../core/datatypes.hpp"

namespace tvb_gui {
namespace viz {

enum class BrainVizMode {
  SurfaceActivity = 0,
  Connectome3D = 1,
  Sensors3D = 2,
  Tracts3D = 3,
};

struct BrainSceneInput {
  const SurfaceData* surface = nullptr;
  const RegionMappingData* region_mapping = nullptr;
  const ConnectivityData* connectivity = nullptr;
  const SensorsData* sensors = nullptr;
  const TractsData* tracts = nullptr;
  const TimeSeriesData* timeseries = nullptr;
  const MosaicConfigData* mosaic = nullptr;
};

class GlViewport {
 public:
  GlViewport() = default;
  ~GlViewport();

  GlViewport(const GlViewport&) = delete;
  GlViewport& operator=(const GlViewport&) = delete;

  void shutdown();

  BrainVizMode mode = BrainVizMode::SurfaceActivity;
  float yaw_deg = -40.0f;
  float pitch_deg = 22.0f;
  float distance = 220.0f;
  float pan_x = 0.0f;
  float pan_y = 0.0f;

  bool split_hemispheres = false;
  bool wireframe = false;
  bool show_region_borders = true;
  bool show_edges = true;
  float edge_threshold_norm = 0.12f;
  bool playing = false;
  int scrub_time_idx = 0;
  int selected_region = -1;

  void render(const char* id, const BrainSceneInput& scene, const ImVec2& size = ImVec2(0, 0));

 private:
  unsigned int fbo_ = 0;
  unsigned int color_tex_ = 0;
  unsigned int depth_rb_ = 0;
  int fbo_w_ = 0;
  int fbo_h_ = 0;

  unsigned int prog_ = 0;
  unsigned int vao_ = 0;
  unsigned int vbo_ = 0;
  unsigned int ebo_ = 0;

  bool gl_initialized_ = false;
  std::vector<float> tri_vertices_;  // interleaved [px,py,pz, nx,ny,nz, r,g,b]
  std::vector<unsigned int> tri_indices_;
  std::vector<float> line_vertices_;

  bool ensure_gl();
  bool ensure_fbo(int w, int h);
  void build_geometry(const BrainSceneInput& scene);
  void render_gl_scene(const BrainSceneInput& scene, int w, int h);
  void render_software_fallback(const BrainSceneInput& scene,
                                const ImVec2& p0, const ImVec2& p1);
  void handle_input(const ImVec2& canvas_p0, const ImVec2& canvas_sz,
                    const BrainSceneInput& scene);
};

}  // namespace viz
}  // namespace tvb_gui
