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
  const std::vector<float>* scalar_overlay = nullptr;
  std::string scalar_label;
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
  unsigned int line_vbo_ = 0;

  bool gl_initialized_ = false;
  bool gpu_buffers_dirty_ = true;
  std::vector<float> tri_vertices_;  // interleaved [px,py,pz, nx,ny,nz, r,g,b]
  std::vector<unsigned int> tri_indices_;
  std::vector<float> line_vertices_;

  struct GeomCacheKey {
    BrainVizMode mode = BrainVizMode::SurfaceActivity;
    bool split_hemispheres = false;
    bool show_region_borders = true;
    bool show_edges = true;
    float edge_threshold_norm = 0.0f;
    int scrub_time_idx = 0;
    int selected_region = -1;
    std::string surf_gid;
    size_t surf_nv = 0;
    size_t surf_nt = 0;
    std::string rm_gid;
    size_t rm_n = 0;
    std::string conn_gid;
    size_t conn_nw = 0;
    size_t conn_nc = 0;
    std::string sens_gid;
    size_t sens_n = 0;
    std::string tracts_gid;
    size_t tracts_n = 0;
    std::string ts_gid;
    size_t ts_n = 0;
    std::string mosaic_gid;
    size_t mosaic_hash = 0;
    std::string scalar_tag;
    size_t scalar_n = 0;
    uint64_t scalar_hash = 0;

    bool operator==(const GeomCacheKey& o) const {
      return mode == o.mode && split_hemispheres == o.split_hemispheres &&
             show_region_borders == o.show_region_borders &&
             show_edges == o.show_edges &&
             edge_threshold_norm == o.edge_threshold_norm &&
             scrub_time_idx == o.scrub_time_idx &&
             selected_region == o.selected_region &&
             surf_gid == o.surf_gid && surf_nv == o.surf_nv && surf_nt == o.surf_nt &&
             rm_gid == o.rm_gid && rm_n == o.rm_n &&
             conn_gid == o.conn_gid && conn_nw == o.conn_nw && conn_nc == o.conn_nc &&
             sens_gid == o.sens_gid && sens_n == o.sens_n &&
             tracts_gid == o.tracts_gid && tracts_n == o.tracts_n &&
             ts_gid == o.ts_gid && ts_n == o.ts_n &&
             mosaic_gid == o.mosaic_gid && mosaic_hash == o.mosaic_hash &&
             scalar_tag == o.scalar_tag && scalar_n == o.scalar_n &&
             scalar_hash == o.scalar_hash;
    }
  };

  bool geom_cache_valid_ = false;
  GeomCacheKey geom_cache_key_;

  bool has_active_cbar_ = false;
  float active_cbar_min_ = -1.0f;
  float active_cbar_max_ = 1.0f;

  bool ts_range_valid_ = false;
  std::string ts_range_gid_;
  size_t ts_range_size_ = 0;
  uint32_t ts_range_first_bits_ = 0;
  uint32_t ts_range_last_bits_ = 0;
  float cached_ts_min_ = -1.0f;
  float cached_ts_max_ = 1.0f;

  bool ensure_gl();
  bool ensure_fbo(int w, int h);
  void build_geometry(const BrainSceneInput& scene);
  bool render_gl_scene(const BrainSceneInput& scene, int w, int h);
  void render_software_fallback(const BrainSceneInput& scene,
                                const ImVec2& p0, const ImVec2& p1);
  void handle_input(const ImVec2& canvas_p0, const ImVec2& canvas_sz,
                    const BrainSceneInput& scene);
};

}  // namespace viz
}  // namespace tvb_gui
