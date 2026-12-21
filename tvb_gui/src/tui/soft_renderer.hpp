// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../workbench/workbench_types.hpp"

namespace tvb_gui {
namespace tui {

struct Rgb {
  uint8_t r = 0;
  uint8_t g = 0;
  uint8_t b = 0;
};

enum class TuiTheme {
  PhosphorCrt = 0,
  AmberTerminal = 1,
  Synthwave = 2,
  BorlandTui = 3,
};

enum class ColorMap {
  Phosphor = 0,
  Diverging = 1,
  Plasma = 2,
};

struct TuiPalette {
  const char* name = "PHOSPHOR-CRT";
  Rgb bg_dark{};
  Rgb bg_panel{};
  Rgb bg_child{};
  Rgb accent{};
  Rgb secondary{};
  Rgb warn{};
  Rgb danger{};
  Rgb text{};
  Rgb text_dim{};
  Rgb border{};
};

TuiPalette get_tui_palette(TuiTheme theme);
Rgb sample_colormap(ColorMap cmap, float t01);

struct RgbCanvas {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // width * height * 3 (RGB24)

  void resize(int w, int h);
  void clear(Rgb c);
  void set_pixel(int x, int y, Rgb c);
  void blend_pixel(int x, int y, Rgb c, float alpha);
  void draw_line(int x0, int y0, int x1, int y1, Rgb c);
  void draw_rect(int x0, int y0, int w, int h, Rgb c);
  void draw_rect_filled(int x0, int y0, int w, int h, Rgb c);
  void draw_circle_filled(int cx, int cy, int rad, Rgb c);
  void draw_text_5x7(int x, int y, const std::string& text, Rgb c, int scale = 1);
  uint64_t content_hash() const;
};

struct SoftBrainCamera {
  int mode = 0;  // 0=SURFACE, 1=CONNECTOME, 2=SENSORS, 3=TRACTS
  float yaw_deg = -40.0f;
  float pitch_deg = 22.0f;
  float distance = 220.0f;
  bool split_hemispheres = false;
  bool wireframe = false;
  float edge_threshold = 0.25f;
  int scrub_time_idx = 0;
  bool playing = false;
};

struct SoftBrainScene {
  const ConnectivityData* conn = nullptr;
  const SurfaceData* surf = nullptr;
  const RegionMappingData* rm = nullptr;
  const SensorsData* sensors = nullptr;
  const TractsData* tracts = nullptr;
  const TimeSeriesData* ts = nullptr;
  const std::vector<float>* scalar_overlay = nullptr;
  std::string scalar_label;
};

struct CohortForestItem {
  std::string label;
  std::string tag;
  double mean = 0.0;
  double q05 = 0.0;
  double q95 = 0.0;
  double map_val = 0.0;
};

void render_brain_3d(RgbCanvas& out, const SoftBrainScene& scene,
                     const SoftBrainCamera& cam, const TuiPalette& pal);

void render_timeseries_plot(RgbCanvas& out, const TimeSeriesData& ts,
                            int ch_offset, int max_ch, int scrub_t,
                            const TuiPalette& pal);

void render_live_oscilloscope(RgbCanvas& out, const app::LivePreviewSnapshot& snap,
                              const TuiPalette& pal);

void render_heatmap_plot(RgbCanvas& out, const double* data, int rows, int cols,
                         const std::string& title, ColorMap cmap,
                         const TuiPalette& pal, double vmin = 0.0, double vmax = 0.0);

void render_line_curves_plot(RgbCanvas& out, const std::string& title,
                             const std::vector<std::string>& labels,
                             const std::vector<std::vector<double>>& xs,
                             const std::vector<std::vector<double>>& ys,
                             const TuiPalette& pal, bool diag_ref = false);

void render_sbi_corner_plot(RgbCanvas& out, const PosteriorResultData& pr,
                            const TuiPalette& pal);

void render_cohort_forest_plot(RgbCanvas& out, const std::string& param_name,
                               const std::vector<CohortForestItem>& items,
                               const TuiPalette& pal);

// Generic frontend-agnostic Plot2DScene rasterizer (works in Kitty PNG + Braille)
void render_plot2d_scene(RgbCanvas& out, const tvb::workbench::Plot2DScene& scene,
                         const TuiPalette& pal);

}  // namespace tui
}  // namespace tvb_gui
