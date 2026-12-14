// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") — UnicodePlots.jl-style pure-Unicode plotting engine.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).
//
// Inspired by JuliaPlots/UnicodePlots.jl (BrailleCanvas 2x4 subpixels U+2800..U+28FF,
// HeatmapCanvas 1x2 half-blocks U+2580 with vertical colorbar, solid Unicode box borders,
// formatted numeric tick labels, color legends, and 2D orthographic brain projections).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <ftxui/dom/elements.hpp>

#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../workbench/workbench_types.hpp"
#include "soft_renderer.hpp"

namespace tvb_gui {
namespace tui {

// ---------------------------------------------------------------------------
// Core Canvases (UnicodePlots.jl BrailleCanvas + HeatmapCanvas)
// ---------------------------------------------------------------------------

struct BrailleCell {
  uint8_t mask = 0;           // 8-dot Braille bitmask (OR with U+2800)
  Rgb fg{};                   // dot foreground RGB
  uint8_t priority = 0;       // higher priority wins cell color (grid < arrow < curve < marker)
  std::string glyph;          // optional direct Unicode overlay glyph (● ○ × ◆ ▲ or badge char)
  Rgb glyph_fg{};
  bool glyph_bold = false;
  uint8_t glyph_priority = 0;
};

class BrailleCanvas {
 public:
  BrailleCanvas() = default;
  BrailleCanvas(int width_chars, int height_chars, Rgb bg);

  void resize(int width_chars, int height_chars, Rgb bg);

  int width_chars() const { return w_chars_; }
  int height_chars() const { return h_chars_; }
  int pixel_width() const { return w_chars_ * 2; }
  int pixel_height() const { return h_chars_ * 4; }
  Rgb background() const { return bg_; }

  // Subpixel drawing (pixel coords: [0, 2*W-1] x [0, 4*H-1], y=0 at top)
  void set_pixel(int px, int py, Rgb col, uint8_t priority = 2);
  void draw_line(double x0, double y0, double x1, double y1, Rgb col, uint8_t priority = 2);
  void draw_dashed_line(double x0, double y0, double x1, double y1, Rgb col,
                        int dash_px = 4, int gap_px = 3, uint8_t priority = 2);
  void draw_arrow(double x0, double y0, double x1, double y1, Rgb col, uint8_t priority = 1);
  void draw_vertical_rule(int px, Rgb col, bool dashed = true, uint8_t priority = 1);
  void draw_horizontal_rule(int py, Rgb col, bool dashed = true, uint8_t priority = 1);

  // Character-cell overlays (cell coords: [0, W-1] x [0, H-1])
  void set_glyph(int cx, int cy, const std::string& utf8_glyph, Rgb col,
                 bool bold = false, uint8_t priority = 4);
  void draw_marker(int px, int py, const std::string& shape, Rgb col,
                   const std::string& label = "", uint8_t priority = 5);
  void draw_text_overlay(int cx, int cy, const std::string& ascii_text, Rgb col,
                         bool bold = false, uint8_t priority = 4);

  const BrailleCell& cell(int cx, int cy) const;
  std::string cell_utf8(int cx, int cy) const;

 private:
  int w_chars_ = 0;
  int h_chars_ = 0;
  Rgb bg_{};
  std::vector<BrailleCell> cells_;
};

class HeatmapCanvas {
 public:
  HeatmapCanvas() = default;
  HeatmapCanvas(int width_chars, int height_chars, Rgb bg);

  void resize(int width_chars, int height_chars, Rgb bg);

  int width_chars() const { return w_chars_; }
  int height_chars() const { return h_chars_; }
  int pixel_width() const { return w_chars_; }
  int pixel_height() const { return h_chars_ * 2; }

  void set_pixel(int px, int py, Rgb col);
  void fill_matrix(const double* data, int rows, int cols,
                   ColorMap cmap, double vmin, double vmax, bool flip_y = false);

  Rgb top_rgb(int cx, int cy) const;
  Rgb bot_rgb(int cx, int cy) const;

 private:
  int w_chars_ = 0;
  int h_chars_ = 0;
  Rgb bg_{};
  std::vector<Rgb> pixels_;  // width_chars * (height_chars * 2)
};

// Legend item rendered to the right of a framed UnicodePlot
struct PlotLegendEntry {
  std::string symbol;  // e.g. "──", "╌╌", "●", "○", "◆", "×"
  std::string label;
  Rgb color{};
};

// Utility formatter for compact numeric axis ticks (e.g., "-2.5", "0", "1.2e-3")
std::string format_axis_tick(double v);

// ---------------------------------------------------------------------------
// High-Level Responsive FTXUI Plot Elements (Pure Unicode + TrueColor ANSI)
// ---------------------------------------------------------------------------

// Renders ANY frontend-agnostic tvb::workbench::Plot2DScene (Phase Plane,
// 1D/LC/2D AUTO-2000 Bifurcation, Fit Loss, FC/FCD/PSE Heatmaps, etc.).
ftxui::Element make_plot2d_scene_element(tvb::workbench::Plot2DScene scene,
                                         const TuiPalette& pal,
                                         int min_cols = 28, int min_rows = 12);

// Multi-channel Braille oscilloscope for TimeSeriesData.
ftxui::Element make_timeseries_element(const TimeSeriesData& ts,
                                       int ch_offset, int max_ch, int scrub_t,
                                       const TuiPalette& pal,
                                       int min_cols = 28, int min_rows = 10);

// Live streaming Braille oscilloscope while a simulation job is running.
ftxui::Element make_live_oscilloscope_element(const app::LivePreviewSnapshot& snap,
                                              const TuiPalette& pal,
                                              int min_cols = 28, int min_rows = 10);

// Half-block ("▀") Heatmap + Vertical Colorbar + Axis Ticks.
ftxui::Element make_heatmap_element(std::vector<double> data, int rows, int cols,
                                    std::string title, std::string xlabel, std::string ylabel,
                                    ColorMap cmap, const TuiPalette& pal,
                                    double vmin = 0.0, double vmax = 0.0,
                                    bool flip_y = false,
                                    int min_cols = 28, int min_rows = 10);

// Multi-series Braille line plot (NLL loss curves, SBC HPD calibration, Welch PSD).
ftxui::Element make_line_curves_element(std::string title,
                                        std::string xlabel, std::string ylabel,
                                        std::vector<std::string> labels,
                                        std::vector<std::vector<double>> xs,
                                        std::vector<std::vector<double>> ys,
                                        const TuiPalette& pal,
                                        bool diag_ref = false,
                                        int min_cols = 28, int min_rows = 10);

// SBI Posterior Corner / Marginal plot (2D Braille scatter + 1D bar histograms).
ftxui::Element make_sbi_corner_element(const PosteriorResultData& pr,
                                       const TuiPalette& pal,
                                       int min_cols = 28, int min_rows = 12);

// Multi-subject Cohort SBI Forest plot (horizontal 90% CrI whiskers + mean/MAP).
ftxui::Element make_cohort_forest_element(std::string param_name,
                                          std::vector<CohortForestItem> items,
                                          const TuiPalette& pal,
                                          int min_cols = 28, int min_rows = 10);

// 2D Orthographic/Rotated Projection of the 3D Brain onto BrailleCanvas
// (Surface mesh, Connectome graph, Sensors, or DTI Tracts — 100% pure text!).
ftxui::Element make_brain_2d_projection_element(const SoftBrainScene& scene,
                                                const SoftBrainCamera& cam,
                                                const TuiPalette& pal,
                                                int min_cols = 26, int min_rows = 12);

// Framed empty-state / instruction panel matching UnicodePlots visual style.
ftxui::Element make_plot_placeholder_element(std::string title, std::string message,
                                             const TuiPalette& pal,
                                             int min_cols = 28, int min_rows = 10);

}  // namespace tui
}  // namespace tvb_gui
