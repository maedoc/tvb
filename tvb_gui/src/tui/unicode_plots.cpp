// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") — UnicodePlots.jl-style pure-Unicode plotting engine.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "unicode_plots.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <utility>

#include <ftxui/dom/node.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>

#include "term_gfx.hpp"

namespace tvb_gui {
namespace tui {

namespace {

constexpr double kPiD = 3.14159265358979323846;

inline ftxui::Color to_ftx(Rgb c) { return ftxui::Color::RGB(c.r, c.g, c.b); }

inline Rgb lerp_rgb(Rgb a, Rgb b, float t) {
  if (!std::isfinite(t)) t = 0.0f;
  t = std::clamp(t, 0.0f, 1.0f);
  return {
      static_cast<uint8_t>(a.r + (b.r - a.r) * t),
      static_cast<uint8_t>(a.g + (b.g - a.g) * t),
      static_cast<uint8_t>(a.b + (b.b - a.b) * t),
  };
}

inline Rgb scale_rgb(Rgb c, float f) {
  f = std::clamp(f, 0.0f, 1.5f);
  return {
      static_cast<uint8_t>(std::min(255.0f, c.r * f)),
      static_cast<uint8_t>(std::min(255.0f, c.g * f)),
      static_cast<uint8_t>(std::min(255.0f, c.b * f)),
  };
}

inline Rgb unpack_rgba_u32(uint32_t c, Rgb fallback) {
  if (c == 0u) return fallback;
  Rgb rgb{
      static_cast<uint8_t>((c >> 24) & 0xFFu),
      static_cast<uint8_t>((c >> 16) & 0xFFu),
      static_cast<uint8_t>((c >> 8) & 0xFFu),
  };
  // Ensure visibility on dark terminal backgrounds
  const int lum = (int(rgb.r) * 299 + int(rgb.g) * 587 + int(rgb.b) * 114) / 1000;
  if (lum < 48) {
    rgb.r = static_cast<uint8_t>(std::min(255, int(rgb.r) + 75));
    rgb.g = static_cast<uint8_t>(std::min(255, int(rgb.g) + 75));
    rgb.b = static_cast<uint8_t>(std::min(255, int(rgb.b) + 75));
  }
  return rgb;
}

// High-contrast series palette inspired by UnicodePlots.jl & Okabe-Ito
Rgb series_color(int idx, const TuiPalette& pal) {
  const Rgb kCols[8] = {
      pal.accent,
      pal.secondary,
      {90, 200, 255},   // cyan-blue
      {255, 130, 180},  // magenta-rose
      {255, 210, 80},   // warm gold
      {155, 135, 255},  // lavender
      {110, 245, 180},  // mint
      {255, 120, 90},   // coral
  };
  return kCols[((idx % 8) + 8) % 8];
}

// Liang-Barsky segment clipping against [xmin, xmax] x [ymin, ymax]
bool clip_segment(double x0, double y0, double x1, double y1,
                  double xmin, double ymin, double xmax, double ymax,
                  double& ox0, double& oy0, double& ox1, double& oy1) {
  if (!std::isfinite(x0) || !std::isfinite(y0) ||
      !std::isfinite(x1) || !std::isfinite(y1) ||
      xmax < xmin || ymax < ymin) {
    return false;
  }
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  double t0 = 0.0, t1 = 1.0;
  const double p[4] = {-dx, dx, -dy, dy};
  const double q[4] = {x0 - xmin, xmax - x0, y0 - ymin, ymax - y0};
  for (int i = 0; i < 4; ++i) {
    if (p[i] == 0.0) {
      if (q[i] < 0.0) return false;
    } else {
      const double r = q[i] / p[i];
      if (p[i] < 0.0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }
  if (t0 > t1) return false;
  ox0 = x0 + dx * t0;
  oy0 = y0 + dy * t0;
  ox1 = x0 + dx * t1;
  oy1 = y0 + dy * t1;
  return true;
}

// Standard Unicode Braille 2x4 dot bitmasks:
//   col 0  col 1
//   0x01   0x08  (row 0)
//   0x02   0x10  (row 1)
//   0x04   0x20  (row 2)
//   0x40   0x80  (row 3)
constexpr uint8_t kBrailleDot[4][2] = {
    {0x01u, 0x08u},
    {0x02u, 0x10u},
    {0x04u, 0x20u},
    {0x40u, 0x80u},
};

const char* marker_glyph_for_shape(const std::string& shape) {
  if (shape == "circle_open") return "\xE2\x97\x8B";  // ○
  if (shape == "cross") return "\xC3\x97";            // ×
  if (shape == "diamond") return "\xE2\x97\x86";      // ◆
  if (shape == "triangle") return "\xE2\x96\xB2";     // ▲
  return "\xE2\x97\x8F";                              // ●
}

// Writes a single UTF-8 glyph at (x, y) inside screen bounds.
void put_cell(ftxui::Screen& screen, int x, int y, const std::string& ch,
              Rgb fg, Rgb bg, bool bold = false) {
  if (x < 0 || x >= screen.dimx() || y < 0 || y >= screen.dimy()) return;
  auto& px = screen.PixelAt(x, y);
  px.character = ch;
  px.foreground_color = to_ftx(fg);
  px.background_color = to_ftx(bg);
  px.bold = bold;
  px.dim = false;
  px.inverted = false;
  px.underlined = false;
}

// Writes ASCII string clipped to [x_clip_min, x_clip_max].
void put_text(ftxui::Screen& screen, int x, int y, const std::string& s,
              Rgb fg, Rgb bg, int x_clip_min, int x_clip_max, bool bold = false) {
  if (y < 0 || y >= screen.dimy()) return;
  int cx = x;
  for (size_t i = 0; i < s.size();) {
    // Advance one UTF-8 codepoint at a time
    const unsigned char lead = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((lead & 0xE0u) == 0xC0u) len = 2;
    else if ((lead & 0xF0u) == 0xE0u) len = 3;
    else if ((lead & 0xF8u) == 0xF0u) len = 4;
    if (i + len > s.size()) len = s.size() - i;
    if (cx >= x_clip_min && cx <= x_clip_max) {
      put_cell(screen, cx, y, s.substr(i, len), fg, bg, bold);
    }
    ++cx;
    i += len;
    if (cx > x_clip_max) break;
  }
}

size_t utf8_char_count(const std::string& s) {
  size_t n = 0;
  for (size_t i = 0; i < s.size();) {
    const unsigned char lead = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((lead & 0xE0u) == 0xC0u) len = 2;
    else if ((lead & 0xF0u) == 0xE0u) len = 3;
    else if ((lead & 0xF8u) == 0xF0u) len = 4;
    i += std::min(len, s.size() - i);
    ++n;
  }
  return n;
}

std::string pad_right_align(const std::string& s, int width) {
  const int len = static_cast<int>(utf8_char_count(s));
  if (len >= width) return s.substr(0, static_cast<size_t>(std::max(0, width)));
  return std::string(static_cast<size_t>(width - len), ' ') + s;
}

// ---------------------------------------------------------------------------
// Framed Plot Layout Descriptor (UnicodePlots.jl Border + Ticks + Legend/Colorbar)
// ---------------------------------------------------------------------------

struct FrameSpec {
  std::string title;
  std::string subtitle;
  std::string xlabel;
  std::string ylabel;
  double x_min = 0.0;
  double x_max = 1.0;
  double y_min = 0.0;
  double y_max = 1.0;
  bool show_ticks = true;
  bool show_colorbar = false;
  ColorMap colorbar_cmap = ColorMap::Plasma;
  double cb_vmin = 0.0;
  double cb_vmax = 1.0;
  std::vector<PlotLegendEntry> legend;
};

struct FrameGeometry {
  int x0 = 0, y0 = 0, cols = 0, rows = 0;
  int left_w = 0;
  int right_w = 0;
  int box_x = 0;
  int box_y = 0;
  int canvas_x = 0;
  int canvas_y = 0;
  int canvas_w = 0;
  int canvas_h = 0;
};

FrameGeometry compute_frame_geometry(int x0, int y0, int cols, int rows, const FrameSpec& spec) {
  FrameGeometry g;
  g.x0 = x0;
  g.y0 = y0;
  g.cols = cols;
  g.rows = rows;

  const bool has_title = !spec.title.empty() || !spec.subtitle.empty();
  const bool has_xlabel = !spec.xlabel.empty();
  const int top_rows = has_title ? 1 : 0;
  const int bot_rows = (spec.show_ticks ? 1 : 0) + (has_xlabel ? 1 : 0);

  int left_w = 0;
  if (spec.show_ticks) {
    const int l1 = static_cast<int>(format_axis_tick(spec.y_max).size());
    const int l2 = static_cast<int>(format_axis_tick(spec.y_min).size());
    const int l3 = static_cast<int>(format_axis_tick(0.5 * (spec.y_min + spec.y_max)).size());
    left_w = std::clamp(std::max({l1, l2, l3}) + 1, 5, 11);
    if (cols < 34) left_w = std::min(left_w, 6);
  }

  int right_w = 0;
  if (spec.show_colorbar && cols >= 34) {
    right_w = 12;  // "  ██ +1.00"
  } else if (!spec.legend.empty() && cols >= 54) {
    int max_lbl = 8;
    for (const auto& le : spec.legend) {
      max_lbl = std::max(max_lbl, static_cast<int>(le.label.size()));
    }
    right_w = std::clamp(max_lbl + 5, 12, std::min(24, cols / 3));
  }

  g.left_w = left_w;
  g.right_w = right_w;
  g.box_x = x0 + left_w;
  g.box_y = y0 + top_rows;
  const int box_w = std::max(4, cols - left_w - right_w);
  const int box_h = std::max(3, rows - top_rows - bot_rows);

  g.canvas_x = g.box_x + 1;
  g.canvas_y = g.box_y + 1;
  g.canvas_w = std::max(2, box_w - 2);
  g.canvas_h = std::max(1, box_h - 2);
  return g;
}

void draw_frame_chrome(ftxui::Screen& screen, const FrameGeometry& g,
                       const FrameSpec& spec, const TuiPalette& pal) {
  const int x_end = g.x0 + g.cols - 1;
  const int y_end = g.y0 + g.rows - 1;

  // Clear full region background cleanly
  for (int y = g.y0; y <= y_end; ++y) {
    for (int x = g.x0; x <= x_end; ++x) {
      put_cell(screen, x, y, " ", pal.text, pal.bg_child, false);
    }
  }

  // 1. Title & Subtitle row
  if (!spec.title.empty() || !spec.subtitle.empty()) {
    const int ty = g.y0;
    const int avail = g.canvas_w + 2;
    const int tlen = static_cast<int>(utf8_char_count(spec.title));
    const int tx = g.box_x + std::max(0, (avail - tlen) / 2);
    put_text(screen, tx, ty, spec.title, pal.accent, pal.bg_child, g.x0, x_end, true);
    if (!spec.subtitle.empty()) {
      const int slen = static_cast<int>(utf8_char_count(spec.subtitle));
      const int sx = x_end - slen;
      if (sx > tx + tlen + 1) {
        put_text(screen, sx, ty, spec.subtitle, pal.text_dim, pal.bg_child, g.x0, x_end, false);
      }
    }
  }

  // 2. Solid Unicode box-drawing border (┌─┐ │ └─┘)
  const int bx0 = g.box_x;
  const int by0 = g.box_y;
  const int bx1 = g.canvas_x + g.canvas_w;
  const int by1 = g.canvas_y + g.canvas_h;

  put_cell(screen, bx0, by0, "\xE2\x94\x8C", pal.border, pal.bg_child);  // ┌
  put_cell(screen, bx1, by0, "\xE2\x94\x90", pal.border, pal.bg_child);  // ┐
  put_cell(screen, bx0, by1, "\xE2\x94\x94", pal.border, pal.bg_child);  // └
  put_cell(screen, bx1, by1, "\xE2\x94\x98", pal.border, pal.bg_child);  // ┘
  for (int x = bx0 + 1; x < bx1; ++x) {
    put_cell(screen, x, by0, "\xE2\x94\x80", pal.border, pal.bg_child);  // ─
    put_cell(screen, x, by1, "\xE2\x94\x80", pal.border, pal.bg_child);  // ─
  }
  for (int y = by0 + 1; y < by1; ++y) {
    put_cell(screen, bx0, y, "\xE2\x94\x82", pal.border, pal.bg_child);  // │
    put_cell(screen, bx1, y, "\xE2\x94\x82", pal.border, pal.bg_child);  // │
  }

  // 3. Y-axis ticks & label
  if (spec.show_ticks && g.left_w > 1) {
    const int tw = g.left_w - 1;
    put_text(screen, g.x0, g.canvas_y, pad_right_align(format_axis_tick(spec.y_max), tw),
             pal.text_dim, pal.bg_child, g.x0, bx0 - 1);
    if (g.canvas_h >= 5) {
      const int mid_y = g.canvas_y + g.canvas_h / 2;
      put_text(screen, g.x0, mid_y,
               pad_right_align(format_axis_tick(0.5 * (spec.y_min + spec.y_max)), tw),
               pal.text_dim, pal.bg_child, g.x0, bx0 - 1);
    }
    if (g.canvas_h >= 2) {
      put_text(screen, g.x0, g.canvas_y + g.canvas_h - 1,
               pad_right_align(format_axis_tick(spec.y_min), tw),
               pal.text_dim, pal.bg_child, g.x0, bx0 - 1);
    }
    if (!spec.ylabel.empty() && by0 >= g.y0) {
      const std::string yl = spec.ylabel.substr(0, static_cast<size_t>(std::max(1, tw)));
      put_text(screen, g.x0, by0, pad_right_align(yl, tw),
               pal.secondary, pal.bg_child, g.x0, bx0 - 1);
    }
  }

  // 4. X-axis ticks & centered X-label
  int next_y = by1 + 1;
  if (spec.show_ticks && next_y <= y_end) {
    const std::string s_min = format_axis_tick(spec.x_min);
    const std::string s_mid = format_axis_tick(0.5 * (spec.x_min + spec.x_max));
    const std::string s_max = format_axis_tick(spec.x_max);
    put_text(screen, g.canvas_x, next_y, s_min, pal.text_dim, pal.bg_child, g.x0, x_end);
    const int rx = g.canvas_x + g.canvas_w - static_cast<int>(s_max.size());
    if (rx > g.canvas_x + static_cast<int>(s_min.size()) + 1) {
      put_text(screen, rx, next_y, s_max, pal.text_dim, pal.bg_child, g.x0, x_end);
    }
    const int mx = g.canvas_x + (g.canvas_w - static_cast<int>(s_mid.size())) / 2;
    if (g.canvas_w >= 24 && mx > g.canvas_x + static_cast<int>(s_min.size()) + 1 &&
        mx + static_cast<int>(s_mid.size()) + 1 < rx) {
      put_text(screen, mx, next_y, s_mid, pal.text_dim, pal.bg_child, g.x0, x_end);
    }
    ++next_y;
  }
  if (!spec.xlabel.empty() && next_y <= y_end) {
    const int xl_len = static_cast<int>(utf8_char_count(spec.xlabel));
    const int xl_x = g.canvas_x + std::max(0, (g.canvas_w - xl_len) / 2);
    put_text(screen, xl_x, next_y, spec.xlabel, pal.secondary, pal.bg_child, g.x0, x_end);
  }

  // 5. Right-side Colorbar OR Legend
  const int rx0 = bx1 + 2;
  if (spec.show_colorbar && g.right_w >= 8 && rx0 + 4 <= x_end) {
    const int bar_h = std::max(1, g.canvas_h);
    for (int r = 0; r < bar_h; ++r) {
      const float t_top = 1.0f - (2.0f * r) / std::max(1.0f, 2.0f * bar_h - 1.0f);
      const float t_bot = 1.0f - (2.0f * r + 1.0f) / std::max(1.0f, 2.0f * bar_h - 1.0f);
      const Rgb c_top = sample_colormap(spec.colorbar_cmap, t_top);
      const Rgb c_bot = sample_colormap(spec.colorbar_cmap, t_bot);
      put_cell(screen, rx0, g.canvas_y + r, "\xE2\x96\x80", c_top, c_bot);
      put_cell(screen, rx0 + 1, g.canvas_y + r, "\xE2\x96\x80", c_top, c_bot);
    }
    put_text(screen, rx0 + 3, g.canvas_y, format_axis_tick(spec.cb_vmax),
             pal.text, pal.bg_child, rx0 + 3, x_end);
    if (bar_h >= 5) {
      put_text(screen, rx0 + 3, g.canvas_y + bar_h / 2,
               format_axis_tick(0.5 * (spec.cb_vmin + spec.cb_vmax)),
               pal.text_dim, pal.bg_child, rx0 + 3, x_end);
    }
    if (bar_h >= 2) {
      put_text(screen, rx0 + 3, g.canvas_y + bar_h - 1, format_axis_tick(spec.cb_vmin),
               pal.text, pal.bg_child, rx0 + 3, x_end);
    }
  } else if (!spec.legend.empty() && g.right_w >= 8 && rx0 < x_end) {
    const int max_rows = std::min<int>(static_cast<int>(spec.legend.size()), g.canvas_h);
    for (int i = 0; i < max_rows; ++i) {
      const auto& le = spec.legend[static_cast<size_t>(i)];
      const int ly = g.canvas_y + i;
      put_text(screen, rx0, ly, le.symbol, le.color, pal.bg_child, rx0, x_end, true);
      const int sym_w = static_cast<int>(utf8_char_count(le.symbol));
      put_text(screen, rx0 + sym_w + 1, ly, le.label, pal.text, pal.bg_child, rx0, x_end, false);
    }
  }
}

void blit_braille_to_screen(ftxui::Screen& screen, const BrailleCanvas& bc, int cx0, int cy0) {
  const Rgb bg = bc.background();
  for (int cy = 0; cy < bc.height_chars(); ++cy) {
    for (int cx = 0; cx < bc.width_chars(); ++cx) {
      const auto& cell = bc.cell(cx, cy);
      if (!cell.glyph.empty()) {
        put_cell(screen, cx0 + cx, cy0 + cy, cell.glyph, cell.glyph_fg, bg, cell.glyph_bold);
      } else if (cell.mask != 0u) {
        put_cell(screen, cx0 + cx, cy0 + cy, encode_utf8(0x2800u | cell.mask), cell.fg, bg, false);
      } else {
        put_cell(screen, cx0 + cx, cy0 + cy, " ", bg, bg, false);
      }
    }
  }
}

void blit_heatmap_to_screen(ftxui::Screen& screen, const HeatmapCanvas& hc, int cx0, int cy0) {
  for (int cy = 0; cy < hc.height_chars(); ++cy) {
    for (int cx = 0; cx < hc.width_chars(); ++cx) {
      put_cell(screen, cx0 + cx, cy0 + cy, "\xE2\x96\x80",
               hc.top_rgb(cx, cy), hc.bot_rgb(cx, cy), false);
    }
  }
}

// Generic responsive FTXUI Node delegating rendering to a lambda receiving exact Box coords.
class CustomPlotNode final : public ftxui::Node {
 public:
  using RenderFn = std::function<void(ftxui::Screen&, int x0, int y0, int cols, int rows)>;

  CustomPlotNode(int min_cols, int min_rows, RenderFn fn)
      : min_cols_(min_cols), min_rows_(min_rows), fn_(std::move(fn)) {}

  void ComputeRequirement() override {
    requirement_.min_x = std::max(12, min_cols_);
    requirement_.min_y = std::max(6, min_rows_);
    requirement_.flex_grow_x = 1;
    requirement_.flex_grow_y = 1;
    requirement_.flex_shrink_x = 1;
    requirement_.flex_shrink_y = 1;
  }

  void Render(ftxui::Screen& screen) override {
    const int x0 = std::max(0, box_.x_min);
    const int y0 = std::max(0, box_.y_min);
    const int x1 = std::min(screen.dimx() - 1, box_.x_max);
    const int y1 = std::min(screen.dimy() - 1, box_.y_max);
    const int cols = x1 - x0 + 1;
    const int rows = y1 - y0 + 1;
    if (cols < 6 || rows < 4) return;
    if (fn_) fn_(screen, x0, y0, cols, rows);
  }

 private:
  int min_cols_ = 28;
  int min_rows_ = 10;
  RenderFn fn_;
};

ftxui::Element make_custom_plot_node(int min_cols, int min_rows, CustomPlotNode::RenderFn fn) {
  return std::make_shared<CustomPlotNode>(min_cols, min_rows, std::move(fn));
}

// 3D rotation helper for 2D orthographic brain projection
struct Vec3f {
  float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct BrainOrthoProj {
  float ux = 1, uy = 0, uz = 0;  // screen-right unit vector
  float vx = 0, vy = 1, vz = 0;  // screen-up unit vector
  float fx = 0, fy = 0, fz = 1;  // camera-forward unit vector (toward viewer)
  float scale = 1.0f;
  float cx = 0, cy = 0, cz = 0;
  float half_w = 1.0f;
  float half_h = 1.0f;
  float aspect = 1.0f;

  void project(float x, float y, float z, float& sx, float& sy, float& depth) const {
    const float dx = x - cx;
    const float dy = y - cy;
    const float dz = z - cz;
    const float rx = dx * ux + dy * uy + dz * uz;
    const float ry = dx * vx + dy * vy + dz * vz;
    depth = dx * fx + dy * fy + dz * fz;
    sx = half_w + rx * scale;
    sy = half_h - ry * scale * aspect;
  }
};

BrainOrthoProj build_brain_ortho(const SoftBrainCamera& cam, float cx, float cy, float cz,
                                 float radius, int pw, int ph) {
  BrainOrthoProj p;
  p.cx = cx;
  p.cy = cy;
  p.cz = cz;
  p.half_w = 0.5f * static_cast<float>(pw - 1);
  p.half_h = 0.5f * static_cast<float>(ph - 1);
  p.aspect = 1.0f;  // Braille 2x4 subpixels are roughly 1:1 square

  const float yaw = cam.yaw_deg * static_cast<float>(kPiD / 180.0);
  const float pitch = std::clamp(cam.pitch_deg, -85.0f, 85.0f) * static_cast<float>(kPiD / 180.0);

  // Direction from center toward camera (Z-up brain space)
  p.fx = std::cos(pitch) * std::cos(yaw);
  p.fy = std::cos(pitch) * std::sin(yaw);
  p.fz = std::sin(pitch);

  // Right = cross(world_up=(0,0,1), forward) normalized -> actually cross(forward, up) for RH
  // World up = (0, 0, 1). Viewer looks along -f. Screen right = cross(-f, up) = (-fy, fx, 0).
  float rx = -p.fy;
  float ry = p.fx;
  float rz = 0.0f;
  const float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (rl > 1e-5f) {
    p.ux = rx / rl;
    p.uy = ry / rl;
    p.uz = rz / rl;
  } else {
    p.ux = 1.0f; p.uy = 0.0f; p.uz = 0.0f;
  }
  // Screen up = cross(f, u)
  p.vx = p.fy * p.uz - p.fz * p.uy;
  p.vy = p.fz * p.ux - p.fx * p.uz;
  p.vz = p.fx * p.uy - p.fy * p.ux;
  const float vl = std::sqrt(p.vx * p.vx + p.vy * p.vy + p.vz * p.vz) + 1e-6f;
  p.vx /= vl; p.vy /= vl; p.vz /= vl;

  const float zoom_fac = 220.0f / std::clamp(cam.distance, 45.0f, 600.0f);
  const float fit = 0.44f * static_cast<float>(std::min(pw, ph));
  p.scale = (fit / std::max(1.0f, radius)) * zoom_fac;
  return p;
}

}  // namespace

// ---------------------------------------------------------------------------
// Utility Formatter
// ---------------------------------------------------------------------------

std::string format_axis_tick(double v) {
  if (!std::isfinite(v)) return "NaN";
  if (std::fabs(v) < 1e-12) return "0";
  char buf[32];
  const double av = std::fabs(v);
  if (av >= 1e4 || av < 1e-2) {
    std::snprintf(buf, sizeof(buf), "%.2g", v);
  } else if (av >= 100.0) {
    std::snprintf(buf, sizeof(buf), "%.0f", v);
  } else if (av >= 10.0) {
    std::snprintf(buf, sizeof(buf), "%.1f", v);
  } else {
    std::snprintf(buf, sizeof(buf), "%.2f", v);
  }
  std::string s(buf);
  // Strip trailing ".00" / ".0" on non-scientific decimals
  if (s.find('e') == std::string::npos && s.find('E') == std::string::npos &&
      s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
  }
  if (s == "-0") s = "0";
  return s;
}

// ---------------------------------------------------------------------------
// BrailleCanvas
// ---------------------------------------------------------------------------

BrailleCanvas::BrailleCanvas(int width_chars, int height_chars, Rgb bg) {
  resize(width_chars, height_chars, bg);
}

void BrailleCanvas::resize(int width_chars, int height_chars, Rgb bg) {
  w_chars_ = std::max(1, width_chars);
  h_chars_ = std::max(1, height_chars);
  bg_ = bg;
  cells_.assign(static_cast<size_t>(w_chars_) * static_cast<size_t>(h_chars_), BrailleCell{});
}

void BrailleCanvas::set_pixel(int px, int py, Rgb col, uint8_t priority) {
  if (px < 0 || py < 0 || px >= pixel_width() || py >= pixel_height()) return;
  const int cx = px / 2;
  const int cy = py / 4;
  const int sx = px % 2;
  const int sy = py % 4;
  auto& cell = cells_[static_cast<size_t>(cy) * static_cast<size_t>(w_chars_) + static_cast<size_t>(cx)];
  cell.mask |= kBrailleDot[sy][sx];
  if (priority >= cell.priority) {
    cell.fg = col;
    cell.priority = priority;
  }
}

void BrailleCanvas::draw_line(double x0, double y0, double x1, double y1, Rgb col, uint8_t priority) {
  double cx0 = 0, cy0 = 0, cx1 = 0, cy1 = 0;
  if (!clip_segment(x0, y0, x1, y1,
                    0.0, 0.0,
                    static_cast<double>(pixel_width() - 1),
                    static_cast<double>(pixel_height() - 1),
                    cx0, cy0, cx1, cy1)) {
    return;
  }
  int ix0 = static_cast<int>(std::llround(cx0));
  int iy0 = static_cast<int>(std::llround(cy0));
  const int ix1 = static_cast<int>(std::llround(cx1));
  const int iy1 = static_cast<int>(std::llround(cy1));
  const int dx = std::abs(ix1 - ix0);
  const int dy = -std::abs(iy1 - iy0);
  const int sx = ix0 < ix1 ? 1 : -1;
  const int sy = iy0 < iy1 ? 1 : -1;
  int err = dx + dy;
  for (int guard = 0; guard < pixel_width() + pixel_height() + 8; ++guard) {
    set_pixel(ix0, iy0, col, priority);
    if (ix0 == ix1 && iy0 == iy1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) { err += dy; ix0 += sx; }
    if (e2 <= dx) { err += dx; iy0 += sy; }
  }
}

void BrailleCanvas::draw_dashed_line(double x0, double y0, double x1, double y1, Rgb col,
                                     int dash_px, int gap_px, uint8_t priority) {
  double cx0 = 0, cy0 = 0, cx1 = 0, cy1 = 0;
  if (!clip_segment(x0, y0, x1, y1,
                    0.0, 0.0,
                    static_cast<double>(pixel_width() - 1),
                    static_cast<double>(pixel_height() - 1),
                    cx0, cy0, cx1, cy1)) {
    return;
  }
  const int period = std::max(2, dash_px + gap_px);
  const double ddx = cx1 - cx0;
  const double ddy = cy1 - cy0;
  const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(ddx, ddy))));
  for (int i = 0; i <= steps; ++i) {
    if ((i % period) < dash_px) {
      const double t = static_cast<double>(i) / static_cast<double>(steps);
      set_pixel(static_cast<int>(std::llround(cx0 + ddx * t)),
                static_cast<int>(std::llround(cy0 + ddy * t)),
                col, priority);
    }
  }
}

void BrailleCanvas::draw_arrow(double x0, double y0, double x1, double y1, Rgb col, uint8_t priority) {
  draw_line(x0, y0, x1, y1, col, priority);
  const double dx = x1 - x0;
  const double dy = y1 - y0;
  const double len = std::hypot(dx, dy);
  if (len < 2.2) return;
  const double ux = dx / len;
  const double uy = dy / len;
  const double head = std::min(2.6, len * 0.42);
  // Two barbs at +/- 30 degrees back from tip
  const double ca = 0.866, sa = 0.5;
  const double bx1 = x1 - head * (ux * ca - uy * sa);
  const double by1 = y1 - head * (uy * ca + ux * sa);
  const double bx2 = x1 - head * (ux * ca + uy * sa);
  const double by2 = y1 - head * (uy * ca - ux * sa);
  draw_line(x1, y1, bx1, by1, col, priority);
  draw_line(x1, y1, bx2, by2, col, priority);
}

void BrailleCanvas::draw_vertical_rule(int px, Rgb col, bool dashed, uint8_t priority) {
  if (px < 0 || px >= pixel_width()) return;
  for (int py = 0; py < pixel_height(); ++py) {
    if (!dashed || (py % 4) < 2) set_pixel(px, py, col, priority);
  }
}

void BrailleCanvas::draw_horizontal_rule(int py, Rgb col, bool dashed, uint8_t priority) {
  if (py < 0 || py >= pixel_height()) return;
  for (int px = 0; px < pixel_width(); ++px) {
    if (!dashed || (px % 4) < 2) set_pixel(px, py, col, priority);
  }
}

void BrailleCanvas::set_glyph(int cx, int cy, const std::string& utf8_glyph, Rgb col,
                              bool bold, uint8_t priority) {
  if (cx < 0 || cy < 0 || cx >= w_chars_ || cy >= h_chars_) return;
  auto& cell = cells_[static_cast<size_t>(cy) * static_cast<size_t>(w_chars_) + static_cast<size_t>(cx)];
  if (priority >= cell.glyph_priority) {
    cell.glyph = utf8_glyph;
    cell.glyph_fg = col;
    cell.glyph_bold = bold;
    cell.glyph_priority = priority;
  }
}

void BrailleCanvas::draw_text_overlay(int cx, int cy, const std::string& ascii_text, Rgb col,
                                      bool bold, uint8_t priority) {
  if (cy < 0 || cy >= h_chars_) return;
  for (size_t i = 0; i < ascii_text.size(); ++i) {
    const int x = cx + static_cast<int>(i);
    if (x >= 0 && x < w_chars_) {
      set_glyph(x, cy, std::string(1, ascii_text[i]), col, bold, priority);
    }
  }
}

void BrailleCanvas::draw_marker(int px, int py, const std::string& shape, Rgb col,
                                const std::string& label, uint8_t priority) {
  if (px < 0 || py < 0 || px >= pixel_width() || py >= pixel_height()) return;
  const int cx = px / 2;
  const int cy = py / 4;
  set_glyph(cx, cy, marker_glyph_for_shape(shape), col, true, priority);
  if (!label.empty()) {
    const std::string tag = label.substr(0, 6);
    int lx = cx + 1;
    if (lx + static_cast<int>(tag.size()) > w_chars_) {
      lx = std::max(0, cx - static_cast<int>(tag.size()));
    }
    draw_text_overlay(lx, cy, tag, col, false, static_cast<uint8_t>(std::max(1, int(priority) - 1)));
  }
}

const BrailleCell& BrailleCanvas::cell(int cx, int cy) const {
  return cells_[static_cast<size_t>(cy) * static_cast<size_t>(w_chars_) + static_cast<size_t>(cx)];
}

std::string BrailleCanvas::cell_utf8(int cx, int cy) const {
  const auto& c = cell(cx, cy);
  if (!c.glyph.empty()) return c.glyph;
  return encode_utf8(0x2800u | c.mask);
}

// ---------------------------------------------------------------------------
// HeatmapCanvas
// ---------------------------------------------------------------------------

HeatmapCanvas::HeatmapCanvas(int width_chars, int height_chars, Rgb bg) {
  resize(width_chars, height_chars, bg);
}

void HeatmapCanvas::resize(int width_chars, int height_chars, Rgb bg) {
  w_chars_ = std::max(1, width_chars);
  h_chars_ = std::max(1, height_chars);
  bg_ = bg;
  pixels_.assign(static_cast<size_t>(w_chars_) * static_cast<size_t>(h_chars_ * 2), bg);
}

void HeatmapCanvas::set_pixel(int px, int py, Rgb col) {
  if (px < 0 || py < 0 || px >= pixel_width() || py >= pixel_height()) return;
  pixels_[static_cast<size_t>(py) * static_cast<size_t>(w_chars_) + static_cast<size_t>(px)] = col;
}

void HeatmapCanvas::fill_matrix(const double* data, int rows, int cols,
                                ColorMap cmap, double vmin, double vmax, bool flip_y) {
  if (!data || rows <= 0 || cols <= 0 || w_chars_ <= 0 || h_chars_ <= 0) return;
  const double span = (std::isfinite(vmax - vmin) && vmax > vmin) ? (vmax - vmin) : 1.0;
  const int ph = pixel_height();
  const int pw = pixel_width();
  for (int py = 0; py < ph; ++py) {
    const int src_r_raw = std::clamp((py * rows) / std::max(1, ph), 0, rows - 1);
    const int src_r = flip_y ? (rows - 1 - src_r_raw) : src_r_raw;
    for (int px = 0; px < pw; ++px) {
      const int src_c = std::clamp((px * cols) / std::max(1, pw), 0, cols - 1);
      const double v = data[static_cast<size_t>(src_r) * static_cast<size_t>(cols) + static_cast<size_t>(src_c)];
      if (!std::isfinite(v)) {
        set_pixel(px, py, bg_);
      } else {
        const float t = static_cast<float>(std::clamp((v - vmin) / span, 0.0, 1.0));
        set_pixel(px, py, sample_colormap(cmap, t));
      }
    }
  }
}

Rgb HeatmapCanvas::top_rgb(int cx, int cy) const {
  return pixels_[static_cast<size_t>(cy * 2) * static_cast<size_t>(w_chars_) + static_cast<size_t>(cx)];
}

Rgb HeatmapCanvas::bot_rgb(int cx, int cy) const {
  return pixels_[static_cast<size_t>(cy * 2 + 1) * static_cast<size_t>(w_chars_) + static_cast<size_t>(cx)];
}

// ---------------------------------------------------------------------------
// 1. Generic tvb::workbench::Plot2DScene Renderer (Curves, Arrows, Markers, Heatmaps)
// ---------------------------------------------------------------------------

ftxui::Element make_plot2d_scene_element(tvb::workbench::Plot2DScene scene,
                                         const TuiPalette& pal,
                                         int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [scene = std::move(scene), pal](ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        const double xmin = std::isfinite(scene.x_min) ? scene.x_min : -1.0;
        const double xmax = (std::isfinite(scene.x_max) && scene.x_max > xmin) ? scene.x_max : (xmin + 1.0);
        const double ymin = std::isfinite(scene.y_min) ? scene.y_min : -1.0;
        const double ymax = (std::isfinite(scene.y_max) && scene.y_max > ymin) ? scene.y_max : (ymin + 1.0);

        FrameSpec fspec;
        fspec.title = scene.title.empty() ? "PLOT" : scene.title;
        fspec.xlabel = scene.x_label;
        fspec.ylabel = scene.y_label;
        fspec.x_min = xmin;
        fspec.x_max = xmax;
        fspec.y_min = ymin;
        fspec.y_max = ymax;
        fspec.show_ticks = true;

        // Collect concise deduplicated legend entries from polylines + markers
        auto add_leg = [&](const std::string& sym, const std::string& lbl, Rgb col) {
          if (lbl.empty() || fspec.legend.size() >= 10u) return;
          for (const auto& e : fspec.legend) {
            if (e.label == lbl) return;
          }
          fspec.legend.push_back({sym, lbl.substr(0, 18), col});
        };
        const bool valid_hm = scene.has_heatmap && scene.heatmap.rows > 0 && scene.heatmap.cols > 0 &&
                              scene.heatmap.values.size() >=
                                  static_cast<size_t>(scene.heatmap.rows) *
                                      static_cast<size_t>(scene.heatmap.cols);
        if (valid_hm) {
          for (const auto& m : scene.markers) {
            if (m.label.empty() || m.tag == "label_mean" || m.tag == "label_truth") continue;
            const Rgb mcol = unpack_rgba_u32(m.color_rgba, pal.secondary);
            add_leg(marker_glyph_for_shape(m.shape), m.label, mcol);
          }
          fspec.show_colorbar = true;
          fspec.colorbar_cmap = scene.heatmap.diverging ? ColorMap::Diverging : ColorMap::Plasma;
          fspec.cb_vmin = scene.heatmap.vmin;
          fspec.cb_vmax = scene.heatmap.vmax;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
          draw_frame_chrome(screen, g, fspec, pal);
          HeatmapCanvas hc(g.canvas_w, g.canvas_h, pal.bg_child);
          hc.fill_matrix(scene.heatmap.values.data(), scene.heatmap.rows, scene.heatmap.cols,
                         fspec.colorbar_cmap, fspec.cb_vmin, fspec.cb_vmax, false);
          blit_heatmap_to_screen(screen, hc, g.canvas_x, g.canvas_y);
          return;
        }
        for (size_t i = 0; i < scene.polylines.size(); ++i) {
          const auto& pl = scene.polylines[i];
          const Rgb col = unpack_rgba_u32(pl.color_rgba, series_color(static_cast<int>(i), pal));
          add_leg(pl.dashed ? "\xE2\x95\x8C\xE2\x95\x8C" : "\xE2\x94\x80\xE2\x94\x80", pl.label, col);
        }
        for (const auto& m : scene.markers) {
          const Rgb col = unpack_rgba_u32(m.color_rgba, pal.secondary);
          add_leg(marker_glyph_for_shape(m.shape), m.label, col);
        }

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width();
        const int ph = bc.pixel_height();
        auto map_x = [&](double x) {
          return ((x - xmin) / (xmax - xmin)) * static_cast<double>(pw - 1);
        };
        auto map_y = [&](double y) {
          return (1.0 - (y - ymin) / (ymax - ymin)) * static_cast<double>(ph - 1);
        };

        // Faint origin axes (UnicodePlots.jl hallmark!)
        const Rgb axis_col = scale_rgb(pal.border, 0.85f);
        if (xmin < 0.0 && xmax > 0.0) {
          bc.draw_vertical_rule(static_cast<int>(std::llround(map_x(0.0))), axis_col, true, 0);
        }
        if (ymin < 0.0 && ymax > 0.0) {
          bc.draw_horizontal_rule(static_cast<int>(std::llround(map_y(0.0))), axis_col, true, 0);
        }

        // 1. Vector field arrows (dimmed priority 1; adaptively decimated for terminal readability)
        const double sx = 0.026 * (xmax - xmin);
        const double sy = 0.026 * (ymax - ymin);
        const Rgb arrow_col = lerp_rgb(pal.bg_child, pal.text_dim, 0.62f);
        // If arrows come from an NxN grid (e.g., 16x16 = 256), stride every 2nd row/col
        // when canvas is modest so nullclines, separatrices, and equilibria read cleanly.
        const size_t n_arr = scene.arrows.size();
        const int grid_side = static_cast<int>(std::llround(std::sqrt(static_cast<double>(n_arr))));
        const bool is_sq_grid = (grid_side > 10 &&
                                 static_cast<size_t>(grid_side) * static_cast<size_t>(grid_side) == n_arr);
        const int grid_stride = (is_sq_grid && g.canvas_w < 110) ? 2 : 1;
        for (size_t ai = 0; ai < n_arr; ++ai) {
          if (grid_stride > 1) {
            const int gr = static_cast<int>(ai) / grid_side;
            const int gc = static_cast<int>(ai) % grid_side;
            if ((gr % grid_stride) != 0 || (gc % grid_stride) != 0) continue;
          }
          const auto& a = scene.arrows[ai];
          if (!std::isfinite(a.x) || !std::isfinite(a.y) ||
              !std::isfinite(a.dx) || !std::isfinite(a.dy)) {
            continue;
          }
          bc.draw_arrow(map_x(a.x), map_y(a.y),
                        map_x(a.x + a.dx * sx), map_y(a.y + a.dy * sy),
                        arrow_col, 1);
        }

        // 2. Polylines (solid = priority 2, dashed = priority 2 with crisp pixel dash cadence)
        for (size_t idx = 0; idx < scene.polylines.size(); ++idx) {
          const auto& pl = scene.polylines[idx];
          if (pl.xs.size() < 2u || pl.xs.size() != pl.ys.size()) continue;
          const Rgb col = unpack_rgba_u32(pl.color_rgba, series_color(static_cast<int>(idx), pal));
          for (size_t i = 0; i + 1 < pl.xs.size(); ++i) {
            if (!std::isfinite(pl.xs[i]) || !std::isfinite(pl.ys[i]) ||
                !std::isfinite(pl.xs[i + 1]) || !std::isfinite(pl.ys[i + 1])) {
              continue;
            }
            const double px0 = map_x(pl.xs[i]), py0 = map_y(pl.ys[i]);
            const double px1 = map_x(pl.xs[i + 1]), py1 = map_y(pl.ys[i + 1]);
            if (pl.dashed) {
              bc.draw_dashed_line(px0, py0, px1, py1, col, 3, 3, 2);
            } else {
              bc.draw_line(px0, py0, px1, py1, col, 2);
            }
          }
        }

        // 3. Markers (equilibria, saddle points, LP/HB/CP/BT/GH bifurcations)
        for (const auto& m : scene.markers) {
          if (!std::isfinite(m.x) || !std::isfinite(m.y)) continue;
          const int mx = static_cast<int>(std::llround(map_x(m.x)));
          const int my = static_cast<int>(std::llround(map_y(m.y)));
          const Rgb col = unpack_rgba_u32(m.color_rgba, pal.secondary);
          bc.draw_marker(mx, my, m.shape, col, m.label, 5);
        }

        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 2. Multi-Channel TimeSeries Braille Oscilloscope
// ---------------------------------------------------------------------------

ftxui::Element make_timeseries_element(const TimeSeriesData& ts,
                                       int ch_offset, int max_ch, int scrub_t,
                                       const TuiPalette& pal,
                                       int min_cols, int min_rows) {
  // Snapshot compact channel slices needed for rendering (safe across frames)
  const int64_t T = ts.shape[0];
  const int64_t SV = std::max<int64_t>(1, ts.shape[1]);
  const int64_t R = std::max<int64_t>(1, ts.shape[2]);
  const int64_t M = std::max<int64_t>(1, ts.shape[3]);
  const int start_ch = std::clamp(ch_offset, 0, static_cast<int>(std::max<int64_t>(0, R - 1)));
  const int n_ch = std::clamp(max_ch, 1, static_cast<int>(R - start_ch));
  const double dt = (std::isfinite(ts.sample_period) && ts.sample_period > 0.0) ? ts.sample_period : 1.0;

  std::vector<std::vector<double>> traces;
  std::vector<std::string> labels;
  if (T > 1 && !ts.data.empty()) {
    traces.resize(static_cast<size_t>(n_ch));
    labels.resize(static_cast<size_t>(n_ch));
    const int64_t stride_t = SV * R * M;
    const int64_t stride_r = M;
    for (int c = 0; c < n_ch; ++c) {
      const int ch = start_ch + c;
      labels[static_cast<size_t>(c)] = "CH" + std::to_string(ch);
      auto& tr = traces[static_cast<size_t>(c)];
      tr.resize(static_cast<size_t>(T), 0.0);
      for (int64_t t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t * stride_t + ch * stride_r);
        if (idx < ts.data.size() && std::isfinite(ts.data[idx])) {
          tr[static_cast<size_t>(t)] = static_cast<double>(ts.data[idx]);
        }
      }
    }
  }
  const std::string title = "TIMESERIES // " + ts.title;

  return make_custom_plot_node(
      min_cols, min_rows,
      [traces = std::move(traces), labels = std::move(labels), title, T, dt, scrub_t, pal](
          ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        if (traces.empty() || T < 2) {
          FrameSpec fs;
          fs.title = title;
          fs.show_ticks = false;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fs);
          draw_frame_chrome(screen, g, fs, pal);
          put_text(screen, g.canvas_x + 2, g.canvas_y + g.canvas_h / 2,
                   "EMPTY TIMESERIES", pal.text_dim, pal.bg_child, g.canvas_x, g.canvas_x + g.canvas_w - 1);
          return;
        }

        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for (const auto& tr : traces) {
          for (double v : tr) {
            if (std::isfinite(v)) {
              vmin = std::min(vmin, v);
              vmax = std::max(vmax, v);
            }
          }
        }
        if (!std::isfinite(vmin) || !std::isfinite(vmax)) { vmin = -1.0; vmax = 1.0; }
        if (vmax - vmin < 1e-9) { vmin -= 0.5; vmax += 0.5; }
        const double pad = 0.06 * (vmax - vmin);
        vmin -= pad;
        vmax += pad;

        FrameSpec fspec;
        fspec.title = title;
        fspec.subtitle = std::to_string(T) + " pts";
        fspec.xlabel = "time (ms)";
        fspec.ylabel = "amp";
        fspec.x_min = 0.0;
        fspec.x_max = static_cast<double>(T - 1) * dt;
        fspec.y_min = vmin;
        fspec.y_max = vmax;
        fspec.show_ticks = true;
        for (size_t c = 0; c < labels.size(); ++c) {
          fspec.legend.push_back({"\xE2\x94\x80\xE2\x94\x80", labels[c],
                                  series_color(static_cast<int>(c), pal)});
        }

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width();
        const int ph = bc.pixel_height();
        if (vmin < 0.0 && vmax > 0.0) {
          const int zy = static_cast<int>(std::llround((1.0 - (0.0 - vmin) / (vmax - vmin)) * (ph - 1)));
          bc.draw_horizontal_rule(zy, scale_rgb(pal.border, 0.8f), true, 0);
        }

        const int64_t step = std::max<int64_t>(1, T / std::max(1, pw * 2));
        for (size_t c = 0; c < traces.size(); ++c) {
          const auto& tr = traces[c];
          const Rgb col = series_color(static_cast<int>(c), pal);
          double prev_x = 0.0;
          double prev_y = (1.0 - (tr[0] - vmin) / (vmax - vmin)) * static_cast<double>(ph - 1);
          for (int64_t t = step; t < T; t += step) {
            const double nx = (static_cast<double>(t) / static_cast<double>(T - 1)) * static_cast<double>(pw - 1);
            const double ny = (1.0 - (tr[static_cast<size_t>(t)] - vmin) / (vmax - vmin)) * static_cast<double>(ph - 1);
            bc.draw_line(prev_x, prev_y, nx, ny, col, 2);
            prev_x = nx;
            prev_y = ny;
          }
        }

        if (scrub_t >= 0 && scrub_t < T) {
          const int sx = static_cast<int>(std::llround(
              (static_cast<double>(scrub_t) / static_cast<double>(T - 1)) * static_cast<double>(pw - 1)));
          bc.draw_vertical_rule(sx, pal.warn, false, 3);
        }

        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 3. Live Streaming Oscilloscope
// ---------------------------------------------------------------------------

ftxui::Element make_live_oscilloscope_element(const app::LivePreviewSnapshot& snap,
                                              const TuiPalette& pal,
                                              int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [snap, pal](ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        const int T = snap.n_time;
        const int C = snap.n_chan;
        if (T < 2 || C <= 0 ||
            snap.trace_samples.size() < static_cast<size_t>(T) * static_cast<size_t>(C)) {
          FrameSpec fs;
          fs.title = "LIVE OSCILLOSCOPE";
          fs.show_ticks = false;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fs);
          draw_frame_chrome(screen, g, fs, pal);
          put_text(screen, g.canvas_x + 2, g.canvas_y + g.canvas_h / 2,
                   "STREAMING SIMULATION...", pal.accent, pal.bg_child, g.canvas_x, g.canvas_x + g.canvas_w - 1);
          return;
        }
        const int show_c = std::min(C, 6);
        double vmin = std::numeric_limits<double>::infinity();
        double vmax = -std::numeric_limits<double>::infinity();
        for (int t = 0; t < T; ++t) {
          for (int c = 0; c < show_c; ++c) {
            const double v = snap.trace_samples[static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(c)];
            if (std::isfinite(v)) { vmin = std::min(vmin, v); vmax = std::max(vmax, v); }
          }
        }
        if (!std::isfinite(vmin) || vmax - vmin < 1e-9) { vmin = -1.0; vmax = 1.0; }

        FrameSpec fspec;
        fspec.title = "LIVE STREAM OSCILLOSCOPE";
        fspec.xlabel = "time (ms)";
        fspec.ylabel = "val";
        fspec.x_min = 0.0;
        const double dt = (std::isfinite(snap.dt_ms) && snap.dt_ms > 0.0) ? snap.dt_ms : 1.0;
        fspec.x_max = std::max(1.0, static_cast<double>(T - 1) * dt);
        fspec.y_min = vmin;
        fspec.y_max = vmax;
        fspec.show_ticks = true;
        for (int c = 0; c < show_c; ++c) {
          const std::string lbl = (static_cast<size_t>(c) < snap.labels.size() && !snap.labels[c].empty())
                                      ? snap.labels[c]
                                      : ("CH" + std::to_string(c));
          fspec.legend.push_back({"\xE2\x94\x80\xE2\x94\x80", lbl, series_color(c, pal)});
        }

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width();
        const int ph = bc.pixel_height();
        for (int c = 0; c < show_c; ++c) {
          const Rgb col = series_color(c, pal);
          double prev_x = 0.0;
          double v0 = snap.trace_samples[static_cast<size_t>(c)];
          if (!std::isfinite(v0)) v0 = 0.0;
          double prev_y = (1.0 - (v0 - vmin) / (vmax - vmin)) * static_cast<double>(ph - 1);
          for (int t = 1; t < T; ++t) {
            double v = snap.trace_samples[static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(c)];
            if (!std::isfinite(v)) v = 0.0;
            const double nx = (static_cast<double>(t) / static_cast<double>(T - 1)) * static_cast<double>(pw - 1);
            const double ny = (1.0 - (v - vmin) / (vmax - vmin)) * static_cast<double>(ph - 1);
            bc.draw_line(prev_x, prev_y, nx, ny, col, 2);
            prev_x = nx;
            prev_y = ny;
          }
        }
        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 4. Half-Block ("▀") Heatmap + Vertical Colorbar
// ---------------------------------------------------------------------------

ftxui::Element make_heatmap_element(std::vector<double> data, int rows_m, int cols_m,
                                    std::string title, std::string xlabel, std::string ylabel,
                                    ColorMap cmap, const TuiPalette& pal,
                                    double vmin, double vmax, bool flip_y,
                                    int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [data = std::move(data), rows_m, cols_m, title = std::move(title),
       xlabel = std::move(xlabel), ylabel = std::move(ylabel),
       cmap, pal, vmin, vmax, flip_y](ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        if (rows_m <= 0 || cols_m <= 0 ||
            data.size() < static_cast<size_t>(rows_m) * static_cast<size_t>(cols_m)) {
          FrameSpec fs;
          fs.title = title;
          fs.show_ticks = false;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fs);
          draw_frame_chrome(screen, g, fs, pal);
          return;
        }
        double lo = vmin, hi = vmax;
        if (!(std::isfinite(lo) && std::isfinite(hi) && hi > lo)) {
          lo = std::numeric_limits<double>::infinity();
          hi = -std::numeric_limits<double>::infinity();
          for (size_t i = 0; i < static_cast<size_t>(rows_m) * static_cast<size_t>(cols_m); ++i) {
            if (std::isfinite(data[i])) {
              lo = std::min(lo, data[i]);
              hi = std::max(hi, data[i]);
            }
          }
          if (!std::isfinite(lo) || !std::isfinite(hi)) { lo = 0.0; hi = 1.0; }
          if (cmap == ColorMap::Diverging) {
            const double m = std::max({std::fabs(lo), std::fabs(hi), 1e-6});
            lo = -m;
            hi = m;
          } else if (hi - lo < 1e-12) {
            hi = lo + 1.0;
          }
        }

        FrameSpec fspec;
        fspec.title = title;
        fspec.subtitle = std::to_string(rows_m) + "x" + std::to_string(cols_m);
        fspec.xlabel = xlabel.empty() ? "col" : xlabel;
        fspec.ylabel = ylabel.empty() ? "row" : ylabel;
        fspec.x_min = 0.0;
        fspec.x_max = static_cast<double>(std::max(1, cols_m - 1));
        fspec.y_min = 0.0;
        fspec.y_max = static_cast<double>(std::max(1, rows_m - 1));
        fspec.show_ticks = true;
        fspec.show_colorbar = true;
        fspec.colorbar_cmap = cmap;
        fspec.cb_vmin = lo;
        fspec.cb_vmax = hi;

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        HeatmapCanvas hc(g.canvas_w, g.canvas_h, pal.bg_child);
        hc.fill_matrix(data.data(), rows_m, cols_m, cmap, lo, hi, flip_y);
        blit_heatmap_to_screen(screen, hc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 5. Multi-Series Braille Line Plot
// ---------------------------------------------------------------------------

ftxui::Element make_line_curves_element(std::string title,
                                        std::string xlabel, std::string ylabel,
                                        std::vector<std::string> labels,
                                        std::vector<std::vector<double>> xs,
                                        std::vector<std::vector<double>> ys,
                                        const TuiPalette& pal,
                                        bool diag_ref,
                                        int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [title = std::move(title), xlabel = std::move(xlabel), ylabel = std::move(ylabel),
       labels = std::move(labels), xs = std::move(xs), ys = std::move(ys), pal, diag_ref](
          ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        double xmin = std::numeric_limits<double>::infinity();
        double xmax = -std::numeric_limits<double>::infinity();
        double ymin = std::numeric_limits<double>::infinity();
        double ymax = -std::numeric_limits<double>::infinity();

        for (size_t s = 0; s < ys.size(); ++s) {
          const bool has_x = (s < xs.size() && xs[s].size() == ys[s].size());
          for (size_t i = 0; i < ys[s].size(); ++i) {
            const double xv = has_x ? xs[s][i] : static_cast<double>(i);
            const double yv = ys[s][i];
            if (std::isfinite(xv) && std::isfinite(yv)) {
              xmin = std::min(xmin, xv);
              xmax = std::max(xmax, xv);
              ymin = std::min(ymin, yv);
              ymax = std::max(ymax, yv);
            }
          }
        }
        if (diag_ref) {
          xmin = std::min(xmin, 0.0); xmax = std::max(xmax, 1.0);
          ymin = std::min(ymin, 0.0); ymax = std::max(ymax, 1.0);
        }
        if (!std::isfinite(xmin) || !std::isfinite(xmax) || xmax <= xmin) { xmin = 0.0; xmax = 1.0; }
        if (!std::isfinite(ymin) || !std::isfinite(ymax)) { ymin = 0.0; ymax = 1.0; }
        if (ymax - ymin < 1e-12) { ymin -= 0.5; ymax += 0.5; }
        const double ypad = 0.05 * (ymax - ymin);
        ymin -= ypad;
        ymax += ypad;

        FrameSpec fspec;
        fspec.title = title;
        fspec.xlabel = xlabel;
        fspec.ylabel = ylabel;
        fspec.x_min = xmin;
        fspec.x_max = xmax;
        fspec.y_min = ymin;
        fspec.y_max = ymax;
        fspec.show_ticks = true;
        for (size_t s = 0; s < ys.size(); ++s) {
          const std::string lbl = (s < labels.size()) ? labels[s] : ("S" + std::to_string(s));
          fspec.legend.push_back({"\xE2\x94\x80\xE2\x94\x80", lbl, series_color(static_cast<int>(s), pal)});
        }
        if (diag_ref) {
          fspec.legend.push_back({"\xE2\x95\x8C\xE2\x95\x8C", "IDEAL y=x", pal.text_dim});
        }

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width();
        const int ph = bc.pixel_height();
        auto mx = [&](double x) { return ((x - xmin) / (xmax - xmin)) * static_cast<double>(pw - 1); };
        auto my = [&](double y) { return (1.0 - (y - ymin) / (ymax - ymin)) * static_cast<double>(ph - 1); };

        if (diag_ref) {
          bc.draw_dashed_line(mx(xmin), my(xmin), mx(xmax), my(xmax), pal.text_dim, 3, 3, 1);
        }
        for (size_t s = 0; s < ys.size(); ++s) {
          if (ys[s].size() < 2u) continue;
          const bool has_x = (s < xs.size() && xs[s].size() == ys[s].size());
          const Rgb col = series_color(static_cast<int>(s), pal);
          for (size_t i = 0; i + 1 < ys[s].size(); ++i) {
            const double x_a = has_x ? xs[s][i] : static_cast<double>(i);
            const double x_b = has_x ? xs[s][i + 1] : static_cast<double>(i + 1);
            const double y_a = ys[s][i];
            const double y_b = ys[s][i + 1];
            if (!std::isfinite(x_a) || !std::isfinite(x_b) || !std::isfinite(y_a) || !std::isfinite(y_b)) {
              continue;
            }
            bc.draw_line(mx(x_a), my(y_a), mx(x_b), my(y_b), col, 2);
          }
        }

        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 6. SBI Posterior Corner / 2D Scatter + Marginals Plot
// ---------------------------------------------------------------------------

ftxui::Element make_sbi_corner_element(const PosteriorResultData& pr,
                                       const TuiPalette& pal,
                                       int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [pr, pal](ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        const int D = static_cast<int>(pr.param_dim);
        const int N = static_cast<int>(pr.n_samples);
        if (D <= 0 || N <= 0 || pr.samples.size() < static_cast<size_t>(N) * static_cast<size_t>(D)) {
          FrameSpec fs;
          fs.title = "SBI POSTERIOR";
          fs.show_ticks = false;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fs);
          draw_frame_chrome(screen, g, fs, pal);
          put_text(screen, g.canvas_x + 2, g.canvas_y + g.canvas_h / 2,
                   "NO POSTERIOR SAMPLES", pal.text_dim, pal.bg_child,
                   g.canvas_x, g.canvas_x + g.canvas_w - 1);
          return;
        }

        const int d0 = 0;
        const int d1 = (D >= 2) ? 1 : 0;
        const std::string p0 = (static_cast<size_t>(d0) < pr.param_names.size()) ? pr.param_names[d0] : "theta_0";
        const std::string p1 = (static_cast<size_t>(d1) < pr.param_names.size()) ? pr.param_names[d1] : "theta_1";

        if (D == 1) {
          // 1D Braille histogram
          double lo = std::numeric_limits<double>::infinity();
          double hi = -std::numeric_limits<double>::infinity();
          for (int i = 0; i < N; ++i) {
            const double v = pr.samples[static_cast<size_t>(i)];
            if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
          }
          if (!std::isfinite(lo) || hi <= lo) { lo = 0.0; hi = 1.0; }
          constexpr int kBins = 24;
          std::vector<double> bins(kBins, 0.0);
          double max_b = 1.0;
          for (int i = 0; i < N; ++i) {
            const double v = pr.samples[static_cast<size_t>(i)];
            if (!std::isfinite(v)) continue;
            const int b = std::clamp(static_cast<int>(((v - lo) / (hi - lo)) * kBins), 0, kBins - 1);
            bins[static_cast<size_t>(b)] += 1.0;
            max_b = std::max(max_b, bins[static_cast<size_t>(b)]);
          }

          FrameSpec fspec;
          fspec.title = "POSTERIOR MARGINAL // " + pr.title;
          fspec.xlabel = p0;
          fspec.ylabel = "cnt";
          fspec.x_min = lo;
          fspec.x_max = hi;
          fspec.y_min = 0.0;
          fspec.y_max = max_b;
          fspec.legend.push_back({"\xE2\x96\x88", "SAMPLES", pal.accent});
          if (!pr.map_estimate.empty()) fspec.legend.push_back({"\xE2\x97\x86", "MAP", pal.secondary});
          if (!pr.ground_truth_theta.empty()) fspec.legend.push_back({"\xC3\x97", "TRUE", pal.danger});

          const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
          draw_frame_chrome(screen, g, fspec, pal);
          BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
          const int pw = bc.pixel_width(), ph = bc.pixel_height();
          for (int b = 0; b < kBins; ++b) {
            const int bx0 = (b * pw) / kBins;
            const int bx1 = std::max(bx0, ((b + 1) * pw) / kBins - 1);
            const int bh = static_cast<int>(std::llround((bins[static_cast<size_t>(b)] / max_b) * (ph - 1)));
            for (int px = bx0; px <= bx1; ++px) {
              for (int py = ph - 1; py >= ph - 1 - bh; --py) {
                bc.set_pixel(px, py, pal.accent, 2);
              }
            }
          }
          if (!pr.map_estimate.empty() && std::isfinite(pr.map_estimate[0])) {
            const int mx = static_cast<int>(std::llround(((pr.map_estimate[0] - lo) / (hi - lo)) * (pw - 1)));
            bc.draw_vertical_rule(mx, pal.secondary, false, 3);
          }
          if (!pr.ground_truth_theta.empty() && std::isfinite(pr.ground_truth_theta[0])) {
            const int gx = static_cast<int>(std::llround(((pr.ground_truth_theta[0] - lo) / (hi - lo)) * (pw - 1)));
            bc.draw_vertical_rule(gx, pal.danger, true, 4);
          }
          blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
          return;
        }

        // D >= 2: 2D joint Braille scatter (d0 vs d1) with MAP & GT markers + summary stats
        double xlo = std::numeric_limits<double>::infinity();
        double xhi = -std::numeric_limits<double>::infinity();
        double ylo = std::numeric_limits<double>::infinity();
        double yhi = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < N; ++i) {
          const double vx = pr.samples[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d0)];
          const double vy = pr.samples[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d1)];
          if (std::isfinite(vx) && std::isfinite(vy)) {
            xlo = std::min(xlo, vx); xhi = std::max(xhi, vx);
            ylo = std::min(ylo, vy); yhi = std::max(yhi, vy);
          }
        }
        if (!std::isfinite(xlo) || xhi <= xlo) { xlo = 0.0; xhi = 1.0; }
        if (!std::isfinite(ylo) || yhi <= ylo) { ylo = 0.0; yhi = 1.0; }
        const double xpad = 0.08 * (xhi - xlo), ypad = 0.08 * (yhi - ylo);
        xlo -= xpad; xhi += xpad; ylo -= ypad; yhi += ypad;

        FrameSpec fspec;
        fspec.title = "SBI POSTERIOR // " + pr.title;
        fspec.subtitle = "N=" + std::to_string(N) + " D=" + std::to_string(D);
        fspec.xlabel = p0;
        fspec.ylabel = p1;
        fspec.x_min = xlo; fspec.x_max = xhi;
        fspec.y_min = ylo; fspec.y_max = yhi;
        fspec.show_ticks = true;
        fspec.legend.push_back({"\xE2\xA0\xA4", "SAMPLES", pal.accent});
        if (pr.map_estimate.size() >= 2u) {
          fspec.legend.push_back({"\xE2\x97\x86", "MAP", pal.secondary});
        }
        if (pr.ground_truth_theta.size() >= 2u) {
          fspec.legend.push_back({"\xC3\x97", "TRUE", pal.danger});
        }
        if (pr.posterior_mean.size() >= 2u) {
          fspec.legend.push_back({" ", p0.substr(0, 6) + "=" + format_axis_tick(pr.posterior_mean[0]), pal.text_dim});
          fspec.legend.push_back({" ", p1.substr(0, 6) + "=" + format_axis_tick(pr.posterior_mean[1]), pal.text_dim});
        }

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width(), ph = bc.pixel_height();
        auto mx = [&](double x) { return static_cast<int>(std::llround(((x - xlo) / (xhi - xlo)) * (pw - 1))); };
        auto my = [&](double y) { return static_cast<int>(std::llround((1.0 - (y - ylo) / (yhi - ylo)) * (ph - 1))); };

        for (int i = 0; i < N; ++i) {
          const double vx = pr.samples[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d0)];
          const double vy = pr.samples[static_cast<size_t>(i) * static_cast<size_t>(D) + static_cast<size_t>(d1)];
          if (!std::isfinite(vx) || !std::isfinite(vy)) continue;
          bc.set_pixel(mx(vx), my(vy), pal.accent, 2);
        }
        if (pr.map_estimate.size() >= 2u &&
            std::isfinite(pr.map_estimate[0]) && std::isfinite(pr.map_estimate[1])) {
          bc.draw_marker(mx(pr.map_estimate[0]), my(pr.map_estimate[1]), "diamond", pal.secondary, "MAP", 5);
        }
        if (pr.ground_truth_theta.size() >= 2u &&
            std::isfinite(pr.ground_truth_theta[0]) && std::isfinite(pr.ground_truth_theta[1])) {
          bc.draw_marker(mx(pr.ground_truth_theta[0]), my(pr.ground_truth_theta[1]), "cross", pal.danger, "GT", 6);
        }
        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 7. Cohort SBI Forest Plot (Unicode Whiskers ├──●──┤ + Shared X-Axis)
// ---------------------------------------------------------------------------

ftxui::Element make_cohort_forest_element(std::string param_name,
                                          std::vector<CohortForestItem> items,
                                          const TuiPalette& pal,
                                          int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [param_name = std::move(param_name), items = std::move(items), pal](
          ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        if (items.empty()) {
          FrameSpec fs;
          fs.title = "COHORT SBI FOREST // " + param_name;
          fs.show_ticks = false;
          const auto g = compute_frame_geometry(x0, y0, cols, rows, fs);
          draw_frame_chrome(screen, g, fs, pal);
          return;
        }
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        for (const auto& it : items) {
          for (double v : {it.q05, it.q95, it.mean, it.map_val}) {
            if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
          }
        }
        if (!std::isfinite(lo) || hi <= lo) { lo = 0.0; hi = 1.0; }
        const double pad = 0.08 * (hi - lo);
        lo -= pad;
        hi += pad;

        FrameSpec fspec;
        fspec.title = "COHORT SBI FOREST (90% CrI) // " + param_name;
        fspec.xlabel = param_name;
        fspec.x_min = lo;
        fspec.x_max = hi;
        fspec.y_min = 0.0;
        fspec.y_max = static_cast<double>(items.size());
        fspec.show_ticks = true;
        fspec.legend.push_back({"\xE2\x94\x9C\xE2\x94\x80\xE2\x94\xA4", "90% CrI", pal.accent});
        fspec.legend.push_back({"\xE2\x97\x8F", "MEAN", pal.accent});
        fspec.legend.push_back({"\xE2\x97\x86", "MAP", pal.secondary});

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        const int label_w = std::clamp(g.canvas_w / 3, 10, 18);
        const int bar_x0 = g.canvas_x + label_w + 1;
        const int bar_w = std::max(4, g.canvas_w - label_w - 2);
        auto map_cx = [&](double v) {
          const double u = std::clamp((v - lo) / (hi - lo), 0.0, 1.0);
          return bar_x0 + static_cast<int>(std::llround(u * static_cast<double>(bar_w - 1)));
        };

        const int n_show = std::min<int>(static_cast<int>(items.size()), g.canvas_h);
        for (int i = 0; i < n_show; ++i) {
          const auto& it = items[static_cast<size_t>(i)];
          const int ry = g.canvas_y + (i * g.canvas_h) / std::max(1, n_show);
          const Rgb col = (it.tag == "CASE" || it.tag == "LESION") ? pal.danger : pal.accent;
          std::string lbl = it.label.substr(0, static_cast<size_t>(label_w));
          put_text(screen, g.canvas_x, ry, lbl, pal.text, pal.bg_child,
                   g.canvas_x, bar_x0 - 1, false);

          const int c0 = map_cx(it.q05);
          const int c1 = map_cx(it.q95);
          const int cm = map_cx(it.mean);
          const int cmap_x = map_cx(it.map_val);
          for (int cx = std::min(c0, c1); cx <= std::max(c0, c1); ++cx) {
            put_cell(screen, cx, ry, "\xE2\x94\x80", col, pal.bg_child);  // ─
          }
          put_cell(screen, std::min(c0, c1), ry, "\xE2\x94\x9C", col, pal.bg_child);  // ├
          put_cell(screen, std::max(c0, c1), ry, "\xE2\x94\xA4", col, pal.bg_child);  // ┤
          put_cell(screen, cmap_x, ry, "\xE2\x97\x86", pal.secondary, pal.bg_child, true);  // ◆
          put_cell(screen, cm, ry, "\xE2\x97\x8F", col, pal.bg_child, true);                // ●
        }
      });
}

// ---------------------------------------------------------------------------
// 8. 2D Orthographic/Rotated Brain Projection on BrailleCanvas
// ---------------------------------------------------------------------------

ftxui::Element make_brain_2d_projection_element(const SoftBrainScene& scene,
                                                const SoftBrainCamera& cam,
                                                const TuiPalette& pal,
                                                int min_cols, int min_rows) {
  // Capture lightweight pointers? No — build_ui renders synchronously inside FTXUI Render,
  // and TuiApp owns the optional datatypes for the full frame lifetime. Still, keep pointers
  // safe by capturing by value of the small SoftBrainScene struct (identical lifetime to before).
  return make_custom_plot_node(
      min_cols, min_rows,
      [scene, cam, pal](ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        const char* modes[4] = {"SURFACE", "CONNECTOME", "SENSORS", "TRACTS"};
        const int mode = ((cam.mode % 4) + 4) % 4;
        char sub[96];
        std::snprintf(sub, sizeof(sub), "YAW %.0f PITCH %.0f", cam.yaw_deg, cam.pitch_deg);

        FrameSpec fspec;
        fspec.title = std::string("2D BRAIN PROJ // ") + modes[mode];
        fspec.subtitle = sub;
        fspec.show_ticks = false;
        fspec.xlabel = cam.split_hemispheres ? "[SPLIT HEMISPHERES]  WASD:Orbit  +/-:Zoom  1-4:View"
                                             : "ORTHO 2D PROJ  WASD:Orbit  +/-:Zoom  1-4:View";

        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);

        BrailleCanvas bc(g.canvas_w, g.canvas_h, pal.bg_child);
        const int pw = bc.pixel_width();
        const int ph = bc.pixel_height();

        // Compute scene bounding center & radius from available geometry
        double sum_x = 0, sum_y = 0, sum_z = 0;
        size_t n_pts = 0;
        auto accum_pts = [&](const std::vector<double>& pts) {
          for (size_t i = 0; i + 2 < pts.size(); i += 3) {
            if (std::isfinite(pts[i]) && std::isfinite(pts[i + 1]) && std::isfinite(pts[i + 2])) {
              sum_x += pts[i]; sum_y += pts[i + 1]; sum_z += pts[i + 2];
              ++n_pts;
            }
          }
        };
        if (scene.surf && !scene.surf->vertices.empty()) accum_pts(scene.surf->vertices);
        else if (scene.conn && !scene.conn->centres.empty()) accum_pts(scene.conn->centres);
        else if (scene.sensors && !scene.sensors->locations.empty()) accum_pts(scene.sensors->locations);

        if (n_pts == 0) {
          bc.draw_text_overlay(std::max(1, g.canvas_w / 2 - 12), g.canvas_h / 2,
                               "NO BRAIN GEOMETRY LOADED", pal.text_dim);
          blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
          return;
        }

        const float cx = static_cast<float>(sum_x / static_cast<double>(n_pts));
        const float cy = static_cast<float>(sum_y / static_cast<double>(n_pts));
        const float cz = static_cast<float>(sum_z / static_cast<double>(n_pts));
        float max_r = 10.0f;
        auto accum_rad = [&](const std::vector<double>& pts) {
          for (size_t i = 0; i + 2 < pts.size(); i += 3) {
            if (!std::isfinite(pts[i]) || !std::isfinite(pts[i + 1]) || !std::isfinite(pts[i + 2])) continue;
            const float dx = static_cast<float>(pts[i]) - cx;
            const float dy = static_cast<float>(pts[i + 1]) - cy;
            const float dz = static_cast<float>(pts[i + 2]) - cz;
            max_r = std::max(max_r, std::sqrt(dx * dx + dy * dy + dz * dz));
          }
        };
        if (scene.surf && !scene.surf->vertices.empty()) accum_rad(scene.surf->vertices);
        if (scene.conn && !scene.conn->centres.empty()) accum_rad(scene.conn->centres);
        if (scene.sensors && !scene.sensors->locations.empty()) accum_rad(scene.sensors->locations);

        const auto proj = build_brain_ortho(cam, cx, cy, cz, max_r, pw, ph);

        // Optional vertex/region scalar vector from MatrixAnalysis scalar_overlay or TimeSeries
        std::vector<float> reg_act;
        const bool use_scalar = (scene.scalar_overlay && !scene.scalar_overlay->empty());
        if (use_scalar) {
          float vmin = std::numeric_limits<float>::infinity();
          float vmax = -std::numeric_limits<float>::infinity();
          for (float v : *scene.scalar_overlay) {
            if (std::isfinite(v)) {
              vmin = std::min(vmin, v);
              vmax = std::max(vmax, v);
            }
          }
          const float span = (std::isfinite(vmin) && vmax > vmin + 1e-6f) ? (vmax - vmin) : 1.0f;
          reg_act.resize(scene.scalar_overlay->size(), 0.5f);
          for (size_t i = 0; i < scene.scalar_overlay->size(); ++i) {
            const float v = (*scene.scalar_overlay)[i];
            reg_act[i] = std::isfinite(v) ? std::clamp((v - vmin) / span, 0.0f, 1.0f) : 0.5f;
          }
          fspec.show_colorbar = true;
          fspec.colorbar_cmap = ColorMap::Plasma;
          fspec.cb_vmin = std::isfinite(vmin) ? vmin : 0.0f;
          fspec.cb_vmax = std::isfinite(vmax) ? vmax : 1.0f;
        } else if (scene.ts && scene.ts->shape[0] > 0 && scene.ts->shape[2] > 0 && !scene.ts->data.empty()) {
          const int64_t T = scene.ts->shape[0];
          const int64_t SV = std::max<int64_t>(1, scene.ts->shape[1]);
          const int64_t R = scene.ts->shape[2];
          const int64_t M = std::max<int64_t>(1, scene.ts->shape[3]);
          const int64_t ti = ((cam.scrub_time_idx % T) + T) % T;
          reg_act.resize(static_cast<size_t>(R), 0.5f);
          float vmin = std::numeric_limits<float>::infinity();
          float vmax = -std::numeric_limits<float>::infinity();
          for (int64_t r = 0; r < R; ++r) {
            const size_t idx = static_cast<size_t>(ti * SV * R * M + r * M);
            if (idx < scene.ts->data.size() && std::isfinite(scene.ts->data[idx])) {
              vmin = std::min(vmin, scene.ts->data[idx]);
              vmax = std::max(vmax, scene.ts->data[idx]);
            }
          }
          const float span = (std::isfinite(vmin) && vmax > vmin + 1e-6f) ? (vmax - vmin) : 1.0f;
          for (int64_t r = 0; r < R; ++r) {
            const size_t idx = static_cast<size_t>(ti * SV * R * M + r * M);
            if (idx < scene.ts->data.size() && std::isfinite(scene.ts->data[idx])) {
              reg_act[static_cast<size_t>(r)] = std::clamp((scene.ts->data[idx] - vmin) / span, 0.0f, 1.0f);
            }
          }
        }

        auto hemi_shift = [&](float x) -> float {
          if (!cam.split_hemispheres) return x;
          return x + ((x >= cx) ? (0.28f * max_r) : (-0.28f * max_r));
        };

        auto depth_shade = [&](Rgb base, float depth) -> Rgb {
          const float t = std::clamp(0.55f + 0.45f * (depth / std::max(1.0f, max_r)), 0.22f, 1.05f);
          return scale_rgb(base, t);
        };

        // Helper: project faint cortical silhouette in non-surface modes
        auto draw_surface = [&](bool faint) {
          if (!scene.surf || scene.surf->vertices.empty()) return;
          const size_t nv = scene.surf->vertices.size() / 3u;
          const size_t nt = scene.surf->triangles.size() / 3u;

          // Project all vertices once
          struct PV { float sx = 0, sy = 0, d = 0; bool ok = false; };
          std::vector<PV> pvs(nv);
          for (size_t i = 0; i < nv; ++i) {
            const double vx = scene.surf->vertices[i * 3 + 0];
            const double vy = scene.surf->vertices[i * 3 + 1];
            const double vz = scene.surf->vertices[i * 3 + 2];
            if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;
            proj.project(hemi_shift(static_cast<float>(vx)), static_cast<float>(vy), static_cast<float>(vz),
                         pvs[i].sx, pvs[i].sy, pvs[i].d);
            pvs[i].ok = true;
          }

          // Draw wireframe edges (subsampled if huge mesh) or depth-sorted vertex cloud
          if (!faint && nt > 0 && (cam.wireframe || nt <= 1200u)) {
            const size_t stride = std::max<size_t>(1, nt / 600u);
            struct EdgeItem { size_t a, b; float d; Rgb col; };
            std::vector<EdgeItem> edges;
            edges.reserve(std::min<size_t>(nt, 600u) * 3u);
            for (size_t t = 0; t < nt; t += stride) {
              const int64_t i0 = scene.surf->triangles[t * 3 + 0];
              const int64_t i1 = scene.surf->triangles[t * 3 + 1];
              const int64_t i2 = scene.surf->triangles[t * 3 + 2];
              if (i0 < 0 || i1 < 0 || i2 < 0 ||
                  static_cast<size_t>(i0) >= nv || static_cast<size_t>(i1) >= nv ||
                  static_cast<size_t>(i2) >= nv) {
                continue;
              }
              const size_t ids[3] = {static_cast<size_t>(i0), static_cast<size_t>(i1), static_cast<size_t>(i2)};
              if (!pvs[ids[0]].ok || !pvs[ids[1]].ok || !pvs[ids[2]].ok) continue;
              const float dm = (pvs[ids[0]].d + pvs[ids[1]].d + pvs[ids[2]].d) / 3.0f;
              // Cull far back-facing interior edges slightly so front hemisphere reads cleanly
              if (!cam.wireframe && dm < -0.35f * max_r) continue;
              Rgb base = pal.accent;
              if (!reg_act.empty()) {
                if (use_scalar && ids[0] < reg_act.size()) {
                  base = sample_colormap(ColorMap::Plasma, reg_act[ids[0]]);
                } else if (scene.rm && ids[0] < scene.rm->array_data.size()) {
                  const int64_t rid = scene.rm->array_data[ids[0]];
                  if (rid >= 0 && static_cast<size_t>(rid) < reg_act.size()) {
                    base = sample_colormap(ColorMap::Plasma, reg_act[static_cast<size_t>(rid)]);
                  }
                }
              }
              const Rgb col = depth_shade(base, dm);
              edges.push_back({ids[0], ids[1], dm, col});
              edges.push_back({ids[1], ids[2], dm, col});
              edges.push_back({ids[2], ids[0], dm, col});
            }
            std::sort(edges.begin(), edges.end(), [](const EdgeItem& a, const EdgeItem& b) {
              return a.d < b.d;
            });
            for (const auto& e : edges) {
              const uint8_t prio = (e.d >= 0.0f) ? 2 : 1;
              bc.draw_line(pvs[e.a].sx, pvs[e.a].sy, pvs[e.b].sx, pvs[e.b].sy, e.col, prio);
            }
          } else {
            // Depth-sorted Braille point cloud
            struct PtItem { int px, py; float d; Rgb col; };
            std::vector<PtItem> pts;
            const size_t stride = std::max<size_t>(1, nv / 3000u);
            pts.reserve(nv / stride + 1u);
            for (size_t i = 0; i < nv; i += stride) {
              if (!pvs[i].ok) continue;
              Rgb base = faint ? lerp_rgb(pal.bg_child, pal.border, 0.7f) : pal.accent;
              if (!faint && !reg_act.empty()) {
                if (use_scalar && i < reg_act.size()) {
                  base = sample_colormap(ColorMap::Plasma, reg_act[i]);
                } else if (scene.rm && i < scene.rm->array_data.size()) {
                  const int64_t rid = scene.rm->array_data[i];
                  if (rid >= 0 && static_cast<size_t>(rid) < reg_act.size()) {
                    base = sample_colormap(ColorMap::Plasma, reg_act[static_cast<size_t>(rid)]);
                  }
                }
              }
              pts.push_back({static_cast<int>(std::llround(pvs[i].sx)),
                             static_cast<int>(std::llround(pvs[i].sy)),
                             pvs[i].d, depth_shade(base, pvs[i].d)});
            }
            std::sort(pts.begin(), pts.end(), [](const PtItem& a, const PtItem& b) { return a.d < b.d; });
            for (const auto& pt : pts) {
              bc.set_pixel(pt.px, pt.py, pt.col, faint ? 1 : (pt.d >= 0.0f ? 2 : 1));
            }
          }
        };

        if (mode == 0) {
          // SURFACE (plus region centroids if no surface)
          if (scene.surf && !scene.surf->vertices.empty()) {
            draw_surface(false);
          } else if (scene.conn) {
            // Fallback to connectome when no surface loaded
            draw_surface(true);
          }
        }
        if (mode == 1 || (mode == 0 && (!scene.surf || scene.surf->vertices.empty()))) {
          // CONNECTOME
          draw_surface(true);
          if (scene.conn && scene.conn->number_of_regions > 0 &&
              scene.conn->centres.size() >= static_cast<size_t>(scene.conn->number_of_regions) * 3u) {
            const int N = static_cast<int>(scene.conn->number_of_regions);
            std::vector<float> sx(N), sy(N), sd(N);
            std::vector<bool> ok(N, false);
            for (int i = 0; i < N; ++i) {
              const double x = scene.conn->centres[static_cast<size_t>(i) * 3 + 0];
              const double y = scene.conn->centres[static_cast<size_t>(i) * 3 + 1];
              const double z = scene.conn->centres[static_cast<size_t>(i) * 3 + 2];
              if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
              proj.project(hemi_shift(static_cast<float>(x)), static_cast<float>(y), static_cast<float>(z),
                           sx[i], sy[i], sd[i]);
              ok[i] = true;
            }
            // Draw weighted connectome edges
            if (scene.conn->weights.size() >= static_cast<size_t>(N) * static_cast<size_t>(N)) {
              double wmax = 1e-6;
              for (int i = 0; i < N * N; ++i) {
                if (std::isfinite(scene.conn->weights[i])) wmax = std::max(wmax, scene.conn->weights[i]);
              }
              const double thr = static_cast<double>(cam.edge_threshold) * wmax;
              for (int i = 0; i < N; ++i) {
                if (!ok[i]) continue;
                for (int j = i + 1; j < N; ++j) {
                  if (!ok[j]) continue;
                  const double w = scene.conn->weights[static_cast<size_t>(i) * N + j];
                  if (std::isfinite(w) && w >= thr) {
                    const float norm_w = static_cast<float>(std::clamp(w / wmax, 0.0, 1.0));
                    const Rgb ecol = depth_shade(lerp_rgb(pal.text_dim, pal.secondary, norm_w),
                                                 0.5f * (sd[i] + sd[j]));
                    bc.draw_line(sx[i], sy[i], sx[j], sy[j], ecol, 2);
                  }
                }
              }
            }
            // Region node markers on top
            for (int i = 0; i < N; ++i) {
              if (!ok[i]) continue;
              Rgb ncol = pal.accent;
              if (static_cast<size_t>(i) < reg_act.size()) {
                ncol = sample_colormap(ColorMap::Plasma, reg_act[static_cast<size_t>(i)]);
              }
              bc.draw_marker(static_cast<int>(std::llround(sx[i])),
                             static_cast<int>(std::llround(sy[i])),
                             "circle_filled", depth_shade(ncol, sd[i]), "", 4);
            }
          }
        } else if (mode == 2) {
          // SENSORS
          draw_surface(true);
          if (scene.sensors && !scene.sensors->locations.empty()) {
            const size_t ns = scene.sensors->locations.size() / 3u;
            for (size_t i = 0; i < ns; ++i) {
              const double x = scene.sensors->locations[i * 3 + 0];
              const double y = scene.sensors->locations[i * 3 + 1];
              const double z = scene.sensors->locations[i * 3 + 2];
              if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
              float sx = 0, sy = 0, sd = 0;
              proj.project(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z), sx, sy, sd);
              bc.draw_marker(static_cast<int>(std::llround(sx)),
                             static_cast<int>(std::llround(sy)),
                             "diamond", depth_shade(pal.secondary, sd), "", 4);
            }
          }
        } else if (mode == 3) {
          // TRACTS
          draw_surface(true);
          if (scene.tracts && scene.tracts->tract_start_idx.size() >= 2u && !scene.tracts->vertices.empty()) {
            const size_t n_tracts = scene.tracts->tract_start_idx.size() - 1u;
            const size_t stride = std::max<size_t>(1, n_tracts / 250u);
            const size_t n_verts = scene.tracts->vertices.size() / 3u;
            for (size_t t = 0; t < n_tracts; t += stride) {
              const size_t s0 = static_cast<size_t>(scene.tracts->tract_start_idx[t]);
              const size_t s1 = std::min(n_verts, static_cast<size_t>(scene.tracts->tract_start_idx[t + 1]));
              for (size_t v = s0; v + 1 < s1; ++v) {
                const float x0 = scene.tracts->vertices[v * 3 + 0];
                const float y0 = scene.tracts->vertices[v * 3 + 1];
                const float z0 = scene.tracts->vertices[v * 3 + 2];
                const float x1 = scene.tracts->vertices[(v + 1) * 3 + 0];
                const float y1 = scene.tracts->vertices[(v + 1) * 3 + 1];
                const float z1 = scene.tracts->vertices[(v + 1) * 3 + 2];
                if (!std::isfinite(x0) || !std::isfinite(x1)) continue;
                float sx0 = 0, sy0 = 0, d0 = 0, sx1 = 0, sy1 = 0, d1 = 0;
                proj.project(x0, y0, z0, sx0, sy0, d0);
                proj.project(x1, y1, z1, sx1, sy1, d1);
                const float dx = std::fabs(x1 - x0), dy = std::fabs(y1 - y0), dz = std::fabs(z1 - z0);
                const float dl = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-5f;
                const Rgb dec{
                    static_cast<uint8_t>(std::clamp(dx / dl * 255.0f, 60.0f, 255.0f)),
                    static_cast<uint8_t>(std::clamp(dy / dl * 255.0f, 60.0f, 255.0f)),
                    static_cast<uint8_t>(std::clamp(dz / dl * 255.0f, 60.0f, 255.0f)),
                };
                bc.draw_line(sx0, sy0, sx1, sy1, depth_shade(dec, 0.5f * (d0 + d1)), 2);
              }
            }
          }
        }

        // Draw compact orientation triad badge in top-left inside canvas
        bc.draw_text_overlay(1, 0, "L/R/S", pal.text_dim, false, 3);
        blit_braille_to_screen(screen, bc, g.canvas_x, g.canvas_y);
      });
}

// ---------------------------------------------------------------------------
// 9. Placeholder Panel
// ---------------------------------------------------------------------------

ftxui::Element make_plot_placeholder_element(std::string title, std::string message,
                                             const TuiPalette& pal,
                                             int min_cols, int min_rows) {
  return make_custom_plot_node(
      min_cols, min_rows,
      [title = std::move(title), message = std::move(message), pal](
          ftxui::Screen& screen, int x0, int y0, int cols, int rows) {
        FrameSpec fspec;
        fspec.title = title;
        fspec.show_ticks = false;
        const auto g = compute_frame_geometry(x0, y0, cols, rows, fspec);
        draw_frame_chrome(screen, g, fspec, pal);
        const int ml = static_cast<int>(utf8_char_count(message));
        const int mx = g.canvas_x + std::max(0, (g.canvas_w - ml) / 2);
        const int my = g.canvas_y + g.canvas_h / 2;
        put_text(screen, mx, my, message, pal.accent, pal.bg_child,
                 g.canvas_x, g.canvas_x + g.canvas_w - 1, true);
      });
}

}  // namespace tui
}  // namespace tvb_gui
