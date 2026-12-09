// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "soft_renderer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>

namespace tvb_gui {
namespace tui {

namespace {

constexpr float kPi = 3.14159265f;

inline uint8_t to_u8(float v) {
  return static_cast<uint8_t>(std::clamp(v * 255.0f, 0.0f, 255.0f));
}

inline Rgb lerp_rgb(Rgb a, Rgb b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  return {
      static_cast<uint8_t>(a.r + (b.r - a.r) * t),
      static_cast<uint8_t>(a.g + (b.g - a.g) * t),
      static_cast<uint8_t>(a.b + (b.b - a.b) * t),
  };
}

// Compact 5x7 uppercase + digit + symbol pixel font (5 columns x 7 bits per char).
const uint8_t* glyph_5x7(char raw_ch) {
  const char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(raw_ch)));
  static constexpr uint8_t kBlank[5] = {0x00, 0x00, 0x00, 0x00, 0x00};
  static constexpr uint8_t kDigits[10][5] = {
      {0x3E, 0x51, 0x49, 0x45, 0x3E},  // 0
      {0x00, 0x42, 0x7F, 0x40, 0x00},  // 1
      {0x42, 0x61, 0x51, 0x49, 0x46},  // 2
      {0x21, 0x41, 0x45, 0x4B, 0x31},  // 3
      {0x18, 0x14, 0x12, 0x7F, 0x10},  // 4
      {0x27, 0x45, 0x45, 0x45, 0x39},  // 5
      {0x3C, 0x4A, 0x49, 0x49, 0x30},  // 6
      {0x01, 0x71, 0x09, 0x05, 0x03},  // 7
      {0x36, 0x49, 0x49, 0x49, 0x36},  // 8
      {0x06, 0x49, 0x49, 0x29, 0x1E},  // 9
  };
  static constexpr uint8_t kAlpha[26][5] = {
      {0x7E, 0x11, 0x11, 0x11, 0x7E},  // A
      {0x7F, 0x49, 0x49, 0x49, 0x36},  // B
      {0x3E, 0x41, 0x41, 0x41, 0x22},  // C
      {0x7F, 0x41, 0x41, 0x22, 0x1C},  // D
      {0x7F, 0x49, 0x49, 0x49, 0x41},  // E
      {0x7F, 0x09, 0x09, 0x09, 0x01},  // F
      {0x3E, 0x41, 0x49, 0x49, 0x7A},  // G
      {0x7F, 0x08, 0x08, 0x08, 0x7F},  // H
      {0x00, 0x41, 0x7F, 0x41, 0x00},  // I
      {0x20, 0x40, 0x41, 0x3F, 0x01},  // J
      {0x7F, 0x08, 0x14, 0x22, 0x41},  // K
      {0x7F, 0x40, 0x40, 0x40, 0x40},  // L
      {0x7F, 0x02, 0x0C, 0x02, 0x7F},  // M
      {0x7F, 0x04, 0x08, 0x10, 0x7F},  // N
      {0x3E, 0x41, 0x41, 0x41, 0x3E},  // O
      {0x7F, 0x09, 0x09, 0x09, 0x06},  // P
      {0x3E, 0x41, 0x51, 0x21, 0x5E},  // Q
      {0x7F, 0x09, 0x19, 0x29, 0x46},  // R
      {0x46, 0x49, 0x49, 0x49, 0x31},  // S
      {0x01, 0x01, 0x7F, 0x01, 0x01},  // T
      {0x3F, 0x40, 0x40, 0x40, 0x3F},  // U
      {0x1F, 0x20, 0x40, 0x20, 0x1F},  // V
      {0x3F, 0x40, 0x38, 0x40, 0x3F},  // W
      {0x63, 0x14, 0x08, 0x14, 0x63},  // X
      {0x07, 0x08, 0x70, 0x08, 0x07},  // Y
      {0x61, 0x51, 0x49, 0x45, 0x43},  // Z
  };
  static constexpr uint8_t kDot[5] = {0x00, 0x60, 0x60, 0x00, 0x00};
  static constexpr uint8_t kMinus[5] = {0x08, 0x08, 0x08, 0x08, 0x08};
  static constexpr uint8_t kPlus[5] = {0x08, 0x08, 0x3E, 0x08, 0x08};
  static constexpr uint8_t kColon[5] = {0x00, 0x36, 0x36, 0x00, 0x00};
  static constexpr uint8_t kSlash[5] = {0x20, 0x10, 0x08, 0x04, 0x02};
  static constexpr uint8_t kEq[5] = {0x14, 0x14, 0x14, 0x14, 0x14};
  static constexpr uint8_t kLBrk[5] = {0x00, 0x7F, 0x41, 0x41, 0x00};
  static constexpr uint8_t kRBrk[5] = {0x00, 0x41, 0x41, 0x7F, 0x00};
  static constexpr uint8_t kLParen[5] = {0x00, 0x1C, 0x22, 0x41, 0x00};
  static constexpr uint8_t kRParen[5] = {0x00, 0x41, 0x22, 0x1C, 0x00};
  static constexpr uint8_t kPct[5] = {0x23, 0x13, 0x08, 0x64, 0x62};
  static constexpr uint8_t kPipe[5] = {0x00, 0x00, 0x7F, 0x00, 0x00};
  static constexpr uint8_t kUnder[5] = {0x40, 0x40, 0x40, 0x40, 0x40};
  static constexpr uint8_t kComma[5] = {0x00, 0x50, 0x30, 0x00, 0x00};

  if (ch >= '0' && ch <= '9') return kDigits[ch - '0'];
  if (ch >= 'A' && ch <= 'Z') return kAlpha[ch - 'A'];
  switch (ch) {
    case '.': return kDot;
    case '-': return kMinus;
    case '+': return kPlus;
    case ':': return kColon;
    case '/': return kSlash;
    case '=': return kEq;
    case '[': return kLBrk;
    case ']': return kRBrk;
    case '(': return kLParen;
    case ')': return kRParen;
    case '%': return kPct;
    case '|': return kPipe;
    case '_': return kUnder;
    case ',': return kComma;
    default: return kBlank;
  }
}

std::array<float, 16> mul_mat4(const std::array<float, 16>& a, const std::array<float, 16>& b) {
  std::array<float, 16> r{};
  for (int c = 0; c < 4; ++c) {
    for (int row = 0; row < 4; ++row) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a[k * 4 + row] * b[c * 4 + k];
      r[c * 4 + row] = s;
    }
  }
  return r;
}

std::array<float, 16> make_perspective(float fovy_rad, float aspect, float zn, float zf) {
  const float f = 1.0f / std::tan(fovy_rad * 0.5f);
  std::array<float, 16> m{};
  m[0] = f / std::max(0.05f, aspect);
  m[5] = f;
  m[10] = (zf + zn) / (zn - zf);
  m[11] = -1.0f;
  m[14] = (2.0f * zf * zn) / (zn - zf);
  return m;
}

std::array<float, 16> make_look_at(float ex, float ey, float ez,
                                   float cx, float cy, float cz,
                                   float ux, float uy, float uz) {
  float fx = cx - ex, fy = cy - ey, fz = cz - ez;
  const float fl = std::sqrt(fx * fx + fy * fy + fz * fz) + 1e-6f;
  fx /= fl; fy /= fl; fz /= fl;

  float sx = fy * uz - fz * uy;
  float sy = fz * ux - fx * uz;
  float sz = fx * uy - fy * ux;
  const float sl = std::sqrt(sx * sx + sy * sy + sz * sz) + 1e-6f;
  sx /= sl; sy /= sl; sz /= sl;

  const float vx = sy * fz - sz * fy;
  const float vy = sz * fx - sx * fz;
  const float vz = sx * fy - sy * fx;

  std::array<float, 16> m{};
  m[0] = sx;  m[4] = sy;  m[8]  = sz;  m[12] = -(sx * ex + sy * ey + sz * ez);
  m[1] = vx;  m[5] = vy;  m[9]  = vz;  m[13] = -(vx * ex + vy * ey + vz * ez);
  m[2] = -fx; m[6] = -fy; m[10] = -fz; m[14] =  (fx * ex + fy * ey + fz * ez);
  m[15] = 1.0f;
  return m;
}

struct ProjVert {
  float sx = 0.0f, sy = 0.0f, depth = 1.0f;
  Rgb col{};
  bool valid = false;
};

ProjVert project_pt(const std::array<float, 16>& mvp, float x, float y, float z, int w, int h, Rgb c) {
  const float cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
  const float cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
  const float cz = mvp[2] * x + mvp[6] * y + mvp[10] * z + mvp[14];
  const float cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
  ProjVert pv;
  if (cw <= 1e-4f) return pv;
  const float inv_w = 1.0f / cw;
  const float ndc_x = cx * inv_w;
  const float ndc_y = cy * inv_w;
  const float ndc_z = cz * inv_w;
  if (ndc_z < -1.0f || ndc_z > 1.0f) return pv;
  pv.sx = (ndc_x * 0.5f + 0.5f) * static_cast<float>(w - 1);
  pv.sy = (0.5f - ndc_y * 0.5f) * static_cast<float>(h - 1);
  pv.depth = ndc_z;
  pv.col = c;
  pv.valid = true;
  return pv;
}

void draw_line_z(RgbCanvas& out, std::vector<float>& zbuf, const ProjVert& a, const ProjVert& b, Rgb col) {
  if (!a.valid || !b.valid) return;
  const int x0 = static_cast<int>(std::round(a.sx));
  const int y0 = static_cast<int>(std::round(a.sy));
  const int x1 = static_cast<int>(std::round(b.sx));
  const int y1 = static_cast<int>(std::round(b.sy));
  const int dx = std::abs(x1 - x0);
  const int dy = std::abs(y1 - y0);
  const int steps = std::max(1, std::max(dx, dy));
  for (int i = 0; i <= steps; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(steps);
    const int px = static_cast<int>(std::round(a.sx + (b.sx - a.sx) * t));
    const int py = static_cast<int>(std::round(a.sy + (b.sy - a.sy) * t));
    const float pz = a.depth + (b.depth - a.depth) * t;
    if (px >= 0 && px < out.width && py >= 0 && py < out.height) {
      const size_t idx = static_cast<size_t>(py * out.width + px);
      if (pz <= zbuf[idx] + 1e-4f) {
        zbuf[idx] = pz;
        out.set_pixel(px, py, col);
      }
    }
  }
}

void raster_tri_z(RgbCanvas& out, std::vector<float>& zbuf,
                  const ProjVert& v0, const ProjVert& v1, const ProjVert& v2) {
  if (!v0.valid || !v1.valid || !v2.valid) return;
  const int min_x = std::max(0, static_cast<int>(std::floor(std::min({v0.sx, v1.sx, v2.sx}))));
  const int max_x = std::min(out.width - 1, static_cast<int>(std::ceil(std::max({v0.sx, v1.sx, v2.sx}))));
  const int min_y = std::max(0, static_cast<int>(std::floor(std::min({v0.sy, v1.sy, v2.sy}))));
  const int max_y = std::min(out.height - 1, static_cast<int>(std::ceil(std::max({v0.sy, v1.sy, v2.sy}))));
  if (min_x > max_x || min_y > max_y) return;

  auto edge = [](float ax, float ay, float bx, float by, float px, float py) {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
  };
  const float area = edge(v0.sx, v0.sy, v1.sx, v1.sy, v2.sx, v2.sy);
  if (std::fabs(area) < 1e-4f) return;
  const float inv_area = 1.0f / area;

  for (int y = min_y; y <= max_y; ++y) {
    const float py = static_cast<float>(y) + 0.5f;
    for (int x = min_x; x <= max_x; ++x) {
      const float px = static_cast<float>(x) + 0.5f;
      const float w0 = edge(v1.sx, v1.sy, v2.sx, v2.sy, px, py) * inv_area;
      const float w1 = edge(v2.sx, v2.sy, v0.sx, v0.sy, px, py) * inv_area;
      const float w2 = 1.0f - w0 - w1;
      if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
        const float z = w0 * v0.depth + w1 * v1.depth + w2 * v2.depth;
        const size_t idx = static_cast<size_t>(y * out.width + x);
        if (z < zbuf[idx]) {
          zbuf[idx] = z;
          Rgb c{
              static_cast<uint8_t>(std::clamp(w0 * v0.col.r + w1 * v1.col.r + w2 * v2.col.r, 0.0f, 255.0f)),
              static_cast<uint8_t>(std::clamp(w0 * v0.col.g + w1 * v1.col.g + w2 * v2.col.g, 0.0f, 255.0f)),
              static_cast<uint8_t>(std::clamp(w0 * v0.col.b + w1 * v1.col.b + w2 * v2.col.b, 0.0f, 255.0f)),
          };
          out.set_pixel(x, y, c);
        }
      }
    }
  }
}

float sample_ts_val(const TimeSeriesData* ts, int t_idx, int s_idx) {
  if (!ts || ts->data.empty() || ts->shape[0] <= 0 || ts->shape[2] <= 0) return 0.0f;
  const int64_t T = ts->shape[0];
  const int64_t V = std::max<int64_t>(1, ts->shape[1]);
  const int64_t S = ts->shape[2];
  const int64_t M = std::max<int64_t>(1, ts->shape[3]);
  const int64_t t = std::clamp<int64_t>(t_idx, 0, T - 1);
  if (s_idx < 0 || s_idx >= S) return 0.0f;
  const size_t idx = static_cast<size_t>((t * V * S + s_idx) * M);
  return (idx < ts->data.size()) ? ts->data[idx] : 0.0f;
}

}  // namespace

TuiPalette get_tui_palette(TuiTheme theme) {
  TuiPalette p;
  switch (theme) {
    case TuiTheme::AmberTerminal:
      p.name = "AMBER-TERMINAL";
      p.bg_dark = {16, 11, 5};
      p.bg_panel = {24, 16, 7};
      p.bg_child = {12, 8, 4};
      p.accent = {255, 176, 0};
      p.secondary = {255, 92, 0};
      p.warn = {255, 220, 64};
      p.danger = {255, 64, 64};
      p.text = {255, 212, 120};
      p.text_dim = {155, 118, 62};
      p.border = {120, 76, 22};
      break;
    case TuiTheme::Synthwave:
      p.name = "SYNTHWAVE";
      p.bg_dark = {14, 11, 22};
      p.bg_panel = {22, 16, 34};
      p.bg_child = {11, 8, 18};
      p.accent = {0, 240, 255};
      p.secondary = {255, 42, 134};
      p.warn = {255, 204, 52};
      p.danger = {255, 52, 92};
      p.text = {230, 242, 255};
      p.text_dim = {128, 138, 186};
      p.border = {76, 52, 112};
      break;
    case TuiTheme::BorlandTui:
      p.name = "BORLAND-TUI";
      p.bg_dark = {6, 14, 36};
      p.bg_panel = {11, 24, 56};
      p.bg_child = {5, 10, 28};
      p.accent = {42, 240, 255};
      p.secondary = {255, 225, 52};
      p.warn = {255, 184, 38};
      p.danger = {255, 76, 76};
      p.text = {236, 245, 255};
      p.text_dim = {128, 162, 210};
      p.border = {48, 88, 160};
      break;
    case TuiTheme::PhosphorCrt:
    default:
      p.name = "PHOSPHOR-CRT";
      p.bg_dark = {11, 15, 12};
      p.bg_panel = {17, 22, 18};
      p.bg_child = {9, 12, 10};
      p.accent = {52, 255, 102};
      p.secondary = {255, 176, 0};
      p.warn = {255, 200, 26};
      p.danger = {255, 68, 68};
      p.text = {214, 245, 220};
      p.text_dim = {115, 154, 126};
      p.border = {42, 80, 52};
      break;
  }
  return p;
}

Rgb sample_colormap(ColorMap cmap, float t01) {
  static constexpr Rgb kPhos[5] = {
      {8, 16, 10}, {14, 64, 30}, {38, 184, 76}, {166, 242, 64}, {255, 242, 140}};
  static constexpr Rgb kDiv[5] = {
      {26, 140, 255}, {16, 62, 108}, {20, 23, 26}, {140, 56, 14}, {255, 176, 14}};
  static constexpr Rgb kPlasma[5] = {
      {13, 8, 38}, {90, 20, 140}, {210, 52, 115}, {252, 148, 38}, {250, 245, 64}};

  const Rgb* lut = kPhos;
  if (cmap == ColorMap::Diverging) lut = kDiv;
  else if (cmap == ColorMap::Plasma) lut = kPlasma;

  const float u = std::clamp(t01, 0.0f, 1.0f) * 4.0f;
  const int i = std::min(3, static_cast<int>(u));
  return lerp_rgb(lut[i], lut[i + 1], u - static_cast<float>(i));
}

void RgbCanvas::resize(int w, int h) {
  width = std::max(1, w);
  height = std::max(1, h);
  rgb.assign(static_cast<size_t>(width) * static_cast<size_t>(height) * 3u, 0u);
}

void RgbCanvas::clear(Rgb c) {
  const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
  rgb.resize(n * 3u);
  for (size_t i = 0; i < n; ++i) {
    rgb[i * 3 + 0] = c.r;
    rgb[i * 3 + 1] = c.g;
    rgb[i * 3 + 2] = c.b;
  }
}

void RgbCanvas::set_pixel(int x, int y, Rgb c) {
  if (x < 0 || x >= width || y < 0 || y >= height) return;
  const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
  rgb[idx + 0] = c.r;
  rgb[idx + 1] = c.g;
  rgb[idx + 2] = c.b;
}

void RgbCanvas::blend_pixel(int x, int y, Rgb c, float alpha) {
  if (x < 0 || x >= width || y < 0 || y >= height) return;
  const float a = std::clamp(alpha, 0.0f, 1.0f);
  const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)) * 3u;
  rgb[idx + 0] = static_cast<uint8_t>(rgb[idx + 0] * (1.0f - a) + c.r * a);
  rgb[idx + 1] = static_cast<uint8_t>(rgb[idx + 1] * (1.0f - a) + c.g * a);
  rgb[idx + 2] = static_cast<uint8_t>(rgb[idx + 2] * (1.0f - a) + c.b * a);
}

void RgbCanvas::draw_line(int x0, int y0, int x1, int y1, Rgb c) {
  int dx = std::abs(x1 - x0), sx = (x0 < x1) ? 1 : -1;
  int dy = -std::abs(y1 - y0), sy = (y0 < y1) ? 1 : -1;
  int err = dx + dy;
  for (;;) {
    set_pixel(x0, y0, c);
    if (x0 == x1 && y0 == y1) break;
    const int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x0 += sx; }
    if (e2 <= dx) { err += dx; y0 += sy; }
  }
}

void RgbCanvas::draw_rect(int x0, int y0, int w, int h, Rgb c) {
  if (w <= 0 || h <= 0) return;
  draw_line(x0, y0, x0 + w - 1, y0, c);
  draw_line(x0, y0 + h - 1, x0 + w - 1, y0 + h - 1, c);
  draw_line(x0, y0, x0, y0 + h - 1, c);
  draw_line(x0 + w - 1, y0, x0 + w - 1, y0 + h - 1, c);
}

void RgbCanvas::draw_rect_filled(int x0, int y0, int w, int h, Rgb c) {
  const int ax = std::max(0, x0);
  const int ay = std::max(0, y0);
  const int bx = std::min(width, x0 + w);
  const int by = std::min(height, y0 + h);
  for (int y = ay; y < by; ++y) {
    for (int x = ax; x < bx; ++x) set_pixel(x, y, c);
  }
}

void RgbCanvas::draw_circle_filled(int cx, int cy, int rad, Rgb c) {
  const int r2 = rad * rad;
  for (int dy = -rad; dy <= rad; ++dy) {
    for (int dx = -rad; dx <= rad; ++dx) {
      if (dx * dx + dy * dy <= r2) set_pixel(cx + dx, cy + dy, c);
    }
  }
}

void RgbCanvas::draw_text_5x7(int x, int y, const std::string& text, Rgb c, int scale) {
  scale = std::max(1, scale);
  int cx = x;
  for (char ch : text) {
    const uint8_t* g = glyph_5x7(ch);
    for (int col = 0; col < 5; ++col) {
      const uint8_t bits = g[col];
      for (int row = 0; row < 7; ++row) {
        if ((bits & (1u << row)) != 0u) {
          if (scale == 1) set_pixel(cx + col, y + row, c);
          else draw_rect_filled(cx + col * scale, y + row * scale, scale, scale, c);
        }
      }
    }
    cx += 6 * scale;
    if (cx >= width) break;
  }
}

uint64_t RgbCanvas::content_hash() const {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
  mix(static_cast<uint64_t>(width));
  mix(static_cast<uint64_t>(height));
  const size_t step = std::max<size_t>(1, rgb.size() / 4096u);
  for (size_t i = 0; i < rgb.size(); i += step) mix(rgb[i]);
  return h;
}

void render_brain_3d(RgbCanvas& out, const SoftBrainScene& scene,
                     const SoftBrainCamera& cam, const TuiPalette& pal) {
  if (out.width < 32 || out.height < 32) out.resize(480, 320);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);

  std::vector<float> zbuf(static_cast<size_t>(out.width) * static_cast<size_t>(out.height),
                          std::numeric_limits<float>::infinity());

  const float yr = cam.yaw_deg * kPi / 180.0f;
  const float pr = std::clamp(cam.pitch_deg, -85.0f, 85.0f) * kPi / 180.0f;
  const float ex = cam.distance * std::cos(pr) * std::cos(yr);
  const float ey = cam.distance * std::cos(pr) * std::sin(yr);
  const float ez = cam.distance * std::sin(pr);

  const auto proj = make_perspective(45.0f * kPi / 180.0f,
                                     static_cast<float>(out.width) / static_cast<float>(out.height),
                                     1.0f, 2000.0f);
  const auto view = make_look_at(ex, ey, ez, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f);
  const auto mvp = mul_mat4(proj, view);

  const float l_len = std::sqrt(ex * ex + ey * ey + ez * ez) + 1e-6f;
  const float lx = ex / l_len, ly = ey / l_len, lz = ez / l_len;

  float ts_min = -1.0f, ts_max = 1.0f;
  if (scene.ts && !scene.ts->data.empty()) {
    const auto [it_min, it_max] = std::minmax_element(scene.ts->data.begin(), scene.ts->data.end());
    ts_min = *it_min;
    ts_max = std::max(*it_min + 1e-4f, *it_max);
  }
  auto norm_ts = [&](float v) { return std::clamp((v - ts_min) / (ts_max - ts_min), 0.0f, 1.0f); };

  // 1. Cortical Surface
  if (scene.surf && (cam.mode == 0 || cam.mode == 2)) {
    const auto& s = *scene.surf;
    const size_t nv = static_cast<size_t>(s.number_of_vertices);
    const size_t nt = static_cast<size_t>(s.number_of_triangles);
    std::vector<ProjVert> pv(nv);
    const bool has_rm = scene.rm && scene.rm->array_data.size() == nv;
    const bool has_ts = scene.ts && !scene.ts->data.empty();

    for (size_t i = 0; i < nv; ++i) {
      float x = static_cast<float>(s.vertices[i * 3 + 0]);
      const float y = static_cast<float>(s.vertices[i * 3 + 1]);
      const float z = static_cast<float>(s.vertices[i * 3 + 2]);
      if (cam.split_hemispheres) x += (x < 0.0f) ? -14.0f : 14.0f;

      float nx = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 0]) : 0.0f;
      float ny = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 1]) : 0.0f;
      float nz = (i * 3 + 2 < s.vertex_normals.size()) ? static_cast<float>(s.vertex_normals[i * 3 + 2]) : 1.0f;
      const float nl = std::sqrt(nx * nx + ny * ny + nz * nz) + 1e-6f;
      nx /= nl; ny /= nl; nz /= nl;

      Rgb base = pal.accent;
      if (has_ts && has_rm) {
        const int rid = static_cast<int>(scene.rm->array_data[i]);
        base = sample_colormap(ColorMap::Plasma, norm_ts(sample_ts_val(scene.ts, cam.scrub_time_idx, rid)));
      } else if (has_rm) {
        const float h = static_cast<float>(scene.rm->array_data[i] % 16) / 15.0f;
        base = sample_colormap(ColorMap::Phosphor, 0.25f + 0.65f * h);
      } else {
        base = lerp_rgb(pal.border, pal.accent, 0.65f);
      }
      const float diff = std::max(0.0f, std::fabs(nx * lx + ny * ly + nz * lz));
      const float shade = (cam.mode == 2) ? (0.20f + 0.30f * diff) : (0.28f + 0.72f * diff);
      Rgb lit{
          static_cast<uint8_t>(std::min(255.0f, base.r * shade)),
          static_cast<uint8_t>(std::min(255.0f, base.g * shade)),
          static_cast<uint8_t>(std::min(255.0f, base.b * shade)),
      };
      pv[i] = project_pt(mvp, x, y, z, out.width, out.height, lit);
    }

    const size_t tri_step = (nt > 12000u) ? 2u : 1u;
    for (size_t t = 0; t < nt; t += tri_step) {
      const size_t i0 = static_cast<size_t>(s.triangles[t * 3 + 0]);
      const size_t i1 = static_cast<size_t>(s.triangles[t * 3 + 1]);
      const size_t i2 = static_cast<size_t>(s.triangles[t * 3 + 2]);
      if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
      if (cam.wireframe || cam.mode == 2) {
        draw_line_z(out, zbuf, pv[i0], pv[i1], pv[i0].col);
        draw_line_z(out, zbuf, pv[i1], pv[i2], pv[i1].col);
        draw_line_z(out, zbuf, pv[i2], pv[i0], pv[i2].col);
      } else {
        raster_tri_z(out, zbuf, pv[i0], pv[i1], pv[i2]);
      }
    }
  }

  // 2. Connectome 3D (or fallback when no surface exists in mode 0)
  if (scene.conn && (cam.mode == 1 || (cam.mode == 0 && !scene.surf))) {
    const auto& c = *scene.conn;
    const size_t N = static_cast<size_t>(c.number_of_regions);
    double wmax = 1e-9;
    for (double w : c.weights) wmax = std::max(wmax, std::fabs(w));
    const double thr = wmax * static_cast<double>(cam.edge_threshold);

    std::vector<ProjVert> nodes(N);
    for (size_t i = 0; i < N; ++i) {
      float x = static_cast<float>(c.centres[i * 3 + 0]);
      const float y = static_cast<float>(c.centres[i * 3 + 1]);
      const float z = static_cast<float>(c.centres[i * 3 + 2]);
      if (cam.split_hemispheres) x += (x < 0.0f) ? -14.0f : 14.0f;
      Rgb nc = pal.accent;
      if (scene.ts && !scene.ts->data.empty() && static_cast<int64_t>(i) < scene.ts->shape[2]) {
        nc = sample_colormap(ColorMap::Plasma, norm_ts(sample_ts_val(scene.ts, cam.scrub_time_idx, static_cast<int>(i))));
      }
      nodes[i] = project_pt(mvp, x, y, z, out.width, out.height, nc);
    }

    for (size_t i = 0; i < N; ++i) {
      for (size_t j = i + 1; j < N; ++j) {
        const double w = std::max(std::fabs(c.weights[i * N + j]), std::fabs(c.weights[j * N + i]));
        if (w <= thr) continue;
        const Rgb ec = lerp_rgb(pal.border, pal.secondary, static_cast<float>(w / wmax));
        draw_line_z(out, zbuf, nodes[i], nodes[j], ec);
      }
    }
    for (size_t i = 0; i < N; ++i) {
      if (!nodes[i].valid) continue;
      out.draw_circle_filled(static_cast<int>(nodes[i].sx), static_cast<int>(nodes[i].sy), 5, nodes[i].col);
      out.draw_circle_filled(static_cast<int>(nodes[i].sx) - 1, static_cast<int>(nodes[i].sy) - 1, 1, pal.text);
    }
  }

  // 3. Sensors 3D
  if (scene.sensors && cam.mode == 2) {
    const auto& sn = *scene.sensors;
    for (int64_t i = 0; i < sn.number_of_sensors; ++i) {
      const float x = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 0)]);
      const float y = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 1)]);
      const float z = static_cast<float>(sn.locations[static_cast<size_t>(i * 3 + 2)]);
      Rgb col = pal.secondary;
      if (scene.ts && !scene.ts->data.empty() && i < scene.ts->shape[2]) {
        col = sample_colormap(ColorMap::Plasma, norm_ts(sample_ts_val(scene.ts, cam.scrub_time_idx, static_cast<int>(i))));
      }
      const ProjVert p = project_pt(mvp, x, y, z, out.width, out.height, col);
      if (p.valid) out.draw_circle_filled(static_cast<int>(p.sx), static_cast<int>(p.sy), 4, col);
    }
  }

  // 4. White-matter Tracts
  if (scene.tracts && cam.mode == 3) {
    const auto& tr = *scene.tracts;
    for (size_t k = 0; k + 1 < tr.tract_start_idx.size(); ++k) {
      const uint64_t a = tr.tract_start_idx[k];
      const uint64_t b = tr.tract_start_idx[k + 1];
      for (uint64_t p = a; p + 1 < b && (p + 1) * 3 + 2 < tr.vertices.size(); ++p) {
        const float* p0 = &tr.vertices[p * 3];
        const float* p1 = &tr.vertices[(p + 1) * 3];
        const float dx = std::fabs(p1[0] - p0[0]);
        const float dy = std::fabs(p1[1] - p0[1]);
        const float dz = std::fabs(p1[2] - p0[2]);
        const float n = std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-6f;
        const Rgb tc{to_u8(dx / n), to_u8(dy / n), to_u8(dz / n)};
        const ProjVert va = project_pt(mvp, p0[0], p0[1], p0[2], out.width, out.height, tc);
        const ProjVert vb = project_pt(mvp, p1[0], p1[1], p1[2], out.width, out.height, tc);
        draw_line_z(out, zbuf, va, vb, tc);
      }
    }
  }

  // Retro HUD overlay inside raster
  const char* modes[4] = {"SURFACE", "CONNECTOME", "SENSORS", "TRACTS"};
  char hud[128];
  std::snprintf(hud, sizeof(hud), "3D:%s YAW:%.0f PIT:%.0f%s%s",
                modes[std::clamp(cam.mode, 0, 3)], cam.yaw_deg, cam.pitch_deg,
                cam.split_hemispheres ? " HEMI" : "", cam.wireframe ? " WIRE" : "");
  out.draw_rect_filled(4, 4, std::min(out.width - 8, static_cast<int>(std::string(hud).size()) * 6 + 8), 13, pal.bg_dark);
  out.draw_text_5x7(8, 7, hud, pal.accent);
  if (!scene.conn && !scene.surf && !scene.sensors && !scene.tracts) {
    out.draw_text_5x7(16, out.height / 2 - 4, "NO 3D GEOMETRY LOADED (PRESS K IN F1:DATA)", pal.text_dim);
  }
}

void render_timeseries_plot(RgbCanvas& out, const TimeSeriesData& ts,
                            int ch_offset, int max_ch, int scrub_t,
                            const TuiPalette& pal) {
  if (out.width < 32 || out.height < 32) out.resize(480, 260);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);

  const int T = static_cast<int>(ts.shape[0]);
  const int S = static_cast<int>(ts.shape[2]);
  if (T <= 1 || S <= 0 || ts.data.empty()) {
    out.draw_text_5x7(12, out.height / 2, "EMPTY TIMESERIES", pal.text_dim);
    return;
  }

  const int ch0 = std::clamp(ch_offset, 0, std::max(0, S - 1));
  const int n_ch = std::min(std::max(1, max_ch), S - ch0);
  const int pad_l = 48, pad_r = 10, pad_t = 22, pad_b = 18;
  const int pw = std::max(16, out.width - pad_l - pad_r);
  const int ph = std::max(16, out.height - pad_t - pad_b);

  char hdr[128];
  std::snprintf(hdr, sizeof(hdr), "OSC // %s [%dT X %dCH DT=%.1fMS]",
                ts.title.c_str(), T, S, ts.sample_period);
  out.draw_text_5x7(6, 6, hdr, pal.accent);

  // Grid lines
  for (int g = 0; g <= 4; ++g) {
    const int gx = pad_l + (pw * g) / 4;
    out.draw_line(gx, pad_t, gx, pad_t + ph, pal.bg_panel);
  }

  const float lane_h = static_cast<float>(ph) / static_cast<float>(n_ch);
  for (int k = 0; k < n_ch; ++k) {
    const int s = ch0 + k;
    float mn = 1e30f, mx = -1e30f;
    for (int t = 0; t < T; ++t) {
      const float v = sample_ts_val(&ts, t, s);
      mn = std::min(mn, v);
      mx = std::max(mx, v);
    }
    const float span = std::max(1e-5f, mx - mn);
    const float mid_y = static_cast<float>(pad_t) + (static_cast<float>(k) + 0.5f) * lane_h;

    const std::string lbl = (s < static_cast<int>(ts.space_labels.size()))
        ? ts.space_labels[static_cast<size_t>(s)].substr(0, 6)
        : ("CH" + std::to_string(s));
    out.draw_text_5x7(4, static_cast<int>(mid_y) - 3, lbl, pal.text_dim);

    const Rgb col = (k % 2 == 0) ? pal.accent : pal.secondary;
    int prev_x = -1, prev_y = -1;
    const int step = std::max(1, T / std::max(1, pw));
    for (int t = 0; t < T; t += step) {
      const float v = sample_ts_val(&ts, t, s);
      const float norm = (v - mn) / span - 0.5f;
      const int px = pad_l + (t * (pw - 1)) / std::max(1, T - 1);
      const int py = static_cast<int>(mid_y - norm * (lane_h * 0.78f));
      if (prev_x >= 0) out.draw_line(prev_x, prev_y, px, py, col);
      prev_x = px;
      prev_y = py;
    }
  }

  if (scrub_t >= 0 && scrub_t < T) {
    const int cx = pad_l + (scrub_t * (pw - 1)) / std::max(1, T - 1);
    out.draw_line(cx, pad_t, cx, pad_t + ph, pal.warn);
  }
}

void render_live_oscilloscope(RgbCanvas& out, const app::LivePreviewSnapshot& snap,
                              const TuiPalette& pal) {
  TimeSeriesData tmp;
  tmp.title = "LIVE SIM STREAM";
  tmp.sample_period = snap.dt_ms;
  tmp.shape = {snap.n_time, 1, snap.n_chan, 1};
  tmp.data = snap.trace_samples;
  tmp.space_labels = snap.labels;
  render_timeseries_plot(out, tmp, 0, std::min(8, std::max(1, snap.n_chan)), -1, pal);
}

void render_heatmap_plot(RgbCanvas& out, const double* data, int rows, int cols,
                         const std::string& title, ColorMap cmap,
                         const TuiPalette& pal, double vmin, double vmax) {
  if (out.width < 32 || out.height < 32) out.resize(400, 300);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);
  out.draw_text_5x7(8, 6, title, pal.accent);

  if (!data || rows <= 0 || cols <= 0) {
    out.draw_text_5x7(12, out.height / 2, "NO MATRIX DATA", pal.text_dim);
    return;
  }

  if (vmax <= vmin) {
    vmin = 1e30;
    vmax = -1e30;
    for (int i = 0; i < rows * cols; ++i) {
      if (std::isfinite(data[i])) {
        vmin = std::min(vmin, data[i]);
        vmax = std::max(vmax, data[i]);
      }
    }
    if (vmax <= vmin) { vmin = 0.0; vmax = 1.0; }
  }

  const int pad_l = 12, pad_t = 22, pad_r = 34, pad_b = 18;
  const int pw = std::max(16, out.width - pad_l - pad_r);
  const int ph = std::max(16, out.height - pad_t - pad_b);
  const int sq = std::min(pw, ph);
  const int ox = pad_l + (pw - sq) / 2;
  const int oy = pad_t + (ph - sq) / 2;

  for (int py = 0; py < sq; ++py) {
    const int r = std::min(rows - 1, (py * rows) / sq);
    for (int px = 0; px < sq; ++px) {
      const int c = std::min(cols - 1, (px * cols) / sq);
      const double v = data[r * cols + c];
      const float t = std::isfinite(v)
          ? static_cast<float>((v - vmin) / std::max(1e-12, vmax - vmin)) : 0.0f;
      out.set_pixel(ox + px, oy + py, sample_colormap(cmap, t));
    }
  }
  out.draw_rect(ox - 1, oy - 1, sq + 2, sq + 2, pal.border);

  // Colorbar
  const int cbx = ox + sq + 8;
  for (int py = 0; py < sq; ++py) {
    const float t = 1.0f - static_cast<float>(py) / static_cast<float>(std::max(1, sq - 1));
    out.draw_line(cbx, oy + py, cbx + 8, oy + py, sample_colormap(cmap, t));
  }
  char bbuf[64];
  std::snprintf(bbuf, sizeof(bbuf), "MIN:%.2G MAX:%.2G [%dx%d]", vmin, vmax, rows, cols);
  out.draw_text_5x7(8, out.height - 12, bbuf, pal.text_dim);
}

void render_line_curves_plot(RgbCanvas& out, const std::string& title,
                             const std::vector<std::string>& labels,
                             const std::vector<std::vector<double>>& xs,
                             const std::vector<std::vector<double>>& ys,
                             const TuiPalette& pal, bool diag_ref) {
  if (out.width < 32 || out.height < 32) out.resize(440, 260);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);
  out.draw_text_5x7(8, 6, title, pal.accent);

  double xmin = 1e30, xmax = -1e30, ymin = 1e30, ymax = -1e30;
  for (size_t s = 0; s < ys.size(); ++s) {
    const size_t n = ys[s].size();
    for (size_t i = 0; i < n; ++i) {
      const double xv = (s < xs.size() && i < xs[s].size()) ? xs[s][i] : static_cast<double>(i);
      const double yv = ys[s][i];
      if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
      xmin = std::min(xmin, xv); xmax = std::max(xmax, xv);
      ymin = std::min(ymin, yv); ymax = std::max(ymax, yv);
    }
  }
  if (diag_ref) { xmin = std::min(xmin, 0.0); xmax = std::max(xmax, 1.0); ymin = std::min(ymin, 0.0); ymax = std::max(ymax, 1.0); }
  if (xmax <= xmin) { xmin = 0.0; xmax = 1.0; }
  if (ymax <= ymin) { ymin = 0.0; ymax = 1.0; }

  const int pad_l = 42, pad_r = 12, pad_t = 24, pad_b = 22;
  const int pw = std::max(16, out.width - pad_l - pad_r);
  const int ph = std::max(16, out.height - pad_t - pad_b);
  out.draw_rect(pad_l, pad_t, pw, ph, pal.border);

  auto mx = [&](double x) { return pad_l + static_cast<int>((x - xmin) / (xmax - xmin) * (pw - 1)); };
  auto my = [&](double y) { return pad_t + ph - 1 - static_cast<int>((y - ymin) / (ymax - ymin) * (ph - 1)); };

  if (diag_ref) out.draw_line(mx(0.0), my(0.0), mx(1.0), my(1.0), pal.text_dim);

  const Rgb palette_cols[4] = {pal.accent, pal.secondary, pal.warn, pal.danger};
  int leg_x = pad_l + 6;
  for (size_t s = 0; s < ys.size(); ++s) {
    const Rgb col = palette_cols[s % 4];
    const size_t n = ys[s].size();
    int px_prev = -1, py_prev = -1;
    for (size_t i = 0; i < n; ++i) {
      const double xv = (s < xs.size() && i < xs[s].size()) ? xs[s][i] : static_cast<double>(i);
      const double yv = ys[s][i];
      if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
      const int px = mx(xv), py = my(yv);
      if (px_prev >= 0) out.draw_line(px_prev, py_prev, px, py, col);
      px_prev = px; py_prev = py;
    }
    if (s < labels.size() && !labels[s].empty()) {
      out.draw_text_5x7(leg_x, pad_t + 4, labels[s], col);
      leg_x += static_cast<int>(labels[s].size()) * 6 + 12;
    }
  }

  char bbuf[64];
  std::snprintf(bbuf, sizeof(bbuf), "X:[%.2G..%.2G] Y:[%.2G..%.2G]", xmin, xmax, ymin, ymax);
  out.draw_text_5x7(pad_l, out.height - 12, bbuf, pal.text_dim);
}

void render_sbi_corner_plot(RgbCanvas& out, const PosteriorResultData& pr, const TuiPalette& pal) {
  if (out.width < 64 || out.height < 64) out.resize(440, 320);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);
  out.draw_text_5x7(8, 6, "SBI CORNER PLOT // " + pr.title, pal.accent);

  const int D = static_cast<int>(std::min<int64_t>(4, pr.param_dim));
  const int N = static_cast<int>(pr.n_samples);
  if (D <= 0 || N <= 0 || pr.samples.size() < static_cast<size_t>(N * pr.param_dim)) return;

  std::vector<double> dmin(static_cast<size_t>(D), 1e30), dmax(static_cast<size_t>(D), -1e30);
  for (int i = 0; i < N; ++i) {
    for (int d = 0; d < D; ++d) {
      const double v = pr.samples[static_cast<size_t>(i * pr.param_dim + d)];
      dmin[static_cast<size_t>(d)] = std::min(dmin[static_cast<size_t>(d)], v);
      dmax[static_cast<size_t>(d)] = std::max(dmax[static_cast<size_t>(d)], v);
    }
  }
  for (int d = 0; d < D; ++d) {
    if (dmax[static_cast<size_t>(d)] <= dmin[static_cast<size_t>(d)]) dmax[static_cast<size_t>(d)] = dmin[static_cast<size_t>(d)] + 1e-4;
  }

  const int pad = 10;
  const int top_y = 22;
  const int cell_w = std::max(24, (out.width - pad * (D + 1)) / D);
  const int cell_h = std::max(24, (out.height - top_y - pad * (D + 1)) / D);

  for (int r = 0; r < D; ++r) {
    for (int c = 0; c <= r; ++c) {
      const int x0 = pad + c * (cell_w + pad);
      const int y0 = top_y + r * (cell_h + pad);
      out.draw_rect(x0, y0, cell_w, cell_h, pal.border);
      if (r == c) {
        // 1D Histogram
        constexpr int B = 16;
        int bins[B]{};
        int bmax = 1;
        for (int i = 0; i < N; ++i) {
          const double v = pr.samples[static_cast<size_t>(i * pr.param_dim + c)];
          const int b = std::clamp(static_cast<int>((v - dmin[c]) / (dmax[c] - dmin[c]) * B), 0, B - 1);
          bmax = std::max(bmax, ++bins[b]);
        }
        const float bw = static_cast<float>(cell_w - 4) / static_cast<float>(B);
        for (int b = 0; b < B; ++b) {
          const int bh = (bins[b] * (cell_h - 14)) / bmax;
          out.draw_rect_filled(x0 + 2 + static_cast<int>(b * bw), y0 + cell_h - 2 - bh,
                               std::max(1, static_cast<int>(bw) - 1), bh, pal.accent);
        }
        if (c < static_cast<int>(pr.map_estimate.size())) {
          const int mx = x0 + 2 + static_cast<int>((pr.map_estimate[c] - dmin[c]) / (dmax[c] - dmin[c]) * (cell_w - 4));
          out.draw_line(mx, y0 + 2, mx, y0 + cell_h - 2, pal.secondary);
        }
        if (c < static_cast<int>(pr.ground_truth_theta.size())) {
          const int gx = x0 + 2 + static_cast<int>((pr.ground_truth_theta[c] - dmin[c]) / (dmax[c] - dmin[c]) * (cell_w - 4));
          out.draw_line(gx, y0 + 2, gx, y0 + cell_h - 2, pal.warn);
        }
        const std::string pnm = (c < static_cast<int>(pr.param_names.size()))
            ? pr.param_names[static_cast<size_t>(c)].substr(0, 12) : ("P" + std::to_string(c));
        out.draw_text_5x7(x0 + 3, y0 + 3, pnm, pal.text);
      } else {
        // 2D Density Heatmap
        constexpr int B = 16;
        int grid[B * B]{};
        int gmax = 1;
        for (int i = 0; i < N; ++i) {
          const double vx = pr.samples[static_cast<size_t>(i * pr.param_dim + c)];
          const double vy = pr.samples[static_cast<size_t>(i * pr.param_dim + r)];
          const int bx = std::clamp(static_cast<int>((vx - dmin[c]) / (dmax[c] - dmin[c]) * B), 0, B - 1);
          const int by = std::clamp(static_cast<int>((vy - dmin[r]) / (dmax[r] - dmin[r]) * B), 0, B - 1);
          gmax = std::max(gmax, ++grid[(B - 1 - by) * B + bx]);
        }
        for (int py = 1; py < cell_h - 1; ++py) {
          const int by = std::min(B - 1, (py * B) / std::max(1, cell_h - 2));
          for (int px = 1; px < cell_w - 1; ++px) {
            const int bx = std::min(B - 1, (px * B) / std::max(1, cell_w - 2));
            const float v = static_cast<float>(grid[by * B + bx]) / static_cast<float>(gmax);
            out.set_pixel(x0 + px, y0 + py, sample_colormap(ColorMap::Plasma, v));
          }
        }
        if (c < static_cast<int>(pr.ground_truth_theta.size()) &&
            r < static_cast<int>(pr.ground_truth_theta.size())) {
          const int gx = x0 + 1 + static_cast<int>((pr.ground_truth_theta[c] - dmin[c]) / (dmax[c] - dmin[c]) * (cell_w - 2));
          const int gy = y0 + cell_h - 2 - static_cast<int>((pr.ground_truth_theta[r] - dmin[r]) / (dmax[r] - dmin[r]) * (cell_h - 2));
          out.draw_line(gx - 4, gy, gx + 4, gy, pal.warn);
          out.draw_line(gx, gy - 4, gx, gy + 4, pal.warn);
        }
      }
    }
  }
}

void render_cohort_forest_plot(RgbCanvas& out, const std::string& param_name,
                               const std::vector<CohortForestItem>& items,
                               const TuiPalette& pal) {
  if (out.width < 64 || out.height < 64) out.resize(440, 280);
  out.clear(pal.bg_child);
  out.draw_rect(0, 0, out.width, out.height, pal.border);
  out.draw_text_5x7(8, 6, "COHORT SBI FOREST // " + param_name, pal.accent);

  if (items.empty()) {
    out.draw_text_5x7(12, out.height / 2, "NO COHORT POSTERIORS", pal.text_dim);
    return;
  }

  double ymin = 1e30, ymax = -1e30;
  for (const auto& it : items) {
    ymin = std::min({ymin, it.q05, it.mean});
    ymax = std::max({ymax, it.q95, it.mean});
  }
  const double span = std::max(1e-4, ymax - ymin);
  ymin -= 0.08 * span;
  ymax += 0.08 * span;

  const int pad_l = 44, pad_r = 16, pad_t = 24, pad_b = 26;
  const int pw = std::max(16, out.width - pad_l - pad_r);
  const int ph = std::max(16, out.height - pad_t - pad_b);
  out.draw_rect(pad_l, pad_t, pw, ph, pal.border);

  auto my = [&](double v) { return pad_t + ph - 1 - static_cast<int>((v - ymin) / (ymax - ymin) * (ph - 1)); };

  const int n = static_cast<int>(items.size());
  for (int i = 0; i < n; ++i) {
    const auto& it = items[static_cast<size_t>(i)];
    const int cx = pad_l + ((i + 1) * pw) / (n + 1);
    const int y05 = my(it.q05);
    const int y95 = my(it.q95);
    const int ymu = my(it.mean);
    const Rgb col = (it.tag == "CASE") ? pal.secondary : pal.accent;
    out.draw_line(cx, y05, cx, y95, col);
    out.draw_line(cx - 5, y05, cx + 5, y05, col);
    out.draw_line(cx - 5, y95, cx + 5, y95, col);
    out.draw_circle_filled(cx, ymu, 4, col);
    out.draw_text_5x7(cx - 12, pad_t + ph + 5, it.label.substr(0, 6), pal.text_dim);
  }
  char bbuf[64];
  std::snprintf(bbuf, sizeof(bbuf), "RANGE:[%.3G..%.3G] N=%d", ymin, ymax, n);
  out.draw_text_5x7(8, out.height - 10, bbuf, pal.text_dim);
}

}  // namespace tui
}  // namespace tvb_gui
