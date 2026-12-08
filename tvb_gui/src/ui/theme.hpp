// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <imgui.h>
#include <implot.h>

#include <string>

namespace tvb_gui {
namespace ui {

enum class ThemePreset {
  PhosphorCrt = 0,
  AmberTerminal = 1,
  Synthwave = 2,
  BorlandTui = 3,
};

struct RetroPalette {
  const char* name = "PHOSPHOR-CRT";
  ImVec4 bg_dark{};
  ImVec4 bg_panel{};
  ImVec4 bg_child{};
  ImVec4 accent{};
  ImVec4 secondary{};
  ImVec4 warn{};
  ImVec4 danger{};
  ImVec4 text{};
  ImVec4 text_dim{};
  ImVec4 border{};
  ImVec4 border_hi{};
  ImPlotColormap cmap_sequential = 0;
  ImPlotColormap cmap_diverging = 0;
  ImPlotColormap cmap_plasma = 0;
};

const RetroPalette& active_palette();
ThemePreset active_theme();
void apply_theme(ThemePreset preset);
void cycle_theme();
void register_custom_colormaps();

bool crt_overlay_enabled();
void set_crt_overlay_enabled(bool enabled);
void toggle_crt_overlay();
void draw_crt_bezel_overlay();

// Retro HUD helper widgets
void draw_led_badge(const char* label, const ImVec4& col, bool active = true);
void draw_stepped_progress_bar(double frac_01, const ImVec2& size, const char* overlay = nullptr);
void draw_section_banner(const char* tag, const char* title);

}  // namespace ui
}  // namespace tvb_gui
