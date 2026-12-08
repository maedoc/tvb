// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "theme.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace tvb_gui {
namespace ui {

namespace {

RetroPalette make_palette(ThemePreset p) {
  RetroPalette pal;
  switch (p) {
    case ThemePreset::AmberTerminal:
      pal.name = "AMBER-TERMINAL";
      pal.bg_dark = ImVec4(0.062f, 0.043f, 0.020f, 1.0f);
      pal.bg_panel = ImVec4(0.086f, 0.059f, 0.027f, 1.0f);
      pal.bg_child = ImVec4(0.051f, 0.035f, 0.016f, 1.0f);
      pal.accent = ImVec4(1.00f, 0.690f, 0.000f, 1.0f);
      pal.secondary = ImVec4(1.00f, 0.333f, 0.000f, 1.0f);
      pal.warn = ImVec4(1.00f, 0.850f, 0.250f, 1.0f);
      pal.danger = ImVec4(1.00f, 0.240f, 0.240f, 1.0f);
      pal.text = ImVec4(1.00f, 0.820f, 0.450f, 1.0f);
      pal.text_dim = ImVec4(0.60f, 0.460f, 0.240f, 1.0f);
      pal.border = ImVec4(0.45f, 0.290f, 0.080f, 1.0f);
      pal.border_hi = ImVec4(1.00f, 0.690f, 0.000f, 1.0f);
      break;
    case ThemePreset::Synthwave:
      pal.name = "SYNTHWAVE";
      pal.bg_dark = ImVec4(0.055f, 0.043f, 0.086f, 1.0f);
      pal.bg_panel = ImVec4(0.082f, 0.063f, 0.125f, 1.0f);
      pal.bg_child = ImVec4(0.043f, 0.033f, 0.068f, 1.0f);
      pal.accent = ImVec4(0.000f, 0.941f, 1.000f, 1.0f);
      pal.secondary = ImVec4(1.000f, 0.165f, 0.522f, 1.0f);
      pal.warn = ImVec4(1.000f, 0.800f, 0.200f, 1.0f);
      pal.danger = ImVec4(1.000f, 0.200f, 0.350f, 1.0f);
      pal.text = ImVec4(0.900f, 0.950f, 1.000f, 1.0f);
      pal.text_dim = ImVec4(0.500f, 0.540f, 0.720f, 1.0f);
      pal.border = ImVec4(0.280f, 0.190f, 0.420f, 1.0f);
      pal.border_hi = ImVec4(0.000f, 0.941f, 1.000f, 1.0f);
      break;
    case ThemePreset::BorlandTui:
      pal.name = "BORLAND-TUI";
      pal.bg_dark = ImVec4(0.024f, 0.055f, 0.141f, 1.0f);
      pal.bg_panel = ImVec4(0.043f, 0.094f, 0.220f, 1.0f);
      pal.bg_child = ImVec4(0.018f, 0.040f, 0.105f, 1.0f);
      pal.accent = ImVec4(0.160f, 0.940f, 1.000f, 1.0f);
      pal.secondary = ImVec4(1.000f, 0.880f, 0.200f, 1.0f);
      pal.warn = ImVec4(1.000f, 0.720f, 0.150f, 1.0f);
      pal.danger = ImVec4(1.000f, 0.300f, 0.300f, 1.0f);
      pal.text = ImVec4(0.920f, 0.960f, 1.000f, 1.0f);
      pal.text_dim = ImVec4(0.500f, 0.630f, 0.820f, 1.0f);
      pal.border = ImVec4(0.180f, 0.340f, 0.620f, 1.0f);
      pal.border_hi = ImVec4(1.000f, 0.880f, 0.200f, 1.0f);
      break;
    case ThemePreset::PhosphorCrt:
    default:
      pal.name = "PHOSPHOR-CRT";
      pal.bg_dark = ImVec4(0.043f, 0.059f, 0.047f, 1.0f);
      pal.bg_panel = ImVec4(0.067f, 0.086f, 0.071f, 1.0f);
      pal.bg_child = ImVec4(0.035f, 0.047f, 0.039f, 1.0f);
      pal.accent = ImVec4(0.200f, 1.000f, 0.400f, 1.0f);
      pal.secondary = ImVec4(1.000f, 0.690f, 0.000f, 1.0f);
      pal.warn = ImVec4(1.000f, 0.780f, 0.100f, 1.0f);
      pal.danger = ImVec4(1.000f, 0.267f, 0.267f, 1.0f);
      pal.text = ImVec4(0.840f, 0.960f, 0.860f, 1.0f);
      pal.text_dim = ImVec4(0.450f, 0.600f, 0.490f, 1.0f);
      pal.border = ImVec4(0.160f, 0.310f, 0.200f, 1.0f);
      pal.border_hi = ImVec4(0.200f, 1.000f, 0.400f, 1.0f);
      break;
  }
  return pal;
}

ThemePreset g_preset = ThemePreset::PhosphorCrt;
RetroPalette g_palette = make_palette(ThemePreset::PhosphorCrt);
bool g_cmaps_registered = false;
bool g_crt_overlay = true;

}  // namespace

const RetroPalette& active_palette() { return g_palette; }
ThemePreset active_theme() { return g_preset; }

void register_custom_colormaps() {
  if (g_cmaps_registered) return;
  if (!ImPlot::GetCurrentContext()) return;
  const ImVec4 kPhos[5] = {
      ImVec4(0.03f, 0.06f, 0.04f, 1.0f),
      ImVec4(0.05f, 0.25f, 0.12f, 1.0f),
      ImVec4(0.15f, 0.72f, 0.30f, 1.0f),
      ImVec4(0.65f, 0.95f, 0.25f, 1.0f),
      ImVec4(1.00f, 0.95f, 0.55f, 1.0f),
  };
  const ImVec4 kDiv[5] = {
      ImVec4(0.10f, 0.55f, 1.00f, 1.0f),
      ImVec4(0.06f, 0.24f, 0.42f, 1.0f),
      ImVec4(0.08f, 0.09f, 0.10f, 1.0f),
      ImVec4(0.55f, 0.22f, 0.05f, 1.0f),
      ImVec4(1.00f, 0.69f, 0.05f, 1.0f),
  };
  const ImVec4 kPlasma[5] = {
      ImVec4(0.05f, 0.03f, 0.15f, 1.0f),
      ImVec4(0.35f, 0.08f, 0.55f, 1.0f),
      ImVec4(0.82f, 0.20f, 0.45f, 1.0f),
      ImVec4(0.99f, 0.58f, 0.15f, 1.0f),
      ImVec4(0.98f, 0.96f, 0.25f, 1.0f),
  };
  g_palette.cmap_sequential = ImPlot::AddColormap("TVB_Phosphor", kPhos, 5, false);
  g_palette.cmap_diverging = ImPlot::AddColormap("TVB_Diverging", kDiv, 5, false);
  g_palette.cmap_plasma = ImPlot::AddColormap("TVB_Plasma", kPlasma, 5, false);
  g_cmaps_registered = true;
}

void apply_theme(ThemePreset preset) {
  const auto old_seq = g_palette.cmap_sequential;
  const auto old_div = g_palette.cmap_diverging;
  const auto old_pls = g_palette.cmap_plasma;
  g_preset = preset;
  g_palette = make_palette(preset);
  g_palette.cmap_sequential = old_seq;
  g_palette.cmap_diverging = old_div;
  g_palette.cmap_plasma = old_pls;

  if (!ImGui::GetCurrentContext()) return;
  register_custom_colormaps();

  ImGuiStyle& st = ImGui::GetStyle();
  st.WindowRounding = 0.0f;
  st.ChildRounding = 0.0f;
  st.FrameRounding = 0.0f;
  st.PopupRounding = 0.0f;
  st.ScrollbarRounding = 0.0f;
  st.GrabRounding = 0.0f;
  st.TabRounding = 0.0f;
  st.WindowBorderSize = 1.0f;
  st.ChildBorderSize = 1.0f;
  st.PopupBorderSize = 1.0f;
  st.FrameBorderSize = 1.0f;
  st.TabBorderSize = 1.0f;
  st.WindowPadding = ImVec2(6.0f, 6.0f);
  st.FramePadding = ImVec2(6.0f, 3.0f);
  st.ItemSpacing = ImVec2(6.0f, 4.0f);

  const auto& p = g_palette;
  auto* c = st.Colors;
  c[ImGuiCol_Text] = p.text;
  c[ImGuiCol_TextDisabled] = p.text_dim;
  c[ImGuiCol_WindowBg] = p.bg_dark;
  c[ImGuiCol_ChildBg] = p.bg_child;
  c[ImGuiCol_PopupBg] = p.bg_panel;
  c[ImGuiCol_Border] = p.border;
  c[ImGuiCol_BorderShadow] = ImVec4(0, 0, 0, 0);
  c[ImGuiCol_FrameBg] = ImVec4(p.bg_child.x * 1.4f, p.bg_child.y * 1.4f, p.bg_child.z * 1.4f, 1.0f);
  c[ImGuiCol_FrameBgHovered] = ImVec4(p.border.x * 1.3f, p.border.y * 1.3f, p.border.z * 1.3f, 0.7f);
  c[ImGuiCol_FrameBgActive] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.25f);
  c[ImGuiCol_TitleBg] = p.bg_dark;
  c[ImGuiCol_TitleBgActive] = ImVec4(p.bg_panel.x * 1.3f, p.bg_panel.y * 1.3f, p.bg_panel.z * 1.3f, 1.0f);
  c[ImGuiCol_TitleBgCollapsed] = p.bg_dark;
  c[ImGuiCol_MenuBarBg] = p.bg_panel;
  c[ImGuiCol_ScrollbarBg] = p.bg_child;
  c[ImGuiCol_ScrollbarGrab] = p.border;
  c[ImGuiCol_ScrollbarGrabHovered] = p.accent;
  c[ImGuiCol_CheckMark] = p.accent;
  c[ImGuiCol_SliderGrab] = p.accent;
  c[ImGuiCol_SliderGrabActive] = p.secondary;
  c[ImGuiCol_Button] = ImVec4(p.bg_panel.x * 1.2f, p.bg_panel.y * 1.2f, p.bg_panel.z * 1.2f, 1.0f);
  c[ImGuiCol_ButtonHovered] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.28f);
  c[ImGuiCol_ButtonActive] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.45f);
  c[ImGuiCol_Header] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.18f);
  c[ImGuiCol_HeaderHovered] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.30f);
  c[ImGuiCol_HeaderActive] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.45f);
  c[ImGuiCol_Separator] = p.border;
  c[ImGuiCol_Tab] = p.bg_panel;
  c[ImGuiCol_TabHovered] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.32f);
  c[ImGuiCol_TabSelected] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.24f);
  c[ImGuiCol_TabDimmed] = p.bg_dark;
  c[ImGuiCol_TabDimmedSelected] = p.bg_panel;
  c[ImGuiCol_DockingPreview] = ImVec4(p.accent.x, p.accent.y, p.accent.z, 0.55f);
  c[ImGuiCol_NavHighlight] = p.secondary;
  c[ImGuiCol_TableHeaderBg] = p.bg_panel;
  c[ImGuiCol_TableBorderStrong] = p.border;
  c[ImGuiCol_TableBorderLight] = ImVec4(p.border.x, p.border.y, p.border.z, 0.45f);

  if (ImPlot::GetCurrentContext()) {
    ImPlotStyle& ps = ImPlot::GetStyle();
    ps.PlotBorderSize = 1.0f;
    ps.MinorAlpha = 0.20f;
    ps.Colors[ImPlotCol_PlotBg] = p.bg_child;
    ps.Colors[ImPlotCol_FrameBg] = p.bg_dark;
    ps.Colors[ImPlotCol_PlotBorder] = p.border;
    ps.Colors[ImPlotCol_AxisText] = p.text_dim;
    ps.Colors[ImPlotCol_AxisGrid] = ImVec4(p.border.x, p.border.y, p.border.z, 0.35f);
    ps.Colors[ImPlotCol_TitleText] = p.accent;
    ps.Colors[ImPlotCol_Selection] = p.secondary;
    ps.Colormap = g_palette.cmap_sequential;
  }
}

void cycle_theme() {
  const int next = (static_cast<int>(g_preset) + 1) % 4;
  apply_theme(static_cast<ThemePreset>(next));
}

bool crt_overlay_enabled() { return g_crt_overlay; }
void set_crt_overlay_enabled(bool enabled) { g_crt_overlay = enabled; }
void toggle_crt_overlay() { g_crt_overlay = !g_crt_overlay; }

void draw_crt_bezel_overlay() {
  if (!g_crt_overlay || !ImGui::GetCurrentContext()) return;
  ImGuiViewport* vp = ImGui::GetMainViewport();
  if (!vp || vp->Size.x <= 4.0f || vp->Size.y <= 4.0f) return;

  ImDrawList* dl = ImGui::GetForegroundDrawList(vp);
  const auto& pal = active_palette();
  const float x0 = vp->Pos.x;
  const float y0 = vp->Pos.y;
  const float x1 = x0 + vp->Size.x;
  const float y1 = y0 + vp->Size.y;

  // Subtle retro scanlines (spaced every 3px, zero input capture)
  const ImU32 scan_col = ImGui::ColorConvertFloat4ToU32(ImVec4(0.0f, 0.0f, 0.0f, 0.055f));
  for (float y = y0; y < y1; y += 3.0f) {
    dl->AddLine(ImVec2(x0, y), ImVec2(x1, y), scan_col, 1.0f);
  }

  // Four L-shaped retro oscilloscope reticle corner brackets
  const ImU32 br_col = ImGui::ColorConvertFloat4ToU32(
      ImVec4(pal.border_hi.x, pal.border_hi.y, pal.border_hi.z, 0.55f));
  const float arm = 14.0f;
  const float pad = 2.0f;
  dl->AddLine(ImVec2(x0 + pad, y0 + pad), ImVec2(x0 + pad + arm, y0 + pad), br_col, 2.0f);
  dl->AddLine(ImVec2(x0 + pad, y0 + pad), ImVec2(x0 + pad, y0 + pad + arm), br_col, 2.0f);

  dl->AddLine(ImVec2(x1 - pad - arm, y0 + pad), ImVec2(x1 - pad, y0 + pad), br_col, 2.0f);
  dl->AddLine(ImVec2(x1 - pad, y0 + pad), ImVec2(x1 - pad, y0 + pad + arm), br_col, 2.0f);

  dl->AddLine(ImVec2(x0 + pad, y1 - pad), ImVec2(x0 + pad + arm, y1 - pad), br_col, 2.0f);
  dl->AddLine(ImVec2(x0 + pad, y1 - pad - arm), ImVec2(x0 + pad, y1 - pad), br_col, 2.0f);

  dl->AddLine(ImVec2(x1 - pad - arm, y1 - pad), ImVec2(x1 - pad, y1 - pad), br_col, 2.0f);
  dl->AddLine(ImVec2(x1 - pad, y1 - pad - arm), ImVec2(x1 - pad, y1 - pad), br_col, 2.0f);
}

void draw_led_badge(const char* label, const ImVec4& col, bool active) {
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const ImVec2 pos = ImGui::GetCursorScreenPos();
  const float h = ImGui::GetFrameHeight();
  const float sz = 8.0f;
  const ImVec2 p0(pos.x + 2.0f, pos.y + (h - sz) * 0.5f);
  const ImVec2 p1(p0.x + sz, p0.y + sz);
  const ImU32 ucol = ImGui::ColorConvertFloat4ToU32(
      active ? col : ImVec4(col.x * 0.3f, col.y * 0.3f, col.z * 0.3f, 1.0f));
  dl->AddRectFilled(p0, p1, ucol);
  dl->AddRect(p0, p1, ImGui::ColorConvertFloat4ToU32(active_palette().border));
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + sz + 6.0f);
  ImGui::TextColored(active ? col : active_palette().text_dim, "%s", label);
}

void draw_stepped_progress_bar(double frac_01, const ImVec2& size, const char* overlay) {
  const double f = std::clamp(frac_01, 0.0, 1.0);
  const float w = (size.x > 0.0f) ? size.x : std::max(80.0f, ImGui::GetContentRegionAvail().x);
  const float h = (size.y > 0.0f) ? size.y : ImGui::GetFrameHeight();
  const ImVec2 p0 = ImGui::GetCursorScreenPos();
  const ImVec2 p1(p0.x + w, p0.y + h);

  ImDrawList* dl = ImGui::GetWindowDrawList();
  const auto& pal = active_palette();
  dl->AddRectFilled(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.bg_child));
  dl->AddRect(p0, p1, ImGui::ColorConvertFloat4ToU32(pal.border));

  const int n_segs = 16;
  const float inner_w = w - 4.0f;
  const float seg_w = inner_w / static_cast<float>(n_segs);
  const int lit = static_cast<int>(std::round(f * n_segs));
  for (int i = 0; i < n_segs; ++i) {
    const ImVec2 s0(p0.x + 2.0f + i * seg_w + 1.0f, p0.y + 3.0f);
    const ImVec2 s1(p0.x + 2.0f + (i + 1) * seg_w - 1.0f, p1.y - 3.0f);
    const ImVec4 c = (i < lit)
        ? ((i > n_segs * 3 / 4) ? pal.secondary : pal.accent)
        : ImVec4(pal.border.x * 0.4f, pal.border.y * 0.4f, pal.border.z * 0.4f, 0.5f);
    dl->AddRectFilled(s0, s1, ImGui::ColorConvertFloat4ToU32(c));
  }

  if (overlay && overlay[0] != '\0') {
    const ImVec2 ts = ImGui::CalcTextSize(overlay);
    dl->AddText(ImVec2(p0.x + (w - ts.x) * 0.5f, p0.y + (h - ts.y) * 0.5f),
                ImGui::ColorConvertFloat4ToU32(pal.text), overlay);
  }
  ImGui::Dummy(ImVec2(w, h));
}

void draw_section_banner(const char* tag, const char* title) {
  const auto& pal = active_palette();
  ImGui::PushStyleColor(ImGuiCol_Text, pal.secondary);
  ImGui::Text("[%s]", tag);
  ImGui::PopStyleColor();
  ImGui::SameLine();
  ImGui::PushStyleColor(ImGuiCol_Text, pal.accent);
  ImGui::TextUnformatted(title);
  ImGui::PopStyleColor();
  ImGui::Separator();
}

}  // namespace ui
}  // namespace tvb_gui
