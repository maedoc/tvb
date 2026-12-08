// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "telemetry_hud.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>

#include "../app/studio_app.hpp"
#include "theme.hpp"

namespace tvb_gui {
namespace ui {

namespace fs = std::filesystem;

namespace {

ImVec4 threshold_color(double pct, const RetroPalette& pal) {
  if (pct >= 85.0) return pal.danger;
  if (pct >= 65.0) return pal.warn;
  return pal.accent;
}

}  // namespace

void render_status_bar_telemetry_strip(const core::ResourceMonitor& mon,
                                       bool* inout_show_window) {
  const auto& snap = mon.snapshot();
  const auto& pal = active_palette();

  const std::string rss_str = core::format_bytes(snap.proc_rss_bytes);
  const std::string disk_str = core::format_bytes(snap.total_tvb_disk_bytes);
  const std::string free_str = core::format_bytes(snap.volume_free_bytes);

  char lbl[160];
  std::snprintf(lbl, sizeof(lbl), "CPU %3.0f%% | RAM %s | DISK %s (%s FREE)##tel_strip",
                snap.sys_cpu_pct, rss_str.c_str(), disk_str.c_str(), free_str.c_str());

  const double ram_pct = (snap.sys_ram_total_bytes > 0)
      ? (100.0 * static_cast<double>(snap.sys_ram_used_bytes) /
         static_cast<double>(snap.sys_ram_total_bytes))
      : 0.0;
  const ImVec4 col = threshold_color(std::max(snap.sys_cpu_pct, ram_pct), pal);

  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.bg_panel.x, pal.bg_panel.y, pal.bg_panel.z, 0.85f));
  ImGui::PushStyleColor(ImGuiCol_Text, col);
  if (ImGui::SmallButton(lbl) && inout_show_window) {
    *inout_show_window = !(*inout_show_window);
  }
  ImGui::PopStyleColor(2);
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Click or press [F7] / [Ctrl/Cmd+I] to toggle System Telemetry HUD");
  }
}

void render_telemetry_window(app::AppContext& ctx, bool* p_open) {
  if (!p_open || !*p_open) return;

  const auto& pal = active_palette();
  const auto& snap = ctx.resource_monitor.snapshot();
  ImGui::SetNextWindowSize(ImVec2(580.0f, 460.0f), ImGuiCond_FirstUseEver);
  if (ImGui::Begin("SYSTEM TELEMETRY [F7]", p_open)) {
    draw_section_banner("TELEMETRY", "Host CPU, Studio RSS Memory, H5 Disk & Cache Guards");

    if (ImGui::BeginTable("tel_meters", 3, ImGuiTableFlags_SizingFixedFit)) {
      ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthFixed, 125.0f);
      ImGui::TableSetupColumn("Meter", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Readout", ImGuiTableColumnFlags_WidthFixed, 210.0f);

      auto row = [&](const char* name, double frac, const char* ov, const char* readout) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(pal.text_dim, "%s", name);
        ImGui::TableSetColumnIndex(1);
        draw_stepped_progress_bar(frac, ImVec2(-1.0f, 18.0f), ov);
        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(pal.accent, "%s", readout);
      };

      char ov[64], rd[96];
      std::snprintf(ov, sizeof(ov), "%.0f%%", snap.sys_cpu_pct);
      std::snprintf(rd, sizeof(rd), "%d cores total", snap.logical_cores);
      row("HOST CPU", snap.sys_cpu_pct / 100.0, ov, rd);

      std::snprintf(ov, sizeof(ov), "%.1f%%", snap.proc_cpu_pct);
      std::snprintf(rd, sizeof(rd), "%.2f / %d cores", snap.proc_cores_used, snap.logical_cores);
      row("STUDIO CPU", snap.proc_cpu_pct / 100.0, ov, rd);

      const double rss_frac = (snap.sys_ram_total_bytes > 0)
          ? static_cast<double>(snap.proc_rss_bytes) / static_cast<double>(snap.sys_ram_total_bytes)
          : 0.0;
      std::snprintf(ov, sizeof(ov), "%s", core::format_bytes(snap.proc_rss_bytes).c_str());
      std::snprintf(rd, sizeof(rd), "Loaded cache: %s", core::format_bytes(snap.app_cache_bytes).c_str());
      row("STUDIO RSS", rss_frac, ov, rd);

      const double ram_frac = (snap.sys_ram_total_bytes > 0)
          ? static_cast<double>(snap.sys_ram_used_bytes) / static_cast<double>(snap.sys_ram_total_bytes)
          : 0.0;
      std::snprintf(ov, sizeof(ov), "%.0f%%", ram_frac * 100.0);
      std::snprintf(rd, sizeof(rd), "%s / %s",
                    core::format_bytes(snap.sys_ram_used_bytes).c_str(),
                    core::format_bytes(snap.sys_ram_total_bytes).c_str());
      row("HOST RAM", ram_frac, ov, rd);

      const uint64_t vol_used = (snap.volume_total_bytes > snap.volume_free_bytes)
          ? (snap.volume_total_bytes - snap.volume_free_bytes) : 0ULL;
      const double vol_frac = (snap.volume_total_bytes > 0)
          ? static_cast<double>(vol_used) / static_cast<double>(snap.volume_total_bytes) : 0.0;
      std::snprintf(ov, sizeof(ov), "%.0f%% used", vol_frac * 100.0);
      std::snprintf(rd, sizeof(rd), "%s free", core::format_bytes(snap.volume_free_bytes).c_str());
      row("VOLUME DISK", vol_frac, ov, rd);

      const double proj_frac = (snap.total_tvb_disk_bytes > 0)
          ? static_cast<double>(snap.active_project_disk_bytes) / static_cast<double>(snap.total_tvb_disk_bytes)
          : 0.0;
      std::snprintf(ov, sizeof(ov), "%s", core::format_bytes(snap.active_project_disk_bytes).c_str());
      std::snprintf(rd, sizeof(rd), "All TVB+DB: %s", core::format_bytes(snap.total_tvb_disk_bytes).c_str());
      row("PROJECT H5", proj_frac, ov, rd);

      ImGui::EndTable();
    }

    ImGui::Spacing();
    const float w2 = std::max(140.0f, ImGui::GetContentRegionAvail().x * 0.49f);
    const float ph = 155.0f;
    const auto& cpu_h = ctx.resource_monitor.sys_cpu_history();
    const auto& pcpu_h = ctx.resource_monitor.proc_cpu_history();
    const auto& rss_h = ctx.resource_monitor.proc_rss_mb_history();

    if (ImPlot::BeginPlot("CPU Load History (60s)", ImVec2(w2, ph))) {
      ImPlot::SetupAxes("Seconds", "%", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_Lock);
      ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 100.0, ImPlotCond_Always);
      if (!cpu_h.empty()) {
        const int n = static_cast<int>(cpu_h.size());
        ImPlot::PlotLine("Host %", cpu_h.data(), n, 0.5, -0.5 * static_cast<double>(n - 1),
                         ImPlotSpec(ImPlotProp_LineColor, pal.secondary,
                                    ImPlotProp_FillColor, pal.secondary,
                                    ImPlotProp_FillAlpha, 0.16f,
                                    ImPlotProp_Flags, ImPlotLineFlags_Shaded));
      }
      if (!pcpu_h.empty()) {
        const int n = static_cast<int>(pcpu_h.size());
        ImPlot::PlotLine("Studio %", pcpu_h.data(), n, 0.5, -0.5 * static_cast<double>(n - 1),
                         ImPlotSpec(ImPlotProp_LineColor, pal.accent, ImPlotProp_LineWeight, 2.0f));
      }
      ImPlot::EndPlot();
    }
    ImGui::SameLine();
    if (ImPlot::BeginPlot("Studio RSS Memory (MB)", ImVec2(0.0f, ph))) {
      ImPlot::SetupAxes("Seconds", "MB", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit);
      if (!rss_h.empty()) {
        const int n = static_cast<int>(rss_h.size());
        ImPlot::PlotLine("RSS MB", rss_h.data(), n, 0.5, -0.5 * static_cast<double>(n - 1),
                         ImPlotSpec(ImPlotProp_LineColor, pal.accent,
                                    ImPlotProp_FillColor, pal.accent,
                                    ImPlotProp_FillAlpha, 0.22f,
                                    ImPlotProp_Flags, ImPlotLineFlags_Shaded));
      }
      ImPlot::EndPlot();
    }

    ImGui::Separator();
    ImGui::TextColored(pal.text_dim, "Download cache: %s  |  Active RAM cache: %s",
                       core::format_bytes(snap.download_cache_disk_bytes).c_str(),
                       core::format_bytes(snap.app_cache_bytes).c_str());

    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.25f));
    if (ImGui::Button("PURGE INACTIVE RAM CACHE")) {
      ctx.purge_inactive_ram_cache();
      ctx.resource_monitor.force_sample(
          ctx.estimate_loaded_cache_bytes(),
          snap.active_project_disk_bytes,
          ctx.cached_total_tvb_bytes,
          ctx.dao ? ctx.dao->storage_root() : "");
    }
    ImGui::PopStyleColor();
    ImGui::SameLine();
    if (ImGui::Button("CLEAR DOWNLOAD STAGING CACHE") && ctx.dao) {
      std::error_code ec;
      const fs::path dl_dir = fs::path(ctx.dao->storage_root()) / "cache" / "downloads";
      uint64_t cleared = 0;
      if (fs::exists(dl_dir, ec)) {
        for (auto it = fs::directory_iterator(dl_dir, ec); it != fs::directory_iterator(); it.increment(ec)) {
          if (it->is_regular_file(ec)) {
            cleared += static_cast<uint64_t>(it->file_size(ec));
            fs::remove(it->path(), ec);
          }
        }
      }
      ctx.catalog_items = io::list_catalog_with_cache_status(ctx.dao->storage_root());
      ctx.resource_monitor.force_sample(
          ctx.estimate_loaded_cache_bytes(),
          snap.active_project_disk_bytes,
          ctx.cached_total_tvb_bytes,
          ctx.dao->storage_root());
      ctx.toast("Cleared download cache: " + core::format_bytes(cleared));
    }
  }
  ImGui::End();
}

}  // namespace ui
}  // namespace tvb_gui
