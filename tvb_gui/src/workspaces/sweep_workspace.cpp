// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>

#include "../ui/theme.hpp"

namespace tvb_gui {
namespace workspaces {

void run_sweep_workspace_primary(app::AppContext& ctx) {
  auto& sui = ctx.sweep_ui;
  if (!ctx.editing_mosaic && !sui.mosaic_gid.empty()) {
    ctx.editing_mosaic = ctx.dao->load_mosaic(sui.mosaic_gid);
  }
  if (ctx.editing_mosaic && !ctx.editing_mosaic->connectivity_gid.is_null() &&
      (!ctx.active_conn || ctx.editing_mosaic->connectivity_gid != ctx.active_conn->gid)) {
    if (auto c = ctx.dao->load_connectivity(ctx.editing_mosaic->connectivity_gid.str())) {
      ctx.active_conn = *c;
    }
  }
  if (!ctx.editing_mosaic || !ctx.active_conn) {
    ctx.toast("PSE Sweep requires Mosaic + Connectivity.");
    return;
  }
  std::string err;
  if (!ctx.editing_mosaic->validate(&err) ||
      !ctx.editing_mosaic->validate_partition(ctx.active_conn->number_of_regions, &err)) {
    ctx.toast("Mosaic validation failed: " + err);
    return;
  }
  if (sui.pinned_targets.empty()) {
    const auto avail = ctx.editing_mosaic->available_sweep_params();
    if (!avail.empty()) ctx.pin_to_sweep(avail[0]);
    if (avail.size() >= 3) ctx.pin_to_sweep(avail[2]);  // noise nsig
  }
  if (sui.pinned_targets.empty()) return;

  app::SweepJobSpec job;
  job.mosaic = *ctx.editing_mosaic;
  job.conn = *ctx.active_conn;
  if (ctx.active_surf) job.surf = *ctx.active_surf;
  if (ctx.active_rm) job.rm = *ctx.active_rm;
  if (ctx.active_proj) job.proj = *ctx.active_proj;
  if (ctx.active_sensors) job.sensors = *ctx.active_sensors;
  job.axis_targets = sui.pinned_targets;
  job.simd_width = sui.simd_width;
  job.n_threads = sui.n_threads;
  job.inputs = {job.mosaic.gid.str(), job.conn.gid.str()};

  for (size_t a = 0; a < sui.pinned_targets.size(); ++a) {
    PseSweepAxis ax;
    ax.name = sui.pinned_targets[a].key;
    const double lo = sui.axis_ranges[a][0];
    const double hi = sui.axis_ranges[a][1];
    const int n = std::clamp(static_cast<int>(sui.axis_ranges[a][2]), 2, 64);
    for (int i = 0; i < n; ++i) {
      ax.values.push_back(lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1));
    }
    job.axes.push_back(std::move(ax));
  }
  ctx.jobs.launch_parameter_sweep(*ctx.dao, ctx.active_project.id, std::move(job));
}

void render_sweep_workspace(app::AppContext& ctx) {
  const auto& pal = ui::active_palette();
  auto& sui = ctx.sweep_ui;

  if (ImGui::Begin("PARAMETER SPACE EXPLORATION [F3]")) {
    ui::draw_section_banner("PSE", "N-D SIMD SweepRunner Grid (Discrete Bubble + Isocline Contour)");

    if (ctx.accept_gid_slot("MosaicNetwork", {"MosaicNetwork"}, sui.mosaic_gid)) {
      if (auto m = ctx.dao->load_mosaic(sui.mosaic_gid)) ctx.editing_mosaic = *m;
    }

    if (ctx.editing_mosaic) {
      const auto avail = ctx.editing_mosaic->available_sweep_params();
      static int add_idx = 0;
      add_idx = std::clamp(add_idx, 0, std::max(0, static_cast<int>(avail.size()) - 1));
      if (!avail.empty()) {
        ImGui::SetNextItemWidth(260.0f);
        if (ImGui::BeginCombo("##add_sweep_p", avail[static_cast<size_t>(add_idx)].key.c_str())) {
          for (size_t i = 0; i < avail.size(); ++i) {
            if (ImGui::Selectable(avail[i].key.c_str(), static_cast<int>(i) == add_idx)) {
              add_idx = static_cast<int>(i);
            }
          }
          ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (ImGui::Button("+ ADD SWEEP AXIS")) ctx.pin_to_sweep(avail[static_cast<size_t>(add_idx)]);
      }
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      const char* sweep_btn = ctx.jobs.is_busy() ? "+ QUEUE SIMD SWEEP [F5]" : "LAUNCH SIMD SWEEP [F5]";
      if (ImGui::Button(sweep_btn)) run_sweep_workspace_primary(ctx);
      ImGui::PopStyleColor();

      // Execution controls: SIMD lane width & worker threads
      {
        static constexpr int kWidthVals[5] = {0, 1, 4, 8, 16};
        static constexpr const char* kWidthLabels[5] = {"Auto", "1", "4", "8", "16"};
        int w_idx = 0;
        for (int i = 0; i < 5; ++i) {
          if (sui.simd_width == kWidthVals[i]) { w_idx = i; break; }
        }
        ImGui::SetNextItemWidth(78.0f);
        if (ImGui::BeginCombo("SIMD W", kWidthLabels[w_idx])) {
          for (int i = 0; i < 5; ++i) {
            if (ImGui::Selectable(kWidthLabels[i], i == w_idx)) sui.simd_width = kWidthVals[i];
          }
          ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("SIMD lane width per worker (Auto picks 4 on NEON/SSE4.2, 8 on AVX2)");
        }
        ImGui::SameLine();
        const int max_thr = std::max(1, ctx.resource_monitor.snapshot().logical_cores);
        ImGui::SetNextItemWidth(85.0f);
        if (ImGui::InputInt("Threads (0=Auto)", &sui.n_threads)) {
          sui.n_threads = std::clamp(sui.n_threads, 0, max_thr);
        }
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("0 = Auto (uses P-cores for small batches, all %d cores for larger grids)", max_thr);
        }
      }

      int64_t est_pts = sui.pinned_targets.empty() ? 0 : 1;
      for (size_t a = 0; a < sui.axis_ranges.size(); ++a) {
        est_pts *= std::clamp<int64_t>(static_cast<int64_t>(sui.axis_ranges[a][2]), 2, 64);
      }
      if (est_pts > 0 && ctx.active_conn) {
        const double mon_p = ctx.editing_mosaic->monitors.empty()
            ? 10.0 : ctx.editing_mosaic->monitors[0].period;
        const auto est = core::estimate_workload(
            ctx.active_conn->number_of_regions,
            ctx.editing_mosaic->simulation_length_ms, mon_p, est_pts,
            ctx.resource_monitor.snapshot());
        ImGui::SameLine();
        ImGui::TextColored(
            (est.ram_warning || est.disk_warning) ? pal.warn : pal.text_dim,
            "Grid: %lld pts | Est RAM: %s | Est Disk: %s",
            static_cast<long long>(est.n_runs),
            core::format_bytes(est.est_working_ram_bytes).c_str(),
            core::format_bytes(est.est_output_disk_bytes).c_str());
      }
    }

    for (size_t a = 0; a < sui.pinned_targets.size(); ++a) {
      ImGui::PushID(static_cast<int>(a));
      ImGui::TextColored(pal.accent, "Axis %zu: %s", a, sui.pinned_targets[a].key.c_str());
      ImGui::SameLine();
      ImGui::SetNextItemWidth(85.0f); ImGui::InputDouble("Min", &sui.axis_ranges[a][0], 0.05, 0.5, "%.3f");
      ImGui::SameLine();
      ImGui::SetNextItemWidth(85.0f); ImGui::InputDouble("Max", &sui.axis_ranges[a][1], 0.05, 0.5, "%.3f");
      ImGui::SameLine();
      int n = static_cast<int>(sui.axis_ranges[a][2]);
      ImGui::SetNextItemWidth(65.0f);
      if (ImGui::InputInt("Steps", &n)) sui.axis_ranges[a][2] = std::clamp(n, 2, 64);
      ImGui::SameLine();
      if (ImGui::SmallButton("DEL")) {
        sui.pinned_targets.erase(sui.pinned_targets.begin() + static_cast<long>(a));
        sui.axis_ranges.erase(sui.axis_ranges.begin() + static_cast<long>(a));
        ImGui::PopID();
        break;
      }
      ImGui::PopID();
    }

    ImGui::Separator();
    if (!ctx.active_pse || ctx.active_pse->axes.empty()) {
      ImGui::TextDisabled("Pin 1 or 2 parameters above (or press S in F2:MOSAIC) and click LAUNCH SIMD SWEEP.");
      ImGui::End();
      return;
    }

    const auto& pse = *ctx.active_pse;
    const size_t M = pse.metric_names.size();
    if (M == 0) {
      ImGui::TextDisabled("Active PSE group contains no metrics.");
      ImGui::End();
      return;
    }
    sui.metric_color = std::clamp(sui.metric_color, 0, static_cast<int>(M - 1));
    sui.metric_size = std::clamp(sui.metric_size, 0, static_cast<int>(M - 1));

    ImGui::SetNextItemWidth(130.0f);
    if (ImGui::BeginCombo("Color Metric", pse.metric_names[static_cast<size_t>(sui.metric_color)].c_str())) {
      for (size_t i = 0; i < M; ++i) {
        if (ImGui::Selectable(pse.metric_names[i].c_str(), static_cast<int>(i) == sui.metric_color))
          sui.metric_color = static_cast<int>(i);
      }
      ImGui::EndCombo();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(130.0f);
    if (ImGui::BeginCombo("Bubble Size", pse.metric_names[static_cast<size_t>(sui.metric_size)].c_str())) {
      for (size_t i = 0; i < M; ++i) {
        if (ImGui::Selectable(pse.metric_names[i].c_str(), static_cast<int>(i) == sui.metric_size))
          sui.metric_size = static_cast<int>(i);
      }
      ImGui::EndCombo();
    }

    const float avail_h = std::max(240.0f, ImGui::GetContentRegionAvail().y - 10.0f);
    const float half_w = std::max(220.0f, (ImGui::GetContentRegionAvail().x - 16.0f) * 0.5f);

    if (pse.axes.size() >= 2) {
      if (pse.axes[0].values.empty() || pse.axes[1].values.empty()) {
        ImGui::TextDisabled("PSE axes have no sample points.");
        ImGui::End();
        return;
      }
      if (pse.axes.size() > 2) {
        ImGui::TextColored(pal.warn,
                           "Note: %zuD sweep — showing 2D slice of axes [0, 1] at index 0 of higher axes.",
                           pse.axes.size());
      }
      const int nx = static_cast<int>(pse.axes[0].values.size());
      const int ny = static_cast<int>(pse.axes[1].values.size());
      int64_t stride_tail = 1;
      for (size_t a = 2; a < pse.axes.size(); ++a) {
        stride_tail *= std::max<int64_t>(1, static_cast<int64_t>(pse.axes[a].values.size()));
      }
      const int64_t max_valid_pts =
          std::min<int64_t>(pse.n_points, static_cast<int64_t>(pse.metric_values.size() / M));

      std::vector<double> grid(static_cast<size_t>(nx) * static_cast<size_t>(ny), 0.0);
      std::vector<double> bx, by, bz_color, bz_size;
      double cmin = 1e30, cmax = -1e30, smax = 1e-9;

      for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
          const int64_t p = (static_cast<int64_t>(ix) * ny + iy) * stride_tail;
          if (p >= max_valid_pts) continue;
          const double cv = pse.metric_values[static_cast<size_t>(p) * M + static_cast<size_t>(sui.metric_color)];
          const double sv = std::fabs(pse.metric_values[static_cast<size_t>(p) * M + static_cast<size_t>(sui.metric_size)]);
          grid[static_cast<size_t>((ny - 1 - iy) * nx + ix)] = cv;
          cmin = std::min(cmin, cv);
          cmax = std::max(cmax, cv);
          smax = std::max(smax, sv);
          bx.push_back(pse.axes[0].values[static_cast<size_t>(ix)]);
          by.push_back(pse.axes[1].values[static_cast<size_t>(iy)]);
          bz_color.push_back(cv);
          bz_size.push_back(sv);
        }
      }
      if (bx.empty()) {
        ImGui::TextDisabled("No valid PSE points to display.");
        ImGui::End();
        return;
      }
      cmax = std::max(cmin + 1e-6, cmax);

      const auto [x_min_it, x_max_it] =
          std::minmax_element(pse.axes[0].values.begin(), pse.axes[0].values.end());
      const auto [y_min_it, y_max_it] =
          std::minmax_element(pse.axes[1].values.begin(), pse.axes[1].values.end());
      const double x_lo = *x_min_it, x_hi = *x_max_it;
      const double y_lo = *y_min_it, y_hi = *y_max_it;
      const double x_pad = std::max(1e-4, 0.08 * std::max(1e-6, x_hi - x_lo));
      const double y_pad = std::max(1e-4, 0.08 * std::max(1e-6, y_hi - y_lo));

      // Left: Isocline Heatmap
      ImPlot::PushColormap(pal.cmap_plasma);
      if (ImPlot::BeginPlot("PSE ISOCLINE FIELD", ImVec2(half_w, avail_h), ImPlotFlags_NoLegend)) {
        ImPlot::SetupAxes(pse.axes[0].name.c_str(), pse.axes[1].name.c_str());
        ImPlot::PlotHeatmap("##pse_iso", grid.data(), ny, nx, cmin, cmax, nullptr,
                            ImPlotPoint(x_lo, y_lo),
                            ImPlotPoint(std::max(x_lo + 1e-6, x_hi), std::max(y_lo + 1e-6, y_hi)));
        ImPlot::EndPlot();
      }
      ImPlot::PopColormap();

      ImGui::SameLine();
      // Right: Discrete PSE Scatter-Bubble
      static std::string last_bubble_pse_gid;
      const ImPlotCond bubble_lim_cond =
          (last_bubble_pse_gid != pse.gid.str()) ? ImPlotCond_Always : ImPlotCond_Once;
      if (ImPlot::BeginPlot("PSE DISCRETE BUBBLE GRID", ImVec2(half_w, avail_h), ImPlotFlags_NoLegend)) {
        ImPlot::SetupAxes(pse.axes[0].name.c_str(), pse.axes[1].name.c_str());
        ImPlot::SetupAxesLimits(x_lo - x_pad, x_hi + x_pad, y_lo - y_pad, y_hi + y_pad,
                                bubble_lim_cond);
        ImPlot::SetupFinish();
        ImPlot::PushPlotClipRect();
        ImDrawList* dl = ImPlot::GetPlotDrawList();
        for (size_t p = 0; p < bx.size(); ++p) {
          const ImVec2 pix = ImPlot::PlotToPixels(bx[p], by[p]);
          const float cn = static_cast<float>((bz_color[p] - cmin) / (cmax - cmin));
          const float sn = static_cast<float>(bz_size[p] / smax);
          const ImVec4 col(0.15f + 0.85f * cn, 0.90f * (1.0f - 0.5f * cn), 0.30f + 0.65f * (1.0f - cn), 0.88f);
          dl->AddCircleFilled(pix, 4.0f + 12.0f * sn, ImGui::ColorConvertFloat4ToU32(col));
          dl->AddCircle(pix, 4.0f + 12.0f * sn, ImGui::ColorConvertFloat4ToU32(pal.border));
        }
        ImPlot::PopPlotClipRect();
        ImPlot::EndPlot();
      }
      last_bubble_pse_gid = pse.gid.str();
    } else {
      // 1D sweep curve
      if (pse.axes[0].values.empty()) {
        ImGui::TextDisabled("PSE axis has no sample points.");
        ImGui::End();
        return;
      }
      const int nx = static_cast<int>(std::min<size_t>(
          pse.axes[0].values.size(), pse.metric_values.size() / M));
      std::vector<double> ys(static_cast<size_t>(nx));
      for (int i = 0; i < nx; ++i) {
        ys[static_cast<size_t>(i)] = pse.metric_values[static_cast<size_t>(i) * M + static_cast<size_t>(sui.metric_color)];
      }
      if (nx > 0 && ImPlot::BeginPlot("1D Parameter Sweep Response", ImVec2(-1.0f, avail_h))) {
        ImPlot::SetupAxes(pse.axes[0].name.c_str(), pse.metric_names[static_cast<size_t>(sui.metric_color)].c_str());
        ImPlot::PlotLine("metric", pse.axes[0].values.data(), ys.data(), nx,
                         ImPlotSpec(ImPlotProp_LineColor, pal.accent, ImPlotProp_LineWeight, 2.0f,
                                    ImPlotProp_Marker, ImPlotMarker_Circle));
        ImPlot::EndPlot();
      }
    }
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
