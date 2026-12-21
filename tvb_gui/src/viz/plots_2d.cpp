// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "plots_2d.hpp"
#include "../workbench/workbench_session.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "../ui/theme.hpp"
#include <tvb/models/tvb_isa_dispatch.hpp>
#include <tvb/models/tvb_model_registry.hpp>

namespace tvb_gui {
namespace viz {

namespace {

constexpr double kPi = 3.14159265358979323846;

ImVec4 channel_palette(int idx) {
  static const ImVec4 kCols[8] = {
      {0.20f, 1.00f, 0.45f, 1.0f}, {1.00f, 0.72f, 0.10f, 1.0f},
      {0.10f, 0.90f, 1.00f, 1.0f}, {1.00f, 0.30f, 0.55f, 1.0f},
      {0.65f, 0.50f, 1.00f, 1.0f}, {0.95f, 0.95f, 0.25f, 1.0f},
      {0.45f, 0.85f, 0.75f, 1.0f}, {1.00f, 0.50f, 0.20f, 1.0f},
  };
  return kCols[idx % 8];
}

void draw_marching_zero_contour(const std::vector<double>& field,
                                int gx, int gy,
                                double xmin, double xmax,
                                double ymin, double ymax,
                                const char* label, const ImVec4& col) {
  const double dx = (xmax - xmin) / static_cast<double>(gx - 1);
  const double dy = (ymax - ymin) / static_cast<double>(gy - 1);
  ImDrawList* dl = ImPlot::GetPlotDrawList();
  const ImU32 ucol = ImGui::ColorConvertFloat4ToU32(col);

  auto interp = [](double x0, double y0, double v0, double x1, double y1, double v1) {
    const double t = (std::fabs(v1 - v0) > 1e-12) ? (-v0 / (v1 - v0)) : 0.5;
    return ImPlotPoint(x0 + std::clamp(t, 0.0, 1.0) * (x1 - x0),
                       y0 + std::clamp(t, 0.0, 1.0) * (y1 - y0));
  };

  for (int j = 0; j < gy - 1; ++j) {
    for (int i = 0; i < gx - 1; ++i) {
      const double x0 = xmin + i * dx;
      const double x1 = xmin + (i + 1) * dx;
      const double y0 = ymin + j * dy;
      const double y1 = ymin + (j + 1) * dy;
      const double f00 = field[static_cast<size_t>(j * gx + i)];
      const double f10 = field[static_cast<size_t>(j * gx + i + 1)];
      const double f11 = field[static_cast<size_t>((j + 1) * gx + i + 1)];
      const double f01 = field[static_cast<size_t>((j + 1) * gx + i)];
      if (!std::isfinite(f00) || !std::isfinite(f10) ||
          !std::isfinite(f11) || !std::isfinite(f01)) continue;

      std::vector<ImPlotPoint> pts;
      if ((f00 <= 0.0) != (f10 <= 0.0)) pts.push_back(interp(x0, y0, f00, x1, y0, f10));
      if ((f10 <= 0.0) != (f11 <= 0.0)) pts.push_back(interp(x1, y0, f10, x1, y1, f11));
      if ((f11 <= 0.0) != (f01 <= 0.0)) pts.push_back(interp(x1, y1, f11, x0, y1, f01));
      if ((f01 <= 0.0) != (f00 <= 0.0)) pts.push_back(interp(x0, y1, f01, x0, y0, f00));
      for (size_t k = 0; k + 1 < pts.size(); k += 2) {
        const ImVec2 a = ImPlot::PlotToPixels(pts[k]);
        const ImVec2 b = ImPlot::PlotToPixels(pts[k + 1]);
        dl->AddLine(a, b, ucol, 2.0f);
      }
    }
  }
  ImPlot::PlotDummy(label, ImPlotSpec(ImPlotProp_LineColor, col));
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Focus+Context TimeSeries & Multi-Dataset EEG Monitor
// ---------------------------------------------------------------------------

void render_timeseries_viewer(const char* id, const TimeSeriesData& ts,
                              TimeSeriesPlotState& state,
                              const TimeSeriesData* overlay_b,
                              const TimeSeriesData* overlay_c) {
  ImGui::PushID(id);
  const int64_t T = ts.shape[0];
  const int64_t V = std::max<int64_t>(1, ts.shape[1]);
  const int64_t S = std::max<int64_t>(1, ts.shape[2]);
  const int64_t M = std::max<int64_t>(1, ts.shape[3]);

  if (T <= 0 || S <= 0 || ts.data.empty()) {
    ImGui::TextDisabled("No TimeSeries samples.");
    ImGui::PopID();
    return;
  }

  state.voi = std::clamp(state.voi, 0, static_cast<int>(V - 1));
  state.first_channel = std::clamp(state.first_channel, 0, static_cast<int>(std::max<int64_t>(0, S - 1)));
  state.max_channels = std::clamp(state.max_channels, 1, static_cast<int>(std::min<int64_t>(24, S)));

  ImGui::SetNextItemWidth(70.0f);
  ImGui::InputInt("VOI", &state.voi);
  state.voi = std::clamp(state.voi, 0, static_cast<int>(V - 1));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(90.0f);
  ImGui::SliderInt("StartCh", &state.first_channel, 0, static_cast<int>(std::max<int64_t>(0, S - 1)));
  state.first_channel = std::clamp(state.first_channel, 0, static_cast<int>(std::max<int64_t>(0, S - 1)));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(70.0f);
  ImGui::SliderInt("NCh", &state.max_channels, 1, static_cast<int>(std::min<int64_t>(24, S)));
  state.max_channels = std::clamp(state.max_channels, 1, static_cast<int>(std::min<int64_t>(24, S)));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(80.0f);
  ImGui::SliderFloat("Spacing", &state.channel_spacing, 0.2f, 10.0f, "%.1f");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(75.0f);
  ImGui::SliderFloat("Gain", &state.gain, 0.1f, 10.0f, "%.2f");
  ImGui::SameLine();
  ImGui::Checkbox("Z-Norm", &state.normalize_per_channel);

  const double t_lo = ts.time.empty() ? ts.start_time : ts.time.front();
  const double t_hi = ts.time.empty() ? (ts.start_time + T * ts.sample_period) : ts.time.back();
  if (!state.brush_initialized || state.brush_t1 <= state.brush_t0) {
    state.brush_t0 = t_lo;
    state.brush_t1 = t_hi;
    state.brush_initialized = true;
  }

  const float avail_h = std::max(200.0f, ImGui::GetContentRegionAvail().y - 80.0f);

  std::vector<double> xs(static_cast<size_t>(T));
  for (int64_t t = 0; t < T; ++t) {
    xs[static_cast<size_t>(t)] = (static_cast<size_t>(t) < ts.time.size())
                                     ? ts.time[static_cast<size_t>(t)]
                                     : (ts.start_time + static_cast<double>(t) * ts.sample_period);
  }

  if (ImPlot::BeginPlot("##ts_main", ImVec2(-1.0f, avail_h))) {
    ImPlot::SetupAxes("Time (ms)", "Channels");
    ImPlot::SetupAxisLimits(ImAxis_X1, state.brush_t0, state.brush_t1, ImPlotCond_Always);
    const int n_show = std::max(0, std::min(state.max_channels, static_cast<int>(S) - state.first_channel));

    auto plot_dataset = [&](const TimeSeriesData* dts, const char* suffix, float weight, float alpha) {
      if (!dts || dts->data.empty() || dts->shape[0] <= 0) return;
      const int64_t dT = dts->shape[0];
      const int64_t dV = std::max<int64_t>(1, dts->shape[1]);
      const int64_t dS = std::max<int64_t>(1, dts->shape[2]);
      const int64_t dM = std::max<int64_t>(1, dts->shape[3]);
      std::vector<double> dxs(static_cast<size_t>(dT)), dys(static_cast<size_t>(dT));
      for (int64_t t = 0; t < dT; ++t) {
        dxs[static_cast<size_t>(t)] = (static_cast<size_t>(t) < dts->time.size())
            ? dts->time[static_cast<size_t>(t)]
            : (dts->start_time + static_cast<double>(t) * dts->sample_period);
      }
      for (int k = 0; k < n_show; ++k) {
        const int ch = state.first_channel + k;
        if (ch >= dS) break;
        double mu = 0.0, var = 0.0;
        for (int64_t t = 0; t < dT; ++t) {
          const size_t idx = static_cast<size_t>(((t * dV + std::min<int64_t>(state.voi, dV - 1)) * dS + ch) * dM);
          const double v = (idx < dts->data.size()) ? static_cast<double>(dts->data[idx]) : 0.0;
          dys[static_cast<size_t>(t)] = v;
          mu += v;
        }
        mu /= static_cast<double>(dT);
        for (double v : dys) var += (v - mu) * (v - mu);
        const double sd = std::max(1e-6, std::sqrt(var / static_cast<double>(dT)));
        const double offset = static_cast<double>(n_show - 1 - k) * state.channel_spacing;
        for (int64_t t = 0; t < dT; ++t) {
          const double normv = state.normalize_per_channel ? ((dys[static_cast<size_t>(t)] - mu) / sd)
                                                           : (dys[static_cast<size_t>(t)] - mu);
          dys[static_cast<size_t>(t)] = offset + normv * state.gain;
        }
        std::string lbl = (static_cast<size_t>(ch) < dts->space_labels.size() && !dts->space_labels[static_cast<size_t>(ch)].empty())
            ? dts->space_labels[static_cast<size_t>(ch)]
            : ("Ch" + std::to_string(ch));
        lbl += suffix;
        ImVec4 col = channel_palette(k);
        col.w = alpha;
        ImPlot::PlotLine(lbl.c_str(), dxs.data(), dys.data(), static_cast<int>(dT),
                         ImPlotSpec(ImPlotProp_LineColor, col, ImPlotProp_LineWeight, weight));
      }
    };

    plot_dataset(&ts, "", 1.5f, 1.0f);
    if (overlay_b) plot_dataset(overlay_b, " [B]", 1.0f, 0.7f);
    if (overlay_c) plot_dataset(overlay_c, " [C]", 1.0f, 0.7f);
    ImPlot::EndPlot();
  }

  // Focus + Context Overview Brush
  if (ImPlot::BeginPlot("##ts_context", ImVec2(-1.0f, 70.0f), ImPlotFlags_NoLegend)) {
    ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_NoLabel, ImPlotAxisFlags_NoTickLabels | ImPlotAxisFlags_AutoFit);
    ImPlot::SetupAxisLimits(ImAxis_X1, t_lo, t_hi, ImPlotCond_Always);
    ImPlot::SetupFinish();
    std::vector<double> mean_trace(static_cast<size_t>(T), 0.0);
    for (int64_t t = 0; t < T; ++t) {
      double s = 0.0;
      for (int64_t c = 0; c < S; ++c) {
        const size_t idx = static_cast<size_t>(((t * V + state.voi) * S + c) * M);
        if (idx < ts.data.size()) s += static_cast<double>(ts.data[idx]);
      }
      mean_trace[static_cast<size_t>(t)] = s / static_cast<double>(S);
    }
    ImPlot::PlotLine("mean", xs.data(), mean_trace.data(), static_cast<int>(T),
                     ImPlotSpec(ImPlotProp_LineColor, ui::active_palette().accent));
    double dummy_y0 = -1e9, dummy_y1 = 1e9;
    ImPlot::DragRect(1, &state.brush_t0, &dummy_y0, &state.brush_t1, &dummy_y1,
                     ui::active_palette().secondary);
    if (state.brush_t1 < state.brush_t0) std::swap(state.brush_t0, state.brush_t1);
    state.brush_t0 = std::clamp(state.brush_t0, t_lo, t_hi);
    state.brush_t1 = std::clamp(state.brush_t1, t_lo, t_hi);
    if (state.brush_t1 - state.brush_t0 < ts.sample_period * 2.0) {
      state.brush_t0 = t_lo;
      state.brush_t1 = t_hi;
    }
    ImPlot::EndPlot();
  }
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// 2. Connectivity 2D Matrix + Circular Ring + Cut/Branch Lesion Editor
// ---------------------------------------------------------------------------

void render_connectivity_2d_editor(
    const char* id, ConnectivityData& conn, ConnectivityPlotState& state,
    const MosaicConfigData* mosaic,
    const std::function<void(const ConnectivityData&)>& on_save_copy) {
  ImGui::PushID(id);
  const int N = static_cast<int>(conn.number_of_regions);
  if (N <= 0 || conn.weights.size() != static_cast<size_t>(N * N)) {
    ImGui::TextDisabled("Invalid or empty Connectivity.");
    ImGui::PopID();
    return;
  }

  const char* tabs[3] = {"WEIGHTS MATRIX", "TRACT LENGTHS", "CIRCULAR RING"};
  for (int i = 0; i < 3; ++i) {
    if (i > 0) ImGui::SameLine();
    if (ImGui::SmallButton(tabs[i])) state.view_tab = i;
  }
  if (state.editable) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(85.0f);
    if (ImGui::InputFloat("Scale", &state.scale_factor, 0.1f, 0.5f, "%.2f")) {
      state.scale_factor = std::max(0.0f, state.scale_factor);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("SCALE ALL")) {
      const double sf = std::max(0.0, static_cast<double>(state.scale_factor));
      for (double& w : conn.weights) w *= sf;
      conn.configure();
    }
    if (state.selected_tgt >= 0 && state.selected_src >= 0 &&
        state.selected_tgt < N && state.selected_src < N) {
      ImGui::SameLine();
      if (ImGui::SmallButton("CUT EDGE")) {
        conn.weights[static_cast<size_t>(state.selected_tgt * N + state.selected_src)] = 0.0;
        conn.weights[static_cast<size_t>(state.selected_src * N + state.selected_tgt)] = 0.0;
        conn.configure();
      }
      ImGui::SameLine();
      if (ImGui::SmallButton("ZERO ROW (LESION NODE)")) {
        for (int j = 0; j < N; ++j) {
          conn.weights[static_cast<size_t>(state.selected_tgt * N + j)] = 0.0;
          conn.weights[static_cast<size_t>(j * N + state.selected_tgt)] = 0.0;
        }
        conn.configure();
      }
    }
    if (on_save_copy) {
      ImGui::SameLine();
      if (ImGui::SmallButton("SAVE BRANCHED COPY")) {
        ConnectivityData copy = conn;
        copy.gid = Uuid::generate();
        copy.parent_connectivity = conn.gid.str();
        copy.title = conn.title + " [Edited]";
        copy.configure();
        on_save_copy(copy);
      }
    }
  }

  const float h = std::max(220.0f, ImGui::GetContentRegionAvail().y - 10.0f);
  if (state.view_tab == 0 || state.view_tab == 1) {
    const auto& mat = (state.view_tab == 0) ? conn.weights : conn.tract_lengths;
    if (mat.size() != static_cast<size_t>(N) * static_cast<size_t>(N)) {
      ImGui::TextDisabled("%s matrix unavailable or dimension mismatch.",
                          state.view_tab == 0 ? "Weights" : "Tract lengths");
      ImGui::PopID();
      return;
    }
    const auto [it_min, it_max] = std::minmax_element(mat.begin(), mat.end());
    const double vmin = *it_min;
    const double vmax = std::max(vmin + 1e-6, *it_max);

    ImPlot::PushColormap(ui::active_palette().cmap_sequential);
    const float w = std::max(180.0f, ImGui::GetContentRegionAvail().x - 75.0f);
    if (ImPlot::BeginPlot(state.view_tab == 0 ? "Weights (tgt x src)" : "Tract Lengths (mm)",
                          ImVec2(w, h), ImPlotFlags_NoLegend)) {
      ImPlot::SetupAxes("Source Region", "Target Region", ImPlotAxisFlags_Lock, ImPlotAxisFlags_Lock);
      ImPlot::SetupAxesLimits(0, N, 0, N, ImPlotCond_Always);
      ImPlot::SetupFinish();
      ImPlot::PlotHeatmap("##conn_hmap", mat.data(), N, N, vmin, vmax,
                          N <= 16 ? "%.2f" : nullptr, ImPlotPoint(0, 0), ImPlotPoint(N, N));
      if (ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
        const ImPlotPoint mp = ImPlot::GetPlotMousePos();
        const int col = std::clamp(static_cast<int>(mp.x), 0, N - 1);
        const int row = N - 1 - std::clamp(static_cast<int>(mp.y), 0, N - 1);
        state.selected_src = col;
        state.selected_tgt = row;
      }
      ImPlot::EndPlot();
    }
    ImGui::SameLine();
    ImPlot::ColormapScale("##conn_scale", vmin, vmax, ImVec2(68.0f, h), "%.2g", 0,
                          ui::active_palette().cmap_sequential);
    ImPlot::PopColormap();
  } else {
    // Circular Connectome Bezier Ring
    ImGui::SliderFloat("Edge Threshold", &state.edge_threshold, 0.0f, 0.9f, "%.2f");
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const float sz = std::max(200.0f, std::min(avail.x, avail.y - 8.0f));
    ImGui::InvisibleButton("##ring", ImVec2(avail.x, sz));
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const auto& pal = ui::active_palette();
    dl->AddRectFilled(p0, ImVec2(p0.x + avail.x, p0.y + sz), ImGui::ColorConvertFloat4ToU32(pal.bg_child));
    dl->AddRect(p0, ImVec2(p0.x + avail.x, p0.y + sz), ImGui::ColorConvertFloat4ToU32(pal.border));

    const ImVec2 center(p0.x + avail.x * 0.5f, p0.y + sz * 0.5f);
    const float rad = sz * 0.40f;
    std::vector<ImVec2> pos(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) {
      const double a = -kPi * 0.5 + 2.0 * kPi * static_cast<double>(i) / static_cast<double>(N);
      pos[static_cast<size_t>(i)] = ImVec2(center.x + rad * static_cast<float>(std::cos(a)),
                                           center.y + rad * static_cast<float>(std::sin(a)));
    }
    double wmax = 1e-9;
    for (double v : conn.weights) wmax = std::max(wmax, std::fabs(v));
    for (int i = 0; i < N; ++i) {
      for (int j = i + 1; j < N; ++j) {
        const double w = std::max(std::fabs(conn.weights[static_cast<size_t>(i * N + j)]),
                                  std::fabs(conn.weights[static_cast<size_t>(j * N + i)]));
        if (w < state.edge_threshold * wmax) continue;
        const float wn = static_cast<float>(w / wmax);
        const ImVec2& a = pos[static_cast<size_t>(i)];
        const ImVec2& b = pos[static_cast<size_t>(j)];
        const ImVec2 c1(a.x * 0.45f + center.x * 0.55f, a.y * 0.45f + center.y * 0.55f);
        const ImVec2 c2(b.x * 0.45f + center.x * 0.55f, b.y * 0.45f + center.y * 0.55f);
        const ImVec4 ecol(pal.accent.x, pal.accent.y, pal.accent.z, 0.18f + 0.72f * wn);
        dl->AddBezierCubic(a, c1, c2, b, ImGui::ColorConvertFloat4ToU32(ecol), 1.0f + 2.0f * wn);
      }
    }
    (void)mosaic;
    for (int i = 0; i < N; ++i) {
      const bool rh = (static_cast<size_t>(i) < conn.hemispheres.size() && conn.hemispheres[static_cast<size_t>(i)] != 0);
      const ImU32 nc = ImGui::ColorConvertFloat4ToU32(rh ? pal.secondary : pal.accent);
      dl->AddCircleFilled(pos[static_cast<size_t>(i)], 4.5f, nc);
      if (N <= 40 && static_cast<size_t>(i) < conn.region_labels.size()) {
        dl->AddText(ImVec2(pos[static_cast<size_t>(i)].x + 5, pos[static_cast<size_t>(i)].y - 5),
                    ImGui::ColorConvertFloat4ToU32(pal.text_dim),
                    conn.region_labels[static_cast<size_t>(i)].c_str());
      }
    }
  }
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// 3. Interactive Phase-Plane Explorer (all 30 TVB models via batched dfun)
// ---------------------------------------------------------------------------

void render_phase_plane_explorer(const char* id, PhasePlaneState& state,
                                 const SubnetworkConfig* sync_from_subnet) {
  ImGui::PushID(id);
  const auto& cat_list = builtin_model_catalog();
  const auto& reg = tvb::ir::ModelRegistry::instance();

  if (sync_from_subnet && sync_from_subnet->model_name != state.model_name) {
    state.model_name = sync_from_subnet->model_name;
    state.param_values.clear();
    state.extra_svars.clear();
    state.trajectories.clear();
  }

  ImGui::SetNextItemWidth(200.0f);
  if (ImGui::BeginCombo("Model", state.model_name.c_str())) {
    for (const auto& entry : cat_list) {
      if (ImGui::Selectable(entry.name.c_str(), entry.name == state.model_name)) {
        state.model_name = entry.name;
        state.param_values.clear();
        state.extra_svars.clear();
        state.trajectories.clear();
      }
    }
    ImGui::EndCombo();
  }

  const auto* cat = find_model_catalog_entry(state.model_name);
  const auto* info = reg.find_by_name(state.model_name);
  if (!cat || !info) {
    ImGui::TextDisabled("Model metadata unavailable.");
    ImGui::PopID();
    return;
  }

  state.svar_x = std::clamp(state.svar_x, 0, std::max(0, info->n_svar - 1));
  state.svar_y = std::clamp(state.svar_y, 0, std::max(0, info->n_svar - 1));
  if (info->n_svar >= 2 && state.svar_x == state.svar_y) {
    state.svar_y = (state.svar_x + 1) % info->n_svar;
  }

  if (state.param_values.size() != static_cast<size_t>(info->n_parm)) {
    state.param_values.assign(static_cast<size_t>(info->n_parm), 0.0f);
    for (size_t p = 0; p < info->parm_names.size(); ++p) {
      for (const auto& mp : cat->params) {
        if (mp.name == info->parm_names[p]) {
          state.param_values[p] = static_cast<float>(mp.default_val);
          break;
        }
      }
      if (sync_from_subnet) {
        auto it = sync_from_subnet->model_params.find(info->parm_names[p]);
        if (it != sync_from_subnet->model_params.end()) {
          state.param_values[p] = static_cast<float>(it->second);
        }
      }
    }
  }
  if (state.extra_svars.size() != static_cast<size_t>(info->n_svar)) {
    state.extra_svars.assign(static_cast<size_t>(info->n_svar), 0.0f);
  }

  ImGui::SameLine();
  if (ImGui::SmallButton("CLEAR TRAJ")) state.trajectories.clear();
  ImGui::SameLine();
  ImGui::SetNextItemWidth(110.0f);
  ImGui::SliderFloat("Coupling c0", &state.tonic_coupling, -2.0f, 2.0f, "%.3f");

  if (info->n_svar >= 2) {
    ImGui::SetNextItemWidth(110.0f);
    if (ImGui::BeginCombo("X Var", cat->svar_names[static_cast<size_t>(state.svar_x)].c_str())) {
      for (int i = 0; i < info->n_svar; ++i) {
        if (ImGui::Selectable(cat->svar_names[static_cast<size_t>(i)].c_str(), i == state.svar_x)) {
          state.svar_x = i;
          state.trajectories.clear();
        }
      }
      ImGui::EndCombo();
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(110.0f);
    if (ImGui::BeginCombo("Y Var", cat->svar_names[static_cast<size_t>(state.svar_y)].c_str())) {
      for (int i = 0; i < info->n_svar; ++i) {
        if (ImGui::Selectable(cat->svar_names[static_cast<size_t>(i)].c_str(), i == state.svar_y)) {
          state.svar_y = i;
          state.trajectories.clear();
        }
      }
      ImGui::EndCombo();
    }
  }

  // Up to 6 primary model parameter sliders
  const int n_show_p = std::min(6, info->n_parm);
  for (int p = 0; p < n_show_p; ++p) {
    float lo = -5.0f, hi = 5.0f;
    for (const auto& mp : cat->params) {
      if (mp.name == info->parm_names[static_cast<size_t>(p)]) {
        lo = static_cast<float>(mp.lo);
        hi = static_cast<float>(mp.hi);
        if (hi <= lo) { lo -= 1.0f; hi += 1.0f; }
        break;
      }
    }
    ImGui::SetNextItemWidth(110.0f);
    ImGui::SliderFloat(info->parm_names[static_cast<size_t>(p)].c_str(),
                       &state.param_values[static_cast<size_t>(p)], lo, hi, "%.3g");
    if ((p % 3) != 2 && p + 1 < n_show_p) ImGui::SameLine();
  }

  const int G = std::clamp(state.grid_res, 12, 48);
  const int n_grid = G * G;
  const int M = std::max(1, info->n_modes);
  const float* derived_ptr =
      cat->default_derived.empty() ? nullptr : cat->default_derived.data();
  const tvb::IsaKind isa = tvb::resolve_executor_isa();
  std::vector<double>& fx = state.cached_fx;
  std::vector<double>& fy = state.cached_fy;

  const float plot_h = std::max(220.0f, ImGui::GetContentRegionAvail().y - 10.0f);
  const char* xlabel = cat->svar_names[static_cast<size_t>(state.svar_x)].c_str();
  const char* ylabel = cat->svar_names[static_cast<size_t>(state.svar_y)].c_str();
  if (ImPlot::BeginPlot("Phase Plane (click to seed trajectory)", ImVec2(-1.0f, plot_h))) {
    ImPlot::SetupAxes(xlabel, ylabel);
    ImPlot::SetupAxesLimits(state.x_min, state.x_max, state.y_min, state.y_max, ImPlotCond_Once);
    ImPlot::SetupFinish();

    // Sync view bounds BEFORE evaluating the cached dfun grid so pan/zoom has zero frame lag.
    const ImPlotRect lim = ImPlot::GetPlotLimits();
    if (std::isfinite(lim.X.Min) && std::isfinite(lim.X.Max) && lim.X.Max > lim.X.Min &&
        std::isfinite(lim.Y.Min) && std::isfinite(lim.Y.Max) && lim.Y.Max > lim.Y.Min) {
      state.x_min = lim.X.Min; state.x_max = lim.X.Max;
      state.y_min = lim.Y.Min; state.y_max = lim.Y.Max;
    }

    if (!state.dfun_cache_valid(n_grid)) {
      const double dx_grid = (state.x_max - state.x_min) / static_cast<double>(G - 1);
      const double dy_grid = (state.y_max - state.y_min) / static_cast<double>(G - 1);
      fx.assign(static_cast<size_t>(n_grid), 0.0);
      fy.assign(static_cast<size_t>(n_grid), 0.0);
      std::vector<float> x_buf(static_cast<size_t>(info->n_svar * n_grid * M), 0.0f);
      std::vector<float> c_buf(static_cast<size_t>(std::max(1, info->n_cvar) * n_grid * M), state.tonic_coupling);
      std::vector<float> p_buf(static_cast<size_t>(n_grid * info->n_parm), 0.0f);
      std::vector<float> dx_buf(static_cast<size_t>(info->n_svar * n_grid * M), 0.0f);

      for (int n = 0; n < n_grid; ++n) {
        for (int p = 0; p < info->n_parm; ++p) {
          p_buf[static_cast<size_t>(n * info->n_parm + p)] = state.param_values[static_cast<size_t>(p)];
        }
      }
      for (int sv = 0; sv < info->n_svar; ++sv) {
        for (int j = 0; j < G; ++j) {
          for (int i = 0; i < G; ++i) {
            const int node = j * G + i;
            float val = state.extra_svars[static_cast<size_t>(sv)];
            if (sv == state.svar_x) val = static_cast<float>(state.x_min + i * dx_grid);
            if (sv == state.svar_y) val = static_cast<float>(state.y_min + j * dy_grid);
            for (int m = 0; m < M; ++m) {
              x_buf[static_cast<size_t>((sv * n_grid + node) * M + m)] = val;
            }
          }
        }
      }

      tvb::dispatch_dfun_isa_with_isa<1>(
          isa, info->id, n_grid, M, info->n_parm, info->n_svar, info->n_cvar,
          x_buf.data(), c_buf.data(), p_buf.data(), derived_ptr, nullptr, 0, dx_buf.data());

      for (int n = 0; n < n_grid; ++n) {
        fx[static_cast<size_t>(n)] = static_cast<double>(dx_buf[static_cast<size_t>((state.svar_x * n_grid + n) * M)]);
        fy[static_cast<size_t>(n)] = static_cast<double>(dx_buf[static_cast<size_t>((state.svar_y * n_grid + n) * M)]);
      }

      state.cache_model_name = state.model_name;
      state.cache_svar_x = state.svar_x;
      state.cache_svar_y = state.svar_y;
      state.cache_grid_res = state.grid_res;
      state.cache_tonic = state.tonic_coupling;
      state.cache_x_min = state.x_min;
      state.cache_x_max = state.x_max;
      state.cache_y_min = state.y_min;
      state.cache_y_max = state.y_max;
      state.cache_params = state.param_values;
      state.cache_extra = state.extra_svars;
      state.cache_valid = true;
    }

    const double draw_dx = (state.cache_x_max - state.cache_x_min) / static_cast<double>(G - 1);
    const double draw_dy = (state.cache_y_max - state.cache_y_min) / static_cast<double>(G - 1);
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    const auto& pal = ui::active_palette();
    const ImU32 qcol = ImGui::ColorConvertFloat4ToU32(ImVec4(pal.text_dim.x, pal.text_dim.y, pal.text_dim.z, 0.55f));

    for (int j = 0; j < G; j += 2) {
      for (int i = 0; i < G; i += 2) {
        const int n = j * G + i;
        const double ux = fx[static_cast<size_t>(n)];
        const double uy = fy[static_cast<size_t>(n)];
        const double spd = std::sqrt(ux * ux + uy * uy);
        if (!std::isfinite(spd) || spd < 1e-9) continue;
        const double x0 = state.cache_x_min + i * draw_dx;
        const double y0 = state.cache_y_min + j * draw_dy;
        const double len_x = (draw_dx * 1.4) * (ux / spd);
        const double len_y = (draw_dy * 1.4) * (uy / spd);
        const ImVec2 p0 = ImPlot::PlotToPixels(x0, y0);
        const ImVec2 p1 = ImPlot::PlotToPixels(x0 + len_x, y0 + len_y);
        dl->AddLine(p0, p1, qcol, 1.0f);
        dl->AddCircleFilled(p1, 1.8f, qcol);
      }
    }

    draw_marching_zero_contour(fx, G, G, state.cache_x_min, state.cache_x_max,
                               state.cache_y_min, state.cache_y_max, "dx/dt = 0", pal.accent);
    draw_marching_zero_contour(fy, G, G, state.cache_x_min, state.cache_x_max,
                               state.cache_y_min, state.cache_y_max, "dy/dt = 0", pal.secondary);

    // Click to integrate 2D projected orbit with 1-node dfun
    if (ImPlot::IsPlotHovered() && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
      const ImPlotPoint click = ImPlot::GetPlotMousePos();
      std::vector<float> sx = state.extra_svars;
      sx[static_cast<size_t>(state.svar_x)] = static_cast<float>(click.x);
      sx[static_cast<size_t>(state.svar_y)] = static_cast<float>(click.y);
      std::vector<std::pair<double, double>> traj;
      traj.reserve(static_cast<size_t>(state.traj_steps));
      std::vector<float> single_x(static_cast<size_t>(info->n_svar * M), 0.0f);
      std::vector<float> single_c(static_cast<size_t>(std::max(1, info->n_cvar) * M), state.tonic_coupling);
      std::vector<float> single_dx(static_cast<size_t>(info->n_svar * M), 0.0f);

      for (int st = 0; st < state.traj_steps; ++st) {
        traj.emplace_back(static_cast<double>(sx[static_cast<size_t>(state.svar_x)]),
                          static_cast<double>(sx[static_cast<size_t>(state.svar_y)]));
        for (int sv = 0; sv < info->n_svar; ++sv) {
          for (int m = 0; m < M; ++m) single_x[static_cast<size_t>(sv * M + m)] = sx[static_cast<size_t>(sv)];
        }
        tvb::dispatch_dfun_isa_with_isa<1>(
            isa, info->id, 1, M, info->n_parm, info->n_svar, info->n_cvar,
            single_x.data(), single_c.data(), state.param_values.data(), derived_ptr,
            nullptr, 0, single_dx.data());
        for (int sv = 0; sv < info->n_svar; ++sv) {
          sx[static_cast<size_t>(sv)] += static_cast<float>(state.dt_traj) * single_dx[static_cast<size_t>(sv * M)];
        }
        if (!std::isfinite(sx[static_cast<size_t>(state.svar_x)]) ||
            std::fabs(sx[static_cast<size_t>(state.svar_x)]) > 1e5f) break;
      }
      state.trajectories.push_back(std::move(traj));
    }

    for (size_t ti = 0; ti < state.trajectories.size(); ++ti) {
      const auto& tr = state.trajectories[ti];
      if (tr.size() < 2) continue;
      std::vector<double> tx(tr.size()), ty(tr.size());
      for (size_t k = 0; k < tr.size(); ++k) { tx[k] = tr[k].first; ty[k] = tr[k].second; }
      const std::string tlbl = "Orbit " + std::to_string(ti + 1);
      ImPlot::PlotLine(tlbl.c_str(), tx.data(), ty.data(), static_cast<int>(tr.size()),
                       ImPlotSpec(ImPlotProp_LineColor, channel_palette(static_cast<int>(ti)),
                                  ImPlotProp_LineWeight, 2.0f));
    }
    ImPlot::EndPlot();
  }
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// 4. Unified Matrix / Spectral / Graph Analysis Viewer
// ---------------------------------------------------------------------------

void render_matrix_analysis_viewer(const char* id, const MatrixAnalysisData& mat, int slice_idx) {
  ImGui::PushID(id);
  const auto& pal = ui::active_palette();
  const float h = std::max(220.0f, ImGui::GetContentRegionAvail().y - 16.0f);

  if (mat.analysis_kind == "CorrelationCoefficients" || mat.analysis_kind == "FcdMatrix" ||
      mat.analysis_kind == "CoherenceSpectrum" || mat.analysis_kind == "CrossCorrelation") {
    int rows = 0, cols = 0;
    size_t offset = 0;
    if (mat.shape.size() == 2 && mat.shape[0] > 0 && mat.shape[1] > 0) {
      rows = static_cast<int>(mat.shape[0]);
      cols = static_cast<int>(mat.shape[1]);
    } else if (mat.shape.size() == 3 && mat.shape[0] > 0 && mat.shape[1] > 0 && mat.shape[2] > 0) {
      const int S = std::clamp(slice_idx, 0, static_cast<int>(mat.shape[0] - 1));
      rows = static_cast<int>(mat.shape[1]);
      cols = static_cast<int>(mat.shape[2]);
      offset = static_cast<size_t>(S) * static_cast<size_t>(rows) * static_cast<size_t>(cols);
    }
    const size_t needed = offset + static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (rows <= 0 || cols <= 0 || needed == 0 || needed > mat.array_data.size()) {
      ImGui::TextDisabled("Incomplete or empty matrix analysis data.");
      ImGui::PopID();
      return;
    }
    const double* ptr = mat.array_data.data() + offset;
    const double vmin = (mat.analysis_kind == "CoherenceSpectrum") ? 0.0 : -1.0;
    const double vmax = 1.0;
    const ImPlotColormap cmap = (mat.analysis_kind == "CoherenceSpectrum")
                                    ? pal.cmap_sequential : pal.cmap_diverging;
    ImPlot::PushColormap(cmap);
    if (ImPlot::BeginPlot(mat.title.c_str(), ImVec2(-75.0f, h), ImPlotFlags_NoLegend)) {
      ImPlot::SetupAxes("Channel j", "Channel i");
      ImPlot::PlotHeatmap("##mat", ptr, rows, cols, vmin, vmax,
                          rows <= 12 ? "%.2f" : nullptr,
                          ImPlotPoint(0, 0), ImPlotPoint(cols, rows));
      ImPlot::EndPlot();
    }
    ImGui::SameLine();
    ImPlot::ColormapScale("##scale", vmin, vmax, ImVec2(68.0f, h), "%.2f", 0, cmap);
    ImPlot::PopColormap();
  } else if (mat.analysis_kind == "FourierSpectrum") {
    const int F = static_cast<int>(mat.frequencies.size());
    const int C_decl = (mat.shape.empty() || mat.shape[0] <= 0) ? 1 : static_cast<int>(mat.shape[0]);
    const int C = (F > 0) ? std::min(C_decl, static_cast<int>(mat.array_data.size() / static_cast<size_t>(F))) : 0;
    if (C <= 0 || F <= 0) {
      ImGui::TextDisabled("Empty Fourier spectrum.");
      ImGui::PopID();
      return;
    }
    if (ImPlot::BeginPlot(mat.title.c_str(), ImVec2(-1.0f, h))) {
      ImPlot::SetupAxes("Frequency (Hz)", "Power (log10)");
      std::vector<double> logp(static_cast<size_t>(F));
      for (int c = 0; c < std::min(C, 12); ++c) {
        for (int f = 0; f < F; ++f) {
          const double v = mat.array_data[static_cast<size_t>(c) * static_cast<size_t>(F) + static_cast<size_t>(f)];
          logp[static_cast<size_t>(f)] = std::log10(std::max(1e-12, v));
        }
        const std::string lbl = (static_cast<size_t>(c) < mat.labels.size())
            ? mat.labels[static_cast<size_t>(c)] : ("Ch" + std::to_string(c));
        ImPlot::PlotLine(lbl.c_str(), mat.frequencies.data(), logp.data(), F,
                         ImPlotSpec(ImPlotProp_LineColor, channel_palette(c), ImPlotProp_LineWeight, 1.5f));
      }
      ImPlot::EndPlot();
    }
  } else if (mat.analysis_kind == "WaveletCoefficients" && mat.shape.size() == 3) {
    const int F = static_cast<int>(mat.shape[0]);
    const int T = static_cast<int>(mat.shape[1]);
    const int C = static_cast<int>(mat.shape[2]);
    if (F <= 0 || T <= 0 || C <= 0 ||
        static_cast<size_t>(F) * static_cast<size_t>(T) * static_cast<size_t>(C) > mat.array_data.size()) {
      ImGui::TextDisabled("Incomplete wavelet scalogram data.");
      ImGui::PopID();
      return;
    }
    const int ch = std::clamp(slice_idx, 0, C - 1);
    std::vector<double> grid(static_cast<size_t>(F) * static_cast<size_t>(T));
    double mx = 1e-9;
    for (int f = 0; f < F; ++f) {
      for (int t = 0; t < T; ++t) {
        const double v = mat.array_data[static_cast<size_t>((f * T + t) * C + ch)];
        grid[static_cast<size_t>(f * T + t)] = v;
        mx = std::max(mx, v);
      }
    }
    ImPlot::PushColormap(pal.cmap_plasma);
    if (ImPlot::BeginPlot(mat.title.c_str(), ImVec2(-75.0f, h), ImPlotFlags_NoLegend)) {
      ImPlot::SetupAxes("Time Bin", "Freq Scale Index");
      ImPlot::PlotHeatmap("##scalogram", grid.data(), F, T, 0.0, mx, nullptr,
                          ImPlotPoint(0, 0), ImPlotPoint(T, F));
      ImPlot::EndPlot();
    }
    ImGui::SameLine();
    ImPlot::ColormapScale("##wscale", 0.0, mx, ImVec2(68.0f, h), "%.2g", 0, pal.cmap_plasma);
    ImPlot::PopColormap();
  } else if (mat.analysis_kind == "PrincipalComponents") {
    const int D = static_cast<int>(mat.time_axis.size());
    if (D <= 0) {
      ImGui::TextDisabled("Empty PCA results.");
      ImGui::PopID();
      return;
    }
    if (ImPlot::BeginPlot("PCA Explained Variance Ratio", ImVec2(-1.0f, h))) {
      ImPlot::SetupAxes("Component", "Explained Variance Ratio");
      ImPlot::PlotBars("Variance", mat.time_axis.data(), D, 0.65, 1.0,
                       ImPlotSpec(ImPlotProp_FillColor, pal.accent));
      ImPlot::EndPlot();
    }
  } else if (mat.analysis_kind == "ConnectivityMeasure" && mat.shape.size() == 2) {
    if (mat.shape[0] <= 0 || mat.shape[1] <= 0) {
      ImGui::TextDisabled("Empty ConnectivityMeasure results.");
      ImGui::PopID();
      return;
    }
    const int R = static_cast<int>(std::min<int64_t>(5, mat.shape[0]));
    const int N = static_cast<int>(mat.shape[1]);
    const int row = std::clamp(slice_idx, 0, R - 1);
    const size_t offset = static_cast<size_t>(row) * static_cast<size_t>(N);
    if (offset + static_cast<size_t>(N) > mat.array_data.size()) {
      ImGui::TextDisabled("Incomplete ConnectivityMeasure data.");
      ImGui::PopID();
      return;
    }
    const char* metric_names[5] = {"In Strength", "Out Strength", "Degree", "Clustering Coeff", "Nodal Efficiency"};
    if (mat.frequencies.size() >= 3) {
      ImGui::TextColored(pal.accent, "Global Efficiency: %.4f  |  Mean Clustering: %.4f  |  Density: %.4f",
                         mat.frequencies[0], mat.frequencies[1], mat.frequencies[2]);
    }
    if (ImPlot::BeginPlot(metric_names[row], ImVec2(-1.0f, h - 24.0f))) {
      ImPlot::SetupAxes("Region", metric_names[row]);
      ImPlot::PlotBars(metric_names[row], mat.array_data.data() + offset, N,
                       0.7, 0.0, ImPlotSpec(ImPlotProp_FillColor, pal.secondary));
      ImPlot::EndPlot();
    }
  }
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// 5. 2D Scalp Topomap (Azimuthal projection + IDW)
// ---------------------------------------------------------------------------

void render_scalp_topomap(const char* id, const SensorsData& sensors,
                          const TimeSeriesData* ts, int time_idx) {
  ImGui::PushID(id);
  const int64_t S = sensors.number_of_sensors;
  if (S <= 0 || sensors.locations.size() < static_cast<size_t>(S * 3)) {
    ImGui::TextDisabled("Sensors required for scalp topomap.");
    ImGui::PopID();
    return;
  }

  std::vector<double> sx(static_cast<size_t>(S)), sy(static_cast<size_t>(S)), sval(static_cast<size_t>(S));
  double r_max = 1e-6;
  for (int64_t i = 0; i < S; ++i) {
    const double x = sensors.locations[static_cast<size_t>(i * 3 + 0)];
    const double y = sensors.locations[static_cast<size_t>(i * 3 + 1)];
    const double z = sensors.locations[static_cast<size_t>(i * 3 + 2)];
    const double rad = std::sqrt(x * x + y * y + z * z) + 1e-9;
    // Azimuthal projection from top (+Z) onto XY disk
    const double theta = std::acos(std::clamp(z / rad, -1.0, 1.0));
    const double phi = std::atan2(y, x);
    sx[static_cast<size_t>(i)] = theta * std::cos(phi);
    sy[static_cast<size_t>(i)] = theta * std::sin(phi);
    r_max = std::max(r_max, std::sqrt(sx[static_cast<size_t>(i)] * sx[static_cast<size_t>(i)] +
                                      sy[static_cast<size_t>(i)] * sy[static_cast<size_t>(i)]));
    if (ts && !ts->data.empty() && i < ts->shape[2]) {
      const int64_t t = std::clamp<int64_t>(time_idx, 0, ts->shape[0] - 1);
      const size_t idx = static_cast<size_t>((t * ts->shape[1] * ts->shape[2] + i) * ts->shape[3]);
      sval[static_cast<size_t>(i)] = (idx < ts->data.size()) ? static_cast<double>(ts->data[idx]) : 0.0;
    } else {
      sval[static_cast<size_t>(i)] = z / rad;
    }
  }
  const auto [it_mn, it_mx] = std::minmax_element(sval.begin(), sval.end());
  const double vmin = *it_mn, vmax = std::max(vmin + 1e-6, *it_mx);

  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const float sz = std::max(160.0f, std::min(avail.x, avail.y - 8.0f));
  const ImVec2 p0 = ImGui::GetCursorScreenPos();
  ImGui::InvisibleButton("##topo", ImVec2(sz, sz));
  ImDrawList* dl = ImGui::GetWindowDrawList();
  const auto& pal = ui::active_palette();
  const ImVec2 ctr(p0.x + sz * 0.5f, p0.y + sz * 0.5f);
  const float rad_px = sz * 0.42f;

  // IDW grid render inside circle
  const int G = 32;
  const float step = (2.0f * rad_px) / static_cast<float>(G);
  for (int gy = 0; gy < G; ++gy) {
    for (int gx = 0; gx < G; ++gx) {
      const float dx = -rad_px + (gx + 0.5f) * step;
      const float dy = -rad_px + (gy + 0.5f) * step;
      if (dx * dx + dy * dy > rad_px * rad_px) continue;
      const double qx = (dx / rad_px) * r_max;
      const double qy = (-dy / rad_px) * r_max;
      double num = 0.0, den = 0.0;
      for (int64_t i = 0; i < S; ++i) {
        const double d2 = (qx - sx[static_cast<size_t>(i)]) * (qx - sx[static_cast<size_t>(i)]) +
                          (qy - sy[static_cast<size_t>(i)]) * (qy - sy[static_cast<size_t>(i)]) + 1e-3;
        const double w = 1.0 / (d2 * d2);
        num += w * sval[static_cast<size_t>(i)];
        den += w;
      }
      const float normv = static_cast<float>(((num / std::max(1e-12, den)) - vmin) / (vmax - vmin));
      const ImU32 c = ImGui::ColorConvertFloat4ToU32(
          ImVec4(0.10f + 0.85f * normv, 0.25f + 0.65f * (1.0f - std::fabs(normv - 0.5f) * 2.0f),
                 0.90f * (1.0f - normv), 1.0f));
      dl->AddRectFilled(ImVec2(ctr.x + dx - step * 0.55f, ctr.y + dy - step * 0.55f),
                        ImVec2(ctr.x + dx + step * 0.55f, ctr.y + dy + step * 0.55f), c);
    }
  }
  const ImU32 bcol = ImGui::ColorConvertFloat4ToU32(pal.accent);
  dl->AddCircle(ctr, rad_px, bcol, 48, 2.0f);
  // Nose triangle
  dl->AddLine(ImVec2(ctr.x - 10, ctr.y - rad_px), ImVec2(ctr.x, ctr.y - rad_px - 14), bcol, 2.0f);
  dl->AddLine(ImVec2(ctr.x + 10, ctr.y - rad_px), ImVec2(ctr.x, ctr.y - rad_px - 14), bcol, 2.0f);
  for (int64_t i = 0; i < S; ++i) {
    const float px = ctr.x + static_cast<float>(sx[static_cast<size_t>(i)] / r_max) * rad_px * 0.92f;
    const float py = ctr.y - static_cast<float>(sy[static_cast<size_t>(i)] / r_max) * rad_px * 0.92f;
    dl->AddCircleFilled(ImVec2(px, py), 2.5f, IM_COL32(255, 255, 255, 220));
  }
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// 6. 3-Plane Orthogonal NIfTI MRI Viewer
// ---------------------------------------------------------------------------

void render_nifti_orthogonal_viewer(const char* id, const VolumeMriData& vol,
                                    NiftiSliceState& state) {
  ImGui::PushID(id);
  if (vol.dim_x <= 0 || vol.dim_y <= 0 || vol.dim_z <= 0 || vol.voxels.empty()) {
    ImGui::TextDisabled("Empty VolumeMRI.");
    ImGui::PopID();
    return;
  }
  if (!state.initialized) {
    state.ix = static_cast<int>(vol.dim_x / 2);
    state.iy = static_cast<int>(vol.dim_y / 2);
    state.iz = static_cast<int>(vol.dim_z / 2);
    const auto [mn, mx] = std::minmax_element(vol.voxels.begin(), vol.voxels.end());
    state.win_min = *mn;
    state.win_max = std::max(*mn + 1e-4f, *mx);
    state.initialized = true;
  }

  ImGui::SetNextItemWidth(100.0f);
  ImGui::SliderInt("X", &state.ix, 0, static_cast<int>(vol.dim_x - 1));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(100.0f);
  ImGui::SliderInt("Y", &state.iy, 0, static_cast<int>(vol.dim_y - 1));
  ImGui::SameLine();
  ImGui::SetNextItemWidth(100.0f);
  ImGui::SliderInt("Z", &state.iz, 0, static_cast<int>(vol.dim_z - 1));

  auto at = [&](int x, int y, int z) -> double {
    const size_t idx = static_cast<size_t>(
        ((static_cast<int64_t>(state.it) * vol.dim_z + z) * vol.dim_y + y) * vol.dim_x + x);
    return (idx < vol.voxels.size()) ? static_cast<double>(vol.voxels[idx]) : 0.0;
  };

  const int nx = static_cast<int>(vol.dim_x);
  const int ny = static_cast<int>(vol.dim_y);
  const int nz = static_cast<int>(vol.dim_z);
  const float pane_w = std::max(140.0f, (ImGui::GetContentRegionAvail().x - 16.0f) / 3.0f);
  const float pane_h = std::max(160.0f, ImGui::GetContentRegionAvail().y - 12.0f);

  std::vector<double> ax(static_cast<size_t>(nx * ny));
  for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) ax[static_cast<size_t>((ny - 1 - y) * nx + x)] = at(x, y, state.iz);

  std::vector<double> cor(static_cast<size_t>(nx * nz));
  for (int z = 0; z < nz; ++z)
    for (int x = 0; x < nx; ++x) cor[static_cast<size_t>((nz - 1 - z) * nx + x)] = at(x, state.iy, z);

  std::vector<double> sag(static_cast<size_t>(ny * nz));
  for (int z = 0; z < nz; ++z)
    for (int y = 0; y < ny; ++y) sag[static_cast<size_t>((nz - 1 - z) * ny + y)] = at(state.ix, y, z);

  ImPlot::PushColormap(ImPlotColormap_Greys);
  if (ImPlot::BeginPlot("Axial", ImVec2(pane_w, pane_h), ImPlotFlags_NoLegend)) {
    ImPlot::SetupAxesLimits(0, nx, 0, ny, ImPlotCond_Always);
    ImPlot::PlotHeatmap("##ax", ax.data(), ny, nx, state.win_min, state.win_max, nullptr,
                        ImPlotPoint(0, 0), ImPlotPoint(nx, ny));
    ImPlot::EndPlot();
  }
  ImGui::SameLine();
  if (ImPlot::BeginPlot("Coronal", ImVec2(pane_w, pane_h), ImPlotFlags_NoLegend)) {
    ImPlot::SetupAxesLimits(0, nx, 0, nz, ImPlotCond_Always);
    ImPlot::PlotHeatmap("##cor", cor.data(), nz, nx, state.win_min, state.win_max, nullptr,
                        ImPlotPoint(0, 0), ImPlotPoint(nx, nz));
    ImPlot::EndPlot();
  }
  ImGui::SameLine();
  if (ImPlot::BeginPlot("Sagittal", ImVec2(pane_w, pane_h), ImPlotFlags_NoLegend)) {
    ImPlot::SetupAxesLimits(0, ny, 0, nz, ImPlotCond_Always);
    ImPlot::PlotHeatmap("##sag", sag.data(), nz, ny, state.win_min, state.win_max, nullptr,
                        ImPlotPoint(0, 0), ImPlotPoint(ny, nz));
    ImPlot::EndPlot();
  }
  ImPlot::PopColormap();
  ImGui::PopID();
}

// ---------------------------------------------------------------------------
// Generic Plot2DScene Renderer & Thin Workbench Panel (tvb::workbench)
// ---------------------------------------------------------------------------

static ImVec4 rgba_u32_to_imvec4(uint32_t rgba) {
  return ImVec4(((rgba >> 24) & 0xFFu) / 255.0f,
                ((rgba >> 16) & 0xFFu) / 255.0f,
                ((rgba >> 8) & 0xFFu) / 255.0f,
                (rgba & 0xFFu) / 255.0f);
}

void render_plot2d_scene(const char* id,
                         const tvb::workbench::Plot2DScene& scene,
                         float height,
                         const std::function<void(double, double)>& on_click) {
  ImGui::PushID(id);
  const std::string title = scene.title.empty() ? std::string("##scene") : scene.title;
  if (scene.has_heatmap && scene.heatmap.rows > 0 && scene.heatmap.cols > 0) {
    ImPlot::PushColormap(scene.heatmap.diverging ? ImPlotColormap_RdBu : ImPlotColormap_Viridis);
  }
  const bool has_hm = scene.has_heatmap && scene.heatmap.rows > 0 && scene.heatmap.cols > 0 &&
                      scene.heatmap.values.size() >=
                          static_cast<size_t>(scene.heatmap.rows) * static_cast<size_t>(scene.heatmap.cols);
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const bool show_cbar = has_hm && avail_w > 240.0f;
  const float plot_w = show_cbar ? std::max(140.0f, avail_w - 64.0f) : -1.0f;
  if (ImPlot::BeginPlot(title.c_str(), ImVec2(plot_w, height))) {
    ImPlot::SetupAxes(scene.x_label.c_str(), scene.y_label.c_str());
    ImPlot::SetupAxesLimits(scene.x_min, scene.x_max, scene.y_min, scene.y_max, ImPlotCond_Once);

    // 0. Optional Heatmap backdrop (FC, FCD, PSE, Coherence, Wavelet, Weights)
    if (has_hm) {
      ImPlot::PlotHeatmap("##hm", scene.heatmap.values.data(),
                          scene.heatmap.rows, scene.heatmap.cols,
                          scene.heatmap.vmin, scene.heatmap.vmax, nullptr,
                          ImPlotPoint(scene.x_min, scene.y_min),
                          ImPlotPoint(scene.x_max, scene.y_max));
    }

    ImDrawList* dl = ImPlot::GetPlotDrawList();

    // 1. Vector field arrows
    if (!scene.arrows.empty()) {
      const auto& pal = ui::active_palette();
      const ImU32 acol = ImGui::ColorConvertFloat4ToU32(
          ImVec4(pal.text_dim.x, pal.text_dim.y, pal.text_dim.z, 0.55f));
      const double scale_x = 0.032 * (scene.x_max - scene.x_min);
      const double scale_y = 0.032 * (scene.y_max - scene.y_min);
      for (const auto& a : scene.arrows) {
        const ImVec2 p0 = ImPlot::PlotToPixels(a.x, a.y);
        const ImVec2 p1 = ImPlot::PlotToPixels(a.x + a.dx * scale_x, a.y + a.dy * scale_y);
        dl->AddLine(p0, p1, acol, 1.0f);
        dl->AddCircleFilled(p1, 1.6f, acol);
      }
    }

    // 2. Polylines (solid & dashed)
    for (size_t i = 0; i < scene.polylines.size(); ++i) {
      const auto& pl = scene.polylines[i];
      if (pl.xs.size() < 2u || pl.xs.size() != pl.ys.size()) continue;
      const ImVec4 col = rgba_u32_to_imvec4(pl.color_rgba);
      const std::string lbl = pl.label.empty() ? ("##pl_" + std::to_string(i)) : pl.label;
      if (!pl.dashed) {
        ImPlot::PlotLine(lbl.c_str(), pl.xs.data(), pl.ys.data(), static_cast<int>(pl.xs.size()),
                         ImPlotSpec(ImPlotProp_LineColor, col, ImPlotProp_LineWeight, pl.width));
      } else {
        const ImU32 ucol = ImGui::ColorConvertFloat4ToU32(col);
        ImPlot::PushPlotClipRect();
        constexpr float kDashLen = 7.0f;
        constexpr float kGapLen = 5.0f;
        const float cycle = kDashLen + kGapLen;
        float dist_in_cycle = 0.0f;
        for (size_t k = 0; k + 1 < pl.xs.size(); ++k) {
          const ImVec2 p0 = ImPlot::PlotToPixels(pl.xs[k], pl.ys[k]);
          const ImVec2 p1 = ImPlot::PlotToPixels(pl.xs[k + 1], pl.ys[k + 1]);
          const float dx = p1.x - p0.x;
          const float dy = p1.y - p0.y;
          const float seg_len = std::sqrt(dx * dx + dy * dy);
          if (seg_len < 1e-3f) continue;
          const float ux = dx / seg_len;
          const float uy = dy / seg_len;
          float s = 0.0f;
          while (s < seg_len) {
            const float rem_in_cycle = cycle - dist_in_cycle;
            const bool drawing = dist_in_cycle < kDashLen;
            const float step = std::min(seg_len - s, drawing ? (kDashLen - dist_in_cycle) : rem_in_cycle);
            if (drawing && step > 0.25f) {
              dl->AddLine(ImVec2(p0.x + ux * s, p0.y + uy * s),
                          ImVec2(p0.x + ux * (s + step), p0.y + uy * (s + step)),
                          ucol, pl.width);
            }
            s += step;
            dist_in_cycle = std::fmod(dist_in_cycle + step, cycle);
          }
        }
        ImPlot::PopPlotClipRect();
        if (!pl.label.empty()) {
          ImPlot::PlotDummy(pl.label.c_str(),
                            ImPlotSpec(ImPlotProp_LineColor, col, ImPlotProp_LineWeight, pl.width));
        }
      }
    }

    // 3. Markers (equilibria & bifurcation special points)
    for (size_t i = 0; i < scene.markers.size(); ++i) {
      const auto& m = scene.markers[i];
      const ImVec4 col = rgba_u32_to_imvec4(m.color_rgba);
      const ImU32 ucol = ImGui::ColorConvertFloat4ToU32(col);
      const ImVec2 p = ImPlot::PlotToPixels(m.x, m.y);
      if (m.shape == "circle_open") {
        dl->AddCircle(p, m.size, ucol, 16, 2.0f);
      } else if (m.shape == "cross") {
        const float r = m.size * 0.85f;
        dl->AddLine(ImVec2(p.x - r, p.y - r), ImVec2(p.x + r, p.y + r), ucol, 2.2f);
        dl->AddLine(ImVec2(p.x - r, p.y + r), ImVec2(p.x + r, p.y - r), ucol, 2.2f);
      } else if (m.shape == "diamond") {
        const float r = m.size;
        ImVec2 pts[4] = {{p.x, p.y - r}, {p.x + r, p.y}, {p.x, p.y + r}, {p.x - r, p.y}};
        dl->AddConvexPolyFilled(pts, 4, ucol);
      } else if (m.shape == "triangle") {
        const float r = m.size;
        dl->AddTriangleFilled(ImVec2(p.x, p.y - r), ImVec2(p.x + r, p.y + r), ImVec2(p.x - r, p.y + r), ucol);
      } else {
        dl->AddCircleFilled(p, m.size, ucol, 16);
      }
      if (!m.label.empty()) {
        dl->AddText(ImVec2(p.x + m.size + 3.0f, p.y - 7.0f), ucol, m.label.c_str());
      }
      if (ImPlot::IsPlotHovered()) {
        const ImVec2 mp = ImGui::GetMousePos();
        if (std::hypot(mp.x - p.x, mp.y - p.y) <= m.size + 6.0f && !m.detail.empty()) {
          ImGui::SetTooltip("%s: %s", m.label.c_str(), m.detail.c_str());
        }
      }
    }

    if (on_click && ImPlot::IsPlotHovered() && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
      const ImVec2 drag = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
      if (drag.x * drag.x + drag.y * drag.y < 16.0f) {
        const ImPlotPoint pt = ImPlot::GetPlotMousePos();
        on_click(pt.x, pt.y);
      }
    }

    ImPlot::EndPlot();
  }
  if (show_cbar) {
    ImGui::SameLine(0.0f, 4.0f);
    ImPlot::ColormapScale("##hm_scale", scene.heatmap.vmin, scene.heatmap.vmax, ImVec2(58.0f, height));
  }
  if (scene.has_heatmap && scene.heatmap.rows > 0 && scene.heatmap.cols > 0) {
    ImPlot::PopColormap();
  }
  ImGui::PopID();
}

void render_workbench_panel(
    const char* id, WorkbenchPanelState& st,
    tvb::workbench::WorkbenchSession& wb,
    const std::vector<dao::DataTypeRecord>& project_records,
    const SubnetworkConfig* sync_from_subnet,
    const std::function<void()>& on_datatypes_created) {
  ImGui::PushID(id);

  // Poll any queued async tool/workflow results from FIFO JobManager
  for (auto& tr : wb.poll_completed_tools()) {
    const bool created = !tr.created_gids.empty();
    st.last_tool = std::move(tr);
    st.selected_scene_idx = 0;
    if (created && on_datatypes_created) on_datatypes_created();
  }
  for (auto& wr : wb.poll_completed_workflows()) {
    const bool created = !wr.created_gids.empty();
    st.last_workflow = std::move(wr);
    st.selected_scene_idx = 0;
    if (created && on_datatypes_created) on_datatypes_created();
  }

  const char* top_tabs[3] = {"Universal Tool Studio (16 Tools)", "Composed Workflows (6 Pipelines)", "Interactive Dynamics (AUTO-2000)"};
  for (int i = 0; i < 3; ++i) {
    if (i > 0) ImGui::SameLine();
    if (ImGui::RadioButton(top_tabs[i], st.sub_tab == i)) {
      st.sub_tab = i;
      if (i == 2) st.initialized = false;
    }
  }
  ImGui::Separator();

  // ---- Mode 0: Universal Self-Describing Tool Studio ----
  if (st.sub_tab == 0) {
    const char* cats[8] = {"all", "data", "dynamics", "simulate", "explore", "fit", "sbi", "analyze"};
    for (int i = 0; i < 8; ++i) {
      if (i > 0) ImGui::SameLine();
      if (ImGui::SmallButton(cats[i])) st.cat_filter_idx = i;
    }
    const auto tools = wb.list_tools(cats[std::clamp(st.cat_filter_idx, 0, 7)]);

    ImGui::BeginChild("wb_tool_list", ImVec2(240, 260), true);
    for (const auto& t : tools) {
      const bool sel = (st.selected_tool_id == t.id);
      if (ImGui::Selectable((t.title + "##" + t.id).c_str(), sel)) {
        st.selected_tool_id = t.id;
      }
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("[%s] %s", t.category.c_str(), t.description.c_str());
    }
    ImGui::EndChild();

    ImGui::SameLine();
    ImGui::BeginChild("wb_tool_form", ImVec2(0, 260), true);
    const auto* spec = wb.find_tool(st.selected_tool_id);
    if (!spec && !tools.empty()) {
      st.selected_tool_id = tools[0].id;
      spec = &tools[0];
    }
    if (spec) {
      ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "%s (%s)", spec->title.c_str(), spec->id.c_str());
      ImGui::TextWrapped("%s", spec->description.c_str());
      ImGui::Separator();

      auto& pvals = st.tool_param_values[spec->id];
      if (!pvals.is_object()) pvals = nlohmann::json::object();

      for (const auto& p : spec->params) {
        if (!tvb::workbench::is_param_visible(p, pvals, spec)) continue;
        if (!pvals.contains(p.name)) pvals[p.name] = p.default_value;
        ImGui::PushID(p.name.c_str());
        if (p.kind == tvb::workbench::ParamKind::Float) {
          float v = pvals[p.name].is_number() ? pvals[p.name].get<float>() : 0.0f;
          if (p.has_range) {
            if (ImGui::SliderFloat(p.label.c_str(), &v, static_cast<float>(p.min_val), static_cast<float>(p.max_val))) {
              pvals[p.name] = static_cast<double>(v);
            }
          } else if (ImGui::InputFloat(p.label.c_str(), &v)) {
            pvals[p.name] = static_cast<double>(v);
          }
        } else if (p.kind == tvb::workbench::ParamKind::Int) {
          int v = pvals[p.name].is_number() ? pvals[p.name].get<int>() : 0;
          if (p.has_range) {
            if (ImGui::SliderInt(p.label.c_str(), &v, static_cast<int>(p.min_val), static_cast<int>(p.max_val))) {
              pvals[p.name] = v;
            }
          } else if (ImGui::InputInt(p.label.c_str(), &v)) {
            pvals[p.name] = v;
          }
        } else if (p.kind == tvb::workbench::ParamKind::Bool) {
          bool v = pvals[p.name].is_boolean() ? pvals[p.name].get<bool>() : false;
          if (ImGui::Checkbox(p.label.c_str(), &v)) pvals[p.name] = v;
        } else if (p.kind == tvb::workbench::ParamKind::Enum && !p.enum_choices.empty()) {
          std::string cur = pvals[p.name].is_string() ? pvals[p.name].get<std::string>() : p.enum_choices[0];
          if (ImGui::BeginCombo(p.label.c_str(), cur.empty() ? "(Any)" : cur.c_str())) {
            for (const auto& ch : p.enum_choices) {
              if (ImGui::Selectable(ch.empty() ? "(Any)" : ch.c_str(), ch == cur)) pvals[p.name] = ch;
            }
            ImGui::EndCombo();
          }
        } else if (p.kind == tvb::workbench::ParamKind::DatatypeRef) {
          std::string cur = pvals[p.name].is_string() ? pvals[p.name].get<std::string>() : std::string();
          std::string preview = cur.empty() ? "(Auto: latest)" : cur.substr(0, 12);
          for (const auto& r : project_records) {
            if (r.gid == cur) { preview = r.title + " [" + r.type + "]"; break; }
          }
          if (ImGui::BeginCombo(p.label.c_str(), preview.c_str())) {
            if (ImGui::Selectable("(Auto: latest)", cur.empty())) pvals[p.name] = "";
            for (const auto& r : project_records) {
              const bool match = tvb::workbench::datatype_matches_filter(r.type, p.datatype_filter);
              if (!match) continue;
              if (ImGui::Selectable((r.title + " [" + r.type + "]##" + r.gid).c_str(), r.gid == cur)) {
                pvals[p.name] = r.gid;
              }
            }
            ImGui::EndCombo();
          }
        } else {
          std::string cur = pvals[p.name].is_string() ? pvals[p.name].get<std::string>() : std::string();
          char buf[256];
          std::snprintf(buf, sizeof(buf), "%s", cur.c_str());
          if (ImGui::InputText(p.label.c_str(), buf, sizeof(buf))) pvals[p.name] = std::string(buf);
        }
        ImGui::PopID();
      }

      ImGui::Separator();
      if (ImGui::Button("Run Now")) {
        st.last_tool = wb.invoke_tool(spec->id, pvals);
        st.selected_scene_idx = 0;
        if (!st.last_tool.created_gids.empty() && on_datatypes_created) on_datatypes_created();
      }
      ImGui::SameLine();
      if (ImGui::Button("Enqueue in FIFO Queue")) {
        wb.enqueue_tool(spec->id, pvals);
      }
    }
    ImGui::EndChild();

    if (!st.last_tool.tool_id.empty()) {
      ImGui::TextColored(st.last_tool.ok ? ImVec4(0.3f, 0.9f, 0.55f, 1.0f) : ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                         "[%s] %s (%.1f ms)", st.last_tool.tool_id.c_str(),
                         st.last_tool.ok ? st.last_tool.summary.c_str() : st.last_tool.error.c_str(),
                         st.last_tool.elapsed_ms);
      if (st.last_tool.ok && !st.last_tool.scenes.empty()) {
        st.selected_scene_idx = std::clamp(st.selected_scene_idx, 0, static_cast<int>(st.last_tool.scenes.size() - 1));
        render_plot2d_scene("studio_tool_scene", st.last_tool.scenes[st.selected_scene_idx], 330.0f);
      }
    }
    ImGui::PopID();
    return;
  }

  // ---- Mode 1: Composed Multi-Step Workflows ----
  if (st.sub_tab == 1) {
    const auto wfs = wb.list_workflows();
    if (!wfs.empty()) {
      st.selected_workflow_idx = std::clamp(st.selected_workflow_idx, 0, static_cast<int>(wfs.size() - 1));
      if (ImGui::BeginCombo("Workflow", wfs[st.selected_workflow_idx].title.c_str())) {
        for (int i = 0; i < static_cast<int>(wfs.size()); ++i) {
          if (ImGui::Selectable(wfs[i].title.c_str(), st.selected_workflow_idx == i)) {
            st.selected_workflow_idx = i;
          }
        }
        ImGui::EndCombo();
      }
      ImGui::TextWrapped("%s", wfs[st.selected_workflow_idx].description.c_str());
      if (ImGui::Button("Run Workflow Now")) {
        st.last_workflow = wb.run_workflow(wfs[st.selected_workflow_idx].id);
        st.selected_scene_idx = 0;
        if (!st.last_workflow.created_gids.empty() && on_datatypes_created) on_datatypes_created();
      }
      ImGui::SameLine();
      if (ImGui::Button("Enqueue Workflow in FIFO Queue")) {
        wb.enqueue_workflow(wfs[st.selected_workflow_idx].id);
      }
      if (!st.last_workflow.workflow_id.empty()) {
        ImGui::TextColored(st.last_workflow.ok ? ImVec4(0.2f, 0.9f, 0.4f, 1.0f) : ImVec4(1.0f, 0.3f, 0.3f, 1.0f),
                           "%s (%.1f ms)",
                           st.last_workflow.ok ? st.last_workflow.summary.c_str() : st.last_workflow.error.c_str(),
                           st.last_workflow.elapsed_ms);
        if (!st.last_workflow.scenes.empty()) {
          for (int si = 0; si < static_cast<int>(st.last_workflow.scenes.size()); ++si) {
            if (si > 0) ImGui::SameLine();
            if (ImGui::SmallButton((st.last_workflow.scenes[si].title + "##sc" + std::to_string(si)).c_str())) {
              st.selected_scene_idx = si;
            }
          }
          st.selected_scene_idx = std::clamp(st.selected_scene_idx, 0, static_cast<int>(st.last_workflow.scenes.size() - 1));
          render_plot2d_scene("wf_scene", st.last_workflow.scenes[st.selected_scene_idx], 380.0f);
        }
      }
    }
    ImGui::PopID();
    return;
  }

  // ---- Mode 2: Interactive Single-Node Dynamics & AUTO-2000 Explorer ----
  if (sync_from_subnet && ImGui::SmallButton("Sync Active Subnet Model")) {
    st.model_name = sync_from_subnet->model_name;
    st.initialized = false;
  }
  ImGui::SameLine();
  const char* dyn_tabs[3] = {"Phase Plane (AD+Sep)", "1D Bifurcation", "2D Codim-2 Map"};
  for (int i = 0; i < 3; ++i) {
    if (i > 0) ImGui::SameLine();
    if (ImGui::RadioButton(dyn_tabs[i], st.dyn_mode == i)) {
      st.dyn_mode = i;
      st.initialized = false;
    }
  }

  auto build_active_params = [&]() -> nlohmann::json {
    nlohmann::json p = nlohmann::json::object();
    if (sync_from_subnet && sync_from_subnet->model_name == st.model_name) {
      for (const auto& [k, v] : sync_from_subnet->model_params) p[k] = v;
    }
    return p;
  };

  const auto& catalog = builtin_model_catalog();
  if (ImGui::BeginCombo("Model", st.model_name.c_str())) {
    for (const auto& m : catalog) {
      if (ImGui::Selectable(m.name.c_str(), st.model_name == m.name)) {
        st.model_name = m.name;
        st.orbit_seeds.clear();
        if (!m.params.empty()) st.param1 = m.params[0].name;
        if (m.params.size() > 1) st.param2 = m.params[1].name;
        st.initialized = false;
      }
    }
    ImGui::EndCombo();
  }

  bool trigger = !st.initialized;
  if (st.dyn_mode == 0) {
    ImGui::Checkbox("Separatrices", &st.show_separatrices);
    ImGui::SameLine();
    if (ImGui::SmallButton("Clear Orbits")) {
      st.orbit_seeds.clear();
      trigger = true;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Recompute")) trigger = true;
    if (trigger) {
      nlohmann::json seeds = nlohmann::json::array();
      for (const auto& s : st.orbit_seeds) seeds.push_back({s.first, s.second});
      st.last_tool = wb.invoke_tool("dyn.phase_plane_2d", {
          {"model", st.model_name}, {"params", build_active_params()},
          {"show_separatrices", st.show_separatrices}, {"orbit_seeds", seeds}});
      st.initialized = true;
    }
  } else if (st.dyn_mode == 1) {
    char pbuf[64];
    std::snprintf(pbuf, sizeof(pbuf), "%s", st.param1.c_str());
    ImGui::SetNextItemWidth(110);
    if (ImGui::InputText("Param", pbuf, sizeof(pbuf))) st.param1 = pbuf;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(160);
    ImGui::DragFloatRange2("Range", &st.p1_min, &st.p1_max, 0.1f, -50.0f, 50.0f);
    ImGui::SameLine();
    ImGui::Checkbox("Limit Cycles", &st.continue_lc);
    ImGui::SameLine();
    if (ImGui::Button("Continue 1D") || trigger) {
      st.last_tool = wb.invoke_tool("dyn.continue_1d", {
          {"model", st.model_name}, {"params", build_active_params()},
          {"param_name", st.param1}, {"p_min", st.p1_min}, {"p_max", st.p1_max},
          {"state_var", st.state_var}, {"continue_lc", st.continue_lc}});
      st.initialized = true;
    }
  } else {
    char p1b[64], p2b[64];
    std::snprintf(p1b, sizeof(p1b), "%s", st.param1.c_str());
    std::snprintf(p2b, sizeof(p2b), "%s", st.param2.c_str());
    ImGui::SetNextItemWidth(110);
    if (ImGui::InputText("Param1", p1b, sizeof(p1b))) st.param1 = p1b;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(110);
    if (ImGui::InputText("Param2", p2b, sizeof(p2b))) st.param2 = p2b;
    ImGui::SameLine();
    if (ImGui::Button("Continue 2D") || trigger) {
      st.last_tool = wb.invoke_tool("dyn.continue_codim2", {
          {"model", st.model_name}, {"params", build_active_params()},
          {"param1", st.param1}, {"param2", st.param2},
          {"p1_min", st.p1_min}, {"p1_max", st.p1_max},
          {"p2_min", st.p2_min}, {"p2_max", st.p2_max}});
      st.initialized = true;
    }
  }

  if (st.last_tool.ok && !st.last_tool.scenes.empty()) {
    ImGui::TextColored(ImVec4(0.35f, 0.9f, 0.65f, 1.0f), "%s (%.1f ms)",
                       st.last_tool.summary.c_str(), st.last_tool.elapsed_ms);
    render_plot2d_scene("wb_scene", st.last_tool.scenes[0], 380.0f,
                        st.dyn_mode == 0
                            ? std::function<void(double, double)>([&](double x, double y) {
                                st.orbit_seeds.push_back({x, y});
                                st.initialized = false;
                              })
                            : nullptr);
  } else if (!st.last_tool.error.empty()) {
    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "Error: %s", st.last_tool.error.c_str());
  }

  ImGui::PopID();
}

}  // namespace viz
}  // namespace tvb_gui
