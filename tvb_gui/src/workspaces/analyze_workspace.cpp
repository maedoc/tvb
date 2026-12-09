// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <functional>

#include "../analyzers/native_analyzers.hpp"
#include "../ui/theme.hpp"
#include "../viz/plots_2d.hpp"

namespace tvb_gui {
namespace workspaces {

void render_analyze_workspace(app::AppContext& ctx) {
  static int fcd_win = 20, fcd_step = 4, max_lag = 20, slice_idx = 0;
  const auto& pal = ui::active_palette();

  if (ImGui::Begin("NATIVE ANALYZERS [Analyze]")) {
    ui::draw_section_banner("ANALYZE", "Pure C++17 Functional, Spectral, Wavelet & Graph Analyzers");

    std::string ts_gid = ctx.active_ts ? ctx.active_ts->gid.str() : "";
    std::string conn_gid = ctx.active_conn ? ctx.active_conn->gid.str() : "";

    if (ctx.accept_gid_slot("Input TimeSeries", {"TimeSeries"}, ts_gid)) {
      if (ts_gid.empty()) ctx.active_ts.reset();
      else if (auto ts = ctx.dao->load_timeseries(ts_gid)) ctx.active_ts = *ts;
    }
    if (ctx.accept_gid_slot("Input Connectivity", {"Connectivity"}, conn_gid)) {
      if (conn_gid.empty()) ctx.active_conn.reset();
      else if (auto c = ctx.dao->load_connectivity(conn_gid)) ctx.active_conn = *c;
    }

    auto launch_analyzer_job = [&](const std::string& label,
                                   const std::vector<std::string>& inputs,
                                   std::function<MatrixAnalysisData()> compute_fn) {
      dao::ProjectDao* dao_ptr = ctx.dao.get();
      const int64_t pid = ctx.active_project.id;
      ctx.jobs.launch_generic_task(
          app::JobKind::Analyzer, "Running " + label + "...",
          [dao_ptr, pid, label, inputs, compute_fn = std::move(compute_fn)](
              const std::atomic<bool>& cancel) -> app::JobCompletionEvent {
            app::JobCompletionEvent ev;
            ev.kind = app::JobKind::Analyzer;
            ev.title = label;
            if (cancel.load()) {
              ev.cancelled = true;
              ev.message = "Analyzer cancelled.";
              return ev;
            }
            MatrixAnalysisData res = compute_fn();
            if (cancel.load()) {
              ev.cancelled = true;
              ev.message = "Analyzer cancelled.";
              return ev;
            }
            const int64_t op_id = dao_ptr->register_operation(pid, res.analysis_kind, "4-FINISHED", inputs);
            std::string err;
            if (dao_ptr->store_matrix_analysis(pid, res, op_id, inputs, &err)) {
              ev.success = true;
              ev.created_gids.push_back(res.gid.str());
              ev.created_types.push_back(res.type_name());
              ev.message = "Saved analysis: " + res.title;
            } else {
              ev.success = false;
              ev.message = err.empty() ? "Analyzer store failed." : ("Analyzer store failed: " + err);
            }
            return ev;
          },
          1.0, "Analyze: " + label, pid);
    };

    const int eff_fcd_win = std::max(2, fcd_win);
    const int eff_fcd_step = std::max(1, fcd_step);
    const int eff_max_lag = std::max(1, max_lag);

    if (ctx.active_ts) {
      const std::string active_ts_gid = ctx.active_ts->gid.str();
      const std::vector<std::string> in = {active_ts_gid};
      if (ImGui::Button("PEARSON FC")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("Pearson FC", in, [ts_copy = std::move(ts_copy)]() {
          return analyzers::compute_pearson_fc(ts_copy);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("FCD")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("FCD", in, [ts_copy = std::move(ts_copy), eff_fcd_win, eff_fcd_step]() {
          return analyzers::compute_fcd(ts_copy, eff_fcd_win, eff_fcd_step);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("CROSS-CORR")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("Cross-Correlation", in, [ts_copy = std::move(ts_copy), eff_max_lag]() {
          return analyzers::compute_cross_correlation(ts_copy, eff_max_lag);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("WELCH PSD")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("Welch PSD", in, [ts_copy = std::move(ts_copy)]() {
          return analyzers::compute_fourier_spectrum(ts_copy);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("COHERENCE")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("Coherence", in, [ts_copy = std::move(ts_copy)]() {
          return analyzers::compute_coherence_spectrum(ts_copy);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("MORLET WAVELET")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("Morlet Wavelet", in, [ts_copy = std::move(ts_copy)]() {
          return analyzers::compute_wavelet_scalogram(ts_copy);
        });
      }
      ImGui::SameLine();
      if (ImGui::Button("PCA")) {
        TimeSeriesData ts_copy = *ctx.active_ts;
        launch_analyzer_job("PCA", in, [ts_copy = std::move(ts_copy)]() {
          return analyzers::compute_pca(ts_copy);
        });
      }
    }

    if (ctx.active_conn) {
      if (ctx.active_ts) ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.25f));
      if (ImGui::Button("BCT GRAPH METRICS (Connectivity)")) {
        const ConnectivityData conn_copy = *ctx.active_conn;
        launch_analyzer_job("BCT Graph Metrics", {conn_copy.gid.str()},
                            [conn_copy]() { return analyzers::compute_graph_metrics(conn_copy); });
      }
      ImGui::PopStyleColor();
    }

    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("FCD Win", &fcd_win);
    fcd_win = std::max(2, fcd_win);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("FCD Step", &fcd_step);
    fcd_step = std::max(1, fcd_step);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("Max Lag", &max_lag);
    max_lag = std::max(1, max_lag);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("Slice/MetricIdx", &slice_idx);
    slice_idx = std::max(0, slice_idx);

    ImGui::Spacing();
    ui::draw_section_banner("COHORT BATCH", "Run Selected Analyzer Across Marked/Subject/Project TimeSeries + Group Mean");
    static int batch_an_idx = 0;
    const char* an_names[7] = {
        "Pearson FC", "FCD", "Cross-Correlation", "Welch PSD", "Coherence", "Morlet Wavelet", "PCA"};
    const auto cohort_ts = ctx.resolve_cohort_timeseries_gids();
    ImGui::SetNextItemWidth(175.0f);
    ImGui::Combo("Batch Analyzer", &batch_an_idx, an_names, 7);
    ImGui::SameLine();
    char bbtn[96];
    std::snprintf(bbtn, sizeof(bbtn), "BATCH RUN ON COHORT (%zu TS) + GROUP MEAN", cohort_ts.size());
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.28f));
    if (ImGui::Button(bbtn) && !cohort_ts.empty()) {
      ctx.jobs.launch_cohort_analyzer(
          *ctx.dao, ctx.active_project.id, cohort_ts, batch_an_idx, fcd_win, fcd_step, max_lag);
    }
    ImGui::PopStyleColor();
    ImGui::Separator();

    if (ctx.active_analysis) {
      viz::render_matrix_analysis_viewer("analyze_result", *ctx.active_analysis, std::max(0, slice_idx));
    } else {
      ImGui::TextDisabled("Drop a TimeSeries or Connectivity and click any analyzer button above.");
    }
  }
  ImGui::End();
}

}  // namespace workspaces
}  // namespace tvb_gui
