// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "workspaces.hpp"

#include <imgui.h>

#include <algorithm>

#include "../analyzers/native_analyzers.hpp"
#include "../ui/theme.hpp"
#include "../viz/plots_2d.hpp"

namespace tvb_gui {
namespace workspaces {

void render_analyze_workspace(app::AppContext& ctx) {
  static std::string ts_gid, conn_gid;
  static int fcd_win = 20, fcd_step = 4, max_lag = 20, slice_idx = 0;
  const auto& pal = ui::active_palette();

  if (ImGui::Begin("NATIVE ANALYZERS [Analyze]")) {
    ui::draw_section_banner("ANALYZE", "Pure C++17 Functional, Spectral, Wavelet & Graph Analyzers");

    if (ctx.active_ts && ts_gid.empty()) ts_gid = ctx.active_ts->gid.str();
    if (ctx.active_conn && conn_gid.empty()) conn_gid = ctx.active_conn->gid.str();

    if (ctx.accept_gid_slot("Input TimeSeries", {"TimeSeries"}, ts_gid)) {
      if (auto ts = ctx.dao->load_timeseries(ts_gid)) ctx.active_ts = *ts;
    }
    if (ctx.accept_gid_slot("Input Connectivity", {"Connectivity"}, conn_gid)) {
      if (auto c = ctx.dao->load_connectivity(conn_gid)) ctx.active_conn = *c;
    }

    auto store_result = [&](MatrixAnalysisData res, const std::vector<std::string>& inputs) {
      const int64_t op_id = ctx.dao->register_operation(ctx.active_project.id, res.analysis_kind, "4-FINISHED", inputs);
      std::string err;
      if (ctx.dao->store_matrix_analysis(ctx.active_project.id, res, op_id, inputs, &err)) {
        ctx.active_analysis = std::move(res);
        ctx.refresh_project_state();
        ctx.select_and_load_gid(ctx.active_analysis->gid.str());
        ctx.toast("Saved analysis: " + ctx.active_analysis->title);
      } else {
        ctx.toast("Analyzer store failed: " + err);
      }
    };

    if (ctx.active_ts) {
      const auto& ts = *ctx.active_ts;
      const std::vector<std::string> in = {ts.gid.str()};
      if (ImGui::Button("PEARSON FC")) store_result(analyzers::compute_pearson_fc(ts), in);
      ImGui::SameLine();
      if (ImGui::Button("FCD")) store_result(analyzers::compute_fcd(ts, fcd_win, fcd_step), in);
      ImGui::SameLine();
      if (ImGui::Button("CROSS-CORR")) store_result(analyzers::compute_cross_correlation(ts, max_lag), in);
      ImGui::SameLine();
      if (ImGui::Button("WELCH PSD")) store_result(analyzers::compute_fourier_spectrum(ts), in);
      ImGui::SameLine();
      if (ImGui::Button("COHERENCE")) store_result(analyzers::compute_coherence_spectrum(ts), in);
      ImGui::SameLine();
      if (ImGui::Button("MORLET WAVELET")) store_result(analyzers::compute_wavelet_scalogram(ts), in);
      ImGui::SameLine();
      if (ImGui::Button("PCA")) store_result(analyzers::compute_pca(ts), in);
    }

    if (ctx.active_conn) {
      if (ctx.active_ts) ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.25f));
      if (ImGui::Button("BCT GRAPH METRICS (Connectivity)")) {
        store_result(analyzers::compute_graph_metrics(*ctx.active_conn), {ctx.active_conn->gid.str()});
      }
      ImGui::PopStyleColor();
    }

    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("FCD Win", &fcd_win);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("FCD Step", &fcd_step);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("Max Lag", &max_lag);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(90.0f); ImGui::InputInt("Slice/MetricIdx", &slice_idx);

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
