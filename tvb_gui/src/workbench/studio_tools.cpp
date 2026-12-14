#include "studio_tools.hpp"

#include "../analyzers/native_analyzers.hpp"
#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"
#include "../io/data_downloader.hpp"
#include "../io/importers.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tvb::workbench {
namespace {

using Clock = std::chrono::steady_clock;

void require_dao(const WorkbenchContext& ctx, const char* tool_id) {
  if (!ctx.dao || ctx.project_id <= 0) {
    throw std::runtime_error(std::string(tool_id) +
                             ": requires a ProjectDAO-bound WorkbenchSession");
  }
}

std::string resolve_gid_optional(tvb_gui::dao::ProjectDao& dao, int64_t project_id,
                                 const std::string& explicit_gid,
                                 const std::string& type_filter) {
  if (!explicit_gid.empty()) return explicit_gid;
  const auto recs = dao.list_datatypes(project_id);
  for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
    if (datatype_matches_filter(it->type, type_filter)) {
      return it->gid;
    }
  }
  return {};
}

std::string resolve_gid_or_latest(tvb_gui::dao::ProjectDao& dao, int64_t project_id,
                                  const std::string& explicit_gid,
                                  const std::string& type_filter) {
  std::string gid = resolve_gid_optional(dao, project_id, explicit_gid, type_filter);
  if (!gid.empty()) return gid;
  throw std::runtime_error("No datatype matching '" + type_filter +
                           "' found in active project (create a Synthetic Brain Kit first)");
}

// Run a local JobManager job synchronously while honoring an external cancel flag
tvb_gui::app::JobCompletionEvent wait_local_job(tvb_gui::app::JobManager& local_jm,
                                                const std::atomic<bool>* cancel_flag) {
  if (cancel_flag) {
    while (local_jm.is_busy()) {
      if (cancel_flag->load(std::memory_order_relaxed)) {
        local_jm.cancel_all();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  local_jm.wait();
  auto evs = local_jm.poll_completed();
  if (evs.empty()) {
    tvb_gui::app::JobCompletionEvent ev;
    ev.success = false;
    ev.message = "Job produced no completion event";
    return ev;
  }
  return evs.back();
}

// Build a clean multi-channel waveform Plot2DScene from TimeSeriesData
Plot2DScene make_timeseries_scene(const tvb_gui::TimeSeriesData& ts, int max_channels = 6) {
  Plot2DScene sc;
  sc.id = "timeseries";
  sc.title = ts.title.empty() ? "Simulated Time Series" : ts.title;
  sc.x_label = "Time (ms)";
  sc.y_label = "Amplitude";

  const int64_t T = ts.shape.size() >= 1 ? ts.shape[0] : 0;
  const int64_t V = ts.shape.size() >= 2 ? std::max<int64_t>(1, ts.shape[1]) : 1;
  const int64_t S = ts.shape.size() >= 3 ? std::max<int64_t>(1, ts.shape[2]) : 1;
  const int64_t M = ts.shape.size() >= 4 ? std::max<int64_t>(1, ts.shape[3]) : 1;
  if (T <= 0 || S <= 0 || ts.data.empty()) return sc;

  const int stride = static_cast<int>(std::max<int64_t>(1, T / 400));
  const int n_ch = static_cast<int>(std::min<int64_t>(S, max_channels));
  static constexpr uint32_t kCols[6] = {
      0x38BDF8FFu, 0x22C55EFFu, 0xF59E0BFFu, 0xC084FCFFu, 0xFB7185FFu, 0x2DD4BFFFu};

  double ymin = std::numeric_limits<double>::infinity();
  double ymax = -std::numeric_limits<double>::infinity();
  for (int c = 0; c < n_ch; ++c) {
    PlotPolyline pl;
    pl.label = (static_cast<size_t>(c) < ts.space_labels.size())
                   ? ts.space_labels[c]
                   : ("Ch " + std::to_string(c));
    pl.color_rgba = kCols[c % 6];
    pl.width = 1.6f;
    for (int64_t t = 0; t < T; t += stride) {
      const size_t idx = static_cast<size_t>(((t * V + 0) * S + c) * M + 0);
      if (idx >= ts.data.size()) break;
      const double yv = static_cast<double>(ts.data[idx]);
      if (!std::isfinite(yv)) continue;
      pl.xs.push_back(t * ts.sample_period);
      pl.ys.push_back(yv);
      ymin = std::min(ymin, yv);
      ymax = std::max(ymax, yv);
    }
    if (pl.xs.size() >= 2u) sc.polylines.push_back(std::move(pl));
  }

  sc.x_min = 0.0;
  sc.x_max = std::max(1.0, (T - 1) * ts.sample_period);
  if (!std::isfinite(ymin) || ymax <= ymin) {
    sc.y_min = -1.0;
    sc.y_max = 1.0;
  } else {
    const double pad = 0.08 * (ymax - ymin);
    sc.y_min = ymin - pad;
    sc.y_max = ymax + pad;
  }
  return sc;
}

Plot2DScene make_heatmap_scene(const std::string& id, const std::string& title,
                               const std::string& x_lbl, const std::string& y_lbl,
                               int rows, int cols, const std::vector<double>& vals,
                               bool diverging,
                               double x_min = 0.0, double x_max = 0.0,
                               double y_min = 0.0, double y_max = 0.0) {
  Plot2DScene sc;
  sc.id = id;
  sc.title = title;
  sc.x_label = x_lbl;
  sc.y_label = y_lbl;
  sc.x_min = x_min;
  sc.x_max = (x_max > x_min) ? x_max : static_cast<double>(std::max(1, cols));
  sc.y_min = y_min;
  sc.y_max = (y_max > y_min) ? y_max : static_cast<double>(std::max(1, rows));
  sc.has_heatmap = true;
  sc.heatmap.rows = rows;
  sc.heatmap.cols = cols;
  sc.heatmap.values = vals;
  sc.heatmap.diverging = diverging;

  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  for (double v : vals) {
    if (std::isfinite(v)) {
      vmin = std::min(vmin, v);
      vmax = std::max(vmax, v);
    }
  }
  if (!std::isfinite(vmin) || vmax <= vmin) {
    vmin = diverging ? -1.0 : 0.0;
    vmax = 1.0;
  } else if (diverging) {
    const double m = std::max(std::fabs(vmin), std::fabs(vmax));
    vmin = -m;
    vmax = m;
  }
  sc.heatmap.vmin = vmin;
  sc.heatmap.vmax = vmax;
  return sc;
}

std::vector<std::string> builtin_model_names() {
  std::vector<std::string> names;
  const auto& cat = tvb_gui::builtin_model_catalog();
  names.reserve(cat.size());
  // Put widely used models first for convenient chip cycling, followed by remaining catalog entries
  const std::vector<std::string> preferred = {
      "Generic2dOscillator", "MontbrioPazoRoxin", "ReducedWongWang",
      "Kuramoto", "SupHopf", "WilsonCowan", "Epileptor"};
  for (const auto& p : preferred) {
    for (const auto& e : cat) {
      if (e.name == p) {
        names.push_back(e.name);
        break;
      }
    }
  }
  for (const auto& e : cat) {
    if (std::find(names.begin(), names.end(), e.name) == names.end()) {
      names.push_back(e.name);
    }
  }
  return names;
}

bool make_matrix_analysis_scene(const std::string& kind,
                                const tvb_gui::MatrixAnalysisData& mat,
                                Plot2DScene& out_scene,
                                const std::string& id_prefix = "analyzer_") {
  if (kind == "fourier" && mat.shape.size() == 2u && !mat.frequencies.empty()) {
    const int n_ch = static_cast<int>(mat.shape[0]);
    const int n_f = static_cast<int>(mat.shape[1]);
    std::vector<double> mean_psd(static_cast<size_t>(n_f), 0.0);
    for (int c = 0; c < n_ch; ++c) {
      for (int f = 0; f < n_f; ++f) {
        const size_t idx = static_cast<size_t>(c) * n_f + f;
        if (idx < mat.array_data.size() && std::isfinite(mat.array_data[idx])) {
          mean_psd[f] += mat.array_data[idx] / std::max(1, n_ch);
        }
      }
    }
    Plot2DScene sc;
    sc.id = id_prefix + "fourier";
    sc.title = mat.title.empty() ? "Mean Welch Power Spectral Density" : mat.title;
    sc.x_label = "Frequency (Hz)";
    sc.y_label = "Power";
    sc.x_min = mat.frequencies.front();
    sc.x_max = mat.frequencies.back();
    double ymax = 1e-6;
    for (double v : mean_psd) ymax = std::max(ymax, v);
    sc.y_min = 0.0;
    sc.y_max = ymax * 1.1;
    sc.polylines.push_back({"Mean PSD", mat.frequencies, mean_psd, 0x38BDF8FFu, false, 2.0f});
    out_scene = std::move(sc);
    return true;
  }
  if (kind == "pca" && !mat.time_axis.empty()) {
    Plot2DScene sc;
    sc.id = id_prefix + "pca";
    sc.title = mat.title.empty() ? "PCA Explained Variance Scree" : mat.title;
    sc.x_label = "Component";
    sc.y_label = "Variance Ratio";
    std::vector<double> xs(mat.time_axis.size());
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = static_cast<double>(i + 1);
    sc.x_min = 1.0;
    sc.x_max = std::max(2.0, static_cast<double>(xs.size()));
    sc.y_min = 0.0;
    sc.y_max = 1.05;
    sc.polylines.push_back({"Explained Var", xs, mat.time_axis, 0x22C55EFFu, false, 2.2f});
    out_scene = std::move(sc);
    return true;
  }
  if (kind == "mse" && mat.shape.size() == 2u && !mat.frequencies.empty()) {
    const int n_ch = static_cast<int>(mat.shape[0]);
    const int n_sc = static_cast<int>(mat.shape[1]);
    std::vector<double> mean_ent(static_cast<size_t>(n_sc), 0.0);
    for (int c = 0; c < n_ch; ++c) {
      for (int s = 0; s < n_sc; ++s) {
        const size_t idx = static_cast<size_t>(c) * n_sc + s;
        if (idx < mat.array_data.size() && std::isfinite(mat.array_data[idx])) {
          mean_ent[s] += mat.array_data[idx] / std::max(1, n_ch);
        }
      }
    }
    Plot2DScene sc;
    sc.id = id_prefix + "mse";
    sc.title = mat.title.empty() ? "Multiscale Sample Entropy (Mean)" : mat.title;
    sc.x_label = "Scale Factor";
    sc.y_label = "Sample Entropy";
    sc.x_min = mat.frequencies.front();
    sc.x_max = mat.frequencies.back();
    double ymax = 0.5;
    for (double v : mean_ent) ymax = std::max(ymax, v);
    sc.y_min = 0.0;
    sc.y_max = ymax * 1.15;
    sc.polylines.push_back({"Mean MSE", mat.frequencies, mean_ent, 0xF59E0BFFu, false, 2.2f});
    out_scene = std::move(sc);
    return true;
  }
  if (mat.shape.size() >= 2u) {
    const int r = static_cast<int>(mat.shape[mat.shape.size() - 2]);
    const int c = static_cast<int>(mat.shape[mat.shape.size() - 1]);
    if (r <= 0 || c <= 0) return false;
    std::vector<double> slice(static_cast<size_t>(r * c), 0.0);
    if (mat.array_data.size() >= slice.size()) {
      std::copy(mat.array_data.begin(), mat.array_data.begin() + slice.size(), slice.begin());
    }
    const bool div = (kind == "fc" || kind == "fcd" || kind == "xcorr");
    out_scene = make_heatmap_scene(
        id_prefix + kind, mat.title.empty() ? ("Analyzer: " + kind) : mat.title,
        "Col", "Row", r, c, slice, div);
    return true;
  }
  return false;
}

}  // namespace

// ===========================================================================
// 1. DATA & PROJECT TOOLS
// ===========================================================================

ToolSpec spec_data_list() {
  ToolSpec s;
  s.id = "data.list_datatypes";
  s.title = "List Project Datatypes";
  s.category = "data";
  s.description = "List all stored datatypes in the active TVB project with GIDs, types, and summaries.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"type_filter", "Type Filter", ParamKind::Enum, "Optional datatype filter", "", 0, 0, false,
       {"", "Connectivity", "Surface", "TimeSeries", "MosaicConfig", "PseSweepGroup",
        "SimulationBank", "AmortizedPosterior", "MatrixAnalysis"}, ""},
  };
  return s;
}

ToolResult run_data_list(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.list_datatypes";
  try {
    require_dao(ctx, "data.list_datatypes");
    const std::string filt = req.value("type_filter", std::string());
    const auto recs = ctx.dao->list_datatypes(ctx.project_id, filt);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& r : recs) {
      arr.push_back({
          {"gid", r.gid},
          {"type", r.type},
          {"title", r.title},
          {"summary", r.shape_summary},
          {"subject", r.subject},
      });
    }
    res.ok = true;
    res.summary = std::to_string(recs.size()) + " datatype(s)" +
                  (filt.empty() ? "" : (" of type " + filt));
    res.payload = {{"count", recs.size()}, {"records", std::move(arr)}};
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_data_create_kit() {
  ToolSpec s;
  s.id = "data.create_synthetic_kit";
  s.title = "Create Synthetic Brain Kit";
  s.category = "data";
  s.description =
      "Generate a self-contained Connectivity, cortical Surface, RegionMapping, "
      "EEG Sensors, Tracts, and default MosaicConfig inside the active project.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"n_regions", "Regions", ParamKind::Int, "Number of brain regions", 16, 4, 96, true, {}, ""},
      {"sim_length_ms", "Default Sim Length (ms)", ParamKind::Float, "Default Mosaic simulation length", 200.0, 20.0, 10000.0, true, {}, ""},
  };
  return s;
}

ToolResult run_data_create_kit(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.create_synthetic_kit";
  try {
    require_dao(ctx, "data.create_synthetic_kit");
    const int n_reg = std::clamp(req.value("n_regions", 16), 4, 128);
    const double sim_ms = std::clamp(req.value("sim_length_ms", 200.0), 10.0, 60000.0);

    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(n_reg, 0.22);
    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(12, 24, 65.0);
    tvb_gui::RegionMappingData rm;
    rm.title = "SyntheticRegionMapping";
    rm.array_data.resize(static_cast<size_t>(surf.number_of_vertices));
    for (int64_t v = 0; v < surf.number_of_vertices; ++v) {
      rm.array_data[static_cast<size_t>(v)] = static_cast<int32_t>(v % n_reg);
    }
    auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
    mosaic.simulation_length_ms = sim_ms;

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "WorkbenchSyntheticKit", "4-FINISHED");
    std::string err;
    if (!ctx.dao->store_connectivity(ctx.project_id, conn, op, {}, &err) ||
        !ctx.dao->store_surface(ctx.project_id, surf, op, {}, &err) ||
        !ctx.dao->store_region_mapping(ctx.project_id, rm, op, {conn.gid.str(), surf.gid.str()}, &err) ||
        !ctx.dao->store_mosaic(ctx.project_id, mosaic, &conn, op, {conn.gid.str()}, &err)) {
      throw std::runtime_error("Failed storing synthetic kit: " + err);
    }

    res.ok = true;
    res.created_gids = {conn.gid.str(), surf.gid.str(), rm.gid.str(), mosaic.gid.str()};
    res.created_types = {"Connectivity", "Surface", "RegionMapping", "MosaicConfig"};
    res.summary = "Created " + std::to_string(n_reg) + "-region Synthetic Brain Kit";
    res.payload = {
        {"conn_gid", conn.gid.str()},
        {"surf_gid", surf.gid.str()},
        {"rm_gid", rm.gid.str()},
        {"mosaic_gid", mosaic.gid.str()},
    };
    res.scenes.push_back(make_heatmap_scene(
        "kit_weights", "Synthetic Connectivity Weights (" + std::to_string(n_reg) + "x" + std::to_string(n_reg) + ")",
        "Source", "Target", n_reg, n_reg, conn.weights, false));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_data_import_file() {
  ToolSpec s;
  s.id = "data.import_file";
  s.title = "Import File into Project";
  s.category = "data";
  s.description = "Auto-import .zip, .csv, .obj, .npy, .txt, .nii/.nii.gz, or .h5 files into the active project.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"path", "File Path", ParamKind::String, "Absolute path to file to import", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_data_import_file(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.import_file";
  try {
    require_dao(ctx, "data.import_file");
    const std::string path = req.value("path", std::string());
    if (path.empty()) throw std::invalid_argument("data.import_file: 'path' is required");
    auto ir = tvb_gui::io::import_file_auto(*ctx.dao, ctx.project_id, path);
    if (!ir.ok) throw std::runtime_error(ir.message);
    res.ok = true;
    res.created_gids = ir.imported_gids;
    res.created_types = ir.imported_types;
    res.summary = "Imported " + std::to_string(ir.imported_gids.size()) + " datatype(s) from " + path;
    res.payload = {{"gids", ir.imported_gids}, {"types", ir.imported_types}};
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_data_lesion_connectivity() {
  ToolSpec s;
  s.id = "data.lesion_connectivity";
  s.title = "Lesion / Normalize Connectivity";
  s.category = "data";
  s.description = "Create a branched copy of a Connectivity with optional global weight scaling, normalization, or lesioned node index.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Source Connectivity (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"scale", "Weight Scale", ParamKind::Float, "Multiplicative weight scale", 1.0, 0.0, 5.0, true, {}, ""},
      {"lesion_node", "Lesion Region (-1=none)", ParamKind::Int, "Zero all edges incident to region index", -1, -1, 512, true, {}, ""},
      {"normalize", "Normalize Mode", ParamKind::Enum, "Weight normalization", "none", 0, 0, false, {"none", "tract", "region"}, ""},
  };
  return s;
}

ToolResult run_data_lesion_connectivity(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.lesion_connectivity";
  try {
    require_dao(ctx, "data.lesion_connectivity");
    const std::string gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + gid);
    auto conn = *conn_opt;
    const int N = static_cast<int>(conn.number_of_regions);
    const double scale = req.value("scale", 1.0);
    const int lesion_node = req.value("lesion_node", -1);
    const std::string norm = req.value("normalize", std::string("none"));

    for (double& w : conn.weights) w *= scale;
    if (lesion_node >= 0 && lesion_node < N) {
      for (int i = 0; i < N; ++i) {
        conn.weights[static_cast<size_t>(lesion_node) * N + i] = 0.0;
        conn.weights[static_cast<size_t>(i) * N + lesion_node] = 0.0;
      }
    }
    if (norm == "tract") {
      double max_w = 0.0;
      for (double w : conn.weights) max_w = std::max(max_w, std::fabs(w));
      if (max_w > 1e-12) for (double& w : conn.weights) w /= max_w;
    } else if (norm == "region") {
      for (int r = 0; r < N; ++r) {
        double rs = 0.0;
        for (int c = 0; c < N; ++c) rs += std::fabs(conn.weights[static_cast<size_t>(r) * N + c]);
        if (rs > 1e-12) {
          for (int c = 0; c < N; ++c) conn.weights[static_cast<size_t>(r) * N + c] /= rs;
        }
      }
    }

    conn.parent_connectivity = gid;
    conn.gid = tvb_gui::Uuid::generate();
    conn.title = conn.title + (lesion_node >= 0 ? ("_lesion" + std::to_string(lesion_node)) : "_branched");
    conn.configure();

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "LesionConnectivity", "4-FINISHED", {gid});
    std::string err;
    if (!ctx.dao->store_connectivity(ctx.project_id, conn, op, {gid}, &err)) {
      throw std::runtime_error(err);
    }
    res.ok = true;
    res.created_gids = {conn.gid.str()};
    res.created_types = {"Connectivity"};
    res.summary = "Saved branched Connectivity '" + conn.title + "'";
    res.payload = {{"conn_gid", conn.gid.str()}, {"parent_gid", gid}, {"n_regions", N}};
    res.scenes.push_back(make_heatmap_scene(
        "lesioned_conn", conn.title, "Source", "Target", N, N, conn.weights, false));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_data_generate_cohort() {
  ToolSpec s;
  s.id = "data.generate_cohort";
  s.title = "Generate Synthetic Cohort";
  s.category = "data";
  s.description =
      "Generate N synthetic subjects (Connectivity + Mosaic + simulated TimeSeries) "
      "with staggered coupling inside the active project.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"n_subjects", "Subjects", ParamKind::Int, "Number of synthetic subjects", 4, 2, 12, true, {}, ""},
      {"tag", "Cohort Tag", ParamKind::String, "User tag assigned to cohort records", "STUDY", 0, 0, false, {}, ""},
      {"length_ms", "Sim Length (ms)", ParamKind::Float, "Per-subject simulation duration", 80.0, 20.0, 500.0, true, {}, ""},
  };
  return s;
}

ToolResult run_data_generate_cohort(const WorkbenchContext& ctx, const nlohmann::json& req,
                                    const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.generate_cohort";
  try {
    require_dao(ctx, "data.generate_cohort");
    const int n_subj = std::clamp(req.value("n_subjects", 4), 2, 12);
    const std::string tag = req.value("tag", std::string("STUDY"));
    const double len_ms = std::clamp(req.value("length_ms", 80.0), 20.0, 500.0);

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_synthetic_cohort_generation(*ctx.dao, ctx.project_id, n_subj, tag, len_ms)) {
      throw std::runtime_error("Failed to launch synthetic cohort generation");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success) {
      throw std::runtime_error(ev.message.empty() ? "Cohort generation failed" : ev.message);
    }

    std::vector<std::string> conn_gids, mosaic_gids, ts_gids;
    for (size_t i = 0; i < ev.created_gids.size(); ++i) {
      const std::string ty = (i < ev.created_types.size()) ? ev.created_types[i] : "";
      if (datatype_matches_filter(ty, "Connectivity")) conn_gids.push_back(ev.created_gids[i]);
      else if (datatype_matches_filter(ty, "MosaicNetwork")) mosaic_gids.push_back(ev.created_gids[i]);
      else if (datatype_matches_filter(ty, "TimeSeries")) ts_gids.push_back(ev.created_gids[i]);
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty()
                      ? ("Generated " + std::to_string(n_subj) + "-subject cohort [" + tag + "]")
                      : ev.message;
    res.payload = {
        {"n_subjects", n_subj},
        {"tag", tag},
        {"length_ms", len_ms},
        {"conn_gids", conn_gids},
        {"mosaic_gids", mosaic_gids},
        {"ts_gids", ts_gids},
        {"gids", ev.created_gids},
        {"types", ev.created_types},
    };
    if (!ts_gids.empty()) {
      if (auto ts = ctx.dao->load_timeseries(ts_gids.front())) {
        res.scenes.push_back(make_timeseries_scene(*ts));
      }
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_data_download_starter_pack() {
  ToolSpec s;
  s.id = "data.download_starter_pack";
  s.title = "Download TVB Starter Pack";
  s.category = "data";
  s.description =
      "Download and import TVB's standard starter datasets (connectivity_76, cortex_16384, "
      "regionMapping_16k_76, eeg_brainstorm_65, and EEG projection matrix) into the active project.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {};
  return s;
}

ToolResult run_data_download_starter_pack(const WorkbenchContext& ctx, const nlohmann::json& /*req*/,
                                          const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.download_starter_pack";
  try {
    require_dao(ctx, "data.download_starter_pack");
    std::vector<std::string> gids;
    std::string err;
    if (!tvb_gui::io::download_and_import_starter_pack(
            *ctx.dao, ctx.project_id, &gids, cancel_flag, nullptr, &err)) {
      throw std::runtime_error(err.empty() ? "Starter pack download failed" : err);
    }
    std::vector<std::string> types;
    types.reserve(gids.size());
    for (const auto& g : gids) {
      if (auto rec = ctx.dao->find_record(g)) types.push_back(rec->type);
      else types.push_back("Unknown");
    }
    res.ok = true;
    res.created_gids = gids;
    res.created_types = types;
    res.summary = "Downloaded & imported TVB Starter Pack (" + std::to_string(gids.size()) + " datatypes)";
    res.payload = {{"gids", gids}, {"types", types}};
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 2. SIMULATION & PARAMETER SWEEP TOOLS
// ===========================================================================

ToolSpec spec_mosaic_configure() {
  ToolSpec s;
  s.id = "mosaic.configure";
  s.title = "Configure Mosaic Network";
  s.category = "simulate";
  s.description =
      "Clone an existing MosaicNetwork (or create one from the active Connectivity), apply "
      "neural mass model, coupling, noise, and length overrides, and store in ProjectDAO.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Base Mosaic", ParamKind::DatatypeRef, "Base MosaicNetwork GID (empty = latest or build from Connectivity)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"model", "Neural Mass Model", ParamKind::Enum, "TVB neural mass model", "Generic2dOscillator", 0, 0, false, builtin_model_names(), ""},
      {"coupling", "Coupling (a)", ParamKind::Float, "Intra-network linear coupling strength", 0.15, 0.0, 2.0, true, {}, ""},
      {"noise", "Noise (nsig)", ParamKind::Float, "Additive Gaussian noise amplitude", 0.001, 0.0, 0.2, true, {}, ""},
      {"length_ms", "Sim Length (ms)", ParamKind::Float, "Simulation duration in milliseconds", 120.0, 20.0, 2000.0, true, {}, ""},
      {"title", "Title (optional)", ParamKind::String, "Custom Mosaic title", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_mosaic_configure(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.configure";
  try {
    require_dao(ctx, "mosaic.configure");
    const std::string model = req.value("model", std::string("Generic2dOscillator"));
    const double coupling = std::clamp(req.value("coupling", 0.15), 0.0, 2.0);
    const double noise = std::clamp(req.value("noise", 0.001), 0.0, 0.2);
    const double length_ms = std::clamp(req.value("length_ms", 120.0), 20.0, 2000.0);
    const std::string custom_title = req.value("title", std::string());

    std::string base_mos_gid = resolve_gid_optional(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    std::optional<tvb_gui::MosaicConfigData> base_mos;
    if (!base_mos_gid.empty()) {
      base_mos = ctx.dao->load_mosaic(base_mos_gid);
    }

    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && base_mos && !base_mos->connectivity_gid.is_null()) {
      conn_gid = base_mos->connectivity_gid.str();
    }
    conn_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    std::optional<tvb_gui::ConnectivityData> conn_opt;
    if (!conn_gid.empty()) {
      conn_opt = ctx.dao->load_connectivity(conn_gid);
    }

    tvb_gui::MosaicConfigData mos;
    std::vector<std::string> inputs;
    if (base_mos) {
      mos = *base_mos;
      inputs.push_back(base_mos_gid);
      if (conn_opt && mos.connectivity_gid.is_null()) mos.connectivity_gid = conn_opt->gid;
    } else if (conn_opt) {
      mos = tvb_gui::MosaicConfigData::make_default_for_connectivity(*conn_opt, model);
      inputs.push_back(conn_gid);
    } else {
      throw std::runtime_error(
          "mosaic.configure: requires an existing MosaicNetwork or Connectivity in the active project");
    }

    mos.gid = tvb_gui::Uuid::generate();
    mos.simulation_length_ms = length_ms;
    if (mos.subnets.empty() && conn_opt) {
      auto def = tvb_gui::MosaicConfigData::make_default_for_connectivity(*conn_opt, model);
      mos.subnets = std::move(def.subnets);
      if (mos.monitors.empty()) mos.monitors = std::move(def.monitors);
    }
    for (auto& sn : mos.subnets) {
      if (!model.empty() && sn.model_name != model) {
        sn.apply_model_defaults(model);
      }
      sn.intra_a = coupling;
      sn.noise_nsig = noise;
      if (noise > 0.0) {
        if (sn.integrator == tvb::ir::IntegratorKind::Heun)
          sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
        else if (sn.integrator == tvb::ir::IntegratorKind::Euler)
          sn.integrator = tvb::ir::IntegratorKind::EulerStochastic;
        else if (sn.integrator == tvb::ir::IntegratorKind::Identity)
          sn.integrator = tvb::ir::IntegratorKind::IdentityStochastic;
      }
    }

    if (!custom_title.empty()) {
      mos.title = custom_title;
    } else {
      char tbuf[128];
      std::snprintf(tbuf, sizeof(tbuf), "%s (G=%.3g, sig=%.3g, %.0fms)",
                    model.c_str(), coupling, noise, length_ms);
      mos.title = tbuf;
    }

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicConfigure", "4-FINISHED", inputs);
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, conn_opt ? &(*conn_opt) : nullptr, op, inputs, &err)) {
      throw std::runtime_error("Failed storing MosaicConfig: " + err);
    }

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    res.summary = "Configured Mosaic '" + mos.title + "'";
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"conn_gid", conn_gid},
        {"base_mosaic_gid", base_mos_gid},
        {"model", model},
        {"coupling", coupling},
        {"noise", noise},
        {"length_ms", length_ms},
        {"title", mos.title},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_sim_run_mosaic() {
  ToolSpec s;
  s.id = "sim.run_mosaic";
  s.title = "Run Mosaic Simulation";
  s.category = "simulate";
  s.description = "Run a native C++17 Brain-IR Mosaic simulation, store TimeSeries in ProjectDAO, and emit waveform scene.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config", ParamKind::DatatypeRef, "MosaicConfig GID (empty = latest)", "", 0, 0, false, {}, "MosaicConfig"},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"length_ms", "Length Override (ms, 0=keep)", ParamKind::Float, "Override simulation duration (ms)", 0.0, 0.0, 60000.0, true, {}, ""},
  };
  return s;
}

ToolResult run_sim_run_mosaic(const WorkbenchContext& ctx, const nlohmann::json& req,
                              const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sim.run_mosaic";
  try {
    require_dao(ctx, "sim.run_mosaic");
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicConfig");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicConfig " + mos_gid);
    auto mos = *mos_opt;
    const double len_ov = req.value("length_ms", 0.0);
    if (len_ov > 0.0) mos.simulation_length_ms = len_ov;

    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && !mos.connectivity_gid.is_null()) conn_gid = mos.connectivity_gid.str();
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_single_simulation(*ctx.dao, ctx.project_id, mos, *conn_opt,
                                           nullptr, nullptr, nullptr, nullptr, {mos_gid, conn_gid})) {
      throw std::runtime_error("Failed to launch single simulation");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success) throw std::runtime_error(ev.message.empty() ? "Simulation failed" : ev.message);

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? "Simulation completed" : ev.message;
    if (!ev.created_gids.empty()) {
      res.payload = {{"ts_gid", ev.created_gids[0]}, {"mosaic_gid", mos_gid}, {"conn_gid", conn_gid}};
      if (auto ts = ctx.dao->load_timeseries(ev.created_gids[0])) {
        res.scenes.push_back(make_timeseries_scene(*ts));
      }
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_explore_run_sweep() {
  ToolSpec s;
  s.id = "explore.run_sweep";
  s.title = "Run SIMD Parameter Sweep (PSE)";
  s.category = "explore";
  s.description = "Run a 2D multithreaded SIMD parameter sweep on the active Mosaic, store PseSweepGroup, and render metric heatmap.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config", ParamKind::DatatypeRef, "MosaicConfig GID (empty = latest)", "", 0, 0, false, {}, "MosaicConfig"},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"axis0_idx", "Axis 0 Param Index", ParamKind::Int, "Index into available_sweep_params()", 0, 0, 64, true, {}, ""},
      {"axis1_idx", "Axis 1 Param Index", ParamKind::Int, "Index into available_sweep_params()", 2, 0, 64, true, {}, ""},
      {"n_steps", "Grid Steps / Axis", ParamKind::Int, "Points per sweep axis", 4, 2, 32, true, {}, ""},
      {"metric_idx", "Display Metric Index", ParamKind::Int, "Metric index to render in heatmap", 0, 0, 12, true, {}, ""},
  };
  return s;
}

ToolResult run_explore_run_sweep(const WorkbenchContext& ctx, const nlohmann::json& req,
                                 const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "explore.run_sweep";
  try {
    require_dao(ctx, "explore.run_sweep");
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicConfig");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicConfig " + mos_gid);
    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && !mos_opt->connectivity_gid.is_null()) conn_gid = mos_opt->connectivity_gid.str();
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);

    const auto avail = mos_opt->available_sweep_params();
    if (avail.size() < 2u) throw std::runtime_error("Mosaic has fewer than 2 sweepable parameters");
    const size_t i0 = static_cast<size_t>(std::clamp(req.value("axis0_idx", 0), 0, static_cast<int>(avail.size() - 1)));
    size_t i1 = static_cast<size_t>(std::clamp(req.value("axis1_idx", 2), 0, static_cast<int>(avail.size() - 1)));
    if (i1 == i0) i1 = (i0 + 1u) % avail.size();
    const int n_steps = std::clamp(req.value("n_steps", 4), 2, 32);

    auto make_vals = [&](const tvb_gui::SweepTargetInfo& ti) {
      std::vector<double> vs(static_cast<size_t>(n_steps));
      const double lo = ti.domain.lo;
      const double hi = (ti.domain.hi > ti.domain.lo) ? ti.domain.hi : (ti.domain.lo + 1.0);
      for (int k = 0; k < n_steps; ++k) {
        vs[k] = lo + (hi - lo) * k / std::max(1, n_steps - 1);
      }
      return vs;
    };

    tvb_gui::app::SweepJobSpec sw;
    sw.mosaic = *mos_opt;
    if (req.contains("length_ms") && req["length_ms"].get<double>() > 0.0) {
      sw.mosaic.simulation_length_ms = req["length_ms"].get<double>();
    }
    sw.conn = *conn_opt;
    sw.axis_targets = {avail[i0], avail[i1]};
    sw.axes = {{avail[i0].key, make_vals(avail[i0])}, {avail[i1].key, make_vals(avail[i1])}};
    sw.inputs = {mos_gid, conn_gid};

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_parameter_sweep(*ctx.dao, ctx.project_id, std::move(sw))) {
      throw std::runtime_error("Failed to launch parameter sweep");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success) throw std::runtime_error(ev.message.empty() ? "Sweep failed" : ev.message);

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? "Parameter sweep completed" : ev.message;

    if (!ev.created_gids.empty()) {
      res.payload = {{"pse_gid", ev.created_gids[0]}, {"axis0", avail[i0].key}, {"axis1", avail[i1].key}};
      if (auto pse = ctx.dao->load_pse_group(ev.created_gids[0])) {
        if (pse->axes.size() >= 2u && !pse->metric_names.empty()) {
          const int nx = static_cast<int>(pse->axes[0].values.size());
          const int ny = static_cast<int>(pse->axes[1].values.size());
          const size_t M = pse->metric_names.size();
          const int mi = std::clamp(req.value("metric_idx", 0), 0, static_cast<int>(M - 1));
          std::vector<double> grid(static_cast<size_t>(nx * ny), 0.0);
          for (int p = 0; p < nx * ny && static_cast<size_t>(p) * M + mi < pse->metric_values.size(); ++p) {
            grid[static_cast<size_t>(p)] = pse->metric_values[static_cast<size_t>(p) * M + mi];
          }
          res.scenes.push_back(make_heatmap_scene(
              "pse_heatmap", "PSE " + pse->metric_names[mi] + " (" + pse->axes[0].name + " vs " + pse->axes[1].name + ")",
              pse->axes[1].name, pse->axes[0].name, nx, ny, grid, false,
              pse->axes[1].values.front(), pse->axes[1].values.back(),
              pse->axes[0].values.front(), pse->axes[0].values.back()));
        }
      }
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 3. SIMULATION-BASED INFERENCE (SBI) TOOLS
// ===========================================================================

ToolSpec spec_sbi_sample_bank() {
  ToolSpec s;
  s.id = "sbi.sample_bank";
  s.title = "SBI Stage 1: Sample Simulation Bank";
  s.category = "sbi";
  s.description = "Generate prior-predictive Monte Carlo (theta, x) simulation bank in C++17 and store in ProjectDAO.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config", ParamKind::DatatypeRef, "MosaicConfig GID (empty = latest)", "", 0, 0, false, {}, "MosaicConfig"},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"n_sims", "Simulations", ParamKind::Int, "Number of prior draws", 64, 16, 4096, true, {}, ""},
      {"burn_in_ms", "Burn-in (ms)", ParamKind::Float, "Transient discard window", 20.0, 0.0, 2000.0, true, {}, ""},
  };
  return s;
}

ToolResult run_sbi_sample_bank(const WorkbenchContext& ctx, const nlohmann::json& req,
                               const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sbi.sample_bank";
  try {
    require_dao(ctx, "sbi.sample_bank");
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicConfig");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicConfig " + mos_gid);
    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && !mos_opt->connectivity_gid.is_null()) conn_gid = mos_opt->connectivity_gid.str();
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);

    const auto avail = mos_opt->available_sweep_params();
    if (avail.size() < 2u) throw std::runtime_error("Mosaic has fewer than 2 sweepable parameters");
    const size_t i0 = static_cast<size_t>(std::clamp(req.value("param0_idx", 0), 0, static_cast<int>(avail.size() - 1)));
    size_t i1 = static_cast<size_t>(std::clamp(req.value("param1_idx", 2), 0, static_cast<int>(avail.size() - 1)));
    if (i1 == i0) i1 = (i0 + 1u) % avail.size();

    tvb_gui::app::MonteCarloJobSpec mc;
    mc.mosaic = *mos_opt;
    if (req.contains("length_ms") && req["length_ms"].get<double>() > 0.0) {
      mc.mosaic.simulation_length_ms = req["length_ms"].get<double>();
    }
    mc.conn = *conn_opt;
    mc.n_sims = std::clamp(req.value("n_sims", 64), 16, 8192);
    mc.burn_in_ms = req.value("burn_in_ms", 20.0);
    mc.prior.dims = {
        tvb::infer::PriorSpec1D::box_uniform(avail[i0].domain.lo, avail[i0].domain.hi, avail[i0].key),
        tvb::infer::PriorSpec1D::box_uniform(avail[i1].domain.lo, avail[i1].domain.hi, avail[i1].key),
    };
    mc.targets = {
        {avail[i0].target, avail[i0].target_idx, avail[i0].param_idx, avail[i0].node_idx, avail[i0].stim_idx},
        {avail[i1].target, avail[i1].target_idx, avail[i1].param_idx, avail[i1].node_idx, avail[i1].stim_idx},
    };
    mc.param_names = {avail[i0].key, avail[i1].key};
    mc.feature_names = {"mean", "std", "rms"};
    mc.inputs = {mos_gid, conn_gid};

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_monte_carlo_bank(*ctx.dao, ctx.project_id, std::move(mc))) {
      throw std::runtime_error("Failed to launch Monte Carlo bank");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success || ev.created_gids.empty()) {
      throw std::runtime_error(ev.message.empty() ? "MC Bank failed" : ev.message);
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? "Generated SimulationBank" : ev.message;
    res.payload = {{"bank_gid", ev.created_gids[0]}, {"n_sims", mc.n_sims}};
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_sbi_train_posterior() {
  ToolSpec s;
  s.id = "sbi.train_posterior";
  s.title = "SBI Stage 2: Train CDE Posterior";
  s.category = "sbi";
  s.description = "Train an amortized Conditional Density Estimator (MDN, MAF, NSF, FMPE) on a SimulationBank.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"bank_gid", "Simulation Bank", ParamKind::DatatypeRef, "SimulationBank GID (empty = latest)", "", 0, 0, false, {}, "SimulationBank"},
      {"estimator", "Estimator", ParamKind::Enum, "CDE architecture", "NSF", 0, 0, false, {"MDN", "MAF", "NSF", "AttnMAF"}, ""},
      {"n_epochs", "Epochs", ParamKind::Int, "Training epochs", 20, 5, 500, true, {}, ""},
  };
  return s;
}

ToolResult run_sbi_train_posterior(const WorkbenchContext& ctx, const nlohmann::json& req,
                                   const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sbi.train_posterior";
  try {
    require_dao(ctx, "sbi.train_posterior");
    const std::string bank_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("bank_gid", std::string()), "SimulationBank");
    auto bank_opt = ctx.dao->load_simulation_bank(bank_gid);
    if (!bank_opt) throw std::runtime_error("Could not load SimulationBank " + bank_gid);

    const std::string est = req.value("estimator", std::string("NSF"));
    tvb_gui::app::TrainPosteriorJobSpec tp;
    tp.bank = *bank_opt;
    tp.estimator_name = est;
    if (est == "MDN") tp.cde_kind = tvb::cde::CdeKind::MDN;
    else if (est == "MAF") tp.cde_kind = tvb::cde::CdeKind::MAF;
    else if (est == "AttnMAF") tp.cde_kind = tvb::cde::CdeKind::AttnMAF;
    else tp.cde_kind = tvb::cde::CdeKind::NSF;
    tp.est_params.hidden_dims = {24, 24};
    tp.est_params.n_blocks = 2;
    tp.train_cfg.hidden_dims = {24, 24};
    tp.train_cfg.n_epochs = std::clamp(req.value("n_epochs", 20), 5, 500);
    tp.train_cfg.batch_size = 16;
    tp.inputs = {bank_gid};

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_cde_training(*ctx.dao, ctx.project_id, std::move(tp))) {
      throw std::runtime_error("Failed to launch CDE training");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success || ev.created_gids.empty()) {
      throw std::runtime_error(ev.message.empty() ? "CDE training failed" : ev.message);
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? ("Trained " + est + " posterior") : ev.message;
    res.payload = {{"posterior_gid", ev.created_gids[0]}, {"bank_gid", bank_gid}, {"estimator", est}};

    if (auto post = ctx.dao->load_posterior(ev.created_gids[0])) {
      if (!post->loss_history.empty()) {
        Plot2DScene sc;
        sc.id = "sbi_train_loss";
        sc.title = est + " Posterior Training Loss";
        sc.x_label = "Epoch";
        sc.y_label = "NLL Loss";
        PlotPolyline tr, va;
        tr.label = "Train";
        tr.color_rgba = 0x38BDF8FFu;
        va.label = "Val";
        va.color_rgba = 0xF59E0BFFu;
        double ymin = 1e30, ymax = -1e30;
        for (size_t i = 0; i < post->loss_history.size(); ++i) {
          tr.xs.push_back(static_cast<double>(i + 1));
          tr.ys.push_back(post->loss_history[i]);
          ymin = std::min(ymin, post->loss_history[i]);
          ymax = std::max(ymax, post->loss_history[i]);
        }
        for (size_t i = 0; i < post->val_loss_history.size(); ++i) {
          va.xs.push_back(static_cast<double>(i + 1));
          va.ys.push_back(post->val_loss_history[i]);
          ymin = std::min(ymin, post->val_loss_history[i]);
          ymax = std::max(ymax, post->val_loss_history[i]);
        }
        sc.x_min = 1.0;
        sc.x_max = std::max(2.0, static_cast<double>(post->loss_history.size()));
        sc.y_min = std::isfinite(ymin) ? ymin - 0.1 * std::fabs(ymax - ymin + 1e-6) : 0.0;
        sc.y_max = std::isfinite(ymax) ? ymax + 0.1 * std::fabs(ymax - ymin + 1e-6) : 1.0;
        if (tr.xs.size() >= 2u) sc.polylines.push_back(std::move(tr));
        if (va.xs.size() >= 2u) sc.polylines.push_back(std::move(va));
        res.scenes.push_back(std::move(sc));
      }
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_sbi_calibrate_posterior() {
  ToolSpec s;
  s.id = "sbi.calibrate_posterior";
  s.title = "SBI Stage 3: Calibrate Posterior (SBC & HPD)";
  s.category = "sbi";
  s.description = "Evaluate Simulation-Based Calibration ranks and empirical HPD coverage against a SimulationBank.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"posterior_gid", "Posterior", ParamKind::DatatypeRef, "AmortizedPosterior GID (empty = latest)", "", 0, 0, false, {}, "AmortizedPosterior"},
      {"bank_gid", "Bank", ParamKind::DatatypeRef, "SimulationBank GID (empty = latest)", "", 0, 0, false, {}, "SimulationBank"},
      {"n_cal", "Calibration Trials", ParamKind::Int, "Number of held-out trials", 16, 4, 256, true, {}, ""},
  };
  return s;
}

ToolResult run_sbi_calibrate_posterior(const WorkbenchContext& ctx, const nlohmann::json& req,
                                       const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sbi.calibrate_posterior";
  try {
    require_dao(ctx, "sbi.calibrate_posterior");
    const std::string post_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("posterior_gid", std::string()), "AmortizedPosterior");
    const std::string bank_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("bank_gid", std::string()), "SimulationBank");
    auto post_opt = ctx.dao->load_posterior(post_gid);
    auto bank_opt = ctx.dao->load_simulation_bank(bank_gid);
    if (!post_opt || !bank_opt) throw std::runtime_error("Could not load Posterior or SimulationBank");

    tvb_gui::app::CalibrationJobSpec cal;
    cal.posterior = *post_opt;
    cal.heldout_or_bank = *bank_opt;
    cal.n_cal = std::clamp(req.value("n_cal", 16), 4, 256);
    cal.n_post_samples = 80;
    cal.inputs = {post_gid, bank_gid};

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_calibration(*ctx.dao, ctx.project_id, std::move(cal))) {
      throw std::runtime_error("Failed to launch calibration");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success || ev.created_gids.empty()) {
      throw std::runtime_error(ev.message.empty() ? "Calibration failed" : ev.message);
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? "Calibration completed" : ev.message;
    res.payload = {{"calibration_gid", ev.created_gids[0]}};

    if (auto c = ctx.dao->load_calibration(ev.created_gids[0])) {
      Plot2DScene sc;
      sc.id = "sbi_calibration";
      sc.title = "Posterior HPD Calibration Curve";
      sc.x_label = "Nominal Coverage";
      sc.y_label = "Empirical Coverage";
      sc.x_min = 0.0; sc.x_max = 1.0;
      sc.y_min = 0.0; sc.y_max = 1.0;
      PlotPolyline ideal{"Ideal", {0.0, 1.0}, {0.0, 1.0}, 0x94A3B8FFu, true, 1.4f};
      PlotPolyline emp{"Empirical", c->coverage_levels, c->hpd_coverage, 0x22C55EFFu, false, 2.2f};
      sc.polylines.push_back(std::move(ideal));
      if (emp.xs.size() >= 2u) sc.polylines.push_back(std::move(emp));
      res.scenes.push_back(std::move(sc));
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_sbi_infer_observation() {
  ToolSpec s;
  s.id = "sbi.infer_observation";
  s.title = "SBI Stage 4: Infer Posterior";
  s.category = "sbi";
  s.description = "Sample amortized posterior conditioned on a SimulationBank observation row and plot marginal distribution.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"posterior_gid", "Posterior", ParamKind::DatatypeRef, "AmortizedPosterior GID (empty = latest)", "", 0, 0, false, {}, "AmortizedPosterior"},
      {"bank_gid", "Observation Source Bank", ParamKind::DatatypeRef, "SimulationBank GID (empty = latest)", "", 0, 0, false, {}, "SimulationBank"},
      {"n_samples", "Posterior Draws", ParamKind::Int, "Number of posterior samples", 500, 50, 5000, true, {}, ""},
  };
  return s;
}

ToolResult run_sbi_infer_observation(const WorkbenchContext& ctx, const nlohmann::json& req,
                                     const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sbi.infer_observation";
  try {
    require_dao(ctx, "sbi.infer_observation");
    const std::string post_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("posterior_gid", std::string()), "AmortizedPosterior");
    const std::string bank_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("bank_gid", std::string()), "SimulationBank");
    auto post_opt = ctx.dao->load_posterior(post_gid);
    auto bank_opt = ctx.dao->load_simulation_bank(bank_gid);
    if (!post_opt || !bank_opt) throw std::runtime_error("Could not load Posterior or SimulationBank");
    if (bank_opt->n_valid <= 0 || bank_opt->feature_dim <= 0) {
      throw std::runtime_error("SimulationBank has no valid rows");
    }

    tvb_gui::app::InferenceJobSpec inf;
    inf.posterior = *post_opt;
    inf.x_obs.assign(bank_opt->features.begin(),
                     bank_opt->features.begin() + static_cast<size_t>(bank_opt->feature_dim));
    inf.ground_truth_theta.assign(
        bank_opt->theta.begin(),
        bank_opt->theta.begin() + static_cast<size_t>(bank_opt->param_dim));
    inf.n_samples = std::clamp(req.value("n_samples", 500), 50, 5000);
    inf.inputs = {post_gid, bank_gid};

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_inference(*ctx.dao, ctx.project_id, std::move(inf))) {
      throw std::runtime_error("Failed to launch posterior inference");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success || ev.created_gids.empty()) {
      throw std::runtime_error(ev.message.empty() ? "Inference failed" : ev.message);
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty() ? "Posterior inference completed" : ev.message;
    res.payload = {{"result_gid", ev.created_gids[0]}};

    if (auto pr = ctx.dao->load_posterior_result(ev.created_gids[0])) {
      if (pr->param_dim > 0 && pr->n_samples > 0) {
        // Build 1D marginal histogram of dimension 0
        const int bins = 24;
        double lo = 1e30, hi = -1e30;
        for (int64_t i = 0; i < pr->n_samples; ++i) {
          const double v = pr->samples[static_cast<size_t>(i * pr->param_dim)];
          lo = std::min(lo, v);
          hi = std::max(hi, v);
        }
        if (hi <= lo) hi = lo + 1.0;
        std::vector<double> xs(bins), ys(bins, 0.0);
        for (int b = 0; b < bins; ++b) xs[b] = lo + (hi - lo) * (b + 0.5) / bins;
        for (int64_t i = 0; i < pr->n_samples; ++i) {
          const double v = pr->samples[static_cast<size_t>(i * pr->param_dim)];
          const int b = std::clamp(static_cast<int>((v - lo) / (hi - lo) * bins), 0, bins - 1);
          ys[b] += 1.0 / static_cast<double>(pr->n_samples);
        }
        Plot2DScene sc;
        sc.id = "sbi_marginal";
        sc.title = "Posterior Marginal (" + (pr->param_names.empty() ? "p0" : pr->param_names[0]) + ")";
        sc.x_label = pr->param_names.empty() ? "theta_0" : pr->param_names[0];
        sc.y_label = "Density";
        sc.x_min = lo; sc.x_max = hi;
        double ymax = 0.05;
        for (double y : ys) ymax = std::max(ymax, y);
        sc.y_min = 0.0; sc.y_max = ymax * 1.15;
        sc.polylines.push_back({"Marginal", xs, ys, 0x38BDF8FFu, false, 2.2f});
        if (!pr->posterior_mean.empty()) {
          sc.markers.push_back({"Mean", "Posterior mean", pr->posterior_mean[0], ymax * 0.5,
                                "diamond", 0x22C55EFFu, 8.0f, "mean"});
        }
        res.scenes.push_back(std::move(sc));
      }
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 4. UNIFIED NATIVE ANALYZER TOOL (ALL 9 C++17 ANALYZERS)
// ===========================================================================

ToolSpec spec_analyze_run() {
  ToolSpec s;
  s.id = "analyze.run";
  s.title = "Run Native Analyzer (9 Kinds)";
  s.category = "analyze";
  s.description =
      "Run FC, FCD, Cross-Correlation, Fourier PSD, Coherence, Morlet Wavelet, "
      "PCA, Multiscale Entropy (MSE), or Connectivity Graph Metrics and store in ProjectDAO.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"kind", "Analyzer", ParamKind::Enum, "Signal or graph analyzer", "fc", 0, 0, false,
       {"fc", "fcd", "xcorr", "fourier", "coherence", "wavelet", "pca", "mse", "graph"}, ""},
      {"ts_gid", "TimeSeries", ParamKind::DatatypeRef, "TimeSeries GID (empty = latest)", "", 0, 0, false, {}, "TimeSeries"},
      {"conn_gid", "Connectivity (for graph)", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"fcd_window", "FCD Window", ParamKind::Int, "FCD sliding window samples", 20, 4, 200, true, {}, ""},
      {"fcd_step", "FCD Step", ParamKind::Int, "FCD sliding step samples", 4, 1, 100, true, {}, ""},
      {"mse_scales", "MSE Max Scale", ParamKind::Int, "Costa MSE coarse-graining scales", 8, 2, 20, true, {}, ""},
  };
  return s;
}

ToolResult run_analyze_run(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "analyze.run";
  try {
    require_dao(ctx, "analyze.run");
    const std::string kind = req.value("kind", std::string("fc"));
    tvb_gui::MatrixAnalysisData mat;
    std::string input_gid;

    if (kind == "graph") {
      input_gid = resolve_gid_or_latest(
          *ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
      auto conn = ctx.dao->load_connectivity(input_gid);
      if (!conn) throw std::runtime_error("Could not load Connectivity " + input_gid);
      mat = tvb_gui::analyzers::compute_graph_metrics(*conn);
    } else {
      input_gid = resolve_gid_or_latest(
          *ctx.dao, ctx.project_id, req.value("ts_gid", std::string()), "TimeSeries");
      auto ts = ctx.dao->load_timeseries(input_gid);
      if (!ts) throw std::runtime_error("Could not load TimeSeries " + input_gid);
      if (kind == "fc") {
        mat = tvb_gui::analyzers::compute_pearson_fc(*ts);
      } else if (kind == "fcd") {
        mat = tvb_gui::analyzers::compute_fcd(*ts, req.value("fcd_window", 20), req.value("fcd_step", 4));
      } else if (kind == "xcorr") {
        mat = tvb_gui::analyzers::compute_cross_correlation(*ts, req.value("max_lag", 16));
      } else if (kind == "fourier") {
        mat = tvb_gui::analyzers::compute_fourier_spectrum(*ts);
      } else if (kind == "coherence") {
        mat = tvb_gui::analyzers::compute_coherence_spectrum(*ts, 64);
      } else if (kind == "wavelet") {
        mat = tvb_gui::analyzers::compute_wavelet_scalogram(*ts, 2.0, 45.0, 16, 6.0, 96);
      } else if (kind == "pca") {
        mat = tvb_gui::analyzers::compute_pca(*ts);
      } else if (kind == "mse") {
        mat = tvb_gui::analyzers::compute_mse(*ts, req.value("mse_scales", 8));
      } else {
        throw std::invalid_argument("Unknown analyzer kind '" + kind + "'");
      }
    }

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "Analyzer_" + kind, "4-FINISHED", {input_gid});
    std::string err;
    if (!ctx.dao->store_matrix_analysis(ctx.project_id, mat, op, {input_gid}, &err)) {
      throw std::runtime_error("Failed storing analysis: " + err);
    }

    // Build frontend-agnostic Plot2DScene tailored to analyzer output shape
    Plot2DScene sc;
    if (make_matrix_analysis_scene(kind, mat, sc, "analyzer_")) {
      res.scenes.push_back(std::move(sc));
    }

    res.ok = true;
    res.created_gids = {mat.gid.str()};
    res.created_types = {"MatrixAnalysis"};
    res.summary = "Computed " + kind + " analysis (" + mat.title + ")";
    res.payload = {{"analysis_gid", mat.gid.str()}, {"kind", kind}, {"shape", mat.shape}};
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 5. COHORT BATCH ANALYZER, COHORT SBI, 3D BRAIN VIZ & BRANCH DIFF TOOLS
// ===========================================================================

ToolSpec spec_analyze_batch_cohort() {
  ToolSpec s;
  s.id = "analyze.batch_cohort";
  s.title = "Batch Cohort Analyzer";
  s.category = "analyze";
  s.description =
      "Run an analyzer across all TimeSeries in the active project, compute and store a "
      "COHORT_MEAN MatrixAnalysis, and emit its heatmap/curve Plot2DScene.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"kind", "Analyzer", ParamKind::Enum, "Signal analyzer to run across cohort", "fc", 0, 0, false,
       {"fc", "fcd", "xcorr", "fourier", "coherence", "wavelet", "pca", "mse"}, ""},
  };
  return s;
}

ToolResult run_analyze_batch_cohort(const WorkbenchContext& ctx, const nlohmann::json& req,
                                    const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "analyze.batch_cohort";
  try {
    require_dao(ctx, "analyze.batch_cohort");
    const std::string kind = req.value("kind", std::string("fc"));
    const auto recs = ctx.dao->list_datatypes(ctx.project_id);
    std::vector<tvb_gui::dao::DataTypeRecord> ts_recs;
    for (const auto& r : recs) {
      if (datatype_matches_filter(r.type, "TimeSeries")) ts_recs.push_back(r);
    }
    if (ts_recs.empty()) {
      throw std::runtime_error("analyze.batch_cohort: no TimeSeries found in active project");
    }

    std::vector<double> mean_acc;
    std::vector<int64_t> mean_shape;
    tvb_gui::MatrixAnalysisData mean_tmpl;
    std::vector<std::string> mean_inputs;
    std::vector<std::string> subject_gids;
    int mean_count = 0;

    for (const auto& rec : ts_recs) {
      if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
        throw std::runtime_error("Batch cohort analysis cancelled");
      }
      auto ts = ctx.dao->load_timeseries(rec.gid);
      if (!ts) continue;

      tvb_gui::MatrixAnalysisData mat;
      if (kind == "fc") mat = tvb_gui::analyzers::compute_pearson_fc(*ts);
      else if (kind == "fcd") mat = tvb_gui::analyzers::compute_fcd(*ts, 20, 4);
      else if (kind == "xcorr") mat = tvb_gui::analyzers::compute_cross_correlation(*ts, 16);
      else if (kind == "fourier") mat = tvb_gui::analyzers::compute_fourier_spectrum(*ts);
      else if (kind == "coherence") mat = tvb_gui::analyzers::compute_coherence_spectrum(*ts, 64);
      else if (kind == "wavelet") mat = tvb_gui::analyzers::compute_wavelet_scalogram(*ts, 2.0, 45.0, 16, 6.0, 96);
      else if (kind == "pca") mat = tvb_gui::analyzers::compute_pca(*ts);
      else if (kind == "mse") mat = tvb_gui::analyzers::compute_mse(*ts, 8);
      else throw std::invalid_argument("Unknown cohort analyzer kind '" + kind + "'");

      mat.subject = rec.subject;
      mat.user_tags = rec.user_tags;
      if (!rec.subject.empty() && rec.subject != "John Doe") {
        mat.title = rec.subject + " - " + mat.analysis_kind;
      }

      const int64_t op = ctx.dao->register_operation(ctx.project_id, "CohortAnalyzer_" + kind, "4-FINISHED", {rec.gid});
      std::string err;
      if (!ctx.dao->store_matrix_analysis(ctx.project_id, mat, op, {rec.gid}, &err)) {
        throw std::runtime_error("Failed storing subject analysis: " + err);
      }
      res.created_gids.push_back(mat.gid.str());
      res.created_types.push_back("MatrixAnalysis");
      subject_gids.push_back(mat.gid.str());

      if (mean_count == 0) {
        mean_shape = mat.shape;
        mean_acc = mat.array_data;
        mean_tmpl = mat;
        mean_inputs.push_back(mat.gid.str());
        mean_count = 1;
      } else if (mat.shape == mean_shape && mat.array_data.size() == mean_acc.size()) {
        for (size_t k = 0; k < mean_acc.size(); ++k) {
          if (std::isfinite(mat.array_data[k])) mean_acc[k] += mat.array_data[k];
        }
        mean_inputs.push_back(mat.gid.str());
        ++mean_count;
      }
    }

    if (mean_count <= 0 || mean_acc.empty()) {
      throw std::runtime_error("analyze.batch_cohort: produced no valid subject analyses");
    }

    for (double& v : mean_acc) v /= static_cast<double>(mean_count);
    tvb_gui::MatrixAnalysisData grp;
    grp.analysis_kind = mean_tmpl.analysis_kind;
    grp.title = "CohortMean_" + mean_tmpl.analysis_kind + "_N" + std::to_string(mean_count);
    grp.subject = "COHORT_MEAN";
    grp.user_tags[0] = "COHORT_MEAN";
    grp.shape = std::move(mean_shape);
    grp.array_data = std::move(mean_acc);
    grp.labels = mean_tmpl.labels;
    grp.frequencies = mean_tmpl.frequencies;
    grp.time_axis = mean_tmpl.time_axis;
    grp.connectivity_gid = mean_tmpl.connectivity_gid;

    const int64_t mop = ctx.dao->register_operation(ctx.project_id, "CohortMean_" + kind, "4-FINISHED", mean_inputs);
    std::string merr;
    if (!ctx.dao->store_matrix_analysis(ctx.project_id, grp, mop, mean_inputs, &merr)) {
      throw std::runtime_error("Failed storing COHORT_MEAN: " + merr);
    }
    res.created_gids.push_back(grp.gid.str());
    res.created_types.push_back("MatrixAnalysis");

    Plot2DScene sc;
    if (make_matrix_analysis_scene(kind, grp, sc, "cohort_mean_")) {
      res.scenes.push_back(std::move(sc));
    }

    res.ok = true;
    res.summary = "Computed cohort " + kind + " across " + std::to_string(mean_count) +
                  " TimeSeries + stored COHORT_MEAN";
    res.payload = {
        {"cohort_mean_gid", grp.gid.str()},
        {"kind", kind},
        {"n_subjects", mean_count},
        {"subject_gids", subject_gids},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_sbi_batch_cohort_infer() {
  ToolSpec s;
  s.id = "sbi.batch_cohort_infer";
  s.title = "SBI Batch Cohort Inference";
  s.category = "sbi";
  s.description =
      "Run amortized posterior inference across all TimeSeries in the active project, "
      "store a PosteriorResult per subject, and plot credible intervals + mean/MAP markers.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"posterior_gid", "Posterior", ParamKind::DatatypeRef, "AmortizedPosterior GID (empty = latest)", "", 0, 0, false, {}, "AmortizedPosterior"},
      {"n_samples", "Posterior Draws", ParamKind::Int, "Posterior samples per subject", 200, 50, 1000, true, {}, ""},
      {"param_dim", "Plot Param Dim", ParamKind::Int, "Parameter index to plot in summary scene", 0, 0, 4, true, {}, ""},
  };
  return s;
}

ToolResult run_sbi_batch_cohort_infer(const WorkbenchContext& ctx, const nlohmann::json& req,
                                      const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "sbi.batch_cohort_infer";
  try {
    require_dao(ctx, "sbi.batch_cohort_infer");
    const std::string post_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("posterior_gid", std::string()), "AmortizedPosterior");
    auto post_opt = ctx.dao->load_posterior(post_gid);
    if (!post_opt) throw std::runtime_error("Could not load AmortizedPosterior " + post_gid);

    const auto recs = ctx.dao->list_datatypes(ctx.project_id);
    std::vector<std::string> ts_gids;
    std::string fallback_conn_gid;
    for (const auto& r : recs) {
      if (datatype_matches_filter(r.type, "TimeSeries")) ts_gids.push_back(r.gid);
      if (datatype_matches_filter(r.type, "Connectivity")) fallback_conn_gid = r.gid;
    }
    if (ts_gids.empty()) {
      throw std::runtime_error("sbi.batch_cohort_infer: no TimeSeries found in active project");
    }

    std::optional<tvb_gui::ConnectivityData> fallback_conn;
    if (!fallback_conn_gid.empty()) {
      fallback_conn = ctx.dao->load_connectivity(fallback_conn_gid);
    }

    const int n_samples = std::clamp(req.value("n_samples", 200), 50, 1000);
    const int req_dim = std::clamp(req.value("param_dim", 0), 0, 4);

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_cohort_inference(
            *ctx.dao, ctx.project_id, *post_opt, ts_gids, n_samples, 20.0,
            fallback_conn ? &(*fallback_conn) : nullptr)) {
      throw std::runtime_error("Failed to launch cohort SBI inference");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success || ev.created_gids.empty()) {
      throw std::runtime_error(ev.message.empty() ? "Cohort SBI inference failed" : ev.message);
    }

    // Build cohort credible-interval summary Plot2DScene
    Plot2DScene sc;
    sc.id = "sbi_cohort_ci";
    std::string pname = "theta_" + std::to_string(req_dim);
    double ymin = std::numeric_limits<double>::infinity();
    double ymax = -std::numeric_limits<double>::infinity();

    PlotPolyline q05_env, q95_env, mean_line;
    q05_env.label = "5% Quantile";
    q05_env.color_rgba = 0x64748BFFu;
    q05_env.dashed = true;
    q05_env.width = 1.4f;
    q95_env.label = "95% Quantile";
    q95_env.color_rgba = 0x64748BFFu;
    q95_env.dashed = true;
    q95_env.width = 1.4f;
    mean_line.label = "Posterior Mean";
    mean_line.color_rgba = 0x38BDF8FFu;
    mean_line.width = 2.0f;

    nlohmann::json subj_summaries = nlohmann::json::array();
    int plotted = 0;
    for (size_t i = 0; i < ev.created_gids.size(); ++i) {
      auto pr = ctx.dao->load_posterior_result(ev.created_gids[i]);
      if (!pr || pr->param_dim <= 0) continue;
      const int d = std::clamp(req_dim, 0, static_cast<int>(pr->param_dim) - 1);
      if (plotted == 0 && static_cast<size_t>(d) < pr->param_names.size() && !pr->param_names[d].empty()) {
        pname = pr->param_names[d];
      }
      const double x = static_cast<double>(plotted + 1);
      const double q05 = (static_cast<size_t>(d) < pr->posterior_q05.size()) ? pr->posterior_q05[d] : 0.0;
      const double q95 = (static_cast<size_t>(d) < pr->posterior_q95.size()) ? pr->posterior_q95[d] : 0.0;
      const double mu = (static_cast<size_t>(d) < pr->posterior_mean.size()) ? pr->posterior_mean[d] : 0.0;
      const double mp = (static_cast<size_t>(d) < pr->map_estimate.size()) ? pr->map_estimate[d] : mu;

      // Vertical 90% credible interval bar per subject
      PlotPolyline ci;
      ci.label = (plotted == 0) ? "90% CI" : "";
      ci.xs = {x, x};
      ci.ys = {q05, q95};
      ci.color_rgba = 0x94A3B8FFu;
      ci.width = 2.4f;
      sc.polylines.push_back(std::move(ci));

      q05_env.xs.push_back(x);
      q05_env.ys.push_back(q05);
      q95_env.xs.push_back(x);
      q95_env.ys.push_back(q95);
      mean_line.xs.push_back(x);
      mean_line.ys.push_back(mu);

      const std::string slbl = (!pr->subject.empty() && pr->subject != "John Doe")
                                   ? pr->subject
                                   : ("S" + std::to_string(plotted + 1));
      sc.markers.push_back({slbl, slbl + " mean=" + std::to_string(mu), x, mu,
                            "circle_filled", 0x38BDF8FFu, 6.5f, "mean"});
      sc.markers.push_back({"MAP", slbl + " MAP=" + std::to_string(mp), x, mp,
                            "diamond", 0x22C55EFFu, 7.0f, "map"});

      ymin = std::min({ymin, q05, q95, mu, mp});
      ymax = std::max({ymax, q05, q95, mu, mp});

      subj_summaries.push_back({
          {"result_gid", ev.created_gids[i]},
          {"subject", slbl},
          {"mean", mu},
          {"map", mp},
          {"q05", q05},
          {"q95", q95},
      });
      ++plotted;
    }

    if (plotted > 0) {
      if (q05_env.xs.size() >= 2u) {
        sc.polylines.push_back(std::move(q05_env));
        sc.polylines.push_back(std::move(q95_env));
        sc.polylines.push_back(std::move(mean_line));
      }
      sc.title = "Cohort SBI Posterior (" + pname + ", N=" + std::to_string(plotted) + ")";
      sc.x_label = "Subject Index";
      sc.y_label = pname;
      sc.x_min = 0.5;
      sc.x_max = static_cast<double>(plotted) + 0.5;
      if (!std::isfinite(ymin) || ymax <= ymin) {
        sc.y_min = -1.0;
        sc.y_max = 1.0;
      } else {
        const double pad = 0.12 * (ymax - ymin);
        sc.y_min = ymin - pad;
        sc.y_max = ymax + pad;
      }
      res.scenes.push_back(std::move(sc));
    }

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    res.summary = ev.message.empty()
                      ? ("Inferred posteriors for " + std::to_string(ev.created_gids.size()) + " subject(s)")
                      : ev.message;
    res.payload = {
        {"posterior_gid", post_gid},
        {"param_dim", req_dim},
        {"param_name", pname},
        {"n_inferred", ev.created_gids.size()},
        {"result_gids", ev.created_gids},
        {"subjects", std::move(subj_summaries)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_viz_brain() {
  ToolSpec s;
  s.id = "viz.brain";
  s.title = "3D Brain Visualizer";
  s.category = "viz";
  s.description =
      "Resolve cortical Surface, Connectivity, RegionMapping, Sensors, Tracts, and TimeSeries "
      "from bindings or active project records to drive the 3D Brain Viewport.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"connectivity_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"surface_gid", "Surface", ParamKind::DatatypeRef, "Surface GID (empty = latest)", "", 0, 0, false, {}, "Surface"},
      {"timeseries_gid", "TimeSeries", ParamKind::DatatypeRef, "TimeSeries GID for animated activity overlay", "", 0, 0, false, {}, "TimeSeries"},
      {"mode", "Render Mode", ParamKind::Enum, "3D brain rendering mode", "surface", 0, 0, false,
       {"surface", "connectome", "sensors", "tracts"}, ""},
      {"yaw_deg", "Camera Yaw (deg)", ParamKind::Float, "Horizontal orbit angle in degrees", -40.0, -180.0, 180.0, true, {}, ""},
      {"pitch_deg", "Camera Pitch (deg)", ParamKind::Float, "Vertical orbit angle in degrees", 22.0, -85.0, 85.0, true, {}, ""},
      {"split_hemispheres", "Split Hemispheres", ParamKind::Bool, "Separate left/right hemispheres", false, 0, 1, false, {}, ""},
  };
  return s;
}

ToolResult run_viz_brain(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "viz.brain";
  try {
    require_dao(ctx, "viz.brain");
    const std::string mode = req.value("mode", std::string("surface"));
    const double yaw_deg = std::clamp(req.value("yaw_deg", -40.0), -180.0, 180.0);
    const double pitch_deg = std::clamp(req.value("pitch_deg", 22.0), -85.0, 85.0);
    const bool split_hemi = req.value("split_hemispheres", false);

    std::string conn_req = req.value("connectivity_gid", std::string());
    if (conn_req.empty()) conn_req = req.value("conn_gid", std::string());
    std::string surf_req = req.value("surface_gid", std::string());
    if (surf_req.empty()) surf_req = req.value("surf_gid", std::string());
    std::string ts_req = req.value("timeseries_gid", std::string());
    if (ts_req.empty()) ts_req = req.value("ts_gid", std::string());

    const std::string conn_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, conn_req, "Connectivity");
    const std::string surf_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, surf_req, "Surface");
    const std::string rm_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "RegionMapping");
    const std::string sensors_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "Sensors");
    const std::string tracts_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "Tracts");
    const std::string ts_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, ts_req, "TimeSeries");

    int bound_count = 0;
    if (!conn_gid.empty()) ++bound_count;
    if (!surf_gid.empty()) ++bound_count;
    if (!rm_gid.empty()) ++bound_count;
    if (!sensors_gid.empty()) ++bound_count;
    if (!tracts_gid.empty()) ++bound_count;
    if (!ts_gid.empty()) ++bound_count;

    res.ok = true;
    res.summary = "3D Brain (" + mode + ", yaw=" + std::to_string(static_cast<int>(std::lround(yaw_deg))) +
                  ", pitch=" + std::to_string(static_cast<int>(std::lround(pitch_deg))) +
                  "): " + std::to_string(bound_count) + " asset(s) bound";
    res.payload = {
        {"conn_gid", conn_gid},
        {"surf_gid", surf_gid},
        {"rm_gid", rm_gid},
        {"sensors_gid", sensors_gid},
        {"tracts_gid", tracts_gid},
        {"ts_gid", ts_gid},
        {"mode", mode},
        {"yaw_deg", yaw_deg},
        {"pitch_deg", pitch_deg},
        {"split_hemispheres", split_hemi},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_compare_diff() {
  ToolSpec s;
  s.id = "compare.diff";
  s.title = "Compare Matrix Diff (B - A)";
  s.category = "analyze";
  s.description =
      "Compare two MatrixAnalysis records (or automatically pick the two most recent "
      "shape-compatible matrices), compute B - A, Pearson r, L2 norm, and emit a diverging heatmap.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"analysis_a_gid", "Baseline Analysis (A)", ParamKind::DatatypeRef, "Baseline MatrixAnalysis GID (empty = second latest matching)", "", 0, 0, false, {}, "MatrixAnalysis"},
      {"analysis_b_gid", "Target Analysis (B)", ParamKind::DatatypeRef, "Comparison MatrixAnalysis GID (empty = latest)", "", 0, 0, false, {}, "MatrixAnalysis"},
      {"label", "Diff Title", ParamKind::String, "Display title for diff heatmap", "Branch Diff (B - A)", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_compare_diff(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "compare.diff";
  try {
    require_dao(ctx, "compare.diff");
    std::string gid_a = req.value("analysis_a_gid", std::string());
    std::string gid_b = req.value("analysis_b_gid", std::string());
    const std::string label = req.value("label", std::string("Branch Diff (B - A)"));

    std::optional<tvb_gui::MatrixAnalysisData> mat_a;
    std::optional<tvb_gui::MatrixAnalysisData> mat_b;

    if (!gid_a.empty()) mat_a = ctx.dao->load_matrix_analysis(gid_a);
    if (!gid_b.empty()) mat_b = ctx.dao->load_matrix_analysis(gid_b);

    if (!mat_a || !mat_b) {
      // Scan MatrixAnalysis records newest-first to find matching-shape pair
      const auto recs = ctx.dao->list_datatypes(ctx.project_id);
      std::vector<std::pair<std::string, tvb_gui::MatrixAnalysisData>> mats;
      for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
        if (!datatype_matches_filter(it->type, "MatrixAnalysis")) continue;
        if (auto m = ctx.dao->load_matrix_analysis(it->gid)) {
          if (!m->array_data.empty()) mats.emplace_back(it->gid, std::move(*m));
        }
      }
      if (!mat_a && !mat_b) {
        // Find two newest with matching shape
        for (size_t i = 0; i < mats.size() && !mat_b; ++i) {
          for (size_t j = i + 1; j < mats.size(); ++j) {
            if (mats[i].second.shape == mats[j].second.shape &&
                mats[i].second.array_data.size() == mats[j].second.array_data.size()) {
              gid_b = mats[i].first;
              mat_b = mats[i].second;
              gid_a = mats[j].first;
              mat_a = mats[j].second;
              break;
            }
          }
        }
      } else if (mat_b && !mat_a) {
        for (const auto& kv : mats) {
          if (kv.first == gid_b) continue;
          if (kv.second.shape == mat_b->shape &&
              kv.second.array_data.size() == mat_b->array_data.size()) {
            gid_a = kv.first;
            mat_a = kv.second;
            break;
          }
        }
      } else if (mat_a && !mat_b) {
        for (const auto& kv : mats) {
          if (kv.first == gid_a) continue;
          if (kv.second.shape == mat_a->shape &&
              kv.second.array_data.size() == mat_a->array_data.size()) {
            gid_b = kv.first;
            mat_b = kv.second;
            break;
          }
        }
      }
    }

    if (!mat_a || !mat_b) {
      throw std::runtime_error(
          "compare.diff: requires two shape-compatible MatrixAnalysis records in active project");
    }
    if (mat_a->array_data.size() != mat_b->array_data.size() || mat_a->array_data.empty()) {
      throw std::runtime_error(
          "compare.diff: MatrixAnalysis shapes do not match (" +
          std::to_string(mat_a->array_data.size()) + " vs " +
          std::to_string(mat_b->array_data.size()) + ")");
    }

    const size_t n = mat_a->array_data.size();
    std::vector<double> diff(n, 0.0);
    double sum_a = 0.0, sum_b = 0.0, l2_sq = 0.0, max_abs = 0.0;
    size_t valid_n = 0;
    for (size_t i = 0; i < n; ++i) {
      const double va = std::isfinite(mat_a->array_data[i]) ? mat_a->array_data[i] : 0.0;
      const double vb = std::isfinite(mat_b->array_data[i]) ? mat_b->array_data[i] : 0.0;
      const double d = vb - va;
      diff[i] = d;
      l2_sq += d * d;
      max_abs = std::max(max_abs, std::fabs(d));
      sum_a += va;
      sum_b += vb;
      ++valid_n;
    }
    const double l2_norm = std::sqrt(l2_sq);
    const double mean_a = sum_a / static_cast<double>(std::max<size_t>(1, valid_n));
    const double mean_b = sum_b / static_cast<double>(std::max<size_t>(1, valid_n));
    double cov = 0.0, var_a = 0.0, var_b = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const double va = (std::isfinite(mat_a->array_data[i]) ? mat_a->array_data[i] : 0.0) - mean_a;
      const double vb = (std::isfinite(mat_b->array_data[i]) ? mat_b->array_data[i] : 0.0) - mean_b;
      cov += va * vb;
      var_a += va * va;
      var_b += vb * vb;
    }
    double pearson_r = 0.0;
    if (var_a > 1e-18 && var_b > 1e-18) {
      pearson_r = std::clamp(cov / std::sqrt(var_a * var_b), -1.0, 1.0);
    } else if (l2_norm < 1e-12) {
      pearson_r = 1.0;
    }

    int rows = 1, cols = static_cast<int>(n);
    if (mat_b->shape.size() >= 2u) {
      rows = static_cast<int>(mat_b->shape[mat_b->shape.size() - 2]);
      cols = static_cast<int>(mat_b->shape[mat_b->shape.size() - 1]);
    }
    const size_t slice_n = static_cast<size_t>(std::max(1, rows) * std::max(1, cols));
    std::vector<double> slice(slice_n, 0.0);
    std::copy(diff.begin(), diff.begin() + std::min(diff.size(), slice_n), slice.begin());

    res.scenes.push_back(make_heatmap_scene(
        "compare_diff", label, "Col", "Row", rows, cols, slice, /*diverging=*/true));

    char sbuf[160];
    std::snprintf(sbuf, sizeof(sbuf), "%s: r=%.4f, L2=%.4g, max|d|=%.4g (%dx%d)",
                  label.c_str(), pearson_r, l2_norm, max_abs, rows, cols);
    res.ok = true;
    res.summary = sbuf;
    res.payload = {
        {"analysis_a_gid", gid_a},
        {"analysis_b_gid", gid_b},
        {"label", label},
        {"pearson_r", pearson_r},
        {"l2_norm", l2_norm},
        {"max_abs_diff", max_abs},
        {"rows", rows},
        {"cols", cols},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace tvb::workbench
