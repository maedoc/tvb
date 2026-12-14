#include "studio_tools.hpp"

#include "../analyzers/native_analyzers.hpp"
#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../dao/project_dao.hpp"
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

std::string resolve_gid_or_latest(tvb_gui::dao::ProjectDao& dao, int64_t project_id,
                                  const std::string& explicit_gid,
                                  const std::string& type_filter) {
  if (!explicit_gid.empty()) return explicit_gid;
  const auto recs = dao.list_datatypes(project_id);
  for (const auto& r : recs) {
    if (type_filter.empty() || r.type == type_filter ||
        r.type.find(type_filter) != std::string::npos ||
        (type_filter == "MosaicConfig" && r.type.find("Mosaic") != std::string::npos) ||
        (type_filter == "TimeSeries" && r.type.find("TimeSeries") != std::string::npos)) {
      return r.gid;
    }
  }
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

// ===========================================================================
// 2. SIMULATION & PARAMETER SWEEP TOOLS
// ===========================================================================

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
    if (kind == "fourier" && mat.shape.size() == 2u && !mat.frequencies.empty()) {
      const int n_ch = static_cast<int>(mat.shape[0]);
      const int n_f = static_cast<int>(mat.shape[1]);
      std::vector<double> mean_psd(static_cast<size_t>(n_f), 0.0);
      for (int c = 0; c < n_ch; ++c) {
        for (int f = 0; f < n_f; ++f) {
          mean_psd[f] += mat.array_data[static_cast<size_t>(c) * n_f + f] / std::max(1, n_ch);
        }
      }
      Plot2DScene sc;
      sc.id = "analyzer_fourier";
      sc.title = "Mean Welch Power Spectral Density";
      sc.x_label = "Frequency (Hz)";
      sc.y_label = "Power";
      sc.x_min = mat.frequencies.front();
      sc.x_max = mat.frequencies.back();
      double ymax = 1e-6;
      for (double v : mean_psd) ymax = std::max(ymax, v);
      sc.y_min = 0.0;
      sc.y_max = ymax * 1.1;
      sc.polylines.push_back({"Mean PSD", mat.frequencies, mean_psd, 0x38BDF8FFu, false, 2.0f});
      res.scenes.push_back(std::move(sc));
    } else if (kind == "pca" && !mat.time_axis.empty()) {
      Plot2DScene sc;
      sc.id = "analyzer_pca";
      sc.title = "PCA Explained Variance Scree";
      sc.x_label = "Component";
      sc.y_label = "Variance Ratio";
      std::vector<double> xs(mat.time_axis.size());
      for (size_t i = 0; i < xs.size(); ++i) xs[i] = static_cast<double>(i + 1);
      sc.x_min = 1.0;
      sc.x_max = std::max(2.0, static_cast<double>(xs.size()));
      sc.y_min = 0.0;
      sc.y_max = 1.05;
      sc.polylines.push_back({"Explained Var", xs, mat.time_axis, 0x22C55EFFu, false, 2.2f});
      res.scenes.push_back(std::move(sc));
    } else if (kind == "mse" && mat.shape.size() == 2u && !mat.frequencies.empty()) {
      const int n_ch = static_cast<int>(mat.shape[0]);
      const int n_sc = static_cast<int>(mat.shape[1]);
      std::vector<double> mean_ent(static_cast<size_t>(n_sc), 0.0);
      for (int c = 0; c < n_ch; ++c) {
        for (int s = 0; s < n_sc; ++s) {
          const double v = mat.array_data[static_cast<size_t>(c) * n_sc + s];
          if (std::isfinite(v)) mean_ent[s] += v / std::max(1, n_ch);
        }
      }
      Plot2DScene sc;
      sc.id = "analyzer_mse";
      sc.title = "Multiscale Sample Entropy (Mean)";
      sc.x_label = "Scale Factor";
      sc.y_label = "Sample Entropy";
      sc.x_min = mat.frequencies.front();
      sc.x_max = mat.frequencies.back();
      double ymax = 0.5;
      for (double v : mean_ent) ymax = std::max(ymax, v);
      sc.y_min = 0.0;
      sc.y_max = ymax * 1.15;
      sc.polylines.push_back({"Mean MSE", mat.frequencies, mean_ent, 0xF59E0BFFu, false, 2.2f});
      res.scenes.push_back(std::move(sc));
    } else if (mat.shape.size() >= 2u) {
      int r = static_cast<int>(mat.shape[mat.shape.size() - 2]);
      int c = static_cast<int>(mat.shape[mat.shape.size() - 1]);
      std::vector<double> slice(static_cast<size_t>(r * c), 0.0);
      if (mat.array_data.size() >= slice.size()) {
        std::copy(mat.array_data.begin(), mat.array_data.begin() + slice.size(), slice.begin());
      }
      const bool div = (kind == "fc" || kind == "fcd" || kind == "xcorr");
      res.scenes.push_back(make_heatmap_scene(
          "analyzer_" + kind, mat.title.empty() ? ("Analyzer: " + kind) : mat.title,
          "Col", "Row", r, c, slice, div));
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

}  // namespace tvb::workbench
