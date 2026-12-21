#include "studio_tools.hpp"

#include "../analyzers/native_analyzers.hpp"
#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"
#include "../io/data_downloader.hpp"
#include "../io/importers.hpp"
#include <tvb/gdist/tvb_gdist.hpp>
#include <tvb/models/tvb_equations.hpp>
#include <tvb/sim/tvb_runner.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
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
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  while (local_jm.pump_one_sync()) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      local_jm.cancel_all();
      break;
    }
  }
#else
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
#endif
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
Plot2DScene make_timeseries_scene(const tvb_gui::TimeSeriesData& ts,
                                  int max_channels = 6,
                                  const tvb_gui::MosaicConfigData* mos = nullptr) {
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
  static constexpr uint32_t kCols[6] = {
      0x38BDF8FFu, 0x22C55EFFu, 0xF59E0BFFu, 0xC084FCFFu, 0xFB7185FFu, 0x2DD4BFFFu};

  // Pick representative channels across ALL subnetworks when a multi-subnet Mosaic is present
  struct ChanPick {
    int ch = 0;
    std::string prefix;
  };
  std::vector<ChanPick> picks;
  if (mos && mos->subnets.size() > 1u) {
    const int n_sub = static_cast<int>(mos->subnets.size());
    const int per_sub = std::max(1, max_channels / n_sub);
    std::set<int> used;
    for (int s = 0; s < n_sub && static_cast<int>(picks.size()) < max_channels; ++s) {
      const auto& sn = mos->subnets[static_cast<size_t>(s)];
      int taken = 0;
      for (int32_t ni : sn.node_indices) {
        if (ni >= 0 && ni < S && used.insert(ni).second) {
          picks.push_back({ni, "s" + std::to_string(s) + ":"});
          if (++taken >= per_sub || static_cast<int>(picks.size()) >= max_channels) break;
        }
      }
    }
  }
  if (picks.empty()) {
    const int n_ch = static_cast<int>(std::min<int64_t>(S, max_channels));
    for (int c = 0; c < n_ch; ++c) picks.push_back({c, ""});
  }

  double ymin = std::numeric_limits<double>::infinity();
  double ymax = -std::numeric_limits<double>::infinity();
  for (size_t pi = 0; pi < picks.size(); ++pi) {
    const int c = picks[pi].ch;
    PlotPolyline pl;
    const std::string base_lbl = (static_cast<size_t>(c) < ts.space_labels.size())
                                     ? ts.space_labels[static_cast<size_t>(c)]
                                     : ("Ch " + std::to_string(c));
    pl.label = picks[pi].prefix + base_lbl;
    pl.color_rgba = kCols[pi % 6];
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
  for (const auto& n : tvb_gui::all_model_catalog_names()) {
    if (std::find(names.begin(), names.end(), n) == names.end()) {
      names.push_back(n);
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
  if (kind == "kuramoto" && !mat.time_axis.empty()) {
    Plot2DScene sc;
    sc.id = id_prefix + "kuramoto";
    sc.title = "Kuramoto Order Parameter R(t)";
    sc.tab_label = "Order R(t)";
    sc.x_label = "Sample";
    sc.y_label = "Order Parameter R(t)";
    std::vector<double> xs(mat.time_axis.size());
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = static_cast<double>(i);
    sc.x_min = 0.0;
    sc.x_max = std::max(1.0, static_cast<double>(xs.size() - 1));
    sc.y_min = 0.0;
    sc.y_max = 1.05;
    sc.polylines.push_back({"R(t)", xs, mat.time_axis, 0x38BDF8FFu, false, 2.0f});
    if (mat.frequencies.size() >= 3u) {
      char b0[24], b1[24], b2[24];
      std::snprintf(b0, sizeof(b0), "%.3f", mat.frequencies[0]);
      std::snprintf(b1, sizeof(b1), "%.3f", mat.frequencies[1]);
      std::snprintf(b2, sizeof(b2), "%.3f", mat.frequencies[2]);
      sc.badges = {
          {"Mean R", b0, 0x22C55EFFu},
          {"Metastability", b1, 0xF59E0BFFu},
          {"Mean PLV", b2, 0x38BDF8FFu},
      };
      sc.polylines.push_back({"Mean R", {0.0, sc.x_max}, {mat.frequencies[0], mat.frequencies[0]}, 0x22C55EFFu, true, 1.4f});
    }
    out_scene = std::move(sc);
    return true;
  }
  if (kind == "complexity" && mat.shape.size() == 2u) {
    const int r = static_cast<int>(mat.shape[0]);
    const int c = static_cast<int>(mat.shape[1]);
    if (r <= 0 || c <= 0) return false;
    std::vector<double> slice(static_cast<size_t>(r * c), 0.0);
    if (mat.array_data.size() >= slice.size()) {
      std::copy(mat.array_data.begin(), mat.array_data.begin() + slice.size(), slice.begin());
    }
    Plot2DScene sc = make_heatmap_scene(
        id_prefix + "complexity",
        "Evoked Binary Activity Raster",
        "Time Bin", "Region", r, c, slice, false);
    sc.tab_label = "Binary Raster";
    if (mat.time_axis.size() >= 3u) {
      char b0[24], b1[24];
      std::snprintf(b0, sizeof(b0), "%.3f", mat.time_axis[0]);
      std::snprintf(b1, sizeof(b1), "%.2f", mat.time_axis[1]);
      sc.badges = {
          {"LZc", b0, 0x22C55EFFu},
          {"PCIst", b1, 0xA855F7FFu},
          {"SVD Comps", std::to_string(static_cast<int>(std::round(mat.time_axis[2]))), 0x38BDF8FFu},
      };
    }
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

nlohmann::json serialize_available_params(const tvb_gui::MosaicConfigData& mos) {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& st : mos.available_sweep_params()) {
    arr.push_back({
        {"key", st.key},
        {"description", st.description},
        {"default_val", st.default_val},
        {"lo", st.domain.lo},
        {"hi", st.domain.hi},
    });
  }
  return arr;
}

std::string format_node_indices_compact(const std::vector<int32_t>& sorted_idx) {
  if (sorted_idx.empty()) return "";
  std::string out;
  size_t i = 0;
  while (i < sorted_idx.size()) {
    size_t j = i;
    while (j + 1 < sorted_idx.size() && sorted_idx[j + 1] == sorted_idx[j] + 1) ++j;
    if (!out.empty()) out += ",";
    if (j > i) {
      out += std::to_string(sorted_idx[i]) + ":" + std::to_string(sorted_idx[j] + 1);
    } else {
      out += std::to_string(sorted_idx[i]);
    }
    i = j + 1;
  }
  return out;
}

std::vector<int32_t> parse_node_selector_expr(const std::string& expr_raw,
                                              const tvb_gui::ConnectivityData& conn,
                                              const tvb_gui::MosaicConfigData& base_mos,
                                              const std::string& self_name) {
  const int N = static_cast<int>(conn.number_of_regions);
  std::set<int32_t> picked;
  auto trim_s = [](std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
  };
  auto lower_s = [](std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
  };

  auto infer_hemi_opt = [&](const std::string& raw, int& out_h) -> bool {
    if (raw.empty()) return false;
    const std::string low = lower_s(raw);
    if (low.rfind("lh", 0) == 0 || low.rfind("l_", 0) == 0 || low.rfind("l-", 0) == 0 ||
        low.rfind("left", 0) == 0 || low.find("ctx-lh") != std::string::npos ||
        low.find("_lh") != std::string::npos || low.find("-lh") != std::string::npos ||
        low.find(".lh") != std::string::npos) {
      out_h = 0;
      return true;
    }
    if (low.rfind("rh", 0) == 0 || low.rfind("r_", 0) == 0 || low.rfind("r-", 0) == 0 ||
        low.rfind("right", 0) == 0 || low.find("ctx-rh") != std::string::npos ||
        low.find("_rh") != std::string::npos || low.find("-rh") != std::string::npos ||
        low.find(".rh") != std::string::npos) {
      out_h = 1;
      return true;
    }
    if (raw.size() >= 2 && std::isupper(static_cast<unsigned char>(raw[1])) &&
        low.rfind("region", 0) != 0) {
      if (raw[0] == 'l') { out_h = 0; return true; }
      if (raw[0] == 'r') { out_h = 1; return true; }
    }
    return false;
  };

  auto add_hemi = [&](int target_hemi) {
    for (int i = 0; i < N; ++i) {
      bool match = false;
      if (static_cast<size_t>(i) < conn.hemispheres.size()) {
        match = (conn.hemispheres[static_cast<size_t>(i)] == target_hemi);
      } else {
        int h = 0;
        if (static_cast<size_t>(i) < conn.region_labels.size() &&
            infer_hemi_opt(conn.region_labels[static_cast<size_t>(i)], h)) {
          match = (h == target_hemi);
        } else {
          match = (target_hemi == 0) ? (i < N / 2) : (i >= N / 2);
        }
      }
      if (match) picked.insert(i);
    }
  };

  // Split by ',' or ';'
  std::string cur;
  auto process_token = [&](const std::string& raw_tok) {
    const std::string tok = trim_s(raw_tok);
    if (tok.empty()) return;
    const std::string low = lower_s(tok);
    if (low == "all" || low == "*") {
      for (int i = 0; i < N; ++i) picked.insert(i);
      return;
    }
    if (low == "unassigned" || low == "remaining" || low == "free" || low == "rest") {
      std::set<int32_t> used;
      for (const auto& sn : base_mos.subnets) {
        if (!self_name.empty() && sn.name == self_name) continue;
        for (int32_t ni : sn.node_indices) used.insert(ni);
      }
      for (int i = 0; i < N; ++i) {
        if (!used.count(i)) picked.insert(i);
      }
      return;
    }
    if (low == "left" || low == "lh" || low == "hemi:left") {
      add_hemi(0);
      return;
    }
    if (low == "right" || low == "rh" || low == "hemi:right") {
      add_hemi(1);
      return;
    }
    if (low == "cortical" || low == "cortex" || low == "cort") {
      for (int i = 0; i < N; ++i) {
        const bool is_cort = (static_cast<size_t>(i) < conn.cortical.size())
                                 ? (conn.cortical[static_cast<size_t>(i)] != 0)
                                 : true;
        if (is_cort) picked.insert(i);
      }
      return;
    }
    if (low == "subcortical" || low == "subcort") {
      for (int i = 0; i < N; ++i) {
        const bool is_sub = (static_cast<size_t>(i) < conn.cortical.size()) &&
                            (conn.cortical[static_cast<size_t>(i)] == 0);
        if (is_sub) picked.insert(i);
      }
      return;
    }
    if (low.rfind("label:", 0) == 0 || low.rfind("name:", 0) == 0) {
      const size_t col = tok.find(':');
      const std::string q = lower_s(trim_s(tok.substr(col + 1)));
      if (q.empty()) return;
      for (int i = 0; i < N; ++i) {
        if (static_cast<size_t>(i) < conn.region_labels.size()) {
          if (lower_s(conn.region_labels[static_cast<size_t>(i)]).find(q) != std::string::npos) {
            picked.insert(i);
          }
        }
      }
      return;
    }
    // Strict integer parser using std::from_chars (rejects trailing garbage & overflow)
    auto parse_int_strict = [](const std::string& s, int& out) -> bool {
      if (s.empty()) return false;
      size_t start = (s[0] == '-') ? 1u : 0u;
      if (start >= s.size()) return false;
      for (size_t k = start; k < s.size(); ++k) {
        if (s[k] < '0' || s[k] > '9') return false;
      }
      int v = 0;
      const char* first = s.data();
      const char* last = first + s.size();
      auto fc = std::from_chars(first, last, v);
      if (fc.ec != std::errc{} || fc.ptr != last) return false;
      out = v;
      return true;
    };

    if (tok == "-") {
      throw std::invalid_argument("Invalid node selector token '-'");
    }

    // Slice "a:b"
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      if (tok.find(':', colon + 1) != std::string::npos) {
        throw std::invalid_argument("Invalid slice token '" + tok + "' (expected start:end)");
      }
      const std::string lhs = trim_s(tok.substr(0, colon));
      const std::string rhs = trim_s(tok.substr(colon + 1));
      int a = 0;
      int b = N;
      if (!lhs.empty() && !parse_int_strict(lhs, a)) {
        throw std::invalid_argument("Invalid slice start in node selector '" + tok + "'");
      }
      if (!rhs.empty() && !parse_int_strict(rhs, b)) {
        throw std::invalid_argument("Invalid slice end in node selector '" + tok + "'");
      }
      if (a < 0) a = N + a;
      if (b < 0) b = N + b;
      a = std::clamp(a, 0, N);
      b = std::clamp(b, 0, N);
      for (int i = a; i < b; ++i) picked.insert(i);
      return;
    }

    // Inclusive non-negative numeric range "a-b" (skip region labels like "lh-V1")
    const size_t dash = tok.find('-');
    if (dash != std::string::npos && dash > 0 && tok.find('-', dash + 1) == std::string::npos) {
      const std::string lhs = trim_s(tok.substr(0, dash));
      const std::string rhs = trim_s(tok.substr(dash + 1));
      auto all_ascii_digits = [](const std::string& s) {
        if (s.empty()) return false;
        for (char c : s) if (c < '0' || c > '9') return false;
        return true;
      };
      if (all_ascii_digits(lhs) && all_ascii_digits(rhs)) {
        int a = 0, b = 0;
        if (!parse_int_strict(lhs, a) || !parse_int_strict(rhs, b)) {
          throw std::invalid_argument("Node range out of integer bounds in '" + tok + "'");
        }
        if (a < 0 || b < 0 || a > b) {
          throw std::invalid_argument("Invalid node range '" + tok + "'");
        }
        const int lo = std::clamp(a, 0, N);
        const int hi = std::min(b, N - 1);
        for (int i = lo; i <= hi; ++i) picked.insert(i);
        return;
      }
    }

    // Try single integer index, else match region label substring
    bool looks_like_int = !tok.empty();
    for (size_t k = 0; k < tok.size(); ++k) {
      if (!(tok[k] >= '0' && tok[k] <= '9') && !(k == 0 && tok[k] == '-')) {
        looks_like_int = false;
        break;
      }
    }
    if (looks_like_int) {
      int idx = 0;
      if (!parse_int_strict(tok, idx)) {
        throw std::invalid_argument("Node index out of integer bounds: '" + tok + "'");
      }
      if (idx < 0) idx = N + idx;
      if (idx >= 0 && idx < N) picked.insert(idx);
    } else {
      for (int i = 0; i < N; ++i) {
        if (static_cast<size_t>(i) < conn.region_labels.size() &&
            lower_s(conn.region_labels[static_cast<size_t>(i)]).find(low) != std::string::npos) {
          picked.insert(i);
        }
      }
    }
  };

  for (char c : expr_raw) {
    if (c == ',' || c == ';') {
      process_token(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  process_token(cur);

  return std::vector<int32_t>(picked.begin(), picked.end());
}

nlohmann::json serialize_mosaic_summary(const tvb_gui::MosaicConfigData& mos,
                                        int64_t total_regions = -1) {
  nlohmann::json subs = nlohmann::json::array();
  std::set<int32_t> covered;
  bool has_overlap = false;
  for (size_t i = 0; i < mos.subnets.size(); ++i) {
    const auto& sn = mos.subnets[i];
    for (int32_t ni : sn.node_indices) {
      if (!covered.insert(ni).second) has_overlap = true;
    }
    subs.push_back({
        {"idx", i},
        {"name", sn.name},
        {"model", sn.model_name},
        {"n_nodes", sn.node_indices.size()},
        {"node_spec", format_node_indices_compact(sn.node_indices)},
        {"node_indices", sn.node_indices},
        {"model_params", sn.model_params},
        {"dt", sn.dt},
        {"intra_a", sn.intra_a},
        {"noise_nsig", sn.noise_nsig},
        {"stim_enabled", sn.stim_enabled},
    });
  }
  nlohmann::json projs = nlohmann::json::array();
  for (size_t i = 0; i < mos.inter_projections.size(); ++i) {
    const auto& ip = mos.inter_projections[i];
    projs.push_back({
        {"idx", i},
        {"name", ip.name},
        {"src_subnet", ip.src_subnet},
        {"tgt_subnet", ip.tgt_subnet},
        {"coupling_a", ip.coupling_a},
        {"scale", ip.scale},
    });
  }
  nlohmann::json mons = nlohmann::json::array();
  for (size_t i = 0; i < mos.monitors.size(); ++i) {
    const auto& m = mos.monitors[i];
    mons.push_back({
        {"idx", i},
        {"kind", static_cast<int>(m.kind)},
        {"period", m.period},
        {"is_local", m.is_local},
        {"subnet_idx", m.subnet_idx},
    });
  }
  const int64_t n_cov = static_cast<int64_t>(covered.size());
  const int64_t n_tot = (total_regions > 0) ? total_regions : n_cov;
  const int64_t n_unassigned = std::max<int64_t>(0, n_tot - n_cov);
  return {
      {"title", mos.title},
      {"connectivity_gid", mos.connectivity_gid.is_null() ? "" : mos.connectivity_gid.str()},
      {"simulation_length_ms", mos.simulation_length_ms},
      {"conduction_speed", mos.conduction_speed},
      {"n_regions", n_tot},
      {"covered_nodes", n_cov},
      {"unassigned_nodes", n_unassigned},
      {"has_overlap", has_overlap},
      {"n_subnets", mos.subnets.size()},
      {"n_projections", mos.inter_projections.size()},
      {"n_monitors", mos.monitors.size()},
      {"subnets", std::move(subs)},
      {"inter_projections", std::move(projs)},
      {"monitors", std::move(mons)},
  };
}

std::string normalize_param_key_alias(const std::string& raw) {
  if (raw.empty()) return raw;
  // s<k>.p.<name> -> s<k>.param.<name>
  const size_t ppos = raw.find(".p.");
  if (raw[0] == 's' && ppos != std::string::npos) {
    return raw.substr(0, ppos) + ".param." + raw.substr(ppos + 3);
  }
  // inter<e>.a -> proj<e>.coupling.a ; inter<e>.scale -> proj<e>.coupling.scale
  if (raw.rfind("inter", 0) == 0) {
    const size_t dot = raw.find('.');
    if (dot != std::string::npos) {
      const std::string idx = raw.substr(5, dot - 5);
      const std::string tail = raw.substr(dot + 1);
      if (tail == "a" || tail == "coupling.a") return "proj" + idx + ".coupling.a";
      if (tail == "scale" || tail == "coupling.scale") return "proj" + idx + ".coupling.scale";
    }
  }
  // proj<e>.a -> proj<e>.coupling.a ; proj<e>.scale -> proj<e>.coupling.scale
  if (raw.rfind("proj", 0) == 0) {
    const size_t dot = raw.find('.');
    if (dot != std::string::npos) {
      const std::string idx = raw.substr(4, dot - 4);
      const std::string tail = raw.substr(dot + 1);
      if (tail == "a") return "proj" + idx + ".coupling.a";
      if (tail == "scale") return "proj" + idx + ".coupling.scale";
    }
  }
  // model.<name> -> s0.param.<name>
  if (raw.rfind("model.", 0) == 0) {
    return "s0.param." + raw.substr(6);
  }
  return raw;
}

const tvb_gui::SweepTargetInfo* find_sweep_target_by_key(
    const std::vector<tvb_gui::SweepTargetInfo>& avail,
    const std::string& raw_key) {
  if (raw_key.empty()) return nullptr;
  // 1. Exact key match
  for (const auto& st : avail) {
    if (st.key == raw_key) return &st;
  }
  // 2. Normalized alias match (s0.p.eta -> s0.param.eta, inter0.a -> proj0.coupling.a)
  const std::string norm = normalize_param_key_alias(raw_key);
  if (norm != raw_key) {
    for (const auto& st : avail) {
      if (st.key == norm) return &st;
    }
  }
  // 3. Bare parameter name suffix match (e.g. "eta" -> "s0.param.eta")
  const std::string param_suffix = ".param." + raw_key;
  for (const auto& st : avail) {
    if (st.key.size() >= param_suffix.size() &&
        st.key.compare(st.key.size() - param_suffix.size(), param_suffix.size(), param_suffix) == 0) {
      return &st;
    }
  }
  const std::string dot_suffix = "." + raw_key;
  for (const auto& st : avail) {
    if (st.key.size() >= dot_suffix.size() &&
        st.key.compare(st.key.size() - dot_suffix.size(), dot_suffix.size(), dot_suffix) == 0) {
      return &st;
    }
  }
  return nullptr;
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
  s.description =
      "Auto-import .npz, .zip (TVB Connectivity/Surface/Project), .h5, .csv/.tsv, .npy, .obj, "
      ".txt, or .nii/.nii.gz files into the active project.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"path", "File Path", ParamKind::String, "Path to local file (.npz, .zip, .h5, .csv, .npy, .obj, .nii)", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_data_import_file(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.import_file";
  try {
    require_dao(ctx, "data.import_file");
    std::string path = req.value("path", std::string());
    if (path.empty()) throw std::invalid_argument("data.import_file: 'path' is required (click [file: ...] to browse)");
    if (path.size() >= 2 && path[0] == '~' && (path[1] == '/' || path[1] == '\\')) {
      const char* home = std::getenv("HOME");
      if (!home || !*home) home = std::getenv("USERPROFILE");
      if (home && *home) {
        path = std::string(home) + path.substr(1);
      }
    }
    auto ir = tvb_gui::io::import_file_auto(*ctx.dao, ctx.project_id, path);
    if (!ir.ok) throw std::runtime_error(ir.message);
    res.ok = true;
    res.created_gids = ir.imported_gids;
    res.created_types = ir.imported_types;
    res.summary = ir.message.empty()
                      ? ("Imported " + std::to_string(ir.imported_gids.size()) + " datatype(s) from " + path)
                      : ir.message;
    res.payload = {
        {"path", path},
        {"detected_kind", ir.detected_kind},
        {"gids", ir.imported_gids},
        {"types", ir.imported_types},
    };
    // Emit immediate visual preview for imported Connectivity or TimeSeries
    for (size_t i = 0; i < ir.imported_gids.size(); ++i) {
      const std::string ty = (i < ir.imported_types.size()) ? ir.imported_types[i] : "";
      if (datatype_matches_filter(ty, "Connectivity")) {
        if (auto c = ctx.dao->load_connectivity(ir.imported_gids[i])) {
          const int n = static_cast<int>(c->number_of_regions);
          res.payload["conn_gid"] = c->gid.str();
          res.payload["n_regions"] = n;
          res.scenes.push_back(make_heatmap_scene(
              "conn_weights", c->title + " (" + std::to_string(n) + "x" + std::to_string(n) + ")",
              "Source", "Target", n, n, c->weights, false));
          break;
        }
      } else if (datatype_matches_filter(ty, "TimeSeries")) {
        if (auto ts = ctx.dao->load_timeseries(ir.imported_gids[i])) {
          res.payload["ts_gid"] = ts->gid.str();
          res.payload["shape"] = ts->shape;
          res.scenes.push_back(make_timeseries_scene(*ts));
          break;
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
      {"lesion_node", "Lesion Region (-1=none)", ParamKind::Int, "Zero all edges incident to region index", 0, -1, 512, true, {}, ""},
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
    for (size_t i = 0; i < gids.size(); ++i) {
      if (datatype_matches_filter(types[i], "Connectivity")) {
        if (auto c = ctx.dao->load_connectivity(gids[i])) {
          const int n = static_cast<int>(c->number_of_regions);
          res.scenes.push_back(make_heatmap_scene(
              "conn_weights", c->title + " (" + std::to_string(n) + "x" + std::to_string(n) + ")",
              "Source", "Target", n, n, c->weights, false));
          break;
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

ToolSpec spec_data_load_tvb_dataset() {
  ToolSpec s;
  s.id = "data.load_tvb_dataset";
  s.title = "Load TVB Built-in Dataset (76/66/96/192)";
  s.category = "data";
  s.description =
      "Download (cached locally) and import a standard tvb-data dataset such as the default "
      "76-region human connectome (conn_76), starter_pack (76-region + 16k cortex + EEG), "
      "or 66/96/192-region connectomes.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"dataset", "TVB Dataset", ParamKind::Enum,
       "Standard tvb-data catalog ID (cached locally after first download)",
       "conn_76", 0, 0, false,
       {"conn_76", "starter_pack", "conn_66", "conn_96", "conn_192",
        "surf_16k", "rm_16k_76", "eeg_65", "proj_eeg_65_16k"}, ""},
  };
  return s;
}

ToolResult run_data_load_tvb_dataset(const WorkbenchContext& ctx, const nlohmann::json& req,
                                     const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "data.load_tvb_dataset";
  try {
    require_dao(ctx, "data.load_tvb_dataset");
    std::string ds_id = req.value("dataset", std::string("conn_76"));
    if (ds_id == "cortex_16384") ds_id = "surf_16k";
    std::vector<std::string> gids;
    std::string err;
    std::string ds_name = ds_id;

    if (ds_id == "starter_pack") {
      ds_name = "TVB Starter Pack (76 + 16k Cortex + EEG)";
      if (!tvb_gui::io::download_and_import_starter_pack(
              *ctx.dao, ctx.project_id, &gids, cancel_flag, nullptr, &err)) {
        throw std::runtime_error(err.empty() ? "Starter pack load failed" : err);
      }
    } else {
      const auto& cat = tvb_gui::io::builtin_tvb_data_catalog();
      const tvb_gui::io::CatalogDataset* item = nullptr;
      for (const auto& c : cat) {
        if (c.id == ds_id) {
          item = &c;
          break;
        }
      }
      if (!item) {
        throw std::invalid_argument("Unknown TVB catalog dataset: '" + ds_id + "'");
      }
      ds_name = item->name;
      if (!tvb_gui::io::download_and_import_dataset(
              *ctx.dao, ctx.project_id, *item, &gids, cancel_flag, &err)) {
        throw std::runtime_error(err.empty() ? ("Failed loading " + ds_id) : err);
      }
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
    res.summary = "Loaded " + ds_name + " (" + std::to_string(gids.size()) + " datatype(s))";
    res.payload = {
        {"dataset", ds_id},
        {"name", ds_name},
        {"gids", gids},
        {"types", types},
    };
    for (size_t i = 0; i < gids.size(); ++i) {
      if (datatype_matches_filter(types[i], "Connectivity")) {
        if (auto c = ctx.dao->load_connectivity(gids[i])) {
          const int n = static_cast<int>(c->number_of_regions);
          res.payload["conn_gid"] = c->gid.str();
          res.payload["n_regions"] = n;
          res.summary = "Loaded " + ds_name + " (" + std::to_string(n) + " regions)";
          res.scenes.push_back(make_heatmap_scene(
              "conn_weights", c->title + " (" + std::to_string(n) + "x" + std::to_string(n) + ")",
              "Source", "Target", n, n, c->weights, false));
          break;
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
// 1B. GRANULAR ANATOMY TOOLS (Layer 1)
// ===========================================================================

ToolSpec spec_conn_synthetic() {
  ToolSpec s;
  s.id = "conn.synthetic";
  s.title = "Synthetic Connectivity";
  s.category = "anatomy";
  s.description =
      "Create a synthetic whole-brain Connectivity matrix with configurable region count, "
      "connection density/scale, and conduction speed.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"n_regions", "Regions", ParamKind::Int, "Number of brain regions", 16, 2, 128, true, {}, ""},
      {"density", "Density / Weight Scale", ParamKind::Float, "Synthetic connection weight scale", 0.30, 0.05, 1.0, true, {}, ""},
      {"speed", "Conduction Speed (mm/ms)", ParamKind::Float, "Axonal conduction velocity", 4.0, 1.0, 20.0, true, {}, ""},
      {"title", "Title (optional)", ParamKind::String, "Custom Connectivity title", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_conn_synthetic(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "conn.synthetic";
  try {
    require_dao(ctx, "conn.synthetic");
    const int n_reg = std::clamp(req.value("n_regions", 16), 2, 128);
    const double density = std::clamp(req.value("density", 0.30), 0.05, 1.0);
    const double speed = std::clamp(req.value("speed", 4.0), 1.0, 20.0);
    const std::string custom_title = req.value("title", std::string());

    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(n_reg, density);
    conn.speed = speed;
    if (!custom_title.empty()) conn.title = custom_title;
    conn.configure();

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "SyntheticConnectivity", "4-FINISHED");
    std::string err;
    if (!ctx.dao->store_connectivity(ctx.project_id, conn, op, {}, &err)) {
      throw std::runtime_error("Failed storing synthetic connectivity: " + err);
    }

    res.ok = true;
    res.created_gids = {conn.gid.str()};
    res.created_types = {"Connectivity"};
    res.summary = "Created " + std::to_string(n_reg) + "-region Connectivity '" + conn.title + "'";
    res.payload = {
        {"conn_gid", conn.gid.str()},
        {"n_regions", n_reg},
        {"density", density},
        {"speed", speed},
        {"title", conn.title},
    };
    res.scenes.push_back(make_heatmap_scene(
        "conn_weights", conn.title + " (" + std::to_string(n_reg) + "x" + std::to_string(n_reg) + ")",
        "Source", "Target", n_reg, n_reg, conn.weights, false));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_conn_slice() {
  ToolSpec s;
  s.id = "conn.slice";
  s.title = "Slice Connectivity Subnetwork";
  s.category = "anatomy";
  s.description =
      "Extract a contiguous region submatrix [start_idx, end_idx) from a Connectivity, "
      "optionally zeroing the diagonal and normalizing weights.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Source Connectivity (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"start_idx", "Start Region", ParamKind::Int, "Inclusive start region index", 0, 0, 256, true, {}, ""},
      {"end_idx", "End Region", ParamKind::Int, "Exclusive end region index", 8, 1, 256, true, {}, ""},
      {"zero_diagonal", "Zero Diagonal", ParamKind::Bool, "Set self-connection diagonal weights to zero", true, 0, 1, false, {}, ""},
      {"normalize", "Normalize Mode", ParamKind::Enum, "Weight normalization mode", "none", 0, 0, false, {"none", "tract", "region"}, ""},
      {"title", "Title (optional)", ParamKind::String, "Custom sliced Connectivity title", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_conn_slice(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "conn.slice";
  try {
    require_dao(ctx, "conn.slice");
    const std::string src_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
    auto src_opt = ctx.dao->load_connectivity(src_gid);
    if (!src_opt) throw std::runtime_error("Could not load Connectivity " + src_gid);
    const auto& src = *src_opt;
    const int N = static_cast<int>(src.number_of_regions);
    if (N < 2) throw std::runtime_error("Source Connectivity has fewer than 2 regions");

    const int s_idx = std::clamp(req.value("start_idx", 0), 0, N - 1);
    const int e_idx = std::clamp(req.value("end_idx", 8), s_idx + 1, N);
    const int M = e_idx - s_idx;
    const bool zero_diag = req.value("zero_diagonal", true);
    const std::string norm = req.value("normalize", std::string("none"));
    const std::string custom_title = req.value("title", std::string());

    tvb_gui::ConnectivityData out;
    out.number_of_regions = M;
    out.speed = src.speed;
    out.undirected = src.undirected;
    out.parent_connectivity = src_gid;
    out.weights.assign(static_cast<size_t>(M * M), 0.0);
    out.tract_lengths.assign(static_cast<size_t>(M * M), 0.0);
    out.centres.assign(static_cast<size_t>(M * 3), 0.0);
    out.orientations.assign(static_cast<size_t>(M * 3), 0.0);
    out.areas.assign(static_cast<size_t>(M), 120.0);
    out.cortical.assign(static_cast<size_t>(M), 1);
    out.hemispheres.assign(static_cast<size_t>(M), 0);
    out.region_labels.resize(static_cast<size_t>(M));

    for (int i = 0; i < M; ++i) {
      const int gi = s_idx + i;
      if (static_cast<size_t>(gi * 3 + 2) < src.centres.size()) {
        out.centres[static_cast<size_t>(i * 3 + 0)] = src.centres[static_cast<size_t>(gi * 3 + 0)];
        out.centres[static_cast<size_t>(i * 3 + 1)] = src.centres[static_cast<size_t>(gi * 3 + 1)];
        out.centres[static_cast<size_t>(i * 3 + 2)] = src.centres[static_cast<size_t>(gi * 3 + 2)];
      }
      if (static_cast<size_t>(gi * 3 + 2) < src.orientations.size()) {
        out.orientations[static_cast<size_t>(i * 3 + 0)] = src.orientations[static_cast<size_t>(gi * 3 + 0)];
        out.orientations[static_cast<size_t>(i * 3 + 1)] = src.orientations[static_cast<size_t>(gi * 3 + 1)];
        out.orientations[static_cast<size_t>(i * 3 + 2)] = src.orientations[static_cast<size_t>(gi * 3 + 2)];
      }
      if (static_cast<size_t>(gi) < src.areas.size()) out.areas[static_cast<size_t>(i)] = src.areas[static_cast<size_t>(gi)];
      if (static_cast<size_t>(gi) < src.cortical.size()) out.cortical[static_cast<size_t>(i)] = src.cortical[static_cast<size_t>(gi)];
      if (static_cast<size_t>(gi) < src.hemispheres.size()) out.hemispheres[static_cast<size_t>(i)] = src.hemispheres[static_cast<size_t>(gi)];
      out.region_labels[static_cast<size_t>(i)] =
          (static_cast<size_t>(gi) < src.region_labels.size())
              ? src.region_labels[static_cast<size_t>(gi)]
              : ("R" + std::to_string(gi));

      for (int j = 0; j < M; ++j) {
        const int gj = s_idx + j;
        const size_t src_pos = static_cast<size_t>(gi) * static_cast<size_t>(N) + static_cast<size_t>(gj);
        const size_t dst_pos = static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(j);
        if (src_pos < src.weights.size()) out.weights[dst_pos] = src.weights[src_pos];
        if (src_pos < src.tract_lengths.size()) out.tract_lengths[dst_pos] = src.tract_lengths[src_pos];
      }
    }

    if (zero_diag) {
      for (int i = 0; i < M; ++i) {
        out.weights[static_cast<size_t>(i) * static_cast<size_t>(M) + static_cast<size_t>(i)] = 0.0;
      }
    }
    if (norm == "tract") {
      double max_w = 0.0;
      for (double w : out.weights) max_w = std::max(max_w, std::fabs(w));
      if (max_w > 1e-12) for (double& w : out.weights) w /= max_w;
    } else if (norm == "region") {
      for (int r = 0; r < M; ++r) {
        double rs = 0.0;
        for (int c = 0; c < M; ++c) rs += std::fabs(out.weights[static_cast<size_t>(r * M + c)]);
        if (rs > 1e-12) {
          for (int c = 0; c < M; ++c) out.weights[static_cast<size_t>(r * M + c)] /= rs;
        }
      }
    }

    out.title = custom_title.empty()
                    ? (src.title + "_slice_" + std::to_string(s_idx) + "_" + std::to_string(e_idx))
                    : custom_title;
    out.configure();

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "SliceConnectivity", "4-FINISHED", {src_gid});
    std::string err;
    if (!ctx.dao->store_connectivity(ctx.project_id, out, op, {src_gid}, &err)) {
      throw std::runtime_error("Failed storing sliced connectivity: " + err);
    }

    res.ok = true;
    res.created_gids = {out.gid.str()};
    res.created_types = {"Connectivity"};
    res.summary = "Sliced Connectivity [" + std::to_string(s_idx) + ".." + std::to_string(e_idx) +
                  ") (" + std::to_string(M) + " regions)";
    res.payload = {
        {"conn_gid", out.gid.str()},
        {"parent_gid", src_gid},
        {"start_idx", s_idx},
        {"end_idx", e_idx},
        {"n_regions", M},
        {"title", out.title},
    };
    res.scenes.push_back(make_heatmap_scene(
        "conn_slice_weights", out.title + " (" + std::to_string(M) + "x" + std::to_string(M) + ")",
        "Source", "Target", M, M, out.weights, false));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_surface_synthetic() {
  ToolSpec s;
  s.id = "surface.synthetic";
  s.title = "Synthetic Cortical Surface";
  s.category = "anatomy";
  s.description =
      "Create a synthetic spherical cortical Surface mesh and, if a Connectivity is available, "
      "a matching RegionMapping.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"conn_gid", "Connectivity (optional)", ParamKind::DatatypeRef, "Optional Connectivity for RegionMapping", "", 0, 0, false, {}, "Connectivity"},
      {"lat_steps", "Latitude Steps", ParamKind::Int, "Sphere latitude subdivisions", 10, 6, 24, true, {}, ""},
      {"lon_steps", "Longitude Steps", ParamKind::Int, "Sphere longitude subdivisions", 16, 8, 32, true, {}, ""},
      {"radius_mm", "Radius (mm)", ParamKind::Float, "Sphere radius in millimeters", 65.0, 30.0, 120.0, true, {}, ""},
  };
  return s;
}

ToolResult run_surface_synthetic(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "surface.synthetic";
  try {
    require_dao(ctx, "surface.synthetic");
    const int lat = std::clamp(req.value("lat_steps", 10), 6, 24);
    const int lon = std::clamp(req.value("lon_steps", 16), 8, 32);
    const double rad = std::clamp(req.value("radius_mm", 65.0), 30.0, 120.0);

    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(lat, lon, rad);
    const int64_t op = ctx.dao->register_operation(ctx.project_id, "SyntheticSurface", "4-FINISHED");
    std::string err;
    if (!ctx.dao->store_surface(ctx.project_id, surf, op, {}, &err)) {
      throw std::runtime_error("Failed storing synthetic surface: " + err);
    }

    res.created_gids.push_back(surf.gid.str());
    res.created_types.push_back("Surface");

    std::string cgid = resolve_gid_optional(
        *ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
    std::string rm_gid;
    if (!cgid.empty()) {
      if (auto conn = ctx.dao->load_connectivity(cgid)) {
        if (conn->number_of_regions > 0) {
          const int64_t n_reg = conn->number_of_regions;
          tvb_gui::RegionMappingData rm;
          rm.title = "RegionMapping_" + std::to_string(n_reg);
          rm.connectivity_gid = conn->gid;
          rm.surface_gid = surf.gid;
          rm.array_data.resize(static_cast<size_t>(surf.number_of_vertices), 0);
          const bool has_centres = (conn->centres.size() == static_cast<size_t>(n_reg * 3));
          for (int64_t v = 0; v < surf.number_of_vertices; ++v) {
            if (has_centres && static_cast<size_t>(v * 3 + 2) < surf.vertices.size()) {
              const double vx = surf.vertices[static_cast<size_t>(v * 3 + 0)];
              const double vy = surf.vertices[static_cast<size_t>(v * 3 + 1)];
              const double vz = surf.vertices[static_cast<size_t>(v * 3 + 2)];
              int64_t best_r = 0;
              double best_d2 = std::numeric_limits<double>::infinity();
              for (int64_t r = 0; r < n_reg; ++r) {
                const double dx = vx - conn->centres[static_cast<size_t>(r * 3 + 0)];
                const double dy = vy - conn->centres[static_cast<size_t>(r * 3 + 1)];
                const double dz = vz - conn->centres[static_cast<size_t>(r * 3 + 2)];
                const double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                  best_d2 = d2;
                  best_r = r;
                }
              }
              rm.array_data[static_cast<size_t>(v)] = best_r;
            } else {
              rm.array_data[static_cast<size_t>(v)] = v % n_reg;
            }
          }
          if (ctx.dao->store_region_mapping(ctx.project_id, rm, op, {cgid, surf.gid.str()}, &err)) {
            rm_gid = rm.gid.str();
            res.created_gids.push_back(rm_gid);
            res.created_types.push_back("RegionMapping");
          }
        }
      }
    }

    res.ok = true;
    res.summary = "Created Surface (" + std::to_string(surf.number_of_vertices) + " verts, " +
                  std::to_string(surf.number_of_triangles) + " tris)" +
                  (rm_gid.empty() ? "" : " + RegionMapping");
    res.payload = {
        {"surf_gid", surf.gid.str()},
        {"rm_gid", rm_gid},
        {"conn_gid", cgid},
        {"n_vertices", surf.number_of_vertices},
        {"n_triangles", surf.number_of_triangles},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_surface_geodesic_coupling() {
  ToolSpec s;
  s.id = "surface.geodesic_coupling";
  s.title = "Surface Geodesic Local Coupling";
  s.category = "anatomy";
  s.description =
      "Compute exact Mitchell-Mount-Papadimitriou geodesic distances on a cortical "
      "Surface mesh via tvb::gdist and evaluate a local spatial coupling kernel K(d).";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"surface_gid", "Surface Mesh (optional)", ParamKind::DatatypeRef, "Optional Surface mesh (synthetic sphere if empty)", "", 0, 0, false, {}, "Surface"},
      {"seed_vertex", "Seed Vertex Index", ParamKind::Int, "Source vertex index for geodesic wave propagation", 0, 0, 100000, true, {}, ""},
      {"max_distance_mm", "Max Distance (mm)", ParamKind::Float, "Cutoff propagation distance in mm (0 = full mesh)", 60.0, 0.0, 500.0, true, {}, ""},
      {"kernel_kind", "Local Kernel", ParamKind::Enum, "Local connectivity kernel shape", "MexicanHat", 0, 0, false,
       {"MexicanHat", "Gaussian", "Exponential"}, ""},
      {"sigma_exc_mm", "Excitatory Sigma (mm)", ParamKind::Float, "Spatial spread of excitation", 10.0, 0.5, 100.0, true, {}, ""},
      {"sigma_inh_mm", "Inhibitory Sigma (mm)", ParamKind::Float, "Spatial spread of inhibition (MexicanHat)", 22.0, 1.0, 150.0, true, {}, "",
       false, "kernel_kind", {"MexicanHat"}, false},
      {"inh_ratio", "Inhibition Ratio", ParamKind::Float, "Relative inhibition amplitude (MexicanHat)", 0.5, 0.0, 3.0, true, {}, "",
       false, "kernel_kind", {"MexicanHat"}, false},
  };
  return s;
}

ToolResult run_surface_geodesic_coupling(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "surface.geodesic_coupling";
  try {
    const std::string requested_surf_gid = req.value("surface_gid", std::string());
    tvb_gui::SurfaceData surf;
    std::string used_surf_gid;
    if (ctx.dao && ctx.project_id > 0) {
      used_surf_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, requested_surf_gid, "Surface");
      if (!used_surf_gid.empty()) {
        if (auto loaded = ctx.dao->load_surface(used_surf_gid)) {
          surf = std::move(*loaded);
        } else {
          used_surf_gid.clear();
        }
      }
    }
    if (surf.number_of_vertices <= 0 || surf.number_of_triangles <= 0 ||
        surf.vertices.size() < static_cast<size_t>(surf.number_of_vertices * 3) ||
        surf.triangles.size() < static_cast<size_t>(surf.number_of_triangles * 3)) {
      surf = tvb_gui::SurfaceData::make_synthetic_sphere(12, 18, 65.0);
      used_surf_gid.clear();
    }

    const int n_verts = static_cast<int>(surf.number_of_vertices);
    const int seed_v = std::clamp(req.value("seed_vertex", 0), 0, std::max(0, n_verts - 1));
    const double max_dist_req = std::max(0.0, req.value("max_distance_mm", 60.0));
    const double max_dist = (max_dist_req > 0.0) ? max_dist_req : tvb::gdist::GEODESIC_INF;
    const std::string kernel_kind = req.value("kernel_kind", std::string("MexicanHat"));
    const double sigma_exc = std::max(0.5, req.value("sigma_exc_mm", 10.0));
    const double sigma_inh = std::max(1.0, req.value("sigma_inh_mm", 22.0));
    const double inh_ratio = std::max(0.0, req.value("inh_ratio", 0.5));

    std::vector<int32_t> tris_i32(static_cast<size_t>(surf.number_of_triangles * 3));
    for (size_t i = 0; i < tris_i32.size(); ++i) {
      tris_i32[i] = static_cast<int32_t>(surf.triangles[i]);
    }
    tvb::gdist::GeodesicMesh mesh(
        surf.vertices.data(),
        static_cast<size_t>(surf.number_of_vertices),
        tris_i32.data(),
        static_cast<size_t>(surf.number_of_triangles),
        !surf.zero_based_triangles);

    const int32_t src = static_cast<int32_t>(seed_v);
    const auto dists = tvb::gdist::compute_gdist(mesh, &src, 1, nullptr, 0, false, max_dist);

    auto eval_kernel = [&](double d) -> double {
      if (kernel_kind == "Gaussian") {
        return std::exp(-0.5 * (d / sigma_exc) * (d / sigma_exc));
      }
      if (kernel_kind == "Exponential") {
        return std::exp(-d / sigma_exc);
      }
      // MexicanHat
      return std::exp(-0.5 * (d / sigma_exc) * (d / sigma_exc)) -
             inh_ratio * std::exp(-0.5 * (d / sigma_inh) * (d / sigma_inh));
    };

    size_t n_reached = 0;
    double d_max_reached = 0.0;
    double d_sum = 0.0;
    std::vector<double> reached_dists;
    std::vector<double> kernel_vals;
    reached_dists.reserve(dists.size());
    for (double d : dists) {
      if (std::isfinite(d)) {
        ++n_reached;
        d_max_reached = std::max(d_max_reached, d);
        d_sum += d;
        reached_dists.push_back(d);
        kernel_vals.push_back(eval_kernel(d));
      }
    }
    const double d_mean = n_reached > 0 ? (d_sum / static_cast<double>(n_reached)) : 0.0;

    // Scene 1: Analytical local coupling kernel K(d)
    const double plot_d_max = (max_dist_req > 0.0) ? max_dist_req : std::max(10.0, d_max_reached);
    const int n_curve = 80;
    std::vector<double> curve_d(n_curve), curve_k(n_curve);
    double k_min = 0.0, k_max = 1.0;
    for (int i = 0; i < n_curve; ++i) {
      const double d = plot_d_max * static_cast<double>(i) / static_cast<double>(n_curve - 1);
      curve_d[i] = d;
      curve_k[i] = eval_kernel(d);
      k_min = std::min(k_min, curve_k[i]);
      k_max = std::max(k_max, curve_k[i]);
    }
    Plot2DScene kern_sc;
    kern_sc.id = "surface_geodesic_kernel";
    kern_sc.title = "Local Coupling Kernel K(d): " + kernel_kind;
    kern_sc.tab_label = "Kernel K(d)";
    kern_sc.x_label = "Geodesic Distance d (mm)";
    kern_sc.y_label = "Coupling Weight K(d)";
    kern_sc.x_min = 0.0;
    kern_sc.x_max = plot_d_max;
    kern_sc.y_min = k_min - 0.1 * std::max(0.2, k_max - k_min);
    kern_sc.y_max = k_max + 0.15 * std::max(0.2, k_max - k_min);
    kern_sc.polylines.push_back({kernel_kind, curve_d, curve_k, 0x38BDF8FFu, false, 2.2f});
    kern_sc.polylines.push_back({"Zero", {0.0, plot_d_max}, {0.0, 0.0}, 0x64748BFFu, true, 1.0f});
    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf),
                  "seed=%d | reached=%zu/%d | mean_d=%.1fmm | max_d=%.1fmm",
                  seed_v, n_reached, n_verts, d_mean, d_max_reached);
    char md_buf[24], mx_buf[24];
    std::snprintf(md_buf, sizeof(md_buf), "%.1f mm", d_mean);
    std::snprintf(mx_buf, sizeof(mx_buf), "%.1f mm", d_max_reached);
    kern_sc.badges = {
        {"Seed", std::to_string(seed_v), 0x38BDF8FFu},
        {"Reached", std::to_string(n_reached) + "/" + std::to_string(n_verts), 0x22C55EFFu},
        {"Mean d", md_buf, 0xF59E0BFFu},
        {"Max d", mx_buf, 0xA855F7FFu},
    };
    res.scenes.push_back(std::move(kern_sc));

    // Scene 2: Geodesic distance histogram from seed vertex
    const int n_bins = 20;
    std::vector<double> bin_x(n_bins, 0.0), bin_y(n_bins, 0.0);
    const double bw = std::max(1e-6, plot_d_max / static_cast<double>(n_bins));
    for (int b = 0; b < n_bins; ++b) bin_x[b] = (b + 0.5) * bw;
    for (double d : reached_dists) {
      int idx = std::clamp(static_cast<int>(d / bw), 0, n_bins - 1);
      bin_y[idx] += 1.0;
    }
    double max_c = 1.0;
    for (double c : bin_y) max_c = std::max(max_c, c);
    Plot2DScene hist_sc;
    hist_sc.id = "surface_geodesic_dist_hist";
    hist_sc.title = "Geodesic Distance Distribution (mm)";
    hist_sc.tab_label = "Distance Hist";
    hist_sc.badges = {
        {"Reached", std::to_string(n_reached) + "/" + std::to_string(n_verts), 0x22C55EFFu},
        {"Mean d", md_buf, 0xF59E0BFFu},
    };
    hist_sc.x_label = "Geodesic Distance (mm)";
    hist_sc.y_label = "Vertex Count";
    hist_sc.x_min = 0.0;
    hist_sc.x_max = plot_d_max;
    hist_sc.y_min = 0.0;
    hist_sc.y_max = max_c * 1.15;
    hist_sc.polylines.push_back({"Vertices", bin_x, bin_y, 0x22C55EFFu, false, 2.2f});
    res.scenes.push_back(std::move(hist_sc));

    std::string scalar_map_gid;
    if (ctx.dao && ctx.project_id > 0 && n_verts > 0) {
      tvb_gui::MatrixAnalysisData smat;
      smat.gid = tvb_gui::Uuid::generate();
      smat.analysis_kind = "SurfaceScalarMap";
      smat.title = "Geodesic Map (" + kernel_kind + ", seed=" + std::to_string(seed_v) + ")";
      smat.shape = {2, n_verts};
      smat.array_data.assign(static_cast<size_t>(2 * n_verts), 0.0);
      for (int vi = 0; vi < n_verts; ++vi) {
        const double d = dists[static_cast<size_t>(vi)];
        const double df = std::isfinite(d) ? d : plot_d_max;
        smat.array_data[static_cast<size_t>(vi)] = df;
        smat.array_data[static_cast<size_t>(n_verts + vi)] = std::isfinite(d) ? eval_kernel(d) : 0.0;
      }
      smat.labels = {"Geodesic Distance (mm)", "Coupling Kernel K(d)"};
      if (!used_surf_gid.empty()) smat.source_gid = tvb_gui::Uuid::from_string(used_surf_gid);
      const int64_t op = ctx.dao->register_operation(
          ctx.project_id, "SurfaceGeodesicCoupling", "4-FINISHED",
          used_surf_gid.empty() ? std::vector<std::string>{} : std::vector<std::string>{used_surf_gid});
      if (ctx.dao->store_matrix_analysis(ctx.project_id, smat, op,
                                         used_surf_gid.empty() ? std::vector<std::string>{}
                                                               : std::vector<std::string>{used_surf_gid})) {
        scalar_map_gid = smat.gid.str();
        res.created_gids.push_back(scalar_map_gid);
        res.created_types.push_back("SurfaceScalarMap");
      }
    }

    res.ok = true;
    res.summary = "Geodesic coupling (" + kernel_kind + "): " + sbuf;
    res.payload = {
        {"surface_gid", used_surf_gid},
        {"scalar_map_gid", scalar_map_gid},
        {"synthetic_fallback", used_surf_gid.empty()},
        {"n_vertices", n_verts},
        {"n_triangles", surf.number_of_triangles},
        {"seed_vertex", seed_v},
        {"n_reached", n_reached},
        {"mean_distance_mm", d_mean},
        {"max_distance_mm", d_max_reached},
        {"kernel_kind", kernel_kind},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 1B-2. STANDALONE NEURAL MASS REGIME CONFIGURATION (Reusable Across Sessions)
// ===========================================================================

ToolSpec spec_model_configure() {
  ToolSpec s;
  s.id = "model.configure";
  s.title = "Configure Neural Mass Regime";
  s.category = "dynamics";
  s.description =
      "Configure a named, reusable neural mass dynamical regime (model + parameters), "
      "preview its single-node waveform via C++ Brain-IR, and save it to Project Data "
      "so any subnetwork in this or another session can bind it by name.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"preset", "Literature Preset", ParamKind::Enum, "Optional curated dynamical regime seed (overrides default model/params when != custom)",
       "custom", 0, 0, false,
       {"custom", "MPR_Bistable", "MPR_Oscillatory", "SupHopf_Critical",
        "G2D_Alpha", "Epileptor_Seizure", "JansenRit_Alpha", "WilsonCowan_Gamma"}, ""},
      {"label", "Regime Label", ParamKind::String, "Human name for this dynamical regime (e.g. MPR_Bistable, Thalamus_Alpha)", "", 0, 0, false, {}, ""},
      {"model", "Neural Mass Model", ParamKind::Enum, "TVB neural mass model", "MontbrioPazoRoxin", 0, 0, false, builtin_model_names(), ""},
      {"dyn_range", "Import From Regime/PhasePlane (optional)", ParamKind::DatatypeRef, "Optional upstream DynamicsRange or saved DynamicalRegime to seed from", "", 0, 0, false, {}, "DynamicsRange"},
      {"dt", "Time Step (ms)", ParamKind::Float, "Single-node preview & default subnetwork integration step", 0.2, 0.01, 5.0, true, {}, ""},
      {"preview_ms", "Preview Duration (ms)", ParamKind::Float, "Duration of single-node waveform preview", 120.0, 10.0, 2000.0, true, {}, ""},
      {"noise_nsig", "Noise (nsig)", ParamKind::Float, "Additive Gaussian noise amplitude", 0.001, 0.0, 0.5, true, {}, ""},
  };
  return s;
}

ToolResult run_model_configure(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "model.configure";
  try {
    struct RegimePresetDef {
      const char* id;
      const char* model;
      nlohmann::json params;
      double dt;
      double nsig;
    };
    static const std::vector<RegimePresetDef> kPresets = {
        {"MPR_Bistable", "MontbrioPazoRoxin", {{"tau", 1.0}, {"Delta", 1.0}, {"eta", -5.0}, {"J", 15.0}, {"I", 0.0}}, 0.2, 0.001},
        {"MPR_Oscillatory", "MontbrioPazoRoxin", {{"tau", 1.0}, {"Delta", 1.0}, {"eta", -2.5}, {"J", 15.0}, {"I", 0.0}}, 0.2, 0.001},
        {"SupHopf_Critical", "SupHopf", {{"a", -0.02}, {"omega", 0.06283}}, 0.5, 0.005},
        {"G2D_Alpha", "Generic2dOscillator", {{"tau", 1.0}, {"a", 0.0}, {"b", -2.0}, {"c", 0.0}, {"d", 0.02}, {"e", 3.0}, {"f", 1.0}, {"g", 0.0}, {"I", 0.0}}, 0.5, 0.001},
        {"Epileptor_Seizure", "Epileptor", {{"x0", -1.6}, {"Iext", 3.1}, {"Iext2", 0.45}}, 0.2, 0.001},
        {"JansenRit_Alpha", "JansenRit", {{"A", 3.25}, {"B", 22.0}, {"v0", 6.0}, {"mu", 0.22}}, 0.5, 0.001},
        {"WilsonCowan_Gamma", "WilsonCowan", {{"c_ee", 16.0}, {"c_ei", 12.0}, {"c_ie", 15.0}, {"c_ii", 3.0}, {"P", 1.25}, {"Q", 0.0}}, 0.5, 0.001},
    };

    const std::string preset_id = req.value("preset", std::string("custom"));
    const RegimePresetDef* preset_def = nullptr;
    if (!preset_id.empty() && preset_id != "custom") {
      for (const auto& pr : kPresets) {
        if (preset_id == pr.id) {
          preset_def = &pr;
          break;
        }
      }
    }

    std::string model_name = preset_def ? std::string(preset_def->model)
                                        : req.value("model", std::string("MontbrioPazoRoxin"));
    const bool has_dyn = req.contains("dyn_range") && req["dyn_range"].is_object();
    if (!preset_def && has_dyn) {
      const std::string dm = req["dyn_range"].value("model", std::string());
      // Only adopt upstream model if caller didn't override away from default or matches
      if (!dm.empty() && (!req.contains("model") || model_name == "MontbrioPazoRoxin")) {
        model_name = dm;
      }
    }

    const auto* cat = tvb_gui::find_model_catalog_entry(model_name);
    if (!cat) {
      throw std::invalid_argument("model.configure: unknown neural mass model '" + model_name + "'");
    }

    // Merge catalog defaults <- preset params <- upstream dyn_range.params <- explicit req.params
    nlohmann::json merged = nlohmann::json::object();
    for (const auto& mp : cat->params) merged[mp.name] = mp.default_val;
    if (preset_def && preset_def->params.is_object()) {
      for (auto it = preset_def->params.begin(); it != preset_def->params.end(); ++it) {
        if (it.value().is_number() && merged.contains(it.key())) merged[it.key()] = it.value().get<double>();
      }
    }
    if (!preset_def && has_dyn && req["dyn_range"].contains("params") && req["dyn_range"]["params"].is_object()) {
      for (auto it = req["dyn_range"]["params"].begin(); it != req["dyn_range"]["params"].end(); ++it) {
        if (it.value().is_number() && merged.contains(it.key())) {
          merged[it.key()] = it.value().get<double>();
        }
      }
    }
    if (req.contains("params") && req["params"].is_object()) {
      for (auto it = req["params"].begin(); it != req["params"].end(); ++it) {
        if (it.value().is_number() && merged.contains(it.key())) merged[it.key()] = it.value().get<double>();
      }
    }

    std::string label = req.value("label", std::string());
    if (label.empty()) label = preset_def ? std::string(preset_def->id) : (model_name + "_regime");
    double req_dt = req.value("dt", 0.2);
    if (!std::isfinite(req_dt) || req_dt <= 0.0 ||
        (preset_def && std::fabs(req_dt - 0.2) < 1e-12)) {
      req_dt = preset_def ? preset_def->dt : 0.2;
    } else if (!preset_def && has_dyn && std::fabs(req_dt - 0.2) < 1e-12 &&
               req["dyn_range"].contains("dt") && req["dyn_range"]["dt"].is_number() &&
               std::isfinite(req["dyn_range"]["dt"].get<double>()) &&
               req["dyn_range"]["dt"].get<double>() > 0.0) {
      req_dt = req["dyn_range"]["dt"].get<double>();
    }
    const double dt = std::clamp(req_dt, 0.01, 5.0);
    const double preview_ms = std::clamp(req.value("preview_ms", 120.0), 10.0, 2000.0);
    double req_nsig = req.value("noise_nsig", 0.001);
    if (!std::isfinite(req_nsig) || req_nsig < 0.0 ||
        (preset_def && std::fabs(req_nsig - 0.001) < 1e-12)) {
      req_nsig = preset_def ? preset_def->nsig : 0.001;
    } else if (!preset_def && has_dyn && std::fabs(req_nsig - 0.001) < 1e-12 &&
               req["dyn_range"].contains("noise_nsig") && req["dyn_range"]["noise_nsig"].is_number() &&
               std::isfinite(req["dyn_range"]["noise_nsig"].get<double>()) &&
               req["dyn_range"]["noise_nsig"].get<double>() >= 0.0) {
      req_nsig = req["dyn_range"]["noise_nsig"].get<double>();
    }
    const double nsig = std::clamp(req_nsig, 0.0, 0.5);

    // Fast 1-node C++ Brain-IR preview simulation across state variables (up to 4)
    const auto* minfo = tvb::ir::ModelRegistry::instance().find_by_name(model_name);
    Plot2DScene sc;
    sc.id = "regime_preview";
    sc.title = label + " (" + model_name + ") — 1-Node Preview";
    sc.x_label = "Time (ms)";
    sc.y_label = "State";
    if (minfo && minfo->n_svar > 0) {
      const int n_sv = std::min(4, minfo->n_svar);
      tvb::ir::NetworkSpec net;
      tvb::ir::SubnetSpec sn;
      sn.name = "node0";
      sn.model_name = model_name;
      sn.n_nodes = 1;
      sn.n_modes = minfo->n_modes;
      sn.dt = dt;
      sn.integrator = (nsig > 0.0) ? tvb::ir::IntegratorKind::HeunStochastic
                                   : tvb::ir::IntegratorKind::Heun;
      if (nsig > 0.0) {
        sn.noise.kind = tvb::ir::NoiseKind::Additive;
        sn.noise.seed = 42ULL;
        sn.noise.nsig = {static_cast<float>(nsig)};
      }
      sn.params.resize(minfo->parm_names.size(), 0.0f);
      for (size_t pi = 0; pi < minfo->parm_names.size(); ++pi) {
        const std::string& pn = minfo->parm_names[pi];
        if (merged.contains(pn) && merged[pn].is_number()) {
          sn.params[pi] = static_cast<float>(merged[pn].get<double>());
        }
      }
      if (minfo->derived_size > 0 &&
          static_cast<int>(cat->default_derived.size()) == minfo->derived_size) {
        sn.derived_data = cat->default_derived;
      }
      for (int v = 0; v < n_sv; ++v) {
        sn.voi_specs.push_back(tvb::ir::VoiTerm{tvb::ir::VoiOp::Select, v, 0});
      }
      sn.node_indices = {0};
      net.subnets.push_back(std::move(sn));

      tvb::ir::MonitorSpec ms;
      ms.kind = tvb::ir::MonitorKind::TemporalAverage;
      ms.scope = tvb::ir::MonitorScope::Local;
      ms.subnet_idx = 0;
      ms.period = std::max(1, static_cast<int>(std::ceil(preview_ms / (300.0 * dt)))) * dt;
      for (int v = 0; v < n_sv; ++v) ms.voi_indices.push_back(v);

      try {
        auto cnet = tvb::ir::compile_network(net);
        auto plan = tvb::ir::plan_monitors(cnet, {ms});
        tvb::ir::IrRunner runner(cnet, plan);
        const int total_steps = std::max(2, static_cast<int>(std::llround(preview_ms / dt)));
        runner.advance(total_steps);
        runner.finalize_partial_tails();
        auto chunks = runner.drain();
        if (!chunks.empty() && chunks[0].n_emit >= 2) {
          const auto& data = chunks[0].data;
          const int n_emit = chunks[0].n_emit;
          const int n_v = plan->monitors[0].n_voi;
          const int n_m = std::max(1, minfo->n_modes);
          const double sample_dt = static_cast<double>(std::max(1, plan->monitors[0].istep)) * dt;
          static constexpr uint32_t kCols[4] = {0x38BDF8FFu, 0x22C55EFFu, 0xF59E0BFFu, 0xC084FCFFu};
          double ymin = std::numeric_limits<double>::infinity();
          double ymax = -std::numeric_limits<double>::infinity();
          for (int v = 0; v < std::min(n_v, 4); ++v) {
            PlotPolyline pl;
            pl.label = (static_cast<size_t>(v) < minfo->svar_names.size())
                           ? minfo->svar_names[static_cast<size_t>(v)]
                           : ("sv" + std::to_string(v));
            pl.color_rgba = kCols[v % 4];
            pl.width = 1.8f;
            for (int t = 0; t < n_emit; ++t) {
              const size_t idx = static_cast<size_t>((t * n_v + v) * n_m);
              if (idx >= data.size()) break;
              const double yv = static_cast<double>(data[idx]);
              if (!std::isfinite(yv)) continue;
              pl.xs.push_back(t * sample_dt);
              pl.ys.push_back(yv);
              ymin = std::min(ymin, yv);
              ymax = std::max(ymax, yv);
            }
            if (pl.xs.size() >= 2u) sc.polylines.push_back(std::move(pl));
          }
          sc.x_min = 0.0;
          sc.x_max = std::max(1.0, (n_emit - 1) * sample_dt);
          if (!std::isfinite(ymin) || ymax <= ymin) {
            sc.y_min = -1.0;
            sc.y_max = 1.0;
          } else {
            const double pad = 0.1 * (ymax - ymin);
            sc.y_min = ymin - pad;
            sc.y_max = ymax + pad;
          }
        }
      } catch (...) {
        // Fallback silently if model requires special derived state
      }
    }

    nlohmann::json dr = {
        {"kind", "regime"},
        {"label", label},
        {"model", model_name},
        {"params", merged},
        {"dt", dt},
        {"noise_nsig", nsig},
    };

    res.ok = true;
    res.created_types = {"DynamicsRange"};
    if (ctx.dao != nullptr && ctx.project_id > 0) {
      std::string regime_gid;
      std::string store_err;
      if (ctx.dao->store_json_artifact(ctx.project_id, "DynamicalRegime", label,
                                       "[" + model_name + "]", dr.dump(2), &regime_gid,
                                       /*upsert_by_title=*/true, 0, {}, &store_err)) {
        dr["regime_gid"] = regime_gid;
        res.created_gids = {regime_gid};
        res.created_types = {"DynamicalRegime"};
      } else {
        std::fprintf(stderr, "model.configure: failed storing DynamicalRegime '%s': %s\n",
                     label.c_str(), store_err.c_str());
      }
    }

    char dt_buf[32];
    std::snprintf(dt_buf, sizeof(dt_buf), "%.3g", dt);
    res.summary = "Regime '" + label + "' (" + model_name + ", " +
                  std::to_string(merged.size()) + " params, dt=" +
                  std::string(dt_buf) + "ms)";
    res.payload = {
        {"label", label},
        {"model", model_name},
        {"params", merged},
        {"dynamics_range", std::move(dr)},
    };
    if (!sc.polylines.empty()) res.scenes.push_back(std::move(sc));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 1C. INCREMENTAL IMMUTABLE MOSAIC ASSEMBLY TOOLS (Layer 3)
// ===========================================================================

ToolSpec spec_mosaic_add_subnetwork() {
  ToolSpec s;
  s.id = "mosaic.add_subnetwork";
  s.title = "Add Mosaic Subnetwork";
  s.category = "mosaic";
  s.description =
      "Create or immutably clone a MosaicNetwork and append/update a SubnetworkConfig "
      "with model, node slice, integrator, coupling, and optional DynamicsRange parameters.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Base Mosaic (optional)", ParamKind::DatatypeRef, "Base MosaicNetwork to extend (empty = create new)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity backing this Mosaic", "", 0, 0, false, {}, "Connectivity"},
      {"dyn_range", "Dynamics Range (optional)", ParamKind::DatatypeRef, "Optional DynamicsRange to inherit model & params when apply_dyn=true", "", 0, 0, false, {}, "DynamicsRange"},
      {"name", "Subnetwork Name", ParamKind::String, "Subnetwork name (empty = auto: cortex, thalamus, subnet_N)", "", 0, 0, false, {}, ""},
      {"model", "Neural Mass Model", ParamKind::Enum, "TVB neural mass model", "Generic2dOscillator", 0, 0, false, builtin_model_names(), ""},
      {"nodes", "Node Selection", ParamKind::String, "Node selector: empty=start:end, 'all', 'unassigned', 'left', 'right', 'cortical', 'subcortical', 'label:PFC', or '0:12,38:42'", "", 0, 0, false, {}, ""},
      {"node_start", "Node Start", ParamKind::Int, "Inclusive start region index (used when 'nodes' is empty)", 0, 0, 512, true, {}, ""},
      {"node_end", "Node End (-1=all)", ParamKind::Int, "Exclusive end region index (-1 = all regions; used when 'nodes' is empty)", -1, -1, 512, true, {}, ""},
      {"dt", "Time Step (ms)", ParamKind::Float, "Subnetwork integration step", 0.5, 0.05, 5.0, true, {}, ""},
      {"intra_a", "Intra Coupling (a)", ParamKind::Float, "Intra-subnetwork linear coupling strength", 0.15, 0.0, 5.0, true, {}, ""},
      {"noise_nsig", "Noise (nsig)", ParamKind::Float, "Additive Gaussian noise amplitude", 0.001, 0.0, 0.5, true, {}, ""},
      {"length_ms", "Sim Length (ms)", ParamKind::Float, "Simulation duration in milliseconds", 200.0, 20.0, 10000.0, true, {}, ""},
      {"apply_dyn", "Apply Bound Regime", ParamKind::Bool, "Inherit model and parameters from bound DynamicalRegime / DynamicsRange", true, 0, 1, false, {}, ""},
  };
  return s;
}

ToolResult run_mosaic_add_subnetwork(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.add_subnetwork";
  try {
    require_dao(ctx, "mosaic.add_subnetwork");
    const std::string explicit_mos_gid = req.value("mosaic_gid", std::string());
    const std::string explicit_conn_gid = req.value("conn_gid", std::string());
    std::optional<tvb_gui::MosaicConfigData> base_mos;
    if (!explicit_mos_gid.empty()) {
      base_mos = ctx.dao->load_mosaic(explicit_mos_gid);
    }

    std::string conn_gid = explicit_conn_gid;
    if (conn_gid.empty() && base_mos && !base_mos->connectivity_gid.is_null()) {
      conn_gid = base_mos->connectivity_gid.str();
    }
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);
    const int N = static_cast<int>(conn_opt->number_of_regions);
    if (N < 1) throw std::runtime_error("Connectivity has 0 regions");

    const double length_ms = std::clamp(req.value("length_ms", 200.0), 20.0, 10000.0);

    tvb_gui::MosaicConfigData mos;
    std::vector<std::string> inputs;
    // Clone base_mos only when it references the same Connectivity (avoid stale cross-connectivity mosaics)
    const bool reuse_base = base_mos.has_value() &&
                            (base_mos->connectivity_gid.is_null() ||
                             base_mos->connectivity_gid == conn_opt->gid);
    if (reuse_base) {
      mos = *base_mos;
      mos.gid = tvb_gui::Uuid::generate();
      if (mos.connectivity_gid.is_null()) mos.connectivity_gid = conn_opt->gid;
      if (req.contains("length_ms") && std::fabs(length_ms - 200.0) > 1e-6) {
        mos.simulation_length_ms = length_ms;
      }
      inputs.push_back(explicit_mos_gid);
    } else {
      mos.gid = tvb_gui::Uuid::generate();
      mos.connectivity_gid = conn_opt->gid;
      mos.conduction_speed = std::isfinite(conn_opt->speed) ? std::max(0.1, conn_opt->speed) : 4.0;
      mos.simulation_length_ms = length_ms;
      tvb_gui::MonitorConfig mon;
      mon.kind = tvb::ir::MonitorKind::TemporalAverage;
      mon.period = 10.0;
      mon.voi_indices = {0};
      mos.monitors.push_back(std::move(mon));
      inputs.push_back(conn_gid);
    }

    std::string model_name = req.value("model", std::string("Generic2dOscillator"));
    const bool apply_dyn = req.value("apply_dyn", true);
    const bool has_dyn = req.contains("dyn_range") && req["dyn_range"].is_object();
    std::string dyn_label;
    if (apply_dyn && has_dyn) {
      const std::string dm = req["dyn_range"].value("model", std::string());
      if (!dm.empty()) model_name = dm;
      dyn_label = req["dyn_range"].value("label", std::string());
    }

    tvb_gui::SubnetworkConfig sn;
    const std::string req_name = req.value("name", std::string());
    const bool auto_named = req_name.empty();
    if (!auto_named) {
      sn.name = req_name;
    } else if (!dyn_label.empty()) {
      // Adopt the bound regime's human label when unique on this Mosaic!
      bool taken = false;
      for (const auto& ex : mos.subnets) {
        if (ex.name == dyn_label) {
          taken = true;
          break;
        }
      }
      sn.name = taken ? (dyn_label + "_" + std::to_string(mos.subnets.size())) : dyn_label;
    } else if (mos.subnets.empty()) {
      sn.name = "cortex";
    } else if (mos.subnets.size() == 1u) {
      sn.name = "thalamus";
    } else {
      sn.name = "subnet_" + std::to_string(mos.subnets.size());
    }
    sn.apply_model_defaults(model_name);
    if (apply_dyn && has_dyn && req["dyn_range"].contains("params") &&
        req["dyn_range"]["params"].is_object()) {
      for (auto it = req["dyn_range"]["params"].begin(); it != req["dyn_range"]["params"].end(); ++it) {
        if (it.value().is_number() && sn.model_params.count(it.key())) {
          const double v = it.value().get<double>();
          if (std::isfinite(v)) sn.model_params[it.key()] = v;
        }
      }
    }
    if (req.contains("model_params") && req["model_params"].is_object()) {
      for (auto it = req["model_params"].begin(); it != req["model_params"].end(); ++it) {
        if (!sn.model_params.count(it.key())) {
          throw std::invalid_argument("mosaic.add_subnetwork: unknown model parameter '" +
                                      it.key() + "' for model '" + sn.model_name + "'");
        }
        if (!it.value().is_number() || !std::isfinite(it.value().get<double>())) {
          throw std::invalid_argument("mosaic.add_subnetwork: model parameter '" +
                                      it.key() + "' must be a finite number");
        }
        sn.model_params[it.key()] = it.value().get<double>();
      }
    }

    const bool dyn_has_dt = apply_dyn && has_dyn && req["dyn_range"].contains("dt") &&
                            req["dyn_range"]["dt"].is_number() &&
                            std::isfinite(req["dyn_range"]["dt"].get<double>()) &&
                            req["dyn_range"]["dt"].get<double>() > 0.0;
    const bool dyn_has_nsig = apply_dyn && has_dyn && req["dyn_range"].contains("noise_nsig") &&
                              req["dyn_range"]["noise_nsig"].is_number() &&
                              std::isfinite(req["dyn_range"]["noise_nsig"].get<double>()) &&
                              req["dyn_range"]["noise_nsig"].get<double>() >= 0.0;
    double req_dt = req.value("dt", 0.5);
    const bool dt_is_default = (!std::isfinite(req_dt) || req_dt <= 0.0 || std::fabs(req_dt - 0.5) < 1e-12);
    if (dt_is_default && dyn_has_dt) {
      req_dt = req["dyn_range"]["dt"].get<double>();
    } else if (dt_is_default && !mos.subnets.empty()) {
      double existing_min_dt = mos.subnets[0].dt;
      for (const auto& ex : mos.subnets) existing_min_dt = std::min(existing_min_dt, ex.dt);
      const double ratio = (existing_min_dt > 0.0) ? (0.5 / existing_min_dt) : 1.0;
      const bool commensurate = std::isfinite(ratio) && ratio >= 1.0 &&
                                std::fabs(ratio - std::round(ratio)) <= 1e-6;
      if (!commensurate && std::isfinite(existing_min_dt) && existing_min_dt > 0.0) {
        req_dt = existing_min_dt;
      } else if (!std::isfinite(req_dt) || req_dt <= 0.0) {
        req_dt = 0.5;
      }
    } else if (!std::isfinite(req_dt) || req_dt <= 0.0) {
      req_dt = 0.5;
    }

    double req_nsig = req.value("noise_nsig", 0.001);
    if (!std::isfinite(req_nsig) || req_nsig < 0.0 ||
        (dyn_has_nsig && std::fabs(req_nsig - 0.001) < 1e-12)) {
      req_nsig = dyn_has_nsig ? req["dyn_range"]["noise_nsig"].get<double>() : 0.001;
    }
    sn.dt = std::clamp(req_dt, 0.05, 5.0);
    sn.intra_a = std::clamp(req.value("intra_a", 0.15), 0.0, 5.0);
    sn.noise_nsig = std::clamp(req_nsig, 0.0, 0.5);
    sn.integrator = (sn.noise_nsig > 0.0) ? tvb::ir::IntegratorKind::HeunStochastic
                                          : tvb::ir::IntegratorKind::Heun;

    const std::string nodes_expr = req.value("nodes", std::string());
    if (!nodes_expr.empty()) {
      sn.node_indices = parse_node_selector_expr(nodes_expr, *conn_opt, mos, sn.name);
      if (sn.node_indices.empty()) {
        throw std::invalid_argument("mosaic.add_subnetwork: node selector '" + nodes_expr +
                                    "' matched 0 regions in Connectivity (N=" + std::to_string(N) + ")");
      }
    } else {
      int ns = std::clamp(req.value("node_start", 0), 0, N - 1);
      const int ne_raw = req.value("node_end", -1);
      int ne = (ne_raw < 0) ? N : std::clamp(ne_raw, ns + 1, N);
      // When appending an auto-named subnetwork with default full-range (0:-1):
      // 1) If upstream Mosaic already has unassigned nodes (e.g. subnet 0 picked Left),
      //    automatically claim all remaining unassigned nodes!
      // 2) Otherwise if subnet 0 covers all N nodes, cleanly partition Cortex (75%) / Thalamus (25%).
      if (auto_named && ns == 0 && ne_raw < 0 && !mos.subnets.empty()) {
        std::set<int32_t> used;
        for (const auto& ex : mos.subnets) {
          for (int32_t ni : ex.node_indices) used.insert(ni);
        }
        std::vector<int32_t> free_nodes;
        for (int i = 0; i < N; ++i) {
          if (!used.count(i)) free_nodes.push_back(static_cast<int32_t>(i));
        }
        if (!free_nodes.empty()) {
          sn.node_indices = std::move(free_nodes);
        } else if (mos.subnets.size() == 1u &&
                   static_cast<int>(mos.subnets[0].node_indices.size()) == N && N >= 4) {
          const int split = std::clamp((N * 3) / 4, 1, N - 1);
          mos.subnets[0].node_indices.clear();
          mos.subnets[0].node_indices.reserve(static_cast<size_t>(split));
          for (int i = 0; i < split; ++i) mos.subnets[0].node_indices.push_back(static_cast<int32_t>(i));
          auto& sln = mos.subnets[0].stim_local_nodes;
          sln.erase(std::remove_if(sln.begin(), sln.end(),
                                   [split](int32_t ln) { return ln < 0 || ln >= split; }),
                    sln.end());
          sn.node_indices.clear();
          sn.node_indices.reserve(static_cast<size_t>(N - split));
          for (int i = split; i < N; ++i) sn.node_indices.push_back(static_cast<int32_t>(i));
        } else {
          sn.node_indices.clear();
          sn.node_indices.reserve(static_cast<size_t>(ne - ns));
          for (int i = ns; i < ne; ++i) sn.node_indices.push_back(static_cast<int32_t>(i));
        }
      } else {
        sn.node_indices.clear();
        sn.node_indices.reserve(static_cast<size_t>(ne - ns));
        for (int i = ns; i < ne; ++i) sn.node_indices.push_back(static_cast<int32_t>(i));
      }
    }

    bool replaced = false;
    for (auto& existing : mos.subnets) {
      if (existing.name == sn.name) {
        existing = sn;
        replaced = true;
        break;
      }
    }
    if (!replaced) mos.subnets.push_back(sn);

    std::string title_parts;
    for (size_t i = 0; i < mos.subnets.size(); ++i) {
      if (i > 0) title_parts += "+";
      title_parts += mos.subnets[i].name;
    }
    mos.title = "Mosaic (" + title_parts + ")";

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicAddSubnetwork", "4-FINISHED", inputs);
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, &(*conn_opt), op, inputs, &err)) {
      throw std::runtime_error("Failed storing MosaicNetwork: " + err);
    }

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    const std::string spec_str = format_node_indices_compact(sn.node_indices);
    res.summary = std::string(replaced ? "Updated" : "Added") + " subnetwork '" + sn.name +
                  "' (" + sn.model_name + ", " + std::to_string(sn.node_indices.size()) +
                  "/" + std::to_string(N) + " nodes [" + spec_str + "]) -> " +
                  std::to_string(mos.subnets.size()) + " subnet(s)";
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"conn_gid", conn_gid},
        {"mosaic_summary", serialize_mosaic_summary(mos, N)},
        {"available_params", serialize_available_params(mos)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_mosaic_add_projection() {
  ToolSpec s;
  s.id = "mosaic.add_projection";
  s.title = "Add Inter-Subnetwork Projection";
  s.category = "mosaic";
  s.description =
      "Immutably clone a MosaicNetwork and append/update an InterProjectionConfig "
      "connecting source and target subnetworks.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Mosaic Network", ParamKind::DatatypeRef, "Base MosaicNetwork GID (empty = latest)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"name", "Projection Name", ParamKind::String, "Projection name (empty = auto: <src>_to_<tgt>)", "", 0, 0, false, {}, ""},
      {"src_subnet", "Source Subnetwork", ParamKind::Int, "Source subnetwork index", 0, 0, 16, true, {}, ""},
      {"tgt_subnet", "Target Subnetwork", ParamKind::Int, "Target subnetwork index", 1, 0, 16, true, {}, ""},
      {"bidirectional", "Bidirectional (A <-> B)", ParamKind::Bool, "Also add reverse projection (tgt -> src) with the same coupling", false, 0, 1, false, {}, ""},
      {"src_cvar", "Source Coupling Var (-1=auto)", ParamKind::Int, "Source state/coupling variable index (-1 = model catalog default)", -1, -1, 8, true, {}, ""},
      {"tgt_cvar", "Target Coupling Channel", ParamKind::Int, "Target coupling channel index", 0, 0, 8, true, {}, ""},
      {"coupling_a", "Coupling (a)", ParamKind::Float, "Linear coupling strength a", 0.05, 0.0, 5.0, true, {}, ""},
      {"scale", "Scale", ParamKind::Float, "Multiplicative projection scale", 1.0, 0.0, 5.0, true, {}, ""},
  };
  return s;
}

ToolResult run_mosaic_add_projection(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.add_projection";
  try {
    require_dao(ctx, "mosaic.add_projection");
    const std::string base_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    auto mos_opt = ctx.dao->load_mosaic(base_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicNetwork " + base_gid);
    auto mos = *mos_opt;
    const int n_sub = static_cast<int>(mos.subnets.size());
    const int src_sub = req.value("src_subnet", 0);
    const int tgt_sub = req.value("tgt_subnet", 1);
    if (src_sub < 0 || src_sub >= n_sub || tgt_sub < 0 || tgt_sub >= n_sub) {
      throw std::invalid_argument("mosaic.add_projection: subnet indices (" +
                                  std::to_string(src_sub) + "->" + std::to_string(tgt_sub) +
                                  ") out of range for Mosaic with " + std::to_string(n_sub) + " subnetwork(s)");
    }

    mos.gid = tvb_gui::Uuid::generate();
    const bool bidir = req.value("bidirectional", false) && (src_sub != tgt_sub);
    const std::string req_name = req.value("name", std::string());
    const int src_cvar = std::clamp(req.value("src_cvar", -1), -1, 8);
    const int tgt_cvar = std::clamp(req.value("tgt_cvar", 0), 0, 8);
    const double ca = std::clamp(req.value("coupling_a", 0.05), 0.0, 5.0);
    const double sc = std::clamp(req.value("scale", 1.0), 0.0, 5.0);

    auto upsert_proj = [&](int s_i, int t_i, const std::string& pname) -> bool {
      tvb_gui::InterProjectionConfig ip;
      ip.name = pname;
      ip.src_subnet = s_i;
      ip.tgt_subnet = t_i;
      ip.src_cvar = src_cvar;
      ip.tgt_cvar = tgt_cvar;
      ip.coupling_kind = tvb::ir::CouplingKind::Linear;
      ip.coupling_a = ca;
      ip.scale = sc;
      for (auto& ex : mos.inter_projections) {
        if (ex.name == ip.name) {
          ex = ip;
          return true;
        }
      }
      mos.inter_projections.push_back(std::move(ip));
      return false;
    };

    const std::string sname = mos.subnets[static_cast<size_t>(src_sub)].name;
    const std::string tname = mos.subnets[static_cast<size_t>(tgt_sub)].name;
    const std::string fwd_name = req_name.empty() ? (sname + "_to_" + tname) : req_name;
    const bool replaced = upsert_proj(src_sub, tgt_sub, fwd_name);
    if (bidir) {
      const std::string rev_name = req_name.empty() ? (tname + "_to_" + sname) : (req_name + "_rev");
      upsert_proj(tgt_sub, src_sub, rev_name);
    }

    std::optional<tvb_gui::ConnectivityData> conn_opt;
    if (!mos.connectivity_gid.is_null()) {
      conn_opt = ctx.dao->load_connectivity(mos.connectivity_gid.str());
    }
    const int64_t total_n = conn_opt ? conn_opt->number_of_regions : -1;

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicAddProjection", "4-FINISHED", {base_gid});
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, conn_opt ? &(*conn_opt) : nullptr, op, {base_gid}, &err)) {
      throw std::runtime_error("Failed storing MosaicNetwork: " + err);
    }

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    res.summary = std::string(replaced ? "Updated" : "Added") + " projection '" + fwd_name + "' (" +
                  sname + (bidir ? " <-> " : " -> ") + tname + ", a=" +
                  std::to_string(ca) + ") -> " + std::to_string(mos.inter_projections.size()) +
                  " proj(s) on " + std::to_string(mos.subnets.size()) + "-subnet Mosaic";
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"base_mosaic_gid", base_gid},
        {"mosaic_summary", serialize_mosaic_summary(mos, total_n)},
        {"available_params", serialize_available_params(mos)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_mosaic_add_stimulus() {
  ToolSpec s;
  s.id = "mosaic.add_stimulus";
  s.title = "Add Subnetwork Stimulus";
  s.category = "mosaic";
  s.description =
      "Immutably clone a MosaicNetwork and design an analytic temporal stimulus "
      "(PulseTrain, Sinusoid, Cosine, Gaussian, DoubleGaussian, or Alpha) with live "
      "waveform & spatial weight previews.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Mosaic Network", ParamKind::DatatypeRef, "Base MosaicNetwork GID (empty = latest)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"subnet_idx", "Subnetwork Index", ParamKind::Int, "Target subnetwork index", 0, 0, 16, true, {}, ""},
      {"kind", "Waveform Kind", ParamKind::Enum, "Temporal stimulus waveform equation", "PulseTrain", 0, 0, false,
       {"PulseTrain", "Sinusoid", "Cosine", "Gaussian", "DoubleGaussian", "Alpha"}, ""},
      {"amp", "Amplitude", ParamKind::Float, "Peak stimulus amplitude", 0.5, 0.0, 10.0, true, {}, ""},
      {"onset", "Onset / Center (ms)", ParamKind::Float, "Pulse onset or Gaussian midpoint (ms)", 20.0, 0.0, 5000.0, true, {}, "",
       false, "kind", {"Sinusoid", "Cosine"}, true},
      {"duration", "Duration (ms)", ParamKind::Float, "Pulse duration (ms)", 20.0, 1.0, 2000.0, true, {}, "",
       false, "kind", {"PulseTrain"}, false},
      {"period", "Period (ms)", ParamKind::Float, "Pulse repetition period (ms)", 100.0, 5.0, 5000.0, true, {}, "",
       false, "kind", {"PulseTrain"}, false},
      {"freq_hz", "Frequency (Hz)", ParamKind::Float, "Sinusoid/Cosine oscillation frequency (Hz)", 20.0, 0.1, 250.0, true, {}, "",
       false, "kind", {"Sinusoid", "Cosine"}, false},
      {"sigma_ms", "Sigma / Rise Tau (ms)", ParamKind::Float, "Gaussian width or Alpha rise time constant (ms)", 15.0, 0.5, 1000.0, true, {}, "",
       false, "kind", {"Gaussian", "DoubleGaussian", "Alpha"}, false},
      {"amp2", "Surround Amp / Decay", ParamKind::Float, "DoubleGaussian surround amplitude or Alpha decay rate", 0.3, 0.0, 10.0, true, {}, "",
       false, "kind", {"DoubleGaussian", "Alpha"}, false},
      {"target_node", "Local Target Node (-1=all)", ParamKind::Int, "Subnetwork-local node index (-1 = all nodes in subnet)", -1, -1, 512, true, {}, ""},
      {"target_nodes", "Target Nodes Filter", ParamKind::String, "Optional comma-separated local node indices (e.g. '0,2,4') or label filter ('L.')", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_mosaic_add_stimulus(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.add_stimulus";
  try {
    require_dao(ctx, "mosaic.add_stimulus");
    const std::string base_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    auto mos_opt = ctx.dao->load_mosaic(base_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicNetwork " + base_gid);
    auto mos = *mos_opt;
    const int n_sub = static_cast<int>(mos.subnets.size());
    const int sidx = req.value("subnet_idx", 0);
    if (sidx < 0 || sidx >= n_sub) {
      throw std::invalid_argument("mosaic.add_stimulus: subnet_idx " + std::to_string(sidx) +
                                  " out of range for Mosaic with " + std::to_string(n_sub) + " subnetwork(s)");
    }

    mos.gid = tvb_gui::Uuid::generate();
    auto& sn = mos.subnets[static_cast<size_t>(sidx)];
    const std::string kind = req.value("kind", std::string("PulseTrain"));
    sn.stim_enabled = true;
    if (kind == "Sinusoid") sn.stim_eq_kind = tvb::ir::EquationKind::Sinusoid;
    else if (kind == "Cosine") sn.stim_eq_kind = tvb::ir::EquationKind::Cosine;
    else if (kind == "Gaussian") sn.stim_eq_kind = tvb::ir::EquationKind::Gaussian;
    else if (kind == "DoubleGaussian") sn.stim_eq_kind = tvb::ir::EquationKind::DoubleGaussian;
    else if (kind == "Alpha") sn.stim_eq_kind = tvb::ir::EquationKind::Alpha;
    else if (kind == "PulseTrain") sn.stim_eq_kind = tvb::ir::EquationKind::PulseTrain;
    else {
      throw std::invalid_argument("mosaic.add_stimulus: unsupported stimulus kind '" + kind + "'");
    }
    sn.stim_amp = std::clamp(req.value("amp", 0.5), 0.0, 10.0);
    sn.stim_onset = std::clamp(req.value("onset", 20.0), 0.0, 5000.0);
    sn.stim_duration = std::clamp(req.value("duration", 20.0), 1.0, 2000.0);
    sn.stim_period = std::clamp(req.value("period", 100.0), 5.0, 5000.0);
    sn.stim_freq = std::clamp(req.value("freq_hz", 20.0), 0.1, 250.0) * 0.001;
    sn.stim_sigma = std::clamp(req.value("sigma_ms", 15.0), 0.5, 1000.0);
    sn.stim_amp2 = std::clamp(req.value("amp2", 0.3), 0.0, 10.0);

    std::optional<tvb_gui::ConnectivityData> conn_opt;
    if (!mos.connectivity_gid.is_null()) {
      conn_opt = ctx.dao->load_connectivity(mos.connectivity_gid.str());
    }

    const int n_nodes = static_cast<int>(sn.node_indices.size());
    sn.stim_local_nodes.clear();
    const std::string target_nodes_str = req.value("target_nodes", std::string());
    if (!target_nodes_str.empty()) {
      auto lower_s = [](std::string str) {
        std::transform(str.begin(), str.end(), str.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return str;
      };
      bool all_int = true;
      std::vector<int32_t> parsed;
      size_t pos = 0;
      while (pos <= target_nodes_str.size()) {
        const size_t sep = target_nodes_str.find_first_of(",; ", pos);
        const std::string tok = (sep == std::string::npos)
                                    ? target_nodes_str.substr(pos)
                                    : target_nodes_str.substr(pos, sep - pos);
        if (!tok.empty()) {
          char* ep = nullptr;
          const long v = std::strtol(tok.c_str(), &ep, 10);
          if (ep == tok.c_str() || *ep != '\0') { all_int = false; break; }
          if (v >= 0 && v < n_nodes) parsed.push_back(static_cast<int32_t>(v));
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
      if (all_int && !parsed.empty()) {
        sn.stim_local_nodes = std::move(parsed);
      } else if (conn_opt) {
        const std::string q = lower_s(target_nodes_str);
        for (int li = 0; li < n_nodes; ++li) {
          const int32_t gi = sn.node_indices[static_cast<size_t>(li)];
          if (gi >= 0 && static_cast<size_t>(gi) < conn_opt->region_labels.size() &&
              lower_s(conn_opt->region_labels[static_cast<size_t>(gi)]).find(q) != std::string::npos) {
            sn.stim_local_nodes.push_back(li);
          }
        }
      }
    } else {
      const int target_node = req.value("target_node", -1);
      if (target_node >= 0 && target_node < n_nodes) {
        sn.stim_local_nodes = {static_cast<int32_t>(target_node)};
      }
    }

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicAddStimulus", "4-FINISHED", {base_gid});
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, conn_opt ? &(*conn_opt) : nullptr, op, {base_gid}, &err)) {
      throw std::runtime_error("Failed storing MosaicNetwork: " + err);
    }

    // Build exact EquationSpec matching datatypes.cpp lower_to_ir() for waveform preview
    tvb::ir::EquationSpec eq;
    eq.kind = sn.stim_eq_kind;
    eq.params.fill(0.0);
    double eq_scale = 1.0;
    if (eq.kind == tvb::ir::EquationKind::PulseTrain) {
      eq.params = {std::max(1.0, sn.stim_period), std::max(0.1, sn.stim_duration), sn.stim_amp, sn.stim_onset, 0, 0, 0, 0};
    } else if (eq.kind == tvb::ir::EquationKind::Gaussian) {
      eq.params = {sn.stim_amp, std::max(0.5, sn.stim_sigma), sn.stim_onset, 0, 0, 0, 0, 0};
    } else if (eq.kind == tvb::ir::EquationKind::DoubleGaussian) {
      eq.params = {sn.stim_amp, std::max(0.5, sn.stim_sigma), sn.stim_onset, sn.stim_amp2, std::max(1.0, 2.2 * sn.stim_sigma), sn.stim_onset, 0, 0};
    } else if (eq.kind == tvb::ir::EquationKind::Alpha) {
      const double alpha_r = std::clamp(1.0 / std::max(0.5, sn.stim_sigma), 1e-3, 5.0);
      double beta_r = std::clamp(sn.stim_amp2 > 0.0 ? sn.stim_amp2 : 0.2, 1e-3, 10.0);
      if (std::abs(beta_r - alpha_r) < 1e-3) beta_r = alpha_r + 0.05;
      eq.params = {sn.stim_onset, alpha_r, beta_r, 0, 0, 0, 0, 0};
      eq_scale = sn.stim_amp;
    } else {
      eq.params = {sn.stim_amp, sn.stim_freq, 0, 0, 0, 0, 0, 0};
    }

    const double t_max = std::max(50.0, mos.simulation_length_ms);
    const int n_pts = 400;
    std::vector<double> ts(n_pts), us(n_pts);
    double u_min = 0.0, u_max = 0.0, energy_sq = 0.0;
    const double dt_p = t_max / static_cast<double>(n_pts - 1);
    for (int i = 0; i < n_pts; ++i) {
      const double t = static_cast<double>(i) * dt_p;
      const double u = eq_scale * tvb::ir::eval_equation(eq, t);
      ts[static_cast<size_t>(i)] = t;
      us[static_cast<size_t>(i)] = std::isfinite(u) ? u : 0.0;
      u_min = std::min(u_min, us[static_cast<size_t>(i)]);
      u_max = std::max(u_max, us[static_cast<size_t>(i)]);
      energy_sq += us[static_cast<size_t>(i)] * us[static_cast<size_t>(i)] * dt_p;
    }
    const double peak = std::max(std::fabs(u_min), std::fabs(u_max));
    const double l2_e = std::sqrt(energy_sq);
    const int active_nodes = sn.stim_local_nodes.empty() ? n_nodes : static_cast<int>(sn.stim_local_nodes.size());
    char pk_buf[24], e_buf[24];
    std::snprintf(pk_buf, sizeof(pk_buf), "%.3g", peak);
    std::snprintf(e_buf, sizeof(e_buf), "%.3g", l2_e);

    // Scene 1: Waveform u(t)
    {
      Plot2DScene sc;
      sc.id = "stim_waveform";
      sc.tab_label = "Waveform u(t)";
      sc.title = "Stimulus Waveform: " + kind + " (" + sn.name + ")";
      sc.x_label = "Time (ms)";
      sc.y_label = "u(t)";
      sc.x_min = 0.0;
      sc.x_max = t_max;
      const double ypad = 0.14 * std::max(0.1, u_max - u_min);
      sc.y_min = u_min - ypad;
      sc.y_max = u_max + ypad;
      sc.badges = {
          {"Kind", kind, 0xA855F7FFu},
          {"Peak", pk_buf, 0x38BDF8FFu},
          {"Active", std::to_string(active_nodes) + "/" + std::to_string(n_nodes), 0x22C55EFFu},
          {"L2", e_buf, 0xF59E0BFFu},
      };
      sc.polylines.push_back({kind, ts, us, 0x38BDF8FFu, false, 2.2f});
      sc.polylines.push_back({"Zero", {0.0, t_max}, {0.0, 0.0}, 0x64748BFFu, true, 1.0f});
      res.scenes.push_back(std::move(sc));
    }

    // Scene 2: Spatial Weights across target subnetwork nodes
    {
      std::vector<double> xs(static_cast<size_t>(std::max(1, n_nodes)), 0.0);
      std::vector<double> ws(static_cast<size_t>(std::max(1, n_nodes)), 0.0);
      std::set<int32_t> active_set(sn.stim_local_nodes.begin(), sn.stim_local_nodes.end());
      for (int i = 0; i < n_nodes; ++i) {
        xs[static_cast<size_t>(i)] = static_cast<double>(i);
        ws[static_cast<size_t>(i)] = (active_set.empty() || active_set.count(i)) ? sn.stim_amp : 0.0;
      }
      Plot2DScene sc;
      sc.id = "stim_spatial";
      sc.tab_label = "Spatial Weights";
      sc.title = "Spatial Stimulus Weights (" + sn.name + ")";
      sc.x_label = "Local Node Index";
      sc.y_label = "Weight";
      sc.x_min = -0.5;
      sc.x_max = static_cast<double>(std::max(1, n_nodes)) - 0.5;
      sc.y_min = -0.1 * std::max(0.5, sn.stim_amp);
      sc.y_max = std::max(0.5, sn.stim_amp * 1.2);
      sc.badges = {
          {"Active", std::to_string(active_nodes) + "/" + std::to_string(n_nodes), 0x22C55EFFu},
          {"Amp", pk_buf, 0xF59E0BFFu},
      };
      sc.polylines.push_back({"Weight", xs, ws, 0xF59E0BFFu, false, 2.0f});
      for (int i = 0; i < n_nodes && i < 64; ++i) {
        if (ws[static_cast<size_t>(i)] > 0.0) {
          sc.markers.push_back({"", "Node " + std::to_string(i), xs[static_cast<size_t>(i)],
                                ws[static_cast<size_t>(i)], "circle", 0x38BDF8FFu, 4.0f, "stim_node"});
        }
      }
      res.scenes.push_back(std::move(sc));
    }

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    res.summary = "Attached " + kind + " stimulus (peak=" + pk_buf + ", " +
                  std::to_string(active_nodes) + "/" + std::to_string(n_nodes) +
                  " nodes) to '" + sn.name + "'";
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"base_mosaic_gid", base_gid},
        {"kind", kind},
        {"active_nodes", active_nodes},
        {"peak", peak},
        {"l2_energy", l2_e},
        {"mosaic_summary", serialize_mosaic_summary(mos)},
        {"available_params", serialize_available_params(mos)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_mosaic_add_monitor() {
  ToolSpec s;
  s.id = "mosaic.add_monitor";
  s.title = "Add Mosaic Monitor";
  s.category = "mosaic";
  s.description =
      "Immutably clone a MosaicNetwork and attach TemporalAverage, Raw, GlobalAverage, "
      "BalloonWindkessel BOLD, Bold HRF, EEG, MEG, or iEEG monitors with guided auto-leadfield "
      "sensor/projection pairing and preview plots.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Mosaic Network", ParamKind::DatatypeRef, "Base MosaicNetwork GID (empty = latest)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"kind", "Monitor Kind", ParamKind::Enum, "Recording monitor type", "TemporalAverage", 0, 0, false,
       {"TemporalAverage", "Raw", "GlobalAverage", "BalloonWindkessel", "Bold", "EEG", "MEG", "iEEG"}, ""},
      {"period", "Sampling Period (ms)", ParamKind::Float, "Monitor sampling period in ms", 10.0, 0.5, 2000.0, true, {}, ""},
      {"bw_drive_scale", "BOLD Drive Scale", ParamKind::Float, "Balloon-Windkessel neural drive scale", 0.5, 0.05, 50.0, true, {}, "",
       false, "kind", {"BalloonWindkessel"}, false},
      {"auto_leadfield", "Auto Leadfield Pairing", ParamKind::Bool, "Reuse compatible Sensors+ProjectionMatrix or synthesize 1/r^2 leadfield", true, 0, 1, false, {}, "",
       false, "kind", {"EEG", "MEG", "iEEG"}, false},
      {"n_sensors", "Synthesized Sensors", ParamKind::Int, "Number of synthetic sensors if no compatible projection exists", 16, 4, 128, true, {}, "",
       false, "kind", {"EEG", "MEG", "iEEG"}, false},
      {"replace_existing", "Replace Existing", ParamKind::Bool, "Replace existing monitors instead of appending", false, 0, 1, false, {}, ""},
      {"subnet_idx", "Local Subnetwork (-1=global)", ParamKind::Int, "Local subnetwork index (-1 = global monitor)", -1, -1, 16, true, {}, ""},
  };
  return s;
}

ToolResult run_mosaic_add_monitor(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.add_monitor";
  try {
    require_dao(ctx, "mosaic.add_monitor");
    const std::string base_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    auto mos_opt = ctx.dao->load_mosaic(base_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicNetwork " + base_gid);
    auto mos = *mos_opt;
    mos.gid = tvb_gui::Uuid::generate();

    const std::string kind = req.value("kind", std::string("TemporalAverage"));
    tvb_gui::MonitorConfig mc;
    if (kind == "Raw") mc.kind = tvb::ir::MonitorKind::Raw;
    else if (kind == "GlobalAverage") mc.kind = tvb::ir::MonitorKind::GlobalAverage;
    else if (kind == "BalloonWindkessel") mc.kind = tvb::ir::MonitorKind::BalloonWindkessel;
    else if (kind == "Bold") mc.kind = tvb::ir::MonitorKind::Bold;
    else if (kind == "EEG") mc.kind = tvb::ir::MonitorKind::EEG;
    else if (kind == "MEG") mc.kind = tvb::ir::MonitorKind::MEG;
    else if (kind == "iEEG") mc.kind = tvb::ir::MonitorKind::iEEG;
    else mc.kind = tvb::ir::MonitorKind::TemporalAverage;

    double raw_period = req.value("period", 10.0);
    if (!std::isfinite(raw_period)) raw_period = 10.0;
    const double req_period = std::clamp(raw_period, 0.5, 2000.0);
    mc.period = req_period;
    if (mc.kind == tvb::ir::MonitorKind::BalloonWindkessel) {
      mc.period = std::clamp(std::round(mc.period / 10.0) * 10.0, 10.0, 2000.0);
    }
    const bool period_snapped = (std::abs(mc.period - req_period) > 1e-9);
    mc.bw_drive_scale = std::clamp(req.value("bw_drive_scale", 0.5), 0.05, 50.0);
    mc.voi_indices = {0};

    const int sidx = req.value("subnet_idx", -1);
    if (sidx >= 0) {
      if (sidx >= static_cast<int>(mos.subnets.size())) {
        throw std::invalid_argument("mosaic.add_monitor: subnet_idx " + std::to_string(sidx) + " out of range");
      }
      mc.is_local = true;
      mc.subnet_idx = sidx;
    } else {
      mc.is_local = false;
      mc.subnet_idx = 0;
    }

    std::optional<tvb_gui::ConnectivityData> conn_opt;
    if (!mos.connectivity_gid.is_null()) {
      conn_opt = ctx.dao->load_connectivity(mos.connectivity_gid.str());
    }

    const bool is_proj = (mc.kind == tvb::ir::MonitorKind::EEG ||
                          mc.kind == tvb::ir::MonitorKind::MEG ||
                          mc.kind == tvb::ir::MonitorKind::iEEG);
    const bool auto_lf = req.value("auto_leadfield", true);
    int n_sens_used = 0;
    std::optional<tvb_gui::ProjectionMatrixData> paired_proj;
    std::string sensors_gid_out, proj_gid_out;
    if (is_proj && auto_lf && conn_opt && conn_opt->number_of_regions > 0) {
      const int64_t n_reg = conn_opt->number_of_regions;
      const std::string want_ptype = (kind == "MEG") ? "projMEG" : ((kind == "iEEG") ? "projSEEG" : "projEEG");
      const auto recs = ctx.dao->list_datatypes(ctx.project_id);
      for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
        if (it->type.find("Projection") != std::string::npos) {
          if (auto pr = ctx.dao->load_projection(it->gid); pr && pr->n_sources == n_reg &&
              pr->projection_type == want_ptype) {
            paired_proj = *pr;
            mc.projection_gid = pr->gid;
            mc.sensors_gid = pr->sensors_gid;
            proj_gid_out = pr->gid.str();
            sensors_gid_out = pr->sensors_gid.str();
            n_sens_used = static_cast<int>(pr->n_sensors);
            break;
          }
        }
      }
      if (!paired_proj) {
        const int n_sens = std::clamp(req.value("n_sensors", 16), 4, 128);
        tvb_gui::SensorsData sd;
        sd.gid = tvb_gui::Uuid::generate();
        sd.sensors_type = (kind == "MEG") ? "MEG" : ((kind == "iEEG") ? "INTERNAL" : "EEG");
        sd.title = kind + " Synthetic Sensors (" + std::to_string(n_sens) + ")";
        sd.number_of_sensors = n_sens;
        sd.usable.assign(static_cast<size_t>(n_sens), 1u);
        sd.locations.resize(static_cast<size_t>(n_sens * 3), 0.0);
        sd.labels.resize(static_cast<size_t>(n_sens));
        const double kGolden = 2.399963229728653;
        const double rad = (kind == "MEG") ? 108.0 : 92.0;
        for (int s = 0; s < n_sens; ++s) {
          if (kind == "iEEG") {
            const double t = static_cast<double>(s) / static_cast<double>(std::max(1, n_sens - 1));
            const double side = (s % 2 == 0) ? -1.0 : 1.0;
            sd.locations[static_cast<size_t>(s * 3 + 0)] = side * (16.0 + 36.0 * t);
            sd.locations[static_cast<size_t>(s * 3 + 1)] = -10.0 + 20.0 * std::sin(t * 3.14159265);
            sd.locations[static_cast<size_t>(s * 3 + 2)] = -12.0 + 34.0 * t;
            sd.labels[static_cast<size_t>(s)] = "sEEG" + std::to_string(s);
          } else {
            const double z01 = 0.08 + 0.90 * (static_cast<double>(s) + 0.5) / static_cast<double>(n_sens);
            const double r_xy = std::sqrt(std::max(0.0, 1.0 - z01 * z01));
            const double ang = kGolden * static_cast<double>(s);
            sd.locations[static_cast<size_t>(s * 3 + 0)] = rad * r_xy * std::cos(ang);
            sd.locations[static_cast<size_t>(s * 3 + 1)] = rad * r_xy * std::sin(ang);
            sd.locations[static_cast<size_t>(s * 3 + 2)] = rad * z01;
            sd.labels[static_cast<size_t>(s)] = kind + std::to_string(s);
          }
        }
        tvb_gui::ProjectionMatrixData pm;
        pm.gid = tvb_gui::Uuid::generate();
        pm.projection_type = want_ptype;
        pm.title = kind + " Leadfield (" + std::to_string(n_sens) + "x" + std::to_string(n_reg) + ")";
        pm.n_sensors = n_sens;
        pm.n_sources = n_reg;
        pm.sources_gid = conn_opt->gid;
        pm.sensors_gid = sd.gid;
        pm.projection_data.assign(static_cast<size_t>(n_sens * n_reg), 0.0);
        for (int s = 0; s < n_sens; ++s) {
          const double sx = sd.locations[static_cast<size_t>(s * 3 + 0)];
          const double sy = sd.locations[static_cast<size_t>(s * 3 + 1)];
          const double sz = sd.locations[static_cast<size_t>(s * 3 + 2)];
          double row_sum = 0.0;
          for (int64_t r = 0; r < n_reg; ++r) {
            const double rx = (static_cast<size_t>(r * 3 + 2) < conn_opt->centres.size())
                                  ? conn_opt->centres[static_cast<size_t>(r * 3 + 0)]
                                  : 0.0;
            const double ry = (static_cast<size_t>(r * 3 + 2) < conn_opt->centres.size())
                                  ? conn_opt->centres[static_cast<size_t>(r * 3 + 1)]
                                  : 0.0;
            const double rz = (static_cast<size_t>(r * 3 + 2) < conn_opt->centres.size())
                                  ? conn_opt->centres[static_cast<size_t>(r * 3 + 2)]
                                  : 0.0;
            const double d2 = (sx - rx) * (sx - rx) + (sy - ry) * (sy - ry) + (sz - rz) * (sz - rz);
            const double g = 1.0 / (d2 + 225.0);
            pm.projection_data[static_cast<size_t>(s * n_reg + r)] = g;
            row_sum += g;
          }
          if (row_sum > 1e-12) {
            for (int64_t r = 0; r < n_reg; ++r) {
              pm.projection_data[static_cast<size_t>(s * n_reg + r)] /= row_sum;
            }
          }
        }
        const int64_t op_s = ctx.dao->register_operation(ctx.project_id, "SynthesizeSensors", "4-FINISHED", {conn_opt->gid.str()});
        ctx.dao->store_sensors(ctx.project_id, sd, op_s, {conn_opt->gid.str()});
        const int64_t op_p = ctx.dao->register_operation(ctx.project_id, "SynthesizeLeadfield", "4-FINISHED", {conn_opt->gid.str(), sd.gid.str()});
        ctx.dao->store_projection(ctx.project_id, pm, op_p, {conn_opt->gid.str(), sd.gid.str()});
        mc.sensors_gid = sd.gid;
        mc.projection_gid = pm.gid;
        sensors_gid_out = sd.gid.str();
        proj_gid_out = pm.gid.str();
        n_sens_used = n_sens;
        paired_proj = std::move(pm);
      }
    }

    if (req.value("replace_existing", false)) mos.monitors.clear();
    mos.monitors.push_back(std::move(mc));

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicAddMonitor", "4-FINISHED", {base_gid});
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, conn_opt ? &(*conn_opt) : nullptr, op, {base_gid}, &err)) {
      throw std::runtime_error("Failed storing MosaicNetwork: " + err);
    }

    const double eff_period = mos.monitors.back().period;
    const double fs_hz = 1000.0 / std::max(0.5, eff_period);
    char fs_buf[24], per_buf[24];
    std::snprintf(fs_buf, sizeof(fs_buf), "%.1f Hz", fs_hz);
    std::snprintf(per_buf, sizeof(per_buf), "%.1f ms", eff_period);

    if (paired_proj) {
      Plot2DScene sc = make_heatmap_scene(
          "mon_leadfield",
          kind + " Leadfield Gain (" + std::to_string(paired_proj->n_sensors) + "x" + std::to_string(paired_proj->n_sources) + ")",
          "Source Region", "Sensor Channel",
          static_cast<int>(paired_proj->n_sensors), static_cast<int>(paired_proj->n_sources),
          paired_proj->projection_data, false);
      sc.tab_label = "Leadfield Gain";
      sc.badges = {
          {"Kind", kind, 0x38BDF8FFu},
          {"Sensors", std::to_string(n_sens_used), 0xA855F7FFu},
          {"Fs", fs_buf, 0x22C55EFFu},
          {"Total Mons", std::to_string(mos.monitors.size()), 0xF59E0BFFu},
      };
      res.scenes.push_back(std::move(sc));
    } else if (mc.kind == tvb::ir::MonitorKind::BalloonWindkessel || mc.kind == tvb::ir::MonitorKind::Bold) {
      const int nh = 100;
      std::vector<double> tx(nh), hy(nh);
      tvb::ir::EquationSpec hrf;
      hrf.kind = tvb::ir::EquationKind::MixtureOfGammas;
      hrf.params = {6.0, 13.0, 1.0, 0.4, 0, 0, 0, 0};
      double mn = 0.0, mx = 0.01;
      for (int i = 0; i < nh; ++i) {
        const double t_s = 20.0 * static_cast<double>(i) / static_cast<double>(nh - 1);
        tx[static_cast<size_t>(i)] = t_s;
        hy[static_cast<size_t>(i)] = tvb::ir::eval_equation(hrf, t_s);
        mn = std::min(mn, hy[static_cast<size_t>(i)]);
        mx = std::max(mx, hy[static_cast<size_t>(i)]);
      }
      Plot2DScene sc;
      sc.id = "mon_hrf";
      sc.tab_label = "HRF Kernel";
      sc.title = kind + " Hemodynamic Impulse Response (HRF)";
      sc.x_label = "Time (s)";
      sc.y_label = "HRF Weight";
      sc.x_min = 0.0;
      sc.x_max = 20.0;
      sc.y_min = mn - 0.1 * std::max(0.01, mx - mn);
      sc.y_max = mx * 1.15;
      sc.badges = {
          {"Kind", kind, 0xF43F5EFFu},
          {"TR", per_buf, 0x38BDF8FFu},
          {"Total Mons", std::to_string(mos.monitors.size()), 0x22C55EFFu},
      };
      sc.polylines.push_back({"MixtureOfGammas", tx, hy, 0xF43F5EFFu, false, 2.2f});
      sc.polylines.push_back({"Zero", {0.0, 20.0}, {0.0, 0.0}, 0x64748BFFu, true, 1.0f});
      res.scenes.push_back(std::move(sc));
    } else {
      const int n_ticks = std::min(40, std::max(4, static_cast<int>(mos.simulation_length_ms / eff_period)));
      std::vector<double> tx(static_cast<size_t>(n_ticks)), sy(static_cast<size_t>(n_ticks), 1.0);
      for (int i = 0; i < n_ticks; ++i) tx[static_cast<size_t>(i)] = static_cast<double>(i) * eff_period;
      Plot2DScene sc;
      sc.id = "mon_sampling";
      sc.tab_label = "Sampling Grid";
      sc.title = kind + " Monitor Sampling Cadence";
      sc.x_label = "Time (ms)";
      sc.y_label = "Sample Tick";
      sc.x_min = 0.0;
      sc.x_max = std::max(eff_period, tx.back());
      sc.y_min = 0.0;
      sc.y_max = 1.5;
      sc.badges = {
          {"Kind", kind, 0x38BDF8FFu},
          {"Fs", fs_buf, 0x22C55EFFu},
          {"Period", per_buf, 0xF59E0BFFu},
          {"Total Mons", std::to_string(mos.monitors.size()), 0xA855F7FFu},
      };
      for (int i = 0; i < n_ticks; ++i) {
        sc.markers.push_back({"", "", tx[static_cast<size_t>(i)], 1.0, "circle", 0x38BDF8FFu, 4.0f, "tick"});
      }
      sc.polylines.push_back({"Baseline", {sc.x_min, sc.x_max}, {1.0, 1.0}, 0x64748BFFu, true, 1.0f});
      res.scenes.push_back(std::move(sc));
    }

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    res.summary = "Configured " + kind + " monitor (period=" + std::to_string(eff_period) +
                  "ms" +
                  (n_sens_used > 0 ? (", " + std::to_string(n_sens_used) + " sensors") : "") +
                  (period_snapped ? (", snapped from " + std::to_string(req_period) + "ms") : "") +
                  ") -> " + std::to_string(mos.monitors.size()) + " monitor(s)";
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"base_mosaic_gid", base_gid},
        {"sensors_gid", sensors_gid_out},
        {"projection_gid", proj_gid_out},
        {"n_sensors", n_sens_used},
        {"effective_period", eff_period},
        {"period_snapped", period_snapped},
        {"mosaic_summary", serialize_mosaic_summary(mos)},
        {"available_params", serialize_available_params(mos)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_mosaic_apply_heterogeneity() {
  ToolSpec s;
  s.id = "mosaic.apply_heterogeneity";
  s.title = "Apply Regional Parameter Heterogeneity";
  s.category = "mosaic";
  s.description =
      "Assign per-region heterogeneous neural mass parameters to a Mosaic subnetwork "
      "using structural strength, anatomical coordinate gradients (AP/IS/LR), "
      "cortical hierarchy proxy (e.g. T1w/T2w-like), or custom CSV values.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Base Mosaic", ParamKind::DatatypeRef, "MosaicNetwork GID (empty = latest)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"subnet_idx", "Subnetwork Index", ParamKind::Int, "Target subnetwork index", 0, 0, 64, true, {}, ""},
      {"param_name", "Parameter Name", ParamKind::String, "Model parameter name (empty = first model param)", "", 0, 0, false, {}, ""},
      {"gradient_source", "Gradient Source", ParamKind::Enum, "Source of regional variation", "StructuralStrength", 0, 0, false,
       {"StructuralStrength", "AnteriorPosteriorY", "InferiorSuperiorZ", "LeftRightAsymmetry", "CorticalHierarchyProxy", "CustomCSV", "CustomFile"}, ""},
      {"use_model_default_base", "Use Model Default Base", ParamKind::Bool, "Use the subnetwork's current uniform parameter value as base", true, 0, 0, false, {}, ""},
      {"base_value", "Base Value", ParamKind::Float, "Baseline parameter value (when not using model default)", 0.0, -100.0, 100.0, true, {}, "",
       false, "use_model_default_base", {"false"}, false},
      {"gradient_scale", "Gradient Scale", ParamKind::Float, "Amplitude added over normalized gradient [-1, +1]", 0.2, -100.0, 100.0, true, {}, "",
       false, "gradient_source", {"CustomCSV", "CustomFile"}, true},
      {"custom_values", "Custom CSV Values", ParamKind::String, "Comma-separated per-region values (for CustomCSV)", "", 0, 0, false, {}, "",
       true, "gradient_source", {"CustomCSV"}, false},
      {"map_file", "Map File (.npy/.csv)", ParamKind::String, "Path to a regional map file (.npy, .csv, .tsv, .txt)", "", 0, 0, false, {}, "",
       false, "gradient_source", {"CustomFile"}, false},
  };
  return s;
}

ToolResult run_mosaic_apply_heterogeneity(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "mosaic.apply_heterogeneity";
  try {
    require_dao(ctx, "mosaic.apply_heterogeneity");
    const std::string base_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    auto base_opt = ctx.dao->load_mosaic(base_gid);
    if (!base_opt || base_opt->subnets.empty()) {
      throw std::runtime_error("mosaic.apply_heterogeneity: could not load MosaicNetwork " + base_gid);
    }
    tvb_gui::MosaicConfigData mos = *base_opt;
    mos.gid = tvb_gui::Uuid::generate();

    const int sn_idx = std::clamp(req.value("subnet_idx", 0), 0, static_cast<int>(mos.subnets.size()) - 1);
    auto& sn = mos.subnets[static_cast<size_t>(sn_idx)];

    std::string param_name = req.value("param_name", std::string());
    if (param_name.empty()) {
      if (const auto* cat = tvb_gui::find_model_catalog_entry(sn.model_name)) {
        if (!cat->params.empty()) param_name = cat->params[0].name;
      }
      if (param_name.empty() && !sn.model_params.empty()) {
        param_name = sn.model_params.begin()->first;
      }
    }
    if (param_name.empty()) {
      throw std::runtime_error("mosaic.apply_heterogeneity: could not determine target parameter name");
    }

    const bool use_default_base = req.value("use_model_default_base", true);
    double base_val = req.value("base_value", 0.0);
    if (use_default_base) {
      auto it = sn.model_params.find(param_name);
      if (it != sn.model_params.end()) {
        base_val = it->second;
      } else if (const auto* cat = tvb_gui::find_model_catalog_entry(sn.model_name)) {
        for (const auto& pm : cat->params) {
          if (pm.name == param_name) {
            base_val = pm.default_val;
            break;
          }
        }
      }
    }
    const double grad_scale = req.value("gradient_scale", 0.2);
    const std::string source = req.value("gradient_source", std::string("StructuralStrength"));

    std::optional<tvb_gui::ConnectivityData> conn_opt;
    if (!mos.connectivity_gid.is_null()) {
      conn_opt = ctx.dao->load_connectivity(mos.connectivity_gid.str());
    }

    // Determine effective node list for this subnetwork
    std::vector<int32_t> nodes = sn.node_indices;
    if (nodes.empty() && conn_opt && conn_opt->number_of_regions > 0) {
      nodes.resize(static_cast<size_t>(conn_opt->number_of_regions));
      for (size_t i = 0; i < nodes.size(); ++i) nodes[i] = static_cast<int32_t>(i);
    }
    if (nodes.empty()) {
      throw std::runtime_error("mosaic.apply_heterogeneity: subnetwork has no node indices");
    }

    const size_t n_nodes = nodes.size();
    std::vector<double> raw_grad(n_nodes, 0.0);

    if (source == "CustomCSV") {
      const std::string csv = req.value("custom_values", std::string());
      std::vector<double> parsed;
      std::stringstream ss(csv);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        try {
          const double v = std::stod(tok);
          if (std::isfinite(v)) parsed.push_back(v);
        } catch (...) {
        }
      }
      if (parsed.empty()) {
        throw std::invalid_argument("mosaic.apply_heterogeneity: CustomCSV requires comma-separated numbers");
      }
      for (size_t i = 0; i < n_nodes; ++i) {
        raw_grad[i] = parsed[i % parsed.size()];
      }
    } else if (source == "CustomFile") {
      const std::string path = req.value("map_file", std::string());
      if (path.empty()) {
        throw std::invalid_argument("mosaic.apply_heterogeneity: CustomFile requires a non-empty map_file path");
      }
      std::vector<double> parsed;
      std::string ferr;
      if (!tvb_gui::io::load_numeric_vector_file(path, parsed, &ferr)) {
        throw std::runtime_error("mosaic.apply_heterogeneity: " + ferr);
      }
      if (parsed.size() != n_nodes) {
        throw std::invalid_argument(
            "mosaic.apply_heterogeneity: map_file has " + std::to_string(parsed.size()) +
            " entries, expected " + std::to_string(n_nodes) + " matching target subnetwork nodes");
      }
      double fsum = 0.0;
      size_t fcnt = 0;
      for (double v : parsed) {
        if (std::isfinite(v)) { fsum += v; ++fcnt; }
      }
      const double fmean = (fcnt > 0) ? (fsum / static_cast<double>(fcnt)) : 0.0;
      for (size_t i = 0; i < n_nodes; ++i) {
        raw_grad[i] = std::isfinite(parsed[i]) ? parsed[i] : fmean;
      }
    } else if (conn_opt && conn_opt->number_of_regions > 0) {
      const int64_t N = conn_opt->number_of_regions;
      for (size_t i = 0; i < n_nodes; ++i) {
        const int64_t r = std::clamp<int64_t>(nodes[i], 0, N - 1);
        if (source == "StructuralStrength" || source == "CorticalHierarchyProxy") {
          double s = 0.0;
          if (conn_opt->weights.size() >= static_cast<size_t>(N * N)) {
            for (int64_t j = 0; j < N; ++j) {
              s += conn_opt->weights[static_cast<size_t>(r * N + j)];
            }
          }
          // CorticalHierarchyProxy inverts strength (low-degree unimodal vs high-degree transmodal proxy)
          raw_grad[i] = (source == "CorticalHierarchyProxy") ? -s : s;
        } else if (source == "AnteriorPosteriorY" && conn_opt->centres.size() >= static_cast<size_t>(N * 3)) {
          raw_grad[i] = conn_opt->centres[static_cast<size_t>(r * 3 + 1)];
        } else if (source == "InferiorSuperiorZ" && conn_opt->centres.size() >= static_cast<size_t>(N * 3)) {
          raw_grad[i] = conn_opt->centres[static_cast<size_t>(r * 3 + 2)];
        } else if (source == "LeftRightAsymmetry") {
          if (static_cast<size_t>(r) < conn_opt->hemispheres.size()) {
            raw_grad[i] = conn_opt->hemispheres[static_cast<size_t>(r)] ? 1.0 : -1.0;
          } else if (conn_opt->centres.size() >= static_cast<size_t>(N * 3)) {
            raw_grad[i] = (conn_opt->centres[static_cast<size_t>(r * 3 + 0)] >= 0.0) ? 1.0 : -1.0;
          } else {
            raw_grad[i] = (r >= N / 2) ? 1.0 : -1.0;
          }
        } else {
          raw_grad[i] = static_cast<double>(i);
        }
      }
    } else {
      for (size_t i = 0; i < n_nodes; ++i) raw_grad[i] = static_cast<double>(i);
    }

    std::vector<double> final_vals(n_nodes, base_val);
    if (source == "CustomCSV" || source == "CustomFile") {
      final_vals = raw_grad;
    } else {
      double gmin = raw_grad[0], gmax = raw_grad[0];
      for (double v : raw_grad) {
        gmin = std::min(gmin, v);
        gmax = std::max(gmax, v);
      }
      const double span = gmax - gmin;
      for (size_t i = 0; i < n_nodes; ++i) {
        const double norm = (span > 1e-12) ? (2.0 * (raw_grad[i] - gmin) / span - 1.0) : 0.0;
        final_vals[i] = base_val + grad_scale * norm;
      }
    }

    sn.regional_model_params[param_name] = final_vals;

    const int64_t op = ctx.dao->register_operation(ctx.project_id, "MosaicApplyHeterogeneity", "4-FINISHED", {base_gid});
    std::string err;
    if (!ctx.dao->store_mosaic(ctx.project_id, mos, conn_opt ? &(*conn_opt) : nullptr, op, {base_gid}, &err)) {
      throw std::runtime_error("Failed storing MosaicNetwork: " + err);
    }

    std::string scalar_map_gid;
    if (conn_opt && conn_opt->number_of_regions > 0) {
      const int64_t n_reg = conn_opt->number_of_regions;
      tvb_gui::MatrixAnalysisData smat;
      smat.gid = tvb_gui::Uuid::generate();
      smat.analysis_kind = "RegionalScalarMap";
      smat.title = "Heterogeneity (" + param_name + ")";
      smat.shape = {1, n_reg};
      smat.array_data.assign(static_cast<size_t>(n_reg), base_val);
      for (size_t i = 0; i < n_nodes; ++i) {
        if (nodes[i] >= 0 && nodes[i] < n_reg) {
          smat.array_data[static_cast<size_t>(nodes[i])] = final_vals[i];
        }
      }
      smat.labels = {param_name};
      smat.connectivity_gid = conn_opt->gid;
      const int64_t op_hm = ctx.dao->register_operation(ctx.project_id, "HeterogeneityScalarMap", "4-FINISHED", {mos.gid.str()});
      if (ctx.dao->store_matrix_analysis(ctx.project_id, smat, op_hm, {mos.gid.str()})) {
        scalar_map_gid = smat.gid.str();
      }
    }

    // Plot regional parameter profile
    std::vector<double> xs(n_nodes);
    double vmin = final_vals[0], vmax = final_vals[0];
    for (size_t i = 0; i < n_nodes; ++i) {
      xs[i] = static_cast<double>(nodes[i]);
      vmin = std::min(vmin, final_vals[i]);
      vmax = std::max(vmax, final_vals[i]);
    }
    const double pad = std::max(1e-3, 0.15 * (vmax - vmin));
    Plot2DScene sc;
    sc.id = "mosaic_heterogeneity_profile";
    sc.title = "Regional Heterogeneity: " + sn.model_name + "." + param_name;
    sc.tab_label = "Regional Profile";
    char rbuf[48];
    std::snprintf(rbuf, sizeof(rbuf), "[%.3f, %.3f]", vmin, vmax);
    sc.badges = {
        {"Param", param_name, 0xF59E0BFFu},
        {"Source", source, 0xA855F7FFu},
        {"Nodes", std::to_string(n_nodes), 0x38BDF8FFu},
        {"Range", rbuf, 0x22C55EFFu},
    };
    sc.x_label = "Region Index";
    sc.y_label = param_name;
    sc.x_min = xs.front();
    sc.x_max = std::max(xs.front() + 1.0, xs.back());
    sc.y_min = vmin - pad;
    sc.y_max = vmax + pad;
    sc.polylines.push_back({param_name, xs, final_vals, 0xF59E0BFFu, false, 2.0f});
    sc.polylines.push_back({"Base", {sc.x_min, sc.x_max}, {base_val, base_val}, 0x64748BFFu, true, 1.0f});
    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf), "Applied %s (%s) across %zu nodes: [%.4f, %.4f]",
                  param_name.c_str(), source.c_str(), n_nodes, vmin, vmax);
    res.scenes.push_back(std::move(sc));

    res.ok = true;
    res.created_gids = {mos.gid.str()};
    res.created_types = {"MosaicNetwork"};
    res.summary = sbuf;
    res.payload = {
        {"mosaic_gid", mos.gid.str()},
        {"base_mosaic_gid", base_gid},
        {"scalar_map_gid", scalar_map_gid},
        {"subnet_idx", sn_idx},
        {"param_name", param_name},
        {"gradient_source", source},
        {"n_nodes", n_nodes},
        {"min_val", vmin},
        {"max_val", vmax},
        {"base_val", base_val},
        {"mosaic_summary", serialize_mosaic_summary(mos)},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ===========================================================================
// 1D. PARAMETER SPACE & FEATURE PIPELINE SPEC TOOLS (Layer 4)
// ===========================================================================

ToolSpec spec_param_space() {
  ToolSpec s;
  s.id = "param.space";
  s.title = "Define Parameter Space";
  s.category = "space";
  s.description =
      "Define a 1D or 2D parameter grid & prior specification for sweeps, SBI, and adjoint fitting, "
      "optionally seeding bounds directly from a DynamicsRange bifurcation analysis.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Mosaic Network", ParamKind::DatatypeRef, "Target MosaicNetwork GID (empty = latest)", "", 0, 0, false, {}, "MosaicNetwork"},
      {"dyn_range", "Dynamics Range (optional)", ParamKind::DatatypeRef, "Optional DynamicsRange to auto-seed parameter axis & bounds", "", 0, 0, false, {}, "DynamicsRange"},
      {"seed_from_dyn", "Seed From DynamicsRange", ParamKind::Bool, "Auto-select axis & suggested bounds from bound DynamicsRange", true, 0, 1, false, {}, ""},
      {"axis0_key", "Axis 0 Param Path", ParamKind::String, "Parameter path from Mosaic (e.g. s0.intra.a, inter0.a, s0.p.eta) — empty = auto", "", 0, 0, false, {}, ""},
      {"axis0_dist", "Axis 0 Distribution", ParamKind::Enum, "Prior distribution for Axis 0", "Uniform", 0, 0, false, {"Uniform", "LogNormal", "Normal"}, ""},
      {"axis0_lo", "Axis 0 Min (0=auto)", ParamKind::Float, "Axis 0 lower bound (when hi<=lo, auto-seeded)", 0.0, -100.0, 100.0, true, {}, ""},
      {"axis0_hi", "Axis 0 Max (0=auto)", ParamKind::Float, "Axis 0 upper bound (when hi<=lo, auto-seeded)", 0.0, -100.0, 100.0, true, {}, ""},
      {"axis0_steps", "Axis 0 Grid Steps", ParamKind::Int, "Number of grid points along Axis 0", 4, 2, 32, true, {}, ""},
      {"axis1_key", "Axis 1 Param Path", ParamKind::String, "Second parameter path (set 'none' for 1D space)", "", 0, 0, false, {}, ""},
      {"axis1_dist", "Axis 1 Distribution", ParamKind::Enum, "Prior distribution for Axis 1", "Uniform", 0, 0, false, {"Uniform", "LogNormal", "Normal"}, ""},
      {"axis1_lo", "Axis 1 Min (0=auto)", ParamKind::Float, "Axis 1 lower bound (when hi<=lo, auto-seeded)", 0.0, -100.0, 100.0, true, {}, ""},
      {"axis1_hi", "Axis 1 Max (0=auto)", ParamKind::Float, "Axis 1 upper bound (when hi<=lo, auto-seeded)", 0.0, -100.0, 100.0, true, {}, ""},
      {"axis1_steps", "Axis 1 Grid Steps", ParamKind::Int, "Number of grid points along Axis 1", 4, 2, 32, true, {}, ""},
  };
  return s;
}

ToolResult run_param_space(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "param.space";
  try {
    require_dao(ctx, "param.space");
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("mosaic_gid", std::string()), "MosaicNetwork");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicNetwork " + mos_gid);

    const auto avail = mos_opt->available_sweep_params();
    if (avail.empty()) throw std::runtime_error("MosaicNetwork has no sweepable parameters");
    nlohmann::json avail_json = serialize_available_params(*mos_opt);

    const bool seed_from_dyn = req.value("seed_from_dyn", true);
    const bool has_dyn = req.contains("dyn_range") && req["dyn_range"].is_object();
    const nlohmann::json dyn = has_dyn ? req["dyn_range"] : nlohmann::json::object();
    const std::string dyn_kind = has_dyn ? dyn.value("kind", std::string()) : std::string();

    bool seeded_from_dyn = false;

    // Resolve Axis 0
    const std::string k0_req = req.value("axis0_key", std::string());
    const std::string dist0 = req.value("axis0_dist", std::string("Uniform"));
    double lo0 = req.value("axis0_lo", 0.0);
    double hi0 = req.value("axis0_hi", 0.0);
    if (!std::isfinite(lo0) || !std::isfinite(hi0)) {
      throw std::invalid_argument("param.space: axis0_lo/axis0_hi must be finite");
    }
    if (lo0 > hi0 && lo0 != 0.0 && hi0 != 0.0) {
      std::swap(lo0, hi0);
    }
    const int steps0 = std::clamp(req.value("axis0_steps", 4), 2, 32);

    const tvb_gui::SweepTargetInfo* dyn_t0 = nullptr;
    if (has_dyn) {
      const std::string dp0 = (dyn_kind == "range_2d")
                                  ? dyn.value("param1", std::string())
                                  : dyn.value("param_name", std::string());
      if (!dp0.empty()) dyn_t0 = find_sweep_target_by_key(avail, dp0);
    }

    const tvb_gui::SweepTargetInfo* t0_info = nullptr;
    if (!k0_req.empty()) {
      t0_info = find_sweep_target_by_key(avail, k0_req);
      if (!t0_info) {
        throw std::invalid_argument("param.space: axis0_key '" + k0_req + "' not found on Mosaic");
      }
    } else if (seed_from_dyn && dyn_t0) {
      t0_info = dyn_t0;
    }
    if (!t0_info) t0_info = &avail[0];

    if (seed_from_dyn && has_dyn && hi0 <= lo0) {
      if (dyn_t0 && dyn_t0->key == t0_info->key) {
        const double slo = (dyn_kind == "range_2d")
                               ? dyn.value("suggested_p1_lo", dyn.value("p1_min", 0.0))
                               : dyn.value("suggested_lo", dyn.value("p_min", 0.0));
        const double shi = (dyn_kind == "range_2d")
                               ? dyn.value("suggested_p1_hi", dyn.value("p1_max", 0.0))
                               : dyn.value("suggested_hi", dyn.value("p_max", 0.0));
        if (std::isfinite(slo) && std::isfinite(shi) && shi > slo) {
          lo0 = slo;
          hi0 = shi;
          seeded_from_dyn = true;
        }
      }
    }
    if (hi0 <= lo0) {
      lo0 = t0_info->domain.lo;
      hi0 = (t0_info->domain.hi > t0_info->domain.lo) ? t0_info->domain.hi : (t0_info->domain.lo + 1.0);
    }

    // Resolve Axis 1 (optional — set "none" for 1D)
    const std::string k1_req = req.value("axis1_key", std::string());
    const bool want_axis1 = (k1_req != "none" && k1_req != "NONE" && k1_req != "-" && avail.size() >= 2u);
    const std::string dist1 = req.value("axis1_dist", std::string("Uniform"));
    double lo1 = req.value("axis1_lo", 0.0);
    double hi1 = req.value("axis1_hi", 0.0);
    if (!std::isfinite(lo1) || !std::isfinite(hi1)) {
      throw std::invalid_argument("param.space: axis1_lo/axis1_hi must be finite");
    }
    if (lo1 > hi1 && lo1 != 0.0 && hi1 != 0.0) {
      std::swap(lo1, hi1);
    }
    const int steps1 = std::clamp(req.value("axis1_steps", 4), 2, 32);

    const tvb_gui::SweepTargetInfo* t1_info = nullptr;
    if (want_axis1) {
      if (!k1_req.empty()) {
        t1_info = find_sweep_target_by_key(avail, k1_req);
        if (!t1_info) {
          throw std::invalid_argument("param.space: axis1_key '" + k1_req + "' not found on Mosaic");
        }
        if (t1_info->key == t0_info->key) {
          throw std::invalid_argument("param.space: axis0 and axis1 must be distinct parameters (both '" +
                                      t0_info->key + "')");
        }
      } else if (seed_from_dyn && has_dyn && dyn_kind == "range_2d") {
        const std::string dp1 = dyn.value("param2", std::string());
        if (!dp1.empty()) t1_info = find_sweep_target_by_key(avail, dp1);
      }
      if (!t1_info || t1_info->key == t0_info->key) {
        const size_t cand_idx = std::min<size_t>(2u, avail.size() - 1u);
        t1_info = &avail[cand_idx];
        if (t1_info->key == t0_info->key) {
          for (const auto& st : avail) {
            if (st.key != t0_info->key) {
              t1_info = &st;
              break;
            }
          }
        }
      }
      if (t1_info && t1_info->key == t0_info->key) {
        throw std::invalid_argument("param.space: axis0 and axis1 must be distinct parameters (both '" +
                                    t0_info->key + "')");
      }
      if (seed_from_dyn && has_dyn && dyn_kind == "range_2d" && hi1 <= lo1) {
        const std::string dp1 = dyn.value("param2", std::string());
        const auto* dyn_t1 = !dp1.empty() ? find_sweep_target_by_key(avail, dp1) : nullptr;
        if (dyn_t1 && dyn_t1->key == t1_info->key) {
          const double slo = dyn.value("suggested_p2_lo", dyn.value("p2_min", 0.0));
          const double shi = dyn.value("suggested_p2_hi", dyn.value("p2_max", 0.0));
          if (std::isfinite(slo) && std::isfinite(shi) && shi > slo) {
            lo1 = slo;
            hi1 = shi;
            seeded_from_dyn = true;
          }
        }
      }
      if (hi1 <= lo1) {
        lo1 = t1_info->domain.lo;
        hi1 = (t1_info->domain.hi > t1_info->domain.lo) ? t1_info->domain.hi : (t1_info->domain.lo + 1.0);
      }
    }

    nlohmann::json axes_json = nlohmann::json::array();
    axes_json.push_back({
        {"key", t0_info->key},
        {"description", t0_info->description},
        {"dist", dist0},
        {"lo", lo0},
        {"hi", hi0},
        {"steps", steps0},
    });
    int total_pts = steps0;
    if (t1_info) {
      axes_json.push_back({
          {"key", t1_info->key},
          {"description", t1_info->description},
          {"dist", dist1},
          {"lo", lo1},
          {"hi", hi1},
          {"steps", steps1},
      });
      total_pts *= steps1;
    }

    // Build Parameter Space / Grid Preview Plot2DScene
    Plot2DScene sc;
    sc.id = "param_space_grid";
    sc.x_label = t0_info->key + " (" + dist0 + ")";
    const double pad_x = 0.08 * std::max(1e-6, hi0 - lo0);
    sc.x_min = lo0 - pad_x;
    sc.x_max = hi0 + pad_x;

    if (t1_info) {
      sc.title = "Parameter Space: " + t0_info->key + " x " + t1_info->key +
                 " (" + std::to_string(steps0) + "x" + std::to_string(steps1) + "=" +
                 std::to_string(total_pts) + " pts)";
      sc.y_label = t1_info->key + " (" + dist1 + ")";
      const double pad_y = 0.08 * std::max(1e-6, hi1 - lo1);
      sc.y_min = lo1 - pad_y;
      sc.y_max = hi1 + pad_y;

      PlotPolyline box;
      box.label = "Domain";
      box.xs = {lo0, hi0, hi0, lo0, lo0};
      box.ys = {lo1, lo1, hi1, hi1, lo1};
      box.color_rgba = 0x38BDF8FFu;
      box.dashed = true;
      box.width = 1.6f;
      sc.polylines.push_back(std::move(box));

      const int max_mk = 256;
      int emitted = 0;
      for (int i = 0; i < steps0 && emitted < max_mk; ++i) {
        const double xv = lo0 + (hi0 - lo0) * i / std::max(1, steps0 - 1);
        for (int j = 0; j < steps1 && emitted < max_mk; ++j) {
          const double yv = lo1 + (hi1 - lo1) * j / std::max(1, steps1 - 1);
          PlotMarker mk;
          mk.x = xv;
          mk.y = yv;
          mk.shape = "circle_filled";
          mk.color_rgba = 0x22C55EFFu;
          mk.size = 5.0f;
          mk.tag = "grid";
          sc.markers.push_back(std::move(mk));
          ++emitted;
        }
      }
    } else {
      sc.title = "1D Parameter Space: " + t0_info->key + " (" + std::to_string(steps0) + " pts)";
      sc.y_label = "Grid";
      sc.y_min = 0.0;
      sc.y_max = 1.0;

      PlotPolyline span_line;
      span_line.label = "Domain";
      span_line.xs = {lo0, hi0};
      span_line.ys = {0.5, 0.5};
      span_line.color_rgba = 0x38BDF8FFu;
      span_line.width = 2.0f;
      sc.polylines.push_back(std::move(span_line));

      for (int i = 0; i < steps0; ++i) {
        const double xv = lo0 + (hi0 - lo0) * i / std::max(1, steps0 - 1);
        sc.markers.push_back({"", t0_info->key + "=" + std::to_string(xv), xv, 0.5,
                              "circle_filled", 0x22C55EFFu, 6.0f, "grid"});
      }
    }

    // Overlay DynamicsRange bifurcation markers only when Axis 0 matches the continuation parameter
    if (has_dyn && dyn_t0 && dyn_t0->key == t0_info->key &&
        dyn.contains("bifurcation_points") && dyn["bifurcation_points"].is_array()) {
      const double y_mid = 0.5 * (sc.y_min + sc.y_max);
      bool labeled_bif = false;
      for (const auto& bp : dyn["bifurcation_points"]) {
        if (!bp.is_object() || !bp.contains("value") || !bp["value"].is_number()) continue;
        const double bv = bp["value"].get<double>();
        const std::string blbl = bp.value("label", std::string("BP"));
        PlotPolyline vline;
        vline.label = labeled_bif ? "" : "Bifurcation";
        labeled_bif = true;
        vline.xs = {bv, bv};
        vline.ys = {sc.y_min, sc.y_max};
        vline.color_rgba = 0xF97316FFu;
        vline.dashed = true;
        vline.width = 1.5f;
        sc.polylines.push_back(std::move(vline));

        sc.markers.push_back({blbl, blbl + " at " + std::to_string(bv), bv, y_mid,
                              "diamond", 0xF97316FFu, 8.0f, "bifurcation"});
      }
    }

    res.ok = true;
    res.created_types = {"ParameterSpace"};
    res.summary = (t1_info ? ("2D Space: " + t0_info->key + " x " + t1_info->key)
                           : ("1D Space: " + t0_info->key)) +
                  " (" + std::to_string(total_pts) + " grid pts" +
                  (seeded_from_dyn ? ", seeded from DynamicsRange)" : ")");
    res.payload = {
        {"parameter_space", {
            {"mosaic_gid", mos_gid},
            {"axes", std::move(axes_json)},
            {"total_grid_points", total_pts},
            {"seeded_from_dyn", seeded_from_dyn},
        }},
        {"available_params", std::move(avail_json)},
    };
    res.scenes.push_back(std::move(sc));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_feature_pipeline() {
  ToolSpec s;
  s.id = "feature.pipeline";
  s.title = "Feature Extraction Pipeline";
  s.category = "space";
  s.description =
      "Specify summary features, transient burn-in window, and display metric for "
      "parameter sweeps (PSE) and Simulation-Based Inference (SBI).";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"burn_in_ms", "Burn-in (ms)", ParamKind::Float, "Initial transient discard window in ms", 20.0, 0.0, 5000.0, true, {}, ""},
      {"feat_mean", "Mean", ParamKind::Bool, "Extract temporal mean", true, 0, 1, false, {}, ""},
      {"feat_std", "Std Dev", ParamKind::Bool, "Extract temporal standard deviation", true, 0, 1, false, {}, ""},
      {"feat_rms", "RMS", ParamKind::Bool, "Extract root-mean-square amplitude", true, 0, 1, false, {}, ""},
      {"feat_avg_power", "Average Power", ParamKind::Bool, "Extract mean signal power", true, 0, 1, false, {}, ""},
      {"feat_fc_summary", "FC Summary", ParamKind::Bool, "Extract functional connectivity summary statistics", false, 0, 1, false, {}, ""},
      {"feat_fcd_summary", "FCD Summary", ParamKind::Bool, "Extract dynamic FC summary statistics", false, 0, 1, false, {}, ""},
      {"feat_kuramoto", "Kuramoto Sync", ParamKind::Bool, "Extract Kuramoto order-parameter synchrony", false, 0, 1, false, {}, ""},
      {"display_metric", "Display Metric", ParamKind::Enum, "Primary metric plotted by sweeps", "rms", 0, 0, false,
       {"rms", "std", "mean", "average_power", "fc_summary", "fcd_summary", "kuramoto_sync"}, ""},
  };
  return s;
}

ToolResult run_feature_pipeline(const WorkbenchContext& /*ctx*/, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "feature.pipeline";
  try {
    const double burn_in_ms = std::clamp(req.value("burn_in_ms", 20.0), 0.0, 5000.0);
    const std::string display_metric = req.value("display_metric", std::string("rms"));

    std::vector<std::string> features;
    if (req.value("feat_mean", true)) features.push_back("mean");
    if (req.value("feat_std", true)) features.push_back("std");
    if (req.value("feat_rms", true)) features.push_back("rms");
    if (req.value("feat_avg_power", true)) features.push_back("average_power");
    if (req.value("feat_fc_summary", false)) features.push_back("fc_summary");
    if (req.value("feat_fcd_summary", false)) features.push_back("fcd_summary");
    if (req.value("feat_kuramoto", false)) features.push_back("kuramoto_sync");
    if (features.empty()) features.push_back(display_metric.empty() ? "rms" : display_metric);

    std::string flist;
    for (size_t i = 0; i < features.size(); ++i) {
      if (i > 0) flist += ", ";
      flist += features[i];
    }

    res.ok = true;
    res.created_types = {"FeaturePipeline"};
    res.summary = "Features [" + flist + "] (burn-in " +
                  std::to_string(static_cast<int>(std::lround(burn_in_ms))) +
                  "ms, display=" + display_metric + ")";
    res.payload = {
        {"feature_pipeline", {
            {"burn_in_ms", burn_in_ms},
            {"features", features},
            {"display_metric", display_metric},
        }},
    };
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
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (builds fresh Mosaic when Base Mosaic is unset)", "", 0, 0, false, {}, "Connectivity"},
      {"model", "Neural Mass Model", ParamKind::Enum, "TVB neural mass model", "Generic2dOscillator", 0, 0, false, builtin_model_names(), ""},
      {"coupling", "Coupling (a)", ParamKind::Float, "Intra-network linear coupling strength", 0.15, 0.0, 2.0, true, {}, ""},
      {"noise", "Noise (nsig)", ParamKind::Float, "Additive Gaussian noise amplitude", 0.001, 0.0, 0.2, true, {}, ""},
      {"conduction_speed", "Conduction Speed (mm/ms)", ParamKind::Float, "Axonal conduction speed for tract delays", 4.0, 0.1, 100.0, true, {}, ""},
      {"enable_delays", "Enable Delays", ParamKind::Bool, "Enable distance-based axonal transmission delays", true, 0, 0, false, {}, ""},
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
    const bool has_speed = req.contains("conduction_speed") && req["conduction_speed"].is_number();
    const double conduction_speed = has_speed
        ? std::clamp(req["conduction_speed"].get<double>(), 0.1, 100.0)
        : 4.0;
    const bool has_delays = req.contains("enable_delays") && req["enable_delays"].is_boolean();
    const bool enable_delays = has_delays ? req["enable_delays"].get<bool>() : true;
    const std::string custom_title = req.value("title", std::string());

    const std::string explicit_mos_gid = req.value("mosaic_gid", std::string());
    const std::string explicit_conn_gid = req.value("conn_gid", std::string());
    std::string base_mos_gid;
    if (!explicit_mos_gid.empty() || explicit_conn_gid.empty()) {
      base_mos_gid = resolve_gid_optional(
          *ctx.dao, ctx.project_id, explicit_mos_gid, "MosaicNetwork");
    }
    std::optional<tvb_gui::MosaicConfigData> base_mos;
    if (!base_mos_gid.empty()) {
      base_mos = ctx.dao->load_mosaic(base_mos_gid);
    }

    std::string conn_gid = explicit_conn_gid;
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
      bool conn_mismatch = false;
      if (conn_opt) {
        if (!base_mos->connectivity_gid.is_null() &&
            base_mos->connectivity_gid != conn_opt->gid) {
          conn_mismatch = true;
        } else if (!base_mos->subnets.empty() &&
                   !base_mos->validate_partition(conn_opt->number_of_regions)) {
          conn_mismatch = true;
        }
      }
      if (conn_mismatch && conn_opt) {
        mos = tvb_gui::MosaicConfigData::make_default_for_connectivity(*conn_opt, model);
        inputs.push_back(conn_gid);
      } else {
        mos = *base_mos;
        inputs.push_back(base_mos_gid);
        if (conn_opt && mos.connectivity_gid.is_null()) mos.connectivity_gid = conn_opt->gid;
      }
    } else if (conn_opt) {
      mos = tvb_gui::MosaicConfigData::make_default_for_connectivity(*conn_opt, model);
      inputs.push_back(conn_gid);
    } else {
      throw std::runtime_error(
          "mosaic.configure: requires an existing MosaicNetwork or Connectivity in the active project");
    }

    mos.gid = tvb_gui::Uuid::generate();
    mos.simulation_length_ms = length_ms;
    if (has_speed) mos.conduction_speed = conduction_speed;
    if (has_delays) mos.enable_delays = enable_delays;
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
        {"conduction_speed", mos.conduction_speed},
        {"enable_delays", mos.enable_delays},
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

    std::optional<tvb_gui::SurfaceData> surf_opt;
    std::optional<tvb_gui::RegionMappingData> rm_opt;
    std::optional<tvb_gui::ProjectionMatrixData> proj_opt;
    std::optional<tvb_gui::SensorsData> sens_opt;
    bool needs_proj = false;
    std::string req_proj_gid;
    std::string req_sens_gid;
    for (const auto& mc : mos.monitors) {
      if (mc.kind == tvb::ir::MonitorKind::EEG ||
          mc.kind == tvb::ir::MonitorKind::MEG ||
          mc.kind == tvb::ir::MonitorKind::iEEG ||
          mc.kind == tvb::ir::MonitorKind::Projection) {
        needs_proj = true;
        if (req_proj_gid.empty() && !mc.projection_gid.is_null()) {
          req_proj_gid = mc.projection_gid.str();
        }
        if (req_sens_gid.empty() && !mc.sensors_gid.is_null()) {
          req_sens_gid = mc.sensors_gid.str();
        }
      }
    }
    if (needs_proj) {
      const std::string proj_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req_proj_gid, "ProjectionMatrix");
      if (!proj_gid.empty()) proj_opt = ctx.dao->load_projection(proj_gid);
      const std::string sens_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req_sens_gid, "Sensors");
      if (!sens_gid.empty()) sens_opt = ctx.dao->load_sensors(sens_gid);
      const std::string req_rm_gid =
          !mos.region_mapping_gid.is_null() ? mos.region_mapping_gid.str() : std::string();
      const std::string rm_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req_rm_gid, "RegionMapping");
      if (!rm_gid.empty()) rm_opt = ctx.dao->load_region_mapping(rm_gid);
      const std::string req_surf_gid =
          !mos.surface_gid.is_null() ? mos.surface_gid.str() : std::string();
      const std::string surf_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req_surf_gid, "Surface");
      if (!surf_gid.empty()) surf_opt = ctx.dao->load_surface(surf_gid);

      if (rm_opt && !rm_opt->connectivity_gid.is_null() &&
          rm_opt->connectivity_gid.str() != conn_gid) {
        rm_opt.reset();
        surf_opt.reset();
      }
      if (proj_opt) {
        const size_t n_src = static_cast<size_t>(std::max<int64_t>(0, proj_opt->n_sources));
        const size_t n_reg = static_cast<size_t>(conn_opt->number_of_regions);
        bool proj_compat = (proj_opt->n_sensors > 0 && proj_opt->n_sources > 0);
        if (proj_compat) {
          for (const auto& mc : mos.monitors) {
            if (mc.kind != tvb::ir::MonitorKind::EEG &&
                mc.kind != tvb::ir::MonitorKind::MEG &&
                mc.kind != tvb::ir::MonitorKind::iEEG &&
                mc.kind != tvb::ir::MonitorKind::Projection) {
              continue;
            }
            const size_t expected_cols = (mc.is_local && mc.subnet_idx >= 0 &&
                                          static_cast<size_t>(mc.subnet_idx) < mos.subnets.size())
                                             ? mos.subnets[static_cast<size_t>(mc.subnet_idx)].node_indices.size()
                                             : n_reg;
            const bool ok_for_mc =
                (n_src == expected_cols) ||
                (mc.is_local && n_src == n_reg) ||
                (rm_opt && n_src == rm_opt->array_data.size());
            if (!ok_for_mc) {
              proj_compat = false;
              break;
            }
          }
        }
        if (!proj_compat) {
          proj_opt.reset();
          sens_opt.reset();
        }
      }
    }

    tvb_gui::app::JobManager local_jm;
    if (!local_jm.launch_single_simulation(
            *ctx.dao, ctx.project_id, mos, *conn_opt,
            surf_opt ? &(*surf_opt) : nullptr,
            rm_opt ? &(*rm_opt) : nullptr,
            proj_opt ? &(*proj_opt) : nullptr,
            sens_opt ? &(*sens_opt) : nullptr,
            {mos_gid, conn_gid})) {
      throw std::runtime_error("Failed to launch single simulation");
    }
    auto ev = wait_local_job(local_jm, cancel_flag);
    if (!ev.success) throw std::runtime_error(ev.message.empty() ? "Simulation failed" : ev.message);

    res.ok = true;
    res.created_gids = ev.created_gids;
    res.created_types = ev.created_types;
    std::string sub_desc;
    for (size_t i = 0; i < mos.subnets.size(); ++i) {
      if (i > 0) sub_desc += "+";
      sub_desc += mos.subnets[i].name + "(" + std::to_string(mos.subnets[i].node_indices.size()) + "n)";
    }
    res.summary = "Simulated " + std::to_string(mos.subnets.size()) + " subnet(s) [" + sub_desc +
                  "], " + std::to_string(mos.inter_projections.size()) + " proj(s), " +
                  std::to_string(ev.created_gids.size()) + " monitor(s), " +
                  std::to_string(conn_opt->number_of_regions) + " regions";
    if (!ev.created_gids.empty()) {
      res.payload = {
          {"ts_gid", ev.created_gids[0]},
          {"ts_gids", ev.created_gids},
          {"mosaic_gid", mos_gid},
          {"conn_gid", conn_gid},
          {"mosaic_summary", serialize_mosaic_summary(mos, conn_opt->number_of_regions)},
      };
      for (size_t gi = 0; gi < ev.created_gids.size(); ++gi) {
        if (auto ts = ctx.dao->load_timeseries(ev.created_gids[gi])) {
          const bool use_mos_channels =
              (ts->time_series_type == "TimeSeriesRegion" && ts->sensors_gid.is_null() &&
               ts->shape[2] == conn_opt->number_of_regions);
          Plot2DScene sc = make_timeseries_scene(*ts, 6, use_mos_channels ? &mos : nullptr);
          sc.id = (gi == 0) ? std::string("timeseries") : ("timeseries_" + std::to_string(gi));
          res.scenes.push_back(std::move(sc));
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

ToolSpec spec_explore_run_sweep() {
  ToolSpec s;
  s.id = "explore.run_sweep";
  s.title = "Run SIMD Parameter Sweep (PSE)";
  s.category = "explore";
  s.description = "Run a 1D or 2D multithreaded SIMD parameter sweep on the active Mosaic, store PseSweepGroup, and render metric heatmap or curve.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config", ParamKind::DatatypeRef, "MosaicConfig GID (empty = latest)", "", 0, 0, false, {}, "MosaicConfig"},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity"},
      {"param_space", "Parameter Space (optional)", ParamKind::DatatypeRef, "Optional ParameterSpace spec overriding axes, bounds, and steps", "", 0, 0, false, {}, "ParameterSpace"},
      {"feature_pipeline", "Feature Pipeline (optional)", ParamKind::DatatypeRef, "Optional FeaturePipeline spec selecting display metric", "", 0, 0, false, {}, "FeaturePipeline"},
      {"axis0_idx", "Axis 0 Param Index", ParamKind::Int, "Index into available_sweep_params() (used if param_space unset)", 0, 0, 64, true, {}, ""},
      {"axis1_idx", "Axis 1 Param Index", ParamKind::Int, "Index into available_sweep_params() (used if param_space unset)", 2, 0, 64, true, {}, ""},
      {"n_steps", "Grid Steps / Axis", ParamKind::Int, "Points per sweep axis (used if param_space unset)", 4, 2, 32, true, {}, ""},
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
    const bool has_ps = req.contains("param_space") && req["param_space"].is_object() &&
                        req["param_space"].contains("axes") && req["param_space"]["axes"].is_array() &&
                        !req["param_space"]["axes"].empty();
    std::string req_mos_gid = req.value("mosaic_gid", std::string());
    if (req_mos_gid.empty() && has_ps) {
      req_mos_gid = req["param_space"].value("mosaic_gid", std::string());
    }
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req_mos_gid, "MosaicConfig");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicConfig " + mos_gid);
    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && !mos_opt->connectivity_gid.is_null()) conn_gid = mos_opt->connectivity_gid.str();
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);

    const auto avail = mos_opt->available_sweep_params();
    if (avail.empty()) throw std::runtime_error("Mosaic has no sweepable parameters");

    auto linspace_vals = [](double lo, double hi, int steps) {
      std::vector<double> vs(static_cast<size_t>(steps));
      const double eff_hi = (hi > lo) ? hi : (lo + 1.0);
      for (int k = 0; k < steps; ++k) {
        vs[static_cast<size_t>(k)] = lo + (eff_hi - lo) * k / std::max(1, steps - 1);
      }
      return vs;
    };

    tvb_gui::app::SweepJobSpec sw;
    sw.mosaic = *mos_opt;
    if (req.contains("length_ms") && req["length_ms"].is_number() &&
        req["length_ms"].get<double>() > 0.0) {
      sw.mosaic.simulation_length_ms = req["length_ms"].get<double>();
    }
    sw.conn = *conn_opt;
    sw.inputs = {mos_gid, conn_gid};

    if (has_ps) {
      const auto& ps_axes = req["param_space"]["axes"];
      const size_t n_ax = std::min<size_t>(2u, ps_axes.size());
      for (size_t a = 0; a < n_ax; ++a) {
        const auto& ax = ps_axes[a];
        const std::string key = ax.value("key", std::string());
        const auto* st = find_sweep_target_by_key(avail, key);
        if (!st) {
          throw std::invalid_argument("explore.run_sweep: ParameterSpace axis key '" + key +
                                      "' not found on Mosaic");
        }
        const int steps = std::clamp(ax.value("steps", 4), 2, 32);
        const double lo = ax.value("lo", st->domain.lo);
        const double hi = ax.value("hi", st->domain.hi);
        sw.axis_targets.push_back(*st);
        sw.axes.push_back({st->key, linspace_vals(lo, hi, steps)});
      }
    } else {
      if (avail.size() < 2u) throw std::runtime_error("Mosaic has fewer than 2 sweepable parameters");
      const size_t i0 = static_cast<size_t>(std::clamp(req.value("axis0_idx", 0), 0, static_cast<int>(avail.size() - 1)));
      size_t i1 = static_cast<size_t>(std::clamp(req.value("axis1_idx", 2), 0, static_cast<int>(avail.size() - 1)));
      if (i1 == i0) i1 = (i0 + 1u) % avail.size();
      const int n_steps = std::clamp(req.value("n_steps", 4), 2, 32);
      sw.axis_targets = {avail[i0], avail[i1]};
      sw.axes = {
          {avail[i0].key, linspace_vals(avail[i0].domain.lo, avail[i0].domain.hi, n_steps)},
          {avail[i1].key, linspace_vals(avail[i1].domain.lo, avail[i1].domain.hi, n_steps)},
      };
    }

    const std::string ax0_key = sw.axes[0].name;
    const std::string ax1_key = (sw.axes.size() >= 2u) ? sw.axes[1].name : std::string();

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
      std::string chosen_metric;
      if (auto pse = ctx.dao->load_pse_group(ev.created_gids[0])) {
        if (!pse->metric_names.empty()) {
          const size_t M = pse->metric_names.size();
          int mi = std::clamp(req.value("metric_idx", 0), 0, static_cast<int>(M - 1));
          if (req.contains("feature_pipeline") && req["feature_pipeline"].is_object()) {
            const std::string dm = req["feature_pipeline"].value("display_metric", std::string());
            for (size_t k = 0; k < M; ++k) {
              if (pse->metric_names[k] == dm) {
                mi = static_cast<int>(k);
                break;
              }
            }
          }
          chosen_metric = pse->metric_names[static_cast<size_t>(mi)];

          if (pse->axes.size() >= 2u) {
            const int nx = static_cast<int>(pse->axes[0].values.size());
            const int ny = static_cast<int>(pse->axes[1].values.size());
            std::vector<double> grid(static_cast<size_t>(nx * ny), 0.0);
            for (int ix = 0; ix < nx; ++ix) {
              for (int iy = 0; iy < ny; ++iy) {
                const int p = ix * ny + iy;
                if (static_cast<size_t>(p) * M + mi < pse->metric_values.size()) {
                  // Row 0 renders at top (y_max) across all 5 UI surfaces.
                  grid[static_cast<size_t>((nx - 1 - ix) * ny + iy)] =
                      pse->metric_values[static_cast<size_t>(p) * M + mi];
                }
              }
            }
            res.scenes.push_back(make_heatmap_scene(
                "pse_heatmap",
                "PSE " + chosen_metric + " (" + pse->axes[0].name + " vs " + pse->axes[1].name + ")",
                pse->axes[1].name, pse->axes[0].name, nx, ny, grid, false,
                pse->axes[1].values.front(), pse->axes[1].values.back(),
                pse->axes[0].values.front(), pse->axes[0].values.back()));
          } else if (pse->axes.size() == 1u && !pse->axes[0].values.empty()) {
            const int nx = static_cast<int>(pse->axes[0].values.size());
            std::vector<double> ys(static_cast<size_t>(nx), 0.0);
            double ymin = std::numeric_limits<double>::infinity();
            double ymax = -std::numeric_limits<double>::infinity();
            for (int p = 0; p < nx && static_cast<size_t>(p) * M + mi < pse->metric_values.size(); ++p) {
              ys[static_cast<size_t>(p)] = pse->metric_values[static_cast<size_t>(p) * M + mi];
              if (std::isfinite(ys[static_cast<size_t>(p)])) {
                ymin = std::min(ymin, ys[static_cast<size_t>(p)]);
                ymax = std::max(ymax, ys[static_cast<size_t>(p)]);
              }
            }
            Plot2DScene sc;
            sc.id = "pse_curve";
            sc.title = "1D PSE " + chosen_metric + " (" + pse->axes[0].name + ")";
            sc.x_label = pse->axes[0].name;
            sc.y_label = chosen_metric;
            sc.x_min = pse->axes[0].values.front();
            sc.x_max = pse->axes[0].values.back();
            if (sc.x_max <= sc.x_min) sc.x_max = sc.x_min + 1.0;
            if (!std::isfinite(ymin) || ymax <= ymin) {
              sc.y_min = -1.0;
              sc.y_max = 1.0;
            } else {
              const double pad = 0.08 * (ymax - ymin);
              sc.y_min = ymin - pad;
              sc.y_max = ymax + pad;
            }
            sc.polylines.push_back({chosen_metric, pse->axes[0].values, std::move(ys),
                                    0x38BDF8FFu, false, 2.2f});
            res.scenes.push_back(std::move(sc));
          }
        }
      }
      res.payload = {
          {"pse_gid", ev.created_gids[0]},
          {"axis0", ax0_key},
          {"axis1", ax1_key},
          {"n_axes", ax1_key.empty() ? 1 : 2},
          {"display_metric", chosen_metric},
      };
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
      {"param_space", "Parameter Space (optional)", ParamKind::DatatypeRef, "Optional ParameterSpace defining prior dimensions & distributions", "", 0, 0, false, {}, "ParameterSpace"},
      {"feature_pipeline", "Feature Pipeline (optional)", ParamKind::DatatypeRef, "Optional FeaturePipeline defining summary features & burn-in", "", 0, 0, false, {}, "FeaturePipeline"},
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
    const bool has_ps = req.contains("param_space") && req["param_space"].is_object() &&
                        req["param_space"].contains("axes") && req["param_space"]["axes"].is_array() &&
                        !req["param_space"]["axes"].empty();
    std::string req_mos_gid = req.value("mosaic_gid", std::string());
    if (req_mos_gid.empty() && has_ps) {
      req_mos_gid = req["param_space"].value("mosaic_gid", std::string());
    }
    const std::string mos_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req_mos_gid, "MosaicConfig");
    auto mos_opt = ctx.dao->load_mosaic(mos_gid);
    if (!mos_opt) throw std::runtime_error("Could not load MosaicConfig " + mos_gid);
    std::string conn_gid = req.value("conn_gid", std::string());
    if (conn_gid.empty() && !mos_opt->connectivity_gid.is_null()) conn_gid = mos_opt->connectivity_gid.str();
    conn_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, conn_gid, "Connectivity");
    auto conn_opt = ctx.dao->load_connectivity(conn_gid);
    if (!conn_opt) throw std::runtime_error("Could not load Connectivity " + conn_gid);

    const auto avail = mos_opt->available_sweep_params();
    if (avail.empty()) throw std::runtime_error("Mosaic has no sweepable parameters");

    tvb_gui::app::MonteCarloJobSpec mc;
    mc.mosaic = *mos_opt;
    if (req.contains("length_ms") && req["length_ms"].is_number() &&
        req["length_ms"].get<double>() > 0.0) {
      mc.mosaic.simulation_length_ms = req["length_ms"].get<double>();
    }
    mc.conn = *conn_opt;
    mc.n_sims = std::clamp(req.value("n_sims", 64), 16, 8192);
    mc.burn_in_ms = req.value("burn_in_ms", 20.0);
    mc.inputs = {mos_gid, conn_gid};

    std::vector<std::string> prior_dists;
    if (has_ps) {
      for (const auto& ax : req["param_space"]["axes"]) {
        const std::string key = ax.value("key", std::string());
        const auto* st = find_sweep_target_by_key(avail, key);
        if (!st) {
          throw std::invalid_argument("sbi.sample_bank: ParameterSpace axis key '" + key +
                                      "' not found on Mosaic");
        }
        double lo = ax.value("lo", st->domain.lo);
        double hi = ax.value("hi", st->domain.hi);
        if (hi <= lo) hi = lo + 1.0;
        const std::string dist = ax.value("dist", std::string("Uniform"));

        if (dist == "LogNormal") {
          const double p_lo = std::max(1e-3, (lo > 0.0) ? lo : ((hi > 0.0) ? hi * 0.05 : 1e-2));
          const double p_hi = std::max(p_lo * 1.5, hi);
          const double llo = std::log(p_lo);
          const double lhi = std::log(p_hi);
          const double mu = 0.5 * (llo + lhi);
          const double sigma = std::clamp((lhi - llo) / 4.0, 0.05, 1.5);
          mc.prior.dims.push_back(tvb::infer::PriorSpec1D::log_normal(mu, sigma, st->key));
        } else if (dist == "Normal") {
          const double mu = 0.5 * (lo + hi);
          const double sigma = std::max(1e-3, (hi - lo) / 4.0);
          mc.prior.dims.push_back(tvb::infer::PriorSpec1D::normal(mu, sigma, st->key));
        } else {
          mc.prior.dims.push_back(tvb::infer::PriorSpec1D::box_uniform(lo, hi, st->key));
        }
        mc.targets.push_back({st->target, st->target_idx, st->param_idx, st->node_idx, st->stim_idx});
        mc.param_names.push_back(st->key);
        prior_dists.push_back(dist);
      }
    } else {
      if (avail.size() < 2u) throw std::runtime_error("Mosaic has fewer than 2 sweepable parameters");
      const size_t i0 = static_cast<size_t>(std::clamp(req.value("param0_idx", 0), 0, static_cast<int>(avail.size() - 1)));
      size_t i1 = static_cast<size_t>(std::clamp(req.value("param1_idx", 2), 0, static_cast<int>(avail.size() - 1)));
      if (i1 == i0) i1 = (i0 + 1u) % avail.size();
      mc.prior.dims = {
          tvb::infer::PriorSpec1D::box_uniform(avail[i0].domain.lo, avail[i0].domain.hi, avail[i0].key),
          tvb::infer::PriorSpec1D::box_uniform(avail[i1].domain.lo, avail[i1].domain.hi, avail[i1].key),
      };
      mc.targets = {
          {avail[i0].target, avail[i0].target_idx, avail[i0].param_idx, avail[i0].node_idx, avail[i0].stim_idx},
          {avail[i1].target, avail[i1].target_idx, avail[i1].param_idx, avail[i1].node_idx, avail[i1].stim_idx},
      };
      mc.param_names = {avail[i0].key, avail[i1].key};
      prior_dists = {"Uniform", "Uniform"};
    }

    if (req.contains("feature_pipeline") && req["feature_pipeline"].is_object()) {
      const auto& fp = req["feature_pipeline"];
      if (fp.contains("burn_in_ms") && fp["burn_in_ms"].is_number()) {
        mc.burn_in_ms = std::clamp(fp["burn_in_ms"].get<double>(), 0.0, 5000.0);
      }
      if (fp.contains("features") && fp["features"].is_array()) {
        for (const auto& f : fp["features"]) {
          if (f.is_string() && !f.get<std::string>().empty()) {
            mc.feature_names.push_back(f.get<std::string>());
          }
        }
      }
    }
    if (mc.feature_names.empty()) {
      mc.feature_names = {"mean", "std", "rms"};
    }

    const auto pnames_copy = mc.param_names;
    const auto fnames_copy = mc.feature_names;
    const double burn_copy = mc.burn_in_ms;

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
    res.payload = {
        {"bank_gid", ev.created_gids[0]},
        {"n_sims", req.value("n_sims", 64)},
        {"param_names", pnames_copy},
        {"prior_dists", prior_dists},
        {"feature_names", fnames_copy},
        {"burn_in_ms", burn_copy},
    };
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
  s.description = "Sample amortized posterior conditioned on an empirical/simulated TimeSeries or SimulationBank row and plot marginal distribution.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"posterior_gid", "Posterior", ParamKind::DatatypeRef, "AmortizedPosterior GID (empty = latest)", "", 0, 0, false, {}, "AmortizedPosterior"},
      {"bank_gid", "Observation Source Bank", ParamKind::DatatypeRef, "SimulationBank GID (used when Observed TimeSeries is unset)", "", 0, 0, false, {}, "SimulationBank"},
      {"obs_ts_gid", "Observed TimeSeries (optional)", ParamKind::DatatypeRef, "Optional empirical/simulated TimeSeries to invert directly", "", 0, 0, false, {}, "TimeSeries"},
      {"obs_row", "Bank Row Index", ParamKind::Int, "Held-out SimulationBank row index when inferring from a bank", 0, 0, 4095, true, {}, ""},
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
    auto post_opt = ctx.dao->load_posterior(post_gid);
    if (!post_opt) throw std::runtime_error("Could not load AmortizedPosterior " + post_gid);

    tvb_gui::app::InferenceJobSpec inf;
    inf.posterior = *post_opt;
    inf.n_samples = std::clamp(req.value("n_samples", 500), 50, 5000);

    const std::string obs_ts_gid = req.value("obs_ts_gid", std::string());
    std::string obs_source_desc;
    if (!obs_ts_gid.empty()) {
      auto ts_opt = ctx.dao->load_timeseries(obs_ts_gid);
      if (!ts_opt) throw std::runtime_error("Could not load Observed TimeSeries " + obs_ts_gid);
      if (ts_opt->data.empty()) {
        throw std::runtime_error("Observed TimeSeries " + obs_ts_gid + " has empty data");
      }

      std::vector<std::string> fnames;
      double burn_ms = 20.0;
      tvb::SpatialReduction spatial_red = tvb::SpatialReduction::MeanStd;
      int n_bins = 20;
      int psd_order = 4;
      bool has_cfg_fnames = false;
      if (!post_opt->feature_config_json.empty()) {
        const auto fj = nlohmann::json::parse(post_opt->feature_config_json, nullptr, false);
        if (fj.is_object()) {
          if (fj.contains("feature_names") && fj["feature_names"].is_array() && !fj["feature_names"].empty()) {
            fnames = fj["feature_names"].get<std::vector<std::string>>();
            has_cfg_fnames = true;
          }
          burn_ms = fj.value("burn_in_ms", burn_ms);
          if (fj.contains("spatial_reduction") && fj["spatial_reduction"].is_string()) {
            const std::string sr = fj["spatial_reduction"].get<std::string>();
            if (sr == "None" || sr == "none") spatial_red = tvb::SpatialReduction::None;
            else if (sr == "Mean" || sr == "mean") spatial_red = tvb::SpatialReduction::Mean;
            else if (sr == "MeanStd" || sr == "mean_std") spatial_red = tvb::SpatialReduction::MeanStd;
            else if (sr == "RoiSubset" || sr == "roi_subset") spatial_red = tvb::SpatialReduction::RoiSubset;
          } else if (fj.contains("spatial_reduction") && fj["spatial_reduction"].is_number_integer()) {
            const int sri = fj["spatial_reduction"].get<int>();
            if (sri == 0) spatial_red = tvb::SpatialReduction::None;
            else if (sri == 1) spatial_red = tvb::SpatialReduction::Mean;
            else if (sri == 2) spatial_red = tvb::SpatialReduction::MeanStd;
            else if (sri == 3) spatial_red = tvb::SpatialReduction::RoiSubset;
          }
          if (fj.contains("order") && fj["order"].is_number_integer()) {
            psd_order = fj["order"].get<int>();
          }
          if (fj.contains("bins") && fj["bins"].is_number_integer()) {
            n_bins = fj["bins"].get<int>();
          }
        }
      }
      if (!has_cfg_fnames) {
        if (post_opt->feature_names.empty()) {
          fnames = {"mean", "std", "rms", "average_power"};
        } else {
          auto strip_trailing_idx = [](const std::string& name) {
            const size_t pos = name.rfind('_');
            if (pos != std::string::npos && pos + 1 < name.size()) {
              bool all_digits = true;
              for (size_t k = pos + 1; k < name.size(); ++k) {
                if (!std::isdigit(static_cast<unsigned char>(name[k]))) {
                  all_digits = false;
                  break;
                }
              }
              if (all_digits) return name.substr(0, pos);
            }
            return name;
          };
          std::set<std::string> seen;
          for (const auto& fn : post_opt->feature_names) {
            const std::string base = strip_trailing_idx(fn);
            if (!base.empty() && seen.insert(base).second) {
              fnames.push_back(base);
            }
          }
          if (fnames.empty()) fnames = {"mean", "std", "rms", "average_power"};
        }
      }
      std::optional<tvb_gui::ConnectivityData> conn_opt;
      std::string conn_gid = !ts_opt->connectivity_gid.is_null() ? ts_opt->connectivity_gid.str() : std::string();
      if (conn_gid.empty()) conn_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "Connectivity");
      if (!conn_gid.empty()) conn_opt = ctx.dao->load_connectivity(conn_gid);

      std::string ferr;
      inf.x_obs = tvb_gui::app::extract_ts_summary_features(
          *ts_opt, fnames, burn_ms, conn_opt ? &(*conn_opt) : nullptr, &ferr,
          spatial_red, n_bins, psd_order);
      if (inf.x_obs.empty()) {
        throw std::runtime_error(ferr.empty() ? "Failed extracting summary features from TimeSeries" : ferr);
      }
      if (post_opt->feature_dim > 0 &&
          inf.x_obs.size() != static_cast<size_t>(post_opt->feature_dim)) {
        throw std::runtime_error(
            "Extracted observation feature dimension (" + std::to_string(inf.x_obs.size()) +
            ") does not match AmortizedPosterior feature_dim (" +
            std::to_string(post_opt->feature_dim) + ")");
      }
      for (size_t xi = 0; xi < inf.x_obs.size(); ++xi) {
        if (!std::isfinite(inf.x_obs[xi])) {
          throw std::runtime_error(
              "Extracted summary feature at index " + std::to_string(xi) + " is non-finite");
        }
      }
      inf.simulator_gid = obs_ts_gid;
      inf.inputs = {post_gid, obs_ts_gid};
      inf.title = (ts_opt->title.empty() ? "TimeSeries" : ts_opt->title) + " - SBI Posterior";
      obs_source_desc = "ts:" + obs_ts_gid;
    } else {
      const std::string bank_gid = resolve_gid_or_latest(
          *ctx.dao, ctx.project_id, req.value("bank_gid", std::string()), "SimulationBank");
      auto bank_opt = ctx.dao->load_simulation_bank(bank_gid);
      if (!bank_opt) throw std::runtime_error("Could not load SimulationBank " + bank_gid);
      if (bank_opt->n_valid <= 0 || bank_opt->feature_dim <= 0) {
        throw std::runtime_error("SimulationBank has no valid rows");
      }
      const int row = std::clamp(req.value("obs_row", 0), 0, static_cast<int>(bank_opt->n_valid - 1));
      const size_t f_off = static_cast<size_t>(row) * static_cast<size_t>(bank_opt->feature_dim);
      const size_t p_off = static_cast<size_t>(row) * static_cast<size_t>(bank_opt->param_dim);
      inf.x_obs.assign(
          bank_opt->features.begin() + static_cast<std::ptrdiff_t>(f_off),
          bank_opt->features.begin() + static_cast<std::ptrdiff_t>(f_off + static_cast<size_t>(bank_opt->feature_dim)));
      if (p_off + static_cast<size_t>(bank_opt->param_dim) <= bank_opt->theta.size()) {
        inf.ground_truth_theta.assign(
            bank_opt->theta.begin() + static_cast<std::ptrdiff_t>(p_off),
            bank_opt->theta.begin() + static_cast<std::ptrdiff_t>(p_off + static_cast<size_t>(bank_opt->param_dim)));
      }
      inf.inputs = {post_gid, bank_gid};
      obs_source_desc = "bank:" + bank_gid + "#" + std::to_string(row);
    }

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
    res.payload = {
        {"result_gid", ev.created_gids[0]},
        {"obs_source", obs_source_desc},
    };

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
        if (!pr->ground_truth_theta.empty() && std::isfinite(pr->ground_truth_theta[0])) {
          sc.markers.push_back({"True", "Ground truth", pr->ground_truth_theta[0], ymax * 0.65,
                                "triangle", 0xF59E0BFFu, 8.0f, "ground_truth"});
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
  s.title = "Run Native Analyzer (11 Kinds)";
  s.category = "analyze";
  s.description =
      "Run FC, FCD, Cross-Correlation, Fourier PSD, Coherence, Morlet Wavelet, "
      "PCA, Multiscale Entropy (MSE), Kuramoto Synchrony/Metastability, "
      "Evoked Complexity (LZc/PCIst), or Connectivity Graph Metrics and store in ProjectDAO.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"kind", "Analyzer", ParamKind::Enum, "Signal or graph analyzer", "fc", 0, 0, false,
       {"fc", "fcd", "xcorr", "fourier", "coherence", "wavelet", "pca", "mse", "kuramoto", "complexity", "graph"}, ""},
      {"ts_gid", "TimeSeries", ParamKind::DatatypeRef, "TimeSeries GID (empty = latest)", "", 0, 0, false, {}, "TimeSeries",
       false, "kind", {"graph"}, true},
      {"conn_gid", "Connectivity (for graph)", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity",
       false, "kind", {"graph"}, false},
      {"fcd_window", "FCD Window", ParamKind::Int, "FCD sliding window samples", 20, 4, 200, true, {}, "",
       false, "kind", {"fcd"}, false},
      {"fcd_step", "FCD Step", ParamKind::Int, "FCD sliding step samples", 4, 1, 100, true, {}, "",
       false, "kind", {"fcd"}, false},
      {"mse_scales", "MSE Max Scale", ParamKind::Int, "Costa MSE coarse-graining scales", 8, 2, 20, true, {}, "",
       false, "kind", {"mse"}, false},
      {"z_thresh", "Complexity Z-Threshold", ParamKind::Float, "Z-score threshold for LZc/PCIst binarization", 2.0, 0.5, 6.0, true, {}, "",
       false, "kind", {"complexity"}, false},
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
      } else if (kind == "kuramoto") {
        mat = tvb_gui::analyzers::compute_kuramoto_metastability(*ts);
      } else if (kind == "complexity") {
        mat = tvb_gui::analyzers::compute_evoked_complexity(*ts, req.value("z_thresh", 2.0));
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
    std::vector<PlotBadge> shared_badges;
    if (make_matrix_analysis_scene(kind, mat, sc, "analyzer_")) {
      shared_badges = sc.badges;
      res.scenes.push_back(std::move(sc));
    }
    if (kind == "kuramoto" && mat.shape.size() == 2u) {
      Plot2DScene plv_sc;
      if (make_matrix_analysis_scene("fc", mat, plv_sc, "analyzer_plv_")) {
        plv_sc.title = "Pairwise Phase-Locking Value (PLV)";
        plv_sc.tab_label = "PLV Matrix";
        plv_sc.badges = shared_badges;
        res.scenes.push_back(std::move(plv_sc));
      }
    } else if (kind == "complexity" && !mat.frequencies.empty()) {
      Plot2DScene pci_sc;
      pci_sc.id = "analyzer_pcist_curve";
      pci_sc.title = "PCIst Cumulative SVD Curve";
      pci_sc.tab_label = "PCIst SVD";
      pci_sc.badges = shared_badges;
      pci_sc.x_label = "SVD Component";
      pci_sc.y_label = "Cumulative PCIst";
      std::vector<double> xs(mat.frequencies.size());
      double ymax = 1e-3;
      for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = static_cast<double>(i + 1);
        ymax = std::max(ymax, mat.frequencies[i]);
      }
      pci_sc.x_min = 1.0;
      pci_sc.x_max = std::max(2.0, static_cast<double>(xs.size()));
      pci_sc.y_min = 0.0;
      pci_sc.y_max = ymax * 1.15;
      pci_sc.polylines.push_back({"PCIst", xs, mat.frequencies, 0xA855F7FFu, false, 2.2f});
      res.scenes.push_back(std::move(pci_sc));
    }

    res.ok = true;
    res.created_gids = {mat.gid.str()};
    res.created_types = {mat.analysis_kind.empty() ? "MatrixAnalysis" : mat.analysis_kind};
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
       {"fc", "fcd", "xcorr", "fourier", "coherence", "wavelet", "pca", "mse", "kuramoto", "complexity"}, ""},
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
      else if (kind == "kuramoto") mat = tvb_gui::analyzers::compute_kuramoto_metastability(*ts);
      else if (kind == "complexity") mat = tvb_gui::analyzers::compute_evoked_complexity(*ts, req.value("z_thresh", 2.0));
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
      res.created_types.push_back(mat.analysis_kind.empty() ? "MatrixAnalysis" : mat.analysis_kind);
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
    res.created_types.push_back(grp.analysis_kind.empty() ? "MatrixAnalysis" : grp.analysis_kind);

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
      {"scalar_map_gid", "Scalar Map (optional)", ParamKind::DatatypeRef, "MatrixAnalysis scalar overlay (eigenmode, geodesic distance, heterogeneity)", "", 0, 0, false, {}, "MatrixAnalysis"},
      {"overlay_mode", "Overlay Mode", ParamKind::Enum, "3D surface coloring source", "Auto", 0, 0, false,
       {"Auto", "Activity", "ScalarMap", "Parcellation"}, ""},
      {"scalar_row", "Scalar Row / Mode", ParamKind::Int, "Row index inside Scalar Map matrix", 0, 0, 32, true, {}, "",
       false, "overlay_mode", {"Auto", "ScalarMap"}, false},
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
    const std::string overlay_mode = req.value("overlay_mode", std::string("Auto"));
    const int scalar_row = std::clamp(req.value("scalar_row", 0), 0, 32);
    const std::string smap_req = req.value("scalar_map_gid", std::string());

    const std::string conn_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, conn_req, "Connectivity");
    const std::string surf_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, surf_req, "Surface");
    const std::string rm_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "RegionMapping");
    const std::string sensors_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "Sensors");
    const std::string tracts_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "Tracts");
    const std::string ts_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, ts_req, "TimeSeries");
    std::string scalar_map_gid;
    if (!smap_req.empty()) {
      scalar_map_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, smap_req, "MatrixAnalysis");
    } else if (overlay_mode == "ScalarMap") {
      const auto recs = ctx.dao->list_datatypes(ctx.project_id);
      for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
        if (it->type.find("ScalarMap") != std::string::npos ||
            it->type.find("Eigenmodes") != std::string::npos) {
          scalar_map_gid = it->gid;
          break;
        }
      }
      if (scalar_map_gid.empty()) {
        scalar_map_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, "", "MatrixAnalysis");
      }
    }

    int bound_count = 0;
    if (!conn_gid.empty()) ++bound_count;
    if (!surf_gid.empty()) ++bound_count;
    if (!rm_gid.empty()) ++bound_count;
    if (!sensors_gid.empty()) ++bound_count;
    if (!tracts_gid.empty()) ++bound_count;
    if (!ts_gid.empty()) ++bound_count;
    if (!scalar_map_gid.empty()) ++bound_count;

    res.ok = true;
    res.summary = "3D Brain (" + mode + ", " + overlay_mode +
                  ", yaw=" + std::to_string(static_cast<int>(std::lround(yaw_deg))) +
                  ", pitch=" + std::to_string(static_cast<int>(std::lround(pitch_deg))) +
                  "): " + std::to_string(bound_count) + " asset(s) bound";
    res.payload = {
        {"conn_gid", conn_gid},
        {"surf_gid", surf_gid},
        {"rm_gid", rm_gid},
        {"sensors_gid", sensors_gid},
        {"tracts_gid", tracts_gid},
        {"ts_gid", ts_gid},
        {"scalar_map_gid", scalar_map_gid},
        {"overlay_mode", overlay_mode},
        {"scalar_row", scalar_row},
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

// ---------------------------------------------------------------------------
// Wave 2 (P1-B): ts.inspect — Interactive TimeSeries Region & Window Explorer
// ---------------------------------------------------------------------------

ToolSpec spec_ts_inspect() {
  ToolSpec s;
  s.id = "ts.inspect";
  s.title = "Explore TimeSeries Channels & Window";
  s.category = "analyze";
  s.description =
      "Interactively inspect TimeSeries channels/regions, state variables, time windows, "
      "and per-channel z-scoring in Stacked, Overlaid, or CarpetHeatmap view with Regional RMS.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"ts_gid", "TimeSeries", ParamKind::DatatypeRef, "Source TimeSeries GID (empty = latest)", "", 0, 0, false, {}, "TimeSeries"},
      {"view_mode", "View Mode", ParamKind::Enum, "Waveform or carpet heatmap layout", "Stacked", 0, 0, false,
       {"Stacked", "Overlaid", "CarpetHeatmap"}, ""},
      {"state_var", "State Variable", ParamKind::Int, "State variable index", 0, 0, 15, true, {}, ""},
      {"first_channel", "First Channel", ParamKind::Int, "Starting region/channel index", 0, 0, 128, true, {}, ""},
      {"max_channels", "Max Channels", ParamKind::Int, "Maximum channels to plot", 12, 1, 64, true, {}, ""},
      {"region_filter", "Region Filter", ParamKind::String, "Comma-separated indices (e.g. '0,3,7') or label substring (e.g. 'L.')", "", 0, 0, false, {}, ""},
      {"t_start_ms", "Start (ms)", ParamKind::Float, "Window start time (ms)", 0.0, 0.0, 60000.0, true, {}, ""},
      {"t_end_ms", "End (ms, 0=full)", ParamKind::Float, "Window end time (ms; 0 = full series)", 0.0, 0.0, 60000.0, true, {}, ""},
      {"zscore", "Per-Channel Z-Score", ParamKind::Bool, "Normalize each channel to zero mean and unit std", false, 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_ts_inspect(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "ts.inspect";
  try {
    require_dao(ctx, "ts.inspect");
    const std::string ts_gid = resolve_gid_or_latest(
        *ctx.dao, ctx.project_id, req.value("ts_gid", std::string()), "TimeSeries");
    auto ts_opt = ctx.dao->load_timeseries(ts_gid);
    if (!ts_opt) throw std::runtime_error("Could not load TimeSeries " + ts_gid);
    const auto& ts = *ts_opt;

    const int64_t T = ts.shape[0];
    const int64_t V = std::max<int64_t>(1, ts.shape[1]);
    const int64_t S = std::max<int64_t>(1, ts.shape[2]);
    const int64_t M = std::max<int64_t>(1, ts.shape[3]);
    if (T < 2 || ts.data.empty()) {
      throw std::runtime_error("TimeSeries has fewer than 2 samples.");
    }

    const std::string view_mode = req.value("view_mode", std::string("Stacked"));
    const int svar = std::clamp(req.value("state_var", 0), 0, static_cast<int>(V - 1));
    const int first_ch = std::clamp(req.value("first_channel", 0), 0, static_cast<int>(S - 1));
    const int max_ch = std::clamp(req.value("max_channels", 12), 1, static_cast<int>(S));
    const std::string filter_raw = req.value("region_filter", std::string());
    const bool zscore = req.value("zscore", false);
    const double dt_ms = (ts.sample_period > 0.0 && std::isfinite(ts.sample_period)) ? ts.sample_period : 1.0;
    const double t_origin = std::isfinite(ts.start_time) ? ts.start_time : 0.0;
    const double t_last = t_origin + static_cast<double>(T - 1) * dt_ms;
    const double req_t0 = req.value("t_start_ms", 0.0);
    const double req_t1 = req.value("t_end_ms", 0.0);
    const double win_t0 = std::clamp(req_t0, t_origin, t_last);
    const double win_t1 = (req_t1 > win_t0) ? std::min(req_t1, t_last) : t_last;

    int64_t i0 = std::clamp(static_cast<int64_t>(std::floor((win_t0 - t_origin) / dt_ms)), int64_t{0}, T - 2);
    int64_t i1 = std::clamp(static_cast<int64_t>(std::ceil((win_t1 - t_origin) / dt_ms)), i0 + 1, T - 1);
    const int64_t n_win = i1 - i0 + 1;
    const int64_t stride = std::max<int64_t>(1, n_win / 1200);

    auto lower_ascii = [](std::string s) {
      std::transform(s.begin(), s.end(), s.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return s;
    };
    auto ch_label = [&](int c) -> std::string {
      if (static_cast<size_t>(c) < ts.space_labels.size() && !ts.space_labels[static_cast<size_t>(c)].empty()) {
        return ts.space_labels[static_cast<size_t>(c)];
      }
      return "R" + std::to_string(c);
    };

    std::vector<int> sel_channels;
    if (!filter_raw.empty()) {
      // Check if comma/space-separated integers first
      bool all_int = true;
      std::vector<int> parsed_ids;
      size_t pos = 0;
      while (pos <= filter_raw.size()) {
        const size_t sep = filter_raw.find_first_of(",; ", pos);
        const std::string tok = (sep == std::string::npos) ? filter_raw.substr(pos) : filter_raw.substr(pos, sep - pos);
        if (!tok.empty()) {
          char* ep = nullptr;
          const long v = std::strtol(tok.c_str(), &ep, 10);
          if (ep == tok.c_str() || *ep != '\0') {
            all_int = false;
            break;
          }
          if (v >= 0 && v < S) parsed_ids.push_back(static_cast<int>(v));
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
      if (all_int && !parsed_ids.empty()) {
        std::set<int> seen;
        for (int idx : parsed_ids) {
          if (seen.insert(idx).second && static_cast<int>(sel_channels.size()) < max_ch) {
            sel_channels.push_back(idx);
          }
        }
      } else {
        const std::string q = lower_ascii(filter_raw);
        for (int c = 0; c < static_cast<int>(S) && static_cast<int>(sel_channels.size()) < max_ch; ++c) {
          if (lower_ascii(ch_label(c)).find(q) != std::string::npos) {
            sel_channels.push_back(c);
          }
        }
      }
    }
    if (sel_channels.empty()) {
      for (int c = first_ch; c < static_cast<int>(S) && static_cast<int>(sel_channels.size()) < max_ch; ++c) {
        sel_channels.push_back(c);
      }
    }

    auto read_sample = [&](int64_t t, int c) -> double {
      const size_t idx = static_cast<size_t>(((t * V + svar) * S + c) * M + 0);
      if (idx >= ts.data.size()) return 0.0;
      const double v = static_cast<double>(ts.data[idx]);
      return std::isfinite(v) ? v : 0.0;
    };

    // Per-channel stats over selected window (across ALL S regions for Regional RMS scene)
    std::vector<double> reg_xs(static_cast<size_t>(S), 0.0);
    std::vector<double> reg_rms(static_cast<size_t>(S), 0.0);
    std::vector<double> reg_mean(static_cast<size_t>(S), 0.0);
    std::vector<double> reg_std(static_cast<size_t>(S), 0.0);
    double global_sq = 0.0;
    int64_t global_cnt = 0;
    int top_rms_ch = 0;
    double top_rms_val = -1.0;

    for (int c = 0; c < static_cast<int>(S); ++c) {
      reg_xs[static_cast<size_t>(c)] = static_cast<double>(c);
      double sum = 0.0, sq = 0.0;
      int64_t cnt = 0;
      for (int64_t t = i0; t <= i1; ++t) {
        const double v = read_sample(t, c);
        sum += v;
        sq += v * v;
        ++cnt;
      }
      const double mean = sum / static_cast<double>(std::max<int64_t>(1, cnt));
      const double rms = std::sqrt(sq / static_cast<double>(std::max<int64_t>(1, cnt)));
      const double var = std::max(0.0, sq / static_cast<double>(std::max<int64_t>(1, cnt)) - mean * mean);
      reg_mean[static_cast<size_t>(c)] = mean;
      reg_rms[static_cast<size_t>(c)] = rms;
      reg_std[static_cast<size_t>(c)] = std::sqrt(var);
      global_sq += sq;
      global_cnt += cnt;
      if (rms > top_rms_val) {
        top_rms_val = rms;
        top_rms_ch = c;
      }
    }
    const double global_rms = std::sqrt(global_sq / static_cast<double>(std::max<int64_t>(1, global_cnt)));
    const double fs_hz = 1000.0 / dt_ms;
    const std::string svar_lbl = (static_cast<size_t>(svar) < ts.svar_labels.size() &&
                                  !ts.svar_labels[static_cast<size_t>(svar)].empty())
                                     ? ts.svar_labels[static_cast<size_t>(svar)]
                                     : ("v" + std::to_string(svar));

    auto fmt_num = [](double v, int prec = 2) -> std::string {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
      return buf;
    };
    std::vector<PlotBadge> common_badges = {
        {"Channels", std::to_string(sel_channels.size()) + "/" + std::to_string(S), 0x38BDF8FFu},
        {"Var", svar_lbl, 0xA78BFAFFu},
        {"Window", fmt_num(win_t0, 0) + ".." + fmt_num(win_t1, 0) + "ms", 0x94A3B8FFu},
        {"Fs", fmt_num(fs_hz, 0) + " Hz", 0x34D399FFu},
        {"RMS", fmt_num(global_rms, 3), 0xF59E0BFFu},
    };

    static const uint32_t kCols[8] = {
        0x38BDF8FFu, 0xF59E0BFFu, 0x34D399FFu, 0xF43F5EFFu,
        0xA78BFAFFu, 0x22D3EEFFu, 0xFB923CFFu, 0xE879F9FFu,
    };

    // Scene 1: Traces (Stacked / Overlaid) or CarpetHeatmap
    if (view_mode == "CarpetHeatmap") {
      std::vector<double> t_bins;
      for (int64_t t = i0; t <= i1; t += stride) {
        t_bins.push_back(t_origin + static_cast<double>(t) * dt_ms);
      }
      const int rows = static_cast<int>(sel_channels.size());
      const int cols = static_cast<int>(t_bins.size());
      std::vector<double> mat(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0);
      for (int r = 0; r < rows; ++r) {
        const int c = sel_channels[static_cast<size_t>(r)];
        const double mu = reg_mean[static_cast<size_t>(c)];
        const double sd = std::max(1e-8, reg_std[static_cast<size_t>(c)]);
        for (int j = 0; j < cols; ++j) {
          const int64_t t = i0 + static_cast<int64_t>(j) * stride;
          const double raw = read_sample(t, c);
          mat[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(j)] =
              zscore ? ((raw - mu) / sd) : raw;
        }
      }
      Plot2DScene sc = make_heatmap_scene(
          "ts_carpet",
          "TimeSeries Carpet (" + svar_lbl + (zscore ? ", Z-scored" : "") + ")",
          "Time (ms)", "Selected Channel Row", rows, cols, mat, /*diverging=*/zscore);
      sc.tab_label = "Carpet";
      sc.x_min = t_bins.front();
      sc.x_max = std::max(t_bins.front() + dt_ms, t_bins.back());
      sc.y_min = 0.0;
      sc.y_max = static_cast<double>(std::max(1, rows));
      sc.badges = common_badges;
      res.scenes.push_back(std::move(sc));
    } else {
      Plot2DScene sc;
      sc.id = "ts_traces";
      sc.tab_label = "Traces";
      sc.title = "TimeSeries Explorer — " + view_mode + " (" + svar_lbl + (zscore ? ", Z" : "") + ")";
      sc.x_label = "Time (ms)";
      sc.y_label = (view_mode == "Stacked") ? "Channel + Offset" : (zscore ? "Z-score" : "Amplitude");
      sc.badges = common_badges;

      // Compute robust vertical step for Stacked view
      double offset_step = 1.0;
      if (view_mode == "Stacked") {
        if (zscore) {
          offset_step = 3.2;
        } else {
          std::vector<double> sds;
          for (int c : sel_channels) sds.push_back(reg_std[static_cast<size_t>(c)]);
          std::sort(sds.begin(), sds.end());
          const double med_sd = sds.empty() ? 0.0 : sds[sds.size() / 2];
          offset_step = (med_sd > 1e-6) ? (2.8 * med_sd) : std::max(0.5, global_rms * 2.0);
        }
      }

      double ymin = std::numeric_limits<double>::infinity();
      double ymax = -std::numeric_limits<double>::infinity();
      for (size_t pi = 0; pi < sel_channels.size(); ++pi) {
        const int c = sel_channels[pi];
        const double mu = reg_mean[static_cast<size_t>(c)];
        const double sd = std::max(1e-8, reg_std[static_cast<size_t>(c)]);
        const double y_off = (view_mode == "Stacked")
                                 ? (static_cast<double>(sel_channels.size() - 1 - pi) * offset_step)
                                 : 0.0;
        PlotPolyline pl;
        pl.label = (pi < 12u) ? ch_label(c) : "";
        pl.color_rgba = kCols[pi % 8];
        pl.width = 1.45f;
        for (int64_t t = i0; t <= i1; t += stride) {
          const double raw = read_sample(t, c);
          const double val = zscore ? ((raw - mu) / sd) : (view_mode == "Stacked" ? (raw - mu) : raw);
          const double yv = val + y_off;
          pl.xs.push_back(t_origin + static_cast<double>(t) * dt_ms);
          pl.ys.push_back(yv);
          ymin = std::min(ymin, yv);
          ymax = std::max(ymax, yv);
        }
        if (pl.xs.size() >= 2u) sc.polylines.push_back(std::move(pl));
      }
      sc.x_min = t_origin + static_cast<double>(i0) * dt_ms;
      sc.x_max = std::max(sc.x_min + dt_ms, t_origin + static_cast<double>(i1) * dt_ms);
      if (!std::isfinite(ymin) || ymax <= ymin) {
        sc.y_min = -1.0;
        sc.y_max = 1.0;
      } else {
        const double pad = 0.08 * (ymax - ymin);
        sc.y_min = ymin - pad;
        sc.y_max = ymax + pad;
      }
      res.scenes.push_back(std::move(sc));
    }

    // Scene 2: Regional RMS & Mean profile across ALL S regions
    {
      Plot2DScene sc;
      sc.id = "ts_regional_rms";
      sc.tab_label = "Regional RMS";
      sc.title = "Regional RMS & Mean (" + svar_lbl + ")";
      sc.x_label = "Region Index";
      sc.y_label = "Amplitude";
      sc.badges = {
          {"Top Region", ch_label(top_rms_ch), 0xF59E0BFFu},
          {"Top RMS", fmt_num(top_rms_val, 3), 0x38BDF8FFu},
          {"Regions", std::to_string(S), 0x94A3B8FFu},
      };
      PlotPolyline pl_rms;
      pl_rms.label = "RMS";
      pl_rms.xs = reg_xs;
      pl_rms.ys = reg_rms;
      pl_rms.color_rgba = 0x38BDF8FFu;
      pl_rms.width = 1.9f;
      PlotPolyline pl_mean;
      pl_mean.label = "Mean";
      pl_mean.xs = reg_xs;
      pl_mean.ys = reg_mean;
      pl_mean.color_rgba = 0xF59E0BFFu;
      pl_mean.width = 1.4f;
      pl_mean.dashed = true;
      sc.polylines.push_back(std::move(pl_rms));
      sc.polylines.push_back(std::move(pl_mean));

      PlotMarker mk_top;
      mk_top.label = ch_label(top_rms_ch);
      mk_top.detail = "Highest RMS = " + fmt_num(top_rms_val, 4);
      mk_top.x = static_cast<double>(top_rms_ch);
      mk_top.y = top_rms_val;
      mk_top.shape = "diamond";
      mk_top.color_rgba = 0xF43F5EFFu;
      mk_top.size = 6.0f;
      sc.markers.push_back(std::move(mk_top));

      double rmin = 0.0, rmax = std::max(1e-6, top_rms_val);
      for (double m : reg_mean) {
        rmin = std::min(rmin, m);
        rmax = std::max(rmax, m);
      }
      const double rpad = 0.12 * std::max(1e-6, rmax - rmin);
      sc.x_min = -0.5;
      sc.x_max = static_cast<double>(S) - 0.5;
      sc.y_min = rmin - rpad;
      sc.y_max = rmax + rpad;
      res.scenes.push_back(std::move(sc));
    }

    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf), "Inspected %zu/%lld ch (%s, %.0f..%.0f ms, RMS=%.3g, top=%s)",
                  sel_channels.size(), static_cast<long long>(S), svar_lbl.c_str(),
                  win_t0, win_t1, global_rms, ch_label(top_rms_ch).c_str());
    res.ok = true;
    res.summary = sbuf;
    res.payload = {
        {"ts_gid", ts_gid},
        {"view_mode", view_mode},
        {"state_var", svar},
        {"n_regions_total", S},
        {"n_channels_shown", sel_channels.size()},
        {"global_rms", global_rms},
        {"top_rms_channel", top_rms_ch},
        {"top_rms_label", ch_label(top_rms_ch)},
        {"top_rms_value", top_rms_val},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ---------------------------------------------------------------------------
// Wave 2 (P1-B): compare.overlay — Overlay Posteriors, Spectra, or Traces
// ---------------------------------------------------------------------------

ToolSpec spec_compare_overlay() {
  ToolSpec s;
  s.id = "compare.overlay";
  s.title = "Overlay Posteriors, Spectra, or Traces";
  s.category = "analyze";
  s.description =
      "Overlay 2–3 PosteriorResult distributions (90% CI Forest + Marginal KDE + Wasserstein-1), "
      "MatrixAnalysis spectra/profiles, or TimeSeries waveforms on shared axes.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mode", "Family Mode", ParamKind::Enum, "Data family to overlay (Auto picks newest matching pair)", "Auto", 0, 0, false,
       {"Auto", "Posteriors", "Spectra", "TimeSeries"}, ""},
      {"item_a_gid", "Item A (Baseline)", ParamKind::DatatypeRef, "First item GID", "", 0, 0, false, {}, "PosteriorResult|MatrixAnalysis|TimeSeries"},
      {"item_b_gid", "Item B (Comparison)", ParamKind::DatatypeRef, "Second item GID", "", 0, 0, false, {}, "PosteriorResult|MatrixAnalysis|TimeSeries"},
      {"item_c_gid", "Item C (Optional 3rd)", ParamKind::DatatypeRef, "Optional third item GID", "", 0, 0, false, {}, "PosteriorResult|MatrixAnalysis|TimeSeries"},
      {"index", "Param / Channel Index", ParamKind::Int, "Parameter index (for KDE) or channel index (when spatial_mean is off)", 0, 0, 64, true, {}, ""},
      {"spatial_mean", "Spatial Mean", ParamKind::Bool, "Use spatial average across channels for TimeSeries/Spectra", true, 0, 0, false, {}, "",
       /*multiline=*/false, "mode", {"Posteriors"}, /*visible_when_negate=*/true},
      {"normalize", "Normalize Curves", ParamKind::Bool, "Peak- or Z-score-normalize overlaid waveforms/spectra", false, 0, 0, false, {}, "",
       /*multiline=*/false, "mode", {"Posteriors"}, /*visible_when_negate=*/true},
  };
  return s;
}

ToolResult run_compare_overlay(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "compare.overlay";
  try {
    require_dao(ctx, "compare.overlay");
    const std::string mode_req = req.value("mode", std::string("Auto"));
    const int sel_idx = std::max(0, req.value("index", 0));
    const bool spatial_mean = req.value("spatial_mean", true);
    const bool normalize = req.value("normalize", false);

    const auto recs = ctx.dao->list_datatypes(ctx.project_id);
    auto family_of_type = [](const std::string& ty) -> std::string {
      if (datatype_matches_filter(ty, "PosteriorResult")) return "Posteriors";
      if (datatype_matches_filter(ty, "MatrixAnalysis")) return "Spectra";
      if (datatype_matches_filter(ty, "TimeSeries")) return "TimeSeries";
      return "";
    };
    auto find_rec = [&](const std::string& gid) -> const tvb_gui::dao::DataTypeRecord* {
      if (gid.empty()) return nullptr;
      for (const auto& r : recs) {
        if (r.gid == gid) return &r;
      }
      return nullptr;
    };

    const std::string req_a = req.value("item_a_gid", std::string());
    const std::string req_b = req.value("item_b_gid", std::string());
    const std::string req_c = req.value("item_c_gid", std::string());

    std::string family = (mode_req == "Auto") ? std::string() : mode_req;
    if (family.empty()) {
      if (const auto* rb = find_rec(req_b)) family = family_of_type(rb->type);
      if (family.empty()) {
        if (const auto* ra = find_rec(req_a)) family = family_of_type(ra->type);
      }
      if (family.empty()) {
        std::map<std::string, int> counts;
        for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
          const std::string f = family_of_type(it->type);
          if (!f.empty() && ++counts[f] >= 2) {
            family = f;
            break;
          }
        }
        if (family.empty()) {
          for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
            const std::string f = family_of_type(it->type);
            if (!f.empty()) {
              family = f;
              break;
            }
          }
        }
      }
    }
    if (family.empty()) {
      throw std::runtime_error("No PosteriorResult, MatrixAnalysis, or TimeSeries found in project.");
    }

    // Collect matching GIDs in [A, B, C] order, repairing mismatched auto-bindings cleanly
    std::vector<std::string> gids;
    std::vector<std::string> titles;
    auto push_if_match = [&](const std::string& gid) {
      if (gid.empty()) return;
      if (std::find(gids.begin(), gids.end(), gid) != gids.end()) return;
      if (const auto* r = find_rec(gid)) {
        if (family_of_type(r->type) == family) {
          gids.push_back(r->gid);
          titles.push_back(r->title.empty() ? r->gid.substr(0, 8) : r->title);
        }
      }
    };
    push_if_match(req_a);
    push_if_match(req_b);
    push_if_match(req_c);
    if (gids.size() < 2u) {
      for (auto it = recs.rbegin(); it != recs.rend() && gids.size() < 2u; ++it) {
        if (family_of_type(it->type) == family &&
            std::find(gids.begin(), gids.end(), it->gid) == gids.end()) {
          gids.insert(gids.begin(), it->gid);
          titles.insert(titles.begin(), it->title.empty() ? it->gid.substr(0, 8) : it->title);
        }
      }
    }
    if (gids.empty()) {
      throw std::runtime_error("No records found for compare.overlay family '" + family + "'.");
    }

    static const uint32_t kOverlayCols[3] = {0x38BDF8FFu, 0xF59E0BFFu, 0xA855F7FFu};
    static const char* kSlotTag[3] = {"A", "B", "C"};
    auto fmt_num = [](double v, int prec = 3) -> std::string {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
      return buf;
    };
    auto short_title = [](const std::string& s) -> std::string {
      return s.size() <= 24u ? s : (s.substr(0, 21) + "...");
    };
    auto compute_pair_metrics = [](const std::vector<double>& a, const std::vector<double>& b,
                                   double& out_r, double& out_rmse) {
      const size_t n = std::min(a.size(), b.size());
      if (n < 2u) {
        out_r = 0.0;
        out_rmse = 0.0;
        return;
      }
      double sa = 0.0, sb = 0.0, se = 0.0;
      for (size_t i = 0; i < n; ++i) {
        sa += a[i];
        sb += b[i];
        const double d = b[i] - a[i];
        se += d * d;
      }
      const double ma = sa / static_cast<double>(n);
      const double mb = sb / static_cast<double>(n);
      double cov = 0.0, va = 0.0, vb = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double da = a[i] - ma;
        const double db = b[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
      }
      out_rmse = std::sqrt(se / static_cast<double>(n));
      out_r = (va > 1e-18 && vb > 1e-18) ? std::clamp(cov / std::sqrt(va * vb), -1.0, 1.0)
                                         : (out_rmse < 1e-12 ? 1.0 : 0.0);
    };

    if (family == "Posteriors") {
      std::vector<tvb_gui::PosteriorResultData> posts;
      std::vector<std::string> plabels;
      for (size_t i = 0; i < gids.size(); ++i) {
        if (auto p = ctx.dao->load_posterior_result(gids[i])) {
          posts.push_back(std::move(*p));
          plabels.push_back(std::string(kSlotTag[i]) + ": " + short_title(titles[i]));
        }
      }
      if (posts.empty()) throw std::runtime_error("Failed to load PosteriorResult records.");

      const int D = static_cast<int>(posts[0].param_dim);
      const int p_idx = std::clamp(sel_idx, 0, std::max(0, D - 1));
      const std::string p_name = (static_cast<size_t>(p_idx) < posts[0].param_names.size())
                                     ? posts[0].param_names[static_cast<size_t>(p_idx)]
                                     : ("p" + std::to_string(p_idx));

      // Compute Wasserstein-1 (1D quantile integral), Mean delta, and 90% CI Jaccard for A vs B
      double w1 = 0.0, mean_delta = 0.0, ci_jaccard = 0.0;
      auto extract_param_draws = [](const tvb_gui::PosteriorResultData& pr, int d) {
        std::vector<double> out;
        if (pr.param_dim <= 0 || d < 0 || d >= pr.param_dim) return out;
        const int64_t ns = std::min<int64_t>(pr.n_samples, static_cast<int64_t>(pr.samples.size() / static_cast<size_t>(pr.param_dim)));
        out.reserve(static_cast<size_t>(std::max<int64_t>(0, ns)));
        for (int64_t s = 0; s < ns; ++s) {
          const double v = pr.samples[static_cast<size_t>(s * pr.param_dim + d)];
          if (std::isfinite(v)) out.push_back(v);
        }
        return out;
      };
      if (posts.size() >= 2u && posts[0].param_dim > p_idx && posts[1].param_dim > p_idx) {
        const auto da = extract_param_draws(posts[0], p_idx);
        const auto db = extract_param_draws(posts[1], p_idx);
        auto sda = da, sdb = db;
        std::sort(sda.begin(), sda.end());
        std::sort(sdb.begin(), sdb.end());
        if (!sda.empty() && !sdb.empty()) {
          const int Q = 100;
          double acc = 0.0;
          for (int q = 0; q < Q; ++q) {
            const double u = (static_cast<double>(q) + 0.5) / static_cast<double>(Q);
            const double qa = sda[std::min(sda.size() - 1, static_cast<size_t>(u * (sda.size() - 1)))];
            const double qb = sdb[std::min(sdb.size() - 1, static_cast<size_t>(u * (sdb.size() - 1)))];
            acc += std::fabs(qb - qa);
          }
          w1 = acc / static_cast<double>(Q);
        }
        if (static_cast<size_t>(p_idx) < posts[0].posterior_mean.size() &&
            static_cast<size_t>(p_idx) < posts[1].posterior_mean.size()) {
          mean_delta = posts[1].posterior_mean[static_cast<size_t>(p_idx)] -
                       posts[0].posterior_mean[static_cast<size_t>(p_idx)];
        }
        if (static_cast<size_t>(p_idx) < posts[0].posterior_q05.size() &&
            static_cast<size_t>(p_idx) < posts[0].posterior_q95.size() &&
            static_cast<size_t>(p_idx) < posts[1].posterior_q05.size() &&
            static_cast<size_t>(p_idx) < posts[1].posterior_q95.size()) {
          const double lo_a = posts[0].posterior_q05[static_cast<size_t>(p_idx)];
          const double hi_a = posts[0].posterior_q95[static_cast<size_t>(p_idx)];
          const double lo_b = posts[1].posterior_q05[static_cast<size_t>(p_idx)];
          const double hi_b = posts[1].posterior_q95[static_cast<size_t>(p_idx)];
          const double inter = std::max(0.0, std::min(hi_a, hi_b) - std::max(lo_a, lo_b));
          const double uni = std::max(1e-12, std::max(hi_a, hi_b) - std::min(lo_a, lo_b));
          ci_jaccard = inter / uni;
        }
      }

      std::vector<PlotBadge> pbadges = {
          {"Param", p_name, 0xA78BFAFFu},
          {"Runs", std::to_string(posts.size()), 0x94A3B8FFu},
      };
      if (posts.size() >= 2u) {
        pbadges.push_back({"Mean \xCE\x94", fmt_num(mean_delta, 3), 0xF59E0BFFu});
        pbadges.push_back({"W1", fmt_num(w1, 3), 0x38BDF8FFu});
        pbadges.push_back({"CI IoU", fmt_num(ci_jaccard, 2), 0x34D399FFu});
      }

      // Scene 1: Grouped 90% CI Forest
      {
        Plot2DScene sc;
        sc.id = "cmp_forest";
        sc.tab_label = "90% CI Forest";
        sc.title = "Posterior Comparison — 90% CI Forest";
        sc.x_label = "Parameter Value";
        sc.y_label = "Parameter Row";
        sc.badges = pbadges;
        double xmin = std::numeric_limits<double>::infinity();
        double xmax = -std::numeric_limits<double>::infinity();
        for (size_t k = 0; k < posts.size(); ++k) {
          const auto& pr = posts[k];
          const double dy = (static_cast<double>(k) - 0.5 * static_cast<double>(posts.size() - 1)) * 0.24;
          for (int d = 0; d < std::min<int>(D, static_cast<int>(pr.param_dim)); ++d) {
            const size_t du = static_cast<size_t>(d);
            if (du >= pr.posterior_mean.size()) continue;
            const double mu = pr.posterior_mean[du];
            const double lo = (du < pr.posterior_q05.size()) ? pr.posterior_q05[du] : mu;
            const double hi = (du < pr.posterior_q95.size()) ? pr.posterior_q95[du] : mu;
            const double y = static_cast<double>(d) + dy;
            PlotPolyline ci;
            ci.label = (d == 0) ? plabels[k] : "";
            ci.xs = {lo, hi};
            ci.ys = {y, y};
            ci.color_rgba = kOverlayCols[k % 3];
            ci.width = 3.2f;
            sc.polylines.push_back(std::move(ci));

            PlotMarker mk;
            mk.label = (d == 0 && k == 0) ? ((du < pr.param_names.size()) ? pr.param_names[du] : "p0")
                                          : ((k == 0 && du < pr.param_names.size()) ? pr.param_names[du] : "");
            mk.detail = plabels[k] + " mean=" + fmt_num(mu, 3) + " [" + fmt_num(lo, 3) + ", " + fmt_num(hi, 3) + "]";
            mk.x = mu;
            mk.y = y;
            mk.shape = "circle";
            mk.color_rgba = kOverlayCols[k % 3];
            mk.size = 5.5f;
            mk.tag = "label_mean";
            sc.markers.push_back(std::move(mk));
            xmin = std::min({xmin, lo, hi, mu});
            xmax = std::max({xmax, lo, hi, mu});
          }
          if (k == 0 && !pr.ground_truth_theta.empty()) {
            for (int d = 0; d < std::min<int>(D, static_cast<int>(pr.ground_truth_theta.size())); ++d) {
              PlotMarker tm;
              tm.label = "Truth";
              tm.x = pr.ground_truth_theta[static_cast<size_t>(d)];
              tm.y = static_cast<double>(d);
              tm.shape = "cross";
              tm.color_rgba = 0xF43F5EFFu;
              tm.size = 6.0f;
              tm.tag = "label_truth";
              sc.markers.push_back(std::move(tm));
              xmin = std::min(xmin, tm.x);
              xmax = std::max(xmax, tm.x);
            }
          }
        }
        const double xpad = 0.14 * std::max(1e-3, std::isfinite(xmax - xmin) ? (xmax - xmin) : 1.0);
        sc.x_min = std::isfinite(xmin) ? (xmin - xpad) : -1.0;
        sc.x_max = std::isfinite(xmax) ? (xmax + xpad) : 1.0;
        sc.y_min = -0.6;
        sc.y_max = static_cast<double>(std::max(1, D)) - 0.4;
        res.scenes.push_back(std::move(sc));
      }

      // Scene 2: Smooth 80-bin Gaussian KDE Overlay
      {
        Plot2DScene sc;
        sc.id = "cmp_kde";
        sc.tab_label = "Marginal KDE";
        sc.title = "Marginal Posterior KDE (" + p_name + ")";
        sc.x_label = p_name;
        sc.y_label = "Density";
        sc.badges = pbadges;

        double gmin = std::numeric_limits<double>::infinity();
        double gmax = -std::numeric_limits<double>::infinity();
        std::vector<std::vector<double>> all_draws;
        for (const auto& pr : posts) {
          auto d = extract_param_draws(pr, p_idx);
          for (double v : d) {
            gmin = std::min(gmin, v);
            gmax = std::max(gmax, v);
          }
          all_draws.push_back(std::move(d));
        }
        if (std::isfinite(gmin) && std::isfinite(gmax)) {
          if (gmax <= gmin) {
            gmin -= 0.5;
            gmax += 0.5;
          }
          const double pad = 0.15 * (gmax - gmin);
          const double x0 = gmin - pad;
          const double x1 = gmax + pad;
          const int NB = 80;
          double peak_d = 1e-6;
          for (size_t k = 0; k < all_draws.size(); ++k) {
            const auto& d = all_draws[k];
            if (d.size() < 2u) continue;
            double sum = 0.0, sq = 0.0;
            for (double v : d) { sum += v; sq += v * v; }
            const double mu = sum / static_cast<double>(d.size());
            const double sd = std::sqrt(std::max(1e-12, sq / static_cast<double>(d.size()) - mu * mu));
            const double bw = std::max(1e-4, 1.06 * sd * std::pow(static_cast<double>(d.size()), -0.2));
            const double inv_norm = 1.0 / (static_cast<double>(d.size()) * bw * std::sqrt(2.0 * 3.14159265358979323846));
            PlotPolyline pl;
            pl.label = plabels[k];
            pl.color_rgba = kOverlayCols[k % 3];
            pl.width = 2.1f;
            pl.xs.resize(NB);
            pl.ys.resize(NB);
            for (int b = 0; b < NB; ++b) {
              const double gx = x0 + (x1 - x0) * (static_cast<double>(b) / static_cast<double>(NB - 1));
              double dens = 0.0;
              for (double v : d) {
                const double z = (gx - v) / bw;
                dens += std::exp(-0.5 * z * z);
              }
              pl.xs[static_cast<size_t>(b)] = gx;
              pl.ys[static_cast<size_t>(b)] = dens * inv_norm;
              peak_d = std::max(peak_d, pl.ys[static_cast<size_t>(b)]);
            }
            sc.polylines.push_back(std::move(pl));
          }
          sc.x_min = x0;
          sc.x_max = x1;
          sc.y_min = 0.0;
          sc.y_max = peak_d * 1.12;
        }
        res.scenes.push_back(std::move(sc));
      }

      char sbuf[192];
      std::snprintf(sbuf, sizeof(sbuf), "Overlaid %zu posteriors (%s: dMean=%.3g, W1=%.3g, CI IoU=%.2f)",
                    posts.size(), p_name.c_str(), mean_delta, w1, ci_jaccard);
      res.ok = true;
      res.summary = sbuf;
      res.payload = {
          {"family", "Posteriors"},
          {"gids", gids},
          {"param_name", p_name},
          {"param_index", p_idx},
          {"mean_delta", mean_delta},
          {"wasserstein_1", w1},
          {"ci90_jaccard", ci_jaccard},
      };
    } else if (family == "Spectra") {
      std::vector<std::vector<double>> xs_list, ys_list;
      std::vector<std::string> slabels;
      std::string kind_lbl = "MatrixAnalysis";
      std::string x_lbl = "Index";
      for (size_t i = 0; i < gids.size(); ++i) {
        auto m_opt = ctx.dao->load_matrix_analysis(gids[i]);
        if (!m_opt || m_opt->array_data.empty()) continue;
        const auto& m = *m_opt;
        if (i == 0) kind_lbl = m.analysis_kind;
        std::vector<double> xs, ys;
        if (!m.frequencies.empty()) {
          x_lbl = "Frequency (Hz)";
          const size_t nf = m.frequencies.size();
          const size_t nch = std::max<size_t>(1, m.array_data.size() / nf);
          xs = m.frequencies;
          ys.resize(nf, 0.0);
          if (spatial_mean) {
            for (size_t f = 0; f < nf; ++f) {
              double s = 0.0;
              for (size_t c = 0; c < nch; ++c) {
                const size_t idx = (c * nf + f < m.array_data.size()) ? (c * nf + f) : f;
                const double v = m.array_data[idx];
                if (std::isfinite(v)) s += v;
              }
              ys[f] = s / static_cast<double>(nch);
            }
          } else {
            const size_t c = std::min<size_t>(static_cast<size_t>(sel_idx), nch - 1);
            for (size_t f = 0; f < nf; ++f) {
              const size_t idx = (c * nf + f < m.array_data.size()) ? (c * nf + f) : f;
              ys[f] = std::isfinite(m.array_data[idx]) ? m.array_data[idx] : 0.0;
            }
          }
        } else if (m.shape.size() >= 2 && m.shape[0] == m.shape[1] && m.shape[0] > 1) {
          x_lbl = "Region Index (Node Strength)";
          const int N = static_cast<int>(m.shape[0]);
          xs.resize(static_cast<size_t>(N));
          ys.resize(static_cast<size_t>(N), 0.0);
          for (int r = 0; r < N; ++r) {
            xs[static_cast<size_t>(r)] = static_cast<double>(r);
            double s = 0.0;
            for (int c = 0; c < N; ++c) {
              if (c == r) continue;
              const double v = m.array_data[static_cast<size_t>(r * N + c)];
              if (std::isfinite(v)) s += std::fabs(v);
            }
            ys[static_cast<size_t>(r)] = s / static_cast<double>(std::max(1, N - 1));
          }
        } else {
          x_lbl = !m.time_axis.empty() ? "Time / Scale" : "Index";
          const size_t n = std::min<size_t>(m.array_data.size(), 1200u);
          xs.resize(n);
          ys.resize(n);
          for (size_t j = 0; j < n; ++j) {
            xs[j] = (j < m.time_axis.size()) ? m.time_axis[j] : static_cast<double>(j);
            ys[j] = std::isfinite(m.array_data[j]) ? m.array_data[j] : 0.0;
          }
        }
        if (normalize && !ys.empty()) {
          double mx = 1e-12;
          for (double v : ys) mx = std::max(mx, std::fabs(v));
          for (double& v : ys) v /= mx;
        }
        xs_list.push_back(std::move(xs));
        ys_list.push_back(std::move(ys));
        slabels.push_back(std::string(kSlotTag[i]) + ": " + short_title(titles[i]));
      }
      if (ys_list.empty()) throw std::runtime_error("Failed to load MatrixAnalysis records.");

      double r = 0.0, rmse = 0.0;
      if (ys_list.size() >= 2u) compute_pair_metrics(ys_list[0], ys_list[1], r, rmse);
      auto peak_x = [&](size_t k) -> double {
        if (ys_list[k].empty() || xs_list[k].empty()) return 0.0;
        const size_t bi = static_cast<size_t>(
            std::distance(ys_list[k].begin(), std::max_element(ys_list[k].begin(), ys_list[k].end())));
        return xs_list[k][std::min(bi, xs_list[k].size() - 1)];
      };
      Plot2DScene sc;
      sc.id = "cmp_spectra";
      sc.tab_label = "Overlay";
      sc.title = "Analysis Overlay (" + kind_lbl + (normalize ? ", Norm" : "") + ")";
      sc.x_label = x_lbl;
      sc.y_label = normalize ? "Normalized Value" : "Value";
      sc.badges = {{"Kind", kind_lbl, 0xA78BFAFFu}};
      if (ys_list.size() >= 2u) {
        sc.badges.push_back({"Pearson r", fmt_num(r, 3), 0x34D399FFu});
        sc.badges.push_back({"RMSE", fmt_num(rmse, 3), 0xF59E0BFFu});
        sc.badges.push_back({"Peak A/B", fmt_num(peak_x(0), 2) + "/" + fmt_num(peak_x(1), 2), 0x38BDF8FFu});
      }
      double xmin = std::numeric_limits<double>::infinity();
      double xmax = -std::numeric_limits<double>::infinity();
      double ymin = std::numeric_limits<double>::infinity();
      double ymax = -std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < ys_list.size(); ++k) {
        PlotPolyline pl;
        pl.label = slabels[k];
        pl.xs = xs_list[k];
        pl.ys = ys_list[k];
        pl.color_rgba = kOverlayCols[k % 3];
        pl.width = 2.0f;
        for (double x : pl.xs) { xmin = std::min(xmin, x); xmax = std::max(xmax, x); }
        for (double y : pl.ys) { ymin = std::min(ymin, y); ymax = std::max(ymax, y); }
        if (pl.xs.size() >= 2u) sc.polylines.push_back(std::move(pl));
      }
      const double ypad = 0.1 * std::max(1e-6, ymax - ymin);
      sc.x_min = std::isfinite(xmin) ? xmin : 0.0;
      sc.x_max = (std::isfinite(xmax) && xmax > sc.x_min) ? xmax : (sc.x_min + 1.0);
      sc.y_min = std::isfinite(ymin) ? (ymin - ypad) : 0.0;
      sc.y_max = (std::isfinite(ymax) && ymax > ymin) ? (ymax + ypad) : 1.0;
      res.scenes.push_back(std::move(sc));

      char sbuf[192];
      std::snprintf(sbuf, sizeof(sbuf), "Overlaid %zu %s profiles (r=%.3f, RMSE=%.3g)",
                    ys_list.size(), kind_lbl.c_str(), r, rmse);
      res.ok = true;
      res.summary = sbuf;
      res.payload = {
          {"family", "Spectra"},
          {"gids", gids},
          {"kind", kind_lbl},
          {"pearson_r", r},
          {"rmse", rmse},
      };
    } else {
      // TimeSeries overlay
      std::vector<std::vector<double>> xs_list, ys_list;
      std::vector<std::string> tlabels;
      for (size_t i = 0; i < gids.size(); ++i) {
        auto ts_opt = ctx.dao->load_timeseries(gids[i]);
        if (!ts_opt || ts_opt->shape[0] < 2 || ts_opt->data.empty()) continue;
        const auto& ts = *ts_opt;
        const int64_t T = ts.shape[0];
        const int64_t V = std::max<int64_t>(1, ts.shape[1]);
        const int64_t S = std::max<int64_t>(1, ts.shape[2]);
        const int64_t M = std::max<int64_t>(1, ts.shape[3]);
        const double dt_ms = (ts.sample_period > 0.0) ? ts.sample_period : 1.0;
        const int64_t stride = std::max<int64_t>(1, T / 1200);
        std::vector<double> xs, ys;
        for (int64_t t = 0; t < T; t += stride) {
          double v = 0.0;
          if (spatial_mean) {
            double s = 0.0;
            for (int64_t c = 0; c < S; ++c) {
              const size_t idx = static_cast<size_t>(((t * V + 0) * S + c) * M + 0);
              if (idx < ts.data.size() && std::isfinite(ts.data[idx])) s += ts.data[idx];
            }
            v = s / static_cast<double>(S);
          } else {
            const int64_t c = std::min<int64_t>(sel_idx, S - 1);
            const size_t idx = static_cast<size_t>(((t * V + 0) * S + c) * M + 0);
            if (idx < ts.data.size() && std::isfinite(ts.data[idx])) v = ts.data[idx];
          }
          xs.push_back(ts.start_time + static_cast<double>(t) * dt_ms);
          ys.push_back(v);
        }
        if (normalize && ys.size() >= 2u) {
          double sum = 0.0, sq = 0.0;
          for (double v : ys) { sum += v; sq += v * v; }
          const double mu = sum / static_cast<double>(ys.size());
          const double sd = std::sqrt(std::max(1e-12, sq / static_cast<double>(ys.size()) - mu * mu));
          for (double& v : ys) v = (v - mu) / sd;
        }
        xs_list.push_back(std::move(xs));
        ys_list.push_back(std::move(ys));
        tlabels.push_back(std::string(kSlotTag[i]) + ": " + short_title(titles[i]));
      }
      if (ys_list.empty()) throw std::runtime_error("Failed to load TimeSeries records.");

      double r = 0.0, rmse = 0.0;
      if (ys_list.size() >= 2u) compute_pair_metrics(ys_list[0], ys_list[1], r, rmse);
      Plot2DScene sc;
      sc.id = "cmp_ts";
      sc.tab_label = "Overlay";
      sc.title = std::string("TimeSeries Overlay (") + (spatial_mean ? "Spatial Mean" : ("Ch " + std::to_string(sel_idx))) +
                 (normalize ? ", Z" : "") + ")";
      sc.x_label = "Time (ms)";
      sc.y_label = normalize ? "Z-score" : "Amplitude";
      sc.badges = {{"Source", spatial_mean ? "Mean" : ("Ch " + std::to_string(sel_idx)), 0xA78BFAFFu}};
      if (ys_list.size() >= 2u) {
        sc.badges.push_back({"Pearson r", fmt_num(r, 3), 0x34D399FFu});
        sc.badges.push_back({"RMSE", fmt_num(rmse, 3), 0xF59E0BFFu});
      }
      double xmin = std::numeric_limits<double>::infinity();
      double xmax = -std::numeric_limits<double>::infinity();
      double ymin = std::numeric_limits<double>::infinity();
      double ymax = -std::numeric_limits<double>::infinity();
      for (size_t k = 0; k < ys_list.size(); ++k) {
        PlotPolyline pl;
        pl.label = tlabels[k];
        pl.xs = xs_list[k];
        pl.ys = ys_list[k];
        pl.color_rgba = kOverlayCols[k % 3];
        pl.width = 1.8f;
        for (double x : pl.xs) { xmin = std::min(xmin, x); xmax = std::max(xmax, x); }
        for (double y : pl.ys) { ymin = std::min(ymin, y); ymax = std::max(ymax, y); }
        if (pl.xs.size() >= 2u) sc.polylines.push_back(std::move(pl));
      }
      const double ypad = 0.1 * std::max(1e-6, ymax - ymin);
      sc.x_min = std::isfinite(xmin) ? xmin : 0.0;
      sc.x_max = (std::isfinite(xmax) && xmax > sc.x_min) ? xmax : (sc.x_min + 1.0);
      sc.y_min = std::isfinite(ymin) ? (ymin - ypad) : -1.0;
      sc.y_max = (std::isfinite(ymax) && ymax > ymin) ? (ymax + ypad) : 1.0;
      res.scenes.push_back(std::move(sc));

      char sbuf[192];
      std::snprintf(sbuf, sizeof(sbuf), "Overlaid %zu TimeSeries (%s, r=%.3f, RMSE=%.3g)",
                    ys_list.size(), spatial_mean ? "mean" : ("ch" + std::to_string(sel_idx)).c_str(), r, rmse);
      res.ok = true;
      res.summary = sbuf;
      res.payload = {
          {"family", "TimeSeries"},
          {"gids", gids},
          {"spatial_mean", spatial_mean},
          {"pearson_r", r},
          {"rmse", rmse},
      };
    }
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ---------------------------------------------------------------------------
// Wave 3 (P3): surface.eigenmodes — Geometric Surface & Connectome Eigenmodes
// ---------------------------------------------------------------------------

ToolSpec spec_surface_eigenmodes() {
  ToolSpec s;
  s.id = "surface.eigenmodes";
  s.title = "Geometric Surface & Connectome Eigenmodes";
  s.category = "anatomy";
  s.description =
      "Compute the smallest non-trivial eigenmodes of the symmetric normalized graph/mesh "
      "Laplacian L = I - D^{-1/2} A D^{-1/2} on a cortical Surface or Connectivity matrix "
      "and store them as a MatrixAnalysis overlay ready for viz.brain.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"source", "Geometry Source", ParamKind::Enum, "Mesh surface or structural connectome", "Surface", 0, 0, false,
       {"Surface", "Connectome"}, ""},
      {"surface_gid", "Surface", ParamKind::DatatypeRef, "Cortical Surface GID (empty = latest or synthetic sphere)", "", 0, 0, false, {}, "Surface",
       false, "source", {"Surface"}, false},
      {"conn_gid", "Connectivity", ParamKind::DatatypeRef, "Connectivity GID (empty = latest)", "", 0, 0, false, {}, "Connectivity",
       false, "source", {"Connectome"}, false},
      {"n_modes", "Number of Modes", ParamKind::Int, "Number of non-trivial eigenmodes to compute", 6, 2, 24, true, {}, ""},
      {"active_mode", "Active Mode (Plot)", ParamKind::Int, "1-based mode index to profile", 1, 1, 24, true, {}, ""},
  };
  return s;
}

ToolResult run_surface_eigenmodes(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "surface.eigenmodes";
  try {
    const std::string source = req.value("source", std::string("Surface"));
    const int n_modes = std::clamp(req.value("n_modes", 6), 2, 24);
    const int active_mode = std::clamp(req.value("active_mode", 1), 1, n_modes);

    int N = 0;
    std::string src_gid;
    std::string src_label;
    // Sparse symmetric adjacency list of normalized Laplacian off-diagonals -w/(sqrt(d_i*d_j))
    std::vector<std::vector<std::pair<int, double>>> adj;

    if (source == "Connectome") {
      require_dao(ctx, "surface.eigenmodes");
      src_gid = resolve_gid_or_latest(*ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
      auto conn_opt = ctx.dao->load_connectivity(src_gid);
      if (!conn_opt || conn_opt->number_of_regions < 3) {
        throw std::runtime_error("Connectivity requires at least 3 regions for eigenmodes.");
      }
      N = static_cast<int>(conn_opt->number_of_regions);
      src_label = conn_opt->title.empty() ? "Connectivity" : conn_opt->title;
      adj.assign(static_cast<size_t>(N), {});
      for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
          const double w = 0.5 * (std::fabs(conn_opt->weights[static_cast<size_t>(i * N + j)]) +
                                  std::fabs(conn_opt->weights[static_cast<size_t>(j * N + i)]));
          if (w > 1e-12) {
            adj[static_cast<size_t>(i)].push_back({j, w});
            adj[static_cast<size_t>(j)].push_back({i, w});
          }
        }
      }
    } else {
      tvb_gui::SurfaceData surf;
      if (ctx.dao && ctx.project_id > 0) {
        src_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req.value("surface_gid", std::string()), "Surface");
        if (!src_gid.empty()) {
          if (auto loaded = ctx.dao->load_surface(src_gid)) surf = std::move(*loaded);
          else src_gid.clear();
        }
      }
      if (surf.number_of_vertices < 6 || surf.triangles.size() < 9) {
        surf = tvb_gui::SurfaceData::make_synthetic_sphere(12, 18, 65.0);
        src_gid.clear();
      }
      N = static_cast<int>(surf.number_of_vertices);
      src_label = surf.title.empty() ? "CorticalSurface" : surf.title;
      adj.assign(static_cast<size_t>(N), {});
      std::vector<std::vector<int>> nbrs(static_cast<size_t>(N));
      const int offset = surf.zero_based_triangles ? 0 : 1;
      for (size_t t = 0; t + 2 < surf.triangles.size(); t += 3) {
        const int a = static_cast<int>(surf.triangles[t]) - offset;
        const int b = static_cast<int>(surf.triangles[t + 1]) - offset;
        const int c = static_cast<int>(surf.triangles[t + 2]) - offset;
        if (a >= 0 && a < N && b >= 0 && b < N && c >= 0 && c < N) {
          nbrs[static_cast<size_t>(a)].push_back(b); nbrs[static_cast<size_t>(b)].push_back(a);
          nbrs[static_cast<size_t>(b)].push_back(c); nbrs[static_cast<size_t>(c)].push_back(b);
          nbrs[static_cast<size_t>(c)].push_back(a); nbrs[static_cast<size_t>(a)].push_back(c);
        }
      }
      for (int i = 0; i < N; ++i) {
        auto& ni = nbrs[static_cast<size_t>(i)];
        std::sort(ni.begin(), ni.end());
        ni.erase(std::unique(ni.begin(), ni.end()), ni.end());
        const double xi = surf.vertices[static_cast<size_t>(i * 3 + 0)];
        const double yi = surf.vertices[static_cast<size_t>(i * 3 + 1)];
        const double zi = surf.vertices[static_cast<size_t>(i * 3 + 2)];
        adj[static_cast<size_t>(i)].reserve(ni.size());
        for (int j : ni) {
          if (j == i) continue;
          const double dx = xi - surf.vertices[static_cast<size_t>(j * 3 + 0)];
          const double dy = yi - surf.vertices[static_cast<size_t>(j * 3 + 1)];
          const double dz = zi - surf.vertices[static_cast<size_t>(j * 3 + 2)];
          const double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
          const double w = 1.0 / std::max(0.5, dist);
          adj[static_cast<size_t>(i)].push_back({j, w});
        }
      }
    }

    const int K = std::min(n_modes, std::max(1, N - 2));
    std::vector<double> deg(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
      double s = 0.0;
      for (const auto& [j, w] : adj[static_cast<size_t>(i)]) { (void)j; s += w; }
      deg[static_cast<size_t>(i)] = s;
    }
    std::vector<double> inv_sqrt_d(static_cast<size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
      inv_sqrt_d[static_cast<size_t>(i)] = (deg[static_cast<size_t>(i)] > 1e-12)
                                               ? (1.0 / std::sqrt(deg[static_cast<size_t>(i)]))
                                               : 0.0;
    }

    // Apply shifted normalized adjacency S = I + D^{-1/2} A D^{-1/2} = 2I - L on active nodes
    // (isolated degree-0 vertices are mapped to 0 so they never generate spurious lambda=1 modes).
    auto apply_S = [&](const std::vector<double>& x, std::vector<double>& y) {
      y.assign(static_cast<size_t>(N), 0.0);
      for (int i = 0; i < N; ++i) {
        const double isdi = inv_sqrt_d[static_cast<size_t>(i)];
        if (isdi <= 0.0) continue;
        double acc = 0.0;
        for (const auto& [j, w] : adj[static_cast<size_t>(i)]) {
          acc += w * isdi * inv_sqrt_d[static_cast<size_t>(j)] * x[static_cast<size_t>(j)];
        }
        y[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + acc;
      }
    };
    auto dot = [](const std::vector<double>& a, const std::vector<double>& b) {
      double s = 0.0;
      for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
      return s;
    };
    auto normalize_v = [&](std::vector<double>& v) {
      const double n = std::sqrt(std::max(0.0, dot(v, v)));
      if (n > 1e-15) {
        for (double& x : v) x /= n;
      }
      return n;
    };

    // Build one lambda=0 nullspace basis vector u_c(i) ~ sqrt(deg[i]) per connected component
    // (essential for bi-hemispheric cortical meshes where LH and RH are disjoint!).
    std::vector<std::vector<double>> basis;
    std::vector<int> comp_id(static_cast<size_t>(N), -1);
    std::vector<int> bfs_q;
    bfs_q.reserve(static_cast<size_t>(N));
    int n_comps = 0;
    for (int start = 0; start < N && n_comps < 32; ++start) {
      if (comp_id[static_cast<size_t>(start)] >= 0 || inv_sqrt_d[static_cast<size_t>(start)] <= 0.0) continue;
      bfs_q.clear();
      bfs_q.push_back(start);
      comp_id[static_cast<size_t>(start)] = n_comps;
      for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
        const int u = bfs_q[qi];
        for (const auto& [v, w] : adj[static_cast<size_t>(u)]) {
          (void)w;
          if (comp_id[static_cast<size_t>(v)] < 0 && inv_sqrt_d[static_cast<size_t>(v)] > 0.0) {
            comp_id[static_cast<size_t>(v)] = n_comps;
            bfs_q.push_back(v);
          }
        }
      }
      if (bfs_q.size() >= 2u) {
        std::vector<double> vc(static_cast<size_t>(N), 0.0);
        for (int u : bfs_q) {
          vc[static_cast<size_t>(u)] = std::sqrt(std::max(1e-12, deg[static_cast<size_t>(u)]));
        }
        if (normalize_v(vc) > 1e-12) {
          basis.push_back(std::move(vc));
        }
      }
      ++n_comps;
    }
    auto project_out_nullspace = [&](std::vector<double>& v) {
      for (int i = 0; i < N; ++i) {
        if (inv_sqrt_d[static_cast<size_t>(i)] <= 0.0) v[static_cast<size_t>(i)] = 0.0;
      }
      for (const auto& b : basis) {
        const double p = dot(v, b);
        for (int i = 0; i < N; ++i) v[static_cast<size_t>(i)] -= p * b[static_cast<size_t>(i)];
      }
    };

    // Orthogonal subspace iteration on S = 2I - L (converges cleanly to smallest K non-trivial modes of L)
    std::vector<std::vector<double>> Q(static_cast<size_t>(K), std::vector<double>(static_cast<size_t>(N), 0.0));
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto rand_u = [&]() -> double {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return (static_cast<double>(rng * 2685821657736338717ULL >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    };
    for (int k = 0; k < K; ++k) {
      for (int i = 0; i < N; ++i) Q[static_cast<size_t>(k)][static_cast<size_t>(i)] = rand_u();
      project_out_nullspace(Q[static_cast<size_t>(k)]);
      for (int j = 0; j < k; ++j) {
        const double pj = dot(Q[static_cast<size_t>(k)], Q[static_cast<size_t>(j)]);
        for (int i = 0; i < N; ++i) Q[static_cast<size_t>(k)][static_cast<size_t>(i)] -= pj * Q[static_cast<size_t>(j)][static_cast<size_t>(i)];
      }
      normalize_v(Q[static_cast<size_t>(k)]);
    }
    std::vector<double> tmp;
    const int n_iter = (N > 256) ? 35 : 45;
    for (int it = 0; it < n_iter; ++it) {
      for (int k = 0; k < K; ++k) {
        apply_S(Q[static_cast<size_t>(k)], tmp);
        Q[static_cast<size_t>(k)].swap(tmp);
        // Deflate all connected-component nullspace modes
        project_out_nullspace(Q[static_cast<size_t>(k)]);
        // Modified Gram-Schmidt against previous modes
        for (int j = 0; j < k; ++j) {
          const double pj = dot(Q[static_cast<size_t>(k)], Q[static_cast<size_t>(j)]);
          for (int i = 0; i < N; ++i) Q[static_cast<size_t>(k)][static_cast<size_t>(i)] -= pj * Q[static_cast<size_t>(j)][static_cast<size_t>(i)];
        }
        normalize_v(Q[static_cast<size_t>(k)]);
      }
    }

    // Compute Rayleigh quotients lambda_k = 2 - <q_k, S q_k> and sort ascending
    std::vector<std::pair<double, int>> eigs;
    eigs.reserve(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
      apply_S(Q[static_cast<size_t>(k)], tmp);
      const double lam = std::max(0.0, 2.0 - dot(Q[static_cast<size_t>(k)], tmp));
      eigs.push_back({lam, k});
    }
    std::sort(eigs.begin(), eigs.end());

    std::vector<double> evals(static_cast<size_t>(K), 0.0);
    std::vector<double> packed(static_cast<size_t>(K * N), 0.0);
    std::vector<std::string> mode_labels;
    for (int m = 0; m < K; ++m) {
      evals[static_cast<size_t>(m)] = eigs[static_cast<size_t>(m)].first;
      const auto& q = Q[static_cast<size_t>(eigs[static_cast<size_t>(m)].second)];
      std::copy(q.begin(), q.end(), packed.begin() + static_cast<size_t>(m * N));
      mode_labels.push_back("Mode " + std::to_string(m + 1));
    }

    std::string mat_gid;
    if (ctx.dao && ctx.project_id > 0) {
      tvb_gui::MatrixAnalysisData mat;
      mat.gid = tvb_gui::Uuid::generate();
      mat.analysis_kind = "GeometricEigenmodes";
      mat.title = src_label + " Eigenmodes (" + std::to_string(K) + ")";
      mat.shape = {K, N};
      mat.array_data = packed;
      mat.frequencies = evals;
      mat.labels = mode_labels;
      if (!src_gid.empty()) mat.source_gid = tvb_gui::Uuid::from_string(src_gid);
      const int64_t op = ctx.dao->register_operation(
          ctx.project_id, "GeometricEigenmodes", "4-FINISHED",
          src_gid.empty() ? std::vector<std::string>{} : std::vector<std::string>{src_gid});
      if (ctx.dao->store_matrix_analysis(ctx.project_id, mat, op,
                                         src_gid.empty() ? std::vector<std::string>{}
                                                         : std::vector<std::string>{src_gid})) {
        mat_gid = mat.gid.str();
        res.created_gids.push_back(mat_gid);
        res.created_types.push_back("GeometricEigenmodes");
      }
    }

    const int show_m = std::clamp(active_mode - 1, 0, K - 1);
    const double lam_show = evals[static_cast<size_t>(show_m)];
    const double wlen = (lam_show > 1e-6) ? (6.283185307179586 / std::sqrt(lam_show)) : 0.0;
    char l_buf[24], wl_buf[24];
    std::snprintf(l_buf, sizeof(l_buf), "%.4f", lam_show);
    std::snprintf(wl_buf, sizeof(wl_buf), "%.2f", wlen);

    // Scene 1: Eigenvalue Spectrum
    {
      std::vector<double> mx(static_cast<size_t>(K)), my = evals;
      double emax = 1e-4;
      for (int m = 0; m < K; ++m) {
        mx[static_cast<size_t>(m)] = static_cast<double>(m + 1);
        emax = std::max(emax, my[static_cast<size_t>(m)]);
      }
      Plot2DScene sc;
      sc.id = "eig_spectrum";
      sc.tab_label = "Eigenvalue Spectrum";
      sc.title = "Laplacian Eigenvalue Spectrum (" + source + ")";
      sc.x_label = "Mode Index k";
      sc.y_label = "Eigenvalue \xCE\xBB_k";
      sc.x_min = 0.5;
      sc.x_max = static_cast<double>(K) + 0.5;
      sc.y_min = 0.0;
      sc.y_max = emax * 1.18;
      sc.badges = {
          {"Source", source, 0xA855F7FFu},
          {"\xCE\xBB_" + std::to_string(show_m + 1), l_buf, 0x38BDF8FFu},
          {"Wavelength", wl_buf, 0xF59E0BFFu},
          {"Nodes", std::to_string(N), 0x22C55EFFu},
      };
      sc.polylines.push_back({"\xCE\xBB_k", mx, my, 0x38BDF8FFu, false, 2.2f});
      for (int m = 0; m < K; ++m) {
        sc.markers.push_back({(m == show_m) ? ("M" + std::to_string(m + 1)) : "", "",
                              mx[static_cast<size_t>(m)], my[static_cast<size_t>(m)],
                              (m == show_m) ? "diamond" : "circle",
                              (m == show_m) ? 0xF59E0BFFu : 0x38BDF8FFu,
                              (m == show_m) ? 6.0f : 4.0f, "eig"});
      }
      res.scenes.push_back(std::move(sc));
    }

    // Scene 2: Active Mode Spatial Profile
    {
      const int n_plot = std::min(N, 500);
      const int stride = std::max(1, N / n_plot);
      std::vector<double> xs, ys;
      double ymin = 0.0, ymax = 0.0;
      for (int i = 0; i < N; i += stride) {
        const double v = packed[static_cast<size_t>(show_m * N + i)];
        xs.push_back(static_cast<double>(i));
        ys.push_back(v);
        ymin = std::min(ymin, v);
        ymax = std::max(ymax, v);
      }
      const double ypad = 0.12 * std::max(1e-4, ymax - ymin);
      Plot2DScene sc;
      sc.id = "eig_profile";
      sc.tab_label = "Mode Profile";
      sc.title = "Eigenmode " + std::to_string(show_m + 1) + " Spatial Loading";
      sc.x_label = (source == "Connectome") ? "Region Index" : "Vertex Index";
      sc.y_label = "Mode Amplitude";
      sc.x_min = 0.0;
      sc.x_max = static_cast<double>(std::max(1, N - 1));
      sc.y_min = ymin - ypad;
      sc.y_max = ymax + ypad;
      sc.badges = {
          {"Mode", "#" + std::to_string(show_m + 1), 0xA855F7FFu},
          {"\xCE\xBB", l_buf, 0x38BDF8FFu},
          {"Nodes", std::to_string(N), 0x22C55EFFu},
      };
      sc.polylines.push_back({"Mode " + std::to_string(show_m + 1), xs, ys, 0x22C55EFFu, false, 1.8f});
      sc.polylines.push_back({"Zero", {0.0, sc.x_max}, {0.0, 0.0}, 0x64748BFFu, true, 1.0f});
      res.scenes.push_back(std::move(sc));
    }

    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf), "Computed %d Laplacian eigenmodes on %s (%d nodes, lambda_1=%.4f)",
                  K, source.c_str(), N, evals[0]);
    res.ok = true;
    res.summary = sbuf;
    res.payload = {
        {"source", source},
        {"source_gid", src_gid},
        {"scalar_map_gid", mat_gid},
        {"n_modes", K},
        {"n_nodes", N},
        {"eigenvalues", evals},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ---------------------------------------------------------------------------
// Wave 3 (P3): fit.sparse_ec — Sparse Effective Connectivity & Homeostasis Fit
// ---------------------------------------------------------------------------

ToolSpec spec_fit_sparse_ec() {
  ToolSpec s;
  s.id = "fit.sparse_ec";
  s.title = "Sparse Effective Connectivity & Homeostasis Fit";
  s.category = "fit";
  s.description =
      "Fit a non-negative sparse effective connectivity (EC) matrix via linearized "
      "Ornstein-Uhlenbeck covariance matching (proximal ISTA with L1 sparsity) and "
      "optional local inhibitory homeostasis J_i stabilization. Stores inferred ConnectivityData.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"conn_gid", "Structural Prior", ParamKind::DatatypeRef, "Structural Connectivity prior (empty = latest or synthetic)", "", 0, 0, false, {}, "Connectivity"},
      {"target_fc_gid", "Target FC Matrix", ParamKind::DatatypeRef, "Optional empirical FC MatrixAnalysis", "", 0, 0, false, {}, "CorrelationCoefficients|ConnectivityMeasure"},
      {"ts_gid", "Or Target TimeSeries", ParamKind::DatatypeRef, "Optional TimeSeries (computes Pearson FC)", "", 0, 0, false, {}, "TimeSeries"},
      {"l1_lambda", "L1 Sparsity", ParamKind::Float, "Soft-thresholding sparsity penalty", 0.02, 0.0, 0.5, true, {}, ""},
      {"tau_ms", "Time Constant (ms)", ParamKind::Float, "Local decay time constant tau (ms)", 10.0, 1.0, 100.0, true, {}, ""},
      {"apply_homeostasis", "Homeostatic J_i", ParamKind::Bool, "Stabilize local inhibitory feedback J_i per region", true, 0, 1, false, {}, ""},
      {"max_iters", "ISTA Iterations", ParamKind::Int, "Maximum proximal gradient iterations", 60, 10, 300, true, {}, ""},
  };
  return s;
}

ToolResult run_fit_sparse_ec(const WorkbenchContext& ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "fit.sparse_ec";
  try {
    require_dao(ctx, "fit.sparse_ec");
    const double l1_lambda = std::clamp(req.value("l1_lambda", 0.02), 0.0, 0.5);
    const double tau_ms = std::clamp(req.value("tau_ms", 10.0), 1.0, 100.0);
    const bool apply_homeo = req.value("apply_homeostasis", true);
    const int max_iters = std::clamp(req.value("max_iters", 60), 10, 300);

    // Load or synthesize structural prior
    tvb_gui::ConnectivityData conn;
    std::string conn_gid = resolve_gid_optional(*ctx.dao, ctx.project_id, req.value("conn_gid", std::string()), "Connectivity");
    if (!conn_gid.empty()) {
      if (auto c = ctx.dao->load_connectivity(conn_gid)) conn = std::move(*c);
      else conn_gid.clear();
    }
    if (conn.number_of_regions < 3 || conn.weights.empty()) {
      conn = tvb_gui::ConnectivityData::make_synthetic_test(12, 0.25);
      conn_gid.clear();
    }
    const int N = static_cast<int>(std::min<int64_t>(conn.number_of_regions, 256));
    const size_t N2 = static_cast<size_t>(N * N);

    // Resolve target FC (empirical MatrixAnalysis, TimeSeries Pearson FC, or synthetic ground-truth OU FC)
    std::vector<double> target_fc(N2, 0.0);
    std::string fc_source = "SyntheticGroundTruth";
    bool got_fc = false;

    const std::string tfc_gid = req.value("target_fc_gid", std::string());
    if (!tfc_gid.empty()) {
      auto m = ctx.dao->load_matrix_analysis(tfc_gid);
      if (!m || m->shape.size() < 2 || m->shape[0] != N || m->shape[1] != N || m->array_data.size() < N2) {
        std::string got_desc = (!m) ? "missing" : (std::to_string(m->shape.size() >= 1 ? m->shape[0] : 0) + "x" +
                                                     std::to_string(m->shape.size() >= 2 ? m->shape[1] : 0));
        throw std::invalid_argument("fit.sparse_ec: target_fc_gid (" + got_desc +
                                    ") must be a square " + std::to_string(N) + "x" + std::to_string(N) + " matrix");
      }
      for (size_t i = 0; i < N2; ++i) target_fc[i] = std::isfinite(m->array_data[i]) ? m->array_data[i] : 0.0;
      fc_source = "TargetFC:" + tfc_gid.substr(0, 8);
      got_fc = true;
    }
    if (!got_fc) {
      const std::string ts_gid = req.value("ts_gid", std::string());
      if (!ts_gid.empty()) {
        auto ts = ctx.dao->load_timeseries(ts_gid);
        if (!ts || ts->shape[2] != N || ts->shape[0] < 4) {
          std::string got_desc = (!ts) ? "missing" : (std::to_string(ts->shape[0]) + "x" + std::to_string(ts->shape[2]));
          throw std::invalid_argument("fit.sparse_ec: ts_gid (" + got_desc +
                                      ") must have at least 4 samples and " + std::to_string(N) + " regions");
        }
        auto fc_m = tvb_gui::analyzers::compute_pearson_fc(*ts);
        if (fc_m.array_data.size() < N2) {
          throw std::runtime_error("fit.sparse_ec: failed computing Pearson FC from ts_gid " + ts_gid);
        }
        for (size_t i = 0; i < N2; ++i) target_fc[i] = std::isfinite(fc_m.array_data[i]) ? fc_m.array_data[i] : 0.0;
        fc_source = "TimeSeriesFC:" + ts_gid.substr(0, 8);
        got_fc = true;
      }
    }

    auto invert_matrix = [](int n, const std::vector<double>& A, std::vector<double>& invA) -> bool {
      std::vector<double> aug(static_cast<size_t>(n * 2 * n), 0.0);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) aug[static_cast<size_t>(i * 2 * n + j)] = A[static_cast<size_t>(i * n + j)];
        aug[static_cast<size_t>(i * 2 * n + n + i)] = 1.0;
      }
      for (int col = 0; col < n; ++col) {
        int piv = col;
        double mx = std::fabs(aug[static_cast<size_t>(col * 2 * n + col)]);
        for (int r = col + 1; r < n; ++r) {
          const double v = std::fabs(aug[static_cast<size_t>(r * 2 * n + col)]);
          if (v > mx) { mx = v; piv = r; }
        }
        if (mx < 1e-10) return false;
        if (piv != col) {
          for (int k = 0; k < 2 * n; ++k) {
            std::swap(aug[static_cast<size_t>(col * 2 * n + k)], aug[static_cast<size_t>(piv * 2 * n + k)]);
          }
        }
        const double diag = aug[static_cast<size_t>(col * 2 * n + col)];
        for (int k = 0; k < 2 * n; ++k) aug[static_cast<size_t>(col * 2 * n + k)] /= diag;
        for (int r = 0; r < n; ++r) {
          if (r == col) continue;
          const double f = aug[static_cast<size_t>(r * 2 * n + col)];
          if (std::fabs(f) < 1e-15) continue;
          for (int k = 0; k < 2 * n; ++k) {
            aug[static_cast<size_t>(r * 2 * n + k)] -= f * aug[static_cast<size_t>(col * 2 * n + k)];
          }
        }
      }
      invA.assign(static_cast<size_t>(n * n), 0.0);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) invA[static_cast<size_t>(i * n + j)] = aug[static_cast<size_t>(i * 2 * n + n + j)];
      }
      return true;
    };

    auto ou_cov_to_fc = [&](const std::vector<double>& W, const std::vector<double>& J,
                            std::vector<double>& out_fc) -> bool {
      std::vector<double> A(N2, 0.0);
      for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
          A[static_cast<size_t>(i * N + j)] = (i == j) ? J[static_cast<size_t>(i)] : (-W[static_cast<size_t>(i * N + j)]);
        }
      }
      std::vector<double> invA;
      if (!invert_matrix(N, A, invA)) return false;
      std::vector<double> cov(N2, 0.0);
      for (int i = 0; i < N; ++i) {
        for (int j = i; j < N; ++j) {
          double s = 0.0;
          for (int k = 0; k < N; ++k) s += invA[static_cast<size_t>(i * N + k)] * invA[static_cast<size_t>(j * N + k)];
          cov[static_cast<size_t>(i * N + j)] = s;
          cov[static_cast<size_t>(j * N + i)] = s;
        }
      }
      out_fc.assign(N2, 0.0);
      for (int i = 0; i < N; ++i) {
        const double si = std::sqrt(std::max(1e-12, cov[static_cast<size_t>(i * N + i)]));
        for (int j = 0; j < N; ++j) {
          const double sj = std::sqrt(std::max(1e-12, cov[static_cast<size_t>(j * N + j)]));
          out_fc[static_cast<size_t>(i * N + j)] = std::clamp(cov[static_cast<size_t>(i * N + j)] / (si * sj), -1.0, 1.0);
        }
      }
      return true;
    };

    // Normalized structural prior mask
    double w_max = 1e-9;
    std::vector<double> W(N2, 0.0);
    std::vector<uint8_t> mask(N2, 0u);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        if (i == j) continue;
        const double w = std::fabs(conn.weights[static_cast<size_t>(i * conn.number_of_regions + j)]);
        w_max = std::max(w_max, w);
      }
    }
    const double base_decay = 10.0 / tau_ms;
    std::vector<double> J(static_cast<size_t>(N), std::max(1e-3, base_decay));
    for (int i = 0; i < N; ++i) {
      double row_sum = 0.0;
      for (int j = 0; j < N; ++j) {
        if (i == j) continue;
        const double wn = std::fabs(conn.weights[static_cast<size_t>(i * conn.number_of_regions + j)]) / w_max;
        if (wn > 1e-6) {
          mask[static_cast<size_t>(i * N + j)] = 1u;
          W[static_cast<size_t>(i * N + j)] = 0.25 * wn;
          row_sum += W[static_cast<size_t>(i * N + j)];
        }
      }
      if (apply_homeo) {
        J[static_cast<size_t>(i)] = std::max(1e-3, std::max(base_decay, 1.15 * row_sum + 0.55));
      } else if (row_sum >= 0.92 * J[static_cast<size_t>(i)]) {
        const double sc = (0.92 * J[static_cast<size_t>(i)]) / row_sum;
        for (int j = 0; j < N; ++j) W[static_cast<size_t>(i * N + j)] *= sc;
      }
    }

    if (!got_fc) {
      // Synthetic ground truth derived from scaled structural prior
      std::vector<double> W_gt(N2, 0.0);
      std::vector<double> J_gt(static_cast<size_t>(N), 1.0);
      for (int i = 0; i < N; ++i) {
        double rs = 0.0;
        for (int j = 0; j < N; ++j) {
          if (i == j || !mask[static_cast<size_t>(i * N + j)]) continue;
          const double gain = 0.45 + 0.35 * std::sin(0.7 * i + 1.1 * j);
          W_gt[static_cast<size_t>(i * N + j)] = gain * (std::fabs(conn.weights[static_cast<size_t>(i * conn.number_of_regions + j)]) / w_max);
          rs += W_gt[static_cast<size_t>(i * N + j)];
        }
        J_gt[static_cast<size_t>(i)] = std::max(1.0, 1.2 * rs + 0.5);
      }
      ou_cov_to_fc(W_gt, J_gt, target_fc);
    }

    auto fc_mse = [&](const std::vector<double>& mfc) -> double {
      double s = 0.0;
      size_t cnt = 0;
      for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
          const double d = target_fc[static_cast<size_t>(i * N + j)] - mfc[static_cast<size_t>(i * N + j)];
          s += d * d;
          ++cnt;
        }
      }
      return (cnt > 0) ? (s / static_cast<double>(cnt)) : 0.0;
    };

    // Proximal ISTA covariance-matching update on sparse W_eff with Hurwitz safety & backtracking
    std::vector<double> model_fc(N2, 0.0);
    double lr = 0.14;
    if (ou_cov_to_fc(W, J, model_fc)) {
      double cur_mse = fc_mse(model_fc);
      std::vector<double> W_cand(N2, 0.0), J_cand(static_cast<size_t>(N), 0.0), fc_cand(N2, 0.0);
      for (int it = 0; it < max_iters && lr > 1e-4; ++it) {
        W_cand = W;
        J_cand = J;
        for (int i = 0; i < N; ++i) {
          double row_sum = 0.0;
          for (int j = 0; j < N; ++j) {
            if (i == j || !mask[static_cast<size_t>(i * N + j)]) continue;
            const double err = target_fc[static_cast<size_t>(i * N + j)] - model_fc[static_cast<size_t>(i * N + j)];
            const double cand = W[static_cast<size_t>(i * N + j)] + lr * err;
            const double shrunk = std::max(0.0, cand - lr * l1_lambda);
            W_cand[static_cast<size_t>(i * N + j)] = std::min(1.5, shrunk);
            row_sum += W_cand[static_cast<size_t>(i * N + j)];
          }
          if (apply_homeo) {
            J_cand[static_cast<size_t>(i)] = std::max(1e-3, std::max(base_decay, 1.18 * row_sum + 0.50));
          } else if (row_sum >= 0.92 * J_cand[static_cast<size_t>(i)]) {
            const double sc = (0.92 * J_cand[static_cast<size_t>(i)]) / row_sum;
            for (int j = 0; j < N; ++j) W_cand[static_cast<size_t>(i * N + j)] *= sc;
          }
        }
        if (ou_cov_to_fc(W_cand, J_cand, fc_cand)) {
          const double cand_mse = fc_mse(fc_cand);
          if (cand_mse <= cur_mse * 1.005 || it == 0) {
            W.swap(W_cand);
            J.swap(J_cand);
            model_fc.swap(fc_cand);
            cur_mse = cand_mse;
          } else {
            lr *= 0.5;
          }
        } else {
          lr *= 0.5;
        }
      }
    }
    ou_cov_to_fc(W, J, model_fc);

    // Compute off-diagonal FC Pearson r, sparsity, and spectral radius rho(W / J)
    std::vector<double> emp_off, mod_off;
    emp_off.reserve(N2); mod_off.reserve(N2);
    int nnz_ec = 0, total_off = 0;
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        if (i == j) continue;
        ++total_off;
        if (W[static_cast<size_t>(i * N + j)] > 1e-4) ++nnz_ec;
        if (j > i) {
          emp_off.push_back(target_fc[static_cast<size_t>(i * N + j)]);
          mod_off.push_back(model_fc[static_cast<size_t>(i * N + j)]);
        }
      }
    }
    double pearson_r = 0.0;
    if (emp_off.size() >= 2u) {
      double se = 0.0, sm = 0.0;
      for (size_t k = 0; k < emp_off.size(); ++k) { se += emp_off[k]; sm += mod_off[k]; }
      const double me = se / static_cast<double>(emp_off.size());
      const double mm = sm / static_cast<double>(emp_off.size());
      double cov = 0.0, ve = 0.0, vm = 0.0;
      for (size_t k = 0; k < emp_off.size(); ++k) {
        const double de = emp_off[k] - me, dm = mod_off[k] - mm;
        cov += de * dm; ve += de * de; vm += dm * dm;
      }
      if (ve > 1e-18 && vm > 1e-18) pearson_r = std::clamp(cov / std::sqrt(ve * vm), -1.0, 1.0);
    }
    // Power-iteration estimate of spectral radius rho(D_J^{-1} W)
    std::vector<double> pv(static_cast<size_t>(N), 1.0 / std::sqrt(static_cast<double>(N))), pv2(static_cast<size_t>(N), 0.0);
    double rho = 0.0;
    for (int it = 0; it < 20; ++it) {
      double nrm = 0.0;
      for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += W[static_cast<size_t>(i * N + j)] * pv[static_cast<size_t>(j)];
        pv2[static_cast<size_t>(i)] = s / std::max(1e-6, J[static_cast<size_t>(i)]);
        nrm += pv2[static_cast<size_t>(i)] * pv2[static_cast<size_t>(i)];
      }
      rho = std::sqrt(nrm);
      if (rho < 1e-12) break;
      for (int i = 0; i < N; ++i) pv[static_cast<size_t>(i)] = pv2[static_cast<size_t>(i)] / rho;
    }
    const double sparsity = 1.0 - static_cast<double>(nnz_ec) / static_cast<double>(std::max(1, total_off));

    // Store inferred ConnectivityData
    tvb_gui::ConnectivityData ec_conn = conn;
    ec_conn.gid = tvb_gui::Uuid::generate();
    ec_conn.title = "SparseEC (" + std::to_string(N) + ", r=" + std::to_string(pearson_r).substr(0, 5) + ")";
    ec_conn.number_of_regions = N;
    ec_conn.weights = W;
    if (ec_conn.tract_lengths.size() < N2) ec_conn.tract_lengths.assign(N2, 10.0);
    else ec_conn.tract_lengths.resize(N2);
    if (ec_conn.region_labels.size() > static_cast<size_t>(N)) ec_conn.region_labels.resize(static_cast<size_t>(N));
    if (ec_conn.centres.size() > static_cast<size_t>(N * 3)) ec_conn.centres.resize(static_cast<size_t>(N * 3));
    if (ec_conn.orientations.size() > static_cast<size_t>(N * 3)) ec_conn.orientations.resize(static_cast<size_t>(N * 3));
    if (ec_conn.areas.size() > static_cast<size_t>(N)) ec_conn.areas.resize(static_cast<size_t>(N));
    if (ec_conn.cortical.size() > static_cast<size_t>(N)) ec_conn.cortical.resize(static_cast<size_t>(N));
    if (ec_conn.hemispheres.size() > static_cast<size_t>(N)) ec_conn.hemispheres.resize(static_cast<size_t>(N));
    ec_conn.configure();
    const int64_t op = ctx.dao->register_operation(
        ctx.project_id, "FitSparseEC", "4-FINISHED",
        conn_gid.empty() ? std::vector<std::string>{} : std::vector<std::string>{conn_gid});
    std::string err;
    if (!ctx.dao->store_connectivity(ctx.project_id, ec_conn, op,
                                     conn_gid.empty() ? std::vector<std::string>{} : std::vector<std::string>{conn_gid},
                                     &err)) {
      throw std::runtime_error("Failed storing inferred EC Connectivity: " + err);
    }

    char r_buf[24], sp_buf[24], rh_buf[24];
    std::snprintf(r_buf, sizeof(r_buf), "%.3f", pearson_r);
    std::snprintf(sp_buf, sizeof(sp_buf), "%.0f%%", sparsity * 100.0);
    std::snprintf(rh_buf, sizeof(rh_buf), "%.3f", rho);
    std::vector<PlotBadge> badges = {
        {"Pearson r", r_buf, 0x22C55EFFu},
        {"Sparsity", sp_buf, 0xA855F7FFu},
        {"Spectral \xCF\x81", rh_buf, (rho < 0.95 ? 0x38BDF8FFu : 0xF43F5EFFu)},
        {"Homeostasis", apply_homeo ? "ON" : "OFF", 0xF59E0BFFu},
    };

    // Scene 1: Inferred EC heatmap
    {
      Plot2DScene sc = make_heatmap_scene(
          "sparse_ec_mat", "Inferred Sparse Effective Connectivity (W_eff)",
          "Source Region", "Target Region", N, N, W, false);
      sc.tab_label = "Inferred EC";
      sc.badges = badges;
      res.scenes.push_back(std::move(sc));
    }

    // Scene 2: FC Fit Scatter (Empirical vs Model FC)
    {
      double fmin = 0.0, fmax = 0.5;
      for (size_t k = 0; k < emp_off.size(); ++k) {
        fmin = std::min({fmin, emp_off[k], mod_off[k]});
        fmax = std::max({fmax, emp_off[k], mod_off[k]});
      }
      const double fpad = 0.08 * std::max(0.2, fmax - fmin);
      Plot2DScene sc;
      sc.id = "sparse_ec_fc_fit";
      sc.tab_label = "FC Fit Scatter";
      sc.title = "Model vs Target Off-Diagonal FC (" + fc_source + ")";
      sc.x_label = "Target FC";
      sc.y_label = "Model FC (OU Linearized)";
      sc.x_min = fmin - fpad;
      sc.x_max = fmax + fpad;
      sc.y_min = fmin - fpad;
      sc.y_max = fmax + fpad;
      sc.badges = badges;
      sc.polylines.push_back({"Identity", {sc.x_min, sc.x_max}, {sc.x_min, sc.x_max}, 0x64748BFFu, true, 1.2f});
      const size_t step = std::max<size_t>(1, emp_off.size() / 120);
      for (size_t k = 0; k < emp_off.size(); k += step) {
        sc.markers.push_back({"", "", emp_off[k], mod_off[k], "circle", 0x38BDF8FFu, 3.6f, "fc_pt"});
      }
      res.scenes.push_back(std::move(sc));
    }

    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf), "Sparse EC (%dx%d, %s): FC r=%.3f, sparsity=%.0f%%, rho=%.3f",
                  N, N, fc_source.c_str(), pearson_r, sparsity * 100.0, rho);
    res.ok = true;
    res.created_gids = {ec_conn.gid.str()};
    res.created_types = {"Connectivity"};
    res.summary = sbuf;
    res.payload = {
        {"ec_conn_gid", ec_conn.gid.str()},
        {"n_regions", N},
        {"fc_source", fc_source},
        {"pearson_r", pearson_r},
        {"sparsity", sparsity},
        {"spectral_radius", rho},
        {"apply_homeostasis", apply_homeo},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace tvb::workbench
