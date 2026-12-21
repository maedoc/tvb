#include "session_dag.hpp"

#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace tvb::workbench {

namespace {

std::string format_hms_now() {
  const std::time_t t = std::time(nullptr);
  std::tm tm_buf{};
#if defined(_WIN32)
  localtime_s(&tm_buf, &t);
#else
  localtime_r(&t, &tm_buf);
#endif
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
  return std::string(buf);
}

void append_cell_log(SessionCell& cell, const std::string& msg) {
  if (msg.empty()) return;
  cell.logs.push_back("[" + format_hms_now() + "] " + msg);
  constexpr size_t kMaxLogs = 24u;
  if (cell.logs.size() > kMaxLogs) {
    cell.logs.erase(cell.logs.begin(),
                    cell.logs.begin() + static_cast<std::ptrdiff_t>(cell.logs.size() - kMaxLogs));
  }
}

std::string generate_hex8_id() {
  static std::mutex rng_mtx;
  std::lock_guard<std::mutex> lk(rng_mtx);
  std::random_device rd;
  const uint64_t t = static_cast<uint64_t>(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
  std::mt19937_64 gen((static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^ t);
  const uint32_t v = static_cast<uint32_t>(gen() & 0xFFFFFFFFu);
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return std::string(buf);
}

std::string format_cell_id(int seq) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "c%02d", seq);
  return std::string(buf);
}

std::string to_lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

bool is_word_boundary(const std::string& s, size_t idx) {
  if (idx == 0) return true;
  const char prev = s[idx - 1];
  return prev == '.' || prev == '_' || prev == '-' || prev == ' ' || prev == '/';
}

// Split fuzzy search query into lowercase tokens on whitespace, punctuation separators,
// and letter<->digit boundaries (so "stage2", "stage 2 ", "sbi nsf", "fcd analyze" all work).
std::vector<std::string> tokenize_fuzzy_query(const std::string& raw) {
  std::vector<std::string> tokens;
  std::string cur;
  auto flush = [&]() {
    if (!cur.empty()) {
      tokens.push_back(std::move(cur));
      cur.clear();
    }
  };
  for (size_t i = 0; i < raw.size(); ++i) {
    const unsigned char uc = static_cast<unsigned char>(raw[i]);
    if (std::isspace(uc) || raw[i] == ',' || raw[i] == ';' || raw[i] == '/' ||
        raw[i] == ':' || raw[i] == '-' || raw[i] == '_') {
      flush();
      continue;
    }
    const char lc = static_cast<char>(std::tolower(uc));
    if (!cur.empty()) {
      const bool prev_digit = std::isdigit(static_cast<unsigned char>(cur.back())) != 0;
      const bool prev_alpha = std::isalpha(static_cast<unsigned char>(cur.back())) != 0;
      const bool cur_digit = std::isdigit(uc) != 0;
      const bool cur_alpha = std::isalpha(uc) != 0;
      if ((prev_alpha && cur_digit) || (prev_digit && cur_alpha)) {
        flush();
      }
    }
    cur.push_back(lc);
  }
  flush();
  return tokens;
}

// Case-insensitive fuzzy subsequence matcher returning >0 on match, 0 on mismatch.
int fuzzy_match_score(const std::string& query_raw, const std::string& text_raw) {
  const std::string q_trim = [&]() {
    size_t a = 0, b = query_raw.size();
    while (a < b && std::isspace(static_cast<unsigned char>(query_raw[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(query_raw[b - 1]))) --b;
    return to_lower_ascii(query_raw.substr(a, b - a));
  }();
  if (q_trim.empty()) return 1;
  bool has_alnum = false;
  for (unsigned char uc : q_trim) {
    if (std::isalnum(uc) || uc >= 0x80u) {
      has_alnum = true;
      break;
    }
  }
  if (!has_alnum) return 0;
  if (text_raw.empty()) return 0;
  const std::string q = q_trim;
  const std::string t = to_lower_ascii(text_raw);

  // Exact match / prefix / contiguous substring bonuses
  if (t == q) return 400;
  const size_t sub_pos = t.find(q);
  if (sub_pos != std::string::npos) {
    int score = 200;
    if (sub_pos == 0) score += 80;
    else if (is_word_boundary(t, sub_pos)) score += 50;
    score -= static_cast<int>(std::min<size_t>(sub_pos, 40));
    return std::max(1, score);
  }

  // Subsequence match
  size_t qi = 0;
  int score = 0;
  int consecutive = 0;
  size_t first_pos = std::string::npos;
  for (size_t ti = 0; ti < t.size() && qi < q.size(); ++ti) {
    if (t[ti] == q[qi]) {
      if (first_pos == std::string::npos) first_pos = ti;
      score += 12;
      if (is_word_boundary(t, ti)) score += 18;
      if (consecutive > 0) score += 10 * consecutive;
      ++consecutive;
      ++qi;
    } else {
      consecutive = 0;
    }
  }
  if (qi < q.size()) return 0;
  if (first_pos != std::string::npos) {
    score -= static_cast<int>(std::min<size_t>(first_pos, 20));
  }
  return std::max(1, score);
}

std::string build_tool_search_keywords(const ToolSpec& t,
                                       const std::vector<std::string>& out_types) {
  std::string kw = t.id + " " + t.title + " " + t.category + " " + t.description;
  for (const auto& ty : out_types) {
    kw += " " + ty;
  }
  for (const auto& p : t.params) {
    kw += " " + p.name + " " + p.label + " " + p.datatype_filter;
    for (const auto& ec : p.enum_choices) {
      kw += " " + ec;
    }
  }
  // Domain synonyms frequently typed by TVB notebook users
  if (t.id == "sbi.sample_bank") kw += " sbi1 stage1 monte carlo bank prior simulation";
  else if (t.id == "sbi.train_posterior") kw += " sbi2 stage2 train cde neural density posterior nsf maf mdn";
  else if (t.id == "sbi.calibrate_posterior") kw += " sbi3 stage3 sbc hpd coverage calibration rank";
  else if (t.id == "sbi.infer_observation") kw += " sbi4 stage4 infer observation posterior sample";
  else if (t.id == "sbi.batch_cohort_infer") kw += " cohort sbi batch inference subjects";
  else if (t.id == "mosaic.add_monitor") kw += " bold fmri hemodynamic eeg raw monitor";
  else if (t.id == "fit.score_sweep") kw += " warmstart warm start coarse sweep fit";
  else if (t.id == "fit.run_adjoint") kw += " adjoint gradient optimize fit conduction velocity";
  else if (t.id == "explore.run_sweep") kw += " pse parameter sweep simd heatmap";
  else if (t.id == "analyze.run") kw += " fc fcd psd fourier coherence wavelet pca mse graph";
  else if (t.id == "analyze.batch_cohort") kw += " cohort mean fc fcd psd mse";
  else if (t.id == "compare.diff") kw += " diff counterfactual branch lesion compare b-a";
  else if (t.id == "model.configure") kw += " regime preset dynamical neural mass bifurcation";
  return kw;
}

int score_multi_token_item(const std::vector<std::string>& tokens,
                           const std::string& raw_trimmed,
                           const std::string& id,
                           const std::string& title,
                           const std::string& category,
                           const std::string& description,
                           const std::string& extra_keywords) {
  if (tokens.empty()) return 1;
  int total = 0;
  for (const auto& tok : tokens) {
    const int s_id = fuzzy_match_score(tok, id);
    const int s_title = fuzzy_match_score(tok, title);
    const int s_cat = fuzzy_match_score(tok, category);
    const int s_desc = fuzzy_match_score(tok, description);
    int s_kw = 0;
    if (!extra_keywords.empty()) {
      size_t kpos = 0;
      while (kpos < extra_keywords.size()) {
        while (kpos < extra_keywords.size() &&
               std::isspace(static_cast<unsigned char>(extra_keywords[kpos]))) {
          ++kpos;
        }
        if (kpos >= extra_keywords.size()) break;
        size_t kend = kpos;
        while (kend < extra_keywords.size() &&
               !std::isspace(static_cast<unsigned char>(extra_keywords[kend]))) {
          ++kend;
        }
        s_kw = std::max(s_kw, fuzzy_match_score(tok, extra_keywords.substr(kpos, kend - kpos)));
        kpos = kend;
      }
    }
    const int best = std::max({s_id * 2, s_title * 2, s_cat, s_desc, s_kw});
    if (best <= 0) return 0;  // AND semantics across query tokens
    total += best;
  }
  // Contiguous phrase bonus for direct ID / title matches
  if (!raw_trimmed.empty()) {
    const int phrase_id = fuzzy_match_score(raw_trimmed, id);
    const int phrase_title = fuzzy_match_score(raw_trimmed, title);
    total += std::max(phrase_id, phrase_title);
  }
  return total;
}

bool infer_region_hemisphere_optional(const std::vector<std::string>& labels,
                                      size_t idx,
                                      int& out_hemi) {
  if (idx >= labels.size()) return false;
  const std::string& raw = labels[idx];
  if (raw.empty()) return false;
  const std::string low = to_lower_ascii(raw);
  if (low.rfind("lh", 0) == 0 || low.rfind("l_", 0) == 0 || low.rfind("l-", 0) == 0 ||
      low.rfind("left", 0) == 0 || low.find("ctx-lh") != std::string::npos ||
      low.find("_lh") != std::string::npos || low.find("-lh") != std::string::npos ||
      low.find(".lh") != std::string::npos) {
    out_hemi = 0;
    return true;
  }
  if (low.rfind("rh", 0) == 0 || low.rfind("r_", 0) == 0 || low.rfind("r-", 0) == 0 ||
      low.rfind("right", 0) == 0 || low.find("ctx-rh") != std::string::npos ||
      low.find("_rh") != std::string::npos || low.find("-rh") != std::string::npos ||
      low.find(".rh") != std::string::npos) {
    out_hemi = 1;
    return true;
  }
  // Distinguish real TVB-style "lPFC" / "rV1" (lowercase l/r followed by uppercase)
  // from fallback synthetic labels "R0", "R1", "Region_0".
  if (raw.size() >= 2 && std::isupper(static_cast<unsigned char>(raw[1])) &&
      low.rfind("region", 0) != 0) {
    if (raw[0] == 'l') { out_hemi = 0; return true; }
    if (raw[0] == 'r') { out_hemi = 1; return true; }
  }
  return false;
}

void add_parsed_node_expr_indices(const std::string& expr_raw,
                                  int total_n,
                                  std::set<int>& out) {
  if (expr_raw.empty() || total_n <= 0) return;
  auto trim_s = [](const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
  };
  auto parse_int_strict = [](const std::string& s, int& val) -> bool {
    if (s.empty()) return false;
    int v = 0;
    auto fc = std::from_chars(s.data(), s.data() + s.size(), v);
    if (fc.ec != std::errc{} || fc.ptr != s.data() + s.size()) return false;
    val = v;
    return true;
  };
  size_t pos = 0;
  while (pos <= expr_raw.size()) {
    const size_t sep = expr_raw.find_first_of(",;", pos);
    const std::string tok = trim_s(
        sep == std::string::npos ? expr_raw.substr(pos) : expr_raw.substr(pos, sep - pos));
    if (!tok.empty()) {
      const size_t colon = tok.find(':');
      const size_t dash = tok.find('-');
      if (colon != std::string::npos && tok.find(':', colon + 1) == std::string::npos) {
        int a = 0, b = total_n;
        const std::string lhs = trim_s(tok.substr(0, colon));
        const std::string rhs = trim_s(tok.substr(colon + 1));
        if ((lhs.empty() || parse_int_strict(lhs, a)) &&
            (rhs.empty() || parse_int_strict(rhs, b))) {
          if (a < 0) a += total_n;
          if (b < 0) b += total_n;
          a = std::clamp(a, 0, total_n);
          b = std::clamp(b, 0, total_n);
          for (int k = a; k < b; ++k) out.insert(k);
        }
      } else if (dash != std::string::npos && dash > 0 && tok.find('-', dash + 1) == std::string::npos) {
        int a = 0, b = 0;
        if (parse_int_strict(trim_s(tok.substr(0, dash)), a) &&
            parse_int_strict(trim_s(tok.substr(dash + 1)), b) && a >= 0 && b >= a) {
          for (int k = std::clamp(a, 0, total_n); k <= std::min(b, total_n - 1); ++k) out.insert(k);
        }
      } else {
        int idx = 0;
        if (parse_int_strict(tok, idx) && idx >= 0 && idx < total_n) {
          out.insert(idx);
        }
      }
    }
    if (sep == std::string::npos) break;
    pos = sep + 1;
  }
}

// Static output-type expectations used when an upstream cell has not run yet.
std::vector<std::string> expected_output_types_for_tool(const std::string& tool_id) {
  if (tool_id == "data.create_synthetic_kit") {
    return {"Connectivity", "Surface", "RegionMapping", "MosaicNetwork"};
  }
  if (tool_id == "data.generate_cohort") {
    return {"Connectivity", "MosaicNetwork", "TimeSeriesRegion"};
  }
  if (tool_id == "data.download_starter_pack") {
    return {"Connectivity", "Surface", "RegionMapping", "SensorsEEG", "ProjectionSurfaceEEG"};
  }
  if (tool_id == "data.load_tvb_dataset") {
    return {"Connectivity", "Surface", "RegionMapping"};
  }
  if (tool_id == "data.import_file") {
    return {"Connectivity", "Surface", "TimeSeriesRegion"};
  }
  if (tool_id == "data.lesion_connectivity" || tool_id == "conn.synthetic" ||
      tool_id == "conn.slice") {
    return {"Connectivity"};
  }
  if (tool_id == "surface.synthetic") {
    return {"Surface", "RegionMapping"};
  }
  if (tool_id == "surface.geodesic_coupling") {
    return {"LocalConnectivity", "SurfaceScalarMap"};
  }
  if (tool_id == "surface.eigenmodes") {
    return {"GeometricEigenmodes"};
  }
  if (tool_id == "fit.sparse_ec") {
    return {"Connectivity"};
  }
  if (tool_id == "dyn.phase_plane_2d" || tool_id == "dyn.continue_1d" ||
      tool_id == "dyn.continue_codim2" || tool_id == "dyn.prc_and_poincare") {
    return {"DynamicsRange"};
  }
  if (tool_id == "model.configure" || tool_id == "model.custom_expr") {
    return {"DynamicalRegime", "DynamicsRange"};
  }
  if (tool_id == "mosaic.configure" || tool_id == "mosaic.add_subnetwork" ||
      tool_id == "mosaic.add_projection" || tool_id == "mosaic.add_stimulus" ||
      tool_id == "mosaic.add_monitor" || tool_id == "mosaic.apply_heterogeneity") {
    return {"MosaicNetwork"};
  }
  if (tool_id == "param.space") {
    return {"ParameterSpace"};
  }
  if (tool_id == "feature.pipeline") {
    return {"FeaturePipeline"};
  }
  if (tool_id == "sim.run_mosaic") {
    return {"TimeSeriesRegion"};
  }
  if (tool_id == "explore.run_sweep") {
    return {"DataTypeGroup"};
  }
  if (tool_id == "fit.run_adjoint") {
    return {"MosaicNetwork"};
  }
  if (tool_id == "fit.score_sweep") {
    return {"FitWarmStart"};
  }
  if (tool_id == "sbi.sample_bank") {
    return {"SimulationBank"};
  }
  if (tool_id == "sbi.train_posterior") {
    return {"AmortizedPosterior"};
  }
  if (tool_id == "sbi.calibrate_posterior") {
    return {"PosteriorCalibrationReport"};
  }
  if (tool_id == "sbi.infer_observation" || tool_id == "sbi.batch_cohort_infer" ||
      tool_id == "fit.bayesian_posterior") {
    return {"PosteriorResult"};
  }
  if (tool_id == "analyze.run" || tool_id == "analyze.batch_cohort") {
    return {"MatrixAnalysis"};
  }
  if (tool_id == "ts.inspect" || tool_id == "compare.overlay") {
    return {};
  }
  return {};
}

std::vector<std::string> effective_cell_output_types(const SessionCell& cell) {
  if (!cell.output_types.empty()) return cell.output_types;
  if (cell.tool_id == "analyze.run" || cell.tool_id == "analyze.batch_cohort") {
    const std::string kind = cell.params.is_object() ? cell.params.value("kind", std::string("fc")) : "fc";
    if (kind == "fc") return {"CorrelationCoefficients"};
    if (kind == "graph") return {"ConnectivityMeasure"};
    if (kind == "psd") return {"FourierSpectrum"};
    if (kind == "fcd") return {"FcdMatrix"};
    if (kind == "coherence") return {"CoherenceSpectrum"};
    if (kind == "wavelet") return {"WaveletCoefficients"};
    if (kind == "pca") return {"PrincipalComponents"};
    if (kind == "mse") return {"MultiscaleEntropy"};
    if (kind == "kuramoto") return {"KuramotoMetastability"};
    if (kind == "complexity") return {"EvokedComplexity"};
    return {"MatrixAnalysis"};
  }
  return expected_output_types_for_tool(cell.tool_id);
}

bool cell_has_json_spec_output(const SessionCell& cell, const std::string& filter = "") {
  if (!cell.payload.is_object()) return false;
  if (!filter.empty()) {
    const std::string key = json_spec_payload_key(filter);
    return !key.empty() && cell.payload.contains(key) && cell.payload[key].is_object();
  }
  return (cell.payload.contains("parameter_space") && cell.payload["parameter_space"].is_object()) ||
         (cell.payload.contains("feature_pipeline") && cell.payload["feature_pipeline"].is_object()) ||
         (cell.payload.contains("dynamics_range") && cell.payload["dynamics_range"].is_object()) ||
         (cell.payload.contains("fit_warm_start") && cell.payload["fit_warm_start"].is_object());
}

bool cell_has_any_output(const SessionCell& cell) {
  return !cell.output_gids.empty() || cell_has_json_spec_output(cell);
}

bool cell_outputs_match_filter(const SessionCell& cell, const std::string& filter) {
  const auto tys = effective_cell_output_types(cell);
  for (const auto& ty : tys) {
    if (datatype_matches_filter(ty, filter)) return true;
  }
  if (is_json_spec_artifact_type(filter) && cell_has_json_spec_output(cell, filter)) {
    return true;
  }
  return false;
}

std::optional<nlohmann::json> extract_json_spec_from_cell(const SessionCell& cell,
                                                          const std::string& filter) {
  if (!is_json_spec_artifact_type(filter) || !cell.payload.is_object()) return std::nullopt;
  const std::string key = json_spec_payload_key(filter);
  if (!key.empty() && cell.payload.contains(key) && cell.payload[key].is_object()) {
    return cell.payload[key];
  }
  return std::nullopt;
}

std::string extract_matching_gid_from_cell(const SessionCell& cell, const std::string& filter) {
  const size_t n = cell.output_gids.size();
  // Prefer newest matching output (e.g. COHORT_MEAN stored last by analyze.batch_cohort)
  for (size_t i = n; i > 0; --i) {
    const size_t idx = i - 1;
    const std::string ty = (idx < cell.output_types.size()) ? cell.output_types[idx] : "";
    if (filter.empty() || datatype_matches_filter(ty, filter)) {
      return cell.output_gids[idx];
    }
  }
  // Fallback to payload keys if output_gids wasn't populated
  if (cell.payload.is_object()) {
    if (datatype_matches_filter("MosaicNetwork", filter) && cell.payload.contains("mosaic_gid") &&
        cell.payload["mosaic_gid"].is_string()) {
      return cell.payload["mosaic_gid"].get<std::string>();
    }
    if (datatype_matches_filter("Connectivity", filter) && cell.payload.contains("conn_gid") &&
        cell.payload["conn_gid"].is_string()) {
      return cell.payload["conn_gid"].get<std::string>();
    }
    if (datatype_matches_filter("TimeSeries", filter) && cell.payload.contains("ts_gid") &&
        cell.payload["ts_gid"].is_string()) {
      return cell.payload["ts_gid"].get<std::string>();
    }
    if (datatype_matches_filter("MatrixAnalysis", filter)) {
      if (cell.payload.contains("cohort_mean_gid") && cell.payload["cohort_mean_gid"].is_string()) {
        return cell.payload["cohort_mean_gid"].get<std::string>();
      }
      if (cell.payload.contains("analysis_gid") && cell.payload["analysis_gid"].is_string()) {
        return cell.payload["analysis_gid"].get<std::string>();
      }
    }
  }
  return {};
}

tvb_gui::app::JobKind job_kind_for_tool(const std::string& tool_id) {
  if (tool_id == "sim.run_mosaic") return tvb_gui::app::JobKind::SingleSimulation;
  if (tool_id == "explore.run_sweep" || tool_id == "fit.score_sweep") return tvb_gui::app::JobKind::ParameterSweep;
  if (tool_id == "sbi.sample_bank") return tvb_gui::app::JobKind::MonteCarloBank;
  if (tool_id == "sbi.train_posterior") return tvb_gui::app::JobKind::CdeTraining;
  if (tool_id == "sbi.calibrate_posterior") return tvb_gui::app::JobKind::Calibration;
  if (tool_id == "sbi.infer_observation") return tvb_gui::app::JobKind::Inference;
  if (tool_id == "data.download_starter_pack") return tvb_gui::app::JobKind::Download;
  if (tool_id == "data.generate_cohort" || tool_id == "analyze.batch_cohort" ||
      tool_id == "sbi.batch_cohort_infer") {
    return tvb_gui::app::JobKind::CohortBatch;
  }
  return tvb_gui::app::JobKind::Analyzer;
}

}  // namespace

const char* cell_state_name(CellState s) {
  switch (s) {
    case CellState::Pending: return "pending";
    case CellState::Clean: return "clean";
    case CellState::Stale: return "stale";
    case CellState::Queued: return "queued";
    case CellState::Running: return "running";
    case CellState::Error: return "error";
  }
  return "pending";
}

CellState cell_state_from_name(const std::string& name) {
  if (name == "clean") return CellState::Clean;
  if (name == "stale") return CellState::Stale;
  if (name == "queued") return CellState::Queued;
  if (name == "running") return CellState::Running;
  if (name == "error") return CellState::Error;
  return CellState::Pending;
}

struct SessionDAG::AsyncSharedState {
  struct Completion {
    std::string cell_id;
    uint64_t token = 0;
    ToolResult result;
    bool cancelled = false;
    bool cascade_downstream = true;
  };
  std::mutex mtx;
  std::string running_cell_id;
  uint64_t running_token = 0;
  std::vector<Completion> completions;
};

SessionDAG::SessionDAG() : async_state_(std::make_shared<AsyncSharedState>()) {
  new_session("Untitled Session");
}

SessionDAG::~SessionDAG() = default;

void SessionDAG::bind(WorkbenchSession* wb,
                      tvb_gui::dao::ProjectDao* dao,
                      int64_t project_id,
                      tvb_gui::app::JobManager* jobs) {
  wb_ = wb;
  dao_ = dao;
  project_id_ = project_id;
  jobs_ = jobs;
}

void SessionDAG::new_session(const std::string& title) {
  session_id_ = generate_hex8_id();
  title_ = title.empty() ? "Untitled Session" : title;
  active_branch_id_ = "main";
  next_seq_ = 1;
  next_branch_seq_ = 2;
  draining_stale_pipeline_ = false;
  branches_.clear();
  cells_.clear();
  branches_.push_back(SessionBranch{"main", "main", "", ""});
  if (async_state_) {
    std::lock_guard<std::mutex> lk(async_state_->mtx);
    async_state_->running_cell_id.clear();
    async_state_->running_token = 0;
    async_state_->completions.clear();
  }
}

const SessionCell* SessionDAG::find_cell(const std::string& id) const {
  for (const auto& c : cells_) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

SessionCell* SessionDAG::find_cell_mut(const std::string& id) {
  for (auto& c : cells_) {
    if (c.id == id) return &c;
  }
  return nullptr;
}

std::vector<const SessionCell*> SessionDAG::branch_cells(const std::string& branch_id) const {
  std::vector<const SessionCell*> out;
  std::unordered_set<std::string> visited;

  std::function<void(const std::string&, const std::string&)> collect =
      [&](const std::string& bid, const std::string& stop_after_id) {
        if (bid.empty() || !visited.insert(bid).second) return;
        const SessionBranch* br = nullptr;
        for (const auto& b : branches_) {
          if (b.id == bid) {
            br = &b;
            break;
          }
        }
        if (!br) return;
        if (!br->forked_from_branch.empty() && !br->forked_after_cell_id.empty()) {
          collect(br->forked_from_branch, br->forked_after_cell_id);
        }
        // Check if stop_after_id was already reached in the parent prefix
        if (!stop_after_id.empty()) {
          for (const auto* existing : out) {
            if (existing->id == stop_after_id) return;
          }
        }
        for (const auto& c : cells_) {
          if (c.branch_id != bid) continue;
          out.push_back(&c);
          if (!stop_after_id.empty() && c.id == stop_after_id) return;
        }
      };

  collect(branch_id, "");
  return out;
}

std::vector<const SessionCell*> SessionDAG::active_branch_cells() const {
  return branch_cells(active_branch_id_);
}

std::vector<std::string> SessionDAG::branch_cell_ids(const std::string& branch_id) const {
  const auto ptrs = branch_cells(branch_id);
  std::vector<std::string> ids;
  ids.reserve(ptrs.size());
  for (const auto* p : ptrs) ids.push_back(p->id);
  return ids;
}

bool SessionDAG::should_auto_rerun(const SessionCell& cell) const {
  if (!policy_.enabled) return false;
  if (policy_.always_rerun_all) return true;
  if (cell.has_run_once) return cell.last_elapsed_ms < policy_.threshold_ms;
  if (wb_) {
    if (const ToolSpec* spec = wb_->find_tool(cell.tool_id)) {
      return spec->exec_mode == ToolExecMode::Interactive;
    }
  }
  return false;
}

void SessionDAG::auto_wire_cell(SessionCell& cell,
                                const std::vector<const SessionCell*>& preceding_cells,
                                const nlohmann::json& param_overrides) {
  if (!wb_) return;
  const ToolSpec* spec = wb_->find_tool(cell.tool_id);
  if (!spec) return;

  // Group DatatypeRef params by datatype_filter so multi-input tools like compare.diff
  // bind distinct upstream sources instead of duplicating the same source on both ports.
  std::map<std::string, std::vector<const ToolParamSpec*>> ports_by_filter;
  for (const auto& p : spec->params) {
    if (p.kind != ParamKind::DatatypeRef) continue;

    // Respect explicit override if caller supplied one (string GID/cell ref OR inline JSON object)
    if (param_overrides.is_object() && param_overrides.contains(p.name)) {
      if (param_overrides[p.name].is_object()) {
        continue;
      }
      if (param_overrides[p.name].is_string()) {
        const std::string ov = param_overrides[p.name].get<std::string>();
        if (!ov.empty()) {
          if (ov.rfind("cell:", 0) == 0 || ov.rfind("gid:", 0) == 0) {
            cell.input_bindings[p.name] = ov;
          } else {
            cell.input_bindings[p.name] = "gid:" + ov;
          }
          continue;
        }
      }
    }
    if (cell.tool_id == "sbi.infer_observation" && p.name == "obs_ts_gid" &&
        param_overrides.is_object() &&
        (param_overrides.contains("obs_row") ||
         (param_overrides.contains("obs_ts_gid") &&
          param_overrides["obs_ts_gid"].is_string() &&
          param_overrides["obs_ts_gid"].get<std::string>().empty()))) {
      continue;
    }
    ports_by_filter[p.datatype_filter].push_back(&p);
  }

  bool has_preceding_conn_without_mosaic = false;
  if (cell.tool_id == "mosaic.configure") {
    for (auto it = preceding_cells.rbegin(); it != preceding_cells.rend(); ++it) {
      if (cell_outputs_match_filter(**it, "MosaicNetwork")) break;
      if (cell_outputs_match_filter(**it, "Connectivity")) {
        has_preceding_conn_without_mosaic = true;
        break;
      }
    }
  }

  for (const auto& [filter, ports] : ports_by_filter) {
    // Collect candidate sources newest-first: preceding cells on active branch, then DAO records
    std::vector<std::string> candidates;
    std::set<std::string> seen_gids;
    for (auto it = preceding_cells.rbegin(); it != preceding_cells.rend(); ++it) {
      const SessionCell* src = *it;
      if (cell_outputs_match_filter(*src, filter)) {
        candidates.push_back("cell:" + src->id);
        const std::string g = extract_matching_gid_from_cell(*src, filter);
        if (!g.empty()) seen_gids.insert(g);
      }
    }
    // For optional mosaic_gid on dyn.* tools and mosaic.add_subnetwork, only auto-wire
    // from preceding cells in the current branch so starting fresh doesn't accidentally
    // inherit an unrelated historical MosaicNetwork from SQLite DAO.
    const bool allow_dao_fallback =
        !is_json_spec_artifact_type(filter) &&
        !(filter == "MosaicNetwork" &&
          (cell.tool_id.rfind("dyn.", 0) == 0 || cell.tool_id == "mosaic.add_subnetwork" ||
           (cell.tool_id == "mosaic.configure" && has_preceding_conn_without_mosaic))) &&
        !(cell.tool_id == "sbi.infer_observation" && filter == "TimeSeries");
    if (dao_ && project_id_ > 0 && allow_dao_fallback) {
      const auto recs = dao_->list_datatypes(project_id_);
      for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
        if (!datatype_matches_filter(it->type, filter)) continue;
        if (seen_gids.insert(it->gid).second) {
          candidates.push_back("gid:" + it->gid);
        }
      }
    }

    if (candidates.empty()) continue;

    if (ports.size() == 1u) {
      cell.input_bindings[ports[0]->name] = candidates[0];
    } else if (cell.tool_id == "compare.overlay" && ports.size() >= 2u &&
               ports[0]->name == "item_a_gid" && ports[1]->name == "item_b_gid") {
      auto candidate_family = [&](const std::string& cand) -> std::string {
        auto type_family = [](const std::string& ty) -> std::string {
          if (datatype_matches_filter(ty, "PosteriorResult")) return "PosteriorResult";
          if (datatype_matches_filter(ty, "MatrixAnalysis")) return "MatrixAnalysis";
          if (datatype_matches_filter(ty, "TimeSeries")) return "TimeSeries";
          return "";
        };
        if (cand.rfind("cell:", 0) == 0) {
          if (const SessionCell* sc = find_cell(cand.substr(5))) {
            for (const auto& ty : effective_cell_output_types(*sc)) {
              const std::string fam = type_family(ty);
              if (!fam.empty()) return fam;
            }
          }
        } else if (cand.rfind("gid:", 0) == 0 && dao_ && project_id_ > 0) {
          const std::string gid = cand.substr(4);
          for (const auto& r : dao_->list_datatypes(project_id_)) {
            if (r.gid == gid) return type_family(r.type);
          }
        }
        return "";
      };
      const std::string fam_b = candidate_family(candidates[0]);
      cell.input_bindings[ports[1]->name] = candidates[0];
      std::string pick_a;
      for (size_t i = 1; i < candidates.size(); ++i) {
        if (!fam_b.empty() && candidate_family(candidates[i]) == fam_b) {
          pick_a = candidates[i];
          break;
        }
      }
      if (!pick_a.empty()) {
        cell.input_bindings[ports[0]->name] = pick_a;
      }
    } else if (ports.size() == 2u && candidates.size() >= 2u &&
               ports[0]->name == "analysis_a_gid" && ports[1]->name == "analysis_b_gid") {
      // For B - A diff: A = older/baseline, B = newer/target
      cell.input_bindings[ports[0]->name] = candidates[1];
      cell.input_bindings[ports[1]->name] = candidates[0];
    } else {
      for (size_t i = 0; i < ports.size(); ++i) {
        if (i < candidates.size()) {
          cell.input_bindings[ports[i]->name] = candidates[i];
        } else {
          cell.input_bindings[ports[i]->name] = candidates[0];
        }
      }
    }
  }
}

bool SessionDAG::upstream_bindings_ready(const SessionCell& cell) const {
  for (const auto& [port, target] : cell.input_bindings) {
    (void)port;
    if (target.rfind("cell:", 0) == 0) {
      const SessionCell* src = find_cell(target.substr(5));
      if (!src) continue;
      if (src->state == CellState::Pending || src->state == CellState::Stale ||
          src->state == CellState::Queued || src->state == CellState::Running ||
          src->state == CellState::Error) {
        return false;
      }
      if (!src->has_run_once && !cell_has_any_output(*src)) {
        return false;
      }
    }
  }
  return true;
}

std::string SessionDAG::add_cell(const std::string& tool_id,
                                 const nlohmann::json& param_overrides,
                                 const std::string& after_cell_id,
                                 bool auto_run) {
  const ToolSpec* spec = wb_ ? wb_->find_tool(tool_id) : nullptr;

  SessionCell cell;
  cell.seq_num = next_seq_++;
  cell.id = format_cell_id(cell.seq_num);
  cell.branch_id = active_branch_id_;
  cell.tool_id = tool_id;
  cell.title = spec ? spec->title : tool_id;
  cell.state = CellState::Pending;

  // Populate defaults from ToolSpec
  if (spec) {
    for (const auto& p : spec->params) {
      if (!p.default_value.is_null()) {
        cell.params[p.name] = p.default_value;
      }
    }
  }
  // Apply caller overrides
  if (param_overrides.is_object()) {
    for (auto it = param_overrides.begin(); it != param_overrides.end(); ++it) {
      cell.params[it.key()] = it.value();
    }
  }

  // Determine preceding cells on active branch for auto-wiring
  const auto cur_branch = active_branch_cells();
  std::vector<const SessionCell*> preceding;
  if (after_cell_id.empty()) {
    preceding = cur_branch;
  } else {
    for (const auto* c : cur_branch) {
      preceding.push_back(c);
      if (c->id == after_cell_id) break;
    }
  }

  auto_wire_cell(cell, preceding, param_overrides);

  // Insert into cells_ (right after after_cell_id if it belongs to active_branch_id_, else append)
  const std::string new_id = cell.id;
  bool inserted = false;
  if (!after_cell_id.empty()) {
    for (auto it = cells_.begin(); it != cells_.end(); ++it) {
      if (it->id == after_cell_id && it->branch_id == active_branch_id_) {
        cells_.insert(it + 1, std::move(cell));
        inserted = true;
        break;
      }
    }
  }
  if (!inserted) {
    cells_.push_back(std::move(cell));
  }

  if (auto_run) {
    if (SessionCell* added = find_cell_mut(new_id)) {
      if (should_auto_rerun(*added)) {
        if (upstream_bindings_ready(*added)) {
          run_cell(new_id, /*cascade_downstream=*/false, /*force_sync=*/false);
          return new_id;
        }
        bool has_inflight_upstream = false;
        bool has_unready_upstream = false;
        for (const auto& [port, target] : added->input_bindings) {
          (void)port;
          if (target.rfind("cell:", 0) == 0) {
            if (const SessionCell* src = find_cell(target.substr(5))) {
              if (src->state == CellState::Queued || src->state == CellState::Running ||
                  src->auto_run_when_ready) {
                has_inflight_upstream = true;
              } else if ((src->state == CellState::Pending || src->state == CellState::Stale ||
                          src->state == CellState::Error) &&
                         !cell_has_any_output(*src)) {
                has_unready_upstream = true;
              }
            }
          }
        }
        if (has_inflight_upstream && !has_unready_upstream) {
          added->auto_run_when_ready = true;
          append_cell_log(*added, "Waiting for upstream cell(s) to finish before running");
        }
      }
    }
  }

  maybe_auto_save();
  return new_id;
}

std::vector<std::string> SessionDAG::add_workflow(const std::string& workflow_id,
                                                  const std::string& after_cell_id,
                                                  bool auto_run) {
  std::vector<std::string> created;
  if (!wb_) return created;
  const WorkflowSpec* wf = wb_->find_workflow(workflow_id);
  if (!wf) return created;

  std::string prev = after_cell_id;
  for (const auto& step : wf->steps) {
    // Always defer execution until the full workflow chain is wired so Queued
    // steps and their downstream dependents auto-chain end-to-end.
    const std::string cid = add_cell(step.tool_id, step.default_params, prev, /*auto_run=*/false);
    if (SessionCell* c = find_cell_mut(cid)) {
      if (!step.label.empty()) c->title = step.label;
    }
    created.push_back(cid);
    prev = cid;
  }
  if (auto_run) {
    for (const auto& cid : created) {
      SessionCell* c = find_cell_mut(cid);
      if (!c) continue;
      if (upstream_bindings_ready(*c)) {
        run_cell(cid, /*cascade_downstream=*/false, /*force_sync=*/false);
      } else {
        c->auto_run_when_ready = true;
        append_cell_log(*c, "Queued in workflow pipeline (waiting for upstream step)");
      }
    }
  }
  maybe_auto_save();
  return created;
}

bool SessionDAG::would_create_cycle(const std::string& cell_id,
                                    const std::string& target_cell_id) const {
  if (cell_id.empty() || target_cell_id.empty()) return false;
  if (cell_id == target_cell_id) return true;

  std::unordered_set<std::string> visited;
  std::vector<std::string> stack;
  stack.push_back(target_cell_id);
  while (!stack.empty()) {
    const std::string cur_id = stack.back();
    stack.pop_back();
    if (!visited.insert(cur_id).second) continue;
    const SessionCell* cur = find_cell(cur_id);
    if (!cur) continue;
    for (const auto& [port, tgt] : cur->input_bindings) {
      (void)port;
      if (tgt.rfind("cell:", 0) == 0) {
        const std::string up = tgt.substr(5);
        if (up == cell_id) return true;
        if (!visited.count(up)) stack.push_back(up);
      }
    }
  }
  return false;
}

bool SessionDAG::remove_cell(const std::string& cell_id) {
  auto it = std::find_if(cells_.begin(), cells_.end(), [&](const SessionCell& c) {
    return c.id == cell_id && c.branch_id == active_branch_id_;
  });
  if (it == cells_.end()) return false;

  // Re-anchor any branch forked immediately after the removed cell to its predecessor
  for (auto& br : branches_) {
    if (br.forked_after_cell_id == cell_id) {
      const auto parent_cells = branch_cells(br.forked_from_branch);
      std::string new_anchor;
      for (size_t i = 0; i < parent_cells.size(); ++i) {
        if (parent_cells[i]->id == cell_id) {
          if (i > 0) new_anchor = parent_cells[i - 1]->id;
          break;
        }
      }
      br.forked_after_cell_id = std::move(new_anchor);
    }
  }

  // Mark ALL downstream dependents across all branches stale
  const auto deps = all_downstream_dependents(cell_id);
  for (const auto& dep_id : deps) {
    if (SessionCell* dc = find_cell_mut(dep_id)) {
      dc->state = CellState::Stale;
      dc->auto_run_when_ready = false;
      append_cell_log(*dc, "Marked STALE (upstream " + cell_id + " removed)");
    }
  }

  // Clear references to removed cell from both input_bindings and params across ALL branches
  const std::string target_ref = "cell:" + cell_id;
  for (auto& c : cells_) {
    if (c.id == cell_id) continue;
    for (auto bit = c.input_bindings.begin(); bit != c.input_bindings.end();) {
      if (bit->second == target_ref) bit = c.input_bindings.erase(bit);
      else ++bit;
    }
    if (c.params.is_object()) {
      std::vector<std::string> to_erase;
      for (auto pit = c.params.begin(); pit != c.params.end(); ++pit) {
        if (pit.value().is_string() && pit.value().get<std::string>() == target_ref) {
          to_erase.push_back(pit.key());
        }
      }
      for (const auto& k : to_erase) c.params.erase(k);
    }
  }

  cells_.erase(it);
  maybe_auto_save();
  return true;
}

std::vector<std::string> SessionDAG::all_downstream_dependents(const std::string& root_cell_id) const {
  std::vector<std::string> deps;
  std::unordered_set<std::string> affected;
  affected.insert(root_cell_id);

  std::vector<std::string> frontier;
  frontier.push_back(root_cell_id);
  size_t head = 0;
  while (head < frontier.size()) {
    const std::string cur = frontier[head++];
    const std::string ref = "cell:" + cur;
    for (const auto& c : cells_) {
      if (affected.count(c.id) > 0u) continue;
      bool depends = false;
      for (const auto& [port, target] : c.input_bindings) {
        (void)port;
        if (target == ref) {
          depends = true;
          break;
        }
      }
      if (depends) {
        affected.insert(c.id);
        deps.push_back(c.id);
        frontier.push_back(c.id);
      }
    }
  }
  return deps;
}

std::vector<std::string> SessionDAG::downstream_dependents(const std::string& root_cell_id) const {
  const auto ordered = active_branch_cells();
  std::vector<std::string> deps;
  std::unordered_set<std::string> affected;
  affected.insert(root_cell_id);

  bool passed_root = false;
  for (const auto* c : ordered) {
    if (c->id == root_cell_id) {
      passed_root = true;
      continue;
    }
    if (!passed_root) continue;

    bool depends = false;
    for (const auto& [port, target] : c->input_bindings) {
      (void)port;
      if (target.rfind("cell:", 0) == 0) {
        const std::string src_id = target.substr(5);
        if (affected.count(src_id) > 0u) {
          depends = true;
          break;
        }
      }
    }
    if (depends) {
      affected.insert(c->id);
      deps.push_back(c->id);
    }
  }
  return deps;
}

void SessionDAG::mark_downstream_stale(const std::string& root_cell_id) {
  const auto deps = all_downstream_dependents(root_cell_id);
  for (const auto& id : deps) {
    if (SessionCell* c = find_cell_mut(id)) {
      if (c->state != CellState::Pending && c->state != CellState::Stale) {
        c->state = CellState::Stale;
        append_cell_log(*c, "Marked STALE (upstream " + root_cell_id + " changed)");
      }
    }
  }
}

void SessionDAG::set_cell_params(const std::string& cell_id,
                                 const nlohmann::json& patch) {
  if (!patch.is_object() || patch.empty()) return;
  SessionCell* cell = find_cell_mut(cell_id);
  if (!cell) return;
  const ToolSpec* spec = wb_ ? wb_->find_tool(cell->tool_id) : nullptr;

  auto is_datatype_ref = [&](const std::string& pname) -> bool {
    if (!spec) return false;
    for (const auto& p : spec->params) {
      if (p.name == pname && p.kind == ParamKind::DatatypeRef) return true;
    }
    return false;
  };

  // Validate no patch entry introduces a self-binding or DAG cycle before mutating
  for (auto it = patch.begin(); it != patch.end(); ++it) {
    if (is_datatype_ref(it.key()) && it.value().is_string()) {
      const std::string sv = it.value().get<std::string>();
      if (sv.rfind("cell:", 0) == 0 && would_create_cycle(cell_id, sv.substr(5))) {
        return;
      }
    }
  }

  for (auto it = patch.begin(); it != patch.end(); ++it) {
    const std::string& param_name = it.key();
    const nlohmann::json& value = it.value();
    if (is_datatype_ref(param_name) && value.is_string()) {
      const std::string sv = value.get<std::string>();
      if (sv.empty()) {
        cell->input_bindings.erase(param_name);
        cell->params.erase(param_name);
      } else {
        cell->params[param_name] = value;
        if (sv.rfind("cell:", 0) == 0 || sv.rfind("gid:", 0) == 0) {
          cell->input_bindings[param_name] = sv;
        } else {
          cell->input_bindings[param_name] = "gid:" + sv;
        }
      }
    } else {
      cell->params[param_name] = value;
    }
  }

  // Keep ParamKind::ModelParam values & continuation bounds synchronized across all UI surfaces
  // whenever "model" or a continuation parameter is edited on a dyn.* cell.
  if (spec && cell->params.is_object()) {
    auto find_catalog = [](const std::string& mname) -> const tvb_gui::ModelCatalogEntry* {
      for (const auto& entry : tvb_gui::builtin_model_catalog()) {
        if (entry.name == mname) return &entry;
      }
      return nullptr;
    };
    auto apply_param_bounds = [&](const std::string& pkey, const tvb_gui::ModelParamMeta& pm) {
      const double lo = (pm.hi > pm.lo) ? pm.lo : (pm.default_val - 2.0);
      const double hi = (pm.hi > pm.lo) ? pm.hi : (pm.default_val + 2.0);
      if (pkey == "param_name" && !patch.contains("p_min") && !patch.contains("p_max")) {
        cell->params["p_min"] = lo;
        cell->params["p_max"] = hi;
      } else if (pkey == "param1" && !patch.contains("p1_min") && !patch.contains("p1_max")) {
        cell->params["p1_min"] = lo;
        cell->params["p1_max"] = hi;
      } else if (pkey == "param2" && !patch.contains("p2_min") && !patch.contains("p2_max")) {
        cell->params["p2_min"] = lo;
        cell->params["p2_max"] = hi;
      }
    };

    if (patch.contains("model") && patch["model"].is_string()) {
      const std::string new_model = patch["model"].get<std::string>();
      if (cell->tool_id.rfind("dyn.", 0) == 0 && !new_model.empty()) {
        if (!patch.contains("inherit_mosaic")) {
          cell->params["inherit_mosaic"] = false;
        }
        if (!patch.contains("params")) {
          cell->params.erase("params");
        }
      }
      if (const auto* mentry = find_catalog(new_model); mentry && !mentry->params.empty()) {
        auto find_pm = [&](const std::string& nm) -> const tvb_gui::ModelParamMeta* {
          for (const auto& pm : mentry->params) {
            if (pm.name == nm) return &pm;
          }
          return nullptr;
        };
        auto pick_pm = [&](const std::string& avoid) -> const tvb_gui::ModelParamMeta* {
          for (const char* pref : {"I", "a", "G"}) {
            if (avoid != pref) {
              if (const auto* pm = find_pm(pref)) return pm;
            }
          }
          for (const auto& pm : mentry->params) {
            if (pm.name != avoid) return &pm;
          }
          return &mentry->params.front();
        };

        std::string chosen_p1;
        for (const auto& p : spec->params) {
          if (p.kind != ParamKind::ModelParam) continue;
          const std::string cur =
              (cell->params.contains(p.name) && cell->params[p.name].is_string())
                  ? cell->params[p.name].get<std::string>()
                  : "";
          if (!patch.contains(p.name)) {
            const bool invalid = !find_pm(cur) || (p.name == "param2" && cur == chosen_p1);
            if (invalid) {
              const auto* pm = pick_pm(p.name == "param2" ? chosen_p1 : "");
              if (pm) {
                cell->params[p.name] = pm->name;
                apply_param_bounds(p.name, *pm);
              }
            }
          }
          if (p.name == "param1" && cell->params.contains("param1") &&
              cell->params["param1"].is_string()) {
            chosen_p1 = cell->params["param1"].get<std::string>();
          }
        }
      }
    }

    // If caller changed a ModelParam directly without explicit bounds, update bounds to catalog range
    std::string active_model;
    if (cell->params.contains("inherit_mosaic") && cell->params["inherit_mosaic"].is_boolean() &&
        cell->params["inherit_mosaic"].get<bool>() && cell->payload.is_object() &&
        cell->payload.contains("model") && cell->payload["model"].is_string()) {
      active_model = cell->payload["model"].get<std::string>();
    }
    if (active_model.empty() && cell->params.contains("model") && cell->params["model"].is_string()) {
      active_model = cell->params["model"].get<std::string>();
    }
    if (const auto* mentry = find_catalog(active_model)) {
      for (const auto& p : spec->params) {
        if (p.kind != ParamKind::ModelParam || !patch.contains(p.name) ||
            !patch[p.name].is_string()) {
          continue;
        }
        const std::string nm = patch[p.name].get<std::string>();
        for (const auto& pm : mentry->params) {
          if (pm.name == nm) {
            apply_param_bounds(p.name, pm);
            break;
          }
        }
      }
    }
  }

  cell->state = CellState::Stale;
  mark_downstream_stale(cell_id);

  if (should_auto_rerun(*cell) && upstream_bindings_ready(*cell)) {
    run_cell(cell_id, /*cascade_downstream=*/true, /*force_sync=*/false);
  } else {
    maybe_auto_save();
  }
}

void SessionDAG::set_cell_param(const std::string& cell_id,
                                const std::string& param_name,
                                const nlohmann::json& value) {
  nlohmann::json patch = nlohmann::json::object();
  patch[param_name] = value;
  set_cell_params(cell_id, patch);
}

void SessionDAG::set_cell_binding(const std::string& cell_id,
                                  const std::string& port_name,
                                  const std::string& target) {
  SessionCell* cell = find_cell_mut(cell_id);
  if (!cell) return;
  if (target.empty()) {
    cell->input_bindings.erase(port_name);
    if (cell->params.is_object()) cell->params.erase(port_name);
  } else {
    if (target.rfind("cell:", 0) == 0 && would_create_cycle(cell_id, target.substr(5))) {
      return;
    }
    cell->input_bindings[port_name] = target;
  }
  cell->state = CellState::Stale;
  mark_downstream_stale(cell_id);

  if (should_auto_rerun(*cell) && upstream_bindings_ready(*cell)) {
    run_cell(cell_id, /*cascade_downstream=*/true, /*force_sync=*/false);
  } else {
    maybe_auto_save();
  }
}

std::vector<std::string> SessionDAG::compatible_sources_for_port(
    const std::string& cell_id,
    const std::string& port_name) const {
  std::vector<std::string> out;
  const SessionCell* cell = find_cell(cell_id);
  if (!cell || !wb_) return out;
  const ToolSpec* spec = wb_->find_tool(cell->tool_id);
  if (!spec) return out;

  std::string filter;
  bool found_port = false;
  for (const auto& p : spec->params) {
    if (p.name == port_name && p.kind == ParamKind::DatatypeRef) {
      filter = p.datatype_filter;
      found_port = true;
      break;
    }
  }
  if (!found_port) return out;

  std::set<std::string> seen_targets;
  std::set<std::string> seen_gids;

  // 1. Upstream cells on active branch (newest first)
  const auto active = active_branch_cells();
  std::vector<const SessionCell*> upstream;
  for (const auto* c : active) {
    if (c->id == cell_id) break;
    upstream.push_back(c);
  }
  for (auto it = upstream.rbegin(); it != upstream.rend(); ++it) {
    if (cell_outputs_match_filter(**it, filter)) {
      const std::string tgt = "cell:" + (*it)->id;
      if (seen_targets.insert(tgt).second) out.push_back(tgt);
      const std::string g = extract_matching_gid_from_cell(**it, filter);
      if (!g.empty()) seen_gids.insert(g);
    }
  }

  // 2. Cells on other branches that have already produced matching outputs
  for (auto it = cells_.rbegin(); it != cells_.rend(); ++it) {
    if (it->id == cell_id) continue;
    if (!cell_has_any_output(*it)) continue;
    if (cell_outputs_match_filter(*it, filter)) {
      const std::string tgt = "cell:" + it->id;
      if (seen_targets.insert(tgt).second) out.push_back(tgt);
      const std::string g = extract_matching_gid_from_cell(*it, filter);
      if (!g.empty()) seen_gids.insert(g);
    }
  }

  // 3. Matching DAO items (newest first — including saved cross-session DynamicalRegime presets!)
  const bool allow_dao_sources =
      !is_json_spec_artifact_type(filter) || filter == "DynamicsRange" || filter == "DynamicalRegime";
  if (dao_ && project_id_ > 0 && allow_dao_sources) {
    const auto recs = dao_->list_datatypes(project_id_);
    for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
      if (!datatype_matches_filter(it->type, filter)) continue;
      if (seen_gids.insert(it->gid).second) {
        const std::string tgt = "gid:" + it->gid;
        if (seen_targets.insert(tgt).second) out.push_back(tgt);
      }
    }
  }

  return out;
}

nlohmann::json SessionDAG::resolve_effective_params(const SessionCell& cell, std::string* err) const {
  nlohmann::json eff = cell.params.is_object() ? cell.params : nlohmann::json::object();
  const ToolSpec* spec = wb_ ? wb_->find_tool(cell.tool_id) : nullptr;

  auto find_filter = [&](const std::string& port) -> std::string {
    if (!spec) return {};
    for (const auto& p : spec->params) {
      if (p.name == port) return p.datatype_filter;
    }
    return {};
  };

  for (const auto& [port, target] : cell.input_bindings) {
    const std::string filt = find_filter(port);
    if (target.rfind("gid:", 0) == 0) {
      const std::string gid = target.substr(4);
      if (is_json_spec_artifact_type(filt)) {
        if (!dao_) {
          if (err && err->empty()) {
            *err = "Cannot resolve " + filt + " artifact '" + gid + "' (ProjectDao not bound)";
          }
          eff.erase(port);
          continue;
        }
        auto rec = dao_->find_record(gid);
        std::string load_err;
        auto txt = dao_->load_json_artifact(gid, &load_err);
        if (!txt) {
          if (err && err->empty()) {
            *err = "Bound " + filt + " artifact '" + gid + "' not found in ProjectDao";
          }
          eff.erase(port);
          continue;
        }
        nlohmann::json parsed = nlohmann::json::parse(*txt, nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
          if (err && err->empty()) {
            *err = "Bound " + filt + " artifact '" + gid + "' contains invalid JSON";
          }
          eff.erase(port);
          continue;
        }
        if (rec && !rec->title.empty() &&
            (rec->type == "DynamicalRegime" || filt == "DynamicalRegime" || filt == "DynamicsRange")) {
          if (!parsed.contains("label") || !parsed["label"].is_string() ||
              parsed["label"].get<std::string>() != rec->title) {
            parsed["label"] = rec->title;
          }
        }
        eff[port] = std::move(parsed);
      } else {
        eff[port] = gid;
      }
    } else if (target.rfind("cell:", 0) == 0) {
      bool resolved = false;
      const SessionCell* src = find_cell(target.substr(5));
      if (src) {
        if (is_json_spec_artifact_type(filt)) {
          if (auto spec_obj = extract_json_spec_from_cell(*src, filt)) {
            eff[port] = *spec_obj;
            resolved = true;
          }
        } else {
          const std::string g = extract_matching_gid_from_cell(*src, filt);
          if (!g.empty()) {
            eff[port] = g;
            resolved = true;
          }
        }
      }
      if (!resolved) {
        eff.erase(port);
      }
    }
  }

  // Strip any leftover unresolved "cell:..." strings from eff
  if (eff.is_object()) {
    std::vector<std::string> stale_keys;
    for (auto it = eff.begin(); it != eff.end(); ++it) {
      if (it.value().is_string() && it.value().get<std::string>().rfind("cell:", 0) == 0) {
        stale_keys.push_back(it.key());
      }
    }
    for (const auto& k : stale_keys) eff.erase(k);
  }
  return eff;
}

void SessionDAG::apply_tool_result(SessionCell& cell, const ToolResult& res, bool cancelled) {
  cell.last_elapsed_ms = res.elapsed_ms;
  char tbuf[32];
  if (res.elapsed_ms >= 1000.0) {
    std::snprintf(tbuf, sizeof(tbuf), "%.2fs", res.elapsed_ms / 1000.0);
  } else {
    std::snprintf(tbuf, sizeof(tbuf), "%.1fms", res.elapsed_ms);
  }

  cell.auto_run_when_ready = false;
  if (cancelled) {
    cell.state = CellState::Stale;
    cell.error = "Cancelled";
    append_cell_log(cell, std::string("CANCELLED after ") + tbuf);
    return;
  }
  if (res.ok) {
    cell.state = CellState::Clean;
    cell.has_run_once = true;
    cell.summary = res.summary;
    cell.error.clear();
    cell.output_gids = res.created_gids;
    cell.output_types = res.created_types;
    cell.payload = res.payload;
    cell.scenes = res.scenes;
    if (dao_ && !session_id_.empty()) {
      for (const auto& g : res.created_gids) {
        dao_->tag_datatype_origin_session(g, session_id_);
      }
    }
    if (cell.active_scene_idx < 0 ||
        cell.active_scene_idx >= static_cast<int>(cell.scenes.size())) {
      cell.active_scene_idx = 0;
    }
    append_cell_log(cell, std::string("OK (") + tbuf + "): " +
                              (res.summary.empty() ? cell.tool_id : res.summary));
    if (!res.created_gids.empty() || !res.scenes.empty()) {
      append_cell_log(cell, "Outputs: " + std::to_string(res.created_gids.size()) +
                                " datatype(s), " + std::to_string(res.scenes.size()) + " plot(s)");
    }
  } else {
    cell.state = CellState::Error;
    cell.error = res.error.empty() ? "Tool execution failed" : res.error;
    append_cell_log(cell, std::string("ERROR (") + tbuf + "): " + cell.error);
  }
}

void SessionDAG::cascade_after_success(const std::string& finished_cell_id, bool force_sync) {
  // Propagate staleness across ALL branches first
  mark_downstream_stale(finished_cell_id);

  // Restrict auto-rerun cascade to active branch in topological order
  const auto deps = downstream_dependents(finished_cell_id);
  if (deps.empty()) return;

  for (const auto& dep_id : deps) {
    if (SessionCell* dc = find_cell_mut(dep_id)) {
      dc->state = CellState::Stale;
    }
  }

  // Track which cells could NOT auto-rerun or are waiting asynchronously, so we don't run
  // anything further downstream of a blocked/stale cell.
  std::unordered_set<std::string> blocked;
  for (const auto& dep_id : deps) {
    SessionCell* dc = find_cell_mut(dep_id);
    if (!dc) continue;

    bool upstream_blocked = false;
    for (const auto& [port, target] : dc->input_bindings) {
      (void)port;
      if (target.rfind("cell:", 0) == 0 && blocked.count(target.substr(5)) > 0u) {
        upstream_blocked = true;
        break;
      }
    }
    if (upstream_blocked || !should_auto_rerun(*dc) || !upstream_bindings_ready(*dc)) {
      blocked.insert(dep_id);
      continue;
    }

    const ToolSpec* dspec = wb_ ? wb_->find_tool(dc->tool_id) : nullptr;
    const bool will_run_sync =
        force_sync || !jobs_ ||
        (dspec && dspec->exec_mode == ToolExecMode::Interactive &&
         (!dc->has_run_once || dc->last_elapsed_ms < 250.0));

    // Only suppress nested cascade for sync runs; async runs must cascade upon completion
    run_cell(dep_id, /*cascade_downstream=*/!will_run_sync, force_sync);
    SessionCell* after = find_cell_mut(dep_id);
    if (!after || after->state != CellState::Clean) {
      // Queued/Running asynchronously or Error: hold everything downstream of it
      blocked.insert(dep_id);
    }
  }
}

bool SessionDAG::run_cell(const std::string& cell_id,
                          bool cascade_downstream,
                          bool force_sync) {
  if (!wb_) return false;
  SessionCell* cell = find_cell_mut(cell_id);
  if (!cell) return false;

  if (!force_sync && (cell->state == CellState::Queued || cell->state == CellState::Running)) {
    return true;
  }

  if (!force_sync) {
    // Scan ALL upstream cell bindings before deciding to defer vs fail immediately.
    bool has_inflight_upstream = false;
    std::string first_inflight_id;
    const SessionCell* unready_src = nullptr;
    for (const auto& [port, target] : cell->input_bindings) {
      (void)port;
      if (target.rfind("cell:", 0) == 0) {
        const SessionCell* src = find_cell(target.substr(5));
        if (!src) continue;
        if (src->state == CellState::Queued || src->state == CellState::Running ||
            src->auto_run_when_ready) {
          has_inflight_upstream = true;
          if (first_inflight_id.empty()) first_inflight_id = src->id;
        } else if ((src->state == CellState::Pending || src->state == CellState::Stale ||
                    src->state == CellState::Error) &&
                   !cell_has_any_output(*src)) {
          if (!unready_src) unready_src = src;
        }
      }
    }
    if (unready_src) {
      cell->auto_run_when_ready = false;
      ToolResult err_res;
      err_res.ok = false;
      err_res.tool_id = cell->tool_id;
      err_res.error = "Upstream cell " + unready_src->id + " (" + unready_src->tool_id +
                      ") has not run yet — run " + unready_src->id + " first or use Run Stale";
      apply_tool_result(*cell, err_res, false);
      maybe_auto_save();
      return false;
    }
    if (has_inflight_upstream) {
      cell->auto_run_when_ready = true;
      cell->error.clear();
      append_cell_log(*cell, "Queued to run automatically after upstream " + first_inflight_id + " completes");
      maybe_auto_save();
      return true;
    }
  }

  cell->auto_run_when_ready = false;
  const ToolSpec* spec = wb_->find_tool(cell->tool_id);
  std::string resolve_err;
  const nlohmann::json eff_params = resolve_effective_params(*cell, &resolve_err);
  if (!resolve_err.empty()) {
    ToolResult err_res;
    err_res.ok = false;
    err_res.tool_id = cell->tool_id;
    err_res.error = resolve_err;
    apply_tool_result(*cell, err_res, false);
    maybe_auto_save();
    return false;
  }

  const bool run_sync =
      force_sync || !jobs_ ||
      (spec && spec->exec_mode == ToolExecMode::Interactive &&
       (!cell->has_run_once || cell->last_elapsed_ms < 250.0));

  if (run_sync) {
    cell->state = CellState::Running;
    cell->active_job_id = 0;
    append_cell_log(*cell, "Run " + cell->tool_id + " (sync)");
    ToolResult res = wb_->invoke_tool(cell->tool_id, eff_params, nullptr);
    apply_tool_result(*cell, res, false);
    if (res.ok) {
      if (cascade_downstream) {
        cascade_after_success(cell_id, force_sync);
      } else {
        mark_downstream_stale(cell_id);
      }
    }
    maybe_auto_save();
    return res.ok;
  }

  // Asynchronous submission via JobManager
  const uint64_t token = next_job_token_++;
  cell->state = CellState::Queued;
  cell->active_job_id = token;
  cell->error.clear();
  append_cell_log(*cell, "Queued " + cell->tool_id + " via JobManager");

  const std::string tool_id = cell->tool_id;
  const std::string job_title = cell->id + ": " + cell->title;
  const tvb_gui::app::JobKind jkind = job_kind_for_tool(tool_id);
  WorkbenchSession* wb_ptr = wb_;
  const int64_t proj_id = project_id_;
  auto shared = async_state_;

  const bool submitted = jobs_->launch_generic_task(
      jkind, job_title,
      [wb_ptr, shared, cell_id, tool_id, eff_params, token, cascade_downstream,
       job_title, jkind, proj_id](const std::atomic<bool>& cancel) {
        {
          std::lock_guard<std::mutex> lk(shared->mtx);
          shared->running_cell_id = cell_id;
          shared->running_token = token;
        }
        ToolResult r = wb_ptr->invoke_tool(tool_id, eff_params, &cancel);
        const bool was_cancelled = cancel.load(std::memory_order_relaxed);

        tvb_gui::app::JobCompletionEvent ev;
        ev.kind = jkind;
        ev.project_id = proj_id;
        ev.title = job_title;
        ev.success = r.ok && !was_cancelled;
        ev.cancelled = was_cancelled;
        ev.message = r.ok ? r.summary : r.error;
        ev.created_gids = r.created_gids;
        ev.created_types = r.created_types;

        {
          std::lock_guard<std::mutex> lk(shared->mtx);
          if (shared->running_token == token) {
            shared->running_cell_id.clear();
            shared->running_token = 0;
          }
          shared->completions.push_back(
              AsyncSharedState::Completion{cell_id, token, std::move(r), was_cancelled, cascade_downstream});
        }
        return ev;
      },
      1.0, job_title, project_id_);

  if (!submitted) {
    cell->state = CellState::Error;
    cell->active_job_id = 0;
    cell->error = "Failed to submit cell to JobManager";
    return false;
  }

  maybe_auto_save();
  return true;
}

size_t SessionDAG::run_stale_cells(bool force_sync) {
  const auto ids = branch_cell_ids(active_branch_id_);
  if (!force_sync) draining_stale_pipeline_ = true;
  size_t launched = 0;
  for (const auto& id : ids) {
    SessionCell* c = find_cell_mut(id);
    if (!c) continue;
    if (c->state != CellState::Pending && c->state != CellState::Stale) continue;
    if (!force_sync && !upstream_bindings_ready(*c)) continue;
    if (run_cell(id, /*cascade_downstream=*/!force_sync, force_sync)) {
      ++launched;
    }
  }
  if (stale_count() == 0u) draining_stale_pipeline_ = false;
  return launched;
}

bool SessionDAG::run_all_blocking() {
  const auto ids = branch_cell_ids(active_branch_id_);
  bool all_ok = true;
  for (const auto& id : ids) {
    const SessionCell* c = find_cell(id);
    if (!c) continue;
    // Preserve already-Clean ancestor cells owned by a parent branch so running a
    // forked branch does not needlessly invalidate sibling/parent branches.
    if (c->branch_id != active_branch_id_ && c->state == CellState::Clean) {
      continue;
    }
    if (!run_cell(id, /*cascade_downstream=*/false, /*force_sync=*/true)) {
      all_ok = false;
    }
  }
  return all_ok;
}

bool SessionDAG::poll_async_completions() {
  if (!async_state_) return false;
  bool any_changed = false;

  std::string running_id;
  uint64_t running_tok = 0;
  std::vector<AsyncSharedState::Completion> done;
  {
    std::lock_guard<std::mutex> lk(async_state_->mtx);
    running_id = async_state_->running_cell_id;
    running_tok = async_state_->running_token;
    done.swap(async_state_->completions);
  }

  if (!running_id.empty()) {
    if (SessionCell* rc = find_cell_mut(running_id)) {
      if (rc->active_job_id == running_tok && rc->state == CellState::Queued) {
        rc->state = CellState::Running;
        any_changed = true;
      }
    }
  }

  bool any_succeeded = false;
  for (auto& comp : done) {
    SessionCell* cell = find_cell_mut(comp.cell_id);
    if (!cell || cell->active_job_id != comp.token) continue;
    cell->active_job_id = 0;
    apply_tool_result(*cell, comp.result, comp.cancelled);
    any_changed = true;

    if (comp.result.ok && !comp.cancelled) {
      any_succeeded = true;
      if (comp.cascade_downstream) {
        cascade_after_success(comp.cell_id, /*force_sync=*/false);
      } else {
        mark_downstream_stale(comp.cell_id);
      }
    } else {
      draining_stale_pipeline_ = false;
      for (const auto& dep_id : all_downstream_dependents(comp.cell_id)) {
        if (SessionCell* dc = find_cell_mut(dep_id)) {
          dc->auto_run_when_ready = false;
        }
      }
    }
  }

  // Launch any downstream cells (across all branches) that were waiting on now-finished in-flight upstreams
  if (any_succeeded) {
    std::vector<std::string> all_ids;
    all_ids.reserve(cells_.size());
    for (const auto& c : cells_) all_ids.push_back(c.id);
    for (const auto& id : all_ids) {
      SessionCell* c = find_cell_mut(id);
      if (!c || !c->auto_run_when_ready) continue;
      if (c->state != CellState::Pending && c->state != CellState::Stale) continue;
      if (!upstream_bindings_ready(*c)) continue;
      c->auto_run_when_ready = false;
      if (!run_cell(id, /*cascade_downstream=*/true, /*force_sync=*/false)) {
        for (const auto& dep_id : all_downstream_dependents(id)) {
          if (SessionCell* dc = find_cell_mut(dep_id)) {
            dc->auto_run_when_ready = false;
          }
        }
      }
    }
  }

  // If the user explicitly pressed Run Stale, continue launching newly-unblocked stale cells!
  if (draining_stale_pipeline_ && any_changed) {
    const auto ids = branch_cell_ids(active_branch_id_);
    size_t launched = 0;
    for (const auto& id : ids) {
      SessionCell* c = find_cell_mut(id);
      if (!c) continue;
      if (c->state != CellState::Pending && c->state != CellState::Stale) continue;
      if (!upstream_bindings_ready(*c)) continue;
      if (run_cell(id, /*cascade_downstream=*/true, /*force_sync=*/false)) {
        ++launched;
      }
    }
    if (stale_count() == 0u || (launched == 0u && running_or_queued_count() == 0u)) {
      draining_stale_pipeline_ = false;
    }
  }

  if (any_changed) {
    maybe_auto_save();
  }
  return any_changed;
}

size_t SessionDAG::stale_count() const {
  size_t n = 0;
  for (const auto* c : active_branch_cells()) {
    if (c->state == CellState::Stale || c->state == CellState::Pending) ++n;
  }
  return n;
}

size_t SessionDAG::running_or_queued_count() const {
  size_t n = 0;
  for (const auto* c : active_branch_cells()) {
    if (c->state == CellState::Running || c->state == CellState::Queued) ++n;
  }
  return n;
}

std::string SessionDAG::fork_branch(const std::string& after_cell_id,
                                    const std::string& name) {
  const int bnum = next_branch_seq_++;
  SessionBranch br;
  br.id = "b" + std::to_string(bnum);
  br.name = name.empty() ? ("Branch " + std::to_string(bnum)) : name;
  br.forked_from_branch = active_branch_id_;
  br.forked_after_cell_id = after_cell_id;
  branches_.push_back(br);
  active_branch_id_ = br.id;
  maybe_auto_save();
  return br.id;
}

bool SessionDAG::switch_branch(const std::string& branch_id) {
  for (const auto& b : branches_) {
    if (b.id == branch_id) {
      active_branch_id_ = branch_id;
      maybe_auto_save();
      return true;
    }
  }
  return false;
}

void SessionDAG::set_title(const std::string& title) {
  title_ = title.empty() ? "Untitled Session" : title;
  maybe_auto_save();
}

bool SessionDAG::rename_branch(const std::string& branch_id, const std::string& new_name) {
  if (new_name.empty()) return false;
  for (auto& b : branches_) {
    if (b.id == branch_id) {
      b.name = new_name;
      maybe_auto_save();
      return true;
    }
  }
  return false;
}

std::vector<SuggestedItem> SessionDAG::suggest_next(const std::string& anchor_cell_id,
                                                    const std::string& fuzzy_query) const {
  std::vector<SuggestedItem> out;
  if (!wb_) return out;

  const auto active = active_branch_cells();
  const SessionCell* anchor = nullptr;
  if (!anchor_cell_id.empty()) {
    anchor = find_cell(anchor_cell_id);
  }
  if (!anchor && !active.empty()) {
    anchor = active.back();
  }

  std::vector<std::string> anchor_outputs;
  if (anchor) {
    anchor_outputs = effective_cell_output_types(*anchor);
  }

  // Track branch + DAO context so multi-stage pipelines (e.g. SBI Stage 1 -> 2 -> 3 -> 4
  // and Fit Warm-Start / Counterfactual Diff) know what artifacts already exist.
  bool branch_has_posterior = false;
  bool branch_has_bank = false;
  bool branch_has_ts = false;
  int branch_matrix_count = 0;
  for (const auto* c : active) {
    for (const auto& ty : effective_cell_output_types(*c)) {
      if (datatype_matches_filter(ty, "AmortizedPosterior")) branch_has_posterior = true;
      if (datatype_matches_filter(ty, "SimulationBank")) branch_has_bank = true;
      if (datatype_matches_filter(ty, "TimeSeries")) branch_has_ts = true;
      if (datatype_matches_filter(ty, "MatrixAnalysis")) ++branch_matrix_count;
    }
  }
  bool project_has_posterior = branch_has_posterior;
  bool project_has_bank = branch_has_bank;
  bool project_has_ts = branch_has_ts;
  int project_matrix_count = branch_matrix_count;
  if (dao_ && project_id_ > 0) {
    int dao_mat = 0;
    for (const auto& r : dao_->list_datatypes(project_id_)) {
      if (datatype_matches_filter(r.type, "AmortizedPosterior")) project_has_posterior = true;
      if (datatype_matches_filter(r.type, "SimulationBank")) project_has_bank = true;
      if (datatype_matches_filter(r.type, "TimeSeries")) project_has_ts = true;
      if (datatype_matches_filter(r.type, "MatrixAnalysis")) ++dao_mat;
    }
    project_matrix_count = std::max(project_matrix_count, dao_mat);
  }

  auto check_tool_compat = [&](const ToolSpec& spec, std::string& hint) -> bool {
    if (!anchor_outputs.empty()) {
      for (const auto& p : spec.params) {
        if (p.kind != ParamKind::DatatypeRef) continue;
        for (const auto& oty : anchor_outputs) {
          if (datatype_matches_filter(oty, p.datatype_filter)) {
            hint = p.name + " <- " + oty;
            return true;
          }
        }
      }
    }
    // After SBI Stage 3 (PosteriorCalibrationReport), Stage 4/Cohort inference consume the
    // branch/project AmortizedPosterior + SimulationBank directly.
    if (spec.id == "sbi.infer_observation" || spec.id == "sbi.batch_cohort_infer") {
      for (const auto& oty : anchor_outputs) {
        if (datatype_matches_filter(oty, "PosteriorCalibrationReport") && project_has_posterior) {
          hint = branch_has_posterior ? "posterior_gid <- branch" : "posterior_gid <- project";
          return true;
        }
      }
    }
    return false;
  };

  auto has_anchor_output = [&](const std::string& filter) -> bool {
    for (const auto& oty : anchor_outputs) {
      if (datatype_matches_filter(oty, filter)) return true;
    }
    return false;
  };

  auto compute_next_step_boost = [&](const std::string& tid) -> int {
    if (anchor_outputs.empty()) return 0;
    int boost = 0;
    if (has_anchor_output("Connectivity") && !has_anchor_output("MosaicNetwork")) {
      if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 140);
      else if (tid == "conn.slice") boost = std::max(boost, 120);
      else if (tid == "data.lesion_connectivity") boost = std::max(boost, 105);
      else if (tid == "surface.synthetic") boost = std::max(boost, 95);
      else if (tid == "analyze.run") boost = std::max(boost, 85);
    }
    if (has_anchor_output("MosaicNetwork")) {
      int64_t unassigned = 0;
      size_t n_subs = 0;
      size_t n_projs = 0;
      if (anchor && anchor->payload.is_object() &&
          anchor->payload.contains("mosaic_summary") &&
          anchor->payload["mosaic_summary"].is_object()) {
        const auto& ms = anchor->payload["mosaic_summary"];
        unassigned = ms.value("unassigned_nodes", int64_t(0));
        n_subs = ms.value("n_subnets", size_t(0));
        n_projs = ms.value("n_projections", size_t(0));
      }
      if (unassigned > 0) {
        if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 155);
        else if (tid == "mosaic.add_projection") boost = std::max(boost, 115);
        else if (tid == "param.space") boost = std::max(boost, 110);
        else if (tid == "sim.run_mosaic") boost = std::max(boost, 95);
      } else if (n_subs >= 2u && n_projs == 0u) {
        if (tid == "mosaic.add_projection") boost = std::max(boost, 150);
        else if (tid == "sim.run_mosaic") boost = std::max(boost, 135);
        else if (tid == "param.space") boost = std::max(boost, 125);
        else if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 115);
      } else {
        if (tid == "sim.run_mosaic") boost = std::max(boost, 135);
        else if (tid == "param.space") boost = std::max(boost, 128);
        else if (tid == "mosaic.add_projection") boost = std::max(boost, 118);
        else if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 115);
        else if (tid == "mosaic.add_monitor") boost = std::max(boost, 110);
        else if (tid == "dyn.continue_1d") boost = std::max(boost, 105);
      }
    }
    if (has_anchor_output("DynamicsRange")) {
      const bool is_regime = (anchor && (anchor->tool_id == "model.configure" ||
                                         anchor->tool_id == "dyn.phase_plane_2d"));
      if (is_regime) {
        if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 155);
        else if (tid == "dyn.phase_plane_2d") boost = std::max(boost, 145);
        else if (tid == "dyn.continue_1d") boost = std::max(boost, 135);
        else if (tid == "param.space") boost = std::max(boost, 120);
      } else {
        if (tid == "param.space") boost = std::max(boost, 165);
        else if (tid == "dyn.continue_codim2") boost = std::max(boost, 140);
        else if (tid == "mosaic.add_subnetwork") boost = std::max(boost, 125);
        else if (tid == "model.configure") boost = std::max(boost, 118);
      }
    }
    if (has_anchor_output("ParameterSpace")) {
      if (tid == "explore.run_sweep") boost = std::max(boost, 140);
      else if (tid == "sbi.sample_bank") boost = std::max(boost, 130);
      else if (tid == "fit.score_sweep") boost = std::max(boost, 115);
      else if (tid == "feature.pipeline") boost = std::max(boost, 340);
    }
    if (has_anchor_output("FeaturePipeline")) {
      if (tid == "explore.run_sweep") boost = std::max(boost, 140);
      else if (tid == "sbi.sample_bank") boost = std::max(boost, 130);
    }
    if (has_anchor_output("DataTypeGroup")) {
      if (tid == "sbi.sample_bank") boost = std::max(boost, 155);
      else if (tid == "fit.run_adjoint") boost = std::max(boost, 150);
    }
    if (has_anchor_output("SimulationBank")) {
      if (tid == "sbi.train_posterior") {
        boost = std::max(boost, 200);
      } else if (!project_has_posterior &&
                 (tid == "sbi.calibrate_posterior" || tid == "sbi.infer_observation" ||
                  tid == "sbi.batch_cohort_infer")) {
        // Stage 3 & Stage 4 cannot run meaningfully before Stage 2 trains a posterior
        boost -= 180;
      }
    }
    if (has_anchor_output("AmortizedPosterior")) {
      if (tid == "sbi.calibrate_posterior") boost = std::max(boost, 190);
      else if (tid == "sbi.infer_observation") boost = std::max(boost, 180);
      else if (tid == "sbi.batch_cohort_infer" && project_has_ts) boost = std::max(boost, 145);
    }
    if (has_anchor_output("PosteriorCalibrationReport")) {
      if (tid == "sbi.infer_observation") boost = std::max(boost, 290);
      else if (tid == "sbi.batch_cohort_infer" && project_has_ts) boost = std::max(boost, 220);
      else if (tid == "sbi.calibrate_posterior") boost = std::max(boost, 90);
    }
    if (anchor && anchor->tool_id == "data.generate_cohort") {
      if (tid == "analyze.batch_cohort") boost = std::max(boost, 195);
      else if (tid == "sbi.batch_cohort_infer" && project_has_posterior) boost = std::max(boost, 175);
      else if (tid == "analyze.run") boost = std::max(boost, 130);
    }
    if (has_anchor_output("TimeSeries")) {
      if (tid == "analyze.run") boost = std::max(boost, 175);
      else if (tid == "fit.run_adjoint") boost = std::max(boost, 155);
      else if (tid == "fit.score_sweep") boost = std::max(boost, 142);
      else if (tid == "viz.brain") boost = std::max(boost, 140);
      else if (tid == "sbi.infer_observation" && project_has_posterior) boost = std::max(boost, 150);
      else if (tid == "mosaic.add_monitor") boost = std::max(boost, 110);
    }
    if (has_anchor_output("MatrixAnalysis")) {
      if (tid == "compare.diff") {
        if (project_matrix_count >= 2) boost = std::max(boost, 185);
        else boost -= 180;
      } else if (tid == "analyze.run") {
        boost = std::max(boost, 150);
      }
    }
    if (has_anchor_output("FitWarmStart")) {
      if (tid == "fit.run_adjoint") boost = std::max(boost, 210);
    }
    (void)branch_has_bank;
    return boost;
  };

  std::vector<std::string> tokens = tokenize_fuzzy_query(fuzzy_query);
  const std::string q_trimmed = [&]() {
    size_t a = 0, b = fuzzy_query.size();
    while (a < b && std::isspace(static_cast<unsigned char>(fuzzy_query[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(fuzzy_query[b - 1]))) --b;
    return fuzzy_query.substr(a, b - a);
  }();
  if (!q_trimmed.empty() && tokens.empty()) {
    tokens = {to_lower_ascii(q_trimmed)};
  }

  // 1. Score all tools
  for (const auto& t : wb_->list_tools()) {
    const std::string extra_kw =
        tokens.empty() ? std::string() : build_tool_search_keywords(t, expected_output_types_for_tool(t.id));
    const int score = score_multi_token_item(
        tokens, q_trimmed, t.id, t.title, t.category, t.description, extra_kw);
    if (!tokens.empty() && score <= 0) continue;

    SuggestedItem item;
    item.is_workflow = false;
    item.id = t.id;
    item.title = t.title;
    item.category = t.category;
    item.description = t.description;
    item.type_compatible = check_tool_compat(t, item.matched_input_hint);
    int entry_boost = 0;
    if (anchor_outputs.empty() && tokens.empty()) {
      if (t.id == "data.load_tvb_dataset") entry_boost = 250;
      else if (t.id == "data.import_file") entry_boost = 245;
      else if (t.id == "conn.synthetic") entry_boost = 240;
      else if (t.id == "model.configure") entry_boost = 235;
      else if (t.id == "dyn.phase_plane_2d") entry_boost = 220;
      else if (t.id == "data.create_synthetic_kit") entry_boost = 185;
      else if (t.id == "data.generate_cohort") entry_boost = 150;
      else if (t.category == "anatomy" || t.category == "data" || t.category == "dynamics") entry_boost = 100;
    }
    const int next_boost = compute_next_step_boost(t.id);
    item.match_score = score + (item.type_compatible ? 250 : 0) + entry_boost + next_boost;
    if (tokens.empty()) item.match_score = std::max(0, item.match_score);
    out.push_back(std::move(item));
  }

  // 2. Score all workflows
  for (const auto& w : wb_->list_workflows()) {
    std::string wf_kw;
    if (!tokens.empty()) {
      wf_kw = w.id + " " + w.title + " " + w.category + " " + w.description;
      for (const auto& st : w.steps) wf_kw += " " + st.tool_id + " " + st.label;
    }
    const int score = score_multi_token_item(
        tokens, q_trimmed, w.id, w.title, w.category, w.description, wf_kw);
    if (!tokens.empty() && score <= 0) continue;

    SuggestedItem item;
    item.is_workflow = true;
    item.id = w.id;
    item.title = w.title;
    item.category = w.category;
    item.description = w.description;
    if (!w.steps.empty()) {
      if (const ToolSpec* first_spec = wb_->find_tool(w.steps[0].tool_id)) {
        item.type_compatible = check_tool_compat(*first_spec, item.matched_input_hint);
      }
    }
    int wf_entry_boost = 0;
    if (anchor_outputs.empty() && tokens.empty()) {
      if (w.id == "workflow.corticothalamic_sweep") wf_entry_boost = 230;
      else if (w.id == "workflow.mpr_bifurcation_map") wf_entry_boost = 215;
      else if (w.id == "workflow.hopf_portrait_and_lc") wf_entry_boost = 180;
      else wf_entry_boost = 90;
    }
    item.match_score = score + (item.type_compatible ? 180 : 0) + wf_entry_boost;
    if (tokens.empty()) item.match_score = std::max(0, item.match_score);
    out.push_back(std::move(item));
  }

  std::sort(out.begin(), out.end(), [](const SuggestedItem& a, const SuggestedItem& b) {
    if (a.match_score != b.match_score) return a.match_score > b.match_score;
    if (a.type_compatible != b.type_compatible) return a.type_compatible > b.type_compatible;
    if (a.is_workflow != b.is_workflow) return !a.is_workflow;
    return a.id < b.id;
  });

  return out;
}

std::optional<DefaultToolSpawn> SessionDAG::default_tool_for_datatype(
    const std::string& datatype_type) {
  if (datatype_matches_filter(datatype_type, "DynamicalRegime")) {
    return DefaultToolSpawn{"dyn.phase_plane_2d", "dyn_range"};
  }
  if (datatype_matches_filter(datatype_type, "Connectivity")) {
    return DefaultToolSpawn{"mosaic.add_subnetwork", "conn_gid"};
  }
  if (datatype_matches_filter(datatype_type, "MosaicNetwork")) {
    return DefaultToolSpawn{"sim.run_mosaic", "mosaic_gid"};
  }
  if (datatype_matches_filter(datatype_type, "TimeSeries")) {
    return DefaultToolSpawn{"analyze.run", "ts_gid"};
  }
  if (datatype_matches_filter(datatype_type, "Surface")) {
    return DefaultToolSpawn{"viz.brain", "surface_gid"};
  }
  if (datatype_matches_filter(datatype_type, "SimulationBank")) {
    return DefaultToolSpawn{"sbi.train_posterior", "bank_gid"};
  }
  if (datatype_matches_filter(datatype_type, "AmortizedPosterior")) {
    return DefaultToolSpawn{"sbi.infer_observation", "posterior_gid"};
  }
  if (datatype_matches_filter(datatype_type, "MatrixAnalysis")) {
    return DefaultToolSpawn{"compare.diff", "analysis_a_gid"};
  }
  return std::nullopt;
}

nlohmann::json SessionDAG::connectivity_regions_for_cell(const std::string& cell_id) const {
  nlohmann::json arr = nlohmann::json::array();
  if (!dao_) return arr;
  const SessionCell* cell = find_cell(cell_id);
  if (!cell) return arr;

  auto resolve_binding_gid = [&](const std::string& port, const std::string& filter) -> std::string {
    auto it = cell->input_bindings.find(port);
    if (it == cell->input_bindings.end() || it->second.empty()) return {};
    const std::string& tgt = it->second;
    if (tgt.rfind("gid:", 0) == 0) return tgt.substr(4);
    if (tgt.rfind("cell:", 0) == 0) {
      if (const SessionCell* src = find_cell(tgt.substr(5))) {
        const std::string g = extract_matching_gid_from_cell(*src, filter);
        if (!g.empty()) return g;
        if (!src->output_gids.empty()) return src->output_gids.front();
      }
    }
    return {};
  };

  std::string base_mos_gid = resolve_binding_gid("mosaic_gid", "MosaicNetwork");
  std::optional<tvb_gui::MosaicConfigData> base_mos;
  if (!base_mos_gid.empty()) base_mos = dao_->load_mosaic(base_mos_gid);

  std::optional<tvb_gui::MosaicConfigData> own_mos;
  if (!cell->output_gids.empty()) own_mos = dao_->load_mosaic(cell->output_gids.front());

  std::string conn_gid = resolve_binding_gid("conn_gid", "Connectivity");
  if (conn_gid.empty() && base_mos && !base_mos->connectivity_gid.is_null()) {
    conn_gid = base_mos->connectivity_gid.str();
  }
  if (conn_gid.empty() && own_mos && !own_mos->connectivity_gid.is_null()) {
    conn_gid = own_mos->connectivity_gid.str();
  }
  if (conn_gid.empty() && project_id_ > 0) {
    const auto recs = dao_->list_datatypes(project_id_, "");
    for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
      if (datatype_matches_filter(it->type, "Connectivity")) {
        conn_gid = it->gid;
        break;
      }
    }
  }
  if (conn_gid.empty()) return arr;

  auto conn_opt = dao_->load_connectivity(conn_gid);
  if (!conn_opt) return arr;

  std::string own_subnet_name;
  std::set<int32_t> cur_selected;
  const std::string req_name =
      (cell->params.is_object() && cell->params.contains("name") &&
       cell->params["name"].is_string())
          ? cell->params["name"].get<std::string>()
          : std::string();
  if ((cell->state == CellState::Clean || cell->state == CellState::Stale) &&
      own_mos && !own_mos->subnets.empty()) {
    const tvb_gui::SubnetworkConfig* found = nullptr;
    if (!req_name.empty()) {
      for (const auto& sn : own_mos->subnets) {
        if (sn.name == req_name) {
          found = &sn;
          break;
        }
      }
    }
    if (!found) found = &own_mos->subnets.back();
    own_subnet_name = found->name;
    for (int32_t ni : found->node_indices) cur_selected.insert(ni);
  }
  const int N = static_cast<int>(conn_opt->number_of_regions);

  std::unordered_map<int32_t, std::string> owners;
  const tvb_gui::MosaicConfigData* owner_source =
      base_mos ? &(*base_mos) : (own_mos ? &(*own_mos) : nullptr);
  if (owner_source) {
    const std::string skip_name = own_subnet_name.empty() ? req_name : own_subnet_name;
    for (size_t si = 0; si < owner_source->subnets.size(); ++si) {
      const auto& sn = owner_source->subnets[si];
      if (!skip_name.empty() && sn.name == skip_name) continue;
      if (!base_mos && own_mos && own_mos->subnets.size() == 1u) continue;
      const std::string tag = "s" + std::to_string(si) + ":" + sn.name;
      for (int32_t ni : sn.node_indices) owners[ni] = tag;
    }
  }

  std::vector<std::string> labels(static_cast<size_t>(std::max(0, N)));
  std::vector<std::string> hemis(static_cast<size_t>(std::max(0, N)));
  std::vector<bool> corticals(static_cast<size_t>(std::max(0, N)), true);
  for (int i = 0; i < N; ++i) {
    const bool has_real_label =
        (static_cast<size_t>(i) < conn_opt->region_labels.size() &&
         !conn_opt->region_labels[static_cast<size_t>(i)].empty());
    labels[static_cast<size_t>(i)] =
        has_real_label ? conn_opt->region_labels[static_cast<size_t>(i)] : ("R" + std::to_string(i));
    if (static_cast<size_t>(i) < conn_opt->hemispheres.size()) {
      hemis[static_cast<size_t>(i)] = conn_opt->hemispheres[static_cast<size_t>(i)] ? "R" : "L";
    } else {
      int h = 0;
      if (has_real_label &&
          infer_region_hemisphere_optional(conn_opt->region_labels, static_cast<size_t>(i), h)) {
        hemis[static_cast<size_t>(i)] = (h != 0) ? "R" : "L";
      } else {
        hemis[static_cast<size_t>(i)] = (i < N / 2) ? "L" : "R";
      }
    }
    corticals[static_cast<size_t>(i)] = (static_cast<size_t>(i) < conn_opt->cortical.size())
                                            ? (conn_opt->cortical[static_cast<size_t>(i)] != 0)
                                            : true;
  }

  if (cur_selected.empty() && cell->params.is_object()) {
    const std::string nodes_expr =
        (cell->params.contains("nodes") && cell->params["nodes"].is_string())
            ? cell->params["nodes"].get<std::string>()
            : std::string();
    if (!nodes_expr.empty()) {
      auto trim_s = [](const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
        return s.substr(a, b - a);
      };
      size_t pos = 0;
      while (pos <= nodes_expr.size()) {
        const size_t sep = nodes_expr.find_first_of(",;", pos);
        const std::string tok = trim_s(
            sep == std::string::npos ? nodes_expr.substr(pos) : nodes_expr.substr(pos, sep - pos));
        if (!tok.empty()) {
          const std::string low = to_lower_ascii(tok);
          if (low == "all" || low == "*") {
            for (int i = 0; i < N; ++i) cur_selected.insert(static_cast<int32_t>(i));
          } else if (low == "left" || low == "lh" || low == "hemi:left") {
            for (int i = 0; i < N; ++i) {
              if (hemis[static_cast<size_t>(i)] == "L") cur_selected.insert(static_cast<int32_t>(i));
            }
          } else if (low == "right" || low == "rh" || low == "hemi:right") {
            for (int i = 0; i < N; ++i) {
              if (hemis[static_cast<size_t>(i)] == "R") cur_selected.insert(static_cast<int32_t>(i));
            }
          } else if (low == "cortical" || low == "cortex" || low == "cort") {
            for (int i = 0; i < N; ++i) {
              if (corticals[static_cast<size_t>(i)]) cur_selected.insert(static_cast<int32_t>(i));
            }
          } else if (low == "subcortical" || low == "subcort") {
            for (int i = 0; i < N; ++i) {
              if (!corticals[static_cast<size_t>(i)]) cur_selected.insert(static_cast<int32_t>(i));
            }
          } else if (low == "unassigned" || low == "remaining" || low == "free" || low == "rest") {
            for (int i = 0; i < N; ++i) {
              if (owners.find(i) == owners.end()) cur_selected.insert(static_cast<int32_t>(i));
            }
          } else if (low.rfind("label:", 0) == 0 || low.rfind("name:", 0) == 0) {
            const size_t col = tok.find(':');
            const std::string q = to_lower_ascii(trim_s(tok.substr(col + 1)));
            if (!q.empty()) {
              for (int i = 0; i < N; ++i) {
                if (to_lower_ascii(labels[static_cast<size_t>(i)]).find(q) != std::string::npos) {
                  cur_selected.insert(static_cast<int32_t>(i));
                }
              }
            }
          } else {
            std::set<int> parsed_set;
            add_parsed_node_expr_indices(tok, N, parsed_set);
            for (int idx : parsed_set) cur_selected.insert(static_cast<int32_t>(idx));
          }
        }
        if (sep == std::string::npos) break;
        pos = sep + 1;
      }
    } else if (cell->params.contains("node_start") || cell->params.contains("node_end")) {
      const int ns_raw = (cell->params.contains("node_start") && cell->params["node_start"].is_number())
                             ? cell->params["node_start"].get<int>()
                             : 0;
      const int ne_raw = (cell->params.contains("node_end") && cell->params["node_end"].is_number())
                             ? cell->params["node_end"].get<int>()
                             : -1;
      const int ns = std::clamp(ns_raw, 0, N);
      const int ne = (ne_raw < 0) ? N : std::clamp(ne_raw, 0, N);
      for (int i = ns; i < ne; ++i) cur_selected.insert(static_cast<int32_t>(i));
    }
  }

  for (int i = 0; i < N; ++i) {
    auto oit = owners.find(i);
    arr.push_back({
        {"idx", i},
        {"label", labels[static_cast<size_t>(i)]},
        {"hemi", hemis[static_cast<size_t>(i)]},
        {"cortical", corticals[static_cast<size_t>(i)]},
        {"owner", oit != owners.end() ? oit->second : ""},
        {"selected", cur_selected.count(i) > 0},
    });
  }
  return arr;
}

nlohmann::json SessionDAG::to_json() const {
  nlohmann::json j_branches = nlohmann::json::array();
  for (const auto& b : branches_) {
    j_branches.push_back({
        {"id", b.id},
        {"name", b.name},
        {"forked_from_branch", b.forked_from_branch},
        {"forked_after_cell_id", b.forked_after_cell_id},
    });
  }

  nlohmann::json j_cells = nlohmann::json::array();
  for (const auto& c : cells_) {
    nlohmann::json j_scenes = nlohmann::json::array();
    for (const auto& sc : c.scenes) {
      j_scenes.push_back(tvb::workbench::to_json(sc));
    }
    nlohmann::json j_bindings = nlohmann::json::object();
    for (const auto& [k, v] : c.input_bindings) j_bindings[k] = v;

    j_cells.push_back({
        {"id", c.id},
        {"seq_num", c.seq_num},
        {"branch_id", c.branch_id},
        {"tool_id", c.tool_id},
        {"title", c.title},
        {"params", c.params},
        {"input_bindings", std::move(j_bindings)},
        {"state", cell_state_name(c.state)},
        {"last_elapsed_ms", c.last_elapsed_ms},
        {"has_run_once", c.has_run_once},
        {"summary", c.summary},
        {"error", c.error},
        {"output_gids", c.output_gids},
        {"output_types", c.output_types},
        {"payload", c.payload},
        {"scenes", std::move(j_scenes)},
        {"logs", c.logs},
        {"active_scene_idx", c.active_scene_idx},
        {"collapsed", c.collapsed},
    });
  }

  return {
      {"version", 1},
      {"session_id", session_id_},
      {"title", title_},
      {"active_branch_id", active_branch_id_},
      {"next_seq", next_seq_},
      {"next_branch_seq", next_branch_seq_},
      {"policy", {
          {"threshold_ms", policy_.threshold_ms},
          {"always_rerun_all", policy_.always_rerun_all},
          {"enabled", policy_.enabled},
      }},
      {"branches", std::move(j_branches)},
      {"cells", std::move(j_cells)},
  };
}

bool SessionDAG::from_json(const nlohmann::json& j, std::string* err) {
  if (!j.is_object()) {
    if (err) *err = "Session JSON must be an object";
    return false;
  }

  std::string sid = detail::json_safe_string(j, "session_id");
  if (sid.empty()) sid = generate_hex8_id();
  std::string ttl = detail::json_safe_string(j, "title", "Untitled Session");
  std::string act_br = detail::json_safe_string(j, "active_branch_id", "main");

  AutoRerunPolicy pol;
  if (j.contains("policy") && j["policy"].is_object()) {
    const auto& jp = j["policy"];
    pol.threshold_ms = detail::json_finite_double(jp, "threshold_ms", 1000.0);
    pol.always_rerun_all = detail::json_safe_bool(jp, "always_rerun_all", false);
    pol.enabled = detail::json_safe_bool(jp, "enabled", true);
  }

  std::vector<SessionBranch> new_branches;
  if (j.contains("branches") && j["branches"].is_array()) {
    for (const auto& jb : j["branches"]) {
      if (!jb.is_object()) continue;
      SessionBranch b;
      b.id = detail::json_safe_string(jb, "id");
      if (b.id.empty()) continue;
      b.name = detail::json_safe_string(jb, "name", b.id);
      b.forked_from_branch = detail::json_safe_string(jb, "forked_from_branch");
      b.forked_after_cell_id = detail::json_safe_string(jb, "forked_after_cell_id");
      new_branches.push_back(std::move(b));
    }
  }
  if (new_branches.empty()) {
    new_branches.push_back(SessionBranch{"main", "main", "", ""});
  }

  bool active_exists = false;
  for (const auto& b : new_branches) {
    if (b.id == act_br) {
      active_exists = true;
      break;
    }
  }
  if (!active_exists) act_br = new_branches.front().id;

  std::vector<SessionCell> new_cells;
  int max_seq = 0;
  if (j.contains("cells") && j["cells"].is_array()) {
    for (const auto& jc : j["cells"]) {
      if (!jc.is_object()) continue;
      SessionCell c;
      c.seq_num = detail::json_safe_int(jc, "seq_num", static_cast<int>(new_cells.size()) + 1);
      max_seq = std::max(max_seq, c.seq_num);
      c.id = detail::json_safe_string(jc, "id", format_cell_id(c.seq_num));
      c.branch_id = detail::json_safe_string(jc, "branch_id", "main");
      c.tool_id = detail::json_safe_string(jc, "tool_id");
      c.title = detail::json_safe_string(jc, "title", c.tool_id);
      if (jc.contains("params") && jc["params"].is_object()) c.params = jc["params"];
      if (jc.contains("input_bindings") && jc["input_bindings"].is_object()) {
        for (auto it = jc["input_bindings"].begin(); it != jc["input_bindings"].end(); ++it) {
          if (it.value().is_string()) c.input_bindings[it.key()] = it.value().get<std::string>();
        }
      }
      c.state = cell_state_from_name(detail::json_safe_string(jc, "state", "pending"));
      if (c.state == CellState::Queued || c.state == CellState::Running) {
        c.state = CellState::Stale;
      }
      c.last_elapsed_ms = detail::json_finite_double(jc, "last_elapsed_ms", 0.0);
      c.has_run_once = detail::json_safe_bool(jc, "has_run_once", false);
      c.summary = detail::json_safe_string(jc, "summary");
      c.error = detail::json_safe_string(jc, "error");
      if (jc.contains("output_gids") && jc["output_gids"].is_array()) {
        for (const auto& g : jc["output_gids"]) {
          if (g.is_string()) c.output_gids.push_back(g.get<std::string>());
        }
      }
      if (jc.contains("output_types") && jc["output_types"].is_array()) {
        for (const auto& t : jc["output_types"]) {
          if (t.is_string()) c.output_types.push_back(t.get<std::string>());
        }
      }
      if (jc.contains("payload") && jc["payload"].is_object()) c.payload = jc["payload"];
      if (jc.contains("scenes") && jc["scenes"].is_array()) {
        for (const auto& js : jc["scenes"]) {
          if (js.is_object()) c.scenes.push_back(plot_scene_from_json(js));
        }
      }
      if (jc.contains("logs") && jc["logs"].is_array()) {
        for (const auto& jl : jc["logs"]) {
          if (jl.is_string()) c.logs.push_back(jl.get<std::string>());
        }
      }
      c.active_scene_idx = detail::json_safe_int(jc, "active_scene_idx", 0);
      if (c.active_scene_idx < 0 ||
          c.active_scene_idx >= static_cast<int>(c.scenes.size())) {
        c.active_scene_idx = 0;
      }
      c.collapsed = detail::json_safe_bool(jc, "collapsed", false);
      c.active_job_id = 0;
      c.auto_run_when_ready = false;
      new_cells.push_back(std::move(c));
    }
  }

  session_id_ = std::move(sid);
  title_ = std::move(ttl);
  active_branch_id_ = std::move(act_br);
  policy_ = pol;
  branches_ = std::move(new_branches);
  cells_ = std::move(new_cells);
  next_seq_ = std::max(detail::json_safe_int(j, "next_seq", max_seq + 1), max_seq + 1);
  next_branch_seq_ = std::max(
      detail::json_safe_int(j, "next_branch_seq", static_cast<int>(branches_.size()) + 1),
      static_cast<int>(branches_.size()) + 1);
  draining_stale_pipeline_ = false;
  if (async_state_) {
    std::lock_guard<std::mutex> lk(async_state_->mtx);
    async_state_->running_cell_id.clear();
    async_state_->running_token = 0;
    async_state_->completions.clear();
  }
  return true;
}

bool SessionDAG::save_to_dao(std::string* err) const {
  if (!dao_) {
    if (err) *err = "SessionDAG is not bound to a ProjectDao";
    return false;
  }
  return dao_->save_session_json(
      session_id_, project_id_, title_, active_branch_id_, to_json().dump(), err);
}

bool SessionDAG::load_from_dao(const std::string& id_or_prefix, std::string* err) {
  if (!dao_) {
    if (err) *err = "SessionDAG is not bound to a ProjectDao";
    return false;
  }
  auto rec = dao_->load_session_json(id_or_prefix);
  if (!rec) {
    if (err) *err = "Session '" + id_or_prefix + "' not found in ProjectDao";
    return false;
  }
  try {
    auto j = nlohmann::json::parse(rec->json_blob);
    return from_json(j, err);
  } catch (const std::exception& e) {
    if (err) *err = std::string("Failed parsing stored session JSON: ") + e.what();
    return false;
  }
}

bool SessionDAG::load_latest_from_dao(std::string* err) {
  if (!dao_) {
    if (err) *err = "SessionDAG is not bound to a ProjectDao";
    return false;
  }
  auto rec = dao_->load_latest_session(project_id_);
  if (!rec) {
    if (err) *err = "No saved sessions found in ProjectDao";
    return false;
  }
  try {
    auto j = nlohmann::json::parse(rec->json_blob);
    return from_json(j, err);
  } catch (const std::exception& e) {
    if (err) *err = std::string("Failed parsing latest session JSON: ") + e.what();
    return false;
  }
}

bool SessionDAG::save_to_file(const std::string& path, std::string* err) const {
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    if (err) *err = "Cannot open file for writing: " + path;
    return false;
  }
  const std::string dumped = to_json().dump(2);
  ofs.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
  if (!ofs) {
    if (err) *err = "Failed writing session file: " + path;
    return false;
  }
  return true;
}

bool SessionDAG::load_from_file(const std::string& path, std::string* err) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    if (err) *err = "Cannot open session file: " + path;
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  try {
    auto j = nlohmann::json::parse(oss.str());
    return from_json(j, err);
  } catch (const std::exception& e) {
    if (err) *err = std::string("Failed parsing session file JSON: ") + e.what();
    return false;
  }
}

void SessionDAG::maybe_auto_save() const {
  if (dao_ && project_id_ > 0 && !session_id_.empty()) {
    save_to_dao(nullptr);
  }
}

}  // namespace tvb::workbench
