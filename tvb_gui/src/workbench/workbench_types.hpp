#pragma once
// Composable Workbench Core Types: self-describing ToolSpecs, WorkflowSpecs,
// WorkbenchContext (ProjectDAO + JobManager binding), and frontend-agnostic
// Plot2DScene render IR (curves, arrows, markers, and heatmaps) shared
// identically by Desktop GUI (ImPlot), Terminal UI (FTXUI/Kitty/Braille),
// and iOS (SwiftUI Canvas).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace tvb_gui {
namespace dao { class ProjectDao; }
namespace app { class JobManager; }
}  // namespace tvb_gui

namespace tvb::workbench {

struct WorkbenchContext {
  tvb_gui::dao::ProjectDao* dao = nullptr;
  int64_t project_id = 0;
  tvb_gui::app::JobManager* jobs = nullptr;
};

enum class ParamKind {
  Float = 0,
  Int = 1,
  Bool = 2,
  Enum = 3,
  String = 4,
  ModelParam = 5,
  DatatypeRef = 6,
};

inline const char* param_kind_name(ParamKind k) {
  switch (k) {
    case ParamKind::Float: return "float";
    case ParamKind::Int: return "int";
    case ParamKind::Bool: return "bool";
    case ParamKind::Enum: return "enum";
    case ParamKind::String: return "string";
    case ParamKind::ModelParam: return "model_param";
    case ParamKind::DatatypeRef: return "datatype_ref";
  }
  return "string";
}

struct ToolParamSpec {
  std::string name;
  std::string label;
  ParamKind kind = ParamKind::Float;
  std::string description;
  nlohmann::json default_value;
  double min_val = 0.0;
  double max_val = 1.0;
  bool has_range = false;
  std::vector<std::string> enum_choices;
  std::string datatype_filter;  // for ParamKind::DatatypeRef (e.g. "TimeSeries", "Connectivity")
  bool multiline = false;
  std::string visible_when_param;
  std::vector<std::string> visible_when_values;
  bool visible_when_negate = false;
};

enum class ToolExecMode {
  Interactive = 0,  // sub-50ms synchronous/debounced
  Queued = 1,       // background FIFO queue job
};

struct ToolSpec {
  std::string id;
  std::string title;
  std::string category;  // "data", "dynamics", "simulate", "explore", "fit", "sbi", "analyze"
  std::string description;
  ToolExecMode exec_mode = ToolExecMode::Interactive;
  std::vector<ToolParamSpec> params;
};

// ---------------------------------------------------------------------------
// Frontend-Agnostic 2D Plot Scene IR (curves, arrows, markers, AND heatmaps)
// ---------------------------------------------------------------------------

struct PlotPolyline {
  std::string label;
  std::vector<double> xs;
  std::vector<double> ys;
  uint32_t color_rgba = 0xFFFFFFFFu;  // 0xRRGGBBAA
  bool dashed = false;
  float width = 1.8f;
};

struct PlotMarker {
  std::string label;   // short badge (e.g. "LP1", "HB1", "CP", "E1")
  std::string detail;  // hover/popover text (e.g. eigenvalues, l1, stability)
  double x = 0.0;
  double y = 0.0;
  std::string shape = "circle_filled";  // circle_filled, circle_open, cross, diamond, triangle
  uint32_t color_rgba = 0xFFFFFFFFu;    // 0xRRGGBBAA
  float size = 6.0f;
  std::string tag;
};

struct PlotArrow {
  double x = 0.0;
  double y = 0.0;
  double dx = 0.0;
  double dy = 0.0;
  double magnitude = 0.0;
};

struct PlotHeatmap {
  int rows = 0;
  int cols = 0;
  std::vector<double> values;  // row-major rows * cols
  double vmin = 0.0;
  double vmax = 1.0;
  bool diverging = false;
};

struct PlotBadge {
  std::string label;
  std::string value;
  uint32_t color_rgba = 0x38BDF8FFu;  // 0xRRGGBBAA
};

struct Plot2DScene {
  std::string id;
  std::string title;
  std::string tab_label;
  std::string x_label = "x";
  std::string y_label = "y";
  double x_min = -1.0;
  double x_max = 1.0;
  double y_min = -1.0;
  double y_max = 1.0;
  bool has_heatmap = false;
  PlotHeatmap heatmap;
  std::vector<PlotPolyline> polylines;
  std::vector<PlotMarker> markers;
  std::vector<PlotArrow> arrows;
  std::vector<PlotBadge> badges;
};

struct ToolResult {
  bool ok = false;
  std::string error;
  std::string tool_id;
  std::string summary;
  double elapsed_ms = 0.0;
  nlohmann::json payload = nlohmann::json::object();
  std::vector<Plot2DScene> scenes;
  std::vector<std::string> created_gids;
  std::vector<std::string> created_types;
};

struct WorkflowStepSpec {
  std::string tool_id;
  std::string label;
  nlohmann::json default_params = nlohmann::json::object();
};

struct WorkflowSpec {
  std::string id;
  std::string title;
  std::string category;
  std::string description;
  std::vector<WorkflowStepSpec> steps;
};

struct WorkflowResult {
  bool ok = false;
  std::string error;
  std::string workflow_id;
  std::string summary;
  double elapsed_ms = 0.0;
  std::vector<ToolResult> step_results;
  std::vector<Plot2DScene> scenes;
  nlohmann::json payload = nlohmann::json::object();
  std::vector<std::string> created_gids;
  std::vector<std::string> created_types;
};

// ---------------------------------------------------------------------------
// JSON Serialization Helpers (shared by iOS bridge, CLI, DAO, and tests)
// ---------------------------------------------------------------------------

inline bool is_param_visible(const ToolParamSpec& p,
                             const nlohmann::json& cell_params,
                             const ToolSpec* spec = nullptr) {
  if (p.visible_when_param.empty()) return true;
  nlohmann::json cur;
  if (cell_params.is_object() && cell_params.contains(p.visible_when_param)) {
    cur = cell_params[p.visible_when_param];
  } else if (spec) {
    for (const auto& sp : spec->params) {
      if (sp.name == p.visible_when_param) {
        cur = sp.default_value;
        break;
      }
    }
  }
  std::string cur_s;
  if (cur.is_string()) {
    cur_s = cur.get<std::string>();
  } else if (cur.is_boolean()) {
    cur_s = cur.get<bool>() ? "true" : "false";
  } else if (!cur.is_null()) {
    cur_s = cur.dump();
  }
  bool matched = false;
  for (const auto& v : p.visible_when_values) {
    if (cur_s == v) {
      matched = true;
      break;
    }
  }
  return p.visible_when_negate ? !matched : matched;
}

inline nlohmann::json to_json(const ToolParamSpec& p) {
  nlohmann::json j = {
      {"name", p.name},
      {"label", p.label},
      {"kind", param_kind_name(p.kind)},
      {"description", p.description},
      {"default", p.default_value},
      {"has_range", p.has_range},
      {"min", p.min_val},
      {"max", p.max_val},
  };
  if (!p.enum_choices.empty()) j["choices"] = p.enum_choices;
  if (!p.datatype_filter.empty()) j["datatype_filter"] = p.datatype_filter;
  if (p.multiline) j["multiline"] = true;
  if (!p.visible_when_param.empty()) {
    j["visible_when"] = {
        {"param", p.visible_when_param},
        {"values", p.visible_when_values},
        {"negate", p.visible_when_negate},
    };
  }
  return j;
}

inline nlohmann::json to_json(const ToolSpec& s) {
  nlohmann::json params = nlohmann::json::array();
  for (const auto& p : s.params) params.push_back(to_json(p));
  return {
      {"id", s.id},
      {"title", s.title},
      {"category", s.category},
      {"description", s.description},
      {"exec_mode", s.exec_mode == ToolExecMode::Interactive ? "interactive" : "queued"},
      {"params", std::move(params)},
  };
}

inline nlohmann::json to_json(const PlotPolyline& pl) {
  return {
      {"label", pl.label},
      {"xs", pl.xs},
      {"ys", pl.ys},
      {"color_rgba", pl.color_rgba},
      {"dashed", pl.dashed},
      {"width", pl.width},
  };
}

inline nlohmann::json to_json(const PlotMarker& m) {
  return {
      {"label", m.label},
      {"detail", m.detail},
      {"x", m.x},
      {"y", m.y},
      {"shape", m.shape},
      {"color_rgba", m.color_rgba},
      {"size", m.size},
      {"tag", m.tag},
  };
}

inline nlohmann::json to_json(const PlotArrow& a) {
  return {{"x", a.x}, {"y", a.y}, {"dx", a.dx}, {"dy", a.dy}, {"mag", a.magnitude}};
}

inline nlohmann::json to_json(const PlotHeatmap& hm) {
  return {
      {"rows", hm.rows},
      {"cols", hm.cols},
      {"values", hm.values},
      {"vmin", hm.vmin},
      {"vmax", hm.vmax},
      {"diverging", hm.diverging},
  };
}

inline nlohmann::json to_json(const Plot2DScene& sc) {
  nlohmann::json pls = nlohmann::json::array();
  for (const auto& p : sc.polylines) pls.push_back(to_json(p));
  nlohmann::json mks = nlohmann::json::array();
  for (const auto& m : sc.markers) mks.push_back(to_json(m));
  nlohmann::json ars = nlohmann::json::array();
  for (const auto& a : sc.arrows) ars.push_back(to_json(a));
  nlohmann::json j = {
      {"id", sc.id},
      {"title", sc.title},
      {"x_label", sc.x_label},
      {"y_label", sc.y_label},
      {"x_min", sc.x_min},
      {"x_max", sc.x_max},
      {"y_min", sc.y_min},
      {"y_max", sc.y_max},
      {"has_heatmap", sc.has_heatmap},
      {"polylines", std::move(pls)},
      {"markers", std::move(mks)},
      {"arrows", std::move(ars)},
  };
  if (!sc.tab_label.empty()) j["tab_label"] = sc.tab_label;
  if (!sc.badges.empty()) {
    nlohmann::json bgs = nlohmann::json::array();
    for (const auto& b : sc.badges) {
      bgs.push_back({{"label", b.label}, {"value", b.value}, {"color_rgba", b.color_rgba}});
    }
    j["badges"] = std::move(bgs);
  }
  if (sc.has_heatmap) j["heatmap"] = to_json(sc.heatmap);
  return j;
}

inline nlohmann::json to_json(const ToolResult& r) {
  nlohmann::json scs = nlohmann::json::array();
  for (const auto& sc : r.scenes) scs.push_back(to_json(sc));
  return {
      {"ok", r.ok},
      {"error", r.error},
      {"tool_id", r.tool_id},
      {"summary", r.summary},
      {"elapsed_ms", r.elapsed_ms},
      {"payload", r.payload},
      {"scenes", std::move(scs)},
      {"created_gids", r.created_gids},
      {"created_types", r.created_types},
  };
}

inline nlohmann::json to_json(const WorkflowSpec& w) {
  nlohmann::json steps = nlohmann::json::array();
  for (const auto& st : w.steps) {
    steps.push_back({{"tool_id", st.tool_id}, {"label", st.label}, {"default_params", st.default_params}});
  }
  return {
      {"id", w.id},
      {"title", w.title},
      {"category", w.category},
      {"description", w.description},
      {"steps", std::move(steps)},
  };
}

inline nlohmann::json to_json(const WorkflowResult& wr) {
  nlohmann::json steps = nlohmann::json::array();
  for (const auto& sr : wr.step_results) steps.push_back(to_json(sr));
  nlohmann::json scs = nlohmann::json::array();
  for (const auto& sc : wr.scenes) scs.push_back(to_json(sc));
  return {
      {"ok", wr.ok},
      {"error", wr.error},
      {"workflow_id", wr.workflow_id},
      {"summary", wr.summary},
      {"elapsed_ms", wr.elapsed_ms},
      {"step_results", std::move(steps)},
      {"scenes", std::move(scs)},
      {"payload", wr.payload},
      {"created_gids", wr.created_gids},
      {"created_types", wr.created_types},
  };
}

// ---------------------------------------------------------------------------
// JSON Deserialization Helpers (Plot2DScene IR & safe numeric extraction)
// ---------------------------------------------------------------------------

namespace detail {

inline double json_finite_double(const nlohmann::json& j, const char* key, double def) {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  if (!v.is_number()) return def;
  const double d = v.get<double>();
  return std::isfinite(d) ? d : def;
}

inline float json_finite_float(const nlohmann::json& j, const char* key, float def) {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  if (!v.is_number()) return def;
  const double d = v.get<double>();
  return std::isfinite(d) ? static_cast<float>(d) : def;
}

inline int json_safe_int(const nlohmann::json& j, const char* key, int def) {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  if (v.is_number_integer()) return static_cast<int>(v.get<int64_t>());
  if (v.is_number()) {
    const double d = v.get<double>();
    return std::isfinite(d) ? static_cast<int>(d) : def;
  }
  return def;
}

inline uint32_t json_safe_u32(const nlohmann::json& j, const char* key, uint32_t def) {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  if (v.is_number_unsigned()) return static_cast<uint32_t>(v.get<uint64_t>());
  if (v.is_number_integer()) return static_cast<uint32_t>(v.get<int64_t>());
  return def;
}

inline bool json_safe_bool(const nlohmann::json& j, const char* key, bool def) {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  return v.is_boolean() ? v.get<bool>() : def;
}

inline std::string json_safe_string(const nlohmann::json& j, const char* key,
                                    const std::string& def = "") {
  if (!j.is_object() || !j.contains(key)) return def;
  const auto& v = j[key];
  return v.is_string() ? v.get<std::string>() : def;
}

}  // namespace detail

inline PlotPolyline plot_polyline_from_json(const nlohmann::json& j) {
  PlotPolyline pl;
  if (!j.is_object()) return pl;
  pl.label = detail::json_safe_string(j, "label");
  pl.color_rgba = detail::json_safe_u32(j, "color_rgba", 0xFFFFFFFFu);
  pl.dashed = detail::json_safe_bool(j, "dashed", false);
  pl.width = std::max(0.1f, detail::json_finite_float(j, "width", 1.8f));
  if (j.contains("xs") && j["xs"].is_array() && j.contains("ys") && j["ys"].is_array()) {
    const auto& jx = j["xs"];
    const auto& jy = j["ys"];
    const size_t n = std::min(jx.size(), jy.size());
    pl.xs.reserve(n);
    pl.ys.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      if (!jx[i].is_number() || !jy[i].is_number()) continue;
      const double xv = jx[i].get<double>();
      const double yv = jy[i].get<double>();
      if (!std::isfinite(xv) || !std::isfinite(yv)) continue;
      pl.xs.push_back(xv);
      pl.ys.push_back(yv);
    }
  }
  return pl;
}

inline PlotMarker plot_marker_from_json(const nlohmann::json& j) {
  PlotMarker m;
  if (!j.is_object()) return m;
  m.label = detail::json_safe_string(j, "label");
  m.detail = detail::json_safe_string(j, "detail");
  m.x = detail::json_finite_double(j, "x", 0.0);
  m.y = detail::json_finite_double(j, "y", 0.0);
  m.shape = detail::json_safe_string(j, "shape", "circle_filled");
  if (m.shape.empty()) m.shape = "circle_filled";
  m.color_rgba = detail::json_safe_u32(j, "color_rgba", 0xFFFFFFFFu);
  m.size = std::max(0.5f, detail::json_finite_float(j, "size", 6.0f));
  m.tag = detail::json_safe_string(j, "tag");
  return m;
}

inline PlotArrow plot_arrow_from_json(const nlohmann::json& j) {
  PlotArrow a;
  if (!j.is_object()) return a;
  a.x = detail::json_finite_double(j, "x", 0.0);
  a.y = detail::json_finite_double(j, "y", 0.0);
  a.dx = detail::json_finite_double(j, "dx", 0.0);
  a.dy = detail::json_finite_double(j, "dy", 0.0);
  if (j.contains("mag")) {
    a.magnitude = detail::json_finite_double(j, "mag", 0.0);
  } else {
    a.magnitude = detail::json_finite_double(j, "magnitude", 0.0);
  }
  return a;
}

inline PlotHeatmap plot_heatmap_from_json(const nlohmann::json& j) {
  PlotHeatmap hm;
  if (!j.is_object()) return hm;
  hm.rows = std::max(0, detail::json_safe_int(j, "rows", 0));
  hm.cols = std::max(0, detail::json_safe_int(j, "cols", 0));
  hm.diverging = detail::json_safe_bool(j, "diverging", false);
  hm.vmin = detail::json_finite_double(j, "vmin", hm.diverging ? -1.0 : 0.0);
  hm.vmax = detail::json_finite_double(j, "vmax", 1.0);
  if (hm.vmax <= hm.vmin) {
    hm.vmin = hm.diverging ? -1.0 : 0.0;
    hm.vmax = 1.0;
  }
  if (j.contains("values") && j["values"].is_array()) {
    hm.values.reserve(j["values"].size());
    for (const auto& el : j["values"]) {
      if (el.is_number()) {
        const double d = el.get<double>();
        hm.values.push_back(std::isfinite(d) ? d : 0.0);
      } else {
        hm.values.push_back(0.0);
      }
    }
  }
  return hm;
}

inline Plot2DScene plot_scene_from_json(const nlohmann::json& j) {
  Plot2DScene sc;
  if (!j.is_object()) return sc;
  sc.id = detail::json_safe_string(j, "id");
  sc.title = detail::json_safe_string(j, "title");
  sc.tab_label = detail::json_safe_string(j, "tab_label");
  sc.x_label = detail::json_safe_string(j, "x_label", "x");
  sc.y_label = detail::json_safe_string(j, "y_label", "y");
  sc.x_min = detail::json_finite_double(j, "x_min", -1.0);
  sc.x_max = detail::json_finite_double(j, "x_max", 1.0);
  if (sc.x_max <= sc.x_min) sc.x_max = sc.x_min + 1.0;
  sc.y_min = detail::json_finite_double(j, "y_min", -1.0);
  sc.y_max = detail::json_finite_double(j, "y_max", 1.0);
  if (sc.y_max <= sc.y_min) sc.y_max = sc.y_min + 1.0;
  sc.has_heatmap = detail::json_safe_bool(j, "has_heatmap", false);
  if (j.contains("heatmap") && j["heatmap"].is_object()) {
    sc.heatmap = plot_heatmap_from_json(j["heatmap"]);
    if (sc.heatmap.rows <= 0 || sc.heatmap.cols <= 0 || sc.heatmap.values.empty()) {
      sc.has_heatmap = false;
    }
  } else {
    sc.has_heatmap = false;
  }
  if (j.contains("polylines") && j["polylines"].is_array()) {
    sc.polylines.reserve(j["polylines"].size());
    for (const auto& el : j["polylines"]) {
      if (el.is_object()) sc.polylines.push_back(plot_polyline_from_json(el));
    }
  }
  if (j.contains("markers") && j["markers"].is_array()) {
    sc.markers.reserve(j["markers"].size());
    for (const auto& el : j["markers"]) {
      if (el.is_object()) sc.markers.push_back(plot_marker_from_json(el));
    }
  }
  if (j.contains("arrows") && j["arrows"].is_array()) {
    sc.arrows.reserve(j["arrows"].size());
    for (const auto& el : j["arrows"]) {
      if (el.is_object()) sc.arrows.push_back(plot_arrow_from_json(el));
    }
  }
  if (j.contains("badges") && j["badges"].is_array()) {
    sc.badges.reserve(j["badges"].size());
    for (const auto& el : j["badges"]) {
      if (!el.is_object()) continue;
      PlotBadge b;
      b.label = detail::json_safe_string(el, "label");
      b.value = detail::json_safe_string(el, "value");
      b.color_rgba = detail::json_safe_u32(el, "color_rgba", 0x38BDF8FFu);
      if (!b.label.empty() || !b.value.empty()) sc.badges.push_back(std::move(b));
    }
  }
  return sc;
}

// ---------------------------------------------------------------------------
// Datatype Filter Matching (handles DAO index types vs Workbench logical aliases)
// ---------------------------------------------------------------------------

inline std::string strip_index_suffix(const std::string& t) {
  static constexpr const char* kSuffix = "Index";
  static constexpr size_t kSuffixLen = 5;
  if (t.size() > kSuffixLen && t.compare(t.size() - kSuffixLen, kSuffixLen, kSuffix) == 0) {
    return t.substr(0, t.size() - kSuffixLen);
  }
  return t;
}

inline bool is_matrix_analysis_type(const std::string& raw) {
  const std::string t = strip_index_suffix(raw);
  return t == "MatrixAnalysis" ||
         t == "CorrelationCoefficients" ||
         t == "FcdMatrix" ||
         t == "Fcd" ||
         t == "CrossCorrelation" ||
         t == "FourierSpectrum" ||
         t == "CoherenceSpectrum" ||
         t == "WaveletCoefficients" ||
         t == "PrincipalComponents" ||
         t == "ConnectivityMeasure" ||
         t == "MultiscaleEntropy" ||
         t == "KuramotoMetastability" ||
         t == "EvokedComplexity" ||
         t == "SurfaceScalarMap" ||
         t == "RegionalScalarMap" ||
         t == "GeometricEigenmodes";
}

inline bool is_json_spec_artifact_type(const std::string& raw) {
  const std::string t = strip_index_suffix(raw);
  return t == "ParameterSpace" || t == "FeaturePipeline" || t == "DynamicsRange" ||
         t == "DynamicalRegime" || t == "FitWarmStart";
}

inline std::string json_spec_payload_key(const std::string& raw) {
  const std::string t = strip_index_suffix(raw);
  if (t == "ParameterSpace") return "parameter_space";
  if (t == "FeaturePipeline") return "feature_pipeline";
  if (t == "DynamicsRange" || t == "DynamicalRegime") return "dynamics_range";
  if (t == "FitWarmStart") return "fit_warm_start";
  return {};
}

inline bool datatype_matches_filter(const std::string& actual_type,
                                    const std::string& filter) {
  if (filter.empty()) return true;
  if (actual_type.empty()) return false;
  if (filter.find('|') != std::string::npos) {
    size_t start = 0;
    while (start <= filter.size()) {
      const size_t sep = filter.find('|', start);
      const size_t end = (sep == std::string::npos) ? filter.size() : sep;
      size_t s = start;
      while (s < end && (filter[s] == ' ' || filter[s] == '\t')) ++s;
      size_t e = end;
      while (e > s && (filter[e - 1] == ' ' || filter[e - 1] == '\t')) --e;
      if (e > s && datatype_matches_filter(actual_type, filter.substr(s, e - s))) {
        return true;
      }
      if (sep == std::string::npos) break;
      start = sep + 1;
    }
    return false;
  }
  const std::string a = strip_index_suffix(actual_type);
  const std::string f = strip_index_suffix(filter);
  if (a == f || actual_type == filter) return true;
  if (f == "DynamicsRange" || f == "DynamicalRegime") {
    return a == "DynamicsRange" || a == "DynamicalRegime";
  }
  if (f == "ParameterSpace" || f == "FeaturePipeline" || f == "FitWarmStart") {
    return a == f;
  }
  if (f == "MosaicConfig" || f == "MosaicNetwork") {
    return a == "MosaicConfig" || a == "MosaicNetwork" ||
           a.find("Mosaic") != std::string::npos;
  }
  if (f == "TimeSeries") {
    return a.find("TimeSeries") != std::string::npos;
  }
  if (f == "MatrixAnalysis") {
    return is_matrix_analysis_type(a);
  }
  if (f == "PseSweepGroup" || f == "DataTypeGroup") {
    return a == "PseSweepGroup" || a == "DataTypeGroup";
  }
  if (f == "Sensors") {
    return a.find("Sensors") != std::string::npos;
  }
  if (f == "Surface") {
    return a.find("Surface") != std::string::npos &&
           a.find("Projection") == std::string::npos &&
           a.find("TimeSeries") == std::string::npos;
  }
  if (f == "Connectivity") {
    return a == "Connectivity";
  }
  return a.find(f) != std::string::npos;
}

}  // namespace tvb::workbench
