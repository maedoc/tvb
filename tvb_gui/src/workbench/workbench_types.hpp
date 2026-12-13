#pragma once
// Composable Workbench Core Types: self-describing ToolSpecs, WorkflowSpecs,
// and frontend-agnostic Plot2DScene render IR shared identically by Desktop
// GUI (ImPlot), Terminal UI (FTXUI/Kitty/Braille), and iOS (SwiftUI Canvas).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace tvb::workbench {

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
};

enum class ToolExecMode {
  Interactive = 0,  // sub-50ms synchronous/debounced
  Queued = 1,       // background FIFO queue job
};

struct ToolSpec {
  std::string id;
  std::string title;
  std::string category;  // "dynamics", "fit", "explore", "simulate", "analyze"
  std::string description;
  ToolExecMode exec_mode = ToolExecMode::Interactive;
  std::vector<ToolParamSpec> params;
};

// ---------------------------------------------------------------------------
// Frontend-Agnostic 2D Plot Scene IR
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
  std::string label;   // short badge (e.g. "LP1", "HB1", "CP", "Eq1")
  std::string detail;  // hover/popover text (e.g. eigenvalues, l1, stability)
  double x = 0.0;
  double y = 0.0;
  std::string shape = "circle_filled";  // circle_filled, circle_open, cross, diamond, triangle
  uint32_t color_rgba = 0xFFFFFFFFu;    // 0xRRGGBBAA
  float size = 6.0f;
  std::string tag;  // "stable_node", "stable_focus", "saddle", "LP", "HB", "CP", ...
};

struct PlotArrow {
  double x = 0.0;
  double y = 0.0;
  double dx = 0.0;
  double dy = 0.0;
  double magnitude = 0.0;
};

struct Plot2DScene {
  std::string id;
  std::string title;
  std::string x_label = "x";
  std::string y_label = "y";
  double x_min = -1.0;
  double x_max = 1.0;
  double y_min = -1.0;
  double y_max = 1.0;
  std::vector<PlotPolyline> polylines;
  std::vector<PlotMarker> markers;
  std::vector<PlotArrow> arrows;
};

struct ToolResult {
  bool ok = false;
  std::string error;
  std::string tool_id;
  std::string summary;
  double elapsed_ms = 0.0;
  nlohmann::json payload = nlohmann::json::object();
  std::vector<Plot2DScene> scenes;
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
};

// ---------------------------------------------------------------------------
// JSON Serialization Helpers (shared by iOS bridge, CLI, DAO, and tests)
// ---------------------------------------------------------------------------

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

inline nlohmann::json to_json(const Plot2DScene& sc) {
  nlohmann::json pls = nlohmann::json::array();
  for (const auto& p : sc.polylines) pls.push_back(to_json(p));
  nlohmann::json mks = nlohmann::json::array();
  for (const auto& m : sc.markers) mks.push_back(to_json(m));
  nlohmann::json ars = nlohmann::json::array();
  for (const auto& a : sc.arrows) ars.push_back(to_json(a));
  return {
      {"id", sc.id},
      {"title", sc.title},
      {"x_label", sc.x_label},
      {"y_label", sc.y_label},
      {"x_min", sc.x_min},
      {"x_max", sc.x_max},
      {"y_min", sc.y_min},
      {"y_max", sc.y_max},
      {"polylines", std::move(pls)},
      {"markers", std::move(mks)},
      {"arrows", std::move(ars)},
  };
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
  };
}

}  // namespace tvb::workbench
