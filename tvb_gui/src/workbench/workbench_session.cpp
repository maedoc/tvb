#include "workbench_session.hpp"

#include "dyn_tools.hpp"
#include "fit_tools.hpp"

#include <chrono>

namespace tvb::workbench {

using Clock = std::chrono::steady_clock;

WorkbenchSession::WorkbenchSession() {
  register_builtin_tools();
  register_builtin_workflows();
}

void WorkbenchSession::register_builtin_tools() {
  register_tool(spec_phase_plane_2d(),
                [](const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_phase_plane_2d(p);
                });
  register_tool(spec_continue_1d(),
                [](const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_continue_1d(p);
                });
  register_tool(spec_continue_codim2(),
                [](const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_continue_codim2(p);
                });
  register_tool(spec_fit_adjoint(),
                [](const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_fit_adjoint(p, cancel);
                });
  register_tool(spec_fit_score_sweep(),
                [](const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_fit_score_sweep(p);
                });
}

void WorkbenchSession::register_builtin_workflows() {
  // 1. Montbrio-Pazo-Roxin (PRX 2015) full bifurcation map:
  //    Phase portrait -> 1D S-curve in eta -> 2D Fold/Cusp map in (eta, J)
  {
    WorkflowSpec wf;
    wf.id = "workflow.mpr_bifurcation_map";
    wf.title = "Montbrio-Pazo-Roxin Bifurcation Map";
    wf.category = "dynamics";
    wf.description =
        "Reproduces PRX 2015 Fig. 1: exact equilibria & separatrix at (eta=-5, J=15), "
        "1D S-curve continuation in eta, and 2D fold/cusp diagram in (eta, J).";
    const nlohmann::json base_p = {{"tau", 1.0}, {"I", 0.0}, {"Delta", 1.0}, {"J", 15.0}, {"eta", -5.0}};
    wf.steps = {
        {"dyn.phase_plane_2d", "Phase Portrait & Separatrix",
         {{"model", "MontbrioPazoRoxin"}, {"params", base_p},
          {"x_min", 0.0}, {"x_max", 3.5}, {"y_min", -3.0}, {"y_max", 2.0},
          {"show_separatrices", true}}},
        {"dyn.continue_1d", "1D Continuation in eta",
         {{"model", "MontbrioPazoRoxin"}, {"params", base_p},
          {"param_name", "eta"}, {"p_min", -10.0}, {"p_max", 2.0},
          {"state_var", 0}, {"continue_lc", false}}},
        {"dyn.continue_codim2", "2D Fold & Cusp Map (eta, J)",
         {{"model", "MontbrioPazoRoxin"}, {"params", base_p},
          {"param1", "eta"}, {"param2", "J"},
          {"p1_min", -10.0}, {"p1_max", 2.0}, {"p2_min", 0.0}, {"p2_max", 22.0},
          {"seed_type", "LP"}}},
    };
    register_workflow(std::move(wf));
  }

  // 2. Supercritical Hopf portrait + limit-cycle continuation
  {
    WorkflowSpec wf;
    wf.id = "workflow.hopf_portrait_and_lc";
    wf.title = "SupHopf Portrait & Limit-Cycle Continuation";
    wf.category = "dynamics";
    wf.description =
        "Traces SupHopf phase portrait and continues equilibrium + supercritical "
        "Hopf limit-cycle amplitude envelope across bifurcation parameter a.";
    wf.steps = {
        {"dyn.phase_plane_2d", "Oscillatory Phase Portrait (a=0.25)",
         {{"model", "SupHopf"}, {"params", {{"a", 0.25}, {"omega", 1.0}}},
          {"x_min", -1.2}, {"x_max", 1.2}, {"y_min", -1.2}, {"y_max", 1.2},
          {"orbit_seeds", nlohmann::json::array({{0.1, 0.0}, {0.9, 0.0}})}}},
        {"dyn.continue_1d", "1D Equilibrium + Limit-Cycle Branch",
         {{"model", "SupHopf"}, {"params", {{"a", -0.2}, {"omega", 1.0}}},
          {"param_name", "a"}, {"p_min", -0.8}, {"p_max", 0.8},
          {"state_var", 0}, {"continue_lc", true}}},
    };
    register_workflow(std::move(wf));
  }

  // 3. Coarse SIMD sweep warm-start -> reverse-mode adjoint gradient refinement
  {
    WorkflowSpec wf;
    wf.id = "workflow.sweep_to_adjoint_fit";
    wf.title = "Sweep Warm-Start -> Adjoint Fit";
    wf.category = "fit";
    wf.description =
        "Scans parameter space via SIMD sweep, ranks basins under the exact "
        "FitTarget objective, and refines the best candidate via reverse-mode adjoints.";
    wf.steps = {
        {"fit.score_sweep", "Coarse SIMD Sweep Scoring",
         {{"model", "Generic2dOscillator"}, {"param_path", "model.I"},
          {"p_min", -1.0}, {"p_max", 1.0}, {"n_grid", 12}, {"true_val", 0.35}}},
        {"fit.run_adjoint", "Reverse-Mode Adjoint Refinement",
         {{"model", "Generic2dOscillator"}, {"target_kind", "trajectory"},
          {"n_iters", 25}, {"lr", 0.15},
          {"fit_params", nlohmann::json::array({{{"path", "model.I"}, {"init", 0.0}, {"lo", -1.5}, {"hi", 1.5}}})},
          {"true_params", {{"model.I", 0.35}}}}},
    };
    register_workflow(std::move(wf));
  }
}

void WorkbenchSession::register_tool(ToolSpec spec, ToolFn fn) {
  const auto it = tool_index_.find(spec.id);
  if (it != tool_index_.end()) {
    tool_specs_[it->second] = std::move(spec);
    tool_fns_[it->second] = std::move(fn);
    return;
  }
  const size_t idx = tool_specs_.size();
  tool_index_[spec.id] = idx;
  tool_specs_.push_back(std::move(spec));
  tool_fns_.push_back(std::move(fn));
}

void WorkbenchSession::register_workflow(WorkflowSpec spec) {
  const auto it = workflow_index_.find(spec.id);
  if (it != workflow_index_.end()) {
    workflow_specs_[it->second] = std::move(spec);
    return;
  }
  const size_t idx = workflow_specs_.size();
  workflow_index_[spec.id] = idx;
  workflow_specs_.push_back(std::move(spec));
}

std::vector<ToolSpec> WorkbenchSession::list_tools(const std::string& category_filter) const {
  if (category_filter.empty()) return tool_specs_;
  std::vector<ToolSpec> out;
  for (const auto& s : tool_specs_) {
    if (s.category == category_filter) out.push_back(s);
  }
  return out;
}

std::vector<WorkflowSpec> WorkbenchSession::list_workflows(const std::string& category_filter) const {
  if (category_filter.empty()) return workflow_specs_;
  std::vector<WorkflowSpec> out;
  for (const auto& w : workflow_specs_) {
    if (w.category == category_filter) out.push_back(w);
  }
  return out;
}

const ToolSpec* WorkbenchSession::find_tool(const std::string& tool_id) const {
  const auto it = tool_index_.find(tool_id);
  return (it == tool_index_.end()) ? nullptr : &tool_specs_[it->second];
}

const WorkflowSpec* WorkbenchSession::find_workflow(const std::string& workflow_id) const {
  const auto it = workflow_index_.find(workflow_id);
  return (it == workflow_index_.end()) ? nullptr : &workflow_specs_[it->second];
}

ToolResult WorkbenchSession::invoke_tool(const std::string& tool_id,
                                         const nlohmann::json& params,
                                         const std::atomic<bool>* cancel_flag) const {
  const auto it = tool_index_.find(tool_id);
  if (it == tool_index_.end()) {
    ToolResult err;
    err.ok = false;
    err.tool_id = tool_id;
    err.error = "Unknown workbench tool '" + tool_id + "'";
    return err;
  }
  return tool_fns_[it->second](params.is_object() ? params : nlohmann::json::object(), cancel_flag);
}

WorkflowResult WorkbenchSession::run_workflow(const std::string& workflow_id,
                                              const nlohmann::json& overrides,
                                              const std::atomic<bool>* cancel_flag) const {
  const auto t0 = Clock::now();
  WorkflowResult wr;
  wr.workflow_id = workflow_id;
  const WorkflowSpec* wf = find_workflow(workflow_id);
  if (!wf) {
    wr.ok = false;
    wr.error = "Unknown workbench workflow '" + workflow_id + "'";
    return wr;
  }

  nlohmann::json last_payload = nlohmann::json::object();
  for (size_t i = 0; i < wf->steps.size(); ++i) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      wr.ok = false;
      wr.error = "Workflow cancelled";
      break;
    }
    const auto& step = wf->steps[i];
    nlohmann::json p = step.default_params;
    // Allow top-level overrides keyed by step index or tool_id
    if (overrides.is_object()) {
      const std::string idx_key = std::to_string(i);
      if (overrides.contains(idx_key) && overrides[idx_key].is_object()) {
        p.update(overrides[idx_key]);
      } else if (overrides.contains(step.tool_id) && overrides[step.tool_id].is_object()) {
        p.update(overrides[step.tool_id]);
      }
    }
    // Composable handoff: if previous step was fit.score_sweep and current is
    // fit.run_adjoint, automatically warm-start init from best_value!
    if (step.tool_id == "fit.run_adjoint" &&
        last_payload.contains("best_value") && last_payload.contains("param_path") &&
        p.contains("fit_params") && p["fit_params"].is_array()) {
      const std::string bpath = last_payload["param_path"].get<std::string>();
      const double bval = last_payload["best_value"].get<double>();
      for (auto& fp : p["fit_params"]) {
        if (fp.value("path", std::string()) == bpath) {
          fp["init"] = bval;
        }
      }
    }

    ToolResult sr = invoke_tool(step.tool_id, p, cancel_flag);
    for (const auto& sc : sr.scenes) wr.scenes.push_back(sc);
    last_payload = sr.payload;
    const bool step_ok = sr.ok;
    const std::string step_err = sr.error;
    wr.step_results.push_back(std::move(sr));
    if (!step_ok) {
      wr.ok = false;
      wr.error = "Step '" + step.label + "' failed: " + step_err;
      wr.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return wr;
    }
  }

  wr.ok = true;
  wr.summary = wf->title + ": completed " + std::to_string(wr.step_results.size()) + " step(s)";
  wr.payload = {{"last_step", std::move(last_payload)}};
  wr.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return wr;
}

std::string WorkbenchSession::list_tools_json(const std::string& category_filter) const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& s : list_tools(category_filter)) arr.push_back(to_json(s));
  return arr.dump();
}

std::string WorkbenchSession::list_workflows_json(const std::string& category_filter) const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& w : list_workflows(category_filter)) arr.push_back(to_json(w));
  return arr.dump();
}

std::string WorkbenchSession::invoke_tool_json(const std::string& tool_id,
                                               const std::string& params_json,
                                               const std::atomic<bool>* cancel_flag) const {
  try {
    nlohmann::json p = params_json.empty() ? nlohmann::json::object()
                                           : nlohmann::json::parse(params_json);
    return to_json(invoke_tool(tool_id, p, cancel_flag)).dump();
  } catch (const std::exception& e) {
    ToolResult err;
    err.ok = false;
    err.tool_id = tool_id;
    err.error = std::string("JSON parse error: ") + e.what();
    return to_json(err).dump();
  }
}

std::string WorkbenchSession::run_workflow_json(const std::string& workflow_id,
                                                const std::string& overrides_json,
                                                const std::atomic<bool>* cancel_flag) const {
  try {
    nlohmann::json p = overrides_json.empty() ? nlohmann::json::object()
                                              : nlohmann::json::parse(overrides_json);
    return to_json(run_workflow(workflow_id, p, cancel_flag)).dump();
  } catch (const std::exception& e) {
    WorkflowResult err;
    err.ok = false;
    err.workflow_id = workflow_id;
    err.error = std::string("JSON parse error: ") + e.what();
    return to_json(err).dump();
  }
}

WorkbenchSession& default_workbench() {
  static WorkbenchSession instance;
  return instance;
}

}  // namespace tvb::workbench
