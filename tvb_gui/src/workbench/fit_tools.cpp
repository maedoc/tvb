#include "fit_tools.hpp"

#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <tvb/sim/tvb_runner.hpp>
#include <tvb/fit/tvb_adjoint.hpp>
#include <tvb/sim/tvb_compiled_network.hpp>
#include <tvb/fit/tvb_fit_posterior.hpp>
#include <tvb/fit/tvb_fit_targets.hpp>
#include <tvb/sim/tvb_ir_specs.hpp>
#include <tvb/models/tvb_model_registry.hpp>
#include <tvb/sim/tvb_monitor_plan.hpp>
#include <tvb/fit/tvb_optim.hpp>
#include <tvb/fit/tvb_stan_laplace.hpp>
#include <tvb/fit/tvb_stan_nuts.hpp>
#include <tvb/fit/tvb_stan_pathfinder.hpp>
#include <tvb/sim/tvb_sweep.hpp>

namespace tvb::workbench {
namespace {

using Clock = std::chrono::steady_clock;

const tvb_gui::ModelCatalogEntry* find_catalog_entry_fit(const std::string& name) {
  return tvb_gui::find_model_catalog_entry(name);
}

std::vector<std::string> fit_model_names() {
  std::vector<std::string> out;
  const auto& cat = tvb_gui::builtin_model_catalog();
  out.reserve(cat.size());
  const std::vector<std::string> pref = {
      "Generic2dOscillator", "MontbrioPazoRoxin", "SupHopf", "ReducedWongWang",
      "JansenRit", "WilsonCowan", "Kuramoto", "Epileptor"};
  for (const auto& p : pref) {
    for (const auto& e : cat) {
      if (e.name == p) {
        out.push_back(e.name);
        break;
      }
    }
  }
  for (const auto& e : cat) {
    if (std::find(out.begin(), out.end(), e.name) == out.end()) out.push_back(e.name);
  }
  for (const auto& n : tvb_gui::all_model_catalog_names()) {
    if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
  }
  return out;
}

std::string map_sweep_key_to_fit_path(const std::string& raw_k,
                                      const tvb::ir::ModelInfo* mi) {
  if (raw_k.rfind("s0.param.", 0) == 0) return "model." + raw_k.substr(9);
  if (raw_k.rfind("s0.p.", 0) == 0) return "model." + raw_k.substr(5);
  if (raw_k.rfind("model.", 0) == 0) return raw_k;
  if (raw_k == "s0.intra.scale" || raw_k == "proj0.coupling.scale" ||
      raw_k == "coupling_scale" || raw_k == "s0.intra.a" || raw_k == "inter0.a") {
    return "coupling_scale";
  }
  if (raw_k == "cv") return "cv";
  if (mi) {
    for (int k = 0; k < mi->n_parm; ++k) {
      if (mi->parm_names[k] == raw_k) return "model." + raw_k;
    }
  }
  return {};
}

// Auto-resolve "model.I" default when active model has no parameter named "I"
std::string resolve_fit_param_path_for_model(const std::string& requested,
                                             const tvb::ir::ModelInfo* mi,
                                             double& io_init,
                                             double& io_lo,
                                             double& io_hi,
                                             bool has_explicit_bounds = false) {
  if (!mi || requested.rfind("model.", 0) != 0) return requested;
  const std::string pname = requested.substr(6);
  for (int k = 0; k < mi->n_parm; ++k) {
    if (mi->parm_names[k] == pname) {
      if (!has_explicit_bounds) {
        if (const auto* cat = find_catalog_entry_fit(mi->name)) {
          for (const auto& pm : cat->params) {
            if (pm.name == pname && io_lo == -2.0 && io_hi == 2.0) {
              io_lo = pm.lo;
              io_hi = pm.hi;
              io_init = pm.default_val;
            }
          }
        }
      }
      return requested;
    }
  }
  if (pname == "I" && mi->n_parm > 0) {
    std::string chosen = mi->parm_names[0];
    for (int k = 0; k < mi->n_parm; ++k) {
      const std::string cand = mi->parm_names[k];
      if (cand == "eta" || cand == "a" || cand == "w" || cand == "I_ext" || cand == "x0") {
        chosen = cand;
        break;
      }
    }
    if (!has_explicit_bounds) {
      if (const auto* cat = find_catalog_entry_fit(mi->name)) {
        for (const auto& pm : cat->params) {
          if (pm.name == chosen) {
            io_init = pm.default_val;
            io_lo = pm.lo;
            io_hi = pm.hi;
            break;
          }
        }
      }
    }
    return "model." + chosen;
  }
  return requested;
}

struct FitProblemBundle {
  std::shared_ptr<const tvb::ir::CompiledNetwork> net;
  std::shared_ptr<const tvb::ir::MonitorPlan> plan;
  const tvb::ir::ModelInfo* model_info = nullptr;
  int n_nodes = 4;
  int n_steps = 120;
  double dt = 0.5;
  int monitor_period_steps = 2;
  std::vector<float> initial_state;
};

// Build a compact compiled Mosaic network for fitting (supports either
// caller-supplied connectivity or a clean 4-node synthetic benchmark network)
FitProblemBundle build_fit_network(const nlohmann::json& req, bool use_cubic_hermite) {
  FitProblemBundle b;
  const std::string model_name = req.value("model", std::string("Generic2dOscillator"));
  b.model_info = tvb::ir::ModelRegistry::instance().find_by_name(model_name);
  if (!b.model_info) {
    throw std::invalid_argument("fit_tools: unknown model '" + model_name + "'");
  }
  const auto* cat = find_catalog_entry_fit(model_name);

  b.n_nodes = std::clamp(req.value("n_nodes", 4), 1, 128);
  b.dt = req.value("dt", 0.5);
  b.n_steps = std::clamp(req.value("n_steps", 120), 10, 20000);
  b.monitor_period_steps = std::clamp(req.value("monitor_period_steps", 2), 1, 200);

  tvb::ir::NetworkSpec net_spec;
  net_spec.coupling_schedule = tvb::ir::CouplingStageMode::OncePerStep;

  tvb::ir::SubnetSpec sn;
  sn.name = "cortex";
  sn.model_name = model_name;
  sn.model_id = b.model_info->id;
  sn.n_nodes = b.n_nodes;
  sn.n_modes = b.model_info->n_modes;
  sn.dt = b.dt;
  sn.integrator = tvb::ir::IntegratorKind::Heun;

  // Populate model parameters from catalog defaults + overrides
  sn.params.assign(static_cast<size_t>(b.n_nodes) * b.model_info->n_parm, 0.0f);
  std::vector<float> def_p(static_cast<size_t>(b.model_info->n_parm), 0.0f);
  if (cat) {
    for (int k = 0; k < b.model_info->n_parm; ++k) {
      for (const auto& pm : cat->params) {
        if (pm.name == b.model_info->parm_names[k]) {
          def_p[k] = static_cast<float>(pm.default_val);
          break;
        }
      }
    }
  }
  if (req.contains("model_params") && req["model_params"].is_object()) {
    for (int k = 0; k < b.model_info->n_parm; ++k) {
      auto it = req["model_params"].find(b.model_info->parm_names[k]);
      if (it != req["model_params"].end() && it->is_number()) {
        def_p[k] = static_cast<float>(it->get<double>());
      }
    }
  }
  for (int n = 0; n < b.n_nodes; ++n) {
    for (int k = 0; k < b.model_info->n_parm; ++k) {
      sn.params[static_cast<size_t>(n) * b.model_info->n_parm + k] = def_p[k];
    }
  }
  if (cat && !cat->default_derived.empty()) {
    sn.derived_data = cat->default_derived;
  }

  // Deterministic non-trivial initial state so gradients are informative
  const size_t state_sz = static_cast<size_t>(b.model_info->n_svar) * b.n_nodes * b.model_info->n_modes;
  b.initial_state.assign(state_sz, 0.0f);
  for (int n = 0; n < b.n_nodes; ++n) {
    b.initial_state[static_cast<size_t>(n)] = 0.15f + 0.05f * static_cast<float>(n);
  }
  if (req.contains("initial_state") && req["initial_state"].is_array() &&
      req["initial_state"].size() == state_sz) {
    for (size_t i = 0; i < state_sz; ++i) b.initial_state[i] = req["initial_state"][i].get<float>();
  }
  net_spec.subnets.push_back(std::move(sn));

  // Ring/all-to-all sparse projection when n_nodes > 1
  if (b.n_nodes > 1) {
    tvb::ir::ProjectionSpec pr;
    pr.name = "intra";
    pr.src_subnet = 0;
    pr.tgt_subnet = 0;
    tvb::ir::ChannelSpec ch;
    ch.src_cvars = {0};
    ch.tgt_cvar = 0;
    pr.channels.push_back(std::move(ch));
    pr.coupling_kind = tvb::ir::CouplingKind::Linear;
    pr.coupling_params = {static_cast<float>(req.value("coupling_a", 0.05)), 0.0f};
    pr.scale = 1.0f;
    pr.cv = static_cast<float>(req.value("cv", 4.0));
    pr.delay_interp = use_cubic_hermite ? tvb::ir::DelayInterp::CubicHermite
                                        : tvb::ir::DelayInterp::Nearest;
    pr.cv_min = static_cast<float>(req.value("cv_min", 1.0));
    pr.indptr.resize(static_cast<size_t>(b.n_nodes) + 1u, 0);
    for (int dst = 0; dst < b.n_nodes; ++dst) {
      pr.indptr[dst] = static_cast<int32_t>(pr.indices.size());
      for (int src = 0; src < b.n_nodes; ++src) {
        if (src == dst) continue;
        const float len = 10.0f + 5.0f * static_cast<float>(std::abs(dst - src));
        pr.indices.push_back(src);
        pr.weights.push_back(1.0f / static_cast<float>(b.n_nodes - 1));
        pr.lengths.push_back(len);
        const int32_t d_steps = std::max<int32_t>(
            1, static_cast<int32_t>(std::lround(len / (pr.cv * b.dt))));
        pr.idelays.push_back(d_steps);
      }
    }
    pr.indptr[b.n_nodes] = static_cast<int32_t>(pr.indices.size());
    net_spec.projections.push_back(std::move(pr));
  }

  tvb::ir::MonitorSpec ms;
  ms.kind = tvb::ir::MonitorKind::TemporalAverage;
  ms.scope = tvb::ir::MonitorScope::Global;
  ms.subnet_idx = 0;
  ms.period = b.dt * b.monitor_period_steps;
  ms.voi_indices = {0};

  b.net = tvb::ir::compile_network(net_spec);
  b.plan = tvb::ir::plan_monitors(b.net, {ms});
  return b;
}

struct FitParamDef {
  std::string path;  // "model.<name>", "coupling_scale", or "cv"
  int model_parm_idx = -1;
  int proj_idx = 0;
  double init_val = 0.0;
  double lo = -10.0;
  double hi = 10.0;
  tvb::fit::optim::BijectorSpec bijector{};
};

double inv_box_z(double theta, double lo, double hi) {
  const double span = std::max(1e-9, hi - lo);
  const double u = std::clamp((theta - lo) / span, 1e-5, 1.0 - 1e-5);
  return std::log(u / (1.0 - u));
}

double fwd_box_theta(double z, double lo, double hi, double& dtheta_dz) {
  const double s = tvb::fit::optim::sigmoid_stable(z);
  const double span = hi - lo;
  dtheta_dz = span * s * (1.0 - s);
  return lo + span * s;
}

tvb::ir::AdjointConfig make_adjoint_cfg(const FitProblemBundle& b,
                                        const std::vector<FitParamDef>& pdefs,
                                        const std::vector<double>& thetas) {
  tvb::ir::AdjointConfig cfg;
  cfg.n_steps = b.n_steps;
  cfg.burn_in_steps = 0;
  cfg.segment_length = 32;
  cfg.collect_outputs = true;
  cfg.collect_final_states = false;
  cfg.initial_states = {b.initial_state};
  cfg.want_grad_initial_states = false;
  cfg.want_grad_subnet_params = true;
  cfg.want_grad_coupling_scale = true;
  cfg.want_grad_proj_cv = true;
  cfg.want_grad_coupling_params = false;
  cfg.want_grad_proj_weights = false;
  cfg.want_grad_proj_lengths = false;
  cfg.want_grad_monitor_params = false;
  cfg.want_grad_stim_scales = false;
  cfg.want_grad_neural_ode_weights = false;

  for (size_t i = 0; i < pdefs.size(); ++i) {
    const auto& pd = pdefs[i];
    tvb::ir::SweepOverrideSpec ov;
    ov.values = {static_cast<float>(thetas[i])};
    if (pd.path == "coupling_scale") {
      ov.target = tvb::ir::OverrideTarget::CouplingScale;
      ov.index = pd.proj_idx;
      cfg.overrides.push_back(std::move(ov));
    } else if (pd.path == "cv") {
      ov.target = tvb::ir::OverrideTarget::ProjectionCv;
      ov.index = pd.proj_idx;
      cfg.overrides.push_back(std::move(ov));
    } else if (pd.model_parm_idx >= 0) {
      ov.target = tvb::ir::OverrideTarget::SubnetParam;
      ov.index = 0;
      ov.param_idx = pd.model_parm_idx;
      ov.node_idx = -1;  // broadcast across subnet nodes
      cfg.overrides.push_back(std::move(ov));
    }
  }
  return cfg;
}

void load_and_align_target_timeseries(const WorkbenchContext& ctx,
                                      const std::string& ts_gid,
                                      FitProblemBundle& b,
                                      std::vector<double>& target_raw,
                                      std::vector<size_t>& target_shape,
                                      std::vector<double>* target_times,
                                      const char* caller_name) {
  if (ts_gid.empty()) return;
  if (!ctx.dao) {
    throw std::runtime_error(std::string(caller_name) + ": target_ts_gid requires ProjectDAO");
  }
  auto ts = ctx.dao->load_timeseries(ts_gid);
  if (!ts) {
    throw std::runtime_error(std::string(caller_name) + ": could not load target TimeSeries " + ts_gid);
  }
  const int64_t T = ts->shape.size() >= 1 ? ts->shape[0] : 0;
  const int64_t V = ts->shape.size() >= 2 ? ts->shape[1] : 1;
  const int64_t S = ts->shape.size() >= 3 ? ts->shape[2] : b.n_nodes;
  const int64_t M = ts->shape.size() >= 4 ? ts->shape[3] : 1;
  if (T < 4 || ts->data.empty()) {
    throw std::invalid_argument(std::string(caller_name) + ": target TimeSeries " + ts_gid +
                                " has fewer than 4 samples");
  }
  if (S < b.n_nodes) {
    throw std::invalid_argument(std::string(caller_name) + ": target TimeSeries spatial dim (" +
                                std::to_string(S) + ") < network nodes (" +
                                std::to_string(b.n_nodes) + ")");
  }

  const int monitor_istep =
      (b.plan && !b.plan->monitors.empty())
          ? std::max(1, b.plan->monitors[0].istep *
                            static_cast<int>(std::max<uint32_t>(1u, b.plan->monitors[0].cadence_K)))
          : 1;
  const int64_t target_steps = std::max<int64_t>(1, b.n_steps / monitor_istep);
  if (T < target_steps) {
    b.n_steps = std::max(1, static_cast<int>(T * monitor_istep));
  }

  auto probe = tvb::ir::run_adjoint(b.net, b.plan, make_adjoint_cfg(b, {}, {}));
  if (probe.outputs.empty()) {
    throw std::runtime_error(std::string(caller_name) + ": forward probe produced no monitor outputs");
  }
  const int n_emit = probe.outputs[0].n_emit;
  const int n_voi = probe.outputs[0].n_voi;
  const int n_sp = probe.outputs[0].n_space;
  const int n_md = probe.outputs[0].n_modes;
  if (T < n_emit || V < n_voi || S < n_sp || M < n_md) {
    throw std::invalid_argument(std::string(caller_name) + ": target TimeSeries " + ts_gid +
                                " shape incompatible with monitor output");
  }
  target_raw.resize(static_cast<size_t>(n_emit) * n_voi * n_sp * n_md, 0.0);
  for (int t = 0; t < n_emit; ++t) {
    for (int v = 0; v < n_voi; ++v) {
      for (int s = 0; s < n_sp; ++s) {
        for (int m = 0; m < n_md; ++m) {
          const size_t src_i = static_cast<size_t>(((t * V + v) * S + s) * M + m);
          const size_t dst_i = static_cast<size_t>(((t * n_voi + v) * n_sp + s) * n_md + m);
          if (src_i < ts->data.size()) target_raw[dst_i] = static_cast<double>(ts->data[src_i]);
        }
      }
    }
  }
  target_shape = {static_cast<size_t>(n_emit), static_cast<size_t>(n_voi),
                  static_cast<size_t>(n_sp), static_cast<size_t>(n_md)};
  if (target_times) {
    *target_times = probe.outputs[0].times;
  }
}

std::vector<FitParamDef> parse_fit_params(const nlohmann::json& req,
                                          const tvb::ir::ModelInfo& mi) {
  std::vector<FitParamDef> pdefs;
  auto add_one = [&](const nlohmann::json& pj) {
    FitParamDef pd;
    pd.path = pj.value("path", std::string("model.a"));
    pd.init_val = pj.value("init", 0.0);
    pd.lo = pj.value("lo", -5.0);
    pd.hi = pj.value("hi", 5.0);
    if (!std::isfinite(pd.lo) || !std::isfinite(pd.hi) || !std::isfinite(pd.init_val)) {
      throw std::invalid_argument("fit_params bounds and init must be finite for '" + pd.path + "'");
    }
    if (pd.lo > pd.hi) std::swap(pd.lo, pd.hi);
    if (pd.hi - pd.lo < 1e-5) pd.hi = pd.lo + 1.0;
    const double eps = std::min(1e-3, 0.1 * (pd.hi - pd.lo));
    pd.init_val = std::clamp(pd.init_val, pd.lo + eps, pd.hi - eps);
    pd.proj_idx = pj.value("proj", 0);
    if (pd.path.rfind("model.", 0) == 0) {
      const std::string pname = pd.path.substr(6);
      for (int k = 0; k < mi.n_parm; ++k) {
        if (mi.parm_names[k] == pname) {
          pd.model_parm_idx = k;
          break;
        }
      }
      if (pd.model_parm_idx < 0) {
        throw std::invalid_argument("Unknown fit model parameter '" + pname + "'");
      }
    } else if (pd.path != "coupling_scale" && pd.path != "cv") {
      throw std::invalid_argument("Unsupported fit parameter path '" + pd.path + "'");
    }
    pdefs.push_back(std::move(pd));
  };

  if (req.contains("fit_params") && req["fit_params"].is_array() && !req["fit_params"].empty()) {
    for (const auto& pj : req["fit_params"]) add_one(pj);
  } else {
    // Sensible default for Generic2dOscillator quick demo
    add_one({{"path", "model.I"}, {"init", -0.2}, {"lo", -2.0}, {"hi", 2.0}});
  }
  return pdefs;
}

}  // namespace

ToolSpec spec_fit_adjoint() {
  ToolSpec s;
  s.id = "fit.run_adjoint";
  s.title = "Reverse-Mode Adjoint Fit";
  s.category = "fit";
  s.description =
      "Optimize model parameters, coupling scale, or C1 CubicHermite conduction "
      "velocity against waveform or FC/PSD targets using C++17 reverse-mode adjoints + CppAdamW.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config (optional)", ParamKind::DatatypeRef, "Project MosaicConfig GID (empty = synthetic benchmark)", "", 0, 0, false, {}, "MosaicConfig"},
      {"target_ts_gid", "Target TimeSeries (optional)", ParamKind::DatatypeRef, "Empirical/target TimeSeries GID to fit", "", 0, 0, false, {}, "TimeSeries"},
      {"param_space", "Parameter Space (optional)", ParamKind::DatatypeRef, "Optional ParameterSpace seeding fit parameter path & bounds", "", 0, 0, false, {}, "ParameterSpace"},
      {"warm_start", "Fit Warm-Start (optional)", ParamKind::DatatypeRef, "Optional FitWarmStart from fit.score_sweep seeding init & bounds", "", 0, 0, false, {}, "FitWarmStart"},
      {"model", "Model (standalone)", ParamKind::Enum, "TVB neural mass model name when no Mosaic GID is set", "Generic2dOscillator", 0, 0, false, fit_model_names(), ""},
      {"target_kind", "Target Kind", ParamKind::Enum, "Differentiable objective type", "trajectory", 0, 0, false, {"trajectory", "fc", "psd_log", "var"}, ""},
      {"param_path", "Quick Fit Param", ParamKind::String, "Parameter path (e.g. model.I, coupling_scale, cv)", "model.I", 0, 0, false, {}, ""},
      {"n_iters", "Iterations", ParamKind::Int, "CppAdamW optimization steps", 30, 5, 500, true, {}, ""},
      {"lr", "Learning Rate", ParamKind::Float, "AdamW step size", 0.12, 1e-4, 2.0, true, {}, ""},
      {"save_fitted_mosaic", "Save Fitted Mosaic", ParamKind::Bool, "Store updated MosaicConfig in ProjectDAO", true, 0, 1, false, {}, ""},
  };
  return s;
}

ToolSpec spec_fit_score_sweep() {
  ToolSpec s;
  s.id = "fit.score_sweep";
  s.title = "Score Sweep for Fit Warm-Start";
  s.category = "fit";
  s.description =
      "Run a coarse SIMD sweep and rank parameter candidates under the exact "
      "differentiable FitTarget objective via score_targets_on_sweep.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Config (optional)", ParamKind::DatatypeRef, "Optional MosaicConfig GID (empty = standalone model)", "", 0, 0, false, {}, "MosaicConfig"},
      {"target_ts_gid", "Target TimeSeries (optional)", ParamKind::DatatypeRef, "Optional target TimeSeries GID", "", 0, 0, false, {}, "TimeSeries"},
      {"param_space", "Parameter Space (optional)", ParamKind::DatatypeRef, "Optional ParameterSpace seeding sweep parameter & bounds", "", 0, 0, false, {}, "ParameterSpace"},
      {"model", "Model", ParamKind::Enum, "TVB neural mass model name when no Mosaic GID is set", "Generic2dOscillator", 0, 0, false, fit_model_names(), ""},
      {"param_path", "Sweep Parameter", ParamKind::String, "Parameter path (e.g. model.I, model.eta, coupling_scale)", "model.I", 0, 0, false, {}, ""},
      {"p_min", "Min", ParamKind::Float, "Grid start", -1.5, -10.0, 10.0, true, {}, ""},
      {"p_max", "Max", ParamKind::Float, "Grid end", 1.5, -10.0, 10.0, true, {}, ""},
      {"n_grid", "Grid Points", ParamKind::Int, "Number of sweep points", 16, 4, 256, true, {}, ""},
  };
  return s;
}

ToolResult run_fit_adjoint(const WorkbenchContext& ctx,
                           const nlohmann::json& req,
                           const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "fit.run_adjoint";
  try {
    bool needs_cubic = false;
    if (req.contains("fit_params") && req["fit_params"].is_array() && !req["fit_params"].empty()) {
      for (const auto& pj : req["fit_params"]) {
        if (pj.value("path", std::string()) == "cv") needs_cubic = true;
      }
    } else {
      const std::string pp_req = req.value("param_path", std::string());
      if (pp_req == "cv") {
        needs_cubic = true;
      } else if (pp_req.empty() || pp_req == "model.I") {
        if (req.contains("warm_start") && req["warm_start"].is_object() &&
            req["warm_start"].value("param_path", std::string()) == "cv") {
          needs_cubic = true;
        } else if (req.contains("param_space") && req["param_space"].is_object() &&
                   req["param_space"].contains("axes") && req["param_space"]["axes"].is_array() &&
                   !req["param_space"]["axes"].empty() &&
                   req["param_space"]["axes"][0].value("key", std::string()) == "cv") {
          needs_cubic = true;
        }
      }
    }

    // Check if caller requested a ProjectDAO-backed Mosaic + optional TimeSeries target
    FitProblemBundle b;
    std::optional<tvb_gui::MosaicConfigData> dao_mosaic;
    std::string dao_mos_gid = req.value("mosaic_gid", std::string());
    if (dao_mos_gid.empty() && req.contains("warm_start") && req["warm_start"].is_object()) {
      dao_mos_gid = req["warm_start"].value("mosaic_gid", std::string());
    }
    if (dao_mos_gid.empty() && req.contains("param_space") && req["param_space"].is_object()) {
      dao_mos_gid = req["param_space"].value("mosaic_gid", std::string());
    }
    std::string dao_ts_gid = req.value("target_ts_gid", std::string());
    if (dao_ts_gid.empty() && req.contains("warm_start") && req["warm_start"].is_object()) {
      dao_ts_gid = req["warm_start"].value("target_ts_gid", std::string());
    }
    std::optional<tvb_gui::ConnectivityData> dao_conn;
    std::vector<double> target_raw;
    std::vector<size_t> target_shape;
    std::vector<double> target_times;

    if (ctx.dao && ctx.project_id > 0 && !dao_mos_gid.empty()) {
      dao_mosaic = ctx.dao->load_mosaic(dao_mos_gid);
      if (!dao_mosaic || dao_mosaic->subnets.empty()) {
        throw std::runtime_error("fit.run_adjoint: could not load MosaicConfig " + dao_mos_gid);
      }
      std::string cgid = req.value("conn_gid", std::string());
      if (cgid.empty() && !dao_mosaic->connectivity_gid.is_null()) cgid = dao_mosaic->connectivity_gid.str();
      if (cgid.empty()) {
        auto crecs = ctx.dao->list_datatypes(ctx.project_id, "Connectivity");
        if (!crecs.empty()) cgid = crecs.front().gid;
      }
      dao_conn = ctx.dao->load_connectivity(cgid);
      if (!dao_conn) throw std::runtime_error("fit.run_adjoint: could not load Connectivity " + cgid);

      std::string lerr;
      auto lowered = dao_mosaic->lower_to_ir(*dao_conn, nullptr, nullptr, nullptr, nullptr, &lerr);
      if (!lowered) throw std::runtime_error("fit.run_adjoint: lower_to_ir failed: " + lerr);
      if (needs_cubic) {
        for (auto& pr : lowered->net.projections) {
          pr.delay_interp = tvb::ir::DelayInterp::CubicHermite;
          if (pr.cv_min <= 0.0f) pr.cv_min = std::max(0.5f, pr.cv * 0.25f);
        }
        lowered->compiled_net = tvb::ir::compile_network(lowered->net);
        lowered->monitor_plan = tvb::ir::plan_monitors(lowered->compiled_net, lowered->mons);
      }
      b.net = lowered->compiled_net;
      b.plan = lowered->monitor_plan;
      b.model_info = tvb::ir::ModelRegistry::instance().find_by_name(dao_mosaic->subnets[0].model_name);
      b.n_nodes = static_cast<int>(dao_mosaic->subnets[0].node_indices.empty()
                                       ? dao_conn->number_of_regions
                                       : dao_mosaic->subnets[0].node_indices.size());
      b.dt = lowered->master_dt;
      b.n_steps = std::min(lowered->total_steps, std::clamp(req.value("max_steps", 400), 10, 20000));
      const size_t st_sz = static_cast<size_t>(b.model_info->n_svar) * b.n_nodes * b.model_info->n_modes;
      b.initial_state.assign(st_sz, 0.0f);
      for (int n = 0; n < b.n_nodes; ++n) b.initial_state[static_cast<size_t>(n)] = 0.1f;
    } else {
      nlohmann::json stand_req = req;
      if (stand_req.contains("warm_start") && stand_req["warm_start"].is_object() &&
          stand_req["warm_start"].contains("model") && stand_req["warm_start"]["model"].is_string()) {
        const std::string ws_model = stand_req["warm_start"]["model"].get<std::string>();
        const std::string req_model =
            (stand_req.contains("model") && stand_req["model"].is_string())
                ? stand_req["model"].get<std::string>()
                : std::string();
        if (!ws_model.empty() && (req_model.empty() || req_model == "Generic2dOscillator")) {
          stand_req["model"] = ws_model;
        }
      }
      b = build_fit_network(stand_req, needs_cubic);
    }

    if (!dao_ts_gid.empty()) {
      load_and_align_target_timeseries(
          ctx, dao_ts_gid, b, target_raw, target_shape, &target_times, "fit.run_adjoint");
    }

    // Allow shorthand param_path, FitWarmStart, or ParameterSpace axis[0] when fit_params isn't explicit
    nlohmann::json eff_req = req;
    const bool has_explicit_fit_params =
        eff_req.contains("fit_params") && eff_req["fit_params"].is_array() && !eff_req["fit_params"].empty();
    if (!has_explicit_fit_params) {
      std::string pp = eff_req.value("param_path", std::string("model.I"));
      double init_v = 0.0, lo = -2.0, hi = 2.0;
      bool seeded_from_ws = false;
      if (eff_req.contains("warm_start") && eff_req["warm_start"].is_object() &&
          (pp.empty() || pp == "model.I")) {
        const auto& ws = eff_req["warm_start"];
        const std::string wsp = ws.value("param_path", std::string());
        const std::string mapped = map_sweep_key_to_fit_path(wsp, b.model_info);
        if (!mapped.empty()) {
          pp = mapped;
          lo = ws.value("lo", lo);
          hi = ws.value("hi", hi);
          if (!std::isfinite(lo) || !std::isfinite(hi)) {
            throw std::invalid_argument("fit.run_adjoint: warm_start bounds must be finite");
          }
          if (lo > hi) std::swap(lo, hi);
          if (hi - lo < 1e-5) hi = lo + 1.0;
          double best_v = ws.value("best_value", 0.5 * (lo + hi));
          if (!std::isfinite(best_v)) best_v = 0.5 * (lo + hi);
          const double eps = std::min(1e-4, 0.1 * (hi - lo));
          init_v = std::clamp(best_v, lo + eps, hi - eps);
          seeded_from_ws = true;
        }
      }
      bool seeded_from_ps = false;
      if (!seeded_from_ws && (pp.empty() || pp == "model.I") &&
          eff_req.contains("param_space") && eff_req["param_space"].is_object() &&
          eff_req["param_space"].contains("axes") && eff_req["param_space"]["axes"].is_array() &&
          !eff_req["param_space"]["axes"].empty()) {
        const auto& ax0 = eff_req["param_space"]["axes"][0];
        const std::string raw_k = ax0.value("key", std::string());
        const std::string mapped_path = map_sweep_key_to_fit_path(raw_k, b.model_info);
        if (!mapped_path.empty()) {
          pp = mapped_path;
          lo = ax0.value("lo", lo);
          hi = ax0.value("hi", hi);
          if (!std::isfinite(lo) || !std::isfinite(hi)) {
            throw std::invalid_argument("fit.run_adjoint: param_space bounds must be finite");
          }
          if (lo > hi) std::swap(lo, hi);
          if (hi - lo < 1e-5) hi = lo + 1.0;
          init_v = 0.5 * (lo + hi);
          seeded_from_ps = true;
        }
      }
      if (!seeded_from_ws && !seeded_from_ps) {
        if (pp == "coupling_scale") {
          init_v = 1.0; lo = 0.05; hi = 3.0;
        } else if (pp == "cv") {
          init_v = 4.0; lo = 1.0; hi = 20.0;
        } else {
          pp = resolve_fit_param_path_for_model(pp, b.model_info, init_v, lo, hi);
        }
      }
      if (!pp.empty()) {
        eff_req["fit_params"] = nlohmann::json::array({{{"path", pp}, {"init", init_v}, {"lo", lo}, {"hi", hi}}});
      }
    }
    auto pdefs = parse_fit_params(eff_req, *b.model_info);
    for (const auto& pd : pdefs) {
      if ((pd.path == "coupling_scale" || pd.path == "cv") &&
          (!b.net || b.net->projections.empty())) {
        throw std::invalid_argument("fit.run_adjoint: parameter '" + pd.path +
                                    "' requires a network with projections (n_nodes > 1)");
      }
    }

    const std::string target_kind = req.value("target_kind", std::string("trajectory"));
    const int n_iters = std::clamp(req.value("n_iters", 30), 1, 1000);
    const double lr = req.value("lr", 0.12);

    // Build target (DAO TimeSeries, caller-supplied target_data, or synthetic ground truth)
    std::vector<tvb::fit::optim::FitTargetVariant> targets;

    if (!target_raw.empty() && !target_shape.empty()) {
      // Already populated from DAO TimeSeries
    } else if (req.contains("target_data") && req["target_data"].is_array() &&
               req.contains("target_shape") && req["target_shape"].is_array()) {
      for (const auto& v : req["target_data"]) target_raw.push_back(v.get<double>());
      for (const auto& s : req["target_shape"]) target_shape.push_back(s.get<size_t>());
    } else {
      // Synthetic empirical recording from true_params (default: offset from init)
      std::vector<double> true_thetas(pdefs.size(), 0.0);
      for (size_t i = 0; i < pdefs.size(); ++i) {
        const double eps = std::min(1e-3, 0.1 * (pdefs[i].hi - pdefs[i].lo));
        true_thetas[i] = std::clamp(pdefs[i].init_val + 0.4, pdefs[i].lo + eps, pdefs[i].hi - eps);
        if (req.contains("true_params") && req["true_params"].is_object()) {
          auto it = req["true_params"].find(pdefs[i].path);
          if (it != req["true_params"].end() && it->is_number() &&
              std::isfinite(it->get<double>())) {
            true_thetas[i] = it->get<double>();
          }
        }
      }
      auto gt_cfg = make_adjoint_cfg(b, pdefs, true_thetas);
      auto gt_res = tvb::ir::run_adjoint(b.net, b.plan, gt_cfg);
      if (gt_res.outputs.empty()) {
        throw std::runtime_error("fit.run_adjoint: ground-truth forward rollout produced no outputs");
      }
      const auto& out0 = gt_res.outputs[0];
      target_raw.assign(out0.data.begin(), out0.data.end());
      target_shape = {static_cast<size_t>(out0.n_emit),
                      static_cast<size_t>(out0.n_voi),
                      static_cast<size_t>(out0.n_space),
                      static_cast<size_t>(out0.n_modes)};
      target_times = out0.times;
    }

    if (target_kind == "trajectory") {
      tvb::fit::feat::TrajectoryTargetSpec ts;
      ts.monitor_idx = 0;
      ts.target_data = target_raw;
      ts.target_shape = target_shape;
      ts.loss = tvb::fit::feat::LossKind::Mse;
      ts.weight = 1.0;
      targets.push_back(std::move(ts));
    } else {
      tvb::fit::feat::FeatureTargetSpec fs;
      fs.monitor_idx = 0;
      fs.feature = target_kind;
      fs.loss = tvb::fit::feat::LossKind::Mse;
      fs.weight = 1.0;
      // Extract feature target value from the raw reference recording
      std::vector<float> ref_f(target_raw.begin(), target_raw.end());
      const double* times_ptr = target_times.empty() ? nullptr : target_times.data();
      auto extr = tvb::fit::feat::extract_feature_target(
          fs, times_ptr, target_times.size(), ref_f.data(), target_shape);
      fs.target_value = extr.features;
      fs.target_shape = extr.shape;
      targets.push_back(std::move(fs));
    }

    // Initialize unconstrained z via box bijector
    std::vector<double> z0(pdefs.size(), 0.0);
    for (size_t i = 0; i < pdefs.size(); ++i) {
      z0[i] = inv_box_z(pdefs[i].init_val, pdefs[i].lo, pdefs[i].hi);
    }

    tvb::fit::optim::CppAdamW opt(z0, lr, 0.9, 0.999, 1e-8, 0.0, 5.0,
                                  /*warmup=*/0, static_cast<uint64_t>(n_iters));

    std::vector<double> loss_hist;
    std::vector<double> grad_hist;
    std::vector<double> iters_x;
    loss_hist.reserve(static_cast<size_t>(n_iters));
    grad_hist.reserve(static_cast<size_t>(n_iters));
    iters_x.reserve(static_cast<size_t>(n_iters));

    double best_loss = std::numeric_limits<double>::infinity();
    std::vector<double> best_thetas(pdefs.size(), 0.0);

    for (int it = 0; it < n_iters; ++it) {
      if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) break;

      const auto& z = opt.params();
      std::vector<double> thetas(pdefs.size(), 0.0);
      std::vector<double> dtheta_dz(pdefs.size(), 1.0);
      for (size_t i = 0; i < pdefs.size(); ++i) {
        thetas[i] = fwd_box_theta(z[i], pdefs[i].lo, pdefs[i].hi, dtheta_dz[i]);
      }

      tvb::fit::optim::FusedAdjointSeedTask task;
      task.config = make_adjoint_cfg(b, pdefs, thetas);
      tvb::fit::optim::AdjointBatchConfig bcfg;
      bcfg.max_workers = 1;

      auto eval = tvb::fit::optim::run_fused_adjoint_targets(
          b.net, b.plan, {task}, targets, /*compute_grad=*/true, bcfg, cancel_flag);

      const double loss = eval.data_loss;
      loss_hist.push_back(loss);
      iters_x.push_back(static_cast<double>(it));
      if (loss < best_loss) {
        best_loss = loss;
        best_thetas = thetas;
      }

      const auto& ar = eval.seed_results[0];
      std::vector<double> gz(pdefs.size(), 0.0);
      for (size_t i = 0; i < pdefs.size(); ++i) {
        double g_theta = 0.0;
        if (pdefs[i].path == "coupling_scale" &&
            static_cast<size_t>(pdefs[i].proj_idx) < ar.grad_coupling_scale.size()) {
          g_theta = ar.grad_coupling_scale[static_cast<size_t>(pdefs[i].proj_idx)];
        } else if (pdefs[i].path == "cv" &&
                   static_cast<size_t>(pdefs[i].proj_idx) < ar.grad_proj_cv.size()) {
          g_theta = ar.grad_proj_cv[static_cast<size_t>(pdefs[i].proj_idx)];
        } else if (pdefs[i].model_parm_idx >= 0 && !ar.grad_subnet_params.empty()) {
          // Sum per-node parameter gradients for broadcast parameter
          const auto& gp = ar.grad_subnet_params[0];
          const int np = b.model_info->n_parm;
          for (int n = 0; n < b.n_nodes; ++n) {
            const size_t idx = static_cast<size_t>(n) * np + pdefs[i].model_parm_idx;
            if (idx < gp.size()) g_theta += gp[idx];
          }
        }
        gz[i] = g_theta * dtheta_dz[i];
      }

      auto [gnorm, eff_lr] = opt.step_raw(gz.data(), gz.size());
      (void)eff_lr;
      grad_hist.push_back(gnorm);
    }

    nlohmann::json fitted_obj = nlohmann::json::object();
    for (size_t i = 0; i < pdefs.size(); ++i) {
      fitted_obj[pdefs[i].path] = best_thetas[i];
    }

    // If DAO-backed and save_fitted_mosaic is enabled, store updated MosaicConfig with provenance
    if (dao_mosaic && ctx.dao && ctx.project_id > 0 && req.value("save_fitted_mosaic", true)) {
      auto fitted_mos = *dao_mosaic;
      fitted_mos.gid = tvb_gui::Uuid::generate();
      fitted_mos.title = dao_mosaic->title + "_fitted";
      for (size_t i = 0; i < pdefs.size(); ++i) {
        if (pdefs[i].path.rfind("model.", 0) == 0 && !fitted_mos.subnets.empty()) {
          fitted_mos.subnets[0].model_params[pdefs[i].path.substr(6)] = best_thetas[i];
        } else if (pdefs[i].path == "coupling_scale") {
          if (pdefs[i].proj_idx >= 0) {
            const size_t pi = static_cast<size_t>(pdefs[i].proj_idx);
            if (pi < fitted_mos.subnets.size()) {
              fitted_mos.subnets[pi].intra_scale = best_thetas[i];
            } else if (pi - fitted_mos.subnets.size() < fitted_mos.inter_projections.size()) {
              fitted_mos.inter_projections[pi - fitted_mos.subnets.size()].scale = best_thetas[i];
            }
          }
        } else if (pdefs[i].path == "cv") {
          fitted_mos.conduction_speed = best_thetas[i];
        }
      }
      std::vector<std::string> inputs = {dao_mos_gid};
      if (!dao_ts_gid.empty()) inputs.push_back(dao_ts_gid);
      const int64_t op = ctx.dao->register_operation(ctx.project_id, "AdjointFit", "4-FINISHED", inputs);
      std::string serr;
      if (ctx.dao->store_mosaic(ctx.project_id, fitted_mos, dao_conn ? &(*dao_conn) : nullptr, op, inputs, &serr)) {
        res.created_gids.push_back(fitted_mos.gid.str());
        res.created_types.push_back("MosaicConfig");
        fitted_obj["saved_mosaic_gid"] = fitted_mos.gid.str();
      }
    }

    Plot2DScene scene;
    scene.id = "fit_loss";
    scene.title = "Adjoint Fit Convergence (" + target_kind + ")";
    scene.x_label = "Iteration";
    scene.y_label = "Loss";
    scene.x_min = 0.0;
    scene.x_max = std::max(1.0, static_cast<double>(loss_hist.size()));
    double ymin = best_loss, ymax = loss_hist.empty() ? 1.0 : loss_hist[0];
    for (double lv : loss_hist) {
      ymin = std::min(ymin, lv);
      ymax = std::max(ymax, lv);
    }
    scene.y_min = std::max(0.0, ymin - 0.05 * (ymax - ymin + 1e-9));
    scene.y_max = ymax + 0.08 * (ymax - ymin + 1e-9);

    PlotPolyline pl;
    pl.label = "Loss";
    pl.xs = iters_x;
    pl.ys = loss_hist;
    pl.color_rgba = 0x38BDF8FFu;
    pl.width = 2.2f;
    scene.polylines.push_back(std::move(pl));

    res.ok = true;
    char sbuf[160];
    std::snprintf(sbuf, sizeof(sbuf), "Adjoint fit (%s): loss %.4g -> %.4g (%zu iters)",
                  target_kind.c_str(), loss_hist.empty() ? 0.0 : loss_hist.front(),
                  best_loss, loss_hist.size());
    res.summary = sbuf;
    res.payload = {
        {"target_kind", target_kind},
        {"initial_loss", loss_hist.empty() ? 0.0 : loss_hist.front()},
        {"final_loss", best_loss},
        {"iterations", loss_hist.size()},
        {"fitted_params", std::move(fitted_obj)},
        {"loss_history", std::move(loss_hist)},
        {"grad_norm_history", std::move(grad_hist)},
    };
    res.scenes.push_back(std::move(scene));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolResult run_fit_score_sweep(const WorkbenchContext& ctx,
                               const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "fit.score_sweep";
  try {
    FitProblemBundle b;
    std::string dao_mos_gid = req.value("mosaic_gid", std::string());
    if (dao_mos_gid.empty() && req.contains("param_space") && req["param_space"].is_object()) {
      dao_mos_gid = req["param_space"].value("mosaic_gid", std::string());
    }
    const std::string dao_ts_gid = req.value("target_ts_gid", std::string());
    std::string model_used = req.value("model", std::string("Generic2dOscillator"));

    std::vector<double> target_raw;
    std::vector<size_t> target_shape;

    if (ctx.dao && ctx.project_id > 0 && !dao_mos_gid.empty()) {
      auto dao_mosaic = ctx.dao->load_mosaic(dao_mos_gid);
      if (!dao_mosaic || dao_mosaic->subnets.empty()) {
        throw std::runtime_error("fit.score_sweep: could not load MosaicConfig " + dao_mos_gid);
      }
      std::string cgid = req.value("conn_gid", std::string());
      if (cgid.empty() && !dao_mosaic->connectivity_gid.is_null()) cgid = dao_mosaic->connectivity_gid.str();
      if (cgid.empty()) {
        auto crecs = ctx.dao->list_datatypes(ctx.project_id, "Connectivity");
        if (!crecs.empty()) cgid = crecs.front().gid;
      }
      auto dao_conn = ctx.dao->load_connectivity(cgid);
      if (!dao_conn) throw std::runtime_error("fit.score_sweep: could not load Connectivity " + cgid);
      std::string lerr;
      auto lowered = dao_mosaic->lower_to_ir(*dao_conn, nullptr, nullptr, nullptr, nullptr, &lerr);
      if (!lowered) throw std::runtime_error("fit.score_sweep: lower_to_ir failed: " + lerr);
      b.net = lowered->compiled_net;
      b.plan = lowered->monitor_plan;
      model_used = dao_mosaic->subnets[0].model_name;
      b.model_info = tvb::ir::ModelRegistry::instance().find_by_name(model_used);
      b.n_nodes = static_cast<int>(dao_mosaic->subnets[0].node_indices.empty()
                                       ? dao_conn->number_of_regions
                                       : dao_mosaic->subnets[0].node_indices.size());
      b.dt = lowered->master_dt;
      b.n_steps = std::min(lowered->total_steps, std::clamp(req.value("max_steps", 400), 10, 20000));
      const size_t st_sz = static_cast<size_t>(b.model_info->n_svar) * b.n_nodes * b.model_info->n_modes;
      b.initial_state.assign(st_sz, 0.0f);
      for (int n = 0; n < b.n_nodes; ++n) b.initial_state[static_cast<size_t>(n)] = 0.1f;
    } else {
      b = build_fit_network(req, /*use_cubic_hermite=*/false);
      model_used = b.model_info ? b.model_info->name : model_used;
    }

    if (!dao_ts_gid.empty()) {
      load_and_align_target_timeseries(
          ctx, dao_ts_gid, b, target_raw, target_shape, nullptr, "fit.score_sweep");
    }

    std::string param_path = req.value("param_path", std::string("model.I"));
    double p_min = req.value("p_min", -1.5);
    double p_max = req.value("p_max", 1.5);
    double dummy_init = 0.5 * (p_min + p_max);

    if ((param_path.empty() || param_path == "model.I") &&
        req.contains("param_space") && req["param_space"].is_object() &&
        req["param_space"].contains("axes") && req["param_space"]["axes"].is_array() &&
        !req["param_space"]["axes"].empty()) {
      const auto& ax0 = req["param_space"]["axes"][0];
      const std::string mapped = map_sweep_key_to_fit_path(ax0.value("key", std::string()), b.model_info);
      if (!mapped.empty()) {
        param_path = mapped;
        p_min = ax0.value("lo", p_min);
        p_max = ax0.value("hi", p_max);
      }
    } else {
      const bool has_explicit_bounds =
          (req.contains("p_min") && req["p_min"].is_number()) ||
          (req.contains("p_max") && req["p_max"].is_number());
      param_path = resolve_fit_param_path_for_model(
          param_path, b.model_info, dummy_init, p_min, p_max, has_explicit_bounds);
    }
    if (!std::isfinite(p_min) || !std::isfinite(p_max)) {
      throw std::invalid_argument("fit.score_sweep: bounds must be finite");
    }
    if (p_min > p_max) std::swap(p_min, p_max);
    if (p_max - p_min < 1e-5) p_max = p_min + 1.0;

    const int n_grid = std::clamp(req.value("n_grid", 16), 2, 256);
    const int top_k = std::clamp(req.value("top_k", 3), 1, n_grid);

    int model_pidx = -1;
    if (param_path.rfind("model.", 0) == 0) {
      const std::string pname = param_path.substr(6);
      for (int k = 0; k < b.model_info->n_parm; ++k) {
        if (b.model_info->parm_names[k] == pname) {
          model_pidx = k;
          break;
        }
      }
      if (model_pidx < 0) throw std::invalid_argument("Unknown parameter '" + pname + "'");
    } else if (param_path != "coupling_scale") {
      throw std::invalid_argument("Unsupported sweep score path '" + param_path + "'");
    }
    if (param_path == "coupling_scale" && (!b.net || b.net->projections.empty())) {
      throw std::invalid_argument(
          "fit.score_sweep: coupling_scale requires a network with projections (n_nodes > 1)");
    }

    std::vector<double> grid_vals(static_cast<size_t>(n_grid), 0.0);
    std::vector<float> grid_f(static_cast<size_t>(n_grid), 0.0f);
    for (int i = 0; i < n_grid; ++i) {
      grid_vals[i] = p_min + (p_max - p_min) * i / std::max(1, n_grid - 1);
      grid_f[i] = static_cast<float>(grid_vals[i]);
    }

    tvb::fit::feat::TrajectoryTargetSpec ts;
    ts.monitor_idx = 0;
    ts.loss = tvb::fit::feat::LossKind::Mse;
    ts.weight = 1.0;
    if (!target_raw.empty() && !target_shape.empty()) {
      ts.target_data = std::move(target_raw);
      ts.target_shape = std::move(target_shape);
    } else {
      const double true_val = req.value("true_val", 0.5 * (p_min + p_max));
      FitParamDef pd;
      pd.path = param_path;
      pd.model_parm_idx = model_pidx;
      pd.lo = p_min;
      pd.hi = p_max;
      auto gt_cfg = make_adjoint_cfg(b, {pd}, {true_val});
      auto gt_res = tvb::ir::run_adjoint(b.net, b.plan, gt_cfg);
      ts.target_data.assign(gt_res.outputs[0].data.begin(), gt_res.outputs[0].data.end());
      ts.target_shape = {static_cast<size_t>(gt_res.outputs[0].n_emit),
                         static_cast<size_t>(gt_res.outputs[0].n_voi),
                         static_cast<size_t>(gt_res.outputs[0].n_space),
                         static_cast<size_t>(gt_res.outputs[0].n_modes)};
    }

    // Run SIMD Sweep with retain_traces=true
    tvb::ir::SweepConfig sc;
    sc.n_sweep = n_grid;
    sc.width = 4;
    sc.n_steps = b.n_steps;
    sc.retain_traces = true;
    sc.initial_states = {b.initial_state};
    tvb::ir::SweepOverrideSpec ov;
    if (param_path == "coupling_scale") {
      ov.target = tvb::ir::OverrideTarget::CouplingScale;
      ov.index = 0;
    } else {
      ov.target = tvb::ir::OverrideTarget::SubnetParam;
      ov.index = 0;
      ov.param_idx = model_pidx;
      ov.node_idx = -1;
    }
    ov.values = grid_f;
    sc.overrides.push_back(std::move(ov));

    tvb::ir::SweepRunner runner(b.net, b.plan, std::move(sc));
    tvb::ir::SweepResult sr = runner.run();

    auto scored = tvb::fit::optim::score_targets_on_sweep(sr, {ts});

    nlohmann::json top_candidates = nlohmann::json::array();
    for (int k = 0; k < top_k && static_cast<size_t>(k) < scored.ranking.size(); ++k) {
      const size_t idx = scored.ranking[static_cast<size_t>(k)];
      top_candidates.push_back({
          {"rank", k + 1},
          {"index", idx},
          {"param_value", grid_vals[idx]},
          {"loss", scored.data_losses[idx]},
      });
    }

    Plot2DScene scene;
    scene.id = "sweep_score";
    scene.title = "Sweep Target Landscape (" + param_path + ")";
    scene.x_label = param_path;
    scene.y_label = "Objective Loss";
    scene.x_min = p_min;
    scene.x_max = p_max;
    double ymin = scored.best_loss, ymax = scored.best_loss;
    for (double lv : scored.data_losses) {
      if (std::isfinite(lv)) {
        ymin = std::min(ymin, lv);
        ymax = std::max(ymax, lv);
      }
    }
    scene.y_min = std::max(0.0, ymin - 0.05 * (ymax - ymin + 1e-9));
    scene.y_max = ymax + 0.1 * (ymax - ymin + 1e-9);

    PlotPolyline pl;
    pl.label = "Loss";
    pl.xs = grid_vals;
    pl.ys = scored.data_losses;
    pl.color_rgba = 0x22D3EEFFu;
    pl.width = 2.0f;
    scene.polylines.push_back(std::move(pl));

    PlotMarker best_mk;
    best_mk.x = grid_vals[scored.best_index];
    best_mk.y = scored.best_loss;
    best_mk.label = "Best";
    best_mk.detail = param_path + "=" + std::to_string(best_mk.x);
    best_mk.shape = "diamond";
    best_mk.color_rgba = 0x22C55EFFu;
    best_mk.size = 8.5f;
    scene.markers.push_back(std::move(best_mk));

    res.ok = true;
    res.created_types = {"FitWarmStart"};
    res.summary = "Scored " + std::to_string(n_grid) + " sweep points; best " +
                  param_path + "=" + std::to_string(grid_vals[scored.best_index]);
    res.payload = {
        {"param_path", param_path},
        {"best_index", scored.best_index},
        {"best_value", grid_vals[scored.best_index]},
        {"best_loss", scored.best_loss},
        {"top_candidates", std::move(top_candidates)},
        {"fit_warm_start", {
            {"param_path", param_path},
            {"best_value", grid_vals[scored.best_index]},
            {"lo", p_min},
            {"hi", p_max},
            {"model", model_used},
            {"mosaic_gid", dao_mos_gid},
            {"target_ts_gid", dao_ts_gid},
        }},
    };
    res.scenes.push_back(std::move(scene));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

// ---------------------------------------------------------------------------
// P0: Bayesian Posterior Inference (Laplace, Pathfinder, NUTS, MultiStartLBFGS)
// ---------------------------------------------------------------------------

ToolSpec spec_fit_bayesian_posterior() {
  ToolSpec s;
  s.id = "fit.bayesian_posterior";
  s.title = "Bayesian Posterior Fit (Laplace/Pathfinder/NUTS)";
  s.category = "fit";
  s.description =
      "Run full Bayesian parameter inference via TVB's pure-C++17 Stan-derived "
      "Laplace, multi-path Pathfinder, adaptive NUTS HMC, or Multi-Start L-BFGS "
      "with split-Rhat, bulk/tail ESS, Pareto-k, and log-evidence diagnostics.";
  s.exec_mode = ToolExecMode::Queued;
  s.params = {
      {"mosaic_gid", "Mosaic Network (optional)", ParamKind::DatatypeRef, "Optional MosaicNetwork to infer parameters on", "", 0, 0, false, {}, "MosaicNetwork"},
      {"obs_ts_gid", "Observed TimeSeries (optional)", ParamKind::DatatypeRef, "Optional target TimeSeries (synthetic ground truth if empty)", "", 0, 0, false, {}, "TimeSeries"},
      {"model", "Model (standalone fallback)", ParamKind::Enum, "Neural mass model when unbound", "Generic2dOscillator", 0, 0, false, fit_model_names(), ""},
      {"method", "Inference Method", ParamKind::Enum, "Posterior approximation engine", "Laplace", 0, 0, false,
       {"Laplace", "Pathfinder", "NUTS", "MultiStartLBFGS"}, ""},
      {"target_kind", "Target Likelihood", ParamKind::Enum, "Observation likelihood target", "trajectory", 0, 0, false,
       {"trajectory", "fc", "mean", "std"}, ""},
      {"param0_key", "Parameter 0", ParamKind::String, "model.<name>, coupling_scale, or cv", "model.a", 0, 0, false, {}, ""},
      {"param1_key", "Parameter 1 (optional)", ParamKind::String, "Second parameter or 'none' for 1D", "coupling_scale", 0, 0, false, {}, ""},
      {"prior_family", "Prior Family", ParamKind::Enum, "Prior distribution family in constrained parameter space", "Gaussian", 0, 0, false,
       {"Gaussian", "Laplace", "RegularizedHorseshoe"}, ""},
      {"prior_sigma", "Prior Sigma", ParamKind::Float, "Standard deviation / scale multiplier", 1.5, 0.2, 10.0, true, {}, ""},
      {"n_draws", "Posterior Draws", ParamKind::Int, "Number of posterior samples to emit", 120, 20, 1000, true, {}, ""},
      {"n_chains", "Chains / Paths", ParamKind::Int, "Markov chains (NUTS) or paths (Pathfinder/Multi-Start)", 2, 1, 8, true, {}, "",
       false, "method", {"Pathfinder", "NUTS", "MultiStartLBFGS"}, false},
      {"max_iters", "Max Iters / Warmup", ParamKind::Int, "Max L-BFGS iterations or NUTS warmup steps", 35, 10, 300, true, {}, ""},
      {"seed", "Seed", ParamKind::Int, "Deterministic Philox4x32 seed", 42, 0, 1000000, true, {}, ""},
  };
  return s;
}

ToolResult run_fit_bayesian_posterior(const WorkbenchContext& ctx,
                                      const nlohmann::json& req,
                                      const std::atomic<bool>* cancel_flag) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "fit.bayesian_posterior";
  try {
    const std::string method = req.value("method", std::string("Laplace"));
    const std::string target_kind = req.value("target_kind", std::string("trajectory"));
    const std::string prior_family = req.value("prior_family", std::string("Gaussian"));
    const double prior_sigma = std::clamp(req.value("prior_sigma", 1.5), 0.2, 10.0);
    const int n_draws = std::clamp(req.value("n_draws", 120), 20, 1000);
    const int n_chains = std::clamp(req.value("n_chains", 2), 1, 8);
    const int max_iters = std::clamp(req.value("max_iters", 35), 10, 300);
    const uint64_t seed = static_cast<uint64_t>(std::max(0, req.value("seed", 42)));

    nlohmann::json net_req = req;
    if (!net_req.contains("n_nodes")) net_req["n_nodes"] = 4;
    if (!net_req.contains("n_steps")) net_req["n_steps"] = 80;
    if (!net_req.contains("dt")) net_req["dt"] = 0.5;
    if (!net_req.contains("monitor_period_steps")) net_req["monitor_period_steps"] = 2;

    std::string dao_mos_gid = req.value("mosaic_gid", std::string{});
    std::string dao_ts_gid = req.value("obs_ts_gid", std::string{});
    if (ctx.dao && !dao_mos_gid.empty()) {
      if (auto mos = ctx.dao->load_mosaic(dao_mos_gid)) {
        if (!mos->subnets.empty()) {
          net_req["model"] = mos->subnets[0].model_name;
          net_req["dt"] = mos->subnets[0].dt;
          net_req["coupling_a"] = mos->subnets[0].intra_a;
          net_req["cv"] = mos->conduction_speed;
        }
      }
    }

    auto b = build_fit_network(net_req, /*use_cubic_hermite=*/false);

    // Resolve 1 or 2 parameter slots
    std::vector<std::string> requested_keys;
    const std::string pk0 = req.value("param0_key", std::string("model.a"));
    const std::string pk1 = req.value("param1_key", std::string("coupling_scale"));
    if (!pk0.empty() && pk0 != "none") requested_keys.push_back(pk0);
    if (!pk1.empty() && pk1 != "none" && pk1 != pk0) requested_keys.push_back(pk1);
    if (requested_keys.empty()) requested_keys.push_back("coupling_scale");

    std::vector<std::string> param_names;
    std::vector<double> truth_thetas;
    std::vector<double> prior_lo, prior_hi, prior_mu;
    std::vector<tvb::fit::bayes::CppFitSlotSpec> slots;
    std::vector<tvb::fit::bayes::CppFitPriorSpec> priors;

    int z_cursor = 0;
    for (const auto& raw_key : requested_keys) {
      std::string mapped = map_sweep_key_to_fit_path(raw_key, b.model_info);
      if (mapped.empty()) mapped = raw_key;
      double init_v = 0.2, lo = -2.0, hi = 2.0;
      if (mapped == "coupling_scale") {
        init_v = 1.0; lo = 0.1; hi = 3.0;
      } else if (mapped == "cv") {
        init_v = 4.0; lo = 1.0; hi = 12.0;
      } else {
        mapped = resolve_fit_param_path_for_model(mapped, b.model_info, init_v, lo, hi, false);
      }

      tvb::fit::bayes::CppFitSlotSpec slot;
      if (mapped == "coupling_scale") {
        if (b.net->projections.empty()) continue;
        slot.kind = tvb::fit::bayes::CppFitSlotKind::ProjScale;
        slot.index = 0;
      } else if (mapped == "cv") {
        if (b.net->projections.empty()) continue;
        slot.kind = tvb::fit::bayes::CppFitSlotKind::ProjCv;
        slot.index = 0;
      } else if (mapped.rfind("model.", 0) == 0) {
        const std::string pname = mapped.substr(6);
        int pidx = -1;
        for (int k = 0; k < b.model_info->n_parm; ++k) {
          if (b.model_info->parm_names[k] == pname) {
            pidx = k;
            break;
          }
        }
        if (pidx < 0) continue;
        slot.kind = tvb::fit::bayes::CppFitSlotKind::SubnetParam;
        slot.index = 0;
        slot.sub_idx = pidx;
        slot.node_idx = -1;
      } else {
        continue;
      }
      slot.z_start = z_cursor;
      slot.z_stop = z_cursor + 1;
      slot.shape = {1};
      tvb::fit::optim::BijectorSpec bij;
      bij.kind = tvb::fit::optim::BijectorKind::SigmoidBox;
      bij.lo = lo;
      bij.hi = hi;
      slot.bijectors = {bij};
      slots.push_back(std::move(slot));

      tvb::fit::bayes::CppFitPriorSpec ps;
      ps.theta_start = z_cursor;
      ps.theta_len = 1;
      ps.weight = 1.0;
      const double mid = 0.5 * (lo + hi);
      const double span_sd = std::max(1e-3, 0.25 * (hi - lo) * prior_sigma);
      if (prior_family == "Laplace") {
        ps.kind = tvb::fit::bayes::CppFitPriorKind::Laplace;
        ps.vec_a = {mid};
        ps.vec_b = {span_sd};
        ps.scalar_a = 1e-3;
      } else if (prior_family == "RegularizedHorseshoe") {
        ps.kind = tvb::fit::bayes::CppFitPriorKind::HorseshoeCollapsed;
        ps.scalar_a = std::max(1e-3, 0.25 * span_sd);  // tau
        ps.scalar_b = std::max(1e-2, span_sd);          // c_slab
        ps.scalar_c = 0.0;                              // alpha
      } else {
        ps.kind = tvb::fit::bayes::CppFitPriorKind::Gaussian;
        ps.vec_a = {mid};
        ps.vec_b = {span_sd};
      }
      priors.push_back(std::move(ps));

      param_names.push_back(mapped);
      prior_lo.push_back(lo);
      prior_hi.push_back(hi);
      prior_mu.push_back(mid);
      const double eps = 0.08 * (hi - lo);
      truth_thetas.push_back(std::clamp(init_v + 0.12 * (hi - lo), lo + eps, hi - eps));
      ++z_cursor;
    }

    if (slots.empty()) {
      throw std::invalid_argument("fit.bayesian_posterior: no valid parameter slots resolved for model '" +
                                  b.model_info->name + "'");
    }

    // Build ground-truth observation trajectory (synthetic rollout matching b.net/b.plan)
    tvb::ir::AdjointConfig gt_cfg;
    gt_cfg.n_steps = b.n_steps;
    gt_cfg.burn_in_steps = 0;
    gt_cfg.segment_length = 32;
    gt_cfg.collect_outputs = true;
    gt_cfg.collect_final_states = false;
    gt_cfg.initial_states = {b.initial_state};
    for (size_t i = 0; i < slots.size(); ++i) {
      tvb::ir::SweepOverrideSpec ov;
      ov.values = {static_cast<float>(truth_thetas[i])};
      if (slots[i].kind == tvb::fit::bayes::CppFitSlotKind::SubnetParam) {
        ov.target = tvb::ir::OverrideTarget::SubnetParam;
        ov.index = slots[i].index;
        ov.param_idx = slots[i].sub_idx;
        ov.node_idx = -1;
        gt_cfg.overrides.push_back(std::move(ov));
      } else if (slots[i].kind == tvb::fit::bayes::CppFitSlotKind::ProjScale) {
        ov.target = tvb::ir::OverrideTarget::CouplingScale;
        ov.index = slots[i].index;
        gt_cfg.overrides.push_back(std::move(ov));
      } else if (slots[i].kind == tvb::fit::bayes::CppFitSlotKind::ProjCv) {
        ov.target = tvb::ir::OverrideTarget::ProjectionCv;
        ov.index = slots[i].index;
        gt_cfg.overrides.push_back(std::move(ov));
      }
    }
    const auto gt_res = tvb::ir::run_adjoint(b.net, b.plan, gt_cfg);
    if (gt_res.outputs.empty()) {
      throw std::runtime_error("fit.bayesian_posterior: forward observation rollout produced no outputs");
    }
    const auto& out0 = gt_res.outputs[0];
    std::vector<double> obs_raw(out0.data.begin(), out0.data.end());
    std::vector<size_t> obs_shape = {
        static_cast<size_t>(out0.n_emit),
        static_cast<size_t>(out0.n_voi),
        static_cast<size_t>(out0.n_space),
        static_cast<size_t>(out0.n_modes),
    };

    std::vector<tvb::fit::optim::FitTargetVariant> targets;
    if (target_kind == "trajectory") {
      tvb::fit::feat::TrajectoryTargetSpec ts;
      ts.monitor_idx = 0;
      ts.target_data = obs_raw;
      ts.target_shape = obs_shape;
      ts.loss = tvb::fit::feat::LossKind::Mse;
      ts.weight = 1.0;
      targets.push_back(std::move(ts));
    } else {
      tvb::fit::feat::FeatureTargetSpec fs;
      fs.monitor_idx = 0;
      fs.feature = target_kind;
      fs.loss = tvb::fit::feat::LossKind::Mse;
      fs.weight = 1.0;
      std::vector<float> ref_f(obs_raw.begin(), obs_raw.end());
      auto extr = tvb::fit::feat::extract_feature_target(
          fs, out0.times.empty() ? nullptr : out0.times.data(), out0.times.size(), ref_f.data(), obs_shape);
      fs.target_value = extr.features;
      fs.target_shape = extr.shape;
      targets.push_back(std::move(fs));
    }

    tvb::fit::bayes::CppFitPosteriorConfig pcfg;
    pcfg.base_config.n_steps = b.n_steps;
    pcfg.base_config.burn_in_steps = 0;
    pcfg.base_config.segment_length = 32;
    pcfg.base_config.collect_outputs = true;
    pcfg.base_config.collect_final_states = false;
    pcfg.base_config.initial_states = {b.initial_state};
    pcfg.seed_nets = {b.net};
    pcfg.seed_plans = {b.plan};
    pcfg.targets = std::move(targets);
    pcfg.slots = slots;
    pcfg.priors = priors;
    pcfg.theta_dim = z_cursor;
    pcfg.loss_scale = 50.0;
    pcfg.outer_parallel_workers = std::max(1, n_chains);
    tvb::fit::bayes::CppFitPosterior posterior(std::move(pcfg));

    const int D = posterior.dim();
    std::vector<double> u_draws;
    std::vector<double> lp_draws;
    int64_t n_out_draws = 0;
    double log_evidence = std::numeric_limits<double>::quiet_NaN();
    double elbo = std::numeric_limits<double>::quiet_NaN();
    double pareto_k = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> rhat_vec, ess_bulk_vec, ess_tail_vec;
    int64_t total_div = 0;

    if (method == "Laplace") {
      tvb::fit::bayes::LaplaceConfig lc;
      lc.num_draws = n_draws;
      lc.max_lbfgs_iters = max_iters;
      lc.calculate_lp = true;
      lc.seed = seed;
      const auto lr = tvb::fit::bayes::run_laplace(posterior, lc, nullptr, 0, cancel_flag);
      u_draws = lr.draws;
      lp_draws = lr.lp;
      n_out_draws = (D > 0) ? static_cast<int64_t>(u_draws.size() / static_cast<size_t>(D)) : 0;
      log_evidence = lr.log_evidence;
      elbo = lr.elbo;
      pareto_k = lr.pareto_k;
    } else if (method == "Pathfinder") {
      tvb::fit::bayes::PathfinderConfig pf;
      pf.num_paths = n_chains;
      pf.num_draws = n_draws;
      pf.num_psis_draws = std::max(n_draws, 200);
      pf.num_elbo_draws = 12;
      pf.max_lbfgs_iters = max_iters;
      pf.seed = seed;
      const auto pr = tvb::fit::bayes::run_pathfinder(posterior, pf, nullptr, 0, cancel_flag);
      u_draws = pr.draws;
      lp_draws = pr.lp;
      n_out_draws = (D > 0) ? static_cast<int64_t>(u_draws.size() / static_cast<size_t>(D)) : 0;
      elbo = pr.elbo;
      pareto_k = pr.pareto_k;
    } else if (method == "NUTS") {
      tvb::fit::bayes::NutsConfig nc;
      nc.num_chains = n_chains;
      nc.num_warmup = std::clamp(max_iters, 15, 150);
      nc.num_samples = std::max(16, n_draws / n_chains);
      nc.metric = tvb::fit::bayes::MetricKind::DiagE;
      nc.max_treedepth = 6;
      nc.seed = seed;
      const auto nr = tvb::fit::bayes::run_nuts(posterior, nc, nullptr, 0, nullptr, 0, cancel_flag);
      u_draws = nr.draws;
      lp_draws = nr.log_prob;
      n_out_draws = (D > 0) ? static_cast<int64_t>(u_draws.size() / static_cast<size_t>(D)) : 0;
      rhat_vec = nr.rhat;
      ess_bulk_vec = nr.ess_bulk;
      ess_tail_vec = nr.ess_tail;
      for (int64_t dv : nr.n_divergent) total_div += dv;
    } else {
      // MultiStartLBFGS
      std::vector<double> best_u(static_cast<size_t>(D), 0.0);
      double best_lp = -std::numeric_limits<double>::infinity();
      for (int s_idx = 0; s_idx < std::max(2, n_chains); ++s_idx) {
        tvb::fit::bayes::LbfgsConfig lcfg;
        lcfg.max_iters = max_iters;
        lcfg.init_radius = 1.0;
        lcfg.seed = seed + static_cast<uint64_t>(s_idx * 97);
        const auto lr = tvb::fit::bayes::run_lbfgs(posterior, lcfg, nullptr, cancel_flag);
        if (lr.success && lr.lp > best_lp) {
          best_lp = lr.lp;
          best_u = lr.u_opt;
        }
      }
      u_draws = best_u;
      lp_draws = {best_lp};
      n_out_draws = 1;
    }

    if (n_out_draws <= 0 || u_draws.empty()) {
      throw std::runtime_error("fit.bayesian_posterior (" + method + ") produced no posterior draws");
    }
    const auto th_draws = posterior.u_batch_to_theta(u_draws.data(), static_cast<size_t>(n_out_draws));

    // Summarize posterior marginals
    tvb_gui::PosteriorResultData prd;
    prd.title = method + " Posterior (" + b.model_info->name + ")";
    prd.param_names = param_names;
    prd.ground_truth_theta = truth_thetas;
    prd.simulator_gid = dao_mos_gid;
    prd.n_samples = n_out_draws;
    prd.param_dim = z_cursor;
    prd.samples = th_draws;
    prd.log_prob = lp_draws;
    prd.posterior_mean.assign(static_cast<size_t>(z_cursor), 0.0);
    prd.posterior_std.assign(static_cast<size_t>(z_cursor), 0.0);
    prd.posterior_q05.assign(static_cast<size_t>(z_cursor), 0.0);
    prd.posterior_q50.assign(static_cast<size_t>(z_cursor), 0.0);
    prd.posterior_q95.assign(static_cast<size_t>(z_cursor), 0.0);
    prd.map_estimate.assign(static_cast<size_t>(z_cursor), 0.0);

    size_t best_draw = 0;
    for (size_t i = 1; i < lp_draws.size(); ++i) {
      if (std::isfinite(lp_draws[i]) && (!std::isfinite(lp_draws[best_draw]) || lp_draws[i] > lp_draws[best_draw])) {
        best_draw = i;
      }
    }
    for (int j = 0; j < z_cursor; ++j) {
      std::vector<double> col(static_cast<size_t>(n_out_draws), 0.0);
      double sum = 0.0;
      for (int64_t i = 0; i < n_out_draws; ++i) {
        const double v = th_draws[static_cast<size_t>(i * z_cursor + j)];
        col[static_cast<size_t>(i)] = v;
        sum += v;
      }
      const double mean = (n_out_draws > 0) ? (sum / static_cast<double>(n_out_draws)) : 0.0;
      double var = 0.0;
      for (double v : col) var += (v - mean) * (v - mean);
      const double sd = (n_out_draws > 1) ? std::sqrt(var / static_cast<double>(n_out_draws - 1)) : 0.0;
      std::sort(col.begin(), col.end());
      auto quant = [&](double q) {
        if (col.empty()) return 0.0;
        const double idx = q * static_cast<double>(col.size() - 1);
        const size_t lo_i = static_cast<size_t>(std::floor(idx));
        const size_t hi_i = std::min(col.size() - 1, lo_i + 1);
        const double t = idx - static_cast<double>(lo_i);
        return col[lo_i] * (1.0 - t) + col[hi_i] * t;
      };
      prd.posterior_mean[j] = mean;
      prd.posterior_std[j] = sd;
      prd.posterior_q05[j] = quant(0.05);
      prd.posterior_q50[j] = quant(0.50);
      prd.posterior_q95[j] = quant(0.95);
      prd.map_estimate[j] =
          (best_draw < static_cast<size_t>(n_out_draws))
              ? th_draws[best_draw * static_cast<size_t>(z_cursor) + static_cast<size_t>(j)]
              : mean;
    }

    std::vector<std::string> created_gids;
    if (ctx.dao && ctx.project_id > 0) {
      std::vector<std::string> inputs;
      if (!dao_mos_gid.empty()) inputs.push_back(dao_mos_gid);
      if (!dao_ts_gid.empty()) inputs.push_back(dao_ts_gid);
      const int64_t op_id = ctx.dao->register_operation(
          ctx.project_id, "BayesianPosterior_" + method, "4-FINISHED", inputs);
      std::string serr;
      if (ctx.dao->store_posterior_result(ctx.project_id, prd, op_id, inputs, &serr)) {
        created_gids.push_back(prd.gid.str());
      }
    }

    // Scene 1: Marginal credible intervals forest plot with non-overlapping labels & diagnostic badges
    Plot2DScene sc_forest;
    sc_forest.id = "posterior_forest";
    sc_forest.title = method + " Posterior Marginals (90% CI)";
    sc_forest.tab_label = "90% CI Forest";
    sc_forest.x_label = "Parameter Value";
    sc_forest.y_label = "Parameter";
    sc_forest.badges.push_back({"Method", method, 0x38BDF8FFu});
    sc_forest.badges.push_back({"Prior", prior_family, 0xA855F7FFu});
    sc_forest.badges.push_back({"Draws", std::to_string(n_out_draws), 0x94A3B8FFu});
    auto fmt_diag = [](double v, const char* fmt = "%.2f") {
      char buf[48];
      std::snprintf(buf, sizeof(buf), fmt, v);
      return std::string(buf);
    };
    if (std::isfinite(log_evidence)) {
      sc_forest.badges.push_back({"logZ", fmt_diag(log_evidence), 0x22C55EFFu});
    }
    if (std::isfinite(elbo)) {
      sc_forest.badges.push_back({"ELBO", fmt_diag(elbo), 0x22C55EFFu});
    }
    if (std::isfinite(pareto_k)) {
      const uint32_t pk_col =
          (pareto_k < 0.5) ? 0x22C55EFFu : ((pareto_k < 0.7) ? 0xF59E0BFFu : 0xEF4444FFu);
      sc_forest.badges.push_back({"Pareto-k", fmt_diag(pareto_k), pk_col});
    }
    if (!rhat_vec.empty()) {
      double max_rh = 0.0;
      for (double v : rhat_vec) {
        if (std::isfinite(v)) max_rh = std::max(max_rh, v);
      }
      if (max_rh > 0.0) {
        sc_forest.badges.push_back({"Rhat", fmt_diag(max_rh, "%.3f"),
                                    max_rh < 1.05 ? 0x22C55EFFu : 0xF59E0BFFu});
      }
    }
    if (!ess_bulk_vec.empty()) {
      double min_ess = 1e30;
      for (double v : ess_bulk_vec) {
        if (std::isfinite(v)) min_ess = std::min(min_ess, v);
      }
      if (min_ess < 1e29) {
        sc_forest.badges.push_back({"ESS", fmt_diag(min_ess, "%.0f"), 0x38BDF8FFu});
      }
    }
    if (method == "NUTS") {
      sc_forest.badges.push_back({"Div", std::to_string(total_div),
                                  total_div == 0 ? 0x22C55EFFu : 0xEF4444FFu});
    }

    double xmin = 1e30, xmax = -1e30;
    for (int j = 0; j < z_cursor; ++j) {
      xmin = std::min({xmin, prd.posterior_q05[j], truth_thetas[j]});
      xmax = std::max({xmax, prd.posterior_q95[j], truth_thetas[j]});
      const double y_row = static_cast<double>(j);
      sc_forest.polylines.push_back({
          param_names[j] + " 90% CI",
          {prd.posterior_q05[j], prd.posterior_q95[j]},
          {y_row, y_row},
          0x22D3EEFFu, false, 3.0f,
      });
      // Place labels cleanly above/below the CI line so text never collides with markers or bars.
      sc_forest.markers.push_back({
          "", "mean=" + fmt_diag(prd.posterior_mean[j], "%.3f") +
                  " [" + fmt_diag(prd.posterior_q05[j], "%.3f") + ", " +
                  fmt_diag(prd.posterior_q95[j], "%.3f") + "]",
          prd.posterior_mean[j], y_row,
          "circle_filled", 0x22C55EFFu, 8.0f, "mean",
      });
      sc_forest.markers.push_back({
          param_names[j] + "=" + fmt_diag(prd.posterior_mean[j], "%.3f"),
          "Posterior mean",
          prd.posterior_mean[j], y_row + 0.19,
          "circle_filled", 0x22C55E00u, 1.0f, "label_mean",
      });
      sc_forest.markers.push_back({
          "", "truth=" + fmt_diag(truth_thetas[j], "%.3f"),
          truth_thetas[j], y_row,
          "cross", 0xEF4444FFu, 7.0f, "truth",
      });
      sc_forest.markers.push_back({
          "truth=" + fmt_diag(truth_thetas[j], "%.3f"),
          "Ground-truth reference",
          truth_thetas[j], y_row - 0.19,
          "cross", 0xEF444400u, 1.0f, "label_truth",
      });
    }
    const double xpad = std::max(0.1, 0.18 * (xmax - xmin));
    sc_forest.x_min = xmin - xpad;
    sc_forest.x_max = xmax + xpad;
    sc_forest.y_min = -0.6;
    sc_forest.y_max = static_cast<double>(z_cursor - 1) + 0.6;
    const auto forest_badges = sc_forest.badges;
    res.scenes.push_back(std::move(sc_forest));

    // Scene 2: 2D joint posterior scatter when >= 2 parameters
    if (z_cursor >= 2 && n_out_draws > 1) {
      Plot2DScene sc_joint;
      sc_joint.id = "posterior_joint";
      sc_joint.title = method + " Joint Posterior";
      sc_joint.tab_label = "Joint 2D Draws";
      sc_joint.badges = forest_badges;
      sc_joint.x_label = param_names[0];
      sc_joint.y_label = param_names[1];
      sc_joint.x_min = prior_lo[0];
      sc_joint.x_max = prior_hi[0];
      sc_joint.y_min = prior_lo[1];
      sc_joint.y_max = prior_hi[1];
      const int64_t step = std::max<int64_t>(1, n_out_draws / 150);
      for (int64_t i = 0; i < n_out_draws; i += step) {
        sc_joint.markers.push_back({
            "", "", th_draws[static_cast<size_t>(i * z_cursor)],
            th_draws[static_cast<size_t>(i * z_cursor + 1)],
            "circle_filled", 0x38BDF888u, 4.0f, "draw",
        });
      }
      sc_joint.markers.push_back({"Ref", "truth", truth_thetas[0], truth_thetas[1], "cross", 0xEF4444FFu, 9.0f, "truth"});
      sc_joint.markers.push_back({"MAP", "MAP", prd.map_estimate[0], prd.map_estimate[1], "diamond", 0x22C55EFFu, 8.5f, "map"});
      res.scenes.push_back(std::move(sc_joint));
    }

    char sbuf[200];
    std::snprintf(sbuf, sizeof(sbuf),
                  "%s (%s): %lld draw(s), %d param(s), %s=%.3f",
                  method.c_str(), b.model_info->name.c_str(),
                  static_cast<long long>(n_out_draws), z_cursor,
                  param_names[0].c_str(), prd.posterior_mean[0]);
    res.ok = true;
    res.summary = sbuf;
    res.created_gids = created_gids;
    res.created_types = {"PosteriorResult"};
    res.payload = {
        {"method", method},
        {"prior_family", prior_family},
        {"model", b.model_info->name},
        {"param_names", param_names},
        {"posterior_mean", prd.posterior_mean},
        {"posterior_std", prd.posterior_std},
        {"ci05", prd.posterior_q05},
        {"ci95", prd.posterior_q95},
        {"map_estimate", prd.map_estimate},
        {"n_draws", n_out_draws},
        {"log_evidence", std::isfinite(log_evidence) ? nlohmann::json(log_evidence) : nlohmann::json(nullptr)},
        {"elbo", std::isfinite(elbo) ? nlohmann::json(elbo) : nlohmann::json(nullptr)},
        {"pareto_k", std::isfinite(pareto_k) ? nlohmann::json(pareto_k) : nlohmann::json(nullptr)},
        {"rhat", rhat_vec},
        {"ess_bulk", ess_bulk_vec},
        {"ess_tail", ess_tail_vec},
        {"n_divergent", total_div},
    };
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace tvb::workbench
