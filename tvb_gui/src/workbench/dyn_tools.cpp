#include "dyn_tools.hpp"

#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include <tvb/bifurcation/prc_engine.hpp>
#include <tvb/bifurcation/tvb_bifurcation.hpp>
#include <tvb/models/expr_vm.hpp>
#include <tvb/models/tvb_model_node_ad.hpp>
#include <tvb/models/tvb_model_registry.hpp>

namespace tvb::workbench {
namespace {

using Clock = std::chrono::steady_clock;

const tvb_gui::ModelCatalogEntry* find_catalog_entry(const std::string& name) {
  return tvb_gui::find_model_catalog_entry(name);
}

tvb::ir::ad::NodeEvalContext build_node_ctx(const std::string& model_name,
                                            const nlohmann::json& params_obj,
                                            const nlohmann::json& coupling_arr,
                                            const tvb::ir::ModelInfo** info_out = nullptr) {
  const tvb::ir::ModelInfo* mi = tvb::ir::ModelRegistry::instance().find_by_name(model_name);
  if (!mi) {
    throw std::invalid_argument("Unknown TVB model '" + model_name + "'");
  }
  if (info_out) *info_out = mi;

  auto ctx = tvb::ir::ad::NodeEvalContext::from_model_info(*mi);
  ctx.auto_recompute_derived = true;

  // Initialize base_params from physiological ModelCatalog defaults
  if (const auto* cat = find_catalog_entry(model_name)) {
    for (size_t i = 0; i < mi->parm_names.size(); ++i) {
      for (const auto& pm : cat->params) {
        if (pm.name == mi->parm_names[i]) {
          ctx.base_params[i] = pm.default_val;
          break;
        }
      }
    }
    if (!cat->default_derived.empty() && ctx.derived_data.empty()) {
      ctx.derived_data.assign(cat->default_derived.begin(), cat->default_derived.end());
    }
  }

  // Apply explicit parameter overrides
  if (params_obj.is_object()) {
    for (size_t i = 0; i < mi->parm_names.size(); ++i) {
      auto it = params_obj.find(mi->parm_names[i]);
      if (it != params_obj.end() && it->is_number()) {
        const double v = it->get<double>();
        if (!std::isfinite(v)) {
          throw std::invalid_argument("Non-finite parameter value for '" + mi->parm_names[i] + "'");
        }
        ctx.base_params[i] = v;
      }
    }
  }

  // Apply optional constant coupling values
  if (coupling_arr.is_array()) {
    const size_t n_copy = std::min(coupling_arr.size(), ctx.coupling.size());
    for (size_t i = 0; i < n_copy; ++i) {
      if (coupling_arr[i].is_number()) {
        const double v = coupling_arr[i].get<double>();
        if (!std::isfinite(v)) {
          throw std::invalid_argument("Non-finite coupling value at index " + std::to_string(i));
        }
        ctx.coupling[i] = v;
      }
    }
  }

  return ctx;
}

int find_param_index(const tvb::ir::ModelInfo& mi, const std::string& pname) {
  for (size_t i = 0; i < mi.parm_names.size(); ++i) {
    if (mi.parm_names[i] == pname) return static_cast<int>(i);
  }
  return -1;
}

void default_var_bounds(const std::string& model_name, int var_idx,
                        double& lo, double& hi) {
  if (const auto* cat = find_catalog_entry(model_name)) {
    if (var_idx >= 0 && static_cast<size_t>(var_idx) < cat->svar_lo.size() &&
        static_cast<size_t>(var_idx) < cat->svar_hi.size()) {
      lo = cat->svar_lo[static_cast<size_t>(var_idx)];
      hi = cat->svar_hi[static_cast<size_t>(var_idx)];
      if (std::isfinite(lo) && std::isfinite(hi) && hi > lo) return;
    }
  }
  lo = -3.0;
  hi = 3.0;
}

std::string fmt_eigs_detail(const std::string& stability,
                            const std::vector<double>& wr,
                            const std::vector<double>& wi) {
  std::ostringstream oss;
  oss << stability << " | eig:";
  for (size_t i = 0; i < wr.size(); ++i) {
    char buf[64];
    if (i < wi.size() && std::fabs(wi[i]) > 1e-6) {
      std::snprintf(buf, sizeof(buf), " %.3g%+.3gi", wr[i], wi[i]);
    } else {
      std::snprintf(buf, sizeof(buf), " %.3g", wr[i]);
    }
    oss << buf;
  }
  return oss.str();
}

// Marching-squares zero-contour extractor chaining segments into clean polylines
void append_marching_squares_nullcline(const std::vector<double>& grid,
                                       int nx, int ny,
                                       double x_min, double x_max,
                                       double y_min, double y_max,
                                       const std::string& label,
                                       uint32_t color_rgba,
                                       std::vector<PlotPolyline>& out) {
  struct Seg {
    double x0, y0, x1, y1;
    bool used = false;
  };
  std::vector<Seg> segs;
  segs.reserve(static_cast<size_t>(nx + ny) * 2u);

  const double dx = (x_max - x_min) / static_cast<double>(nx - 1);
  const double dy = (y_max - y_min) / static_cast<double>(ny - 1);

  auto interp = [](double a, double b, double va, double vb) -> double {
    const double d = vb - va;
    if (std::fabs(d) < 1e-15) return 0.5 * (a + b);
    const double t = std::clamp(-va / d, 0.0, 1.0);
    return a + t * (b - a);
  };

  for (int j = 0; j < ny - 1; ++j) {
    const double y0 = y_min + j * dy;
    const double y1 = y0 + dy;
    for (int i = 0; i < nx - 1; ++i) {
      const double x0 = x_min + i * dx;
      const double x1 = x0 + dx;
      const double v00 = grid[static_cast<size_t>(j) * nx + i];
      const double v10 = grid[static_cast<size_t>(j) * nx + (i + 1)];
      const double v11 = grid[static_cast<size_t>(j + 1) * nx + (i + 1)];
      const double v01 = grid[static_cast<size_t>(j + 1) * nx + i];
      if (!std::isfinite(v00) || !std::isfinite(v10) ||
          !std::isfinite(v11) || !std::isfinite(v01)) {
        continue;
      }

      // Edge crossings: bottom (0), right (1), top (2), left (3)
      std::array<std::pair<double, double>, 4> pts;
      int n_pts = 0;
      if ((v00 <= 0.0) != (v10 <= 0.0)) {
        pts[n_pts++] = {interp(x0, x1, v00, v10), y0};
      }
      if ((v10 <= 0.0) != (v11 <= 0.0)) {
        pts[n_pts++] = {x1, interp(y0, y1, v10, v11)};
      }
      if ((v11 <= 0.0) != (v01 <= 0.0)) {
        pts[n_pts++] = {interp(x1, x0, v11, v01), y1};
      }
      if ((v01 <= 0.0) != (v00 <= 0.0)) {
        pts[n_pts++] = {x0, interp(y1, y0, v01, v00)};
      }

      if (n_pts == 2) {
        segs.push_back({pts[0].first, pts[0].second, pts[1].first, pts[1].second, false});
      } else if (n_pts == 4) {
        const double vc = 0.25 * (v00 + v10 + v11 + v01);
        if ((vc <= 0.0) == (v00 <= 0.0)) {
          segs.push_back({pts[0].first, pts[0].second, pts[3].first, pts[3].second, false});
          segs.push_back({pts[1].first, pts[1].second, pts[2].first, pts[2].second, false});
        } else {
          segs.push_back({pts[0].first, pts[0].second, pts[1].first, pts[1].second, false});
          segs.push_back({pts[2].first, pts[2].second, pts[3].first, pts[3].second, false});
        }
      }
    }
  }

  // Chain segments into connected polylines via spatial tolerance
  const double eps2 = (dx * dx + dy * dy) * 1e-4;
  bool labeled = false;
  for (size_t s = 0; s < segs.size(); ++s) {
    if (segs[s].used) continue;
    segs[s].used = true;
    std::vector<std::pair<double, double>> chain;
    chain.push_back({segs[s].x0, segs[s].y0});
    chain.push_back({segs[s].x1, segs[s].y1});

    // Extend forward from chain.back()
    for (int pass = 0; pass < 2; ++pass) {
      bool extended = true;
      while (extended) {
        extended = false;
        const auto cur = (pass == 0) ? chain.back() : chain.front();
        for (size_t k = s + 1; k < segs.size(); ++k) {
          if (segs[k].used) continue;
          const double d0 = (segs[k].x0 - cur.first) * (segs[k].x0 - cur.first) +
                            (segs[k].y0 - cur.second) * (segs[k].y0 - cur.second);
          const double d1 = (segs[k].x1 - cur.first) * (segs[k].x1 - cur.first) +
                            (segs[k].y1 - cur.second) * (segs[k].y1 - cur.second);
          if (d0 <= eps2) {
            segs[k].used = true;
            if (pass == 0) chain.push_back({segs[k].x1, segs[k].y1});
            else chain.insert(chain.begin(), {segs[k].x1, segs[k].y1});
            extended = true;
            break;
          } else if (d1 <= eps2) {
            segs[k].used = true;
            if (pass == 0) chain.push_back({segs[k].x0, segs[k].y0});
            else chain.insert(chain.begin(), {segs[k].x0, segs[k].y0});
            extended = true;
            break;
          }
        }
      }
    }

    PlotPolyline pl;
    pl.label = labeled ? "" : label;
    labeled = true;
    pl.color_rgba = color_rgba;
    pl.width = 2.0f;
    pl.xs.reserve(chain.size());
    pl.ys.reserve(chain.size());
    for (const auto& pt : chain) {
      pl.xs.push_back(pt.first);
      pl.ys.push_back(pt.second);
    }
    out.push_back(std::move(pl));
  }
}

void integrate_rk4_2d_orbit(const tvb::ir::ad::NodeEvalContext& ctx,
                            const std::vector<double>& base_u,
                            int x_var, int y_var,
                            double x0, double y0,
                            double dt, int n_steps,
                            double x_min, double x_max,
                            double y_min, double y_max,
                            std::vector<double>& xs,
                            std::vector<double>& ys) {
  const int ndim = ctx.ndim();
  std::vector<double> u = base_u;
  u[static_cast<size_t>(x_var)] = x0;
  u[static_cast<size_t>(y_var)] = y0;

  std::vector<double> k1(ndim), k2(ndim), k3(ndim), k4(ndim), tmp(ndim);
  xs.clear();
  ys.clear();
  xs.reserve(static_cast<size_t>(n_steps) + 1u);
  ys.reserve(static_cast<size_t>(n_steps) + 1u);
  xs.push_back(u[static_cast<size_t>(x_var)]);
  ys.push_back(u[static_cast<size_t>(y_var)]);

  const double pad_x = 0.25 * (x_max - x_min);
  const double pad_y = 0.25 * (y_max - y_min);

  for (int step = 0; step < n_steps; ++step) {
    tvb::ir::ad::eval_single_node_f(ctx, u.data(), nullptr, k1.data());
    for (int d = 0; d < ndim; ++d) tmp[d] = u[d] + 0.5 * dt * k1[d];
    tvb::ir::ad::eval_single_node_f(ctx, tmp.data(), nullptr, k2.data());
    for (int d = 0; d < ndim; ++d) tmp[d] = u[d] + 0.5 * dt * k2[d];
    tvb::ir::ad::eval_single_node_f(ctx, tmp.data(), nullptr, k3.data());
    for (int d = 0; d < ndim; ++d) tmp[d] = u[d] + dt * k3[d];
    tvb::ir::ad::eval_single_node_f(ctx, tmp.data(), nullptr, k4.data());

    bool ok = true;
    for (int d = 0; d < ndim; ++d) {
      u[d] += (dt / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
      if (!std::isfinite(u[d])) {
        ok = false;
        break;
      }
    }
    if (!ok) break;
    const double ux = u[static_cast<size_t>(x_var)];
    const double uy = u[static_cast<size_t>(y_var)];
    if (ux < x_min - pad_x || ux > x_max + pad_x ||
        uy < y_min - pad_y || uy > y_max + pad_y) {
      break;
    }
    xs.push_back(ux);
    ys.push_back(uy);
  }
}

void split_and_append_branch_polylines(const std::vector<tvb::ir::bifurcation::BranchPoint>& pts,
                                       int state_var,
                                       bool is_lc,
                                       uint32_t stable_col,
                                       uint32_t unstable_col,
                                       const std::string& stable_lbl,
                                       const std::string& unstable_lbl,
                                       std::vector<PlotPolyline>& out) {
  if (pts.empty()) return;
  auto emit_track = [&](bool use_min, bool want_labels) {
    bool has_s_lbl = !want_labels;
    bool has_u_lbl = !want_labels;
    size_t i = 0;
    while (i < pts.size()) {
      const bool st = pts[i].has_stability ? pts[i].stable : true;
      PlotPolyline pl;
      pl.dashed = !st;
      pl.color_rgba = st ? stable_col : unstable_col;
      pl.width = is_lc ? 2.2f : 2.0f;
      if (st && !has_s_lbl) {
        pl.label = stable_lbl;
        has_s_lbl = true;
      } else if (!st && !has_u_lbl) {
        pl.label = unstable_lbl;
        has_u_lbl = true;
      }
      // Include overlap point with previous segment for gap-free transitions
      if (i > 0) {
        const auto& prev = pts[i - 1];
        const auto& vec = (use_min && !prev.u_min.empty()) ? prev.u_min : prev.u;
        if (state_var >= 0 && static_cast<size_t>(state_var) < vec.size()) {
          pl.xs.push_back(prev.par1);
          pl.ys.push_back(vec[static_cast<size_t>(state_var)]);
        }
      }
      while (i < pts.size() && (pts[i].has_stability ? pts[i].stable : true) == st) {
        const auto& vec = (use_min && !pts[i].u_min.empty()) ? pts[i].u_min : pts[i].u;
        if (state_var >= 0 && static_cast<size_t>(state_var) < vec.size()) {
          pl.xs.push_back(pts[i].par1);
          pl.ys.push_back(vec[static_cast<size_t>(state_var)]);
        }
        ++i;
      }
      if (pl.xs.size() >= 2u) {
        out.push_back(std::move(pl));
      }
    }
  };
  emit_track(/*use_min=*/false, /*want_labels=*/true);
  if (is_lc) {
    emit_track(/*use_min=*/true, /*want_labels=*/false);
  }
}

uint32_t special_point_color(const std::string& ty) {
  if (ty == "LP" || ty == "LPC") return 0xF97316FFu;  // orange
  if (ty == "HB") return 0x38BDF8FFu;                  // sky blue
  if (ty == "CP") return 0xEF4444FFu;                  // red
  if (ty == "BT" || ty == "GH" || ty == "ZH") return 0xA855F7FFu;  // violet
  if (ty == "PD" || ty == "TR") return 0xEC4899FFu;    // pink
  return 0xFACC15FFu;                                  // amber
}

struct ResolvedDynModel {
  std::string model_name;
  nlohmann::json params_obj = nlohmann::json::object();
  bool inherited_from_mosaic = false;
  bool inherited_model = false;
  std::string mosaic_gid;
  int subnet_idx = 0;
};

ResolvedDynModel resolve_mosaic_model_and_params(const WorkbenchContext& wb_ctx,
                                                 const nlohmann::json& req,
                                                 const std::string& default_model) {
  ResolvedDynModel out;
  out.model_name = req.value("model", default_model);
  if (out.model_name.empty()) out.model_name = default_model;
  const nlohmann::json explicit_params =
      (req.contains("params") && req["params"].is_object()) ? req["params"] : nlohmann::json::object();
  out.params_obj = explicit_params;

  // 1. Optional upstream DynamicalRegime / DynamicsRange seed (from model.configure or another session!)
  const bool inherit = req.value("inherit_mosaic", true);
  if (inherit && req.contains("dyn_range") && req["dyn_range"].is_object()) {
    const auto& dr = req["dyn_range"];
    const std::string dm = dr.value("model", std::string());
    if (!dm.empty() && (out.model_name == default_model || out.model_name == dm)) {
      out.model_name = dm;
      out.inherited_model = true;
      nlohmann::json merged = nlohmann::json::object();
      if (dr.contains("params") && dr["params"].is_object()) {
        for (auto it = dr["params"].begin(); it != dr["params"].end(); ++it) {
          if (it.value().is_number()) {
            const double v = it.value().get<double>();
            if (std::isfinite(v)) merged[it.key()] = v;
          }
        }
      }
      for (auto it = explicit_params.begin(); it != explicit_params.end(); ++it) {
        merged[it.key()] = it.value();
      }
      out.params_obj = std::move(merged);
      return out;
    }
  }

  // 2. Optional MosaicNetwork subnetwork inheritance
  const std::string mgid = req.value("mosaic_gid", std::string());
  if (!mgid.empty() && wb_ctx.dao != nullptr && inherit) {
    if (auto mos = wb_ctx.dao->load_mosaic(mgid)) {
      if (!mos->subnets.empty()) {
        const int sidx = std::clamp(req.value("subnet_idx", 0), 0,
                                    static_cast<int>(mos->subnets.size()) - 1);
        const auto& sn = mos->subnets[static_cast<size_t>(sidx)];
        // Inherit when caller did not explicitly override model away from default,
        // or when model matches the subnetwork's model.
        if (out.model_name == default_model || out.model_name == sn.model_name) {
          out.model_name = sn.model_name;
          out.inherited_from_mosaic = true;
          out.inherited_model = true;
          out.mosaic_gid = mgid;
          out.subnet_idx = sidx;
          nlohmann::json merged = nlohmann::json::object();
          for (const auto& [k, v] : sn.model_params) {
            if (std::isfinite(v)) merged[k] = v;
          }
          for (auto it = explicit_params.begin(); it != explicit_params.end(); ++it) {
            merged[it.key()] = it.value();
          }
          out.params_obj = std::move(merged);
        }
      }
    }
  }
  return out;
}

nlohmann::json extract_resolved_params_json(const tvb::ir::ModelInfo& mi,
                                            const tvb::ir::ad::NodeEvalContext& ctx) {
  nlohmann::json out = nlohmann::json::object();
  for (size_t i = 0; i < mi.parm_names.size() && i < ctx.base_params.size(); ++i) {
    if (std::isfinite(ctx.base_params[i])) {
      out[mi.parm_names[i]] = ctx.base_params[i];
    }
  }
  return out;
}

}  // namespace

std::vector<std::string> all_catalog_model_names() {
  return tvb_gui::all_model_catalog_names();
}

// ---------------------------------------------------------------------------
// Tool Specifications
// ---------------------------------------------------------------------------

ToolSpec spec_phase_plane_2d() {
  ToolSpec s;
  s.id = "dyn.phase_plane_2d";
  s.title = "Phase Plane & Equilibria";
  s.category = "dynamics";
  s.description =
      "Evaluate 2D vector field, marching-squares nullclines, exact Dual<double> "
      "equilibria & Jacobian eigenvalues, saddle separatrices, and RK4 orbits.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"dyn_range", "Dynamical Regime (optional)", ParamKind::DatatypeRef, "Optional saved DynamicalRegime or upstream DynamicsRange to seed model & params", "", 0, 0, false, {}, "DynamicsRange"},
      {"mosaic_gid", "Mosaic Network (optional)", ParamKind::DatatypeRef, "Optional MosaicNetwork to inherit subnetwork model & params", "", 0, 0, false, {}, "MosaicNetwork"},
      {"subnet_idx", "Subnetwork Index", ParamKind::Int, "Subnetwork index in bound MosaicNetwork", 0, 0, 8, true, {}, ""},
      {"inherit_mosaic", "Inherit Regime/Mosaic", ParamKind::Bool, "Inherit model and parameters from bound Regime or Mosaic subnetwork", true, 0, 1, false, {}, ""},
      {"label", "Regime Label (optional)", ParamKind::String, "Name this dynamical regime to save & reuse it across sessions", "", 0, 0, false, {}, ""},
      {"model", "Model", ParamKind::Enum, "TVB neural mass model name", "MontbrioPazoRoxin", 0, 0, false, all_catalog_model_names(), ""},
      {"x_var", "X Variable", ParamKind::Int, "State variable index on X axis", 0, 0, 10, true, {}, ""},
      {"y_var", "Y Variable", ParamKind::Int, "State variable index on Y axis", 1, 0, 10, true, {}, ""},
      {"grid_n", "Grid Resolution", ParamKind::Int, "Vector field samples per axis", 20, 8, 64, true, {}, ""},
      {"show_separatrices", "Saddle Separatrices", ParamKind::Bool, "Trace stable/unstable manifolds of saddles", true, 0, 1, false, {}, ""},
      {"slice_values", "Fixed State Slice (>2D)", ParamKind::String, "Optional fixed coordinates for >2D models, e.g. z=0.1, y3=0.0", "", 0, 0, false, {}, ""},
  };
  return s;
}

ToolSpec spec_continue_1d() {
  ToolSpec s;
  s.id = "dyn.continue_1d";
  s.title = "1D Bifurcation Continuation";
  s.category = "dynamics";
  s.description =
      "AUTO-2000 1-parameter equilibrium continuation with LP/HB/BP detection, "
      "first Lyapunov coefficient l1, and optional Hopf limit-cycle continuation.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"dyn_range", "Dynamical Regime (optional)", ParamKind::DatatypeRef, "Optional saved DynamicalRegime or upstream DynamicsRange to seed model & params", "", 0, 0, false, {}, "DynamicsRange"},
      {"mosaic_gid", "Mosaic Network (optional)", ParamKind::DatatypeRef, "Optional MosaicNetwork to inherit subnetwork model & params", "", 0, 0, false, {}, "MosaicNetwork"},
      {"subnet_idx", "Subnetwork Index", ParamKind::Int, "Subnetwork index in bound MosaicNetwork", 0, 0, 8, true, {}, ""},
      {"inherit_mosaic", "Inherit Regime/Mosaic", ParamKind::Bool, "Inherit model and parameters from bound Regime or Mosaic subnetwork", true, 0, 1, false, {}, ""},
      {"model", "Model", ParamKind::Enum, "TVB neural mass model name", "MontbrioPazoRoxin", 0, 0, false, all_catalog_model_names(), ""},
      {"param_name", "Parameter", ParamKind::ModelParam, "Continuation parameter name", "eta", 0, 0, false, {}, ""},
      {"p_min", "Param Min", ParamKind::Float, "Lower continuation bound", -10.0, -100.0, 100.0, true, {}, ""},
      {"p_max", "Param Max", ParamKind::Float, "Upper continuation bound", 2.0, -100.0, 100.0, true, {}, ""},
      {"state_var", "State Variable", ParamKind::Int, "State variable plotted on Y axis", 0, 0, 10, true, {}, ""},
      {"continue_lc", "Continue Limit Cycles", ParamKind::Bool, "Branch periodic orbits from Hopf points", true, 0, 1, false, {}, ""},
  };
  return s;
}

ToolSpec spec_continue_codim2() {
  ToolSpec s;
  s.id = "dyn.continue_codim2";
  s.title = "2D Codim-2 Bifurcation Map";
  s.category = "dynamics";
  s.description =
      "AUTO-2000 2-parameter continuation of Fold (LP) or Hopf (HB) loci with "
      "automatic Cusp (CP), Bogdanov-Takens (BT), and Generalized Hopf (GH) detection.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"dyn_range", "Dynamical Regime (optional)", ParamKind::DatatypeRef, "Optional saved DynamicalRegime or upstream DynamicsRange to seed model & params", "", 0, 0, false, {}, "DynamicsRange"},
      {"mosaic_gid", "Mosaic Network (optional)", ParamKind::DatatypeRef, "Optional MosaicNetwork to inherit subnetwork model & params", "", 0, 0, false, {}, "MosaicNetwork"},
      {"subnet_idx", "Subnetwork Index", ParamKind::Int, "Subnetwork index in bound MosaicNetwork", 0, 0, 8, true, {}, ""},
      {"inherit_mosaic", "Inherit Regime/Mosaic", ParamKind::Bool, "Inherit model and parameters from bound Regime or Mosaic subnetwork", true, 0, 1, false, {}, ""},
      {"model", "Model", ParamKind::Enum, "TVB neural mass model name", "MontbrioPazoRoxin", 0, 0, false, all_catalog_model_names(), ""},
      {"param1", "X Parameter", ParamKind::ModelParam, "First continuation parameter", "eta", 0, 0, false, {}, ""},
      {"param2", "Y Parameter", ParamKind::ModelParam, "Second continuation parameter", "J", 0, 0, false, {}, ""},
      {"p1_min", "X Min", ParamKind::Float, "Lower bound of X parameter", -10.0, -100.0, 100.0, true, {}, ""},
      {"p1_max", "X Max", ParamKind::Float, "Upper bound of X parameter", 2.0, -100.0, 100.0, true, {}, ""},
      {"p2_min", "Y Min", ParamKind::Float, "Lower bound of Y parameter", 0.0, -100.0, 100.0, true, {}, ""},
      {"p2_max", "Y Max", ParamKind::Float, "Upper bound of Y parameter", 25.0, -100.0, 100.0, true, {}, ""},
      {"seed_type", "Seed Locus", ParamKind::Enum, "Bifurcation curve to trace in 2D", "auto", 0, 0, false, {"auto", "LP", "HB"}, ""},
  };
  return s;
}

nlohmann::json describe_model_dynamics(const std::string& model_name) {
  const tvb::ir::ModelInfo* mi = tvb::ir::ModelRegistry::instance().find_by_name(model_name);
  if (!mi) return {{"error", "Unknown model: " + model_name}};
  nlohmann::json params = nlohmann::json::array();
  const auto* cat = find_catalog_entry(model_name);
  for (size_t i = 0; i < mi->parm_names.size(); ++i) {
    double def_v = 0.0, lo = -10.0, hi = 10.0;
    if (cat) {
      for (const auto& pm : cat->params) {
        if (pm.name == mi->parm_names[i]) {
          def_v = pm.default_val;
          lo = pm.lo;
          hi = pm.hi;
          break;
        }
      }
    }
    params.push_back({{"name", mi->parm_names[i]}, {"default", def_v}, {"lo", lo}, {"hi", hi}});
  }
  return {
      {"name", mi->name},
      {"model_id", mi->id},
      {"n_svar", mi->n_svar},
      {"svar_names", mi->svar_names},
      {"params", std::move(params)},
  };
}

// ---------------------------------------------------------------------------
// 1. dyn.phase_plane_2d
// ---------------------------------------------------------------------------

ToolResult run_phase_plane_2d(const WorkbenchContext& wb_ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "dyn.phase_plane_2d";
  try {
    const auto resolved = resolve_mosaic_model_and_params(wb_ctx, req, "MontbrioPazoRoxin");
    const std::string& model_name = resolved.model_name;
    const nlohmann::json& p_obj = resolved.params_obj;
    const nlohmann::json c_arr = req.contains("coupling") ? req["coupling"] : nlohmann::json::array();

    const tvb::ir::ModelInfo* mi = nullptr;
    auto ctx = build_node_ctx(model_name, p_obj, c_arr, &mi);
    const int ndim = ctx.ndim();
    if (ndim < 2) {
      throw std::invalid_argument("Model '" + model_name + "' has fewer than 2 state variables");
    }

    const int x_var = std::clamp(req.value("x_var", 0), 0, ndim - 1);
    int y_var = std::clamp(req.value("y_var", (x_var == 0 ? 1 : 0)), 0, ndim - 1);
    if (y_var == x_var) y_var = (x_var + 1) % ndim;

    double x_min = 0.0, x_max = 0.0, y_min = 0.0, y_max = 0.0;
    default_var_bounds(model_name, x_var, x_min, x_max);
    default_var_bounds(model_name, y_var, y_min, y_max);
    if (req.contains("x_min") && req["x_min"].is_number()) x_min = req["x_min"].get<double>();
    if (req.contains("x_max") && req["x_max"].is_number()) x_max = req["x_max"].get<double>();
    if (req.contains("y_min") && req["y_min"].is_number()) y_min = req["y_min"].get<double>();
    if (req.contains("y_max") && req["y_max"].is_number()) y_max = req["y_max"].get<double>();
    if (!std::isfinite(x_min) || !std::isfinite(x_max) ||
        !std::isfinite(y_min) || !std::isfinite(y_max)) {
      throw std::invalid_argument("Phase plane bounds must be finite numbers");
    }
    if (x_min > x_max) std::swap(x_min, x_max);
    if (y_min > y_max) std::swap(y_min, y_max);
    if (x_max <= x_min) x_max = x_min + 2.0;
    if (y_max <= y_min) y_max = y_min + 2.0;

    const int vec_n = std::clamp(req.value("grid_n", 20), 6, 48);
    const int null_n = std::clamp(req.value("nullcline_n", 56), 16, 128);
    const bool show_sep = req.value("show_separatrices", true);

    std::vector<double> base_u(static_cast<size_t>(ndim), 0.0);
    if (req.contains("base_state") && req["base_state"].is_array()) {
      for (size_t i = 0; i < std::min(req["base_state"].size(), base_u.size()); ++i) {
        if (req["base_state"][i].is_number()) base_u[i] = req["base_state"][i].get<double>();
      }
    }
    if (req.contains("slice_values") && req["slice_values"].is_string()) {
      const std::string slice_str = req["slice_values"].get<std::string>();
      std::stringstream ss(slice_str);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        const auto eq = tok.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
          size_t a = s.find_first_not_of(" \t\r\n");
          size_t b = s.find_last_not_of(" \t\r\n");
          return (a == std::string::npos) ? std::string{} : s.substr(a, b - a + 1);
        };
        const std::string k = trim(tok.substr(0, eq));
        const std::string v = trim(tok.substr(eq + 1));
        if (k.empty() || v.empty()) continue;
        try {
          const double dv = std::stod(v);
          for (size_t i = 0; i < mi->svar_names.size() && i < base_u.size(); ++i) {
            if (mi->svar_names[i] == k) {
              base_u[i] = dv;
              break;
            }
          }
        } catch (...) {
        }
      }
    }

    Plot2DScene scene;
    scene.id = "phase_plane";
    scene.title = model_name + " Phase Plane";
    scene.x_label = (static_cast<size_t>(x_var) < mi->svar_names.size()) ? mi->svar_names[x_var] : ("u" + std::to_string(x_var));
    scene.y_label = (static_cast<size_t>(y_var) < mi->svar_names.size()) ? mi->svar_names[y_var] : ("u" + std::to_string(y_var));
    scene.x_min = x_min;
    scene.x_max = x_max;
    scene.y_min = y_min;
    scene.y_max = y_max;

    // 1. Vector field
    std::vector<double> u = base_u;
    std::vector<double> f(static_cast<size_t>(ndim), 0.0);
    scene.arrows.reserve(static_cast<size_t>(vec_n) * static_cast<size_t>(vec_n));
    for (int j = 0; j < vec_n; ++j) {
      const double yv = y_min + (y_max - y_min) * (j + 0.5) / vec_n;
      for (int i = 0; i < vec_n; ++i) {
        const double xv = x_min + (x_max - x_min) * (i + 0.5) / vec_n;
        u[x_var] = xv;
        u[y_var] = yv;
        tvb::ir::ad::eval_single_node_f(ctx, u.data(), nullptr, f.data());
        const double fx = f[x_var];
        const double fy = f[y_var];
        if (!std::isfinite(fx) || !std::isfinite(fy)) continue;
        const double mag = std::hypot(fx, fy);
        PlotArrow arr;
        arr.x = xv;
        arr.y = yv;
        arr.dx = (mag > 1e-12) ? (fx / mag) : 0.0;
        arr.dy = (mag > 1e-12) ? (fy / mag) : 0.0;
        arr.magnitude = mag;
        scene.arrows.push_back(arr);
      }
    }

    // 2. Smooth marching-squares nullclines
    std::vector<double> fx_grid(static_cast<size_t>(null_n) * null_n, 0.0);
    std::vector<double> fy_grid(static_cast<size_t>(null_n) * null_n, 0.0);
    for (int j = 0; j < null_n; ++j) {
      const double yv = y_min + (y_max - y_min) * j / (null_n - 1);
      for (int i = 0; i < null_n; ++i) {
        const double xv = x_min + (x_max - x_min) * i / (null_n - 1);
        u[x_var] = xv;
        u[y_var] = yv;
        tvb::ir::ad::eval_single_node_f(ctx, u.data(), nullptr, f.data());
        fx_grid[static_cast<size_t>(j) * null_n + i] = f[x_var];
        fy_grid[static_cast<size_t>(j) * null_n + i] = f[y_var];
      }
    }
    append_marching_squares_nullcline(
        fx_grid, null_n, null_n, x_min, x_max, y_min, y_max,
        "d" + scene.x_label + "/dt = 0", 0x22D3EEFFu, scene.polylines);
    append_marching_squares_nullcline(
        fy_grid, null_n, null_n, x_min, x_max, y_min, y_max,
        "d" + scene.y_label + "/dt = 0", 0xF59E0BFFu, scene.polylines);

    // 3. Exact Dual<double> equilibria & stability classification
    tvb::ir::bifurcation::FindEquilibriaOptions eq_opts;
    eq_opts.n_starts = std::clamp(req.value("n_starts", 64), 4, 256);
    eq_opts.bounds.resize(static_cast<size_t>(ndim));
    for (int d = 0; d < ndim; ++d) {
      if (d == x_var) {
        eq_opts.bounds[d] = {x_min, x_max};
      } else if (d == y_var) {
        eq_opts.bounds[d] = {y_min, y_max};
      } else {
        double lo = -5.0, hi = 5.0;
        default_var_bounds(model_name, d, lo, hi);
        eq_opts.bounds[d] = {lo, hi};
      }
    }
    auto eqs = tvb::ir::bifurcation::find_equilibria_node(ctx, eq_opts);

    nlohmann::json eq_json = nlohmann::json::array();
    const double raw_sep_dt = req.value("sep_dt", 0.02);
    const double sep_dt = std::isfinite(raw_sep_dt) ? std::clamp(raw_sep_dt, 1e-4, 5.0) : 0.02;
    const int sep_steps = std::clamp(req.value("sep_steps", 400), 10, 5000);
    const double sep_eps = 1e-3 * std::hypot(x_max - x_min, y_max - y_min);

    for (size_t idx = 0; idx < eqs.size(); ++idx) {
      const auto& eq = eqs[idx];
      eq_json.push_back({
          {"u", eq.u},
          {"residual", eq.residual_norm},
          {"stability", eq.stability},
          {"stable", eq.stable},
          {"n_unstable", eq.n_unstable},
          {"eig_real", eq.eig_real},
          {"eig_imag", eq.eig_imag},
      });

      PlotMarker mk;
      mk.x = eq.u[x_var];
      mk.y = eq.u[y_var];
      mk.tag = eq.stability;
      mk.label = "E" + std::to_string(idx + 1);
      mk.detail = fmt_eigs_detail(eq.stability, eq.eig_real, eq.eig_imag);
      mk.size = 7.5f;
      if (eq.stability == "stable_node" || eq.stability == "stable_focus") {
        mk.shape = "circle_filled";
        mk.color_rgba = 0x22C55EFFu;
      } else if (eq.stability == "saddle") {
        mk.shape = "cross";
        mk.color_rgba = 0xFACC15FFu;
      } else if (eq.stability == "center") {
        mk.shape = "diamond";
        mk.color_rgba = 0x60A5FAFFu;
      } else {
        mk.shape = "circle_open";
        mk.color_rgba = 0xEF4444FFu;
      }
      scene.markers.push_back(std::move(mk));

      // 4. Saddle separatrices via exact 2x2 projected Jacobian eigenvectors
      if (show_sep && eq.stability == "saddle" && ndim >= 2) {
        std::vector<double> J(static_cast<size_t>(ndim) * ndim, 0.0);
        tvb::ir::ad::eval_single_node_jac(ctx, eq.u.data(), nullptr, nullptr, 0,
                                          nullptr, J.data(), nullptr);
        const double a = J[static_cast<size_t>(x_var) * ndim + x_var];
        const double b = J[static_cast<size_t>(x_var) * ndim + y_var];
        const double c = J[static_cast<size_t>(y_var) * ndim + x_var];
        const double d = J[static_cast<size_t>(y_var) * ndim + y_var];
        const double tr = a + d;
        const double det = a * d - b * c;
        const double disc = tr * tr - 4.0 * det;
        if (disc > 0.0) {
          const double sd = std::sqrt(disc);
          const double lam_pos = 0.5 * (tr + sd);
          const double lam_neg = 0.5 * (tr - sd);
          auto eigvec_2d = [&](double lam) -> std::pair<double, double> {
            double vx = b, vy = lam - a;
            if (std::hypot(vx, vy) < 1e-10) {
              vx = lam - d;
              vy = c;
            }
            const double nrm = std::hypot(vx, vy);
            if (nrm < 1e-12) return {1.0, 0.0};
            return {vx / nrm, vy / nrm};
          };
          auto vp = eigvec_2d(lam_pos);
          auto vn = eigvec_2d(lam_neg);
          bool sep_s_lbl = false, sep_u_lbl = false;
          for (double sign : {-1.0, 1.0}) {
            // Stable manifold (backward integration -> basin boundary separatrix)
            PlotPolyline pl_s;
            pl_s.label = sep_s_lbl ? "" : "Separatrix (W^s)";
            sep_s_lbl = true;
            pl_s.color_rgba = 0xC084FCFFu;
            pl_s.dashed = true;
            pl_s.width = 1.8f;
            integrate_rk4_2d_orbit(ctx, eq.u, x_var, y_var,
                                   eq.u[x_var] + sign * sep_eps * vn.first,
                                   eq.u[y_var] + sign * sep_eps * vn.second,
                                   -sep_dt, sep_steps, x_min, x_max, y_min, y_max,
                                   pl_s.xs, pl_s.ys);
            if (pl_s.xs.size() >= 2u) scene.polylines.push_back(std::move(pl_s));

            // Unstable manifold (forward integration)
            PlotPolyline pl_u;
            pl_u.label = sep_u_lbl ? "" : "Unstable (W^u)";
            sep_u_lbl = true;
            pl_u.color_rgba = 0xFB7185FFu;
            pl_u.dashed = false;
            pl_u.width = 1.6f;
            integrate_rk4_2d_orbit(ctx, eq.u, x_var, y_var,
                                   eq.u[x_var] + sign * sep_eps * vp.first,
                                   eq.u[y_var] + sign * sep_eps * vp.second,
                                   sep_dt, sep_steps, x_min, x_max, y_min, y_max,
                                   pl_u.xs, pl_u.ys);
            if (pl_u.xs.size() >= 2u) scene.polylines.push_back(std::move(pl_u));
          }
        }
      }
    }

    // 5. Optional user-seeded RK4 trajectories
    if (req.contains("orbit_seeds") && req["orbit_seeds"].is_array()) {
      const double raw_orb_dt = req.value("orbit_dt", 0.05);
      const double orb_dt = std::isfinite(raw_orb_dt) ? std::clamp(raw_orb_dt, 1e-4, 5.0) : 0.05;
      const int orb_steps = std::clamp(req.value("orbit_steps", 800), 10, 5000);
      bool orb_lbl = false;
      int seed_count = 0;
      for (const auto& sd : req["orbit_seeds"]) {
        if (!sd.is_array() || sd.size() < 2) continue;
        if (!sd[0].is_number() || !sd[1].is_number()) continue;
        const double x0 = sd[0].get<double>();
        const double y0 = sd[1].get<double>();
        if (!std::isfinite(x0) || !std::isfinite(y0)) continue;
        ++seed_count;
        PlotPolyline pl;
        pl.label = orb_lbl ? "" : "Orbit";
        orb_lbl = true;
        pl.color_rgba = 0xF8FAFCFFu;
        pl.width = 1.8f;
        integrate_rk4_2d_orbit(ctx, base_u, x_var, y_var,
                               x0, y0,
                               orb_dt, orb_steps, x_min, x_max, y_min, y_max,
                               pl.xs, pl.ys);
        if (pl.xs.size() >= 2u) scene.polylines.push_back(std::move(pl));
        PlotMarker sm;
        sm.label = "S" + std::to_string(seed_count);
        sm.detail = "Orbit seed (" + std::to_string(x0) + ", " + std::to_string(y0) + ")";
        sm.x = x0;
        sm.y = y0;
        sm.shape = "circle_open";
        sm.color_rgba = 0x38BDF8FFu;
        sm.size = 4.5f;
        sm.tag = "orbit_seed";
        scene.markers.push_back(std::move(sm));
      }
      if (seed_count > 0) {
        scene.badges.push_back({"Orbits", std::to_string(seed_count), 0x38BDF8FFu});
      }
    }

    const nlohmann::json active_params = extract_resolved_params_json(*mi, ctx);
    const std::string regime_label = req.value("label", std::string());
    nlohmann::json dr = {
        {"kind", "point"},
        {"label", regime_label},
        {"model", model_name},
        {"params", active_params},
        {"equilibria", eq_json},
    };

    res.ok = true;
    res.created_types = {"DynamicsRange"};
    if (!regime_label.empty() && wb_ctx.dao != nullptr && wb_ctx.project_id > 0) {
      std::string regime_gid;
      std::string store_err;
      if (wb_ctx.dao->store_json_artifact(wb_ctx.project_id, "DynamicalRegime", regime_label,
                                          "[" + model_name + "]", dr.dump(2), &regime_gid,
                                          /*upsert_by_title=*/true, 0, {}, &store_err)) {
        dr["regime_gid"] = regime_gid;
        res.created_gids = {regime_gid};
        res.created_types = {"DynamicalRegime"};
      } else {
        std::fprintf(stderr, "dyn.phase_plane_2d: failed storing DynamicalRegime '%s': %s\n",
                     regime_label.c_str(), store_err.c_str());
      }
    }
    res.summary = (regime_label.empty() ? model_name : (regime_label + " (" + model_name + ")")) +
                  ": " + std::to_string(eqs.size()) + " equilibrium(a) found";
    res.payload = {
        {"label", regime_label},
        {"model", model_name},
        {"x_var_name", scene.x_label},
        {"y_var_name", scene.y_label},
        {"n_equilibria", eqs.size()},
        {"equilibria", eq_json},
        {"inherited_from_mosaic", resolved.inherited_from_mosaic},
        {"dynamics_range", std::move(dr)},
    };
    res.scenes.push_back(std::move(scene));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolResult run_phase_plane_2d(const nlohmann::json& req) {
  return run_phase_plane_2d(WorkbenchContext{}, req);
}

// ---------------------------------------------------------------------------
// 2. dyn.continue_1d (AUTO-2000 1-Parameter Equilibrium + Limit-Cycle Branching)
// ---------------------------------------------------------------------------

ToolResult run_continue_1d(const WorkbenchContext& wb_ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "dyn.continue_1d";
  try {
    const auto resolved = resolve_mosaic_model_and_params(wb_ctx, req, "MontbrioPazoRoxin");
    const std::string& model_name = resolved.model_name;
    std::string param_name = req.value("param_name", std::string("eta"));
    const nlohmann::json& p_obj = resolved.params_obj;
    const nlohmann::json c_arr = req.contains("coupling") ? req["coupling"] : nlohmann::json::array();

    const tvb::ir::ModelInfo* mi = nullptr;
    auto ctx = build_node_ctx(model_name, p_obj, c_arr, &mi);
    int pidx = find_param_index(*mi, param_name);
    bool auto_switched_param = false;
    if (pidx < 0 && !mi->parm_names.empty()) {
      // Fallback to a sensible parameter on the active model when the stored param
      // (e.g. default "eta") does not exist on the selected/inherited model.
      pidx = find_param_index(*mi, "I");
      if (pidx < 0) pidx = find_param_index(*mi, "a");
      if (pidx < 0) pidx = find_param_index(*mi, "G");
      if (pidx < 0) pidx = 0;
      param_name = mi->parm_names[static_cast<size_t>(pidx)];
      auto_switched_param = true;
    }
    if (pidx < 0) {
      throw std::invalid_argument("Parameter '" + param_name + "' not found on model '" + model_name + "'");
    }

    const int state_var = std::clamp(req.value("state_var", 0), 0, ctx.ndim() - 1);
    const double p_cur = ctx.base_params[static_cast<size_t>(pidx)];
    double p_min = req.value("p_min", p_cur - 5.0);
    double p_max = req.value("p_max", p_cur + 5.0);
    if (auto_switched_param) {
      if (const auto* cat = find_catalog_entry(model_name)) {
        for (const auto& pm : cat->params) {
          if (pm.name == param_name && pm.hi > pm.lo) {
            p_min = pm.lo;
            p_max = pm.hi;
            break;
          }
        }
      }
    }
    if (!std::isfinite(p_min) || !std::isfinite(p_max)) {
      throw std::invalid_argument("Continuation bounds p_min/p_max must be finite");
    }
    if (p_min > p_max) std::swap(p_min, p_max);
    if (p_max <= p_min) {
      throw std::invalid_argument("Continuation requires p_max > p_min");
    }
    const bool continue_lc = req.value("continue_lc", true);
    const int nmx = std::clamp(req.value("nmx", 400), 20, 4000);
    const double ds = req.value("ds", 0.005);
    const double dsmax = req.value("dsmax", 0.2);

    // Seed equilibrium u0
    std::vector<double> u0;
    if (req.contains("u0") && req["u0"].is_array() &&
        static_cast<int>(req["u0"].size()) == ctx.ndim()) {
      for (const auto& v : req["u0"]) u0.push_back(v.get<double>());
    } else {
      tvb::ir::bifurcation::FindEquilibriaOptions eq_opts;
      eq_opts.n_starts = 64;
      eq_opts.bounds.resize(static_cast<size_t>(ctx.ndim()));
      for (int d = 0; d < ctx.ndim(); ++d) {
        double lo = -5.0, hi = 5.0;
        default_var_bounds(model_name, d, lo, hi);
        eq_opts.bounds[d] = {lo, hi};
      }
      auto eqs = tvb::ir::bifurcation::find_equilibria_node(ctx, eq_opts);
      if (eqs.empty()) {
        throw std::runtime_error("No starting equilibrium found for " + model_name + " at " + param_name + "=" + std::to_string(p_cur));
      }
      // Prefer a stable equilibrium when available
      size_t best = 0;
      for (size_t i = 0; i < eqs.size(); ++i) {
        if (eqs[i].stable) {
          best = i;
          break;
        }
      }
      u0 = eqs[best].u;
    }

    auto make_cfg = [&](double signed_ds) {
      tvb::ir::bifurcation::ContinuationConfig cfg;
      cfg.ips = 1;
      cfg.isw = 1;
      cfg.ilp = 1;
      cfg.isp = 2;
      cfg.nmx = nmx;
      cfg.npr = nmx;
      cfg.ds = signed_ds;
      cfg.dsmin = std::min(1e-5, std::fabs(signed_ds) * 0.05);
      cfg.dsmax = dsmax;
      cfg.rl0 = p_min;
      cfg.rl1 = p_max;
      cfg.active_param_indices = {pidx};
      cfg.u0 = u0;
      return cfg;
    };

    auto r_neg = tvb::ir::bifurcation::run_auto2000_node(ctx, make_cfg(-std::fabs(ds)));
    auto r_pos = tvb::ir::bifurcation::run_auto2000_node(ctx, make_cfg(+std::fabs(ds)));

    // Stitch backward (reversed) + forward into one continuous curve
    std::vector<tvb::ir::bifurcation::BranchPoint> merged_pts;
    merged_pts.reserve(r_neg.points.size() + r_pos.points.size());
    for (auto it = r_neg.points.rbegin(); it != r_neg.points.rend(); ++it) {
      merged_pts.push_back(*it);
    }
    for (size_t i = (merged_pts.empty() ? 0u : 1u); i < r_pos.points.size(); ++i) {
      merged_pts.push_back(r_pos.points[i]);
    }

    std::vector<tvb::ir::bifurcation::SpecialPointData> all_sps;
    auto collect_sp = [&](const tvb::ir::bifurcation::ContinuationResult& r) {
      for (const auto& sp : r.special_points) {
        if (sp.ty == "LP" || sp.ty == "HB" || sp.ty == "BP") {
          bool dup = false;
          for (const auto& ex : all_sps) {
            if (ex.ty == sp.ty && std::fabs(ex.par1 - sp.par1) < 1e-4) {
              dup = true;
              break;
            }
          }
          if (!dup) all_sps.push_back(sp);
        }
      }
    };
    collect_sp(r_neg);
    collect_sp(r_pos);

    Plot2DScene scene;
    scene.id = "bifurcation_1d";
    scene.title = model_name + " — 1D Continuation (" + param_name + ")";
    scene.x_label = param_name;
    scene.y_label = (static_cast<size_t>(state_var) < mi->svar_names.size())
                        ? mi->svar_names[state_var]
                        : ("u" + std::to_string(state_var));

    split_and_append_branch_polylines(
        merged_pts, state_var, /*is_lc=*/false,
        0x22C55EFFu, 0xEF4444FFu, "Stable eq.", "Unstable eq.", scene.polylines);

    // Optional Hopf limit-cycle continuation
    int lc_branches = 0;
    nlohmann::json sp_json = nlohmann::json::array();
    int lp_count = 0, hb_count = 0;

    for (const auto& sp : all_sps) {
      if (sp.ty == "LP") ++lp_count;
      if (sp.ty == "HB") ++hb_count;

      double l1 = std::numeric_limits<double>::quiet_NaN();
      std::string hopf_kind;
      if (sp.ty == "HB") {
        auto eval_f = [&](const double* u, double p0, double /*p1*/, double* fo) {
          std::vector<double> pw = ctx.base_params;
          pw[static_cast<size_t>(pidx)] = p0;
          tvb::ir::ad::eval_single_node_f(ctx, u, pw.data(), fo);
        };
        std::vector<double> J(static_cast<size_t>(ctx.ndim()) * ctx.ndim(), 0.0);
        std::vector<double> pw = ctx.base_params;
        pw[static_cast<size_t>(pidx)] = sp.par1;
        tvb::ir::ad::eval_single_node_jac(ctx, sp.u.data(), pw.data(), nullptr, 0,
                                          nullptr, J.data(), nullptr);
        double omega = (sp.period > 1e-9) ? (2.0 * 3.14159265358979323846 / sp.period) : 0.0;
        if (!(omega > 1e-6)) {
          std::vector<double> wr, wi;
          if (tvb::ir::bifurcation::compute_real_eigenvalues(ctx.ndim(), J.data(), wr, wi)) {
            double best_re = 1e30;
            for (size_t ei = 0; ei < wr.size(); ++ei) {
              if (std::fabs(wi[ei]) > 1e-6 && std::fabs(wr[ei]) < best_re) {
                best_re = std::fabs(wr[ei]);
                omega = std::fabs(wi[ei]);
              }
            }
          }
        }
        if (omega > 1e-6 && tvb::ir::bifurcation::detail::compute_first_lyapunov(
                eval_f, ctx.ndim(), sp.u.data(), sp.par1, 0.0, omega, J.data(), l1)) {
          hopf_kind = (l1 < 0.0) ? "supercritical" : "subcritical";
        }
      }

      PlotMarker mk;
      mk.x = sp.par1;
      mk.y = (static_cast<size_t>(state_var) < sp.u.size()) ? sp.u[state_var] : 0.0;
      mk.tag = sp.ty;
      mk.label = sp.ty + std::to_string(sp.ty == "LP" ? lp_count : (sp.ty == "HB" ? hb_count : sp.lab));
      mk.shape = "diamond";
      mk.color_rgba = special_point_color(sp.ty);
      mk.size = 8.0f;
      char dbuf[160];
      if (std::isfinite(l1)) {
        std::snprintf(dbuf, sizeof(dbuf), "%s (%s) at %s=%.4g, l1=%.3g",
                      sp.ty.c_str(), hopf_kind.c_str(), param_name.c_str(), sp.par1, l1);
      } else {
        std::snprintf(dbuf, sizeof(dbuf), "%s at %s=%.4g", sp.ty.c_str(), param_name.c_str(), sp.par1);
      }
      mk.detail = dbuf;
      scene.markers.push_back(std::move(mk));

      nlohmann::json sj = {
          {"type", sp.ty},
          {"par1", sp.par1},
          {"u", sp.u},
          {"period", sp.period},
      };
      if (std::isfinite(l1)) {
        sj["l1"] = l1;
        sj["hopf_kind"] = hopf_kind;
      }
      sp_json.push_back(std::move(sj));

      if (continue_lc && sp.ty == "HB" && lc_branches < 2) {
        tvb::ir::bifurcation::ContinuationConfig lcc;
        lcc.ips = 2;
        lcc.irs = sp.lab;
        lcc.isw = 1;
        lcc.ilp = 1;
        lcc.isp = 2;
        lcc.nmx = std::min(nmx, 250);
        lcc.npr = lcc.nmx;
        lcc.ntst = 30;
        lcc.ncol = 4;
        lcc.ds = 0.05;
        lcc.dsmin = 1e-4;
        lcc.dsmax = 0.2;
        lcc.rl0 = p_min;
        lcc.rl1 = p_max;
        lcc.active_param_indices = {pidx};
        lcc.has_restart_sp = true;
        lcc.restart_sp = sp;
        auto lc_res = tvb::ir::bifurcation::run_auto2000_node(ctx, lcc);
        if (!lc_res.points.empty()) {
          ++lc_branches;
          split_and_append_branch_polylines(
              lc_res.points, state_var, /*is_lc=*/true,
              0x38BDF8FFu, 0xFB923CFFu, "Stable LC", "Unstable LC", scene.polylines);
          for (const auto& lsp : lc_res.special_points) {
            if (lsp.ty == "PD" || lsp.ty == "LPC" || lsp.ty == "TR") {
              PlotMarker lmk;
              lmk.x = lsp.par1;
              lmk.y = (static_cast<size_t>(state_var) < lsp.u.size()) ? lsp.u[state_var] : 0.0;
              lmk.tag = lsp.ty;
              lmk.label = lsp.ty;
              lmk.detail = lsp.ty + " at " + param_name + "=" + std::to_string(lsp.par1);
              lmk.shape = "triangle";
              lmk.color_rgba = special_point_color(lsp.ty);
              lmk.size = 7.5f;
              scene.markers.push_back(std::move(lmk));
              sp_json.push_back({{"type", lsp.ty}, {"par1", lsp.par1}, {"u", lsp.u}, {"period", lsp.period}});
            }
          }
        }
      }
    }

    // Compute clean axis bounds from all polylines
    double xmin = p_min, xmax = p_max;
    double ymin = std::numeric_limits<double>::infinity();
    double ymax = -std::numeric_limits<double>::infinity();
    for (const auto& pl : scene.polylines) {
      for (double yv : pl.ys) {
        if (std::isfinite(yv)) {
          ymin = std::min(ymin, yv);
          ymax = std::max(ymax, yv);
        }
      }
    }
    if (!std::isfinite(ymin) || ymax <= ymin) {
      ymin = -1.0;
      ymax = 1.0;
    } else {
      const double pad = 0.08 * (ymax - ymin);
      ymin -= pad;
      ymax += pad;
    }
    scene.x_min = xmin;
    scene.x_max = xmax;
    scene.y_min = ymin;
    scene.y_max = ymax;

    // Compute suggested parameter range bracketing detected LP/HB bifurcation points (~15% padding)
    nlohmann::json bif_points = nlohmann::json::array();
    double bif_lo = std::numeric_limits<double>::infinity();
    double bif_hi = -std::numeric_limits<double>::infinity();
    int lp_bi = 0, hb_bi = 0;
    for (const auto& sp : all_sps) {
      if (sp.ty == "LP" || sp.ty == "HB") {
        const std::string lbl = (sp.ty == "LP")
                                    ? ("LP" + std::to_string(++lp_bi))
                                    : ("HB" + std::to_string(++hb_bi));
        bif_points.push_back({{"label", lbl}, {"type", sp.ty}, {"value", sp.par1}});
        if (std::isfinite(sp.par1) && sp.par1 >= p_min && sp.par1 <= p_max) {
          bif_lo = std::min(bif_lo, sp.par1);
          bif_hi = std::max(bif_hi, sp.par1);
        }
      }
    }
    double suggested_lo = p_min;
    double suggested_hi = p_max;
    if (std::isfinite(bif_lo) && std::isfinite(bif_hi)) {
      const double span = bif_hi - bif_lo;
      const double pad = (span > 1e-6) ? (0.15 * span) : (0.15 * std::max(1e-3, p_max - p_min));
      suggested_lo = std::clamp(bif_lo - pad, p_min, p_max);
      suggested_hi = std::clamp(bif_hi + pad, p_min, p_max);
      if (suggested_hi <= suggested_lo) {
        suggested_lo = p_min;
        suggested_hi = p_max;
      }
    }

    const nlohmann::json active_params = extract_resolved_params_json(*mi, ctx);
    res.ok = true;
    res.created_types = {"DynamicsRange"};
    res.summary = model_name + " (" + param_name + "): " +
                  std::to_string(merged_pts.size()) + " pts, " +
                  std::to_string(lp_count) + " LP, " +
                  std::to_string(hb_count) + " HB, " +
                  std::to_string(lc_branches) + " LC branch(es)";
    res.payload = {
        {"model", model_name},
        {"param_name", param_name},
        {"n_points", merged_pts.size()},
        {"n_lp", lp_count},
        {"n_hb", hb_count},
        {"n_lc_branches", lc_branches},
        {"special_points", std::move(sp_json)},
        {"inherited_from_mosaic", resolved.inherited_from_mosaic},
        {"dynamics_range", {
            {"kind", "range_1d"},
            {"model", model_name},
            {"params", active_params},
            {"param_name", param_name},
            {"p_min", p_min},
            {"p_max", p_max},
            {"suggested_lo", suggested_lo},
            {"suggested_hi", suggested_hi},
            {"bifurcation_points", std::move(bif_points)},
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

ToolResult run_continue_1d(const nlohmann::json& req) {
  return run_continue_1d(WorkbenchContext{}, req);
}

// ---------------------------------------------------------------------------
// 3. dyn.continue_codim2 (AUTO-2000 2-Parameter Fold/Hopf Curves + CP/BT/GH)
// ---------------------------------------------------------------------------

ToolResult run_continue_codim2(const WorkbenchContext& wb_ctx, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "dyn.continue_codim2";
  try {
    const auto resolved = resolve_mosaic_model_and_params(wb_ctx, req, "MontbrioPazoRoxin");
    const std::string& model_name = resolved.model_name;
    std::string param1 = req.value("param1", std::string("eta"));
    std::string param2 = req.value("param2", std::string("J"));
    const std::string seed_type = req.value("seed_type", std::string("auto"));
    const nlohmann::json& p_obj = resolved.params_obj;
    const nlohmann::json c_arr = req.contains("coupling") ? req["coupling"] : nlohmann::json::array();

    const tvb::ir::ModelInfo* mi = nullptr;
    auto ctx = build_node_ctx(model_name, p_obj, c_arr, &mi);
    int pidx1 = find_param_index(*mi, param1);
    int pidx2 = find_param_index(*mi, param2);
    bool switched_p1 = false;
    bool switched_p2 = false;
    if ((pidx1 < 0 || pidx2 < 0) && mi->parm_names.size() >= 2u) {
      if (pidx1 < 0) {
        pidx1 = find_param_index(*mi, "I");
        if (pidx1 < 0) pidx1 = find_param_index(*mi, "a");
        if (pidx1 < 0) pidx1 = 0;
        if (pidx1 == pidx2) pidx1 = (pidx2 == 0) ? 1 : 0;
        param1 = mi->parm_names[static_cast<size_t>(pidx1)];
        switched_p1 = true;
      }
      if (pidx2 < 0 || pidx2 == pidx1) {
        pidx2 = (pidx1 == 0) ? 1 : 0;
        param2 = mi->parm_names[static_cast<size_t>(pidx2)];
        switched_p2 = true;
      }
    }
    if (pidx1 < 0 || pidx2 < 0) {
      throw std::invalid_argument("Parameters '" + param1 + "' / '" + param2 +
                                  "' not found on model '" + model_name + "'");
    }
    if (pidx1 == pidx2) {
      throw std::invalid_argument("Codim-2 continuation requires two distinct parameters (both '" +
                                  param1 + "')");
    }

    const double p1_cur = ctx.base_params[static_cast<size_t>(pidx1)];
    const double p2_cur = ctx.base_params[static_cast<size_t>(pidx2)];
    double p1_min = req.value("p1_min", p1_cur - 6.0);
    double p1_max = req.value("p1_max", p1_cur + 6.0);
    double p2_min = req.value("p2_min", p2_cur - 10.0);
    double p2_max = req.value("p2_max", p2_cur + 15.0);
    if (switched_p1 || switched_p2) {
      if (const auto* cat = find_catalog_entry(model_name)) {
        for (const auto& pm : cat->params) {
          if (switched_p1 && pm.name == param1 && pm.hi > pm.lo) {
            p1_min = pm.lo;
            p1_max = pm.hi;
          }
          if (switched_p2 && pm.name == param2 && pm.hi > pm.lo) {
            p2_min = pm.lo;
            p2_max = pm.hi;
          }
        }
      }
    }
    if (!std::isfinite(p1_min) || !std::isfinite(p1_max) ||
        !std::isfinite(p2_min) || !std::isfinite(p2_max)) {
      throw std::invalid_argument("Codim-2 continuation bounds must be finite");
    }
    if (p1_min > p1_max) std::swap(p1_min, p1_max);
    if (p2_min > p2_max) std::swap(p2_min, p2_max);
    if (p1_max <= p1_min || p2_max <= p2_min) {
      throw std::invalid_argument("Codim-2 continuation requires p1_max > p1_min and p2_max > p2_min");
    }
    const int nmx = std::clamp(req.value("nmx", 400), 20, 4000);

    // Step 1: Run 1D continuation along param1 to automatically locate LP / HB seeds
    tvb::ir::bifurcation::FindEquilibriaOptions eq_opts;
    eq_opts.n_starts = 64;
    eq_opts.bounds.resize(static_cast<size_t>(ctx.ndim()));
    for (int d = 0; d < ctx.ndim(); ++d) {
      double lo = -5.0, hi = 5.0;
      default_var_bounds(model_name, d, lo, hi);
      eq_opts.bounds[d] = {lo, hi};
    }
    auto eqs = tvb::ir::bifurcation::find_equilibria_node(ctx, eq_opts);
    if (eqs.empty()) {
      throw std::runtime_error("No starting equilibrium found for codim-2 seed search");
    }

    auto find_1d_seed = [&](double sds) {
      tvb::ir::bifurcation::ContinuationConfig c1;
      c1.ips = 1;
      c1.isw = 1;
      c1.ilp = 1;
      c1.isp = 2;
      c1.nmx = 350;
      c1.npr = 350;
      c1.ds = sds;
      c1.dsmin = 1e-5;
      c1.dsmax = 0.2;
      c1.rl0 = p1_min;
      c1.rl1 = p1_max;
      c1.active_param_indices = {pidx1};
      c1.u0 = eqs[0].u;
      return tvb::ir::bifurcation::run_auto2000_node(ctx, c1);
    };

    auto s_neg = find_1d_seed(-0.005);
    auto s_pos = find_1d_seed(+0.005);

    std::vector<tvb::ir::bifurcation::SpecialPointData> seeds;
    auto take_seeds = [&](const tvb::ir::bifurcation::ContinuationResult& r) {
      for (const auto& sp : r.special_points) {
        const bool match = (seed_type == "auto" && (sp.ty == "LP" || sp.ty == "HB")) ||
                           (sp.ty == seed_type);
        if (!match) continue;
        bool have_kind = false;
        for (const auto& ex : seeds) {
          if (ex.ty == sp.ty) {
            have_kind = true;
            break;
          }
        }
        if (!have_kind) seeds.push_back(sp);
      }
    };
    take_seeds(s_neg);
    take_seeds(s_pos);

    if (seeds.empty()) {
      throw std::runtime_error("No LP or HB seed bifurcation found along " + param1 +
                               " in [" + std::to_string(p1_min) + ", " + std::to_string(p1_max) + "]");
    }

    Plot2DScene scene;
    scene.id = "bifurcation_2d";
    scene.title = model_name + " — Codim-2 Map (" + param1 + ", " + param2 + ")";
    scene.x_label = param1;
    scene.y_label = param2;
    scene.x_min = p1_min;
    scene.x_max = p1_max;
    scene.y_min = p2_min;
    scene.y_max = p2_max;

    nlohmann::json codim2_sps = nlohmann::json::array();
    size_t total_pts = 0;

    for (const auto& seed : seeds) {
      auto run_dir = [&](double sds) {
        tvb::ir::bifurcation::ContinuationConfig c2;
        c2.ips = 1;
        c2.irs = seed.lab;
        c2.isw = 2;
        c2.ilp = 0;
        c2.isp = 0;
        c2.nmx = nmx;
        c2.npr = nmx;
        c2.ds = sds;
        c2.dsmin = 1e-4;
        c2.dsmax = 0.25;
        c2.rl0 = p1_min;
        c2.rl1 = p1_max;
        c2.a0 = -1e30;
        c2.a1 = 1e30;
        c2.detect_codim2 = true;
        c2.active_param_indices = {pidx1, pidx2};
        c2.has_restart_sp = true;
        c2.restart_sp = seed;
        return tvb::ir::bifurcation::run_auto2000_node(ctx, c2);
      };

      auto b_neg = run_dir(-0.05);
      auto b_pos = run_dir(+0.05);

      PlotPolyline pl;
      pl.label = (seed.ty == "LP") ? "Fold (LP) curve" : "Hopf (HB) curve";
      pl.color_rgba = (seed.ty == "LP") ? 0xF97316FFu : 0x38BDF8FFu;
      pl.width = 2.2f;

      auto push_pt = [&](const tvb::ir::bifurcation::BranchPoint& bp) {
        if (bp.par1 >= p1_min - 0.5 && bp.par1 <= p1_max + 0.5 &&
            bp.par2 >= p2_min - 0.5 && bp.par2 <= p2_max + 0.5) {
          pl.xs.push_back(bp.par1);
          pl.ys.push_back(bp.par2);
        }
      };
      for (auto it = b_neg.points.rbegin(); it != b_neg.points.rend(); ++it) push_pt(*it);
      for (size_t i = 1; i < b_pos.points.size(); ++i) push_pt(b_pos.points[i]);

      total_pts += pl.xs.size();
      if (pl.xs.size() >= 2u) scene.polylines.push_back(std::move(pl));

      auto collect_c2 = [&](const tvb::ir::bifurcation::ContinuationResult& r) {
        for (const auto& sp : r.special_points) {
          if (sp.ty == "CP" || sp.ty == "BT" || sp.ty == "GH" || sp.ty == "ZH" || sp.ty == "HH") {
            bool dup = false;
            for (const auto& ex : codim2_sps) {
              if (ex["type"] == sp.ty &&
                  std::fabs(ex["par1"].get<double>() - sp.par1) < 1e-3 &&
                  std::fabs(ex["par2"].get<double>() - sp.par2) < 1e-3) {
                dup = true;
                break;
              }
            }
            if (dup) continue;
            codim2_sps.push_back({{"type", sp.ty}, {"par1", sp.par1}, {"par2", sp.par2}, {"u", sp.u}});
            PlotMarker mk;
            mk.x = sp.par1;
            mk.y = sp.par2;
            mk.tag = sp.ty;
            mk.label = sp.ty;
            char dbuf[128];
            std::snprintf(dbuf, sizeof(dbuf), "%s at (%s=%.4g, %s=%.4g)",
                          sp.ty.c_str(), param1.c_str(), sp.par1, param2.c_str(), sp.par2);
            mk.detail = dbuf;
            mk.shape = "diamond";
            mk.color_rgba = special_point_color(sp.ty);
            mk.size = 9.0f;
            scene.markers.push_back(std::move(mk));
          }
        }
      };
      collect_c2(b_neg);
      collect_c2(b_pos);
    }

    double sug_p1_lo = p1_min, sug_p1_hi = p1_max;
    double sug_p2_lo = p2_min, sug_p2_hi = p2_max;
    {
      double c1_lo = std::numeric_limits<double>::infinity();
      double c1_hi = -std::numeric_limits<double>::infinity();
      double c2_lo = std::numeric_limits<double>::infinity();
      double c2_hi = -std::numeric_limits<double>::infinity();
      for (const auto& pl : scene.polylines) {
        for (size_t i = 0; i < pl.xs.size() && i < pl.ys.size(); ++i) {
          const double xv = pl.xs[i], yv = pl.ys[i];
          if (xv >= p1_min && xv <= p1_max && yv >= p2_min && yv <= p2_max) {
            c1_lo = std::min(c1_lo, xv);
            c1_hi = std::max(c1_hi, xv);
            c2_lo = std::min(c2_lo, yv);
            c2_hi = std::max(c2_hi, yv);
          }
        }
      }
      if (std::isfinite(c1_lo) && c1_hi > c1_lo + 1e-6) {
        const double pad1 = 0.15 * (c1_hi - c1_lo);
        sug_p1_lo = std::clamp(c1_lo - pad1, p1_min, p1_max);
        sug_p1_hi = std::clamp(c1_hi + pad1, p1_min, p1_max);
      }
      if (std::isfinite(c2_lo) && c2_hi > c2_lo + 1e-6) {
        const double pad2 = 0.15 * (c2_hi - c2_lo);
        sug_p2_lo = std::clamp(c2_lo - pad2, p2_min, p2_max);
        sug_p2_hi = std::clamp(c2_hi + pad2, p2_min, p2_max);
      }
    }

    const nlohmann::json active_params = extract_resolved_params_json(*mi, ctx);
    res.ok = true;
    res.created_types = {"DynamicsRange"};
    res.summary = model_name + " (" + param1 + ", " + param2 + "): " +
                  std::to_string(total_pts) + " pts, " +
                  std::to_string(codim2_sps.size()) + " codim-2 point(s)";
    res.payload = {
        {"model", model_name},
        {"param1", param1},
        {"param2", param2},
        {"n_points", total_pts},
        {"codim2_points", std::move(codim2_sps)},
        {"inherited_from_mosaic", resolved.inherited_from_mosaic},
        {"dynamics_range", {
            {"kind", "range_2d"},
            {"model", model_name},
            {"params", active_params},
            {"param1", param1},
            {"param2", param2},
            {"p1_min", p1_min},
            {"p1_max", p1_max},
            {"p2_min", p2_min},
            {"p2_max", p2_max},
            {"suggested_p1_lo", sug_p1_lo},
            {"suggested_p1_hi", sug_p1_hi},
            {"suggested_p2_lo", sug_p2_lo},
            {"suggested_p2_hi", sug_p2_hi},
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

ToolResult run_continue_codim2(const nlohmann::json& req) {
  return run_continue_codim2(WorkbenchContext{}, req);
}

// ---------------------------------------------------------------------------
// P1-A: Custom Symbolic Neural Mass Model (ExprVm) & Limit-Cycle iPRC / Poincare
// ---------------------------------------------------------------------------

namespace {

std::string trim_copy_dyn(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  const size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

std::vector<std::string> split_trim_dyn(const std::string& s, char delim) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, delim)) {
    std::string t = trim_copy_dyn(item);
    if (!t.empty()) out.push_back(std::move(t));
  }
  return out;
}

}  // namespace

nlohmann::json custom_expr_preset_params(const std::string& preset_name) {
  if (preset_name == "FitzHughNagumo") {
    return {
        {"preset", "FitzHughNagumo"},
        {"model_name", "CustomFHN"},
        {"state_vars", "V, W"},
        {"parameters", "a=0.7, b=0.8, tau=12.5, I_ext=0.5"},
        {"equations", "dV = V - (V*V*V)/3.0 - W + I_ext + c_0;\ndW = (V + a - b*W) / tau"},
        {"cvar_indices", "0"},
    };
  }
  if (preset_name == "ThetaNeuron") {
    return {
        {"preset", "ThetaNeuron"},
        {"model_name", "CustomTheta"},
        {"state_vars", "theta, I_syn"},
        {"parameters", "eta=-0.4, J=2.5, tau_s=4.0"},
        {"equations",
         "let r = (1.0 - cos(theta));\n"
         "dtheta = (1.0 - cos(theta)) + (1.0 + cos(theta)) * (eta + J * I_syn + c_0);\n"
         "dI_syn = (-I_syn + r) / tau_s"},
        {"cvar_indices", "0"},
    };
  }
  if (preset_name == "WilsonCowan2D") {
    return {
        {"preset", "WilsonCowan2D"},
        {"model_name", "CustomWC"},
        {"state_vars", "E, I"},
        {"parameters", "w_ee=12.0, w_ei=10.0, w_ie=10.0, w_ii=2.0, P=1.25, Q=0.0, tau_e=10.0, tau_i=10.0"},
        {"equations",
         "let se = 1.0 / (1.0 + exp(-(w_ee*E - w_ei*I + P + c_0)));\n"
         "let si = 1.0 / (1.0 + exp(-(w_ie*E - w_ii*I + Q)));\n"
         "dE = (-E + se) / tau_e;\n"
         "dI = (-I + si) / tau_i"},
        {"cvar_indices", "0"},
    };
  }
  if (preset_name == "RobinsonCorticothalamic") {
    return {
        {"preset", "RobinsonCorticothalamic"},
        {"model_name", "CustomRobinson"},
        {"state_vars", "phi_e, dphi_e, V_e, V_t"},
        {"parameters", "gamma_e=0.116, alpha=0.083, beta=0.77, nu_ee=1.2, nu_ei=-1.8, nu_es=0.8, nu_se=1.0, Q_max=0.34, theta_thr=13.0, sigma_r=3.8"},
        {"equations",
         "let Q_e = Q_max / (1.0 + exp(-(V_e - theta_thr) / sigma_r));\n"
         "let Q_t = Q_max / (1.0 + exp(-(V_t - theta_thr) / sigma_r));\n"
         "dphi_e = dphi_e;\n"
         "ddphi_e = gamma_e * gamma_e * (Q_e - phi_e) - 2.0 * gamma_e * dphi_e;\n"
         "dV_e = alpha * beta * (nu_ee * phi_e + nu_ei * Q_e + nu_es * Q_t + c_0 - V_e);\n"
         "dV_t = alpha * beta * (nu_se * phi_e - V_t)"},
        {"cvar_indices", "0"},
    };
  }
  if (preset_name == "SupHopfNormalForm") {
    return {
        {"preset", "SupHopfNormalForm"},
        {"model_name", "CustomHopf"},
        {"state_vars", "x, y"},
        {"parameters", "a=0.25, omega=1.0"},
        {"equations",
         "let r2 = x*x + y*y;\n"
         "dx = (a - r2)*x - omega*y + c_0;\n"
         "dy = omega*x + (a - r2)*y"},
        {"cvar_indices", "0"},
    };
  }
  return nlohmann::json::object();
}

ToolSpec spec_model_custom_expr() {
  ToolSpec s;
  s.id = "model.custom_expr";
  s.title = "Custom Symbolic Model (ExprVm)";
  s.category = "dynamics";
  s.description =
      "Compile and register a custom ODE neural mass model at runtime using TVB's "
      "freestanding ExprVm bytecode/AD engine so it works in phase-plane, mosaic, and sweeps.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"preset", "Template Preset", ParamKind::Enum, "Optional ODE template preset", "Custom", 0, 0, false,
       {"Custom", "FitzHughNagumo", "ThetaNeuron", "WilsonCowan2D", "RobinsonCorticothalamic", "SupHopfNormalForm"}, ""},
      {"model_name", "Model Name", ParamKind::String, "Unique name for the custom model", "CustomFitzHugh", 0, 0, false, {}, ""},
      {"state_vars", "State Variables", ParamKind::String, "Comma-separated state variable names", "V, W", 0, 0, false, {}, ""},
      {"parameters", "Parameters (name=val)", ParamKind::String, "Comma-separated parameter defaults", "a=0.7, b=0.8, tau=12.5, I_ext=0.5", 0, 0, false, {}, ""},
      {"equations", "ODE Equations", ParamKind::String, "Semicolon/newline-separated dVar = expr equations (supports 'let tmp = ...')",
       "dV = V - (V*V*V)/3.0 - W + I_ext + c_0;\ndW = (V + a - b*W) / tau", 0, 0, false, {}, "", /*multiline=*/true},
      {"cvar_indices", "Coupling Var Indices", ParamKind::String, "Comma-separated coupling variable indices", "0", 0, 0, false, {}, ""},
  };
  return s;
}

ToolResult run_model_custom_expr(const WorkbenchContext&, const nlohmann::json& req_in) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "model.custom_expr";
  try {
    nlohmann::json req = req_in.is_object() ? req_in : nlohmann::json::object();
    const std::string preset = req.value("preset", std::string("Custom"));
    if (preset != "Custom") {
      const nlohmann::json pp = custom_expr_preset_params(preset);
      if (pp.is_object()) {
        for (auto it = pp.begin(); it != pp.end(); ++it) {
          if (!req.contains(it.key()) || (req[it.key()].is_string() && req[it.key()].get<std::string>().empty())) {
            req[it.key()] = it.value();
          }
        }
      }
    }
    tvb::models::CustomExprModelSpec spec;
    spec.name = trim_copy_dyn(req.value("model_name", std::string("CustomFitzHugh")));
    if (spec.name.empty()) throw std::invalid_argument("model_name must be non-empty");
    spec.svar_names = split_trim_dyn(req.value("state_vars", std::string("V, W")), ',');
    if (spec.svar_names.empty()) throw std::invalid_argument("state_vars must be non-empty");

    const auto p_tokens = split_trim_dyn(
        req.value("parameters", std::string("a=0.7, b=0.8, tau=12.5, I_ext=0.5")), ',');
    for (const auto& pt : p_tokens) {
      const auto eq = pt.find('=');
      if (eq == std::string::npos) {
        spec.parm_names.push_back(pt);
        spec.default_params.push_back(0.0f);
      } else {
        spec.parm_names.push_back(trim_copy_dyn(pt.substr(0, eq)));
        const float pv = std::stof(trim_copy_dyn(pt.substr(eq + 1)));
        if (!std::isfinite(pv)) {
          throw std::invalid_argument("Non-finite default value for parameter '" +
                                      spec.parm_names.back() + "'");
        }
        spec.default_params.push_back(pv);
      }
    }

    const std::string raw_eqs = req.value(
        "equations",
        std::string("dV = V - (V*V*V)/3.0 - W + I_ext + c_0; dW = (V + a - b*W) / tau"));
    std::string norm_eqs = raw_eqs;
    std::replace(norm_eqs.begin(), norm_eqs.end(), '\n', ';');
    const auto eq_lines = split_trim_dyn(norm_eqs, ';');

    spec.dfun_exprs.assign(spec.svar_names.size(), "0.0");
    size_t pos_idx = 0;
    bool uses_c0 = false;
    for (const auto& line : eq_lines) {
      if (line.find("c_0") != std::string::npos) uses_c0 = true;
      if (line.rfind("let ", 0) == 0) {
        const auto eq = line.find('=');
        if (eq != std::string::npos) {
          spec.intermediates.emplace_back(trim_copy_dyn(line.substr(4, eq - 4)),
                                          trim_copy_dyn(line.substr(eq + 1)));
        }
        continue;
      }
      const auto eq = line.find('=');
      if (eq != std::string::npos) {
        const std::string lhs = trim_copy_dyn(line.substr(0, eq));
        const std::string rhs = trim_copy_dyn(line.substr(eq + 1));
        bool matched = false;
        for (size_t i = 0; i < spec.svar_names.size(); ++i) {
          if (lhs == ("d" + spec.svar_names[i]) || lhs == ("d" + spec.svar_names[i] + "/dt") ||
              lhs == spec.svar_names[i]) {
            spec.dfun_exprs[i] = rhs;
            matched = true;
            break;
          }
        }
        if (!matched && pos_idx < spec.dfun_exprs.size()) {
          spec.dfun_exprs[pos_idx++] = rhs;
        }
      } else if (pos_idx < spec.dfun_exprs.size()) {
        spec.dfun_exprs[pos_idx++] = line;
      }
    }

    for (const auto& ct : split_trim_dyn(req.value("cvar_indices", std::string("0")), ',')) {
      const int idx = std::clamp(std::stoi(ct), 0, static_cast<int>(spec.svar_names.size()) - 1);
      spec.cvar_indices.push_back(idx);
    }
    if (spec.cvar_indices.empty()) spec.cvar_indices = {0};
    spec.stvar_indices = spec.cvar_indices;
    if (uses_c0) {
      spec.cvar_names = {"c_0"};
      spec.n_cvar = 1;
    } else {
      spec.n_cvar = static_cast<int>(spec.cvar_indices.size());
    }
    spec.sv_range_lo.assign(spec.svar_names.size(), -2.5f);
    spec.sv_range_hi.assign(spec.svar_names.size(), 2.5f);

    int model_id = -1;
    const tvb::ir::ModelInfo* mi = nullptr;
    {
      std::lock_guard<std::mutex> reg_lk(tvb_gui::runtime_model_catalog_mutex());
      auto& reg = tvb::ir::ModelRegistry::mutable_instance();
      if (const auto* ex = reg.find_by_name(spec.name)) {
        if (ex->id >= tvb::ir::kFirstDynamicCustomModelId) {
          reg.unregister_custom_expr_model(ex->id);
        } else {
          throw std::invalid_argument("Cannot override built-in model '" + spec.name + "'");
        }
      }
      model_id = reg.register_custom_expr_model(spec);
      mi = reg.find_by_id(model_id);
    }

    tvb_gui::ModelCatalogEntry cat;
    cat.name = spec.name;
    cat.model_id = model_id;
    cat.n_modes = 1;
    cat.svar_names = spec.svar_names;
    cat.svar_lo.assign(spec.svar_names.size(), -2.5);
    cat.svar_hi.assign(spec.svar_names.size(), 2.5);
    cat.cvar_indices = spec.cvar_indices;
    for (size_t i = 0; i < spec.parm_names.size(); ++i) {
      const double dv = static_cast<double>(spec.default_params[i]);
      const double span = std::max(1.0, std::fabs(dv) * 2.0);
      cat.params.push_back({spec.parm_names[i], spec.parm_names[i], "Custom parameter", dv,
                            dv - span, dv + span, span / 50.0});
    }
    tvb_gui::upsert_runtime_model_catalog_entry(std::move(cat));

    // Integrate a short RK4 preview trajectory to confirm numerical stability & plot.
    auto eval_ctx = tvb::ir::ad::NodeEvalContext::from_model_info(*mi);
    for (size_t i = 0; i < spec.default_params.size() && i < eval_ctx.base_params.size(); ++i) {
      eval_ctx.base_params[i] = static_cast<double>(spec.default_params[i]);
    }
    const int ndim = eval_ctx.ndim();
    std::vector<double> x(static_cast<size_t>(ndim), 0.1);
    std::vector<double> k1(ndim), k2(ndim), k3(ndim), k4(ndim), tmp(ndim);
    const double dt = 0.05;
    const int n_steps = 800;
    std::vector<double> ts, xs, ys;
    ts.reserve(n_steps);
    xs.reserve(n_steps);
    ys.reserve(n_steps);
    for (int step = 0; step < n_steps; ++step) {
      ts.push_back(step * dt);
      xs.push_back(x[0]);
      ys.push_back(ndim > 1 ? x[1] : 0.0);
      tvb::ir::ad::eval_single_node_f(eval_ctx, x.data(), nullptr, k1.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + 0.5 * dt * k1[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k2.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + 0.5 * dt * k2[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k3.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + dt * k3[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k4.data());
      bool finite = true;
      for (int d = 0; d < ndim; ++d) {
        x[d] += (dt / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
        if (!std::isfinite(x[d]) || std::fabs(x[d]) > 1e6) finite = false;
      }
      if (!finite) break;
    }

    Plot2DScene sc;
    sc.id = "custom_expr_preview";
    sc.title = spec.name + " Preview Trajectory";
    sc.tab_label = "Trajectory";
    sc.badges = {
        {"Model", spec.name, 0x22D3EEFFu},
        {"ID", std::to_string(model_id), 0xA855F7FFu},
        {"Vars", std::to_string(spec.svar_names.size()), 0x22C55EFFu},
        {"Params", std::to_string(spec.parm_names.size()), 0xF59E0BFFu},
    };
    sc.x_label = "t (ms)";
    sc.y_label = spec.svar_names[0];
    sc.x_min = 0.0;
    sc.x_max = ts.empty() ? 1.0 : ts.back();
    double ylo = -1.0, yhi = 1.0;
    if (!xs.empty()) {
      ylo = *std::min_element(xs.begin(), xs.end());
      yhi = *std::max_element(xs.begin(), xs.end());
      if (ndim > 1 && !ys.empty()) {
        ylo = std::min(ylo, *std::min_element(ys.begin(), ys.end()));
        yhi = std::max(yhi, *std::max_element(ys.begin(), ys.end()));
      }
    }
    const double pad = std::max(0.1, 0.1 * (yhi - ylo));
    sc.y_min = ylo - pad;
    sc.y_max = yhi + pad;
    sc.polylines.push_back({spec.svar_names[0], ts, xs, 0x22D3EEFFu, false, 2.0f});
    if (ndim > 1) sc.polylines.push_back({spec.svar_names[1], ts, ys, 0xF59E0BFFu, false, 1.8f});

    res.ok = true;
    res.created_types = {"DynamicsRange"};
    res.summary = "Registered ExprVm model '" + spec.name + "' (id=" + std::to_string(model_id) +
                  ", " + std::to_string(spec.svar_names.size()) + " vars, " +
                  std::to_string(spec.parm_names.size()) + " params)";
    res.payload = {
        {"model", spec.name},
        {"model_id", model_id},
        {"svar_names", spec.svar_names},
        {"parm_names", spec.parm_names},
        {"n_preview_steps", ts.size()},
    };
    res.scenes.push_back(std::move(sc));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

ToolSpec spec_prc_and_poincare() {
  ToolSpec s;
  s.id = "dyn.prc_and_poincare";
  s.title = "Limit-Cycle iPRC & Poincare Map";
  s.category = "dynamics";
  s.description =
      "Integrate onto a periodic orbit, extract Poincare section crossings, and compute "
      "the Malkin adjoint infinitesimal Phase Response Curve Z(phi) via exact Dual Jacobians.";
  s.exec_mode = ToolExecMode::Interactive;
  s.params = {
      {"mosaic_gid", "Mosaic Network (optional)", ParamKind::DatatypeRef, "Optional MosaicNetwork to inherit model & params", "", 0, 0, false, {}, "MosaicNetwork"},
      {"inherit_mosaic", "Inherit Mosaic", ParamKind::Bool, "Inherit model and parameters from bound Mosaic", true, 0, 1, false, {}, ""},
      {"model", "Model", ParamKind::Enum, "TVB neural mass model name", "SupHopf", 0, 0, false, all_catalog_model_names(), ""},
      {"param_name", "Parameter", ParamKind::ModelParam, "Optional bifurcation parameter override", "a", 0, 0, false, {}, ""},
      {"param_value", "Parameter Value", ParamKind::Float, "Value of param_name (e.g. past Hopf bifurcation)", 0.25, -20.0, 20.0, true, {}, ""},
      {"warmup_ms", "Warmup (ms)", ParamKind::Float, "Transient integration duration before orbit sampling", 80.0, 10.0, 1000.0, true, {}, ""},
      {"n_phase", "PRC Phase Samples", ParamKind::Int, "Phase grid resolution on [0, 2pi)", 128, 32, 512, true, {}, ""},
      {"poincare_var_idx", "Poincare Variable", ParamKind::Int, "State variable index defining the section", 0, 0, 10, true, {}, ""},
  };
  return s;
}

ToolResult run_prc_and_poincare(const WorkbenchContext& ctx_wb, const nlohmann::json& req) {
  const auto t0 = Clock::now();
  ToolResult res;
  res.tool_id = "dyn.prc_and_poincare";
  try {
    const ResolvedDynModel rdm = resolve_mosaic_model_and_params(ctx_wb, req, "SupHopf");
    std::string model_name = rdm.model_name;
    nlohmann::json params_obj = rdm.params_obj;
    const std::string p_name = req.value("param_name", std::string{});
    if (!p_name.empty() && req.contains("param_value") && req["param_value"].is_number()) {
      params_obj[p_name] = req["param_value"].get<double>();
    }
    const tvb::ir::ModelInfo* mi = nullptr;
    auto eval_ctx = build_node_ctx(model_name, params_obj, nlohmann::json::array(), &mi);
    const int ndim = eval_ctx.ndim();
    const int pvar = std::clamp(req.value("poincare_var_idx", 0), 0, ndim - 1);
    const double warmup_ms = std::clamp(req.value("warmup_ms", 80.0), 10.0, 1000.0);
    const int n_phase = std::clamp(req.value("n_phase", 128), 32, 512);

    std::vector<double> x(static_cast<size_t>(ndim), 0.25);
    if (const auto* cat = find_catalog_entry(model_name)) {
      for (int d = 0; d < ndim && static_cast<size_t>(d) < cat->svar_lo.size(); ++d) {
        x[d] = 0.5 * (cat->svar_lo[d] + cat->svar_hi[d]) + 0.2;
      }
    }
    std::vector<double> k1(ndim), k2(ndim), k3(ndim), k4(ndim), tmp(ndim);
    auto rk4_step = [&](double h) {
      tvb::ir::ad::eval_single_node_f(eval_ctx, x.data(), nullptr, k1.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + 0.5 * h * k1[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k2.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + 0.5 * h * k2[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k3.data());
      for (int d = 0; d < ndim; ++d) tmp[d] = x[d] + h * k3[d];
      tvb::ir::ad::eval_single_node_f(eval_ctx, tmp.data(), nullptr, k4.data());
      for (int d = 0; d < ndim; ++d) {
        x[d] += (h / 6.0) * (k1[d] + 2.0 * k2[d] + 2.0 * k3[d] + k4[d]);
      }
    };

    const double dt = 0.05;
    const int n_warm = static_cast<int>(std::ceil(warmup_ms / dt));
    for (int i = 0; i < n_warm; ++i) rk4_step(dt);

    const int n_samp = 4000;
    std::vector<double> traj(static_cast<size_t>(n_samp) * static_cast<size_t>(ndim), 0.0);
    std::vector<double> ts(static_cast<size_t>(n_samp), 0.0);
    double vsum = 0.0, vmin = 1e30, vmax = -1e30;
    for (int i = 0; i < n_samp; ++i) {
      ts[i] = i * dt;
      for (int d = 0; d < ndim; ++d) traj[static_cast<size_t>(i) * ndim + d] = x[d];
      vsum += x[pvar];
      vmin = std::min(vmin, x[pvar]);
      vmax = std::max(vmax, x[pvar]);
      rk4_step(dt);
    }
    const double vmean = vsum / n_samp;
    const double amp = vmax - vmin;

    std::vector<int> cross_idx;
    std::vector<double> cross_t;
    std::vector<double> poincare_y;
    for (int i = 1; i < n_samp; ++i) {
      const double y0 = traj[static_cast<size_t>(i - 1) * ndim + pvar] - vmean;
      const double y1 = traj[static_cast<size_t>(i) * ndim + pvar] - vmean;
      if (y0 < 0.0 && y1 >= 0.0) {
        const double frac = (y1 - y0 > 1e-12) ? (-y0 / (y1 - y0)) : 0.0;
        cross_idx.push_back(i);
        cross_t.push_back(ts[i - 1] + frac * dt);
        if (ndim > 1) {
          const int qvar = (pvar == 0) ? 1 : 0;
          const double q0 = traj[static_cast<size_t>(i - 1) * ndim + qvar];
          const double q1 = traj[static_cast<size_t>(i) * ndim + qvar];
          poincare_y.push_back(q0 + frac * (q1 - q0));
        }
      }
    }

    (void)ctx_wb;
    const bool is_oscillating = (amp > 1e-3 && cross_t.size() >= 2u);
    if (!is_oscillating) {
      Plot2DScene sc;
      sc.id = "prc_equilibrium";
      sc.title = model_name + " (Equilibrium Regime — No Limit Cycle)";
      sc.x_label = "t (ms)";
      sc.y_label = mi->svar_names[pvar];
      std::vector<double> ys(n_samp);
      for (int i = 0; i < n_samp; ++i) ys[i] = traj[static_cast<size_t>(i) * ndim + pvar];
      sc.x_min = 0.0;
      sc.x_max = ts.back();
      sc.y_min = vmin - 0.1 * std::max(0.1, amp);
      sc.y_max = vmax + 0.1 * std::max(0.1, amp);
      sc.polylines.push_back({mi->svar_names[pvar], ts, ys, 0x94A3B8FFu, false, 1.8f});
      res.ok = true;
      res.summary = model_name + ": Equilibrium regime — no limit cycle detected (amp=" +
                    std::to_string(amp) + "). Adjust parameter past Hopf/SNIC bifurcation.";
      res.payload = {{"model", model_name}, {"is_oscillating", false}, {"amplitude", amp}};
      res.scenes.push_back(std::move(sc));
      res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return res;
    }

    const int i0 = cross_idx[cross_idx.size() - 2];
    const int i1 = cross_idx[cross_idx.size() - 1];
    const double period = cross_t.back() - cross_t[cross_t.size() - 2];
    const int orbit_n = std::max(16, i1 - i0);
    std::vector<double> orbit_flat(static_cast<size_t>(orbit_n) * static_cast<size_t>(ndim), 0.0);
    for (int k = 0; k < orbit_n; ++k) {
      const int src = std::min(i0 + k, n_samp - 1);
      for (int d = 0; d < ndim; ++d) {
        orbit_flat[static_cast<size_t>(k) * ndim + d] = traj[static_cast<size_t>(src) * ndim + d];
      }
    }

    tvb::ir::bifurcation::PrcConfig pcfg;
    pcfg.n_phase = n_phase;
    pcfg.n_relax_cycles = 36;
    const auto prc = tvb::ir::bifurcation::compute_adjoint_prc(eval_ctx, orbit_flat, orbit_n, period, pcfg);

    // Scene 1: iPRC Z(phi)
    Plot2DScene sc_prc;
    sc_prc.id = "prc_curve";
    sc_prc.title = model_name + " Malkin Adjoint iPRC Z(phi)";
    sc_prc.tab_label = "iPRC Z(phi)";
    sc_prc.x_label = "Phase phi (rad)";
    sc_prc.y_label = "Z(phi)";
    sc_prc.x_min = 0.0;
    sc_prc.x_max = 6.283185307;
    double zlo = 0.0, zhi = 0.0;
    static const uint32_t kCols[] = {0x22D3EEFFu, 0xF59E0BFFu, 0x22C55EFFu, 0xEC4899FFu};
    for (int d = 0; d < std::min(ndim, 4); ++d) {
      std::vector<double> zd(static_cast<size_t>(prc.n_phase));
      for (int k = 0; k < prc.n_phase; ++k) {
        zd[k] = prc.Z[static_cast<size_t>(k) * ndim + d];
        zlo = std::min(zlo, zd[k]);
        zhi = std::max(zhi, zd[k]);
      }
      sc_prc.polylines.push_back({"Z_" + mi->svar_names[d], prc.phases, std::move(zd), kCols[d % 4], false, 2.0f});
    }
    const double zpad = std::max(0.1, 0.1 * (zhi - zlo));
    sc_prc.y_min = zlo - zpad;
    sc_prc.y_max = zhi + zpad;

    // Scene 2: Limit-cycle waveform over one period
    Plot2DScene sc_orb;
    sc_orb.id = "limit_cycle_waveform";
    sc_orb.title = model_name + " Limit Cycle";
    sc_orb.tab_label = "Limit Cycle";
    sc_orb.x_label = "Phase phi (rad)";
    sc_orb.y_label = "State";
    sc_orb.x_min = 0.0;
    sc_orb.x_max = 6.283185307;
    double olo = 1e30, ohi = -1e30;
    for (int d = 0; d < std::min(ndim, 4); ++d) {
      std::vector<double> od(static_cast<size_t>(prc.n_phase));
      for (int k = 0; k < prc.n_phase; ++k) {
        od[k] = prc.orbit[static_cast<size_t>(k) * ndim + d];
        olo = std::min(olo, od[k]);
        ohi = std::max(ohi, od[k]);
      }
      sc_orb.polylines.push_back({mi->svar_names[d], prc.phases, std::move(od), kCols[d % 4], false, 2.0f});
    }
    const double opad = std::max(0.05, 0.1 * (ohi - olo));
    sc_orb.y_min = olo - opad;
    sc_orb.y_max = ohi + opad;

    // Scene 3: Phase portrait + Poincare section crossings
    Plot2DScene sc_pm;
    sc_pm.id = "poincare_map";
    sc_pm.title = model_name + " Orbit & Poincare Section";
    sc_pm.tab_label = "Poincare Map";
    const int qvar = (ndim > 1) ? ((pvar == 0) ? 1 : 0) : 0;
    sc_pm.x_label = mi->svar_names[pvar];
    sc_pm.y_label = mi->svar_names[qvar];
    std::vector<double> ox(prc.n_phase), oy(prc.n_phase);
    double ox0 = 1e30, ox1 = -1e30, oy0 = 1e30, oy1 = -1e30;
    for (int k = 0; k < prc.n_phase; ++k) {
      ox[k] = prc.orbit[static_cast<size_t>(k) * ndim + pvar];
      oy[k] = prc.orbit[static_cast<size_t>(k) * ndim + qvar];
      ox0 = std::min(ox0, ox[k]); ox1 = std::max(ox1, ox[k]);
      oy0 = std::min(oy0, oy[k]); oy1 = std::max(oy1, oy[k]);
    }
    sc_pm.x_min = ox0 - 0.1 * std::max(0.1, ox1 - ox0);
    sc_pm.x_max = ox1 + 0.1 * std::max(0.1, ox1 - ox0);
    sc_pm.y_min = oy0 - 0.1 * std::max(0.1, oy1 - oy0);
    sc_pm.y_max = oy1 + 0.1 * std::max(0.1, oy1 - oy0);
    sc_pm.polylines.push_back({"Limit Cycle", ox, oy, 0x22D3EEFFu, false, 2.0f});
    for (size_t k = 0; k < poincare_y.size(); ++k) {
      sc_pm.markers.push_back({"P" + std::to_string(k + 1), "Poincare crossing", vmean, poincare_y[k],
                               "diamond", 0xEF4444FFu, 7.0f, "poincare"});
    }

    const double freq_hz = 1000.0 / std::max(1e-6, period);
    char sbuf[160];
    std::snprintf(sbuf, sizeof(sbuf),
                  "%s iPRC: T=%.2f ms (%.1f Hz), %zu Poincare crossings, drift=%.2e",
                  model_name.c_str(), period, freq_hz, cross_t.size(), prc.max_cycle_drift);
    char tbuf[32], fbuf[32], dbuf[32];
    std::snprintf(tbuf, sizeof(tbuf), "%.2f ms", period);
    std::snprintf(fbuf, sizeof(fbuf), "%.1f Hz", freq_hz);
    std::snprintf(dbuf, sizeof(dbuf), "%.1e", prc.max_cycle_drift);
    sc_prc.badges = {
        {"Period", tbuf, 0x22D3EEFFu},
        {"Freq", fbuf, 0x22C55EFFu},
        {"Crossings", std::to_string(cross_t.size()), 0xF59E0BFFu},
        {"Drift", dbuf, prc.max_cycle_drift < 1e-4 ? 0x22C55EFFu : 0xF59E0BFFu},
    };
    sc_orb.badges = sc_prc.badges;
    sc_pm.badges = sc_prc.badges;
    res.ok = true;
    res.summary = sbuf;
    res.payload = {
        {"model", model_name},
        {"is_oscillating", true},
        {"period_ms", period},
        {"freq_hz", freq_hz},
        {"omega", prc.omega},
        {"n_crossings", cross_t.size()},
        {"max_cycle_drift", prc.max_cycle_drift},
    };
    res.scenes.push_back(std::move(sc_prc));
    res.scenes.push_back(std::move(sc_orb));
    res.scenes.push_back(std::move(sc_pm));
  } catch (const std::exception& e) {
    res.ok = false;
    res.error = e.what();
  }
  res.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return res;
}

}  // namespace tvb::workbench
