#pragma once
// Single-node Dynamical Systems & Bifurcation Tools backed by
// tvb_model_node_ad.hpp (exact Dual<double> Jacobians) and tvb_bifurcation.hpp
// (multi-start damped Newton equilibria + vendored C11 AUTO-2000 continuation).

#include "workbench_types.hpp"

#include <string>
#include <vector>

namespace tvb::workbench {

ToolSpec spec_phase_plane_2d();
ToolSpec spec_continue_1d();
ToolSpec spec_continue_codim2();
ToolSpec spec_model_custom_expr();
ToolSpec spec_prc_and_poincare();

// Return default parameter JSON object for a named model.custom_expr preset.
nlohmann::json custom_expr_preset_params(const std::string& preset_name);

// Compile and register a custom symbolic ODE neural mass model via ExprVm.
ToolResult run_model_custom_expr(const WorkbenchContext& ctx, const nlohmann::json& params);

// Integrate onto a periodic orbit, extract Poincare section crossings, and compute
// the Malkin adjoint infinitesimal Phase Response Curve Z(phi).
ToolResult run_prc_and_poincare(const WorkbenchContext& ctx, const nlohmann::json& params);

// Evaluate 2D phase portrait: vector field, marching-squares nullclines,
// exact Dual<double> equilibria + eigenvalues + stability classification,
// saddle separatrices, and optional RK4 orbits.
ToolResult run_phase_plane_2d(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_phase_plane_2d(const nlohmann::json& params);

// Run AUTO-2000 1-parameter equilibrium continuation (both +ds and -ds),
// detect LP/HB/BP (with first Lyapunov coefficient l1 on Hopf points), and
// optionally trace Hopf limit-cycle branches (min/max envelope, period, PD/LPC).
ToolResult run_continue_1d(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_continue_1d(const nlohmann::json& params);

// Run AUTO-2000 2-parameter codim-2 continuation of Fold (LP) or Hopf (HB)
// curves, automatically detecting CP (Cusp), BT (Bogdanov-Takens), GH, ZH.
ToolResult run_continue_codim2(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_continue_codim2(const nlohmann::json& params);

// Helper: list parameter names and state variable names for any built-in model.
nlohmann::json describe_model_dynamics(const std::string& model_name);

}  // namespace tvb::workbench
