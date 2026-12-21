#pragma once
// Differentiable Reverse-Mode Adjoint Fitting & Sweep-Bridge Tools backed by
// tvb_adjoint.hpp, tvb_fit_targets.hpp, and tvb_optim.hpp (CppAdamW + Bijectors).
// Supports BOTH ProjectDAO-bound Mosaic/TimeSeries fitting and standalone demos.

#include "workbench_types.hpp"

#include <atomic>

namespace tvb::workbench {

ToolSpec spec_fit_adjoint();
ToolSpec spec_fit_score_sweep();
ToolSpec spec_fit_bayesian_posterior();

ToolResult run_fit_adjoint(const WorkbenchContext& ctx,
                           const nlohmann::json& params,
                           const std::atomic<bool>* cancel_flag = nullptr);

ToolResult run_fit_score_sweep(const WorkbenchContext& ctx,
                               const nlohmann::json& params);

ToolResult run_fit_bayesian_posterior(const WorkbenchContext& ctx,
                                      const nlohmann::json& params,
                                      const std::atomic<bool>* cancel_flag = nullptr);

}  // namespace tvb::workbench
