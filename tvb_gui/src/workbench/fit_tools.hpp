#pragma once
// Differentiable Reverse-Mode Adjoint Fitting & Sweep-Bridge Tools backed by
// tvb_adjoint.hpp, tvb_fit_targets.hpp, and tvb_optim.hpp (CppAdamW + Bijectors).

#include "workbench_types.hpp"

#include <atomic>

namespace tvb::workbench {

ToolSpec spec_fit_adjoint();
ToolSpec spec_fit_score_sweep();

// Run reverse-mode adjoint gradient optimization (CppAdamW + box bijectors) on
// a Mosaic network (or quick built-in synthetic benchmark when no Mosaic JSON
// is passed), supporting TrajectoryTargetSpec (evoked) and FeatureTargetSpec
// (FC Fisher-z, Welch log-PSD, var, mean), model params, coupling scale, and
// CubicHermite conduction velocity.
ToolResult run_fit_adjoint(const nlohmann::json& params,
                           const std::atomic<bool>* cancel_flag = nullptr);

// Score a coarse SIMD Sweep over a differentiable FitTarget and return ranked
// top-k warm-start parameter vectors ready to feed into fit.run_adjoint.
ToolResult run_fit_score_sweep(const nlohmann::json& params);

}  // namespace tvb::workbench
