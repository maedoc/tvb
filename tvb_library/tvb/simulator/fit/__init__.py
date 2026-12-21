# -*- coding: utf-8 -*-
"""First-class non-JAX differentiable parameter fitting package for TVB."""

from __future__ import annotations

from .analysis import (
    AdiabaticScanResult,
    IdentifiabilityResult,
    LyapunovResult,
    adiabatic_scan,
    analyze_identifiability,
    maximum_lyapunov_exponent,
    sample_parameter_space,
)
from .inference_bridge import InferencePrior, coerce_fit_priors, fit_params_from_prior
from .linearized import (
    LinearizedMoments,
    analytical_psd,
    find_fixed_point,
    lyapunov_fc,
    model_jacobian,
    network_jacobian,
    warmstart_fc,
)
from .neural_ode import (
    estimate_time_derivatives,
    fine_tune_neural_ode_whole_brain,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    make_horizon_curriculum,
    simulate_neural_mass_batch,
)
from .optimizers import AdaBeliefOptimizer, AdamWOptimizer, RMSPropOptimizer, ScipyOptimizer
from ..backend.cpp.ir_adapters import pack_model_params
from .params import (
    Bijector,
    FitParameter,
    FitParamsCatalog,
    Identity,
    Log,
    ParamLayout,
    SigmoidBox,
    Simplex,
    Softplus,
    SoftplusSigma,
    available_fit_params,
)
from .priors import (
    BasePrior,
    GaussianPrior,
    GraphLaplacianPrior,
    LaplacePrior,
    RegularizedHorseshoePrior,
)
from .problem import FitProblem, make_eeg_monitor, simulate
from .result import FitEvalResult, FitResult, LaplaceResult, NutsResult, PathfinderResult
from .samplers import StanLaplaceSampler, StanNutsSampler, StanPathfinderSampler
from .shooting import ShootingProblem
from .targets import (
    BaseTarget,
    CustomTarget,
    ECTarget,
    FCMSETarget,
    FCPearsonTarget,
    FeatureTarget,
    GMFATarget,
    PSDPearsonTarget,
    TrajectoryTarget,
    fcd_quantile_length,
)

__all__ = [
    "AdaBeliefOptimizer",
    "AdamWOptimizer",
    "AdiabaticScanResult",
    "BasePrior",
    "BaseTarget",
    "Bijector",
    "CustomTarget",
    "ECTarget",
    "FCMSETarget",
    "FCPearsonTarget",
    "FeatureTarget",
    "GMFATarget",
    "PSDPearsonTarget",
    "FitEvalResult",
    "FitParameter",
    "FitParamsCatalog",
    "FitProblem",
    "FitResult",
    "GaussianPrior",
    "GraphLaplacianPrior",
    "IdentifiabilityResult",
    "Identity",
    "InferencePrior",
    "LaplacePrior",
    "LaplaceResult",
    "LinearizedMoments",
    "Log",
    "LyapunovResult",
    "NutsResult",
    "ParamLayout",
    "PathfinderResult",
    "RMSPropOptimizer",
    "RegularizedHorseshoePrior",
    "ScipyOptimizer",
    "ShootingProblem",
    "SigmoidBox",
    "Simplex",
    "Softplus",
    "SoftplusSigma",
    "StanLaplaceSampler",
    "StanNutsSampler",
    "StanPathfinderSampler",
    "TrajectoryTarget",
    "adiabatic_scan",
    "analytical_psd",
    "analyze_identifiability",
    "available_fit_params",
    "fcd_quantile_length",
    "coerce_fit_priors",
    "estimate_time_derivatives",
    "find_fixed_point",
    "fine_tune_neural_ode_whole_brain",
    "fit_neural_ode_derivatives",
    "fit_neural_ode_trajectories",
    "fit_params_from_prior",
    "lyapunov_fc",
    "make_eeg_monitor",
    "make_horizon_curriculum",
    "maximum_lyapunov_exponent",
    "model_jacobian",
    "network_jacobian",
    "pack_model_params",
    "sample_parameter_space",
    "simulate",
    "simulate_neural_mass_batch",
    "warmstart_fc",
]
