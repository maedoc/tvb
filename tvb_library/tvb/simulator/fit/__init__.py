# -*- coding: utf-8 -*-
"""First-class non-JAX differentiable parameter fitting package for TVB."""

from __future__ import annotations

from .csd import (
    CSDFitProblem,
    LaplaceEvidenceResult,
    analytical_sensor_csd,
    csd_to_coherence,
    csd_to_psd,
    laplace_evidence,
)
from .inference_bridge import InferencePrior, coerce_fit_priors, fit_params_from_prior
from .linearized import LinearizedMoments
from .neural_ode import (
    estimate_time_derivatives,
    fine_tune_neural_ode_whole_brain,
    fit_neural_ode_derivatives,
    fit_neural_ode_trajectories,
    make_horizon_curriculum,
    simulate_neural_mass_batch,
)
from .optimizers import AdamWOptimizer, ScipyOptimizer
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
from .problem import FitProblem
from .result import FitEvalResult, FitResult
from .shooting import ShootingProblem
from .targets import BaseTarget, CustomTarget, FeatureTarget, TrajectoryTarget

__all__ = [
    "AdamWOptimizer",
    "BasePrior",
    "BaseTarget",
    "Bijector",
    "CSDFitProblem",
    "CustomTarget",
    "FeatureTarget",
    "FitEvalResult",
    "FitParameter",
    "FitParamsCatalog",
    "FitProblem",
    "FitResult",
    "GaussianPrior",
    "GraphLaplacianPrior",
    "Identity",
    "InferencePrior",
    "LaplaceEvidenceResult",
    "LaplacePrior",
    "LinearizedMoments",
    "Log",
    "ParamLayout",
    "RegularizedHorseshoePrior",
    "ScipyOptimizer",
    "ShootingProblem",
    "SigmoidBox",
    "Simplex",
    "Softplus",
    "SoftplusSigma",
    "TrajectoryTarget",
    "analytical_sensor_csd",
    "available_fit_params",
    "coerce_fit_priors",
    "csd_to_coherence",
    "csd_to_psd",
    "estimate_time_derivatives",
    "fine_tune_neural_ode_whole_brain",
    "fit_neural_ode_derivatives",
    "fit_neural_ode_trajectories",
    "fit_params_from_prior",
    "laplace_evidence",
    "make_horizon_curriculum",
    "pack_model_params",
    "simulate_neural_mass_batch",
]
