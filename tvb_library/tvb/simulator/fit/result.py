# -*- coding: utf-8 -*-
"""Structured result containers for ``tvb.simulator.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class FitEvalResult:
    """Single objective and gradient evaluation from :class:`FitProblem`."""

    loss: float
    grad_z: np.ndarray
    theta: np.ndarray
    data_loss: float
    prior_loss: float
    target_losses: List[float] = field(default_factory=list)
    outputs: List[Any] = field(default_factory=list)
    final_states: List[np.ndarray] = field(default_factory=list)
    adjoint_result: Any = None


@dataclass
class FitResult:
    """Optimization result returned by :mod:`tvb.simulator.fit` optimizers."""

    params: Dict[str, np.ndarray]
    theta: np.ndarray
    z: np.ndarray
    loss: float
    data_loss: float
    prior_loss: float
    success: bool
    n_iter: int
    message: str = ""
    history_loss: List[float] = field(default_factory=list)
    history_grad_norm: List[float] = field(default_factory=list)
    outputs: List[Any] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)


@dataclass
class PathfinderResult:
    """Variational posterior approximation returned by :class:`StanPathfinderSampler`.

    Attributes
    ----------
    params : Dict[str, np.ndarray]
        Posterior mean parameter estimates keyed by parameter path.
    draws_params : Dict[str, np.ndarray]
        Posterior parameter draws of shape ``(n_draws, *param_shape)`` keyed by path.
    theta : np.ndarray
        Constrained parameter draws of shape ``(n_draws, theta_dim)``.
    u : np.ndarray
        Unconstrained draws of shape ``(n_draws, active_dim)``.
    z : np.ndarray
        Solver unconstrained parameter vectors of shape ``(n_draws, theta_dim)``.
    lp, lp_approx : np.ndarray
        Exact target log-posterior and Taylor variational log-density per draw.
    elbo : float
        Best selected forward-ELBO estimate across paths.
    path_elbos : np.ndarray
        Per-path ELBO estimates of shape ``(num_paths,)``.
    pareto_k : float
        PSIS Pareto tail shape diagnostic :math:`\\hat{k}`.
    psis_weights : np.ndarray
        Normalized PSIS importance weights across candidate path draws.
    inv_metric_diag, inv_metric_dense : np.ndarray
        Shrunk PSIS/Taylor diagonal and dense inverse-mass-matrix estimates.
    psis_resampled : bool
        ``True`` if ``u`` was PSIS-resampled; ``False`` if raw candidate draws.
    """

    params: Dict[str, np.ndarray]
    draws_params: Dict[str, np.ndarray]
    theta: np.ndarray
    u: np.ndarray
    z: np.ndarray
    lp: np.ndarray
    lp_approx: np.ndarray
    elbo: float
    path_elbos: np.ndarray
    pareto_k: float
    psis_weights: np.ndarray
    inv_metric_diag: np.ndarray
    inv_metric_dense: np.ndarray
    num_paths_succeeded: int
    n_grad_evals: int
    n_lp_evals: int
    psis_resampled: bool = True
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)

    def summary(self) -> Dict[str, Any]:
        """Return compact diagnostics and parameter moments."""
        n_draws = int(self.u.shape[0]) if self.u.ndim >= 1 else 0
        w_norm: Optional[np.ndarray] = None
        n_eff = 0.0
        if (
            not self.psis_resampled
            and n_draws > 0
            and self.psis_weights.ndim == 1
            and self.psis_weights.shape[0] == n_draws
        ):
            w_raw = np.asarray(self.psis_weights, dtype=np.float64)
            w_raw = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
            w_sum = float(np.sum(w_raw))
            if w_sum > 0.0 and np.isfinite(w_sum):
                w_norm = w_raw / w_sum
                sum_w2 = float(np.sum(w_norm * w_norm))
                n_eff = (1.0 / sum_w2) if sum_w2 > 0.0 else 0.0

        param_means: Dict[str, np.ndarray] = {}
        param_stds: Dict[str, np.ndarray] = {}
        for k, mean_v in self.params.items():
            mean_arr = np.asarray(mean_v, dtype=np.float64)
            draws_k = np.asarray(self.draws_params[k], dtype=np.float64)
            if n_draws == 0 or draws_k.shape[0] == 0:
                param_means[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
                param_stds[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
            elif w_norm is not None:
                m_w = np.tensordot(w_norm, draws_k, axes=(0, 0))
                param_means[k] = np.asarray(m_w, dtype=np.float64)
                if n_eff > 1.0:
                    w_col = w_norm.reshape((n_draws,) + (1,) * (draws_k.ndim - 1))
                    diff = draws_k - m_w[np.newaxis, ...]
                    var_w = (n_eff / (n_eff - 1.0)) * np.sum(
                        w_col * diff * diff, axis=0
                    )
                    param_stds[k] = np.sqrt(np.maximum(var_w, 0.0))
                else:
                    param_stds[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
            else:
                param_means[k] = mean_arr
                param_stds[k] = (
                    np.std(draws_k, axis=0, ddof=1)
                    if draws_k.shape[0] > 1
                    else np.full(mean_arr.shape, np.nan, dtype=np.float64)
                )

        return {
            "elbo": float(self.elbo),
            "pareto_k": float(self.pareto_k),
            "num_paths_succeeded": int(self.num_paths_succeeded),
            "n_draws": n_draws,
            "psis_resampled": bool(self.psis_resampled),
            "n_grad_evals": int(self.n_grad_evals),
            "n_lp_evals": int(self.n_lp_evals),
            "elapsed_seconds": float(self.elapsed_seconds),
            "param_means": param_means,
            "param_stds": param_stds,
        }


@dataclass
class NutsResult:
    """MCMC posterior sample and diagnostics returned by :class:`StanNutsSampler`.

    Attributes
    ----------
    params : Dict[str, np.ndarray]
        Posterior mean estimates across chains and post-warmup draws.
    draws_params : Dict[str, np.ndarray]
        Post-warmup draws of shape ``(num_chains, num_samples, *param_shape)``.
    theta, u, z : np.ndarray
        Post-warmup constrained, unconstrained, and solver-space draws.
    log_prob, accept_stat, stepsize, treedepth, n_leapfrog, divergent, energy : np.ndarray
        Per-draw HMC/NUTS trajectory trace diagnostics.
    adapted_stepsize, inv_metric : np.ndarray
        Per-chain adapted step sizes and final inverse mass matrices.
    rhat, ess_bulk, ess_tail, ebfmi, n_divergent, n_max_treedepth : np.ndarray
        Split-Rhat, bulk/tail rank-normalized ESS, and chain health diagnostics.
    pathfinder_result : Optional[PathfinderResult]
        Optional Pathfinder approximation used to warm-start NUTS.
    warmup_u : Optional[np.ndarray]
        Unconstrained warmup draws when ``save_warmup=True``.
    """

    params: Dict[str, np.ndarray]
    draws_params: Dict[str, np.ndarray]
    theta: np.ndarray
    u: np.ndarray
    z: np.ndarray
    log_prob: np.ndarray
    accept_stat: np.ndarray
    stepsize: np.ndarray
    adapted_stepsize: np.ndarray
    treedepth: np.ndarray
    n_leapfrog: np.ndarray
    divergent: np.ndarray
    energy: np.ndarray
    inv_metric: np.ndarray
    rhat: np.ndarray
    ess_bulk: np.ndarray
    ess_tail: np.ndarray
    ebfmi: np.ndarray
    n_divergent: np.ndarray
    n_max_treedepth: np.ndarray
    pathfinder_result: Optional[PathfinderResult] = None
    warmup_u: Optional[np.ndarray] = None
    elapsed_seconds: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        """Alias for ``elapsed_seconds`` matching ``SweepResult.elapsed``."""
        return float(self.elapsed_seconds)

    def summary(self) -> Dict[str, Any]:
        """Return compact convergence diagnostics and parameter moments."""
        num_chains = int(self.u.shape[0]) if self.u.ndim >= 2 else 0
        num_samples = int(self.u.shape[1]) if self.u.ndim >= 2 else 0
        total_draws = num_chains * num_samples

        finite_rh = self.rhat[np.isfinite(self.rhat)] if self.rhat.size else np.empty(0)
        finite_eb = self.ess_bulk[np.isfinite(self.ess_bulk)] if self.ess_bulk.size else np.empty(0)
        finite_et = self.ess_tail[np.isfinite(self.ess_tail)] if self.ess_tail.size else np.empty(0)
        finite_bfmi = self.ebfmi[np.isfinite(self.ebfmi)] if self.ebfmi.size else np.empty(0)

        param_means: Dict[str, np.ndarray] = {}
        param_stds: Dict[str, np.ndarray] = {}
        for k, mean_v in self.params.items():
            mean_arr = np.asarray(mean_v, dtype=np.float64)
            draws_k = np.asarray(self.draws_params[k], dtype=np.float64)
            if total_draws == 0 or draws_k.ndim < 2 or draws_k.shape[0] * draws_k.shape[1] == 0:
                param_means[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
                param_stds[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
            elif draws_k.shape[0] * draws_k.shape[1] == 1:
                param_means[k] = mean_arr
                param_stds[k] = np.full(mean_arr.shape, np.nan, dtype=np.float64)
            else:
                param_means[k] = mean_arr
                param_stds[k] = np.std(
                    draws_k.reshape(-1, *mean_arr.shape), axis=0, ddof=1
                )

        return {
            "num_chains": num_chains,
            "num_samples": num_samples,
            "max_rhat": float(np.max(finite_rh)) if finite_rh.size else float("nan"),
            "min_ess_bulk": float(np.min(finite_eb)) if finite_eb.size else float("nan"),
            "min_ess_tail": float(np.min(finite_et)) if finite_et.size else float("nan"),
            "min_ebfmi": float(np.min(finite_bfmi)) if finite_bfmi.size else float("nan"),
            "total_divergent": int(np.sum(self.n_divergent)),
            "total_max_treedepth": int(np.sum(self.n_max_treedepth)),
            "mean_accept_stat": float(np.mean(self.accept_stat)) if self.accept_stat.size else float("nan"),
            "adapted_stepsize": np.asarray(self.adapted_stepsize, dtype=np.float64),
            "elapsed_seconds": float(self.elapsed_seconds),
            "param_means": param_means,
            "param_stds": param_stds,
        }

