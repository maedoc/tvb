# -*- coding: utf-8 -*-
"""Bayesian posterior sampling for :mod:`tvb.simulator.fit`: Stan Multi-Path Pathfinder & NUTS HMC."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import sparse as sp_sparse

from ._ext import _cpp
from .inference_bridge import InferencePrior
from .params import Identity, Log, SigmoidBox, Simplex, Softplus, SoftplusSigma
from .priors import (
    BasePrior,
    GaussianPrior,
    GraphLaplacianPrior,
    LaplacePrior,
    RegularizedHorseshoePrior,
)
from .problem import FitProblem
from .result import NutsResult, PathfinderResult
from .shooting import ShootingProblem

_ir = _cpp.ir
_fit = _cpp.fit

_BUILTIN_SCALAR_BIJECTOR_TYPES = (Identity, Log, Softplus, SigmoidBox, SoftplusSigma)

_BW_PARAM_DEFAULTS = np.array(
    [0.65, 0.41, 0.98, 0.32, 0.4, 0.5, 40.3, 25.0, 0.04, 0.04],
    dtype=np.float64,
)


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    s = int(seed)
    if s < 0 or s > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"seed must be in [0, 2**64 - 1], got {s}")
    return s


def _validate_loss_scale(loss_scale: Any) -> float:
    if isinstance(loss_scale, bool) or not isinstance(loss_scale, (int, float, np.number)):
        raise ValueError(f"loss_scale must be finite >= 0, got {loss_scale!r}")
    val = float(loss_scale)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"loss_scale must be finite >= 0, got {loss_scale!r}")
    return val

def _metric_name_to_enum() -> Dict[str, Any]:
    return {
        "unit": _fit.MetricKind.UnitE,
        "diag": _fit.MetricKind.DiagE,
        "dense": _fit.MetricKind.DenseE,
    }


def _slot_kind_map() -> Dict[str, Any]:
    return {
        "subnet_param": _fit.CppFitSlotKind.SubnetParam,
        "codim3_arc": _fit.CppFitSlotKind.Codim3Arc,
        "coupling_param": _fit.CppFitSlotKind.CouplingParam,
        "proj_scale": _fit.CppFitSlotKind.ProjScale,
        "proj_cv": _fit.CppFitSlotKind.ProjCv,
        "proj_lengths": _fit.CppFitSlotKind.ProjLengths,
        "neural_ode_weights": _fit.CppFitSlotKind.NeuralOdeWeights,
        "stim_scale": _fit.CppFitSlotKind.StimScale,
        "x0": _fit.CppFitSlotKind.InitialState,
        "mon_gain": _fit.CppFitSlotKind.MonGain,
        "mon_hrf": _fit.CppFitSlotKind.MonHrf,
        "mon_bw_vec": _fit.CppFitSlotKind.MonBwVec,
        "mon_bw_field": _fit.CppFitSlotKind.MonBwField,
        "horseshoe_aux": _fit.CppFitSlotKind.HorseshoeAux,
    }


def _resolve_metric_kind(metric: Union[str, Any]) -> Tuple[str, Any]:
    metric_map = _metric_name_to_enum()
    if isinstance(metric, str):
        key = metric.strip().lower()
        if key not in metric_map:
            raise ValueError(
                f"Unknown metric {metric!r}; expected one of 'unit', 'diag', 'dense'."
            )
        return key, metric_map[key]
    for k, enum_val in metric_map.items():
        if metric == enum_val:
            return k, enum_val
    raise ValueError(f"Unsupported metric specification: {metric!r}")


def _build_cpp_slot_spec(
    sl: Any,
    frozen_indices: set,
    theta0: np.ndarray,
) -> Optional[Any]:
    is_simplex = type(sl.bijector) is Simplex
    is_builtin_scalar = type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES
    if not (is_simplex or is_builtin_scalar):
        return None

    length = int(sl.z_stop - sl.z_start)
    if sl.kind == "proj_weights":
        wm = getattr(sl.spec, "weight_mode", "direct")
        if wm == "additive":
            skind = _fit.CppFitSlotKind.ProjWeightsAdditive
        elif wm == "multiplicative":
            skind = _fit.CppFitSlotKind.ProjWeightsMultiplicative
        else:
            skind = _fit.CppFitSlotKind.ProjWeightsDirect
    else:
        slot_map = _slot_kind_map()
        if sl.kind in slot_map:
            skind = slot_map[sl.kind]
        else:
            return None

    sp = _fit.CppFitSlotSpec()
    sp.kind = skind
    sp.index = int(sl.index)
    sp.sub_idx = int(sl.sub_idx)
    sp.node_idx = int(sl.node_idx)
    sp.proj_indices = [int(p) for p in (sl.proj_indices or ())]
    sp.shape = [int(d) for d in sl.shape]
    sp.z_start = int(sl.z_start)
    sp.z_stop = int(sl.z_stop)
    sp.is_simplex = bool(is_simplex)

    fmask = [1 if idx in frozen_indices else 0 for idx in range(sl.z_start, sl.z_stop)]
    if any(fmask):
        if is_simplex and not all(fmask):
            raise ValueError(
                f"Simplex parameter {sl.spec.path!r} cannot be partially frozen."
            )
        sp.frozen_mask = fmask
        sp.frozen_theta = np.ascontiguousarray(
            theta0[sl.z_start : sl.z_stop], dtype=np.float64
        )

    if not is_simplex:
        cpp_bij = sl.bijector.to_cpp_spec(length)
        if cpp_bij is None:
            return None
        sp.bijectors = cpp_bij

    if sl.base_values is not None and sl.kind == "proj_weights":
        sp.base_values = np.ascontiguousarray(sl.base_values, dtype=np.float64).ravel()

    return sp


def _build_cpp_prior_spec(pr: BasePrior, layout: Any) -> Optional[Any]:
    sl = layout.find_slot(pr.param)
    if sl is None:
        raise ValueError(f"Prior parameter {pr.param!r} not in layout")
    ps = _fit.CppFitPriorSpec()
    ps.theta_start = int(sl.z_start)
    ps.theta_len = int(sl.z_stop - sl.z_start)
    ps.weight = float(pr.weight)

    if type(pr) is GaussianPrior:
        ps.kind = _fit.CppFitPriorKind.Gaussian
        ps.vec_a = np.asarray(pr.mean, dtype=np.float64).ravel()
        ps.vec_b = np.asarray(pr.std, dtype=np.float64).ravel()
        return ps

    if type(pr) is LaplacePrior:
        ps.kind = _fit.CppFitPriorKind.Laplace
        ps.vec_a = np.asarray(pr.loc, dtype=np.float64).ravel()
        ps.vec_b = np.asarray(pr.scale, dtype=np.float64).ravel()
        ps.scalar_a = float(pr.eps)
        return ps

    if type(pr) is GraphLaplacianPrior:
        ps.scalar_a = float(pr.alpha)
        if sp_sparse.issparse(pr.laplacian):
            L = pr.laplacian.tocsr()
            if not np.all(np.isfinite(L.data)):
                raise ValueError("GraphLaplacianPrior sparse matrix contains non-finite values")
            ps.kind = _fit.CppFitPriorKind.GraphLaplacianCsr
            ps.csr_indptr = np.ascontiguousarray(L.indptr, dtype=np.int32)
            ps.csr_indices = np.ascontiguousarray(L.indices, dtype=np.int32)
            ps.vec_b = np.ascontiguousarray(L.data, dtype=np.float64)
        else:
            L = np.ascontiguousarray(pr.laplacian, dtype=np.float64)
            ps.kind = _fit.CppFitPriorKind.GraphLaplacianDense
            ps.vec_a = L.ravel()
        return ps

    if type(pr) is RegularizedHorseshoePrior:
        if pr.mode == "collapsed":
            ps.kind = _fit.CppFitPriorKind.HorseshoeCollapsed
            ps.scalar_a = float(pr.tau)
            ps.scalar_b = float(pr.c_slab)
            ps.scalar_c = float(pr.alpha)
            return ps
        aux_key = f"__hs_aux__.{sl.spec.path}"
        aux_sl = layout.slot_by_path.get(aux_key)
        if aux_sl is None:
            aux_sl = layout.slot_by_path.get(f"__hs_aux__.{pr.param}")
        if aux_sl is None:
            raise ValueError(f"Missing auxiliary slot for joint horseshoe prior on {pr.param!r}")
        ps.kind = _fit.CppFitPriorKind.HorseshoeJoint
        ps.aux_theta_start = int(aux_sl.z_start)
        ps.aux_theta_len = int(aux_sl.z_stop - aux_sl.z_start)
        ps.scalar_a = float(pr.scale_0)
        ps.scalar_b = float(pr.slab_df)
        ps.scalar_c = float(pr.slab_scale)
        ps.scalar_d = float(pr.eps_scale)
        return ps

    if type(pr) is InferencePrior:
        spec = pr._get_active_cpp_spec()
        if spec is None:
            return None
        ps.kind = _fit.CppFitPriorKind.InferenceMarginal
        ps.infer_spec = spec
        return ps

    return None


def _theta_batch_to_z(layout: Any, theta_batch: np.ndarray) -> np.ndarray:
    n_rows, theta_dim = theta_batch.shape
    if len(getattr(layout, "slots", ())) == 0:
        return np.ascontiguousarray(theta_batch, dtype=np.float64)
    z_out = np.ascontiguousarray(theta_batch, dtype=np.float64).copy()
    for sl in layout.slots:
        th_sl = theta_batch[:, sl.z_start : sl.z_stop]
        if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
            specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = _fit.bijector_inverse(th_sl[r], specs)
        else:
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = np.asarray(
                    sl.bijector.inverse(th_sl[r]), dtype=np.float64
                ).ravel()
    return z_out


def _theta_to_draws_params(
    layout: Optional[Any],
    theta: np.ndarray,
    leading_shape: Tuple[int, ...],
    *,
    weights: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    flat_th = theta.reshape(-1, theta.shape[-1])
    if flat_th.shape[0] > 0:
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64).ravel()
            if w.shape[0] == flat_th.shape[0]:
                w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
                ws = float(np.sum(w))
                if ws > 0.0 and np.isfinite(ws):
                    theta_mean = np.sum((w / ws)[:, np.newaxis] * flat_th, axis=0)
                else:
                    theta_mean = np.mean(flat_th, axis=0)
            else:
                theta_mean = np.mean(flat_th, axis=0)
        else:
            theta_mean = np.mean(flat_th, axis=0)
    else:
        theta_mean = np.full(theta.shape[-1], np.nan, dtype=np.float64)

    if layout is None or not getattr(layout, "slots", ()):
        draws = {"u": np.ascontiguousarray(theta, dtype=np.float64).copy()}
        means = {"u": np.ascontiguousarray(theta_mean, dtype=np.float64).copy()}
        return means, draws
    means = layout.params_dict(theta_mean[: int(layout.dim)])
    draws: Dict[str, np.ndarray] = {}
    for sl in layout.slots:
        if sl.kind == "horseshoe_aux":
            continue
        trailing = (1,) if sl.shape == (1,) else tuple(sl.shape)
        sl_vals = theta[..., sl.z_start : sl.z_stop].reshape(leading_shape + trailing)
        draws[sl.spec.path] = np.ascontiguousarray(sl_vals, dtype=np.float64)
    return means, draws


class _PyLayoutPosteriorBridge:
    """Python posterior bridge matching CppFitPosterior parameterization & Jacobian."""

    def __init__(self, problem: Any, z0: np.ndarray, *, loss_scale: float):
        self.problem = problem
        self.layout = problem.layout
        self.loss_scale = float(loss_scale)
        self.theta_dim = int(problem.dim)
        self.param_dim = int(self.layout.dim)
        self.z0 = np.ascontiguousarray(z0, dtype=np.float64).ravel()
        self.theta0 = np.empty(self.theta_dim, dtype=np.float64)
        self.theta0[: self.param_dim] = np.ascontiguousarray(
            self.layout.unpack(self.z0[: self.param_dim])["theta"], dtype=np.float64
        )
        if self.theta_dim > self.param_dim:
            self.theta0[self.param_dim :] = self.z0[self.param_dim :]

        frozen = getattr(problem, "_frozen_indices", None)
        if frozen is None:
            frozen = getattr(getattr(problem, "base_problem", None), "_frozen_indices", set())
        self.frozen_indices = set(frozen or ())
        self.prior_eval_fn = (
            getattr(problem, "_eval_priors", None)
            or getattr(getattr(problem, "base_problem", None), "_eval_priors", None)
        )

        # Build identical active u -> theta layout as CppFitPosterior.
        self._scalar_slots: List[Tuple[Any, List[int], List[int]]] = []
        self._simplex_slots: List[Tuple[Any, int, int]] = []
        self._trailing_u_idx: List[int] = []
        self._trailing_th_idx: List[int] = []
        u_cursor = 0
        for sl in self.layout.slots:
            if isinstance(sl.bijector, Simplex):
                fmask = [1 if i in self.frozen_indices else 0 for i in range(sl.z_start, sl.z_stop)]
                if any(fmask):
                    if not all(fmask):
                        raise ValueError(
                            f"Simplex parameter {sl.spec.path!r} cannot be partially frozen."
                        )
                    continue
                k = int(sl.z_stop - sl.z_start)
                self._simplex_slots.append((sl, u_cursor, k))
                u_cursor += k - 1
            else:
                u_idx: List[int] = []
                th_idx: List[int] = []
                for j in range(sl.z_start, sl.z_stop):
                    if j not in self.frozen_indices:
                        u_idx.append(u_cursor)
                        th_idx.append(j)
                        u_cursor += 1
                if u_idx:
                    self._scalar_slots.append((sl, u_idx, th_idx))

        for j in range(self.param_dim, self.theta_dim):
            if j not in self.frozen_indices:
                self._trailing_u_idx.append(u_cursor)
                self._trailing_th_idx.append(j)
                u_cursor += 1

        self.active_dim = u_cursor
        if self.active_dim <= 0:
            raise ValueError("Cannot run MCMC/Pathfinder with 0 free parameters.")

    def _u_to_theta_impl(
        self, u: np.ndarray, *, need_grad_info: bool, need_jac: bool = True
    ) -> Tuple[np.ndarray, float, Optional[Dict[str, Any]]]:
        u_arr = np.ascontiguousarray(u, dtype=np.float64).ravel()
        if not np.all(np.isfinite(u_arr)):
            return self.theta0.copy(), -float("inf"), None
        theta = self.theta0.copy()
        z_prob = self.z0.copy()
        total_lj = 0.0
        grad_lj_u = np.zeros(self.active_dim, dtype=np.float64) if need_grad_info else None
        stick_cache: List[Tuple[Any, int, int, np.ndarray]] = []
        scalar_jacs: List[Tuple[List[int], List[int], np.ndarray]] = []

        for sl, u_idx, th_idx in self._scalar_slots:
            rel_idx = [j - sl.z_start for j in th_idx]
            sl_u = z_prob[sl.z_start : sl.z_stop].copy()
            sl_u[rel_idx] = u_arr[u_idx]
            z_prob[sl.z_start : sl.z_stop] = sl_u

            if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
                specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
                th_full, dth_dz = _fit.bijector_forward(sl_u, specs)
                th_full_arr = np.asarray(th_full, dtype=np.float64)
                if not np.all(np.isfinite(th_full_arr[rel_idx])):
                    return theta, -float("inf"), None
                theta[th_idx] = th_full_arr[rel_idx]
                if need_jac or need_grad_info:
                    active_specs = [specs[r] for r in rel_idx]
                    lj_act, glj_act = _fit.bijector_log_abs_det_jac_and_grad(
                        u_arr[u_idx], active_specs
                    )
                    if not np.isfinite(lj_act):
                        return theta, -float("inf"), None
                    total_lj += float(lj_act)
                    if need_grad_info:
                        glj_arr = np.asarray(glj_act, dtype=np.float64)
                        if not np.all(np.isfinite(glj_arr)):
                            return theta, -float("inf"), None
                        grad_lj_u[u_idx] = glj_arr
                        scalar_jacs.append(
                            (u_idx, th_idx, np.asarray(dth_dz, dtype=np.float64)[rel_idx])
                        )
            else:
                th_full, jac_full = sl.bijector.forward_and_jac(sl_u)
                th_full = np.asarray(th_full, dtype=np.float64).ravel()
                if not np.all(np.isfinite(th_full)):
                    return theta, -float("inf"), None
                jac_full = np.asarray(jac_full, dtype=np.float64)
                theta[sl.z_start : sl.z_stop] = th_full
                if not need_jac and not need_grad_info:
                    continue
                if jac_full.ndim == 2:
                    sub_j = jac_full[np.ix_(rel_idx, rel_idx)]
                    sign, logdet = np.linalg.slogdet(sub_j)
                    if sign <= 0.0 or not np.isfinite(logdet):
                        return theta, -float("inf"), None
                    total_lj += float(logdet)
                    if need_grad_info:
                        # Finite-difference log|det J| gradient for arbitrary custom 2D bijector.
                        eps_fd = 1e-6
                        glj = np.zeros(len(u_idx), dtype=np.float64)
                        for ii, r_i in enumerate(rel_idx):
                            up = sl_u.copy()
                            um = sl_u.copy()
                            up[r_i] += eps_fd
                            um[r_i] -= eps_fd
                            _, jp = sl.bijector.forward_and_jac(up)
                            _, jm = sl.bijector.forward_and_jac(um)
                            sp, lp_p = np.linalg.slogdet(np.asarray(jp)[np.ix_(rel_idx, rel_idx)])
                            sm, lp_m = np.linalg.slogdet(np.asarray(jm)[np.ix_(rel_idx, rel_idx)])
                            if sp <= 0.0 or sm <= 0.0 or not np.isfinite(lp_p) or not np.isfinite(lp_m):
                                return theta, -float("inf"), None
                            glj[ii] = (lp_p - lp_m) / (2.0 * eps_fd)
                        grad_lj_u[u_idx] = glj
                        scalar_jacs.append((u_idx, th_idx, sub_j))
                else:
                    jac_act = np.asarray(jac_full, dtype=np.float64).ravel()[rel_idx]
                    if np.any(np.abs(jac_act) <= 0.0) or not np.all(np.isfinite(jac_act)):
                        return theta, -float("inf"), None
                    total_lj += float(np.sum(np.log(np.abs(jac_act))))
                    if need_grad_info:
                        eps_fd = 1e-6
                        glj = np.zeros(len(u_idx), dtype=np.float64)
                        for ii, r_i in enumerate(rel_idx):
                            up = sl_u.copy()
                            um = sl_u.copy()
                            up[r_i] += eps_fd
                            um[r_i] -= eps_fd
                            _, jp = sl.bijector.forward_and_jac(up)
                            _, jm = sl.bijector.forward_and_jac(um)
                            jp_i = abs(float(np.asarray(jp).ravel()[r_i]))
                            jm_i = abs(float(np.asarray(jm).ravel()[r_i]))
                            if jp_i <= 0.0 or jm_i <= 0.0 or not np.isfinite(jp_i) or not np.isfinite(jm_i):
                                return theta, -float("inf"), None
                            glj[ii] = (np.log(jp_i) - np.log(jm_i)) / (2.0 * eps_fd)
                        grad_lj_u[u_idx] = glj
                        scalar_jacs.append((u_idx, th_idx, jac_act))

        for sl, u_start, k in self._simplex_slots:
            u_blk = u_arr[u_start : u_start + k - 1]
            th_blk, z_stick = _fit.stick_breaking_simplex_forward(u_blk)
            th_blk = np.asarray(th_blk, dtype=np.float64)
            theta[sl.z_start : sl.z_stop] = th_blk
            if np.any(th_blk <= 0.0) or not np.all(np.isfinite(th_blk)):
                return theta, -float("inf"), None
            # Unclamped log-probability shift avoids Simplex.inverse 1e-12 floor,
            # preserving parity with C++ stick-breaking down to <= 1e-200.
            log_p = np.log(np.maximum(th_blk, 1e-300))
            z_sl = log_p - np.max(log_p)
            if not np.all(np.isfinite(z_sl)) or np.min(z_sl) < -500.0:
                return theta, -float("inf"), None
            z_prob[sl.z_start : sl.z_stop] = z_sl
            if need_jac or need_grad_info:
                lj_sp, glj_sp = _fit.stick_breaking_simplex_log_abs_det_jac_and_grad(u_blk)
                if not np.isfinite(lj_sp):
                    return theta, -float("inf"), None
                total_lj += float(lj_sp)
                if need_grad_info:
                    glj_sp_arr = np.asarray(glj_sp, dtype=np.float64)
                    if not np.all(np.isfinite(glj_sp_arr)):
                        return theta, -float("inf"), None
                    grad_lj_u[u_start : u_start + k - 1] = glj_sp_arr
                    stick_cache.append((sl, u_start, k, np.asarray(z_stick, dtype=np.float64)))

        if self._trailing_u_idx:
            theta[self._trailing_th_idx] = u_arr[self._trailing_u_idx]
            z_prob[self._trailing_th_idx] = u_arr[self._trailing_u_idx]

        info = None
        if need_grad_info:
            info = {
                "z_prob": z_prob,
                "grad_lj_u": grad_lj_u,
                "stick_cache": stick_cache,
                "scalar_jacs": scalar_jacs,
            }
        else:
            info = {"z_prob": z_prob}
        return theta, float(total_lj), info

    def u_to_theta(self, u: np.ndarray) -> np.ndarray:
        th, _, _ = self._u_to_theta_impl(u, need_grad_info=False, need_jac=False)
        return th

    def theta_to_u(self, theta: np.ndarray) -> np.ndarray:
        th = np.ascontiguousarray(theta, dtype=np.float64).ravel()
        u_out = np.zeros(self.active_dim, dtype=np.float64)
        for sl, u_idx, th_idx in self._scalar_slots:
            if type(sl.bijector) in _BUILTIN_SCALAR_BIJECTOR_TYPES:
                specs = sl.bijector.to_cpp_spec(sl.z_stop - sl.z_start)
                z_full = np.asarray(
                    _fit.bijector_inverse(th[sl.z_start : sl.z_stop], specs),
                    dtype=np.float64,
                ).ravel()
            else:
                z_full = np.asarray(
                    sl.bijector.inverse(th[sl.z_start : sl.z_stop]), dtype=np.float64
                ).ravel()
            rel = [j - sl.z_start for j in th_idx]
            u_out[u_idx] = z_full[rel]
        for sl, u_start, k in self._simplex_slots:
            u_out[u_start : u_start + k - 1] = _fit.stick_breaking_simplex_inverse(
                th[sl.z_start : sl.z_stop]
            )
        if self._trailing_u_idx:
            u_out[self._trailing_u_idx] = th[self._trailing_th_idx]
        return u_out

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        n = u_batch.shape[0]
        out = np.empty((n, self.theta_dim), dtype=np.float64)
        for i in range(n):
            out[i] = self.u_to_theta(u_batch[i])
        return out

    def log_prob(self, u: np.ndarray) -> float:
        if not np.all(np.isfinite(u)):
            return -float("inf")
        theta, lj, info = self._u_to_theta_impl(u, need_grad_info=False)
        if not np.isfinite(lj) or info is None:
            return -float("inf")
        ev = self.problem.evaluate(info["z_prob"], compute_grad=False)
        data_loss = float(ev.data_loss)
        prior_loss = float(ev.prior_loss)
        lp = -self.loss_scale * data_loss - prior_loss + lj
        return lp if np.isfinite(lp) else -float("inf")

    def log_prob_and_grad(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        zero_g = np.zeros(self.active_dim, dtype=np.float64)
        if not np.all(np.isfinite(u)):
            return -float("inf"), zero_g
        theta, lj, info = self._u_to_theta_impl(u, need_grad_info=True)
        if not np.isfinite(lj) or info is None:
            return -float("inf"), zero_g

        z_prob = info["z_prob"]
        ev = self.problem.evaluate(z_prob, compute_grad=True)
        data_loss = float(ev.data_loss)
        prior_loss = float(ev.prior_loss)
        lp = -self.loss_scale * data_loss - prior_loss + lj
        if not np.isfinite(lp) or not np.all(np.isfinite(ev.grad_z)):
            return -float("inf"), zero_g

        if self.loss_scale == 1.0:
            neg_grad_z = np.asarray(ev.grad_z, dtype=np.float64)
        else:
            if self.prior_eval_fn is None:
                neg_grad_z = self.loss_scale * np.asarray(ev.grad_z, dtype=np.float64)
            else:
                _, g_pr_th = self.prior_eval_fn(theta[: self.param_dim])
                unpacked = self.layout.unpack(z_prob[: self.param_dim])
                g_pr_z = np.zeros(self.theta_dim, dtype=np.float64)
                g_pr_z[: self.param_dim] = self.layout.pullback_theta_grad(g_pr_th, unpacked)
                neg_grad_z = (
                    self.loss_scale * np.asarray(ev.grad_z, dtype=np.float64)
                    + (1.0 - self.loss_scale) * g_pr_z
                )

        grad_u = np.array(info["grad_lj_u"], dtype=np.float64, copy=True)
        for sl, u_idx, th_idx in self._scalar_slots:
            grad_u[u_idx] -= neg_grad_z[th_idx]
        for sl, u_start, k, z_stick in info["stick_cache"]:
            p = theta[sl.z_start : sl.z_stop]
            if np.any(p <= 0.0):
                return -float("inf"), zero_g
            # Because sum_i dtheta_i/du_j = 0, (grad_z_softmax / p) gives exact stick-breaking VJP.
            g_equiv = neg_grad_z[sl.z_start : sl.z_stop] / p
            g_u = _fit.stick_breaking_simplex_vjp(p, z_stick, g_equiv)
            grad_u[u_start : u_start + k - 1] -= np.asarray(g_u, dtype=np.float64)
        if self._trailing_u_idx:
            grad_u[self._trailing_u_idx] -= neg_grad_z[self._trailing_th_idx]

        if not np.all(np.isfinite(grad_u)):
            return -float("inf"), zero_g
        return lp, grad_u


class _PyCallablePosteriorBridge:
    """Adapter for duck-typed custom unconstrained log-posterior objects/tuples."""

    def __init__(self, obj: Any):
        self.layout = None
        if isinstance(obj, tuple) and len(obj) in (2, 3):
            self.active_dim = int(obj[0])
            self.lpg_fn = obj[1]
            self.lp_fn = obj[2] if len(obj) == 3 else None
            self.u0 = np.zeros(self.active_dim, dtype=np.float64)
        elif hasattr(obj, "dim") and hasattr(obj, "log_prob_and_grad"):
            self.active_dim = int(obj.dim)
            self.lpg_fn = obj.log_prob_and_grad
            self.lp_fn = getattr(obj, "log_prob", None)
            self.u0 = (
                np.ascontiguousarray(obj.initial_u(), dtype=np.float64).ravel()
                if hasattr(obj, "initial_u")
                else np.zeros(self.active_dim, dtype=np.float64)
            )
        else:
            raise TypeError(
                f"Expected FitProblem, ShootingProblem, CppFitPosterior, or custom posterior object; got {type(obj).__name__}"
            )
        self.theta_dim = self.active_dim

    def initial_u(self, z0: Optional[Union[np.ndarray, Mapping[str, Any]]]) -> np.ndarray:
        if z0 is None:
            return self.u0.copy()
        arr = np.ascontiguousarray(z0, dtype=np.float64).ravel()
        if arr.size != self.active_dim:
            raise ValueError(f"Expected initial vector of length {self.active_dim}, got {arr.size}")
        return arr

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(u_batch, dtype=np.float64).copy()

    def theta_batch_to_z(self, theta_batch: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()

    def log_prob(self, u: np.ndarray) -> float:
        if self.lp_fn is not None:
            return float(self.lp_fn(u))
        return float(self.lpg_fn(u)[0])

    def log_prob_and_grad(self, u: np.ndarray) -> Tuple[float, np.ndarray]:
        lp, g = self.lpg_fn(u)
        return float(lp), np.ascontiguousarray(g, dtype=np.float64).ravel()


def _try_build_cpp_posterior(problem: FitProblem, z0_arr: np.ndarray, *, loss_scale: float) -> Optional[Any]:
    if not problem._all_cpp_targets():
        return None
    theta0 = np.ascontiguousarray(problem.layout.unpack(z0_arr)["theta"], dtype=np.float64)
    frozen = set(problem._frozen_indices)

    cpp_slots = []
    for sl in problem.layout.slots:
        sp = _build_cpp_slot_spec(sl, frozen, theta0)
        if sp is None:
            return None
        cpp_slots.append(sp)

    cpp_priors = []
    for pr in problem.priors:
        ps = _build_cpp_prior_spec(pr, problem.layout)
        if ps is None:
            return None
        cpp_priors.append(ps)

    seed_list = problem.seeds if (problem.seeds is not None and len(problem.seeds) > 0) else [None]
    seed_nets = []
    seed_plans = []
    for sd in seed_list:
        net_s, plan_s = problem._seed_compiled_net(sd)
        seed_nets.append(net_s)
        seed_plans.append(plan_s)

    base_cfg = _ir.AdjointConfig(
        n_steps=problem.n_steps,
        burn_in_steps=problem.burn_in_steps,
        segment_length=problem.segment_length,
        max_checkpoints=problem.max_checkpoints,
        worker_scratch_budget_bytes=problem.worker_scratch_budget_bytes,
        collect_outputs=True,
        collect_final_states=False,
        initial_states=(
            [np.ascontiguousarray(x, dtype=np.float32) for x in problem.layout.base_x0]
            if problem.layout.base_x0 is not None
            else []
        ),
        initial_histories=list(problem._initial_histories),
        derived_recompute=list(problem.layout.derived_recompute),
        want_grad_initial_states=bool(problem.layout.want_grad_initial_states),
        want_grad_subnet_params=bool(problem.layout.want_grad_subnet_params),
        want_grad_neural_ode_weights=bool(problem.layout.want_grad_neural_ode_weights),
        want_grad_coupling_params=bool(problem.layout.want_grad_coupling_params),
        want_grad_coupling_scale=bool(problem.layout.want_grad_coupling_scale),
        want_grad_proj_weights=bool(problem.layout.want_grad_proj_weights),
        want_grad_proj_cv=bool(problem.layout.want_grad_proj_cv),
        want_grad_proj_lengths=bool(problem.layout.want_grad_proj_lengths),
        want_grad_monitor_params=bool(problem.layout.want_grad_monitor_params),
        want_grad_stim_scales=bool(problem.layout.want_grad_stim_scales),
    )

    cfg = _fit.CppFitPosteriorConfig()
    cfg.base_config = base_cfg
    cfg.seed_nets = seed_nets
    cfg.seed_plans = seed_plans
    cfg.targets = problem._build_cpp_target_specs()
    cfg.slots = cpp_slots
    cfg.priors = cpp_priors
    cfg.theta_dim = int(problem.dim)
    cfg.loss_scale = float(loss_scale)
    cfg.pool_memory_budget_bytes = int(problem.pool_memory_budget_bytes)

    bw_mon_indices = {
        sl.index for sl in problem.layout.slots if sl.kind == "mon_bw_field"
    }
    for mi in sorted(bw_mon_indices):
        ms = problem.mon_specs[mi]
        bw_p = (
            np.asarray(ms.bw_params, dtype=np.float64)
            if len(ms.bw_params) == 10
            else _BW_PARAM_DEFAULTS
        )
        cfg.add_bw_default(int(mi), bw_p)

    if problem.layout._codim3_slots_by_subnet:
        for si, arc in sorted(problem.layout._codim3_base_arcs.items()):
            cfg.add_codim3_base_arc(int(si), np.asarray(arc, dtype=np.float64))

    return _fit.CppFitPosterior(cfg)


class _PosteriorHandle:
    """Unified runner interface across CppFitPosterior, Python problem bridge, and callables."""

    def __init__(self, problem: Any, z0: Optional[Union[np.ndarray, Mapping[str, Any]]], *, loss_scale: float):
        self.problem = problem
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.cpp_posterior: Optional[Any] = None
        self.py_bridge: Optional[Any] = None
        self.z0_arr: Optional[np.ndarray] = None
        self._frozen_indices: set = set()
        self._active_scalar_u_idx: List[int] = []
        self._active_scalar_th_idx: List[int] = []
        self._simplex_slots: List[Tuple[Any, int, int]] = []

        if isinstance(problem, _fit.CppFitPosterior):
            self.cpp_posterior = problem
            self.layout = None
            self.active_dim = int(problem.dim)
            self.theta_dim = int(problem.theta_dim)
            self.u0 = (
                np.zeros(self.active_dim, dtype=np.float64)
                if z0 is None
                else np.ascontiguousarray(z0, dtype=np.float64).ravel()
            )
            if self.u0.size != self.active_dim:
                raise ValueError(f"Expected initial vector of length {self.active_dim}, got {self.u0.size}")
            return

        if isinstance(problem, FitProblem):
            z0_arr = problem._coerce_z_arg(z0)
            self.z0_arr = z0_arr.copy()
            self.layout = problem.layout
            self._frozen_indices = set(getattr(problem, "_frozen_indices", set()) or ())
            self._init_u_map(self.layout, int(problem.dim))
            cpp_post = _try_build_cpp_posterior(problem, z0_arr, loss_scale=self.loss_scale)
            theta0 = np.ascontiguousarray(problem.layout.unpack(z0_arr)["theta"], dtype=np.float64)
            if cpp_post is not None:
                self.cpp_posterior = cpp_post
                self.active_dim = int(cpp_post.dim)
                self.theta_dim = int(cpp_post.theta_dim)
                self.u0 = np.asarray(cpp_post.theta_to_u(theta0), dtype=np.float64)
            else:
                self.py_bridge = _PyLayoutPosteriorBridge(problem, z0_arr, loss_scale=self.loss_scale)
                self.active_dim = int(self.py_bridge.active_dim)
                self.theta_dim = int(self.py_bridge.theta_dim)
                self.u0 = np.asarray(self.py_bridge.theta_to_u(theta0), dtype=np.float64)
            return

        if isinstance(problem, ShootingProblem):
            z_def = problem.initial_z()
            p_dim = int(problem.param_dim)
            if z0 is None:
                z0_arr = z_def
            elif isinstance(z0, Mapping):
                z0_arr = z_def.copy()
                z0_arr[:p_dim] = problem.base_problem._coerce_z_arg(z0)
            else:
                z_in = np.ascontiguousarray(z0, dtype=np.float64).ravel()
                if z_in.size == int(problem.dim):
                    z0_arr = z_in
                elif z_in.size == p_dim:
                    z0_arr = z_def.copy()
                    z0_arr[:p_dim] = z_in
                else:
                    raise ValueError(
                        f"Expected initial vector of length {problem.dim} (or {p_dim} params), got {z_in.size}"
                    )
            self.z0_arr = z0_arr.copy()
            self.layout = problem.layout
            self._frozen_indices = set(getattr(problem, "_frozen_indices", set()) or ())
            self._init_u_map(self.layout, int(problem.dim))
            theta0 = np.empty(int(problem.dim), dtype=np.float64)
            theta0[:p_dim] = np.ascontiguousarray(
                problem.layout.unpack(z0_arr[:p_dim])["theta"], dtype=np.float64
            )
            if int(problem.dim) > p_dim:
                theta0[p_dim:] = z0_arr[p_dim:]
            self.py_bridge = _PyLayoutPosteriorBridge(problem, z0_arr, loss_scale=self.loss_scale)
            self.active_dim = int(self.py_bridge.active_dim)
            self.theta_dim = int(self.py_bridge.theta_dim)
            self.u0 = np.asarray(self.py_bridge.theta_to_u(theta0), dtype=np.float64)
            return

        cb = _PyCallablePosteriorBridge(problem)
        self.layout = None
        self.py_bridge = cb
        self.active_dim = cb.active_dim
        self.theta_dim = cb.theta_dim
        self.u0 = cb.initial_u(z0)

    def _init_u_map(self, layout: Any, total_dim: int) -> None:
        u_cursor = 0
        for sl in layout.slots:
            if isinstance(sl.bijector, Simplex):
                fmask = [1 if i in self._frozen_indices else 0 for i in range(sl.z_start, sl.z_stop)]
                if any(fmask):
                    if not all(fmask):
                        raise ValueError(
                            f"Simplex parameter {sl.spec.path!r} cannot be partially frozen."
                        )
                    continue
                k = int(sl.z_stop - sl.z_start)
                self._simplex_slots.append((sl, u_cursor, k))
                u_cursor += k - 1
            else:
                for j in range(sl.z_start, sl.z_stop):
                    if j not in self._frozen_indices:
                        self._active_scalar_u_idx.append(u_cursor)
                        self._active_scalar_th_idx.append(j)
                        u_cursor += 1
        for j in range(int(layout.dim), total_dim):
            if j not in self._frozen_indices:
                self._active_scalar_u_idx.append(u_cursor)
                self._active_scalar_th_idx.append(j)
                u_cursor += 1

    def run_lbfgs(self, cfg: Any, u_init: np.ndarray) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_lbfgs_cpp(self.cpp_posterior, cfg, u_init)
        return _fit.run_lbfgs_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_init,
        )

    def run_pathfinder(self, cfg: Any, u_inits: np.ndarray) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_pathfinder_cpp(self.cpp_posterior, cfg, u_inits)
        return _fit.run_pathfinder_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_inits,
        )

    def run_nuts(self, cfg: Any, u_inits: np.ndarray, inv_metric_init: Optional[np.ndarray]) -> Any:
        if self.cpp_posterior is not None:
            return _fit.run_nuts_cpp(self.cpp_posterior, cfg, u_inits, inv_metric_init)
        return _fit.run_nuts_py(
            self.active_dim,
            self.py_bridge.log_prob_and_grad,
            self.py_bridge.log_prob,
            cfg,
            u_inits,
            inv_metric_init,
        )

    def u_batch_to_theta(self, u_batch: np.ndarray) -> np.ndarray:
        if self.cpp_posterior is not None:
            return np.asarray(self.cpp_posterior.u_batch_to_theta(u_batch), dtype=np.float64)
        return np.asarray(self.py_bridge.u_batch_to_theta(u_batch), dtype=np.float64)

    def u_batch_to_z(self, u_batch: np.ndarray, theta_batch: np.ndarray) -> np.ndarray:
        if self.layout is None or self.z0_arr is None:
            return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()
        n_rows = u_batch.shape[0]
        z_out = np.broadcast_to(self.z0_arr, (n_rows, self.theta_dim)).copy()
        if self._active_scalar_u_idx:
            z_out[:, self._active_scalar_th_idx] = u_batch[:, self._active_scalar_u_idx]
        for sl, _, _ in self._simplex_slots:
            th_sl = theta_batch[:, sl.z_start : sl.z_stop]
            for r in range(n_rows):
                z_out[r, sl.z_start : sl.z_stop] = np.asarray(
                    sl.bijector.inverse(th_sl[r]), dtype=np.float64
                ).ravel()
        return z_out

    def theta_batch_to_z(self, theta_batch: np.ndarray) -> np.ndarray:
        if self.layout is not None:
            return _theta_batch_to_z(self.layout, theta_batch)
        return np.ascontiguousarray(theta_batch, dtype=np.float64).copy()


def _select_dispersed_inits(pf_res: PathfinderResult, num_chains: int) -> np.ndarray:
    u_pool = np.asarray(pf_res.u, dtype=np.float64)
    lp_pool = np.asarray(pf_res.lp, dtype=np.float64)
    if u_pool.ndim != 2 or u_pool.shape[0] == 0:
        raise RuntimeError("Pathfinder returned no valid draws to warm-start NUTS.")
    is_resampled = bool(getattr(pf_res, "psis_resampled", True))
    finite_mask = np.isfinite(lp_pool) & np.all(np.isfinite(u_pool), axis=1)
    weights = None
    if (
        not is_resampled
        and pf_res.psis_weights.ndim == 1
        and pf_res.psis_weights.shape[0] == u_pool.shape[0]
    ):
        w_raw = np.asarray(pf_res.psis_weights, dtype=np.float64)
        pos_mask = finite_mask & np.isfinite(w_raw) & (w_raw > 0.0)
        if np.any(pos_mask):
            finite_mask = pos_mask
            weights = w_raw[finite_mask]

    u_valid = u_pool[finite_mask] if np.any(finite_mask) else u_pool
    lp_valid = lp_pool[finite_mask] if np.any(finite_mask) else lp_pool
    if u_valid.shape[0] == 0:
        raise RuntimeError("Pathfinder returned no valid draws to warm-start NUTS.")
    n_avail = u_valid.shape[0]
    order = np.argsort(lp_valid, kind="stable")
    if weights is not None:
        w_ord = weights[order]
        w_sum = float(np.sum(w_ord))
        if w_sum > 0.0 and np.isfinite(w_sum):
            if num_chains == 1:
                return np.ascontiguousarray(u_valid[order[-1 :]], dtype=np.float64)
            cdf = np.cumsum(w_ord / w_sum)
            probs = np.linspace(0.25, 0.95, num_chains)
            idx_in_ord = np.clip(np.searchsorted(cdf, probs), 0, n_avail - 1)
            return np.ascontiguousarray(u_valid[order[idx_in_ord]], dtype=np.float64)

    if n_avail >= num_chains:
        # Spread chains across quantiles of the empirical draws ordered by log_prob.
        if num_chains == 1:
            sel = np.array([order[-1]], dtype=np.intp)
        else:
            q_idx = np.linspace(n_avail // 4, n_avail - 1, num_chains, dtype=np.intp)
            sel = order[q_idx]
        return np.ascontiguousarray(u_valid[sel], dtype=np.float64)
    sel = np.arange(num_chains, dtype=np.intp) % n_avail
    return np.ascontiguousarray(u_valid[sel], dtype=np.float64)


class StanPathfinderSampler:
    """Stan Multi-Path Pathfinder variational posterior approximator.

    Combines L-BFGS optimization trajectories, factored dense/sparse QR-Cholesky
    inverse-Hessian Gaussian approximations selected via forward ELBO, and
    Pareto Smoothed Importance Sampling (PSIS) resampling.
    """

    def __init__(
        self,
        *,
        num_paths: int = 4,
        num_draws: int = 1000,
        num_psis_draws: int = 1000,
        num_elbo_draws: int = 25,
        max_lbfgs_iters: int = 200,
        history_size: int = 5,
        init_radius: float = 2.0,
        psis_resample: bool = True,
        loss_scale: float = 1.0,
        n_threads: int = 0,
        seed: int = 0,
    ):
        self.num_paths = int(num_paths)
        self.num_draws = int(num_draws)
        self.num_psis_draws = int(num_psis_draws)
        self.num_elbo_draws = int(num_elbo_draws)
        self.max_lbfgs_iters = int(max_lbfgs_iters)
        self.history_size = int(history_size)
        self.init_radius = float(init_radius)
        self.psis_resample = bool(psis_resample)
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.n_threads = int(n_threads)
        self.seed = _validate_seed(seed)
        if (
            self.num_paths <= 0
            or self.num_draws <= 0
            or self.num_psis_draws <= 0
            or self.num_elbo_draws <= 0
            or self.max_lbfgs_iters <= 0
            or self.history_size <= 0
        ):
            raise ValueError("StanPathfinderSampler counts and iteration caps must be > 0")
        if not np.isfinite(self.init_radius) or self.init_radius < 0.0:
            raise ValueError("StanPathfinderSampler init_radius must be finite >= 0")
        if self.n_threads < 0:
            raise ValueError("StanPathfinderSampler n_threads must be >= 0")

    def sample(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
        *,
        loss_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> PathfinderResult:
        """Approximate the posterior of *problem* and return importance-weighted draws."""
        eff_loss_scale = _validate_loss_scale(self.loss_scale if loss_scale is None else loss_scale)
        eff_seed = _validate_seed(self.seed if seed is None else seed)
        handle = _PosteriorHandle(problem, z0, loss_scale=eff_loss_scale)
        return self._sample_with_handle(handle, loss_scale=eff_loss_scale, seed=eff_seed)

    def _sample_with_handle(
        self,
        handle: _PosteriorHandle,
        *,
        loss_scale: float,
        seed: int,
    ) -> PathfinderResult:
        t0 = time.perf_counter()
        cfg = _fit.PathfinderConfig()
        cfg.num_paths = self.num_paths
        cfg.num_draws = self.num_draws
        cfg.num_psis_draws = self.num_psis_draws
        cfg.num_elbo_draws = self.num_elbo_draws
        cfg.max_lbfgs_iters = self.max_lbfgs_iters
        cfg.history_size = self.history_size
        cfg.init_radius = self.init_radius
        cfg.psis_resample = self.psis_resample
        cfg.n_threads = self.n_threads
        cfg.seed = seed

        cpp_res = handle.run_pathfinder(cfg, handle.u0)

        u_draws = np.ascontiguousarray(cpp_res.draws, dtype=np.float64)
        psis_w = np.ascontiguousarray(cpp_res.psis_weights, dtype=np.float64)
        theta_draws = handle.u_batch_to_theta(u_draws)
        z_draws = handle.u_batch_to_z(u_draws, theta_draws)
        params_mean, draws_params = _theta_to_draws_params(
            handle.layout,
            theta_draws,
            (u_draws.shape[0],),
            weights=psis_w if not self.psis_resample else None,
        )
        elapsed = time.perf_counter() - t0

        return PathfinderResult(
            params=params_mean,
            draws_params=draws_params,
            theta=theta_draws,
            u=u_draws,
            z=z_draws,
            lp=np.ascontiguousarray(cpp_res.lp, dtype=np.float64),
            lp_approx=np.ascontiguousarray(cpp_res.lp_approx, dtype=np.float64),
            elbo=float(cpp_res.elbo),
            path_elbos=np.ascontiguousarray(cpp_res.path_elbos, dtype=np.float64),
            pareto_k=float(cpp_res.pareto_k),
            psis_weights=psis_w,
            inv_metric_diag=np.ascontiguousarray(cpp_res.inv_metric_diag, dtype=np.float64),
            inv_metric_dense=np.ascontiguousarray(cpp_res.inv_metric_dense, dtype=np.float64),
            num_paths_succeeded=int(cpp_res.num_paths_succeeded),
            n_grad_evals=int(cpp_res.n_grad_evals),
            n_lp_evals=int(cpp_res.n_lp_evals),
            psis_resampled=self.psis_resample,
            elapsed_seconds=float(elapsed),
            extra={
                "backend": "cpp" if handle.cpp_posterior is not None else "python",
                "active_dim": int(handle.active_dim),
                "theta_dim": int(handle.theta_dim),
                "loss_scale": loss_scale,
            },
        )


class StanNutsSampler:
    """Stan Adaptive Multinomial NUTS Hamiltonian Monte Carlo sampler.

    Supports ``UnitE``, ``DiagE``, and ``DenseE`` Euclidean metrics with three-stage
    windowed Welford metric adaptation, Nesterov dual-averaging stepsize tuning,
    E-BFMI energy diagnostics, split-Rhat, and rank-normalized bulk/tail ESS.
    Defaults to ``init="pathfinder"`` for mass-matrix & dispersed draw warm-starting.
    """

    def __init__(
        self,
        *,
        num_chains: int = 4,
        num_warmup: int = 500,
        num_samples: int = 500,
        thin: int = 1,
        save_warmup: bool = False,
        metric: str = "dense",
        adapt_engaged: bool = True,
        adapt_delta: float = 0.8,
        max_treedepth: int = 10,
        stepsize: float = 1.0,
        init: Union[str, PathfinderResult, np.ndarray] = "pathfinder",
        init_radius: float = 2.0,
        pathfinder_kwargs: Optional[Mapping[str, Any]] = None,
        loss_scale: float = 1.0,
        n_threads: int = 0,
        seed: int = 0,
    ):
        self.num_chains = int(num_chains)
        self.num_warmup = int(num_warmup)
        self.num_samples = int(num_samples)
        self.thin = int(thin)
        self.save_warmup = bool(save_warmup)
        self.metric_name, self.metric_enum = _resolve_metric_kind(metric)
        self.adapt_engaged = bool(adapt_engaged)
        self.adapt_delta = float(adapt_delta)
        self.max_treedepth = int(max_treedepth)
        self.stepsize = float(stepsize)
        self.init = init
        self.init_radius = float(init_radius)
        self.pathfinder_kwargs = dict(pathfinder_kwargs) if pathfinder_kwargs else {}
        self.loss_scale = _validate_loss_scale(loss_scale)
        self.n_threads = int(n_threads)
        self.seed = _validate_seed(seed)
        if self.num_chains <= 0 or self.num_warmup < 0 or self.num_samples < 0 or self.thin <= 0 or self.max_treedepth <= 0:
            raise ValueError("StanNutsSampler chain, iteration, thin, and max_treedepth bounds invalid")
        if not np.isfinite(self.adapt_delta) or not (0.0 < self.adapt_delta < 1.0):
            raise ValueError("StanNutsSampler adapt_delta must be in (0, 1)")
        if not np.isfinite(self.stepsize) or self.stepsize < 0.0:
            raise ValueError("StanNutsSampler stepsize must be finite >= 0")
        if not np.isfinite(self.init_radius) or self.init_radius < 0.0:
            raise ValueError("StanNutsSampler init_radius must be finite >= 0")
        if self.n_threads < 0:
            raise ValueError("StanNutsSampler n_threads must be >= 0")

    def sample(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any]]] = None,
        *,
        init: Optional[Union[str, PathfinderResult, np.ndarray]] = None,
        pathfinder_result: Optional[PathfinderResult] = None,
        loss_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> NutsResult:
        """Draw multi-chain MCMC posterior samples from *problem*."""
        t0 = time.perf_counter()
        eff_loss_scale = _validate_loss_scale(self.loss_scale if loss_scale is None else loss_scale)
        eff_seed = _validate_seed(self.seed if seed is None else seed)
        eff_init = self.init if init is None else init

        handle = _PosteriorHandle(problem, z0, loss_scale=eff_loss_scale)
        d_act = handle.active_dim

        pf_res: Optional[PathfinderResult] = pathfinder_result
        inv_metric_init: Optional[np.ndarray] = None
        nuts_init_radius = float(self.init_radius)

        if isinstance(eff_init, PathfinderResult):
            pf_res = eff_init
            if pf_res.u.ndim != 2 or pf_res.u.shape[1] != d_act:
                raise ValueError(
                    f"PathfinderResult u has shape {pf_res.u.shape}, expected (*, {d_act})"
                )
            u_inits = _select_dispersed_inits(pf_res, self.num_chains)
            nuts_init_radius = 0.0
        elif pf_res is not None and (isinstance(eff_init, str) and eff_init.strip().lower() == "pathfinder"):
            if pf_res.u.ndim != 2 or pf_res.u.shape[1] != d_act:
                raise ValueError(
                    f"PathfinderResult u has shape {pf_res.u.shape}, expected (*, {d_act})"
                )
            u_inits = _select_dispersed_inits(pf_res, self.num_chains)
            nuts_init_radius = 0.0
        elif isinstance(eff_init, str):
            mode = eff_init.strip().lower()
            if mode == "pathfinder":
                pf_kw = dict(self.pathfinder_kwargs)
                pf_ls = _validate_loss_scale(pf_kw.pop("loss_scale", eff_loss_scale))
                pf_sd = _validate_seed(pf_kw.pop("seed", (eff_seed ^ 0x5046494E) & 0xFFFFFFFFFFFFFFFF))
                pf_kw.setdefault("n_threads", self.n_threads)
                pf_sampler = StanPathfinderSampler(loss_scale=pf_ls, seed=pf_sd, **pf_kw)
                pf_handle = (
                    handle
                    if pf_ls == eff_loss_scale
                    else _PosteriorHandle(problem, z0, loss_scale=pf_ls)
                )
                pf_res = pf_sampler._sample_with_handle(pf_handle, loss_scale=pf_ls, seed=pf_sd)
                u_inits = _select_dispersed_inits(pf_res, self.num_chains)
                nuts_init_radius = 0.0
            elif mode == "map":
                lcfg = _fit.LbfgsConfig()
                lcfg.seed = eff_seed
                lres = handle.run_lbfgs(lcfg, handle.u0)
                u_inits = np.ascontiguousarray(lres.u_opt, dtype=np.float64)
                nuts_init_radius = min(self.init_radius, 0.1) if self.init_radius > 0.0 else 0.0
            elif mode == "z0":
                u_inits = handle.u0
                nuts_init_radius = 0.0
            elif mode == "random":
                u_inits = handle.u0
                nuts_init_radius = self.init_radius
            else:
                raise ValueError(
                    f"Unknown init mode {eff_init!r}; expected 'pathfinder', 'map', 'z0', 'random', array, or PathfinderResult."
                )
        else:
            arr = np.ascontiguousarray(eff_init, dtype=np.float64)
            if arr.ndim == 1:
                if arr.size != d_act:
                    raise ValueError(
                        f"Expected 1D init array of length {d_act}, got {arr.size}"
                    )
                u_inits = arr
            elif arr.ndim == 2 and arr.shape in ((1, d_act), (self.num_chains, d_act)):
                u_inits = arr
            else:
                raise ValueError(
                    f"Expected init array of shape ({d_act},) or ({self.num_chains}, {d_act}), got {arr.shape}"
                )
            nuts_init_radius = 0.0

        if pf_res is not None:
            if self.metric_name == "dense":
                if pf_res.inv_metric_dense.shape == (d_act, d_act):
                    inv_metric_init = np.ascontiguousarray(
                        pf_res.inv_metric_dense, dtype=np.float64
                    )
                elif pf_res.inv_metric_diag.size == d_act:
                    inv_metric_init = np.ascontiguousarray(
                        pf_res.inv_metric_diag, dtype=np.float64
                    ).ravel()
            elif self.metric_name == "diag" and pf_res.inv_metric_diag.size == d_act:
                inv_metric_init = np.ascontiguousarray(
                    pf_res.inv_metric_diag, dtype=np.float64
                ).ravel()

        cfg = _fit.NutsConfig()
        cfg.num_chains = self.num_chains
        cfg.num_warmup = self.num_warmup
        cfg.num_samples = self.num_samples
        cfg.thin = self.thin
        cfg.save_warmup = self.save_warmup
        cfg.metric = self.metric_enum
        cfg.adapt_engaged = self.adapt_engaged
        cfg.adapt_delta = self.adapt_delta
        cfg.max_treedepth = self.max_treedepth
        cfg.stepsize = self.stepsize
        cfg.init_radius = nuts_init_radius
        cfg.n_threads = self.n_threads
        cfg.seed = eff_seed

        cpp_res = handle.run_nuts(cfg, u_inits, inv_metric_init)

        raw_draws = np.ascontiguousarray(cpp_res.draws, dtype=np.float64)
        n_w = int(cpp_res.num_warmup_saved)
        warmup_u = np.ascontiguousarray(raw_draws[:, :n_w, :], dtype=np.float64) if n_w > 0 else None
        post_u = np.ascontiguousarray(raw_draws[:, n_w:, :], dtype=np.float64)

        c, n_s, _ = post_u.shape
        theta_post = handle.u_batch_to_theta(post_u.reshape(-1, d_act)).reshape(
            c, n_s, handle.theta_dim
        )
        z_post = handle.u_batch_to_z(
            post_u.reshape(-1, d_act), theta_post.reshape(-1, handle.theta_dim)
        ).reshape(c, n_s, handle.theta_dim)
        params_mean, draws_params = _theta_to_draws_params(handle.layout, theta_post, (c, n_s))
        elapsed = time.perf_counter() - t0

        return NutsResult(
            params=params_mean,
            draws_params=draws_params,
            theta=theta_post,
            u=post_u,
            z=z_post,
            log_prob=np.ascontiguousarray(cpp_res.log_prob[:, n_w:], dtype=np.float64),
            accept_stat=np.ascontiguousarray(cpp_res.accept_stat[:, n_w:], dtype=np.float64),
            stepsize=np.ascontiguousarray(cpp_res.stepsize_trace[:, n_w:], dtype=np.float64),
            adapted_stepsize=np.ascontiguousarray(cpp_res.adapted_stepsize, dtype=np.float64),
            treedepth=np.ascontiguousarray(cpp_res.treedepth[:, n_w:], dtype=np.int32),
            n_leapfrog=np.ascontiguousarray(cpp_res.n_leapfrog[:, n_w:], dtype=np.int32),
            divergent=np.ascontiguousarray(cpp_res.divergent[:, n_w:], dtype=bool),
            energy=np.ascontiguousarray(cpp_res.energy[:, n_w:], dtype=np.float64),
            inv_metric=np.ascontiguousarray(cpp_res.inv_metric, dtype=np.float64),
            rhat=np.ascontiguousarray(cpp_res.rhat, dtype=np.float64),
            ess_bulk=np.ascontiguousarray(cpp_res.ess_bulk, dtype=np.float64),
            ess_tail=np.ascontiguousarray(cpp_res.ess_tail, dtype=np.float64),
            ebfmi=np.ascontiguousarray(cpp_res.ebfmi, dtype=np.float64),
            n_divergent=np.ascontiguousarray(cpp_res.n_divergent, dtype=np.int64),
            n_max_treedepth=np.ascontiguousarray(cpp_res.n_max_treedepth, dtype=np.int64),
            pathfinder_result=pf_res,
            warmup_u=warmup_u,
            elapsed_seconds=float(elapsed),
            extra={
                "backend": "cpp" if handle.cpp_posterior is not None else "python",
                "metric": self.metric_name,
                "active_dim": int(handle.active_dim),
                "theta_dim": int(handle.theta_dim),
                "loss_scale": eff_loss_scale,
            },
        )
