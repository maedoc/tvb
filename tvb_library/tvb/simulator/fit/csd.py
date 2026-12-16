# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Differentiable whole-brain DCM-CSD over arbitrary TVB neural mass models.

Provides pure TVB + NumPy + SciPy (zero ``mne`` dependency):

- :func:`analytical_sensor_csd`: full complex sensor/parcel cross-spectral density
  with exact delayed resolvent, arbitrary C++ neural mass Jacobians, linear
  state-variable observation combinations (e.g. ``y1 - y2`` for ``JansenRit``),
  optional forward/leadfield matrices, and colored :math:`1/f^\\alpha` innovation
  and observation noise.
- :func:`csd_to_psd` and :func:`csd_to_coherence`: spectral post-processing helpers.
- :class:`CSDFitProblem`: differentiable MAP/MLE fitting problem compatible with
  :class:`~tvb.simulator.fit.optimizers.ScipyOptimizer` and
  :class:`~tvb.simulator.fit.optimizers.AdamWOptimizer`, featuring exact reverse-mode
  adjoint resolvent gradients + implicit-function-theorem equilibrium sensitivities
  and ``LatentConnectome`` VJP hooks.
- :func:`laplace_evidence` / :class:`LaplaceEvidenceResult`: Laplace Free Energy,
  posterior covariance, AIC, and BIC for Bayesian model comparison across neural
  mass models.
"""

from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse as sp_sparse

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits  # type: ignore
except ImportError:  # pragma: no cover
    _threadpool_limits = None

from tvb.simulator.backend.cpp.ir_adapters import pack_model_params

from ._ext import _cpp
from .inference_bridge import coerce_fit_priors
from .params import Bijector, FitParameter, Identity, _coerce_theta_with_bijector
from .priors import BasePrior, GaussianPrior
from .result import FitEvalResult, FitResult

_ir = _cpp.ir


def _blas_thread_guard(limits: int = 1):
    """Cap BLAS thread pool during small-to-medium dense solves if ``threadpoolctl`` is installed."""
    if _threadpool_limits is None:
        return contextlib.nullcontext()
    return _threadpool_limits(limits=limits)


# ---------------------------------------------------------------------------
# Pure spectral helper utilities
# ---------------------------------------------------------------------------


def csd_to_psd(csd: np.ndarray) -> np.ndarray:
    """Extract real auto-PSD ``(..., C)`` from complex Hermitian CSD ``(..., C, C)``."""
    arr = np.asarray(csd)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"Expected CSD with trailing shape (C, C), got {arr.shape}")
    return np.ascontiguousarray(
        np.real(np.diagonal(arr, axis1=-2, axis2=-1)), dtype=np.float64
    )


def csd_to_coherence(
    csd: np.ndarray,
    *,
    squared: bool = False,
    complex_coherency: bool = False,
    eps: float = 1e-18,
) -> np.ndarray:
    """Compute magnitude coherence, magnitude-squared coherence, or complex coherency.

    Parameters
    ----------
    csd : np.ndarray, shape ``(..., C, C)``
        Complex Hermitian cross-spectral density tensor.
    squared : bool
        If ``True`` (and ``complex_coherency=False``), return magnitude-squared
        coherence :math:`|S_{ij}|^2 / (S_{ii} S_{jj})`.
    complex_coherency : bool
        If ``True``, return complex coherency :math:`S_{ij} / \\sqrt{S_{ii} S_{jj}}`.
    eps : float
        Numerical floor for auto-spectral normalization.
    """
    arr = np.asarray(csd, dtype=np.complex128)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"Expected CSD with trailing shape (C, C), got {arr.shape}")
    diag = np.maximum(np.real(np.diagonal(arr, axis1=-2, axis2=-1)), float(eps))
    denom = np.sqrt(diag[..., :, None] * diag[..., None, :])
    coherency = arr / denom
    if complex_coherency:
        return coherency
    mag = np.abs(coherency)
    if squared:
        return np.clip(mag * mag, 0.0, 1.0)
    return np.clip(mag, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Internal helpers: model resolution, observation matrix, Newton equilibrium
# ---------------------------------------------------------------------------


def _dense_square(mat: Optional[Any], n: int, name: str) -> Optional[np.ndarray]:
    if mat is None:
        return None
    if sp_sparse.issparse(mat):
        arr = np.asarray(mat.toarray(), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(mat, dtype=np.float64)
    if arr.shape != (n, n):
        raise ValueError(f"{name} expected shape ({n}, {n}), got {arr.shape}")
    return arr


def _extract_gain_matrix(gain: Optional[Any], n_nodes: int) -> np.ndarray:
    """Return ``(C, N)`` float64 leadfield matrix (identity when ``gain is None``)."""
    if gain is None:
        return np.eye(n_nodes, dtype=np.float64)
    if hasattr(gain, "gain") and not isinstance(gain, np.ndarray):
        gain = gain.gain
    arr = np.ascontiguousarray(gain, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != n_nodes:
        raise ValueError(
            f"gain must have shape (n_channels, {n_nodes}), got {arr.shape}"
        )
    return arr


def _resolve_obs_weights(
    n_svar: int,
    *,
    obs_svar: int = 0,
    obs_weights: Optional[
        Union[Mapping[Union[int, str], float], Sequence[float], np.ndarray]
    ] = None,
    state_variables: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Resolve observation linear combination across state variables -> ``(n_svar,)``."""
    w = np.zeros(int(n_svar), dtype=np.float64)
    if obs_weights is None:
        idx = int(obs_svar)
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"obs_svar={idx} out of range [0, {n_svar})")
        w[idx] = 1.0
        return w

    if isinstance(obs_weights, Mapping):
        sv_map = (
            {str(name): i for i, name in enumerate(state_variables)}
            if state_variables is not None
            else {}
        )
        for key, val in obs_weights.items():
            if isinstance(key, (int, np.integer)):
                idx = int(key)
            elif str(key) in sv_map:
                idx = sv_map[str(key)]
            else:
                raise ValueError(
                    f"Unknown state variable key {key!r} in obs_weights "
                    f"(state_variables={state_variables})"
                )
            if idx < 0 or idx >= n_svar:
                raise ValueError(f"obs_weights index {idx} out of range [0, {n_svar})")
            w[idx] += float(val)
        return w

    arr = np.asarray(obs_weights, dtype=np.float64).ravel()
    if arr.size != n_svar:
        raise ValueError(
            f"obs_weights sequence length {arr.size} != n_svar ({n_svar})"
        )
    return arr.copy()


def _build_full_observation_matrix(
    gain_cn: np.ndarray, obs_w: np.ndarray
) -> np.ndarray:
    """Build ``G_base = obs_w^T kron gain_cn`` of shape ``(C, n_svar * N)``."""
    # np.kron(obs_w[None, :], gain_cn) maps state vector ordered (S, N) -> C
    return np.ascontiguousarray(
        np.kron(obs_w.reshape(1, -1), gain_cn), dtype=np.float64
    )


def _resolve_cvar_list(
    cvar: Optional[Union[int, Sequence[int]]],
    model: Any,
    info: Any,
) -> Tuple[int, ...]:
    n_cvar = max(1, int(info.n_cvar))
    n_svar = int(info.n_svar)
    if cvar is not None:
        if isinstance(cvar, (int, np.integer)):
            cv = [int(cvar)]
        else:
            cv = [int(x) for x in np.asarray(cvar).ravel()]
    elif model is not None and getattr(model, "cvar", None) is not None:
        cv = [int(x) for x in np.asarray(model.cvar).ravel()]
    else:
        cv = [0]
    if not cv:
        cv = [0]
    cv = cv[:n_cvar]
    for s in cv:
        if s < 0 or s >= n_svar:
            raise ValueError(f"cvar entry {s} out of range [0, {n_svar})")
    return tuple(cv)


def _default_x_init(model_name: str, n_svar: int, n_nodes: int) -> np.ndarray:
    """Heuristic equilibrium initial guess in the stable basin of common TVB models."""
    x0 = np.zeros((n_svar, n_nodes, 1), dtype=np.float64)
    if model_name == "ReducedWongWang":
        x0[0, :, 0] = 0.1
    elif model_name == "MontbrioPazoRoxin":
        x0[0, :, 0] = 0.1
        if n_svar > 1:
            x0[1, :, 0] = -2.0
    elif model_name == "JansenRit":
        if n_svar >= 3:
            x0[0, :, 0] = 0.005
            x0[1, :, 0] = 2.0
            x0[2, :, 0] = 2.0
    elif model_name == "WilsonCowan":
        x0[:, :, 0] = 0.1
    elif model_name.startswith("Zerlaut"):
        x0[0, :, 0] = 0.002
        if n_svar > 1:
            x0[1, :, 0] = 0.005
    return x0


def _make_coupling_arrays(
    x: np.ndarray,
    weights: np.ndarray,
    cvar: Tuple[int, ...],
    n_cvar: int,
    coupling_a: float,
    coupling_b: float,
    coupling_scale: float,
    local_coupling: Optional[np.ndarray],
    n_lc: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    n_nodes = x.shape[1]
    c_arr = np.zeros((max(1, n_cvar), n_nodes, 1), dtype=np.float64)
    for m, s_m in enumerate(cvar):
        c_arr[m, :, 0] = coupling_scale * (
            coupling_a * (weights @ x[s_m, :, 0]) + coupling_b
        )
    lc_arr = None
    if local_coupling is not None and n_lc > 0:
        lc_arr = np.zeros((n_lc, n_nodes, 1), dtype=np.float64)
        for m in range(min(n_lc, len(cvar))):
            lc_arr[m, :, 0] = local_coupling @ x[cvar[m], :, 0]
    return c_arr, lc_arr


def _assemble_jacobians_vec(
    Jx: np.ndarray,
    Jc: np.ndarray,
    weights: np.ndarray,
    cvar: Tuple[int, ...],
    coupling_a: float,
    coupling_scale: float,
    *,
    Jlc: Optional[np.ndarray] = None,
    local_coupling: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized assembly of ``(A0, Ac_zero_delay)`` of shape ``(S*N, S*N)`` in ms^-1."""
    n_nodes, _, n_svar, _ = Jx.shape
    dim = n_svar * n_nodes
    A0 = np.zeros((dim, dim), dtype=np.float64)
    Ac = np.zeros((dim, dim), dtype=np.float64)
    node_idx = np.arange(n_nodes)

    Jx_s = Jx[:, 0, :, :]  # (N, S, S)
    for r in range(n_svar):
        r0 = r * n_nodes
        for s_col in range(n_svar):
            c0 = s_col * n_nodes
            A0[r0 + node_idx, c0 + node_idx] = Jx_s[:, r, s_col]

    scale_a = float(coupling_scale) * float(coupling_a)
    Jc_s = Jc[:, 0, :, :]  # (N, S, C)
    if abs(scale_a) > 0.0:
        for m, s_m in enumerate(cvar):
            if m >= Jc_s.shape[2]:
                break
            c0 = s_m * n_nodes
            for r in range(n_svar):
                jc_col = Jc_s[:, r, m]
                if np.any(jc_col != 0.0):
                    r0 = r * n_nodes
                    Ac[r0 : r0 + n_nodes, c0 : c0 + n_nodes] += (
                        (scale_a * jc_col)[:, None] * weights
                    )

    if Jlc is not None and local_coupling is not None:
        Jlc_s = Jlc[:, 0, :, :]
        for m in range(min(Jlc_s.shape[2], len(cvar))):
            c0 = cvar[m] * n_nodes
            for r in range(n_svar):
                jlc_col = Jlc_s[:, r, m]
                if np.any(jlc_col != 0.0):
                    r0 = r * n_nodes
                    A0[r0 : r0 + n_nodes, c0 : c0 + n_nodes] += (
                        jlc_col[:, None] * local_coupling
                    )

    return A0, Ac


def _find_fixed_point_vec(
    model_name: str,
    info: Any,
    x_init: np.ndarray,
    params_2d: np.ndarray,
    weights: np.ndarray,
    cvar: Tuple[int, ...],
    *,
    local_coupling: Optional[np.ndarray] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    tol: float = 1e-13,
    max_iter: int = 60,
    damping: float = 1e-11,
) -> Tuple[np.ndarray, bool]:
    """Fast vectorized damped Newton solver for ``f(x*, c(x*), p) = 0``."""
    with _blas_thread_guard(1):
        return _find_fixed_point_vec_impl(
            model_name,
            info,
            x_init,
            params_2d,
            weights,
            cvar,
            local_coupling=local_coupling,
            coupling_a=coupling_a,
            coupling_b=coupling_b,
            coupling_scale=coupling_scale,
            state_bounds=state_bounds,
            tol=tol,
            max_iter=max_iter,
            damping=damping,
        )


def _find_fixed_point_vec_impl(
    model_name: str,
    info: Any,
    x_init: np.ndarray,
    params_2d: np.ndarray,
    weights: np.ndarray,
    cvar: Tuple[int, ...],
    *,
    local_coupling: Optional[np.ndarray] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    tol: float = 1e-13,
    max_iter: int = 60,
    damping: float = 1e-11,
) -> Tuple[np.ndarray, bool]:
    x = np.ascontiguousarray(x_init, dtype=np.float64).copy()
    n_svar, n_nodes, _ = x.shape
    dim = n_svar * n_nodes
    n_cvar = max(1, int(info.n_cvar))
    n_lc = int(info.n_lc_channels)
    eye_reg = float(damping) * np.eye(dim, dtype=np.float64)

    def _clip(arr: np.ndarray) -> np.ndarray:
        if state_bounds is None:
            return arr
        lo, hi = state_bounds
        return np.clip(
            arr,
            -np.inf if lo is None else float(lo),
            np.inf if hi is None else float(hi),
        )

    x = _clip(x)
    for _ in range(int(max_iter)):
        c_arr, lc_arr = _make_coupling_arrays(
            x,
            weights,
            cvar,
            n_cvar,
            coupling_a,
            coupling_b,
            coupling_scale,
            local_coupling,
            n_lc,
        )
        res = _ir.eval_model_jacobian(
            model_name, x, c_arr, params_2d, lc=lc_arr, wrt="all", dtype="float64"
        )
        f = np.asarray(res["dx"], dtype=np.float64)[:, :, 0].ravel()
        if not np.all(np.isfinite(f)):
            return x, False
        norm_f = float(np.linalg.norm(f))
        if norm_f < tol:
            return x, True

        Jx = np.asarray(res["J_x"], dtype=np.float64)
        Jc = np.asarray(res["J_c"], dtype=np.float64)
        Jlc = (
            np.asarray(res["J_lc"], dtype=np.float64)
            if "J_lc" in res and local_coupling is not None
            else None
        )
        A0, Ac = _assemble_jacobians_vec(
            Jx,
            Jc,
            weights,
            cvar,
            coupling_a,
            coupling_scale,
            Jlc=Jlc,
            local_coupling=local_coupling,
        )
        A = A0 + Ac
        try:
            step = np.linalg.solve(A - eye_reg, -f)
        except np.linalg.LinAlgError:
            step, _, _, _ = np.linalg.lstsq(A - eye_reg, -f, rcond=None)
        if not np.all(np.isfinite(step)):
            return x, False

        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            x_cand = x.copy()
            x_cand[:, :, 0] += alpha * step.reshape(n_svar, n_nodes)
            x_cand = _clip(x_cand)
            c_c, lc_c = _make_coupling_arrays(
                x_cand,
                weights,
                cvar,
                n_cvar,
                coupling_a,
                coupling_b,
                coupling_scale,
                local_coupling,
                n_lc,
            )
            r_c = _ir.eval_model_jacobian(
                model_name,
                x_cand,
                c_c,
                params_2d,
                lc=lc_c,
                wrt="state",
                dtype="float64",
            )
            f_c = np.asarray(r_c["dx"], dtype=np.float64)[:, :, 0].ravel()
            if np.all(np.isfinite(f_c)) and float(np.linalg.norm(f_c)) < norm_f:
                x = x_cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            return x, False

    return x, False


def _resolve_model_and_params(
    model: Any,
    model_name: Optional[str],
    params: Optional[np.ndarray],
    n_nodes: int,
) -> Tuple[str, Any, np.ndarray, Optional[Tuple[str, ...]]]:
    """Return ``(model_name, model_info, params_2d, state_variables)``."""
    state_vars: Optional[Tuple[str, ...]] = None
    if model is not None:
        mname = type(model).__name__
        if hasattr(model, "configure"):
            model.configure()
        if hasattr(model, "state_variables"):
            state_vars = tuple(str(s) for s in model.state_variables)
    elif model_name is not None:
        mname = str(model_name)
    else:
        raise ValueError("Must provide either `model` or `model_name`.")

    info = _ir.find_model_by_name(mname)
    if info is None:
        raise ValueError(f"Unknown C++ IR model {mname!r}")
    if int(getattr(info, "n_modes", 1)) != 1:
        raise ValueError(
            f"CSD analysis requires single-mode models (n_modes == 1), "
            f"but {mname!r} has n_modes={int(info.n_modes)}."
        )

    if params is not None:
        p_arr = np.asarray(params, dtype=np.float64)
        if p_arr.ndim == 1:
            if p_arr.size != int(info.n_parm):
                raise ValueError(
                    f"params length {p_arr.size} != n_parm ({info.n_parm}) for {mname}"
                )
            p_2d = np.broadcast_to(p_arr[None, :], (n_nodes, int(info.n_parm))).copy()
        elif p_arr.ndim == 2:
            if p_arr.shape != (n_nodes, int(info.n_parm)):
                raise ValueError(
                    f"params shape {p_arr.shape} != ({n_nodes}, {info.n_parm}) for {mname}"
                )
            p_2d = np.ascontiguousarray(p_arr, dtype=np.float64).copy()
        else:
            raise ValueError(f"params must be 1D or 2D, got shape {p_arr.shape}")
    elif model is not None:
        p_2d = np.ascontiguousarray(
            pack_model_params(model, n_nodes=n_nodes), dtype=np.float64
        )
    else:
        raise ValueError(
            "When passing `model_name` without a TVB `model` instance, `params` must be supplied."
        )
    return mname, info, p_2d, state_vars


def _noise_svar_mask(
    n_svar: int, n_nodes: int, noise_svars: Optional[Sequence[int]]
) -> np.ndarray:
    mask = np.zeros(n_svar * n_nodes, dtype=np.float64)
    if noise_svars is None:
        mask[:] = 1.0
        return mask
    for s in noise_svars:
        si = int(s)
        if si < 0 or si >= n_svar:
            raise ValueError(f"noise_svars entry {si} out of range [0, {n_svar})")
        mask[si * n_nodes : (si + 1) * n_nodes] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Public analytical_sensor_csd
# ---------------------------------------------------------------------------


def analytical_sensor_csd(
    freqs_hz: np.ndarray,
    *,
    model: Any = None,
    model_name: Optional[str] = None,
    params: Optional[np.ndarray] = None,
    x_star: Optional[np.ndarray] = None,
    x_init: Optional[np.ndarray] = None,
    connectivity: Any = None,
    weights: Optional[np.ndarray] = None,
    tract_lengths: Optional[np.ndarray] = None,
    speed: Optional[float] = None,
    local_coupling: Optional[Any] = None,
    cvar: Optional[Union[int, Sequence[int]]] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    A0: Optional[np.ndarray] = None,
    Ac: Optional[np.ndarray] = None,
    n_nodes: Optional[int] = None,
    n_svar: Optional[int] = None,
    gain: Optional[Any] = None,
    obs_svar: int = 0,
    obs_weights: Optional[
        Union[Mapping[Union[int, str], float], Sequence[float], np.ndarray]
    ] = None,
    obs_scale: float = 1.0,
    noise_cov: Optional[np.ndarray] = None,
    inn_sigma: float = 1.0,
    inn_alpha: float = 0.0,
    noise_svars: Optional[Sequence[int]] = None,
    obs_sigma: float = 0.0,
    obs_alpha: float = 0.0,
    obs_noise_cov: Optional[np.ndarray] = None,
    f0: float = 1.0,
    time_unit: str = "ms",
    state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Compute analytical complex sensor/parcel Cross-Spectral Density :math:`S_{yy}(\\omega)`.

    Evaluates:

    .. math::

        S_{yy}(\\omega) = G_{\\mathrm{full}} \\, R(\\omega)^{-1} Q(\\omega)
        R(\\omega)^{-H} G_{\\mathrm{full}}^\\top + \\Sigma_{\\mathrm{obs}}(\\omega)

    with exact delayed resolvent
    :math:`R(\\omega) = i\\omega I - A_0 - \\sum_{j,k} A_{c,jk} e^{-i\\omega L_{jk} / v}`.

    Parameters
    ----------
    freqs_hz : np.ndarray, shape ``(F,)``
        Frequencies in Hz.
    model : tvb.simulator.models.Model, optional
        Configured TVB neural mass model instance (any C++ IR model).
    model_name : str, optional
        Alternative to ``model`` when supplying ``params`` directly.
    params : np.ndarray, optional
        1D ``(n_parm,)`` or 2D ``(n_nodes, n_parm)`` parameter array.
    x_star : np.ndarray, optional
        Precomputed equilibrium ``(n_svar, n_nodes, 1)``. If omitted, solved via
        damped Newton from ``x_init``.
    connectivity : tvb.datatypes.connectivity.Connectivity, optional
        Optional TVB Connectivity providing ``weights``, ``tract_lengths``, ``speed``.
    weights : np.ndarray, optional
        ``(N, N)`` structural connectivity weights.
    tract_lengths : np.ndarray, optional
        ``(N, N)`` tract lengths in mm (or matching ``speed`` units).
    speed : float, optional
        Conduction speed in mm/ms. ``None`` or ``inf`` disables delays.
    A0, Ac : np.ndarray, optional
        Precomputed intrinsic and zero-delay coupling Jacobians ``(S*N, S*N)`` in
        ``time_unit^-1``. If provided, skips model equilibrium & Jacobian evaluation.
    gain : np.ndarray or ForwardOperator, optional
        Leadfield matrix ``(C, N)`` (defaults to ``I_N``).
    obs_svar : int
        Observed state variable index when ``obs_weights`` is ``None``.
    obs_weights : mapping or sequence, optional
        Linear combination of state variables per node (e.g. ``{1: 1.0, 2: -1.0}``
        for ``JansenRit`` pyramidal PSP ``y1 - y2``).
    obs_scale : float
        Global observation scaling multiplying ``G_full``.
    noise_cov : np.ndarray, optional
        Explicit ``(S*N, S*N)`` process noise covariance (scaled by ``unit_scale``
        for exact consistency with :meth:`LinearizedMoments.analytical_psd`).
        When omitted, uses diagonal colored innovation noise
        :math:`Q(\\omega) = \\operatorname{diag}(\\sigma_{\\mathrm{inn}}^2 (f/f_0)^{-\\alpha_{\\mathrm{inn}}})`.
    inn_sigma, inn_alpha : float
        Innovation noise amplitude and :math:`1/f^\\alpha` spectral exponent.
    noise_svars : sequence of int, optional
        Subset of state variables receiving innovation noise (default: all).
    obs_sigma, obs_alpha : float
        Observation noise amplitude and :math:`1/f^\\alpha` spectral exponent.
    obs_noise_cov : np.ndarray, optional
        Base ``(C, C)`` observation noise covariance :math:`\\Sigma_{\\mathrm{base}}`
        (default ``I_C``).
    f0 : float
        Reference frequency in Hz for :math:`(f/f_0)^{-\\alpha}` scaling.
    time_unit : {"ms", "s"}
        Time unit of Jacobians and delays (default ``"ms"`` for TVB models).
    return_details : bool
        If ``True``, return ``(S_yy, details_dict)`` including ``x_star``, ``A0``, ``Ac``.

    Returns
    -------
    np.ndarray
        Complex Hermitian CSD array of shape ``(F, C, C)`` (dtype ``complex128``).
    """
    with _blas_thread_guard(1):
        return _analytical_sensor_csd_impl(
            freqs_hz,
            model=model,
            model_name=model_name,
            params=params,
            x_star=x_star,
            x_init=x_init,
            connectivity=connectivity,
            weights=weights,
            tract_lengths=tract_lengths,
            speed=speed,
            local_coupling=local_coupling,
            cvar=cvar,
            coupling_a=coupling_a,
            coupling_b=coupling_b,
            coupling_scale=coupling_scale,
            A0=A0,
            Ac=Ac,
            n_nodes=n_nodes,
            n_svar=n_svar,
            gain=gain,
            obs_svar=obs_svar,
            obs_weights=obs_weights,
            obs_scale=obs_scale,
            noise_cov=noise_cov,
            inn_sigma=inn_sigma,
            inn_alpha=inn_alpha,
            noise_svars=noise_svars,
            obs_sigma=obs_sigma,
            obs_alpha=obs_alpha,
            obs_noise_cov=obs_noise_cov,
            f0=f0,
            time_unit=time_unit,
            state_bounds=state_bounds,
            return_details=return_details,
        )


def _analytical_sensor_csd_impl(
    freqs_hz: np.ndarray,
    *,
    model: Any = None,
    model_name: Optional[str] = None,
    params: Optional[np.ndarray] = None,
    x_star: Optional[np.ndarray] = None,
    x_init: Optional[np.ndarray] = None,
    connectivity: Any = None,
    weights: Optional[np.ndarray] = None,
    tract_lengths: Optional[np.ndarray] = None,
    speed: Optional[float] = None,
    local_coupling: Optional[Any] = None,
    cvar: Optional[Union[int, Sequence[int]]] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    A0: Optional[np.ndarray] = None,
    Ac: Optional[np.ndarray] = None,
    n_nodes: Optional[int] = None,
    n_svar: Optional[int] = None,
    gain: Optional[Any] = None,
    obs_svar: int = 0,
    obs_weights: Optional[
        Union[Mapping[Union[int, str], float], Sequence[float], np.ndarray]
    ] = None,
    obs_scale: float = 1.0,
    noise_cov: Optional[np.ndarray] = None,
    inn_sigma: float = 1.0,
    inn_alpha: float = 0.0,
    noise_svars: Optional[Sequence[int]] = None,
    obs_sigma: float = 0.0,
    obs_alpha: float = 0.0,
    obs_noise_cov: Optional[np.ndarray] = None,
    f0: float = 1.0,
    time_unit: str = "ms",
    state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    return_details: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    if time_unit == "ms":
        unit_scale = 1e3
        tau_scale = 1e-3
    elif time_unit == "s":
        unit_scale = 1.0
        tau_scale = 1.0
    else:
        raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty")

    if connectivity is not None:
        if weights is None:
            weights = np.asarray(connectivity.weights, dtype=np.float64)
        if tract_lengths is None and getattr(connectivity, "tract_lengths", None) is not None:
            tract_lengths = np.asarray(connectivity.tract_lengths, dtype=np.float64)
        if speed is None and getattr(connectivity, "speed", None) is not None:
            sp_arr = np.asarray(connectivity.speed, dtype=np.float64).ravel()
            if sp_arr.size > 0 and np.isfinite(sp_arr[0]) and sp_arr[0] > 0.0:
                speed = float(sp_arr[0])

    state_vars: Optional[Tuple[str, ...]] = None
    eq_ok = True
    x_eq = x_star

    if A0 is not None:
        A0_mat = np.ascontiguousarray(A0, dtype=np.float64)
        if A0_mat.ndim != 2 or A0_mat.shape[0] != A0_mat.shape[1]:
            raise ValueError(f"A0 must be square 2D, got {A0_mat.shape}")
        dim = A0_mat.shape[0]
        if Ac is not None:
            Ac_mat = np.ascontiguousarray(Ac, dtype=np.float64)
            if Ac_mat.shape != (dim, dim):
                raise ValueError(f"Ac shape {Ac_mat.shape} != A0 shape {(dim, dim)}")
        else:
            Ac_mat = np.zeros((dim, dim), dtype=np.float64)
        if n_nodes is None:
            if weights is not None:
                N = int(np.asarray(weights).shape[0])
            elif gain is not None:
                N = int(_extract_gain_matrix(gain, np.asarray(gain.gain if hasattr(gain, "gain") and not isinstance(gain, np.ndarray) else gain).shape[1]).shape[1])
            elif n_svar is not None:
                N = dim // int(n_svar)
            else:
                N = dim
        else:
            N = int(n_nodes)
        if N <= 0 or dim % N != 0:
            raise ValueError(f"Invalid n_nodes={N} for Jacobian dim={dim}")
        S = dim // N
        if n_svar is not None and int(n_svar) != S:
            raise ValueError(f"n_svar={n_svar} inconsistent with dim={dim}, n_nodes={N}")
    else:
        if weights is None:
            if n_nodes is None:
                raise ValueError("Provide `connectivity`, `weights`, or `n_nodes`.")
            N = int(n_nodes)
            w_mat = np.zeros((N, N), dtype=np.float64)
        else:
            w_mat = np.ascontiguousarray(weights, dtype=np.float64)
            if w_mat.ndim != 2 or w_mat.shape[0] != w_mat.shape[1]:
                raise ValueError(f"weights must be square 2D, got {w_mat.shape}")
            N = int(w_mat.shape[0])
        lc_mat = _dense_square(local_coupling, N, "local_coupling")

        mname, info, p_2d, state_vars = _resolve_model_and_params(
            model, model_name, params, N
        )
        S = int(info.n_svar)
        dim = S * N
        cvar_tuple = _resolve_cvar_list(cvar, model, info)
        if x_eq is None:
            x0 = (
                np.ascontiguousarray(x_init, dtype=np.float64)
                if x_init is not None
                else _default_x_init(mname, S, N)
            )
            x_eq, eq_ok = _find_fixed_point_vec(
                mname,
                info,
                x0,
                p_2d,
                w_mat,
                cvar_tuple,
                local_coupling=lc_mat,
                coupling_a=coupling_a,
                coupling_b=coupling_b,
                coupling_scale=coupling_scale,
                state_bounds=state_bounds,
            )
        else:
            x_eq = np.ascontiguousarray(x_eq, dtype=np.float64)
        c_arr, lc_arr = _make_coupling_arrays(
            x_eq,
            w_mat,
            cvar_tuple,
            max(1, int(info.n_cvar)),
            coupling_a,
            coupling_b,
            coupling_scale,
            lc_mat,
            int(info.n_lc_channels),
        )
        res = _ir.eval_model_jacobian(
            mname, x_eq, c_arr, p_2d, lc=lc_arr, wrt="all", dtype="float64"
        )
        Jx = np.asarray(res["J_x"], dtype=np.float64)
        Jc = np.asarray(res["J_c"], dtype=np.float64)
        Jlc = (
            np.asarray(res["J_lc"], dtype=np.float64)
            if "J_lc" in res and lc_mat is not None
            else None
        )
        A0_mat, Ac_mat = _assemble_jacobians_vec(
            Jx,
            Jc,
            w_mat,
            cvar_tuple,
            coupling_a,
            coupling_scale,
            Jlc=Jlc,
            local_coupling=lc_mat,
        )

    gain_cn = _extract_gain_matrix(gain, N)
    C = int(gain_cn.shape[0])
    obs_w = _resolve_obs_weights(
        S, obs_svar=obs_svar, obs_weights=obs_weights, state_variables=state_vars
    )
    G_full = float(obs_scale) * _build_full_observation_matrix(gain_cn, obs_w)

    L_mat = _dense_square(tract_lengths, N, "tract_lengths")
    has_delays = (
        L_mat is not None
        and speed is not None
        and np.isfinite(float(speed))
        and float(speed) > 0.0
        and bool(np.any(L_mat != 0.0))
    )
    tau_sec = (L_mat / float(speed)) * tau_scale if has_delays else None

    A0_s = A0_mat * unit_scale
    Ac_s = Ac_mat * unit_scale
    Ac_4d = Ac_s.reshape(S, N, S, N) if has_delays else None

    use_explicit_Q = noise_cov is not None
    if use_explicit_Q:
        Q_base = np.ascontiguousarray(noise_cov, dtype=np.complex128) * unit_scale
        if Q_base.shape != (dim, dim):
            raise ValueError(f"noise_cov shape {Q_base.shape} != ({dim}, {dim})")
        q_mask = None
    else:
        Q_base = None
        q_mask = _noise_svar_mask(S, N, noise_svars)

    if obs_noise_cov is not None:
        Sigma_base = _dense_square(obs_noise_cov, C, "obs_noise_cov")
        assert Sigma_base is not None
        Sigma_base = 0.5 * (Sigma_base + Sigma_base.T)
    else:
        Sigma_base = np.eye(C, dtype=np.float64)

    f_ratio = np.maximum(freqs, 1e-6) / float(f0)
    inn_scale_f = (
        np.ones_like(f_ratio) if inn_alpha == 0.0 else np.power(f_ratio, -float(inn_alpha))
    )
    obs_scale_f = (
        np.ones_like(f_ratio) if obs_alpha == 0.0 else np.power(f_ratio, -float(obs_alpha))
    )

    eye_d = np.eye(dim, dtype=np.complex128)
    G_T = np.ascontiguousarray(G_full.T, dtype=np.complex128)
    S_yy = np.empty((freqs.size, C, C), dtype=np.complex128)

    for fi, f in enumerate(freqs):
        w = 2.0 * math.pi * float(f)
        if has_delays and Ac_4d is not None and tau_sec is not None:
            E = np.exp((-1j * w) * tau_sec)
            Aw = A0_s + (Ac_4d * E[None, :, None, :]).reshape(dim, dim)
        else:
            Aw = A0_s + Ac_s
        R = (1j * w) * eye_d - Aw
        lu, piv = sp_linalg.lu_factor(R, check_finite=False)
        H = sp_linalg.lu_solve((lu, piv), G_T, trans=1, check_finite=False).T  # (C, D)
        if use_explicit_Q and Q_base is not None:
            Q_f = Q_base * float(inn_scale_f[fi])
            S_sig = H @ Q_f @ H.conj().T
        else:
            assert q_mask is not None
            q_diag = (float(inn_sigma) ** 2 * float(inn_scale_f[fi])) * q_mask
            S_sig = (H * q_diag[None, :]) @ H.conj().T
        if obs_sigma != 0.0:
            v_f = (float(obs_sigma) ** 2) * float(obs_scale_f[fi])
            S_tot = S_sig + v_f * Sigma_base
        else:
            S_tot = S_sig
        S_yy[fi] = 0.5 * (S_tot + S_tot.conj().T)

    if return_details:
        return S_yy, {
            "x_star": x_eq,
            "eq_converged": eq_ok,
            "A0": A0_mat,
            "Ac": Ac_mat,
            "G_full": G_full,
        }
    return S_yy


# ---------------------------------------------------------------------------
# CSDFitProblem: differentiable whole-brain DCM-CSD fitting
# ---------------------------------------------------------------------------


@dataclass
class _CSDSlot:
    spec: FitParameter
    kind: str
    # Kinds:
    #   model_param | coupling_a | coupling_b | cv | weights | latent_z |
    #   noise_inn_sigma | noise_inn_alpha | noise_obs_sigma | noise_obs_alpha |
    #   obs_scale | horseshoe_aux
    param_idx: int = -1
    node_idx: int = -1  # -1 uniform, -2 per-node all, >=0 single node
    shape: Tuple[int, ...] = ()
    z_start: int = 0
    z_stop: int = 0
    bijector: Bijector = field(default_factory=Identity)
    base_values: Optional[np.ndarray] = None


class _CSDLayoutView:
    """Lightweight layout view exposing ``slot_by_path`` for ``AdamWOptimizer``."""

    def __init__(self, slots: List[_CSDSlot]):
        self.slots = slots
        self.slot_by_path: Dict[str, _CSDSlot] = {sl.spec.path: sl for sl in slots}

    def find_slot(self, key: str) -> Optional[_CSDSlot]:
        k = str(key)
        if k in self.slot_by_path and self.slot_by_path[k].kind != "horseshoe_aux":
            return self.slot_by_path[k]
        if k in ("cv", "conduction_speed"):
            for sl in self.slots:
                if sl.kind == "cv":
                    return sl
        if k in ("coupling.a", "coupling_a"):
            for sl in self.slots:
                if sl.kind == "coupling_a":
                    return sl
        if k in ("coupling.b", "coupling_b"):
            for sl in self.slots:
                if sl.kind == "coupling_b":
                    return sl
        return None


class CSDFitProblem:
    """Differentiable whole-brain DCM-CSD fitting problem for arbitrary TVB models.

    Directly compatible with :class:`~tvb.simulator.fit.optimizers.ScipyOptimizer`
    (``"L-BFGS-B"``, ``"BFGS"``) and
    :class:`~tvb.simulator.fit.optimizers.AdamWOptimizer`.
    """

    def __init__(
        self,
        model: Any = None,
        *,
        model_name: Optional[str] = None,
        base_params: Optional[np.ndarray] = None,
        connectivity: Any = None,
        weights: Optional[np.ndarray] = None,
        tract_lengths: Optional[np.ndarray] = None,
        speed: Optional[float] = None,
        local_coupling: Optional[Any] = None,
        freqs_hz: np.ndarray,
        target_csd: np.ndarray,
        params: Sequence[FitParameter],
        priors: Sequence[BasePrior] = (),
        gain: Optional[Any] = None,
        obs_svar: int = 0,
        obs_weights: Optional[
            Union[Mapping[Union[int, str], float], Sequence[float], np.ndarray]
        ] = None,
        obs_scale: float = 1.0,
        cvar: Optional[Union[int, Sequence[int]]] = None,
        coupling_a: float = 1.0,
        coupling_b: float = 0.0,
        coupling_scale: float = 1.0,
        latent_connectome: Optional[Any] = None,
        parc: Optional[str] = None,
        latent_weight_scale: float = 1.0,
        inn_sigma: float = 1.0,
        inn_alpha: float = 0.0,
        noise_svars: Optional[Sequence[int]] = None,
        obs_sigma: float = 0.0,
        obs_alpha: float = 0.0,
        obs_noise_cov: Optional[np.ndarray] = None,
        f0: float = 1.0,
        loss: Optional[str] = None,
        n_eff: float = 1.0,
        whittle_ridge: float = 0.0,
        eps: float = 1e-12,
        x_init: Optional[np.ndarray] = None,
        state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
        newton_tol: float = 1e-13,
        newton_max_iter: int = 60,
        newton_damping: float = 1e-11,
        stability_eps: float = 1e-5,
        time_unit: str = "ms",
        fd_eps: float = 1e-6,
        warm_start: bool = True,
    ) -> None:
        if not params:
            raise ValueError("CSDFitProblem requires at least one FitParameter.")

        if time_unit == "ms":
            self.unit_scale = 1e3
            self.tau_scale = 1e-3
        elif time_unit == "s":
            self.unit_scale = 1.0
            self.tau_scale = 1.0
        else:
            raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")
        self.time_unit = time_unit

        self.latent_connectome = latent_connectome
        self.parc = parc
        self.latent_weight_scale = float(latent_weight_scale)

        if connectivity is not None:
            if weights is None:
                weights = np.asarray(connectivity.weights, dtype=np.float64)
            if tract_lengths is None and getattr(connectivity, "tract_lengths", None) is not None:
                tract_lengths = np.asarray(connectivity.tract_lengths, dtype=np.float64)
            if speed is None and getattr(connectivity, "speed", None) is not None:
                sp_arr = np.asarray(connectivity.speed, dtype=np.float64).ravel()
                if sp_arr.size > 0 and np.isfinite(sp_arr[0]) and sp_arr[0] > 0.0:
                    speed = float(sp_arr[0])

        if weights is None and latent_connectome is not None:
            if parc is None:
                raise ValueError("`parc` must be specified when using `latent_connectome`.")
            weights = self.latent_weight_scale * np.asarray(
                latent_connectome.mean_weights(parc), dtype=np.float64
            )
            if tract_lengths is None and getattr(latent_connectome, "has_lengths", False):
                tract_lengths = np.asarray(
                    latent_connectome.mean_lengths(parc), dtype=np.float64
                )

        if weights is None:
            raise ValueError(
                "Must supply `connectivity`, `weights`, or `latent_connectome` + `parc`."
            )
        self.base_weights = np.ascontiguousarray(weights, dtype=np.float64)
        if self.base_weights.ndim != 2 or self.base_weights.shape[0] != self.base_weights.shape[1]:
            raise ValueError(f"weights must be square 2D, got {self.base_weights.shape}")
        self.n_nodes = int(self.base_weights.shape[0])

        self.tract_lengths = _dense_square(tract_lengths, self.n_nodes, "tract_lengths")
        self.local_coupling = _dense_square(local_coupling, self.n_nodes, "local_coupling")
        self.base_speed: Optional[float] = (
            float(speed)
            if (speed is not None and np.isfinite(float(speed)) and float(speed) > 0.0)
            else None
        )

        self.model = model
        self.model_name, self.model_info, self.base_params_2d, self.state_variables = (
            _resolve_model_and_params(model, model_name, base_params, self.n_nodes)
        )
        self.n_svar = int(self.model_info.n_svar)
        self.n_cvar = max(1, int(self.model_info.n_cvar))
        self.n_lc = int(self.model_info.n_lc_channels)
        self.dim_state = self.n_svar * self.n_nodes
        self.cvar = _resolve_cvar_list(cvar, model, self.model_info)

        self.base_coupling_a = float(coupling_a)
        self.base_coupling_b = float(coupling_b)
        self.coupling_scale = float(coupling_scale)

        self.gain = _extract_gain_matrix(gain, self.n_nodes)
        self.n_channels = int(self.gain.shape[0])
        self.obs_weights = _resolve_obs_weights(
            self.n_svar,
            obs_svar=obs_svar,
            obs_weights=obs_weights,
            state_variables=self.state_variables,
        )
        self.G_base = _build_full_observation_matrix(self.gain, self.obs_weights)
        self.base_obs_scale = float(obs_scale)

        self.base_inn_sigma = float(inn_sigma)
        self.base_inn_alpha = float(inn_alpha)
        self.base_obs_sigma = float(obs_sigma)
        self.base_obs_alpha = float(obs_alpha)
        self.q_mask = _noise_svar_mask(self.n_svar, self.n_nodes, noise_svars)
        if obs_noise_cov is not None:
            obs_cov_mat = _dense_square(obs_noise_cov, self.n_channels, "obs_noise_cov")
            assert obs_cov_mat is not None
            self.obs_noise_cov = 0.5 * (obs_cov_mat + obs_cov_mat.T)
        else:
            self.obs_noise_cov = np.eye(self.n_channels, dtype=np.float64)
        self.f0 = float(f0)

        self.freqs_hz = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
        if self.freqs_hz.size == 0:
            raise ValueError("freqs_hz must be non-empty.")
        self.n_freqs = int(self.freqs_hz.size)
        self._f_ratio = np.maximum(self.freqs_hz, 1e-6) / self.f0
        self._log_f_ratio = np.log(self._f_ratio)

        tgt = np.asarray(target_csd)
        if tgt.ndim == 2:
            if tgt.shape != (self.n_freqs, self.n_channels):
                raise ValueError(
                    f"2D target_csd (auto-PSD) expected shape ({self.n_freqs}, {self.n_channels}), "
                    f"got {tgt.shape}"
                )
            self.target_is_psd = True
            self.target_psd = np.ascontiguousarray(np.real(tgt), dtype=np.float64)
            self.target_csd = None
            eff_loss = "log_psd_mse" if loss is None else str(loss)
            if eff_loss != "log_psd_mse":
                raise ValueError(
                    f"2D target_csd (auto-PSD) requires loss='log_psd_mse', got {eff_loss!r}"
                )
        elif tgt.ndim == 3:
            if tgt.shape != (self.n_freqs, self.n_channels, self.n_channels):
                raise ValueError(
                    f"3D target_csd expected shape ({self.n_freqs}, {self.n_channels}, {self.n_channels}), "
                    f"got {tgt.shape}"
                )
            self.target_is_psd = False
            tgt_c = np.ascontiguousarray(tgt, dtype=np.complex128)
            self.target_csd = 0.5 * (tgt_c + np.conj(np.swapaxes(tgt_c, -1, -2)))
            self.target_psd = csd_to_psd(self.target_csd)
            eff_loss = "log_csd_mse" if loss is None else str(loss)
        else:
            raise ValueError(
                f"target_csd must be 2D (F, C) or 3D (F, C, C), got shape {tgt.shape}"
            )

        if eff_loss not in ("csd_mse", "log_csd_mse", "log_psd_mse", "whittle_nll"):
            raise ValueError(
                f"Unsupported loss {eff_loss!r}; expected one of "
                "'csd_mse', 'log_csd_mse', 'log_psd_mse', 'whittle_nll'."
            )
        self.loss_kind = eff_loss
        self.n_eff = float(n_eff)
        self.whittle_ridge = float(whittle_ridge)
        self.eps = float(eps)

        # Precompute target normalization scale for log_csd_mse
        self._log_tgt_psd = np.log(np.maximum(self.target_psd, 0.0) + self.eps)
        if not self.target_is_psd:
            p_pos = np.maximum(self.target_psd, 0.0) + self.eps
            self._offdiag_scale2 = p_pos[:, :, None] * p_pos[:, None, :]

        # Sparse nonzero edge mask for 'weights' parameter
        nz_r, nz_c = np.nonzero(self.base_weights != 0.0)
        if nz_r.size == 0:
            nz_r, nz_c = np.nonzero(~np.eye(self.n_nodes, dtype=bool))
        self._weight_nz = (nz_r, nz_c)
        self._n_weight_edges = int(nz_r.size)

        # Equilibrium / numerical controls
        self.x_init = (
            np.ascontiguousarray(x_init, dtype=np.float64).copy()
            if x_init is not None
            else _default_x_init(self.model_name, self.n_svar, self.n_nodes)
        )
        if self.x_init.shape != (self.n_svar, self.n_nodes, 1):
            raise ValueError(
                f"x_init must have shape ({self.n_svar}, {self.n_nodes}, 1), got {self.x_init.shape}"
            )
        self.state_bounds = state_bounds
        self.newton_tol = float(newton_tol)
        self.newton_max_iter = int(newton_max_iter)
        self.newton_damping = float(newton_damping)
        self.stability_eps = float(stability_eps)
        self.fd_eps = float(fd_eps)
        self.warm_start = bool(warm_start)
        self._last_x_star: Optional[np.ndarray] = None

        # Resolve slots & priors
        self.priors = coerce_fit_priors(priors)
        self._slots: List[_CSDSlot] = []
        self._build_slots(params)
        self.layout = _CSDLayoutView(self._slots)
        self._frozen_indices: Set[int] = set()

    def _build_slots(self, fit_params: Sequence[FitParameter]) -> None:
        parm_names = list(self.model_info.parm_names)
        seen_paths: Set[str] = set()
        seen_keys: Dict[Tuple[Any, ...], str] = {}
        has_latent = False
        weights_slot: Optional[_CSDSlot] = None
        cursor = 0

        for fp in fit_params:
            path = str(fp.path)
            if path in seen_paths:
                raise ValueError(f"Duplicate FitParameter path {path!r}")
            seen_paths.add(path)

            slot = self._resolve_single_slot(fp, path, parm_names)
            if slot.kind == "latent_z":
                has_latent = True
            if slot.kind == "weights":
                weights_slot = slot

            if slot.kind == "model_param":
                key = ("model_param", slot.param_idx, slot.node_idx)
                # Also guard uniform vs per-node overlap
                for ek, ep in seen_keys.items():
                    if ek[0] == "model_param" and ek[1] == slot.param_idx:
                        if slot.node_idx in (-1, -2) or ek[2] in (-1, -2) or ek[2] == slot.node_idx:
                            raise ValueError(
                                f"Overlapping FitParameter {path!r} collides with {ep!r}"
                            )
                seen_keys[key] = path
            else:
                key = (slot.kind,)
                if key in seen_keys:
                    raise ValueError(
                        f"Overlapping FitParameter {path!r} collides with {seen_keys[key]!r}"
                    )
                seen_keys[key] = path

            d = int(np.prod(slot.shape)) if slot.shape else 1
            slot.z_start = cursor
            slot.z_stop = cursor + d
            cursor += d
            slot.bijector = fp.resolve_bijector()
            self._slots.append(slot)

        if has_latent and weights_slot is not None and weights_slot.spec.weight_mode == "direct":
            raise ValueError(
                "Cannot combine 'latent_z' with 'weights' in weight_mode='direct'; "
                "use weight_mode='additive' or 'multiplicative'."
            )

        # Attach joint RegularizedHorseshoePrior auxiliary slots
        slot_view = _CSDLayoutView(self._slots)
        for pr_obj in self.priors:
            tgt_slot = slot_view.find_slot(pr_obj.param)
            if tgt_slot is None:
                raise ValueError(
                    f"Prior parameter {pr_obj.param!r} not found in CSDFitProblem params."
                )
            if getattr(pr_obj, "mode", None) == "joint" and hasattr(pr_obj, "aux_dim"):
                t_dim = tgt_slot.z_stop - tgt_slot.z_start
                a_dim = int(pr_obj.aux_dim(t_dim))
                aux_path = f"__hs_aux__.{tgt_slot.spec.path}"
                aux_slot = _CSDSlot(
                    spec=FitParameter(path=aux_path),
                    kind="horseshoe_aux",
                    shape=(a_dim,),
                    z_start=cursor,
                    z_stop=cursor + a_dim,
                    bijector=Identity(),
                    base_values=pr_obj.init_aux(t_dim),
                )
                cursor += a_dim
                self._slots.append(aux_slot)

        self._dim = cursor

    def _resolve_single_slot(
        self, fp: FitParameter, path: str, parm_names: List[str]
    ) -> _CSDSlot:
        if path in ("coupling.a", "coupling_a"):
            return _CSDSlot(
                spec=fp,
                kind="coupling_a",
                shape=(1,),
                base_values=np.array([self.base_coupling_a], dtype=np.float64),
            )
        if path in ("coupling.b", "coupling_b"):
            return _CSDSlot(
                spec=fp,
                kind="coupling_b",
                shape=(1,),
                base_values=np.array([self.base_coupling_b], dtype=np.float64),
            )
        if path in ("cv", "conduction_speed"):
            if self.tract_lengths is None or not bool(np.any(self.tract_lengths != 0.0)):
                raise ValueError(
                    f"Cannot fit {path!r}: non-zero tract_lengths are required."
                )
            cv0 = self.base_speed if self.base_speed is not None else 4.0
            return _CSDSlot(
                spec=fp,
                kind="cv",
                shape=(1,),
                base_values=np.array([cv0], dtype=np.float64),
            )
        if path == "weights":
            if fp.weight_mode not in ("additive", "multiplicative", "direct"):
                raise ValueError(f"Invalid weight_mode {fp.weight_mode!r}")
            w0_nz = self.base_weights[self._weight_nz].copy()
            return _CSDSlot(
                spec=fp,
                kind="weights",
                shape=(self._n_weight_edges,),
                base_values=w0_nz,
            )
        if path == "latent_z":
            if self.latent_connectome is None or self.parc is None:
                raise ValueError(
                    "Fitting 'latent_z' requires `latent_connectome` and `parc`."
                )
            n_lat_regions = int(self.latent_connectome.n_regions(self.parc))
            if n_lat_regions != self.n_nodes:
                raise ValueError(
                    f"latent_connectome parcellation {self.parc!r} has {n_lat_regions} regions, "
                    f"but CSDFitProblem has n_nodes={self.n_nodes}."
                )
            k = int(self.latent_connectome.nlat)
            return _CSDSlot(
                spec=fp,
                kind="latent_z",
                shape=(k,),
                base_values=np.zeros(k, dtype=np.float64),
            )
        if path == "noise.inn_sigma":
            return _CSDSlot(
                spec=fp,
                kind="noise_inn_sigma",
                shape=(1,),
                base_values=np.array([self.base_inn_sigma], dtype=np.float64),
            )
        if path == "noise.inn_alpha":
            return _CSDSlot(
                spec=fp,
                kind="noise_inn_alpha",
                shape=(1,),
                base_values=np.array([self.base_inn_alpha], dtype=np.float64),
            )
        if path == "noise.obs_sigma":
            return _CSDSlot(
                spec=fp,
                kind="noise_obs_sigma",
                shape=(1,),
                base_values=np.array([self.base_obs_sigma], dtype=np.float64),
            )
        if path == "noise.obs_alpha":
            return _CSDSlot(
                spec=fp,
                kind="noise_obs_alpha",
                shape=(1,),
                base_values=np.array([self.base_obs_alpha], dtype=np.float64),
            )
        if path == "obs.scale":
            return _CSDSlot(
                spec=fp,
                kind="obs_scale",
                shape=(1,),
                base_values=np.array([self.base_obs_scale], dtype=np.float64),
            )

        # Model parameter: "model.<param>", "model.<param>[:]", "model.<param>[j]", or "<param>"
        m = re.match(r"^(?:model\.)?([A-Za-z_][A-Za-z_0-9]*)(?:\[(\d+|:)\])?$", path)
        if m:
            pname, idx_str = m.group(1), m.group(2)
            if pname in parm_names:
                if _ir.is_discrete_param(self.model_info.id, pname):
                    raise ValueError(
                        f"Parameter {pname!r} on {self.model_name!r} is discrete and non-differentiable."
                    )
                pidx = parm_names.index(pname)
                col = self.base_params_2d[:, pidx].copy()
                if idx_str == ":" or (idx_str is None and fp.per_node):
                    return _CSDSlot(
                        spec=fp,
                        kind="model_param",
                        param_idx=pidx,
                        node_idx=-2,
                        shape=(self.n_nodes,),
                        base_values=col,
                    )
                if idx_str is None:
                    return _CSDSlot(
                        spec=fp,
                        kind="model_param",
                        param_idx=pidx,
                        node_idx=-1,
                        shape=(1,),
                        base_values=np.array([float(col[0])], dtype=np.float64),
                    )
                nidx = int(idx_str)
                if nidx < 0 or nidx >= self.n_nodes:
                    raise ValueError(f"Node index {nidx} out of range [0, {self.n_nodes})")
                return _CSDSlot(
                    spec=fp,
                    kind="model_param",
                    param_idx=pidx,
                    node_idx=nidx,
                    shape=(1,),
                    base_values=np.array([float(col[nidx])], dtype=np.float64),
                )

        raise ValueError(
            f"Unsupported CSDFitProblem parameter path {path!r}. "
            f"Call available_params() to inspect valid paths."
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def frozen_indices(self) -> List[int]:
        return sorted(self._frozen_indices)

    def freeze(self, paths: Sequence[str]) -> List[int]:
        for p in paths:
            sl = self.layout.find_slot(p)
            if sl is None:
                raise ValueError(f"Unknown parameter path {p!r}")
            self._frozen_indices.update(range(sl.z_start, sl.z_stop))
        return self.frozen_indices

    def unfreeze(self, paths: Optional[Sequence[str]] = None) -> List[int]:
        if paths is None:
            self._frozen_indices.clear()
        else:
            for p in paths:
                sl = self.layout.find_slot(p)
                if sl is None:
                    raise ValueError(f"Unknown parameter path {p!r}")
                for idx in range(sl.z_start, sl.z_stop):
                    self._frozen_indices.discard(idx)
        return self.frozen_indices

    def bounds_z(self) -> List[Tuple[Optional[float], Optional[float]]]:
        """Return unconstrained ``z`` bounds (constraints are handled via bijectors)."""
        return [(None, None) for _ in range(self.dim)]

    def available_params(self) -> List[str]:
        """List all supported parameter paths for this CSD fitting problem."""
        out: List[str] = []
        for pname in self.model_info.parm_names:
            if not _ir.is_discrete_param(self.model_info.id, pname):
                out.append(f"model.{pname}")
        out.extend(["coupling.a", "coupling.b"])
        if self.tract_lengths is not None and bool(np.any(self.tract_lengths != 0.0)):
            out.extend(["cv", "conduction_speed"])
        out.append("weights")
        if self.latent_connectome is not None and self.parc is not None:
            out.append("latent_z")
        out.extend(
            [
                "noise.inn_sigma",
                "noise.inn_alpha",
                "noise.obs_sigma",
                "noise.obs_alpha",
                "obs.scale",
            ]
        )
        return out

    def initial_z(self) -> np.ndarray:
        z = np.zeros(self.dim, dtype=np.float64)
        for sl in self._slots:
            d = sl.z_stop - sl.z_start
            has_explicit = False
            if sl.kind == "horseshoe_aux":
                init_theta = np.asarray(sl.base_values, dtype=np.float64).ravel()
            elif sl.spec.initial is not None:
                has_explicit = True
                arr = np.asarray(sl.spec.initial, dtype=np.float64)
                if sl.kind == "weights" and arr.shape == (self.n_nodes, self.n_nodes):
                    init_theta = arr[self._weight_nz].copy()
                else:
                    flat = arr.ravel()
                    if flat.size == 1 and d > 1:
                        init_theta = np.full(d, float(flat[0]), dtype=np.float64)
                    elif flat.size == d:
                        init_theta = flat.copy()
                    else:
                        raise ValueError(
                            f"Initial size {flat.size} != dim {d} for {sl.spec.path!r}"
                        )
            elif sl.kind == "weights" and sl.spec.weight_mode in ("additive", "multiplicative"):
                init_theta = np.zeros(d, dtype=np.float64)
            else:
                init_theta = np.asarray(sl.base_values, dtype=np.float64).ravel().copy()

            init_theta = _coerce_theta_with_bijector(
                sl.spec.path, sl.bijector, init_theta, has_explicit=has_explicit
            )
            z[sl.z_start : sl.z_stop] = sl.bijector.inverse(init_theta)
        return z

    def unpack(self, z: np.ndarray) -> Dict[str, Any]:
        """Map unconstrained vector ``z`` to physical model, coupling, and noise values."""
        z_arr = np.ascontiguousarray(z, dtype=np.float64).ravel()
        if z_arr.size != self.dim:
            raise ValueError(f"Expected z of length {self.dim}, got {z_arr.size}")

        theta = np.empty(self.dim, dtype=np.float64)
        jac_list: List[np.ndarray] = []
        params_map: Dict[str, np.ndarray] = {}

        params_2d = self.base_params_2d.copy()
        coupling_a = self.base_coupling_a
        coupling_b = self.base_coupling_b
        cv = self.base_speed
        inn_sigma = self.base_inn_sigma
        inn_alpha = self.base_inn_alpha
        obs_sigma = self.base_obs_sigma
        obs_alpha = self.base_obs_alpha
        obs_scale = self.base_obs_scale
        latent_xi: Optional[np.ndarray] = None
        weights_slot: Optional[_CSDSlot] = None
        weights_theta: Optional[np.ndarray] = None

        for sl in self._slots:
            z_sl = z_arr[sl.z_start : sl.z_stop]
            th_sl, jac_sl = sl.bijector.forward_and_jac(z_sl)
            th_flat = np.asarray(th_sl, dtype=np.float64).ravel()
            theta[sl.z_start : sl.z_stop] = th_flat
            jac_list.append(np.asarray(jac_sl, dtype=np.float64))
            if sl.kind != "horseshoe_aux":
                params_map[sl.spec.path] = th_flat.reshape(sl.shape).copy()

            if sl.kind == "model_param":
                if sl.node_idx == -1:
                    params_2d[:, sl.param_idx] = float(th_flat[0])
                elif sl.node_idx == -2:
                    params_2d[:, sl.param_idx] = th_flat
                else:
                    params_2d[sl.node_idx, sl.param_idx] = float(th_flat[0])
            elif sl.kind == "coupling_a":
                coupling_a = float(th_flat[0])
            elif sl.kind == "coupling_b":
                coupling_b = float(th_flat[0])
            elif sl.kind == "cv":
                cv = float(th_flat[0])
            elif sl.kind == "latent_z":
                latent_xi = th_flat.copy()
            elif sl.kind == "weights":
                weights_slot = sl
                weights_theta = th_flat.copy()
            elif sl.kind == "noise_inn_sigma":
                inn_sigma = float(th_flat[0])
            elif sl.kind == "noise_inn_alpha":
                inn_alpha = float(th_flat[0])
            elif sl.kind == "noise_obs_sigma":
                obs_sigma = float(th_flat[0])
            elif sl.kind == "noise_obs_alpha":
                obs_alpha = float(th_flat[0])
            elif sl.kind == "obs_scale":
                obs_scale = float(th_flat[0])

        # Assemble effective connectivity weights W
        if latent_xi is not None:
            z_lat = self.latent_connectome.whitened_to_latent(latent_xi)
            W_base = self.latent_weight_scale * np.asarray(
                self.latent_connectome.decode_weights(z_lat, self.parc),
                dtype=np.float64,
            )
        else:
            W_base = self.base_weights.copy()

        W = W_base.copy()
        if weights_slot is not None and weights_theta is not None:
            mode = weights_slot.spec.weight_mode
            nz = self._weight_nz
            if mode == "additive":
                W[nz] = W_base[nz] + weights_theta
            elif mode == "multiplicative":
                W[nz] = W_base[nz] * np.exp(np.clip(weights_theta, -40.0, 40.0))
            elif mode == "direct":
                W[nz] = weights_theta

        return {
            "theta": theta,
            "params": params_map,
            "model_params_2d": params_2d,
            "coupling_a": coupling_a,
            "coupling_b": coupling_b,
            "cv": cv,
            "weights": W,
            "weights_base": W_base,
            "latent_xi": latent_xi,
            "inn_sigma": inn_sigma,
            "inn_alpha": inn_alpha,
            "obs_sigma": obs_sigma,
            "obs_alpha": obs_alpha,
            "obs_scale": obs_scale,
            "jac_list": jac_list,
        }

    def params_dict(self, z: np.ndarray) -> Dict[str, np.ndarray]:
        return self.unpack(z)["params"]

    def _pullback_theta_grad(
        self, grad_theta: np.ndarray, unpacked: Dict[str, Any]
    ) -> np.ndarray:
        grad_z = np.zeros(self.dim, dtype=np.float64)
        theta = unpacked["theta"]
        jac_list = unpacked["jac_list"]
        for sl, jac_sl in zip(self._slots, jac_list):
            g_th = grad_theta[sl.z_start : sl.z_stop]
            if sl.bijector.has_matrix_vjp:
                grad_z[sl.z_start : sl.z_stop] = sl.bijector.vjp(
                    theta[sl.z_start : sl.z_stop], g_th
                )
            else:
                grad_z[sl.z_start : sl.z_stop] = g_th * jac_sl.ravel()
        return grad_z

    def _eval_priors(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        prior_loss = 0.0
        grad_theta = np.zeros(self.dim, dtype=np.float64)
        for pr in self.priors:
            sl = self.layout.find_slot(pr.param)
            if sl is None:
                raise ValueError(f"Prior parameter {pr.param!r} not in CSDFitProblem")
            theta_sl = theta[sl.z_start : sl.z_stop].reshape(sl.shape)
            aux = None
            aux_slot = None
            aux_key = f"__hs_aux__.{sl.spec.path}"
            if aux_key in self.layout.slot_by_path:
                aux_slot = self.layout.slot_by_path[aux_key]
                aux = theta[aux_slot.z_start : aux_slot.z_stop]
            nll, g_th, g_aux = pr.nll_and_grad(theta_sl, aux)
            prior_loss += float(nll)
            grad_theta[sl.z_start : sl.z_stop] += np.asarray(
                g_th, dtype=np.float64
            ).ravel()
            if aux_slot is not None and g_aux is not None:
                grad_theta[aux_slot.z_start : aux_slot.z_stop] += np.asarray(
                    g_aux, dtype=np.float64
                ).ravel()
        return prior_loss, grad_theta

    def reset_warm_start(self) -> None:
        """Clear the cached equilibrium warm-start state."""
        self._last_x_star = None

    def _solve_equilibrium(
        self, unpacked: Dict[str, Any]
    ) -> Tuple[np.ndarray, bool]:
        """Warm-started damped Newton solver falling back to ``self.x_init``."""
        p_2d = unpacked["model_params_2d"]
        W = unpacked["weights"]
        ca = unpacked["coupling_a"]
        cb = unpacked["coupling_b"]

        if self.warm_start and self._last_x_star is not None:
            xs, ok = _find_fixed_point_vec(
                self.model_name,
                self.model_info,
                self._last_x_star,
                p_2d,
                W,
                self.cvar,
                local_coupling=self.local_coupling,
                coupling_a=ca,
                coupling_b=cb,
                coupling_scale=self.coupling_scale,
                state_bounds=self.state_bounds,
                tol=self.newton_tol,
                max_iter=self.newton_max_iter,
                damping=self.newton_damping,
            )
            if ok:
                return xs, True

        return _find_fixed_point_vec(
            self.model_name,
            self.model_info,
            self.x_init,
            p_2d,
            W,
            self.cvar,
            local_coupling=self.local_coupling,
            coupling_a=ca,
            coupling_b=cb,
            coupling_scale=self.coupling_scale,
            state_bounds=self.state_bounds,
            tol=self.newton_tol,
            max_iter=self.newton_max_iter,
            damping=self.newton_damping,
        )

    def _loss_and_Sbar(
        self, S_yy: np.ndarray, *, compute_grad: bool
    ) -> Tuple[float, Optional[np.ndarray], bool]:
        """Evaluate loss and Hermitian cotangent ``S_bar`` such that ``dL = Re tr(S_bar dS)``."""
        F = self.n_freqs
        C = self.n_channels
        S_bar = np.zeros((F, C, C), dtype=np.complex128) if compute_grad else None

        if self.loss_kind == "csd_mse":
            assert self.target_csd is not None
            diff = S_yy - self.target_csd
            denom = float(F * C * C)
            loss_val = float(np.sum(np.abs(diff) ** 2)) / denom
            if compute_grad and S_bar is not None:
                S_bar[:] = (2.0 / denom) * diff
            return loss_val, S_bar, True

        if self.loss_kind == "log_psd_mse":
            pred_psd = np.real(np.diagonal(S_yy, axis1=-2, axis2=-1))
            denom_p = pred_psd + self.eps
            if np.any(denom_p <= 0.0):
                return 1e7, None, False
            diff = np.log(denom_p) - self._log_tgt_psd
            norm = float(F * C)
            loss_val = float(np.sum(diff * diff)) / norm
            if compute_grad and S_bar is not None:
                diag_g = (2.0 / norm) * (diff / denom_p)
                idx_c = np.arange(C)
                S_bar[:, idx_c, idx_c] = diag_g
            return loss_val, S_bar, True

        if self.loss_kind == "log_csd_mse":
            assert self.target_csd is not None
            pred_psd = np.real(np.diagonal(S_yy, axis1=-2, axis2=-1))
            denom_p = pred_psd + self.eps
            if np.any(denom_p <= 0.0):
                return 1e7, None, False
            diag_diff = np.log(denom_p) - self._log_tgt_psd
            diag_loss = float(np.sum(diag_diff * diag_diff))

            diff = S_yy - self.target_csd
            off_mask = ~np.eye(C, dtype=bool)
            diff_off = diff[:, off_mask]
            sc2_off = self._offdiag_scale2[:, off_mask]
            off_loss = float(np.sum((np.abs(diff_off) ** 2) / sc2_off))

            norm = float(F * C * C)
            loss_val = (diag_loss + off_loss) / norm
            if compute_grad and S_bar is not None:
                S_bar[:] = (2.0 / norm) * (diff / self._offdiag_scale2)
                idx_c = np.arange(C)
                S_bar[:, idx_c, idx_c] = (2.0 / norm) * (diag_diff / denom_p)
            return loss_val, S_bar, True

        # whittle_nll: sum_f n_eff [log det S(f) + tr(S(f)^{-1} S_hat(f))]
        assert self.target_csd is not None
        eye_c = np.eye(C, dtype=np.complex128)
        total = 0.0
        for fi in range(F):
            Sf = 0.5 * (S_yy[fi] + S_yy[fi].conj().T)
            ridge = self.whittle_ridge
            L = None
            if ridge > 0.0:
                try:
                    L = np.linalg.cholesky(Sf + ridge * eye_c)
                except np.linalg.LinAlgError:
                    L = None
            else:
                try:
                    L = np.linalg.cholesky(Sf)
                except np.linalg.LinAlgError:
                    L = None
            if L is None:
                tr_scale = max(float(np.real(np.trace(Sf))) / max(C, 1), 1.0)
                for mul in (1e-9, 1e-7, 1e-5, 1e-3, 1e-1):
                    try:
                        L = np.linalg.cholesky(Sf + (mul * tr_scale) * eye_c)
                        break
                    except np.linalg.LinAlgError:
                        continue
            if L is None:
                return 1e7, None, False
            logdet = 2.0 * float(np.sum(np.log(np.real(np.diag(L)))))
            S_inv = sp_linalg.cho_solve((L, True), eye_c, check_finite=False)
            S_hat = self.target_csd[fi]
            tr_term = float(np.real(np.sum(S_inv.T * S_hat)))
            total += self.n_eff * (logdet + tr_term)
            if compute_grad and S_bar is not None:
                sb = self.n_eff * (S_inv - S_inv @ S_hat @ S_inv)
                S_bar[fi] = 0.5 * (sb + sb.conj().T)

        return total, S_bar, True

    def _forward_and_backward(
        self, unpacked: Dict[str, Any], *, compute_grad: bool
    ) -> Tuple[float, np.ndarray, np.ndarray, bool]:
        """Run equilibrium + delayed resolvent + exact reverse-mode adjoint."""
        with _blas_thread_guard(1):
            return self._forward_and_backward_impl(unpacked, compute_grad=compute_grad)

    def _forward_and_backward_impl(
        self, unpacked: Dict[str, Any], *, compute_grad: bool
    ) -> Tuple[float, np.ndarray, np.ndarray, bool]:
        p_2d = unpacked["model_params_2d"]
        W = unpacked["weights"]
        ca = unpacked["coupling_a"]
        cb = unpacked["coupling_b"]
        cv = unpacked["cv"]
        inn_sigma = unpacked["inn_sigma"]
        inn_alpha = unpacked["inn_alpha"]
        obs_sigma = unpacked["obs_sigma"]
        obs_alpha = unpacked["obs_alpha"]
        obs_scale = unpacked["obs_scale"]

        grad_theta = np.zeros(self.dim, dtype=np.float64)
        empty_csd = np.zeros((self.n_freqs, self.n_channels, self.n_channels), dtype=np.complex128)

        # Validate positive conduction speed if delays are active
        has_delays = (
            self.tract_lengths is not None
            and cv is not None
            and bool(np.any(self.tract_lengths != 0.0))
        )
        if has_delays and (not np.isfinite(cv) or cv <= 0.0):
            return 1e8, grad_theta, empty_csd, False

        # 1. Fixed point
        x_star, eq_ok = self._solve_equilibrium(unpacked)
        if not eq_ok:
            return 1e8, grad_theta, empty_csd, False

        c_arr, lc_arr = _make_coupling_arrays(
            x_star,
            W,
            self.cvar,
            self.n_cvar,
            ca,
            cb,
            self.coupling_scale,
            self.local_coupling,
            self.n_lc,
        )
        res = _ir.eval_model_jacobian(
            self.model_name,
            x_star,
            c_arr,
            p_2d,
            lc=lc_arr,
            wrt="all",
            dtype="float64",
        )
        Jx = np.asarray(res["J_x"], dtype=np.float64)
        Jc = np.asarray(res["J_c"], dtype=np.float64)
        Jp = np.asarray(res["J_p"], dtype=np.float64)
        Jlc = (
            np.asarray(res["J_lc"], dtype=np.float64)
            if "J_lc" in res and self.local_coupling is not None
            else None
        )
        if not (np.all(np.isfinite(Jx)) and np.all(np.isfinite(Jc))):
            return 1e8, grad_theta, empty_csd, False

        A0, Ac0 = _assemble_jacobians_vec(
            Jx,
            Jc,
            W,
            self.cvar,
            ca,
            self.coupling_scale,
            Jlc=Jlc,
            local_coupling=self.local_coupling,
        )
        A_eq = A0 + Ac0

        # Stability check on static Jacobian A_eq (in ms^-1)
        try:
            eigvals = np.linalg.eigvals(A_eq)
        except np.linalg.LinAlgError:
            return 1e8, grad_theta, empty_csd, False
        max_re = float(np.max(np.real(eigvals)))
        if not np.isfinite(max_re) or max_re >= -self.stability_eps:
            pen = 1e6 + 1e4 * max(0.0, max_re + self.stability_eps)
            return pen, grad_theta, empty_csd, False

        # Feasible and stable -> update warm-start
        if self.warm_start:
            self._last_x_star = x_star.copy()

        # 2. Frequency-domain forward pass
        D = self.dim_state
        S = self.n_svar
        N = self.n_nodes
        C = self.n_channels
        F = self.n_freqs
        u = self.unit_scale

        A0_s = A0 * u
        Ac0_s = Ac0 * u
        Ac0_4d = Ac0_s.reshape(S, N, S, N) if has_delays else None
        tau_sec = (
            (self.tract_lengths / float(cv)) * self.tau_scale
            if (has_delays and self.tract_lengths is not None and cv is not None)
            else None
        )

        inn_pow = (
            np.ones(F, dtype=np.float64)
            if inn_alpha == 0.0
            else np.power(self._f_ratio, -inn_alpha)
        )
        obs_pow = (
            np.ones(F, dtype=np.float64)
            if obs_alpha == 0.0
            else np.power(self._f_ratio, -obs_alpha)
        )

        eye_d = np.eye(D, dtype=np.complex128)
        G_base_T = np.ascontiguousarray(self.G_base.T, dtype=np.complex128)
        S_yy = np.empty((F, C, C), dtype=np.complex128)

        # Cache per-frequency intermediates only when gradients are requested
        cache_lu: List[Tuple[np.ndarray, np.ndarray]] = []
        cache_H0: List[np.ndarray] = []
        cache_Ssig0: List[np.ndarray] = []
        cache_E: List[Optional[np.ndarray]] = []

        for fi in range(F):
            w = 2.0 * math.pi * float(self.freqs_hz[fi])
            if has_delays and Ac0_4d is not None and tau_sec is not None:
                E = np.exp((-1j * w) * tau_sec)
                Aw = A0_s + (Ac0_4d * E[None, :, None, :]).reshape(D, D)
            else:
                E = None
                Aw = A0_s + Ac0_s
            R = (1j * w) * eye_d - Aw
            try:
                lu, piv = sp_linalg.lu_factor(R, check_finite=False)
                H0 = sp_linalg.lu_solve(
                    (lu, piv), G_base_T, trans=1, check_finite=False
                ).T  # (C, D)
            except np.linalg.LinAlgError:
                return 1e7, grad_theta, empty_csd, False
            if not np.all(np.isfinite(H0)):
                return 1e7, grad_theta, empty_csd, False

            q_f = (inn_sigma * inn_sigma) * float(inn_pow[fi])
            q_diag = q_f * self.q_mask
            S_sig0 = (H0 * q_diag[None, :]) @ H0.conj().T
            S_sig = (obs_scale * obs_scale) * S_sig0
            if obs_sigma != 0.0:
                v_f = (obs_sigma * obs_sigma) * float(obs_pow[fi])
                S_tot = S_sig + v_f * self.obs_noise_cov
            else:
                S_tot = S_sig
            S_yy[fi] = 0.5 * (S_tot + S_tot.conj().T)

            if compute_grad:
                cache_lu.append((lu, piv))
                cache_H0.append(H0)
                cache_Ssig0.append(S_sig0)
                cache_E.append(E)

        data_loss, S_bar, loss_ok = self._loss_and_Sbar(S_yy, compute_grad=compute_grad)
        if not loss_ok or not np.isfinite(data_loss):
            return 1e7, grad_theta, S_yy, False

        if not compute_grad:
            return data_loss, grad_theta, S_yy, True

        assert S_bar is not None

        # 3. Exact reverse-mode pullback through R(omega)^{-1}, Q(omega), obs_scale, Sigma_obs
        need_dyn_grad = any(
            sl.kind in ("model_param", "coupling_a", "coupling_b", "weights", "latent_z", "cv")
            for sl in self._slots
        )
        need_eq_ift = any(
            sl.kind in ("model_param", "coupling_a", "coupling_b", "weights", "latent_z")
            for sl in self._slots
        )

        g_inn_sigma = 0.0
        g_inn_alpha = 0.0
        g_obs_sigma = 0.0
        g_obs_alpha = 0.0
        g_obs_scale = 0.0
        g_cv = 0.0
        g_a_direct = 0.0
        g_W_direct = np.zeros((N, N), dtype=np.float64)

        A0_bar = np.zeros((D, D), dtype=np.float64) if need_eq_ift else None
        Jc_bar = np.zeros((N, S, self.n_cvar), dtype=np.float64) if need_eq_ift else None
        Jc_s = Jc[:, 0, :, :]  # (N, S, M_c)

        for fi in range(F):
            w = 2.0 * math.pi * float(self.freqs_hz[fi])
            sb = S_bar[fi]  # Hermitian (C, C)
            H0 = cache_H0[fi]  # (C, D)
            H = obs_scale * H0  # (C, D)
            S_sig0 = cache_Ssig0[fi]
            lu, piv = cache_lu[fi]
            E = cache_E[fi]

            # obs.scale
            g_obs_scale += 2.0 * obs_scale * float(np.real(np.sum(sb.T * S_sig0)))

            # obs noise
            c_obs = float(np.real(np.sum(sb.T * self.obs_noise_cov)))
            op_f = float(obs_pow[fi])
            g_obs_sigma += c_obs * (2.0 * obs_sigma * op_f)
            g_obs_alpha += -c_obs * ((obs_sigma * obs_sigma) * op_f * float(self._log_f_ratio[fi]))

            # innovation noise: sbH = sb @ H (C, D)
            sbH = sb @ H
            q_bar_diag = np.real(np.sum(H.conj() * sbH, axis=0))
            c_inn = float(np.dot(self.q_mask, q_bar_diag))
            ip_f = float(inn_pow[fi])
            q_f = (inn_sigma * inn_sigma) * ip_f
            g_inn_sigma += c_inn * (2.0 * inn_sigma * ip_f)
            g_inn_alpha += -c_inn * (q_f * float(self._log_f_ratio[fi]))

            if not need_dyn_grad:
                continue

            # Adjoint resolvent solve: U = R^{-1} (Q H^H) -> (D, C)
            q_diag = q_f * self.q_mask
            rhs_U = np.ascontiguousarray(q_diag[:, None] * H.conj().T, dtype=np.complex128)
            U = sp_linalg.lu_solve((lu, piv), rhs_U, trans=0, check_finite=False)
            # dL_R = Re sum_{a,b} G_A[a, b] dA_tot[a, b]
            # where G_A = 2 * u * (U @ sbH)^T
            G_A = (2.0 * u) * (U @ sbH).T  # (D, D) complex128

            if A0_bar is not None:
                A0_bar += np.real(G_A)

            # Contract G_A over coupling blocks (r, s_m) -> K_w (N, N)
            K_w = np.zeros((N, N), dtype=np.complex128)
            W_eff_scaled = (
                (self.coupling_scale * ca) * (W * E if E is not None else W)
                if Jc_bar is not None
                else None
            )
            for m, s_m in enumerate(self.cvar):
                if m >= Jc_s.shape[2]:
                    break
                c0 = s_m * N
                for r in range(S):
                    jc_col = Jc_s[:, r, m]
                    r0 = r * N
                    G_blk = G_A[r0 : r0 + N, c0 : c0 + N]
                    if np.any(jc_col != 0.0):
                        K_w += (self.coupling_scale * jc_col)[:, None] * G_blk
                    if Jc_bar is not None and W_eff_scaled is not None:
                        Jc_bar[:, r, m] += np.real(
                            np.sum(G_blk * W_eff_scaled, axis=1)
                        )

            if E is not None:
                K_E = K_w * E
            else:
                K_E = K_w
            g_W_direct += np.real(ca * K_E)
            g_a_direct += float(np.real(np.sum(K_E * W)))
            if has_delays and tau_sec is not None and E is not None and cv is not None:
                # d/dv exp(-i w tau) = (i w tau / v) exp(-i w tau)
                dE_dv = ((1j * w / float(cv)) * tau_sec) * E
                g_cv += float(np.real(np.sum((ca * K_w * W) * dE_dv)))

        # 4. Unified reverse-mode IFT equilibrium + Jacobian sensitivity
        g_p_2d = np.zeros_like(p_2d)
        g_a_total = g_a_direct
        g_b_total = 0.0
        g_W_total = g_W_direct.copy()

        if need_eq_ift:
            assert A0_bar is not None and Jc_bar is not None
            node_idx = np.arange(N)
            # Extract node-local Jx_bar (N, S, S) from A0_bar
            Jx_bar = np.zeros((N, S, S), dtype=np.float64)
            for r in range(S):
                r0 = r * N
                for sc in range(S):
                    c0 = sc * N
                    Jx_bar[:, r, sc] = A0_bar[r0 + node_idx, c0 + node_idx]

            Jlc_bar: Optional[np.ndarray] = None
            if Jlc is not None and self.local_coupling is not None:
                Jlc_bar = np.zeros((N, S, self.n_lc), dtype=np.float64)
                for m in range(min(self.n_lc, len(self.cvar))):
                    c0 = self.cvar[m] * N
                    for r in range(S):
                        r0 = r * N
                        G_blk = A0_bar[r0 : r0 + N, c0 : c0 + N]
                        Jlc_bar[:, r, m] = np.sum(G_blk * self.local_coupling, axis=1)

            def _eval_phi_nodes(
                x_e: np.ndarray,
                c_e: np.ndarray,
                p_e: np.ndarray,
                lc_e: Optional[np.ndarray],
            ) -> np.ndarray:
                """Evaluate per-node scalar Phi_j = <Jx_bar[j], Jx[j]> + <Jc_bar[j], Jc[j]>."""
                r_ev = _ir.eval_model_jacobian(
                    self.model_name, x_e, c_e, p_e, lc=lc_e, wrt="all", dtype="float64"
                )
                jx_e = np.asarray(r_ev["J_x"], dtype=np.float64)[:, 0, :, :]
                jc_e = np.asarray(r_ev["J_c"], dtype=np.float64)[:, 0, :, :]
                phi = np.sum(Jx_bar * jx_e, axis=(1, 2)) + np.sum(
                    Jc_bar * jc_e, axis=(1, 2)
                )
                if Jlc_bar is not None and "J_lc" in r_ev:
                    jlc_e = np.asarray(r_ev["J_lc"], dtype=np.float64)[:, 0, :, :]
                    phi = phi + np.sum(Jlc_bar * jlc_e, axis=(1, 2))
                return phi

            h_base = self.fd_eps

            # Direct sensitivities of Phi w.r.t. x* (all N nodes simultaneously per state s)
            x_bar_direct = np.zeros((S, N), dtype=np.float64)
            for s_i in range(S):
                h_vec = h_base * np.maximum(np.abs(x_star[s_i, :, 0]), 1e-2)
                x_p = x_star.copy()
                x_m = x_star.copy()
                x_p[s_i, :, 0] += h_vec
                x_m[s_i, :, 0] -= h_vec
                phi_p = _eval_phi_nodes(x_p, c_arr, p_2d, lc_arr)
                phi_m = _eval_phi_nodes(x_m, c_arr, p_2d, lc_arr)
                if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_m))):
                    return 1e7, grad_theta, S_yy, False
                x_bar_direct[s_i, :] = (phi_p - phi_m) / (2.0 * h_vec)

            # Direct sensitivities of Phi w.r.t. c* (all N nodes simultaneously per channel m)
            c_bar_direct = np.zeros((self.n_cvar, N), dtype=np.float64)
            for m in range(len(self.cvar)):
                h_vec = h_base * np.maximum(np.abs(c_arr[m, :, 0]), 1e-2)
                c_p = c_arr.copy()
                c_m = c_arr.copy()
                c_p[m, :, 0] += h_vec
                c_m[m, :, 0] -= h_vec
                phi_p = _eval_phi_nodes(x_star, c_p, p_2d, lc_arr)
                phi_m = _eval_phi_nodes(x_star, c_m, p_2d, lc_arr)
                if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_m))):
                    return 1e7, grad_theta, S_yy, False
                c_bar_direct[m, :] = (phi_p - phi_m) / (2.0 * h_vec)

            # Direct sensitivities of Phi w.r.t. lc* if local_coupling is active
            lc_bar_direct: Optional[np.ndarray] = None
            if lc_arr is not None and self.local_coupling is not None:
                lc_bar_direct = np.zeros((self.n_lc, N), dtype=np.float64)
                for m in range(min(self.n_lc, len(self.cvar))):
                    h_vec = h_base * np.maximum(np.abs(lc_arr[m, :, 0]), 1e-2)
                    lc_p = lc_arr.copy()
                    lc_m = lc_arr.copy()
                    lc_p[m, :, 0] += h_vec
                    lc_m[m, :, 0] -= h_vec
                    phi_p = _eval_phi_nodes(x_star, c_arr, p_2d, lc_p)
                    phi_m = _eval_phi_nodes(x_star, c_arr, p_2d, lc_m)
                    if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_m))):
                        return 1e7, grad_theta, S_yy, False
                    lc_bar_direct[m, :] = (phi_p - phi_m) / (2.0 * h_vec)

            # Direct sensitivities of Phi w.r.t. active model parameters
            active_pidxs = sorted(
                {sl.param_idx for sl in self._slots if sl.kind == "model_param"}
            )
            for pidx in active_pidxs:
                h_vec = h_base * np.maximum(np.abs(p_2d[:, pidx]), 1e-2)
                p_p = p_2d.copy()
                p_m = p_2d.copy()
                p_p[:, pidx] += h_vec
                p_m[:, pidx] -= h_vec
                phi_p = _eval_phi_nodes(x_star, c_arr, p_p, lc_arr)
                phi_m = _eval_phi_nodes(x_star, c_arr, p_m, lc_arr)
                if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_m))):
                    return 1e7, grad_theta, S_yy, False
                g_p_2d[:, pidx] += (phi_p - phi_m) / (2.0 * h_vec)

            # Total sensitivity to x* including c*(x*) and lc*(x*)
            x_bar_tot = x_bar_direct.copy()
            for m, s_m in enumerate(self.cvar):
                x_bar_tot[s_m, :] += (
                    self.coupling_scale * ca
                ) * (W.T @ c_bar_direct[m, :])
            if lc_bar_direct is not None and self.local_coupling is not None:
                for m in range(min(self.n_lc, len(self.cvar))):
                    x_bar_tot[self.cvar[m], :] += self.local_coupling.T @ lc_bar_direct[m, :]

            # Solve single adjoint equilibrium equation: A_eq^T lambda = -x_bar_tot
            try:
                lam = np.linalg.solve(A_eq.T, -x_bar_tot.ravel()).reshape(S, N)
            except np.linalg.LinAlgError:
                return 1e7, grad_theta, S_yy, False
            if not np.all(np.isfinite(lam)):
                return 1e7, grad_theta, S_yy, False

            # Pull back lambda through analytical C++ J_p and J_c
            # Jp has shape (N, 1, S, P)
            Jp_s = Jp[:, 0, :, :]
            for pidx in active_pidxs:
                # sum_r lam[r, j] * Jp[j, r, pidx]
                g_p_2d[:, pidx] += np.sum(lam.T * Jp_s[:, :, pidx], axis=1)

            c_bar_eq = np.zeros((self.n_cvar, N), dtype=np.float64)
            for m in range(len(self.cvar)):
                if m < Jc_s.shape[2]:
                    c_bar_eq[m, :] = np.sum(lam.T * Jc_s[:, :, m], axis=1)

            c_bar_tot = c_bar_direct + c_bar_eq
            for m, s_m in enumerate(self.cvar):
                x_sm = x_star[s_m, :, 0]
                g_a_total += float(
                    np.dot(c_bar_tot[m, :], self.coupling_scale * (W @ x_sm))
                )
                g_b_total += float(np.sum(c_bar_tot[m, :]) * self.coupling_scale)
                g_W_total += np.outer(
                    c_bar_tot[m, :] * (self.coupling_scale * ca), x_sm
                )

        # 5. Pack physical parameter gradients into grad_theta
        # Handle weights + latent_z composition chain rule
        weights_slot = next((sl for sl in self._slots if sl.kind == "weights"), None)
        latent_slot = next((sl for sl in self._slots if sl.kind == "latent_z"), None)
        g_W_base = g_W_total.copy()

        if weights_slot is not None:
            mode = weights_slot.spec.weight_mode
            nz = self._weight_nz
            th_w = unpacked["theta"][weights_slot.z_start : weights_slot.z_stop]
            if mode == "additive":
                grad_theta[weights_slot.z_start : weights_slot.z_stop] = g_W_total[nz]
            elif mode == "multiplicative":
                exp_w = np.exp(np.clip(th_w, -40.0, 40.0))
                grad_theta[weights_slot.z_start : weights_slot.z_stop] = (
                    g_W_total[nz] * W[nz]
                )
                g_W_base[nz] = g_W_total[nz] * exp_w
            elif mode == "direct":
                grad_theta[weights_slot.z_start : weights_slot.z_stop] = g_W_total[nz]

        if latent_slot is not None:
            xi = unpacked["latent_xi"]
            assert xi is not None
            g_xi = self.latent_connectome.vjp_whitened_weights(
                xi, g_W_base * self.latent_weight_scale, self.parc
            )
            grad_theta[latent_slot.z_start : latent_slot.z_stop] = np.asarray(
                g_xi, dtype=np.float64
            ).ravel()

        for sl in self._slots:
            if sl.kind == "model_param":
                if sl.node_idx == -1:
                    grad_theta[sl.z_start] = float(np.sum(g_p_2d[:, sl.param_idx]))
                elif sl.node_idx == -2:
                    grad_theta[sl.z_start : sl.z_stop] = g_p_2d[:, sl.param_idx]
                else:
                    grad_theta[sl.z_start] = float(g_p_2d[sl.node_idx, sl.param_idx])
            elif sl.kind == "coupling_a":
                grad_theta[sl.z_start] = g_a_total
            elif sl.kind == "coupling_b":
                grad_theta[sl.z_start] = g_b_total
            elif sl.kind == "cv":
                grad_theta[sl.z_start] = g_cv
            elif sl.kind == "noise_inn_sigma":
                grad_theta[sl.z_start] = g_inn_sigma
            elif sl.kind == "noise_inn_alpha":
                grad_theta[sl.z_start] = g_inn_alpha
            elif sl.kind == "noise_obs_sigma":
                grad_theta[sl.z_start] = g_obs_sigma
            elif sl.kind == "noise_obs_alpha":
                grad_theta[sl.z_start] = g_obs_alpha
            elif sl.kind == "obs_scale":
                grad_theta[sl.z_start] = g_obs_scale

        return data_loss, grad_theta, S_yy, True

    def evaluate(
        self, z: Optional[np.ndarray] = None, *, compute_grad: bool = True
    ) -> FitEvalResult:
        """Evaluate objective ``data_loss + prior_loss`` and optional gradient ``grad_z``."""
        z_arr = (
            self.initial_z()
            if z is None
            else np.ascontiguousarray(z, dtype=np.float64).ravel()
        )
        unpacked = self.unpack(z_arr)
        theta = unpacked["theta"]

        data_loss, grad_data_theta, S_yy, ok = self._forward_and_backward(
            unpacked, compute_grad=compute_grad
        )
        prior_loss, grad_prior_theta = self._eval_priors(theta)
        total_loss = float(data_loss + prior_loss)

        if compute_grad:
            if ok:
                grad_theta = grad_data_theta + grad_prior_theta
            else:
                grad_theta = grad_prior_theta
            grad_z = self._pullback_theta_grad(grad_theta, unpacked)
            if self._frozen_indices:
                for idx in self._frozen_indices:
                    grad_z[idx] = 0.0
        else:
            grad_z = np.zeros(0, dtype=np.float64)

        return FitEvalResult(
            loss=total_loss,
            grad_z=np.ascontiguousarray(grad_z, dtype=np.float64),
            theta=theta,
            data_loss=float(data_loss),
            prior_loss=float(prior_loss),
            target_losses=[float(data_loss)],
            outputs=[(self.freqs_hz.copy(), S_yy)],
        )

    def loss_and_grad(self, z: np.ndarray) -> Tuple[float, np.ndarray]:
        ev = self.evaluate(z, compute_grad=True)
        return ev.loss, ev.grad_z

    def predict(
        self, z: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict ``(freqs_hz, S_yy)`` for unconstrained parameter vector ``z``."""
        ev = self.evaluate(z, compute_grad=False)
        return ev.outputs[0]

    def laplace_evidence(
        self,
        fit_result: Union[FitResult, np.ndarray],
        *,
        n_obs: Optional[int] = None,
        step: float = 1e-4,
        ridge: float = 1e-6,
    ) -> "LaplaceEvidenceResult":
        """Convenience wrapper calling :func:`laplace_evidence` on this problem."""
        return laplace_evidence(
            fit_result, self, n_obs=n_obs, step=step, ridge=ridge
        )


# ---------------------------------------------------------------------------
# Bayesian Model Comparison via Laplace Free Energy, AIC, and BIC
# ---------------------------------------------------------------------------


@dataclass
class LaplaceEvidenceResult:
    """Laplace approximation to model log-evidence and posterior uncertainty.

    Supports both attribute access (``res.log_evidence``) and mapping access
    (``res["log_evidence"]``).
    """

    log_evidence: float
    posterior_cov: np.ndarray
    posterior_std: np.ndarray
    posterior_std_theta: np.ndarray
    nll: float
    prior_nll: float
    data_loss: float
    aic: float
    bic: float
    n_params: int
    n_obs: int
    hessian: np.ndarray
    param_names: List[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def keys(self) -> List[str]:
        return [
            "log_evidence",
            "posterior_cov",
            "posterior_std",
            "posterior_std_theta",
            "nll",
            "prior_nll",
            "data_loss",
            "aic",
            "bic",
            "n_params",
            "n_obs",
            "hessian",
            "param_names",
        ]


def _gaussian_prior_log_norm(
    problem: CSDFitProblem, frozen: Optional[Set[int]] = None
) -> float:
    """Sum of Gaussian prior log-normalizing constants ``0.5 * sum log(2*pi*sigma^2 / w)``."""
    frozen_set = set(problem.frozen_indices) if frozen is None else frozen
    z_norm = 0.0
    for pr in problem.priors:
        if isinstance(pr, GaussianPrior):
            w = float(pr.weight)
            if w <= 0.0:
                continue
            sl = problem.layout.find_slot(pr.param)
            if sl is None:
                continue
            d = sl.z_stop - sl.z_start
            sig = np.asarray(pr.std, dtype=np.float64).ravel()
            if sig.size == 1:
                sig = np.full(d, float(sig[0]), dtype=np.float64)
            active_local = [
                i for i in range(d) if (sl.z_start + i) not in frozen_set
            ]
            if not active_local:
                continue
            sig_act = sig[active_local]
            z_norm += 0.5 * float(np.sum(np.log(2.0 * math.pi * (sig_act * sig_act) / w)))
    return z_norm


def laplace_evidence(
    fit_result: Union[FitResult, np.ndarray],
    problem: Optional[CSDFitProblem] = None,
    *,
    n_obs: Optional[int] = None,
    step: float = 1e-4,
    ridge: float = 1e-6,
) -> LaplaceEvidenceResult:
    """Compute Laplace log-evidence (Free Energy), posterior covariance, AIC, and BIC.

    Evaluates the numerical Hessian of the negative log-posterior at the MAP
    estimate by central finite differences of the exact analytical gradient
    ``grad_z``.

    Parameters
    ----------
    fit_result : FitResult or np.ndarray
        Optimization result from :class:`ScipyOptimizer` / :class:`AdamWOptimizer`
        (or unconstrained MAP vector ``z`` directly).
    problem : CSDFitProblem, optional
        The :class:`CSDFitProblem` instance (optional if stored in
        ``fit_result.extra["problem"]``).
    n_obs : int, optional
        Effective number of independent spectral observations for BIC (defaults to
        ``F * C`` for 2D PSD, or ``F * C * C`` real degrees of freedom for complex
        Hermitian CSD, scaled by ``max(n_eff, 1.0)``).
    step : float
        Central-difference step size in unconstrained ``z`` coordinates.
    ridge : float
        Minimum eigenvalue floor for positive-definite Hessian inversion.
    """
    if isinstance(fit_result, FitResult):
        z_map = np.ascontiguousarray(fit_result.z, dtype=np.float64).ravel()
        if problem is None:
            problem = fit_result.extra.get("problem")
    else:
        z_map = np.ascontiguousarray(fit_result, dtype=np.float64).ravel()

    if problem is None:
        raise ValueError(
            "laplace_evidence requires `problem` (CSDFitProblem) as second argument."
        )

    frozen = set(problem.frozen_indices)
    active = np.array([i for i in range(problem.dim) if i not in frozen], dtype=np.intp)
    k = int(active.size)

    if n_obs is None:
        F = problem.n_freqs
        C = problem.n_channels
        if problem.target_is_psd or problem.loss_kind == "log_psd_mse":
            n_obs_eff = int(max(1, round(F * C * max(problem.n_eff, 1.0))))
        else:
            # Independent real degrees of freedom of F Hermitian C x C matrices: F * C^2
            n_obs_eff = int(max(1, round(F * C * C * max(problem.n_eff, 1.0))))
    else:
        n_obs_eff = int(max(1, n_obs))

    ev_map = problem.evaluate(z_map, compute_grad=True)
    unpacked_map = problem.unpack(z_map)
    data_loss = float(ev_map.data_loss)
    prior_loss = float(ev_map.prior_loss)

    is_whittle = problem.loss_kind == "whittle_nll"
    if is_whittle:
        nll = data_loss
        data_scale = 1.0
    else:
        # Profile Gaussian negative log-likelihood from mean squared error
        mse_safe = max(data_loss, 1e-18)
        nll = 0.5 * float(n_obs_eff) * (math.log(2.0 * math.pi * mse_safe) + 1.0)
        data_scale = 0.5 * float(n_obs_eff) / max(data_loss, 1e-12)

    # Compute Hessian H of (nll + prior_loss) via central differences of exact gradient
    H = np.zeros((k, k), dtype=np.float64)
    h_step = float(step)

    def _scaled_grad(z_vec: np.ndarray) -> np.ndarray:
        if is_whittle:
            return problem.evaluate(z_vec, compute_grad=True).grad_z[active]
        unp = problem.unpack(z_vec)
        d_loss, g_d_th, _, ok = problem._forward_and_backward(unp, compute_grad=True)
        _, g_p_th = problem._eval_priors(unp["theta"])
        g_th = (data_scale * g_d_th + g_p_th) if ok else g_p_th
        return problem._pullback_theta_grad(g_th, unp)[active]

    saved_x_star = (
        None if problem._last_x_star is None else problem._last_x_star.copy()
    )
    try:
        for j_loc, j_glob in enumerate(active.tolist()):
            hj = h_step * max(1.0, abs(float(z_map[j_glob])))
            zp = z_map.copy()
            zm = z_map.copy()
            zp[j_glob] += hj
            zm[j_glob] -= hj
            problem._last_x_star = None if saved_x_star is None else saved_x_star.copy()
            gp = _scaled_grad(zp)
            problem._last_x_star = None if saved_x_star is None else saved_x_star.copy()
            gm = _scaled_grad(zm)
            H[:, j_loc] = (gp - gm) / (2.0 * hj)
    finally:
        problem._last_x_star = None if saved_x_star is None else saved_x_star.copy()

    H = 0.5 * (H + H.T)
    eigvals, eigvecs = np.linalg.eigh(H)
    eigvals_pd = np.maximum(eigvals, float(ridge))
    H_pd = (eigvecs * eigvals_pd) @ eigvecs.T
    posterior_cov = (eigvecs * (1.0 / eigvals_pd)) @ eigvecs.T
    posterior_cov = 0.5 * (posterior_cov + posterior_cov.T)
    posterior_std = np.sqrt(np.maximum(np.diag(posterior_cov), 0.0))

    # Change-of-variables Jacobian |det(dtheta/dz)| and exact delta-method std in theta space
    log_abs_det_J = 0.0
    jac_diag_full = np.ones(problem.dim, dtype=np.float64)
    has_any_matrix_vjp = any(sl.bijector.has_matrix_vjp for sl in problem._slots)
    J_active: Optional[np.ndarray] = (
        np.zeros((k, k), dtype=np.float64) if has_any_matrix_vjp else None
    )
    active_pos = {int(g): loc for loc, g in enumerate(active.tolist())}

    for sl, jac_sl in zip(problem._slots, unpacked_map["jac_list"]):
        sl_active_local = [
            i for i in range(sl.z_stop - sl.z_start) if (sl.z_start + i) not in frozen
        ]
        if sl.bijector.has_matrix_vjp:
            jac_mat = np.asarray(jac_sl, dtype=np.float64)
            jac_diag_full[sl.z_start : sl.z_stop] = np.abs(np.diag(jac_mat))
            if sl_active_local:
                jac_sub = jac_mat[np.ix_(sl_active_local, sl_active_local)]
                sign, logdet = np.linalg.slogdet(jac_sub)
                if sign != 0.0 and np.isfinite(logdet):
                    log_abs_det_J += float(logdet)
                else:
                    svals = np.linalg.svd(jac_sub, compute_uv=False)
                    log_abs_det_J += float(np.sum(np.log(np.maximum(svals, 1e-300))))
                if J_active is not None:
                    act_idx = [active_pos[sl.z_start + i] for i in sl_active_local]
                    J_active[np.ix_(act_idx, act_idx)] = jac_sub
        else:
            jac_vec = np.asarray(jac_sl, dtype=np.float64).ravel()
            jac_diag_full[sl.z_start : sl.z_stop] = np.abs(jac_vec)
            if sl_active_local:
                log_abs_det_J += float(
                    np.sum(np.log(np.maximum(np.abs(jac_vec[sl_active_local]), 1e-300)))
                )
                if J_active is not None:
                    act_idx = [active_pos[sl.z_start + i] for i in sl_active_local]
                    J_active[act_idx, act_idx] = jac_vec[sl_active_local]

    if J_active is not None and k > 0:
        cov_theta = J_active @ posterior_cov @ J_active.T
        posterior_std_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    else:
        posterior_std_theta = posterior_std * jac_diag_full[active]

    log_det_H = float(np.sum(np.log(eigvals_pd)))
    prior_log_norm = _gaussian_prior_log_norm(problem, frozen=frozen)
    log_evidence = (
        -nll
        - prior_loss
        - prior_log_norm
        + 0.5 * k * math.log(2.0 * math.pi)
        - 0.5 * log_det_H
        + log_abs_det_J
    )
    aic = 2.0 * k + 2.0 * nll
    bic = k * math.log(float(n_obs_eff)) + 2.0 * nll

    # Human-readable parameter names per active coordinate
    names_full: List[str] = []
    for sl in problem._slots:
        d = sl.z_stop - sl.z_start
        if d == 1:
            names_full.append(sl.spec.path)
        else:
            for i in range(d):
                names_full.append(f"{sl.spec.path}[{i}]")
    active_names = [names_full[i] for i in active.tolist()]

    return LaplaceEvidenceResult(
        log_evidence=float(log_evidence),
        posterior_cov=posterior_cov,
        posterior_std=posterior_std,
        posterior_std_theta=posterior_std_theta,
        nll=float(nll),
        prior_nll=float(prior_loss),
        data_loss=float(data_loss),
        aic=float(aic),
        bic=float(bic),
        n_params=k,
        n_obs=n_obs_eff,
        hessian=H_pd,
        param_names=active_names,
    )
