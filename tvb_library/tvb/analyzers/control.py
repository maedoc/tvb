# -*- coding: utf-8 -*-
"""Network control theory, Lyapunov lagged FC, and time-reversal asymmetry (INSIDEOUT)."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
from scipy import linalg


def _as_control_matrices(A: np.ndarray, B: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    a_mat = np.asarray(A, dtype=np.float64)
    if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1]:
        raise ValueError(f"A must be a square 2-D matrix, got shape {a_mat.shape}.")
    n = a_mat.shape[0]
    b_mat = np.eye(n, dtype=np.float64) if B is None else np.asarray(B, dtype=np.float64)
    if b_mat.ndim == 1:
        b_mat = b_mat[:, None]
    if b_mat.shape[0] != n:
        raise ValueError(f"B must have {n} rows matching A, got shape {b_mat.shape}.")
    return a_mat, b_mat


def controllability_gramian(
    A: np.ndarray,
    horizon: Optional[float] = None,
    *,
    B: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the continuous-time controllability Gramian ``W``.

    For ``horizon=None`` solves ``A W + W A^T + B B^T = 0`` (requires Hurwitz-stable ``A``).
    For finite ``horizon=T > 0``, computes the exact Van Loan matrix exponential Gramian
    ``W_T = int_0^T exp(A t) B B^T exp(A^T t) dt``.
    """
    a_mat, b_mat = _as_control_matrices(A, B)
    n = a_mat.shape[0]
    bbt = b_mat @ b_mat.T
    if horizon is None:
        w = linalg.solve_continuous_lyapunov(a_mat, -bbt)
        return 0.5 * (w + w.T)
    t_val = float(horizon)
    if t_val <= 0.0:
        raise ValueError(f"horizon must be positive, got {horizon!r}.")
    block = np.zeros((2 * n, 2 * n), dtype=np.float64)
    block[:n, :n] = -a_mat
    block[:n, n:] = bbt
    block[n:, n:] = a_mat.T
    e_mat = linalg.expm(block * t_val)
    w = e_mat[n:, n:].T @ e_mat[:n, n:]
    return 0.5 * (w + w.T)


def average_controllability(
    A: np.ndarray,
    *,
    horizon: Optional[float] = None,
) -> np.ndarray:
    """Compute per-node average controllability ``trace(W_i)`` for single-node inputs."""
    w = controllability_gramian(A, horizon=horizon)
    return np.maximum(np.diag(w), 0.0)


def modal_controllability(A: np.ndarray, *, discrete: bool = False) -> np.ndarray:
    """Compute per-node modal controllability from the eigendecomposition of ``A``.

    For continuous-time systems (``discrete=False``), weights each mode by
    ``1 - exp(2 * Re(lambda_j))`` when ``Re(lambda_j) < 0`` (or discrete
    ``1 - |lambda_j|^2`` when ``discrete=True``).
    """
    a_mat = np.asarray(A, dtype=np.float64)
    if a_mat.ndim != 2 or a_mat.shape[0] != a_mat.shape[1]:
        raise ValueError(f"A must be a square 2-D matrix, got shape {a_mat.shape}.")
    eigvals, eigvecs = np.linalg.eig(a_mat)
    # Normalize columns to unit norm and compute V_ij^2 weights.
    v_sq = np.abs(eigvecs) ** 2
    if discrete:
        weights = np.clip(1.0 - np.abs(eigvals) ** 2, 0.0, 1.0)
    else:
        max_re = np.max(eigvals.real)
        scaled = eigvals.real if max_re < 0.0 else eigvals.real - max_re - 1e-6
        weights = 1.0 - np.exp(2.0 * np.minimum(scaled, 0.0))
    return v_sq @ weights


def minimum_control_energy(
    A: np.ndarray,
    x0: np.ndarray,
    xf: np.ndarray,
    T: float = 1.0,
    rho: float = 1.0,
    *,
    B: Optional[np.ndarray] = None,
) -> float:
    """Compute exact minimum-energy state-transition control cost from ``x0`` to ``xf``.

    Computes ``E = (1 / rho) * delta^T W_T^+ delta`` where ``delta = xf - exp(A T) x0``
    and ``W_T`` is the exact finite-horizon controllability Gramian.
    """
    a_mat, b_mat = _as_control_matrices(A, B)
    x_start = np.asarray(x0, dtype=np.float64).ravel()
    x_target = np.asarray(xf, dtype=np.float64).ravel()
    if x_start.size != a_mat.shape[0] or x_target.size != a_mat.shape[0]:
        raise ValueError("x0 and xf must have length matching A.shape[0].")
    if float(rho) <= 0.0:
        raise ValueError(f"rho must be positive, got {rho!r}.")
    w_t = controllability_gramian(a_mat, horizon=float(T), B=b_mat)
    delta = x_target - linalg.expm(a_mat * float(T)) @ x_start
    sol = linalg.pinv(w_t) @ delta
    return float(max(0.0, np.dot(delta, sol)) / float(rho))


def lyapunov_lagged_fc(
    J: np.ndarray,
    Q: np.ndarray,
    tau: Union[float, np.ndarray] = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute stationary covariance ``Sigma`` and lagged covariance ``exp(J tau) Sigma``.

    Solves the continuous-time Lyapunov equation ``J Sigma + Sigma J^T + Q = 0``.
    If ``tau`` is a 1-D array, returns ``lagged`` of shape ``(len(tau), N, N)``.
    """
    j_mat = np.asarray(J, dtype=np.float64)
    q_mat = np.asarray(Q, dtype=np.float64)
    if q_mat.ndim == 1:
        q_mat = np.diag(q_mat)
    cov = linalg.solve_continuous_lyapunov(j_mat, -q_mat)
    cov = 0.5 * (cov + cov.T)
    tau_arr = np.asarray(tau, dtype=np.float64)
    if tau_arr.ndim == 0:
        return cov, linalg.expm(j_mat * float(tau_arr)) @ cov
    lagged = np.stack([linalg.expm(j_mat * float(t)) @ cov for t in tau_arr.ravel()], axis=0)
    return cov, lagged


def _lagged_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    na = np.linalg.norm(ac, axis=0)
    nb = np.linalg.norm(bc, axis=0)
    ua = ac / np.where(na > 1e-12, na, 1.0)
    ub = bc / np.where(nb > 1e-12, nb, 1.0)
    return np.clip(ua.T @ ub, -1.0, 1.0)


def time_reversal_asymmetry(ts: np.ndarray, lag: int = 1) -> float:
    """Compute INSIDEOUT time-reversal asymmetry between forward and reversed lagged FC.

    Returns the mean squared difference between ``FC_fwd(lag)`` and ``FC_rev(lag)``
    (Deco et al. 2022); equals ``0.0`` for time-reversible equilibrium processes.
    """
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= lag + 2:
        raise ValueError(f"Expected 2-D array (T, N) with T > lag + 2, got shape {arr.shape}.")
    k = max(1, int(lag))
    fc_fwd = _lagged_corr(arr[:-k], arr[k:])
    rev = arr[::-1]
    fc_rev = _lagged_corr(rev[:-k], rev[k:])
    return float(np.mean((fc_fwd - fc_rev) ** 2))


__all__ = [
    "controllability_gramian",
    "average_controllability",
    "modal_controllability",
    "minimum_control_energy",
    "lyapunov_lagged_fc",
    "time_reversal_asymmetry",
]
