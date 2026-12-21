# -*- coding: utf-8 -*-
"""Spatiotemporal phase wave, local Kuramoto order, and turbulence analyzers."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import signal


def _ensure_phases(phases_or_amp: np.ndarray, is_phase: bool) -> np.ndarray:
    arr = np.asarray(phases_or_amp, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if is_phase:
        return arr
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    return np.angle(signal.hilbert(centered, axis=0))


def local_kuramoto_order(phases: np.ndarray, kernel_mat: np.ndarray) -> np.ndarray:
    """Compute local Kuramoto order parameter ``R_lambda(t, i)`` using spatial kernel ``kernel_mat``.

    Parameters
    ----------
    phases : ndarray, shape ``(T, N)``
        Instantaneous phases in radians.
    kernel_mat : ndarray, shape ``(N, N)``
        Non-negative spatial weighting kernel (rows are normalized automatically).
    """
    phi = np.asarray(phases, dtype=np.float64)
    k = np.asarray(kernel_mat, dtype=np.float64)
    row_sums = k.sum(axis=1, keepdims=True)
    k_norm = k / np.where(row_sums > 1e-12, row_sums, 1.0)
    z = np.exp(1j * phi)
    return np.abs(z @ k_norm.T)


def amplitude_turbulence(
    phases_or_amp: np.ndarray,
    kernel_mat: np.ndarray,
    *,
    is_phase: bool = True,
) -> float:
    """Compute Deco & Kringelbach (2020) amplitude turbulence ``std(R_lambda)``."""
    phi = _ensure_phases(phases_or_amp, is_phase=is_phase)
    r_local = local_kuramoto_order(phi, kernel_mat)
    return float(np.std(r_local))


def information_cascade(
    phases_or_amp: np.ndarray,
    dist_mat: np.ndarray,
    lags: Sequence[int] = (1, 2, 3),
    *,
    lam: float = 0.18,
    is_phase: bool = True,
) -> np.ndarray:
    """Compute lagged autocorrelation of local Kuramoto order across ``lags``.

    Evaluates ``R_lambda(t, i)`` with exponential distance kernel ``exp(-lam * dist_mat)``
    and returns mean Pearson correlation between ``R_lambda(t)`` and ``R_lambda(t + lag)``.
    """
    phi = _ensure_phases(phases_or_amp, is_phase=is_phase)
    d = np.asarray(dist_mat, dtype=np.float64)
    kernel = np.exp(-float(lam) * d)
    r_loc = local_kuramoto_order(phi, kernel)
    centered = r_loc - r_loc.mean(axis=0, keepdims=True)
    out = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        k = int(lag)
        if k <= 0 or k >= r_loc.shape[0] - 1:
            out[idx] = 0.0
            continue
        a = centered[:-k]
        b = centered[k:]
        na = np.linalg.norm(a, axis=0)
        nb = np.linalg.norm(b, axis=0)
        valid = (na > 1e-12) & (nb > 1e-12)
        if not np.any(valid):
            out[idx] = 0.0
        else:
            corr = np.sum(a[:, valid] * b[:, valid], axis=0) / (na[valid] * nb[valid])
            out[idx] = float(np.mean(np.clip(corr, -1.0, 1.0)))
    return out


def _wrap_angle(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _estimate_spatial_grad(phi: np.ndarray, coords: np.ndarray, k_neighbors: int = 8) -> np.ndarray:
    """Estimate wrapped spatial phase gradient ``(T, N, D)`` via local kNN least squares."""
    n_t, n_nodes = phi.shape
    dim = coords.shape[1]
    k_eff = max(dim + 1, min(int(k_neighbors), n_nodes - 1))
    diff_c = coords[:, None, :] - coords[None, :, :]
    dists = np.linalg.norm(diff_c, axis=-1)
    grad = np.zeros((n_t, n_nodes, dim), dtype=np.float64)
    for i in range(n_nodes):
        nbrs = np.argsort(dists[i])[1 : k_eff + 1]
        dx = coords[nbrs] - coords[i]
        pinv_dx = np.linalg.pinv(dx)
        dphi = _wrap_angle(phi[:, nbrs] - phi[:, i : i + 1])
        grad[:, i, :] = dphi @ pinv_dx.T
    return grad


def _detect_waves_adj(phi: np.ndarray, adj: np.ndarray, dt_s: float) -> Dict[str, np.ndarray | float]:
    dphi_dt = _wrap_angle(np.diff(phi, axis=0)) / float(dt_s)
    mean_omega = np.mean(dphi_dt, axis=0)
    w = np.asarray(adj, dtype=np.float64)
    mask = w > 0.0
    if not np.any(mask):
        return {"mean_omega": mean_omega, "wave_coherence": 0.0, "wave_speed": 0.0, "edge_flow": np.zeros_like(w)}
    rows, cols = np.nonzero(mask)
    edge_dphi = _wrap_angle(phi[:, cols] - phi[:, rows])
    flow_mat = np.zeros_like(w)
    flow_mat[rows, cols] = np.mean(np.sin(edge_dphi), axis=0)
    coh = float(np.abs(np.mean(np.exp(1j * edge_dphi))))
    mean_grad = float(np.mean(np.abs(edge_dphi)))
    speed = float(np.mean(np.abs(dphi_dt)) / max(mean_grad, 1e-12))
    return {
        "mean_omega": mean_omega,
        "wave_coherence": coh,
        "wave_speed": speed,
        "edge_flow": flow_mat,
    }


def detect_phase_waves(
    phases: np.ndarray,
    coords_or_adj: np.ndarray,
    dt_s: float = 1.0,
    *,
    is_adjacency: Optional[bool] = None,
) -> Dict[str, np.ndarray | float]:
    """Estimate traveling-wave velocity, direction coherence, and source/sink divergence.

    Accepts either node coordinates ``(N, D)`` (with ``D in (2, 3)``) for kNN
    spatial phase-gradient optical flow, or a square adjacency matrix ``(N, N)``
    for graph edge-flow summary. Pass ``is_adjacency=True/False`` to disambiguate
    when ``N in (2, 3)``.
    """
    phi = np.asarray(phases, dtype=np.float64)
    if phi.ndim != 2 or phi.shape[0] < 2:
        raise ValueError(f"Expected 2-D phases (T, N) with T >= 2, got shape {phi.shape}.")
    ca = np.asarray(coords_or_adj, dtype=np.float64)
    use_adj = (
        bool(is_adjacency)
        if is_adjacency is not None
        else (ca.ndim == 2 and ca.shape[0] == ca.shape[1] and ca.shape[0] == phi.shape[1] and ca.shape[1] > 3)
    )
    if use_adj:
        if ca.ndim != 2 or ca.shape[0] != ca.shape[1] or ca.shape[0] != phi.shape[1]:
            raise ValueError(f"Adjacency matrix shape {ca.shape} incompatible with N={phi.shape[1]}.")
        return _detect_waves_adj(phi, ca, dt_s)
    if ca.ndim != 2 or ca.shape[0] != phi.shape[1]:
        raise ValueError(f"coords_or_adj shape {ca.shape} incompatible with N={phi.shape[1]}.")

    dphi_dt = _wrap_angle(np.diff(phi, axis=0)) / float(dt_s)
    grad = _estimate_spatial_grad(phi[:-1], ca)
    g_norm2 = np.sum(grad * grad, axis=-1, keepdims=True)
    safe = g_norm2 > 1e-12
    # Optical flow phase velocity: v = -(dphi/dt) * grad(phi) / |grad(phi)|^2
    vel = np.where(safe, -(dphi_dt[:, :, None] * grad) / np.where(safe, g_norm2, 1.0), 0.0)
    speed = np.linalg.norm(vel, axis=-1)
    unit_v = np.where(speed[:, :, None] > 1e-12, vel / np.where(speed[:, :, None] > 1e-12, speed[:, :, None], 1.0), 0.0)
    direction_coherence = float(np.mean(np.linalg.norm(np.mean(unit_v, axis=1), axis=-1)))
    # Simple divergence proxy: outward projection of unit velocity from centroid.
    rel = ca - np.mean(ca, axis=0, keepdims=True)
    r_norm = np.linalg.norm(rel, axis=-1, keepdims=True)
    rel_u = rel / np.where(r_norm > 1e-12, r_norm, 1.0)
    source_sink = float(np.mean(np.sum(unit_v * rel_u[None, :, :], axis=-1)))
    return {
        "velocity": vel,
        "wave_speed": float(np.median(speed)),
        "direction_coherence": direction_coherence,
        "mean_omega": np.mean(dphi_dt, axis=0),
        "source_sink_score": source_sink,
    }


__all__ = [
    "local_kuramoto_order",
    "amplitude_turbulence",
    "information_cascade",
    "detect_phase_waves",
]
