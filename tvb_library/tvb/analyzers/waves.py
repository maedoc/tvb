# -*- coding: utf-8 -*-
"""Spatiotemporal phase wave, local Kuramoto order, and turbulence analyzers."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import signal, stats
from scipy.spatial import cKDTree


def _ensure_phases(phases_or_amp: np.ndarray, is_phase: bool) -> np.ndarray:
    arr = np.asarray(phases_or_amp, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if is_phase:
        return arr
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    return np.angle(signal.hilbert(centered, axis=0))


def local_kuramoto_order(
    phases: np.ndarray,
    kernel_mat: np.ndarray,
    *,
    zero_diagonal: bool = False,
) -> np.ndarray:
    """Compute local Kuramoto order parameter ``R_lambda(t, i)`` using spatial kernel ``kernel_mat``.

    Parameters
    ----------
    phases : ndarray, shape ``(T, N)``
        Instantaneous phases in radians.
    kernel_mat : ndarray, shape ``(N, N)``
        Non-negative spatial weighting kernel (rows are normalized automatically).
    zero_diagonal : bool, default=False
        When ``True``, zero out the diagonal of a copy of ``kernel_mat`` before
        row normalization so self-coupling does not inflate ``R_lambda`` at high
        spatial decay rates.
    """
    phi = np.asarray(phases, dtype=np.float64)
    k = np.asarray(kernel_mat, dtype=np.float64)
    if zero_diagonal:
        k = k.copy()
        np.fill_diagonal(k, 0.0)
    row_sums = k.sum(axis=1, keepdims=True)
    safe_row_sums = np.where((row_sums > 0.0) & np.isfinite(row_sums), row_sums, 1.0)
    k_norm = k / safe_row_sums
    z = np.exp(1j * phi)
    return np.abs(z @ k_norm.T)


def amplitude_turbulence(
    phases_or_amp: np.ndarray,
    kernel_mat: np.ndarray,
    *,
    zero_diagonal: bool = False,
    is_phase: bool = True,
) -> float:
    """Compute Deco & Kringelbach (2020) amplitude turbulence ``std(R_lambda)``."""
    phi = _ensure_phases(phases_or_amp, is_phase=is_phase)
    r_local = local_kuramoto_order(phi, kernel_mat, zero_diagonal=zero_diagonal)
    return float(np.std(r_local))


def _lagged_node_corr(a_centered: np.ndarray, b_centered: np.ndarray) -> float:
    na = np.linalg.norm(a_centered, axis=0)
    nb = np.linalg.norm(b_centered, axis=0)
    valid = (na > 1e-12) & (nb > 1e-12)
    if not np.any(valid):
        return 0.0
    corr = np.sum(a_centered[:, valid] * b_centered[:, valid], axis=0) / (na[valid] * nb[valid])
    return float(np.mean(np.clip(corr, -1.0, 1.0)))


def _exp_kernel(dist_mat: np.ndarray, lam: float, zero_diagonal: bool) -> np.ndarray:
    kernel = np.exp(-float(lam) * np.asarray(dist_mat, dtype=np.float64))
    if zero_diagonal:
        np.fill_diagonal(kernel, 0.0)
    return kernel


def information_cascade(
    phases_or_amp: np.ndarray,
    dist_mat: np.ndarray,
    lags: Sequence[int] = (1, 2, 3),
    *,
    lam: float = 0.18,
    zero_diagonal: bool = False,
    is_phase: bool = True,
) -> np.ndarray:
    """Compute same-scale lagged autocorrelation of ``R_lam`` across ``lags``.

    Evaluates the local Kuramoto order parameter ``R_lam(t, i)`` with exponential
    distance kernel ``exp(-lam * dist_mat)`` and returns mean Pearson correlation
    between ``R_lam(t)`` and ``R_lam(t + lag)`` at the **same** spatial scale
    ``lam``. For Deco & Kringelbach (2020) cross-scale cascades across adjacent
    ``lambdas``, use :func:`cross_scale_information_cascade`.
    """
    phi = _ensure_phases(phases_or_amp, is_phase=is_phase)
    kernel = _exp_kernel(dist_mat, lam, zero_diagonal)
    r_loc = local_kuramoto_order(phi, kernel)
    centered = r_loc - r_loc.mean(axis=0, keepdims=True)
    out = np.empty(len(lags), dtype=np.float64)
    n_t = r_loc.shape[0]
    for idx, lag in enumerate(lags):
        k = int(lag)
        out[idx] = 0.0 if (k <= 0 or k >= n_t - 1) else _lagged_node_corr(centered[:-k], centered[k:])
    return out


def cross_scale_information_cascade(
    phases_or_amp: np.ndarray,
    dist_mat: np.ndarray,
    lambdas: Sequence[float] = (0.27, 0.21, 0.15, 0.09, 0.06, 0.03),
    lags: Sequence[int] = (1, 2, 3),
    *,
    zero_diagonal: bool = False,
    is_phase: bool = True,
) -> Dict[str, Any]:
    """Compute Deco & Kringelbach (2020) cross-scale information cascade.

    Correlates ``R_{lam_k}(t)`` with ``R_{lam_{k+1}}(t + lag)`` across adjacent
    spatial scales in ``lambdas`` and all time lags in ``lags``.
    """
    phi = _ensure_phases(phases_or_amp, is_phase=is_phase)
    lam_tuple = tuple(float(x) for x in lambdas)
    lag_tuple = tuple(int(x) for x in lags)
    r_locals = [
        local_kuramoto_order(phi, _exp_kernel(dist_mat, lam, zero_diagonal))
        for lam in lam_tuple
    ]
    centered = [r - r.mean(axis=0, keepdims=True) for r in r_locals]
    n_pairs = max(0, len(lam_tuple) - 1)
    n_lags = len(lag_tuple)
    cascade_mat = np.zeros((n_pairs, n_lags), dtype=np.float64)
    n_t = phi.shape[0]
    for p_idx in range(n_pairs):
        src = centered[p_idx]
        dst = centered[p_idx + 1]
        for l_idx, k in enumerate(lag_tuple):
            if 0 < k < n_t - 1:
                cascade_mat[p_idx, l_idx] = _lagged_node_corr(src[:-k], dst[k:])
    return {
        "r_local": r_locals,
        "cascade_matrix": cascade_mat,
        "cascade_mean": float(np.mean(cascade_mat)) if cascade_mat.size else 0.0,
    }


def circular_linear_corr(
    angles_rad: np.ndarray,
    linear_vals: np.ndarray,
) -> Tuple[float, float]:
    """Mardia (1976) circular-linear correlation ``r_cl`` in ``[0, 1]`` and p-value.

    Computes ``r_cl = sqrt((r_xc^2 + r_xs^2 - 2 r_xc r_xs r_cs) / (1 - r_cs^2))``
    with asymptotic chi-squared p-value ``chi2.sf(n * r_cl^2, df=2)``.
    Guards ``n < 4``, constant linear values, and degenerate phase concentration.
    """
    ang = np.asarray(angles_rad, dtype=np.float64).ravel()
    lin = np.asarray(linear_vals, dtype=np.float64).ravel()
    if ang.size != lin.size:
        raise ValueError(f"angles_rad length {ang.size} != linear_vals length {lin.size}.")
    finite = np.isfinite(ang) & np.isfinite(lin)
    ang = ang[finite]
    lin = lin[finite]
    n = ang.size
    if n < 4:
        return 0.0, 1.0
    lin_scale = float(np.max(np.abs(lin)))
    if not np.isfinite(lin_scale) or lin_scale <= 0.0:
        return 0.0, 1.0
    lin_norm = lin / lin_scale
    if float(np.std(lin_norm)) < 1e-12:
        return 0.0, 1.0
    cos_a = np.cos(ang)
    sin_a = np.sin(ang)
    cos_ok = float(np.std(cos_a)) >= 1e-12
    sin_ok = float(np.std(sin_a)) >= 1e-12
    if not cos_ok and not sin_ok:
        return 0.0, 1.0
    if not cos_ok or not sin_ok:
        active = cos_a if cos_ok else sin_a
        r1 = abs(float(np.corrcoef(lin_norm, active)[0, 1]))
        return r1, float(stats.chi2.sf(float(n) * r1 * r1, df=1))
    r_xc = float(np.corrcoef(lin_norm, cos_a)[0, 1])
    r_xs = float(np.corrcoef(lin_norm, sin_a)[0, 1])
    r_cs = float(np.corrcoef(cos_a, sin_a)[0, 1])
    denom = 1.0 - r_cs * r_cs
    if denom < 1e-12:
        return 0.0, 1.0
    r2 = float(np.clip((r_xc * r_xc + r_xs * r_xs - 2.0 * r_xc * r_xs * r_cs) / denom, 0.0, 1.0))
    return float(np.sqrt(r2)), float(stats.chi2.sf(float(n) * r2, df=2))


def _wrap_angle(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _resolve_k_eff(dim: int, n_nodes: int, k_neighbors: Optional[int]) -> int:
    if n_nodes < 2:
        return 0
    if k_neighbors is not None:
        return max(1, min(int(k_neighbors), n_nodes - 1))
    if dim == 1:
        return min(2, n_nodes - 1)
    return max(dim + 1, min(8, n_nodes - 1))


def _weighted_pinv_and_weights(
    dx: np.ndarray,
    d_nbr: np.ndarray,
    distance_weighted: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if not distance_weighted:
        return np.linalg.pinv(dx), None
    w = 1.0 / np.maximum(d_nbr, 1e-12)
    return np.linalg.pinv(dx * w[:, None]), w


def _estimate_spatial_grad(
    phi: np.ndarray,
    coords: np.ndarray,
    k_neighbors: Optional[int] = None,
    distance_weighted: bool = True,
) -> np.ndarray:
    """Estimate wrapped spatial phase gradient ``(T, N, D)`` via local kNN (W)LS."""
    n_t, n_nodes = phi.shape
    dim = coords.shape[1]
    k_eff = _resolve_k_eff(dim, n_nodes, k_neighbors)
    grad = np.zeros((n_t, n_nodes, dim), dtype=np.float64)
    if k_eff == 0:
        return grad
    if not np.all(np.isfinite(coords)):
        return grad
    center = np.mean(coords, axis=0)
    r_max = float(np.max(np.linalg.norm(coords - center, axis=-1)))
    if not np.isfinite(r_max) or r_max <= 0.0:
        return grad
    # Exact per-row max distance lies in [r_max, 2 * r_max] around centroid radius.
    dist_tol = 1e-12 * r_max
    tree = cKDTree(coords)
    k_init = min(k_eff + 1, n_nodes)
    d_all, idx_all = tree.query(coords, k=k_init)
    if k_init == 1:
        d_all = d_all[:, None]
        idx_all = idx_all[:, None]
    abs_dphi_samples = []
    for i in range(n_nodes):
        d_row = d_all[i]
        idx_row = idx_all[i]
        mask = (idx_row != i) & (d_row > dist_tol)
        if np.count_nonzero(mask) < k_eff and k_init < n_nodes:
            k_more = k_init
            while k_more < n_nodes:
                k_more = min(n_nodes, max(2 * k_more, k_eff + 16))
                d_row, idx_row = tree.query(coords[i], k=k_more)
                d_row = np.atleast_1d(d_row)
                idx_row = np.atleast_1d(idx_row)
                mask = (idx_row != i) & (d_row > dist_tol)
                if np.count_nonzero(mask) >= k_eff:
                    break
        nbrs = np.asarray(idx_row[mask][:k_eff], dtype=np.intp)
        d_nbr = np.asarray(d_row[mask][:k_eff], dtype=np.float64)
        if nbrs.size == 0:
            continue
        pinv_dx, w = _weighted_pinv_and_weights(
            coords[nbrs] - coords[i], d_nbr, distance_weighted
        )
        dphi = _wrap_angle(phi[:, nbrs] - phi[:, i : i + 1])
        abs_dphi_samples.append(np.abs(dphi))
        rhs = dphi if w is None else (dphi * w[None, :])
        grad[:, i, :] = rhs @ pinv_dx.T
    if abs_dphi_samples:
        med_edge = float(np.median(np.concatenate(abs_dphi_samples, axis=1)))
        if med_edge > 0.5 * np.pi:
            warnings.warn(
                f"detect_phase_waves: {dim}D median |dphi|={med_edge:.3f} rad exceeds pi/2 "
                "across chosen neighbors; phase wrapping/aliasing may corrupt velocity.",
                UserWarning,
                stacklevel=3,
            )
    return grad


def _detect_waves_adj(
    phi: np.ndarray,
    adj: np.ndarray,
    dt_s: float,
    *,
    edge_threshold: Optional[float] = None,
    weight_edges: bool = False,
    directed: Optional[bool] = None,
) -> Dict[str, np.ndarray | float]:
    """Graph edge-flow wave summary.

    ``wave_speed`` is reported in dimensionless edge-units per second
    (``mean(|dphi/dt|) / mean(|dphi_edge|)``). When ``weight_edges=True``, both
    ``wave_coherence`` and the mean edge phase gradient are weighted by ``|w|``.
    For symmetric undirected adjacency matrices (auto-detected when ``directed=None``),
    ``wave_coherence`` and ``mean_grad`` are evaluated over unique upper-triangle
    edges ``(i < j)`` so opposite edge orientations do not cancel ``sin(dphi)``.
    """
    dt_f = float(dt_s)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt_s must be finite and > 0, got {dt_s!r}.")
    dphi_dt = _wrap_angle(np.diff(phi, axis=0)) / dt_f
    mean_omega = np.mean(dphi_dt, axis=0)
    w = np.asarray(adj, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError("Adjacency matrix contains non-finite (NaN or Inf) entries.")
    thr = 0.0 if edge_threshold is None else float(edge_threshold)
    mask = w > thr
    if not np.any(mask):
        return {"mean_omega": mean_omega, "wave_coherence": 0.0, "wave_speed": 0.0, "edge_flow": np.zeros_like(w)}
    w_scale = float(np.max(np.abs(w))) if w.size else 0.0
    is_sym = bool(np.allclose(w, w.T, rtol=1e-10, atol=1e-12 * w_scale))
    use_undirected = (not bool(directed)) if directed is not None else is_sym
    rows, cols = np.nonzero(mask)
    edge_dphi = _wrap_angle(phi[:, cols] - phi[:, rows])
    flow_mat = np.zeros_like(w)
    if weight_edges:
        flow_mat[rows, cols] = w[rows, cols] * np.mean(np.sin(edge_dphi), axis=0)
    else:
        flow_mat[rows, cols] = np.mean(np.sin(edge_dphi), axis=0)
    if use_undirected:
        if directed is None and is_sym:
            warnings.warn(
                "detect_phase_waves: symmetric adjacency detected; computing wave_coherence "
                "over upper-triangle edges (i < j) to avoid opposite-edge cancellation. "
                "Note that this coherence depends on node ordering; pass directed=True to "
                "use all directed entries.",
                UserWarning,
                stacklevel=3,
            )
        elif directed is False and not is_sym:
            warnings.warn(
                "detect_phase_waves: directed=False passed with asymmetric adjacency; "
                "symmetrizing edge mask over upper triangle (i < j). Pass directed=True to "
                "preserve directed edges.",
                UserWarning,
                stacklevel=3,
            )
        coh_mask = np.triu(mask | mask.T, k=1)
        if not np.any(coh_mask):
            return {"mean_omega": mean_omega, "wave_coherence": 0.0, "wave_speed": 0.0, "edge_flow": flow_mat}
        c_rows, c_cols = np.nonzero(coh_mask)
        coh_dphi = _wrap_angle(phi[:, c_cols] - phi[:, c_rows])
    else:
        c_rows, c_cols = rows, cols
        coh_dphi = edge_dphi
    if weight_edges:
        if use_undirected:
            m_ij = mask[c_rows, c_cols]
            m_ji = mask[c_cols, c_rows]
            ew_abs = (
                np.where(m_ij, np.abs(w[c_rows, c_cols]), 0.0)
                + np.where(m_ji, np.abs(w[c_cols, c_rows]), 0.0)
            ) / (m_ij.astype(np.float64) + m_ji.astype(np.float64))
        else:
            ew_abs = np.abs(w[c_rows, c_cols])
        ew_sum = max(float(np.sum(ew_abs)), np.finfo(np.float64).tiny)
        coh = float(np.abs(np.sum(np.mean(np.exp(1j * coh_dphi), axis=0) * ew_abs) / ew_sum))
        mean_grad = float(np.sum(np.mean(np.abs(coh_dphi), axis=0) * ew_abs) / ew_sum)
    else:
        coh = float(np.abs(np.mean(np.exp(1j * coh_dphi))))
        mean_grad = float(np.mean(np.abs(coh_dphi)))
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
    k_neighbors: Optional[int] = None,
    distance_weighted: bool = True,
    edge_threshold: Optional[float] = None,
    weight_edges: bool = False,
    directed: Optional[bool] = None,
) -> Dict[str, np.ndarray | float]:
    """Estimate traveling-wave velocity, direction coherence, and source/sink divergence.

    Accepts either node coordinates ``(N, D)`` (with ``D in (1, 2, 3)``) for kNN
    spatial phase-gradient optical flow, or a square adjacency matrix ``(N, N)``
    for graph edge-flow summary (whose ``wave_speed`` is in dimensionless
    edge-units/s rather than physical coordinate units/s). Pass
    ``is_adjacency=True/False`` to disambiguate
    when ``N in (2, 3)``. For ``D == 1``, the returned dict also includes
    ``signed_speed`` (median of ``velocity[..., 0]``).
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
        return _detect_waves_adj(
            phi, ca, dt_s, edge_threshold=edge_threshold, weight_edges=weight_edges, directed=directed
        )
    if ca.ndim != 2 or ca.shape[0] != phi.shape[1]:
        raise ValueError(f"coords_or_adj shape {ca.shape} incompatible with N={phi.shape[1]}.")
    if ca.shape[1] not in (1, 2, 3):
        raise ValueError(
            f"Coordinate dimension D={ca.shape[1]} not supported; expected D in (1, 2, 3). "
            "Pass is_adjacency=True if passing an adjacency matrix."
        )

    dt_f = float(dt_s)
    if not np.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt_s must be finite and > 0, got {dt_s!r}.")
    dphi_dt = _wrap_angle(np.diff(phi, axis=0)) / dt_f
    rel = ca - np.mean(ca, axis=0, keepdims=True)
    rel_max = float(np.max(np.abs(rel))) if rel.size else 0.0
    if np.isfinite(rel_max) and rel_max > 0.0:
        rel_scaled = rel / rel_max
        unit_scale = float(np.max(np.linalg.norm(rel_scaled, axis=-1)))
        ca_norm = rel_scaled / unit_scale
        grad_norm = _estimate_spatial_grad(
            phi[:-1], ca_norm, k_neighbors=k_neighbors, distance_weighted=distance_weighted
        )
        g_norm2_n = np.sum(grad_norm * grad_norm, axis=-1, keepdims=True)
        bad_vel = np.isnan(g_norm2_n) | np.isnan(dphi_dt[:, :, None])
        safe = (g_norm2_n > 1e-12) & (~bad_vel)
        # Optical flow phase velocity: v = -(dphi/dt) * grad(phi) / |grad(phi)|^2
        vel_norm = np.where(
            bad_vel,
            np.nan,
            np.where(safe, -(dphi_dt[:, :, None] * grad_norm) / np.where(safe, g_norm2_n, 1.0), 0.0),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            vel = (vel_norm * unit_scale) * rel_max
            speed_norm = np.linalg.norm(vel_norm, axis=-1)
            speed = (speed_norm * unit_scale) * rel_max
        bad_speed = np.isnan(speed_norm[:, :, None]) | np.any(np.isnan(vel_norm), axis=-1, keepdims=True)
        speed_pos = (speed_norm[:, :, None] > 1e-12) & (~bad_speed)
        unit_v = np.where(
            bad_speed,
            np.nan,
            np.where(speed_pos, vel_norm / np.where(speed_pos, speed_norm[:, :, None], 1.0), 0.0),
        )
        r_norm_n = np.linalg.norm(ca_norm, axis=-1, keepdims=True)
        rel_u = ca_norm / np.where(r_norm_n > 1e-12, r_norm_n, 1.0)
    elif np.any(np.isnan(phi)):
        vel = np.full((dphi_dt.shape[0], ca.shape[0], ca.shape[1]), np.nan, dtype=np.float64)
        speed = np.full((dphi_dt.shape[0], ca.shape[0]), np.nan, dtype=np.float64)
        unit_v = np.full_like(vel, np.nan)
        rel_u = np.zeros_like(rel)
    else:
        vel = np.zeros((dphi_dt.shape[0], ca.shape[0], ca.shape[1]), dtype=np.float64)
        speed = np.zeros((dphi_dt.shape[0], ca.shape[0]), dtype=np.float64)
        unit_v = np.zeros_like(vel)
        rel_u = np.zeros_like(rel)
    direction_coherence = float(np.mean(np.linalg.norm(np.mean(unit_v, axis=1), axis=-1)))
    # Simple divergence proxy: outward projection of unit velocity from centroid.
    source_sink = float(np.mean(np.sum(unit_v * rel_u[None, :, :], axis=-1)))
    result: Dict[str, np.ndarray | float] = {
        "velocity": vel,
        "wave_speed": float(np.median(speed)),
        "direction_coherence": direction_coherence,
        "mean_omega": np.mean(dphi_dt, axis=0),
        "source_sink_score": source_sink,
    }
    if ca.shape[1] == 1:
        result["signed_speed"] = float(np.median(vel[..., 0]))
    return result


__all__ = [
    "local_kuramoto_order",
    "amplitude_turbulence",
    "information_cascade",
    "cross_scale_information_cascade",
    "circular_linear_corr",
    "detect_phase_waves",
]
