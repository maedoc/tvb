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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
"""Graph Signal Processing (SDI) and evoked CCEP/TEP latency analyzers.

.. note::
    When evaluating Lempel-Ziv complexity on evoked responses, prefer
    :func:`tvb.analyzers.complexity.compute_lzc` (which returns ``0.0`` for
    constant signals); the raw C++ binding ``_cpp.kaspar_schuster_lz76``
    returns the unguarded Kaspar-Schuster recurrence count ``>= 1`` normalized
    by ``log2(n) / n``.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _graph_laplacian(sc: np.ndarray, normalized: bool) -> np.ndarray:
    if not np.all(np.isfinite(sc)):
        return np.full(sc.shape, np.nan, dtype=np.float64)
    if not normalized:
        deg = sc.sum(axis=1)
        return np.diag(deg) - sc
    sc_max = float(np.max(np.abs(sc))) if sc.size else 0.0
    if sc_max == 0.0:
        return np.eye(sc.shape[0], dtype=np.float64)
    sc_work = sc / sc_max
    deg = sc_work.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    return np.eye(sc.shape[0], dtype=np.float64) - (inv_sqrt[:, None] * sc_work * inv_sqrt[None, :])


def compute_structural_decoupling_index(
    sc_weights: np.ndarray,
    timeseries: np.ndarray,
    *,
    time_axis: int = 0,
    normalized_laplacian: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute Preti & Van De Ville (2019) graph-harmonic Structural Decoupling Index (SDI).

    Parameters
    ----------
    sc_weights : ndarray, shape ``(N, N)``
        Non-negative symmetric structural connectivity matrix (symmetrized internally if slightly asymmetric).
    timeseries : ndarray, shape ``(T, N)`` (default ``time_axis=0``) or ``(N, T)``
        Regional activity time series.
    """
    sc = np.asarray(sc_weights, dtype=np.float64)
    ts = np.asarray(timeseries, dtype=np.float64)
    if sc.ndim != 2 or sc.shape[0] != sc.shape[1]:
        raise ValueError("sc_weights must be a square 2D array")
    if sc.shape[0] < 2:
        raise ValueError(
            f"sc_weights must have at least 2 nodes to compute SDI, got shape {sc.shape}."
        )
    if ts.ndim != 2:
        raise ValueError("timeseries must be a 2D array")
    sc_sym = 0.5 * (np.maximum(sc, 0.0) + np.maximum(sc.T, 0.0))
    np.fill_diagonal(sc_sym, 0.0)
    if isinstance(time_axis, (bool, np.bool_)) or not isinstance(time_axis, (int, np.integer)) or time_axis not in (0, 1):
        raise ValueError(f"time_axis must be 0 or 1, got {time_axis!r}.")
    x_nt = ts.T if time_axis == 0 else ts
    if x_nt.shape[0] != sc_sym.shape[0]:
        raise ValueError(
            f"timeseries node dimension {x_nt.shape[0]} does not match sc_weights {sc_sym.shape[0]}"
        )
    n_nodes = sc_sym.shape[0]
    if not np.all(np.isfinite(sc)):
        nans = lambda: np.full(n_nodes, np.nan, dtype=np.float64)
        return {
            "sdi": nans(),
            "low_norm": nans(),
            "high_norm": nans(),
            "eigvals": nans(),
            "psd": nans(),
            "cutoff_idx": np.array(0, dtype=np.int64),
        }
    lap = _graph_laplacian(sc_sym, normalized_laplacian)
    eigvals, eigvecs = np.linalg.eigh(lap)
    if not np.all(np.isfinite(x_nt)):
        nans = lambda: np.full(n_nodes, np.nan, dtype=np.float64)
        return {
            "sdi": nans(),
            "low_norm": nans(),
            "high_norm": nans(),
            "eigvals": eigvals,
            "psd": nans(),
            "cutoff_idx": np.array(0, dtype=np.int64),
        }
    raw_scale = float(np.max(np.abs(x_nt)))
    if raw_scale == 0.0:
        zeros = lambda: np.zeros(n_nodes, dtype=np.float64)
        return {
            "sdi": zeros(),
            "low_norm": zeros(),
            "high_norm": zeros(),
            "eigvals": eigvals,
            "psd": zeros(),
            "cutoff_idx": np.array(0, dtype=np.int64),
        }
    x_nt = x_nt - np.mean(x_nt, axis=1, keepdims=True)
    x_scale = float(np.max(np.abs(x_nt)))
    if not np.isfinite(x_scale):
        nans = lambda: np.full(n_nodes, np.nan, dtype=np.float64)
        return {
            "sdi": nans(),
            "low_norm": nans(),
            "high_norm": nans(),
            "eigvals": eigvals,
            "psd": nans(),
            "cutoff_idx": np.array(0, dtype=np.int64),
        }
    if x_scale <= 1e-14 * raw_scale:
        zeros = lambda: np.zeros(n_nodes, dtype=np.float64)
        return {
            "sdi": zeros(),
            "low_norm": zeros(),
            "high_norm": zeros(),
            "eigvals": eigvals,
            "psd": zeros(),
            "cutoff_idx": np.array(0, dtype=np.int64),
        }
    x_work = x_nt / x_scale
    coeffs = eigvecs.T @ x_work
    psd_work = np.mean(coeffs ** 2, axis=1)
    total = float(np.sum(psd_work))
    if total <= 0.0:
        zeros = np.zeros(sc_sym.shape[0], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            psd = (psd_work * x_scale) * x_scale
        return {"sdi": zeros, "low_norm": zeros, "high_norm": zeros, "eigvals": eigvals, "psd": psd, "cutoff_idx": np.array(0)}
    cum = np.cumsum(psd_work) / total
    cut = int(np.searchsorted(cum, 0.5)) + 1
    cut = min(max(1, cut), sc_sym.shape[0] - 1)
    x_low = eigvecs[:, :cut] @ coeffs[:cut, :]
    x_high = eigvecs[:, cut:] @ coeffs[cut:, :]
    low_norm_w = np.linalg.norm(x_low, axis=1)
    high_norm_w = np.linalg.norm(x_high, axis=1)
    isolated = sc_sym.sum(axis=1) <= 0.0
    low_pos = low_norm_w > 1e-12
    sdi = np.where(
        isolated & (~low_pos),
        np.nan,
        high_norm_w / np.maximum(low_norm_w, 1e-12),
    )
    low_norm = low_norm_w * x_scale
    high_norm = high_norm_w * x_scale
    with np.errstate(over="ignore", invalid="ignore"):
        psd = (psd_work * x_scale) * x_scale
    return {
        "sdi": sdi,
        "low_norm": low_norm,
        "high_norm": high_norm,
        "eigvals": eigvals,
        "psd": psd,
        "cutoff_idx": np.array(cut, dtype=np.int64),
    }


def _select_polarity_signal(z_scores: np.ndarray, polarity: str) -> np.ndarray:
    if polarity == "abs":
        return np.abs(z_scores)
    if polarity == "neg":
        return -z_scores
    if polarity == "pos":
        return z_scores
    raise ValueError(f"polarity must be 'abs', 'pos', or 'neg', got {polarity!r}")


def extract_ccep_n1_latency(
    times_ms: np.ndarray,
    evoked: np.ndarray,
    *,
    stim_ms: float = 0.0,
    baseline_window_ms: Tuple[float, float] = (-100.0, -5.0),
    n1_window_ms: Tuple[float, float] = (9.0, 100.0),
    min_zscore: float = 3.0,
    polarity: str = "abs",
) -> Dict[str, np.ndarray]:
    """Extract baseline-z-scored CCEP/TEP early (N1) peak latency and amplitude.

    Parameters
    ----------
    times_ms : ndarray, shape ``(T,)``
        Time vector in milliseconds.
    evoked : ndarray, shape ``(T, C)`` or ``(B, T, C)``
        Trial-averaged evoked potential traces.
    """
    t = np.asarray(times_ms, dtype=np.float64) - float(stim_ms)
    arr = np.asarray(evoked, dtype=np.float64)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, :, :]
    if arr.ndim != 3 or arr.shape[1] != t.size:
        raise ValueError("evoked must have shape (T, C) or (B, T, C) matching times_ms")
    b_mask = (t >= baseline_window_ms[0]) & (t <= baseline_window_ms[1])
    n1_mask = (t >= n1_window_ms[0]) & (t <= n1_window_ms[1])
    if not np.any(b_mask) or not np.any(n1_mask):
        raise ValueError("baseline_window_ms and n1_window_ms must overlap times_ms")
    base = arr[:, b_mask, :]
    mu = np.mean(base, axis=1, keepdims=True)
    raw_sd = np.std(base, axis=1, keepdims=True)
    base_scale = np.max(np.abs(base), axis=1, keepdims=True)
    flat_base = raw_sd <= np.maximum(np.finfo(np.float64).tiny, 1e-12 * base_scale)
    sd = np.where(flat_base, 1.0, raw_sd)
    z = np.where(flat_base, 0.0, (arr - mu) / sd)
    z_n1 = z[:, n1_mask, :]
    score = _select_polarity_signal(z_n1, polarity)
    idx = np.argmax(score, axis=1)
    t_n1 = t[n1_mask]
    latency = t_n1[idx]
    b_idx = np.arange(arr.shape[0])[:, None]
    c_idx = np.arange(arr.shape[2])[None, :]
    peak_z = np.where(flat_base[:, 0, :], 0.0, z_n1[b_idx, idx, c_idx])
    peak_amp = (arr[:, n1_mask, :] - mu)[b_idx, idx, c_idx]
    responders = (score[b_idx, idx, c_idx] >= float(min_zscore)) & (~flat_base[:, 0, :])
    latency = np.where(responders, latency, np.nan)
    if squeeze:
        return {
            "latency_ms": latency[0],
            "peak_amp": peak_amp[0],
            "peak_z": peak_z[0],
            "is_responder": responders[0],
        }
    return {
        "latency_ms": latency,
        "peak_amp": peak_amp,
        "peak_z": peak_z,
        "is_responder": responders,
    }
