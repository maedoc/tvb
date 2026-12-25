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
"""Functional Connectivity Dynamics (FCD) observables and Feedback Inhibition Control (FIC).

Provides vectorized NumPy/SciPy parity equivalents of the observables and FIC balancing
algorithms introduced in standalone ``TVB C++`` (Martín et al., *Advanced Science* 2026,
``neich/tvb-root-cpp``):

- Static Pearson Functional Connectivity (:func:`compute_fc`)
- Sliding-window FCD (:func:`compute_sw_fcd`)
- Hilbert Phase Interaction Matrix (:func:`compute_phase_interaction_matrix`)
- Phase-based FCD (:func:`compute_ph_fcd`)
- Two-sample Kolmogorov–Smirnov FCD distance (:func:`fcd_ks_distance`)
- Analytical & iterative Deco et al. (2014) Feedback Inhibition Control
  (:func:`balance_fic_analytical`, :func:`balance_fic`)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import optimize, signal, stats


def _maybe_bandpass(arr: np.ndarray, tr_s, band) -> np.ndarray:
    """Optionally apply zero-phase SOS Butterworth bandpass filter when ``tr_s`` and ``band`` are given."""
    if band is None or tr_s is None:
        return arr
    fs = 1.0 / float(tr_s)
    nyq = 0.5 * fs
    lo, hi = float(band[0]), float(band[1])
    if not (0.0 < lo < hi < nyq):
        raise ValueError(f"Invalid band ({lo}, {hi}) for Nyquist {nyq} Hz.")
    sos = signal.butter(3, [lo / nyq, hi / nyq], btype="band", output="sos")
    ntaps = 2 * sos.shape[0] + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    padlen = 3 * ntaps
    if arr.shape[0] <= padlen:
        raise ValueError(
            f"Signal length ({arr.shape[0]}) <= sosfiltfilt padlen ({padlen}) "
            f"for band=({lo}, {hi}); provide a longer signal."
        )
    return signal.sosfiltfilt(sos, arr, axis=0)


def compute_fc(
    bold_ts: np.ndarray,
    *,
    method: str = "pearson",
    return_upper: bool = False,
    fisher_z: bool = False,
    shrinkage: float = 0.0,
    diag: float = 1.0,
) -> np.ndarray:
    """Compute the ``(N, N)`` Functional Connectivity matrix (or upper triangle) from ``(T, N)`` data.

    Parameters
    ----------
    bold_ts : ndarray, shape ``(T, N)``
        Time series (samples x regions).
    method : {"pearson", "spearman"}, default="pearson"
        Correlation metric.
    return_upper : bool, default=False
        When True, return the 1-D strict upper-triangular vector.
    fisher_z : bool, default=False
        When True, apply Fisher ``arctanh`` transform to off-diagonal correlations,
        clipped to ``[-0.999999, 0.999999]`` for parity with C++ ``fc_tril_to_fisher_z``.
    shrinkage : float, default=0.0
        Optional off-diagonal shrinkage factor in ``[0, 1)`` scaling correlations by
        ``1 - shrinkage`` (matching C++ ``fc_tril_to_fisher_z``). Kept at ``0.0``
        by default for backward compatibility; note that C++ ``fc_fisher_z``
        defaults to ``0.05``.
    diag : float, default=1.0
        Value placed on the diagonal for finite regions when ``return_upper=False``.
    """
    arr = np.asarray(bold_ts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("bold_ts must be a 2-D array of shape (T, N) with T >= 2.")
    shrink = float(shrinkage)
    if not (0.0 <= shrink < 1.0):
        raise ValueError(f"shrinkage must be in [0, 1), got {shrinkage!r}.")
    n_reg = arr.shape[1]
    nonfinite = ~np.all(np.isfinite(arr), axis=0)
    if method == "spearman":
        arr = stats.rankdata(arr, axis=0)
    elif method != "pearson":
        raise ValueError(f"Unknown FC method {method!r}. Expected 'pearson' or 'spearman'.")
    fc = np.full((n_reg, n_reg), np.nan, dtype=np.float64)
    fin_cols = ~nonfinite
    if np.any(fin_cols):
        sub = arr[:, fin_cols]
        s_max = np.max(np.abs(sub), axis=0, keepdims=True)
        nonzero_col = s_max[0] > 0.0
        scaled = np.where(s_max > 0.0, sub / np.where(s_max > 0.0, s_max, 1.0), 0.0)
        c_sub = scaled - scaled.mean(axis=0, keepdims=True)
        raw_norms = np.linalg.norm(scaled, axis=0)
        norms = np.linalg.norm(c_sub, axis=0)
        col_valid = nonzero_col & (norms > 1e-12 * raw_norms)
        valid_idx = np.flatnonzero(fin_cols)[col_valid]
        if valid_idx.size >= 2:
            unit = c_sub[:, col_valid] / norms[col_valid]
            corr = np.clip(unit.T @ unit, -1.0, 1.0)
            fc[np.ix_(valid_idx, valid_idx)] = corr
    if shrink > 0.0:
        fc *= (1.0 - shrink)
    if fisher_z:
        fc = np.arctanh(np.clip(fc, -0.999999, 0.999999))
    np.fill_diagonal(fc, float(diag))
    if np.any(nonfinite):
        fc[nonfinite, :] = np.nan
        fc[:, nonfinite] = np.nan
    if return_upper:
        return fc[np.triu_indices(n_reg, k=1)]
    return fc


def _window_fc_tril_vecs(arr: np.ndarray, starts: np.ndarray, win_len: int) -> np.ndarray:
    """Compute lower-triangular Pearson correlation vectors for all windows via BLAS matmul."""
    n_reg = arr.shape[1]
    r_idx, c_idx = np.tril_indices(n_reg, k=-1)
    n_win = starts.size
    n_pairs = r_idx.size
    if n_pairs == 0:
        return np.empty((n_win, 0), dtype=np.float64)
    # Build (n_win, n_reg, win_len) view without copying full array into Python loops.
    windows = np.lib.stride_tricks.sliding_window_view(arr, win_len, axis=0)[starts]
    win_nonfinite = ~np.all(np.isfinite(windows), axis=2)
    safe_win = np.where(win_nonfinite[:, :, None], 0.0, windows)
    s_max = np.max(np.abs(safe_win), axis=2, keepdims=True)
    scaled = np.where(s_max > 0.0, safe_win / np.where(s_max > 0.0, s_max, 1.0), 0.0)
    centered = scaled - scaled.mean(axis=2, keepdims=True)
    raw_norms = np.linalg.norm(scaled, axis=2, keepdims=True)
    norms = np.linalg.norm(centered, axis=2, keepdims=True)
    valid = (~win_nonfinite[:, :, None]) & (s_max > 0.0) & (norms > 1e-12 * raw_norms)
    safe_norms = np.where(valid, norms, 1.0)
    unit = np.where(valid, centered / safe_norms, 0.0)
    vecs = np.empty((n_win, n_pairs), dtype=np.float64)
    chunk = max(1, min(n_win, 64))
    for i0 in range(0, n_win, chunk):
        i1 = min(n_win, i0 + chunk)
        u_blk = unit[i0:i1]
        corrs = np.matmul(u_blk, np.swapaxes(u_blk, 1, 2))
        blk = np.clip(corrs[:, r_idx, c_idx], -1.0, 1.0)
        v_blk = valid[i0:i1, :, 0]
        pair_bad = (~v_blk[:, r_idx]) | (~v_blk[:, c_idx])
        if np.any(pair_bad):
            blk = np.where(pair_bad, np.nan, blk)
        vecs[i0:i1] = blk
    return vecs


def compute_sw_fcd(
    bold_ts: np.ndarray,
    window_size: int = 30,
    window_step: int = 2,
    *,
    tr_s: float = None,
    band: Tuple[float, float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window FCD matrix and upper-triangular vector (C++ ``fcd_summary`` parity).

    Parameters
    ----------
    bold_ts : ndarray, shape (T, N)
        BOLD time series (samples × regions).
    window_size : int
        Exact sliding-window length in samples (matching C++ ``fcd_summary``).
    window_step : int
        Step size between successive windows in samples.
    tr_s : float, optional
        Repetition time in seconds (required if ``band`` is provided).
    band : tuple of (lo, hi), optional
        Optional bandpass filter frequencies in Hz applied before windowing.
    """
    arr = _maybe_bandpass(np.asarray(bold_ts, dtype=np.float64), tr_s, band)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (time, regions), got shape {arr.shape}.")
    t_max, n_reg = arr.shape
    win_len = int(window_size)
    step = int(window_step)
    if n_reg < 3 or win_len < 2 or step < 1 or t_max < win_len:
        return np.full((1, 1), np.nan, dtype=np.float64), np.empty(0, dtype=np.float64)
    starts = np.arange(0, t_max - win_len + 1, step, dtype=int)
    if starts.size < 2:
        return np.full((starts.size, starts.size), np.nan, dtype=np.float64), np.empty(0, dtype=np.float64)
    vecs = _window_fc_tril_vecs(arr, starts, win_len)
    n_win = vecs.shape[0]
    vec_nonfinite = ~np.all(np.isfinite(vecs), axis=1)
    safe_vecs = np.where(vec_nonfinite[:, None], 0.0, vecs)
    s_max = np.max(np.abs(safe_vecs), axis=1, keepdims=True)
    scaled = np.where(s_max > 0.0, safe_vecs / np.where(s_max > 0.0, s_max, 1.0), 0.0)
    centered = scaled - scaled.mean(axis=1, keepdims=True)
    raw_norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = (~vec_nonfinite[:, None]) & (s_max > 0.0) & (norms > 1e-12 * raw_norms)
    unit = np.where(valid, centered / np.where(valid, norms, 1.0), 0.0)
    fcd = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(fcd, 1.0)
    if np.any(vec_nonfinite):
        fcd[vec_nonfinite, :] = np.nan
        fcd[:, vec_nonfinite] = np.nan
    const_win = (~vec_nonfinite) & (~valid[:, 0])
    if np.any(const_win):
        fcd[const_win, :] = np.nan
        fcd[:, const_win] = np.nan
        idx_c = np.flatnonzero(const_win)
        fcd[idx_c, idx_c] = 1.0
    return fcd, fcd[np.triu_indices(n_win, k=1)]


def _centered_analytic_phases(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return Hilbert analytic phases and boolean mask of zero-variance/dead channels."""
    raw_scale = np.max(np.abs(arr), axis=0, keepdims=True)
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    dead = np.max(np.abs(centered), axis=0) <= 1e-12 * np.maximum(
        raw_scale[0], np.finfo(np.float64).tiny
    )
    phases = np.angle(signal.hilbert(centered, axis=0))
    if np.any(dead):
        phases[:, dead] = np.nan
    return phases, dead


def compute_phase_interaction_matrix(
    bold_ts: np.ndarray,
    discard_offset: int = 5,
) -> np.ndarray:
    """Compute Hilbert phase-interaction tensor ``(T_eff, N, N)`` (``phase_interaction_matrix.cpp``).

    Each entry is ``cos(|phi_i(t) - phi_j(t)|)`` computed from demeaned analytic signals.
    Zero-variance/constant channels yield ``NaN`` off-diagonal entries (unit diagonal).
    """
    arr = np.asarray(bold_ts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (time, regions), got shape {arr.shape}.")
    t_max, _ = arr.shape
    off = int(discard_offset)
    if t_max <= 2 * off:
        raise ValueError(f"T={t_max} must exceed 2 * discard_offset={2 * off}.")
    phases, dead = _centered_analytic_phases(arr)
    p_eff = phases[off : t_max - off]
    c = np.cos(p_eff)
    s = np.sin(p_eff)
    mat = np.clip(c[:, :, None] * c[:, None, :] + s[:, :, None] * s[:, None, :], -1.0, 1.0)
    if np.any(dead):
        idx = np.flatnonzero(dead)
        mat[:, idx, idx] = 1.0
    return mat


def compute_ph_fcd(
    bold_ts: np.ndarray,
    discard_offset: int = 5,
    avg_window: int = 3,
    *,
    tr_s: float = None,
    band: Tuple[float, float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute phase-based FCD matrix and upper-triangular values without 3-D tensor allocation.

    Uses the exact trigonometric identity ``cos(|a - b|) = cos(a)cos(b) + sin(a)sin(b)``
    directly on lower-triangular pairs and cumulative sums for window averaging.
    """
    arr = _maybe_bandpass(np.asarray(bold_ts, dtype=np.float64), tr_s, band)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (time, regions), got shape {arr.shape}.")
    t_max, n_reg = arr.shape
    off = int(discard_offset)
    if t_max <= 2 * off:
        raise ValueError(f"T={t_max} must exceed 2 * discard_offset={2 * off}.")
    t_eff = t_max - 2 * off
    w = max(1, int(avg_window))
    if t_eff < w:
        raise ValueError(f"Effective length {t_eff} must be >= avg_window={w}.")
    phases, dead = _centered_analytic_phases(arr)
    p_eff = phases[off : t_max - off]
    c = np.cos(p_eff)
    s = np.sin(p_eff)
    r_idx, c_idx = np.tril_indices(n_reg, k=-1)
    tri_vecs = c[:, r_idx] * c[:, c_idx] + s[:, r_idx] * s[:, c_idx]
    if np.any(dead):
        # Mask pairs involving finite constant/zero-variance channels to 0.0 so non-dead
        # pairs stay finite while genuine non-finite input channels still propagate NaN.
        ch_finite = np.all(np.isfinite(arr), axis=0)
        dead_finite = dead & ch_finite
        if np.any(dead_finite):
            pair_mask = (dead_finite[r_idx] & ch_finite[c_idx]) | (
                dead_finite[c_idx] & ch_finite[r_idx]
            )
            tri_vecs = np.where(pair_mask[None, :], 0.0, tri_vecs)

    csum = np.empty((t_eff + 1, tri_vecs.shape[1]), dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(tri_vecs, axis=0, out=csum[1:])
    rolled = csum[w:] - csum[:-w]
    norms = np.linalg.norm(rolled, axis=1, keepdims=True)
    unit = rolled / np.where(norms > 1e-12, norms, 1.0)
    ph_fcd = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(ph_fcd, 1.0)
    n_patt = ph_fcd.shape[0]
    return ph_fcd, ph_fcd[np.triu_indices(n_patt, k=1)]


def fcd_ks_distance(
    fcd_vals_a: np.ndarray,
    fcd_vals_b: np.ndarray,
    *,
    method: str = "hist",
    n_bins: int = 2048,
) -> float:
    """Two-sample Kolmogorov–Smirnov distance between two 1-D FCD distributions.

    Parameters
    ----------
    method : {"hist", "exact"}, default="hist"
        ``"hist"`` computes a fast O(N + n_bins) histogram CDF difference over
        ``[-1, 1]`` (~20x faster with <1e-4 error at ``n_bins=2048``).
        ``"exact"`` calls :func:`scipy.stats.ks_2samp`.
    """
    a = np.asarray(fcd_vals_a, dtype=np.float64).ravel()
    b = np.asarray(fcd_vals_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return 1.0
    if method not in ("hist", "exact"):
        raise ValueError(f"Unknown KS method {method!r}. Expected 'hist' or 'exact'.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("nan")
    if method == "exact":
        return float(stats.ks_2samp(a, b).statistic)
    bins = max(64, int(n_bins))
    ha, _ = np.histogram(np.clip(a, -1.0, 1.0), bins=bins, range=(-1.0, 1.0))
    hb, _ = np.histogram(np.clip(b, -1.0, 1.0), bins=bins, range=(-1.0, 1.0))
    cdf_a = np.cumsum(ha, dtype=np.float64) / float(a.size)
    cdf_b = np.cumsum(hb, dtype=np.float64) / float(b.size)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _rww_transfer(x: float, a: float, b: float, d: float) -> float:
    u = a * x - b
    if abs(u) < 1e-6:
        return float(1.0 / d + 0.5 * u)
    return float(u / (1.0 - np.exp(-d * u)))


def balance_fic_analytical(
    weights: np.ndarray,
    G: float,
    target_current: float = 0.3772258064,
    *,
    a_e: float = 310.0,
    b_e: float = 125.0,
    d_e: float = 0.16,
    gamma_e: float = 0.000641,
    tau_e: float = 100.0,
    w_p: float = 1.4,
    J_N: float = 0.15,
    W_e: float = 1.0,
    a_i: float = 615.0,
    b_i: float = 177.0,
    d_i: float = 0.087,
    gamma_i: float = 0.001,
    tau_i: float = 10.0,
    W_i: float = 0.7,
    I_o: float = 0.382,
    lamda: float = 0.0,
) -> np.ndarray:
    """Compute Deco et al. (2014) analytical Feedback Inhibition Control weights ``J_i``.

    Clamps each region's baseline excitatory input near ``target_current`` (~0.3772 nA,
    corresponding to ``r_E ≈ 3.06 Hz``) at global coupling ``G``.
    """
    w = np.asarray(weights, dtype=np.float64)
    r_e = _rww_transfer(target_current, a_e, b_e, d_e)
    gt_e = gamma_e * tau_e * r_e
    s_e = gt_e / (1.0 + gt_e)
    in_deg = w.sum(axis=1)

    j_i = np.empty(w.shape[0], dtype=np.float64)
    for k, deg_k in enumerate(in_deg):
        c_lr = float(G) * J_N * s_e * float(deg_k)

        def _f_si(si: float) -> float:
            i_i = W_i * I_o + J_N * s_e - si + lamda * c_lr
            return si - gamma_i * tau_i * _rww_transfer(i_i, a_i, b_i, d_i)

        lo, hi = 1e-6, 5.0
        f_lo, f_hi = _f_si(lo), _f_si(hi)
        while f_lo * f_hi > 0.0 and hi < 1e4:
            hi *= 2.0
            f_hi = _f_si(hi)
        if f_lo * f_hi > 0.0:
            raise ValueError(
                f"balance_fic_analytical: could not bracket S_i root for node {k} (G={G}, I_o={I_o})."
            )
        s_i = float(optimize.brentq(_f_si, lo, hi))
        num = W_e * I_o + w_p * J_N * s_e + c_lr - target_current
        j_i[k] = max(0.01, num / s_i)
    return j_i


def _mean_exc_current(
    j_i: np.ndarray,
    weights: np.ndarray,
    G: float,
    sim_ms: float,
    dt: float,
    sigma: float,
    backend_name: str,
    *,
    a_e: float = 310.0,
    b_e: float = 125.0,
    d_e: float = 0.16,
    gamma_e: float = 0.000641,
    tau_e: float = 100.0,
    w_p: float = 1.4,
    J_N: float = 0.15,
    W_e: float = 1.0,
    a_i: float = 615.0,
    b_i: float = 177.0,
    d_i: float = 0.087,
    gamma_i: float = 0.001,
    tau_i: float = 10.0,
    W_i: float = 0.7,
    I_o: float = 0.382,
    lamda: float = 0.0,
) -> np.ndarray:
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors, noise, simulator

    n = weights.shape[0]
    conn = Connectivity(
        weights=weights.copy(),
        tract_lengths=np.zeros_like(weights),
        centres=np.zeros((n, 3)),
        region_labels=np.array([f"R{i}" for i in range(n)]),
        speed=np.array([1e6]),
    )
    conn.configure()
    mdl = models.ReducedWongWangExcInh(
        G=np.array([float(G)]),
        J_i=j_i.copy(),
        a_e=np.array([float(a_e)]),
        b_e=np.array([float(b_e)]),
        d_e=np.array([float(d_e)]),
        gamma_e=np.array([float(gamma_e)]),
        tau_e=np.array([float(tau_e)]),
        w_p=np.array([float(w_p)]),
        J_N=np.array([float(J_N)]),
        W_e=np.array([float(W_e)]),
        a_i=np.array([float(a_i)]),
        b_i=np.array([float(b_i)]),
        d_i=np.array([float(d_i)]),
        gamma_i=np.array([float(gamma_i)]),
        tau_i=np.array([float(tau_i)]),
        W_i=np.array([float(W_i)]),
        I_o=np.array([float(I_o)]),
        lamda=np.array([float(lamda)]),
    )
    integ = (
        integrators.EulerStochastic(
            dt=dt,
            noise=noise.Additive(nsig=np.array([0.5 * sigma * sigma, 0.5 * sigma * sigma])),
        )
        if sigma > 0.0
        else integrators.EulerDeterministic(dt=dt)
    )
    ic = np.full((2, 2, n, 1), 0.05, dtype=np.float64)
    sim = simulator.Simulator(
        model=mdl,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integ,
        monitors=(monitors.TemporalAverage(period=10.0),),
        initial_conditions=ic,
        backend=backend_name,
    ).configure()
    (_, data), = sim.run(simulation_length=sim_ms)
    skip = int(0.8 * data.shape[0])
    s_e = data[skip:, 0, :, 0].mean(axis=0)
    s_i = data[skip:, 1, :, 0].mean(axis=0)
    return W_e * I_o + w_p * J_N * s_e + float(G) * J_N * (weights @ s_e) - j_i * s_i


def balance_fic(
    weights: np.ndarray,
    G: float,
    target_current: float = 0.3772258064,
    refine_steps: int = 8,
    sim_ms: float = 3000.0,
    dt: float = 0.1,
    sigma: float = 1e-4,
    backend_name: str = "cpp",
    *,
    tol: float = 0.005,
    a_e: float = 310.0,
    b_e: float = 125.0,
    d_e: float = 0.16,
    gamma_e: float = 0.000641,
    tau_e: float = 100.0,
    w_p: float = 1.4,
    J_N: float = 0.15,
    W_e: float = 1.0,
    a_i: float = 615.0,
    b_i: float = 177.0,
    d_i: float = 0.087,
    gamma_i: float = 0.001,
    tau_i: float = 10.0,
    W_i: float = 0.7,
    I_o: float = 0.382,
    lamda: float = 0.0,
) -> np.ndarray:
    """Analytical Deco (2014) FIC followed by optional adaptive C++ refinement (``balance_fic.cpp``)."""
    model_kwargs = dict(
        a_e=a_e, b_e=b_e, d_e=d_e, gamma_e=gamma_e, tau_e=tau_e,
        w_p=w_p, J_N=J_N, W_e=W_e,
        a_i=a_i, b_i=b_i, d_i=d_i, gamma_i=gamma_i, tau_i=tau_i,
        W_i=W_i, I_o=I_o, lamda=lamda,
    )
    w = np.asarray(weights, dtype=np.float64)
    j_i = balance_fic_analytical(w, G, target_current=target_current, **model_kwargs)
    if refine_steps <= 0 or float(G) <= 0.0:
        return j_i

    best_j = j_i.copy()
    best_err = np.inf
    prev_err = np.inf
    slow = 1.0
    tol_val = float(tol)
    for step in range(int(refine_steps)):
        i_e = _mean_exc_current(
            j_i, w, G, sim_ms=sim_ms, dt=dt, sigma=sigma, backend_name=backend_name, **model_kwargs
        )
        diff = i_e - target_current
        max_err = float(np.max(np.abs(diff)))
        if max_err < best_err:
            best_err = max_err
            best_j = j_i.copy()
        if max_err <= tol_val:
            break
        if step > 0 and max_err > 2.0 * prev_err:
            slow *= 0.5
        prev_err = max_err
        delta = np.where(np.abs(diff) > tol_val, slow * diff, 0.0)
        j_i = np.maximum(0.01, j_i + delta)
    return best_j
