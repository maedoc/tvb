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


def compute_fc(bold_ts: np.ndarray) -> np.ndarray:
    """Compute the ``(N, N)`` Pearson Functional Connectivity matrix from ``(T, N)`` BOLD data."""
    arr = np.asarray(bold_ts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("bold_ts must be a 2-D array of shape (T, N) with T >= 2.")
    std = np.std(arr, axis=0)
    valid = std > 1e-12
    fc = np.eye(arr.shape[1], dtype=np.float64)
    if np.count_nonzero(valid) >= 2:
        corr = np.corrcoef(arr[:, valid].T)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        fc[np.ix_(valid, valid)] = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(fc, 1.0)
    return fc


def compute_sw_fcd(
    bold_ts: np.ndarray,
    window_size: int = 30,
    window_step: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window FCD matrix and upper-triangular vector (``sw_fcd.cpp`` parity).

    Parameters
    ----------
    bold_ts : ndarray, shape (T, N)
        BOLD time series (samples × regions).
    window_size : int
        Sliding-window length in samples (inclusive span ``window_size + 1`` when available).
    window_step : int
        Step size between successive windows in samples.
    """
    arr = np.asarray(bold_ts, dtype=np.float64)
    t_max, n_reg = arr.shape
    span = min(int(window_size), max(2, t_max - 1))
    starts = list(range(0, max(1, t_max - span), max(1, int(window_step))))
    tril_idx = np.tril_indices(n_reg, k=-1)
    vecs = np.array([compute_fc(arr[t : t + span + 1])[tril_idx] for t in starts], dtype=np.float64)
    n_win = vecs.shape[0]
    if n_win < 2:
        mat = np.ones((n_win, n_win), dtype=np.float64)
        return mat, np.empty(0, dtype=np.float64)
    fcd = np.corrcoef(vecs)
    fcd = np.clip(np.nan_to_num(fcd, nan=0.0), -1.0, 1.0)
    np.fill_diagonal(fcd, 1.0)
    return fcd, fcd[np.triu_indices(n_win, k=1)]


def compute_phase_interaction_matrix(
    bold_ts: np.ndarray,
    discard_offset: int = 5,
) -> np.ndarray:
    """Compute Hilbert phase-interaction tensor ``(T_eff, N, N)`` (``phase_interaction_matrix.cpp``).

    Each entry is ``cos(|phi_i(t) - phi_j(t)|)`` computed from demeaned analytic signals.
    """
    arr = np.asarray(bold_ts, dtype=np.float64)
    t_max, _ = arr.shape
    off = int(discard_offset)
    if t_max <= 2 * off:
        raise ValueError(f"T={t_max} must exceed 2 * discard_offset={2 * off}.")
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    phases = np.angle(signal.hilbert(centered, axis=0))
    p_eff = phases[off : t_max - off]
    diff = np.abs(p_eff[:, :, None] - p_eff[:, None, :])
    diff = np.where(diff > np.pi, 2.0 * np.pi - diff, diff)
    return np.cos(diff)


def compute_ph_fcd(
    bold_ts: np.ndarray,
    discard_offset: int = 5,
    avg_window: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute phase-based FCD matrix and upper-triangular values (``ph_fcd.cpp`` parity)."""
    ph_mat = compute_phase_interaction_matrix(bold_ts, discard_offset=discard_offset)
    t_eff, n_reg, _ = ph_mat.shape
    w = max(1, int(avg_window))
    if t_eff < w:
        raise ValueError(f"Effective length {t_eff} must be >= avg_window={w}.")
    tril_idx = np.tril_indices(n_reg, k=-1)
    tri_vecs = ph_mat[:, tril_idx[0], tril_idx[1]]
    n_patt = t_eff - w + 1
    rolled = np.array([tri_vecs[t : t + w].sum(axis=0) for t in range(n_patt)], dtype=np.float64)
    norms = np.linalg.norm(rolled, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = rolled / norms
    ph_fcd = np.clip(unit @ unit.T, -1.0, 1.0)
    np.fill_diagonal(ph_fcd, 1.0)
    return ph_fcd, ph_fcd[np.triu_indices(n_patt, k=1)]


def fcd_ks_distance(fcd_vals_a: np.ndarray, fcd_vals_b: np.ndarray) -> float:
    """Two-sample Kolmogorov–Smirnov distance between two 1-D FCD distributions."""
    a = np.asarray(fcd_vals_a, dtype=np.float64).ravel()
    b = np.asarray(fcd_vals_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return 1.0
    return float(stats.ks_2samp(a, b).statistic)


def _rww_transfer(x: float, a: float, b: float, d: float) -> float:
    u = a * x - b
    if abs(u) < 1e-6:
        return 1.0 / d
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

        s_i = float(optimize.brentq(_f_si, 1e-6, 5.0))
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
    )
    integ = (
        integrators.EulerStochastic(
            dt=dt,
            noise=noise.Additive(nsig=np.array([0.5 * sigma * sigma, 0.5 * sigma * sigma, 0.0, 0.0])[:2]),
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
    return 0.382 + 1.4 * 0.15 * s_e + float(G) * 0.15 * (weights @ s_e) - j_i * s_i


def balance_fic(
    weights: np.ndarray,
    G: float,
    target_current: float = 0.3772258064,
    refine_steps: int = 8,
    sim_ms: float = 3000.0,
    dt: float = 0.1,
    sigma: float = 1e-4,
    backend_name: str = "cpp",
) -> np.ndarray:
    """Analytical Deco (2014) FIC followed by optional adaptive C++ refinement (``balance_fic.cpp``)."""
    w = np.asarray(weights, dtype=np.float64)
    j_i = balance_fic_analytical(w, G, target_current=target_current)
    if refine_steps <= 0 or float(G) <= 0.0:
        return j_i

    best_j = j_i.copy()
    best_err = np.inf
    prev_err = np.inf
    slow = 1.0
    for step in range(int(refine_steps)):
        i_e = _mean_exc_current(j_i, w, G, sim_ms=sim_ms, dt=dt, sigma=sigma, backend_name=backend_name)
        diff = i_e - target_current
        max_err = float(np.max(np.abs(diff)))
        if max_err < best_err:
            best_err = max_err
            best_j = j_i.copy()
        if max_err <= 0.005:
            break
        if step > 0 and max_err > 2.0 * prev_err:
            slow *= 0.5
        prev_err = max_err
        delta = np.sign(diff) * np.maximum(0.005, slow * np.abs(diff))
        j_i = np.maximum(0.01, j_i + delta)
    return best_j
