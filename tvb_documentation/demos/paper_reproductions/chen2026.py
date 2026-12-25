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
"""Chen et al. (2026) opposing EC/FC cortical gradients — ExprVm, mosaic, BPTT, theory.

Reference:
    Chen, X., Feng, Y., Yang, B., Li, S., & Zhou, D. (2026). A dynamical mechanism
    for opposing cortical gradients in resting-state functional and stimulation-derived
    effective connectomes. bioRxiv. https://doi.org/10.64898/2026.11.24.768811
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, optimize, stats

from tvb.analyzers import fcd as fcd_analyzer
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.fit import AdamWOptimizer, FitParameter, FitProblem, TrajectoryTarget
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

# 3T HCP Balloon-Windkessel readout constants (Chen et al. 2026 / Wang et al. 2019).
HCP_RHO = 0.34
HCP_V0 = 0.02
HCP_B0 = 3.0
HCP_R0 = 110.0
HCP_EPS = 0.47
HCP_TE = 0.0331
HCP_K1 = 4.3 * (28.265 * HCP_B0) * HCP_RHO * HCP_TE
HCP_K2 = HCP_EPS * HCP_R0 * HCP_RHO * HCP_TE
HCP_K3 = 1.0 - HCP_EPS

J_N_DEFAULT = 0.2609
TAU_S_DEFAULT = 0.1
GAMMA_DEFAULT = 0.641
A_ACT, B_ACT, D_ACT = 270.0, 108.0, 0.154


class HeterogeneousDecoBalloonExpr(models.Model):
    """Heterogeneous reduced Wong-Wang-Deco MFM with 3T BW BOLD and CCEP pulse.

    Compiled to C++ ``ExprVm`` bytecode. Relaxes regional recurrent strength
    ``w_i`` to negative values (net feedback inhibition / Global Balanced
    Amplification) and uses the piecewise quadratic/ReLU Abbott-Chance
    surrogate of Chen et al. (2026, Supp. Note 4).
    """

    w = NArray(default=np.array([-15.0]), domain=Range(lo=-250.0, hi=50.0))
    I_bg = NArray(default=np.array([0.8]), domain=Range(lo=-10.0, hi=10.0))
    G = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=20.0))
    J_N = NArray(default=np.array([J_N_DEFAULT]), domain=Range(lo=0.01, hi=2.0))
    tau_S = NArray(default=np.array([TAU_S_DEFAULT]), domain=Range(lo=0.01, hi=2.0))
    gamma = NArray(default=np.array([GAMMA_DEFAULT]), domain=Range(lo=0.05, hi=5.0))
    a_act = NArray(default=np.array([A_ACT]), domain=Range(lo=10.0, hi=1000.0))
    b_act = NArray(default=np.array([B_ACT]), domain=Range(lo=1.0, hi=500.0))
    d_act = NArray(default=np.array([D_ACT]), domain=Range(lo=0.01, hi=2.0))
    bw_kappa = NArray(default=np.array([0.65]), domain=Range(lo=0.05, hi=5.0))
    bw_gamma = NArray(default=np.array([0.41]), domain=Range(lo=0.05, hi=5.0))
    bw_tau = NArray(default=np.array([0.98]), domain=Range(lo=0.1, hi=10.0))
    bw_alpha = NArray(default=np.array([0.32]), domain=Range(lo=0.05, hi=1.0))
    bw_rho = NArray(default=np.array([HCP_RHO]), domain=Range(lo=0.05, hi=0.95))
    node_idx = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1000.0))
    stim_target = NArray(default=np.array([-1.0]), domain=Range(lo=-1.0, hi=1000.0))
    stim_onset_ms = NArray(default=np.array([250.0]), domain=Range(lo=0.0, hi=1e6))
    stim_amp = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
    dt_step_ms = NArray(default=np.array([0.5]), domain=Range(lo=0.01, hi=10.0))

    state_variables = ("S", "F_0", "F_1", "F_2", "F_3", "t_ms")
    _nvar = 6
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_sc",)
    parameter_names = (
        "w", "I_bg", "G", "J_N", "tau_S", "gamma", "a_act", "b_act", "d_act",
        "bw_kappa", "bw_gamma", "bw_tau", "bw_alpha", "bw_rho",
        "node_idx", "stim_target", "stim_onset_ms", "stim_amp", "dt_step_ms",
    )
    state_variable_range = Final(
        default={
            "S": np.array([0.0, 1.0]),
            "F_0": np.array([-2.0, 2.0]),
            "F_1": np.array([0.1, 4.0]),
            "F_2": np.array([0.1, 4.0]),
            "F_3": np.array([0.1, 4.0]),
            "t_ms": np.array([0.0, 1e6]),
        }
    )
    state_variable_boundaries = Final(
        default={
            "S": np.array([0.0, 1.0]),
            "F_1": np.array([1e-3, 20.0]),
            "F_2": np.array([1e-3, 20.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str,
        default=("S", "F_2", "F_3"),
        choices=("S", "F_0", "F_1", "F_2", "F_3", "t_ms"),
    )
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("x_tot", "J_N * (w * S + abs(G) * c_sc) + I_bg"),
            ("u_act", "a_act * x_tot - b_act"),
            ("du_safe", "where(abs(u_act) <= 0.1, 1.0, u_act)"),
            ("h_mid", "du_safe / (1.0 - exp(-clip(d_act * du_safe, -60.0, 60.0)))"),
            ("h_quad", "(d_act / 12.0) * u_act * u_act + 0.5 * u_act + 1.0 / d_act"),
            ("H_rate", "where(abs(u_act) <= 0.1, h_quad, where(abs(u_act) < 500.0, h_mid, max(0.0, u_act)))"),
            ("on_node", "(stim_target >= 0.0) and (abs(node_idx - stim_target) < 0.25)"),
            ("on_time", "(t_ms >= stim_onset_ms - 0.25) and (t_ms < stim_onset_ms + 0.25)"),
            ("pulse", "where(on_node and on_time, stim_amp / dt_step_ms, 0.0)"),
            ("f1_s", "max(F_1, 1e-3)"),
            ("f2_s", "max(F_2, 1e-3)"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S": "0.001 * (-S / tau_S + gamma * (1.0 - S) * H_rate) + pulse",
            "F_0": "0.001 * (S - bw_kappa * F_0 - bw_gamma * (F_1 - 1.0))",
            "F_1": "0.001 * F_0",
            "F_2": "(0.001 / bw_tau) * (F_1 - pow(f2_s, 1.0 / bw_alpha))",
            "F_3": "(0.001 / bw_tau) * ((f1_s / bw_rho) * (1.0 - pow(1.0 - bw_rho, 1.0 / f1_s)) - F_3 * pow(f2_s, 1.0 / bw_alpha - 1.0))",
            "t_ms": "1.0",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        s, f0, f1, f2, f3, t_ms = state_variables[:6]

        def _bp(val):
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim == 1 and s.ndim >= 2 and arr.size == s.shape[0]:
                return np.reshape(arr, (s.shape[0],) + (1,) * (s.ndim - 1))
            return arr

        c_sc = np.reshape(coupling[0], np.shape(s))
        w = _bp(self.w)
        i_bg = _bp(self.I_bg)
        g_val = _bp(self.G)
        j_n = _bp(self.J_N)
        tau_s = _bp(self.tau_S)
        gamma = _bp(self.gamma)
        a_act, b_act, d_act = _bp(self.a_act), _bp(self.b_act), _bp(self.d_act)
        bw_kappa, bw_gamma = _bp(self.bw_kappa), _bp(self.bw_gamma)
        bw_tau, bw_alpha, bw_rho = _bp(self.bw_tau), _bp(self.bw_alpha), _bp(self.bw_rho)
        node_idx = _bp(self.node_idx)
        stim_target = _bp(self.stim_target)
        stim_onset_ms = _bp(self.stim_onset_ms)
        stim_amp = _bp(self.stim_amp)
        dt_step_ms = _bp(self.dt_step_ms)

        x_tot = j_n * (w * s + np.abs(g_val) * c_sc) + i_bg
        u = a_act * x_tot - b_act
        du_safe = np.where(np.abs(u) <= 0.1, 1.0, u)
        h_mid = du_safe / (1.0 - np.exp(-np.clip(d_act * du_safe, -60.0, 60.0)))
        h_quad = (d_act / 12.0) * u * u + 0.5 * u + 1.0 / d_act
        h_rate = np.where(np.abs(u) <= 0.1, h_quad, np.where(np.abs(u) < 500.0, h_mid, np.maximum(0.0, u)))
        on_node = (stim_target >= 0.0) & (np.abs(node_idx - stim_target) < 0.25)
        on_time = (t_ms >= stim_onset_ms - 0.25) & (t_ms < stim_onset_ms + 0.25)
        pulse = np.where(on_node & on_time, stim_amp / dt_step_ms, 0.0)
        f1_s, f2_s = np.maximum(f1, 1e-3), np.maximum(f2, 1e-3)
        ds = 0.001 * (-s / tau_s + gamma * (1.0 - s) * h_rate) + pulse
        df0 = 0.001 * (s - bw_kappa * f0 - bw_gamma * (f1 - 1.0))
        df1 = 0.001 * f0
        df2 = (0.001 / bw_tau) * (f1 - np.power(f2_s, 1.0 / bw_alpha))
        df3 = (0.001 / bw_tau) * (
            (f1_s / bw_rho) * (1.0 - np.power(1.0 - bw_rho, 1.0 / f1_s))
            - f3 * np.power(f2_s, 1.0 / bw_alpha - 1.0)
        )
        return np.array([ds, df0, df1, df2, df3, np.ones_like(t_ms)])


def bold_3t_from_vq(f2: np.ndarray, f3: np.ndarray) -> np.ndarray:
    """Compute 3T HCP Balloon-Windkessel BOLD signal from ``(v=F_2, q=F_3)``."""
    v = np.maximum(f2, 1e-3)
    return HCP_V0 * (HCP_K1 * (1.0 - f3) + HCP_K2 * (1.0 - f3 / v) + HCP_K3 * (1.0 - v))


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if np.sum(m) < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(stats.pearsonr(a[m], b[m]).statistic)


def node_strength(mat: np.ndarray, mask_ref: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``(NS_efferent, NS_afferent)`` matching Eqs. (1)-(4) of Chen et al. (2026)."""
    work = np.asarray(mat, dtype=np.float64).copy()
    if mask_ref is not None:
        work = np.where(np.isnan(mask_ref), np.nan, work)
    np.fill_diagonal(work, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ns_eff = np.nanmean(work, axis=-2)
        ns_aff = np.nanmean(work, axis=-1)
    return ns_eff, ns_aff


def normalize_ec_offdiag(ec: np.ndarray) -> np.ndarray:
    """Mask diagonal and apply off-diagonal ``(EC - min) / max`` normalization."""
    out = np.asarray(ec, dtype=np.float64).copy()
    np.fill_diagonal(out, np.nan)
    lo = float(np.nanmin(out))
    hi = float(np.nanmax(out))
    return (out - lo) / (hi + 1e-12)


def _abbott_chance_and_deriv(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Piecewise quadratic/ReLU surrogate Abbott-Chance ``H(x)`` and ``H'(x)``."""
    u = A_ACT * x - B_ACT
    u_safe = np.where(np.abs(u) <= 0.1, 1.0, u)
    e_neg = np.exp(-np.clip(D_ACT * u_safe, -60.0, 60.0))
    h_mid = u_safe / (1.0 - e_neg)
    h_quad = (D_ACT / 12.0) * u * u + 0.5 * u + 1.0 / D_ACT
    h_val = np.where(np.abs(u) <= 0.1, h_quad, np.where(np.abs(u) < 500.0, h_mid, np.maximum(0.0, u)))

    e_expm1 = np.expm1(np.clip(D_ACT * u_safe, -60.0, 60.0))
    e_safe = np.where(np.abs(e_expm1) < 1e-12, 1.0, e_expm1)
    dh_mid = 1.0 + (1.0 - D_ACT * u_safe) / e_safe - (D_ACT * u_safe) / (e_safe * e_safe)
    dh_quad = (D_ACT / 6.0) * u + 0.5
    dh_out = np.where(u >= 0.0, 1.0, 0.0)
    dh_du = np.where(np.abs(u) <= 0.1, dh_quad, np.where(np.abs(u) < 500.0, dh_mid, dh_out))
    return h_val, A_ACT * dh_du


def _deco_drift_and_jac(s: np.ndarray, sc: np.ndarray, g_val: float, w: np.ndarray, i_bg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = J_N_DEFAULT * (w * s + abs(g_val) * (s @ sc)) + i_bg
    h_val, hp_val = _abbott_chance_and_deriv(x)
    drift = -s / TAU_S_DEFAULT + GAMMA_DEFAULT * (1.0 - s) * h_val
    gain = GAMMA_DEFAULT * (1.0 - s) * hp_val * J_N_DEFAULT
    jac = gain[:, None] * (abs(g_val) * sc.T)
    diag = -1.0 / TAU_S_DEFAULT - GAMMA_DEFAULT * h_val + gain * w
    np.fill_diagonal(jac, jac.diagonal() + diag)
    return drift, jac


def solve_steady_state(
    sc: np.ndarray, g_val: float, w: np.ndarray, i_bg: np.ndarray, s_init: float | np.ndarray = 1.0
) -> np.ndarray:
    """Solve deterministic equilibrium ``S*`` in ``[0, 1]`` for heterogeneous Deco MFM."""
    n = sc.shape[0]
    s = np.broadcast_to(np.asarray(s_init, dtype=np.float64), (n,)).copy()
    w_arr = np.broadcast_to(np.asarray(w, dtype=np.float64), (n,))
    i_arr = np.broadcast_to(np.asarray(i_bg, dtype=np.float64), (n,))
    # Euler relaxation warm-up (2 s at 0.5 ms) selects the exact basin from s_init.
    dt = 0.0005
    for _ in range(4000):
        dr, _ = _deco_drift_and_jac(s, sc, g_val, w_arr, i_arr)
        s = np.clip(s + dt * dr, 0.0, 1.0)
    dr, _ = _deco_drift_and_jac(s, sc, g_val, w_arr, i_arr)
    if np.max(np.abs(dr)) > 1e-8:
        sol = optimize.root(
            lambda z: _deco_drift_and_jac(np.clip(z, 0.0, 1.0), sc, g_val, w_arr, i_arr)[0],
            s,
            jac=lambda z: _deco_drift_and_jac(np.clip(z, 0.0, 1.0), sc, g_val, w_arr, i_arr)[1],
            tol=1e-10,
        )
        if sol.success:
            s = np.clip(sol.x, 0.0, 1.0)
    return s


def analytical_ec_fc(
    sc: np.ndarray, g_val: float, w: np.ndarray, i_bg: np.ndarray, sigma: np.ndarray | float, s_star: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute linearized ``(EC_raw, FC, max_eig_real)`` around ``s_star``."""
    n = sc.shape[0]
    w_arr = np.broadcast_to(np.asarray(w, dtype=np.float64), (n,))
    i_arr = np.broadcast_to(np.asarray(i_bg, dtype=np.float64), (n,))
    sig_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,))
    _, jac = _deco_drift_and_jac(s_star, sc, g_val, w_arr, i_arr)
    max_eig = float(np.max(np.real(np.linalg.eigvals(jac))))
    if max_eig >= -1e-9:
        return np.full((n, n), np.nan), np.full((n, n), np.nan), max_eig
    ec_raw = linalg.solve(jac, -np.eye(n))
    q_cov = np.diag(sig_arr ** 2)
    p_cov = linalg.solve_continuous_lyapunov(jac, -q_cov)
    p_cov = 0.5 * (p_cov + p_cov.T)
    std = np.sqrt(np.maximum(np.diag(p_cov), 1e-18))
    fc = p_cov / np.outer(std, std)
    np.fill_diagonal(fc, np.nan)
    return ec_raw, fc, max_eig


def _make_deco_mosaic(
    sc: np.ndarray,
    g_val: float,
    w: np.ndarray,
    i_bg: np.ndarray,
    dt: float = 0.5,
    tavg_period: float = 0.5,
    voi: Tuple[str, ...] = ("S",),
    sigma: np.ndarray | None = None,
    seed: int = 42,
    stim_target: float = -1.0,
    stim_onset_ms: float = 250.0,
) -> NetworkSet:
    n = sc.shape[0]
    model = HeterogeneousDecoBalloonExpr(
        G=np.array([float(g_val)]),
        w=np.broadcast_to(np.asarray(w, dtype=np.float64), (n,)).copy(),
        I_bg=np.broadcast_to(np.asarray(i_bg, dtype=np.float64), (n,)).copy(),
        node_idx=np.arange(n, dtype=np.float64),
        stim_target=np.array([float(stim_target)]),
        stim_onset_ms=np.array([float(stim_onset_ms)]),
        dt_step_ms=np.array([float(dt)]),
        variables_of_interest=voi,
    )
    if sigma is None:
        scheme = integrators.EulerDeterministic(dt=dt)
    else:
        sig_arr = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (n,))
        # Match BrainPy sigma_i * sqrt(dt_sec) with dt_sec = 0.001 * dt_ms.
        nsig = np.zeros((6, n, 1), dtype=np.float64)
        nsig[0, :, 0] = 0.0005 * (sig_arr ** 2)
        nz = integrators.noise.Additive(
            nsig=nsig, noise_seed=seed, random_stream=np.random.RandomState(seed)
        )
        scheme = integrators.EulerStochastic(dt=dt, noise=nz)
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=scheme,
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    # Match DecoModel's S @ sc convention: TVB weights[i, j] sums over j into i, so pass sc.T.
    sn.projections = [intra(sn, "S", "S", weights=sc.T, coupling=Linear(a=1.0))]
    return NetworkSet(subnets=[sn]).configure()


def _make_ic(s_vec: np.ndarray, t_ms: float = 0.0) -> np.ndarray:
    n = len(s_vec)
    ic = np.zeros((6, n, 1), dtype=np.float32)
    ic[0, :, 0] = np.clip(s_vec, 0.0, 1.0)
    ic[2:5, :, 0] = 1.0
    ic[5, :, 0] = t_ms
    return ic


def simulate_ec_tvb(
    sc: np.ndarray, g_val: float, w: np.ndarray, i_bg: np.ndarray, s_init: float = 1.0, dt: float = 0.5
) -> Dict[str, np.ndarray]:
    """Run all 68 single-pulse CCEP trials via compiled C++ ``backend.sweep``."""
    n = sc.shape[0]
    ns_warm = _make_deco_mosaic(sc, g_val, w, i_bg, dt=dt, tavg_period=50.0, voi=("S",))
    sim_w = Simulator(nets=ns_warm, simulation_length=2500.0, backend="cpp").configure()
    sim_w.run(initial_conditions=[_make_ic(np.full(n, s_init))])
    s_star = sim_w.local_results["ctx"][0][1][-1, 0, :, 0].astype(np.float64)

    ns = _make_deco_mosaic(sc, g_val, w, i_bg, dt=dt, tavg_period=dt, voi=("S",), stim_target=0.0)
    nstep = int(round(500.0 / dt))
    sw = backend.sweep(
        ns,
        nstep,
        params={"model.stim_target": np.arange(n, dtype=np.float64)},
        grid=False,
        initial_states=[_make_ic(s_star, t_ms=0.0)],
        n_workers=8,
        device="cpu",
    )
    traces = sw.tavg["ctx"][:, :, 0, :, 0].astype(np.float64)  # (N_stim, T, N_rec)
    ts_ms = np.arange(traces.shape[1]) * dt - 250.0
    pre = (ts_ms >= -200.0) & (ts_ms < -10.0)
    post = (ts_ms > 10.0) & (ts_ms <= 200.0)
    ec_raw = (traces[:, post, :].mean(axis=1) - traces[:, pre, :].mean(axis=1)).T
    ec_norm = normalize_ec_offdiag(ec_raw)
    return {
        "s_star": s_star,
        "ec_raw": ec_raw,
        "ec_norm": ec_norm,
        "ts_ms": ts_ms,
        "example_traces": traces[0],
        "backend": sim_w.backend,
    }


def simulate_fc_tvb(
    sc: np.ndarray,
    g_val: float,
    w: np.ndarray,
    i_bg: np.ndarray,
    sigma: np.ndarray,
    s_star: np.ndarray,
    sim_len_ms: float = 120000.0,
    burn_ms: float = 20000.0,
    dt: float = 0.5,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run stochastic resting-state simulation on C++ ``mosaic`` returning neural & BOLD FC."""
    ns = _make_deco_mosaic(
        sc, g_val, w, i_bg, dt=dt, tavg_period=50.0, voi=("S", "F_2", "F_3"), sigma=sigma, seed=seed
    )
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[_make_ic(s_star, t_ms=0.0)])
    t_ms, y = sim.local_results["ctx"][0]
    keep = t_ms >= burn_ms
    s_ts = y[keep, 0, :, 0].astype(np.float64)
    bold_ts = bold_3t_from_vq(y[keep, 1, :, 0].astype(np.float64), y[keep, 2, :, 0].astype(np.float64))
    fc_n = fcd_analyzer.compute_fc(s_ts, method="pearson", diag=np.nan)
    fc_b = fcd_analyzer.compute_fc(bold_ts, method="pearson", diag=np.nan)
    return {
        "t_s": t_ms[keep] / 1000.0,
        "s_ts": s_ts,
        "bold_ts": bold_ts,
        "fc_neural": np.nan_to_num(fc_n, nan=0.0),
        "fc_bold": np.nan_to_num(fc_b, nan=0.0),
        "backend": sim.backend,
    }


def run_optimal_tvb_verification(data: Dict[str, object]) -> Dict[str, object]:
    """Verify the optimal trained model (idx=13) live on TVB C++ ExprVm + mosaic."""
    k = int(data["opt_idx"])
    ec_res = simulate_ec_tvb(data["sc"], data["G_26"][k], data["w_26"][k], data["I_26"][k], s_init=1.0)
    fc_res = simulate_fc_tvb(
        data["sc"], data["G_26"][k], data["w_26"][k], data["I_26"][k], data["sigma_26"][k],
        ec_res["s_star"], sim_len_ms=420000.0, burn_ms=60000.0, dt=0.5, seed=42,
    )
    m_ec = ~np.isnan(data["emp_ec"])
    iu = np.triu_indices(68, k=1)
    r_ec = float(stats.pearsonr(ec_res["ec_norm"][m_ec], data["emp_ec"][m_ec]).statistic)
    r_fc_b = float(stats.pearsonr(fc_res["fc_bold"][iu], data["emp_fc"][iu]).statistic)
    r_fc_n = float(stats.pearsonr(fc_res["fc_neural"][iu], data["emp_fc"][iu]).statistic)
    return {"ec": ec_res, "fc": fc_res, "r_ec": r_ec, "r_fc_bold": r_fc_b, "r_fc_neural": r_fc_n}


def run_tvb_bptt_recovery_demo(sc_68: np.ndarray, n_nodes: int = 12, n_iters: int = 60) -> Dict[str, object]:
    """Demonstrate TVB C++ reverse-mode BPTT recovering regional ``w_i`` (Supp. Figs. S7-S8)."""
    sc_sub = sc_68[:n_nodes, :n_nodes].copy()
    sc_sub = sc_sub / max(sc_sub.max(), 1e-12)
    rng = np.random.default_rng(7)
    w_true = -16.0 + rng.normal(0.0, 5.0, size=n_nodes)
    i_fixed = np.full(n_nodes, 1.0)
    ns_true = _make_deco_mosaic(
        sc_sub, 1.2, w_true, i_fixed, dt=0.5, tavg_period=0.5, voi=("S",),
        stim_target=0.0, stim_onset_ms=10.0,
    )
    x0 = [_make_ic(np.full(n_nodes, 0.25), t_ms=0.0)]
    sim_t = Simulator(nets=ns_true, simulation_length=80.0, backend="cpp").configure()
    sim_t.run(initial_conditions=x0)
    y_true = sim_t.local_results["ctx"][0][1].astype(np.float32)

    ns_init = _make_deco_mosaic(
        sc_sub, 1.2, np.full(n_nodes, -16.0), i_fixed, dt=0.5, tavg_period=0.5, voi=("S",),
        stim_target=0.0, stim_onset_ms=10.0,
    )
    prob = FitProblem(
        ns_init,
        targets=[TrajectoryTarget(y_true)],
        params=[FitParameter("model.w", per_node=True, bounds=(-60.0, 5.0))],
        n_steps=y_true.shape[0],
        initial_states=x0,
    )
    opt = AdamWOptimizer(lr=0.25, weight_decay=0.0)
    res = opt.run(prob, n_steps=n_iters)
    w_est = np.asarray(res.params["model.w"], dtype=np.float64).ravel()
    r_rec = float(stats.pearsonr(w_true, w_est).statistic)
    return {
        "w_true": w_true,
        "w_est": w_est,
        "r_recovery": r_rec,
        "loss_history": np.asarray(res.history_loss, dtype=np.float64),
    }


def compute_analytical_theory(data: Dict[str, object]) -> Dict[str, object]:
    """Evaluate linearized EC/FC across all 26 retained models (Fig. 7A-F)."""
    sc, emp_ec = data["sc"], data["emp_ec"]
    n_cases = 26
    ec_anal = np.full((n_cases, 68, 68), np.nan)
    fc_het = np.full((n_cases, 68, 68), np.nan)
    fc_hom = np.full((n_cases, 68, 68), np.nan)
    r_ec_sim, r_fcb_sim, r_fcn_sim = np.full(n_cases, np.nan), np.full(n_cases, np.nan), np.full(n_cases, np.nan)
    r_aff_hom, r_aff_het = np.full(n_cases, np.nan), np.full(n_cases, np.nan)
    r_eff_hom, r_eff_het = np.full(n_cases, np.nan), np.full(n_cases, np.nan)
    r_edg_hom, r_edg_het = np.full(n_cases, np.nan), np.full(n_cases, np.nan)
    iu = np.triu_indices(68, k=1)
    off = ~np.eye(68, dtype=bool)
    for k in range(n_cases):
        s_star = solve_steady_state(sc, data["G_26"][k], data["w_26"][k], data["I_26"][k], s_init=1.0)
        ec_r, fc_h, eig = analytical_ec_fc(sc, data["G_26"][k], data["w_26"][k], data["I_26"][k], data["sigma_26"][k], s_star)
        if eig >= -1e-9:
            continue
        _, fc_u, _ = analytical_ec_fc(sc, data["G_26"][k], data["w_26"][k], data["I_26"][k], 1.0, s_star)
        ec_n = normalize_ec_offdiag(ec_r)
        ec_anal[k], fc_het[k], fc_hom[k] = ec_n, fc_h, fc_u
        sim_ec_n = normalize_ec_offdiag(data["ecs_26"][k])
        r_ec_sim[k] = stats.pearsonr(ec_n[off], sim_ec_n[off]).statistic
        r_fcb_sim[k] = stats.pearsonr(fc_h[iu], data["fcs_bold_26"][k][iu]).statistic
        r_fcn_sim[k] = stats.pearsonr(fc_h[iu], data["fcs_neural_26"][k][iu]).statistic
        ne_e, na_e = node_strength(ec_n)
        _, na_h = node_strength(fc_h)
        _, na_u = node_strength(fc_u)
        r_aff_hom[k] = stats.pearsonr(na_e, na_u).statistic
        r_aff_het[k] = stats.pearsonr(na_e, na_h).statistic
        r_eff_hom[k] = stats.pearsonr(ne_e, na_u).statistic
        r_eff_het[k] = stats.pearsonr(ne_e, na_h).statistic
        r_edg_hom[k] = stats.pearsonr(ec_n[off], fc_u[off]).statistic
        r_edg_het[k] = stats.pearsonr(ec_n[off], fc_h[off]).statistic
    return {
        "ec_anal": ec_anal, "fc_het": fc_het, "fc_hom": fc_hom,
        "r_ec_sim": r_ec_sim, "r_fcb_sim": r_fcb_sim, "r_fcn_sim": r_fcn_sim,
        "r_aff_hom": r_aff_hom, "r_aff_het": r_aff_het,
        "r_eff_hom": r_eff_hom, "r_eff_het": r_eff_het,
        "r_edg_hom": r_edg_hom, "r_edg_het": r_edg_het,
        "emp_ec": emp_ec,
        "opt_idx": int(data["opt_idx"]),
    }


def run_toy_50node_model(seed: int = 42) -> Dict[str, np.ndarray]:
    """Exact 50-node symmetric toy network illustrating Fig. 7G-J."""
    rng = np.random.default_rng(seed)
    n = 50
    sc = np.zeros((n, n), dtype=np.float64)
    w_raw = rng.uniform(0.75, 1.25, size=(n, n))
    sc = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(sc, 0.0)
    sc[0, 49] = sc[49, 0] = 0.0

    g0 = 0.66
    w0 = np.full(n, -31.80)
    i0 = np.full(n, 0.40)
    sig0 = np.full(n, 1.00)
    s_star = solve_steady_state(sc, g0, w0, i0, s_init=0.5)
    ec0, fc0, _ = analytical_ec_fc(sc, g0, w0, i0, sig0, s_star)

    # Step 1: alter recurrence at nodes 1 & 50 with equilibrium-preserving I compensation.
    w1 = w0.copy()
    w1[0] -= 7.50
    w1[49] += 4.75
    i1 = i0 - J_N_DEFAULT * s_star * (w1 - w0)
    ec1, fc1, _ = analytical_ec_fc(sc, g0, w1, i1, sig0, s_star)

    # Step 2: alter intrinsic noise at nodes 1 & 50 (leaves EC unchanged).
    sig2 = sig0.copy()
    sig2[0] -= 0.15
    sig2[49] += 0.20
    ec2, fc2, _ = analytical_ec_fc(sc, g0, w1, i1, sig2, s_star)
    return {
        "sc": sc, "s_star": s_star,
        "ec_steps": [ec0, ec1, ec2],
        "fc_steps": [fc0, fc1, fc2],
    }


def _eval_homo_point(
    sc: np.ndarray, emp_ec: np.ndarray, emp_fc: np.ndarray, g_val: float, w_val: float, i_val: float,
) -> Tuple[float, float, float, float]:
    m_ec = ~np.isnan(emp_ec)
    iu = np.triu_indices(sc.shape[0], k=1)
    s_star = solve_steady_state(sc, g_val, w_val, i_val, s_init=1.0)
    ec_r, fc_u, eig = analytical_ec_fc(sc, g_val, w_val, i_val, 1.0, s_star)
    if eig >= -1e-9:
        return np.nan, np.nan, np.nan, np.nan
    ec_n = normalize_ec_offdiag(ec_r)
    r_ec = float(stats.pearsonr(ec_n[m_ec], emp_ec[m_ec]).statistic)
    r_fc = float(stats.pearsonr(fc_u[iu], emp_fc[iu]).statistic)
    _, na_e = node_strength(ec_n, emp_ec)
    _, na_f = node_strength(fc_u)
    r_ns = _safe_pearson(na_e, na_f)
    return r_ec, r_fc, r_ns, eig


def _run_gradient_perturbation(sc: np.ndarray, seeds_p: np.ndarray, n_steps: int = 10) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(12)
    h_vec = rng.normal(size=sc.shape[0])
    h_vec = (h_vec - h_vec.mean()) / h_vec.std()
    r_eff_tr = np.full((len(seeds_p), n_steps), np.nan)
    r_aff_tr = np.full((len(seeds_p), n_steps), np.nan)
    r_fc_tr = np.full((len(seeds_p), n_steps), np.nan)
    for si, (g_v, w_v, i_v) in enumerate(seeds_p):
        for st in range(1, n_steps + 1):
            frac = st / n_steps
            w_p = w_v + 8.0 * frac * h_vec
            i_p = i_v - 1.0 * frac * h_vec
            sig_p = np.maximum(1.0 + 1.0 * frac * h_vec, 0.05)
            s_st = solve_steady_state(sc, g_v, w_p, i_p, s_init=0.5)
            ec_p, fc_p, eig = analytical_ec_fc(sc, g_v, w_p, i_p, sig_p, s_st)
            if eig >= -1e-9:
                continue
            ne_e, na_e = node_strength(normalize_ec_offdiag(ec_p))
            _, na_f = node_strength(fc_p)
            r_eff_tr[si, st - 1] = _safe_pearson(h_vec, ne_e)
            r_aff_tr[si, st - 1] = _safe_pearson(h_vec, na_e)
            r_fc_tr[si, st - 1] = _safe_pearson(h_vec, na_f)
    return {"h_vec": h_vec, "seeds": seeds_p, "r_eff": r_eff_tr, "r_aff": r_aff_tr, "r_fc": r_fc_tr}


def run_homogeneous_and_perturbation_study(data: Dict[str, object]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate homogeneous parameter grid (Supp. S12) & 10-step gradient perturbation (Fig. 8, S19)."""
    sc, emp_ec, emp_fc = data["sc"], data["emp_ec"], data["emp_fc"]
    gs = np.linspace(0.4, 6.0, 9)
    ws = np.linspace(-100.0, -5.0, 10)
    is_ = np.array([0.5, 1.5, 3.0])
    recs, rfcs, rnss, params = [], [], [], []
    for g_v in gs:
        for w_v in ws:
            for i_v in is_:
                r_e, r_f, r_n, _ = _eval_homo_point(sc, emp_ec, emp_fc, float(g_v), float(w_v), float(i_v))
                if np.isfinite(r_e) and np.isfinite(r_f):
                    recs.append(r_e); rfcs.append(r_f); rnss.append(r_n); params.append((g_v, w_v, i_v))
    recs_a, rfcs_a, rnss_a, params_a = np.array(recs), np.array(rfcs), np.array(rnss), np.array(params)
    retained = (recs_a > 0.35) & (rfcs_a > 0.35)
    if retained.sum() < 5:
        retained = np.argsort(-(recs_a + rfcs_a))[:20]
    homo = {"params": params_a, "r_ec": recs_a, "r_fc": rfcs_a, "r_ns": rnss_a, "retained": retained}
    pert = _run_gradient_perturbation(sc, params_a[retained][:24])
    return homo, pert


def run_multistability_check(data: Dict[str, object], n_models: int = 26) -> Dict[str, np.ndarray]:
    """Compare noise-free equilibrium trajectories from S(0)=0.01 vs S(0)=0.99 (Supp. S18)."""
    sc = data["sc"]
    pick = np.linspace(0, 25, n_models, dtype=int) if n_models < 26 else np.arange(26, dtype=int)
    s_low, s_high = [], []
    for k in pick:
        s_low.append(solve_steady_state(sc, data["G_26"][k], data["w_26"][k], data["I_26"][k], s_init=0.01))
        s_high.append(solve_steady_state(sc, data["G_26"][k], data["w_26"][k], data["I_26"][k], s_init=0.99))
    return {"indices": pick, "s_low": np.array(s_low), "s_high": np.array(s_high)}


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "p=n/a"
    return "p<1e-3" if p < 1e-3 else f"p={p:.3f}"


def _add_lr_ap_cues(ax: plt.Axes, centres: np.ndarray | None = None) -> None:
    """Pad axial scatter limits and place L/R/A/P orientation cues outside outer dots."""
    if centres is not None:
        x_lo, x_hi = float(centres[:, 0].min()), float(centres[:, 0].max())
        y_lo, y_hi = float(centres[:, 1].min()), float(centres[:, 1].max())
        px = 0.16 * max(x_hi - x_lo, 1.0)
        py = 0.16 * max(y_hi - y_lo, 1.0)
        ax.set_xlim(x_lo - px, x_hi + px)
        ax.set_ylim(y_lo - py, y_hi + py)
    ax.text(0.01, 0.50, "L", transform=ax.transAxes, fontsize=7.5, color="#444", ha="left", va="center", fontweight="bold")
    ax.text(0.99, 0.50, "R", transform=ax.transAxes, fontsize=7.5, color="#444", ha="right", va="center", fontweight="bold")
    ax.text(0.50, 0.99, "A", transform=ax.transAxes, fontsize=7.5, color="#444", ha="center", va="top", fontweight="bold")
    ax.text(0.50, 0.01, "P", transform=ax.transAxes, fontsize=7.5, color="#444", ha="center", va="bottom", fontweight="bold")


def _add_reg_scatter(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str, label: str = "", alpha: float = 0.45, ms: float = 8) -> Tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[m], y[m]
    ax.scatter(xv, yv, s=ms, color=color, alpha=alpha, edgecolors="none", label=label or None)
    sl, ic, r, p, _ = stats.linregress(xv, yv)
    xg = np.linspace(xv.min(), xv.max(), 100)
    ax.plot(xg, sl * xg + ic, color=color, lw=1.6)
    return float(r), float(p)


def plot_fig1_empirical_edges(data: Dict[str, object]) -> plt.Figure:
    """Fig. 1A-C: Edge-level relationships among empirical SC, EC, and FC."""
    sc, ec, fc = data["sc"], data["emp_ec"], data["emp_fc"]
    off = ~np.eye(68, dtype=bool)
    triu = np.triu(np.ones((68, 68), dtype=bool), k=1)
    fig, axes = plt.subplots(1, 5, figsize=(14.0, 3.3), gridspec_kw={"width_ratios": [1, 2.2, 1, 2.2, 2.2]})
    m_ec = off & np.isfinite(ec)
    m_fc = triu & np.isfinite(fc)
    for ax_b, ax_s, vals, mask, name in ((axes[0], axes[1], ec, m_ec, "EC"), (axes[2], axes[3], fc, m_fc, "FC")):
        g0 = vals[mask & (sc == 0)]
        g1 = vals[mask & (sc > 0)]
        bp = ax_b.boxplot([g0, g1], tick_labels=["SC=0", "SC>0"], patch_artist=True, widths=0.55)
        bp["boxes"][0].set_facecolor("#4c72b0"); bp["boxes"][1].set_facecolor("#dd8452")
        ax_b.set_ylabel(name); ax_b.set_title(f"{name} by SC", fontweight="bold")
        r1, p1 = _add_reg_scatter(ax_s, sc[mask & (sc > 0)], vals[mask & (sc > 0)], "#dd8452", "SC>0")
        ax_s.scatter(sc[mask & (sc == 0)], vals[mask & (sc == 0)], s=6, color="#4c72b0", alpha=0.25, label="SC=0")
        r_all, p_all = stats.pearsonr(sc[mask], vals[mask])
        sl, ic = np.polyfit(sc[mask], vals[mask], 1)
        ax_s.plot([0, 1], [ic, sl + ic], color="#555", lw=1.4, label=f"all r={r_all:.3f} ({_fmt_p(p_all)})")
        ax_s.set_xlabel("SC"); ax_s.set_ylabel(name); ax_s.legend(frameon=False, fontsize=6.8)
        ax_s.set_title(f"{name} vs SC (conn r={r1:.3f}, {_fmt_p(p1)})", fontsize=9.2, fontweight="bold")

    m_both = off & np.isfinite(ec) & np.isfinite(fc)
    _add_reg_scatter(axes[4], ec[m_both & (sc == 0)], fc[m_both & (sc == 0)], "#4c72b0", "SC=0", alpha=0.3)
    _add_reg_scatter(axes[4], ec[m_both & (sc > 0)], fc[m_both & (sc > 0)], "#dd8452", "SC>0", alpha=0.35)
    r_ef, p_ef = stats.pearsonr(ec[m_both], fc[m_both])
    axes[4].set_xlabel("EC"); axes[4].set_ylabel("FC")
    axes[4].set_title(f"C  FC vs EC (r={r_ef:.3f}, {_fmt_p(p_ef)})", fontsize=9.2, fontweight="bold"); axes[4].legend(frameon=False, fontsize=7)
    fig.suptitle("Chen et al. (2026) Fig. 1 — Edge-Level Empirical SC, EC, and FC", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig2_empirical_hierarchy(data: Dict[str, object]) -> plt.Figure:
    """Fig. 2A-E: Cortical maps, correlation heatmap, and opposing NS vs hierarchy."""
    sc, ec, fc = data["sc"], data["emp_ec"], data["emp_fc"]
    centres, hier, hids = data["centres"], data["hierarchy"], data["hierarchy_ids"]
    _, ns_sc = node_strength(sc)
    _, ns_fc = node_strength(fc)
    ns_ece, ns_eca = node_strength(ec)
    sst = hier[:, hids.index("SST")]
    fig = plt.figure(figsize=(13.6, 7.6))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.34)
    maps = [
        (ns_sc, "SC NS"), (ns_fc, "FC NS"),
        (ns_ece, "EC NS (eff.)"), (ns_eca, "EC NS (aff.)"),
    ]
    for col, (vals, title) in enumerate(maps):
        ax = fig.add_subplot(gs[0, col])
        mu, sd = float(np.nanmean(vals)), float(np.nanstd(vals))
        sc_p = ax.scatter(centres[:, 0], centres[:, 1], c=vals, cmap="cool", vmin=mu - 2 * sd, vmax=mu + 2 * sd, s=55, edgecolors="#222", lw=0.3)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontweight="bold")
        _add_lr_ap_cues(ax, centres)
        fig.colorbar(sc_p, ax=ax, shrink=0.72)

    # Correlation matrix (Fig. 2C)
    ax_c = fig.add_subplot(gs[1, 0:2])
    cols = [("SC NS", ns_sc), ("FC NS", ns_fc), ("EC eff.", ns_ece), ("EC aff.", ns_eca)]
    rows = [("T1w/T2w", hier[:, 0]), ("PV", hier[:, 1]), ("SST", hier[:, 2]), ("FC NS", ns_fc), ("EC aff.", ns_eca)]
    mat = np.array([[_safe_pearson(rv, cv) for _, cv in cols] for _, rv in rows])
    im = ax_c.imshow(mat, cmap="coolwarm", vmin=-0.9, vmax=0.9, aspect="auto")
    ax_c.set_xticks(range(len(cols))); ax_c.set_xticklabels([c[0] for c in cols], fontsize=8)
    ax_c.set_yticks(range(len(rows))); ax_c.set_yticklabels([r[0] for r in rows], fontsize=8)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax_c.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(mat[i, j]) > 0.55 else "black")
    ax_c.set_title("C  NS vs Cortical Hierarchy (Pearson r)", fontweight="bold")
    fig.colorbar(im, ax=ax_c, shrink=0.88)

    ax_d = fig.add_subplot(gs[1, 2])
    r_d, p_d = _add_reg_scatter(ax_d, ns_eca, ns_fc, "#1f77b4", alpha=0.8, ms=22)
    ax_d.set_xlabel("EC NS (aff.)"); ax_d.set_ylabel("FC NS")
    ax_d.set_title(f"D  EC vs FC NS (r={r_d:.3f}, {_fmt_p(p_d)})", fontsize=9.2, fontweight="bold")

    ax_e = fig.add_subplot(gs[1, 3])
    r_e1, p_e1 = _add_reg_scatter(ax_e, sst, ns_eca, "#1f77b4", "EC aff.", alpha=0.7, ms=18)
    r_e2, p_e2 = _add_reg_scatter(ax_e, sst, ns_fc, "#ff7f0e", "FC NS", alpha=0.7, ms=18)
    ax_e.set_xlabel("SST expression"); ax_e.set_ylabel("Node Strength")
    ax_e.set_title(f"E  SST (EC r={r_e1:+.2f}, {_fmt_p(p_e1)};\nFC r={r_e2:+.2f}, {_fmt_p(p_e2)})", fontsize=8.5, fontweight="bold")
    ax_e.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Chen et al. (2026) Fig. 2 — Opposing Empirical EC & FC Node Strengths", fontsize=12, fontweight="bold")
    return fig


def _residualize_ed(mat: np.ndarray, ed: np.ndarray) -> np.ndarray:
    m = np.isfinite(mat) & (ed > 0)
    sl, ic = np.polyfit(ed[m], mat[m], 1)
    res = np.full_like(mat, np.nan)
    res[m] = mat[m] - (sl * ed[m] + ic)
    return res


def plot_supp_empirical_controls(data: Dict[str, object]) -> plt.Figure:
    """Supp. Figs. S1, S2G-K, S3, S20: Simpson's paradox, ED regression, SC-split, FC grad."""
    sc, ec, fc, centres, hier, hids = data["sc"], data["emp_ec"], data["emp_fc"], data["centres"], data["hierarchy"], data["hierarchy_ids"]
    ed = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    # S1: Within-node vs pooled EC-FC correlation
    within_aff = [stats.pearsonr(ec[i][np.isfinite(ec[i]) & np.isfinite(fc[i])], fc[i][np.isfinite(ec[i]) & np.isfinite(fc[i])]).statistic
                  for i in range(68) if np.sum(np.isfinite(ec[i]) & np.isfinite(fc[i])) > 4]
    m_all = np.isfinite(ec) & np.isfinite(fc)
    r_pool = stats.pearsonr(ec[m_all], fc[m_all]).statistic
    axes[0, 0].hist(within_aff, bins=16, color="#6baed6", edgecolor="white")
    axes[0, 0].axvline(np.mean(within_aff), color="#08519c", lw=2, label=f"Within-node mean={np.mean(within_aff):.2f}")
    axes[0, 0].axvline(r_pool, color="#d62728", ls="--", lw=2, label=f"Pooled r={r_pool:.2f}")
    axes[0, 0].set_title("Supp. S1 — Simpson's Paradox (EC-FC)", fontweight="bold")
    axes[0, 0].set_xlabel("Pearson r"); axes[0, 0].legend(frameon=False, fontsize=8)

    # S2G-K: ED-regressed EC vs FC NS
    ec_res, fc_res = _residualize_ed(ec, ed), _residualize_ed(fc, ed)
    _, na_er = node_strength(ec_res)
    _, na_fr = node_strength(fc_res)
    r_ed, _ = _add_reg_scatter(axes[0, 1], na_er, na_fr, "#2ca02c", alpha=0.8, ms=22)
    axes[0, 1].set_xlabel("ED-regressed EC NS (aff.)"); axes[0, 1].set_ylabel("ED-regressed FC NS")
    axes[0, 1].set_title(f"Supp. S2J — ED-Regressed Opposing NS (r={r_ed:.3f})", fontweight="bold")

    # S3B: SC-connected vs SC-unconnected NS
    ec_c = np.where(sc > 0, ec, np.nan); fc_c = np.where(sc > 0, fc, np.nan)
    ec_u = np.where(sc == 0, ec, np.nan); fc_u = np.where(sc == 0, fc, np.nan)
    r_c, _ = _add_reg_scatter(axes[1, 0], node_strength(ec_c)[1], node_strength(fc_c)[1], "#dd8452", "SC>0", alpha=0.75, ms=20)
    r_u, _ = _add_reg_scatter(axes[1, 0], node_strength(ec_u)[1], node_strength(fc_u)[1], "#4c72b0", "SC=0", alpha=0.75, ms=20)
    axes[1, 0].set_xlabel("EC NS (aff.)"); axes[1, 0].set_ylabel("FC NS")
    axes[1, 0].set_title(f"Supp. S3B — SC-Split (r_conn={r_c:.2f}, r_un={r_u:.2f})", fontweight="bold")
    axes[1, 0].legend(frameon=False, fontsize=8)

    # S20: FC NS vs FC principal gradient
    fc_grad = hier[:, hids.index("FC grad")]
    r_fg, _ = _add_reg_scatter(axes[1, 1], fc_grad, node_strength(fc)[1], "#9467bd", alpha=0.8, ms=22)
    axes[1, 1].set_xlabel("FC Principal Gradient"); axes[1, 1].set_ylabel("FC NS")
    axes[1, 1].set_title(f"Supp. S20 — FC NS vs FC Gradient (r={r_fg:.3f})", fontweight="bold")
    fig.suptitle("Chen et al. (2026) — Empirical Control Analyses (S1, S2J, S3B, S20)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig3_pipeline_and_bptt(opt_tvb: Dict[str, object], bptt_res: Dict[str, object]) -> plt.Figure:
    """Fig. 3B-C, Supp. S7-S8, S13, S22: TVB evoked/rest traces & C++ BPTT recovery."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0))
    ts = opt_tvb["ec"]["ts_ms"]
    ex = opt_tvb["ec"]["example_traces"]
    for i in range(0, 68, 4):
        lw = 1.6 if i == 0 else 0.7
        lbl = "Stimulated node 0" if i == 0 else None
        axes[0, 0].plot(ts, ex[:, i], lw=lw, alpha=0.95 if i == 0 else 0.65, label=lbl)
    axes[0, 0].axvline(0.0, ls="--", color="#d62728", lw=1.0, label="Pulse onset")
    axes[0, 0].set_xlabel("Time from pulse (ms)"); axes[0, 0].set_ylabel("S(t)")
    axes[0, 0].set_title("Fig. 3B / S13 — TVB Single-Pulse CCEP Responses", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")

    tfc = opt_tvb["fc"]["t_s"]
    b_ts = opt_tvb["fc"]["bold_ts"]
    b_cent = b_ts - b_ts.mean(axis=0, keepdims=True)
    for i in range(0, 68, 8):
        axes[0, 1].plot(tfc, b_cent[:, i], lw=0.8, alpha=0.75)
    axes[0, 1].axhline(0.0, ls=":", color="#888", lw=0.7)
    axes[0, 1].set_xlabel("Time (s)"); axes[0, 1].set_ylabel("ΔBOLD (mean-centered)")
    axes[0, 1].set_title("Fig. 3C / S13 — TVB 3T Resting-State ΔBOLD", fontweight="bold")

    axes[1, 0].semilogy(bptt_res["loss_history"], color="#1f77b4", lw=1.8)
    axes[1, 0].set_xlabel("AdamW Epoch"); axes[1, 0].set_ylabel("Trajectory MSE Loss")
    axes[1, 0].set_title("TVB C++ BPTT Optimization Loss (FitProblem)", fontweight="bold")

    r_b, _ = _add_reg_scatter(axes[1, 1], bptt_res["w_true"], bptt_res["w_est"], "#e31a1c", alpha=0.9, ms=42)
    lo, hi = min(bptt_res["w_true"].min(), bptt_res["w_est"].min()), max(bptt_res["w_true"].max(), bptt_res["w_est"].max())
    axes[1, 1].plot([lo, hi], [lo, hi], "k--", lw=1.0)
    axes[1, 1].set_xlabel("Ground-truth $w_i$"); axes[1, 1].set_ylabel("Recovered $w_i$")
    axes[1, 1].set_title(f"Supp. S8 — BPTT Regional $w_i$ Recovery (r={r_b:.3f})", fontweight="bold")
    fig.suptitle("Chen et al. (2026) Fig. 3 & S7–S8/S13 — TVB Mosaic & C++ Reverse-Mode BPTT", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig4_two_stage_ensemble(data: Dict[str, object]) -> plt.Figure:
    """Fig. 4A-E: 26 retained two-stage models, trajectories, and opposing NS distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    w_tr = data["ec_w_trace_26"].mean(axis=-1)
    g_tr = data["ec_G_trace_26"]
    l_end = np.log10(np.maximum(data["ec_loss_trace_26"][:, -1], 1e-12))
    for k in range(26):
        axes[0, 0].plot(w_tr[k], g_tr[k], color="#7f7f7f", alpha=0.35, lw=0.9)
    sc_p = axes[0, 0].scatter(w_tr[:, -1], g_tr[:, -1], c=l_end, cmap="viridis_r", s=38, zorder=5)
    fig.colorbar(sc_p, ax=axes[0, 0], label=r"$\log_{10}(\mathrm{loss}_{EC})$")
    axes[0, 0].set_xlabel(r"mean($w_i$)"); axes[0, 0].set_ylabel("G")
    axes[0, 0].set_title("A  EC-Stage Trajectories (26 Retained)\n(homog. bifurcation curve omitted; see paper)", fontsize=9.2, fontweight="bold")

    opt = int(data["opt_idx"])
    axes[0, 1].scatter(data["r_fc_26"], data["r_ec_26"], c="#4c72b0", s=32, alpha=0.85)
    axes[0, 1].scatter([data["r_fc_26"][opt]], [data["r_ec_26"][opt]], c="#d62728", s=70, marker="*", zorder=6, label="Optimal")
    axes[0, 1].axhline(0.6, ls="--", color="#888", lw=0.8); axes[0, 1].axvline(0.6, ls="--", color="#888", lw=0.8)
    axes[0, 1].set_xlim(0.55, 0.80); axes[0, 1].set_ylim(0.55, 0.80)
    axes[0, 1].set_xlabel("Model–Empirical FC r"); axes[0, 1].set_ylabel("Model–Empirical EC r")
    axes[0, 1].set_title("B  Retained Models (r > 0.6)", fontweight="bold"); axes[0, 1].legend(frameon=False)

    emp_eca = node_strength(data["emp_ec"])[1]
    emp_fcs = node_strength(data["emp_fc"])[1]
    sst = data["hierarchy"][:, data["hierarchy_ids"].index("SST")]
    r_ecns = [_safe_pearson(node_strength(data["ecs_26"][k], data["emp_ec"])[1], emp_eca) for k in range(26)]
    r_fcns = [_safe_pearson(node_strength(data["fcs_bold_26"][k])[1], emp_fcs) for k in range(26)]
    r_efns = [_safe_pearson(node_strength(data["ecs_26"][k], data["emp_ec"])[1], node_strength(data["fcs_bold_26"][k])[1]) for k in range(26)]
    r_ec_sst = [_safe_pearson(node_strength(data["ecs_26"][k], data["emp_ec"])[1], sst) for k in range(26)]
    r_fc_sst = [_safe_pearson(node_strength(data["fcs_bold_26"][k])[1], sst) for k in range(26)]

    axes[0, 2].bar([0, 1], [np.mean(r_ecns), np.mean(r_fcns)], yerr=[np.std(r_ecns), np.std(r_fcns)], color=["#1f77b4", "#ff7f0e"], capsize=5)
    axes[0, 2].set_xticks([0, 1]); axes[0, 2].set_xticklabels(["EC NS (aff.)", "FC NS"]); axes[0, 2].set_ylim(0, 1.05)
    axes[0, 2].set_ylabel("Pearson r"); axes[0, 2].set_title("C  Model–Empirical NS Fit", fontweight="bold")

    axes[1, 0].hist(r_efns, bins=12, color="#1f77b4", edgecolor="white")
    axes[1, 0].axvline(0, ls=":", color="#333"); axes[1, 0].set_xlim(-1.0, 1.0)
    axes[1, 0].set_xlabel("r(FC NS, EC NS aff.)"); axes[1, 0].set_title("D  Opposing NS Across 26 Models", fontweight="bold")

    axes[1, 1].hist(r_ec_sst, bins=10, color="#1f77b4", alpha=0.8, label="EC NS (aff.)")
    axes[1, 1].hist(r_fc_sst, bins=10, color="#ff7f0e", alpha=0.8, label="FC NS")
    axes[1, 1].axvline(0, ls=":", color="#333"); axes[1, 1].set_xlim(-1.0, 1.0)
    axes[1, 1].set_xlabel("r(NS, SST)"); axes[1, 1].set_title("E  SST Correlations Across 26 Models", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=8)
    fc_loss = np.asarray(data["fc_loss_26"], dtype=np.float64)
    if fc_loss.ndim == 2:
        for k in range(fc_loss.shape[0]):
            axes[1, 2].plot(fc_loss[k], color="#7f7f7f", alpha=0.35, lw=0.9)
        axes[1, 2].plot(np.nanmean(fc_loss, axis=0), color="#d62728", lw=2.0, label="Mean FC loss")
        axes[1, 2].set_xlabel("FC-Stage Epoch"); axes[1, 2].set_ylabel("FC Loss")
        axes[1, 2].legend(frameon=False, fontsize=8)
    else:
        axes[1, 2].hist(fc_loss, bins=10, color="#55a868", edgecolor="white")
        axes[1, 2].set_xlabel("Final FC Loss"); axes[1, 2].set_ylabel("Count")
    axes[1, 2].set_title("F  FC-Stage Training Loss (26 Models)", fontweight="bold")
    fig.suptitle("Chen et al. (2026) Fig. 4 — Two-Stage Ensemble (26 Retained Models)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig5_optimal_tvb_connectomes(data: Dict[str, object], opt_tvb: Dict[str, object]) -> plt.Figure:
    """Fig. 5A-H: Optimal model live TVB C++ EC/FC matrices and edge/node fits."""
    sc, emp_ec, emp_fc = data["sc"], data["emp_ec"], data["emp_fc"]
    mod_ec = np.where(np.isnan(emp_ec), np.nan, opt_tvb["ec"]["ec_norm"])
    mod_fc = opt_tvb["fc"]["fc_bold"].copy(); np.fill_diagonal(mod_fc, np.nan)
    sst = data["hierarchy"][:, data["hierarchy_ids"].index("SST")]
    mu_emp_fc, mu_mod_fc = float(np.nanmean(emp_fc)), float(np.nanmean(mod_fc))
    fig, axes = plt.subplots(2, 4, figsize=(14.2, 7.1))
    for ax, mat, title in (
        (axes[0, 0], emp_ec, "A  Empirical EC"), (axes[0, 1], mod_ec, f"B  TVB C++ EC (r={opt_tvb['r_ec']:.3f})"),
        (axes[0, 2], emp_fc, f"C  Empirical FC (mean={mu_emp_fc:.2f})"), (axes[0, 3], mod_fc, f"D  TVB C++ FC (r={opt_tvb['r_fc_bold']:.3f}, μ={mu_mod_fc:.2f})"),
    ):
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.0, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.78)

    m_ec = np.isfinite(emp_ec) & np.isfinite(mod_ec)
    _add_reg_scatter(axes[1, 0], mod_ec[m_ec & (sc == 0)], emp_ec[m_ec & (sc == 0)], "#4c72b0", "SC=0", alpha=0.35)
    _add_reg_scatter(axes[1, 0], mod_ec[m_ec & (sc > 0)], emp_ec[m_ec & (sc > 0)], "#dd8452", "SC>0", alpha=0.35)
    r_ec_all, p_ec_all = stats.pearsonr(mod_ec[m_ec], emp_ec[m_ec])
    axes[1, 0].set_xlabel("Model EC"); axes[1, 0].set_ylabel("Emp EC")
    axes[1, 0].set_title(f"E  Edge EC Fit (r={r_ec_all:.3f}, {_fmt_p(p_ec_all)})", fontsize=9.0, fontweight="bold")
    axes[1, 0].legend(frameon=False, fontsize=7)

    triu = np.triu(np.ones(emp_fc.shape, dtype=bool), k=1)
    m_fc = triu & np.isfinite(emp_fc) & np.isfinite(mod_fc)
    _add_reg_scatter(axes[1, 1], mod_fc[m_fc & (sc == 0)], emp_fc[m_fc & (sc == 0)], "#4c72b0", "SC=0", alpha=0.3)
    _add_reg_scatter(axes[1, 1], mod_fc[m_fc & (sc > 0)], emp_fc[m_fc & (sc > 0)], "#dd8452", "SC>0", alpha=0.35)
    r_fc_all, p_fc_all = stats.pearsonr(mod_fc[m_fc], emp_fc[m_fc])
    axes[1, 1].set_xlabel("Model FC"); axes[1, 1].set_ylabel("Emp FC")
    axes[1, 1].set_title(f"F  Edge FC Fit (r={r_fc_all:.3f}, {_fmt_p(p_fc_all)})", fontsize=9.0, fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=7)

    na_em, na_fm = node_strength(mod_ec, emp_ec)[1], node_strength(mod_fc)[1]
    r_g, p_g = _add_reg_scatter(axes[1, 2], na_em, na_fm, "#1f77b4", alpha=0.8, ms=22)
    axes[1, 2].set_xlabel("TVB EC NS (aff.)"); axes[1, 2].set_ylabel("TVB FC NS")
    axes[1, 2].set_title(f"G  EC vs FC NS (r={r_g:.3f}, {_fmt_p(p_g)})", fontsize=9.0, fontweight="bold")

    r_he, p_he = _add_reg_scatter(axes[1, 3], sst, na_em, "#1f77b4", "EC aff.", alpha=0.7, ms=18)
    r_hf, p_hf = _add_reg_scatter(axes[1, 3], sst, na_fm, "#ff7f0e", "FC NS", alpha=0.7, ms=18)
    axes[1, 3].set_xlabel("SST"); axes[1, 3].set_ylabel("Model NS")
    axes[1, 3].set_title(f"H  SST (EC={r_he:+.2f}, {_fmt_p(p_he)};\nFC={r_hf:+.2f}, {_fmt_p(p_hf)})", fontsize=8.5, fontweight="bold")
    axes[1, 3].legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"Chen et al. (2026) Fig. 5 — Optimal Model TVB C++ EC & FC (FC mean offset: {mu_mod_fc:.2f} vs emp. {mu_emp_fc:.2f})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig6_parameter_hierarchy(data: Dict[str, object]) -> plt.Figure:
    """Fig. 6A-C: Emergent hierarchical parameter organization across 26 retained models."""
    hier, hids, centres = data["hierarchy"], data["hierarchy_ids"], data["centres"]
    h_picks = [hids.index("T1w/T2w"), hids.index("PV"), hids.index("SST")]
    h_names = ["T1w/T2w", "PV", "SST"]
    fig = plt.figure(figsize=(14.0, 7.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.0, 1.0, 1.0, 1.25], hspace=0.52, wspace=0.35)

    ax_v = fig.add_subplot(gs[0, :3])
    colors = ["#4c72b0", "#dd8452", "#55a868"]
    pos_x = []
    for pi, (key, plbl) in enumerate((("w_26", "$w_i$"), ("I_26", "$I_i$"), ("sigma_26", "$\\sigma_i$"))):
        arr = data[key]
        for hi, hidx in enumerate(h_picks):
            rhos = [stats.spearmanr(arr[k], hier[:, hidx]).statistic for k in range(26)]
            xp = pi * 1.1 + (hi - 1) * 0.28
            parts = ax_v.violinplot([rhos], positions=[xp], widths=0.24, showmeans=True)
            for b in parts["bodies"]:
                b.set_facecolor(colors[hi]); b.set_alpha(0.75)
            pos_x.append((xp, h_names[hi]))
    ax_v.axhline(0, color="#333", ls=":", lw=0.8)
    ax_v.set_xticks([0.0, 1.1, 2.2]); ax_v.set_xticklabels(["$w_i$", "$I_i$", "$\\sigma_i$"])
    ax_v.set_ylim(-0.68, 0.78)
    ax_v.set_ylabel("Spearman ρ"); ax_v.set_title("A  Parameter–Hierarchy Correlations (26 Models)", fontweight="bold")
    handles = [plt.Line2D([0], [0], color=c, lw=6, alpha=0.75, label=n) for c, n in zip(colors, h_names)]
    ax_v.legend(handles=handles, frameon=False, ncol=3, fontsize=8, loc="upper left")

    for col, (key, title) in enumerate((("w_26", "mean $w_i$"), ("I_26", "mean $I_i$"), ("sigma_26", "mean $\\sigma_i$"))):
        ax = fig.add_subplot(gs[1, col])
        vals = data[key].mean(axis=0)
        sc_p = ax.scatter(centres[:, 0], centres[:, 1], c=vals, cmap="cool", s=55, edgecolors="#222", lw=0.3)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"B  {title}", fontweight="bold")
        _add_lr_ap_cues(ax, centres)
        fig.colorbar(sc_p, ax=ax, shrink=0.72)

    # Panel C: released hybrid alpha=0.75 vs two-stage ensemble
    ax_c = fig.add_subplot(gs[:, 3])
    hyb = data["hybrid_075"]
    sst = hier[:, hids.index("SST")]
    two_rho = [
        [stats.spearmanr(data[k][m], sst).statistic for m in range(26)]
        for k in ("w_26", "I_26", "sigma_26")
    ]
    hyb_rho = [stats.spearmanr(hyb[k], sst).statistic for k in ("w", "I", "sigma")]
    for idx, (lbl, col) in enumerate((("SST vs $w_i$", "#55a868"), ("SST vs $I_i$", "#4c72b0"), ("SST vs $\\sigma_i$", "#dd8452"))):
        ax_c.scatter(np.full(26, 1.0) + (idx - 1) * 0.08, two_rho[idx], color=col, alpha=0.55, s=26, label=lbl)
        ax_c.scatter([0.0 + (idx - 1) * 0.08], [hyb_rho[idx]], color=col, s=90, marker="D", edgecolors="k")
    ax_c.axhline(0, ls=":", color="#333", lw=0.8)
    ax_c.set_xticks([0.0, 1.0]); ax_c.set_xticklabels(["Hybrid (α=0.75)\n(single released ckpt)", "Two-stage EC–FC\n(26 retained ckpts)"])
    ax_c.set_ylabel("Spearman ρ with SST")
    ax_c.set_title("C  Hybrid vs Two-Stage SST Alignment", fontweight="bold")
    ax_c.legend(frameon=False, fontsize=8)
    fig.suptitle("Chen et al. (2026) Fig. 6 — Emergent Hierarchical Parameter Organization", fontsize=12, fontweight="bold")
    return fig


def _plot_fig7_panel_f(ax: plt.Axes, theory: Dict[str, object], opt_idx: int) -> None:
    pairs = [
        ("EC aff.\nvs FC", theory["r_aff_hom"], theory["r_aff_het"]),
        ("EC eff.\nvs FC", theory["r_eff_hom"], theory["r_eff_het"]),
        ("EC edge\nvs FC", theory["r_edg_hom"], theory["r_edg_het"]),
    ]
    for i, (_, vh, vt) in enumerate(pairs):
        ax.bar([i - 0.18, i + 0.18], [np.nanmean(vh), np.nanmean(vt)], width=0.34,
               color=["#a6cee3", "#fdbf6f"], label=None)
        m = np.isfinite(vh) & np.isfinite(vt)
        for a, b in zip(vh[m], vt[m]):
            ax.plot([i - 0.18, i + 0.18], [a, b], color="#555", alpha=0.25, lw=0.7)
        if np.isfinite(vh[opt_idx]) and np.isfinite(vt[opt_idx]):
            ax.plot([i - 0.18, i + 0.18], [vh[opt_idx], vt[opt_idx]], "o-", color="#d62728", ms=4.5, lw=1.2, zorder=5)
        pval = stats.ttest_rel(vh[m], vt[m]).pvalue if m.sum() >= 3 else np.nan
        y_top = max(float(np.nanmax(vh)), float(np.nanmax(vt))) + 0.06
        ax.text(i, min(y_top, 1.08), _fmt_p(float(pval)), ha="center", va="bottom", fontsize=6.8, color="#222")
    ax.axhline(0, ls=":", color="#333")
    ax.set_xticks(range(3)); ax.set_xticklabels([p[0] for p in pairs], fontsize=7.5)
    ax.set_ylim(-0.80, 1.22)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#a6cee3", label="Homog. σ"),
        plt.Rectangle((0, 0), 1, 1, color="#fdbf6f", label="Trained σ_i"),
        plt.Line2D([0], [0], color="#d62728", marker="o", ms=4, lw=1.2, label=f"Opt #{opt_idx}"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=6.8, loc="lower left")
    ax.set_title("F  Homog. vs Heterog. Noise", fontweight="bold")


def plot_fig7_analytical_and_toy(theory: Dict[str, object], toy: Dict[str, np.ndarray]) -> plt.Figure:
    """Fig. 7C-J: Linearized analytical EC/FC validation & 50-node toy mechanism."""
    opt_idx = int(theory.get("opt_idx", 13))
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 7.5))
    vals_c = [theory["r_ec_sim"], theory["r_fcb_sim"], theory["r_fcn_sim"]]
    lbls_c = ["EC", "FC (BOLD)", "FC ($S_i$)"]
    axes[0, 0].bar(range(3), [np.nanmean(v) for v in vals_c], yerr=[np.nanstd(v) for v in vals_c], color="#b3cde3", capsize=4)
    for i, v in enumerate(vals_c):
        axes[0, 0].scatter(np.full(len(v), i), v, color="#333", s=12, alpha=0.55)
        if np.isfinite(v[opt_idx]):
            axes[0, 0].scatter([i], [v[opt_idx]], color="#d62728", s=34, zorder=6, label=f"Opt #{opt_idx}" if i == 0 else None)
    axes[0, 0].set_xticks(range(3)); axes[0, 0].set_xticklabels(lbls_c, fontsize=8)
    axes[0, 0].set_ylim(0, 1.08); axes[0, 0].set_title("C  Analytical vs Sim (26 Models)", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")

    # Optimal analytical D & E in slots [0, 1] and [0, 2] -> order C, D, E, F
    k_opt = opt_idx if np.isfinite(theory["r_ec_sim"][opt_idx]) else int(np.nanargmax(theory["r_ec_sim"] + theory["r_fcn_sim"]))
    _, na_e = node_strength(theory["ec_anal"][k_opt])
    r_d, p_d = _add_reg_scatter(axes[0, 1], node_strength(theory["fc_hom"][k_opt])[1], na_e, "#4c72b0", alpha=0.75, ms=20)
    axes[0, 1].set_xlabel("FC NS (homog. σ)"); axes[0, 1].set_ylabel("EC NS (aff.)")
    axes[0, 1].set_title(f"D  Homog. σ (r={r_d:+.3f}, {_fmt_p(p_d)})", fontsize=9.0, fontweight="bold")
    r_e, p_e = _add_reg_scatter(axes[0, 2], node_strength(theory["fc_het"][k_opt])[1], na_e, "#dd8452", alpha=0.75, ms=20)
    axes[0, 2].set_xlabel("FC NS (trained σ_i)"); axes[0, 2].set_ylabel("EC NS (aff.)")
    axes[0, 2].set_title(f"E  Trained σ_i (r={r_e:+.3f}, {_fmt_p(p_e)})", fontsize=9.0, fontweight="bold")
    _plot_fig7_panel_f(axes[0, 3], theory, opt_idx)

    # 50-node toy model panels G, H, I, J
    im_sc = axes[1, 0].imshow(toy["sc"], cmap="viridis")
    axes[1, 0].set_title("G  50-Node Toy SC", fontweight="bold"); axes[1, 0].set_xticks([]); axes[1, 0].set_yticks([])
    fig.colorbar(im_sc, ax=axes[1, 0], shrink=0.78)
    titles_t = ["H  Homogeneous Init", "I  Step 1: $w_1↓, w_{50}↑$", "J  Step 2: $σ_1↓, σ_{50}↑$"]
    for col, (ec_t, fc_t, ttl) in enumerate(zip(toy["ec_steps"], toy["fc_steps"], titles_t)):
        ax = axes[1, col + 1]
        x1, y1 = fc_t[0, 1:49], ec_t[0, 1:49]
        x2, y2 = fc_t[49, 1:49], ec_t[49, 1:49]
        _add_reg_scatter(ax, x1, y1, "#4c72b0", "Node 1", alpha=0.65, ms=16)
        _add_reg_scatter(ax, x2, y2, "#dd8452", "Node 50", alpha=0.65, ms=16)
        m1 = (np.mean(x1), np.mean(y1)); m2 = (np.mean(x2), np.mean(y2))
        ax.plot([m1[0], m2[0]], [m1[1], m2[1]], "k--", lw=1.2)
        ax.scatter([m1[0], m2[0]], [m1[1], m2[1]], marker="s", facecolors="none", edgecolors="k", s=55, zorder=5)
        ax.set_xlabel("Analytical FC"); ax.set_ylabel("Analytical EC")
        ax.set_title(ttl, fontweight="bold", fontsize=9)
        if col == 0:
            ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Chen et al. (2026) Fig. 7 — Linearized Theory & 50-Node Toy Mechanism", fontsize=12, fontweight="bold")
    fig.tight_layout(h_pad=2.2)
    return fig


def plot_fig8_heterogeneity_perturbation(homo: Dict[str, np.ndarray], pert: Dict[str, np.ndarray]) -> plt.Figure:
    """Fig. 8A-B & Supp. S12A-C: Homogeneous grid limit, r_ns, & 10-step perturbation."""
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.0))
    ret = homo["retained"]
    axes[0, 0].scatter(homo["r_fc"], homo["r_ec"], c="#a6bddb", s=16, alpha=0.5, label="Grid")
    axes[0, 0].scatter(homo["r_fc"][ret], homo["r_ec"][ret], c="#d62728", s=26, label="Retained")
    axes[0, 0].set_xlabel("Homog. FC r"); axes[0, 0].set_ylabel("Homog. EC r")
    axes[0, 0].set_title("Supp. S12A — Homog. Models", fontweight="bold"); axes[0, 0].legend(frameon=False, fontsize=7.5)

    r_ns = homo["r_ns"]
    axes[0, 1].hist(r_ns[np.isfinite(r_ns)], bins=18, color="#a6bddb", alpha=0.8, label="All grid")
    axes[0, 1].hist(r_ns[ret], bins=10, color="#d62728", alpha=0.85, label="Retained")
    axes[0, 1].axvline(0, ls=":", color="#333")
    axes[0, 1].set_xlabel("r(FC NS, EC NS aff.)"); axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title("Supp. S12B — Homog. NS Alignment", fontweight="bold"); axes[0, 1].legend(frameon=False, fontsize=7.5)

    axes[0, 2].scatter(homo["r_fc"] + homo["r_ec"], r_ns, c="#a6bddb", s=16, alpha=0.55, label="Grid")
    axes[0, 2].scatter(homo["r_fc"][ret] + homo["r_ec"][ret], r_ns[ret], c="#d62728", s=26, label="Retained")
    axes[0, 2].axhline(0, ls=":", color="#333")
    axes[0, 2].set_xlabel("r_FC + r_EC"); axes[0, 2].set_ylabel("r(FC NS, EC NS aff.)")
    axes[0, 2].set_title("Supp. S12C — Fit vs Opposing Gradient", fontweight="bold"); axes[0, 2].legend(frameon=False, fontsize=7.5)

    steps = np.arange(1, 11)
    i_vals = np.asarray(pert["seeds"], dtype=np.float64)[:, 2]
    i_levels = np.unique(np.round(i_vals, 2))
    palette = {0.5: "#2563eb", 1.5: "#6b7280", 3.0: "#ea580c"}
    for ax, arr, title in (
        (axes[1, 0], pert["r_eff"], "Fig. 8B  r($h$, EC NS eff.)"),
        (axes[1, 1], pert["r_aff"], "Fig. 8B  r($h$, EC NS aff.)"),
        (axes[1, 2], pert["r_fc"], "Fig. 8B  r($h$, FC NS)"),
    ):
        for row, iv in zip(arr, i_vals):
            col = palette.get(round(float(iv), 2), "#222")
            ax.plot(steps, row, color=col, alpha=0.32, lw=0.9)
        for iv in i_levels:
            mask = np.isclose(np.round(i_vals, 2), iv)
            if np.any(mask):
                col = palette.get(round(float(iv), 2), "#222")
                ax.plot(steps, np.nanmean(arr[mask], axis=0), color=col, lw=2.2, label=f"I={iv:.1f} mean")
        ax.axhline(0, ls=":", color="#666"); ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel("Perturbation step"); ax.set_ylabel("Pearson r")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=7.0, loc="best")
    fig.suptitle("Chen et al. (2026) Fig. 8 & Supp. S12 — Heterogeneity Tunes EC & FC Oppositely", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_supp_s18_multistability(s18: Dict[str, np.ndarray]) -> plt.Figure:
    """Supp. Fig. S18: Steady-state convergence from S(0)=0.01 vs S(0)=0.99."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.9))
    sl, sh = s18["s_low"].ravel(), s18["s_high"].ravel()
    axes[0].scatter(sl, sh, s=16, alpha=0.65, color="#1f77b4")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0)
    axes[0].set_xlabel(r"$S^*(S_0 = 0.01)$"); axes[0].set_ylabel(r"$S^*(S_0 = 0.99)$")
    axes[0].set_title("Low vs High Initial-State Equilibria", fontweight="bold")
    diffs = np.abs(s18["s_high"] - s18["s_low"]).max(axis=1)
    axes[1].bar(range(len(diffs)), diffs, color="#ff7f0e")
    n_b = len(diffs)
    step = 2 if n_b > 12 else 1
    axes[1].set_xticks(range(0, n_b, step))
    axes[1].set_xticklabels([f"{s18['indices'][i]}" for i in range(0, n_b, step)], fontsize=7.5)
    axes[1].set_xlabel("Retained model index")
    axes[1].set_ylabel(r"$\max_i |S^*_{high} - S^*_{low}|$")
    axes[1].set_title(f"Equilibrium Basin Gap Across All {n_b} Retained Models", fontweight="bold")
    fig.suptitle("Chen et al. (2026) Supp. Fig. S18 — Multistability Check", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig
