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
"""Byrne et al. (2022) next-gen mean-field model & 1D brain-wave PDE helpers.

Reference:
    Byrne, Á., Ross, J., Nicks, R., & Coombes, S. (2022). Mean-Field Models for
    EEG/MEG: From Oscillations to Waves. Brain Topography, 35, 36–53.
    https://doi.org/10.1007/s10548-021-00842-4 (CC-BY 4.0)
"""

from __future__ import annotations

import pathlib
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, signal

from tvb.analyzers.spectral import compute_peak_frequency, compute_welch_psd
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork


def make_single_pop_model(
    *,
    eta_0: float = 1.0,
    kappa_v: float = 1.0,
    kappa_s: float = 1.0,
    tau: float = 15.0,
    alpha: float = 0.5,
    gamma: float = 0.5,
    name: str = "ByrneSinglePopExpr",
) -> models.ExprModel:
    """Build exact single-population model (Eqs. 1, 3–4) via ``ExprModel``."""
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("R", "V", "U", "S"),
        params={
            "eta_0": (eta_0, -10.0, 20.0),
            "kappa_v": (kappa_v, 0.0, 5.0),
            "kappa_s": (kappa_s, -30.0, 30.0),
            "tau": (tau, 0.5, 50.0),
            "alpha": (alpha, 0.01, 5.0),
            "gamma": (gamma, 0.05, 5.0),
        },
        intermediates=(("R_pos", "max(R, 0.0)"),),
        equations={
            "R": "(-kappa_v * R_pos + 2.0 * R_pos * V + gamma / (pi * tau)) / tau",
            "V": "(eta_0 + V * V - (pi * tau * R_pos) * (pi * tau * R_pos) + kappa_s * U + c_ext) / tau",
            "U": "alpha * (S - U)",
            "S": "alpha * (R_pos - S)",
        },
        coupling_terms=("c_ext",),
        cvar=[0],
        ranges={"R": (0.0, 5.0), "V": (-5.0, 5.0), "U": (0.0, 5.0), "S": (0.0, 5.0)},
        boundaries={"R": (0.0, 100.0)},
        voi=("R", "V", "U", "S"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Byrne et al. (2022) Eqs. (1), (3)–(4) single-population QIF mean-field.",
    )
    return cls()


def make_ei_pop_model(
    *,
    eta_0E: float = 5.0,
    eta_0I: float = -3.0,
    kappa_vE: float = 0.5,
    kappa_vI: float = 0.5,
    name: str = "ByrneEIPopExpr",
) -> models.ExprModel:
    """Build exact 12D E–I population model (Appendix 2 Eqs. 26–29) via ``ExprModel``."""
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("R_E", "V_E", "R_I", "V_I", "U_EE", "S_EE", "U_EI", "S_EI", "U_IE", "S_IE", "U_II", "S_II"),
        params={
            "eta_0E": (eta_0E, -15.0, 15.0),
            "eta_0I": (eta_0I, -15.0, 15.0),
            "kappa_vE": (kappa_vE, 0.0, 3.0),
            "kappa_vI": (kappa_vI, 0.0, 3.0),
            "kappa_sEE": (15.0, 0.0, 40.0),
            "kappa_sIE": (25.0, 0.0, 40.0),
            "kappa_sEI": (-15.0, -40.0, 0.0),
            "kappa_sII": (-15.0, -40.0, 0.0),
            "tau_E": (1.0, 0.2, 30.0),
            "tau_I": (1.0, 0.2, 30.0),
            "alpha_EE": (0.2, 0.01, 2.0),
            "alpha_IE": (0.1, 0.01, 2.0),
            "alpha_EI": (0.07, 0.01, 2.0),
            "alpha_II": (0.06, 0.01, 2.0),
            "gamma_E": (0.5, 0.05, 5.0),
            "gamma_I": (0.5, 0.05, 5.0),
        },
        intermediates=(("re_p", "max(R_E, 0.0)"), ("ri_p", "max(R_I, 0.0)")),
        equations={
            "R_E": "(-kappa_vE * re_p + 2.0 * re_p * V_E + gamma_E / (pi * tau_E)) / tau_E",
            "V_E": "(eta_0E + V_E * V_E - (pi * tau_E * re_p) * (pi * tau_E * re_p) + kappa_sEE * U_EE + kappa_sEI * U_EI) / tau_E",
            "R_I": "(-kappa_vI * ri_p + 2.0 * ri_p * V_I + gamma_I / (pi * tau_I)) / tau_I",
            "V_I": "(eta_0I + V_I * V_I - (pi * tau_I * ri_p) * (pi * tau_I * ri_p) + kappa_sIE * U_IE + kappa_sII * U_II) / tau_I",
            "U_EE": "alpha_EE * (S_EE - U_EE)",
            "S_EE": "alpha_EE * (re_p - S_EE)",
            "U_EI": "alpha_EI * (S_EI - U_EI)",
            "S_EI": "alpha_EI * (ri_p - S_EI)",
            "U_IE": "alpha_IE * (S_IE - U_IE)",
            "S_IE": "alpha_IE * (re_p - S_IE)",
            "U_II": "alpha_II * (S_II - U_II)",
            "S_II": "alpha_II * (ri_p - S_II)",
        },
        cvar=[0],
        ranges={sv: (0.0, 5.0) for sv in ("R_E", "V_E", "R_I", "V_I", "U_EE", "S_EE", "U_EI", "S_EI", "U_IE", "S_IE", "U_II", "S_II")},
        boundaries={"R_E": (0.0, 100.0), "R_I": (0.0, 100.0)},
        voi=("R_E", "V_E", "R_I", "V_I"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Byrne et al. (2022) Appendix 2 Eqs. (26)–(29) 12D E-I neural mass.",
    )
    return cls()


def conformal_kuramoto(r: np.ndarray, v: np.ndarray, tau: float) -> np.ndarray:
    """Conformal Möbius map Eq. (5) from (R, V) to Kuramoto order parameter Z."""
    w = np.pi * tau * r + 1j * v
    return (1.0 - np.conj(w)) / (1.0 + np.conj(w))


def _filtered_pulse(t_ms: np.ndarray, start_ms: float = 0.0, dur_ms: float = 400.0, amp: float = 3.0, tau_f: float = 20.0) -> np.ndarray:
    raw = np.where((t_ms >= start_ms) & (t_ms <= start_ms + dur_ms), amp, 0.0)
    out = np.zeros_like(raw)
    dt = float(t_ms[1] - t_ms[0])
    gain = dt / tau_f
    cur = 0.0
    for i in range(len(raw)):
        cur += gain * (raw[i] - cur)
        out[i] = cur
    return out


def simulate_beta_rebound(
    kv_values: Sequence[float] = (0.5, 1.0, 1.5),
    eta_0: float = 1.0,
    kappa_s: float = 1.0,
    tau: float = 15.0,
    alpha: float = 0.1,
    gamma: float = 0.5,
    dt: float = 0.1,
    t_pre_ms: float = 500.0,
    t_post_ms: float = 2000.0,
) -> Dict[float, Dict[str, np.ndarray]]:
    """Simulate Fig. 3 beta rebound using ``make_single_pop_model`` RK4 integration."""
    t_ms = np.arange(-t_pre_ms, t_post_ms, dt, dtype=np.float64)
    pulse = _filtered_pulse(t_ms, start_ms=0.0, dur_ms=400.0, amp=3.0)
    results: Dict[float, Dict[str, np.ndarray]] = {}
    for kv in kv_values:
        m = make_single_pop_model(eta_0=eta_0, kappa_v=kv, kappa_s=kappa_s, tau=tau, alpha=alpha, gamma=gamma)
        y = np.array([0.02, 0.0, 0.02, 0.02], dtype=np.float64).reshape(4, 1, 1)
        out = np.empty((len(t_ms), 4), dtype=np.float64)
        for i in range(len(t_ms)):
            c = np.array([[pulse[i]]], dtype=np.float64)
            k1 = m.dfun(y, c)
            k2 = m.dfun(y + 0.5 * dt * k1, c)
            k3 = m.dfun(y + 0.5 * dt * k2, c)
            k4 = m.dfun(y + dt * k3, c)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[0] = max(y[0], 0.0)
            out[i] = y[:, 0, 0]
        # Downsample 10x to 1 ms (1000 Hz) for clean spectrograms
        ds = max(1, int(round(1.0 / dt)))
        t_ds, y_ds = t_ms[::ds], out[::ds]
        z = conformal_kuramoto(y_ds[:, 0], y_ds[:, 1], tau)
        results[float(kv)] = {"t_ms": t_ds, "R": y_ds[:, 0], "V": y_ds[:, 1], "U": y_ds[:, 2], "kappa_s": kappa_s, "Z_abs": np.abs(z), "fs_hz": 1000.0 / (dt * ds)}
    return results


def single_pop_steady_state(kv: float, eta_0: float, ks: float = 1.0, tau: float = 15.0, gamma: float = 0.5) -> Tuple[float, float]:
    """Solve fixed point (R0, V0) of Eqs. (3)–(4) globally via exact quartic in V.

    Eliminating ``R = c0 / (kv - 2V)`` with ``c0 = gamma / (pi * tau)`` yields
    ``(eta_0 + V^2) (kv - 2V)^2 + ks * c0 * (kv - 2V) - gamma^2 = 0``.
    Picking the real root with ``V < kv / 2`` guarantees ``R0 > 0`` without
    local-solver failures.
    """
    c0 = gamma / (np.pi * tau)
    p_lin = np.array([-2.0, kv], dtype=np.float64)
    p1 = np.polymul(np.array([1.0, 0.0, eta_0], dtype=np.float64), np.polymul(p_lin, p_lin))
    p2 = ks * c0 * p_lin
    poly = p1 + np.pad(p2, (len(p1) - len(p2), 0))
    poly[-1] -= gamma * gamma
    roots = np.roots(poly)
    real_v = np.sort(np.real(roots[np.abs(np.imag(roots)) < 1e-8]))
    phys = [float(v) for v in real_v if v < 0.5 * kv]
    v0 = phys[-1]
    r0 = c0 / (kv - 2.0 * v0)
    return float(r0), float(v0)


def single_pop_max_eig_real(kv: float, eta_0: float, ks: float = 1.0, tau: float = 15.0, alpha: float = 0.5, gamma: float = 0.5) -> float:
    """Maximum real part of the 4x4 Jacobian eigenvalue at the steady state."""
    r0, v0 = single_pop_steady_state(kv, eta_0, ks=ks, tau=tau, gamma=gamma)
    jac = np.array([
        [(-kv + 2.0 * v0) / tau, 2.0 * r0 / tau, 0.0, 0.0],
        [-2.0 * (np.pi * tau) ** 2 * r0 / tau, 2.0 * v0 / tau, ks / tau, 0.0],
        [0.0, 0.0, -alpha, alpha],
        [alpha, 0.0, 0.0, -alpha],
    ], dtype=np.float64)
    return float(np.max(np.real(np.linalg.eigvals(jac))))


def _find_hopf_curve(
    kv_grid: np.ndarray,
    gamma: float,
    ks: float,
    tau: float,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trace the Hopf locus ``max Re(lambda) = 0`` across ``kv_grid``."""
    e_grid = np.linspace(-0.5, 1.5, 161)
    ks_ok, es_ok = [], []
    for k in kv_grid:
        eig_vals = [single_pop_max_eig_real(float(k), float(e), ks=ks, tau=tau, alpha=alpha, gamma=gamma) for e in e_grid]
        bracket = next(((e_grid[i], e_grid[i + 1]) for i in range(len(eig_vals) - 1) if eig_vals[i] < 0.0 <= eig_vals[i + 1]), None)
        if bracket is None:
            continue
        e_h = optimize.brentq(
            lambda e, kk=float(k): single_pop_max_eig_real(kk, e, ks=ks, tau=tau, alpha=alpha, gamma=gamma),
            float(bracket[0]),
            float(bracket[1]),
            xtol=1e-5,
        )
        ks_ok.append(float(k))
        es_ok.append(float(e_h))
    return np.array(ks_ok), np.array(es_ok)


def run_fig5_bifurcation_analysis(
    kv_vals: Sequence[float] = np.linspace(0.2, 2.0, 19),
    eta_0: float = 1.0,
    ks: float = 1.0,
    tau: float = 15.0,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> Dict[str, object]:
    """Fig. 5a–b: 1D Hopf bifurcation envelope via ``backend.sweep`` + 2D Hopf loci."""
    kv_arr = np.asarray(kv_vals, dtype=np.float64)
    model = make_single_pop_model(eta_0=eta_0, kappa_v=1.0, kappa_s=ks, tau=tau, alpha=alpha, gamma=gamma)
    sn = Subnetwork(name="s1", model=model, scheme=integrators.RungeKutta4thOrderDeterministic(dt=0.1), nnodes=1, monitors=[monitors.TemporalAverage(period=0.5)])
    ns = NetworkSet(subnets=[sn]).configure()
    ic = np.array([[[0.03]], [[0.1]], [[0.03]], [[0.03]]], dtype=np.float32)
    sw = backend.sweep(ns, 12000, params={"model.kappa_v": kv_arr}, grid=False, initial_states=[ic], n_workers=4, monitor_period=5, device="cpu")
    r_all = sw.tavg["s1"][:, :, 0, 0, 0]
    tail = slice(r_all.shape[1] // 2, r_all.shape[1])
    r_min, r_max = np.min(r_all[:, tail], axis=1), np.max(r_all[:, tail], axis=1)
    r_fp = np.array([single_pop_steady_state(k, eta_0, ks=ks, tau=tau, gamma=gamma)[0] for k in kv_arr])
    max_re = np.array([single_pop_max_eig_real(k, eta_0, ks=ks, tau=tau, alpha=alpha, gamma=gamma) for k in kv_arr])

    kv_grid = np.linspace(0.55, 2.0, 36)
    hopf_curves = {g: _find_hopf_curve(kv_grid, g, ks, tau, alpha) for g in (0.3, 0.5, 0.7)}
    return {"kv": kv_arr, "r_min": r_min, "r_max": r_max, "r_fp": r_fp, "max_re": max_re, "hopf_curves": hopf_curves}


def run_fig6_ei_simulation(sim_len_ms: float = 1000.0, dt: float = 0.02) -> Dict[str, np.ndarray | str]:
    """Run exact 12D E–I population (Fig. 6) via TVB C++ ``mosaic.Simulator``."""
    model = make_ei_pop_model(eta_0E=5.0, eta_0I=-3.0, kappa_vE=0.5, kappa_vI=0.5)
    sn = Subnetwork(
        name="ei",
        model=model,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=1,
        monitors=[monitors.SubSample(period=0.2)],
    )
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=sim_len_ms, backend="cpp").configure()
    ic = np.zeros((12, 1, 1), dtype=np.float32)
    ic[0, 0, 0] = ic[2, 0, 0] = 0.1
    ic[4:, 0, 0] = 0.05
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["ei"][0]
    re, ve, ri, vi = [y[:, i, 0, 0].astype(np.float64) for i in range(4)]
    ze = conformal_kuramoto(re, ve, 1.0)
    zi = conformal_kuramoto(ri, vi, 1.0)
    return {"t_ms": t_ms, "R_E": re, "V_E": ve, "R_I": ri, "V_I": vi, "Z_E": ze, "Z_I": zi, "fs_hz": 5000.0, "backend": sim.backend}


def dispersion_poly_1d(lam: complex, k: float, c: float, kv: float, eta_0: float = 1.0, ks: float = 10.0, tau: float = 15.0, alpha: float = 0.5, gamma: float = 0.5) -> complex:
    """Exact 1D brain-wave dispersion relation E(lambda, k) from Eq. (38).

    Uses the exact Fourier–Laplace transform of ``w(x) = (|x| - 1) exp(-|x|)``:
    ``w_hat(k, lam) = -2 * (p * q - (p^2 - k^2)) / q^2`` with ``p = 1 + lam / c``
    and ``q = p^2 + k^2`` (correcting the printed typo in Eq. 46 of the paper).
    """
    r0, v0 = single_pop_steady_state(kv, eta_0, ks=0.0, tau=tau, gamma=gamma)
    det_a = (tau * lam + kv - 2.0 * v0) * (tau * lam - 2.0 * v0) + 4.0 * (np.pi * tau * r0) ** 2
    p_c = 1.0 + lam / c
    q_c = p_c * p_c + k * k
    return det_a * (1.0 + lam / alpha) ** 2 * q_c * q_c + 4.0 * ks * r0 * (p_c * q_c - (p_c * p_c - k * k))


def _max_dispersion_real_part(
    c: float,
    kv: float,
    r0: float,
    v0: float,
    k_modes: np.ndarray,
    *,
    tau: float = 15.0,
    alpha: float = 0.5,
    ks: float = 10.0,
) -> float:
    """Compute max Re(lambda(k)) across ``k_modes`` for the exact degree-8 polynomial."""
    a_lin = 1.0 / c
    p_c = np.array([a_lin, 1.0], dtype=np.float64)
    p_p2 = np.polymul(p_c, p_c)
    p_det = np.array([tau * tau, tau * (kv - 4.0 * v0), (kv - 2.0 * v0) * (-2.0 * v0) + 4.0 * (np.pi * tau * r0) ** 2])
    inv_a = 1.0 / alpha
    p_syn = np.polymul(np.array([inv_a, 1.0]), np.array([inv_a, 1.0]))
    p_base = np.polymul(p_det, p_syn)
    best = -1e9
    for k in k_modes:
        k2 = np.array([0.0, 0.0, float(k * k)])
        p_q = p_p2 + k2
        t1 = np.polymul(p_base, np.polymul(p_q, p_q))
        p_pq = np.polymul(p_c, p_q)
        p_diff = p_pq - np.pad(p_p2 - k2, (len(p_pq) - len(p_p2), 0))
        t2 = 4.0 * ks * r0 * p_diff
        poly = t1 + np.pad(t2, (len(t1) - len(t2), 0))
        max_r = float(np.max(np.real(np.roots(poly))))
        if max_r > best:
            best = max_r
    return best


def compute_1d_turing_boundary(
    c_vals: Sequence[float],
    kv_vals: Sequence[float],
    n_k: int = 32,
    *,
    eta_0: float = 1.0,
    ks: float = 10.0,
    tau: float = 15.0,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> np.ndarray:
    """Evaluate max Re(lambda(k)) across k in [0, 2.5] on a (c, kappa_v) grid (Fig. 8)."""
    k_modes = np.linspace(0.0, 2.5, n_k)
    out = np.zeros((len(kv_vals), len(c_vals)), dtype=np.float64)
    for i, kv in enumerate(kv_vals):
        r0, v0 = single_pop_steady_state(float(kv), eta_0, ks=0.0, tau=tau, gamma=gamma)
        for j, c in enumerate(c_vals):
            out[i, j] = _max_dispersion_real_part(float(c), float(kv), r0, v0, k_modes, tau=tau, alpha=alpha, ks=ks)
    return out


def plot_fig3_beta_rebound(res: Dict[float, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 3: |Z|, synaptic current kappa_s * U, and beta spectrogram."""
    fig, axes = plt.subplots(3, 3, figsize=(13.2, 7.6), sharex=True)
    for col, (kv, d) in enumerate(res.items()):
        t = d["t_ms"]
        axes[0, col].plot(t, d["Z_abs"], color="#1d4ed8", lw=0.8)
        axes[0, col].set_title(rf"({chr(97+col)})  $\kappa_v = {kv:g}$", fontweight="bold")
        axes[0, col].set_ylim(0, 1.0)
        axes[0, col].grid(alpha=0.2)

        axes[1, col].plot(t, float(d.get("kappa_s", 1.0)) * d["U"], color="#dc2626", lw=0.8)
        axes[1, col].grid(alpha=0.2)

        f, ts, sxx = signal.spectrogram(d["U"] - d["U"].mean(), fs=d["fs_hz"], nperseg=256, noverlap=224)
        mask = (f >= 10.0) & (f <= 35.0)
        axes[2, col].pcolormesh(ts * 1000.0 + t[0], f[mask], np.sqrt(sxx[mask]), shading="gouraud", cmap="viridis")
        axes[2, col].set_xlabel("Time (ms)")
        if col == 0:
            axes[0, col].set_ylabel(r"$|Z|$")
            axes[1, col].set_ylabel(r"Synaptic current $\kappa_s U$")
            axes[2, col].set_ylabel("Frequency (Hz)")
    fig.suptitle("Byrne et al. (2022) Fig. 3 — Gap-Junction Control of Beta Rebound", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_fig5_bifurcations(res: Dict[str, object]) -> plt.Figure:
    """Fig. 5: 1D Hopf bifurcation envelope and 2D (kappa_v, eta_0) Hopf loci."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    kv = res["kv"]
    stable = res["max_re"] < 0.0
    axes[0].plot(kv[stable], res["r_fp"][stable], color="#dc2626", lw=1.8, label="Stable FP")
    axes[0].plot(kv[~stable], res["r_fp"][~stable], color="#111827", ls="--", lw=1.5, label="Unstable FP")
    osc = ~stable
    if np.any(osc):
        axes[0].plot(kv[osc], res["r_min"][osc], color="#16a34a", lw=1.8, label="LC min/max (sweep)")
        axes[0].plot(kv[osc], res["r_max"][osc], color="#16a34a", lw=1.8)
    axes[0].set_title(r"A  1D Hopf Bifurcation ($\eta_0 = 1, \gamma = 0.5$)", fontweight="bold")
    axes[0].set_xlabel(r"Gap-junction coupling $\kappa_v$")
    axes[0].set_ylabel("Firing rate $R$ ($\\mathrm{ms}^{-1}$)\n[Fig. 5a: $15\\times$ rescaled to $\\tau R$]")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.2)

    styles = {0.3: ("--", "#2563eb"), 0.5: (":", "#dc2626"), 0.7: ("-", "#16a34a")}
    for g, (k_c, e_c) in res["hopf_curves"].items():
        ls, col = styles[g]
        axes[1].plot(k_c, e_c, ls=ls, color=col, lw=1.9, label=rf"$\gamma = {g:g}$")
    axes[1].set_title(r"B  Two-Parameter Hopf Locus ($\kappa_v, \eta_0$)", fontweight="bold")
    axes[1].set_xlabel(r"$\kappa_v$")
    axes[1].set_ylabel(r"Excitability $\eta_0$")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Byrne et al. (2022) Fig. 5 — Single-Population Bifurcation Structure", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_fig6_ei_bursts(ei_res: Dict[str, np.ndarray | str]) -> plt.Figure:
    """Fig. 6: E–I population firing rate, voltage, Kuramoto |Z| and Welch PSD."""
    t = ei_res["t_ms"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.4))
    axes[0, 0].plot(t, ei_res["R_E"], color="#0f766e", lw=0.8, label=r"$R_E$")
    axes[0, 0].plot(t, ei_res["R_I"], color="#0284c7", lw=0.7, alpha=0.65, label=r"$R_I$")
    axes[0, 0].set_title(r"A  Population Firing Rates ($R_E, R_I$)", fontweight="bold")
    axes[0, 0].set_ylabel("Rate"); axes[0, 0].legend(frameon=False, fontsize=8); axes[0, 0].grid(alpha=0.2)

    axes[0, 1].plot(t, np.abs(ei_res["Z_E"]), color="#16a34a", lw=0.8, label=r"$|Z_E|$")
    axes[0, 1].plot(t, np.abs(ei_res["Z_I"]), color="#7c3aed", lw=0.7, alpha=0.7, label=r"$|Z_I|$")
    axes[0, 1].set_title(r"B  Within-Population Synchrony ($|Z_E|, |Z_I|$)", fontweight="bold")
    axes[0, 1].set_ylabel("|Z|"); axes[0, 1].legend(frameon=False, fontsize=8); axes[0, 1].grid(alpha=0.2)

    axes[1, 0].plot(t, ei_res["V_E"], color="#d97706", lw=0.8, label=r"$V_E$")
    axes[1, 0].plot(t, ei_res["V_I"], color="#dc2626", lw=0.7, alpha=0.65, label=r"$V_I$")
    axes[1, 0].set_title(r"C  Mean Membrane Potentials ($V_E, V_I$)", fontweight="bold")
    axes[1, 0].set_xlabel("Time (ms)"); axes[1, 0].set_ylabel("V"); axes[1, 0].legend(frameon=False, fontsize=8); axes[1, 0].grid(alpha=0.2)

    sig = ei_res["R_E"][len(ei_res["R_E"]) // 10 :]
    nperseg = min(2048, len(sig))
    freqs, psd = compute_welch_psd(sig, fs=float(ei_res["fs_hz"]), nperseg=nperseg)
    f_pk = compute_peak_frequency(freqs, psd, band=(1.0, 200.0))
    df_hz = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 0.0
    axes[1, 1].semilogy(freqs, psd + 1e-12, color="#1f77b4", lw=1.3)
    axes[1, 1].set_xlim(0, 200)
    axes[1, 1].set_title(f"D  Welch PSD of $R_E$ (pk ≈ {f_pk:.1f} Hz, Δf={df_hz:.1f} Hz)", fontweight="bold")
    axes[1, 1].set_xlabel("Frequency (Hz)"); axes[1, 1].set_ylabel("PSD"); axes[1, 1].grid(alpha=0.2)

    fig.suptitle("Byrne et al. (2022) Fig. 6 — E–I Bursting Dynamics (12D ExprVm)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_fig8_dispersion(c_vals: np.ndarray, kv_vals: np.ndarray, max_re: np.ndarray) -> plt.Figure:
    """Fig. 8 (left): 1D brain-wave PDE instability boundary (Eq. 46)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    vmax = float(np.max(np.abs(max_re)))
    im = ax.contourf(c_vals, kv_vals, max_re, levels=20, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.contour(c_vals, kv_vals, max_re, levels=[0.0], colors=["#111827"], linewidths=2.0)
    ax.set_xlabel("Axonal conduction speed $c$")
    ax.set_ylabel(r"Gap-junction coupling $\kappa_v$")
    ax.set_title(r"Byrne et al. (2022) Fig. 8 — 1D Neural Field Instability ($\max \mathrm{Re}\,\lambda(k) = 0$)", fontweight="bold")
    fig.colorbar(im, ax=ax, label=r"$\max_k \mathrm{Re}(\lambda(k))$")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def ref_image_path(filename: str) -> pathlib.Path | None:
    """Return cached CC-BY reference PNG path if present."""
    p = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "byrne2022" / filename
    return p if p.exists() else None
