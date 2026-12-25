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
"""Rabuffo et al. (2025/2026) ion-exchange HH mean-field ExprVm model & helpers.

Reference:
    Rabuffo, G., Bandyopadhyay, A., Calabrese, C., Gudibanda, K., Depannemaecker, D.,
    Takarabe, L. M., Chatterjee, S., Saggio, M. L., Desroches, M., Ivanov, A.,
    Linne, M.-L., Bernard, C., Petkoski, S., & Jirsa, V. (2026).
    Biophysically inspired mean-field model of neuronal populations driven by
    ion-exchange mechanisms. eLife, 104249. https://doi.org/10.7554/eLife.104249
    (PMC13626649; CC-BY 4.0)
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from tvb.analyzers.complexity import compute_lzc, compute_spectral_entropy
from tvb.analyzers.spectral import compute_peak_frequency, compute_welch_psd
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

# Exact Table 1 biophysical parameters (Rabuffo et al., eLife 104249)
TABLE1_PARAMS: Dict[str, float] = {
    "C_m": 1.0,        # nF
    "tau_n": 4.0,      # ms
    "g_Cl": 7.5,       # nS
    "g_K": 22.0,       # nS
    "g_Na": 40.0,      # nS
    "g_Kl": 0.12,      # nS
    "g_Nal": 0.02,     # nS
    "omega_i": 2160.0, # um^3
    "omega_e": 720.0,  # um^3
    "beta": 3.0,       # omega_i / omega_e
    "gamma": 0.04,     # mol / C
    "eps": 0.001,      # mHz (slow bath diffusion rate)
    "rho": 250.0,      # pA (max Na/K pump current)
    "K0_ext": 4.8,     # mM
    "K0_int": 130.0,   # mM
    "Na0_ext": 138.0,  # mM
    "Na0_int": 16.0,   # mM
    "Cl0_ext": 112.0,  # mM
    "Cl0_int": 5.0,    # mM
}

NODE_LABELS: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F")


def _single_neuron_currents(
    v: float | np.ndarray,
    n: float | np.ndarray,
    dki: float | np.ndarray,
    kg: float | np.ndarray,
    p: Dict[str, float] = TABLE1_PARAMS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ionic currents (Eqs. 2–4) and extracellular potassium [K+]_ext."""
    dnai = -dki
    ki = np.maximum(p["K0_int"] + dki, 1e-3)
    nai = np.maximum(p["Na0_int"] + dnai, 1e-3)
    nae = np.maximum(p["Na0_ext"] - p["beta"] * dnai, 1e-3)
    ke = np.maximum(p["K0_ext"] - p["beta"] * dki + kg, 1e-3)
    m_inf = 1.0 / (1.0 + np.exp(np.clip((-22.0 - v) / 15.0, -50.0, 50.0)))
    h_val = 1.1 - 1.0 / (1.0 + np.exp(np.clip(-8.0 * (n - 0.4), -50.0, 50.0)))
    i_na = (p["g_Nal"] + p["g_Na"] * m_inf * h_val) * (v - 26.64 * np.log(nae / nai))
    i_k = (p["g_Kl"] + p["g_K"] * n) * (v - 26.64 * np.log(ke / ki))
    i_cl = p["g_Cl"] * (v + 26.64 * np.log(p["Cl0_ext"] / p["Cl0_int"]))
    i_pump = (
        p["rho"]
        / (1.0 + np.exp(np.clip(10.5 - 0.5 * nai, -50.0, 50.0)))
        / (1.0 + np.exp(np.clip(5.5 - ke, -50.0, 50.0)))
    )
    return i_na, i_k, i_cl, i_pump, ke


def single_neuron_rhs(t: float, y: Sequence[float], k_bath: float) -> List[float]:
    """Single HH-type neuron with ion exchange (Eq. 1)."""
    del t
    v, n, dki, kg = y
    p = TABLE1_PARAMS
    i_na, i_k, i_cl, i_pump, ke = _single_neuron_currents(v, n, dki, kg, p)
    n_inf = 1.0 / (1.0 + np.exp(np.clip((-30.0 - v) / 5.0, -50.0, 50.0)))
    dv = -(i_cl + i_na + i_k + i_pump) / p["C_m"]
    dn = (n_inf - n) / p["tau_n"]
    ddki = -(p["gamma"] / p["omega_i"]) * (i_k - 2.0 * i_pump)
    dkg = p["eps"] * (k_bath - ke)
    return [float(dv), float(dn), float(ddki), float(dkg)]


def simulate_single_neuron_regimes(
    k_baths: Sequence[float] = (5.5, 11.5, 15.5, 22.0),
    t_end_ms: float = 400.0,
) -> Dict[float, Dict[str, np.ndarray]]:
    """Simulate Eq. (1) across [K+]_bath values using bath-matched initial [K+]_ext.

    Initial state ``y0 = [-65.0 mV, 0.05, 0.0, K_bath - K0_ext]`` sets
    ``[K+]_ext(0) = K_bath`` so all four conditions begin at their own bath
    concentration rather than sharing a single elevated ``11.3 mM`` state.
    """
    results: Dict[float, Dict[str, np.ndarray]] = {}
    t_eval = np.linspace(0.0, t_end_ms, int(t_end_ms * 4) + 1)
    k0_ext = TABLE1_PARAMS["K0_ext"]
    for kb in k_baths:
        y0 = [-65.0, 0.05, 0.0, float(kb) - k0_ext]
        sol = solve_ivp(
            lambda t, y, b=kb: single_neuron_rhs(t, y, b),
            (0.0, t_end_ms),
            y0,
            t_eval=t_eval,
            method="Radau",
            rtol=1e-5,
            atol=1e-7,
        )
        ke = k0_ext - TABLE1_PARAMS["beta"] * sol.y[2] + sol.y[3]
        results[float(kb)] = {"t_ms": sol.t, "V": sol.y[0], "n": sol.y[1], "K_ext": ke}
    return results


def fit_cubic_nullcline_parabolas(
    n_val: float = 0.1,
    dki_val: float = 0.0,
    kg_val: float = 0.0,
) -> Dict[str, float | np.ndarray]:
    """Fit step-wise quadratic approximation (Fig. 2c–d) to Eq. (1) voltage nullcline."""
    v_grid = np.linspace(-80.0, 30.0, 441)
    i_na, i_k, i_cl, i_pump, _ = _single_neuron_currents(v_grid, n_val, dki_val, kg_val)
    fv = -(i_cl + i_na + i_k + i_pump) / TABLE1_PARAMS["C_m"]
    d2 = np.gradient(np.gradient(fv, v_grid), v_grid)
    infl_idx = int(np.argmin(np.abs(d2[40:-40]))) + 40
    v_star = float(v_grid[infl_idx])

    lm = int(np.argmin(fv[:infl_idx]))
    cm, im = float(v_grid[lm]), float(fv[lm])
    ml = (v_grid >= -75.0) & (v_grid <= v_star)
    rm = float(np.sum((fv[ml] - im) * (v_grid[ml] - cm) ** 2) / np.sum((v_grid[ml] - cm) ** 4))

    rm_idx = int(np.argmax(fv[infl_idx:])) + infl_idx
    cp, ip = float(v_grid[rm_idx]), float(fv[rm_idx])
    mr = (v_grid >= v_star) & (v_grid <= 25.0)
    rp = float(np.sum((fv[mr] - ip) * (v_grid[mr] - cp) ** 2) / np.sum((v_grid[mr] - cp) ** 4))

    approx = np.where(
        v_grid <= v_star,
        rm * (v_grid - cm) ** 2 + im,
        rp * (v_grid - cp) ** 2 + ip,
    )
    return {
        "V": v_grid,
        "fV": fv,
        "approx": approx,
        "V_star": v_star,
        "c_minus": cm,
        "I_minus": im,
        "R_minus": rm,
        "c_plus": cp,
        "I_plus": ip,
        "R_plus": rp,
    }


def make_ion_exchange_mf_model(
    *,
    k_bath: float = 5.5,
    eta_bar: float = -100.0,
    delta: float = 1.0,
    j_syn: float = 1.0,
    g_coupling: float = 0.0,
    r_minus: float = 0.039,
    r_plus: float = -0.088,
    r2_scale: float = 0.1,
    c_minus: float = -72.7,
    c_plus: float = -9.5,
    v_star: float = -32.4,
    e_syn: float = 0.0,
    name: str = "IonExchangeMFExpr",
) -> models.ExprModel:
    """Build Eq. (38) + Eq. (40) mean-field model via ``ExprModel.from_equations``.

    A smooth ``tanh`` transition of width ``1.5 mV`` around ``V_star`` replaces the
    piecewise branch so the RHS compiles cleanly to C++ ``ExprVm`` and remains
    differentiable across ``V_star``.

    Note on curvature rescaling & Eq. (38) ``r^2`` compensation:
        ``fit_cubic_nullcline_parabolas(0.1, 0.0, 0.0)`` yields
        ``R_minus = 0.3898, R_plus = -0.8772``; the default parameters
        ``r_minus = 0.039, r_plus = -0.088`` apply a **0.1×** stiffness
        rescaling so that ``dt = 0.02–0.05 ms`` RK4 integration preserves clear
        quiescent-to-bursting separation around ``eta_bar = -100``. Without
        compensation, scaling ``R_minus`` and ``R_plus`` by ``0.1×`` inflates
        ``-R_pm * (pi / R_minus)^2 * r^2`` by **10×** (``R_minus``: ``253.2`` vs.
        ``25.32``; ``R_plus``: ``569.8`` vs. ``56.98``). The default ``r2_scale = 0.1``
        cancels that inflation explicitly on both branches so the ``r^2`` damping
        matches the unscaled Eq. (38) coefficients (``25.3`` / ``57.0``),
        restoring depolarization block at ``K_bath = 22.0 mM`` (``V ≈ -26.1 mV``,
        matching Eq. (1) single neuron at ``-30.5 mV``).
    """
    p = TABLE1_PARAMS
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("r", "V", "n", "dKi", "Kg"),
        params={
            "K_bath": (k_bath, 0.0, 40.0),
            "eta_bar": (eta_bar, -300.0, 100.0),
            "Delta": (delta, 0.01, 10.0),
            "J": (j_syn, 0.0, 50.0),
            "G": (g_coupling, 0.0, 500.0),
            "R_minus": (r_minus, 0.001, 2.0),
            "R_plus": (r_plus, -2.0, -0.001),
            "r2_scale": (r2_scale, 0.01, 10.0),
            "c_minus": (c_minus, -100.0, 0.0),
            "c_plus": (c_plus, -60.0, 40.0),
            "V_star": (v_star, -70.0, 20.0),
            "E_syn": (e_syn, -100.0, 40.0),
            "eps": (p["eps"], 1e-5, 0.1),
            "tau_n": (p["tau_n"], 0.5, 40.0),
        },
        intermediates=(
            ("dNai", "-dKi"),
            ("Ki", "max(130.0 + dKi, 0.1)"),
            ("Nai", "max(16.0 + dNai, 0.1)"),
            ("Nae", "max(138.0 - 3.0 * dNai, 0.1)"),
            ("Ke", "max(4.8 - 3.0 * dKi + Kg, 0.1)"),
            ("n_inf", "1.0 / (1.0 + exp(clip((-30.0 - V) / 5.0, -50.0, 50.0)))"),
            ("m_inf", "1.0 / (1.0 + exp(clip((-22.0 - V) / 15.0, -50.0, 50.0)))"),
            ("h_val", "1.1 - 1.0 / (1.0 + exp(clip(-8.0 * (n - 0.4), -50.0, 50.0)))"),
            ("I_Na", "(0.02 + 40.0 * m_inf * h_val) * (V - 26.64 * log(Nae / Nai))"),
            ("I_K", "(0.12 + 22.0 * n) * (V - 26.64 * log(Ke / Ki))"),
            ("I_Cl", "7.5 * (V + 26.64 * log(112.0 / 5.0))"),
            ("I_pump", "250.0 / (1.0 + exp(clip(10.5 - 0.5 * Nai, -50.0, 50.0))) / (1.0 + exp(clip(5.5 - Ke, -50.0, 50.0)))"),
            ("sw", "0.5 * (1.0 + tanh((V - V_star) / 1.5))"),
            ("R_pm", "(1.0 - sw) * R_minus + sw * R_plus"),
            ("c_pm", "(1.0 - sw) * c_minus + sw * c_plus"),
            ("r_pos", "max(r, 0.0)"),
        ),
        equations={
            "r": "R_minus * Delta / pi + 2.0 * R_pm * (V - c_pm) * r_pos - J * r_pos * r_pos",
            "V": "-(I_Cl + I_Na + I_K + I_pump) - r2_scale * R_pm * (pi / R_minus) * (pi / R_minus) * r_pos * r_pos + J * r_pos * (E_syn - V) + eta_bar + G * c_r * (E_syn - V)",
            "n": "(n_inf - n) / tau_n",
            "dKi": "-(0.04 / 2160.0) * (I_K - 2.0 * I_pump)",
            "Kg": "eps * (K_bath - Ke)",
        },
        coupling_terms=("c_r",),
        cvar=[0],
        ranges={"r": (0.0, 2.0), "V": (-100.0, 40.0), "n": (0.0, 1.0), "dKi": (-10.0, 10.0), "Kg": (-5.0, 25.0)},
        boundaries={"r": (0.0, 10.0), "n": (0.0, 1.0), "dKi": (-50.0, 50.0), "Kg": (-5.0, 40.0)},
        voi=("r", "V", "n", "dKi", "Kg"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Rabuffo et al. (eLife 104249) 5D ion-exchange mean-field model (Eqs. 38 & 40).",
    )
    return cls()


def build_six_node_weights(seed: int = 7) -> np.ndarray:
    """Create random symmetric 6-node connectome (A–F) with zero diagonal (Fig. 6a)."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.15, 1.0, size=(6, 6))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    return w


def build_six_node_mosaic(
    weights: np.ndarray,
    *,
    k_bath_vec: np.ndarray | None = None,
    g_coupling: float = 0.0,
    dt: float = 0.02,
    tavg_period: float = 1.0,
) -> Tuple[NetworkSet, np.ndarray]:
    """Build the 6-node (A–F) ion-exchange network in TVB ``mosaic``."""
    n = weights.shape[0]
    if k_bath_vec is None:
        k_bath_vec = np.array([5.5, 5.5, 5.5, 15.5, 5.5, 5.5], dtype=np.float64)
    model = make_ion_exchange_mf_model(eta_bar=-100.0, g_coupling=g_coupling)
    model.K_bath = np.asarray(k_bath_vec, dtype=np.float64)
    sn = Subnetwork(
        name="ctx6",
        model=model,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    sn.projections = [
        intra(sn, "r", "r", weights=weights, lengths=np.zeros_like(weights), cv=10.0, coupling=Linear(a=1.0))
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    ic = np.zeros((5, n, 1), dtype=np.float32)
    ic[0, :, 0] = 0.05
    ic[1, :, 0] = -60.0
    ic[2, :, 0] = 0.05
    ic[3, :, 0] = 0.0
    ic[4, :, 0] = np.maximum(k_bath_vec - TABLE1_PARAMS["K0_ext"], 0.0)
    return ns, ic


def run_six_node_experiment(
    weights: np.ndarray,
    g_coupling: float = 0.0,
    sim_len_ms: float = 700.0,
    dt: float = 0.02,
    tavg_period: float = 1.0,
) -> Dict[str, np.ndarray | str | float]:
    """Run one 6-node (A–F) ion-exchange network simulation and compute metrics."""
    ns, ic = build_six_node_mosaic(weights, g_coupling=g_coupling, dt=dt, tavg_period=tavg_period)
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["ctx6"][0]
    r_tn = y[:, 0, :, 0].astype(np.float64)
    v_tn = y[:, 1, :, 0].astype(np.float64)
    dki_tn = y[:, 3, :, 0].astype(np.float64)
    kg_tn = y[:, 4, :, 0].astype(np.float64)
    ke_tn = TABLE1_PARAMS["K0_ext"] - TABLE1_PARAMS["beta"] * dki_tn + kg_tn
    tail = slice(len(t_ms) // 3, len(t_ms))
    fs_hz = 1000.0 / tavg_period
    ptp_v = np.ptp(v_tn[tail], axis=0)
    lzc_vals = np.array([compute_lzc(v_tn[tail, i]) for i in range(6)], dtype=np.float64)
    spec_ent = np.array([compute_spectral_entropy(v_tn[tail, i]) for i in range(6)], dtype=np.float64)
    return {
        "t_ms": t_ms, "r": r_tn, "V": v_tn, "K_ext": ke_tn, "ptp_V": ptp_v,
        "lzc": lzc_vals, "spec_ent": spec_ent, "fs_hz": fs_hz, "backend": sim.backend,
    }


def run_kbath_eta_sweep(
    k_vals: Sequence[float] = (4.5, 6.5, 9.0, 12.0, 15.5, 19.0),
    eta_vals: Sequence[float] = (-135.0, -120.0, -105.0, -100.0, -90.0, -75.0),
    n_steps: int = 8000,
    dt: float = 0.05,
) -> Dict[str, np.ndarray]:
    """2D ``backend.sweep`` over ``(K_bath, eta_bar)`` with bath-matched ``Kg(0)``."""
    k_arr = np.asarray(k_vals, dtype=np.float64)
    e_arr = np.asarray(eta_vals, dtype=np.float64)
    ptp_v = np.zeros((len(k_arr), len(e_arr)), dtype=np.float64)
    mean_r = np.zeros((len(k_arr), len(e_arr)), dtype=np.float64)
    k0_ext = TABLE1_PARAMS["K0_ext"]
    for i, kb in enumerate(k_arr):
        model = make_ion_exchange_mf_model(k_bath=float(kb), g_coupling=0.0)
        sn = Subnetwork(
            name="node",
            model=model,
            scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
            nnodes=1,
            monitors=[monitors.TemporalAverage(period=1.0)],
        )
        ns = NetworkSet(subnets=[sn]).configure()
        kg0 = max(float(kb) - k0_ext, 0.0)
        ic = np.array([[[0.05]], [[-60.0]], [[0.05]], [[0.0]], [[kg0]]], dtype=np.float32)
        sw = backend.sweep(
            ns,
            n_steps,
            params={"model.eta_bar": e_arr},
            grid=False,
            initial_states=[ic],
            n_workers=4,
            monitor_period=20,
            device="cpu",
        )
        v_all = sw.tavg["node"][:, :, 1, 0, 0]
        r_all = sw.tavg["node"][:, :, 0, 0, 0]
        tail = slice(v_all.shape[1] // 2, v_all.shape[1])
        ptp_v[i] = np.ptp(v_all[:, tail], axis=1)
        mean_r[i] = np.mean(r_all[:, tail], axis=1)
    return {"k_vals": k_arr, "eta_vals": e_arr, "ptp_V": ptp_v, "mean_r": mean_r}


def plot_fig2_single_neuron_and_parabola(
    sn_res: Dict[float, Dict[str, np.ndarray]],
    pfit: Dict[str, float | np.ndarray],
) -> plt.Figure:
    """Fig. 2: Single HH-type neuron across [K+]_bath and piecewise parabola fit."""
    fig = plt.figure(figsize=(12.6, 6.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.15, 1.35], wspace=0.30, hspace=0.42)
    k_list = list(sn_res.keys())[:4]
    for idx, kb in enumerate(k_list):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        d = sn_res[kb]
        ax.plot(d["t_ms"], d["V"], lw=0.9, color="#1f77b4")
        ax.set_title(rf"$[K^+]_{{\mathrm{{bath}}}} = {kb:g}$ mM ($K_{{\mathrm{{ext}}}}\to {d['K_ext'][-1]:.1f}$ mM)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("V (mV)")
        ax.set_ylim(-90, 35)
        ax.grid(alpha=0.2)

    ax_p = fig.add_subplot(gs[:, 2])
    ax_p.plot(pfit["V"], pfit["fV"], lw=2.0, color="#111827", label=r"Cubic HH $dV/dt$ (Eq. 1)")
    ax_p.plot(pfit["V"], pfit["approx"], lw=1.7, ls="--", color="#d62728", label="Step-wise quadratic fit")
    ax_p.axvline(float(pfit["V_star"]), color="#6b7280", ls=":", lw=1.1, label=rf"$V^\star = {float(pfit['V_star']):.1f}$ mV")
    ax_p.axhline(0.0, color="#9ca3af", lw=0.8)
    ax_p.set_title("Piecewise Quadratic Fit (Fig. 2c–d)", fontsize=10, fontweight="bold")
    ax_p.set_xlabel("Membrane potential V (mV)")
    ax_p.set_ylabel(r"$dV/dt$ (mV/ms)")
    ax_p.legend(frameon=False, fontsize=8.5)
    ax_p.grid(alpha=0.2)
    fig.suptitle("Rabuffo et al. (eLife 104249) Fig. 2 — Single Neuron Ion-Exchange & Nullcline Fit", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.10, wspace=0.30, hspace=0.42)
    return fig


def plot_fig3_mf_regimes_and_sweep(
    mf_traces: Dict[float, Dict[str, np.ndarray]],
    sweep_res: Dict[str, np.ndarray],
) -> plt.Figure:
    """Mean-field regimes across [K+]_bath, Welch PSD, and 2D (K_bath, eta_bar) sweep."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]
    for c, (kb, d) in zip(colors, mf_traces.items()):
        axes[0].plot(d["t_ms"], d["V"], lw=0.9, color=c, label=rf"$K_{{\mathrm{{bath}}}}={kb:g}$ mM")
    axes[0].set_title("A  Mean-Field $\\bar{V}(t)$ (Eq. 38)", fontweight="bold", pad=40)
    axes[0].set_xlabel("Time (ms)")
    axes[0].set_ylabel(r"$\bar{V}$ (mV)")
    axes[0].legend(frameon=False, fontsize=7.6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    axes[0].grid(alpha=0.2)

    for c, (kb, d) in zip(colors, mf_traces.items()):
        sig = d["V"][len(d["V"]) // 3 :]
        freqs, psd = compute_welch_psd(sig, fs=float(d["fs_hz"]))
        f_pk = compute_peak_frequency(freqs, psd, band=(1.0, 200.0))
        axes[1].semilogy(freqs, psd + 1e-12, lw=1.2, color=c, label=rf"${kb:g}$ mM (pk {f_pk:.0f} Hz)")
    axes[1].set_xlim(0, 200)
    axes[1].set_title("B  Welch PSD of $\\bar{V}(t)$", fontweight="bold")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (mV²/Hz)")
    axes[1].legend(frameon=False, fontsize=7.8)
    axes[1].grid(alpha=0.2)

    k_v, e_v = sweep_res["k_vals"], sweep_res["eta_vals"]
    # Use categorical pixel centers so non-uniform (K_bath, eta_bar) coordinates align with cell ticks.
    im = axes[2].imshow(
        sweep_res["ptp_V"].T,
        origin="lower",
        aspect="auto",
        cmap="inferno",
    )
    axes[2].set_xticks(range(len(k_v)))
    axes[2].set_xticklabels([f"{v:g}" for v in k_v])
    axes[2].set_yticks(range(len(e_v)))
    axes[2].set_yticklabels([f"{v:g}" for v in e_v])
    axes[2].set_title(r"C  $(K_{\mathrm{bath}}, \bar{\eta})$ Burst Amplitude", fontweight="bold")
    axes[2].set_xlabel(r"$[K^+]_{\mathrm{bath}}$ (mM)")
    axes[2].set_ylabel(r"$\bar{\eta}$")
    fig.colorbar(im, ax=axes[2], shrink=0.85, label="V peak-to-peak (mV)")
    fig.suptitle("Rabuffo et al. (eLife 104249) — Mean-Field Regimes & Excitability Phase Scan", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_fig6_network_propagation(
    weights: np.ndarray,
    decoupled: Dict[str, np.ndarray | str | float],
    coupled: Dict[str, np.ndarray | str | float],
    g_coupled: float,
) -> plt.Figure:
    """Fig. 6: 6-node SC, decoupled (G=0) vs coupled seizure propagation (G>0)."""
    fig = plt.figure(figsize=(13.8, 7.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.35, 1.35], wspace=0.28, hspace=0.40)

    ax_sc = fig.add_subplot(gs[0, 0])
    im = ax_sc.imshow(weights, cmap="viridis", vmin=0.0, vmax=1.0)
    ax_sc.set_xticks(range(6)); ax_sc.set_xticklabels(NODE_LABELS)
    ax_sc.set_yticks(range(6)); ax_sc.set_yticklabels(NODE_LABELS)
    ax_sc.set_title("A  6-Node SC (D pathological)", fontweight="bold", fontsize=9.5)
    fig.colorbar(im, ax=ax_sc, shrink=0.82, label="Weight")

    ax_m = fig.add_subplot(gs[1, 0])
    x = np.arange(6)
    w_bar = 0.36
    ax_m.bar(x - w_bar / 2, decoupled["ptp_V"], width=w_bar, color="#6b7280", label="G = 0")
    ax_m.bar(x + w_bar / 2, coupled["ptp_V"], width=w_bar, color="#d62728", label=f"G = {g_coupled:g}")
    max_bar = float(max(np.max(decoupled["ptp_V"]), np.max(coupled["ptp_V"])))
    ax_m.set_ylim(0.0, max_bar * 1.26)
    ax_m.set_xticks(x); ax_m.set_xticklabels(NODE_LABELS)
    ax_m.set_ylabel("V peak-to-peak (mV)")
    ax_m.set_title("Burst Recruitment by Node", fontweight="bold", fontsize=9.5, pad=22)
    ax_m.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax_m.grid(axis="y", alpha=0.2)

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    v_offset = 130.0
    for col, (res, title) in enumerate(((decoupled, "B  Decoupled (G = 0)"), (coupled, f"C  Coupled (G = {g_coupled:g})"))):
        ax_v = fig.add_subplot(gs[0, col + 1])
        ax_k = fig.add_subplot(gs[1, col + 1])
        for i, lbl in enumerate(NODE_LABELS):
            lw = 1.4 if i == 3 else 0.9
            tag = f"{lbl} (15.5 mM)" if i == 3 else f"{lbl} (5.5 mM)"
            ax_v.plot(res["t_ms"], res["V"][:, i] + i * v_offset, color=palette[i], lw=lw, label=tag)
            ax_k.plot(res["t_ms"], res["K_ext"][:, i], color=palette[i], lw=lw)
        ax_v.set_title(title, fontweight="bold", fontsize=10, pad=30 if col == 0 else 8)
        ax_v.set_ylabel(r"$\bar{V}$ (mV, offset)")
        ax_v.set_yticks([i * v_offset - 50.0 for i in range(6)])
        ax_v.set_yticklabels(NODE_LABELS, fontsize=8)
        ax_v.grid(alpha=0.2)
        if col == 0:
            ax_v.legend(
                frameon=False, fontsize=6.8, ncol=3,
                loc="lower center", bbox_to_anchor=(0.5, 1.01),
            )
        ax_k.set_xlabel("Time (ms)")
        ax_k.set_ylabel(r"$[K^+]_{\mathrm{ext}}$ (mM)")
        ax_k.grid(alpha=0.2)

    fig.suptitle("Rabuffo et al. (eLife 104249) Fig. 6 — Propagation of Pathological Bursts from Node D", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.06, right=0.97, top=0.80, bottom=0.09, wspace=0.28, hspace=0.46)
    return fig
