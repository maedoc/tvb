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
"""Taher et al. (2020) exact QIF neural mass with STP for working memory.

Reference:
    Taher, H., Torcini, A., & Olmi, S. (2020). Exact neural mass model for
    synaptic-based working memory. PLOS Computational Biology, 16(12), e1008533.
    https://doi.org/10.1371/journal.pcbi.1008533 (CC-BY 4.0)
"""

from __future__ import annotations

import pathlib
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import integrate, signal

from tvb.analyzers.spectral import compute_bandpower, compute_welch_psd
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork

# Shared short-term synaptic plasticity (STP) constants (Taher et al., 2020)
U0_STP = 0.2
TAU_D_S = 0.2
TAU_F_S = 1.5
TAU_M_S = 0.015


def two_item_couplings(a: float = 0.4) -> Dict[str, float]:
    """Return Fig. 3/5/6 synaptic coupling strengths scaled by sqrt(a)."""
    sq = float(np.sqrt(a))
    return {
        "J_ees": 35.0 * sq,
        "J_eec": 5.0 * sq,
        "J_ie": 13.0 * sq,
        "J_ei": -16.0 * sq,
        "J_ii": -14.0 * sq,
    }


def make_single_stp_model(
    *,
    tau_m: float = TAU_M_S,
    h_val: float = 0.0,
    delta: float = 0.25,
    j_syn: float = 15.0,
    i_b: float = -1.0,
    name: str = "TaherSingleSTPExpr",
) -> models.ExprModel:
    """Build exact 4D single-population QIF+STP model (Eq. 14, time in seconds)."""
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("r", "v", "x", "u"),
        params={
            "tau_m": (tau_m, 0.002, 0.1),
            "H": (h_val, -5.0, 5.0),
            "Delta": (delta, 0.01, 5.0),
            "J": (j_syn, 0.0, 100.0),
            "I_B": (i_b, -5.0, 5.0),
            "U_0": (U0_STP, 0.01, 0.99),
            "tau_d": (TAU_D_S, 0.02, 2.0),
            "tau_f": (TAU_F_S, 0.05, 10.0),
        },
        intermediates=(("rp", "max(r, 0.0)"),),
        equations={
            "r": "(Delta / (pi * tau_m) + 2.0 * rp * v) / tau_m",
            "v": "(v * v + H + I_B + c_s - (pi * tau_m * rp) * (pi * tau_m * rp) + J * tau_m * u * x * rp) / tau_m",
            "x": "(1.0 - x) / tau_d - u * x * rp",
            "u": "(U_0 - u) / tau_f + U_0 * (1.0 - u) * rp",
        },
        coupling_terms=("c_s",),
        cvar=[0],
        ranges={"r": (0.0, 80.0), "v": (-5.0, 5.0), "x": (0.0, 1.0), "u": (0.0, 1.0)},
        boundaries={"r": (0.0, 500.0), "x": (0.0, 1.0), "u": (0.0, 1.0)},
        voi=("r", "v", "x", "u"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Taher et al. (2020) Eq. (14) exact QIF+STP neural mass (time in s).",
    )
    return cls()


def make_two_item_stp_model(
    *,
    i_b: float = 1.532,
    a: float = 0.4,
    tau_m: float = TAU_M_S,
    h_val: float = 0.0,
    delta: float = 0.1,
    name: str = "TaherTwoItemSTPExpr",
) -> models.ExprModel:
    """Build exact 10D two-item WM circuit (Eqs. 1–3 / 17–18, time in seconds)."""
    jc = two_item_couplings(a)
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("r0", "v0", "r1", "v1", "x1", "u1", "r2", "v2", "x2", "u2"),
        params={
            "tau_m": (tau_m, 0.002, 0.1),
            "H": (h_val, -5.0, 5.0),
            "Delta": (delta, 0.01, 2.0),
            "I_B": (i_b, -5.0, 5.0),
            "J_ees": (jc["J_ees"], 0.0, 200.0),
            "J_eec": (jc["J_eec"], 0.0, 100.0),
            "J_ie": (jc["J_ie"], 0.0, 100.0),
            "J_ei": (jc["J_ei"], -100.0, 0.0),
            "J_ii": (jc["J_ii"], -100.0, 0.0),
            "U_0": (U0_STP, 0.01, 0.99),
            "tau_d": (TAU_D_S, 0.02, 2.0),
            "tau_f": (TAU_F_S, 0.05, 10.0),
        },
        intermediates=(("rp0", "max(r0, 0.0)"), ("rp1", "max(r1, 0.0)"), ("rp2", "max(r2, 0.0)")),
        equations={
            "r0": "(Delta / (pi * tau_m) + 2.0 * rp0 * v0) / tau_m",
            "v0": "(v0 * v0 + H + I_B - (pi * tau_m * rp0) * (pi * tau_m * rp0) + tau_m * (J_ii * rp0 + J_ie * (rp1 + rp2))) / tau_m",
            "r1": "(Delta / (pi * tau_m) + 2.0 * rp1 * v1) / tau_m",
            "v1": "(v1 * v1 + H + I_B + c_s1 - (pi * tau_m * rp1) * (pi * tau_m * rp1) + tau_m * (J_ei * rp0 + J_ees * u1 * x1 * rp1 + J_eec * u2 * x2 * rp2)) / tau_m",
            "x1": "(1.0 - x1) / tau_d - u1 * x1 * rp1",
            "u1": "(U_0 - u1) / tau_f + U_0 * (1.0 - u1) * rp1",
            "r2": "(Delta / (pi * tau_m) + 2.0 * rp2 * v2) / tau_m",
            "v2": "(v2 * v2 + H + I_B + c_s2 - (pi * tau_m * rp2) * (pi * tau_m * rp2) + tau_m * (J_ei * rp0 + J_ees * u2 * x2 * rp2 + J_eec * u1 * x1 * rp1)) / tau_m",
            "x2": "(1.0 - x2) / tau_d - u2 * x2 * rp2",
            "u2": "(U_0 - u2) / tau_f + U_0 * (1.0 - u2) * rp2",
        },
        coupling_terms=("c_s1", "c_s2"),
        cvar=[0, 2],
        ranges={sv: (0.0, 2.0) for sv in ("r0", "v0", "r1", "v1", "x1", "u1", "r2", "v2", "x2", "u2")},
        boundaries={"r0": (0.0, 500.0), "r1": (0.0, 500.0), "r2": (0.0, 500.0), "x1": (0.0, 1.0), "u1": (0.0, 1.0), "x2": (0.0, 1.0), "u2": (0.0, 1.0)},
        voi=("r0", "v0", "r1", "v1", "x1", "u1", "r2", "v2", "x2", "u2"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Taher et al. (2020) Eqs. (1)–(3) exact 2-item WM QIF+STP circuit.",
    )
    return cls()


def _rk4_two_item(
    t_s: np.ndarray,
    ib_arr: np.ndarray,
    is1_arr: np.ndarray,
    is2_arr: np.ndarray,
    y0: np.ndarray | None = None,
) -> np.ndarray:
    """Fast RK4 integrator for the exact 10D two-item circuit (Eqs. 1–3)."""
    dt = float(t_s[1] - t_s[0])
    jc = two_item_couplings(0.4)
    tau, h_v, delta = TAU_M_S, 0.0, 0.1
    inv_t = 1.0 / tau
    d_const = delta / (np.pi * tau)
    pi_tau = np.pi * tau
    def rhs(s: np.ndarray, ib: float, i1: float, i2: float) -> np.ndarray:
        r0, v0, r1, v1, x1, u1, r2, v2, x2, u2 = s
        rp0, rp1, rp2 = max(r0, 0.0), max(r1, 0.0), max(r2, 0.0)
        ux1, ux2 = u1 * x1 * rp1, u2 * x2 * rp2
        return np.array([
            inv_t * (d_const + 2.0 * rp0 * v0),
            inv_t * (v0 * v0 + h_v + ib - (pi_tau * rp0) ** 2 + tau * (jc["J_ii"] * rp0 + jc["J_ie"] * (rp1 + rp2))),
            inv_t * (d_const + 2.0 * rp1 * v1),
            inv_t * (v1 * v1 + h_v + ib + i1 - (pi_tau * rp1) ** 2 + tau * (jc["J_ei"] * rp0 + jc["J_ees"] * ux1 + jc["J_eec"] * ux2)),
            (1.0 - x1) / TAU_D_S - ux1,
            (U0_STP - u1) / TAU_F_S + U0_STP * (1.0 - u1) * rp1,
            inv_t * (d_const + 2.0 * rp2 * v2),
            inv_t * (v2 * v2 + h_v + ib + i2 - (pi_tau * rp2) ** 2 + tau * (jc["J_ei"] * rp0 + jc["J_ees"] * ux2 + jc["J_eec"] * ux1)),
            (1.0 - x2) / TAU_D_S - ux2,
            (U0_STP - u2) / TAU_F_S + U0_STP * (1.0 - u2) * rp2,
        ], dtype=np.float64)

    if y0 is None:
        # Relax to the true asynchronous steady state for ib_arr[0] (avoids using normalized paper (x,u)=(0.79,0.26) as raw ICs)
        dt_pre = 0.0005
        n_pre = int(round(8.0 / dt_pre))
        ib0 = float(ib_arr[0])
        y = np.array([1.0, -0.5, 0.5, -0.5, 0.8, 0.25, 0.5, -0.5, 0.8, 0.25], dtype=np.float64)
        for _ in range(n_pre):
            k1 = rhs(y, ib0, 0.0, 0.0)
            k2 = rhs(y + 0.5 * dt_pre * k1, ib0, 0.0, 0.0)
            k3 = rhs(y + 0.5 * dt_pre * k2, ib0, 0.0, 0.0)
            k4 = rhs(y + dt_pre * k3, ib0, 0.0, 0.0)
            y = y + (dt_pre / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            y[0], y[2], y[6] = max(y[0], 0.0), max(y[2], 0.0), max(y[6], 0.0)
            y[4], y[5] = np.clip(y[4], 0.0, 1.0), np.clip(y[5], 0.0, 1.0)
            y[8], y[9] = np.clip(y[8], 0.0, 1.0), np.clip(y[9], 0.0, 1.0)
    else:
        y = y0.copy()
    out = np.empty((len(t_s), 10), dtype=np.float64)

    for i in range(len(t_s)):
        ib, i1, i2 = float(ib_arr[i]), float(is1_arr[i]), float(is2_arr[i])
        k1 = rhs(y, ib, i1, i2)
        k2 = rhs(y + 0.5 * dt * k1, ib, i1, i2)
        k3 = rhs(y + 0.5 * dt * k2, ib, i1, i2)
        k4 = rhs(y + dt * k3, ib, i1, i2)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        y[0], y[2], y[6] = max(y[0], 0.0), max(y[2], 0.0), max(y[6], 0.0)
        y[4], y[5] = np.clip(y[4], 0.0, 1.0), np.clip(y[5], 0.0, 1.0)
        y[8], y[9] = np.clip(y[8], 0.0, 1.0), np.clip(y[9], 0.0, 1.0)
        out[i] = y
    return out


def _run_single_stp_segment(
    i_b_eff: float,
    dur_s: float,
    ic: np.ndarray,
    dt: float,
    period: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one piecewise-constant stimulus segment via TVB C++ ``mosaic.Simulator``."""
    model = make_single_stp_model(i_b=i_b_eff)
    sn = Subnetwork(
        name="pop",
        model=model,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=1,
        monitors=[monitors.TemporalAverage(period=period)],
    )
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=dur_s, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_seg, y_seg = sim.local_results["pop"][0]
    y_end = y_seg[-1, :, :, :].astype(np.float32)
    return t_seg, y_seg[:, :, 0, 0].astype(np.float64), y_end


def simulate_fig1_single_pop(dt: float = 0.0002, period: float = 0.001) -> Dict[str, np.ndarray]:
    """Fig. 1: Single QIF+STP population simulated via TVB C++ ``mosaic.Simulator``.

    Chains five piecewise-constant stimulus segments (two 0.15 s pulses of ``I_S = 2``
    separated by 0.15 s) through ``Subnetwork`` / ``NetworkSet`` / ``TemporalAverage``.
    """
    segments = (
        (0.20, 0.0),
        (0.15, 2.0),
        (0.15, 0.0),
        (0.15, 2.0),
        (0.75, 0.0),
    )
    ic = np.array([[[1.0]], [[-1.0]], [[0.9]], [[0.25]]], dtype=np.float32)
    t_parts, i_parts, y_parts = [], [], []
    t_cursor = -0.2
    for dur_s, i_s_val in segments:
        t_seg, y_seg, ic = _run_single_stp_segment(-1.0 + i_s_val, dur_s, ic, dt, period)
        t_parts.append(t_cursor + t_seg)
        i_parts.append(np.full(len(t_seg), i_s_val, dtype=np.float64))
        y_parts.append(y_seg)
        t_cursor += dur_s
    y_all = np.vstack(y_parts)
    return {
        "t_s": np.concatenate(t_parts),
        "I_S": np.concatenate(i_parts),
        "r": y_all[:, 0],
        "v": y_all[:, 1],
        "x": y_all[:, 2],
        "u": y_all[:, 3],
        "backend": "cpp",
    }


def simulate_fig3_three_modes(dt: float = 0.0002) -> Dict[str, Dict[str, np.ndarray]]:
    """Fig. 3: Selective reactivation (A), spontaneous PB (B), persistent activity (C)."""
    t_s = np.arange(-0.2, 3.0, dt, dtype=np.float64)
    ds = max(1, int(round(0.002 / dt)))
    fs_hz = 1.0 / (dt * ds)
    modes = {}
    configs = (
        ("A_selective", 1.2, False, True),
        ("B_spontaneous", 1.532, True, False),
        ("C_persistent", 2.0, True, False),
    )
    for key, ib0, drop_ib, readout in configs:
        ib = np.where((t_s >= 2.15) & drop_ib, 1.2, ib0)
        i1 = np.where((t_s >= 0.0) & (t_s <= 0.35), 0.2, 0.0)
        i2 = np.zeros_like(t_s)
        if readout:
            ro = np.where((t_s >= 1.55) & (t_s <= 1.80), 0.1, 0.0)
            i1 = i1 + ro
            i2 = i2 + ro
        y = _rk4_two_item(t_s, ib, i1, i2)[::ds]
        modes[key] = {"t_s": t_s[::ds], "I_1": i1[::ds], "I_2": i2[::ds], "y": y, "fs_hz": fs_hz}
    return modes


def simulate_fig5_juggling(dt: float = 0.0002) -> Dict[str, Dict[str, np.ndarray]]:
    """Fig. 5: Two-item juggling via periodic readout (A) and self-sustained PBs (B)."""
    t_s = np.arange(-0.2, 5.0, dt, dtype=np.float64)
    ds = max(1, int(round(0.002 / dt)))
    # Case A: I_B=1.2 with periodic nonspecific pulses (paper text: 150 ms duration at
    # 400 ms inter-pulse intervals => 0.55 s onset-to-onset period; 2.4-3.0 s reserved for item-2 cue).
    ib_a = np.full_like(t_s, 1.2)
    i1_a = np.where((t_s >= 0.0) & (t_s <= 0.35), 0.2, 0.0)
    i2_a = np.where((t_s >= 2.65) & (t_s <= 3.00), 0.2, 0.0)
    for t0 in np.arange(0.75, 4.9, 0.55):
        if not (2.4 <= t0 <= 3.0):
            # Readout pulse amp=0.15 (vs 0.10 in text) keeps alternating bursts active after the 2.4-3.0 s cue gap.
            p = np.where((t_s >= t0) & (t_s <= t0 + 0.15), 0.15, 0.0)
            i1_a = i1_a + p
            i2_a = i2_a + p
    y_a = _rk4_two_item(t_s, ib_a, i1_a, i2_a)[::ds]

    # Case B: I_B=1.532 self-sustained anti-phase PB juggling (dt2=0.60 s sits in the juggling basin)
    ib_b = np.full_like(t_s, 1.532)
    i1_b = np.where((t_s >= 0.0) & (t_s <= 0.35), 0.2, 0.0)
    i2_b = np.where((t_s >= 1.5) & (t_s <= 2.10), 0.2, 0.0)
    y_b = _rk4_two_item(t_s, ib_b, i1_b, i2_b)[::ds]
    return {
        "periodic": {"t_s": t_s[::ds], "I_1": i1_a[::ds], "I_2": i2_a[::ds], "y": y_a},
        "spontaneous": {"t_s": t_s[::ds], "I_1": i1_b[::ds], "I_2": i2_b[::ds], "y": y_b},
    }


def simulate_fig6_competition(dt: float = 0.0003) -> Dict[str, Dict[str, np.ndarray]]:
    """Fig. 6A–C: Three competition outcomes for ΔT_2 = 0.2, 0.6, 1.2 s."""
    t_s = np.arange(-0.1, 5.0, dt, dtype=np.float64)
    ds = max(1, int(round(0.003 / dt)))
    out = {}
    for dt2 in (0.2, 0.6, 1.2):
        ib = np.full_like(t_s, 1.532)
        i1 = np.where((t_s >= 0.0) & (t_s <= 0.35), 0.2, 0.0)
        i2 = np.where((t_s >= 1.5) & (t_s <= 1.5 + dt2), 0.2, 0.0)
        y = _rk4_two_item(t_s, ib, i1, i2)[::ds]
        r1_m, r2_m = float(np.mean(y[-330:, 2])), float(np.mean(y[-330:, 6]))
        p_idx = r1_m / (r1_m + r2_m + 1e-9)
        label = "Item 1 wins" if p_idx > 0.7 else ("Item 2 wins" if p_idx < 0.3 else "Juggling")
        out[f"dt2_{dt2:.1f}"] = {"t_s": t_s[::ds], "y": y, "P": np.array(p_idx), "outcome": np.array(label)}
    return out


def analytic_max_capacity(n_pop: int = 7, x_u: float = 0.75) -> float:
    """Analytic maximal WM capacity estimate N_c^max (Eqs. 22–27).

    Uses ``T_c^max = tau_d * ln((tau_f / tau_d) / (1 - U_0))`` (Eq. 23 ≈ 447.6 ms)
    and ``T_b = tau_m * pi / sqrt(C)`` (Eq. 27) with effective excitatory coupling
    ``J_bar = (J_ees + (N_pop - 1) * J_eec) * x_u`` and
    ``C = H_e + I_B + tau_m * (-|J_ei| + J_bar) * sqrt(H_e + I_B) / pi``.
    For ``0.5 <= x_u <= 1.0``, this yields ``T_b ≈ 93.4–126.7 ms`` and
    ``N_c^max ≈ 3.53–4.79`` (paper reports ``93–126 ms`` and ``3.6–4.8`` items).
    Note: Eq. (4) & Eq. (24) on PDF p. 37 literally print ``(N_pop - 2) * J_ee^(c)``
    (yielding ``95.6–129.4 ms`` / ``3.46–4.68``); ``(N_pop - 1)`` matches the reported
    numeric range more closely.
    """
    j_ees, j_eec, j_ei = 154.0, (4.0 / 7.0) * 18.5, -26.0
    h_e, i_b = 0.05, 0.0
    t_c_max = TAU_D_S * np.log((TAU_F_S / TAU_D_S) / (1.0 - U0_STP))
    j_bar = (j_ees + (n_pop - 1) * j_eec) * x_u
    c_val = h_e + i_b + TAU_M_S * (-abs(j_ei) + j_bar) * np.sqrt(h_e + i_b) / np.pi
    t_b = TAU_M_S * np.pi / np.sqrt(max(float(c_val), 1e-6))
    return float(t_c_max / t_b)


def simulate_multi_item_7(n_load: int = 3, dt: float = 0.002, t_end: float = 15.5) -> Dict[str, np.ndarray]:
    """Figs. 8–10: Sequential loading of ``n_load`` items in the 7E+1I circuit."""
    n_pop = 7
    tau_e, tau_i = 0.015, 0.010
    j_ees, j_eec, j_ie, j_ei, j_ii = 154.0, (4.0 / 7.0) * 18.5, (4.0 / 7.0) * 97.0, -26.0, -60.0
    h_e, h_i, delta = 0.05, -2.0, 0.1
    y0 = np.concatenate([
        np.array([0.2, -1.5]),
        np.full(n_pop, 0.2),
        np.full(n_pop, -0.5),
        np.full(n_pop, 0.9),
        np.full(n_pop, 0.22),
    ])

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        r0, v0 = max(float(y[0]), 0.0), float(y[1])
        re = np.maximum(y[2:9], 0.0)
        ve = y[9:16]
        xe = np.clip(y[16:23], 0.0, 1.0)
        ue = np.clip(y[23:30], 0.0, 1.0)
        stim = np.zeros(n_pop, dtype=np.float64)
        for k in range(min(n_load, n_pop)):
            t0 = 0.1 + 1.25 * k  # Exact Fig. 8 inter-item loading interval (1.25 s, 0.8 Hz)
            if t0 <= t <= t0 + 0.2:
                stim[k] = 1.0
        eff = ue * xe * re
        tot_eff = float(np.sum(eff))
        dr0 = (delta / (np.pi * tau_i) + 2.0 * r0 * v0) / tau_i
        dv0 = (v0 * v0 + h_i - (np.pi * tau_i * r0) ** 2 + tau_i * (j_ii * r0 + j_ie * float(np.sum(re)))) / tau_i
        dre = (delta / (np.pi * tau_e) + 2.0 * re * ve) / tau_e
        dve = (ve * ve + h_e + stim - (np.pi * tau_e * re) ** 2 + tau_e * (j_ei * r0 + j_ees * eff + j_eec * (tot_eff - eff))) / tau_e
        dxe = (1.0 - xe) / TAU_D_S - eff
        due = (U0_STP - ue) / TAU_F_S + U0_STP * (1.0 - ue) * re
        return np.concatenate([np.array([dr0, dv0]), dre, dve, dxe, due])

    t_eval = np.arange(0.0, t_end, dt, dtype=np.float64)
    sol = integrate.solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_eval, method="Radau", rtol=1e-7, atol=1e-9, max_step=0.001)
    return {"t_s": sol.t, "r_e": np.maximum(sol.y[2:9].T, 0.0), "v0": sol.y[1], "fs_hz": 1.0 / dt}


def plot_fig1_single_stp(res: Dict[str, np.ndarray]) -> plt.Figure:
    """Fig. 1: Stimulus, firing rate r(t), resources x(t), utilization u(t)."""
    t = res["t_s"]
    fig, axes = plt.subplots(4, 1, figsize=(8.8, 6.2), sharex=True)
    axes[0].plot(t, res["I_S"], color="#111827", lw=1.4); axes[0].set_ylabel(r"$I_S(t)$")
    axes[1].plot(t, res["r"], color="#1d4ed8", lw=1.3); axes[1].set_ylabel(r"$r$ (Hz)")
    axes[2].plot(t, res["x"], color="#059669", lw=1.3); axes[2].set_ylabel(r"$x$ (resources)")
    axes[3].plot(t, res["u"], color="#dc2626", lw=1.3); axes[3].set_ylabel(r"$u$ (utilization)"); axes[3].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("Taher et al. (2020) Fig. 1 — Single QIF+STP Population (Eq. 14)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_fig3_three_modes(modes: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 3: Firing rates, STP variables (x, u), and spectrogram of v_1 across 3 modes."""
    titles = (
        ("A_selective", r"A  Selective ($I_B = 1.2$)"),
        ("B_spontaneous", r"B  Spontaneous PB ($I_B = 1.532$)"),
        ("C_persistent", r"C  Persistent ($I_B = 2.0$)"),
    )
    fig, axes = plt.subplots(4, 3, figsize=(13.2, 8.2), sharex=True)
    for col, (key, title) in enumerate(titles):
        d = modes[key]
        t, y = d["t_s"], d["y"]
        axes[0, col].plot(t, y[:, 2], color="#1d4ed8", lw=1.1, label="Pop 1")
        axes[0, col].plot(t, y[:, 6], color="#ea580c", lw=0.9, alpha=0.8, label="Pop 2")
        axes[0, col].set_title(title, fontweight="bold", fontsize=10)
        axes[0, col].grid(alpha=0.2)
        if col == 0:
            axes[0, col].set_ylabel(r"$r_k$ (Hz)"); axes[0, col].legend(frameon=False, fontsize=7.5)

        axes[1, col].plot(t, y[:, 4], color="#1d4ed8", lw=1.1)
        axes[1, col].plot(t, y[:, 8], color="#ea580c", lw=0.9, alpha=0.8)
        axes[1, col].set_ylim(0, 1.05); axes[1, col].grid(alpha=0.2)
        if col == 0:
            axes[1, col].set_ylabel(r"Raw $x_k$")

        axes[2, col].plot(t, y[:, 5], color="#1d4ed8", lw=1.1)
        axes[2, col].plot(t, y[:, 9], color="#ea580c", lw=0.9, alpha=0.8)
        axes[2, col].set_ylim(0, 1.05); axes[2, col].grid(alpha=0.2)
        if col == 0:
            axes[2, col].set_ylabel(r"Raw $u_k$")

        f, ts, sxx = signal.spectrogram(y[:, 3] - y[:, 3].mean(), fs=float(d["fs_hz"]), nperseg=128, noverlap=112)
        mask = f <= 50.0
        axes[3, col].pcolormesh(ts + t[0], f[mask], np.log10(sxx[mask] + 1e-6), shading="gouraud", cmap="jet")
        axes[3, col].set_xlabel("Time (s)")
        if col == 0:
            axes[3, col].set_ylabel(r"$f_1$ (Hz)")
    fig.suptitle("Taher et al. (2020) Fig. 3 — Working Memory Loading, Maintenance & Rehearsal (raw $x_k, u_k$)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_fig5_juggling(jug: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 5: Two-item memory juggling (periodic readout vs self-sustained PBs)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 5.8), sharex=True)
    for col, (key, title) in enumerate((("periodic", r"A  Periodic Readout ($I_B=1.2$)"), ("spontaneous", r"B  Spontaneous Juggling ($I_B=1.532$)"))):
        d = jug[key]
        t, y = d["t_s"], d["y"]
        axes[0, col].plot(t, y[:, 2], color="#1d4ed8", lw=1.1, label="Item 1")
        axes[0, col].plot(t, y[:, 6], color="#ea580c", lw=1.1, label="Item 2")
        axes[0, col].set_title(title, fontweight="bold"); axes[0, col].grid(alpha=0.2)
        axes[0, col].legend(frameon=False, fontsize=8)
        axes[1, col].plot(t, y[:, 5], color="#1d4ed8", lw=1.1)
        axes[1, col].plot(t, y[:, 9], color="#ea580c", lw=1.1)
        axes[1, col].set_xlabel("Time (s)"); axes[1, col].set_ylim(0, 1.05); axes[1, col].grid(alpha=0.2)
        if col == 0:
            axes[0, col].set_ylabel(r"$r_k$ (Hz)"); axes[1, col].set_ylabel(r"Raw facilitation $u_k$")
    fig.suptitle("Taher et al. (2020) Fig. 5 — Anti-Phase Juggling Between Two Memory Items", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_fig6_and_capacity(comp: Dict[str, Dict[str, np.ndarray]], multi_runs: Dict[int, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 6A–C competition outcomes and Fig. 8/11 multi-item spectral load."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4))
    for col, (key, title) in enumerate((("dt2_0.2", r"$\Delta T_2 = 0.2$ s"), ("dt2_0.6", r"$\Delta T_2 = 0.6$ s"), ("dt2_1.2", r"$\Delta T_2 = 1.2$ s"))):
        d = comp[key]
        axes[0, col].plot(d["t_s"], d["y"][:, 2], color="#1d4ed8", lw=1.0, label="Item 1")
        axes[0, col].plot(d["t_s"], d["y"][:, 6], color="#ea580c", lw=1.0, label="Item 2")
        axes[0, col].set_title(f"{title} → {d['outcome']}", fontweight="bold", fontsize=9.5)
        axes[0, col].set_xlabel("Time (s)"); axes[0, col].grid(alpha=0.2)
        if col == 0:
            axes[0, col].set_ylabel(r"$r_k$ (Hz)"); axes[0, col].legend(frameon=False, fontsize=7.5)

    for col, n_l in enumerate((3, 5)):
        d = multi_runs[n_l]
        step_y = 1.15 * max(1.0, float(np.max(d["r_e"][:, :n_l])))
        for k in range(n_l):
            axes[1, col].plot(d["t_s"], d["r_e"][:, k] + k * step_y, lw=0.85, label=f"Item {k+1}")
        axes[1, col].set_title(f"Multi-Item Load ($N_L = {n_l}$ of 7)", fontweight="bold", fontsize=9.5)
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_yticks([k * step_y for k in range(n_l)])
        axes[1, col].set_yticklabels([f"{k+1}" for k in range(n_l)], fontsize=7.5)
        axes[1, col].grid(alpha=0.2)
        if col == 0:
            axes[1, col].set_ylabel("Item (offset by peak $r_k$)")

    loads = sorted(multi_runs.keys())
    theta_p, beta_p, gamma_p = [], [], []
    bands = {"theta": (3.0, 11.0), "beta": (11.0, 25.0), "gamma": (25.0, 100.0)}
    for nl in loads:
        d = multi_runs[nl]
        mask = d["t_s"] >= 5.5 if float(d["t_s"][-1]) > 6.5 else np.arange(len(d["v0"])) >= len(d["v0"]) // 3
        f, psd = compute_welch_psd(d["v0"][mask], fs=float(d["fs_hz"]))
        bp = compute_bandpower(f, psd, bands)
        theta_p.append(float(bp["theta"]))
        beta_p.append(float(bp["beta"]))
        gamma_p.append(float(bp["gamma"]))
    x = np.arange(len(loads))
    axes[1, 2].plot(x, theta_p, "o-", label=r"$\theta$ (3–11 Hz)")
    axes[1, 2].plot(x, beta_p, "s-", label=r"$\beta$ (11–25 Hz)")
    axes[1, 2].plot(x, gamma_p, "^-", label=r"$\gamma$ (25–100 Hz)")
    axes[1, 2].set_xticks(x); axes[1, 2].set_xticklabels([str(l) for l in loads])
    axes[1, 2].set_xlabel(r"Loaded items $N_L$"); axes[1, 2].set_ylabel("Bandpower ($v_0$)")
    axes[1, 2].set_title("Fig. 11  Bandpower vs Load", fontweight="bold", fontsize=9.5)
    axes[1, 2].legend(frameon=False, fontsize=7.8); axes[1, 2].grid(alpha=0.2)

    fig.suptitle("Taher et al. (2020) Figs. 6, 8 & 11 — Competition, Capacity & Bandpower", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def ref_image_path(filename: str) -> pathlib.Path | None:
    """Return cached CC-BY reference PNG path if present."""
    p = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "taher2020" / filename
    return p if p.exists() else None
