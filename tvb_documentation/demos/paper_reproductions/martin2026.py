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
"""Native ``tvb_library`` comparison & main-results reproduction for Martín et al. (2026).

Reproduces Tables 1-3 (with Table 4 reference timing noted) and Figures 4, 5, 6, 7, 8, 9, and 10 of:
    Martín, I., Zamora-López, G., Fousek, J., Schirner, M., Ritter, P., Jirsa, V.,
    Deco, G., & Patow, G. (2026). TVB C++: A Fast and Flexible Back-End for The
    Virtual Brain. Advanced Science, 13, e06440.
    https://doi.org/10.1002/advs.202406440
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy import stats

from tvb.analyzers.fcd import (
    balance_fic_analytical,
    compute_fc,
    compute_ph_fcd,
    fcd_ks_distance,
)
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import (
    backend,
    coupling as tvb_coupling,
    integrators,
    models,
    monitors,
    noise,
    simulator as tvb_sim,
)
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    intra,
)


# ---------------------------------------------------------------------------
# 1. Custom ExprVm Models (exact Eqs. 4-5 & 9-10 from Martín et al. 2026)
# ---------------------------------------------------------------------------


class MontbrioElectricalFREExpr(models.Model):
    """Whole-brain E-I QIF Firing Rate Equations with electrical synapses (Eq. 10).

    Matches ``src/tvb-cpp/simulator/models/montbrio.{h,cpp}`` verbatim. Setting
    ``J = 0``, ``J_A = 0``, and ``tau_N = dt`` recovers the decoupled single-population
    Montbrió & Pazó (2020) limit (Eq. 9, Fig. 7a). Firing rates ``r_e, r_i`` are in kHz.
    """

    tau_e = NArray(default=np.array([10.0]), domain=Range(lo=0.1, hi=100.0))
    tau_i = NArray(default=np.array([10.0]), domain=Range(lo=0.1, hi=100.0))
    tau_N = NArray(default=np.array([10.0]), domain=Range(lo=0.005, hi=100.0))
    delta_e = NArray(default=np.array([1.0]), domain=Range(lo=0.01, hi=20.0))
    delta_i = NArray(default=np.array([1.0]), domain=Range(lo=0.01, hi=20.0))
    eta_e = NArray(default=np.array([1.0]), domain=Range(lo=-20.0, hi=20.0))
    eta_i = NArray(default=np.array([1.0]), domain=Range(lo=-20.0, hi=20.0))
    a_e = NArray(default=np.array([0.25]), domain=Range(lo=0.01, hi=20.0))
    a_i = NArray(default=np.array([1.0]), domain=Range(lo=0.01, hi=20.0))
    g_e = NArray(default=np.array([2.5]), domain=Range(lo=0.0, hi=20.0))
    g_i = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=20.0))
    g_ee = NArray(default=np.array([2.5]), domain=Range(lo=0.0, hi=20.0))
    g_ei = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=20.0))
    g_ie = NArray(default=np.array([2.5]), domain=Range(lo=0.0, hi=20.0))
    g_ii = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=20.0))
    I_e_ext = NArray(default=np.array([0.0]), domain=Range(lo=-20.0, hi=20.0))
    I_i_ext = NArray(default=np.array([0.0]), domain=Range(lo=-20.0, hi=20.0))
    J = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=50.0))
    J_A = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=50.0))
    J_ee = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=50.0))
    J_ei = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=50.0))
    J_ie = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=50.0))
    J_ii = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=50.0))

    state_variables = ("r_e", "r_i", "u_e", "u_i", "S_ee", "S_ie")
    _nvar = 6
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_re",)
    parameter_names = (
        "tau_e", "tau_i", "tau_N", "delta_e", "delta_i", "eta_e", "eta_i",
        "a_e", "a_i", "g_e", "g_i", "g_ee", "g_ei", "g_ie", "g_ii",
        "I_e_ext", "I_i_ext", "J", "J_A", "J_ee", "J_ei", "J_ie", "J_ii",
    )
    variables_of_interest = TraitList(
        of=str, default=("r_e", "r_i", "u_e", "u_i"),
        choices=("r_e", "r_i", "u_e", "u_i", "S_ee", "S_ie"),
    )
    state_variable_range = Final(
        default={
            "r_e": np.array([0.0, 0.05]), "r_i": np.array([0.0, 0.05]),
            "u_e": np.array([-1.0, 1.0]), "u_i": np.array([-1.0, 1.0]),
            "S_ee": np.array([0.0, 0.2]), "S_ie": np.array([0.0, 0.2]),
        }
    )
    dfun_intermediates = Final(
        default=(
            ("J_N_ee", "J_ee + g_ee * log(a_e)"),
            ("J_N_ie", "J_ie + g_ie * log(a_e)"),
            ("J_G_ei", "J_ei + g_ei * log(a_i)"),
            ("J_G_ii", "J_ii + g_ii * log(a_i)"),
            ("I_e", "I_e_ext + tau_e * S_ee - J * J_G_ei * tau_i * r_i + J_A * tau_e * c_re"),
            ("I_i", "I_i_ext + tau_e * S_ie - J_G_ii * tau_i * r_i"),
            ("pi_te_re", "3.141592653589793 * tau_e * r_e"),
            ("pi_ti_ri", "3.141592653589793 * tau_i * r_i"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "r_e": "(delta_e / (3.141592653589793 * tau_e) + 2.0 * r_e * u_e - g_e * r_e) / tau_e",
            "r_i": "(delta_i / (3.141592653589793 * tau_i) + 2.0 * r_i * u_i - g_i * r_i) / tau_i",
            "u_e": "(eta_e + u_e * u_e - pi_te_re * pi_te_re + I_e) / tau_e",
            "u_i": "(eta_i + u_i * u_i - pi_ti_ri * pi_ti_ri + I_i) / tau_i",
            "S_ee": "(-S_ee + J_N_ee * r_e) / tau_N",
            "S_ie": "(-S_ie + J_N_ie * r_e) / tau_N",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        r_e, r_i, u_e, u_i, s_ee, s_ie = state_variables
        c_re = coupling[0]
        j_n_ee = self.J_ee + self.g_ee * np.log(self.a_e)
        j_n_ie = self.J_ie + self.g_ie * np.log(self.a_e)
        j_g_ei = self.J_ei + self.g_ei * np.log(self.a_i)
        j_g_ii = self.J_ii + self.g_ii * np.log(self.a_i)
        i_e = self.I_e_ext + self.tau_e * s_ee - self.J * j_g_ei * self.tau_i * r_i + self.J_A * self.tau_e * c_re
        i_i = self.I_i_ext + self.tau_e * s_ie - j_g_ii * self.tau_i * r_i
        pi = math.pi
        dr_e = (self.delta_e / (pi * self.tau_e) + 2.0 * r_e * u_e - self.g_e * r_e) / self.tau_e
        dr_i = (self.delta_i / (pi * self.tau_i) + 2.0 * r_i * u_i - self.g_i * r_i) / self.tau_i
        du_e = (self.eta_e + u_e * u_e - (pi * self.tau_e * r_e) ** 2 + i_e) / self.tau_e
        du_i = (self.eta_i + u_i * u_i - (pi * self.tau_i * r_i) ** 2 + i_i) / self.tau_i
        ds_ee = (-s_ee + j_n_ee * r_e) / self.tau_N
        ds_ie = (-s_ie + j_n_ie * r_e) / self.tau_N
        return np.array([dr_e, dr_i, du_e, du_i, ds_ee, ds_ie])


class ReceptorModulatedBEIExpr(models.Model):
    """Deco et al. (2018) 5-HT2A gain-modulated Balanced E-I model (Eqs. 4-5)."""

    a_e = NArray(default=np.array([310.0]), domain=Range(lo=0.0, hi=1000.0))
    b_e = NArray(default=np.array([125.0]), domain=Range(lo=0.0, hi=500.0))
    d_e = NArray(default=np.array([0.16]), domain=Range(lo=0.01, hi=2.0))
    gamma_e = NArray(default=np.array([0.641e-3]), domain=Range(lo=0.0, hi=0.01))
    tau_e = NArray(default=np.array([100.0]), domain=Range(lo=1.0, hi=500.0))
    w_p = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=5.0))
    J_N = NArray(default=np.array([0.15]), domain=Range(lo=0.0, hi=2.0))
    W_e = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=5.0))
    a_i = NArray(default=np.array([615.0]), domain=Range(lo=0.0, hi=2000.0))
    b_i = NArray(default=np.array([177.0]), domain=Range(lo=0.0, hi=500.0))
    d_i = NArray(default=np.array([0.087]), domain=Range(lo=0.01, hi=2.0))
    gamma_i = NArray(default=np.array([1.0e-3]), domain=Range(lo=0.0, hi=0.01))
    tau_i = NArray(default=np.array([10.0]), domain=Range(lo=1.0, hi=200.0))
    J_i = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=20.0))
    W_i = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0))
    I_o = NArray(default=np.array([0.382]), domain=Range(lo=0.0, hi=2.0))
    G = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=20.0))
    lamda = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    g_e = NArray(default=np.array([1.0]), domain=Range(lo=0.1, hi=5.0))
    s_gain = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=2.0))
    receptor = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=5.0))

    state_variables = ("S_e", "S_i")
    _nvar = 2
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_s",)
    parameter_names = (
        "a_e", "b_e", "d_e", "gamma_e", "tau_e", "w_p", "J_N", "W_e",
        "a_i", "b_i", "d_i", "gamma_i", "tau_i", "J_i", "W_i",
        "I_o", "G", "lamda", "g_e", "s_gain", "receptor",
    )
    variables_of_interest = TraitList(of=str, default=("S_e",), choices=("S_e", "S_i"))
    state_variable_range = Final(default={"S_e": np.array([0.0, 1.0]), "S_i": np.array([0.0, 1.0])})
    dfun_intermediates = Final(
        default=(
            ("M_e", "g_e * (1.0 + s_gain * receptor)"),
            ("I_e", "W_e * I_o + w_p * J_N * S_e + G * J_N * c_s - J_i * S_i"),
            ("I_i", "W_i * I_o + J_N * S_e - S_i + lamda * G * J_N * c_s"),
            ("x_e", "M_e * (a_e * I_e - b_e)"),
            ("x_i", "a_i * I_i - b_i"),
            ("r_e", "where(abs(x_e) < 1e-5, 1.0 / d_e, x_e / (1.0 - exp(-clip(d_e * x_e, -40.0, 40.0))))"),
            ("r_i", "where(abs(x_i) < 1e-5, 1.0 / d_i, x_i / (1.0 - exp(-clip(d_i * x_i, -40.0, 40.0))))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S_e": "-S_e / tau_e + (1.0 - S_e) * gamma_e * r_e",
            "S_i": "-S_i / tau_i + gamma_i * r_i",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        s_e, s_i = state_variables[0], state_variables[1]
        c_s = coupling[0]
        m_e = self.g_e * (1.0 + self.s_gain * self.receptor)
        i_e = self.W_e * self.I_o + self.w_p * self.J_N * s_e + self.G * self.J_N * c_s - self.J_i * s_i
        i_i = self.W_i * self.I_o + self.J_N * s_e - s_i + self.lamda * self.G * self.J_N * c_s
        x_e = m_e * (self.a_e * i_e - self.b_e)
        x_i = self.a_i * i_i - self.b_i
        r_e = np.where(np.abs(x_e) < 1e-5, 1.0 / self.d_e, x_e / (1.0 - np.exp(-np.clip(self.d_e * x_e, -40.0, 40.0))))
        r_i = np.where(np.abs(x_i) < 1e-5, 1.0 / self.d_i, x_i / (1.0 - np.exp(-np.clip(self.d_i * x_i, -40.0, 40.0))))
        return np.array([-s_e / self.tau_e + (1.0 - s_e) * self.gamma_e * r_e, -s_i / self.tau_i + self.gamma_i * r_i])


# ---------------------------------------------------------------------------
# 2. Internal Connectivity & Parity Helpers
# ---------------------------------------------------------------------------


def _make_conn(weights: np.ndarray, tract_lengths: np.ndarray | None = None, speed: float = 1e6) -> Connectivity:
    n = weights.shape[0]
    tl = np.zeros_like(weights) if tract_lengths is None else tract_lengths.copy()
    conn = Connectivity(
        weights=weights.copy(),
        tract_lengths=tl,
        centres=np.zeros((n, 3)),
        region_labels=np.array([f"R{i}" for i in range(n)]),
        speed=np.array([speed]),
    )
    conn.configure()
    return conn


def verify_custom_models_parity() -> Dict[str, float]:
    """Compare C++ ``ExprVm`` vs Python backend on deterministic 2-node runs."""
    specs = [
        ("MontbrioElectricalFREExpr", MontbrioElectricalFREExpr(a_e=np.array([0.25])),
         np.array([0.02, 0.01, -0.2, -0.1, 0.05, 0.05])),
        ("ReceptorModulatedBEIExpr", ReceptorModulatedBEIExpr(s_gain=np.array([0.2]), receptor=np.array([0.6])),
         np.array([0.12, 0.08])),
    ]
    out: Dict[str, float] = {}
    for name, mdl_c, x0 in specs:
        mdl_p = mdl_c.__class__(**{p: getattr(mdl_c, p).copy() for p in mdl_c.parameter_names})
        ic = np.repeat(x0[:, None, None], 2, axis=1).astype(np.float64)
        w2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
        l2 = np.zeros((2, 2), dtype=np.float64)
        res = {}
        for label, mdl, bk in (("cpp", mdl_c, "cpp"), ("py", mdl_p, "python")):
            sn = Subnetwork(name=f"p_{label}", model=mdl, scheme=integrators.EulerDeterministic(dt=0.05),
                            nnodes=2, monitors=[monitors.Raw(variables_of_interest=np.arange(mdl._nvar))])
            sn.projections = [intra(sn, 0, 0, weights=w2, lengths=l2, cv=1e6, coupling=MosaicLinear(a=1.0))]
            sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=2.0, backend=bk)
            sim.run(initial_conditions=[ic])
            res[label] = np.asarray(sn.monitors[0].samples, dtype=np.float64)
        out[name] = float(np.max(np.abs(res["cpp"] - res["py"])))
    return out


# ---------------------------------------------------------------------------
# 3. Study 1 — Parity & BOLD (Paper Figs. 4 & 5)
# ---------------------------------------------------------------------------


def run_fig1_parity_and_bold(dataset: Dict[str, object]) -> Dict[str, object]:
    """Compare Python vs C++ on 379-ROI RWW, 68-ROI BOLD (HRF & BW), and stochastic BEI."""
    conn_379 = _make_conn(dataset["sc_379"])
    ic_379 = np.full((2, 1, 379, 1), 0.1, dtype=np.float64)
    rww_det = {}
    for bk in ("python", "cpp"):
        sim = tvb_sim.Simulator(
            model=models.ReducedWongWang(), connectivity=conn_379,
            coupling=tvb_coupling.Linear(a=np.array([2.0])),
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.TemporalAverage(period=10.0),),
            initial_conditions=ic_379.copy(), backend=bk, scientific_profile="classic_compat",
        ).configure()
        t0 = time.perf_counter()
        (t_arr, d_arr), = sim.run(simulation_length=5000.0)
        rww_det[bk] = (t_arr, d_arr[:, 0, :40, 0], time.perf_counter() - t0)
    err_379 = float(np.max(np.abs(rww_det["python"][1] - rww_det["cpp"][1])))

    # 68-ROI HRF BOLD parity (Python vs C++)
    conn_68 = _make_conn(dataset["sc_68"])
    n68 = dataset["n_68"]
    ic_68 = np.full((2, 1, n68, 1), 0.12, dtype=np.float64)
    bold_hrf = {}
    for bk in ("python", "cpp"):
        sim = tvb_sim.Simulator(
            model=models.ReducedWongWang(), connectivity=conn_68,
            coupling=tvb_coupling.Linear(a=np.array([1.8])),
            integrator=integrators.EulerDeterministic(dt=0.5),
            monitors=(monitors.Bold(period=2000.0),),
            initial_conditions=ic_68.copy(), backend=bk, scientific_profile="classic_compat",
        ).configure()
        (tb, db), = sim.run(simulation_length=30000.0)
        bold_hrf[bk] = (tb / 1000.0, db[:, 0, :24, 0])
    err_bold = float(np.max(np.abs(bold_hrf["python"][1] - bold_hrf["cpp"][1])))

    # 68-ROI native C++ Balloon-Windkessel monitor (mosaic)
    bw_mon = monitors.BalloonWindkessel(period=2000.0, variables_of_interest=np.array([0]),
                                        drive_baseline=0.0, drive_scale=0.5)
    sn_bw = Subnetwork(name="rww", model=models.ReducedWongWang(),
                       scheme=integrators.EulerDeterministic(dt=0.5), nnodes=n68,
                       monitors=[bw_mon, monitors.TemporalAverage(period=10.0)])
    sn_bw.projections = [intra(sn_bw, "S", "S", weights=dataset["sc_68"],
                               lengths=np.zeros((n68, n68)), cv=1e6, coupling=MosaicLinear(a=1.8))]
    msim = MosaicSimulator(nets=NetworkSet(subnets=[sn_bw]).configure(), simulation_length=60000.0, backend="cpp")
    t0_bw = time.perf_counter()
    msim.run(initial_conditions=[np.full((1, n68, 1), 0.12)])
    t_bw_cpp = time.perf_counter() - t0_bw
    bw_t = np.asarray(sn_bw.monitors[0].times, dtype=np.float64) / 1000.0
    bw_d = np.asarray(sn_bw.monitors[0].samples, dtype=np.float64)[:, 0, :24, 0]

    # Stochastic BEI (match tvb-root-cpp nsig=1e-5 => sigma = sqrt(2 * nsig) = 4.47e-3)
    stoch = {}
    for bk, seed in (("python", 11), ("cpp", 22)):
        rng_st = np.random.RandomState(seed)
        nsig = np.array([1e-5, 1e-5])[:, None, None]
        sn_st = Subnetwork(
            name="bei", model=ReceptorModulatedBEIExpr(G=np.array([1.1]), s_gain=np.array([0.0])),
            scheme=integrators.EulerStochastic(dt=0.5, noise=noise.Additive(nsig=nsig, random_stream=rng_st)),
            nnodes=n68, monitors=[monitors.TemporalAverage(period=10.0, variables_of_interest=np.array([0])),
                                  monitors.Bold(period=2000.0, variables_of_interest=np.array([0]))],
        )
        sn_st.projections = [intra(sn_st, "S_e", 0, weights=dataset["sc_68"],
                                   lengths=np.zeros((n68, n68)), cv=1e6, coupling=MosaicLinear(a=1.0))]
        ms_st = MosaicSimulator(nets=NetworkSet(subnets=[sn_st]).configure(), simulation_length=30000.0, backend=bk)
        ms_st.run(initial_conditions=[np.full((2, n68, 1), 0.08)])
        ts = np.asarray(sn_st.monitors[0].times, dtype=np.float64) / 1000.0
        ds = np.asarray(sn_st.monitors[0].samples, dtype=np.float64)[:, 0, :20, 0]
        tbs = np.asarray(sn_st.monitors[1].times, dtype=np.float64) / 1000.0
        dbs = np.asarray(sn_st.monitors[1].samples, dtype=np.float64)[:, 0, :20, 0]
        stoch[bk] = (ts, ds, tbs, dbs)

    return {
        "rww_det": rww_det,
        "err_379": err_379,
        "bold_hrf": bold_hrf,
        "err_bold": err_bold,
        "bw": (bw_t, bw_d),
        "t_bw_cpp": t_bw_cpp,
        "stoch": stoch,
        "custom_parity": verify_custom_models_parity(),
    }


def plot_fig1_parity_and_bold(res: Dict[str, object]) -> plt.Figure:
    """Fig. 1: Exact numerical parity (Figs. 4 & 5 of Martín et al., 2026)."""
    fig = plt.figure(figsize=(13.6, 9.6))
    gs = GridSpec(3, 2, figure=fig, hspace=0.38, wspace=0.25)

    for col, (bk, lbl) in enumerate((("python", "TVB-Python"), ("cpp", "Native TVB C++ (IR)"))):
        t, y, _ = res["rww_det"][bk]
        ax = fig.add_subplot(gs[0, col])
        ax.plot(t / 1000.0, y, lw=0.9, alpha=0.8)
        ttl = (f"A. 379-ROI RWW {lbl}" if col == 0
               else f"B. 379-ROI RWW {lbl} (max|diff|={res['err_379']:.2e})")
        ax.set_title(ttl, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("S_e")
        ax.grid(alpha=0.25)

    ax_hrf = fig.add_subplot(gs[1, 0])
    tp, yp = res["bold_hrf"]["python"]
    tc, yc = res["bold_hrf"]["cpp"]
    ax_hrf.plot(tp, yp[:, :8], lw=1.6, alpha=0.75)
    ax_hrf.plot(tc, yc[:, :8], "k--", lw=0.9, alpha=0.7)
    ax_hrf.plot([], [], color="#1f77b4", lw=1.6, label="TVB-Python")
    ax_hrf.plot([], [], "k--", lw=1.1, label="TVB C++ (IR)")
    ax_hrf.set_title(f"C. 68-ROI BOLD (HRF): max|diff|={res['err_bold']:.2e}",
                     fontsize=10.0, fontweight="bold")
    ax_hrf.set_xlabel("Time (s)")
    ax_hrf.set_ylabel("BOLD (a.u., raw un-demeaned HRF output)")
    ax_hrf.legend(fontsize=7.8, loc="upper right")
    ax_hrf.grid(alpha=0.25)

    ax_bw = fig.add_subplot(gs[1, 1])
    tb, yb = res["bw"]
    ax_bw.plot(tb, yb[:, :12], lw=1.2, alpha=0.85)
    ax_bw.set_title("D. 68-ROI Balloon-Windkessel (C++, drive_scale=0.5)", fontsize=10.0, fontweight="bold")
    ax_bw.set_xlabel("Time (s)")
    ax_bw.set_ylabel("ΔS/S (scaled by drive_scale=0.5)")
    ax_bw.grid(alpha=0.25)

    ax_st = fig.add_subplot(gs[2, 0])
    ts_p, ys_p, tb_p, yb_p = res["stoch"]["python"]
    ts_c, ys_c, tb_c, yb_c = res["stoch"]["cpp"]
    ax_st.plot(ts_p, ys_p[:, :5], color="#1f77b4", lw=0.9, alpha=0.72)
    ax_st.plot(ts_c, ys_c[:, :5], color="#d62728", lw=0.9, alpha=0.68)
    ax_st.plot([], [], color="#1f77b4", lw=1.2, label="TVB-Python")
    ax_st.plot([], [], color="#d62728", lw=1.2, label="TVB C++ (IR)")
    ax_st.set_title("E. Stochastic BEI (nsig=1e-5, σ≈4.47e-3)", fontsize=10.0, fontweight="bold")
    ax_st.set_xlabel("Time (s)")
    ax_st.set_ylabel("S_e")
    ax_st.legend(fontsize=7.8, loc="lower right")
    ax_st.grid(alpha=0.25)

    ax_hist = fig.add_subplot(gs[2, 1])
    ax_hist.hist(yb_p[5:].ravel(), bins=22, density=True, alpha=0.55, color="#1f77b4", label="Python BOLD")
    ax_hist.hist(yb_c[5:].ravel(), bins=22, density=True, alpha=0.50, color="#d62728", label="C++ BOLD")
    ax_hist.set_title("F. Stochastic BOLD Steady-State Distribution", fontsize=10.0, fontweight="bold")
    ax_hist.set_xlabel("BOLD (a.u., raw un-demeaned HRF output)")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(fontsize=8.5)
    ax_hist.grid(alpha=0.25)

    fig.suptitle("Martín et al. (2026) — Figures 4 & 5: Python vs. C++ Deterministic & Stochastic Parity",
                 fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.92, bottom=0.07, left=0.07, right=0.97)
    return fig


# ---------------------------------------------------------------------------
# 4. Study 2 — Benchmarks, O(N^2) Scaling & CPU/Vulkan GPU Sweep (Tables 1-4, Fig. 8)
# ---------------------------------------------------------------------------


def _time_sim(model, conn, mon, sim_ms: float, dt: float, bk: str, ic: np.ndarray) -> float:
    sim = tvb_sim.Simulator(
        model=model, connectivity=conn, coupling=tvb_coupling.Linear(a=np.array([0.5])),
        integrator=integrators.EulerDeterministic(dt=dt), monitors=(mon,),
        initial_conditions=ic, backend=bk,
    ).configure()
    t0 = time.perf_counter()
    sim.run(simulation_length=sim_ms)
    return time.perf_counter() - t0


def _benchmark_batch_sweeps(sc_68: np.ndarray) -> Dict[str, object]:
    n = sc_68.shape[0]
    sn = Subnetwork(name="rww", model=models.ReducedWongWang(),
                    scheme=integrators.EulerDeterministic(dt=0.5), nnodes=n)
    sn.projections = [intra(sn, "S", "S", weights=sc_68, lengths=np.zeros((n, n)),
                            cv=1e6, coupling=MosaicLinear(a=0.5))]
    ns = NetworkSet(subnets=[sn]).configure()
    batches = [1, 8, 16, 32, 64, 128, 256, 384, 512]
    t_omp: List[float] = []
    t_vul: List[float] = []
    has_vulkan = True
    try:
        backend.sweep(ns, 200, params={"rww.w": np.linspace(0.3, 0.8, 8)},
                      grid=False, monitors=[monitors.TemporalAverage(period=20.0)], device="vulkan")
    except Exception:
        has_vulkan = False
    backend.sweep(ns, 200, params={"rww.w": np.linspace(0.3, 0.8, 8)},
                  grid=False, monitors=[monitors.TemporalAverage(period=20.0)], device="cpu-openmp")

    for b in batches:
        vals = np.linspace(0.3, 0.8, b)
        t0 = time.perf_counter()
        backend.sweep(ns, 800, params={"rww.w": vals}, grid=False,
                      monitors=[monitors.TemporalAverage(period=20.0)], device="cpu-openmp")
        t_omp.append(time.perf_counter() - t0)
        if has_vulkan:
            t0 = time.perf_counter()
            backend.sweep(ns, 800, params={"rww.w": vals}, grid=False,
                          monitors=[monitors.TemporalAverage(period=20.0)], device="vulkan")
            t_vul.append(time.perf_counter() - t0)
    return {"batches": batches, "t_omp": t_omp, "t_vulkan": t_vul, "has_vulkan": has_vulkan}


def run_fig2_benchmarks_and_scaling(dataset: Dict[str, object]) -> Dict[str, object]:
    """Benchmark Python vs C++ (Tables 1-3), O(N^2) scaling, and OpenMP vs Vulkan GPU sweeps."""
    conn_379 = _make_conn(dataset["sc_379"])
    conn_68 = _make_conn(dataset["sc_68"])
    n68 = dataset["n_68"]
    # Warm up both C++ and Python paths before timing
    for _bk in ("cpp", "python"):
        _time_sim(models.ReducedWongWang(), conn_68, monitors.TemporalAverage(period=10.0), 100.0, 0.2, _bk,
                  np.full((2, 1, n68, 1), 0.1))

    cases = [
        ("RWW\n(379 ROIs, 1.5s, dt=0.1)", models.ReducedWongWang(), conn_379, monitors.TemporalAverage(period=10.0),
         1500.0, 0.1, np.full((2, 1, 379, 1), 0.1), 6.3),
        ("Zerlaut-1\n(379 ROIs, 0.8s, dt=0.1)", models.ZerlautAdaptationFirstOrder(), conn_379,
         monitors.TemporalAverage(period=10.0), 800.0, 0.1, np.zeros((2, 5, 379, 1)), 20.8),
        ("RWW+BOLD\n(68 ROIs, 10s, dt=0.2)", models.ReducedWongWang(), conn_68,
         monitors.Bold(period=2000.0), 10000.0, 0.2, np.full((2, 1, n68, 1), 0.1), 56.9),
    ]
    rows = []
    for label, mdl, conn, mon, sim_ms, dt, ic, paper_x in cases:
        _time_sim(mdl, conn, mon, min(200.0, sim_ms), dt, "cpp", ic.copy())
        t_py = _time_sim(mdl, conn, mon, sim_ms, dt, "python", ic.copy())
        t_cpp = _time_sim(mdl, conn, mon, sim_ms, dt, "cpp", ic.copy())
        rows.append({"label": label, "t_py": t_py, "t_cpp": t_cpp, "speedup": t_py / max(t_cpp, 1e-6),
                     "paper_speedup": paper_x})

    # O(N^2) scaling across parcellation sizes
    sizes = [68, 160, 260, 379]
    n_py, n_cpp = [], []
    for sz in sizes:
        sc = dataset["sc_379"][:sz, :sz]
        c_sz = _make_conn(sc)
        ic_sz = np.full((2, 1, sz, 1), 0.1)
        n_py.append(_time_sim(models.ReducedWongWang(), c_sz, monitors.TemporalAverage(period=10.0),
                              600.0, 0.2, "python", ic_sz))
        n_cpp.append(_time_sim(models.ReducedWongWang(), c_sz, monitors.TemporalAverage(period=10.0),
                               600.0, 0.2, "cpp", ic_sz))

    return {
        "rows": rows,
        "sizes": sizes,
        "n_py": n_py,
        "n_cpp": n_cpp,
        "sweeps": _benchmark_batch_sweeps(dataset["sc_68"]),
        "isa": str(_cpp.active_isa()),
    }


def plot_fig2_benchmarks_and_scaling(res: Dict[str, object]) -> plt.Figure:
    """Fig. 2: Wall-clock speedups (Tables 1-3), O(N^2) scaling & CPU vs. GPU sweep (Fig. 8)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))

    ax = axes[0, 0]
    rows = res["rows"]
    x = np.arange(len(rows))
    t_py = [r["t_py"] for r in rows]
    t_cpp = [r["t_cpp"] for r in rows]
    ax.bar(x - 0.19, t_py, 0.36, color="#7f8c8d", edgecolor="k", lw=0.6, label="TVB-Python")
    ax.bar(x + 0.19, t_cpp, 0.36, color="#1f77b4", edgecolor="k", lw=0.6, label=f"TVB C++ ({res['isa']})")
    ax.set_yscale("log")
    ax.set_ylim(min(t_cpp) * 0.5, max(t_py) * 2.2)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.0)
    ax.set_ylabel("Wall-Clock Time (s, log)")
    ax.set_title("A. Deterministic Single-Run Time (shorter demo horizon)", fontsize=10.0, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(axis="y", which="both", alpha=0.25)

    ax = axes[0, 1]
    sp_live = [r["speedup"] for r in rows]
    sp_paper = [r["paper_speedup"] for r in rows]
    ax.bar(x - 0.19, sp_paper, 0.36, color="#ff7f0e", alpha=0.85, edgecolor="k", lw=0.6,
           label="Paper Tables 1–3 (diff. hw/dur.)")
    ax.bar(x + 0.19, sp_live, 0.36, color="#1f77b4", edgecolor="k", lw=0.6,
           label="This CPU (tvb_library C++, det.)")
    for i, v in enumerate(sp_live):
        ax.text(i + 0.19, v + 1.5, f"{v:.1f}×", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in rows], fontsize=8.0)
    ax.set_ylabel("Speedup vs. TVB-Python (×)")
    ax.set_title("B. Speedup vs. TVB-Python (Paper vs. Native IR)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    sz = np.asarray(res["sizes"], dtype=np.float64)
    n_py_arr = np.asarray(res["n_py"], dtype=np.float64)
    n_cpp_arr = np.asarray(res["n_cpp"], dtype=np.float64)
    slope_py = float(np.polyfit(np.log10(sz), np.log10(n_py_arr), 1)[0])
    slope_cpp = float(np.polyfit(np.log10(sz), np.log10(n_cpp_arr), 1)[0])
    ax.loglog(sz, n_py_arr, "o-", color="#7f8c8d", lw=2.0, label=f"TVB-Python (slope={slope_py:.2f})")
    ax.loglog(sz, n_cpp_arr, "s-", color="#1f77b4", lw=2.0, label=f"TVB C++ ({res['isa']}, slope={slope_cpp:.2f})")
    ref_q = n_cpp_arr[0] * (sz / sz[0]) ** 2
    ax.loglog(sz, ref_q, "k--", lw=1.2, alpha=0.65, label=r"$\mathcal{O}(N^2)$ reference (slope=2.00)")
    ax.set_xlabel("Number of Regions (N)")
    ax.set_ylabel("Wall-Clock Time (s)")
    ax.set_title("C. Node-Count Scaling vs. O(N²) Reference (overhead-limited)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(True, which="both", alpha=0.25)

    ax = axes[1, 1]
    sw = res["sweeps"]
    ax.plot(sw["batches"], sw["t_omp"], "s-", color="#1f77b4", lw=2.0, label="C++ OpenMP (cpu-openmp)")
    if sw["has_vulkan"]:
        ax.plot(sw["batches"], sw["t_vulkan"], "^-", color="#2ca02c", lw=2.0, label="Vulkan GPU (vulkan)")
    ax.set_xlabel("Parallel Simulations (Batch Size)")
    ax.set_ylabel("Total Wall-Clock Time (s)")
    ax.set_title("D. Parallel Sweep Scaling: CPU vs. GPU (Fig. 8)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Martín et al. (2026) — Tables 1-3 & Figure 8: Speedups, Scaling & Parallel Sweeps",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


# ---------------------------------------------------------------------------
# 5. Study 3 — Zerlaut / di Volo Mean-Field AdEx (Paper Fig. 6a, b, c)
# ---------------------------------------------------------------------------


def run_fig3_zerlaut_adex(dataset: Dict[str, object]) -> Dict[str, object]:
    """Reproduce Fig. 6a (379-ROI Zerlaut1 parity), 6b (b_e sweep), and 6c (distributions)."""
    conn_379 = _make_conn(dataset["sc_379"])
    ic_z = np.zeros((2, 5, 379, 1), dtype=np.float64)
    ic_z[:, 0, :, 0] = np.linspace(0.005, 0.14, 379)
    ic_z[:, 1, :, 0] = 0.01
    z_whole = {}
    for bk in ("python", "cpp"):
        sim = tvb_sim.Simulator(
            model=models.ZerlautAdaptationFirstOrder(b_e=np.array([5.0])), connectivity=conn_379,
            coupling=tvb_coupling.Linear(a=np.array([0.5])),
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.TemporalAverage(period=10.0),),
            initial_conditions=ic_z.copy(), backend=bk, scientific_profile="classic_compat",
        ).configure()
        (tz, dz), = sim.run(simulation_length=1500.0)
        z_whole[bk] = (tz, dz[:, 0, ::6, 0])
    err_z = float(np.max(np.abs(z_whole["python"][1] - z_whole["cpp"][1])))

    # Fig. 6b & 6c: ZerlautAdaptationSecondOrder stationary rates vs b_e (zerlaut_figure.cpp)
    p_e = np.array([-0.0498, 0.00506, -0.025, 0.0014, -0.00041, 0.0105, -0.036, 0.0074, 0.0012, -0.0407])
    p_i = np.array([-0.0514, 0.004, -0.0083, 0.0002, -0.0005, 0.0014, -0.0146, 0.0045, 0.0028, -0.0153])
    be_vals = np.linspace(0.0, 150.0, 16)
    e_rates, i_rates, c_ee_vals, c_ii_vals = [], [], [], []
    conn_1 = _make_conn(np.zeros((1, 1)))
    ic_1 = np.zeros((2, 8, 1, 1), dtype=np.float64)
    for be in be_vals:
        zm = models.ZerlautAdaptationSecondOrder(
            K_ext_i=np.array([100], dtype=int), T=np.array([5.0]),
            external_input_ex_ex=np.array([2.5e-3]), external_input_ex_in=np.array([0.0]),
            external_input_in_ex=np.array([2.5e-3]), external_input_in_in=np.array([0.0]),
            weight_noise=np.array([1e-4]), tau_OU=np.array([5.0]),
            P_e=p_e, P_i=p_i, b_e=np.array([float(be)]),
            variables_of_interest=("E", "I", "C_ee", "C_ii"),
        )
        sim = tvb_sim.Simulator(
            model=zm, connectivity=conn_1, coupling=tvb_coupling.Linear(a=np.array([0.0])),
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.TemporalAverage(period=10.0, variables_of_interest=np.arange(4)),),
            initial_conditions=ic_1.copy(), backend="cpp",
        ).configure()
        (_, d), = sim.run(simulation_length=3000.0)
        e_rates.append(float(d[-1, 0, 0, 0]))
        i_rates.append(float(d[-1, 1, 0, 0]))
        c_ee_vals.append(max(1e-12, float(d[-1, 2, 0, 0])))
        c_ii_vals.append(max(1e-12, float(d[-1, 3, 0, 0])))

    return {
        "z_whole": z_whole,
        "err_z": err_z,
        "be_vals": be_vals,
        "e_rates": np.asarray(e_rates),
        "i_rates": np.asarray(i_rates),
        "c_ee": np.asarray(c_ee_vals),
        "c_ii": np.asarray(c_ii_vals),
    }


def plot_fig3_zerlaut_adex(res: Dict[str, object]) -> plt.Figure:
    """Fig. 3: Zerlaut / di Volo AdEx reproduction (Fig. 6a, b, c of Martín et al., 2026)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))
    for col, (bk, lbl) in enumerate((("python", "TVB-Python"), ("cpp", "Native TVB C++ (IR)"))):
        t, y = res["z_whole"][bk]
        ax = axes[0, col]
        ax.plot(t, y, lw=0.9, alpha=0.85)
        ttl = (f"A. Zerlaut-1 379-ROI {lbl}" if col == 0
               else f"B. Zerlaut-1 379-ROI {lbl} (max|diff|={res['err_z']:.2e})")
        ax.set_title(ttl, fontsize=10.0, fontweight="bold")
        ax.set_xlabel("Time (ms) — 1.5s tonic demo (paper uses 10s)")
        ax.set_ylabel("E firing rate (kHz; 1 kHz = 1000 Hz)")
        ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.plot(res["be_vals"], res["e_rates"], "g-o", ms=4, lw=2.0, label="Excitatory")
    ax.plot(res["be_vals"], res["i_rates"], "r-o", ms=4, lw=2.0, label="Inhibitory")
    ax.set_xlabel("Adaptation b_e (pA)")
    ax.set_ylabel("Stationary Firing Rate (kHz)")
    ax.set_title("C. Mean-Field AdEx Rate vs. Adaptation b_e (Fig. 6b)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    idx = int(np.argmin(np.abs(res["be_vals"] - 60.0)))
    for mu, var, col, lbl in (
        (res["e_rates"][idx], res["c_ee"][idx], "green", "Excitatory"),
        (res["i_rates"][idx], res["c_ii"][idx], "red", "Inhibitory"),
    ):
        sig = math.sqrt(var)
        xs = np.linspace(mu - 3.5 * sig, mu + 3.5 * sig, 200)
        ax.plot(xs, stats.norm.pdf(xs, mu, sig), color=col, lw=2.0, label=lbl)
    ax.set_xlabel("Firing Rate (kHz)")
    ax.set_ylabel("Probability Density")
    ax.set_title(f"D. Predicted Rate Distributions at b_e={res['be_vals'][idx]:.0f} pA (Fig. 6c)",
                 fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.suptitle("Martín et al. (2026) — Figure 6: Mean-Field AdEx (Zerlaut / di Volo) Reproduction",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


# ---------------------------------------------------------------------------
# 6. Study 4 — Montbrió-Pazó FRE with Electrical Synapses (Eqs. 9-10, Fig. 7)
# ---------------------------------------------------------------------------


def _run_montbrio_single(a_val: float) -> Tuple[np.ndarray, np.ndarray]:
    # Exact Eq. (9) limit (Montbrió & Pazó 2020 Fig. 3): tau_e=10 ms, J_ee=0.5, g_e=g_ee=2.5, J=0
    mdl = MontbrioElectricalFREExpr(
        tau_e=np.array([10.0]), tau_N=np.array([0.05]),
        delta_e=np.array([1.0]), eta_e=np.array([1.0]),
        a_e=np.array([a_val]), g_e=np.array([2.5]), g_ee=np.array([2.5]),
        J=np.array([0.0]), J_A=np.array([0.0]), J_ee=np.array([0.5]),
    )
    sn = Subnetwork(name="fre", model=mdl, scheme=integrators.EulerDeterministic(dt=0.01),
                    nnodes=1, monitors=[monitors.TemporalAverage(period=0.2, variables_of_interest=np.array([0]))])
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=120.0, backend="cpp")
    sim.run(initial_conditions=[np.zeros((6, 1, 1))])
    t = np.asarray(sn.monitors[0].times, dtype=np.float64)
    r_hz = np.asarray(sn.monitors[0].samples, dtype=np.float64)[:, 0, 0, 0] * 1000.0
    return t, r_hz


def _run_montbrio_whole(sc: np.ndarray, a_val: float, g_val: float) -> Tuple[np.ndarray, np.ndarray]:
    n = sc.shape[0]
    mdl = MontbrioElectricalFREExpr(
        tau_e=np.array([10.0]), tau_N=np.array([0.05]),
        delta_e=np.array([1.0]), eta_e=np.array([1.0]),
        a_e=np.array([a_val]), g_e=np.array([2.5]), g_ee=np.array([2.5]),
        J=np.array([0.0]), J_A=np.array([float(g_val)]), J_ee=np.array([0.8]),
    )
    sn = Subnetwork(name="fre", model=mdl, scheme=integrators.EulerDeterministic(dt=0.02),
                    nnodes=n, monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0]))])
    sn.projections = [intra(sn, "r_e", 0, weights=sc, lengths=np.zeros((n, n)),
                            cv=1e6, coupling=MosaicLinear(a=1.0))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=2000.0, backend="cpp")
    sim.run(initial_conditions=[np.zeros((6, n, 1))])
    t = np.asarray(sn.monitors[0].times, dtype=np.float64) / 1000.0
    r_hz = np.asarray(sn.monitors[0].samples, dtype=np.float64)[:, 0, 0, 0] * 1000.0
    return t, r_hz


def run_fig4_montbrio_fre(dataset: Dict[str, object]) -> Dict[str, object]:
    """Reproduce Fig. 7a (a=1/4, 1, 4) and Fig. 7b-c (68-ROI G=0, 1, 3, 5)."""
    single = {a: _run_montbrio_single(a) for a in (0.25, 1.0, 4.0)}
    sc = dataset["sc_68"]
    g_list = (0.0, 1.0, 3.0, 5.0)
    whole_025 = {g: _run_montbrio_whole(sc, 0.25, g) for g in g_list}
    whole_100 = {g: _run_montbrio_whole(sc, 1.0, g) for g in g_list}
    return {"single": single, "whole_025": whole_025, "whole_100": whole_100, "g_list": g_list}


def plot_fig4_montbrio_fre(res: Dict[str, object]) -> plt.Figure:
    """Fig. 4: Montbrió-Pazó FRE reproduction (Fig. 7a, b, c of Martín et al., 2026)."""
    fig = plt.figure(figsize=(13.6, 9.4))
    gs = GridSpec(2, 6, figure=fig, hspace=0.40, wspace=0.55)
    y_lims = {0.25: (0.0, 250.0), 1.0: (0.0, 250.0), 4.0: (0.0, 500.0)}
    for col, (a_val, lbl) in enumerate(((0.25, "1/4"), (1.0, "1"), (4.0, "4"))):
        t, r = res["single"][a_val]
        ax = fig.add_subplot(gs[0, 2 * col : 2 * col + 2])
        ax.plot(t, r, color="#1f77b4", lw=1.4)
        ax.set_title(f"A{col + 1}. Single Node FRE, a = {lbl} (pk={r.max():.0f} Hz)", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("r (Hz)")
        ax.set_xlim(0.0, 120.0)
        ax.set_ylim(*y_lims[a_val])
        ax.grid(alpha=0.25)

    for col, (key, title) in enumerate((("whole_025", "B. 68-ROI Coupled FRE (a = 1/4)"),
                                         ("whole_100", "C. 68-ROI Coupled FRE (a = 1)"))):
        ax = fig.add_subplot(gs[1, 3 * col : 3 * col + 3])
        offset = 0.0
        for g_val in res["g_list"]:
            t, r = res[key][g_val]
            ax.plot(t, r + offset, lw=0.85, label=f"G={g_val:.0f}")
            ax.text(2.02, offset + 0.5 * (float(r.min()) + float(r.max())),
                    f"[{r.min():.0f}, {r.max():.0f}] Hz", fontsize=6.9, va="center", color="#374151")
            offset += max(90.0, float(np.max(r) * 1.18))
        ax.set_ylim(-5.0, offset * 1.14)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("r_e (Hz, stacked by G)")
        ax.set_xlim(0.0, 2.38)
        ax.legend(fontsize=7.8, ncol=4, loc="upper center")
        ax.grid(alpha=0.25)

    fig.text(
        0.5, 0.015,
        "Note: Both this ExprVm model and neich/tvb-root-cpp (montbrio.h:64) couple firing rate r_e rather than synaptic gating S_ee (Paper Eq. 10); J_ee=0.5 in A vs 0.8 in B–C (SC68).",
        ha="center", fontsize=8.1, style="italic", color="#4b5563",
    )
    fig.suptitle("Martín et al. (2026) — Figure 7: Montbrió-Pazó FRE with Electrical Synapses (Eqs. 9-10)",
                 fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.06, right=0.97)
    return fig


# ---------------------------------------------------------------------------
# 7. Study 5 — Deco 2014 FIC & Deco 2018 Placebo/LSD 5-HT2A (Figs. 9 & 10)
# ---------------------------------------------------------------------------


def _rww_ei_max_rate(weights: np.ndarray, g_val: float, j_i: np.ndarray) -> float:
    n = weights.shape[0]
    mdl = ReceptorModulatedBEIExpr(G=np.array([float(g_val)]), J_i=j_i.copy(), s_gain=np.array([0.0]),
                                   variables_of_interest=("S_e", "S_i"))
    sn = Subnetwork(name="bei", model=mdl, scheme=integrators.EulerDeterministic(dt=0.2),
                    nnodes=n, monitors=[monitors.TemporalAverage(period=10.0, variables_of_interest=np.array([0, 1]))])
    sn.projections = [intra(sn, "S_e", 0, weights=weights, lengths=np.zeros((n, n)),
                            cv=1e6, coupling=MosaicLinear(a=1.0))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=3000.0, backend="cpp")
    sim.run(initial_conditions=[np.full((2, n, 1), 0.05)])
    d = np.asarray(sn.monitors[0].samples, dtype=np.float64)
    s_e = d[-60:, 0, :, 0].mean(axis=0)
    s_i = d[-60:, 1, :, 0].mean(axis=0)
    i_e = 0.382 + 1.4 * 0.15 * s_e + float(g_val) * 0.15 * (weights @ s_e) - j_i * s_i
    u = 310.0 * i_e - 125.0
    r_e = np.where(np.abs(u) < 1e-5, 1.0 / 0.16, u / (1.0 - np.exp(-np.clip(0.16 * u, -40.0, 40.0))))
    return float(np.max(r_e))


def _sim_receptor_bold(sc: np.ndarray, receptor: np.ndarray, g_val: float, s_gain: float,
                       j_i: np.ndarray, seed: int, sim_ms: float = 90000.0) -> np.ndarray:
    n = sc.shape[0]
    mdl = ReceptorModulatedBEIExpr(G=np.array([float(g_val)]), J_i=j_i.copy(),
                                   s_gain=np.array([float(s_gain)]), receptor=receptor.copy())
    rng_st = np.random.RandomState(seed)
    nsig = np.array([0.5 * (0.01) ** 2, 0.5 * (0.01) ** 2])[:, None, None]
    sn = Subnetwork(name="bei", model=mdl,
                    scheme=integrators.EulerStochastic(dt=1.0, noise=noise.Additive(nsig=nsig, random_stream=rng_st)),
                    nnodes=n, monitors=[monitors.Bold(period=1500.0, variables_of_interest=np.array([0]))])
    sn.projections = [intra(sn, "S_e", 0, weights=sc, lengths=np.zeros((n, n)),
                            cv=1e6, coupling=MosaicLinear(a=1.0))]
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=sim_ms, backend="cpp")
    sim.run(initial_conditions=[np.full((2, n, 1), 0.10)])
    return np.asarray(sn.monitors[0].samples, dtype=np.float64)[8:, 0, :, 0]


def run_fig5_fic_and_lsd_5ht2a(dataset: Dict[str, object]) -> Dict[str, object]:
    """Reproduce Fig. 9 (E-E vs FIC) and Fig. 10 (Placebo/LSD 5-HT2A gain modulation)."""
    sc = dataset["sc_66"]
    rec = dataset["receptor_5ht2a_66"]
    n = sc.shape[0]
    tril = np.tril_indices(n, k=-1)

    # Fig. 9: E-E (fixed J_i=1) vs FIC across G in [0, 5.5]
    g_fic = np.linspace(0.0, 5.5, 23)
    ee_rates = np.array([_rww_ei_max_rate(sc, g, np.ones(n)) for g in g_fic])
    fic_rates = np.array([_rww_ei_max_rate(sc, g, balance_fic_analytical(sc, g)) for g in g_fic])

    # Parallel OpenMP batch sweep for all Fig. 10 BOLD runs (96 s @ dt=1.0 ms)
    g_true, s_true = 1.8, 0.20
    g_fit = np.linspace(0.2, 2.5, 13)
    s_grid = np.linspace(0.0, 0.40, 17)
    n_pool = 5
    n_subj = 10
    j_star = balance_fic_analytical(sc, g_true)
    j_fit = np.stack([balance_fic_analytical(sc, float(g)) for g in g_fit], axis=0)

    # Build one unified (G, s_gain, J_i, seed) batch executed via backend.sweep(cpu-openmp)
    g_list: List[float] = []
    s_list: List[float] = []
    j_list: List[np.ndarray] = []
    seed_list: List[int] = []

    # 0..n_pool-1: Placebo reference pool; n_pool..2*n_pool-1: LSD reference pool
    off_plac_ref = 0
    for p in range(n_pool):
        g_list.append(g_true); s_list.append(0.0); j_list.append(j_star); seed_list.append(101 + p)
    off_lsd_ref = len(g_list)
    for p in range(n_pool):
        g_list.append(g_true); s_list.append(s_true); j_list.append(j_star); seed_list.append(202 + p)
    # Placebo G* sweep (multi-seed pool matching Panel C to eliminate single-seed FCD KS spike!)
    off_g_fit = len(g_list)
    for g_val, jg in zip(g_fit, j_fit):
        for p in range(n_pool):
            g_list.append(float(g_val)); s_list.append(0.0); j_list.append(jg); seed_list.append(300 + p)
    # LSD s* sweep (multi-seed pool)
    off_s_fit = len(g_list)
    for s_val in s_grid:
        for p in range(n_pool):
            g_list.append(g_true); s_list.append(float(s_val)); j_list.append(j_star); seed_list.append(400 + p)
    # Virtual participants (10 Placebo + 10 LSD)
    off_hist_plac = len(g_list)
    for p in range(n_subj):
        g_list.append(g_true); s_list.append(0.0); j_list.append(j_star); seed_list.append(500 + p)
    off_hist_lsd = len(g_list)
    for p in range(n_subj):
        g_list.append(g_true); s_list.append(s_true); j_list.append(j_star); seed_list.append(600 + p)

    mdl_sw = ReceptorModulatedBEIExpr(
        G=np.array([g_true]), J_i=j_star.copy(), s_gain=np.array([0.0]), receptor=rec.copy()
    )
    nsig = np.array([0.5 * (0.01) ** 2, 0.5 * (0.01) ** 2])
    sn_sw = Subnetwork(
        name="bei", model=mdl_sw,
        scheme=integrators.EulerStochastic(dt=1.0, noise=noise.Additive(nsig=nsig)),
        nnodes=n,
    )
    sn_sw.projections = [intra(sn_sw, "S_e", 0, weights=sc, lengths=np.zeros((n, n)),
                               cv=1e6, coupling=MosaicLinear(a=1.0))]
    ns_sw = NetworkSet(subnets=[sn_sw]).configure()
    from tvb.simulator.backend import cpp as _cpp_mod
    sw_dev = "cpu-openmp"
    for _d in _cpp_mod.available_sweep_devices():
        if getattr(_d, "id", "").startswith("vulkan:") and getattr(_d, "is_hardware_gpu", False):
            sw_dev = str(_d.id)
            break
    sw_all = backend.sweep(
        ns_sw, 96000,
        params={
            "bei.G": np.asarray(g_list, dtype=np.float64),
            "bei.s_gain": np.asarray(s_list, dtype=np.float64),
            "bei.J_i": np.stack(j_list, axis=0),
        },
        grid=False,
        noise_seeds=seed_list,
        monitors=[monitors.Bold(period=1500.0, variables_of_interest=np.array([0]))],
        initial_states=[np.full((2, n, 1), 0.10)],
        device=sw_dev,
    )
    bold_all = np.asarray(sw_all.bold["bei"], dtype=np.float64)[:, 8:, 0, :, 0]  # (B, T, N)

    fcd_plac_pool = np.concatenate([compute_ph_fcd(bold_all[off_plac_ref + p], discard_offset=4)[1] for p in range(n_pool)])
    fcd_lsd_pool = np.concatenate([compute_ph_fcd(bold_all[off_lsd_ref + p], discard_offset=4)[1] for p in range(n_pool)])
    fc_plac_ref_mat = np.mean([compute_fc(bold_all[off_plac_ref + p])[tril] for p in range(n_pool)], axis=0)

    # Fig. 10a: Placebo fitting across G in [0.2, 2.5] pooled across n_pool=5 seeds
    fc_fit, fcd_fit = [], []
    for gi in range(len(g_fit)):
        base = off_g_fit + gi * n_pool
        fcd_g_pool = np.concatenate([compute_ph_fcd(bold_all[base + p], discard_offset=4)[1] for p in range(n_pool)])
        fc_g_mean = np.mean([compute_fc(bold_all[base + p])[tril] for p in range(n_pool)], axis=0)
        fc_fit.append(float(stats.pearsonr(fc_g_mean, fc_plac_ref_mat).statistic))
        fcd_fit.append(fcd_ks_distance(fcd_g_pool, fcd_plac_pool))

    # Fig. 10b: LSD 5-HT2A gain sweep s in [0.0, 0.40] pooled across n_pool=5 seeds
    ks_vs_plac, ks_vs_lsd = [], []
    for si in range(len(s_grid)):
        base = off_s_fit + si * n_pool
        fcd_s_pool = np.concatenate([compute_ph_fcd(bold_all[base + p], discard_offset=4)[1] for p in range(n_pool)])
        ks_vs_plac.append(fcd_ks_distance(fcd_s_pool, fcd_plac_pool))
        ks_vs_lsd.append(fcd_ks_distance(fcd_s_pool, fcd_lsd_pool))

    # Fig. 10c: FCD histograms across 10 virtual participants per condition
    hist_plac = [compute_ph_fcd(bold_all[off_hist_plac + p], discard_offset=4)[1] for p in range(n_subj)]
    hist_lsd = [compute_ph_fcd(bold_all[off_hist_lsd + p], discard_offset=4)[1] for p in range(n_subj)]

    return {
        "g_fic": g_fic, "ee_rates": ee_rates, "fic_rates": fic_rates,
        "g_fit": g_fit, "fc_fit": np.asarray(fc_fit), "fcd_fit": np.asarray(fcd_fit),
        "s_grid": s_grid, "ks_vs_plac": np.asarray(ks_vs_plac), "ks_vs_lsd": np.asarray(ks_vs_lsd),
        "fcd_plac_all": np.concatenate(hist_plac), "fcd_lsd_all": np.concatenate(hist_lsd),
        "g_true": g_true, "s_true": s_true,
    }


def plot_fig5_fic_and_lsd_5ht2a(res: Dict[str, object]) -> plt.Figure:
    """Fig. 5: FIC landscape (Fig. 9) and Placebo/LSD 5-HT2A gain modulation (Fig. 10)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.9))

    ax = axes[0, 0]
    ax.plot(res["g_fic"], res["fic_rates"], color="#1f77b4", lw=2.2, label="FIC (balance_fic_analytical)")
    ax.plot(res["g_fic"], res["ee_rates"], color="#ff7f0e", lw=2.2, label="E-E (fixed J_i=1)")
    ax.axvline(1.47, color="#9ca3af", ls=":", lw=1.1, label="Axis reference tick G=1.47")
    ax.axvline(4.45, color="#4b5563", ls=":", lw=1.1, label="Axis reference tick G=4.45")
    ax.set_xlabel("Global Coupling (G)")
    ax.set_ylabel("Maximum Excitatory Rate (Hz)")
    ax.set_title("A. Feedback Inhibition Control Landscape (Fig. 9)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    i_best_g = int(np.argmin(res["fcd_fit"]))
    g_rec = float(res["g_fit"][i_best_g])
    ax_r = ax.twinx()
    ax.plot(res["g_fit"], res["fcd_fit"], "o-", color="#2ca02c", lw=2.0, label="FCD KS distance (left)")
    ax_r.plot(res["g_fit"], res["fc_fit"], "s-", color="#d62728", lw=2.0, label="FC Pearson r (right)")
    ax.axvline(res["g_true"], color="k", ls=":", lw=1.2, label=f"Target G*={res['g_true']:.1f}")
    ax.axvline(g_rec, color="#2ca02c", ls="--", lw=1.1, alpha=0.8, label=f"Recov. G*={g_rec:.2f}")
    ax.set_xlabel("Global Coupling (G)")
    ax.set_ylabel("FCD KS Distance", color="#2ca02c")
    ax_r.set_ylabel("FC Pearson r", color="#d62728")
    ax.set_title(f"B. Placebo fit — proxy G*={res['g_true']:.1f} (paper Fig. 10 opt. ~(0.2, 0.045)); Recov. {g_rec:.2f}",
                 fontsize=9.4, fontweight="bold", pad=42)
    h0, l0 = ax.get_legend_handles_labels()
    h1, l1 = ax_r.get_legend_handles_labels()
    ax.legend(h0 + h1, l0 + l1, fontsize=7.0, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    i_best_s = int(np.argmin(res["ks_vs_lsd"]))
    s_rec = float(res["s_grid"][i_best_s])
    # Colors consistent with Panel D: Placebo = blue (#1f77b4), LSD = red (#d62728)
    ax.plot(res["s_grid"], res["ks_vs_plac"], "o-", color="#1f77b4", lw=2.0, label="vs. Placebo")
    ax.plot(res["s_grid"], res["ks_vs_lsd"], "s-", color="#d62728", lw=2.0, label="vs. LSD")
    ax.axvline(res["s_true"], color="k", ls=":", lw=1.2, label=f"Target s*={res['s_true']:.2f}")
    ax.axvline(s_rec, color="#d62728", ls="--", lw=1.1, alpha=0.8, label=f"Recov. s*={s_rec:.2f}")
    ax.set_xlabel("Excitatory 5-HT2A Gain Scaling (s)")
    ax.set_ylabel("FCD KS Distance")
    ax.set_title(f"C. LSD sweep — proxy s*={res['s_true']:.2f} (paper Fig. 10 opt. ~(0.2, 0.045)); Recov. {s_rec:.2f}",
                 fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.6)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.hist(res["fcd_plac_all"], bins=36, density=True, alpha=0.58, color="#1f77b4", label="Placebo (n=10)")
    ax.hist(res["fcd_lsd_all"], bins=36, density=True, alpha=0.55, color="#d62728", label="LSD 5-HT2A (n=10)")
    ax.set_xlabel("FCD Values (Upper Triangle)")
    ax.set_ylabel("Density")
    ax.set_title("D. Placebo vs. LSD FCD — synthetic proxy n=10 (paper n=15; opt. ~(0.2, 0.045))",
                 fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Martín et al. (2026) — Figures 9 & 10: FIC Control & 5-HT2A Gain Modulation (Proxy Data)",
                 fontsize=12.5, fontweight="bold")
    fig.text(
        0.5, 0.012,
        "Fig. 10 (panels B–D) is a synthetic self-consistent proxy at (G*=1.8, s*=0.20, n=10); the paper's Fig. 10 caption reports "
        "the empirical optimum ~(G, s) = (0.2, 0.045) with n = 15 participants (empirical LSD fMRI/PET maps are not bundled).",
        ha="center", fontsize=8.0, style="italic", color="#4b5563",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    return fig
