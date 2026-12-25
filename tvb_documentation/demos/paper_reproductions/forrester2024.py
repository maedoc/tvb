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
"""Forrester et al. (2024) Next-Gen QIF + gap-junction ExprVm model & mosaic helpers.

Reference:
    Forrester, M., Petros, S., Cattell, O., Lai, Y. M., O'Dea, R. D., Sotiropoulos, S.,
    & Coombes, S. (2024). Whole brain functional connectivity: Insights from next generation
    neural mass modelling incorporating electrical synapses. PLOS Computational Biology,
    20(12), e1012647. https://doi.org/10.1371/journal.pcbi.1012647
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, signal

from tvb.analyzers.fmri_balloon import BALLOON_PRESETS
from tvb.analyzers.phase_synchrony import compute_gim_matrix
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear, SigmoidalJansenRit

MEG_BANDS: List[Tuple[str, float, float]] = [
    ("δ (1–4 Hz)", 1.0, 4.0),
    ("θ (4–8 Hz)", 4.0, 8.0),
    ("α (8–15 Hz)", 8.0, 15.0),
    ("Low β (15–26 Hz)", 15.0, 26.0),
    ("High β (26–35 Hz)", 26.0, 35.0),
    ("Low γ (35–50 Hz)", 35.0, 50.0),
    ("Mid γ (50–76 Hz)", 50.0, 76.0),
    ("High γ (76–120 Hz)", 76.0, 120.0),
]

DEFAULT_REGIONS = ("l_pericalcarine", "l_supramarginal", "r_fusiform")


class NextGenQIFGapExpr(models.Model):
    """Next-generation QIF neural mass with α-synapses, gap junctions, and BW BOLD.

    Matches ``NextGenNMM_Delay_Sparse_BOLD.cpp`` of Forrester et al. (2024) as a
    compiled C++ ``ExprVm`` model. Because ``alpha_ext`` and ``vsyn_ext`` are
    uniform across edges, the linear operator ``Q = (1 + alpha_ext^-1 d/dt)^2``
    commutes with summation, reducing ``(12 + 2N)N`` DDEs to ``18N`` ODEs/DDEs
    using TVB ``mosaic``'s ring-buffered delayed ``intra`` projection.
    """

    eta_e = NArray(default=np.array([-2.5]), domain=Range(lo=-20.0, hi=20.0))
    eta_i = NArray(default=np.array([3.0]), domain=Range(lo=-20.0, hi=20.0))
    Delta_e = NArray(default=np.array([0.5]), domain=Range(lo=0.01, hi=5.0))
    Delta_i = NArray(default=np.array([0.5]), domain=Range(lo=0.01, hi=5.0))
    tau_e = NArray(default=np.array([0.011]), domain=Range(lo=0.001, hi=0.2))
    tau_i = NArray(default=np.array([0.012]), domain=Range(lo=0.001, hi=0.2))
    alpha_ee = NArray(default=np.array([50.0]), domain=Range(lo=1.0, hi=500.0))
    alpha_ei = NArray(default=np.array([40.0]), domain=Range(lo=1.0, hi=500.0))
    alpha_ie = NArray(default=np.array([50.0]), domain=Range(lo=1.0, hi=500.0))
    alpha_ii = NArray(default=np.array([40.0]), domain=Range(lo=1.0, hi=500.0))
    alpha_ext = NArray(default=np.array([40.0]), domain=Range(lo=1.0, hi=500.0))
    ks_ee = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0))
    ks_ei = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0))
    ks_ie = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0))
    ks_ii = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0))
    k_ext = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0))
    vsyn_e = NArray(default=np.array([10.0]), domain=Range(lo=-50.0, hi=50.0))
    vsyn_i = NArray(default=np.array([-10.0]), domain=Range(lo=-50.0, hi=50.0))
    vsyn_ext = NArray(default=np.array([10.0]), domain=Range(lo=-50.0, hi=50.0))
    kv_ee = NArray(default=np.array([0.01]), domain=Range(lo=0.0, hi=1.0))
    kv_ei = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    kv_ie = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    kv_ii = NArray(default=np.array([0.025]), domain=Range(lo=0.0, hi=1.0))
    bw_eps = NArray(default=np.array([0.01]), domain=Range(lo=0.0, hi=5.0))
    bw_k = NArray(default=np.array([0.65]), domain=Range(lo=0.05, hi=5.0))
    bw_gamma = NArray(default=np.array([0.41]), domain=Range(lo=0.05, hi=5.0))
    bw_tau = NArray(default=np.array([2.0]), domain=Range(lo=0.1, hi=10.0))
    bw_alpha = NArray(default=np.array([0.32]), domain=Range(lo=0.05, hi=1.0))
    bw_rho = NArray(default=np.array([0.34]), domain=Range(lo=0.05, hi=0.95))

    state_variables = (
        "R_e", "V_e", "R_i", "V_i",
        "g_ee", "s_ee", "g_ei", "s_ei", "g_ie", "s_ie", "g_ii", "s_ii",
        "g_ext", "s_ext", "bw_x", "bw_f", "bw_v", "bw_q",
    )
    _nvar = 18
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_re_del",)
    parameter_names = (
        "eta_e", "eta_i", "Delta_e", "Delta_i", "tau_e", "tau_i",
        "alpha_ee", "alpha_ei", "alpha_ie", "alpha_ii", "alpha_ext",
        "ks_ee", "ks_ei", "ks_ie", "ks_ii", "k_ext",
        "vsyn_e", "vsyn_i", "vsyn_ext", "kv_ee", "kv_ei", "kv_ie", "kv_ii",
        "bw_eps", "bw_k", "bw_gamma", "bw_tau", "bw_alpha", "bw_rho",
    )
    state_variable_range = Final(
        default={sv: np.array([0.0, 5.0]) for sv in (
            "R_e", "V_e", "R_i", "V_i",
            "g_ee", "s_ee", "g_ei", "s_ei", "g_ie", "s_ie", "g_ii", "s_ii",
            "g_ext", "s_ext", "bw_x", "bw_f", "bw_v", "bw_q",
        )}
    )
    state_variable_boundaries = Final(
        default={
            "R_e": np.array([0.0, 5000.0]),
            "R_i": np.array([0.0, 5000.0]),
            "bw_f": np.array([1e-3, 20.0]),
            "bw_v": np.array([1e-3, 20.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str,
        default=("R_e", "V_e", "bw_v", "bw_q"),
        choices=state_variables,
    )
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("inv_te", "0.001 / tau_e"),
            ("inv_ti", "0.001 / tau_i"),
            ("ff", "max(bw_f, 1e-3)"),
            ("fv", "max(bw_v, 1e-3)"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "R_e": "inv_te * (2.0 * R_e * V_e + Delta_e / (pi * tau_e) - R_e * (g_ee + g_ei + g_ext + kv_ee + kv_ei))",
            "V_e": "inv_te * (eta_e - (pi * tau_e * R_e) ** 2 + V_e ** 2 + kv_ei * (V_i - V_e) + g_ee * (vsyn_e - V_e) + g_ext * (vsyn_ext - V_e) + g_ei * (vsyn_i - V_e))",
            "R_i": "inv_ti * (2.0 * R_i * V_i + Delta_i / (pi * tau_i) - R_i * (g_ie + g_ii + kv_ie + kv_ii))",
            "V_i": "inv_ti * (eta_i - (pi * tau_i * R_i) ** 2 + V_i ** 2 + kv_ie * (V_e - V_i) + g_ie * (vsyn_e - V_i) + g_ii * (vsyn_i - V_i))",
            "g_ee": "0.001 * alpha_ee * (s_ee - g_ee)",
            "s_ee": "0.001 * alpha_ee * (ks_ee * R_e - s_ee)",
            "g_ei": "0.001 * alpha_ei * (s_ei - g_ei)",
            "s_ei": "0.001 * alpha_ei * (ks_ei * R_i - s_ei)",
            "g_ie": "0.001 * alpha_ie * (s_ie - g_ie)",
            "s_ie": "0.001 * alpha_ie * (ks_ie * R_e - s_ie)",
            "g_ii": "0.001 * alpha_ii * (s_ii - g_ii)",
            "s_ii": "0.001 * alpha_ii * (ks_ii * R_i - s_ii)",
            "g_ext": "0.001 * alpha_ext * (s_ext - g_ext)",
            "s_ext": "0.001 * alpha_ext * (k_ext * c_re_del - s_ext)",
            "bw_x": "0.001 * (bw_eps * R_e - bw_k * bw_x - bw_gamma * (bw_f - 1.0))",
            "bw_f": "0.001 * bw_x",
            "bw_v": "(0.001 / bw_tau) * (bw_f - pow(fv, 1.0 / bw_alpha))",
            "bw_q": "(0.001 / bw_tau) * ((ff / bw_rho) * (1.0 - pow(1.0 - bw_rho, 1.0 / ff)) - bw_q * pow(fv, 1.0 / bw_alpha - 1.0))",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        (r_e, v_e, r_i, v_i, g_ee, s_ee, g_ei, s_ei, g_ie, s_ie, g_ii, s_ii,
         g_ext, s_ext, bw_x, bw_f, bw_v, bw_q) = state_variables[:18]
        c_del = np.reshape(coupling[0], np.shape(r_e))
        inv_te, inv_ti = 0.001 / self.tau_e, 0.001 / self.tau_i
        ff, fv = np.maximum(bw_f, 1e-3), np.maximum(bw_v, 1e-3)
        dr_e = inv_te * (2 * r_e * v_e + self.Delta_e / (np.pi * self.tau_e) - r_e * (g_ee + g_ei + g_ext + self.kv_ee + self.kv_ei))
        dv_e = inv_te * (self.eta_e - (np.pi * self.tau_e * r_e) ** 2 + v_e ** 2 + self.kv_ei * (v_i - v_e) + g_ee * (self.vsyn_e - v_e) + g_ext * (self.vsyn_ext - v_e) + g_ei * (self.vsyn_i - v_e))
        dr_i = inv_ti * (2 * r_i * v_i + self.Delta_i / (np.pi * self.tau_i) - r_i * (g_ie + g_ii + self.kv_ie + self.kv_ii))
        dv_i = inv_ti * (self.eta_i - (np.pi * self.tau_i * r_i) ** 2 + v_i ** 2 + self.kv_ie * (v_e - v_i) + g_ie * (self.vsyn_e - v_i) + g_ii * (self.vsyn_i - v_i))
        dg_ee, ds_ee = 0.001 * self.alpha_ee * (s_ee - g_ee), 0.001 * self.alpha_ee * (self.ks_ee * r_e - s_ee)
        dg_ei, ds_ei = 0.001 * self.alpha_ei * (s_ei - g_ei), 0.001 * self.alpha_ei * (self.ks_ei * r_i - s_ei)
        dg_ie, ds_ie = 0.001 * self.alpha_ie * (s_ie - g_ie), 0.001 * self.alpha_ie * (self.ks_ie * r_e - s_ie)
        dg_ii, ds_ii = 0.001 * self.alpha_ii * (s_ii - g_ii), 0.001 * self.alpha_ii * (self.ks_ii * r_i - s_ii)
        dg_ext, ds_ext = 0.001 * self.alpha_ext * (s_ext - g_ext), 0.001 * self.alpha_ext * (self.k_ext * c_del - s_ext)
        dbw_x = 0.001 * (self.bw_eps * r_e - self.bw_k * bw_x - self.bw_gamma * (bw_f - 1.0))
        dbw_f = 0.001 * bw_x
        dbw_v = (0.001 / self.bw_tau) * (bw_f - np.power(fv, 1.0 / self.bw_alpha))
        dbw_q = (0.001 / self.bw_tau) * ((ff / self.bw_rho) * (1.0 - np.power(1.0 - self.bw_rho, 1.0 / ff)) - bw_q * np.power(fv, 1.0 / self.bw_alpha - 1.0))
        return np.array([
            dr_e, dv_e, dr_i, dv_i, dg_ee, ds_ee, dg_ei, ds_ei, dg_ie, ds_ie,
            dg_ii, ds_ii, dg_ext, ds_ext, dbw_x, dbw_f, dbw_v, dbw_q,
        ])


def solve_homogeneous_fixed_point(
    k_ext: float = 0.5,
    kv_ee: float = 0.01,
    kv_ii: float = 0.025,
    kv_ei: float = 0.0,
    kv_ie: float = 0.0,
) -> np.ndarray:
    """Solve Eqs. (22)–(24) for the homogeneous steady state ``(R_e, V_e, R_i, V_i)``."""
    def resid(u):
        re, ve, ri, vi = np.exp(u[0]), u[1], np.exp(u[2]), u[3]
        g_ee, g_ei = 0.5 * re, 0.3 * ri
        g_ie, g_ii = 0.7 * re, 0.3 * ri
        g_ext = k_ext * re
        f1 = 2 * re * ve + 0.5 / (np.pi * 0.011) - re * (g_ee + g_ei + g_ext + kv_ee + kv_ei)
        f2 = (
            -2.5 - (np.pi * 0.011 * re) ** 2 + ve ** 2
            + kv_ei * (vi - ve)
            + g_ee * (10 - ve) + g_ext * (10 - ve) + g_ei * (-10 - ve)
        )
        f3 = 2 * ri * vi + 0.5 / (np.pi * 0.012) - ri * (g_ie + g_ii + kv_ie + kv_ii)
        f4 = (
            3.0 - (np.pi * 0.012 * ri) ** 2 + vi ** 2
            + kv_ie * (ve - vi)
            + g_ie * (10 - vi) + g_ii * (-10 - vi)
        )
        return np.array([f1, f2, f3, f4])

    seeds = (
        np.array([np.log(2.0), -1.0, np.log(3.5), -0.5]),
        np.array([np.log(15.0), 8.0, np.log(16.0), 7.0]),
    )
    for x0 in seeds:
        sol = optimize.root(resid, x0, method="hybr")
        if sol.success and np.max(np.abs(sol.fun)) < 1e-4:
            return np.array([np.exp(sol.x[0]), sol.x[1], np.exp(sol.x[2]), sol.x[3]], dtype=np.float64)
    return np.array([2.2, -1.5, 3.0, -0.6], dtype=np.float64)


def _build_local_jacobian_14(
    k_ext: float = 0.2,
    kv_ee: float = 0.01,
    kv_ii: float = 0.025,
    kv_ei: float = 0.0,
    kv_ie: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-delay (T_ij=0) shunted 14x14 neural+synaptic Jacobian (s^-1) and coupling matrix C.

    Matches the local and coupling blocks of Paper Eqs. (20), (25)–(26) including
    shunting terms (matching ``NextGenQIFGapExpr``), but omits axonal delay factors
    ``exp(-lambda * T_ij)``.
    """
    re, ve, ri, vi = solve_homogeneous_fixed_point(k_ext, kv_ee, kv_ii, kv_ei=kv_ei, kv_ie=kv_ie)
    tau_e, tau_i = 0.011, 0.012
    a_ee, a_ei, a_ie, a_ii, a_ext = 50.0, 40.0, 50.0, 40.0, 40.0
    ks_ee, ks_ei, ks_ie, ks_ii = 0.5, 0.3, 0.7, 0.3
    vsyn_e, vsyn_i, vsyn_ext = 10.0, -10.0, 10.0
    g_ee, g_ei, g_ie, g_ii, g_ext = ks_ee * re, ks_ei * ri, ks_ie * re, ks_ii * ri, k_ext * re

    j = np.zeros((14, 14), dtype=np.float64)
    inv_te, inv_ti = 1.0 / tau_e, 1.0 / tau_i

    # R_e (0), V_e (1)
    j[0, 0] = inv_te * (2.0 * ve - (g_ee + g_ei + g_ext + kv_ee + kv_ei))
    j[0, 1] = inv_te * (2.0 * re)
    j[0, 4] = -inv_te * re
    j[0, 6] = -inv_te * re
    j[0, 12] = -inv_te * re

    j[1, 0] = inv_te * (-2.0 * (np.pi * tau_e) ** 2 * re)
    j[1, 1] = inv_te * (2.0 * ve - kv_ei - g_ee - g_ext - g_ei)
    j[1, 3] = inv_te * kv_ei
    j[1, 4] = inv_te * (vsyn_e - ve)
    j[1, 6] = inv_te * (vsyn_i - ve)
    j[1, 12] = inv_te * (vsyn_ext - ve)

    # R_i (2), V_i (3)
    j[2, 2] = inv_ti * (2.0 * vi - (g_ie + g_ii + kv_ie + kv_ii))
    j[2, 3] = inv_ti * (2.0 * ri)
    j[2, 8] = -inv_ti * ri
    j[2, 10] = -inv_ti * ri

    j[3, 1] = inv_ti * kv_ie
    j[3, 2] = inv_ti * (-2.0 * (np.pi * tau_i) ** 2 * ri)
    j[3, 3] = inv_ti * (2.0 * vi - kv_ie - g_ie - g_ii)
    j[3, 8] = inv_ti * (vsyn_e - vi)
    j[3, 10] = inv_ti * (vsyn_i - vi)

    # Alpha synapses: (g_ee, s_ee)=(4,5), (g_ei, s_ei)=(6,7), (g_ie, s_ie)=(8,9), (g_ii, s_ii)=(10,11), (g_ext, s_ext)=(12,13)
    syn_spec = ((4, 5, a_ee, ks_ee, 0), (6, 7, a_ei, ks_ei, 2), (8, 9, a_ie, ks_ie, 0), (10, 11, a_ii, ks_ii, 2))
    for gi, si, alpha, ks, src in syn_spec:
        j[gi, si], j[gi, gi] = alpha, -alpha
        j[si, src], j[si, si] = alpha * ks, -alpha
    j[12, 13], j[12, 12] = a_ext, -a_ext
    j[13, 13] = -a_ext

    # Off-diagonal network coupling enters s_ext from delayed R_e
    c_mat = np.zeros((14, 14), dtype=np.float64)
    c_mat[13, 0] = a_ext * k_ext
    return j, c_mat


def _build_initial_state(
    w: np.ndarray,
    k_ext: float,
    kv_ee: float,
    kv_ii: float,
    perturb: float = 0.1,
    kv_ei: float = 0.0,
    kv_ie: float = 0.0,
) -> np.ndarray:
    re, ve, ri, vi = solve_homogeneous_fixed_point(k_ext, kv_ee, kv_ii, kv_ei=kv_ei, kv_ie=kv_ie)
    evals, evecs = np.linalg.eig(w)
    order = np.argsort(np.real(evals))[::-1]
    emode = np.real(evecs[:, order[min(6, len(order) - 1)]])
    emode /= np.max(np.abs(emode)) + 1e-12
    n = w.shape[0]
    ic = np.zeros((18, n, 1), dtype=np.float32)
    ic[0, :, 0] = np.maximum(re + perturb * emode, 0.01)
    ic[1, :, 0] = ve + perturb * emode
    ic[2, :, 0] = np.maximum(ri + perturb * emode, 0.01)
    ic[3, :, 0] = vi + perturb * emode
    ic[4, :, 0] = ic[5, :, 0] = 0.5 * re
    ic[6, :, 0] = ic[7, :, 0] = 0.3 * ri
    ic[8, :, 0] = ic[9, :, 0] = 0.7 * re
    ic[10, :, 0] = ic[11, :, 0] = 0.3 * ri
    ic[12, :, 0] = ic[13, :, 0] = k_ext * re
    ic[14, :, 0] = 0.0
    ic[15:18, :, 0] = 1.0
    return ic


def build_qif_mosaic(
    dk68: Dict[str, object],
    k_ext: float = 0.5,
    kv_ee: float = 0.01,
    kv_ii: float = 0.025,
    dt: float = 0.05,
    tavg_period: float = 2.0,
) -> Tuple[NetworkSet, np.ndarray]:
    """Build 68-node delayed Desikan–Killiany ``mosaic`` NetworkSet."""
    w, lengths = dk68["weights"], dk68["lengths_mm"]
    speed = float(dk68["speed_m_s"])
    model = NextGenQIFGapExpr(
        k_ext=np.array([k_ext]),
        kv_ee=np.array([kv_ee]),
        kv_ii=np.array([kv_ii]),
        variables_of_interest=("R_e", "V_e", "bw_v", "bw_q"),
    )
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=w.shape[0],
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    sn.projections = [intra(sn, "R_e", "R_e", weights=w, lengths=lengths, cv=speed, coupling=Linear(a=1.0))]
    ns = NetworkSet(subnets=[sn]).configure()
    return ns, _build_initial_state(w, k_ext, kv_ee, kv_ii)


def run_qif_sim(dk68: Dict[str, object], sim_len_ms: float = 30000.0, **kwargs) -> Dict[str, np.ndarray]:
    """Execute one C++ Next-Gen QIF simulation and extract Kuramoto Z_E and BOLD."""
    ns, ic = build_qif_mosaic(dk68, **kwargs)
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["ctx"][0]
    r_e, v_e, bw_v, bw_q = [y[:, k, :, 0].astype(np.float64) for k in range(4)]
    w_e = np.pi * 0.011 * r_e + 1j * v_e
    z_e = (1.0 - np.conj(w_e)) / (1.0 + np.conj(w_e))
    bw = BALLOON_PRESETS["stephan2007_3t"]
    rho, v0, te = bw["E0"], bw["V0"], bw["TE"]
    k1 = 4.3 * bw["nu0"] * rho * te
    k2 = bw["epsilon"] * bw["r0"] * rho * te
    k3 = 1.0 - bw["epsilon"]  # Stephan 2007 3T: epsilon=0.5 => k3=0.5
    bold = v0 * (k1 * (1.0 - bw_q) + k2 * (1.0 - bw_q / np.maximum(bw_v, 1e-3)) + k3 * (1.0 - bw_v))
    return {"t_s": t_ms / 1000.0, "R_e": r_e, "V_e": v_e, "Z_e": z_e, "bold": bold, "backend": sim.backend}


def _bandpass(ts_tn: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    nyq = 0.5 * fs
    hi_c = min(hi, nyq * 0.98)
    if lo >= hi_c:
        return ts_tn - ts_tn.mean(axis=0, keepdims=True)
    sos = signal.butter(3, [lo / nyq, hi_c / nyq], btype="band", output="sos")
    return signal.sosfiltfilt(sos, ts_tn, axis=0)


def compute_gim_fc(ts_tn: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    """Global Interaction Measure (GIM, Eq. 15) FC matrix across one frequency band.

    Delegates to ``tvb.analyzers.phase_synchrony.compute_gim_matrix`` using 1.0 s
    Hanning-windowed epochs with 50% overlap (matching Paper p. 9) and NO single-outlier
    max-normalization, returning raw bivariate GIM values in ``[0, 1]``.
    """
    hi_c = min(hi, 0.49 * fs)
    if lo >= hi_c:
        n = ts_tn.shape[1]
        return np.zeros((n, n), dtype=np.float64)
    return compute_gim_matrix(ts_tn, fs=fs, fmin=lo, fmax=hi_c, epoch_s=1.0, overlap=0.5)


def compute_plv(phases_tn: np.ndarray) -> np.ndarray:
    """Pairwise Phase-Locking Value (Eq. 16)."""
    u = np.exp(1j * phases_tn)
    plv = np.abs(u.T @ np.conj(u)) / phases_tn.shape[0]
    np.fill_diagonal(plv, 0.0)
    return plv


def _pearson_dist(a: np.ndarray, b: np.ndarray, include_mean_offset: bool = True) -> float:
    """Pearson distance with squared mean-offset penalty (Paper Eq. 18).

    When ``include_mean_offset=True``, returns ``(1 - r) + (mean(a_iu) - mean(b_iu))**2``
    computed over the strictly upper-triangular entries.
    """
    iu = np.triu_indices(a.shape[0], k=1)
    au, bu = a[iu], b[iu]
    r = np.corrcoef(au, bu)[0, 1]
    r = 0.0 if np.isnan(r) else float(r)
    dist = 1.0 - r
    if include_mean_offset:
        dist += float((np.mean(au) - np.mean(bu)) ** 2)
    return dist


def _wsf_clustering(sc: np.ndarray, fc: np.ndarray) -> float:
    """Node-averaged multiplex structure–function clustering C_wsf (Eq. 19).

    Matches Paper Eq. (19) ``w_ij^[1] w_jk^[2] w_ki^[1] (1 - w_jk^[1])`` in directed
    matrix form ``sc_n @ w_comp @ sc_n`` with ``k != j`` enforced via zeroing the
    complement diagonal, and averages ``num_i / den_i`` over nodes with non-zero
    denominator.
    """
    sc_n = np.array(sc, dtype=np.float64, copy=True)
    sc_n /= sc_n.max() + 1e-12
    np.fill_diagonal(sc_n, 0.0)
    fc_n = np.clip(np.array(fc, dtype=np.float64, copy=True), 0.0, 1.0)
    np.fill_diagonal(fc_n, 0.0)
    comp = 1.0 - sc_n
    np.fill_diagonal(comp, 0.0)
    w_comp = fc_n * comp
    num_i = np.diag(sc_n @ w_comp @ sc_n)
    den_i = np.diag(sc_n @ comp @ sc_n)
    valid = den_i > 1e-12
    return float(np.mean(num_i[valid] / den_i[valid])) if np.any(valid) else 0.0


def compute_bold_fc(bold_tn: np.ndarray, fs_hz: float, burn_in_s: float = 12.0) -> np.ndarray:
    """Compute detrended, bandpassed BOLD functional connectivity after burn-in."""
    cut = min(int(burn_in_s * fs_hz), int(len(bold_tn) * 0.45))
    b_tail = bold_tn[cut:] if len(bold_tn) - cut >= 200 else bold_tn
    b_det = signal.detrend(b_tail - b_tail.mean(axis=0, keepdims=True), axis=0, type="linear")
    ds_factor = max(1, int(fs_hz / 10.0))
    b_ds = b_det[::ds_factor]
    fs_ds = fs_hz / ds_factor
    dur_s = len(b_ds) / fs_ds
    lo_hz = max(0.05, 1.5 / max(dur_s, 1.0))
    hi_hz = min(0.35, 0.45 * fs_ds)
    b_filt = _bandpass(b_ds, fs_ds, lo_hz, hi_hz) if (lo_hz < hi_hz and len(b_ds) > 30) else b_ds
    with np.errstate(invalid="ignore", divide="ignore"):
        fc = np.corrcoef(b_filt.T)
    fc = np.nan_to_num(fc, nan=0.0)
    np.fill_diagonal(fc, 0.0)
    return fc


def compute_dfc_bold(bold_tn: np.ndarray, fs_hz: float = 500.0, burn_in_s: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    """BOLD phase-coherence dFC recurrence (vector and LEiDA leading eigenvector).

    Removes the initial hemodynamic transient (``burn_in_s``), linearly detrends,
    bandpasses to ``0.05–0.25 Hz`` (adapted for short demo-scale runs; paper uses
    ``0.01–0.1 Hz`` on multi-minute runs), and applies Hilbert transform prior to
    subsampling to ~100 frames.
    """
    cut = min(int(burn_in_s * fs_hz), int(len(bold_tn) * 0.4))
    b_tail = bold_tn[cut:] if len(bold_tn) - cut >= 200 else bold_tn
    b_det = signal.detrend(b_tail - b_tail.mean(axis=0, keepdims=True), axis=0, type="linear")
    dur_s = len(b_det) / fs_hz
    lo_hz = max(0.05, 1.5 / max(dur_s, 1.0))
    hi_hz = min(0.35, 0.45 * fs_hz)
    # Downsample moderately before filtering so butterworth stays well-conditioned
    ds_factor = max(1, int(fs_hz / 10.0))
    b_ds = b_det[::ds_factor]
    fs_ds = fs_hz / ds_factor
    if lo_hz < min(hi_hz, 0.45 * fs_ds) and len(b_ds) > 30:
        b_filt = _bandpass(b_ds, fs_ds, lo_hz, hi_hz)
    else:
        b_filt = b_ds
    b_z = (b_filt - b_filt.mean(axis=0, keepdims=True)) / (b_filt.std(axis=0, keepdims=True) + 1e-12)
    ph_full = np.angle(signal.hilbert(b_z, axis=0))
    step = max(1, len(ph_full) // 100)
    ph = ph_full[::step][:100]
    n_t, n = ph.shape
    iu = np.triu_indices(n, k=1)
    vecs, leads = [], []
    for t in range(n_t):
        dphi = ph[t][:, None] - ph[t][None, :]
        mat = np.cos(dphi)
        vecs.append(mat[iu])
        _, evecs = np.linalg.eigh(mat)
        leads.append(evecs[:, -1])
    v_mat = np.corrcoef(np.array(vecs))
    l_arr = np.array(leads)
    l_mat = np.abs(l_arr @ l_arr.T)
    return np.nan_to_num(v_mat), np.nan_to_num(l_mat)


def run_eigenmode_analysis(
    dk68: Dict[str, object],
    target_fc: np.ndarray,
    k_ext: float = 0.2,
    kv_ee: float = 0.01,
    kv_ii: float = 0.025,
) -> Dict[str, object]:
    """Figs. 3–4: Structural & exact 14D-per-node network Jacobian eigenmode FC prediction."""
    w = dk68["weights"]
    n = w.shape[0]
    evals, evecs = np.linalg.eig(w)
    order = np.argsort(np.real(evals))[::-1]
    evals, evecs = evals[order], np.real(evecs[:, order])

    # Exact Kronecker block-diagonalization of the 14N x 14N neural+synaptic Jacobian
    j_loc, c_mat = _build_local_jacobian_14(k_ext=k_ext, kv_ee=kv_ee, kv_ii=kv_ii)
    all_jevals = []
    lead_re = np.zeros(n, dtype=np.float64)
    lead_amp = np.zeros(n, dtype=np.float64)
    for m in range(n):
        jm = j_loc + evals[m] * c_mat
        mu, u = np.linalg.eig(jm)
        all_jevals.append(mu)
        top = int(np.argmax(np.real(mu)))
        lead_re[m] = float(np.real(mu[top]))
        lead_amp[m] = float(np.abs(u[0, top]))
    jevals = np.concatenate(all_jevals)
    j_mode_order = np.argsort(lead_re)[::-1]
    j_re_modes = evecs[:, j_mode_order] * lead_amp[j_mode_order][None, :]

    iu = np.triu_indices(n, k=1)
    target_u = target_fc[iu]

    def _fit_ols_dist(basis_cols: List[np.ndarray]) -> float:
        x_mat = np.column_stack(basis_cols)
        ones = np.ones((len(target_u), 1), dtype=np.float64)
        design = np.hstack([x_mat, ones])
        coef, *_ = np.linalg.lstsq(design, target_u, rcond=None)
        pred = design @ coef
        mat = np.zeros((n, n), dtype=np.float64)
        mat[iu] = pred
        mat[(iu[1], iu[0])] = pred
        return _pearson_dist(mat, target_fc, include_mean_offset=True)

    def _cum_err(modes: np.ndarray, idxs: Sequence[int]) -> np.ndarray:
        cols: List[np.ndarray] = []
        errs = []
        for idx in idxs:
            v = modes[:, idx]
            cols.append(np.outer(v, v)[iu])
            errs.append(_fit_ols_dist(cols))
        return np.array(errs)

    k_modes = min(20, n)
    rng = np.random.default_rng(42)
    err_lam = _cum_err(evecs, list(range(k_modes)))
    err_rnd = _cum_err(evecs, list(rng.permutation(n)[:k_modes]))
    err_jac = _cum_err(j_re_modes, list(range(k_modes)))
    chosen, rem, cols_opt, err_opt = [], list(range(n)), [], []
    mode_u = [np.outer(evecs[:, idx], evecs[:, idx])[iu] for idx in range(n)]
    for _ in range(k_modes):
        best_i = min(rem, key=lambda idx: _fit_ols_dist(cols_opt + [mode_u[idx]]))
        chosen.append(best_i)
        rem.remove(best_i)
        cols_opt.append(mode_u[best_i])
        err_opt.append(_fit_ols_dist(cols_opt))
    return {
        "evals": evals,
        "evecs": evecs,
        "j_evals": jevals[np.argsort(np.real(jevals))[::-1]],
        "err_lam": err_lam,
        "err_rnd": err_rnd,
        "err_jac": err_jac,
        "err_opt": np.array(err_opt),
        "k_ext": k_ext,
    }


def run_gap_junction_comparison(dk68: Dict[str, object], sim_len_ms: float = 30000.0) -> Dict[str, object]:
    """Fig. 7: Dynamic clustering C_wsf(t) and BOLD dFC without vs with gap junctions."""
    no_gap = run_qif_sim(dk68, sim_len_ms=sim_len_ms, k_ext=0.5, kv_ee=0.0, kv_ii=0.0)
    with_gap = run_qif_sim(dk68, sim_len_ms=sim_len_ms, k_ext=0.5, kv_ee=0.01, kv_ii=0.025)
    fs = 1.0 / float(np.median(np.diff(with_gap["t_s"])))
    win_n = int(8.0 * fs)
    step_n = max(1, int(1.0 * fs))
    sc = dk68["weights"]

    def _wsf_series(r_e: np.ndarray, burn_in_s: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
        start0 = int(round(burn_in_s * fs)) if len(r_e) - int(round(burn_in_s * fs)) > win_n else 0
        n_win = max(1, (len(r_e) - start0 - win_n) // step_n)
        t_centers, mat = [], np.zeros((len(MEG_BANDS), n_win))
        for wi, start in enumerate(range(start0, len(r_e) - win_n, step_n)):
            if wi >= n_win:
                break
            t_centers.append((start + win_n / 2) / fs)
            seg = r_e[start : start + win_n]
            for bi, (_, lo, hi) in enumerate(MEG_BANDS):
                fc_b = compute_gim_fc(seg, fs, lo, hi)
                mat[bi, wi] = _wsf_clustering(sc, fc_b)
        return np.array(t_centers), mat

    t_w, wsf_no = _wsf_series(no_gap["R_e"])
    _, wsf_yes = _wsf_series(with_gap["R_e"])
    dfc_v_no, dfc_l_no = compute_dfc_bold(no_gap["bold"], fs_hz=fs, burn_in_s=12.0)
    dfc_v_yes, dfc_l_yes = compute_dfc_bold(with_gap["bold"], fs_hz=fs, burn_in_s=12.0)
    return {
        "no_gap": no_gap, "with_gap": with_gap, "fs": fs,
        "t_wsf": t_w, "wsf_no": wsf_no, "wsf_yes": wsf_yes,
        "dfc_v_no": dfc_v_no, "dfc_l_no": dfc_l_no,
        "dfc_v_yes": dfc_v_yes, "dfc_l_yes": dfc_l_yes,
    }


def run_hopf_vs_nonlinear_and_sweep(dk68: Dict[str, object]) -> Dict[str, object]:
    """Fig. 8 (k_ext=0.2 vs 0.5) & Fig. 9 (backend.sweep gap-junction tuning)."""
    sim_hopf = run_qif_sim(dk68, sim_len_ms=25000.0, k_ext=0.2, kv_ee=0.01, kv_ii=0.025)
    sim_nl = run_qif_sim(dk68, sim_len_ms=25000.0, k_ext=0.5, kv_ee=0.01, kv_ii=0.025)
    fs = 1.0 / float(np.median(np.diff(sim_nl["t_s"])))
    burn = int(5.0 * fs)
    gim_hopf = [compute_gim_fc(sim_hopf["R_e"][burn:], fs, lo, hi) for _, lo, hi in MEG_BANDS]
    gim_nl = [compute_gim_fc(sim_nl["R_e"][burn:], fs, lo, hi) for _, lo, hi in MEG_BANDS]

    # 400,000 steps at dt=0.05 ms = 20 s; monitor_period=80 gives exact 4 ms (250 Hz) sampling
    ns_base, ic0 = build_qif_mosaic(dk68, k_ext=0.5, kv_ee=0.01, kv_ii=0.025, dt=0.05, tavg_period=4.0)
    sw = backend.sweep(
        ns_base, 400000,
        params={"model.kv_ee": np.array([0.01, 0.03, 0.05]), "model.kv_ii": np.array([0.025, 0.075, 0.125])},
        grid=False, initial_states=[ic0], n_workers=3, monitor_period=80,
    )
    sw_tavg = sw.tavg["ctx"]
    # Safeguard: derive actual fs from sw.times if backend returned un-decimated traces
    fs_sw = 250.0
    if sw.times is not None and len(sw.times) > 1:
        dt_ms = float(np.median(np.diff(sw.times)))
        fs_sw = 1000.0 / dt_ms
    stride = max(1, int(round(fs_sw / 250.0)))
    fs_eff = fs_sw / stride
    burn_sw = int(4.0 * fs_eff)
    sweep_fcs = [
        compute_gim_fc(sw_tavg[k, ::stride, 0, :, 0][burn_sw:], fs_eff, 8.0, 15.0)
        for k in range(3)
    ]
    return {"gim_hopf": gim_hopf, "gim_nl": gim_nl, "sweep_fcs": sweep_fcs, "sweep_dur_s": 20.0, "sweep_fs_hz": fs_eff}


def run_jansen_rit_comparison(dk68: Dict[str, object]) -> Dict[str, object]:
    """Fig. 10: Benchmark built-in JansenRit on the identical 68-node delayed mosaic."""
    w, lengths = dk68["weights"], dk68["lengths_mm"]
    speed = float(dk68["speed_m_s"])
    nsig = np.array([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.0])[:, None, None]
    sn = Subnetwork(
        name="jr", model=models.JansenRit(mu=np.array([0.22])),
        scheme=integrators.HeunStochastic(dt=0.5, noise=integrators.noise.Additive(nsig=nsig, noise_seed=42)),
        nnodes=w.shape[0],
        monitors=[monitors.TemporalAverage(period=4.0)],
    )
    sn.projections = [intra(sn, ["y1", "y2"], "y1", weights=w, lengths=lengths, cv=speed, coupling=SigmoidalJansenRit(a=10.0))]
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=16000.0, backend="cpp").configure()
    rng = np.random.default_rng(42)
    ic = np.zeros((6, w.shape[0], 1), dtype=np.float32)
    ic[1, :, 0] = rng.uniform(0.0, 5.0, w.shape[0])
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["jr"][0]
    sig = y[:, 1, :, 0] - y[:, 2, :, 0]
    fcs = [compute_gim_fc(sig[500:], 250.0, lo, hi) for _, lo, hi in MEG_BANDS]
    return {"t_s": t_ms / 1000.0, "sig": sig, "fcs": fcs, "backend": sim.backend}


def plot_fig2_connectome(dk68: Dict[str, object]) -> plt.Figure:
    """Fig. 2: Row-normalized SC, delay matrix, and eigenvalue spectrum."""
    speed = float(dk68["speed_m_s"])
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    im0 = axes[0].imshow(dk68["weights"], cmap="viridis")
    axes[0].set_title("A  Row-normalized SC (DK-68)", fontweight="bold")
    axes[0].set_xlabel("Region index"); axes[0].set_ylabel("Region index")
    fig.colorbar(im0, ax=axes[0], shrink=0.82, label="Normalized weight")

    im1 = axes[1].imshow(dk68["delays_s"] * 1000.0, cmap="magma")
    axes[1].set_title(rf"B  Delays $T_{{ij}}$ (ms, $v={speed:g}$ m/s)", fontweight="bold")
    axes[1].set_xlabel("Region index"); axes[1].set_ylabel("Region index")
    fig.colorbar(im1, ax=axes[1], shrink=0.82, label="Delay (ms)")

    ev = np.linalg.eigvals(dk68["weights"])
    axes[2].scatter(np.real(ev), np.imag(ev), c="#1f77b4", s=24, alpha=0.8)
    axes[2].axvline(0, color="#888", ls="--", lw=0.8); axes[2].axhline(0, color="#888", ls="--", lw=0.8)
    axes[2].set_xlabel("Re(λ)"); axes[2].set_ylabel("Im(λ)")
    axes[2].set_title("C  SC Eigenvalue Spectrum", fontweight="bold"); axes[2].grid(alpha=0.2)
    fig.suptitle("Forrester et al. (2024) Fig. 2 — 68-Node Connectome (TVB connectivity_68.zip)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig3_eigenmodes(dk68: Dict[str, object], eig_res: Dict[str, object]) -> plt.Figure:
    """Fig. 3: Proxy FC outer products and cortical spatial patterns (top 6 modes)."""
    evecs, centres = eig_res["evecs"], dk68["centres"]
    fig, axes = plt.subplots(2, 6, figsize=(14.6, 5.5))
    vmax_o = max(float(np.max(np.abs(np.outer(evecs[:, k], evecs[:, k])))) for k in range(6))
    vmax_v = max(float(np.max(np.abs(evecs[:, :6]))), 1e-6)
    im_o = im_s = None
    for k in range(6):
        v = evecs[:, k]
        # Avoid amplifying 1e-16 floating-point noise in the constant Perron–Frobenius mode
        if np.ptp(v) < 1e-6:
            v_plot = np.full_like(v, float(np.mean(np.abs(v))))
        else:
            v_plot = v
        outer = np.outer(v_plot, v_plot)
        im_o = axes[0, k].imshow(outer, cmap="RdBu_r", vmin=-vmax_o, vmax=vmax_o)
        axes[0, k].set_title(f"Mode {k+1} (λ={np.real(eig_res['evals'][k]):.2f})", fontsize=8.5, fontweight="bold")
        axes[0, k].set_xticks([]); axes[0, k].set_yticks([])
        im_s = axes[1, k].scatter(
            centres[:, 0], centres[:, 1], c=v_plot, cmap="RdBu_r",
            vmin=-vmax_v, vmax=vmax_v, s=46, edgecolors="#222", lw=0.35,
        )
        axes[1, k].set_aspect("equal"); axes[1, k].axis("off")
    # Anatomical orientation markers on Mode 1 dorsal scatter
    ax0 = axes[1, 0]
    ax0.text(0.5, 1.03, "A", transform=ax0.transAxes, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax0.text(0.5, -0.04, "P", transform=ax0.transAxes, ha="center", va="top", fontsize=8, fontweight="bold")
    ax0.text(-0.04, 0.5, "L", transform=ax0.transAxes, ha="right", va="center", fontsize=8, fontweight="bold")
    ax0.text(1.00, 0.5, "R", transform=ax0.transAxes, ha="left", va="center", fontsize=8, fontweight="bold")

    fig.subplots_adjust(left=0.03, right=0.91, top=0.85, bottom=0.07, wspace=0.20, hspace=0.18)
    cax0 = fig.add_axes([0.925, 0.50, 0.013, 0.34])
    fig.colorbar(im_o, cax=cax0, label=r"$v_k v_k^\top$")
    cax1 = fig.add_axes([0.925, 0.09, 0.013, 0.34])
    fig.colorbar(im_s, cax=cax1, label=r"Mode loading $v_k$")
    fig.suptitle("Forrester et al. (2024) Fig. 3 — Top 6 Structural Eigenmodes (Proxy FC & Dorsal View)", fontsize=11.5, fontweight="bold")
    return fig


def plot_fig4_stability(eig_res: Dict[str, object]) -> plt.Figure:
    """Fig. 4: Eigenmode accumulation error curves and exact 14N Jacobian spectrum."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    k = np.arange(1, len(eig_res["err_lam"]) + 1)
    axes[0].plot(k, eig_res["err_rnd"], "o--", label="Random order", color="#7f7f7f")
    axes[0].plot(k, eig_res["err_lam"], "s-", label="λ order (SC)", color="#ff7f0e")
    axes[0].plot(k, eig_res["err_jac"], "^-", label="Network Jacobian (14D/node)", color="#1f77b4")
    axes[0].plot(k, eig_res["err_opt"], "d-", label="Optimal greedy", color="#2ca02c")
    axes[0].set_xlabel("# Eigenmodes included"); axes[0].set_ylabel("Shifted Pearson dist. to BOLD FC")
    axes[0].set_title("A  Eigenmode FC Prediction Error (Eq. 18)", fontweight="bold")
    axes[0].legend(frameon=False, fontsize=8); axes[0].grid(alpha=0.25)

    axes[1].scatter(np.real(eig_res["j_evals"]), np.imag(eig_res["j_evals"]), s=14, alpha=0.72, color="#9467bd")
    axes[1].axvline(0, color="#d62728", ls="--", lw=1.0)
    axes[1].set_xlabel(r"Re($\mu$) ($\mathrm{s}^{-1}$)"); axes[1].set_ylabel(r"Im($\mu$) ($\mathrm{s}^{-1}$)")
    axes[1].set_title(rf"B  Zero-Delay 14D/Node Jacobian ($T_{{ij}}=0,\ k_{{\mathrm{{ext}}}}={eig_res['k_ext']:g}$)", fontweight="bold")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Forrester et al. (2024) Fig. 4 — Linear Stability & Eigenmode Ordering", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def _resolve_region_indices(labels: Sequence[object], targets: Sequence[str] = DEFAULT_REGIONS) -> List[int]:
    str_labels = [str(l) for l in labels]
    out = []
    for name in targets:
        if name in str_labels:
            out.append(str_labels.index(name))
    return out if len(out) == 3 else [20, 30, 40]


def plot_fig5_timeseries(sim_res: Dict[str, np.ndarray], dk68: Dict[str, object]) -> plt.Figure:
    """Fig. 5: Long traces (raw bursts) + 3 s zoom of R_E, V_E, |Z_E|, and BOLD."""
    t_s = sim_res["t_s"]
    nodes = _resolve_region_indices(dk68["labels"])
    labels = [str(dk68["labels"][i]) for i in nodes]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    zm = (t_s >= t_s[-1] * 0.5) & (t_s <= t_s[-1] * 0.5 + 3.0)
    fig = plt.figure(figsize=(12.2, 8.8))
    gs = fig.add_gridspec(4, 2, hspace=0.48, wspace=0.24, top=0.88, bottom=0.07, left=0.08, right=0.97)
    vars_ = [
        ("R_e", r"$R_E$ ($\mathrm{s}^{-1}$)", "a", "b"),
        ("V_e", r"$V_E$ (dimensionless)", "c", "d"),
        ("Z_abs", r"$|Z_E|$ (–)", "e", "f"),
    ]
    handles = None
    for row, (key, ylab, lbl_f, lbl_z) in enumerate(vars_):
        arr = np.abs(sim_res["Z_e"]) if key == "Z_abs" else sim_res[key]
        ax_f = fig.add_subplot(gs[row, 0]); ax_z = fig.add_subplot(gs[row, 1])
        for nd, lbl, c in zip(nodes, labels, colors):
            ax_f.plot(t_s, arr[:, nd], color=c, lw=0.65, alpha=0.85, label=lbl)
            ax_z.plot(t_s[zm], arr[zm, nd], color=c, lw=1.05)
        ax_f.set_ylabel(ylab, fontsize=9.5); ax_f.grid(alpha=0.2); ax_z.grid(alpha=0.2)
        ax_f.set_title(f"{lbl_f}  Full run" if row == 0 else f"{lbl_f}", fontsize=9.5, fontweight="bold", loc="left")
        ax_z.set_title(f"{lbl_z}  3 s zoom" if row == 0 else f"{lbl_z}", fontsize=9.5, fontweight="bold", loc="left")
        if row == 0:
            handles, leg_labels = ax_f.get_legend_handles_labels()
        if row == 2:
            ax_f.set_xlabel("Time (s)"); ax_z.set_xlabel("Time (s)")
    if handles:
        fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.52, 0.935), ncol=3, frameon=False, fontsize=9)
    ax_b = fig.add_subplot(gs[3, :])
    for nd, lbl, c in zip(nodes, labels, colors):
        ax_b.plot(t_s, sim_res["bold"][:, nd] * 100.0, color=c, lw=1.35, label=lbl)
    ax_b.set_xlabel("Time (s)"); ax_b.set_ylabel(r"BOLD ($\Delta\%$)")
    ax_b.set_title("g  Synthetic Balloon–Windkessel BOLD (raw trace, before burn-in cut)", fontsize=9.5, fontweight="bold", loc="left")
    ax_b.grid(alpha=0.2)
    fig.suptitle("Forrester et al. (2024) Fig. 5 — Nonlinear Whole-Brain Dynamics (Raw Traces)", fontsize=12, fontweight="bold", y=0.975)
    return fig


def plot_fig6_fc_methods(sim_res: Dict[str, np.ndarray]) -> plt.Figure:
    """Fig. 6: Alpha-band Hilbert PLV(R_E), Kuramoto PLV(arg Z_E), and GIM FC."""
    fs = 1.0 / float(np.median(np.diff(sim_res["t_s"])))
    burn = int(5.0 * fs)
    r_sub, z_sub = sim_res["R_e"][burn:], sim_res["Z_e"][burn:]
    plv_r = compute_plv(np.angle(signal.hilbert(_bandpass(r_sub, fs, 8.0, 15.0), axis=0)))
    plv_z = compute_plv(np.angle(z_sub))
    gim_a = compute_gim_fc(r_sub, fs, 8.0, 15.0)
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8))
    for ax, mat, title in zip(axes, (plv_r, plv_z, gim_a), ("a  Hilbert PLV ($R_E$)", "b  Kuramoto PLV (arg $Z_E$, un-bandpassed)*", "c  GIM (α band, 1 s epochs)")):
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontweight="bold", fontsize=9.5); ax.set_xlabel("Region"); ax.set_ylabel("Region")
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.text(
        0.5, 0.012,
        "*Un-bandpassed arg(Z_E) stays pinned between brief downward spikes in this bursting regime, saturating PLV ≈ 0.95–1.0.",
        ha="center", fontsize=8, color="#4b5563",
    )
    fig.suptitle("Forrester et al. (2024) Fig. 6 — Simulated Functional Connectivity Estimators", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0.085, 1, 0.95])
    return fig


def plot_fig7_gap_junctions(res: Dict[str, object]) -> plt.Figure:
    """Fig. 7: Dynamic C_wsf(t) across 8 MEG bands and BOLD dFC recurrence matrices."""
    wsf_vmax = float(max(np.max(res["wsf_no"]), np.max(res["wsf_yes"]), 0.05))
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.4))
    for ax, mat, title in ((axes[0, 0], res["wsf_no"], r"A(a)  $C_{\mathrm{wsf}}(t)$ — No gap junctions"),
                           (axes[0, 1], res["wsf_yes"], r"A(b)  $C_{\mathrm{wsf}}(t)$ — With gap junctions")):
        im = ax.imshow(
            mat, aspect="auto", cmap="turbo", vmin=0.0, vmax=wsf_vmax,
            extent=[res["t_wsf"][0], res["t_wsf"][-1], len(MEG_BANDS) - 0.5, -0.5],
        )
        ax.set_yticks(range(len(MEG_BANDS))); ax.set_yticklabels([b[0] for b in MEG_BANDS], fontsize=7)
        ax.set_xlabel("Window center (s)"); ax.set_title(title, fontweight="bold", fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02, label=r"$C_{\mathrm{wsf}}$")
    axes[0, 2].plot(res["t_wsf"], res["wsf_no"].mean(axis=0), label="No gap", color="#1f77b4", lw=1.6)
    axes[0, 2].plot(res["t_wsf"], res["wsf_yes"].mean(axis=0), label="With gap", color="#d62728", lw=1.6)
    axes[0, 2].set_xlabel("Window center (s)"); axes[0, 2].set_ylabel(r"Mean $C_{\mathrm{wsf}}$")
    axes[0, 2].set_title(r"A(c)  Band-averaged $C_{\mathrm{wsf}}(t)$", fontweight="bold", fontsize=9.5)
    axes[0, 2].legend(frameon=False); axes[0, 2].grid(alpha=0.25)

    panels_b = (
        (axes[1, 0], res["dfc_v_no"], "B(a)  BOLD dFC (vec) — No gap", (-1.0, 1.0)),
        (axes[1, 1], res["dfc_v_yes"], "B(b)  BOLD dFC (vec) — With gap", (-1.0, 1.0)),
        (axes[1, 2], res["dfc_l_yes"], "B(c)  BOLD dFC (LEiDA) — With gap*", (0.0, 1.0)),
    )
    for ax, mat, title, vlim in panels_b:
        im = ax.imshow(mat, cmap="jet", vmin=vlim[0], vmax=vlim[1])
        ax.set_title(title, fontweight="bold", fontsize=9.5)
        ax.set_xlabel("Time frame"); ax.set_ylabel("Time frame")
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    fig.text(
        0.5, 0.008,
        "*No-gap LEiDA matrix (paper Fig. 7B(c)) omitted here; B(c) corresponds to paper Fig. 7B(d) after 12 s burn-in, detrending, and bandpassing.",
        ha="center", fontsize=8, color="#4b5563",
    )
    fig.suptitle("Forrester et al. (2024) Fig. 7 — Gap Junctions & Dynamic Functional Connectivity (Shared Scale)", fontsize=12, fontweight="bold")
    fig.tight_layout(w_pad=2.2, rect=[0, 0.025, 1, 0.96])
    return fig


def plot_fig8_meg_bands(res: Dict[str, object]) -> plt.Figure:
    """Fig. 8: 8-band MEG GIM FC (k_ext=0.2 vs k_ext=0.5), epoch-averaged in [0, 1]."""
    fig8, axes = plt.subplots(2, 8, figsize=(16.0, 4.6))
    im = None
    vmax_all = max(
        float(np.percentile(m, 98)) for m in (list(res["gim_hopf"]) + list(res["gim_nl"]))
    )
    vmax_all = max(vmax_all, 0.1)
    for col, (bname, _, _) in enumerate(MEG_BANDS):
        im = axes[0, col].imshow(res["gim_hopf"][col], cmap="viridis", vmin=0.0, vmax=vmax_all)
        axes[0, col].set_title(bname, fontsize=7.5, fontweight="bold")
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
        axes[1, col].imshow(res["gim_nl"][col], cmap="viridis", vmin=0.0, vmax=vmax_all)
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
    axes[0, 0].set_ylabel(r"$k_{\mathrm{ext}}=0.2$" + "\n(Weakly coupled)", fontsize=8.5, fontweight="bold")
    axes[1, 0].set_ylabel(r"$k_{\mathrm{ext}}=0.5$" + "\n(Nonlinear)", fontsize=8.5, fontweight="bold")
    fig8.subplots_adjust(left=0.06, right=0.92, top=0.83, bottom=0.05, wspace=0.08, hspace=0.12)
    cax = fig8.add_axes([0.935, 0.12, 0.012, 0.68])
    fig8.colorbar(im, cax=cax, label=f"GIM (epoch-averaged, shared vmax={vmax_all:.2f})")
    fig8.suptitle("Forrester et al. (2024) Fig. 8 — Frequency-Specific MEG GIM FC (1 s Hanning, 50% Overlap)", fontsize=11.5, fontweight="bold")
    return fig8


def plot_fig9_gap_sweep(res: Dict[str, object]) -> plt.Figure:
    """Fig. 9: Gap-junction strength sweep on α-band MEG GIM FC."""
    fig9, axes9 = plt.subplots(1, 3, figsize=(11.8, 3.7))
    pairs = [(0.01, 0.025), (0.03, 0.075), (0.05, 0.125)]
    vmax = max(float(np.percentile(m, 98)) for m in res["sweep_fcs"])
    vmax = max(vmax, 0.1)
    for ax, mat, (ke, ki) in zip(axes9, res["sweep_fcs"], pairs):
        im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=vmax)
        ax.set_title(rf"$\kappa_v^{{EE}}={ke},\ \kappa_v^{{II}}={ki}$", fontweight="bold")
        ax.set_xlabel("Region"); ax.set_ylabel("Region")
        fig9.colorbar(im, ax=ax, shrink=0.82)
    dur_s = res.get("sweep_dur_s", 20.0)
    fig9.suptitle(f"Forrester et al. (2024) Fig. 9 — Gap-Junction Sweep (α-band GIM, {dur_s:g} s, shared vmax={vmax:.2f})", fontsize=11, fontweight="bold")
    fig9.tight_layout()
    return fig9


def plot_fig10_jr(jr_res: Dict[str, object], qif_fcs: Sequence[np.ndarray]) -> plt.Figure:
    """Fig. 10: Compare Next-Gen QIF+gap-junction vs built-in JansenRit."""
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.0))
    picks = [0, 2, 3, 6]
    for col, bi in enumerate(picks):
        vmax_j = max(float(np.percentile(jr_res["fcs"][bi], 98)), 0.1)
        im_j = axes[0, col].imshow(jr_res["fcs"][bi], cmap="viridis", vmin=0.0, vmax=vmax_j)
        axes[0, col].set_title(f"JR — {MEG_BANDS[bi][0]}\n(vmax={vmax_j:.2f})", fontsize=8.5, fontweight="bold")
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
        fig.colorbar(im_j, ax=axes[0, col], shrink=0.78)

        vmax_q = max(float(np.percentile(qif_fcs[bi], 98)), 0.1)
        im_q = axes[1, col].imshow(qif_fcs[bi], cmap="viridis", vmin=0.0, vmax=vmax_q)
        axes[1, col].set_title(f"QIF+Gap — {MEG_BANDS[bi][0]}\n(vmax={vmax_q:.2f})", fontsize=8.5, fontweight="bold")
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
        fig.colorbar(im_q, ax=axes[1, col], shrink=0.78)
    fig.suptitle("Forrester et al. (2024) Fig. 10 — Jansen–Rit vs Next-Gen QIF+Gap (Per-Panel 98th Pct Scaling)", fontsize=11, fontweight="bold")
    fig.tight_layout(h_pad=2.8, rect=[0, 0, 1, 0.94])
    return fig
