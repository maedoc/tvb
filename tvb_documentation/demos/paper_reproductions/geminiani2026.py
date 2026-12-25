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
"""Pure-TVB (``CerebellarMF`` + ``ExprVm`` + ``mosaic``) reproduction of Geminiani et al. (2026).

Extends TVB's Lorenzi et al. (2025) ``cMF-TVB`` demo from slow resting-state BOLD FC
to fast millisecond sensorimotor integration (5-47 Hz, theta 6-12 Hz & gamma 25-47 Hz
``GAMMA_POPA_BAND`` ``M1-S1`` coherence during rhythmic mouse whisking; note Paper
Fig. R2B defines gamma as 25-60 Hz), validated against empirical mouse LFP data
from Popa et al. (2013) (Control vs. Muscimol cerebellar inactivation).

Replaces the NEST spiking cerebellar scaffold with a multi-channel pure-TVB
olivocerebellar engine: ``K = 8`` parallel ``models.CerebellarMF`` microzones per
hemisphere coupled via signed inhibitory ``PC -| CN`` projections to ``K = 8`` parallel
``CerebellarNucleiChannelExpr`` channels per hemisphere, which also receive direct
excitatory ``MF -> CN`` projections (``MOStoCN``).

Reference:
    Geminiani, A., Meier, J. M., Perdikis, D., Ouertani, S., Casellato, C.,
    Ritter, P., & D'Angelo, E. U. (2026). The Cerebellar Engine: Multiscale
    Digital Brain Co-simulations Reveal How Cerebellar Spiking Architecture
    Shapes Cortical Coherence. bioRxiv 10.64898/2026.04.02.715849v3.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import signal, stats

from tvb.analyzers.phase_synchrony import compute_plv
from tvb.analyzers.spectral import compute_welch_psd
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear

from .data_utils import load_geminiani2026_dataset

K_CHANNELS = 8
THETA_BAND = (6.0, 12.0)
BETA_BAND = (13.0, 24.0)
GAMMA_BAND = (25.0, 60.0)
GAMMA_POPA_BAND = (25.0, 47.0)
BAND_DEF_PSD = (
    ("Delta", (1.0, 4.0)),
    ("Theta", (5.0, 12.0)),
    ("Beta", (13.0, 24.0)),
    ("Gamma", (25.0, 47.0)),
)

CONDITIONS_ORDER = (
    "Control",
    "CerebOFF",
    "TVB-only",
    "PCtoCN",
    "MOStoCN",
    "MLItoPC",
    "GLOtoGRC",
    "GLOtoGOL",
)
LESION_ORDER = ("Control", "PCtoCN", "MOStoCN", "MLItoPC", "GLOtoGRC", "GLOtoGOL")

COND_COLORS = {
    "Control": "#1f77b4",
    "CerebOFF": "#d62728",
    "TVB-only": "#7f7f7f",
    "PCtoCN": "#ff7f0e",
    "MOStoCN": "#9467bd",
    "MLItoPC": "#2ca02c",
    "GLOtoGRC": "#17becf",
    "GLOtoGOL": "#8c564b",
}

TASK_NODE_LABELS = (
    "S1brl",
    "M1",
    "S1-Thal",
    "M1-Thal",
    "Facial",
    "Whiskers",
    "Trigeminal",
    "Medulla",
    "cCN",
)


# ---------------------------------------------------------------------------
# 1. Custom ExprVm Models (all projection sources are integrated variables!)
# ---------------------------------------------------------------------------


class SensorimotorCorticalWCExpr(models.Model):
    """Griffiths/Wilson-Cowan cortical & subcortical node with peripheral whisking drive.

    Exposes an integrated fast synaptic rate variable ``rE`` (``tau = 1.5 ms``) for
    ``mosaic`` projections, plus embedded Stuart-Landau theta (``7.5 Hz``) and damped
    gamma (``38 Hz``) peripheral generators active only where ``stim_w, stim_g > 0``
    (``Whiskers``, ``Trigeminal``, and ``Medulla``).
    """

    G_e = NArray(default=np.array([0.55]), domain=Range(lo=0.0, hi=5.0))
    w_ee = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=4.0))
    w_ei = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=4.0))
    w_ie = NArray(default=np.array([-2.2]), domain=Range(lo=-6.0, hi=0.0))
    w_ii = NArray(default=np.array([-0.5]), domain=Range(lo=-4.0, hi=0.0))
    w_se = NArray(default=np.array([1.35]), domain=Range(lo=0.0, hi=5.0))
    w_si = NArray(default=np.array([0.20]), domain=Range(lo=0.0, hi=2.0))
    tau_e = NArray(default=np.array([6.5]), domain=Range(lo=1.0, hi=100.0))
    tau_i = NArray(default=np.array([5.5]), domain=Range(lo=1.0, hi=100.0))
    beta = NArray(default=np.array([5.5]), domain=Range(lo=0.5, hi=50.0))
    sigma = NArray(default=np.array([0.0]), domain=Range(lo=-5.0, hi=5.0))
    I_e = NArray(default=np.array([-0.18]), domain=Range(lo=-3.0, hi=3.0))
    I_i = NArray(default=np.array([-0.32]), domain=Range(lo=-3.0, hi=3.0))
    stim_w = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=5.0))
    stim_g = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=5.0))
    omega_w = NArray(default=np.array([2.0 * math.pi * 7.5 / 1000.0]), domain=Range(lo=0.0, hi=0.5))
    omega_g = NArray(default=np.array([2.0 * math.pi * 38.0 / 1000.0]), domain=Range(lo=0.0, hi=1.0))

    state_variables = ("E", "I", "rE", "xw", "yw", "xg", "yg")
    _nvar = 7
    cvar = np.array([2, 0], dtype=np.int32)
    coupling_terms = ("c_lr", "c_th")
    parameter_names = (
        "G_e", "w_ee", "w_ei", "w_ie", "w_ii", "w_se", "w_si",
        "tau_e", "tau_i", "beta", "sigma", "I_e", "I_i",
        "stim_w", "stim_g", "omega_w", "omega_g",
    )
    variables_of_interest = TraitList(
        of=str, default=("E", "rE"), choices=("E", "I", "rE", "xw", "yw", "xg", "yg")
    )
    state_variable_range = Final(
        default={
            "E": np.array([-0.15, 0.05]),
            "I": np.array([-0.36, -0.24]),
            "rE": np.array([0.28, 0.52]),
            "xw": np.array([-0.5, 0.5]),
            "yw": np.array([-0.5, 0.5]),
            "xg": np.array([-0.3, 0.3]),
            "yg": np.array([-0.3, 0.3]),
        }
    )
    dfun_intermediates = Final(
        default=(
            ("s_e", "1.0 / (1.0 + exp(-clip(beta * (E - sigma), -20.0, 20.0)))"),
            ("s_i", "1.0 / (1.0 + exp(-clip(beta * (I - sigma), -20.0, 20.0)))"),
            ("rw2", "xw * xw + yw * yw"),
            ("rg2", "xg * xg + yg * yg"),
            ("drv_w", "stim_w * xw"),
            ("drv_g", "stim_g * (0.65 + 0.35 * xw) * xg"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "E": "(-E + w_ee * s_e + w_ie * s_i + G_e * c_lr + w_se * c_th + I_e + drv_w + drv_g) / tau_e",
            "I": "(-I + w_ii * s_i + w_ei * s_e + w_si * c_th + I_i) / tau_i",
            "rE": "(-rE + s_e) / 1.5",
            "xw": "(0.008 - 0.008 * rw2) * xw - omega_w * yw",
            "yw": "(0.008 - 0.008 * rw2) * yw + omega_w * xw",
            "xg": "(-0.015 - 0.005 * rg2) * xg - omega_g * yg",
            "yg": "(-0.015 - 0.005 * rg2) * yg + omega_g * xg",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        E, I, rE = state_variables[0], state_variables[1], state_variables[2]
        xw, yw, xg, yg = state_variables[3], state_variables[4], state_variables[5], state_variables[6]
        c_lr, c_th = coupling[0], coupling[1]
        s_e = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (E - self.sigma), -20.0, 20.0)))
        s_i = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (I - self.sigma), -20.0, 20.0)))
        rw2 = xw * xw + yw * yw
        rg2 = xg * xg + yg * yg
        drv_w = self.stim_w * xw
        drv_g = self.stim_g * (0.65 + 0.35 * xw) * xg
        dE = (-E + self.w_ee * s_e + self.w_ie * s_i + self.G_e * c_lr + self.w_se * c_th + self.I_e + drv_w + drv_g) / self.tau_e
        dI = (-I + self.w_ii * s_i + self.w_ei * s_e + self.w_si * c_th + self.I_i) / self.tau_i
        drE = (-rE + s_e) / 1.5
        dxw = (0.008 - 0.008 * rw2) * xw - self.omega_w * yw
        dyw = (0.008 - 0.008 * rw2) * yw + self.omega_w * xw
        dxg = (-0.015 - 0.005 * rg2) * xg - self.omega_g * yg
        dyg = (-0.015 - 0.005 * rg2) * yg + self.omega_g * xg
        return np.array([dE, dI, drE, dxw, dyw, dxg, dyg])


class SensorimotorThalamicWCExpr(models.Model):
    """Specific thalamic relay (S) & reticular (R) node receiving CN and sensory inputs."""

    w_es = NArray(default=np.array([0.50]), domain=Range(lo=0.0, hi=4.0))
    w_er = NArray(default=np.array([0.45]), domain=Range(lo=0.0, hi=4.0))
    w_sr = NArray(default=np.array([0.50]), domain=Range(lo=0.0, hi=4.0))
    w_rs = NArray(default=np.array([-1.20]), domain=Range(lo=-5.0, hi=0.0))
    w_trig = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=5.0))
    w_cn = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=5.0))
    tau_s = NArray(default=np.array([4.5]), domain=Range(lo=1.0, hi=80.0))
    tau_r = NArray(default=np.array([5.0]), domain=Range(lo=1.0, hi=80.0))
    beta = NArray(default=np.array([5.5]), domain=Range(lo=0.5, hi=50.0))
    sigma = NArray(default=np.array([0.0]), domain=Range(lo=-5.0, hi=5.0))
    I_s = NArray(default=np.array([-0.15]), domain=Range(lo=-3.0, hi=3.0))
    I_r = NArray(default=np.array([-0.25]), domain=Range(lo=-3.0, hi=3.0))

    state_variables = ("S", "R", "rS", "rR")
    _nvar = 4
    cvar = np.array([0, 1, 2, 3], dtype=np.int32)
    coupling_terms = ("c_ctx", "c_ret", "c_trig", "c_cn")
    parameter_names = (
        "w_es", "w_er", "w_sr", "w_rs", "w_trig", "w_cn",
        "tau_s", "tau_r", "beta", "sigma", "I_s", "I_r",
    )
    variables_of_interest = TraitList(
        of=str, default=("S", "rS"), choices=("S", "R", "rS", "rR")
    )
    state_variable_range = Final(
        default={
            "S": np.array([-0.15, 0.05]),
            "R": np.array([-0.30, -0.15]),
            "rS": np.array([0.30, 0.55]),
            "rR": np.array([0.15, 0.35]),
        }
    )
    dfun_intermediates = Final(
        default=(
            ("s_s", "1.0 / (1.0 + exp(-clip(beta * (S - sigma), -20.0, 20.0)))"),
            ("s_r", "1.0 / (1.0 + exp(-clip(beta * (R - sigma), -20.0, 20.0)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S": "(-S + w_es * c_ctx + w_rs * c_ret + w_trig * c_trig + w_cn * c_cn + I_s) / tau_s",
            "R": "(-R + w_er * c_ctx + w_sr * s_s + I_r) / tau_r",
            "rS": "(-rS + s_s) / 1.5",
            "rR": "(-rR + s_r) / 1.5",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        S, R, rS, rR = state_variables[0], state_variables[1], state_variables[2], state_variables[3]
        c_ctx, c_ret, c_trig, c_cn = coupling[0], coupling[1], coupling[2], coupling[3]
        s_s = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (S - self.sigma), -20.0, 20.0)))
        s_r = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (R - self.sigma), -20.0, 20.0)))
        dS = (-S + self.w_es * c_ctx + self.w_rs * c_ret + self.w_trig * c_trig + self.w_cn * c_cn + self.I_s) / self.tau_s
        dR = (-R + self.w_er * c_ctx + self.w_sr * s_s + self.I_r) / self.tau_r
        drS = (-rS + s_s) / 1.5
        drR = (-rR + s_r) / 1.5
        return np.array([dS, dR, drS, drR])


class CerebellarNucleiChannelExpr(models.Model):
    """Parallel Cerebellar Nuclei (CN/DCN) channel receiving MF excitation & PC inhibition.

    Fast AMPA-like mossy-fiber kinetics (``tau_mf = 1.2 ms``) preserve gamma (25-47 Hz)
    and theta (6-12 Hz) phase alignment. ``I_base`` enables exact firing-rate
    normalization matching Geminiani et al. (2026) (``rising_net/scripts/bash_utils.py``).
    """

    g_mf = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
    # (Analysis below uses GAMMA_POPA_BAND = 25-47 Hz consistently across CSD & coherence.)
    # Note: NEST reference uses tau_inh = 0.7 ms < tau_exc = 1.0 ms; here tau_pc = 8.5 ms
    # acts as a slower mean-field GABA filter tuned to preserve parallel-channel decorrelation.
    tau_mf = NArray(default=np.array([1.2]), domain=Range(lo=0.3, hi=20.0))
    tau_pc = NArray(default=np.array([8.5]), domain=Range(lo=0.3, hi=20.0))
    tau_cn = NArray(default=np.array([2.2]), domain=Range(lo=0.5, hi=30.0))
    I_base = NArray(default=np.array([0.0]), domain=Range(lo=-10.0, hi=10.0))
    r_max = NArray(default=np.array([140.0]), domain=Range(lo=10.0, hi=300.0))
    gain_cn = NArray(default=np.array([1.8]), domain=Range(lo=0.1, hi=10.0))
    theta_cn = NArray(default=np.array([0.05]), domain=Range(lo=-5.0, hi=5.0))

    state_variables = ("u_cn", "s_mf", "s_pc", "r_cn")
    _nvar = 4
    cvar = np.array([3, 1, 2], dtype=np.int32)
    coupling_terms = ("c_mf", "c_pc", "c_lat")
    parameter_names = (
        "g_mf", "tau_mf", "tau_pc", "tau_cn", "I_base", "r_max", "gain_cn", "theta_cn",
    )
    variables_of_interest = TraitList(
        of=str, default=("u_cn", "s_mf", "s_pc", "r_cn"), choices=("u_cn", "s_mf", "s_pc", "r_cn")
    )
    state_variable_range = Final(
        default={
            "u_cn": np.array([0.1, 0.3]),
            "s_mf": np.array([0.2, 0.5]),
            "s_pc": np.array([-0.4, -0.1]),
            "r_cn": np.array([45.0, 65.0]),
        }
    )
    dfun_intermediates = Final(
        default=(
            ("f_cn", "r_max / (1.0 + exp(-clip(gain_cn * (u_cn - theta_cn), -20.0, 20.0)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "u_cn": "(-u_cn + g_mf * s_mf + s_pc + c_lat + I_base) / tau_cn",
            "s_mf": "(-s_mf + c_mf) / tau_mf",
            "s_pc": "(-s_pc + c_pc) / tau_pc",
            "r_cn": "(-r_cn + f_cn) / 1.2",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        u_cn, s_mf, s_pc, r_cn = state_variables[0], state_variables[1], state_variables[2], state_variables[3]
        c_mf, c_pc, c_lat = coupling[0], coupling[1], coupling[2]
        f_cn = self.r_max / (1.0 + np.exp(-np.clip(self.gain_cn * (u_cn - self.theta_cn), -20.0, 20.0)))
        du_cn = (-u_cn + self.g_mf * s_mf + s_pc + c_lat + self.I_base) / self.tau_cn
        ds_mf = (-s_mf + c_mf) / self.tau_mf
        ds_pc = (-s_pc + c_pc) / self.tau_pc
        dr_cn = (-r_cn + f_cn) / 1.2
        return np.array([du_cn, ds_mf, ds_pc, dr_cn])


def verify_exprvm_parity() -> Dict[str, float]:
    """Compare compiled C++ ExprVm against Python backend on 2-node deterministic runs."""
    specs = [
        ("SensorimotorCorticalWCExpr", SensorimotorCorticalWCExpr(stim_w=np.array([0.4]), stim_g=np.array([0.3])),
         np.array([-0.05, -0.30, 0.42, 0.3, 0.1, 0.1, 0.05])),
        ("SensorimotorThalamicWCExpr", SensorimotorThalamicWCExpr(w_trig=np.array([0.4]), w_cn=np.array([0.2])),
         np.array([-0.05, -0.22, 0.43, 0.24])),
        ("CerebellarNucleiChannelExpr", CerebellarNucleiChannelExpr(I_base=np.array([0.3])),
         np.array([0.22, 0.45, -0.25, 58.0])),
    ]
    out: Dict[str, float] = {}
    for name, mdl_cpp, x0 in specs:
        mdl_py = mdl_cpp.__class__(**{p: getattr(mdl_cpp, p).copy() for p in mdl_cpp.parameter_names})
        n_var = mdl_cpp._nvar
        ic = np.repeat(x0[:, None, None], 2, axis=1).astype(np.float64)
        w2 = np.array([[0.0, 0.4], [0.4, 0.0]], dtype=np.float64)
        l2 = np.full((2, 2), 6.0, dtype=np.float64)
        src_sv = mdl_cpp.state_variables[int(mdl_cpp.cvar[0])]

        sn_cpp = Subnetwork(
            name="p_cpp", model=mdl_cpp, scheme=integrators.EulerDeterministic(dt=0.1),
            nnodes=2, monitors=[monitors.Raw(variables_of_interest=np.arange(n_var))],
        )
        sn_cpp.projections = [intra(sn_cpp, src_sv, 0, weights=w2, lengths=l2, cv=3.0, coupling=Linear(a=1.0))]
        sim_cpp = Simulator(nets=NetworkSet(subnets=[sn_cpp]).configure(), simulation_length=5.0, backend="cpp")
        sim_cpp.run(initial_conditions=[ic])
        y_cpp = np.asarray(sn_cpp.monitors[0].samples, dtype=np.float64)

        sn_py = Subnetwork(
            name="p_py", model=mdl_py, scheme=integrators.EulerDeterministic(dt=0.1),
            nnodes=2, monitors=[monitors.Raw(variables_of_interest=np.arange(n_var))],
        )
        sn_py.projections = [intra(sn_py, src_sv, 0, weights=w2, lengths=l2, cv=3.0, coupling=Linear(a=1.0))]
        sim_py = Simulator(nets=NetworkSet(subnets=[sn_py]).configure(), simulation_length=5.0, backend="python")
        sim_py.run(initial_conditions=[ic])
        y_py = np.asarray(sn_py.monitors[0].samples, dtype=np.float64)
        out[name] = float(np.max(np.abs(y_cpp - y_py)))
    return out


# ---------------------------------------------------------------------------
# 2. Multi-Channel Mosaic Builder (extends Lorenzi et al. 2025 cMF-TVB)
# ---------------------------------------------------------------------------


def _build_node_partition(dataset: Dict[str, object]) -> Dict[str, object]:
    """Split the 214-ROI connectome into non-thalamic cortex/subctx & specific thalami."""
    inds = dataset["inds"]
    is_thal = dataset["is_thalspec"]
    excl = set(inds["ansilob"].tolist()) | set(inds["cereb_nuclei"].tolist())
    n_reg = len(dataset["region_labels"])
    ctx_idx = np.array([i for i in range(n_reg) if (not is_thal[i]) and (i not in excl)], dtype=int)
    thal_idx = np.where(is_thal)[0].astype(int)
    ctx_pos = {int(g): k for k, g in enumerate(ctx_idx)}
    thal_pos = {int(g): k for k, g in enumerate(thal_idx)}
    return {
        "ctx_idx": ctx_idx,
        "thal_idx": thal_idx,
        "ctx_pos": ctx_pos,
        "thal_pos": thal_pos,
        "m1": [ctx_pos[int(i)] for i in inds["m1"]],
        "s1": [ctx_pos[int(i)] for i in inds["s1brl"]],
        "facial": [ctx_pos[int(i)] for i in inds["facial"]],
        "whiskers": [ctx_pos[int(i)] for i in inds["whiskers"]],
        "trigeminal": [ctx_pos[int(i)] for i in inds["trigeminal"]],
        "medulla": [ctx_pos[int(i)] for i in inds["medulla"]],
        "ponssens": [ctx_pos[int(i)] for i in inds["ponssens"]],
        "ponsmotor": [ctx_pos[int(i)] for i in inds["ponsmotor"]],
        "m1thal": [thal_pos[int(i)] for i in inds["m1thal"]],
        "s1thal": [thal_pos[int(i)] for i in inds["s1brlthal"]],
    }


def _row_normalize(w: np.ndarray, cap: float = 1.0) -> np.ndarray:
    out = np.asarray(w, dtype=np.float64).copy()
    row_sum = out.sum(axis=1, keepdims=True)
    mask = row_sum[:, 0] > 0.0
    out[mask] = out[mask] / row_sum[mask] * cap
    return out


def _build_ctx_model(part: Dict[str, object], stim_w_amp: float = 0.95, stim_g_amp: float = 1.35) -> SensorimotorCorticalWCExpr:
    n_ctx = len(part["ctx_idx"])
    stim_w = np.zeros(n_ctx, dtype=np.float64)
    stim_g = np.zeros(n_ctx, dtype=np.float64)
    omg = np.full(n_ctx, 2.0 * math.pi * 36.0 / 1000.0, dtype=np.float64)
    for idx in part["whiskers"]:
        stim_w[idx] = stim_w_amp
        stim_g[idx] = stim_g_amp
        omg[idx] = 2.0 * math.pi * 29.0 / 1000.0
    for idx in part["trigeminal"]:
        stim_w[idx] = 0.65 * stim_w_amp
        stim_g[idx] = 0.80 * stim_g_amp
        omg[idx] = 2.0 * math.pi * 36.0 / 1000.0
    for idx in part["medulla"]:
        stim_w[idx] = 0.60 * stim_w_amp
        stim_g[idx] = 0.75 * stim_g_amp
        omg[idx] = 2.0 * math.pi * 43.0 / 1000.0
    return SensorimotorCorticalWCExpr(stim_w=stim_w, stim_g=stim_g, omega_g=omg)


def _build_thal_model(part: Dict[str, object], w_cn_thal: float) -> SensorimotorThalamicWCExpr:
    n_thal = len(part["thal_idx"])
    w_trig = np.zeros(n_thal, dtype=np.float64)
    w_cn = np.zeros(n_thal, dtype=np.float64)
    for idx in part["s1thal"]:
        w_trig[idx] = 0.28
        w_cn[idx] = w_cn_thal * 0.95
    for idx in part["m1thal"]:
        w_cn[idx] = w_cn_thal * 1.15
    return SensorimotorThalamicWCExpr(w_trig=w_trig, w_cn=w_cn)


def _build_crbl_mf_model(
    n_ch: int,
    q_mli_pc: float = 1.244,
    mf_to_grc: float = 1.0,
    mf_to_goc: float = 1.0,
    ext_grc: float = 0.004,
    ext_goc: float = 0.004,
    e_l_pc_shift: float = 0.0,
    alpha_pc: float = 5.0,
) -> models.CerebellarMF:
    """Instantiate built-in ``models.CerebellarMF`` across ``2 * K`` parallel microzones."""
    k = n_ch // 2
    offsets = np.linspace(-0.7, 0.7, k)
    e_l_pc = -59.0 + e_l_pc_shift + np.concatenate([offsets, offsets])
    ext_e = ext_grc * np.concatenate([np.linspace(0.8, 1.2, k), np.linspace(0.8, 1.2, k)])
    return models.CerebellarMF(
        variables_of_interest=("GrC", "GoC", "MLI", "PC"),
        use_legacy_goc_e_e=np.array([False]),
        add_noise_mli_pc=np.array([True]),
        Q_mli_pc=np.array([q_mli_pc]),
        mf_to_grc=np.array([mf_to_grc]),
        mf_to_goc=np.array([mf_to_goc]),
        external_input_ex_ex=ext_e,
        external_input_in_ex=np.array([ext_goc]),
        E_L_pc=e_l_pc,
        alpha_pc=np.array([alpha_pc]),
        weight_noise=np.array([0.020]),
    )


def _condition_cfg(condition: str) -> Dict[str, float]:
    """Parameter overrides & rate-normalization currents per lesion condition."""
    base = {
        "w_pc_cn": 22.0,
        "w_mf_cn": 1.85,
        # Applied after r_cn Hz -> kHz conversion (Linear(a=1e-3)); equivalent to 0.015 in raw Hz units.
        "w_cn_thal": 15.0,
        "cn_i_base": 1.05,
        "q_mli_pc": 1.244,
        "mf_to_grc": 1.0,
        "mf_to_goc": 1.0,
        "ext_grc": 0.030,
        "ext_goc": 0.004,
        "e_l_pc_shift": 0.0,
        "alpha_pc": 5.0,
        "use_cereb_engine": 1.0,
    }
    overrides = {
        "Control": {},
        "CerebOFF": {"w_cn_thal": 0.0},
        "TVB-only": {"use_cereb_engine": 0.0, "w_cn_thal": 0.0},
        "PCtoCN": {"w_pc_cn": 0.0, "cn_i_base": -0.45},
        "MOStoCN": {"w_mf_cn": 0.0, "cn_i_base": 1.45},
        "MLItoPC": {"q_mli_pc": 1e-6, "cn_i_base": 2.34},
        "GLOtoGRC": {"mf_to_grc": 0.0, "ext_grc": 0.030, "cn_i_base": 1.05},
        "GLOtoGOL": {"mf_to_goc": 0.0, "ext_goc": 0.004, "cn_i_base": 1.05},
    }
    base.update(overrides[condition])
    return base


def _build_mf_to_crbl_weights(part: Dict[str, object], n_ctx: int, n_ch: int) -> Tuple[np.ndarray, np.ndarray]:
    """Contralateral mossy-fiber matrix from sensory/pontine nuclei to ``2 * K`` microzones."""
    k = n_ch // 2
    w_crbl = np.zeros((n_ch, n_ctx), dtype=np.float64)
    w_cn = np.zeros((n_ch, n_ctx), dtype=np.float64)
    # Hemisphere h in {0 (R), 1 (L)} receives contralateral (1 - h) sensory/pontine MF drive.
    for h in (0, 1):
        c_h = 1 - h
        srcs = [
            (part["trigeminal"][c_h], 0.40),
            (part["medulla"][c_h], 0.40),
            (part["ponsmotor"][c_h], 0.20),
        ]
        for j in range(k):
            ch = h * k + j
            for src_idx, wt in srcs:
                # Direct MF -> CN shares the fast sensorimotor signal across parallel CN channels.
                w_cn[ch, src_idx] += wt
                # Cortical GrC/GoC microzones receive graded receptive-field weights.
                w_crbl[ch, src_idx] += wt * (0.6 + 0.8 * (j / max(1, k - 1)))
    return w_crbl, w_cn


def _build_pc_to_cn_weights(n_ch: int) -> np.ndarray:
    """One-to-one + weak surround inhibitory PC -> CN projection within each hemisphere."""
    k = n_ch // 2
    w = np.zeros((n_ch, n_ch), dtype=np.float64)
    for h in (0, 1):
        for j in range(k):
            idx = h * k + j
            w[idx, idx] = 1.0
            w[idx, h * k + ((j + 1) % k)] = 0.08
    return w


def _build_cn_to_thal_weights(part: Dict[str, object], n_thal: int, n_ch: int) -> np.ndarray:
    """Convergent contralateral CN -> {M1-Thal, S1-Thal} projection (1/K average)."""
    k = n_ch // 2
    w = np.zeros((n_thal, n_ch), dtype=np.float64)
    for h in (0, 1):
        cn_slice = slice((1 - h) * k, (2 - h) * k)
        w[part["m1thal"][h], cn_slice] = 1.0 / k
        w[part["s1thal"][h], cn_slice] = 1.0 / k
    return w


def _make_scheme(dt: float, nsig_vec: np.ndarray, seed: int) -> integrators.HeunStochastic:
    rng_state = np.random.RandomState(seed)
    return integrators.HeunStochastic(
        dt=dt,
        noise=integrators.noise.Additive(nsig=nsig_vec, random_stream=rng_state),
    )


def _initial_states_for_mosaic(n_ctx: int, n_thal: int, n_ch: int, use_cereb: bool) -> List[np.ndarray]:
    rng = np.random.default_rng(123)
    ic_ctx = np.zeros((7, n_ctx, 1), dtype=np.float32)
    ic_ctx[0, :, 0] = -0.05 + rng.uniform(-0.02, 0.02, n_ctx)
    ic_ctx[1, :, 0] = -0.30 + rng.uniform(-0.02, 0.02, n_ctx)
    ic_ctx[2, :, 0] = 0.42
    ic_ctx[3, :, 0] = 0.35
    ic_ctx[4, :, 0] = 0.15
    ic_ctx[5, :, 0] = 0.10
    ic_ctx[6, :, 0] = 0.05
    ic_thal = np.zeros((4, n_thal, 1), dtype=np.float32)
    ic_thal[0, :, 0] = -0.05
    ic_thal[1, :, 0] = -0.22
    ic_thal[2, :, 0] = 0.43
    ic_thal[3, :, 0] = 0.24
    if not use_cereb:
        return [ic_ctx, ic_thal]
    ic_crbl = np.repeat(np.array([0.5e-3, 4.0e-3, 15.0e-3, 35.0e-3, 0.0], dtype=np.float32)[:, None, None], n_ch, axis=1)
    ic_cn = np.repeat(np.array([0.22, 0.45, -0.25, 58.0], dtype=np.float32)[:, None, None], n_ch, axis=1)
    return [ic_ctx, ic_thal, ic_crbl, ic_cn]


def _make_base_subnets(
    dataset: Dict[str, object],
    part: Dict[str, object],
    cfg: Dict[str, float],
    dt: float,
    seed: int,
) -> Tuple[Subnetwork, Subnetwork, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create the cortex/subctx & thalamus Subnetworks and their normalized weights."""
    ctx_idx, thal_idx = part["ctx_idx"], part["thal_idx"]
    n_ctx, n_thal = len(ctx_idx), len(thal_idx)
    w_all = dataset["weights"]
    tl_all = dataset["tract_lengths"]
    w_cc = _row_normalize(w_all[np.ix_(ctx_idx, ctx_idx)], cap=0.22)
    # Enhance direct task loop pathways while keeping M1 <-> S1 modest (matching Muscimol baseline).
    for h in (0, 1):
        w_cc[part["whiskers"][h], part["facial"][h]] = 0.75
        w_cc[part["trigeminal"][h], part["whiskers"][h]] = 0.90
        w_cc[part["medulla"][h], part["trigeminal"][h]] = 0.70
        w_cc[part["s1"][h], part["m1"][h]] = 0.10
        w_cc[part["m1"][h], part["s1"][h]] = 0.14
    l_cc = np.maximum(3.0 * dt, tl_all[np.ix_(ctx_idx, ctx_idx)])
    # Specific thalamocortical loops: keep M1-Thal<->M1 and S1-Thal<->S1 sharp (no all-to-all broadcast).
    w_ct = _row_normalize(w_all[np.ix_(ctx_idx, thal_idx)], cap=0.05)
    w_tc = _row_normalize(w_all[np.ix_(thal_idx, ctx_idx)], cap=0.06)
    for h in (0, 1):
        w_ct[part["m1"][h], :] = 0.0
        w_ct[part["s1"][h], :] = 0.0
        w_ct[part["m1"][h], part["m1thal"][h]] = 1.65
        w_ct[part["s1"][h], part["s1thal"][h]] = 1.65
        w_tc[part["m1thal"][h], :] = 0.0
        w_tc[part["s1thal"][h], :] = 0.0
        w_tc[part["m1thal"][h], part["m1"][h]] = 0.40
        w_tc[part["s1thal"][h], part["s1"][h]] = 0.40
    l_ct = np.maximum(3.0 * dt, tl_all[np.ix_(ctx_idx, thal_idx)])
    l_tc = np.maximum(3.0 * dt, tl_all[np.ix_(thal_idx, ctx_idx)])

    nsig_ctx = np.array([6.5e-3, 6e-4, 0.0, 0.0, 0.0, 0.14, 0.14])[:, None, None]
    nsig_thal = np.array([2.5e-3, 5e-4, 0.0, 0.0])[:, None, None]
    ctx_sn = Subnetwork(
        name="cortex_subctx",
        model=_build_ctx_model(part),
        scheme=_make_scheme(dt, nsig_ctx, seed=seed),
        nnodes=n_ctx,
        node_indices=ctx_idx,
        monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0, 1]))],
    )
    thal_sn = Subnetwork(
        name="thalamus",
        model=_build_thal_model(part, w_cn_thal=cfg["w_cn_thal"]),
        scheme=_make_scheme(dt, nsig_thal, seed=seed + 101),
        nnodes=n_thal,
        node_indices=thal_idx,
        monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0, 1]))],
    )
    # Connect cortex <-> cortex (slot 0: c_lr) and thalamus <-> thalamus reticular loop (slot 1: c_ret).
    ctx_sn.projections = [intra(ctx_sn, "rE", 0, weights=w_cc, lengths=l_cc, cv=3.0, coupling=Linear(a=0.45))]
    w_ret = np.eye(n_thal, dtype=np.float64)
    l_ret = np.full((n_thal, n_thal), 15.0, dtype=np.float64)  # 5 ms intrathalamic delay
    thal_sn.projections = [intra(thal_sn, "rR", 1, weights=w_ret, lengths=l_ret, cv=3.0, coupling=Linear(a=1.0))]
    return ctx_sn, thal_sn, w_ct, l_ct, w_tc, l_tc


def build_cerebellar_engine_mosaic(
    dataset: Dict[str, object],
    condition: str = "Control",
    k_channels: int = K_CHANNELS,
    dt: float = 0.1,
    seed: int = 0,
    cfg_override: Dict[str, float] | None = None,
) -> Tuple[NetworkSet, List[np.ndarray], Dict[str, object]]:
    """Build the 4-subnetwork pure-TVB Cerebellar Engine mosaic (or 2-subnet TVB-only)."""
    cfg = _condition_cfg(condition)
    if cfg_override:
        cfg.update(cfg_override)
    part = _build_node_partition(dataset)
    n_ctx, n_thal = len(part["ctx_idx"]), len(part["thal_idx"])
    n_ch = 2 * k_channels
    use_cereb = bool(cfg["use_cereb_engine"] > 0.5)

    ctx_sn, thal_sn, w_ct, l_ct, w_tc, l_tc = _make_base_subnets(dataset, part, cfg, dt, seed)
    projs = [
        inter(thal_sn, ctx_sn, "rS", 1, weights=w_ct, lengths=l_ct, cv=3.0, coupling=Linear(a=0.35)),
        inter(ctx_sn, thal_sn, "rE", 0, weights=w_tc, lengths=l_tc, cv=3.0, coupling=Linear(a=0.55)),
    ]
    # Contralateral sensory trigeminal/medulla -> S1-Thal relay (slot 2: c_trig)
    w_trig = np.zeros((n_thal, n_ctx), dtype=np.float64)
    for h in (0, 1):
        w_trig[part["s1thal"][h], part["trigeminal"][1 - h]] = 0.55
        w_trig[part["s1thal"][h], part["medulla"][1 - h]] = 0.45
    l_trig = np.full((n_thal, n_ctx), 12.0, dtype=np.float64)
    projs.append(inter(ctx_sn, thal_sn, "rE", 2, weights=w_trig, lengths=l_trig, cv=3.0, coupling=Linear(a=1.0)))

    subnets = [ctx_sn, thal_sn]
    if use_cereb:
        crbl_model = _build_crbl_mf_model(
            n_ch=n_ch,
            q_mli_pc=cfg["q_mli_pc"],
            mf_to_grc=cfg["mf_to_grc"],
            mf_to_goc=cfg["mf_to_goc"],
            ext_grc=cfg["ext_grc"],
            ext_goc=cfg["ext_goc"],
            e_l_pc_shift=cfg["e_l_pc_shift"],
            alpha_pc=cfg["alpha_pc"],
        )
        nsig_crbl = np.array([0.0, 0.0, 0.0, 0.0, 0.5 * (1.2 ** 2)])[:, None, None]
        crbl_sn = Subnetwork(
            name="crbl_ctx",
            model=crbl_model,
            scheme=_make_scheme(dt, nsig_crbl, seed=seed + 202),
            nnodes=n_ch,
            monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.arange(4))],
        )
        w_pf = np.zeros((n_ch, n_ch), dtype=np.float64)
        for h in (0, 1):
            for j in range(k_channels):
                w_pf[h * k_channels + j, h * k_channels + ((j + 1) % k_channels)] = 0.5
        crbl_sn.projections = [
            intra(crbl_sn, "GrC", 1, weights=w_pf, lengths=np.full((n_ch, n_ch), 3.0), cv=3.0, coupling=Linear(a=0.008))
        ]
        nsig_cn = np.array([0.012, 0.0, 0.0, 0.0])[:, None, None]
        cn_sn = Subnetwork(
            name="cereb_nuclei",
            model=CerebellarNucleiChannelExpr(I_base=np.array([cfg["cn_i_base"]])),
            scheme=_make_scheme(dt, nsig_cn, seed=seed + 303),
            nnodes=n_ch,
            monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0, 1, 2, 3]))],
        )
        w_lat = np.zeros((n_ch, n_ch), dtype=np.float64)
        for h in (0, 1):
            w_lat[h * k_channels : (h + 1) * k_channels, h * k_channels : (h + 1) * k_channels] = 0.01
            np.fill_diagonal(w_lat, 0.0)
        cn_sn.projections = [
            intra(cn_sn, "r_cn", 2, weights=w_lat, lengths=np.full((n_ch, n_ch), 3.0), cv=3.0, coupling=Linear(a=0.0005))
        ]

        w_mf_crbl, w_mf_cn = _build_mf_to_crbl_weights(part, n_ctx, n_ch)
        w_pc_cn = _build_pc_to_cn_weights(n_ch)
        w_cn_thal = _build_cn_to_thal_weights(part, n_thal, n_ch)
        l_mf = np.full((n_ch, n_ctx), 10.5, dtype=np.float64)
        l_pc = np.full((n_ch, n_ch), 6.0, dtype=np.float64)
        l_cn_th = np.full((n_thal, n_ch), 9.0, dtype=np.float64)
        projs.extend([
            inter(ctx_sn, crbl_sn, "rE", 0, weights=w_mf_crbl, lengths=l_mf, cv=3.0, coupling=Linear(a=0.035)),
            inter(ctx_sn, cn_sn, "rE", 0, weights=w_mf_cn, lengths=l_mf, cv=3.0, coupling=Linear(a=cfg["w_mf_cn"])),
            inter(crbl_sn, cn_sn, 3, 1, weights=w_pc_cn, lengths=l_pc, cv=3.0, coupling=Linear(a=-cfg["w_pc_cn"])),
            # Convert r_cn from Hz to kHz (1e-3) to match SensorimotorThalamicWCExpr synaptic units.
            inter(cn_sn, thal_sn, "r_cn", 3, weights=w_cn_thal, lengths=l_cn_th, cv=3.0, coupling=Linear(a=1e-3)),
        ])
        subnets.extend([crbl_sn, cn_sn])

    ns = NetworkSet(subnets=subnets, projections=projs).configure()
    ics = _initial_states_for_mosaic(n_ctx, n_thal, n_ch, use_cereb=use_cereb)
    return ns, ics, part


# ---------------------------------------------------------------------------
# 3. Spectral, Synchrony, PLV & Transfer-Entropy Analyses (analysis_utils.py)
# ---------------------------------------------------------------------------


def _band_mean(freqs: np.ndarray, vals: np.ndarray, band: Tuple[float, float]) -> float:
    mask = (freqs >= band[0]) & (freqs <= band[1])
    return float(np.mean(vals[mask])) if np.any(mask) else 0.0


def _compute_psd_and_bands(sig: np.ndarray, fs: float = 1000.0, nperseg: int = 1024) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    f, p = compute_welch_psd(sig - sig.mean(), fs=fs, nperseg=min(nperseg, len(sig)))
    total_mask = (f >= 1.0) & (f <= 47.0)
    total = float(np.sum(p[total_mask])) + 1e-18
    bands = {name.lower(): float(np.sum(p[(f >= lo) & (f <= hi)]) / total) for name, (lo, hi) in BAND_DEF_PSD}
    return f, p, bands


def _compute_coherence_curve(x: np.ndarray, y: np.ndarray, fs: float = 1000.0, nperseg: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    f, cxy = signal.coherence(x - x.mean(), y - y.mean(), fs=fs, nperseg=min(nperseg, len(x)))
    return f, np.clip(cxy, 0.0, 1.0)


def _compute_cn_synchrony(cn_rates: np.ndarray) -> Tuple[float, float]:
    """Variance-based Synchronization Index (SI) & mean pairwise Pearson corr across K CN channels."""
    # cn_rates: shape (T, K)
    pop_mean = np.mean(cn_rates, axis=1)
    var_indiv = np.var(cn_rates, axis=0)
    si = float(np.var(pop_mean) / (np.mean(var_indiv) + 1e-12))
    corr_mat = np.corrcoef(cn_rates.T)
    idx = np.triu_indices(cn_rates.shape[1], k=1)
    mean_r = float(np.nanmean(corr_mat[idx]))
    return si, mean_r


def _compute_plv_band(x: np.ndarray, y: np.ndarray, fs: float = 1000.0, band: Tuple[float, float] = GAMMA_POPA_BAND) -> float:
    pair = np.column_stack([x, y])
    return float(compute_plv(pair, fs=fs, band=band, order=4)[0, 1])


def _quantile_digitize(arr: np.ndarray, n_bins: int = 4) -> np.ndarray:
    edges = np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
    return np.digitize(arr, edges)


def _plugin_te(src: np.ndarray, tgt: np.ndarray, lag: int = 5, n_bins: int = 4) -> float:
    """Plug-in histogram Transfer Entropy TE(src -> tgt) in bits (analysis_utils.py)."""
    xs = _quantile_digitize(src[:-lag], n_bins)
    yt = _quantile_digitize(tgt[lag:], n_bins)
    yp = _quantile_digitize(tgt[:-lag], n_bins)
    n = len(yt)
    p_3 = np.zeros((n_bins, n_bins, n_bins), dtype=np.float64)
    np.add.at(p_3, (yt, yp, xs), 1.0 / n)
    p_yt_yp = p_3.sum(axis=2, keepdims=True)
    p_yp_xs = p_3.sum(axis=0, keepdims=True)
    p_yp = p_3.sum(axis=(0, 2), keepdims=True)
    mask = p_3 > 0.0
    num = p_3[mask] * p_yp.repeat(n_bins, axis=0).repeat(n_bins, axis=2)[mask]
    den = p_yt_yp.repeat(n_bins, axis=2)[mask] * p_yp_xs.repeat(n_bins, axis=0)[mask]
    return float(np.sum(p_3[mask] * np.log2(num / (den + 1e-18))))


def _compute_te_with_null(src: np.ndarray, tgt: np.ndarray, lag: int = 6, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    te_real = _plugin_te(src, tgt, lag=lag, n_bins=4)
    te_null = _plugin_te(rng.permutation(src), tgt, lag=lag, n_bins=4)
    return te_real, te_null


def _extract_task_signals(
    sn_map: Dict[str, Subnetwork],
    part: Dict[str, object],
    discard: int,
    hemi: int = 0,
) -> Dict[str, np.ndarray]:
    """Pull 9 task-pathway LFP/rate signals for one hemisphere."""
    ctx_e = np.asarray(sn_map["cortex_subctx"].monitors[0].samples)[discard:, 0, :, 0]
    thal_s = np.asarray(sn_map["thalamus"].monitors[0].samples)[discard:, 0, :, 0]
    c_h = 1 - hemi
    if "cereb_nuclei" in sn_map:
        cn_r = np.asarray(sn_map["cereb_nuclei"].monitors[0].samples)[discard:, 3, :, 0]
        k = cn_r.shape[1] // 2
        cn_sig = cn_r[:, c_h * k : (c_h + 1) * k].mean(axis=1)
    else:
        cn_sig = np.zeros(ctx_e.shape[0], dtype=np.float64)
    return {
        "S1brl": ctx_e[:, part["s1"][hemi]],
        "M1": ctx_e[:, part["m1"][hemi]],
        "S1-Thal": thal_s[:, part["s1thal"][hemi]],
        "M1-Thal": thal_s[:, part["m1thal"][hemi]],
        "Facial": ctx_e[:, part["facial"][hemi]],
        "Whiskers": ctx_e[:, part["whiskers"][hemi]],
        # Ipsilateral (hemi) Trigeminal/Medulla are wired to Whiskers[hemi] and contralateral cCN (CN[c_h]).
        # Note: S1-Thal[hemi] itself receives contralateral Trigeminal/Medulla[c_h] via w_trig.
        "Trigeminal": ctx_e[:, part["trigeminal"][hemi]],
        "Medulla": ctx_e[:, part["medulla"][hemi]],
        "cCN": cn_sig,
    }


def _compute_pathway_coh_mats(sigs: Dict[str, np.ndarray], fs: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    n = len(TASK_NODE_LABELS)
    m_theta = np.eye(n, dtype=np.float64)
    m_gamma = np.eye(n, dtype=np.float64)
    for i in range(n):
        xi = sigs[TASK_NODE_LABELS[i]]
        for j in range(i + 1, n):
            yj = sigs[TASK_NODE_LABELS[j]]
            if np.std(xi) < 1e-9 or np.std(yj) < 1e-9:
                continue
            f, c = _compute_coherence_curve(xi, yj, fs=fs, nperseg=512)
            vt = _band_mean(f, c, THETA_BAND)
            vg = _band_mean(f, c, GAMMA_POPA_BAND)
            m_theta[i, j] = m_theta[j, i] = vt
            m_gamma[i, j] = m_gamma[j, i] = vg
    return m_theta, m_gamma


def _analyze_mf_to_cn(
    sn_map: Dict[str, Subnetwork],
    part: Dict[str, object],
    discard: int,
    seed: int,
    keep_traces: bool,
) -> Dict[str, object]:
    """Compute MF→CN CSD, PLV, and TE using the physically wired presynaptic drive.

    In ``_build_mf_to_crbl_weights``, Left CN (``h = 1``, ``cn_all[:, k:]``) receives
    contralateral Right (``c_h = 0``) Trigeminal (0.40), Medulla (0.40), and
    PonsMotor (0.20) inputs.
    """
    ctx_e = np.asarray(sn_map["cortex_subctx"].monitors[0].samples)[discard:, 0, :, 0]
    cn_all = np.asarray(sn_map["cereb_nuclei"].monitors[0].samples)[discard:, 3, :, 0]
    crbl_all = np.asarray(sn_map["crbl_ctx"].monitors[0].samples)[discard:, :, :, 0] * 1000.0
    k = cn_all.shape[1] // 2
    cn_l = cn_all[:, k:]  # Left CN (contralateral to Right M1/S1, hemi=0)
    # Match exact presynaptic weights of _build_mf_to_crbl_weights for Left CN (src hemi = 0).
    mf_drive = (
        0.40 * ctx_e[:, part["trigeminal"][0]]
        + 0.40 * ctx_e[:, part["medulla"][0]]
        + 0.20 * ctx_e[:, part["ponsmotor"][0]]
    )
    si, pair_r = _compute_cn_synchrony(cn_l)
    f_csd, pxy = signal.csd(mf_drive - mf_drive.mean(), cn_l.mean(axis=1) - cn_l.mean(), fs=1000.0, nperseg=1024)
    csd_abs = np.abs(pxy)
    plv = float(np.mean([_compute_plv_band(mf_drive, cn_l[:, j], fs=1000.0, band=GAMMA_POPA_BAND) for j in range(k)]))
    te_vals = [_compute_te_with_null(mf_drive, cn_l[:, j], lag=6, seed=seed * 17 + j) for j in range(k)]
    te_mean = float(np.mean([v[0] for v in te_vals]))
    te_null = float(np.mean([v[1] for v in te_vals]))
    # Ad-hoc demo metric: scale excess TE by channel decorrelation (1 - mean_r).
    te_eff = max(0.0, te_mean - te_null) * max(0.0, 1.0 - max(0.0, pair_r))
    out: Dict[str, object] = {
        "cn_rate_hz": float(np.mean(cn_all)),
        "pc_rate_hz": float(np.mean(crbl_all[:, 3, :])),
        "grc_rate_hz": float(np.mean(crbl_all[:, 0, :])),
        "goc_rate_hz": float(np.mean(crbl_all[:, 1, :])),
        "cn_si": si,
        "cn_corr": pair_r,
        "f_csd": f_csd,
        "csd_abs": csd_abs,
        "csd_gamma": _band_mean(f_csd, csd_abs, GAMMA_POPA_BAND),
        "plv_gamma": plv,
        "te_bits": te_mean,
        "te_null_bits": te_null,
        "te_eff_bits": te_eff,
    }
    if keep_traces:
        out["cn_trace"] = cn_l[:350, :].copy()
    return out


def _analyze_single_trial(
    ns: NetworkSet,
    part: Dict[str, object],
    discard: int,
    seed: int,
    keep_traces: bool = False,
) -> Dict[str, object]:
    sn_map = {sn.name: sn for sn in ns.subnets}
    sigs = _extract_task_signals(sn_map, part, discard=discard, hemi=0)
    f_coh, c_m1s1 = _compute_coherence_curve(sigs["M1"], sigs["S1brl"], fs=1000.0, nperseg=512)
    f_m1, p_m1, bands_m1 = _compute_psd_and_bands(sigs["M1"])
    f_s1, p_s1, bands_s1 = _compute_psd_and_bands(sigs["S1brl"])
    m_theta, m_gamma = _compute_pathway_coh_mats(sigs)

    out: Dict[str, object] = {
        "f_coh": f_coh,
        "c_m1s1": c_m1s1,
        "coh_theta": _band_mean(f_coh, c_m1s1, THETA_BAND),
        "coh_beta": _band_mean(f_coh, c_m1s1, BETA_BAND),
        "coh_gamma": _band_mean(f_coh, c_m1s1, GAMMA_BAND),
        "coh_gamma_popa": _band_mean(f_coh, c_m1s1, GAMMA_POPA_BAND),
        "f_psd": f_m1,
        "psd_m1": p_m1,
        "psd_s1": p_s1,
        "bands_m1": bands_m1,
        "bands_s1": bands_s1,
        "mat_theta": m_theta,
        "mat_gamma": m_gamma,
    }
    if "cereb_nuclei" in sn_map:
        out.update(_analyze_mf_to_cn(sn_map, part, discard, seed, keep_traces))
    return out


def _aggregate_condition(trials: List[Dict[str, object]]) -> Dict[str, object]:
    agg: Dict[str, object] = {
        "n_trials": len(trials),
        "f_coh": trials[0]["f_coh"],
        "f_psd": trials[0]["f_psd"],
        "c_m1s1_mean": np.mean([t["c_m1s1"] for t in trials], axis=0),
        "c_m1s1_std": np.std([t["c_m1s1"] for t in trials], axis=0),
        "psd_m1_mean": np.mean([t["psd_m1"] for t in trials], axis=0),
        "psd_s1_mean": np.mean([t["psd_s1"] for t in trials], axis=0),
        "mat_theta": np.mean([t["mat_theta"] for t in trials], axis=0),
        "mat_gamma": np.mean([t["mat_gamma"] for t in trials], axis=0),
        "trials": trials,
    }
    for key in ("coh_theta", "coh_beta", "coh_gamma", "coh_gamma_popa"):
        vals = [float(t[key]) for t in trials]
        agg[f"{key}_mean"] = float(np.mean(vals))
        agg[f"{key}_std"] = float(np.std(vals))
    for reg in ("m1", "s1"):
        agg[f"bands_{reg}"] = {
            b: float(np.mean([t[f"bands_{reg}"][b] for t in trials]))
            for b in ("delta", "theta", "beta", "gamma")
        }
    if "cn_rate_hz" in trials[0]:
        agg["f_csd"] = trials[0]["f_csd"]
        agg["csd_abs_mean"] = np.mean([t["csd_abs"] for t in trials], axis=0)
        for key in ("cn_rate_hz", "pc_rate_hz", "grc_rate_hz", "goc_rate_hz",
                    "cn_si", "cn_corr", "csd_gamma", "plv_gamma",
                    "te_bits", "te_null_bits", "te_eff_bits"):
            vals = [float(t[key]) for t in trials]
            agg[f"{key}_mean"] = float(np.mean(vals))
            agg[f"{key}_std"] = float(np.std(vals))
        agg["cn_trace"] = trials[0]["cn_trace"]
    return agg


def _calibrate_cn_ibase(
    dataset: Dict[str, object],
    condition: str,
    target_hz: float,
    sim_ms: float = 1500.0,
    discard: int = 500,
    max_steps: int = 8,
) -> float:
    """8-step bisection calibration of ``I_base`` to match Control CN Hz."""
    base_cfg = _condition_cfg(condition)
    lo, hi = -2.5, 4.5
    best_i, best_err = base_cfg["cn_i_base"], 1e9
    for _ in range(max_steps):
        mid = 0.5 * (lo + hi)
        ns, ics, _ = build_cerebellar_engine_mosaic(
            dataset, condition=condition, cfg_override={"cn_i_base": mid}, seed=99
        )
        sim = Simulator(nets=ns, backend="cpp", simulation_length=sim_ms)
        sim.run(initial_conditions=ics)
        sn_cn = {s.name: s for s in ns.subnets}["cereb_nuclei"]
        hz = float(np.mean(np.asarray(sn_cn.monitors[0].samples)[discard:, 3, :, 0]))
        err = abs(hz - target_hz)
        if err < best_err:
            best_i, best_err = mid, err
        if hz < target_hz:
            lo = mid
        else:
            hi = mid
        if err < 0.8:
            break
    return float(best_i)


def calibrate_lesion_ibases(
    dataset: Dict[str, object],
    target_hz: float,
    sim_ms: float = 1500.0,
    discard: int = 500,
    max_steps: int = 8,
) -> Dict[str, float]:
    """Calibrate ``I_base`` for all five rate-normalized microcircuit lesions."""
    out: Dict[str, float] = {"Control": _condition_cfg("Control")["cn_i_base"]}
    for cond in ("PCtoCN", "MOStoCN", "MLItoPC", "GLOtoGRC", "GLOtoGOL"):
        out[cond] = _calibrate_cn_ibase(
            dataset, cond, target_hz=target_hz, sim_ms=sim_ms, discard=discard, max_steps=max_steps
        )
    return out


def run_cerebellar_engine_study(
    dataset: Dict[str, object] | None = None,
    n_seeds: int = 3,
    sim_ms: float = 8192.0,
    discard_ms: float = 1024.0,
    calibrate_rates: bool = True,
    calibrated_ibase: Dict[str, float] | None = None,
) -> Dict[str, object]:
    """Run all 8 conditions of Geminiani et al. (2026) with rate-normalized CN lesions."""
    if dataset is None:
        dataset = load_geminiani2026_dataset()
    discard = int(round(discard_ms))
    parity = verify_exprvm_parity()
    cond_results: Dict[str, Dict[str, object]] = {}
    ib_map: Dict[str, float] = dict(calibrated_ibase) if calibrated_ibase is not None else {}
    target_hz = 58.0

    for cond in CONDITIONS_ORDER:
        override = None
        if cond in ("PCtoCN", "MOStoCN", "MLItoPC", "GLOtoGRC", "GLOtoGOL"):
            if cond in ib_map:
                override = {"cn_i_base": ib_map[cond]}
            elif calibrate_rates:
                ib = _calibrate_cn_ibase(dataset, cond, target_hz=target_hz)
                ib_map[cond] = ib
                override = {"cn_i_base": ib}
        trials: List[Dict[str, object]] = []
        for s in range(n_seeds):
            ns, ics, part = build_cerebellar_engine_mosaic(
                dataset, condition=cond, seed=10 * s + 1, cfg_override=override
            )
            sim = Simulator(nets=ns, backend="cpp", simulation_length=sim_ms)
            sim.run(initial_conditions=ics)
            trials.append(_analyze_single_trial(ns, part, discard=discard, seed=s, keep_traces=(s == 0)))
        cond_results[cond] = _aggregate_condition(trials)
        if cond == "Control":
            target_hz = cond_results[cond]["cn_rate_hz_mean"]
            ib_map.setdefault("Control", _condition_cfg("Control")["cn_i_base"])

    return {
        "dataset": dataset,
        "popa2013": dataset["popa2013"],
        "conditions": cond_results,
        "calibrated_ibase": ib_map,
        "parity": parity,
        "sim_ms": float(sim_ms),
        "discard_ms": float(discard_ms),
        "n_seeds": int(n_seeds),
        "target_cn_hz": float(target_hz),
    }


# ---------------------------------------------------------------------------
# 4. Publication-Grade Multi-Panel Figures
# ---------------------------------------------------------------------------


def _draw_circuit_diagram(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 6.4)
    ax.axis("off")
    boxes = [
        (0.3, 4.7, 1.9, 1.0, "M1 Cortex\n(Motor)", "#dcebf7", "#1f77b4"),
        (3.4, 4.7, 1.9, 1.0, "S1brl Cortex\n(Sensory)", "#dcebf7", "#1f77b4"),
        (0.3, 2.7, 1.9, 0.9, "M1-Thal\n(Relay/Ret)", "#e8e8f5", "#4c566a"),
        (3.4, 2.7, 1.9, 0.9, "S1-Thal\n(Relay/Ret)", "#e8e8f5", "#4c566a"),
        (0.3, 0.7, 1.9, 0.9, "Facial &\nWhiskers (7.5 Hz)", "#f9ebda", "#d97706"),
        (3.4, 0.7, 1.9, 0.9, "Trigeminal &\nMedulla (MF)", "#f9ebda", "#d97706"),
        (6.4, 4.1, 3.2, 1.6, "CerebellarMF (K=8 x 2)\nGrC - GoC - MLI - PC\n(Lorenzi 2025 extended)", "#fff5d6", "#b8860b"),
        (6.4, 1.1, 3.2, 1.6, "Cerebellar Nuclei (CN)\nK=8 Parallel Channels\n(ExprVm Fast AMPA/GABA)", "#fde8e8", "#b22222"),
    ]
    for x, y, w, h, txt, fc, ec in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                               facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold")

    arrows = [
        ((2.2, 5.2), (3.4, 5.2), "#333333", "M1↔S1", (2.8, 5.48), "<->"),
        ((1.25, 3.6), (1.25, 4.7), "#1f77b4", "", (0, 0), "-|>"),
        ((4.35, 3.6), (4.35, 4.7), "#1f77b4", "", (0, 0), "-|>"),
        ((1.25, 1.6), (3.4, 1.15), "#d97706", "", (0, 0), "-|>"),
        ((4.35, 1.6), (4.35, 2.7), "#d97706", "Sens", (4.72, 2.15), "-|>"),
        ((5.3, 1.25), (6.4, 1.75), "#9467bd", "MOStoCN", (5.88, 0.90), "-|>"),
        ((5.3, 1.45), (6.4, 4.55), "#17becf", "GLO→GrC/GoC", (6.05, 3.85), "-|>"),
        ((8.0, 4.1), (8.0, 2.7), "#ff7f0e", "PC ⊣ CN\n(PCtoCN)", (8.92, 3.4), "-["),
        ((6.4, 2.1), (2.2, 3.0), "#d62728", "CerebOFF", (3.18, 2.38), "-|>"),
        ((6.4, 2.2), (5.3, 3.05), "#d62728", "", (0, 0), "-|>"),
    ]
    for p0, p1, col, lbl, lp, style in arrows:
        arr = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=11, linewidth=1.6, color=col)
        ax.add_patch(arr)
        if lbl:
            ax.text(
                lp[0], lp[1], lbl, fontsize=6.9, color=col, ha="center", va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            )
    ax.set_title("A. Multiscale Sensorimotor Loop & Microcircuit Lesions", fontsize=10.5, fontweight="bold", pad=6)


def _plot_psd_compare(ax: plt.Axes, emp: np.ndarray, f_sim: np.ndarray, p_sim: np.ndarray, label: str, title: str) -> None:
    m_emp = (emp[:, 0] >= 2.0) & (emp[:, 0] <= 47.0)
    m_sim = (f_sim >= 2.0) & (f_sim <= 47.0)
    order = np.argsort(emp[m_emp, 0])
    fe, pe = emp[m_emp, 0][order], emp[m_emp, 1][order] / np.max(emp[m_emp, 1])
    fs, ps = f_sim[m_sim], p_sim[m_sim] / (np.max(p_sim[m_sim]) + 1e-18)
    ax.semilogy(fe, pe, "k-", lw=2.0, alpha=0.85, label="Popa 2013 (emp.)")
    ax.semilogy(fs, ps, color=COND_COLORS["Control"], lw=1.9, label=label)
    ax.axvspan(6.0, 12.0, color="#ffe082", alpha=0.22, label="Theta (6-12 Hz)")
    ax.axvspan(25.0, 47.0, color="#bbdefb", alpha=0.22, label="Gamma (25-47 Hz)")
    ax.set_xlim(2.0, 47.0)
    ax.set_ylim(5e-3, 1.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized PSD (a.u.)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(alpha=0.25)


def plot_fig1_architecture_and_psd(results: Dict[str, object]) -> plt.Figure:
    """Fig. 1: Sensorimotor Cerebellar Engine architecture vs. empirical Popa 2013 PSDs."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    _draw_circuit_diagram(axes[0, 0])

    popa = results["popa2013"]
    ctrl = results["conditions"]["Control"]
    coff = results["conditions"]["CerebOFF"]
    _plot_psd_compare(axes[0, 1], popa["psd_m1"], ctrl["f_psd"], ctrl["psd_m1_mean"],
                      "TVB cMF-Engine (sim.)", "B. M1 LFP Power Spectrum")
    _plot_psd_compare(axes[1, 0], popa["psd_s1"], ctrl["f_psd"], ctrl["psd_s1_mean"],
                      "TVB cMF-Engine (sim.)", "C. S1 Barrel Cortex Power Spectrum")

    ax = axes[1, 1]
    band_keys = ("delta", "theta", "beta", "gamma")
    x = np.arange(len(band_keys))
    w = 0.20
    emp_c = [popa["psd_bands"]["control"][k] for k in band_keys]
    emp_m = [popa["psd_bands"]["muscimol"][k] for k in band_keys]
    emp_cs = [popa["psd_bands"]["control"][f"{k}_std"] for k in band_keys]
    emp_ms = [popa["psd_bands"]["muscimol"][f"{k}_std"] for k in band_keys]
    sim_c = [ctrl["bands_m1"][k] for k in band_keys]
    sim_m = [coff["bands_m1"][k] for k in band_keys]
    sim_cs = [float(np.std([t["bands_m1"][k] for t in ctrl["trials"]])) for k in band_keys]
    sim_ms = [float(np.std([t["bands_m1"][k] for t in coff["trials"]])) for k in band_keys]

    ax.bar(x - 1.5 * w, emp_c, w, yerr=emp_cs, capsize=2, color="#333333", alpha=0.85, label="Emp. Control")
    ax.bar(x - 0.5 * w, emp_m, w, yerr=emp_ms, capsize=2, color="#999999", alpha=0.85, label="Emp. Muscimol")
    ax.bar(x + 0.5 * w, sim_c, w, yerr=sim_cs, capsize=2, color=COND_COLORS["Control"], label="Sim. Control")
    ax.bar(x + 1.5 * w, sim_m, w, yerr=sim_ms, capsize=2, color=COND_COLORS["CerebOFF"], label="Sim. CerebOFF")
    y_top = max(
        max(e + s for e, s in zip(emp_c, emp_cs)),
        max(e + s for e, s in zip(emp_m, emp_ms)),
        max(e + s for e, s in zip(sim_c, sim_cs)),
        max(e + s for e, s in zip(sim_m, sim_ms)),
    )
    ax.set_ylim(0.0, y_top * 1.28)
    ax.set_xticks(x)
    ax.set_xticklabels(["Delta\n(1-4)", "Theta\n(5-12)", "Beta\n(13-24)", "Gamma\n(25-47)"])
    ax.set_ylabel("Relative Band Power")
    ax.set_title("D. Normalized M1 Band Powers (Control vs. Inactivation)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Geminiani et al. (2026) — Pure-TVB Extension of Lorenzi et al. (2025): Architecture & Empirical PSDs",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _plot_split_coh_matrix(ax: plt.Axes, m_ctrl: np.ndarray, m_off: np.ndarray, title: str, vmax: float) -> None:
    n = len(TASK_NODE_LABELS)
    combo = np.triu(m_ctrl, k=1) + np.tril(m_off, k=-1) + np.eye(n)
    im = ax.imshow(combo, vmin=0.0, vmax=vmax, cmap="magma")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(TASK_NODE_LABELS, rotation=40, ha="right", fontsize=7.6)
    ax.set_yticklabels(TASK_NODE_LABELS, fontsize=7.6)
    ax.text(n - 1.3, 0.7, "Control", color="white", fontsize=8, fontweight="bold", ha="right")
    ax.text(0.2, n - 0.8, "CerebOFF", color="white", fontsize=8, fontweight="bold", ha="left")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Coherence")


def plot_fig2_cortical_coherence_popa2013(results: Dict[str, object]) -> plt.Figure:
    """Fig. 2: M1-S1 coherence vs. empirical Popa 2013 (Control vs. Muscimol / CerebOFF)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    popa = results["popa2013"]
    conds = results["conditions"]
    fe = popa["freqs_coh"]

    ax = axes[0, 0]
    ax.plot(fe, popa["coh_control"], "k-", lw=2.0, label="Popa 2013 Control")
    ax.plot(fe, popa["coh_muscimol"], "k--", lw=1.8, alpha=0.8, label="Popa 2013 Muscimol")
    for name, ls, lw, zo, lbl in (
        ("Control", "-", 2.0, 4, "Sim. Control"),
        ("CerebOFF", "-", 1.9, 3, "Sim. CerebOFF"),
        ("TVB-only", ":", 2.5, 5, "Sim. TVB-only (no CN→Thal ≡ CerebOFF)"),
    ):
        c = conds[name]
        f = c["f_coh"]
        m = (f >= 5.0) & (f <= 47.0)
        mu, sd = c["c_m1s1_mean"][m], c["c_m1s1_std"][m]
        col = "#111111" if name == "TVB-only" else COND_COLORS[name]
        ax.plot(f[m], mu, ls=ls, lw=lw, color=col, zorder=zo, label=lbl)
        ax.fill_between(f[m], np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col, alpha=0.12)
    ax.axvspan(6.0, 12.0, color="#ffe082", alpha=0.18)
    ax.axvspan(25.0, 47.0, color="#bbdefb", alpha=0.18)
    ax.set_xlim(5.0, 47.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("M1-S1 Coherence")
    ax.set_title("A. M1-S1 Spectral Coherence (Control vs. Inactivation)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.3, ncol=2, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    labels = ["Theta\n(6-12 Hz)", "Gamma\n(25-47 Hz)"]
    emp_diff = [
        _band_mean(fe, popa["coh_control"] - popa["coh_muscimol"], THETA_BAND),
        _band_mean(fe, popa["coh_control"] - popa["coh_muscimol"], GAMMA_POPA_BAND),
    ]
    sim_diff = [
        conds["Control"]["coh_theta_mean"] - conds["CerebOFF"]["coh_theta_mean"],
        conds["Control"]["coh_gamma_popa_mean"] - conds["CerebOFF"]["coh_gamma_popa_mean"],
    ]
    tvb_diff = [
        conds["TVB-only"]["coh_theta_mean"] - conds["CerebOFF"]["coh_theta_mean"],
        conds["TVB-only"]["coh_gamma_popa_mean"] - conds["CerebOFF"]["coh_gamma_popa_mean"],
    ]
    x = np.arange(2)
    w = 0.25
    ax.bar(x - w, emp_diff, w, color="#333333", label="Popa 2013 (Ctrl - Musc)")
    ax.bar(x, sim_diff, w, color=COND_COLORS["Control"], label="cMF-Engine (Ctrl - OFF)")
    ax.bar(x + w, tvb_diff, w, color=COND_COLORS["TVB-only"], label="TVB-only − OFF (=0 by construction)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    y_top = max(max(emp_diff), max(sim_diff), 0.05)
    ax.set_ylim(0.0, y_top * 1.48)
    ax.set_ylabel("Coherence Gain (ON - OFF)")
    ax.set_title("B. Cerebellar Contribution to M1-S1 Coherence", fontsize=10.5, fontweight="bold")
    ax.text(
        0.98, 0.96,
        f"Gain vs Popa 2013:\nθ: {sim_diff[0]:.4f} vs {emp_diff[0]:.3f}\nγ: {sim_diff[1]:.4f} vs {emp_diff[1]:.3f}\n(r_cn Hz→kHz; w_cn_thal=15.0 unsat.)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )
    ax.legend(fontsize=7.1, loc="upper left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    _plot_split_coh_matrix(axes[1, 0], conds["Control"]["mat_theta"], conds["CerebOFF"]["mat_theta"],
                           "C. Theta (6-12 Hz) Pathway Coherence", vmax=1.0)
    _plot_split_coh_matrix(axes[1, 1], conds["Control"]["mat_gamma"], conds["CerebOFF"]["mat_gamma"],
                           "D. Gamma (25-47 Hz) Pathway Coherence", vmax=1.0)

    fig.suptitle("Geminiani et al. (2026) — Cerebellar Control of Cortical M1-S1 Coherence vs. Popa et al. (2013)",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_fig3_pc_decorrelation_and_efficiency(results: Dict[str, object]) -> plt.Figure:
    """Fig. 3: Purkinje inhibition decorrelates CN channels & boosts coding efficiency."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    conds = results["conditions"]
    x = np.arange(len(LESION_ORDER))
    cols = [COND_COLORS[c] for c in LESION_ORDER]

    # A. Rate normalization check
    ax = axes[0, 0]
    cn_mu = [conds[c]["cn_rate_hz_mean"] for c in LESION_ORDER]
    cn_sd = [conds[c]["cn_rate_hz_std"] for c in LESION_ORDER]
    pc_mu = [conds[c]["pc_rate_hz_mean"] for c in LESION_ORDER]
    pc_sd = [conds[c]["pc_rate_hz_std"] for c in LESION_ORDER]
    w = 0.36
    ax.bar(x - w / 2, cn_mu, w, yerr=cn_sd, capsize=2, color=cols, edgecolor="k", lw=0.6, label="CN mean rate")
    ax.bar(x + w / 2, pc_mu, w, yerr=pc_sd, capsize=2, color="#bdbdbd", edgecolor="k", lw=0.6, alpha=0.8, label="PC mean rate")
    ax.axhline(cn_mu[0], color=COND_COLORS["Control"], ls="--", lw=1.2, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(LESION_ORDER, rotation=22, ha="right", fontsize=8.4)
    ax.set_ylabel("Firing Rate (Hz)")
    ax.set_ylim(0.0, max(max(cn_mu), max(pc_mu)) * 1.25)
    ax.set_title("A. Rate-Normalized Microcircuit Lesions", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.25)

    # B. Parallel CN channel traces (Control vs PCtoCN) — non-negative offsets
    ax = axes[0, 1]
    t_ms = np.arange(conds["Control"]["cn_trace"].shape[0])
    tr_ctrl = conds["Control"]["cn_trace"]
    tr_pc = conds["PCtoCN"]["cn_trace"]
    pc_shift = max(0.0, -float(tr_pc.min()) + 5.0)
    ctrl_shift = max(105.0, float((tr_pc + pc_shift).max()) - float(tr_ctrl.min()) + 28.0)
    for j in range(tr_ctrl.shape[1]):
        ax.plot(t_ms, tr_ctrl[:, j] + ctrl_shift, color=COND_COLORS["Control"], lw=0.9, alpha=0.65)
        ax.plot(t_ms, tr_pc[:, j] + pc_shift, color=COND_COLORS["PCtoCN"], lw=0.9, alpha=0.65)
    y_top_b = float((tr_ctrl + ctrl_shift).max())
    y_gap = 0.5 * (float((tr_pc + pc_shift).max()) + float((tr_ctrl + ctrl_shift).min()))
    ax.text(
        8, y_top_b + 10.0, f"Control (K=8 CN channels, +{ctrl_shift:.0f} Hz offset)",
        color=COND_COLORS["Control"], fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
    )
    ax.text(
        8, y_gap, f"PCtoCN lesion (+{pc_shift:.0f} Hz offset)",
        color=COND_COLORS["PCtoCN"], fontsize=8.0, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.90),
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Channel Rate (Hz, offset)")
    ax.set_title(f"B. Parallel CN Channel Activity (0–{len(t_ms)} ms Window)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, len(t_ms))
    ax.set_ylim(0.0, y_top_b + 30.0)
    ax.grid(alpha=0.2)

    # C. CN Internal Synchronization Index (SI) & pairwise correlation
    ax = axes[1, 0]
    si_mu = [conds[c]["cn_si_mean"] for c in LESION_ORDER]
    si_sd = [conds[c]["cn_si_std"] for c in LESION_ORDER]
    cr_mu = [conds[c]["cn_corr_mean"] for c in LESION_ORDER]
    cr_sd = [conds[c]["cn_corr_std"] for c in LESION_ORDER]
    ax.bar(x - 0.18, si_mu, 0.34, yerr=si_sd, capsize=2, color=cols, edgecolor="k", lw=0.6, label="Sync. Index (SI)")
    ax.bar(x + 0.18, cr_mu, 0.34, yerr=cr_sd, capsize=2, color="#333333", alpha=0.65, edgecolor="k", lw=0.6, label="Pairwise r")
    ax.set_xticks(x)
    ax.set_xticklabels(LESION_ORDER, rotation=22, ha="right", fontsize=8.4)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Synchrony / Correlation")
    ax.set_title("C. PC ⊣ CN Inhibition Reduces CN Synchrony", fontsize=10.5, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(facecolor="#888888", edgecolor="k", lw=0.6, label="Sync. Index (SI, by cond.)"),
        mpatches.Patch(facecolor="#333333", alpha=0.65, edgecolor="k", lw=0.6, label="Pairwise r"),
    ], fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # D. Transfer Entropy (MF → CN) & ad-hoc non-redundant metric
    ax = axes[1, 1]
    te_mu = [conds[c]["te_bits_mean"] for c in LESION_ORDER]
    te_sd = [conds[c]["te_bits_std"] for c in LESION_ORDER]
    te_null = [conds[c]["te_null_bits_mean"] for c in LESION_ORDER]
    te_eff = [conds[c]["te_eff_bits_mean"] for c in LESION_ORDER]
    te_eff_sd = [conds[c]["te_eff_bits_std"] for c in LESION_ORDER]
    ax.bar(x - 0.20, te_mu, 0.34, yerr=te_sd, capsize=2, color=cols, edgecolor="k", lw=0.6, label="Raw TE (MF→CN)")
    ax.bar(x + 0.20, te_eff, 0.34, yerr=te_eff_sd, capsize=2, color="#111111", alpha=0.72, edgecolor="k", lw=0.6, label="Ad-hoc TE·(1-r)")
    ax.plot(x - 0.20, te_null, "k^", ms=5.5, label="Shuffle null TE")
    ax.set_xticks(x)
    ax.set_xticklabels(LESION_ORDER, rotation=22, ha="right", fontsize=8.4)
    ax.set_ylabel("Transfer Entropy (bits)")
    ax.set_title("D. Information Transfer & Channel Efficiency", fontsize=10.5, fontweight="bold")
    ax.legend(handles=[
        mpatches.Patch(facecolor="#888888", edgecolor="k", lw=0.6, label="Raw TE (MF→CN, by cond.)"),
        mpatches.Patch(facecolor="#111111", alpha=0.72, edgecolor="k", lw=0.6, label="Ad-hoc TE·(1−r)"),
        plt.Line2D([0], [0], marker="^", color="k", ls="None", ms=5.5, label="Shuffle null TE"),
    ], fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Geminiani et al. (2026) — Main Result 1: Purkinje Inhibition Decorrelates Parallel CN Channels",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def _plot_csd_and_plv(ax_csd: plt.Axes, ax_bar: plt.Axes, conds: Dict[str, Dict[str, object]]) -> None:
    for c in LESION_ORDER:
        f = conds[c]["f_csd"]
        m = (f >= 5.0) & (f <= 60.0)
        ax_csd.loglog(f[m], conds[c]["csd_abs_mean"][m] + 1e-6, lw=1.9, color=COND_COLORS[c], label=c)
    ax_csd.axvspan(GAMMA_POPA_BAND[0], GAMMA_POPA_BAND[1], color="#bbdefb", alpha=0.22)
    ax_csd.set_xlabel("Frequency (Hz)")
    ax_csd.set_ylabel("|P_xy(f)| (MF-CN CSD)")
    ax_csd.set_title("A. Log-Log MOS-CN Cross-Spectral Density", fontsize=10.5, fontweight="bold")
    ax_csd.legend(fontsize=7.5, ncol=2, loc="lower left")
    ax_csd.grid(True, which="both", alpha=0.2)

    x = np.arange(len(LESION_ORDER))
    cols = [COND_COLORS[c] for c in LESION_ORDER]
    csd_g = np.array([conds[c]["csd_gamma_mean"] for c in LESION_ORDER], dtype=np.float64)
    csd_gs = np.array([conds[c]["csd_gamma_std"] for c in LESION_ORDER], dtype=np.float64)
    csd_scale = max(float(csd_g.max()), 1e-12)
    plv_g = [conds[c]["plv_gamma_mean"] for c in LESION_ORDER]
    plv_gs = [conds[c]["plv_gamma_std"] for c in LESION_ORDER]
    ax_bar.bar(x - 0.19, csd_g / csd_scale, 0.36, yerr=csd_gs / csd_scale, capsize=2, color=cols, edgecolor="k", lw=0.6, label="Norm. Gamma CSD")
    ax_bar.bar(x + 0.19, plv_g, 0.36, yerr=plv_gs, capsize=2, color="#444444", alpha=0.72, edgecolor="k", lw=0.6, label="Gamma PLV")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(LESION_ORDER, rotation=22, ha="right", fontsize=8.4)
    ax_bar.set_ylim(0.0, 1.24)
    ax_bar.set_ylabel("Normalized CSD / PLV")
    ax_bar.set_title("B. MOS-CN Gamma (25-47 Hz) Transmission", fontsize=10.5, fontweight="bold")
    ax_bar.legend(handles=[
        mpatches.Patch(facecolor="#888888", edgecolor="k", lw=0.6, label="Norm. Gamma CSD (by cond.)"),
        mpatches.Patch(facecolor="#444444", alpha=0.72, edgecolor="k", lw=0.6, label="Gamma PLV"),
    ], fontsize=7.6, loc="upper center", ncol=2)
    ax_bar.grid(axis="y", alpha=0.25)


def plot_fig4_mos_to_cn_drives_cortical_coherence(results: Dict[str, object]) -> plt.Figure:
    """Fig. 4: Direct MF->CN (MOStoCN) pathway drives gamma transmission & M1-S1 coherence."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    conds = results["conditions"]
    popa = results["popa2013"]
    fe = popa["freqs_coh"]
    _plot_csd_and_plv(axes[0, 0], axes[0, 1], conds)

    ax = axes[1, 0]
    bar_order = ("Control", "PCtoCN", "MOStoCN", "MLItoPC", "GLOtoGRC", "GLOtoGOL", "CerebOFF")
    x = np.arange(len(bar_order))
    gam = [conds[c]["coh_gamma_popa_mean"] for c in bar_order]
    gam_sd = [conds[c]["coh_gamma_popa_std"] for c in bar_order]
    the = [conds[c]["coh_theta_mean"] for c in bar_order]
    the_sd = [conds[c]["coh_theta_std"] for c in bar_order]
    ax.bar(x - 0.19, gam, 0.36, yerr=gam_sd, capsize=2, color=[COND_COLORS[c] for c in bar_order],
           edgecolor="k", lw=0.6, label="Gamma (25-47 Hz)")
    ax.bar(x + 0.19, the, 0.36, yerr=the_sd, capsize=2, color="#666666", alpha=0.68, edgecolor="k", lw=0.6, label="Theta (6-12 Hz)")
    ax.axhline(_band_mean(fe, popa["coh_control"], GAMMA_POPA_BAND), color="k", ls="-", lw=1.1, alpha=0.75, label="Popa Ctrl (Gamma)")
    ax.axhline(_band_mean(fe, popa["coh_muscimol"], GAMMA_POPA_BAND), color="k", ls="--", lw=1.1, alpha=0.75, label="Popa Musc (Gamma)")
    ax.set_xticks(x)
    ax.set_xticklabels(bar_order, rotation=24, ha="right", fontsize=8.0)
    ax.set_ylabel("M1-S1 Coherence")
    y_max_c = max(
        0.095,
        max(g + s for g, s in zip(gam, gam_sd)),
        max(t + s for t, s in zip(the, the_sd)),
        _band_mean(fe, popa["coh_control"], GAMMA_POPA_BAND),
    )
    ax.set_ylim(0.0, y_max_c * 1.24)
    ax.set_title("C. Cortical M1-S1 Coherence Across Microcircuit Lesions", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, ncol=2, loc="upper center")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    xs: List[float] = []
    ys: List[float] = []
    is_mos: List[bool] = []
    for c in LESION_ORDER:
        cx = [float(t["csd_gamma"]) for t in conds[c]["trials"]]
        cy = [float(t["coh_gamma_popa"]) for t in conds[c]["trials"]]
        ax.scatter(cx, cy, s=64, color=COND_COLORS[c], edgecolor="k", lw=0.6, alpha=0.88, label=c)
        xs.extend(cx)
        ys.extend(cy)
        is_mos.extend([c == "MOStoCN"] * len(cx))
    r_val, p_val = stats.pearsonr(xs, ys)
    rho_val, rho_p = stats.spearmanr(xs, ys)
    mask_no_mos = ~np.asarray(is_mos, dtype=bool)
    xs_arr, ys_arr = np.asarray(xs), np.asarray(ys)
    r_nom, p_nom = stats.pearsonr(xs_arr[mask_no_mos], ys_arr[mask_no_mos])
    slope, intercept = np.polyfit(xs, ys, 1)
    xline = np.linspace(min(xs), max(xs), 50)
    ax.plot(xline, slope * xline + intercept, "r--", lw=1.8, alpha=0.85)
    ax.set_xlim(min(xs) - 0.004, max(xs) + 0.004)
    ax.set_ylim(min(ys) - 0.002, max(ys) + 0.002)
    ax.set_xlabel("MOS-CN Gamma CSD (25-47 Hz)")
    ax.set_ylabel("M1-S1 Gamma Coherence (25-47 Hz)")
    ax.set_title(
        f"D. Mechanistic Link (r={r_val:.2f}, ρ={rho_val:.2f}, p={p_val:.2e}, n={len(xs)})\n"
        f"Leave-MOStoCN-out: r={r_nom:.2f}, p={p_nom:.2e}",
        fontsize=9.2, fontweight="bold",
    )
    ax.legend(fontsize=7.2, ncol=2, loc="upper left", framealpha=0.92)
    ax.grid(alpha=0.25)

    fig.suptitle("Geminiani et al. (2026) — Main Result 2: Direct MF→CN (MOStoCN) Drives Fast Cortical Coherence",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def summarize_results(results: Dict[str, object]) -> str:
    """Return a concise quantitative summary table of all simulated conditions."""
    conds = results["conditions"]
    popa = results["popa2013"]
    fe = popa["freqs_coh"]
    lines = [
        f"Emp. Popa 2013 M1-S1: Ctrl theta={_band_mean(fe, popa['coh_control'], THETA_BAND):.3f}, "
        f"gamma={_band_mean(fe, popa['coh_control'], GAMMA_POPA_BAND):.3f} | "
        f"Musc theta={_band_mean(fe, popa['coh_muscimol'], THETA_BAND):.3f}, "
        f"gamma={_band_mean(fe, popa['coh_muscimol'], GAMMA_POPA_BAND):.3f}",
        f"{'Condition':10s} {'CN Hz':>7s} {'PC Hz':>7s} {'SI':>6s} {'r_CN':>6s} "
        f"{'CSD_g':>8s} {'PLV_g':>6s} {'TE_raw':>7s} {'TE_eff':>7s} {'Coh_th':>7s} {'Coh_gp':>7s}",
    ]
    for c in CONDITIONS_ORDER:
        d = conds[c]
        if "cn_rate_hz_mean" in d:
            lines.append(
                f"{c:10s} {d['cn_rate_hz_mean']:7.2f} {d['pc_rate_hz_mean']:7.2f} "
                f"{d['cn_si_mean']:6.3f} {d['cn_corr_mean']:6.3f} {d['csd_gamma_mean']:8.4f} "
                f"{d['plv_gamma_mean']:6.3f} {d['te_bits_mean']:7.4f} {d['te_eff_bits_mean']:7.4f} "
                f"{d['coh_theta_mean']:7.3f} {d['coh_gamma_popa_mean']:7.3f}"
            )
        else:
            lines.append(
                f"{c:10s} {'--':>7s} {'--':>7s} {'--':>6s} {'--':>6s} {'--':>8s} {'--':>6s} {'--':>7s} {'--':>7s} "
                f"{d['coh_theta_mean']:7.3f} {d['coh_gamma_popa_mean']:7.3f}"
            )
    return "\n".join(lines)
