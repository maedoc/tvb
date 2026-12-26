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
"""Pure-TVB (ExprVm + mosaic) reproduction of Gambosi et al. (2026).

Replaces the NEST spiking Basal Ganglia (FS, MSN-D1/D2, GPe-TA/TI, STN, SNr)
and Cerebellum (GrC, GoC, MLI, PC, DCN, IO) modules of Gambosi et al. (2026)
with dopamine-modulated mean-field ``ExprVm`` subnetworks inside a single
native TVB ``mosaic.NetworkSet`` coupled to the 212-ROI Allen Mouse Brain
corticothalamic connectome (zero NEST dependency).

Reference:
    Gambosi, B., Perdikis, D., Meier, J., Geminiani, A., Antonietti, A.,
    Mazzoni, A., Ferrigno, G., Ritter, P., & Pedrocchi, A. (2026).
    Dopamine Depletion Drives Whole-Brain Oscillatory Disruptions via
    Cortico-Subcortical Resonance: A Multiscale Model of Parkinson's Disease
    in Mice. bioRxiv 10.64898/2026.05.15.725133v2.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path
from scipy import signal, stats

from tvb.analyzers.phase_synchrony import compute_plv
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear

from .data_utils import load_gambosi2026_mouse_connectome

DOPA_LEVELS = (0.0, 0.1, 0.2, 0.4, 0.8)
EEG_BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 10.0),
    "Beta": (10.0, 30.0),
    "Gamma": (30.0, 60.0),
}
BAND_ORDER = ("Delta", "Theta", "Beta", "Gamma")
STAR_THRESHOLDS = ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (5e-2, "*"))

KEY_GROUPS = (
    "Motor Cortex",
    "Somatosensory Cortex",
    "Thalamus",
    "Basal Ganglia",
    "STN",
    "Cerebellum",
)

CIRCUIT_NODE_LABELS = (
    "STN",
    "GPe-TI",
    "SNr",
    "M1-Thal",
    "Motor Cx (M1)",
    "Pons Motor",
    "Cereb. PC",
    "Cereb. DCN",
)


# ---------------------------------------------------------------------------
# 1. Pure-TVB ExprVm Custom Models (zero NEST dependency)
# ---------------------------------------------------------------------------


class GriffithsCorticalWCExpr(models.Model):
    """Whole-brain (sub)cortical Wilson-Cowan node from Gambosi et al. (2026).

    Matches ``WilsonCowanThalamoCortical`` non-thalamic dynamics with the
    fast low-pass-filtered (``tau = 1.5 ms``) pre-synaptic sigmoidal firing
    rate ``rE`` integrated alongside ``E`` and ``I`` and exposed for
    ``mosaic`` projections.
    """

    G_e = NArray(default=np.array([1.25]), domain=Range(lo=0.0, hi=5.0))
    w_ee = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=4.0))
    w_ei = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=4.0))
    w_ie = NArray(default=np.array([-2.4]), domain=Range(lo=-6.0, hi=0.0))
    w_ii = NArray(default=np.array([-0.5]), domain=Range(lo=-4.0, hi=0.0))
    w_se = NArray(default=np.array([1.65]), domain=Range(lo=0.0, hi=5.0))
    w_si = NArray(default=np.array([0.25]), domain=Range(lo=0.0, hi=2.0))
    tau_e = NArray(default=np.array([10.0 / 0.9]), domain=Range(lo=1.0, hi=100.0))
    tau_i = NArray(default=np.array([10.0 / 0.9]), domain=Range(lo=1.0, hi=100.0))
    beta = NArray(default=np.array([5.5]), domain=Range(lo=0.5, hi=50.0))
    sigma = NArray(default=np.array([0.0]), domain=Range(lo=-5.0, hi=5.0))
    I_e = NArray(default=np.array([-0.05]), domain=Range(lo=-3.0, hi=3.0))
    I_i = NArray(default=np.array([-0.30]), domain=Range(lo=-3.0, hi=3.0))

    state_variables = ("E", "I", "rE")
    _nvar = 3
    cvar = np.array([2, 0], dtype=np.int32)
    coupling_terms = ("c_lr", "c_th")
    parameter_names = (
        "G_e", "w_ee", "w_ei", "w_ie", "w_ii", "w_se", "w_si",
        "tau_e", "tau_i", "beta", "sigma", "I_e", "I_i",
    )
    variables_of_interest = TraitList(
        of=str, default=("E", "I"), choices=("E", "I", "rE")
    )
    state_variable_range = Final(
        default={
            "E": np.array([-0.15, 0.05]),
            "I": np.array([-0.36, -0.24]),
            "rE": np.array([0.30, 0.55]),
        }
    )
    dfun_intermediates = Final(
        default=(
            ("s_e", "1.0 / (1.0 + exp(-clip(beta * (E - sigma), -20.0, 20.0)))"),
            ("s_i", "1.0 / (1.0 + exp(-clip(beta * (I - sigma), -20.0, 20.0)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "E": "(-E + w_ee * s_e + w_ie * s_i + G_e * c_lr + w_se * c_th + I_e) / tau_e",
            "I": "(-I + w_ii * s_i + w_ei * s_e + w_si * c_th + I_i) / tau_i",
            "rE": "(-rE + s_e) / 1.5",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        E, I, rE = state_variables[0], state_variables[1], state_variables[2]
        c_lr, c_th = coupling[0], coupling[1]
        s_e = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (E - self.sigma), -20.0, 20.0)))
        s_i = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (I - self.sigma), -20.0, 20.0)))
        dE = (-E + self.w_ee * s_e + self.w_ie * s_i + self.G_e * c_lr + self.w_se * c_th + self.I_e) / self.tau_e
        dI = (-I + self.w_ii * s_i + self.w_ei * s_e + self.w_si * c_th + self.I_i) / self.tau_i
        drE = (-rE + s_e) / 1.5
        return np.array([dE, dI, drE])


class GriffithsThalamicWCExpr(models.Model):
    """Specific & nonspecific thalamic relay/reticular node with BG & DCN inputs.

    Intrathalamic delay ``tau_tt = 5 ms`` is wired via delayed ``mosaic.intra``
    projections from ``rR`` (reticular) and ``rS`` (relay). Incoming inter-subnetwork
    channels carry corticothalamic excitation (``c_cx``), inhibitory SNr drive
    (``c_snr``), and excitatory cerebellar DCN drive (``c_dcn``).
    """

    w_rs = NArray(default=np.array([-0.85]), domain=Range(lo=-6.0, hi=0.0))
    w_sr = NArray(default=np.array([1.35]), domain=Range(lo=0.0, hi=6.0))
    w_es = NArray(default=np.array([0.45]), domain=Range(lo=0.0, hi=3.0))
    w_er = NArray(default=np.array([0.45]), domain=Range(lo=0.0, hi=3.0))
    tau_s = NArray(default=np.array([9.0]), domain=Range(lo=2.0, hi=100.0))
    tau_r = NArray(default=np.array([11.0]), domain=Range(lo=2.0, hi=100.0))
    beta = NArray(default=np.array([5.5]), domain=Range(lo=0.5, hi=50.0))
    sigma = NArray(default=np.array([0.0]), domain=Range(lo=-5.0, hi=5.0))
    I_s = NArray(default=np.array([0.45]), domain=Range(lo=-3.0, hi=3.0))
    I_r = NArray(default=np.array([-0.55]), domain=Range(lo=-3.0, hi=3.0))

    state_variables = ("S", "R", "rS", "rR")
    _nvar = 4
    cvar = np.array([2, 3, 0, 1], dtype=np.int32)
    coupling_terms = ("c_cx", "c_r_tt", "c_s_tt", "c_sub_net")
    parameter_names = (
        "w_rs", "w_sr", "w_es", "w_er",
        "tau_s", "tau_r", "beta", "sigma", "I_s", "I_r",
    )
    variables_of_interest = TraitList(
        of=str, default=("S", "R"), choices=("S", "R", "rS", "rR")
    )
    state_variable_range = Final(
        default={
            "S": np.array([-0.15, 0.15]),
            "R": np.array([-0.45, -0.15]),
            "rS": np.array([0.25, 0.65]),
            "rR": np.array([0.05, 0.25]),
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
            "S": "(-S + w_rs * c_r_tt + w_es * c_cx + c_sub_net + I_s) / tau_s",
            "R": "(-R + w_sr * c_s_tt + w_er * c_cx + I_r) / tau_r",
            "rS": "(-rS + s_s) / 1.5",
            "rR": "(-rR + s_r) / 1.5",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        S, R, rS, rR = state_variables[0], state_variables[1], state_variables[2], state_variables[3]
        c_cx, c_r_tt, c_s_tt, c_sub = coupling[0], coupling[1], coupling[2], coupling[3]
        s_s = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (S - self.sigma), -20.0, 20.0)))
        s_r = 1.0 / (1.0 + np.exp(-np.clip(self.beta * (R - self.sigma), -20.0, 20.0)))
        dS = (-S + self.w_rs * c_r_tt + self.w_es * c_cx + c_sub + self.I_s) / self.tau_s
        dR = (-R + self.w_sr * c_s_tt + self.w_er * c_cx + self.I_r) / self.tau_r
        drS = (-rS + s_s) / 1.5
        drR = (-rR + s_r) / 1.5
        return np.array([dS, dR, drS, drR])


class BasalGangliaDopamineMFExpr(models.Model):
    """Dopamine-modulated 7-population mean-field Basal Ganglia (replaces NEST BG).

    State variables track the seven populations of Gambosi et al. (2026) /
    Lindahl & Hellgren Kotaleski (2016): fast-spiking interneurons (``FS``),
    direct-pathway D1 MSNs (``M1``), indirect-pathway D2 MSNs (``M2``),
    arkypallidal GPe-TA (``GA``), prototypic GPe-TI (``GI``), subthalamic
    nucleus (``ST``), and substantia nigra pars reticulata (``SN``), plus two
    axonal/synaptic transmission delay states (``u_st``, ``u_gi``) around the
    ``STN <-> GPe-TI`` loop. Coupled into the 4-subnetwork whole-brain circuit
    with ``4-8 ms`` inter-subnetwork delays and cortical/thalamic WC constants
    (``tau_e ≈ 11.1 ms``, ``tau_s = 9 ms``, ``tau_r = 11 ms``), the emergent
    closed-loop resonance peaks at ``~12 Hz`` (alpha/low-beta border) with a
    strong second harmonic at ``~24 Hz`` inside the ``10-30 Hz`` beta band.
    """

    dopa_depl = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    tau_str = NArray(default=np.array([11.0]), domain=Range(lo=2.0, hi=80.0))
    tau_st = NArray(default=np.array([6.5]), domain=Range(lo=2.0, hi=50.0))
    tau_gi = NArray(default=np.array([6.8]), domain=Range(lo=2.0, hi=50.0))
    tau_u = NArray(default=np.array([5.8]), domain=Range(lo=2.0, hi=40.0))
    tau_sn = NArray(default=np.array([7.0]), domain=Range(lo=2.0, hi=50.0))
    slope = NArray(default=np.array([5.5]), domain=Range(lo=1.0, hi=15.0))
    w_cx_str = NArray(default=np.array([0.60]), domain=Range(lo=0.0, hi=5.0))
    w_cx_stn = NArray(default=np.array([0.65]), domain=Range(lo=0.0, hi=5.0))
    w_m2_gi = NArray(default=np.array([0.80]), domain=Range(lo=0.0, hi=5.0))
    w_m1_sn = NArray(default=np.array([0.55]), domain=Range(lo=0.0, hi=5.0))
    w_st_gi = NArray(default=np.array([1.10]), domain=Range(lo=0.0, hi=8.0))
    w_gi_st = NArray(default=np.array([1.10]), domain=Range(lo=0.0, hi=8.0))
    w_st_sn = NArray(default=np.array([1.55]), domain=Range(lo=0.0, hi=5.0))
    w_gi_sn = NArray(default=np.array([1.25]), domain=Range(lo=0.0, hi=5.0))
    I_fs = NArray(default=np.array([-0.38]), domain=Range(lo=-3.0, hi=3.0))
    I_m1 = NArray(default=np.array([-0.41]), domain=Range(lo=-3.0, hi=3.0))
    I_m2 = NArray(default=np.array([-0.56]), domain=Range(lo=-3.0, hi=3.0))
    I_ga = NArray(default=np.array([0.10]), domain=Range(lo=-3.0, hi=3.0))
    I_gi = NArray(default=np.array([0.18]), domain=Range(lo=-3.0, hi=3.0))
    I_st = NArray(default=np.array([-0.26]), domain=Range(lo=-3.0, hi=3.0))
    I_sn = NArray(default=np.array([-0.35]), domain=Range(lo=-3.0, hi=3.0))
    alpha_d1 = NArray(default=np.array([0.55]), domain=Range(lo=0.0, hi=1.2))
    alpha_d2 = NArray(default=np.array([0.90]), domain=Range(lo=0.0, hi=3.0))
    alpha_stgpe = NArray(default=np.array([0.58]), domain=Range(lo=0.0, hi=2.0))

    state_variables = ("FS", "M1", "M2", "GA", "GI", "ST", "SN", "u_st", "u_gi")
    _nvar = 9
    cvar = np.array([6, 5], dtype=np.int32)
    coupling_terms = ("c_cx_str", "c_cx_stn")
    parameter_names = (
        "dopa_depl", "tau_str", "tau_st", "tau_gi", "tau_u", "tau_sn", "slope",
        "w_cx_str", "w_cx_stn", "w_m2_gi", "w_m1_sn", "w_st_gi", "w_gi_st",
        "w_st_sn", "w_gi_sn", "I_fs", "I_m1", "I_m2", "I_ga", "I_gi", "I_st", "I_sn",
        "alpha_d1", "alpha_d2", "alpha_stgpe",
    )
    variables_of_interest = TraitList(
        of=str,
        default=("FS", "M1", "M2", "GA", "GI", "ST", "SN"),
        choices=("FS", "M1", "M2", "GA", "GI", "ST", "SN", "u_st", "u_gi"),
    )
    state_variable_range = Final(
        default={
            name: np.array([0.15, 0.45])
            for name in ("FS", "M1", "M2", "GA", "GI", "ST", "SN", "u_st", "u_gi")
        }
    )
    dfun_intermediates = Final(
        default=(
            ("g_d1", "1.0 - alpha_d1 * dopa_depl"),
            ("g_d2", "1.0 + alpha_d2 * dopa_depl"),
            ("g_sg", "1.0 + alpha_stgpe * dopa_depl"),
            ("in_fs", "I_fs + 0.65 * w_cx_str * c_cx_str - 0.35 * GI - 0.25 * GA"),
            ("in_m1", "I_m1 + g_d1 * w_cx_str * c_cx_str - 0.45 * FS - 0.25 * GA"),
            ("in_m2", "I_m2 + g_d2 * w_cx_str * c_cx_str - 0.40 * FS - 0.25 * GA + 0.40 * dopa_depl"),
            ("in_ga", "I_ga + 0.70 * u_st - 0.65 * GI - 0.30 * M2"),
            ("in_gi", "I_gi + g_sg * w_st_gi * u_st - g_d2 * w_m2_gi * M2 - 0.35 * GA"),
            ("in_st", "I_st + w_cx_stn * c_cx_stn - g_sg * w_gi_st * u_gi + 0.28 * dopa_depl"),
            ("in_sn", "I_sn + w_st_sn * u_st - w_gi_sn * u_gi - w_m1_sn * M1"),
            ("f_fs", "1.0 / (1.0 + exp(-clip(slope * in_fs, -16.0, 16.0)))"),
            ("f_m1", "1.0 / (1.0 + exp(-clip(slope * in_m1, -16.0, 16.0)))"),
            ("f_m2", "1.0 / (1.0 + exp(-clip(slope * in_m2, -16.0, 16.0)))"),
            ("f_ga", "1.0 / (1.0 + exp(-clip(slope * in_ga, -16.0, 16.0)))"),
            ("f_gi", "1.0 / (1.0 + exp(-clip(slope * in_gi, -16.0, 16.0)))"),
            ("f_st", "1.0 / (1.0 + exp(-clip(slope * in_st, -16.0, 16.0)))"),
            ("f_sn", "1.0 / (1.0 + exp(-clip(slope * in_sn, -16.0, 16.0)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "FS": "(-FS + f_fs) / tau_str",
            "M1": "(-M1 + f_m1) / tau_str",
            "M2": "(-M2 + f_m2) / tau_str",
            "GA": "(-GA + f_ga) / tau_gi",
            "GI": "(-GI + f_gi) / tau_gi",
            "ST": "(-ST + f_st) / tau_st",
            "SN": "(-SN + f_sn) / tau_sn",
            "u_st": "(-u_st + ST) / tau_u",
            "u_gi": "(-u_gi + GI) / tau_u",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        FS, M1, M2, GA, GI, ST, SN, u_st, u_gi = state_variables
        c_cx_str, c_cx_stn = coupling[0], coupling[1]
        g_d1 = 1.0 - self.alpha_d1 * self.dopa_depl
        g_d2 = 1.0 + self.alpha_d2 * self.dopa_depl
        g_sg = 1.0 + self.alpha_stgpe * self.dopa_depl

        def sig(x):
            return 1.0 / (1.0 + np.exp(-np.clip(self.slope * x, -16.0, 16.0)))

        in_fs = self.I_fs + 0.65 * self.w_cx_str * c_cx_str - 0.35 * GI - 0.25 * GA
        in_m1 = self.I_m1 + g_d1 * self.w_cx_str * c_cx_str - 0.45 * FS - 0.25 * GA
        in_m2 = self.I_m2 + g_d2 * self.w_cx_str * c_cx_str - 0.40 * FS - 0.25 * GA + 0.40 * self.dopa_depl
        in_ga = self.I_ga + 0.70 * u_st - 0.65 * GI - 0.30 * M2
        in_gi = self.I_gi + g_sg * self.w_st_gi * u_st - g_d2 * self.w_m2_gi * M2 - 0.35 * GA
        in_st = self.I_st + self.w_cx_stn * c_cx_stn - g_sg * self.w_gi_st * u_gi + 0.28 * self.dopa_depl
        in_sn = self.I_sn + self.w_st_sn * u_st - self.w_gi_sn * u_gi - self.w_m1_sn * M1
        return np.array([
            (-FS + sig(in_fs)) / self.tau_str,
            (-M1 + sig(in_m1)) / self.tau_str,
            (-M2 + sig(in_m2)) / self.tau_str,
            (-GA + sig(in_ga)) / self.tau_gi,
            (-GI + sig(in_gi)) / self.tau_gi,
            (-ST + sig(in_st)) / self.tau_st,
            (-SN + sig(in_sn)) / self.tau_sn,
            (-u_st + ST) / self.tau_u,
            (-u_gi + GI) / self.tau_u,
        ])


class CerebellarMicrozoneMFExpr(models.Model):
    """6-population mean-field cerebellar microzone (replaces NEST scaffold).

    Follows the canonical connectivity of Gambosi et al. (2026) and TVB's
    ``CerebellarMF``: mossy-fiber input from Pons drives ``GrC``, ``GoC``, and
    ``DCN``; ``GrC`` excites ``GoC``, ``MLI``, and ``PC``; ``GoC`` inhibits
    ``GrC``; ``MLI`` and ``PC`` inhibit ``PC`` and ``DCN`` respectively; and
    the ``DCN <-> IO`` nucleo-olivary loop introduces theta-band modulation.
    """

    tau_grc = NArray(default=np.array([7.0]), domain=Range(lo=1.0, hi=50.0))
    tau_goc = NArray(default=np.array([12.0]), domain=Range(lo=1.0, hi=60.0))
    tau_mli = NArray(default=np.array([6.0]), domain=Range(lo=1.0, hi=40.0))
    tau_pc = NArray(default=np.array([6.5]), domain=Range(lo=1.0, hi=40.0))
    tau_dcn = NArray(default=np.array([8.0]), domain=Range(lo=1.0, hi=50.0))
    tau_io = NArray(default=np.array([28.0]), domain=Range(lo=5.0, hi=120.0))
    slope = NArray(default=np.array([5.0]), domain=Range(lo=1.0, hi=15.0))
    w_mf = NArray(default=np.array([2.20]), domain=Range(lo=0.0, hi=6.0))
    I_mf_base = NArray(default=np.array([-0.55]), domain=Range(lo=-2.0, hi=2.0))

    state_variables = ("GrC", "GoC", "MLI", "PC", "DCN", "IO")
    _nvar = 6
    cvar = np.array([4], dtype=np.int32)
    coupling_terms = ("c_mf",)
    parameter_names = (
        "tau_grc", "tau_goc", "tau_mli", "tau_pc", "tau_dcn", "tau_io",
        "slope", "w_mf", "I_mf_base",
    )
    variables_of_interest = TraitList(
        of=str,
        default=("GrC", "GoC", "MLI", "PC", "DCN", "IO"),
        choices=("GrC", "GoC", "MLI", "PC", "DCN", "IO"),
    )
    state_variable_range = Final(
        default={name: np.array([0.20, 0.50]) for name in ("GrC", "GoC", "MLI", "PC", "DCN", "IO")}
    )
    dfun_intermediates = Final(
        default=(
            ("mf", "I_mf_base + w_mf * c_mf"),
            ("f_grc", "1.0 / (1.0 + exp(-clip(slope * (-0.30 + 1.15 * mf - 0.90 * GoC), -16.0, 16.0)))"),
            ("f_goc", "1.0 / (1.0 + exp(-clip(slope * (-0.25 + 0.85 * mf + 0.90 * GrC), -16.0, 16.0)))"),
            ("f_mli", "1.0 / (1.0 + exp(-clip(slope * (-0.25 + 1.10 * GrC + 0.35 * IO), -16.0, 16.0)))"),
            ("f_pc", "1.0 / (1.0 + exp(-clip(slope * (0.10 + 1.25 * GrC - 0.65 * MLI + 0.45 * IO), -16.0, 16.0)))"),
            ("f_dcn", "1.0 / (1.0 + exp(-clip(slope * (0.20 + 0.85 * mf - 0.95 * PC + 0.30 * IO), -16.0, 16.0)))"),
            ("f_io", "1.0 / (1.0 + exp(-clip(slope * (0.05 - 0.95 * DCN), -16.0, 16.0)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "GrC": "(-GrC + f_grc) / tau_grc",
            "GoC": "(-GoC + f_goc) / tau_goc",
            "MLI": "(-MLI + f_mli) / tau_mli",
            "PC": "(-PC + f_pc) / tau_pc",
            "DCN": "(-DCN + f_dcn) / tau_dcn",
            "IO": "(-IO + f_io) / tau_io",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        GrC, GoC, MLI, PC, DCN, IO = state_variables
        mf = self.I_mf_base + self.w_mf * coupling[0]

        def sig(x):
            return 1.0 / (1.0 + np.exp(-np.clip(self.slope * x, -16.0, 16.0)))

        return np.array([
            (-GrC + sig(-0.30 + 1.15 * mf - 0.90 * GoC)) / self.tau_grc,
            (-GoC + sig(-0.25 + 0.85 * mf + 0.90 * GrC)) / self.tau_goc,
            (-MLI + sig(-0.25 + 1.10 * GrC + 0.35 * IO)) / self.tau_mli,
            (-PC + sig(0.10 + 1.25 * GrC - 0.65 * MLI + 0.45 * IO)) / self.tau_pc,
            (-DCN + sig(0.20 + 0.85 * mf - 0.95 * PC + 0.30 * IO)) / self.tau_dcn,
            (-IO + sig(0.05 - 0.95 * DCN)) / self.tau_io,
        ])


def verify_exprvm_parity() -> Dict[str, float]:
    """Check deterministic single-channel (``cvar[0]``) C++ ExprVm vs Python parity (5 ms)."""
    specs = [
        ("GriffithsCorticalWCExpr", GriffithsCorticalWCExpr(), np.array([-0.2, 0.1, 0.3])),
        ("GriffithsThalamicWCExpr", GriffithsThalamicWCExpr(), np.array([-0.1, -0.5, 0.15, 0.05])),
        ("BasalGangliaDopamineMFExpr", BasalGangliaDopamineMFExpr(dopa_depl=np.array([0.8])), np.full(9, 0.35)),
        ("CerebellarMicrozoneMFExpr", CerebellarMicrozoneMFExpr(), np.full(6, 0.35)),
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
        ns_cpp = NetworkSet(subnets=[sn_cpp]).configure()
        sim_cpp = Simulator(nets=ns_cpp, simulation_length=5.0, backend="cpp")
        sim_cpp.run(initial_conditions=[ic])
        y_cpp = np.asarray(sn_cpp.monitors[0].samples, dtype=np.float64)

        sn_py = Subnetwork(
            name="p_py", model=mdl_py, scheme=integrators.EulerDeterministic(dt=0.1),
            nnodes=2, monitors=[monitors.Raw(variables_of_interest=np.arange(n_var))],
        )
        sn_py.projections = [intra(sn_py, src_sv, 0, weights=w2, lengths=l2, cv=3.0, coupling=Linear(a=1.0))]
        ns_py = NetworkSet(subnets=[sn_py]).configure()
        sim_py = Simulator(nets=ns_py, simulation_length=5.0, backend="python")
        sim_py.run(initial_conditions=[ic])
        y_py = np.asarray(sn_py.monitors[0].samples, dtype=np.float64)

        out[name] = float(np.max(np.abs(y_cpp - y_py)))
    return out


# ---------------------------------------------------------------------------
# 2. Mosaic 4-Subnetwork Builder & Simulation Helpers
# ---------------------------------------------------------------------------


def _partition_indices(conn: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Split the 212 Allen Mouse ROIs into cortex/non-thalamic and thalamic subnets."""
    inds = conn["inds"]
    thal_idx = np.sort(np.unique(np.concatenate([inds["thalspec"], inds["thal"]])))
    is_thal = np.zeros(len(conn["region_labels"]), dtype=bool)
    is_thal[thal_idx] = True
    cx_idx = np.where(~is_thal)[0]
    return {"cx": cx_idx, "th": thal_idx, "is_thal": is_thal}


def _cortical_params(conn: Dict[str, object], cx_idx: np.ndarray, G: float) -> GriffithsCorticalWCExpr:
    """Build heterogeneous Griffiths WC parameters matching Gambosi et al. (2026)."""
    n_cx = len(cx_idx)
    is_crtx_cx = conn["is_cortical"][cx_idx]
    w_se = np.where(is_crtx_cx, 1.65, 0.0)
    w_si = np.where(is_crtx_cx, 0.25, 0.0)
    I_e = np.full(n_cx, -0.05)
    return GriffithsCorticalWCExpr(
        G_e=np.full(n_cx, float(G)),
        w_se=w_se,
        w_si=w_si,
        I_e=I_e,
        I_i=np.full(n_cx, -0.30),
    )


def _pos_in(indices: np.ndarray, targets: Sequence[int]) -> np.ndarray:
    """Return local positions of ``targets`` inside sorted ``indices``."""
    return np.searchsorted(indices, np.asarray(targets, dtype=int))


def _build_inter_bg_cb_weights(
    conn: Dict[str, object],
    cx_idx: np.ndarray,
    th_idx: np.ndarray,
    bg_conn: bool,
    connect_snr_thal: bool,
    connect_dcn_thal: bool,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Construct bilateral inter-subnetwork projection weight & length matrices."""
    inds = conn["inds"]
    n_cx, n_th = len(cx_idx), len(th_idx)
    speed = float(conn["speed"])
    m1 = inds["m1"]
    m2 = m1 + 1  # Secondary motor (M2) immediately follows M1 in Allen Mouse ordering.
    s1 = inds["s1brl"]
    m1th = inds["m1thal"]
    m2th = m1th + 1  # M2-thal immediately follows M1-thal in Allen Mouse ordering.
    s1th = inds["s1brlthal"]
    thal_ns = inds["thal"]
    pm = inds["ponsmotor"]
    ps = inds["ponssens"]

    # Cortex -> BG Striatum (M1, M2, S1; severed when bg_conn=False)
    w_cx_bg = np.zeros((2, n_cx), dtype=np.float64)
    l_cx_bg = np.full((2, n_cx), speed * 5.0, dtype=np.float64)
    if bg_conn:
        for h in (0, 1):
            pos = _pos_in(cx_idx, [int(m1[h]), int(s1[h]), int(m2[h])])
            w_cx_bg[h, pos] = np.array([0.50, 0.25, 0.25])

    # BG SNr -> Motor, Somatosensory & Nonspecific Thalamus (inhibitory sign on coupling)
    w_bg_th = np.zeros((n_th, 2), dtype=np.float64)
    l_bg_th = np.full((n_th, 2), speed * 4.0, dtype=np.float64)
    if connect_snr_thal:
        for h in (0, 1):
            pos = _pos_in(th_idx, [int(m1th[h]), int(m2th[h]), int(s1th[h]), int(thal_ns[h])])
            w_bg_th[pos, h] = np.array([0.95, 0.65, 0.55, 0.70])

    # Motor Cortex & Pons -> Cerebellar Mossy Fibers (severed when bg_conn=False)
    w_cx_cb = np.zeros((2, n_cx), dtype=np.float64)
    l_cx_cb = np.full((2, n_cx), speed * 8.0, dtype=np.float64)
    if bg_conn:
        for h in (0, 1):
            pos = _pos_in(cx_idx, [int(m1[h]), int(m2[h]), int(pm[h]), int(ps[h])])
            w_cx_cb[h, pos] = np.array([0.45, 0.25, 0.20, 0.10])

    # Cerebellar DCN -> Specific Motor Thalamus (m1thal, m2thal)
    w_cb_th = np.zeros((n_th, 2), dtype=np.float64)
    l_cb_th = np.full((n_th, 2), speed * 7.0, dtype=np.float64)
    if connect_dcn_thal:
        for h in (0, 1):
            pos = _pos_in(th_idx, [int(m1th[h]), int(m2th[h])])
            w_cb_th[pos, h] = np.array([1.0, 0.55])

    return {
        "cx_bg": (w_cx_bg, l_cx_bg),
        "bg_th": (w_bg_th, l_bg_th),
        "cx_cb": (w_cx_cb, l_cx_cb),
        "cb_th": (w_cb_th, l_cb_th),
    }


def _make_noise_scheme(dt: float, nsig: float | np.ndarray, seed: int) -> integrators.EulerStochastic:
    """Create a reproducible EulerStochastic integrator for mosaic subnetworks."""
    nsig_arr = np.atleast_1d(np.asarray(nsig, dtype=np.float64))
    noise = integrators.noise.Additive(nsig=nsig_arr)
    noise.noise_seed = int(seed)
    return integrators.EulerStochastic(dt=dt, noise=noise)


def build_mouse_pd_mosaic(
    conn: Dict[str, object],
    dopa_depl: float = 0.0,
    bg_conn: bool = True,
    connect_snr_thal: bool = True,
    connect_dcn_thal: bool = True,
    G: float = 0.40,
    dt: float = 0.1,
    seed: int = 10,
    nsig_cx: float = 1.0e-3,
    nsig_th: float = 6.0e-4,
    nsig_bg: float = 1.0e-3,
    nsig_cb: float = 6.0e-4,
    g_snr: float = 1.85,
    g_dcn: float = 0.45,
    tavg_period: float = 1.0,
) -> Tuple[NetworkSet, Dict[str, np.ndarray]]:
    """Build the 4-subnetwork pure-TVB Allen Mouse PD ``mosaic.NetworkSet``."""
    part = _partition_indices(conn)
    cx_idx, th_idx = part["cx"], part["th"]
    w = conn["weights"]
    speed = float(conn["speed"])
    # Cap long-range mouse axonal delays at 8 ms (effective conduction + synaptic lag)
    tl = np.minimum(conn["tract_lengths"], speed * 8.0)

    cx = Subnetwork(
        name="cortex",
        model=_cortical_params(conn, cx_idx, G=G),
        # Keep auxiliary synaptic filter state rE deterministic (nsig = 0.0).
        scheme=_make_noise_scheme(dt, np.array([nsig_cx, nsig_cx, 0.0]), seed + 1),
        nnodes=len(cx_idx),
        node_indices=cx_idx,
        monitors=[monitors.TemporalAverage(period=tavg_period, variables_of_interest=np.array([0, 1]))],
    )
    th = Subnetwork(
        name="thalamus",
        model=GriffithsThalamicWCExpr(),
        # Keep auxiliary synaptic filter states rS, rR deterministic (nsig = 0.0).
        scheme=_make_noise_scheme(dt, np.array([nsig_th, nsig_th, 0.0, 0.0]), seed + 2),
        nnodes=len(th_idx),
        node_indices=th_idx,
        monitors=[monitors.TemporalAverage(period=tavg_period, variables_of_interest=np.array([0, 1]))],
    )
    bg = Subnetwork(
        name="basal_ganglia",
        model=BasalGangliaDopamineMFExpr(dopa_depl=np.array([float(dopa_depl)])),
        # Keep auxiliary delay filter states u_st, u_gi deterministic (nsig = 0.0).
        scheme=_make_noise_scheme(dt, np.array([nsig_bg] * 7 + [0.0, 0.0]), seed + 3),
        nnodes=2,
        monitors=[monitors.TemporalAverage(period=tavg_period, variables_of_interest=np.arange(7))],
    )
    cb = Subnetwork(
        name="cerebellum",
        model=CerebellarMicrozoneMFExpr(),
        scheme=_make_noise_scheme(dt, np.array([nsig_cb] * 6), seed + 4),
        nnodes=2,
        monitors=[monitors.TemporalAverage(period=tavg_period, variables_of_interest=np.arange(6))],
    )

    # Row-normalize long-range connectome blocks so all regions operate in the physiological [-1, 1] basin
    w_cc = w[np.ix_(cx_idx, cx_idx)].copy()
    w_cc /= np.maximum(w_cc.sum(axis=1, keepdims=True), 1.0)
    l_cc = tl[np.ix_(cx_idx, cx_idx)]
    cx.projections = [
        intra(cx, "rE", 0, weights=w_cc, lengths=l_cc, cv=speed, coupling=Linear(a=1.0))
    ]
    w_tt_id = np.eye(len(th_idx), dtype=np.float64)
    l_tt_id = np.full((len(th_idx), len(th_idx)), speed * 5.0, dtype=np.float64)
    th.projections = [
        intra(th, "rR", 1, weights=w_tt_id, lengths=l_tt_id, cv=speed, coupling=Linear(a=1.0)),
        intra(th, "rS", 2, weights=w_tt_id, lengths=l_tt_id, cv=speed, coupling=Linear(a=1.0)),
    ]

    # Inter-subnetwork projections (corticothalamic + BG + cerebellum)
    w_ct = w[np.ix_(th_idx, cx_idx)].copy()
    w_ct /= np.maximum(w_ct.sum(axis=1, keepdims=True), 1.0)
    l_ct = tl[np.ix_(th_idx, cx_idx)]
    w_tc = w[np.ix_(cx_idx, th_idx)].copy()
    w_tc /= np.maximum(w_tc.sum(axis=1, keepdims=True), 1.0)
    l_tc = tl[np.ix_(cx_idx, th_idx)]
    sub_w = _build_inter_bg_cb_weights(
        conn, cx_idx, th_idx, bg_conn, connect_snr_thal, connect_dcn_thal
    )
    projs = [
        inter(cx, th, "rE", 0, weights=w_ct, lengths=l_ct, cv=speed, coupling=Linear(a=1.0)),
        inter(th, cx, "rS", 1, weights=w_tc, lengths=l_tc, cv=speed, coupling=Linear(a=1.0)),
        inter(cx, bg, "rE", 0, weights=sub_w["cx_bg"][0], lengths=sub_w["cx_bg"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(cx, bg, "rE", 1, weights=sub_w["cx_bg"][0], lengths=sub_w["cx_bg"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(bg, th, "SN", 3, weights=sub_w["bg_th"][0], lengths=sub_w["bg_th"][1], cv=speed, coupling=Linear(a=-g_snr)),
        inter(cx, cb, "rE", 0, weights=sub_w["cx_cb"][0], lengths=sub_w["cx_cb"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(cb, th, "DCN", 3, weights=sub_w["cb_th"][0], lengths=sub_w["cb_th"][1], cv=speed, coupling=Linear(a=g_dcn)),
    ]

    ns = NetworkSet(subnets=[cx, th, bg, cb], projections=projs).configure()
    meta = {"cx_idx": cx_idx, "th_idx": th_idx}
    return ns, meta


def _simulate_single_trial(
    conn: Dict[str, object],
    dopa_depl: float,
    bg_conn: bool,
    connect_snr_thal: bool,
    connect_dcn_thal: bool,
    sim_length_ms: float,
    transient_ms: float,
    seed: int,
    tavg_period: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Run one stochastic C++ ``mosaic`` simulation and assemble 212-ROI traces."""
    ns, meta = build_mouse_pd_mosaic(
        conn,
        dopa_depl=dopa_depl,
        bg_conn=bg_conn,
        connect_snr_thal=connect_snr_thal,
        connect_dcn_thal=connect_dcn_thal,
        seed=seed,
        tavg_period=tavg_period,
    )
    sim = Simulator(nets=ns, simulation_length=sim_length_ms, backend="cpp")
    out = sim.run()
    # Read per-subnet monitor outputs directly from mosaic recorders or returned list
    rec = {}
    for sn in ns.subnets:
        samples = getattr(sn.monitors[0], "samples", None) if sn.monitors else None
        if samples is not None and np.asarray(samples).size > 0:
            rec[sn.name] = np.asarray(samples, dtype=np.float64)
    if len(rec) == 4:
        return _assemble_212_from_subnets(conn, meta, rec, transient_ms, tavg_period)
    raise RuntimeError(f"Expected 4 subnetwork recorders, got {sorted(rec.keys())}")


def _assemble_212_from_subnets(
    conn: Dict[str, object],
    meta: Dict[str, np.ndarray],
    rec: Dict[str, np.ndarray],
    transient_ms: float,
    tavg_period: float,
) -> Dict[str, np.ndarray]:
    """Slice transient and pack per-subnet outputs into the 212-ROI tensor."""
    cut = int(round(transient_ms / tavg_period))
    cx_y = rec["cortex"][cut:, 0, :, 0]
    th_y = rec["thalamus"][cut:, 0, :, 0]
    bg_y = rec["basal_ganglia"][cut:, :, :, 0]
    cb_y = rec["cerebellum"][cut:, :, :, 0]
    t = np.arange(cx_y.shape[0], dtype=np.float64) * tavg_period + transient_ms
    return _pack_trial_dict(conn, meta, t, cx_y, th_y, bg_y, cb_y)


def _pack_trial_dict(
    conn: Dict[str, object],
    meta: Dict[str, np.ndarray],
    t: np.ndarray,
    cx_y: np.ndarray,
    th_y: np.ndarray,
    bg_y: np.ndarray,
    cb_y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Replace BG & Cerebellar proxy slots inside the 212-ROI whole-brain tensor."""
    n_t = cx_y.shape[0]
    wb = np.zeros((n_t, 212), dtype=np.float64)
    wb[:, meta["cx_idx"]] = cx_y
    wb[:, meta["th_idx"]] = th_y

    inds = conn["inds"]
    # Mirror exclusive_nodes=True replacement of BG & Cerebellar ROIs in Gambosi et al. (2026)
    if bg_y.shape[1] >= 7:
        wb[:, inds["striatum"]] = 0.5 * (bg_y[:, 1, :] + bg_y[:, 2, :])
        wb[:, inds["pallidum"]] = 0.5 * (bg_y[:, 3, :] + bg_y[:, 4, :])
        wb[:, inds["stn"]] = bg_y[:, 5, :]
        wb[:, inds["snr"]] = bg_y[:, 6, :]
    else:
        wb[:, inds["stn"]] = bg_y[:, 0, :]
        wb[:, inds["snr"]] = bg_y[:, 1, :] if bg_y.shape[1] > 1 else bg_y[:, 0, :]
    if cb_y.shape[1] >= 6:
        wb[:, inds["cereb_crtx"]] = cb_y[:, 3, :]
        wb[:, inds["ansilob"]] = cb_y[:, 3, :]
        wb[:, inds["cereb_nuclei"]] = cb_y[:, 4, :]
        wb[:, inds["oliv"]] = cb_y[:, 5, :]
    else:
        wb[:, inds["cereb_nuclei"]] = cb_y[:, 0, :]

    # 8 key circuit nodes (mean across R/L hemispheres) for coherence & phase lag
    m1_l = wb[:, inds["m1"]].mean(axis=1)
    m1th_l = wb[:, inds["m1thal"]].mean(axis=1)
    pons_l = wb[:, inds["ponsmotor"]].mean(axis=1)
    if bg_y.shape[1] >= 7:
        stn_l, gpe_l, snr_l = bg_y[:, 5, :].mean(axis=1), bg_y[:, 4, :].mean(axis=1), bg_y[:, 6, :].mean(axis=1)
    else:
        stn_l = wb[:, inds["stn"]].mean(axis=1)
        gpe_l = wb[:, inds["pallidum"]].mean(axis=1)
        snr_l = wb[:, inds["snr"]].mean(axis=1)
    if cb_y.shape[1] >= 6:
        pc_l, dcn_l = cb_y[:, 3, :].mean(axis=1), cb_y[:, 4, :].mean(axis=1)
    else:
        pc_l = wb[:, inds["cereb_crtx"]].mean(axis=1)
        dcn_l = wb[:, inds["cereb_nuclei"]].mean(axis=1)
    circuit = np.column_stack([stn_l, gpe_l, snr_l, m1th_l, m1_l, pons_l, pc_l, dcn_l])
    return {"t": t, "wb": wb, "bg": bg_y, "cb": cb_y, "circuit": circuit}


# ---------------------------------------------------------------------------
# 3. Spectral Decomposition (Morlet CWT + 1/f Aperiodic Removal) & Statistics
# ---------------------------------------------------------------------------


def cwt_psd_morlet(
    y: np.ndarray,
    fs: float = 1000.0,
    fmin: float = 0.5,
    fmax: float = 60.0,
    n_freqs: int = 120,
    w0: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast FFT-based Morlet CWT time-averaged PSD with ``/f`` normalization."""
    x = np.asarray(y, dtype=np.float64)
    x = x - np.mean(x)
    n = len(x)
    freqs = np.linspace(fmin, fmax, n_freqs)
    fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    x_fft = np.fft.rfft(x)
    sigma_f = freqs / w0
    # Vectorized frequency-domain Gaussian wavelets (exact Morlet envelope)
    g = np.exp(-0.5 * ((fft_freqs[None, :] - freqs[:, None]) / sigma_f[:, None]) ** 2)
    cwt_f = x_fft[None, :] * g
    # Parseval average power across time
    psd = np.sum(np.abs(cwt_f) ** 2, axis=1) / max(n * n, 1)
    psd = psd / np.maximum(freqs, 1e-12)
    return freqs, np.clip(psd, 1e-24, None)


def decompose_periodic_aperiodic(
    freqs: np.ndarray, psd_lin: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass fixed-aperiodic ``1/f`` decomposition (FOOOF-equivalent, pure NumPy)."""
    log_f = np.log10(np.maximum(freqs, 1e-6))
    log_p = np.log10(np.clip(psd_lin, 1e-24, None))
    # Pass 1: robust initial line fit (constrained to non-positive 1/f slope: coef[1] >= 0)
    design = np.column_stack([np.ones_like(log_f), -log_f])
    coef1, *_ = np.linalg.lstsq(design, log_p, rcond=None)
    if coef1[1] < 0.0:
        coef1 = np.array([float(np.mean(log_p)), 0.0], dtype=np.float64)
    resid1 = log_p - design @ coef1
    std1 = float(np.std(resid1)) + 1e-12
    keep = resid1 < 1.2 * std1
    if int(keep.sum()) >= 10:
        coef, *_ = np.linalg.lstsq(design[keep], log_p[keep], rcond=None)
        if coef[1] < 0.0:
            coef = np.array([float(np.mean(log_p[keep])), 0.0], dtype=np.float64)
    else:
        coef = coef1
    ap_log = design @ coef
    per_log = log_p - ap_log
    return log_p, ap_log, per_log


def compute_band_powers(
    wb: np.ndarray, fs: float = 1000.0
) -> Dict[str, np.ndarray]:
    """Compute CWT + periodic (``10**per_log``) and total band powers across all 212 ROIs."""
    n_roi = wb.shape[1]
    freqs = np.linspace(0.5, 60.0, 120)
    tot_spec = np.zeros((n_roi, len(freqs)), dtype=np.float64)
    per_spec = np.zeros((n_roi, len(freqs)), dtype=np.float64)
    per_band = {b: np.zeros(n_roi, dtype=np.float64) for b in BAND_ORDER}
    tot_band = {b: np.zeros(n_roi, dtype=np.float64) for b in BAND_ORDER}
    for r in range(n_roi):
        f, p_lin = cwt_psd_morlet(wb[:, r], fs=fs, fmin=0.5, fmax=60.0, n_freqs=len(freqs))
        tot_l, _, per_l = decompose_periodic_aperiodic(f, p_lin)
        tot_spec[r] = tot_l
        per_spec[r] = per_l
        p_per_lin = 10.0 ** per_l  # PSD / aperiodic ratio (matches analyse.py:251)
        p_tot_lin = 10.0 ** tot_l
        for b in BAND_ORDER:
            lo, hi = EEG_BANDS[b]
            m = (f >= lo) & (f <= hi)
            per_band[b][r] = float(np.trapezoid(p_per_lin[m], f[m]))
            tot_band[b][r] = float(np.trapezoid(p_tot_lin[m], f[m]))
    return {
        "freqs": freqs,
        "tot_log": tot_spec,
        "per_log": per_spec,
        "periodic_band": per_band,
        "total_band": tot_band,
    }


def compute_beta_connectivity(circuit: np.ndarray, fs: float = 1000.0) -> Dict[str, np.ndarray]:
    """Compute 8x8 Beta (10-30 Hz) coherence, PLV (via ``tvb.analyzers``), and STN phase lags."""
    n_ch = circuit.shape[1]
    plv = compute_plv(circuit, fs=fs, band=(10.0, 30.0), order=4)
    sos = signal.butter(4, [10.0, 30.0], btype="bandpass", fs=fs, output="sos")
    sig_b = signal.sosfiltfilt(sos, circuit - circuit.mean(axis=0, keepdims=True), axis=0)
    phase = np.angle(signal.hilbert(sig_b, axis=0))
    coh = np.zeros((n_ch, n_ch), dtype=np.float64)
    for i in range(n_ch):
        for j in range(n_ch):
            f, c = signal.coherence(circuit[:, i], circuit[:, j], fs=fs, nperseg=min(512, len(circuit)))
            m = (f >= 10.0) & (f <= 30.0)
            coh[i, j] = float(np.mean(c[m])) if np.any(m) else 0.0
    # STN-referenced circular mean phase lag (degrees)
    dphi_stn = np.angle(np.mean(np.exp(1j * (phase - phase[:, [0]])), axis=0))
    phase_deg = np.degrees(dphi_stn)
    return {"plv": plv, "coh": coh, "phase_lag_deg": phase_deg}


def fdr_bh(pvals: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment without statsmodels."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, dtype=np.float64)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = min(prev, ranked[i] * n / float(i + 1))
        adj[i] = val
        prev = val
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def p_to_stars(pval: float) -> str:
    """Map p-value to Gambosi et al. significance stars."""
    if not np.isfinite(pval):
        return ""
    for thr, label in STAR_THRESHOLDS:
        if pval < thr:
            return label
    return ""


def _run_condition(
    conn: Dict[str, object],
    dopa_depl: float,
    bg_conn: bool,
    connect_snr_thal: bool,
    connect_dcn_thal: bool,
    n_trials: int,
    sim_length_ms: float,
    transient_ms: float,
    base_seed: int,
) -> Dict[str, object]:
    """Run ``n_trials`` stochastic simulations for one structural/dopamine condition."""
    trials = []
    for k in range(n_trials):
        tr = _simulate_single_trial(
            conn,
            dopa_depl=dopa_depl,
            bg_conn=bg_conn,
            connect_snr_thal=connect_snr_thal,
            connect_dcn_thal=connect_dcn_thal,
            sim_length_ms=sim_length_ms,
            transient_ms=transient_ms,
            seed=base_seed + 17 * k,
        )
        tr["spec"] = compute_band_powers(tr["wb"], fs=1000.0)
        tr["conn"] = compute_beta_connectivity(tr["circuit"], fs=1000.0)
        trials.append(tr)
    return {
        "dopa_depl": dopa_depl,
        "bg_conn": bg_conn,
        "connect_snr_thal": connect_snr_thal,
        "connect_dcn_thal": connect_dcn_thal,
        "trials": trials,
    }


def _warm_expr_models() -> None:
    """Register all 4 custom ExprVm models once on the main thread before spawning workers."""
    try:
        from tvb.simulator.backend.cpp import expr_compiler
    except Exception:
        return
    for m in (
        GriffithsCorticalWCExpr(),
        GriffithsThalamicWCExpr(),
        BasalGangliaDopamineMFExpr(),
        CerebellarMicrozoneMFExpr(),
    ):
        m.configure()
        expr_compiler.ensure_custom_expr_model(m)


def _run_single_trial_worker(
    task: Tuple[str, float, bool, bool, bool, float, float, int],
    conn: Dict[str, object],
) -> Tuple[str, Dict[str, object]]:
    """Thread-pool worker running one stochastic C++ mosaic trial + spectral/PLV analysis."""
    cond_key, dopa_depl, bg_conn, connect_snr_thal, connect_dcn_thal, sim_length_ms, transient_ms, seed = task
    tr = _simulate_single_trial(
        conn,
        dopa_depl=dopa_depl,
        bg_conn=bg_conn,
        connect_snr_thal=connect_snr_thal,
        connect_dcn_thal=connect_dcn_thal,
        sim_length_ms=sim_length_ms,
        transient_ms=transient_ms,
        seed=seed,
    )
    tr["spec"] = compute_band_powers(tr["wb"], fs=1000.0)
    tr["conn"] = compute_beta_connectivity(tr["circuit"], fs=1000.0)
    return cond_key, tr


def run_gambosi2026_study(
    conn: Dict[str, object] | None = None,
    n_trials: int = 9,
    sim_length_ms: float = 2500.0,
    transient_ms: float = 500.0,
    base_seed: int = 42,
    max_workers: int | None = None,
    include_parity: bool = False,
) -> Dict[str, object]:
    """Run the full intact DA-depletion sweep and virtual loop ablation suite.

    Uses a GIL-free thread pool across all unique ``(condition, trial)`` jobs
    so 9 conditions × 9 trials run concurrently over C++ kernels while
    preserving exact deterministic per-trial seeds and ordering.
    """
    if conn is None:
        conn = load_gambosi2026_mouse_connectome()

    cond_specs: List[Tuple[str, float, bool, bool, bool, int]] = [
        (f"intact_{d:.1f}", d, True, True, True, base_seed + 1000 * idx)
        for idx, d in enumerate(DOPA_LEVELS)
    ] + [
        ("all_ablated", 0.8, False, True, True, base_seed + 5000),
        ("snr_ablated", 0.8, True, False, True, base_seed + 6000),
        ("dcn_ablated", 0.8, True, True, False, base_seed + 7000),
        ("disconn_physio", 0.0, False, True, True, base_seed + 8000),
    ]
    tasks = [
        (ckey, d, bg, snr, dcn, sim_length_ms, transient_ms, s0 + 17 * k)
        for ckey, d, bg, snr, dcn, s0 in cond_specs
        for k in range(n_trials)
    ]

    if max_workers is None:
        n_cpu = os.cpu_count() or 1
        max_workers = min(16, n_cpu, len(tasks))

    grouped: Dict[str, List[Dict[str, object]]] = {ckey: [] for ckey, *_ in cond_specs}
    if max_workers > 1 and len(tasks) > 1:
        _warm_expr_models()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for ckey, tr in ex.map(lambda t: _run_single_trial_worker(t, conn), tasks):
                grouped[ckey].append(tr)
    else:
        for ckey, d, bg, snr, dcn, s0 in cond_specs:
            cond = _run_condition(conn, d, bg, snr, dcn, n_trials, sim_length_ms, transient_ms, s0)
            grouped[ckey] = cond["trials"]

    def _pack(ckey: str, d: float, bg: bool, snr: bool, dcn: bool) -> Dict[str, object]:
        return {
            "dopa_depl": d,
            "bg_conn": bg,
            "connect_snr_thal": snr,
            "connect_dcn_thal": dcn,
            "trials": grouped[ckey],
        }

    spec_map = {ckey: _pack(ckey, d, bg, snr, dcn) for ckey, d, bg, snr, dcn, _ in cond_specs}
    intact: Dict[float, Dict[str, object]] = {d: spec_map[f"intact_{d:.1f}"] for d in DOPA_LEVELS}
    all_ablated = spec_map["all_ablated"]
    ablations = {
        "Physio Intact": intact[0.0],
        "PD Intact": intact[0.8],
        "All Cortical→BG/CB\nAblated": all_ablated,
        "PD SNr→Thal\nAblated": spec_map["snr_ablated"],
        "PD DCN→Thal\nAblated": spec_map["dcn_ablated"],
    }
    res: Dict[str, object] = {
        "conn": conn,
        "intact": intact,
        "ablations": ablations,
        "disconn_physio": spec_map["disconn_physio"],
        "disconn_pd": all_ablated,
    }
    if include_parity:
        res["parity"] = verify_exprvm_parity()
    return res


def _group_band_samples(
    cond: Dict[str, object], conn: Dict[str, object], group: str, band: str, kind: str = "periodic_band"
) -> np.ndarray:
    """Return per-trial mean band power for a bilateral macro-area group."""
    ids = conn["group_ids_bilateral"][group]
    return np.array([float(tr["spec"][kind][band][ids].mean()) for tr in cond["trials"]], dtype=np.float64)


def _group_spec_mean(
    cond: Dict[str, object], conn: Dict[str, object], group: str, key: str = "tot_log"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mean and SEM spectrum across trials for a bilateral macro-area group."""
    ids = conn["group_ids_bilateral"][group]
    freqs = cond["trials"][0]["spec"]["freqs"]
    arr = np.array([tr["spec"][key][ids].mean(axis=0) for tr in cond["trials"]], dtype=np.float64)
    sem = arr.std(axis=0, ddof=1) / math.sqrt(len(arr)) if len(arr) > 1 else np.zeros_like(freqs)
    return freqs, arr.mean(axis=0), sem


def summarize_metrics(study: Dict[str, object]) -> Dict[str, object]:
    """Compute concise summary statistics across DA levels and virtual ablations."""
    conn = study["conn"]
    intact = study["intact"]
    beta_delta = {}
    for g in KEY_GROUPS:
        b0 = _group_band_samples(intact[0.0], conn, g, "Beta")
        b8 = _group_band_samples(intact[0.8], conn, g, "Beta")
        beta_delta[g] = float((b8.mean() - b0.mean()) / max(b0.mean(), 1e-12) * 100.0)
    plv_0 = float(np.mean([tr["conn"]["plv"][0, 4] for tr in intact[0.0]["trials"]]))
    plv_8 = float(np.mean([tr["conn"]["plv"][0, 4] for tr in intact[0.8]["trials"]]))
    plv_dis = float(np.mean([tr["conn"]["plv"][0, 4] for tr in study["disconn_pd"]["trials"]]))
    return {
        "beta_pct_change_pd_vs_physio": beta_delta,
        "stn_m1_beta_plv": {"physio": plv_0, "pd_intact": plv_8, "pd_fb_ablated": plv_dis},
        "parity": study.get("parity"),
    }


# ---------------------------------------------------------------------------
# 4. Publication-Grade Figure Helpers (matching plot_paper.ipynb aesthetics)
# ---------------------------------------------------------------------------


def _darken_hex(hex_color: str, factor: float = 0.62) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"#{int(r * factor):02x}{int(g * factor):02x}{int(b * factor):02x}"


def _draw_chord_diagram(ax: plt.Axes, conn: Dict[str, object]) -> None:
    """Draw bilateral 28-area circular chord diagram matching ``plot_paper.ipynb``."""
    mat = np.asarray(conn["macro_weights"], dtype=np.float64)
    labels = conn["macro_labels"]
    colors = conn["macro_colors"]
    n = len(labels)
    angles = np.linspace(0.5 * math.pi, -1.5 * math.pi, n, endpoint=False)
    r_node = 1.0
    xs, ys = r_node * np.cos(angles), r_node * np.sin(angles)

    thresh = float(np.percentile(mat[mat > 0], 68)) if np.any(mat > 0) else 0.5
    vmax = float(mat.max()) if mat.max() > 0 else 1.0
    for i in range(n):
        for j in range(i + 1, n):
            w_ij = 0.5 * (mat[i, j] + mat[j, i])
            if w_ij < thresh:
                continue
            alpha = 0.12 + 0.55 * (w_ij - thresh) / max(vmax - thresh, 1e-9)
            lw = 0.35 + 1.8 * (w_ij - thresh) / max(vmax - thresh, 1e-9)
            verts = [(xs[i], ys[i]), (0.0, 0.0), (xs[j], ys[j])]
            path = Path(verts, [Path.MOVETO, Path.CURVE3, Path.CURVE3])
            ax.add_patch(mpatches.PathPatch(path, facecolor="none", edgecolor=colors[i], lw=lw, alpha=alpha))

    for i in range(n):
        ax.add_patch(Circle((xs[i], ys[i]), 0.055, facecolor=colors[i], edgecolor="#222222", lw=0.6, zorder=4))
        ang_deg = math.degrees(angles[i])
        lx, ly = 1.12 * np.cos(angles[i]), 1.12 * np.sin(angles[i])
        rot = ang_deg if -90.0 <= ang_deg <= 90.0 else ang_deg + 180.0
        ha = "left" if -90.0 <= ang_deg <= 90.0 else "right"
        short = labels[i].replace(" Cortex", " Cx").replace(" & Parietal", "/Par").replace("Subcortical", "Subcx")
        ax.text(lx, ly, short, fontsize=5.8, ha=ha, va="center", rotation=rot, rotation_mode="anchor")

    ax.set_xlim(-1.74, 1.74)
    ax.set_ylim(-1.74, 1.74)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 28-Area Bilateral Macro-Connectome", fontsize=10, fontweight="bold", pad=22)


def _draw_circuit_diagram(ax: plt.Axes) -> None:
    """Compact schematic of the 4-subnetwork pure-TVB ``mosaic`` circuit."""
    boxes = [
        (0.06, 0.60, 0.30, 0.26, "#81D29E", "Cortex (124 ROIs)\nGriffithsCorticalWC\n(M1, S1, Pons, ...)", 6.2),
        (0.42, 0.60, 0.30, 0.26, "#EAAEAE", "Thalamus (88 ROIs)\nGriffithsThalamicWC\n(Relay S, RTN R)", 6.2),
        (0.04, 0.13, 0.34, 0.29, "#BACEDF", "Basal Ganglia (2 hemi)\nBasalGangliaDopamineMF\n(FS, M1/D1, M2/D2, GA/GI, ST, SN)", 5.6),
        (0.44, 0.13, 0.33, 0.29, "#D9D97A", "Cerebellum (2 hemi)\nCerebellarMicrozoneMF\n(GrC, GoC, MLI, PC, DCN, IO)", 5.7),
    ]
    for x, y, w, h, col, txt, fsz in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.03",
            facecolor=col, edgecolor="#333333", lw=1.0, alpha=0.88,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fsz, fontweight="bold")

    arrows = [
        ((0.36, 0.76), (0.42, 0.76), "#222222", "-|>"),
        ((0.42, 0.69), (0.36, 0.69), "#222222", "-|>"),
        ((0.19, 0.60), (0.19, 0.42), "#992A2A", "-|>"),
        ((0.35, 0.42), (0.49, 0.60), "#992A2A", "-["),
        ((0.31, 0.60), (0.54, 0.42), "#5B6E2A", "-|>"),
        ((0.61, 0.42), (0.59, 0.60), "#5B6E2A", "-|>"),
    ]
    for p0, p1, col, style in arrows:
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=10, lw=1.4, color=col))
    ax.text(0.05, 0.50, "DA loss\n(bg_conn)", fontsize=5.6, color="#992A2A", ha="left", fontweight="bold")
    ax.text(0.33, 0.535, "SNr⊣Thal", fontsize=5.6, color="#992A2A", ha="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    ax.text(0.64, 0.50, "DCN→Thal", fontsize=5.6, color="#5B6E2A", ha="left", fontweight="bold")
    ax.text(0.86, 0.50, "Zero NEST\n100% C++\nExprVm +\nmosaic", fontsize=6.6, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#f4f4f4", edgecolor="#888888", lw=0.8))
    ax.set_xlim(0.0, 0.99)
    ax.set_ylim(0.05, 0.94)
    ax.axis("off")
    ax.set_title("(c) Pure-TVB mosaic 4-Subnetwork Circuit", fontsize=10, fontweight="bold", pad=6)


def plot_fig1_mouse_connectome_and_mosaic_circuit(
    study: Dict[str, object], save_path: str | None = None
) -> plt.Figure:
    """Fig. 1: Allen Mouse connectome, 28-area chord, mosaic circuit, and Physio vs PD traces."""
    conn = study["conn"]
    fig = plt.figure(figsize=(14.5, 9.2), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.08], height_ratios=[1.0, 1.0], wspace=0.24, hspace=0.30)

    # (a) 212x212 Allen Mouse connectome
    ax_a = fig.add_subplot(gs[0, 0])
    im = ax_a.imshow(conn["weights"], cmap="viridis", aspect="equal", interpolation="nearest", vmin=0.0, vmax=1.0)
    ax_a.axhline(105.5, color="white", lw=0.7, ls="--", alpha=0.8)
    ax_a.axvline(105.5, color="white", lw=0.7, ls="--", alpha=0.8)
    ax_a.set_xticks([53, 159])
    ax_a.set_xticklabels(["Right (0-105)", "Left (106-211)"], fontsize=8)
    ax_a.set_yticks([53, 159])
    ax_a.set_yticklabels(["Right", "Left"], fontsize=8)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.044, pad=0.03)
    cbar.set_label("Log-norm weight", fontsize=8)
    ax_a.set_title("(a) Allen Mouse 212-ROI Connectome", fontsize=10, fontweight="bold", pad=6)

    # (b) 28-area bilateral chord diagram
    ax_b = fig.add_subplot(gs[0, 1])
    _draw_chord_diagram(ax_b, conn)

    # (c) 4-subnetwork mosaic circuit
    ax_c = fig.add_subplot(gs[1, 0])
    _draw_circuit_diagram(ax_c)

    # (d) Example time series (Physio vs PD) across 5 key circuit nodes
    ax_d = fig.add_subplot(gs[1, 1])
    tr0 = study["intact"][0.0]["trials"][0]
    tr8 = study["intact"][0.8]["trials"][0]
    t = tr0["t"] - tr0["t"][0]
    sl = t <= 600.0
    show_idx = [4, 3, 0, 1, 7]  # M1, M1-Thal, STN, GPe-TI, DCN
    show_names = ["Motor Cx (M1)", "M1-Thal", "STN", "GPe-TI", "Cereb. DCN"]
    for row, (ci, lbl) in enumerate(zip(show_idx, show_names)):
        offset = (len(show_idx) - 1 - row) * 2.4
        s0 = tr0["circuit"][sl, ci]
        s8 = tr8["circuit"][sl, ci]
        # Normalize by PD scale so amplitude growth is clearly visible
        scale = max(np.std(s8), np.std(s0), 1e-6) * 2.1
        s0_p = (s0 - s0.mean()) / scale
        s8_p = (s8 - s8.mean()) / scale
        ax_d.plot(t[sl], s0_p + offset, color="#3b73a5", lw=1.1, label="Physio (0.0)" if row == 0 else None)
        ax_d.plot(t[sl], s8_p + offset, color="#b83227", lw=1.2, alpha=0.9, label="PD (0.8)" if row == 0 else None)
        ax_d.text(-8.0, offset, lbl, fontsize=8, ha="right", va="center", fontweight="bold")
    ax_d.set_xlim(-120.0, 610.0)
    ax_d.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax_d.set_ylim(-1.6, len(show_idx) * 2.4 - 0.1)
    ax_d.set_yticks([])
    ax_d.set_xlabel("Time post-transient (ms)", fontsize=9)
    ax_d.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8, frameon=True, ncol=2)
    ax_d.text(
        0.0, 1.015, "Scaled by 2.1× max(σ_PD, σ_Physio) per node",
        transform=ax_d.transAxes, fontsize=7.0, color="#555555", va="bottom", ha="left",
    )
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.spines["left"].set_visible(False)
    ax_d.set_title("(d) Emergent Beta Oscillations: Physio vs. PD (dopa = 0.8)", fontsize=10, fontweight="bold", pad=28)

    fig.suptitle(
        "Gambosi et al. (2026) — Pure-TVB Allen Mouse Model (ExprVm + mosaic, Zero NEST)",
        fontsize=12.5, fontweight="bold", y=0.97,
    )
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)
    return fig


def _mw_p_min(n_trials: int) -> float:
    """Minimum achievable two-sided Mann-Whitney U p-value for balanced n vs n."""
    return 2.0 / math.comb(2 * n_trials, n_trials) if n_trials > 0 else 1.0


def _collect_band_tests(
    c0: Dict[str, object], c8: Dict[str, object], conn: Dict[str, object], groups: Sequence[str]
) -> Tuple[Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]], Dict[str, np.ndarray]]:
    """Run Mann-Whitney U across all (group, band) pairs and apply global BH-FDR."""
    raw_p: List[float] = []
    cache: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
    for grp in groups:
        d0_list, d8_list = [], []
        for b in BAND_ORDER:
            v0 = _group_band_samples(c0, conn, grp, b)
            v8 = _group_band_samples(c8, conn, grp, b)
            d0_list.append(v0)
            d8_list.append(v8)
            _, pv = stats.mannwhitneyu(v0, v8, alternative="two-sided", method="exact")
            raw_p.append(float(pv))
        cache[grp] = (d0_list, d8_list)
    adj_all = fdr_bh(raw_p)
    adj_map = {grp: adj_all[i * len(BAND_ORDER) : (i + 1) * len(BAND_ORDER)] for i, grp in enumerate(groups)}
    return cache, adj_map


def _plot_band_bars_panel(
    ax: plt.Axes,
    data_0: List[np.ndarray],
    data_8: List[np.ndarray],
    p_adj: np.ndarray,
    base_col: str,
    title: str,
    show_legend: bool = True,
) -> None:
    """Draw paired log-scale periodic band-power bars with SEM and global-FDR stars."""
    pd_col = _darken_hex(base_col, 0.58)
    xs = np.arange(len(BAND_ORDER))
    m0 = np.array([float(np.mean(v)) for v in data_0])
    m8 = np.array([float(np.mean(v)) for v in data_8])
    s0 = np.array([float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0 for v in data_0])
    s8 = np.array([float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0 for v in data_8])
    ax.bar(xs - 0.19, m0, width=0.35, yerr=s0, capsize=2.0, color=base_col, edgecolor="#333333", lw=0.7)
    ax.bar(xs + 0.19, m8, width=0.35, yerr=s8, capsize=2.0, color=pd_col, edgecolor="#222222", lw=0.7)
    ax.set_yscale("log")
    for j in range(len(BAND_ORDER)):
        ymax = max(m0[j] + s0[j], m8[j] + s8[j])
        rel_diff = abs(m8[j] - m0[j]) / max(m0[j], 1e-12)
        star = p_to_stars(float(p_adj[j])) if rel_diff >= 0.05 else ""
        if star:
            ax.text(xs[j], ymax * 1.25, star, ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    y_hi = max(float(np.max(m0 + s0)), float(np.max(m8 + s8))) * 3.8
    y_lo = max(1e-4, min(float(np.min(m0)), float(np.min(m8))) * 0.45)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xticks(xs)
    ax.set_xticklabels(BAND_ORDER, fontsize=8.5)
    ax.set_ylabel("Periodic ratio power (log)", fontsize=8.0)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    if show_legend:
        ax.legend(
            handles=[mpatches.Patch(color=base_col, label="Physio"), mpatches.Patch(color=pd_col, label="PD (0.8)")],
            fontsize=7.2, frameon=True, loc="upper left",
        )


def plot_fig2_multiband_dysregulation(
    study: Dict[str, object], save_path: str | None = None
) -> plt.Figure:
    """Fig. 2: Spectra & Physio vs PD multi-band periodic power (Main Result 1)."""
    conn = study["conn"]
    c0, c8 = study["intact"][0.0], study["intact"][0.8]
    colors = conn["macro_base_colors"]
    n_tr = len(c0["trials"])
    cache, adj_map = _collect_band_tests(c0, c8, conn, KEY_GROUPS)

    fig = plt.figure(figsize=(15.4, 10.6), dpi=150)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.0, 1.0], hspace=0.40, wspace=0.28)
    for col, grp in enumerate(("STN", "Motor Cortex", "Cerebellum")):
        ax = fig.add_subplot(gs[0, col])
        f, m0, s0 = _group_spec_mean(c0, conn, grp, key="per_log")
        _, m8, s8 = _group_spec_mean(c8, conn, grp, key="per_log")
        ax.axvspan(10.0, 30.0, color="#f4d6d6", alpha=0.45, label="Beta (10-30 Hz)")
        ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
        ax.plot(f, m0, color="#3b73a5", lw=1.8, label="Physio (0.0)")
        ax.fill_between(f, m0 - s0, m0 + s0, color="#3b73a5", alpha=0.18)
        ax.plot(f, m8, color="#992A2A", lw=2.0, label="PD (0.8)")
        ax.fill_between(f, m8 - s8, m8 + s8, color="#992A2A", alpha=0.20)
        ax.set_title(f"({chr(97 + col)}) {grp} — Periodic PSD", fontsize=10, fontweight="bold")
        ax.set_xlabel("Frequency (Hz)", fontsize=8.5)
        ax.set_ylabel("log10(PSD / aperiodic)", fontsize=8.5)
        ax.set_xlim(0.5, 60.0)
        ax.grid(alpha=0.25)
        if col == 0:
            ax.legend(fontsize=7.5, frameon=True, loc="upper right")

    for idx, grp in enumerate(KEY_GROUPS):
        r, c = 1 + idx // 3, idx % 3
        ax = fig.add_subplot(gs[r, c])
        d0_l, d8_l = cache[grp]
        _plot_band_bars_panel(ax, d0_l, d8_l, adj_map[grp], colors[grp], f"({chr(100 + idx)}) {grp}")

    fig.suptitle(
        f"Gambosi et al. (2026) Fig. 2 — Brain-Wide Beta Hypersynchrony & Multi-Band Dysregulation\n"
        f"(Global BH-FDR across 24 tests, stars require |Δ|≥5%; independent seeds, n={n_tr}/group, p_min={_mw_p_min(n_tr):.2e})",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)
    return fig


def _plot_severity_panel(
    ax: plt.Axes,
    intact: Dict[float, Dict[str, object]],
    conn: Dict[str, object],
    grp: str,
    panel_idx: int,
    col: str,
    p_adj_row: np.ndarray,
) -> None:
    """Plot Δ% Beta vs. numeric dopamine depletion severity for one macro-area group."""
    b0 = _group_band_samples(intact[0.0], conn, grp, "Beta")
    b0_mean = max(float(b0.mean()), 1e-12)
    means, cis = [], []
    for d in DOPA_LEVELS:
        bd = _group_band_samples(intact[d], conn, grp, "Beta")
        dpct = (bd - b0_mean) / b0_mean * 100.0
        means.append(float(dpct.mean()))
        se = float(dpct.std(ddof=1) / math.sqrt(len(dpct))) if len(dpct) > 1 else 0.0
        cis.append(1.96 * se)
    xs = np.asarray(DOPA_LEVELS, dtype=np.float64)
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.axhspan(-10.0, 10.0, color="#e2e8f0", alpha=0.28, zorder=0)
    ax.errorbar(xs, means, yerr=cis, color=col, marker="o", ms=5.5, lw=1.8, capsize=3.5)
    ax.set_yscale("symlog", linthresh=10.0)
    hi_all = max(m + c for m, c in zip(means, cis))
    lo_all = min(m - c for m, c in zip(means, cis))
    y_lo = min(-15.0, lo_all * 1.4)
    y_hi = max(80.0, hi_all * 2.2)
    ax.set_ylim(y_lo, y_hi)
    cand_ticks = [-100, -50, -10, 0, 10, 50, 100, 1000, 10000]
    ticks = [t for t in cand_ticks if y_lo <= t <= y_hi]
    if ticks:
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:d}" for t in ticks], fontsize=7.6)
    ax.text(0.02, 0.03, "shaded: linear [−10, +10]%", transform=ax.transAxes, fontsize=6.2, color="#475569", va="bottom")
    for j, (m, ci, pv) in enumerate(zip(means, cis, p_adj_row)):
        star = p_to_stars(float(pv)) if abs(m) >= 5.0 else ""
        if star:
            y_txt = max(m + ci, 5.0) * 1.35 if (m + ci) > 10.0 else (m + ci + 4.0)
            ax.text(xs[j], y_txt, star, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{d:.1f}" for d in DOPA_LEVELS], fontsize=7.6)
    ax.set_xlim(-0.05, 0.86)
    ax.set_xlabel("DA depletion (numeric)", fontsize=8.5)
    ax.set_ylabel("Δ% Beta (linear <10, log ≥10)", fontsize=8.2)
    ax.set_title(f"({chr(97 + panel_idx)}) {grp}", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.25)


def _circular_sem_deg(lags_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute circular mean and circular SEM (degrees) across trials (axis 0)."""
    rad = np.radians(lags_deg)
    z = np.mean(np.exp(1j * rad), axis=0)
    mean_deg = np.degrees(np.angle(z))
    r = np.clip(np.abs(z), 1e-6, 1.0)
    n = max(lags_deg.shape[0], 1)
    csd_rad = np.sqrt(np.maximum(-2.0 * np.log(r), 0.0))
    sem_deg = np.degrees(csd_rad / math.sqrt(n))
    return mean_deg, sem_deg


def plot_fig3_severity_progression_and_resonance(
    study: Dict[str, object], save_path: str | None = None
) -> plt.Figure:
    """Fig. 3: Delta-% Beta vs DA depletion severity, Beta PLV matrix, and phase lags."""
    conn = study["conn"]
    intact = study["intact"]
    colors = conn["macro_base_colors"]
    n_tr = len(intact[0.0]["trials"])

    raw_p = []
    for grp in KEY_GROUPS:
        b0 = _group_band_samples(intact[0.0], conn, grp, "Beta")
        for d in DOPA_LEVELS[1:]:
            bd = _group_band_samples(intact[d], conn, grp, "Beta")
            _, pv = stats.mannwhitneyu(b0, bd, alternative="two-sided", method="exact")
            raw_p.append(float(pv))
    adj_all = fdr_bh(raw_p)
    adj_rows = {
        grp: np.concatenate([[1.0], adj_all[i * 4 : (i + 1) * 4]]) for i, grp in enumerate(KEY_GROUPS)
    }

    fig = plt.figure(figsize=(15.6, 10.2), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.15], hspace=0.40, wspace=0.42)

    positions = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    for idx, (grp, (r, c)) in enumerate(zip(KEY_GROUPS, positions)):
        ax = fig.add_subplot(gs[r, c])
        _plot_severity_panel(ax, intact, conn, grp, idx, _darken_hex(colors[grp], 0.72), adj_rows[grp])

    # (g) Beta PLV difference matrix (PD - Physio) across 8 circuit nodes
    ax_g = fig.add_subplot(gs[1, 2])
    plv_0 = np.mean([tr["conn"]["plv"] for tr in intact[0.0]["trials"]], axis=0)
    plv_8 = np.mean([tr["conn"]["plv"] for tr in intact[0.8]["trials"]], axis=0)
    diff = plv_8 - plv_0
    if float(diff.min()) >= -0.05:
        vmax = max(float(diff.max()), 0.1)
        im = ax_g.imshow(np.clip(diff, 0.0, None), cmap="YlOrRd", vmin=0.0, vmax=vmax, aspect="equal")
        thresh_txt = 0.58 * vmax
        for ri in range(diff.shape[0]):
            for ci in range(diff.shape[1]):
                if ri == ci:
                    continue
                val = float(diff[ri, ci])
                ax_g.text(ci, ri, f"{val:.2f}", ha="center", va="center", fontsize=4.8,
                          color="white" if val > thresh_txt else "#1f2937")
        cbar_lbl = "Δ Beta PLV (≥ 0)"
    else:
        vabs = max(float(np.abs(diff).max()), 0.1)
        im = ax_g.imshow(diff, cmap="RdBu_r", vmin=-vabs, vmax=vabs, aspect="equal")
        cbar_lbl = "Δ Beta PLV"
    ax_g.set_xticks(range(len(CIRCUIT_NODE_LABELS)))
    ax_g.set_xticklabels(CIRCUIT_NODE_LABELS, rotation=45, ha="right", fontsize=6.8)
    ax_g.set_yticks(range(len(CIRCUIT_NODE_LABELS)))
    ax_g.set_yticklabels(CIRCUIT_NODE_LABELS, fontsize=6.8)
    cbar = fig.colorbar(im, ax=ax_g, orientation="horizontal", fraction=0.052, pad=0.26)
    cbar.set_label(cbar_lbl, fontsize=8.0)
    ax_g.set_title("(g) Δ Beta PLV (PD - Physio)", fontsize=9.8, fontweight="bold")

    # (h) STN-referenced beta phase lag propagation in PD with circular SEM
    ax_h = fig.add_subplot(gs[1, 3])
    lags = np.array([tr["conn"]["phase_lag_deg"] for tr in intact[0.8]["trials"]], dtype=np.float64)
    mean_lag, sem_lag = _circular_sem_deg(lags)
    xs = np.arange(len(CIRCUIT_NODE_LABELS))
    bar_cols = ["#992A2A", "#6C8EAD", "#4A708B", "#EAAEAE", "#81D29E", "#F4C8B0", "#D9D97A", "#B8B84E"]
    ax_h.axhline(0.0, color="#333333", lw=0.8)
    ax_h.bar(xs, mean_lag, yerr=sem_lag, capsize=2.8, color=bar_cols, edgecolor="#333333", lw=0.7)
    ax_h.set_xticks(xs)
    ax_h.set_xticklabels(CIRCUIT_NODE_LABELS, rotation=45, ha="right", fontsize=6.8)
    ax_h.set_ylabel("Phase vs. STN (deg ± circ. SEM)", fontsize=8.0)
    ax_h.set_ylim(-185.0, 185.0)
    ax_h.grid(axis="y", alpha=0.25)
    ax_h.set_title("(h) PD Beta Phase Lag vs. STN", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        f"Gambosi et al. (2026) Fig. 3 — Dopamine-Depletion Severity & Cortico-Subcortical Beta Resonance\n"
        f"(Global BH-FDR across 24 tests, stars require |Δ%|≥5%; independent seeds, n={n_tr}/level, p_min={_mw_p_min(n_tr):.2e})",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)
    return fig


def plot_fig4_virtual_loop_ablations(
    study: Dict[str, object], save_path: str | None = None
) -> plt.Figure:
    """Fig. 4: Virtual loop ablations prove closed-loop resonance (Main Result 3)."""
    conn = study["conn"]
    colors = conn["macro_base_colors"]
    d0, d8 = study["disconn_physio"], study["disconn_pd"]
    ablations = study["ablations"]
    n_tr = len(d0["trials"])
    ab_groups = ("Motor Cortex", "Thalamus", "Cerebellum")
    cache, adj_map = _collect_band_tests(d0, d8, conn, ab_groups)

    fig = plt.figure(figsize=(15.4, 9.6), dpi=150)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.28)

    for col, grp in enumerate(ab_groups):
        ax = fig.add_subplot(gs[0, col])
        d0_l, d8_l = cache[grp]
        _plot_band_bars_panel(
            ax, d0_l, d8_l, adj_map[grp], colors[grp],
            f"({chr(97 + col)}) All Cortical→BG/CB Ablated: {grp}",
            show_legend=(col == 0),
        )

    # Bottom-left (span 2 cols): Periodic Beta power across all 5 ablation conditions
    ax_d = fig.add_subplot(gs[1, :2])
    cond_names = list(ablations.keys())
    grp_list = ("STN", "Thalamus", "Motor Cortex", "Cerebellum")
    x = np.arange(len(cond_names))
    bw = 0.19
    for k, grp in enumerate(grp_list):
        means, sems = [], []
        b_ref = max(float(_group_band_samples(ablations["Physio Intact"], conn, grp, "Beta").mean()), 1e-12)
        for cname in cond_names:
            vals = _group_band_samples(ablations[cname], conn, grp, "Beta") / b_ref
            means.append(float(vals.mean()))
            sems.append(float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        col = _darken_hex(colors[grp], 0.85)
        ax_d.bar(x + (k - 1.5) * bw, means, width=bw, yerr=sems, color=col,
                 edgecolor="#222222", lw=0.7, capsize=2.5, label=grp)
    ax_d.axhline(1.0, color="#444444", lw=0.9, ls="--", label="Physio baseline")
    ax_d.set_yscale("log")
    all_vals = []
    for grp in grp_list:
        b_ref = max(float(_group_band_samples(ablations["Physio Intact"], conn, grp, "Beta").mean()), 1e-12)
        for cname in cond_names:
            vals = _group_band_samples(ablations[cname], conn, grp, "Beta") / b_ref
            all_vals.append(float(vals.mean()))
    y_lo = max(0.12, min(all_vals) * 0.65)
    y_hi = max(10.0, max(all_vals) * 2.2)
    ax_d.set_ylim(y_lo, y_hi)
    cand_ticks = [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 100.0, 300.0]
    ticks = [t for t in cand_ticks if y_lo <= t <= y_hi]
    if ticks:
        ax_d.set_yticks(ticks)
        ax_d.set_yticklabels([f"{t:g}×" for t in ticks], fontsize=8.2)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(cond_names, fontsize=8.2)
    ax_d.set_ylabel("Beta power (× Physio Intact, log)", fontsize=9.0)
    ax_d.set_title("(d) Beta Amplification Requires Intact Cortico-Subcortical Loops", fontsize=10.2, fontweight="bold")
    ax_d.legend(fontsize=7.8, frameon=True, ncol=5, loc="upper center")
    ax_d.grid(axis="y", alpha=0.25)

    # Bottom-right: STN <-> Motor Cortex Beta PLV across all 5 conditions
    ax_e = fig.add_subplot(gs[1, 2])
    plv_m, plv_s = [], []
    for cname in cond_names:
        vals = np.array([tr["conn"]["plv"][0, 4] for tr in ablations[cname]["trials"]], dtype=np.float64)
        plv_m.append(float(vals.mean()))
        plv_s.append(float(vals.std(ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
    bar_c = ["#3b73a5", "#992A2A", "#c97a63", "#d49a6a", "#8ba870"]
    ax_e.bar(x, plv_m, yerr=plv_s, color=bar_c, edgecolor="#222222", lw=0.7, capsize=3.0)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([c.replace("\n", " ") for c in cond_names], rotation=28, ha="right", fontsize=7.0)
    ax_e.set_ylabel("STN–M1 Beta PLV (10-30 Hz)", fontsize=8.8)
    ax_e.set_ylim(0.0, 1.08)
    ax_e.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.set_title("(e) STN–M1 Beta Phase-Locking", fontsize=10.0, fontweight="bold")
    ax_e.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Gambosi et al. (2026) Fig. 4 — Virtual Loop Ablations Isolate Closed-Loop Resonance\n"
        f"(Panels a–c: global BH-FDR across 12 tests, stars require |Δ|≥5%; independent seeds, n={n_tr}/group, p_min={_mw_p_min(n_tr):.2e})",
        fontsize=11.4, fontweight="bold", y=0.985,
    )
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)
    return fig
