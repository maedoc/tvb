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
"""Tian et al. (2026) unified TUS-TMS corticothalamic CaDP ExprVm model & mosaic circuit.

Reference:
    Tian, Y., Kadak, K., Kankaria, K., Upasena, R., Murty, V. K., Chen, R., &
    Griffiths, J. D. (2026). Unifying transcranial focused ultrasound and transcranial
    magnetic stimulation effects with calcium-dependent synaptic plasticity theory.
    bioRxiv. https://doi.org/10.64898/2026.07.09.737614
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear

# Empirical MEP benchmarks digitized directly from Fig. 2b-e of Tian et al. (2026).
EMPIRICAL_FIG2C = {
    "cTB-TMS-40s": -31.0,
    "cTB-TMS-80s": 44.0,
    "cTB-TUS-40s": 21.0,
    "cTB-TUS-80s": 39.0,
}
FUNG_FIG2C = {
    "cTB-TMS-40s": -2.5,
    "cTB-TMS-80s": 5.5,
    "cTB-TUS-40s": np.nan,
    "cTB-TUS-80s": np.nan,
}
EMPIRICAL_FIG2E = {
    "2Hz-TUS": 18.0,
    "5Hz(cTB)-TUS": 39.0,
    "10Hz-TUS": 21.0,
    "30Hz-TUS": np.nan,  # Prediction (no empirical data yet)
}

# Natural O(1) units: mV, uM, mV*s; time rates multiplied by 0.001 (s^-1 -> ms^-1).
POP_SPECS = {
    "cortex_e": dict(
        conn=(1.0, 1.0, 1.0),
        nu0=(1.200, -9.839, 9.732),
        numax=(10.0, -100.0, 100.0),
        has_stim=1.0, has_noise=0.0,
        j_exc1=1.0, j_exc3=1.0,
        q_ini=6.985843,
    ),
    "cortex_i": dict(
        conn=(1.0, 1.0, 1.0),
        nu0=(1.532, -9.639, 9.732),
        numax=(10.0, -100.0, 100.0),
        has_stim=0.0, has_noise=0.0,
        j_exc1=1.0, j_exc3=1.0,
        q_ini=6.985843,
    ),
    "thalamus_s": dict(
        conn=(1.0, 1.0, 0.0),
        nu0=(1.135, -1.222, 1.0),
        numax=(10.0, -10.0, 10.0),
        has_stim=0.0, has_noise=1.0,
        j_exc1=1.0, j_exc3=0.0,
        q_ini=5.638257,
    ),
    "thalamus_r": dict(
        conn=(1.0, 0.0, 1.0),
        nu0=(0.143, 1.0, 0.058),
        numax=(10.0, 10.0, 10.0),
        has_stim=0.0, has_noise=0.0,
        j_exc1=1.0, j_exc3=1.0,
        q_ini=15.346630,
    ),
}


def equivalent_tus_amplitude(
    amp_tms: float = 40.0,
    n_m: float = 3.0,
    p_m_s: float = 0.5e-3,
    p_u_s: float = 20e-3,
    q_mod: float = 0.3,
) -> float:
    """Equivalent-energy TUS amplitude ``A_u`` (Eq. 1 of Tian et al., 2026)."""
    return float(amp_tms * np.sqrt((2.0 * n_m * p_m_s) / (p_u_s * (2.0 + q_mod ** 2))))


def omega_ca(
    ca_um: np.ndarray,
    dth: float = 0.200,
    pth: float = 0.336,
    xth: float = 1e-4,
    ltp: float = 0.01,
    ltd: float = 0.05,
    x2: float = 40.0,
    y2: float = 40.0,
    nu0: float = 1.200,
    numax: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(x, y, omega)`` plasticity functions vs ``[Ca2+]`` in uM."""
    yth = xth * (numax - nu0) / nu0
    sig_p = 1.0 / (1.0 + np.exp(-np.clip(x2 * (ca_um - pth), -60.0, 60.0)))
    sig_dy = 1.0 / (1.0 + np.exp(-np.clip(y2 * (ca_um - dth), -60.0, 60.0)))
    sig_py = 1.0 / (1.0 + np.exp(-np.clip(y2 * (ca_um - pth), -60.0, 60.0)))
    x = xth + ltp * sig_p
    y = yth + ltd * (sig_dy - sig_py)
    om = x / (x + y + 1e-18)
    return x, y, om


def _build_state_vars_and_dfuns():
    svs = (
        "V_1", "W_1", "dnutil_1", "dnu_1", "vnu_1", "gNMDA_1", "Ca_1",
        "V_2", "W_2", "dnutil_2", "dnu_2", "vnu_2", "gNMDA_2", "Ca_2",
        "V_3", "W_3", "dnutil_3", "dnu_3", "vnu_3", "gNMDA_3", "Ca_3",
        "Vx", "Wx", "Vw", "Ww", "glu", "phi", "dphi", "t_sec",
    )
    inters = [
        ("ab", "alpha * beta"),
        ("damp", "1.0 / alpha + 1.0 / beta"),
        ("nu_1", "nu0_1 + dnu_1"),
        ("nutil_1", "nu0_1 + dnutil_1"),
        ("nu_2", "nu0_2 + dnu_2"),
        ("nutil_2", "nu0_2 + dnutil_2"),
        ("nu_3", "nu0_3 + dnu_3"),
        ("nutil_3", "nu0_3 + dnutil_3"),
        ("yth_1", "xth * (numax_1 - nu0_1) / nu0_1"),
        ("yth_2", "xth * (numax_2 - nu0_2) / nu0_2"),
        ("yth_3", "xth * (numax_3 - nu0_3) / nu0_3"),
        ("V_soma", "V_1 + V_2 + V_3 + has_stim * Vx + has_noise * Vw"),
        ("Q_soma", "Q_max / (1.0 + exp(-clip((V_soma - theta) / sigma_v, -50.0, 50.0)))"),
        ("B_glu", "1.0 / (1.0 + exp(-clip(B_0 * (glu - glu_0), -50.0, 50.0)))"),
        ("H_soma", "(V_r - V_soma) / (1.0 + exp(-clip(H0 * (V_soma - Mg0), -50.0, 50.0)))"),
        ("onset_ms", "1000.0 * onset_s"),
        ("dur_ms", "1000.0 * dur_s"),
        ("pulse_w_ms", "1000.0 * pulse_w_s"),
        ("ipi_ms", "1000.0 * ipi_s"),
        ("t_prf_ms", "1000.0 / max(prf_hz, 1e-6)"),
        ("t_sin_ms", "1000.0 / max(sin_freq_hz, 1e-6)"),
        ("active_s", "where((t >= onset_ms) and (t < onset_ms + dur_ms), 1.0, 0.0)"),
        ("tau_mod_u_ms", "time_mod(t_prf_ms, onset_ms)"),
        ("sin_phase_ms", "time_mod(t_sin_ms, onset_ms)"),
        ("phi_tus", "where(tau_mod_u_ms < pulse_w_ms, amp_u * (1.0 + q_mod * sin(2.0 * pi * sin_freq_hz * 0.001 * sin_phase_ms)), 0.0)"),
        ("cyc_len_ms", "1000.0 * (itbs_on_s + itbs_off_s)"),
        ("cyc_t_ms", "where(itbs_off_s > 0.0, time_mod(cyc_len_ms, onset_ms), t - onset_ms)"),
        ("in_itbs", "where((itbs_off_s <= 0.0) or (cyc_t_ms < 1000.0 * itbs_on_s), 1.0, 0.0)"),
        ("b_t_ms", "where(itbs_off_s > 0.0, cyc_t_ms - floor(cyc_t_ms / t_prf_ms) * t_prf_ms, time_mod(t_prf_ms, onset_ms))"),
        ("p_idx", "floor(b_t_ms / max(ipi_ms, 1e-3))"),
        ("p_t_ms", "b_t_ms - p_idx * ipi_ms"),
        ("phi_tms", "where((in_itbs > 0.5) and (p_idx < n_burst) and (p_t_ms < pulse_w_ms), amp_m, 0.0)"),
        ("phi_x", "has_stim * active_s * where(stim_mode < 0.5, phi_tus, phi_tms)"),
    ]
    for k, c_name in ((1, "V_1"), (2, "V_2"), (3, "V_3")):
        inters.extend([
            (f"xCa_{k}", f"xth + ltp / (1.0 + exp(-clip(x2 * (Ca_{k} - pth), -50.0, 50.0)))"),
            (f"sd_{k}", f"1.0 / (1.0 + exp(-clip(y2 * (Ca_{k} - dth), -50.0, 50.0)))"),
            (f"sp_{k}", f"1.0 / (1.0 + exp(-clip(y2 * (Ca_{k} - pth), -50.0, 50.0)))"),
            (f"yCa_{k}", f"yth_{k} + ltd * (sd_{k} - sp_{k})"),
            (f"dCa_raw_{k}", f"gNMDA_{k} * B_glu * H_soma - Ca_{k} / t_ca"),
        ])
    dfuns = {}
    for k, c_name in ((1, "phi_1"), (2, "phi_2"), (3, "phi_3")):
        dfuns[f"V_{k}"] = f"0.001 * W_{k}"
        dfuns[f"W_{k}"] = f"0.001 * ab * (conn_{k} * nu_{k} * {c_name} - V_{k} - damp * W_{k})"
        dfuns[f"dnutil_{k}"] = f"0.001 * (xCa_{k} * (numax_{k} - nutil_{k}) - yCa_{k} * nutil_{k})"
        dfuns[f"dnu_{k}"] = f"0.001 * z_rate * vnu_{k}"
        dfuns[f"vnu_{k}"] = f"0.001 * z_rate * (-2.0 * vnu_{k} + (dnutil_{k} - dnu_{k}))"
        dfuns[f"gNMDA_{k}"] = f"0.001 * ((gnmda_0 - gNMDA_{k}) / t_rec - (gNMDA_{k} / t_bcm) * (nutil_{k} / where(abs(nu_{k}) > 1e-9, nu_{k}, 1.0) - 1.0))"
        dfuns[f"Ca_{k}"] = f"0.001 * max(dCa_raw_{k}, -Ca_{k} / 0.0001)"
    dfuns.update({
        "Vx": "0.001 * Wx",
        "Wx": "0.001 * ab * (nu_x * phi_x - Vx - damp * Wx)",
        "Vw": "0.001 * Ww",
        "Ww": "0.001 * ab * (has_noise * nu_noise * noise_mean - Vw - damp * Ww)",
        "glu": "0.001 * (Lambda * (j_exc1 * conn_1 * phi_1 + j_exc3 * conn_3 * phi_3) - glu / t_glu)",
        "phi": "0.001 * dphi",
        "dphi": "0.001 * (-2.0 * gamma_ax * dphi + gamma_ax * gamma_ax * (Q_soma - phi))",
        "t_sec": "0.001",
    })
    return svs, tuple(inters), dfuns


_SVS, _INTERS, _DFUNS = _build_state_vars_and_dfuns()


class CaDPCorticothalamicPopExpr(models.Model):
    """Single corticothalamic population with 3 CaDP-plastic dendritic channels.

    Four instances (`cortex_e`, `cortex_i`, `thalamus_s`, `thalamus_r`) are
    wired via 10 TVB ``mosaic`` ``intra``/``inter`` projections carrying each
    presynaptic population's damped axonal rate ``phi`` (state index 26) into
    target dendritic slots ``("V_1", "V_2", "V_3")`` (``cvar=[0, 7, 14]``).
    """

    alpha = NArray(default=np.array([83.333333]), domain=Range(lo=1.0, hi=500.0))
    beta = NArray(default=np.array([769.230769]), domain=Range(lo=1.0, hi=5000.0))
    gamma_ax = NArray(default=np.array([116.0]), domain=Range(lo=1.0, hi=1000.0))
    Lambda = NArray(default=np.array([150.0]), domain=Range(lo=0.0, hi=1000.0))
    t_glu = NArray(default=np.array([0.030]), domain=Range(lo=0.001, hi=1.0))
    t_ca = NArray(default=np.array([0.050]), domain=Range(lo=0.001, hi=1.0))
    t_bcm = NArray(default=np.array([7.0]), domain=Range(lo=0.1, hi=100.0))
    t_rec = NArray(default=np.array([1000.0]), domain=Range(lo=1.0, hi=1e5))
    glu_0 = NArray(default=np.array([200.0]), domain=Range(lo=0.0, hi=1000.0))
    gnmda_0 = NArray(default=np.array([2.0]), domain=Range(lo=0.0, hi=20.0))
    B_0 = NArray(default=np.array([0.030]), domain=Range(lo=1e-4, hi=1.0))
    z_rate = NArray(default=np.array([0.01]), domain=Range(lo=1e-4, hi=1.0))
    Q_max = NArray(default=np.array([340.0]), domain=Range(lo=10.0, hi=1000.0))
    theta = NArray(default=np.array([13.0]), domain=Range(lo=-20.0, hi=50.0))
    sigma_v = NArray(default=np.array([3.8]), domain=Range(lo=0.1, hi=20.0))
    V_r = NArray(default=np.array([195.0]), domain=Range(lo=50.0, hi=400.0))
    Mg0 = NArray(default=np.array([45.5]), domain=Range(lo=0.0, hi=100.0))
    H0 = NArray(default=np.array([0.062]), domain=Range(lo=1e-3, hi=1.0))
    dth = NArray(default=np.array([0.200]), domain=Range(lo=0.01, hi=2.0))
    pth = NArray(default=np.array([0.336]), domain=Range(lo=0.01, hi=2.0))
    xth = NArray(default=np.array([1e-4]), domain=Range(lo=1e-7, hi=0.1))
    ltp = NArray(default=np.array([0.01]), domain=Range(lo=0.0, hi=1.0))
    ltd = NArray(default=np.array([0.05]), domain=Range(lo=0.0, hi=1.0))
    x2 = NArray(default=np.array([40.0]), domain=Range(lo=0.1, hi=200.0))
    y2 = NArray(default=np.array([40.0]), domain=Range(lo=0.1, hi=200.0))
    conn_1 = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    conn_2 = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    conn_3 = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    nu0_1 = NArray(default=np.array([1.200]), domain=Range(lo=-50.0, hi=50.0))
    nu0_2 = NArray(default=np.array([-9.839]), domain=Range(lo=-50.0, hi=50.0))
    nu0_3 = NArray(default=np.array([9.732]), domain=Range(lo=-50.0, hi=50.0))
    numax_1 = NArray(default=np.array([10.0]), domain=Range(lo=-200.0, hi=200.0))
    numax_2 = NArray(default=np.array([-100.0]), domain=Range(lo=-200.0, hi=200.0))
    numax_3 = NArray(default=np.array([100.0]), domain=Range(lo=-200.0, hi=200.0))
    has_stim = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    has_noise = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    j_exc1 = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    j_exc3 = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    nu_x = NArray(default=np.array([8.222]), domain=Range(lo=0.0, hi=50.0))
    nu_noise = NArray(default=np.array([8.222]), domain=Range(lo=0.0, hi=50.0))
    noise_mean = NArray(default=np.array([0.48]), domain=Range(lo=0.0, hi=5.0))
    stim_mode = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    onset_s = NArray(default=np.array([50.0]), domain=Range(lo=0.0, hi=500.0))
    dur_s = NArray(default=np.array([80.0]), domain=Range(lo=0.0, hi=1000.0))
    prf_hz = NArray(default=np.array([5.0]), domain=Range(lo=0.1, hi=100.0))
    pulse_w_s = NArray(default=np.array([0.020]), domain=Range(lo=1e-5, hi=1.0))
    sin_freq_hz = NArray(default=np.array([500.0]), domain=Range(lo=1.0, hi=2000.0))
    q_mod = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=2.0))
    amp_u = NArray(default=np.array([10.716]), domain=Range(lo=0.0, hi=1000.0))
    amp_m = NArray(default=np.array([40.0]), domain=Range(lo=0.0, hi=1000.0))
    n_burst = NArray(default=np.array([3.0]), domain=Range(lo=1.0, hi=20.0))
    ipi_s = NArray(default=np.array([0.020]), domain=Range(lo=1e-4, hi=1.0))
    itbs_on_s = NArray(default=np.array([2.0]), domain=Range(lo=0.0, hi=100.0))
    itbs_off_s = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=100.0))

    state_variables = _SVS
    _nvar = len(_SVS)
    cvar = np.array([0, 7, 14], dtype=np.int32)
    coupling_terms = ("phi_1", "phi_2", "phi_3")
    parameter_names = (
        "alpha", "beta", "gamma_ax", "Lambda", "t_glu", "t_ca", "t_bcm", "t_rec",
        "glu_0", "gnmda_0", "B_0", "z_rate", "Q_max", "theta", "sigma_v", "V_r",
        "Mg0", "H0", "dth", "pth", "xth", "ltp", "ltd", "x2", "y2",
        "conn_1", "conn_2", "conn_3", "nu0_1", "nu0_2", "nu0_3",
        "numax_1", "numax_2", "numax_3", "has_stim", "has_noise", "j_exc1", "j_exc3",
        "nu_x", "nu_noise", "noise_mean", "stim_mode", "onset_s", "dur_s",
        "prf_hz", "pulse_w_s", "sin_freq_hz", "q_mod", "amp_u", "amp_m",
        "n_burst", "ipi_s", "itbs_on_s", "itbs_off_s",
    )
    state_variable_range = Final(default={sv: np.array([0.0, 1.0]) for sv in _SVS})
    state_variable_boundaries = Final(
        default={
            "Ca_1": np.array([0.0, 100.0]),
            "Ca_2": np.array([0.0, 100.0]),
            "Ca_3": np.array([0.0, 100.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str,
        default=("dnu_1", "dnutil_1", "Ca_1", "phi"),
        choices=_SVS,
    )
    dfun_intermediates = Final(default=_INTERS)
    state_variable_dfuns = Final(default=_DFUNS)
    default_compensated_f32 = True

    def dfun(self, state_variables, coupling, local_coupling=0.0, t_ms=None):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        sv = {name: state_variables[i] for i, name in enumerate(_SVS)}
        c1, c2, c3 = coupling[0], coupling[1], coupling[2]
        ab = self.alpha * self.beta
        damp = 1.0 / self.alpha + 1.0 / self.beta
        v_soma = sv["V_1"] + sv["V_2"] + sv["V_3"] + self.has_stim * sv["Vx"] + self.has_noise * sv["Vw"]
        q_soma = self.Q_max / (1.0 + np.exp(-np.clip((v_soma - self.theta) / self.sigma_v, -50.0, 50.0)))
        b_glu = 1.0 / (1.0 + np.exp(-np.clip(self.B_0 * (sv["glu"] - self.glu_0), -50.0, 50.0)))
        h_soma = (self.V_r - v_soma) / (1.0 + np.exp(-np.clip(self.H0 * (v_soma - self.Mg0), -50.0, 50.0)))
        t_ms_val = sv["t_sec"] * 1000.0 if t_ms is None else t_ms
        phi_x = self._eval_stim_np(t_ms_val)
        out = {}
        for k, ck in ((1, c1), (2, c2), (3, c3)):
            nu0_k = getattr(self, f"nu0_{k}")
            numax_k = getattr(self, f"numax_{k}")
            conn_k = getattr(self, f"conn_{k}")
            yth_k = self.xth * (numax_k - nu0_k) / nu0_k
            ca_k = sv[f"Ca_{k}"]
            nu_k = nu0_k + sv[f"dnu_{k}"]
            nutil_k = nu0_k + sv[f"dnutil_{k}"]
            x_ca = self.xth + self.ltp / (1.0 + np.exp(-np.clip(self.x2 * (ca_k - self.pth), -50.0, 50.0)))
            sd = 1.0 / (1.0 + np.exp(-np.clip(self.y2 * (ca_k - self.dth), -50.0, 50.0)))
            sp = 1.0 / (1.0 + np.exp(-np.clip(self.y2 * (ca_k - self.pth), -50.0, 50.0)))
            y_ca = yth_k + self.ltd * (sd - sp)
            out[f"V_{k}"] = 0.001 * sv[f"W_{k}"]
            out[f"W_{k}"] = 0.001 * ab * (conn_k * nu_k * ck - sv[f"V_{k}"] - damp * sv[f"W_{k}"])
            out[f"dnutil_{k}"] = 0.001 * (x_ca * (numax_k - nutil_k) - y_ca * nutil_k)
            out[f"dnu_{k}"] = 0.001 * self.z_rate * sv[f"vnu_{k}"]
            out[f"vnu_{k}"] = 0.001 * self.z_rate * (-2.0 * sv[f"vnu_{k}"] + (sv[f"dnutil_{k}"] - sv[f"dnu_{k}"]))
            nu_safe = np.where(np.abs(nu_k) > 1e-9, nu_k, 1.0)
            out[f"gNMDA_{k}"] = 0.001 * ((self.gnmda_0 - sv[f"gNMDA_{k}"]) / self.t_rec - (sv[f"gNMDA_{k}"] / self.t_bcm) * (nutil_k / nu_safe - 1.0))
            out[f"Ca_{k}"] = 0.001 * np.maximum(sv[f"gNMDA_{k}"] * b_glu * h_soma - ca_k / self.t_ca, -ca_k / 0.0001)
        out["Vx"] = 0.001 * sv["Wx"]
        out["Wx"] = 0.001 * ab * (self.nu_x * phi_x - sv["Vx"] - damp * sv["Wx"])
        out["Vw"] = 0.001 * sv["Ww"]
        out["Ww"] = 0.001 * ab * (self.has_noise * self.nu_noise * self.noise_mean - sv["Vw"] - damp * sv["Ww"])
        out["glu"] = 0.001 * (self.Lambda * (self.j_exc1 * self.conn_1 * c1 + self.j_exc3 * self.conn_3 * c3) - sv["glu"] / self.t_glu)
        out["phi"] = 0.001 * sv["dphi"]
        out["dphi"] = 0.001 * (-2.0 * self.gamma_ax * sv["dphi"] + self.gamma_ax ** 2 * (q_soma - sv["phi"]))
        out["t_sec"] = np.full_like(sv["t_sec"], 0.001)
        return np.array([out[name] for name in _SVS])

    def _eval_stim_np(self, t_ms):
        onset_ms = 1000.0 * self.onset_s
        dur_ms = 1000.0 * self.dur_s
        pulse_w_ms = 1000.0 * self.pulse_w_s
        ipi_ms = 1000.0 * self.ipi_s
        t_prf_ms = 1000.0 / np.maximum(self.prf_hz, 1e-6)
        t_sin_ms = 1000.0 / np.maximum(self.sin_freq_hz, 1e-6)
        tau_ms = t_ms - onset_ms
        active = (t_ms >= onset_ms) & (t_ms < onset_ms + dur_ms)
        tau_u_ms = np.mod(tau_ms, t_prf_ms)
        sin_phase_ms = np.mod(tau_ms, t_sin_ms)
        phi_u = np.where(
            tau_u_ms < pulse_w_ms,
            self.amp_u * (1.0 + self.q_mod * np.sin(2.0 * np.pi * self.sin_freq_hz * 0.001 * sin_phase_ms)),
            0.0,
        )
        cyc_len_ms = 1000.0 * (self.itbs_on_s + self.itbs_off_s)
        cyc_t_ms = np.where(self.itbs_off_s > 0.0, np.mod(tau_ms, np.maximum(cyc_len_ms, 1e-6)), tau_ms)
        in_itbs = (self.itbs_off_s <= 0.0) | (cyc_t_ms < 1000.0 * self.itbs_on_s)
        b_t_ms = np.where(
            self.itbs_off_s > 0.0,
            cyc_t_ms - np.floor(cyc_t_ms / t_prf_ms) * t_prf_ms,
            np.mod(tau_ms, t_prf_ms),
        )
        p_idx = np.floor(b_t_ms / np.maximum(ipi_ms, 1e-3))
        p_t_ms = b_t_ms - p_idx * ipi_ms
        phi_m = np.where(in_itbs & (p_idx < self.n_burst) & (p_t_ms < pulse_w_ms), self.amp_m, 0.0)
        return self.has_stim * active * np.where(self.stim_mode < 0.5, phi_u, phi_m)


def _make_pop_model(pop_name: str, **overrides) -> CaDPCorticothalamicPopExpr:
    spec = POP_SPECS[pop_name]
    kw = dict(
        conn_1=np.array([spec["conn"][0]]),
        conn_2=np.array([spec["conn"][1]]),
        conn_3=np.array([spec["conn"][2]]),
        nu0_1=np.array([spec["nu0"][0]]),
        nu0_2=np.array([spec["nu0"][1]]),
        nu0_3=np.array([spec["nu0"][2]]),
        numax_1=np.array([spec["numax"][0]]),
        numax_2=np.array([spec["numax"][1]]),
        numax_3=np.array([spec["numax"][2]]),
        has_stim=np.array([spec["has_stim"]]),
        has_noise=np.array([spec["has_noise"]]),
        j_exc1=np.array([spec["j_exc1"]]),
        j_exc3=np.array([spec["j_exc3"]]),
    )
    for k, v in overrides.items():
        kw[k] = np.array([float(v)])
    return CaDPCorticothalamicPopExpr(**kw)


def _initial_pop_state(pop_name: str, t_sec: float = 0.0) -> np.ndarray:
    spec = POP_SPECS[pop_name]
    ic = np.zeros((len(_SVS), 1, 1), dtype=np.float32)
    for k in range(3):
        base = k * 7
        ic[base + 2, 0, 0] = 0.0
        ic[base + 3, 0, 0] = 0.0
        ic[base + 4, 0, 0] = 0.0
        ic[base + 5, 0, 0] = 2.0
        ic[base + 6, 0, 0] = 0.01
    ic[25, 0, 0] = 200.0
    ic[26, 0, 0] = spec["q_ini"]
    ic[28, 0, 0] = t_sec
    return ic


def build_corticothalamic_mosaic(
    dt: float = 0.1,
    period: float = 50.0,
    voi: Tuple[str, ...] | None = None,
    **stim_overrides,
) -> NetworkSet:
    """Build 4-subnetwork corticothalamic ``mosaic`` circuit with 10 projections."""
    names = ("cortex_e", "cortex_i", "thalamus_s", "thalamus_r")
    subs = {}
    for name in names:
        model = _make_pop_model(name, **stim_overrides)
        if voi is not None:
            model.variables_of_interest = list(voi)
        mons = [monitors.TemporalAverage(period=period)] if (name == "cortex_e" or voi is not None) else []
        subs[name] = Subnetwork(
            name=name,
            model=model,
            scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
            nnodes=1,
            monitors=mons,
            accum_mode="auto",
        )
    w1 = np.array([[1.0]])
    phi_idx = 26
    subs["cortex_e"].projections = [intra(subs["cortex_e"], phi_idx, "V_1", weights=w1, coupling=Linear(a=1.0))]
    projs = [
        inter(subs["cortex_i"], subs["cortex_e"], phi_idx, "V_2", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["thalamus_s"], subs["cortex_e"], phi_idx, "V_3", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["cortex_e"], subs["cortex_i"], phi_idx, "V_1", weights=w1, coupling=Linear(a=1.0)),
        intra(subs["cortex_i"], phi_idx, "V_2", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["thalamus_s"], subs["cortex_i"], phi_idx, "V_3", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["cortex_e"], subs["thalamus_s"], phi_idx, "V_1", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["thalamus_r"], subs["thalamus_s"], phi_idx, "V_2", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["cortex_e"], subs["thalamus_r"], phi_idx, "V_1", weights=w1, coupling=Linear(a=1.0)),
        inter(subs["thalamus_s"], subs["thalamus_r"], phi_idx, "V_3", weights=w1, coupling=Linear(a=1.0)),
    ]
    subs["cortex_i"].projections = [projs[3]]
    inter_projs = [p for i, p in enumerate(projs) if i != 3]
    return NetworkSet(subnets=[subs[n] for n in names], projections=inter_projs).configure()


def _run_segment(
    ics: List[np.ndarray],
    sim_len_ms: float,
    dt_ms: float,
    period_ms: float,
    *,
    stim_overrides: Dict[str, float] | None = None,
    record_voi: Tuple[str, ...] = ("dnu_1", "dnutil_1", "Ca_1"),
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], float]:
    """Run one mosaic segment and return ``(t_ms, y_ce_voi, exact_end_ics, elapsed_ms)``.

    Uses ``sim.snapshot()["states"]`` for exact instantaneous 29-state handoff
    across all 4 populations (rather than ``TemporalAverage`` smoothed midpoints).
    """
    ov = dict(dur_s=0.0, onset_s=99999.0) if stim_overrides is None else stim_overrides
    ns = build_corticothalamic_mosaic(dt=dt_ms, period=period_ms, voi=record_voi, **ov)
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=ics)
    t_ms, y_ce = sim.local_results["cortex_e"][0]
    y_voi = y_ce[:, :, 0, 0].astype(np.float64)
    snap = sim.snapshot()
    end_ics = [
        np.array(s, dtype=np.float32, copy=True).reshape(len(_SVS), 1, 1)
        for s in snap["states"]
    ]
    return t_ms.astype(np.float64), y_voi, end_ics, float(snap["time"])


def _warm_fast_ics(dt_ms: float = 0.5) -> List[np.ndarray]:
    """Run 5 s unstimulated warm-up and carry fast states forward (resetting slow plasticity)."""
    names = ("cortex_e", "cortex_i", "thalamus_s", "thalamus_r")
    ics0 = [_initial_pop_state(n, t_sec=0.0) for n in names]
    _, _, end_ics, _ = _run_segment(ics0, 5000.0, dt_ms, 5000.0)
    ics = []
    for n, y_end in zip(names, end_ics):
        ic = _initial_pop_state(n, t_sec=0.0)
        y_flat = y_end[:, 0, 0]
        for k in range(3):
            base = k * 7
            ic[base, 0, 0] = y_flat[base]          # V_k
            ic[base + 1, 0, 0] = y_flat[base + 1]  # W_k
        for idx in (21, 22, 23, 24, 25, 26, 27):   # Vx, Wx, Vw, Ww, glu, phi, dphi
            ic[idx, 0, 0] = y_flat[idx]
        ics.append(ic)
    return ics


def run_protocol(
    onset_s: float = 10.0,
    dur_s: float = 40.0,
    post_s: float = 200.0,
    period_ms: float = 100.0,
    dt_ms: float = 0.1,
    dt_bg_ms: float = 1.0,
    tail_s: float = 2.0,
    **stim_overrides,
) -> Dict[str, np.ndarray]:
    """Run 5 s warm-up, then 3-phase split integration (pre/post unstimulated at ``dt_bg_ms``,
    stimulation + ``tail_s`` cooldown at exact ``dt_ms``) with exact 29-state snapshot handoff."""
    # Unstimulated RK4 at dt=1.0 ms matches dt=0.1 ms to ~1e-8 (float32 epsilon) while running ~9x faster.
    dt_bg = max(float(dt_ms), float(dt_bg_ms))
    ics = _warm_fast_ics(dt_bg)
    t_parts, y_parts = [], []
    t_cur = 0.0
    if onset_s > 0.0:
        t1, y1, ics, el1 = _run_segment(ics, onset_s * 1000.0, dt_bg, period_ms)
        t_parts.append(t1 + t_cur)
        y_parts.append(y1)
        t_cur += el1
        for ic in ics:
            ic[28, 0, 0] = np.float32(t_cur / 1000.0)
    t_stim_s = dur_s + min(tail_s, post_s)
    stim_kw = dict(stim_overrides)
    stim_kw["onset_s"] = 0.0
    stim_kw["dur_s"] = dur_s
    t2, y2, ics, el2 = _run_segment(ics, t_stim_s * 1000.0, dt_ms, period_ms, stim_overrides=stim_kw)
    t_parts.append(t2 + t_cur)
    y_parts.append(y2)
    t_cur += el2
    for ic in ics:
        ic[28, 0, 0] = np.float32(t_cur / 1000.0)
    t_post_rem = max(0.0, post_s - tail_s)
    if t_post_rem > 0.0:
        t3, y3, _, _ = _run_segment(ics, t_post_rem * 1000.0, dt_bg, period_ms)
        t_parts.append(t3 + t_cur)
        y_parts.append(y3)
    t_ms = np.concatenate(t_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    nu_ee = 1.200 + y[:, 0]
    nutil_ee = 1.200 + y[:, 1]
    ca_ee = y[:, 2]
    tail_n = max(1, int(10.0 * 1000.0 / period_ms))
    pct = 100.0 * (float(nu_ee[-tail_n:].mean()) - 1.200) / 1.200
    return {
        "t_s": t_ms / 1000.0,
        "nu_ee": nu_ee,
        "nutil_ee": nutil_ee,
        "ca_ee": ca_ee,
        "pct_change": pct,
        "post_s": post_s,
        "backend": "cpp",
    }


def _warm_expr_models() -> None:
    """Register ``CaDPCorticothalamicPopExpr`` once on the main thread before spawning workers."""
    try:
        from tvb.simulator.backend.cpp import expr_compiler
    except Exception:
        return
    m = _make_pop_model("cortex_e")
    m.configure()
    expr_compiler.ensure_custom_expr_model(m)


def _run_proto_worker(args: Tuple[str, Dict[str, float]]) -> Tuple[str, Dict[str, np.ndarray]]:
    name, cfg = args
    return name, run_protocol(**cfg)


def _core_protocol_specs() -> Dict[str, Dict[str, float]]:
    au = equivalent_tus_amplitude()
    return {
        "cTB-TMS-40s": dict(onset_s=10.0, period_ms=250.0, stim_mode=1.0, dur_s=40.0, post_s=500.0, prf_hz=5.0, n_burst=3.0, pulse_w_s=0.0005, ipi_s=0.020, amp_m=40.0),
        "cTB-TMS-80s": dict(onset_s=10.0, period_ms=250.0, stim_mode=1.0, dur_s=80.0, post_s=500.0, prf_hz=5.0, n_burst=3.0, pulse_w_s=0.0005, ipi_s=0.020, amp_m=40.0),
        "cTB-TUS-40s": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=40.0, post_s=300.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au),
        "cTB-TUS-80s": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=80.0, post_s=300.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au),
        "iTB-TMS-200s": dict(onset_s=10.0, period_ms=250.0, stim_mode=1.0, dur_s=200.0, post_s=250.0, prf_hz=5.0, n_burst=3.0, pulse_w_s=0.0005, ipi_s=0.020, amp_m=40.0, itbs_on_s=2.0, itbs_off_s=8.0),
        "rTMS-1Hz-600s": dict(onset_s=10.0, period_ms=500.0, stim_mode=1.0, dur_s=600.0, post_s=150.0, prf_hz=1.0, n_burst=1.0, pulse_w_s=0.0005, ipi_s=1.0, amp_m=40.0),
        "rTMS-20Hz-30s": dict(onset_s=10.0, period_ms=250.0, stim_mode=1.0, dur_s=30.0, post_s=250.0, prf_hz=20.0, n_burst=1.0, pulse_w_s=0.0005, ipi_s=0.05, amp_m=40.0, dt_ms=0.05),
        "2Hz-TUS": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=80.0, post_s=300.0, prf_hz=2.0, pulse_w_s=0.050, q_mod=0.3, amp_u=au),
        "5Hz(cTB)-TUS": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=80.0, post_s=300.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au),
        "10Hz-TUS": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=80.0, post_s=300.0, prf_hz=10.0, pulse_w_s=0.010, q_mod=0.3, amp_u=au),
        "30Hz-TUS": dict(onset_s=10.0, period_ms=250.0, stim_mode=0.0, dur_s=80.0, post_s=300.0, prf_hz=30.0, pulse_w_s=0.1 / 30.0, q_mod=0.3, amp_u=au, dt_ms=1.0 / 30.0),
    }


def _s2_protocol_specs() -> Dict[str, Dict[str, float]]:
    au = equivalent_tus_amplitude()
    return {
        "cTB-TUS-40s": dict(onset_s=10.0, dur_s=40.0, post_s=2.0, period_ms=5.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au),
        "cTB-TMS-40s": dict(onset_s=10.0, dur_s=40.0, post_s=2.0, period_ms=5.0, stim_mode=1.0, prf_hz=5.0, n_burst=3.0, pulse_w_s=0.0005, ipi_s=0.020, amp_m=40.0),
    }


def _fig4_sweep_jobs() -> List[Tuple[str, float, Dict[str, float]]]:
    au0 = equivalent_tus_amplitude()
    amps = np.array([2.0, 5.0, au0, 15.0, 25.0, 40.0, 80.0, 200.0])
    durs = np.array([20.0, 40.0, 60.0, 80.0, 120.0, 160.0])
    prfs = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0])
    dcs = np.array([0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.42, 0.50])
    jobs: List[Tuple[str, float, Dict[str, float]]] = []
    for a in amps:
        jobs.append(("amp", float(a), dict(onset_s=10.0, dur_s=80.0, post_s=200.0, period_ms=500.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=float(a))))
    for d in durs:
        jobs.append(("dur", float(d), dict(onset_s=10.0, dur_s=float(d), post_s=200.0, period_ms=500.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au0)))
    for p in prfs:
        dt_prf = 1.0 / 30.0 if float(p) == 30.0 else 0.1
        jobs.append(("prf", float(p), dict(onset_s=10.0, dur_s=80.0, post_s=200.0, period_ms=500.0, dt_ms=dt_prf, stim_mode=0.0, prf_hz=float(p), pulse_w_s=0.1 / float(p), q_mod=0.3, amp_u=au0)))
    for dc in dcs:
        jobs.append(("dc_fixed", float(dc * 100.0), dict(onset_s=10.0, dur_s=80.0, post_s=200.0, period_ms=500.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=float(dc) / 5.0, q_mod=0.3, amp_u=au0)))
        jobs.append(("dc_energy", float(dc * 100.0), dict(onset_s=10.0, dur_s=8.0 / float(dc), post_s=200.0, period_ms=500.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=float(dc) / 5.0, q_mod=0.3, amp_u=au0)))
    return jobs


def _est_job_cost(cfg: Dict[str, float]) -> float:
    return float(cfg.get("dur_s", 40.0)) / float(cfg.get("dt_ms", 0.1))


def _run_tagged_job(item: Tuple[str, str, float, Dict[str, float]]):
    group, name, x_val, cfg = item
    res = run_protocol(**cfg)
    if group == "sweep":
        return group, name, x_val, float(res["pct_change"])
    return group, name, x_val, res


def run_suite_parallel() -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Run all core protocols, Supp. S2 traces, and Fig. 4 sweeps in a single LPT-scheduled thread pool."""
    _warm_expr_models()
    protos = _core_protocol_specs()
    s2 = _s2_protocol_specs()
    sweep_jobs = _fig4_sweep_jobs()
    tasks: List[Tuple[str, str, float, Dict[str, float]]] = []
    for nm, cfg in protos.items():
        tasks.append(("core", nm, 0.0, cfg))
    for nm, cfg in s2.items():
        tasks.append(("s2", nm, 0.0, cfg))
    for key, xv, cfg in sweep_jobs:
        tasks.append(("sweep", key, xv, cfg))
    # Longest-processing-time first so rTMS-1Hz-600s, dc_energy-2%, and 30Hz-TUS start immediately.
    tasks.sort(key=lambda t: _est_job_cost(t[3]), reverse=True)
    n_workers = min(len(tasks), 16, max(1, (os.cpu_count() or 1) - 2))
    core_out: Dict[str, Dict[str, np.ndarray]] = {}
    s2_out: Dict[str, Dict[str, np.ndarray]] = {}
    buckets: Dict[str, List[Tuple[float, float]]] = {k: [] for k in ("amp", "dur", "prf", "dc_fixed", "dc_energy")}
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for group, name, xv, payload in ex.map(_run_tagged_job, tasks):
            if group == "core":
                core_out[name] = payload
            elif group == "s2":
                s2_out[name] = payload
            else:
                buckets[name].append((xv, payload))
    sweeps_out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, pairs in buckets.items():
        pairs.sort(key=lambda t: t[0])
        sweeps_out[key] = (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
    return (
        {nm: core_out[nm] for nm in protos},
        {nm: s2_out[nm] for nm in s2},
        sweeps_out,
    )


def run_core_protocols() -> Dict[str, Dict[str, np.ndarray]]:
    """Run all Fig. 2 and Fig. 3e protocols (TUS, TMS, iTB, rTMS, PRFs)."""
    _warm_expr_models()
    protos = _core_protocol_specs()
    n_workers = min(len(protos), max(1, (os.cpu_count() or 1) - 2))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        results = dict(ex.map(_run_proto_worker, list(protos.items())))
    return {name: results[name] for name in protos}


def _run_sweep_job(job: Tuple[str, float, Dict[str, float]]) -> Tuple[str, float, float]:
    key, x_val, cfg = job
    return key, x_val, float(run_protocol(**cfg)["pct_change"])


def run_fig4_tus_sweeps() -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Run all five TUS parameter sweeps of Fig. 4a-e in parallel."""
    _warm_expr_models()
    jobs = _fig4_sweep_jobs()
    buckets: Dict[str, List[Tuple[float, float]]] = {k: [] for k in ("amp", "dur", "prf", "dc_fixed", "dc_energy")}
    n_workers = min(len(jobs), 16, max(1, (os.cpu_count() or 1) - 2))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for key, xv, yv in ex.map(_run_sweep_job, jobs):
            buckets[key].append((xv, yv))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, pairs in buckets.items():
        pairs.sort(key=lambda t: t[0])
        out[key] = (np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]))
    return out


def plot_fig1_waveforms() -> plt.Figure:
    """Fig. 1: TMS vs TUS waveforms and equal-energy amplitude mapping (Eq. 1)."""
    t_ms = np.linspace(0.0, 400.0, 40000)
    t_s = t_ms / 1000.0
    au = equivalent_tus_amplitude()
    tau_u = np.mod(t_s, 0.200)
    tus = np.where(tau_u < 0.020, au * (1.0 + 0.3 * np.sin(2 * np.pi * 500.0 * t_s)), 0.0)
    p_idx = np.floor(tau_u / 0.020)
    p_t = tau_u - p_idx * 0.020
    tms = np.where((p_idx < 3) & (p_t < 0.0005), 40.0, 0.0)

    p_u_grid = np.linspace(5.0, 100.0, 100)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6))
    axes[0].plot(t_ms, tms, color="#1f77b4", lw=1.0)
    axes[0].set_xlabel("Time (ms)"); axes[0].set_ylabel("Amplitude"); axes[0].set_title("cTB-TMS Waveform (5 Hz)", fontweight="bold")
    axes[1].plot(t_ms, tus, color="#d62728", lw=0.7)
    axes[1].set_xlabel("Time (ms)"); axes[1].set_ylabel("Amplitude"); axes[1].set_title(f"cTB-TUS Waveform ($A_u={au:.2f}$)", fontweight="bold")
    for q in (0.0, 0.3, 0.6):
        axes[2].plot(p_u_grid, [equivalent_tus_amplitude(p_u_s=pu * 1e-3, q_mod=q) for pu in p_u_grid], lw=1.8, label=f"q={q}")
    axes[2].scatter([20.0], [au], color="#d62728", s=60, zorder=5, label="Default (20 ms)")
    axes[2].set_xlabel("TUS pulse width $p_u$ (ms)"); axes[2].set_ylabel("Equivalent $A_u$")
    axes[2].set_title("Equivalent-Energy Mapping (Eq. 1)", fontweight="bold"); axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Tian et al. (2026) Fig. 1 — Unified Stimulus Waveforms & Equal-Energy Principle", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig2_bars(protos: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 2b-e: Model vs Fung & Robinson (2014) vs Empirical MEP benchmarks."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))
    keys_bc = ["cTB-TMS-40s", "cTB-TMS-80s", "cTB-TUS-40s", "cTB-TUS-80s"]
    m_bc = np.array([protos[k]["pct_change"] for k in keys_bc])
    f_bc = np.array([FUNG_FIG2C[k] for k in keys_bc])
    e_bc = np.array([EMPIRICAL_FIG2C[k] for k in keys_bc])
    x = np.arange(4); w = 0.25

    norm_m = 100.0 * m_bc / np.maximum(np.abs(m_bc[[1, 1, 3, 3]]), 1e-6)
    norm_f = np.where(np.isfinite(f_bc), 100.0 * f_bc / np.maximum(np.abs(f_bc[1]), 1.0), np.nan)
    norm_e = 100.0 * e_bc / np.abs(e_bc[[1, 1, 3, 3]])
    for ax, vals, title, yl in ((axes[0, 0], (norm_m, norm_f, norm_e), "b  Normalized to 80 s", "% change (norm. to 80s)"),
                                (axes[0, 1], (m_bc, f_bc, e_bc), r"c  Raw % change in $\nu_{ee}$", "% change from baseline")):
        ax.bar(x - w, vals[0], w, color="#e31a1c", label="Present work (mosaic)")
        f_plot = np.nan_to_num(vals[1], nan=0.0)
        ax.bar(x, f_plot, w, color="#1f78b4", label="Fung & Robinson 2014")
        ax.bar(x + w, vals[2], w, color="white", edgecolor="#333", label="Empirical MEP")
        for idx_na in np.where(~np.isfinite(vals[1]))[0]:
            na_h = 8.0 if "Normalized" in title else 4.0
            ax.bar([idx_na], [na_h], w, facecolor="#f4f4f4", edgecolor="#999", hatch="//", ls="--",
                   label="No F&R TUS model" if idx_na == 2 else None)
            ax.text(idx_na, na_h + 1.0, "N/A", ha="center", va="bottom", fontsize=6.5, color="#666")
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(keys_bc, fontsize=8); ax.set_ylabel(yl); ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=7.0)

    keys_d = ["cTB-TMS-40s", "iTB-TMS-200s", "rTMS-1Hz-600s", "rTMS-20Hz-30s"]
    emp_signs_d = ["emp: −", "emp: +", "emp: −", "emp: +"]
    md_vals = [protos[k]["pct_change"] for k in keys_d]
    lbls_d = [f"{k}\n(post={int(protos[k].get('post_s', 0))}s, {sg})" for k, sg in zip(keys_d, emp_signs_d)]
    axes[1, 0].bar(np.arange(4), md_vals, 0.50, color="#e31a1c", label="Present work (model only)")
    axes[1, 0].axhline(0, color="#333", lw=0.8)
    axes[1, 0].set_xticks(range(4)); axes[1, 0].set_xticklabels(lbls_d, fontsize=7.2)
    axes[1, 0].set_ylabel("% change from baseline"); axes[1, 0].set_title("d  600-pulse TMS (emp. signs: −, +, −, +)", fontweight="bold")
    axes[1, 0].legend(frameon=False, fontsize=7.6)

    keys_e = ["2Hz-TUS", "5Hz(cTB)-TUS", "10Hz-TUS", "30Hz-TUS"]
    me_vals = [protos[k]["pct_change"] for k in keys_e]
    axes[1, 1].bar(np.arange(4) - 0.18, me_vals, 0.36, color="#e31a1c", label="Present work")
    emp_x = [i + 0.18 for i, k in enumerate(keys_e) if not np.isnan(EMPIRICAL_FIG2E[k])]
    emp_y = [EMPIRICAL_FIG2E[k] for k in keys_e if not np.isnan(EMPIRICAL_FIG2E[k])]
    axes[1, 1].bar(emp_x, emp_y, 0.36, color="white", edgecolor="#333", label="Empirical (Zeng 2024)")
    # Mark missing empirical data explicitly instead of drawing a 0% bar.
    axes[1, 1].bar([3 + 0.18], [4.0], 0.36, facecolor="#f4f4f4", edgecolor="#999", hatch="//", ls="--", label="No empirical data")
    axes[1, 1].text(3 + 0.18, 5.2, "N/A", ha="center", va="bottom", fontsize=7.5, color="#666")
    axes[1, 1].axhline(0, color="#333", lw=0.8)
    axes[1, 1].set_xticks(range(4)); axes[1, 1].set_xticklabels(keys_e, fontsize=8)
    axes[1, 1].set_ylabel("% change from baseline"); axes[1, 1].set_title("e  TUS PRF (30 Hz = paper prediction bar)", fontweight="bold")
    axes[1, 1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Tian et al. (2026) Fig. 2 — Unified TUS-TMS Plasticity Predictions", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig3c_omega() -> plt.Figure:
    """Fig. 3c: Calcium-control Omega([Ca2+]) plasticity function."""
    ca = np.linspace(0.0, 1.0, 400)
    _, _, om_new = omega_ca(ca)
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.plot(ca, om_new, "k-", lw=2.0)
    ax.axvline(0.200, ls="--", color="#1f77b4", label=r"$\theta_d = 0.20\ \mu$M")
    ax.axvline(0.336, ls="-.", color="#d62728", label=r"$\theta_p = 0.336\ \mu$M")
    ax.axvspan(0.200, 0.336, color="#9ecae1", alpha=0.35, label="LTD")
    ax.axvspan(0.336, 1.0, color="#fdae6b", alpha=0.35, label="LTP")
    ax.set_xlabel(r"$[\mathrm{Ca}^{2+}]$ ($\mu$M)"); ax.set_ylabel(r"$\Omega([\mathrm{Ca}^{2+}])$")
    ax.set_title("Tian et al. (2026) Fig. 3c — Calcium-Control Plasticity Function", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    return fig


def plot_supp_s1_omega() -> plt.Figure:
    """Supp. Fig. S1: Omega([Ca2+]) comparison vs Fung & Robinson (2014)."""
    ca = np.linspace(0.0, 1.0, 400)
    _, _, om_new = omega_ca(ca)
    _, _, om_fung = omega_ca(ca, dth=0.25, pth=0.45, ltp=0.023, ltd=0.020)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(ca, om_new, "k-", lw=2.0, label="Tian et al. (2026)")
    ax.plot(ca, om_fung, "k--", lw=1.8, label="Fung & Robinson (2014)")
    ax.axvline(0.200, ls=":", color="#1f77b4", label=r"$\theta_d = 0.20\ \mu$M")
    ax.axvline(0.336, ls=":", color="#d62728", label=r"$\theta_p = 0.336\ \mu$M")
    ax.set_xlabel(r"$[\mathrm{Ca}^{2+}]$ ($\mu$M)"); ax.set_ylabel(r"$\Omega([\mathrm{Ca}^{2+}])$")
    ax.set_title("Tian et al. (2026) Supp. Fig. S1 — Ω Curve Comparison", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    return fig


def plot_supp_s3_full_traces(protos: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Supp. Fig. S3: Complete untruncated trajectories for the 4 core cTB protocols."""
    names = ("cTB-TUS-40s", "cTB-TUS-80s", "cTB-TMS-40s", "cTB-TMS-80s")
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), sharey=False)
    for ax, name in zip(axes.ravel(), names):
        d = protos[name]
        pct_nu = 100.0 * (d["nu_ee"] - 1.200) / 1.200
        pct_nt = 100.0 * (d["nutil_ee"] - 1.200) / 1.200
        ax.plot(d["t_s"], pct_nu, color="#1f77b4", lw=1.8, label=r"$\Delta \nu_{ee}$ (%)")
        ax.plot(d["t_s"], pct_nt, color="#9467bd", ls="--", lw=1.2, label=r"$\Delta \tilde{\nu}_{ee}$ (%)")
        ax.axhline(0.0, color="#666", ls=":", lw=0.8)
        ax.set_xlabel("Time (s)"); ax.set_ylabel("% change from baseline")
        ax.set_title(f"{name} (full trace, final = {d['pct_change']:+.1f}%)", fontweight="bold")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Tian et al. (2026) Supp. Fig. S3 — Full Untruncated Plasticity Traces", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def _moving_avg(arr: np.ndarray, dt_s: float, win_s: float = 1.0) -> np.ndarray:
    k = max(1, int(round(win_s / max(dt_s, 1e-6))))
    return np.convolve(arr, np.ones(k) / k, mode="same")


def plot_fig3e_mechanistic(protos: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Fig. 3e: 4-panel mechanistic Ca2+ (with 1 s avg & thresholds), nutil_ee, and nu_ee breakdown."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.3))
    durs = {"cTB-TUS-40s": 40.0, "cTB-TUS-80s": 80.0, "cTB-TMS-40s": 40.0, "cTB-TMS-80s": 80.0}
    for idx, (ax, name) in enumerate(zip(axes.ravel(), ("cTB-TUS-40s", "cTB-TUS-80s", "cTB-TMS-40s", "cTB-TMS-80s"))):
        d = protos[name]
        t, nu, nutil, ca = d["t_s"], d["nu_ee"], d["nutil_ee"], d["ca_ee"]
        dt_s = float(np.median(np.diff(t))) if len(t) > 1 else 0.25
        ca_ma = _moving_avg(ca, dt_s, win_s=1.0)
        stim_mask = (t >= 10.0) & (t < 10.0 + durs[name])
        ca_mean = float(ca[stim_mask].mean()) if np.any(stim_mask) else float(ca.mean())
        ax.plot(t, nu, color="#1f77b4", lw=1.8, label=r"$\nu_{ee}$")
        ax.plot(t, nutil, color="#9467bd", ls="--", lw=1.3, label=r"$\tilde{\nu}_{ee}$")
        ax2 = ax.twinx()
        ax2.plot(t, ca, color="#2ca02c", alpha=0.30, lw=0.7, label=r"$[\mathrm{Ca}^{2+}]$ raw")
        ax2.plot(t, ca_ma, color="#117711", lw=1.3, label=r"$[\mathrm{Ca}^{2+}]$ 1s avg")
        ax2.axhline(0.200, ls=":", color="#1f77b4", lw=0.9, label=r"$\theta_d = 0.20\ \mu$M")
        ax2.axhline(0.336, ls="-.", color="#d62728", lw=0.9, label=r"$\theta_p = 0.336\ \mu$M")
        ax2.text(0.98, 0.94, rf"stim mean $[\mathrm{{Ca}}^{{2+}}]$ = {ca_mean:.2f} μM",
                 transform=ax2.transAxes, ha="right", va="top", fontsize=7.5,
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#ccc", alpha=0.88))
        ax.set_title(f"{name}  (Δν = {d['pct_change']:+.1f}%, post={int(d.get('post_s', 0))}s)", fontweight="bold")
        ax.set_xlabel("Time (s)"); ax.set_ylabel(r"$\nu, \tilde{\nu}$ (mV·s)")
        ax2.set_ylabel(r"$[\mathrm{Ca}^{2+}]$ ($\mu$M)", color="#117711")
        if idx == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, loc="lower right", ncol=2, bbox_to_anchor=(0.99, 0.08))
    fig.suptitle("Tian et al. (2026) Fig. 3e — Calcium & Plasticity Trajectories", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig4_sweeps(sweeps: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> plt.Figure:
    """Fig. 4a-e: Five TUS parameter sweep predictions."""
    au0 = equivalent_tus_amplitude()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0))
    specs = [
        (axes[0, 0], "amp", "TUS Amplitude $A_u$", "a  Amplitude Sweep"),
        (axes[0, 1], "dur", "Duration (s)", "b  Duration Sweep"),
        (axes[0, 2], "prf", "PRF (Hz)", "c  PRF Sweep (10% DC)"),
        (axes[1, 0], "dc_fixed", "Duty Cycle (%)", "d  Duty Cycle (80s fixed)"),
        (axes[1, 1], "dc_energy", "Duty Cycle (%)", "e  Duty Cycle (8s ON energy)"),
    ]
    for ax, key, xl, title in specs:
        x, y = sweeps[key]
        ax.plot(x, y, "o-", color="#e31a1c", lw=1.8, ms=5)
        ax.axhline(0, color="#555", ls=":", lw=0.8)
        ax.set_xlabel(xl); ax.set_ylabel("% change in $\\nu_{ee}$")
        ax.set_title(title, fontweight="bold"); ax.grid(alpha=0.25)
        if key == "amp":
            ax.set_xscale("log")
            i_def = int(np.argmin(np.abs(x - au0)))
            i_hi = int(np.argmin(y))
            ax.plot(x[i_def], y[i_def], "*", color="#d62728", ms=13, markeredgecolor="k", zorder=6, label=f"Default $A_u$={au0:.1f}")
            ax.plot(au0, EMPIRICAL_FIG2C["cTB-TUS-80s"], "*", color="#800080", ms=13, markeredgecolor="k", zorder=7,
                    label=f"Empirical (Zeng 2024: {EMPIRICAL_FIG2C['cTB-TUS-80s']:+.0f}%)")
            ax.plot(x[i_hi], y[i_hi], "v", color="#555555", ms=7, zorder=5, label=f"LTD min ($A_u$={x[i_hi]:.0f})")
            ax.legend(frameon=False, fontsize=7.0, loc="upper right")
        if key == "dc_energy":
            mask = x >= 5.0  # paper Fig. 4e fits the linear regression from 5% duty cycle onward
            sl, ic, r, p, _ = stats.linregress(x[mask], y[mask])
            ax.plot(x[mask], sl * x[mask] + ic, "k--", lw=1.3, label=f"DC≥5% ({len(x[mask])} pts): k={sl:.2f}, p={p:.2g}")
            ax.legend(frameon=False, fontsize=7.5)
    axes[1, 2].axis("off")
    fig.suptitle("Tian et al. (2026) Fig. 4 — TUS Parameter Sweep Predictions (post = 200 s)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def run_supp_s2_highres() -> Dict[str, Dict[str, np.ndarray]]:
    """Run high-resolution (5 ms sampling) cTB-TUS-40s and cTB-TMS-40s for Supp. Fig. S2."""
    _warm_expr_models()
    au = equivalent_tus_amplitude()
    protos = {
        "cTB-TUS-40s": dict(onset_s=10.0, dur_s=40.0, post_s=2.0, period_ms=5.0, stim_mode=0.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au),
        "cTB-TMS-40s": dict(onset_s=10.0, dur_s=40.0, post_s=2.0, period_ms=5.0, stim_mode=1.0, prf_hz=5.0, n_burst=3.0, pulse_w_s=0.0005, ipi_s=0.020, amp_m=40.0),
    }
    with ThreadPoolExecutor(max_workers=2) as ex:
        results = dict(ex.map(_run_proto_worker, list(protos.items())))
    return {name: results[name] for name in protos}


def plot_supp_s2_zoom(protos: Dict[str, Dict[str, np.ndarray]]) -> plt.Figure:
    """Supp. Fig. S2: Final 2 s Ca2+ zoom for cTB-TUS-40s vs cTB-TMS-40s."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, name in zip(axes, ("cTB-TUS-40s", "cTB-TMS-40s")):
        d = protos[name]
        mask = (d["t_s"] >= 48.0) & (d["t_s"] <= 50.0)
        ax.plot(d["t_s"][mask], d["ca_ee"][mask], color="#2ca02c", lw=1.5)
        ax.axhline(0.200, ls="--", color="#1f77b4", label=r"$\theta_d$")
        ax.axhline(0.336, ls="-.", color="#d62728", label=r"$\theta_p$")
        ax.set_xlabel("Time (s)"); ax.set_title(name, fontweight="bold")
    axes[0].set_ylabel(r"$[\mathrm{Ca}^{2+}]$ ($\mu$M)")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("Tian et al. (2026) Supp. Fig. S2 — Final 2 s Calcium Transients", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig
