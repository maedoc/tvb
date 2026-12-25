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
"""Mindlin et al. (2026) Homeostatic DMF ExprVm model, mosaic builders, and plots.

Reference:
    Mindlin, I., Coronel-Oliveros, C., Llabres, M., Sitt, J. D., Cofre, R., Luppi, A.,
    Andrillon, T., Sanz Perl, Y., & Herzog, R. (2026). The impact of homeostatic
    inhibitory plasticity in a generative biophysical model. Network Neuroscience.
    https://doi.org/10.1162/NETN.a.611
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

from tvb.analyzers import fcd as fcd_analyzer
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

AAL_FIT_SLOPE = -0.92416023
AAL_FIT_INTERCEPT = 12.42424635
BW_STEPHAN = BALLOON_PRESETS["stephan2007_3t"]
BW_E0 = float(BW_STEPHAN["E0"])
BW_TE = float(BW_STEPHAN["TE"])
BW_V0 = float(BW_STEPHAN["V0"])
BW_EPS = float(BW_STEPHAN["epsilon"])
BW_K1 = 4.3 * float(BW_STEPHAN["nu0"]) * BW_E0 * BW_TE
BW_K2 = BW_EPS * float(BW_STEPHAN["r0"]) * BW_E0 * BW_TE
BW_K3 = 1.0 - BW_EPS  # Stephan 2007 3T: epsilon=0.5 => k3=0.5


def tau_decay_from_lr(
    lr: np.ndarray | float,
    slope: float = AAL_FIT_SLOPE,
    intercept: float = AAL_FIT_INTERCEPT,
) -> np.ndarray | float:
    """Power-law homeostatic decay constant ``tau_decay(LR)`` from log-log fit."""
    return np.exp(intercept + slope * np.log(np.maximum(lr, 1e-12)))


class HomeostaticDMFExpr(models.Model):
    """Homeostatic Dynamic Mean-Field model with plasticity, gain modulation, and BW BOLD.

    Matches ``dyn_fic_DMF.cpp`` of Mindlin et al. (2026) as a single compiled
    C++ ``ExprVm`` model integrating ``(S_e, S_i, J_gaba, wgain_dyn, bw_s, bw_f, bw_v, bw_q)``.
    """

    tau_n = NArray(default=np.array([100.0]), domain=Range(lo=1.0, hi=500.0))
    tau_g = NArray(default=np.array([10.0]), domain=Range(lo=1.0, hi=200.0))
    gamma_e = NArray(default=np.array([0.641]), domain=Range(lo=0.0, hi=5.0))
    J_N = NArray(default=np.array([0.15]), domain=Range(lo=0.0, hi=2.0))
    I_0 = NArray(default=np.array([0.382]), domain=Range(lo=0.0, hi=2.0))
    W_e = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=5.0))
    W_i = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0))
    w_p = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=5.0))
    g_e = NArray(default=np.array([0.16]), domain=Range(lo=0.01, hi=2.0))
    I_thr_e = NArray(default=np.array([125.0 / 310.0]), domain=Range(lo=0.0, hi=2.0))
    c_e = NArray(default=np.array([310.0]), domain=Range(lo=1.0, hi=1000.0))
    g_i = NArray(default=np.array([0.087]), domain=Range(lo=0.01, hi=2.0))
    I_thr_i = NArray(default=np.array([177.0 / 615.0]), domain=Range(lo=0.0, hi=2.0))
    c_i = NArray(default=np.array([615.0]), domain=Range(lo=1.0, hi=2000.0))
    G = NArray(default=np.array([2.0]), domain=Range(lo=0.0, hi=15.0))
    wgain = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=2.0))
    D_rec = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=2.0))
    J_static = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=30.0))
    lr_j = NArray(default=np.array([3.5]), domain=Range(lo=0.0, hi=10000.0))
    tau_j = NArray(default=np.array([78000.0]), domain=Range(lo=1.0, hi=1e7))
    obj_rate = NArray(default=np.array([3.44]), domain=Range(lo=0.1, hi=30.0))
    with_plasticity = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    with_decay = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    use_dyn_gain = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    tau_wg = NArray(default=np.array([1000.0]), domain=Range(lo=10.0, hi=1e5))
    wg_mean = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))
    bw_kappa = NArray(default=np.array([float(BW_STEPHAN["kappa"])]), domain=Range(lo=0.05, hi=5.0))
    bw_gamma = NArray(default=np.array([float(BW_STEPHAN["gamma"])]), domain=Range(lo=0.05, hi=5.0))
    nvc_sigmoid = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=1.0))
    nvc_u50 = NArray(default=np.array([12.0]), domain=Range(lo=1.0, hi=50.0))
    nvc_k = NArray(default=np.array([0.25]), domain=Range(lo=0.01, hi=2.0))

    state_variable_range = Final(
        default={
            "S_e": np.array([0.0, 1.0]),
            "S_i": np.array([0.0, 1.0]),
            "J_gaba": np.array([0.0, 20.0]),
            "wgain_dyn": np.array([0.0, 1.0]),
            "bw_s": np.array([-2.0, 2.0]),
            "bw_f": np.array([0.1, 4.0]),
            "bw_v": np.array([0.1, 4.0]),
            "bw_q": np.array([0.1, 4.0]),
        }
    )
    state_variable_boundaries = Final(
        default={
            "S_e": np.array([0.0, 1.0]),
            "S_i": np.array([0.0, 1.0]),
            "J_gaba": np.array([0.0, 40.0]),
            "wgain_dyn": np.array([0.0, 1.0]),
            "bw_f": np.array([1e-3, 20.0]),
            "bw_v": np.array([1e-3, 20.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str,
        default=("S_e", "S_i", "J_gaba", "bw_v", "bw_q", "wgain_dyn"),
        choices=("S_e", "S_i", "J_gaba", "wgain_dyn", "bw_s", "bw_f", "bw_v", "bw_q"),
    )
    state_variables = ("S_e", "S_i", "J_gaba", "wgain_dyn", "bw_s", "bw_f", "bw_v", "bw_q")
    _nvar = 8
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_exc",)
    parameter_names = (
        "tau_n", "tau_g", "gamma_e", "J_N", "I_0", "W_e", "W_i", "w_p",
        "g_e", "I_thr_e", "c_e", "g_i", "I_thr_i", "c_i",
        "G", "wgain", "D_rec", "J_static", "lr_j", "tau_j", "obj_rate",
        "with_plasticity", "with_decay", "use_dyn_gain", "tau_wg", "wg_mean",
        "bw_kappa", "bw_gamma", "nvc_sigmoid", "nvc_u50", "nvc_k",
    )
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("J_eff", "where(with_plasticity > 0.5, J_gaba, J_static)"),
            ("wg_eff", "where(use_dyn_gain > 0.5, wgain_dyn, wgain)"),
            ("gain_m", "1.0 + D_rec * wg_eff"),
            ("x_n", "W_e * I_0 + w_p * J_N * S_e + G * J_N * c_exc - J_eff * S_i"),
            ("x_g", "W_i * I_0 + J_N * S_e - S_i"),
            ("y_e", "c_e * (x_n - I_thr_e) * gain_m"),
            ("y_i", "c_i * (x_g - I_thr_i) * gain_m"),
            ("r_e", "where(abs(y_e) < 1e-6, 1.0 / g_e, y_e / (1.0 - exp(-g_e * y_e)))"),
            ("r_i", "where(abs(y_i) < 1e-6, 1.0 / g_i, y_i / (1.0 - exp(-g_i * y_i)))"),
            ("sig_u", "1.0 / (1.0 + exp(-nvc_k * (r_e - nvc_u50)))"),
            ("sig_0", "1.0 / (1.0 + exp(-nvc_k * (obj_rate - nvc_u50)))"),
            ("z_nvc", "where(nvc_sigmoid > 0.5, sig_u - sig_0, r_e)"),
            ("fv", "max(bw_v, 1e-3)"),
            ("ff", "max(bw_f, 1e-3)"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S_e": "-S_e / tau_n + (1.0 - S_e) * gamma_e * r_e * 0.001",
            "S_i": "-S_i / tau_g + r_i * 0.001",
            "J_gaba": (
                "where(with_plasticity > 0.5, "
                "(-J_gaba / tau_j) * with_decay + lr_j * r_i * (r_e - obj_rate) * 1e-6, 0.0)"
            ),
            "wgain_dyn": "where(use_dyn_gain > 0.5, -(wgain_dyn - wg_mean) / tau_wg, 0.0)",
            "bw_s": "0.001 * (0.5 * z_nvc - bw_kappa * bw_s - bw_gamma * (bw_f - 1.0))",
            "bw_f": "0.001 * bw_s",
            "bw_v": f"(0.001 / {float(BW_STEPHAN['tau_o'])}) * (bw_f - pow(fv, 1.0 / {float(BW_STEPHAN['alpha'])}))",
            "bw_q": (
                f"(0.001 / {float(BW_STEPHAN['tau_o'])}) * (ff * (1.0 - pow(1.0 - {BW_E0}, 1.0 / ff)) / {BW_E0} "
                f"- pow(fv, 1.0 / {float(BW_STEPHAN['alpha'])} - 1.0) * bw_q)"
            ),
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        s_e, s_i, j_g, wg_d, bw_s, bw_f, bw_v, bw_q = state_variables[:8]
        c_exc = coupling[0]
        j_eff = np.where(self.with_plasticity > 0.5, j_g, self.J_static)
        wg_eff = np.where(self.use_dyn_gain > 0.5, wg_d, self.wgain)
        gain_m = 1.0 + self.D_rec * wg_eff
        x_n = self.W_e * self.I_0 + self.w_p * self.J_N * s_e + self.G * self.J_N * c_exc - j_eff * s_i
        x_g = self.W_i * self.I_0 + self.J_N * s_e - s_i
        y_e = self.c_e * (x_n - self.I_thr_e) * gain_m
        y_i = self.c_i * (x_g - self.I_thr_i) * gain_m
        r_e = np.where(np.abs(y_e) < 1e-6, 1.0 / self.g_e, y_e / (1.0 - np.exp(-self.g_e * y_e)))
        r_i = np.where(np.abs(y_i) < 1e-6, 1.0 / self.g_i, y_i / (1.0 - np.exp(-self.g_i * y_i)))
        sig_u = 1.0 / (1.0 + np.exp(-self.nvc_k * (r_e - self.nvc_u50)))
        sig_0 = 1.0 / (1.0 + np.exp(-self.nvc_k * (self.obj_rate - self.nvc_u50)))
        z_nvc = np.where(self.nvc_sigmoid > 0.5, sig_u - sig_0, r_e)
        fv, ff = np.maximum(bw_v, 1e-3), np.maximum(bw_f, 1e-3)
        ds_e = -s_e / self.tau_n + (1.0 - s_e) * self.gamma_e * r_e * 0.001
        ds_i = -s_i / self.tau_g + r_i * 0.001
        dj_g = np.where(
            self.with_plasticity > 0.5,
            (-j_g / self.tau_j) * self.with_decay + self.lr_j * r_i * (r_e - self.obj_rate) * 1e-6,
            0.0,
        )
        dwg = np.where(self.use_dyn_gain > 0.5, -(wg_d - self.wg_mean) / self.tau_wg, 0.0)
        dbw_s = 0.001 * (0.5 * z_nvc - self.bw_kappa * bw_s - self.bw_gamma * (bw_f - 1.0))
        dbw_f = 0.001 * bw_s
        dbw_v = (0.001 / float(BW_STEPHAN["tau_o"])) * (bw_f - np.power(fv, 1.0 / float(BW_STEPHAN["alpha"])))
        dbw_q = (0.001 / float(BW_STEPHAN["tau_o"])) * (
            ff * (1.0 - np.power(1.0 - BW_E0, 1.0 / ff)) / BW_E0
            - np.power(fv, 1.0 / float(BW_STEPHAN["alpha"]) - 1.0) * bw_q
        )
        return np.array([ds_e, ds_i, dj_g, dwg, dbw_s, dbw_f, dbw_v, dbw_q])


def firing_rates_from_states(
    s_e: np.ndarray,
    s_i: np.ndarray,
    j_g: np.ndarray,
    sc: np.ndarray,
    g_val: float,
    wgain: float = 0.0,
    d_rec: np.ndarray | float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recover ``(r_e, r_i)`` in Hz from simulated gating variables."""
    gain_m = 1.0 + np.asarray(d_rec) * wgain
    coup = s_e @ sc.T
    x_n = 0.382 + 1.4 * 0.15 * s_e + g_val * 0.15 * coup - j_g * s_i
    x_g = 0.7 * 0.382 + 0.15 * s_e - s_i
    y_e = 310.0 * (x_n - 125.0 / 310.0) * gain_m
    y_i = 615.0 * (x_g - 177.0 / 615.0) * gain_m
    safe_ye = np.where(np.abs(y_e) < 1e-5, 1.0, y_e)
    safe_yi = np.where(np.abs(y_i) < 1e-5, 1.0, y_i)
    r_e = np.where(np.abs(y_e) < 1e-5, 1.0 / 0.16, safe_ye / (1.0 - np.exp(np.clip(-0.16 * safe_ye, -60.0, 60.0))))
    r_i = np.where(np.abs(y_i) < 1e-5, 1.0 / 0.087, safe_yi / (1.0 - np.exp(np.clip(-0.087 * safe_yi, -60.0, 60.0))))
    return r_e, r_i


def bold_from_vq(bw_v: np.ndarray, bw_q: np.ndarray) -> np.ndarray:
    """Compute raw Balloon-Windkessel BOLD signal from ``(v, q)``."""
    v = np.maximum(bw_v, 1e-3)
    return BW_V0 * (BW_K1 * (1.0 - bw_q) + BW_K2 * (1.0 - bw_q / v) + BW_K3 * (1.0 - v))


def filter_bold_bandpass(bold_tn: np.ndarray, tr_s: float = 2.0, flp: float = 0.01, fhp: float = 0.1) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth bandpass filter and z-score per region."""
    b, a = signal.butter(2, [flp / (0.5 / tr_s), fhp / (0.5 / tr_s)], btype="band")
    det = signal.detrend(bold_tn, axis=0)
    if det.shape[0] < 18:
        warnings.warn(
            f"filter_bold_bandpass skipped 0.01-0.10 Hz bandpass (n_tr={det.shape[0]} < 18); "
            "returning detrended z-scored BOLD instead.",
            RuntimeWarning,
            stacklevel=2,
        )
        std = np.std(det, axis=0, keepdims=True)
        return np.where(std > 1e-12, (det - np.mean(det, axis=0, keepdims=True)) / np.maximum(std, 1e-12), 0.0)
    filt = signal.filtfilt(b, a, det, axis=0)
    std = np.std(filt, axis=0, keepdims=True)
    return np.where(std > 1e-12, (filt - np.mean(filt, axis=0, keepdims=True)) / np.maximum(std, 1e-12), 0.0)


def compute_fcd_vec(bold_tn: np.ndarray, win: int = 15, overlap: int = 14) -> np.ndarray:
    """Sliding-window upper-triangle FCD values via Stage 1 ``tvb.analyzers.fcd.compute_sw_fcd``."""
    n_t = bold_tn.shape[0]
    if n_t <= win + 2:
        return np.array([0.0])
    step = max(1, win - overlap)
    _, fcd_vals = fcd_analyzer.compute_sw_fcd(bold_tn, window_size=win, window_step=step)
    return np.nan_to_num(fcd_vals, nan=0.0) if fcd_vals.size else np.array([0.0])


def _make_ic(n_nodes: int, j_init: np.ndarray | float = 1.0, seed: int = 0, wg_init: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ic = np.zeros((8, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = 0.001 + 0.001 * rng.random(n_nodes)
    ic[1, :, 0] = 0.001 + 0.001 * rng.random(n_nodes)
    ic[2, :, 0] = np.broadcast_to(np.asarray(j_init, dtype=np.float32), (n_nodes,))
    ic[3, :, 0] = float(wg_init)
    ic[4, :, 0] = 0.0
    ic[5:8, :, 0] = 1.0
    return ic


def _hdmf_scheme(
    dt: float = 0.2,
    sigma: float = 0.01,
    sigma_wg: float = 0.0,
    seed: int = 42,
) -> integrators.EulerStochastic:
    nsig = np.array([0.5 * sigma ** 2, 0.5 * sigma ** 2, 0.0, 0.5 * sigma_wg ** 2, 0.0, 0.0, 0.0, 0.0])[:, None, None]
    nz = integrators.noise.Additive(
        nsig=nsig,
        noise_seed=seed,
        random_stream=np.random.RandomState(seed),
    )
    return integrators.EulerStochastic(dt=dt, noise=nz)


def build_hdmf_mosaic(
    sc: np.ndarray,
    g_val: float = 2.0,
    lr: np.ndarray | float = 3.5,
    tau_j: np.ndarray | float | None = None,
    alpha: float = 0.75,
    with_plasticity: bool = True,
    with_decay: bool = True,
    obj_rate: np.ndarray | float = 3.44,
    wgain: float = 0.0,
    d_rec: np.ndarray | float = 0.0,
    use_dyn_gain: bool = False,
    wg_mean: float = 0.0,
    dt: float = 0.2,
    tavg_period: float = 20.0,
    sigma_wg: float = 0.0,
    j_static_override: np.ndarray | None = None,
    seed: int = 42,
) -> NetworkSet:
    """Build an AAL/cortical ``mosaic`` NetworkSet with ``HomeostaticDMFExpr``."""
    n = sc.shape[0]
    j_lin = alpha * g_val * sc.sum(axis=1) + 1.0 if j_static_override is None else np.asarray(j_static_override)
    lr_arr = np.broadcast_to(np.asarray(lr, dtype=np.float64), (n,)).copy()
    tj_arr = (
        np.broadcast_to(np.asarray(tau_decay_from_lr(lr_arr), dtype=np.float64), (n,)).copy()
        if tau_j is None
        else np.broadcast_to(np.asarray(tau_j, dtype=np.float64), (n,)).copy()
    )
    rec_arr = np.broadcast_to(np.asarray(d_rec, dtype=np.float64), (n,)).copy()
    rho_arr = np.broadcast_to(np.asarray(obj_rate, dtype=np.float64), (n,)).copy()
    model = HomeostaticDMFExpr(
        G=np.array([g_val]),
        wgain=np.array([wgain]),
        D_rec=rec_arr,
        J_static=j_lin,
        lr_j=lr_arr,
        tau_j=tj_arr,
        obj_rate=rho_arr,
        with_plasticity=np.array([1.0 if with_plasticity else 0.0]),
        with_decay=np.array([1.0 if with_decay else 0.0]),
        use_dyn_gain=np.array([1.0 if use_dyn_gain else 0.0]),
        wg_mean=np.array([float(wg_mean)]),
    )
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=_hdmf_scheme(dt=dt, sigma_wg=sigma_wg, seed=seed),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    sn.projections = [
        intra(sn, "S_e", "S_e", weights=sc, coupling=Linear(a=1.0))
    ]
    return NetworkSet(subnets=[sn]).configure()


def run_hdmf_once(
    sc: np.ndarray,
    sim_len_ms: float = 15000.0,
    seed: int = 42,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Run one compiled C++ HDMF simulation and return rates, J, and BOLD."""
    g_val = float(kwargs.get("g_val", 2.0))
    alpha = float(kwargs.get("alpha", 0.75))
    j_init = kwargs.get("j_static_override", alpha * g_val * sc.sum(axis=1) + 1.0)
    wg_init = float(kwargs.get("wg_mean", 0.0)) if kwargs.get("use_dyn_gain", False) else 0.0
    ns = build_hdmf_mosaic(sc, seed=seed, **kwargs)
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[_make_ic(sc.shape[0], j_init=j_init, seed=seed, wg_init=wg_init)], random_state=seed)
    t_ms, y = sim.local_results["ctx"][0]
    s_e, s_i, j_g, bw_v, bw_q, wg_d = [y[:, k, :, 0] for k in range(6)]
    wg_eff = wg_d if kwargs.get("use_dyn_gain", False) else float(kwargs.get("wgain", 0.0))
    r_e, r_i = firing_rates_from_states(
        s_e, s_i, j_g if kwargs.get("with_plasticity", True) else np.broadcast_to(j_init, s_e.shape),
        sc, g_val, wg_eff, kwargs.get("d_rec", 0.0),
    )
    return {
        "t_ms": t_ms, "r_e": r_e, "r_i": r_i, "j_g": j_g, "wgain_dyn": wg_d,
        "bold": bold_from_vq(bw_v, bw_q), "backend": sim.backend,
    }


def _fit_calibration_ridge(lrs: np.ndarray, taus: np.ndarray, mean_mm: np.ndarray):
    """Find per-tau minimum |mismatch| and fit log-log power law on interior points."""
    min_idx = np.argmin(np.abs(mean_mm), axis=1)
    lr_opt = lrs[min_idx]
    interior = (min_idx > 0) & (min_idx < len(lrs) - 1)
    use = interior if interior.sum() >= 3 else np.ones_like(interior, dtype=bool)
    slope, intercept = np.polyfit(np.log(lr_opt[use]), np.log(taus[use]), 1)
    return lr_opt, use, float(slope), float(intercept)


def _run_sweep_cpu_or_gpu(
    ns: NetworkSet,
    nstep: int,
    *,
    params: Dict[str, np.ndarray] | None = None,
    seeds: Sequence[int] | None = None,
    ic0: np.ndarray,
    monitor_period: int,
    n_workers: int = 16,
    device: str = "cpu",
    grid: bool = False,
):
    """Run ``backend.sweep`` with automatic CPU fallback if ``vulkan:0`` is unavailable."""
    kwargs = dict(
        grid=grid,
        initial_states=[ic0],
        monitor_period=monitor_period,
    )
    if params is not None:
        kwargs["params"] = params
    if seeds is not None:
        kwargs["seeds"] = list(seeds)
    if device != "cpu":
        try:
            return backend.sweep(ns, nstep, device=device, **kwargs)
        except Exception as exc:  # pragma: no cover - hardware fallback
            warnings.warn(f"backend.sweep on {device} failed ({exc}); falling back to cpu.", RuntimeWarning)
    return backend.sweep(ns, nstep, device="cpu", n_workers=n_workers, **kwargs)


def _extract_rates_from_sweep(
    arr: np.ndarray,
    sc: np.ndarray,
    g_vals: np.ndarray | float,
    j_override: np.ndarray | None = None,
    wgain: float | np.ndarray = 0.0,
    d_rec: np.ndarray | float = 0.0,
    use_dyn_gain: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover ``(r_e, r_i, j_g)`` arrays of shape ``(B, T, N)`` from sweep ``tavg['ctx']``."""
    n_batch = arr.shape[0]
    g_arr = np.broadcast_to(np.asarray(g_vals, dtype=np.float64), (n_batch,))
    wg_arr = np.broadcast_to(np.asarray(wgain, dtype=np.float64), (n_batch,)) if not use_dyn_gain else None
    r_es = np.empty((n_batch, arr.shape[1], arr.shape[3]), dtype=np.float64)
    r_is = np.empty_like(r_es)
    j_gs = np.asarray(arr[:, :, 2, :, 0], dtype=np.float64)
    for i in range(n_batch):
        s_e = np.asarray(arr[i, :, 0, :, 0], dtype=np.float64)
        s_i = np.asarray(arr[i, :, 1, :, 0], dtype=np.float64)
        j_eff = j_gs[i] if j_override is None else np.broadcast_to(j_override[i], s_e.shape)
        wg_eff = np.asarray(arr[i, :, 5, :, 0], dtype=np.float64) if use_dyn_gain else float(wg_arr[i])
        r_es[i], r_is[i] = firing_rates_from_states(s_e, s_i, j_eff, sc, float(g_arr[i]), wg_eff, d_rec)
    return r_es, r_is, j_gs


def _sweep_grid_mismatch(sc: np.ndarray, lrs: np.ndarray, taus: np.ndarray, gs: np.ndarray, target: float = 3.44) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate % firing rate mismatch across (tau, lr) averaged over G in one batched sweep."""
    ns_base = build_hdmf_mosaic(sc, g_val=2.0, lr=10.0, tau_j=1000.0, obj_rate=target, dt=0.5, tavg_period=100.0)
    nstep = 16000  # 8000 ms
    ic0 = _make_ic(sc.shape[0], j_init=0.75 * 2.0 * sc.sum(axis=1) + 1.0, seed=7)
    sw = _run_sweep_cpu_or_gpu(
        ns_base,
        nstep,
        params={"model.G": gs, "model.lr_j": lrs, "model.tau_j": taus},
        grid=True,
        ic0=ic0,
        monitor_period=200,
        n_workers=16,
        device="vulkan:0",
    )
    arr = sw.tavg["ctx"][:, -20:, :, :, 0]
    n_g, n_l, n_t = len(gs), len(lrs), len(taus)
    stack = np.empty((n_g, n_t, n_l), dtype=np.float64)
    # Query exact parameter values per run from sw.params if present, else standard Cartesian order (last varies fastest)
    run_gs = np.asarray(sw.params["model.G"], dtype=np.float64) if (hasattr(sw, "params") and "model.G" in sw.params) else np.repeat(gs, n_l * n_t)
    run_lrs = np.asarray(sw.params["model.lr_j"], dtype=np.float64) if (hasattr(sw, "params") and "model.lr_j" in sw.params) else np.tile(np.repeat(lrs, n_t), n_g)
    run_taus = np.asarray(sw.params["model.tau_j"], dtype=np.float64) if (hasattr(sw, "params") and "model.tau_j" in sw.params) else np.tile(taus, n_g * n_l)
    g_map = {round(float(v), 8): i for i, v in enumerate(gs)}
    l_map = {round(float(v), 8): i for i, v in enumerate(lrs)}
    t_map = {round(float(v), 8): i for i, v in enumerate(taus)}
    for r_i in range(arr.shape[0]):
        gi = g_map[round(float(run_gs[r_i]), 8)]
        li = l_map[round(float(run_lrs[r_i]), 8)]
        ti = t_map[round(float(run_taus[r_i]), 8)]
        s_e, s_i, j_g = arr[r_i, :, 0, :], arr[r_i, :, 1, :], arr[r_i, :, 2, :]
        r_e, _ = firing_rates_from_states(s_e, s_i, j_g, sc, float(gs[gi]))
        stack[gi, ti, li] = 100.0 * (r_e.mean() - target) / target
    return stack.mean(axis=0), stack.std(axis=0)


def run_fig1_and_fig2(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Compute data for Fig. 1C and Fig. 2A-D (batched via ``backend.sweep``)."""
    sc = data["sc"]
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    ex = run_hdmf_once(sc, g_val=2.55, lr=3.5, sim_len_ms=22000.0, dt=0.4, tavg_period=20.0)
    lrs = np.logspace(0.0, 2.0, 14)
    taus = np.logspace(3.0, 5.5, 14)
    gs_cal = np.array([0.5, 2.0, 4.0, 6.5])
    mean_mm, std_mm = _sweep_grid_mismatch(sc, lrs, taus, gs_cal, target=3.44)

    gs = np.linspace(0.0, 8.0, 13)
    lr_fig2d = 35.0  # tau_decay ~ 9.3 s matches the 12 s demo horizon (vs. 78 s at LR=3.5)
    tj_2d = float(tau_decay_from_lr(lr_fig2d))
    ic_2d = _make_ic(n, j_init=0.75 * 4.0 * row_sum + 1.0, seed=42)

    ns_dyn = build_hdmf_mosaic(sc, g_val=2.0, lr=lr_fig2d, tau_j=tj_2d, dt=0.4, tavg_period=50.0)
    sw_d = _run_sweep_cpu_or_gpu(
        ns_dyn, 30000, params={"model.G": gs}, ic0=ic_2d, monitor_period=125, n_workers=13, device="cpu",
    )
    re_d, _, jg_d = _extract_rates_from_sweep(sw_d.tavg["ctx"], sc, gs)
    tail_d = (re_d.shape[1] * 2) // 3
    j_dyn_means = jg_d[:, tail_d:, :].mean(axis=1)  # (13, N)
    j_stats = 0.75 * gs[:, None] * row_sum[None, :] + 1.0

    ns_sta = build_hdmf_mosaic(sc, g_val=2.0, with_plasticity=False, dt=0.4, tavg_period=50.0)
    sw_s = _run_sweep_cpu_or_gpu(
        ns_sta, 25000, params={"model.G": gs, "model.J_static": j_stats}, ic0=ic_2d, monitor_period=125, n_workers=13, device="cpu",
    )
    re_s, _, _ = _extract_rates_from_sweep(sw_s.tavg["ctx"], sc, gs, j_override=j_stats)

    sw_m = _run_sweep_cpu_or_gpu(
        ns_sta, 25000, params={"model.G": gs, "model.J_static": j_dyn_means}, ic0=ic_2d, monitor_period=125, n_workers=13, device="cpu",
    )
    re_m, _, _ = _extract_rates_from_sweep(sw_m.tavg["ctx"], sc, gs, j_override=j_dyn_means)

    tail_sm = re_s.shape[1] // 2
    mm_dyn = 100.0 * (re_d[:, tail_d:, :].mean(axis=(1, 2)) - 3.44) / 3.44
    mm_sta = 100.0 * (re_s[:, tail_sm:, :].mean(axis=(1, 2)) - 3.44) / 3.44
    mm_mix = 100.0 * (re_m[:, tail_sm:, :].mean(axis=(1, 2)) - 3.44) / 3.44
    corrs = np.array([
        float(np.corrcoef(j_stats[i], j_dyn_means[i])[0, 1]) if gs[i] > 0 else float("nan")
        for i in range(len(gs))
    ])
    mses = np.mean((j_stats - j_dyn_means) ** 2, axis=1)

    return {
        "fig1": ex, "lrs": lrs, "taus": taus, "mean_mm": mean_mm, "std_mm": std_mm,
        "gs": gs, "lr_fig2d": lr_fig2d, "mm_dyn": mm_dyn, "mm_sta": mm_sta,
        "mm_mix": mm_mix, "corrs": corrs, "mses": mses,
    }


def run_fig3_neuromod(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Fig. 3B-C & Supp. Fig. S3: 5-HT2A gain sweep for DMF, HDMF, and Mixed (batched)."""
    sc, rec = data["sc"], data["receptor_5ht2a"]
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    gains = [0.00, 0.10, 0.20, 0.50, 0.98]
    gains_arr = np.asarray(gains, dtype=np.float64)

    ic_d = _make_ic(n, j_init=0.75 * 2.11 * row_sum + 1.0, seed=42)
    ns_d = build_hdmf_mosaic(sc, g_val=2.11, alpha=0.75, with_plasticity=False, d_rec=rec, dt=0.5, tavg_period=40.0)
    sw_d = _run_sweep_cpu_or_gpu(ns_d, 16000, params={"model.wgain": gains_arr}, ic0=ic_d, monitor_period=80, n_workers=5, device="cpu")
    j_d_arr = np.broadcast_to((0.75 * 2.11 * row_sum + 1.0)[None, :], (len(gains), n))
    re_d, _, _ = _extract_rates_from_sweep(sw_d.tavg["ctx"], sc, 2.11, j_override=j_d_arr, wgain=gains_arr, d_rec=rec)

    ic_h = _make_ic(n, j_init=0.75 * 2.55 * row_sum + 1.0, seed=42)
    ns_h = build_hdmf_mosaic(sc, g_val=2.55, lr=3.5, d_rec=rec, dt=0.5, tavg_period=40.0)
    sw_h = _run_sweep_cpu_or_gpu(ns_h, 20000, params={"model.wgain": gains_arr}, ic0=ic_h, monitor_period=80, n_workers=5, device="cpu")
    re_h, _, jg_h = _extract_rates_from_sweep(sw_h.tavg["ctx"], sc, 2.55, wgain=gains_arr, d_rec=rec)
    j_bars = jg_h[:, re_h.shape[1] // 2 :, :].mean(axis=1)

    ns_m = build_hdmf_mosaic(sc, g_val=2.55, with_plasticity=False, d_rec=rec, dt=0.5, tavg_period=40.0)
    sw_m = _run_sweep_cpu_or_gpu(ns_m, 16000, params={"model.wgain": gains_arr, "model.J_static": j_bars}, ic0=ic_h, monitor_period=80, n_workers=5, device="cpu")
    re_m, _, _ = _extract_rates_from_sweep(sw_m.tavg["ctx"], sc, 2.55, j_override=j_bars, wgain=gains_arr, d_rec=rec)

    dmf_rates = {wg: re_d[i, re_d.shape[1] // 2 :].mean(axis=0) for i, wg in enumerate(gains)}
    hdmf_rates = {wg: re_h[i, re_h.shape[1] // 2 :].mean(axis=0) for i, wg in enumerate(gains)}
    mix_rates = {wg: re_m[i, re_m.shape[1] // 2 :].mean(axis=0) for i, wg in enumerate(gains)}
    return {"gains": gains, "rec": rec, "dmf": dmf_rates, "hdmf": hdmf_rates, "mix": mix_rates}


def _peak_freq_power(ts_tn: np.ndarray, fs: float = 50.0, max_hz: float = 20.0) -> Tuple[np.ndarray, np.ndarray]:
    nper = min(200, ts_tn.shape[0])
    freqs, psd = signal.welch(ts_tn - ts_tn.mean(axis=0, keepdims=True), fs=fs, nperseg=nper, axis=0)
    mask = freqs <= max_hz
    f_sub, p_sub = freqs[mask], psd[mask]
    idx = np.argmax(p_sub, axis=0)
    return f_sub[idx], p_sub[idx, np.arange(ts_tn.shape[1])]


def run_fig4_slow_waves(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Fig. 4A-F: Slow-wave emergence across LR at G=3.55 and batched (G, LR) grid."""
    sc = data["sc"]
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    lr_traces = np.array([3.0, 40.0, 1500.0], dtype=np.float64)
    tau_traces = tau_decay_from_lr(lr_traces)
    ic_tr = _make_ic(n, j_init=0.75 * 3.55 * row_sum + 1.0, seed=42)
    ns_tr = build_hdmf_mosaic(sc, g_val=3.55, lr=40.0, dt=0.5, tavg_period=20.0)
    sw_tr = _run_sweep_cpu_or_gpu(
        ns_tr, 80000, params={"model.lr_j": lr_traces, "model.tau_j": tau_traces},
        ic0=ic_tr, monitor_period=40, n_workers=3, device="cpu",
    )
    re_tr, ri_tr, jg_tr = _extract_rates_from_sweep(sw_tr.tavg["ctx"], sc, 3.55)
    t_tr_ms = np.arange(re_tr.shape[1], dtype=np.float64) * 20.0
    traces = {
        float(lr): {"t_ms": t_tr_ms, "r_e": re_tr[i], "r_i": ri_tr[i], "j_g": jg_tr[i]}
        for i, lr in enumerate(lr_traces)
    }

    gs = np.linspace(0.5, 8.0, 8)
    lrs = np.logspace(0.0, 3.6, 8)
    g_flat = np.repeat(gs, len(lrs))
    lr_flat = np.tile(lrs, len(gs))
    tau_flat = tau_decay_from_lr(lr_flat)
    ns_g = build_hdmf_mosaic(sc, g_val=3.55, lr=10.0, dt=0.5, tavg_period=20.0)
    sw_g = _run_sweep_cpu_or_gpu(
        ns_g, 20000, params={"model.G": g_flat, "model.lr_j": lr_flat, "model.tau_j": tau_flat},
        ic0=ic_tr, monitor_period=40, n_workers=16, device="cpu",
    )
    re_g, _, _ = _extract_rates_from_sweep(sw_g.tavg["ctx"], sc, g_flat)
    pf = np.zeros((len(lrs), len(gs)))
    lp = np.zeros_like(pf)
    vf = np.zeros_like(pf)
    vp = np.zeros_like(pf)
    t_start = re_g.shape[1] // 3
    for idx in range(len(gs) * len(lrs)):
        gi, li = divmod(idx, len(lrs))
        f_pk, p_pk = _peak_freq_power(re_g[idx, t_start:], fs=50.0, max_hz=15.0)
        pf[li, gi] = f_pk.mean()
        lp[li, gi] = np.log10(np.maximum(p_pk.mean(), 1e-8))
        vf[li, gi] = f_pk.var()
        vp[li, gi] = p_pk.var()
    return {"traces": traces, "gs": gs, "lrs": lrs, "pf": pf, "lp": lp, "vf": vf, "vp": vp}


def _select_score_nodes(sc: np.ndarray, k: int) -> np.ndarray:
    """Greedy s-core peeling selecting the densest k-node core."""
    remaining = list(range(sc.shape[0]))
    while len(remaining) > k:
        sub = sc[np.ix_(remaining, remaining)]
        drop = int(np.argmin(sub.sum(axis=1)))
        remaining.pop(drop)
    return np.array(remaining, dtype=int)


def _select_nodes(sc: np.ndarray, k: int, mode: str, seed: int = 0) -> np.ndarray:
    if mode == "STR":
        return np.argsort(sc.sum(axis=1))[-k:]
    if mode == "S-CORE":
        return _select_score_nodes(sc, k)
    return np.random.default_rng(seed).choice(sc.shape[0], size=k, replace=False)


def run_fig5_heterogeneity(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Fig. 5A-D: Chimeric-like coexistence under heterogeneous regional LR (batched)."""
    sc = data["sc"]
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    ic_5 = _make_ic(n, j_init=0.75 * 3.55 * row_sum + 1.0, seed=42)

    sel_ex = _select_nodes(sc, 9, "STR")
    lr_ex = np.full(n, 100.0); lr_ex[sel_ex] = 1500.0
    lr_base = np.vstack([np.full(n, 100.0), np.full(n, 1500.0), lr_ex])
    tj_base = tau_decay_from_lr(lr_base)
    ns_b = build_hdmf_mosaic(sc, g_val=3.55, lr=100.0, dt=0.4, tavg_period=20.0)
    sw_b = _run_sweep_cpu_or_gpu(
        ns_b, 25000, params={"model.lr_j": lr_base, "model.tau_j": tj_base},
        ic0=ic_5, monitor_period=50, n_workers=3, device="cpu",
    )
    re_b, _, _ = _extract_rates_from_sweep(sw_b.tavg["ctx"], sc, 3.55)
    t_b_ms = np.arange(re_b.shape[1], dtype=np.float64) * 20.0
    sw_base = {"t_ms": t_b_ms, "r_e": re_b[0]}
    as_base = {"t_ms": t_b_ms, "r_e": re_b[1]}
    f_sw, p_sw = _peak_freq_power(re_b[0, 200:], fs=50.0)
    f_as, p_as = _peak_freq_power(re_b[1, 200:], fs=50.0)
    f_ex, p_ex = _peak_freq_power(re_b[2, 200:], fs=50.0)
    mu_sw, mu_as = float(f_sw.mean()), float(f_as.mean())
    denom = max(abs(mu_as - mu_sw), 1e-3)

    ks = [9, 10, 66, 81]
    lr_rows, meta = [], []
    for mode in ("STR", "S-CORE", "RANDOM"):
        for k in ks:
            idx = _select_nodes(sc, k, mode, seed=k)
            lr1 = np.full(n, 1500.0); lr1[idx] = 100.0
            lr_rows.append(lr1); meta.append(("a2s", mode, idx))
            lr2 = np.full(n, 100.0); lr2[idx] = 1500.0
            lr_rows.append(lr2); meta.append(("s2a", mode, idx))
    lr_mat = np.asarray(lr_rows, dtype=np.float64)
    tj_mat = tau_decay_from_lr(lr_mat)
    ns_r = build_hdmf_mosaic(sc, g_val=3.55, lr=100.0, dt=0.5, tavg_period=20.0)
    sw_r = _run_sweep_cpu_or_gpu(
        ns_r, 16000, params={"model.lr_j": lr_mat, "model.tau_j": tj_mat},
        ic0=ic_5, monitor_period=40, n_workers=16, device="cpu",
    )
    re_r, _, _ = _extract_rates_from_sweep(sw_r.tavg["ctx"], sc, 3.55)

    rti_a2s: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {m: [] for m in ("STR", "S-CORE", "RANDOM")}
    rti_s2a: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {m: [] for m in ("STR", "S-CORE", "RANDOM")}
    for i, (direction, mode, idx) in enumerate(meta):
        f_i, _ = _peak_freq_power(re_r[i, 160:], fs=50.0)
        comp = np.setdiff1d(np.arange(n), idx)
        pair = (
            np.clip(2.0 * (f_i[idx] - mu_sw) / denom - 1.0, -1.0, 1.0),
            np.clip(2.0 * (f_i[comp] - mu_sw) / denom - 1.0, -1.0, 1.0),
        )
        (rti_a2s if direction == "a2s" else rti_s2a)[mode].append(pair)
    return {
        "sw_base": sw_base, "as_base": as_base,
        "f_sw": f_sw, "p_sw": p_sw, "f_as": f_as, "p_as": p_as,
        "f_ex": f_ex, "p_ex": p_ex, "sel_ex": sel_ex,
        "ks": ks, "rti_a2s": rti_a2s, "rti_s2a": rti_s2a,
    }


def _eval_fc_fcd(
    bold_raw: np.ndarray,
    emp_fc: np.ndarray,
    emp_fcd: np.ndarray,
    *,
    burn_trs: int = 10,
    win: int = 30,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    b_filt = filter_bold_bandpass(bold_raw[burn_trs:], tr_s=2.0)
    fc = fcd_analyzer.compute_fc(b_filt, method="pearson", diag=0.0)
    fc = np.nan_to_num(fc, nan=0.0)
    iu = np.triu_indices(fc.shape[0], k=1)
    r_fc = float(stats.pearsonr(fc[iu], emp_fc[iu]).statistic) if np.std(fc[iu]) > 0 else 0.0
    fcd_v = compute_fcd_vec(b_filt, win=win, overlap=win - 1)
    ks = float(stats.ks_2samp(fcd_v, emp_fcd).statistic) if len(fcd_v) > 2 else 1.0
    return r_fc, ks, fc, fcd_v


def _sweep_fmri_grid(
    sc: np.ndarray,
    emp_fc: np.ndarray,
    emp_fcd: np.ndarray,
    is_hdmf: bool,
    *,
    sim_len_ms: float = 150000.0,
    burn_trs: int = 10,
    win: int = 30,
    device: str = "vulkan:0",
):
    gs = np.linspace(0.5, 3.5, 6)
    sec = np.logspace(-0.2, 2.5, 6) if is_hdmf else np.linspace(0.2, 1.0, 6)
    row_sum = sc.sum(axis=1)
    g_flat = np.repeat(gs, len(sec))
    s_flat = np.tile(sec, len(gs))
    nstep = int(round(sim_len_ms / 1.0))
    if is_hdmf:
        ns = build_hdmf_mosaic(sc, g_val=1.1, lr=0.8, dt=1.0, tavg_period=2000.0)
        ic = _make_ic(sc.shape[0], j_init=0.75 * 1.1 * row_sum + 1.0, seed=0)
        sw = _run_sweep_cpu_or_gpu(
            ns, nstep,
            params={"model.G": g_flat, "model.lr_j": s_flat, "model.tau_j": tau_decay_from_lr(s_flat)},
            ic0=ic, monitor_period=2000, n_workers=16, device=device,
        )
    else:
        ns = build_hdmf_mosaic(sc, g_val=1.0, alpha=0.7, with_plasticity=False, dt=1.0, tavg_period=2000.0)
        ic = _make_ic(sc.shape[0], j_init=0.7 * 1.0 * row_sum + 1.0, seed=0)
        jstat = s_flat[:, None] * g_flat[:, None] * row_sum[None, :] + 1.0
        sw = _run_sweep_cpu_or_gpu(
            ns, nstep,
            params={"model.G": g_flat, "model.J_static": jstat},
            ic0=ic, monitor_period=2000, n_workers=16, device=device,
        )
    arr = sw.tavg["ctx"]
    re_all, _, _ = _extract_rates_from_sweep(arr, sc, g_flat)
    fc_mat = np.zeros((len(sec), len(gs)))
    ks_mat = np.zeros_like(fc_mat)
    pf_mat = np.zeros_like(fc_mat)
    for idx in range(len(gs) * len(sec)):
        gi, si = divmod(idx, len(sec))
        bold = bold_from_vq(np.asarray(arr[idx, :, 3, :, 0], dtype=np.float64), np.asarray(arr[idx, :, 4, :, 0], dtype=np.float64))
        r_fc, ks, _, _ = _eval_fc_fcd(bold, emp_fc, emp_fcd, burn_trs=burn_trs, win=win)
        fc_mat[si, gi], ks_mat[si, gi] = r_fc, ks
        f_pk, _ = _peak_freq_power(re_all[idx, burn_trs:], fs=0.5, max_hz=0.25)
        pf_mat[si, gi] = f_pk.mean()
    return gs, sec, fc_mat, ks_mat, pf_mat


def _overlap_curves(fc_m: np.ndarray, ks_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pcts = np.arange(10, 101, 5)
    best_fc, best_ks = [], []
    for p in pcts:
        fc_thr = np.percentile(fc_m, 100 - p)
        ks_thr = np.percentile(ks_m, p)
        mask = (fc_m >= fc_thr) & (ks_m <= ks_thr)
        if np.any(mask):
            best_fc.append(float(fc_m[mask].max()))
            best_ks.append(float(ks_m[mask].min()))
        else:
            best_fc.append(np.nan)
            best_ks.append(np.nan)
    return pcts, np.array(best_fc), np.array(best_ks)


def run_fig6_fmri_fit(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Fig. 6A-F & Supp. Fig. S7: Batched ``150 s`` FC/FCD fit (``130 s`` post-burn-in, ``win=30`` TR = 60 s)."""
    sc, emp_fc, emp_fcd = data["sc"], data["emp_fc"], data["emp_fcd_vec"]
    row_sum = sc.sum(axis=1)
    sim_len_ms, burn_trs, win = 150000.0, 10, 30
    device = "vulkan:0"
    g_h, lr_h, fc_h, ks_h, pf_h = _sweep_fmri_grid(sc, emp_fc, emp_fcd, True, sim_len_ms=sim_len_ms, burn_trs=burn_trs, win=win, device=device)
    g_d, al_d, fc_d, ks_d, _ = _sweep_fmri_grid(sc, emp_fc, emp_fcd, False, sim_len_ms=sim_len_ms, burn_trs=burn_trs, win=win, device=device)

    seeds = list(range(10))
    nstep = int(round(sim_len_ms / 1.0))
    ns_d = build_hdmf_mosaic(sc, g_val=1.0, alpha=0.7, with_plasticity=False, dt=1.0, tavg_period=2000.0)
    ic_d = _make_ic(sc.shape[0], j_init=0.7 * 1.0 * row_sum + 1.0, seed=0)
    sw_d = _run_sweep_cpu_or_gpu(ns_d, nstep, seeds=seeds, ic0=ic_d, monitor_period=2000, n_workers=10, device=device)

    ns_h = build_hdmf_mosaic(sc, g_val=1.1, lr=0.8, dt=1.0, tavg_period=2000.0)
    ic_h = _make_ic(sc.shape[0], j_init=0.75 * 1.1 * row_sum + 1.0, seed=0)
    sw_h = _run_sweep_cpu_or_gpu(ns_h, nstep, seeds=seeds, ic0=ic_h, monitor_period=2000, n_workers=10, device=device)

    seed_fc_d, seed_ks_d, seed_fc_h, seed_ks_h = [], [], [], []
    pooled_fcd_d, pooled_fcd_h = [], []
    last_fc_d = last_fc_h = None
    for i in range(len(seeds)):
        bd = bold_from_vq(np.asarray(sw_d.tavg["ctx"][i, :, 3, :, 0], dtype=np.float64), np.asarray(sw_d.tavg["ctx"][i, :, 4, :, 0], dtype=np.float64))
        bh = bold_from_vq(np.asarray(sw_h.tavg["ctx"][i, :, 3, :, 0], dtype=np.float64), np.asarray(sw_h.tavg["ctx"][i, :, 4, :, 0], dtype=np.float64))
        rfd, ksd, fcd_mat, fcd_vd = _eval_fc_fcd(bd, emp_fc, emp_fcd, burn_trs=burn_trs, win=win)
        rfh, ksh, fch_mat, fcd_vh = _eval_fc_fcd(bh, emp_fc, emp_fcd, burn_trs=burn_trs, win=win)
        seed_fc_d.append(rfd); seed_ks_d.append(ksd)
        seed_fc_h.append(rfh); seed_ks_h.append(ksh)
        pooled_fcd_d.append(fcd_vd); pooled_fcd_h.append(fcd_vh)
        last_fc_d, last_fc_h = fcd_mat, fch_mat
    return {
        "emp_fc": emp_fc, "emp_fcd": emp_fcd,
        "g_h": g_h, "lr_h": lr_h, "fc_h": fc_h, "ks_h": ks_h, "pf_h": pf_h,
        "g_d": g_d, "al_d": al_d, "fc_d": fc_d, "ks_d": ks_d,
        "seed_fc_d": np.array(seed_fc_d), "seed_ks_d": np.array(seed_ks_d),
        "seed_fc_h": np.array(seed_fc_h), "seed_ks_h": np.array(seed_ks_h),
        "dmf_fc": last_fc_d, "hdmf_fc": last_fc_h,
        "dmf_fcd": np.concatenate(pooled_fcd_d), "hdmf_fcd": np.concatenate(pooled_fcd_h),
        "sim_len_s": sim_len_ms / 1000.0, "win_trs": win,
    }


def run_supplemental_experiments(data: Dict[str, np.ndarray]) -> Dict[str, object]:
    """Supp. Figs. S1, S2, S4, S6, S8 (batched via ``backend.sweep``)."""
    sc = data["sc"]
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    # S1: alternative target rates (LR=35, 20 s horizon, with_decay=True; batched)
    rhos_s1 = np.array([1.5, 5.0, 6.88], dtype=np.float64)
    ic_s1 = _make_ic(n, j_init=0.75 * 2.5 * row_sum + 1.0, seed=42)
    ns_s1 = build_hdmf_mosaic(sc, g_val=2.5, lr=35.0, dt=0.5, tavg_period=40.0)
    sw_s1 = _run_sweep_cpu_or_gpu(ns_s1, 40000, params={"model.obj_rate": rhos_s1}, ic0=ic_s1, monitor_period=80, n_workers=3, device="cpu")
    re_s1, _, _ = _extract_rates_from_sweep(sw_s1.tavg["ctx"], sc, 2.5)
    t_s1 = np.arange(re_s1.shape[1], dtype=np.float64) * 40.0
    s1 = {float(rho): {"t_ms": t_s1, "r_e": re_s1[i]} for i, rho in enumerate(rhos_s1)}

    # S2: with vs without decay (20 s horizon at LR=3.5; batched)
    ns_s2 = build_hdmf_mosaic(sc, g_val=2.5, lr=3.5, dt=0.5, tavg_period=40.0)
    sw_s2 = _run_sweep_cpu_or_gpu(ns_s2, 40000, params={"model.with_decay": np.array([1.0, 0.0])}, ic0=ic_s1, monitor_period=80, n_workers=2, device="cpu")
    re_s2, _, _ = _extract_rates_from_sweep(sw_s2.tavg["ctx"], sc, 2.5)
    t_s2 = np.arange(re_s2.shape[1], dtype=np.float64) * 40.0
    s2_with = {"t_ms": t_s2, "r_e": re_s2[0]}
    s2_no = {"t_ms": t_s2, "r_e": re_s2[1]}

    # S4: independent per-node OU dynamic gain comparing HDMF vs Static DMF (same seed; batched)
    ic_s4 = _make_ic(n, j_init=0.75 * 2.55 * row_sum + 1.0, seed=42, wg_init=0.25)
    ns_s4 = build_hdmf_mosaic(
        sc, g_val=2.55, lr=35.0, d_rec=data["receptor_5ht2a"],
        use_dyn_gain=True, wg_mean=0.25, sigma_wg=0.004, dt=0.5, tavg_period=40.0, seed=42,
    )
    sw_s4 = _run_sweep_cpu_or_gpu(
        ns_s4, 32000, params={"model.with_plasticity": np.array([1.0, 0.0])},
        ic0=ic_s4, monitor_period=80, n_workers=2, device="cpu",
    )
    j_s4_arr = np.broadcast_to((0.75 * 2.55 * row_sum + 1.0)[None, :], (2, n))
    re_s4_h, _, _ = _extract_rates_from_sweep(sw_s4.tavg["ctx"][:1], sc, 2.55, d_rec=data["receptor_5ht2a"], use_dyn_gain=True)
    re_s4_s, _, _ = _extract_rates_from_sweep(sw_s4.tavg["ctx"][1:2], sc, 2.55, j_override=j_s4_arr[:1], d_rec=data["receptor_5ht2a"], use_dyn_gain=True)
    t_s4 = np.arange(re_s4_h.shape[1], dtype=np.float64) * 40.0
    wg_s4 = np.asarray(sw_s4.tavg["ctx"][0, :, 5, :, 0], dtype=np.float64)
    s4 = {"t_ms": t_s4, "r_e": re_s4_h[0], "wgain_dyn": wg_s4}
    s4_sta = {"t_ms": t_s4, "r_e": re_s4_s[0], "wgain_dyn": np.asarray(sw_s4.tavg["ctx"][1, :, 5, :, 0], dtype=np.float64)}
    # S6: alternative 68-region connectome calibration
    conn68 = Connectivity.from_file("connectivity_68.zip"); conn68.configure()
    w68 = np.array(conn68.weights, dtype=np.float64); np.fill_diagonal(w68, 0.0)
    w68 = 0.2 * (w68 / w68.max())
    lrs68, taus68 = np.logspace(0.0, 2.0, 10), np.logspace(3.0, 5.5, 10)
    mm68, _ = _sweep_grid_mismatch(w68, lrs68, taus68, np.array([1.0, 3.0, 5.0]))
    # S8: heterogeneous target rates rho_i with decay disabled (with_decay=False).
    # With decay enabled, dj_g = 0 produces a steady-state decay-balance offset
    # r_e - obj_rate = J / (tau_j * lr * r_i * 1e-6) (~+0.92 Hz at LR=35, tau_j=9.3 s, J=1.5, r_i=5 Hz),
    # NOT Jensen bias; disabling decay eliminates that offset so achieved rates track rho_i.
    rng = np.random.default_rng(12)
    rho_vec = np.clip(3.44 + rng.normal(0.0, 0.8, size=sc.shape[0]), 1.5, 6.0)
    s8_ns = build_hdmf_mosaic(sc, g_val=2.0, lr=35.0, obj_rate=rho_vec, with_decay=False, dt=0.4, tavg_period=40.0, seed=42)
    s8_ns.subnets[0].scheme = _hdmf_scheme(dt=0.4, sigma=0.003, seed=42)
    s8_sim = Simulator(nets=s8_ns, simulation_length=20000.0, backend="cpp").configure()
    j_init_s8 = 0.75 * 2.0 * sc.sum(axis=1) + 1.0
    s8_sim.run(initial_conditions=[_make_ic(sc.shape[0], j_init=j_init_s8, seed=42)], random_state=42)
    t_s8, y_s8 = s8_sim.local_results["ctx"][0]
    se_s8, si_s8, jg_s8, bwv_s8, bwq_s8, wgd_s8 = [y_s8[:, k, :, 0] for k in range(6)]
    re_s8, ri_s8 = firing_rates_from_states(se_s8, si_s8, jg_s8, sc, 2.0, 0.0, 0.0)
    s8 = {"t_ms": t_s8, "r_e": re_s8, "r_i": ri_s8, "j_g": jg_s8, "wgain_dyn": wgd_s8, "bold": bold_from_vq(bwv_s8, bwq_s8), "backend": s8_sim.backend}
    return {"s1": s1, "s2_with": s2_with, "s2_no": s2_no, "s4": s4, "s4_sta": s4_sta,
            "lrs68": lrs68, "taus68": taus68, "mm68": mm68, "rho_vec": rho_vec, "s8": s8}


def plot_fig1c(ex: Dict[str, np.ndarray]) -> plt.Figure:
    """Fig. 1C: Example whole-brain average r^(E), r^(I), and dynamic J."""
    burn = min(100, len(ex["t_ms"]) // 4)
    t_s = ex["t_ms"][burn:] / 1000.0
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    ax.plot(t_s, ex["r_e"][burn:].mean(axis=1), color="#e6ab02", lw=1.6, label=r"$r^{(E)}$ (Hz)")
    ax.plot(t_s, ex["r_i"][burn:].mean(axis=1), color="#377eb8", lw=1.4, label=r"$r^{(I)}$ (Hz)")
    ax2 = ax.twinx()
    ax2.plot(t_s, ex["j_g"][burn:].mean(axis=1), color="#2ca02c", lw=1.6, label=r"Dynamic $J_i$")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Firing rate (Hz)"); ax2.set_ylabel("Inhibitory weight $J$")
    ax.axhline(3.44, color="#666", ls=":", lw=1.0, label=r"Target $\rho = 3.44$ Hz")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=4, fontsize=8.5)
    ax.set_title("Mindlin et al. (2026) Fig. 1C — Homeostatic Inhibitory Plasticity Time Series", fontweight="bold", pad=26)
    fig.tight_layout()
    return fig


def plot_fig2(res: Dict[str, object]) -> plt.Figure:
    """Fig. 2A-D: Homeostatic calibration, dynamic vs static FIC, and stability."""
    lrs, taus = res["lrs"], res["taus"]
    lr_opt, interior, slope, intercept = _fit_calibration_ridge(lrs, taus, res["mean_mm"])
    fit_lbl = f"ln(τ)={slope:.2f} ln(LR)+{intercept:.2f} (interior)"

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    im0 = axes[0, 0].pcolormesh(lrs, taus, res["mean_mm"], cmap="seismic", vmin=-100, vmax=100, shading="auto")
    axes[0, 0].plot(lr_opt[interior], taus[interior], "o", color="#2ca02c", ms=4.5, label="Min |mismatch| (interior)")
    if not np.all(interior):
        axes[0, 0].plot(lr_opt[~interior], taus[~interior], "x", color="#ffffff", markeredgecolor="#111111", ms=5.0, mew=1.4, label="Boundary-clipped")
    axes[0, 0].plot(lrs, np.exp(intercept + slope * np.log(lrs)), color="#116611", lw=1.6, label=fit_lbl)
    axes[0, 0].plot(lrs, tau_decay_from_lr(lrs), "k--", lw=1.3, label=f"Paper ref (slope={AAL_FIT_SLOPE:.2f})")
    axes[0, 0].set_xscale("log"); axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlim(lrs.min(), lrs.max()); axes[0, 0].set_ylim(taus.min(), taus.max())
    axes[0, 0].set_xlabel("Learning Rate"); axes[0, 0].set_ylabel("Decay")
    axes[0, 0].set_title("A  Mean homeostatic fit", fontweight="bold")
    axes[0, 0].legend(fontsize=6.4, frameon=True, loc="lower left")
    fig.colorbar(im0, ax=axes[0, 0], label="% Firing Rate Mismatch")

    im1 = axes[0, 1].pcolormesh(lrs, taus, res["std_mm"], cmap="magma", shading="auto")
    axes[0, 1].plot(lr_opt[interior], taus[interior], "o", color="#2ca02c", ms=4)
    axes[0, 1].set_xscale("log"); axes[0, 1].set_yscale("log")
    axes[0, 1].set_xlabel("Learning Rate"); axes[0, 1].set_ylabel("Decay")
    axes[0, 1].set_title("B  SD of homeostatic fit across G", fontweight="bold")
    fig.colorbar(im1, ax=axes[0, 1], label="SD")

    ax_c = axes[1, 0]; ax_c2 = ax_c.twinx()
    ax_c.plot(res["gs"], res["corrs"], "o-", ms=3.5, color="#ff7f0e", lw=2.0, label="Correlation (G>0)")
    ax_c2.plot(res["gs"], res["mses"], color="#1f77b4", lw=2.0, label="MSE")
    ax_c.set_xlabel("G"); ax_c.set_ylabel("Correlation", color="#ff7f0e")
    ax_c2.set_ylabel("MSE", color="#1f77b4")
    ax_c.set_title("C  Dynamic & Static FIC relation", fontweight="bold")
    hc1, lc1 = ax_c.get_legend_handles_labels(); hc2, lc2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(hc1 + hc2, lc1 + lc2, frameon=False, fontsize=7.5, loc="center left")

    ax_d = axes[1, 1]
    ax_d.plot(res["gs"], res["mm_dyn"], color="#e6ab02", lw=2.2, label=f"HDMF (LR={res.get('lr_fig2d', 3.5):.0f})")
    ax_d.plot(res["gs"], res["mm_sta"], color="#1b9e77", lw=2.0, ls="--", label="DMF (static)")
    ax_d.plot(res["gs"], res["mm_mix"], color="#222222", lw=2.0, ls=":", label="Mixed")
    ax_d.axhline(0.0, color="#888", ls=":", lw=0.8)
    ax_d.set_xlabel("G"); ax_d.set_ylabel("% Firing Rate Mismatch")
    ax_d.set_title(f"D  Homeostatic Stability (LR={res.get('lr_fig2d', 3.5):.0f}, Target: 3.44 Hz)", fontweight="bold", fontsize=9.8)
    ax_d.legend(frameon=False, fontsize=7.6, loc="upper left"); ax_d.grid(alpha=0.25)
    ins_d = ax_d.inset_axes([0.10, 0.24, 0.44, 0.42])
    ins_d.plot(res["gs"], res["mm_dyn"], color="#e6ab02", lw=1.8)
    ins_d.plot(res["gs"], res["mm_sta"], color="#1b9e77", lw=1.5, ls="--")
    ins_d.plot(res["gs"], res["mm_mix"], color="#222222", lw=1.5, ls=":")
    ins_d.axhline(0.0, color="#888", ls=":", lw=0.7)
    ins_d.set_ylim(-65.0, 65.0)
    ins_d.set_title("Zoom [-65, +65]%", fontsize=6.8, pad=2)
    ins_d.tick_params(labelsize=6.0)
    ins_d.grid(alpha=0.2)

    fig.suptitle("Mindlin et al. (2026) Fig. 2 — Local Inhibitory Plasticity Controls Homeostasis", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig3_neuromod(res: Dict[str, object]) -> plt.Figure:
    """Fig. 3B-C: DMF vs HDMF firing rate vs 5-HT2A receptor density."""
    gains, rec = res["gains"], res["rec"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "dmf", "B  DMF (Static FIC)"), (axes[1], "hdmf", "C  HDMF (Dynamic FIC)")):
        for wg, col in zip(gains, colors):
            y = res[key][wg]
            m, b = np.polyfit(rec, y, 1)
            ax.scatter(rec, y, s=14, alpha=0.65, color=col, label=f"gain={wg:.2f}")
            xr = np.array([rec.min(), rec.max()])
            ax.plot(xr, m * xr + b, color=col, lw=1.6)
        ax.set_xlabel("Receptor Density (AU)")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Average Firing Rate (Hz)")
    axes[0].legend(frameon=True, fontsize=7.5)
    ins = axes[1].inset_axes([0.36, 0.42, 0.60, 0.52])
    for wg, col in zip(gains, colors):
        y = res["hdmf"][wg]
        m, b = np.polyfit(rec, y, 1)
        ins.scatter(rec, y, s=8, alpha=0.6, color=col)
        xr = np.array([rec.min(), rec.max()])
        ins.plot(xr, m * xr + b, color=col, lw=1.1)
    ins.axhline(3.44, color="#555", ls=":", lw=0.9)
    ins.text(rec.max(), 3.44, " 3.44 Hz", va="bottom", ha="right", fontsize=6.0, color="#444")
    ins.set_title("HDMF zoomed", fontsize=8); ins.tick_params(labelsize=6.5)
    fig.suptitle("Mindlin et al. (2026) Fig. 3 — Neuromodulation via 5-HT2A Receptor Map", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_supp_fig3_neuromod(res: Dict[str, object]) -> plt.Figure:
    """Supp. Fig. S3: Static vs Mixed vs Dynamic FIC across neuromodulatory gains."""
    gains = res["gains"]
    fig_s3, ax_s = plt.subplots(figsize=(6.5, 4.0))
    for key, lbl, col, ls in (("dmf", "Static DMF", "#1b9e77", "--"), ("hdmf", "HDMF", "#e6ab02", "-"), ("mix", "Mixed", "#222", ":")):
        ax_s.plot(gains, [res[key][wg].mean() for wg in gains], "o" + ls, color=col, lw=1.8, label=lbl)
    ax_s.set_xlabel("Neuromodulatory gain"); ax_s.set_ylabel("Whole-brain mean rate (Hz)")
    ax_s.set_title("Mindlin et al. (2026) Supp. Fig. S3 — Static vs Mixed vs Dynamic FIC", fontweight="bold")
    ax_s.legend(frameon=False); ax_s.grid(alpha=0.25); fig_s3.tight_layout()
    return fig_s3


def plot_fig4(res: Dict[str, object]) -> plt.Figure:
    """Fig. 4A-F: Slow-wave emergence traces, spectra, and (G, LR) maps."""
    fig = plt.figure(figsize=(12, 9.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.0, 1.0], hspace=0.46, wspace=0.3)
    sub_a = gs[0, 0].subgridspec(3, 1, hspace=0.88)
    tcols = {3.0: "#d95f02", 40.0: "#e78ac3", 1500.0: "#a6761d"}
    ax_b = fig.add_subplot(gs[0, 1])
    for row, lr in enumerate((3.0, 40.0, 1500.0)):
        tr = res["traces"][lr]
        ax = fig.add_subplot(sub_a[row, 0])
        r_m = tr["r_e"].mean(axis=1)
        ax.plot(tr["t_ms"] / 1000.0, r_m, color=tcols[lr], lw=0.9)
        ax.set_ylabel("Hz", fontsize=7)
        prefix = "A  " if row == 0 else ""
        ax.set_title(f"{prefix}G=3.55, LR={lr}", fontsize=8.2, fontweight="bold" if row == 0 else "normal", pad=3)
        ax.tick_params(labelsize=7)
        if row < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)", fontsize=8)
        freqs, psd = signal.welch(r_m[200:] - r_m[200:].mean(), fs=50.0, nperseg=min(400, len(r_m) - 200))
        ax_b.semilogy(freqs, psd + 1e-8, color=tcols[lr], lw=1.6, label=f"LR={lr}")
    ax_b.set_xlim(0, 5); ax_b.set_xlabel("Frequency (Hz)"); ax_b.set_ylabel("Power")
    ax_b.set_title("B  Power Spectrum Across LR Values", fontweight="bold")
    ax_b.legend(frameon=False, fontsize=8); ax_b.grid(alpha=0.25)

    maps = [
        (gs[1, 0], res["pf"], "C  Highest power frequency", "Hz", "viridis"),
        (gs[1, 1], res["lp"], "D  Highest power reached", "Log(Power)", "viridis"),
        (gs[2, 0], res["vf"], "E  Variance of frequencies", "Var(Freq)", "magma"),
        (gs[2, 1], res["vp"], "F  Variance of power", "Var(Power)", "magma"),
    ]
    for slot, mat, title, cbar_lbl, cmap in maps:
        ax = fig.add_subplot(slot)
        im = ax.pcolormesh(res["gs"], res["lrs"], mat, cmap=cmap, shading="auto")
        ax.set_yscale("log"); ax.set_xlabel("G"); ax.set_ylabel("LR")
        ax.set_title(title, fontweight="bold")
        fig.colorbar(im, ax=ax, label=cbar_lbl)
    fig.suptitle("Mindlin et al. (2026) Fig. 4 — Emergence of Whole-Brain Slow Waves", fontsize=12, fontweight="bold")
    return fig


def plot_fig5(res: Dict[str, object]) -> plt.Figure:
    """Fig. 5A-D: Heterogeneous LR chimeric-like states and RTI analysis."""
    fig = plt.figure(figsize=(12.2, 9.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.0], hspace=0.52, wspace=0.3, right=0.87)

    sub_a = gs[0, 0].subgridspec(2, 1, hspace=0.72)
    ax1 = fig.add_subplot(sub_a[0, 0])
    t1 = res["sw_base"]["t_ms"][-150:] - res["sw_base"]["t_ms"][-150]
    ax1.plot(t1, res["sw_base"]["r_e"][-150:].mean(axis=1), color="#c9b037", lw=1.0)
    ax1.set_title("A  Slow wave (LR=100)", fontsize=9, fontweight="bold", pad=4); ax1.set_ylabel("Hz", fontsize=8)
    ax1.set_xticklabels([])
    ax2 = fig.add_subplot(sub_a[1, 0])
    ax2.plot(t1, res["as_base"]["r_e"][-150:].mean(axis=1), color="#6c5b7b", lw=0.9)
    ax2.set_title("Asynch (LR=1500)", fontsize=9, fontweight="bold", pad=4); ax2.set_xlabel("Time (ms)", fontsize=8); ax2.set_ylabel("Hz", fontsize=8)

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(res["f_as"], np.log10(res["p_as"] + 1e-8), c="#6c5b7b", alpha=0.5, s=22, label="Asynch - Uniform")
    ax_b.scatter(res["f_sw"], np.log10(res["p_sw"] + 1e-8), c="#c9b037", alpha=0.5, s=22, label="SW - Uniform")
    unsel = np.setdiff1d(np.arange(len(res["f_ex"])), res["sel_ex"])
    ax_b.scatter(res["f_ex"][res["sel_ex"]], np.log10(res["p_ex"][res["sel_ex"]] + 1e-8), marker="^", c="#2ca02c", s=45, label="Selected")
    ax_b.scatter(res["f_ex"][unsel], np.log10(res["p_ex"][unsel] + 1e-8), c="#2ca02c", alpha=0.6, s=20, label="Not Selected")
    ax_b.set_xlabel("Frequency (Hz)"); ax_b.set_ylabel("Log(Power)")
    ax_b.set_title("B  Frequency & Log(Power) with Heterogeneity", fontweight="bold")
    ax_b.legend(frameon=False, fontsize=7.5)

    for row, (key, title, xlabel) in enumerate((
        ("rti_a2s", "C  Heterogenizing an Asynch regime (put nodes in SW)", "Nodes put in SW regime"),
        ("rti_s2a", "D  Heterogenizing a SW regime (put nodes in Asynch)", "Nodes put in Asynch regime"),
    )):
        ax = fig.add_subplot(gs[row + 1, :])
        colors = {"STR": "#2ca02c", "S-CORE": "#800080", "RANDOM": "#7f7f7f"}
        offsets = {"STR": -0.22, "S-CORE": 0.0, "RANDOM": 0.22}
        rng = np.random.default_rng(0)
        for ki, k in enumerate(res["ks"]):
            for mode in ("STR", "S-CORE", "RANDOM"):
                sel_rti, uns_rti = res[key][mode][ki]
                xs = ki + offsets[mode] + rng.uniform(-0.06, 0.06, size=len(sel_rti))
                xu = ki + offsets[mode] + rng.uniform(-0.06, 0.06, size=len(uns_rti))
                ax.scatter(xs, sel_rti, marker="v", s=24, alpha=0.55, color=colors[mode], label=mode if ki == 0 else None)
                ax.scatter(xu, uns_rti, marker="o", s=14, alpha=0.35, color=colors[mode])
        ax.axhline(1.0, ls="--", color="#555", lw=0.8)
        ax.axhline(-1.0, ls="--", color="#c9b037", lw=0.8)
        ax.set_xticks(range(len(res["ks"]))); ax.set_xticklabels([str(k) for k in res["ks"]])
        ax.set_ylim(-1.18, 1.18); ax.set_ylabel("Regime Type Index"); ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8,
                  loc="center left", bbox_to_anchor=(1.015, 0.5))
    fig.suptitle("Mindlin et al. (2026) Fig. 5 — Regional Heterogeneity & Chimeric-Like States", fontsize=12, fontweight="bold")
    return fig


def _plot_paired_violin(ax, dmf_vals, hdmf_vals, ylabel: str, title: str):
    vp = ax.violinplot([dmf_vals, hdmf_vals], positions=[0, 1], showmeans=True)
    for body, col in zip(vp["bodies"], ("#1b9e77", "#e6ab02")):
        body.set_facecolor(col); body.set_alpha(0.75)
    for a, b in zip(dmf_vals, hdmf_vals):
        ax.plot([0, 1], [a, b], color="#888", alpha=0.35, lw=0.8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["DMF", "HDMF"])
    ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold", fontsize=9.5)


def plot_fig6_fmri(res: Dict[str, object]) -> plt.Figure:
    """Fig. 6A-E: FC/FCD overlap, paired seed violins (FC & KS), dom freq, and FC matrices."""
    pcts, fc_oh, ks_oh = _overlap_curves(res["fc_h"], res["ks_h"])
    _, fc_od, ks_od = _overlap_curves(res["fc_d"], res["ks_d"])

    fig = plt.figure(figsize=(14.2, 9.8))
    gs = fig.add_gridspec(3, 12, hspace=0.52, wspace=2.25)
    ax_a = fig.add_subplot(gs[0, 0:3])
    ax_a.plot(pcts, fc_oh, color="#e6ab02", lw=2.0, label="HDMF")
    ax_a.plot(pcts, fc_od, color="#1b9e77", lw=2.0, label="DMF")
    ax_a.set_xlabel("Top X% overlap"); ax_a.set_ylabel("Max FC corr")
    ax_a.set_title("A  FC Optimal", fontweight="bold", fontsize=9.5); ax_a.legend(frameon=False, fontsize=8)

    ax_b = fig.add_subplot(gs[0, 3:6])
    ax_b.plot(pcts, ks_oh, color="#e6ab02", lw=2.0, label="HDMF")
    ax_b.plot(pcts, ks_od, color="#1b9e77", lw=2.0, label="DMF")
    ax_b.set_xlabel("Top X% overlap"); ax_b.set_ylabel("Min FCD KS")
    ax_b.set_title("B  FCD Optimal", fontweight="bold", fontsize=9.5)

    _plot_paired_violin(fig.add_subplot(gs[0, 6:9]), res["seed_fc_d"], res["seed_fc_h"], "FC Correlation", "C  Seed FC")
    _plot_paired_violin(fig.add_subplot(gs[0, 9:12]), res["seed_ks_d"], res["seed_ks_h"], "FCD KS", "D  Seed FCD KS")

    ax_e = fig.add_subplot(gs[1, :])
    im_e = ax_e.pcolormesh(res["g_h"], res["lr_h"], res["pf_h"], cmap="viridis", shading="auto")
    ax_e.plot(1.1, 0.8, "*", color="#ffd700", ms=15, markeredgecolor="k", label="Paper optimum (G=1.1, LR=0.8)")
    ax_e.set_yscale("log"); ax_e.set_xlabel("G"); ax_e.set_ylabel("LR")
    ax_e.set_title("E  HDMF Dominant Frequency with Joint-Fit Optimum", fontweight="bold")
    ax_e.legend(frameon=True, fontsize=8, loc="upper right"); fig.colorbar(im_e, ax=ax_e, label="Peak Freq (Hz)")

    for col, (title, mat) in enumerate((("Empirical FC", res["emp_fc"]), ("DMF FC", res["dmf_fc"]), ("HDMF FC", res["hdmf_fc"]))):
        ax = fig.add_subplot(gs[2, col * 4 : (col + 1) * 4])
        im = ax.imshow(mat, cmap="viridis", vmin=-0.2, vmax=0.9)
        ax.set_title(f"F  {title}" if col == 0 else title, fontweight="bold", fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Mindlin et al. (2026) Fig. 6 — Resting-State fMRI Fit (AAL-90)", fontsize=12, fontweight="bold")
    return fig


def plot_supp_fig7_grids(res: Dict[str, object]) -> plt.Figure:
    """Supp. Fig. S7: Separate FC correlation and FCD KS parameter grids."""
    fig_s7, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    specs = [
        (axes[0, 0], res["g_d"], res["al_d"], res["fc_d"], "Static DMF — FC Corr", "alpha", "viridis"),
        (axes[0, 1], res["g_d"], res["al_d"], res["ks_d"], "Static DMF — FCD KS", "alpha", "magma_r"),
        (axes[1, 0], res["g_h"], res["lr_h"], res["fc_h"], "HDMF — FC Corr", "LR", "viridis"),
        (axes[1, 1], res["g_h"], res["lr_h"], res["ks_h"], "HDMF — FCD KS", "LR", "magma_r"),
    ]
    for ax, gx, gy, mat, title, yl, cmap in specs:
        im = ax.pcolormesh(gx, gy, mat, cmap=cmap, shading="auto")
        if yl == "LR":
            ax.set_yscale("log")
        ax.set_xlabel("G"); ax.set_ylabel(yl); ax.set_title(title, fontweight="bold")
        fig_s7.colorbar(im, ax=ax)
    fig_s7.suptitle("Mindlin et al. (2026) Supp. Fig. S7 — Separate FC and FCD Grids", fontsize=11, fontweight="bold")
    fig_s7.tight_layout()
    return fig_s7


def plot_fig6f_fcd_hist(res: Dict[str, object]) -> plt.Figure:
    """Fig. 6F: Pooled FCD histograms for Empirical, DMF, and HDMF with KS stats."""
    ks_d = float(stats.ks_2samp(res["dmf_fcd"], res["emp_fcd"]).statistic)
    ks_h = float(stats.ks_2samp(res["hdmf_fcd"], res["emp_fcd"]).statistic)
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    bins = np.linspace(0, 1, 40)
    ax.hist(res["emp_fcd"], bins=bins, density=True, alpha=0.55, color="#1f77b4", label="Empirical (AAL-90)")
    ax.hist(res["dmf_fcd"], bins=bins, density=True, alpha=0.55, color="#1b9e77", label=f"DMF (KS={ks_d:.3f})")
    ax.hist(res["hdmf_fcd"], bins=bins, density=True, alpha=0.55, color="#e6ab02", label=f"HDMF (KS={ks_h:.3f})")
    ax.set_xlabel("FCD Values"); ax.set_ylabel("Density")
    sim_s = res.get("sim_len_s", 120.0)
    win_trs = res.get("win_trs", 30)
    ax.set_title(f"Mindlin et al. (2026) Fig. 6F — Pooled FCD ({sim_s:.0f} s, win={win_trs} TR = {win_trs*2} s)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left"); fig.tight_layout()
    return fig


def plot_supplemental_figs(supp: Dict[str, object]) -> plt.Figure:
    """Combined panel figure for Supp. Figs. S1, S2, S4, S6, S8."""
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))
    ax = axes[0, 0]
    for rho, r in supp["s1"].items():
        ax.plot(r["t_ms"] / 1000.0, r["r_e"].mean(axis=1), lw=1.2, label=f"ρ={rho} Hz")
        ax.axhline(rho, ls=":", lw=0.7, color="#888")
    ax.set_title("S1  Target firing rates ρ"); ax.set_xlabel("Time (s)"); ax.set_ylabel(r"Mean $r^{(E)}$ (Hz)"); ax.legend(fontsize=7.5, frameon=False)

    ax = axes[0, 1]
    ax.plot(supp["s2_with"]["t_ms"] / 1000.0, supp["s2_with"]["r_e"].mean(axis=1), label="With decay", color="#e6ab02")
    ax.plot(supp["s2_no"]["t_ms"] / 1000.0, supp["s2_no"]["r_e"].mean(axis=1), label="No decay", color="#d95f02", ls="--")
    ax.axhline(3.44, ls=":", color="#444")
    ax.set_title("S2  Decay vs No Decay"); ax.set_xlabel("Time (s)"); ax.legend(fontsize=7.5, frameon=False)

    ax = axes[0, 2]
    t4 = supp["s4"]["t_ms"] / 1000.0
    ax.axvspan(0.0, 2.5, color="#cccccc", alpha=0.3, label="Burn-in")
    ax.plot(t4, supp["s4"]["r_e"].mean(axis=1), color="#7570b3", lw=1.2, label="HDMF (dyn. OU)")
    ax.plot(t4, supp["s4_sta"]["r_e"].mean(axis=1), color="#1b9e77", lw=1.0, ls="--", label="Static DMF (same OU)")
    ax.axhline(3.44, ls=":", color="#444")
    ax2 = ax.twinx()
    wg_s4 = supp["s4"]["wgain_dyn"]
    wg_mean = wg_s4.mean(axis=1)
    wg_sd = wg_s4.std(axis=1)
    ax2.fill_between(t4, wg_mean - wg_sd, wg_mean + wg_sd, color="#d95f02", alpha=0.14, label=f"per-node ±1 SD ({wg_s4.std():.3f})")
    ax2.plot(t4, wg_mean, color="#d95f02", lw=1.0, alpha=0.9, label=f"90-node mean (std={wg_mean.std():.4f})")
    ax2.set_ylabel(r"Per-node OU $w_{\mathrm{gain}}(t)$", color="#d95f02", fontsize=7.8)
    ax.set_title("S4  Per-Node OU Neuromodulation"); ax.set_xlabel("Time (s)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.2, frameon=True, facecolor="white", framealpha=0.95)

    ax = axes[1, 0]
    im = ax.pcolormesh(supp["lrs68"], supp["taus68"], supp["mm68"], cmap="seismic", vmin=-100, vmax=100, shading="auto")
    lr_opt68, int68, sl68, ic68 = _fit_calibration_ridge(supp["lrs68"], supp["taus68"], supp["mm68"])
    ax.plot(lr_opt68[int68], supp["taus68"][int68], "o", color="#2ca02c", ms=4, label="Min |mismatch|")
    ax.plot(supp["lrs68"], np.exp(ic68 + sl68 * np.log(supp["lrs68"])), color="#116611", lw=1.4, label=f"slope={sl68:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(supp["lrs68"].min(), supp["lrs68"].max()); ax.set_ylim(supp["taus68"].min(), supp["taus68"].max())
    ax.set_title("S6  DK-68 Calibration"); ax.set_xlabel("LR"); ax.set_ylabel("Decay")
    ax.legend(fontsize=6.8, frameon=True, facecolor="white", framealpha=0.95, loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=2)
    fig.colorbar(im, ax=ax)

    ax = axes[1, 1]
    achieved = supp["s8"]["r_e"][len(supp["s8"]["t_ms"]) // 2 :].mean(axis=0)
    ax.scatter(supp["rho_vec"], achieved, s=22, alpha=0.8, color="#e6ab02", edgecolors="#444", lw=0.3)
    lims = [1.0, 6.5]
    ax.plot(lims, lims, "k--", lw=1.0)
    ax.set_xlabel(r"Target $\rho_i$ (Hz)"); ax.set_ylabel(r"Achieved $r_i^{(E)}$ (Hz)")
    ax.set_title(r"S8  Heterogeneous Targets $\rho_i$ (no decay)")

    axes[1, 2].axis("off")
    axes[1, 2].text(0.5, 0.5, "Supp. Fig. S5 (LSD fMRI)\nEmpirical LSD fMRI cohort\nis not publicly released in\nfastHDMF-code.",
                    ha="center", va="center", fontsize=10, bbox=dict(boxstyle="round", facecolor="#f4f4f4", edgecolor="#bbb"))
    fig.suptitle("Mindlin et al. (2026) — Supplemental Figures S1, S2, S4, S6, S8", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
