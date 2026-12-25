# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing West et al. (2022), PLOS Comput. Biol. 18:e1009887.

DOI: https://doi.org/10.1371/journal.pcbi.1009887 (CC-BY 4.0).
Code archive: Zenodo 5971846 (MIT License), containing ``SimModelData_M10.mat``.
All time constants are converted to TVB millisecond units (``1 s = 1000 ms``).
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, hilbert
from tvb.analyzers import node_coherence, spectral
from tvb.simulator import integrators, monitors, noise
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter
from tvb.simulator.mosaic.coupling import Sigmoidal

from . import data_utils

ZENODO_URL = (
    "https://zenodo.org/api/records/5971846/files/"
    "twestWTCN/StimulatingAtTheRightTime_West2022-v1.0.0.zip/content"
)
MAT_INNER_PATH = (
    "twestWTCN-StimulatingAtTheRightTime_West2022-b9821bb/data/modelfit/SimModelData_M10.mat"
)
REGION_NAMES = ("MMC", "STR", "GPE", "STN", "GPI", "THAL")

# Base anatomical priors from getModelPriors.m and spm_fx_compile_120319.m (seconds, Hz).
_T_PRIOR_MS = [
    np.array([3.0, 2.0, 12.0, 18.0]),  # MMC: mp, sp, ii, dp
    np.array([8.0]),  # STR
    np.array([8.0]),  # GPE
    np.array([4.0]),  # STN
    np.array([8.0]),  # GPI
    np.array([8.0]),  # THAL
]
_G_PRIOR_MS = [
    np.array([2, 4, 2, 2, 2, 2, 2, 2, 2, 2, 4, 2, 2, 2], dtype=np.float64) * 0.2,
    np.array([0.4]),
    np.array([], dtype=np.float64),
    np.array([], dtype=np.float64),
    np.array([], dtype=np.float64),
    np.array([0.4]),
]
_E_EXC_MS = np.array([2.0, 1.6, 2.0, 2.0, 1.6, 1.0], dtype=np.float64)
_D_BASE_MS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 8.0],
        [3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 7.0, 0.0, 3.0, 0.0, 0.0],
        [3.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 12.0, 1.0, 3.0, 0.0, 0.0],
        [8.0, 0.0, 0.0, 0.0, 3.0, 0.0],
    ],
    dtype=np.float64,
)


def _fallback_posterior_params() -> Dict[str, object]:
    """Embedded posterior parameters matching ``SimModelData_M10.mat`` for offline runs."""
    a_ms = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.308],
            [1.286, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -1.687, 0.0, 0.990, 0.0, 0.0],
            [1.053, 0.0, -4.940, 0.0, 0.0, 0.0],
            [0.0, -3.834, 0.0, 1.287, 0.0, 0.0],
            [1.178, 0.0, 0.0, 0.0, -0.585, 0.0],
        ],
        dtype=np.float64,
    )
    d_ms = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 15.35],
            [5.93, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 4.53, 0.0, 1.71, 0.0, 0.0],
            [2.91, 0.0, 2.00, 0.0, 0.0, 0.0],
            [0.0, 6.97, 0.0, 4.43, 0.0, 0.0],
            [14.71, 0.0, 0.0, 0.0, 5.24, 0.0],
        ],
        dtype=np.float64,
    )
    t_ms = [
        np.array([1.853, 1.526, 17.052, 14.830]),
        np.array([7.575]),
        np.array([13.087]),
        np.array([2.024]),
        np.array([7.919]),
        np.array([7.931]),
    ]
    g_ms = [
        np.array([0.465, 1.208, 0.431, 0.822, 0.155, 0.565, 0.403, 0.594, 0.242, 0.667, 0.318, 0.632, 0.555, 0.371]),
        np.array([0.850]),
        np.array([]),
        np.array([]),
        np.array([]),
        np.array([0.729]),
    ]
    rz_ext = np.array([2.118, 0.748, 0.615, 0.685, 0.370, 0.442], dtype=np.float64)
    rz_int = [
        np.array([0.610, 0.489, 0.110, 1.337]),
        np.array([1.347]),
        np.array([0.573]),
        np.array([]),
        np.array([0.390]),
        np.array([0.867]),
    ]
    c_gain = np.exp(np.array([-0.066, 0.253, -0.207, -0.188, -0.135, 0.372])) * 0.01
    return {
        "a_ms": a_ms,
        "d_ms": d_ms,
        "t_ms": t_ms,
        "g_ms": g_ms,
        "rz_ext": rz_ext,
        "rz_int": rz_int,
        "c_gain": c_gain,
        "source": "synthetic",
    }


def load_west2022_params(synthetic: bool = False) -> Dict[str, object]:
    """Load fitted Parkinsonian CBGT posterior parameters from Zenodo 5971846."""
    if synthetic:
        return _fallback_posterior_params()
    cache = data_utils.cache_dir("west2022")
    zp = cache / "west2022.zip"
    try:
        data_utils.ensure_file(ZENODO_URL, zp, timeout=60)
        with zipfile.ZipFile(zp) as zf:
            raw = zf.read(MAT_INNER_PATH)
        mat = scipy.io.loadmat(io.BytesIO(raw), struct_as_record=False, squeeze_me=True)
        p = mat["p"]
        a_exc = _E_EXC_MS[:, None] * np.exp(p.A[0])
        a_inh = -_E_EXC_MS[:, None] * np.exp(p.A[1])
        a_ms = a_exc + a_inh
        a_ms[np.abs(a_ms) < 1e-4] = 0.0
        d_ms = np.where(a_ms != 0.0, _D_BASE_MS * np.exp(p.D), 0.0)
        d_ms[(d_ms > 0.0) & (d_ms < 1.0)] = 2.0
        t_ms = [_T_PRIOR_MS[i] * np.exp(np.atleast_1d(p.int[i].T)) for i in range(6)]
        g_ms = [
            _G_PRIOR_MS[i] * np.exp(np.atleast_1d(p.int[i].G)) if len(_G_PRIOR_MS[i]) else np.array([])
            for i in range(6)
        ]
        rz_ext = np.array([(2.0 / 3.0) * np.exp(np.atleast_1d(p.int[i].S)[0]) for i in range(6)])
        rz_int = [
            (2.0 / 3.0) * np.exp(np.atleast_1d(p.int[i].S)[1:]) for i in range(6)
        ]
            # Reduce MMC 8-slot vector to [mp, sp, ii, dp] voltage positions (0, 2, 4, 6).
        rz_int[0] = rz_int[0][[0, 2, 4, 6]]
        return {
            "a_ms": a_ms,
            "d_ms": d_ms,
            "t_ms": t_ms,
            "g_ms": g_ms,
            "rz_ext": rz_ext,
            "rz_int": rz_int,
            "c_gain": np.exp(np.asarray(p.C, dtype=np.float64)) * 0.01,
            "source": "zenodo_5971846",
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"West 2022 Zenodo download failed ({exc}); using embedded fallback.")
        return _fallback_posterior_params()


def build_mmc_expr_model(params: Dict[str, object], stim_amp: float = 0.0) -> ExprModel:
    """Build the 8-state 4-layer motor cortex (``MMC``) model from ``ABC_fx_bgc_mmc.m``."""
    t_mp, t_sp, t_ii, t_dp = params["t_ms"][0]
    g = params["g_ms"][0]
    r_mp, r_sp, r_ii, r_dp = params["rz_int"][0]
    constants = {
        "t_mp": float(t_mp), "t_sp": float(t_sp), "t_ii": float(t_ii), "t_dp": float(t_dp),
        "r_mp": float(r_mp), "r_sp": float(r_sp), "r_ii": float(r_ii), "r_dp": float(r_dp),
        **{f"G{k + 1}": float(g[k]) for k in range(14)},
    }
    intermediates = [
        ("s_mp", "1.0 / (1.0 + exp(-r_mp * v_mp)) - 0.5"),
        ("s_sp", "1.0 / (1.0 + exp(-r_sp * v_sp)) - 0.5"),
        ("s_ii", "1.0 / (1.0 + exp(-r_ii * v_ii)) - 0.5"),
        ("s_dp", "1.0 / (1.0 + exp(-r_dp * v_dp)) - 0.5"),
        ("u_mp", "c0 - G1 * s_mp - G3 * s_ii + G8 * s_sp"),
        ("u_sp", "i_stim - G7 * s_sp + G2 * s_mp - G12 * s_ii + G14 * s_dp"),
        ("u_ii", "-G4 * s_ii + G5 * s_mp + G6 * s_dp + G13 * s_sp"),
        ("u_dp", "c0 - G10 * s_dp - G9 * s_ii + G11 * s_sp"),
    ]
    equations = {
        "v_mp": "w_mp", "w_mp": "(u_mp - 2.0 * w_mp - v_mp / t_mp) / t_mp",
        "v_sp": "w_sp", "w_sp": "(u_sp - 2.0 * w_sp - v_sp / t_sp) / t_sp",
        "v_ii": "w_ii", "w_ii": "(u_ii - 2.0 * w_ii - v_ii / t_ii) / t_ii",
        "v_dp": "w_dp", "w_dp": "(u_dp - 2.0 * w_dp - v_dp / t_dp) / t_dp",
    }
    cls = ExprModel.from_equations(
        "CBGT_MMC",
        state_vars=["v_mp", "w_mp", "v_sp", "w_sp", "v_ii", "w_ii", "v_dp", "w_dp"],
        params={"i_stim": np.array([stim_amp], dtype=np.float64)},
        intermediates=intermediates,
        equations=equations,
        constants=constants,
        coupling_terms=["c0"],
        cvar=[2],
        voi=["v_sp"],
        doc="West et al. (2022) 4-layer motor cortex (MMC) neural mass (ms units).",
    )
    return cls(i_stim=np.array([stim_amp], dtype=np.float64))


def build_bg_pop_expr_model(name: str, t_ms: float, g_self: float = 0.0, r_self: float = 0.67) -> ExprModel:
    """Build a 2-state basal ganglia or thalamic neural mass (``STR, GPE, STN, GPI, THAL``)."""
    intermediates = [("s_self", "1.0 / (1.0 + exp(-r_self * v)) - 0.5")]
    u_expr = "c0 - g_self * s_self" if g_self > 0.0 else "c0"
    cls = ExprModel.from_equations(
        f"CBGT_{name}",
        state_vars=["v", "w"],
        params={"i_ext": np.array([0.0], dtype=np.float64)},
        intermediates=intermediates,
        equations={"v": "w", "w": f"({u_expr} + i_ext - 2.0 * w - v / t_ms) / t_ms"},
        constants={"t_ms": float(t_ms), "g_self": float(g_self), "r_self": float(r_self)},
        coupling_terms=["c0"],
        cvar=[0],
        voi=["v"],
        doc=f"West et al. (2022) {name} neural mass (ms units).",
    )
    return cls(i_ext=np.array([0.0], dtype=np.float64))


def _build_cbgt_subnet(
    idx: int,
    name: str,
    params: Dict[str, object],
    dt_ms: float,
    noise_scale: float,
    stim_amp: float,
    seed: int,
) -> Subnetwork:
    c_gain = np.asarray(params["c_gain"], dtype=np.float64)
    if idx == 0:
        mdl = build_mmc_expr_model(params, stim_amp=stim_amp)
        ns = noise_scale * c_gain[idx] * 50.0
        nsig = np.array([0.0, ns, 0.0, 0.0, 0.0, 0.0, 0.0, ns], dtype=np.float64)[:, None, None]
    else:
        g_arr = params["g_ms"][idx]
        r_arr = params["rz_int"][idx]
        g_self = float(g_arr[0]) if len(g_arr) else 0.0
        r_self = float(r_arr[0]) if len(r_arr) else 0.67
        mdl = build_bg_pop_expr_model(name, float(params["t_ms"][idx][0]), g_self, r_self)
        nsig = np.array([0.0, noise_scale * c_gain[idx] * 50.0], dtype=np.float64)[:, None, None]
    scheme = integrators.HeunStochastic(
        dt=dt_ms,
        noise=noise.Additive(nsig=nsig, random_stream=np.random.RandomState(seed + idx)),
    )
    return Subnetwork(
        name=name,
        model=mdl,
        scheme=scheme,
        nnodes=1,
        node_indices=np.array([idx]),
        monitors=[monitors.TemporalAverage(period=1.0)],
    )


def _build_cbgt_projections(
    subnets: Dict[str, Subnetwork],
    a_ms: np.ndarray,
    d_ms: np.ndarray,
    rz_ext: np.ndarray,
    cv_m_s: float = 10.0,
) -> List:
    projs = []
    for dst_i, dst_name in enumerate(REGION_NAMES):
        for src_i, src_name in enumerate(REGION_NAMES):
            w = float(a_ms[dst_i, src_i])
            if abs(w) < 1e-4 or d_ms[dst_i, src_i] <= 0.0:
                continue
            src_cvar = "v_sp" if src_i == 0 else "v"
            dst_cvar = "v_sp" if dst_i == 0 else "v"
            projs.append(
                inter(
                    subnets[src_name],
                    subnets[dst_name],
                    source_cvar=src_cvar,
                    target_cvar=dst_cvar,
                    weights=np.array([[1.0]], dtype=np.float64),
                    lengths=float(d_ms[dst_i, src_i] * cv_m_s),
                    cv=cv_m_s,
                    scale=w,
                    coupling=Sigmoidal(
                        cmin=-0.5, cmax=0.5, midpoint=0.0, a=float(rz_ext[src_i]), sigma=1.0
                    ),
                )
            )
    return projs


def build_cbgt_mosaic(
    params: Dict[str, object],
    *,
    dt_ms: float = 0.5,
    hd_scale: float = 1.0,
    ps_scale: float = 1.0,
    noise_scale: float = 0.03,
    stim_amp: float = 0.0,
    seed: int = 42,
) -> Tuple[NetworkSet, Dict[str, Subnetwork]]:
    """Assemble the 6-structure Parkinsonian CBGT ``mosaic`` NetworkSet."""
    a_ms = np.asarray(params["a_ms"], dtype=np.float64).copy()
    d_ms = np.asarray(params["d_ms"], dtype=np.float64)
    a_ms[3, 0] *= hd_scale  # Hyperdirect: MMC -> STN
    a_ms[3, 2] *= ps_scale  # Pallidosubthalamic: GPE -> STN
    subnets = {
        name: _build_cbgt_subnet(idx, name, params, dt_ms, noise_scale, stim_amp, seed)
        for idx, name in enumerate(REGION_NAMES)
    }
    projs = _build_cbgt_projections(subnets, a_ms, d_ms, np.asarray(params["rz_ext"], dtype=np.float64))
    nets = NetworkSet(subnets=list(subnets.values()), projections=projs).configure()
    return nets, subnets


def extract_mosaic_traces(sim: Simulator) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract 1 kHz time vector and 1D LFP traces for all 6 CBGT regions."""
    traces: Dict[str, np.ndarray] = {}
    t_ms = None
    for name in REGION_NAMES:
        t_cur, y_cur = sim.local_results[name][0]
        t_ms = np.asarray(t_cur, dtype=np.float64)
        traces[name] = np.asarray(y_cur[:, 0, 0, 0], dtype=np.float64)
    return t_ms, traces


def compute_cbgt_spectral_summary(
    traces: Dict[str, np.ndarray], fs_hz: float = 1000.0, burn_samples: int = 1000
) -> Dict[str, object]:
    """Compute Welch PSDs, STN beta power, and MMC–STN coherence."""
    stn = traces["STN"][burn_samples:]
    mmc = traces["MMC"][burn_samples:]
    freqs, psd_stn = spectral.compute_welch_psd(stn - stn.mean(), fs_hz, nperseg=1024)
    _, psd_mmc = spectral.compute_welch_psd(mmc - mmc.mean(), fs_hz, nperseg=1024)
    beta_mask = (freqs >= 13.0) & (freqs <= 30.0)
    stn_beta_pow = float(np.trapezoid(psd_stn[beta_mask], freqs[beta_mask]))
    stn_peak_hz = float(spectral.compute_peak_frequency(freqs, psd_stn, band=(8.0, 45.0)))

    # Cross-coherence via tvb.analyzers.node_coherence (expects TVB TimeSeries).
    from tvb.datatypes.time_series import TimeSeries

    pair = np.stack([mmc - mmc.mean(), stn - stn.mean()], axis=1)[:, None, :, None]
    ts_pair = TimeSeries(data=pair, sample_period=1000.0 / fs_hz, sample_period_unit="ms")
    ts_pair.configure()
    spec = node_coherence.calculate_cross_coherence(ts_pair, nfft=512)
    coh_12 = np.asarray(spec.array_data[:, 0, 1, 0, 0], dtype=np.float64)
    # node_coherence.calculate_cross_coherence already returns the frequency axis in Hz.
    cf = np.asarray(spec.frequency, dtype=np.float64)
    cmask = (cf >= 13.0) & (cf <= 30.0)
    if not np.any(cmask):
        raise ValueError(
            f"Beta mask 13-30 Hz matched no coherence bins "
            f"(frequency axis {cf.min():.6g}-{cf.max():.6g} Hz, {cf.size} bins); "
            "refusing to report a hard-coded 0.0 beta coherence."
        )
    beta_coh = float(np.mean(coh_12[cmask]))
    return {
        "freqs": freqs,
        "psd_stn": psd_stn,
        "psd_mmc": psd_mmc,
        "stn_beta_pow": stn_beta_pow,
        "stn_peak_hz": stn_peak_hz,
        "coh_freq": cf,
        "coh_mmc_stn": coh_12,
        "beta_coh": beta_coh,
    }


def _sig_centered(v: np.ndarray | float, r: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(r * v, -40.0, 40.0))) - 0.5


def _cbgt_extrinsic_drive(
    x: np.ndarray,
    k: int,
    a_s: np.ndarray,
    lag: np.ndarray,
    rz_ext: np.ndarray,
    eff: Tuple[int, ...],
) -> np.ndarray:
    ext = np.zeros(6, dtype=np.float64)
    for i in range(6):
        for j in range(6):
            if abs(a_s[i, j]) > 0.1 and lag[i, j] > 0:
                ext[i] += a_s[i, j] * _sig_centered(x[eff[j], k - lag[i, j]], rz_ext[j])
    return ext


def _cbgt_rhs(
    x_k: np.ndarray,
    u: np.ndarray,
    stim_mmc: float,
    t_s: List[np.ndarray],
    g_s: List[np.ndarray],
    rz_int: List[np.ndarray],
    x0s: Tuple[int, ...],
) -> np.ndarray:
    f = np.zeros(18, dtype=np.float64)
    xi = x_k[0:8]
    sm = _sig_centered(xi[[0, 2, 4, 6]], rz_int[0])
    g0, t0 = g_s[0], t_s[0]
    um = np.array([
        u[0] - g0[0] * sm[0] - g0[2] * sm[2] + g0[7] * sm[1],
        stim_mmc - g0[6] * sm[1] + g0[1] * sm[0] - g0[11] * sm[2] + g0[13] * sm[3],
        -g0[3] * sm[2] + g0[4] * sm[0] + g0[5] * sm[3] + g0[12] * sm[1],
        u[0] - g0[9] * sm[3] - g0[8] * sm[2] + g0[10] * sm[1],
    ])
    f[0:8:2] = xi[1:8:2]
    f[1:8:2] = (um - 2.0 * xi[1:8:2] - xi[0:8:2] / t0) / t0
    for i in range(1, 6):
        xbi = x_k[x0s[i] : x0s[i] + 2]
        ui = u[i] - (g_s[i][0] * _sig_centered(xbi[0], rz_int[i][0]) if len(g_s[i]) else 0.0)
        f[x0s[i]] = xbi[1]
        f[x0s[i] + 1] = (ui - 2.0 * xbi[1] - xbi[0] / t_s[i][0]) / t_s[i][0]
    return f


def _simulate_cbgt_euler_with_stim(
    params: Dict[str, object],
    *,
    t_end_s: float = 4.0,
    dt_s: float = 0.0005,
    hd_scale: float = 1.0,
    ps_scale: float = 1.0,
    target_phase: float | None = None,
    stim_amp: float = 0.0,
    noise_scale: float = 0.03,
    seed: int = 42,
    return_fs: bool = False,
):
    """Fast closed-loop CBGT Euler integrator mirroring ``BAA_sim_phaseLockedStim.m``."""
    rng = np.random.default_rng(seed)
    a_ms = np.asarray(params["a_ms"], dtype=np.float64).copy()
    a_ms[3, 0] *= hd_scale
    a_ms[3, 2] *= ps_scale
    a_s = a_ms * 1000.0
    lag = np.round(np.asarray(params["d_ms"], dtype=np.float64) * 1e-3 / dt_s).astype(int)
    t_s = [np.asarray(ti) * 1e-3 for ti in params["t_ms"]]
    g_s = [np.asarray(gi) * 1000.0 for gi in params["g_ms"]]
    rz_ext = np.asarray(params["rz_ext"], dtype=np.float64)
    rz_int = [np.asarray(ri) for ri in params["rz_int"]]
    c_gain = np.asarray(params["c_gain"], dtype=np.float64)

    buf = max(60, int(lag.max()) + 4)
    nt = int(t_end_s / dt_s)
    x = np.zeros((18, buf + nt), dtype=np.float64)
    eff = (2, 8, 10, 12, 14, 16)
    x0s = (0, 8, 10, 12, 14, 16)
    # Match TVB mosaic HeunStochastic(dt_ms=dt_s*1000) Additive(nsig=noise_scale*c_gain*50.0):
    # In ms units dw_ms = (...) dt_ms + sqrt(2 * nsig * dt_ms) * N(0,1); converting w_s = 1000 * w_ms
    # gives dw_s = (...) dt_s + 1000 * sqrt(2 * nsig * dt_ms) * N(0,1) (fixes 10^6x variance mismatch).
    dt_ms = dt_s * 1000.0
    nsig_w = c_gain * (50.0 * noise_scale)
    dw_noise = rng.standard_normal((buf + nt, 6)) * (1000.0 * np.sqrt(2.0 * nsig_w * dt_ms))
    # Causal 2nd-order IIR biquad bandpass resonator (14-26 Hz) stepped sample-by-sample at 2 kHz
    # with derivative-based instantaneous phase (replaces non-causal filtfilt + endpoint hilbert).
    sos_bp = butter(2, [14.0 / (0.5 / dt_s), 26.0 / (0.5 / dt_s)], btype="band", output="sos")
    zf_bp = np.zeros((sos_bp.shape[0], 2), dtype=np.float64)
    y_bp_prev = 0.0
    y_bp_prev2 = 0.0
    omega_beta = 2.0 * np.pi * 20.0
    stim_mmc = 0.0
    warmup_steps = int(0.300 / dt_s)
    # Eq. (6) burst-gated closed-loop stimulation: 2 s baseline envelope calibration (75th pct),
    # 500 ms stim bursts, 500 ms refractory, and 25 ms phase re-anchor with 18 Hz forward prediction.
    cal_end = buf + int(2.0 / dt_s)
    env_hist: List[float] = []
    burst_thresh = np.inf
    on_left = 0
    ref_left = 0
    hold_n = max(1, int(round(0.025 / dt_s)))
    phase_pred = 0.0

    for k in range(buf, buf + nt - 1):
        val_bp = x[12, k]
        for s_i in range(sos_bp.shape[0]):
            b0, b1, b2, _, a1, a2 = sos_bp[s_i]
            v_bp = val_bp - a1 * zf_bp[s_i, 0] - a2 * zf_bp[s_i, 1]
            val_bp = b0 * v_bp + b1 * zf_bp[s_i, 0] + b2 * zf_bp[s_i, 1]
            zf_bp[s_i, 1] = zf_bp[s_i, 0]
            zf_bp[s_i, 0] = v_bp
        dy_bp = (val_bp - y_bp_prev2) / (2.0 * dt_s)
        env_now = float(np.hypot(val_bp, dy_bp / omega_beta))
        phase_now = float(np.arctan2(-dy_bp / omega_beta, val_bp))
        if target_phase is not None:
            if warmup_steps + buf < k < cal_end:
                env_hist.append(env_now)
            elif k == cal_end and env_hist:
                burst_thresh = float(np.percentile(env_hist, 75))
                phase_pred = phase_now
            elif k > cal_end:
                if (k - cal_end) % hold_n == 0:
                    phase_pred = phase_now
                else:
                    phase_pred += 2.0 * np.pi * 18.0 * dt_s
                if on_left > 0:
                    stim_mmc = (stim_amp * 1000.0) * float(np.sin(phase_pred + target_phase))
                    on_left -= 1
                    if on_left == 0:
                        ref_left = int(0.500 / dt_s)
                elif ref_left > 0:
                    stim_mmc = 0.0
                    ref_left -= 1
                elif env_now > burst_thresh:
                    on_left = int(0.500 / dt_s) - 1
                    stim_mmc = (stim_amp * 1000.0) * float(np.sin(phase_pred + target_phase))
                else:
                    stim_mmc = 0.0
        y_bp_prev2 = y_bp_prev
        y_bp_prev = val_bp
        u = _cbgt_extrinsic_drive(x, k, a_s, lag, rz_ext, eff)
        x[:, k + 1] = x[:, k] + dt_s * _cbgt_rhs(x[:, k], u, stim_mmc, t_s, g_s, rz_int, x0s)
        # Inject noise into velocity slots matching mosaic (MMC mp/dp + all BG/THAL w slots)
        for slot, gi in ((1, 0), (7, 0), (9, 1), (11, 2), (13, 3), (15, 4), (17, 5)):
            x[slot, k + 1] += dw_noise[k, gi]
    stride = max(1, int(round(0.001 / dt_s)))
    fs_hz = 1.0 / (dt_s * stride)
    traces = {name: x[eff[i], buf::stride] for i, name in enumerate(REGION_NAMES)}
    return (traces, fs_hz) if return_fs else traces


def run_pathway_modulation_sweep(
    params: Dict[str, object],
    hd_vals: np.ndarray,
    ps_vals: np.ndarray,
    seed: int = 42,
    n_seeds: int = 3,
) -> Dict[str, np.ndarray]:
    """Sweep hyperdirect (``MMC->STN``) x pallidosubthalamic (``GPe->STN``) weights (multi-seed avg)."""
    beta_pow = np.zeros((len(ps_vals), len(hd_vals)), dtype=np.float64)
    beta_coh = np.zeros_like(beta_pow)
    seeds = [seed + 17 * k for k in range(max(1, int(n_seeds)))]
    for i, ps in enumerate(ps_vals):
        for j, hd in enumerate(hd_vals):
            bp_runs, bc_runs = [], []
            for sd in seeds:
                tr, fs_hz = _simulate_cbgt_euler_with_stim(
                    params, t_end_s=3.5, hd_scale=float(hd), ps_scale=float(ps), seed=sd, return_fs=True
                )
                sm = compute_cbgt_spectral_summary(tr, fs_hz=fs_hz, burn_samples=int(round(fs_hz)))
                bp_runs.append(sm["stn_beta_pow"])
                bc_runs.append(sm["beta_coh"])
            beta_pow[i, j] = float(np.mean(bp_runs))
            beta_coh[i, j] = float(np.mean(bc_runs))
    return {"hd_vals": hd_vals, "ps_vals": ps_vals, "beta_pow": beta_pow, "beta_coh": beta_coh}


def run_phase_locked_stim_sweep(
    params: Dict[str, object],
    n_phases: int = 8,
    stim_amp: float = 0.002,
    seed: int = 42,
    n_seeds: int = 4,
) -> Dict[str, np.ndarray]:
    """Run closed-loop MMC stimulation locked to sensed STN beta phase averaged across seeds."""
    seeds = [seed + 17 * k for k in range(max(1, int(n_seeds)))]
    base_sms = []
    for sd in seeds:
        base_tr, fs_hz = _simulate_cbgt_euler_with_stim(
            params, t_end_s=8.0, target_phase=None, seed=sd, return_fs=True
        )
        base_sms.append(compute_cbgt_spectral_summary(base_tr, fs_hz=fs_hz, burn_samples=int(round(2.0 * fs_hz))))
    base_beta_pow = float(np.mean([s["stn_beta_pow"] for s in base_sms]))
    base_beta_coh = float(np.mean([s["beta_coh"] for s in base_sms]))
    base_psd = np.mean([s["psd_stn"] for s in base_sms], axis=0)
    freqs = base_sms[0]["freqs"]

    phases = np.linspace(0.0, 2.0 * np.pi, n_phases, endpoint=False)
    rel_beta = np.zeros(n_phases, dtype=np.float64)
    coh_vals = np.zeros(n_phases, dtype=np.float64)
    psds = []
    for i, ph in enumerate(phases):
        sms = []
        for sd in seeds:
            tr, fs_hz = _simulate_cbgt_euler_with_stim(
                params, t_end_s=8.0, target_phase=float(ph), stim_amp=stim_amp, seed=sd, return_fs=True
            )
            sms.append(compute_cbgt_spectral_summary(tr, fs_hz=fs_hz, burn_samples=int(round(2.0 * fs_hz))))
        rel_beta[i] = float(np.mean([s["stn_beta_pow"] for s in sms])) / (base_beta_pow + 1e-18)
        coh_vals[i] = float(np.mean([s["beta_coh"] for s in sms]))
        psds.append(np.mean([s["psd_stn"] for s in sms], axis=0))
    return {
        "phases": phases,
        "rel_beta": rel_beta,
        "beta_coh": coh_vals,
        "base_beta_coh": np.array([base_beta_coh]),
        "freqs": freqs,
        "base_psd": base_psd,
        "psds": np.asarray(psds, dtype=np.float64),
        "n_seeds": np.array([len(seeds)]),
    }


def plot_baseline_cbgt_spectra(
    t_ms: np.ndarray, traces: Dict[str, np.ndarray], summary: Dict[str, object]
) -> plt.Figure:
    """Plot baseline 6-structure TVB ``mosaic`` CBGT waveforms, PSD, and MMC–STN coherence."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    win = (t_ms >= 2000.0) & (t_ms <= 2600.0)
    for name in ("MMC", "STN", "GPE"):
        sig = traces[name][win]
        axes[0].plot(t_ms[win], (sig - sig.mean()) / (sig.std() + 1e-12), lw=0.9, label=name)
    axes[0].set_title("Mosaic CBGT LFP (z-scored)")
    axes[0].set_xlabel("Time (ms)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    f = summary["freqs"]
    mask = (f >= 4.0) & (f <= 65.0)
    axes[1].plot(f[mask], summary["psd_stn"][mask], color="#dc2626", lw=1.4, label="STN")
    axes[1].plot(f[mask], summary["psd_mmc"][mask] * 10.0, color="#2563eb", lw=1.2, label="MMC (x10)")
    axes[1].axvspan(13.0, 30.0, color="#fbbf24", alpha=0.18, label="Beta (13–30 Hz)")
    axes[1].set_title(f"Power Spectra (STN peak {summary['stn_peak_hz']:.1f} Hz)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    cf = summary["coh_freq"]
    cm = (cf >= 4.0) & (cf <= 65.0)
    axes[2].plot(cf[cm], summary["coh_mmc_stn"][cm], color="#7c3aed", lw=1.4)
    axes[2].axvspan(13.0, 30.0, color="#fbbf24", alpha=0.18)
    axes[2].set_title(f"MMC–STN Coherence (beta {summary['beta_coh']:.2f})")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("Coherence")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(alpha=0.25)
    fig.suptitle("West et al. (2022) — 6-Population Parkinsonian CBGT Mosaic Model", fontsize=12)
    return fig


def plot_pathway_and_stim_results(
    pw: Dict[str, np.ndarray], pl: Dict[str, np.ndarray]
) -> plt.Figure:
    """Plot HD×PS pathway beta map alongside closed-loop phase-locked stimulation curves."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    im = axes[0].imshow(
        np.log10(pw["beta_pow"] + 1e-18),
        origin="lower",
        aspect="auto",
        extent=[pw["hd_vals"][0], pw["hd_vals"][-1], pw["ps_vals"][0], pw["ps_vals"][-1]],
        cmap="magma",
    )
    axes[0].set_title("HD × PS Sweep (log10 STN beta)")
    axes[0].set_xlabel("Hyperdirect (MMC→STN) scale")
    axes[0].set_ylabel("Pallidosubthalamic (GPe→STN) scale")
    hd_pct = float((pw["beta_pow"][len(pw["ps_vals"]) // 2, -1] / max(pw["beta_pow"][len(pw["ps_vals"]) // 2, 0], 1e-18) - 1.0) * 100.0)
    ps_ratio = float(pw["beta_pow"][-1, len(pw["hd_vals"]) // 2] / max(pw["beta_pow"][0, len(pw["hd_vals"]) // 2], 1e-18))
    axes[0].text(
        0.03, 0.04,
        f"Δ across HD: {hd_pct:+.1f}%\nPS ratio: {ps_ratio:.1f}×",
        transform=axes[0].transAxes, fontsize=7.5, color="white",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.55),
    )
    fig.colorbar(im, ax=axes[0], shrink=0.85)

    ph_deg = np.rad2deg(pl["phases"])
    ph_wrap = np.append(ph_deg, 360.0)
    delta_wrap = np.append((pl["rel_beta"] - 1.0) * 100.0, (pl["rel_beta"][0] - 1.0) * 100.0)
    axes[1].plot(ph_wrap, delta_wrap, "o-", color="#dc2626", lw=1.5)
    axes[1].axhline(0.0, color="#475569", ls="--", lw=1.0)
    axes[1].set_xlim(0.0, 360.0)
    axes[1].set_xticks([0, 90, 180, 270, 360])
    axes[1].set_title("Closed-Loop MMC Stim: STN Beta Change")
    axes[1].set_xlabel("Target STN Beta Phase (deg)")
    axes[1].set_ylabel("Δ Beta Power (%)")
    axes[1].grid(alpha=0.25)

    best_i = int(np.argmin(pl["rel_beta"]))
    worst_i = int(np.argmax(pl["rel_beta"]))
    f = pl["freqs"]
    m = (f >= 6.0) & (f <= 50.0)
    axes[2].plot(f[m], pl["base_psd"][m], color="#475569", ls="--", lw=1.2, label="Unstimulated")
    axes[2].plot(f[m], pl["psds"][best_i, m], color="#16a34a", lw=1.5, label=f"Suppress ({ph_deg[best_i]:.0f}°)")
    axes[2].plot(f[m], pl["psds"][worst_i, m], color="#dc2626", lw=1.5, label=f"Amplify ({ph_deg[worst_i]:.0f}°)")
    axes[2].set_title("Phase-Selective STN Beta Modulation")
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("PSD")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.suptitle("West et al. (2022) — Pathway Sensitivity & Phase-Locked Stimulation", fontsize=12)
    return fig
