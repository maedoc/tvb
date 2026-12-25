# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing de Palma Aristides et al. (2026), PLOS Comput. Biol. 22:e1014022.

Reference implementation: https://github.com/dsb-lab/LaNMM (CC0-1.0).
All parameters are converted to TVB millisecond units (``1 s = 1000 ms``).
"""

from __future__ import annotations

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import butter, filtfilt, hilbert
from tvb.analyzers import spectral
from tvb.simulator.models.expr_model import ExprModel

# Healthy baseline from Paper Table 1 / Fig. 10a (C_7 = C_{PV->P2} = 550; Fig. 10b early-AD /
# upstream lanmm.py uses 300.0). C1 = 33.75 follows upstream lanmm.py (vs. Table 1 C_2 = 33.7, 0.15%).
# Rate constants converted to ms^-1 where rate-valued.
LANMM_PARAMS_SEC: Dict[str, float] = {
    "a_AMPA": 100.0,
    "a_GABAs": 50.0,
    "a_GABAf": 220.0,
    "A_AMPA": 3.25,
    "A_GABAs": -22.0,
    "A_GABAf": -30.0,
    "r0": 2.5,
    "va": 6.0,
    "vb": 1.0,
    "rho": 0.56,
    "C0": 108.0,
    "C1": 33.75,
    "C2": 1.0,
    "C3": 135.0,
    "C4": 33.75,
    "C5": 70.0,
    "C6": 550.0,
    "C7": 1.0,
    "C8": 200.0,
    "C9": 100.0,
    "C10": 80.0,
    "C11": 200.0,
    "C12": 30.0,
    "p1": 200.0,
    "p4": 90.0,
}

REGIME_LABELS = ("Low-amp / Fixed pt", "No sig. PAC / Sub-gamma", "Delta-Gamma", "Theta-Gamma", "Alpha-Gamma")
REGIME_COLORS = ("#cbd5e1", "#eab308", "#7c3aed", "#0ea5e9", "#f97316")


def build_lanmm_expr_model(
    p1_hz: float = 200.0,
    p4_hz: float = 90.0,
    ext_scale: float = 1.0,
) -> ExprModel:
    """Build the 10-ODE Laminar Neural Mass Model via ``ExprModel.from_equations``."""
    p = LANMM_PARAMS_SEC
    constants = {
        "a_AMPA": p["a_AMPA"] * 1e-3,
        "a_GABAs": p["a_GABAs"] * 1e-3,
        "a_GABAf": p["a_GABAf"] * 1e-3,
        "A_AMPA": p["A_AMPA"],
        "A_GABAs": p["A_GABAs"],
        "A_GABAf": p["A_GABAf"],
        "r0": p["r0"] * 1e-3,
        "va": p["va"],
        "vb": p["vb"],
        "rho": p["rho"],
        "C0": p["C0"],
        "C1": p["C1"],
        "C2": p["C2"],
        "C3": p["C3"],
        "C4": p["C4"],
        "C5": p["C5"],
        "C6": p["C6"],
        "C8": p["C8"],
        "C9": p["C9"],
        "C10": p["C10"],
        "C11": p["C11"],
        "C12": p["C12"],
    }
    intermediates = [
        ("in0", "C0 * s1 + C1 * s2 + C10 * s3 + (A_AMPA / a_AMPA) * (C2 * p1 + g_ext * c0)"),
        ("in1", "C3 * s0"),
        ("in2", "C4 * s0"),
        ("in3", "C5 * s3 + C6 * s4 + C11 * s0 + (A_AMPA / a_AMPA) * p4"),
        ("in4", "C8 * s3 + C9 * s4 + C12 * s0"),
        ("sig0", "2.0 * r0 / (1.0 + exp(rho * (va - in0)))"),
        ("sig1", "2.0 * r0 / (1.0 + exp(rho * (va - in1)))"),
        ("sig2", "2.0 * r0 / (1.0 + exp(rho * (va - in2)))"),
        ("sig3", "2.0 * r0 / (1.0 + exp(rho * (vb - in3)))"),
        ("sig4", "2.0 * r0 / (1.0 + exp(rho * (va - in4)))"),
    ]
    equations = {
        "s0": "z0",
        "s1": "z1",
        "s2": "z2",
        "s3": "z3",
        "s4": "z4",
        "z0": "a_AMPA * A_AMPA * sig0 - 2.0 * a_AMPA * z0 - a_AMPA * a_AMPA * s0",
        "z1": "a_AMPA * A_AMPA * sig1 - 2.0 * a_AMPA * z1 - a_AMPA * a_AMPA * s1",
        "z2": "a_GABAs * A_GABAs * sig2 - 2.0 * a_GABAs * z2 - a_GABAs * a_GABAs * s2",
        "z3": "a_AMPA * A_AMPA * sig3 - 2.0 * a_AMPA * z3 - a_AMPA * a_AMPA * s3",
        "z4": "a_GABAf * A_GABAf * sig4 - 2.0 * a_GABAf * z4 - a_GABAf * a_GABAf * s4",
    }
    params = {
        "p1": np.array([p1_hz * 1e-3], dtype=np.float64),
        "p4": np.array([p4_hz * 1e-3], dtype=np.float64),
        "g_ext": np.array([ext_scale], dtype=np.float64),
    }
    cls = ExprModel.from_equations(
        "LaNMM",
        state_vars=["s0", "s1", "s2", "s3", "s4", "z0", "z1", "z2", "z3", "z4"],
        params=params,
        intermediates=intermediates,
        equations=equations,
        constants=constants,
        coupling_terms=["c0"],
        cvar=[0],
        voi=["s0", "s1", "s2", "s3", "s4"],
        ranges={"p1": [0.0, 0.45], "p4": [0.0, 0.35], "g_ext": [0.0, 2.0]},
        doc="de Palma Aristides et al. (2026) 10-ODE Laminar Neural Mass Model (ms units).",
    )
    return cls(
        p1=np.array([p1_hz * 1e-3], dtype=np.float64),
        p4=np.array([p4_hz * 1e-3], dtype=np.float64),
        g_ext=np.array([ext_scale], dtype=np.float64),
    )


def compute_pyramidal_potentials(
    s_traj: np.ndarray, c6_override: float | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute pyramidal membrane potentials ``(v_P1, v_P2)`` from synaptic states ``s0..s4``."""
    p = LANMM_PARAMS_SEC
    c6 = p["C6"] if c6_override is None else float(c6_override)
    v_p1 = p["C0"] * s_traj[..., 1] + p["C1"] * s_traj[..., 2] + p["C10"] * s_traj[..., 3]
    v_p2 = p["C5"] * s_traj[..., 3] + c6 * s_traj[..., 4] + p["C11"] * s_traj[..., 0]
    return v_p1, v_p2


def _lanmm_rhs_sec(
    u: np.ndarray, p1_hz: float, p4_hz: float, c6_override: float | None = None
) -> np.ndarray:
    p = LANMM_PARAMS_SEC
    c6 = p["C6"] if c6_override is None else float(c6_override)
    s = u[:5]
    z = u[5:]
    gain = p["A_AMPA"] / p["a_AMPA"]
    inp = np.array(
        [
            p["C0"] * s[1] + p["C1"] * s[2] + p["C10"] * s[3] + p["C2"] * gain * p1_hz,
            p["C3"] * s[0],
            p["C4"] * s[0],
            p["C5"] * s[3] + c6 * s[4] + p["C11"] * s[0] + gain * p4_hz,
            p["C8"] * s[3] + p["C9"] * s[4] + p["C12"] * s[0],
        ],
        dtype=np.float64,
    )
    vr = np.array([p["va"], p["va"], p["va"], p["vb"], p["va"]], dtype=np.float64)
    rate = 2.0 * p["r0"] / (1.0 + np.exp(p["rho"] * (vr - inp)))
    b_amp = np.array([p["A_AMPA"], p["A_AMPA"], p["A_GABAs"], p["A_AMPA"], p["A_GABAf"]])
    a_inv = np.array([p["a_AMPA"], p["a_AMPA"], p["a_GABAs"], p["a_AMPA"], p["a_GABAf"]])
    dz = a_inv * b_amp * rate - 2.0 * a_inv * z - (a_inv ** 2) * s
    return np.concatenate([z, dz])


def solve_reference_scipy(
    p1_hz: float = 200.0,
    p4_hz: float = 90.0,
    u0: np.ndarray | None = None,
    t_end_s: float = 8.0,
    fs_hz: float = 1000.0,
    c6_override: float | None = None,
) -> Dict[str, np.ndarray]:
    """Integrate the exact reference ``lanmm.py`` ODEs in seconds via ``solve_ivp``."""
    init = np.zeros(10, dtype=np.float64) if u0 is None else np.asarray(u0, dtype=np.float64)
    t_eval = np.arange(0.0, t_end_s, 1.0 / fs_hz)
    sol = solve_ivp(
        lambda _t, y: _lanmm_rhs_sec(y, p1_hz, p4_hz, c6_override=c6_override),
        (0.0, t_end_s),
        init,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
    )
    s_traj = sol.y[:5].T
    v_p1, v_p2 = compute_pyramidal_potentials(s_traj, c6_override=c6_override)
    return {"t_s": sol.t, "s": s_traj, "v_p1": v_p1, "v_p2": v_p2}


def _bandpass(x: np.ndarray, fs_hz: float, band: Tuple[float, float]) -> np.ndarray:
    lo, hi = band
    nyq = 0.5 * fs_hz
    hi_safe = min(hi, 0.95 * nyq)
    if lo <= 0.0 or lo >= hi_safe:
        return x - np.mean(x)
    b, a = butter(3, [lo / nyq, hi_safe / nyq], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def compute_pac_modulation_index(
    v_slow: np.ndarray,
    v_fast: np.ndarray,
    fs_hz: float,
    slow_band: Tuple[float, float] = (1.0, 14.0),
    fast_band: Tuple[float, float] = (30.0, 80.0),
    n_bins: int = 18,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute Tort et al. (2010) KL-divergence phase-amplitude Modulation Index.

    Uses a single broadband window (``1–14 Hz`` vs. ``30–80 Hz``) rather than
    separate paper Sec. 3.2 ``delta(2–4)/theta(4–8)/alpha(8–13)`` vs. ``gamma(30–100 Hz)`` bands.
    """
    s_sig = _bandpass(np.asarray(v_slow, dtype=np.float64), fs_hz, slow_band)
    f_sig = _bandpass(np.asarray(v_fast, dtype=np.float64), fs_hz, fast_band)
    phase = np.angle(hilbert(s_sig))
    amp = np.abs(hilbert(f_sig))
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    if float(np.std(amp)) < 1e-6 or float(np.std(s_sig)) < 1e-6:
        return 0.0, centers, np.full(n_bins, 1.0 / n_bins)
    means = np.zeros(n_bins, dtype=np.float64)
    for idx in range(n_bins):
        if idx == n_bins - 1:
            mask = (phase >= edges[idx]) & (phase <= edges[idx + 1])
        else:
            mask = (phase >= edges[idx]) & (phase < edges[idx + 1])
        means[idx] = float(np.mean(amp[mask])) if np.any(mask) else 0.0
    total = float(np.sum(means))
    if total <= 1e-12:
        return 0.0, centers, np.full(n_bins, 1.0 / n_bins)
    dist = means / total
    eps = 1e-12
    kl = float(np.sum(dist * np.log((dist + eps) * n_bins)))
    mi = float(np.clip(kl / np.log(n_bins), 0.0, 1.0))
    return mi, centers, dist


CFC_BANDS_SEC32: Dict[str, Tuple[float, float]] = {
    "delta": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
}
GAMMA_BAND_SEC32: Tuple[float, float] = (30.0, 100.0)


def compute_band_pac_mi(
    v_slow: np.ndarray,
    v_fast: np.ndarray,
    fs_hz: float,
    *,
    gamma_band: Tuple[float, float] = GAMMA_BAND_SEC32,
    n_bins: int = 18,
) -> Dict[str, float]:
    """Compute separate delta(2–4), theta(4–8), alpha(8–13) vs. gamma(30–100 Hz) Tort KL MIs (Sec. 3.2)."""
    out: Dict[str, float] = {}
    for name, sband in CFC_BANDS_SEC32.items():
        mi, _, _ = compute_pac_modulation_index(
            v_slow, v_fast, fs_hz, slow_band=sband, fast_band=gamma_band, n_bins=n_bins
        )
        out[name] = float(mi)
    return out


def compute_pac_surrogate_threshold(
    v_slow: np.ndarray,
    v_fast: np.ndarray,
    fs_hz: float,
    *,
    slow_band: Tuple[float, float] = (1.0, 14.0),
    fast_band: Tuple[float, float] = (30.0, 80.0),
    n_bins: int = 18,
    n_surr: int = 50,
    seed: int = 42,
) -> Tuple[float, float]:
    """Return ``(mean_null, max_null)`` circular-shift surrogate PAC MI distribution."""
    s_sig = _bandpass(np.asarray(v_slow, dtype=np.float64), fs_hz, slow_band)
    f_sig = _bandpass(np.asarray(v_fast, dtype=np.float64), fs_hz, fast_band)
    phase = np.angle(hilbert(s_sig))
    amp = np.abs(hilbert(f_sig))
    if float(np.std(amp)) < 1e-6 or float(np.std(s_sig)) < 1e-6:
        return 0.0, 0.0
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_idx = np.clip(np.digitize(phase, edges) - 1, 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
    valid = counts > 0
    rng = np.random.default_rng(seed)
    lo_s = max(1, amp.size // 10)
    shifts = rng.integers(lo_s, max(lo_s + 1, amp.size - lo_s), size=n_surr)
    nulls = np.zeros(n_surr, dtype=np.float64)
    log_n = np.log(n_bins)
    for k, sh in enumerate(shifts):
        sums = np.bincount(bin_idx, weights=np.roll(amp, int(sh)), minlength=n_bins)
        means = np.zeros(n_bins, dtype=np.float64)
        means[valid] = sums[valid] / counts[valid]
        tot = float(means.sum())
        if tot > 1e-12:
            dist = means / tot
            nulls[k] = float(np.clip(np.sum(dist * np.log((dist + 1e-12) * n_bins)) / log_n, 0.0, 1.0))
    return float(nulls.mean()), float(nulls.max())


def classify_cfc_regime(
    f_p1: float,
    f_p2: float,
    amp_p1: float,
    amp_p2: float,
    pac_mi: float | None = None,
    pac_thresh: float = 0.0,
) -> int:
    """Classify laminar regime: 0=low-amp, 1=no sig. PAC / sub-gamma, 2=delta-gamma, 3=theta-gamma, 4=alpha-gamma."""
    if amp_p1 < 0.25 or amp_p2 < 0.25:
        return 0
    if f_p2 < 30.0:
        return 1
    if pac_mi is not None and pac_mi <= pac_thresh:
        return 1
    if 0.5 <= f_p1 < 4.0:
        return 2
    if 4.0 <= f_p1 < 8.0:
        return 3
    if 8.0 <= f_p1 <= 15.0:
        return 4
    return 0


def summarize_sweep_grid(
    traces: np.ndarray,
    p1_vals: np.ndarray,
    p4_vals: np.ndarray,
    fs_hz: float,
) -> Dict[str, np.ndarray]:
    """Extract peak frequencies, oscillation amplitudes, PAC MI, and regime labels.

    Parameters
    ----------
    traces : ndarray
        Shape ``(n_runs, n_time, 5, n_nodes)`` (or ``(n_runs, n_time, 5)``) from ``nb.sweep``.
    """
    n1, n4 = len(p1_vals), len(p4_vals)
    arr = np.asarray(traces, dtype=np.float64)
    if arr.ndim == 5:
        arr = arr[..., 0, 0]
    elif arr.ndim == 4:
        arr = arr[..., 0]
    f_p1 = np.zeros((n1, n4), dtype=np.float64)
    f_p2 = np.zeros((n1, n4), dtype=np.float64)
    a_p1 = np.zeros((n1, n4), dtype=np.float64)
    a_p2 = np.zeros((n1, n4), dtype=np.float64)
    pac_mi = np.zeros((n1, n4), dtype=np.float64)
    pac_thresh = np.zeros((n1, n4), dtype=np.float64)
    mi_delta = np.zeros((n1, n4), dtype=np.float64)
    mi_theta = np.zeros((n1, n4), dtype=np.float64)
    mi_alpha = np.zeros((n1, n4), dtype=np.float64)
    regime = np.zeros((n1, n4), dtype=np.int32)
    nperseg = min(2048, max(256, arr.shape[1] // 2))

    for i in range(n1):
        for j in range(n4):
            idx = i * n4 + j
            vp1, vp2 = compute_pyramidal_potentials(arr[idx])
            a_p1[i, j] = float(np.std(vp1))
            a_p2[i, j] = float(np.std(vp2))
            fr1, ps1 = spectral.compute_welch_psd(vp1 - vp1.mean(), fs_hz, nperseg=nperseg)
            fr2, ps2 = spectral.compute_welch_psd(vp2 - vp2.mean(), fs_hz, nperseg=nperseg)
            fp1 = float(spectral.compute_peak_frequency(fr1, ps1, band=(0.5, 25.0)))
            # Search gamma band (30-90 Hz) so slow P1 feedthrough harmonics (~20-25 Hz) do not mask PING gamma.
            fp2 = float(spectral.compute_peak_frequency(fr2, ps2, band=(30.0, 90.0)))
            # Mask low-amplitude fixed-point pixels (< 0.25 mV SD) so spurious noise peaks are hidden.
            f_p1[i, j] = fp1 if a_p1[i, j] >= 0.25 else np.nan
            f_p2[i, j] = fp2 if a_p2[i, j] >= 0.25 else np.nan
            if a_p1[i, j] >= 0.25 and a_p2[i, j] >= 0.25:
                pac_mi[i, j], _, _ = compute_pac_modulation_index(vp1, vp2, fs_hz)
                _, pac_thresh[i, j] = compute_pac_surrogate_threshold(
                    vp1, vp2, fs_hz, n_surr=30, seed=42 + idx
                )
                bmi = compute_band_pac_mi(vp1, vp2, fs_hz)
                mi_delta[i, j] = bmi["delta"]
                mi_theta[i, j] = bmi["theta"]
                mi_alpha[i, j] = bmi["alpha"]
            regime[i, j] = classify_cfc_regime(
                fp1, fp2, a_p1[i, j], a_p2[i, j],
                pac_mi=pac_mi[i, j], pac_thresh=pac_thresh[i, j],
            )
    return {
        "p1_vals": p1_vals,
        "p4_vals": p4_vals,
        "f_p1": f_p1,
        "f_p2": f_p2,
        "amp_p1": a_p1,
        "amp_p2": a_p2,
        "pac_mi": pac_mi,
        "pac_thresh": pac_thresh,
        "mi_delta": mi_delta,
        "mi_theta": mi_theta,
        "mi_alpha": mi_alpha,
        "regime": regime,
    }


def plot_single_column_multifrequency(
    t_s: np.ndarray,
    vp1_tvb: np.ndarray,
    vp2_tvb: np.ndarray,
    ref_scipy: Dict[str, np.ndarray],
    fs_hz: float,
    pac_info: Tuple[float, np.ndarray, np.ndarray],
) -> plt.Figure:
    """Plot baseline LaNMM trajectories (Fig. 4), TVB vs. SciPy PSDs, and PAC distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    mask = t_s >= max(float(t_s[0]), float(t_s[-1]) - 1.5)
    t_w = t_s[mask]

    ax = axes[0, 0]
    ax.plot(t_w, vp1_tvb[mask], color="#5F0EFF", lw=1.6, label=r"TVB $v_{P_1}$")
    rm = (ref_scipy["t_s"] >= t_w[0]) & (ref_scipy["t_s"] <= t_w[-1])
    ax.plot(ref_scipy["t_s"][rm], ref_scipy["v_p1"][rm], color="#1e293b", ls="--", lw=1.0, label="SciPy ref")
    ax.set_title(r"Slow Column $v_{P_1}$ (alpha/theta/delta)", pad=22)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Potential (mV)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.00))
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(t_w, vp2_tvb[mask], color="#FF470E", lw=1.4, label=r"TVB $v_{P_2}$")
    ax.plot(ref_scipy["t_s"][rm], ref_scipy["v_p2"][rm], color="#1e293b", ls="--", lw=0.9, label="SciPy ref")
    ax.set_title(r"Fast Column $v_{P_2}$ (~40 Hz, healthy $C_7=550$)", pad=22)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Potential (mV)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.00))
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    nperseg = min(2048, len(vp1_tvb))
    f1, p1 = spectral.compute_welch_psd(vp1_tvb - vp1_tvb.mean(), fs_hz, nperseg=nperseg)
    f2, p2 = spectral.compute_welch_psd(vp2_tvb - vp2_tvb.mean(), fs_hz, nperseg=nperseg)
    ax.semilogy(f1, np.maximum(p1, 1e-10), color="#5F0EFF", lw=1.8, label=r"$v_{P_1}$ PSD")
    ax.semilogy(f2, np.maximum(p2, 1e-10), color="#FF470E", lw=1.6, label=r"$v_{P_2}$ PSD")
    ax.set_xlim(0, 85)
    ax.set_title("Welch Power Spectral Density")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"PSD ($\mathrm{mV}^2$/Hz)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    mi, centers, dist = pac_info
    ax = axes[1, 1]
    width = 2.0 * np.pi / len(centers) * 0.85
    ax.bar(centers, dist, width=width, color="#0ea5e9", edgecolor="#0369a1", alpha=0.85)
    ax.axhline(1.0 / len(centers), color="#475569", ls="--", lw=1.1, label="Uniform")
    ax.set_title(rf"Slow Phase -> Fast Gamma Amp (MI = {mi:.3f})")
    ax.set_xlabel(r"$v_{P_1}$ Phase (rad)")
    ax.set_ylabel("Normalized Amplitude")
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("de Palma Aristides et al. (2026) — Single-Column LaNMM Multifrequency Dynamics", y=1.01)
    fig.tight_layout()
    return fig


def plot_parameter_space_maps(summary: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot 2D ``(p1, p4)`` peak frequency, PAC MI, and CFC regime maps (Figs. 5, 7, 8)."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    p1 = summary["p1_vals"]
    p4 = summary["p4_vals"]
    extent = [float(p4[0]), float(p4[-1]), float(p1[0]), float(p1[-1])]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))

    panels = [
        (axes[0, 0], summary["f_p1"], r"$v_{P_1}$ Slow Peak Freq (Hz, amp $\geq$ 0.25 mV)", "viridis", (0, 20)),
        (axes[0, 1], summary["f_p2"], r"$v_{P_2}$ Gamma Peak Freq (Hz, amp $\geq$ 0.25 mV)", "plasma", (30, 75)),
        (axes[1, 0], summary["pac_mi"], "PAC Modulation Index (1–14 vs. 30–80 Hz)", "magma", (0, max(0.05, float(summary["pac_mi"].max())))),
    ]
    for ax, mat, title, cmap_name, clim in panels:
        cmap_obj = plt.get_cmap(cmap_name).copy()
        cmap_obj.set_bad("#e2e8f0")
        im = ax.imshow(mat, origin="lower", aspect="auto", extent=extent, cmap=cmap_obj, vmin=clim[0], vmax=clim[1])
        ax.set_title(title, fontsize=10.0)
        ax.set_xlabel(r"$p_4$ drive to $P_2$ (Hz)")
        ax.set_ylabel(r"$p_1$ drive to $P_1$ (Hz)")
        fig.colorbar(im, ax=ax, shrink=0.88)

    ax = axes[1, 1]
    cmap_reg = ListedColormap(REGIME_COLORS)
    ax.imshow(summary["regime"], origin="lower", aspect="auto", extent=extent, cmap=cmap_reg, vmin=-0.5, vmax=len(REGIME_LABELS) - 0.5)
    ax.set_title("Cross-Frequency Coupling Regime Map (Fig. 7)")
    ax.set_xlabel(r"$p_4$ drive to $P_2$ (Hz)")
    ax.set_ylabel(r"$p_1$ drive to $P_1$ (Hz)")
    handles = [Patch(facecolor=c, edgecolor="#334155", label=lab) for c, lab in zip(REGIME_COLORS, REGIME_LABELS)]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=7.5,
        framealpha=0.92,
    )

    fig.suptitle(f"LaNMM {len(p1)}×{len(p4)} Parameter-Space Sweep via TVB C++ nb.sweep", y=1.01)
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.99])
    return fig


def plot_band_pac_maps(summary: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot paper Sec. 3.2 separate delta/theta/alpha vs. gamma (30–100 Hz) PAC MI maps."""
    p1 = summary["p1_vals"]
    p4 = summary["p4_vals"]
    extent = [float(p4[0]), float(p4[-1]), float(p1[0]), float(p1[-1])]
    vmax = max(
        0.05,
        float(summary["mi_delta"].max()),
        float(summary["mi_theta"].max()),
        float(summary["mi_alpha"].max()),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    specs = [
        ("mi_delta", r"$\delta$ (2–4 Hz) vs. $\gamma$ (30–100 Hz)"),
        ("mi_theta", r"$\theta$ (4–8 Hz) vs. $\gamma$ (30–100 Hz)"),
        ("mi_alpha", r"$\alpha$ (8–13 Hz) vs. $\gamma$ (30–100 Hz)"),
    ]
    for ax, (key, title) in zip(axes, specs):
        im = ax.imshow(summary[key], origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=10.0)
        ax.set_xlabel(r"$p_4$ drive to $P_2$ (Hz)")
        ax.set_ylabel(r"$p_1$ drive to $P_1$ (Hz)")
        fig.colorbar(im, ax=ax, shrink=0.86, label="Tort KL MI")
    fig.suptitle(r"de Palma Aristides et al. (2026) Sec. 3.2 — Band-Specific $\delta/\theta/\alpha$–$\gamma$ PAC MI", y=1.02)
    fig.tight_layout()
    return fig


def plot_coupled_column_asymmetry(
    freqs_alpha: np.ndarray,
    psd_p1_mean: np.ndarray,
    psd_p2_mean: np.ndarray,
    r_alpha: np.ndarray,
    r_gamma: np.ndarray,
    t_s: np.ndarray,
    peak_p1_nodes: np.ndarray,
    peak_p2_nodes: np.ndarray,
) -> plt.Figure:
    """Plot DK-68 coupled LaNMM alpha-gamma asymmetry and phase synchrony."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    ax = axes[0]
    ax.semilogy(freqs_alpha, np.maximum(psd_p1_mean, 1e-10), color="#5F0EFF", lw=1.8, label=r"$v_{P_1}$ mean PSD")
    ax.semilogy(freqs_alpha, np.maximum(psd_p2_mean, 1e-10), color="#FF470E", lw=1.6, label=r"$v_{P_2}$ mean PSD")
    ax.set_xlim(0, 75)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"PSD ($\mathrm{mV}^2$/Hz)")
    ax.set_title("DK-68 Mean Laminar PSD")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    colors = np.where(peak_p2_nodes >= 30.0, "#0284c7", "#eab308")
    ax.scatter(peak_p1_nodes, peak_p2_nodes, c=colors, alpha=0.85, s=28, edgecolors="white", lw=0.4)
    ax.axhline(30.0, color="#64748b", ls="--", lw=0.9, label="Beta/Gamma (30 Hz)")
    ax.set_xlabel(r"Regional $v_{P_1}$ peak (Hz)")
    ax.set_ylabel(r"Regional $v_{P_2}$ peak (Hz)")
    ax.set_title("Regional Slow–Fast Locking (Beta vs. Gamma)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(t_s, r_alpha, color="#5F0EFF", lw=1.3, label=rf"Alpha R (mean={r_alpha.mean():.2f})")
    ax.plot(t_s, r_gamma, color="#FF470E", lw=1.1, alpha=0.85, label=rf"Gamma R (mean={r_gamma.mean():.2f})")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Kuramoto Order R(t)")
    ax.set_title("Band-Limited Synchrony")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig
