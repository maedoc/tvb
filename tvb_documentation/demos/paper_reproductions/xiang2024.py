# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, spectral/complexity metrics, and plotting for Xiang et al. (2024).

Paper: Xiang, C., Fan, X., Bai, D., Lv, K., & Lei, X. (2024).
A resting-state EEG dataset for sleep deprivation. *Scientific Data*, 11, 427.
DOI: 10.1038/s41597-024-03268-2 (CC-BY 4.0).
Data: OpenNeuro ds004902 (CC0).
"""

from __future__ import annotations

from fractions import Fraction
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from tvb.analyzers import complexity, spectral

from . import data_utils, neuro_io

DS_ID = "ds004902"
SUBJ_ID = "sub-01"
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
BAND_NAMES = ("delta", "theta", "alpha", "beta")


def _synthetic_sleep_eeg(seed: int = 42, is_sd: bool = False) -> Dict[str, object]:
    rng = np.random.default_rng(seed + (100 if is_sd else 0))
    n_ch, fs, dur_s = 61, 500.0, 20.0
    t = np.arange(int(fs * dur_s)) / fs
    f_pk = 8.7 if is_sd else 9.4
    amp_a = 0.55 if is_sd else 1.0
    amp_t = 0.85 if is_sd else 0.45
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_ch, 2))
    alpha = amp_a * np.sin(2.0 * np.pi * f_pk * t[None, :] + phases[:, :1])
    theta = amp_t * np.sin(2.0 * np.pi * 5.5 * t[None, :] + phases[:, 1:])
    white = 0.5 * rng.standard_normal((n_ch, len(t)))
    data = alpha + theta + white
    return {"data": data, "sfreq": fs, "ch_names": [f"Ch{i}" for i in range(n_ch)], "is_synthetic": True}


def load_xiang_session(session: str, max_seconds: float = 60.0, seed: int = 42) -> Dict[str, object]:
    """Fetch and read one OpenNeuro ``ds004902`` eyes-closed EEGLAB session."""
    base = f"{SUBJ_ID}/{session}/eeg/{SUBJ_ID}_{session}_task-eyesclosed_eeg"
    try:
        set_path = neuro_io.fetch_openneuro_s3_file(DS_ID, f"{base}.set", subdir="xiang2024")
        neuro_io.fetch_openneuro_s3_file(DS_ID, f"{base}.fdt", subdir="xiang2024")
        rec = neuro_io.read_eeglab_set(set_path, max_seconds=max_seconds)
        rec["is_synthetic"] = False
        return rec
    except Exception as exc:
        warnings.warn(
            f"Could not fetch OpenNeuro ds004902 {session} ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_sleep_eeg(seed=seed, is_sd=(session == "ses-2"))


def load_xiang_pair(max_seconds: float = 60.0, seed: int = 42) -> Dict[str, Dict[str, object]]:
    """Load paired Normal Sleep (``ses-1``) and Sleep Deprivation (``ses-2``) recordings."""
    return {
        "ns": load_xiang_session("ses-1", max_seconds=max_seconds, seed=seed),
        "sd": load_xiang_session("ses-2", max_seconds=max_seconds, seed=seed),
    }


def preprocess_eeg(data_ch_t: np.ndarray, fs_hz: float, band: Tuple[float, float] = (1.0, 45.0)) -> np.ndarray:
    """Apply common-average reference and zero-phase Butterworth bandpass filtering."""
    x = np.asarray(data_ch_t, dtype=np.float64)
    x = x - np.mean(x, axis=0, keepdims=True)
    x = x - np.mean(x, axis=1, keepdims=True)
    hi = min(band[1], 0.45 * fs_hz)
    sos = signal.butter(4, [band[0], hi], btype="bandpass", fs=fs_hz, output="sos")
    return signal.sosfiltfilt(sos, x, axis=1)


def compute_eeg_summary(
    data_ch_t: np.ndarray,
    fs_hz: float,
    n_lzc_ch: int = 24,
    fit_range: Tuple[float, float] = (3.0, 40.0),
) -> Dict[str, object]:
    """Extract Welch PSD, peak frequency, ``1/f`` exponent, relative bandpower, LZC, and spectral entropy."""
    xf = preprocess_eeg(data_ch_t, fs_hz)
    nperseg = min(int(round(4.0 * fs_hz)), xf.shape[1])
    freqs, psd = spectral.compute_welch_psd(xf.T, fs=fs_hz, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    peak_hz = float(spectral.compute_peak_frequency(freqs, psd_mean, band=(3.0, 15.0)))
    _, exp_all, _ = spectral.detrend_one_over_f(freqs, psd, fit_range=fit_range, axis=0)
    bp = spectral.compute_bandpower(freqs, psd_mean, BANDS, relative=True)

    target_fs_hz = 100.0
    if abs(fs_hz - target_fs_hz) > 1e-6:
        ratio = Fraction(target_fs_hz / fs_hz).limit_denominator(1000)
        xd = signal.resample_poly(xf, ratio.numerator, ratio.denominator, axis=1)
    else:
        xd = xf
    xd = xd[:, :600]  # Exact matched 6.0 s window at 100 Hz for both empirical and simulated EEG.
    pick = np.linspace(0, xd.shape[0] - 1, min(n_lzc_ch, xd.shape[0])).astype(int)
    lzcs = [float(complexity.compute_lzc(xd[i])) for i in pick]
    spes = [float(complexity.compute_spectral_entropy(xd[i])) for i in pick]
    return {
        "freqs": freqs,
        "psd_mean": psd_mean,
        "peak_hz": peak_hz,
        "one_over_f_exp": float(-np.nanmedian(exp_all)),  # Positive exponent χ = -slope.
        "bandpower": {k: float(v) for k, v in bp.items()},
        "lzc": float(np.mean(lzcs)),
        "spectral_entropy": float(np.mean(spes)),
    }


def build_eeg_gain_matrix(centres_mm: np.ndarray, n_sensors: int = 61) -> np.ndarray:
    """Build a smooth upper-hemisphere spherical-proxy cortical-to-EEG gain matrix (61 sensors)."""
    pts = np.asarray(centres_mm, dtype=np.float64)
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(pts_c, axis=1, keepdims=True) + 1e-12
    u_reg = pts_c / norms
    idx = np.arange(n_sensors, dtype=np.float64) + 0.5
    # Upper-hemisphere Fibonacci montage (z in [0.15, 1.0]) matching scalp EEG coverage.
    z = 0.15 + 0.85 * (idx / n_sensors)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z ** 2))
    u_sen = np.column_stack([r_xy * np.cos(theta), r_xy * np.sin(theta), z])
    cos_ang = np.clip(u_sen @ u_reg.T, -1.0, 1.0)
    gain = np.exp(-3.0 * (1.0 - cos_ang))
    return gain / np.maximum(gain.sum(axis=1, keepdims=True), 1e-12)


def prepare_tvb_connectome(conn) -> Tuple[np.ndarray, np.ndarray]:
    """Return zero-diagonal row-normalized weights and symmetrized tract lengths."""
    w = np.array(conn.weights, dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    rs = w.sum(axis=1, keepdims=True)
    w_norm = np.divide(w, rs, out=np.zeros_like(w), where=rs > 0)
    lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
    np.fill_diagonal(lengths, 0.0)
    return w_norm, lengths


def plot_xiang_comparison(
    emp_ns: Dict[str, object],
    emp_sd: Dict[str, object],
    sim_ns: Dict[str, object],
    sim_sd: Dict[str, object],
    b_vals: np.ndarray,
    sweep_res: List[Dict[str, object]],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical NS vs SD EEG alongside TVB JansenRit inhibitory-decay sweep."""
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.0))
    tag = " [Synthetic Fallback]" if is_synthetic else ""
    fig.suptitle(
        f"Xiang et al. (2024) — Sleep Deprivation EEG vs. TVB JansenRit Slowing{tag}",
        fontsize=11.5,
        fontweight="bold",
    )
    _plot_psd_panel(axes[0], emp_ns, emp_sd, "Empirical sub-01 EC PSD", "NS (ses-1)", "SD (ses-2)")
    _plot_psd_panel(axes[1], sim_ns, sim_sd, "TVB JansenRit EEG PSD", f"NS (b={b_vals[0]:.3f})", f"SD (b={b_vals[1]:.3f})")
    _plot_bandpower_panel(axes[2], emp_ns, emp_sd, sim_ns, sim_sd)
    _plot_sweep_panel(axes[3], b_vals, sweep_res, emp_ns, emp_sd)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


def _plot_psd_panel(ax, a: Dict[str, object], b: Dict[str, object], title: str, la: str, lb: str) -> None:
    fa, pa = np.asarray(a["freqs"]), np.asarray(a["psd_mean"])
    fb, pb = np.asarray(b["freqs"]), np.asarray(b["psd_mean"])
    ma = (fa >= 1.0) & (fa <= 35.0)
    mb = (fb >= 1.0) & (fb <= 35.0)
    ax.semilogy(fa[ma], pa[ma] / np.max(pa[ma]), color="#2b6cb0", lw=2.0, label=f"{la} ({a['peak_hz']:.1f} Hz)")
    ax.semilogy(fb[mb], pb[mb] / np.max(pa[ma]), color="#c53030", lw=2.0, label=f"{lb} ({b['peak_hz']:.1f} Hz)")
    ax.axvspan(8.0, 13.0, color="gray", alpha=0.12)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized PSD")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)


def _plot_bandpower_panel(ax, emp_ns, emp_sd, sim_ns, sim_sd) -> None:
    x = np.arange(len(BAND_NAMES))
    w = 0.2
    vals = [
        ([emp_ns["bandpower"][k] for k in BAND_NAMES], "Emp NS", "#2b6cb0"),
        ([emp_sd["bandpower"][k] for k in BAND_NAMES], "Emp SD", "#c53030"),
        ([sim_ns["bandpower"][k] for k in BAND_NAMES], "TVB NS", "#63b3ed"),
        ([sim_sd["bandpower"][k] for k in BAND_NAMES], "TVB SD", "#fc8181"),
    ]
    for i, (ys, lbl, col) in enumerate(vals):
        ax.bar(x + (i - 1.5) * w, ys, width=w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([k.capitalize() for k in BAND_NAMES])
    ax.set_ylabel("Relative band power")
    ax.set_ylim(0.0, max(max(max(ys) for ys, _, _ in vals) * 1.24, 0.1))
    ax.set_title("Band-Power Redistribution", fontsize=10, fontweight="bold", pad=32)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.00))
    ax.grid(axis="y", alpha=0.25)


def _plot_sweep_panel(ax, b_vals: np.ndarray, sweep_res: List[Dict[str, object]], emp_ns, emp_sd) -> None:
    peaks = [float(r["peak_hz"]) for r in sweep_res]
    alphas = [float(r["bandpower"]["alpha"]) for r in sweep_res]
    ax.plot(b_vals * 1000.0, peaks, marker="o", color="#2b6cb0", lw=2.0, label="Peak freq (Hz)")
    ax.axhline(float(emp_ns["peak_hz"]), color="#2b6cb0", ls=":", lw=1.1)
    ax.axhline(float(emp_sd["peak_hz"]), color="#c53030", ls=":", lw=1.1)
    ax.set_xlabel("Inhibitory decay rate b (s⁻¹)")
    ax.set_ylabel("Peak frequency (Hz)", color="#2b6cb0")
    ax.set_title("TVB Slowing Sweep (b)", fontsize=10, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(b_vals * 1000.0, alphas, marker="s", color="#d69e2e", lw=1.8, label="Rel. alpha")
    ax2.set_ylabel("Relative alpha power", color="#b7791f")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)
