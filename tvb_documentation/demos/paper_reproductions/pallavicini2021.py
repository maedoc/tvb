# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, empirical BDF analysis, and plotting for Pallavicini et al. (2021).

Paper: Pallavicini, C., Cavanna, F., Zamberlan, F., et al. (2021).
Neural and subjective effects of inhaled N,N-dimethyltryptamine in natural settings.
*Journal of Psychopharmacology*, 35(4), 406–420.
DOI: 10.1177/0269881120981384 (SAGE subscription — NO manuscript figures reproduced).
Data: Zenodo record 3992359 (CC-BY 4.0).
"""

from __future__ import annotations

import csv
import pathlib
import warnings
from fractions import Fraction
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from tvb.analyzers import complexity, spectral

from . import data_utils, neuro_io

ZENODO_BASE = "https://zenodo.org/api/records/3992359/files"
SCALES_CSV = "scales_results.csv"
SUBJ_EC_BDF = "S32-EC.bdf"
SUBJ_DMT_BDF = "S32-DMT.bdf"
POSTERIOR_CHS = ("O1", "O2", "Oz", "POz", "Pz", "P3", "P4", "P7", "P8")
BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 40.0),
}
BAND_ORDER = ("delta", "theta", "alpha", "beta", "gamma")


def _synthetic_dmt_bdf(seed: int = 42, is_dmt: bool = False) -> Dict[str, object]:
    rng = np.random.default_rng(seed + (77 if is_dmt else 0))
    ch_names = [
        "Fp1", "Fp2", "Fz", "F7", "F8", "FC1", "FC2", "Cz", "C3", "C4", "T7", "T8",
        "CPz", "CP1", "CP2", "CP5", "CP6", "M1", "M2", "Pz", "P3", "P4", "O1", "O2",
    ]
    fs, dur_s = 500.0, 24.0
    t = np.arange(int(fs * dur_s)) / fs
    n_ch = len(ch_names)
    alpha_amp = 0.25 if is_dmt else 1.15
    noise_amp = 1.10 if is_dmt else 0.45
    ph = rng.uniform(0.0, 2.0 * np.pi, (n_ch, 1))
    alpha = alpha_amp * np.sin(2.0 * np.pi * 10.0 * t[None, :] + ph)
    delta = (0.95 if is_dmt else 0.55) * np.sin(2.0 * np.pi * 2.2 * t[None, :] + 0.5 * ph)
    data = alpha + delta + noise_amp * rng.standard_normal((n_ch, len(t)))
    return {"data": data, "sfreq": fs, "ch_names": ch_names, "is_synthetic": True}


def _parse_scales(csv_path: pathlib.Path, target_id: str = "S32") -> Dict[str, float]:
    vals_5d: List[float] = []
    subj_5d = float("nan")
    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        id_col = reader.fieldnames[0] if reader.fieldnames else ""
        for row in reader:
            raw = str(row.get("5D-Total", "")).replace(",", ".")
            try:
                v = float(raw)
            except ValueError:
                continue
            vals_5d.append(v)
            if str(row.get(id_col, "")).startswith(target_id):
                subj_5d = v
    arr = np.asarray(vals_5d, dtype=np.float64)
    return {
        "n_participants": float(len(arr)),
        "s32_5d_total": subj_5d,
        "cohort_5d_mean": float(np.nanmean(arr)) if arr.size else float("nan"),
        "cohort_5d_std": float(np.nanstd(arr)) if arr.size else float("nan"),
    }


def load_pallavicini_dataset(max_seconds: float = 120.0, seed: int = 42) -> Dict[str, object]:
    """Download CC-BY 4.0 Zenodo ``3992359`` psychometric CSV and paired S32 EC/DMT ``.bdf`` files."""
    pdir = data_utils.cache_dir("pallavicini2021")
    try:
        p_csv = data_utils.ensure_file(f"{ZENODO_BASE}/{SCALES_CSV}/content", pdir / SCALES_CSV, user_agent="curl/8.5.0")
        p_ec = data_utils.ensure_file(f"{ZENODO_BASE}/{SUBJ_EC_BDF}/content", pdir / SUBJ_EC_BDF, user_agent="curl/8.5.0")
        p_dmt = data_utils.ensure_file(f"{ZENODO_BASE}/{SUBJ_DMT_BDF}/content", pdir / SUBJ_DMT_BDF, user_agent="curl/8.5.0")
        scales = _parse_scales(p_csv, target_id="S32")
        ec = neuro_io.read_bdf(p_ec, max_seconds=max_seconds)
        dmt = neuro_io.read_bdf(p_dmt, max_seconds=max_seconds)
        ec["is_synthetic"] = False
        dmt["is_synthetic"] = False
        return {"scales": scales, "ec": ec, "dmt": dmt, "is_synthetic": False}
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Pallavicini et al. (2021) Zenodo 3992359 ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {
            "scales": {"n_participants": 35.0, "s32_5d_total": 761.0, "cohort_5d_mean": 720.0, "cohort_5d_std": 180.0},
            "ec": _synthetic_dmt_bdf(seed=seed, is_dmt=False),
            "dmt": _synthetic_dmt_bdf(seed=seed, is_dmt=True),
            "is_synthetic": True,
        }


def _select_clean_epochs(
    xf: np.ndarray,
    fs_hz: float,
    epoch_s: float = 4.0,
    return_mask: bool = False,
):
    ep_len = int(round(epoch_s * fs_hz))
    n_ep = xf.shape[1] // ep_len
    if n_ep < 2:
        eps = xf[:, :, None].transpose(0, 2, 1)
        keep = np.ones(1, dtype=bool)
        return (eps, keep) if return_mask else eps
    eps = xf[:, : n_ep * ep_len].reshape(xf.shape[0], n_ep, ep_len)
    rms = np.sqrt(np.mean(eps ** 2, axis=(0, 2)))
    keep = rms <= np.percentile(rms, 75)
    return (eps[:, keep, :], keep) if return_mask else eps[:, keep, :]


def analyze_dmt_eeg(rec: Dict[str, object], fit_range: Tuple[float, float] = (3.0, 40.0)) -> Dict[str, object]:
    """Compute CAR, unified 3–40 Hz RMS-cleaned per-epoch Welch PSD, ``1/f`` slope, bandpower, and LZC."""
    fs = float(rec["sfreq"])
    ch_names = list(rec["ch_names"])
    x = np.asarray(rec["data"], dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    # Unified 3–40 Hz bandpass suppresses the 0.6/2.1 Hz blink/drift skirt in S32-DMT.bdf
    # (aligned with the 3–40 Hz 1/f fit range) while preserving the clean-epoch RMS mask across PSD, LZC, and SpEnt.
    sos = signal.butter(4, [3.0, min(40.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    xf = signal.sosfiltfilt(sos, x, axis=1)
    eps, keep_mask = _select_clean_epochs(xf, fs, epoch_s=4.0, return_mask=True)

    post_idx = [i for i, c in enumerate(ch_names) if c in POSTERIOR_CHS]
    if not post_idx:
        post_idx = list(range(len(ch_names)))
    # Compute Welch PSD per 4 s epoch and average across kept epochs (no non-contiguous concat!).
    ep_len = eps.shape[2]
    nperseg = min(int(round(4.0 * fs)), ep_len)
    psd_epochs = []
    freqs = None
    for ei in range(eps.shape[1]):
        freqs, psd_e = spectral.compute_welch_psd(eps[:, ei, :].T, fs=fs, nperseg=nperseg, axis=0)
        psd_epochs.append(psd_e)
    psd = np.mean(psd_epochs, axis=0)
    psd_post = psd[:, post_idx].mean(axis=1)
    _, exp_all, _ = spectral.detrend_one_over_f(freqs, psd[:, post_idx], fit_range=fit_range, axis=0)
    bp = spectral.compute_bandpower(freqs, psd_post, BANDS, relative=True)

    step = max(1, int(round(fs / 100.0)))
    n_ep_use = min(6, eps.shape[1])
    lzcs = [float(complexity.compute_lzc(eps[ch, ei, ::step])) for ch in post_idx for ei in range(n_ep_use)]
    spes = [float(complexity.compute_spectral_entropy(eps[ch, ei, ::step])) for ch in post_idx for ei in range(n_ep_use)]
    return {
        "freqs": freqs,
        "psd_post": psd_post,
        "bandpower": {k: float(v) for k, v in bp.items()},
        "one_over_f_exp": float(np.nanmedian(exp_all)),
        "lzc": float(np.mean(lzcs)),
        "spectral_entropy": float(np.mean(spes)),
        "n_epochs_kept": int(np.sum(keep_mask)),
    }


def build_biosemi24_gain(
    centres_mm: np.ndarray,
    n_sensors: int = 24,
    return_posterior_idx: bool = False,
):
    """Build a centered 24-channel spherical-proxy BioSemi EEG forward gain matrix.

    ``connectivity_76.zip`` axis 0 runs Posterior -> Anterior, so the 5 sensors with
    smallest ``u_sen[:, 0]`` correspond to the posterior subset matching ``Pz, P3, P4, O1, O2``.
    """
    pts = np.asarray(centres_mm, dtype=np.float64)
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    u_reg = pts_c / (np.linalg.norm(pts_c, axis=1, keepdims=True) + 1e-12)
    idx = np.arange(n_sensors, dtype=np.float64) + 0.5
    phi = np.arccos(np.clip(1.0 - 2.0 * idx / n_sensors, -1.0, 1.0))
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    u_sen = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    cos_ang = np.clip(u_sen @ u_reg.T, -1.0, 1.0)
    gain = np.exp(-3.5 * (1.0 - cos_ang))
    gain = gain / np.maximum(gain.sum(axis=1, keepdims=True), 1e-12)
    if return_posterior_idx:
        post_idx = np.argsort(u_sen[:, 0])[:5]
        return gain, post_idx
    return gain


def analyze_tvb_eeg(
    eeg_t_ch: np.ndarray,
    fs_hz: float,
    fit_range: Tuple[float, float] = (3.0, 40.0),
    channel_idx: np.ndarray | None = None,
) -> Dict[str, object]:
    """Compute PSD, ``1/f`` slope, bandpower, LZC, and spectral entropy on simulated EEG."""
    x = np.asarray(eeg_t_ch, dtype=np.float64)
    if channel_idx is not None:
        x = x[:, channel_idx]
    x = x - x.mean(axis=0, keepdims=True)
    nperseg = min(512, x.shape[0])
    freqs, psd = spectral.compute_welch_psd(x, fs=fs_hz, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    _, exp_all, _ = spectral.detrend_one_over_f(freqs, psd, fit_range=fit_range, axis=0)
    bp = spectral.compute_bandpower(freqs, psd_mean, BANDS, relative=True)
    if abs(fs_hz - 100.0) > 1e-6:
        ratio = Fraction(100.0 / fs_hz).limit_denominator(100)
        x_100 = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0)
    else:
        x_100 = x
    lzcs = [float(complexity.compute_lzc(x_100[:, i])) for i in range(x_100.shape[1])]
    spes = [float(complexity.compute_spectral_entropy(x_100[:, i])) for i in range(x_100.shape[1])]
    return {
        "freqs": freqs,
        "psd_mean": psd_mean,
        "bandpower": {k: float(v) for k, v in bp.items()},
        "one_over_f_exp": float(np.nanmedian(exp_all)),
        "lzc": float(np.mean(lzcs)),
        "spectral_entropy": float(np.mean(spes)),
    }


def plot_pallavicini_results(
    emp_ec: Dict[str, object],
    emp_dmt: Dict[str, object],
    scales: Dict[str, float],
    s_vals: np.ndarray,
    sweep_metrics: List[Dict[str, object]],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical Zenodo 3992359 EC vs DMT EEG alongside TVB Zerlaut 5-HT2A sweep."""
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 4.0))
    tag = " [Synthetic Fallback]" if is_synthetic else ""
    fig.suptitle(
        f"Pallavicini et al. (2021) — Empirical DMT EEG (5D-ASC={scales['s32_5d_total']:.0f}) vs. TVB Zerlaut 5-HT2A{tag}",
        fontsize=11.5,
        fontweight="bold",
    )
    _plot_emp_psd(axes[0], emp_ec, emp_dmt)
    _plot_emp_bands(axes[1], emp_ec, emp_dmt)
    _plot_tvb_sweep_metrics(axes[2], s_vals, sweep_metrics)
    _plot_delta_comparison(axes[3], emp_ec, emp_dmt, sweep_metrics[0], sweep_metrics[-1])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def _plot_emp_psd(ax, emp_ec: Dict[str, object], emp_dmt: Dict[str, object]) -> None:
    fe, pe = np.asarray(emp_ec["freqs"]), np.asarray(emp_ec["psd_post"])
    fd, pd = np.asarray(emp_dmt["freqs"]), np.asarray(emp_dmt["psd_post"])
    m = (fe >= 1.0) & (fe <= 40.0)
    ref = float(np.max(pe[m])) + 1e-18
    ax.semilogy(fe[m], pe[m] / ref, color="#2b6cb0", lw=2.0, label=f"EC (slope={emp_ec['one_over_f_exp']:.2f})")
    ax.semilogy(fd[m], pd[m] / ref, color="#d53f8c", lw=2.0, label=f"DMT (slope={emp_dmt['one_over_f_exp']:.2f})")
    ax.axvspan(8.0, 12.0, color="gray", alpha=0.14)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized posterior PSD")
    ax.set_title("Empirical S32 EC vs. DMT PSD", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)


def _plot_emp_bands(ax, emp_ec: Dict[str, object], emp_dmt: Dict[str, object]) -> None:
    x = np.arange(len(BAND_ORDER))
    w = 0.36
    ax.bar(x - w / 2, [emp_ec["bandpower"][k] for k in BAND_ORDER], w, color="#2b6cb0", label="EC")
    ax.bar(x + w / 2, [emp_dmt["bandpower"][k] for k in BAND_ORDER], w, color="#d53f8c", label="DMT")
    ax.set_xticks(x)
    ax.set_xticklabels(["Delta*\n(3–4 Hz)" if k == "delta" else k.capitalize() for k in BAND_ORDER], fontsize=8.0)
    ax.set_ylabel("Relative posterior power")
    ax.set_title("Empirical Band Shift (3–40 Hz, per-epoch PSD)", fontsize=9.1, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def _plot_tvb_sweep_metrics(ax, s_vals: np.ndarray, sweep_metrics: List[Dict[str, object]]) -> None:
    slopes = [float(r["one_over_f_exp"]) for r in sweep_metrics]
    lzcs = [float(r["lzc"]) for r in sweep_metrics]
    ax.plot(s_vals, slopes, marker="o", color="#2b6cb0", lw=2.0, label="1/f slope")
    ax.set_xlabel("5-HT2A gain s")
    ax.set_ylabel("1/f log-log slope (flattening ↑)", color="#2b6cb0")
    ax.set_title("TVB Zerlaut 5-HT2A Sweep", fontsize=10, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(s_vals, lzcs, marker="s", color="#d53f8c", lw=2.0, label="LZC")
    ax2.set_ylabel("Lempel-Ziv complexity", color="#b83280")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", frameon=False, fontsize=8)
    ax.grid(alpha=0.25)


def _plot_delta_comparison(ax, emp_ec, emp_dmt, tvb_ec, tvb_dmt) -> None:
    labels = ["Δ 1/f (3–40 Hz)\n(DMT − EC)", "Δ LZC\n(DMT − EC)"]
    emp_d = [
        float(emp_dmt["one_over_f_exp"] - emp_ec["one_over_f_exp"]),
        float(emp_dmt["lzc"] - emp_ec["lzc"]),
    ]
    tvb_d = [
        float(tvb_dmt["one_over_f_exp"] - tvb_ec["one_over_f_exp"]),
        float(tvb_dmt["lzc"] - tvb_ec["lzc"]),
    ]
    x = np.arange(2)
    w = 0.34
    ax.bar(x - w / 2, emp_d, w, color="#4a5568", label="Empirical S32")
    ax.bar(x + w / 2, tvb_d, w, color="#805ad5", label="TVB Zerlaut")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Change (DMT − EC)")
    ax.set_title("Signature Direction Match", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
