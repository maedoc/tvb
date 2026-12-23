# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, 2D-FFT traveling-wave analysis, and plotting for Alamia & VanRullen (2019).

Paper: Alamia, A., & VanRullen, R. (2019). Alpha oscillations and traveling waves:
Signatures of predictive coding? *PLOS Biology*, 17(10), e3000487.
DOI: 10.1371/journal.pbio.3000487 (CC-BY 4.0).
Data: OSF node nc4rg (`echoesData.mat`, `chanLocs.mat`).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import loadmat
from tvb.analyzers import spectral, waves

from . import data_utils

ECHOES_URL = "https://osf.io/download/k23vr/"
CHANLOCS_URL = "https://osf.io/download/nmxt6/"
MIDLINE_LABELS = ("Oz", "POz", "Pz", "CPz", "Cz", "FCz", "Fz")


def _extract_chan_coords(chan_arr: np.ndarray) -> Tuple[List[str], np.ndarray]:
    labels: List[str] = []
    coords: List[List[float]] = []
    for ch in chan_arr.ravel():
        labels.append(str(getattr(ch, "labels", "")))
        coords.append([float(getattr(ch, "X", 0.0)), float(getattr(ch, "Y", 0.0)), float(getattr(ch, "Z", 0.0))])
    return labels, np.asarray(coords, dtype=np.float64)


def _synthetic_echoes_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_subj, n_ch, n_t = 20, 7, 273
    fs = 160.0
    t = np.arange(n_t) / fs
    x = np.arange(n_ch)[:, None]
    subjects = []
    for _ in range(n_subj):
        env = np.exp(-t / 1.2)
        phase = 2.0 * np.pi * (10.0 + rng.normal(0.0, 0.5)) * t[None, :] - 0.55 * x
        sig = env[None, :] * np.cos(phase + rng.uniform(0, 2 * np.pi)) + 0.4 * rng.standard_normal((n_ch, n_t))
        subjects.append(sig)
    coords = np.column_stack([np.linspace(-80.0, 80.0, n_ch), np.zeros(n_ch), np.full(n_ch, 75.0)])
    return {
        "midline_epochs": np.stack(subjects, axis=0),
        "times_s": t,
        "fs_hz": fs,
        "midline_labels": list(MIDLINE_LABELS),
        "midline_coords": coords,
        "is_synthetic": True,
    }


def load_alamia_dataset(seed: int = 42) -> Dict[str, object]:
    """Load OSF ``echoesData.mat`` and ``chanLocs.mat`` for midline ``Oz->Fz`` electrodes."""
    adir = data_utils.cache_dir("alamia2019")
    try:
        p_ech = data_utils.ensure_file(ECHOES_URL, adir / "echoesData.mat")
        p_loc = data_utils.ensure_file(CHANLOCS_URL, adir / "chanLocs.mat")
        m_ech = loadmat(p_ech, squeeze_me=True, struct_as_record=False)
        m_loc = loadmat(p_loc, squeeze_me=True, struct_as_record=False)
        labels, coords = _extract_chan_coords(m_loc["chanLocs"][:64])
        mid_idx = [labels.index(nm) for nm in MIDLINE_LABELS]
        ech = m_ech["echoes"]
        dt_s = float(ech[0].times[1] - ech[0].times[0])
        epochs = np.stack([np.asarray(e.data[mid_idx, :], dtype=np.float64) for e in ech], axis=0)
        times_s = np.arange(epochs.shape[2], dtype=np.float64) * dt_s
        return {
            "midline_epochs": epochs,
            "times_s": times_s,
            "fs_hz": 1.0 / dt_s,
            "midline_labels": list(MIDLINE_LABELS),
            "midline_coords": coords[mid_idx],
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Alamia & VanRullen (2019) dataset ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_echoes_dataset(seed=seed)


def compute_2dfft_log_ratio(
    arr_ch_t: np.ndarray,
    fs_hz: float,
    alpha_band: Tuple[float, float] = (8.0, 12.0),
) -> Dict[str, object]:
    """Compute Alamia & VanRullen 2D-FFT log-ratio (dB): positive = forward (Oz -> Fz).

    Rows of ``arr_ch_t`` must be ordered posterior (``Oz``) to anterior (``Fz``).
    """
    x = np.asarray(arr_ch_t, dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    win = np.hanning(x.shape[1])[None, :]
    pwr = np.abs(np.fft.fftshift(np.fft.fft2(x * win))) ** 2
    freqs = np.fft.fftshift(np.fft.fftfreq(x.shape[1], d=1.0 / fs_hz))
    kf = np.fft.fftshift(np.fft.fftfreq(x.shape[0], d=1.0))
    f_pos = freqs > 0.0
    p_fw = pwr[np.ix_(kf < 0.0, f_pos)].max(axis=0)
    p_bw = pwr[np.ix_(kf > 0.0, f_pos)].max(axis=0)
    f_axis = freqs[f_pos]
    lr_db = 10.0 * np.log10(p_fw / np.maximum(p_bw, 1e-18))
    band = (f_axis >= alpha_band[0]) & (f_axis <= alpha_band[1])
    return {
        "freqs": f_axis,
        "lr_db": lr_db,
        "alpha_lr_db": float(lr_db[band].mean()) if np.any(band) else float("nan"),
        "spectrum_2d": pwr,
        "all_freqs": freqs,
        "k_freqs": kf,
    }


def compute_windowed_2dfft_lr(
    arr_ch_t: np.ndarray,
    fs_hz: float,
    win_s: float = 1.0,
    alpha_band: Tuple[float, float] = (8.0, 12.0),
) -> Dict[str, object]:
    """Average 2D-FFT log-ratio spectra over overlapping ``win_s`` segments.

    Computes ``10 * log10(p_fw / p_bw)`` **per window** before averaging in dB
    (contrast with ``alamia2023.compute_2dfft_fw_bw_db``, which averages linear
    power across windows before taking ``10 * log10``; by Jensen's inequality
    the two orders can differ slightly on noisy spectra).
    """
    win_n = min(int(round(win_s * fs_hz)), arr_ch_t.shape[1])
    step = max(1, win_n // 2)
    curves: List[np.ndarray] = []
    alphas: List[float] = []
    freqs = np.array([])
    for start in range(0, arr_ch_t.shape[1] - win_n + 1, step):
        res = compute_2dfft_log_ratio(arr_ch_t[:, start : start + win_n], fs_hz, alpha_band)
        freqs = np.asarray(res["freqs"])
        curves.append(np.asarray(res["lr_db"]))
        alphas.append(float(res["alpha_lr_db"]))
    return {
        "freqs": freqs,
        "lr_db": np.mean(curves, axis=0),
        "alpha_lr_db": float(np.mean(alphas)),
    }


def compute_empirical_traveling_waves(
    epochs: np.ndarray,
    fs_hz: float,
    n_shuffles: int = 40,
    seed: int = 42,
) -> Dict[str, object]:
    """Compute subject-level 2D-FFT log-ratios and electrode-shuffle null distribution."""
    rng = np.random.default_rng(seed)
    n_subj, n_ch, _ = epochs.shape
    win_n = min(int(round(fs_hz)), epochs.shape[2])
    subj_curves: List[np.ndarray] = []
    subj_alpha = np.zeros(n_subj)
    shuf_alpha = np.zeros(n_subj)
    freqs = np.array([])
    for si in range(n_subj):
        seg = epochs[si, :, :win_n]
        res = compute_2dfft_log_ratio(seg, fs_hz)
        freqs = np.asarray(res["freqs"])
        subj_curves.append(np.asarray(res["lr_db"]))
        subj_alpha[si] = float(res["alpha_lr_db"])
        shuf_vals = [
            float(compute_2dfft_log_ratio(seg[rng.permutation(n_ch)], fs_hz)["alpha_lr_db"])
            for _ in range(n_shuffles)
        ]
        shuf_alpha[si] = float(np.mean(shuf_vals))
    return {
        "freqs": freqs,
        "curves": np.stack(subj_curves, axis=0),
        "alpha_lr": subj_alpha,
        "shuf_alpha_lr": shuf_alpha,
    }


def build_midline_eeg_leadfield(n_levels: int = 7, sigma_levels: float = 0.75) -> np.ndarray:
    """Build a Gaussian volume-conduction EEG gain matrix along the midline cortical chain."""
    idx = np.arange(n_levels, dtype=np.float64)
    dist2 = (idx[:, None] - idx[None, :]) ** 2
    gain = np.exp(-0.5 * dist2 / (sigma_levels ** 2))
    return gain / gain.sum(axis=1, keepdims=True)


def measure_phase_wave_direction(
    arr_ch_t: np.ndarray,
    fs_hz: float,
    band: Tuple[float, float] = (8.0, 12.0),
    arc_mm: np.ndarray | None = None,
) -> Dict[str, object]:
    """Filter into alpha band and compute adjacent-channel circular phase-gradient speed (mm/s).

    Computes local differences along the 7-electrode chain (``waves.detect_phase_waves``
    now also handles 1D chains using ``min(2, n_nodes - 1)`` neighbors).
    Positive ``adj_vel_mm_s`` indicates forward (``Oz -> Fz``) propagation.
    """
    sos = signal.butter(3, [band[0], band[1]], btype="bandpass", fs=fs_hz, output="sos")
    filt = signal.sosfiltfilt(sos, arr_ch_t, axis=1)
    phases = np.angle(signal.hilbert(filt, axis=1)).T  # (n_t, n_ch)
    n_ch = phases.shape[1]
    pos_mm = np.arange(n_ch, dtype=np.float64) * 33.6 if arc_mm is None else np.asarray(arc_mm, dtype=np.float64)
    dx_mm = np.maximum(np.diff(pos_mm), 1e-6)
    dphi = np.angle(np.exp(1j * np.diff(phases, axis=1)))
    grad = float(np.median(dphi / dx_mm[None, :]))
    dphi_dt = np.angle(np.exp(1j * np.diff(phases, axis=0))) * fs_hz
    omega = float(np.median(np.abs(dphi_dt)))
    adj_vel = -omega / grad if abs(grad) > 1e-5 else 0.0
    f_psd, psd = spectral.compute_welch_psd(arr_ch_t.T, fs=fs_hz, nperseg=min(256, arr_ch_t.shape[1]), axis=0)
    peak_f = float(spectral.compute_peak_frequency(f_psd, psd.mean(axis=1), band=(4.0, 20.0)))
    return {
        "peak_f_hz": peak_f,
        "adj_dphi": float(np.median(dphi)),
        "adj_vel_mm_s": float(adj_vel),
        "phases": phases,
    }


def plot_empirical_echoes(
    emp_res: Dict[str, object],
    epochs: np.ndarray,
    times_s: np.ndarray,
    labels: Sequence[str],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical perceptual-echo spatio-temporal map and 2D-FFT log-ratio (Figs. 2–3)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    fig.suptitle(
        "Alamia & VanRullen (2019) — Empirical Human EEG Perceptual Echoes (n = 20)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=12,
        fontweight="bold",
    )

    grand = epochs.mean(axis=0)
    vmax = float(np.percentile(np.abs(grand), 98))
    im = axes[0].imshow(
        grand,
        aspect="auto",
        origin="lower",
        extent=[times_s[0], times_s[-1], 0, len(labels) - 1],
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )
    axes[0].set_yticks(np.arange(len(labels)))
    axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("Echo lag (s)")
    axes[0].set_title("Grand-Average Midline Echo")
    fig.colorbar(im, ax=axes[0], shrink=0.82, label="a.u.")

    freqs = np.asarray(emp_res["freqs"])
    curves = np.asarray(emp_res["curves"])
    mu = curves.mean(axis=0)
    sem = curves.std(axis=0) / np.sqrt(len(curves))
    axes[1].plot(freqs, mu, color="#1d3557", lw=2.2, label="FW / BW log-ratio")
    axes[1].fill_between(freqs, mu - sem, mu + sem, color="#457b9d", alpha=0.3)
    axes[1].axvspan(8.0, 12.0, color="#ffb703", alpha=0.25, label="Alpha (8–12 Hz)")
    axes[1].axhline(0.0, color="k", lw=0.8, ls="--")
    axes[1].set_xlim(2.0, 30.0)
    axes[1].set_xlabel("Temporal frequency (Hz)")
    axes[1].set_ylabel("10 log10(FW / BW) (dB)")
    axes[1].set_title("2D-FFT Direction Spectrum")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.3)

    real = np.asarray(emp_res["alpha_lr"])
    shuf = np.asarray(emp_res["shuf_alpha_lr"])
    axes[2].bar(["Real\n(Oz→Fz)", "Shuffled\nnull"], [real.mean(), shuf.mean()], color=["#e63946", "#8d99ae"], width=0.55)
    for r_v, s_v in zip(real, shuf):
        axes[2].plot([0.0, 1.0], [r_v, s_v], color="k", alpha=0.18, lw=0.8)
    axes[2].axhline(0.0, color="k", lw=0.8, ls="--")
    axes[2].set_ylabel("Alpha (8–12 Hz) FW/BW (dB)")
    axes[2].set_title(f"Real = {real.mean():+.2f} dB vs. Null = {shuf.mean():+.2f} dB")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tvb_wave_reversal(
    rest_eeg: np.ndarray,
    echo_eeg: np.ndarray,
    t_s: np.ndarray,
    rest_lr: Dict[str, object],
    echo_lr: Dict[str, object],
    sweep_ratios: np.ndarray,
    sweep_alpha_lr: np.ndarray,
    emp_alpha_mean: float,
    labels: Sequence[str],
) -> plt.Figure:
    """Plot backward (rest) vs. forward (visual echo) wave reversal in TVB predictive-coding chain."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.suptitle(
        "TVB Hierarchical Predictive-Coding Chain — Alpha Traveling-Wave Reversal",
        fontsize=12,
        fontweight="bold",
    )

    show = t_s <= t_s[0] + 0.6
    for ax, arr, title in [
        (axes[0, 0], rest_eeg[:, show], "Rest Regime (Top-Down Feedback): BW Wave (Fz→Oz)"),
        (axes[0, 1], echo_eeg[:, show], "Visual Echo Regime (Bottom-Up Drive): FW Wave (Oz→Fz)"),
    ]:
        vmax = float(np.percentile(np.abs(arr), 98))
        im = ax.imshow(
            arr,
            aspect="auto",
            origin="lower",
            extent=[t_s[show][0], t_s[show][-1], 0, len(labels) - 1],
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
        )
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Time (s)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.82)

    axes[1, 0].plot(rest_lr["freqs"], rest_lr["lr_db"], color="#457b9d", lw=2.2, label=f"Rest / BW ({rest_lr['alpha_lr_db']:+.2f} dB)")
    axes[1, 0].plot(echo_lr["freqs"], echo_lr["lr_db"], color="#e63946", lw=2.2, label=f"Echo / FW ({echo_lr['alpha_lr_db']:+.2f} dB)")
    axes[1, 0].axvspan(8.0, 12.0, color="#ffb703", alpha=0.25)
    axes[1, 0].axhline(0.0, color="k", lw=0.8, ls="--")
    axes[1, 0].set_xlim(2.0, 28.0)
    axes[1, 0].set_xlabel("Temporal frequency (Hz)")
    axes[1, 0].set_ylabel("10 log10(FW / BW) (dB)")
    axes[1, 0].set_title("Simulated EEG 2D-FFT Log-Ratio Spectrum")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(sweep_ratios, sweep_alpha_lr, "o-", color="#1d3557", lw=2.2, label="TVB model")
    axes[1, 1].axhline(emp_alpha_mean, color="#e63946", lw=1.8, ls="--", label=f"Empirical echoes ({emp_alpha_mean:+.2f} dB)")
    axes[1, 1].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[1, 1].set_xlabel("Feedforward fraction g_fw / (g_fw + g_bw)")
    axes[1, 1].set_ylabel("Alpha (8–12 Hz) FW/BW (dB)")
    axes[1, 1].set_title("Wave-Direction Reversal Sweep")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig
