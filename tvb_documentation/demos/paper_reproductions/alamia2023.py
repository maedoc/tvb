# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, bilateral wave metrics, and plotting for Alamia et al. (2023).

Paper: Alamia, A., Terral, L., D'ambra, M. R., & VanRullen, R. (2023). Distinct roles
of forward and backward alpha-band waves in spatial visual attention. *eLife*, 12, e85035.
DOI: 10.7554/eLife.85035 (CC-BY 4.0; code repo CC0-1.0).
Data: OSF project pn784 (`dataWavesAttention.mat`, `outputBehavioral.mat`).
"""

from __future__ import annotations

import warnings
from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
from scipy.io import loadmat
from tvb.analyzers import spectral, waves

from . import data_utils

WAVES_URL = "https://osf.io/download/ka6ch/"
BEHAV_URL = "https://osf.io/download/k2n8b/"
MIDLINE_LABELS = ("Oz", "POz", "Pz", "CPz", "Cz", "FCz", "Fz")


def _synthetic_alamia2023_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_lines, n_f, n_t, n_blk, n_subj = 14, 45, 13, 5, 16
    freqs = np.arange(1, n_f + 1, dtype=np.float64)
    alpha_env = np.exp(-0.5 * ((freqs - 10.0) / 2.2) ** 2)
    base_l = np.zeros((n_lines, n_f, n_t, n_blk, n_subj), dtype=np.float64)
    base_r = np.zeros_like(base_l)
    bwd_l = np.zeros_like(base_l)
    bwd_r = np.zeros_like(base_l)
    for line in range(11):
        # Simulate contralateral FW / ipsilateral BW alpha asymmetry
        fw_w_r = 0.14 if line < 5 else 0.04
        bw_w_r = 0.06 if line < 5 else 0.24
        fw_w_l = 0.04 if line < 5 else 0.14
        bw_w_l = 0.24 if line < 5 else 0.06
        base_r[line] = fw_w_r * alpha_env[None, :, None, None] + 0.04 * rng.standard_normal((n_f, n_t, n_blk, n_subj))
        bwd_r[line] = bw_w_r * alpha_env[None, :, None, None] + 0.04 * rng.standard_normal((n_f, n_t, n_blk, n_subj))
        base_l[line] = fw_w_l * alpha_env[None, :, None, None] + 0.04 * rng.standard_normal((n_f, n_t, n_blk, n_subj))
        bwd_l[line] = bw_w_l * alpha_env[None, :, None, None] + 0.04 * rng.standard_normal((n_f, n_t, n_blk, n_subj))
    return {
        "fwdBLeft": base_l,
        "fwdBRight": base_r,
        "bwdBLeft": bwd_l,
        "bwdBRight": bwd_r,
        "behav_perf": rng.normal(47.0, 1.5, size=(n_subj, 10)),
        "behav_block_dur_s": rng.normal(340.0, 15.0, size=(n_subj, 10)),
        "rt_available": False,
        "is_synthetic": True,
    }


def _extract_behavioral_stats(output_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract per-block accuracy (out of 60 trials) and block duration in seconds.

    Note: ``blk.timeResponse`` stores monotonic Psychtoolbox ``GetSecs()`` wall-clock
    timestamps in seconds (e.g. ~608,030 s), NOT reaction times; trial onset timestamps
    are not stored in ``outputBehavioral.mat``, so trial-level RT cannot be recovered.
    """
    n_subj = len(output_arr)
    perf = np.full((n_subj, 10), np.nan, dtype=np.float64)
    block_dur_s = np.full((n_subj, 10), np.nan, dtype=np.float64)
    for si, subj in enumerate(output_arr):
        for bi, blk in enumerate(subj.data):
            perf[si, bi] = float(blk.performance)
            t_resp = np.asarray(blk.timeResponse, dtype=np.float64)
            valid = t_resp[np.isfinite(t_resp) & (t_resp > 0.0)]
            if valid.size >= 2:
                block_dur_s[si, bi] = float(np.max(valid) - np.min(valid))
    return perf, block_dur_s


def load_alamia2023_dataset(seed: int = 42) -> Dict[str, object]:
    """Load OSF ``dataWavesAttention.mat`` and ``outputBehavioral.mat`` (zero-auth)."""
    adir = data_utils.cache_dir("alamia2023")
    try:
        p_w = data_utils.ensure_file(WAVES_URL, adir / "dataWavesAttention.mat")
        p_b = data_utils.ensure_file(BEHAV_URL, adir / "outputBehavioral.mat")
        res = loadmat(p_w, squeeze_me=True, struct_as_record=False)["results100"]
        out_b = loadmat(p_b, squeeze_me=True, struct_as_record=False)["output"]
        perf, block_dur_s = _extract_behavioral_stats(out_b)
        return {
            "fwdBLeft": np.asarray(res.fwdBLeft, dtype=np.float64),
            "fwdBRight": np.asarray(res.fwdBRight, dtype=np.float64),
            "bwdBLeft": np.asarray(res.bwdBLeft, dtype=np.float64),
            "bwdBRight": np.asarray(res.bwdBRight, dtype=np.float64),
            "behav_perf": perf,
            "behav_block_dur_s": block_dur_s,
            "rt_available": False,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Alamia et al. (2023) dataset ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_alamia2023_dataset(seed=seed)


def _center_bilateral_profile(arr_lines_subj: np.ndarray) -> np.ndarray:
    """Apply Alamia et al. (2023) ``normalizingFunction`` subtracting contra/ipsi mean.

    Because each symmetric pair ``(i, 10-i)`` subtracts ``0.5 * (x[i] + x[10-i])``,
    this transform algebraically enforces ``centered[10-i] == -centered[i]`` (mirror
    images across the midline), isolating lateralized asymmetry rather than two
    independent hemispheric amplitudes.
    """
    out = np.asarray(arr_lines_subj, dtype=np.float64).copy()
    norm = np.zeros_like(out)
    for ii in range(11):
        pair = 0.5 * (out[ii] + out[10 - ii])
        norm[ii] = pair
        norm[10 - ii] = pair
    norm[5] = out[5]
    return out - norm


def summarize_empirical_attention(ds: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Replicate ``prepareWaves.m`` + ``plotResBlock.m`` folding Attend-Left & Attend-Right."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fwd_l = np.nanmean(np.nanmedian(ds["fwdBLeft"], axis=2), axis=2)  # (14, 45, 16)
        fwd_r = np.nanmean(np.nanmedian(ds["fwdBRight"], axis=2), axis=2)
        bwd_l = np.nanmean(np.nanmedian(ds["bwdBLeft"], axis=2), axis=2)
        bwd_r = np.nanmean(np.nanmedian(ds["bwdBRight"], axis=2), axis=2)
    # Align so lines 0..4 = contralateral hemisphere, 5 = midline, 6..10 = ipsilateral hemisphere
    fwd = 0.5 * (fwd_r[:11] + fwd_l[10::-1])
    bwd = 0.5 * (bwd_r[:11] + bwd_l[10::-1])
    freqs = np.arange(1, fwd.shape[1] + 1, dtype=np.float64)
    alpha_mask = (freqs >= 8.0) & (freqs <= 12.0)

    alpha_fw_raw = np.nanmean(fwd[:, alpha_mask, :], axis=1)  # (11, 16)
    alpha_bw_raw = np.nanmean(bwd[:, alpha_mask, :], axis=1)
    alpha_fw_ctr = _center_bilateral_profile(alpha_fw_raw)
    alpha_bw_ctr = _center_bilateral_profile(alpha_bw_raw)

    contra_fw = np.nanmean(alpha_fw_ctr[:5], axis=0)
    ipsi_fw = np.nanmean(alpha_fw_ctr[6:11], axis=0)
    contra_bw = np.nanmean(alpha_bw_ctr[:5], axis=0)
    ipsi_bw = np.nanmean(alpha_bw_ctr[6:11], axis=0)
    t_fw, p_fw = stats.ttest_rel(contra_fw, ipsi_fw, nan_policy="omit")
    t_bw, p_bw = stats.ttest_rel(contra_bw, ipsi_bw, nan_policy="omit")

    return {
        "freqs": freqs,
        "fwd_spec_contra": np.nanmean(fwd[:5], axis=0),  # (45, 16)
        "fwd_spec_ipsi": np.nanmean(fwd[6:11], axis=0),
        "bwd_spec_contra": np.nanmean(bwd[:5], axis=0),
        "bwd_spec_ipsi": np.nanmean(bwd[6:11], axis=0),
        "alpha_fw_lines": alpha_fw_ctr,
        "alpha_bw_lines": alpha_bw_ctr,
        "contra_fw": contra_fw,
        "ipsi_fw": ipsi_fw,
        "contra_bw": contra_bw,
        "ipsi_bw": ipsi_bw,
        "fw_ttest_t": float(t_fw),
        "fw_ttest_p": float(p_fw),
        "bw_ttest_t": float(t_bw),
        "bw_ttest_p": float(p_bw),
        "alpha_fw_raw": alpha_fw_raw,
        "alpha_bw_raw": alpha_bw_raw,
    }


def build_hemisphere_eeg_gain(n_levels: int = 7, sigma: float = 0.70) -> np.ndarray:
    """Build normalized Gaussian volume-conduction leadfield for one hemisphere strip."""
    idx = np.arange(n_levels, dtype=np.float64)
    dist2 = (idx[:, None] - idx[None, :]) ** 2
    g = np.exp(-0.5 * dist2 / (sigma ** 2))
    return g / g.sum(axis=1, keepdims=True)


def compute_2dfft_fw_bw_db(
    arr_ch_t: np.ndarray,
    fs_hz: float,
    win_s: float = 1.0,
    alpha_band: Tuple[float, float] = (8.0, 12.0),
) -> Dict[str, float | np.ndarray]:
    """Compute windowed 2D-FFT FW/BW power log-ratio (dB; no shuffled null).

    Uses ``win_s = 1.0 s`` (50% overlap; 1 Hz frequency resolution across 8–12 Hz)
    rather than the paper Methods' 500-ms window (250-ms overlap) and shuffled-null
    ``FW_ss / BW_ss`` normalization. Averages linear ``p_fw`` and ``p_bw`` across
    windows before computing ``10 * log10(p_fw / p_bw)`` (contrast with
    ``alamia2019.compute_windowed_2dfft_lr``, which averages per-window dB ratios;
    by Jensen's inequality the two orders can differ slightly on noisy spectra).
    """
    x = np.asarray(arr_ch_t, dtype=np.float64)
    n_ch, n_t = x.shape
    win_n = min(int(round(win_s * fs_hz)), n_t)
    step = max(1, win_n // 2)
    win = np.hanning(win_n)[None, :]
    fw_list, bw_list = [], []
    freqs = np.array([])
    for start in range(0, n_t - win_n + 1, step):
        seg = x[:, start : start + win_n]
        seg = seg - seg.mean(axis=1, keepdims=True)
        pwr = np.abs(np.fft.fftshift(np.fft.fft2(seg * win))) ** 2
        f_all = np.fft.fftshift(np.fft.fftfreq(win_n, d=1.0 / fs_hz))
        kf = np.fft.fftshift(np.fft.fftfreq(n_ch, d=1.0))
        f_pos = f_all > 0.0
        freqs = f_all[f_pos]
        fw_list.append(pwr[np.ix_(kf < 0.0, f_pos)].max(axis=0))
        bw_list.append(pwr[np.ix_(kf > 0.0, f_pos)].max(axis=0))
    p_fw = np.mean(fw_list, axis=0)
    p_bw = np.mean(bw_list, axis=0)
    lr_db = 10.0 * np.log10(np.maximum(p_fw, 1e-18) / np.maximum(p_bw, 1e-18))
    band = (freqs >= alpha_band[0]) & (freqs <= alpha_band[1])
    return {
        "freqs": freqs,
        "p_fw": p_fw,
        "p_bw": p_bw,
        "lr_db": lr_db,
        "alpha_fw_db": float(10.0 * np.log10(np.maximum(p_fw[band].mean(), 1e-18))) if np.any(band) else np.nan,
        "alpha_bw_db": float(10.0 * np.log10(np.maximum(p_bw[band].mean(), 1e-18))) if np.any(band) else np.nan,
        "alpha_lr_db": float(lr_db[band].mean()) if np.any(band) else np.nan,
    }


def _adjacent_phase_wave_stats(
    phases_t_ch: np.ndarray, fs_hz: float, spacing_mm: float = 35.0
) -> Tuple[float, float, float]:
    """Compute adjacent-channel circular phase lag, coherence, and speed (mm/s).

    Computes local differences directly along the 1D chain (note that
    ``waves.detect_phase_waves`` now also handles 1D chains using
    ``min(2, n_nodes - 1)`` neighbors): positive speed denotes Oz -> Fz (forward) waves.
    """
    dphi = np.angle(np.exp(1j * np.diff(phases_t_ch, axis=1)))
    dphi_med = float(np.angle(np.mean(np.exp(1j * dphi))))
    coh = float(np.abs(np.mean(np.exp(1j * dphi))))
    dphi_dt = np.angle(np.exp(1j * np.diff(phases_t_ch, axis=0))) * fs_hz
    omega_med = float(np.median(dphi_dt))
    grad = dphi_med / spacing_mm
    speed_mm_s = float(-omega_med / grad) if abs(grad) > 1e-4 else 0.0
    return dphi_med, coh, speed_mm_s


def analyze_hemisphere_wave(
    arr_ch_t: np.ndarray, fs_hz: float, spacing_mm: float = 35.0
) -> Dict[str, object]:
    """Compute 2D-FFT metrics, peak frequency, adjacent phase-gradient wave stats, and cascade."""
    fft_res = compute_2dfft_fw_bw_db(arr_ch_t, fs_hz=fs_hz)
    sos = signal.butter(3, [8.0, 12.0], btype="bandpass", fs=fs_hz, output="sos")
    filt = signal.sosfiltfilt(sos, arr_ch_t, axis=1)
    phases = np.angle(signal.hilbert(filt, axis=1)).T  # (n_t, n_ch)
    n_ch = arr_ch_t.shape[0]
    dist_mat = np.abs(np.arange(n_ch)[:, None] - np.arange(n_ch)[None, :]).astype(np.float64) * spacing_mm
    dphi_med, adj_coh, v_mm_s = _adjacent_phase_wave_stats(phases, fs_hz=fs_hz, spacing_mm=spacing_mm)
    casc = waves.information_cascade(phases, dist_mat, lags=(1, 2, 3), lam=0.4 / spacing_mm, is_phase=True)
    f_p, psd = spectral.compute_welch_psd(arr_ch_t.T, fs=fs_hz, nperseg=min(256, arr_ch_t.shape[1]), axis=0)
    peak_f = float(spectral.compute_peak_frequency(f_p, psd.mean(axis=1), band=(4.0, 20.0)))
    return {
        "fft": fft_res,
        "peak_f_hz": peak_f,
        "direction_coherence": adj_coh,
        "dphi_rad": dphi_med,
        "v_mm_s": v_mm_s,
        "cascade": np.asarray(casc, dtype=np.float64),
    }


def _sem(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    n = max(int(np.sum(np.isfinite(arr), axis=axis).min()), 1)
    return np.nanstd(arr, axis=axis) / np.sqrt(n)


def plot_empirical_attention(
    emp: Dict[str, np.ndarray],
    behav_perf: np.ndarray,
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical lateralized FW/BW alpha waves and behavioral summary (Alamia et al. 2023)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))
    fig.suptitle(
        "Alamia et al. (2023) — Empirical Lateralized Alpha Waves in Spatial Attention (n = 16)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.5,
        fontweight="bold",
    )

    lines = np.arange(1, 12)
    fw_mu = np.nanmean(emp["alpha_fw_lines"], axis=1)
    bw_mu = np.nanmean(emp["alpha_bw_lines"], axis=1)
    fw_se = _sem(emp["alpha_fw_lines"], axis=1)
    bw_se = _sem(emp["alpha_bw_lines"], axis=1)
    axes[0].errorbar(lines, fw_mu, yerr=fw_se, fmt="o-", color="#1d3557", lw=2.0, label="FW alpha (8–12 Hz)")
    axes[0].errorbar(lines, bw_mu, yerr=bw_se, fmt="s-", color="#e63946", lw=2.0, label="BW alpha (8–12 Hz)")
    axes[0].axvline(6.0, color="k", ls=":", lw=1.0, label="Midline")
    axes[0].axhline(0.0, color="k", ls="--", lw=0.8)
    axes[0].set_xlabel("Electrode line (1–5 Contra | 6 Mid | 7–11 Ipsi)")
    axes[0].set_ylabel("Centered wave power (dB)")
    axes[0].set_title("Bilateral Alpha Profile", pad=38)
    axes[0].legend(frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)
    axes[0].grid(alpha=0.3)

    x = np.array([0.0, 1.0])
    w = 0.34
    fw_bar = [float(np.nanmean(emp["contra_fw"])), float(np.nanmean(emp["ipsi_fw"]))]
    bw_bar = [float(np.nanmean(emp["contra_bw"])), float(np.nanmean(emp["ipsi_bw"]))]
    fw_e = [float(_sem(emp["contra_fw"], axis=0)), float(_sem(emp["ipsi_fw"], axis=0))]
    bw_e = [float(_sem(emp["contra_bw"], axis=0)), float(_sem(emp["ipsi_bw"], axis=0))]
    axes[1].bar(x - 0.5 * w, fw_bar, width=w, yerr=fw_e, capsize=4, color="#1d3557", label="FW (Oz→Fz)")
    axes[1].bar(x + 0.5 * w, bw_bar, width=w, yerr=bw_e, capsize=4, color="#e63946", label="BW (Fz→Oz)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Contralateral\n(attended)", "Ipsilateral\n(unattended)"])
    axes[1].axhline(0.0, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("Centered alpha wave power (dB)")
    axes[1].set_title(
        f"Centered Contrast (mirror by const.)\n"
        f"FW p={emp['fw_ttest_p']:.3f} | BW p={emp['bw_ttest_p']:.3f}"
    )
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    subj_acc = 100.0 * np.nanmean(behav_perf, axis=1) / 60.0
    axes[2].bar(np.arange(1, len(subj_acc) + 1), subj_acc, color="#457b9d", width=0.72)
    axes[2].axhline(float(np.nanmean(subj_acc)), color="#e63946", ls="--", lw=1.6, label=f"Mean={np.nanmean(subj_acc):.1f}%")
    axes[2].set_xlabel("Participant index")
    axes[2].set_ylabel("Task accuracy (% of 60 trials/blk)")
    axes[2].set_title("Behavioral Detection Accuracy")
    axes[2].set_ylim(0.0, 100.0)
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tvb_bilateral_attention(
    t_s: np.ndarray,
    lh_eeg: np.ndarray,
    rh_eeg: np.ndarray,
    lh_res: Dict[str, object],
    rh_res: Dict[str, object],
    bias_vals: np.ndarray,
    lh_sweep_lr: np.ndarray,
    rh_sweep_lr: np.ndarray,
    labels: Sequence[str] = MIDLINE_LABELS,
) -> plt.Figure:
    """Plot two-hemisphere TVB mosaic attention-gated alpha traveling waves."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
    fig.suptitle(
        "TVB Two-Hemisphere Mosaic Predictive-Coding Model — Lateralized Attention Gating",
        fontsize=12,
        fontweight="bold",
    )

    show = t_s <= t_s[0] + 0.65
    for ax, arr, res, title in [
        (axes[0, 0], lh_eeg[:, show], lh_res, f"Left Hem (Contra, Attended): LR={lh_res['fft']['alpha_lr_db']:+.2f} dB"),
        (axes[0, 1], rh_eeg[:, show], rh_res, f"Right Hem (Ipsi, Unattended): LR={rh_res['fft']['alpha_lr_db']:+.2f} dB"),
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

    axes[1, 0].plot(lh_res["fft"]["freqs"], lh_res["fft"]["lr_db"], color="#1d3557", lw=2.2, label="Left Hem (contra, FW)")
    axes[1, 0].plot(rh_res["fft"]["freqs"], rh_res["fft"]["lr_db"], color="#e63946", lw=2.2, label="Right Hem (ipsi, BW)")
    axes[1, 0].axvspan(8.0, 12.0, color="#ffb703", alpha=0.25, label="Alpha (8–12 Hz)")
    axes[1, 0].axhline(0.0, color="k", ls="--", lw=0.8)
    axes[1, 0].set_xlim(2.0, 28.0)
    axes[1, 0].set_xlabel("Temporal frequency (Hz)")
    axes[1, 0].set_ylabel("10 log10(FW / BW) (dB)")
    axes[1, 0].set_title("Simulated Bilateral EEG 2D-FFT Log-Ratio")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(bias_vals, lh_sweep_lr, "o-", color="#1d3557", lw=2.2, label="Left Hem (Oz→Fz)")
    axes[1, 1].plot(bias_vals, rh_sweep_lr, "s-", color="#e63946", lw=2.2, label="Right Hem (Oz→Fz)")
    axes[1, 1].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[1, 1].set_xlabel("Spatial attention cue bias (+ = Attend Right)")
    axes[1, 1].set_ylabel("Alpha (8–12 Hz) FW/BW (dB, + = Oz→Fz)")
    axes[1, 1].set_title("Cue-Gating Crossover (3-seed mean)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig
