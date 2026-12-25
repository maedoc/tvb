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


def get_midline_spacing_mm(default_mm: float = 33.8) -> float:
    """Compute calibrated Oz–Fz adjacent electrode arc spacing (mm) from cached chanLocs.mat."""
    p = data_utils.cache_dir("alamia2019") / "chanLocs.mat"
    if not p.exists():
        return default_mm
    try:
        arr = loadmat(p, squeeze_me=True, struct_as_record=False)["chanLocs"]
        labels = [str(c.labels) for c in arr]
        pts = []
        for lbl in MIDLINE_LABELS:
            if lbl not in labels:
                return default_mm
            c = arr[labels.index(lbl)]
            pts.append([float(c.X), float(c.Y), float(c.Z)])
        pts_a = np.asarray(pts, dtype=np.float64)
        radii = np.linalg.norm(pts_a, axis=1)
        r_med = float(np.median(radii))
        unit = pts_a / radii[:, None]
        dots = np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1.0, 1.0)
        arcs = r_med * np.arccos(dots)
        return float(np.mean(arcs))
    except Exception:
        return default_mm


def summarize_empirical_attention(ds: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Replicate ``prepareWaves.m`` + time-resolved ``DIRECTION x LATERALITY`` interaction."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fl_raw = np.asarray(ds["fwdBLeft"], dtype=np.float64)   # (14, 45, 13, 5, 16)
        fr_raw = np.asarray(ds["fwdBRight"], dtype=np.float64)
        bl_raw = np.asarray(ds["bwdBLeft"], dtype=np.float64)
        br_raw = np.asarray(ds["bwdBRight"], dtype=np.float64)

        fwd_l = np.nanmean(np.nanmedian(fl_raw, axis=2), axis=2)  # (14, 45, 16)
        fwd_r = np.nanmean(np.nanmedian(fr_raw, axis=2), axis=2)
        bwd_l = np.nanmean(np.nanmedian(bl_raw, axis=2), axis=2)
        bwd_r = np.nanmean(np.nanmedian(br_raw, axis=2), axis=2)

        # Time-resolved alpha (8-12 Hz) folded across Attend-Left & Attend-Right: (11, 13, 16)
        freqs = np.arange(1, fwd_l.shape[1] + 1, dtype=np.float64)
        alpha_mask = (freqs >= 8.0) & (freqs <= 12.0)
        fl_tb = np.nanmean(np.nanmean(fl_raw[:, alpha_mask, :, :, :], axis=1), axis=2)  # (14, 13, 16)
        fr_tb = np.nanmean(np.nanmean(fr_raw[:, alpha_mask, :, :, :], axis=1), axis=2)
        bl_tb = np.nanmean(np.nanmean(bl_raw[:, alpha_mask, :, :, :], axis=1), axis=2)
        br_tb = np.nanmean(np.nanmean(br_raw[:, alpha_mask, :, :, :], axis=1), axis=2)
        fwd_tb = 0.5 * (fr_tb[:11] + fl_tb[10::-1])
        bwd_tb = 0.5 * (br_tb[:11] + bl_tb[10::-1])
        dfw_tb = np.nanmean(fwd_tb[:5], axis=0) - np.nanmean(fwd_tb[6:11], axis=0)  # (13, 16)
        dbw_tb = np.nanmean(bwd_tb[:5], axis=0) - np.nanmean(bwd_tb[6:11], axis=0)  # (13, 16)
        inter_tb = dfw_tb - dbw_tb  # DIRECTION x LATERALITY per time bin

        # Active post-stimulus window (bins 0-8) vs full epoch (bins 0-12)
        inter_act_subj = np.nanmean(inter_tb[:9], axis=0)
        inter_all_subj = np.nanmean(inter_tb, axis=0)
        t_act, p_act = stats.ttest_1samp(inter_act_subj, 0.0, nan_policy="omit")
        t_all, p_all = stats.ttest_1samp(inter_all_subj, 0.0, nan_policy="omit")
        t_bin5_bw, p_bin5_bw = stats.ttest_1samp(dbw_tb[5], 0.0, nan_policy="omit")

    # Align so lines 0..4 = contralateral hemisphere, 5 = midline, 6..10 = ipsilateral hemisphere
    fwd = 0.5 * (fwd_r[:11] + fwd_l[10::-1])
    bwd = 0.5 * (bwd_r[:11] + bwd_l[10::-1])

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
        "dfw_tb": dfw_tb,
        "dbw_tb": dbw_tb,
        "inter_tb": inter_tb,
        "inter_act_mean": float(np.nanmean(inter_act_subj)),
        "inter_act_t": float(t_act),
        "inter_act_p": float(p_act),
        "inter_all_mean": float(np.nanmean(inter_all_subj)),
        "inter_all_t": float(t_all),
        "inter_all_p": float(p_all),
        "bin5_bw_t": float(t_bin5_bw),
        "bin5_bw_p": float(p_bin5_bw),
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
    win_s: float = 0.5,
    alpha_band: Tuple[float, float] = (8.0, 12.0),
    n_shuffles: int = 0,
    shuffle_seed: int = 0,
) -> Dict[str, float | np.ndarray]:
    """Compute windowed 2D-FFT FW/BW power log-ratio (dB) with optional shuffled null.

    Defaults to the paper Methods' ``win_s = 0.5 s`` (50% / 250-ms overlap).
    When ``n_shuffles > 0``, computes electrode-permuted null spectra
    ``FW_ss / BW_ss`` over the same sliding windows and returns baseline-normalized
    ``fw_db = 10*log10(FW / FW_ss)``, ``bw_db = 10*log10(BW / BW_ss)``, and
    ``lr_db = fw_db - bw_db``. When ``n_shuffles == 0``, falls back to raw
    ``10*log10(FW / BW)``.
    """
    x = np.asarray(arr_ch_t, dtype=np.float64)
    n_ch, n_t = x.shape
    win_n = min(int(round(win_s * fs_hz)), n_t)
    step = max(1, win_n // 2)
    win = np.hanning(win_n)[None, :]
    f_all = np.fft.fftshift(np.fft.fftfreq(win_n, d=1.0 / fs_hz))
    kf = np.fft.fftshift(np.fft.fftfreq(n_ch, d=1.0))
    f_pos = f_all > 0.0
    freqs = f_all[f_pos]
    fw_idx = kf < 0.0
    bw_idx = kf > 0.0

    def _avg_fw_bw(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fw_l, bw_l = [], []
        for start in range(0, n_t - win_n + 1, step):
            seg = mat[:, start : start + win_n]
            seg = seg - seg.mean(axis=1, keepdims=True)
            pwr = np.abs(np.fft.fftshift(np.fft.fft2(seg * win))) ** 2
            fw_l.append(pwr[np.ix_(fw_idx, f_pos)].max(axis=0))
            bw_l.append(pwr[np.ix_(bw_idx, f_pos)].max(axis=0))
        return np.mean(fw_l, axis=0), np.mean(bw_l, axis=0)

    p_fw, p_bw = _avg_fw_bw(x)
    band = (freqs >= alpha_band[0]) & (freqs <= alpha_band[1])
    if n_shuffles > 0:
        rng = np.random.default_rng(shuffle_seed)
        fw_ss_l, bw_ss_l = [], []
        for _ in range(n_shuffles):
            perm = rng.permutation(n_ch)
            f_s, b_s = _avg_fw_bw(x[perm])
            fw_ss_l.append(f_s)
            bw_ss_l.append(b_s)
        p_fw_ss = np.mean(fw_ss_l, axis=0)
        p_bw_ss = np.mean(bw_ss_l, axis=0)
        fw_db = 10.0 * np.log10(np.maximum(p_fw, 1e-18) / np.maximum(p_fw_ss, 1e-18))
        bw_db = 10.0 * np.log10(np.maximum(p_bw, 1e-18) / np.maximum(p_bw_ss, 1e-18))
        lr_db = fw_db - bw_db
        alpha_fw = float(fw_db[band].mean()) if np.any(band) else np.nan
        alpha_bw = float(bw_db[band].mean()) if np.any(band) else np.nan
    else:
        fw_db = 10.0 * np.log10(np.maximum(p_fw, 1e-18))
        bw_db = 10.0 * np.log10(np.maximum(p_bw, 1e-18))
        lr_db = fw_db - bw_db
        p_fw_ss = np.ones_like(p_fw)
        p_bw_ss = np.ones_like(p_bw)
        alpha_fw = float(10.0 * np.log10(np.maximum(p_fw[band].mean(), 1e-18))) if np.any(band) else np.nan
        alpha_bw = float(10.0 * np.log10(np.maximum(p_bw[band].mean(), 1e-18))) if np.any(band) else np.nan
    return {
        "freqs": freqs,
        "p_fw": p_fw,
        "p_bw": p_bw,
        "p_fw_ss": p_fw_ss,
        "p_bw_ss": p_bw_ss,
        "fw_db": fw_db,
        "bw_db": bw_db,
        "lr_db": lr_db,
        "alpha_fw_db": alpha_fw,
        "alpha_bw_db": alpha_bw,
        "alpha_lr_db": float(lr_db[band].mean()) if np.any(band) else np.nan,
        "n_shuffles": int(n_shuffles),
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
    arr_ch_t: np.ndarray,
    fs_hz: float,
    spacing_mm: float | None = None,
    n_shuffles: int = 20,
    shuffle_seed: int = 0,
    cascade_lags: Tuple[int, ...] = (4, 8, 16),
) -> Dict[str, object]:
    """Compute 2D-FFT metrics (with shuffled null), peak freq, wave stats, and 20–80 ms cascade."""
    if spacing_mm is None:
        spacing_mm = get_midline_spacing_mm()
    fft_res = compute_2dfft_fw_bw_db(
        arr_ch_t, fs_hz=fs_hz, win_s=0.5, n_shuffles=n_shuffles, shuffle_seed=shuffle_seed
    )
    sos = signal.butter(3, [8.0, 12.0], btype="bandpass", fs=fs_hz, output="sos")
    filt = signal.sosfiltfilt(sos, arr_ch_t, axis=1)
    phases = np.angle(signal.hilbert(filt, axis=1)).T  # (n_t, n_ch)
    n_ch = arr_ch_t.shape[0]
    dist_mat = np.abs(np.arange(n_ch)[:, None] - np.arange(n_ch)[None, :]).astype(np.float64) * spacing_mm
    dphi_med, adj_coh, v_mm_s = _adjacent_phase_wave_stats(phases, fs_hz=fs_hz, spacing_mm=spacing_mm)
    # Meaningful alpha phase-propagation lags (default 4, 8, 16 samples = 20, 40, 80 ms at 200 Hz)
    casc = waves.information_cascade(phases, dist_mat, lags=cascade_lags, lam=0.4 / spacing_mm, is_phase=True)
    f_p, psd = spectral.compute_welch_psd(arr_ch_t.T, fs=fs_hz, nperseg=min(256, arr_ch_t.shape[1]), axis=0)
    peak_f = float(spectral.compute_peak_frequency(f_p, psd.mean(axis=1), band=(4.0, 20.0)))
    return {
        "fft": fft_res,
        "peak_f_hz": peak_f,
        "direction_coherence": adj_coh,
        "dphi_rad": dphi_med,
        "v_mm_s": v_mm_s,
        "spacing_mm": float(spacing_mm),
        "cascade": np.asarray(casc, dtype=np.float64),
        "cascade_lags": np.asarray(cascade_lags, dtype=np.int64),
        "cascade_lags_ms": np.asarray(cascade_lags, dtype=np.float64) * (1000.0 / fs_hz),
    }


def _sem(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    n = max(int(np.sum(np.isfinite(arr), axis=axis).min()), 1)
    return np.nanstd(arr, axis=axis) / np.sqrt(n)


def plot_empirical_attention(
    emp: Dict[str, np.ndarray],
    behav_perf: np.ndarray,
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical lateralized FW/BW alpha waves, time-resolved interaction, and behavior."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.suptitle(
        "Alamia et al. (2023) — Empirical Lateralized Alpha Waves in Spatial Attention (n = 16)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.8,
        fontweight="bold",
    )

    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    lines = np.arange(1, 12)
    fw_mu = np.nanmean(emp["alpha_fw_lines"], axis=1)
    bw_mu = np.nanmean(emp["alpha_bw_lines"], axis=1)
    fw_se = _sem(emp["alpha_fw_lines"], axis=1)
    bw_se = _sem(emp["alpha_bw_lines"], axis=1)
    ax0.errorbar(lines, fw_mu, yerr=fw_se, fmt="o-", color="#1d3557", lw=2.0, label="FW alpha (8–12 Hz)")
    ax0.errorbar(lines, bw_mu, yerr=bw_se, fmt="s-", color="#e63946", lw=2.0, label="BW alpha (8–12 Hz)")
    ax0.axvline(6.0, color="k", ls=":", lw=1.0, label="Midline")
    ax0.axhline(0.0, color="k", ls="--", lw=0.8)
    ax0.set_xlabel("Electrode line (1–5 Contra | 6 Mid | 7–11 Ipsi)")
    ax0.set_ylabel("Centered wave power (dB)")
    ax0.set_title("A. Bilateral Alpha Profile (all 13 bins)")
    ax0.set_ylim(-0.017, 0.020)
    ax0.legend(frameon=False, fontsize=7.8, loc="upper right", ncol=2)
    ax0.grid(alpha=0.3)

    bins = np.arange(emp["inter_tb"].shape[0])
    inter_mu = np.nanmean(emp["inter_tb"], axis=1)
    inter_se = _sem(emp["inter_tb"], axis=1)
    dfw_mu = np.nanmean(emp["dfw_tb"], axis=1)
    dbw_mu = np.nanmean(emp["dbw_tb"], axis=1)
    ax1.axvspan(-0.4, 8.4, color="#fde68a", alpha=0.32, label=f"Active bins 0–8 (p={emp['inter_act_p']:.4f})")
    ax1.errorbar(bins, inter_mu, yerr=inter_se, fmt="o-", color="#111827", lw=2.1, capsize=3, label="DIRECTION×LAT (ΔFW−ΔBW)")
    ax1.plot(bins, dfw_mu, "--", color="#1d3557", lw=1.3, alpha=0.85, label="ΔFW (Contra−Ipsi)")
    ax1.plot(bins, dbw_mu, "--", color="#e63946", lw=1.3, alpha=0.85, label="ΔBW (Contra−Ipsi)")
    ax1.axhline(0.0, color="k", ls=":", lw=0.9)
    ax1.set_xticks(bins)
    ax1.set_xlabel("Post-stimulus time bin index (0–12)")
    ax1.set_ylabel("Contra − Ipsi wave power (dB)")
    ax1.set_ylim(-0.068, 0.125)
    ax1.set_title(
        f"B. Time-Resolved Interaction (Fig. 2)\n"
        f"bins 0–8: {emp['inter_act_mean']:+.4f} dB (t={emp['inter_act_t']:+.2f}, p={emp['inter_act_p']:.4f}) | "
        f"all 13: p={emp['inter_all_p']:.3f}"
    )
    ax1.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    ax1.grid(alpha=0.3)

    x = np.array([0.0, 1.0])
    w = 0.34
    fw_bar = [float(np.nanmean(emp["contra_fw"])), float(np.nanmean(emp["ipsi_fw"]))]
    bw_bar = [float(np.nanmean(emp["contra_bw"])), float(np.nanmean(emp["ipsi_bw"]))]
    fw_e = [float(_sem(emp["contra_fw"], axis=0)), float(_sem(emp["ipsi_fw"], axis=0))]
    bw_e = [float(_sem(emp["contra_bw"], axis=0)), float(_sem(emp["ipsi_bw"], axis=0))]
    ax2.bar(x - 0.5 * w, fw_bar, width=w, yerr=fw_e, capsize=4, color="#1d3557", label="FW (Oz→Fz)")
    ax2.bar(x + 0.5 * w, bw_bar, width=w, yerr=bw_e, capsize=4, color="#e63946", label="BW (Fz→Oz)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Contralateral\n(attended)", "Ipsilateral\n(unattended)"])
    ax2.axhline(0.0, color="k", ls="--", lw=0.8)
    ax2.set_ylabel("Centered alpha wave power (dB)")
    ax2.set_title(
        f"C. Pooled Full-Epoch Contrast (attenuated by late bins 9–12)\n"
        f"FW p={emp['fw_ttest_p']:.3f} | BW p={emp['bw_ttest_p']:.3f}"
    )
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    subj_acc = 100.0 * np.nanmean(behav_perf, axis=1) / 60.0
    ax3.bar(np.arange(1, len(subj_acc) + 1), subj_acc, color="#457b9d", width=0.72)
    ax3.axhline(float(np.nanmean(subj_acc)), color="#e63946", ls="--", lw=1.6, label=f"Mean={np.nanmean(subj_acc):.1f}%")
    ax3.set_xlabel("Participant index")
    ax3.set_ylabel("Task accuracy (% of 60 trials/blk)")
    ax3.set_title("D. Behavioral Detection Accuracy")
    ax3.set_ylim(0.0, 100.0)
    ax3.legend(frameon=False, fontsize=8.5)
    ax3.grid(axis="y", alpha=0.3)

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
    axes[1, 0].set_ylabel(r"$10\log_{10}(\mathrm{FW}/\mathrm{FW}_{ss}) - 10\log_{10}(\mathrm{BW}/\mathrm{BW}_{ss})$ (dB)")
    axes[1, 0].set_title("Simulated EEG 2D-FFT Log-Ratio (Shuffled-Null Norm.)")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(bias_vals, lh_sweep_lr, "o-", color="#1d3557", lw=2.2, label="Left Hem (Oz→Fz)")
    axes[1, 1].plot(bias_vals, rh_sweep_lr, "s-", color="#e63946", lw=2.2, label="Right Hem (Oz→Fz)")
    axes[1, 1].axhline(0.0, color="k", ls=":", lw=1.0)
    axes[1, 1].set_xlabel("Spatial attention cue bias (+ = Attend Right)")
    axes[1, 1].set_ylabel("Alpha (8–12 Hz) FW/BW (dB, + = Oz→Fz)")
    axes[1, 1].set_title("Cue-Gating Crossover (8-seed mean, shuffled null)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig
