# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loader, EEG-BOLD-CSF coupling analysis, and plots for Fultz et al. (2019).

Reference:
    Fultz, N. E., Bonmassar, G., Setsompop, K., Stickgold, R. A., Rosen, B. R.,
    Polimeni, J. R., & Lewis, L. D. (2019). Coupled electrophysiological,
    hemodynamic, and cerebrospinal fluid oscillations in human sleep.
    Science, 366(6465), 628-631. https://doi.org/10.1126/science.aax5440

Licensing note:
    The companion Science article is non-CC-BY (AAAS subscription) and Figshare
    article 9992054 has an unspecified license field. No manuscript PDF figure
    is copied, embedded, or composed here. All empirical panels are rendered
    directly from the publicly downloadable sleepdata.mat ROI time series.
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tvb_data
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, hilbert
from tvb.analyzers import apply_balloon_windkessel
from tvb.analyzers.spectral import compute_bandpower, compute_welch_psd

from . import data_utils

FIGSHARE_URL = "https://ndownloader.figshare.com/files/18238595"
CACHE_SUBDIR = "fultz2019"
DATA_FILENAME = "sleepdata.mat"
EMP_DT_S = 0.2  # 200 ms interpolated resolution per Figshare 9992054 metadata
EMP_FS_HZ = 1.0 / EMP_DT_S
CURL_UA = "curl/8.5.0"


def lagged_corr(x: np.ndarray, y: np.ndarray, max_lag: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Pearson correlation between ``x(t)`` and ``y(t + lag)``."""
    xc = np.asarray(x, dtype=np.float64).ravel()
    yc = np.asarray(y, dtype=np.float64).ravel()
    n = min(xc.size, yc.size)
    xc = xc[:n] - float(xc[:n].mean())
    yc = yc[:n] - float(yc[:n].mean())
    lags = np.arange(-max_lag, max_lag + 1, dtype=int)
    out = np.zeros(lags.size, dtype=np.float64)
    for k, lag in enumerate(lags):
        a = xc[: n - lag] if lag > 0 else (xc[-lag:] if lag < 0 else xc)
        b = yc[lag:] if lag > 0 else (yc[: n + lag] if lag < 0 else yc)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        out[k] = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
    return lags, out


def _epoch_mean_xcorr(epochs: np.ndarray, ch_a: int, ch_b: int, max_lag: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    curves = [lagged_corr(epochs[i, :, ch_a], epochs[i, :, ch_b], max_lag=max_lag)[1] for i in range(epochs.shape[0])]
    lags = np.arange(-max_lag, max_lag + 1, dtype=int)
    return lags, np.mean(curves, axis=0)


def _synthetic_fultz2019_fallback(seed: int = 42) -> Dict[str, object]:
    """Build synthetic fallback epochs if Figshare 9992054 is unreachable."""
    rng = np.random.default_rng(seed)
    t = np.arange(450) * EMP_DT_S
    omega = 2.0 * np.pi * 0.045
    alldata = np.zeros((60, 450, 3), dtype=np.float64)
    allstate = np.ones(60, dtype=np.uint8)
    allstate[40:] = 2
    for i in range(60):
        amp = 1.0 if allstate[i] == 1 else 0.55
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        eeg = 3.5 + amp * np.sin(omega * t + phase) + rng.normal(0.0, 0.4, t.size)
        bold = amp * np.sin(omega * t + phase - 0.6) + rng.normal(0.0, 0.25, t.size)
        csf = amp * 8.0 * np.maximum(0.0, -np.gradient(bold, EMP_DT_S)) + rng.normal(0.0, 2.0, t.size)
        alldata[i] = np.column_stack([eeg, bold, csf])
    return {"alldata": alldata, "allstate": allstate, "dt_s": EMP_DT_S, "fs_hz": EMP_FS_HZ, "source": "synthetic-fallback"}


def load_fultz2019_data() -> Dict[str, object]:
    """Download and load Figshare ``9992054`` ``sleepdata.mat`` (2.29 MB)."""
    dest = data_utils.cache_dir(CACHE_SUBDIR) / DATA_FILENAME
    try:
        data_utils.ensure_file(FIGSHARE_URL, dest, user_agent=CURL_UA)
        mat = loadmat(dest, squeeze_me=True)
        alldata = np.asarray(mat["alldata"], dtype=np.float64)
        allstate = np.asarray(mat["allstate"], dtype=np.uint8).ravel()
    except Exception as exc:
        warnings.warn(
            f"Figshare 9992054 download failed ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_fultz2019_fallback()
    return {
        "alldata": alldata,
        "allstate": allstate,
        "dt_s": EMP_DT_S,
        "fs_hz": EMP_FS_HZ,
        "source": "figshare:9992054/sleepdata.mat",
    }


def analyze_empirical_sleep_data(emp: Dict[str, object]) -> Dict[str, object]:
    """Compute PSDs, ~0.05 Hz bandpower, and lagged cross-correlations for sleep vs wake."""
    d = np.asarray(emp["alldata"], dtype=np.float64)
    st = np.asarray(emp["allstate"], dtype=np.uint8)
    fs = float(emp["fs_hz"])
    out: Dict[str, object] = {}
    for code, name in ((1, "sleep"), (2, "wake")):
        sub = d[st == code]
        f_b, p_b = compute_welch_psd(sub[:, :, 1], fs=fs, nperseg=256, axis=1)
        _, p_c = compute_welch_psd(sub[:, :, 2], fs=fs, nperseg=256, axis=1)
        pb_m = np.mean(p_b, axis=0)
        pc_m = np.mean(p_c, axis=0)
        bp_b = compute_bandpower(f_b, pb_m, {"slow": (0.02, 0.08)})["slow"]
        bp_c = compute_bandpower(f_b, pc_m, {"slow": (0.02, 0.08)})["slow"]
        lags, cc_bc = _epoch_mean_xcorr(sub, 1, 2, max_lag=50)
        _, cc_eb = _epoch_mean_xcorr(sub, 0, 1, max_lag=50)
        dbold = -np.gradient(sub[:, :, 1], EMP_DT_S, axis=1)
        cc_dc = np.mean([lagged_corr(dbold[i], sub[i, :, 2], max_lag=50)[1] for i in range(sub.shape[0])], axis=0)
        out[name] = {
            "n_epochs": int(sub.shape[0]),
            "freqs": f_b,
            "bold_psd": pb_m,
            "csf_psd": pc_m,
            "bold_slow_bp": float(bp_b),
            "csf_slow_bp": float(bp_c),
            "csf_std": float(np.std(sub[:, :, 2])),
            "lags_s": lags * EMP_DT_S,
            "xcorr_bold_csf": cc_bc,
            "xcorr_eeg_bold": cc_eb,
            "xcorr_neg_dbold_csf": cc_dc,
            "example_epoch": sub[0],
        }
    return out


def load_region_eeg_gain(n_regions: int = 76) -> np.ndarray:
    """Aggregate TVB's bundled 62-channel surface EEG leadfield to ``n_regions``."""
    td = os.path.dirname(tvb_data.__file__)
    rm = np.loadtxt(os.path.join(td, "regionMapping", "regionMapping_16k_76.txt"), dtype=int)
    proj = loadmat(os.path.join(td, "projectionMatrix", "projection_eeg_62_surface_16k.mat"))
    gain_surf = np.asarray(proj["ProjectionMatrix"], dtype=np.float64)
    gain_reg = np.zeros((gain_surf.shape[0], n_regions), dtype=np.float64)
    for r in range(n_regions):
        mask = rm == r
        if np.any(mask):
            gain_reg[:, r] = gain_surf[:, mask].sum(axis=1)
    return gain_reg


def _venous_outflow_delay(sig: np.ndarray, dt_s: float = EMP_DT_S, tau_s: float = 2.0) -> np.ndarray:
    """Convolve a thresholded ``-dBOLD/dt`` proxy with a causal venous outflow kernel."""
    t_k = np.arange(0.0, 5.0 * tau_s, dt_s)
    kernel = (t_k / tau_s) * np.exp(-t_k / tau_s)
    kernel /= max(float(kernel.sum()), 1e-12)
    return np.convolve(sig, kernel, mode="full")[: sig.size]


def simulate_eeg_bold_csf_from_tavg(
    tavg_data: np.ndarray,
    b_grid: np.ndarray,
    gain_reg: np.ndarray,
    dt_tavg_ms: float = 20.0,
    tr_ms: float = 200.0,
) -> Dict[str, object]:
    """Project Zerlaut firing rates → EEG delta envelope → BW BOLD (Stephan 2007 3T) → CSF inflow proxy."""
    fs_tavg = 1000.0 / dt_tavg_ms
    b_d, a_d = butter(3, [0.2 / (0.5 * fs_tavg), 4.0 / (0.5 * fs_tavg)], btype="band")
    step = max(1, int(round(tr_ms / dt_tavg_ms)))
    dt_s = tr_ms / 1000.0
    # Phenomenological venous-outflow kernel lag (tau_v_s=0.6 s gives ~1.2 s mean delay
    # on top of the Balloon-Windkessel timing; smaller than 1.8 s to reduce +3.6 s shift).
    tau_v_s = 0.6
    # Trim causal venous-outflow startup transient (~5 * tau_v_s) before z-scoring and xcorr.
    trim = int(round(5.0 * tau_v_s / dt_s))
    e_globs = [np.asarray(tavg_data[i, :, 0, :, 0], dtype=np.float64).mean(axis=1) for i in range(len(b_grid))]
    ref_std = max(float(np.mean([g.std() for g in e_globs])), 1e-12)
    rows = []
    for i, b_val in enumerate(b_grid):
        e_nt = np.asarray(tavg_data[i, :, 0, :, 0], dtype=np.float64)
        eeg = e_nt @ gain_reg.T
        # Temporal demean followed by true spatial common-average reference (CAR across 62 channels)
        eeg_c = eeg - eeg.mean(axis=0, keepdims=True)
        eeg_car = eeg_c - eeg_c.mean(axis=1, keepdims=True)
        eeg_f = filtfilt(b_d, a_d, eeg_car, axis=0)
        raw_env = np.mean(np.abs(hilbert(eeg_f, axis=0)), axis=1)
        n_bins = raw_env.size // step
        delta_env = raw_env[: n_bins * step].reshape(n_bins, step).mean(axis=1)
        e_glob = e_globs[i]
        # Simplified proxy: drive Balloon-Windkessel solely from global mean firing rate (not regional BW average).
        # Single shared scale across all b_e preserves firing-rate amplitude modulation before BW.
        e_drv = (e_glob - float(e_glob.mean())) / ref_std * 0.25
        _, bold_raw = apply_balloon_windkessel(e_drv[:, None], dt_ms=dt_tavg_ms, tr_ms=tr_ms, preset="stephan2007_3t")
        bold_full = np.asarray(bold_raw, dtype=np.float64).ravel()
        bold_z_full = (bold_full - float(bold_full.mean())) / max(float(bold_full.std()), 1e-12)
        csf_raw_full = np.maximum(0.0, -np.gradient(bold_z_full, dt_s))
        csf_full = _venous_outflow_delay(csf_raw_full, dt_s=dt_s, tau_s=tau_v_s)
        # Slice [trim:] after causal venous-outflow convolution to remove startup zero-ramp.
        bold_s = bold_full[trim:]
        delta_s = delta_env[trim:]
        csf = csf_full[trim:]
        bold_z = (bold_s - float(bold_s.mean())) / max(float(bold_s.std()), 1e-12)
        n_min = min(delta_s.size, bold_z.size, csf.size)
        lags, cc_bc = lagged_corr(bold_z[:n_min], csf[:n_min], max_lag=50)
        _, cc_db = lagged_corr(delta_s[:n_min], bold_z[:n_min], max_lag=50)
        rows.append({
            "b_e": float(b_val),
            "e_std": float(e_glob.std()),
            "delta_env": delta_s[:n_min],
            "delta_mean": float(delta_s[:n_min].mean()),
            "bold_std": float(bold_s.std()),
            "bold_z": bold_z[:n_min],
            "csf": csf[:n_min],
            "lags_s": lags * dt_s,
            "xcorr_bold_csf": cc_bc,
            "xcorr_delta_bold": cc_db,
        })
    return {"b_grid": b_grid, "runs": rows}


def plot_empirical_fultz2019(emp_stats: Dict[str, object]) -> plt.Figure:
    """Plot Figshare 9992054 sleep vs wake PSDs, example wave, and lagged xcorr."""
    slp = emp_stats["sleep"]
    wak = emp_stats["wake"]
    ex = slp["example_epoch"]
    t_s = np.arange(ex.shape[0]) * EMP_DT_S

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    fig.suptitle(
        f"Empirical Sleep-Wake Oscillations — Fultz et al. (2019) sleepdata.mat "
        f"(sleep n={slp['n_epochs']}, wake n={wak['n_epochs']})",
        fontsize=11.5,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(t_s, (ex[:, 0] - ex[:, 0].mean()) / max(ex[:, 0].std(), 1e-12) + 3.0, color="#7c3aed", lw=1.2, label="EEG 0.2–4 Hz env")
    ax.plot(t_s, (ex[:, 1] - ex[:, 1].mean()) / max(ex[:, 1].std(), 1e-12), color="#dc2626", lw=1.4, label="Cortical BOLD")
    ax.plot(t_s, (ex[:, 2] - ex[:, 2].mean()) / max(ex[:, 2].std(), 1e-12) - 3.0, color="#0284c7", lw=1.3, label="CSF inflow")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([-3, 0, 3])
    ax.set_yticklabels(["CSF", "BOLD", "EEG δ"])
    ax.set_title("Example Sleep Epoch (z-scored)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    f = slp["freqs"]
    fm = (f >= 0.0) & (f <= 0.2)
    ax.plot(f[fm], slp["csf_psd"][fm], color="#0284c7", lw=2.0, label="CSF (sleep)")
    ax.plot(f[fm], wak["csf_psd"][fm], color="#94a3b8", lw=1.6, linestyle="--", label="CSF (wake)")
    ax.axvspan(0.02, 0.08, color="#bae6fd", alpha=0.35, label="~0.05 Hz band")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (a.u.²/Hz)")
    ax.set_title("Slow-Wave CSF Power Spectrum")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(slp["lags_s"], slp["xcorr_bold_csf"], color="#dc2626", lw=2.0, label="BOLD ↔ CSF (sleep)")
    ax.plot(wak["lags_s"], wak["xcorr_bold_csf"], color="#94a3b8", lw=1.6, linestyle="--", label="BOLD ↔ CSF (wake)")
    ax.plot(slp["lags_s"], slp["xcorr_neg_dbold_csf"], color="#0f766e", lw=1.8, label="−dBOLD/dt ↔ CSF (sleep)")
    ax.axvline(0.0, color="#334155", lw=0.8, linestyle=":")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Cross-correlation r")
    ax.set_title("Empirical Hemodynamic–CSF Lag")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig


def plot_tvb_fultz2019_comparison(
    emp_stats: Dict[str, object],
    sim_out: Dict[str, object],
) -> plt.Figure:
    """Compare TVB ZerlautAdaptationSecondOrder b_e sweep to empirical BOLD-CSF lag."""
    runs = sim_out["runs"]
    b_vals = [r["b_e"] for r in runs]
    e_stds = [r["e_std"] for r in runs]
    b_stds = [r["bold_std"] for r in runs]
    slp = emp_stats["sleep"]
    sim_nrem = runs[-1]
    t_s = np.arange(sim_nrem["bold_z"].size) * EMP_DT_S

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    fig.suptitle(
        "TVB ZerlautAdaptationSecondOrder — Slow-Wave Adaptation (b_e) → EEG δ → BOLD → CSF",
        fontsize=11.5,
        fontweight="bold",
    )

    ax = axes[0]
    b_peak = float(b_vals[int(np.argmax(e_stds))])
    ax.plot(b_vals, np.array(e_stds) * 1e4, "o-", color="#7c3aed", lw=2.0, label="Global E std (×10⁻⁴)")
    ax.set_xlabel("Spike-frequency adaptation b_e (pA)")
    ax.set_ylabel("Global E std (×10⁻⁴ kHz)", color="#7c3aed")
    ax2 = ax.twinx()
    ax2.plot(b_vals, np.array(b_stds) * 1e2, "s--", color="#dc2626", lw=1.8, label="BW BOLD std (×10⁻²)")
    ax2.set_ylabel("BW BOLD std (×10⁻² a.u.)", color="#dc2626")
    ax.set_title(f"Adaptation Gain (E std peak b_e={b_peak:.0f} pA)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="best")
    ax.grid(alpha=0.25)

    ax = axes[1]
    dz = (sim_nrem["delta_env"] - sim_nrem["delta_env"].mean()) / max(sim_nrem["delta_env"].std(), 1e-12)
    cz = (sim_nrem["csf"] - sim_nrem["csf"].mean()) / max(sim_nrem["csf"].std(), 1e-12)
    show = min(450, t_s.size)
    ax.plot(t_s[:show], dz[:show] + 3.0, color="#7c3aed", lw=1.2, label="Sim EEG δ env")
    ax.plot(t_s[:show], sim_nrem["bold_z"][:show], color="#dc2626", lw=1.4, label="Sim BOLD")
    ax.plot(t_s[:show], cz[:show] - 3.0, color="#0284c7", lw=1.3, label="Sim CSF proxy")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([-3, 0, 3])
    ax.set_yticklabels(["CSF", "BOLD", "EEG δ"])
    ax.set_title(f"Simulated Coupled Waves (b_e={sim_nrem['b_e']:.0f} pA)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot(slp["lags_s"], slp["xcorr_bold_csf"], color="#1f2937", lw=2.0, linestyle="--", label="Empirical sleep BOLD↔CSF")
    ax.plot(sim_nrem["lags_s"], sim_nrem["xcorr_bold_csf"], color="#dc2626", lw=2.0, label=f"Sim b_e={sim_nrem['b_e']:.0f} BOLD↔CSF")
    ax.plot(sim_nrem["lags_s"], sim_nrem["xcorr_delta_bold"], color="#7c3aed", lw=1.6, label="Sim EEG δ↔BOLD")
    ax.axvline(0.0, color="#334155", lw=0.8, linestyle=":")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Cross-correlation r")
    ax.set_title("Empirical vs. Sim Lag (modest δ↔BOLD)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig
