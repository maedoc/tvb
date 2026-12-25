# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Cabral et al. (2022), Commun. Phys. 5:184.

Data source: https://github.com/fcast7/Hopf_Delay_Toolbox (archived ZIP ~4.9 MB).
Paper license: CC-BY 4.0 (repository declares no SPDX license; credited verbatim).
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, hilbert, sosfiltfilt, spectrogram
from tvb.analyzers import (
    metric_kuramoto_index,
    metric_proxy_metastability,
    phase_synchrony,
    spectral,
)
from tvb.datatypes.time_series import TimeSeries

from .data_utils import cache_dir, ensure_file

TOOLBOX_ZIP_URL = (
    "https://github.com/fcast7/Hopf_Delay_Toolbox/archive/refs/heads/main.zip"
)
_ZIP_PREFIX = "Hopf_Delay_Toolbox-main/Data"

# Axes matching network_parameter_space.m: expK = -1:0.1:1.7 (28), MD = 0:1:20 (21)
REF_EXP_K = np.round(np.arange(-1.0, 1.75, 0.1), 2)
REF_MD_MS = np.arange(0.0, 21.0, 1.0)
MEG_FREQS_HZ = np.linspace(0.0, 150.0, 301)


def _synthetic_cabral_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n = 90
    coords = rng.uniform(-65.0, 65.0, size=(n, 3))
    dist_mm = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    sc = np.exp(-dist_mm / 35.0) * (0.4 + rng.random((n, n)))
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    off = ~np.eye(n, dtype=bool)
    sc_norm = sc / float(np.mean(sc[off]))
    f = MEG_FREQS_HZ
    emp_psd = np.exp(-0.5 * ((f - 10.2) / 2.3) ** 2) + 0.35 * np.exp(-0.5 * ((f - 20.5) / 4.5) ** 2) + 0.08 / (1.0 + (f / 15.0) ** 2)
    emp_psd /= emp_psd.sum()
    emp_subj = np.clip(emp_psd[None, :] * (1.0 + 0.15 * rng.standard_normal((89, f.size))), 1e-8, None)
    emp_subj /= emp_subj.sum(axis=1, keepdims=True)
    return {
        "sc": sc_norm,
        "dist_mm": dist_mm,
        "mean_len_mm": float(np.mean(dist_mm[sc_norm > 0.0])),
        "labels": np.array([f"ROI_{i:02d}" for i in range(n)]),
        "coords": coords,
        "meg_freqs_hz": f,
        "meg_mean_psd": emp_psd,
        "meg_subj_psd": emp_subj,
        "ref_sync": np.zeros((len(REF_EXP_K), len(REF_MD_MS))),
        "ref_meta": np.zeros((len(REF_EXP_K), len(REF_MD_MS))),
        "ref_peak_global": np.full((len(REF_EXP_K), len(REF_MD_MS)), 40.0),
        "ref_peak_mean": np.full((len(REF_EXP_K), len(REF_MD_MS)), 40.0),
        "source": "synthetic",
    }


def _read_mat_from_zip(zf: zipfile.ZipFile, rel: str) -> dict:
    return loadmat(io.BytesIO(zf.read(f"{_ZIP_PREFIX}/{rel}")), squeeze_me=True)


def load_cabral2022_dataset(synthetic: bool = False) -> Dict[str, object]:
    """Download/cache ``Hopf_Delay_Toolbox`` and return SC, distances, MEG PSD, and ref maps."""
    if synthetic:
        return _synthetic_cabral_dataset()
    try:
        zip_path = cache_dir("cabral2022") / "Hopf_Delay_Toolbox-main.zip"
        ensure_file(TOOLBOX_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            sc_m = _read_mat_from_zip(zf, "Structural Connectivity/SC_90aal_32HCP.mat")
            lbl_m = _read_mat_from_zip(zf, "Structural Connectivity/AAL_labels.mat")
            mean_m = _read_mat_from_zip(zf, "Mean_PSD_Planar_89.mat")
            subj_m = _read_mat_from_zip(zf, "MEG_MeanPSD_Planar_89.mat")
            ref_m = _read_mat_from_zip(zf, "Model_Spectral_Features.mat")
            cog_txt = zf.read(f"{_ZIP_PREFIX}/Structural Connectivity/aal_cog.txt").decode("utf-8")
        sc_raw = np.asarray(sc_m["mat"], dtype=np.float64).copy()
        np.fill_diagonal(sc_raw, 0.0)
        off = ~np.eye(sc_raw.shape[0], dtype=bool)
        sc_norm = sc_raw / float(np.mean(sc_raw[off]))
        dist_mm = np.asarray(sc_m["mat_D"], dtype=np.float64).copy()
        np.fill_diagonal(dist_mm, 0.0)
        coords = np.loadtxt(io.StringIO(cog_txt), dtype=np.float64)
        mean_psd = np.asarray(mean_m["Mean_PSD_Planar_89"], dtype=np.float64).ravel()
        subj_psd = np.asarray(subj_m["MEG_MeanPSD_Planar_89"], dtype=np.float64)
        return {
            "sc": sc_norm,
            "dist_mm": dist_mm,
            "mean_len_mm": float(np.mean(dist_mm[sc_norm > 0.0])),
            "labels": np.asarray(lbl_m["label90"]),
            "coords": coords,
            "meg_freqs_hz": MEG_FREQS_HZ,
            "meg_mean_psd": mean_psd,
            "meg_subj_psd": subj_psd,
            "ref_sync": np.asarray(ref_m["Sync"], dtype=np.float64),
            "ref_meta": np.asarray(ref_m["Meta"], dtype=np.float64),
            "ref_peak_global": np.asarray(ref_m["PeakFGlobal"], dtype=np.float64),
            "ref_peak_mean": np.asarray(ref_m["PeakFMean"], dtype=np.float64),
            "source": "Hopf_Delay_Toolbox",
        }
    except Exception as exc:
        warnings.warn(f"Failed to load Hopf_Delay_Toolbox ({exc}); using synthetic fallback.")
        return _synthetic_cabral_dataset()


def _extract_peak_band_phases(
    x_arr: np.ndarray, y_arr: np.ndarray, fs_hz: float, peak_glob: float
) -> np.ndarray:
    """Extract narrowband ``peak_glob ± 1 Hz`` Hilbert phases matching the reference script."""
    nyq = 0.5 * fs_hz
    lo = max(0.5, float(peak_glob) - 1.0)
    hi = min(0.92 * nyq, max(lo + 0.5, float(peak_glob) + 1.0))
    if x_arr.shape[0] < 32 or lo >= hi:
        return np.arctan2(y_arr, x_arr)
    sos = butter(3, [lo / nyq, hi / nyq], btype="band", output="sos")
    try:
        x_dm = x_arr - np.mean(x_arr, axis=0, keepdims=True)
        x_filt = sosfiltfilt(sos, x_dm, axis=0)
        return np.angle(hilbert(x_filt, axis=0))
    except ValueError:
        return np.arctan2(y_arr, x_arr)


def compute_mom_metrics(x: np.ndarray, y: np.ndarray, fs_hz: float) -> Dict[str, object]:
    """Evaluate global PSD, peak frequency, narrowband Kuramoto Sync/Meta, and normalized proxy meta."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    z_glob = np.mean(x_arr + 1j * y_arr, axis=1)
    nperseg = min(1024, max(256, len(z_glob) // 2))
    freqs, psd_glob = spectral.compute_welch_psd(z_glob.real - z_glob.real.mean(), fs_hz, nperseg=nperseg)
    peak_glob = float(spectral.compute_peak_frequency(freqs, psd_glob, band=(1.0, 55.0)))

    # Normalize amplitude before proxy metastability so subcritical SupHopf scale does not dominate.
    ts_raw = np.stack([x_arr, y_arr], axis=1)[..., None]
    ts_obj = TimeSeries(data=ts_raw, sample_period=1.0 / fs_hz)
    k_idx_bb = float(metric_kuramoto_index.compute_kuramoto_index_metric({"time_series": ts_obj}))
    scale = max(float(np.std(ts_raw)), 1e-12)
    ts_norm = TimeSeries(data=ts_raw / scale, sample_period=1.0 / fs_hz)
    pm = metric_proxy_metastability.compute_proxy_metastability_metric(
        {"time_series": ts_norm, "start_point": 0.0, "segment": 1}
    )

    phases = _extract_peak_band_phases(x_arr, y_arr, fs_hz=fs_hz, peak_glob=peak_glob)
    _, k_sync, k_meta = phase_synchrony.compute_kuramoto_order(phases, is_phase=True, axis=0)
    return {
        "freqs": freqs,
        "psd_global": psd_glob,
        "peak_global": peak_glob,
        "kuramoto_sync": float(k_sync),
        "kuramoto_meta": float(k_meta),
        "kuramoto_index_bb": k_idx_bb,
        "proxy_meta": float(pm["Metastability"]),
    }


def compute_meg_psd_fit(
    freqs_sim: np.ndarray,
    psd_sim: np.ndarray,
    freqs_emp: np.ndarray,
    psd_emp: np.ndarray,
    band: Tuple[float, float] = (3.0, 45.0),
) -> Tuple[float, float]:
    """Return ``(pearson_r, sq_euclid_dist)`` between normalized PSDs in ``band`` Hz."""
    f_eval = freqs_emp[(freqs_emp >= band[0]) & (freqs_emp <= band[1])]
    s_i = np.interp(f_eval, freqs_sim, psd_sim)
    e_i = np.interp(f_eval, freqs_emp, psd_emp)
    s_n = s_i / max(float(s_i.sum()), 1e-18)
    e_n = e_i / max(float(e_i.sum()), 1e-18)
    sed = float(np.sum((s_n - e_n) ** 2))
    if np.std(s_n) < 1e-12 or np.std(e_n) < 1e-12:
        return 0.0, sed
    r_val = float(np.corrcoef(s_n, e_n)[0, 1])
    return r_val, sed


def extract_band_mom_envelope(
    x: np.ndarray,
    fs_hz: float,
    bands: Dict[str, Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    """Compute global Hilbert amplitude envelopes for band-limited MOM bursts."""
    glob = np.mean(np.asarray(x, dtype=np.float64), axis=1)
    glob -= glob.mean()
    nyq = 0.5 * fs_hz
    envelopes: Dict[str, np.ndarray] = {}
    for name, (lo, hi) in bands.items():
        sos = butter(3, [lo / nyq, min(hi, 0.92 * nyq) / nyq], btype="band", output="sos")
        envelopes[name] = np.abs(hilbert(sosfiltfilt(sos, glob)))
    return envelopes


def _draw_heatmap(ax, data, extent, title, cmap, vmin=None, vmax=None, fig=None):
    im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Mean Delay MD (ms)")
    ax.set_ylabel(r"$\log_{10} K$")
    if fig is not None:
        fig.colorbar(im, ax=ax, shrink=0.82)


def plot_parameter_space_comparison(
    exp_k_grid: np.ndarray,
    md_grid: np.ndarray,
    tvb_peak: np.ndarray,
    tvb_sync: np.ndarray,
    tvb_meta: np.ndarray,
    data: Dict[str, object],
) -> plt.Figure:
    """Plot TVB ``(K, MD)`` maps (top) against reference ``Model_Spectral_Features.mat`` (bottom)."""
    ext_tvb = [float(md_grid[0]), float(md_grid[-1]), float(exp_k_grid[0]), float(exp_k_grid[-1])]
    ext_ref = [float(REF_MD_MS[0]), float(REF_MD_MS[-1]), float(REF_EXP_K[0]), float(REF_EXP_K[-1])]
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.0))

    meta_vmax = max(0.25, float(tvb_meta.max()), float(np.nanmax(data["ref_meta"])))
    _draw_heatmap(axes[0, 0], tvb_peak, ext_tvb, "TVB Global Peak Freq (Hz)", "jet", 0, 45, fig)
    _draw_heatmap(axes[0, 1], tvb_sync, ext_tvb, "TVB Kuramoto Synchrony", "viridis", 0, 1, fig)
    _draw_heatmap(axes[0, 2], tvb_meta, ext_tvb, "TVB Kuramoto Metastability", "magma", 0, meta_vmax, fig)

    _draw_heatmap(axes[1, 0], data["ref_peak_global"], ext_ref, "Ref Peak Freq (Hz)", "jet", 0, 45, fig)
    _draw_heatmap(axes[1, 1], data["ref_sync"], ext_ref, "Ref Synchrony", "viridis", 0, 1, fig)
    _draw_heatmap(axes[1, 2], data["ref_meta"], ext_ref, "Ref Metastability", "magma", 0, meta_vmax, fig)

    # Keep each row on its native log10(K) extent to avoid blank bands across mismatched grids.
    for col in range(3):
        axes[0, col].set_ylim(ext_tvb[2], ext_tvb[3])
        axes[1, col].set_ylim(ext_ref[2], ext_ref[3])

    fig.suptitle(
        "Cabral et al. (2022) — Spacetime Connectome (K, MD) Parameter Space "
        f"(TVB log10 K ∈ [{ext_tvb[2]:.2f}, {ext_tvb[3]:.2f}] vs. Ref [{ext_ref[2]:.1f}, {ext_ref[3]:.1f}])",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def plot_meg_psd_fit(
    freqs_sim: np.ndarray,
    psd_sim: np.ndarray,
    data: Dict[str, object],
    best_k: float,
    best_md: float,
    r_mean: float,
    r_subj: np.ndarray,
) -> plt.Figure:
    """Plot best-fit TVB global PSD vs. 89-subject empirical MEG planar PSD (Fig. 4)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    f_emp = np.asarray(data["meg_freqs_hz"])
    mask = (f_emp >= 3.0) & (f_emp <= 45.0)
    f_b = f_emp[mask]
    emp_m = np.asarray(data["meg_mean_psd"])[mask]
    emp_m /= emp_m.sum()
    subj_b = np.asarray(data["meg_subj_psd"])[:, mask]
    subj_b = subj_b / np.maximum(subj_b.sum(axis=1, keepdims=True), 1e-18)
    q25, q75 = np.percentile(subj_b, [25, 75], axis=0)
    sim_b = np.interp(f_b, freqs_sim, psd_sim)
    sim_b /= max(float(sim_b.sum()), 1e-18)

    ax = axes[0]
    ax.fill_between(f_b, q25, q75, color="#94a3b8", alpha=0.35, label="MEG IQR (n=89)")
    ax.plot(f_b, emp_m, color="#1e293b", lw=2.0, label="Empirical MEG mean")
    ax.plot(f_b, sim_b, color="#e11d48", lw=1.9, ls="--", label=rf"TVB SupHopf ($K={best_k:.1f}$, MD={best_md:.0f} ms)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized PSD")
    ax.set_title(rf"MEG Sensor PSD Fit (r = {r_mean:.3f})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.hist(r_subj, bins=18, color="#0ea5e9", edgecolor="white", alpha=0.88)
    ax.axvline(float(np.median(r_subj)), color="#1e293b", ls="--", lw=1.4, label=f"Median r = {np.median(r_subj):.3f}")
    ax.set_xlabel("Pearson r (TVB vs. Subject MEG PSD)")
    ax.set_ylabel("Subjects (n = 89)")
    ax.set_title("Per-Subject Spectral Fit Distribution")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_mom_transient_bursts(
    t_s: np.ndarray,
    x: np.ndarray,
    fs_hz: float,
    envelopes: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot time-frequency spectrogram and transient alpha/beta/gamma MOM envelopes."""
    glob = np.mean(x, axis=1)
    glob -= glob.mean()
    nperseg_sp = min(256, max(16, len(glob) // 4))
    f_sp, t_sp, sxx = spectrogram(glob, fs=fs_hz, nperseg=nperseg_sp, noverlap=(3 * nperseg_sp) // 4)
    f_mask = f_sp <= 50.0
    t_sp_shifted = t_sp + float(t_s[0])

    fig, axes = plt.subplots(2, 1, figsize=(11.0, 5.8), sharex=False)
    ax = axes[0]
    im = ax.pcolormesh(t_sp_shifted, f_sp[f_mask], np.log10(np.maximum(sxx[f_mask], 1e-12)), shading="gouraud", cmap="inferno")
    ax.set_xlim(float(t_sp_shifted[0]), float(t_sp_shifted[-1]))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Transient Metastable Oscillatory Modes (Spectrogram)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="log10 power")

    ax = axes[1]
    colors = {"Theta (4-8 Hz)": "#7c3aed", "Alpha (8-13 Hz)": "#0284c7", "Beta (13-30 Hz)": "#f97316", "Gamma (30-45 Hz)": "#10b981"}
    for name, env in envelopes.items():
        ax.plot(t_s, env / max(float(env.max()), 1e-12), lw=1.3, color=colors.get(name, "#334155"), label=name)
    ax.set_xlim(float(t_s[0]), float(t_s[-1]))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized Envelope")
    ax.set_title("Band-Limited MOM Burst Envelopes", pad=22)
    ax.legend(ncol=4, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig
