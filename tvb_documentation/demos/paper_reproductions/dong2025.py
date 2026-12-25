# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Dong et al. (2025), PLOS Comput. Biol. 21(9):e1013486.

Paper: *Effects of tDCS of the DLPFC on brain networks: A hybrid brain modeling study.*
DOI: ``10.1371/journal.pcbi.1013486`` (CC-BY 4.0).
Upstream data/code: ``https://github.com/dyqdyqonetwo/tDCS-HBM`` (no repo LICENSE file).
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr
from tvb.analyzers.complexity import compute_lzc, compute_spectral_entropy
from tvb.analyzers.fcd import compute_fc, compute_sw_fcd
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.analyzers.metric_proxy_metastability import compute_proxy_metastability_metric
from tvb.analyzers.phase_synchrony import compute_kuramoto_order
from tvb.datatypes.time_series import TimeSeries

from .data_utils import cache_dir, ensure_file

DONG_ZIP_URL = "https://github.com/dyqdyqonetwo/tDCS-HBM/archive/refs/heads/main.zip"
DONG_ROOT = "tDCS-HBM-main"

# Exact FreeSurfer aparc alphabetical DK-68 ordering (left-hemisphere 0..33, right-hemisphere 34..67)
# matching tDCS-HBM's SC, FC_emp, F3a_Fp2c.mat (idx 25=+F3, idx 44=-Fp2), and F4a_Fp1c.mat (idx 59=+F4, idx 10=-Fp1).
_APARC_34 = (
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal",
    "fusiform", "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital",
    "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal",
    "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine",
    "postcentral", "posteriorcingulate", "precentral", "precuneus", "rostralanteriorcingulate",
    "rostralmiddlefrontal", "superiorfrontal", "superiorparietal", "superiortemporal", "supramarginal",
    "frontalpole", "temporalpole", "transversetemporal", "insula",
)
FREESURFER_DK68_LABELS: List[str] = [f"lh_{r}" for r in _APARC_34] + [f"rh_{r}" for r in _APARC_34]


def _read_mat_vector(raw: bytes, key: str = "V") -> np.ndarray:
    """Read a 1D vector from either MATLAB v5 or HDF5 v7.3 ``.mat`` bytes."""
    try:
        mat = loadmat(io.BytesIO(raw))
        return np.asarray(mat[key], dtype=np.float64).ravel()
    except NotImplementedError:
        with h5py.File(io.BytesIO(raw), "r") as hf:
            return np.asarray(hf[key], dtype=np.float64).ravel()


def _load_dk68_labels() -> List[str]:
    """Return exact FreeSurfer left-first DK-68 ``aparc`` labels matching ``tDCS-HBM``."""
    return list(FREESURFER_DK68_LABELS)


def _make_synthetic_dong2025() -> Dict[str, object]:
    """Deterministic synthetic fallback mirroring FreeSurfer left-first DK-68 inputs."""
    rng = np.random.default_rng(42)
    sc_raw = rng.random((68, 68))
    sc_raw = 0.5 * (sc_raw + sc_raw.T)
    np.fill_diagonal(sc_raw, 0.0)
    sc = sc_raw / np.maximum(sc_raw.max(), 1e-12) * 0.2
    lengths = np.full((68, 68), 60.0, dtype=np.float64)
    np.fill_diagonal(lengths, 0.0)
    fc_emp = np.clip(0.35 * (sc / np.maximum(sc.max(), 1e-12)) + 0.1 * rng.standard_normal((68, 68)), -0.2, 0.9)
    fc_emp = 0.5 * (fc_emp + fc_emp.T)
    np.fill_diagonal(fc_emp, 1.0)
    v_f3 = np.zeros(68, dtype=np.float64)
    v_f4 = np.zeros(68, dtype=np.float64)
    v_f3[25] = 0.0525   # lh_rostralmiddlefrontal (F3 anode)
    v_f3[44] = -0.0561  # rh_lateralorbitofrontal (Fp2 cathode)
    v_f4[59] = 0.0609   # rh_rostralmiddlefrontal (F4 anode)
    v_f4[10] = -0.0484  # lh_lateralorbitofrontal (Fp1 cathode)
    return {
        "source": "synthetic_fallback",
        "sc": sc,
        "sc_raw": sc_raw,
        "lengths_mm": lengths,
        "fc_emp": fc_emp,
        "para_e": np.array([0.06705993, 0.30583862, 4.36959018, 0.02115425], dtype=np.float64),
        "v_f3a_fp2c": v_f3,
        "v_f4a_fp1c": v_f4,
        "labels": _load_dk68_labels(),
    }


def load_dong2025_dataset() -> Dict[str, object]:
    """Download/cache ``dyqdyqonetwo/tDCS-HBM`` DK-68 SC, FC_emp, Para_E, and SimNIBS E-fields."""
    try:
        zpath = cache_dir("dong2025") / "tDCS-HBM-main.zip"
        ensure_file(DONG_ZIP_URL, zpath)
        with zipfile.ZipFile(zpath) as zf:
            mfm = loadmat(io.BytesIO(zf.read(f"{DONG_ROOT}/data/MFM_para/FCSC_Desikan68_ave_2_para4_3.mat")))
            v_f3 = _read_mat_vector(zf.read(f"{DONG_ROOT}/data/FEM_E/F3a_Fp2c.mat"), "V")
            v_f4 = _read_mat_vector(zf.read(f"{DONG_ROOT}/data/FEM_E/F4a_Fp1c.mat"), "V")
        sc_raw = np.asarray(mfm["SC"], dtype=np.float64)
        sc_raw = 0.5 * (sc_raw + sc_raw.T)
        np.fill_diagonal(sc_raw, 0.0)
        sc = sc_raw / np.maximum(sc_raw.max(), 1e-12) * 0.2
        lengths = np.asarray(mfm["D"], dtype=np.float64)
        np.fill_diagonal(lengths, 0.0)
        fc_emp = np.asarray(mfm["FC_emp"], dtype=np.float64)
        para_e = np.asarray(mfm["Para_E"], dtype=np.float64).ravel()
        return {
            "source": "github:dyqdyqonetwo/tDCS-HBM",
            "sc": sc,
            "sc_raw": sc_raw,
            "lengths_mm": lengths,
            "fc_emp": fc_emp,
            "para_e": para_e,
            "v_f3a_fp2c": v_f3,
            "v_f4a_fp1c": v_f4,
            "labels": _load_dk68_labels(),
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to synthetic dong2025 dataset: {exc}", RuntimeWarning)
        return _make_synthetic_dong2025()


def neural_to_bold(
    s_trace: np.ndarray,
    dt_ms: float,
    tr_ms: float = 720.0,
    preset: str = "stephan2007_3t",
    burn_in_trs: int = 25,
) -> np.ndarray:
    """Convert synaptic gating ``S`` ``(T, N)`` to downsampled BOLD ``(T_tr, N)``.

    Drops the first ``burn_in_trs`` (default 25 TRs = 18 s) to remove the
    Balloon–Windkessel cold-start step response from ``(z=0, f=v=q=1)``.
    """
    _, bold = apply_balloon_windkessel(s_trace, dt_ms=dt_ms, tr_ms=tr_ms, preset=preset)
    arr = np.asarray(bold, dtype=np.float64)
    out = arr[:, 0, :, 0] if arr.ndim == 4 else arr
    drop = int(max(0, burn_in_trs))
    return out[drop:] if drop > 0 and out.shape[0] > drop + 10 else out


def _mean_spectral_entropy(bold: np.ndarray) -> float:
    vals = [float(compute_spectral_entropy(bold[:, i])) for i in range(bold.shape[1])]
    return float(np.mean(vals))


def _mean_lzc(bold: np.ndarray) -> float:
    vals = []
    for i in range(bold.shape[1]):
        x = bold[:, i]
        if np.std(x) > 1e-12:
            vals.append(float(compute_lzc(x)))
    return float(np.mean(vals)) if vals else 0.0


def _kuramoto_summary(bold: np.ndarray, fs_hz: float) -> Tuple[float, float]:
    """Compute mean synchrony (Kuramoto R) and metastability (std of R)."""
    high = min(0.1, 0.45 * fs_hz)
    _, sync_mean, meta_std = compute_kuramoto_order(bold, fs=fs_hz, band=(0.015, high))
    return float(sync_mean), float(meta_std)


def _proxy_metastability(bold: np.ndarray) -> float:
    """Call TVB's ``compute_proxy_metastability_metric`` via a lightweight ``TimeSeries``."""
    ts = TimeSeries(data=bold[:, None, :, None].astype(np.float64), sample_period=0.72)
    res = compute_proxy_metastability_metric({"time_series": ts, "start_point": 0.0, "segment": 1})
    return float(res["Metastability"])


def compute_condition_metrics(
    bold: np.ndarray,
    fc_emp: np.ndarray,
    tr_s: float = 0.72,
    window_size: int = 40,
    window_step: int = 5,
) -> Dict[str, object]:
    """Compute FC, empirical fit, synchrony, metastability, SW-FCD, and complexity."""
    n = bold.shape[1]
    iu = np.triu_indices(n, k=1)
    fc_sim = compute_fc(bold)
    r_emp = float(pearsonr(fc_sim[iu], fc_emp[iu]).statistic)
    fs_hz = 1.0 / tr_s
    sync_r, meta_std = _kuramoto_summary(bold, fs_hz)
    proxy_meta = _proxy_metastability(bold)
    fcd_mat, fcd_vals = compute_sw_fcd(bold, window_size=window_size, window_step=window_step)
    return {
        "fc": fc_sim,
        "fc_corr": r_emp,
        "mean_fc": float(np.mean(fc_sim[iu])),
        "sync_kuramoto": sync_r,
        "meta_kuramoto": meta_std,
        "meta_proxy": proxy_meta,
        "fcd_mat": fcd_mat,
        "fcd_med": float(np.median(fcd_vals)) if fcd_vals.size else np.nan,
        "spec_ent": _mean_spectral_entropy(bold),
        "lzc": _mean_lzc(bold),
    }


def summarize_sweep_conditions(
    s_traces: np.ndarray,
    conditions: List[Dict[str, object]],
    fc_emp: np.ndarray,
    sample_dt_ms: float,
    tr_s: float = 0.72,
) -> List[Dict[str, object]]:
    """Convert raw sweep ``S`` traces ``(C, T, 1, N, 1)`` to BOLD and summarize."""
    rows: List[Dict[str, object]] = []
    for idx, cond in enumerate(conditions):
        s_2d = np.asarray(s_traces[idx, :, 0, :, 0], dtype=np.float64)
        bold_2d = neural_to_bold(s_2d, dt_ms=sample_dt_ms, tr_ms=tr_s * 1000.0)
        met = compute_condition_metrics(bold_2d, fc_emp=fc_emp, tr_s=tr_s)
        met["label"] = str(cond["label"])
        met["montage"] = str(cond["montage"])
        met["alpha"] = float(cond["alpha"])
        met["s_mean"] = s_2d.mean(axis=0)
        met["bold_std"] = bold_2d.std(axis=0)
        met["bold"] = bold_2d
        rows.append(met)
    return rows


def plot_inputs(data: Dict[str, object]) -> plt.Figure:
    """Plot DK-68 SC, empirical FC, and SimNIBS bilateral DLPFC E-fields."""
    sc = np.asarray(data["sc"], dtype=np.float64)
    fc_emp = np.asarray(data["fc_emp"], dtype=np.float64)
    v_f3 = np.asarray(data["v_f3a_fp2c"], dtype=np.float64)
    v_f4 = np.asarray(data["v_f4a_fp1c"], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    im0 = axes[0].imshow(sc, cmap="viridis", aspect="equal")
    axes[0].set_title("DK-68 Structural Connectivity (scaled to 0.2)")
    axes[0].set_xlabel("Region")
    axes[0].set_ylabel("Region")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(fc_emp, cmap="RdBu_r", vmin=-0.5, vmax=1.0, aspect="equal")
    axes[1].set_title("Empirical Resting FC (DK-68)")
    axes[1].set_xlabel("Region")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    idx = np.arange(len(v_f3))
    axes[2].plot(idx, v_f3, lw=1.4, label="F3a-Fp2c (2/68 nonzero)")
    axes[2].plot(idx, v_f4, lw=1.4, alpha=0.85, label="F4a-Fp1c (2/68 nonzero)")
    axes[2].annotate("F3 (+)", xy=(25, v_f3[25]), xytext=(25, v_f3[25] + 0.008), ha="center", fontsize=7.5, color="#1f77b4")
    axes[2].annotate("Fp2 (−)", xy=(44, v_f3[44]), xytext=(44, v_f3[44] - 0.015), ha="center", fontsize=7.5, color="#1f77b4")
    axes[2].annotate("F4 (+)", xy=(59, v_f4[59]), xytext=(59, v_f4[59] + 0.008), ha="center", fontsize=7.5, color="#ff7f0e")
    axes[2].annotate("Fp1 (−)", xy=(10, v_f4[10]), xytext=(10, v_f4[10] - 0.015), ha="center", fontsize=7.5, color="#ff7f0e")
    axes[2].axhline(0.0, color="0.4", lw=0.8, ls="--")
    axes[2].set_ylim(min(v_f3.min(), v_f4.min()) - 0.028, max(v_f3.max(), v_f4.max()) + 0.028)
    axes[2].set_title("SimNIBS Normal E-Field (FreeSurfer DK-68)", pad=22)
    axes[2].set_xlabel("DK-68 FreeSurfer Region Index (lh 0–33, rh 34–67)")
    axes[2].set_ylabel("E_normal (arb. / V/m scaled)")
    axes[2].legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def _plot_fc_diff_panel(ax: plt.Axes, diff: np.ndarray, title: str) -> None:
    vmax = max(float(np.abs(diff).max()), 1e-3)
    im = ax.imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Region")
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_montage_results(
    rows: List[Dict[str, object]],
    v_f3: np.ndarray,
    v_f4: np.ndarray,
    sc: np.ndarray,
) -> plt.Figure:
    """Plot FC shifts, metastability/complexity bars, and SC-mediated spread."""
    sham = rows[0]
    f3_hi = next(r for r in rows if r["montage"] == "F3a-Fp2c" and r["alpha"] == max(x["alpha"] for x in rows if x["montage"] == "F3a-Fp2c"))
    f4_hi = next(r for r in rows if r["montage"] == "F4a-Fp1c" and r["alpha"] == max(x["alpha"] for x in rows if x["montage"] == "F4a-Fp1c"))

    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6))
    _plot_fc_diff_panel(axes[0, 0], f3_hi["fc"] - sham["fc"], f"ΔFC: {f3_hi['label']} − Sham")
    _plot_fc_diff_panel(axes[0, 1], f4_hi["fc"] - sham["fc"], f"ΔFC: {f4_hi['label']} − Sham")
    axes[0, 2].imshow(f3_hi["fcd_mat"], cmap="magma", vmin=0.0, vmax=1.0, aspect="equal")
    axes[0, 2].set_title(f"SW-FCD ({f3_hi['label']})", fontsize=10)
    axes[0, 2].set_xlabel("Window")
    axes[0, 2].set_ylabel("Window")

    labels = [str(r["label"]) for r in rows]
    x = np.arange(len(rows))
    axes[1, 0].bar(x, [float(r["fc_corr"]) for r in rows], color="steelblue")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[1, 0].set_ylabel("Pearson r(FC_sim, FC_emp)")
    axes[1, 0].set_title("Empirical FC Fit Across Montages & Dose", fontsize=10)

    axes[1, 1].plot(x, [float(r["meta_kuramoto"]) for r in rows], "o-", label="Metastability (std R)")
    axes[1, 1].plot(x, [float(r["sync_kuramoto"]) for r in rows], "s--", label="Synchrony (mean R)")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    axes[1, 1].set_title("Global Synchrony & Metastability", fontsize=10)
    axes[1, 1].legend(fontsize=8)

    d_f3 = f3_hi["s_mean"] - sham["s_mean"]
    d_f4 = f4_hi["s_mean"] - sham["s_mean"]
    sc_prop_f3 = sc @ v_f3
    pos_mask = v_f3 > 0.0
    neg_mask = v_f3 < 0.0
    rest_mask = ~(pos_mask | neg_mask)
    ds_pos = float(np.mean(d_f3[pos_mask])) if np.any(pos_mask) else 0.0
    ds_neg = float(np.mean(d_f3[neg_mask])) if np.any(neg_mask) else 0.0
    ds_rest = float(np.mean(d_f3[rest_mask])) if np.any(rest_mask) else 0.0
    r_sc = float(pearsonr(sc_prop_f3, d_f3).statistic) if np.std(sc_prop_f3) > 1e-12 and np.std(d_f3) > 1e-12 else 0.0
    axes[1, 2].scatter(v_f3, d_f3, s=22, alpha=0.8, label=f"Direct E (2/68 nz; ΔS +{ds_pos:.3f}/{ds_neg:.3f}, rest {ds_rest:.4f})")
    axes[1, 2].scatter(sc_prop_f3 / max(np.std(sc_prop_f3), 1e-9) * np.std(v_f3), d_f3, s=22, alpha=0.65,
                       marker="^", label=f"SC·E (norm., r={r_sc:.2f})")
    axes[1, 2].axhline(0.0, color="0.5", lw=0.7, ls="--")
    y_lo, y_hi = float(np.min(d_f3)), float(np.max(d_f3))
    y_pad = max(0.01, 0.12 * (y_hi - y_lo))
    axes[1, 2].set_ylim(y_lo - y_pad, y_hi + 0.34 * max(y_hi - y_lo, 0.05))
    axes[1, 2].set_xlabel("Normal E-field / normalized SC·E")
    axes[1, 2].set_ylabel("Δ mean S (tDCS − Sham)")
    axes[1, 2].set_title(f"Focal & Network Spread (F3a-Fp2c; F4 Δmax={np.abs(d_f4).max():.3f})", fontsize=9.5)
    axes[1, 2].legend(fontsize=7.2, loc="upper left", frameon=True, framealpha=0.92)
    fig.tight_layout()
    return fig


def plot_pre_during_post(
    t_s: np.ndarray,
    bold_stim: np.ndarray,
    bold_sham: np.ndarray,
    v_f3: np.ndarray,
    stim_window_s: Tuple[float, float],
) -> plt.Figure:
    """Plot pre-, during-, and post-stimulation BOLD shifts for target vs. distal nodes."""
    top_pos = np.argsort(v_f3)[-3:]
    top_neg = np.argsort(v_f3)[:3]
    diff = bold_stim - bold_sham

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.8))
    axes[0].axvspan(stim_window_s[0], stim_window_s[1], color="gold", alpha=0.25, label="tDCS ON")
    axes[0].plot(t_s, diff[:, top_pos].mean(axis=1), lw=1.6, color="crimson", label="Top 3 Anodal (+E) ROIs")
    axes[0].plot(t_s, diff[:, top_neg].mean(axis=1), lw=1.6, color="royalblue", label="Top 3 Cathodal (−E) ROIs")
    axes[0].plot(t_s, diff.mean(axis=1), lw=1.2, color="0.3", ls="--", label="Whole-brain mean")
    axes[0].axhline(0.0, color="0.5", lw=0.7)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ΔBOLD (tDCS − Sham)")
    axes[0].set_title("Pre / During / Post tDCS Evoked BOLD (F3a-Fp2c)")
    axes[0].legend(fontsize=8)

    t0, t1 = stim_window_s
    m_pre = t_s < t0
    m_dur = (t_s >= t0) & (t_s <= t1)
    m_post = t_s > t1
    bars = [
        float(np.mean(np.abs(diff[m_pre][:, top_pos]))),
        float(np.mean(np.abs(diff[m_dur][:, top_pos]))),
        float(np.mean(np.abs(diff[m_post][:, top_pos]))),
    ]
    axes[1].bar(["Pre", "During", "Post"], bars, color=["0.65", "crimson", "coral"])
    axes[1].set_ylabel("Mean |ΔBOLD| (Anodal ROIs)")
    axes[1].set_title("Epoch-Averaged tDCS Polarization Magnitude")
    fig.tight_layout()
    return fig
