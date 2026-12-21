# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, state-dependent gating analysis, and plotting for Peters et al. (2020).

Paper: Peters, J. C., Reithler, J., de Graaf, T. A., Schuhmann, T., Goebel, R.,
& Sack, A. T. (2020). Concurrent human TMS-EEG-fMRI enables monitoring of
oscillatory brain state-dependent gating of cortico-subcortical network activity.
*Communications Biology*, 3(1), 40.
DOI: 10.1038/s42003-020-0764-0 (CC-BY 4.0).
Data: Zenodo 4305564 (`Fig3and4_Matlab_data.rar`, CC-BY 4.0).
"""

from __future__ import annotations

import pathlib
import subprocess
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from . import data_utils, neuro_io

ZENODO_RAR_URL = (
    "https://zenodo.org/api/records/4305564/files/Fig3and4_Matlab_data.rar/content"
)
ROI_NAMES: Tuple[str, ...] = (
    "rPMd",
    "lPMd",
    "rM1",
    "SMA",
    "rCN",
    "rPut",
    "rThal",
    "lThal",
    "lPut",
    "lCN",
)
CORTICAL_IDX = [0, 1, 2, 3]
SUBCORTICAL_IDX = [4, 5, 6, 7, 8, 9]


def _extract_peters_mat(rar_path: pathlib.Path, ext_dir: pathlib.Path) -> pathlib.Path:
    """Extract uncompressed ``fMRIactivity_AlphaClasses.mat`` from RAR5 via ``neuro_io``."""
    target = ext_dir / "Fig3and4_Matlab_data" / "fMRIactivity_AlphaClasses.mat"
    if target.exists() and target.stat().st_size > 0:
        return target
    try:
        neuro_io.extract_archive(rar_path, ext_dir)
    except subprocess.CalledProcessError:
        # Free 7-Zip builds exit 2 on m3-compressed .fig/.m siblings while extracting m0 .mat.
        pass
    if target.exists() and target.stat().st_size > 0:
        return target
    matches = [p for p in ext_dir.rglob("fMRIactivity_AlphaClasses.mat") if p.stat().st_size > 0]
    if matches:
        return matches[0]
    raise FileNotFoundError("fMRIactivity_AlphaClasses.mat not found after extracting RAR archive.")


def _synthetic_peters_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    # Shape: (40 trials, 2 power [weak, strong], 2 roi_type [ME, TMS], 10 ROIs, 2 subj)
    arr = np.full((40, 2, 2, 10, 2), np.nan, dtype=np.float64)
    base_weak = np.array([1.2, 0.8, 0.7, 1.0, 0.5, 0.4, 0.65, 0.55, 0.45, 0.25])
    base_strong = np.array([0.5, 0.2, 0.2, 0.35, -0.05, -0.1, 0.08, 0.1, -0.1, -0.15])
    for si in range(2):
        for rt in range(2):
            scale = 1.0 if rt == 0 else 1.45
            arr[:, 0, rt, :, si] = scale * base_weak[None, :] + 0.45 * rng.standard_normal((40, 10))
            arr[:, 1, rt, :, si] = scale * base_strong[None, :] + 0.45 * rng.standard_normal((40, 10))
    return {
        "data": arr,
        "roi_names": list(ROI_NAMES),
        "is_synthetic": True,
    }


def load_peters_dataset(seed: int = 42) -> Dict[str, object]:
    """Load Peters et al. (2020) Figs. 3–4 empirical TMS-fMRI beta array."""
    pdir = data_utils.cache_dir("peters2020")
    try:
        rar_path = data_utils.ensure_file(ZENODO_RAR_URL, pdir / "Fig3and4_Matlab_data.rar")
        mat_path = _extract_peters_mat(rar_path, pdir / "extracted")
        mat = loadmat(mat_path, squeeze_me=False)
        arr = np.asarray(mat["Alpha_TrialsxPowerClassxROITypexROIsxSubj"], dtype=np.float64)
        return {
            "data": arr,
            "roi_names": list(ROI_NAMES),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Peters et al. (2020) dataset ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_peters_dataset(seed=seed)


def summarize_empirical_gating(data: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute weak vs. strong pre-TMS alpha BOLD means/SEMs pooled over subjects (ROI type 0 & 1)."""
    # data shape: (40, 2, 2, 10, 2); rt=0 (ME) is complete across ROIs, rt=1 (TMS) has rCN all-NaN.
    n_rois = data.shape[3]
    weak_mean = np.zeros((2, n_rois))
    strong_mean = np.zeros((2, n_rois))
    weak_sem = np.zeros((2, n_rois))
    strong_sem = np.zeros((2, n_rois))
    for rt in range(2):
        for ri in range(n_rois):
            w = data[:, 0, rt, ri, :].ravel()
            s = data[:, 1, rt, ri, :].ravel()
            w = w[np.isfinite(w)]
            s = s[np.isfinite(s)]
            weak_mean[rt, ri] = float(w.mean()) if w.size else np.nan
            strong_mean[rt, ri] = float(s.mean()) if s.size else np.nan
            weak_sem[rt, ri] = float(w.std() / np.sqrt(w.size)) if w.size else np.nan
            strong_sem[rt, ri] = float(s.std() / np.sqrt(s.size)) if s.size else np.nan
    return {
        "weak_mean": weak_mean,
        "strong_mean": strong_mean,
        "weak_sem": weak_sem,
        "strong_sem": strong_sem,
        "diff_me": weak_mean[0] - strong_mean[0],
        "diff_tms": weak_mean[1] - strong_mean[1],
    }


def compute_nan_fractions(data: np.ndarray) -> List[float]:
    """Return per-subject NaN fraction in the empirical TMS-fMRI beta array."""
    return [float(np.mean(~np.isfinite(data[..., si]))) for si in range(data.shape[-1])]


def build_motor_cortico_subcortical_connectome() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build the 10-node motor cortico-striato-thalamo-cortical connectome (mm lengths)."""
    w = np.array(
        [
            [0.00, 0.45, 0.65, 0.55, 0.20, 0.30, 0.45, 0.15, 0.05, 0.05],  # rPMd (TMS target)
            [0.45, 0.00, 0.20, 0.45, 0.05, 0.05, 0.15, 0.40, 0.25, 0.15],  # lPMd
            [0.65, 0.20, 0.00, 0.50, 0.15, 0.35, 0.45, 0.10, 0.05, 0.05],  # rM1
            [0.55, 0.45, 0.50, 0.00, 0.20, 0.25, 0.30, 0.25, 0.20, 0.15],  # SMA
            [0.35, 0.10, 0.20, 0.35, 0.00, 0.15, 0.30, 0.10, 0.05, 0.10],  # rCN
            [0.45, 0.10, 0.50, 0.30, 0.15, 0.00, 0.45, 0.10, 0.10, 0.05],  # rPut
            [0.50, 0.15, 0.50, 0.30, 0.30, 0.45, 0.00, 0.25, 0.10, 0.10],  # rThal
            [0.20, 0.45, 0.15, 0.30, 0.10, 0.10, 0.25, 0.00, 0.40, 0.25],  # lThal
            [0.10, 0.35, 0.10, 0.25, 0.05, 0.10, 0.10, 0.45, 0.00, 0.15],  # lPut
            [0.10, 0.30, 0.10, 0.25, 0.10, 0.05, 0.10, 0.30, 0.15, 0.00],  # lCN
        ],
        dtype=np.float64,
    )
    w = w / w.sum(axis=1, keepdims=True)
    lengths = np.full((10, 10), 40.0, dtype=np.float64)
    np.fill_diagonal(lengths, 0.0)
    return w, lengths, list(ROI_NAMES)


def split_trials_by_alpha(
    pre_alpha: np.ndarray,
    responses: np.ndarray,
    quantile: float = 1.0 / 3.0,
) -> Dict[str, np.ndarray]:
    """Stratify trials into weak (low quantile) vs. strong (high quantile) pre-TMS alpha."""
    n_trials = len(pre_alpha)
    k = max(4, int(round(n_trials * quantile)))
    order = np.argsort(pre_alpha)
    low_idx = order[:k]
    high_idx = order[-k:]
    low_r = responses[low_idx]
    high_r = responses[high_idx]
    return {
        "low_idx": low_idx,
        "high_idx": high_idx,
        "low_mean": low_r.mean(axis=0),
        "high_mean": high_r.mean(axis=0),
        "low_sem": low_r.std(axis=0) / np.sqrt(k),
        "high_sem": high_r.std(axis=0) / np.sqrt(k),
        "diff": low_r.mean(axis=0) - high_r.mean(axis=0),
    }


def _plot_roi_bars(
    ax: plt.Axes,
    names: List[str],
    w_mean: np.ndarray,
    s_mean: np.ndarray,
    w_sem: np.ndarray,
    s_sem: np.ndarray,
    title: str,
    ylabel: str,
) -> None:
    x = np.arange(len(names))
    bw = 0.36
    ax.bar(x - bw / 2, w_mean, bw, yerr=w_sem, color="#1d3557", capsize=3, label="Weak pre-TMS α")
    ax.bar(x + bw / 2, s_mean, bw, yerr=s_sem, color="#e63946", capsize=3, label="Strong pre-TMS α")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)


def plot_empirical_gating(
    summary: Dict[str, np.ndarray],
    roi_names: List[str],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical Peters et al. (2020) Figs. 3–4 cortical and subcortical alpha gating."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
    fig.suptitle(
        "Peters et al. (2020) — Empirical TMS-Induced BOLD Gating (n=2 high-activator subj, ME ROIs)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.5,
        fontweight="bold",
    )
    _plot_roi_bars(
        axes[0],
        [roi_names[i] for i in CORTICAL_IDX],
        summary["weak_mean"][0, CORTICAL_IDX],
        summary["strong_mean"][0, CORTICAL_IDX],
        summary["weak_sem"][0, CORTICAL_IDX],
        summary["strong_sem"][0, CORTICAL_IDX],
        "Fig. 3 — Cortical ROIs (n=2 subj, rt=0 ME)",
        "TMS-evoked BOLD (β)",
    )
    _plot_roi_bars(
        axes[1],
        [roi_names[i] for i in SUBCORTICAL_IDX],
        summary["weak_mean"][0, SUBCORTICAL_IDX],
        summary["strong_mean"][0, SUBCORTICAL_IDX],
        summary["weak_sem"][0, SUBCORTICAL_IDX],
        summary["strong_sem"][0, SUBCORTICAL_IDX],
        "Fig. 4 — Subcortical ROIs (n=2 subj, rt=0 ME)",
        "TMS-evoked BOLD (β)",
    )
    fig.tight_layout()
    return fig


def plot_tvb_alpha_gating(
    split_bold: Dict[str, np.ndarray],
    bold_t_s: np.ndarray,
    bold_low_trace: np.ndarray,
    bold_high_trace: np.ndarray,
    emp_diff_me: np.ndarray,
    roi_names: List[str],
    sweep_a: np.ndarray,
    sweep_gate: np.ndarray,
) -> plt.Figure:
    """Plot TVB SupHopf + Balloon-Windkessel state-dependent TMS gating results."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    fig.suptitle(
        "TVB 10-Node SupHopf (Simulator + Delays) — Paired (TMS − No-TMS) Alpha Gating",
        fontsize=12,
        fontweight="bold",
    )

    _plot_roi_bars(
        axes[0, 0],
        [roi_names[i] for i in CORTICAL_IDX],
        split_bold["low_mean"][CORTICAL_IDX],
        split_bold["high_mean"][CORTICAL_IDX],
        split_bold["low_sem"][CORTICAL_IDX],
        split_bold["high_sem"][CORTICAL_IDX],
        "Paired Cortical ΔBOLD (TMS − No-TMS)",
        "Signed ΔBOLD (a.u.)",
    )
    _plot_roi_bars(
        axes[0, 1],
        [roi_names[i] for i in SUBCORTICAL_IDX],
        split_bold["low_mean"][SUBCORTICAL_IDX],
        split_bold["high_mean"][SUBCORTICAL_IDX],
        split_bold["low_sem"][SUBCORTICAL_IDX],
        split_bold["high_sem"][SUBCORTICAL_IDX],
        "Paired Subcortical ΔBOLD (TMS − No-TMS)",
        "Signed ΔBOLD (a.u.)",
    )

    axes[1, 0].plot(bold_t_s, bold_low_trace, color="#1d3557", lw=2.2, label="Weak pre-TMS α (rThal)")
    axes[1, 0].plot(bold_t_s, bold_high_trace, color="#e63946", lw=2.2, label="Strong pre-TMS α (rThal)")
    axes[1, 0].axvline(0.0, color="k", lw=0.9, ls="--", label="TMS pulse")
    axes[1, 0].axhline(0.0, color="k", lw=0.6, ls=":")
    axes[1, 0].set_xlabel("Time relative to TMS pulse (s)")
    axes[1, 0].set_ylabel("Thalamic ΔBOLD (a.u.)")
    axes[1, 0].set_title("Evoked HRF (rThal, stephan2007_3t)")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(sweep_a, sweep_gate, "o-", color="#2a9d8f", lw=2.2, label="Paired (TMS − no-TMS)")
    axes[1, 1].axhline(0.0, color="k", lw=0.9, ls="--", label="No-TMS null (0.0)")
    axes[1, 1].set_xlabel("Hopf bifurcation parameter a (ms⁻¹)")
    axes[1, 1].set_ylabel("Weak − Strong paired Δpower (×10³)")
    axes[1, 1].set_title(
        f"Causal Gating Near Bifurcation (Emp mean diff = {float(np.nanmean(emp_diff_me)):+.2f} β)"
    )
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig
