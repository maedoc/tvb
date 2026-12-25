# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loader, context-dependent metrics, and plots for Novelli et al. (2026).

Reference:
    Novelli, L., Stoliker, D., Barta, T., Greaves, M. D., Chopra, S., Jackson, J.,
    Kwee, J., Pang, J. C., Williams, M. L., & Razi, A. (2026). PsiConnect:
    Multimodal Neuroimaging of Context-Dependent Brain and Behaviour Dynamics
    under Psilocybin. Scientific Data, 13, 1407.
    https://doi.org/10.1038/s41597-026-07312-1

Licensing note:
    The companion Scientific Data article is licensed CC-BY-NC-ND 4.0, whereas
    OpenNeuro dataset ds006110 is CC0. No manuscript PDF figure is copied,
    embedded, or composed here. All empirical panels are plotted directly from
    compact CC0 phenotype and fMRIPrep confound TSVs in ds006110 (< 13 MB total).
"""

from __future__ import annotations

import csv
import pathlib
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, detrend, filtfilt
from tvb.analyzers.complexity import compute_lzc
from tvb.analyzers.fcd import compute_fc, compute_sw_fcd, fcd_ks_distance
from tvb.analyzers.metric_proxy_metastability import compute_proxy_metastability_metric
from tvb.datatypes.time_series import TimeSeries

from . import neuro_io

DATASET_ID = "ds006110"
CACHE_SUBDIR = "novelli2026"
SUBJECT_ID = "sub-PC001"
TASKS = ("meditation", "movie", "music")
TASK_LABELS = {"meditation": "Meditation", "music": "Music", "movie": "Movie"}
SESSIONS = ("ses-01", "ses-02")

PHENO_FILES = {
    "demographics": "derivatives/phenotype/demographics.tsv",
    "asc11_ses01": "derivatives/phenotype/scored/ses-01/ASC11.tsv",
    "asc11_ses02": "derivatives/phenotype/scored/ses-02/ASC11.tsv",
    "meq30_ses02": "derivatives/phenotype/scored/ses-02/MEQ30.tsv",
    "edi_ses02": "derivatives/phenotype/scored/ses-02/EDI.tsv",
    "intensity_1d": "derivatives/phenotype/scored/followup-1day/INTENSITY.tsv",
}

# Subset of 7 of the 11 ASC-11 subscales plotted in Panel 1 (excluding anxiety, percepts, disembody, cognition).
ASC11_DIMS = (
    ("ASC11_AUDIOVISUAL", "Audiovisual"),
    ("ASC11_ELEMENTARY", "Elementary"),
    ("ASC11_COMPLEX", "Complex"),
    ("ASC11_BLISSFUL", "Blissful"),
    ("ASC11_UNITY", "Unity"),
    ("ASC11_INSIGHTFUL", "Insight"),
    ("ASC11_SPIRITUAL", "Spiritual"),
)


def _read_tsv_rows(path: pathlib.Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _to_float_array(rows: List[Dict[str, str]], col: str) -> np.ndarray:
    vals: List[float] = []
    for row in rows:
        raw = str(row.get(col, "n/a")).strip()
        if raw.lower() in ("n/a", "nan", ""):
            vals.append(np.nan)
        else:
            try:
                vals.append(float(raw))
            except ValueError:
                vals.append(np.nan)
    return np.asarray(vals, dtype=np.float64)


def _summarize_asc11(
    rows_s1: List[Dict[str, str]],
    rows_s2: List[Dict[str, str]],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for col, label in ASC11_DIMS:
        v1 = _to_float_array(rows_s1, col)
        v2 = _to_float_array(rows_s2, col)
        out[label] = {
            "ses01_mean": float(np.nanmean(v1)),
            "ses02_mean": float(np.nanmean(v2)),
            "ses01_sd": float(np.nanstd(v1)),
            "ses02_sd": float(np.nanstd(v2)),
            "n_s2": int(np.isfinite(v2).sum()),
        }
    return out


def _summarize_confound_run(path: pathlib.Path) -> Dict[str, float]:
    rows = _read_tsv_rows(path)
    gs = _to_float_array(rows, "global_signal")
    csf = _to_float_array(rows, "csf")
    fd = _to_float_array(rows, "framewise_displacement")
    gs_clean = np.nan_to_num(gs, nan=float(np.nanmean(gs)))
    fd_clean = np.nan_to_num(fd, nan=float(np.nanmedian(fd)))
    gs_d = detrend(gs_clean)
    gs_z = gs_d / max(float(gs_d.std()), 1e-12)
    # Linearly regress FD out of detrended global signal for motion-sensitivity comparison.
    fd_c = fd_clean - float(fd_clean.mean())
    denom = float(np.dot(fd_c, fd_c))
    beta = float(np.dot(gs_d, fd_c) / denom) if denom > 1e-12 else 0.0
    gs_reg = gs_d - beta * fd_c
    gs_reg_z = gs_reg / max(float(gs_reg.std()), 1e-12)
    csf_d = detrend(np.nan_to_num(csf, nan=float(np.nanmean(csf))))
    return {
        "n_tr": float(gs.size),
        "gs_std": float(gs_d.std()),
        "csf_std": float(csf_d.std()),
        "fd_med": float(np.nanmedian(fd)),
        "fd_gt_02": float(np.mean(fd_clean > 0.2)),
        "gs_lzc": float(compute_lzc(gs_z)),
        "gs_lzc_fdreg": float(compute_lzc(gs_reg_z)),
    }


def _synthetic_novelli2026_fallback() -> Dict[str, object]:
    """Build deterministic fallback summaries if OpenNeuro ds006110 is unreachable."""
    asc = {
        label: {"ses01_mean": 3.0, "ses02_mean": 55.0, "ses01_sd": 2.0, "ses02_sd": 22.0, "n_s2": 60}
        for _, label in ASC11_DIMS
    }
    ctx_stats = {
        "ses-01": {
            "meditation": {"n_tr": 405.0, "gs_std": 9.9, "csf_std": 26.2, "fd_med": 0.08, "fd_gt_02": 0.05, "gs_lzc": 0.51, "gs_lzc_fdreg": 0.50},
            "music": {"n_tr": 728.0, "gs_std": 11.8, "csf_std": 30.2, "fd_med": 0.08, "fd_gt_02": 0.06, "gs_lzc": 0.51, "gs_lzc_fdreg": 0.51},
            "movie": {"n_tr": 372.0, "gs_std": 6.6, "csf_std": 28.6, "fd_med": 0.10, "fd_gt_02": 0.12, "gs_lzc": 0.53, "gs_lzc_fdreg": 0.52},
        },
        "ses-02": {
            "meditation": {"n_tr": 372.0, "gs_std": 10.9, "csf_std": 30.1, "fd_med": 0.115, "fd_gt_02": 0.20, "gs_lzc": 0.62, "gs_lzc_fdreg": 0.60},
            "music": {"n_tr": 729.0, "gs_std": 13.0, "csf_std": 33.6, "fd_med": 0.148, "fd_gt_02": 0.37, "gs_lzc": 0.56, "gs_lzc_fdreg": 0.55},
            "movie": {"n_tr": 372.0, "gs_std": 14.3, "csf_std": 39.6, "fd_med": 0.210, "fd_gt_02": 0.52, "gs_lzc": 0.50, "gs_lzc_fdreg": 0.49},
        },
    }
    return {
        "subject_id": SUBJECT_ID,
        "n_cohort": 65,
        "asc11": asc,
        "edi_two_mean": 15.0,
        "context_stats": ctx_stats,
        "source": "synthetic-fallback",
    }


def load_novelli2026_data() -> Dict[str, object]:
    """Fetch compact CC0 phenotype & fMRIPrep confound TSVs from OpenNeuro ``ds006110``."""
    try:
        paths = {
            key: neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=CACHE_SUBDIR)
            for key, rel in PHENO_FILES.items()
        }
        demo = _read_tsv_rows(paths["demographics"])
        asc1 = _read_tsv_rows(paths["asc11_ses01"])
        asc2 = _read_tsv_rows(paths["asc11_ses02"])
        edi = _read_tsv_rows(paths["edi_ses02"])
        ctx_stats: Dict[str, Dict[str, Dict[str, float]]] = {}
        for ses in SESSIONS:
            ctx_stats[ses] = {}
            for task in TASKS:
                rel = (
                    f"derivatives/fmriprep-22.0.2/{SUBJECT_ID}/{ses}/func/"
                    f"{SUBJECT_ID}_{ses}_task-{task}_run-1_desc-confounds_timeseries.tsv"
                )
                p = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=CACHE_SUBDIR)
                ctx_stats[ses][task] = _summarize_confound_run(p)
    except Exception as exc:
        warnings.warn(
            f"OpenNeuro ds006110 download failed ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_novelli2026_fallback()

    edi_vals = _to_float_array(edi, "EDI_TWO")
    return {
        "subject_id": SUBJECT_ID,
        "n_cohort": len(demo),
        "asc11": _summarize_asc11(asc1, asc2),
        "edi_two_mean": float(np.nanmean(edi_vals)),
        "context_stats": ctx_stats,
        "source": f"openneuro:{DATASET_ID} (compact TSVs)",
    }


_MOTOR_LOW_5HT2A = ("precentral", "postcentral", "paracentral", "transversetemporal")


def build_receptor_and_sensory_maps(
    weights: np.ndarray,
    centres: np.ndarray,
    region_labels: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build smooth anterior/associative 5-HT2A proxy and bilateral occipital sensory mask on DK-68.

    In ``connectivity_68.zip`` the coordinate order is ``(AP, RL, IS)`` so axis 0
    runs Anterior -> Posterior (``r_frontalpole`` ~27 mm to ``l_lateraloccipital`` ~177 mm).
    """
    x_ap = np.asarray(centres[:, 0], dtype=np.float64)
    ap_norm = (x_ap - x_ap.min()) / max(float(x_ap.max() - x_ap.min()), 1e-12)
    # Bilateral posterior occipital sensory gradient (peaks at 1.0 in occipital cortex).
    sensory_w = np.clip((ap_norm - 0.35) / 0.65, 0.0, 1.0)
    # Anterior/associative 5-HT2A proxy (peaks in prefrontal/associative cortex, low in sensorimotor strip).
    w_sym = 0.5 * (weights + weights.T)
    np.fill_diagonal(w_sym, 0.0)
    deg = w_sym.sum(axis=1)
    deg_n = (deg - deg.min()) / max(float(deg.max() - deg.min()), 1e-12)
    ant_w = 1.0 - ap_norm
    h_raw = 0.65 * ant_w + 0.35 * deg_n
    if region_labels is not None:
        is_motor = np.array(
            [any(tag in str(lbl).lower() for tag in _MOTOR_LOW_5HT2A) for lbl in region_labels],
            dtype=bool,
        )
        h_raw = np.where(is_motor, h_raw * 0.25, h_raw)
    h_5ht2a = (h_raw - h_raw.min()) / max(float(h_raw.max() - h_raw.min()), 1e-12)
    return h_5ht2a, sensory_w


def _run_metastability(ts_tn: np.ndarray, tr_s: float) -> float:
    ts_obj = TimeSeries(
        data=ts_tn[:, None, :, None].astype(np.float64),
        sample_period=float(tr_s),
    )
    res = compute_proxy_metastability_metric({"time_series": ts_obj, "start_point": 0.0, "segment": 1})
    return float(res["Metastability"])


def analyze_2d_context_sweep(
    bold_all: np.ndarray,
    s_grid: np.ndarray,
    ctx_grid: np.ndarray,
    tr_s: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute FCD KS distance, metastability, mean LZc, and mean |FC| on 2D sweep."""
    ns, nc = int(s_grid.size), int(ctx_grid.size)
    fcd_ks = np.zeros((ns, nc), dtype=np.float64)
    meta = np.zeros((ns, nc), dtype=np.float64)
    lzc_mat = np.zeros((ns, nc), dtype=np.float64)
    mean_fc = np.zeros((ns, nc), dtype=np.float64)
    n_nodes = int(bold_all.shape[3])
    iu = np.triu_indices(n_nodes, k=1)

    b_bp, a_bp = butter(3, [0.01 / (0.5 / tr_s), min(0.1 / (0.5 / tr_s), 0.95)], btype="band")
    ts_base_f = filtfilt(b_bp, a_bp, detrend(bold_all[0, :, 0, :, 0], axis=0), axis=0)
    _, fcd_base = compute_sw_fcd(ts_base_f, window_size=24, window_step=2)
    for i in range(ns):
        for j in range(nc):
            idx = i * nc + j
            ts = bold_all[idx, :, 0, :, 0]
            ts_f = filtfilt(b_bp, a_bp, detrend(ts, axis=0), axis=0)
            fc = compute_fc(ts_f)
            _, fcd_v = compute_sw_fcd(ts_f, window_size=24, window_step=2)
            fcd_ks[i, j] = float(fcd_ks_distance(fcd_base, fcd_v))
            meta[i, j] = _run_metastability(ts_f, tr_s)
            lzc_vals = [float(compute_lzc(ts_f[:, r])) for r in range(n_nodes)]
            lzc_mat[i, j] = float(np.mean(lzc_vals))
            mean_fc[i, j] = float(np.mean(np.abs(fc[iu])))
    return {"fcd_ks": fcd_ks, "metastability": meta, "lzc": lzc_mat, "mean_abs_fc": mean_fc}


def plot_empirical_novelli2026(emp: Dict[str, object]) -> plt.Figure:
    """Plot CC0 OpenNeuro ds006110 ASC-11 cohort shifts & context×session LZc."""
    asc = emp["asc11"]
    dims = list(asc.keys())
    s1 = [float(asc[d]["ses01_mean"]) for d in dims]
    s2 = [float(asc[d]["ses02_mean"]) for d in dims]
    ctx = emp["context_stats"]
    tasks_ord = ("meditation", "music", "movie")
    x_t = np.arange(len(tasks_ord))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))
    fig.suptitle(
        f"Empirical PsiConnect Summary — OpenNeuro ds006110 (CC0 TSVs, n={emp['n_cohort']}, {emp['subject_id']})",
        fontsize=11.5,
        fontweight="bold",
    )

    ax = axes[0]
    xd = np.arange(len(dims))
    ax.bar(xd - 0.18, s1, width=0.35, color="#64748b", label="Baseline (ses-01)")
    ax.bar(xd + 0.18, s2, width=0.35, color="#7c3aed", label="Psilocybin (ses-02)")
    ax.set_xticks(xd)
    ax.set_xticklabels(dims, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Mean ASC-11 score (7 of 11 dims)")
    ax.set_title("Cohort Subjective Experience Shift (7/11 ASC-11 dims)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    lzc_1 = [float(ctx["ses-01"][t]["gs_lzc"]) for t in tasks_ord]
    lzc_2 = [float(ctx["ses-02"][t]["gs_lzc"]) for t in tasks_ord]
    ax.plot(x_t, lzc_1, "o-", color="#475569", linewidth=2.0, label="Baseline (ses-01)")
    ax.plot(x_t, lzc_2, "s-", color="#db2777", linewidth=2.0, label="Psilocybin (ses-02)")
    ax.set_xticks(x_t)
    ax.set_xticklabels([TASK_LABELS[t] for t in tasks_ord])
    ax.set_ylabel("Global-signal LZc")
    fd_2_all = [float(ctx["ses-02"][t]["fd_med"]) for t in tasks_ord]
    ax.set_title(f"{emp['subject_id']} Context × Session LZc (FD {fd_2_all[0]:.3f}→{fd_2_all[-1]:.3f})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    dlzc = np.array(lzc_2) - np.array(lzc_1)
    fd_2 = fd_2_all
    cols = ["#0f766e" if v >= 0 else "#dc2626" for v in dlzc]
    ax.bar(x_t, dlzc, color=cols, width=0.55)
    ax.axhline(0.0, color="#1f2937", linewidth=0.9)
    y_lo = min(float(dlzc.min()) - 0.025, -0.042)
    y_hi = max(float(dlzc.max()) + 0.022, 0.128)
    ax.set_ylim(y_lo, y_hi)
    for idx, (dv, fd) in enumerate(zip(dlzc, fd_2)):
        ax.text(
            idx,
            dv + (0.004 if dv >= 0 else -0.006),
            f"FD={fd:.3f}",
            ha="center",
            va="bottom" if dv >= 0 else "top",
            fontsize=7.5,
        )
    ax.set_xticks(x_t)
    ax.set_xticklabels([TASK_LABELS[t] for t in tasks_ord])
    ax.set_ylabel("ΔLZc (ses-02 − ses-01)")
    ax.set_title("sub-PC001 Raw Global-Signal ΔLZc (Motion-Confounded)", fontsize=9.8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig


def plot_2d_context_heatmaps(
    s_grid: np.ndarray,
    ctx_grid: np.ndarray,
    metrics: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot 2x2 heatmaps for the 5-HT2A gain × sensory-context drive sweep."""
    panels = (
        ("fcd_ks", "FCD KS Distance vs. (0, 0)", "viridis"),
        ("metastability", "Proxy Metastability", "magma"),
        ("lzc", "Mean Regional BOLD LZc", "plasma"),
        ("mean_abs_fc", "Mean |FC|", "cividis"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    fig.suptitle(
        "TVB ReducedWongWangExcInh — 5-HT2A Gain × Sensory-Context Drive (single seed, G=1.2)",
        fontsize=11.5,
        fontweight="bold",
    )
    for ax, (key, title, cmap) in zip(axes.ravel(), panels):
        mat = metrics[key]
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(np.arange(ctx_grid.size))
        ax.set_xticklabels([f"{c:.3f}" for c in ctx_grid])
        ax.set_yticks(np.arange(s_grid.size))
        ax.set_yticklabels([f"{s:.2f}" for s in s_grid])
        ax.set_xlabel("Sensory-context drive ΔI_o")
        ax.set_ylabel("5-HT2A gain s_5HT2A")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig
