# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loader, FCD/fluidity analysis, and plotting helpers for Huang et al. (2026).

Note on licensing: The companion Scientific Data article (10.1038/s41597-025-06442-2)
is licensed CC-BY-NC-ND 4.0, while OpenNeuro dataset ds006623 is CC0. This module
never copies, embeds, or reproduces any manuscript figure; all empirical panels are
rendered directly from the CC0 XCP-D and infusion derivatives in ds006623.
"""

from __future__ import annotations

import csv
import pathlib
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, detrend, filtfilt
from tvb.analyzers.complexity import compute_fluidity
from tvb.analyzers.fcd import compute_fc, compute_sw_fcd

from . import neuro_io

DATASET_ID = "ds006623"
CACHE_SUBDIR = "huang2026"
SUBJECT_ID = "sub-02"
BOLD_TR_S = 0.8
XCP_PREFIX = f"derivatives/xcp_d_with_GSR_bandpass_output/{SUBJECT_ID}/func"
ESC_PREFIX = f"derivatives/Propofol_Infusion/{SUBJECT_ID}"
RUN_TS_FILES = {
    "rest1": f"{SUBJECT_ID}_task-rest_run-1_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-mean_timeseries.tsv",
    "task2": f"{SUBJECT_ID}_task-imagery_run-2_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-mean_timeseries.tsv",
    "task3": f"{SUBJECT_ID}_task-imagery_run-3_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-mean_timeseries.tsv",
    "rest2": f"{SUBJECT_ID}_task-rest_run-2_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-mean_timeseries.tsv",
}
REST1_FC_FILE = (
    f"{SUBJECT_ID}_task-rest_run-1_space-MNI152NLin2009cAsym_seg-4S156Parcels_stat-pearsoncorrelation_relmat.tsv"
)
RUN_ESC_NAMES = ("rest1", "task1", "task2", "task3", "rest2", "task4")


def _read_tsv_matrix(path: pathlib.Path) -> Tuple[np.ndarray, List[str]]:
    """Read a tab-separated numeric table, mapping ``n/a`` entries to ``NaN``."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    data = np.genfromtxt(
        lines[1:],
        delimiter="\t",
        missing_values=["n/a", "N/A", ""],
        filling_values=np.nan,
    )
    return np.asarray(data, dtype=np.float64), header


def _parse_lor_ror_csv(path: pathlib.Path) -> Tuple[Dict[str, Tuple[int, int | None]], int, int | None]:
    """Parse ``LOR_ROR_Timing.csv`` returning cohort dict and ``sub-02`` indices."""
    cohort: Dict[str, Tuple[int, int | None]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sid = str(row["Subject"]).strip()
            lor_s = str(row["LOR time (TR in task2)"]).strip()
            ror_s = str(row["ROR time (TR in task3)"]).strip()
            if lor_s.upper() == "N/A":
                continue
            lor_tr = int(float(lor_s))
            ror_tr = None if ror_s.upper() == "N/A" else int(float(ror_s))
            cohort[sid] = (lor_tr, ror_tr)
    lor_sub, ror_sub = cohort.get(SUBJECT_ID, (1160, 673))
    return cohort, lor_sub, ror_sub


def _synthetic_propofol_fallback(seed: int = 42) -> Dict[str, object]:
    """Build synthetic fallback data if OpenNeuro ds006623 is unreachable."""
    rng = np.random.default_rng(seed)
    n_roi = 155
    base = rng.standard_normal((1000, n_roi))
    esc_all = np.concatenate([
        np.zeros(770),
        np.zeros(1145),
        np.linspace(0.0, 2.8, 2270),
        np.linspace(2.7, 0.45, 2270),
        np.linspace(0.23, 0.28, 770),
        np.linspace(0.29, 0.42, 1145),
    ])
    ts_runs = {
        "rest1": rng.standard_normal((770, n_roi)),
        "task2": rng.standard_normal((2270, n_roi)),
        "task3": rng.standard_normal((2270, n_roi)),
        "rest2": rng.standard_normal((770, n_roi)),
    }
    return {
        "tr_s": BOLD_TR_S,
        "subject_id": SUBJECT_ID,
        "lor_tr_task2": 1160,
        "ror_tr_task3": 673,
        "cohort_timing": {SUBJECT_ID: (1160, 673)},
        "esc_all": esc_all,
        "esc_runs": {"rest1": esc_all[:770], "task2": esc_all[1915:4185], "task3": esc_all[4185:6455], "rest2": esc_all[6455:7225]},
        "ts_runs": ts_runs,
        "rest1_fc_xcpd": np.corrcoef(base.T),
        "parcel_names": [f"ROI_{i}" for i in range(n_roi)],
        "dropped_parcels": ["RH_Limbic_TempPole_1"],
        "source": "synthetic-fallback",
    }


def load_huang2026_data() -> Dict[str, object]:
    """Download and cache OpenNeuro ``ds006623`` ``sub-02`` XCP-D + propofol ESC data."""
    try:
        lor_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, "derivatives/LOR_ROR_Timing.csv", subdir=CACHE_SUBDIR)
        cohort, lor_tr, ror_tr = _parse_lor_ror_csv(lor_path)
        esc_all_path = neuro_io.fetch_openneuro_s3_file(
            DATASET_ID, f"{ESC_PREFIX}/{SUBJECT_ID}_allrun_ESC.1D", subdir=CACHE_SUBDIR
        )
        esc_all = np.loadtxt(esc_all_path, dtype=np.float64)
        esc_runs = {
            name: np.loadtxt(
                neuro_io.fetch_openneuro_s3_file(
                    DATASET_ID, f"{ESC_PREFIX}/{SUBJECT_ID}_{name}_ESC.1D", subdir=CACHE_SUBDIR
                ),
                dtype=np.float64,
            )
            for name in RUN_ESC_NAMES
        }
        raw_ts: Dict[str, np.ndarray] = {}
        headers: List[str] = []
        for key, fn in RUN_TS_FILES.items():
            p = neuro_io.fetch_openneuro_s3_file(DATASET_ID, f"{XCP_PREFIX}/{fn}", subdir=CACHE_SUBDIR)
            arr, hdr = _read_tsv_matrix(p)
            raw_ts[key] = arr
            if not headers:
                headers = hdr
        fc_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, f"{XCP_PREFIX}/{REST1_FC_FILE}", subdir=CACHE_SUBDIR)
        fc_raw, _ = _read_tsv_matrix(fc_path)
        fc_mat = fc_raw[:, 1:] if fc_raw.shape[1] == fc_raw.shape[0] + 1 else fc_raw
    except Exception as exc:
        warnings.warn(
            f"OpenNeuro ds006623 download failed ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_propofol_fallback()

    bad = np.zeros(raw_ts["rest1"].shape[1], dtype=bool)
    for arr in raw_ts.values():
        bad |= np.any(~np.isfinite(arr), axis=0)
    good = ~bad
    ts_clean = {k: v[:, good] for k, v in raw_ts.items()}
    fc_clean = np.nan_to_num(fc_mat[np.ix_(good, good)], nan=0.0)
    np.fill_diagonal(fc_clean, 1.0)
    return {
        "tr_s": BOLD_TR_S,
        "subject_id": SUBJECT_ID,
        "lor_tr_task2": lor_tr,
        "ror_tr_task3": ror_tr,
        "cohort_timing": cohort,
        "esc_all": esc_all,
        "esc_runs": esc_runs,
        "ts_runs": ts_clean,
        "rest1_fc_xcpd": fc_clean,
        "parcel_names": [h for h, keep in zip(headers, good) if keep],
        "dropped_parcels": [h for h, keep in zip(headers, good) if not keep],
        "source": f"openneuro:{DATASET_ID}/{SUBJECT_ID}",
    }


def preprocess_bold_ts(ts: np.ndarray, tr_s: float = BOLD_TR_S) -> np.ndarray:
    """Linearly detrend, regress global signal, and bandpass-filter (0.008-0.1 Hz, 2nd-order Butterworth) to match XCP-D."""
    out = detrend(np.asarray(ts, dtype=np.float64), axis=0)
    gs = out.mean(axis=1, keepdims=True)
    gs_std = max(float(gs.std()), 1e-12)
    gs = (gs - gs.mean()) / gs_std
    denom = max(float((gs ** 2).sum()), 1e-12)
    out = out - (out.T @ gs).T / denom * gs
    nyq = 0.5 / tr_s
    if out.shape[0] > 21:
        b, a = butter(2, [0.008 / nyq, min(0.1 / nyq, 0.95)], btype="band")
        out = filtfilt(b, a, out, axis=0)
    return out


def _window_matched_metrics(
    seg: np.ndarray,
    match_trs: int,
    iu: Tuple[np.ndarray, np.ndarray],
    window_size: int,
    window_step: int,
    stride: int = 50,
) -> Tuple[float, float, float, int]:
    """Average ``(mean|FC|, fcd_med, fluidity)`` over sliding ``match_trs``-TR windows."""
    n_t = int(seg.shape[0])
    if n_t <= match_trs:
        fc = compute_fc(seg)
        _, fcd_vals = compute_sw_fcd(seg, window_size=window_size, window_step=window_step)
        return (
            float(np.mean(np.abs(fc[iu]))),
            float(np.median(fcd_vals)),
            float(compute_fluidity(fcd_vals)),
            1,
        )
    starts = list(range(0, n_t - match_trs + 1, max(1, stride)))
    mfc_list, med_list, fl_list = [], [], []
    for s in starts:
        sub = seg[s : s + match_trs]
        fc_s = compute_fc(sub)
        _, fcd_s = compute_sw_fcd(sub, window_size=window_size, window_step=window_step)
        mfc_list.append(float(np.mean(np.abs(fc_s[iu]))))
        med_list.append(float(np.median(fcd_s)))
        fl_list.append(float(compute_fluidity(fcd_s)))
    return float(np.mean(mfc_list)), float(np.mean(med_list)), float(np.mean(fl_list)), len(starts)


def summarize_empirical_states(
    emp: Dict[str, object],
    window_size: int = 60,
    window_step: int = 10,
    match_window_trs: int | None = None,
) -> List[Dict[str, object]]:
    """Compute empirical FC, SW-FCD, and window-matched fluidity across wake -> LOR -> deep -> ROR."""
    ts = emp["ts_runs"]
    lor = int(emp["lor_tr_task2"])
    ror = int(emp["ror_tr_task3"] or 673)
    # Isolate steady deep-sedation segment (ESC >= ~2.0 ug/mL), excluding descending washout ramp.
    deep_end = min(ror, 200)
    match_trs = int(deep_end if match_window_trs is None else match_window_trs)
    esc = emp["esc_runs"]
    specs = [
        ("Wake (rest1)", ts["rest1"], float(np.mean(esc["rest1"]))),
        ("Pre-LOR (task2)", ts["task2"][:lor], float(np.mean(esc["task2"][:lor]))),
        ("Post-LOR (task2)", ts["task2"][lor:], float(np.mean(esc["task2"][lor:]))),
        ("Deep (task3 steady)", ts["task3"][:deep_end], float(np.mean(esc["task3"][:deep_end]))),
        ("Post-ROR (task3)", ts["task3"][ror:], float(np.mean(esc["task3"][ror:]))),
        ("Recovery (rest2)", ts["rest2"], float(np.mean(esc["rest2"]))),
    ]
    n_roi = ts["rest1"].shape[1]
    iu = np.triu_indices(n_roi, k=1)
    out: List[Dict[str, object]] = []
    for label, seg, esc_mean in specs:
        fc = compute_fc(seg)
        fcd_mat, fcd_vals = compute_sw_fcd(seg, window_size=window_size, window_step=window_step)
        mfc_matched, fcd_med_matched, fl_matched, n_win = _window_matched_metrics(
            seg, match_trs=match_trs, iu=iu, window_size=window_size, window_step=window_step
        )
        out.append({
            "label": label,
            "esc_mean": esc_mean,
            "fc": fc,
            "mean_abs_fc": mfc_matched,
            "mean_abs_fc_full": float(np.mean(np.abs(fc[iu]))),
            "fcd_mat": fcd_mat,
            "fcd_vals": fcd_vals,
            "fcd_med": fcd_med_matched,
            "fluidity": fl_matched,
            "fluidity_full": float(compute_fluidity(fcd_vals)),
            "n_tr": int(seg.shape[0]),
            "match_trs": match_trs,
            "n_match_windows": n_win,
        })
    return out


def plot_empirical_propofol(
    emp: Dict[str, object],
    states: List[Dict[str, object]],
) -> plt.Figure:
    """Plot CC0 OpenNeuro ds006623 ESC curve, FC, FCD, and fluidity across states."""
    esc_all = np.asarray(emp["esc_all"], dtype=np.float64)
    t_min = np.arange(esc_all.size) * float(emp["tr_s"]) / 60.0
    esc_runs = emp["esc_runs"]
    lor_offset = esc_runs["rest1"].size + esc_runs["task1"].size + int(emp["lor_tr_task2"])
    ror_offset = (
        esc_runs["rest1"].size + esc_runs["task1"].size + esc_runs["task2"].size + int(emp["ror_tr_task3"] or 673)
    )
    lor_min = lor_offset * float(emp["tr_s"]) / 60.0
    ror_min = ror_offset * float(emp["tr_s"]) / 60.0

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5))
    fig.suptitle(
        "Empirical Propofol Transitions — OpenNeuro ds006623 (CC0 Data, sub-02, Schaefer-155)",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(t_min, esc_all, color="#0f766e", linewidth=2.0)
    ax.axvline(lor_min, color="#dc2626", linestyle="--", linewidth=1.4, label=f"LOR (ESC={esc_all[lor_offset]:.2f} μg/mL)")
    ax.axvline(ror_min, color="#2563eb", linestyle="--", linewidth=1.4, label=f"ROR (ESC={esc_all[ror_offset]:.2f} μg/mL)")
    ax.set_xlabel("Elapsed scan time (min)")
    ax.set_ylabel("Propofol ESC (μg/mL)")
    ax.set_title("Effect-Site Concentration & Hysteresis (LOR vs ROR)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    labels = [s["label"] for s in states]
    fl_vals = [float(s["fluidity"]) for s in states]
    mean_fc = [float(s["mean_abs_fc"]) for s in states]
    x = np.arange(len(states))
    ax.plot(x, fl_vals, "o-", color="#7c3aed", linewidth=2.0, label="FCD Fluidity")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("FCD fluidity (var of off-diag FCD)", color="#7c3aed")
    match_trs = int(states[0].get("match_trs", 200))
    ax.set_title(f"Empirical Dynamic Fluidity & |FC| ({match_trs}-TR Matched)")
    ax2 = ax.twinx()
    ax2.plot(x, mean_fc, "s--", color="#ea580c", linewidth=1.6, label="Mean |FC|")
    ax2.set_ylabel("Mean |FC|", color="#ea580c")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    im1 = ax.imshow(states[0]["fc"], cmap="RdBu_r", vmin=-0.7, vmax=0.7)
    ax.set_title(f"Wake FC — {states[0]['label']}")
    ax.set_xlabel("Schaefer parcel")
    ax.set_ylabel("Schaefer parcel")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    im2 = ax.imshow(states[3]["fcd_mat"], cmap="viridis", vmin=0.0, vmax=0.6)
    ax.set_title(f"Deep Sedation SW-FCD — {states[3]['label']}")
    ax.set_xlabel("Time window")
    ax.set_ylabel("Time window")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_tvb_propofol_sweep(
    esc_grid: np.ndarray,
    sim_metrics: Dict[str, np.ndarray],
    fc_wake: np.ndarray,
    fc_deep: np.ndarray,
    lor_esc: float,
    ror_esc: float,
) -> plt.Figure:
    """Plot TVB RWW + FIC propofol ESC sweep metrics and wake vs deep FC matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    fig.suptitle(
        "TVB ReducedWongWangExcInh + FIC Propofol ESC Sweep (DK-68, TR = 0.8 s)",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(esc_grid, sim_metrics["fluidity"], "o-", color="#7c3aed", linewidth=2.2, label="FCD fluidity")
    ax.axvline(lor_esc, color="#dc2626", linestyle="--", label=f"sub-02 LOR ({lor_esc:.2f})")
    ax.axvline(ror_esc, color="#2563eb", linestyle=":", label=f"sub-02 ROR ({ror_esc:.2f})")
    ax.set_xlabel("Propofol ESC (μg/mL)")
    ax.set_ylabel("FCD fluidity")
    ax.set_title("Simulated FCD Fluidity Across ESC")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.plot(esc_grid, sim_metrics["mean_abs_fc"], "s-", color="#ea580c", linewidth=2.0, label="Mean |FC|")
    ax.set_xlabel("Propofol ESC (μg/mL)")
    ax.set_ylabel("Mean |FC|", color="#ea580c")
    ax2 = ax.twinx()
    ax2.plot(esc_grid, sim_metrics["fcd_ks"], "^--", color="#0f766e", linewidth=1.8, label="KS vs wake FCD")
    ax2.set_ylabel("FCD KS distance vs wake", color="#0f766e")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    ax.set_title("Simulated Mean |FC| & FCD Divergence", pad=22)
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    im1 = ax.imshow(fc_wake, cmap="RdBu_r", vmin=-0.9, vmax=0.9)
    ax.set_title("TVB Wake FC (ESC = 0.0 μg/mL)")
    ax.set_xlabel("DK-68 region")
    ax.set_ylabel("DK-68 region")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    im2 = ax.imshow(fc_deep, cmap="RdBu_r", vmin=-0.9, vmax=0.9)
    ax.set_title(f"TVB Deep Sedation FC (ESC = {esc_grid[-1]:.2f} μg/mL)")
    ax.set_xlabel("DK-68 region")
    ax.set_ylabel("DK-68 region")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
