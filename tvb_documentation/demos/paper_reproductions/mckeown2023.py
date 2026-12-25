# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, spectral decomposition, and plotting for McKeown et al. (2023/2024).

Paper: McKeown, D. J., Jones, M., Pihl, C., Finley, A. J., Kelley, N. J., Baumann, O.,
Schinazi, V. R., Moustafa, A. A., Cavanagh, J. F., & Angus, D. J. (2023/2024).
Medication-invariant resting aperiodic and periodic neural activity in Parkinson's disease.
*Psychophysiology*, 61, e14478. DOI: 10.1111/psyp.14478 (CC-BY 4.0).
Dataset: OpenNeuro ``ds002778`` (UCSD resting-state PD ON/OFF L-DOPA + HC, CC0).
"""

from __future__ import annotations

import csv
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from tvb.analyzers import spectral
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.sensors import SensorsEEG

from . import neuro_io

DATASET_ID = "ds002778"
SUBDIR = "mckeown2023"
COHORT_FILES = (
    ("HC", "sub-hc1", "sub-hc1/ses-hc/eeg/sub-hc1_ses-hc_task-rest_eeg.bdf"),
    ("HC", "sub-hc2", "sub-hc2/ses-hc/eeg/sub-hc2_ses-hc_task-rest_eeg.bdf"),
    ("HC", "sub-hc4", "sub-hc4/ses-hc/eeg/sub-hc4_ses-hc_task-rest_eeg.bdf"),
    ("PD_OFF", "sub-pd3", "sub-pd3/ses-off/eeg/sub-pd3_ses-off_task-rest_eeg.bdf"),
    ("PD_OFF", "sub-pd5", "sub-pd5/ses-off/eeg/sub-pd5_ses-off_task-rest_eeg.bdf"),
    ("PD_OFF", "sub-pd9", "sub-pd9/ses-off/eeg/sub-pd9_ses-off_task-rest_eeg.bdf"),
    ("PD_ON", "sub-pd3", "sub-pd3/ses-on/eeg/sub-pd3_ses-on_task-rest_eeg.bdf"),
    ("PD_ON", "sub-pd5", "sub-pd5/ses-on/eeg/sub-pd5_ses-on_task-rest_eeg.bdf"),
    ("PD_ON", "sub-pd9", "sub-pd9/ses-on/eeg/sub-pd9_ses-on_task-rest_eeg.bdf"),
)
FIT_RANGE = (2.0, 40.0)
CP_LABELS = ("C3", "C4", "Cz", "CP1", "CP2", "P3", "P4", "Pz", "O1", "O2", "Oz")
TEN20_BRAINSTORM = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7/T3", "T8/T4", "P7/T5", "P8/T6", "Fz", "Cz", "Pz",
)
TEN20_LABELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
)
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def _count_cohorts(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    n_pd = sum(1 for r in rows if str(r.get("participant_id", "")).startswith("sub-pd"))
    n_hc = sum(1 for r in rows if str(r.get("participant_id", "")).startswith("sub-hc"))
    return {"PD": n_pd, "HC": n_hc, "total": len(rows)}


def _preprocess_bdf_eeg(data: np.ndarray, ch_names: Sequence[str], sfreq: float) -> Tuple[np.ndarray, List[str]]:
    skip = ("EXG", "GSR", "ERG", "RESP", "PLETH", "TEMP")
    keep = [i for i, name in enumerate(ch_names) if not str(name).upper().startswith(skip)]
    sub = np.asarray(data[keep], dtype=np.float64)
    sub = sub - sub.mean(axis=1, keepdims=True)
    sos = signal.butter(4, [1.0, 45.0], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, sub, axis=1)
    filt = filt - filt.mean(axis=0, keepdims=True)
    return filt, [str(ch_names[i]) for i in keep]


def _synthetic_pd_cohort(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    fs = 256.0
    n_samp = int(60.0 * fs)
    t = np.arange(n_samp, dtype=np.float64) / fs
    f_fft = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    specs = {
        "HC": (("sub-hc1", "sub-hc2", "sub-hc4"), 1.25, 1.0),
        "PD_OFF": (("sub-pd3", "sub-pd5", "sub-pd9"), 1.44, 1.15),
        "PD_ON": (("sub-pd3", "sub-pd5", "sub-pd9"), 1.46, 1.05),
    }
    groups: Dict[str, List[Dict[str, object]]] = {}
    for label, (sids, chi_mu, beta_amp) in specs.items():
        recs: List[Dict[str, object]] = []
        for sid in sids:
            chi = chi_mu + rng.normal(0.0, 0.06)
            pink = np.maximum(f_fft, 0.5) ** (-0.5 * chi)
            data = np.zeros((len(CP_LABELS), n_samp), dtype=np.float64)
            for ci in range(len(CP_LABELS)):
                spec = pink * (rng.standard_normal(f_fft.size) + 1j * rng.standard_normal(f_fft.size))
                bg = np.fft.irfft(spec, n=n_samp)
                bg = bg / np.maximum(bg.std(), 1e-12) * 3.0
                beta = beta_amp * np.sin(2.0 * np.pi * 20.0 * t + rng.uniform(0.0, 2.0 * np.pi))
                alpha = 1.6 * np.sin(2.0 * np.pi * 10.0 * t + rng.uniform(0.0, 2.0 * np.pi))
                data[ci] = bg + alpha + beta
            recs.append({"sid": sid, "data": data, "sfreq": fs, "ch_names": list(CP_LABELS), "age": "54", "gender": "f", "mmse": "29"})
        groups[label] = recs
    return {
        "groups": groups,
        "cohort_counts": {"PD": 15, "HC": 16, "total": 31},
        "is_synthetic": True,
    }


def load_mckeown2023_dataset(
    max_seconds: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Load OpenNeuro ``ds002778`` metadata plus 3-subj/group HC and paired PD OFF/ON ``.bdf``."""
    try:
        p_tsv = neuro_io.fetch_openneuro_s3_file(DATASET_ID, "participants.tsv", subdir=SUBDIR)
        with open(p_tsv, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        meta_map = {r["participant_id"]: r for r in rows}
        groups: Dict[str, List[Dict[str, object]]] = {"HC": [], "PD_OFF": [], "PD_ON": []}
        for label, sid, rel in COHORT_FILES:
            bdf_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=SUBDIR)
            rec = neuro_io.read_bdf(bdf_path, max_seconds=max_seconds)
            data, ch_clean = _preprocess_bdf_eeg(rec["data"], rec["ch_names"], float(rec["sfreq"]))
            meta = meta_map.get(sid, {})
            groups[label].append({
                "sid": sid,
                "data": data,
                "sfreq": float(rec["sfreq"]),
                "ch_names": ch_clean,
                "age": str(meta.get("age", "n/a")),
                "gender": str(meta.get("gender", "n/a")),
                "mmse": str(meta.get("MMSE", "n/a")),
            })
        return {
            "groups": groups,
            "cohort_counts": _count_cohorts(rows),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch OpenNeuro ds002778 ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_pd_cohort(seed=seed)


def compute_pd_spectral_metrics(
    data_ch_t: np.ndarray,
    sfreq: float,
    ch_names: Sequence[str],
    target_labels: Sequence[str] = CP_LABELS,
    *,
    fit_range: Tuple[float, float] = FIT_RANGE,
) -> Dict[str, object]:
    """Compute Welch PSD, 1/f exponent/offset, raw rel_beta, and detrended periodic beta."""
    lower = [str(c).strip().lower() for c in ch_names]
    wanted = {t.lower() for t in target_labels}
    idx = [i for i, name in enumerate(lower) if name in wanted]
    if not idx:
        idx = list(range(data_ch_t.shape[0]))
    sub = np.asarray(data_ch_t[idx], dtype=np.float64)
    nperseg = int(min(4.0 * sfreq, sub.shape[1]))
    freqs, psd = spectral.compute_welch_psd(sub.T, fs=sfreq, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    det_log, slope, intercept = spectral.detrend_one_over_f(freqs, psd_mean, fit_range=fit_range)
    mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1]) & (freqs > 0.0)
    f_fit = freqs[mask]
    bp_rel = spectral.compute_bandpower(freqs, psd_mean, BANDS, relative=True)
    beta_m = (f_fit >= 13.0) & (f_fit <= 30.0)
    alpha_m = (f_fit >= 8.0) & (f_fit < 13.0)  # Half-open so 13 Hz is disjoint from beta.
    return {
        "freqs": freqs,
        "psd": psd_mean,
        "f_fit": f_fit,
        "fit_line": 10.0 ** (intercept + slope * np.log10(f_fit)),
        "periodic_log": det_log,
        "exponent": float(-slope),
        "offset": float(intercept),
        "rel_alpha": float(bp_rel["alpha"]),
        "rel_beta": float(bp_rel["beta"]),
        "rel_theta": float(bp_rel["theta"]),
        "periodic_alpha": float(np.mean(det_log[alpha_m])),
        "periodic_beta": float(np.mean(det_log[beta_m])),
    }


def _median_iqr(vals: Sequence[float]) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return float(q50), float(q25), float(q75)


def summarize_pd_group_metrics(group_recs: Dict[str, List[Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    """Compute per-group spectral medians & IQRs across mini-cohort subjects."""
    out: Dict[str, Dict[str, object]] = {}
    for grp, recs in group_recs.items():
        items = [compute_pd_spectral_metrics(r["data"], r["sfreq"], r["ch_names"]) for r in recs]
        f_fit = items[0]["f_fit"]
        psd_stack = np.stack([it["psd"][(it["freqs"] >= FIT_RANGE[0]) & (it["freqs"] <= FIT_RANGE[1])] for it in items])
        out[grp] = {
            "n": len(items),
            "items": items,
            "f_fit": f_fit,
            "psd_q50": np.median(psd_stack, axis=0),
            "psd_q25": np.percentile(psd_stack, 25.0, axis=0),
            "psd_q75": np.percentile(psd_stack, 75.0, axis=0),
            "exponent": _median_iqr([it["exponent"] for it in items]),
            "offset": _median_iqr([it["offset"] for it in items]),
            "rel_beta": _median_iqr([it["rel_beta"] for it in items]),
            "periodic_beta": _median_iqr([it["periodic_beta"] for it in items]),
        }
    return out


def build_dk68_eeg_setup() -> Dict[str, object]:
    """Load DK-68 connectome and coordinate-aligned 19-channel 10-20 EEG leadfield."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.configure()
    weights = np.array(conn.weights, dtype=np.float64)
    np.fill_diagonal(weights, 0.0)
    weights = weights / np.maximum(float(weights.max()), 1e-12)
    lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
    np.fill_diagonal(lengths, 0.0)

    c_raw = np.asarray(conn.centres, dtype=np.float64)
    c_aligned = np.column_stack([
        -(c_raw[:, 0] - c_raw[:, 0].mean()),
        c_raw[:, 1] - c_raw[:, 1].mean(),
        c_raw[:, 2] - c_raw[:, 2].mean(),
    ])
    c_nrm = c_aligned / np.maximum(np.linalg.norm(c_aligned, axis=1, keepdims=True).max(), 1e-12)

    sensors = SensorsEEG.from_file("eeg_brainstorm_65.txt")
    sensors.configure()
    s_labels = [str(lbl) for lbl in sensors.labels]
    s_idx = [s_labels.index(lbl) for lbl in TEN20_BRAINSTORM]
    s_loc = np.asarray(sensors.locations[s_idx], dtype=np.float64)
    s_ctr = s_loc - s_loc.mean(axis=0)
    s_nrm = s_ctr / np.maximum(np.linalg.norm(s_ctr, axis=1, keepdims=True).max(), 1e-12)
    dist2 = np.sum((s_nrm[:, None, :] - c_nrm[None, :, :]) ** 2, axis=-1)
    gain = 1.0 / np.maximum(dist2 + 0.08, 1e-6)
    gain = gain / gain.sum(axis=1, keepdims=True)
    gain = gain - gain.mean(axis=0, keepdims=True)
    return {
        "weights": weights,
        "lengths": lengths,
        "gain": gain,
        "sensor_locations": s_loc,
        "ch_names": list(TEN20_LABELS),
    }


def _plot_group_iqr_bars(ax: plt.Axes, emp_sum: Dict[str, Dict[str, object]], key: str, ylabel: str, title: str) -> None:
    groups = ("HC", "PD_OFF", "PD_ON")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    x = np.arange(len(groups))
    meds = [emp_sum[g][key][0] for g in groups]
    lo = [emp_sum[g][key][0] - emp_sum[g][key][1] for g in groups]
    hi = [emp_sum[g][key][2] - emp_sum[g][key][0] for g in groups]
    ax.bar(x, meds, color=colors, width=0.58, yerr=[lo, hi], capsize=3.5, alpha=0.88)
    for gi, grp in enumerate(groups):
        pts = [it[key] for it in emp_sum[grp]["items"]]
        ax.scatter(np.full(len(pts), gi), pts, color="k", s=16, zorder=4, alpha=0.7)
    ax.axhline(0.0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def plot_empirical_pd(
    emp_sum: Dict[str, Dict[str, object]],
    cohort_counts: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot mini-cohort HC vs. PD OFF vs. PD ON PSD, 1/f exponent, raw & periodic beta."""
    groups = ("HC", "PD_OFF", "PD_ON")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.2))
    n_hc, n_pd = emp_sum["HC"]["n"], emp_sum["PD_OFF"]["n"]
    fig.suptitle(
        f"McKeown et al. (2023/2024) — ds002778 Mini-Cohort (n={n_hc} HC, {n_pd} paired PD; "
        f"full pool: {cohort_counts['PD']} PD, {cohort_counts['HC']} HC)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=10.8,
        fontweight="bold",
    )
    for grp, col in zip(groups, colors):
        s = emp_sum[grp]
        axes[0].loglog(s["f_fit"], s["psd_q50"], color=col, lw=2.0, label=f"{grp} (χ={s['exponent'][0]:.2f})")
        axes[0].fill_between(s["f_fit"], s["psd_q25"], s["psd_q75"], color=col, alpha=0.14)
    axes[0].axvspan(13.0, 30.0, color="#ffb703", alpha=0.18, label="Beta (13–30 Hz)")
    axes[0].set_xticks([2, 5, 10, 20, 40])
    axes[0].xaxis.set_major_formatter(plt.ScalarFormatter())
    axes[0].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (median ± IQR)")
    axes[0].set_title("Central–Posterior Resting PSD")
    axes[0].legend(frameon=False, fontsize=7.8)
    axes[0].grid(alpha=0.3, which="both")

    _plot_group_iqr_bars(axes[1], emp_sum, "exponent", "Aperiodic 1/f exponent χ", "1/f Exponent (median ± IQR)")
    _plot_group_iqr_bars(axes[2], emp_sum, "rel_beta", "Raw relative β (13–30 Hz)", "Raw Relative Beta (1/f-confounded)")
    _plot_group_iqr_bars(axes[3], emp_sum, "periodic_beta", "Mean log10 periodic β residual", "Periodic Beta (1/f Removed)")
    fig.tight_layout()
    return fig


def plot_tvb_pd_dissociation(
    b_vals: np.ndarray,
    mu_vals: np.ndarray,
    exp_grid: np.ndarray,
    beta_grid: np.ndarray,
    per_beta_grid: np.ndarray,
    peak_f_grid: np.ndarray,
) -> plt.Figure:
    """Plot 2D TVB JansenRit (b, mu) maps: 1/f χ, raw rel_β, periodic β, and coupled slices."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.suptitle(
        "TVB JansenRit (DK-68 + 10-20 EEG, a=0.12) — Diagonal (b, μ) Co-Variation & Periodic β",
        fontsize=11.4,
        fontweight="bold",
    )
    dmu = float(mu_vals[1] - mu_vals[0]) if len(mu_vals) > 1 else 1.0
    db = float(b_vals[1] - b_vals[0]) if len(b_vals) > 1 else 1.0
    extent = [
        float(mu_vals[0]) - 0.5 * dmu,
        float(mu_vals[-1]) + 0.5 * dmu,
        float(b_vals[0]) - 0.5 * db,
        float(b_vals[-1]) + 0.5 * db,
    ]
    for ax, grid, cmap, title in [
        (axes[0, 0], exp_grid, "viridis", "Simulated 1/f Exponent χ (2–40 Hz)"),
        (axes[0, 1], beta_grid, "magma", "Simulated Raw Relative Beta (13–30 Hz)"),
        (axes[1, 0], per_beta_grid, "coolwarm", "Simulated Periodic Beta (log10, 1/f removed)"),
    ]:
        im = ax.imshow(grid, origin="lower", aspect="auto", extent=extent, cmap=cmap)
        ax.set_xlabel("Acute DA drive μ (ms⁻¹)")
        ax.set_ylabel("Chronic inh. rate b (ms⁻¹)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.85)

    ax = axes[1, 1]
    for bi, col, tag in ((0, "#e63946", "PD-slow"), (2, "#1d3557", "HC")):
        ax.plot(mu_vals, exp_grid[bi], "s-", color=col, lw=2.0, label=f"χ | {tag} b={b_vals[bi]:.3f}")
    ax.set_xlabel("Acute DA drive μ (ms⁻¹)")
    ax.set_ylabel("1/f exponent χ")
    ax2 = ax.twinx()
    ax2.plot(mu_vals, peak_f_grid[0], "^--", color="#e63946", lw=1.6, alpha=0.8, label="peak_f | b=0.040")
    ax2.plot(mu_vals, peak_f_grid[2], "^--", color="#1d3557", lw=1.6, alpha=0.8, label="peak_f | b=0.064")
    ax2.set_ylabel("Dominant peak freq (Hz)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.set_ylim(0.88, 2.08)
    ax2.set_ylim(3.0, 11.8)
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, loc="upper center", ncol=2)
    ax.set_title("Coupled χ & Peak-Freq Drift (b=0.040 is δ/θ)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
