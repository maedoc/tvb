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
"""Data loading, spectral/complexity analysis, and plotting for Ghassemkhani et al. (2025).

Paper: Ghassemkhani, K., Saroka, K. S., & Dotta, B. T. (2025). Evaluating EEG complexity
and spectral signatures in Alzheimer's disease and frontotemporal dementia: evidence for
rostrocaudal asymmetry. *npj Aging*, 11(1), 50. DOI: 10.1038/s41514-025-00243-y (CC-BY 4.0).
Dataset: OpenNeuro ``ds004504`` (Miltiadous et al., 2023, *Data* 8(6):95, CC0).
"""

from __future__ import annotations

import csv
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from tvb.analyzers import complexity, spectral
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.sensors import SensorsEEG

from . import neuro_io

DATASET_ID = "ds004504"
SUBDIR = "ghassemkhani2025"
COHORT_SUBJECTS = (
    ("HC", "sub-038"),
    ("HC", "sub-039"),
    ("HC", "sub-040"),
    ("AD", "sub-003"),
    ("AD", "sub-005"),
    ("AD", "sub-006"),
    ("FTD", "sub-067"),
    ("FTD", "sub-069"),
    ("FTD", "sub-070"),
)
TEN20_LABELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
)
TEN20_BRAINSTORM = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7/T3", "T8/T4", "P7/T5", "P8/T6", "Fz", "Cz", "Pz",
)
ANT_LABELS = ("Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz")
POST_LABELS = ("T5", "P3", "Pz", "P4", "T6", "O1", "O2")
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def _group_counts(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {"C": 0, "A": 0, "F": 0}
    for row in rows:
        grp = str(row.get("Group", "")).strip()
        if grp in counts:
            counts[grp] += 1
    return counts


def _make_synthetic_subject(
    rng: np.random.Generator,
    sid: str,
    t: np.ndarray,
    fs: float,
    pf_mu: float,
    a_amp: float,
    d_post: float,
    d_ant: float,
) -> Dict[str, object]:
    pf = pf_mu + rng.normal(0.0, 0.35)
    data = np.zeros((len(TEN20_LABELS), t.size), dtype=np.float64)
    for ci, ch in enumerate(TEN20_LABELS):
        d_w = d_ant if ch in ANT_LABELS else (d_post if ch in POST_LABELS else 1.2)
        alpha_w = a_amp * (1.4 if ch in POST_LABELS else 0.7)
        sig = alpha_w * np.sin(2.0 * np.pi * pf * t + rng.uniform(0, 2 * np.pi))
        sig += d_w * np.sin(2.0 * np.pi * 2.8 * t + rng.uniform(0, 2 * np.pi))
        data[ci] = sig + 1.4 * rng.standard_normal(t.size)
    return {
        "sid": sid, "data": data, "sfreq": fs, "ch_names": list(TEN20_LABELS),
        "age": "68", "gender": "M", "mmse": "22",
    }


def _synthetic_cohort(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    fs = 250.0
    t = np.arange(int(60.0 * fs), dtype=np.float64) / fs
    groups: Dict[str, List[Dict[str, object]]] = {"HC": [], "AD": [], "FTD": []}
    specs = {
        "HC": (("sub-038", "sub-039", "sub-040"), 9.4, 4.5, 1.0, 1.0),
        "AD": (("sub-003", "sub-005", "sub-006"), 6.8, 2.2, 2.6, 1.4),
        "FTD": (("sub-067", "sub-069", "sub-070"), 7.8, 1.8, 2.0, 2.8),
    }
    for grp, (sids, pf_mu, a_amp, d_post, d_ant) in specs.items():
        groups[grp] = [_make_synthetic_subject(rng, sid, t, fs, pf_mu, a_amp, d_post, d_ant) for sid in sids]
    return {
        "groups": groups,
        "group_counts": {"C": 29, "A": 36, "F": 23},
        "n_participants": 88,
        "is_synthetic": True,
    }


def _read_participants(path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _average_reference(data: np.ndarray) -> np.ndarray:
    centered = data - data.mean(axis=1, keepdims=True)
    return centered - centered.mean(axis=0, keepdims=True)


def load_ghassemkhani2025_dataset(
    max_seconds: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Load OpenNeuro ``ds004504`` metadata plus 3-subj/group HC, AD, and FTD ``.set`` files."""
    try:
        p_tsv = neuro_io.fetch_openneuro_s3_file(DATASET_ID, "participants.tsv", subdir=SUBDIR)
        rows = _read_participants(p_tsv)
        meta_map = {r["participant_id"]: r for r in rows}
        groups: Dict[str, List[Dict[str, object]]] = {"HC": [], "AD": [], "FTD": []}
        for grp, sid in COHORT_SUBJECTS:
            rel = f"derivatives/{sid}/eeg/{sid}_task-eyesclosed_eeg.set"
            set_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=SUBDIR)
            rec = neuro_io.read_eeglab_set(set_path, max_seconds=max_seconds)
            meta = meta_map.get(sid, {})
            groups[grp].append({
                "sid": sid,
                "data": _average_reference(np.asarray(rec["data"], dtype=np.float64)),
                "sfreq": float(rec["sfreq"]),
                "ch_names": list(rec["ch_names"]),
                "age": str(meta.get("Age", "n/a")),
                "gender": str(meta.get("Gender", "n/a")),
                "mmse": str(meta.get("MMSE", "n/a")),
            })
        return {
            "groups": groups,
            "group_counts": _group_counts(rows),
            "n_participants": len(rows),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch OpenNeuro ds004504 ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_cohort(seed=seed)


def _channel_indices(ch_names: Sequence[str], targets: Sequence[str]) -> List[int]:
    lower = [str(c).strip().lower() for c in ch_names]
    return [i for i, name in enumerate(lower) if name in {t.lower() for t in targets}]


def compute_higuchi_fd(x: np.ndarray, k_max: int = 8) -> float:
    """Delegate Higuchi fractal dimension (FD) computation to ``tvb.analyzers.complexity``."""
    return float(complexity.compute_higuchi_fd(np.asarray(x, dtype=np.float64), k_max=k_max))


def compute_region_metrics(
    data_ch_t: np.ndarray,
    sfreq: float,
    ch_names: Sequence[str],
    region_targets: Sequence[str],
    *,
    peak_band: Tuple[float, float] = (4.0, 14.0),
    lzc_max_samples: int = 1000,
) -> Dict[str, object]:
    """Compute Welch PSD, peak freq, 1/f exponent, bandpower, matched-window LZC, and HFD."""
    idx = _channel_indices(ch_names, region_targets)
    if not idx:
        raise ValueError(
            f"No matching channels found for targets {list(region_targets)!r} in {list(ch_names)!r}"
        )
    sub = np.asarray(data_ch_t[idx], dtype=np.float64)
    nperseg = int(min(4.0 * sfreq, sub.shape[1]))
    freqs, psd = spectral.compute_welch_psd(sub.T, fs=sfreq, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    peak_f = float(spectral.compute_peak_frequency(freqs, psd_mean, band=peak_band))
    _, slope, intercept = spectral.detrend_one_over_f(freqs, psd_mean, fit_range=(2.0, 40.0))
    bp = spectral.compute_bandpower(freqs, psd_mean, BANDS, relative=True)
    # Apply zero-phase anti-aliasing low-pass before decimation to ~100 Hz.
    step = max(1, int(round(sfreq / 100.0)))
    sub_aa = sub
    if step > 1 and sub.shape[1] > 18:
        cutoff = min(40.0, 0.45 * (sfreq / step))
        sos = signal.butter(4, cutoff, btype="lowpass", fs=sfreq, output="sos")
        sub_aa = signal.sosfiltfilt(sos, sub, axis=1)
    segs = [sub_aa[ci, ::step][:lzc_max_samples] for ci in range(sub_aa.shape[0])]
    lzc_vals = [float(complexity.compute_lzc(s)) for s in segs]
    hfd_vals = [float(complexity.compute_higuchi_fd(s, k_max=8)) for s in segs]
    bp_clean = {k: float(v) for k, v in bp.items()}
    slowing_ratio = (bp_clean["delta"] + bp_clean["theta"]) / max(bp_clean["alpha"] + bp_clean["beta"], 1e-12)
    return {
        "freqs": freqs,
        "psd": psd_mean,
        "peak_f_hz": peak_f,
        "exponent": float(-slope),
        "offset": float(intercept),
        "bandpower": bp_clean,
        "slowing_ratio": float(slowing_ratio),
        "lzc": float(np.mean(lzc_vals)),
        "hfd": float(np.nanmean(hfd_vals)),
    }


def summarize_group_cohorts(
    group_recs: Dict[str, List[Dict[str, object]]],
    *,
    peak_band: Tuple[float, float] = (4.0, 14.0),
) -> Dict[str, Dict[str, object]]:
    """Aggregate anterior/posterior metrics as medians & IQRs across mini-cohort subjects."""
    out: Dict[str, Dict[str, object]] = {}
    for grp, recs in group_recs.items():
        grp_out: Dict[str, object] = {"n": len(recs)}
        for reg, labels in (("Ant", ANT_LABELS), ("Post", POST_LABELS)):
            items = [compute_region_metrics(r["data"], r["sfreq"], r["ch_names"], labels, peak_band=peak_band) for r in recs]
            f_ref = items[0]["freqs"]
            mask = (f_ref >= 1.5) & (f_ref <= 35.0)
            p_stack = np.stack([np.interp(f_ref[mask], it["freqs"], it["psd"]) for it in items])
            grp_out[reg] = {
                "freqs": f_ref[mask],
                "psd_q50": np.median(p_stack, axis=0),
                "psd_q25": np.percentile(p_stack, 25.0, axis=0),
                "psd_q75": np.percentile(p_stack, 75.0, axis=0),
                "items": items,
                "slow": np.percentile([it["bandpower"]["delta"] + it["bandpower"]["theta"] for it in items], [25, 50, 75]),
                "slowing_ratio": np.percentile([it["slowing_ratio"] for it in items], [25, 50, 75]),
                "gamma": np.percentile([it["bandpower"]["gamma"] for it in items], [25, 50, 75]),
                "peak_f_hz": float(np.median([it["peak_f_hz"] for it in items])),
                "exponent": float(np.median([it["exponent"] for it in items])),
                "lzc": np.percentile([it["lzc"] for it in items], [25, 50, 75]),
                "hfd": np.percentile([it["hfd"] for it in items], [25, 50, 75]),
            }
        out[grp] = grp_out
    return out


def summarize_group_regions(
    records: Dict[str, Dict[str, object]],
    *,
    peak_band: Tuple[float, float] = (4.0, 14.0),
) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Summarize anterior and posterior spectral/complexity signatures for each group."""
    out: Dict[str, Dict[str, Dict[str, object]]] = {}
    for grp, rec in records.items():
        data = np.asarray(rec["data"], dtype=np.float64)
        sfreq = float(rec["sfreq"])
        ch = list(rec["ch_names"])
        out[grp] = {
            "Ant": compute_region_metrics(data, sfreq, ch, ANT_LABELS, peak_band=peak_band),
            "Post": compute_region_metrics(data, sfreq, ch, POST_LABELS, peak_band=peak_band),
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

    # Align DK-68 centres (x: A->P, y: R->L, z: I->S) to Brainstorm EEG frame (x: P->A, y: R->L, z: I->S)
    c_raw = np.asarray(conn.centres, dtype=np.float64)
    c_aligned = np.column_stack([
        -(c_raw[:, 0] - c_raw[:, 0].mean()),
        c_raw[:, 1] - c_raw[:, 1].mean(),
        c_raw[:, 2] - c_raw[:, 2].mean(),
    ])
    c_nrm = c_aligned / np.maximum(np.linalg.norm(c_aligned, axis=1, keepdims=True).max(), 1e-12)
    ap_axis = c_aligned[:, 0] / np.maximum(np.abs(c_aligned[:, 0]).max(), 1e-12)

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
        "ap_axis": ap_axis,
        "gain": gain,
        "sensor_locations": s_loc,
        "ch_names": list(TEN20_LABELS),
    }


def _plot_region_bars(
    ax: plt.Axes,
    summary: Dict[str, Dict[str, Dict[str, object]]],
    metric_fn,
    ylabel: str,
    title: str,
    groups: Sequence[str],
    colors: Sequence[str],
) -> None:
    x = np.array([0.0, 1.0])
    width = 0.24
    max_val = 0.0
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        vals = [metric_fn(summary[grp]["Ant"]), metric_fn(summary[grp]["Post"])]
        max_val = max(max_val, float(np.max(vals)))
        ax.bar(x + (gi - 1) * width, vals, width=width, color=col, label=grp)
    ax.set_xticks(x)
    ax.set_xticklabels(["Anterior\n(frontal)", "Posterior\n(parieto-occ.)"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, max(max_val * 1.26, 1e-6))
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=len(groups))
    ax.grid(axis="y", alpha=0.3)


def _plot_iqr_region_bars(
    ax: plt.Axes,
    emp_cohort: Dict[str, Dict[str, object]],
    key: str,
    ylabel: str,
    title: str,
    groups: Sequence[str],
    colors: Sequence[str],
) -> None:
    x = np.array([0.0, 1.0])
    width = 0.24
    max_val = 0.0
    for gi, (grp, col) in enumerate(zip(groups, colors)):
        q_ant = emp_cohort[grp]["Ant"][key]
        q_post = emp_cohort[grp]["Post"][key]
        meds = [q_ant[1], q_post[1]]
        err_lo = [q_ant[1] - q_ant[0], q_post[1] - q_post[0]]
        err_hi = [q_ant[2] - q_ant[1], q_post[2] - q_post[1]]
        max_val = max(max_val, float(max(q_ant[2], q_post[2])))
        ax.bar(x + (gi - 1) * width, meds, width=width, color=col, yerr=[err_lo, err_hi], capsize=3, label=grp)
    ax.set_xticks(x)
    ax.set_xticklabels(["Anterior\n(frontal)", "Posterior\n(parieto-occ.)"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, max(max_val * 1.24, 1e-6))
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8.0, loc="upper center", ncol=len(groups))
    ax.grid(axis="y", alpha=0.3)


def plot_empirical_ad_ftd(
    emp_cohort: Dict[str, Dict[str, object]],
    group_counts: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot mini-cohort HC vs. AD vs. FTD posterior PSD, slow-wave, LZC, and Higuchi FD."""
    groups = ("HC", "AD", "FTD")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 4.2))
    n_each = emp_cohort["HC"]["n"]
    title_counts = f"n={group_counts.get('C', 0)} HC, {group_counts.get('A', 0)} AD, {group_counts.get('F', 0)} FTD"
    fig.suptitle(
        f"Ghassemkhani et al. (2025) — ds004504 Mini-Cohort ({n_each}/grp medians ± IQR; full: {title_counts})"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=10.8,
        fontweight="bold",
    )
    for grp, col in zip(groups, colors):
        d = emp_cohort[grp]["Post"]
        axes[0].semilogy(d["freqs"], d["psd_q50"], color=col, lw=2.0, label=f"{grp} (post)")
        axes[0].fill_between(d["freqs"], d["psd_q25"], d["psd_q75"], color=col, alpha=0.14)
    axes[0].axvspan(8.0, 13.0, color="#ffb703", alpha=0.18, label="Alpha (8–13 Hz)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (median ± IQR)")
    axes[0].set_title("Posterior Eyes-Closed PSD")
    axes[0].legend(frameon=False, fontsize=7.8)
    axes[0].grid(alpha=0.3)

    _plot_iqr_region_bars(axes[1], emp_cohort, "slow", "Relative (δ + θ) power", "Regional Slow-Wave Burden", groups, colors)
    _plot_iqr_region_bars(axes[2], emp_cohort, "lzc", "Normalized LZ76 (10 s)", "Anterior vs. Posterior LZC", groups, colors)
    _plot_iqr_region_bars(axes[3], emp_cohort, "hfd", "Higuchi Fractal Dim. (k≤8)", "Anterior vs. Posterior HFD", groups, colors)
    fig.tight_layout()
    return fig


def plot_tvb_rostrocaudal_dissociation(
    sim_summary: Dict[str, Dict[str, Dict[str, object]]],
    severities: np.ndarray,
    ad_post_pf: np.ndarray,
    ad_ant_pf: np.ndarray,
    ftd_post_pf: np.ndarray,
    ftd_ant_pf: np.ndarray,
    *,
    ad_post_sem: np.ndarray | None = None,
    ad_ant_sem: np.ndarray | None = None,
    ftd_post_sem: np.ndarray | None = None,
    ftd_ant_sem: np.ndarray | None = None,
    n_seeds: int = 1,
) -> plt.Figure:
    """Plot TVB JansenRit posterior-AD vs. frontal-FTD slowing and double dissociation."""
    groups = ("HC", "AD_post", "FTD_ant")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    fig.suptitle(
        "TVB JansenRit (DK-68 + 10-20 EEG Monitor) — Posterior AD vs. Frontal FTD Slowing",
        fontsize=12.0,
        fontweight="bold",
    )
    for grp, col in zip(groups, colors):
        f = sim_summary[grp]["Post"]["freqs"]
        p = sim_summary[grp]["Post"]["psd"]
        mask = (f >= 1.5) & (f <= 35.0)
        axes[0, 0].semilogy(f[mask], p[mask], color=col, lw=2.0, label=f"{grp} (post)")
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("Simulated EEG PSD")
    axes[0, 0].set_title("Simulated Posterior EEG Spectra")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 0].grid(alpha=0.3)

    _plot_region_bars(
        axes[0, 1],
        sim_summary,
        lambda m: m["peak_f_hz"],
        "Peak frequency (Hz)",
        "Peak Frequency Dissociation",
        groups,
        colors,
    )
    _plot_region_bars(
        axes[1, 0],
        sim_summary,
        lambda m: m["lzc"],
        "Normalized LZ76 complexity",
        "Simulated Complexity Asymmetry",
        groups,
        colors,
    )
    traj_specs = (
        (ad_post_pf, ad_post_sem, "o-", "#e63946", 2.0, 1.0, "AD_post → Post ch"),
        (ad_ant_pf, ad_ant_sem, "o--", "#e63946", 1.4, 0.72, "AD_post → Ant ch"),
        (ftd_ant_pf, ftd_ant_sem, "s-", "#2a9d8f", 2.0, 1.0, "FTD_ant → Ant ch"),
        (ftd_post_pf, ftd_post_sem, "s--", "#2a9d8f", 1.4, 0.72, "FTD_ant → Post ch"),
    )
    for mu, sem, fmt, col, lw, alp, lbl in traj_specs:
        axes[1, 1].plot(severities, mu, fmt, color=col, lw=lw, alpha=alp, label=lbl)
        if sem is not None:
            axes[1, 1].fill_between(severities, mu - sem, mu + sem, color=col, alpha=0.14)
    axes[1, 1].set_xlabel("Synaptic slowing severity s")
    axes[1, 1].set_ylabel("Peak frequency (Hz)")
    title_suffix = f" (mean ± SEM, {n_seeds} seeds)" if n_seeds > 1 else ""
    axes[1, 1].set_title(f"Rostrocaudal Slowing Trajectory{title_suffix}", fontsize=10.5)
    axes[1, 1].legend(frameon=False, fontsize=8.0)
    axes[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    return fig
