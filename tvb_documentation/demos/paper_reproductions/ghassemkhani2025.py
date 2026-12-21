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
from tvb.analyzers import complexity, spectral
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.sensors import SensorsEEG

from . import neuro_io

DATASET_ID = "ds004504"
SUBDIR = "ghassemkhani2025"
EXEMPLAR_SUBJECTS = (
    ("HC", "sub-039"),
    ("AD", "sub-003"),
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
POST_LABELS = ("P3", "P4", "Pz", "O1", "O2")
BANDS = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def _group_counts(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    counts: Dict[str, int] = {"C": 0, "A": 0, "F": 0}
    for row in rows:
        grp = str(row.get("Group", "")).strip()
        if grp in counts:
            counts[grp] += 1
    return counts


def _synthetic_cohort(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    fs = 250.0
    n_samp = int(60.0 * fs)
    t = np.arange(n_samp, dtype=np.float64) / fs
    subjects: Dict[str, Dict[str, object]] = {}
    specs = {
        "HC": ("sub-039", 70, "M", 30, 9.2, 4.5, 1.0, 1.0),
        "AD": ("sub-003", 70, "M", 14, 6.4, 2.2, 2.6, 1.4),
        "FTD": ("sub-070", 67, "F", 22, 8.0, 1.6, 2.2, 2.8),
    }
    for grp, (sid, age, gender, mmse, pf, a_amp, d_post, d_ant) in specs.items():
        data = np.zeros((len(TEN20_LABELS), n_samp), dtype=np.float64)
        for ci, ch in enumerate(TEN20_LABELS):
            is_ant = ch in ANT_LABELS
            is_post = ch in POST_LABELS
            d_w = d_ant if is_ant else (d_post if is_post else 1.2)
            alpha_w = a_amp * (1.4 if is_post else 0.7)
            sig = alpha_w * np.sin(2.0 * np.pi * pf * t + rng.uniform(0, 2 * np.pi))
            sig += d_w * np.sin(2.0 * np.pi * 2.8 * t + rng.uniform(0, 2 * np.pi))
            sig += 1.4 * rng.standard_normal(n_samp)
            data[ci] = sig
        subjects[grp] = {
            "sid": sid,
            "data": data,
            "sfreq": fs,
            "ch_names": list(TEN20_LABELS),
            "age": str(age),
            "gender": gender,
            "mmse": str(mmse),
        }
    return {
        "subjects": subjects,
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
    """Load OpenNeuro ``ds004504`` metadata plus 1 HC, 1 AD, and 1 FTD ``.set`` derivative."""
    try:
        p_tsv = neuro_io.fetch_openneuro_s3_file(DATASET_ID, "participants.tsv", subdir=SUBDIR)
        rows = _read_participants(p_tsv)
        meta_map = {r["participant_id"]: r for r in rows}
        subjects: Dict[str, Dict[str, object]] = {}
        for grp, sid in EXEMPLAR_SUBJECTS:
            rel = f"derivatives/{sid}/eeg/{sid}_task-eyesclosed_eeg.set"
            set_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=SUBDIR)
            rec = neuro_io.read_eeglab_set(set_path, max_seconds=max_seconds)
            meta = meta_map.get(sid, {})
            subjects[grp] = {
                "sid": sid,
                "data": _average_reference(np.asarray(rec["data"], dtype=np.float64)),
                "sfreq": float(rec["sfreq"]),
                "ch_names": list(rec["ch_names"]),
                "age": str(meta.get("Age", "n/a")),
                "gender": str(meta.get("Gender", "n/a")),
                "mmse": str(meta.get("MMSE", "n/a")),
            }
        return {
            "subjects": subjects,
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


def compute_region_metrics(
    data_ch_t: np.ndarray,
    sfreq: float,
    ch_names: Sequence[str],
    region_targets: Sequence[str],
    *,
    peak_band: Tuple[float, float] = (4.0, 14.0),
    lzc_max_samples: int = 3000,
) -> Dict[str, object]:
    """Compute Welch PSD, peak frequency, 1/f exponent, relative bandpower, and LZC."""
    idx = _channel_indices(ch_names, region_targets)
    sub = np.asarray(data_ch_t[idx], dtype=np.float64)
    nperseg = int(min(4.0 * sfreq, sub.shape[1]))
    freqs, psd = spectral.compute_welch_psd(sub.T, fs=sfreq, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    peak_f = float(spectral.compute_peak_frequency(freqs, psd_mean, band=peak_band))
    _, slope, intercept = spectral.detrend_one_over_f(freqs, psd_mean, fit_range=(2.0, 40.0))
    bp = spectral.compute_bandpower(freqs, psd_mean, BANDS, relative=True)
    step = max(1, int(round(sfreq / 100.0)))
    lzc_vals = [float(complexity.compute_lzc(sub[ci, ::step][:lzc_max_samples])) for ci in range(sub.shape[0])]
    return {
        "freqs": freqs,
        "psd": psd_mean,
        "peak_f_hz": peak_f,
        "exponent": float(-slope),
        "offset": float(intercept),
        "bandpower": {k: float(v) for k, v in bp.items()},
        "lzc": float(np.mean(lzc_vals)),
    }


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


def plot_empirical_ad_ftd(
    emp_summary: Dict[str, Dict[str, Dict[str, object]]],
    group_counts: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical HC vs. AD vs. FTD posterior PSD, relative bandpower, and LZC."""
    groups = ("HC", "AD", "FTD")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    title_counts = f"n={group_counts.get('C', 0)} HC, {group_counts.get('A', 0)} AD, {group_counts.get('F', 0)} FTD"
    fig.suptitle(
        f"Ghassemkhani et al. (2025) — ds004504 Resting EEG Exemplars ({title_counts})"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.5,
        fontweight="bold",
    )
    for grp, col in zip(groups, colors):
        f = emp_summary[grp]["Post"]["freqs"]
        p = emp_summary[grp]["Post"]["psd"]
        mask = (f >= 1.5) & (f <= 35.0)
        axes[0].semilogy(f[mask], p[mask], color=col, lw=2.0, label=f"{grp} (post)")
    axes[0].axvspan(8.0, 13.0, color="#ffb703", alpha=0.18, label="Alpha (8–13 Hz)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (a.u./Hz)")
    axes[0].set_title("Posterior Eyes-Closed PSD")
    axes[0].legend(frameon=False, fontsize=8.0)
    axes[0].grid(alpha=0.3)

    _plot_region_bars(
        axes[1],
        emp_summary,
        lambda m: m["bandpower"]["delta"] + m["bandpower"]["theta"],
        "Relative (delta + theta) power",
        "Regional Slow-Wave Burden",
        groups,
        colors,
    )
    _plot_region_bars(
        axes[2],
        emp_summary,
        lambda m: m["lzc"],
        "Normalized LZ76 complexity",
        "Anterior vs. Posterior LZC",
        groups,
        colors,
    )
    fig.tight_layout()
    return fig


def plot_tvb_rostrocaudal_dissociation(
    sim_summary: Dict[str, Dict[str, Dict[str, object]]],
    severities: np.ndarray,
    ad_post_pf: np.ndarray,
    ad_ant_pf: np.ndarray,
    ftd_post_pf: np.ndarray,
    ftd_ant_pf: np.ndarray,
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
    axes[1, 1].plot(severities, ad_post_pf, "o-", color="#e63946", lw=2.0, label="AD_post → Post ch")
    axes[1, 1].plot(severities, ad_ant_pf, "o--", color="#e63946", lw=1.4, alpha=0.7, label="AD_post → Ant ch")
    axes[1, 1].plot(severities, ftd_ant_pf, "s-", color="#2a9d8f", lw=2.0, label="FTD_ant → Ant ch")
    axes[1, 1].plot(severities, ftd_post_pf, "s--", color="#2a9d8f", lw=1.4, alpha=0.7, label="FTD_ant → Post ch")
    axes[1, 1].set_xlabel("Synaptic slowing severity s")
    axes[1, 1].set_ylabel("Peak frequency (Hz)")
    axes[1, 1].set_title("Rostrocaudal Slowing Trajectory")
    axes[1, 1].legend(frameon=False, fontsize=8.0)
    axes[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    return fig
