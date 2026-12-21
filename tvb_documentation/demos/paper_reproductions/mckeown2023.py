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
EXEMPLAR_FILES = (
    ("HC", "sub-hc1", "sub-hc1/ses-hc/eeg/sub-hc1_ses-hc_task-rest_eeg.bdf"),
    ("PD_OFF", "sub-pd3", "sub-pd3/ses-off/eeg/sub-pd3_ses-off_task-rest_eeg.bdf"),
    ("PD_ON", "sub-pd3", "sub-pd3/ses-on/eeg/sub-pd3_ses-on_task-rest_eeg.bdf"),
)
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
        "HC": ("sub-hc1", "54", "f", "30", 1.25, 1.0),
        "PD_OFF": ("sub-pd3", "52", "f", "29", 1.42, 2.2),
        "PD_ON": ("sub-pd3", "52", "f", "29", 1.45, 1.4),
    }
    subjects: Dict[str, Dict[str, object]] = {}
    for label, (sid, age, gender, mmse, chi, beta_amp) in specs.items():
        pink = np.maximum(f_fft, 0.5) ** (-0.5 * chi)
        data = np.zeros((len(CP_LABELS), n_samp), dtype=np.float64)
        for ci in range(len(CP_LABELS)):
            spec = pink * (rng.standard_normal(f_fft.size) + 1j * rng.standard_normal(f_fft.size))
            bg = np.fft.irfft(spec, n=n_samp)
            bg = bg / np.maximum(bg.std(), 1e-12) * 3.0
            beta = beta_amp * np.sin(2.0 * np.pi * 20.0 * t + rng.uniform(0.0, 2.0 * np.pi))
            alpha = 1.6 * np.sin(2.0 * np.pi * 10.0 * t + rng.uniform(0.0, 2.0 * np.pi))
            data[ci] = bg + alpha + beta
        subjects[label] = {
            "sid": sid,
            "data": data,
            "sfreq": fs,
            "ch_names": list(CP_LABELS),
            "age": age,
            "gender": gender,
            "mmse": mmse,
        }
    return {
        "subjects": subjects,
        "cohort_counts": {"PD": 15, "HC": 16, "total": 31},
        "is_synthetic": True,
    }


def load_mckeown2023_dataset(
    max_seconds: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Load OpenNeuro ``ds002778`` metadata plus paired PD OFF/ON and matched HC ``.bdf``."""
    try:
        p_tsv = neuro_io.fetch_openneuro_s3_file(DATASET_ID, "participants.tsv", subdir=SUBDIR)
        with open(p_tsv, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        meta_map = {r["participant_id"]: r for r in rows}
        subjects: Dict[str, Dict[str, object]] = {}
        for label, sid, rel in EXEMPLAR_FILES:
            bdf_path = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=SUBDIR)
            rec = neuro_io.read_bdf(bdf_path, max_seconds=max_seconds)
            data, ch_clean = _preprocess_bdf_eeg(rec["data"], rec["ch_names"], float(rec["sfreq"]))
            meta = meta_map.get(sid, {})
            subjects[label] = {
                "sid": sid,
                "data": data,
                "sfreq": float(rec["sfreq"]),
                "ch_names": ch_clean,
                "age": str(meta.get("age", "n/a")),
                "gender": str(meta.get("gender", "n/a")),
                "mmse": str(meta.get("MMSE", "n/a")),
            }
        return {
            "subjects": subjects,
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
    fit_range: Tuple[float, float] = (2.0, 40.0),
) -> Dict[str, object]:
    """Compute Welch PSD, 1/f exponent/offset, detrended spectrum, and bandpower."""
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
    }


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


def plot_empirical_pd(
    emp_res: Dict[str, Dict[str, object]],
    cohort_counts: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical HC vs. PD OFF vs. PD ON PSD, 1/f exponent, and beta power."""
    groups = ("HC", "PD_OFF", "PD_ON")
    colors = ("#1d3557", "#e63946", "#2a9d8f")
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.suptitle(
        f"McKeown et al. (2023/2024) — ds002778 Resting PD OFF/ON Exemplars "
        f"(Cohort: {cohort_counts['PD']} PD, {cohort_counts['HC']} HC)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.0,
        fontweight="bold",
    )
    for grp, col in zip(groups, colors):
        r = emp_res[grp]
        mask = (r["freqs"] >= 2.0) & (r["freqs"] <= 40.0)
        axes[0].loglog(r["freqs"][mask], r["psd"][mask], color=col, lw=2.0, label=f"{grp} (χ={r['exponent']:.2f})")
    axes[0].axvspan(13.0, 30.0, color="#ffb703", alpha=0.18, label="Beta (13–30 Hz)")
    axes[0].set_xticks([2, 5, 10, 20, 40])
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (log scale)")
    axes[0].set_title("Central–Posterior Resting PSD")
    axes[0].legend(frameon=False, fontsize=8.0)
    axes[0].grid(alpha=0.3, which="both")

    x = np.arange(len(groups))
    exps = [emp_res[g]["exponent"] for g in groups]
    betas = [emp_res[g]["rel_beta"] for g in groups]
    axes[1].bar(x, exps, color=colors, width=0.58)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(groups)
    axes[1].set_ylabel("Aperiodic 1/f exponent χ")
    axes[1].set_title("Medication-Invariant 1/f Exponent")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, betas, color=colors, width=0.58)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(groups)
    axes[2].set_ylabel("Relative beta power (13–30 Hz)")
    axes[2].set_title("Beta Power Shift Across L-DOPA")
    axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tvb_pd_dissociation(
    b_vals: np.ndarray,
    mu_vals: np.ndarray,
    exp_grid: np.ndarray,
    beta_grid: np.ndarray,
) -> plt.Figure:
    """Plot 2D TVB JansenRit (b, mu) phase maps and orthogonal 1/f vs. beta slices."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.suptitle(
        "TVB JansenRit (DK-68 + 10-20 EEG) — Chronic E/I Remodeling vs. Acute DA Gain",
        fontsize=11.4,
        fontweight="bold",
    )
    extent = [float(mu_vals[0]), float(mu_vals[-1]), float(b_vals[0]), float(b_vals[-1])]
    im0 = axes[0].imshow(exp_grid, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    axes[0].set_xlabel("Acute DA drive μ (mV)")
    axes[0].set_ylabel("Chronic inh. rate b (ms⁻¹)")
    axes[0].set_title("Simulated 1/f Exponent χ")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(beta_grid, origin="lower", aspect="auto", extent=extent, cmap="magma")
    axes[1].set_xlabel("Acute DA drive μ (mV)")
    axes[1].set_ylabel("Chronic inh. rate b (ms⁻¹)")
    axes[1].set_title("Simulated Relative Beta Power")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    for bi, col in ((0, "#e63946"), (2, "#1d3557"), (len(b_vals) - 1, "#2a9d8f")):
        axes[2].plot(mu_vals, beta_grid[bi], "o-", color=col, lw=2.0, label=f"β | b={b_vals[bi]:.3f}")
    axes[2].set_xlabel("Acute DA drive μ (mV)")
    axes[2].set_ylabel("Relative beta power (13–30 Hz)")
    b_max = max(float(beta_grid[[0, 2, len(b_vals) - 1]].max()), 1e-6)
    axes[2].set_ylim(0.0, b_max * 1.42)
    ax2 = axes[2].twinx()
    ax2.plot(mu_vals, exp_grid[0], "s--", color="#e63946", lw=1.5, alpha=0.75, label="χ | PD b=0.040")
    ax2.plot(mu_vals, exp_grid[2], "s--", color="#1d3557", lw=1.5, alpha=0.75, label="χ | HC b=0.064")
    ax2.set_ylabel("1/f exponent χ")
    c_min = float(exp_grid[[0, 2]].min())
    c_max = float(exp_grid[[0, 2]].max())
    c_span = max(c_max - c_min, 0.2)
    ax2.set_ylim(c_min - 0.15 * c_span, c_max + 0.55 * c_span)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].set_title("Low-b Stable χ vs. DA-Sensitive β & HC χ")
    axes[2].legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, loc="upper center", ncol=2)
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig
