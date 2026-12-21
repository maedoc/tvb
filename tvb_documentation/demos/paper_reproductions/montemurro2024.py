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
"""Data loading, aperiodic/alpha analysis, and plotting for Montemurro et al. (2024).

Paper: Montemurro, S., Borek, D., Marinazzo, D., Zago, S., Masina, F., Napoli, E.,
Filippini, N., & Arcara, G. (2024). Aperiodic component of EEG power spectrum and
cognitive performance are modulated by education in aging. *Scientific Reports*,
14(1), 15111. DOI: 10.1038/s41598-024-66049-2 (CC-BY 4.0).
Data: MPI-Leipzig Mind-Brain-Body (LEMON) open EEG via GWDG HTTPS
(Babayan et al., 2019, *Scientific Data* 6:180308).
"""

from __future__ import annotations

import csv
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import spectral
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.sensors import SensorsEEG

from . import data_utils, neuro_io

SUBDIR = "montemurro2024"
LEMON_EEG_BASE = (
    "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
    "EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed"
)
LEMON_META_URL = (
    "https://ftp.gwdg.de/pub/misc/MPI-Leipzig_Mind-Brain-Body-LEMON/"
    "Behavioural_Data_MPILMBB_LEMON/"
    "META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv"
)
EXEMPLARS = (("Young", "sub-010003"), ("Older", "sub-010002"))
POST_LABELS = ("O1", "O2", "Oz", "PO3", "PO4", "POz", "P3", "P4", "Pz")
TEN20_BRAINSTORM = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7/T3", "T8/T4", "P7/T5", "P8/T6", "Fz", "Cz", "Pz",
)
TEN20_LABELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
)


def _summarize_meta_ages(rows: Sequence[Dict[str, str]]) -> Dict[str, int]:
    young, older = 0, 0
    for row in rows:
        age = str(row.get("Age", "")).strip()
        if age in ("20-25", "25-30", "30-35", "35-40"):
            young += 1
        elif age in ("55-60", "60-65", "65-70", "70-75", "75-80"):
            older += 1
    return {"young": young, "older": older, "total": len(rows)}


def _synthetic_lemon(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    fs = 250.0
    n_samp = int(60.0 * fs)
    t = np.arange(n_samp, dtype=np.float64) / fs
    freqs_fft = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    subjects: Dict[str, Dict[str, object]] = {}
    specs = {
        "Young": ("sub-010003", "20-25", "Gymnasium", 10.1, 1.95, 5.0),
        "Older": ("sub-010002", "65-70", "Realschule", 8.9, 1.15, 2.8),
    }
    for label, (sid, age, edu, iapf, chi, a_amp) in specs.items():
        data = np.zeros((len(POST_LABELS), n_samp), dtype=np.float64)
        pink = (np.maximum(freqs_fft, 0.5)) ** (-0.5 * chi)
        for ci in range(len(POST_LABELS)):
            spec = pink * (rng.standard_normal(freqs_fft.size) + 1j * rng.standard_normal(freqs_fft.size))
            bg = np.fft.irfft(spec, n=n_samp)
            bg = bg / np.maximum(bg.std(), 1e-12) * (2.5 if label == "Young" else 1.2)
            alpha = a_amp * np.sin(2.0 * np.pi * iapf * t + rng.uniform(0.0, 2.0 * np.pi))
            data[ci] = bg + alpha
        subjects[label] = {
            "sid": sid,
            "data": data,
            "sfreq": fs,
            "ch_names": list(POST_LABELS),
            "age": age,
            "education": edu,
        }
    return {
        "subjects": subjects,
        "meta_summary": {"young": 153, "older": 74, "total": 227},
        "is_synthetic": True,
    }


def _average_reference(data: np.ndarray) -> np.ndarray:
    centered = data - data.mean(axis=1, keepdims=True)
    return centered - centered.mean(axis=0, keepdims=True)


def load_montemurro2024_dataset(
    max_seconds: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Load LEMON metadata CSV plus 1 young and 1 older eyes-closed ``.set/.fdt`` pair."""
    ldir = data_utils.cache_dir(SUBDIR)
    try:
        meta_path = data_utils.ensure_file(LEMON_META_URL, ldir / "META_LEMON.csv")
        with open(meta_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        meta_map = {str(r.get("ID", "")).strip(): r for r in rows}
        subjects: Dict[str, Dict[str, object]] = {}
        for label, sid in EXEMPLARS:
            sp = data_utils.ensure_file(f"{LEMON_EEG_BASE}/{sid}_EC.set", ldir / f"{sid}_EC.set")
            data_utils.ensure_file(f"{LEMON_EEG_BASE}/{sid}_EC.fdt", ldir / f"{sid}_EC.fdt")
            rec = neuro_io.read_eeglab_set(sp, max_seconds=max_seconds)
            meta = meta_map.get(sid, {})
            subjects[label] = {
                "sid": sid,
                "data": _average_reference(np.asarray(rec["data"], dtype=np.float64)),
                "sfreq": float(rec["sfreq"]),
                "ch_names": list(rec["ch_names"]),
                "age": str(meta.get("Age", "n/a")),
                "education": str(meta.get("Education", "n/a")),
            }
        return {
            "subjects": subjects,
            "meta_summary": _summarize_meta_ages(rows),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch LEMON EEG from GWDG ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_lemon(seed=seed)


def analyze_aperiodic_and_alpha(
    data_ch_t: np.ndarray,
    sfreq: float,
    ch_names: Sequence[str],
    target_labels: Sequence[str] = POST_LABELS,
    *,
    fit_range: Tuple[float, float] = (2.0, 40.0),
    alpha_band: Tuple[float, float] = (6.0, 14.0),
) -> Dict[str, object]:
    """Extract Welch PSD, 1/f exponent/offset, detrended periodic spectrum, and IAPF."""
    lower = [str(c).strip().lower() for c in ch_names]
    wanted = {t.lower() for t in target_labels}
    idx = [i for i, name in enumerate(lower) if name in wanted]
    sub = np.asarray(data_ch_t[idx], dtype=np.float64)
    nperseg = int(min(4.0 * sfreq, sub.shape[1]))
    freqs, psd = spectral.compute_welch_psd(sub.T, fs=sfreq, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    det_log, slope, intercept = spectral.detrend_one_over_f(freqs, psd_mean, fit_range=fit_range)
    mask = (freqs >= fit_range[0]) & (freqs <= fit_range[1]) & (freqs > 0.0)
    f_fit = freqs[mask]
    periodic = 10.0 ** det_log
    iapf_raw = float(spectral.compute_peak_frequency(freqs, psd_mean, band=alpha_band))
    iapf_per = float(spectral.compute_peak_frequency(f_fit, periodic, band=alpha_band))
    return {
        "freqs": freqs,
        "psd": psd_mean,
        "f_fit": f_fit,
        "periodic": periodic,
        "fit_line": 10.0 ** (intercept + slope * np.log10(f_fit)),
        "exponent": float(-slope),
        "offset": float(intercept),
        "iapf_raw": iapf_raw,
        "iapf_periodic": iapf_per,
        "n_channels": len(idx),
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


def plot_empirical_lemon(
    emp_res: Dict[str, Dict[str, object]],
    subjects: Dict[str, Dict[str, object]],
    meta_summary: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot Young vs. Older log-log PSD with 1/f fits, periodic spectrum, and parameter bars."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.suptitle(
        f"Montemurro et al. (2024) — LEMON Aging EEG Exemplars "
        f"(Cohort: {meta_summary['young']} Young, {meta_summary['older']} Older)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.2,
        fontweight="bold",
    )
    colors = {"Young": "#1d3557", "Older": "#e63946"}
    for grp, col in colors.items():
        r = emp_res[grp]
        age = subjects[grp]["age"]
        axes[0].loglog(r["f_fit"], r["psd"][(r["freqs"] >= 2.0) & (r["freqs"] <= 40.0)], color=col, lw=2.0, label=f"{grp} ({age} yr)")
        axes[0].loglog(r["f_fit"], r["fit_line"], color=col, ls="--", lw=1.4, label=f"1/f χ={r['exponent']:.2f}")
        axes[1].plot(r["f_fit"], np.log10(r["periodic"]), color=col, lw=2.0, label=f"{grp}: IAPF={r['iapf_periodic']:.2f} Hz")
    axes[0].set_xticks([2, 5, 10, 20, 40])
    axes[0].get_xaxis().set_major_formatter(plt.ScalarFormatter())
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (log scale)")
    axes[0].set_title("Log–Log Posterior PSD & 1/f Fit")
    axes[0].legend(frameon=False, fontsize=7.6)
    axes[0].grid(alpha=0.3, which="both")

    axes[1].axvspan(8.0, 12.0, color="#ffb703", alpha=0.20)
    axes[1].axhline(0.0, color="k", ls=":", lw=0.9)
    axes[1].set_xlim(2.0, 35.0)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Detrended log10 PSD")
    axes[1].set_title("Periodic Component (1/f Removed)")
    axes[1].legend(frameon=False, fontsize=8.0)
    axes[1].grid(alpha=0.3)

    x = np.array([0.0, 1.0])
    w = 0.34
    exps = [emp_res["Young"]["exponent"], emp_res["Older"]["exponent"]]
    offs = [emp_res["Young"]["offset"], emp_res["Older"]["offset"]]
    axes[2].bar(x - 0.5 * w, exps, width=w, color="#1d3557", label="1/f exponent χ")
    axes[2].bar(x + 0.5 * w, offs, width=w, color="#457b9d", label="1/f offset")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"Young\n({subjects['Young']['age']})", f"Older\n({subjects['Older']['age']})"])
    axes[2].set_ylabel("Aperiodic parameter value")
    axes[2].set_title("Empirical 1/f Flattening in Aging")
    axes[2].legend(frameon=False, fontsize=8.0)
    axes[2].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_tvb_aging_manifold(
    b_vals: np.ndarray,
    B_vals: np.ndarray,
    exp_grid: np.ndarray,
    iapf_grid: np.ndarray,
    cv_vals: np.ndarray,
    cv_iapf: np.ndarray,
    cv_exp: np.ndarray,
) -> plt.Figure:
    """Plot 2D JansenRit (b, B) 1/f exponent + IAPF maps and conduction-velocity control."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.suptitle(
        "TVB JansenRit (DK-68 + 10-20 EEG) — Aging 1/f Flattening & Alpha Slowing Manifold",
        fontsize=11.5,
        fontweight="bold",
    )
    extent = [float(B_vals[0]), float(B_vals[-1]), float(b_vals[0]), float(b_vals[-1])]
    im0 = axes[0].imshow(exp_grid, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    axes[0].set_xlabel("Inhibitory gain B (mV)  [↓ B ⇒ ↑ E/I]")
    axes[0].set_ylabel("Inhibitory rate b (ms⁻¹)  [↓ b ⇒ slower IPSP]")
    axes[0].set_title("Aperiodic 1/f Exponent χ")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(iapf_grid, origin="lower", aspect="auto", extent=extent, cmap="magma")
    axes[1].set_xlabel("Inhibitory gain B (mV)  [↓ B ⇒ ↑ E/I]")
    axes[1].set_ylabel("Inhibitory rate b (ms⁻¹)")
    axes[1].set_title("Posterior Peak Freq. IAPF (Hz)")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    axes[2].plot(cv_vals, cv_iapf, "o-", color="#e63946", lw=2.0, label="IAPF (Hz)")
    axes[2].set_xlabel("Axonal conduction velocity v (m/s)")
    axes[2].set_ylabel("IAPF (Hz)", color="#e63946")
    axes[2].set_ylim(5.0, 11.5)
    axes[2].ticklabel_format(axis="y", useOffset=False)
    axes[2].tick_params(axis="y", labelcolor="#e63946")
    ax2 = axes[2].twinx()
    ax2.plot(cv_vals, cv_exp, "s--", color="#1d3557", lw=1.8, label="1/f χ")
    ax2.set_ylabel("1/f exponent χ", color="#1d3557")
    ax2.set_ylim(1.0, 2.0)
    ax2.ticklabel_format(axis="y", useOffset=False)
    ax2.tick_params(axis="y", labelcolor="#1d3557")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8.0)
    axes[2].set_title("Conduction-Velocity Sensitivity")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig
