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
EXEMPLARS = (
    ("Young", "sub-010003"),
    ("Young", "sub-010017"),
    ("Young", "sub-010022"),
    ("Older", "sub-010002"),
    ("Older", "sub-010004"),
    ("Older", "sub-010006"),
)
POST_LABELS = ("O1", "O2", "Oz", "PO3", "PO4", "POz", "P3", "P4", "Pz")
TEN20_BRAINSTORM = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T7/T3", "T8/T4", "P7/T5", "P8/T6", "Fz", "Cz", "Pz",
)
TEN20_LABELS = (
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
)


def _summarize_meta_ages(rows: Sequence[Dict[str, str]]) -> Dict[str, object]:
    young, older = 0, 0
    y_edu: Dict[str, int] = {}
    o_edu: Dict[str, int] = {}
    for row in rows:
        age = str(row.get("Age", "")).strip()
        edu = str(row.get("Education", "")).strip() or "n/a"
        if edu == "Gymansium":
            edu = "Gymnasium"
        if age in ("20-25", "25-30", "30-35", "35-40"):
            young += 1
            y_edu[edu] = y_edu.get(edu, 0) + 1
        elif age in ("55-60", "60-65", "65-70", "70-75", "75-80"):
            older += 1
            o_edu[edu] = o_edu.get(edu, 0) + 1
    return {"young": young, "older": older, "total": len(rows), "young_edu": y_edu, "older_edu": o_edu}


def _synthetic_lemon(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    fs = 250.0
    n_samp = int(60.0 * fs)
    t = np.arange(n_samp, dtype=np.float64) / fs
    freqs_fft = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    groups: Dict[str, List[Dict[str, object]]] = {"Young": [], "Older": []}
    specs = {
        "Young": (("sub-010003", "sub-010017", "sub-010022"), "20-25", 10.1, 1.85, 5.0),
        "Older": (("sub-010002", "sub-010004", "sub-010006"), "65-70", 9.0, 1.15, 2.8),
    }
    for label, (sids, age, iapf_mu, chi_mu, a_amp) in specs.items():
        for sid in sids:
            chi = chi_mu + rng.normal(0.0, 0.08)
            iapf = iapf_mu + rng.normal(0.0, 0.25)
            data = np.zeros((len(POST_LABELS), n_samp), dtype=np.float64)
            pink = np.maximum(freqs_fft, 0.5) ** (-0.5 * chi)
            for ci in range(len(POST_LABELS)):
                spec = pink * (rng.standard_normal(freqs_fft.size) + 1j * rng.standard_normal(freqs_fft.size))
                bg = np.fft.irfft(spec, n=n_samp)
                bg = bg / np.maximum(bg.std(), 1e-12) * (2.5 if label == "Young" else 1.2)
                alpha = a_amp * np.sin(2.0 * np.pi * iapf * t + rng.uniform(0.0, 2.0 * np.pi))
                data[ci] = bg + alpha
            groups[label].append({"sid": sid, "data": data, "sfreq": fs, "ch_names": list(POST_LABELS), "age": age, "education": "n/a"})
    return {
        "groups": groups,
        "meta_summary": {"young": 153, "older": 74, "total": 227, "young_edu": {}, "older_edu": {}},
        "is_synthetic": True,
    }


def _average_reference(data: np.ndarray) -> np.ndarray:
    centered = data - data.mean(axis=1, keepdims=True)
    return centered - centered.mean(axis=0, keepdims=True)


def load_montemurro2024_dataset(
    max_seconds: float = 60.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Load LEMON metadata CSV plus 3 young and 3 older eyes-closed ``.set/.fdt`` recordings."""
    ldir = data_utils.cache_dir(SUBDIR)
    try:
        meta_path = data_utils.ensure_file(LEMON_META_URL, ldir / "META_LEMON.csv")
        with open(meta_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        meta_map = {str(r.get("ID", "")).strip(): r for r in rows}
        groups: Dict[str, List[Dict[str, object]]] = {"Young": [], "Older": []}
        for label, sid in EXEMPLARS:
            sp = data_utils.ensure_file(f"{LEMON_EEG_BASE}/{sid}_EC.set", ldir / f"{sid}_EC.set")
            data_utils.ensure_file(f"{LEMON_EEG_BASE}/{sid}_EC.fdt", ldir / f"{sid}_EC.fdt")
            rec = neuro_io.read_eeglab_set(sp, max_seconds=max_seconds)
            meta = meta_map.get(sid, {})
            groups[label].append({
                "sid": sid,
                "data": _average_reference(np.asarray(rec["data"], dtype=np.float64)),
                "sfreq": float(rec["sfreq"]),
                "ch_names": list(rec["ch_names"]),
                "age": str(meta.get("Age", "n/a")),
                "education": str(meta.get("Education", "n/a")),
                "gender": str(meta.get("Gender_ 1=female_2=male", "n/a")),
            })
        return {
            "groups": groups,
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
    fit_range: Tuple[float, float] = (5.0, 40.0),
    alpha_band: Tuple[float, float] = (3.0, 15.0),
    exclude_bands: Sequence[Tuple[float, float]] | None = ((7.0, 13.0), (13.0, 28.0)),
    peak_z: float = 1.0,
) -> Dict[str, object]:
    """Extract Welch PSD, peak/beta-masked 1/f exponent/offset/R² via ``spectral.detrend_one_over_f``, and IAPF.

    Uses ``fit_range=(5.0, 40.0)``, ``exclude_bands=((7.0, 13.0), (13.0, 28.0))``, and
    iterative peak masking ``peak_z=1.0`` by default so neither alpha nor the Older-group
    beta bump (15–25 Hz) biases the aperiodic ``1/f`` slope. Also reports a ``(3.0, 40.0) Hz``
    range sensitivity fit.
    """
    lower = [str(c).strip().lower() for c in ch_names]
    wanted = {t.lower() for t in target_labels}
    idx = [i for i, name in enumerate(lower) if name in wanted]
    sub = np.asarray(data_ch_t[idx], dtype=np.float64)
    nperseg = int(min(4.0 * sfreq, sub.shape[1]))
    freqs, psd = spectral.compute_welch_psd(sub.T, fs=sfreq, nperseg=nperseg, axis=0)
    psd_mean = psd.mean(axis=1)
    _, slope_raw, _ = spectral.detrend_one_over_f(freqs, psd_mean, fit_range=fit_range)
    _, slope, intercept, info = spectral.detrend_one_over_f(
        freqs,
        psd_mean,
        fit_range=fit_range,
        exclude_bands=list(exclude_bands) if exclude_bands else None,
        peak_z=peak_z,
        return_info=True,
    )
    _, slope_wide, _, info_wide = spectral.detrend_one_over_f(
        freqs,
        psd_mean,
        fit_range=(3.0, 40.0),
        exclude_bands=list(exclude_bands) if exclude_bands else None,
        peak_z=peak_z,
        return_info=True,
    )
    f_fit = np.asarray(info["freqs"], dtype=np.float64)
    periodic = np.asarray(info["periodic"], dtype=np.float64)
    fit_line = 10.0 ** np.asarray(info["aperiodic_log10"], dtype=np.float64)
    iapf_raw = float(spectral.compute_peak_frequency(freqs, psd_mean, band=alpha_band))
    iapf_per = float(spectral.compute_peak_frequency(f_fit, periodic, band=alpha_band))
    return {
        "freqs": freqs,
        "psd": psd_mean,
        "f_fit": f_fit,
        "periodic": periodic,
        "fit_line": fit_line,
        "exponent": float(-slope),
        "exponent_tvb_raw": float(-slope_raw),
        "exponent_3_40": float(-slope_wide),
        "fit_r2_3_40": float(info_wide["r2"]),
        "offset": float(intercept),
        "fit_r2": float(info["r2"]),
        "iapf_raw": iapf_raw,
        "iapf_periodic": iapf_per,
        "n_channels": len(idx),
    }


def summarize_lemon_groups(group_recs: Dict[str, List[Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    """Aggregate Young and Older LEMON mini-cohort spectra as medians & IQRs."""
    out: Dict[str, Dict[str, object]] = {}
    for grp, recs in group_recs.items():
        items = [analyze_aperiodic_and_alpha(r["data"], r["sfreq"], r["ch_names"]) for r in recs]
        f_fit = items[0]["f_fit"]
        f_lo, f_hi = float(f_fit[0]), float(f_fit[-1])
        p_stack = np.stack([np.interp(f_fit, it["freqs"], it["psd"]) for it in items])
        per_stack = np.stack([np.log10(np.maximum(np.interp(f_fit, it["f_fit"], it["periodic"]), 1e-30)) for it in items])
        fit_stack = np.stack([np.interp(f_fit, it["f_fit"], it["fit_line"]) for it in items])
        out[grp] = {
            "n": len(items),
            "items": items,
            "f_fit": f_fit,
            "psd_q50": np.median(p_stack, axis=0),
            "psd_q25": np.percentile(p_stack, 25.0, axis=0),
            "psd_q75": np.percentile(p_stack, 75.0, axis=0),
            "fit_q50": np.median(fit_stack, axis=0),
            "per_q50": np.median(per_stack, axis=0),
            "exponent": np.percentile([it["exponent"] for it in items], [25, 50, 75]),
            "exponent_3_40": np.percentile([it["exponent_3_40"] for it in items], [25, 50, 75]),
            "offset": np.percentile([it["offset"] for it in items], [25, 50, 75]),
            "fit_r2": float(np.median([it["fit_r2"] for it in items])),
            "fit_r2_3_40": float(np.median([it["fit_r2_3_40"] for it in items])),
            "iapf_periodic": np.percentile([it["iapf_periodic"] for it in items], [25, 50, 75]),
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


def plot_empirical_lemon(
    emp_sum: Dict[str, Dict[str, object]],
    meta_summary: Dict[str, int],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot Young vs. Older mini-cohort log-log PSD with α-excluded 1/f fits, periodic peak, & bars."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    n_y, n_o = emp_sum["Young"]["n"], emp_sum["Older"]["n"]
    fig.suptitle(
        f"Montemurro et al. (2024) — LEMON Aging Mini-Cohort (n={n_y} Young, {n_o} Older; "
        f"full: {meta_summary['young']}/{meta_summary['older']})"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.0,
        fontweight="bold",
    )
    colors = {"Young": "#1d3557", "Older": "#e63946"}
    for grp, col in colors.items():
        r = emp_sum[grp]
        axes[0].loglog(r["f_fit"], r["psd_q50"], color=col, lw=2.0, label=f"{grp} median")
        axes[0].fill_between(r["f_fit"], r["psd_q25"], r["psd_q75"], color=col, alpha=0.14)
        axes[0].loglog(
            r["f_fit"], r["fit_q50"], color=col, ls="--", lw=1.4,
            label=f"1/f χ={r['exponent'][1]:.2f} (R²={r['fit_r2']:.2f})",
        )
        axes[1].plot(
            r["f_fit"], r["per_q50"], color=col, lw=2.0,
            label=f"{grp}: med IAPF={r['iapf_periodic'][1]:.2f} Hz",
        )
    axes[0].set_xticks([5, 10, 20, 40])
    axes[0].xaxis.set_major_formatter(plt.ScalarFormatter())
    axes[0].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD (median ± IQR)")
    axes[0].set_title("Posterior PSD & α/β-Masked 1/f Fit (5–40 Hz)")
    axes[0].legend(frameon=False, fontsize=7.4)
    axes[0].grid(alpha=0.3, which="both")

    axes[1].axvspan(8.0, 12.0, color="#ffb703", alpha=0.20)
    axes[1].axhline(0.0, color="k", ls=":", lw=0.9)
    axes[1].set_xlim(5.0, 35.0)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Detrended log10 PSD")
    axes[1].set_title("Periodic Component (1/f Removed)")
    axes[1].legend(frameon=False, fontsize=8.0)
    axes[1].grid(alpha=0.3)

    x = np.array([0.0, 1.0])
    w = 0.34
    for offset_x, key, col, lbl in ((-0.5 * w, "exponent", "#1d3557", "1/f exponent χ"), (0.5 * w, "offset", "#457b9d", "1/f offset")):
        qs = [emp_sum["Young"][key], emp_sum["Older"][key]]
        meds = [q[1] for q in qs]
        lo = [q[1] - q[0] for q in qs]
        hi = [q[2] - q[1] for q in qs]
        axes[2].bar(x + offset_x, meds, width=w, color=col, yerr=[lo, hi], capsize=3, label=lbl)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["Young\n(20–25 yr)", "Older\n(65–70 yr)"])
    axes[2].set_ylabel("Aperiodic parameter (median ± IQR)")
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
    cv_iapf_strong: np.ndarray | None = None,
    cv_exp_strong: np.ndarray | None = None,
) -> plt.Figure:
    """Plot 2D JansenRit (b, B) 1/f exponent + IAPF maps and weak vs strong-coupling cv control."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
    fig.suptitle(
        "TVB JansenRit (DK-68 + 10-20 EEG) — Aging 1/f Flattening & Alpha Slowing Manifold",
        fontsize=11.5,
        fontweight="bold",
    )
    dB = float(np.median(np.diff(B_vals))) if len(B_vals) > 1 else 1.0
    db = float(np.median(np.diff(b_vals))) if len(b_vals) > 1 else 1.0
    extent = [
        float(B_vals[0]) - 0.5 * dB,
        float(B_vals[-1]) + 0.5 * dB,
        float(b_vals[0]) - 0.5 * db,
        float(b_vals[-1]) + 0.5 * db,
    ]
    im0 = axes[0].imshow(exp_grid, origin="lower", aspect="auto", extent=extent, cmap="viridis")
    axes[0].set_xticks(B_vals)
    axes[0].set_yticks(b_vals)
    axes[0].set_xlabel("Inhibitory gain B (mV)  [↓ B ⇒ ↑ E/I]")
    axes[0].set_ylabel("Inhibitory rate b (ms⁻¹)  [↓ b ⇒ slower IPSP]")
    axes[0].set_title("Aperiodic 1/f Exponent χ")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)

    im1 = axes[1].imshow(iapf_grid, origin="lower", aspect="auto", extent=extent, cmap="magma")
    axes[1].set_xticks(B_vals)
    axes[1].set_yticks(b_vals)
    axes[1].set_xlabel("Inhibitory gain B (mV)  [↓ B ⇒ ↑ E/I]")
    axes[1].set_ylabel("Inhibitory rate b (ms⁻¹)")
    axes[1].set_title("Peak Freq. IAPF (Hz, 3–15 Hz band)")
    fig.colorbar(im1, ax=axes[1], shrink=0.85)

    axes[2].plot(cv_vals, cv_iapf, "o-", color="#e63946", lw=2.0, label="IAPF (a=0.45)")
    if cv_iapf_strong is not None:
        axes[2].plot(cv_vals, cv_iapf_strong, "^-", color="#d97706", lw=2.0, label="IAPF (a=10.0)")
    axes[2].set_xlabel("Axonal conduction velocity v (m/s)")
    axes[2].set_ylabel("IAPF (Hz)", color="#e63946")
    y_all_iapf = np.concatenate([cv_iapf, cv_iapf_strong]) if cv_iapf_strong is not None else cv_iapf
    axes[2].set_ylim(min(3.5, float(y_all_iapf.min()) - 0.8), max(12.0, float(y_all_iapf.max()) + 1.0))
    axes[2].ticklabel_format(axis="y", useOffset=False)
    axes[2].tick_params(axis="y", labelcolor="#e63946")
    ax2 = axes[2].twinx()
    ax2.plot(cv_vals, cv_exp, "s--", color="#1d3557", lw=1.7, label="χ (a=0.45)")
    if cv_exp_strong is not None:
        ax2.plot(cv_vals, cv_exp_strong, "d--", color="#0ea5e9", lw=1.7, label="χ (a=10.0)")
    ax2.set_ylabel("1/f exponent χ", color="#1d3557")
    y_all_exp = np.concatenate([cv_exp, cv_exp_strong]) if cv_exp_strong is not None else cv_exp
    ax2.set_ylim(min(0.8, float(y_all_exp.min()) - 0.3), max(2.6, float(y_all_exp.max()) + 0.4))
    ax2.ticklabel_format(axis="y", useOffset=False)
    ax2.tick_params(axis="y", labelcolor="#1d3557")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, loc="best", frameon=True, framealpha=0.85, fontsize=6.8)
    axes[2].set_title("Conduction Velocity: Weak vs Strong")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig
