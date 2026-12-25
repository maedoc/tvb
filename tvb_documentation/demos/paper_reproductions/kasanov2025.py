# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, EEG/behavioral analysis, and plotting for Kasanov et al. (2025).

Paper: Kasanov, D., Dorogina, O., Mushtaq, F., & Pavlov, Y. G. (2025).
Theta Transcranial Alternating Current Stimulation Is Not Effective in Improving
Working Memory Performance. *Journal of Cognitive Neuroscience*, 37(3), 641–656.
DOI: 10.1162/jocn_a_02269 (bioRxiv preprint 10.1101/2024.03.20.585954, CC-BY 4.0).
NOTE: Publisher license is unlisted — no manuscript figures are reproduced or embedded.
Data: OpenNeuro ``ds005034`` (CC0 1.0) & OSF ``v2qwc`` (``Exp1_behData.csv``).
"""

from __future__ import annotations

import csv
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt
from tvb.analyzers.spectral import compute_bandpower, compute_welch_psd

from . import data_utils, neuro_io

CACHE_SUBDIR = "kasanov2025"
DATASET_ID = "ds005034"
OSF_EXP1_BEH_URL = "https://osf.io/download/7a2dh/"
PARTICIPANTS_URL = f"{neuro_io.OPENNEURO_S3_BASE}/{DATASET_ID}/participants.tsv"
WM_CONDITIONS: Tuple[str, ...] = (
    "Retention_4",
    "Retention_6",
    "Backward_4",
    "Backward_6",
    "Manipulation_4",
    "Manipulation_6",
)
EEG_BANDS: Dict[str, Tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def _parse_beh_rows(csv_path) -> List[Dict[str, str]]:
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        return [row for row in reader if (row.get("participant_id") or "").strip()]


def _synthetic_behavior(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_subj = 31
    base_acc = np.array([95.0, 84.0, 92.0, 77.0, 80.0, 63.0])
    sham_acc = np.clip(base_acc[None, :] + rng.normal(0.0, 7.0, size=(n_subj, 6)), 40.0, 100.0)
    verum_acc = np.clip(sham_acc + rng.normal(-1.2, 6.0, size=(n_subj, 6)), 40.0, 100.0)
    base_dp = np.array([2.9, 2.1, 2.7, 1.7, 1.9, 0.8])
    sham_dp = base_dp[None, :] + rng.normal(0.0, 0.5, size=(n_subj, 6))
    verum_dp = sham_dp + rng.normal(-0.08, 0.4, size=(n_subj, 6))
    base_rt = np.array([1.25, 1.57, 1.41, 1.82, 1.74, 2.18])
    sham_rt = np.maximum(0.4, base_rt[None, :] + rng.normal(0.0, 0.25, size=(n_subj, 6)))
    verum_rt = np.maximum(0.4, sham_rt + rng.normal(-0.01, 0.15, size=(n_subj, 6)))
    return {
        "n_subjects": n_subj,
        "conditions": list(WM_CONDITIONS),
        "accuracy": (sham_acc, verum_acc),
        "dprime": (sham_dp, verum_dp),
        "RT": (sham_rt, verum_rt),
        "source": "synthetic-fallback",
        "is_synthetic": True,
    }


def _extract_metric_pair(
    rows: List[Dict[str, str]],
    metric: str,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(rows)
    n_c = len(WM_CONDITIONS)
    sham = np.full((n, n_c), np.nan, dtype=np.float64)
    verum = np.full((n, n_c), np.nan, dtype=np.float64)
    for ri, row in enumerate(rows):
        for ci, cond in enumerate(WM_CONDITIONS):
            sv = (row.get(f"{metric}_sham_{cond}") or "").strip()
            vv = (row.get(f"{metric}_verum_{cond}") or "").strip()
            if sv and sv != "NA":
                sham[ri, ci] = float(sv)
            if vv and vv != "NA":
                verum[ri, ci] = float(vv)
    return sham, verum


def load_kasanov2025_behavior(seed: int = 42) -> Dict[str, object]:
    """Download and cache OSF ``v2qwc`` Experiment 1 behavioral summary CSV."""
    cdir = data_utils.cache_dir(CACHE_SUBDIR)
    try:
        beh_path = data_utils.ensure_file(OSF_EXP1_BEH_URL, cdir / "Exp1_behData.csv", timeout=60)
        data_utils.ensure_file(PARTICIPANTS_URL, cdir / "participants.tsv", timeout=30)
        rows = _parse_beh_rows(beh_path)
        if not rows:
            raise ValueError("No non-empty participant rows found in Exp1_behData.csv.")
        return {
            "n_subjects": len(rows),
            "conditions": list(WM_CONDITIONS),
            "accuracy": _extract_metric_pair(rows, "accuracy"),
            "dprime": _extract_metric_pair(rows, "dprime"),
            "RT": _extract_metric_pair(rows, "RT"),
            "source": "osf:v2qwc/Exp1_behData.csv",
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Kasanov et al. (2025) OSF behavior ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_behavior(seed=seed)


def _synthetic_rest_eeg(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    sfreq = 250.0
    n_ch = 32
    n_samp = int(140 * sfreq)
    t = np.arange(n_samp, dtype=np.float64) / sfreq
    out: Dict[str, object] = {"sfreq": sfreq, "subject_id": "synthetic", "is_synthetic": True}
    for ses, alpha_amp, theta_amp in (("sham", 3.6, 1.9), ("verum", 3.2, 1.85)):
        ph_a = rng.uniform(0.0, 2.0 * np.pi, size=(n_ch, 1))
        ph_t = rng.uniform(0.0, 2.0 * np.pi, size=(n_ch, 1))
        sig = (
            alpha_amp * np.sin(2.0 * np.pi * 10.0 * t[None, :] + ph_a)
            + theta_amp * np.sin(2.0 * np.pi * 6.0 * t[None, :] + ph_t)
            + 4.5 * rng.standard_normal((n_ch, n_samp))
        )
        out[ses] = sig
    out["source"] = "synthetic-fallback"
    return out


def load_kasanov2025_rest_eeg(
    subject_id: str = "sub-04",
    max_seconds: float = 150.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Download paired sham/verum resting-state EEG from OpenNeuro ``ds005034``."""
    try:
        out: Dict[str, object] = {
            "subject_id": subject_id,
            "is_synthetic": False,
            "source": f"openneuro:{DATASET_ID}/{subject_id}",
        }
        for ses in ("sham", "verum"):
            for ext in ("events.tsv", "channels.tsv", "eeg.json"):
                rel = f"{subject_id}/ses-{ses}/eeg/{subject_id}_ses-{ses}_task-rest_{ext}"
                neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=CACHE_SUBDIR, timeout=60)
            rel_set = f"{subject_id}/ses-{ses}/eeg/{subject_id}_ses-{ses}_task-rest_eeg.set"
            set_path = neuro_io.fetch_openneuro_s3_file(
                DATASET_ID, rel_set, subdir=CACHE_SUBDIR, timeout=180
            )
            eeg = neuro_io.read_eeglab_set(set_path, max_seconds=max_seconds)
            out[ses] = np.asarray(eeg["data"], dtype=np.float64)
            out["sfreq"] = float(eeg["sfreq"])
        return out
    except Exception as exc:
        warnings.warn(
            f"Could not fetch OpenNeuro ds005034 EEG ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_rest_eeg(seed=seed)


def preprocess_and_compute_psd(
    raw: np.ndarray,
    sfreq: float,
    start_s: float = 5.0,
    end_s: float = 145.0,
) -> Dict[str, object]:
    """Clean resting-state EEG segment and compute TVB Welch PSD & bandpower."""
    s0 = min(int(start_s * sfreq), max(0, raw.shape[1] - 1024))
    s1 = min(int(end_s * sfreq), raw.shape[1])
    x = np.asarray(raw[:, s0:s1], dtype=np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    stds = x.std(axis=1)
    med_std = max(float(np.median(stds)), 1e-6)
    good = (stds > 0.5) & (stds < 4.0 * med_std)
    if int(np.sum(good)) >= 4:
        x = x[good]
    x = x - x.mean(axis=0, keepdims=True)

    fs_out = sfreq
    if sfreq > 300.0:
        sos = butter(4, [1.0, 40.0], btype="bandpass", fs=sfreq, output="sos")
        x = sosfiltfilt(sos, x, axis=1)
        step = max(1, int(round(sfreq / 250.0)))
        x = x[:, ::step]
        fs_out = sfreq / step

    nperseg = min(int(4.0 * fs_out), x.shape[1])
    freqs, psd_ch = compute_welch_psd(x, fs=fs_out, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    psd_mean = psd_ch.mean(axis=0)
    fmask = (freqs >= 1.0) & (freqs <= 30.0)
    bp_abs = compute_bandpower(freqs, psd_mean, EEG_BANDS, relative=False)
    bp_rel = compute_bandpower(freqs[fmask], psd_mean[fmask], EEG_BANDS, relative=True)
    return {
        "freqs": freqs[fmask],
        "psd": psd_mean[fmask],
        "n_good": int(x.shape[0]),
        "n_total": int(raw.shape[0]),
        "bp_abs": {k: float(v) for k, v in bp_abs.items()},
        "bp_rel": {k: float(v) for k, v in bp_rel.items()},
    }


def compute_beh_delta_summary(
    sham: np.ndarray,
    verum: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return condition-wise paired mean and SEM of ``verum - sham``."""
    diff = verum - sham
    mean = np.nanmean(diff, axis=0)
    n_eff = np.maximum(np.sum(np.isfinite(diff), axis=0), 1)
    sem = np.nanstd(diff, axis=0) / np.sqrt(n_eff)
    return mean, sem


def plot_empirical_kasanov(
    beh: Dict[str, object],
    psd_sham: Dict[str, object],
    psd_verum: Dict[str, object],
    subject_id: str,
) -> plt.Figure:
    """Plot empirical resting PSD, bandpower ratios, and behavioral WM null effect."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    tag = " [synthetic]" if beh.get("is_synthetic") or subject_id == "synthetic" else ""
    fig.suptitle(
        f"Kasanov et al. (2025) — Single-Subject Resting EEG ({subject_id}, all-ch avg; no CSD/ICA/ROIs){tag}\n"
        "Paper n=25: rest null (θ p=.285, α p=.466); WM-delay suppression (α p=.002, β p=.015)",
        fontsize=11.0,
        fontweight="bold",
    )

    ax = axes[0, 0]
    fr = np.asarray(psd_sham["freqs"])
    p_s = np.asarray(psd_sham["psd"])
    p_v = np.asarray(psd_verum["psd"])
    ax.semilogy(fr, p_s, color="#1d3557", lw=2.0, label="Sham rest")
    ax.semilogy(fr, p_v, color="#e63946", lw=2.0, label="Verum 6 Hz tACS rest")
    ax.axvspan(4.0, 8.0, color="#a8dadc", alpha=0.25, label="Theta (4–8 Hz)")
    ax.axvspan(8.0, 13.0, color="#f4a261", alpha=0.25, label="Alpha (8–13 Hz)")
    ax.axvline(6.0, color="#2a9d8f", ls="--", lw=1.2, label="tACS 6 Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (µV²/Hz)")
    ax.set_title(f"Resting-State EC PSD ({subject_id}, ds005034; single subj)")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[0, 1]
    bands = list(EEG_BANDS.keys())
    s_abs = [psd_sham["bp_abs"][b] for b in bands]
    v_abs = [psd_verum["bp_abs"][b] for b in bands]
    xb = np.arange(len(bands))
    ax.bar(xb - 0.18, s_abs, 0.35, color="#1d3557", label="Sham")
    ax.bar(xb + 0.18, v_abs, 0.35, color="#e63946", label="Verum")
    for i, (sv, vv) in enumerate(zip(s_abs, v_abs)):
        pct = 100.0 * (vv / max(sv, 1e-12) - 1.0)
        ax.text(i, max(sv, vv) * 1.04, f"{pct:+.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([b.capitalize() for b in bands])
    ax.set_ylim(0.0, max(s_abs + v_abs) * 1.16)
    ax.set_ylabel("Absolute bandpower (µV²)")
    ax.set_title("Verum vs. Sham Resting Bandpower")
    ax.legend(fontsize=8)

    conds = [c.replace("_", "\n") for c in beh["conditions"]]
    xc = np.arange(len(conds))
    for ax_i, metric, ylabel, title in [
        (axes[1, 0], "accuracy", "Δ Accuracy (verum − sham, %)", f"WM Accuracy Effect (n={beh['n_subjects']})"),
        (axes[1, 1], "dprime", "Δ Sensitivity d' (verum − sham)", f"WM Sensitivity d' Effect (n={beh['n_subjects']})"),
    ]:
        sham_m, verum_m = beh[metric]
        mu, se = compute_beh_delta_summary(sham_m, verum_m)
        cols = ["#e63946" if v < 0 else "#2a9d8f" for v in mu]
        ax_i.bar(xc, mu, yerr=se, color=cols, capsize=3, alpha=0.88)
        ax_i.axhline(0.0, color="k", lw=0.9)
        ax_i.set_xticks(xc)
        ax_i.set_xticklabels(conds, fontsize=8)
        ax_i.set_ylabel(ylabel)
        ax_i.set_title(title)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    return fig


def plot_tvb_tacs_limits(
    freqs_hz: np.ndarray,
    amps: np.ndarray,
    plv_map: np.ndarray,
    weak_amp: float,
    strong_amp: float,
    relax_a: np.ndarray,
    relax_tau_ms: np.ndarray,
    labels: Sequence[str],
    post_theta_pct: np.ndarray,
    post_alpha_pct: np.ndarray,
    sim_freqs: np.ndarray,
    sim_psd_sham: np.ndarray,
    sim_psd_weak: np.ndarray,
    sim_psd_strong: np.ndarray = None,
) -> plt.Figure:
    """Plot TVB SupHopf Arnold tongue, relaxation limit, and off-target alpha suppression."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    fig.suptitle(
        "TVB SupHopf + Sinusoid (0.006 kHz) — 6 Hz tACS Entrainment Limits & Alpha Suppression",
        fontsize=12.0,
        fontweight="bold",
    )

    ax = axes[0, 0]
    im = ax.imshow(
        plv_map,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[float(freqs_hz[0]), float(freqs_hz[-1]), float(amps[0]), float(amps[-1])],
        vmin=0.0,
        vmax=1.0,
    )
    ax.axvline(6.0, color="w", ls="--", lw=1.0, label="f₀ = 6 Hz")
    ax.axhline(weak_amp, color="#f4a261", ls="-", lw=1.6, label=f"Weak ({weak_amp:.4f})")
    ax.axhline(strong_amp, color="#e63946", ls=":", lw=1.8, label=f"Strong ({strong_amp:.4f})")
    ax.set_xlabel("tACS frequency (Hz)")
    ax.set_ylabel("Drive amplitude A (TVB units)")
    ax.set_title("6 Hz SupHopf Arnold Tongue (PLV≈0.99 @ 0.0005)")
    ax.legend(fontsize=7.3, loc="lower left", frameon=True, facecolor="black", framealpha=0.45, labelcolor="white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="PLV")

    ax = axes[0, 1]
    ax.plot(relax_a, relax_tau_ms, "o-", color="#1d3557", lw=2.0, ms=6)
    ax.axvline(0.0, color="#e63946", ls="--", lw=1.1, label="Hopf bifurcation (a=0)")
    ax.set_xlabel("Hopf bifurcation parameter a (ms⁻¹)")
    ax.set_ylabel("Post-stimulus envelope decay τ (ms)")
    ax.set_title("Rapid Post-Stimulus Relaxation (nb.sweep, Heun dt=0.5 ms)")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, post_theta_pct, 0.35, color="#2a9d8f", label="Theta (4–8 Hz) Δ%")
    ax.bar(x + 0.18, post_alpha_pct, 0.35, color="#e63946", label="Alpha (8–13 Hz) Δ%")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Post-tACS power change vs. sham (%)")
    ax.set_title("Weak Theta Aftereffect & Off-Target Alpha Suppression")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    f_mask = (sim_freqs >= 2.0) & (sim_freqs <= 16.0)
    ax.plot(sim_freqs[f_mask], sim_psd_sham[f_mask], color="#1d3557", lw=2.0, label="Sham (0.0)")
    ax.plot(sim_freqs[f_mask], sim_psd_weak[f_mask], color="#f4a261", lw=1.9, ls="--", label="Weak (0.0005)")
    if sim_psd_strong is not None:
        ax.plot(sim_freqs[f_mask], sim_psd_strong[f_mask], color="#e63946", lw=1.9, ls=":", label="Strong (0.0012)")
    ax.axvspan(4.0, 8.0, color="#a8dadc", alpha=0.25)
    ax.axvspan(8.0, 13.0, color="#f4a261", alpha=0.25)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Sensor EEG PSD (a.u., narrowband)")
    ax.set_title("Simulated Post-tACS EEG Spectrum (EEG.from_region_gain)")
    ax.legend(fontsize=7.8)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    return fig
