# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Empirical TMS-EEG loader, PCIst helpers, and plots for Bajwa et al. (2025).

Paper: Bajwa, I. J., Nilsen, A. S., Skukies, R., Aamodt, A., Ernst, G., Storm, J. F.,
& Juel, B. E. (2025). A repeated awakening study exploring the capacity of complexity
measures to capture dreaming during propofol sedation. *Scientific Reports*, 15, 32746.
DOI: 10.1038/s41598-025-12695-z (Paper CC-BY 4.0; OpenNeuro ds005620 CC0 1.0).
"""

from __future__ import annotations

import csv
import io
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from tvb.analyzers.complexity import compute_lzc, compute_pcist

from . import data_utils, neuro_io

DS_ID = "ds005620"
SUB_DIR = "bajwa2025"
S3_BASE = f"{neuro_io.OPENNEURO_S3_BASE}/{DS_ID}"
AWAKE_STEM = "sub-1016/eeg/sub-1016_task-awake_acq-tms_eeg"
SED_STEM = "sub-1016/eeg/sub-1016_task-sed_acq-tms_run-1_eeg"
WINDOW_SPEC = {
    "awake": (AWAKE_STEM, 121.4, 5.5),
    "propofol": (SED_STEM, 231.9, 5.5),
}
TARGET_SFREQ = 250.0


def _synthetic_tep_window(
    rng: np.random.Generator,
    n_ch: int = 64,
    sfreq: float = 250.0,
    n_pulses: int = 3,
    is_sedated: bool = False,
) -> Dict[str, object]:
    t_ep = np.arange(-0.35, 0.45, 1.0 / sfreq)
    epochs = np.zeros((n_pulses, n_ch, t_ep.size), dtype=np.float64)
    ch_phase = np.linspace(0.0, 2.0 * np.pi, n_ch, endpoint=False)
    for pi in range(n_pulses):
        noise = rng.normal(0.0, 0.35, size=(n_ch, t_ep.size))
        post = np.maximum(t_ep, 0.0)
        if not is_sedated:
            env = (t_ep >= 0.0) * np.exp(-post / 0.16)
            resp = (
                2.8 * env * np.sin(2.0 * np.pi * 11.0 * post[:, None] + ch_phase[None, :]).T
                + 1.6 * env * np.cos(2.0 * np.pi * 21.0 * post[:, None] + 2.0 * ch_phase[None, :]).T
            )
        else:
            env = (t_ep >= 0.0) * np.exp(-post / 0.22)
            spatial = np.exp(-0.5 * ((np.arange(n_ch) - 20.0) / 10.0) ** 2)[:, None]
            resp = -4.2 * spatial * env[None, :] * np.sin(2.0 * np.pi * 2.5 * post[None, :])
        epochs[pi] = resp + noise
    return {"times_ms": t_ep * 1000.0, "epochs": epochs, "sfreq": sfreq}


def _synthetic_bajwa2025_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    aw = _synthetic_tep_window(rng, is_sedated=False)
    sd = _synthetic_tep_window(rng, is_sedated=True)
    return {
        "awake_evoked": np.mean(aw["epochs"], axis=0),
        "propofol_evoked": np.mean(sd["epochs"], axis=0),
        "times_ms": aw["times_ms"],
        "sfreq": float(aw["sfreq"]),
        "ch_names": [f"Ch{i:02d}" for i in range(64)],
        "n_pulses": {"awake": 3, "propofol": 3},
        "n_subjects_meta": 21,
        "bytes_downloaded": 0,
        "is_synthetic": True,
    }


def _filter_tms_markers(markers: List[Dict[str, object]], s0: int, n_samp: int) -> List[int]:
    hits: List[int] = []
    for mk in markers:
        desc = str(mk.get("desc", "")).replace(" ", "").upper()
        pos = int(mk.get("sample", -1))
        if desc == "S2" and s0 <= pos < s0 + n_samp:
            hits.append(pos - s0)
    return hits


def _select_good_channels(raw: np.ndarray, pulse_idx: List[int], sfreq: float) -> np.ndarray:
    mask_out = np.ones(raw.shape[1], dtype=bool)
    pre, post = int(round(0.01 * sfreq)), int(round(0.04 * sfreq))
    for p in pulse_idx:
        mask_out[max(0, p - pre) : min(raw.shape[1], p + post)] = False
    sat_frac = np.mean(np.abs(raw[:, mask_out]) >= 16000.0, axis=1)
    ch_std = np.std(raw[:, mask_out], axis=1)
    med_std = max(float(np.median(ch_std)), 1e-6)
    good = (sat_frac < 0.01) & (ch_std < 3.0 * med_std) & (ch_std > 0.1 * med_std)
    return good if int(np.sum(good)) >= 16 else np.ones(raw.shape[0], dtype=bool)


def _interp_tms_artifact(arr: np.ndarray, pulse_idx: List[int], sfreq: float) -> np.ndarray:
    out = arr.copy()
    pre = int(round(0.005 * sfreq))
    post = int(round(0.025 * sfreq))
    n_t = out.shape[1]
    for p in pulse_idx:
        i0 = max(0, p - pre)
        i1 = min(n_t - 1, p + post)
        if i1 > i0 + 1:
            alpha = np.linspace(0.0, 1.0, i1 - i0 + 1)[None, :]
            out[:, i0 : i1 + 1] = (1.0 - alpha) * out[:, i0 : i0 + 1] + alpha * out[:, i1 : i1 + 1]
    return out


def _preprocess_window(win: Dict[str, object], target_sfreq: float = TARGET_SFREQ) -> Tuple[np.ndarray, np.ndarray, int]:
    raw = np.asarray(win["data"], dtype=np.float64)
    sfreq = float(win["sfreq"])
    s0 = int(win["start_sample"])
    pulses = _filter_tms_markers(list(win["markers"]), s0, raw.shape[1])
    if not pulses:
        raise RuntimeError("No TMS S2 markers found inside fetched BrainVision window")
    # Drop rail-saturated / outlier channels, blank TMS decay [-5, +25] ms, then CAR + 1-40 Hz
    good = _select_good_channels(raw, pulses, sfreq)
    clean = _interp_tms_artifact(raw[good], pulses, sfreq)
    car = clean - np.nanmean(clean, axis=0, keepdims=True)
    sos = signal.butter(3, [1.0, 40.0], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, car, axis=1)
    decim = max(1, int(round(sfreq / target_sfreq)))
    ds = filt[:, ::decim]
    ds_sfreq = sfreq / decim
    ds_pulses = [int(round(p / decim)) for p in pulses]
    return _epoch_and_average(ds, ds_pulses, ds_sfreq)


def _epoch_and_average(
    data: np.ndarray,
    pulses: List[int],
    sfreq: float,
    tmin_s: float = -0.35,
    tmax_s: float = 0.45,
    reject_z: float = 25.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    i_pre = int(round(abs(tmin_s) * sfreq))
    i_post = int(round(tmax_s * sfreq))
    n_t = data.shape[1]
    valid = [data[:, p - i_pre : p + i_post] for p in pulses if p - i_pre >= 0 and p + i_post <= n_t]
    if not valid:
        raise RuntimeError("No full TMS epochs fit inside the fetched window")
    t_ms = (np.arange(-i_pre, i_post, dtype=np.float64) / sfreq) * 1000.0
    base_mask = (t_ms >= -350.0) & (t_ms <= -25.0)
    # Reject epochs carrying extreme non-TMS rail/EMG/blink transients (> reject_z), keeping at least 1
    centered_eps = [ep - np.mean(ep[:, base_mask], axis=1, keepdims=True) for ep in valid]
    clean_eps = []
    for ep in centered_eps:
        ep_sd = np.maximum(np.std(ep[:, base_mask], axis=1, keepdims=True), 1e-6)
        if float(np.max(np.abs(ep / ep_sd))) <= reject_z:
            clean_eps.append(ep)
    if clean_eps:
        epochs = np.stack(clean_eps, axis=0)
    else:
        epochs = np.stack(centered_eps, axis=0)
    evoked = np.mean(epochs, axis=0)
    # Standardize and re-center on the exact compute_tep_metrics baseline window BEFORE clipping to [-15, 15]
    base_sd = np.maximum(np.std(evoked[:, base_mask], axis=1, keepdims=True), 1e-6)
    evoked_z = evoked / base_sd
    tep_base_mask = (t_ms >= -300.0) & (t_ms <= -20.0)
    evoked_z = evoked_z - np.mean(evoked_z[:, tep_base_mask], axis=1, keepdims=True)
    evoked_z = np.clip(evoked_z, -15.0, 15.0)
    return evoked_z, t_ms, int(epochs.shape[0])


def _count_participants() -> int:
    path = neuro_io.fetch_openneuro_s3_file(DS_ID, "participants.tsv", subdir=SUB_DIR)
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter="\t"))
    return len(rows)


def _fetch_real_bajwa2025() -> Dict[str, object]:
    n_subj = _count_participants()
    total_bytes = 0
    out: Dict[str, object] = {}
    n_pulses: Dict[str, int] = {}
    for cond, (stem, start_s, dur_s) in WINDOW_SPEC.items():
        win = neuro_io.fetch_brainvision_window(f"{S3_BASE}/{stem}", SUB_DIR, start_s=start_s, duration_s=dur_s)
        total_bytes += int(win["data"].shape[0] * win["data"].shape[1] * 4)
        evoked, t_ms, n_ep = _preprocess_window(win)
        out[f"{cond}_evoked"] = evoked
        out["times_ms"] = t_ms
        out["ch_names"] = list(win["ch_names"])
        n_pulses[cond] = n_ep
    out["sfreq"] = TARGET_SFREQ
    out["n_pulses"] = n_pulses
    out["n_subjects_meta"] = n_subj
    out["bytes_downloaded"] = total_bytes
    out["is_synthetic"] = False
    return out


def load_bajwa2025_dataset(seed: int = 42, synthetic: bool = False) -> Dict[str, object]:
    """Fetch paired awake/propofol TMS-EEG windows from OpenNeuro ds005620 (<15 MB)."""
    if synthetic:
        return _synthetic_bajwa2025_dataset(seed=seed)
    try:
        return _fetch_real_bajwa2025()
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Bajwa et al. (2025) ds005620 windows ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_bajwa2025_dataset(seed=seed)


def compute_tep_metrics(
    evoked: np.ndarray,
    times_ms: np.ndarray,
    stim_ms: float = 0.0,
    resp_start_ms: float = 20.0,
    *,
    null_correction: bool = False,
) -> Dict[str, object]:
    """Compute GFP, TVB ``compute_pcist`` (unadjusted + null-corrected), and ``compute_lzc``."""
    t_rel = np.asarray(times_ms, dtype=np.float64) - float(stim_ms)
    base_mask = (t_rel >= -300.0) & (t_rel <= -20.0)
    resp_mask = (t_rel >= float(resp_start_ms)) & (t_rel <= 350.0)
    base_mu = np.mean(evoked[:, base_mask], axis=1, keepdims=True)
    centered = evoked - base_mu
    gfp = np.std(centered, axis=0)
    pcist_raw = float(
        compute_pcist(
            centered, base_mask, resp_mask,
            max_var=0.99, min_snr=1.1, k=1.2, time_axis=1, null_correction=False,
        )
    )
    pcist_adj = float(
        compute_pcist(
            centered, base_mask, resp_mask,
            max_var=0.99, min_snr=1.1, k=1.2, time_axis=1, null_correction=True,
        )
    )
    pcist = pcist_adj if null_correction else pcist_raw
    lzc = float(np.mean(compute_lzc(centered[:, resp_mask], binarize="hilbert", normalize=True, axis=1)))
    return {
        "pcist": pcist,
        "pcist_raw": pcist_raw,
        "pcist_adj": pcist_adj,
        "lzc": lzc,
        "gfp": gfp,
        "evoked": centered,
        "t_rel": t_rel,
    }


def build_spherical_eeg_gain(centres: np.ndarray, n_sensors: int = 64) -> np.ndarray:
    """Construct a smooth 64-sensor scalp leadfield matrix ``(n_sensors, n_regions)``."""
    pts = np.asarray(centres, dtype=np.float64)
    pts_c = pts - pts.mean(axis=0, keepdims=True)
    radii = np.linalg.norm(pts_c, axis=1)
    r_scalp = float(np.percentile(radii, 95)) * 1.18
    # Fibonacci upper-hemisphere montage matching 64-ch EEG coverage
    idx = np.arange(n_sensors, dtype=np.float64) + 0.5
    z = 0.15 + 0.85 * (idx / n_sensors)
    phi = np.pi * (1.0 + 5.0 ** 0.5) * idx
    r_xy = np.sqrt(np.maximum(0.0, 1.0 - z ** 2))
    sens = r_scalp * np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=1)
    diff = sens[:, None, :] - pts_c[None, :, :]
    dist2 = np.sum(diff ** 2, axis=2) + (0.28 * r_scalp) ** 2
    gain = 1.0 / dist2
    return gain / np.maximum(gain.sum(axis=1, keepdims=True), 1e-12)


def _plot_emp_tep_panel(
    ax: plt.Axes,
    emp: Dict[str, object],
    *,
    color: str,
    gfp_color: str,
    title: str,
    ylabel: str = "",
    clip_z: float = 8.0,
) -> None:
    """Plot an empirical TEP panel, clipping extreme rail artifacts for readability."""
    t_rel = emp["t_rel"]
    ev = np.asarray(emp["evoked"], dtype=np.float64)
    raw_peak = float(np.max(np.abs(ev)))
    ev_disp = np.clip(ev, -clip_z, clip_z)
    gfp_disp = np.std(ev_disp, axis=0)
    ax.plot(t_rel, ev_disp.T, color=color, alpha=0.22, lw=0.7)
    lbl = f"GFP (PCIst={emp['pcist']:.2f}"
    if raw_peak > clip_z:
        lbl += f", raw peak ±{raw_peak:.1f} z"
    lbl += ")"
    ax.plot(t_rel, gfp_disp, color=gfp_color, lw=2.0, label=lbl)
    ax.axvline(0.0, color="#c53030", ls="--", lw=1.0)
    ax.set_ylim(-clip_z * 1.15, clip_z * 1.38)
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.9)


def plot_bajwa2025_results(
    emp_aw: Dict[str, object],
    emp_sd: Dict[str, object],
    sim_states: List[Dict[str, object]],
    *,
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical awake/propofol TEPs, GFP, and TVB PCIst collapse curve."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    tag = " [synthetic fallback]" if is_synthetic else " (OpenNeuro ds005620, sub-1016)"

    _plot_emp_tep_panel(
        axes[0, 0],
        emp_aw,
        color="#2b6cb0",
        gfp_color="#1a365d",
        title=f"Empirical Awake TMS-EEG{tag}",
        ylabel="Baseline-normalized TEP (z, clipped ±8)",
    )
    _plot_emp_tep_panel(
        axes[0, 1],
        emp_sd,
        color="#c05621",
        gfp_color="#7b341e",
        title=f"Empirical Propofol TMS-EEG{tag}",
    )

    ax = axes[1, 0]
    sim_aw, sim_sd = sim_states[0], sim_states[-1]
    ax.plot(sim_aw["t_rel"], sim_aw["gfp"], color="#2b6cb0", lw=2.0, label=f"TVB Awake (b={sim_aw['b_ms']:.3f} ms⁻¹)")
    ax.plot(sim_sd["t_rel"], sim_sd["gfp"], color="#c05621", lw=2.0, label=f"TVB Propofol (b={sim_sd['b_ms']:.3f} ms⁻¹)")
    ax.axvline(0.0, color="#c53030", ls="--", lw=1.0)
    ax.set_xlim(-250.0, 450.0)
    gfp_peak = max(float(sim_aw["gfp"].max()), float(sim_sd["gfp"].max()), 1e-6)
    ax.set_ylim(0.0, gfp_peak * 1.28)
    ax.set_title("TVB Jansen-Rit Simulated TMS-EEG GFP")
    ax.set_xlabel("Time relative to TMS pulse (ms)")
    ax.set_ylabel("Simulated GFP (a.u.)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.9)

    ax = axes[1, 1]
    b_vals = [float(s["b_ms"]) * 1000.0 for s in sim_states]
    pcis = [float(s["pcist"]) for s in sim_states]
    pci_errs = [float(s.get("pcist_std", 0.0)) for s in sim_states]
    ax.errorbar(b_vals, pcis, yerr=pci_errs, fmt="o-", color="#2f855a", lw=2.2, ms=7, capsize=3, label="TVB Jansen-Rit PCIst (raw)")
    ax.invert_xaxis()
    ymax = max(max(p + e for p, e in zip(pcis, pci_errs)), 1.0) * 1.28
    ax.set_ylim(0.0, ymax)
    # Keep raw clean-epoch empirical PCIst and LZc values inside the callout box.
    raw_note = (
        "OpenNeuro slice (no AutoReject/ICA;\n"
        "epochs with |z|>25 rejected):\n"
        f"  Emp Awake: PCIst={emp_aw['pcist']:.2f} (adj {emp_aw['pcist_adj']:.2f}), LZc={emp_aw['lzc']:.2f}\n"
        f"  Emp Prop.: PCIst={emp_sd['pcist']:.2f} (adj {emp_sd['pcist_adj']:.2f}), LZc={emp_sd['lzc']:.2f}"
    )
    ax.text(
        0.97,
        0.64,
        raw_note,
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=7.3,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_title("PCIst Collapse Under GABA_A Prolongation")
    ax.set_xlabel("Inhibitory decay rate b (s⁻¹; awake → propofol)")
    ax.set_ylabel("PCIst (null_correction=False)")
    ax.legend(loc="upper right", fontsize=8.2)
    for axis in axes.ravel():
        axis.grid(alpha=0.25)
    return fig
