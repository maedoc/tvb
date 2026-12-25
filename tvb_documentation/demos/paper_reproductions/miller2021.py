# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Convergent CCEP Basis Profile Curve (BPC) loader & SVD helpers (Miller et al. 2021).

Paper: Miller, K. J., Muller, K.-R., & Hermes, D. (2021). Basis profile curve
identification to understand electrical stimulation effects in human brain networks.
*PLOS Computational Biology*, 17(9), e1008710. DOI: 10.1371/journal.pcbi.1008710
(Paper CC-BY 4.0; OpenNeuro ds003708 CC0 1.0).
"""

from __future__ import annotations

import csv
import io
import warnings
from itertools import groupby
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from . import neuro_io

DS_ID = "ds003708"
SUB_DIR = "miller2021"
REL_PREFIX = "derivatives/preprocessed/sub-01/ses-ieeg01/ieeg"
S3_BASE = f"{neuro_io.OPENNEURO_S3_BASE}/{DS_ID}/{REL_PREFIX}"
BV_STEM = "sub-01_ses-ieeg01_task-ccep_run-01_ieeg"
EVENTS_REL = f"{REL_PREFIX}/sub-01_ses-ieeg01_task-ccep_run-01_events.tsv"
ELECS_REL = f"{REL_PREFIX}/sub-01_ses-ieeg01_space-MNI152NLin6Sym_electrodes.tsv"
TARGET_SFREQ = 256.0
SELECTED_BLOCK_INDICES = (0, 3, 6, 9, 12, 16, 20, 24, 28, 32, 35, 38)


DESTRIEUX_TO_DK68 = {
    "lh_g_temporal_inf": "l_inferiortemporal",
    "lh_s_temporal_inf": "l_inferiortemporal",
    "lh_g_temporal_middle": "l_middletemporal",
    "lh_g_temp_sup-lateral": "l_superiortemporal",
    "lh_s_temporal_sup": "l_bankssts",
    "lh_pole_temporal": "l_temporalpole",
    "lh_g_oc-temp_lat-fusifor": "l_fusiform",
    "lh_s_oc-temp_lat": "l_fusiform",
    "lh_g_oc-temp_med-parahip": "l_parahippocampal",
    "lh_g_oc-temp_med-lingual": "l_lingual",
    "lh_s_oc-temp_med&lingual": "l_lingual",
    "lh_g_occipital_middle": "l_lateraloccipital",
    "lh_g&s_occipital_inf": "l_lateraloccipital",
    "lh_g_pariet_inf-supramar": "l_supramarginal",
    "lh_g_pariet_inf-angular": "l_inferiorparietal",
    "lh_g_postcentral": "l_postcentral",
    "lh_g&s_subcentral": "l_postcentral",
}


def _synthetic_miller2021_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    t_ms = np.arange(-150.0, 450.0, 1000.0 / TARGET_SFREQ)
    n_s = len(SELECTED_BLOCK_INDICES)
    post = np.maximum(t_ms, 0.0)
    b1 = (t_ms >= 10.0) * np.exp(-post / 45.0) * np.sin(2.0 * np.pi * post / 95.0)
    b2 = (t_ms >= 25.0) * np.exp(-post / 110.0) * np.sin(2.0 * np.pi * (post - 25.0) / 180.0)
    mat = np.zeros((n_s, t_ms.size), dtype=np.float64)
    for i in range(n_s):
        w1 = 2.8 if i < n_s // 2 else 0.7
        w2 = 0.6 if i < n_s // 2 else 2.5
        mat[i] = w1 * b1 + w2 * b2 + rng.normal(0.0, 0.18, size=t_ms.size)
    names = [f"Site{i:02d}" for i in range(n_s)]
    mni = rng.normal([-45.0, -30.0, -18.0], [10.0, 16.0, 12.0], size=(n_s, 3))
    return {
        "ccep_matrix": mat,
        "times_ms": t_ms,
        "stim_sites": names,
        "stim_mni": mni,
        "stim_destrieux": ["lh_G_temporal_middle"] * n_s,
        "target_name": "LPD3",
        "target_mni": np.array([-55.0, -45.8, -6.2]),
        "target_destrieux": "lh_G_temporal_inf",
        "n_electrodes_total": 89,
        "bytes_downloaded": 0,
        "is_synthetic": True,
    }


def _load_electrodes_meta() -> List[Dict[str, object]]:
    path = neuro_io.fetch_openneuro_s3_file(DS_ID, ELECS_REL, subdir=SUB_DIR)
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter="\t"))
    out: List[Dict[str, object]] = []
    for r in rows:
        try:
            xyz = np.array([float(r["x"]), float(r["y"]), float(r["z"])], dtype=np.float64)
        except (KeyError, ValueError):
            xyz = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        out.append({"name": str(r["name"]).strip(), "xyz": xyz, "label": str(r.get("Destrieux_label_text", ""))})
    return out


def _select_stim_events() -> List[Dict[str, object]]:
    path = neuro_io.fetch_openneuro_s3_file(DS_ID, EVENTS_REL, subdir=SUB_DIR)
    rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter="\t"))
    blocks = [(site, list(grp)) for site, grp in groupby(rows, key=lambda r: r["electrical_stimulation_site"])]
    chosen: List[Dict[str, object]] = []
    for bi in SELECTED_BLOCK_INDICES:
        if bi < len(blocks):
            site, grp = blocks[bi]
            # Pick the middle stimulus pulse in each block to avoid boundary transients
            ev = grp[min(len(grp) // 2, len(grp) - 1)]
            chosen.append({"site": site, "onset_s": float(ev["onset"])})
    return chosen


def _preprocess_ccep_epoch(
    raw_89: np.ndarray,
    sfreq: float,
    stim_sample: int,
    stim_pair: Tuple[int, int],
    target_sfreq: float = TARGET_SFREQ,
) -> Tuple[np.ndarray, np.ndarray]:
    # Exclude EKG (last channel) and blank stimulation artifact [-4, +20] ms
    ch_mask = np.ones(raw_89.shape[0], dtype=bool)
    ch_mask[-1] = False
    for idx in stim_pair:
        if 0 <= idx < raw_89.shape[0]:
            ch_mask[idx] = False
    clean = raw_89.copy()
    i0 = max(0, stim_sample - int(round(0.004 * sfreq)))
    i1 = min(clean.shape[1] - 1, stim_sample + int(round(0.020 * sfreq)))
    if i1 > i0 + 1:
        a = np.linspace(0.0, 1.0, i1 - i0 + 1)[None, :]
        clean[:, i0 : i1 + 1] = (1.0 - a) * clean[:, i0 : i0 + 1] + a * clean[:, i1 : i1 + 1]
    clean = clean - np.nanmean(clean[ch_mask], axis=0, keepdims=True)
    sos = signal.butter(3, [1.0, 45.0], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, clean, axis=1)
    decim = max(1, int(round(sfreq / target_sfreq)))
    ds = filt[:, ::decim]
    p_ds = stim_sample // decim
    sf_ds = sfreq / decim
    i_pre = int(round(0.15 * sf_ds))
    i_post = int(round(0.45 * sf_ds))
    ep = ds[:, p_ds - i_pre : p_ds + i_post]
    t_ms = (np.arange(-i_pre, i_post, dtype=np.float64) / sf_ds) * 1000.0
    base_mask = (t_ms >= -150.0) & (t_ms <= -15.0)
    ep = ep - np.mean(ep[:, base_mask], axis=1, keepdims=True)
    sd = np.maximum(np.std(ep[:, base_mask], axis=1, keepdims=True), 1e-6)
    return np.clip(ep / sd, -12.0, 12.0), t_ms


def _pair_meta(
    site: str,
    name_to_idx: Dict[str, int],
    elecs: List[Dict[str, object]],
) -> Tuple[Tuple[int, int], np.ndarray, str]:
    a, b = site.split("-", 1)
    ia, ib = name_to_idx.get(a, -1), name_to_idx.get(b, -1)
    pts = [elecs[i]["xyz"] for i in (ia, ib) if i >= 0 and np.all(np.isfinite(elecs[i]["xyz"]))]
    xyz = np.mean(pts, axis=0) if pts else np.array([-45.0, -30.0, -18.0])
    d_lbl = "n/a"
    for idx in (ia, ib):
        if idx >= 0:
            cand = str(elecs[idx].get("label", "")).strip()
            if cand.lower() in DESTRIEUX_TO_DK68:
                d_lbl = cand
                break
    return (ia, ib), xyz, d_lbl


def _pick_target_contact(
    epochs: np.ndarray,
    t_ms: np.ndarray,
    ch_names: List[str],
    stim_indices: set,
) -> int:
    resp_mask = (t_ms >= 20.0) & (t_ms <= 250.0)
    best_i, best_score = 0, -1.0
    for i, nm in enumerate(ch_names):
        if i in stim_indices or nm.upper().startswith("EKG"):
            continue
        seg = epochs[:, i, resp_mask]
        if float(np.mean(np.abs(seg) >= 11.5)) > 0.05:
            continue
        score = float(np.sqrt(np.mean(seg ** 2)))
        if score > best_score:
            best_i, best_score = i, score
    return best_i


def _fetch_real_miller2021() -> Dict[str, object]:
    elecs = _load_electrodes_meta()
    events = _select_stim_events()
    name_to_idx = {str(e["name"]): i for i, e in enumerate(elecs)}
    all_ep: List[np.ndarray] = []
    stim_names: List[str] = []
    stim_mni: List[np.ndarray] = []
    stim_destrieux: List[str] = []
    stim_indices: set = set()
    total_bytes = 0
    t_ms = np.array([])
    ch_names: List[str] = []
    for ev in events:
        t0 = float(ev["onset_s"]) - 0.30
        win = neuro_io.fetch_brainvision_window(f"{S3_BASE}/{BV_STEM}", SUB_DIR, start_s=t0, duration_s=0.95)
        raw = np.asarray(win["data"], dtype=np.float64)
        total_bytes += int(raw.shape[0] * raw.shape[1] * 4)
        ch_names = list(win["ch_names"])
        pair_idx, xyz, d_lbl = _pair_meta(str(ev["site"]), name_to_idx, elecs)
        stim_indices.update(i for i in pair_idx if i >= 0)
        p_samp = int(round(0.30 * float(win["sfreq"])))
        ep, t_ms = _preprocess_ccep_epoch(raw, float(win["sfreq"]), p_samp, pair_idx)
        all_ep.append(ep)
        stim_names.append(str(ev["site"]))
        stim_mni.append(xyz)
        stim_destrieux.append(d_lbl)
    ep_stack = np.stack(all_ep, axis=0)
    tgt_i = _pick_target_contact(ep_stack, t_ms, ch_names, stim_indices)
    tgt_name = ch_names[tgt_i]
    # Explicit channel-name alignment lookup against electrodes.tsv instead of assuming matching order.
    if tgt_name in name_to_idx:
        elec_i = name_to_idx[tgt_name]
    else:
        raise ValueError(
            f"BrainVision target channel {tgt_name!r} not found in electrodes.tsv "
            f"(available count={len(elecs)})"
        )
    return {
        "ccep_matrix": ep_stack[:, tgt_i, :],
        "times_ms": t_ms,
        "stim_sites": stim_names,
        "stim_mni": np.stack(stim_mni, axis=0),
        "stim_destrieux": stim_destrieux,
        "target_name": tgt_name,
        "target_mni": elecs[elec_i]["xyz"],
        "target_destrieux": str(elecs[elec_i].get("label", "n/a")).strip(),
        "n_electrodes_total": len(elecs),
        "bytes_downloaded": total_bytes,
        "is_synthetic": False,
    }


def load_miller2021_dataset(seed: int = 42, synthetic: bool = False) -> Dict[str, object]:
    """Load multi-site convergent CCEP epochs from OpenNeuro ds003708 (<10 MB)."""
    if synthetic:
        return _synthetic_miller2021_dataset(seed=seed)
    try:
        return _fetch_real_miller2021()
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Miller et al. (2021) ds003708 windows ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_miller2021_dataset(seed=seed)


def compute_svd_bpcs(
    ccep_matrix: np.ndarray,
    times_ms: np.ndarray,
    resp_window_ms: Tuple[float, float] = (25.0, 350.0),
    n_components: int = 3,
    *,
    normalize_rows: bool = True,
) -> Dict[str, np.ndarray]:
    """Extract sign-aligned SVD Basis Profile Curves (BPCs) from convergent CCEPs."""
    t = np.asarray(times_ms, dtype=np.float64)
    mask = (t >= resp_window_ms[0]) & (t <= resp_window_ms[1])
    x = np.asarray(ccep_matrix, dtype=np.float64)[:, mask]
    x = x - np.mean(x, axis=1, keepdims=True)
    if normalize_rows:
        sd = np.maximum(np.std(x, axis=1, keepdims=True), 1e-9)
        x = x / sd
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    k = min(int(n_components), len(s))
    bpcs = vt[:k].copy()
    weights = u[:, :k] * s[None, :k]
    # Align each BPC so its largest absolute deflection is positive
    for ci in range(k):
        pk = int(np.argmax(np.abs(bpcs[ci])))
        if bpcs[ci, pk] < 0.0:
            bpcs[ci] *= -1.0
            weights[:, ci] *= -1.0
    var_exp = (s[:k] ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    return {"times_ms": t[mask], "bpcs": bpcs, "weights": weights, "var_explained": var_exp}


def map_destrieux_to_dk68(
    destrieux_labels: List[str],
    dk_labels: List[str],
    mni_xyz: np.ndarray,
    dk_centres: np.ndarray,
) -> np.ndarray:
    """Map electrode Destrieux anatomical labels to DK-68 nodes (MNI fallback for n/a)."""
    lbl_idx = {str(lbl).strip().lower(): i for i, lbl in enumerate(dk_labels)}
    fallback = map_mni_to_dk68(mni_xyz, dk_centres)
    out = np.empty(len(destrieux_labels), dtype=np.int64)
    for i, d_lbl in enumerate(destrieux_labels):
        mapped = DESTRIEUX_TO_DK68.get(str(d_lbl).strip().lower())
        out[i] = lbl_idx[mapped] if mapped in lbl_idx else int(fallback[i])
    return out


def map_mni_to_dk68(mni_xyz: np.ndarray, dk_centres: np.ndarray) -> np.ndarray:
    """Map ``(M, 3)`` MNI152 ``(LR, PA, IS)`` coordinates to TVB DK-68 ``(AP, RL, IS)`` nodes."""
    pts = np.atleast_2d(np.asarray(mni_xyz, dtype=np.float64))
    dk = np.asarray(dk_centres, dtype=np.float64)
    # Align MNI152 (x=L->R, y=P->A, z=I->S) to connectivity_68.zip (x=A->P, y=R->L, z=I->S)
    mni_rot = np.stack([-pts[:, 1], -pts[:, 0], pts[:, 2]], axis=1)
    # Standardize onto DK-68 anatomical bounding box so left temporal maps cleanly to l_* parcels
    # After negating y in [-102, +72], -y spans [-72, +102] (anterior -> posterior).
    mni_min = np.array([-72.0, -78.0, -55.0], dtype=np.float64)
    mni_max = np.array([102.0, 78.0, 82.0], dtype=np.float64)
    mni_u = np.clip((mni_rot - mni_min) / (mni_max - mni_min), 0.0, 1.0)
    dk_min = dk.min(axis=0)
    dk_max = dk.max(axis=0)
    pts_dk = dk_min + mni_u * (dk_max - dk_min)
    d2 = np.sum((pts_dk[:, None, :] - dk[None, :, :]) ** 2, axis=2)
    return np.argmin(d2, axis=1)


def plot_miller2021_results(
    emp_mat: np.ndarray,
    emp_t_ms: np.ndarray,
    emp_bpc: Dict[str, np.ndarray],
    sim_bpc: Dict[str, np.ndarray],
    stim_sites: List[str],
    target_name: str,
    *,
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot convergent multi-site CCEPs and empirical vs. TVB SVD Basis Profile Curves."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    tag = " [synthetic fallback]" if is_synthetic else " (OpenNeuro ds003708, sub-01)"
    colors = ("#2b6cb0", "#c05621", "#2f855a")

    ax = axes[0, 0]
    im = ax.imshow(np.clip(emp_mat, -6.0, 6.0), aspect="auto", cmap="RdBu_r", vmin=-6.0, vmax=6.0,
                   extent=[emp_t_ms[0], emp_t_ms[-1], len(stim_sites) - 0.5, -0.5])
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.set_yticks(range(len(stim_sites)))
    ax.set_yticklabels(stim_sites, fontsize=7.5)
    fig.colorbar(im, ax=ax, shrink=0.82, label="z-scored CCEP (clipped ±6)")
    ax.set_title(f"Convergent CCEPs → {target_name}{tag}")
    ax.set_xlabel("Time relative to stimulation (ms)")

    ax = axes[0, 1]
    for ci in range(emp_bpc["bpcs"].shape[0]):
        ve = 100.0 * float(emp_bpc["var_explained"][ci])
        ax.plot(emp_bpc["times_ms"], emp_bpc["bpcs"][ci], color=colors[ci], lw=2.1,
                label=f"Emp BPC {ci + 1} ({ve:.1f}%)")
    ax.set_title("Empirical SVD BPCs (row-norm, ≥25 ms)")
    ax.set_xlabel("Post-stimulus time (ms)")
    ax.set_ylabel("Normalized motif amplitude")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    for ci in range(sim_bpc["bpcs"].shape[0]):
        ve = 100.0 * float(sim_bpc["var_explained"][ci])
        ax.plot(sim_bpc["times_ms"], sim_bpc["bpcs"][ci], color=colors[ci], lw=2.1,
                label=f"TVB BPC {ci + 1} ({ve:.1f}%)")
    ax.set_title("TVB Jansen-Rit BPCs (Destrieux, no self-stim)")
    ax.set_xlabel("Post-stimulus time (ms)")
    ax.set_ylabel("Normalized motif amplitude")
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    x = np.arange(len(stim_sites))
    ax.bar(x - 0.18, emp_bpc["weights"][:, 0], width=0.34, color="#2b6cb0", alpha=0.85, label="BPC 1 weight")
    if emp_bpc["weights"].shape[1] > 1:
        ax.bar(x + 0.18, emp_bpc["weights"][:, 1], width=0.34, color="#c05621", alpha=0.85, label="BPC 2 weight")
    ax.set_xticks(x)
    ax.set_xticklabels(stim_sites, rotation=45, ha="right", fontsize=7.5)
    ax.set_title("Stimulated-Site BPC Projection Weights")
    ax.set_ylabel("Projection loading")
    ax.legend(fontsize=8.5)
    for axis in axes.ravel():
        axis.grid(alpha=0.25)
    return fig
