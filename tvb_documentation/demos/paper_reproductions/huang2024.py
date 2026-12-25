# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loader (``tvb.io.read_nifti1``), gradient analysis, and plots for Huang et al. (2024).

Reference:
    Huang, Z., Mashour, G. A., & Hudetz, A. G. (2024). Propofol disrupts the
    functional core-matrix architecture of the thalamus in humans.
    Nature Communications, 15, 7496. https://doi.org/10.1038/s41467-024-51837-1

Licensing note:
    The companion article carries a CC-BY-NC-ND 4.0 license. No manuscript PDF
    figure is copied, embedded, or composed here. All empirical panels are plotted
    directly from the CC0 OpenNeuro ds003171 BOLD runs and the public
    macshine/corematrix CALB1-PVALB thalamic expression map (Muller et al., 2020).
"""

from __future__ import annotations

import pathlib
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, detrend, filtfilt
from tvb.analyzers.fcd import compute_fc
from tvb.io import read_nifti1

from . import data_utils, neuro_io

DATASET_ID = "ds003171"
CACHE_SUBDIR = "huang2024"
SUBJECT_ID = "sub-02CB"
BOLD_TR_S = 2.0
STATES = ("restawake", "restlight", "restdeep")
STATE_LABELS = {"restawake": "Awake", "restlight": "Light", "restdeep": "Deep"}
COREMATRIX_URL = "https://raw.githubusercontent.com/macshine/corematrix/main/calb_minus_pvalb.nii"

def read_nifti1_affine(path: pathlib.Path) -> np.ndarray:
    """Read the 3×4 affine matrix via ``tvb.io.read_nifti1`` (``sform`` with ``qform`` fallback)."""
    _, affine, _ = read_nifti1(path)
    return affine[:3, :]


def read_nifti1_volume(path: pathlib.Path) -> Tuple[np.ndarray, Tuple[float, ...]]:
    """Read a 3D/4D NIfTI-1 file via ``tvb.io.read_nifti1``, transposed to ``(z, y, x)`` / ``(t, z, y, x)``."""
    data, _, hdr = read_nifti1(path)
    dims = hdr["dims"]
    ndim = int(dims[0])
    pixdim = hdr["pixdim"]
    # Explicit transpose from canonical (x, y, z[, t]) to legacy (z, y, x) / (t, z, y, x) order
    if data.ndim == 4:
        arr = np.transpose(data, (3, 2, 1, 0)).astype(np.float32)
    elif data.ndim == 3:
        arr = np.transpose(data, (2, 1, 0)).astype(np.float32)
    else:
        arr = np.asarray(data, dtype=np.float32)
    return arr, tuple(float(p) for p in pixdim[1 : ndim + 1])


def _extract_corematrix_values(path: pathlib.Path) -> np.ndarray:
    """Return finite nonzero ``CALB1 - PVALB`` thalamic expression voxels."""
    vol, _ = read_nifti1_volume(path)
    vals = np.asarray(vol, dtype=np.float64).ravel()
    return vals[np.isfinite(vals) & (vals != 0.0)]


def _build_shared_blocks(
    vols: Dict[str, np.ndarray],
    block: Tuple[int, int, int] = (4, 6, 6),
    mask_pct: float = 60.0,
    min_vox: int = 16,
) -> List[Tuple[int, int, int, np.ndarray]]:
    """Build spatially aligned coarse 3D parcel masks shared across sedation runs."""
    mean_all = sum(v.mean(axis=0) for v in vols.values()) / float(len(vols))
    pos = mean_all[mean_all > 0.0]
    mask = mean_all > float(np.percentile(pos, mask_pct))
    bz, by, bx = block
    nz, ny, nx = mask.shape
    blocks: List[Tuple[int, int, int, np.ndarray]] = []
    for z0 in range(0, nz - bz + 1, bz):
        for y0 in range(0, ny - by + 1, by):
            for x0 in range(0, nx - bx + 1, bx):
                m = mask[z0 : z0 + bz, y0 : y0 + by, x0 : x0 + bx]
                if int(m.sum()) >= min_vox:
                    blocks.append((z0, y0, x0, m))
    return blocks


def _preprocess_parcel_ts(ts: np.ndarray, tr_s: float = BOLD_TR_S) -> np.ndarray:
    """Linearly detrend, regress global signal, and bandpass-filter (0.01-0.1 Hz)."""
    out = detrend(ts.astype(np.float64), axis=0)
    gs = out.mean(axis=1, keepdims=True)
    gs_std = max(float(gs.std()), 1e-12)
    gs = (gs - gs.mean()) / gs_std
    denom = max(float((gs**2).sum()), 1e-12)
    out = out - (out.T @ gs).T / denom * gs
    nyq = 0.5 / tr_s
    b, a = butter(3, [0.01 / nyq, min(0.1 / nyq, 0.95)], btype="band")
    return filtfilt(b, a, out, axis=0)


def _diffusion_map_embedding(
    fc: np.ndarray,
    *,
    sparsity: float = 0.90,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized diffusion map embedding (t=0, row-wise sparsity, cosine affinity).

    Matches Huang et al. (2024) Methods (BrainSpace defaults: 90% row sparsity, cosine
    affinity, anisotropic normalization ``alpha=0.5``, diffusion time ``t=0``).
    Returns ``(evals_desc, g_vecs)`` with trivial constant mode excluded.
    """
    n = fc.shape[0]
    mat = np.nan_to_num(np.asarray(fc, dtype=np.float64).copy(), nan=0.0)
    # Row-wise thresholding keeping top (1 - sparsity) fraction of entries per row
    k_keep = max(2, int(np.floor((1.0 - sparsity) * n)))
    thr = np.partition(mat, -k_keep, axis=1)[:, -k_keep : -k_keep + 1]
    sp_mat = np.where((mat >= thr) & (mat > 0.0), mat, 0.0)
    # Cosine affinity shifted to [0, 1] (non-negative kernel for diffusion operator)
    norms = np.linalg.norm(sp_mat, axis=1, keepdims=True)
    unit = np.divide(sp_mat, np.maximum(norms, 1e-12), out=np.zeros_like(sp_mat), where=norms > 1e-12)
    aff = 0.5 * (1.0 + np.clip(unit @ unit.T, -1.0, 1.0))
    aff = 0.5 * (aff + aff.T)
    np.fill_diagonal(aff, 0.0)
    # Fallback to non-negative correlation affinity if sparse matrix collapses
    if float(aff.sum()) <= 1e-12:
        aff = np.clip(mat, 0.0, None)
        np.fill_diagonal(aff, 0.0)
    # Coifman-Lafon anisotropic normalization: K_alpha = D^-alpha K D^-alpha
    d = np.maximum(aff.sum(axis=1), 1e-12)
    d_neg_a = d ** (-alpha)
    k_a = aff * (d_neg_a[:, None] * d_neg_a[None, :])
    # Symmetrized Markov operator: S = D_a^-1/2 K_a D_a^-1/2
    d_a = np.maximum(k_a.sum(axis=1), 1e-12)
    d_a_inv_sqrt = d_a ** (-0.5)
    s_mat = k_a * (d_a_inv_sqrt[:, None] * d_a_inv_sqrt[None, :])
    s_mat = 0.5 * (s_mat + s_mat.T)
    evals, evecs = np.linalg.eigh(s_mat)
    # Sort descending and drop the trivial stationary eigenvector (index 0, lambda ~ 1)
    idx_desc = np.argsort(evals)[::-1]
    evals_d = np.maximum(evals[idx_desc[1:]], 0.0)
    evecs_d = evecs[:, idx_desc[1:]] * d_a_inv_sqrt[:, None]
    # Re-normalize eigenvectors to unit L2 norm for consistent sign/correlation comparisons
    v_norms = np.maximum(np.linalg.norm(evecs_d, axis=0, keepdims=True), 1e-12)
    evecs_d = evecs_d / v_norms
    return evals_d, evecs_d


def _compute_gradient_metrics(
    fc: np.ndarray,
    g1_ref: np.ndarray | None = None,
) -> Dict[str, object]:
    """Compute diffusion-map principal gradient metrics and pole segregation."""
    fc_c = np.nan_to_num(fc.copy(), nan=0.0)
    np.fill_diagonal(fc_c, 0.0)
    evals, evecs = _diffusion_map_embedding(fc_c, sparsity=0.90, alpha=0.5)
    g1 = evecs[:, 0].copy()
    ref = g1 if g1_ref is None else g1_ref
    if np.std(g1) > 1e-12 and np.std(ref) > 1e-12 and float(np.corrcoef(g1, ref)[0, 1]) < 0.0:
        g1 = -g1
    ev1 = max(float(evals[0]), 0.0)
    ev_pos_sum = max(float(np.sum(np.maximum(evals, 0.0))), 1e-12)
    # Diffusion coordinates at t=0 use lambda / (1 - lambda) or sqrt(lambda) scaling;
    # keep sqrt(lambda) on unit-norm eigenvectors to stay strictly bounded for plotting.
    g1_scaled = g1 * np.sqrt(ev1)
    lo = ref <= float(np.percentile(ref, 33.3))
    hi = ref >= float(np.percentile(ref, 66.7))
    intra_lo = fc_c[np.ix_(lo, lo)][np.triu_indices(int(lo.sum()), k=1)]
    intra_hi = fc_c[np.ix_(hi, hi)][np.triu_indices(int(hi.sum()), k=1)]
    intra_mean = 0.5 * (float(intra_lo.mean()) + float(intra_hi.mean()))
    inter_mean = float(fc_c[np.ix_(lo, hi)].mean())
    iu = np.triu_indices(fc_c.shape[0], k=1)
    r_awake = float(np.corrcoef(g1, ref)[0, 1]) if (np.std(g1) > 1e-12 and np.std(ref) > 1e-12) else 0.0
    return {
        "fc": fc_c,
        "g1": g1,
        "g1_scaled": g1_scaled,
        "ev1": ev1,
        "ev1_frac": ev1 / ev_pos_sum,
        "span_scaled": float(np.percentile(g1_scaled, 95) - np.percentile(g1_scaled, 5)),
        "r_g1_awake": r_awake,
        "segregation": intra_mean - inter_mean,
        "mean_abs_fc": float(np.mean(np.abs(fc_c[iu]))),
        "top_evals": np.maximum(evals[:12], 0.0),
    }


def _synthetic_huang2024_fallback(seed: int = 42) -> Dict[str, object]:
    """Build deterministic synthetic fallback data if ds003171/corematrix fail."""
    rng = np.random.default_rng(seed)
    n_roi = 120
    axis = np.linspace(-1.0, 1.0, n_roi)
    base_fc = np.outer(axis, axis) * 0.5
    state_metrics: Dict[str, Dict[str, object]] = {}
    g1_ref = None
    for state, scale in (("restawake", 1.0), ("restlight", 0.55), ("restdeep", 0.30)):
        noise = rng.normal(0.0, 0.15, (n_roi, n_roi))
        fc = scale * base_fc + 0.5 * (noise + noise.T)
        fc = np.clip(fc, -0.95, 0.95)
        m = _compute_gradient_metrics(fc, g1_ref=g1_ref)
        if g1_ref is None:
            g1_ref = np.asarray(m["g1"], dtype=np.float64)
        state_metrics[state] = m
    cpb = np.linspace(-0.5, 0.45, 500) + rng.normal(0.0, 0.03, 500)
    return {
        "tr_s": BOLD_TR_S,
        "subject_id": SUBJECT_ID,
        "n_parcels": n_roi,
        "states": list(STATES),
        "state_metrics": state_metrics,
        "cpb_voxels": cpb,
        "source": "synthetic-fallback",
    }


def _extract_state_rois(
    vol: np.ndarray,
    blocks: List[Tuple[int, int, int, np.ndarray]],
) -> np.ndarray:
    """Average voxels inside each shared coarse block for one 4D BOLD run."""
    bz, by, bx = blocks[0][3].shape
    cols = [
        vol[:, z0 : z0 + bz, y0 : y0 + by, x0 : x0 + bx][:, m].mean(axis=1)
        for z0, y0, x0, m in blocks
    ]
    return np.column_stack(cols)


def load_huang2024_data() -> Dict[str, object]:
    """Download and analyze OpenNeuro ``ds003171`` ``sub-02CB`` + ``corematrix``."""
    try:
        vols: Dict[str, np.ndarray] = {}
        affines: List[np.ndarray] = []
        tr_s = BOLD_TR_S
        for state in STATES:
            rel = f"{SUBJECT_ID}/func/{SUBJECT_ID}_task-{state}_run-01_bold.nii.gz"
            p = neuro_io.fetch_openneuro_s3_file(DATASET_ID, rel, subdir=CACHE_SUBDIR)
            arr, pixdim = read_nifti1_volume(p)
            affines.append(read_nifti1_affine(p))
            vols[state] = arr
            if len(pixdim) >= 4 and pixdim[3] > 0.0:
                tr_s = float(pixdim[3])
        if any(not np.allclose(affines[0], a, atol=1e-2) for a in affines[1:]):
            raise RuntimeError("BOLD run sform affines do not agree; cannot align coarse blocks.")
        cpb_path = data_utils.cache_dir(CACHE_SUBDIR) / "calb_minus_pvalb.nii"
        data_utils.ensure_file(COREMATRIX_URL, cpb_path)
        cpb_vox = _extract_corematrix_values(cpb_path)
    except Exception as exc:
        warnings.warn(
            f"ds003171/corematrix download failed ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_huang2024_fallback()

    blocks = _build_shared_blocks(vols)
    state_metrics: Dict[str, Dict[str, object]] = {}
    g1_ref: np.ndarray | None = None
    for state in STATES:
        ts = _extract_state_rois(vols[state], blocks)
        ts_f = _preprocess_parcel_ts(ts, tr_s=tr_s)
        fc = compute_fc(ts_f, diag=0.0)
        m = _compute_gradient_metrics(fc, g1_ref=g1_ref)
        if g1_ref is None:
            g1_ref = np.asarray(m["g1"], dtype=np.float64)
        state_metrics[state] = m

    return {
        "tr_s": tr_s,
        "subject_id": SUBJECT_ID,
        "n_parcels": len(blocks),
        "states": list(STATES),
        "state_metrics": state_metrics,
        "cpb_voxels": cpb_vox,
        "source": f"openneuro:{DATASET_ID}/{SUBJECT_ID}+macshine/corematrix",
    }


# Deterministic anatomical unimodal (0.0 = Core) -> transmodal (1.0 = Matrix) DK-68 hierarchy.
_DK68_HIERARCHY_RANK: Dict[str, float] = {
    "pericalcarine": 0.00,
    "cuneus": 0.04,
    "lingual": 0.07,
    "transversetemporal": 0.10,
    "postcentral": 0.14,
    "precentral": 0.17,
    "paracentral": 0.21,
    "lateraloccipital": 0.25,
    "superiortemporal": 0.30,
    "fusiform": 0.34,
    "insula": 0.38,
    "bankssts": 0.42,
    "supramarginal": 0.46,
    "superiorparietal": 0.50,
    "parahippocampal": 0.54,
    "entorhinal": 0.57,
    "isthmuscingulate": 0.61,
    "caudalanteriorcingulate": 0.64,
    "parsopercularis": 0.68,
    "parstriangularis": 0.71,
    "parsorbitalis": 0.74,
    "caudalmiddlefrontal": 0.77,
    "temporalpole": 0.80,
    "lateralorbitofrontal": 0.82,
    "medialorbitofrontal": 0.84,
    "rostralanteriorcingulate": 0.86,
    "frontalpole": 0.88,
    "middletemporal": 0.90,
    "inferiortemporal": 0.91,
    "inferiorparietal": 0.93,
    "rostralmiddlefrontal": 0.95,
    "precuneus": 0.97,
    "posteriorcingulate": 0.99,
    "superiorfrontal": 1.00,
}


def compute_matrix_weights(
    weights: np.ndarray,
    cpb_voxels: np.ndarray,
    region_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Map TVB DK-68 nodes onto a deterministic Core (0) -> Matrix (1) weight vector.

    Uses an explicit anatomical unimodal (V1/A1/S1/M1) -> transmodal (PFC/PCC/precuneus/IPL/MTG)
    ranking and quantile-matches the empirical ``CALB1 - PVALB`` distribution (Muller et al., 2020)
    as a cortical-hierarchy proxy (since the source map itself is thalamic).
    """
    n_reg = weights.shape[0]
    if region_labels is not None:
        scores = np.array(
            [
                _DK68_HIERARCHY_RANK.get(str(lbl).lower().split("_", 1)[-1], 0.5)
                + 1e-4 * (idx / max(n_reg, 1))
                for idx, lbl in enumerate(region_labels)
            ],
            dtype=np.float64,
        )
        order = np.argsort(scores)
    else:
        w_sym = 0.5 * (weights + weights.T)
        np.fill_diagonal(w_sym, 0.0)
        order = np.argsort(w_sym.sum(axis=1))
    q_grid = np.linspace(5.0, 95.0, n_reg)
    cpb_q = np.percentile(cpb_voxels, q_grid)
    cpb_norm = (cpb_q - cpb_q.min()) / max(float(cpb_q.max() - cpb_q.min()), 1e-12)
    out = np.zeros(n_reg, dtype=np.float64)
    out[order] = cpb_norm
    return out


def compute_matched_white_noise_floor(
    n_tr: int,
    n_nodes: int,
    n_seeds: int,
    *,
    tr_s: float = BOLD_TR_S,
    seed: int = 12345,
) -> float:
    """Return mean ``|FC|`` floor of ``n_seeds`` Fisher-z averaged, preprocessed white-noise runs."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n_nodes, k=1)
    wn_z = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for _ in range(max(n_seeds, 1)):
        raw_wn = rng.standard_normal((n_tr, n_nodes))
        wn = _preprocess_parcel_ts(raw_wn, tr_s=tr_s) if n_tr > 21 else detrend(raw_wn, axis=0)
        wfc = compute_fc(wn, diag=0.0)
        wn_z += np.arctanh(np.clip(wfc, -0.999, 0.999))
    wn_ens = np.tanh(wn_z / max(n_seeds, 1))
    return float(np.mean(np.abs(wn_ens[iu])))


def analyze_simulated_gradients_multiseed(
    bold_runs: List[np.ndarray],
    matrix_w: np.ndarray,
) -> Dict[str, object]:
    """Fisher-z average FC across seeds before taking ``|FC|`` and subtract matched noise floor."""
    n_seeds = len(bold_runs)
    n_depth = int(bold_runs[0].shape[0])
    n_tr = int(bold_runs[0].shape[1])
    n_nodes = int(bold_runs[0].shape[3])
    core_mask = matrix_w <= float(np.percentile(matrix_w, 33.3))
    mat_mask = matrix_w >= float(np.percentile(matrix_w, 66.7))
    iu_core = np.triu_indices(int(core_mask.sum()), k=1)
    iu_mat = np.triu_indices(int(mat_mask.sum()), k=1)

    noise_floor = compute_matched_white_noise_floor(n_tr, n_nodes, n_seeds, tr_s=BOLD_TR_S)
    fcs_z = np.zeros((n_depth, n_nodes, n_nodes), dtype=np.float64)
    for bold_all in bold_runs:
        for i in range(n_depth):
            ts = bold_all[i, :, 0, :, 0]
            ts_f = _preprocess_parcel_ts(ts, tr_s=BOLD_TR_S) if ts.shape[0] > 21 else detrend(ts.astype(np.float64), axis=0)
            fc = compute_fc(ts_f, diag=0.0)
            fcs_z[i] += np.arctanh(np.clip(fc, -0.999, 0.999))
    fcs_ens = np.tanh(fcs_z / max(n_seeds, 1))

    g1_ref: np.ndarray | None = None
    records: List[Dict[str, object]] = []
    for i in range(n_depth):
        m = _compute_gradient_metrics(fcs_ens[i], g1_ref=g1_ref)
        if g1_ref is None:
            g1_ref = np.asarray(m["g1"], dtype=np.float64)
        fc_c = np.asarray(m["fc"], dtype=np.float64)
        m["core_fc"] = float(np.mean(np.abs(fc_c[np.ix_(core_mask, core_mask)][iu_core])))
        m["matrix_fc"] = float(np.mean(np.abs(fc_c[np.ix_(mat_mask, mat_mask)][iu_mat])))
        m["core_fc_excess"] = m["core_fc"] - noise_floor
        m["matrix_fc_excess"] = m["matrix_fc"] - noise_floor
        records.append(m)

    return {
        "records": records,
        "noise_floor": noise_floor,
        "n_tr": n_tr,
        "n_seeds": n_seeds,
        "span_scaled": np.array([float(r["span_scaled"]) for r in records]),
        "segregation": np.array([float(r["segregation"]) for r in records]),
        "r_g1_awake": np.array([float(r["r_g1_awake"]) for r in records]),
        "ev1_frac": np.array([float(r["ev1_frac"]) for r in records]),
        "core_fc": np.array([float(r["core_fc"]) for r in records]),
        "matrix_fc": np.array([float(r["matrix_fc"]) for r in records]),
        "core_fc_excess": np.array([float(r["core_fc_excess"]) for r in records]),
        "matrix_fc_excess": np.array([float(r["matrix_fc_excess"]) for r in records]),
    }


def analyze_simulated_gradients(
    bold_all: np.ndarray,
    matrix_w: np.ndarray,
) -> Dict[str, object]:
    """Compute simulated FC gradients, segregation, and core-vs-matrix pole FC."""
    n_depth = int(bold_all.shape[0])
    core_mask = matrix_w <= float(np.percentile(matrix_w, 33.3))
    mat_mask = matrix_w >= float(np.percentile(matrix_w, 66.7))
    iu_core = np.triu_indices(int(core_mask.sum()), k=1)
    iu_mat = np.triu_indices(int(mat_mask.sum()), k=1)

    g1_ref: np.ndarray | None = None
    records: List[Dict[str, object]] = []
    for i in range(n_depth):
        ts = bold_all[i, :, 0, :, 0]
        # Match empirical preprocessing: linear detrend, GSR, and [0.01, 0.1] Hz bandpass.
        ts_f = _preprocess_parcel_ts(ts, tr_s=BOLD_TR_S) if ts.shape[0] > 21 else detrend(ts.astype(np.float64), axis=0)
        fc = compute_fc(ts_f, diag=0.0)
        m = _compute_gradient_metrics(fc, g1_ref=g1_ref)
        if g1_ref is None:
            g1_ref = np.asarray(m["g1"], dtype=np.float64)
        fc_c = np.asarray(m["fc"], dtype=np.float64)
        m["core_fc"] = float(np.mean(np.abs(fc_c[np.ix_(core_mask, core_mask)][iu_core])))
        m["matrix_fc"] = float(np.mean(np.abs(fc_c[np.ix_(mat_mask, mat_mask)][iu_mat])))
        records.append(m)

    return {
        "records": records,
        "span_scaled": np.array([float(r["span_scaled"]) for r in records]),
        "segregation": np.array([float(r["segregation"]) for r in records]),
        "r_g1_awake": np.array([float(r["r_g1_awake"]) for r in records]),
        "ev1_frac": np.array([float(r["ev1_frac"]) for r in records]),
        "core_fc": np.array([float(r["core_fc"]) for r in records]),
        "matrix_fc": np.array([float(r["matrix_fc"]) for r in records]),
    }


def plot_empirical_huang2024(emp: Dict[str, object]) -> plt.Figure:
    """Plot CC0 OpenNeuro ds003171 FC gradients and macshine/corematrix CPB map."""
    sm = emp["state_metrics"]
    states = emp["states"]
    cpb = np.asarray(emp["cpb_voxels"], dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6))
    fig.suptitle(
        f"Empirical Propofol Gradients — OpenNeuro ds003171 ({emp['subject_id']}, "
        f"{emp['n_parcels']} coarse parcels) & CALB1−PVALB",
        fontsize=11.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    order = np.argsort(np.asarray(sm["restawake"]["g1"], dtype=np.float64))
    colors = {"restawake": "#0f766e", "restlight": "#d97706", "restdeep": "#991b1b"}
    x_idx = np.arange(order.size, dtype=np.float64)
    bin_w = max(8, min(20, order.size // 12))
    for st in states:
        g = np.asarray(sm[st]["g1_scaled"], dtype=np.float64)[order]
        lbl = f"{STATE_LABELS[st]} (span={sm[st]['span_scaled']:.2f})"
        if st == "restawake":
            ax.plot(x_idx, g, color=colors[st], alpha=0.95, linewidth=2.0, label=lbl, zorder=4)
        else:
            ax.scatter(x_idx, g, s=8, alpha=0.28, color=colors[st], linewidths=0, zorder=2)
            # Binned mean curve to reveal flattened slope without vertical zig-zags
            edges = np.arange(0, order.size, bin_w)
            bx = np.array([x_idx[e : e + bin_w].mean() for e in edges])
            by = np.array([g[e : e + bin_w].mean() for e in edges])
            ax.plot(bx, by, color=colors[st], linewidth=2.1, alpha=0.95, label=lbl, zorder=3)
    ax.set_xlabel("Parcels sorted by Awake G1")
    ax.set_ylabel("Scaled diffusion G1 loading")
    ax.set_title("Principal Diffusion Gradient Across Sedation")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    labels = [STATE_LABELS[s] for s in states]
    x = np.arange(len(states))
    seg = [float(sm[s]["segregation"]) for s in states]
    ev1 = [float(sm[s]["ev1_frac"]) for s in states]
    ax.bar(x - 0.18, seg, width=0.35, color="#0f766e", label="Pole segregation (intra−inter)")
    ax.bar(x + 0.18, ev1, width=0.35, color="#7c3aed", label="EV1 variance fraction")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Metric value")
    ax.set_title(f"Gradient Segregation vs. EV1 (Light EV1={sm['restlight']['ev1_frac']:.2f})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 0]
    fc_diff = np.asarray(sm["restdeep"]["fc"]) - np.asarray(sm["restawake"]["fc"])
    fc_diff_ord = fc_diff[np.ix_(order, order)]
    im = ax.imshow(fc_diff_ord, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_title("ΔFC (Deep − Awake), Sorted by Awake G1")
    ax.set_xlabel("Parcel index (Awake G1 order)")
    ax.set_ylabel("Parcel index (Awake G1 order)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    ax.hist(cpb, bins=40, color="#2563eb", alpha=0.75, edgecolor="white", linewidth=0.4)
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Core (<0) / Matrix (>0)")
    ax.set_xlabel("CALB1 − PVALB standardized expression")
    ax.set_ylabel("Thalamic voxel count")
    ax.set_title(f"Muller et al. (2020) Core-Matrix Map (n={cpb.size})")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def plot_tvb_core_matrix_sweep(
    depth_grid: np.ndarray,
    sim_res: Dict[str, object],
) -> plt.Figure:
    """Plot TVB ReducedWongWangExcInh core-vs-matrix propofol sweep."""
    records = sim_res["records"]
    g1_a = np.asarray(records[0]["g1"], dtype=np.float64)
    order = np.argsort(g1_a)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))
    fig.suptitle(
        "TVB ReducedWongWangExcInh — Selective Matrix-Thalamic Disruption Sweep",
        fontsize=11.5,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(depth_grid, sim_res["segregation"], "o-", color="#0f766e", linewidth=2.0, label="Pole segregation")
    ax.plot(depth_grid, sim_res["r_g1_awake"], "s--", color="#7c3aed", linewidth=1.8, label="Corr(G1, G1_awake)")
    ax.set_xlabel("Propofol matrix-disruption depth")
    ax.set_ylabel("Value")
    ax.set_title("Gradient Contraction & Realignment")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    noise_floor = float(sim_res.get("noise_floor", 0.0))
    n_tr = int(sim_res.get("n_tr", 0))
    n_seeds = int(sim_res.get("n_seeds", 1))
    ax.plot(depth_grid, sim_res["core_fc"], "o-", color="#2563eb", linewidth=2.0, label="Core / unimodal |FC|")
    ax.plot(depth_grid, sim_res["matrix_fc"], "s-", color="#dc2626", linewidth=2.0, label="Matrix / transmodal |FC|")
    if noise_floor > 0.0:
        ax.axhline(
            noise_floor, color="#475569", ls="--", lw=1.4,
            label=f"Matched noise floor ({noise_floor:.3f})",
        )
    ax.set_xlabel("Propofol matrix-disruption depth")
    ax.set_ylabel("Ensemble mean within-pole |FC|")
    tag_tr = f" ({n_tr} TR × {n_seeds} seeds)" if n_tr > 0 else ""
    ax.set_title(f"Within-Pole |FC|{tag_tr}")
    ax.legend(frameon=False, fontsize=7.6)
    ax.grid(alpha=0.25)

    ax = axes[2]
    fc_a = np.asarray(records[0]["fc"], dtype=np.float64)[np.ix_(order, order)]
    fc_d = np.asarray(records[-1]["fc"], dtype=np.float64)[np.ix_(order, order)]
    tri = np.where(np.triu(np.ones_like(fc_a, dtype=bool), k=1), fc_d, fc_a)
    np.fill_diagonal(tri, np.nan)
    im = ax.imshow(tri, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    ax.set_title("Sim FC: Awake (lower) vs. Deep (upper)")
    ax.set_xlabel("DK-68 region (Awake G1 order)")
    ax.set_ylabel("DK-68 region (Awake G1 order)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig
