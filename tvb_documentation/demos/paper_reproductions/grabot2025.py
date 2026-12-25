# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, cortex_16384 V1 patch forward modeling, and plotting for Grabot et al. (2025).

Paper: Grabot, L., Merholz, G., Winawer, J. A., Heeger, D. J., & Dugué, L. (2025).
Traveling waves in the human visual cortex: An MEG-EEG model-based approach.
*PLOS Computational Biology*, 21(4), e1013007.
DOI: 10.1371/journal.pcbi.1013007 (CC-BY 4.0).
Data: Zenodo record 13968952 (CC-BY 4.0).
"""

from __future__ import annotations

import csv
import pathlib
import warnings
import zipfile
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy import signal
import tvb_data
from tvb.analyzers import waves
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.surfaces import CorticalSurface

from . import data_utils, neuro_io

ZENODO_TOOLBOX_URL = "https://zenodo.org/api/records/13968952/files/2_code_toolbox.zip/content"
ZENODO_FIGURES_URL = "https://zenodo.org/api/records/13968952/files/1_code_figures.zip/content"
CSV_CONDS = "Pipeline6_eachCondSepara_V1modelComp_R2.csv"
CSV_FREQ = "Pipeline6_frequencySpecificity_V1modelComp_R2.csv"
CONDS = ("o", "i", "s")
COND_LABELS = {"o": "Trav-Out", "i": "Trav-In", "s": "Standing"}
CHAN_LABELS = {"m": "MEG-Mag", "g": "MEG-Grad", "e": "EEG"}
WAVE_MODES = ("TRAV_OUT", "TRAV_IN", "STANDING")
MODE_LABELS = {"TRAV_OUT": "Trav-Out", "TRAV_IN": "Trav-In", "STANDING": "Standing"}


def cort_eccen_mm(ecc_deg: np.ndarray) -> np.ndarray:
    """Horton & Hoyt (1991) cortical magnification distance used in Grabot et al. (2025)."""
    x = np.asarray(ecc_deg, dtype=np.float64)
    return np.sign(x) * (17.3 * np.abs(x) / (np.abs(x) + 0.75))


def _synthetic_grabot_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_subj = 19
    cond_mat = {}
    for ch, base_off, diag_boost in (("m", 0.36, 0.14), ("g", 0.35, 0.16), ("e", 0.52, 0.08)):
        mat = np.full((3, 3), base_off, dtype=np.float64) + rng.normal(0.0, 0.02, (3, 3))
        np.fill_diagonal(mat, base_off + diag_boost)
        cond_mat[ch] = np.clip(mat, 0.05, 0.95)
    tfs = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    sfs = np.array([0.01, 0.05, 0.10])
    freq_grid = {}
    for ch in ("m", "g", "e"):
        g = np.exp(-0.5 * ((tfs[:, None] - 5.0) / 1.5) ** 2) * np.exp(-0.5 * ((np.log10(sfs[None, :]) - np.log10(0.05)) / 0.5) ** 2)
        freq_grid[ch] = 0.20 + 0.26 * g
    return {
        "n_subjects": n_subj,
        "cond_r2_mean": cond_mat,
        "cond_r2_raw": {},
        "temp_freqs": tfs,
        "spat_freqs": sfs,
        "freq_r2_mean": freq_grid,
        "toolbox_has_cort_eccen": True,
        "is_synthetic": True,
    }


def _parse_cond_csv(path: pathlib.Path) -> Tuple[int, Dict[str, np.ndarray], Dict[Tuple[str, str, str], List[float]]]:
    buckets: Dict[Tuple[str, str, str], List[float]] = {}
    subjs = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            subjs.add(row["subject"])
            key = (row["channel"], row["dataset"], row["cross_cond"])
            buckets.setdefault(key, []).append(float(row["R2"]))
    mats: Dict[str, np.ndarray] = {}
    for ch in ("m", "g", "e"):
        mat = np.zeros((3, 3), dtype=np.float64)
        for ri, ds_c in enumerate(CONDS):
            for ci, cc in enumerate(CONDS):
                vals = buckets.get((ch, ds_c, cc), [np.nan])
                mat[ri, ci] = float(np.nanmean(vals))
        mats[ch] = mat
    return len(subjs), mats, buckets


def _parse_freq_csv(path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    buckets: Dict[Tuple[str, float, float], List[float]] = {}
    tfs_set, sfs_set = set(), set()
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["comparison"] != "m":
                continue
            tf, sf = float(row["tempFreq"]), float(row["spatFreq"])
            tfs_set.add(tf)
            sfs_set.add(sf)
            buckets.setdefault((row["channel"], tf, sf), []).append(float(row["R2"]))
    tfs = np.array(sorted(tfs_set), dtype=np.float64)
    sfs = np.array(sorted(sfs_set), dtype=np.float64)
    grids: Dict[str, np.ndarray] = {}
    for ch in ("m", "g", "e"):
        g = np.full((len(tfs), len(sfs)), np.nan, dtype=np.float64)
        for ti, tf in enumerate(tfs):
            for si, sf in enumerate(sfs):
                vals = buckets.get((ch, float(tf), float(sf)), [])
                if vals:
                    g[ti, si] = float(np.mean(vals))
        grids[ch] = g
    return tfs, sfs, grids


def load_grabot_dataset(seed: int = 42) -> Dict[str, object]:
    """Download Grabot et al. (2025) toolbox metadata and empirical V1 model-comparison CSVs."""
    gdir = data_utils.cache_dir("grabot2025")
    try:
        z_path = data_utils.ensure_file(ZENODO_TOOLBOX_URL, gdir / "2_code_toolbox.zip", user_agent="curl/8.5.0")
        p_cond = neuro_io.fetch_remote_zip_member(ZENODO_FIGURES_URL, CSV_CONDS, gdir / CSV_CONDS)
        p_freq = neuro_io.fetch_remote_zip_member(ZENODO_FIGURES_URL, CSV_FREQ, gdir / CSV_FREQ)
        has_ecc = False
        with zipfile.ZipFile(z_path) as zf:
            sim_txt = zf.read("2_code_toolbox/wavesmodel/toolbox/simulation.py").decode("utf-8", "replace")
            has_ecc = "def cort_eccen_mm" in sim_txt
        n_subj, cond_mat, cond_raw = _parse_cond_csv(p_cond)
        tfs, sfs, freq_grid = _parse_freq_csv(p_freq)
        return {
            "n_subjects": n_subj,
            "cond_r2_mean": cond_mat,
            "cond_r2_raw": cond_raw,
            "temp_freqs": tfs,
            "spat_freqs": sfs,
            "freq_r2_mean": freq_grid,
            "toolbox_has_cort_eccen": has_ecc,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Grabot et al. (2025) Zenodo files ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_grabot_dataset(seed=seed)


def _select_eccentricity_rings(verts: np.ndarray, v_inds: np.ndarray, n_rings: int) -> np.ndarray:
    order = np.argsort(verts[v_inds, 0])  # posterior occipital pole -> anterior V1
    picks = np.linspace(0, len(order) - 1, n_rings).astype(int)
    return v_inds[order[picks]]


def build_v1_cortex_patch(n_rings: int = 16) -> Dict[str, np.ndarray]:
    """Extract bilateral V1 patch on TVB ``cortex_16384`` with clean EEG-62 and MEG-248 leadfields."""
    root = pathlib.Path(tvb_data.__file__).parent
    eeg62 = scipy.io.loadmat(root / "projectionMatrix" / "projection_eeg_62_surface_16k.mat")["ProjectionMatrix"]
    meg276 = np.load(root / "projectionMatrix" / "projection_meg_276_surface_16k.npy")
    meg_valid = ~np.isnan(meg276).any(axis=1)
    meg_clean = meg276[meg_valid]

    surf = CorticalSurface.from_file("cortex_16384.zip")
    surf.configure()
    conn = Connectivity.from_file("connectivity_76.zip")
    conn.configure()
    rm = RegionMapping.from_file("regionMapping_16k_76.txt")
    labels = [str(lbl) for lbl in conn.region_labels]

    v1_l = np.where(rm.array_data == labels.index("lV1"))[0]
    v1_r = np.where(rm.array_data == labels.index("rV1"))[0]
    sel_l = _select_eccentricity_rings(surf.vertices, v1_l, n_rings)
    sel_r = _select_eccentricity_rings(surf.vertices, v1_r, n_rings)
    patch_idx = np.concatenate([sel_l, sel_r])
    ecc_deg = np.concatenate([np.linspace(0.5, 10.0, n_rings), np.linspace(0.5, 10.0, n_rings)])
    coords_mm = np.asarray(surf.vertices[patch_idx], dtype=np.float64)
    lh_steps = np.linalg.norm(np.diff(coords_mm[:n_rings], axis=0), axis=1)
    ecc_mm = cort_eccen_mm(ecc_deg)
    return {
        "patch_idx": patch_idx,
        "coords_mm": coords_mm,
        "ecc_deg": ecc_deg,
        "ecc_mm": ecc_mm,
        "ring_arc_mm": np.array(float(np.sum(lh_steps)), dtype=np.float64),
        "ring_step_median_mm": np.array(float(np.median(lh_steps)), dtype=np.float64),
        "ecc_span_mm": np.array(float(ecc_mm[n_rings - 1] - ecc_mm[0]), dtype=np.float64),
        "eeg_gain": np.asarray(eeg62[:, patch_idx], dtype=np.float64),
        "meg_gain": np.asarray(meg_clean[:, patch_idx], dtype=np.float64),
        "n_rings": np.array(n_rings, dtype=np.int64),
        "n_v1_total": np.array(len(v1_l) + len(v1_r), dtype=np.int64),
    }


def build_wave_mode_weights(mode: str, n_rings: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Build directed eccentricity coupling weights and tract lengths for V1 wave topologies."""
    n_v = 2 * n_rings
    w = np.zeros((n_v, n_v), dtype=np.float64)
    lengths = np.full((n_v, n_v), 12.0, dtype=np.float64)
    for offset in (0, n_rings):
        for i in range(n_rings):
            _fill_ring_edges(w, offset, i, n_rings, mode)
    return w, lengths


def _fill_ring_edges(w: np.ndarray, offset: int, i: int, n_rings: int, mode: str) -> None:
    """Populate directed eccentricity ring edges.

    Note: ``TRAV_OUT`` leaves ring ``0`` (fovea) and ``TRAV_IN`` leaves ring
    ``n_rings - 1`` (periphery) as open noise-driven source boundaries.
    ``STANDING`` uses reflecting boundary weight ``1.0`` at both ends so every
    ring has unit row-sum.
    """
    if mode == "TRAV_OUT" and i > 0:
        w[offset + i, offset + i - 1] = 1.0
    elif mode == "TRAV_IN" and i < n_rings - 1:
        w[offset + i, offset + i + 1] = 1.0
    elif mode == "STANDING":
        if i == 0 and n_rings > 1:
            w[offset + i, offset + i + 1] = 1.0
        elif i == n_rings - 1 and n_rings > 1:
            w[offset + i, offset + i - 1] = 1.0
        else:
            if i > 0:
                w[offset + i, offset + i - 1] = 0.5
            if i < n_rings - 1:
                w[offset + i, offset + i + 1] = 0.5


def complex_sensor_vector(sensor_ts: np.ndarray, times_s: np.ndarray, freq_hz: float = 5.0) -> np.ndarray:
    """Compute narrowband complex DFT phasor vector across sensors at *freq_hz*."""
    ref = np.exp(-1j * 2.0 * np.pi * freq_hz * times_s)
    return (sensor_ts * ref[None, :]).mean(axis=1)


def complex_r2(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Squared magnitude of complex Pearson correlation (matching Grabot et al., 2025 ``numpy.corrcoef``)."""
    a = np.asarray(vec_a, dtype=np.complex128)
    b = np.asarray(vec_b, dtype=np.complex128)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-30
    return float(np.abs(np.vdot(a, b) / denom) ** 2)


def compute_confusion_matrix(phasors: Dict[str, np.ndarray], modes: Sequence[str] = WAVE_MODES) -> np.ndarray:
    """Build symmetric complex ``R²`` similarity matrix across wave modes."""
    n = len(modes)
    mat = np.zeros((n, n), dtype=np.float64)
    for ri, m1 in enumerate(modes):
        for ci, m2 in enumerate(modes):
            mat[ri, ci] = complex_r2(phasors[m1], phasors[m2])
    return mat


def discriminability_index(mat: np.ndarray) -> float:
    """Mean diagonal minus mean off-diagonal complex ``R²`` separation score."""
    off = mat[~np.eye(mat.shape[0], dtype=bool)]
    return float(np.diag(mat).mean() - off.mean())


def measure_source_wave_direction(
    src_ring_ts: np.ndarray, dt_s: float, ecc_mm: np.ndarray
) -> Dict[str, float]:
    """Compute adjacent-ring circular phase gradient along left-hemisphere V1 eccentricity rings.

    Computes local ``Δφ(i+1 - i)`` directly between neighboring rings along the
    1D eccentricity chain (``waves.detect_phase_waves`` now also supports 1D chains
    using ``min(2, n_nodes - 1)`` neighbors): ``TRAV_OUT`` (fovea -> periphery)
    has ``Δφ < 0`` and ``v_x > 0``; ``TRAV_IN`` has ``Δφ > 0`` and ``v_x < 0``.
    """
    centered = src_ring_ts - np.mean(src_ring_ts, axis=0, keepdims=True)
    phases = np.angle(signal.hilbert(centered, axis=0))
    dphi = np.angle(np.exp(1j * np.diff(phases, axis=1)))
    dphi_med = float(np.angle(np.mean(np.exp(1j * dphi))))
    coh = float(np.abs(np.mean(np.exp(1j * dphi))))
    dphi_dt = np.angle(np.exp(1j * np.diff(phases, axis=0))) / dt_s
    omega_med = float(np.median(dphi_dt))
    dx_med = float(np.median(np.diff(ecc_mm)))
    grad = dphi_med / max(dx_med, 1e-6)
    vel_x = float(-omega_med / grad) if abs(dphi_med) >= 0.05 else float("nan")
    return {
        "coherence": coh,
        "dphi_rad": dphi_med,
        "velocity_x": vel_x,
    }


def _draw_heatmap(
    ax,
    mat: np.ndarray,
    labels: Sequence[str],
    title: str,
    vmin: float,
    vmax: float,
    cmap: str,
    *,
    dark_low: bool = True,
) -> None:
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_title(title, fontsize=10, fontweight="bold")
    mid = vmin + 0.55 * (vmax - vmin)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            if dark_low:
                color = "black" if val > mid else "white"
            else:
                color = "white" if val > mid else "black"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=color, fontsize=8.5)
    plt.colorbar(im, ax=ax, shrink=0.78)


def plot_empirical_grabot(ds: Dict[str, object]) -> plt.Figure:
    """Plot empirical Grabot et al. (2025) V1 model-comparison R² and frequency specificity."""
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 3.8))
    tag = " [Synthetic Fallback]" if ds["is_synthetic"] else ""
    fig.suptitle(
        f"Grabot et al. (2025) — Empirical MEG/EEG V1 Wave Model Comparison (n={ds['n_subjects']}){tag}",
        fontsize=11.5,
        fontweight="bold",
    )
    cond_labels = [COND_LABELS[c] for c in CONDS]
    for ax, ch in zip(axes[:3], ("m", "g", "e")):
        mat = ds["cond_r2_mean"][ch]
        _draw_heatmap(ax, mat, cond_labels, f"{CHAN_LABELS[ch]} Cross-Cond R²", 0.25, 0.70, "viridis")
        ax.set_xlabel("Model prediction")
        ax.set_ylabel("Empirical condition")

    ax_f = axes[3]
    tfs = np.asarray(ds["temp_freqs"])
    sfs = np.asarray(ds["spat_freqs"])
    colors = {"m": "#2b6cb0", "g": "#2f855a", "e": "#c53030"}
    sf_idx = int(np.argmin(np.abs(sfs - 0.05)))
    for ch in ("m", "g", "e"):
        curve = np.asarray(ds["freq_r2_mean"][ch])[:, sf_idx]
        ax_f.plot(tfs, curve, marker="o", lw=2.0, color=colors[ch], label=CHAN_LABELS[ch])
    ax_f.set_xlabel("Temporal frequency (Hz)")
    ax_f.set_ylabel("Mean R² (SF = 0.05 cyc/mm)")
    ax_f.set_title("Frequency Specificity", fontsize=10, fontweight="bold")
    ax_f.legend(frameon=False, fontsize=8.5)
    ax_f.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_tvb_dual_meeg(
    patch: Dict[str, np.ndarray],
    sim_eeg_mat: np.ndarray,
    sim_meg_mat: np.ndarray,
    sim_comb_mat: np.ndarray,
    cvs: np.ndarray,
    disc_eeg: np.ndarray,
    disc_meg: np.ndarray,
    emp_cond_mat: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot TVB cortex_16384 V1 patch geometry, EEG/MEG confusion matrices, and velocity sweep."""
    fig, axes = plt.subplots(1, 4, figsize=(16.8, 3.9))
    fig.suptitle(
        "TVB cortex_16384 V1 Patch — Simultaneous EEG-62 & MEG-248 Traveling-Wave Disambiguation",
        fontsize=11.5,
        fontweight="bold",
    )
    coords = patch["coords_mm"]
    sc = axes[0].scatter(coords[:, 0], coords[:, 2], c=patch["ecc_mm"], cmap="plasma", s=55, edgecolor="k", lw=0.4)
    axes[0].set_xlabel("Posterior–Anterior x (mm)")
    axes[0].set_ylabel("Superior–Inferior z (mm)")
    axes[0].set_title("Bilateral V1 Patch (32 verts)", fontsize=10, fontweight="bold")
    plt.colorbar(sc, ax=axes[0], shrink=0.78, label="Cort. ecc. (mm)")
    axes[0].grid(alpha=0.25)

    m_labels = [MODE_LABELS[m] for m in WAVE_MODES]
    _draw_heatmap(axes[1], sim_eeg_mat, m_labels, f"TVB EEG-62 R² (D={discriminability_index(sim_eeg_mat):.2f})", 0.0, 1.0, "magma")
    _draw_heatmap(axes[2], sim_meg_mat, m_labels, f"TVB MEG-248 R² (D={discriminability_index(sim_meg_mat):.2f})", 0.0, 1.0, "magma")

    axes[3].plot(cvs, disc_meg, marker="s", lw=2.0, color="#2b6cb0", label="TVB MEG-248")
    axes[3].plot(cvs, disc_eeg, marker="o", lw=2.0, color="#c53030", label="TVB EEG-62")
    d_comb = discriminability_index(sim_comb_mat)
    axes[3].scatter([0.6], [d_comb], marker="D", s=46, color="#2f855a", zorder=4, label=f"Combined (cv=0.6: {d_comb:.2f})")
    axes[3].axhline(discriminability_index(emp_cond_mat["m"]), color="#2b6cb0", ls="--", lw=1.2, label="Emp. MEG-Mag")
    axes[3].axhline(discriminability_index(emp_cond_mat["e"]), color="#c53030", ls="--", lw=1.2, label="Emp. EEG")
    axes[3].set_xlabel("Conduction velocity (m/s)")
    axes[3].set_ylabel("Discriminability (diag − off-diag R²)")
    axes[3].set_title("Velocity Sweep vs. Empirical", fontsize=10, fontweight="bold")
    axes[3].legend(
        frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
        fontsize=6.8, loc="center", bbox_to_anchor=(0.50, 0.39),
    )
    axes[3].grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig
