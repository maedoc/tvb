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
"""ENIGMA-Epilepsy atrophy-informed companion extension to Larivière et al. (2022), Nat. Commun. 13:4320.

Loads live ENIGMA-Epilepsy summary statistics (68 cortical thickness + 14
subcortical volume ROIs across ``allepi``, ``gge``, ``tlemtsl``, ``tlemtsr``)
paired with the matching 82x82 HCP structural and functional connectomes from
``MICA-MNI/ENIGMA``. Provides graph-theoretic hub/robustness metrics via
``tvb.analyzers.graph``, companion neighbor-atrophy epicenter correlations (noting
that 13:4320 itself studies structural covariance + AHBA risk genes and Supp. Fig. 2
shows atrophy does not explain covariance changes), and plotting for the illustrative
TVB ``Epileptor2D`` whole-brain model and virtual resection sweep.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.sparse.csgraph import shortest_path
from tvb.analyzers import graph
from tvb.datatypes.connectivity import Connectivity

from . import data_utils

ENIGMA_RAW_BASE = (
    "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/datasets"
)
SYNDROMES = ("allepi", "gge", "tlemtsl", "tlemtsr")
SYNDROME_TITLES = {
    "allepi": "All Epilepsies",
    "gge": "Generalized (GGE)",
    "tlemtsl": "Left TLE (L-TLE)",
    "tlemtsr": "Right TLE (R-TLE)",
}
VENTRICLE_LABELS = {"LLatVent", "RLatVent"}


def _read_enigma_csv(path: Path, exclude: Sequence[str] = ()) -> Tuple[List[str], np.ndarray]:
    """Read ROI labels and ``d_icv`` Cohen's d vector from an ENIGMA CSV."""
    labels: List[str] = []
    vals: List[float] = []
    skip = set(exclude)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            name = row["Structure"].strip()
            if name in skip:
                continue
            labels.append(name)
            vals.append(float(row["d_icv"]))
    return labels, np.asarray(vals, dtype=np.float64)


def _align_vector(
    target_labels: Sequence[str],
    src_labels: Sequence[str],
    src_vals: np.ndarray,
) -> np.ndarray:
    """Reorder *src_vals* to match *target_labels* exactly."""
    lookup = dict(zip(src_labels, src_vals))
    return np.asarray([lookup[lbl] for lbl in target_labels], dtype=np.float64)


def _synthetic_enigma_fallback(seed: int = 42) -> Dict[str, object]:
    """Construct a synthetic 82-ROI ENIGMA-Epilepsy bundle when offline."""
    rng = np.random.default_rng(seed)
    n_ctx, n_sub = 68, 14
    n = n_ctx + n_sub
    ctx_labels = [f"L_ctx_{i:02d}" for i in range(34)] + [f"R_ctx_{i:02d}" for i in range(34)]
    sub_names = ["accumb", "amyg", "caud", "hippo", "pal", "put", "thal"]
    labels = ctx_labels + [f"L{s}" for s in sub_names] + [f"R{s}" for s in sub_names]
    raw = rng.exponential(1.0, size=(n, n))
    sc = 0.5 * (raw + raw.T)
    sc[sc < np.quantile(sc, 0.7)] = 0.0
    np.fill_diagonal(sc, 0.0)
    fc = np.clip(0.35 * sc / max(sc.max(), 1e-6) + 0.05 * rng.random((n, n)), 0.0, 1.0)
    fc = 0.5 * (fc + fc.T)
    np.fill_diagonal(fc, 0.0)
    d_maps = {
        "allepi": -0.25 + rng.normal(0.0, 0.12, n),
        "gge": -0.18 + rng.normal(0.0, 0.12, n),
        "tlemtsl": -0.20 + rng.normal(0.0, 0.12, n),
        "tlemtsr": -0.20 + rng.normal(0.0, 0.12, n),
    }
    d_maps["tlemtsl"][labels.index("Lhippo")] = -1.73
    d_maps["tlemtsr"][labels.index("Rhippo")] = -1.68
    d_maps["gge"][labels.index("Lthal")] = -0.62
    d_maps["gge"][labels.index("Rthal")] = -0.64
    return {"labels": labels, "sc": sc, "fc": fc, "d_icv": d_maps, "source": "synthetic"}


def _load_enigma_real_files() -> Dict[str, object]:
    """Download and align ENIGMA-Epilepsy 82-ROI CSVs and HCP connectomes."""
    cdir = data_utils.cache_dir("lariviere2022")
    mat_base = f"{ENIGMA_RAW_BASE}/matrices/hcp_connectivity"
    stat_base = f"{ENIGMA_RAW_BASE}/summary_statistics"
    sc_path = data_utils.ensure_file(f"{mat_base}/strucMatrix_with_sctx.csv", cdir / "strucMatrix_with_sctx.csv")
    fc_path = data_utils.ensure_file(f"{mat_base}/funcMatrix_with_sctx.csv", cdir / "funcMatrix_with_sctx.csv")
    lbl_path = data_utils.ensure_file(f"{mat_base}/strucLabels_with_sctx.csv", cdir / "strucLabels_with_sctx.csv")
    labels = [tok.strip() for tok in lbl_path.read_text(encoding="utf-8").strip().split(",") if tok.strip()]
    sc = np.loadtxt(sc_path, delimiter=",", dtype=np.float64)
    fc = np.loadtxt(fc_path, delimiter=",", dtype=np.float64)
    np.fill_diagonal(sc, 0.0)
    np.fill_diagonal(fc, 0.0)
    d_maps: Dict[str, np.ndarray] = {}
    for syn in SYNDROMES:
        ct_p = data_utils.ensure_file(f"{stat_base}/{syn}_case-controls_CortThick.csv", cdir / f"{syn}_case-controls_CortThick.csv")
        sv_p = data_utils.ensure_file(f"{stat_base}/{syn}_case-controls_SubVol.csv", cdir / f"{syn}_case-controls_SubVol.csv")
        ct_lbl, ct_val = _read_enigma_csv(ct_p)
        sv_lbl, sv_val = _read_enigma_csv(sv_p, exclude=VENTRICLE_LABELS)
        d_maps[syn] = _align_vector(labels, ct_lbl + sv_lbl, np.concatenate([ct_val, sv_val]))
    return {"labels": labels, "sc": sc, "fc": fc, "d_icv": d_maps, "source": "live"}


def load_lariviere2022_data() -> Dict[str, object]:
    """Load live ENIGMA-Epilepsy 82-ROI data with synthetic fallback."""
    try:
        return _load_enigma_real_files()
    except Exception as exc:
        warnings.warn(
            f"Falling back to synthetic lariviere2022 data ({type(exc).__name__}: {exc}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_enigma_fallback()


def build_enigma82_connectivity(sc: np.ndarray, labels: Sequence[str]) -> Connectivity:
    """Wrap the 82x82 HCP SC matrix into a TVB Connectivity object."""
    w = 0.5 * (np.asarray(sc, dtype=np.float64) + np.asarray(sc, dtype=np.float64).T)
    np.fill_diagonal(w, 0.0)
    w_norm = w / max(float(w.max()), 1e-12)
    conn = Connectivity(
        weights=w_norm,
        # Dimensionless topological inverse-weight proxy (HCP fiber lengths in mm are not bundled in ENIGMA).
        tract_lengths=np.where(w > 0.0, 1.0 / np.maximum(w_norm, 1e-3), 0.0),
        region_labels=np.asarray(list(labels)),
        centres=np.zeros((w.shape[0], 3), dtype=np.float64),
        speed=np.array([10.0]),
    )
    conn.configure()
    return conn


def compute_graph_metrics(conn: Connectivity, density: float = 0.20) -> Dict[str, np.ndarray]:
    """Compute hubness and targeted-deletion robustness via ``tvb.analyzers.graph``."""
    w = np.asarray(conn.weights, dtype=np.float64).copy()
    np.fill_diagonal(w, 0.0)
    iu = np.triu_indices(w.shape[0], k=1)
    thresh = float(np.quantile(w[iu], 1.0 - density))
    adj = (w >= thresh).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    bc = np.asarray(graph.betweenness_bin(adj), dtype=np.float64)
    eff_glob = float(graph.efficiency_bin(adj))
    eff_loc = np.asarray(graph.efficiency_bin(adj, compute_local_efficiency=True), dtype=np.float64).ravel()
    # Unthresholded (w > 0) intact baseline matching sequential_targeted_deletion's internal graph
    adj_full = (w > 0.0).astype(np.float64)
    np.fill_diagonal(adj_full, 0.0)
    eff_full_0 = float(graph.efficiency_bin(adj_full))
    # Delegate directly to fixed tvb.analyzers.graph.sequential_targeted_deletion
    # (binarizes BC adjacency on w > 0 and masks already-removed nodes).
    _, _, _, glob_eff_curve, lcc_curve = graph.sequential_targeted_deletion(conn, conn.number_of_regions)
    cost = np.where(w > 0.0, 1.0 / np.maximum(w, 1e-6), 0.0)
    sp_dist = shortest_path(cost, directed=False)
    return {
        "adj": adj,
        "strength": w.sum(axis=1),
        "degree": adj.sum(axis=1),
        "betweenness": bc,
        "eff_global": np.array([float(eff_glob)]),
        "eff_global_full": np.array([eff_full_0]),
        "eff_local": np.asarray(eff_loc, dtype=np.float64),
        "sp_dist": sp_dist,
        "del_global_eff": np.asarray(glob_eff_curve, dtype=np.float64),
        "del_lcc": np.asarray(lcc_curve, dtype=np.float64),
    }


def _weighted_neighbor_mean(mat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Compute row-weighted average of *vec* across connected neighbors."""
    w = np.maximum(mat, 0.0).copy()
    np.fill_diagonal(w, 0.0)
    denom = np.maximum(w.sum(axis=1), 1e-12)
    return (w @ vec) / denom


def compute_epicenter_stats(
    d_maps: Dict[str, np.ndarray],
    sc: np.ndarray,
    fc: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, Dict[str, object]]:
    """Compute neighbor-atrophy correlations and epicenter rankings per syndrome."""
    out: Dict[str, Dict[str, object]] = {}
    for syn, d_vec in d_maps.items():
        nb_sc = _weighted_neighbor_mean(sc, d_vec)
        nb_fc = _weighted_neighbor_mean(fc, d_vec)
        r_sc = float(stats.pearsonr(d_vec, nb_sc).statistic)
        r_fc = float(stats.pearsonr(d_vec, nb_fc).statistic)
        # Epicenter likelihood: most atrophied node whose SC/FC neighbors are also atrophied
        epi_score = -0.5 * (
            (d_vec - d_vec.mean()) / max(d_vec.std(), 1e-8)
            + (nb_sc - nb_sc.mean()) / max(nb_sc.std(), 1e-8)
        )
        top_idx = int(np.argmax(epi_score))
        out[syn] = {
            "nb_sc": nb_sc,
            "nb_fc": nb_fc,
            "r_sc": r_sc,
            "r_fc": r_fc,
            "top_idx": top_idx,
            "top_label": str(labels[top_idx]),
            "epi_score": epi_score,
        }
    return out


def compute_recruitment_metrics(
    x1_trace: np.ndarray,
    t_ms: np.ndarray,
    threshold: float = -0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return boolean seizing mask and first-crossing onset time (ms or NaN)."""
    above = x1_trace > threshold
    seizing = above.any(axis=0)
    first_idx = np.argmax(above, axis=0)
    onset_ms = np.where(seizing, t_ms[first_idx], np.nan)
    return seizing, onset_ms


def build_syndrome_x0(
    d_vec: np.ndarray,
    x0_base: float = -2.14,
    k_atrophy: float = 0.36,
) -> np.ndarray:
    """Map empirical ENIGMA ``d_icv`` atrophy to Epileptor2D epileptogenicity ``x0``."""
    atrophy = np.maximum(0.0, -np.asarray(d_vec, dtype=np.float64))
    return np.clip(x0_base + k_atrophy * atrophy, -2.5, -1.45)


def plot_empirical_enigma(
    data: Dict[str, object],
    epi_stats: Dict[str, Dict[str, object]],
) -> plt.Figure:
    """Plot syndrome atrophy profiles and SC/FC neighbor-atrophy correlations."""
    labels = data["labels"]
    d_maps = data["d_icv"]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))

    focus_rois = ["Lhippo", "Rhippo", "Lthal", "Rthal", "Lamyg", "Ramyg", "L_entorhinal", "R_entorhinal"]
    idx = [labels.index(r) for r in focus_rois if r in labels]
    short = [labels[i].replace("_", " ") for i in idx]
    x = np.arange(len(idx))
    width = 0.2
    colors = {"allepi": "#4c72b0", "gge": "#55a868", "tlemtsl": "#c44e52", "tlemtsr": "#8172b3"}
    for k, syn in enumerate(SYNDROMES):
        axes[0].bar(x + (k - 1.5) * width, d_maps[syn][idx], width, label=SYNDROME_TITLES[syn], color=colors[syn])
    axes[0].axhline(0.0, color="k", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel(r"Cohen's $d_{\mathrm{ICV}}$")
    axes[0].set_title("Key Temporolimbic & Thalamic Atrophy")
    axes[0].legend(fontsize=7)

    syn_names = [SYNDROME_TITLES[s] for s in SYNDROMES]
    r_sc = [epi_stats[s]["r_sc"] for s in SYNDROMES]
    r_fc = [epi_stats[s]["r_fc"] for s in SYNDROMES]
    xs = np.arange(len(SYNDROMES))
    axes[1].bar(xs - 0.18, r_sc, 0.34, label="SC neighbors", color="#2b8cbe")
    axes[1].bar(xs + 0.18, r_fc, 0.34, label="FC neighbors", color="#e34a33")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(syn_names, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel(r"Pearson $r$ (node vs neighbor $d_{\mathrm{ICV}}$)")
    axes[1].set_title("Network-Based Atrophy Coupling")
    axes[1].legend(fontsize=8)

    ltle = d_maps["tlemtsl"]
    nb_sc = epi_stats["tlemtsl"]["nb_sc"]
    axes[2].scatter(nb_sc, ltle, s=20, alpha=0.75, color="#c44e52")
    if "Lhippo" in labels:
        lh = labels.index("Lhippo")
        axes[2].scatter([nb_sc[lh]], [ltle[lh]], s=80, color="k", zorder=5, label="Lhippo")
    axes[2].set_xlabel(r"SC-weighted neighbor $d_{\mathrm{ICV}}$")
    axes[2].set_ylabel(r"Regional $d_{\mathrm{ICV}}$ (L-TLE)")
    axes[2].set_title(f"L-TLE Epicenter Correlation (r = {epi_stats['tlemtsl']['r_sc']:.3f})")
    axes[2].legend(fontsize=8)
    fig.suptitle("ENIGMA-Epilepsy 82-ROI Empirical Atrophy & Epicenter Coupling", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_graph_robustness(
    gmetrics: Dict[str, np.ndarray],
    d_tle: np.ndarray,
) -> plt.Figure:
    """Plot SC hubness vs atrophy and masked targeted-deletion robustness curves."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    n_del = gmetrics["del_global_eff"].shape[0]
    n_nodes = len(d_tle)
    if "eff_global_full" in gmetrics:
        eff0 = np.full((1, 3), float(gmetrics["eff_global_full"][0]), dtype=np.float64)
        lcc0 = np.full((1, 3), float(n_nodes), dtype=np.float64)
        eff_plot = np.vstack([eff0, gmetrics["del_global_eff"]])
        lcc_plot = np.vstack([lcc0, gmetrics["del_lcc"]])
        steps = np.arange(0, n_del + 1)
    else:
        eff_plot = gmetrics["del_global_eff"]
        lcc_plot = gmetrics["del_lcc"]
        steps = np.arange(1, n_del + 1)
    for col, lbl, colr, ls, lw in [
        (0, "Strength", "#1f77b4", "-", 2.4),
        (1, "Degree", "#2ca02c", "--", 2.0),
        (2, "Betweenness", "#d62728", ":", 2.1),
    ]:
        axes[0].plot(steps, eff_plot[:, col], lw=lw, ls=ls, label=lbl, color=colr)
        axes[1].plot(steps, lcc_plot[:, col], lw=lw, ls=ls, label=lbl, color=colr)
    axes[0].set_title("Global Efficiency (unthresholded w > 0)")
    axes[0].set_xlabel("Nodes removed")
    axes[0].set_ylabel("Global efficiency")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Largest Connected Component (w > 0)")
    axes[1].set_xlabel("Nodes removed")
    axes[1].set_ylabel("LCC size")
    axes[1].legend(fontsize=8)

    r_bc = float(stats.pearsonr(gmetrics["betweenness"], d_tle).statistic)
    axes[2].scatter(gmetrics["betweenness"], d_tle, s=22, alpha=0.7, color="#8c564b")
    axes[2].set_xlabel("Binary betweenness centrality")
    axes[2].set_ylabel(r"L-TLE $d_{\mathrm{ICV}}$")
    axes[2].set_title(f"Hub Vulnerability (r = {r_bc:.3f})")
    fig.suptitle("Connectome Hub Architecture & Virtual Lesion Robustness", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_epileptor_and_resection(
    t_ms: np.ndarray,
    x1_traces: Dict[str, np.ndarray],
    resection_res: Dict[str, Dict[str, float]],
    sweep_summary: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot Epileptor2D seizure rasters, Ks sweep, and virtual resection impact."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    im = axes[0].imshow(
        x1_traces["tlemtsl"].T,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-2.1,
        vmax=0.6,
        extent=[t_ms[0] / 1000.0, t_ms[-1] / 1000.0, 0, x1_traces["tlemtsl"].shape[1]],
    )
    fig.colorbar(im, ax=axes[0], label=r"Fast variable $x_1$")
    axes[0].axhline(71, color="w", ls="--", lw=0.7, alpha=0.8)
    axes[0].axhline(74, color="#111827", ls=":", lw=0.9, alpha=0.85)
    axes[0].text(0.15, 67.5, "Lhippo (71)", color="w", fontsize=6.5, fontweight="bold")
    axes[0].text(0.15, 76.0, "Lthal (74)", color="#111827", fontsize=6.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.75, edgecolor="none"))
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("ENIGMA ROI index (0–81)")
    axes[0].set_title("TVB Epileptor2D Spread (L-TLE, Ks=-0.10)")

    ks_vals = sweep_summary["ks_vals"]
    for syn, colr in [("tlemtsl", "#c44e52"), ("tlemtsr", "#8172b3"), ("gge", "#55a868")]:
        axes[1].plot(np.abs(ks_vals), sweep_summary[syn], "o-", lw=2.0, color=colr, label=SYNDROME_TITLES[syn])
    axes[1].set_xlabel(r"Coupling strength $|K_s|$")
    axes[1].set_ylabel("Recruited nodes (/82)")
    axes[1].set_title("nb.sweep Recruitment Threshold")
    axes[1].legend(fontsize=8)

    syns = ["tlemtsl", "tlemtsr", "gge"]
    xs = np.arange(len(syns))
    w = 0.25
    intact = [resection_res[s]["intact"] for s in syns]
    epi_cut = [resection_res[s]["epicenter_resected"] for s in syns]
    rnd_cut = [resection_res[s]["control_resected"] for s in syns]
    axes[2].bar(xs - w, intact, w, label="Intact", color="#4c72b0")
    axes[2].bar(xs, epi_cut, w, label="Epicenter cut", color="#55a868")
    axes[2].bar(xs + w, rnd_cut, w, label="Control cut", color="#c44e52")
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([SYNDROME_TITLES[s] for s in syns], rotation=15, fontsize=8)
    axes[2].set_ylabel("Recruited nodes (/82)")
    axes[2].set_title("Virtual Resection Comparison")
    axes[2].legend(fontsize=8)
    fig.suptitle("TVB Epileptor2D Whole-Brain Propagation & Virtual Resection", fontweight="bold")
    fig.tight_layout()
    return fig
