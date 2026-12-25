# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Shafiei et al. (2020) intrinsic fMRI dynamics hierarchy (hctsa) helpers.

Reference:
    Shafiei, G., Markello, R. D., Vos de Wael, R., Bernhardt, B. C.,
    Fulcher, B. D., & Mišić, B. (2020). Topographic gradients of intrinsic
    dynamics across neocortex. eLife, 9, e62116.
    https://doi.org/10.7554/eLife.62116
"""

from __future__ import annotations

import pathlib
import urllib.error
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr

from . import data_utils

SHAFIEI_RAW_BASE = (
    "https://raw.githubusercontent.com/gshafiei/shafiei_hctsa_manuscript/main/data"
)
SHAFIEI_FILES = {
    "discov_FC_average_Schaefer400.npy": f"{SHAFIEI_RAW_BASE}/discov_FC_average_Schaefer400.npy",
    "discov_wei_consensusSC_Schaefer400.npy": f"{SHAFIEI_RAW_BASE}/discov_wei_consensusSC_Schaefer400.npy",
    "discov_distance_Schaefer400_matlab.mat": f"{SHAFIEI_RAW_BASE}/discov_distance_Schaefer400_matlab.mat",
    "discov_myelination_Schaefer400.npy": f"{SHAFIEI_RAW_BASE}/discov_myelination_Schaefer400.npy",
    "discov_avgtsn_Schaefer400.npy": f"{SHAFIEI_RAW_BASE}/discov_avgtsn_Schaefer400.npy",
    "discov_avgFeatMat_Schaefer400.npy": f"{SHAFIEI_RAW_BASE}/discov_avgFeatMat_Schaefer400.npy",
    "Schaefer2018_400Parcels_17Networks_order_info.txt": (
        f"{SHAFIEI_RAW_BASE}/schaefer/HCP/fslr32k/gifti/"
        "Schaefer2018_400Parcels_17Networks_order_info.txt"
    ),
}
SYSTEM_ORDER = (
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "TempPar",
    "Cont",
    "Limbic",
    "Default",
)
SYSTEM_COLORS = {
    "Vis": "#781286",
    "SomMot": "#4682B4",
    "DorsAttn": "#00760E",
    "SalVentAttn": "#C43AFA",
    "TempPar": "#0D47A1",
    "Cont": "#E69422",
    "Limbic": "#DCF8A4",
    "Default": "#CD3E4E",
}
_FALLBACK_EXC = (urllib.error.URLError, TimeoutError, OSError, RuntimeError)


def _parse_system_labels(order_path: pathlib.Path) -> List[str]:
    lines = order_path.read_text(encoding="utf-8", errors="replace").splitlines()
    raw_names = lines[0::2]
    systems: List[str] = []
    for name in raw_names:
        parts = name.split("_")
        tok = parts[2] if len(parts) >= 3 else "Default"
        match = next((s for s in SYSTEM_ORDER if tok.startswith(s)), "Default")
        systems.append(match)
    return systems


def _synthetic_shafiei_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    n = 120
    myel = rng.normal(1.75, 0.18, size=n)
    mz = (myel - myel.mean()) / myel.std()
    sc = rng.uniform(0.0, 1.0, size=(n, n)) ** 3
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    dist = rng.uniform(10.0, 140.0, size=(n, n))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    fc = np.clip(0.35 * sc + rng.normal(0.1, 0.15, size=(n, n)), -0.3, 1.0)
    fc = 0.5 * (fc + fc.T)
    np.fill_diagonal(fc, 1.0)
    tsn = np.clip(0.4 * np.outer(-mz, -mz) + rng.normal(0.0, 0.2, size=(n, n)), -1.0, 1.0)
    np.fill_diagonal(tsn, 1.0)
    feat = -np.outer(mz, rng.normal(1.0, 0.3, size=60)) + rng.normal(0.0, 0.5, size=(n, 60))
    systems = [SYSTEM_ORDER[i % len(SYSTEM_ORDER)] for i in range(n)]
    return {
        "sc": sc,
        "fc": fc,
        "dist": dist,
        "myel": myel,
        "tsn": tsn,
        "feat": feat,
        "systems": systems,
        "is_synthetic": True,
    }


def load_shafiei2020_dataset() -> Dict[str, object]:
    """Load Schaefer-400 SC, FC, distance, myelin, TSN, and ``hctsa`` feature matrix."""
    sdir = data_utils.cache_dir("shafiei2020")
    try:
        for fname, url in SHAFIEI_FILES.items():
            data_utils.ensure_file(url, sdir / fname)
        sc = np.asarray(np.load(sdir / "discov_wei_consensusSC_Schaefer400.npy"), dtype=np.float64)
        sc = 0.5 * (np.maximum(sc, 0.0) + np.maximum(sc.T, 0.0))
        np.fill_diagonal(sc, 0.0)
        fc = np.asarray(np.load(sdir / "discov_FC_average_Schaefer400.npy"), dtype=np.float64)
        dist = np.asarray(
            loadmat(sdir / "discov_distance_Schaefer400_matlab.mat")["distance"],
            dtype=np.float64,
        )
        myel_2d = np.asarray(np.load(sdir / "discov_myelination_Schaefer400.npy"), dtype=np.float64)
        tsn = np.asarray(np.load(sdir / "discov_avgtsn_Schaefer400.npy"), dtype=np.float64)
        feat = np.asarray(np.load(sdir / "discov_avgFeatMat_Schaefer400.npy"), dtype=np.float64)
        systems = _parse_system_labels(sdir / "Schaefer2018_400Parcels_17Networks_order_info.txt")
        return {
            "sc": sc,
            "fc": fc,
            "dist": dist,
            "myel": myel_2d.mean(axis=0),
            "tsn": tsn,
            "feat": feat,
            "systems": systems,
            "is_synthetic": False,
        }
    except _FALLBACK_EXC as exc:
        warnings.warn(
            f"shafiei2020 download failed ({exc}); using deterministic synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_shafiei_fallback()


def compute_feature_pca(feat_mat: np.ndarray, myelin: np.ndarray) -> Dict[str, np.ndarray]:
    """Run SVD PCA on z-scored ``hctsa`` features; orient PC1 opposite to myelin."""
    std = np.std(feat_mat, axis=0)
    keep = std > 1e-12
    fz = (feat_mat[:, keep] - np.mean(feat_mat[:, keep], axis=0)) / std[keep]
    fz = fz[:, np.all(np.isfinite(fz), axis=0)]
    u, s, _ = np.linalg.svd(fz, full_matrices=False)
    var_exp = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    pc1 = u[:, 0] * s[0]
    pc2 = u[:, 1] * s[1]
    pc3 = u[:, 2] * s[2]
    # Orient PC1 so positive values align with lower T1w/T2w myelin (ventromedial/limbic end,
    # which shows lower autocorrelation in Shafiei et al., 2020 Fig. 3c).
    if float(np.corrcoef(pc1, myelin)[0, 1]) > 0.0:
        pc1 = -pc1
    return {"pc1": pc1, "pc2": pc2, "pc3": pc3, "var_exp": var_exp}


def compute_lag_ac(ts_tn: np.ndarray, lag: int = 1) -> np.ndarray:
    """Compute column-wise lag-``lag`` Pearson autocorrelation for ``(T, N)`` array."""
    x0 = ts_tn[:-lag] - ts_tn[:-lag].mean(axis=0, keepdims=True)
    x1 = ts_tn[lag:] - ts_tn[lag:].mean(axis=0, keepdims=True)
    num = np.sum(x0 * x1, axis=0)
    den = np.sqrt(np.maximum(np.sum(x0 ** 2, axis=0) * np.sum(x1 ** 2, axis=0), 1e-18))
    return num / den


def compute_lag1_ac(ts_tn: np.ndarray) -> np.ndarray:
    """Compute column-wise lag-1 Pearson autocorrelation for ``(T, N)`` array."""
    return compute_lag_ac(ts_tn, lag=1)


def compute_dist_surrogate_p(
    x: np.ndarray, y: np.ndarray, dist: np.ndarray, n_perm: int = 200, seed: int = 42
) -> Tuple[float, float]:
    """Compute Spearman ``r_s`` and a fast geodesic-distance-stratified null p-value.

    Permutes parcels within 5 equal-count distance-to-centroid strata (approximating
    spatial autocorrelation control without requiring cortical-surface spheres).
    """
    r_obs = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    # Use distance to parcel 0 (or mean geodesic embedding) to form spatial strata
    n = x.size
    d_ref = np.linalg.svd(dist - dist.mean(axis=0, keepdims=True), full_matrices=False)[0][:, 0]
    order = np.argsort(d_ref)
    n_bins = min(5, max(2, n // 40))
    bins = np.array_split(order, n_bins)
    null_ge = 0
    for _ in range(n_perm):
        xp = x.copy()
        for b in bins:
            xp[b] = rng.permutation(x[b])
        if abs(float(spearmanr(xp, y).statistic)) >= abs(r_obs):
            null_ge += 1
    p_val = float((null_ge + 1) / (n_perm + 1))
    return r_obs, p_val


def plot_fig1_empirical_gradients(
    pca: Dict[str, np.ndarray],
    myelin: np.ndarray,
    sc_str: np.ndarray,
    fc_str: np.ndarray,
    systems: List[str],
    dist: np.ndarray | None = None,
) -> plt.Figure:
    """Plot empirical hctsa PCA scree, network hierarchy, PC1 & PC2 vs. myelin, and FC strength."""
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.2), constrained_layout=True)

    ve = pca["var_exp"][:10] * 100.0
    axes[0, 0].bar(range(1, len(ve) + 1), ve, color="#3b6fb6", alpha=0.85)
    axes[0, 0].set_xlabel("Principal component")
    axes[0, 0].set_ylabel("Variance explained (%)")
    axes[0, 0].set_title(f"(a) hctsa PCA Scree (PC1={ve[0]:.1f}%, PC2={ve[1]:.1f}%)")

    sys_arr = np.asarray(systems)
    grouped = [pca["pc1"][sys_arr == name] for name in SYSTEM_ORDER]
    bp = axes[0, 1].boxplot(
        grouped,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.4},
    )
    for patch, name in zip(bp["boxes"], SYSTEM_ORDER):
        patch.set_facecolor(SYSTEM_COLORS[name])
        patch.set_alpha(0.78)
    axes[0, 1].set_xticks(range(1, len(SYSTEM_ORDER) + 1))
    axes[0, 1].set_xticklabels(SYSTEM_ORDER, rotation=28, fontsize=8.0)
    axes[0, 1].set_ylabel("PC1 score (oriented vs. −myelin)")
    axes[0, 1].set_title("(b) Intrinsic Dynamics PC1 by Network")

    grouped2 = [pca["pc2"][sys_arr == name] for name in SYSTEM_ORDER]
    bp2 = axes[0, 2].boxplot(
        grouped2,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.4},
    )
    for patch, name in zip(bp2["boxes"], SYSTEM_ORDER):
        patch.set_facecolor(SYSTEM_COLORS[name])
        patch.set_alpha(0.78)
    axes[0, 2].set_xticks(range(1, len(SYSTEM_ORDER) + 1))
    axes[0, 2].set_xticklabels(SYSTEM_ORDER, rotation=28, fontsize=8.0)
    axes[0, 2].set_ylabel("PC2 score (dynamic-range axis)")
    axes[0, 2].set_title("(c) Intrinsic Dynamics PC2 by Network")

    r_my = float(pearsonr(myelin, pca["pc1"]).statistic)
    rs_my = float(spearmanr(myelin, pca["pc1"]).statistic)
    axes[1, 0].scatter(myelin, pca["pc1"], s=16, alpha=0.68, color="#2a9d8f")
    m1, b1 = np.polyfit(myelin, pca["pc1"], 1)
    xs1 = np.linspace(float(myelin.min()), float(myelin.max()), 100)
    axes[1, 0].plot(xs1, m1 * xs1 + b1, color="#1f2937", linestyle="--", linewidth=1.6)
    axes[1, 0].set_xlabel("T1w/T2w cortical myelin")
    axes[1, 0].set_ylabel("PC1 score")
    axes[1, 0].set_title(f"(d) PC1 vs. Myelin (r={r_my:+.3f}, r_s={rs_my:+.3f})")

    r_my2 = float(pearsonr(myelin, pca["pc2"]).statistic)
    if dist is not None:
        rs_my2, p_my2 = compute_dist_surrogate_p(myelin, pca["pc2"], dist, n_perm=200, seed=42)
        p_tag = f", p_geo={p_my2:.3f}"
    else:
        rs_my2 = float(spearmanr(myelin, pca["pc2"]).statistic)
        p_tag = ""
    axes[1, 1].scatter(myelin, pca["pc2"], s=16, alpha=0.68, color="#8172B2")
    m2p, b2p = np.polyfit(myelin, pca["pc2"], 1)
    axes[1, 1].plot(xs1, m2p * xs1 + b2p, color="#1f2937", linestyle="--", linewidth=1.6)
    axes[1, 1].set_xlabel("T1w/T2w cortical myelin")
    axes[1, 1].set_ylabel("PC2 score")
    axes[1, 1].set_title(f"(e) PC2 vs. Myelin (r={r_my2:+.3f}, r_s={rs_my2:+.3f}{p_tag})")

    r_fc = float(pearsonr(fc_str, pca["pc1"]).statistic)
    r_sc = float(pearsonr(sc_str, pca["pc1"]).statistic)
    axes[1, 2].scatter(fc_str, pca["pc1"], s=16, alpha=0.68, color="#e76f51")
    m2, b2 = np.polyfit(fc_str, pca["pc1"], 1)
    xs2 = np.linspace(float(fc_str.min()), float(fc_str.max()), 100)
    axes[1, 2].plot(xs2, m2 * xs2 + b2, color="#1f2937", linestyle="--", linewidth=1.6)
    axes[1, 2].set_xlabel("Empirical FC node strength")
    axes[1, 2].set_ylabel("PC1 score")
    axes[1, 2].set_title(f"(f) PC1 vs. FC Strength (r={r_fc:+.3f}; SC r={r_sc:+.3f})")
    return fig


def plot_fig2_tsn_vs_sc_fc(sc: np.ndarray, fc: np.ndarray, tsn: np.ndarray) -> plt.Figure:
    """Compare empirical SC, FC, and Time-Series Similarity Network (TSN)."""
    iu = np.triu_indices(sc.shape[0], k=1)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2), constrained_layout=True)

    im0 = axes[0].imshow(np.log1p(sc), cmap="magma", aspect="auto")
    fig.colorbar(im0, ax=axes[0], shrink=0.82)
    axes[0].set_title("(a) log(1 + SC) Schaefer-400")

    im1 = axes[1].imshow(
        tsn, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-0.6, vcenter=0.0, vmax=1.0), aspect="auto"
    )
    fig.colorbar(im1, ax=axes[1], shrink=0.82)
    axes[1].set_title("(b) Empirical TSN")

    fc_u, tsn_u = fc[iu], tsn[iu]
    r_tf = float(pearsonr(fc_u, tsn_u).statistic)
    r_ts = float(pearsonr(np.log1p(sc[iu]), tsn_u).statistic)
    step = max(1, len(fc_u) // 5000)
    axes[2].scatter(fc_u[::step], tsn_u[::step], s=5, alpha=0.28, color="#3b6fb6")
    axes[2].set_xlabel("Empirical FC (r)")
    axes[2].set_ylabel("Empirical TSN (r)")
    axes[2].set_title(f"(c) TSN vs. FC (~5k edges; r={r_tf:+.3f}; log-SC r={r_ts:+.3f})")
    return fig


def plot_fig3_tvb_vs_empirical(
    myelin: np.ndarray,
    emp_pc1: np.ndarray,
    ana_homo_ac1: np.ndarray,
    ana_grad_ac1: np.ndarray,
    rww_homo_ac_fast: np.ndarray,
    rww_grad_ac_fast: np.ndarray,
    g_vals: np.ndarray,
    r_fc_rww_mean: np.ndarray,
    r_fc_rww_sd: np.ndarray,
    r_fc_ana_ref: float,
    rww_grad_ac_07s: np.ndarray | None = None,
    rww_grad_bold_ac1: np.ndarray | None = None,
    r_ac_fast_grad: np.ndarray | None = None,
    r_ac_fast_grad_sd: np.ndarray | None = None,
    selected_g: float | None = None,
    selected_g_homo: float | None = None,
    selected_g_grad_ac: float | None = None,
) -> plt.Figure:
    """Compare homogeneous vs. myelin-graded analytical and ReducedWongWang TVB models."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), constrained_layout=True)

    # (a) Analytical Lyapunov AC1 vs. myelin
    axes[0, 0].scatter(myelin, ana_homo_ac1, s=16, alpha=0.55, color="#94a3b8", label="Homogeneous (β=0)")
    axes[0, 0].scatter(myelin, ana_grad_ac1, s=16, alpha=0.72, color="#3b6fb6", label="Myelin-graded (β=0.20)")
    axes[0, 0].set_xlabel("T1w/T2w cortical myelin")
    axes[0, 0].set_ylabel("Analytical lag-1 AC (τ=0.72 s)")
    axes[0, 0].set_title("(a) Linearized AC vs. Myelin (winsorized mz)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)

    # (b) TVB ReducedWongWang neural S AC at biophysical lag τ = 0.10 s (= tau_s)
    axes[0, 1].scatter(myelin, rww_homo_ac_fast, s=16, alpha=0.55, color="#94a3b8", label="Homogeneous (β=0)")
    axes[0, 1].scatter(myelin, rww_grad_ac_fast, s=16, alpha=0.72, color="#e76f51", label="Myelin-graded (β=0.12)")
    r_sub_h = float(pearsonr(rww_homo_ac_fast, -myelin).statistic)
    r_sub_g = float(pearsonr(rww_grad_ac_fast, -myelin).statistic)
    g_g_lbl = selected_g_grad_ac if selected_g_grad_ac is not None else selected_g
    g_tag = f"G_h={selected_g_homo:.2f}, G_g={g_g_lbl:.2f}" if (g_g_lbl is not None and selected_g_homo is not None) else ""
    axes[0, 1].set_xlabel("T1w/T2w cortical myelin")
    axes[0, 1].set_ylabel("Simulated RWW AC (S, τ=0.10 s)")
    axes[0, 1].set_title(f"(b) Biophysical Lag τ=0.10 s ({g_tag}; r_g={r_sub_g:+.2f}, r_h={r_sub_h:+.2f})")
    axes[0, 1].legend(frameon=False, fontsize=8.5)

    # (c) Coupling G-sweep FC correlation vs. AC(0.10 s) myelin hierarchy (mean ± SD, 3 seeds)
    axes[1, 0].errorbar(
        g_vals, r_fc_rww_mean, yerr=r_fc_rww_sd, fmt="o-", color="#e76f51",
        lw=2.0, capsize=3, label="r(FC_S, FC_emp) ± SD",
    )
    if selected_g is not None:
        axes[1, 0].axvline(selected_g, color="#e76f51", linestyle=":", linewidth=1.3, label=f"Best FC G={selected_g:.2f}")
    axes[1, 0].axhline(r_fc_ana_ref, color="#3b6fb6", linestyle="--", linewidth=1.5, label=f"Ana graded FC ({r_fc_ana_ref:+.3f})")
    axes[1, 0].set_xlabel("Global coupling G")
    axes[1, 0].set_ylabel("r(FC_sim, FC_emp)", color="#e76f51")
    axes[1, 0].tick_params(axis="y", labelcolor="#e76f51")
    if r_ac_fast_grad is not None:
        ax_r = axes[1, 0].twinx()
        ax_r.errorbar(
            g_vals, r_ac_fast_grad, yerr=r_ac_fast_grad_sd, fmt="s--", color="#2a9d8f",
            lw=1.7, capsize=2.5, label="r(AC_0.1s, −Myelin) ± SD",
        )
        ax_r.set_ylabel("r(AC_0.1s, −Myelin)", color="#2a9d8f")
        ax_r.tick_params(axis="y", labelcolor="#2a9d8f")
        h1, l1 = axes[1, 0].get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        axes[1, 0].legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.72), frameon=True, framealpha=0.90, fontsize=7.0)
    else:
        axes[1, 0].legend(frameon=False, fontsize=8.0)
    axes[1, 0].set_title("(c) Criticality Tradeoff: SC–FC Fit vs. Hierarchy")

    # (d) Summary alignment bars across biophysical (0.10 s) and BOLD (0.72 s) lags
    labels = ["Ana\nHomo", "Ana\nGraded", "RWW S(0.1s)\nHomo", "RWW S(0.1s)\nGraded"]
    preds = [ana_homo_ac1, ana_grad_ac1, rww_homo_ac_fast, rww_grad_ac_fast]
    if rww_grad_ac_07s is not None:
        labels.append("RWW S(0.7s)\nGraded")
        preds.append(rww_grad_ac_07s)
    if rww_grad_bold_ac1 is not None:
        labels.append("RWW BOLD\n(0.72s)")
        preds.append(rww_grad_bold_ac1)
    r_pc1 = [float(pearsonr(p, emp_pc1).statistic) for p in preds]
    r_my = [float(pearsonr(p, -myelin).statistic) for p in preds]
    x = np.arange(len(labels))
    w = 0.36
    axes[1, 1].bar(x - w / 2, r_my, w, color="#2a9d8f", label="r(AC, −Myelin)")
    axes[1, 1].bar(x + w / 2, r_pc1, w, color="#8172B2", label="r(AC, Emp PC1)")
    axes[1, 1].axhline(0.0, color="#1f2937", linewidth=0.9)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, fontsize=7.8)
    axes[1, 1].set_ylim(-0.6, 1.08)
    axes[1, 1].set_ylabel("Pearson r")
    axes[1, 1].set_title("(d) Gradient Alignment: Biophysical vs. BOLD Lags")
    axes[1, 1].legend(frameon=False, fontsize=8.2)
    return fig
