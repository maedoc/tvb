# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loader, cross-disorder analysis, and plotting helpers for Hansen et al. (2022)."""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from . import data_utils

RAW_BASE = "https://raw.githubusercontent.com/netneurolab/hansen_crossdisorder_vulnerability/main/data"
CACHE_SUBDIR = "hansen2022"
DATA_FILES = (
    "enigma_ct.csv",
    "disorders.npy",
    "receptors.csv",
    "local_biol_predictors.csv",
    "bio_predictor_names.npy",
    "temporal_predictors.csv",
    "temp_predictor_names.npy",
    "hcp/sc_weighted.npy",
    "hcp/fc_weighted.npy",
)
RECEPTOR_LABELS = (
    "5-HT1a", "5-HT1b", "5-HT2a", "5-HT4", "5-HT6", "5-HTT",
    "D1", "D2", "DAT", "GABAa", "H3", "M1",
    "mGluR5", "MOR", "NET", "VAChT", "CB1", "a4b2",
)


def zscore_1d(arr: np.ndarray) -> np.ndarray:
    """Return zero-mean unit-variance copy of a 1D array."""
    x = np.asarray(arr, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-12 else 1.0)


def _synthetic_hansen(seed: int = 42) -> Dict[str, object]:
    """Generate a synthetic DK-68 fallback bundle if GitHub is unreachable."""
    rng = np.random.default_rng(seed)
    n, n_dis = 68, 13
    disorders = np.array([
        "22q", "adhd", "asd", "epilepsy_gge", "epilepsy_rtle", "epilepsy_ltle",
        "depression", "ocd", "schizophrenia", "bipolar", "obesity", "schizotypy", "park",
    ])
    bio_names = np.array([
        "gene_pc1", "receptor_pc1", "ei_ratio", "glycolytic_idx",
        "glucose_metabolism", "synapse_density", "t1t2",
    ])
    tmp_names = np.array(["delta", "theta", "alpha", "beta", "gamma1", "gamma2"])
    latent = rng.standard_normal((n, 2))
    enigma_ct = latent @ rng.normal(0.0, 0.2, size=(2, n_dis)) + rng.normal(0.0, 0.08, size=(n, n_dis))
    raw_sc = np.abs(rng.standard_normal((n, n)))
    sc = 0.5 * (raw_sc + raw_sc.T)
    np.fill_diagonal(sc, 0.0)
    sc /= max(float(sc.max()), 1e-12)
    fc = np.corrcoef(latent + rng.normal(0.0, 0.7, size=(n, 20)))
    np.fill_diagonal(fc, 1.0)
    return {
        "enigma_ct": enigma_ct,
        "disorders": disorders,
        "receptors": np.abs(rng.standard_normal((n, 18))),
        "local_biol": rng.standard_normal((n, 7)),
        "bio_names": bio_names,
        "temporal": rng.standard_normal((n, 6)),
        "temp_names": tmp_names,
        "sc": sc,
        "fc": fc,
        "source": "synthetic-fallback",
    }


def load_hansen2022_data() -> Dict[str, object]:
    """Download and cache Hansen et al. (2022) DK-68 cross-disorder bundle."""
    cdir = data_utils.cache_dir(CACHE_SUBDIR)
    try:
        for rel in DATA_FILES:
            data_utils.ensure_file(f"{RAW_BASE}/{rel}", cdir / rel)
        sc = np.load(cdir / "hcp/sc_weighted.npy").astype(np.float64)
        sc = 0.5 * (sc + sc.T)
        np.fill_diagonal(sc, 0.0)
        fc = np.load(cdir / "hcp/fc_weighted.npy").astype(np.float64)
        fc = 0.5 * (fc + fc.T)
        np.fill_diagonal(fc, 1.0)
        return {
            "enigma_ct": np.loadtxt(cdir / "enigma_ct.csv", delimiter=",", dtype=np.float64),
            "disorders": np.array([str(x) for x in np.load(cdir / "disorders.npy", allow_pickle=True)]),
            "receptors": np.loadtxt(cdir / "receptors.csv", delimiter=",", dtype=np.float64),
            "local_biol": np.loadtxt(cdir / "local_biol_predictors.csv", delimiter=",", dtype=np.float64),
            "bio_names": np.array([str(x) for x in np.load(cdir / "bio_predictor_names.npy", allow_pickle=True)]),
            "temporal": np.loadtxt(cdir / "temporal_predictors.csv", delimiter=",", dtype=np.float64),
            "temp_names": np.array([str(x) for x in np.load(cdir / "temp_predictor_names.npy", allow_pickle=True)]),
            "sc": sc,
            "fc": fc,
            "source": "github:netneurolab/hansen_crossdisorder_vulnerability",
        }
    except Exception as exc:
        warnings.warn(
            f"Hansen 2022 download failed ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_hansen()


def compute_predictor_correlations(
    enigma_ct: np.ndarray,
    predictors: np.ndarray,
) -> np.ndarray:
    """Return Pearson correlation matrix of shape ``(n_disorders, n_predictors)``."""
    n_dis = enigma_ct.shape[1]
    n_pred = predictors.shape[1]
    out = np.zeros((n_dis, n_pred), dtype=np.float64)
    for d in range(n_dis):
        for p in range(n_pred):
            out[d, p] = float(np.corrcoef(enigma_ct[:, d], predictors[:, p])[0, 1])
    return out


def compute_neighbor_deformation(
    enigma_ct: np.ndarray,
    sc: np.ndarray,
    fc: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute node-vs-neighbor deformation correlations for SC and SC*FC weights."""
    sc_zero = sc.copy()
    np.fill_diagonal(sc_zero, 0.0)
    fc_pos = np.maximum(fc.copy(), 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    sc_fc = sc_zero * fc_pos

    sc_deg = np.maximum(sc_zero.sum(axis=1), 1e-12)
    sf_deg = np.maximum(sc_fc.sum(axis=1), 1e-12)
    n_dis = enigma_ct.shape[1]
    r_sc = np.zeros(n_dis, dtype=np.float64)
    r_scfc = np.zeros(n_dis, dtype=np.float64)
    for d in range(n_dis):
        x = enigma_ct[:, d]
        r_sc[d] = float(np.corrcoef(x, (sc_zero @ x) / sc_deg)[0, 1])
        r_scfc[d] = float(np.corrcoef(x, (sc_fc @ x) / sf_deg)[0, 1])
    return {"r_sc": r_sc, "r_scfc": r_scfc}


def build_linear_ei_jacobian(
    sc: np.ndarray,
    g_cpl: float,
    ei_gain: np.ndarray,
    tau_s: float = 0.1,
) -> np.ndarray:
    """Build a near-critical leaky gain Jacobian (higher ``ei_gain`` = weaker damping).

    Scales ``sc`` purely by its spectral radius ``lambda_max`` (preserving hub-degree
    heterogeneity, matching Section 2) and uses moderate diagonal damping contrast
    (``0.08``) so off-diagonal network coupling contributes meaningfully to Lyapunov
    regional variance relative to the ``SC = 0`` and node-permuted SC nulls.
    """
    n = sc.shape[0]
    sc_norm = sc.copy().astype(np.float64)
    np.fill_diagonal(sc_norm, 0.0)
    eig_max = float(np.max(np.real(np.linalg.eigvals(sc_norm)))) if np.any(sc_norm > 0.0) else 0.0
    if eig_max > 1e-12:
        sc_norm = sc_norm / eig_max
    diag_decay = -(1.0 - 0.08 * np.clip(ei_gain, -1.5, 1.5)) / max(tau_s, 1e-3)
    jac = np.diag(diag_decay) + (g_cpl / max(tau_s, 1e-3)) * sc_norm
    max_re = float(np.max(np.real(np.linalg.eigvals(jac))))
    if max_re >= -0.05:
        jac -= (max_re + 0.2) * np.eye(n)
    return jac


def _ols_r2(x_mat: np.ndarray, y: np.ndarray) -> float:
    """Compute ordinary least-squares R² with intercept."""
    if x_mat.shape[1] == 0:
        return 0.0
    x_des = np.column_stack([np.ones(len(y), dtype=np.float64), x_mat])
    coef, *_ = np.linalg.lstsq(x_des, y, rcond=None)
    ss_res = float(np.sum((y - x_des @ coef) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    return float(1.0 - ss_res / max(ss_tot, 1e-12))


def compute_group_dominance_analysis(
    blocks: Dict[str, np.ndarray],
    target: np.ndarray,
) -> Tuple[Dict[str, float], float]:
    """Exact total (general) dominance R² decomposition across predictor blocks.

    Averages each block's marginal ΔR² across all subset sizes, matching the
    multivariate dominance analysis framework of Hansen et al. (2022).
    """
    from itertools import combinations

    names = list(blocks.keys())
    k = len(names)
    y = zscore_1d(target)
    r2_cache: Dict[Tuple[int, ...], float] = {}
    for r in range(k + 1):
        for comb in combinations(range(k), r):
            x_sub = np.column_stack([blocks[names[i]] for i in comb]) if comb else np.zeros((len(y), 0))
            r2_cache[comb] = _ols_r2(x_sub, y)
    dom: Dict[str, float] = {}
    for i, nm in enumerate(names):
        others = [j for j in range(k) if j != i]
        level_means: List[float] = []
        for s in range(k):
            diffs = [
                r2_cache[tuple(sorted(comb + (i,)))] - r2_cache[comb]
                for comb in combinations(others, s)
            ]
            level_means.append(float(np.mean(diffs)))
        dom[nm] = float(np.mean(level_means))
    return dom, float(r2_cache[tuple(range(k))])


def compute_receptor_burden_correlations(
    receptors: np.ndarray,
    burden: np.ndarray,
    n_perm: int = 1000,
    seed: int = 42,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Correlate all 18 cached PET receptor maps with mean |CT| burden + BH-FDR p-values."""
    y = np.asarray(burden, dtype=np.float64)
    n_rec = receptors.shape[1]
    labels = list(RECEPTOR_LABELS[:n_rec])
    r_vals = np.array([float(np.corrcoef(receptors[:, k], y)[0, 1]) for k in range(n_rec)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    p_raw = np.empty(n_rec, dtype=np.float64)
    for k in range(n_rec):
        rk = zscore_1d(receptors[:, k])
        cnt = 0
        for _ in range(n_perm):
            rp = float(np.corrcoef(rk, y[rng.permutation(len(y))])[0, 1])
            if abs(rp) >= abs(r_vals[k]):
                cnt += 1
        p_raw[k] = float((cnt + 1) / (n_perm + 1))
    # Benjamini-Hochberg FDR
    order = np.argsort(p_raw)
    ranked = p_raw[order]
    adj = np.empty(n_rec, dtype=np.float64)
    prev = 1.0
    for i in range(n_rec - 1, -1, -1):
        prev = min(prev, ranked[i] * n_rec / float(i + 1))
        adj[i] = prev
    p_fdr = np.empty(n_rec, dtype=np.float64)
    p_fdr[order] = np.clip(adj, 0.0, 1.0)
    idx_sort = np.argsort(-np.abs(r_vals))
    return [labels[i] for i in idx_sort], r_vals[idx_sort], p_fdr[idx_sort]


def plot_dominance_and_receptors(
    disorders: List[str],
    dom_burden: Dict[str, float],
    r2_burden: float,
    dom_per_disorder: List[Dict[str, float]],
    rec_labels_sorted: List[str],
    rec_r_sorted: np.ndarray,
    rec_fdr_sorted: np.ndarray,
) -> plt.Figure:
    """Plot multivariate dominance analysis and all 18 PET receptor correlations."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), constrained_layout=True)
    fig.suptitle(
        "Hansen et al. (2022) — Multivariate Dominance Analysis & 18 PET Receptor Vulnerability Maps",
        fontsize=11.6,
        fontweight="bold",
    )

    # Panel A: Dominance decomposition of cross-disorder mean |CT| burden
    b_names = list(dom_burden.keys())
    b_vals = [dom_burden[k] for k in b_names]
    b_cols = ["#0f766e", "#2563eb", "#dc2626", "#d97706"][: len(b_names)]
    axes[0].bar(np.arange(len(b_names)), b_vals, color=b_cols, edgecolor="#1f2937", lw=0.7)
    for i, v in enumerate(b_vals):
        axes[0].text(i, v + 0.008, f"{100.0 * v / max(r2_burden, 1e-9):.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[0].set_xticks(np.arange(len(b_names)))
    axes[0].set_xticklabels(b_names, rotation=18, ha="right", fontsize=8.0)
    axes[0].set_ylabel("General dominance R²")
    axes[0].set_ylim(0.0, max(b_vals) * 1.28)
    axes[0].set_title(f"Mean |CT| Burden Dominance (Total R² = {r2_burden:.3f})")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Per-disorder stacked dominance (Local Biol / MEG Bands / SC Strength)
    stack_keys = list(dom_per_disorder[0].keys())
    stack_cols = ["#0f766e", "#2563eb", "#dc2626"]
    y_pos = np.arange(len(disorders))
    left = np.zeros(len(disorders), dtype=np.float64)
    for sk, scol in zip(stack_keys, stack_cols):
        vals = np.array([max(0.0, d[sk]) for d in dom_per_disorder], dtype=np.float64)
        axes[1].barh(y_pos, vals, left=left, color=scol, alpha=0.88, label=sk)
        left += vals
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(disorders, fontsize=7.5)
    axes[1].set_xlim(0.0, max(float(left.max()) * 1.08, 0.92))
    axes[1].set_xlabel("Explained variance (dominance R²)")
    axes[1].set_title("Per-Disorder Dominance (Biol. vs. MEG vs. SC)")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    axes[1].set_ylim(-0.7, len(disorders) + 0.65)
    axes[1].grid(axis="x", alpha=0.25)

    # Panel C: All 18 cached PET receptor maps correlated with mean |CT| burden
    yp = np.arange(len(rec_labels_sorted))[::-1]
    cols_r = ["#b91c1c" if r > 0 else "#1d4ed8" for r in rec_r_sorted]
    axes[2].barh(yp, rec_r_sorted, color=cols_r, alpha=0.86, height=0.72)
    axes[2].axvline(0.0, color="#334155", lw=0.8)
    for yi, rv, pf in zip(yp, rec_r_sorted, rec_fdr_sorted):
        if pf < 0.05:
            star = "**" if pf < 0.01 else "*"
            ha = "left" if rv >= 0 else "right"
            off = 0.015 if rv >= 0 else -0.015
            axes[2].text(rv + off, yi, star, va="center", ha=ha, fontsize=8.5, fontweight="bold")
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels(rec_labels_sorted, fontsize=7.6)
    axes[2].set_xlim(-0.52, 0.52)
    axes[2].set_xlabel("Pearson r vs. mean |ENIGMA CT| (* FDR<0.05)")
    axes[2].set_title("18 PET Receptor Maps (receptors.csv)")
    axes[2].grid(axis="x", alpha=0.25)
    return fig


def plot_empirical_vulnerability(
    data: Dict[str, object],
    corr_bio: np.ndarray,
    corr_tmp: np.ndarray,
    nbr_res: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot cross-disorder CT similarity, biological predictors, and neighbor spreading."""
    ct = np.asarray(data["enigma_ct"], dtype=np.float64)
    disorders = [str(x) for x in data["disorders"]]
    bio_names = [str(x) for x in data["bio_names"]]
    tmp_names = [str(x) for x in data["temp_names"]]
    dis_corr = np.corrcoef(ct.T)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Hansen et al. (2022) — Empirical Cross-Disorder Cortical Vulnerability (ENIGMA DK-68)",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0, 0]
    im = ax.imshow(dis_corr, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax.set_xticks(range(len(disorders)))
    ax.set_yticks(range(len(disorders)))
    ax.set_xticklabels(disorders, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(disorders, fontsize=7.5)
    ax.set_title("Cross-Disorder CT Abnormality Correlation")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 1]
    im2 = ax.imshow(corr_bio, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.set_xticks(range(len(bio_names)))
    ax.set_yticks(range(len(disorders)))
    ax.set_xticklabels(bio_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(disorders, fontsize=7.5)
    ax.set_title("Correlation with Local Biological Predictors")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 0]
    im3 = ax.imshow(corr_tmp, cmap="RdBu_r", vmin=-0.65, vmax=0.65, aspect="auto")
    ax.set_xticks(range(len(tmp_names)))
    ax.set_yticks(range(len(disorders)))
    ax.set_xticklabels(tmp_names, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(disorders, fontsize=7.5)
    ax.set_title("Correlation with MEG Temporal Band Predictors")
    fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    y_pos = np.arange(len(disorders))
    ax.barh(y_pos - 0.18, nbr_res["r_sc"], height=0.35, color="#64748b", label="SC neighbors")
    ax.barh(y_pos + 0.18, nbr_res["r_scfc"], height=0.35, color="#2563eb", label="SC × FC neighbors")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(disorders, fontsize=7.5)
    ax.set_xlabel("Node–neighbor correlation (r)")
    ax.set_title("Connectomic Neighbor Deformation Across 13 Disorders")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_tvb_vulnerability_links(
    sc_emp: np.ndarray,
    fc_emp: np.ndarray,
    fc_sim: np.ndarray,
    node_ei: np.ndarray,
    node_load_sim: np.ndarray,
    emp_ct_burden: np.ndarray,
    lyap_node_var: np.ndarray,
    rec_mean_load: np.ndarray,
    r_var_perm_mean: float | None = None,
    r_var_perm_std: float | None = None,
    r_var_p: float | None = None,
    r_rec_perm_mean: float | None = None,
    r_rec_perm_std: float | None = None,
    r_rec_p: float | None = None,
) -> plt.Figure:
    """Plot TVB RWW + non-circular Lyapunov E/I & receptor propagation vs. vulnerability."""
    iu = np.triu_indices(sc_emp.shape[0], k=1)
    r_fc = float(np.corrcoef(fc_emp[iu], fc_sim[iu])[0, 1])
    sc_deg = sc_emp.sum(axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    fig.suptitle(
        "TVB ReducedWongWangExcInh + Spectral-Norm Lyapunov E/I & Receptor Propagation (No ct_z Injected)",
        fontsize=11.6,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.scatter(fc_emp[iu], fc_sim[iu], s=8, alpha=0.35, color="#0f766e")
    ax.set_xlabel("Empirical HCP FC (r)")
    ax.set_ylabel("TVB simulated BOLD FC (r)")
    ax.set_title(f"Baseline FC Fit (r = {r_fc:.3f})")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    sc_plot = ax.scatter(node_ei, node_load_sim, c=sc_deg, cmap="plasma", s=42, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Empirical receptor E/I ratio (z-score)")
    ax.set_ylabel("TVB simulated regional ΔFC hub load")
    ax.set_title("Simulated Hub Disruption vs. Local E/I Axis")
    fig.colorbar(sc_plot, ax=ax, label="HCP SC strength")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.scatter(lyap_node_var, emp_ct_burden, c=sc_deg, cmap="viridis", s=38, alpha=0.88, edgecolor="white", linewidth=0.35)
    r_var = float(np.corrcoef(lyap_node_var, emp_ct_burden)[0, 1])
    ax.set_xlabel("Lyapunov analytical regional variance (spectral-norm SC)")
    ax.set_ylabel("Mean |ENIGMA CT abnormality|")
    if r_var_perm_mean is not None:
        sd_txt = f"±{r_var_perm_std:.2f}" if r_var_perm_std is not None else ""
        p_txt = f", p={r_var_p:.3f}" if r_var_p is not None else ""
        ax.set_title(f"Analytical Variance vs. |CT| (r={r_var:+.3f}; perm={r_var_perm_mean:+.2f}{sd_txt}{p_txt})", fontsize=9.5)
    else:
        ax.set_title(f"Analytical Network Load vs. |CT| (r = {r_var:+.3f})")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    sc_p2 = ax.scatter(rec_mean_load, emp_ct_burden, c=sc_deg, cmap="plasma", s=40, alpha=0.88, edgecolor="white", linewidth=0.35)
    r_rec = float(np.corrcoef(rec_mean_load, emp_ct_burden)[0, 1])
    # Trend line
    slope, intercept = np.polyfit(rec_mean_load, emp_ct_burden, 1)
    xs = np.linspace(rec_mean_load.min(), rec_mean_load.max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#1f2937", lw=1.4, ls="--", alpha=0.75)
    ax.set_xlabel("Independent 18-receptor Lyapunov mean |ΔFC| load")
    ax.set_ylabel("Mean |ENIGMA CT abnormality|")
    if r_rec_perm_mean is not None:
        sd_txt = f"±{r_rec_perm_std:.2f}" if r_rec_perm_std is not None else ""
        p_txt = f", p={r_rec_p:.3f}" if r_rec_p is not None else ""
        ax.set_title(f"Receptor Propagation vs. |CT| (r={r_rec:+.3f}; perm={r_rec_perm_mean:+.2f}{sd_txt}{p_txt})", fontsize=9.5)
    else:
        ax.set_title(f"Independent Receptor Propagation vs. |CT| (r = {r_rec:+.3f})")
    fig.colorbar(sc_p2, ax=ax, label="HCP SC strength")
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
