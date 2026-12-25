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

    Scales ``sc`` by its spectral radius ``lambda_max`` and uses moderate diagonal
    damping contrast (``0.08``) so off-diagonal network coupling contributes
    meaningfully to Lyapunov regional variance relative to the ``SC = 0`` null.
    """
    n = sc.shape[0]
    row_sum = np.maximum(sc.sum(axis=1), 1e-12)
    sc_norm = sc / row_sum[:, None]
    eig_max = float(np.max(np.real(np.linalg.eigvals(sc_norm)))) if np.any(sc_norm > 0.0) else 0.0
    if eig_max > 1e-12:
        sc_norm = sc_norm / eig_max
    diag_decay = -(1.0 - 0.08 * np.clip(ei_gain, -1.5, 1.5)) / max(tau_s, 1e-3)
    jac = np.diag(diag_decay) + (g_cpl / max(tau_s, 1e-3)) * sc_norm
    max_re = float(np.max(np.real(np.linalg.eigvals(jac))))
    if max_re >= -0.05:
        jac -= (max_re + 0.2) * np.eye(n)
    return jac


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
    disorders: List[str],
    sc_emp: np.ndarray,
    fc_emp: np.ndarray,
    fc_sim: np.ndarray,
    node_ei: np.ndarray,
    node_load_sim: np.ndarray,
    emp_ct_burden: np.ndarray,
    sim_dis_corr: np.ndarray,
    emp_dis_corr: np.ndarray,
    lyap_node_var: np.ndarray,
    r_dis_perm_mean: float | None = None,
    r_dis_perm_std: float | None = None,
) -> plt.Figure:
    """Plot TVB RWW + Lyapunov E/I hub-load links to cross-disorder vulnerability."""
    iu = np.triu_indices(sc_emp.shape[0], k=1)
    r_fc = float(np.corrcoef(fc_emp[iu], fc_sim[iu])[0, 1])
    iu_d = np.triu_indices(len(disorders), k=1)
    r_dis = float(np.corrcoef(emp_dis_corr[iu_d], sim_dis_corr[iu_d])[0, 1])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    fig.suptitle(
        "TVB ReducedWongWangExcInh + Lyapunov E/I Heterogeneity vs. Cross-Disorder Vulnerability",
        fontsize=12,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.scatter(fc_emp[iu], fc_sim[iu], s=8, alpha=0.35, color="#0f766e")
    ax.set_xlabel("Empirical HCP FC (r)")
    ax.set_ylabel("TVB simulated BOLD FC (r)")
    ax.set_title(f"Baseline FC Fit (r = {r_fc:.3f})")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    sc_deg = sc_emp.sum(axis=1)
    sc_plot = ax.scatter(node_ei, node_load_sim, c=sc_deg, cmap="plasma", s=42, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Empirical receptor E/I ratio (z-score)")
    ax.set_ylabel("TVB simulated regional ΔFC hub load")
    ax.set_title("Simulated Hub Disruption vs. Local E/I Axis")
    fig.colorbar(sc_plot, ax=ax, label="HCP SC strength")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.scatter(lyap_node_var, emp_ct_burden, s=36, color="#2563eb", alpha=0.8)
    r_var = float(np.corrcoef(lyap_node_var, emp_ct_burden)[0, 1])
    ax.set_xlabel("Lyapunov analytical regional variance")
    ax.set_ylabel("Mean |ENIGMA CT abnormality|")
    ax.set_title(f"Analytical Network Load vs. Vulnerability (r = {r_var:+.3f})")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.scatter(emp_dis_corr[iu_d], sim_dis_corr[iu_d], s=32, color="#dc2626", alpha=0.75, label=f"True HCP SC (r = {r_dis:.3f})")
    ax.set_xlabel("Empirical cross-disorder CT corr")
    ax.set_ylabel("Simulated ΔFC profile corr (ct_z injected)")
    if r_dis_perm_mean is not None:
        sd_txt = f"±{r_dis_perm_std:.2f}" if r_dis_perm_std is not None else ""
        ax.set_title(f"Structural Propagation Test (r={r_dis:.2f}; perm SC={r_dis_perm_mean:.2f}{sd_txt})", fontsize=9.8)
        ax.plot([], [], " ", label=f"Node-perm SC null: r={r_dis_perm_mean:.2f}{sd_txt}")
        ax.legend(frameon=False, fontsize=7.5, loc="best")
    else:
        ax.set_title(f"Structural Propagation Test — ct_z injected (r = {r_dis:.3f})", fontsize=10.0)
    ax.grid(alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig
