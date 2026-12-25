# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Preti & Van De Ville (2019) Structural Decoupling Index (SDI) helpers.

Reference:
    Preti, M. G., & Van De Ville, D. (2019). Decoupling of brain function from
    structure reveals regional behavioral specialization in humans.
    Nature Communications, 10(1), 4747.
    https://doi.org/10.1038/s41467-019-12765-7
"""

from __future__ import annotations

import urllib.error
import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr

from tvb.analyzers import compute_structural_decoupling_index, control

from . import data_utils

PRETI_RAW_BASE = (
    "https://raw.githubusercontent.com/gpreti/GSP_StructuralDecouplingIndex/"
    "master/Code_NCOMMS/Matlab"
)
PRETI_FILES = {
    "SC_avg56.mat": f"{PRETI_RAW_BASE}/data/SC_avg56.mat",
    "X_RS_10subjects.mat": f"{PRETI_RAW_BASE}/data/X_RS_10subjects.mat",
    "Glasser360_2mm_codebook.mat": f"{PRETI_RAW_BASE}/BrainGraphTools/Glasser360_2mm_codebook.mat",
}
_FALLBACK_EXC = (urllib.error.URLError, TimeoutError, OSError, RuntimeError)


def _synthetic_preti_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    n = 120
    centers = rng.uniform([-60.0, -85.0, -35.0], [60.0, 65.0, 65.0], size=(n, 3))
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    sc = np.exp(-dists / 35.0)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    _, evecs = np.linalg.eigh(normalized_laplacian_eig(sc)[0])
    # Low-pass empirical-like signals with 10 synthetic subjects
    gains = np.linspace(2.5, 0.4, n)
    x_rs = np.zeros((n, 400, 10), dtype=np.float64)
    for s in range(10):
        z = rng.standard_normal((n, 400))
        x_rs[:, :, s] = evecs @ (gains[:, None] * z)
    return {"sc": sc, "x_rs": x_rs, "centers": centers, "is_synthetic": True}


def load_preti2019_dataset() -> Dict[str, object]:
    """Load Glasser-360 ``SC_avg56``, 10-subject rs-fMRI ``X_RS``, and MNI centres."""
    pdir = data_utils.cache_dir("preti2019")
    try:
        for fname, url in PRETI_FILES.items():
            data_utils.ensure_file(url, pdir / fname)
        sc = np.asarray(loadmat(pdir / "SC_avg56.mat")["SC_avg56"], dtype=np.float64)
        sc = 0.5 * (np.maximum(sc, 0.0) + np.maximum(sc.T, 0.0))
        np.fill_diagonal(sc, 0.0)
        x_rs = np.asarray(loadmat(pdir / "X_RS_10subjects.mat")["X_RS"], dtype=np.float64)
        cb = loadmat(
            pdir / "Glasser360_2mm_codebook.mat",
            squeeze_me=True,
            struct_as_record=False,
        )["codeBook"]
        centers = np.vstack([np.asarray(c, dtype=np.float64).ravel() for c in cb.center])
        return {"sc": sc, "x_rs": x_rs, "centers": centers, "is_synthetic": False}
    except _FALLBACK_EXC as exc:
        warnings.warn(
            f"preti2019 download failed ({exc}); using deterministic synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_preti_fallback()


def normalized_laplacian_eig(sc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute symmetric normalized graph Laplacian ``L = I - D^-1/2 W D^-1/2`` and spectrum."""
    w = 0.5 * (np.maximum(sc, 0.0) + np.maximum(sc.T, 0.0))
    np.fill_diagonal(w, 0.0)
    deg = w.sum(axis=1)
    inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    lap = np.eye(w.shape[0]) - (inv_sqrt[:, None] * w) * inv_sqrt[None, :]
    eigvals, eigvecs = np.linalg.eigh(lap)
    return lap, eigvals, eigvecs


def compute_group_sdi(sc: np.ndarray, x_rs: np.ndarray) -> Dict[str, np.ndarray]:
    """Run ``tvb.analyzers.compute_structural_decoupling_index`` across all subjects."""
    n_nodes, _, n_subj = x_rs.shape
    sdi_subj = np.zeros((n_nodes, n_subj), dtype=np.float64)
    psd_list = []
    cuts = []
    for s_idx in range(n_subj):
        res = compute_structural_decoupling_index(sc, x_rs[:, :, s_idx], time_axis=1)
        sdi_subj[:, s_idx] = res["sdi"]
        psd_list.append(res["psd"] / max(float(np.sum(res["psd"])), 1e-12))
        cuts.append(int(res["cutoff_idx"]))
    sdi_mean = sdi_subj.mean(axis=1)
    half = max(1, n_subj // 2)
    r_split = float(
        pearsonr(
            np.log2(np.maximum(sdi_subj[:, :half].mean(axis=1), 1e-12)),
            np.log2(np.maximum(sdi_subj[:, half:].mean(axis=1), 1e-12)),
        ).statistic
    )
    return {
        "sdi_subj": sdi_subj,
        "sdi_mean": sdi_mean,
        "log2_sdi": np.log2(np.maximum(sdi_mean, 1e-12)),
        "psd_norm": np.mean(psd_list, axis=0),
        "cut_mean": np.array(float(np.mean(cuts))),
        "cuts": np.asarray(cuts, dtype=np.int64),
        "split_half_r": np.array(r_split),
        "eigvals": res["eigvals"],
    }


def analytical_laplacian_sdi(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    g_val: float,
) -> Dict[str, object]:
    """Exact stationary SDI for diffusive linear dynamics ``J = -(I + g L)``."""
    psd_raw = 0.5 / np.maximum(1.0 + g_val * np.maximum(eigvals, 0.0), 1e-12)
    psd_norm = psd_raw / float(np.sum(psd_raw))
    cut = int(np.searchsorted(np.cumsum(psd_norm), 0.5)) + 1
    cut = min(max(1, cut), len(eigvals) - 1)
    low_var = np.sum((eigvecs[:, :cut] ** 2) * psd_raw[:cut], axis=1)
    high_var = np.sum((eigvecs[:, cut:] ** 2) * psd_raw[cut:], axis=1)
    log2_sdi = np.log2(np.sqrt(high_var / np.maximum(low_var, 1e-12)))
    return {"log2_sdi": log2_sdi, "psd_norm": psd_norm, "cut": cut}


def analytical_unnorm_laplacian_sdi(
    sc_norm: np.ndarray,
    eigvecs_norm: np.ndarray,
    a_val: float = -2.0e-5,
    g_val: float = 5.0e-3,
    q_diag: np.ndarray | None = None,
) -> Dict[str, object]:
    """Exact stationary SDI for unnormalized-Laplacian linear flow ``J = a I - g (D - W)``."""
    n = sc_norm.shape[0]
    lap_un = np.diag(sc_norm.sum(axis=1)) - sc_norm
    j_mat = float(a_val) * np.eye(n) - float(g_val) * lap_un
    q_mat = np.eye(n) if q_diag is None else np.diag(np.asarray(q_diag, dtype=np.float64))
    cov, _ = control.lyapunov_lagged_fc(j_mat, q_mat, tau=0.0)
    psd_raw = np.maximum(np.diag(eigvecs_norm.T @ cov @ eigvecs_norm), 0.0)
    psd_norm = psd_raw / max(float(np.sum(psd_raw)), 1e-12)
    cut = min(max(1, int(np.searchsorted(np.cumsum(psd_norm), 0.5)) + 1), n - 1)
    p_lo = eigvecs_norm[:, :cut] @ eigvecs_norm[:, :cut].T
    p_hi = eigvecs_norm[:, cut:] @ eigvecs_norm[:, cut:].T
    low_var = np.diag(p_lo @ cov @ p_lo)
    high_var = np.diag(p_hi @ cov @ p_hi)
    log2_sdi = np.log2(np.sqrt(np.maximum(high_var, 0.0) / np.maximum(low_var, 1e-12)))
    return {"log2_sdi": log2_sdi, "psd_norm": psd_norm, "cut": cut}


def sweep_analytical_g(
    eigvals: np.ndarray,
    eigvecs: np.ndarray,
    emp_log2_sdi: np.ndarray,
    g_grid: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Evaluate exact analytical diffusive SDI alignment across coupling ``g_grid``."""
    r_vals = np.zeros(len(g_grid), dtype=np.float64)
    cuts = np.zeros(len(g_grid), dtype=np.float64)
    spans = np.zeros(len(g_grid), dtype=np.float64)
    for idx, g_v in enumerate(g_grid):
        out = analytical_laplacian_sdi(eigvals, eigvecs, float(g_v))
        l2 = out["log2_sdi"]
        r_vals[idx] = float(pearsonr(emp_log2_sdi, l2).statistic)
        cuts[idx] = float(out["cut"])
        spans[idx] = float(l2.max() - l2.min())
    return {"g_grid": g_grid, "r_vals": r_vals, "cuts": cuts, "spans": spans}


def plot_fig1_harmonic_psd(
    eigvals: np.ndarray,
    emp_psd: np.ndarray,
    ana_psd: np.ndarray,
    sim_psd: np.ndarray,
    cut_emp: float,
    cut_sim: float,
    g_best: float | None = None,
) -> plt.Figure:
    """Plot structural Laplacian spectrum and graph-harmonic BOLD power decay."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), constrained_layout=True)
    modes = np.arange(len(eigvals))

    axes[0].plot(modes, eigvals, color="#1f2937", linewidth=2.0)
    axes[0].axvline(cut_emp, color="#3b6fb6", linestyle="--", label=f"Emp half-energy (k={cut_emp:.0f})")
    axes[0].axvline(cut_sim, color="#e76f51", linestyle=":", label=f"TVB half-energy (k={cut_sim:.0f})")
    axes[0].set_xlabel("Graph-harmonic mode index k")
    axes[0].set_ylabel(r"Normalized Laplacian eigenvalue $\lambda_k$")
    axes[0].set_title("(a) Structural Connectome Laplacian Spectrum")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].semilogy(modes, np.maximum(emp_psd, 1e-8), color="#3b6fb6", linewidth=1.6, label="Empirical rs-fMRI (n=10)")
    ana_lbl = f"Analytical diffusive (G={g_best:.1f})" if g_best is not None else "Analytical diffusive"
    axes[1].semilogy(modes, np.maximum(ana_psd, 1e-8), color="#1f2937", linestyle="--", linewidth=1.6, label=ana_lbl)
    sim_n = sim_psd / max(float(np.sum(sim_psd)), 1e-12)
    axes[1].semilogy(modes, np.maximum(sim_n, 1e-8), color="#e76f51", alpha=0.85, linewidth=1.3, label="TVB SupHopf")
    axes[1].axvline(cut_emp, color="#3b6fb6", linestyle="--", linewidth=1.0)
    axes[1].axvline(cut_sim, color="#e76f51", linestyle=":", linewidth=1.0)
    axes[1].set_xlabel("Graph-harmonic mode index k")
    axes[1].set_ylabel("Normalized harmonic energy")
    axes[1].set_title("(b) Graph-Harmonic Power Spectral Density")
    axes[1].legend(frameon=False, fontsize=9)
    return fig


def plot_fig2_sdi_topography(
    centers: np.ndarray,
    emp_log2: np.ndarray,
    sim_log2: np.ndarray,
    sdi_subj: np.ndarray,
    r_split: float,
) -> plt.Figure:
    """Plot empirical vs. TVB SupHopf SDI topography and reliability."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)
    vlim = max(1.2, float(np.percentile(np.abs(emp_log2), 98)))

    sc1 = axes[0, 0].scatter(
        centers[:, 1], centers[:, 2], c=emp_log2, cmap="coolwarm",
        vmin=-vlim, vmax=vlim, s=28, edgecolors="white", linewidths=0.25,
    )
    fig.colorbar(sc1, ax=axes[0, 0], shrink=0.86).set_label(r"$\log_2(\mathrm{SDI})$")
    axes[0, 0].set_xlabel("MNI y (Posterior → Anterior, mm)")
    axes[0, 0].set_ylabel("MNI z (mm)")
    axes[0, 0].set_title("(a) Empirical Glasser-360 SDI (n=10)")

    sc2 = axes[0, 1].scatter(
        centers[:, 1], centers[:, 2], c=sim_log2, cmap="coolwarm",
        vmin=-vlim, vmax=vlim, s=28, edgecolors="white", linewidths=0.25,
    )
    fig.colorbar(sc2, ax=axes[0, 1], shrink=0.86).set_label(r"$\log_2(\mathrm{SDI})$")
    axes[0, 1].set_xlabel("MNI y (Posterior → Anterior, mm)")
    axes[0, 1].set_ylabel("MNI z (mm)")
    axes[0, 1].set_title("(b) TVB SupHopf Simulated SDI")

    half = max(1, sdi_subj.shape[1] // 2)
    h1 = np.log2(np.maximum(sdi_subj[:, :half].mean(axis=1), 1e-12))
    h2 = np.log2(np.maximum(sdi_subj[:, half:].mean(axis=1), 1e-12))
    axes[1, 0].scatter(h1, h2, s=18, alpha=0.72, color="#3b6fb6")
    axes[1, 0].plot([-vlim, vlim], [-vlim, vlim], color="#1f2937", linestyle="--", linewidth=1.2)
    axes[1, 0].set_xlabel(r"Split-half 1 $\log_2(\mathrm{SDI})$")
    axes[1, 0].set_ylabel(r"Split-half 2 $\log_2(\mathrm{SDI})$")
    axes[1, 0].set_title(f"(c) Empirical Split-Half Reliability (r={r_split:+.3f})")

    r_es = float(pearsonr(emp_log2, sim_log2).statistic)
    axes[1, 1].scatter(emp_log2, sim_log2, s=18, alpha=0.72, color="#e76f51")
    m, b = np.polyfit(emp_log2, sim_log2, 1)
    xs = np.linspace(float(emp_log2.min()), float(emp_log2.max()), 100)
    axes[1, 1].plot(xs, m * xs + b, color="#1f2937", linestyle="--", linewidth=1.4)
    axes[1, 1].set_xlabel(r"Empirical $\log_2(\mathrm{SDI})$")
    axes[1, 1].set_ylabel(r"TVB SupHopf $\log_2(\mathrm{SDI})$")
    axes[1, 1].set_title(f"(d) Empirical vs. TVB SDI (r={r_es:+.3f})")
    return fig


def plot_fig3_coupling_sweep(
    sweep_ana: Dict[str, np.ndarray],
    emp_log2: np.ndarray,
    sim_homo_log2: np.ndarray,
    sim_het_log2: np.ndarray,
    lin_un_homo: np.ndarray | None = None,
    lin_un_het: np.ndarray | None = None,
) -> plt.Figure:
    """Plot analytical L_norm G-sweep and apples-to-apples L_unnorm vs. SupHopf comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), constrained_layout=True)

    ax = axes[0]
    ax.semilogx(sweep_ana["g_grid"], sweep_ana["r_vals"], "o-", color="#3b6fb6", linewidth=2.0, label="L_norm linear")
    if lin_un_homo is not None:
        r_uh = float(pearsonr(emp_log2, lin_un_homo).statistic)
        ax.axhline(r_uh, color="#2a9d8f", linestyle="--", linewidth=1.4, label=f"L_unnorm linear (r={r_uh:+.3f})")
    if lin_un_het is not None:
        r_uhet = float(pearsonr(emp_log2, lin_un_het).statistic)
        ax.axhline(r_uhet, color="#e76f51", linestyle=":", linewidth=1.4, label=f"L_unnorm + 20.25×y Q (r={r_uhet:+.3f})")
    ax.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Diffusive coupling strength G (L_norm)")
    ax.set_ylabel(r"$r(\mathrm{SDI}_{\mathrm{emp}}, \mathrm{SDI}_{\mathrm{model}})$", color="#3b6fb6")
    ax.set_title("(a) L_norm Sweep vs. Matched L_unnorm Baselines")
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax2 = ax.twinx()
    ax2.semilogx(sweep_ana["g_grid"], sweep_ana["cuts"], "s--", color="#94a3b8", alpha=0.8)
    ax2.set_ylabel("Half-energy cutoff mode k (L_norm)", color="#64748b")

    bins = np.linspace(-1.5, 1.8, 22)
    axes[1].hist(emp_log2, bins=bins, density=True, alpha=0.45, color="#3b6fb6", label="Empirical (n=10)")
    axes[1].hist(sim_homo_log2, bins=bins, density=True, alpha=0.45, color="#2a9d8f", label="TVB Homogeneous")
    axes[1].hist(sim_het_log2, bins=bins, density=True, alpha=0.45, color="#e76f51", label="TVB Noise-Graded")
    axes[1].axvline(0.0, color="#1f2937", linestyle="--", linewidth=1.1)
    axes[1].set_xlabel(r"$\log_2(\mathrm{SDI})$  (<0 coupled, >0 decoupled)")
    axes[1].set_ylabel("Probability density")
    axes[1].set_title("(b) Coupled–Decoupled Distribution")
    axes[1].legend(frameon=False, fontsize=8.5)
    return fig
