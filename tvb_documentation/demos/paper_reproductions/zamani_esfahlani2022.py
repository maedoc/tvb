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
"""Helpers for reproducing Zamani Esfahlani et al. (2022), Nature Communications 13:2053.

Loads the live CC-BY 4.0 Schaefer-400 ``hcp_group_mtrx-400.mat`` bundle
(``sc``, ``fc``, ``d``, ``hemi``), computes static graph communication
predictors (Euclidean distance, direct SC, shortest path, communicability,
search information, cosine similarity, and multi-predictor OLS), and compares
their regional node-wise SC-FC :math:`R^2` against TVB ``Linear`` Lyapunov
and FIC-balanced ``ReducedWongWangExcInh`` models.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, stats
from scipy.io import loadmat
from scipy.sparse.csgraph import shortest_path
from tvb.analyzers import control, fcd
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import models

from . import data_utils

LOCAL_SCFC_URL = (
    "https://raw.githubusercontent.com/brain-networks/local_scfc/main/data/hcp_group_mtrx-400.mat"
)


def _synthetic_schaefer400_fallback(seed: int = 42) -> Dict[str, object]:
    """Build a synthetic 400-node modular SC/FC/distance fallback when offline."""
    rng = np.random.default_rng(seed)
    n = 400
    hemi = np.repeat([1, 2], n // 2)
    coords = rng.uniform(-60.0, 60.0, size=(n, 3))
    coords[: n // 2, 0] -= 35.0
    coords[n // 2 :, 0] += 35.0
    d_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    sc = np.exp(-d_mat / 28.0) * (rng.random((n, n)) > 0.6)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    sc_n = sc / max(float(np.max(np.real(np.linalg.eigvals(sc)))), 1e-12)
    cov, _ = control.lyapunov_lagged_fc(-np.eye(n) + 0.65 * sc_n, np.eye(n), tau=0.0)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    fc = cov / np.outer(sd, sd)
    np.fill_diagonal(fc, 1.0)
    return {"sc": sc, "fc": fc, "d": d_mat, "hemi": hemi, "source": "synthetic"}


def _load_zamani_real_file() -> Dict[str, object]:
    """Download and parse ``hcp_group_mtrx-400.mat``."""
    cdir = data_utils.cache_dir("zamani_esfahlani2022")
    mat_path = data_utils.ensure_file(LOCAL_SCFC_URL, cdir / "hcp_group_mtrx-400.mat")
    mat = loadmat(mat_path)
    sc = np.asarray(mat["sc"], dtype=np.float64)
    fc = np.asarray(mat["fc"], dtype=np.float64)
    d_mat = np.asarray(mat["d"], dtype=np.float64)
    hemi = np.asarray(mat["hemi"]).ravel().astype(int)
    sc = 0.5 * (sc + sc.T)
    fc = 0.5 * (fc + fc.T)
    np.fill_diagonal(sc, 0.0)
    np.fill_diagonal(fc, 1.0)
    return {"sc": sc, "fc": fc, "d": d_mat, "hemi": hemi, "source": "live"}


def load_zamani_esfahlani2022_data() -> Dict[str, object]:
    """Load live Schaefer-400 local SC-FC dataset with synthetic fallback."""
    try:
        return _load_zamani_real_file()
    except Exception as exc:
        warnings.warn(
            f"Falling back to synthetic zamani_esfahlani2022 data ({type(exc).__name__}: {exc}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_schaefer400_fallback()


def build_schaefer400_connectivity(sc: np.ndarray, dist: np.ndarray) -> Connectivity:
    """Wrap Schaefer-400 SC and Euclidean distance into a TVB Connectivity."""
    conn = Connectivity(
        weights=np.asarray(sc, dtype=np.float64),
        tract_lengths=np.asarray(dist, dtype=np.float64),
        region_labels=np.array([f"S{i + 1:03d}" for i in range(sc.shape[0])]),
        centres=np.zeros((sc.shape[0], 3), dtype=np.float64),
        speed=np.array([10.0]),
    )
    conn.configure()
    return conn


def _compute_search_information(sc: np.ndarray, sp_pred: np.ndarray) -> np.ndarray:
    """Compute symmetrized negative-log random-walk probability along shortest paths."""
    n = sc.shape[0]
    row_sum = np.maximum(sc.sum(axis=1, keepdims=True), 1e-12)
    prob = sc / row_sum
    log_prob = np.where(prob > 0.0, -np.log(np.maximum(prob, 1e-15)), 0.0)
    si = np.zeros((n, n), dtype=np.float64)
    for src in range(n):
        preds = sp_pred[src]
        for dst in range(n):
            if src == dst or preds[dst] < 0:
                continue
            cur = dst
            acc = 0.0
            while cur != src and preds[cur] >= 0:
                prv = int(preds[cur])
                acc += log_prob[prv, cur]
                cur = prv
            si[src, dst] = acc
    return 0.5 * (si + si.T)


def _compute_cosine_similarity(sc: np.ndarray) -> np.ndarray:
    """Compute pairwise row cosine similarity of structural connectivity."""
    norms = np.maximum(np.linalg.norm(sc, axis=1, keepdims=True), 1e-12)
    unit = sc / norms
    sim = unit @ unit.T
    np.fill_diagonal(sim, 0.0)
    return sim


def compute_static_predictors(sc: np.ndarray, dist: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute 6 canonical static graph communication predictors on *sc* and *dist*."""
    cost = np.where(sc > 0.0, 1.0 / np.maximum(sc, 1e-12), 0.0)
    sp_len, sp_pred = shortest_path(cost, directed=False, return_predecessors=True)
    deg = np.maximum(sc.sum(axis=1), 1e-12)
    inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    comm = linalg.expm(inv_sqrt @ sc @ inv_sqrt)
    comm = 0.5 * (comm + comm.T)
    np.fill_diagonal(comm, 0.0)
    si = _compute_search_information(sc, sp_pred)
    cos_sim = _compute_cosine_similarity(sc)
    finite_sp = np.isfinite(sp_len)
    sp_max = float(np.max(sp_len[finite_sp])) if np.any(finite_sp) else 0.0
    return {
        "Distance": -np.asarray(dist, dtype=np.float64),
        "Direct SC": np.asarray(sc, dtype=np.float64),
        "Shortest Path": -np.where(finite_sp, sp_len, sp_max),
        "Communicability": comm,
        "Search Info": -si,
        "Cosine Sim": cos_sim,
    }


def evaluate_scfc_coupling(
    pred_mat: np.ndarray,
    fc_emp: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Return global upper-triangle Pearson ``r`` and node-wise local ``R^2``."""
    n = fc_emp.shape[0]
    iu = np.triu_indices(n, k=1)
    r_glob = float(stats.pearsonr(pred_mat[iu], fc_emp[iu]).statistic)
    r2_loc = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        r_i = float(stats.pearsonr(pred_mat[i, mask], fc_emp[i, mask]).statistic)
        r2_loc[i] = r_i ** 2
    return r_glob, r2_loc


def _cv_ols_r2(x_mat: np.ndarray, y_vec: np.ndarray, n_folds: int = 5, seed: int = 42) -> Tuple[float, np.ndarray]:
    """Compute k-fold out-of-sample OLS predictions and R^2 without sklearn."""
    n = len(y_vec)
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, n_folds)
    preds = np.empty(n, dtype=np.float64)
    for k in range(n_folds):
        val = folds[k]
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[val] = False
        beta, _, _, _ = np.linalg.lstsq(x_mat[tr_mask], y_vec[tr_mask], rcond=None)
        preds[val] = x_mat[val] @ beta
    ss_tot = float(np.sum((y_vec - y_vec.mean()) ** 2))
    ss_res = float(np.sum((y_vec - preds) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12), preds


def evaluate_multipredictor_ols(
    predictors: Dict[str, np.ndarray],
    fc_emp: np.ndarray,
    n_folds: int = 5,
) -> Tuple[float, np.ndarray]:
    """Fit global and per-node 5-fold CV OLS combining all static communication predictors."""
    keys = list(predictors.keys())
    n = fc_emp.shape[0]
    iu = np.triu_indices(n, k=1)
    x_glob = np.column_stack([predictors[k][iu] for k in keys] + [np.ones(len(iu[0]))])
    y_glob = fc_emp[iu]
    _, pred_g = _cv_ols_r2(x_glob, y_glob, n_folds=n_folds, seed=42)
    r_glob = float(stats.pearsonr(pred_g, y_glob).statistic)

    r2_loc = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        xi = np.column_stack([predictors[k][i, mask] for k in keys] + [np.ones(n - 1)])
        yi = fc_emp[i, mask]
        r2_loc[i], _ = _cv_ols_r2(xi, yi, n_folds=n_folds, seed=42 + i)
    return r_glob, r2_loc


def sweep_linear_lyapunov_fc(
    sc: np.ndarray,
    fc_emp: np.ndarray,
    g_grid: np.ndarray,
) -> Dict[str, object]:
    """Sweep global coupling ``G`` for the analytical TVB ``Linear`` Lyapunov FC."""
    n = sc.shape[0]
    rho = float(np.max(np.real(np.linalg.eigvals(sc))))
    sc_n = sc / max(rho, 1e-12)
    r_glob = np.empty(len(g_grid), dtype=np.float64)
    med_r2 = np.empty(len(g_grid), dtype=np.float64)
    best_idx = 0
    best_fc = np.eye(n)
    best_r2 = np.zeros(n)
    for k, g_val in enumerate(g_grid):
        j_mat = -np.eye(n) + float(g_val) * sc_n
        cov, _ = control.lyapunov_lagged_fc(j_mat, np.eye(n), tau=0.0)
        sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        fc_p = cov / np.outer(sd, sd)
        rg, r2l = evaluate_scfc_coupling(fc_p, fc_emp)
        r_glob[k] = rg
        med_r2[k] = float(np.median(r2l))
        if rg >= r_glob[best_idx]:
            best_idx = k
            best_fc = fc_p
            best_r2 = r2l
    return {
        "g_grid": np.asarray(g_grid, dtype=np.float64),
        "r_glob_curve": r_glob,
        "med_r2_curve": med_r2,
        "best_g": float(g_grid[best_idx]),
        "best_r_glob": float(r_glob[best_idx]),
        "best_r2_loc": best_r2,
        "best_fc": best_fc,
    }


def _relax_rww_fixed_point(
    model: models.ReducedWongWangExcInh,
    sc_w: np.ndarray,
    n_iter: int = 50000,
    dt_step: float = 0.5,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find the balanced steady state ``(S_e, S_i)`` via damped Euler relaxation."""
    import warnings

    n = sc_w.shape[0]
    se = np.full(n, 0.165, dtype=np.float64)
    si = np.full(n, 0.038, dtype=np.float64)
    max_res = np.inf
    for _ in range(n_iter):
        x = np.stack([se, si], axis=0)[:, :, None]
        c = (sc_w @ se)[None, :, None]
        dx = model.dfun(x, c)
        if dx.shape != (2, n, 1):
            raise ValueError(f"Expected dfun shape (2, {n}, 1), got {dx.shape}; reshape per-node params to (N, 1).")
        max_res = float(np.max(np.abs(dx[:, :, 0])))
        if max_res < tol:
            break
        se = np.clip(se + dt_step * dx[0, :, 0], 1e-5, 0.999)
        si = np.clip(si + dt_step * dx[1, :, 0], 1e-5, 0.999)
    if max_res >= tol:
        warnings.warn(
            f"_relax_rww_fixed_point exited with max|dx|={max_res:.3e} >= tol={tol:.1e} after {n_iter} iterations.",
            RuntimeWarning,
            stacklevel=2,
        )
    return se, si


def _rww_block_jacobian(
    model: models.ReducedWongWangExcInh,
    sc_w: np.ndarray,
    se: np.ndarray,
    si: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute exact vectorized block Jacobian of ``ReducedWongWangExcInh``."""
    n = sc_w.shape[0]
    x = np.stack([se, si], axis=0)[:, :, None]
    c = (sc_w @ se)[None, :, None]
    f0 = model.dfun(x, c)[:, :, 0]
    f_se = (model.dfun(np.stack([se + eps, si], 0)[:, :, None], c)[:, :, 0] - f0) / eps
    f_si = (model.dfun(np.stack([se, si + eps], 0)[:, :, None], c)[:, :, 0] - f0) / eps
    f_c = (model.dfun(x, c + eps)[:, :, 0] - f0) / eps
    a_mat = np.zeros((2 * n, 2 * n), dtype=np.float64)
    a_mat[:n, :n] = np.diag(f_se[0]) + f_c[0][:, None] * sc_w
    a_mat[:n, n:] = np.diag(f_si[0])
    a_mat[n:, :n] = np.diag(f_se[1]) + f_c[1][:, None] * sc_w
    a_mat[n:, n:] = np.diag(f_si[1])
    return a_mat


def compute_rww_ei_fic_fc(
    sc: np.ndarray,
    fc_emp: np.ndarray,
    g_val: float = 0.8,
) -> Dict[str, object]:
    """Compute analytical Lyapunov FC of FIC-balanced ``ReducedWongWangExcInh``."""
    n = sc.shape[0]
    rho = float(np.max(np.real(np.linalg.eigvals(sc))))
    sc_w = sc / max(rho, 1e-12)
    j_i = fcd.balance_fic_analytical(sc_w, g_val)
    rww = models.ReducedWongWangExcInh(
        G=np.full((n, 1), g_val),
        J_i=j_i[:, None],
        lamda=np.zeros((n, 1)),
    )
    se, si = _relax_rww_fixed_point(rww, sc_w)
    a_mat = _rww_block_jacobian(rww, sc_w, se, si)
    cov_full, _ = control.lyapunov_lagged_fc(a_mat, np.eye(2 * n), tau=0.0)
    cov_ee = cov_full[:n, :n]
    sd = np.sqrt(np.maximum(np.diag(cov_ee), 1e-12))
    fc_pred = cov_ee / np.outer(sd, sd)
    r_glob, r2_loc = evaluate_scfc_coupling(fc_pred, fc_emp)
    return {
        "g_val": float(g_val),
        "j_i": j_i,
        "fc_pred": fc_pred,
        "r_glob": r_glob,
        "r2_loc": r2_loc,
        "max_re": float(np.max(np.real(np.linalg.eigvals(a_mat)))),
    }


def plot_empirical_matrices(
    data: Dict[str, object],
    direct_r2: np.ndarray,
) -> plt.Figure:
    """Plot empirical Schaefer-400 SC, FC, and sorted regional SC-FC coupling."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    im0 = axes[0].imshow(np.log1p(10.0 * data["sc"]), cmap="magma", aspect="auto")
    fig.colorbar(im0, ax=axes[0], label="log(1 + 10·SC)")
    axes[0].set_title("Empirical Schaefer-400 SC")
    axes[0].set_xlabel("Parcel")
    axes[0].set_ylabel("Parcel")

    im1 = axes[1].imshow(data["fc"], cmap="RdBu_r", vmin=-0.6, vmax=0.8, aspect="auto")
    fig.colorbar(im1, ax=axes[1], label="Pearson r")
    axes[1].set_title("Empirical Schaefer-400 FC")
    axes[1].set_xlabel("Parcel")

    order = np.argsort(direct_r2)
    axes[2].plot(np.arange(len(direct_r2)), direct_r2[order], color="#1f77b4", lw=2.0)
    axes[2].axhline(float(np.median(direct_r2)), color="#d62728", ls="--", lw=1.2, label=f"Median={np.median(direct_r2):.3f}")
    axes[2].set_title("Regional Direct SC-FC Coupling Spread")
    axes[2].set_xlabel("Sorted parcel rank")
    axes[2].set_ylabel(r"Local $R^2$")
    axes[2].legend(fontsize=8)
    fig.suptitle("Zamani Esfahlani et al. (2022) Empirical HCP Schaefer-400", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_predictor_benchmark(
    names: List[str],
    global_rs: List[float],
    local_r2s: List[np.ndarray],
) -> plt.Figure:
    """Compare global r and node-wise local R^2 across static and TVB predictors."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3))
    colors = ["#7f7f7f"] * (len(names) - 2) + ["#1f77b4", "#d62728"]
    y = np.arange(len(names))
    bars = axes[0].barh(y, global_rs, color=colors)
    for bar, val in zip(bars, global_rs):
        axes[0].text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    axes[0].set_xlim(0.0, max(global_rs) * 1.18)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].set_xlabel(r"Global Pearson $r$ (upper triangle)")
    axes[0].set_title("Global SC-FC Fit: Static vs TVB Models")

    medians = [float(np.median(r2)) for r2 in local_r2s]
    q25 = [float(np.quantile(r2, 0.25)) for r2 in local_r2s]
    q75 = [float(np.quantile(r2, 0.75)) for r2 in local_r2s]
    axes[1].barh(y, medians, color=colors, alpha=0.85)
    axes[1].errorbar(medians, y, xerr=[np.subtract(medians, q25), np.subtract(q75, medians)], fmt="none", ecolor="k", capsize=3, lw=1.0)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(names, fontsize=8.5)
    axes[1].set_xlabel(r"Regional node-wise $R^2$ (median & IQR)")
    axes[1].set_title("Local SC-FC Coupling Across 400 Parcels")
    fig.suptitle("Static Graph Communication Predictors vs Generative TVB Dynamics", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_tvb_sweep_and_scatter(
    lin_res: Dict[str, object],
    direct_r2: np.ndarray,
    rww_res: Dict[str, object],
    fc_emp: np.ndarray,
) -> plt.Figure:
    """Plot Linear G sweep, local R^2 scatter (TVB vs direct SC), and TVB FC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].plot(lin_res["g_grid"], lin_res["r_glob_curve"], "o-", color="#1f77b4", lw=2.0, label="Global r")
    axes[0].plot(lin_res["g_grid"], lin_res["med_r2_curve"], "s--", color="#d62728", lw=1.8, label="Median local R²")
    axes[0].axvline(lin_res["best_g"], color="k", ls=":", lw=1.0, label=f"Best G={lin_res['best_g']:.2f}")
    axes[0].set_xlabel("Normalized coupling G")
    axes[0].set_ylabel("Fit metric")
    axes[0].set_title("TVB Linear Lyapunov G-Sweep")
    axes[0].legend(fontsize=8)

    tvb_r2 = lin_res["best_r2_loc"]
    lims = [0.0, max(float(tvb_r2.max()), float(direct_r2.max())) * 1.05]
    axes[1].scatter(direct_r2, tvb_r2, s=14, alpha=0.65, color="#1f77b4", label="Linear Lyapunov")
    axes[1].scatter(direct_r2, rww_res["r2_loc"], s=10, alpha=0.35, color="#d62728", label="RWW-EI (FIC)")
    axes[1].plot(lims, lims, "k--", lw=1.0)
    axes[1].set_xlabel(r"Direct SC local $R^2$")
    axes[1].set_ylabel(r"TVB predicted local $R^2$")
    axes[1].set_title("Polysynaptic Gains vs Direct SC")
    axes[1].legend(fontsize=8)

    off = np.asarray(rww_res["fc_pred"], dtype=np.float64).copy()
    np.fill_diagonal(off, 0.0)
    v = max(float(np.percentile(np.abs(off), 98)), 1e-6)
    im = axes[2].imshow(off, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
    fig.colorbar(im, ax=axes[2], label="Predicted r")
    axes[2].set_title(f"RWW-EI (FIC) Predicted FC (r={rww_res['r_glob']:.3f})")
    axes[2].set_xlabel("Parcel")
    fig.suptitle("TVB Generative SC-FC Coupling on Schaefer-400", fontweight="bold")
    fig.tight_layout()
    return fig
