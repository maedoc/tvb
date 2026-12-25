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
"""Helpers for reproducing Ito, Hearne & Cole (2020), NeuroImage 221:117141.

Loads live CC-BY 4.0 empirical Glasser-360 intrinsic timescale (discovery and
replication), T1w/T2w myelin, Margulies gradient, geodesic distance, and
structural connectivity matrices, fits a 3-parameter TVB ``Linear`` model via
Lyapunov autocorrelation integrals, and compares resting timescales with
evoked impulse-response dynamics and linearized ``ReducedWongWang``.
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from scipy.io import loadmat
from tvb.analyzers import control
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import models
from tvb.simulator.fit.linearized import find_fixed_point, lyapunov_fc, network_jacobian

from . import data_utils

ITO_BASE_URL = (
    "https://raw.githubusercontent.com/ColeLab/hierarchy2020/master/resultdata"
)
GSP_BASE_URL = (
    "https://raw.githubusercontent.com/gpreti/GSP_StructuralDecouplingIndex/"
    "master/Code_NCOMMS/Matlab"
)
ITO_FILES = {
    "tau_disc.txt": f"{ITO_BASE_URL}/timescales/Murray_taus_regions_autocorrelation_rest100.txt",
    "tau_repl.txt": f"{ITO_BASE_URL}/timescales/Murray_taus_regions_autocorrelation_rest100_replication.txt",
    "Timescales_v1.csv": f"{ITO_BASE_URL}/Timescales_v1.csv",
    "MyelinParcellated.csv": f"{ITO_BASE_URL}/MyelinParcellated.csv",
    "MarguliesGradientParcellated.csv": f"{ITO_BASE_URL}/MarguliesGradientParcellated.csv",
    "Networkmapping_SensoryAssociation.csv": f"{ITO_BASE_URL}/Networkmapping_SensoryAssociation.csv",
    "dist_L.txt": f"{ITO_BASE_URL}/BrainSMASH_GeoDesicDistances/LeftParcelGeodesicDistmat.txt",
    "dist_R.txt": f"{ITO_BASE_URL}/BrainSMASH_GeoDesicDistances/RightParcelGeodesicDistmat.txt",
    "network_partition.txt": f"{ITO_BASE_URL}/network_partition.txt",
    "SC_avg56.mat": f"{GSP_BASE_URL}/data/SC_avg56.mat",
    "Glasser360_codebook.mat": f"{GSP_BASE_URL}/BrainGraphTools/Glasser360_2mm_codebook.mat",
}


def _zscore(arr: np.ndarray) -> np.ndarray:
    """Return finite-safe z-scored copy of a 1D array."""
    arr = np.asarray(arr, dtype=np.float64)
    sd = float(np.std(arr))
    return (arr - float(np.mean(arr))) / (sd if sd > 1e-12 else 1.0)


def _normalize_sc_spectral(sc: np.ndarray) -> np.ndarray:
    """Symmetrize, zero diagonal, and normalize *sc* to unit spectral radius."""
    mat = 0.5 * (np.asarray(sc, dtype=np.float64) + np.asarray(sc, dtype=np.float64).T)
    np.fill_diagonal(mat, 0.0)
    rho = float(np.max(np.real(np.linalg.eigvals(mat))))
    return mat / max(rho, 1e-12)


def _map_grayordinates_to_360(
    tau_disc_mean: np.ndarray,
    ts_gray: np.ndarray,
    feat_gray: np.ndarray,
) -> np.ndarray:
    """Align a 59,412-grayordinate parcellated vector to the 360-ROI order."""
    z_mean = _zscore(tau_disc_mean)
    u_ts, idx = np.unique(ts_gray, return_index=True)
    order_z = np.argsort(z_mean)
    order_u = np.argsort(u_ts)
    out = np.empty(len(tau_disc_mean), dtype=np.float64)
    out[order_z] = feat_gray[idx[order_u]]
    return out


def _synthetic_ito_fallback(seed: int = 42) -> Dict[str, object]:
    """Build a synthetic Glasser-360 fallback bundle when offline."""
    rng = np.random.default_rng(seed)
    n = 360
    ang = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    coords_l = np.column_stack([-35.0 + 20.0 * np.cos(ang), 40.0 * np.sin(ang), 20.0 * np.sin(2.0 * ang)])
    coords_r = coords_l.copy()
    coords_r[:, 0] = -coords_r[:, 0]
    centers = np.vstack([coords_l, coords_r])
    dist_l = np.linalg.norm(coords_l[:, None, :] - coords_l[None, :, :], axis=-1)
    dist_r = dist_l.copy()
    full_d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    sc = np.exp(-full_d / 35.0)
    np.fill_diagonal(sc, 0.0)
    myelin = np.cos(np.concatenate([ang, ang])) + 0.25 * rng.standard_normal(n)
    margulies = 2.0 * myelin + 0.4 * rng.standard_normal(n)
    tau_base = 4.6 - 0.6 * _zscore(myelin)
    tau_disc = np.clip(tau_base + 0.25 * rng.standard_normal(n), 2.5, 9.0)
    tau_repl = np.clip(tau_base + 0.28 * rng.standard_normal(n), 2.5, 9.0)
    sa_mask = np.where(myelin >= np.quantile(myelin, 0.68), 1.0, -1.0)
    return {
        "tau_disc": tau_disc,
        "tau_repl": tau_repl,
        "tau_disc_subjects": tau_disc[:, None] + rng.normal(0.0, 0.4, (n, 20)),
        "tau_repl_subjects": tau_repl[:, None] + rng.normal(0.0, 0.4, (n, 20)),
        "myelin": myelin,
        "myelin_z": _zscore(myelin),
        "margulies": margulies,
        "sa_mask": sa_mask,
        "dist_l": dist_l,
        "dist_r": dist_r,
        "centers": centers,
        "sc_raw": sc,
        "sc_norm": _normalize_sc_spectral(sc),
        "network_partition": np.repeat(np.arange(1, 13), 30).astype(float),
        "source": "synthetic",
    }


def _load_ito_real_files() -> Dict[str, object]:
    """Download and parse all live Glasser-360 files for Ito et al. (2020)."""
    cdir = data_utils.cache_dir("ito2020")
    paths = {fn: data_utils.ensure_file(url, cdir / fn) for fn, url in ITO_FILES.items()}
    td_sub = np.loadtxt(paths["tau_disc.txt"], delimiter=",")
    tr_sub = np.loadtxt(paths["tau_repl.txt"], delimiter=",")
    td_med = np.median(td_sub, axis=1)
    tr_med = np.median(tr_sub, axis=1)
    ts_gray = np.loadtxt(paths["Timescales_v1.csv"])
    td_mean = np.mean(td_sub, axis=1)
    myelin = _map_grayordinates_to_360(td_mean, ts_gray, np.loadtxt(paths["MyelinParcellated.csv"]))
    # ColeLab's MarguliesGradientParcellated.csv has positive = sensory/unimodal (r(myelin, g1)=+0.526);
    # negate so positive = transmodal/DMN, matching standard Margulies (2016) & Ito et al. (2020) convention.
    margulies = -_map_grayordinates_to_360(td_mean, ts_gray, np.loadtxt(paths["MarguliesGradientParcellated.csv"]))
    sa_mask = _map_grayordinates_to_360(
        td_mean, ts_gray, np.loadtxt(paths["Networkmapping_SensoryAssociation.csv"])
    )
    sc_raw = np.asarray(loadmat(paths["SC_avg56.mat"])["SC_avg56"], dtype=np.float64)
    cb = loadmat(paths["Glasser360_codebook.mat"], squeeze_me=True, struct_as_record=False)["codeBook"]
    centers = np.vstack(cb.center).astype(np.float64)
    return {
        "tau_disc": td_med,
        "tau_repl": tr_med,
        "tau_disc_subjects": td_sub,
        "tau_repl_subjects": tr_sub,
        "myelin": myelin,
        "myelin_z": _zscore(myelin),
        "margulies": margulies,
        "sa_mask": sa_mask,
        "dist_l": np.loadtxt(paths["dist_L.txt"]),
        "dist_r": np.loadtxt(paths["dist_R.txt"]),
        "centers": centers,
        "sc_raw": sc_raw,
        "sc_norm": _normalize_sc_spectral(sc_raw),
        "network_partition": np.loadtxt(paths["network_partition.txt"]),
        "source": "live",
    }


def load_ito2020_data() -> Dict[str, object]:
    """Load live Glasser-360 Ito et al. (2020) dataset with synthetic fallback."""
    try:
        return _load_ito_real_files()
    except Exception as exc:
        warnings.warn(
            f"Falling back to synthetic ito2020 data ({type(exc).__name__}: {exc}).",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_ito_fallback()


def build_glasser360_connectivity(
    sc_norm: np.ndarray,
    centers: np.ndarray,
    speed_m_s: float = 10.0,
) -> Connectivity:
    """Wrap the normalized Glasser-360 SC and parcel centers into a TVB Connectivity."""
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    conn = Connectivity(
        weights=np.asarray(sc_norm, dtype=np.float64),
        tract_lengths=dists,
        centres=np.asarray(centers, dtype=np.float64),
        region_labels=np.array([f"G{i + 1:03d}" for i in range(sc_norm.shape[0])]),
        speed=np.array([speed_m_s]),
    )
    conn.configure()
    return conn


def _geodesic_binned_shuffle(
    vec: np.ndarray,
    dist_mat: np.ndarray,
    n_bins: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle values within geodesic-distance bins from the medial anchor."""
    anchor = int(np.argmin(np.mean(dist_mat, axis=1)))
    edges = np.quantile(dist_mat[anchor], np.linspace(0.0, 1.0, n_bins + 1))
    out = vec.copy()
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (dist_mat[anchor] >= lo) & (dist_mat[anchor] <= hi if b == n_bins - 1 else dist_mat[anchor] < hi)
        idx = np.where(mask)[0]
        if len(idx) > 1:
            out[idx] = rng.permutation(vec[idx])
    return out


def compute_spatial_null_stats(
    data: Dict[str, object],
    n_perm: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare observed tau correlations against geodesic-binned permutations."""
    tau = np.asarray(data["tau_disc"], dtype=np.float64)
    myelin = np.asarray(data["myelin"], dtype=np.float64)
    margulies = np.asarray(data["margulies"], dtype=np.float64)
    dist_l = np.asarray(data["dist_l"], dtype=np.float64)
    dist_r = np.asarray(data["dist_r"], dtype=np.float64)
    r_my = float(stats.pearsonr(tau, myelin).statistic)
    r_mg = float(stats.pearsonr(tau, margulies).statistic)
    rng = np.random.default_rng(seed)
    null_my = np.empty(n_perm, dtype=np.float64)
    null_mg = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        sh_l = _geodesic_binned_shuffle(tau[:180], dist_l, 8, rng)
        sh_r = _geodesic_binned_shuffle(tau[180:], dist_r, 8, rng)
        sh = np.concatenate([sh_l, sh_r])
        null_my[k] = float(stats.pearsonr(sh, myelin).statistic)
        null_mg[k] = float(stats.pearsonr(sh, margulies).statistic)
    p_my = float((np.sum(np.abs(null_my) >= abs(r_my)) + 1) / (n_perm + 1))
    p_mg = float((np.sum(np.abs(null_mg) >= abs(r_mg)) + 1) / (n_perm + 1))
    return {"r_myelin": r_my, "p_myelin": p_my, "r_margulies": r_mg, "p_margulies": p_mg}


def build_linear_jacobian(
    sc_norm: np.ndarray,
    myelin_z: np.ndarray,
    gamma0: float,
    alpha: float,
    g_val: float,
) -> np.ndarray:
    """Build the 360x360 Linear-model Jacobian with myelin-graded damping."""
    gamma_i = np.maximum(gamma0 * (1.0 + alpha * myelin_z), 0.02)
    return -np.diag(gamma_i) + g_val * sc_norm


def fast_lyapunov_tau(
    j_mat: np.ndarray,
    lags_s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute analytical autocorrelation curves and integrated tau via eigendecomposition.

    For real-symmetric Jacobians ``J = V diag(lam) V^T`` with ``Q = I``, the
    exact Lyapunov covariance is ``C(0) = -0.5 * J^{-1}`` and lagged diagonals
    are ``C_ii(lag) = sum_k V_ik^2 exp(lam_k * lag) / (-2 * lam_k)``.
    """
    if np.allclose(j_mat, j_mat.T, atol=1e-10):
        lam, vecs = np.linalg.eigh(j_mat)
        if float(lam[-1]) >= -1e-4:
            return np.full(j_mat.shape[0], np.nan), np.full((j_mat.shape[0], len(lags_s)), np.nan)
        weights = (vecs ** 2) * (-0.5 / lam)[None, :]
        diag0 = np.maximum(weights.sum(axis=1), 1e-12)
        acf = (weights @ np.exp(np.outer(lam, lags_s))) / diag0[:, None]
        tau_pred = np.trapezoid(np.clip(acf, 0.0, 1.0), lags_s, axis=1)
        return tau_pred, acf
    cov0, _ = control.lyapunov_lagged_fc(j_mat, np.eye(j_mat.shape[0]), tau=0.0)
    eigvals, eigvecs = np.linalg.eig(j_mat)
    if float(np.max(np.real(eigvals))) >= -1e-4:
        return np.full(j_mat.shape[0], np.nan), np.full((j_mat.shape[0], len(lags_s)), np.nan)
    vc = np.linalg.solve(eigvecs, cov0)
    diag0 = np.maximum(np.diag(cov0), 1e-12)
    acf = np.empty((j_mat.shape[0], len(lags_s)), dtype=np.float64)
    for k, lag in enumerate(lags_s):
        exp_d = np.exp(eigvals * float(lag))
        diag_lag = np.real(np.sum(eigvecs * (exp_d[:, None] * vc).T, axis=1))
        acf[:, k] = diag_lag / diag0
    tau_pred = np.trapezoid(np.clip(acf, 0.0, 1.0), lags_s, axis=1)
    return tau_pred, acf


def _tau_fit_loss(
    theta: np.ndarray,
    sc_norm: np.ndarray,
    myelin_z: np.ndarray,
    tau_emp: np.ndarray,
    lags_s: np.ndarray,
    allow_alpha: bool,
) -> float:
    """MSE objective for fitting (gamma0, alpha, g_val) to empirical tau."""
    gamma0 = float(theta[0])
    g_val = float(theta[1])
    alpha = float(theta[2]) if allow_alpha else 0.0
    if not (0.05 <= gamma0 <= 1.2 and 0.0 <= g_val <= 0.45 and -0.45 <= alpha <= 0.55):
        return 1e6
    j_mat = build_linear_jacobian(sc_norm, myelin_z, gamma0, alpha, g_val)
    tau_pred, _ = fast_lyapunov_tau(j_mat, lags_s)
    if not np.all(np.isfinite(tau_pred)):
        return 1e6
    return float(np.mean((tau_pred - tau_emp) ** 2))


def fit_timescale_model(
    sc_norm: np.ndarray,
    myelin_z: np.ndarray,
    tau_disc: np.ndarray,
    tau_repl: np.ndarray,
    lags_s: np.ndarray,
    allow_alpha: bool = True,
) -> Dict[str, object]:
    """Fit 2- or 3-parameter TVB Linear model on discovery tau and validate on replication."""
    x0 = np.array([0.28, 0.14, 0.22]) if allow_alpha else np.array([0.28, 0.14])
    res = optimize.minimize(
        _tau_fit_loss,
        x0,
        args=(sc_norm, myelin_z, tau_disc, lags_s, allow_alpha),
        method="Nelder-Mead",
        options={"maxiter": 90, "xatol": 5e-3, "fatol": 1e-4},
    )
    gamma0, g_val = float(res.x[0]), float(res.x[1])
    alpha = float(res.x[2]) if allow_alpha else 0.0
    j_mat = build_linear_jacobian(sc_norm, myelin_z, gamma0, alpha, g_val)
    tau_pred, acf = fast_lyapunov_tau(j_mat, lags_s)
    return {
        "gamma0": gamma0,
        "g_val": g_val,
        "alpha": alpha,
        "jacobian": j_mat,
        "tau_pred": tau_pred,
        "acf": acf,
        "r_disc": float(stats.pearsonr(tau_pred, tau_disc).statistic),
        "r_repl": float(stats.pearsonr(tau_pred, tau_repl).statistic),
        "rmse_disc": float(np.sqrt(np.mean((tau_pred - tau_disc) ** 2))),
        "rmse_repl": float(np.sqrt(np.mean((tau_pred - tau_repl) ** 2))),
    }


def compute_evoked_impulse_metrics(
    j_mat: np.ndarray,
    t_grid: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute localized impulse-response integration window and spread across nodes."""
    eigvals, eigvecs = np.linalg.eig(j_mat)
    inv_v = np.linalg.inv(eigvecs)
    n = j_mat.shape[0]
    self_resp = np.empty((n, len(t_grid)), dtype=np.float64)
    total_auc = np.empty(n, dtype=np.float64)
    half_life = np.empty(n, dtype=np.float64)
    for k, t_val in enumerate(t_grid):
        exp_t = (eigvecs * np.exp(eigvals * float(t_val))[None, :]) @ inv_v
        self_resp[:, k] = np.real(np.diag(exp_t))
    self_auc = np.trapezoid(np.maximum(self_resp, 0.0), t_grid, axis=1)
    for i in range(n):
        idx = np.where(self_resp[i] <= 0.5)[0]
        half_life[i] = float(t_grid[idx[0]]) if len(idx) else float(t_grid[-1])
    # Exact network integral int_0^inf exp(t J) dt = -J^{-1}
    resolvent = -np.linalg.inv(j_mat)
    total_auc = np.sum(resolvent, axis=0)
    self_fraction = np.diag(resolvent) / np.maximum(total_auc, 1e-12)
    return {
        "self_resp": self_resp,
        "self_auc": self_auc,
        "half_life": half_life,
        "total_auc": total_auc,
        "self_fraction": self_fraction,
    }


def relax_rww_fixed_point(
    rww: models.ReducedWongWang,
    sc_norm: np.ndarray,
    coupling_a: float = 0.25,
    tol: float = 1e-7,
    max_iter: int = 6000,
) -> Tuple[np.ndarray, bool, float]:
    """Relax 1-variable ``ReducedWongWang`` to steady state until ``max|dfun| < tol``."""
    n = sc_norm.shape[0]
    x = np.full((1, n, 1), 0.15, dtype=np.float64)
    max_df = float("inf")
    for _ in range(max_iter):
        c = (sc_norm @ x[0, :, 0])[None, :, None] * float(coupling_a)
        dx = rww.dfun(x, c)
        max_df = float(np.max(np.abs(dx)))
        if max_df < tol:
            return x, True, max_df
        x = np.clip(x + 2.0 * dx, 1e-6, 0.999)
    return x, max_df < 1e-5, max_df


def compute_rww_linearized_tau(
    sc_norm: np.ndarray,
    myelin_z: np.ndarray,
    g_val: float = 0.05,
    w_base: float = 0.60,
    w_grad: float = 0.10,
) -> Dict[str, object]:
    """Validate hierarchy with TVB ReducedWongWang linearized Jacobian and Lyapunov FC."""
    n = sc_norm.shape[0]
    w_vec = np.clip(w_base - w_grad * myelin_z, 0.35, 1.05)
    rww = models.ReducedWongWang(w=w_vec[:, None])
    x_star, ok, max_df = relax_rww_fixed_point(rww, sc_norm, coupling_a=g_val)
    a0, a_coupling = network_jacobian(rww, x_star, weights=sc_norm, coupling_a=g_val)
    j_rww = a0 + a_coupling
    max_re = float(np.max(np.real(np.linalg.eigvals(j_rww))))
    fc_rww = lyapunov_fc(j_rww, np.eye(n), obs_svar=0, n_nodes=n)
    lags_ms = np.linspace(0.0, 8000.0, 81)
    tau_ms, _ = fast_lyapunov_tau(j_rww, lags_ms)
    return {
        "converged": bool(ok),
        "max_df": float(max_df),
        "max_re": max_re,
        "fc_rww": fc_rww,
        "tau_ms": tau_ms,
        "x_star": x_star[0, :, 0],
    }


def plot_empirical_hierarchy(
    data: Dict[str, object],
    null_stats: Dict[str, float],
) -> plt.Figure:
    """Plot discovery vs replication tau, myelin/gradient links, and S-A split."""
    tau_d = np.asarray(data["tau_disc"])
    tau_r = np.asarray(data["tau_repl"])
    myelin = np.asarray(data["myelin"])
    marg = np.asarray(data["margulies"])
    sa = np.asarray(data["sa_mask"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    r_dr = float(stats.pearsonr(tau_d, tau_r).statistic)
    sc_d = axes[0].scatter(tau_d, tau_r, s=16, alpha=0.65, c=myelin, cmap="viridis_r")
    fig.colorbar(sc_d, ax=axes[0], shrink=0.84, label="T1w/T2w myelin")
    lims = [min(tau_d.min(), tau_r.min()), max(tau_d.max(), tau_r.max())]
    axes[0].plot(lims, lims, "k--", lw=1.0)
    axes[0].set_title(f"Discovery vs Replication (r = {r_dr:.3f})")
    axes[0].set_xlabel(r"Discovery median $\tau$ (s)")
    axes[0].set_ylabel(r"Replication median $\tau$ (s)")

    axes[1].scatter(myelin, tau_d, s=16, alpha=0.65, color="#1f77b4", label="Myelin (T1w/T2w)")
    coef = np.polyfit(myelin, tau_d, 1)
    xs = np.linspace(myelin.min(), myelin.max(), 50)
    axes[1].plot(xs, np.polyval(coef, xs), color="#d62728", lw=1.8)
    axes[1].set_title(
        f"Myelin r={null_stats['r_myelin']:.3f} (p={null_stats['p_myelin']:.3g}) | "
        f"G1 r={null_stats['r_margulies']:+.3f}"
    )
    axes[1].set_xlabel("Cortical Myelin (T1w/T2w)")
    axes[1].set_ylabel(r"Intrinsic timescale $\tau$ (s)")

    sens = tau_d[sa > 0]
    assoc = tau_d[sa < 0]
    axes[2].boxplot([sens, assoc], tick_labels=["Sensory\n(n=" + str(len(sens)) + ")", "Association\n(n=" + str(len(assoc)) + ")"])
    axes[2].scatter(np.full(len(sens), 1.0) + np.random.default_rng(1).normal(0, 0.04, len(sens)), sens, s=10, alpha=0.35, color="#2ca02c")
    axes[2].scatter(np.full(len(assoc), 2.0) + np.random.default_rng(2).normal(0, 0.04, len(assoc)), assoc, s=10, alpha=0.35, color="#9467bd")
    axes[2].set_title("Sensory vs Association Timescales")
    axes[2].set_ylabel(r"Median $\tau$ (s)")
    fig.suptitle("Ito et al. (2020) Empirical Glasser-360 Intrinsic Timescales", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_fit_and_acf(
    data: Dict[str, object],
    fit_hom: Dict[str, object],
    fit_het: Dict[str, object],
    lags_s: np.ndarray,
    acf_check: np.ndarray,
) -> plt.Figure:
    """Plot homogeneous vs myelin-graded TVB Linear fits and sample ACF curves."""
    tau_d = np.asarray(data["tau_disc"])
    tau_r = np.asarray(data["tau_repl"])
    myelin_z = np.asarray(data["myelin_z"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    axes[0].scatter(fit_hom["tau_pred"], tau_r, s=14, alpha=0.55, color="#7f7f7f", label=f"Homog. (r={fit_hom['r_repl']:.3f})")
    axes[0].scatter(fit_het["tau_pred"], tau_r, s=14, alpha=0.65, color="#d62728", label=f"Myelin-graded (r={fit_het['r_repl']:.3f})")
    lims = [min(tau_r.min(), fit_het["tau_pred"].min()), max(tau_r.max(), fit_het["tau_pred"].max())]
    axes[0].plot(lims, lims, "k--", lw=1.0)
    axes[0].set_title("Out-of-Sample Replication Fit")
    axes[0].set_xlabel(r"TVB predicted $\tau$ (s)")
    axes[0].set_ylabel(r"Empirical replication $\tau$ (s)")
    axes[0].legend(fontsize=8)

    order = np.argsort(myelin_z)
    idx_hi = order[-10:]
    idx_lo = order[:10]
    axes[1].plot(lags_s, acf_check[idx_hi].mean(axis=0), color="#2ca02c", lw=2.2, label="Top-10 myelin (sensory)")
    axes[1].plot(lags_s, acf_check[idx_lo].mean(axis=0), color="#9467bd", lw=2.2, label="Bottom-10 myelin (assoc.)")
    axes[1].set_title("TVB Lyapunov Autocorrelation Curves")
    axes[1].set_xlabel("Lag (s)")
    axes[1].set_ylabel("Normalized autocorrelation")
    axes[1].legend(fontsize=8)

    labels = ["Homog.\n(disc)", "Homog.\n(repl)", "Myelin\n(disc)", "Myelin\n(repl)"]
    vals = [fit_hom["r_disc"], fit_hom["r_repl"], fit_het["r_disc"], fit_het["r_repl"]]
    colors = ["#9e9e9e", "#bdbdbd", "#e34a33", "#b30000"]
    bars = axes[2].bar(labels, vals, color=colors)
    for bar, val in zip(bars, vals):
        if val >= 0.0:
            axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
        else:
            axes[2].text(bar.get_x() + bar.get_width() / 2, val - 0.015, f"{val:.3f}", ha="center", va="top", fontsize=8)
    axes[2].axhline(0.0, color="k", lw=0.8)
    axes[2].set_ylim(min(0.0, min(vals)) - 0.12, max(vals) + 0.14)
    axes[2].set_title("2- vs 3-Parameter Fit Summary")
    axes[2].set_ylabel(r"Pearson $r$ vs empirical $\tau$")
    fig.suptitle("TVB Linear Model Fitted via Lyapunov Autocorrelation Integral", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_evoked_vs_rest(
    data: Dict[str, object],
    t_grid: np.ndarray,
    evoked: Dict[str, np.ndarray],
    tau_pred: np.ndarray,
    rww_res: Dict[str, object],
) -> plt.Figure:
    """Plot localized vs distributed impulse responses and ReducedWongWang check."""
    myelin_z = np.asarray(data["myelin_z"])
    order = np.argsort(myelin_z)
    idx_sens = order[-10:]
    idx_assoc = order[:10]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    axes[0].plot(t_grid, evoked["self_resp"][idx_sens].mean(axis=0), color="#2ca02c", lw=2.2, label="Sensory (high myelin)")
    axes[0].plot(t_grid, evoked["self_resp"][idx_assoc].mean(axis=0), color="#9467bd", lw=2.2, label="Association (low myelin)")
    axes[0].axhline(0.5, color="k", ls="--", lw=0.9)
    axes[0].set_title("Localized Impulse Response Decay")
    axes[0].set_xlabel("Time post-pulse (s)")
    axes[0].set_ylabel("Normalized self-response")
    axes[0].legend(fontsize=8)

    r_hl = float(stats.pearsonr(tau_pred, evoked["half_life"]).statistic)
    sc = axes[1].scatter(tau_pred, evoked["self_fraction"], c=myelin_z, cmap="viridis", s=16, alpha=0.7)
    fig.colorbar(sc, ax=axes[1], label="Myelin z-score")
    axes[1].set_title(f"Self-Retention vs Rest τ (t½ r={r_hl:.3f})")
    axes[1].set_xlabel(r"Resting intrinsic $\tau$ (s)")
    axes[1].set_ylabel("Fraction of response staying local")

    r_rww = float(stats.pearsonr(rww_res["tau_ms"], data["tau_disc"]).statistic)
    axes[2].scatter(rww_res["tau_ms"], data["tau_disc"], s=16, alpha=0.65, color="#ff7f0e")
    axes[2].set_title(f"ReducedWongWang Check (r = {r_rww:.3f})")
    axes[2].set_xlabel(r"Linearized RWW $\tau$ (ms, neural)")
    axes[2].set_ylabel(r"Empirical median $\tau$ (s, BOLD)")
    fig.suptitle("Rest vs Evoked Hierarchy & Biophysical ReducedWongWang Validation", fontweight="bold")
    fig.tight_layout()
    return fig
