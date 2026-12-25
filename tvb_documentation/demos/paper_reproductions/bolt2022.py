# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, Complex PCA (CPCA), wave analysis, and plotting for Bolt et al. (2022).

Paper: Bolt, T., Nomi, J. S., Bzdok, D., Salas, J. A., Chang, C., Yeo, B. T. T.,
Uddin, L. Q., & Keilholz, S. D. (2022). A parsimonious description of global functional
brain organization in three spatiotemporal patterns. *Nature Neuroscience*, 25(8), 1093–1103.
DOI: 10.1038/s41593-022-01118-1 (Springer green OA; no manuscript figures copied).
Data: https://github.com/tsb46/BOLD_WAVES/tree/master/demo_files
"""

from __future__ import annotations

import pickle
import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats
from tvb.analyzers import waves

from . import data_utils

BOLT_RAW_BASE = "https://raw.githubusercontent.com/tsb46/BOLD_WAVES/master/demo_files"
BOLT_FILES = (
    "pca_complex_eigenvalues.pkl",
    "pca_complex_ts.pkl",
    "global_synch_results_w50.pkl",
)


def _synthetic_bolt_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    eigs = np.array([2050.0, 650.0, 540.0, 290.0, 260.0, 230.0, 170.0, 145.0, 128.0, 114.0])
    n_t = 4000
    t = np.arange(n_t, dtype=np.float64) * 0.72
    ts_c = np.zeros((n_t, 10), dtype=np.complex128)
    for k in range(10):
        amp = np.sqrt(eigs[k] / 3.0) * (1.0 + 0.35 * np.sin(2.0 * np.pi * 0.004 * (k + 1) * t))
        phase = 2.0 * np.pi * (0.03 + 0.005 * k) * t + rng.uniform(0.0, 2.0 * np.pi)
        ts_c[:, k] = amp * np.exp(1j * phase)
    gs = 1600.0 + 450.0 * np.sin(2.0 * np.pi * 0.008 * t) + 120.0 * rng.standard_normal(n_t)
    return {
        "eigenvalues": eigs,
        "complex_ts": ts_c,
        "global_synch": np.clip(gs, 500.0, 4500.0),
        "is_synthetic": True,
    }


def _load_pickle(path) -> object:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def load_bolt2022_dataset(seed: int = 42) -> Dict[str, object]:
    """Load compact CPCA eigenvalues, complex PC time series, and global synchrony pickles."""
    bdir = data_utils.cache_dir("bolt2022")
    try:
        paths = {fn: data_utils.ensure_file(f"{BOLT_RAW_BASE}/{fn}", bdir / fn) for fn in BOLT_FILES}
        eigs = np.asarray(_load_pickle(paths["pca_complex_eigenvalues.pkl"]), dtype=np.float64).ravel()
        cts = np.asarray(_load_pickle(paths["pca_complex_ts.pkl"]), dtype=np.complex128)
        gs_raw = _load_pickle(paths["global_synch_results_w50.pkl"])
        gs = np.asarray(gs_raw, dtype=np.float64).ravel()
        return {
            "eigenvalues": eigs,
            "complex_ts": cts,
            "global_synch": gs,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Bolt et al. (2022) dataset ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_bolt_dataset(seed=seed)


def compute_analytic_signal(
    ts_t_n: np.ndarray,
    fs_hz: float,
    band: Tuple[float, float] = (0.01, 0.10),
) -> np.ndarray:
    """Z-score, bandpass-filter, and Hilbert-transform BOLD series ``(n_t, n_nodes)``."""
    x = np.asarray(ts_t_n, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1e-12)
    x = x / std
    nyq = 0.5 * fs_hz
    low = max(band[0], 0.002)
    high = min(band[1], 0.90 * nyq)
    if high > low * 1.15 and x.shape[0] > 32:
        sos = signal.butter(3, [low, high], btype="bandpass", fs=fs_hz, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=0)
    return signal.hilbert(x, axis=0)


def compute_complex_pca(analytic_t_n: np.ndarray, n_modes: int = 10) -> Dict[str, np.ndarray]:
    """Run Complex PCA via SVD on complex analytic matrix ``(n_t, n_nodes)``."""
    z = np.asarray(analytic_t_n, dtype=np.complex128)
    z = z - z.mean(axis=0, keepdims=True)
    u_mat, s_vals, vh = np.linalg.svd(z, full_matrices=False)
    eigs = (s_vals ** 2) / max(z.shape[0] - 1, 1)
    k = min(n_modes, len(eigs))
    eig_top = eigs[:k]
    total = max(float(eigs.sum()), 1e-12)
    # Complex spatial loadings and temporal scores
    loadings = vh[:k].T  # (n_nodes, k)
    scores = u_mat[:, :k] * s_vals[:k]
    # Phase delays of Pattern 1 relative to circular mean
    p1_phase = np.angle(loadings[:, 0])
    circ_mean = np.angle(np.mean(np.exp(1j * p1_phase)))
    p1_delay = np.angle(np.exp(1j * (p1_phase - circ_mean)))
    return {
        "eigenvalues": eig_top,
        "var_ratio": eig_top / total,
        "var_ratio_top10": eig_top / max(float(eig_top.sum()), 1e-12),
        "loadings": loadings,
        "scores": scores,
        "p1_phase_delay_rad": p1_delay,
        "p1_amp": np.abs(loadings[:, 0]),
    }


def build_spatial_kernel(tract_lengths: np.ndarray, lam: float = 0.03) -> np.ndarray:
    """Construct row-normalized pure exponential distance kernel ``exp(-lam * d)``."""
    d = np.asarray(tract_lengths, dtype=np.float64)
    ker = np.exp(-lam * d)
    np.fill_diagonal(ker, 0.0)
    row_sum = np.maximum(ker.sum(axis=1, keepdims=True), 1e-12)
    return ker / row_sum


def circular_linear_corr(angles_rad: np.ndarray, linear_vals: np.ndarray) -> Tuple[float, float]:
    """Compute Mardia's circular–linear correlation ``r_cl`` and asymptotic chi-square p-value."""
    ang = np.asarray(angles_rad, dtype=np.float64).ravel()
    lin = np.asarray(linear_vals, dtype=np.float64).ravel()
    if ang.size < 4 or np.std(lin) < 1e-12:
        return 0.0, 1.0
    c_val = np.cos(ang)
    s_val = np.sin(ang)
    r_xc = float(np.corrcoef(lin, c_val)[0, 1])
    r_xs = float(np.corrcoef(lin, s_val)[0, 1])
    r_cs = float(np.corrcoef(c_val, s_val)[0, 1])
    denom = max(1.0 - r_cs * r_cs, 1e-12)
    r2 = np.clip((r_xc * r_xc + r_xs * r_xs - 2.0 * r_xc * r_xs * r_cs) / denom, 0.0, 1.0)
    r_cl = float(np.sqrt(r2))
    p_val = float(stats.chi2.sf(ang.size * r2, df=2))
    return r_cl, p_val


def evaluate_wave_metrics(
    ts_t_n: np.ndarray,
    fs_hz: float,
    tract_lengths: np.ndarray,
    band: Tuple[float, float] = (0.01, 0.10),
    lam: float = 0.03,
    cascade_lags: Tuple[int, ...] = (2, 5, 10),
) -> Dict[str, object]:
    """Compute CPCA, local Kuramoto order, amplitude turbulence, and information cascade.

    Note: ``waves.information_cascade`` evaluates lagged spatial correlation across
    ``cascade_lags`` TRs (longer lags reduce pure bandpass-filter autocorrelation).
    """
    analytic = compute_analytic_signal(ts_t_n, fs_hz=fs_hz, band=band)
    cpca = compute_complex_pca(analytic, n_modes=10)
    phases = np.angle(analytic)
    ker = build_spatial_kernel(tract_lengths, lam=lam)
    lko = waves.local_kuramoto_order(phases, ker)
    turb = float(waves.amplitude_turbulence(phases, ker, is_phase=True))
    casc = waves.information_cascade(
        phases, tract_lengths, lags=cascade_lags, lam=lam, zero_diagonal=True, is_phase=True
    )
    # Spectral distance between simulated and empirical shapes is computed in caller
    phi = np.asarray(cpca["p1_phase_delay_rad"], dtype=np.float64)
    circ_r = float(np.abs(np.mean(np.exp(1j * phi))))
    circ_std = float(np.sqrt(-2.0 * np.log(max(circ_r, 1e-12))))
    return {
        "cpca": cpca,
        "lko_mean": float(np.mean(lko)),
        "lko_std": float(np.std(lko)),
        "turbulence": turb,
        "cascade": np.asarray(casc, dtype=np.float64),
        "cascade_lags": np.asarray(cascade_lags, dtype=np.int64),
        "top3_frac": float(cpca["var_ratio"][:3].sum()),
        "top3_of_10": float(cpca["var_ratio_top10"][:3].sum()),
        "phase_spread_rad": circ_std,
        "phases": phases,
    }


def extract_lag_projection(ts_t_n: np.ndarray, max_lag: int = 6) -> np.ndarray:
    """Estimate mean signed lag-covariance peak per node (parabolic sub-TR interpolation).

    Follows Bolt et al. (2022) / Mitra et al. (2014) lag projections: for every
    ordered pair ``(i, j)``, locate the argmax of the **signed** cross-covariance
    over ``[-max_lag, +max_lag]`` TRs, refine the peak lag with a 3-point
    parabolic fit, zero the diagonal, and average across target nodes.
    """
    x = np.asarray(ts_t_n, dtype=np.float64)
    x = (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-12)
    n_t, n_reg = x.shape
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    xc_stack = np.zeros((len(lags), n_reg, n_reg), dtype=np.float64)
    for k, lag in enumerate(lags):
        if lag == 0:
            xc_stack[k] = (x.T @ x) / max(n_t, 1)
        elif lag > 0:
            xc_stack[k] = (x[:-lag].T @ x[lag:]) / max(n_t - lag, 1)
        else:
            xc_stack[k] = (x[-lag:].T @ x[:lag]) / max(n_t + lag, 1)
    k_max = np.argmax(xc_stack, axis=0)
    td = lags[k_max].astype(np.float64)
    ii, jj = np.indices((n_reg, n_reg))
    interior = (k_max > 0) & (k_max < len(lags) - 1)
    km = k_max[interior]
    ym = xc_stack[km - 1, ii[interior], jj[interior]]
    y0 = xc_stack[km, ii[interior], jj[interior]]
    yp = xc_stack[km + 1, ii[interior], jj[interior]]
    denom = ym - 2.0 * y0 + yp
    delta = np.where(np.abs(denom) > 1e-12, 0.5 * (ym - yp) / denom, 0.0)
    td[interior] = lags[km] + np.clip(delta, -0.5, 0.5)
    np.fill_diagonal(td, 0.0)
    return np.mean(td, axis=1)


def _normalize_scree(vals: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64).ravel()[:10]
    return v / max(float(v.sum()), 1e-12)


def plot_empirical_cpca(
    emp_data: Dict[str, object],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical CPCA scree, complex PC1–3 trajectories, and global synchrony trace."""
    eigs = np.asarray(emp_data["eigenvalues"], dtype=np.float64)
    cts = np.asarray(emp_data["complex_ts"], dtype=np.complex128)
    gs = np.asarray(emp_data["global_synch"], dtype=np.float64)
    modes = np.arange(1, len(eigs) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    fig.suptitle(
        "Bolt et al. (2022) — Open Empirical CPCA Dataset Summary (tsb46/BOLD_WAVES)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.5,
        fontweight="bold",
    )

    axes[0].bar(modes, 100.0 * _normalize_scree(eigs), color=["#e63946"] * 3 + ["#8d99ae"] * (len(eigs) - 3))
    axes[0].set_xticks(modes)
    axes[0].set_xlabel("Complex PC index")
    axes[0].set_ylabel("Share of top-10 eigenvalues (%)")
    top3_pct = 100.0 * float(eigs[:3].sum() / eigs.sum())
    axes[0].set_title(f"CPCA Scree (Top 3 = {top3_pct:.1f}% of top-10)")
    axes[0].grid(axis="y", alpha=0.3)

    n_show = min(400, cts.shape[0])
    t_idx = np.arange(n_show)
    colors = ["#e63946", "#1d3557", "#2a9d8f"]
    for k, col in enumerate(colors):
        axes[1].plot(t_idx, np.real(cts[:n_show, k]), lw=1.3, color=col, label=f"cPC{k + 1} (real)")
    axes[1].set_xlabel("Sample index (subset)")
    axes[1].set_ylabel("Complex PC score (a.u.)")
    axes[1].set_title("Empirical cPC1–3 Wave Trajectories")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.3)

    n_gs = min(3000, len(gs))
    axes[2].plot(np.arange(n_gs), gs[:n_gs], color="#457b9d", lw=0.9)
    axes[2].axhline(float(np.median(gs)), color="#e63946", ls="--", lw=1.3, label=f"Median={np.median(gs):.0f}")
    axes[2].set_xlabel("Window index (w=50)")
    axes[2].set_ylabel("Global synchrony (unnorm. a.u., w=50)")
    axes[2].set_title("Windowed Global Synchrony (non-Kuramoto scale)")
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tvb_cpca_and_waves(
    emp_eigs: np.ndarray,
    best_metrics: Dict[str, object],
    lag_proj: np.ndarray,
    g_vals: np.ndarray,
    cv_vals: np.ndarray,
    turb_grid: np.ndarray,
    top3_grid: np.ndarray,
    spread_grid: np.ndarray,
    best_idx: Tuple[int, int],
) -> plt.Figure:
    """Plot TVB vs. empirical CPCA scree, phase-delay vs. lag projection, and (G, cv) sweeps."""
    cpca = best_metrics["cpca"]
    sim_eigs = np.asarray(cpca["eigenvalues"], dtype=np.float64)
    p1_delay = np.asarray(cpca["p1_phase_delay_rad"], dtype=np.float64)
    modes = np.arange(1, len(sim_eigs) + 1)

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 8.0))
    fig.suptitle(
        "TVB Delayed Infra-Slow SupHopf + Balloon BOLD — CPCA & Wave Metrics",
        fontsize=12,
        fontweight="bold",
    )

    emp_n = 100.0 * _normalize_scree(emp_eigs)
    sim_n = 100.0 * _normalize_scree(sim_eigs)
    w = 0.38
    axes[0, 0].bar(modes - 0.5 * w, emp_n, width=w, color="#e63946", label="Empirical CPCA")
    axes[0, 0].bar(modes + 0.5 * w, sim_n, width=w, color="#1d3557", label="TVB SupHopf+BOLD")
    axes[0, 0].set_xticks(modes)
    axes[0, 0].set_xlabel("Complex PC index")
    axes[0, 0].set_ylabel("Share of top-10 (%)")
    r_scree = float(np.corrcoef(emp_n, sim_n)[0, 1])
    axes[0, 0].set_title(f"CPCA Scree Match (r = {r_scree:.2f})")
    axes[0, 0].text(
        0.97, 0.72,
        f"Top-3 (%):\nEmp: {emp_n[0]:.1f}, {emp_n[1]:.1f}, {emp_n[2]:.1f}\n"
        f"TVB: {sim_n[0]:.1f}, {sim_n[1]:.1f}, {sim_n[2]:.1f}",
        transform=axes[0, 0].transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[0, 0].grid(axis="y", alpha=0.3)

    axes[0, 1].scatter(lag_proj, p1_delay, s=34, color="#2a9d8f", alpha=0.85, edgecolors="k", linewidths=0.3)
    r_cl, p_cl = circular_linear_corr(p1_delay, lag_proj)
    axes[0, 1].set_xlabel("Mean signed lag-covariance peak (TR)")
    axes[0, 1].set_ylabel("cPC1 relative phase delay (rad)")
    p_str = "p<1e-3" if p_cl < 1e-3 else f"p={p_cl:.3f}"
    axes[0, 1].set_title(rf"cPC1 Phase vs. Lag ($r_{{cl}}$={r_cl:.2f}, {p_str})")
    axes[0, 1].grid(alpha=0.3)

    casc = np.asarray(best_metrics["cascade"], dtype=np.float64)
    c_lags = np.asarray(best_metrics.get("cascade_lags", np.arange(1, len(casc) + 1)))
    axes[0, 2].plot(c_lags, casc, "o-", color="#e76f51", lw=2.2, ms=7)
    axes[0, 2].set_xlabel("Propagation lag (TR)")
    axes[0, 2].set_ylabel(r"Same-scale $R_\lambda$ autocorr (signed)")
    axes[0, 2].set_title(
        f"Cascade | LKO={best_metrics['lko_mean']:.2f} | Turb={best_metrics['turbulence']:.3f}"
    )
    axes[0, 2].set_xticks(c_lags)
    axes[0, 2].grid(alpha=0.3)

    for panel_i, (ax, grid, title, cmap) in enumerate([
        (axes[1, 0], top3_grid * 100.0, "Top-3 share of Top-10 (%)", "magma"),
        (axes[1, 1], turb_grid, "Amplitude Turbulence (R_std)", "viridis"),
        (axes[1, 2], spread_grid, "cPC1 Phase-Delay Spread (rad)", "plasma"),
    ]):
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(np.arange(len(cv_vals)))
        ax.set_xticklabels([f"{c:.0f}" for c in cv_vals])
        ax.set_yticks(np.arange(len(g_vals)))
        ax.set_yticklabels([f"{g:.2g}" for g in g_vals])
        ax.plot(best_idx[1], best_idx[0], "*", color="cyan", ms=13, markeredgecolor="k", label=f"★ G={g_vals[best_idx[0]]:.2g}, cv={cv_vals[best_idx[1]]:.0f}")
        ax.set_xlabel("Conduction speed cv (mm/s)")
        ax.set_ylabel("Global coupling G")
        ax.set_title(title)
        if panel_i == 0:
            ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.88)
        fig.colorbar(im, ax=ax, shrink=0.82)

    fig.tight_layout()
    return fig
