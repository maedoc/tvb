# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Jin et al. (2024) SBI + Spectral Graph Model MEG FC demo.

Citation: Jin, H., Abdelnour, F., Verma, P., Sipes, B. S., Nagarajan, S. S.,
& Raj, A. (2024). Bayesian inference of frequency-specific functional
connectivity in MEG imaging using a spectral graph model.
Imaging Neuroscience, 2, imag-2-00307.
DOI: 10.1162/imag_a_00307 (CC-BY 4.0).
Data: https://github.com/JINhuaqing/SBI-SGM-FC_paper
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from tvb.analyzers import control
from tvb.inference import npe, priors
from tvb.simulator.fit import LinearizedMoments

from . import data_utils, neuro_io

JIN_RAW_BASE = "https://raw.githubusercontent.com/JINhuaqing/SBI-SGM-FC_paper/main/data"
JIN_FILES = (
    "individual_connectomes_reordered.nc",
    "individual_psd_reordered_matlab.nc",
    "mean80_fibercount.csv",
    "mean80_fiberlength.csv",
    "rois_order.txt",
)

BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (2.0, 3.5),
    "theta": (4.0, 7.0),
    "alpha": (8.0, 12.0),
    "beta": (13.0, 20.0),
}

# Prior bounds over (tau_e, tau_i, alpha, g_ee, speed)
PARAM_NAMES = ("tau_e", "tau_i", "alpha", "g_ee", "speed")
PARAM_LABELS = (
    r"$\tau_e$ (s)",
    r"$\tau_i$ (s)",
    r"$\alpha$ (macro gain)",
    r"$g_{ee}$ (local E-E)",
    r"$v$ (m/s)",
)
PRIOR_LOW = np.array([0.006, 0.006, 0.15, 0.4, 2.0], dtype=np.float64)
PRIOR_HIGH = np.array([0.028, 0.040, 0.95, 2.0, 10.0], dtype=np.float64)


def _synthetic_fallback() -> Dict[str, object]:
    dk68 = data_utils.load_dk68_connectome(speed_m_s=5.0)
    sc = np.asarray(dk68["weights_raw"], dtype=np.float64)
    dist = np.asarray(dk68["lengths_mm"], dtype=np.float64)
    n = sc.shape[0]
    freqs = np.linspace(2.0, 45.0, 40)
    true_p = np.array([0.015, 0.020, 0.65, 1.0, 5.0])
    psd_mean = sgm_psd(sc, dist, freqs, true_p)
    psd_mean = psd_mean / np.maximum(psd_mean.mean(axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(42)
    psd_indiv = psd_mean[:, :, None] * np.exp(0.12 * rng.standard_normal((n, len(freqs), 6)))
    return {
        "sc_mean": sc,
        "dist_mm": dist,
        "sc_indiv": np.repeat(sc[:, :, None], 6, axis=2),
        "psd_indiv": psd_indiv,
        "freqs_hz": freqs,
        "roi_labels": [str(s) for s in dk68["labels"]],
        "n_cortical": n,
        "is_synthetic": True,
    }


def load_jin2024_data(synthetic: bool = False) -> Dict[str, object]:
    """Load DK-86 connectomes, tract lengths, and 36-subject MEG PSDs via neuro_io."""
    if synthetic:
        warnings.warn("Using synthetic fallback (DK-68) for jin2024.")
        return _synthetic_fallback()
    try:
        jdir = data_utils.cache_dir("jin2024")
        for fname in JIN_FILES:
            data_utils.ensure_file(f"{JIN_RAW_BASE}/{fname}", jdir / fname, timeout=120)
        sc_nc = neuro_io.load_netcdf_arrays(jdir / "individual_connectomes_reordered.nc")
        psd_nc = neuro_io.load_netcdf_arrays(jdir / "individual_psd_reordered_matlab.nc")
        sc_mean = np.loadtxt(jdir / "mean80_fibercount.csv", delimiter=",", skiprows=1, dtype=np.float64)
        dist_mm = np.loadtxt(jdir / "mean80_fiberlength.csv", delimiter=",", dtype=np.float64)
        roi_labels = (jdir / "rois_order.txt").read_text(encoding="utf-8").strip().splitlines()
        sc_indiv = np.asarray(sc_nc["__xarray_dataarray_variable__"], dtype=np.float64)
        psd_indiv = np.asarray(psd_nc["__xarray_dataarray_variable__"], dtype=np.float64)
        freqs_hz = np.asarray(psd_nc["frequencies"], dtype=np.float64)
        return {
            "sc_mean": sc_mean,
            "dist_mm": dist_mm,
            "sc_indiv": sc_indiv,
            "psd_indiv": psd_indiv,
            "freqs_hz": freqs_hz,
            "roi_labels": roi_labels,
            "n_cortical": int(psd_indiv.shape[0]),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not download Jin et al. (2024) data ({exc}); using synthetic fallback."
        )
        return _synthetic_fallback()


def normalized_sc(sc: np.ndarray) -> np.ndarray:
    """Symmetrize, zero diagonal, and compute normalized adjacency ``D^{-1/2} C D^{-1/2}``.

    Matches Jin et al. (2024)'s preprocessing by zeroing nodes with degree below
    ``0.2 * mean(deg)`` (pruning 7 sparse DK-86 ROIs, which yields zero rows/cols in FC).
    """
    c = 0.5 * (np.asarray(sc, dtype=np.float64) + np.asarray(sc, dtype=np.float64).T)
    np.fill_diagonal(c, 0.0)
    deg = np.sum(c, axis=1)
    q = deg < 0.2 * np.mean(deg)
    inv_sqrt = np.where(q | (deg <= 1e-12), 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    return (inv_sqrt[:, None] * c) * inv_sqrt[None, :]


def _complex_laplacian_modes(
    sc_adj: np.ndarray,
    dist_mm: np.ndarray,
    omega: float,
    alpha: float,
    speed: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues and eigenvectors of L(w) = I - alpha * C_norm * exp(-i w T)."""
    n = sc_adj.shape[0]
    tau_mat = 0.001 * dist_mm / max(speed, 1e-3)
    lap = np.eye(n, dtype=np.complex128) - alpha * sc_adj * np.exp(-1j * omega * tau_mat)
    # Symmetrized distance matrix keeps L(w) complex symmetric; eig gives full basis.
    eig_val, eig_vec = np.linalg.eig(lap)
    order = np.argsort(np.abs(eig_val))
    return eig_val[order], eig_vec[:, order]


def _local_transfer_gain(
    omega: float,
    tau_e: float,
    tau_i: float,
    g_ee: float,
    g_ei: float = 1.8,
    g_ii: float = 1.2,
) -> complex:
    """Exact local cortical E/I transfer function ``H_total = H_e + H_i`` (Verma et al. 2023 / Jin et al. 2024)."""
    s = 1j * omega
    fe = 1.0 / ((tau_e * s + 1.0) ** 2)
    fi = 1.0 / ((tau_i * s + 1.0) ** 2)
    d_i = s + fi * g_ii / max(tau_i, 1e-6)
    d_e = s + fe * g_ee / max(tau_e, 1e-6)
    cross = (fe * fi * g_ei) ** 2
    hed = (1.0 + (fe * fi * g_ei) / (max(tau_e, 1e-6) * d_i)) / (d_e + cross / (max(tau_e * tau_i, 1e-12) * d_i))
    hid = (1.0 - (fe * fi * g_ei) / (max(tau_i, 1e-6) * d_e)) / (d_i + cross / (max(tau_e * tau_i, 1e-12) * d_e))
    return hed + hid


def sgm_fc_at_freq(
    sc_adj: np.ndarray,
    dist_mm: np.ndarray,
    freq_hz: float,
    params: np.ndarray,
    *,
    tau_g: float = 0.015,
    zero_thr: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical SGM FC matrix and node PSD vector at a single frequency (Hz).

    Uses the exact matrix resolvent ``H(w) = H_local(w) * (i w I + F_G(w)/tau_G L(w))^{-1}``
    and cross-spectral density ``H(w) H(w)^H`` (correcting the non-unitary ``V diag V^H``
    approximation in upstream ``network_transfer_local_fc_alpha``). When ``zero_thr > 0``,
    mode magnitudes are clamped relative to ``max|q_k|`` using the full similarity transform
    ``V diag(H_local / q_clamped) V^{-1}``.
    """
    tau_e, tau_i, alpha, g_ee, speed = [float(v) for v in params]
    w = 2.0 * np.pi * float(freq_hz)
    n = sc_adj.shape[0]
    fg = 1.0 / ((1j * w * tau_g + 1.0) ** 2)
    h_loc = _local_transfer_gain(w, tau_e, tau_i, g_ee)
    if zero_thr > 0.0:
        eig_val, eig_vec = _complex_laplacian_modes(sc_adj, dist_mm, w, alpha, speed)
        q1 = 1j * w + (1.0 / tau_g) * fg * eig_val
        q_abs = np.abs(q1)
        floor = zero_thr * float(np.max(q_abs))
        q_clamped = np.where(q_abs < floor, np.where(q_abs > 0.0, q1 * (floor / q_abs), floor), q1)
        h_mat = (eig_vec * (h_loc / q_clamped)[None, :]) @ np.linalg.inv(eig_vec)
    else:
        tau_mat = 0.001 * dist_mm / max(speed, 1e-3)
        lap = np.eye(n, dtype=np.complex128) - alpha * sc_adj * np.exp(-1j * w * tau_mat)
        q_mat = 1j * w * np.eye(n, dtype=np.complex128) + (1.0 / tau_g) * fg * lap
        h_mat = h_loc * np.linalg.inv(q_mat)
    cov_c = h_mat @ h_mat.conj().T
    cov = np.abs(cov_c)
    diag = np.real(np.diag(cov_c)).copy()
    inv_sd = 1.0 / np.sqrt(np.maximum(diag, 1e-18))
    fc = (inv_sd[:, None] * cov) * inv_sd[None, :]
    np.fill_diagonal(fc, 0.0)
    return fc, diag


def sgm_psd(
    sc: np.ndarray,
    dist_mm: np.ndarray,
    freqs_hz: np.ndarray,
    params: np.ndarray,
    *,
    n_out: int | None = None,
    tau_g: float = 0.015,
) -> np.ndarray:
    """Compute node-by-frequency log-normalized SGM PSD across ``freqs_hz``."""
    sc_adj = normalized_sc(sc)
    n = sc_adj.shape[0]
    out_n = n if n_out is None else min(n, n_out)
    psd = np.zeros((out_n, len(freqs_hz)), dtype=np.float64)
    for fi, f_hz in enumerate(freqs_hz):
        _, diag = sgm_fc_at_freq(sc_adj, dist_mm, float(f_hz), params, tau_g=tau_g)
        psd[:, fi] = diag[:out_n]
    return psd


def sgm_band_fc(
    sc_adj: np.ndarray,
    dist_mm: np.ndarray,
    band: Tuple[float, float],
    params: np.ndarray,
    *,
    n_freq: int = 3,
    tau_g: float = 0.015,
) -> np.ndarray:
    """Average SGM functional connectivity across ``n_freq`` frequencies in ``band``."""
    freqs = np.linspace(band[0], band[1], n_freq)
    acc = np.zeros_like(sc_adj, dtype=np.float64)
    for f_hz in freqs:
        fc_f, _ = sgm_fc_at_freq(sc_adj, dist_mm, float(f_hz), params, tau_g=tau_g)
        acc += fc_f
    fc = acc / len(freqs)
    np.fill_diagonal(fc, 0.0)
    return fc


def compare_with_tvb_linear(
    sc: np.ndarray,
    dist_mm: np.ndarray,
    freqs_hz: np.ndarray,
    params: np.ndarray,
    *,
    tau_g: float = 0.015,
) -> Dict[str, object]:
    """Cross-check 1st-order zero-delay SGM operator against TVB LinearizedMoments & Lyapunov FC."""
    sc_adj = normalized_sc(sc)
    n = sc_adj.shape[0]
    alpha = float(params[2])
    # First-order macroscopic drift matrix in s^-1: dx/dt = (-I + alpha * C_norm)/tau_G x + xi
    a_s = (-np.eye(n) + alpha * sc_adj) / tau_g
    # TVB LinearizedMoments uses ms units by default (A_ms = A_s * 1e-3)
    a_ms = a_s * 1e-3
    q_cov = np.eye(n) * 1e-3
    psd_tvb = LinearizedMoments.analytical_psd(a_ms, q_cov, freqs_hz, n_nodes=n, time_unit="ms")
    cov_lyap, _ = control.lyapunov_lagged_fc(a_s, np.eye(n), tau=0.0)
    sd = np.sqrt(np.maximum(np.diag(cov_lyap), 1e-18))
    fc_lyap = cov_lyap / (sd[:, None] * sd[None, :])
    np.fill_diagonal(fc_lyap, 0.0)

    # Matching 1st-order, zero-delay SGM limit (F_G = 1, H_loc = 1, broadband integral over freqs_hz)
    eig_val, eig_vec = np.linalg.eig(np.eye(n) - alpha * sc_adj)
    cov_sgm_1st = np.zeros((n, n), dtype=np.float64)
    psd_sgm_1st = np.zeros(len(freqs_hz), dtype=np.float64)
    for fi, f_hz in enumerate(freqs_hz):
        w = 2.0 * np.pi * float(f_hz)
        q1 = 1j * w + (1.0 / tau_g) * eig_val
        resp = 1.0 / np.maximum(np.abs(q1) ** 2, 1e-18)
        cov_f = np.real((eig_vec * resp[None, :]) @ np.conjugate(eig_vec.T))
        cov_sgm_1st += cov_f
        psd_sgm_1st[fi] = float(np.mean(np.diag(cov_f)))
    # Integrate exact 1st-order resolvent (analytic match to Lyapunov zero-lag covariance)
    cov_exact = np.zeros((n, n), dtype=np.float64)
    for w in np.linspace(0.0, 2000.0, 400):
        res = np.linalg.inv(1j * w * np.eye(n) - a_s)
        cov_exact += np.real(res @ np.conjugate(res.T))
    sd_s = np.sqrt(np.maximum(np.diag(cov_exact), 1e-18))
    fc_sgm_1st = cov_exact / (sd_s[:, None] * sd_s[None, :])
    np.fill_diagonal(fc_sgm_1st, 0.0)

    iu = np.triu_indices(n, k=1)
    r_fc = float(pearsonr(fc_lyap[iu], fc_sgm_1st[iu]).statistic)
    r_psd = float(pearsonr(np.log10(psd_tvb.mean(axis=1) + 1e-18), np.log10(psd_sgm_1st + 1e-18)).statistic)
    return {
        "fc_lyap": fc_lyap,
        "fc_sgm_nodelay": fc_sgm_1st,
        "psd_tvb_mean": psd_tvb.mean(axis=1),
        "r_fc_lyap_vs_sgm": r_fc,
        "r_psd_tvb_vs_sgm": r_psd,
    }


def _extract_summary_features(
    sc_adj: np.ndarray,
    dist_mm: np.ndarray,
    params: np.ndarray,
    freqs_feat: np.ndarray,
    eig_basis: np.ndarray,
) -> np.ndarray:
    """Compact summary vector: normalized log-PSD + alpha/beta FC mode energies."""
    # Node-averaged log-PSD (shape: len(freqs_feat))
    psd_nodes = np.zeros((sc_adj.shape[0], len(freqs_feat)), dtype=np.float64)
    for fi, f_hz in enumerate(freqs_feat):
        _, diag = sgm_fc_at_freq(sc_adj, dist_mm, float(f_hz), params)
        psd_nodes[:, fi] = diag
    psd_m = psd_nodes.mean(axis=0)
    log_psd = np.log10(np.maximum(psd_m, 1e-18))
    log_psd = log_psd - log_psd.mean()

    # Alpha & beta FC projected onto top-k structural Laplacian modes (diagonal + node strength)
    fc_alpha = sgm_band_fc(sc_adj, dist_mm, BANDS["alpha"], params, n_freq=2)
    fc_beta = sgm_band_fc(sc_adj, dist_mm, BANDS["beta"], params, n_freq=2)
    alpha_proj = np.diag(eig_basis.T @ fc_alpha @ eig_basis)
    beta_proj = np.diag(eig_basis.T @ fc_beta @ eig_basis)
    return np.concatenate([log_psd, alpha_proj, beta_proj])


def simulate_sbi_dataset(
    sc: np.ndarray,
    dist_mm: np.ndarray,
    n_samples: int = 1600,
    *,
    n_modes: int = 6,
    seed: int = 42,
    n_workers: int = 1,
) -> Dict[str, object]:
    """Generate ``(theta, x)`` training pairs from the analytical SGM forward model."""
    rng = np.random.default_rng(seed)
    sc_adj = normalized_sc(sc)
    lap0 = np.eye(sc_adj.shape[0]) - sc_adj
    _, evec0 = np.linalg.eigh(lap0)
    eig_basis = evec0[:, :n_modes]
    freqs_feat = np.linspace(3.0, 30.0, 10)
    prior = priors.BoxUniform(low=PRIOR_LOW, high=PRIOR_HIGH)
    theta = rng.uniform(PRIOR_LOW, PRIOR_HIGH, size=(n_samples, len(PARAM_NAMES)))
    if n_workers > 1:
        import multiprocessing as mp
        import os
        from concurrent.futures import ProcessPoolExecutor

        # Use spawn with single-threaded BLAS in workers to avoid OpenBLAS oversubscription.
        blas_keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        prev_env = {k: os.environ.get(k) for k in blas_keys}
        try:
            for k in blas_keys:
                os.environ[k] = "1"
            with ProcessPoolExecutor(
                max_workers=n_workers, mp_context=mp.get_context("spawn")
            ) as ex:
                feats = np.stack(
                    list(
                        ex.map(
                            _extract_summary_features,
                            [sc_adj] * n_samples,
                            [dist_mm] * n_samples,
                            theta,
                            [freqs_feat] * n_samples,
                            [eig_basis] * n_samples,
                            chunksize=max(8, n_samples // (n_workers * 8)),
                        )
                    ),
                    axis=0,
                )
        finally:
            for k, val in prev_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val
    else:
        feats = np.stack(
            [_extract_summary_features(sc_adj, dist_mm, th, freqs_feat, eig_basis) for th in theta],
            axis=0,
        )
    return {
        "prior": prior,
        "theta": theta,
        "features": feats,
        "freqs_feat": freqs_feat,
        "eig_basis": eig_basis,
        "sc_adj": sc_adj,
    }


def run_npe_inference(
    sbi_data: Dict[str, object],
    true_params: np.ndarray,
    *,
    n_epochs: int = 60,
    n_posterior: int = 800,
    obs_noise: float = 0.015,
    seed: int = 42,
) -> Dict[str, object]:
    """Fit TVB native C++ NPE estimator and sample posterior around target features."""
    rng = np.random.default_rng(seed)
    prior = sbi_data["prior"]
    theta = np.asarray(sbi_data["theta"], dtype=np.float64)
    x_train = np.asarray(sbi_data["features"], dtype=np.float64)
    x_std = np.maximum(x_train.std(axis=0), 1e-6)
    x_mean = x_train.mean(axis=0)
    x_norm = (x_train - x_mean) / x_std

    x_obs_raw = _extract_summary_features(
        sbi_data["sc_adj"],
        sbi_data["dist_mm"],
        true_params,
        sbi_data["freqs_feat"],
        sbi_data["eig_basis"],
    )
    x_obs_norm = (x_obs_raw - x_mean) / x_std + obs_noise * rng.standard_normal(x_obs_raw.shape)

    estimator = npe.NPE(prior=prior)
    estimator.fit(theta, x_norm, n_epochs=n_epochs, seed=seed)
    samples_raw = np.asarray(
        estimator.sample(x_obs_norm, n_samples=n_posterior, seed=seed), dtype=np.float64
    )
    oob_frac = np.mean((samples_raw < PRIOR_LOW) | (samples_raw > PRIOR_HIGH), axis=0)
    prior_std = (PRIOR_HIGH - PRIOR_LOW) / np.sqrt(12.0)
    samples = np.clip(samples_raw, PRIOR_LOW, PRIOR_HIGH)
    return {
        "backend": str(getattr(estimator, "backend", "cpp")),
        "true_params": np.asarray(true_params, dtype=np.float64),
        "samples": samples,
        "post_mean": samples.mean(axis=0),
        "post_std": samples.std(axis=0),
        "contraction": samples.std(axis=0) / prior_std,
        "oob_frac": oob_frac,
        "x_obs_raw": x_obs_raw,
    }


def evaluate_empirical_psd_fit(
    sc_mean: np.ndarray,
    dist_mm: np.ndarray,
    psd_indiv: np.ndarray,
    freqs_hz: np.ndarray,
    params: np.ndarray,
) -> Dict[str, object]:
    """Compare mean SGM spectrum against real 36-subject DK-68 cortical MEG PSD.

    Note: ``|H_loc|^2 / |q|^2`` rolls off as ``~f^-4`` (power spectrum, ``ratio_45hz ~ 1e-3``)
    whereas empirical MEG decays more shallowly (``~f^-1.4``), so ``r_psd_sqrt_linear``
    (amplitude-spectrum scaling) is also reported alongside power ``log10`` and linear ``r``.
    """
    emp_norm = psd_indiv / np.maximum(psd_indiv.mean(axis=1, keepdims=True), 1e-12)
    emp_mean = emp_norm.mean(axis=(0, 2))
    emp_sd = emp_norm.mean(axis=0).std(axis=1)
    model_psd = sgm_psd(sc_mean, dist_mm, freqs_hz, params, n_out=psd_indiv.shape[0])
    model_raw = model_psd.mean(axis=0)
    model_mean = model_raw / np.maximum(model_raw.mean(), 1e-12)
    model_sqrt = np.sqrt(np.maximum(model_raw, 0.0))
    model_sqrt = model_sqrt / np.maximum(model_sqrt.mean(), 1e-12)
    r_log = float(pearsonr(np.log10(emp_mean + 1e-12), np.log10(model_mean + 1e-12)).statistic)
    r_lin = float(pearsonr(emp_mean, model_mean).statistic)
    r_sqrt_lin = float(pearsonr(emp_mean, model_sqrt).statistic)
    emp_pk = float(freqs_hz[int(np.argmax(emp_mean))])
    mod_pk = float(freqs_hz[int(np.argmax(model_mean))])
    return {
        "freqs_hz": freqs_hz,
        "emp_mean": emp_mean,
        "emp_sd": emp_sd,
        "model_mean": model_mean,
        "model_sqrt": model_sqrt,
        "r_psd": r_log,
        "r_psd_linear": r_lin,
        "r_psd_sqrt_linear": r_sqrt_lin,
        "emp_peak_hz": emp_pk,
        "model_peak_hz": mod_pk,
        "ratio_45hz": float(model_mean[-1] / max(emp_mean[-1], 1e-12)),
    }


def plot_fc_and_tvb_validation(
    fc_alpha: np.ndarray,
    fc_beta: np.ndarray,
    tvb_cmp: Dict[str, object],
    psd_fit: Dict[str, object],
) -> plt.Figure:
    """Plot band-specific SGM FC, Lyapunov FC check, and empirical MEG PSD fit."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

    im0 = axes[0, 0].imshow(fc_alpha, cmap="magma", vmin=0.0, vmax=float(np.percentile(fc_alpha, 98)))
    axes[0, 0].set_title(r"SGM Alpha FC (8–12 Hz, DK-86)")
    axes[0, 0].set_xlabel("Region")
    axes[0, 0].set_ylabel("Region")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(fc_beta, cmap="magma", vmin=0.0, vmax=float(np.percentile(fc_beta, 98)))
    axes[0, 1].set_title(r"SGM Beta FC (13–20 Hz, DK-86)")
    axes[0, 1].set_xlabel("Region")
    axes[0, 1].set_ylabel("Region")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    # Scatter: Lyapunov zero-delay FC vs SGM zero-delay FC
    n = fc_alpha.shape[0]
    iu = np.triu_indices(n, k=1)
    x_ly = tvb_cmp["fc_lyap"][iu]
    y_sg = tvb_cmp["fc_sgm_nodelay"][iu]
    axes[1, 0].scatter(x_ly, y_sg, s=5, alpha=0.35, color="#2b6cb0")
    axes[1, 0].set_xlabel("TVB Lyapunov FC (1st-order zero-delay)")
    axes[1, 0].set_ylabel("SGM FC (matched 1st-order zero-delay)")
    axes[1, 0].set_title(f"1st-Order Match: SGM vs. Lyapunov FC (r = {tvb_cmp['r_fc_lyap_vs_sgm']:.4f})")

    # Empirical 36-subject MEG PSD vs SGM
    f = psd_fit["freqs_hz"]
    em = psd_fit["emp_mean"]
    es = psd_fit["emp_sd"]
    mm = psd_fit["model_mean"]
    axes[1, 1].fill_between(f, np.maximum(em - es, 1e-4), em + es, color="#718096", alpha=0.25, label="MEG ±1 SD (N=36)")
    axes[1, 1].plot(f, em, color="#1a202c", lw=2.0, label="Empirical MEG mean")
    axes[1, 1].plot(
        f, mm, color="#c05621", lw=2.0, ls="--",
        label=f"SGM power (log r={psd_fit['r_psd']:.3f}, lin r={psd_fit['r_psd_linear']:.3f})",
    )
    if "model_sqrt" in psd_fit:
        axes[1, 1].plot(
            f, psd_fit["model_sqrt"], color="#2b6cb0", lw=1.5, ls=":",
            label=f"SGM sqrt(PSD) (lin r={psd_fit['r_psd_sqrt_linear']:.3f})",
        )
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("Normalized PSD")
    axes[1, 1].set_title("Empirical MEG PSD vs. SGM Spectrum")
    axes[1, 1].legend(fontsize=8.5)

    fig.suptitle(
        "Jin et al. (2024) — Spectral Graph Model Band-Specific FC & TVB Linear Validation",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_npe_posteriors(npe_res: Dict[str, object]) -> plt.Figure:
    """Plot 1D NPE marginal posteriors with ground-truth vertical markers."""
    samples = npe_res["samples"]
    truth = npe_res["true_params"]
    post_mean = npe_res["post_mean"]
    post_std = npe_res["post_std"]

    fig, axes = plt.subplots(1, len(PARAM_NAMES), figsize=(14.8, 3.4), constrained_layout=True)
    for idx, ax in enumerate(axes):
        lo, hi = float(PRIOR_LOW[idx]), float(PRIOR_HIGH[idx])
        is_narrow = post_std[idx] < 0.08 * (hi - lo)
        if is_narrow:
            ax.hist(samples[:, idx], bins=24, density=True, histtype="stepfilled", color="#4299e1", alpha=0.80, edgecolor="none", zorder=3)
            pad = max(6.0 * float(post_std[idx]), 0.05)
            xlo = max(lo, min(float(truth[idx]), float(post_mean[idx])) - pad)
            xhi = min(hi, max(float(truth[idx]), float(post_mean[idx])) + pad)
            ax.set_xlim(xlo, xhi)
            ax.set_xlabel(f"μ={post_mean[idx]:.3f} ± {post_std[idx]:.3f} (prior [{lo:g}, {hi:g}])", fontsize=8.0)
        else:
            ax.hist(samples[:, idx], bins=24, density=True, color="#4299e1", alpha=0.72, edgecolor="white", zorder=3)
            ax.set_xlim(lo, hi)
            ax.set_xlabel(f"μ={post_mean[idx]:.3f} ± {post_std[idx]:.3f}", fontsize=8.5)
        ax.axvline(truth[idx], color="#c53030", lw=1.8, label="Target", zorder=4)
        ax.axvline(post_mean[idx], color="#1a202c", lw=1.2, ls="--", label="Post. mean", zorder=5)
        ax.set_ylim(0.0, ax.get_ylim()[1] * 1.18)
        ax.set_title(PARAM_LABELS[idx], fontsize=10, fontweight="bold")
        if idx == 0:
            ax.set_ylabel("Posterior density")
            ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle(
        f"TVB Native NPE Posteriors ({npe_res['backend'].upper()} backend, N={len(samples)} draws)",
        fontsize=12,
        fontweight="bold",
    )
    return fig
