# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Dunstan et al. (2023) NMM parameter mapping & degeneracy demo.

Citation: Dunstan, D. M., Richardson, M. P., Abela, E., Akman, O. E., &
Goodfellow, M. (2023). Global nonlinear approach for mapping parameters of
neural mass models. PLOS Computational Biology, 19(3), e1010985.
DOI: 10.1371/journal.pcbi.1010985 (CC-BY 4.0).
Data: https://github.com/domdunstan/NerualMassModellingToolbox (MIT).
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import kurtosis, pearsonr
from tvb.inference import npe, priors
from tvb.simulator.fit import LinearizedMoments
from tvb.simulator.models.jansen_rit import JansenRit

from . import data_utils

DUNSTAN_RAW_BASE = (
    "https://raw.githubusercontent.com/domdunstan/NerualMassModellingToolbox/main"
)
DUNSTAN_FILES = ("Control_EEG_data.mat", "FE_EEG_data.mat")
FS_EEG_HZ = 256.0

# Prior box over Jansen-Rit biophysical parameters (A mV, B mV, a ms^-1, b ms^-1)
PARAM_NAMES = ("A", "B", "a", "b")
PARAM_LABELS = ("A (mV)", "B (mV)", r"$a$ (ms$^{-1}$)", r"$b$ (ms$^{-1}$)")
PRIOR_LOW = np.array([2.2, 14.0, 0.06, 0.025], dtype=np.float64)
PRIOR_HIGH = np.array([5.0, 32.0, 0.14, 0.075], dtype=np.float64)


def _synthetic_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    t = np.arange(5120, dtype=np.float64) / FS_EEG_HZ
    ctrl = np.array(
        [
            8.0 * np.sin(2.0 * np.pi * (10.0 + 0.25 * rng.standard_normal()) * t + rng.uniform(0, 6.28))
            + 3.0 * rng.standard_normal(len(t))
            for _ in range(20)
        ]
    )
    fe = np.array(
        [
            8.5 * np.sin(2.0 * np.pi * (8.5 + 0.3 * rng.standard_normal()) * t + rng.uniform(0, 6.28))
            + 2.5 * np.sin(2.0 * np.pi * 17.0 * t)
            + 3.0 * rng.standard_normal(len(t))
            for _ in range(20)
        ]
    )
    return {
        "control_eeg": ctrl,
        "fe_eeg": fe,
        "fs_hz": FS_EEG_HZ,
        "is_synthetic": True,
    }


def load_dunstan2023_data(synthetic: bool = False) -> Dict[str, object]:
    """Load Control and Focal Epilepsy resting-state EEG epochs (20 x 5120 @ 256 Hz)."""
    if synthetic:
        warnings.warn("Using synthetic EEG fallback for dunstan2023.")
        return _synthetic_fallback()
    try:
        ddir = data_utils.cache_dir("dunstan2023")
        for fname in DUNSTAN_FILES:
            data_utils.ensure_file(f"{DUNSTAN_RAW_BASE}/{fname}", ddir / fname, timeout=90)
        ctrl = np.asarray(loadmat(ddir / "Control_EEG_data.mat")["Control_EEG_data"], dtype=np.float64)
        fe = np.asarray(loadmat(ddir / "FE_EEG_data.mat")["FE_EEG_data"], dtype=np.float64)
        return {
            "control_eeg": ctrl,
            "fe_eeg": fe,
            "fs_hz": FS_EEG_HZ,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(f"Could not download Dunstan (2023) EEG ({exc}); using synthetic fallback.")
        return _synthetic_fallback()


def compute_eeg_features(
    signals: np.ndarray,
    fs_hz: float,
    *,
    f_lo: float = 2.0,
    f_hi: float = 30.0,
    nperseg: int = 512,
) -> Dict[str, object]:
    """Compute Welch PSD, peak frequency, spectral entropy, amplitude SD, and kurtosis."""
    arr = np.atleast_2d(np.asarray(signals, dtype=np.float64))
    arr = arr - arr.mean(axis=1, keepdims=True)
    freqs, psd = welch(arr, fs=fs_hz, nperseg=min(nperseg, arr.shape[1]), axis=1)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    f_band = freqs[mask]
    p_band = np.maximum(psd[:, mask], 1e-18)
    p_mean = p_band.mean(axis=0)
    p_norm = p_mean / np.maximum(p_mean.sum(), 1e-18)
    peak_hz = float(f_band[int(np.argmax(p_norm))])
    spec_ent = float(-np.sum(p_norm * np.log(p_norm + 1e-18)) / np.log(len(p_norm)))
    amp_sd = float(np.mean(arr.std(axis=1)))
    kurt = float(np.mean(kurtosis(arr, axis=1, fisher=True)))
    # Interpolate onto a shared frequency grid so 256 Hz empirical & 250 Hz simulated bins match identically
    common_freqs = np.linspace(f_lo, f_hi, 57)
    p_common = np.interp(common_freqs, f_band, p_mean)
    edges = np.linspace(f_lo, f_hi, 11)
    bins = np.array(
        [np.mean(np.log10(p_common[(common_freqs >= edges[i]) & (common_freqs < edges[i + 1])] + 1e-18)) for i in range(10)],
        dtype=np.float64,
    )
    bins = bins - bins.mean()
    vec = np.concatenate([bins, [peak_hz, spec_ent, kurt]])
    p_sem = np.maximum(psd[:, mask], 1e-18)
    p_sem = p_sem / np.maximum(p_sem.sum(axis=1, keepdims=True), 1e-18)
    return {
        "freqs": f_band,
        "psd_norm": p_norm,
        "psd_sem": p_sem.std(axis=0) / np.sqrt(max(p_sem.shape[0], 1)),
        "psd_raw": p_mean,
        "peak_hz": peak_hz,
        "spec_entropy": spec_ent,
        "amp_sd": amp_sd,
        "kurtosis": kurt,
        "feature_vec": vec,
    }


def extract_batch_features(
    eeg_traces: np.ndarray,
    fs_hz: float,
    *,
    target_freqs: np.ndarray,
    target_psd_norm: np.ndarray,
    target_peak: float,
    target_entropy: float,
    target_kurt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute feature matrix and 3 multi-objective losses for every swept JR trace."""
    n_runs = eeg_traces.shape[0]
    feats = np.zeros((n_runs, 13), dtype=np.float64)
    obj_mat = np.zeros((n_runs, 3), dtype=np.float64)
    peaks = np.zeros(n_runs, dtype=np.float64)
    for i in range(n_runs):
        sig = eeg_traces[i]
        if not np.all(np.isfinite(sig)) or sig.std() < 1e-8:
            obj_mat[i] = np.array([2.0, 20.0, 10.0])
            continue
        f_d = compute_eeg_features(sig, fs_hz, nperseg=512)
        feats[i] = f_d["feature_vec"]
        peaks[i] = float(f_d["peak_hz"])
        sim_interp = np.interp(target_freqs, f_d["freqs"], f_d["psd_norm"])
        r_val = float(pearsonr(sim_interp, target_psd_norm).statistic) if sim_interp.std() > 1e-12 else 0.0
        obj_psd = float(1.0 - np.clip(r_val, -1.0, 1.0))
        obj_peak = float(abs(f_d["peak_hz"] - target_peak))
        obj_shape = float(abs(f_d["spec_entropy"] - target_entropy) + 0.1 * abs(f_d["kurtosis"] - target_kurt))
        obj_mat[i] = [obj_psd, obj_peak, obj_shape]
    return feats, obj_mat, peaks


def pareto_front_mask(obj_mat: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated rows (minimization of all columns)."""
    n = obj_mat.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        dom = np.all(obj_mat <= obj_mat[i], axis=1) & np.any(obj_mat < obj_mat[i], axis=1)
        if np.any(dom):
            keep[i] = False
    return keep


def _solve_jr_fixed_point(jr_base: JansenRit, ov: Dict[str, float], w_zero: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Find a finite Jansen-Rit fixed point using multi-seed fallback."""
    for y1, y2 in ((18.0, 12.0), (10.0, 8.0), (25.0, 15.0), (5.0, 5.0), (2.0, 1.0)):
        x_init = np.array([[[0.0]], [[y1]], [[y2]], [[0.0]], [[0.0]], [[0.0]]], dtype=np.float64)
        x_star, ok = LinearizedMoments.find_fixed_point(
            jr_base, x_init, weights=w_zero, param_overrides=ov, tol=1e-6, max_iter=200
        )
        if ok and np.all(np.isfinite(x_star)):
            return x_star, True
    return np.zeros((6, 1, 1), dtype=np.float64), False


def classify_jr_stability(theta_batch: np.ndarray) -> np.ndarray:
    """Evaluate max Re(lambda) (s^-1) of each JR parameter vector via TVB LinearizedMoments."""
    jr_base = JansenRit(v0=np.array([6.0]))
    jr_base.configure()
    w_zero = np.zeros((1, 1), dtype=np.float64)
    max_re = np.zeros(len(theta_batch), dtype=np.float64)
    for i, th in enumerate(theta_batch):
        ov = {"A": float(th[0]), "B": float(th[1]), "a": float(th[2]), "b": float(th[3])}
        x_star, ok = _solve_jr_fixed_point(jr_base, ov, w_zero)
        if not ok:
            max_re[i] = np.nan
            continue
        j_local, j_cpl = LinearizedMoments.network_jacobian(
            jr_base, x_star, weights=w_zero, param_overrides=ov
        )
        max_re[i] = float(np.max(np.linalg.eigvals(j_local + j_cpl).real) * 1e3)
    return max_re


def strongest_corr_pair(corr_mat: np.ndarray) -> Tuple[int, int]:
    """Return indices (i, j) with largest |corr| off the diagonal."""
    n = corr_mat.shape[0]
    best = (0, 2)
    best_abs = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            val = abs(float(corr_mat[i, j]))
            if np.isfinite(val) and val > best_abs:
                best_abs = val
                best = (i, j)
    return best


def fit_npe_for_conditions(
    theta_train: np.ndarray,
    feats_train: np.ndarray,
    obs_ctrl: np.ndarray,
    obs_fe: np.ndarray,
    *,
    estimator: str = "NSF",
    n_epochs: int = 35,
    validation_fraction: float = 0.15,
    weight_decay: float = 1e-2,
    patience: int = 6,
    n_posterior: int = 800,
    seed: int = 42,
) -> Dict[str, object]:
    """Train TVB native NPE (default bounded NSF) once and draw posteriors for Control and FE EEG."""
    valid = np.all(np.isfinite(feats_train), axis=1) & (np.linalg.norm(feats_train, axis=1) > 1e-6)
    th_v = theta_train[valid]
    x_v = feats_train[valid]
    x_mu = x_v.mean(axis=0)
    x_sd = np.maximum(x_v.std(axis=0), 1e-6)
    x_norm = (x_v - x_mu) / x_sd
    obs_c_n = (obs_ctrl - x_mu) / x_sd
    obs_f_n = (obs_fe - x_mu) / x_sd

    prior_std = (PRIOR_HIGH - PRIOR_LOW) / np.sqrt(12.0)
    prior = priors.BoxUniform(low=PRIOR_LOW, high=PRIOR_HIGH)
    est = npe.NPE(estimator=estimator, prior=prior)
    est.fit(
        th_v,
        x_norm,
        n_epochs=n_epochs,
        validation_fraction=validation_fraction,
        weight_decay=weight_decay,
        patience=patience,
        seed=seed,
    )
    samp_ctrl = np.asarray(est.sample(obs_c_n, n_samples=n_posterior, seed=seed), dtype=np.float64)
    samp_fe = np.asarray(est.sample(obs_f_n, n_samples=n_posterior, seed=seed + 1), dtype=np.float64)
    oob_ctrl = np.mean((samp_ctrl < PRIOR_LOW) | (samp_ctrl > PRIOR_HIGH), axis=0)
    oob_fe = np.mean((samp_fe < PRIOR_LOW) | (samp_fe > PRIOR_HIGH), axis=0)
    assert np.all(oob_ctrl == 0.0) and np.all(oob_fe == 0.0), (
        f"BoxUniform NPE samples violated prior bounds: oob_ctrl={oob_ctrl}, oob_fe={oob_fe}"
    )
    return {
        "backend": str(getattr(est, "backend", "cpp")),
        "estimator": str(estimator),
        "n_valid": int(valid.sum()),
        "samp_ctrl": samp_ctrl,
        "samp_fe": samp_fe,
        "contraction_ctrl": samp_ctrl.std(axis=0) / prior_std,
        "contraction_fe": samp_fe.std(axis=0) / prior_std,
        "oob_ctrl": oob_ctrl,
        "oob_fe": oob_fe,
        "corr_ctrl": np.corrcoef(samp_ctrl.T),
        "corr_fe": np.corrcoef(samp_fe.T),
    }


def plot_eeg_and_pareto(
    ctrl_feat: Dict[str, object],
    fe_feat: Dict[str, object],
    obj_ctrl: np.ndarray,
    pareto_mask: np.ndarray,
    so_idx: int,
    max_re_pareto: np.ndarray,
    best_sim_feat: Dict[str, object] | None = None,
) -> plt.Figure:
    """Plot Control vs FE PSDs (±SEM + best-fit JR), Pareto trade-off, and stability."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.2), constrained_layout=True)

    fc, pc = ctrl_feat["freqs"], ctrl_feat["psd_norm"]
    ff, pf = fe_feat["freqs"], fe_feat["psd_norm"]
    axes[0].plot(fc, pc, color="#2b6cb0", lw=2.0, label=f"Control (peak {ctrl_feat['peak_hz']:.1f} Hz)")
    if "psd_sem" in ctrl_feat:
        sc = ctrl_feat["psd_sem"]
        axes[0].fill_between(fc, np.maximum(pc - sc, 0.0), pc + sc, color="#2b6cb0", alpha=0.18)
    axes[0].plot(ff, pf, color="#c53030", lw=2.0, ls="--", label=f"Focal Epilepsy (peak {fe_feat['peak_hz']:.1f} Hz)")
    if "psd_sem" in fe_feat:
        sf = fe_feat["psd_sem"]
        axes[0].fill_between(ff, np.maximum(pf - sf, 0.0), pf + sf, color="#c53030", alpha=0.16)
    if best_sim_feat is not None:
        p_sim = np.interp(fc, best_sim_feat["freqs"], best_sim_feat["psd_norm"])
        axes[0].plot(fc, p_sim, color="#16a34a", lw=1.6, ls=":", label=f"JR SO best ({best_sim_feat['peak_hz']:.1f} Hz)")
    axes[0].set_title("Empirical EEG PSDs (±SEM, 20×20 s)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Normalized power")
    axes[0].legend(fontsize=8.5)

    axes[1].scatter(obj_ctrl[:, 0], obj_ctrl[:, 1], s=14, color="#a0aec0", alpha=0.45, label="Prior draws")
    pm_shape = obj_ctrl[pareto_mask, 2]
    sc_p = axes[1].scatter(
        obj_ctrl[pareto_mask, 0],
        obj_ctrl[pareto_mask, 1],
        s=32 + 18 * (pm_shape / max(float(np.max(pm_shape)) if pm_shape.size else 1.0, 1e-6)),
        c=pm_shape,
        cmap="viridis_r",
        edgecolor="k",
        lw=0.5,
        label="3D Pareto front",
    )
    plt.colorbar(sc_p, ax=axes[1], fraction=0.046, pad=0.03, label="Shape loss")
    axes[1].scatter(obj_ctrl[so_idx, 0], obj_ctrl[so_idx, 1], s=95, color="#c53030", marker="*", zorder=5, label="Single-obj. best")
    axes[1].set_title("3D Pareto front (color = shape loss)")
    axes[1].set_xlabel(r"PSD loss ($1 - r$)")
    axes[1].set_ylabel("Peak frequency error (Hz)")
    axes[1].legend(fontsize=8)

    finite_re = max_re_pareto[np.isfinite(max_re_pareto)]
    if finite_re.size > 0:
        axes[2].hist(finite_re, bins=16, color="#319795", alpha=0.8, edgecolor="white")
        axes[2].axvline(0.0, color="#c53030", ls="--", lw=1.6, label="Hopf boundary")
        axes[2].legend(fontsize=8.5)
    axes[2].set_title(f"Pareto Stability ({finite_re.size}/{len(max_re_pareto)} converged)")
    axes[2].set_xlabel(r"max Re($\lambda$) (s$^{-1}$)")
    axes[2].set_ylabel("Count")

    fig.suptitle(
        "Dunstan et al. (2023) — Empirical EEG, Pareto Trade-Off & Regime Stability",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_npe_degeneracy(npe_res: Dict[str, object]) -> plt.Figure:
    """Plot Control vs FE NPE marginal shifts and joint posterior degeneracy ridge (A vs a)."""
    sc = npe_res["samp_ctrl"]
    sf = npe_res["samp_fe"]
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.3), constrained_layout=True)

    for i in range(4):
        axes[i].hist(sc[:, i], bins=22, density=True, alpha=0.55, color="#2b6cb0", label="Control")
        axes[i].hist(sf[:, i], bins=22, density=True, alpha=0.55, color="#c53030", label="FE")
        axes[i].set_xlim(PRIOR_LOW[i], PRIOR_HIGH[i])
        axes[i].set_title(PARAM_LABELS[i], fontweight="bold", fontsize=10)
        if i == 0:
            axes[i].set_ylabel("Posterior density")
            axes[i].legend(fontsize=8)

    # Joint scatter shows the strongest off-diagonal posterior correlation pair
    pi, pj = strongest_corr_pair(npe_res["corr_ctrl"])
    axes[4].scatter(sc[:, pi], sc[:, pj], s=8, alpha=0.35, color="#2b6cb0", label="Control")
    axes[4].scatter(sf[:, pi], sf[:, pj], s=8, alpha=0.35, color="#c53030", label="FE")
    r_best = float(npe_res["corr_ctrl"][pi, pj])
    axes[4].set_title(f"Pair ({PARAM_NAMES[pi]}, {PARAM_NAMES[pj]}) (r={r_best:+.2f})", fontweight="bold", fontsize=10)
    axes[4].set_xlabel(PARAM_LABELS[pi])
    axes[4].set_ylabel(PARAM_LABELS[pj])

    fig.suptitle(
        f"TVB Native NPE {npe_res.get('estimator', 'NSF')} ({npe_res['backend'].upper()}) — Control vs. Focal Epilepsy Posterior Ridges",
        fontsize=12,
        fontweight="bold",
    )
    return fig
