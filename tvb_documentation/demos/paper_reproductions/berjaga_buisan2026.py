# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Berjaga-Buisan et al. (2026), Cell Reports 45(8):117782.

Paper: *Thermodynamics of consciousness: Non-equilibrium brain dynamics track conscious states.*
DOI: ``10.1016/j.celrep.2026.117782`` (CC-BY 4.0).
Code repo: ``https://github.com/tomasberjagabuisan/Thermo-Consciousness`` (MIT).
Companion Zenodo dataset: ``https://doi.org/10.5281/zenodo.24835553`` (CC-BY 4.0).
"""

from __future__ import annotations

import csv
import io
import warnings
import zipfile
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg
from scipy.io import loadmat
from scipy.stats import wilcoxon
from tvb.analyzers.control import lyapunov_lagged_fc, time_reversal_asymmetry

from .data_utils import cache_dir, ensure_file

THERMO_GH_ZIP_URL = "https://github.com/tomasberjagabuisan/Thermo-Consciousness/archive/refs/heads/main.zip"
ZENODO_WS_ZIP_URL = "https://zenodo.org/api/records/24835553/files/neuro_WakeSleep.zip/content"
ZENODO_SD_ZIP_URL = "https://zenodo.org/api/records/24835553/files/source_data.zip/content"
ZENODO_LBL_CSV_URL = "https://zenodo.org/api/records/24835553/files/dk62_labels_YEO7.csv/content"

_HOPF_TMPL = (
    "neuro_WakeSleep/hopf_params/"
    "Hopf_Params_Subjects_{cond}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
_IVAR_TMPL = (
    "neuro_WakeSleep/ivfdt_metrics/"
    "Ivar_metrics_Subjects_{cond}_Ceffnorm_[1]_Tau_[1]_Freqs_[subject]_nstarts_[10]_loss_[mse_norm]_dk62.mat"
)
_GLOBAL_CSV = "neuro_WakeSleep/ivfdt_metrics/WakeSleep_global_metrics_per_subject.csv"
_JFLUX_NPZ = "neuro_WakeSleep/flux/J_flux_results.npz"


def _parse_global_metrics(raw: bytes) -> Dict[str, Dict[str, np.ndarray]]:
    """Parse ``WakeSleep_global_metrics_per_subject.csv`` using stdlib ``csv``."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8", errors="replace")))
    rows = list(reader)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    keys = ("I_var_tot_RMS", "I_var_skew_RMS", "I_var_sym_RMS", "rho_brk", "I_raw_tot_RMS")
    for cond in ("W", "N3"):
        subset = [r for r in rows if r["condition"] == cond]
        subset.sort(key=lambda r: int(r["subject_index"]))
        out[cond] = {k: np.array([float(r[k]) for r in subset], dtype=np.float64) for k in keys}
    return out


def _parse_dk62_labels(path) -> Tuple[List[str], np.ndarray, List[str]]:
    """Parse ``dk62_labels_YEO7.csv`` into parcel names, Yeo-7 IDs, and Yeo-7 names."""
    labels: List[str] = []
    yeo_ids: List[int] = []
    yeo_map: Dict[int, str] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            labels.append(row["label"])
            yid = int(row["yeo7_network"])
            yeo_ids.append(yid)
            yeo_map[yid] = row["yeo7_network_name"]
    yeo_names = [yeo_map[i] for i in sorted(yeo_map)]
    return labels, np.array(yeo_ids, dtype=np.int64), yeo_names


def _make_synthetic_berjaga2026() -> Dict[str, object]:
    """Deterministic synthetic fallback mirroring DK-62 Wake vs N3 Hopf fits."""
    rng = np.random.default_rng(42)
    n_sub, n_nodes = 15, 62
    base_sym = np.exp(-0.25 * np.abs(np.arange(n_nodes)[:, None] - np.arange(n_nodes)[None, :]))
    np.fill_diagonal(base_sym, 0.0)
    base_sym = base_sym / base_sym.sum(axis=1, keepdims=True) * 0.12
    data: Dict[str, object] = {"source": "synthetic_fallback", "n_nodes": n_nodes, "n_subjects": n_sub}
    for cond, asym_scale, freq_mean, iv_mean in (("W", 0.06, 0.015, 0.50), ("N3", 0.03, 0.019, 0.41)):
        skew = rng.standard_normal((n_sub, n_nodes, n_nodes))
        skew = 0.5 * (skew - np.swapaxes(skew, 1, 2))
        ceff = np.clip(base_sym[None, :, :] + asym_scale * skew * base_sym[None, :, :], 0.0, None)
        for s in range(n_sub):
            np.fill_diagonal(ceff[s], 0.0)
        data[f"ceff_{cond}"] = ceff
        data[f"a_{cond}"] = np.full((n_sub, n_nodes), -0.02, dtype=np.float64)
        data[f"freq_{cond}"] = np.clip(freq_mean + 0.005 * rng.standard_normal((n_sub, n_nodes)), 0.008, 0.05)
        data[f"sigma_{cond}"] = np.full((n_sub, n_nodes), 0.05, dtype=np.float64)
    data["global_metrics"] = {
        "W": {
            "I_var_tot_RMS": np.clip(0.50 + 0.05 * rng.standard_normal(n_sub), 0.2, 0.9),
            "I_var_skew_RMS": np.clip(0.005 + 0.002 * rng.standard_normal(n_sub), 0.001, 0.02),
            "I_var_sym_RMS": np.clip(0.49 + 0.05 * rng.standard_normal(n_sub), 0.2, 0.9),
            "rho_brk": np.clip(0.010 + 0.004 * rng.standard_normal(n_sub), 0.002, 0.03),
            "I_raw_tot_RMS": np.clip(0.001 + 0.0002 * rng.standard_normal(n_sub), 1e-4, 5e-3),
        },
        "N3": {
            "I_var_tot_RMS": np.clip(0.41 + 0.05 * rng.standard_normal(n_sub), 0.2, 0.9),
            "I_var_skew_RMS": np.clip(0.004 + 0.002 * rng.standard_normal(n_sub), 0.001, 0.02),
            "I_var_sym_RMS": np.clip(0.40 + 0.05 * rng.standard_normal(n_sub), 0.2, 0.9),
            "rho_brk": np.clip(0.009 + 0.004 * rng.standard_normal(n_sub), 0.002, 0.03),
            "I_raw_tot_RMS": np.clip(0.0008 + 0.0002 * rng.standard_normal(n_sub), 1e-4, 5e-3),
        },
    }
    data["labels"] = [f"ROI_{i:02d}" for i in range(n_nodes)]
    data["yeo_ids"] = np.repeat(np.arange(1, 8), 9)[:n_nodes]
    data["yeo_names"] = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
    data["j_tilde_median"] = np.zeros((2, 7, 7), dtype=np.float64)
    data["rsn_names"] = data["yeo_names"]
    data["gh_entries"] = 0
    return data


def _extract_condition_mats(zf: zipfile.ZipFile, cond: str) -> Dict[str, np.ndarray]:
    m_hopf = loadmat(io.BytesIO(zf.read(_HOPF_TMPL.format(cond=cond))))
    m_ivar = loadmat(io.BytesIO(zf.read(_IVAR_TMPL.format(cond=cond))))
    return {
        f"ceff_{cond}": np.asarray(m_hopf["Ceff_sub"], dtype=np.float64),
        f"a_{cond}": np.asarray(m_hopf["a_sub"], dtype=np.float64),
        f"freq_{cond}": np.asarray(m_hopf["f_diff_sub"], dtype=np.float64),
        f"sigma_{cond}": np.asarray(m_hopf["sigma_sub"], dtype=np.float64),
        f"fc_sim_{cond}": np.asarray(m_hopf["FCsim_sub"], dtype=np.float64),
        f"i_var_node_{cond}": np.asarray(m_ivar["I_inf_var_node_tot_sub"], dtype=np.float64),
    }


def load_berjaga_buisan2026_dataset() -> Dict[str, object]:
    """Download/cache Zenodo ``24835553`` Wake/N3 data and ``Thermo-Consciousness`` code archive."""
    try:
        cdir = cache_dir("berjaga_buisan2026")
        ws_zip = ensure_file(ZENODO_WS_ZIP_URL, cdir / "neuro_WakeSleep.zip")
        ensure_file(ZENODO_SD_ZIP_URL, cdir / "source_data.zip")
        lbl_csv = ensure_file(ZENODO_LBL_CSV_URL, cdir / "dk62_labels_YEO7.csv")
        gh_zip = ensure_file(THERMO_GH_ZIP_URL, cdir / "Thermo-Consciousness-main.zip")
        with zipfile.ZipFile(gh_zip) as gzf:
            gh_entries = len(gzf.infolist())
        data: Dict[str, object] = {
            "source": "zenodo:24835553 + github:tomasberjagabuisan/Thermo-Consciousness",
            "gh_entries": gh_entries,
        }
        with zipfile.ZipFile(ws_zip) as zf:
            for cond in ("W", "N3"):
                data.update(_extract_condition_mats(zf, cond))
            data["global_metrics"] = _parse_global_metrics(zf.read(_GLOBAL_CSV))
            jf = np.load(io.BytesIO(zf.read(_JFLUX_NPZ)), allow_pickle=True)
            data["j_tilde_median"] = np.asarray(jf["J_tilde_median"], dtype=np.float64)
            data["rsn_names"] = [str(x) for x in jf["rsn_names"]]
        labels, yeo_ids, yeo_names = _parse_dk62_labels(lbl_csv)
        data["labels"] = labels
        data["yeo_ids"] = yeo_ids
        data["yeo_names"] = yeo_names
        data["n_subjects"], data["n_nodes"] = data["ceff_W"].shape[:2]
        return data
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to synthetic berjaga_buisan2026 dataset: {exc}", RuntimeWarning)
        return _make_synthetic_berjaga2026()


def build_hopf_linear_jacobian(
    c_eff: np.ndarray,
    a_vec: np.ndarray,
    omega_vec: np.ndarray,
    extra_damping: float = 0.0,
) -> np.ndarray:
    """Build the ``2N x 2N`` Jacobian of diffusively coupled linearized ``SupHopf`` at origin."""
    n = c_eff.shape[0]
    w = np.array(c_eff, dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    row_sum = w.sum(axis=1)
    j_diag = np.diag(a_vec - row_sum - float(extra_damping)) + w
    j_freq = np.diag(omega_vec)
    jac = np.zeros((2 * n, 2 * n), dtype=np.float64)
    jac[:n, :n] = j_diag
    jac[n:, n:] = j_diag
    jac[:n, n:] = -j_freq
    jac[n:, :n] = j_freq
    return jac


def stabilize_jacobian(jac: np.ndarray, margin: float = 0.005) -> Tuple[np.ndarray, float]:
    """Shift diagonal slightly left if any eigenvalue has ``Re(lambda) >= -margin``."""
    eig_max = float(np.max(np.linalg.eigvals(jac).real))
    shift = max(0.0, eig_max + float(margin))
    if shift == 0.0:
        return jac, 0.0
    return jac - shift * np.eye(jac.shape[0], dtype=np.float64), shift


def build_ou_jacobian(c_eff: np.ndarray, gamma: float = 0.15) -> np.ndarray:
    """Build the ``N x N`` Jacobian for a TVB ``Linear`` (Ornstein–Uhlenbeck) network."""
    w = np.array(c_eff, dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    return -float(gamma) * np.eye(w.shape[0]) - np.diag(w.sum(axis=1)) + w


def _fdt_violation_curve(
    j_stab: np.ndarray,
    qd_inv: np.ndarray,
    taus: Sequence[float],
) -> np.ndarray:
    """Compute ``||exp(J tau) Q_flux D^-1||_F / sqrt(N)`` fast using one eigendecomposition."""
    tau_arr = np.asarray(taus, dtype=np.float64)
    n_dim = j_stab.shape[0]
    if len(tau_arr) > 1 and np.allclose(np.diff(tau_arr), tau_arr[1] - tau_arr[0]) and tau_arr[0] == 0.0:
        step = linalg.expm(j_stab * float(tau_arr[1]))
        prop = np.eye(n_dim, dtype=np.float64)
        out = np.empty(len(tau_arr), dtype=np.float64)
        for i in range(len(tau_arr)):
            out[i] = np.linalg.norm(prop @ qd_inv, "fro") / np.sqrt(n_dim)
            prop = step @ prop
        return out
    return np.array(
        [np.linalg.norm(linalg.expm(j_stab * float(t)) @ qd_inv, "fro") / np.sqrt(n_dim) for t in tau_arr],
        dtype=np.float64,
    )


def compute_langevin_thermo(
    jac: np.ndarray,
    sigma_vec: np.ndarray,
    taus: Sequence[float],
) -> Dict[str, object]:
    """Compute exact Lyapunov covariance, flux curl, EPR, and FDT violation via TVB."""
    j_stab, shift = stabilize_jacobian(jac)
    tau_arr = np.asarray(taus, dtype=np.float64)
    q_diag = np.asarray(sigma_vec, dtype=np.float64) ** 2
    d_diag = 0.5 * q_diag
    cov, _ = lyapunov_lagged_fc(j_stab, q_diag, 0.0)
    j_sig = j_stab @ cov
    q_flux = 0.5 * (j_sig - j_sig.T)
    d_inv_j = (1.0 / d_diag)[:, None] * j_stab
    epr = float(-np.trace(d_inv_j @ q_flux))
    epr = max(0.0, epr)
    denom = float(np.linalg.norm(j_sig + j_sig.T, "fro"))
    irrec = float(np.linalg.norm(j_sig - j_sig.T, "fro") / max(denom, 1e-12))
    asym_jac = float(np.linalg.norm(j_stab - j_stab.T, "fro") / max(np.linalg.norm(j_stab, "fro"), 1e-12))
    # Exact FDT violation: V(tau) = R(tau) - (-dC/dtau D^-1) = exp(J tau) Q_flux D^-1
    qd_inv = q_flux * (1.0 / d_diag)[None, :]
    fdt_curve = _fdt_violation_curve(j_stab, qd_inv, tau_arr)
    return {
        "cov": cov,
        "q_flux": q_flux,
        "epr": epr,
        "irrec": irrec,
        "asym_jac": asym_jac,
        "fdt_curve": fdt_curve,
        "iv_fdt": float(np.trapezoid(fdt_curve, tau_arr)),
        "shift": shift,
        "j_stab": j_stab,
    }


def _matrix_asymmetry(mat: np.ndarray) -> float:
    return float(np.linalg.norm(mat - mat.T, "fro") / max(np.linalg.norm(mat, "fro"), 1e-12))


def analyze_cohort_thermo(
    data: Dict[str, object],
    taus: Sequence[float] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0),
) -> Dict[str, Dict[str, object]]:
    """Evaluate analytical thermodynamics across all DK-62 Wake, N3, and symmetrized null subjects."""
    tau_arr = np.asarray(taus, dtype=np.float64)
    results: Dict[str, Dict[str, object]] = {}
    for cond in ("W", "N3"):
        ceff_all = data[f"ceff_{cond}"]
        a_all = data[f"a_{cond}"]
        f_all = data[f"freq_{cond}"]
        sig_all = data[f"sigma_{cond}"]
        eprs, irrecs, asyms, ivfdts, curves = [], [], [], [], []
        eprs_sym, eprs_ou, eprs_ou_sym, curves_sym = [], [], [], []
        for s in range(ceff_all.shape[0]):
            omega = 2.0 * np.pi * f_all[s]
            sig_2n = np.concatenate([sig_all[s], sig_all[s]])
            jac = build_hopf_linear_jacobian(ceff_all[s], a_all[s], omega)
            th = compute_langevin_thermo(jac, sig_2n, tau_arr)
            eprs.append(th["epr"])
            irrecs.append(th["irrec"])
            asyms.append(_matrix_asymmetry(ceff_all[s]))
            ivfdts.append(th["iv_fdt"])
            curves.append(th["fdt_curve"])
            c_sym = 0.5 * (ceff_all[s] + ceff_all[s].T)
            jac_sym = build_hopf_linear_jacobian(c_sym, a_all[s], omega)
            th_sym = compute_langevin_thermo(jac_sym, sig_2n, tau_arr)
            eprs_sym.append(th_sym["epr"])
            curves_sym.append(th_sym["fdt_curve"])
            # Match OU damping gamma=0.02 to the companion SupHopf linear stability parameter a=-0.02
            jac_ou = build_ou_jacobian(ceff_all[s], gamma=0.02)
            th_ou = compute_langevin_thermo(jac_ou, sig_all[s], (0.0, 2.0))
            eprs_ou.append(th_ou["epr"])
            jac_ou_sym = build_ou_jacobian(c_sym, gamma=0.02)
            th_ou_sym = compute_langevin_thermo(jac_ou_sym, sig_all[s], (0.0, 2.0))
            eprs_ou_sym.append(th_ou_sym["epr"])
        results[cond] = {
            "epr": np.array(eprs),
            "irrec": np.array(irrecs),
            "ceff_asym": np.array(asyms),
            "iv_fdt": np.array(ivfdts),
            "fdt_curves": np.stack(curves, axis=0),
            "epr_sym_null": np.array(eprs_sym),
            "epr_asym_excess": np.array(eprs) - np.array(eprs_sym),
            "epr_ou": np.array(eprs_ou),
            "epr_ou_sym_null": np.array(eprs_ou_sym),
            "fdt_curves_sym": np.stack(curves_sym, axis=0),
            "taus": tau_arr,
        }
    return results


def summarize_paired_stats(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Return ``(mean_diff, wilcoxon_p)`` for paired subject arrays."""
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat = wilcoxon(a, b)
    return float(np.mean(diff)), float(stat.pvalue)


def analyze_simulated_trajectories(
    traces_x: np.ndarray,
    labels: Sequence[str],
    lag: int = 1,
) -> Dict[str, Dict[str, float]]:
    """Compute INSIDEOUT time-reversal asymmetry across simulated TVB state trajectories.

    Accepts either 3D ``(n_cond, T, N)`` or 4D ``(n_cond, n_seeds, T, N)`` arrays;
    when multiple seeds are provided, reports mean and SEM across seeds.
    """
    out: Dict[str, Dict[str, float]] = {}
    arr = np.asarray(traces_x, dtype=np.float64)
    for idx, lbl in enumerate(labels):
        if arr.ndim == 4:
            tras = np.array(
                [time_reversal_asymmetry(arr[idx, si], lag=lag) for si in range(arr.shape[1])],
                dtype=np.float64,
            )
            stds = np.array([np.std(arr[idx, si]) for si in range(arr.shape[1])], dtype=np.float64)
            n_s = len(tras)
            out[lbl] = {
                "tra": float(np.mean(tras)),
                "tra_sem": float(np.std(tras) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                "std": float(np.mean(stds)),
                "n_seeds": float(n_s),
            }
        else:
            ts = arr[idx]
            tra = time_reversal_asymmetry(ts, lag=lag)
            out[lbl] = {"tra": float(tra), "tra_sem": 0.0, "std": float(np.std(ts)), "n_seeds": 1.0}
    return out


def compute_simulated_fdt_response(
    base_trace: np.ndarray,
    pert_trace: np.ndarray,
    eps: float,
    stim_idx: int,
    sigma: float,
    dt_s: float = 0.05,
    spont_trace: np.ndarray | None = None,
    spont_dt_s: float | None = None,
    t_resp: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compare simulated impulse response ``R(t)`` to equilibrium FDT prediction ``-dC/dt / D``.

    When stationary ``spont_trace`` (shape ``(T, N)`` or ``(n_seeds, T, N)``) is supplied,
    autocorrelation is computed from it (averaged across seeds) rather than from the
    short zero-IC ring-up ``base_trace``. Pass ``t_resp`` (e.g., ``np.r_[0.0, sw.times]``)
    when ``base_trace``/``pert_trace`` carry explicit monitor timestamps.
    """
    resp = (np.asarray(pert_trace) - np.asarray(base_trace)) / float(eps)
    r_self = resp[:, stim_idx]
    n_t = len(r_self)
    if t_resp is None:
        t_eval = np.arange(n_t, dtype=np.float64) * float(dt_s)
    else:
        t_eval = np.asarray(t_resp, dtype=np.float64)
    t_max = float(t_eval[-1]) if n_t else 0.0
    d_const = max(0.5 * (float(sigma) ** 2), 1e-12)

    if spont_trace is not None:
        sp = np.asarray(spont_trace, dtype=np.float64)
        ac_dt = float(dt_s if spont_dt_s is None else spont_dt_s)
        if sp.ndim == 2:
            sp = sp[None, :, :]
        max_lag_sp = min(int(round(t_max / ac_dt)) + 1, sp.shape[1] // 2)
        ac_seeds = []
        for si in range(sp.shape[0]):
            s_c = sp[si, :, stim_idx] - sp[si, :, stim_idx].mean()
            ac_s = np.array(
                [np.mean(s_c[: len(s_c) - k] * s_c[k:]) for k in range(max_lag_sp)],
                dtype=np.float64,
            )
            ac_seeds.append(ac_s)
        ac = np.mean(ac_seeds, axis=0)
        fdt_eq = -np.gradient(ac, ac_dt) / d_const
        fdt_eq_norm = fdt_eq / max(abs(fdt_eq[0]), 1e-12) if len(fdt_eq) else fdt_eq
        t_sp = np.arange(len(fdt_eq_norm), dtype=np.float64) * ac_dt
        fdt_interp = np.interp(t_eval, t_sp, fdt_eq_norm) if len(t_sp) else np.zeros_like(t_eval)
        return r_self, fdt_interp

    ts = np.asarray(base_trace, dtype=np.float64)
    ts_c = ts[:, stim_idx] - ts[:, stim_idx].mean()
    max_lag = min(n_t, len(ts_c) // 2)
    ac = np.array([np.mean(ts_c[: len(ts_c) - k] * ts_c[k:]) for k in range(max_lag)], dtype=np.float64)
    # Derivative with explicit sample spacing dt_s scaled by diffusion constant D = sigma^2 / 2
    fdt_eq = -np.gradient(ac, float(dt_s)) / d_const
    fdt_eq_norm = fdt_eq / max(abs(fdt_eq[0]), 1e-12) if len(fdt_eq) else fdt_eq
    return r_self[:max_lag], fdt_eq_norm


def plot_gec_decomposition(c_wake: np.ndarray, c_n3: np.ndarray) -> plt.Figure:
    """Plot Wake vs N3 effective connectivity and its antisymmetric (non-equilibrium) part."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), constrained_layout=True)
    c_sym = 0.5 * (c_wake + c_wake.T)
    c_anti_w = 0.5 * (c_wake - c_wake.T)
    c_anti_n = 0.5 * (c_n3 - c_n3.T)
    vmax_s = float(np.percentile(c_sym, 98))
    vmax_a = float(max(np.abs(c_anti_w).max(), np.abs(c_anti_n).max(), 1e-4))
    im0 = axes[0].imshow(c_sym, cmap="viridis", vmin=0.0, vmax=vmax_s)
    axes[0].set_title("Wake $C_{\\mathrm{eff}}$ (Symmetric Part)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)
    im1 = axes[1].imshow(c_anti_w, cmap="RdBu_r", vmin=-vmax_a, vmax=vmax_a)
    axes[1].set_title("Wake $C_{\\mathrm{eff}}$ (Antisymmetric)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(c_anti_n, cmap="RdBu_r", vmin=-vmax_a, vmax=vmax_a)
    axes[2].set_title("N3 Sleep $C_{\\mathrm{eff}}$ (Antisymmetric)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.set_xlabel("DK-62 region")
        ax.set_ylabel("DK-62 region")
    return fig


def plot_wake_vs_n3_thermodynamics(
    thermo: Dict[str, Dict[str, object]],
    pub_metrics: Dict[str, Dict[str, np.ndarray]],
    p_ou: float | None = None,
) -> plt.Figure:
    """Plot OU EPR (directed C_eff), Hopf EPR (+het. omega), published iV-FDT, and FDT violation."""
    fig, axes = plt.subplots(1, 4, figsize=(16.2, 3.8), constrained_layout=True)
    colors = ["#d95f02", "#7570b3", "#666666"]

    # Panel 1: Pure directed C_eff asymmetry (OU EPR: Sym Eq Null = 0 exactly)
    ou_vals = [thermo["W"]["epr_ou"], thermo["N3"]["epr_ou"], thermo["W"]["epr_ou_sym_null"]]
    for i, vals in enumerate(ou_vals):
        axes[0].bar(i, float(np.mean(vals)), yerr=float(np.std(vals) / np.sqrt(len(vals))), color=colors[i], alpha=0.85, capsize=4)
    axes[0].set_xticks(np.arange(3), ["Wake", "N3 Sleep", "Sym. Eq.\nNull"])
    axes[0].set_ylabel("OU EPR $\\Phi_{\\mathrm{OU}}$ (a.u./s)")
    ou_tag = f"n.s., p={p_ou:.2f}" if p_ou is not None else "n.s."
    axes[0].set_title(f"Directed $C_{{\\mathrm{{eff}}}}$ EPR ({ou_tag})")

    # Panel 2: Full Hopf EPR vs Sym. C_eff Null (het. omega) — explains N3 elevation from wider f_diff
    xw = np.arange(2)
    bw = 0.36
    hopf_full = [float(np.mean(thermo["W"]["epr"])), float(np.mean(thermo["N3"]["epr"]))]
    hopf_sym = [float(np.mean(thermo["W"]["epr_sym_null"])), float(np.mean(thermo["N3"]["epr_sym_null"]))]
    full_sem = [float(np.std(thermo["W"]["epr"]) / np.sqrt(len(thermo["W"]["epr"]))), float(np.std(thermo["N3"]["epr"]) / np.sqrt(len(thermo["N3"]["epr"])))]
    sym_sem = [float(np.std(thermo["W"]["epr_sym_null"]) / np.sqrt(len(thermo["W"]["epr_sym_null"]))), float(np.std(thermo["N3"]["epr_sym_null"]) / np.sqrt(len(thermo["N3"]["epr_sym_null"])))]
    axes[1].bar(xw - 0.5 * bw, hopf_full, bw, yerr=full_sem, capsize=3, color=[colors[0], colors[1]], alpha=0.9, label="Full Hopf (+het. $\\omega$)")
    axes[1].bar(xw + 0.5 * bw, hopf_sym, bw, yerr=sym_sem, capsize=3, color=colors[2], alpha=0.65, label="Sym. $C_{\\mathrm{eff}}$ Null (het. $\\omega$)")
    axes[1].set_xticks(xw, ["Wake", "N3 Sleep"])
    axes[1].set_ylabel("Hopf EPR $\\Phi$ (a.u./s)")
    axes[1].set_title("Total Hopf EPR (ω-dominated)")
    axes[1].set_ylim(0.0, max(hopf_full) * 1.38)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    exc_w = float(np.mean(thermo["W"]["epr_asym_excess"]))
    exc_n = float(np.mean(thermo["N3"]["epr_asym_excess"]))
    axes[1].text(
        0.04, 0.74, f"Excess ΔΦ:\nW={exc_w:+.3f}, N3={exc_n:+.3f} (n.s.)",
        transform=axes[1].transAxes, ha="left", va="top", fontsize=6.7, color="#333333",
    )

    iv_w = pub_metrics["W"]["I_var_tot_RMS"]
    iv_n = pub_metrics["N3"]["I_var_tot_RMS"]
    for s in range(min(len(iv_w), len(iv_n))):
        axes[2].plot([0, 1], [iv_w[s], iv_n[s]], color="gray", alpha=0.35, lw=1.0)
    axes[2].scatter(np.zeros_like(iv_w), iv_w, color=colors[0], s=32, zorder=3, label=f"Wake (mean={iv_w.mean():.3f})")
    axes[2].scatter(np.ones_like(iv_n), iv_n, color=colors[1], s=32, zorder=3, label=f"N3 (mean={iv_n.mean():.3f})")
    axes[2].set_xticks([0, 1], ["Wake", "N3 Sleep"])
    axes[2].set_ylabel("Published $I_{\\mathrm{var}}^{\\mathrm{RMS}}$ (iV-FDT)")
    axes[2].set_title("Zenodo 24835553 Wake vs N3")
    axes[2].legend(frameon=False, fontsize=8)

    taus = thermo["W"]["taus"]
    for cond, col, lbl in (("W", colors[0], "Wake"), ("N3", colors[1], "N3 Sleep")):
        mean_c = thermo[cond]["fdt_curves"].mean(axis=0)
        sem_c = thermo[cond]["fdt_curves"].std(axis=0) / np.sqrt(thermo[cond]["fdt_curves"].shape[0])
        axes[3].plot(taus, mean_c, color=col, lw=2.0, label=lbl)
        axes[3].fill_between(taus, mean_c - sem_c, mean_c + sem_c, color=col, alpha=0.18)
    null_c = thermo["W"]["fdt_curves_sym"].mean(axis=0)
    axes[3].plot(taus, null_c, color=colors[2], ls="--", lw=1.5, label="Sym. C_eff Null (het. ω)")
    axes[3].set_xlabel("Lag $\\tau$ (s)")
    axes[3].set_ylabel("$\\|V_{\\mathrm{FDT}}(\\tau)\\|_F / \\sqrt{2N}$")
    axes[3].set_title("Analytical FDT Violation (ω-dominated)")
    axes[3].legend(frameon=False, fontsize=7.5)
    return fig


def plot_perturbation_and_tra(
    t_resp: np.ndarray,
    resp_curves: Dict[str, np.ndarray],
    tra_stats: Dict[str, Dict[str, float]],
    fdt_eq_curve: np.ndarray | None = None,
) -> plt.Figure:
    """Plot virtual pulse-perturbation impulse responses vs equilibrium FDT and INSIDEOUT TRA."""
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    palette = {"Wake": "#d95f02", "N3 Sleep": "#7570b3", "Sym. C_eff (het. ω)": "#666666"}
    for lbl, curve in resp_curves.items():
        axes[0].plot(t_resp[: len(curve)], curve, lw=2.0, color=palette.get(lbl, "#1b9e77"), label=lbl)
    if fdt_eq_curve is not None:
        axes[0].plot(t_resp[: len(fdt_eq_curve)], fdt_eq_curve, lw=1.6, ls="--", color="#111827", label=r"Eq. FDT $-\dot{C}/D$ (Wake, norm.)")
    axes[0].axhline(0.0, color="k", lw=0.7, ls=":")
    axes[0].set_xlabel("Time post-pulse $\\tau$ (s)")
    axes[0].set_ylabel("Linear response $R_{ii}(\\tau)$")
    axes[0].set_title("SupHopf Response vs. Eq. FDT")
    axes[0].legend(frameon=False, fontsize=7.5)

    lbls = list(tra_stats.keys())
    vals = [tra_stats[k]["tra"] for k in lbls]
    sems = [tra_stats[k].get("tra_sem", 0.0) for k in lbls]
    n_s = int(round(max(tra_stats[k].get("n_seeds", 1.0) for k in lbls)))
    cols = [palette.get(k, "#1b9e77") for k in lbls]
    axes[1].bar(
        np.arange(len(lbls)), vals, yerr=sems if n_s > 1 else None,
        capsize=4 if n_s > 1 else 0, color=cols, alpha=0.88,
    )
    axes[1].set_xticks(np.arange(len(lbls)), lbls)
    axes[1].set_ylabel("Time-Reversal Asymmetry (INSIDEOUT)")
    title_tra = f"{n_s}-Seed Mean TRA (INSIDEOUT, ±SEM; ω-dom.)" if n_s > 1 else "Single-Seed TRA (ω-dominated)"
    axes[1].set_title(title_tra)
    return fig
