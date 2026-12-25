# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Clean-room helpers for Clusella et al. (2023), PLOS Comput. Biol. 19:e1010781.

Data source: ``data/sc2017.dat`` from https://github.com/pclus/transverse-instabilities
(90-node average human DTI connectome from Deco et al., 2017, NeuroImage 151:93-105).
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import phase_synchrony, spectral, waves
from tvb.simulator.models.expr_model import ExprModel

from .data_utils import cache_dir, ensure_file

SC2017_URL = (
    "https://raw.githubusercontent.com/pclus/transverse-instabilities/main/data/sc2017.dat"
)

# Jansen-Rit parameters in seconds (exact values from Clusella et al. 2023).
JR_A = 3.25
JR_a = 100.0
JR_B = 22.0
JR_b = 50.0
JR_E0 = 2.5
JR_R = 0.56
JR_V0 = 6.0
JR_C1 = 135.0
JR_C2 = 0.8 * JR_C1
JR_C3 = 0.25 * JR_C1
JR_C4 = 0.25 * JR_C1


def _synthetic_sc90(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = 90
    idx = np.arange(n)
    dist = np.minimum(np.abs(idx[:, None] - idx[None, :]), n - np.abs(idx[:, None] - idx[None, :]))
    w = np.exp(-dist / 10.0) * (0.5 + rng.random((n, n)))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    return w


def _parse_sc2017(path) -> np.ndarray:
    lines = path.read_text(encoding="utf-8").splitlines()
    n = int(lines[0].strip())
    w = np.zeros((n, n), dtype=np.float64)
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) == 3:
            w[int(parts[0]), int(parts[1])] = float(parts[2])
    np.fill_diagonal(w, 0.0)
    return w


def load_sc2017_connectome(synthetic: bool = False) -> Dict[str, object]:
    """Load the 90-node ``sc2017.dat`` connectome with mean-strength and row normalization."""
    source = "synthetic"
    if not synthetic:
        try:
            dest = cache_dir("clusella2023") / "sc2017.dat"
            ensure_file(SC2017_URL, dest)
            w_raw = _parse_sc2017(dest)
            source = "sc2017.dat"
        except Exception as exc:
            warnings.warn(f"Failed to download sc2017.dat ({exc}); using synthetic fallback.")
            w_raw = _synthetic_sc90()
    else:
        w_raw = _synthetic_sc90()

    row_sums = w_raw.sum(axis=1)
    mean_strength = float(np.mean(row_sums))
    w_ms = w_raw / max(mean_strength, 1e-12)
    w_row = np.divide(
        w_raw,
        row_sums[:, None],
        out=np.zeros_like(w_raw),
        where=row_sums[:, None] > 0.0,
    )
    eigs_row = np.linalg.eigvals(w_row)
    order = np.argsort(-eigs_row.real)
    return {
        "weights_raw": w_raw,
        "weights_ms": w_ms,
        "weights_row": w_row,
        "row_sums": row_sums,
        "mean_strength": mean_strength,
        "eigs_row": eigs_row[order],
        "source": source,
    }


def _sigm(y: float) -> float:
    val = np.clip(JR_R * (JR_V0 - y), -60.0, 60.0)
    return float(2.0 * JR_E0 / (1.0 + np.exp(val)))


def _dsigm(y: float) -> float:
    val = np.clip(JR_R * (JR_V0 - y), -60.0, 60.0)
    ex = float(np.exp(val))
    return float(2.0 * JR_E0 * JR_R * ex / ((1.0 + ex) ** 2))


def _jr_self_rhs(x: np.ndarray, p_hz: float, eps: float) -> np.ndarray:
    y0, y1, y2, y3, y4, y5 = x
    s_out = _sigm(y1 - y2)
    return np.array(
        [
            y3,
            y4,
            y5,
            JR_a * JR_A * s_out - 2.0 * JR_a * y3 - (JR_a ** 2) * y0,
            JR_a * JR_A * (p_hz + JR_C2 * _sigm(JR_C1 * y0) + eps * s_out) - 2.0 * JR_a * y4 - (JR_a ** 2) * y1,
            JR_b * JR_B * JR_C4 * _sigm(JR_C3 * y0) - 2.0 * JR_b * y5 - (JR_b ** 2) * y2,
        ],
        dtype=np.float64,
    )


def _jr_msf_jacobian(x: np.ndarray, eps: float, lam: float) -> np.ndarray:
    y0, y1, y2 = float(x[0]), float(x[1]), float(x[2])
    ds_out = _dsigm(y1 - y2)
    ds_c1 = _dsigm(JR_C1 * y0)
    ds_c3 = _dsigm(JR_C3 * y0)
    jac = np.zeros((6, 6), dtype=np.float64)
    jac[0, 3] = 1.0
    jac[1, 4] = 1.0
    jac[2, 5] = 1.0
    jac[3, 0] = -(JR_a ** 2)
    jac[3, 1] = JR_a * JR_A * ds_out
    jac[3, 2] = -JR_a * JR_A * ds_out
    jac[3, 3] = -2.0 * JR_a
    jac[4, 0] = JR_a * JR_A * JR_C1 * JR_C2 * ds_c1
    jac[4, 1] = -(JR_a ** 2) + eps * lam * JR_a * JR_A * ds_out
    jac[4, 2] = -eps * lam * JR_a * JR_A * ds_out
    jac[4, 4] = -2.0 * JR_a
    jac[5, 0] = JR_b * JR_B * JR_C3 * JR_C4 * ds_c3
    jac[5, 2] = -(JR_b ** 2)
    jac[5, 5] = -2.0 * JR_b
    return jac


def _rk4_step(x: np.ndarray, dt: float, p_hz: float, eps: float) -> np.ndarray:
    k1 = _jr_self_rhs(x, p_hz, eps)
    k2 = _jr_self_rhs(x + 0.5 * dt * k1, p_hz, eps)
    k3 = _jr_self_rhs(x + 0.5 * dt * k2, p_hz, eps)
    k4 = _jr_self_rhs(x + dt * k3, p_hz, eps)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _integrate_sync_orbit(
    p_hz: float, eps: float, dt_s: float = 0.001, t_trans: float = 3.0, t_eval: float = 2.0
) -> np.ndarray:
    x = np.array([0.05, 18.0, 12.0, 0.0, 0.0, 0.0], dtype=np.float64)
    n_trans = int(round(t_trans / dt_s))
    for _ in range(n_trans):
        x = _rk4_step(x, dt_s, p_hz, eps)
    n_eval = int(round(t_eval / dt_s))
    orbit = np.zeros((n_eval, 6), dtype=np.float64)
    for step in range(n_eval):
        orbit[step] = x
        x = _rk4_step(x, dt_s, p_hz, eps)
    return orbit


def _extract_one_period_orbit(
    orbit: np.ndarray, dt_s: float
) -> Tuple[np.ndarray, float]:
    """Slice one exact limit-cycle period between consecutive late PSP peaks."""
    from scipy.signal import find_peaks

    psp = orbit[:, 1] - orbit[:, 2]
    min_dist = max(1, int(round(0.05 / dt_s)))
    peaks, _ = find_peaks(psp, distance=min_dist)
    if len(peaks) < 2:
        return orbit, float((len(orbit) - 1) * dt_s)
    i0, i1 = int(peaks[-2]), int(peaks[-1])
    return orbit[i0 : i1 + 1], float((i1 - i0) * dt_s)


def _monodromy_max_floquet(
    cycle: np.ndarray, eps: float, lam: float, dt_s: float, p_hz: float
) -> float:
    """Integrate the exact 6x6 monodromy matrix M(T_p) with midpoint RK4 Jacobians."""
    m_mat = np.eye(6, dtype=np.float64)
    n_steps = len(cycle) - 1
    for idx in range(n_steps):
        x0 = cycle[idx]
        x_mid = _rk4_step(x0, 0.5 * dt_s, p_hz, eps)
        x1 = cycle[idx + 1]
        j0 = _jr_msf_jacobian(x0, eps, lam)
        jm = _jr_msf_jacobian(x_mid, eps, lam)
        j1 = _jr_msf_jacobian(x1, eps, lam)
        k1 = j0 @ m_mat
        k2 = jm @ (m_mat + 0.5 * dt_s * k1)
        k3 = jm @ (m_mat + 0.5 * dt_s * k2)
        k4 = j1 @ (m_mat + dt_s * k3)
        m_mat = m_mat + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    t_period = max(n_steps * dt_s, dt_s)
    eig_mags = np.maximum(np.abs(np.linalg.eigvals(m_mat)), 1e-30)
    return float(np.max(np.log(eig_mags)) / t_period)


def compute_jr_msf_curve(
    p_hz: float,
    eps: float,
    lambdas: np.ndarray,
    dt_s: float = 0.0005,
    t_trans: float = 5.0,
    t_eval: float = 1.5,
) -> Dict[str, np.ndarray | float]:
    """Compute exact periodic-orbit Master Stability Function via 6x6 monodromy matrix."""
    orbit = _integrate_sync_orbit(p_hz, eps, dt_s=dt_s, t_trans=t_trans, t_eval=t_eval)
    cycle, t_period = _extract_one_period_orbit(orbit, dt_s=dt_s)
    exps = np.array(
        [_monodromy_max_floquet(cycle, eps, float(lam), dt_s, p_hz) for lam in lambdas],
        dtype=np.float64,
    )
    return {"lambdas": lambdas, "msf": exps, "orbit": cycle, "period_s": t_period}


def _threshold_top_edges(w_adj: np.ndarray, keep_frac: float = 0.15) -> np.ndarray:
    """Keep the strongest ``keep_frac`` fraction of nonzero directed edges."""
    pos = w_adj[w_adj > 0.0]
    if pos.size == 0:
        return w_adj.copy()
    thresh = float(np.percentile(pos, 100.0 * (1.0 - keep_frac)))
    return np.where(w_adj >= thresh, w_adj, 0.0)


def extract_wave_sync_metrics(
    ts: np.ndarray,
    w_adj: np.ndarray,
    fs_hz: float,
    band: Tuple[float, float] = (5.0, 20.0),
    trim_samples: int = 0,
    wave_edge_frac: float = 0.15,
    peak_band: Tuple[float, float] = (1.0, 40.0),
) -> Dict[str, object]:
    """Compute Kuramoto order, metastability, transverse deviation, and graph wave flow."""
    from scipy.signal import butter, filtfilt, hilbert

    data = np.asarray(ts, dtype=np.float64)
    centered = data - data.mean(axis=0, keepdims=True)
    nyq = 0.5 * fs_hz
    b, a = butter(3, [band[0] / nyq, min(band[1], 0.92 * nyq) / nyq], btype="band")
    phases = np.angle(hilbert(filtfilt(b, a, centered, axis=0), axis=0))

    if trim_samples > 0 and 2 * trim_samples < len(phases) - 4:
        phases_eval = phases[trim_samples:-trim_samples]
        data_eval = data[trim_samples:-trim_samples]
        centered_eval = centered[trim_samples:-trim_samples]
    else:
        phases_eval = phases
        data_eval = data
        centered_eval = centered

    r_series, sync, meta = phase_synchrony.compute_kuramoto_order(
        phases_eval, is_phase=True, axis=0
    )
    transverse_std = float(np.mean(np.std(data_eval, axis=1)))
    w_thr = _threshold_top_edges(w_adj, keep_frac=wave_edge_frac)
    row_sum = w_thr.sum(axis=1, keepdims=True)
    kern = np.divide(w_thr, row_sum, out=np.zeros_like(w_thr), where=row_sum > 0.0)
    r_loc = waves.local_kuramoto_order(phases_eval, kern)
    wave_stats = waves.detect_phase_waves(phases_eval, kern, dt_s=1.0 / fs_hz, is_adjacency=True)
    freqs, psd = spectral.compute_welch_psd(
        centered_eval, fs_hz, nperseg=min(1024, max(128, len(data_eval) // 2)), axis=0
    )
    peak_hz = float(spectral.compute_peak_frequency(freqs, psd.mean(axis=1), band=peak_band))
    return {
        "r_series": r_series,
        "synchrony": float(sync),
        "metastability": float(meta),
        "local_order_mean": float(np.mean(r_loc)),
        "transverse_std": transverse_std,
        "wave_speed": float(wave_stats.get("wave_speed", 0.0)),
        "wave_coherence": float(wave_stats.get("wave_coherence", wave_stats.get("direction_coherence", 0.0))),
        "peak_hz": peak_hz,
    }


def plot_connectome_and_msf(
    sc_data: Dict[str, object],
    msf_res: Dict[str, np.ndarray],
    eps: float,
    p_hz: float,
) -> plt.Figure:
    """Plot ``sc2017.dat``, row-normalized eigenvalue spectrum, and Floquet MSF (Fig. 2)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    w_row = np.asarray(sc_data["weights_row"])
    eigs = np.asarray(sc_data["eigs_row"])

    ax = axes[0]
    im = ax.imshow(np.log10(np.maximum(w_row, 1e-5)), cmap="viridis", aspect="equal")
    ax.set_title(r"$\mathrm{sc2017}$ Row-Normalized ($\log_{10} W$)")
    ax.set_xlabel("Source ROI")
    ax.set_ylabel("Target ROI")
    fig.colorbar(im, ax=ax, shrink=0.82)

    ax = axes[1]
    ax.scatter(eigs.real, eigs.imag, s=26, c="#0284c7", alpha=0.85, edgecolors="white", lw=0.4)
    ax.axvline(1.0, color="#ef4444", ls="--", lw=1.0, label=r"Sync mode $\lambda_0 = 1$")
    ax.set_title("Connectome Eigenvalue Spectrum")
    ax.set_xlabel(r"$\mathrm{Re}(\lambda_k)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda_k)$")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[2]
    lam = msf_res["lambdas"]
    msf = msf_res["msf"]
    ax.plot(lam, msf, color="#7c3aed", lw=2.0, label="Max Floquet exp.")
    ax.axhline(0.0, color="#1e293b", ls="--", lw=1.0)
    ax.fill_between(lam, 0.0, msf, where=msf > 0.0, color="#ef4444", alpha=0.22, label="Unstable")
    ev_r = eigs.real[1:]
    ev_m = np.interp(ev_r, lam, msf)
    ax.scatter(ev_r, ev_m, s=16, c=np.where(ev_m > 0.0, "#dc2626", "#0f766e"), alpha=0.75, zorder=4)
    ax.set_title(rf"Jansen-Rit MSF ($p={p_hz:.0f}$, $\varepsilon={eps:.0f}$)")
    ax.set_xlabel(r"Eigenvalue $\lambda$")
    ax.set_ylabel(r"Floquet Exponent $\Lambda(\lambda)$ (s$^{-1}$)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_jr_spatiotemporal_sweep(
    eps_vals: np.ndarray,
    metrics_list: list,
    traces_showcase: Dict[str, np.ndarray],
    t_s: np.ndarray,
) -> plt.Figure:
    """Plot coupling sweep metrics and representative synchronous vs. complex rasters."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    sync = [m["synchrony"] for m in metrics_list]
    meta = [m["metastability"] for m in metrics_list]
    tstd = [m["transverse_std"] for m in metrics_list]

    ax = axes[0]
    ax.plot(eps_vals, sync, "o-", color="#0284c7", lw=1.8, label="Kuramoto R")
    ax.plot(eps_vals, meta, "s--", color="#f97316", lw=1.6, label="Metastability")
    ax.set_xlabel(r"Coupling strength $\varepsilon$")
    ax.set_ylabel("Order Parameter")
    ax.set_ylim(-0.04, 1.05)
    ax.set_title("Jansen-Rit Sync vs. Coupling", pad=38)
    ax2 = ax.twinx()
    ax2.plot(eps_vals, tstd, "^:", color="#7c3aed", lw=1.3, label="Transverse std")
    ax2.set_ylabel("Transverse std (mV)", color="#7c3aed")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.9, fontsize=7.0)
    ax.grid(alpha=0.25)

    keys = list(traces_showcase.keys())
    for col, key in enumerate(keys[:2]):
        ax = axes[col + 1]
        mat = traces_showcase[key]
        im = ax.imshow(
            mat.T,
            aspect="auto",
            origin="lower",
            extent=[float(t_s[0]), float(t_s[-1]), 0, mat.shape[1]],
            cmap="RdBu_r",
        )
        ax.set_title(key)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("ROI index")
        fig.colorbar(im, ax=ax, shrink=0.82)

    fig.tight_layout()
    return fig


def build_ping_ngnmm_model_cls():
    """Return declarative 4-ODE ``ExprModel`` matching Clusella et al. (2023) Eq. (36) & Table 2.

    Dimensionless time ``t' = t / tau`` (``tau = 20 ms``) with scaled firing rates ``r_hat = tau * r``,
    so physical firing rates in Hz are ``r_hat / 0.02`` and coupling ``eps`` is identical to Eq. (37).
    """
    return ExprModel.from_equations(
        "ClusellaPING2023",
        state_vars=("re", "ve", "ri", "vi"),
        params={
            "tau": (1.0, 0.01, 100.0),
            "Delta": (1.0, 0.01, 10.0),
            "eta_e": (5.0, -20.0, 20.0),
            "eta_i": (-5.0, -20.0, 20.0),
            "J_ee": (5.0, 0.0, 50.0),
            "J_ei": (12.0, 0.0, 50.0),
            "J_ii": (0.0, 0.0, 50.0),
            "J_ie": (18.0, 0.0, 50.0),
        },
        equations={
            "re": "(Delta / (tau * 3.141592653589793) + 2.0 * re * ve) / tau",
            "ve": "(eta_e - (3.141592653589793 * re * tau) * (3.141592653589793 * re * tau) + ve * ve + tau * (J_ee * re - J_ie * ri + coupling[0])) / tau",
            "ri": "(Delta / (tau * 3.141592653589793) + 2.0 * ri * vi) / tau",
            "vi": "(eta_i - (3.141592653589793 * ri * tau) * (3.141592653589793 * ri * tau) + vi * vi + tau * (J_ei * re - J_ii * ri)) / tau",
        },
        cvar=[0],
        voi=["re", "ve", "ri", "vi"],
        ranges={
            "re": (0.0, 30.0),
            "ve": (-30.0, 30.0),
            "ri": (0.0, 30.0),
            "vi": (-30.0, 30.0),
        },
        doc="Deterministic zero-delay 2-population E-I PING QIF NG-NMM (Clusella et al., 2023 Eq. 36).",
    )


PingNGNMMModel = build_ping_ngnmm_model_cls()


def plot_ping_ngnmm_generalization(
    eps_vals: np.ndarray,
    sync_vals: np.ndarray,
    meta_vals: np.ndarray,
    raster_re_hz: np.ndarray,
    t_s: np.ndarray,
    r_series: np.ndarray,
    eps_plot: float,
    transv_std: np.ndarray | None = None,
) -> plt.Figure:
    """Plot Fig. 7 deterministic zero-delay E-I PING NG-NMM generalization on ``sc2017``."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9))
    ax = axes[0]
    ax.plot(eps_vals, sync_vals, "o-", color="#0f766e", lw=1.8, label="Kuramoto R")
    ax.plot(eps_vals, meta_vals, "s--", color="#e11d48", lw=1.6, label="Metastability")
    ax.set_xlabel(r"Coupling strength $\varepsilon$")
    ax.set_ylabel("Order Parameter")
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("E-I PING NG-NMM vs. Coupling", pad=38)
    if transv_std is not None:
        ax2 = ax.twinx()
        ax2.plot(eps_vals, transv_std, "^:", color="#7c3aed", lw=1.4, label=r"Transv. std (Hz)")
        ax2.set_ylabel(r"Transv. std $r_e$ (Hz)", color="#7c3aed")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.0)
    else:
        ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    vmax = float(np.percentile(raster_re_hz, 97))
    im = ax.imshow(
        np.clip(raster_re_hz, 0.0, max(vmax, 1.0)).T,
        aspect="auto",
        origin="lower",
        extent=[float(t_s[0]), float(t_s[-1]), 0, raster_re_hz.shape[1]],
        cmap="magma",
    )
    ax.set_title(rf"E-I PING $r_{{e,i}}(t)$ at $\varepsilon={eps_plot:.0f}$ (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("ROI index")
    fig.colorbar(im, ax=ax, shrink=0.82, label="Hz (clipped 97th pct)")

    ax = axes[2]
    ax.plot(t_s, r_series, color="#0f766e", lw=1.3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Kuramoto Order R(t)")
    ax.set_title(rf"Kuramoto Order $R(t)$ at $\varepsilon={eps_plot:.0f}$")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_mpr_generalization(
    j_vals: np.ndarray,
    sync_vals: np.ndarray,
    meta_vals: np.ndarray,
    raster_r: np.ndarray,
    t_s: np.ndarray,
    r_series: np.ndarray,
) -> plt.Figure:
    """Plot Fig. 7 NG-NMM (`MontbrioPazoRoxin`) spatiotemporal generalization on `sc2017`."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))
    ax = axes[0]
    ax.plot(j_vals, sync_vals, "o-", color="#0f766e", lw=1.8, label="Kuramoto R")
    ax.plot(j_vals, meta_vals, "s--", color="#e11d48", lw=1.6, label="Metastability")
    ax.set_xlabel("Global coupling scale $K$")
    ax.set_ylabel("Order Parameter")
    ax.set_ylim(0, 1.05)
    ax.set_title("NG-NMM (MPR) Sync vs. Coupling")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    im = ax.imshow(
        raster_r.T,
        aspect="auto",
        origin="lower",
        extent=[float(t_s[0]), float(t_s[-1]), 0, raster_r.shape[1]],
        cmap="magma",
    )
    ax.set_title(r"NG-NMM Firing Rate $r_i(t)$ Raster")
    ax.set_xlabel(r"Time (a.u., $\tau$)")
    ax.set_ylabel("ROI index")
    fig.colorbar(im, ax=ax, shrink=0.82)

    ax = axes[2]
    ax.plot(t_s, r_series, color="#0f766e", lw=1.3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Time (a.u., $\tau$)")
    ax.set_ylabel("Kuramoto Order R(t)")
    ax.set_title("Traveling-Wave Synchrony Trace")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    return fig
