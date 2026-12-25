# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Verma et al. (2023) Spectral Graph Model stability demo.

Citation: Verma, P., Nagarajan, S., & Raj, A. (2023). Stability and dynamics
of a spectral graph model of brain oscillations. Network Neuroscience, 7(1),
48-72. DOI: 10.1162/netn_a_00263 (CC-BY 4.0).
Code/data: https://github.com/Raj-Lab-UCSF/spectrome-stability (MIT).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.signal import welch
from tvb.simulator.fit import LinearizedMoments
from tvb.simulator.models.expr_model import ExprModel

from . import data_utils

VERMA_RAW_BASE = (
    "https://raw.githubusercontent.com/Raj-Lab-UCSF/spectrome-stability/main/"
    "spectrome/data"
)
VERMA_FILES = ("mean80_fibercount.csv", "mean80_fiberlength.csv")

# Default biophysical parameters matching spectrome-stability (SI seconds, m/s)
DEFAULT_PARAMS: Dict[str, float] = {
    "tau_e": 0.015,
    "tau_i": 0.020,
    "tauC": 0.012,
    "alpha": 0.85,
    "speed": 5.0,
    "gei": 1.8,
    "gii": 1.2,
    "gee": 1.0,
}


def _synthetic_fallback() -> Dict[str, object]:
    dk68 = data_utils.load_dk68_connectome(speed_m_s=5.0)
    sc = np.asarray(dk68["weights_raw"], dtype=np.float64)
    dist = np.asarray(dk68["lengths_mm"], dtype=np.float64)
    return {
        "sc": sc,
        "dist_mm": dist,
        "mean_delay_s": float(np.mean(dist[sc > 0]) * 1e-3 / 5.0),
        "n_roi": int(sc.shape[0]),
        "is_synthetic": True,
    }


def load_verma2023_data(synthetic: bool = False) -> Dict[str, object]:
    """Load HCP template fiber-count and fiber-length matrices (86x86)."""
    if synthetic:
        warnings.warn("Using synthetic DK-68 connectome fallback for verma2023.")
        return _synthetic_fallback()
    try:
        vdir = data_utils.cache_dir("verma2023")
        for fname in VERMA_FILES:
            data_utils.ensure_file(f"{VERMA_RAW_BASE}/{fname}", vdir / fname, timeout=90)
        sc = np.loadtxt(vdir / "mean80_fibercount.csv", delimiter=",", skiprows=1, dtype=np.float64)
        dist = np.loadtxt(vdir / "mean80_fiberlength.csv", delimiter=",", dtype=np.float64)
        sc = 0.5 * (sc + sc.T)
        np.fill_diagonal(sc, 0.0)
        dist = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist, 0.0)
        mean_d = float(np.mean(dist[sc > 0]) * 1e-3 / DEFAULT_PARAMS["speed"])
        return {
            "sc": sc,
            "dist_mm": dist,
            "mean_delay_s": mean_d,
            "n_roi": int(sc.shape[0]),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(f"Could not download Verma (2023) data ({exc}); using DK-68 fallback.")
        return _synthetic_fallback()


def normalized_adjacency(sc: np.ndarray) -> np.ndarray:
    """Compute left-normalized adjacency matching upstream ``network_transfer.py``.

    Note: ``inv_sqrt[:, None] * c`` is slightly asymmetric even for symmetric ``sc``,
    so eigenmode decomposition uses ``np.linalg.eig`` rather than ``eigh``.
    """
    c = np.asarray(sc, dtype=np.float64).copy()
    np.fill_diagonal(c, 0.0)
    row_deg = np.sum(c, axis=1)
    col_deg = np.sum(c, axis=0)
    deg_sum = row_deg + col_deg
    qind = deg_sum < 0.2 * float(np.mean(deg_sum))
    row_safe = np.where(qind, np.inf, row_deg)
    col_safe = np.where(qind, np.inf, col_deg)
    inv_sqrt = 1.0 / (np.sqrt(row_safe * col_safe) + np.spacing(1.0))
    return inv_sqrt[:, None] * c


def sgm_spectrum(
    sc: np.ndarray,
    dist_mm: np.ndarray,
    freqs_hz: np.ndarray,
    params: Dict[str, float],
    *,
    zero_thr: float = 0.05,
    macro_only: bool = False,
) -> np.ndarray:
    """Evaluate SGM power spectrum using the exact resolvent ``H_tot * (sI + Fe/tauC * L(s))^{-1}``.

    ``zero_thr`` is retained for signature compatibility and is unused by the exact resolvent.
    """
    adj = normalized_adjacency(sc)
    n = adj.shape[0]
    tau_e = float(params["tau_e"])
    tau_i = float(params["tau_i"])
    tau_c = float(params["tauC"])
    alpha = float(params["alpha"])
    speed = float(params["speed"])
    gei = float(params["gei"])
    gii = float(params["gii"])
    gee = float(params["gee"])
    tau_mat = 0.001 * dist_mm / max(speed, 1e-3)
    psd = np.zeros(len(freqs_hz), dtype=np.float64)
    eye_n = np.eye(n, dtype=np.complex128)
    for fi, f_hz in enumerate(freqs_hz):
        w = 2.0 * np.pi * float(f_hz)
        s = 1j * w
        lap = eye_n - alpha * adj * np.exp(-s * tau_mat)
        fe = 1.0 / (tau_e * s + 1.0) ** 2
        fi_f = 1.0 / (tau_i * s + 1.0) ** 2
        h_tot = 1.0 if macro_only else _local_htotal(s, fe, fi_f, tau_e, tau_i, gee, gei, gii)
        mat = h_tot * np.linalg.inv(s * eye_n + (1.0 / tau_c) * fe * lap)
        # Standard Frobenius spectral power: mean over nodes of sum_j |H_{ij}(s)|^2
        psd[fi] = float(np.mean(np.sum(np.abs(mat) ** 2, axis=1)))
    return psd


def _local_htotal(
    s: complex,
    fe: complex,
    fi_f: complex,
    tau_e: float,
    tau_i: float,
    gee: float,
    gei: float,
    gii: float,
) -> complex:
    d_i = s + fi_f * gii / tau_i
    d_e = s + fe * gee / tau_e
    cross = (fe * fi_f * gei) ** 2
    hed = (1.0 + (fe * fi_f * gei) / (tau_e * d_i)) / (d_e + cross / (tau_e * tau_i * d_i))
    hid = (1.0 - (fe * fi_f * gei) / (tau_i * d_e)) / (d_i + cross / (tau_e * tau_i * d_e))
    return hed + hid


def _char_eq(s: complex, mu_k: float, alpha: float, tau_e: float, tau_c: float, tau_d: float) -> complex:
    """Macroscopic delayed SGM characteristic function q_k(s) = s + Fe(s)/tauC * (1 - alpha*mu_k*e^{-s*tau_d})."""
    fe = 1.0 / (tau_e * s + 1.0) ** 2
    lam = 1.0 - alpha * mu_k * np.exp(-s * tau_d)
    return s + (fe / tau_c) * lam


def solve_mode_poles(
    mu_vals: np.ndarray,
    alpha: float,
    tau_e: float,
    tau_c: float,
    tau_d: float,
) -> np.ndarray:
    """Find dominant complex poles s = sigma + i*omega for selected adjacency eigenvalues."""
    poles: List[complex] = []
    # Denser seed grid spans damped left-half plane through alpha/beta delay branches
    seeds = [
        complex(sr, 2.0 * np.pi * fz)
        for sr in (-15.0, -3.0, 4.0)
        for fz in (0.0, 6.0, 10.0, 16.0, 25.0)
    ]
    for mu_k in mu_vals:
        best_s = complex(-np.inf, 0.0)
        for s0 in seeds:
            sol = root(
                lambda x: _char_split(x, float(mu_k), alpha, tau_e, tau_c, tau_d),
                x0=np.array([s0.real, s0.imag], dtype=np.float64),
                tol=1e-9,
            )
            cand = complex(sol.x[0], sol.x[1])
            if sol.success and np.abs(_char_eq(cand, float(mu_k), alpha, tau_e, tau_c, tau_d)) < 1e-6:
                if abs(cand.imag) < 2.0 * np.pi * 65.0 and cand.real > best_s.real:
                    best_s = cand
        if np.isfinite(best_s.real):
            poles.append(best_s)
    return np.asarray(poles, dtype=np.complex128)


def _char_split(x: np.ndarray, mu_k: float, alpha: float, tau_e: float, tau_c: float, tau_d: float) -> np.ndarray:
    val = _char_eq(complex(x[0], x[1]), mu_k, alpha, tau_e, tau_c, tau_d)
    return np.array([val.real, val.imag], dtype=np.float64)


def compute_stability_grid(
    mu_dom: float,
    alpha_vals: np.ndarray,
    tau_e_vals: np.ndarray,
    tau_c: float,
    tau_d: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return max Re(s) (1/s) and oscillation frequency (Hz) on the (tau_e, alpha) grid."""
    max_re = np.zeros((len(tau_e_vals), len(alpha_vals)), dtype=np.float64)
    freq_hz = np.zeros_like(max_re)
    mu_arr = np.array([mu_dom], dtype=np.float64)
    for i, te in enumerate(tau_e_vals):
        for j, al in enumerate(alpha_vals):
            p = solve_mode_poles(mu_arr, float(al), float(te), tau_c, tau_d)
            if p.size > 0:
                idx = int(np.argmax(p.real))
                max_re[i, j] = float(p[idx].real)
                freq_hz[i, j] = float(abs(p[idx].imag) / (2.0 * np.pi))
    return max_re, freq_hz


def compute_speed_stability_grid(
    mu_dom: float,
    alpha_vals: np.ndarray,
    speed_vals: np.ndarray,
    mean_len_mm: float,
    tau_e: float,
    tau_c: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return max Re(s) and emergent frequency (Hz) over (speed, alpha)."""
    max_re = np.zeros((len(speed_vals), len(alpha_vals)), dtype=np.float64)
    freq_hz = np.zeros_like(max_re)
    mu_arr = np.array([mu_dom], dtype=np.float64)
    for i, spd in enumerate(speed_vals):
        tau_d = 0.001 * mean_len_mm / max(float(spd), 1e-3)
        for j, al in enumerate(alpha_vals):
            p = solve_mode_poles(mu_arr, float(al), tau_e, tau_c, tau_d)
            if p.size > 0:
                idx = int(np.argmax(p.real))
                max_re[i, j] = float(p[idx].real)
                freq_hz[i, j] = float(abs(p[idx].imag) / (2.0 * np.pi))
    return max_re, freq_hz


def build_sgm_local_expr_model():
    """Build exact 3rd-order macroscopic SGM ODE + coupled E/I ExprModel (in ms units).

    Implements ``(tau_e d/dt + 1)^2 dx_e/dt = -(x_e - alpha * c_0) / tau_c - g_ee*x_e - g_ei*x_i``
    together with a damped inhibitory loop ``(x_i, v_i)``. Setting
    ``g_ee = g_ei = g_ii = 0`` reduces **exactly** to the 3rd-order macroscopic
    SGM ODE (Verma et al. 2023 Eqs. 1–4, matching ``simulate_dynamic_tracking``).
    """
    return ExprModel.from_equations(
        name="SgmEI",
        state_vars=["xe", "ve", "ae", "xi", "vi"],
        params={
            "tau_e": 15.0,
            "tau_i": 20.0,
            "tau_c": 12.0,
            "g_ee": 0.0,
            "g_ei": 0.0,
            "g_ii": 0.0,
            "alpha": 0.5,
            "c_drive": 0.0,
        },
        equations={
            "xe": "ve",
            "ve": "ae",
            "ae": "(-(xe - alpha * c_0) / tau_c - g_ee * xe - g_ei * xi + c_drive - 2.0 * tau_e * ae - ve) / (tau_e * tau_e)",
            "xi": "vi",
            "vi": "(-2.0 * tau_i * vi - xi + g_ei * xe - g_ii * xi) / (tau_i * tau_i)",
        },
        cvar=[0],
        voi=["xe", "xi"],
        ranges={
            "xe": [-1.0, 1.0],
            "ve": [-0.2, 0.2],
            "ae": [-0.05, 0.05],
            "xi": [-1.0, 1.0],
            "vi": [-0.2, 0.2],
        },
        doc="Exact 3rd-order macroscopic SGM ODE with optional coupled E/I feedback (ms units).",
    )


def tvb_jacobian_stability_map(
    adj: np.ndarray,
    tau_e_s_vals: np.ndarray,
    alpha_vals: np.ndarray,
    *,
    tau_i_s: float = 0.020,
    tau_c_s: float = 0.012,
    g_ee: float = 0.0,
    g_ei: float = 0.0,
    g_ii: float = 0.0,
) -> np.ndarray:
    """Compute max Re(lambda) (1/s) using TVB ``LinearizedMoments.network_jacobian``.

    Uses the 5-state exact 3rd-order macroscopic SGM ODE (zero-delay limit).
    Defaults ``g_ee=g_ei=g_ii=0.0`` match the macroscopic SGM dispersion relation
    whose dominant real pole crosses ``0`` at ``alpha_c = 1 / mu_dom``.
    """
    model_cls = build_sgm_local_expr_model()
    model = model_cls()
    model.configure()
    n = adj.shape[0]
    x_star = np.zeros((5, n, 1), dtype=np.float64)
    out = np.zeros((len(tau_e_s_vals), len(alpha_vals)), dtype=np.float64)
    for i, te_s in enumerate(tau_e_s_vals):
        for j, al in enumerate(alpha_vals):
            j_local, j_cpl = LinearizedMoments.network_jacobian(
                model,
                x_star,
                weights=adj,
                cvar_idx=0,
                coupling_a=1.0,
                param_overrides={
                    "tau_e": float(te_s) * 1e3,
                    "tau_i": float(tau_i_s) * 1e3,
                    "tau_c": float(tau_c_s) * 1e3,
                    "g_ee": float(g_ee),
                    "g_ei": float(g_ei),
                    "g_ii": float(g_ii),
                    "alpha": float(al),
                },
            )
            eigs = np.linalg.eigvals(j_local + j_cpl)
            # Convert ms^-1 back to s^-1 for direct comparison with SGM poles
            out[i, j] = float(np.max(eigs.real) * 1e3)
    return out


def compute_trace_metrics(traces: np.ndarray, fs_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute node-averaged peak frequency (Hz) and log10 RMS envelope growth ratio.

    Uses spatial RMS and node-averaged Welch PSD (rather than the spatial mean)
    so zero-mean anti-phase alpha eigenmodes (~9.5–10.2 Hz) are preserved.
    """
    n_runs, n_t, _ = traces.shape
    peak_f = np.zeros(n_runs, dtype=np.float64)
    growth = np.zeros(n_runs, dtype=np.float64)
    i0 = max(1, int(0.02 * n_t))
    i1 = max(i0 + 4, int(0.25 * n_t))
    i2 = max(i1 + 4, int(0.55 * n_t))
    for idx in range(n_runs):
        mat = np.clip(traces[idx], -1e6, 1e6)
        rms1 = float(np.sqrt(np.mean(mat[i0:i1] ** 2)) + 1e-12)
        rms2 = float(np.sqrt(np.mean(mat[i2:] ** 2)) + 1e-12)
        growth[idx] = float(np.log10(np.clip(rms2 / rms1, 1e-4, 1e4)))
        seg = mat[i0:] - mat[i0:].mean(axis=0, keepdims=True)
        nperseg = min(512, max(128, seg.shape[0] // 2))
        freqs, psd = welch(seg, fs=fs_hz, nperseg=nperseg, axis=0)
        psd_mean = psd.mean(axis=1)
        mask = (freqs >= 2.0) & (freqs <= 45.0)
        peak_f[idx] = float(freqs[mask][int(np.argmax(psd_mean[mask]))]) if np.any(mask) else 0.0
    return peak_f, growth


def simulate_dynamic_tracking(
    mu_dom: float,
    tau_e: float,
    tau_c: float,
    tau_d: float,
    alpha_sched: np.ndarray,
    dt_s: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a scalar delayed SGM eigenmode driven by time-varying alpha(t)."""
    n_t = len(alpha_sched)
    delay_steps = max(1, int(round(tau_d / dt_s)))
    x = np.zeros(n_t, dtype=np.float64)
    y = np.zeros(n_t, dtype=np.float64)
    z = np.zeros(n_t, dtype=np.float64)
    x[0] = 0.05
    rng = np.random.default_rng(42)
    noise = 8.0 * np.sqrt(dt_s) * rng.standard_normal(n_t)
    # 3rd-order ODE representation of (tau_e d/dt + 1)^2 dx/dt = -(x - alpha*mu*x(t-tau_d))/tau_c
    # Expanding gives: x''' = (drive - 2*tau_e*x'' - x') / tau_e^2
    inv_te = 1.0 / tau_e
    inv_te2 = inv_te * inv_te
    for t in range(n_t - 1):
        x_del = x[t - delay_steps] if t >= delay_steps else 0.0
        raw_drive = -(x[t] - float(alpha_sched[t]) * mu_dom * x_del) / tau_c
        # Soft cubic saturation keeps supercritical excursions bounded
        drive = raw_drive - 0.12 * (x[t] ** 3) / tau_c
        z_next = z[t] + dt_s * (inv_te2 * drive - 2.0 * inv_te * z[t] - inv_te2 * y[t]) + noise[t]
        y_next = y[t] + dt_s * z[t]
        x_next = np.tanh(0.8 * (x[t] + dt_s * y[t])) / 0.8
        z[t + 1] = float(np.clip(z_next, -5000.0, 5000.0))
        y[t + 1] = float(np.clip(y_next, -80.0, 80.0))
        x[t + 1] = x_next
    return np.arange(n_t) * dt_s, x, alpha_sched


def plot_poles_and_phase(
    poles_by_alpha: Dict[float, np.ndarray],
    alpha_vals: np.ndarray,
    tau_e_vals: np.ndarray,
    max_re_te: np.ndarray,
    freq_te: np.ndarray,
    speed_vals: np.ndarray,
    max_re_spd: np.ndarray,
    jac_max_re: np.ndarray,
) -> plt.Figure:
    """Plot complex-plane poles, (tau_e, alpha) and (speed, alpha) diagrams, and TVB Jacobian map."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), constrained_layout=True)

    colors = plt.cm.viridis(np.linspace(0.15, 0.92, len(poles_by_alpha)))
    for col, (al, poles) in zip(colors, poles_by_alpha.items()):
        axes[0, 0].scatter(poles.real, poles.imag / (2.0 * np.pi), s=28, color=col, alpha=0.85, label=f"α={al:.2f}")
    axes[0, 0].axvline(0.0, color="#c53030", ls="--", lw=1.4)
    axes[0, 0].set_title("SGM Eigenmode Poles (Delayed Quasi-Polynomial)")
    axes[0, 0].set_xlabel(r"Growth rate Re($s$) (s$^{-1}$)")
    axes[0, 0].set_ylabel("Frequency Im($s$)/2π (Hz)")
    axes[0, 0].legend(fontsize=8, loc="upper left")

    ext_te = [alpha_vals[0], alpha_vals[-1], tau_e_vals[0] * 1e3, tau_e_vals[-1] * 1e3]
    im1 = axes[0, 1].imshow(max_re_te, origin="lower", aspect="auto", extent=ext_te, cmap="RdBu_r", vmin=-30, vmax=30)
    axes[0, 1].contour(alpha_vals, tau_e_vals * 1e3, max_re_te, levels=[0.0], colors="k", linewidths=1.8)
    # Overlay emergent pole frequency (Hz) from freq_te to distinguish 0 Hz DC vs. oscillatory regions
    cs_f = axes[0, 1].contour(
        alpha_vals, tau_e_vals * 1e3, freq_te, levels=[2.0, 5.0, 8.0], colors="white", linestyles="--", linewidths=1.0
    )
    axes[0, 1].clabel(cs_f, inline=True, fmt="%.0f Hz", fontsize=7.8, colors="white")
    axes[0, 1].set_title(r"Stability & Pole Freq: $(\alpha, \tau_e)$ — $\mu_{\mathrm{dom}}$")
    axes[0, 1].set_xlabel(r"Macroscopic gain $\alpha$")
    axes[0, 1].set_ylabel(r"$\tau_e$ (ms)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    ext_sp = [alpha_vals[0], alpha_vals[-1], speed_vals[0], speed_vals[-1]]
    im2 = axes[1, 0].imshow(max_re_spd, origin="lower", aspect="auto", extent=ext_sp, cmap="RdBu_r", vmin=-30, vmax=30)
    axes[1, 0].contour(alpha_vals, speed_vals, max_re_spd, levels=[0.0], colors="k", linewidths=1.8)
    axes[1, 0].set_title(r"Delay Stability: $(\alpha, v)$ — $\mu_{\mathrm{dom}}$ Real-Pole (0 Hz)")
    axes[1, 0].set_xlabel(r"Macroscopic gain $\alpha$")
    axes[1, 0].set_ylabel("Conduction speed $v$ (m/s)")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.046)

    im3 = axes[1, 1].imshow(jac_max_re, origin="lower", aspect="auto", extent=ext_te, cmap="RdBu_r", vmin=-30, vmax=30)
    axes[1, 1].contour(
        np.linspace(alpha_vals[0], alpha_vals[-1], jac_max_re.shape[1]),
        np.linspace(tau_e_vals[0] * 1e3, tau_e_vals[-1] * 1e3, jac_max_re.shape[0]),
        jac_max_re,
        levels=[0.0],
        colors="k",
        linewidths=1.8,
    )
    axes[1, 1].set_title(r"TVB 3rd-Order Jacobian (Zero-Delay Limit) max Re($\lambda$)")
    axes[1, 1].set_xlabel(r"Macroscopic gain $\alpha$")
    axes[1, 1].set_ylabel(r"$\tau_e$ (ms)")
    fig.colorbar(im3, ax=axes[1, 1], fraction=0.046)

    fig.suptitle(
        "Verma et al. (2023) — Analytical SGM Stability & TVB Jacobian Bounds",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_spectrum_and_sweep(
    freqs_hz: np.ndarray,
    psd_macro: np.ndarray,
    psd_full: np.ndarray,
    alpha_sweep: np.ndarray,
    tau_e_sweep: np.ndarray,
    growth_mat: np.ndarray,
    peak_mat: np.ndarray,
    t_dyn: np.ndarray,
    x_dyn: np.ndarray,
    alpha_dyn: np.ndarray,
) -> plt.Figure:
    """Plot emergent alpha spectrum, TVB nb.sweep growth map, and dynamic tracking."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), constrained_layout=True)

    p1 = psd_macro / np.maximum(psd_macro.max(), 1e-18)
    p2 = psd_full / np.maximum(psd_full.max(), 1e-18)
    axes[0].plot(freqs_hz, p1, color="#2b6cb0", lw=2.0, label="Macroscopic only (no local osc.)")
    axes[0].plot(freqs_hz, p2, color="#c05621", lw=2.0, ls="--", label="Full SGM (macro + local E/I)")
    axes[0].axvspan(8.0, 12.0, color="#ecc94b", alpha=0.18, label="Alpha band (8–12 Hz)")
    axes[0].set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("Normalized power")
    axes[0].set_title("Emergent Alpha Resonance")
    axes[0].legend(fontsize=8)

    ext = [alpha_sweep[0], alpha_sweep[-1], tau_e_sweep[0] * 1e3, tau_e_sweep[-1] * 1e3]
    im = axes[1].imshow(growth_mat, origin="lower", aspect="auto", extent=ext, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].set_title(r"TVB nb.sweep Growth Ratio $\log_{10}(\mathrm{RMS}_2/\mathrm{RMS}_1)$")
    axes[1].set_xlabel(r"Macroscopic gain $\alpha$")
    axes[1].set_ylabel(r"$\tau_e$ (ms)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    axes[1].text(
        0.04,
        0.92,
        f"median peak: {np.median(peak_mat):.1f} Hz",
        transform=axes[1].transAxes,
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    ax_r = axes[2].twinx()
    l1, = axes[2].plot(t_dyn, x_dyn, color="#1a202c", lw=0.9, label="Mode activity $x(t)$")
    l2, = ax_r.plot(t_dyn, alpha_dyn, color="#c53030", lw=1.8, ls="--", label=r"Gain $\alpha(t)$")
    axes[2].set_title(r"Dynamic DC Saturation Across $\alpha_c \approx 1.01$ ($\mu_{\mathrm{dom}}$)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Mode amplitude")
    ax_r.set_ylabel(r"Gain $\alpha(t)$", color="#c53030")
    axes[2].legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8, loc="upper left", frameon=True)

    fig.suptitle(
        "Verma et al. (2023) — Emergent Alpha, Time-Domain Sweep & Dynamic Tracking",
        fontsize=12,
        fontweight="bold",
    )
    return fig
