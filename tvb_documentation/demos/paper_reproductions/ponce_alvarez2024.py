# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
"""Ponce-Alvarez & Deco (2024) Hopf whole-brain model & linear approximation helpers.

Reference:
    Ponce-Alvarez, A., & Deco, G. (2024). The Hopf whole-brain model and its linear
    approximation. Scientific Reports, 14, 2615.
    https://doi.org/10.1038/s41598-024-53105-0
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import linalg, signal

from tvb.analyzers import control, fcd, waves
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference


def prepare_hopf_connectome(dk68: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Symmetrize and max-normalize SC matrix (Methods p. 10) with Euclidean distances."""
    w_raw = np.asarray(dk68["weights_raw"], dtype=np.float64)
    c_mat = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(c_mat, 0.0)
    c_max = float(np.max(c_mat))
    c_norm = c_mat / c_max if c_max > 0.0 else c_mat
    centres = np.asarray(dk68["centres"], dtype=np.float64)
    dist_mm = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    np.fill_diagonal(dist_mm, 0.0)
    return {"C": c_norm, "strength": c_norm.sum(axis=1), "dist_mm": dist_mm, "centres": centres}


def build_hopf_jacobian(
    c_mat: np.ndarray, a_vec: np.ndarray, omega_vec: np.ndarray, g: float
) -> np.ndarray:
    """Assemble ``2N x 2N`` Jacobian ``A`` of Eq. (12) in seconds⁻¹.

    Note: Eqs. (2)–(3) give ``A_xy = -diag(omega)`` and ``A_yx = +diag(omega)``.
    """
    strength = np.asarray(c_mat, dtype=np.float64).sum(axis=1)
    a_xx = np.diag(a_vec - float(g) * strength) + float(g) * c_mat
    a_xy = -np.diag(omega_vec)
    return np.block([[a_xx, a_xy], [-a_xy, a_xx]])


def linear_cross_spectrum(
    a_mat: np.ndarray, freqs_hz: np.ndarray, sigma: float = 0.01
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate analytical PSDs ``(F, 2N)`` and cross-spectrum ``psi`` (Eqs. 21–22)."""
    n2 = a_mat.shape[0]
    eye = np.eye(n2, dtype=np.complex128)
    q_scale = float(sigma) ** 2
    psd = np.empty((len(freqs_hz), n2), dtype=np.float64)
    psi_sum = np.zeros((n2, n2), dtype=np.complex128)
    for idx, f in enumerate(freqs_hz):
        u_inv = np.linalg.inv(a_mat + 1j * 2.0 * np.pi * float(f) * eye)
        psi_f = q_scale * (u_inv @ u_inv.conj().T)
        psd[idx] = np.real(np.diag(psi_f))
        psi_sum += psi_f
    return psd, psi_sum / float(len(freqs_hz))


def delayed_linear_statistics(
    c_mat: np.ndarray,
    delays_s: np.ndarray,
    a_vec: np.ndarray,
    omega_vec: np.ndarray,
    g: float,
    sigma: float,
    freqs_hz: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Evaluate Fourier-space delay-coupled Hopf linear approximation (Eqs. 25–28)."""
    n = c_mat.shape[0]
    strength = c_mat.sum(axis=1)
    b_xx = np.diag(a_vec - float(g) * strength)
    b_xy = -np.diag(omega_vec)
    b_mat = np.block([[b_xx, b_xy], [-b_xy, b_xx]])
    z_zero = np.zeros_like(c_mat)
    c_blk = np.block([[c_mat, z_zero], [z_zero, c_mat]])
    d_blk = np.block([[delays_s, z_zero], [z_zero, delays_s]])
    eye = np.eye(2 * n, dtype=np.complex128)
    q_scale = float(sigma) ** 2
    psd_x = np.empty((len(freqs_hz), n), dtype=np.float64)
    psi_x_all = np.empty((len(freqs_hz), n, n), dtype=np.float64)
    for idx, f in enumerate(freqs_hz):
        om = 2.0 * np.pi * float(f)
        m_mat = b_mat + float(g) * c_blk * np.exp(1j * om * d_blk) + 1j * om * eye
        u_inv = np.linalg.inv(m_mat)
        psi_f = q_scale * (u_inv @ u_inv.conj().T)
        psi_re = np.real(psi_f[:n, :n])
        psd_x[idx] = np.diag(psi_re)
        psi_x_all[idx] = psi_re
    cov_xx = 2.0 * np.trapezoid(psi_x_all, freqs_hz, axis=0)
    return {"cov_xx": cov_xx, "psd_x": psd_x, "freqs_hz": freqs_hz}


def build_suphopf_mosaic(
    c_mat: np.ndarray,
    a_vec: np.ndarray,
    omega_vec: np.ndarray,
    g: float,
    sigma: float,
    *,
    lengths_mm: np.ndarray | None = None,
    cv_m_s: float = 1000.0,
    dt_ms: float = 5.0,
    tavg_period_ms: float = 20.0,
    seed: int = 42,
) -> Tuple[NetworkSet, models.SupHopf]:
    """Construct TVB ``SupHopf`` mosaic scaled to ms units matching Paper Eqs. (6)/(23).

    Rate scaling: ``a_tvb = a_s * 1e-3``, ``omega_tvb = omega_s * 1e-3``, ``g_tvb = g_s * 1e-3``,
    and ``nsig_tvb = 0.5 * sigma^2 * 1e-3`` (because TVB uses ``sqrt(2 * nsig * dt) * xi``).
    """
    n = c_mat.shape[0]
    len_mat = np.zeros_like(c_mat) if lengths_mm is None else np.asarray(lengths_mm, dtype=np.float64)
    model = models.SupHopf(
        a=np.asarray(a_vec) * 1e-3,
        omega=np.asarray(omega_vec) * 1e-3,
        variables_of_interest=("x", "y"),
    )
    nsig = np.full((2, n), 0.5 * (float(sigma) ** 2) * 1e-3, dtype=np.float64)
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=float(dt_ms), noise=integrators.noise.Additive(nsig=nsig, noise_seed=int(seed))
        ),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=float(tavg_period_ms))],
    )
    sn.projections = [
        intra(sn, "x", "x", weights=c_mat, lengths=len_mat, cv=float(cv_m_s), coupling=Difference(a=float(g) * 1e-3)),
        intra(sn, "y", "y", weights=c_mat, lengths=len_mat, cv=float(cv_m_s), coupling=Difference(a=float(g) * 1e-3)),
    ]
    return NetworkSet(subnets=[sn]).configure(), model


def run_suphopf_sim(
    c_mat: np.ndarray,
    a_vec: np.ndarray,
    omega_vec: np.ndarray,
    g: float,
    sigma: float,
    *,
    sim_len_ms: float = 400000.0,
    burn_in_ms: float = 15000.0,
    lengths_mm: np.ndarray | None = None,
    cv_m_s: float = 1000.0,
    dt_ms: float = 5.0,
    tavg_period_ms: float = 20.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Run stochastic TVB ``SupHopf`` simulation and return post-burn-in ``x(t), y(t)``."""
    net, _ = build_suphopf_mosaic(
        c_mat, a_vec, omega_vec, g, sigma,
        lengths_mm=lengths_mm, cv_m_s=cv_m_s, dt_ms=dt_ms, tavg_period_ms=tavg_period_ms, seed=seed,
    )
    n = c_mat.shape[0]
    sim = Simulator(nets=net, simulation_length=float(sim_len_ms), backend="cpp").configure()
    sim.run(initial_conditions=[np.zeros((2, n, 1), dtype=np.float32)])
    t_ms, y = sim.local_results["ctx"][0]
    keep = t_ms >= float(burn_in_ms)
    return {
        "t_s": np.asarray(t_ms[keep], dtype=np.float64) / 1000.0,
        "x": np.asarray(y[keep, 0, :, 0], dtype=np.float64),
        "y": np.asarray(y[keep, 1, :, 0], dtype=np.float64),
        "fs_hz": 1000.0 / float(tavg_period_ms),
        "backend": sim.backend,
    }


def cov_to_fc(cov: np.ndarray) -> np.ndarray:
    """Convert covariance matrix to Pearson correlation (FC) matrix."""
    d = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return np.clip(cov / np.outer(d, d), -1.0, 1.0)


def compute_stability_map(
    c_mat: np.ndarray,
    g_norm_vals: np.ndarray,
    a0_vals: np.ndarray,
    *,
    da: float = 0.2,
    omega0: float = 2.0 * np.pi,
    domega: float = 0.2 * np.pi,
    seed: int = 7,
) -> Dict[str, np.ndarray]:
    """Evaluate origin stability ``max Re(λ)`` and positive-``a`` fraction (Fig. 2)."""
    rng = np.random.default_rng(seed)
    n = c_mat.shape[0]
    c_norm2 = float(np.linalg.norm(c_mat, ord=2))
    z_a = rng.standard_normal(n)
    w_vec = omega0 + domega * rng.standard_normal(n)
    max_re = np.empty((len(a0_vals), len(g_norm_vals)), dtype=np.float64)
    pos_frac = np.empty((len(a0_vals), len(g_norm_vals)), dtype=np.float64)
    for ia, a0 in enumerate(a0_vals):
        a_vec = float(a0) + da * z_a
        frac = float(np.mean(a_vec > 0.0))
        for ig, gn in enumerate(g_norm_vals):
            g_val = float(gn) * c_norm2
            j_mat = build_hopf_jacobian(c_mat, a_vec, w_vec, g_val)
            max_re[ia, ig] = float(np.max(np.real(np.linalg.eigvals(j_mat))))
            pos_frac[ia, ig] = frac
    return {"max_re": max_re, "pos_frac": pos_frac, "g_norm": g_norm_vals, "a0": a0_vals}


def fast_hopf_cov_eq17(
    c_mat: np.ndarray, a_vec: np.ndarray, omega_vec: np.ndarray, g: float, sigma: float = 1.0, tau_s: float = 0.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve complex ``N x N`` Lyapunov Eq. (17) in exact equivalence to ``2N x 2N`` real form."""
    strength = np.asarray(c_mat, dtype=np.float64).sum(axis=1)
    a_c = np.diag(a_vec - float(g) * strength + 1j * omega_vec) + float(g) * c_mat
    ev, vecs = np.linalg.eig(a_c)
    if np.max(np.real(ev)) >= -1e-4:
        return np.array([[np.nan]]), np.array([[np.nan]])
    v_inv = np.linalg.inv(vecs)
    q_t = 2.0 * (float(sigma) ** 2) * (v_inv @ v_inv.conj().T)
    m_mat = -q_t / (ev[:, None] + np.conj(ev)[None, :])
    cov_z = vecs @ m_mat @ vecs.conj().T
    cov_xx = 0.5 * np.real(cov_z)
    if tau_s == 0.0:
        return cov_xx, cov_xx
    exp_a = vecs @ (np.exp(ev * float(tau_s))[:, None] * v_inv)
    return cov_xx, 0.5 * np.real(exp_a @ cov_z)


def fit_gec_lyapunov(
    c_init: np.ndarray,
    target_fc: np.ndarray,
    target_lag_fc: np.ndarray,
    a_vec: np.ndarray,
    omega_vec: np.ndarray,
    *,
    g: float = 3.0,
    tau_s: float = 0.15,
    n_iter: int = 35,
    lr: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Infer directed effective connectivity (GEC) from zero- and lagged FC via Eq. (17)."""
    c_eff = np.array(c_init, dtype=np.float64, copy=True)
    np.fill_diagonal(c_eff, 0.0)
    mask = c_init > 1e-6
    errors = np.empty(n_iter, dtype=np.float64)
    for it in range(n_iter):
        cov0, cov_lag = fast_hopf_cov_eq17(c_eff, a_vec, omega_vec, g, sigma=1.0, tau_s=tau_s)
        if np.isnan(cov0[0, 0]):
            errors[it:] = errors[max(0, it - 1)] if it > 0 else 1.0
            break
        fc_mod = cov_to_fc(cov0)
        sd = np.sqrt(np.maximum(np.diag(cov0), 1e-18))
        lag_fc_mod = cov_lag / np.outer(sd, sd)
        err0 = target_fc - fc_mod
        err_l = target_lag_fc - lag_fc_mod
        errors[it] = float(np.sqrt(np.mean(err0 ** 2) + np.mean(err_l ** 2)))
        step = lr * (0.5 * err0 + 0.5 * err_l)
        c_eff = np.where(mask, np.clip(c_eff + step, 0.0, 2.0), 0.0)
        np.fill_diagonal(c_eff, 0.0)
    return c_eff, errors


def _single_node_trace(a: float, omega: float, sigma: float, t_max: float = 12.0, dt: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_t = int(t_max / dt)
    t = np.arange(n_t) * dt
    rng = np.random.default_rng(1)
    x = np.zeros(n_t)
    y = np.zeros(n_t)
    x[0], y[0] = 0.85, 0.0

    def _drift(xv: float, yv: float) -> Tuple[float, float]:
        r2 = xv * xv + yv * yv
        return (a - r2) * xv - omega * yv, (a - r2) * yv + omega * xv

    sqrt_dt = np.sqrt(dt)
    for k in range(n_t - 1):
        xk, yk = float(x[k]), float(y[k])
        k1x, k1y = _drift(xk, yk)
        k2x, k2y = _drift(xk + 0.5 * dt * k1x, yk + 0.5 * dt * k1y)
        k3x, k3y = _drift(xk + 0.5 * dt * k2x, yk + 0.5 * dt * k2y)
        k4x, k4y = _drift(xk + dt * k3x, yk + dt * k3y)
        dx = (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        dy = (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        if sigma > 0.0:
            dx += sigma * sqrt_dt * rng.standard_normal()
            dy += sigma * sqrt_dt * rng.standard_normal()
        x[k + 1] = xk + dx
        y[k + 1] = yk + dy
    return t, x, y


def plot_fig1_single_and_network(sim_net: Dict[str, object]) -> plt.Figure:
    """Plot Hopf normal-form flow, damped vs limit-cycle orbits, and 5-node network trace."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
    r = np.linspace(0.0, 1.3, 200)
    axes[0].plot(r, -0.5 * r - r ** 3, color="#2980b9", lw=2.0, label="a = -0.5")
    axes[0].plot(r, 0.5 * r - r ** 3, color="#c0392b", lw=2.0, label="a = +0.5")
    axes[0].axhline(0.0, color="k", lw=0.8, ls="--")
    axes[0].set_xlabel("Amplitude r")
    axes[0].set_ylabel(r"$\dot{r} = a r - r^3$")
    axes[0].set_title("Fig. 1A — Supercritical Bifurcation")
    axes[0].legend(frameon=False)

    t, xd, yd = _single_node_trace(-0.5, 6.0, 0.0)
    _, xn, yn = _single_node_trace(-0.5, 6.0, 0.25)
    axes[1].plot(xd, yd, color="#2980b9", lw=1.6, label="det")
    axes[1].plot(xn, yn, color="#7fb3d5", lw=0.8, alpha=0.8, label="noisy")
    axes[1].set_title("Fig. 1B — Focus (a = -0.5)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal", adjustable="datalim")
    axes[1].legend(frameon=False, fontsize=8)

    _, xl, yl = _single_node_trace(0.5, 6.0, 0.0)
    axes[2].plot(xl, yl, color="#c0392b", lw=1.8)
    axes[2].plot(xl[0], yl[0], "ko", ms=4)
    axes[2].set_title("Fig. 1C — Limit Cycle (a = +0.5)")
    axes[2].set_xlabel("x")
    axes[2].set_aspect("equal", adjustable="datalim")

    t_n = sim_net["t_s"][:400] - sim_net["t_s"][0]
    for j in range(5):
        axes[3].plot(t_n, sim_net["x"][:400, j] + 0.015 * j, lw=1.0)
    axes[3].set_title("Fig. 1E — 5 Coupled Network Nodes")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("x (offset)")
    fig.suptitle("Ponce-Alvarez & Deco (2024) Fig. 1 — Hopf Single-Node & Network Dynamics", fontweight="bold")
    return fig


def plot_fig2_stability(stab: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot linear stability phase diagram of the heterogeneous origin (Fig. 2)."""
    max_re = stab["max_re"]
    pos_frac = stab["pos_frac"]
    regime = np.where(max_re >= 0.0, 2.0, np.where(pos_frac > 0.0, 1.0, 0.0))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    cmap = plt.matplotlib.colors.ListedColormap(["#2c6fb2", "#9ecae1", "#999999"])
    extent = [np.log10(stab["g_norm"][0]), np.log10(stab["g_norm"][-1]), stab["a0"][0], stab["a0"][-1]]
    axes[0].imshow(regime, cmap=cmap, vmin=0, vmax=2, origin="lower", aspect="auto", extent=extent)
    axes[0].set_xlabel(r"$\log_{10}(g / \|C\|_2)$")
    axes[0].set_ylabel(r"Mean bifurcation $a_0$ (s$^{-1}$)")
    axes[0].set_title("Fig. 2A — Stability (Blue: a<0, Lt Blue: some a>0, Grey: unstable)")

    a0_vals = stab["a0"]
    stable_hi = max_re[:, -1] < 0.0
    axes[1].plot(a0_vals, pos_frac[:, -1], "o-", color="#2c3e50", lw=2.0, label=r"Fraction $a_j > 0$")
    if np.any(stable_hi) and not np.all(stable_hi):
        # Last stable a_0 at highest coupling g / ||C||_2 marks the origin stability boundary
        last_ok = int(np.flatnonzero(stable_hi)[-1])
        a_crit = 0.5 * (float(a0_vals[last_ok]) + float(a0_vals[min(last_ok + 1, len(a0_vals) - 1)]))
        axes[1].axvline(a_crit, color="#c0392b", ls="--", lw=1.4, label=rf"Stability boundary ($a_0 \approx {a_crit:.2f}$)")
        axes[1].axvspan(float(a0_vals[0]), a_crit, color="#9ecae1", alpha=0.25, label="Origin stable")
    axes[1].set_xlabel(r"Mean bifurcation $a_0$ (s$^{-1}$)")
    axes[1].set_ylabel(r"Fraction with $a_j > 0$")
    axes[1].set_title(r"Fig. 2B — Positive-$a_j$ Fraction & Stability Boundary")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[1].grid(alpha=0.25)
    fig.suptitle("Ponce-Alvarez & Deco (2024) Fig. 2 — Linear Stability of the Origin", fontweight="bold")
    return fig


def plot_fig3_linear_vs_sim(
    cov_lin: np.ndarray,
    cov_sim: np.ndarray,
    lags_s: np.ndarray,
    ac_lin: np.ndarray,
    ac_sim: np.ndarray,
    freqs_hz: np.ndarray,
    psd_lin: np.ndarray,
    psd_sim: np.ndarray,
    acc_re: np.ndarray,
    acc_r2: np.ndarray,
    acc_err: np.ndarray,
) -> plt.Figure:
    """Plot Fig. 3 comparison: covariance, lagged autocovariance, PSDs, and accuracy vs Re(λ)."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
    iu_c = np.triu_indices(cov_lin.shape[0], k=1)
    d_lin, d_sim = np.diag(cov_lin), np.diag(cov_sim)
    o_lin, o_sim = cov_lin[iu_c], cov_sim[iu_c]
    r2_diag = float(np.corrcoef(d_lin, d_sim)[0, 1] ** 2)
    r2_off = float(np.corrcoef(o_lin, o_sim)[0, 1] ** 2)
    rel_e = float(np.linalg.norm(cov_sim - cov_lin) / np.linalg.norm(cov_lin))
    axes[0].scatter(o_lin, o_sim, s=8, alpha=0.45, color="#2980b9", label=f"Off-diag (R²={r2_off:.3f})")
    axes[0].scatter(d_lin, d_sim, s=16, alpha=0.85, color="#e74c3c", label=f"Diag var (R²={r2_diag:.3f})")
    lim = max(abs(cov_lin).max(), abs(cov_sim).max())
    axes[0].plot([-lim, lim], [-lim, lim], "k--", lw=1.2)
    axes[0].set_xlabel("Linear cov")
    axes[0].set_ylabel("Simulated cov")
    axes[0].set_title(f"Fig. 3A — off R²={r2_off:.3f}, diag={r2_diag:.3f}\nE={rel_e:.3f}")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")

    axes[1].plot(lags_s, ac_sim, "k-", lw=1.8, label="Sim")
    axes[1].plot(lags_s, ac_lin, "r--", lw=1.8, label="Lyapunov")
    axes[1].set_xlabel("Lag τ (s)")
    axes[1].set_ylabel("Autocovariance")
    axes[1].set_title("Fig. 3B — Lagged Covariance")
    axes[1].legend(frameon=False)

    for j in range(min(4, psd_lin.shape[1])):
        axes[2].plot(freqs_hz, psd_sim[:, j], lw=1.0, alpha=0.7)
        axes[2].plot(freqs_hz, psd_lin[:, j], "k--", lw=0.9, alpha=0.6)
    axes[2].set_xlabel("Frequency (Hz)")
    axes[2].set_ylabel("PSD")
    axes[2].set_title("Fig. 3D — Node PSDs (dashed: linear)")

    ax_t = axes[3].twinx()
    l1 = axes[3].plot(acc_re, acc_r2, "o-", color="#1f77b4", lw=1.8, label="Off-diag R²")
    l2 = ax_t.plot(acc_re, acc_err, "s--", color="#d62728", lw=1.6, label="Error E")
    axes[3].set_xlabel(r"Leading $\mathrm{Re}(\lambda_{\max})$ (s$^{-1}$)")
    axes[3].set_ylabel("Off-diag R²", color="#1f77b4")
    ax_t.set_ylabel("Frobenius error E", color="#d62728")
    axes[3].set_title("Fig. 3F — Accuracy vs. Stability")
    lines = l1 + l2
    axes[3].legend(lines, [ln.get_label() for ln in lines], frameon=False, loc="best", fontsize=8)
    fig.suptitle("Ponce-Alvarez & Deco (2024) Fig. 3 — Analytical Linear Approximation vs. TVB SupHopf", fontweight="bold")
    return fig


def plot_fig4_delayed(
    delays_s: np.ndarray,
    freqs_hz: np.ndarray,
    psd_lin: np.ndarray,
    psd_sim: np.ndarray,
    cov_lin: np.ndarray,
    cov_sim: np.ndarray,
) -> plt.Figure:
    """Plot delay-coupled PSDs, delay distribution, and covariance match (Fig. 4)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    iu = np.triu_indices(delays_s.shape[0], k=1)
    axes[0].hist(delays_s[iu], bins=25, density=True, color="#7f8c8d", alpha=0.8)
    axes[0].set_xlabel("Transmission delay τ (s)")
    axes[0].set_ylabel("PDF")
    axes[0].set_title(f"Delay Distribution (mean={delays_s[iu].mean():.2f} s)")

    for j in range(min(4, psd_lin.shape[1])):
        axes[1].plot(freqs_hz, psd_sim[:, j], lw=1.0, alpha=0.75)
        axes[1].plot(freqs_hz, psd_lin[:, j], "k--", lw=0.9, alpha=0.65)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD")
    axes[1].set_title("Fig. 4A — Delayed PSDs (dashed: Eq. 27)")

    iu_c = np.triu_indices(cov_lin.shape[0], k=1)
    d_lin, d_sim = np.diag(cov_lin), np.diag(cov_sim)
    o_lin, o_sim = cov_lin[iu_c], cov_sim[iu_c]
    r2_diag = float(np.corrcoef(d_lin, d_sim)[0, 1] ** 2)
    r2_off = float(np.corrcoef(o_lin, o_sim)[0, 1] ** 2)
    axes[2].scatter(o_lin, o_sim, s=8, alpha=0.45, color="#c0392b", label=f"Off-diag (R²={r2_off:.3f})")
    axes[2].scatter(d_lin, d_sim, s=16, alpha=0.85, color="#2c3e50", label=f"Diag var (R²={r2_diag:.3f})")
    lim = max(abs(cov_lin).max(), abs(cov_sim).max())
    axes[2].plot([-lim, lim], [-lim, lim], "k--", lw=1.2)
    axes[2].set_xlabel("Delayed linear cov (Eq. 28)")
    axes[2].set_ylabel("TVB delayed SupHopf cov")
    axes[2].set_title(f"Fig. 4B — off R²={r2_off:.3f}, diag={r2_diag:.3f}")
    axes[2].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("Ponce-Alvarez & Deco (2024) Fig. 4 — Delay-Coupled Linear Approximation", fontweight="bold")
    return fig


def plot_fig5_and_gec(
    g_norm_vals: np.ndarray,
    a0_vals: np.ndarray,
    fc_corr_map: np.ndarray,
    gec_errs: np.ndarray,
    c_gec: np.ndarray,
    asym_sc: float,
    asym_gec: float,
    fcd_mat: np.ndarray,
) -> plt.Figure:
    """Plot parameter-space FC fit (Fig. 5), GEC convergence, asymmetry, and SW-FCD."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
    extent = [np.log10(g_norm_vals[0]), np.log10(g_norm_vals[-1]), a0_vals[0], a0_vals[-1]]
    cmap_fc = plt.cm.viridis.copy()
    cmap_fc.set_bad(color="#d9d9d9")
    im0 = axes[0].imshow(
        np.ma.masked_invalid(fc_corr_map), cmap=cmap_fc, origin="lower", aspect="auto", extent=extent
    )
    axes[0].set_xlabel(r"$\log_{10}(g / \|C\|_2)$")
    axes[0].set_ylabel(r"$a_0$ (s$^{-1}$)")
    axes[0].set_title("Fig. 5 — FC Fit Landscape (grey: unstable)")
    fig.colorbar(im0, ax=axes[0], shrink=0.78)

    axes[1].plot(gec_errs, color="#2980b9", lw=2.0)
    axes[1].set_xlabel("GEC iteration")
    axes[1].set_ylabel("FC + lagged-FC RMSE")
    axes[1].set_title("GEC Fitting Convergence")

    im2 = axes[2].imshow(c_gec - c_gec.T, cmap="RdBu_r", origin="lower")
    axes[2].set_title(f"GEC Asymmetry\nTRA: SC={asym_sc:.4f} vs GEC={asym_gec:.4f}")
    fig.colorbar(im2, ax=axes[2], shrink=0.78)

    im3 = axes[3].imshow(fcd_mat, cmap="jet", vmin=0.0, vmax=0.8, origin="lower")
    axes[3].set_xlabel("Window")
    axes[3].set_ylabel("Window")
    axes[3].set_title("SW-FCD (tvb.analyzers.fcd)")
    fig.colorbar(im3, ax=axes[3], shrink=0.78)
    fig.suptitle("Ponce-Alvarez & Deco (2024) Fig. 5 + Directed GEC & Stage 1 Analyzers", fontweight="bold")
    return fig
