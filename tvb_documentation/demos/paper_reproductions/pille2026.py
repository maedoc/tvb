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
"""Pille et al. (2026) TVB-Optim parity demos using native TVB C++ APIs.

Reference:
    Pille, M., Martin, L., Richter, E., Perdikis, D., Schirner, M., & Ritter, P.
    (2026). Fast and easy whole-brain network model parameter estimation with
    automatic differentiation. Communications AI & Computing, 1:28.
    https://doi.org/10.1038/s44488-026-00026-8
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.gridspec import GridSpec
from scipy import signal, stats

from tvb.analyzers import fcd as fcd_analyzer
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import (
    backend,
    coupling as tvb_coupling,
    integrators,
    models,
    monitors,
    noise,
    simulator as tvb_sim,
)
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.fit import (
    AdaBeliefOptimizer,
    AdamWOptimizer,
    CustomTarget,
    FeatureTarget,
    FitParameter,
    FitProblem,
    PSDPearsonTarget,
    RMSPropOptimizer,
    SigmoidBox,
    Softplus,
    TrajectoryTarget,
    adiabatic_scan,
    analyze_identifiability,
    maximum_lyapunov_exponent,
    sample_parameter_space,
    simulate,
)
from tvb.simulator.mosaic import (
    Difference,
    Linear,
    NetworkSet,
    SigmoidalJansenRit,
    Simulator,
    Subnetwork,
    intra,
)


class ReducedWongWangExpr(models.Model):
    """Single-population Reduced Wong-Wang model with L'Hopital-guarded transfer function.

    Eliminates the 0/0 singularity at ``a * x - b = 0`` in float32 C++ sweeps and
    adjoint backpropagation while matching ``models.ReducedWongWang`` everywhere else.
    """

    w = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=2.0))
    I_o = NArray(default=np.array([0.32]), domain=Range(lo=0.0, hi=1.0))
    J_N = NArray(default=np.array([0.2609]), domain=Range(lo=0.0, hi=1.0))
    tau_s = NArray(default=np.array([100.0]), domain=Range(lo=10.0, hi=200.0))

    state_variable_range = Final(default={"S": np.array([0.0, 1.0])})
    state_variable_boundaries = Final(default={"S": np.array([0.0, 1.0])})
    variables_of_interest = TraitList(of=str, default=("S",), choices=("S",))
    state_variables = ("S",)
    _nvar = 1
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_s",)
    parameter_names = ("w", "I_o", "J_N", "tau_s")
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("x_e", "w * J_N * S + I_o + J_N * c_s"),
            ("u_e", "0.270 * x_e - 0.108"),
            ("h_e", "where(abs(u_e) < 1e-4, 1.0 / 154.0 + 0.5 * u_e, u_e / (1.0 - exp(-154.0 * u_e)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S": "-S / tau_s + (1.0 - S) * 0.641 * h_e",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        s = state_variables[0]
        c_s = coupling[0]
        u = 0.270 * (self.w * self.J_N * s + self.I_o + self.J_N * c_s) - 0.108
        h = np.where(np.abs(u) < 1e-4, 1.0 / 154.0 + 0.5 * u, u / (1.0 - np.exp(-154.0 * u)))
        return np.array([-s / self.tau_s + (1.0 - s) * 0.641 * h])


class ReducedWongWangEIBExpr(models.Model):
    """Two-population Reduced Wong-Wang model with dual LRE/FFI coupling channels.

    Matches Pille et al. (2026) Supplementary S1.2 / ``EI_Tuning.ipynb`` as a
    compiled C++ ``ExprVm`` model for 14,028-parameter connectome optimization.
    """

    J_i = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=20.0))
    w_p = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=5.0))
    I_o = NArray(default=np.array([0.382]), domain=Range(lo=0.0, hi=2.0))
    lamda = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=5.0))

    state_variable_range = Final(
        default={"S_e": np.array([0.0, 1.0]), "S_i": np.array([0.0, 1.0])}
    )
    state_variable_boundaries = Final(
        default={"S_e": np.array([0.0, 1.0]), "S_i": np.array([0.0, 1.0])}
    )
    variables_of_interest = TraitList(
        of=str, default=("S_e", "S_i"), choices=("S_e", "S_i")
    )
    state_variables = ("S_e", "S_i")
    _nvar = 2
    cvar = np.array([0, 0], dtype=np.int32)
    coupling_terms = ("c_lre", "c_ffi")
    parameter_names = ("J_i", "w_p", "I_o", "lamda")
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("x_e", "I_o + w_p * 0.15 * S_e + 0.15 * c_lre - J_i * S_i"),
            ("x_i", "0.7 * I_o + 0.15 * S_e + lamda * 0.15 * c_ffi - S_i"),
            ("y_e", "310.0 * x_e - 125.0"),
            ("y_i", "615.0 * x_i - 177.0"),
            ("r_e", "where(abs(y_e) < 1e-4, 1.0 / 0.16 + 0.5 * y_e, y_e / (1.0 - exp(-0.16 * y_e)))"),
            ("r_i", "where(abs(y_i) < 1e-4, 1.0 / 0.087 + 0.5 * y_i, y_i / (1.0 - exp(-0.087 * y_i)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S_e": "-S_e / 100.0 + (1.0 - S_e) * 0.000641 * r_e",
            "S_i": "-S_i / 10.0 + 0.001 * r_i",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        s_e, s_i = state_variables[0], state_variables[1]
        c_lre, c_ffi = coupling[0], coupling[1]
        x_e = self.I_o + self.w_p * 0.15 * s_e + 0.15 * c_lre - self.J_i * s_i
        x_i = 0.7 * self.I_o + 0.15 * s_e + self.lamda * 0.15 * c_ffi - s_i
        y_e = 310.0 * x_e - 125.0
        y_i = 615.0 * x_i - 177.0
        r_e = np.where(np.abs(y_e) < 1e-4, 1.0 / 0.16 + 0.5 * y_e, y_e / (1.0 - np.exp(-0.16 * y_e)))
        r_i = np.where(np.abs(y_i) < 1e-4, 1.0 / 0.087 + 0.5 * y_i, y_i / (1.0 - np.exp(-0.087 * y_i)))
        return np.array([
            -s_e / 100.0 + (1.0 - s_e) * 0.000641 * r_e,
            -s_i / 10.0 + 0.001 * r_i,
        ])


# ---------------------------------------------------------------------------
# Shared utilities (FC, FCD, axial MNI glass-brain rendering)
# ---------------------------------------------------------------------------

def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return 0.0
    return float(stats.pearsonr(x[mask], y[mask]).statistic)


def _sweep_col(sw, key: str) -> np.ndarray:
    vals = np.asarray(sw.sweep_values, dtype=np.float64)
    col = list(sw.param_keys).index(key)
    return vals[:, col] if vals.ndim == 2 else vals


def _compute_fc(ts_tn: np.ndarray) -> np.ndarray:
    """Compute Pearson FC via Stage 1 ``tvb.analyzers.fcd.compute_fc``."""
    fc = fcd_analyzer.compute_fc(ts_tn, method="pearson", diag=1.0)
    return np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)


def _target_fcd_quantiles(
    data: Dict[str, object],
    n_tr_post: int,
    n_nodes: int,
    fcd_opts: Dict[str, object],
) -> np.ndarray:
    """Invert empirical FCD CDF to match ``FeatureTarget('fcd_wasserstein')`` length."""
    dummy = np.zeros((n_tr_post, 1, n_nodes, 1), dtype=np.float64)
    q_len = FeatureTarget("fcd_wasserstein", np.zeros(1), voi=0, options=fcd_opts).extract(dummy).size
    probs = np.linspace(0.5 / q_len, 1.0 - 0.5 / q_len, q_len)
    return np.interp(probs, data["fcd_cdf"], data["fcd_midpoints"])


def _compute_fcd(ts_tn: np.ndarray, win: int = 12, step: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window FCD via Stage 1 ``tvb.analyzers.fcd.compute_sw_fcd``."""
    if ts_tn.shape[0] < win + 2:
        return np.eye(2), np.array([0.0])
    fcd_mat, fcd_vals = fcd_analyzer.compute_sw_fcd(ts_tn, window_size=win, window_step=step)
    return np.nan_to_num(fcd_mat, nan=0.0), np.nan_to_num(fcd_vals, nan=0.0)


def _split_fc_matrix(target_fc: np.ndarray, est_fc: np.ndarray) -> np.ndarray:
    """Upper triangle = target FC, lower triangle = estimated FC (matching paper figs)."""
    out = np.triu(target_fc, k=1) + np.tril(est_fc, k=-1)
    np.fill_diagonal(out, np.nan)
    return out


def _plot_axial_glass_brain(
    ax: plt.Axes,
    data: Dict[str, object],
    roi_values: np.ndarray,
    *,
    cmap: str = "cividis_r",
    vmin: float | None = None,
    vmax: float | None = None,
    highlight_rois: Sequence[int] = (),
    title: str = "",
    cbar_label: str = "",
) -> None:
    """Render an axial MNI DK-84 glass-brain map using pure Matplotlib."""
    axial_roi = data["axial_roi"]
    axial_mask = data["axial_mask"]
    img = np.full(axial_roi.shape, np.nan, dtype=np.float64)
    valid = axial_roi >= 0
    img[valid] = np.asarray(roi_values, dtype=np.float64)[axial_roi[valid]]

    # Subtle gray brain outline contour
    ax.contourf(axial_mask.T, levels=[0.5, 1.5], colors=["#e5e7eb"], zorder=1)
    ax.contour(axial_mask.T, levels=[0.5], colors=["#6b7280"], linewidths=0.7, zorder=2)
    im = ax.imshow(
        img.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", zorder=3
    )
    if highlight_rois:
        hl = np.isin(axial_roi, list(highlight_rois))
        ax.imshow(np.where(hl.T, 1.0, np.nan), origin="lower", cmap="Greys", vmin=0.0, vmax=1.0, zorder=4)
    ax.text(0.06, 0.90, "L", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.text(0.90, 0.90, "R", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_edge in ax.spines.values():
        sp_edge.set_visible(False)
    ax.set_title(title, fontsize=10, pad=4)
    if cbar_label:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(cbar_label, fontsize=8.5)


def _plot_fcd_pdf_compare(
    ax: plt.Axes,
    sim_vals: np.ndarray,
    emp_mid: np.ndarray,
    emp_pdf: np.ndarray,
    emp_cdf: np.ndarray,
    title_prefix: str = "",
) -> float:
    grid = np.linspace(-1.0, 1.0, 120)
    if sim_vals.size > 3 and np.std(sim_vals) > 1e-6:
        sim_pdf = stats.gaussian_kde(sim_vals, bw_method=0.25)(grid)
        sim_cdf = np.cumsum(sim_pdf) / max(np.sum(sim_pdf), 1e-12)
    else:
        sim_pdf = np.zeros_like(grid)
        sim_cdf = np.zeros_like(grid)
    emp_cdf_g = np.interp(grid, emp_mid, emp_cdf)
    ks_val = float(np.max(np.abs(sim_cdf - emp_cdf_g)))
    ax.plot(grid, sim_pdf, lw=1.9, color="#1f2937", label="Estimated")
    ax.plot(emp_mid, emp_pdf, lw=1.7, ls="--", color="#374151", label="Target")
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel(r"PDF($\rho$)")
    ax.set_title(f"{title_prefix}FCD Distribution\nKS = {ks_val:.2f}", fontsize=9.8)
    ax.legend(fontsize=7.8, loc="upper left", frameon=False)
    ax.grid(alpha=0.25)
    return ks_val


# ---------------------------------------------------------------------------
# Figure 1 (Paper Figs. 8, 9, 10): Normative HCP-650 DK-84 dataset
# ---------------------------------------------------------------------------

def plot_normative_dataset(data: Dict[str, object]) -> plt.Figure:
    """Plot normative DK-84 SC, lengths, FC, FCD PDF, and MEG targets (Figs. 8–10)."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))

    im0 = axes[0, 0].imshow(data["sc"], cmap="cividis", vmin=0.0, vmax=0.5)
    axes[0, 0].set_title("a. Structural Connectivity (Fig. 8a)", fontsize=10.5)
    axes[0, 0].set_xlabel("Region")
    axes[0, 0].set_ylabel("Region")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, label="Weight [a.u.]")

    im1 = axes[0, 1].imshow(data["lengths"], cmap="cividis")
    axes[0, 1].set_title("b. Tract Lengths (Fig. 8b)", fontsize=10.5)
    axes[0, 1].set_xlabel("Region")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, label="Length [mm]")

    im2 = axes[0, 2].imshow(data["emp_fc"], cmap="cividis", vmin=0.0, vmax=0.9)
    axes[0, 2].set_title("c. Normative Resting-State FC (Fig. 9a)", fontsize=10.5)
    axes[0, 2].set_xlabel("Region")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, label="Correlation")

    axes[1, 0].plot(data["fcd_midpoints"], data["fcd_pdf"], lw=2.0, color="#1f3b73")
    axes[1, 0].fill_between(data["fcd_midpoints"], 0.0, data["fcd_pdf"], color="#3b82f6", alpha=0.2)
    axes[1, 0].set_xlim(-1.0, 1.0)
    axes[1, 0].set_xlabel(r"$\rho_P$")
    axes[1, 0].set_ylabel(r"PDF($\rho_P$)")
    axes[1, 0].set_title("d. Normative FCD Distribution (Fig. 9b)", fontsize=10.5)
    axes[1, 0].grid(alpha=0.25)

    _plot_axial_glass_brain(
        axes[1, 1], data, data["dist_from_vc"], cmap="cividis",
        highlight_rois=data["vc_indices"],
        title="e. Distance from Visual Cortex (Fig. 10a)",
        cbar_label="Length [mm]",
    )
    _plot_axial_glass_brain(
        axes[1, 2], data, data["target_meg_freqs"], cmap="cividis_r", vmin=6.5, vmax=11.5,
        title="f. Target MEG Peak Frequency (Fig. 10b)",
        cbar_label="Target Freq [Hz]",
    )

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2 (Paper Fig. 2): Global Parameters (N_theta = 2) on DK-84 RWW
# ---------------------------------------------------------------------------

def _make_global_rww_net(sc: np.ndarray, w_val: float = 0.4, g_val: float = 0.3, seed: int = 42) -> NetworkSet:
    n_nodes = sc.shape[0]
    m = ReducedWongWangExpr(w=np.array([float(w_val)]), I_o=np.array([0.32]), tau_s=np.array([100.0]))
    sn = Subnetwork(
        name="rww",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=4.0,
            noise=noise.Additive(nsig=np.array([0.5 * (0.003 ** 2)]), noise_seed=seed),
        ),
        nnodes=n_nodes,
    )
    sn.projections = [
        intra(sn, "S", "S", weights=sp.csr_matrix(sc), coupling=Linear(a=np.array([float(g_val)])))
    ]
    return NetworkSet(subnets=[sn]).configure()


def run_fig2_global_rww(data: Dict[str, object], grid_n: int = 14, n_runs: int = 4) -> Dict[str, object]:
    """Run DK-84 global RWW sweep + random vs exploration-guided AdamW (Fig. 2)."""
    sc = data["sc"]
    emp_fc = data["emp_fc"]
    n_nodes = sc.shape[0]
    tril = np.tril_indices(n_nodes, k=-1)
    fc_tgt_tril = emp_fc[tril]
    x0 = np.full((1, n_nodes, 1), 0.25, dtype=np.float32)

    g_vals = np.linspace(0.02, 0.70, grid_n)
    w_vals = np.linspace(0.02, 0.70, grid_n)
    fcd_opts = {"fcd_win_samples": 8, "fcd_step_samples": 2, "fcd_p_order": 1}
    n_sim_steps, burn_in = 4500, 900
    t_exp0 = time.perf_counter()
    sw = backend.sweep(
        _make_global_rww_net(sc, 0.4, 0.3, seed=42),
        n_sim_steps,  # 18 s @ dt=4 ms -> 25 BOLD TRs @ 0.72 s (20 post-burnin)
        params={"rww.intra.a": g_vals, "rww.w": w_vals},
        grid=True,
        monitors=[monitors.Bold(period=720.0)],
        initial_states=[x0],
        device="cpu",
    )
    t_explore = time.perf_counter() - t_exp0

    fc_loss_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    fcd_loss_grid = np.zeros((grid_n, grid_n), dtype=np.float64)
    g_grid_raw = np.zeros(grid_n * grid_n)
    w_grid_raw = np.zeros(grid_n * grid_n)

    bold_all = np.asarray(sw.bold["rww"], dtype=np.float64)
    g_seq = _sweep_col(sw, "rww.intra.a")
    w_seq = _sweep_col(sw, "rww.w")
    burn_tr = 5
    n_tr_post = bold_all.shape[1] - burn_tr
    fcd_q_tgt = _target_fcd_quantiles(data, n_tr_post, n_nodes, fcd_opts)
    fcd_extractor = FeatureTarget("fcd_wasserstein", fcd_q_tgt, voi=0, loss="mse", options=fcd_opts)
    for idx in range(bold_all.shape[0]):
        gi = int(np.argmin(np.abs(g_vals - g_seq[idx])))
        wi = int(np.argmin(np.abs(w_vals - w_seq[idx])))
        bold_post = bold_all[idx, burn_tr:, :, :]
        bold_ts = bold_post[:, 0, :, 0]
        fc_sim = _compute_fc(bold_ts)
        fc_loss_grid[wi, gi] = 1.0 - _safe_pearson(fc_sim[tril], fc_tgt_tril)
        q_sim = fcd_extractor.extract(bold_post)
        fcd_loss_grid[wi, gi] = float(np.mean((q_sim - fcd_q_tgt) ** 2))
        g_grid_raw[idx] = float(g_seq[idx])
        w_grid_raw[idx] = float(w_seq[idx])

    comb_grid = fc_loss_grid + 0.15 * fcd_loss_grid
    flat_comb = np.array([
        comb_grid[int(np.argmin(np.abs(w_vals - w_seq[k]))), int(np.argmin(np.abs(g_vals - g_seq[k])))]
        for k in range(bold_all.shape[0])
    ])
    top_k = max(4, int(np.ceil(0.03 * grid_n * grid_n)))
    top_idx = np.argsort(flat_comb)[:top_k]

    prob = FitProblem(
        _make_global_rww_net(sc, 0.4, 0.3, seed=42),
        targets=[
            FeatureTarget("fc_tril", fc_tgt_tril, monitor_idx=0, voi=0, loss="pearson", weight=1.0),
            FeatureTarget("fcd_wasserstein", fcd_q_tgt, monitor_idx=0, voi=0, loss="mse", weight=0.15,
                          options=fcd_opts),
        ],
        params=[
            FitParameter("rww.intra.a", bounds=(0.01, 0.75)),
            FitParameter("rww.w", bounds=(0.01, 0.75)),
        ],
        monitors=[monitors.Bold(period=720.0)],
        n_steps=n_sim_steps,
        burn_in_steps=burn_in,
        initial_states=[x0],
        seed=42,
    )

    # Re-evaluate top exploration points with exact FitProblem loss so comparison is apples-to-apples
    exp_top_exact = np.array([
        float(prob.evaluate(prob.z_from_params({
            "rww.intra.a": float(np.clip(g_grid_raw[i], 0.015, 0.745)),
            "rww.w": float(np.clip(w_grid_raw[i], 0.015, 0.745)),
        }), compute_grad=False).loss)
        for i in top_idx
    ], dtype=np.float64)

    rng = np.random.default_rng(123)
    t_rand0 = time.perf_counter()
    rand_losses = []
    for _ in range(n_runs):
        z0 = prob.z_from_params({"rww.intra.a": float(rng.uniform(0.04, 0.68)), "rww.w": float(rng.uniform(0.04, 0.68))})
        res_r = AdamWOptimizer(lr=0.06, max_grad_norm=5.0).run(prob, z0, n_steps=6)
        rand_losses.append(min(float(np.min(res_r.history_loss)), float(res_r.loss)))
    t_rand = time.perf_counter() - t_rand0

    t_guid0 = time.perf_counter()
    guided_losses = []
    best_res = None
    best_loss_val = float("inf")
    best_z = None
    best_traj = []
    for k_i, idx in enumerate(top_idx[: min(n_runs, len(top_idx))]):
        g_start = float(np.clip(g_grid_raw[idx], 0.015, 0.745))
        w_start = float(np.clip(w_grid_raw[idx], 0.015, 0.745))
        z0 = prob.z_from_params({"rww.intra.a": g_start, "rww.w": w_start})
        l0 = float(exp_top_exact[k_i])
        traj = [prob.params_dict(z0)]
        run_best_l, run_best_z = l0, z0.copy()

        def _cb(_i, lv, z_c, tr=traj):
            nonlocal run_best_l, run_best_z
            tr.append(prob.params_dict(z_c))
            if float(lv) < run_best_l:
                run_best_l = float(lv)
                run_best_z = z_c.copy()

        res_g = AdamWOptimizer(lr=0.015, max_grad_norm=5.0).run(prob, z0, n_steps=6, callback=_cb)
        if float(res_g.loss) < run_best_l:
            run_best_l = float(res_g.loss)
            run_best_z = res_g.z.copy()
        guided_losses.append(run_best_l)
        if run_best_l < best_loss_val:
            best_loss_val = run_best_l
            best_z = run_best_z.copy()
            best_res = res_g
            best_traj = traj
    t_guided = time.perf_counter() - t_guid0

    best_p = prob.params_dict(best_z)
    best_w = float(np.asarray(best_p["rww.w"]).ravel()[0])
    best_g = float(np.asarray(best_p["rww.intra.a"]).ravel()[0])
    bold_best = np.asarray(
        simulate(_make_global_rww_net(sc, best_w, best_g, seed=42),
                 monitors=[monitors.Bold(period=720.0)], n_steps=n_sim_steps, burn_in_steps=burn_in, initial_states=[x0])[0][1],
        dtype=np.float64,
    )[:, 0, :, 0]
    fc_best = _compute_fc(bold_best)
    rho_fc = _safe_pearson(fc_best[tril], fc_tgt_tril)
    fcd_mat, fcd_vals_best = _compute_fcd(bold_best, win=8, step=2)
    ident = analyze_identifiability(prob, best_z, eps=1e-2)

    return {
        "g_vals": g_vals,
        "w_vals": w_vals,
        "fc_loss_grid": fc_loss_grid,
        "fcd_loss_grid": fcd_loss_grid,
        "exp_top_losses": exp_top_exact,
        "rand_losses": np.asarray(rand_losses),
        "guided_losses": np.asarray(guided_losses),
        "t_explore": t_explore,
        "t_rand": t_rand,
        "t_guided": t_guided,
        "best_res": best_res,
        "best_traj": best_traj,
        "fc_best": fc_best,
        "rho_fc": rho_fc,
        "fcd_mat": fcd_mat,
        "fcd_vals": fcd_vals_best,
        "ident": ident,
    }


def _plot_loss_kde(ax: plt.Axes, groups: Sequence[Tuple[str, np.ndarray, str]]) -> None:
    clean = [(lbl, np.asarray(v, dtype=np.float64)[np.isfinite(v)], col) for lbl, v, col in groups]
    vals_all = np.concatenate([g[1] for g in clean if g[1].size > 0])
    lo, hi = float(np.min(vals_all)) - 0.1, float(np.max(vals_all)) + 0.15
    xs = np.linspace(lo, hi, 200)
    for label, vals, color in clean:
        if vals.size >= 3 and np.std(vals) > 1e-6:
            pdf = stats.gaussian_kde(vals, bw_method=0.45)(xs)
            ax.fill_between(xs, 0.0, pdf, color=color, alpha=0.55, label=label)
            ax.plot(xs, pdf, color=color, lw=1.5)
        elif vals.size > 0:
            ax.axvline(float(np.mean(vals)), color=color, lw=2.0, label=label)
    ax.set_xlabel(r"Final Loss $\mathcal{L}$")
    ax.set_ylabel(r"PDF($\mathcal{L}$)")
    ax.set_title("c. Optimization Strategy Comparison", fontsize=10.5)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)


def _grid_extent(x_vals: np.ndarray, y_vals: np.ndarray) -> List[float]:
    """Return half-bin-padded ``imshow`` extent so pixel centers sit on grid coordinates."""
    dx = float(x_vals[1] - x_vals[0]) if len(x_vals) > 1 else 1.0
    dy = float(y_vals[1] - y_vals[0]) if len(y_vals) > 1 else 1.0
    return [
        float(x_vals[0]) - 0.5 * dx,
        float(x_vals[-1]) + 0.5 * dx,
        float(y_vals[0]) - 0.5 * dy,
        float(y_vals[-1]) + 0.5 * dy,
    ]


def plot_fig2_global_rww(res: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Plot Pille et al. (2026) Fig. 2a–g reproduction."""
    fig = plt.figure(figsize=(13.6, 9.2))
    gs = GridSpec(3, 3, height_ratios=[1.0, 0.85, 1.0], hspace=0.42, wspace=0.34)
    ext = _grid_extent(res["g_vals"], res["w_vals"])

    ax_a = fig.add_subplot(gs[0, 0])
    im_a = ax_a.imshow(res["fc_loss_grid"], origin="lower", extent=ext, aspect="auto", cmap="cividis_r")
    ax_a.set_xlabel(r"$G$")
    ax_a.set_ylabel(r"$w$")
    ax_a.set_title(r"a. FC Loss $\mathcal{L}_{\mathrm{FC}}^{\rho_P}$", fontsize=10.5)
    plt.colorbar(im_a, ax=ax_a, fraction=0.046)

    ax_b = fig.add_subplot(gs[0, 1:])
    im_b = ax_b.imshow(res["fcd_loss_grid"], origin="lower", extent=ext, aspect="auto", cmap="cividis_r")
    if res["best_traj"]:
        tg = [float(np.asarray(p["rww.intra.a"]).ravel()[0]) for p in res["best_traj"]]
        tw = [float(np.asarray(p["rww.w"]).ravel()[0]) for p in res["best_traj"]]
        ax_b.plot(tg, tw, "w-o", ms=3.5, lw=1.4, label="Guided AdamW")
        ax_b.scatter([tg[0]], [tw[0]], s=75, marker="s", c="#22d3ee", edgecolor="black", zorder=5, label="Start")
        ax_b.scatter([tg[-1]], [tw[-1]], s=95, c="#ef4444", edgecolor="white", zorder=6, label="Optimum")
        ax_b.legend(fontsize=7.6, loc="lower left", frameon=True, framealpha=0.88)
        ins = ax_b.inset_axes([0.62, 0.56, 0.35, 0.38])
        ins.plot(tg, tw, "-o", ms=4.0, lw=1.5, color="#1d4ed8")
        ins.scatter([tg[0]], [tw[0]], s=55, marker="s", c="#22d3ee", edgecolor="black", zorder=5)
        ins.scatter([tg[-1]], [tw[-1]], s=65, c="#ef4444", edgecolor="white", zorder=6)
        pad_g = max(0.015, 0.35 * (max(tg) - min(tg)))
        pad_w = max(0.015, 0.35 * (max(tw) - min(tw)))
        ins.set_xlim(min(tg) - pad_g, max(tg) + pad_g)
        ins.set_ylim(min(tw) - pad_w, max(tw) + pad_w)
        ins.set_facecolor("#e5e7eb")
        ins.tick_params(labelsize=6.5)
        ins.set_title("Zoomed path", fontsize=7.2, pad=2)
    ax_b.set_xlabel(r"$G$")
    ax_b.set_ylabel(r"$w$")
    ax_b.set_title(r"b. FCD Loss $\mathcal{L}_{\mathrm{FCD}}$ & Guided Trajectory", fontsize=10.5)
    plt.colorbar(im_b, ax=ax_b, fraction=0.03)

    ax_c = fig.add_subplot(gs[1, 0])
    _plot_loss_kde(
        ax_c,
        [
            ("Top Exploration", res["exp_top_losses"], "#d4b483"),
            ("Random AdamW", res["rand_losses"], "#f59e0b"),
            ("Guided AdamW", res["guided_losses"], "#1d4ed8"),
        ],
    )

    ax_d = fig.add_subplot(gs[1, 1:])
    ax_d.axis("off")
    rows = [
        ["mean (std)", f"{res['exp_top_losses'].mean():.3f} ({res['exp_top_losses'].std():.3f})",
         f"{res['rand_losses'].mean():.3f} ({res['rand_losses'].std():.3f})",
         f"{res['guided_losses'].mean():.3f} ({res['guided_losses'].std():.3f})"],
        ["median", f"{np.median(res['exp_top_losses']):.3f}", f"{np.median(res['rand_losses']):.3f}", f"{np.median(res['guided_losses']):.3f}"],
        ["best L", f"{res['exp_top_losses'].min():.3f}", f"{res['rand_losses'].min():.3f}", f"{res['guided_losses'].min():.3f}"],
        ["wall time [s]", f"{res['t_explore']:.1f}", f"{res['t_rand']:.1f}", f"{res['t_guided']:.1f}"],
    ]
    tbl = ax_d.table(
        cellText=rows,
        colLabels=["Metric", "Top Exploration", "Random AdamW", "Guided AdamW"],
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 1.65)
    ident = res["ident"]
    eigs = np.asarray(ident.eigenvalues, dtype=np.float64)
    abs_e = np.abs(eigs)
    tol = max(float(abs_e.max()) * 1e-8, 1e-12) if abs_e.size else 1e-12
    rank = int(np.sum(abs_e > tol))
    cond = float(abs_e.max() / max(float(abs_e.min()), 1e-12)) if abs_e.size else float("inf")
    ax_d.set_title(
        f"d. Timing & Summary (rank = {rank}/{len(eigs)}, cond = {cond:.2e}, ||g|| = {float(ident.gradient_norm):.2e})",
        fontsize=9.4, pad=10,
    )

    ax_e = fig.add_subplot(gs[2, 0])
    im_e = ax_e.imshow(_split_fc_matrix(data["emp_fc"], res["fc_best"]), cmap="cividis", vmin=0.0, vmax=0.9)
    _fc_halo = [pe.withStroke(linewidth=2.2, foreground="#111827")]
    ax_e.text(0.76, 0.88, "Target", transform=ax_e.transAxes, fontsize=7.5, color="white", ha="center", fontweight="bold", path_effects=_fc_halo)
    ax_e.text(0.22, 0.10, "Est.", transform=ax_e.transAxes, fontsize=7.5, color="white", ha="center", fontweight="bold", path_effects=_fc_halo)
    ax_e.set_xlabel("Region")
    ax_e.set_ylabel("Region")
    ax_e.set_title(rf"e. $\rho_P = {res['rho_fc']:.2f}$ (upper: target, lower: est.)", fontsize=9.8)
    plt.colorbar(im_e, ax=ax_e, fraction=0.046)

    ax_f = fig.add_subplot(gs[2, 1])
    im_f = ax_f.imshow(res["fcd_mat"], cmap="cividis")
    ax_f.set_xlabel("Time t2")
    ax_f.set_ylabel("Time t1")
    ax_f.set_title("f. FCD Matrix", fontsize=10.5)
    plt.colorbar(im_f, ax=ax_f, fraction=0.046)

    ax_g = fig.add_subplot(gs[2, 2])
    _plot_fcd_pdf_compare(ax_g, res["fcd_vals"], data["fcd_midpoints"], data["fcd_pdf"], data["fcd_cdf"], title_prefix="g. ")

    return fig


# ---------------------------------------------------------------------------
# Figure 3 (Paper Fig. 3): Regional Parameters (N_theta = 168) on DK-84 JR
# ---------------------------------------------------------------------------

def _make_jr_net(sc: np.ndarray, lengths: np.ndarray, a_val, b_val, seed: int = 42) -> NetworkSet:
    n_nodes = sc.shape[0]
    a_arr = np.full(n_nodes, float(a_val)) if np.ndim(a_val) == 0 else np.asarray(a_val, dtype=np.float64)
    b_arr = np.full(n_nodes, float(b_val)) if np.ndim(b_val) == 0 else np.asarray(b_val, dtype=np.float64)
    jr = models.JansenRit(a=a_arr, b=b_arr, mu=np.array([0.15]))
    nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.5 * (1e-3 ** 2), 0.0])
    sn = Subnetwork(
        name="jr",
        model=jr,
        scheme=integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=nsig, noise_seed=seed)),
        nnodes=n_nodes,
    )
    sn.projections = [
        intra(
            sn, ["y1", "y2"], 0,
            weights=sp.csr_matrix(sc),
            lengths=sp.csr_matrix(lengths),
            cv=3.0,
            coupling=SigmoidalJansenRit(a=np.array([0.8])),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


def _cauchy_psd_template(freqs: np.ndarray, peak_freqs: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Return per-ROI unit-peak Cauchy PSD templates of shape ``(n_freq, n_roi)``."""
    f = np.asarray(freqs, dtype=np.float64)[:, None]
    f0 = np.asarray(peak_freqs, dtype=np.float64)[None, :]
    return 1.0 / (1.0 + ((f - f0) / max(float(gamma), 1e-6)) ** 2)


def _welch_spectral_centroid(ts_2d: np.ndarray, fs: float, lo: float, hi: float, nperseg: int = 200) -> np.ndarray:
    """Compute per-ROI Welch spectral centroid inside ``[lo, hi]`` Hz from ``(T, N)``."""
    y = np.asarray(ts_2d, dtype=np.float64)
    n_seg = min(int(nperseg), y.shape[0])
    f_ax, pxx = signal.welch(y - y.mean(axis=0, keepdims=True), fs=fs, nperseg=n_seg, axis=0)
    band = (f_ax >= lo) & (f_ax <= hi)
    denom = np.maximum(np.sum(pxx[band], axis=0), 1e-12)
    return np.sum(f_ax[band, None] * pxx[band], axis=0) / denom


def _welch_psd_pearson_r(ts_2d: np.ndarray, target_f: np.ndarray, fs: float, lo: float, hi: float, nperseg: int, gamma: float = 1.0) -> float:
    """Compute mean per-ROI Welch-PSD Pearson r against Cauchy templates (Eq. 12)."""
    y = np.asarray(ts_2d, dtype=np.float64)
    n_seg = min(int(nperseg), y.shape[0])
    f_ax, pxx = signal.welch(y - y.mean(axis=0, keepdims=True), fs=fs, nperseg=n_seg, axis=0)
    band = (f_ax >= lo) & (f_ax <= hi)
    sim_p = pxx[band]
    tpl = _cauchy_psd_template(f_ax[band], target_f, gamma=gamma)
    xc = sim_p - sim_p.mean(axis=0, keepdims=True)
    yc = tpl - tpl.mean(axis=0, keepdims=True)
    sx = np.maximum(np.sqrt(np.sum(xc * xc, axis=0)), 1e-12)
    sy = np.maximum(np.sqrt(np.sum(yc * yc, axis=0)), 1e-12)
    return float(np.mean(np.sum(xc * yc, axis=0) / (sx * sy)))


def _make_bipolar_cauchy_psd_pearson_target(
    target_f: np.ndarray,
    *,
    fs: float = 100.0,
    lo: float = 4.0,
    hi: float = 16.0,
    gamma: float = 1.0,
    nperseg: int = 200,
    monitor_idx: int = 0,
    weight: float = 1.0,
) -> CustomTarget:
    """Eq. (12) Cauchy-PSD Pearson loss on Jansen-Rit bipolar EEG/MEG proxy ``y1 - y2``.

    Mirrors ``tvb.simulator.fit.targets.PSDPearsonTarget`` (which currently accepts only
    a single integer ``voi``), scattering the adjoint gradient to ``+y1`` and ``-y2``.
    """
    tf = np.asarray(target_f, dtype=np.float64).ravel()
    fs_f = float(fs)

    def _fn(y: np.ndarray) -> Tuple[float, np.ndarray]:
        arr = np.asarray(y, dtype=np.float64)
        ts = arr[:, 1, :, 0] - arr[:, 2, :, 0]  # (T, N) bipolar EEG/MEG dipole
        n_t, n_roi = ts.shape
        n_seg = min(int(nperseg), n_t)
        step = max(1, n_seg - n_seg // 2)
        starts = [0] if n_seg == n_t else list(range(0, n_t - n_seg + 1, step))
        win = np.hanning(n_seg) if n_seg > 1 else np.ones(1, dtype=np.float64)
        sc = 1.0 / max(fs_f * float(np.sum(win * win)), 1e-30)
        n_win = len(starts)
        is_even = (n_seg % 2) == 0
        onesided = np.full(n_seg // 2 + 1, 2.0, dtype=np.float64)
        onesided[0] = 1.0
        if is_even and onesided.size > 1:
            onesided[-1] = 1.0

        ffts = []
        psd = np.zeros((n_seg // 2 + 1, n_roi), dtype=np.float64)
        for s0 in starts:
            seg_c = ts[s0 : s0 + n_seg] - np.mean(ts[s0 : s0 + n_seg], axis=0, keepdims=True)
            xf = np.fft.rfft(seg_c * win[:, None], axis=0)
            ffts.append(xf)
            psd += (xf.real * xf.real + xf.imag * xf.imag) * (sc * onesided[:, None])
        psd *= 1.0 / float(n_win)

        freqs = np.fft.rfftfreq(n_seg, d=1.0 / fs_f)
        fmask = (freqs >= float(lo)) & (freqs <= float(hi))
        sel = psd[fmask, :]
        tpl = _cauchy_psd_template(freqs[fmask], tf, gamma=gamma)
        xc = sel - np.mean(sel, axis=0, keepdims=True)
        yc = tpl - np.mean(tpl, axis=0, keepdims=True)
        sx = np.maximum(np.sqrt(np.sum(xc * xc, axis=0)), 1e-12)
        sy = np.maximum(np.sqrt(np.sum(yc * yc, axis=0)), 1e-12)
        r = np.sum(xc * yc, axis=0) / (sx * sy)
        loss = float(1.0 - np.mean(r))
        d_sel = (-1.0 / float(n_roi)) * ((yc / (sx * sy)[None, :]) - (r / (sx * sx))[None, :] * xc)

        d_psd = np.zeros_like(psd)
        d_psd[fmask, :] = d_sel
        w_bin = d_psd * ((sc / float(n_win)) * onesided[:, None])

        d_ts = np.zeros_like(ts)
        for s0, xf in zip(starts, ffts):
            g_spec = w_bin * xf
            g_spec[0, :] *= 2.0
            if is_even and g_spec.shape[0] > 1:
                g_spec[-1, :] *= 2.0
            g_seg = np.fft.irfft(g_spec, n=n_seg, axis=0) * float(n_seg) * win[:, None]
            d_ts[s0 : s0 + n_seg] += g_seg - np.mean(g_seg, axis=0, keepdims=True)

        grad = np.zeros_like(arr)
        grad[:, 1, :, 0] = d_ts
        grad[:, 2, :, 0] = -d_ts
        return loss, grad

    _fn.__name__ = "bipolar_cauchy_psd_pearson"
    return CustomTarget(fn=_fn, monitor_idx=monitor_idx, weight=weight)


def _sweep_jr_freq_map(
    sc: np.ndarray, lengths: np.ndarray, ic_jr: np.ndarray,
    lo: float, hi: float, grid_n: int, seed: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sweep global Jansen-Rit ``(a, b)`` and compute mean bipolar ``y1 - y2`` spectral centroid [4, 16] Hz.

    Uses ``2600 ms`` with ``600 ms`` burn-in (``2000 ms`` post-transient at ``fs = 100 Hz``,
    ``nperseg = 200``, ``df = 0.50 Hz``), aligned identically with ``run_fig3_regional_jr``.
    """
    a_vals = np.linspace(lo, hi, grid_n)
    b_vals = np.linspace(lo, hi, grid_n)
    sw = backend.sweep(
        _make_jr_net(sc, lengths, 0.068, 0.068, seed=seed),
        2600,
        params={"jr.a": a_vals, "jr.b": b_vals},
        grid=True,
        monitors=[monitors.SubSample(period=10.0)],
        initial_states=[ic_jr],
        device="cpu",
    )
    freq_map = np.zeros((grid_n, grid_n), dtype=np.float64)
    tavg_all = np.asarray(sw.raw["jr"], dtype=np.float64)
    a_seq = _sweep_col(sw, "jr.a")
    b_seq = _sweep_col(sw, "jr.b")
    burn_idx = 60  # 600 ms at SubSample period = 10 ms
    for idx in range(tavg_all.shape[0]):
        ai = int(np.argmin(np.abs(a_vals - a_seq[idx])))
        bi = int(np.argmin(np.abs(b_vals - b_seq[idx])))
        y_sub = tavg_all[idx, burn_idx:, 1, :, 0] - tavg_all[idx, burn_idx:, 2, :, 0]
        freq_map[bi, ai] = float(np.mean(_welch_spectral_centroid(y_sub, fs=100.0, lo=4.0, hi=16.0, nperseg=200)))
    return a_vals, b_vals, freq_map


def run_fig3_regional_jr(data: Dict[str, object], grid_n: int = 12, n_runs: int = 2, zoom_grid_n: int = 16) -> Dict[str, object]:
    """Run DK-84 regional Jansen-Rit MEG frequency-gradient optimization (N_theta=168).

    Uses the Eq. (12) Cauchy-PSD Pearson correlation loss on the bipolar EEG/MEG proxy
    ``y1 - y2`` (via ``CustomTarget``, mirroring ``PSDPearsonTarget``) with ``n_steps=2600``
    and ``burn_in_steps=600`` (200 post-burn-in samples, ``df = 0.50 Hz``).
    """
    sc, lengths = data["sc"], data["lengths"]
    n_nodes = sc.shape[0]
    target_f = np.asarray(data["target_meg_freqs"], dtype=np.float64)
    ic_jr = np.zeros((6, n_nodes, 1), dtype=np.float32)
    ic_jr[1] = 5.0
    ic_jr[2] = 5.0

    # Global (a, b) peak-frequency sweep landscapes (full + fine zoomed manifold)
    a_vals, b_vals, freq_map = _sweep_jr_freq_map(sc, lengths, ic_jr, 0.03, 0.18, grid_n, seed=7)
    a_zoom, b_zoom, freq_map_zoom = _sweep_jr_freq_map(sc, lengths, ic_jr, 0.04, 0.10, zoom_grid_n, seed=8)

    a_runs = np.zeros((n_runs, n_nodes), dtype=np.float64)
    b_runs = np.zeros((n_runs, n_nodes), dtype=np.float64)
    peak_runs = np.zeros((n_runs, n_nodes), dtype=np.float64)
    psd_r_runs = np.zeros(n_runs, dtype=np.float64)

    for r_i in range(n_runs):
        nets = _make_jr_net(sc, lengths, 0.068, 0.068, seed=100 + r_i)
        prob = FitProblem(
            nets,
            targets=[
                _make_bipolar_cauchy_psd_pearson_target(
                    target_f, fs=100.0, lo=4.0, hi=16.0, gamma=1.0, nperseg=200,
                ),
            ],
            params=[
                FitParameter("jr.a", per_node=True, bounds=(0.035, 0.13)),
                FitParameter("jr.b", per_node=True, bounds=(0.035, 0.13)),
            ],
            monitors=[monitors.SubSample(period=10.0)],
            n_steps=2600,
            burn_in_steps=600,
            initial_states=[ic_jr],
            seed=100 + r_i,
        )
        res_opt = AdamWOptimizer(lr=0.14, max_grad_norm=5.0).run(prob, n_steps=12)
        a_runs[r_i] = np.asarray(res_opt.params["jr.a"], dtype=np.float64).ravel()
        b_runs[r_i] = np.asarray(res_opt.params["jr.b"], dtype=np.float64).ravel()
        y_out = np.asarray(res_opt.outputs[0][1], dtype=np.float64)
        bip = y_out[:, 1, :, 0] - y_out[:, 2, :, 0]
        peak_runs[r_i] = _welch_spectral_centroid(bip, fs=100.0, lo=4.0, hi=16.0, nperseg=200)
        psd_r_runs[r_i] = _welch_psd_pearson_r(bip, target_f, fs=100.0, lo=4.0, hi=16.0, nperseg=200, gamma=1.0)

    a_mean, a_std = a_runs.mean(axis=0), a_runs.std(axis=0)
    b_mean, b_std = b_runs.mean(axis=0), b_runs.std(axis=0)
    est_f = peak_runs.mean(axis=0)
    rs_freq = float(stats.spearmanr(target_f, est_f).statistic)
    mae_freq = float(np.mean(np.abs(est_f - target_f)))
    rmse_freq = float(np.sqrt(np.mean((est_f - target_f) ** 2)))
    pw_a = [float(stats.spearmanr(a_runs[i], a_runs[j]).statistic) for i in range(n_runs) for j in range(i + 1, n_runs)]
    pw_b = [float(stats.spearmanr(b_runs[i], b_runs[j]).statistic) for i in range(n_runs) for j in range(i + 1, n_runs)]

    return {
        "a_vals": a_vals,
        "b_vals": b_vals,
        "freq_map": freq_map,
        "a_zoom": a_zoom,
        "b_zoom": b_zoom,
        "freq_map_zoom": freq_map_zoom,
        "n_runs": n_runs,
        "a_mean": a_mean,
        "a_std": a_std,
        "b_mean": b_mean,
        "b_std": b_std,
        "est_f": est_f,
        "target_f": target_f,
        "rs_freq": rs_freq,
        "mae_freq": mae_freq,
        "rmse_freq": rmse_freq,
        "psd_r_mean": float(psd_r_runs.mean()),
        "rs_a_med": float(np.median(pw_a)) if pw_a else 1.0,
        "rs_b_med": float(np.median(pw_b)) if pw_b else 1.0,
    }


def plot_fig3_regional_jr(res: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Plot Pille et al. (2026) Fig. 3a–d regional Jansen-Rit reproduction."""
    fig = plt.figure(figsize=(13.8, 8.3))
    gs = GridSpec(2, 3, height_ratios=[1.0, 1.0], hspace=0.36, wspace=0.48)

    ax_a1 = fig.add_subplot(gs[0, 0])
    _plot_axial_glass_brain(
        ax_a1, data, res["est_f"], cmap="cividis_r", vmin=6.5, vmax=11.5,
        title="a. Estimated Centroid Freq [Hz]", cbar_label="Hz",
    )
    ax_a2 = fig.add_subplot(gs[0, 1])
    _plot_axial_glass_brain(
        ax_a2, data, res["target_f"], cmap="cividis_r", vmin=6.5, vmax=11.5,
        title="Target Freq [Hz]", cbar_label="Hz",
    )

    ax_b = fig.add_subplot(gs[0, 2])
    lo, hi = 6.2, 11.8
    ax_b.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax_b.scatter(res["target_f"], res["est_f"], s=36, color="#1f2937", edgecolor="white", lw=0.4,
                 label=rf"$r_S = {res['rs_freq']:.2f}$, MAE = {res['mae_freq']:.2f} Hz, RMSE = {res['rmse_freq']:.2f} Hz")
    ax_b.set_xlim(lo, hi)
    ax_b.set_ylim(lo, hi)
    ax_b.set_xlabel("Target Frequency [Hz]")
    ax_b.set_ylabel("Estimated Frequency [Hz]")
    ax_b.set_title("b. 84-Region Centroid Frequency Fit", fontsize=10.5)
    ax_b.legend(fontsize=7.6, loc="upper left")
    ax_b.grid(alpha=0.25)

    ext = _grid_extent(res["a_vals"], res["b_vals"])
    ax_c = fig.add_subplot(gs[1, 0])
    im_c = ax_c.imshow(res["freq_map"], origin="lower", extent=ext, aspect="auto", cmap="cividis")
    ax_c.errorbar(res["a_mean"], res["b_mean"], xerr=res["a_std"], yerr=res["b_std"],
                  fmt="o", ms=3.5, color="white", markeredgecolor="black", ecolor="black", elinewidth=0.6, alpha=0.8)
    rect = mpatches.Rectangle((0.04, 0.04), 0.06, 0.06, fill=False, edgecolor="white", lw=1.6)
    ax_c.add_patch(rect)
    ax_c.set_xlabel(r"$a\ [\mathrm{ms}^{-1}]$")
    ax_c.set_ylabel(r"$b\ [\mathrm{ms}^{-1}]$")
    ax_c.set_title("c. Full $(a, b)$ Landscape", fontsize=10.5)
    plt.colorbar(im_c, ax=ax_c, fraction=0.046, label="Centroid Freq [Hz]")

    ext_z = _grid_extent(res["a_zoom"], res["b_zoom"])
    ax_d = fig.add_subplot(gs[1, 1:])
    im_d = ax_d.imshow(res["freq_map_zoom"], origin="lower", extent=ext_z, aspect="auto", cmap="cividis")
    ax_d.errorbar(res["a_mean"], res["b_mean"], xerr=res["a_std"], yerr=res["b_std"],
                  fmt="o", ms=5.5, color="white", markeredgecolor="black", ecolor="black", elinewidth=0.8, alpha=0.9)
    ax_d.set_xlim(0.04, 0.10)
    ax_d.set_ylim(0.04, 0.10)
    ax_d.set_xlabel(r"$a\ [\mathrm{ms}^{-1}]$")
    ax_d.set_ylabel(r"$b\ [\mathrm{ms}^{-1}]$")
    pair_lbl = "run 1 vs 2" if res.get("n_runs", 2) == 2 else "median pairwise"
    ax_d.set_title(
        rf"d. Zoomed Degeneracy Manifold ({pair_lbl} $r_S$: $a={res['rs_a_med']:.2f}$, $b={res['rs_b_med']:.2f}$)",
        fontsize=10.5,
    )
    plt.colorbar(im_d, ax=ax_d, fraction=0.03, label="Centroid Freq [Hz]")

    return fig


# ---------------------------------------------------------------------------
# Figure 4 (Paper Fig. 4): 14,028-param EI-Tuning vs AdaBelief (+ FCD)
# ---------------------------------------------------------------------------

def _make_rww_eib_net(
    w_lre: np.ndarray,
    w_ffi: np.ndarray,
    j_i: np.ndarray,
    seed: int = 42,
) -> NetworkSet:
    n_nodes = w_lre.shape[0]
    m = ReducedWongWangEIBExpr(J_i=np.asarray(j_i, dtype=np.float64))
    sn = Subnetwork(
        name="eib",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=4.0,
            noise=noise.Additive(nsig=np.array([0.5 * (0.01 ** 2), 0.0]), noise_seed=seed),
        ),
        nnodes=n_nodes,
    )
    # Zero axonal delay (matching demo runtime budget); paper Table 1 specifies c = 3 m/s.
    sn.projections = [
        intra(sn, "S_e", 0, weights=sp.csr_matrix(w_lre), coupling=Linear(a=np.array([1.0]))),
        intra(sn, "S_e", 1, weights=sp.csr_matrix(w_ffi), coupling=Linear(a=np.array([1.0]))),
    ]
    return NetworkSet(subnets=[sn]).configure()


def _run_heuristic_ei_tuning(
    w_base: np.ndarray,
    emp_fc: np.ndarray,
    n_steps: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Heuristic FIC + EIB tuning baseline.

    Targets gating variable ``S_e* = 0.25`` (steady-state ``r_e ≈ 5.20 Hz``), matching
    ``EI_Tuning.ipynb`` rather than the ``4 Hz`` (``S_e* = 0.204``) written in paper Eq. 2.
    """
    n_nodes = w_base.shape[0]
    off = ~np.eye(n_nodes, dtype=bool)
    tril = np.tril_indices(n_nodes, k=-1)
    x0 = np.full((2, n_nodes, 1), 0.001, dtype=np.float32)
    w_lre = w_base.copy()
    w_ffi = w_base.copy()
    j_i = np.ones(n_nodes, dtype=np.float64)
    losses = []
    fc_pred = np.eye(n_nodes)
    se_trace = None

    for k in range(n_steps + 1):
        nets = _make_rww_eib_net(w_lre, w_ffi, j_i, seed=seed + k)
        mons = [monitors.Bold(period=720.0), monitors.TemporalAverage(period=40.0)]
        outs = simulate(nets, monitors=mons, n_steps=3240, burn_in_steps=720, initial_states=[x0])
        bold_ts = np.asarray(outs[0][1], dtype=np.float64)[:, 0, :, 0]
        se_trace = np.asarray(outs[1][1], dtype=np.float64)[:, 0, :, 0]
        fc_pred = _compute_fc(bold_ts)
        rmse_fc = float(np.sqrt(np.mean((fc_pred[tril] - emp_fc[tril]) ** 2)))
        fic_err = float(np.mean((se_trace.mean(axis=0) - 0.25) ** 2))
        losses.append(rmse_fc + fic_err)
        if k == n_steps:
            break

        # Heuristic FIC + EIB updates (Schirner et al. 2023 / Pille et al. Fig. 4)
        mean_se = se_trace.mean(axis=0)
        j_i = np.clip(j_i + 0.15 * (mean_se - 0.25), 0.1, 8.0)
        diff_fc = emp_fc - fc_pred
        w_lre[off] = np.clip(w_lre[off] * (1.0 + 0.08 * diff_fc[off]), 1e-5, 20.0)
        w_ffi[off] = np.clip(w_ffi[off] * (1.0 - 0.08 * diff_fc[off]), 1e-5, 20.0)

    return {
        "losses": np.asarray(losses),
        "w_lre": w_lre,
        "w_ffi": w_ffi,
        "fc": fc_pred,
        "rho": _safe_pearson(fc_pred[tril], emp_fc[tril]),
        "se_trace": se_trace,
    }


def _run_adabelief_ei(
    w_base: np.ndarray,
    data: Dict[str, object],
    use_fcd: bool = False,
    n_steps: int = 8,
    seed: int = 42,
) -> Dict[str, object]:
    """Reverse-mode C++ BPTT EI optimization with shared ``x0 = 0.001`` initial state."""
    n_nodes = w_base.shape[0]
    tril = np.tril_indices(n_nodes, k=-1)
    emp_fc = data["emp_fc"]
    off_mask = ~np.eye(n_nodes, dtype=bool)
    x0 = np.full((2, n_nodes, 1), 0.001, dtype=np.float32)
    w_init_flat = np.ones(int(off_mask.sum()), dtype=np.float64)
    n_sim_steps, burn_in = 3240, 720
    fcd_opts = {"fcd_win_samples": 6, "fcd_step_samples": 1, "fcd_p_order": 1}

    targets = [
        FeatureTarget("fc_tril", emp_fc[tril], monitor_idx=0, voi=0, loss="rmse", weight=1.0, options={"fisher_z": False}),
        FeatureTarget("mean", np.full(n_nodes, 0.25), monitor_idx=1, voi=0, loss="mse", weight=1.0),
    ]
    nets = _make_rww_eib_net(w_base, w_base, np.ones(n_nodes), seed=seed)
    if use_fcd:
        probe_out = simulate(nets, monitors=[monitors.Bold(period=720.0)], n_steps=n_sim_steps, burn_in_steps=burn_in, initial_states=[x0])
        n_tr_post = probe_out[0][1].shape[0]
        fcd_q_tgt = _target_fcd_quantiles(data, n_tr_post, n_nodes, fcd_opts)
        targets.append(
            FeatureTarget("fcd_wasserstein", fcd_q_tgt, monitor_idx=0, voi=0, loss="mse", weight=0.25,
                          options=fcd_opts)
        )

    prob = FitProblem(
        nets,
        targets=targets,
        params=[
            FitParameter("eib.J_i", per_node=True, bijector=Softplus(0.0)),
            FitParameter("eib.intra#0.weights", initial=w_init_flat, weight_mode="multiplicative", bijector=Softplus(0.0)),
            FitParameter("eib.intra#1.weights", initial=w_init_flat, weight_mode="multiplicative", bijector=Softplus(0.0)),
        ],
        monitors=[monitors.Bold(period=720.0), monitors.TemporalAverage(period=40.0)],
        n_steps=n_sim_steps,
        burn_in_steps=burn_in,
        initial_states=[x0],
        seed=seed,
    )
    res_opt = AdaBeliefOptimizer(lr=0.045, max_grad_norm=5.0).run(prob, n_steps=n_steps)
    # history_loss already records step 0 (pre-update) through n_steps-1; append post-update best loss.
    hist_l = np.asarray(res_opt.history_loss, dtype=np.float64)
    if len(hist_l) == n_steps:
        hist_l = np.concatenate([hist_l, [float(res_opt.loss)]])
    bold_ts = np.asarray(res_opt.outputs[0][1], dtype=np.float64)[:, 0, :, 0]
    se_trace = np.asarray(res_opt.outputs[1][1], dtype=np.float64)[:, 0, :, 0]
    fc_opt = _compute_fc(bold_ts)
    fcd_mat, fcd_vals = _compute_fcd(bold_ts, win=6, step=1)

    w_lre = w_base.copy()
    w_ffi = w_base.copy()
    w_lre[off_mask] = w_base[off_mask] * np.asarray(res_opt.params["eib.intra#0.weights"], dtype=np.float64).ravel()
    w_ffi[off_mask] = w_base[off_mask] * np.asarray(res_opt.params["eib.intra#1.weights"], dtype=np.float64).ravel()

    return {
        "n_params": prob.layout.dim,
        "losses": hist_l,
        "w_lre": w_lre,
        "w_ffi": w_ffi,
        "fc": fc_opt,
        "rho": _safe_pearson(fc_opt[tril], emp_fc[tril]),
        "fcd_mat": fcd_mat,
        "fcd_vals": fcd_vals,
        "se_trace": se_trace,
    }


def run_fig4_connectivity_ei(data: Dict[str, object], n_reps: int = 2) -> Dict[str, object]:
    """Run 14,028-parameter EI-Tuning vs AdaBelief (+ FCD) comparison (Fig. 4)."""
    w_base = np.asarray(data["sc"], dtype=np.float64).copy()
    np.fill_diagonal(w_base, 0.0)
    ei_runs = [_run_heuristic_ei_tuning(w_base, data["emp_fc"], n_steps=8, seed=10 + r) for r in range(n_reps)]
    ab_runs = [_run_adabelief_ei(w_base, data, use_fcd=False, n_steps=8, seed=10 + r) for r in range(n_reps)]
    fcd_best = _run_adabelief_ei(w_base, data, use_fcd=True, n_steps=8, seed=80)
    return {
        "n_params": int(ab_runs[0]["n_params"]),
        "ei_runs": ei_runs,
        "ab_runs": ab_runs,
        "ei_best": min(ei_runs, key=lambda d: d["losses"][-1]),
        "ab_best": min(ab_runs, key=lambda d: d["losses"][-1]),
        "fcd_best": fcd_best,
    }


def _plot_full_directed_matrix(ax: plt.Axes, mat: np.ndarray, title: str, cmap: str = "cividis") -> None:
    """Plot full asymmetric directed connectivity matrix (diagonal masked to NaN)."""
    masked = mat.astype(np.float64).copy()
    np.fill_diagonal(masked, np.nan)
    im = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=max(float(np.nanpercentile(masked, 98)), 0.01))
    ax.set_title(title, fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.046)


def plot_fig4_connectivity_ei(res: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Plot Pille et al. (2026) Fig. 4a–n 14,028-parameter optimization figure."""
    fig = plt.figure(figsize=(13.6, 11.8))
    gs = GridSpec(5, 3, height_ratios=[0.95, 0.9, 0.9, 0.9, 0.85], hspace=0.58, wspace=0.32)

    ax_a = fig.add_subplot(gs[0, :2])
    ei_mat = np.stack([r["losses"] for r in res["ei_runs"]], axis=0)
    ab_mat = np.stack([r["losses"] for r in res["ab_runs"]], axis=0)
    steps = np.arange(ei_mat.shape[1])
    for row in ei_mat:
        ax_a.plot(steps, row, color="#eab308", alpha=0.35, lw=1.0)
    for row in ab_mat:
        ax_a.plot(steps, row, color="#2563eb", alpha=0.35, lw=1.0)
    ax_a.plot(steps, np.median(ei_mat, axis=0), color="#ca8a04", lw=2.3, label="Median EI-Tuning")
    ax_a.plot(steps, np.median(ab_mat, axis=0), color="#1d4ed8", lw=2.3, label=f"Median AdaBelief ($N_\\theta={res['n_params']:,}$)")
    ax_a.set_xticks(steps)
    ax_a.set_xlabel("Optimization Step (0 = init)")
    ax_a.set_ylabel(r"Loss $\mathcal{L}_{\mathrm{EI}}$")
    ax_a.set_title("a. Loss Trajectories (EI-Tuning vs. Reverse-Mode AdaBelief)", fontsize=10.5)
    ax_a.legend(fontsize=8.5, frameon=True)
    ax_a.grid(alpha=0.25)

    ax_b = fig.add_subplot(gs[0, 2])
    ei_end, ab_end = ei_mat[:, -1], ab_mat[:, -1]
    if ei_mat.shape[0] <= 3:
        rng_j = np.random.default_rng(0)
        for x_pos, vals, col in ((0, ei_end, "#ca8a04"), (1, ab_end, "#1d4ed8")):
            ax_b.scatter(x_pos + rng_j.uniform(-0.08, 0.08, size=len(vals)), vals, s=60, color=col, edgecolor="black", lw=0.6, zorder=4)
            ax_b.hlines(np.median(vals), x_pos - 0.18, x_pos + 0.18, color=col, lw=2.4)
        ax_b.set_xticks([0, 1])
        ax_b.set_xticklabels(["EI-Tuning", "AdaBelief"])
        ax_b.set_xlim(-0.5, 1.5)
    else:
        bp = ax_b.boxplot([ei_end, ab_end], tick_labels=["EI-Tuning", "AdaBelief"], patch_artist=True)
        for patch, col in zip(bp["boxes"], ["#fde047", "#60a5fa"]):
            patch.set_facecolor(col)
    ax_b.set_ylabel(r"Final Loss $\mathcal{L}$")
    ax_b.set_title(f"b. Final Loss (n={ei_mat.shape[0]})", fontsize=10.5)
    ax_b.grid(alpha=0.25, axis="y")

    rows_spec = [
        (1, res["ei_best"], ("c. EI-Tuning $w_{LRE}$", "d. EI-Tuning $w_{FFI}$", f"e. EI-Tuning FC ($\\rho_P={res['ei_best']['rho']:.2f}$)")),
        (2, res["ab_best"], ("f. AdaBelief $w_{LRE}$", "g. AdaBelief $w_{FFI}$", f"h. AdaBelief FC ($\\rho_P={res['ab_best']['rho']:.2f}$)")),
        (3, res["fcd_best"], ("i. +FCD $w_{LRE}$", "j. +FCD $w_{FFI}$", f"k. +FCD FC ($\\rho_P={res['fcd_best']['rho']:.2f}$)")),
    ]
    for r_idx, info, (tl, tf, tc) in rows_spec:
        _plot_full_directed_matrix(fig.add_subplot(gs[r_idx, 0]), info["w_lre"], tl)
        _plot_full_directed_matrix(fig.add_subplot(gs[r_idx, 1]), info["w_ffi"], tf)
        ax_fc = fig.add_subplot(gs[r_idx, 2])
        im_fc = ax_fc.imshow(_split_fc_matrix(data["emp_fc"], info["fc"]), cmap="cividis", vmin=0.0, vmax=0.9)
        _fc_halo4 = [pe.withStroke(linewidth=2.0, foreground="#111827")]
        ax_fc.text(0.76, 0.87, "Tgt", transform=ax_fc.transAxes, fontsize=7.0, color="white", ha="center", fontweight="bold", path_effects=_fc_halo4)
        ax_fc.text(0.22, 0.10, "Est", transform=ax_fc.transAxes, fontsize=7.0, color="white", ha="center", fontweight="bold", path_effects=_fc_halo4)
        ax_fc.set_title(tc, fontsize=9.5)
        ax_fc.set_xticks([])
        ax_fc.set_yticks([])
        plt.colorbar(im_fc, ax=ax_fc, fraction=0.046)

    ax_l = fig.add_subplot(gs[4, 0])
    im_l = ax_l.imshow(res["fcd_best"]["fcd_mat"], cmap="cividis")
    ax_l.set_title("l. FCD Matrix (14 TR, win=6, 9 windows)", fontsize=9.4)
    ax_l.set_xlabel("Time t2")
    ax_l.set_ylabel("Time t1")
    plt.colorbar(im_l, ax=ax_l, fraction=0.046)

    ax_m = fig.add_subplot(gs[4, 1])
    _plot_fcd_pdf_compare(ax_m, res["fcd_best"]["fcd_vals"], data["fcd_midpoints"], data["fcd_pdf"], data["fcd_cdf"], title_prefix="m. ")

    ax_n = fig.add_subplot(gs[4, 2])
    se = res["fcd_best"]["se_trace"]
    t_s = np.arange(se.shape[0]) * 0.04
    ax_n.plot(t_s, se[:, ::4], color="#6b7280", alpha=0.28, lw=0.7)
    ax_n.axhline(0.25, color="#111827", ls="--", lw=1.4, label=r"FIC target ($S_e^*=0.25 \approx 5.2$ Hz)")
    ax_n.set_xlabel("Time [s]")
    ax_n.set_ylabel(r"$S_e$ [a.u.]")
    ax_n.set_title("n. Post-Opt Activity (21 of 84 ROIs)", fontsize=9.8)
    ax_n.legend(fontsize=7.8, loc="upper right")
    ax_n.grid(alpha=0.25)

    return fig


# ---------------------------------------------------------------------------
# Figure 5 (Paper Fig. 5): 169-param Multimodal Hopf (BOLD FC + MEG freq)
# ---------------------------------------------------------------------------

def _make_hopf_net(sc: np.ndarray, lengths: np.ndarray, omega_init: np.ndarray, g_val: float = 0.045, seed: int = 42) -> NetworkSet:
    n_nodes = sc.shape[0]
    m = models.SupHopf(a=np.full(n_nodes, -0.01), omega=np.asarray(omega_init, dtype=np.float64))
    sn = Subnetwork(
        name="sh",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=2.0,
            noise=noise.Additive(nsig=np.array([0.5 * (0.025 ** 2), 0.5 * (0.025 ** 2)]), noise_seed=seed),
        ),
        nnodes=n_nodes,
    )
    # Zero-delay diffusive Difference coupling matches tvboptim's Hopf_Pareto_ParallelOpt.ipynb
    # (DenseGraph, no delays), whereas paper Table 1 specifies c = 3 m/s.
    # Adding 150 mm / 3 mm/ms = 50 ms delays scrambles 10 Hz alpha phase sync and lengthens BPTT.
    sn.projections = [
        intra(sn, "x", "x", weights=sp.csr_matrix(sc), coupling=Difference(a=np.array([float(g_val)])))
    ]
    return NetworkSet(subnets=[sn]).configure()


def run_fig5_multimodal_hopf(data: Dict[str, object]) -> Dict[str, object]:
    """Run 169-parameter multimodal SupHopf optimization via RMSProp (Fig. 5)."""
    sc, lengths = data["sc"], data["lengths"]
    emp_fc = data["emp_fc"]
    target_f = np.asarray(data["target_meg_freqs"], dtype=np.float64)
    n_nodes = sc.shape[0]
    tril = np.tril_indices(n_nodes, k=-1)
    omega_init = 2.0 * np.pi * target_f / 1000.0
    omega_lo = 2.0 * np.pi * 4.0 / 1000.0
    omega_hi = 2.0 * np.pi * 16.0 / 1000.0

    f_tpl = np.linspace(4.5, 14.5, 101)
    cauchy_tpl = _cauchy_psd_template(f_tpl, target_f, gamma=1.0)
    prob = FitProblem(
        _make_hopf_net(sc, lengths, omega_init, g_val=0.045, seed=77),
        targets=[
            FeatureTarget("fc_tril", emp_fc[tril], monitor_idx=0, voi=0, loss="pearson", weight=1.0),
            PSDPearsonTarget(
                cauchy_tpl, target_freqs=f_tpl, fs=100.0, lo=4.5, hi=14.5,
                nperseg=256, monitor_idx=1, voi=0, weight=0.25,
            ),
        ],
        params=[
            FitParameter("sh.a", per_node=True, bounds=(-0.30, 0.25)),
            FitParameter("sh.omega", per_node=True, bijector=SigmoidBox(omega_lo, omega_hi)),
            FitParameter("sh.intra.a", bounds=(0.005, 0.15)),
        ],
        monitors=[monitors.Bold(period=800.0), monitors.SubSample(period=10.0)],
        n_steps=11000,
        burn_in_steps=3500,
        seed=77,
    )
    res_opt = RMSPropOptimizer(
        lr=0.025, rho=0.9, max_grad_norm=5.0, lr_multipliers={"sh.omega": 0.15}
    ).run(prob, n_steps=10)
    bold_ts = np.asarray(res_opt.outputs[0][1], dtype=np.float64)[:, 0, :, 0]
    neural_ts = np.asarray(res_opt.outputs[1][1], dtype=np.float64)[:, 0, :, 0]
    fc_opt = _compute_fc(bold_ts)
    rho_fc = _safe_pearson(fc_opt[tril], emp_fc[tril])

    peak_est = _welch_spectral_centroid(neural_ts, fs=100.0, lo=4.5, hi=14.5, nperseg=256)
    psd_r_mean = _welch_psd_pearson_r(neural_ts, target_f, fs=100.0, lo=4.5, hi=14.5, nperseg=256, gamma=1.0)
    rho_f = _safe_pearson(peak_est, target_f)
    rs_f = float(stats.spearmanr(peak_est, target_f).statistic)
    omega_final_hz = np.asarray(res_opt.params["sh.omega"], dtype=np.float64).ravel() * 1000.0 / (2.0 * np.pi)
    domega_mae_hz = float(np.mean(np.abs(omega_final_hz - target_f)))

    return {
        "n_params": prob.layout.dim,
        "res_opt": res_opt,
        "bold_ts": bold_ts,
        "neural_ts": neural_ts,
        "fc_opt": fc_opt,
        "rho_fc": rho_fc,
        "peak_est": peak_est,
        "target_f": target_f,
        "psd_r_mean": psd_r_mean,
        "rho_f": rho_f,
        "rs_f": rs_f,
        "domega_mae_hz": domega_mae_hz,
    }


def plot_fig5_multimodal_hopf(res: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Plot Pille et al. (2026) Fig. 5a–d multimodal SupHopf results."""
    fig = plt.figure(figsize=(12.2, 8.2))
    gs = GridSpec(2, 5, hspace=0.38, wspace=0.52)
    idx_node = 5
    roi_lbl = str(data["region_labels"][idx_node])

    ax_a = fig.add_subplot(gs[0, :3])
    f_sp, t_sp, sxx = signal.spectrogram(
        res["neural_ts"][:, idx_node], fs=100.0, nperseg=128, noverlap=116, nfft=256
    )
    sxx /= max(float(sxx.max()), 1e-12)
    im_a = ax_a.pcolormesh(t_sp, f_sp, sxx, shading="gouraud", cmap="viridis")
    ax_a.set_ylim(0.0, 20.0)
    ax_a.set_xlabel("Time [s]")
    ax_a.set_ylabel("Frequency [Hz]")
    ax_a.set_title(f"a. Spectrogram — {roi_lbl} (RMSProp, $N_\\theta=169$)", fontsize=10.5)
    plt.colorbar(im_a, ax=ax_a, label="Power [a.u.]", shrink=0.9)

    ax_b = fig.add_subplot(gs[0, 3:])
    ax_b.plot([6.0, 12.0], [6.0, 12.0], "k--", lw=1.0)
    ax_b.scatter(res["target_f"], res["peak_est"], s=36, color="#6b7280", edgecolor="white", lw=0.4)
    ax_b.scatter([res["target_f"][idx_node]], [res["peak_est"][idx_node]], s=75, color="#2563eb", marker="s", edgecolor="black", label=roi_lbl)
    ax_b.set_xlabel("Target Peak Frequency [Hz]")
    ax_b.set_ylabel("Fitted Peak Frequency [Hz]")
    ax_b.set_title(rf"b. $\rho_P={res['rho_f']:.2f},\ r_S={res['rs_f']:.2f}$ ($\omega_i$ init at target)", fontsize=9.6)
    ax_b.legend(fontsize=8, loc="upper left")
    ax_b.grid(alpha=0.25)

    ax_c = fig.add_subplot(gs[1, :3])
    t_b = np.arange(res["bold_ts"].shape[0]) * 0.8
    bold_c = res["bold_ts"] - res["bold_ts"].mean(axis=0, keepdims=True)
    ax_c.plot(t_b, bold_c[:, :10], color="#9ca3af", alpha=0.65, lw=0.8)
    ax_c.plot(t_b, bold_c[:, idx_node], color="#2563eb", lw=1.8, label=roi_lbl)
    ax_c.axhline(0.0, color="#6b7280", ls=":", lw=0.8)
    ax_c.set_xlabel("Time [s] (TR = 0.8 s)")
    ax_c.set_ylabel(r"$\Delta$BOLD (mean-centered)")
    ax_c.set_title("c. BOLD Time Courses (18–20 TR, mean-centered)", fontsize=9.8)
    ax_c.legend(fontsize=8, loc="upper right")
    ax_c.grid(alpha=0.25)

    ax_d = fig.add_subplot(gs[1, 3:])
    im_d = ax_d.imshow(_split_fc_matrix(data["emp_fc"], res["fc_opt"]), cmap="cividis", vmin=0.0, vmax=0.9)
    _fc_halo5 = [pe.withStroke(linewidth=2.2, foreground="#111827")]
    ax_d.text(0.76, 0.88, "Target", transform=ax_d.transAxes, fontsize=7.5, color="white", ha="center", fontweight="bold", path_effects=_fc_halo5)
    ax_d.text(0.22, 0.10, "Est.", transform=ax_d.transAxes, fontsize=7.5, color="white", ha="center", fontweight="bold", path_effects=_fc_halo5)
    ax_d.set_xlabel("Region")
    ax_d.set_ylabel("Region")
    ax_d.set_title(rf"d. FC: $\rho_P = {res['rho_fc']:.3f}$ (upper: target, lower: est.)", fontsize=9.2)
    plt.colorbar(im_d, ax=ax_d, fraction=0.046)

    return fig


# ---------------------------------------------------------------------------
# Figure 6 (Paper Fig. 6): C++ Speedups & O(1) Reverse-Mode AD Scaling
# ---------------------------------------------------------------------------

def _bench_single_model(
    model_cls,
    conn: Connectivity,
    max_delay_steps: int,
    sim_length: float = 80.0,
    use_sigmoidal_jr: bool = False,
) -> Tuple[float, int]:
    """Benchmark classic TVB Simulator C++ vs Python Reference with clean near-zero history."""
    n_nodes = conn.weights.shape[0]
    dt = 0.1
    m_probe = model_cls()
    m_probe.configure()
    n_sv = len(m_probe.state_variables)
    ic = np.full((max_delay_steps, n_sv, n_nodes, 1), 1e-2, dtype=np.float64)
    ns = np.array([0.5 * (1e-4 ** 2)])

    def _build(backend_name: str):
        cpl = (
            tvb_coupling.SigmoidalJansenRit(a=np.array([2.0]))
            if use_sigmoidal_jr
            else tvb_coupling.Linear(a=np.array([0.01]))
        )
        return tvb_sim.Simulator(
            model=model_cls(),
            connectivity=conn,
            coupling=cpl,
            integrator=integrators.HeunStochastic(dt=dt, noise=noise.Additive(nsig=ns.copy())),
            monitors=(monitors.SubSample(period=1.0),),
            initial_conditions=ic.copy(),
            simulation_length=sim_length,
            backend=backend_name,
        ).configure()

    _build("cpp").run()  # warmup
    sim_cpp = _build("cpp")
    t0 = time.perf_counter()
    sim_cpp.run()
    t_cpp = time.perf_counter() - t0

    sim_py = _build("python")
    t0 = time.perf_counter()
    sim_py.run()
    t_py = time.perf_counter() - t0
    return float(t_py / max(t_cpp, 1e-6)), n_sv


def _make_bench_conn(data: Dict[str, object], delayed: bool) -> Tuple[Connectivity, int]:
    sc, lengths = data["sc"], data["lengths"]
    conn = Connectivity()
    conn.weights = sc.copy()
    conn.tract_lengths = lengths.copy() if delayed else np.zeros_like(lengths)
    conn.region_labels = np.array(data["region_labels"], dtype="U64")
    conn.centres = np.asarray(data["centroids"], dtype=np.float64)
    conn.speed = np.array([3.0])
    conn.configure()
    max_delay_steps = int(np.ceil(float(lengths.max()) / 3.0 / 0.1)) + 2 if delayed else 1
    return conn, max_delay_steps


def run_fig6_performance_benchmarks(data: Dict[str, object]) -> Dict[str, object]:
    """Benchmark TVB C++ vs Python Reference, sweep scaling, and AD complexity (Fig. 6)."""
    sc = data["sc"]
    conn_nodel, h_nodel = _make_bench_conn(data, delayed=False)
    conn_del, h_del = _make_bench_conn(data, delayed=True)
    bench_models = [
        ("Linear", models.Linear, False),
        ("Kuramoto", models.Kuramoto, False),
        ("ReducedWongWang", models.ReducedWongWang, False),
        ("Generic2dOscillator", models.Generic2dOscillator, False),
        ("SupHopf", models.SupHopf, False),
        ("WilsonCowan", models.WilsonCowan, False),
        ("MontbrioPazoRoxin", models.MontbrioPazoRoxin, False),
        ("ReducedWongWangExcInh", models.ReducedWongWangExcInh, False),
        ("Epileptor2D", models.Epileptor2D, False),
        ("JR (Linear)", models.JansenRit, False),
        ("JR (Sigm.)", models.JansenRit, True),
    ]
    names, n_svs, ratio_nodel, ratio_del = [], [], [], []
    for name, cls, use_sig in bench_models:
        r0, nsv = _bench_single_model(cls, conn_nodel, h_nodel, use_sigmoidal_jr=use_sig)
        r1, _ = _bench_single_model(cls, conn_del, h_del, use_sigmoidal_jr=use_sig)
        names.append(name)
        n_svs.append(nsv)
        ratio_nodel.append(r0)
        ratio_del.append(r1)

    # Parallel batch scaling (amortized ms/sim across batch sizes on DK-84 RWW)
    net_sw = _make_global_rww_net(sc, 0.4, 0.3, seed=42)
    backend.sweep(
        net_sw, 100, params={"rww.intra.a": np.linspace(0.1, 0.7, 16)},
        grid=False, monitors=[monitors.TemporalAverage(period=20.0)], device="cpu",
    )
    batch_sizes = [16, 32, 64, 128, 256]
    sw_per_sim_ms = []
    for n_b in batch_sizes:
        g_sweep = np.linspace(0.1, 0.7, n_b)
        t0 = time.perf_counter()
        backend.sweep(
            net_sw, 800, params={"rww.intra.a": g_sweep},
            grid=False, monitors=[monitors.TemporalAverage(period=20.0)], device="cpu",
        )
        sw_per_sim_ms.append(1000.0 * (time.perf_counter() - t0) / float(n_b))

    # Reverse-mode vs forward-mode directional scaling on DK-84 RWWEIBExpr (N_theta up to 14,028)
    n_nodes = sc.shape[0]
    w_base = (np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)) / float(n_nodes - 1)
    ad_counts = [1, 84, 7056, 14028]
    rev_norm, fwd_est_norm, mem_mb = [], [], []
    tril = np.tril_indices(n_nodes, k=-1)
    w_init_flat = np.ones(n_nodes * (n_nodes - 1), dtype=np.float64)

    param_sets = {
        1: [FitParameter("eib.I_o", bounds=(0.1, 0.6))],
        84: [FitParameter("eib.J_i", per_node=True, bijector=Softplus(0.0))],
        7056: [
            FitParameter("eib.J_i", per_node=True, bijector=Softplus(0.0)),
            FitParameter("eib.intra#0.weights", initial=w_init_flat, weight_mode="multiplicative", bijector=Softplus(0.0)),
        ],
        14028: [
            FitParameter("eib.J_i", per_node=True, bijector=Softplus(0.0)),
            FitParameter("eib.intra#0.weights", initial=w_init_flat, weight_mode="multiplicative", bijector=Softplus(0.0)),
            FitParameter("eib.intra#1.weights", initial=w_init_flat, weight_mode="multiplicative", bijector=Softplus(0.0)),
        ],
    }
    for n_p in ad_counts:
        prob = FitProblem(
            _make_rww_eib_net(w_base, w_base, np.ones(n_nodes)),
            targets=[FeatureTarget("fc_tril", data["emp_fc"][tril], monitor_idx=0, voi=0, loss="mse", options={"fisher_z": False})],
            params=param_sets[n_p],
            monitors=[monitors.Bold(period=720.0)],
            n_steps=800,
            seed=42,
        )
        z0 = prob.initial_z()
        prob.evaluate(z0, compute_grad=False)  # warmup
        t0 = time.perf_counter()
        prob.evaluate(z0, compute_grad=False)
        t_fwd = max(time.perf_counter() - t0, 1e-6)
        t0 = time.perf_counter()
        prob.evaluate(z0, compute_grad=True)
        t_rev = time.perf_counter() - t0
        rev_norm.append(t_rev / t_fwd)
        fwd_est_norm.append(float(n_p))
        est = _cpp.ir.AdjointRunner.estimate_memory_bytes(prob.compiled_net, prob.monitor_plan, prob._build_config(prob.layout.unpack(z0), compute_grad=True))
        mem_mb.append(float(est.total_bytes) / (1024.0 * 1024.0))

    return {
        "names": names,
        "n_svs": np.asarray(n_svs),
        "ratio_nodel": np.asarray(ratio_nodel),
        "ratio_del": np.asarray(ratio_del),
        "batch_sizes": np.asarray(batch_sizes),
        "sw_per_sim_ms": np.asarray(sw_per_sim_ms),
        "ad_counts": np.asarray(ad_counts),
        "rev_norm": np.asarray(rev_norm),
        "fwd_est_norm": np.asarray(fwd_est_norm),
        "mem_mb": np.asarray(mem_mb),
    }


def plot_fig6_performance_benchmarks(res: Dict[str, object]) -> plt.Figure:
    """Plot Pille et al. (2026) Fig. 6a–f TVB C++ performance & AD scaling."""
    fig = plt.figure(figsize=(13.6, 10.2))
    gs = GridSpec(3, 2, height_ratios=[0.95, 1.0, 0.95], hspace=0.72, wspace=0.28)

    ax_a = fig.add_subplot(gs[0, 0])
    bp = ax_a.boxplot([res["ratio_nodel"], res["ratio_del"]], tick_labels=["No Delay", "Delayed"], patch_artist=True)
    for patch, col in zip(bp["boxes"], ["#3b82f6", "#eab308"]):
        patch.set_facecolor(col)
    ax_a.set_ylabel("Speedup Ratio (Python / C++)")
    ax_a.set_title("a. Forward Speedup Across Neural Mass Models", fontsize=10.5)
    ax_a.grid(alpha=0.25, axis="y")

    ax_b = fig.add_subplot(gs[0, 1])
    rng_j = np.random.default_rng(7)
    jx0 = rng_j.uniform(-0.14, 0.14, size=len(res["n_svs"]))
    jx1 = rng_j.uniform(-0.14, 0.14, size=len(res["n_svs"]))
    ax_b.scatter(res["n_svs"] + jx0, res["ratio_nodel"], s=55, color="#3b82f6", edgecolor="black", lw=0.5, label="No Delay")
    ax_b.scatter(res["n_svs"] + jx1, res["ratio_del"], s=55, color="#eab308", marker="s", edgecolor="black", lw=0.5, label="Delayed")
    ax_b.set_xlabel("Number of State Variables (jittered)")
    ax_b.set_ylabel("Speedup Ratio (Python / C++)")
    ax_b.set_title("b. Speedup vs. Model Complexity", fontsize=10.5)
    ax_b.legend(fontsize=8.2)
    ax_b.grid(alpha=0.25)

    ax_c = fig.add_subplot(gs[1, 0])
    x = np.arange(len(res["names"]))
    ax_c.bar(x - 0.18, res["ratio_nodel"], width=0.36, color="#3b82f6", label="No Delay")
    ax_c.bar(x + 0.18, res["ratio_del"], width=0.36, color="#eab308", label="Delayed")
    ax_c.set_xticks(x)
    short_names = {
        "ReducedWongWang": "RWW",
        "Generic2dOscillator": "Gen2dOsc",
        "MontbrioPazoRoxin": "Montbrio",
        "ReducedWongWangExcInh": "RWW-EI",
        "Epileptor2D": "Epi2D",
    }
    ax_c.set_xticklabels([short_names.get(n, n) for n in res["names"]], rotation=30, ha="right", fontsize=8.3)
    ax_c.set_ylabel("Speedup Ratio")
    ax_c.set_title("c. Per-Model Breakdown (DK-84)", fontsize=10.5)
    ax_c.legend(fontsize=8, loc="upper right")
    ax_c.grid(alpha=0.25, axis="y")

    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.plot(res["batch_sizes"], res["sw_per_sim_ms"], "o-", color="#1d4ed8", lw=2.0, ms=6)
    ax_d.set_xscale("log", base=2)
    ax_d.set_xticks(res["batch_sizes"])
    ax_d.set_xticklabels([str(n) for n in res["batch_sizes"]])
    ax_d.set_xlabel("Parallel Simulations (Batch Size)")
    ax_d.set_ylabel("Amortized Time [ms / sim]")
    ax_d.set_title("d. Parallel Sweep Scaling (backend.sweep)", fontsize=10.5)
    ax_d.grid(alpha=0.25, which="both")

    ax_e = fig.add_subplot(gs[2, 0])
    ax_e.loglog(res["ad_counts"], res["fwd_est_norm"], "o--", color="#eab308", lw=1.8, label=r"Forward-mode (theoretical $\mathcal{O}(N_\theta)$)")
    ax_e.loglog(res["ad_counts"], res["rev_norm"], "s-", color="#1d4ed8", lw=2.2, label=r"Reverse-mode C++ BPTT $\approx \mathcal{O}(1)$")
    ax_e.set_xlabel(r"Free Parameters $N_\theta$")
    ax_e.set_ylabel("Time [normalized to fwd]")
    ax_e.set_title("e. AD Time Scaling (1 → 14,028 Params)", fontsize=10.5)
    ax_e.legend(fontsize=8.0)
    ax_e.grid(alpha=0.25, which="both")

    ax_f = fig.add_subplot(gs[2, 1])
    mem = np.asarray(res["mem_mb"], dtype=np.float64)
    ax_f.semilogx(res["ad_counts"], mem, "s-", color="#1d4ed8", lw=2.0)
    ax_f.set_ylim(0.0, max(110.0, float(mem.max()) * 1.2))
    delta_mb = float(mem[-1] - mem[0])
    ax_f.text(
        0.50, 0.25, f"Δ = {delta_mb:+.2f} MB across 1 → 14,028 params\n(checkpointed state tape dominates)",
        transform=ax_f.transAxes, ha="center", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#93c5fd", lw=0.8),
    )
    ax_f.set_xlabel(r"Free Parameters $N_\theta$")
    ax_f.set_ylabel("Estimated Adjoint Memory [MB]")
    ax_f.set_title("f. Reverse-Mode Memory Footprint (DK-84)", fontsize=10.5)
    ax_f.grid(alpha=0.25, which="both")

    return fig


# ---------------------------------------------------------------------------
# Figure 7: Stability (Lyapunov & Adiabatic Scan), Sobol QMC, & Delay-Speed AD
# ---------------------------------------------------------------------------

def run_fig7_stability_and_delay_ad(data: Dict[str, object]) -> Dict[str, object]:
    """Demonstrate adiabatic scan, Lyapunov exponent, Sobol QMC, and CubicHermite cv AD."""
    # 1. Adiabatic scan (tiny noise prevents dead fixed-point lag) + deterministic Lyapunov exponent
    def _build_hopf_det(a_val: float):
        sn = Subnetwork(
            name="h",
            model=models.SupHopf(a=np.array([a_val]), omega=np.array([0.05])),
            scheme=integrators.HeunDeterministic(dt=1.0),
            nnodes=1,
        )
        return NetworkSet(subnets=[sn]).configure()

    def _build_hopf_scan(a_val: float):
        sn = Subnetwork(
            name="h",
            model=models.SupHopf(a=np.array([a_val]), omega=np.array([0.05])),
            scheme=integrators.HeunStochastic(
                dt=1.0,
                noise=noise.Additive(nsig=np.array([0.5 * (0.005 ** 2), 0.5 * (0.005 ** 2)]), noise_seed=7),
            ),
            nnodes=1,
        )
        return NetworkSet(subnets=[sn]).configure()

    a_grid = np.linspace(-0.20, 0.20, 17)
    ic_h = [np.array([[[0.25]], [[0.0]]], dtype=np.float32)]
    scan = adiabatic_scan(_build_hopf_scan, a_grid, step_ms=600.0, skip_ms=400.0, bothways=True, initial_states=ic_h)
    ly_a = np.linspace(-0.20, 0.20, 9)
    ly_vals = [
        maximum_lyapunov_exponent(lambda av=av: _build_hopf_det(av), segment_ms=50.0, n_rescales=12, warmup_ms=400.0, d0=1e-4, initial_states=ic_h).lambda_max_per_ms
        for av in ly_a
    ]

    # 2. Sobol QMC vs Random vs Grid sample coverage in [0, 1]^2
    bnds = {"G": (0.0, 1.0), "w": (0.0, 1.0)}
    sobol = sample_parameter_space(bnds, 64, mode="sobol", seed=42)
    rand = sample_parameter_space(bnds, 64, mode="random", seed=42)

    # 3. Differentiable conduction-velocity AD via CubicHermite (beyond TVB-Optim!)
    w3 = np.array([[0.0, 0.5, 0.25], [0.45, 0.0, 0.4], [0.2, 0.35, 0.0]], dtype=np.float64)
    l3 = np.array([[0.0, 18.0, 24.0], [18.0, 0.0, 15.0], [24.0, 15.0, 0.0]], dtype=np.float64)
    x0_3 = np.array([[[0.55], [0.15], [0.35]]], dtype=np.float32)

    def _net_cv(cv_val: float):
        sn = Subnetwork(
            name="rww",
            model=models.ReducedWongWang(I_o=np.array([0.36]), tau_s=np.array([15.0])),
            scheme=integrators.HeunDeterministic(dt=1.0),
            nnodes=3,
        )
        sn.projections = [intra(sn, "S", "S", weights=sp.csr_matrix(w3), lengths=sp.csr_matrix(l3), cv=cv_val, coupling=Linear(a=np.array([1.2])))]
        return NetworkSet(subnets=[sn]).configure()

    _, y_true = simulate(_net_cv(3.0), monitors=[monitors.Raw()], n_steps=60, initial_states=[x0_3])[0]
    prob_cv = FitProblem(
        _net_cv(1.6),
        targets=[TrajectoryTarget(y_true)],
        params=[FitParameter("conduction_speed", bounds=(0.8, 6.0))],
        monitors=[monitors.Raw()],
        n_steps=60,
        initial_states=[x0_3],
    )
    cv_hist = []
    res_cv = AdamWOptimizer(lr=0.11, total_steps=25).run(
        prob_cv, n_steps=25, callback=lambda _i, _l, z_c: cv_hist.append(float(np.asarray(prob_cv.params_dict(z_c)["conduction_speed"]).ravel()[0]))
    )
    cv_hist_arr = np.asarray(cv_hist, dtype=np.float64)
    cv_best_idx = int(np.argmin(res_cv.history_loss)) if len(res_cv.history_loss) else 0

    return {
        "scan": scan,
        "ly_a": ly_a,
        "ly_vals": np.asarray(ly_vals),
        "sobol": sobol,
        "rand": rand,
        "cv_hist": cv_hist_arr,
        "cv_loss_hist": np.asarray(res_cv.history_loss),
        "cv_best_idx": cv_best_idx,
        "cv_final": float(np.asarray(res_cv.params["conduction_speed"]).ravel()[0]),
        "cv_last": float(cv_hist_arr[-1]) if cv_hist_arr.size else 1.6,
    }


def plot_fig7_stability_and_delay_ad(res: Dict[str, object]) -> plt.Figure:
    """Plot adiabatic scan, Lyapunov spectrum, Sobol QMC, and CubicHermite cv AD."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))

    # Panel A: Adiabatic scan + Lyapunov exponent
    sc = res["scan"]
    n_up = sc.n_up
    axes[0].plot(sc.param_values[:n_up], sc.temporal_max[:n_up], color="#1d4ed8", lw=1.8, label="Max (up)")
    axes[0].plot(sc.param_values[:n_up], sc.temporal_min[:n_up], color="#1d4ed8", lw=1.8, ls="--", label="Min (up)")
    axes[0].plot(sc.param_values[n_up:], sc.temporal_max[n_up:], color="#dc2626", lw=1.3, alpha=0.80, label="Max (down)")
    axes[0].plot(sc.param_values[n_up:], sc.temporal_min[n_up:], color="#dc2626", lw=1.3, ls="--", alpha=0.80, label="Min (down)")
    axes[0].axvline(0.0, color="#6b7280", ls=":", lw=1.0)
    axes[0].set_xlabel(r"Bifurcation Parameter $a$")
    axes[0].set_ylabel("Envelope $x$")
    ax0_t = axes[0].twinx()
    ax0_t.plot(res["ly_a"], res["ly_vals"], "ko-", ms=4, lw=1.2, label=r"$\lambda_{\max}$")
    ax0_t.set_ylabel(r"$\lambda_{\max}\ [\mathrm{ms}^{-1}]$")
    axes[0].set_title(r"a. Adiabatic Scan & $\lambda_{\max}$ (Eq. 15)", fontsize=10.5)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = ax0_t.get_legend_handles_labels()
    axes[0].legend(h0 + h1, l0 + l1, fontsize=7.5, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel B: Sobol QMC vs Random sampling
    axes[1].scatter(res["rand"]["G"], res["rand"]["w"], s=28, color="#f59e0b", alpha=0.7, label="Random (N=64)")
    axes[1].scatter(res["sobol"]["G"], res["sobol"]["w"], s=28, color="#1d4ed8", marker="s", alpha=0.85, label="Sobol QMC (N=64)")
    axes[1].set_xlabel(r"$G$")
    axes[1].set_ylabel(r"$w$")
    axes[1].set_title("b. Low-Discrepancy Sobol Exploration", fontsize=10.5)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.25)

    # Panel C: Differentiable conduction velocity via CubicHermite (beyond TVB-Optim!)
    it = np.arange(len(res["cv_hist"]))
    best_idx = int(res.get("cv_best_idx", int(np.argmin(res["cv_loss_hist"]))))
    cv_last = float(res.get("cv_last", res["cv_hist"][-1]))
    axes[2].plot(it, res["cv_hist"], "o-", color="#059669", lw=2.0, ms=4.2, label=r"Iter $v_c$ (final %.2f)" % cv_last)
    axes[2].scatter([best_idx], [res["cv_final"]], marker="*", s=160, color="#ef4444", edgecolor="black", zorder=6,
                    label=f"Best iter {best_idx}: {res['cv_final']:.2f}")
    axes[2].axhline(3.0, color="#111827", ls="--", lw=1.5, label="True $v_c = 3.0$ mm/ms")
    axes[2].set_xlabel("AdamW Iteration (0 = init)")
    axes[2].set_ylabel("Conduction Speed [mm/ms]")
    axes[2].set_title(f"c. CubicHermite AD (best={res['cv_final']:.2f}, last={cv_last:.2f})", fontsize=9.8)
    axes[2].legend(fontsize=7.8, loc="lower right")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    return fig
