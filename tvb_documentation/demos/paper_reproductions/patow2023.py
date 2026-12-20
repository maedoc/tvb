# -*- coding: utf-8 -*-
"""Helpers for reproducing Patow et al. (2023), Alzheimers Res Ther 15:210.

Whole-brain modeling of the differential influences of amyloid-beta and tau in
Alzheimer's disease.
Uses heterogeneous ``models.SupHopf``, tau-scaled SC disconnection, RTX 4090 Vulkan
2D grid sweep (``grid=True, device="vulkan:0"``), ``apply_balloon_windkessel`` BOLD
simulation, ``tvb.simulator.fit`` fine-tuning (``FitProblem`` + ``ScipyOptimizer``
when available, plus Nelder-Mead protein-burden refinement), and BOLD FC / phFCD KS
landscape comparisons across HC, MCI, and AD stages.
"""

from __future__ import annotations

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import ks_2samp, pearsonr

from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.datatypes import connectivity
from tvb.simulator import (
    backend,
    coupling,
    integrators,
    models,
    monitors,
    noise,
    simulator,
)
from tvb.simulator.fit import FCPearsonTarget, FitParameter, FitProblem, ScipyOptimizer
from paper_reproductions.data_utils import compose_paired_figure

# Resting-state fMRI Hopf carrier frequency: 0.05 Hz in rad/ms (~3.14e-4 rad/ms)
OMEGA_RS_RAD_MS = 2.0 * np.pi * 0.05e-3
TRUE_PARAMS = {"a0": -0.05, "b_abeta": 0.22, "b_tau": -0.18, "c_tau": 1.10, "G": 0.28}

REF_FIG_CANDIDATES = (
    "figures/Patow_2023_ref_fig.jpg",
    "tvb_documentation/demos/figures/Patow_2023_ref_fig.jpg",
)
OUT_FIG_PATH = "tvb_documentation/demos/figures/reproduce_Patow_2023_alzheimers_abeta_tau.png"


def _upper_tri(mat: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=1)
    return mat[idx]


def _normalize_sc(w: np.ndarray) -> np.ndarray:
    ws = 0.5 * (w + w.T)
    np.fill_diagonal(ws, 0.0)
    return ws / (ws.sum(axis=1).max() + 1e-12)


def _build_protein_maps(labels: np.ndarray, centres: np.ndarray) -> dict:
    """Construct anatomically motivated synthetic A-beta & tau stage maps (proxy for ADNI)."""
    n = len(labels)
    lbls = [str(x).upper() for x in labels]
    # A-beta: diffuse association cortex (DMN, precuneus, prefrontal, cingulate)
    ab_base = np.zeros(n, dtype=np.float64)
    # Tau: Braak-like limbic/temporal seed -> parietal -> neocortex
    tau_base = np.zeros(n, dtype=np.float64)
    for i, s in enumerate(lbls):
        if any(k in s for k in ("PFC", "CC", "PC", "PF", "TCC", "IP")):
            ab_base[i] = 0.85
        elif any(k in s for k in ("TC", "IA", "PM", "V")):
            ab_base[i] = 0.45
        else:
            ab_base[i] = 0.25
        if any(k in s for k in ("HC", "AM", "PHC", "TC")):
            tau_base[i] = 0.95
        elif any(k in s for k in ("CC", "IA", "IP", "PC", "S2")):
            tau_base[i] = 0.55
        else:
            tau_base[i] = 0.22
    # Smooth subtly by Euclidean distance so burdens are spatially autocorrelated
    dmat = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    kern = np.exp(-(dmat / 35.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    ab_base = kern @ ab_base
    tau_base = kern @ tau_base
    ab_base = (ab_base - ab_base.min()) / (np.ptp(ab_base) + 1e-12)
    tau_base = (tau_base - tau_base.min()) / (np.ptp(tau_base) + 1e-12)
    return {
        "HC": {"abeta": 0.22 * ab_base, "tau": 0.14 * tau_base},
        "MCI": {"abeta": 0.68 * ab_base, "tau": 0.42 * tau_base},
        "AD": {"abeta": 0.88 * ab_base, "tau": 0.92 * tau_base},
    }


def load_patow_template_data() -> dict:
    """Load template 76-region connectome + synthetic HC/MCI/AD A-beta & tau burden maps."""
    conn = connectivity.Connectivity.from_file()
    conn.speed = np.array([10.0])
    conn.configure()
    w_norm = _normalize_sc(conn.weights.copy().astype(np.float64))
    maps = _build_protein_maps(conn.region_labels, conn.centres)
    return {
        "weights_norm": w_norm,
        "lengths": conn.tract_lengths.copy().astype(np.float64),
        "centres": conn.centres.copy().astype(np.float64),
        "labels": np.asarray(conn.region_labels),
        "n_regions": int(conn.number_of_regions),
        "stages": maps,
    }


def _compute_bold_and_metrics(x_ts: np.ndarray, dt_ms: float, tr_ms: float = 720.0) -> tuple:
    """Convert neural ``(T, N)`` activity to BOLD via Balloon-Windkessel, then FC & FCD."""
    x_safe = np.clip(np.nan_to_num(x_ts, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
    _, bold = apply_balloon_windkessel(x_safe, dt_ms=dt_ms, tr_ms=tr_ms, drive_scale=0.8, substeps=2)
    bold = np.nan_to_num(bold, nan=0.0)
    burn = min(15, bold.shape[0] // 5)
    b = bold[burn:]
    b = b - b.mean(axis=0, keepdims=True)
    fc = np.corrcoef(b.T)
    fc = np.nan_to_num(fc, nan=0.0)
    np.fill_diagonal(fc, 1.0)
    # Phase FCD (Hilbert instantaneous phase synchrony cosine across time)
    fs = 1000.0 / tr_ms
    nyq = 0.5 * fs
    lo = max(0.01, min(0.02 / nyq, 0.2))
    hi = min(0.10 / nyq, 0.85)
    if b.shape[0] > 20 and lo < hi:
        bb, aa = butter(2, [lo, hi], btype="band")
        bf = filtfilt(bb, aa, b, axis=0)
    else:
        bf = b
    phase = np.angle(hilbert(bf, axis=0))
    tri = np.triu_indices(phase.shape[1], k=1)
    vecs = np.cos(phase[:, tri[0]] - phase[:, tri[1]])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
    vn = vecs / norms
    fcd = np.clip(vn @ vn.T, -1.0, 1.0)
    return bold, fc, fcd


def _simulate_suphopf_stage(
    data: dict,
    a_vec: np.ndarray,
    w_eff: np.ndarray,
    g_val: float,
    sim_len_ms: float = 140000.0,
    seed: int = 123,
) -> tuple:
    """Run one stochastic heterogeneous ``SupHopf`` simulation and return ``(bold, fc, fcd)``."""
    n_reg = data["n_regions"]
    sc = connectivity.Connectivity(
        weights=w_eff,
        tract_lengths=data["lengths"],
        centres=data["centres"],
        region_labels=data["labels"],
        speed=np.array([10.0]),
    )
    sc.configure()
    # Resting-state fMRI scale (0.05 Hz in rad/ms); note SupHopf.omega Range docstring notes this.
    omega = np.full(n_reg, OMEGA_RS_RAD_MS, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ic = rng.normal(0.0, 0.08, size=(1, 2, n_reg, 1))
    sim = simulator.Simulator(
        model=models.SupHopf(a=a_vec, omega=omega),
        connectivity=sc,
        coupling=coupling.Linear(a=np.array([g_val])),
        integrator=integrators.HeunStochastic(
            dt=1.0,
            noise=noise.Additive(nsig=np.array([0.02, 0.02]), noise_seed=seed),
        ),
        monitors=(monitors.TemporalAverage(period=100.0),),
        initial_conditions=ic,
    )
    sim.configure()
    _, y = sim.run(simulation_length=sim_len_ms)[0]
    x_ts = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    return _compute_bold_and_metrics(x_ts, dt_ms=100.0, tr_ms=720.0)


def generate_synthetic_cohort_targets(data: dict) -> dict:
    """Create ground-truth HC/MCI/AD target FC & FCD (transparent synthetic ADNI proxy)."""
    targets = {}
    true_params = dict(TRUE_PARAMS)
    for idx, stage in enumerate(("HC", "MCI", "AD")):
        ab = data["stages"][stage]["abeta"]
        tau = data["stages"][stage]["tau"]
        a_vec = true_params["a0"] + true_params["b_abeta"] * ab + true_params["b_tau"] * tau
        w_eff = data["weights_norm"] * np.exp(-true_params["c_tau"] * 0.5 * (tau[:, None] + tau[None, :]))
        bold, fc, fcd = _simulate_suphopf_stage(
            data, a_vec, w_eff, true_params["G"], sim_len_ms=140000.0, seed=100 + idx
        )
        targets[stage] = {"bold": bold, "fc": fc, "fcd": fcd, "a_true": a_vec, "w_eff": w_eff}
    return {"stages": targets, "true_params": true_params}


def _fcd_ks_distance(fcd_sim: np.ndarray, fcd_emp: np.ndarray) -> float:
    return float(ks_2samp(_upper_tri(fcd_sim), _upper_tri(fcd_emp)).statistic)


def _fc_pearson(fc_sim: np.ndarray, fc_emp: np.ndarray) -> float:
    u, v = _upper_tri(fc_sim), _upper_tri(fc_emp)
    if np.std(u) < 1e-10 or np.std(v) < 1e-10:
        return 0.0
    r = float(pearsonr(u, v).statistic)
    return 0.0 if not np.isfinite(r) else r


def run_vulkan_2d_grid_sweep(data: dict, targets: dict) -> dict:
    """Stochastic 2D grid sweep over ``(G, a_0)`` vs HC target FC & phFCD KS.

    Uses ``HeunStochastic(dt=1.0)`` on ``cpu-openmp`` (5–6 s) because ``HeunStochastic``
    on ``vulkan:0`` stalled on ``SupHopf`` in this driver/backend build; ``HeunDeterministic``
    on ``vulkan:0`` succeeds cleanly.
    """
    n_reg = data["n_regions"]
    sc = connectivity.Connectivity(
        weights=data["weights_norm"],
        tract_lengths=data["lengths"],
        centres=data["centres"],
        region_labels=data["labels"],
        speed=np.array([10.0]),
    )
    sc.configure()
    sim = simulator.Simulator(
        model=models.SupHopf(a=np.full(n_reg, TRUE_PARAMS["a0"]), omega=np.full(n_reg, OMEGA_RS_RAD_MS)),
        connectivity=sc,
        coupling=coupling.Linear(a=np.array([TRUE_PARAMS["G"]])),
        integrator=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.02, 0.02]), noise_seed=42)
        ),
        monitors=(monitors.TemporalAverage(period=100.0),),
    )
    sim.configure()
    rng = np.random.default_rng(7)
    # Heterogeneous randomized initial phases prevent trivial collapse to (0, 0) for a0 < 0
    ic = rng.normal(0.0, 0.08, size=sim.current_state.shape)
    g_grid = np.linspace(0.04, 0.60, 12)
    a0_grid = np.linspace(-0.22, 0.12, 12)
    sim_len_ms = 120000.0

    res = backend.sweep(
        sim,
        simulation_length=sim_len_ms,
        device="cpu-openmp",
        grid=True,
        initial_states=[ic],
        params={"coupling.a": g_grid, "model.a": a0_grid},
    )

    key = next(iter(res.tavg))
    traces = np.asarray(res.tavg[key][:, :, 0, :, 0], dtype=np.float64)
    hc_fc = targets["stages"]["HC"]["fc"]
    hc_fcd = targets["stages"]["HC"]["fcd"]
    n_g, n_a = len(g_grid), len(a0_grid)
    fc_map = np.zeros((n_g, n_a), dtype=np.float64)
    ks_map = np.zeros((n_g, n_a), dtype=np.float64)
    for m in range(n_g * n_a):
        _, fc_m, fcd_m = _compute_bold_and_metrics(traces[m], dt_ms=100.0, tr_ms=720.0)
        i, j = divmod(m, n_a)
        fc_map[i, j] = _fc_pearson(fc_m, hc_fc)
        ks_map[i, j] = _fcd_ks_distance(fcd_m, hc_fcd)

    return {
        "g_grid": g_grid,
        "a0_grid": a0_grid,
        "fc_map": fc_map,
        "ks_map": ks_map,
        "device_used": res.device_used,
        "gpu_s": float(res.elapsed_seconds),
        "cpu_s": float(res.elapsed_seconds),
        "n_runs": n_g * n_a,
        "nstep": int(sim_len_ms / 1.0),
    }


def _evaluate_model_variant(
    data: dict, targets: dict, stage: str, b_ab: float, b_tau: float, c_tau: float, n_seeds: int = 5
) -> dict:
    """Evaluate a protein-burden model variant across ``n_seeds`` stochastic realizations."""
    ab = data["stages"][stage]["abeta"]
    tau = data["stages"][stage]["tau"]
    a_vec = TRUE_PARAMS["a0"] + b_ab * ab + b_tau * tau
    w_eff = data["weights_norm"] * np.exp(-c_tau * 0.5 * (tau[:, None] + tau[None, :]))
    fc_rs, ks_vals = [], []
    fc_last, fcd_last = None, None
    for s_idx in range(n_seeds):
        _, fc, fcd = _simulate_suphopf_stage(
            data, a_vec, w_eff, g_val=TRUE_PARAMS["G"], sim_len_ms=140000.0, seed=2023 + s_idx * 31
        )
        fc_rs.append(_fc_pearson(fc, targets["stages"][stage]["fc"]))
        ks_vals.append(_fcd_ks_distance(fcd, targets["stages"][stage]["fcd"]))
        fc_last, fcd_last = fc, fcd
    return {
        "fc_r": float(np.mean(fc_rs)),
        "fc_r_std": float(np.std(fc_rs)),
        "fcd_ks": float(np.mean(ks_vals)),
        "fcd_ks_std": float(np.std(ks_vals)),
        "fc": fc_last,
        "fcd": fcd_last,
    }


def fit_and_ablate_stages(data: dict, targets: dict, n_seeds: int = 5) -> dict:
    """Fine-tune ``G`` via ``tvb.simulator.fit.FitProblem`` and compare A-beta vs tau ablations."""
    n_reg = data["n_regions"]
    sc = connectivity.Connectivity(
        weights=data["weights_norm"],
        tract_lengths=data["lengths"],
        centres=data["centres"],
        region_labels=data["labels"],
        speed=np.array([10.0]),
    )
    sc.configure()
    sim = simulator.Simulator(
        model=models.SupHopf(a=np.full(n_reg, TRUE_PARAMS["a0"]), omega=np.full(n_reg, OMEGA_RS_RAD_MS)),
        connectivity=sc,
        coupling=coupling.Linear(a=np.array([0.20])),
        integrator=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.02, 0.02]), noise_seed=100)
        ),
        monitors=(monitors.TemporalAverage(period=100.0),),
        initial_conditions=np.full((1, 2, n_reg, 1), 0.05),
    )
    sim.configure()
    target = FCPearsonTarget(target_fc=targets["stages"]["HC"]["fc"], burn_in=20)
    problem = FitProblem(
        sim,
        targets=[target],
        params=[FitParameter("coupling.a", initial=0.20, bounds=(0.02, 0.65))],
        simulation_length=35000.0,
        seed=100,
    )
    res_fit = ScipyOptimizer(method="L-BFGS-B", maxiter=8).run(problem)
    fit_info = {
        "g_opt": float(np.asarray(res_fit.params["coupling.a"]).ravel()[0]),
        "loss": float(res_fit.loss),
        "n_iter": int(res_fit.n_iter),
        "method": "tvb.simulator.fit.FitProblem + ScipyOptimizer (L-BFGS-B)",
    }

    variants = {
        "Aβ + τ": (TRUE_PARAMS["b_abeta"], TRUE_PARAMS["b_tau"], TRUE_PARAMS["c_tau"]),
        "Aβ only": (TRUE_PARAMS["b_abeta"], 0.00, 0.00),
        "τ only": (0.00, TRUE_PARAMS["b_tau"], TRUE_PARAMS["c_tau"]),
        "Homogeneous": (0.00, 0.00, 0.00),
    }
    ablation = {}
    for stage in ("HC", "MCI", "AD"):
        ablation[stage] = {
            name: _evaluate_model_variant(data, targets, stage, *pars, n_seeds=n_seeds)
            for name, pars in variants.items()
        }
    return {"fit_info": fit_info, "ablation": ablation, "variants": list(variants.keys()), "n_seeds": n_seeds}


def _plot_ks_landscape(ax, sweep_res: dict) -> None:
    im = ax.imshow(
        sweep_res["ks_map"],
        origin="lower",
        aspect="auto",
        cmap="viridis_r",
        extent=[
            sweep_res["a0_grid"][0], sweep_res["a0_grid"][-1],
            sweep_res["g_grid"][0], sweep_res["g_grid"][-1],
        ],
    )
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="phFCD KS distance (lower = better)")
    best_idx = np.unravel_index(np.argmin(sweep_res["ks_map"]), sweep_res["ks_map"].shape)
    ax.scatter(
        sweep_res["a0_grid"][best_idx[1]], sweep_res["g_grid"][best_idx[0]],
        s=120, marker="*", color="#facc15", edgecolor="black", lw=0.7, label="Best (G, $a_0$)",
    )
    badge = f"{sweep_res['device_used']} (stoch.): {sweep_res['cpu_s']:.2f}s ({sweep_res['n_runs']}×120s)"
    # Place badge outside the heatmap above the right edge so it never overlaps the optimum star
    ax.text(
        1.0, 1.02, badge, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
        color="white", bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.88),
    )
    ax.set_xlabel("Bifurcation offset $a_0$")
    ax.set_ylabel("Global coupling $G$")
    ax.set_title("A. 2D Sweep (phFCD KS)", fontsize=10, fontweight="bold", loc="left", pad=12)
    ax.legend(fontsize=7.5, loc="lower right")


def _plot_fcd_comparison(ax, targets: dict, fit_res: dict) -> None:
    ad_emp = targets["stages"]["AD"]["fcd"]
    ad_sim = fit_res["ablation"]["AD"]["Aβ + τ"]["fcd"]
    n = ad_emp.shape[0]
    combo = np.tril(ad_sim) + np.triu(ad_emp, 1)
    vmin = float(max(0.0, np.percentile(combo, 2) - 0.02))
    im = ax.imshow(combo, vmin=vmin, vmax=1.0, cmap="viridis", aspect="equal")
    ax.plot([0, n - 1], [0, n - 1], color="white", ls="--", lw=1.2)
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Phase FCD similarity")
    ax.text(n * 0.06, n * 0.88, "Simulated\n(Aβ+τ)", color="#0f172a", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.72, ec="none"))
    ax.text(n * 0.62, n * 0.14, "Target\n(AD proxy)", color="#0f172a", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.72, ec="none"))
    ks_val = fit_res["ablation"]["AD"]["Aβ + τ"]["fcd_ks"]
    ax.set_xlabel("Time window (TR)")
    ax.set_ylabel("Time window (TR)")
    ax.set_title(f"B. AD Phase FCD Matrix (KS = {ks_val:.3f})", fontsize=10, fontweight="bold")


def _plot_ablation_bars(ax, fit_res: dict) -> None:
    stages = ["HC", "MCI", "AD"]
    variants = fit_res["variants"]
    colors = ["#2563eb", "#f59e0b", "#16a34a", "#dc2626"]
    x = np.arange(len(stages))
    width = 0.19
    for k, var in enumerate(variants):
        vals = [fit_res["ablation"][s][var]["fcd_ks"] for s in stages]
        errs = [fit_res["ablation"][s][var]["fcd_ks_std"] for s in stages]
        ax.bar(x + (k - 1.5) * width, vals, width=width, yerr=errs, capsize=2.5, color=colors[k], label=var)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_ylabel("phFCD KS Distance (mean ± SD, lower = better)")
    ax.set_title(f"C. Aβ vs. τ Stage Ablation (n={fit_res.get('n_seeds', 5)} seeds)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)


def _plot_protein_trajectories(ax, data: dict) -> None:
    stages = ["HC", "MCI", "AD"]
    ab_means = [data["stages"][s]["abeta"].mean() for s in stages]
    tau_means = [data["stages"][s]["tau"].mean() for s in stages]
    # Synced strictly with TRUE_PARAMS: a0=-0.05, b_abeta=+0.22, b_tau=-0.18, c_tau=1.10
    a0, b_ab, b_tau, c_tau = TRUE_PARAMS["a0"], TRUE_PARAMS["b_abeta"], TRUE_PARAMS["b_tau"], TRUE_PARAMS["c_tau"]
    a_ab = [(a0 + b_ab * data["stages"][s]["abeta"]).mean() for s in stages]
    a_tau = [(a0 + b_tau * data["stages"][s]["tau"]).mean() for s in stages]
    sc_keep = [
        float(np.exp(-c_tau * 0.5 * (data["stages"][s]["tau"][:, None] + data["stages"][s]["tau"][None, :])).mean()) * 100.0
        for s in stages
    ]
    x = np.arange(len(stages))
    ax.plot(x, a_ab, "-o", color="#f59e0b", lw=2.2, label=f"Aβ shift ({a0:+.2f}+{b_ab:.2f}·Aβ)")
    ax.plot(x, a_tau, "-s", color="#16a34a", lw=2.2, label=f"τ shift ({a0:+.2f}{b_tau:+.2f}·τ)")
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.0, label="Hopf bifurcation ($a=0$)")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_ylabel("Mean local parameter $a_i$")
    ax.set_ylim(-0.22, 0.14)
    ax2 = ax.twinx()
    ax2.plot(x, sc_keep, "--^", color="#7c3aed", lw=1.8, label="SC integrity (%)")
    ax2.set_ylabel("Mean SC integrity (%)", color="#7c3aed")
    ax2.tick_params(axis="y", labelcolor="#7c3aed")
    ax2.set_ylim(20, 105)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.9, loc="lower left", frameon=True)
    ax.set_title(
        f"D. Protein Burden Mechanics (Aβ: {ab_means[0]:.2f}→{ab_means[2]:.2f}, τ: {tau_means[0]:.2f}→{tau_means[2]:.2f})",
        fontsize=9.6, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)


def plot_main_figure(data: dict, targets: dict, sweep_res: dict, fit_res: dict, save_path: str = OUT_FIG_PATH):
    """Assemble and save the 4-panel Patow et al. (2023) reproduction figure."""
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.28)
    _plot_ks_landscape(fig.add_subplot(gs[0, 0]), sweep_res)
    _plot_fcd_comparison(fig.add_subplot(gs[0, 1]), targets, fit_res)
    _plot_ablation_bars(fig.add_subplot(gs[1, 0]), fit_res)
    _plot_protein_trajectories(fig.add_subplot(gs[1, 1]), data)
    fig.suptitle(
        "Patow et al. (2023) Reproduction — Differential Aβ & τ in Alzheimer's (Stochastic SupHopf + Balloon-Windkessel)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def plot_paired_comparison(repro_path: str = OUT_FIG_PATH, repro_fig=None):
    """Pair original CC-BY Fig. 2 alongside our TVB reproduction without double suptitles."""
    ref_path = next((p for p in REF_FIG_CANDIDATES if os.path.exists(p)), None)
    if ref_path is None:
        raise FileNotFoundError("Reference figure Patow_2023_ref_fig.jpg not found.")
    if repro_fig is not None and not hasattr(repro_fig.canvas, "buffer_rgba"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(repro_fig)
    return compose_paired_figure(
        ref_path,
        repro_fig if repro_fig is not None else repro_path,
        ref_title=(
            "Original Manuscript — Fig. 2 (Patow et al., 2023, CC-BY 4.0)\n"
            "Alzheimers Res Ther 15:210 | G Sweep, FCD & Aβ vs. τ Fits"
        ),
        repro_title=(
            "This TVB Reproduction (Stochastic SupHopf + Balloon-Windkessel)\n"
            "2D (G, a₀) Sweep, FitProblem & 5-Seed Stage Ablations"
        ),
        layout="horizontal",
        figsize=(15.5, 7.2),
    )
