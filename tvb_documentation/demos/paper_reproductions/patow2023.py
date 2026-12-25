# -*- coding: utf-8 -*-
"""Helpers for reproducing Patow et al. (2023), Alzheimers Res Ther 15:210.

Whole-brain modeling of the differential influences of amyloid-beta and tau in
Alzheimer's disease.
Uses heterogeneous ``models.SupHopf``, optional tau-scaled SC disconnection proxy,
a 2D Vulkan grid sweep (``grid=True, device="vulkan:0"``),
``apply_balloon_windkessel(..., preset="stephan2007_3t")`` BOLD synthesis,
``tvb.analyzers.fcd`` (``compute_fc``, ``compute_ph_fcd``, ``fcd_ks_distance``),
and ``tvb.simulator.fit`` isolate-pruned neural-FC MSE ``G_opt`` optimization fed directly into the
HC/MCI/AD stage ablations.
"""

from __future__ import annotations

import os
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import pearsonr

from tvb.analyzers import fcd, fmri_balloon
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
from tvb.simulator.fit import CustomTarget, FitParameter, FitProblem, ScipyOptimizer
from paper_reproductions.data_utils import compose_paired_figure

# Resting-state fMRI Hopf carrier frequency: 0.05 Hz in rad/ms (~3.14e-4 rad/ms)
OMEGA_RS_RAD_MS = 2.0 * np.pi * 0.05e-3
TRUE_PARAMS = {"a0": -0.08, "b_abeta": 0.16, "b_tau": -0.14, "c_tau": 0.80, "G": 0.45}
BOLD_PRESET = "stephan2007_3t"
TR_MS = 720.0

REF_FIG_CANDIDATES = (
    "figures/Patow_2023_ref_fig.jpg",
    "tvb_documentation/demos/figures/Patow_2023_ref_fig.jpg",
)
OUT_FIG_PATH = str(
    pathlib.Path(__file__).resolve().parents[1]
    / "figures"
    / "reproduce_Patow_2023_alzheimers_abeta_tau.png"
)


def _upper_tri(mat: np.ndarray, k: int = 1) -> np.ndarray:
    idx = np.triu_indices(mat.shape[0], k=k)
    return mat[idx]


def _normalize_sc(w: np.ndarray) -> np.ndarray:
    ws = 0.5 * (w + w.T)
    np.fill_diagonal(ws, 0.0)
    return ws / (ws.sum(axis=1).max() + 1e-12)


def _build_protein_maps(labels: np.ndarray, centres: np.ndarray) -> dict:
    """Construct Braak-staged synthetic A-beta & tau maps (proxy for ADNI PET)."""
    n = len(labels)
    lbls = [str(x).upper() for x in labels]
    ab_base = np.zeros(n, dtype=np.float64)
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
    dmat = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    kern = np.exp(-(dmat / 35.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    ab_base = kern @ ab_base
    tau_base = kern @ tau_base
    ab_base = (ab_base - ab_base.min()) / (np.ptp(ab_base) + 1e-12)
    tau_base = (tau_base - tau_base.min()) / (np.ptp(tau_base) + 1e-12)
    # Realistic Braak staging: amyloid accumulates strongly by MCI while tau surges in AD
    return {
        "HC": {"abeta": 0.20 * ab_base, "tau": 0.10 * tau_base},
        "MCI": {"abeta": 0.75 * ab_base, "tau": 0.22 * tau_base},
        "AD": {"abeta": 0.90 * ab_base, "tau": 0.95 * tau_base},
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


def _compute_bold_and_metrics(x_ts: np.ndarray, dt_ms: float, tr_ms: float = TR_MS) -> tuple:
    """Convert neural ``(T, N)`` activity to BOLD via ``stephan2007_3t`` preset, then FC & phFCD."""
    x_safe = np.clip(np.nan_to_num(x_ts, nan=0.0, posinf=2.0, neginf=-2.0), -2.0, 2.0)
    _, bold = fmri_balloon.apply_balloon_windkessel(
        x_safe, dt_ms=dt_ms, tr_ms=tr_ms, preset=BOLD_PRESET, drive_scale=0.8, substeps=2
    )
    bold = np.nan_to_num(bold, nan=0.0)
    burn = min(15, bold.shape[0] // 5)
    b = bold[burn:]
    fc = fcd.compute_fc(b)
    fcd_mat, _ = fcd.compute_ph_fcd(
        b, discard_offset=2, avg_window=3, tr_s=tr_ms / 1000.0, band=(0.02, 0.10)
    )
    return bold, fc, fcd_mat


def _simulate_suphopf_stage(
    data: dict,
    a_vec: np.ndarray,
    w_eff: np.ndarray,
    g_val: float,
    sim_len_ms: float = 140000.0,
    seed: int = 123,
) -> tuple:
    """Run one stochastic heterogeneous ``SupHopf`` simulation and return ``(neural_fc, bold, fc, fcd)``."""
    n_reg = data["n_regions"]
    sc = connectivity.Connectivity(
        weights=w_eff,
        tract_lengths=data["lengths"],
        centres=data["centres"],
        region_labels=data["labels"],
        speed=np.array([10.0]),
    )
    sc.configure()
    omega = np.full(n_reg, OMEGA_RS_RAD_MS, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ic = rng.normal(0.0, 0.08, size=(1, 2, n_reg, 1))
    sim = simulator.Simulator(
        model=models.SupHopf(a=a_vec, omega=omega),
        connectivity=sc,
        coupling=coupling.Linear(a=np.array([g_val])),
        integrator=integrators.HeunStochastic(
            dt=1.0,
            noise=noise.Additive.from_sigma(np.array([0.02, 0.02]), noise_seed=seed),
        ),
        monitors=(monitors.TemporalAverage(period=20.0),),
        initial_conditions=ic,
    )
    sim.configure()
    _, y = sim.run(simulation_length=sim_len_ms)[0]
    x_ts = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    neural_fc = fcd.compute_fc(x_ts[min(750, len(x_ts) // 5) :])
    bold, fc, fcd_mat = _compute_bold_and_metrics(x_ts, dt_ms=20.0, tr_ms=TR_MS)
    return neural_fc, bold, fc, fcd_mat


def _fcd_ks_distance(fcd_sim: np.ndarray, fcd_emp: np.ndarray) -> float:
    return float(fcd.fcd_ks_distance(_upper_tri(fcd_sim, k=3), _upper_tri(fcd_emp, k=3)))


def _fc_pearson(fc_sim: np.ndarray, fc_emp: np.ndarray) -> float:
    u, v = _upper_tri(fc_sim), _upper_tri(fc_emp)
    if np.std(u) < 1e-10 or np.std(v) < 1e-10:
        return 0.0
    r = float(pearsonr(u, v).statistic)
    return 0.0 if not np.isfinite(r) else r


def generate_synthetic_cohort_targets(data: dict) -> dict:
    """Create ground-truth HC/MCI/AD target BOLD FC, neural FC & phFCD (synthetic ADNI proxy)."""
    targets = {}
    true_params = dict(TRUE_PARAMS)
    for idx, stage in enumerate(("HC", "MCI", "AD")):
        ab = data["stages"][stage]["abeta"]
        tau = data["stages"][stage]["tau"]
        a_vec = true_params["a0"] + true_params["b_abeta"] * ab + true_params["b_tau"] * tau
        w_eff = data["weights_norm"] * np.exp(-true_params["c_tau"] * 0.5 * (tau[:, None] + tau[None, :]))
        neural_fc, bold, fc, fcd_mat = _simulate_suphopf_stage(
            data, a_vec, w_eff, true_params["G"], sim_len_ms=140000.0, seed=100 + idx
        )
        targets[stage] = {
            "neural_fc": neural_fc,
            "bold": bold,
            "fc": fc,
            "fcd": fcd_mat,
            "fcd_offdiag_std": float(np.std(_upper_tri(fcd_mat, k=3))),
            "a_true": a_vec,
            "w_eff": w_eff,
        }
    return {"stages": targets, "true_params": true_params}


def run_vulkan_2d_grid_sweep(data: dict, targets: dict) -> dict:
    """Stochastic 2D grid sweep over ``(G, a_0)`` vs HC target FC & phFCD KS on Vulkan."""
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
            dt=1.0, noise=noise.Additive.from_sigma(np.array([0.02, 0.02]), noise_seed=42)
        ),
        monitors=(monitors.TemporalAverage(period=20.0),),
    )
    sim.configure()
    rng = np.random.default_rng(7)
    ic = rng.normal(0.0, 0.08, size=sim.current_state.shape)
    g_grid = np.linspace(0.08, 0.72, 12)
    a0_grid = np.linspace(-0.22, 0.12, 12)
    sim_len_ms = 120000.0

    res = backend.sweep(
        sim,
        simulation_length=sim_len_ms,
        device="vulkan:0",
        grid=True,
        warmup=True,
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
        _, fc_m, fcd_m = _compute_bold_and_metrics(traces[m], dt_ms=20.0, tr_ms=TR_MS)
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
        "n_runs": n_g * n_a,
        "nstep": int(sim_len_ms / 1.0),
    }


def _evaluate_model_variant(
    data: dict,
    targets: dict,
    stage: str,
    b_ab: float,
    b_tau: float,
    c_tau: float,
    g_val: float,
    n_seeds: int = 5,
) -> dict:
    """Evaluate a protein-burden model variant across ``n_seeds`` stochastic realizations."""
    ab = data["stages"][stage]["abeta"]
    tau = data["stages"][stage]["tau"]
    a_vec = TRUE_PARAMS["a0"] + b_ab * ab + b_tau * tau
    w_eff = data["weights_norm"] * np.exp(-c_tau * 0.5 * (tau[:, None] + tau[None, :]))
    fc_rs, ks_vals = [], []
    fc_last, fcd_last = None, None
    for s_idx in range(n_seeds):
        _, _, fc, fcd_mat = _simulate_suphopf_stage(
            data, a_vec, w_eff, g_val=g_val, sim_len_ms=140000.0, seed=2023 + s_idx * 31
        )
        fc_rs.append(_fc_pearson(fc, targets["stages"][stage]["fc"]))
        ks_vals.append(_fcd_ks_distance(fcd_mat, targets["stages"][stage]["fcd"]))
        fc_last, fcd_last = fc, fcd_mat
    return {
        "fc_r": float(np.tanh(np.arctanh(np.clip(fc_rs, -0.999999, 0.999999)).mean())),
        "fc_r_std": float(np.std(fc_rs)),
        "fcd_ks": float(np.mean(ks_vals)),
        "fcd_ks_std": float(np.std(ks_vals)),
        "fc": fc_last,
        "fcd": fcd_last,
    }


def _prune_isolated_nodes(data: dict) -> np.ndarray:
    """Return indices of connected nodes (dropping zero-row-sum isolates such as ``rCC``/``lCC``)."""
    return np.where(np.asarray(data["weights_norm"], dtype=np.float64).sum(axis=1) >= 1e-12)[0]


def build_g_fit_problem(data: dict, targets: dict) -> FitProblem:
    """Build a modality-matched, isolate-pruned neural-FC ``FitProblem`` on the ``Aβ+τ`` HC model.

    Drops zero-row-sum isolated nodes (``rCC``, ``lCC`` in ``connectivity_76``) whose
    spurious near-zero correlations otherwise inflate ``neural_fc`` off-diagonal variance
    ~55×, uses a held-out PRNG seed (``200`` vs target generation ``100``), and fits a
    differentiable upper-triangle FC-MSE ``CustomTarget`` (since identical-frequency
    ``SupHopf`` ``Pearson r`` saturates near ``0.999``).
    """
    hc_target = targets["stages"]["HC"]
    keep_idx = _prune_isolated_nodes(data)
    n_reg = int(keep_idx.size)
    w_eff = np.asarray(hc_target["w_eff"], dtype=np.float64)[np.ix_(keep_idx, keep_idx)]
    lengths = np.asarray(data["lengths"], dtype=np.float64)[np.ix_(keep_idx, keep_idx)]
    centres = np.asarray(data["centres"], dtype=np.float64)[keep_idx]
    labels = np.asarray(data["labels"])[keep_idx]
    a_vec = np.asarray(hc_target["a_true"], dtype=np.float64)[keep_idx]
    sc = connectivity.Connectivity(
        weights=w_eff,
        tract_lengths=lengths,
        centres=centres,
        region_labels=labels,
        speed=np.array([10.0]),
    )
    sc.configure()
    # Held-out seed (200) independent of generate_synthetic_cohort_targets (100)
    rng = np.random.default_rng(200)
    ic = rng.normal(0.0, 0.08, size=(1, 2, n_reg, 1))
    sim = simulator.Simulator(
        model=models.SupHopf(a=a_vec, omega=np.full(n_reg, OMEGA_RS_RAD_MS)),
        connectivity=sc,
        coupling=coupling.Linear(a=np.array([0.35])),
        integrator=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive.from_sigma(np.array([0.02, 0.02]), noise_seed=200)
        ),
        monitors=(monitors.TemporalAverage(period=20.0),),
        initial_conditions=ic,
    )
    sim.configure()
    tgt_fc = np.asarray(hc_target["neural_fc"], dtype=np.float64)[np.ix_(keep_idx, keep_idx)]
    iu = np.triu_indices(n_reg, k=1)
    tgt_vec = tgt_fc[iu]
    burn_in = 750

    def _fc_mse_loss(y: np.ndarray):
        x = np.asarray(y[burn_in:, 0, :, 0], dtype=np.float64)
        xc = x - x.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.maximum(np.sum(xc * xc, axis=0), 1e-18))
        xn = xc / sd
        fc = xn.T @ xn
        diff = fc[iu] - tgt_vec
        loss = float(np.mean(diff * diff))
        g_fc = np.zeros_like(fc)
        g_fc[iu] = (2.0 / float(diff.size)) * diff
        g_fc = g_fc + g_fc.T
        g_xn = xn @ g_fc
        dot = np.sum(g_xn * xn, axis=0, keepdims=True)
        g_xc = (g_xn - xn * dot) / sd
        g_x = g_xc - g_xc.mean(axis=0, keepdims=True)
        g_full = np.zeros_like(y, dtype=np.float64)
        g_full[burn_in:, 0, :, 0] = g_x
        return loss, g_full

    _fc_mse_loss.__name__ = "pruned_neural_fc_mse"
    target = CustomTarget(fn=_fc_mse_loss, monitor_idx=0)
    return FitProblem(
        sim,
        targets=[target],
        params=[FitParameter("coupling.a", initial=0.35, bounds=(0.15, 0.70))],
        simulation_length=90000.0,
        seed=200,
    )


def fit_and_ablate_stages(data: dict, targets: dict, n_seeds: int = 5) -> dict:
    """Fit ``G_opt`` on isolate-pruned ``Aβ+τ`` HC neural FC and feed ``G_opt`` into stage ablations.

    Note: because the synthetic AD target is generated from ``Aβ+τ``, ablating ``Aβ`` in the
    ``τ only`` variant drives mean ``a_i`` to ``-0.13`` with ~25% ``W_eff`` SC loss, making
    ``τ only`` worst in AD (unlike Patow et al. 2023 Fig. 2F where empirical ``τ`` ties ``Aβ+τ``).
    """
    problem = build_g_fit_problem(data, targets)
    res_fit = ScipyOptimizer(method="L-BFGS-B", maxiter=12).run(problem)
    g_opt = float(np.asarray(res_fit.params["coupling.a"]).ravel()[0])
    fit_info = {
        "g_opt": g_opt,
        "loss": float(res_fit.loss),
        "n_iter": int(res_fit.n_iter),
        "method": "tvb.simulator.fit.FitProblem + ScipyOptimizer (L-BFGS-B, pruned-74 neural FC MSE)",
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
            name: _evaluate_model_variant(data, targets, stage, *pars, g_val=g_opt, n_seeds=n_seeds)
            for name, pars in variants.items()
        }
    return {
        "fit_info": fit_info,
        "ablation": ablation,
        "variants": list(variants.keys()),
        "n_seeds": n_seeds,
    }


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
    badge = f"{sweep_res['device_used']} (Philox): {sweep_res['gpu_s']:.2f}s ({sweep_res['n_runs']}×120s)"
    ax.text(
        1.0, 1.06, badge, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
        color="white", bbox=dict(boxstyle="round,pad=0.24", fc="#0f172a", alpha=0.88),
    )
    ax.set_xlabel("Bifurcation offset $a_0$")
    ax.set_ylabel("Global coupling $G$")
    ax.set_title("A. 2D Sweep (phFCD KS)", fontsize=10, fontweight="bold", loc="left", pad=18)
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
    g_opt = fit_res["fit_info"]["g_opt"]
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_ylabel("phFCD KS Distance (mean ± SD, lower = better)")
    ax.set_title(f"C. Aβ vs. τ Ablation ($G_{{opt}}$={g_opt:.2f}, n={fit_res.get('n_seeds', 5)} seeds)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)


def _plot_protein_trajectories(ax, data: dict) -> None:
    stages = ["HC", "MCI", "AD"]
    ab_means = [data["stages"][s]["abeta"].mean() for s in stages]
    tau_means = [data["stages"][s]["tau"].mean() for s in stages]
    a0, b_ab, b_tau, c_tau = TRUE_PARAMS["a0"], TRUE_PARAMS["b_abeta"], TRUE_PARAMS["b_tau"], TRUE_PARAMS["c_tau"]
    a_ab = [(a0 + b_ab * data["stages"][s]["abeta"]).mean() for s in stages]
    a_tau = [(a0 + b_tau * data["stages"][s]["tau"]).mean() for s in stages]
    a_net = [(a0 + b_ab * data["stages"][s]["abeta"] + b_tau * data["stages"][s]["tau"]).mean() for s in stages]
    sc_keep = [
        float(np.exp(-c_tau * 0.5 * (data["stages"][s]["tau"][:, None] + data["stages"][s]["tau"][None, :])).mean()) * 100.0
        for s in stages
    ]
    x = np.arange(len(stages))
    ax.plot(x, a_ab, "-o", color="#f59e0b", lw=2.0, label=f"Aβ shift ({a0:+.2f}+{b_ab:.2f}·Aβ)")
    ax.plot(x, a_tau, "-s", color="#16a34a", lw=2.0, label=f"τ shift ({a0:+.2f}{b_tau:+.2f}·τ)")
    ax.plot(x, a_net, "-D", color="#0f172a", lw=2.2, label="Net Aβ+τ")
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
    ax.legend(h1 + h2, l1 + l2, fontsize=6.7, loc="lower left", frameon=True)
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
        "Patow et al. (2023) Reproduction — Differential Aβ & τ in Alzheimer's (Stochastic SupHopf + Stephan-2007 BOLD)",
        fontsize=11.8, fontweight="bold", y=0.985,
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
            "This TVB Reproduction (SupHopf + stephan2007_3t BOLD)\n"
            "2D (G, a₀) Sweep, Neural-FC FitProblem & 5-Seed Ablations"
        ),
        layout="horizontal",
        figsize=(16.0, 6.2),
    )
