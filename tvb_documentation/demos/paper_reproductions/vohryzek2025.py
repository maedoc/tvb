# -*- coding: utf-8 -*-
"""Helpers for reproducing Vohryzek et al. (2025), PNAS 122(1):e2415102122."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert
from scipy.stats import ks_2samp, pearsonr
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

from paper_reproductions.pang2023 import DampedWaveModeExpr


def _norm_connectome(w: np.ndarray) -> np.ndarray:
    """Symmetrize, zero diagonal, and normalize rows by max row sum."""
    mat = 0.5 * (w + w.T)
    np.fill_diagonal(mat, 0.0)
    rs = float(mat.sum(axis=1).max())
    if rs > 1e-12:
        mat = mat / rs
    return mat


def _build_lr_ablation(
    edr_local: np.ndarray,
    d_euc: np.ndarray,
    lr_edges: np.ndarray,
    lr_weights: np.ndarray,
    mode: str,
    th_dis: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct EDR+LR matrix or specificity ablation (greedy distance-matched rewired / random LR)."""
    n = edr_local.shape[0]
    out = edr_local.copy()
    if mode == "empirical":
        for (i, j), wt in zip(lr_edges, lr_weights):
            out[i, j] += wt
            out[j, i] += wt
        return _norm_connectome(out)

    # Candidate upper-triangular pairs at long range (d > th_dis mm) not already in empirical LR.
    emp_set = {(int(i), int(j)) for i, j in lr_edges}
    cand = [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if d_euc[i, j] > th_dis and (i, j) not in emp_set
    ]
    cand_arr = np.array(cand, dtype=int)
    cand_d = d_euc[cand_arr[:, 0], cand_arr[:, 1]]

    if mode == "rewired":
        # Greedy distance-matched rewiring: pick closest-distance unused LR edge for each empirical LR.
        used = np.zeros(len(cand_arr), dtype=bool)
        for (i, j), wt in zip(lr_edges, lr_weights):
            diffs = np.abs(cand_d - d_euc[i, j]) + used * 1e6
            pick = int(np.argmin(diffs))
            used[pick] = True
            a, b = cand_arr[pick]
            out[a, b] += wt
            out[b, a] += wt
    else:
        # Random LR edges with equal count and weight distribution.
        picks = rng.choice(len(cand_arr), size=len(lr_edges), replace=False)
        for pick, wt in zip(picks, lr_weights):
            a, b = cand_arr[pick]
            out[a, b] += wt
            out[b, a] += wt
    return _norm_connectome(out)


def build_edr_and_lr_connectomes(
    lam_edr: float = 0.12, lam_edr_lr: float = 0.162, th_dis: float = 40.0, lr_frac: float = 0.04
) -> Dict[str, object]:
    """Build pure EDR, empirical EDR+LR, and LR specificity ablation connectomes."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.speed = np.array([4.0])
    conn.configure()

    n = conn.number_of_regions
    sc_raw = _norm_connectome(conn.weights.copy())
    centres = conn.centres.astype(np.float64)
    d_euc = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    rng = np.random.default_rng(2025)

    # Pure EDR continuous (lambda = 0.12 mm^-1, Vohryzek et al. 2025).
    edr_cont = _norm_connectome(np.exp(-lam_edr * d_euc))

    # Pure EDR binary (probabilistic sampling with p = exp(-0.12 * d)).
    p_bin = np.exp(-lam_edr * d_euc)
    np.fill_diagonal(p_bin, 0.0)
    p_bin /= max(float(p_bin.max()), 1e-8)
    u = rng.random((n, n))
    u = np.triu(u, 1) + np.triu(u, 1).T
    edr_bin = _norm_connectome((u < p_bin).astype(np.float64))

    # Fit local EDR base for EDR+LR (lambda = 0.162 mm^-1) + rare empirical LR exceptions (d > 40 mm).
    edr_base = np.exp(-lam_edr_lr * d_euc)
    np.fill_diagonal(edr_base, 0.0)
    edr_base /= float(edr_base.sum(axis=1).max())

    iu, ju = np.triu_indices(n, k=1)
    lr_mask = d_euc[iu, ju] > th_dis
    lr_candidates = np.column_stack([iu[lr_mask], ju[lr_mask]])
    lr_sc_vals = sc_raw[lr_candidates[:, 0], lr_candidates[:, 1]]
    n_lr = max(8, int(round(lr_frac * len(lr_candidates))))
    top_idx = np.argsort(lr_sc_vals)[-n_lr:]
    lr_edges = lr_candidates[top_idx]
    lr_weights = lr_sc_vals[top_idx] * 0.65

    edr_lr = _build_lr_ablation(edr_base, d_euc, lr_edges, lr_weights, "empirical", th_dis, rng)
    edr_lr_rewired = _build_lr_ablation(edr_base, d_euc, lr_edges, lr_weights, "rewired", th_dis, rng)
    edr_lr_random = _build_lr_ablation(edr_base, d_euc, lr_edges, lr_weights, "random", th_dis, rng)

    short_only = sc_raw.copy()
    short_only[d_euc > th_dis] = 0.0
    short_only = _norm_connectome(short_only)

    return {
        "conn_base": conn,
        "sc_emp": sc_raw,
        "d_euc": d_euc,
        "th_dis": th_dis,
        "lr_edges": lr_edges,
        "n_lr": n_lr,
        "n_regions": n,
        "priors": {
            "EDR_cont": edr_cont,
            "EDR_bin": edr_bin,
            "EDR_LR": edr_lr,
            "Rewired_LR": edr_lr_rewired,
            "Random_LR": edr_lr_random,
            "Short_only": short_only,
        },
        "lr_pair_mask": d_euc > th_dis,
    }


def _make_conn(base: Connectivity, weights: np.ndarray) -> Connectivity:
    """Clone connectivity topology with a custom weight matrix."""
    c = Connectivity(
        weights=weights.astype(np.float64),
        tract_lengths=base.tract_lengths.copy(),
        region_labels=base.region_labels.copy(),
        centres=base.centres.copy(),
        speed=np.array([4.0]),
    )
    c.configure()
    return c


def _fc_matrix(ts: np.ndarray) -> np.ndarray:
    fc = np.corrcoef(ts.T)
    fc = np.nan_to_num(fc, nan=0.0)
    np.fill_diagonal(fc, 0.0)
    return fc


def _compute_fcd(ts: np.ndarray, win: int = 24, step: int = 4) -> np.ndarray:
    """Sliding-window dynamic functional connectivity (FCD) matrix."""
    n_t, n_r = ts.shape
    iu = np.triu_indices(n_r, k=1)
    vecs = []
    for s in range(0, n_t - win + 1, step):
        fc = _fc_matrix(ts[s : s + win])
        vecs.append(fc[iu])
    arr = np.asarray(vecs)
    if len(arr) < 3:
        return np.eye(max(len(arr), 1))
    fcd = np.corrcoef(arr)
    return np.nan_to_num(fcd, nan=0.0)


def _dynamic_metrics(ts: np.ndarray, d_euc: np.ndarray) -> Dict[str, object]:
    """Compute Kuramoto metastability and scale-dependent turbulent synchrony dispersion."""
    phases = np.angle(hilbert(ts - ts.mean(axis=0, keepdims=True), axis=0))
    order = np.abs(np.mean(np.exp(1j * phases), axis=1))
    metastability = float(np.std(order))
    synchrony = float(np.mean(order))

    lambdas = np.array([0.02, 0.04, 0.08, 0.12, 0.18, 0.24])
    turb = np.zeros(len(lambdas), dtype=np.float64)
    exp_i = np.exp(1j * phases)
    for li, lam in enumerate(lambdas):
        k = np.exp(-lam * d_euc)
        np.fill_diagonal(k, 1.0)
        k /= k.sum(axis=1, keepdims=True)
        local_r = np.abs(exp_i @ k.T)
        turb[li] = float(np.std(local_r))
    return {
        "metastability": metastability,
        "synchrony": synchrony,
        "turb_lambdas": lambdas,
        "turb_profile": turb,
        "turb_mean": float(turb.mean()),
    }


def _run_suphopf_sim(
    conn: Connectivity, g_val: float, a_val: float, length_ms: float = 60_000.0, seed: int = 101
) -> np.ndarray:
    """Run stochastic SupHopf simulation on C++ backend and return (T, R) x-series."""
    rng = np.random.default_rng(seed)
    ic = rng.uniform(-0.08, 0.08, size=(1, 2, conn.number_of_regions, 1))
    mod = models.SupHopf(a=np.array([a_val]), omega=np.array([0.02]))
    sim = simulator.Simulator(
        model=mod,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([g_val])),
        integrator=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.012, 0.012]), noise_seed=seed)
        ),
        monitors=(monitors.TemporalAverage(period=50.0),),
        initial_conditions=ic,
        backend="cpp",
    )
    sim.configure()
    [(_, y)] = sim.run(simulation_length=length_ms)
    return y[120:, 0, :, 0]  # drop first 6 s transient


def _eval_prior_multiseed(
    base: Connectivity,
    w: np.ndarray,
    d_euc: np.ndarray,
    iu: Tuple[np.ndarray, np.ndarray],
    lr_iu: np.ndarray,
    fc_gt: np.ndarray,
    fcd_gt_tri: np.ndarray,
    seeds: Tuple[int, ...],
) -> Dict[str, object]:
    """Evaluate a connectome prior across multiple noise seeds and return mean/SD metrics."""
    c = _make_conn(base, w)
    fc_rs, lr_rs, ks_vals, metas, turbs, profiles = [], [], [], [], [], []
    fc_sum = np.zeros_like(fc_gt)
    turb_lams = None
    for sd in seeds:
        ts = _run_suphopf_sim(c, g_val=0.30, a_val=-0.02, length_ms=60_000.0, seed=sd)
        fc = _fc_matrix(ts)
        fc_sum += fc
        fcd = _compute_fcd(ts)
        fcd_tri = fcd[np.triu_indices(fcd.shape[0], k=1)]
        dyn = _dynamic_metrics(ts, d_euc)
        fc_rs.append(float(pearsonr(fc[iu], fc_gt[iu]).statistic))
        lr_rs.append(float(pearsonr(fc[iu][lr_iu], fc_gt[iu][lr_iu]).statistic))
        ks_vals.append(float(ks_2samp(fcd_gt_tri, fcd_tri).statistic))
        metas.append(float(dyn["metastability"]))
        turbs.append(float(dyn["turb_mean"]))
        profiles.append(dyn["turb_profile"])
        turb_lams = dyn["turb_lambdas"]
    prof_arr = np.asarray(profiles)
    return {
        "fc": fc_sum / len(seeds),
        "fc_r": float(np.mean(fc_rs)),
        "fc_r_sd": float(np.std(fc_rs)),
        "fc_lr_r": float(np.mean(lr_rs)),
        "fc_lr_r_sd": float(np.std(lr_rs)),
        "fcd_ks": float(np.mean(ks_vals)),
        "fcd_ks_sd": float(np.std(ks_vals)),
        "metastability": float(np.mean(metas)),
        "turb_mean": float(np.mean(turbs)),
        "turb_lambdas": turb_lams,
        "turb_profile": prof_arr.mean(axis=0),
        "turb_profile_sd": prof_arr.std(axis=0),
    }


def run_vulkan_suphopf_sweeps(setup: Dict[str, object], n_seeds: int = 3) -> Dict[str, object]:
    """Run RTX 4090 Vulkan SupHopf (G, a) sweeps for EDR_cont vs EDR_LR + 3-seed prior evaluation."""
    base = setup["conn_base"]
    d_euc = setup["d_euc"]
    n = setup["n_regions"]
    iu = np.triu_indices(n, k=1)
    lr_iu = d_euc[iu] > setup["th_dis"]

    # Ground-truth empirical-SC proxy dynamics (independent noise seed; neural proxy, no BOLD).
    gt_conn = _make_conn(base, setup["sc_emp"])
    ts_gt = _run_suphopf_sim(gt_conn, g_val=0.30, a_val=-0.02, length_ms=80_000.0, seed=999)
    fc_gt = _fc_matrix(ts_gt)
    fcd_gt = _compute_fcd(ts_gt)
    fcd_gt_tri = fcd_gt[np.triu_indices(fcd_gt.shape[0], k=1)]
    dyn_gt = _dynamic_metrics(ts_gt, d_euc)

    g_vals = np.linspace(0.02, 0.45, 10)
    a_vals = np.linspace(-0.25, 0.08, 8)
    sweep_keys = ("EDR_cont", "EDR_LR")
    vulkan_grids: Dict[str, Dict[str, object]] = {}
    t_total = 0.0
    dev_used = "unknown"

    x0 = np.full((2, n, 1), 0.05, dtype=np.float32)
    for k_idx, key in enumerate(sweep_keys):
        c = _make_conn(base, setup["priors"][key])
        mod = models.SupHopf(a=np.array([-0.02]), omega=np.array([0.02]))
        sim = simulator.Simulator(
            model=mod,
            connectivity=c,
            coupling=coupling.Linear(a=np.array([0.2])),
            integrator=integrators.HeunStochastic(
                dt=1.0, noise=noise.Additive(nsig=np.array([0.012, 0.012]))
            ),
            monitors=(monitors.TemporalAverage(period=50.0),),
        )
        sim.configure()
        t0 = time.perf_counter()
        res = nb.sweep(
            sim,
            simulation_length=4_000.0,
            initial_states=[x0],
            grid=True,
            device="vulkan:0",
            monitor_period_ms=50.0,
            burn_in_ms=500.0,
            warmup=(k_idx == 0),
            seed=2025 + k_idx,
            **{"coupling.a": g_vals, "model.a": a_vals},
        )
        dt_s = time.perf_counter() - t0
        t_total += dt_s
        dev_used = str(res.device_used)
        std_map = res.grid_view("std").mean(axis=-1)
        vulkan_grids[key] = {"std_map": std_map, "elapsed_s": dt_s, "g_vals": g_vals, "a_vals": a_vals}

    # Evaluate detailed FC, LR-FC, FCD KS, metastability, and turbulence across all 6 priors (n_seeds).
    summary: Dict[str, Dict[str, object]] = {}
    for idx, (key, w) in enumerate(setup["priors"].items()):
        seeds = tuple(200 + idx * 10 + s for s in range(n_seeds))
        summary[key] = _eval_prior_multiseed(base, w, d_euc, iu, lr_iu, fc_gt, fcd_gt_tri, seeds)

    return {
        "device_used": dev_used,
        "vulkan_total_s": t_total,
        "vulkan_points": len(sweep_keys) * len(g_vals) * len(a_vals),
        "vulkan_grids": vulkan_grids,
        "fc_gt": fc_gt,
        "dyn_gt": dyn_gt,
        "summary": summary,
        "n_seeds": n_seeds,
    }


def _graph_laplacian_modes(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute full eigendecomposition of symmetric graph Laplacian L = D - W."""
    deg = w.sum(axis=1)
    lap = np.diag(deg) - w
    evals, evecs = np.linalg.eigh(lap)
    order = np.argsort(np.maximum(evals, 0.0))
    return np.maximum(evals[order], 0.0), evecs[:, order]


def run_wave_manifold_analysis(
    setup: Dict[str, object], sweep_res: Dict[str, object], n_seeds: int = 3
) -> Dict[str, object]:
    """Compare low-dimensional eigenmode reconstruction & seeded ExprVm wave fit across all 6 priors."""
    n = setup["n_regions"]
    iu = np.triu_indices(n, k=1)
    lr_iu = setup["d_euc"][iu] > setup["th_dis"]
    fc_gt = sweep_res["fc_gt"]

    mode_keys = tuple(setup["priors"].keys())
    n_grid = np.arange(2, n + 1, 2)
    fc_lr_recon: Dict[str, np.ndarray] = {}
    fc_all_recon: Dict[str, np.ndarray] = {}
    wave_fc_r: Dict[str, float] = {}
    wave_fc_r_sd: Dict[str, float] = {}

    for k_idx, key in enumerate(mode_keys):
        evals, evecs = _graph_laplacian_modes(setup["priors"][key])
        # Low-rank projection of empirical-SC target FC matrix: P_k FC_gt P_k.
        rec_all, rec_lr = [], []
        for k in n_grid:
            u = evecs[:, :k]
            f_rec = u @ (u.T @ fc_gt @ u) @ u.T
            np.fill_diagonal(f_rec, 0.0)
            rec_all.append(float(pearsonr(f_rec[iu], fc_gt[iu]).statistic))
            rec_lr.append(float(pearsonr(f_rec[iu][lr_iu], fc_gt[iu][lr_iu]).statistic))
        fc_all_recon[key] = np.array(rec_all)
        fc_lr_recon[key] = np.array(rec_lr)

        # Simulate damped wave model (TVB ExprVm) in the modal basis of each connectome with explicit noise_seed.
        w_mod = DampedWaveModeExpr(
            gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=evals * 0.01
        )
        sn = Subnetwork(
            name=f"wave_{key}",
            model=w_mod,
            scheme=integrators.HeunStochastic(
                dt=2.0, noise=noise.Additive(nsig=np.array([0.0, 0.15]))
            ),
            nnodes=n,
        )
        msim = MosaicSimulator(
            nets=NetworkSet(subnets=[sn]),
            monitors=[monitors.TemporalAverage(period=50.0)],
            simulation_length=40_000.0,
            backend="cpp",
        )
        rs_seed = []
        for s_idx in range(n_seeds):
            [(_, y)] = msim.run(
                initial_conditions=[np.zeros((2, n, 1))],
                noise_seed=2025 + k_idx * 10 + s_idx,
            )
            ts_node = y[40:, 0, :, 0] @ evecs.T
            fc_w = _fc_matrix(ts_node)
            rs_seed.append(float(pearsonr(fc_w[iu][lr_iu], fc_gt[iu][lr_iu]).statistic))
        wave_fc_r[key] = float(np.mean(rs_seed))
        wave_fc_r_sd[key] = float(np.std(rs_seed))

    return {
        "n_grid": n_grid,
        "fc_all_recon": fc_all_recon,
        "fc_lr_recon": fc_lr_recon,
        "wave_fc_r": wave_fc_r,
        "wave_fc_r_sd": wave_fc_r_sd,
    }


def plot_vohryzek_results(
    setup: Dict[str, object], sweep_res: Dict[str, object], man_res: Dict[str, object]
) -> plt.Figure:
    """Plot 2x4 summary figure for Vohryzek et al. (2025) reproduction."""
    fig = plt.figure(figsize=(15.6, 7.8))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.58, left=0.06, right=0.97, top=0.89, bottom=0.11)
    colors = {
        "EDR_cont": "#1f77b4",
        "EDR_bin": "#6baed6",
        "EDR_LR": "#d62728",
        "Rewired_LR": "#ff7f0e",
        "Random_LR": "#9467bd",
        "Short_only": "#7f7f7f",
    }

    # Panel A: EDR+LR connectome matrix with LR exceptions highlighted.
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(np.log1p(10.0 * setup["priors"]["EDR_LR"]), cmap="magma")
    ax0.set(title=f"EDR+LR prior (+{setup['n_lr']} LR edges)", xlabel="Region", ylabel="Region")
    cb0 = fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
    cb0.set_label("log(1 + 10·W)", fontsize=8)

    # Panel B-C: Vulkan SupHopf (G, a) std landscapes with shared vmin/vmax.
    vk_vmin = min(float(sweep_res["vulkan_grids"][k]["std_map"].min()) for k in ("EDR_cont", "EDR_LR"))
    vk_vmax = max(float(sweep_res["vulkan_grids"][k]["std_map"].max()) for k in ("EDR_cont", "EDR_LR"))
    for col, key in enumerate(["EDR_cont", "EDR_LR"], start=1):
        ax = fig.add_subplot(gs[0, col])
        ginfo = sweep_res["vulkan_grids"][key]
        im = ax.imshow(
            ginfo["std_map"],
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=vk_vmin,
            vmax=vk_vmax,
            extent=[ginfo["a_vals"][0], ginfo["a_vals"][-1], ginfo["g_vals"][0], ginfo["g_vals"][-1]],
        )
        ax.set(
            title=f"Vulkan SupHopf std: {key}",
            xlabel="Bifurcation param a",
            ylabel="Coupling G",
        )
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Mean SD x", fontsize=7.5)

    # Panel D: LR-FC correlation bar chart (mean ± SD across seeds) for all 6 priors.
    ax_bar = fig.add_subplot(gs[0, 3])
    names = list(sweep_res["summary"].keys())
    lr_vals = [sweep_res["summary"][k]["fc_lr_r"] for k in names]
    lr_sds = [sweep_res["summary"][k]["fc_lr_r_sd"] for k in names]
    ax_bar.barh(names, lr_vals, xerr=lr_sds, capsize=3, color=[colors[k] for k in names], ecolor="0.2")
    ax_bar.set(
        xlabel=f"LR-FC r (d > {setup['th_dis']:.0f} mm)",
        title=f"LR-exception FC fit ({sweep_res['n_seeds']} seeds)",
    )
    ax_bar.grid(axis="x", alpha=0.25)

    # Panel E: Whole-brain FC r vs FCD KS distance scatter.
    ax_sc = fig.add_subplot(gs[1, 0])
    for k in names:
        s = sweep_res["summary"][k]
        ax_sc.scatter(s["fcd_ks"], s["fc_r"], s=95, color=colors[k], label=k, edgecolor="black", lw=0.6)
    ax_sc.set(xlabel="FCD KS distance (lower better)", ylabel="Whole-brain FC r", title="FC vs FCD fit")
    ax_sc.legend(fontsize=6.5, frameon=False)
    ax_sc.grid(alpha=0.25)

    # Panel F: Turbulent / scale-dependent synchrony hierarchy profile.
    ax_tb = fig.add_subplot(gs[1, 1])
    for k in ("EDR_cont", "EDR_LR", "Rewired_LR", "Random_LR"):
        s = sweep_res["summary"][k]
        ax_tb.plot(s["turb_lambdas"], s["turb_profile"], "o-", ms=3.5, lw=1.7, color=colors[k], label=k)
    gt = sweep_res["dyn_gt"]
    ax_tb.plot(gt["turb_lambdas"], gt["turb_profile"], "k--", lw=1.6, label="Target SC")
    ax_tb.set(xlabel=r"Spatial decay $\lambda$ (mm$^{-1}$)", ylabel=r"Sync dispersion $\sigma_\lambda$", title="Turbulent hierarchy")
    ax_tb.legend(fontsize=6.5, frameon=False)
    ax_tb.grid(alpha=0.25)

    # Panel G: Low-dimensional LR-FC reconstruction vs number of modes (with legend).
    ax_m = fig.add_subplot(gs[1, 2])
    ng = man_res["n_grid"]
    for k in ("EDR_cont", "EDR_LR", "Rewired_LR", "Random_LR"):
        ax_m.plot(ng, man_res["fc_lr_recon"][k], lw=1.8, color=colors[k], label=k)
    ax_m.set(xlabel="Number of eigenmodes", ylabel="LR-FC recon r", title="Low-dim manifold gain")
    ax_m.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax_m.grid(alpha=0.25)

    # Panel H: ExprVm damped wave model LR-FC r (mean ± SD across seeds, all 6 priors).
    ax_w = fig.add_subplot(gs[1, 3])
    wkeys = list(setup["priors"].keys())
    ax_w.bar(
        range(len(wkeys)),
        [man_res["wave_fc_r"][k] for k in wkeys],
        yerr=[man_res["wave_fc_r_sd"][k] for k in wkeys],
        capsize=2.5,
        color=[colors[k] for k in wkeys],
        ecolor="0.2",
    )
    ax_w.set_xticks(range(len(wkeys)))
    ax_w.set_xticklabels(wkeys, rotation=28, ha="right", fontsize=7.0)
    ax_w.set(ylabel="Wave LR-FC r", title=f"TVB ExprVm wave ({sweep_res['n_seeds']} seeds)")
    ax_w.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Vohryzek et al. (2025) Reproduction — RTX 4090 Vulkan ({sweep_res['device_used']}, "
        f"{sweep_res['vulkan_points']} pts in {sweep_res['vulkan_total_s']:.1f} s)",
        fontsize=11,
        y=0.98,
    )
    return fig
