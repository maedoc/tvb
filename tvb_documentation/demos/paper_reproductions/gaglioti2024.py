# -*- coding: utf-8 -*-
"""Helpers for reproducing Gaglioti et al. (2024), Applied Sciences 14(2):890.

Investigating the Impact of Local Manipulations on Spontaneous and Evoked Brain
Complexity Indices: A Large-Scale Computational Model.
Uses TVB's stock ``models.LarterBreakspear`` with the authors' exact
``LB_DconnParams()`` on ``connectivity_76.zip`` (Dconn), ``HyperbolicTangent``
coupling, ``PulseTrain`` local perturbations, RTX 4090 Vulkan sweeps
(``device="vulkan:0"``), spontaneous ``LZc`` (LZ76), and evoked ``PCIst``
(Comolatti et al., 2019).
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import hilbert
from scipy.stats import pearsonr

from tvb.datatypes import connectivity, equations, patterns
from tvb.simulator import (
    backend,
    coupling,
    integrators,
    models,
    monitors,
    noise,
    simulator,
)
from paper_reproductions.data_utils import compose_paired_figure, compute_pcist_comolatti

REF_FIG_CANDIDATES = (
    "figures/Gaglioti_2024_ref_fig.jpg",
    "tvb_documentation/demos/figures/Gaglioti_2024_ref_fig.jpg",
)
OUT_FIG_PATH = "tvb_documentation/demos/figures/reproduce_Gaglioti_2024_spontaneous_evoked_complexity.png"


def lb_dconn_params() -> dict:
    """Exact ``LB_DconnParams()`` from ``gianlucagag/TVB-LB_complexity/func_TVB.py``."""
    return dict(
        aei=np.array([2.0]), aee=np.array([0.35]), aie=np.array([2.0]),
        ane=np.array([1.0]), ani=np.array([0.42]),
        b=np.array([0.1]), C=np.array([0.1]),
        d_Ca=np.array([0.15]), d_Na=np.array([0.15]), d_K=np.array([0.4]),
        d_V=np.array([0.65]), d_Z=np.array([0.6]),
        Iext=np.array([0.3]),
        gCa=np.array([1.1]), gK=np.array([2.5]), gL=np.array([0.7]), gNa=np.array([6.7]),
        phi=np.array([0.7]), QV_max=np.array([1.0]), QZ_max=np.array([1.0]),
        rNMDA=np.array([0.25]), tau_K=np.array([1.0]),
        TCa=np.array([-0.01]), TNa=np.array([0.26]), TK=np.array([0.0]),
        VCa=np.array([1.0]), VK=np.array([-0.7]), VL=np.array([-0.5]),
        VNa=np.array([0.53]), VT=np.array([-0.1]), ZT=np.array([0.0]),
    )


def load_dconn_connectome() -> dict:
    """Load TVB's 76-region Dconn (``connectivity_76.zip``) used in Gaglioti et al. (2024)."""
    conn = connectivity.Connectivity.from_file()
    conn.speed = np.array([10.0])
    conn.configure()
    labels = [str(x) for x in conn.region_labels]
    # Pick 6 representative right-hemisphere stimulation sites (matching paper Fig. 3)
    want = ("PFCPOL", "PMCM", "PCI", "IP", "V2", "S2")
    stim_idx = []
    stim_names = []
    for key in want:
        hit = next((i for i, lbl in enumerate(labels[:38]) if key in lbl.upper()), None)
        if hit is not None and hit not in stim_idx:
            stim_idx.append(hit)
            stim_names.append(labels[hit])
    if len(stim_idx) < 6:
        stim_idx = [2, 8, 12, 18, 25, 32]
        stim_names = [labels[i] for i in stim_idx]
    return {
        "conn": conn,
        "labels": labels,
        "n_regions": int(conn.number_of_regions),
        "stim_idx": stim_idx,
        "stim_names": stim_names,
    }


def _nearest_patch(conn, center_node: int, k: int = 3) -> np.ndarray:
    """Select ``center_node`` plus its ``k`` closest Euclidean neighbors in the right hemisphere."""
    c = conn.centres[:38]
    dists = np.linalg.norm(c - c[center_node], axis=1)
    return np.argsort(dists)[: k + 1]


def _lz76_count(s: np.ndarray) -> int:
    """Count distinct substrings in a binary 1-D array using Kaspar-Schuster (1987)."""
    n = len(s)
    c_val, i, k, l_idx, k_max = 1, 0, 1, 1, 1
    while l_idx + k <= n:
        if s[i + k - 1] == s[l_idx + k - 1]:
            k += 1
            k_max = max(k_max, k)
            continue
        i += 1
        if i == l_idx:
            c_val += 1
            l_idx += k_max
            i, k, k_max = 0, 1, 1
        else:
            k = 1
    return c_val


def _lz76_complexity(binary_seq: np.ndarray) -> float:
    """Standard Kaspar-Schuster LZ76 complexity normalized into ``[0, 1]``."""
    s = np.asarray(binary_seq, dtype=np.uint8).ravel()
    n = len(s)
    if n < 2:
        return 0.0
    p1 = float(np.mean(s))
    p0 = 1.0 - p1
    if p1 <= 1e-12 or p0 <= 1e-12:
        return 0.0
    h = -p1 * np.log2(p1) - p0 * np.log2(p0)
    norm = (n * h) / np.log2(n)
    return float(np.clip(_lz76_count(s) / norm, 0.0, 1.05))


def compute_spontaneous_lzc(v_ts: np.ndarray) -> float:
    """Compute multivariate mean LZc on Hilbert-envelope binarized spontaneous activity."""
    x = v_ts[::2] - v_ts[::2].mean(axis=0, keepdims=True)
    env = np.abs(hilbert(x, axis=0))
    thr = env.mean(axis=0, keepdims=True)
    bins = env > thr
    picks = np.linspace(0, bins.shape[1] - 1, 24, dtype=int)
    vals = [_lz76_complexity(bins[:, p]) for p in picks]
    return float(np.mean(vals))


def _make_lb_sim(
    data: dict,
    manip_nodes: np.ndarray | None = None,
    gk_manip: float = 2.5,
    stim_node: int | None = None,
    stim_amp: float = 0.0,
    stim_onset: float = 350.0,
    seed: int = 42,
):
    """Build a ``LarterBreakspear`` simulator with optional silencing & ``PulseTrain``."""
    conn = data["conn"]
    n_reg = data["n_regions"]
    pars = lb_dconn_params()
    if manip_nodes is not None and len(manip_nodes) > 0:
        gk = np.full(n_reg, 2.5, dtype=np.float64)
        gk[manip_nodes] = gk_manip
        pars["gK"] = gk
    model = models.LarterBreakspear(**pars)
    coupl = coupling.HyperbolicTangent(a=np.array([0.5]), midpoint=np.array([-0.1]), sigma=np.array([0.65]))
    stim = None
    if stim_node is not None and stim_amp > 0.0:
        w_stim = np.zeros(n_reg, dtype=np.float64)
        w_stim[stim_node] = 1.0
        eqn = equations.PulseTrain(parameters={"onset": stim_onset, "tau": 10.0, "T": 1e9, "amp": stim_amp})
        stim = patterns.StimuliRegion(temporal=eqn, connectivity=conn, weight=w_stim)
    rng = np.random.default_rng(seed)
    ic = rng.uniform(-0.1, 0.1, size=(1, 3, n_reg, 1))
    sim = simulator.Simulator(
        model=model,
        connectivity=conn,
        coupling=coupl,
        integrator=integrators.HeunStochastic(
            dt=0.2, noise=noise.Additive(nsig=np.array([1e-5, 0.0, 0.0]), noise_seed=seed)
        ),
        monitors=(monitors.TemporalAverage(period=2.0),),
        stimulus=stim,
        initial_conditions=ic,
    )
    sim.configure()
    return sim


def run_vulkan_lb_sweep(data: dict) -> dict:
    """2D RTX 4090 Vulkan sweep over global coupling ``a`` & local conductance ``gK``."""
    conn = data["conn"]
    pars = lb_dconn_params()
    sim = simulator.Simulator(
        model=models.LarterBreakspear(**pars),
        connectivity=conn,
        coupling=coupling.HyperbolicTangent(a=np.array([0.5]), midpoint=np.array([-0.1]), sigma=np.array([0.65])),
        integrator=integrators.HeunDeterministic(dt=0.2),
        monitors=(monitors.TemporalAverage(period=4.0),),
    )
    sim.configure()
    ic = np.full_like(sim.current_state, 0.05)
    c_grid = np.linspace(0.05, 0.85, 12)
    gk_grid = np.linspace(1.6, 3.6, 12)
    sim_len_ms = 1600.0

    # Warm-up Vulkan shader compile once
    _ = backend.sweep(
        sim, simulation_length=20.0, device="vulkan:0", initial_states=[ic], params={"coupling.a": [0.5]}
    )
    res_gpu = backend.sweep(
        sim,
        simulation_length=sim_len_ms,
        device="vulkan:0",
        grid=True,
        initial_states=[ic],
        params={"coupling.a": c_grid, "model.gK": gk_grid},
    )
    res_cpu = backend.sweep(
        sim,
        simulation_length=sim_len_ms,
        device="cpu-openmp",
        grid=True,
        initial_states=[ic],
        params={"coupling.a": c_grid, "model.gK": gk_grid},
    )
    key = next(iter(res_gpu.tavg))
    traces = np.asarray(res_gpu.tavg[key][:, :, 0, :, 0], dtype=np.float64)
    n_c, n_g = len(c_grid), len(gk_grid)
    lzc_map = np.zeros((n_c, n_g), dtype=np.float64)
    mfr_map = np.zeros((n_c, n_g), dtype=np.float64)
    for m in range(n_c * n_g):
        i, j = divmod(m, n_g)
        v_m = traces[m, 80:]  # discard transient
        lzc_map[i, j] = compute_spontaneous_lzc(v_m)
        # Larter-Breakspear firing rate proxy Q_V = 0.5*(1 + tanh((V - VT)/d_V))
        mfr_map[i, j] = float(np.mean(0.5 * (1.0 + np.tanh((v_m - (-0.1)) / 0.65))))

    return {
        "c_grid": c_grid,
        "gk_grid": gk_grid,
        "lzc_map": lzc_map,
        "mfr_map": mfr_map,
        "device_used": res_gpu.device_used,
        "gpu_s": float(res_gpu.elapsed_seconds),
        "cpu_s": float(res_cpu.elapsed_seconds),
        "n_runs": n_c * n_g,
        "nstep": int(sim_len_ms / 0.2),
    }


def _run_ifr(data: dict, manip_nodes: np.ndarray, gk_manip: float, stim_node, stim_amp: float, seed: int) -> tuple:
    """Run one ``LarterBreakspear`` simulation and return ``(t, ifr)``."""
    sim = _make_lb_sim(
        data, manip_nodes=manip_nodes, gk_manip=gk_manip,
        stim_node=stim_node, stim_amp=stim_amp, stim_onset=400.0, seed=seed,
    )
    t, y = sim.run(simulation_length=900.0)[0]
    v = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    return t, 0.5 * (1.0 + np.tanh((v + 0.1) / 0.65))


def _eval_condition_trials(
    data: dict,
    mnodes: np.ndarray,
    stim_idx: list,
    n_trials: int,
    gk_manip: float,
    collect_example: bool,
) -> tuple:
    """Evaluate spontaneous ``LZc`` and evoked ``PCIst`` using matched seeds ``100 + trial``."""
    seeds = [100 + tr for tr in range(n_trials)]
    lzc_trials = []
    mfr_trials = []
    for seed in seeds:
        sim = _make_lb_sim(data, manip_nodes=mnodes, gk_manip=gk_manip, seed=seed)
        _, y = sim.run(simulation_length=1200.0)[0]
        v = np.asarray(y[150:, 0, :, 0], dtype=np.float64)
        lzc_trials.append(compute_spontaneous_lzc(v))
        mfr_trials.append(float(np.mean(0.5 * (1.0 + np.tanh((v + 0.1) / 0.65)))))

    pci_col = np.zeros(len(stim_idx), dtype=np.float64)
    ex_t, ex_delta = None, None
    skip = 100
    base_len = 100  # samples [100:200] -> 200 ms pre-stim baseline; [200:] -> 500 ms post-stim
    for si, snode in enumerate(stim_idx):
        ev_trials = [_run_ifr(data, mnodes, gk_manip, snode, 8.0, sd) for sd in seeds]
        ev_mean = np.mean([arr for _, arr in ev_trials], axis=0)[skip:]
        b_mask = np.zeros(ev_mean.shape[0], dtype=bool)
        b_mask[:base_len] = True
        r_mask = ~b_mask
        pci_col[si] = compute_pcist_comolatti(ev_mean, b_mask, r_mask)
        if collect_example and si == 0:
            t_b, ifr_b = _run_ifr(data, mnodes, gk_manip, None, 0.0, seeds[0])
            ex_t = t_b[skip:] - 400.0
            ex_delta = ev_trials[0][1][skip:] - ifr_b[skip:]

    return (
        float(np.mean(lzc_trials)),
        float(np.std(lzc_trials)),
        float(np.mean(mfr_trials)),
        pci_col,
        ex_t,
        ex_delta,
    )


def run_local_manipulation_study(data: dict, n_trials: int = 4, gk_manip: float = 3.8, k_patch: int = 3) -> dict:
    """Compare spontaneous ``LZc`` vs. Comolatti ``PCIst`` with matched seeds across conditions."""
    conn = data["conn"]
    stim_idx = data["stim_idx"]
    stim_names = data["stim_names"]
    cond_names = ["Control"] + [f"Sil {n}" for n in stim_names]
    manip_sets = [np.array([], dtype=int)] + [_nearest_patch(conn, idx, k=k_patch) for idx in stim_idx]

    n_c = len(cond_names)
    lzc_vals, lzc_stds, mfr_vals = np.zeros(n_c), np.zeros(n_c), np.zeros(n_c)
    pci_mat = np.zeros((len(stim_idx), n_c), dtype=np.float64)
    example_t, example_ctrl, example_sil = None, None, None

    for ci, mnodes in enumerate(manip_sets):
        lm, ls, mm, pcol, ex_t, ex_d = _eval_condition_trials(
            data, mnodes, stim_idx, n_trials, gk_manip, collect_example=(ci in (0, 1))
        )
        lzc_vals[ci], lzc_stds[ci], mfr_vals[ci] = lm, ls, mm
        pci_mat[:, ci] = pcol
        if ci == 0:
            example_t, example_ctrl = ex_t, ex_d
        elif ci == 1:
            example_sil = ex_d

    return {
        "stim_names": stim_names,
        "cond_names": cond_names,
        "lzc_vals": lzc_vals,
        "lzc_stds": lzc_stds,
        "mfr_vals": mfr_vals,
        "pci_mat": pci_mat,
        "n_trials": n_trials,
        "gk_manip": gk_manip,
        "k_patch": k_patch,
        "example_t": example_t,
        "example_ctrl": example_ctrl,
        "example_sil": example_sil,
    }


def _plot_vulkan_lzc_map(ax, sweep_res: dict) -> None:
    im = ax.imshow(
        sweep_res["lzc_map"],
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[
            sweep_res["gk_grid"][0], sweep_res["gk_grid"][-1],
            sweep_res["c_grid"][0], sweep_res["c_grid"][-1],
        ],
    )
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Spontaneous LZc")
    speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
    badge = f"{sweep_res['device_used']}: {sweep_res['gpu_s']:.2f}s vs CPU {sweep_res['cpu_s']:.2f}s ({speedup:.1f}×)"
    # Place badge outside the heatmap above the right edge so cells stay unobstructed
    ax.text(
        1.0, 1.02, badge, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
        color="white", bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.88),
    )
    ax.set_xlabel("Local K⁺ conductance $g_K$")
    ax.set_ylabel("Global coupling $a$")
    ax.set_title("A. Spontaneous LZc Sweep", fontsize=10, fontweight="bold", loc="left", pad=12)


def _plot_evoked_response(ax, study: dict) -> None:
    t = study["example_t"]
    ctrl = np.mean(np.abs(study["example_ctrl"]), axis=1)
    sil = np.mean(np.abs(study["example_sil"]), axis=1)
    ax.plot(t, ctrl, color="#dc2626", lw=2.0, label="Control (intact)")
    ax.plot(t, sil, color="#2563eb", lw=2.0, label=f"Silenced ({study['cond_names'][1]})")
    ax.axvline(0.0, color="black", ls="--", lw=1.0, label="PulseTrain onset")
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time from pulse (ms)")
    ax.set_ylabel("Mean $|\\Delta \\mathrm{IFR}|$ (a.u.)")
    ax.set_title(f"B. Evoked Response — Stim {study['stim_names'][0]}", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)


def _plot_pci_heatmap(ax, study: dict) -> None:
    # Keep Control leftmost; sort silencing columns by mean PCIst descending
    pci_means = study["pci_mat"].mean(axis=0)
    sil_order = 1 + np.argsort(pci_means[1:])[::-1]
    order = np.concatenate([[0], sil_order])
    mat_sorted = study["pci_mat"][:, order]
    labels_sorted = [study["cond_names"][i] for i in order]
    im = ax.imshow(mat_sorted, aspect="auto", cmap="turbo")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Evoked PCIst (Comolatti 2019)")
    ax.set_xticks(np.arange(len(labels_sorted)))
    ax.set_xticklabels(labels_sorted, rotation=32, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(study["stim_names"])))
    ax.set_yticklabels(study["stim_names"], fontsize=8.0)
    ax.set_title("C. Evoked PCIst Matrix (Sorted Descending)", fontsize=10, fontweight="bold")


def _plot_lzc_vs_pci(ax, study: dict) -> None:
    pci_mean = study["pci_mat"].mean(axis=0)
    pci_sd = study["pci_mat"].std(axis=0)
    lzc = study["lzc_vals"]
    lzc_sd = study["lzc_stds"]
    lzc_rel = lzc / (lzc[0] + 1e-12)
    lzc_err = lzc_sd / (lzc[0] + 1e-12)
    pci_rel = pci_mean / (pci_mean[0] + 1e-12)
    pci_err = pci_sd / (pci_mean[0] + 1e-12)
    x = np.arange(len(study["cond_names"]))
    ax.errorbar(
        x, lzc_rel, yerr=lzc_err, fmt="-o", color="#dc2626", lw=2.0, capsize=3,
        label=f"Spontaneous LZc (n={study.get('n_trials', 4)} trials)",
    )
    ax.errorbar(
        x, pci_rel, yerr=pci_err, fmt="-s", color="#0f766e", lw=2.0, capsize=3,
        label="Evoked PCIst (across 6 sites)",
    )
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    lo = float(min((lzc_rel - lzc_err).min(), (pci_rel - pci_err).min()))
    hi = float(max((lzc_rel + lzc_err).max(), (pci_rel + pci_err).max()))
    pad = max(0.06, 0.14 * (hi - lo))
    ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.set_xticks(x)
    ax.set_xticklabels(study["cond_names"], rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Relative complexity (Control = 1.0)")
    r_val = float(pearsonr(lzc, pci_mean).statistic) if np.std(lzc) > 1e-9 and np.std(pci_mean) > 1e-9 else 0.0
    ax.set_title(f"D. Spontaneous LZc vs. Evoked PCIst (r = {r_val:.2f})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, loc="best", frameon=True)
    ax.grid(alpha=0.25)


def plot_main_figure(sweep_res: dict, study: dict, save_path: str = OUT_FIG_PATH):
    """Assemble and save the 4-panel Gaglioti et al. (2024) reproduction figure."""
    fig = plt.figure(figsize=(13.5, 9.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28)
    _plot_vulkan_lzc_map(fig.add_subplot(gs[0, 0]), sweep_res)
    _plot_evoked_response(fig.add_subplot(gs[0, 1]), study)
    _plot_pci_heatmap(fig.add_subplot(gs[1, 0]), study)
    _plot_lzc_vs_pci(fig.add_subplot(gs[1, 1]), study)
    fig.suptitle(
        "Gaglioti et al. (2024) Reproduction — Spontaneous LZc vs. Evoked PCIst (Larter-Breakspear + Vulkan)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def plot_paired_comparison(repro_path: str = OUT_FIG_PATH, repro_fig=None):
    """Stack original CC-BY author plots above our TVB reproduction without double suptitles."""
    ref_path = next((p for p in REF_FIG_CANDIDATES if os.path.exists(p)), None)
    if ref_path is None:
        raise FileNotFoundError("Reference figure Gaglioti_2024_ref_fig.jpg not found.")
    if repro_fig is not None and not hasattr(repro_fig.canvas, "buffer_rgba"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(repro_fig)
    return compose_paired_figure(
        ref_path,
        repro_fig if repro_fig is not None else repro_path,
        ref_title=(
            "Original Author Plots — gianlucagag/TVB-LB_complexity "
            "(Gaglioti et al., 2024, Applied Sciences, CC-BY 4.0)"
        ),
        repro_title=(
            "This TVB Reproduction (Larter-Breakspear Dconn + Vulkan + Matched-Seed LZc & Comolatti PCIst)"
        ),
        layout="vertical",
        figsize=(13.2, 11.4),
    )
