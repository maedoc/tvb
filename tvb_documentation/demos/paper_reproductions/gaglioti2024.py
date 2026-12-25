# -*- coding: utf-8 -*-
"""Helpers for reproducing Gaglioti et al. (2024), Applied Sciences 14(2):890.

Investigating the Impact of Local Manipulations on Spontaneous and Evoked Brain
Complexity Indices: A Large-Scale Computational Model.
Uses TVB's stock ``models.LarterBreakspear`` with the authors' exact
``LB_DconnParams()`` on ``connectivity_76.zip`` (Dconn), ``HyperbolicTangent``
coupling, ``PulseTrain`` local perturbations, RTX 4090 Vulkan sweeps
(``device="vulkan:0"``), spontaneous ``LZc`` (Kaspar-Schuster LZ76 via
``tvb.analyzers.complexity.compute_lzc`` and shuffle-normalized multivariate
LZW ``cpr``), evoked Casali (2013) ``PCI``, and Comolatti (2019) ``PCIst``
(``tvb.analyzers.complexity.compute_pcist``) for transparent comparison.
"""

from __future__ import annotations

import os
import pathlib
from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy.signal import hilbert
from scipy.stats import pearsonr

from tvb.analyzers import complexity as tvb_comp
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
from paper_reproductions.data_utils import compose_paired_figure

REF_FIG_CANDIDATES = (
    "figures/Gaglioti_2024_ref_fig.jpg",
    "tvb_documentation/demos/figures/Gaglioti_2024_ref_fig.jpg",
)
OUT_FIG_PATH = str(
    pathlib.Path(__file__).resolve().parents[1]
    / "figures"
    / "reproduce_Gaglioti_2024_spontaneous_evoked_complexity.png"
)

# Isolated zero-degree corpus callosum nodes in connectivity_76.zip (row_sum = col_sum = 0).
ISOLATED_DCONN_NODES = (37, 75)
QV_VT = -0.1
QV_DV = 0.65


def _qv_proxy(v: np.ndarray) -> np.ndarray:
    """Larter-Breakspear excitatory firing-rate sigmoid proxy ``Q_V`` in ``[0, 1]``."""
    return 0.5 * (1.0 + np.tanh((v - QV_VT) / QV_DV))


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
    # Pick 6 representative right-hemisphere stimulation sites (matching paper Fig. 3).
    want = ("PFCPOL", "PMCM", "PCI", "IP", "V2", "S2")
    stim_idx: list[int] = []
    stim_names: list[str] = []
    for key in want:
        hit = next((i for i, lbl in enumerate(labels[:38]) if key in lbl.upper()), None)
        if hit is not None and hit not in stim_idx:
            stim_idx.append(hit)
            stim_names.append(labels[hit])
    if len(stim_idx) < 6:
        stim_idx = [2, 8, 12, 18, 25, 32]
        stim_names = [labels[i] for i in stim_idx]
    deg = conn.weights.sum(axis=1) + conn.weights.sum(axis=0)
    isolated = tuple(int(i) for i in np.flatnonzero(deg == 0.0))
    return {
        "conn": conn,
        "labels": labels,
        "n_regions": int(conn.number_of_regions),
        "isolated_nodes": isolated,
        "stim_idx": stim_idx,
        "stim_names": stim_names,
    }


def _nearest_patch(
    conn,
    center_node: int,
    k: int = 3,
    exclude: Sequence[int] = (),
) -> np.ndarray:
    """Select ``center_node`` (unless excluded) plus its closest Euclidean neighbors in the right hemisphere."""
    c = conn.centres[:38]
    dists = np.linalg.norm(c - c[center_node], axis=1)
    excl = {int(i) for i in exclude}
    ordered = [int(i) for i in np.argsort(dists) if int(i) not in excl]
    return np.asarray(ordered[: k + 1], dtype=int)


def _valid_node_indices(n_nodes: int, exclude_nodes: Sequence[int] | np.ndarray) -> np.ndarray:
    """Return sorted node indices excluding isolated and manipulated nodes."""
    excl = np.unique(np.asarray(list(exclude_nodes), dtype=int))
    return np.setdiff1d(np.arange(n_nodes, dtype=int), excl, assume_unique=True)


def _lzw_dict_size(seq: str) -> int:
    """Lempel-Ziv-Welch dictionary size (author ``func_complexity.py:cpr``)."""
    d: dict[str, int] = {}
    w = ""
    for ch in seq:
        wc = w + ch
        if wc in d:
            w = wc
        else:
            d[wc] = 1
            w = ch
    return len(d)


def compute_spontaneous_lzc(
    v_ts: np.ndarray,
    exclude_nodes: Sequence[int] | np.ndarray = ISOLATED_DCONN_NODES,
) -> float:
    """Mean single-channel Kaspar-Schuster LZ76 complexity (Hilbert-binarized) via ``tvb.analyzers.complexity``."""
    keep = _valid_node_indices(v_ts.shape[1], exclude_nodes)
    x = v_ts[::2, keep]
    x = x - x.mean(axis=0, keepdims=True)
    vals = tvb_comp.compute_lzc(x, binarize="hilbert", normalize=True, axis=0)
    return float(np.mean(vals))


def compute_multivariate_lzc_cpr(
    v_ts: np.ndarray,
    exclude_nodes: Sequence[int] | np.ndarray = ISOLATED_DCONN_NODES,
    seed: int = 0,
) -> float:
    """Column-by-column concatenated LZW ``cpr`` normalized by shuffled surrogate (author ``func_complexity.py:LZc``)."""
    keep = _valid_node_indices(v_ts.shape[1], exclude_nodes)
    x = v_ts[::4, keep]
    x = x - x.mean(axis=0, keepdims=True)
    env = np.abs(hilbert(x, axis=0))
    bits = (env > env.mean(axis=0, keepdims=True)).astype(np.uint8)
    # Region-fastest concatenation across time (matching upstream func_complexity.py:245-246 str_col).
    flat = bits.ravel(order="C")
    sc = "".join(map(str, flat.tolist()))
    rng = np.random.default_rng(seed)
    sh = "".join(map(str, rng.permutation(flat).tolist()))
    denom = _lzw_dict_size(sh)
    return float(_lzw_dict_size(sc) / max(denom, 1))


def _lz2d_found_prev(cols: list[bytes], r_idx: int, q_idx: int, i_pos: int, k_len: int, n_rows: int) -> bool:
    """Check whether ``cols[r_idx-1][i_pos:i_pos+k_len]`` appears earlier in column ``q_idx-1``."""
    limit = (i_pos + k_len - 1) if (q_idx == r_idx) else n_rows
    return cols[q_idx - 1][:limit].find(cols[r_idx - 1][i_pos : i_pos + k_len]) != -1


def _lz2d_count(binary_2d: np.ndarray) -> int:
    """Casali (2013) column-major 2D LZ76 complexity count (matching author ``LZ76.py``)."""
    n_rows, n_cols = binary_2d.shape
    cols = [binary_2d[:, j].tobytes() for j in range(n_cols)]
    c_val, r_idx, q_idx, k_len, i_pos = 1, 1, 1, 1, 1
    while r_idx <= n_cols:
        if _lz2d_found_prev(cols, r_idx, q_idx, i_pos, k_len, n_rows):
            k_len += 1
            if i_pos + k_len <= n_rows:
                continue
            r_idx, i_pos, q_idx, k_len = r_idx + 1, 0, r_idx, 1
        elif q_idx > 1:
            q_idx -= 1
        else:
            c_val += 1
            i_pos += k_len
            if i_pos + 1 > n_rows:
                r_idx, i_pos, q_idx, k_len = r_idx + 1, 0, r_idx, 1
            else:
                q_idx, k_len = r_idx, 1
    return c_val + 1


def compute_casali_pci(binary_tc: np.ndarray) -> tuple[float, float]:
    """Compute Casali et al. (2013) ``PCI`` and active fraction ``p1`` from ``(T, C)`` binary matrix."""
    mat = np.asarray(binary_tc, dtype=np.uint8).T  # (C, T)
    order = np.argsort(mat.sum(axis=1))[::-1]
    mat_s = mat[order]
    p1 = float(mat_s.mean())
    p0 = 1.0 - p1
    if p1 <= 1e-12 or p0 <= 1e-12:
        return 0.0, p1
    ent = -p1 * np.log2(p1) - p0 * np.log2(p0)
    total = float(mat_s.size)
    norm_factor = (total * ent) / np.log2(total)
    if norm_factor <= 1e-12:
        return 0.0, p1
    return float(_lz2d_count(mat_s) / norm_factor), p1


def _count_pcist_components(
    sig_tc: np.ndarray,
    base_mask: np.ndarray,
    resp_mask: np.ndarray,
    max_var: float = 0.99,
    min_snr: float = 1.1,
) -> int:
    """Count SVD+SNR components retained by Comolatti ``PCIst``."""
    t_b = np.flatnonzero(base_mask)
    t_r = np.flatnonzero(resp_mask)
    centered = sig_tc - sig_tc[:, t_b].mean(axis=1, keepdims=True)
    u_mat, s_vals, _ = np.linalg.svd(centered[:, t_r], full_matrices=False)
    var = s_vals * s_vals
    total = float(var.sum())
    if total <= 1e-18:
        return 0
    n_keep = min(int(np.searchsorted(np.cumsum(var) / total, max_var)) + 1, u_mat.shape[1])
    proj = u_mat[:, :n_keep].T @ centered
    rms_b = np.sqrt(np.mean(proj[:, t_b] ** 2, axis=1) + 1e-18)
    rms_r = np.sqrt(np.mean(proj[:, t_r] ** 2, axis=1) + 1e-18)
    return int(np.sum((rms_r / rms_b) > min_snr))


def build_lb_model(
    n_regions: int,
    manip_nodes: np.ndarray | None = None,
    gk_manip: float = 2.5,
) -> models.LarterBreakspear:
    """Instantiate ``models.LarterBreakspear`` with optional local ``gK`` silencing patch."""
    pars = lb_dconn_params()
    if manip_nodes is not None and len(manip_nodes) > 0:
        gk = np.full(n_regions, 2.5, dtype=np.float64)
        gk[manip_nodes] = gk_manip
        pars["gK"] = gk
    return models.LarterBreakspear(**pars)


def build_lb_simulator(
    data: dict,
    manip_nodes: np.ndarray | None = None,
    gk_manip: float = 2.5,
    stim_node: int | None = None,
    stim_amp: float = 0.0,
    stim_onset: float = 400.0,
    seed: int = 42,
    dt: float = 0.2,
    period: float = 2.0,
    nsig_v: float = 1e-7,
) -> simulator.Simulator:
    """Build a configured ``LarterBreakspear`` simulator with optional silencing & ``PulseTrain``."""
    conn = data["conn"]
    n_reg = data["n_regions"]
    model = build_lb_model(n_reg, manip_nodes=manip_nodes, gk_manip=gk_manip)
    coupl = coupling.HyperbolicTangent(a=np.array([0.5]), midpoint=np.array([QV_VT]), sigma=np.array([QV_DV]))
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
            dt=dt, noise=noise.Additive(nsig=np.array([nsig_v, 0.0, 0.0]), noise_seed=seed)
        ),
        monitors=(monitors.TemporalAverage(period=period),),
        stimulus=stim,
        initial_conditions=ic,
    )
    sim.configure()
    return sim


def run_vulkan_lb_sweep(
    data: dict,
    c_grid: np.ndarray | None = None,
    gk_grid: np.ndarray | None = None,
    sim_len_ms: float = 1600.0,
    dt: float = 0.2,
    device: str = "vulkan:0",
) -> dict:
    """2D Vulkan sweep over global coupling ``a`` & local conductance ``gK``."""
    conn = data["conn"]
    if c_grid is None:
        c_grid = np.linspace(0.05, 0.85, 12)
    if gk_grid is None:
        gk_grid = np.linspace(1.6, 3.6, 12)
    sim = simulator.Simulator(
        model=models.LarterBreakspear(**lb_dconn_params()),
        connectivity=conn,
        coupling=coupling.HyperbolicTangent(a=np.array([0.5]), midpoint=np.array([QV_VT]), sigma=np.array([QV_DV])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.TemporalAverage(period=4.0),),
    )
    sim.configure()
    ic = np.full_like(sim.current_state, 0.05)

    # Warm up both backends once for fair timing comparison.
    _ = backend.sweep(sim, simulation_length=20.0, device=device, initial_states=[ic], params={"coupling.a": [0.5]})
    _ = backend.sweep(sim, simulation_length=20.0, device="cpu-openmp", initial_states=[ic], params={"coupling.a": [0.5]})
    res_gpu = backend.sweep(
        sim,
        simulation_length=sim_len_ms,
        device=device,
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
    excl = data.get("isolated_nodes", ISOLATED_DCONN_NODES)
    for m in range(n_c * n_g):
        i, j = divmod(m, n_g)
        v_m = traces[m, 80:]  # discard transient
        lzc_map[i, j] = compute_spontaneous_lzc(v_m, exclude_nodes=excl)
        mfr_map[i, j] = float(np.mean(_qv_proxy(v_m)))

    return {
        "c_grid": c_grid,
        "gk_grid": gk_grid,
        "lzc_map": lzc_map,
        "mfr_map": mfr_map,
        "device_used": res_gpu.device_used,
        "gpu_s": float(res_gpu.elapsed_seconds),
        "cpu_s": float(res_cpu.elapsed_seconds),
        "n_runs": n_c * n_g,
        "nstep": int(sim_len_ms / dt),
    }


def _run_qv_proxy(
    data: dict,
    manip_nodes: np.ndarray,
    gk_manip: float,
    stim_node: int | None,
    stim_amp: float,
    seed: int,
    sim_len_ms: float = 900.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one ``LarterBreakspear`` simulation and return ``(t, Q_V proxy)``."""
    sim = build_lb_simulator(
        data,
        manip_nodes=manip_nodes,
        gk_manip=gk_manip,
        stim_node=stim_node,
        stim_amp=stim_amp,
        stim_onset=400.0,
        seed=seed,
    )
    t, y = sim.run(simulation_length=sim_len_ms)[0]
    v = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    return t, _qv_proxy(v)


def _eval_evoked_site(
    data: dict,
    mnodes: np.ndarray,
    keep_nodes: np.ndarray,
    snode: int,
    seeds: list[int],
    gk_manip: float,
    stim_amp: float,
    base_list: list[np.ndarray],
    skip: int = 100,
    base_len: int = 100,
    diff_thr: float = 0.015,
) -> tuple[float, float, float, int, np.ndarray, np.ndarray]:
    """Compute Casali PCI, active fraction, Comolatti PCIst, n_comp, and mean±SD |ΔQ_V|."""
    ev_list = [_run_qv_proxy(data, mnodes, gk_manip, snode, stim_amp, sd)[1] for sd in seeds]
    ev_full = np.stack([arr[skip:] for arr in ev_list], axis=0)
    bs_full = np.stack([arr[skip:] for arr in base_list], axis=0)
    signed_diff = ev_full - bs_full  # (n_trials, T, C)
    diffs = np.abs(signed_diff)
    mean_abs_diff = diffs.mean(axis=0).mean(axis=1)
    sd_abs_diff = diffs.mean(axis=2).std(axis=0)

    # Casali (2013) PCI on trial-averaged signed causal difference (allowing noise cancellation before |.|),
    # excluding isolated + silenced nodes.
    bin_post = (np.abs(signed_diff[:, base_len:, keep_nodes].mean(axis=0)) > diff_thr).astype(np.uint8)
    casali_pci, active_p1 = compute_casali_pci(bin_post)

    # Secondary diagnostic: Comolatti (2019) PCIst on trial-averaged evoked Q_V.
    ev_mean = ev_full[:, :, keep_nodes].mean(axis=0)
    b_mask = np.zeros(ev_mean.shape[0], dtype=bool)
    b_mask[:base_len] = True
    r_mask = ~b_mask
    pcist = tvb_comp.compute_pcist(ev_mean, b_mask, r_mask)
    n_comp = _count_pcist_components(ev_mean.T, b_mask, r_mask)
    return casali_pci, active_p1, pcist, n_comp, mean_abs_diff, sd_abs_diff


def _eval_condition_trials(
    data: dict,
    mnodes: np.ndarray,
    stim_idx: list[int],
    n_trials: int,
    gk_manip: float,
    stim_amp: float,
    collect_example: bool,
    center_node: int | None = None,
    k_patch: int = 3,
) -> dict:
    """Evaluate spontaneous ``LZc`` and evoked ``PCI`` / ``PCIst`` with matched seeds."""
    seeds = [100 + tr for tr in range(n_trials)]
    iso_nodes = tuple(int(i) for i in data.get("isolated_nodes", ISOLATED_DCONN_NODES))
    iso_arr = np.asarray(iso_nodes, dtype=int)
    excl = np.union1d(iso_arr, mnodes)
    keep_nodes = _valid_node_indices(data["n_regions"], excl)

    lzc_trials, cpr_trials, mfr_trials = [], [], []
    base_list = []
    for seed in seeds:
        sim = build_lb_simulator(data, manip_nodes=mnodes, gk_manip=gk_manip, seed=seed)
        t_sp, y = sim.run(simulation_length=1200.0)[0]
        v = np.asarray(y[150:, 0, :, 0], dtype=np.float64)
        lzc_trials.append(compute_spontaneous_lzc(v, exclude_nodes=excl))
        cpr_trials.append(compute_multivariate_lzc_cpr(v, exclude_nodes=excl, seed=seed))
        mfr_trials.append(float(np.mean(_qv_proxy(v[:, keep_nodes]))))
        base_list.append(_qv_proxy(np.asarray(y[: len(t_sp) if len(t_sp) <= 450 else 450, 0, :, 0], dtype=np.float64)))

    # Ensure matched baseline traces align to 900 ms (450 samples at period=2.0 ms).
    skip = 100
    t_axis = np.arange(450 - skip) * 2.0 + skip * 2.0 - 400.0
    n_s = len(stim_idx)
    pci_col = np.zeros(n_s, dtype=np.float64)
    p1_col = np.zeros(n_s, dtype=np.float64)
    pcist_col = np.zeros(n_s, dtype=np.float64)
    ncomp_col = np.zeros(n_s, dtype=np.int32)
    ex_mean, ex_sd = None, None
    for si, snode in enumerate(stim_idx):
        # Sec. 2.1.4: spare stimulated node by replacing any overlapping silenced node with next nearest.
        if center_node is not None and snode in mnodes:
            mnodes_ev = _nearest_patch(data["conn"], center_node, k=k_patch, exclude=(*iso_nodes, snode))
            keep_ev = _valid_node_indices(data["n_regions"], np.union1d(iso_arr, mnodes_ev))
            base_ev = [_run_qv_proxy(data, mnodes_ev, gk_manip, None, 0.0, sd)[1] for sd in seeds]
        else:
            mnodes_ev, keep_ev, base_ev = mnodes, keep_nodes, base_list
        cp, p1, pst, ncp, md, sd = _eval_evoked_site(
            data, mnodes_ev, keep_ev, snode, seeds, gk_manip, stim_amp, base_ev, skip=skip
        )
        pci_col[si], p1_col[si], pcist_col[si], ncomp_col[si] = cp, p1, pst, ncp
        if collect_example and si == 0:
            ex_mean, ex_sd = md, sd

    return {
        "lzc_mean": float(np.mean(lzc_trials)),
        "lzc_sd": float(np.std(lzc_trials)),
        "cpr_mean": float(np.mean(cpr_trials)),
        "cpr_sd": float(np.std(cpr_trials)),
        "mfr_mean": float(np.mean(mfr_trials)),
        "pci_col": pci_col,
        "p1_col": p1_col,
        "pcist_col": pcist_col,
        "ncomp_col": ncomp_col,
        "ex_t": t_axis if collect_example else None,
        "ex_mean": ex_mean,
        "ex_sd": ex_sd,
    }


def run_local_manipulation_study(
    data: dict,
    n_trials: int = 4,
    gk_manip: float = 3.8,
    k_patch: int = 3,
    stim_amp: float = 8.0,
) -> dict:
    """Compare spontaneous ``LZc`` vs. evoked Casali ``PCI`` and Comolatti ``PCIst`` across conditions."""
    conn = data["conn"]
    stim_idx = data["stim_idx"]
    stim_names = data["stim_names"]
    cond_names = ["Control"] + [f"Sil {n}" for n in stim_names]
    iso_nodes = tuple(int(i) for i in data.get("isolated_nodes", ISOLATED_DCONN_NODES))
    manip_sets = [np.array([], dtype=int)] + [
        _nearest_patch(conn, idx, k=k_patch, exclude=iso_nodes) for idx in stim_idx
    ]

    n_c = len(cond_names)
    lzc_vals, lzc_stds = np.zeros(n_c), np.zeros(n_c)
    cpr_vals, cpr_stds = np.zeros(n_c), np.zeros(n_c)
    mfr_vals = np.zeros(n_c)
    pci_mat = np.zeros((len(stim_idx), n_c), dtype=np.float64)
    p1_mat = np.zeros((len(stim_idx), n_c), dtype=np.float64)
    pcist_mat = np.zeros((len(stim_idx), n_c), dtype=np.float64)
    ncomp_mat = np.zeros((len(stim_idx), n_c), dtype=np.int32)
    ex_t, ex_ctrl_m, ex_ctrl_s, ex_sil_m, ex_sil_s = None, None, None, None, None

    for ci, mnodes in enumerate(manip_sets):
        res = _eval_condition_trials(
            data,
            mnodes,
            stim_idx,
            n_trials,
            gk_manip,
            stim_amp,
            collect_example=(ci in (0, 1)),
            center_node=(stim_idx[ci - 1] if ci > 0 else None),
            k_patch=k_patch,
        )
        lzc_vals[ci], lzc_stds[ci] = res["lzc_mean"], res["lzc_sd"]
        cpr_vals[ci], cpr_stds[ci] = res["cpr_mean"], res["cpr_sd"]
        mfr_vals[ci] = res["mfr_mean"]
        pci_mat[:, ci] = res["pci_col"]
        p1_mat[:, ci] = res["p1_col"]
        pcist_mat[:, ci] = res["pcist_col"]
        ncomp_mat[:, ci] = res["ncomp_col"]
        if ci == 0:
            ex_t, ex_ctrl_m, ex_ctrl_s = res["ex_t"], res["ex_mean"], res["ex_sd"]
        elif ci == 1:
            ex_sil_m, ex_sil_s = res["ex_mean"], res["ex_sd"]

    return {
        "stim_names": stim_names,
        "cond_names": cond_names,
        "lzc_vals": lzc_vals,
        "lzc_stds": lzc_stds,
        "cpr_vals": cpr_vals,
        "cpr_stds": cpr_stds,
        "mfr_vals": mfr_vals,
        "pci_mat": pci_mat,
        "p1_mat": p1_mat,
        "pcist_mat": pcist_mat,
        "ncomp_mat": ncomp_mat,
        "n_trials": n_trials,
        "gk_manip": gk_manip,
        "k_patch": k_patch,
        "example_t": ex_t,
        "example_ctrl_mean": ex_ctrl_m,
        "example_ctrl_sd": ex_ctrl_s,
        "example_sil_mean": ex_sil_m,
        "example_sil_sd": ex_sil_s,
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
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Spontaneous LZc (LZ76)")
    speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
    badge = f"{sweep_res['device_used']}: {sweep_res['gpu_s']:.2f}s vs CPU {sweep_res['cpu_s']:.2f}s ({speedup:.1f}×)"
    ax.text(
        1.0, 1.045, badge, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6,
        color="white", bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", alpha=0.88),
    )
    ax.set_xlabel("Local K⁺ conductance $g_K$")
    ax.set_ylabel("Global coupling $a$")
    ax.set_title("A. Spontaneous LZc Sweep", fontsize=10, fontweight="bold", loc="left", pad=24)


def _plot_evoked_response(ax, study: dict) -> None:
    t = study["example_t"]
    cm, cs = study["example_ctrl_mean"], study["example_ctrl_sd"]
    sm, ss = study["example_sil_mean"], study["example_sil_sd"]
    ax.plot(t, cm, color="#dc2626", lw=2.0, label="Control (intact)")
    ax.fill_between(t, np.maximum(0.0, cm - cs), cm + cs, color="#dc2626", alpha=0.18)
    ax.plot(t, sm, color="#2563eb", lw=2.0, label=f"Silenced ({study['cond_names'][1]})")
    ax.fill_between(t, np.maximum(0.0, sm - ss), sm + ss, color="#2563eb", alpha=0.18)
    ax.axvline(0.0, color="black", ls="--", lw=1.0, label="PulseTrain onset")
    max_y = float(max((cm + cs).max(), (sm + ss).max(), 1e-3))
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.002, max_y * 1.12)
    ax.set_xlabel("Time from pulse (ms)")
    ax.set_ylabel("Mean $|\\Delta Q_V|$ (a.u.)")
    ax.set_title(f"B. Trial-Averaged Evoked Response — Stim {study['stim_names'][0]}", fontsize=10, fontweight="bold", pad=22)
    ax.legend(fontsize=7.6, loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=True)
    ax.grid(alpha=0.25)


def _pci_column_order(study: dict) -> np.ndarray:
    """Keep Control leftmost; sort silencing columns descending by mean Casali PCI."""
    pci_means = study["pci_mat"].mean(axis=0)
    sil_order = 1 + np.argsort(pci_means[1:])[::-1]
    return np.concatenate([[0], sil_order])


def _plot_pci_heatmap(ax, study: dict) -> None:
    order = _pci_column_order(study)
    mat_sorted = study["pci_mat"][:, order]
    labels_sorted = [study["cond_names"][i] for i in order]
    im = ax.imshow(mat_sorted, aspect="auto", cmap="turbo")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Evoked Casali PCI (LZ76)")
    ax.set_xticks(np.arange(len(labels_sorted)))
    ax.set_xticklabels(labels_sorted, rotation=32, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(len(study["stim_names"])))
    ax.set_yticklabels(study["stim_names"], fontsize=8.0)
    ax.set_title("C. Evoked PCI Matrix (Control Left; Silenced Descending)", fontsize=10, fontweight="bold")


def _plot_lzc_vs_pci(ax, study: dict) -> None:
    order = _pci_column_order(study)
    pci_mean = study["pci_mat"].mean(axis=0)[order]
    pci_sd = study["pci_mat"].std(axis=0)[order]
    lzc = study["lzc_vals"][order]
    lzc_sd = study["lzc_stds"][order]
    labels_sorted = [study["cond_names"][i] for i in order]
    lzc_rel = lzc / (lzc[0] + 1e-12)
    lzc_err = lzc_sd / (lzc[0] + 1e-12)
    pci_rel = pci_mean / (pci_mean[0] + 1e-12)
    pci_err = pci_sd / (pci_mean[0] + 1e-12)
    x = np.arange(len(labels_sorted))
    ax.errorbar(
        x, lzc_rel, yerr=lzc_err, fmt="-o", color="#dc2626", lw=2.0, capsize=3,
        label=f"Spontaneous LZc (n={study.get('n_trials', 4)} trials)",
    )
    ax.errorbar(
        x, pci_rel, yerr=pci_err, fmt="-s", color="#0f766e", lw=2.0, capsize=3,
        label="Evoked Casali PCI (mean ± SD, 6 stim sites)",
    )
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    lo = float(min((lzc_rel - lzc_err).min(), (pci_rel - pci_err).min()))
    hi = float(max((lzc_rel + lzc_err).max(), (pci_rel + pci_err).max()))
    pad = max(0.06, 0.14 * (hi - lo))
    ax.set_ylim(max(0.0, lo - pad), hi + pad)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_sorted, rotation=32, ha="right", fontsize=7.5)
    ax.set_ylabel("Relative complexity (Control = 1.0)")
    r_val = float(pearsonr(lzc, pci_mean).statistic) if np.std(lzc) > 1e-9 and np.std(pci_mean) > 1e-9 else 0.0
    ax.set_title(f"D. Spontaneous LZc vs. Evoked PCI (r = {r_val:.2f})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, loc="best", frameon=True)
    ax.grid(alpha=0.25)


def plot_main_figure(sweep_res: dict, study: dict, save_path: str = OUT_FIG_PATH):
    """Assemble and save the 4-panel Gaglioti et al. (2024) reproduction figure."""
    fig = plt.figure(figsize=(13.6, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.28)
    _plot_vulkan_lzc_map(fig.add_subplot(gs[0, 0]), sweep_res)
    _plot_evoked_response(fig.add_subplot(gs[0, 1]), study)
    _plot_pci_heatmap(fig.add_subplot(gs[1, 0]), study)
    _plot_lzc_vs_pci(fig.add_subplot(gs[1, 1]), study)
    fig.suptitle(
        "Gaglioti et al. (2024) Reproduction — Spontaneous LZc vs. Evoked Casali PCI (Larter-Breakspear + Vulkan)",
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
            "This TVB Reproduction (Larter-Breakspear Dconn + Vulkan + Excluded Isolated Nodes + Casali PCI)"
        ),
        layout="vertical",
        figsize=(13.2, 11.4),
    )
