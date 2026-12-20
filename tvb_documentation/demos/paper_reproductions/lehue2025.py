# -*- coding: utf-8 -*-
"""Helpers for reproducing Lehue et al. (2025).

Lehue, F., Coronel-Oliveros, C., Medel, V., Liebe, T., Kaufmann, J.,
Orellana, S., Becerra, D., Tagliazucchi, E., & Orio, P. (2025).
*Noradrenaline and acetylcholine shape functional connectivity organization of
NREM substages: An empirical and simulation study.*
PLOS Computational Biology 21(10):e1012852 (2025),
DOI: ``10.1371/journal.pcbi.1012852``.
Reference repo: ``https://github.com/vandal-uv/NREMmodFC``.

Uses TVB's stock ``models.WilsonCowan`` with the repository's empirical AAL-90
connectome, empirical Wake/N1/N2/N3 FC matrices, and empirical VAChT (ACh) and
LC-tractography (NA) maps (plus shuffled nulls). Runs a 12×12 Vulkan 2D
``(ACh -> G, NA -> slope a_e)`` sweep (``grid=True, device="vulkan:0"``),
extracts optimal ``W -> N1 -> N2 -> N3`` operating points via the authors'
``euccorr = euclid / max(|r|, 1e-3)`` distance, and applies both empirical
``ach_map`` (regional coupling) and ``na_map`` (regional sigmoid slope ``a_e``)
across 3 distinct C++ noise seeds.
"""

from __future__ import annotations

import pathlib
import time
import urllib.request
from typing import Dict, Tuple

import networkx as nx
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr

from tvb.analyzers import apply_balloon_windkessel
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    intra,
)

from .data_utils import compose_paired_figure

REPO_RAW = "https://raw.githubusercontent.com/vandal-uv/NREMmodFC/main"
CACHE_DIR = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "lehue2025"
STAGES = ("W", "N1", "N2", "N3")
STAGE_COLORS = {"W": "#e06c88", "N1": "#f0b44b", "N2": "#66b27e", "N3": "#5b79b8"}

# Non-hypersynchronized balanced Wilson-Cowan parameters (TVB Additive nsig = D -> sqrt(2*D*dt))
NOISE_DIFFUSION_D = 1e-4
TR_SECONDS = 0.8
SWEEP_GRID_N = 12
SWEEP_DURATION_MS = 30000.0
MODALITY_DURATION_MS = 60000.0
MODALITY_SEEDS = (12, 24, 36)


def _ensure_file(rel_path: str, local_name: str) -> pathlib.Path:
    repo_file = CACHE_DIR / "repo" / rel_path
    if repo_file.exists():
        return repo_file
    cached = CACHE_DIR / "downloads" / local_name
    if cached.exists():
        return cached
    cached.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"{REPO_RAW}/{rel_path}",
        headers={"User-Agent": "tvb-paper-reproductions"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        cached.write_bytes(resp.read())
    return cached


def load_lehue2025_dataset() -> Dict[str, object]:
    """Load empirical AAL-90 SC, W/N1/N2/N3 FC matrices, and ACh/NA maps."""
    sc_path = _ensure_file("empirical/structural_Deco_AAL.txt", "structural_Deco_AAL.txt")
    sc = np.loadtxt(sc_path)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    sc = sc / max(np.max(sc), 1e-8)

    emp_fc: Dict[str, np.ndarray] = {}
    for st in STAGES:
        p = _ensure_file(f"empirical/mean_mat_{st}_8dic24.txt", f"mean_mat_{st}_8dic24.txt")
        mat = np.loadtxt(p)
        mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(mat, 1.0)
        emp_fc[st] = mat

    ach_map = np.load(_ensure_file("empirical/maps/DIST_VAChT_feobv_hc18_aghourian.npy", "ach_map.npy"))
    na_map = np.load(_ensure_file("empirical/maps/DIST_LC_proj.npy", "na_map.npy"))
    ach_shuf = np.load(_ensure_file("empirical/maps/SHUFFLED_DIST_VAChT_feobv_hc18_aghourian.npy", "ach_shuf.npy"))
    na_shuf = np.load(_ensure_file("empirical/maps/SHUFFLED_DIST_LC_proj.npy", "na_shuf.npy"))

    return {
        "sc": sc,
        "emp_fc": emp_fc,
        "ach_map": np.asarray(ach_map, dtype=np.float64) / max(float(np.mean(ach_map)), 1e-8),
        "na_map": np.asarray(na_map, dtype=np.float64) / max(float(np.mean(na_map)), 1e-8),
        "ach_shuf": np.asarray(ach_shuf, dtype=np.float64) / max(float(np.mean(ach_shuf)), 1e-8),
        "na_shuf": np.asarray(na_shuf, dtype=np.float64) / max(float(np.mean(na_shuf)), 1e-8),
        "source": "vandal-uv/NREMmodFC (AAL-90 SC, W/N1/N2/N3 FC, VAChT & LC maps)",
    }


def _build_wc_network(
    sc: np.ndarray,
    g_coupling: float = 1.0,
    a_e: np.ndarray | float = 3.2,
    c_ee: float = 3.5,
    dt: float = 1.0,
    sigma_d: float = NOISE_DIFFUSION_D,
) -> NetworkSet:
    """Build stock TVB ``models.WilsonCowan`` AAL-90 network with static FIC balance."""
    n = sc.shape[0]
    row_sum = sc.sum(axis=1)
    c_ie_vec = 2.5 + 0.3 * row_sum
    a_e_arr = np.broadcast_to(np.asarray(a_e, dtype=np.float64), (n,)).copy()
    model = models.WilsonCowan(
        c_ee=np.array([float(c_ee)]),
        c_ei=np.array([3.75]),
        c_ie=c_ie_vec,
        c_ii=np.array([0.0]),
        tau_e=np.array([10.0]),
        tau_i=np.array([20.0]),
        a_e=a_e_arr,
        b_e=np.array([1.0]),
        c_e=np.array([1.0]),
        theta_e=np.array([0.0]),
        a_i=np.array([2.5]),
        b_i=np.array([1.0]),
        c_i=np.array([1.0]),
        theta_i=np.array([0.0]),
        r_e=np.array([0.5]),
        r_i=np.array([0.5]),
        P=np.array([0.1]),
        Q=np.array([0.0]),
        variables_of_interest=("E",),
    )
    scheme = integrators.EulerStochastic(
        dt=dt,
        noise=noise.Additive(nsig=np.array([sigma_d, sigma_d])),
    )
    sn = Subnetwork(name="wc", nnodes=n, model=model, scheme=scheme)
    sn.projections = [
        intra(sn, "E", "E", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=g_coupling))
    ]
    return NetworkSet(subnets=[sn]).configure()


def fc_distance(sim_fc: np.ndarray, emp_fc: np.ndarray) -> float:
    """Authors' combined distance ``euccorr = euclid / max(|r|, 1e-3)``."""
    iu = np.triu_indices(sim_fc.shape[0], k=1)
    s, e = sim_fc[iu], emp_fc[iu]
    euclid = float(np.linalg.norm(s - e))
    r = float(pearsonr(s, e)[0]) if np.std(s) > 1e-8 and np.std(e) > 1e-8 else 0.0
    return euclid / max(abs(r), 1e-3)


def compute_integration_modularity(fc: np.ndarray) -> Tuple[float, float]:
    """Compute global integration (mean positive FC) and greedy modularity Q."""
    pos = np.clip(np.asarray(fc, dtype=np.float64).copy(), 0.0, 1.0)
    np.fill_diagonal(pos, 0.0)
    n = pos.shape[0]
    integration = float(np.mean(pos[np.triu_indices(n, k=1)]))
    if float(pos.sum()) <= 1e-8:
        return integration, 0.0
    graph = nx.from_numpy_array(pos)
    comms = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    mod_q = float(nx.community.modularity(graph, comms, weight="weight"))
    return integration, mod_q


def run_vulkan_2d_sweep(dataset: Dict[str, object]) -> Dict[str, object]:
    """Run ``12×12 × 30 s`` Vulkan 2D ``(ACh -> G, NA -> a_e)`` sweep with ``grid=True``."""
    sc = dataset["sc"]
    g_vals = np.linspace(0.5, 1.5, SWEEP_GRID_N, dtype=np.float64)
    ae_vals = np.linspace(2.0, 4.6, SWEEP_GRID_N, dtype=np.float64)
    net = _build_wc_network(sc, g_coupling=1.0, a_e=3.2, dt=1.0)

    # Warmup shader cache
    sweep(net, 200, params={"wc.a_e": ae_vals[:2]}, grid=False,
          monitors=[monitors.TemporalAverage(period=20.0)], device="vulkan:0")

    n_steps = int(SWEEP_DURATION_MS)
    pgrid = {"wc.intra.a": g_vals, "wc.a_e": ae_vals}
    t0 = time.perf_counter()
    res_v = sweep(
        net, n_steps, params=pgrid, grid=True,
        monitors=[monitors.TemporalAverage(period=20.0)], device="vulkan:0",
    )
    t_vul = time.perf_counter() - t0

    t0 = time.perf_counter()
    sweep(
        net, n_steps, params=pgrid, grid=True,
        monitors=[monitors.TemporalAverage(period=20.0)], device="cpu-openmp",
    )
    t_cpu = time.perf_counter() - t0

    if res_v.grid_shape is None:
        raise RuntimeError("Expected sweep(grid=True) to propagate grid_shape.")
    sq = np.asarray(res_v.squeezed())
    grid_e = np.asarray(res_v.grid_view(sq[:, :, 0, :]))
    n_g, n_a = res_v.grid_shape

    dist_maps = {st: np.zeros((n_g, n_a)) for st in STAGES}
    corr_maps = {st: np.zeros((n_g, n_a)) for st in STAGES}
    integ_grid = np.zeros((n_g, n_a))
    mod_grid = np.zeros((n_g, n_a))
    iu = np.triu_indices(sc.shape[0], k=1)
    burn = grid_e.shape[2] // 4

    for i in range(n_g):
        for j in range(n_a):
            sig = grid_e[i, j, burn:, :]
            fc = np.nan_to_num(np.corrcoef(sig.T), nan=0.0)
            np.fill_diagonal(fc, 1.0)
            integ_grid[i, j], mod_grid[i, j] = compute_integration_modularity(fc)
            for st in STAGES:
                emp = dataset["emp_fc"][st]
                dist_maps[st][i, j] = fc_distance(fc, emp)
                r = pearsonr(fc[iu], emp[iu])[0] if np.std(fc[iu]) > 1e-8 else 0.0
                corr_maps[st][i, j] = float(r)

    opt_homo = {}
    for st in STAGES:
        idx = np.unravel_index(int(np.argmin(dist_maps[st])), (n_g, n_a))
        opt_homo[st] = {
            "g": float(g_vals[idx[0]]),
            "ae": float(ae_vals[idx[1]]),
            "dist": float(dist_maps[st][idx]),
            "corr": float(corr_maps[st][idx]),
            "integ": float(integ_grid[idx]),
            "mod": float(mod_grid[idx]),
        }

    return {
        "g_vals": g_vals,
        "ae_vals": ae_vals,
        "dist_maps": dist_maps,
        "corr_maps": corr_maps,
        "integ_grid": integ_grid,
        "mod_grid": mod_grid,
        "opt_homo": opt_homo,
        "t_vulkan": t_vul,
        "t_cpu": t_cpu,
        "device_used": str(getattr(res_v, "device_used", "vulkan:0")),
        "had_non_finite": bool(np.any(getattr(res_v, "had_non_finite", False))),
        "grid_shape": tuple(int(v) for v in res_v.grid_shape),
        "duration_s": SWEEP_DURATION_MS / 1000.0,
    }


def _simulate_map_condition(
    sc: np.ndarray,
    g_vec: np.ndarray,
    a_e_vec: np.ndarray,
    duration_ms: float = MODALITY_DURATION_MS,
    seed: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run WilsonCowan with regional ACh coupling & NA slope maps + Balloon–Windkessel."""
    sc_mod = sc * np.clip(g_vec, 0.05, 3.0)[:, None]
    net = _build_wc_network(sc_mod, g_coupling=1.0, a_e=a_e_vec, dt=1.0)
    sim = Simulator(
        nets=net,
        monitors=[monitors.TemporalAverage(period=20.0)],
        simulation_length=duration_ms,
        backend="cpp",
    )
    sim.configure()
    res = sim.run(
        initial_conditions=[np.full((2, sc.shape[0], 1), 0.15, dtype=np.float64)],
        noise_seed=int(seed),
    )
    e_ts = np.asarray(res[0][1])[:, 0, :, 0]
    e_sub = e_ts[e_ts.shape[0] // 4:]
    # Remove DC offset prior to Balloon-Windkessel to prevent shared step-response hypersynchrony
    e_centered = e_sub - e_sub.mean(axis=0, keepdims=True)
    _, bold = apply_balloon_windkessel(e_centered, dt_ms=20.0, tr_ms=TR_SECONDS * 1000.0, drive_scale=0.1)
    b = np.nan_to_num(np.asarray(bold, dtype=np.float64), nan=0.0)
    burn_tr = min(15, b.shape[0] // 5)
    b = b[burn_tr:]
    b -= b.mean(axis=0, keepdims=True)
    if b.shape[0] > 18:
        b_filt, a_filt = butter(2, [0.02, 0.2], btype="bandpass", fs=1.0 / TR_SECONDS)
        b = filtfilt(b_filt, a_filt, b, axis=0)
    fc = np.nan_to_num(np.corrcoef(b.T), nan=0.0)
    np.fill_diagonal(fc, 1.0)
    iu = np.triu_indices(sc.shape[0], k=1)
    win = max(5, min(12, b.shape[0] // 3))
    vecs = [np.nan_to_num(np.corrcoef(b[s:s + win].T)[iu], nan=0.0) for s in range(0, b.shape[0] - win + 1, 2)]
    fcd = np.nan_to_num(np.corrcoef(np.vstack(vecs)), nan=0.0) if len(vecs) >= 3 else np.eye(1)
    return fc, fcd


def _run_modality_stage_seeds(
    sc: np.ndarray,
    emp_fc: np.ndarray,
    g_base: float,
    delta_g: float,
    ae_base: float,
    delta_ae: float,
    ach_vec: np.ndarray,
    na_vec: np.ndarray,
) -> Dict[str, object]:
    """Evaluate one (modality, stage) across ``MODALITY_SEEDS`` using both ACh and NA maps."""
    g_vec = np.clip(g_base + delta_g * ach_vec, 0.1, 2.8)
    ae_vec = np.clip(ae_base + delta_ae * na_vec, 0.8, 7.5)
    iu = np.triu_indices(sc.shape[0], k=1)
    dists, corrs, integs, mods = [], [], [], []
    fc_sample, fcd_sample = None, None
    for sd in MODALITY_SEEDS:
        fc, fcd = _simulate_map_condition(sc, g_vec=g_vec, a_e_vec=ae_vec, duration_ms=MODALITY_DURATION_MS, seed=sd)
        integ, mod_q = compute_integration_modularity(fc)
        dists.append(fc_distance(fc, emp_fc))
        corrs.append(float(pearsonr(fc[iu], emp_fc[iu])[0]) if np.std(fc[iu]) > 1e-8 else 0.0)
        integs.append(integ)
        mods.append(mod_q)
        if fc_sample is None:
            fc_sample, fcd_sample = fc, fcd
    return {
        "dist": float(np.mean(dists)),
        "dist_sd": float(np.std(dists)),
        "corr": float(np.mean(corrs)),
        "corr_sd": float(np.std(corrs)),
        "integ": float(np.mean(integs)),
        "integ_sd": float(np.std(integs)),
        "mod": float(np.mean(mods)),
        "mod_sd": float(np.std(mods)),
        "fc": fc_sample,
        "fcd": fcd_sample,
        "dg": float(delta_g),
        "da": float(delta_ae),
    }


def run_modality_comparison(dataset: Dict[str, object], sweep_res: Dict[str, object]) -> Dict[str, object]:
    """Compare empirical (VAChT + LC), homogeneous, and shuffled maps from 2D sweep optima."""
    sc = dataset["sc"]
    n = sc.shape[0]
    g_w = sweep_res["opt_homo"]["W"]["g"]
    ae_w = sweep_res["opt_homo"]["W"]["ae"]
    ones = np.ones(n, dtype=np.float64)

    map_specs = (
        ("homo", ones, ones),
        ("map", dataset["ach_map"], dataset["na_map"]),
        ("shuf", dataset["ach_shuf"], dataset["na_shuf"]),
    )
    results: Dict[str, dict] = {mod: {} for mod, _, _ in map_specs}
    emp_metrics = {}
    for st in STAGES:
        emp_i, emp_q = compute_integration_modularity(dataset["emp_fc"][st])
        emp_metrics[st] = {"integ": emp_i, "mod": emp_q}
        delta_g = sweep_res["opt_homo"][st]["g"] - g_w
        delta_ae = sweep_res["opt_homo"][st]["ae"] - ae_w
        for mod, ach_v, na_v in map_specs:
            results[mod][st] = _run_modality_stage_seeds(
                sc,
                dataset["emp_fc"][st],
                g_base=g_w,
                delta_g=delta_g,
                ae_base=ae_w,
                delta_ae=delta_ae,
                ach_vec=ach_v,
                na_vec=na_v,
            )
    return {
        "modalities": results,
        "emp_metrics": emp_metrics,
        "g_wake": g_w,
        "ae_wake": ae_w,
        "n_seeds": len(MODALITY_SEEDS),
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_cpu / max(t_vul, 1e-6):.2f}× GPU)"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_vul / max(t_cpu, 1e-6):.2f}× slower)"


def plot_lehue2025_main(dataset: Dict[str, object], sweep_res: Dict[str, object], mod_res: Dict[str, object]):
    """Render 4-panel reproduction mirroring Lehue et al. (2025) Figs. 3–5."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0), constrained_layout=True)

    # Panel A: 2D Vulkan (ACh -> G, NA -> a_e) euccorr landscape + W->N1->N2->N3 optima
    ax = axes[0, 0]
    g, ae = sweep_res["g_vals"], sweep_res["ae_vals"]
    im = ax.imshow(
        sweep_res["dist_maps"]["N3"].T,
        origin="lower",
        aspect="auto",
        extent=[g[0], g[-1], ae[0], ae[-1]],
        cmap="viridis_r",
    )
    pts = [(sweep_res["opt_homo"][st]["g"], sweep_res["opt_homo"][st]["ae"]) for st in STAGES]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, "w-", lw=1.8, alpha=0.85)
    for st, (px, py) in zip(STAGES, pts):
        ax.scatter([px], [py], color=STAGE_COLORS[st], edgecolor="k", s=95, zorder=5, label=st)
    ax.set_xlabel("Global coupling G (← high ACh | low ACh →)")
    ax.set_ylabel("Sigmoid slope $a_e$ (NA modulation)")
    ax.set_title(
        f"A. {sweep_res['device_used']} {sweep_res['grid_shape'][0]}×{sweep_res['grid_shape'][1]} sweep "
        f"({_timing_label(sweep_res['t_vulkan'], sweep_res['t_cpu'])})"
    )
    ax.legend(frameon=True, facecolor="white", framealpha=0.85, ncol=4, fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax, label="N3 FC euccorr")

    # Panel B: Modality goodness-of-fit with real multi-seed error bars
    ax = axes[0, 1]
    x = np.arange(len(STAGES))
    w = 0.26
    for mi, (mod, lbl, col) in enumerate((("homo", "Homogeneous", "#8c8c8c"), ("map", "Empirical ACh+NA", "#2b83e8"), ("shuf", "Shuffled null", "#d9822b"))):
        vals = [mod_res["modalities"][mod][st]["corr"] for st in STAGES]
        errs = [mod_res["modalities"][mod][st]["corr_sd"] for st in STAGES]
        ax.bar(x + (mi - 1) * w, vals, yerr=errs, width=w, color=col, label=lbl, alpha=0.9, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGES)
    ax.set_ylabel("BOLD FC correlation r")
    ax.set_title(f"B. Modality fit (n={mod_res['n_seeds']} seeds, mean ± SD)")
    ax.legend(frameon=False, fontsize=8.2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Integration vs. greedy modularity Q across W -> N1 -> N2 -> N3
    ax = axes[1, 0]
    emp_int = [mod_res["emp_metrics"][st]["integ"] for st in STAGES]
    sim_int = [mod_res["modalities"]["map"][st]["integ"] for st in STAGES]
    sim_int_sd = [mod_res["modalities"]["map"][st]["integ_sd"] for st in STAGES]
    emp_mod = [mod_res["emp_metrics"][st]["mod"] for st in STAGES]
    sim_mod = [mod_res["modalities"]["map"][st]["mod"] for st in STAGES]
    sim_mod_sd = [mod_res["modalities"]["map"][st]["mod_sd"] for st in STAGES]
    ax.plot(x, emp_int, "o-", color="#222222", lw=2.0, label="Emp integration")
    ax.errorbar(x, sim_int, yerr=sim_int_sd, fmt="s--", color="#2b83e8", lw=1.8, capsize=3, label="TVB map integration")
    ax2 = ax.twinx()
    ax2.plot(x, emp_mod, "^-", color="#c0392b", lw=2.0, label="Emp modularity Q")
    ax2.errorbar(x, sim_mod, yerr=sim_mod_sd, fmt="v--", color="#e67e22", lw=1.8, capsize=3, label="TVB map modularity Q")
    ax.set_xticks(x)
    ax.set_xticklabels(STAGES)
    ax.set_ylabel("Global integration (mean pos FC)")
    ax2.set_ylabel("Greedy modularity Q", color="#c0392b")
    ax.set_title("C. Integration / segregation (greedy modularity)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.6, loc="best")
    ax.grid(alpha=0.25)

    # Panel D: Simulated N3 BOLD FC vs Empirical N3 FC (split triangles)
    ax = axes[1, 1]
    emp_n3 = dataset["emp_fc"]["N3"]
    sim_n3 = mod_res["modalities"]["map"]["N3"]["fc"]
    combo = np.tril(emp_n3) + np.triu(sim_n3, k=1)
    im2 = ax.imshow(combo, vmin=-0.5, vmax=0.8, cmap="RdBu_r")
    ax.plot([0, 89], [0, 89], "k--", lw=1.0)
    ax.set_title(
        f"D. N3 BOLD FC: emp (lower) vs TVB (upper), "
        f"r={mod_res['modalities']['map']['N3']['corr']:.2f}"
    )
    ax.set_xlabel("AAL-90 region")
    ax.set_ylabel("AAL-90 region")
    fig.colorbar(im2, ax=ax, label="FC (r)")

    fig.suptitle(
        "Lehue et al. (2025) — TVB Reproduction (WilsonCowan + AAL-90 + VAChT/LC Maps)",
        fontsize=12.5,
        fontweight="bold",
    )
    return fig


def plot_lehue2025_paired_comparison(sweep_res: Dict[str, object], mod_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair original Lehue et al. (2025) Fig. 3 with our TVB reproduction via ``compose_paired_figure``."""
    import matplotlib.pyplot as plt

    repro_fig, (ax_t, ax_b) = plt.subplots(2, 1, figsize=(6.8, 7.2), constrained_layout=True)
    pts = [(mod_res["modalities"]["map"][st]["dg"], mod_res["modalities"]["map"][st]["da"]) for st in STAGES]
    xs, ys = zip(*pts)
    ax_t.plot(xs, ys, "k-", lw=1.6, alpha=0.7)
    grouped: Dict[Tuple[float, float], list[str]] = {}
    for st, (px, py) in zip(STAGES, pts):
        key = (round(px, 4), round(py, 4))
        grouped.setdefault(key, []).append(st)
        ax_t.scatter([px], [py], color=STAGE_COLORS[st], edgecolor="k", s=105, zorder=5)
    for (px, py), st_list in grouped.items():
        ax_t.annotate(
            ",".join(st_list),
            (px, py),
            textcoords="offset points",
            xytext=(8, 4),
            fontsize=9.5,
            fontweight="bold",
        )
    ax_t.margins(x=0.2, y=0.2)
    ax_t.axhline(0, color="#aaa", lw=0.8, ls="--")
    ax_t.axvline(0, color="#aaa", lw=0.8, ls="--")
    ax_t.set_xlabel("ΔG vs. Wake optimum (ACh modulation)")
    ax_t.set_ylabel("Δ$a_e$ vs. Wake optimum (NA modulation)")
    ax_t.set_title("TVB sweep-derived W → N1 → N2 → N3 trajectory", loc="left", fontsize=9.5)
    ax_t.grid(alpha=0.25)

    x = np.arange(len(STAGES))
    w = 0.26
    for mi, (mod, lbl, col) in enumerate((("homo", "homo", "#8c8c8c"), ("map", "map", "#2b83e8"), ("shuf", "shuf", "#d9822b"))):
        vals = [mod_res["modalities"][mod][st]["dist"] for st in STAGES]
        errs = [mod_res["modalities"][mod][st]["dist_sd"] for st in STAGES]
        ax_b.bar(x + (mi - 1) * w, vals, yerr=errs, width=w, color=col, label=lbl, alpha=0.9, capsize=2.5)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(STAGES)
    ax_b.set_ylabel("euccorr distance to empirical FC")
    ax_b.set_title(f"TVB distance across modalities (n={mod_res['n_seeds']} seeds)", loc="left", fontsize=9.5)
    ax_b.legend(frameon=False, ncol=3, fontsize=8.5)
    ax_b.grid(axis="y", alpha=0.25)

    fig = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original — Lehue et al., PLOS Comput Biol 21(10):e1012852 (2025), Fig. 3 (CC-BY 4.0)",
        repro_title="TVB Reproduction — WilsonCowan (2D sweep + VAChT/LC maps)",
        layout="horizontal",
        figsize=(13.8, 7.2),
    )
    plt.close(repro_fig)
    return fig
