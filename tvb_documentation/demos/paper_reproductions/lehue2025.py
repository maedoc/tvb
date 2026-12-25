# -*- coding: utf-8 -*-
"""Helpers for reproducing Lehue et al. (2025).

Lehue, F., Coronel-Oliveros, C., Medel, V., Liebe, T., Kaufmann, J.,
Orellana, S., Becerra, D., Tagliazucchi, E., & Orio, P. (2025).
*Noradrenaline and acetylcholine shape functional connectivity organization of
NREM substages: An empirical and simulation study.*
PLOS Computational Biology 21(10):e1012852 (2025),
DOI: ``10.1371/journal.pcbi.1012852``.
Reference repo: ``https://github.com/vandal-uv/NREMmodFC``.

Uses TVB's ``models.ExprModel.from_equations`` to implement the exact 3-variable
plastic Wilson–Cowan equations from ``netwWilsonCowanPlastic.py:81-83``
(eliminating the ``c_ei`` / ``c_ie`` swap ambiguity of static approximations):
- ``dE/dt = (-E + (1 - r_e*E) * S(c_ee*E - a_ie*I + g_node*c_coup + P - mu, a_e)) / tau_e``
- ``dI/dt = (-I + (1 - r_i*I) * S(c_ei*E - c_ii*I + Q - mu, a_i)) / tau_i``
- ``da_ie/dt = I * (E - rho_e) / tau_ip``

Uses ``SC_opti_25julio.txt``, empirical W/N1/N2/N3 FC matrices, empirical VAChT
(ACh) and LC-tractography (NA) maps, and homotopically symmetric shuffled nulls
(``SHUFFLED_SYMM_DIST_*``). Runs independent per-modality 2D Vulkan sweeps
(``grid=True``, ``derived=``, ``device="vulkan:0"``) with Stage 1
``apply_balloon_windkessel(..., preset="stephan2007_3t")``, ``TR = 2.0 s``, and
2nd-order Bessel ``[0.01, 0.1] Hz`` filtering inside BOTH the sweep and
multi-seed evaluation pipelines.
"""

from __future__ import annotations

import pathlib
import time
import warnings
from typing import Dict, Tuple

from matplotlib.colors import LogNorm
import networkx as nx
import numpy as np
from scipy.signal import bessel, sosfiltfilt
from scipy.stats import pearsonr

from tvb.analyzers import apply_balloon_windkessel, compute_fc
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    intra,
)

from . import data_utils
from .data_utils import compose_paired_figure

REPO_RAW = "https://raw.githubusercontent.com/vandal-uv/NREMmodFC/main"
CACHE_DIR = data_utils.cache_dir("lehue2025")
STAGES = ("W", "N1", "N2", "N3")
STAGE_COLORS = {"W": "#e06c88", "N1": "#f0b44b", "N2": "#66b27e", "N3": "#5b79b8"}

NOISE_DIFFUSION_D = 0.002  # upstream D = 0.002 s^{1/2} inside sigmoid S(...)
TR_SECONDS = 2.0
BOLD_PRESET = "stephan2007_3t"
BOLD_DRIVE_SCALE = 0.5
BAND_HZ = (0.01, 0.1)
BASE_G = 0.16   # upstream whole_sweep_both_maps.py:30
BASE_AE = 7.68  # upstream whole_sweep_both_maps.py:31
SWEEP_DT_MS = 0.2
SWEEP_GRID_N = 6
RHO_E_TARGET = 0.18  # paper Eq. (3) p. 17 & upstream whole_sweep_both_maps.py:72 / run_many_seeds.py:81 (overrides netwWilsonCowanPlastic.py:32 default 0.14)
TAU_IP_STAGES_MS = ((50.0, 30000.0), (1000.0, 20000.0))  # fast-to-slow pre-equilibration (scaled from 600 s each)
TAU_IP_PROD_MS = 2000.0  # upstream netwWilsonCowanPlastic.py:33 tau_ip = 2 s
SWEEP_DURATION_MS = 100000.0
MODALITY_DURATION_MS = 100000.0
MODALITY_SEEDS = (12, 24, 36)
G_BOUNDS = (0.02, 2.0)
AE_BOUNDS = (2.0, 12.0)


def _ensure_file(rel_path: str, local_name: str) -> pathlib.Path:
    repo_file = CACHE_DIR / "repo" / rel_path
    if repo_file.exists():
        return repo_file
    cached = CACHE_DIR / "downloads" / local_name
    return data_utils.ensure_file(f"{REPO_RAW}/{rel_path}", cached, timeout=30.0)


def load_lehue2025_dataset() -> Dict[str, object]:
    """Load Hopf-optimized AAL-90 SC, W/N1/N2/N3 FC, and symmetric-null ACh/NA maps."""
    sc_path = _ensure_file("SC_opti_25julio.txt", "SC_opti_25julio.txt")
    sc = np.loadtxt(sc_path)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)

    emp_fc: Dict[str, np.ndarray] = {}
    for st in STAGES:
        p = _ensure_file(f"empirical/mean_mat_{st}_8dic24.txt", f"mean_mat_{st}_8dic24.txt")
        mat = np.loadtxt(p)
        mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(mat, 1.0)
        emp_fc[st] = mat

    ach_map = np.load(_ensure_file("empirical/maps/DIST_VAChT_feobv_hc18_aghourian.npy", "ach_map.npy"))
    na_map = np.load(_ensure_file("empirical/maps/DIST_LC_proj.npy", "na_map.npy"))
    # Homotopically symmetric distance-preserving shuffled nulls (whole_sweep_both_maps.py:46,50)
    ach_shuf = np.load(_ensure_file("empirical/maps/SHUFFLED_SYMM_DIST_VAChT_feobv_hc18_aghourian.npy", "ach_shuf_symm.npy"))
    na_shuf = np.load(_ensure_file("empirical/maps/SHUFFLED_SYMM_DIST_LC_proj.npy", "na_shuf_symm.npy"))

    ach_map = np.asarray(ach_map, dtype=np.float64) / max(float(np.mean(ach_map)), 1e-8)
    na_map = np.asarray(na_map, dtype=np.float64) / max(float(np.mean(na_map)), 1e-8)
    ach_shuf = np.asarray(ach_shuf, dtype=np.float64) / max(float(np.mean(ach_shuf)), 1e-8)
    na_shuf = np.asarray(na_shuf, dtype=np.float64) / max(float(np.mean(na_shuf)), 1e-8)

    lr_na = float(pearsonr(na_map[:45], na_map[45:][::-1])[0])
    lr_na_shuf = float(pearsonr(na_shuf[:45], na_shuf[45:][::-1])[0])
    lr_ach = float(pearsonr(ach_map[:45], ach_map[45:][::-1])[0])
    lr_ach_shuf = float(pearsonr(ach_shuf[:45], ach_shuf[45:][::-1])[0])

    return {
        "sc": sc,
        "emp_fc": emp_fc,
        "ach_map": ach_map,
        "na_map": na_map,
        "ach_shuf": ach_shuf,
        "na_shuf": na_shuf,
        "lr_corr": {"na": lr_na, "na_shuf": lr_na_shuf, "ach": lr_ach, "ach_shuf": lr_ach_shuf},
        "source": "vandal-uv/NREMmodFC (SC_opti_25julio, W/N1/N2/N3 FC, VAChT/LC + SYMM nulls)",
    }


_WCP_CLS = None


def get_wilson_cowan_plastic_cls(dt_ms: float = SWEEP_DT_MS, tau_ip_ms: float = TAU_IP_PROD_MS):
    """Build (and cache) the exact plastic Wilson–Cowan ``ExprModel`` class with noise inside ``S(...)``."""
    global _WCP_CLS
    key = (round(float(dt_ms), 6), round(float(tau_ip_ms), 3))
    if _WCP_CLS is None or not isinstance(_WCP_CLS, dict):
        _WCP_CLS = {}
    if key in _WCP_CLS:
        return _WCP_CLS[key]
    cls = models.ExprModel.from_equations(
        name=f"WilsonCowanPlasticMap_dt{int(round(dt_ms * 1000))}_tip{int(round(tau_ip_ms))}",
        state_vars=("E", "I", "a_ie", "eta"),
        params={
            "c_ee": 3.5, "c_ei": 3.75, "c_ii": 0.0,
            "tau_e": 10.0, "tau_i": 20.0, "tau_ip": float(tau_ip_ms), "tau_eta": float(dt_ms),
            "r_e": 0.5, "r_i": 0.5, "P": 0.4, "Q": 0.0,
            "a_e": BASE_AE, "a_i": 4.0, "mu": 1.0, "rho_e": RHO_E_TARGET, "g_node": BASE_G,
        },
        intermediates=[
            # Exact Lehue et al. (2025) convention: plastic a_ie acts I->E, c_ei=3.75 acts E->I,
            # and white-noise state eta (tau_eta=dt) enters inside sigmoid S(...).
            ("x_e", "c_ee*E - a_ie*I + g_node*c_coup + P + eta - mu"),
            ("x_i", "c_ei*E - c_ii*I + Q - mu"),
            ("s_e", "1.0 / (1.0 + exp(-clip(a_e * x_e, -50.0, 50.0)))"),
            ("s_i", "1.0 / (1.0 + exp(-clip(a_i * x_i, -50.0, 50.0)))"),
        ],
        equations={
            "E": "(-E + (1.0 - r_e*E)*s_e) / tau_e",
            "I": "(-I + (1.0 - r_i*I)*s_i) / tau_i",
            "a_ie": "I * (E - rho_e) / tau_ip",
            "eta": "-eta / tau_eta",
        },
        cvar=(0,),
        coupling_terms=("c_coup",),
        ranges={"E": (0.0, 1.0), "I": (0.0, 1.0), "a_ie": (0.0, 20.0), "eta": (-2.0, 2.0)},
        boundaries={"E": (0.0, 1.0), "I": (0.0, 1.0), "a_ie": (0.0, 25.0), "eta": (-5.0, 5.0)},
        voi=("E",),
        doc="Wilson–Cowan with homeostatic inhibitory plasticity & noise inside S (netwWilsonCowanPlastic.py).",
    )
    _WCP_CLS[key] = cls
    return cls


def _nsig_eta_for_dt(dt_ms: float, d_s: float = NOISE_DIFFUSION_D) -> float:
    """Convert upstream ``D`` (s^1/2) inside ``S(...)`` to TVB ``Additive`` ``nsig`` at step ``dt_ms``.

    Verified against upstream ``netwWilsonCowanPlastic.py:56-57,80-81`` where ``sqdtD = D / sqrt(dt_s)``
    with ``dt_s = dt_ms / 1000``; for ``tau_eta = dt_ms``, ``EulerStochastic`` gives
    ``Var(eta) = 2 * nsig * dt_ms = D^2 / dt_s``, i.e. ``nsig = 500 * D^2 / dt_ms^2``.
    """
    return 500.0 * (float(d_s) ** 2) / (float(dt_ms) ** 2)


def build_wc_network(
    sc: np.ndarray,
    g_node: np.ndarray | float = BASE_G,
    a_e: np.ndarray | float = BASE_AE,
    dt: float = SWEEP_DT_MS,
    sigma_d: float = NOISE_DIFFUSION_D,
    tau_ip_ms: float = TAU_IP_PROD_MS,
) -> NetworkSet:
    """Build 90-node ``WilsonCowanPlasticMap`` mosaic network."""
    n = sc.shape[0]
    g_arr = np.broadcast_to(np.asarray(g_node, dtype=np.float64), (n,)).copy()
    ae_arr = np.broadcast_to(np.asarray(a_e, dtype=np.float64), (n,)).copy()
    cls = get_wilson_cowan_plastic_cls(dt_ms=dt, tau_ip_ms=tau_ip_ms)
    model = cls(a_e=ae_arr, g_node=g_arr)
    nsig_eta = _nsig_eta_for_dt(dt, sigma_d)
    scheme = integrators.EulerStochastic(
        dt=dt,
        noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, nsig_eta])),
    )
    sn = Subnetwork(name="wc", nnodes=n, model=model, scheme=scheme)
    sn.projections = [
        intra(sn, "E", "E", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    return NetworkSet(subnets=[sn]).configure()


def equilibrate_initial_state(
    sc: np.ndarray,
    g_node: np.ndarray | float = BASE_G,
    a_e: np.ndarray | float = BASE_AE,
    dt: float = SWEEP_DT_MS,
    sigma_d: float = NOISE_DIFFUSION_D,
    stages: Tuple[Tuple[float, float], ...] = TAU_IP_STAGES_MS,
    seed: int = 12,
) -> np.ndarray:
    """Run staged fast-to-slow ``tau_ip`` pre-equilibration (upstream 0.05 -> 1 -> 2 s schedule)."""
    ic = default_initial_state(sc.shape[0])
    for idx, (tau_ip_ms, dur_ms) in enumerate(stages):
        net = build_wc_network(sc, g_node=g_node, a_e=a_e, dt=dt, sigma_d=sigma_d, tau_ip_ms=tau_ip_ms)
        net.subnets[0].model.variables_of_interest = ("E", "I", "a_ie", "eta")
        net.configure()
        sim = Simulator(
            nets=net,
            monitors=[monitors.Raw()],
            simulation_length=float(dur_ms),
            backend="cpp",
        ).configure()
        res = sim.run(initial_conditions=[ic], noise_seed=int(seed + idx * 1009))
        ic = np.asarray(res[0][1][-1], dtype=np.float64).reshape(4, sc.shape[0], 1).copy()
    return ic


def default_initial_state(n_nodes: int) -> np.ndarray:
    """Initial condition array ``(4, n_nodes, 1)`` for ``(E, I, a_ie, eta)``."""
    ic = np.zeros((4, n_nodes, 1), dtype=np.float64)
    ic[0] = 0.10
    ic[1] = 0.10
    ic[2] = 2.5
    ic[3] = 0.0
    return ic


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


def compute_bold_fc(e_ts: np.ndarray, dt_ms: float = 20.0, burn_frac: float = 0.25) -> np.ndarray:
    """Convert excitatory activity ``E`` to Stephan 2007 3T BOLD FC (2nd-order Bessel SOS)."""
    burn = int(e_ts.shape[0] * burn_frac)
    e_sub = e_ts[burn:]
    if float(np.std(e_sub)) < 1e-4:
        return np.eye(e_ts.shape[1], dtype=np.float64)
    e_centered = e_sub - e_sub.mean(axis=0, keepdims=True)
    _, bold = apply_balloon_windkessel(
        e_centered,
        dt_ms=dt_ms,
        tr_ms=TR_SECONDS * 1000.0,
        drive_scale=BOLD_DRIVE_SCALE,
        preset=BOLD_PRESET,
    )
    b = np.nan_to_num(np.asarray(bold, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    burn_tr = min(10, b.shape[0] // 5)
    b = b[burn_tr:]
    b -= b.mean(axis=0, keepdims=True)
    if b.shape[0] > 18:
        sos_bes = bessel(2, list(BAND_HZ), btype="bandpass", fs=1.0 / TR_SECONDS, output="sos")
        b = sosfiltfilt(sos_bes, b, axis=0)
    else:
        warnings.warn(
            f"compute_bold_fc: only {b.shape[0]} post-burn BOLD TRs (<= 18); "
            f"skipping Bessel {BAND_HZ} Hz bandpass filter.",
            RuntimeWarning,
            stacklevel=2,
        )
    return compute_fc(b)


def _score_bold_grid(
    dataset: Dict[str, object],
    grid_e: np.ndarray,
    dg_vals: np.ndarray,
    da_vals: np.ndarray,
) -> Dict[str, object]:
    n_g, n_a = len(dg_vals), len(da_vals)
    n = dataset["sc"].shape[0]
    iu = np.triu_indices(n, k=1)
    dist_maps = {st: np.zeros((n_g, n_a)) for st in STAGES}
    corr_maps = {st: np.zeros((n_g, n_a)) for st in STAGES}
    integ_grid = np.zeros((n_g, n_a))
    mod_grid = np.zeros((n_g, n_a))
    for i in range(n_g):
        for j in range(n_a):
            fc = compute_bold_fc(grid_e[i, j], dt_ms=20.0, burn_frac=0.25)
            integ_grid[i, j], mod_grid[i, j] = compute_integration_modularity(fc)
            for st in STAGES:
                emp = dataset["emp_fc"][st]
                dist_maps[st][i, j] = fc_distance(fc, emp)
                r = pearsonr(fc[iu], emp[iu])[0] if np.std(fc[iu]) > 1e-8 else 0.0
                corr_maps[st][i, j] = float(r)
    opt = _extract_stage_optima(dist_maps, corr_maps, integ_grid, mod_grid, dg_vals, da_vals)
    return {
        "dist_maps": dist_maps,
        "corr_maps": corr_maps,
        "integ_grid": integ_grid,
        "mod_grid": mod_grid,
        "opt": opt,
    }


def _extract_stage_optima(
    dist_maps: Dict[str, np.ndarray],
    corr_maps: Dict[str, np.ndarray],
    integ_grid: np.ndarray,
    mod_grid: np.ndarray,
    dg_vals: np.ndarray,
    da_vals: np.ndarray,
) -> Dict[str, dict]:
    opt = {}
    shape = (len(dg_vals), len(da_vals))
    for st in STAGES:
        idx = np.unravel_index(int(np.argmin(dist_maps[st])), shape)
        opt[st] = {
            "dg": float(dg_vals[idx[0]]),
            "da": float(da_vals[idx[1]]),
            "g": float(BASE_G + dg_vals[idx[0]]),
            "ae": float(BASE_AE + da_vals[idx[1]]),
            "dist": float(dist_maps[st][idx]),
            "corr": float(corr_maps[st][idx]),
            "integ": float(integ_grid[idx]),
            "mod": float(mod_grid[idx]),
        }
    return opt


def _run_single_modality_sweep(
    dataset: Dict[str, object],
    net: NetworkSet,
    ic: np.ndarray,
    dg_vals: np.ndarray,
    da_vals: np.ndarray,
    ach_vec: np.ndarray,
    na_vec: np.ndarray,
    duration_ms: float = SWEEP_DURATION_MS,
    benchmark_cpu: bool = False,
) -> Dict[str, object]:
    derived = {
        "wc.g_node": lambda p: np.clip(BASE_G + np.asarray(p["dg"])[:, None] * ach_vec[None, :], G_BOUNDS[0], G_BOUNDS[1]),
        "wc.a_e": lambda p: np.clip(BASE_AE + np.asarray(p["da"])[:, None] * na_vec[None, :], AE_BOUNDS[0], AE_BOUNDS[1]),
    }
    mon = [monitors.TemporalAverage(period=20.0)]
    pgrid = {"dg": dg_vals, "da": da_vals}
    n_steps = int(round(duration_ms / SWEEP_DT_MS))
    t0 = time.perf_counter()
    res_v = sweep(net, n_steps=n_steps, params=pgrid, derived=derived, grid=True, initial_states=[ic], monitors=mon, device="vulkan:0", seed=42)
    t_vul = time.perf_counter() - t0
    t_cpu = float("nan")
    if benchmark_cpu:
        t0 = time.perf_counter()
        sweep(net, n_steps=n_steps, params=pgrid, derived=derived, grid=True, initial_states=[ic], monitors=mon, device="cpu-openmp", seed=42)
        t_cpu = time.perf_counter() - t0
    if res_v.grid_shape is None:
        raise RuntimeError("Expected sweep(grid=True) to propagate grid_shape.")
    sq = np.asarray(res_v.squeezed())
    grid_e = np.asarray(res_v.grid_view(sq[:, :, 0, :]))
    scored = _score_bold_grid(dataset, grid_e, dg_vals, da_vals)
    return {
        **scored,
        "t_vulkan": t_vul,
        "t_cpu": t_cpu,
        "device_used": str(getattr(res_v, "device_used", "cpu-openmp")),
        "had_non_finite": bool(np.any(getattr(res_v, "had_non_finite", False))),
        "grid_shape": tuple(int(v) for v in res_v.grid_shape),
    }


def run_vulkan_2d_sweeps(
    dataset: Dict[str, object],
    net: NetworkSet | None = None,
    grid_n: int = SWEEP_GRID_N,
    duration_ms: float = SWEEP_DURATION_MS,
) -> Dict[str, object]:
    """Run independent per-modality ``(ΔG·ACh, Δa_e·NA)`` 2D BOLD sweeps (default ``cpu-openmp``)."""
    sc = dataset["sc"]
    n = sc.shape[0]
    if net is None:
        net = build_wc_network(sc)
    ic = equilibrate_initial_state(sc, g_node=BASE_G, a_e=BASE_AE, dt=SWEEP_DT_MS, seed=42)
    # Expand past the old +0.28 corner so N3 separates into the non-saturated integ~0.35-0.60 regime.
    dg_vals = np.linspace(-0.08, 0.45, grid_n, dtype=np.float64)
    da_vals = np.linspace(-0.25, 0.15, grid_n, dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)

    # Warmup shader cache once for Vulkan timing comparison
    sweep(
        net, simulation_length=200.0, params={"dg": dg_vals[:2]},
        derived={"wc.g_node": lambda p: np.clip(BASE_G + np.asarray(p["dg"])[:, None] * ones[None, :], G_BOUNDS[0], G_BOUNDS[1])},
        grid=False, initial_states=[ic], monitors=[monitors.TemporalAverage(period=20.0)], device="vulkan:0", seed=42,
    )

    specs = (
        ("homo", ones, ones, False),
        ("map", dataset["ach_map"], dataset["na_map"], False),
        ("shuf", dataset["ach_shuf"], dataset["na_shuf"], False),
    )
    by_mod = {}
    for mod, av, nv, bench in specs:
        by_mod[mod] = _run_single_modality_sweep(
            dataset, net, ic, dg_vals, da_vals, av, nv, duration_ms=duration_ms, benchmark_cpu=bench,
        )
    homo = by_mod["homo"]
    return {
        "dg_vals": dg_vals,
        "da_vals": da_vals,
        "by_mod": by_mod,
        "dist_maps": by_mod["map"]["dist_maps"],
        "opt_homo": homo["opt"],
        "opt_map": by_mod["map"]["opt"],
        "opt_shuf": by_mod["shuf"]["opt"],
        "t_vulkan": homo["t_vulkan"],
        "t_cpu": homo["t_cpu"],
        "device_used": homo["device_used"],
        "had_non_finite": any(v["had_non_finite"] for v in by_mod.values()),
        "grid_shape": homo["grid_shape"],
        "duration_s": duration_ms / 1000.0,
        "ic_base": ic,
    }


def _simulate_map_condition(
    sc: np.ndarray,
    g_vec: np.ndarray,
    a_e_vec: np.ndarray,
    duration_ms: float = MODALITY_DURATION_MS,
    seed: int = 12,
    ic_init: np.ndarray | None = None,
) -> np.ndarray:
    ic = equilibrate_initial_state(sc, g_node=g_vec, a_e=a_e_vec, dt=SWEEP_DT_MS, seed=seed) if ic_init is None else ic_init
    net = build_wc_network(sc, g_node=g_vec, a_e=a_e_vec, dt=SWEEP_DT_MS, tau_ip_ms=TAU_IP_PROD_MS)
    sim = Simulator(
        nets=net,
        monitors=[monitors.TemporalAverage(period=20.0)],
        simulation_length=duration_ms,
        backend="cpp",
    )
    sim.configure()
    res = sim.run(initial_conditions=[ic], noise_seed=int(seed))
    e_ts = np.asarray(res[0][1])[:, 0, :, 0]
    return compute_bold_fc(e_ts, dt_ms=20.0, burn_frac=0.25)


def _eval_modality_stage_seeds(
    sc: np.ndarray,
    emp_fc: np.ndarray,
    dg: float,
    da: float,
    ach_vec: np.ndarray,
    na_vec: np.ndarray,
    duration_ms: float = MODALITY_DURATION_MS,
    seeds: Tuple[int, ...] = MODALITY_SEEDS,
    ic_init: np.ndarray | None = None,
) -> Dict[str, object]:
    raw_g = BASE_G + dg * ach_vec
    raw_ae = BASE_AE + da * na_vec
    g_vec = np.clip(raw_g, G_BOUNDS[0], G_BOUNDS[1])
    ae_vec = np.clip(raw_ae, AE_BOUNDS[0], AE_BOUNDS[1])
    n_clip_g = int(np.sum((raw_g < G_BOUNDS[0]) | (raw_g > G_BOUNDS[1])))
    n_clip_ae = int(np.sum((raw_ae < AE_BOUNDS[0]) | (raw_ae > AE_BOUNDS[1])))
    iu = np.triu_indices(sc.shape[0], k=1)
    dists, corrs, integs, mods = [], [], [], []
    fc_sample = None
    # Reuse the sweep baseline IC when provided so Cell 3 and Cell 4 evaluate the same dynamical basin.
    ic_eq = equilibrate_initial_state(sc, g_node=g_vec, a_e=ae_vec, dt=SWEEP_DT_MS, seed=seeds[0]) if ic_init is None else ic_init
    for sd in seeds:
        fc = _simulate_map_condition(sc, g_vec=g_vec, a_e_vec=ae_vec, duration_ms=duration_ms, seed=sd, ic_init=ic_eq)
        integ, mod_q = compute_integration_modularity(fc)
        dists.append(fc_distance(fc, emp_fc))
        corrs.append(float(pearsonr(fc[iu], emp_fc[iu])[0]) if np.std(fc[iu]) > 1e-8 else 0.0)
        integs.append(integ)
        mods.append(mod_q)
        if fc_sample is None:
            fc_sample = fc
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
        "dg": float(dg),
        "da": float(da),
        "n_clip_g": n_clip_g,
        "n_clip_ae": n_clip_ae,
    }


def run_modality_comparison(
    dataset: Dict[str, object],
    sweep_res: Dict[str, object],
    duration_ms: float = MODALITY_DURATION_MS,
    seeds: Tuple[int, ...] = MODALITY_SEEDS,
) -> Dict[str, object]:
    """Evaluate each modality at its own independent 2D sweep optimum across seeds (batched GPU)."""
    sc = dataset["sc"]
    n = sc.shape[0]
    ones = np.ones(n, dtype=np.float64)
    map_specs = (
        ("homo", ones, ones, sweep_res["opt_homo"]),
        ("map", dataset["ach_map"], dataset["na_map"], sweep_res["opt_map"]),
        ("shuf", dataset["ach_shuf"], dataset["na_shuf"], sweep_res["opt_shuf"]),
    )
    results: Dict[str, dict] = {mod: {} for mod, _, _, _ in map_specs}
    emp_metrics = {
        st: dict(zip(("integ", "mod"), compute_integration_modularity(dataset["emp_fc"][st])))
        for st in STAGES
    }

    # Pack all 12 (stage, modality) optima into one batched Vulkan sweep over `seeds`.
    g_list, ae_list, meta = [], [], []
    for st in STAGES:
        for mod, ach_v, na_v, opt_dict in map_specs:
            dg = float(opt_dict[st]["dg"])
            da = float(opt_dict[st]["da"])
            raw_g = BASE_G + dg * ach_v
            raw_ae = BASE_AE + da * na_v
            g_vec = np.clip(raw_g, G_BOUNDS[0], G_BOUNDS[1])
            ae_vec = np.clip(raw_ae, AE_BOUNDS[0], AE_BOUNDS[1])
            n_clip_g = int(np.sum((raw_g < G_BOUNDS[0]) | (raw_g > G_BOUNDS[1])))
            n_clip_ae = int(np.sum((raw_ae < AE_BOUNDS[0]) | (raw_ae > AE_BOUNDS[1])))
            g_list.append(g_vec)
            ae_list.append(ae_vec)
            meta.append((st, mod, dg, da, n_clip_g, n_clip_ae))

    net = build_wc_network(sc, g_node=BASE_G, a_e=BASE_AE, dt=SWEEP_DT_MS, tau_ip_ms=TAU_IP_PROD_MS)
    ic_eq = sweep_res.get("ic_base")
    if ic_eq is None:
        ic_eq = equilibrate_initial_state(sc, g_node=BASE_G, a_e=BASE_AE, dt=SWEEP_DT_MS, seed=seeds[0])
    n_steps = int(round(duration_ms / SWEEP_DT_MS))
    iu = np.triu_indices(n, k=1)
    n_cfg = len(meta)
    n_seeds = len(seeds)
    # Use a single call over all 12 configs per seed so we have full shape control (n_cfg, T, n_nodes).
    e_by_seed = []
    for sd in seeds:
        res_s = sweep(
            net,
            n_steps=n_steps,
            params={"wc.g_node": np.stack(g_list, axis=0), "wc.a_e": np.stack(ae_list, axis=0)},
            grid=False,
            initial_states=[ic_eq],
            monitors=[monitors.TemporalAverage(period=20.0)],
            device="vulkan:0",
            seed=int(sd),
        )
        sq = np.asarray(res_s.squeezed())
        e_by_seed.append(sq[:, :, 0, :] if sq.ndim == 4 else sq)

    for ci, (st, mod, dg, da, n_clip_g, n_clip_ae) in enumerate(meta):
        emp_fc = dataset["emp_fc"][st]
        dists, corrs, integs, mods = [], [], [], []
        fc_sample = None
        for si in range(n_seeds):
            fc = compute_bold_fc(e_by_seed[si][ci], dt_ms=20.0, burn_frac=0.25)
            integ, mod_q = compute_integration_modularity(fc)
            dists.append(fc_distance(fc, emp_fc))
            corrs.append(float(pearsonr(fc[iu], emp_fc[iu])[0]) if np.std(fc[iu]) > 1e-8 else 0.0)
            integs.append(integ)
            mods.append(mod_q)
            if fc_sample is None:
                fc_sample = fc
        results[mod][st] = {
            "dist": float(np.mean(dists)),
            "dist_sd": float(np.std(dists)),
            "corr": float(np.mean(corrs)),
            "corr_sd": float(np.std(corrs)),
            "integ": float(np.mean(integs)),
            "integ_sd": float(np.std(integs)),
            "mod": float(np.mean(mods)),
            "mod_sd": float(np.std(mods)),
            "fc": fc_sample,
            "dg": dg,
            "da": da,
            "n_clip_g": n_clip_g,
            "n_clip_ae": n_clip_ae,
        }
    return {
        "modalities": results,
        "emp_metrics": emp_metrics,
        "n_seeds": n_seeds,
        "duration_s": duration_ms / 1000.0,
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if not np.isfinite(t_vul):
        return f"CPU {t_cpu:.2f}s"
    if not np.isfinite(t_cpu):
        return f"{t_vul:.2f}s"
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_cpu / max(t_vul, 1e-6):.2f}× GPU"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_vul / max(t_cpu, 1e-6):.2f}× slower"


def _scatter_stage_points(ax, pts_by_stage, xlabel: str, ylabel: str, title: str) -> None:
    """Plot W -> N1 -> N2 -> N3 points with grouped labels to avoid hidden overlaps."""
    pts = [pts_by_stage[st] for st in STAGES]
    xs, ys = zip(*pts)
    ax.plot(xs, ys, "w-", lw=1.6, alpha=0.85, zorder=3)
    grouped: Dict[Tuple[float, float], list[str]] = {}
    for st, (px, py) in zip(STAGES, pts):
        key = (round(px, 3), round(py, 3))
        grouped.setdefault(key, []).append(st)
        ax.scatter([px], [py], color=STAGE_COLORS[st], edgecolor="k", s=95, zorder=5, label=st)
    for (px, py), st_list in grouped.items():
        ax.annotate(
            ",".join(st_list),
            (px, py),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=8.5,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.18", fc="black", alpha=0.55, ec="none"),
            zorder=6,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def plot_lehue2025_main(dataset: Dict[str, object], sweep_res: Dict[str, object], mod_res: Dict[str, object]):
    """Render 4-panel reproduction mirroring Lehue et al. (2025) Figs. 3–5."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), constrained_layout=True)

    # Panel A: Empirical-map 2D (ΔG·VAChT, Δa_e·LC) BOLD euccorr landscape (LogNorm to reveal basin)
    ax = axes[0, 0]
    dg, da = sweep_res["dg_vals"], sweep_res["da_vals"]
    d_map = np.asarray(sweep_res["dist_maps"]["N3"], dtype=np.float64)
    pos_vals = d_map[np.isfinite(d_map) & (d_map > 0.0)]
    vmin_log = max(float(pos_vals.min()) if pos_vals.size else 1.0, 1.0)
    vmax_log = max(float(pos_vals.max()) if pos_vals.size else 100.0, vmin_log * 1.1)
    im = ax.imshow(
        np.clip(d_map, vmin_log, vmax_log).T,
        origin="lower",
        aspect="auto",
        extent=[dg[0], dg[-1], da[0], da[-1]],
        cmap="viridis_r",
        norm=LogNorm(vmin=vmin_log, vmax=vmax_log),
    )
    pad_x = 0.08 * (dg[-1] - dg[0])
    pad_y = 0.10 * (da[-1] - da[0])
    ax.set_xlim(dg[0] - pad_x, dg[-1] + pad_x)
    ax.set_ylim(da[0] - pad_y, da[-1] + pad_y)
    pts_map = {st: (sweep_res["opt_map"][st]["dg"], sweep_res["opt_map"][st]["da"]) for st in STAGES}
    _scatter_stage_points(
        ax, pts_map,
        "ΔG × VAChT (← high ACh | low ACh →)",
        "Δ$a_e$ × LC (NA slope modulation)",
        f"A. {sweep_res['device_used']} {sweep_res['grid_shape'][0]}×{sweep_res['grid_shape'][1]} BOLD sweep "
        f"({_timing_label(sweep_res['t_vulkan'], sweep_res['t_cpu'])})",
    )
    fig.colorbar(im, ax=ax, label="N3 BOLD FC euccorr (log scale)")

    # Panel B: Modality goodness-of-fit (independent sweeps, multi-seed error bars)
    ax = axes[0, 1]
    x = np.arange(len(STAGES))
    w = 0.26
    specs = (("homo", "Homogeneous", "#8c8c8c"), ("map", "Empirical ACh+NA", "#2b83e8"), ("shuf", "SYMM shuffled null", "#d9822b"))
    for mi, (mod, lbl, col) in enumerate(specs):
        vals = [mod_res["modalities"][mod][st]["corr"] for st in STAGES]
        errs = [mod_res["modalities"][mod][st]["corr_sd"] for st in STAGES]
        ax.bar(x + (mi - 1) * w, vals, yerr=errs, width=w, color=col, label=lbl, alpha=0.9, capsize=2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(STAGES)
    ax.set_ylabel("BOLD FC correlation r")
    ax.set_title(f"B. Modality fit (independent sweeps, n={mod_res['n_seeds']} seeds)")
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Integration vs greedy modularity Q with non-overlapping top legend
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
    ax.set_title("C. Integration / segregation (greedy modularity)", pad=42)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(
        l1 + l2, lb1 + lb2, frameon=False, fontsize=7.6,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
    )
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
        "Lehue et al. (2025) — TVB Reproduction (WilsonCowanPlastic ExprModel + SC_opti + VAChT/LC)",
        fontsize=12.5,
        fontweight="bold",
    )
    return fig


def plot_lehue2025_paired_comparison(sweep_res: Dict[str, object], mod_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair original Lehue et al. (2025) Fig. 3 with our TVB reproduction."""
    import matplotlib.pyplot as plt

    repro_fig, (ax_t, ax_b) = plt.subplots(2, 1, figsize=(6.8, 7.2), constrained_layout=True)
    pts = [(mod_res["modalities"]["map"][st]["dg"], mod_res["modalities"]["map"][st]["da"]) for st in STAGES]
    xs, ys = zip(*pts)
    ax_t.plot(xs, ys, "k-", lw=1.6, alpha=0.7)
    grouped: Dict[Tuple[float, float], list[str]] = {}
    for st, (px, py) in zip(STAGES, pts):
        key = (round(px, 3), round(py, 3))
        grouped.setdefault(key, []).append(st)
        ax_t.scatter([px], [py], color=STAGE_COLORS[st], edgecolor="k", s=105, zorder=5)
    for (px, py), st_list in grouped.items():
        ax_t.annotate(",".join(st_list), (px, py), textcoords="offset points", xytext=(8, 4), fontsize=9.0, fontweight="bold")
    ax_t.margins(x=0.25, y=0.25)
    ax_t.axhline(0, color="#aaa", lw=0.8, ls="--")
    ax_t.axvline(0, color="#aaa", lw=0.8, ls="--")
    ax_t.set_xlabel("ΔG × VAChT (ACh modulation)")
    ax_t.set_ylabel("Δ$a_e$ × LC (NA modulation)")
    ax_t.set_title("TVB independent-map W → N1 → N2 → N3 trajectory", loc="left", fontsize=9.5)
    ax_t.grid(alpha=0.25)

    x = np.arange(len(STAGES))
    w = 0.26
    all_dists = [
        float(mod_res["modalities"][m][st]["dist"])
        for m in ("homo", "map", "shuf")
        for st in STAGES
    ]
    ymin_log = max(1.0, min(all_dists) * 0.5)
    for mi, (mod, lbl, col) in enumerate((("homo", "homo", "#8c8c8c"), ("map", "map", "#2b83e8"), ("shuf", "shuf_symm", "#d9822b"))):
        vals = np.asarray([mod_res["modalities"][mod][st]["dist"] for st in STAGES], dtype=np.float64)
        errs = np.asarray([mod_res["modalities"][mod][st]["dist_sd"] for st in STAGES], dtype=np.float64)
        # Clamp lower error bars strictly above ymin_log so log-scale bars never collapse.
        lo_err = np.minimum(np.maximum(vals - ymin_log * 1.1, 0.0), errs)
        yerr = np.vstack([lo_err, errs])
        ax_b.bar(x + (mi - 1) * w, vals, yerr=yerr, width=w, color=col, label=lbl, alpha=0.9, capsize=2.5)
    ax_b.set_yscale("log")
    ax_b.set_ylim(bottom=ymin_log)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(STAGES)
    ax_b.set_ylabel("euccorr distance to empirical FC (log)")
    ax_b.set_title(f"TVB distance across modalities (n={mod_res['n_seeds']} seeds)", loc="left", fontsize=9.5)
    ax_b.legend(frameon=False, ncol=3, fontsize=8.5)
    ax_b.grid(axis="y", which="both", alpha=0.25)

    fig = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Lehue et al. (2025), Fig. 3 (CC-BY 4.0)",
        repro_title="TVB: WilsonCowanPlastic (3T BOLD + SYMM nulls)",
        layout="horizontal",
        figsize=(13.8, 7.2),
    )
    plt.close(repro_fig)
    return fig
