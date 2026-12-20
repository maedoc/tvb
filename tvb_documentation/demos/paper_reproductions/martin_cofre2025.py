# -*- coding: utf-8 -*-
"""Helpers for reproducing Martin, Cofré & Destexhe (2025).

*Simulated 5-HT2A receptor activation accounts for the high complexity of brain
activity during psychedelic states.* bioRxiv (2025),
DOI: ``10.1101/2025.10.20.683366``.
Reference repo:
``https://github.com/Computational-NeuroPSI/simulated_serotonergic_receptors_tvb``

Uses TVB's stock ``models.ZerlautAdaptationSecondOrder`` (AdEx mean-field) on
the repository's 68-region Desikan–Killiany connectome (DK68) modulated by the
empirical PET 5-HT2A receptor density map (Beliveau et al. 2017, shipped in
the authors' repo), with ``monitors.EEG.from_region_gain`` forward projection
and Vulkan sweeps (``backend.sweep(..., device="vulkan:0")``).

Uses native separate ``g_L_e`` / ``g_L_i`` leak conductance parameters on
``ZerlautAdaptationSecondOrder`` to reproduce the authors' dual E/I 5-HT2A K+
leak blockade (3:1 ``ΔE_L,e : ΔE_L,i`` ratio from
``5HT2A_heterogeneity_study.ipynb``).
"""

from __future__ import annotations

import pathlib
import time
import urllib.request
import zipfile
from typing import Dict, Tuple

import numpy as np

from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    intra,
    pulse_stim,
)

from .data_utils import compose_paired_figure, compute_pcist_comolatti

REPO_RAW = (
    "https://raw.githubusercontent.com/Computational-NeuroPSI/"
    "simulated_serotonergic_receptors_tvb/main"
)
CACHE_DIR = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "martin_cofre2025"

# Exact baseline AdEx mean-field parameters from parameter_M_Berlin_new.py
E_NA = 50.0     # mV
E_K = -90.0     # mV
G_L_BASE = 10.0  # nS
E_L_E_BASE = -63.0  # mV
E_L_I_BASE = -65.0  # mV
P_E = np.array([
    -0.04983106, 0.00506355, -0.02347012, 0.00229515, -0.00041053,
    0.01054705, -0.03659253, 0.00743749, 0.00126506, -0.04072161,
])
P_I = np.array([
    -0.05149122, 0.00400369, -0.00835201, 0.00024142, -0.00050706,
    0.00143454, -0.01468669, 0.00450271, 0.00284722, -0.0153578,
])
SEROTONIN_NAMES = ("5HT2a", "5HT1a", "5HT1b", "5HT4", "5HT6", "5HTT")

# Authors' 3:1 E/I depolarization ratio (5HT2A_heterogeneity_study.ipynb: -63->-61.2, -65->-64.4)
DELTA_EL_E_MV = 1.8
DELTA_EL_I_MV = 0.6
DELTA_EL_CALIBRATED_MV = DELTA_EL_E_MV
PULSE_ONSET_MS = 2400.0
PULSE_AMP_KHZ = 0.002
PULSE_WIDTH_MS = 20.0
SIM_DURATION_MS = 4000.0
SIM_DT_MS = 0.25


def _ensure_file(rel_path: str, local_name: str) -> pathlib.Path:
    """Return local cached file from cloned repo or download from GitHub raw."""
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


def _read_zip_matrix(zf: zipfile.ZipFile, suffix: str) -> np.ndarray:
    name = next(n for n in zf.namelist() if n.endswith(suffix))
    with zf.open(name) as fh:
        return np.loadtxt(fh)


def _read_zip_centres(zf: zipfile.ZipFile) -> Tuple[np.ndarray, list[str]]:
    name = next(n for n in zf.namelist() if n.endswith("centres.txt"))
    labels: list[str] = []
    coords: list[list[float]] = []
    with zf.open(name) as fh:
        for line in fh.read().decode("utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 4:
                labels.append(parts[0])
                coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(coords, dtype=np.float64), labels


def _build_eeg_projection(centres_mm: np.ndarray, n_sensors: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a spherical-cap EEG montage & radial-dipole leadfield proxy."""
    rings = np.linspace(0.25, 0.85, 4)
    sensor_pos = []
    n_ring = n_sensors // 4
    for k, elev in enumerate(rings):
        r_xy = np.sin(elev * np.pi / 2.0)
        z = np.cos(elev * np.pi / 2.0)
        ang = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False) + k * np.pi / n_ring
        for a in ang:
            sensor_pos.append([r_xy * np.cos(a), r_xy * np.sin(a), z])
    sensors_xyz = np.asarray(sensor_pos, dtype=np.float64) * 1.15
    c_norm = centres_mm - centres_mm.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(c_norm, axis=1))
    c_unit = c_norm / max(scale, 1e-6)
    diff = sensors_xyz[:, None, :] - c_unit[None, :, :]
    dist2 = np.sum(diff ** 2, axis=2) + 0.12
    radial = np.sum(diff * c_unit[None, :, :], axis=2)
    lf = radial / (dist2 ** 1.5)
    lf -= lf.mean(axis=0, keepdims=True)
    lf /= np.linalg.norm(lf, axis=1, keepdims=True).clip(min=1e-6)
    return lf, sensors_xyz


def load_martin2025_dataset() -> Dict[str, object]:
    """Load DK68 connectome, 5-HT PET maps, and EEG leadfield proxy."""
    zip_path = _ensure_file(
        "data/connectivity/DK68/connectivity_68_QL20120814.zip",
        "connectivity_68_QL20120814.zip",
    )
    with zipfile.ZipFile(zip_path) as zf:
        weights = _read_zip_matrix(zf, "weights.txt")
        lengths = _read_zip_matrix(zf, "tract_lengths.txt")
        centres, labels = _read_zip_centres(zf)

    w_norm = weights / np.max(weights)
    np.fill_diagonal(w_norm, 0.0)

    receptors: Dict[str, np.ndarray] = {}
    for name in SEROTONIN_NAMES:
        p = _ensure_file(
            f"data/receptors/DK68/{name}_reordered.txt",
            f"{name}_reordered.txt",
        )
        raw = np.loadtxt(p).reshape(-1)
        receptors[name] = (raw - raw.min()) / max(raw.max() - raw.min(), 1e-8)

    lf, sensors_xyz = _build_eeg_projection(centres, n_sensors=32)
    return {
        "weights": w_norm,
        "lengths": lengths,
        "centres": centres,
        "labels": labels,
        "receptors": receptors,
        "leadfield": lf,
        "sensors_xyz": sensors_xyz,
        "source": "Computational-NeuroPSI/simulated_serotonergic_receptors_tvb (DK68 + Beliveau 2017 PET)",
    }


def leak_conversion(e_l: float, g_l: float = G_L_BASE) -> Tuple[float, float]:
    """Compute ``(g_K, g_Na)`` from leak reversal potential and conductance."""
    g_k = g_l * (e_l - E_NA) / (E_K - E_NA)
    return g_k, g_l - g_k


def apply_5ht2a_modulation(
    receptor_map: np.ndarray,
    delta_el_mv: float,
    e_l_base: float = E_L_E_BASE,
    g_l_base: float = G_L_BASE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map regional 5-HT2A density to reduced K+ leak conductance ``(g_L, E_L)``."""
    g_k0, g_na0 = leak_conversion(e_l_base, g_l_base)
    e_l_max = e_l_base + delta_el_mv
    g_k_min = g_na0 * (E_NA - e_l_max) / max(e_l_max - E_K, 1e-6)
    g_k = np.interp(receptor_map, [0.0, 1.0], [g_k0, g_k_min])
    g_l = g_k + g_na0
    e_l = (g_k * E_K + g_na0 * E_NA) / g_l
    return g_l, e_l


def apply_5ht2a_dual_modulation(
    receptor_map: np.ndarray,
    delta_el_e_mv: float,
    delta_el_i_mv: float | None = None,
    e_l_e_base: float = E_L_E_BASE,
    e_l_i_base: float = E_L_I_BASE,
    g_l_base: float = G_L_BASE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map regional 5-HT2A density to separate E/I ``(g_L_e, E_L_e, g_L_i, E_L_i)``."""
    if delta_el_i_mv is None:
        delta_el_i_mv = delta_el_e_mv / 3.0
    g_l_e, e_l_e = apply_5ht2a_modulation(receptor_map, delta_el_e_mv, e_l_e_base, g_l_base)
    g_l_i, e_l_i = apply_5ht2a_modulation(receptor_map, delta_el_i_mv, e_l_i_base, g_l_base)
    return g_l_e, e_l_e, g_l_i, e_l_i


def make_zerlaut_model(
    n_nodes: int,
    b_e: float = 5.0,
    e_l_e: np.ndarray | float = E_L_E_BASE,
    g_l_e: np.ndarray | float = G_L_BASE,
    e_l_i: np.ndarray | float = E_L_I_BASE,
    g_l_i: np.ndarray | float = G_L_BASE,
    weight_noise: float = 1e-4,
) -> models.ZerlautAdaptationSecondOrder:
    """Build stock ``ZerlautAdaptationSecondOrder`` with separate ``g_L_e`` / ``g_L_i``."""
    el_e_arr = np.broadcast_to(np.asarray(e_l_e, dtype=np.float64), (n_nodes,)).copy()
    gl_e_arr = np.broadcast_to(np.asarray(g_l_e, dtype=np.float64), (n_nodes,)).copy()
    el_i_arr = np.broadcast_to(np.asarray(e_l_i, dtype=np.float64), (n_nodes,)).copy()
    gl_i_arr = np.broadcast_to(np.asarray(g_l_i, dtype=np.float64), (n_nodes,)).copy()
    return models.ZerlautAdaptationSecondOrder(
        g_L=np.full(n_nodes, G_L_BASE),
        g_L_e=gl_e_arr,
        g_L_i=gl_i_arr,
        E_L_e=el_e_arr,
        E_L_i=el_i_arr,
        C_m=np.array([200.0]),
        b_e=np.array([float(b_e)]),
        a_e=np.array([0.0]),
        b_i=np.array([0.0]),
        a_i=np.array([0.0]),
        tau_w_e=np.array([500.0]),
        tau_w_i=np.array([1.0]),
        E_e=np.array([0.0]),
        E_i=np.array([-80.0]),
        Q_e=np.array([1.5]),
        Q_i=np.array([5.0]),
        tau_e=np.array([5.0]),
        tau_i=np.array([5.0]),
        N_tot=np.array([10000], dtype=np.int64),
        p_connect_e=np.array([0.05]),
        p_connect_i=np.array([0.05]),
        g=np.array([0.2]),
        T=np.array([20.0]),
        P_e=P_E,
        P_i=P_I,
        K_ext_e=np.array([400], dtype=np.int64),
        K_ext_i=np.array([0], dtype=np.int64),
        external_input_ex_ex=np.array([0.315e-3]),
        external_input_ex_in=np.array([0.0]),
        external_input_in_ex=np.array([0.315e-3]),
        external_input_in_in=np.array([0.0]),
        tau_OU=np.array([5.0]),
        weight_noise=np.array([float(weight_noise)]),
        variables_of_interest=("E",),
    )


def _make_eeg_monitor(lf: np.ndarray, period: float = 5.0) -> monitors.EEG:
    """Build stock ``monitors.EEG`` using the explicit ``from_region_gain`` API."""
    return monitors.EEG.from_region_gain(
        np.asarray(lf, dtype=np.float64),
        period=period,
        reference="average",
        obsnoise=None,
        variables_of_interest=np.array([0]),
    )


def _build_network(
    dataset: Dict[str, object],
    b_e: float = 5.0,
    e_l_e: np.ndarray | float = E_L_E_BASE,
    g_l_e: np.ndarray | float = G_L_BASE,
    e_l_i: np.ndarray | float = E_L_I_BASE,
    g_l_i: np.ndarray | float = G_L_BASE,
    dt: float = 0.5,
    coupling_a: float = 0.05,
    pulse_node: int | None = None,
    pulse_onset_ms: float = PULSE_ONSET_MS,
    pulse_amp_khz: float = PULSE_AMP_KHZ,
) -> NetworkSet:
    w = dataset["weights"]
    lengths = dataset["lengths"]
    n_nodes = w.shape[0]
    model = make_zerlaut_model(
        n_nodes, b_e=b_e, e_l_e=e_l_e, g_l_e=g_l_e, e_l_i=e_l_i, g_l_i=g_l_i
    )
    scheme = integrators.HeunStochastic(
        dt=dt,
        noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])),
    )
    sn = Subnetwork(name="ctx", nnodes=n_nodes, model=model, scheme=scheme)
    sn.projections = [
        intra(sn, "E", "E", weights=w, lengths=lengths, cv=4.0, coupling=MosaicLinear(a=coupling_a))
    ]
    if pulse_node is not None:
        sn.add_stimulus(
            pulse_stim(
                sn,
                amp=pulse_amp_khz,
                onset=pulse_onset_ms,
                period=10000.0,
                pulse_width=PULSE_WIDTH_MS,
                target_node=int(pulse_node),
                cvar="E",
            )
        )
    return NetworkSet(subnets=[sn]).configure()


def _initial_state(n_nodes: int) -> list[np.ndarray]:
    y = np.zeros((8, n_nodes, 1), dtype=np.float64)
    y[0, :, 0] = 0.004
    y[1, :, 0] = 0.008
    y[5, :, 0] = 40.0
    return [y]


def lz76_complexity(binary: np.ndarray) -> float:
    """Normalized Lempel–Ziv (LZ76) complexity of a 1-D binary sequence."""
    s = np.asarray(binary, dtype=np.uint8).tobytes()
    n = len(s)
    if n < 2:
        return 0.0
    substrings: set[bytes] = set()
    c = 0
    pos = 0
    while pos < n:
        length = 1
        while pos + length <= n and s[pos:pos + length] in substrings:
            length += 1
        substrings.add(s[pos:pos + length])
        c += 1
        pos += length
    return float(c * np.log2(n) / n)


def compute_lzc_multichannel(sig: np.ndarray) -> Tuple[float, float]:
    """Compute concatenated multichannel LZc and mean single-channel LZc."""
    centered = sig - sig.mean(axis=0, keepdims=True)
    med = np.median(centered, axis=0, keepdims=True)
    bits = (centered > med).astype(np.uint8)
    single = float(np.mean([lz76_complexity(bits[:, ch]) for ch in range(bits.shape[1])]))
    concat = lz76_complexity(bits.reshape(-1))
    return concat, single


def compute_spectral_entropy(sig: np.ndarray) -> float:
    """Normalized Shannon entropy of the channel-averaged power spectrum."""
    x = sig - sig.mean(axis=0, keepdims=True)
    psd = np.abs(np.fft.rfft(x, axis=0)) ** 2
    psd = psd[1:].mean(axis=1)
    p = psd / max(psd.sum(), 1e-18)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(max(len(psd), 2)))


def _edges_from_centers(vals: np.ndarray) -> np.ndarray:
    """Compute monotonic bin edges for ``pcolormesh`` from 1-D axis centers."""
    v = np.asarray(vals, dtype=np.float64)
    mids = 0.5 * (v[:-1] + v[1:])
    first = v[0] - 0.5 * (v[1] - v[0])
    last = v[-1] + 0.5 * (v[-1] - v[-2])
    return np.concatenate(([first], mids, [last]))


def run_vulkan_state_sweep(dataset: Dict[str, object]) -> Dict[str, object]:
    """Run coupled 2D sweep over ``b_e`` and dual E/I 5-HT2A K+ leak ``(E_L_e, g_L_e, E_L_i, g_L_i)``."""
    b_vals = np.array([5.0, 20.0, 40.0, 60.0], dtype=np.float64)
    r_grid = np.linspace(0.0, 1.0, 12, dtype=np.float64)
    gl_e_vals, el_e_vals, gl_i_vals, el_i_vals = apply_5ht2a_dual_modulation(
        r_grid, delta_el_e_mv=3.0, delta_el_i_mv=1.0
    )
    paired_4d = np.column_stack([el_e_vals, gl_e_vals, el_i_vals, gl_i_vals])

    net = _build_network(dataset, b_e=5.0, dt=0.5)
    tavg = monitors.TemporalAverage(period=5.0)
    # Warm up shader cache
    sweep(net, 200, params={"ctx.b_e": b_vals[:2]}, grid=False, monitors=[tavg], device="vulkan:0")

    n_steps = 4000  # 2000 ms at dt=0.5 ms
    pgrid = {"ctx.b_e": b_vals, ("ctx.E_L_e", "ctx.g_L_e", "ctx.E_L_i", "ctx.g_L_i"): paired_4d}
    t0 = time.perf_counter()
    res_v = sweep(
        net,
        n_steps,
        params=pgrid,
        grid=True,
        monitors=[monitors.TemporalAverage(period=5.0)],
        device="vulkan:0",
    )
    t_vul = time.perf_counter() - t0

    t0 = time.perf_counter()
    sweep(
        net,
        n_steps,
        params=pgrid,
        grid=True,
        monitors=[monitors.TemporalAverage(period=5.0)],
        device="cpu-openmp",
    )
    t_cpu = time.perf_counter() - t0

    sq = np.asarray(res_v.squeezed())
    n_b, n_el = len(b_vals), len(el_e_vals)
    grid_ts = (
        np.asarray(res_v.grid_view(sq[:, :, 0, :]))
        if res_v.grid_shape is not None
        else sq[:, :, 0, :].reshape(n_b, n_el, sq.shape[1], sq.shape[3])
    )
    lzc_grid = np.zeros((n_b, n_el))
    fr_grid = np.zeros((n_b, n_el))
    burn = grid_ts.shape[2] // 3
    for i in range(n_b):
        for j in range(n_el):
            sig = grid_ts[i, j, burn:, :]
            if not np.isfinite(sig).all():
                continue
            fr_grid[i, j] = float(np.mean(sig) * 1000.0)
            centered = sig - sig.mean(axis=0, keepdims=True)
            bits = (centered > np.median(centered, axis=0, keepdims=True)).astype(np.uint8)
            lzc_grid[i, j] = float(np.mean([lz76_complexity(bits[:, ch]) for ch in range(0, bits.shape[1], 4)]))

    return {
        "b_vals": b_vals,
        "el_vals": el_e_vals,
        "gl_vals": gl_e_vals,
        "el_i_vals": el_i_vals,
        "gl_i_vals": gl_i_vals,
        "lzc_grid": lzc_grid,
        "fr_grid": fr_grid,
        "t_vulkan": t_vul,
        "t_cpu": t_cpu,
        "n_steps": n_steps,
        "duration_ms": n_steps * 0.5,
        "device_used": str(getattr(res_v, "device_used", "vulkan:0")),
        "grid_shape": res_v.grid_shape,
        "n_runs": n_b * n_el,
        "had_non_finite": bool(np.any(getattr(res_v, "had_non_finite", False))),
    }


def _simulate_condition(
    dataset: Dict[str, object],
    b_e: float,
    g_l_e: np.ndarray | float,
    e_l_e: np.ndarray | float,
    g_l_i: np.ndarray | float = G_L_BASE,
    e_l_i: np.ndarray | float = E_L_I_BASE,
    duration_ms: float = SIM_DURATION_MS,
    seed: int = 42,
    pulse_node: int | None = 14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate one condition with seeded C++ noise and ``EEG.from_region_gain``."""
    n_nodes = dataset["weights"].shape[0]
    net = _build_network(
        dataset,
        b_e=b_e,
        e_l_e=e_l_e,
        g_l_e=g_l_e,
        e_l_i=e_l_i,
        g_l_i=g_l_i,
        dt=SIM_DT_MS,
        pulse_node=pulse_node,
    )
    eeg_mon = _make_eeg_monitor(dataset["leadfield"], period=5.0)
    tavg_mon = monitors.TemporalAverage(period=5.0)
    sim = Simulator(
        nets=net,
        monitors=[tavg_mon, eeg_mon],
        simulation_length=duration_ms,
        backend="cpp",
    )
    sim.configure()
    res = sim.run(initial_conditions=_initial_state(n_nodes), noise_seed=int(seed))
    t_arr, r_arr = res[0]
    _, eeg_arr = res[1]
    return np.asarray(t_arr), np.asarray(r_arr)[:, 0, :, 0] * 1000.0, np.asarray(eeg_arr)[:, 0, :, 0]


def _run_condition_seeds(
    dataset: Dict[str, object],
    b_e: float,
    g_l_e: np.ndarray | float,
    e_l_e: np.ndarray | float,
    g_l_i: np.ndarray | float,
    e_l_i: np.ndarray | float,
    seeds: Tuple[int, ...],
) -> Dict[str, object]:
    """Run multiple ``noise_seed`` replicates and aggregate spontaneous + evoked metrics."""
    lzc_list, ent_list, pci_list, fr_list = [], [], [], []
    sample_t, sample_r, sample_eeg = None, None, None
    for sd in seeds:
        t_arr, r_hz, eeg = _simulate_condition(
            dataset, b_e, g_l_e, e_l_e, g_l_i, e_l_i, SIM_DURATION_MS, sd, pulse_node=14
        )
        spont = (t_arr >= 1000.0) & (t_arr < PULSE_ONSET_MS)
        base_mask = (t_arr >= 1400.0) & (t_arr < PULSE_ONSET_MS)
        resp_mask = (t_arr >= PULSE_ONSET_MS) & (t_arr <= 3200.0)
        _, lzc_s = compute_lzc_multichannel(eeg[spont])
        lzc_list.append(lzc_s)
        ent_list.append(compute_spectral_entropy(eeg[spont]))
        fr_list.append(float(np.mean(r_hz[spont])))
        pci_list.append(
            compute_pcist_comolatti(
                eeg,
                base_mask,
                resp_mask,
                max_var=0.99,
                min_snr=1.1,
                k=1.2,
                n_steps=40,
            )
        )
        if sample_t is None:
            sample_t, sample_r, sample_eeg = t_arr, r_hz, eeg
    return {
        "lzc": float(np.mean(lzc_list)),
        "lzc_sd": float(np.std(lzc_list)),
        "entropy": float(np.mean(ent_list)),
        "ent_sd": float(np.std(ent_list)),
        "pcist": float(np.mean(pci_list)),
        "pcist_sd": float(np.std(pci_list)),
        "mean_fr": float(np.mean(fr_list)),
        "fr_sd": float(np.std(fr_list)),
        "t": sample_t,
        "rates_hz": sample_r,
        "eeg_evoked": sample_eeg,
    }


def run_state_and_receptor_comparison(dataset: Dict[str, object]) -> Dict[str, object]:
    """Compare Slow-wave, Wake, 5-HT2A, Shuffled, and Homogeneous EEG complexity (dual E/I g_L)."""
    rng = np.random.default_rng(7)
    r_2a = dataset["receptors"]["5HT2a"]
    r_shuf = rng.permutation(r_2a)
    r_homo = np.full_like(r_2a, float(r_2a.mean()))
    delta_el_e = DELTA_EL_E_MV
    delta_el_i = DELTA_EL_I_MV

    m_2a = apply_5ht2a_dual_modulation(r_2a, delta_el_e, delta_el_i)
    m_sh = apply_5ht2a_dual_modulation(r_shuf, delta_el_e, delta_el_i)
    m_ho = apply_5ht2a_dual_modulation(r_homo, delta_el_e, delta_el_i)
    base_ei = (G_L_BASE, E_L_E_BASE, G_L_BASE, E_L_I_BASE)

    specs = [
        ("Slow-wave", 60.0, *base_ei),
        ("Wake", 5.0, *base_ei),
        ("5-HT2A", 5.0, *m_2a),
        ("Shuffled", 5.0, *m_sh),
        ("Homogeneous", 5.0, *m_ho),
    ]
    seeds = (11, 22, 33, 44, 55)
    out = {
        name: _run_condition_seeds(dataset, b_e, gle, ele, gli, eli, seeds)
        for name, b_e, gle, ele, gli, eli in specs
    }
    return {
        "conditions": out,
        "r_2a": r_2a,
        "delta_el": delta_el_e,
        "delta_el_i": delta_el_i,
        "n_seeds": len(seeds),
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_cpu / max(t_vul, 1e-6):.2f}× GPU)"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_vul / max(t_cpu, 1e-6):.2f}× slower)"


def plot_martin2025_main(sweep_res: Dict[str, object], comp_res: Dict[str, object]):
    """Render 4-panel summary matching Martin, Cofré & Destexhe (2025)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), constrained_layout=True)
    conds = comp_res["conditions"]
    colors = {
        "Slow-wave": "#4c72b0",
        "Wake": "#333333",
        "5-HT2A": "#d62728",
        "Shuffled": "#ff7f0e",
        "Homogeneous": "#7f7f7f",
    }

    # Panel A: Spontaneous population firing rate traces (pre-stimulus window)
    ax = axes[0, 0]
    for name in ("Slow-wave", "Wake", "5-HT2A"):
        t_s = conds[name]["t"] / 1000.0
        mask = (t_s >= 1.0) & (t_s <= 2.3)
        ax.plot(
            t_s[mask],
            conds[name]["rates_hz"][mask].mean(axis=1),
            color=colors[name],
            lw=1.8,
            label=f"{name} ({conds[name]['mean_fr']:.2f} Hz)",
        )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean firing rate (Hz)")
    ax.set_ylim(0.0, 8.5)
    ax.set_title("A. DK68 Zerlaut2 population dynamics (spontaneous window)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=3)
    ax.grid(alpha=0.25)

    # Panel B: Coupled 2D sweep (true spacing via pcolormesh)
    ax = axes[0, 1]
    el_edges = _edges_from_centers(sweep_res["el_vals"])
    b_edges = _edges_from_centers(sweep_res["b_vals"])
    mesh = ax.pcolormesh(el_edges, b_edges, sweep_res["lzc_grid"], cmap="viridis", shading="flat")
    ax.set_yticks(sweep_res["b_vals"])
    ax.set_yticklabels([f"{b:.0f}" for b in sweep_res["b_vals"]])
    ax.set_xlabel("Coupled leak reversal $E_{L,e}$ (mV)  [$g_{L,e}, E_{L,i}, g_{L,i}$ co-varied]")
    ax.set_ylabel("Adaptation $b_e$ (pA)")
    ax.set_title(
        f"B. Spontaneous LZc — {sweep_res['device_used']} "
        f"({_timing_label(sweep_res['t_vulkan'], sweep_res['t_cpu'])})"
    )
    fig.colorbar(mesh, ax=ax, label="Single-channel LZc")

    # Panel C: Spontaneous EEG LZc across conditions
    ax = axes[1, 0]
    names = list(conds.keys())
    x = np.arange(len(names))
    lzc_m = [conds[k]["lzc"] for k in names]
    lzc_s = [conds[k]["lzc_sd"] for k in names]
    bars = ax.bar(x, lzc_m, yerr=lzc_s, color=[colors[k] for k in names], capsize=3, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18)
    ax.set_ylabel("EEG LZc (median-binarized)")
    ax.set_title(f"C. Spontaneous EEG complexity (n={comp_res['n_seeds']} seeds)")
    ax.grid(axis="y", alpha=0.25)
    for bar, val, sd in zip(bars, lzc_m, lzc_s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel D: Evoked Comolatti PCIst across conditions
    ax = axes[1, 1]
    pci_m = [conds[k]["pcist"] for k in names]
    pci_s = [conds[k]["pcist_sd"] for k in names]
    bars = ax.bar(x, pci_m, yerr=pci_s, color=[colors[k] for k in names], capsize=3, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18)
    ax.set_ylabel("Evoked PCIst (Comolatti et al. 2019)")
    ax.set_title(f"D. Perturbational complexity (pulse={PULSE_AMP_KHZ:.3f} kHz)")
    ax.grid(axis="y", alpha=0.25)
    for bar, val, sd in zip(bars, pci_m, pci_s):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.25, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle(
        "Martin, Cofré & Destexhe (2025) — TVB Reproduction (Zerlaut2 + DK68 + 5-HT2A)",
        fontsize=12.5,
        fontweight="bold",
    )
    return fig


def plot_martin2025_paired_comparison(comp_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair author-repo reference plot with our TVB reproduction via ``compose_paired_figure``."""
    import matplotlib.pyplot as plt

    conds = comp_res["conditions"]
    repro_fig, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    for name, col in (("Wake", "#333333"), ("5-HT2A", "#2b83e8")):
        t_s = conds[name]["t"] / 1000.0
        mask = (t_s >= 1.2) & (t_s <= 2.2)
        r = conds[name]["rates_hz"][mask]
        ax.plot(t_s[mask], r[:, ::6], color=col, alpha=0.14, lw=0.7)
        ax.plot(t_s[mask], r.mean(axis=1), color=col, lw=2.2, label=f"{name} mean ({conds[name]['mean_fr']:.2f} Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_ylim(2.0, 8.0)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    fig = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title=(
            "Reference — Authors' repo (5HT2a_asynch_single_parameter.ipynb; "
            "note author x-label says 'Time (ms)' for 4.0–5.0 s)"
        ),
        repro_title=(
            f"TVB Reproduction — DK68 Zerlaut2 "
            f"(Wake vs. 5-HT2A dual E/I K+ leak blockade, ΔE_L,e={comp_res['delta_el']:.1f} / ΔE_L,i={comp_res['delta_el_i']:.1f} mV)"
        ),
        layout="vertical",
        figsize=(11.2, 8.8),
    )
    plt.close(repro_fig)
    return fig
