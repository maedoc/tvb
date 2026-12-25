# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Ranjan & Gandhi (2024) epilepsy transient explosive synchronization demo.

Citation: Ranjan, A., & Gandhi, S. R. (2024). Propagation of transient explosive
synchronization in a mesoscale mouse brain network model of epilepsy.
Network Neuroscience, 8(3):883-901.
DOI: 10.1162/netn_a_00379 (CC-BY 4.0).
Repo: https://github.com/csndl-iitd/tES_mesoscale_connectivity_model (Unlicense).
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import phase_synchrony
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Kuramoto, Linear

from . import data_utils

RANJAN_ZIP_URL = (
    "https://github.com/csndl-iitd/tES_mesoscale_connectivity_model/"
    "archive/refs/heads/main.zip"
)
MBN_BASE = "tES_mesoscale_connectivity_model-main/tES/Mouse brain network/MouseBrainLib"

# Exact anatomical ordering per hemisphere from MouseBrainLib/DataUtils.py (213 regions/hemi)
ANATOMICAL_AREAS: Tuple[Tuple[str, int], ...] = (
    ("ISOCORTEX", 38),
    ("OLF", 11),
    ("HPF", 11),
    ("CTXsp", 7),
    ("STR", 12),
    ("PAL", 8),
    ("TH", 35),
    ("HY", 20),
    ("MB", 21),
    ("P", 13),
    ("MY", 25),
    ("CB", 12),
)


def _read_labeled_csv(zf: zipfile.ZipFile, member: str) -> Tuple[List[str], np.ndarray]:
    lines = zf.read(member).decode("utf-8").strip().splitlines()
    labels = [s.strip() for s in lines[0].split(",")]
    mat = np.loadtxt(io.StringIO("\n".join(lines[1:])), delimiter=",", dtype=np.float64)
    return labels, mat


def _build_area_indices() -> Tuple[List[str], List[np.ndarray]]:
    """Build node indices (both hemispheres pooled) for each of the 12 anatomical areas."""
    names: List[str] = []
    groups: List[np.ndarray] = []
    cursor = 0
    for area, count in ANATOMICAL_AREAS:
        lh = np.arange(cursor, cursor + count)
        rh = lh + 213
        names.append(area)
        groups.append(np.concatenate([lh, rh]))
        cursor += count
    return names, groups


def _prepare_normalized_matrices(wb_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Scale weights to [0, 1], form row-normalized incoming matrix w_norm, deg_w, and r(deg_w, k_bin)."""
    wb = np.asarray(wb_raw, dtype=np.float64).copy()
    np.fill_diagonal(wb, 0.0)
    span = float(wb.max() - wb.min())
    if span > 0.0:
        wb = (wb - wb.min()) / span
    w_in = wb.T.copy()
    deg_w = w_in.sum(axis=1)
    # Compare weighted incoming degree vs binary undirected degree (used in paper's tES_Adaptive.py).
    a_bin = ((wb + wb.T) > 0.0).astype(np.float64)
    np.fill_diagonal(a_bin, 0.0)
    k_bin = a_bin.sum(axis=1)
    r_deg_kbin = float(np.corrcoef(deg_w, k_bin)[0, 1]) if np.std(deg_w) > 0 and np.std(k_bin) > 0 else 0.0
    w_norm = np.divide(w_in, deg_w[:, None], out=np.zeros_like(w_in), where=deg_w[:, None] > 0)
    return wb, w_norm, deg_w, r_deg_kbin


def _synthetic_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    n_hemi = 213
    n = 2 * n_hemi
    # Block-structured synthetic directed connectome mimicking mouse communities
    wb_raw = np.zeros((n, n), dtype=np.float64)
    cursor = 0
    for _, count in ANATOMICAL_AREAS:
        block = rng.exponential(scale=1.5, size=(count, count)) * (rng.random((count, count)) < 0.35)
        wb_raw[cursor : cursor + count, cursor : cursor + count] = block
        wb_raw[cursor + n_hemi : cursor + n_hemi + count, cursor + n_hemi : cursor + n_hemi + count] = block
        cursor += count
    sparse_lr = rng.exponential(scale=0.6, size=(n, n)) * (rng.random((n, n)) < 0.05)
    wb_raw += sparse_lr
    wb, w_norm, deg_w, r_deg_kbin = _prepare_normalized_matrices(wb_raw)
    area_names, area_groups = _build_area_indices()
    return {
        "weights": wb,
        "w_norm": w_norm,
        "deg_w": deg_w,
        "r_deg_kbin": r_deg_kbin,
        "labels": [f"R{i}" for i in range(n)],
        "area_names": area_names,
        "area_groups": area_groups,
        "is_synthetic": True,
    }


def load_ranjan2024_data(synthetic: bool = False) -> Dict[str, object]:
    """Load the 426-node Allen Mouse Brain Atlas mesoscale connectome from GitHub ZIP."""
    if synthetic:
        warnings.warn("Using synthetic fallback 426-node connectome for ranjan2024.")
        return _synthetic_fallback()
    try:
        zip_path = data_utils.cache_dir("ranjan2024") / "tES_mesoscale_connectivity_model.zip"
        data_utils.ensure_file(RANJAN_ZIP_URL, zip_path, timeout=180)
        with zipfile.ZipFile(zip_path) as zf:
            lab_i, ipsi = _read_labeled_csv(zf, f"{MBN_BASE}/ipsilateral_original_conn_filtered.csv")
            lab_c, contra = _read_labeled_csv(zf, f"{MBN_BASE}/contralateral_original_conn_filtered.csv")
        wb_raw = np.block([[ipsi, contra], [contra, ipsi]])
        wb, w_norm, deg_w, r_deg_kbin = _prepare_normalized_matrices(wb_raw)
        area_names, area_groups = _build_area_indices()
        return {
            "weights": wb,
            "w_norm": w_norm,
            "deg_w": deg_w,
            "r_deg_kbin": r_deg_kbin,
            "labels": [f"L-{s}" for s in lab_i] + [f"R-{s}" for s in lab_c],
            "area_names": area_names,
            "area_groups": area_groups,
            "is_synthetic": False,
            "zip_path": str(zip_path),
        }
    except Exception as exc:
        warnings.warn(
            f"Could not download Ranjan & Gandhi (2024) archive ({exc}); "
            "using synthetic 426-node fallback."
        )
        return _synthetic_fallback()


def build_tes_expr_model_class() -> type:
    """Define the adaptive Kuramoto + slow resource-bath ExprModel (tES)."""
    return ExprModel.from_equations(
        name="AdaptiveKuramotoTES",
        state_vars=["theta", "lam", "ct", "st"],
        params={
            "omega": 0.0,
            "lam_0": 15.0,
            "alpha": 0.06,
            "beta": 0.8,
            "deg_w": 1.0,
            "k_tr": 20.0,
        },
        intermediates=[
            ("r_loc", "sqrt(c_cos*c_cos + c_sin*c_sin + 1e-12)"),
            ("k_sin", "deg_w * (cos(theta)*c_sin - sin(theta)*c_cos)"),
            # Clamp excitability bath >= 0 so strong depletion cannot trigger repulsive coupling.
            ("lam_eff", "max(lam, 0.0)"),
        ],
        equations={
            "theta": "omega + lam_eff * r_loc * k_sin",
            "lam": "alpha * (lam_0 - lam) - beta * r_loc * (lam_eff / (lam_eff + 0.05))",
            "ct": "k_tr * (cos(theta) - ct)",
            "st": "k_tr * (sin(theta) - st)",
        },
        cvar=[2, 3],
        coupling_terms=["c_cos", "c_sin"],
        voi=["theta", "lam"],
    )


def make_initial_conditions(n_nodes: int, seed: int = 42, lam_init: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (omega, initial_state) with uniform natural frequencies in [-1, 1]."""
    rng = np.random.default_rng(seed)
    omega = rng.uniform(-1.0, 1.0, size=n_nodes)
    th0 = rng.uniform(-np.pi, np.pi, size=n_nodes)
    ic = np.zeros((4, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = th0
    ic[1, :, 0] = lam_init
    ic[2, :, 0] = np.cos(th0)
    ic[3, :, 0] = np.sin(th0)
    return omega, ic


def make_tes_network(
    tes_cls: type,
    w_norm: np.ndarray,
    deg_w: np.ndarray,
    omega: np.ndarray,
    *,
    lam_0: float = 15.0,
    alpha: float = 0.04,
    beta: float = 0.8,
    dt: float = 0.01,
    monitor_period: float = 0.5,
) -> NetworkSet:
    """Assemble the 426-node AdaptiveKuramotoTES NetworkSet in TVB mosaic."""
    n = w_norm.shape[0]
    model = tes_cls(
        omega=np.asarray(omega, dtype=np.float64),
        lam_0=np.full(n, float(lam_0), dtype=np.float64),
        alpha=np.full(n, float(alpha), dtype=np.float64),
        beta=np.full(n, float(beta), dtype=np.float64),
        deg_w=np.asarray(deg_w, dtype=np.float64),
        k_tr=np.full(n, 20.0, dtype=np.float64),
    )
    subnet = Subnetwork(
        name="mbn",
        model=model,
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=monitor_period)],
    )
    subnet.projections = [
        intra(subnet, "ct", "ct", weights=w_norm, lengths=np.zeros((n, n)), cv=1e6, coupling=Linear(a=np.array([1.0]))),
        intra(subnet, "st", "st", weights=w_norm, lengths=np.zeros((n, n)), cv=1e6, coupling=Linear(a=np.array([1.0]))),
    ]
    return NetworkSet(subnets=[subnet]).configure()


def run_tes_simulation(
    tes_cls: type,
    w_norm: np.ndarray,
    deg_w: np.ndarray,
    omega: np.ndarray,
    ic: np.ndarray,
    area_groups: List[np.ndarray],
    *,
    lam_0: float = 24.0,
    alpha: float = 0.05,
    beta: float = 1.5,
    sim_len: float = 350.0,
    dt: float = 0.01,
    monitor_period: float = 0.5,
) -> Dict[str, object]:
    """Run one 426-node tES simulation in C++ mosaic and extract R(t), lam(t), communities."""
    nets = make_tes_network(
        tes_cls, w_norm, deg_w, omega, lam_0=lam_0, alpha=alpha, beta=beta, dt=dt, monitor_period=monitor_period
    )
    sim = Simulator(nets=nets, simulation_length=sim_len, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t, y = sim.local_results["mbn"][0]
    theta = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    lam = np.asarray(y[:, 1, :, 0], dtype=np.float64)
    r_glob, r_mean, r_std = phase_synchrony.compute_kuramoto_order(theta, is_phase=True, axis=0)
    # Per-community Kuramoto order parameter over time
    comm_r = np.zeros((len(area_groups), len(t)), dtype=np.float64)
    for gi, idxs in enumerate(area_groups):
        rg, _, _ = phase_synchrony.compute_kuramoto_order(theta[:, idxs], is_phase=True, axis=0)
        comm_r[gi] = rg
    return {
        "t": np.asarray(t, dtype=np.float64),
        "theta": theta,
        "lam": lam,
        "r_glob": np.asarray(r_glob, dtype=np.float64),
        "r_mean": float(r_mean),
        "r_std": float(r_std),
        "lam_mean": lam.mean(axis=1),
        "comm_r": comm_r,
        "backend": str(sim.backend),
    }


def run_kuramoto_baseline(
    wb: np.ndarray,
    omega: np.ndarray,
    ic_theta: np.ndarray,
    *,
    coupling_a: float = 1.0,
    sim_len: float = 200.0,
    dt: float = 0.02,
    monitor_period: float = 0.5,
) -> Dict[str, object]:
    """Run stock TVB Kuramoto (non-adaptive) baseline on the 426-node mouse connectome."""
    n = wb.shape[0]
    model = models.Kuramoto(omega=np.asarray(omega, dtype=np.float64))
    subnet = Subnetwork(
        name="mbn",
        model=model,
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=monitor_period)],
    )
    subnet.projections = [
        intra(
            subnet,
            "theta",
            "theta",
            weights=wb.T,
            lengths=np.zeros((n, n)),
            cv=1e6,
            coupling=Kuramoto(a=np.array([coupling_a])),
        )
    ]
    nets = NetworkSet(subnets=[subnet]).configure()
    sim = Simulator(nets=nets, simulation_length=sim_len, backend="cpp").configure()
    ic_k = np.asarray(ic_theta, dtype=np.float32).reshape(1, n, 1)
    sim.run(initial_conditions=[ic_k])
    t, y = sim.local_results["mbn"][0]
    th = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    r_glob, r_mean, _ = phase_synchrony.compute_kuramoto_order(th, is_phase=True, axis=0)
    return {"t": np.asarray(t, dtype=np.float64), "r_glob": r_glob, "r_mean": float(r_mean)}


def run_bifurcation_sweep(
    tes_cls: type,
    w_norm: np.ndarray,
    deg_w: np.ndarray,
    omega: np.ndarray,
    ic: np.ndarray,
    lam0_vals: np.ndarray,
    beta_vals: np.ndarray,
    *,
    alpha: float = 0.10,
    sim_len: float = 250.0,
    dt: float = 0.01,
    monitor_period: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Sweep (lam_0, beta) across the full 426-node mouse connectome using nb.sweep."""
    nets = make_tes_network(
        tes_cls, w_norm, deg_w, omega, lam_0=float(lam0_vals[0]), alpha=alpha, beta=float(beta_vals[0]),
        dt=dt, monitor_period=monitor_period,
    )
    nstep = int(round(sim_len / dt))
    mon_steps = max(1, int(round(monitor_period / dt)))
    res = nb.sweep(
        nets,
        nstep=nstep,
        monitor_period=mon_steps,
        grid=True,
        initial_states=[ic],
        retain_traces=True,
        progress=False,
        device="cpu",
        **{
            "mbn.lam_0": np.asarray(lam0_vals, dtype=np.float64),
            "mbn.beta": np.asarray(beta_vals, dtype=np.float64),
        },
    )
    tavg = np.asarray(res.tavg["mbn"], dtype=np.float64)
    nl, nb_b = len(lam0_vals), len(beta_vals)
    r_end = np.zeros((nb_b, nl), dtype=np.float64)
    r_max = np.zeros((nb_b, nl), dtype=np.float64)
    for idx in range(tavg.shape[0]):
        li = idx // nb_b
        bi = idx % nb_b
        theta = tavg[idx, :, 0, :, 0]
        rg, _, _ = phase_synchrony.compute_kuramoto_order(theta, is_phase=True, axis=0)
        tail = max(10, len(rg) // 4)
        r_end[bi, li] = float(np.mean(rg[-tail:]))
        r_max[bi, li] = float(np.max(rg))
    return {
        "lam0_vals": np.asarray(lam0_vals, dtype=np.float64),
        "beta_vals": np.asarray(beta_vals, dtype=np.float64),
        "r_end": r_end,
        "r_max": r_max,
    }


def _midpoint_edges(vals: np.ndarray) -> np.ndarray:
    """Compute bin edges midway between possibly non-uniform grid coordinates."""
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 1:
        return np.array([v[0] - 0.5, v[0] + 0.5])
    mids = 0.5 * (v[:-1] + v[1:])
    first = v[0] - 0.5 * (v[1] - v[0])
    last = v[-1] + 0.5 * (v[-1] - v[-2])
    return np.concatenate([[first], mids, [last]])


def plot_connectome_and_bifurcation(
    wb: np.ndarray,
    sweep_res: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot 426-node mouse connectome matrix and ES bifurcation curves vs beta."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    im0 = axes[0].imshow(np.log10(wb + 1e-4), cmap="Greys", vmin=-4.0, vmax=0.0)
    axes[0].set_title("Allen Mouse Brain Connectome (426×426)")
    axes[0].set_xlabel("Target region")
    axes[0].set_ylabel("Source region")
    fig.colorbar(im0, ax=axes[0], label=r"$\log_{10}(W + 10^{-4})$", fraction=0.046)

    lam0 = sweep_res["lam0_vals"]
    betas = sweep_res["beta_vals"]
    r_end = sweep_res["r_end"]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(betas)))
    for bi, b_val in enumerate(betas):
        axes[1].plot(lam0, r_end[bi], marker="o", ms=4.5, lw=1.8, color=colors[bi], label=rf"$\beta$={b_val:.2f}")
    axes[1].set_xlabel(r"Baseline excitability $\lambda_0$")
    axes[1].set_ylabel(r"Steady-state Kuramoto $R$")
    axes[1].set_title("Fixed-IC Synchronization Crossover (426 Nodes)")
    axes[1].legend(fontsize=8)
    axes[1].set_ylim(0.0, 1.0)

    im2 = axes[2].pcolormesh(
        _midpoint_edges(lam0),
        _midpoint_edges(betas),
        r_end,
        cmap="magma",
        vmin=0.0,
        vmax=0.95,
        shading="flat",
    )
    axes[2].set_xticks(lam0)
    axes[2].set_yticks(betas)
    axes[2].set_xlabel(r"Baseline excitability $\lambda_0$")
    axes[2].set_ylabel(r"Resource consumption $\beta$")
    axes[2].set_title(r"Phase Diagram: $R(\lambda_0, \beta)$")
    fig.colorbar(im2, ax=axes[2], label="Kuramoto R", fraction=0.046)

    fig.suptitle(
        "Ranjan & Gandhi (2024) — Mesoscale Mouse Connectome & Resource-Shifted ES Bifurcation",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_tes_wave_and_communities(
    tes_res: Dict[str, object],
    kuramoto_res: Dict[str, object],
    area_names: List[str],
) -> plt.Figure:
    """Plot R(t), resource bath lambda(t), and 12-community recruitment heatmap."""
    fig, axes = plt.subplots(3, 1, figsize=(12.2, 7.6), constrained_layout=True, sharex=True)
    t = tes_res["t"]

    axes[0].plot(t, tes_res["r_glob"], color="#c53030", lw=1.8, label="Adaptive tES (ExprModel)")
    mask_k = kuramoto_res["t"] <= t[-1]
    axes[0].plot(
        kuramoto_res["t"][mask_k],
        kuramoto_res["r_glob"][mask_k],
        color="#4a5568",
        lw=1.3,
        ls="--",
        label="Stock Kuramoto baseline",
    )
    axes[0].set_ylabel("Global Order R(t)")
    axes[0].set_title("Global Synchrony Trajectory: Adaptive Resource-Coupled tES vs. Kuramoto")
    axes[0].legend(fontsize=8.5, loc="upper left")
    axes[0].set_ylim(0.0, 1.0)

    axes[1].plot(t, tes_res["lam_mean"], color="#2b6cb0", lw=1.8, label=r"Mean resource bath $\langle\lambda_i(t)\rangle$")
    axes[1].set_ylabel(r"Mean $\lambda(t)$")
    axes[1].set_title("Slow Excitability Resource Depletion & Recovery")
    axes[1].legend(fontsize=8.5, loc="upper right")

    comm_r = tes_res["comm_r"]
    im = axes[2].imshow(
        comm_r,
        aspect="auto",
        origin="lower",
        extent=[float(t[0]), float(t[-1]), -0.5, len(area_names) - 0.5],
        cmap="inferno",
        vmin=0.0,
        vmax=max(0.75, float(np.percentile(comm_r, 98))),
    )
    axes[2].set_yticks(np.arange(len(area_names)))
    axes[2].set_yticklabels(area_names, fontsize=8.5)
    axes[2].set_xlabel("Time (a.u.)")
    axes[2].set_title("Synchronization Propagation Across 12 Allen Mouse Anatomical Communities")
    fig.colorbar(im, ax=axes[2], label="Community R", fraction=0.025)

    fig.suptitle(
        "Transient Explosive Synchronization & Community Recruitment in the 426-Node Mouse Brain",
        fontsize=12,
        fontweight="bold",
    )
    return fig
