# -*- coding: utf-8 -*-
"""Helpers for reproducing Aquilué-Llorens, Goldman & Destexhe (2024), Neuroinformatics 22:75-87."""

from __future__ import annotations

import pathlib
import time
from typing import Dict, List, Tuple

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import notebook as nb

from paper_reproductions.data_utils import compose_paired_figure


REGIME_NAMES = ("Quiescent", "AI (Wake)", "Up-Down (SWS)", "Locked / High")
REGIME_COLORS = ("#3b4cc0", "#2ca02c", "#ff7f0e", "#b40426")


def build_base_simulator(dt: float = 0.5, period_ms: float = 5.0) -> Tuple[simulator.Simulator, np.ndarray]:
    """Create baseline 68-region ZerlautAdaptationSecondOrder simulator and initial state."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.weights = 0.5 * (conn.weights + conn.weights.T)
    np.fill_diagonal(conn.weights, 0.0)
    conn.weights /= float(conn.weights.sum(axis=1).max())
    conn.speed = np.array([4.0])
    conn.configure()

    zm = models.ZerlautAdaptationSecondOrder(
        E_L_e=np.array([-63.0]),
        E_L_i=np.array([-65.0]),
        a_e=np.array([0.0]),
        b_e=np.array([0.0]),
        a_i=np.array([0.0]),
        b_i=np.array([0.0]),
        tau_w_e=np.array([500.0]),
        tau_w_i=np.array([1.0]),
        T=np.array([20.0]),
        external_input_ex_ex=np.array([0.315e-3]),
        external_input_ex_in=np.array([0.0]),
        external_input_in_ex=np.array([0.315e-3]),
        external_input_in_in=np.array([0.0]),
        K_ext_e=np.array([400]),
        K_ext_i=np.array([0]),
        weight_noise=np.array([1e-4]),
        tau_OU=np.array([5.0]),
    )
    nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    sim = simulator.Simulator(
        model=zm,
        connectivity=conn,
        coupling=coupling.Scaling(a=np.array([0.004])),
        integrator=integrators.HeunStochastic(dt=dt, noise=noise.Additive(nsig=nsig)),
        monitors=(monitors.TemporalAverage(period=period_ms),),
    )
    sim.configure()
    x0 = np.zeros((8, conn.number_of_regions, 1), dtype=np.float32)
    return sim, x0


def classify_regimes(mean_hz: np.ndarray, std_hz: np.ndarray) -> np.ndarray:
    """Classify each grid point into Quiescent (0), AI (1), Up-Down (2), or Locked/High (3)."""
    cv = std_hz / np.maximum(mean_hz, 0.2)
    reg = np.full(mean_hz.shape, 1, dtype=np.int32)  # default AI
    reg[(mean_hz < 0.6) & (std_hz < 0.7)] = 0
    reg[(std_hz >= 0.9) & (cv >= 0.42)] = 2
    reg[(mean_hz >= 35.0)] = 3
    reg[(~np.isfinite(mean_hz)) | (~np.isfinite(std_hz))] = 3
    return reg


def _grid_mean_std_hz(res: object) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (n_axis, n_axis) mean & std firing rates [Hz] via online SweepResult.grid_view."""
    return (
        np.asarray(res.grid_view("mean"), dtype=np.float64).mean(axis=-1) * 1e3,
        np.asarray(res.grid_view("std"), dtype=np.float64).mean(axis=-1) * 1e3,
    )


def run_high_density_vulkan_grids(
    n_axis: int = 32, sim_len_ms: float = 2_500.0, burn_in_ms: float = 500.0
) -> Dict[str, object]:
    """Run two 32x32 = 1,024-point Zerlaut2 2D sweeps on RTX 4090 Vulkan with coupled E/I drive."""
    sim, x0 = build_base_simulator(dt=0.5, period_ms=5.0)
    b_vals = np.linspace(0.0, 120.0, n_axis)
    g_vals = np.linspace(0.0, 0.024, n_axis)
    nu_vals = np.linspace(0.12e-3, 0.68e-3, n_axis)

    t0 = time.perf_counter()
    res_bg = nb.sweep(
        sim,
        simulation_length=sim_len_ms,
        initial_states=[x0],
        grid=True,
        device="vulkan:0",
        monitor_period_ms=5.0,
        burn_in_ms=burn_in_ms,
        warmup=True,
        retain_traces=False,
        features=("mean", "std"),
        seed=2024,
        params={"model.b_e": b_vals, "coupling.a": g_vals},
    )
    dt_bg = time.perf_counter() - t0
    m_bg, s_bg = _grid_mean_std_hz(res_bg)
    reg_bg = classify_regimes(m_bg, s_bg)

    t1 = time.perf_counter()
    res_nb = nb.sweep(
        sim,
        simulation_length=sim_len_ms,
        initial_states=[x0],
        grid=True,
        device="vulkan:0",
        monitor_period_ms=5.0,
        burn_in_ms=burn_in_ms,
        warmup=False,
        retain_traces=False,
        features=("mean", "std"),
        seed=2025,
        params={
            ("model.external_input_ex_ex", "model.external_input_in_ex"): nu_vals,
            "model.b_e": b_vals,
        },
    )
    dt_nb = time.perf_counter() - t1
    m_nb, s_nb = _grid_mean_std_hz(res_nb)
    reg_nb = classify_regimes(m_nb, s_nb)

    return {
        "device_used": str(res_bg.device_used),
        "n_axis": n_axis,
        "n_points_each": n_axis * n_axis,
        "sim_len_ms": sim_len_ms,
        "burn_in_ms": burn_in_ms,
        "b_vals": b_vals,
        "g_vals": g_vals,
        "nu_vals_hz": nu_vals * 1e3,
        "bg": {"mean": m_bg, "std": s_bg, "regime": reg_bg, "elapsed_s": dt_bg},
        "nb": {"mean": m_nb, "std": s_nb, "regime": reg_nb, "elapsed_s": dt_nb},
    }


def run_representative_traces() -> Dict[str, Dict[str, np.ndarray]]:
    """Simulate representative trajectories for all 4 regimes (coupled external_input_ex_ex & in_ex)."""
    specs = {
        "Quiescent": (110.0, 0.002, 0.12e-3),
        "AI (Wake)": (0.0, 0.004, 0.315e-3),
        "Up-Down (SWS)": (60.0, 0.004, 0.315e-3),
        "Locked / High": (0.0, 0.020, 0.55e-3),
    }
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for idx, (label, (be, g_val, nu_ext)) in enumerate(specs.items()):
        sim, x0 = build_base_simulator(dt=0.2, period_ms=2.0)
        sim.backend = "cpp"
        sim.model.b_e = np.array([be])
        sim.model.external_input_ex_ex = np.array([nu_ext])
        sim.model.external_input_in_ex = np.array([nu_ext])
        sim.model.variables_of_interest = ("E", "I")
        sim.coupling.a = np.array([g_val])
        sim.integrator.noise.noise_seed = 2024 + idx
        sim.initial_conditions = x0[None, ...].astype(np.float64)
        sim.monitors = (monitors.TemporalAverage(period=2.0),)
        sim.configure()
        [(t, y)] = sim.run(simulation_length=3_000.0)
        keep = t >= 600.0
        out[label] = {
            "t_s": (t[keep] - t[keep][0]) * 1e-3,
            "E": y[keep, 0, :, 0] * 1e3,
            "I": y[keep, 1, :, 0] * 1e3,
            "params": f"b_e={be:.0f} pA, G={g_val:.3f}, ν={nu_ext*1e3:.2f} Hz",
        }
    return out


def _bench_one_device(
    sim: simulator.Simulator,
    x0: np.ndarray,
    sizes: Tuple[int, ...],
    device: str,
    slen: float,
    burn: float,
) -> np.ndarray:
    """Warm up once, then measure identical grid_view('mean') sweep timings on *device*."""
    b_warm = np.linspace(0.0, 120.0, 2)
    g_warm = np.linspace(0.0, 0.02, 2)
    res_w = nb.sweep(
        sim, simulation_length=100.0, initial_states=[x0], grid=True,
        device=device, monitor_period_ms=5.0, burn_in_ms=20.0, warmup=True,
        retain_traces=False, features=("mean",), seed=99,
        params={"model.b_e": b_warm, "coupling.a": g_warm},
    )
    _ = res_w.grid_view("mean")

    times = []
    for n_tot in sizes:
        side = int(round(np.sqrt(n_tot)))
        b_arr = np.linspace(0.0, 120.0, side)
        g_arr = np.linspace(0.0, 0.02, side)
        t0 = time.perf_counter()
        res = nb.sweep(
            sim, simulation_length=slen, initial_states=[x0], grid=True,
            device=device, monitor_period_ms=5.0, burn_in_ms=burn, warmup=False,
            retain_traces=False, features=("mean",), seed=2024,
            params={"model.b_e": b_arr, "coupling.a": g_arr},
        )
        _ = res.grid_view("mean")
        times.append(time.perf_counter() - t0)
    return np.array(times)


def run_vulkan_vs_cpu_benchmark() -> Dict[str, object]:
    """Fair warmed-up benchmark: RTX 4090 Vulkan vs CPU OpenMP across N = 16, 64, 256, 1024."""
    sim, x0 = build_base_simulator(dt=0.5, period_ms=5.0)
    sizes = (16, 64, 256, 1024)
    slen = 250.0
    burn = 50.0
    vk_arr = _bench_one_device(sim, x0, sizes, "vulkan:0", slen, burn)
    cpu_arr = _bench_one_device(sim, x0, sizes, "cpu", slen, burn)
    return {
        "sizes": np.array(sizes),
        "vk_s": vk_arr,
        "cpu_s": cpu_arr,
        "speedup": cpu_arr / np.maximum(vk_arr, 1e-6),
        "vk_pts_per_s": np.array(sizes) / np.maximum(vk_arr, 1e-6),
        "cpu_pts_per_s": np.array(sizes) / np.maximum(cpu_arr, 1e-6),
    }


def _plot_regime_map(
    ax: plt.Axes, grid: np.ndarray, x_vals: np.ndarray, y_vals: np.ndarray, xlabel: str, ylabel: str, title: str
) -> None:
    cmap = mcolors.ListedColormap(REGIME_COLORS)
    ax.imshow(
        grid.T,
        origin="lower",
        aspect="auto",
        cmap=cmap,
        vmin=-0.5,
        vmax=3.5,
        extent=[x_vals[0], x_vals[-1], y_vals[0], y_vals[-1]],
    )
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)


def plot_high_density_maps(
    grids: Dict[str, object], traces: Dict[str, Dict[str, np.ndarray]], bench: Dict[str, object]
) -> plt.Figure:
    """Plot 2x5 summary: (b_e, G) and coupled (nu_ext, b_e) maps, all 4 traces, and GPU benchmark."""
    fig = plt.figure(figsize=(16.8, 7.8))
    gs = fig.add_gridspec(2, 5, hspace=0.46, wspace=0.54, left=0.05, right=0.97)

    b_vals, g_vals, nu_vals = grids["b_vals"], grids["g_vals"], grids["nu_vals_hz"]
    # Top row: (b_e, G) std + regime, coupled (nu_ext, b_e) std + regime, plus benchmark.
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(
        grids["bg"]["std"].T, origin="lower", aspect="auto", cmap="plasma",
        vmin=0, vmax=6.0, extent=[b_vals[0], b_vals[-1], g_vals[0], g_vals[-1]],
    )
    ax0.set(xlabel="b_e (pA)", ylabel="Coupling G", title="(b_e, G): Mean SD ν_e (Hz)")
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)

    ax1 = fig.add_subplot(gs[0, 1])
    _plot_regime_map(ax1, grids["bg"]["regime"], b_vals, g_vals, "b_e (pA)", "Coupling G", "(b_e, G) regimes")

    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(
        grids["nb"]["std"].T, origin="lower", aspect="auto", cmap="plasma",
        vmin=0, vmax=6.0, extent=[nu_vals[0], nu_vals[-1], b_vals[0], b_vals[-1]],
    )
    ax2.set(xlabel=r"$\nu_{ext}$ (Hz, E&I coupled)", ylabel="b_e (pA)", title=r"($\nu_{ext}$, b_e): Mean SD ν_e (Hz)")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)

    ax3 = fig.add_subplot(gs[0, 3])
    _plot_regime_map(ax3, grids["nb"]["regime"], nu_vals, b_vals, r"$\nu_{ext}$ (Hz, E&I coupled)", "b_e (pA)", r"($\nu_{ext}$, b_e) regimes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in zip(REGIME_COLORS, REGIME_NAMES)]
    ax3.legend(handles=handles, fontsize=6.5, loc="upper left", frameon=True, framealpha=0.88)

    ax_b = fig.add_subplot(gs[0, 4])
    x = np.arange(len(bench["sizes"]))
    w = 0.36
    ax_b.bar(x - w / 2, bench["cpu_pts_per_s"], w, label="CPU OpenMP", color="#7f7f7f")
    ax_b.bar(x + w / 2, bench["vk_pts_per_s"], w, label="RTX 4090 Vulkan", color="#76b900")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{n}" for n in bench["sizes"]], fontsize=7.5)
    ax_b.set(xlabel="Grid points (N)", ylabel="Throughput (pts/s)", title="Warmed-up Vulkan vs CPU")
    ax_b.legend(fontsize=7.0, frameon=False)
    ax_b.grid(axis="y", alpha=0.25)

    # Bottom row: all 4 representative regime traces with E/I legend + shared legend panel.
    for col, key in enumerate(["Quiescent", "AI (Wake)", "Up-Down (SWS)", "Locked / High"]):
        ax = fig.add_subplot(gs[1, col])
        tr = traces[key]
        ax.plot(tr["t_s"], tr["I"][:, :8], color="#d62728", lw=0.6, alpha=0.55)
        ax.plot(tr["t_s"], tr["E"][:, :8], color="#2ca02c", lw=0.75, alpha=0.8)
        ax.set(xlabel="Time (s)", ylabel="Rate (Hz)" if col == 0 else "", title=f"{key}\n{tr['params']}")
        ax.grid(alpha=0.22)
    ax_leg = fig.add_subplot(gs[1, 4])
    ax_leg.set_axis_off()
    leg_handles = [
        plt.Line2D([0], [0], color="#2ca02c", lw=2.0, label="Excitatory rate E (Hz)"),
        plt.Line2D([0], [0], color="#d62728", lw=1.8, alpha=0.75, label="Inhibitory rate I (Hz)"),
    ]
    ax_leg.legend(handles=leg_handles, loc="center", fontsize=8.5, frameon=True, title="Representative Traces")
    ax_leg.text(
        0.5, 0.22,
        f"dt = 0.2 ms, window = 2.4 s\n(after 0.6 s burn-in)\n8 sample ROIs shown\n\n"
        f"Grid: {grids['n_axis']}×{grids['n_axis']} × 2 slices\n"
        f"sim_len = {grids['sim_len_ms']/1e3:.1f} s",
        ha="center", va="center", fontsize=8.0, color="0.25",
    )

    n_tot = 2 * grids["n_points_each"]
    t_tot = grids["bg"]["elapsed_s"] + grids["nb"]["elapsed_s"]
    fig.suptitle(
        f"Aquilué-Llorens et al. (2024) — {n_tot:,} Coupled Zerlaut2 Points on {grids['device_used']} in {t_tot:.1f} s",
        fontsize=11,
        y=0.98,
    )
    return fig


def plot_paired_comparison(ref_path: pathlib.Path, grids: Dict[str, object]) -> plt.Figure:
    """Gast-style paired comparison: published Neuroinformatics Fig. 3 (top) vs TVB Vulkan maps (bottom)."""
    repro_fig = plt.figure(figsize=(12.6, 4.0))
    sub = repro_fig.add_gridspec(1, 3, wspace=0.44, left=0.06, right=0.98, bottom=0.16, top=0.88)
    b_vals, g_vals, nu_vals = grids["b_vals"], grids["g_vals"], grids["nu_vals_hz"]
    ax1 = repro_fig.add_subplot(sub[0])
    im1 = ax1.imshow(
        grids["bg"]["std"].T, origin="lower", aspect="auto", cmap="plasma",
        vmin=0, vmax=6.0, extent=[b_vals[0], b_vals[-1], g_vals[0], g_vals[-1]],
    )
    ax1.set(xlabel="b_e (pA)", ylabel="Coupling G", title="TVB Vulkan: (b_e, G) SD ν_e")
    fig_cb = repro_fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    fig_cb.set_label("Hz", fontsize=7.5)

    ax2 = repro_fig.add_subplot(sub[1])
    _plot_regime_map(ax2, grids["bg"]["regime"], b_vals, g_vals, "b_e (pA)", "Coupling G", "TVB (b_e, G) regimes")

    ax3 = repro_fig.add_subplot(sub[2])
    _plot_regime_map(ax3, grids["nb"]["regime"], nu_vals, b_vals, r"$\nu_{ext}$ (Hz, E&I)", "b_e (pA)", r"TVB ($\nu_{ext}$, b_e) regimes")

    paired = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Aquilué-Llorens et al. (2024), Neuroinformatics Fig. 3 (CC-BY 4.0) — (b_e, S) Mean SD ν_e",
        repro_title="TVB Reproduction — Coupled (b_e, G) & (ν_ext, b_e) Slices (note axes differ from paper Fig. 3)",
        layout="vertical",
        figsize=(12.6, 9.6),
    )
    plt.close(repro_fig)
    return paired
