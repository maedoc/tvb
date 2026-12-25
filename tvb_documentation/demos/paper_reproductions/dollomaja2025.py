# -*- coding: utf-8 -*-
"""Helpers for reproducing Dollomaja et al. (2025), PLOS Comput Biol 21(4):e1012911.

Virtual epilepsy patient cohort: Generation and evaluation.
Uses TVB ``models.Epileptor`` (6D spontaneous SEEG waveforms), ``models.Epileptor2D``
inside ``tvb.simulator.mosaic`` (EZ/PZ/HZ subnetworks), synthetic SEEG bipolar
leadfield via ``monitors.iEEG`` / distance-weighted gain, and RTX 4090 Vulkan sweeps
(``backend.sweep(..., device="vulkan:0")``).
"""

from __future__ import annotations

import os
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import butter, filtfilt, hilbert

from tvb.datatypes import connectivity, sensors
from tvb.simulator import (
    backend,
    coupling,
    integrators,
    models,
    monitors,
    mosaic,
    noise,
    simulator,
)
from paper_reproductions.data_utils import compose_paired_figure

# Paper / demo constants
REF_FIG_CANDIDATES = (
    "figures/Dollomaja_2025_ref_fig.jpg",
    "tvb_documentation/demos/figures/Dollomaja_2025_ref_fig.jpg",
)
OUT_FIG_PATH = str(
    pathlib.Path(__file__).resolve().parents[1]
    / "figures"
    / "reproduce_Dollomaja_2025_virtual_epilepsy_cohort.png"
)


def load_template_vep_connectome() -> dict:
    """Load TVB's 76-region template connectome as a transparent VEP proxy."""
    conn = connectivity.Connectivity.from_file()
    conn.speed = np.array([10.0])
    conn.configure()
    w = conn.weights.copy().astype(np.float64)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    row_max = w.sum(axis=1).max()
    w_norm = w / (row_max + 1e-12)
    return {
        "conn": conn,
        "weights_norm": w_norm,
        "lengths": conn.tract_lengths.copy().astype(np.float64),
        "centres": conn.centres.copy().astype(np.float64),
        "labels": np.asarray(conn.region_labels),
        "n_regions": int(conn.number_of_regions),
    }


def _select_hub_and_pz(weights: np.ndarray, ez_idx: np.ndarray, n_pz: int) -> np.ndarray:
    """Pick the top structurally connected propagation-zone (PZ) regions."""
    scores = weights[ez_idx].sum(axis=0).copy()
    scores[ez_idx] = -1.0
    order = np.argsort(scores)[::-1]
    return np.sort(order[:n_pz])


def build_patient_hypotheses(data: dict) -> dict:
    """Build two exemplar virtual patients (Temporal-like & Parietal-like)."""
    w = data["weights_norm"]
    labels = [str(x).upper() for x in data["labels"]]
    # Find temporal/limbic-like regions (right hemisphere) and parietal-like regions
    temp_hits = [i for i, s in enumerate(labels) if any(k in s for k in ("HC", "AM", "TC", "PHC", "IA"))]
    par_hits = [i for i, s in enumerate(labels) if any(k in s for k in ("PC", "PF", "S2", "IP", "V1", "CC"))]
    ez_temp = np.array((temp_hits[:3] if len(temp_hits) >= 3 else [0, 1, 2]), dtype=int)
    ez_par = np.array((par_hits[:3] if len(par_hits) >= 3 else [10, 11, 12]), dtype=int)
    pz_temp = _select_hub_and_pz(w, ez_temp, 6)
    pz_par = _select_hub_and_pz(w, ez_par, 6)
    return {
        "pt_temporal": {"name": "Patient 1 (Temporal-like)", "ez": ez_temp, "pz": pz_temp},
        "pt_parietal": {"name": "Patient 2 (Parietal-like)", "ez": ez_par, "pz": pz_par},
    }


def build_seeg_leadfield(centres: np.ndarray, ez: np.ndarray, pz: np.ndarray, hz_pick: np.ndarray) -> tuple:
    """Create 12 radial bipolar SEEG channels via ``monitors.iEEG.from_bipolar_contacts``."""
    picks = np.concatenate([ez[:3], pz[:4], hz_pick[:5]])
    n_pairs = len(picks)
    # Orient bipolar pairs radially outward from brain centroid to avoid random dipole cancellation
    base = centres[picks]
    radial = base - centres.mean(axis=0, keepdims=True)
    delta = 2.5 * radial / (np.linalg.norm(radial, axis=1, keepdims=True) + 1e-12)
    pos_a = base + delta
    pos_b = base - delta
    positions = np.empty((2 * n_pairs, 3), dtype=np.float64)
    positions[0::2] = pos_a
    positions[1::2] = pos_b

    diff = positions[:, None, :] - centres[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1) + 25.0
    mono_gain = 1.0 / dist2
    mono_gain /= mono_gain.sum(axis=1, keepdims=True)

    ch_names = (
        [f"EZ{2*i+1}-{2*i+2}" for i in range(3)]
        + [f"PZ{2*i+1}-{2*i+2}" for i in range(4)]
        + [f"HZ{2*i+1}-{2*i+2}" for i in range(5)]
    )
    ch_groups = np.array(["EZ"] * 3 + ["PZ"] * 4 + ["HZ"] * 5)
    ieeg_mon = monitors.iEEG.from_bipolar_contacts(
        mono_gain, contacts=positions, period=10.0, labels=ch_names
    )
    gain = mono_gain[0::2] - mono_gain[1::2]
    seeg_sensors = sensors.SensorsInternal(locations=positions)
    seeg_sensors.labels = np.array(
        [f"EZ{i+1}" for i in range(6)]
        + [f"PZ{i+1}" for i in range(8)]
        + [f"HZ{i+1}" for i in range(10)]
    )
    return gain, ch_names, ch_groups, seeg_sensors, picks, ieeg_mon


def simulate_6d_spontaneous_seizure(data: dict, patient: dict, sim_len_ms: float = 12000.0) -> dict:
    """Simulate a single 6D ``models.Epileptor`` seizure and project to bipolar SEEG."""
    n_reg = data["n_regions"]
    ez, pz = patient["ez"], patient["pz"]
    all_idx = np.arange(n_reg)
    hz = np.setdiff1d(all_idx, np.union1d(ez, pz))
    hz_pick = hz[:: max(1, len(hz) // 5)][:5]
    gain, ch_names, ch_groups, seeg_sensors, picks, _ = build_seeg_leadfield(data["centres"], ez, pz, hz_pick)

    x0 = np.full(n_reg, -2.35, dtype=np.float64)
    x0[pz] = -1.98
    x0[ez] = -1.48

    model = models.Epileptor(
        x0=x0,
        r=np.array([0.00010]),
        Iext=np.array([3.1]),
        Iext2=np.array([0.45]),
        Ks=np.array([-0.2]),
        Kvf=np.array([0.0]),
        Kf=np.array([0.0]),
    )
    sim_conn = connectivity.Connectivity(
        weights=data["weights_norm"],
        tract_lengths=data["lengths"],
        centres=data["centres"],
        region_labels=data["labels"],
        speed=np.array([10.0]),
    )
    sim_conn.configure()

    # Initial state on the pre-ictal branch so EZ produces one clean onset-to-termination seizure
    ic = np.zeros((1, 6, n_reg, 1), dtype=np.float64)
    ic[0, 0, :, 0] = -1.6
    ic[0, 1, :, 0] = -12.0
    ic[0, 2, :, 0] = 3.8
    ic[0, 3, :, 0] = -0.8
    ic[0, 4, :, 0] = 0.0
    ic[0, 5, :, 0] = 0.0

    sim = simulator.Simulator(
        model=model,
        connectivity=sim_conn,
        coupling=coupling.Difference(a=np.array([1.0])),
        integrator=integrators.HeunStochastic(
            dt=0.1,
            noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.0]), noise_seed=42),
        ),
        monitors=(monitors.TemporalAverage(period=10.0),),
        initial_conditions=ic,
    )
    sim.configure()
    t_arr, y_arr = sim.run(simulation_length=sim_len_ms)[0]
    # y_arr[:, 0, :, 0] is (-x1 + x2) local field potential proxy
    lfp = np.asarray(y_arr[:, 0, :, 0], dtype=np.float64)
    seeg = lfp @ gain.T
    base_sl = slice(min(280, len(seeg) // 4), min(400, len(seeg) // 2))
    seeg_c = seeg - seeg[base_sl].mean(axis=0, keepdims=True)
    # Normalized log signal power (discarding initial settling transient)
    skip = min(300, len(lfp) // 4)
    node_pow = np.log1p(np.var(lfp[skip:] - lfp[skip:].mean(axis=0, keepdims=True), axis=0))
    node_pow_norm = (node_pow - node_pow.min()) / (np.ptp(node_pow) + 1e-12)
    ch_pow = np.log1p(np.var(seeg_c[skip:], axis=0))
    ch_pow_norm = (ch_pow - ch_pow.min()) / (np.ptp(ch_pow) + 1e-12)
    return {
        "time_s": t_arr / 1000.0,
        "seeg": seeg_c,
        "lfp": lfp,
        "ch_names": ch_names,
        "ch_groups": ch_groups,
        "ch_power": ch_pow_norm,
        "node_power": node_pow_norm,
        "seeg_sensors": seeg_sensors,
        "picks": picks,
        "ez": ez,
        "pz": pz,
        "hz": hz,
        "name": patient["name"],
    }


def _build_epileptor2d_mosaic(
    data: dict,
    ez: np.ndarray,
    pz: np.ndarray,
    x0_ez: float,
    x0_pz: float,
    k_couple: float,
    *,
    nsig: np.ndarray | None = None,
    seed: int = 42,
):
    """Build a 3-subnet (EZ / PZ / HZ) ``mosaic.NetworkSet`` with active ``Epileptor2D`` coupling."""
    n_reg = data["n_regions"]
    hz = np.setdiff1d(np.arange(n_reg), np.union1d(ez, pz))
    w = data["weights_norm"] * 4.0
    d = data["lengths"]
    if nsig is not None:
        sch = integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.asarray(nsig, dtype=np.float64), noise_seed=seed)
        )
    else:
        sch = integrators.HeunDeterministic(dt=0.5)

    def _sub(name: str, idx: np.ndarray, x0_val: float) -> mosaic.Subnetwork:
        sub = mosaic.Subnetwork(
            name=name,
            model=models.Epileptor2D(
                x0=np.array([x0_val]),
                r=np.array([0.0005]),
                Iext=np.array([3.1]),
                Ks=np.array([-0.4]),
                Kvf=np.array([0.0]),
            ),
            nnodes=len(idx),
            scheme=sch,
        )
        sub.projections = [
            mosaic.intra(
                sub, 0, 0,
                weights=w[np.ix_(idx, idx)],
                lengths=d[np.ix_(idx, idx)],
                cv=10.0,
                coupling=mosaic.Difference(a=k_couple),
            )
        ]
        return sub

    ez_s = _sub("ez", ez, x0_ez)
    pz_s = _sub("pz", pz, x0_pz)
    hz_s = _sub("hz", hz, -2.35)
    pairs = [
        (ez_s, ez, pz_s, pz),
        (pz_s, pz, ez_s, ez),
        (ez_s, ez, hz_s, hz),
        (pz_s, pz, hz_s, hz),
        (hz_s, hz, ez_s, ez),
        (hz_s, hz, pz_s, pz),
    ]
    inter_projs = [
        mosaic.inter(
            src, dst, 0, 0,
            weights=w[np.ix_(di, si)],
            lengths=d[np.ix_(di, si)],
            cv=10.0,
            coupling=mosaic.Difference(a=k_couple),
        )
        for src, si, dst, di in pairs
    ]
    net = mosaic.NetworkSet(subnets=[ez_s, pz_s, hz_s], projections=inter_projs)
    return net, hz


def run_vulkan_ez_pz_sweep(data: dict, patient: dict) -> dict:
    """2D RTX 4090 Vulkan grid sweep over ``(ez.x0, pz.x0)`` + CPU benchmark."""
    ez, pz = patient["ez"], patient["pz"]
    net, hz = _build_epileptor2d_mosaic(data, ez, pz, x0_ez=-1.5, x0_pz=-1.9, k_couple=1.8)
    x0_ez_grid = np.linspace(-2.10, -1.20, 16)
    x0_pz_grid = np.linspace(-2.45, -1.75, 16)
    nstep = 12000  # 6000 ms (3 slow time constants 1/r = 2000 ms) at dt=0.5 ms
    ic = [
        np.full((1, 2, len(ez), 1), -1.6),
        np.full((1, 2, len(pz), 1), -1.8),
        np.full((1, 2, len(hz), 1), -2.0),
    ]
    ic[0][:, 1] = 2.8
    ic[1][:, 1] = 3.0
    ic[2][:, 1] = 3.2

    # Warm-up Vulkan shader compile once, then benchmark steady-state throughput
    _ = backend.sweep(
        net, nstep=20, device="vulkan:0", monitor="tavg", monitor_period=10,
        initial_states=ic, **{"ez.x0": np.array([-1.5])},
    )
    res_gpu = backend.sweep(
        net,
        nstep=nstep,
        device="vulkan:0",
        monitor="tavg",
        monitor_period=10,
        grid=True,
        initial_states=ic,
        **{"ez.x0": x0_ez_grid, "pz.x0": x0_pz_grid},
    )
    t0 = time.perf_counter()
    res_cpu = backend.sweep(
        net,
        nstep=nstep,
        device="cpu-openmp",
        monitor="tavg",
        monitor_period=10,
        grid=True,
        initial_states=ic,
        **{"ez.x0": x0_ez_grid, "pz.x0": x0_pz_grid},
    )
    cpu_s = time.perf_counter() - t0
    gpu_s = float(res_gpu.elapsed_seconds)

    # Extract seizure recruitment & PZ peak amplitude AFTER settling transient (t > 750 ms)
    ez_tr = np.asarray(res_gpu.tavg["ez"][:, :, 0, :, 0])  # (256, T, n_ez)
    pz_tr = np.asarray(res_gpu.tavg["pz"][:, :, 0, :, 0])  # (256, T, n_pz)
    t_len = ez_tr.shape[1]
    burn = min(150, t_len // 3)
    ez_late = ez_tr[:, burn:, :]
    pz_late = pz_tr[:, burn:, :]
    dt_samp_ms = (nstep * 0.5) / max(1, t_len)
    n_grid = len(x0_ez_grid) * len(x0_pz_grid)
    latency_ms = np.full(n_grid, np.nan)
    pz_recruited = np.zeros(n_grid)
    pz_peak_amp = np.zeros(n_grid)
    for m in range(n_grid):
        ez_on = np.where(ez_late[m].max(axis=1) > -0.5)[0]
        pz_hits = np.where(pz_late[m].max(axis=0) > -0.5)[0]
        pz_recruited[m] = len(pz_hits) / float(len(pz))
        pz_peak_amp[m] = float(np.mean(np.ptp(pz_late[m], axis=0)))
        if len(ez_on) > 0 and len(pz_hits) > 0:
            pz_on = np.where(pz_late[m].max(axis=1) > -0.5)[0]
            if len(pz_on) > 0:
                latency_ms[m] = max(0.0, (pz_on[0] - ez_on[0]) * dt_samp_ms)
    return {
        "x0_ez": x0_ez_grid,
        "x0_pz": x0_pz_grid,
        "pz_recruited": pz_recruited.reshape(len(x0_ez_grid), len(x0_pz_grid)),
        "pz_peak_amp": pz_peak_amp.reshape(len(x0_ez_grid), len(x0_pz_grid)),
        "latency_ms": latency_ms.reshape(len(x0_ez_grid), len(x0_pz_grid)),
        "device_used": res_gpu.device_used,
        "gpu_s": gpu_s,
        "cpu_s": float(res_cpu.elapsed_seconds if res_cpu.elapsed_seconds else cpu_s),
        "n_runs": n_grid,
        "nstep": nstep,
    }


def _seeg_hilbert_envelope(sig: np.ndarray, fs_hz: float) -> np.ndarray:
    """Bandpass (2–40 Hz) Hilbert envelope time series for SEEG onset/offset detection."""
    nyq = 0.5 * fs_hz
    lo = min(2.0 / nyq, 0.25)
    hi = min(40.0 / nyq, 0.90)
    b, a = butter(3, [lo, hi], btype="band")
    filt = filtfilt(b, a, sig - sig.mean(axis=0, keepdims=True), axis=0)
    return np.abs(hilbert(filt, axis=0))


def _detect_seeg_onset_offset(t: np.ndarray, seeg: np.ndarray, ez_ch: np.ndarray) -> tuple:
    """Detect ictal onset/offset from the 2–40 Hz Hilbert envelope across EZ contacts."""
    fs_hz = 1.0 / max(float(t[1] - t[0]), 1e-6)
    env = _seeg_hilbert_envelope(seeg[:, ez_ch], fs_hz).mean(axis=1)
    skip = min(50, len(t) // 8)
    win = np.ones(15, dtype=np.float64) / 15.0
    env_sm = np.convolve(env[skip:], win, mode="same")
    base = env_sm[: min(100, max(10, len(env_sm) // 5))]
    thr = float(np.median(base) + 4.0 * np.std(base))
    active = np.where(env_sm > thr)[0]
    if len(active) <= 5:
        return None, None
    t_on = float(t[skip + active[0]])
    t_off = None if active[-1] >= len(env_sm) - 5 else float(t[skip + active[-1]])
    return t_on, t_off


def _precision_recall_f1(pred_mask: np.ndarray, true_mask: np.ndarray) -> tuple:
    tp = int(np.sum(pred_mask & true_mask))
    fp = int(np.sum(pred_mask & ~true_mask))
    fn = int(np.sum(~pred_mask & true_mask))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return prec, rec, f1


def _eval_patient_seed(data: dict, ez: np.ndarray, pz: np.ndarray, x0_ez: float, x0_pz: float, seed: int) -> tuple:
    """Run one noisy ``Epileptor2D`` mosaic realization and return ``(p, r, f1, ratio)``."""
    n_reg = data["n_regions"]
    nsig = np.array([0.004, 0.0005], dtype=np.float64)
    net, hz = _build_epileptor2d_mosaic(
        data, ez, pz, x0_ez=x0_ez, x0_pz=x0_pz, k_couple=1.2, nsig=nsig, seed=seed,
    )
    # Identical initial conditions across all subnets (no rigged EZ head start)
    ic = [
        np.full((1, 2, len(ez), 1), -1.8),
        np.full((1, 2, len(pz), 1), -1.8),
        np.full((1, 2, len(hz), 1), -1.8),
    ]
    ic[0][:, 1] = 3.2
    ic[1][:, 1] = 3.2
    ic[2][:, 1] = 3.2
    res = backend.sweep(
        net, nstep=6000, device="cpu-openmp", monitor="tavg", monitor_period=10,
        initial_states=ic, **{"ez.x0": np.array([x0_ez])},
    )
    t_len = res.tavg["ez"].shape[1]
    full = np.zeros((t_len, n_reg), dtype=np.float64)
    full[:, ez] = res.tavg["ez"][0, :, 0, :, 0]
    full[:, pz] = res.tavg["pz"][0, :, 0, :, 0]
    full[:, hz] = res.tavg["hz"][0, :, 0, :, 0]
    # Discard first 1000 ms settling transient, score post-transient recruitment amplitude
    late = full[200:]
    score = np.maximum(0.0, late + 1.5).mean(axis=0)
    top_idx = np.argsort(score)[::-1][: len(ez)]
    pred_mask = np.zeros(n_reg, dtype=bool)
    pred_mask[top_idx] = True
    true_mask = np.zeros(n_reg, dtype=bool)
    true_mask[ez] = True
    p, r, f = _precision_recall_f1(pred_mask, true_mask)
    ratio = float(score[ez].mean() / (score[hz].mean() + 1e-6))
    return p, r, f, ratio


def run_virtual_cohort_evaluation(data: dict, n_patients: int = 30, n_seeds: int = 3) -> dict:
    """Evaluate noisy EZ localization across 30 virtual patients × ``n_seeds`` realizations."""
    rng = np.random.default_rng(1012911)
    n_reg = data["n_regions"]
    w = data["weights_norm"]
    prec_vep, rec_vep, f1_vep, onset_corrs = [], [], [], []
    prec_sur, rec_sur, f1_sur = [], [], []

    for pid in range(n_patients):
        ez = np.sort(rng.choice(n_reg, size=4, replace=False))
        pz = _select_hub_and_pz(w, ez, 6)
        # Non-overlapping but mostly supercritical PZ excitability (Epileptor2D threshold x0_c ~ -2.06)
        x0_ez = float(rng.uniform(-1.62, -1.35))
        x0_pz = float(rng.uniform(-2.15, -1.68))
        rows = [
            _eval_patient_seed(data, ez, pz, x0_ez, x0_pz, seed=1000 + pid * 17 + s_idx)
            for s_idx in range(n_seeds)
        ]
        arr = np.asarray(rows, dtype=np.float64)
        prec_vep.append(arr[:, 0].mean())
        rec_vep.append(arr[:, 1].mean())
        f1_vep.append(arr[:, 2].mean())
        onset_corrs.append(arr[:, 3].mean())

        true_mask = np.zeros(n_reg, dtype=bool)
        true_mask[ez] = True
        sur_mask = np.zeros(n_reg, dtype=bool)
        sur_mask[rng.choice(n_reg, size=len(ez), replace=False)] = True
        ps, rs, fs = _precision_recall_f1(sur_mask, true_mask)
        prec_sur.append(ps)
        rec_sur.append(rs)
        f1_sur.append(fs)

    return {
        "n_patients": n_patients,
        "n_seeds": n_seeds,
        "precision": np.asarray(prec_vep),
        "recall": np.asarray(rec_vep),
        "f1": np.asarray(f1_vep),
        "sur_precision": np.asarray(prec_sur),
        "sur_recall": np.asarray(rec_sur),
        "sur_f1": np.asarray(f1_sur),
        "ez_hz_ratio": np.asarray(onset_corrs),
    }


def _plot_connectome_panel(ax, data: dict, res_pt: dict) -> None:
    """Axial 2D projection of template connectome with distinct EZ/PZ rings & SEEG power."""
    pos = data["centres"][:, :2]
    w = data["weights_norm"]
    thr = np.percentile(w[w > 0], 92)
    rows, cols = np.where(np.triu(w, 1) > thr)
    for r, c in zip(rows, cols):
        ax.plot([pos[r, 0], pos[c, 0]], [pos[r, 1], pos[c, 1]], color="#cbd5e1", lw=0.45, alpha=0.55, zorder=1)
    hz, pz, ez = res_pt["hz"], res_pt["pz"], res_pt["ez"]
    ax.scatter(pos[hz, 0], pos[hz, 1], s=24, color="#60a5fa", edgecolor="#1e3a8a", lw=0.4, label="HZ (healthy)", zorder=2)
    # Draw outer ground-truth triangles/rings larger than power discs so truth stays visible
    ax.scatter(
        pos[pz, 0], pos[pz, 1], s=260, marker="^", facecolors="none",
        edgecolor="#d97706", linewidths=1.8, label="PZ (ground truth)", zorder=4,
    )
    ax.scatter(
        pos[ez, 0], pos[ez, 1], s=320, marker="o", facecolors="none",
        edgecolor="#dc2626", linewidths=2.2, label="EZ (ground truth)", zorder=6,
    )
    sc = ax.scatter(
        pos[res_pt["picks"], 0], pos[res_pt["picks"], 1],
        s=105, c=res_pt["ch_power"], cmap="turbo", edgecolor="#0f172a",
        linewidths=0.6, vmin=0, vmax=1, zorder=5, label="SEEG contacts (color=power)",
    )
    plt.colorbar(sc, ax=ax, fraction=0.042, pad=0.02, label="Norm. log SEEG power")
    ax.set_title("A. Virtual Patient Network & Bipolar SEEG Power", fontsize=10, fontweight="bold")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.legend(
        fontsize=7.1, loc="upper center", bbox_to_anchor=(0.5, -0.17),
        ncol=2, frameon=True, markerscale=0.72,
    )
    ax.set_aspect("equal", adjustable="datalim")


def _plot_seeg_panel(ax, res_pt: dict) -> None:
    """Stacked synthetic bipolar SEEG time series showing a single seizure cycle."""
    t = res_pt["time_s"]
    seeg = res_pt["seeg"]
    scale = np.percentile(np.abs(seeg), 99) + 1e-6
    n_ch = seeg.shape[1]
    palette = {"EZ": "#b91c1c", "PZ": "#d97706", "HZ": "#2563eb"}
    yticks = []
    for i in range(n_ch):
        offset = (n_ch - 1 - i) * 1.45
        grp = res_pt["ch_groups"][i]
        ax.plot(t, seeg[:, i] / scale + offset, color=palette[grp], lw=0.65)
        yticks.append(offset)
    ax.set_yticks(yticks)
    ax.set_yticklabels(res_pt["ch_names"], fontsize=7.5)
    # Detect seizure onset/offset using 2–40 Hz Hilbert envelope across EZ SEEG contacts
    ez_ch = np.where(res_pt["ch_groups"] == "EZ")[0]
    t_on, t_off = _detect_seeg_onset_offset(t, seeg, ez_ch)
    if t_on is not None:
        ax.axvline(
            min(t[-1] - 0.10, t_on), color="#dc2626", ls="--", lw=1.1, alpha=0.85,
            label="Onset" if t_off is None else "Onset / offset",
        )
    if t_off is not None:
        ax.axvline(min(t[-1] - 0.05, t_off), color="#dc2626", ls="--", lw=1.1, alpha=0.85)
    elif t_on is not None:
        ax.text(
            0.99, 0.03, f"Offset >{t[-1]:.1f} s (censored)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.0, color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fca5a5", alpha=0.88),
        )
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("Time (s)")
    ax.set_title(f"B. Bipolar SEEG — {res_pt['name']} (6D Epileptor, 12 s)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)
    ax.grid(axis="x", alpha=0.25)


def _plot_sweep_panel(ax, sweep_res: dict) -> None:
    """Heatmap of PZ seizure recruitment across ``(x0_EZ, x0_PZ)`` on Vulkan."""
    # Plot continuous PZ peak-to-peak ictal amplitude across (x0_EZ, x0_PZ)
    im = ax.imshow(
        sweep_res["pz_peak_amp"],
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[
            sweep_res["x0_pz"][0], sweep_res["x0_pz"][-1],
            sweep_res["x0_ez"][0], sweep_res["x0_ez"][-1],
        ],
    )
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02, label="Mean PZ peak-to-peak $x_1$")
    speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
    badge = f"{sweep_res['device_used']}: {sweep_res['gpu_s']:.2f}s vs CPU {sweep_res['cpu_s']:.2f}s ({speedup:.1f}×)"
    ax.text(
        0.02, 0.96, badge, transform=ax.transAxes, va="top", fontsize=7.5,
        color="white", bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", alpha=0.82),
    )
    ax.set_xlabel("PZ excitability $x_{0,\\mathrm{PZ}}$")
    ax.set_ylabel("EZ excitability $x_{0,\\mathrm{EZ}}$")
    ax.set_title("C. Vulkan vs. CPU Sweep: PZ Seizure Amplitude (6 s)", fontsize=9.8, fontweight="bold")


def _plot_cohort_panel(ax, cohort_res: dict) -> None:
    """Grouped bar chart: 30-patient virtual cohort vs random EZ surrogate null."""
    metrics = ["Precision", "Recall", "F1 Score"]
    vep_means = [cohort_res["precision"].mean(), cohort_res["recall"].mean(), cohort_res["f1"].mean()]
    vep_stds = [cohort_res["precision"].std(), cohort_res["recall"].std(), cohort_res["f1"].std()]
    sur_means = [cohort_res["sur_precision"].mean(), cohort_res["sur_recall"].mean(), cohort_res["sur_f1"].mean()]
    sur_stds = [cohort_res["sur_precision"].std(), cohort_res["sur_recall"].std(), cohort_res["sur_f1"].std()]
    x = np.arange(len(metrics))
    w = 0.34
    ax.bar(x - w / 2, vep_means, width=w, yerr=vep_stds, capsize=3, color="#0f766e", label="VEP Cohort (N=30)")
    ax.bar(x + w / 2, sur_means, width=w, yerr=sur_stds, capsize=3, color="#94a3b8", label="Surrogate Null (random EZ)")
    for i, m in enumerate(vep_means):
        ax.text(x[i] - w / 2, min(1.06, m + vep_stds[i] + 0.03), f"{m:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("Top-k Source Separability (P ≡ R ≡ F1)")
    ax.set_title(
        f"D. Forward EZ Separability (EZ/HZ $(x_1+1.5)^+$ = {cohort_res['ez_hz_ratio'].mean():.1f}×)",
        fontsize=9.6, fontweight="bold",
    )
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)


def plot_main_figure(data: dict, res_pt: dict, sweep_res: dict, cohort_res: dict, save_path: str = OUT_FIG_PATH):
    """Assemble and save the 4-panel Dollomaja et al. (2025) reproduction figure."""
    fig = plt.figure(figsize=(13.5, 9.2))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.28)
    _plot_connectome_panel(fig.add_subplot(gs[0, 0]), data, res_pt)
    _plot_seeg_panel(fig.add_subplot(gs[0, 1]), res_pt)
    _plot_sweep_panel(fig.add_subplot(gs[1, 0]), sweep_res)
    _plot_cohort_panel(fig.add_subplot(gs[1, 1]), cohort_res)
    fig.suptitle(
        "Dollomaja et al. (2025) Reproduction — Virtual Epilepsy Patient Cohort (TVB Epileptor + mosaic)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def plot_paired_comparison(repro_path: str = OUT_FIG_PATH, repro_fig=None):
    """Pair original CC-BY Fig. 2 alongside our TVB reproduction without double suptitles."""
    ref_path = next((p for p in REF_FIG_CANDIDATES if os.path.exists(p)), None)
    if ref_path is None:
        raise FileNotFoundError("Reference figure Dollomaja_2025_ref_fig.jpg not found.")
    if repro_fig is not None and not hasattr(repro_fig.canvas, "buffer_rgba"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(repro_fig)
    return compose_paired_figure(
        ref_path,
        repro_fig if repro_fig is not None else repro_path,
        ref_title=(
            "Original Manuscript — Fig. 2 (Dollomaja et al., 2025, CC-BY 4.0)\n"
            "PLOS Comput Biol 21(4):e1012911 | Empirical & Simulated SEEG"
        ),
        repro_title=(
            "This TVB Reproduction (Template 76-Region Proxy)\n"
            "6D Epileptor Bipolar SEEG + Epileptor2D Sweep + N=30 Cohort"
        ),
        layout="horizontal",
        figsize=(16.0, 6.4),
    )
