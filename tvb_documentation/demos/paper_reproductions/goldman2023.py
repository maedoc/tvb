# -*- coding: utf-8 -*-
"""Helpers for reproducing Goldman et al. (2023), Front Comput Neurosci 16:1058957."""

from __future__ import annotations

import os
import pathlib
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import scipy.signal as sp_sig
import tvb_data
from scipy.stats import pearsonr
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator

from paper_reproductions.data_utils import compose_paired_figure, compute_pcist_comolatti


def load_connectome_and_eeg() -> Dict[str, object]:
    """Load bundled TVB connectivity_76.zip and region-aggregated 62-channel EEG leadfield."""
    conn = Connectivity.from_file("connectivity_76.zip")
    conn.weights = 0.5 * (conn.weights + conn.weights.T)
    np.fill_diagonal(conn.weights, 0.0)
    conn.weights /= float(conn.weights.sum(axis=1).max())
    conn.speed = np.array([4.0])
    conn.configure()

    td = os.path.dirname(tvb_data.__file__)
    rm_path = os.path.join(td, "regionMapping", "regionMapping_16k_76.txt")
    rm = np.loadtxt(rm_path, dtype=int)
    proj_path = os.path.join(td, "projectionMatrix", "projection_eeg_62_surface_16k.mat")
    gain_surf = sio.loadmat(proj_path)["ProjectionMatrix"].astype(np.float64)

    n_ch = gain_surf.shape[0]
    n_reg = conn.number_of_regions
    gain_reg = np.zeros((n_ch, n_reg), dtype=np.float64)
    for r in range(n_reg):
        mask = rm == r
        if mask.any():
            gain_reg[:, r] = gain_surf[:, mask].mean(axis=1)

    # Select true right premotor cortex ROI (rPMCDL preferred in connectivity_76).
    labels_l = [str(x).lower() for x in conn.region_labels]
    pmc_cands = [i for i, lbl in enumerate(labels_l) if lbl == "rpmcdl"]
    if not pmc_cands:
        pmc_cands = [i for i, lbl in enumerate(labels_l) if lbl.startswith("rpmc")]
    stim_roi = int(pmc_cands[0]) if pmc_cands else int(np.argmax(conn.centres[:, 0]))

    # Distance matrix for FC/PLI vs distance analysis (Goldman Fig. 5).
    centres = conn.centres
    d_mat = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)

    return {
        "conn": conn,
        "gain_reg": gain_reg,
        "region_map": rm,
        "stim_roi": stim_roi,
        "stim_label": str(conn.region_labels[stim_roi]),
        "d_mat": d_mat,
    }


def build_adex_model(b_e: float, e_l_e: float = -63.0) -> models.ZerlautAdaptationSecondOrder:
    """Instantiate TVB ZerlautAdaptationSecondOrder with Goldman et al. (2023) parameters."""
    return models.ZerlautAdaptationSecondOrder(
        E_L_e=np.array([e_l_e]),
        E_L_i=np.array([-65.0]),
        a_e=np.array([0.0]),
        b_e=np.array([b_e]),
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


def _pli_matrix(sig: np.ndarray) -> np.ndarray:
    """Compute Phase-Lag Index (PLI) matrix across channels."""
    z = sp_sig.hilbert(sig - sig.mean(axis=0, keepdims=True), axis=0)
    phase = np.angle(z)
    n = sig.shape[1]
    pli = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        diff = phase[:, i : i + 1] - phase[:, i + 1 :]
        vals = np.abs(np.mean(np.sign(np.sin(diff)), axis=0))
        pli[i, i + 1 :] = vals
        pli[i + 1 :, i] = vals
    return pli


def run_spontaneous_wake_vs_sleep(env: Dict[str, object], coupling_a: float = 0.010) -> Dict[str, object]:
    """Simulate spontaneous AdEx dynamics (14 s, 2 s burn-in) across b_e = 0, 20, 40, 60 pA."""
    conn = env["conn"]
    n_reg = conn.number_of_regions
    b_values = (0.0, 20.0, 40.0, 60.0)
    traces: Dict[float, Dict[str, np.ndarray]] = {}
    psds: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    fc_stats: Dict[float, Dict[str, object]] = {}
    d_iu = env["d_mat"][np.triu_indices(n_reg, k=1)]

    for be in b_values:
        mod = build_adex_model(b_e=be)
        mod.variables_of_interest = ("E", "I", "W_e")
        nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        sim = simulator.Simulator(
            model=mod,
            connectivity=conn,
            coupling=coupling.Scaling(a=np.array([coupling_a])),
            integrator=integrators.HeunStochastic(
                dt=0.25, noise=noise.Additive(nsig=nsig, noise_seed=42 + int(be))
            ),
            monitors=(monitors.TemporalAverage(period=2.0),),
            initial_conditions=np.zeros((1, 8, n_reg, 1)),
            backend="cpp",
        )
        sim.configure()
        [(t, y)] = sim.run(simulation_length=14_000.0)
        keep = t >= 2_000.0
        t_s = (t[keep] - 2_000.0) * 1e-3
        e_hz = y[keep, 0, :, 0] * 1e3
        i_hz = y[keep, 1, :, 0] * 1e3
        w_pa = y[keep, 2, :, 0]
        traces[be] = {"t_s": t_s, "E": e_hz, "I": i_hz, "W": w_pa}

        freqs, pxx = sp_sig.welch(e_hz, fs=500.0, nperseg=min(2048, len(t_s)), axis=0)
        psds[be] = (freqs, pxx.mean(axis=1))

        fc = np.corrcoef(e_hz.T)
        fc = np.nan_to_num(fc, nan=0.0)
        np.fill_diagonal(fc, 0.0)
        pli = _pli_matrix(e_hz)
        iu = np.triu_indices(n_reg, k=1)
        fc_stats[be] = {
            "fc": fc,
            "pli": pli,
            "fc_dist_r": float(pearsonr(fc[iu], d_iu).statistic),
            "fc_mean": float(np.mean(fc[iu])),
            "fc_sd": float(np.std(fc[iu])),
            "pli_mean": float(np.mean(pli[iu])),
        }

    return {"b_values": b_values, "traces": traces, "psds": psds, "fc_stats": fc_stats, "coupling_a": coupling_a}


def _simulate_evoked_trial(
    env: Dict[str, object], b_e: float, amp: float, trial_idx: int, coupling_a: float = 0.010
) -> Dict[str, object]:
    """Run one PulseTrain cortical stimulation trial with average-referenced 62-ch EEG leadfield."""
    conn = env["conn"]
    n_reg = conn.number_of_regions
    stim_w = np.zeros(n_reg, dtype=np.float64)
    stim_w[env["stim_roi"]] = amp
    temporal = PulseTrain(parameters={"T": 5_000.0, "tau": 8.0, "onset": 1_000.0, "amp": 1.0})
    stim = StimuliRegion(temporal=temporal, connectivity=conn, weight=stim_w)

    mod = build_adex_model(b_e=b_e)
    nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    seed = 1000 + int(b_e) * 10 + trial_idx
    rng = np.random.default_rng(seed)
    ic = np.zeros((1, 8, n_reg, 1), dtype=np.float64)
    ic[0, 5, :, 0] = rng.uniform(0.0, 20.0 if b_e > 0 else 0.5, size=n_reg)
    ic[0, 7, :, 0] = rng.normal(0.0, 0.25, size=n_reg)

    sim = simulator.Simulator(
        model=mod,
        connectivity=conn,
        coupling=coupling.Scaling(a=np.array([coupling_a])),
        integrator=integrators.HeunStochastic(
            dt=0.25, noise=noise.Additive(nsig=nsig, noise_seed=seed)
        ),
        stimulus=stim,
        monitors=(monitors.TemporalAverage(period=4.0),),
        initial_conditions=ic,
        backend="cpp",
    )
    sim.configure()
    [(t, y_tavg)] = sim.run(simulation_length=1_550.0)
    keep = t >= 400.0
    t_ms = t[keep] - 400.0  # stim onset at 600 ms
    e_hz = y_tavg[keep, 0, :, 0] * 1e3
    eeg = e_hz @ env["gain_reg"].T
    eeg -= eeg.mean(axis=1, keepdims=True)  # average reference
    return {"t_ms": t_ms, "E": e_hz, "eeg": eeg}


def _ignition_latencies(t_ms: np.ndarray, e_hz: np.ndarray, onset_ms: float = 600.0) -> np.ndarray:
    """Compute per-region ignition latency (first crossing > 1.8 SD above baseline)."""
    base = t_ms < onset_ms
    resp = (t_ms >= onset_ms) & (t_ms <= onset_ms + 300.0)
    mu = e_hz[base].mean(axis=0)
    sd = np.maximum(e_hz[base].std(axis=0), 0.25)
    thr = mu + 1.8 * sd
    lats = np.full(e_hz.shape[1], np.nan, dtype=np.float64)
    t_r = t_ms[resp] - onset_ms
    e_r = e_hz[resp]
    for r in range(e_hz.shape[1]):
        hits = np.where(e_r[:, r] > thr[r])[0]
        if len(hits) > 0:
            lats[r] = float(t_r[hits[0]])
    return lats


def run_perturbation_and_pcist(env: Dict[str, object], n_trials: int = 8) -> Dict[str, object]:
    """Run PulseTrain rPMCDL stimulation across b_e = [0, 20, 40, 60] pA with Comolatti PCIst."""
    b_values = (0.0, 20.0, 40.0, 60.0)
    amps = {"low": 0.0003, "mid": 0.0006, "high": 0.0009}
    pci_results: Dict[str, Dict[float, List[float]]] = {k: {} for k in amps}
    pci_avg: Dict[str, Dict[float, float]] = {k: {} for k in amps}
    evoked_stats: Dict[float, Dict[str, np.ndarray]] = {}
    ign_maps: Dict[float, np.ndarray] = {}
    onset_ms = 600.0

    for label, amp in amps.items():
        n_tr = n_trials if label == "mid" else max(4, n_trials // 2)
        for be in b_values:
            trials = [_simulate_evoked_trial(env, b_e=be, amp=amp, trial_idx=ti) for ti in range(n_tr)]
            t_ms = trials[0]["t_ms"]
            base_mask = t_ms < onset_ms
            resp_mask = (t_ms >= onset_ms) & (t_ms <= onset_ms + 450.0)

            eeg_stack = np.stack([tr["eeg"] for tr in trials], axis=0)
            pci_avg[label][be] = compute_pcist_comolatti(
                eeg_stack.mean(axis=0), base_mask, resp_mask, n_steps=24
            )
            pci_results[label][be] = [
                compute_pcist_comolatti(tr["eeg"], base_mask, resp_mask, n_steps=24) for tr in trials
            ]

            if label == "mid":
                e_stack = np.stack([tr["E"] for tr in trials], axis=0)
                roi = env["stim_roi"]
                evoked_stats[be] = {
                    "t_ms": t_ms,
                    "mean_all": e_stack.mean(axis=2).mean(axis=0),
                    "sd_all": e_stack.mean(axis=2).std(axis=0),
                    "mean_roi": e_stack[:, :, roi].mean(axis=0),
                    "sd_roi": e_stack[:, :, roi].std(axis=0),
                }
                ign_maps[be] = _ignition_latencies(t_ms, e_stack.mean(axis=0), onset_ms=onset_ms)

    return {
        "b_values": b_values,
        "amps": amps,
        "onset_ms": onset_ms,
        "n_trials_mid": n_trials,
        "pci_results": pci_results,
        "pci_avg": pci_avg,
        "evoked_stats": evoked_stats,
        "ign_maps": ign_maps,
    }


def plot_spontaneous_dynamics(spont: Dict[str, object]) -> plt.Figure:
    """Plot Goldman Fig. 3-4 style wake vs sleep firing rates, adaptation, PSD, and FC."""
    fig = plt.figure(figsize=(15.4, 7.0))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.58, left=0.05, right=0.97)

    for row, (be, title) in enumerate([(0.0, "Wake-like (b_e = 0 pA)"), (60.0, "SWS-like (b_e = 60 pA)")]):
        tr = spont["traces"][be]
        ax_r = fig.add_subplot(gs[row, 0:2])
        ax_r.plot(tr["t_s"], tr["I"][:, :8], color="#d62728", lw=0.6, alpha=0.5)
        ax_r.plot(tr["t_s"], tr["E"][:, :8], color="#1f77b4", lw=0.7, alpha=0.75)
        ax_r.set(ylabel=r"$\nu_{e,i}$ (Hz)", title=title, xlabel="Time (s)" if row == 1 else "")
        ax_r.set_ylim(-0.5, 32)
        ax_r_w = ax_r.twinx()
        ax_r_w.plot(tr["t_s"], tr["W"][:, 0], color="#ff7f0e", lw=1.2, alpha=0.9)
        ax_r_w.set_ylabel("W (pA)", color="#ff7f0e", fontsize=8)
        ax_r_w.set_ylim(-1, 80)
        ax_r.grid(alpha=0.22)
        if row == 0:
            handles = [
                plt.Line2D([0], [0], color="#1f77b4", lw=1.6, label="E rate (Hz)"),
                plt.Line2D([0], [0], color="#d62728", lw=1.4, label="I rate (Hz)"),
                plt.Line2D([0], [0], color="#ff7f0e", lw=1.6, label="W_e (pA)"),
            ]
            ax_r.legend(handles=handles, loc="upper right", fontsize=7.5, ncol=3, frameon=True, framealpha=0.88)

        ax_fc = fig.add_subplot(gs[row, 2])
        fc = spont["fc_stats"][be]["fc"]
        im = ax_fc.imshow(fc, cmap="RdBu_r", vmin=-0.4, vmax=0.4)
        ax_fc.set(
            title=f"FC (SD={spont['fc_stats'][be]['fc_sd']:.2f})",
            xlabel="Region" if row == 1 else "",
            ylabel="Region",
        )
        fig.colorbar(im, ax=ax_fc, fraction=0.046, pad=0.03)

    ax_psd = fig.add_subplot(gs[:, 3])
    cmap = plt.cm.viridis(np.linspace(0.05, 0.92, len(spont["b_values"])))
    for col, be in zip(cmap, spont["b_values"]):
        f, p = spont["psds"][be]
        ax_psd.loglog(f[1:], p[1:], color=col, lw=1.8, label=f"b_e={be:.0f} pA")
    ax_psd.set(
        xlabel="Frequency (Hz)",
        ylabel=r"Power (Hz$^2$/Hz)",
        title="PSD shift (Wake → SWS, nperseg=2048)",
        xlim=(0.24, 200),
    )
    ax_psd.legend(fontsize=8, frameon=False)
    ax_psd.grid(alpha=0.25, which="both")

    fig.suptitle(
        f"Goldman et al. (2023) — Spontaneous TVB-AdEx Wake vs. SWS (G={spont['coupling_a']:.3f}, 12 s window)",
        fontsize=11,
        y=0.98,
    )
    return fig


def _plot_axial_ignition(
    ax: plt.Axes,
    fig: plt.Figure,
    centres: np.ndarray,
    lats: np.ndarray,
    stim_roi: int,
    title: str,
) -> None:
    """Plot axial cortical ignition map with explicit A/P & L/R orientation labels."""
    ax.scatter(centres[:, 0], centres[:, 1], c="#e6e6e6", s=60, edgecolor="#bbbbbb", lw=0.5)
    valid = np.isfinite(lats)
    if valid.any():
        sc = ax.scatter(
            centres[valid, 0], centres[valid, 1], c=lats[valid], s=88,
            cmap="plasma_r", vmin=0, vmax=280, edgecolor="black", lw=0.4,
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("ms", fontsize=7.5)
    ax.scatter(centres[stim_roi, 0], centres[stim_roi, 1], marker="*", s=165, color="lime", edgecolor="black", lw=0.6)
    ax.set(title=title, xlabel="P ← x (mm) → A", ylabel="R ← y (mm) → L")
    ax.set_aspect("equal")


def plot_evoked_and_pcist(env: Dict[str, object], pert: Dict[str, object]) -> plt.Figure:
    """Plot Goldman Fig. 7 style evoked responses (mean ± SD), ignition maps, and Comolatti PCIst."""
    fig = plt.figure(figsize=(15.0, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.46, wspace=0.48, left=0.06, right=0.96)
    onset_s = pert["onset_ms"] * 1e-3

    # Top-left: wake vs sleep evoked rPMCDL & cortical mean ± SD across trials.
    ax_ev = fig.add_subplot(gs[0, 0])
    for be, col, lbl in [(0.0, "#1f77b4", "Wake (0 pA)"), (60.0, "#d62728", "SWS (60 pA)")]:
        st = pert["evoked_stats"][be]
        t_s = st["t_ms"] * 1e-3
        ax_ev.plot(t_s, st["mean_roi"], color=col, lw=1.6, label=f"{lbl} rPMCDL")
        ax_ev.fill_between(t_s, st["mean_roi"] - st["sd_roi"], st["mean_roi"] + st["sd_roi"], color=col, alpha=0.22)
    ax_ev.axvline(onset_s, ls="--", color="0.3", lw=1.0, label="Stim onset")
    ax_ev.set(
        xlabel="Time (s)", ylabel="rPMCDL E rate (Hz)",
        title=f"Evoked response ({pert['n_trials_mid']} trials, mean ± SD)",
        xlim=(onset_s - 0.15, onset_s + 0.55),
    )
    ax_ev.legend(fontsize=6.8, frameon=False, loc="upper right")
    ax_ev.grid(alpha=0.25)

    centres = env["conn"].centres
    for col_i, (be, lbl) in enumerate([(0.0, "Wake"), (60.0, "SWS")], start=1):
        ax = fig.add_subplot(gs[0, col_i])
        n_ign = int(np.isfinite(pert["ign_maps"][be]).sum())
        _plot_axial_ignition(
            ax, fig, centres, pert["ign_maps"][be], env["stim_roi"],
            f"{lbl} ignition ({n_ign}/{len(centres)} ROIs)",
        )

    for col_i, (key, ttl) in enumerate(
        [("low", "Amp = 0.0003 kHz/ms"), ("mid", "Amp = 0.0006 kHz/ms"), ("high", "Amp = 0.0009 kHz/ms")]
    ):
        ax = fig.add_subplot(gs[1, col_i])
        data_list = [pert["pci_results"][key][be] for be in pert["b_values"]]
        ax.boxplot(data_list, tick_labels=[f"{int(b)}" for b in pert["b_values"]])
        avg_pts = [pert["pci_avg"][key][be] for be in pert["b_values"]]
        ax.plot(np.arange(1, len(avg_pts) + 1), avg_pts, "D-", color="#d62728", ms=4.5, lw=1.2, label="Trial-avg PCIst")
        ax.set(xlabel="Adaptation b_e (pA)", ylabel="Comolatti PCIst", title=ttl)
        if col_i == 0:
            ax.legend(fontsize=7.0, frameon=False)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Evoked Wave Propagation (PulseTrain τ=8 ms + 62-ch Average-Ref EEG Leadfield) & Comolatti PCIst",
        fontsize=11,
        y=0.98,
    )
    return fig


def plot_paired_comparison(
    ref_path: pathlib.Path, env: Dict[str, object], pert: Dict[str, object]
) -> plt.Figure:
    """Gast-style paired comparison: published Frontiers Fig. 7 (top) vs TVB reproduction (bottom)."""
    repro_fig = plt.figure(figsize=(13.0, 4.1))
    sub = repro_fig.add_gridspec(1, 3, wspace=0.52, left=0.06, right=0.96, bottom=0.16, top=0.86)
    onset_s = pert["onset_ms"] * 1e-3

    ax_ev = repro_fig.add_subplot(sub[0])
    for be, col, lbl in [(0.0, "#1f77b4", "Wake (0 pA)"), (60.0, "#d62728", "SWS (60 pA)")]:
        st = pert["evoked_stats"][be]
        t_s = st["t_ms"] * 1e-3
        ax_ev.plot(t_s, st["mean_roi"], color=col, lw=1.5, label=lbl)
        ax_ev.fill_between(t_s, st["mean_roi"] - st["sd_roi"], st["mean_roi"] + st["sd_roi"], color=col, alpha=0.22)
    ax_ev.axvline(onset_s, ls="--", color="0.3", lw=0.9)
    ax_ev.set(
        xlabel="Time (s)", ylabel="rPMCDL E rate (Hz)", title="TVB evoked response",
        xlim=(onset_s - 0.15, onset_s + 0.55),
    )
    ax_ev.legend(fontsize=7.3, frameon=False)
    ax_ev.grid(alpha=0.25)

    centres = env["conn"].centres
    ax_map = repro_fig.add_subplot(sub[1])
    n_ign = int(np.isfinite(pert["ign_maps"][0.0]).sum())
    _plot_axial_ignition(
        ax_map, repro_fig, centres, pert["ign_maps"][0.0], env["stim_roi"],
        f"Wake ignition ({n_ign} ROIs)",
    )

    ax_pci = repro_fig.add_subplot(sub[2])
    data_list = [pert["pci_results"]["mid"][be] for be in pert["b_values"]]
    ax_pci.boxplot(data_list, tick_labels=[f"{int(b)}" for b in pert["b_values"]])
    avg_pts = [pert["pci_avg"]["mid"][be] for be in pert["b_values"]]
    ax_pci.plot(np.arange(1, len(avg_pts) + 1), avg_pts, "D-", color="#d62728", ms=4.5, lw=1.2)
    ax_pci.set(xlabel="Adaptation b_e (pA)", ylabel="Comolatti PCIst", title="PCIst vs adaptation")
    ax_pci.grid(axis="y", alpha=0.25)

    paired = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Goldman et al. (2023), Front. Comput. Neurosci. Fig. 7 (CC-BY 4.0) — Evoked response & PCI",
        repro_title="TVB Reproduction — rPMCDL Evoked Wave, Ignition Map & Comolatti PCIst",
        layout="vertical",
        figsize=(12.6, 9.8),
    )
    plt.close(repro_fig)
    return paired
