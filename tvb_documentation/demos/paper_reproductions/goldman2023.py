# -*- coding: utf-8 -*-
"""Helpers for reproducing Goldman et al. (2023), Front Comput Neurosci 16:1058957."""

from __future__ import annotations

import os
import pathlib
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import scipy.signal as sp_sig
import tvb_data
from scipy.stats import pearsonr
from tvb.analyzers import complexity as tvb_comp
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import notebook as nb

from paper_reproductions.data_utils import compose_paired_figure
from paper_reproductions.gaglioti2024 import compute_casali_pci
from paper_reproductions.sacha2025 import P_E_DEFAULT, P_I_DEFAULT

DEFAULT_COUPLING_A = 0.080  # PFP-free col-sum norm working point with Sacha P_e/P_i and E_L_e=-64 mV
DEFAULT_E_L_E = -64.0
PFP_THRESHOLD_HZ = 150.0


def load_connectome_and_eeg() -> Dict[str, object]:
    """Load bundled TVB connectivity_76.zip (col-sum norm) and 62-channel EEG leadfield."""
    conn = Connectivity.from_file("connectivity_76.zip")
    w = 0.5 * (conn.weights + conn.weights.T)
    np.fill_diagonal(w, 0.0)
    col_sums = w.sum(axis=0, keepdims=True)
    conn.weights = np.divide(w, col_sums, out=np.zeros_like(w), where=col_sums > 0)
    conn.speed = np.array([4.0])
    conn.configure()
    conn.set_idelays(0.25)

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
            gain_reg[:, r] = gain_surf[:, mask].sum(axis=1)

    labels_l = [str(x).lower() for x in conn.region_labels]
    pmc_cands = [i for i, lbl in enumerate(labels_l) if lbl == "rpmcdl"]
    if not pmc_cands:
        pmc_cands = [i for i, lbl in enumerate(labels_l) if lbl.startswith("rpmc")]
    stim_roi = int(pmc_cands[0]) if pmc_cands else int(np.argmax(conn.centres[:, 0]))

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


def build_adex_model(b_e: float, e_l_e: float = DEFAULT_E_L_E) -> models.ZerlautAdaptationSecondOrder:
    """Instantiate TVB ZerlautAdaptationSecondOrder with explicit ``P_e``/``P_i`` from ``parameter_M_Berlin_new.py``."""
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
        P_e=P_E_DEFAULT.copy(),
        P_i=P_I_DEFAULT.copy(),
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


def run_working_point_sweep(
    env: Dict[str, object],
    b_vals: np.ndarray | None = None,
    g_vals: np.ndarray | None = None,
    device: str = "cpu-openmp",
) -> Dict[str, object]:
    """Quick 2D ``(b_e, G)`` working-point sweep confirming PFP-free regime via ``nb.sweep``."""
    conn = env["conn"]
    if b_vals is None:
        b_vals = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
    if g_vals is None:
        g_vals = np.linspace(0.04, 0.18, 8, dtype=np.float64)
    mod = build_adex_model(b_e=0.0)
    nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    sim = simulator.Simulator(
        model=mod,
        connectivity=conn,
        coupling=coupling.Scaling(a=np.array([DEFAULT_COUPLING_A])),
        integrator=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=nsig)),
        monitors=(monitors.TemporalAverage(period=5.0),),
    ).configure()
    x0 = np.zeros((8, conn.number_of_regions, 1), dtype=np.float32)
    res = nb.sweep(
        sim,
        simulation_length=1_500.0,
        burn_in_ms=500.0,
        monitor_period_ms=5.0,
        initial_states=[x0],
        grid=True,
        device=device,
        retain_traces=False,
        features=("mean", "std", "max"),
        seed=2023,
        params={"model.b_e": b_vals, "coupling.a": g_vals},
    )
    return {
        "b_vals": b_vals,
        "g_vals": g_vals,
        "mean_hz": np.asarray(res.grid_view("mean"), dtype=np.float64).mean(axis=-1) * 1e3,
        "std_hz": np.asarray(res.grid_view("std"), dtype=np.float64).mean(axis=-1) * 1e3,
        "max_hz": np.asarray(res.grid_view("max"), dtype=np.float64).max(axis=-1) * 1e3,
        "device_used": str(res.device_used),
        "elapsed_s": float(res.elapsed_seconds),
    }


def run_spontaneous_wake_vs_sleep(
    env: Dict[str, object], coupling_a: float = DEFAULT_COUPLING_A
) -> Dict[str, object]:
    """Simulate spontaneous AdEx dynamics (14 s, 2 s burn-in) across b_e = 0, 20, 40, 60 pA."""
    conn = env["conn"]
    n_reg = conn.number_of_regions
    b_values = (0.0, 20.0, 40.0, 60.0)
    traces: Dict[float, Dict[str, np.ndarray]] = {}
    psds: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    fc_stats: Dict[float, Dict[str, object]] = {}
    d_iu = env["d_mat"][np.triu_indices(n_reg, k=1)]

    # Recompute idelays for dt=0.25 ms because an earlier dt=0.5 ms sweep mutates conn.horizon.
    conn.set_idelays(0.25)
    h_len = int(conn.horizon)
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
            initial_conditions=np.zeros((h_len, 8, n_reg, 1), dtype=np.float64),
            monitors=(monitors.TemporalAverage(period=2.0),),
            backend="cpp",
        ).configure()
        [(t, y)] = sim.run(simulation_length=14_000.0)
        keep = t >= 2_000.0
        t_s = (t[keep] - 2_000.0) * 1e-3
        e_hz = y[keep, 0, :, 0] * 1e3
        i_hz = y[keep, 1, :, 0] * 1e3
        w_pa = y[keep, 2, :, 0]
        traces[be] = {"t_s": t_s, "E": e_hz, "I": i_hz, "W": w_pa}

        freqs, pxx = sp_sig.welch(e_hz, fs=500.0, nperseg=min(2048, len(t_s)), axis=0)
        psds[be] = (freqs, pxx.mean(axis=1))

        fc = np.nan_to_num(np.corrcoef(e_hz.T), nan=0.0)
        np.fill_diagonal(fc, 0.0)
        fc_i = np.nan_to_num(np.corrcoef(i_hz.T), nan=0.0)
        np.fill_diagonal(fc_i, 0.0)
        pli = _pli_matrix(e_hz)
        iu = np.triu_indices(n_reg, k=1)
        fc_stats[be] = {
            "fc": fc,
            "pli": pli,
            "fc_dist_r": float(pearsonr(fc[iu], d_iu).statistic),
            "fc_mean": float(np.mean(fc[iu])),
            "fc_sd": float(np.std(fc[iu])),
            "fc_ii_mean": float(np.mean(fc_i[iu])),
            "pli_mean": float(np.mean(pli[iu])),
        }

    f0, p0 = psds[0.0]
    _, p60 = psds[60.0]
    sw_band = (f0 >= 1.0) & (f0 <= 3.0)
    sw_psd_ratio = float(p60[sw_band].mean() / max(p0[sw_band].mean(), 1e-18))

    return {
        "b_values": b_values,
        "traces": traces,
        "psds": psds,
        "fc_stats": fc_stats,
        "coupling_a": coupling_a,
        "sw_psd_ratio_60_vs_0": sw_psd_ratio,
    }


def _simulate_evoked_trial(
    env: Dict[str, object],
    b_e: float,
    amp: float,
    trial_idx: int,
    coupling_a: float = DEFAULT_COUPLING_A,
) -> Dict[str, object]:
    """Run one PulseTrain cortical stimulation trial with average-referenced 62-ch EEG leadfield."""
    conn = env["conn"]
    n_reg = conn.number_of_regions
    stim = None
    if amp > 0.0:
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

    # Recompute idelays for dt=0.25 ms because an earlier dt=0.5 ms sweep mutates conn.horizon.
    conn.set_idelays(0.25)
    h_len = int(conn.horizon)
    sim = simulator.Simulator(
        model=mod,
        connectivity=conn,
        coupling=coupling.Scaling(a=np.array([coupling_a])),
        integrator=integrators.HeunStochastic(
            dt=0.25, noise=noise.Additive(nsig=nsig, noise_seed=seed)
        ),
        stimulus=stim,
        initial_conditions=np.broadcast_to(ic, (h_len, 8, n_reg, 1)).copy(),
        monitors=(monitors.TemporalAverage(period=4.0),),
        backend="cpp",
    ).configure()
    [(t, y_tavg)] = sim.run(simulation_length=1_550.0)
    keep = t >= 400.0
    t_ms = t[keep] - 400.0  # stim onset at 600 ms
    e_hz = y_tavg[keep, 0, :, 0] * 1e3
    eeg = e_hz @ env["gain_reg"].T
    eeg -= eeg.mean(axis=1, keepdims=True)
    return {
        "t_ms": t_ms,
        "E": e_hz,
        "eeg": eeg,
        "is_pfp": bool(np.max(e_hz) > PFP_THRESHOLD_HZ or not np.isfinite(e_hz).all()),
    }


def _ignition_latencies(
    t_ms: np.ndarray,
    e_evoked: np.ndarray,
    e_unstim: np.ndarray,
    onset_ms: float = 600.0,
    z_thr: float = 4.0,
    min_hz: float = 0.05,
) -> np.ndarray:
    """Per-region causal ignition latency vs. matched-seed baseline (|ΔE| > max(z_thr * pre_stim_sd, min_hz))."""
    base = t_ms < onset_ms
    resp = (t_ms >= onset_ms) & (t_ms <= onset_ms + 300.0)
    pre_sd = np.std(e_unstim[base], axis=0) if np.any(base) else np.zeros(e_evoked.shape[1], dtype=np.float64)
    thr = np.maximum(float(z_thr) * pre_sd, float(min_hz))
    diff = np.abs(e_evoked - e_unstim)
    lats = np.full(e_evoked.shape[1], np.nan, dtype=np.float64)
    t_r = t_ms[resp] - onset_ms
    d_r = diff[resp]
    for r in range(e_evoked.shape[1]):
        hits = np.where(d_r[:, r] > thr[r])[0]
        if len(hits) > 0:
            lats[r] = float(t_r[hits[0]])
    return lats


def _eval_evoked_cell(
    env: Dict[str, object],
    be: float,
    amp: float,
    n_tr: int,
    coupling_a: float,
    onset_ms: float,
    collect_mid: bool,
) -> Dict[str, object]:
    """Run one ``(amp, b_e)`` cell with PFP tracking and matched-seed ignition baseline."""
    trials = [_simulate_evoked_trial(env, b_e=be, amp=amp, trial_idx=ti, coupling_a=coupling_a) for ti in range(n_tr)]
    n_pfp = sum(int(tr["is_pfp"]) for tr in trials)
    valid = [tr for tr in trials if not tr["is_pfp"]] or trials
    t_ms = valid[0]["t_ms"]
    base_mask = t_ms < onset_ms
    resp_mask = (t_ms >= onset_ms) & (t_ms <= onset_ms + 450.0)

    eeg_stack = np.stack([tr["eeg"] for tr in valid], axis=0)
    eeg_mean = eeg_stack.mean(axis=0)
    # Use unadjusted Comolatti (2019) min_snr=1.1 (null_correction=False) on short TMS-EEG epochs,
    # and record the adaptive null-floor value alongside Casali (2013) PCI for comparison.
    pci_avg = tvb_comp.compute_pcist(eeg_mean, base_mask, resp_mask, n_steps=24, null_correction=False)
    pci_adj_avg = tvb_comp.compute_pcist(eeg_mean, base_mask, resp_mask, n_steps=24, null_correction=True)
    pci_list = [tvb_comp.compute_pcist(tr["eeg"], base_mask, resp_mask, n_steps=24, null_correction=False) for tr in valid]
    base_sd = np.maximum(np.std(eeg_mean[base_mask], axis=0, keepdims=True), 1e-6)
    base_mu = np.mean(eeg_mean[base_mask], axis=0, keepdims=True)
    bin_resp = (np.abs(eeg_mean[resp_mask] - base_mu) / base_sd > 3.0).astype(np.uint8)
    casali_pci, casali_p1 = compute_casali_pci(bin_resp)

    out: Dict[str, object] = {
        "pci_avg": pci_avg,
        "pci_adj_avg": pci_adj_avg,
        "pci_list": pci_list,
        "casali_pci": float(casali_pci),
        "casali_p1": float(casali_p1),
        "n_pfp": n_pfp,
        "n_total": n_tr,
    }
    if collect_mid:
        e_stack = np.stack([tr["E"] for tr in valid], axis=0)
        unstim = [
            _simulate_evoked_trial(env, b_e=be, amp=0.0, trial_idx=ti, coupling_a=coupling_a)["E"]
            for ti, tr in enumerate(trials) if not tr["is_pfp"]
        ]
        e_un_mean = np.stack(unstim, axis=0).mean(axis=0) if unstim else np.zeros_like(e_stack[0])
        roi = env["stim_roi"]
        out["evoked_stats"] = {
            "t_ms": t_ms,
            "mean_all": e_stack.mean(axis=2).mean(axis=0),
            "sd_all": e_stack.mean(axis=2).std(axis=0),
            "mean_roi": e_stack[:, :, roi].mean(axis=0),
            "sd_roi": e_stack[:, :, roi].std(axis=0),
            "n_pfp": n_pfp,
            "n_total": n_tr,
        }
        out["ign_map"] = _ignition_latencies(t_ms, e_stack.mean(axis=0), e_un_mean, onset_ms=onset_ms)
    return out


def run_perturbation_and_pcist(
    env: Dict[str, object],
    n_trials: int = 12,
    coupling_a: float = DEFAULT_COUPLING_A,
) -> Dict[str, object]:
    """Run PulseTrain rPMCDL stimulation across b_e = [0, 20, 40, 60] pA with Comolatti PCIst."""
    b_values = (0.0, 20.0, 40.0, 60.0)
    amps = {"low": 0.00015, "mid": 0.00025, "high": 0.00035}
    pci_results: Dict[str, Dict[float, List[float]]] = {k: {} for k in amps}
    pci_avg: Dict[str, Dict[float, float]] = {k: {} for k in amps}
    pci_adj_avg: Dict[str, Dict[float, float]] = {k: {} for k in amps}
    casali_pci: Dict[str, Dict[float, float]] = {k: {} for k in amps}
    pfp_counts: Dict[str, Dict[float, Tuple[int, int]]] = {k: {} for k in amps}
    evoked_stats: Dict[float, Dict[str, np.ndarray]] = {}
    ign_maps: Dict[float, np.ndarray] = {}
    onset_ms = 600.0

    for label, amp in amps.items():
        n_tr = n_trials if label == "mid" else max(6, n_trials)
        for be in b_values:
            cell = _eval_evoked_cell(env, be, amp, n_tr, coupling_a, onset_ms, collect_mid=(label == "mid"))
            pci_avg[label][be] = float(cell["pci_avg"])
            pci_adj_avg[label][be] = float(cell["pci_adj_avg"])
            casali_pci[label][be] = float(cell["casali_pci"])
            pci_results[label][be] = list(cell["pci_list"])
            pfp_counts[label][be] = (int(cell["n_pfp"]), int(cell["n_total"]))
            if label == "mid":
                evoked_stats[be] = cell["evoked_stats"]
                ign_maps[be] = cell["ign_map"]

    return {
        "b_values": b_values,
        "amps": amps,
        "onset_ms": onset_ms,
        "n_trials_mid": n_trials,
        "n_trials_side": max(6, n_trials),
        "coupling_a": coupling_a,
        "pci_results": pci_results,
        "pci_avg": pci_avg,
        "pci_adj_avg": pci_adj_avg,
        "casali_pci": casali_pci,
        "pfp_counts": pfp_counts,
        "evoked_stats": evoked_stats,
        "ign_maps": ign_maps,
    }


def plot_spontaneous_dynamics(spont: Dict[str, object]) -> plt.Figure:
    """Plot Goldman Fig. 3-4 style wake vs sleep firing rates, adaptation, PSD, and FC."""
    fig = plt.figure(figsize=(15.4, 7.0))
    gs = fig.add_gridspec(2, 4, hspace=0.44, wspace=0.58, left=0.05, right=0.97)

    for row, (be, title) in enumerate([(0.0, "Wake-like ($b_e$ = 0 pA)"), (60.0, "SWS-like ($b_e$ = 60 pA)")]):
        tr = spont["traces"][be]
        ax_r = fig.add_subplot(gs[row, 0:2])
        ax_r.plot(tr["t_s"], tr["I"][:, :8], color="#d62728", lw=0.6, alpha=0.5)
        ax_r.plot(tr["t_s"], tr["E"][:, :8], color="#1f77b4", lw=0.7, alpha=0.75)
        ax_r.set(ylabel=r"$\nu_{e,i}$ (Hz)", title=title, xlabel="Time (s)" if row == 1 else "")
        ax_r.set_ylim(-0.5, 32)
        ax_r_w = ax_r.twinx()
        ax_r_w.plot(tr["t_s"], tr["W"][:, 0], color="#ff7f0e", lw=1.2, alpha=0.9)
        ax_r_w.set_ylabel("$W_e$ (pA)", color="#ff7f0e", fontsize=8)
        ax_r_w.set_ylim(-1, 80)
        ax_r.grid(alpha=0.22)
        if row == 0:
            handles = [
                plt.Line2D([0], [0], color="#1f77b4", lw=1.6, label="E rate (Hz)"),
                plt.Line2D([0], [0], color="#d62728", lw=1.4, label="I rate (Hz)"),
                plt.Line2D([0], [0], color="#ff7f0e", lw=1.6, label="$W_e$ (pA)"),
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
        ax_psd.loglog(f[1:], p[1:], color=col, lw=1.8, label=f"$b_e$={be:.0f} pA")
    ax_psd.set(
        xlabel="Frequency (Hz)",
        ylabel=r"Power (Hz$^2$/Hz)",
        title=f"PSD shift (1–3 Hz: {spont['sw_psd_ratio_60_vs_0']:.1f}×)",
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
    """Plot Goldman Fig. 7 style evoked responses (mean ± SD clipped >=0), ignition maps, and PCIst."""
    fig = plt.figure(figsize=(15.0, 7.3))
    gs = fig.add_gridspec(2, 3, hspace=0.48, wspace=0.48, left=0.06, right=0.96)
    onset_s = pert["onset_ms"] * 1e-3

    ax_ev = fig.add_subplot(gs[0, 0])
    hi_y = 1.0
    for be, col, lbl in [(0.0, "#1f77b4", "Wake (0 pA)"), (60.0, "#d62728", "SWS (60 pA)")]:
        st = pert["evoked_stats"][be]
        t_s = st["t_ms"] * 1e-3
        lo = np.maximum(0.0, st["mean_roi"] - st["sd_roi"])
        hi = st["mean_roi"] + st["sd_roi"]
        hi_y = max(hi_y, float(hi.max()))
        ax_ev.plot(t_s, st["mean_roi"], color=col, lw=1.6, label=f"{lbl} rPMCDL")
        ax_ev.fill_between(t_s, lo, hi, color=col, alpha=0.22)
    ax_ev.axvline(onset_s, ls="--", color="0.3", lw=1.0, label="Stim onset")
    ax_ev.set(
        xlabel="Time (s)",
        ylabel="rPMCDL E rate (Hz)",
        title=f"Evoked response ({pert['n_trials_mid']} trials, mean ± SD)",
        xlim=(onset_s - 0.15, onset_s + 0.55),
        ylim=(-0.5, hi_y * 1.25),
    )
    ax_ev.legend(fontsize=6.8, frameon=True, framealpha=0.88, loc="upper right")
    ax_ev.grid(alpha=0.25)

    centres = env["conn"].centres
    for col_i, (be, lbl) in enumerate([(0.0, "Wake"), (60.0, "SWS")], start=1):
        ax = fig.add_subplot(gs[0, col_i])
        n_ign = int(np.isfinite(pert["ign_maps"][be]).sum())
        _plot_axial_ignition(
            ax, fig, centres, pert["ign_maps"][be], env["stim_roi"],
            f"{lbl} ignition ({n_ign}/{len(centres)} ROIs)",
        )

    for col_i, (key, amp_val) in enumerate(pert["amps"].items()):
        ax = fig.add_subplot(gs[1, col_i])
        data_list = [pert["pci_results"][key][be] for be in pert["b_values"]]
        ax.boxplot(data_list, tick_labels=[f"{int(b)}" for b in pert["b_values"]])
        avg_pts = [pert["pci_avg"][key][be] for be in pert["b_values"]]
        ax.plot(np.arange(1, len(avg_pts) + 1), avg_pts, "D-", color="#d62728", ms=4.5, lw=1.2, label="Trial-avg PCIst (raw)")
        y_hi = max(max(max(vals) for vals in data_list), max(avg_pts), 1.0)
        ax.set_ylim(bottom=0.0, top=y_hi * 1.24)
        if "casali_pci" in pert:
            ax_c = ax.twinx()
            c_pts = [pert["casali_pci"][key][be] for be in pert["b_values"]]
            ax_c.plot(np.arange(1, len(c_pts) + 1), c_pts, "s--", color="#2b6cb0", ms=4.0, lw=1.2, label="Casali PCI")
            ax_c.set_ylim(0.0, max(max(c_pts), 0.1) * 1.38)
            if col_i == 2:
                ax_c.set_ylabel("Casali PCI", color="#2b6cb0", fontsize=8)
            if col_i == 0:
                l1, lb1 = ax.get_legend_handles_labels()
                l2, lb2 = ax_c.get_legend_handles_labels()
                ax.legend(l1 + l2, lb1 + lb2, fontsize=6.5, frameon=True, framealpha=0.9, loc="upper right", ncol=2)
        n_tr = pert["n_trials_mid"] if key == "mid" else pert["n_trials_side"]
        ax.set(xlabel="Adaptation $b_e$ (pA)", ylabel="Comolatti PCIst (raw)", title=f"Amp = {amp_val:.5f} kHz/ms (n={n_tr})")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Evoked Wave Propagation (G={pert['coupling_a']:.3f}, PulseTrain τ=8 ms, 62-ch Avg-Ref EEG) & Comolatti PCIst",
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
    hi_y = 1.0
    for be, col, lbl in [(0.0, "#1f77b4", "Wake (0 pA)"), (60.0, "#d62728", "SWS (60 pA)")]:
        st = pert["evoked_stats"][be]
        t_s = st["t_ms"] * 1e-3
        lo = np.maximum(0.0, st["mean_roi"] - st["sd_roi"])
        hi = st["mean_roi"] + st["sd_roi"]
        hi_y = max(hi_y, float(hi.max()))
        ax_ev.plot(t_s, st["mean_roi"], color=col, lw=1.5, label=lbl)
        ax_ev.fill_between(t_s, lo, hi, color=col, alpha=0.22)
    ax_ev.axvline(onset_s, ls="--", color="0.3", lw=0.9)
    ax_ev.set(
        xlabel="Time (s)",
        ylabel="rPMCDL E rate (Hz)",
        title="TVB evoked response",
        xlim=(onset_s - 0.15, onset_s + 0.55),
        ylim=(-0.5, hi_y * 1.25),
    )
    ax_ev.legend(fontsize=7.3, frameon=True, framealpha=0.88, loc="upper right")
    ax_ev.grid(alpha=0.25)

    centres = env["conn"].centres
    ax_map = repro_fig.add_subplot(sub[1])
    n_ign = int(np.isfinite(pert["ign_maps"][0.0]).sum())
    _plot_axial_ignition(
        ax_map, repro_fig, centres, pert["ign_maps"][0.0], env["stim_roi"],
        f"Wake ignition ({n_ign} ROI{'s' if n_ign != 1 else ''})",
    )

    ax_pci = repro_fig.add_subplot(sub[2])
    data_list = [pert["pci_results"]["mid"][be] for be in pert["b_values"]]
    ax_pci.boxplot(data_list, tick_labels=[f"{int(b)}" for b in pert["b_values"]])
    avg_pts = [pert["pci_avg"]["mid"][be] for be in pert["b_values"]]
    ax_pci.plot(np.arange(1, len(avg_pts) + 1), avg_pts, "D-", color="#d62728", ms=4.5, lw=1.2, label="Trial-avg PCIst (raw)")
    if "casali_pci" in pert:
        ax_c = ax_pci.twinx()
        c_pts = [pert["casali_pci"]["mid"][be] for be in pert["b_values"]]
        ax_c.plot(np.arange(1, len(c_pts) + 1), c_pts, "s--", color="#2b6cb0", ms=4.0, lw=1.2, label="Casali PCI")
        ax_c.set_ylim(0.0, max(max(c_pts), 0.1) * 1.3)
        ax_c.set_ylabel("Casali PCI", color="#2b6cb0", fontsize=8)
        l1, lb1 = ax_pci.get_legend_handles_labels()
        l2, lb2 = ax_c.get_legend_handles_labels()
        ax_pci.legend(l1 + l2, lb1 + lb2, fontsize=6.6, frameon=True, framealpha=0.88, loc="upper right")
    else:
        ax_pci.legend(fontsize=7.0, frameon=False)
    ax_pci.set(xlabel="Adaptation $b_e$ (pA)", ylabel="Comolatti PCIst (raw)", title="PCIst & Casali PCI vs. $b_e$")
    ax_pci.grid(axis="y", alpha=0.25)

    paired = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Goldman et al. (2023), Front. Comput. Neurosci. Fig. 7 (CC-BY 4.0) — Evoked response & PCI",
        repro_title=f"TVB Reproduction (G={pert['coupling_a']:.3f}, PFP-guarded) — rPMCDL Evoked Wave, Ignition & Comolatti PCIst",
        layout="vertical",
        figsize=(12.6, 9.8),
    )
    plt.close(repro_fig)
    return paired
