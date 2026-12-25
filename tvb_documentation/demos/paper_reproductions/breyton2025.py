# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
"""Breyton et al. (2025) spatiotemporal brain complexity helpers.

Reference:
    Breyton, M., Fousek, J., Rabuffo, G., Sorrentino, P., Kusch, L.,
    Massimini, M., Petkoski, S., & Jirsa, V. (2025). Spatiotemporal brain
    complexity quantifies consciousness outside of perturbation paradigms.
    eLife, 14, e98920. https://doi.org/10.7554/eLife.98920
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from tvb.analyzers.complexity import compute_fluidity, compute_lzc
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import Linear, NetworkSet, Simulator, Subnetwork, intra, single_pulse_stim

from .data_utils import load_dk68_connectome

PAPER_PARAMS = {
    "Delta": 1.0,
    "eta": -5.0,
    "J": 15.0,
    "tau": 1.0,
    "I_ext": 0.0,
    "bin_thresh": 0.7,
    "row_scale": 24.0,
}


def build_breyton_mpr_model_cls():
    """Return declarative ``ExprModel`` matching Breyton et al. (2025) Eqs. (2)-(4)."""
    return ExprModel.from_equations(
        "BreytonMPR2025",
        state_vars=("r", "V"),
        params={
            "Delta": (1.0, 0.1, 5.0),
            "eta": (-5.0, -15.0, 5.0),
            "J": (15.0, 0.0, 30.0),
            "tau": (1.0, 0.1, 10.0),
            "I_ext": (0.0, -10.0, 10.0),
        },
        equations={
            "r": "(Delta / (pi * tau) + 2.0 * V * r) / tau",
            "V": "(V * V - (pi * tau * r) * (pi * tau * r) + eta + J * tau * r + I_ext + coupling[0]) / tau",
        },
        cvar=[0],
        voi=["r", "V"],
        ranges={"r": (0.0, 2.5), "V": (-4.0, 2.0)},
        boundaries={"r": (0.0, 6.0), "V": (-15.0, 15.0)},
        doc="Montbrio-Pazo-Roxin QIF mean-field (Breyton et al., 2025, Eqs. 2-4).",
    )


BreytonMPRModel = build_breyton_mpr_model_cls()


def load_symmetric_dk68(speed_m_s: float = 4.0, row_scale: float = 24.0) -> Dict[str, object]:
    """Load TVB DK-68 connectome symmetrized and row-scaled to align G≈0.56 with paper transition."""
    base = load_dk68_connectome(speed_m_s=speed_m_s)
    w_raw = np.asarray(base["weights_raw"], dtype=np.float64)
    w_sym = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(w_sym, 0.0)
    rsum = np.maximum(w_sym.sum(axis=1, keepdims=True), 1e-12)
    w_scaled = (w_sym / rsum) * float(row_scale)
    lengths = np.asarray(base["lengths_mm"], dtype=np.float64)
    return {
        "weights": w_scaled,
        "weights_raw": w_sym,
        "lengths_mm": lengths,
        "delays_s": lengths / (speed_m_s * 1000.0),
        "labels": base["labels"],
        "centres": base["centres"],
        "speed_m_s": speed_m_s,
        "row_scale": row_scale,
    }


def make_downstate_ic(n_nodes: int = 68, r0: float = 0.1, v0: float = -2.0) -> np.ndarray:
    """Create initial condition near the low-firing MPR downstate."""
    ic = np.zeros((2, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = r0
    ic[1, :, 0] = v0
    return ic


def build_breyton_net(
    sc: Dict[str, object],
    g: float = 0.55,
    nsig_r: float = 0.5 * (0.036 ** 2),
    nsig_v: float = 0.5 * (0.036 ** 2),
    dt: float = 0.005,
    seed: int = 42,
    stimuli: Sequence[object] = (),
    monitor_period: float = 0.15,
) -> NetworkSet:
    """Build 68-node ``mosaic`` NetworkSet for Breyton et al. (2025).

    TVB ``noise.Additive`` uses diffusion ``g(x) = sqrt(2 * nsig)`` so a target
    Wiener noise standard deviation ``sigma`` requires ``nsig = 0.5 * sigma**2``
    (default ``sigma = 0.036 -> nsig = 6.48e-4``).
    """
    w = np.asarray(sc["weights"], dtype=np.float64)
    lengths = np.asarray(sc["lengths_mm"], dtype=np.float64)
    speed = float(sc["speed_m_s"])
    model = BreytonMPRModel(
        Delta=np.array([PAPER_PARAMS["Delta"]]),
        eta=np.array([PAPER_PARAMS["eta"]]),
        J=np.array([PAPER_PARAMS["J"]]),
        tau=np.array([PAPER_PARAMS["tau"]]),
        I_ext=np.array([PAPER_PARAMS["I_ext"]]),
        variables_of_interest=("r", "V"),
    )
    nsig = np.array([nsig_r, nsig_v], dtype=np.float64)[:, None, None]
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.HeunStochastic(
            dt=dt,
            noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed),
        ),
        nnodes=w.shape[0],
        stimuli=list(stimuli),
        monitors=[monitors.TemporalAverage(period=monitor_period)],
    )
    sn.projections = [
        intra(sn, "r", "r", weights=w, lengths=lengths, cv=speed, coupling=Linear(a=g))
    ]
    return NetworkSet(subnets=[sn]).configure()


def compute_cascade_profile(r_tn: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute cascade profile ``|z(mean_i(r_i(t)))|`` and its mean AUC (Breyton 2025 Fig. 3).

    Averaging spatially across nodes *before* z-scoring and taking ``abs`` suppresses
    incoherent noise (unlike ``mean_i(|z_i(t)|)``, which collapses to ``sqrt(2/pi) ≈ 0.798``
    for stationary Gaussian noise). Matches ``paper.xml`` Fig. 3 (*"AUC of the z-scored
    absolute mean signal"*; note Methods prose describes the per-node order).
    """
    m = np.mean(r_tn, axis=1)
    z = (m - np.mean(m)) / (np.std(m) + 1e-8)
    profile = np.abs(z)
    return profile, float(np.mean(profile))


def compute_gap(v_tn: np.ndarray, dt_sample: float = 1.0) -> float:
    """Compute Global Activation Potential on membrane potential V: max_t |d RSS(t) / dt| (Eqs. 14-15)."""
    mu = np.mean(v_tn, axis=0, keepdims=True)
    sd = np.std(v_tn, axis=0, keepdims=True) + 1e-8
    z = (v_tn - mu) / sd
    rss = np.sqrt(np.sum(z * z, axis=1))
    if rss.size < 2:
        return 0.0
    return float(np.max(np.abs(np.diff(rss))) / max(dt_sample, 1e-9))


def compute_nonoverlap_fluidity(
    r_tn: np.ndarray,
    window_size: int = 30,
    window_step: int = 10,
) -> Tuple[float, np.ndarray]:
    """Compute Breyton fluidity = Var(UpperTri(dFC - B)) excluding overlap (Eqs. 10-12)."""
    n_t, n_reg = r_tn.shape
    iu_fc = np.triu_indices(n_reg, k=1)
    vecs = []
    for start in range(0, n_t - window_size + 1, window_step):
        seg = r_tn[start : start + window_size]
        with np.errstate(invalid="ignore", divide="ignore"):
            fc = np.corrcoef(seg.T)
        fc = np.nan_to_num(fc, nan=0.0)
        vecs.append(fc[iu_fc])
    if len(vecs) < 3:
        return 0.0, np.zeros((1, 1), dtype=np.float64)
    arr = np.asarray(vecs, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        dfc = np.corrcoef(arr)
    dfc = np.nan_to_num(dfc, nan=0.0)
    offset = int(np.ceil(window_size / max(window_step, 1))) + 1
    if offset >= dfc.shape[0]:
        return 0.0, dfc
    iu_dfc = np.triu_indices(dfc.shape[0], k=offset)
    return float(np.var(dfc[iu_dfc])), dfc


def compute_repertoire_size(r_tn: np.ndarray, thresh: float = 0.7) -> int:
    """Count unique binarized whole-brain activation patterns across time."""
    b = (r_tn > thresh).astype(np.uint8)
    return len({row.tobytes() for row in b})


def compute_binary_lzc(r_tn: np.ndarray, thresh: float = 0.7) -> float:
    """Compute normalized LZ76 complexity on flattened threshold-binarized r(t)."""
    b = (r_tn > thresh).astype(np.float64)
    frac = float(np.mean(b))
    if frac <= 1e-4 or frac >= 1.0 - 1e-4:
        return 0.0
    return float(compute_lzc(b.ravel(), binarize="mean", normalize=True))


def compute_regime_metrics(
    r_tn: np.ndarray,
    v_tn: np.ndarray | None = None,
    dt_sample: float = 0.15,
    thresh: float = 0.7,
    win_size: int = 30,
    win_step: int = 10,
    rel_z_thresh: float = 1.5,
) -> Dict[str, float]:
    """Bundle all spontaneous-activity complexity metrics for one (G, sigma) run.

    GAP is computed on membrane potential ``v_tn`` (matching Breyton et al., 2025);
    falls back to ``r_tn`` only if ``v_tn`` is omitted. Fixed-threshold ``lzc`` and
    ``repertoire`` use ``r > thresh`` consistently across regimes (yielding ``0`` and
    ``1`` for sub-threshold Propofol/Xenon); ``lzc_z`` and ``repertoire_z`` apply a
    consistent per-node baseline-relative threshold ``z > rel_z_thresh`` to inspect
    sub-threshold fluctuation complexity (note incoherent noise gives high ``lzc_z``).
    """
    _, casc_auc = compute_cascade_profile(r_tn)
    fluid_tvb = float(compute_fluidity(r_tn, window_size=win_size, window_step=win_step))
    gap_src = r_tn if v_tn is None else v_tn
    r_z = (r_tn - np.mean(r_tn, axis=0, keepdims=True)) / (np.std(r_tn, axis=0, keepdims=True) + 1e-8)
    return {
        "mean_r": float(np.mean(r_tn)),
        "frac_up": float(np.mean(r_tn > thresh)),
        "cascades_auc": casc_auc,
        "gap": compute_gap(gap_src, dt_sample=dt_sample),
        "lzc": compute_binary_lzc(r_tn, thresh=thresh),
        "repertoire": float(compute_repertoire_size(r_tn, thresh=thresh)),
        "lzc_z": compute_binary_lzc(r_z, thresh=rel_z_thresh),
        "repertoire_z": float(compute_repertoire_size(r_z, thresh=rel_z_thresh)),
        "fluidity_var": fluid_tvb,
        "fluidity_tvb": fluid_tvb,
    }


def compute_spci_ratio(
    sc: Dict[str, object],
    g: float,
    nsig_r: float = 0.5 * (0.036 ** 2),
    nsig_v: float = 0.5 * (0.036 ** 2),
    stim_node: int = 10,
    stim_amp: float = 4.0,
    stim_onset: float = 80.0,
    stim_dur: float = 1.0,
    sim_len: float = 140.0,
    resp_window: float = 40.0,
    dt: float = 0.005,
    seed: int = 42,
    sample_stride: int = 30,
    thresh: float = 0.7,
) -> Dict[str, object]:
    """Run matched baseline vs single-pulse stimulation and compute sPCI ratio (Eqs. 6-8)."""
    n_nodes = int(np.asarray(sc["weights"]).shape[0])
    ic = make_downstate_ic(n_nodes)
    mon_p = dt * sample_stride
    net_base = build_breyton_net(
        sc, g=g, nsig_r=nsig_r, nsig_v=nsig_v, dt=dt, seed=seed, monitor_period=mon_p
    )
    sim_base = Simulator(nets=net_base, simulation_length=sim_len, backend="cpp").configure()
    sim_base.run(initial_conditions=[ic])
    t_braw, y_braw = sim_base.local_results["ctx"][0]
    r_base = np.asarray(y_braw[:, 0, :, 0], dtype=np.float64)

    net_stim = build_breyton_net(
        sc, g=g, nsig_r=nsig_r, nsig_v=nsig_v, dt=dt, seed=seed, monitor_period=mon_p
    )
    sn_stim = net_stim.subnets[0]
    stim = single_pulse_stim(
        sn_stim, amp=stim_amp, onset=stim_onset, width=stim_dur,
        target_node=stim_node, target_svar="V", simulation_length=sim_len,
    )
    sn_stim.stimuli = [stim]
    net_stim.configure()
    sim_stim = Simulator(nets=net_stim, simulation_length=sim_len, backend="cpp").configure()
    sim_stim.run(initial_conditions=[ic])
    t_raw, y_raw = sim_stim.local_results["ctx"][0]
    r_stim = np.asarray(y_raw[:, 0, :, 0], dtype=np.float64)
    t_arr = np.asarray(t_raw, dtype=np.float64)
    n_min = min(len(t_braw), len(r_base), len(r_stim))
    r_base, r_stim, t_arr = r_base[:n_min], r_stim[:n_min], t_arr[:n_min]

    post = (t_arr >= stim_onset) & (t_arr <= stim_onset + resp_window)
    lz_base = compute_binary_lzc(r_base[post], thresh=thresh)
    lz_stim = compute_binary_lzc(r_stim[post], thresh=thresh)
    # Consistent sPCI formula: report raw ratio LZ_stim / LZ_base ONLY when LZ_base >= 0.05;
    # otherwise mask spci as NaN so incompatible additive offsets are never mixed on one curve.
    spci_raw = float(lz_stim / lz_base) if lz_base > 1e-3 else np.nan
    spci_guarded = bool(lz_base < 0.05)
    spci = np.nan if spci_guarded else spci_raw
    spci_additive = float(1.0 + (lz_stim - lz_base))
    return {
        "t": t_arr,
        "r_base": r_base,
        "r_stim": r_stim,
        "lz_base": lz_base,
        "lz_stim": lz_stim,
        "spci": spci,
        "spci_raw": spci_raw,
        "spci_additive": spci_additive,
        "spci_guarded": spci_guarded,
        "stim_onset": stim_onset,
        "stim_node": stim_node,
    }


def compute_spci_ratio_multiseed(
    sc: Dict[str, object],
    g: float,
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    **kwargs,
) -> Dict[str, object]:
    """Average ``compute_spci_ratio`` across multiple matched seeds (returns first trace for carpets).

    When only a subset of seeds survives ``LZ_base >= 0.05``, ``lz_base`` and ``lz_stim``
    are averaged over that **same valid subset** so ``lz_stim / lz_base`` agrees cleanly with
    ``spci``; all-seed averages are reported separately as ``lz_base_all`` / ``lz_stim_all``.
    """
    runs = [compute_spci_ratio(sc, g=g, seed=int(s), **kwargs) for s in seeds]
    lz_b_all = float(np.mean([r["lz_base"] for r in runs]))
    lz_s_all = float(np.mean([r["lz_stim"] for r in runs]))
    valid_runs = [r for r in runs if np.isfinite(r["spci"])]
    n_valid = len(valid_runs)
    n_seeds = len(seeds)
    spci_guarded = n_valid == 0
    if valid_runs:
        lz_b = float(np.mean([r["lz_base"] for r in valid_runs]))
        lz_s = float(np.mean([r["lz_stim"] for r in valid_runs]))
        valid_spcis = [float(r["spci"]) for r in valid_runs]
        spci = float(np.mean(valid_spcis))
        spci_raw = float(lz_s / lz_b) if lz_b > 1e-3 else np.nan
        spci_sem = float(np.std(valid_spcis) / np.sqrt(n_valid)) if n_valid > 1 else 0.0
    else:
        lz_b = lz_b_all
        lz_s = lz_s_all
        spci = np.nan
        spci_raw = float(lz_s_all / lz_b_all) if lz_b_all > 1e-3 else np.nan
        spci_sem = 0.0
    # Prefer a valid run for carpet display if available
    out = dict(valid_runs[0] if valid_runs else runs[0])
    out.update({
        "lz_base": lz_b,
        "lz_stim": lz_s,
        "lz_base_all": lz_b_all,
        "lz_stim_all": lz_s_all,
        "spci": spci,
        "spci_raw": spci_raw,
        "spci_additive": float(1.0 + (lz_s_all - lz_b_all)),
        "spci_guarded": spci_guarded,
        "spci_sem": spci_sem,
        "n_valid": n_valid,
        "n_seeds": n_seeds,
    })
    return out


def run_synthetic_state_classification(
    sc: Dict[str, object],
    dt: float = 0.005,
    n_steps: int = 36000,
    burn_in_samples: int = 450,
    monitor_period: int = 30,
    n_seeds: int = 4,
) -> Dict[str, object]:
    """Compare simulated drug-like dynamical states and linear separability (Figs. 4-5 analog)."""
    # Pass nsig = 0.5 * sigma**2 so TVB Additive (sqrt(2 * nsig)) applies true paper-range sigma.
    states = [
        ("Wake (fluid)", 0.55, 0.5 * (0.036 ** 2), 0.5 * (0.036 ** 2), True, False),
        ("Ketamine-like", 0.53, 0.5 * (0.056 ** 2), 0.5 * (0.056 ** 2), True, True),
        ("Propofol-like", 0.35, 0.5 * (0.028 ** 2), 0.5 * (0.028 ** 2), False, True),
        ("Xenon-like", 0.27, 0.5 * (0.022 ** 2), 0.5 * (0.022 ** 2), False, True),
    ]
    ic = make_downstate_ic(int(np.asarray(sc["weights"]).shape[0]))
    rows: List[Dict[str, object]] = []
    for label, g_val, nr, nv, conscious, anesthetized in states:
        net = build_breyton_net(sc, g=g_val, nsig_r=nr, nsig_v=nv, dt=dt, seed=10)
        seeds = [100 + k for k in range(n_seeds)]
        sw = nb.sweep(
            net, n_steps, seeds=seeds, initial_states=[ic], monitor_period=monitor_period, device="cpu"
        )
        r_traces = np.asarray(sw.tavg["ctx"][:, burn_in_samples:, 0, :, 0], dtype=np.float64)
        v_traces = np.asarray(sw.tavg["ctx"][:, burn_in_samples:, 1, :, 0], dtype=np.float64)
        for si in range(n_seeds):
            m = compute_regime_metrics(r_traces[si], v_tn=v_traces[si], dt_sample=dt * monitor_period)
            m.update({"state": label, "g": g_val, "conscious": conscious, "anesthetized": anesthetized})
            rows.append(m)
    return {"rows": rows, "states": [s[0] for s in states]}


def best_1d_linear_accuracy(values: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Find best 1D linear threshold accuracy matching linear-kernel 1-feature SVM."""
    vals = np.asarray(values, dtype=np.float64)
    lbls = np.asarray(labels, dtype=bool)
    thresholds = np.unique(np.concatenate([vals - 1e-9, vals + 1e-9]))
    best_acc, best_thr = 0.0, float(np.median(vals))
    for thr in thresholds:
        acc_pos = float(np.mean((vals >= thr) == lbls))
        acc_neg = float(np.mean((vals < thr) == lbls))
        if max(acc_pos, acc_neg) > best_acc:
            best_acc = max(acc_pos, acc_neg)
            best_thr = float(thr)
    return best_acc, best_thr


def plot_fig2_regimes(
    t: np.ndarray,
    regime_traces: Sequence[Tuple[str, np.ndarray]],
) -> plt.Figure:
    """Fig. 2: Firing-rate carpet plots and cascade profiles across G regimes."""
    n_col = len(regime_traces)
    fig, axes = plt.subplots(2, n_col, figsize=(3.6 * n_col, 5.4), gridspec_kw={"height_ratios": [2.2, 1.0]})
    for ci, (title, r_tn) in enumerate(regime_traces):
        im = axes[0, ci].imshow(
            r_tn.T, aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=2.5,
            extent=[float(t[0]), float(t[-1]), 0, r_tn.shape[1]],
        )
        axes[0, ci].set_title(title, fontsize=9.5, fontweight="bold")
        axes[0, ci].set_xticks([])
        if ci == 0:
            axes[0, ci].set_ylabel("Brain region")
        prof, auc = compute_cascade_profile(r_tn)
        axes[1, ci].plot(t, prof, color="#1f77b4", lw=0.9)
        axes[1, ci].fill_between(t, 0.0, prof, color="#1f77b4", alpha=0.2)
        axes[1, ci].set_title(f"Cascades AUC = {auc:.3f}", fontsize=8.5)
        axes[1, ci].set_xlabel("Model time (a.u.)")
        axes[1, ci].set_ylim(0.0, max(2.2, float(np.max(prof)) * 1.12))
        axes[1, ci].grid(alpha=0.2)
        if ci == 0:
            axes[1, ci].set_ylabel(r"$|z(\langle r_i(t) \rangle)|$")
    fig.subplots_adjust(left=0.06, right=0.92, top=0.86, bottom=0.11, wspace=0.18, hspace=0.22)
    cax = fig.add_axes([0.935, 0.42, 0.015, 0.42])
    fig.colorbar(im, cax=cax, label="Firing rate r")
    fig.suptitle("Breyton et al. (2025) Fig. 2 — Dynamical Regimes & Coactivation Cascades", fontsize=11.5, fontweight="bold")
    return fig


def plot_fig2s1_perturbation(spci_runs: Sequence[Tuple[str, Dict[str, object]]]) -> plt.Figure:
    """Fig. 2–supp 1: Baseline vs stimulated firing-rate carpets and sPCI ratio."""
    n_col = len(spci_runs)
    fig, axes = plt.subplots(2, n_col, figsize=(4.0 * n_col, 5.2))
    for ci, (label, res) in enumerate(spci_runs):
        t = res["t"]
        diff = res["r_stim"] - res["r_base"]
        axes[0, ci].imshow(
            res["r_stim"].T, aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=2.5,
            extent=[float(t[0]), float(t[-1]), 0, diff.shape[1]],
        )
        axes[0, ci].axvline(res["stim_onset"], color="#00ffff", ls="--", lw=1.2)
        spci_lbl = f"sPCI = {res['spci']:.2f}" if np.isfinite(res["spci"]) else "sPCI masked (LZ₀<0.05)"
        axes[0, ci].set_title(f"{label}\n{spci_lbl}", fontsize=9.5, fontweight="bold")
        axes[0, ci].set_xticks([])
        axes[1, ci].imshow(
            diff.T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-1.5, vmax=1.5,
            extent=[float(t[0]), float(t[-1]), 0, diff.shape[1]],
        )
        axes[1, ci].axvline(res["stim_onset"], color="#111111", ls="--", lw=1.2)
        axes[1, ci].set_xlabel("Model time (a.u.)")
        if ci == 0:
            axes[0, ci].set_ylabel("Evoked r(t)")
            axes[1, ci].set_ylabel("Δr (stim − base)")
    fig.suptitle("Breyton et al. (2025) Fig. 2–supp 1 — Perturbation Response & sPCI", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_fig3_parameter_space(
    g_vals: np.ndarray,
    sig_vals: np.ndarray,
    grids: Dict[str, np.ndarray],
    spci_1d: Tuple[np.ndarray, np.ndarray],
) -> plt.Figure:
    """Fig. 3: 2D (G, sigma) heatmaps of spontaneous metrics + 1D sPCI curve."""
    specs = [
        ("spci", "A  sPCI vs G (mid-σ slice)", "viridis"),
        ("cascades_auc", "B  Cascades (AUC)", "magma"),
        ("gap", "C  GAP (on V)", "plasma"),
        ("fluidity_var", "D  Fluidity Var(dFC)", "viridis"),
        ("lzc", "E  LZ Complexity (r > 0.7)", "cividis"),
        ("repertoire", "F  Functional Repertoire", "inferno"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.4))
    dg = float(g_vals[1] - g_vals[0]) if len(g_vals) > 1 else 1.0
    ds = float(sig_vals[1] - sig_vals[0]) if len(sig_vals) > 1 else 1.0
    extent = [
        float(g_vals[0]) - 0.5 * dg,
        float(g_vals[-1]) + 0.5 * dg,
        float(sig_vals[0]) - 0.5 * ds,
        float(sig_vals[-1]) + 0.5 * ds,
    ]
    for ax, (key, title, cmap) in zip(axes.ravel(), specs):
        if key == "spci":
            gx, sy = spci_1d
            valid = np.isfinite(sy)
            if np.any(valid):
                ax.plot(gx[valid], sy[valid], "o-", color="#d62728", lw=2.0, ms=6, label="LZ_stim / LZ_base (valid seeds)")
            if np.any(~valid):
                ax.plot(
                    gx[~valid], np.ones(int(np.sum(~valid))), "o",
                    mfc="none", mec="#666666", mew=1.8, ms=7,
                    label="Masked (0 valid, LZ_base < 0.05)",
                )
            ax.axhline(1.0, color="#666", ls="--", lw=0.9)
            ax.set_xlabel("Global coupling G")
            ax.set_ylabel("sPCI = LZ_stim / LZ_base")
            ax.legend(frameon=False, fontsize=7.2, loc="best")
            ax.grid(alpha=0.25)
        else:
            im = ax.imshow(grids[key], origin="lower", aspect="auto", cmap=cmap, extent=extent)
            ax.set_xticks(g_vals)
            ax.set_xticklabels([f"{g:.2f}" for g in g_vals], fontsize=7.5, rotation=30)
            ax.set_yticks(sig_vals)
            ax.set_yticklabels([f"{s:.3f}" for s in sig_vals], fontsize=7.5)
            ax.set_xlabel("Global coupling G")
            ax.set_ylabel("Noise std σ (r, V)")
            fig.colorbar(im, ax=ax, shrink=0.84)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
    fig.suptitle("Breyton et al. (2025) Fig. 3 — Complexity & Fluidity Across (G, σ)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_figs45_synthetic_states(state_res: Dict[str, object]) -> plt.Figure:
    """Figs. 4–5 analog: Synthetic drug-like state metric distributions & 1D accuracy."""
    rows = state_res["rows"]
    state_names = state_res["states"]
    metrics = [
        ("fluidity_var", "Fluidity Var(dFC)"),
        ("repertoire", "Functional Repertoire"),
        ("lzc", "LZ Complexity"),
        ("gap", "GAP (on V)"),
    ]
    colors = ["#1f77b4", "#9467bd", "#ff7f0e", "#d62728"]
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.8))
    rng = np.random.default_rng(7)
    for ax, (key, label) in zip(axes[:4], metrics):
        for idx, st in enumerate(state_names):
            vals = np.array([r[key] for r in rows if r["state"] == st], dtype=np.float64)
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.full_like(vals, idx) + jitter, vals, color=colors[idx], s=36, alpha=0.85)
            ax.plot([idx - 0.22, idx + 0.22], [np.mean(vals)] * 2, color=colors[idx], lw=2.2)
        ax.set_xticks(range(len(state_names)))
        ax.set_xticklabels(["Wake", "Ket", "Prop", "Xen"], fontsize=8.5)
        ax.set_title(label, fontsize=9.5, fontweight="bold")
        ax.grid(alpha=0.2, axis="y")

    acc_metrics = metrics + [("lzc_z", "LZC*"), ("repertoire_z", "Rep*")]
    y_con = np.array([r["conscious"] for r in rows], dtype=bool)
    y_ane = np.array([r["anesthetized"] for r in rows], dtype=bool)
    acc_con = [best_1d_linear_accuracy([r[k] for r in rows], y_con)[0] * 100 for k, _ in acc_metrics]
    acc_ane = [best_1d_linear_accuracy([r[k] for r in rows], y_ane)[0] * 100 for k, _ in acc_metrics]
    x = np.arange(len(acc_metrics))
    axes[4].bar(x - 0.18, acc_con, width=0.35, label="Conscious vs No", color="#1f77b4")
    axes[4].bar(x + 0.18, acc_ane, width=0.35, label="Wake vs Anesth.", color="#ff7f0e")
    axes[4].set_xticks(x)
    axes[4].set_xticklabels(["Fluid", "Rep", "LZC", "GAP", "LZC*", "Rep*"], fontsize=8.0)
    axes[4].set_ylim(0, 132)
    axes[4].set_yticks([0, 25, 50, 75, 100])
    axes[4].set_ylabel("Linear accuracy (%)")
    axes[4].set_title("Synthetic Separability", fontsize=9.5, fontweight="bold")
    axes[4].legend(frameon=False, fontsize=6.8, loc="upper center", ncol=2)
    axes[4].grid(alpha=0.2, axis="y")
    fig.suptitle("Breyton et al. (2025) Figs. 4–5 Analog — Synthetic Drug-Like States (Empirical EEG Not Bundled)", fontsize=11, fontweight="bold")
    fig.text(0.89, 0.012, "*sub-threshold z-scored (z > 1.5)", ha="center", fontsize=7.5, color="#444444", style="italic")
    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    return fig
