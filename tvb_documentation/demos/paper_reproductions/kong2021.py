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
"""Kong et al. (2021) sensory-motor parametric mean-field model (pMFM) helpers.

Reference:
    Kong, X., Kong, R., Orban, C., Wang, P., Zhang, S., Anderson, K., Holmes, A.,
    Murray, J. D., Deco, G., van den Heuvel, M., & Yeo, B. T. T. (2021).
    Sensory-motor cortices shape functional connectivity dynamics in the human brain.
    Nature Communications, 12, 6373. https://doi.org/10.1038/s41467-021-26704-y
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from tvb.analyzers import fcd
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS, apply_balloon_windkessel
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

# Kong et al. (2021) Methods p. 13 constants (converted to TVB ms units)
PMFM_CONSTANTS = {
    "a": 270.0,        # n/C
    "b": 108.0,        # Hz
    "d": 0.154,        # s
    "J_N": 0.2609,     # nA
    "gamma": 0.000641, # r = 0.641 scaled to ms^-1
    "tau_s": 100.0,    # 0.1 s in ms
    "tr_ms": 720.0,    # HCP TR = 0.72 s
}

SENSORY_MOTOR_KEYS = (
    "precentral", "postcentral", "paracentral", "pericalcarine",
    "transversetemporal", "cuneus", "lingual", "lateraloccipital",
)

NETWORK_GROUPS: List[Tuple[str, Tuple[str, ...]]] = [
    ("Somatomotor", ("precentral", "postcentral", "paracentral")),
    ("Visual", ("pericalcarine", "cuneus", "lingual", "lateraloccipital")),
    ("Auditory/Temporal", ("transversetemporal", "superiortemporal", "middletemporal")),
    ("Attention/Parietal", ("superiorparietal", "supramarginal", "parsopercularis", "parstriangularis")),
    ("Control/Frontal", ("caudalmiddlefrontal", "rostralmiddlefrontal", "superiorfrontal")),
    ("Default/Limbic", ("precuneus", "posteriorcingulate", "inferiorparietal", "medialorbitofrontal", "lateralorbitofrontal", "rostralanteriorcingulate", "entorhinal", "parahippocampal")),
]


def _zscore(arr: np.ndarray) -> np.ndarray:
    return (arr - np.mean(arr)) / (np.std(arr) + 1e-12)


def build_proxy_gradients(dk68: Dict[str, object]) -> Dict[str, np.ndarray]:
    """Construct DK-68 principal structural gradient, myelin proxy, and PVALB-SST proxy.

    Note: HCP empirical T1w/T2w myelin, FC gradient, and AHBA gene maps are not bundled;
    these connectome-derived proxies preserve the sensory-motor vs. association hierarchy.
    """
    w_sc = np.asarray(dk68["weights"], dtype=np.float64)
    labels = [str(lbl).lower() for lbl in dk68["labels"]]
    n = len(labels)
    sm_mask = np.array([any(k in lbl for k in SENSORY_MOTOR_KEYS) for lbl in labels], dtype=bool)
    _, evecs = np.linalg.eigh(0.5 * (w_sc + w_sc.T))
    grad = evecs[:, -2].copy()
    if np.mean(grad[sm_mask]) > 0.0:
        grad = -grad
    grad = _zscore(grad)
    sm_ind = _zscore(sm_mask.astype(np.float64))
    mye = _zscore(-0.6 * grad + 0.8 * sm_ind)
    # PVALB-SST proxy: enriched in sensory-motor, lower in association cortex
    pvalb_sst = _zscore(0.75 * mye - 0.55 * grad)
    return {"grad": grad, "mye": mye, "pvalb_sst": pvalb_sst, "sm_mask": sm_mask}


def build_pmfm_params(
    grads: Dict[str, np.ndarray],
    *,
    mode: str = "dual",
    w0: float = 0.60,
    i0: float = 0.282,
    sig0: float = 0.020,
) -> Dict[str, np.ndarray]:
    """Evaluate Eqs. (4)–(6) for ``dual``, ``mye_only``, ``grad_only``, or ``hom`` modes."""
    g = grads["grad"]
    m = grads["mye"]
    n = len(g)
    if mode == "hom":
        return {"w": np.full(n, w0), "I_o": np.full(n, i0), "sigma": np.full(n, sig0)}
    if mode == "mye_only":
        return {
            "w": np.clip(w0 - 0.12 * m, 0.2, 1.4),
            "I_o": np.clip(i0 + 0.015 * m, 0.2, 0.45),
            "sigma": np.clip(sig0 * (1.0 - 0.25 * m), 0.004, 0.06),
        }
    if mode == "grad_only":
        return {
            "w": np.clip(w0 + 0.14 * g, 0.2, 1.4),
            "I_o": np.clip(i0 - 0.012 * g, 0.2, 0.45),
            "sigma": np.clip(sig0 * (1.0 + 0.30 * g), 0.004, 0.06),
        }
    return {
        "w": np.clip(w0 + 0.14 * g - 0.06 * m, 0.2, 1.4),
        "I_o": np.clip(i0 - 0.012 * g + 0.010 * m, 0.2, 0.45),
        "sigma": np.clip(sig0 * (1.0 + 0.30 * g - 0.15 * m), 0.004, 0.06),
    }


def build_pmfm_mosaic(
    dk68: Dict[str, object],
    params: Dict[str, np.ndarray],
    *,
    G: float = 0.80,
    dt: float = 5.0,
    tavg_period: float = 100.0,
    seed: int = 42,
) -> Tuple[NetworkSet, models.ReducedWongWang]:
    """Build heterogeneous ``ReducedWongWang`` mosaic using Kong et al. (2021) constants."""
    w_sc = np.asarray(dk68["weights"], dtype=np.float64)
    n = w_sc.shape[0]
    rww = models.ReducedWongWang(
        a=np.array([PMFM_CONSTANTS["a"]]),
        b=np.array([PMFM_CONSTANTS["b"]]),
        d=np.array([PMFM_CONSTANTS["d"]]),
        gamma=np.array([PMFM_CONSTANTS["gamma"]]),
        tau_s=np.array([PMFM_CONSTANTS["tau_s"]]),
        J_N=np.array([PMFM_CONSTANTS["J_N"]]),
        w=np.asarray(params["w"], dtype=np.float64),
        I_o=np.asarray(params["I_o"], dtype=np.float64),
    )
    # TVB integrates in ms; sigma is in s^(-1/2), so sqrt(2 * nsig * dt_ms) = sigma * sqrt(dt_ms / 1000)
    # => nsig = 0.5 * sigma^2 / 1000.0
    nsig = (0.5 * np.asarray(params["sigma"], dtype=np.float64) ** 2 / 1000.0)[:, None]
    sn = Subnetwork(
        name="ctx",
        model=rww,
        scheme=integrators.EulerStochastic(
            dt=float(dt), noise=integrators.noise.Additive(nsig=nsig, noise_seed=int(seed))
        ),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=float(tavg_period))],
    )
    sn.projections = [
        intra(sn, "S", "S", weights=w_sc, lengths=dk68["lengths_mm"], cv=dk68["speed_m_s"], coupling=Linear(a=float(G)))
    ]
    return NetworkSet(subnets=[sn]).configure(), rww


def simulate_bold_and_fcd(
    dk68: Dict[str, object],
    params: Dict[str, np.ndarray],
    *,
    G: float = 0.80,
    sim_len_ms: float = 900000.0,
    burn_in_trs: int = 80,
    win_size: int = 60,
    win_step: int = 6,
    seed: int = 42,
) -> Dict[str, object]:
    """Run pMFM simulation, convert ``S`` to 3T BOLD via ``stephan2007_3t``, compute FC/FCD."""
    net, _ = build_pmfm_mosaic(dk68, params, G=G, seed=seed)
    n = dk68["weights"].shape[0]
    ic = np.full((1, n, 1), 0.15, dtype=np.float32)
    sim = Simulator(nets=net, simulation_length=float(sim_len_ms), backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    _, y = sim.local_results["ctx"][0]
    s_ts = np.asarray(y[:, 0, :, 0], dtype=np.float64)
    _, bold = apply_balloon_windkessel(
        s_ts, dt_ms=100.0, tr_ms=PMFM_CONSTANTS["tr_ms"], preset="stephan2007_3t", resample=True
    )
    bold_post = bold[burn_in_trs:]
    fc_mat = fcd.compute_fc(bold_post)
    fcd_mat, fcd_vals = fcd.compute_sw_fcd(
        bold_post, window_size=win_size, window_step=win_step, tr_s=0.72, band=(0.01, 0.08)
    )
    n_w = fcd_mat.shape[0]
    sw_std = np.array([bold_post[k * win_step : k * win_step + win_size].std(axis=0) for k in range(n_w)])
    fcd_mean = fcd_mat.mean(axis=1)
    return {
        "S": s_ts,
        "bold": bold_post,
        "fc": fc_mat,
        "fcd": fcd_mat,
        "fcd_vals": fcd_vals,
        "fcd_mean": fcd_mean,
        "sw_std": sw_std,
        "win_size": int(win_size),
        "win_step": int(win_step),
        "backend": sim.backend,
    }


def compute_fc_fcd_cost(
    sim_fc: np.ndarray, ref_fc: np.ndarray, sim_fcd_vals: np.ndarray, ref_fcd_vals: np.ndarray
) -> Tuple[float, float, float]:
    """Compute Kong et al. (2021) cost ``(1 - r) + KS`` using Fisher-z upper triangles."""
    iu = np.triu_indices(sim_fc.shape[0], k=1)
    a = np.arctanh(np.clip(sim_fc[iu], -0.999, 0.999))
    b = np.arctanh(np.clip(ref_fc[iu], -0.999, 0.999))
    r_fc = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 0.0
    ks = fcd.fcd_ks_distance(sim_fcd_vals, ref_fcd_vals)
    return r_fc, ks, (1.0 - r_fc) + ks


def compute_fcd_std_map(fcd_mean: np.ndarray, sw_std: np.ndarray) -> np.ndarray:
    """Correlate first derivative of FCD mean with first derivative of regional SW-STD."""
    df = np.diff(fcd_mean)
    ds = np.diff(sw_std, axis=0)
    n = sw_std.shape[1]
    out = np.zeros(n, dtype=np.float64)
    if np.std(df) < 1e-12:
        return out
    for i in range(n):
        if np.std(ds[:, i]) > 1e-12:
            out[i] = float(np.corrcoef(df, ds[:, i])[0, 1])
    return out


def split_coherent_incoherent(fcd_mean: np.ndarray, sw_std: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Split time windows into high-FCD (coherent) vs. low-FCD (incoherent) states."""
    thr = float(np.median(fcd_mean))
    coh = fcd_mean >= thr
    inc = ~coh
    return sw_std[coh].mean(axis=1), sw_std[inc].mean(axis=1), thr


def simulate_ensemble_fc_fcd(
    dk68: Dict[str, object],
    params: Dict[str, np.ndarray],
    *,
    G: float = 0.80,
    n_runs: int = 4,
    sim_len_ms: float = 600000.0,
    burn_in_trs: int = 60,
    win_size: int = 50,
    win_step: int = 5,
    seed_base: int = 42,
) -> Dict[str, object]:
    """Run an ensemble of simulations and average FC, FCD-STD map, & pool FCD PDF (Methods p. 13)."""
    fcs, fv_list, fcd_std_list = [], [], []
    last_res = None
    for k in range(n_runs):
        res = simulate_bold_and_fcd(
            dk68, params, G=G, sim_len_ms=sim_len_ms, burn_in_trs=burn_in_trs,
            win_size=win_size, win_step=win_step, seed=seed_base + k * 7,
        )
        fcs.append(res["fc"])
        fv_list.append(res["fcd_vals"])
        fcd_std_list.append(compute_fcd_std_map(res["fcd_mean"], res["sw_std"]))
        last_res = res
    fc_arr = np.asarray(fcs, dtype=np.float64)
    fc_mean = np.tanh(np.arctanh(np.clip(fc_arr, -0.999999, 0.999999)).mean(axis=0))
    np.fill_diagonal(fc_mean, 1.0)
    return {
        "fc_mean": fc_mean,
        "fcd_vals_all": np.concatenate(fv_list),
        "fcd_std_r_mean": np.mean(fcd_std_list, axis=0),
        "sample": last_res,
    }


def _apply_state_reset_kick(
    s_cur: np.ndarray,
    targets: np.ndarray,
    s_max: float,
    s_min: float = 0.0,
    alpha: float = 0.8,
) -> np.ndarray:
    """Apply Kong et al. (2021) Methods p. 13 bidirectional state reset.

    Moves target ROIs 80% toward ``s_max`` when below midpoint (``S += 0.8*(S_max - S)``)
    or 80% toward ``s_min`` when at/above midpoint (``S -= 0.8*(S - S_min)``).
    """
    s_reset = np.array(s_cur, dtype=np.float64, copy=True)
    s_mid = 0.5 * (float(s_min) + float(s_max))
    for r in targets:
        if s_reset[r] < s_mid:
            s_reset[r] = np.clip(s_reset[r] + alpha * (s_max - s_reset[r]), 0.0, 1.0)
        else:
            s_reset[r] = np.clip(s_reset[r] - alpha * (s_reset[r] - s_min), 0.0, 1.0)
    return s_reset


def _hold_state_reset_1tr(
    dk68: Dict[str, object],
    params: Dict[str, np.ndarray],
    s_fork: np.ndarray,
    s_after: np.ndarray,
    targets: np.ndarray,
    *,
    G: float,
    seed_hold: int,
    n_steps: int = 144,
    dt_ms: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Advance matched-CRN baseline & target-clamped branches for 1 TR (144 × 5 ms = 720 ms).

    Uses an explicit substepped clamp loop at the same ``dt_ms = 5.0`` as ``build_pmfm_mosaic``
    so target ROIs stay pinned to ``s_after[targets]`` while both branches share identical
    per-step Wiener draws ``z`` before handing off to the C++ ``Simulator`` for free evolution.
    """
    w_sc = np.asarray(dk68["weights"], dtype=np.float64)
    w_vec = np.asarray(params["w"], dtype=np.float64)
    io_vec = np.asarray(params["I_o"], dtype=np.float64)
    sig_vec = np.asarray(params["sigma"], dtype=np.float64) * np.sqrt(dt_ms / 1000.0)
    a, b, d = PMFM_CONSTANTS["a"], PMFM_CONSTANTS["b"], PMFM_CONSTANTS["d"]
    jn, gam, tau_s = PMFM_CONSTANTS["J_N"], PMFM_CONSTANTS["gamma"], PMFM_CONSTANTS["tau_s"]
    rng = np.random.default_rng(seed_hold)

    def _step(s: np.ndarray, z: np.ndarray) -> np.ndarray:
        x = w_vec * jn * s + float(G) * jn * (w_sc @ s) + io_vec
        u = a * x - b
        safe = np.abs(u) < 1e-4
        u_s = np.where(safe, 1.0, u)
        h = np.where(safe, 1.0 / d + 0.5 * u, u_s / (1.0 - np.exp(-np.clip(d * u_s, -50.0, 50.0))))
        ds = -s / tau_s + (1.0 - s) * gam * h
        return np.clip(s + dt_ms * ds + sig_vec * z, 0.0, 1.0)

    n = len(s_fork)
    s_b = np.array(s_fork, dtype=np.float64, copy=True)
    s_p = np.array(s_fork, dtype=np.float64, copy=True)
    s_p[targets] = s_after[targets]
    tr_b = np.empty((n_steps, n), dtype=np.float64)
    tr_p = np.empty((n_steps, n), dtype=np.float64)
    for k in range(n_steps):
        z = rng.standard_normal(n)
        s_b = _step(s_b, z)
        s_p = _step(s_p, z)
        s_p[targets] = s_after[targets]
        tr_b[k] = s_b
        tr_p[k] = s_p
    # Subsample 5 ms trace every 20 steps (100 ms) to match TemporalAverage(period=100.0)
    stride = max(1, int(round(100.0 / dt_ms)))
    return tr_b[::stride], tr_p[::stride]


def run_causal_perturbation(
    dk68: Dict[str, object],
    params: Dict[str, np.ndarray],
    target_idx: Sequence[int],
    *,
    G: float = 0.48,
    n_trials: int = 8,
    pre_ms: float = 40000.0,
    post_ms: float = 160000.0,
    fcd_thresh: float = 0.6,
    seed_base: int = 100,
) -> np.ndarray:
    """Apply Kong et al. (2021) Methods p. 13 bidirectional ±0.8 reset held for 1 TR (720 ms).

    Selects pre-kick segments in the incoherent state (``mean FCD < fcd_thresh``),
    clamps target ROIs via bidirectional ``±0.8`` reset for ``72`` steps (`720 ms` = 1 TR)
    using matched common random numbers (CRN), then integrates both branches freely and
    evaluates post-kick FCD immediately (no 20-TR discard).
    """
    n = dk68["weights"].shape[0]
    deltas = np.zeros(n_trials, dtype=np.float64)
    targets = np.asarray(list(target_idx), dtype=int)
    hold_ms = 720.0
    for k in range(n_trials):
        seed_pre = seed_base + k * 13
        seed_post = seed_pre + 1
        # Advance pre-kick trajectory until ending in the incoherent state (mean FCD < 0.6)
        net_pre, _ = build_pmfm_mosaic(dk68, params, G=G, seed=seed_pre)
        ic_pre = np.full((1, n, 1), 0.15, dtype=np.float32)
        s_chunks = []
        chunk_ms = float(pre_ms)
        for attempt in range(3):
            sim_pre = Simulator(nets=net_pre, simulation_length=chunk_ms, backend="cpp").configure()
            sim_pre.run(initial_conditions=[ic_pre])
            _, y_pre = sim_pre.local_results["ctx"][0]
            s_chunk = np.asarray(y_pre[:, 0, :, 0], dtype=np.float64)
            s_chunks.append(s_chunk)
            s_pre = np.concatenate(s_chunks, axis=0)
            _, b_pre = apply_balloon_windkessel(s_pre, dt_ms=100.0, tr_ms=720.0, preset="stephan2007_3t", resample=True)
            if b_pre.shape[0] >= 40:
                fcd_m, _ = fcd.compute_sw_fcd(b_pre, window_size=min(30, b_pre.shape[0] - 6), window_step=3, tr_s=0.72, band=(0.01, 0.08))
                if float(fcd_m[-1].mean()) < fcd_thresh:
                    break
            ic_pre = s_pre[-1][None, :, None].astype(np.float32)
            chunk_ms = 15000.0
            net_pre, _ = build_pmfm_mosaic(dk68, params, G=G, seed=seed_pre + 100 * (attempt + 1))

        s_fork = s_pre[-1]
        s_min, s_max = float(np.min(s_pre)), float(np.max(s_pre))
        s_after = _apply_state_reset_kick(s_fork, targets, s_max=s_max, s_min=s_min, alpha=0.8)

        # Hold bidirectional reset for 72 steps (1 TR = 720 ms) with matched CRN noise
        tr_b_hold, tr_p_hold = _hold_state_reset_1tr(
            dk68, params, s_fork, s_after, targets, G=G, seed_hold=seed_post + 500
        )

        # Matched CRN free evolution after 1-TR hold sharing identical seed_post
        free_ms = max(1000.0, float(post_ms) - hold_ms)
        net_b, _ = build_pmfm_mosaic(dk68, params, G=G, seed=seed_post)
        sim_b = Simulator(nets=net_b, simulation_length=free_ms, backend="cpp").configure()
        sim_b.run(initial_conditions=[tr_b_hold[-1][None, :, None].astype(np.float32)])
        _, yb = sim_b.local_results["ctx"][0]
        s_b = np.concatenate([tr_b_hold, np.asarray(yb[:, 0, :, 0], dtype=np.float64)], axis=0)

        net_p, _ = build_pmfm_mosaic(dk68, params, G=G, seed=seed_post)
        sim_p = Simulator(nets=net_p, simulation_length=free_ms, backend="cpp").configure()
        sim_p.run(initial_conditions=[tr_p_hold[-1][None, :, None].astype(np.float32)])
        _, yp = sim_p.local_results["ctx"][0]
        s_p = np.concatenate([tr_p_hold, np.asarray(yp[:, 0, :, 0], dtype=np.float64)], axis=0)

        _, b_base = apply_balloon_windkessel(s_b, dt_ms=100.0, tr_ms=720.0, preset="stephan2007_3t", resample=True)
        _, b_pert = apply_balloon_windkessel(s_p, dt_ms=100.0, tr_ms=720.0, preset="stephan2007_3t", resample=True)
        _, fv_b = fcd.compute_sw_fcd(b_base, window_size=30, window_step=3, tr_s=0.72, band=(0.01, 0.08))
        _, fv_p = fcd.compute_sw_fcd(b_pert, window_size=30, window_step=3, tr_s=0.72, band=(0.01, 0.08))
        deltas[k] = float(np.mean(fv_p) - np.mean(fv_b))
    return deltas


def _group_values_by_network(labels: Sequence[str], vals: np.ndarray) -> Tuple[List[str], List[np.ndarray]]:
    names, groups = [], []
    low_labels = [str(l).lower() for l in labels]
    for gname, keys in NETWORK_GROUPS:
        idx = [i for i, lbl in enumerate(low_labels) if any(k in lbl for k in keys)]
        if idx:
            names.append(gname)
            groups.append(vals[idx])
    return names, groups


def plot_fig2_3_ablation(
    pmfm_res: Dict[str, object],
    hom_res: Dict[str, object],
    ablation_df: Dict[str, Dict[str, float]],
) -> plt.Figure:
    """Plot pMFM vs homogeneous FCD matrices and gradient ablation metrics."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
    im0 = axes[0].imshow(pmfm_res["fcd"], cmap="jet", vmin=0.0, vmax=0.8, origin="lower")
    axes[0].set_title("Fig. 2B — pMFM FCD (Dual)")
    axes[0].set_xlabel("Window")
    axes[0].set_ylabel("Window")
    fig.colorbar(im0, ax=axes[0], shrink=0.78)

    im1 = axes[1].imshow(hom_res["fcd"], cmap="jet", vmin=0.0, vmax=0.8, origin="lower")
    axes[1].set_title("Fig. 3A — Homogeneous MFM FCD")
    axes[1].set_xlabel("Window")
    fig.colorbar(im1, ax=axes[1], shrink=0.78)

    labels = list(ablation_df.keys())
    rs = [ablation_df[k]["r_fc"] for k in labels]
    kss = [ablation_df[k]["ks"] for k in labels]
    x = np.arange(len(labels))
    axes[2].bar(x, rs, color=["#7f8c8d", "#3498db", "#e67e22", "#c0392b"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=20, ha="right")
    axes[2].set_ylabel("Static FC correlation (r)")
    axes[2].set_title("Fig. 3C — Static FC Fit")

    axes[3].bar(x, kss, color=["#7f8c8d", "#3498db", "#e67e22", "#c0392b"])
    axes[3].set_xticks(x)
    axes[3].set_xticklabels(labels, rotation=20, ha="right")
    axes[3].set_ylabel("FCD KS distance (lower = better)")
    axes[3].set_title("Fig. 3C — FCD KS Distance")
    fig.suptitle("Kong et al. (2021) Figs. 2–3 — Dual-Gradient pMFM vs. Ablations", fontweight="bold")
    return fig


def plot_fig4_gradients(dk68: Dict[str, object], params: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot spatial hierarchy of ``w``, ``I_o``, and ``sigma`` across 6 functional groups."""
    labels = dk68["labels"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    specs = [("w", "Recurrent strength w", "#2980b9"), ("I_o", "External input I (nA)", "#d35400"), ("sigma", "Noise amplitude σ", "#27ae60")]
    for ax, (key, title, col) in zip(axes, specs):
        names, groups = _group_values_by_network(labels, params[key])
        ax.boxplot(groups, tick_labels=names, patch_artist=True, boxprops={"facecolor": col, "alpha": 0.65})
        ax.tick_params(axis="x", rotation=28)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Kong et al. (2021) Fig. 4 — Opposite Sensory-Motor to Association Gradients", fontweight="bold")
    return fig


def plot_fig5_fcd_swstd(pmfm_res: Dict[str, object], fcd_std_r: np.ndarray) -> plt.Figure:
    """Plot FCD matrix, FCD mean time course, colored SW-STD traces, and state boxplot."""
    fig = plt.figure(figsize=(13.8, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1.0])
    ax_fcd = fig.add_subplot(gs[0, 0])
    im = ax_fcd.imshow(pmfm_res["fcd"], cmap="jet", vmin=0.0, vmax=0.8, aspect="auto", origin="lower")
    ax_fcd.set_title("pMFM FCD Matrix")
    ax_fcd.set_ylabel("Window index")
    fig.colorbar(im, ax=ax_fcd, shrink=0.8)

    ax_tc = fig.add_subplot(gs[1, 0])
    fmean = pmfm_res["fcd_mean"]
    sw_std = pmfm_res["sw_std"]
    t_w = np.arange(len(fmean))
    ax_tc.plot(t_w, fmean, color="k", lw=1.8, label="FCD mean")
    ax_tc2 = ax_tc.twinx()
    cmap = plt.cm.coolwarm
    order = np.argsort(fcd_std_r)
    for idx in np.concatenate([order[:5], order[-5:]]):
        c_val = 0.5 + 0.5 * np.clip(fcd_std_r[idx] / max(np.max(np.abs(fcd_std_r)), 1e-6), -1.0, 1.0)
        ax_tc2.plot(t_w, sw_std[:, idx], color=cmap(c_val), alpha=0.55, lw=1.0)
    ax_tc.set_xlabel("Sliding window")
    ax_tc.set_ylabel("FCD mean")
    ax_tc2.set_ylabel("Regional SW-STD")
    ax_tc.set_title("FCD Mean vs. Regional BOLD Amplitude (SW-STD)")

    ax_box = fig.add_subplot(gs[:, 1])
    win_size = int(pmfm_res.get("win_size", 50))
    win_step = int(pmfm_res.get("win_step", 5))
    stride = max(1, win_size // max(win_step, 1))
    coh_vals, inc_vals, _ = split_coherent_incoherent(fmean[::stride], sw_std[::stride])
    if len(coh_vals) >= 2 and len(inc_vals) >= 2:
        _, p_val = stats.ttest_ind(coh_vals, inc_vals, equal_var=False)
        p_txt = f"p = {p_val:.2e}"
    else:
        p_txt = "p = n/a"
    ax_box.boxplot([inc_vals, coh_vals], tick_labels=["Incoherent\n(Low FCD)", "Coherent\n(High FCD)"], patch_artist=True)
    ax_box.set_ylabel("Mean regional SW-STD")
    ax_box.set_title(f"Fig. 5E — State Amplitude (non-overlap, n={len(inc_vals)},{len(coh_vals)})\n{p_txt}")
    fig.suptitle("Kong et al. (2021) Fig. 5 — Amplitude Tracks FCD Transitions", fontweight="bold")
    return fig


def plot_fig6_7_drivers(
    dk68: Dict[str, object],
    fcd_std_r: np.ndarray,
    pvalb_sst: np.ndarray,
    d_top: np.ndarray,
    d_bot: np.ndarray,
) -> plt.Figure:
    """Plot regional FCD-STD driver map, PVALB-SST correlation, and causal perturbation."""
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0), constrained_layout=True)
    names, groups = _group_values_by_network(dk68["labels"], fcd_std_r)
    axes[0].boxplot(groups, tick_labels=names, patch_artist=True, boxprops={"facecolor": "#e74c3c", "alpha": 0.65})
    axes[0].tick_params(axis="x", rotation=28)
    axes[0].set_ylabel("r(d FCD_mean / dt, d SW-STD / dt)")
    axes[0].set_title("Fig. 6B — FCD-STD Driver Map")
    axes[0].grid(axis="y", alpha=0.25)

    r_gene, p_gene = stats.pearsonr(pvalb_sst, fcd_std_r)
    axes[1].scatter(pvalb_sst, fcd_std_r, s=36, color="#2c3e50", alpha=0.8)
    coef = np.polyfit(pvalb_sst, fcd_std_r, 1)
    xs = np.linspace(pvalb_sst.min(), pvalb_sst.max(), 50)
    axes[1].plot(xs, np.polyval(coef, xs), color="#c0392b", lw=1.8)
    axes[1].set_xlabel("PVALB − SST proxy (z-score)")
    axes[1].set_ylabel("FCD-STD correlation")
    axes[1].set_title(f"Fig. 7C — Synthetic Gene Proxy (r={r_gene:.2f}, p={p_gene:.2g})")

    _, p_pert = stats.ttest_ind(d_top, d_bot, equal_var=False)
    axes[2].boxplot([d_bot, d_top], tick_labels=["Bottom-5\n(Control)", "Top-5\n(ens. FCD-STD)"], patch_artist=True)
    axes[2].axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.6)
    axes[2].set_ylabel("Δ Mean FCD (Perturbed − Baseline)")
    axes[2].set_title(f"Fig. 6D — Causal Kick (p={p_pert:.2g})")
    fig.suptitle("Kong et al. (2021) Figs. 6–7 — Sensory-Motor Drivers & Gene Proxy", fontweight="bold")
    return fig
