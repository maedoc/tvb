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
"""Momi et al. (2023) TMS-evoked propagation & virtual dissection Jansen-Rit helpers.

Reference:
    Momi, D., Wang, Z., Griffiths, J. D., & Fornito, A. (2023). TMS-evoked responses
    are driven by recurrent large-scale network dynamics. eLife, 12, e83232.
    https://doi.org/10.7554/eLife.83232
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

from tvb.analyzers.complexity import compute_lzc, compute_pcist
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra, single_pulse_stim
from tvb.simulator.mosaic.coupling import Linear

# Standard Jansen-Rit parameters matching Momi et al. (2023) Eqs. (1)-(11).
# Note: Paper Eq. (4) prints `1 - exp(...)` (sign typo); standard `1 + exp(...)` is used.
JR_TMS_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "H_e": (3.25, 1.0, 10.0),
    "H_i": (22.0, 5.0, 50.0),
    "tau_e": (10.0, 2.0, 40.0),
    "tau_i": (20.0, 5.0, 60.0),
    "C1": (108.0, 10.0, 300.0),   # 0.8 * 135 (exc -> pyr feedback)
    "C2": (135.0, 10.0, 300.0),   # 1.0 * 135 (pyr -> exc)
    "C3": (33.75, 5.0, 150.0),    # 0.25 * 135 (pyr -> inh)
    "C4": (33.75, 5.0, 150.0),    # 0.25 * 135 (inh -> pyr)
    "e0": (0.005, 0.001, 0.02),   # 2 * nu_max = 0.005 ms^-1 (5 s^-1)
    "r_sig": (0.56, 0.1, 2.0),
    "v0": (6.0, 1.0, 12.0),
    "p_base": (0.12, 0.0, 1.0),
    "t_cut": (1e6, 0.0, 1e7),
    "lesion_mask": (0.0, 0.0, 1.0),
}

JansenRitTMSExpr = models.ExprModel.from_equations(
    "JansenRitTMSExpr",
    state_vars=("v1", "v2", "v3", "x1", "x2", "x3", "clk"),
    params=JR_TMS_PARAMS,
    coupling_terms=("c_conn", "c_stim"),
    intermediates=(
        ("inv_te", "1.0 / tau_e"),
        ("inv_ti", "1.0 / tau_i"),
        ("gate", "1.0 - lesion_mask * 0.5 * (1.0 + tanh((clk - t_cut) * 2.0))"),
        ("conn_eff", "gate * c_conn + c_stim"),
        ("s_c2v3", "e0 / (1.0 + exp(r_sig * (v0 - C2 * v3)))"),
        ("s_c3v3", "e0 / (1.0 + exp(r_sig * (v0 - C3 * v3)))"),
        ("s_pyr", "e0 / (1.0 + exp(r_sig * (v0 - (v1 - v2))))"),
    ),
    equations={
        "v1": "x1",
        "v2": "x2",
        "v3": "x3",
        "x1": "H_e * inv_te * (p_base + conn_eff + C1 * s_c2v3) - 2.0 * inv_te * x1 - inv_te * inv_te * v1",
        "x2": "H_i * inv_ti * (C4 * s_c3v3) - 2.0 * inv_ti * x2 - inv_ti * inv_ti * v2",
        "x3": "H_e * inv_te * s_pyr - 2.0 * inv_te * x3 - inv_te * inv_te * v3",
        "clk": "1.0",
    },
    cvar=[2, 2],
    ranges={
        "v1": (0.0, 40.0), "v2": (0.0, 40.0), "v3": (0.0, 0.25),
        "x1": (-2.0, 2.0), "x2": (-2.0, 2.0), "x3": (-0.05, 0.05),
        "clk": (0.0, 500.0),
    },
    voi=("v1", "v2", "v3", "clk"),
    doc=(
        "Jansen-Rit TMS-EEG connectome model with smooth time-gated virtual dissection "
        "on recurrent incoming pathways, Eqs. (1)-(11) of Momi et al. (2023, eLife 12:e83232)."
    ),
)

YEO_PROXY_NAMES = ("VISN", "SMN", "DAN", "ASN", "LIMN", "FPN", "DMN")


def prepare_laplacian_sc(dk68: Dict[str, object]) -> np.ndarray:
    """Build normalized graph Laplacian SC (retained spectral diagnostic; ``build_tms_mosaic`` uses positive weights)."""
    w = np.array(dk68["weights_raw"], dtype=np.float64, copy=True)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    # Row-normalize first, then subtract row sums from diagonal to form stable Laplacian
    row_s = w.sum(axis=1, keepdims=True)
    w_norm = np.divide(w, row_s, out=np.zeros_like(w), where=row_s > 0)
    # Use positive off-diagonal adjacency scaled by ||L|| so delayed recurrent excitation spreads
    lap = w_norm - np.diag(w_norm.sum(axis=1))
    l_norm = float(np.linalg.norm(lap, ord=2))
    return lap / max(l_norm, 1e-12)


def build_tms_efield_weights(centres: np.ndarray, target_idx: int, threshold_frac: float = 0.83) -> np.ndarray:
    """Proxy for SimNIBS 83%-thresholded MNI E-field distribution centered on left M1."""
    dists = np.linalg.norm(centres - centres[target_idx], axis=1)
    # Gaussian field falloff calibrated so target + immediate motor neighbors exceed threshold
    efield = np.exp(-0.5 * (dists / 26.0) ** 2)
    efield /= max(float(efield.max()), 1e-12)
    weights = np.where(efield >= threshold_frac * 0.65, efield, 0.0)
    weights[target_idx] = 1.0
    return weights


def build_64ch_leadfield(centres: np.ndarray, n_ch: int = 64, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Construct a synthetic 64-channel spherical upper-scalp lead-field matrix ``(64, N)``."""
    rng = np.random.default_rng(seed)
    c_mean = centres.mean(axis=0)
    c_rel = centres - c_mean
    radius = float(np.max(np.linalg.norm(c_rel, axis=1))) * 1.25
    # Fibonacci hemisphere for evenly distributed EEG sensors
    idx = np.arange(n_ch, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 0.88 * idx / n_ch)
    theta = np.pi * (1.0 + 5.0**0.5) * idx
    elec = np.column_stack([
        radius * np.sin(phi) * np.cos(theta),
        radius * np.sin(phi) * np.sin(theta),
        radius * np.cos(phi),
    ])
    diff = elec[:, None, :] - c_rel[None, :, :]
    dist = np.linalg.norm(diff, axis=2) + 1e-6
    # Radial dipole approximation: projection onto sensor outward normal / r^2
    normals = elec / (np.linalg.norm(elec, axis=1, keepdims=True) + 1e-12)
    lead = np.sum(diff * normals[:, None, :], axis=2) / (dist**2)
    lead -= lead.mean(axis=0, keepdims=True)
    lead /= np.linalg.norm(lead, axis=1, keepdims=True) + 1e-12
    # Tiny deterministic jitter breaks exact symmetry
    lead += rng.normal(0.0, 1e-4, size=lead.shape)
    return lead, elec


def define_yeo_proxy_networks(labels: Sequence[object]) -> Dict[str, List[int]]:
    """Map DK-68 regions into 7 canonical Yeo network proxies for source-space summaries."""
    nets: Dict[str, List[int]] = {name: [] for name in YEO_PROXY_NAMES}
    for i, lab in enumerate(labels):
        s = str(lab).lower()
        if any(k in s for k in ("cuneus", "pericalcarine", "lateraloccipital", "lingual")):
            nets["VISN"].append(i)
        elif any(k in s for k in ("precentral", "postcentral", "paracentral")):
            nets["SMN"].append(i)
        elif any(k in s for k in ("superiorparietal", "supramarginal", "bankssts")):
            nets["DAN"].append(i)
        elif any(k in s for k in ("insula", "caudalanteriorcingulate", "parsopercularis")):
            nets["ASN"].append(i)
        elif any(k in s for k in ("temporalpole", "entorhinal", "parahippocampal", "lateralorbitofrontal", "frontalpole")):
            nets["LIMN"].append(i)
        elif any(k in s for k in ("rostralmiddlefrontal", "caudalmiddlefrontal", "parstriangularis", "parsorbitalis", "inferiorparietal")):
            nets["FPN"].append(i)
        else:
            nets["DMN"].append(i)
    return nets


def make_tms_ic(nnodes: int, seed: int = 42) -> np.ndarray:
    """Create near-equilibrium ``(7, N, 1)`` initial condition for ``JansenRitTMSExpr``."""
    rng = np.random.default_rng(seed)
    ic = np.zeros((7, nnodes, 1), dtype=np.float32)
    ic[0, :, 0] = 18.0 + rng.uniform(-0.2, 0.2, nnodes)
    ic[1, :, 0] = 12.0 + rng.uniform(-0.2, 0.2, nnodes)
    ic[2, :, 0] = 0.08 + rng.uniform(-0.002, 0.002, nnodes)
    return ic


def build_tms_mosaic(
    weights_pos: np.ndarray,
    lengths_mm: np.ndarray,
    efield_w: np.ndarray,
    *,
    tau_i: float = 20.0,
    g_conn: float = 4.0,
    p_base: float = 0.12,
    stim_amp: float = 4.5,
    stim_onset_ms: float = 100.0,
    stim_width_ms: float = 5.0,
    t_cut_ms: float = 1e6,
    lesion_mask: np.ndarray | None = None,
    sim_len_ms: float = 400.0,
    dt: float = 0.5,
    tavg_period: float = 1.0,
    speed_m_s: float = 6.0,
) -> NetworkSet:
    """Build delayed DK-68 Jansen-Rit TMS ``mosaic.NetworkSet`` with single-pulse TMS and lesion gate."""
    n = weights_pos.shape[0]
    mask = np.zeros(n, dtype=np.float64) if lesion_mask is None else np.asarray(lesion_mask, dtype=np.float64)
    model = JansenRitTMSExpr(
        tau_i=np.array([tau_i]),
        p_base=np.array([p_base]),
        t_cut=np.array([t_cut_ms]),
        lesion_mask=mask.reshape(n, 1),
        variables_of_interest=("v1", "v2", "v3", "clk"),
    )
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    # Route recurrent connectivity through gated c_conn (slot 0) and direct TMS pulse through ungated c_stim (slot 1).
    sn.projections = [
        intra(sn, "v3", "c_conn", weights=weights_pos, lengths=lengths_mm, cv=speed_m_s, coupling=Linear(a=g_conn * (0.1 / 3.25)))
    ]
    stim = single_pulse_stim(
        sn,
        amplitude=stim_amp,
        onset=stim_onset_ms,
        width=stim_width_ms,
        weight=efield_w,
        target_cvar="c_stim",
        simulation_length=sim_len_ms,
    )
    sn.stimuli = [stim]
    return NetworkSet(subnets=[sn]).configure()


def run_tms_condition(
    weights_pos: np.ndarray,
    lengths_mm: np.ndarray,
    efield_w: np.ndarray,
    leadfield: np.ndarray,
    ic: np.ndarray,
    *,
    tau_i: float = 20.0,
    g_conn: float = 12.0,
    t_cut_ms: float = 1e6,
    lesion_mask: np.ndarray | None = None,
    stim_amp: float = 4.5,
    stim_onset_ms: float = 100.0,
    sim_len_ms: float = 400.0,
    subtract_sham: bool = False,
) -> Dict[str, np.ndarray | float]:
    """Execute one TMS-EEG simulation and compute source PSP, sensor EEG, LMFP, and PCIst.

    When ``subtract_sham=True`` (used for virtual dissections), subtracts a matched unstimulated
    control with the identical ``t_cut_ms`` and ``lesion_mask`` to remove the static DC equilibrium
    shift induced by severing recurrent incoming connections.
    """
    ns = build_tms_mosaic(
        weights_pos, lengths_mm, efield_w,
        tau_i=tau_i, g_conn=g_conn, p_base=0.12, stim_amp=stim_amp,
        t_cut_ms=t_cut_ms, lesion_mask=lesion_mask,
        stim_onset_ms=stim_onset_ms, sim_len_ms=sim_len_ms, dt=0.5, tavg_period=1.0,
    )
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["ctx"][0]
    psp = y[:, 0, :, 0].astype(np.float64) - y[:, 1, :, 0].astype(np.float64)
    if subtract_sham and stim_amp != 0.0:
        ns_sham = build_tms_mosaic(
            weights_pos, lengths_mm, efield_w,
            tau_i=tau_i, g_conn=g_conn, p_base=0.12, stim_amp=0.0,
            t_cut_ms=t_cut_ms, lesion_mask=lesion_mask,
            stim_onset_ms=stim_onset_ms, sim_len_ms=sim_len_ms, dt=0.5, tavg_period=1.0,
        )
        sim_sham = Simulator(nets=ns_sham, simulation_length=sim_len_ms, backend="cpp").configure()
        sim_sham.run(initial_conditions=[ic])
        _, y_sham = sim_sham.local_results["ctx"][0]
        psp_sham = y_sham[:, 0, :, 0].astype(np.float64) - y_sham[:, 1, :, 0].astype(np.float64)
        psp = psp - psp_sham
    # Baseline-center using pre-TMS window [-80, -5] ms
    t_rel = t_ms - stim_onset_ms
    base_mask = (t_rel >= -80.0) & (t_rel <= -5.0)
    resp_mask = (t_rel >= 10.0) & (t_rel <= 260.0)
    psp_c = psp - psp[base_mask].mean(axis=0, keepdims=True)
    eeg = (leadfield @ psp_c.T).T
    pcist = compute_pcist(eeg, base_mask=base_mask, resp_mask=resp_mask)
    lzc = float(np.mean(compute_lzc(eeg[resp_mask], axis=0)))
    return {
        "t_rel_ms": t_rel, "psp": psp_c, "eeg": eeg,
        "base_mask": base_mask, "resp_mask": resp_mask,
        "pcist": float(pcist), "lzc": lzc,
    }


def identify_target_hubs(psp_tn: np.ndarray, t_rel_ms: np.ndarray, target_idx: int) -> np.ndarray:
    """Identify maximally activated recurrent nodes (>= mean + 1.2 SD in 0–300 ms, plus target)."""
    win = (t_rel_ms >= 0.0) & (t_rel_ms <= 300.0)
    energy = np.sum(np.abs(psp_tn[win]), axis=0)
    thr = float(energy.mean() + 1.2 * energy.std())
    mask = (energy >= thr).astype(np.float64)
    mask[target_idx] = 1.0
    return mask


def compute_svd_eigenmodes(eeg_tc: np.ndarray, t_rel_ms: np.ndarray) -> Dict[str, np.ndarray | float]:
    """Compute SVD eigenmodes of sensor-space TEP (channels x time, Momi 2023 Fig. 5)."""
    win = (t_rel_ms >= 5.0) & (t_rel_ms <= 260.0)
    mat = eeg_tc[win].T  # (n_ch, n_t)
    t_win = t_rel_ms[win]
    u_mat, s_vals, vt_mat = np.linalg.svd(mat, full_matrices=False)
    var_exp = (s_vals**2) / max(float(np.sum(s_vals**2)), 1e-12)
    idx1 = int(np.argmax(np.abs(vt_mat[0])))
    idx2 = int(np.argmax(np.abs(vt_mat[1])))
    return {
        "t_win": t_win, "u": u_mat, "s": s_vals, "vt": vt_mat, "var_exp": var_exp,
        "lat1_ms": float(t_win[idx1]), "amp1": float(s_vals[0] * np.abs(vt_mat[0, idx1])),
        "lat2_ms": float(t_win[idx2]), "amp2": float(s_vals[1] * np.abs(vt_mat[1, idx2])),
    }


def align_svd_to_template(
    svd_res: Dict[str, np.ndarray | float],
    template_u: np.ndarray,
    n_candidates: int = 3,
    min_overlap: float = 0.5,
) -> Dict[str, np.ndarray | float]:
    """Reorder and sign-align SVD modes 1 & 2 against *template_u* via Hungarian matching."""
    n_c = min(n_candidates, svd_res["u"].shape[1])
    u_cand = svd_res["u"][:, :n_c]
    dots = template_u[:, :2].T @ u_cand
    abs_dots = np.abs(dots)
    row_ind, col_ind = optimize.linear_sum_assignment(-abs_dots)
    best_i, best_j = int(col_ind[0]), int(col_ind[1])
    overlap = (float(abs_dots[row_ind[0], best_i]), float(abs_dots[row_ind[1], best_j]))
    order = [best_i, best_j] + [k for k in range(svd_res["u"].shape[1]) if k not in (best_i, best_j)]
    u_al = svd_res["u"][:, order].copy()
    s_al = svd_res["s"][order].copy()
    vt_al = svd_res["vt"][order, :].copy()
    var_al = svd_res["var_exp"][order].copy()
    for m, orig_idx in enumerate((best_i, best_j)):
        sgn = -1.0 if dots[m, orig_idx] < 0.0 else 1.0
        u_al[:, m] *= sgn
        vt_al[m, :] *= sgn
    t_win = svd_res["t_win"]
    idx1 = int(np.argmax(np.abs(vt_al[0])))
    idx2 = int(np.argmax(np.abs(vt_al[1])))
    return {
        "t_win": t_win, "u": u_al, "s": s_al, "vt": vt_al, "var_exp": var_al,
        "lat1_ms": float(t_win[idx1]), "amp1": float(s_al[0] * np.abs(vt_al[0, idx1])),
        "lat2_ms": float(t_win[idx2]), "amp2": float(s_al[1] * np.abs(vt_al[1, idx2])),
        "overlap": overlap,
        "degenerate": bool(min(overlap) < min_overlap),
    }


def _draw_head_outline(ax: plt.Axes, elec: np.ndarray) -> None:
    """Draw a lightweight 2D head circle and nose triangle around scalp sensors."""
    r_head = float(np.max(np.hypot(elec[:, 0], elec[:, 1]))) * 1.12
    ang = np.linspace(0.0, 2.0 * np.pi, 180)
    ax.plot(r_head * np.cos(ang), r_head * np.sin(ang), color="#333333", lw=1.2, zorder=1)
    # Nose triangle at anterior (+y)
    nose_x = [-0.14 * r_head, 0.0, 0.14 * r_head]
    nose_y = [0.99 * r_head, 1.13 * r_head, 0.99 * r_head]
    ax.plot(nose_x, nose_y, color="#333333", lw=1.2, zorder=1)
    # Subtle ear arcs
    ear_t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    for sgn in (-1.0, 1.0):
        ax.plot(sgn * (r_head + 0.07 * r_head * np.cos(ear_t)), 0.16 * r_head * np.sin(ear_t), color="#333333", lw=1.0, zorder=1)
    ax.set_xlim(-1.22 * r_head, 1.22 * r_head)
    ax.set_ylim(-1.18 * r_head, 1.22 * r_head)


def plot_fig2_3_tep_overview(intact: Dict[str, object], yeo_nets: Dict[str, List[int]], elec: np.ndarray) -> plt.Figure:
    """Figs. 2–3: Sensor-space TMS-EEG butterfly plot, scalp topographies, and 7-network source traces."""
    t_rel = intact["t_rel_ms"]
    eeg = intact["eeg"]
    psp = intact["psp"]
    fig = plt.figure(figsize=(13.6, 7.2))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.32)

    ax_bf = fig.add_subplot(gs[0, :2])
    ax_bf.plot(t_rel, eeg, lw=0.7, alpha=0.65)
    ax_bf.axvline(0.0, color="#d62728", ls="--", lw=1.1, label="TMS pulse")
    ax_bf.set_xlabel("Time post-TMS (ms)"); ax_bf.set_ylabel("EEG proxy (a.u.)")
    ax_bf.set_title(f"A  64-Ch TEP Butterfly (PCIst={intact['pcist']:.2f}, LZC={intact['lzc']:.2f})", fontweight="bold", fontsize=9.5)
    ax_bf.legend(fontsize=7.5, frameon=False); ax_bf.grid(alpha=0.2)

    topo_letters = ("B", "C")
    for col, t_snap in enumerate((45.0, 110.0)):
        ax_t = fig.add_subplot(gs[0, 2 + col])
        ti = int(np.argmin(np.abs(t_rel - t_snap)))
        vmax = max(float(np.max(np.abs(eeg[ti]))), 1e-6)
        _draw_head_outline(ax_t, elec)
        sc = ax_t.scatter(elec[:, 0], elec[:, 1], c=eeg[ti], cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=64, edgecolors="#222", lw=0.4, zorder=3)
        ax_t.set_aspect("equal"); ax_t.axis("off")
        ax_t.set_title(f"{topo_letters[col]}  Scalp Topo ({t_snap:.0f} ms)", fontweight="bold", fontsize=9.5)
        fig.colorbar(sc, ax=ax_t, shrink=0.75)

    ax_n = fig.add_subplot(gs[1, :3])
    for name in YEO_PROXY_NAMES:
        idxs = yeo_nets[name]
        if idxs:
            trace = np.mean(np.abs(psp[:, idxs]), axis=1)
            ax_n.plot(t_rel, np.maximum(trace, 1e-4), lw=1.5, label=f"{name} (n={len(idxs)})")
    ax_n.axvline(0.0, color="#d62728", ls="--", lw=1.0)
    ax_n.set_yscale("log")
    ax_n.set_ylim(1e-3, 15.0)
    ax_n.set_xlabel("Time post-TMS (ms)"); ax_n.set_ylabel("Mean |PSP| (mV, log scale)")
    ax_n.set_title("D  Source-Space Propagation Across 7 Yeo Proxy Networks (DK-68)", fontweight="bold", fontsize=9.5)
    ax_n.legend(ncol=4, fontsize=7.3, frameon=False); ax_n.grid(alpha=0.2, which="both")

    ax_bar = fig.add_subplot(gs[1, 3])
    resp = intact["resp_mask"]
    aucs = [float(np.mean(np.sum(np.abs(psp[resp][:, yeo_nets[nm]]), axis=0))) if yeo_nets[nm] else 0.0 for nm in YEO_PROXY_NAMES]
    ax_bar.barh(list(YEO_PROXY_NAMES)[::-1], aucs[::-1], color="#1f77b4", alpha=0.85)
    ax_bar.set_xscale("log")
    ax_bar.set_xlabel("Response AUC (log scale)"); ax_bar.set_title("E  Network Activity", fontweight="bold", fontsize=9.5)
    ax_bar.grid(alpha=0.2, axis="x", which="both")
    fig.suptitle("Momi et al. (2023) Figs. 2–3 — Simulated Sensor & Source TMS-Evoked Potentials (Left M1, DK-68)", fontsize=11.3, fontweight="bold")
    return fig


def plot_fig4_virtual_dissection(
    conds: Dict[str, Dict[str, object]],
    target_idx: int,
) -> plt.Figure:
    """Fig. 4: Effect of early (20 ms, 50 ms) vs late (100 ms) virtual lesions on late TEP."""
    order = ("Intact", "Lesion 20 ms", "Lesion 50 ms", "Lesion 100 ms")
    colors = ("#d62728", "#1f77b4", "#ff7f0e", "#2ca02c")
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    for lbl, col in zip(order, colors):
        res = conds[lbl]
        t_rel = res["t_rel_ms"]
        lmfp = np.abs(res["psp"][:, target_idx])
        gmfp = np.sqrt(np.mean(res["eeg"] ** 2, axis=1))
        axes[0].plot(t_rel, gmfp, lw=1.7, color=col, label=lbl)
        axes[1].plot(t_rel, lmfp, lw=1.7, color=col, label=lbl)
    for ax, ylab, title in (
        (axes[0], "GMFP (a.u.)", "A  Global Mean Field Power"),
        (axes[1], "Target |PSP| (mV)", "B  Left M1 Local Response"),
    ):
        ax.axvline(0.0, color="#111", ls=":", lw=0.9)
        ax.axvspan(50.0, 200.0, color="#fef3c7", alpha=0.45, label="Late window (50–200 ms)")
        ax.set_xlabel("Time post-TMS (ms)"); ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold", fontsize=9.5)
        ax.legend(fontsize=7.3, frameon=False); ax.grid(alpha=0.2)

    late_auc = np.array([
        float(np.sum(np.sqrt(np.mean(conds[lbl]["eeg"][(conds[lbl]["t_rel_ms"] >= 50) & (conds[lbl]["t_rel_ms"] <= 200)] ** 2, axis=1))))
        for lbl in order
    ], dtype=np.float64)
    pcists = [float(conds[lbl]["pcist"]) for lbl in order]
    x = np.arange(len(order))
    rel_auc = late_auc / max(late_auc[0], 1e-12)
    rel_pci = np.array(pcists) / max(pcists[0], 1e-12)
    axes[2].bar(x - 0.18, rel_auc, 0.35, color="#1f77b4", label="Late GMFP AUC (rel.)")
    axes[2].bar(x + 0.18, rel_pci, 0.35, color="#ff7f0e", label="PCIst (rel.)")
    axes[2].axhline(1.0, color="#374151", ls="--", lw=0.9)
    axes[2].set_ylim(0.0, max(float(rel_auc.max()), float(rel_pci.max())) * 1.24)
    axes[2].set_xticks(x); axes[2].set_xticklabels([l.replace(" ", "\n") for l in order], fontsize=8)
    axes[2].set_ylabel("Normalized to Intact"); axes[2].set_title("C  Late GMFP & PCIst Relative to Intact", fontweight="bold", fontsize=9.5)
    axes[2].legend(fontsize=7.3, frameon=False, ncol=2, loc="upper center"); axes[2].grid(alpha=0.2, axis="y")
    fig.suptitle("Momi et al. (2023) Fig. 4 — Virtual Dissection (Matched Sham-Subtracted) & Late TEP/PCIst", fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig5_tau_i_svd(
    tau_vals: np.ndarray,
    svd_list: Sequence[Dict[str, object]],
    elec: np.ndarray,
    tmpl_idx: int | None = None,
) -> plt.Figure:
    """Fig. 5: SVD eigenmodes 1 & 2 and their correlation with inhibitory time constant tau_i."""
    if tmpl_idx is None:
        tmpl_idx = int(np.argmin(np.abs(np.asarray(tau_vals) - 20.0)))
    mid = svd_list[tmpl_idx]
    tau_mid = float(tau_vals[tmpl_idx])
    amp1 = np.array([float(s["amp1"]) for s in svd_list])
    amp2 = np.array([float(s["amp2"]) for s in svd_list])
    r1 = float(stats.pearsonr(tau_vals, amp1).statistic)
    r2 = float(stats.pearsonr(tau_vals, amp2).statistic)

    fig, axes = plt.subplots(1, 4, figsize=(14.6, 3.8))
    for k, (ax, col, name) in enumerate(((axes[0], "#ff7f0e", "Mode 1"), (axes[1], "#1f77b4", "Mode 2"))):
        u = mid["u"][:, k]
        vmax = max(float(np.max(np.abs(u))), 1e-6)
        _draw_head_outline(ax, elec)
        sc = ax.scatter(elec[:, 0], elec[:, 1], c=u, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=58, edgecolors="#222", lw=0.35, zorder=3)
        ax.set_aspect("equal"); ax.axis("off")
        prefix = "A  " if k == 0 else "B  "
        ax.set_title(f"{prefix}{name} Topo (τi={tau_mid:.0f} ms, {mid['var_exp'][k]*100:.1f}%)", fontweight="bold", fontsize=8.8)
        fig.colorbar(sc, ax=ax, shrink=0.78)

    axes[2].plot(mid["t_win"], mid["s"][0] * mid["vt"][0], color="#ff7f0e", lw=1.8, label=f"Mode 1 ({mid['lat1_ms']:.0f} ms)")
    axes[2].plot(mid["t_win"], mid["s"][1] * mid["vt"][1], color="#1f77b4", lw=1.8, label=f"Mode 2 ({mid['lat2_ms']:.0f} ms)")
    axes[2].set_xlabel("Time post-TMS (ms)"); axes[2].set_ylabel("Temporal loading")
    axes[2].set_title(f"C  Temporal Modes (τi={tau_mid:.0f} ms)", fontweight="bold", fontsize=9.0)
    axes[2].legend(fontsize=7.5, frameon=False); axes[2].grid(alpha=0.2)

    a1n = amp1 / max(amp1.max(), 1e-12)
    a2n = amp2 / max(amp2.max(), 1e-12)
    axes[3].plot(tau_vals, a1n, "o-", color="#ff7f0e", lw=1.6, label=f"Mode 1 (r={r1:.2f})")
    axes[3].plot(tau_vals, a2n, "s-", color="#1f77b4", lw=1.6, label=f"Mode 2 (r={r2:.2f})")
    axes[3].axvline(tau_mid, color="#555555", ls=":", lw=1.0, alpha=0.8)
    # Annotate resonant Mode-2 spike near tau_i = 23 ms if present
    spike_idx = int(np.argmax(a2n))
    if abs(float(tau_vals[spike_idx]) - tau_mid) >= 1.0:
        axes[3].annotate(
            f"spike\n({tau_vals[spike_idx]:.0f} ms)",
            xy=(float(tau_vals[spike_idx]), float(a2n[spike_idx])),
            xytext=(float(tau_vals[spike_idx]) + 1.5, float(a2n[spike_idx]) - 0.16),
            fontsize=6.8, color="#1f77b4",
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.9),
        )
    axes[3].set_xlabel(r"Inhibitory $\tau_i$ (ms)"); axes[3].set_ylabel("Peak amplitude (norm.)")
    axes[3].set_title(r"D  Eigenmode Amplitude vs $\tau_i$", fontweight="bold", fontsize=9.2)
    axes[3].legend(fontsize=7.5, frameon=False, loc="center right"); axes[3].grid(alpha=0.2)
    fig.suptitle("Momi et al. (2023) Fig. 5 — Inhibitory Synaptic Time Constant Modulates Early vs Late TEPs", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig
