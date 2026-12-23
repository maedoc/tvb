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
"""Luppi et al. (2022) GABA-A modulated DMF & connectome replacement helpers.

Note:
    The cached CC-BY 4.0 full text (``~/.cache/tvb_paper_reproductions/luppi2022/paper.pdf``)
    is Luppi et al. (2022), *Communications Biology*, 5, 384:
    "Whole-brain modelling identifies distinct but convergent paths to unconsciousness
    in anaesthesia and disorders of consciousness".
    https://doi.org/10.1038/s42003-022-03330-y
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root
from scipy.stats import pearsonr

from tvb.analyzers.fcd import balance_fic_analytical, compute_sw_fcd, fcd_ks_distance
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.simulator import integrators
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra

from .data_utils import load_dk68_connectome

DMF_TABLE3 = {
    "I_o": 0.382,
    "W_e": 1.0,
    "W_i": 0.7,
    "w_p": 1.4,
    "J_N": 0.15,
    "I_thr_e": 0.403,
    "I_thr_i": 0.288,
    "g_e": 310.0,
    "g_i": 615.0,
    "d_e": 0.16,
    "d_i": 0.087,
    "gamma_e": 0.000641,
    "gamma_i": 0.001,
    "tau_e": 100.0,
    "tau_i": 10.0,
    "sigma": 0.01,
}


def build_luppi_dmf_model_cls():
    """Return declarative ``ExprModel`` matching Luppi et al. (2022) Eqs. (1)-(7)."""
    return ExprModel.from_equations(
        "LuppiDMFGABA2022",
        state_vars=("S_e", "S_i"),
        params={
            "G": (1.5, 0.0, 5.0),
            "s_I": (0.0, 0.0, 1.5),
            "d_gaba": (0.5, 0.0, 1.0),
            "J_i": (1.0, 0.0, 10.0),
            "I_o": (0.382, 0.0, 1.0),
            "W_e": (1.0, 0.0, 5.0),
            "W_i": (0.7, 0.0, 5.0),
            "w_p": (1.4, 0.0, 5.0),
            "J_N": (0.15, 0.0, 1.0),
            "g_e": (310.0, 1.0, 1000.0),
            "g_i": (615.0, 1.0, 2000.0),
            "I_thr_e": (0.403, 0.0, 1.0),
            "I_thr_i": (0.288, 0.0, 1.0),
            "d_e": (0.16, 0.01, 1.0),
            "d_i": (0.087, 0.01, 1.0),
            "gamma_e": (0.000641, 1e-5, 0.01),
            "gamma_i": (0.001, 1e-5, 0.01),
            "tau_e": (100.0, 1.0, 500.0),
            "tau_i": (10.0, 1.0, 200.0),
        },
        intermediates=(
            ("I_e", "W_e * I_o + w_p * J_N * S_e + G * J_N * coupling[0] - J_i * S_i"),
            ("I_i", "W_i * I_o + J_N * S_e - S_i"),
            ("xe", "g_e * (I_e - I_thr_e)"),
            ("r_e", "(1.0 / d_e + 0.5 * xe) if abs(d_e * xe) < 1e-5 else (xe / (1.0 - exp(-d_e * xe)))"),
            ("g_nm", "1.0 + s_I * d_gaba"),
            ("xi", "g_nm * g_i * (I_i - I_thr_i)"),
            ("r_i", "(1.0 / d_i + 0.5 * xi) if abs(d_i * xi) < 1e-5 else (xi / (1.0 - exp(-d_i * xi)))"),
        ),
        equations={
            "S_e": "-(S_e / tau_e) + (1.0 - S_e) * gamma_e * r_e",
            "S_i": "-(S_i / tau_i) + gamma_i * r_i",
        },
        cvar=[0],
        voi=["S_e", "S_i"],
        ranges={"S_e": (0.0, 1.0), "S_i": (0.0, 1.0)},
        boundaries={"S_e": (0.0, 1.0), "S_i": (0.0, 1.0)},
        doc="DMF with Feedback Inhibition Control and PET-informed GABA-A gain (Luppi et al., 2022).",
    )


LuppiDMFModel = build_luppi_dmf_model_cls()


def load_healthy_dk68() -> Dict[str, object]:
    """Load TVB DK-68 connectome scaled to [0, 0.2] max weight matching FastDMF."""
    base = load_dk68_connectome(speed_m_s=10.0)
    w_raw = np.asarray(base["weights_raw"], dtype=np.float64)
    w_sym = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(w_sym, 0.0)
    w_norm = 0.2 * (w_sym / max(float(w_sym.max()), 1e-12))
    return {
        "weights": w_norm,
        "lengths_mm": np.asarray(base["lengths_mm"], dtype=np.float64),
        "labels": base["labels"],
        "centres": base["centres"],
        "speed_m_s": 10.0,
    }


def make_gaba_proxy_maps(sc: Dict[str, object], seed: int = 2022) -> Dict[str, np.ndarray]:
    """Build smooth cortical GABA-A proxy map in [0, 1], scrambled, and uniform nulls."""
    centres = np.asarray(sc["centres"], dtype=np.float64)
    # TVB connectivity_68.zip uses a PLS coordinate frame:
    #   axis 0: Anterior-Posterior (l_frontalpole=27.1 -> l_lateraloccipital=177.3)
    #   axis 1: Right-Left         (r_middletemporal=54.7 -> l_middletemporal=158.2)
    #   axis 2: Inferior-Superior  (l_entorhinal=2.8 -> r_caudalmiddlefrontal=75.3)
    # Smooth anterior-posterior (1 - x_norm peaks anteriorly) + dorsoventral gradient
    # approximating cortical BZR density.
    ap_norm = (centres[:, 0] - centres[:, 0].min()) / (np.ptp(centres[:, 0]) + 1e-12)
    z_norm = (centres[:, 2] - centres[:, 2].min()) / (np.ptp(centres[:, 2]) + 1e-12)
    raw = 0.65 * (1.0 - ap_norm) + 0.35 * z_norm
    raw_z = (raw - raw.mean()) / (raw.std() + 1e-12)
    d_true = (raw_z - raw_z.min()) / (np.ptp(raw_z) + 1e-12)
    # Autocorrelation-preserving null via distance-weighted smoothing of a random field
    rng = np.random.default_rng(seed)
    dist = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=2)
    kern = np.exp(-0.5 * (dist / 28.0) ** 2)
    rand_sm = kern @ rng.standard_normal(centres.shape[0])
    d_scr = (rand_sm - rand_sm.min()) / (np.ptp(rand_sm) + 1e-12)
    # Preserve empirical mean and range roughly by rank-matching true values
    order_scr = np.argsort(rand_sm)
    d_scr_matched = np.empty_like(d_true)
    d_scr_matched[order_scr] = np.sort(d_true)
    d_uni = np.full_like(d_true, float(np.mean(d_true)))
    return {"true": d_true, "scrambled": d_scr_matched, "uniform": d_uni}


def _sym_upper_weights(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    iu = np.triu_indices(w.shape[0], k=1)
    return iu[0], iu[1], np.asarray(w[iu], dtype=np.float64)


def make_weight_preserving_random(w: np.ndarray, seed: int = 11) -> np.ndarray:
    """Create symmetric random connectome preserving exact edge weight distribution."""
    rng = np.random.default_rng(seed)
    n = w.shape[0]
    ri, ci, vals = _sym_upper_weights(w)
    perm = rng.permutation(vals)
    out = np.zeros((n, n), dtype=np.float64)
    out[ri, ci] = perm
    out[ci, ri] = perm
    return out


def make_weight_preserving_lattice(w: np.ndarray) -> np.ndarray:
    """Create symmetric regular ring-lattice connectome with identical weight distribution."""
    n = w.shape[0]
    ri, ci, vals = _sym_upper_weights(w)
    ring_d = np.minimum(np.abs(ri - ci), n - np.abs(ri - ci))
    order_pos = np.argsort(ring_d, kind="mergesort")
    sorted_vals = np.sort(vals)[::-1]
    out = np.zeros((n, n), dtype=np.float64)
    out[ri[order_pos], ci[order_pos]] = sorted_vals
    out[ci[order_pos], ri[order_pos]] = sorted_vals
    return out


def make_virtual_doc_connectome(w: np.ndarray, frac_rewire: float = 0.65, atten: float = 0.85, seed: int = 21) -> np.ndarray:
    """Create proxy DOC consensus connectome (partial edge randomization + tract loss)."""
    w_rnd = make_weight_preserving_random(w, seed=seed)
    w_doc = ((1.0 - frac_rewire) * w + frac_rewire * w_rnd) * atten
    np.fill_diagonal(w_doc, 0.0)
    return w_doc


def compute_fic_for_weights(w: np.ndarray, g: float) -> np.ndarray:
    """Compute Deco et al. (2014) analytical Feedback Inhibition Control J_n^FIC."""
    j_fic = balance_fic_analytical(w, G=g)
    return np.clip(np.asarray(j_fic, dtype=np.float64), 0.1, 10.0)


def build_luppi_net(
    w: np.ndarray,
    g: float,
    s_i: float,
    d_gaba: np.ndarray,
    j_fic: np.ndarray,
    dt: float = 1.0,
    sigma: float = 0.01,
    seed: int = 42,
) -> NetworkSet:
    """Build 68-node zero-delay DMF ``mosaic`` NetworkSet with per-node J_FIC and d_GABA."""
    n = w.shape[0]
    model = LuppiDMFModel(
        G=np.array([g]),
        s_I=np.array([s_i]),
        d_gaba=np.asarray(d_gaba, dtype=np.float64).reshape(n, 1),
        J_i=np.asarray(j_fic, dtype=np.float64).reshape(n, 1),
        variables_of_interest=("S_e", "S_i"),
    )
    # Euler-Maruyama noise: Table 3 sigma=0.01 (sqrt(2*nsig) = sigma => nsig = 0.5*sigma^2)
    d_var = 0.5 * (sigma ** 2)
    nsig = np.array([d_var, d_var], dtype=np.float64)[:, None, None]
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=dt, noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed)
        ),
        nnodes=n,
    )
    sn.projections = [intra(sn, "S_e", "S_e", weights=w, coupling=Linear(a=1.0))]
    return NetworkSet(subnets=[sn]).configure()


def make_dmf_ic(n_nodes: int = 68, s_e0: float = 0.15, s_i0: float = 0.15) -> np.ndarray:
    """Create steady-state-like initial condition for (S_e, S_i)."""
    ic = np.zeros((2, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = s_e0
    ic[1, :, 0] = s_i0
    return ic


def firing_rate_from_se(s_e: np.ndarray, w: np.ndarray, g: float, s_i_e: np.ndarray, j_fic: np.ndarray) -> np.ndarray:
    """Approximate excitatory firing rate r_E(t) from S_e(t), S_i(t) for BW BOLD drive."""
    p = DMF_TABLE3
    i_e = p["W_e"] * p["I_o"] + p["w_p"] * p["J_N"] * s_e + g * p["J_N"] * (s_e @ w.T) - s_i_e * j_fic[None, :]
    xe = p["g_e"] * (i_e - p["I_thr_e"])
    denom = 1.0 - np.exp(-np.clip(p["d_e"] * xe, -40.0, 40.0))
    return np.where(np.abs(p["d_e"] * xe) < 1e-5, 1.0 / p["d_e"] + 0.5 * xe, xe / denom)


def se_batch_to_bold_fcd(
    s_e_batch: np.ndarray,
    s_i_batch: np.ndarray,
    w: np.ndarray,
    g: float,
    j_fic: np.ndarray,
    dt_sample_ms: float = 20.0,
    tr_ms: float = 2000.0,
    burn_tr: int = 12,
    win_tr: int = 16,
    step_tr: int = 2,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Convert a batch of (S_e, S_i) traces to BOLD and sliding-window FCD vectors."""
    fcd_mats, fcd_vecs = [], []
    for k in range(s_e_batch.shape[0]):
        r_e = firing_rate_from_se(s_e_batch[k], w, g, s_i_batch[k], j_fic)
        bw_out = apply_balloon_windkessel(r_e, dt_ms=dt_sample_ms, tr_ms=tr_ms, preset="stephan2007_3t")
        bold = bw_out[1] if isinstance(bw_out, tuple) else bw_out
        b_tail = np.asarray(bold[burn_tr:], dtype=np.float64)
        mat, vals = compute_sw_fcd(b_tail, window_size=win_tr, window_step=step_tr, tr_s=tr_ms / 1000.0, band=(0.01, 0.09))
        fcd_mats.append(mat)
        fcd_vecs.append(vals)
    return fcd_mats, fcd_vecs


def run_fcd_ensemble(
    w: np.ndarray,
    g: float,
    s_i: float,
    d_gaba: np.ndarray,
    j_fic: np.ndarray,
    seeds: Sequence[int],
    n_steps: int = 180000,
    dt: float = 1.0,
    m_period: int = 20,
    win_tr: int = 16,
    step_tr: int = 2,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run multi-seed DMF ensemble via ``nb.sweep`` and return BOLD FCD matrices/vectors."""
    net = build_luppi_net(w, g=g, s_i=s_i, d_gaba=d_gaba, j_fic=j_fic, dt=dt)
    sw = nb.sweep(
        net, n_steps, seeds=list(seeds), initial_states=[make_dmf_ic(w.shape[0])],
        monitor_period=m_period, device="cpu",
    )
    se = np.asarray(sw.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
    si = np.asarray(sw.tavg["ctx"][:, :, 1, :, 0], dtype=np.float64)
    return se_batch_to_bold_fcd(
        se, si, w, g, j_fic, dt_sample_ms=dt * m_period, tr_ms=2000.0, win_tr=win_tr, step_tr=step_tr
    )


def _dmf_f_val(curr: np.ndarray, gain: float, ithr: float, dval: float) -> np.ndarray:
    x = gain * (curr - ithr)
    ex = np.exp(-np.clip(dval * x, -40.0, 40.0))
    return np.where(np.abs(dval * x) < 1e-5, 1.0 / dval + 0.5 * x, x / (1.0 - ex))


def _dmf_df_di(curr: np.ndarray, gain: float, ithr: float, dval: float) -> np.ndarray:
    x = gain * (curr - ithr)
    ex = np.exp(-np.clip(dval * x, -40.0, 40.0))
    num = (1.0 - ex) - x * dval * ex
    den = np.maximum((1.0 - ex) ** 2, 1e-12)
    return np.where(np.abs(dval * x) < 1e-5, 0.5 * gain, gain * num / den)


def solve_dmf_fixed_point(
    w: np.ndarray,
    g: float,
    j_fic: np.ndarray,
    s_init: float = 0.16,
    n_warmup: int = 3000,
    dt_step: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve per-node deterministic DMF fixed point ``(S_e*, S_i*)`` for connectome *w*."""
    p = DMF_TABLE3
    n = w.shape[0]
    j_v = np.broadcast_to(np.asarray(j_fic, dtype=np.float64).ravel(), (n,))

    def _rhs(se: np.ndarray, si: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        i_e = p["W_e"] * p["I_o"] + p["w_p"] * p["J_N"] * se + g * p["J_N"] * (w @ se) - j_v * si
        i_i = p["W_i"] * p["I_o"] + p["J_N"] * se - si
        re = _dmf_f_val(i_e, p["g_e"], p["I_thr_e"], p["d_e"])
        ri = _dmf_f_val(i_i, p["g_i"], p["I_thr_i"], p["d_i"])
        return -se / p["tau_e"] + (1.0 - se) * p["gamma_e"] * re, -si / p["tau_i"] + p["gamma_i"] * ri

    se_w = np.full(n, s_init, dtype=np.float64)
    si_w = np.full(n, s_init, dtype=np.float64)
    for _ in range(n_warmup):
        dse, dsi = _rhs(se_w, si_w)
        se_w = np.clip(se_w + dt_step * dse, 0.0, 1.0)
        si_w = np.clip(si_w + dt_step * dsi, 0.0, 1.0)
        if max(float(np.max(np.abs(dse))), float(np.max(np.abs(dsi)))) < 1e-8:
            break

    def _resid(z: np.ndarray) -> np.ndarray:
        dse, dsi = _rhs(z[:n], z[n:])
        return np.concatenate([dse, dsi])

    sol = root(_resid, np.concatenate([se_w, si_w]), method="hybr", options={"maxfev": 10000})
    if sol.success and np.max(np.abs(sol.fun)) < 1e-6:
        return np.clip(sol.x[:n], 0.0, 1.0), np.clip(sol.x[n:], 0.0, 1.0)
    return se_w, si_w


def compute_dmf_jacobian_evals(
    w: np.ndarray,
    g: float,
    j_fic: np.ndarray,
    s_e0: np.ndarray | float | None = None,
    s_i0: np.ndarray | float | None = None,
) -> np.ndarray:
    """Compute linearized 2N x 2N Jacobian eigenvalues at each connectome's true fixed point (Supp Fig. 6)."""
    p = DMF_TABLE3
    n = w.shape[0]
    if s_e0 is None or s_i0 is None:
        se_fp, si_fp = solve_dmf_fixed_point(w, g, j_fic)
    else:
        se_fp = np.broadcast_to(np.asarray(s_e0, dtype=np.float64).ravel(), (n,))
        si_fp = np.broadcast_to(np.asarray(s_i0, dtype=np.float64).ravel(), (n,))
    j_v = np.broadcast_to(np.asarray(j_fic, dtype=np.float64).ravel(), (n,))
    i_e = p["W_e"] * p["I_o"] + p["w_p"] * p["J_N"] * se_fp + g * p["J_N"] * (w @ se_fp) - j_v * si_fp
    i_i = p["W_i"] * p["I_o"] + p["J_N"] * se_fp - si_fp

    re0 = _dmf_f_val(i_e, p["g_e"], p["I_thr_e"], p["d_e"])
    dfe = _dmf_df_di(i_e, p["g_e"], p["I_thr_e"], p["d_e"])
    dfi = _dmf_df_di(i_i, p["g_i"], p["I_thr_i"], p["d_i"])

    j_ee = np.diag(-1.0 / p["tau_e"] - p["gamma_e"] * re0 + (1.0 - se_fp) * p["gamma_e"] * dfe * p["w_p"] * p["J_N"])
    j_ee += ((1.0 - se_fp) * p["gamma_e"] * dfe * g * p["J_N"])[:, None] * w
    j_ei = np.diag(-(1.0 - se_fp) * p["gamma_e"] * dfe * j_v)
    j_ie = np.diag(p["gamma_i"] * dfi * p["J_N"])
    j_ii = np.diag(-1.0 / p["tau_i"] - p["gamma_i"] * dfi)
    jac = np.block([[j_ee, j_ei], [j_ie, j_ii]])
    return np.linalg.eigvals(jac)


def plot_fig1_inputs(
    sc: Dict[str, object],
    maps: Dict[str, np.ndarray],
    j_fic: np.ndarray,
) -> plt.Figure:
    """Fig. 1: DK-68 SC, proxy GABA-A maps (true/scrambled/uniform), and J_FIC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    im = axes[0].imshow(sc["weights"], cmap="viridis")
    axes[0].set_title("A  Healthy DK-68 SC", fontweight="bold")
    axes[0].set_xlabel("Region"); axes[0].set_ylabel("Region")
    fig.colorbar(im, ax=axes[0], shrink=0.82)

    idx = np.arange(len(j_fic))
    axes[1].plot(idx, maps["true"], color="#1f77b4", lw=1.6, label="Proxy GABA-A")
    axes[1].plot(idx, maps["scrambled"], color="#ff7f0e", lw=1.0, alpha=0.8, label="Scrambled")
    axes[1].plot(idx, maps["uniform"], color="#7f7f7f", ls="--", lw=1.4, label="Uniform mean")
    axes[1].set_title("B  Cortical GABA-A Maps (Normalized)", fontweight="bold")
    axes[1].set_xlabel("Region"); axes[1].set_ylabel("d_GABA")
    axes[1].legend(frameon=False, fontsize=8); axes[1].grid(alpha=0.2)

    axes[2].bar(idx, j_fic, color="#2ca02c", alpha=0.85, width=0.8)
    axes[2].set_title(r"C  Analytical FIC ($J_n^{\mathrm{FIC}}$)", fontweight="bold")
    axes[2].set_xlabel("Region"); axes[2].set_ylabel(r"$J_n^{\mathrm{FIC}}$")
    axes[2].grid(alpha=0.2, axis="y")
    fig.suptitle("Luppi et al. (2022) Fig. 1 — Multimodal DMF Inputs (Proxy GABA-A Map)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_figs23_gaba_modulation(
    g_vals: np.ndarray,
    ks_g: np.ndarray,
    si_vals: np.ndarray,
    ks_si_prop: np.ndarray,
    ks_awake_vs_prop: Tuple[np.ndarray, np.ndarray],
    ks_map_controls: Dict[str, np.ndarray],
) -> plt.Figure:
    """Supp Fig. 1, Fig. 2, and Fig. 3: G calibration, s_I fit, and map specificity."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    axes[0, 0].plot(g_vals, ks_g, "o-", color="#1f77b4", lw=2.0)
    best_g = float(g_vals[int(np.argmin(ks_g))])
    axes[0, 0].axvline(best_g, color="#d62728", ls="--", lw=1.0, label=f"Best G={best_g:.2f}")
    axes[0, 0].set_title("A  Global Coupling Calibration (Supp Fig. 1)", fontweight="bold")
    axes[0, 0].set_xlabel("Global coupling G"); axes[0, 0].set_ylabel("FCD KS-distance")
    axes[0, 0].legend(frameon=False); axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(si_vals, ks_si_prop, "s-", color="#9467bd", lw=2.0)
    best_si = float(si_vals[int(np.argmin(ks_si_prop))])
    axes[0, 1].axvline(best_si, color="#d62728", ls="--", lw=1.0, label=f"Best s_I={best_si:.2f}")
    axes[0, 1].set_title("B  Inhibitory Gain Sweep vs Propofol FCD", fontweight="bold")
    axes[0, 1].set_xlabel("Inhibitory gain scaling s_I"); axes[0, 1].set_ylabel("KS-distance to propofol")
    axes[0, 1].legend(frameon=False); axes[0, 1].grid(alpha=0.25)

    bp1 = axes[1, 0].boxplot([ks_awake_vs_prop[0], ks_awake_vs_prop[1]], patch_artist=True)
    for patch, col in zip(bp1["boxes"], ["#6baed6", "#969696"]):
        patch.set_facecolor(col)
    axes[1, 0].set_xticks([1, 2])
    axes[1, 0].set_xticklabels(["Awake s_I", "Propofol s_I"])
    axes[1, 0].set_ylabel("KS-distance to propofol")
    axes[1, 0].set_title("C  Fig. 2b — Virtual Anaesthesia Fit", fontweight="bold")
    axes[1, 0].grid(alpha=0.2, axis="y")

    labels = ["True GABA-A", "Scrambled", "Uniform"]
    data = [ks_map_controls["true"], ks_map_controls["scrambled"], ks_map_controls["uniform"]]
    bp2 = axes[1, 1].boxplot(data, patch_artist=True)
    for patch, col in zip(bp2["boxes"], ["#2ca02c", "#ff7f0e", "#bdbdbd"]):
        patch.set_facecolor(col)
    axes[1, 1].set_xticks([1, 2, 3])
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylabel("KS-distance to propofol")
    axes[1, 1].set_title("D  Fig. 3 — Regional Map Specificity", fontweight="bold")
    axes[1, 1].grid(alpha=0.2, axis="y")
    fig.suptitle("Luppi et al. (2022) Figs. 2–3 — GABA-A Inhibitory Gain Modulation", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_figs46_connectome_replacement(
    delta_doc: Dict[str, np.ndarray],
    delta_prop: Dict[str, np.ndarray],
    evals_map: Dict[str, np.ndarray],
) -> plt.Figure:
    """Figs. 4, 6 & Supp Fig. 6: ΔKS connectome replacement and Jacobian spectra."""
    order = ["healthy", "doc", "random", "lattice"]
    names = ["Healthy", "Virtual DOC", "Random", "Lattice"]
    cols = ["#1f77b4", "#d62728", "#ff7f0e", "#2ca02c"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    bp0 = axes[0].boxplot([delta_doc[k] for k in order], patch_artist=True)
    for p, c in zip(bp0["boxes"], cols):
        p.set_facecolor(c)
    axes[0].axhline(0.0, color="#111", ls="--", lw=0.9)
    axes[0].set_xticks([1, 2, 3, 4]); axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].set_ylabel("KS(DOC) − KS(Awake)")
    axes[0].set_title("A  Fig. 4 — Replacement vs DOC Target", fontweight="bold")
    axes[0].grid(alpha=0.2, axis="y")

    bp1 = axes[1].boxplot([delta_prop[k] for k in order], patch_artist=True)
    for p, c in zip(bp1["boxes"], cols):
        p.set_facecolor(c)
    axes[1].axhline(0.0, color="#111", ls="--", lw=0.9)
    axes[1].set_xticks([1, 2, 3, 4]); axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].set_ylabel("KS(Propofol) − KS(Awake)")
    axes[1].set_title("B  Fig. 6 — Generalization to Propofol", fontweight="bold")
    axes[1].grid(alpha=0.2, axis="y")

    re_h_slow = np.sort(np.real(evals_map["healthy"]))[len(evals_map["healthy"]) // 2 :]
    for k, name, c in zip(order, names, cols):
        re_k_slow = np.sort(np.real(evals_map[k]))[len(evals_map[k]) // 2 :]
        r_val = float(pearsonr(re_h_slow, re_k_slow).statistic)
        axes[2].plot(re_k_slow, color=c, lw=1.6, label=f"{name} (r={r_val:.2f})")
    axes[2].set_xlabel("Slow (E) eigenvalue index (sorted)"); axes[2].set_ylabel("Re(λ) (ms⁻¹)")
    axes[2].set_title("C  Supp Fig. 6 — FP Jacobian Spectrum", fontweight="bold")
    axes[2].legend(frameon=False, fontsize=8); axes[2].grid(alpha=0.2)
    fig.suptitle("Luppi et al. (2022) Figs. 4, 6 & S6 — Connectome Replacement Analysis", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig
