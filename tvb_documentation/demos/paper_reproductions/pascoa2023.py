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
"""Páscoa dos Santos et al. (2023) E-I homeostasis in lesioned cortical networks.

Reference:
    Páscoa dos Santos, F., Vohryzek, J., Verschure, P. F. M. J., Graham, L. J., &
    Cagnan, H. (2023). Multiscale effects of excitatory-inhibitory homeostasis in
    lesioned cortical networks: A computational study. PLOS Computational Biology,
    19(7), e1011279. https://doi.org/10.1371/journal.pcbi.1011279
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, signal, stats

from tvb.analyzers.fcd import compute_fc, compute_sw_fcd
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.analyzers.phase_synchrony import compute_kuramoto_order
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

# Paper Table 1 parameters (time in ms).
WC_HOMEO_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "tau_E": (2.5, 0.5, 20.0),
    "tau_I": (5.0, 0.5, 30.0),
    "c_EE": (3.5, 0.0, 10.0),
    "c_IE": (3.75, 0.0, 10.0),
    "P": (0.31, -1.0, 2.0),
    "mu": (1.0, -2.0, 4.0),
    "sigma": (0.25, 0.05, 2.0),
    "tau_homeo": (250.0, 50.0, 5000.0),
    "C": (4.07, 0.0, 20.0),
    "rho": (0.20, 0.05, 0.45),
    "adapt_on": (1.0, 0.0, 1.0),
}

WilsonCowanHomeoExpr = models.ExprModel.from_equations(
    "WilsonCowanHomeoExpr",
    state_vars=("rE", "rI", "cEI"),
    params=WC_HOMEO_PARAMS,
    intermediates=(
        ("x_e", "c_EE * rE - cEI * rI + C * coupling[0] + P"),
        ("x_i", "c_IE * rE"),
        ("f_e", "1.0 / (1.0 + exp(-(x_e - mu) / sigma))"),
        ("f_i", "1.0 / (1.0 + exp(-(x_i - mu) / sigma))"),
    ),
    equations={
        "rE": "(-rE + f_e) / tau_E",
        "rI": "(-rI + f_i) / tau_I",
        "cEI": "adapt_on * rI * (rE - rho) / tau_homeo",
    },
    cvar=[0],
    ranges={"rE": (0.0, 1.0), "rI": (0.0, 1.0), "cEI": (0.0, 12.0)},
    boundaries={"rE": (0.0, 1.0), "rI": (0.0, 1.0), "cEI": (0.0, 20.0)},
    voi=("rE", "rI", "cEI"),
    doc=(
        "Wilson-Cowan cortical model with local inhibitory synaptic scaling (E-I homeostasis), "
        "Eqs. (1)-(3) of Páscoa dos Santos et al. (2023, PLOS Comp Biol 19:e1011279). "
        "Note: HeunStochastic applies TVB Additive noise outside F(...) on (rE, rI), "
        "whereas paper Eq. (1) places xi(t) inside F[... + xi(t)]."
    ),
)

EXAMPLE_LESIONS = ("r_superiorfrontal", "l_precentral", "l_parahippocampal")


def prepare_heterogeneous_sc(dk68: Dict[str, object]) -> Tuple[np.ndarray, float]:
    """Scale raw DK-68 SC to mean node strength 1.0 and return conduction speed for 4 ms mean delay."""
    w_raw = np.array(dk68["weights_raw"], dtype=np.float64, copy=True)
    w_sym = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(w_sym, 0.0)
    mean_str = float(np.mean(w_sym.sum(axis=1)))
    w_scaled = w_sym / max(mean_str, 1e-12)
    lengths = np.asarray(dk68["lengths_mm"], dtype=np.float64)
    nz = lengths[w_scaled > 0]
    mean_len_mm = float(np.mean(nz)) if nz.size > 0 else 60.0
    # speed (m/s) = mean_len_mm / mean_delay_ms (4 ms mean delay from Paper Fig. 2)
    speed_m_s = float(np.clip(mean_len_mm / 4.0, 5.0, 35.0))
    return w_scaled, speed_m_s


def apply_node_lesion(weights: np.ndarray, node_idx: int) -> np.ndarray:
    """Zero all incoming and outgoing structural weights for *node_idx* (gray-matter lesion)."""
    w_les = np.array(weights, dtype=np.float64, copy=True)
    w_les[node_idx, :] = 0.0
    w_les[:, node_idx] = 0.0
    return w_les


def analytic_cei_init(weights: np.ndarray, C: float, rho: float = 0.20) -> np.ndarray:
    """Analytical steady-state ``c_EI*`` estimate for rapid homeostatic initialization."""
    c_ee, c_ie, p_ext, mu, sigma = 3.5, 3.75, 0.31, 1.0, 0.25
    r_i = 1.0 / (1.0 + np.exp(-(c_ie * rho - mu) / sigma))
    logit = mu - sigma * np.log(1.0 / np.clip(rho, 0.01, 0.99) - 1.0)
    strength = weights.sum(axis=1)
    c_ei = (c_ee * rho + C * strength * rho + p_ext - logit) / max(r_i, 1e-6)
    return np.clip(c_ei, 0.1, 15.0)


def build_wc_homeo_mosaic(
    weights: np.ndarray,
    lengths_mm: np.ndarray,
    *,
    C: float = 4.07,
    rho: float = 0.20,
    speed_m_s: float = 15.0,
    tau_homeo: float = 250.0,
    adapt_on: float = 1.0,
    dt: float = 0.2,
    noise_std: float = 0.1,
    tavg_period: float = 2.0,
    seed: int = 42,
) -> NetworkSet:
    """Build a delayed Wilson-Cowan E-I homeostasis ``mosaic.NetworkSet``."""
    model = WilsonCowanHomeoExpr(
        C=np.array([C]),
        rho=np.array([rho]),
        tau_homeo=np.array([tau_homeo]),
        adapt_on=np.array([adapt_on]),
        variables_of_interest=("rE", "rI", "cEI"),
    )
    if noise_std > 0.0:
        # TVB Additive uses g(x) = sqrt(2 * nsig) => nsig = 0.5 * noise_std^2
        # Paper variance 0.01 (noise_std=0.1) maps to nsig = 0.005.
        # Note: applied outside sigmoid F(...) on rE, rI rather than inside F[... + xi(t)] (Eq. 1).
        d_var = 0.5 * (noise_std ** 2)
        nsig = np.array([d_var, d_var, 0.0])[:, None, None]
        scheme = integrators.HeunStochastic(
            dt=dt, noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed)
        )
    else:
        scheme = integrators.HeunDeterministic(dt=dt)
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=scheme,
        nnodes=int(weights.shape[0]),
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    sn.projections = [
        intra(sn, "rE", "rE", weights=weights, lengths=lengths_mm, cv=speed_m_s, coupling=Linear(a=1.0))
    ]
    return NetworkSet(subnets=[sn]).configure()


def make_wc_ic(weights: np.ndarray, C: float, rho: float = 0.20, c_ei: np.ndarray | None = None) -> np.ndarray:
    """Construct ``(3, N, 1)`` float32 initial condition for ``WilsonCowanHomeoExpr``."""
    n = weights.shape[0]
    ic = np.zeros((3, n, 1), dtype=np.float32)
    ic[0, :, 0] = float(rho)
    ic[1, :, 0] = float(1.0 / (1.0 + np.exp(-(3.75 * rho - 1.0) / 0.25)))
    ic[2, :, 0] = (analytic_cei_init(weights, C, rho) if c_ei is None else c_ei).astype(np.float32)
    return ic


def simulate_stage(
    weights: np.ndarray,
    lengths_mm: np.ndarray,
    *,
    C: float,
    rho: float,
    speed_m_s: float,
    c_ei_init: np.ndarray,
    adapt_on: float,
    sim_len_ms: float,
    tau_homeo: float = 250.0,
    dt: float = 0.2,
    tavg_period: float = 2.0,
    noise_std: float = 0.1,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run one homeostasis-ON (equilibration) or frozen (recording) stage in C++."""
    ns = build_wc_homeo_mosaic(
        weights, lengths_mm, C=C, rho=rho, speed_m_s=speed_m_s,
        tau_homeo=tau_homeo, adapt_on=adapt_on, dt=dt, noise_std=noise_std,
        tavg_period=tavg_period, seed=seed,
    )
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=[make_wc_ic(weights, C, rho, c_ei_init)])
    t_ms, y = sim.local_results["ctx"][0]
    return {
        "t_ms": t_ms.astype(np.float64),
        "rE": y[:, 0, :, 0].astype(np.float64),
        "rI": y[:, 1, :, 0].astype(np.float64),
        "cEI": y[:, 2, :, 0].astype(np.float64),
    }


def compute_avalanche_criticality(r_e_tn: np.ndarray, z_thresh: float = 2.3) -> Dict[str, np.ndarray | float]:
    """Detect neural avalanches and compute Eq. (6) criticality score ``kappa``."""
    z = (r_e_tn - r_e_tn.mean(axis=0, keepdims=True)) / (r_e_tn.std(axis=0, keepdims=True) + 1e-12)
    active = np.abs(z) > z_thresh
    crossings = active & np.vstack([np.zeros((1, active.shape[1]), dtype=bool), ~active[:-1]])
    counts_t = crossings.sum(axis=1)
    sizes = []
    cur = 0
    for c_val in counts_t:
        if c_val > 0:
            cur += int(c_val)
        elif cur > 0:
            sizes.append(cur)
            cur = 0
    if cur > 0:
        sizes.append(cur)
    n_nodes = r_e_tn.shape[1]
    if len(sizes) < 3:
        return {"kappa": 0.5, "sizes": np.array(sizes, dtype=np.float64), "betas": np.arange(1, 11), "f_na": np.zeros(10), "f_pl": np.ones(10)}
    s_arr = np.asarray(sizes, dtype=np.float64)
    s_max = float(max(min(s_arr.max(), n_nodes), 2.0))
    betas = np.geomspace(1.0, s_max, 10)
    f_na = np.array([np.mean(s_arr <= b) for b in betas])
    support = np.arange(1, int(n_nodes) + 1, dtype=np.float64)
    pmf = support ** (-1.5)
    pmf /= pmf.sum()
    cdf_pl = np.cumsum(pmf)
    f_pl = np.array([cdf_pl[min(int(np.floor(b)) - 1, n_nodes - 1)] for b in betas])
    kappa = float(1.0 + np.mean(f_na - f_pl))
    return {"kappa": kappa, "sizes": s_arr, "betas": betas, "f_na": f_na, "f_pl": f_pl}


def compute_dynamics_metrics(r_e_tn: np.ndarray, fs_hz: float) -> Dict[str, object]:
    """Compute Kuramoto synchrony, metastability, and avalanche criticality ``kappa``."""
    _, sync, meta = compute_kuramoto_order(r_e_tn, fs=fs_hz)
    aval = compute_avalanche_criticality(r_e_tn)
    return {
        "synchrony": float(sync),
        "metastability": float(meta),
        "kappa": float(aval["kappa"]),
        "aval": aval,
    }


def _threshold_adj(fc: np.ndarray, density: float, drop_idx: int | None = None) -> np.ndarray:
    mat = np.abs(np.array(fc, dtype=np.float64, copy=True))
    np.fill_diagonal(mat, 0.0)
    if drop_idx is not None:
        keep = np.ones(mat.shape[0], dtype=bool)
        keep[drop_idx] = False
        mat = mat[np.ix_(keep, keep)]
    iu = np.triu_indices(mat.shape[0], k=1)
    vals = mat[iu]
    thr = float(np.quantile(vals, max(0.0, 1.0 - density))) if vals.size else 1.0
    adj = (mat >= thr).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    return adj


def compute_graph_metrics(fc: np.ndarray, modules: np.ndarray, density: float = 0.25, drop_idx: int | None = None) -> Dict[str, float]:
    """Compute Newman modularity Q (Eq. 8) and small-worldness proxy SW (Eq. 9)."""
    adj = _threshold_adj(fc, density=density, drop_idx=drop_idx)
    n = adj.shape[0]
    deg = adj.sum(axis=1)
    m2 = float(deg.sum())
    mod_s = np.delete(modules, drop_idx) if drop_idx is not None else modules
    if m2 <= 1e-12:
        return {"modularity": 0.0, "sw": 0.0}
    same_mod = (mod_s[:, None] == mod_s[None, :]).astype(np.float64)
    q = float(np.sum((adj - np.outer(deg, deg) / m2) * same_mod) / m2)

    tri = np.diag(adj @ adj @ adj)
    denom = deg * (deg - 1.0)
    clust = np.where(denom > 0, tri / np.where(denom > 0, denom, 1.0), 0.0)
    c_val = float(np.mean(clust))
    p = float(adj.sum() / max(n * (n - 1), 1))
    c_rand = max(p, 1e-6)
    sw = float(c_val / c_rand) if c_rand > 0 else 0.0
    return {"modularity": q, "sw": sw}


def define_dk68_modules(labels: Sequence[object]) -> np.ndarray:
    """Assign DK-68 regions into 6 canonical anatomical modules (frontal/motor/parietal/occ/temp/cing)."""
    mods = np.zeros(len(labels), dtype=np.int32)
    for i, lab in enumerate(labels):
        s = str(lab).lower()
        if any(k in s for k in ("precentral", "paracentral", "postcentral")):
            mods[i] = 1
        elif any(k in s for k in ("parietal", "supramarginal", "precuneus")):
            mods[i] = 2
        elif any(k in s for k in ("occipital", "cuneus", "pericalcarine", "lingual")):
            mods[i] = 3
        elif any(k in s for k in ("temporal", "fusiform", "parahippocampal", "entorhinal", "bankssts")):
            mods[i] = 4
        elif any(k in s for k in ("cingulate", "insula")):
            mods[i] = 5
    return mods


def compute_bold_and_fc(r_e_tn: np.ndarray, dt_tavg_ms: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert excitatory firing rate ``rE`` to detrended/GSR Balloon-Windkessel BOLD, FC, and FCD."""
    _, bold = apply_balloon_windkessel(r_e_tn, dt_ms=dt_tavg_ms, tr_ms=720.0, preset="friston2003_15t")
    b_use = bold[min(3, len(bold) // 5):].astype(np.float64, copy=True)
    # Remove linear hemodynamic ramp and common global signal so 16 s FC retains regional contrast
    b_clean = signal.detrend(b_use, axis=0)
    b_clean -= b_clean.mean(axis=1, keepdims=True)
    fc = compute_fc(b_clean)
    np.fill_diagonal(fc, 0.0)
    win = max(4, min(10, len(b_clean) // 3))
    _, fcd_u = compute_sw_fcd(b_clean, window_size=win, window_step=1, tr_s=0.72)
    return bold, fc, fcd_u


def fit_exp_decay(dists: np.ndarray, delta_cei_pct: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit ``a * exp(-b * d)`` to signed ``ΔcEI(%)`` vs Euclidean distance and return curve & signed R²."""
    y = np.asarray(delta_cei_pct, dtype=np.float64)
    p0_a = float(y[np.argmin(dists)]) if y.size else 0.0
    try:
        popt, _ = optimize.curve_fit(
            lambda d, a, b: a * np.exp(-b * d),
            dists,
            y,
            p0=[p0_a, 0.03],
            bounds=([-np.inf, 0.0], [np.inf, 0.15]),
            maxfev=4000,
        )
        pred = popt[0] * np.exp(-popt[1] * dists)
    except (RuntimeError, ValueError):
        pred = np.full_like(y, float(np.mean(y)))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    return pred, float(1.0 - ss_res / ss_tot)


def plot_fig2_sweep(
    c_vals: np.ndarray,
    rho_vals: np.ndarray,
    sync_grid: np.ndarray,
    meta_grid: np.ndarray,
    kappa_grid: np.ndarray,
    fc_t0: np.ndarray,
) -> plt.Figure:
    """Fig. 2: (C, rho) parameter exploration of synchrony, metastability, criticality, and T0 FC."""
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.6))
    specs = (
        (sync_grid, "viridis", "A  Synchrony (mean R)"),
        (meta_grid, "plasma", "B  Metastability (std R)"),
        (kappa_grid, "coolwarm", r"C  Criticality $\kappa$"),
    )
    c_labels = [f"{v:g}" if abs(v - round(v, 1)) > 1e-6 else f"{v:.1f}" for v in c_vals]
    rho_labels = [f"{v:.2f}" for v in rho_vals]
    for ax, mat, cmap, title in zip(axes[:3], [s[0] for s in specs], [s[1] for s in specs], [s[2] for s in specs]):
        # Use categorical ticks so non-uniform c_vals=[1.5, 4.07, 7.0] align with pixel centers.
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(c_vals)))
        ax.set_xticklabels(c_labels)
        ax.set_yticks(range(len(rho_vals)))
        ax.set_yticklabels(rho_labels)
        ax.set_xlabel("Global coupling C"); ax.set_ylabel(r"Target rate $\rho$")
        ax.set_title(title, fontweight="bold", fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.82)
    im3 = axes[3].imshow(fc_t0, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[3].set_title("D  Pre-Lesion Detrend+GSR BOLD FC ($T_0$)", fontweight="bold", fontsize=9.0)
    axes[3].set_xlabel("Region"); axes[3].set_ylabel("Region")
    fig.colorbar(im3, ax=axes[3], shrink=0.82)
    fig.suptitle("Páscoa dos Santos et al. (2023) Fig. 2 — E–I Homeostasis Working Point", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig3_lesion_recovery(
    lesion_results: Sequence[Dict[str, object]],
    fc_t0: np.ndarray,
    sc: np.ndarray,
) -> plt.Figure:
    """Fig. 3: Acute (T1-T0) & chronic (T2-T0) FC disruption and static recovery metrics."""
    n_l = len(lesion_results)
    fig, axes = plt.subplots(2, max(n_l, 3), figsize=(13.0, 7.2))
    for col, res in enumerate(lesion_results):
        d1 = res["fc_t1"] - fc_t0
        d2 = res["fc_t2"] - fc_t0
        vmax = max(float(np.max(np.abs(d1))), float(np.max(np.abs(d2))), 0.05)
        im0 = axes[0, col].imshow(d1, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, col].set_title(f"{res['name']}\nAcute T1 − T0", fontsize=8.8, fontweight="bold")
        fig.colorbar(im0, ax=axes[0, col], shrink=0.82)
        im1 = axes[1, col].imshow(d2, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1, col].set_title(f"Chronic T2 − T0\n‖Δ‖={res['dist_t2']:.1f} (vs {res['dist_t1']:.1f})", fontsize=8.8)
        fig.colorbar(im1, ax=axes[1, col], shrink=0.82)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Páscoa dos Santos et al. (2023) Fig. 3 — Acute Disruption vs Chronic Recovery (Detrend+GSR BOLD)", fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig4_dynamics(t0_dyn: Dict[str, object], lesion_results: Sequence[Dict[str, object]]) -> plt.Figure:
    """Fig. 4: FCD distributions, metastability, synchrony, and avalanche criticality across T0/T1/T2."""
    names = [r["name"] for r in lesion_results]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.7))
    for r in lesion_results[:1]:
        axes[0].hist(t0_dyn["fcd_u"], bins=18, range=(-1, 1), density=True, alpha=0.5, label="T0", color="#111827")
        axes[0].hist(r["fcd_t1"], bins=18, range=(-1, 1), density=True, alpha=0.5, label="T1", color="#d62728")
        axes[0].hist(r["fcd_t2"], bins=18, range=(-1, 1), density=True, alpha=0.5, label="T2", color="#1f77b4")
    axes[0].set_title("A  FCD Distribution", fontweight="bold", fontsize=9.5)
    axes[0].set_xlabel("FCD corr."); axes[0].legend(fontsize=7.5, frameon=False); axes[0].grid(alpha=0.2)

    w = 0.25
    for ax, key, title in (
        (axes[1], "synchrony", "B  Synchrony (mean R)"),
        (axes[2], "metastability", "C  Metastability (std R)"),
        (axes[3], "kappa", r"D  Criticality ($\kappa$)"),
    ):
        ax.bar(x - w, [t0_dyn[key]] * len(x), w, label="T0", color="#111827")
        ax.bar(x, [r["dyn_t1"][key] for r in lesion_results], w, label="T1", color="#d62728")
        ax.bar(x + w, [r["dyn_t2"][key] for r in lesion_results], w, label="T2", color="#1f77b4")
        ax.set_xticks(x); ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.5)
        ax.set_title(title, fontweight="bold", fontsize=9.5); ax.grid(alpha=0.2, axis="y")
        if key == "kappa":
            ax.axhline(1.0, color="#16a34a", ls="--", lw=1.0, label="Critical κ=1")
            ymax = max(1.15, float(max([t0_dyn[key]] + [r["dyn_t1"][key] for r in lesion_results] + [r["dyn_t2"][key] for r in lesion_results])) * 1.28)
            ax.set_ylim(0.0, ymax)
            ax.legend(fontsize=7.0, frameon=False, ncol=2, loc="upper center")
    fig.suptitle("Páscoa dos Santos et al. (2023) Fig. 4 — Fragility of Rich Dynamics Under E–I Homeostasis", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig5_6_excitability(
    lesion_results: Sequence[Dict[str, object]],
    centres: np.ndarray,
    sc: np.ndarray,
    labels: Sequence[object],
) -> plt.Figure:
    """Figs. 5–6: Local Δc_EI(%) vs Euclidean distance, vs SC weight, and clinical biomarkers."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for res, col in zip(lesion_results, colors):
        idx = int(res["idx"])
        mask = np.arange(len(labels)) != idx
        dists = np.linalg.norm(centres[mask] - centres[idx], axis=1)
        d_cei = res["delta_cei_pct"][mask]
        order = np.argsort(dists)
        curve, r2 = fit_exp_decay(dists, d_cei)
        axes[0].scatter(dists, d_cei, s=16, color=col, alpha=0.55)
        if r2 >= 0.20:
            axes[0].plot(dists[order], curve[order], color=col, lw=1.6, label=f"{res['name']} (R²={r2:.2f})")
        else:
            axes[0].plot([], [], "o", color=col, ms=4, alpha=0.7, label=f"{res['name']} (no fit, R²={r2:.2f})")
        axes[1].scatter(sc[mask, idx], d_cei, s=18, color=col, alpha=0.65, label=res["name"])
    axes[0].axhline(0, color="#888", ls="--", lw=0.8)
    axes[0].set_ylim(-44.0, 13.5)
    axes[0].set_xlabel("Euclidean distance to lesion (mm)"); axes[0].set_ylabel(r"$\Delta c_{EI}$ (%)")
    axes[0].set_title("A  Excitability vs Lesion Distance", fontweight="bold", fontsize=9.5)
    axes[0].legend(fontsize=6.4, frameon=True, framealpha=0.92, edgecolor="#d1d5db", loc="lower right", handletextpad=0.35)
    axes[0].grid(alpha=0.2)

    axes[1].axhline(0, color="#888", ls="--", lw=0.8)
    axes[1].set_xlabel(r"Structural weight $W_{ij}$ to lesion"); axes[1].set_ylabel(r"$\Delta c_{EI}$ (%)")
    axes[1].set_title("B  Δc_EI(%) vs Structural Coupling", fontweight="bold", fontsize=9.5)
    axes[1].legend(fontsize=7.2, frameon=False); axes[1].grid(alpha=0.2)

    # Fig. 6 biomarker bars: temporal lobe, postcentral, motor asymmetry (Eq. 10)
    labs = [str(l) for l in labels]
    idx_l_m1, idx_r_m1 = labs.index("l_precentral"), labs.index("r_precentral")
    idx_l_s1, idx_r_s1 = labs.index("l_postcentral"), labs.index("r_postcentral")
    idx_l_mt, idx_r_mt = labs.index("l_middletemporal"), labs.index("r_middletemporal")
    asym, asym_masked = [], []
    for r in lesion_results:
        if int(r["idx"]) in (idx_l_m1, idx_r_m1):
            # Mask l_precentral/r_precentral asymmetry when that motor ROI itself is lesioned
            asym.append(0.0)
            asym_masked.append(True)
        else:
            asym.append(float(((r["c_ei_t2"][idx_r_m1] / r["c_ei_t2"][idx_l_m1]) / (r["c_ei_t0"][idx_r_m1] / r["c_ei_t0"][idx_l_m1]) - 1.0) * 100.0))
            asym_masked.append(False)
    mt_vals = [float(0.5 * (r["delta_cei_pct"][idx_l_mt] + r["delta_cei_pct"][idx_r_mt])) for r in lesion_results]
    s1_vals = [float(0.5 * (r["delta_cei_pct"][idx_l_s1] + r["delta_cei_pct"][idx_r_s1])) for r in lesion_results]
    x = np.arange(len(lesion_results)); w = 0.25
    axes[2].bar(x - w, mt_vals, w, label="Mid-temporal Δc_EI", color="#9467bd")
    axes[2].bar(x, s1_vals, w, label="Postcentral Δc_EI", color="#17becf")
    axes[2].bar(x + w, asym, w, label="Motor R/L asym (Eq. 10)", color="#e377c2")
    for xi, is_m in zip(x, asym_masked):
        if is_m:
            axes[2].text(xi + w, 0.3, "N/A\n(M1 les.)", ha="center", va="bottom", fontsize=6.0, color="#6b21a8")
    axes[2].axhline(0, color="#111", lw=0.7)
    axes[2].set_xticks(x); axes[2].set_xticklabels([r["name"].replace("_", "\n") for r in lesion_results], fontsize=7.5)
    axes[2].set_ylabel("Change (%)"); axes[2].set_title("C  Stroke Side-Effect Biomarkers", fontweight="bold", fontsize=9.5)
    axes[2].legend(fontsize=7.0, frameon=False); axes[2].grid(alpha=0.2, axis="y")
    fig.suptitle("Páscoa dos Santos et al. (2023) Figs. 5–6 — Post-Stroke Excitability & Side-Effect Biomarkers", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig
