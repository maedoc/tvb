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
"""Stasinski et al. (2024) dynamic Feedback Inhibition Control (dFIC) Jansen-Rit helpers.

Reference:
    Stasinski, J., Taher, H., Meier, J. M., Schirner, M., Perdikis, D., Ritter, P.,
    Graham, L. J., & Kaiser, M. (2024). Homeodynamic feedback inhibition control in
    whole-brain simulations. PLOS Computational Biology, 20(11), e1012595.
    https://doi.org/10.1371/journal.pcbi.1012595
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, signal

from tvb.analyzers.fcd import compute_fc, compute_sw_fcd, fcd_ks_distance
from tvb.analyzers.spectral import compute_welch_psd
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit

# Paper Table 1 parameters (time in ms, potentials in mV, firing rates in ms^-1).
JR_PARAMS: Dict[str, Tuple[float, float, float]] = {
    "A": (3.25, 1.0, 10.0),
    "B": (22.0, 5.0, 50.0),
    "a": (0.1, 0.02, 0.5),
    "b": (0.05, 0.01, 0.25),
    "v0": (6.0, 1.0, 12.0),
    "r": (0.56, 0.1, 2.0),
    "c1": (135.0, 10.0, 300.0),
    "c2": (108.0, 10.0, 300.0),
    "c3": (33.75, 5.0, 150.0),
    "c4": (33.75, 5.0, 150.0),
    "nu_max": (0.0025, 0.0005, 0.01),
    "mu": (0.09, -0.2, 1.0),
    "G": (10.0, 0.0, 150.0),
    "eta": (0.005, 0.0, 0.05),
    "tau_d": (1000.0, 10.0, 5000.0),
    "y0_target": (0.01, 0.0005, 0.2),
    "adapt_on": (1.0, 0.0, 1.0),
}

JansenRitDFICExpr = models.ExprModel.from_equations(
    "JansenRitDFICExpr",
    state_vars=("y0", "y1", "y2", "y3", "y4", "y5", "y0d", "y2d", "wFIC", "y2f"),
    params=JR_PARAMS,
    intermediates=(
        ("s_psp", "2.0 * nu_max / (1.0 + exp(r * (v0 - (y1 - wFIC * y2))))"),
        ("s_ei", "2.0 * nu_max / (1.0 + exp(r * (v0 - c1 * y0)))"),
        ("s_ii", "2.0 * nu_max / (1.0 + exp(r * (v0 - c3 * y0)))"),
    ),
    equations={
        "y0": "y3",
        "y1": "y4",
        "y2": "y5",
        "y3": "A * a * s_psp - 2.0 * a * y3 - a * a * y0",
        "y4": "A * a * (c2 * s_ei + mu + G * coupling[0]) - 2.0 * a * y4 - a * a * y1",
        "y5": "B * b * c4 * s_ii - 2.0 * b * y5 - b * b * y2",
        "y0d": "(y0 - y0d) / tau_d",
        "y2d": "(y2 - y2d) / tau_d",
        "wFIC": "adapt_on * eta * y2d * (y0d - y0_target)",
        "y2f": "(wFIC * y2 - y2f) / 2.0",
    },
    cvar=[0, 1, 9],
    ranges={
        "y0": (0.0, 0.2),
        "y1": (0.0, 35.0),
        "y2": (0.0, 35.0),
        "y3": (-0.01, 0.01),
        "y4": (-1.0, 1.0),
        "y5": (-1.0, 1.0),
        "y0d": (0.0, 0.2),
        "y2d": (0.0, 35.0),
        "wFIC": (0.1, 4.0),
        "y2f": (0.0, 140.0),
    },
    boundaries={
        "y0": (0.0, 0.5),
        "y2": (0.0, 100.0),
        "y0d": (0.0, 0.5),
        "y2d": (0.0, 100.0),
        "wFIC": (0.0, 20.0),
        "y2f": (0.0, 400.0),
    },
    voi=("y0", "y1", "y2", "y0d", "wFIC"),
    doc=(
        "Jansen-Rit neural mass with dynamic Feedback Inhibition Control (dFIC), "
        "Eqs. (1)-(4) of Stasinski et al. (2024, PLOS Comp Biol 20:e1012595)."
    ),
)


def _jr_sigmoid(v: np.ndarray | float) -> np.ndarray | float:
    return 0.005 / (1.0 + np.exp(0.56 * (6.0 - v)))


def solve_jr_fixed_points(i_ext: float, w_fic: float = 1.0) -> List[Tuple[np.ndarray, bool]]:
    """Find equilibrium points ``(y0, y1, y2)`` and linear stability for an isolated node."""
    a_amp, b_amp, a_inv, b_inv = 3.25, 22.0, 0.1, 0.05
    c1, c2, c3, c4 = 135.0, 108.0, 33.75, 33.75

    def resid(u: np.ndarray) -> np.ndarray:
        y0, y1, y2 = u
        return np.array([
            (a_amp / a_inv) * _jr_sigmoid(y1 - w_fic * y2) - y0,
            (a_amp / a_inv) * (c2 * _jr_sigmoid(c1 * y0) + i_ext) - y1,
            (b_amp / b_inv) * c4 * _jr_sigmoid(c3 * y0) - y2,
        ])

    found: List[Tuple[np.ndarray, bool]] = []
    for g0 in (0.002, 0.02, 0.06, 0.10, 0.14):
        y1_g = (a_amp / a_inv) * (c2 * _jr_sigmoid(c1 * g0) + i_ext)
        y2_g = (b_amp / b_inv) * c4 * _jr_sigmoid(c3 * g0)
        sol = optimize.root(resid, np.array([g0, y1_g, y2_g]), method="hybr")
        if not sol.success or np.max(np.abs(sol.fun)) > 1e-7:
            continue
        if any(np.linalg.norm(sol.x - prev[0]) < 1e-3 for prev in found):
            continue
        found.append((sol.x, _is_jr_fp_stable(sol.x, w_fic)))
    return found


def _is_jr_fp_stable(fp: np.ndarray, w_fic: float) -> bool:
    """Check eigenvalue stability of the 6D uncoupled Jansen-Rit Jacobian at *fp*."""
    y0, y1, y2 = fp
    a_amp, b_amp, a_inv, b_inv = 3.25, 22.0, 0.1, 0.05
    c1, c2, c3, c4 = 135.0, 108.0, 33.75, 33.75

    def ds(v: float) -> float:
        s = float(_jr_sigmoid(v))
        return 0.56 * s * (1.0 - s / 0.005)

    j = np.zeros((6, 6), dtype=np.float64)
    j[0, 3] = j[1, 4] = j[2, 5] = 1.0
    dp = ds(y1 - w_fic * y2)
    j[3, 0], j[3, 1], j[3, 2], j[3, 3] = -(a_inv**2), a_amp * a_inv * dp, -a_amp * a_inv * w_fic * dp, -2.0 * a_inv
    j[4, 0], j[4, 1], j[4, 4] = a_amp * a_inv * c1 * c2 * ds(c1 * y0), -(a_inv**2), -2.0 * a_inv
    j[5, 0], j[5, 2], j[5, 5] = b_amp * b_inv * c3 * c4 * ds(c3 * y0), -(b_inv**2), -2.0 * b_inv
    return bool(np.max(np.real(np.linalg.eigvals(j))) < 0.0)


def _collect_fp_branches(i_arr: np.ndarray) -> Dict[str, np.ndarray]:
    fp_i_s, fp_y0_s, fp_psp_s = [], [], []
    fp_i_u, fp_y0_u, fp_psp_u = [], [], []
    for i_ext in i_arr:
        for fp, stable in solve_jr_fixed_points(float(i_ext), w_fic=1.0):
            target = (fp_i_s, fp_y0_s, fp_psp_s) if stable else (fp_i_u, fp_y0_u, fp_psp_u)
            target[0].append(i_ext)
            target[1].append(fp[0])
            target[2].append(fp[1] - fp[2])
    return {
        "fp_i_s": np.array(fp_i_s), "fp_y0_s": np.array(fp_y0_s), "fp_psp_s": np.array(fp_psp_s),
        "fp_i_u": np.array(fp_i_u), "fp_y0_u": np.array(fp_y0_u), "fp_psp_u": np.array(fp_psp_u),
    }


def _compute_fp_surface(i_arr: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
    surf_y0 = np.full((w_arr.size, i_arr.size), np.nan, dtype=np.float64)
    for wi, w_val in enumerate(w_arr):
        for ii, i_ext in enumerate(i_arr):
            stables = [fp[0] for fp, ok in solve_jr_fixed_points(float(i_ext), float(w_val)) if ok]
            if stables:
                surf_y0[wi, ii] = max(stables) if len(stables) == 1 else min(stables)
    return surf_y0


def compute_bifurcation_landscape(
    i_grid: Sequence[float],
    w_grid: Sequence[float] = (1.0,),
) -> Dict[str, np.ndarray]:
    """Compute FP branches (stable/unstable) and averaged attracting surface ``y0d(I_ext, wFIC)``."""
    i_arr = np.asarray(i_grid, dtype=np.float64)
    w_arr = np.asarray(w_grid, dtype=np.float64)
    res = _collect_fp_branches(i_arr)
    res["i_grid"] = i_arr
    res["w_grid"] = w_arr
    res["surf_y0"] = _compute_fp_surface(i_arr, w_arr)
    return res


def make_small_network_4(seed: int = 42) -> Dict[str, np.ndarray]:
    """Create the 4-node directed test connectome for Fig. 5–7 tuning analysis."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.15, 0.95, size=(4, 4))
    np.fill_diagonal(w, 0.0)
    lengths = rng.uniform(20.0, 120.0, size=(4, 4))
    lengths = 0.5 * (lengths + lengths.T)
    np.fill_diagonal(lengths, 0.0)
    return {"weights": w, "lengths_mm": lengths, "speed_m_s": np.array([5.0])}


def build_jr_dfic_ic(
    nnodes: int,
    y0_init: float = 0.008,
    w_init: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Build deterministic initial state ``(10, N, 1)`` for ``JansenRitDFICExpr``."""
    rng = np.random.default_rng(seed)
    ic = np.zeros((10, nnodes, 1), dtype=np.float32)
    y0_v = np.clip(y0_init + rng.uniform(-0.001, 0.001, nnodes), 0.001, 0.25)
    y1_v = 32.5 * (108.0 * _jr_sigmoid(135.0 * y0_v) + 0.09)
    y2_v = 440.0 * 33.75 * _jr_sigmoid(33.75 * y0_v)
    ic[0, :, 0] = y0_v
    ic[1, :, 0] = y1_v
    ic[2, :, 0] = y2_v
    ic[6, :, 0] = y0_v
    ic[7, :, 0] = y2_v
    ic[8, :, 0] = w_init
    ic[9, :, 0] = w_init * y2_v
    return ic


def build_dfic_mosaic(
    weights: np.ndarray,
    lengths_mm: np.ndarray,
    *,
    mu: float = 0.09,
    G: float = 10.0,
    y0_target: float = 0.01,
    eta: float = 0.005,
    tau_d: float = 1000.0,
    adapt_on: float = 1.0,
    speed_m_s: float = 5.0,
    dt: float = 1.0,
    nsig: float = 0.0,
    sigma: Optional[float] = None,
    tavg_period: float = 5.0,
    seed: int = 42,
) -> NetworkSet:
    """Build a delayed Jansen-Rit dFIC ``mosaic.NetworkSet``."""
    model = JansenRitDFICExpr(
        mu=np.array([mu]),
        G=np.array([G]),
        y0_target=np.array([y0_target]),
        eta=np.array([eta]),
        tau_d=np.array([tau_d]),
        adapt_on=np.array([adapt_on]),
        variables_of_interest=("y0", "y1", "y2", "y0d", "wFIC"),
    )
    eff_nsig = float(nsig if sigma is None else 0.5 * float(sigma) ** 2)
    if eff_nsig > 0.0:
        # TVB Additive uses g(x) = sqrt(2 * nsig), so nsig is the variance rate (D = 0.5 * sigma^2).
        nsig_arr = np.zeros((10, 1, 1), dtype=np.float64)
        nsig_arr[3, 0, 0] = eff_nsig
        scheme = integrators.HeunStochastic(dt=dt, noise=integrators.noise.Additive(nsig=nsig_arr, noise_seed=seed))
    else:
        scheme = integrators.HeunDeterministic(dt=dt)
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=scheme,
        nnodes=int(weights.shape[0]),
        monitors=[monitors.TemporalAverage(period=tavg_period)],
    )
    # Bounded sigmoidal coupling S[y1 - wFIC * y2] via classic 2-cvar SigmoidalJansenRit
    sn.projections = [
        intra(
            sn,
            ("y1", "y2f"),
            "y0",
            weights=weights,
            lengths=lengths_mm,
            cv=speed_m_s,
            coupling=SigmoidalJansenRit(a=1.0, cmin=0.0, cmax=0.005, midpoint=6.0, r=0.56),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


def run_single_node_dfic_cases(sim_len_ms: float = 12000.0) -> List[Dict[str, object]]:
    """Reproduce Fig. 4: 3 single-node (I_ext, y0_target) dFIC vs no-FIC comparisons."""
    specs = [
        {"title": "Case 1: LC → Low FP", "mu": 0.20, "y0_target": 0.010, "y0_init": 0.11, "w_init": 1.0},
        {"title": "Case 2: High FP → LC", "mu": 0.20, "y0_target": 0.100, "y0_init": 0.11, "w_init": 1.0},
        {"title": "Case 3: Low → High FP", "mu": 0.14, "y0_target": 0.125, "y0_init": 0.095, "w_init": 1.0},
    ]
    w0 = np.zeros((1, 1), dtype=np.float64)
    l0 = np.zeros((1, 1), dtype=np.float64)
    out: List[Dict[str, object]] = []
    for sp in specs:
        ic = build_jr_dfic_ic(1, y0_init=sp["y0_init"], w_init=sp["w_init"], seed=7)
        ns_on = build_dfic_mosaic(w0, l0, mu=sp["mu"], G=0.0, y0_target=sp["y0_target"], eta=0.005, tau_d=400.0, adapt_on=1.0, tavg_period=5.0)
        sim_on = Simulator(nets=ns_on, simulation_length=sim_len_ms, backend="cpp").configure()
        sim_on.run(initial_conditions=[ic])
        t_ms, y_on = sim_on.local_results["ctx"][0]

        ns_off = build_dfic_mosaic(w0, l0, mu=sp["mu"], G=0.0, y0_target=sp["y0_target"], eta=0.0, tau_d=400.0, adapt_on=0.0, tavg_period=5.0)
        sim_off = Simulator(nets=ns_off, simulation_length=sim_len_ms, backend="cpp").configure()
        sim_off.run(initial_conditions=[ic])
        _, y_off = sim_off.local_results["ctx"][0]
        out.append({
            **sp,
            "t_s": t_ms / 1000.0,
            "y0d_on": y_on[:, 3, 0, 0],
            "w_on": y_on[:, 4, 0, 0],
            "y0d_off": y_off[:, 3, 0, 0],
            "w_off": y_off[:, 4, 0, 0],
        })
    return out


def extract_poincare_peaks(psp_tn: np.ndarray, window_pts: int = 20) -> List[np.ndarray]:
    """Find local PSP maxima ``(PSP_k, PSP_{k+1})`` per node (Stasinski 2024 Poincaré map)."""
    pairs: List[np.ndarray] = []
    min_dist = max(2, int(window_pts))
    for n_idx in range(psp_tn.shape[1]):
        sig = psp_tn[:, n_idx]
        pks, _ = signal.find_peaks(sig, distance=min_dist)
        if pks.size >= 2:
            vals = sig[pks]
            pairs.append(np.column_stack([vals[:-1], vals[1:]]))
        else:
            pairs.append(np.empty((0, 2), dtype=np.float64))
    return pairs


def classify_poincare_regimes(pairs_list: Sequence[np.ndarray], thresh_mv: float = 6.0) -> np.ndarray:
    """Count distinct JR regimes visited (>= 7.5% of peaks) per node: FP, fast LC, slow LC."""
    counts = np.zeros(len(pairs_list), dtype=np.int32)
    for idx, pts in enumerate(pairs_list):
        if pts.shape[0] == 0:
            counts[idx] = 1
            continue
        p0, p1 = pts[:, 0], pts[:, 1]
        in_fp = np.mean((p0 < thresh_mv) & (p1 < thresh_mv)) >= 0.075
        in_fast = np.mean((p0 >= thresh_mv) & (p1 >= thresh_mv)) >= 0.075
        in_slow = np.mean(((p0 < thresh_mv) & (p1 >= thresh_mv)) | ((p0 >= thresh_mv) & (p1 < thresh_mv))) >= 0.075
        counts[idx] = max(1, int(in_fp) + int(in_fast) + int(in_slow))
    return counts


def compute_mmf_score(
    bold_sim: np.ndarray,
    bold_ref: np.ndarray,
    *,
    tr_s: float = 0.72,
    win_samples: int = 20,
    window_step: int = 1,
    d1: float = 1.0,
    d2: float = 0.75,
) -> Dict[str, float]:
    """Compute FC correlation, ``1 - KSD_FCD``, and Multimodal Factor MMF (Eq. 6).

    ``window_step`` defaults to ``1`` to match the plotted ``compute_sw_fcd`` FCD matrices.
    """
    fc_s = compute_fc(bold_sim)
    fc_r = compute_fc(bold_ref)
    iu = np.triu_indices(fc_s.shape[0], k=1)
    r_fc = float(np.corrcoef(fc_s[iu], fc_r[iu])[0, 1])
    r_fc = 0.0 if np.isnan(r_fc) else r_fc
    _, fcd_s = compute_sw_fcd(bold_sim, window_size=win_samples, window_step=window_step, tr_s=tr_s)
    _, fcd_r = compute_sw_fcd(bold_ref, window_size=win_samples, window_step=window_step, tr_s=tr_s)
    ksd = float(fcd_ks_distance(fcd_s, fcd_r)) if (fcd_s.size > 0 and fcd_r.size > 0) else 1.0
    sim_fcd = 1.0 - ksd
    mmf = (d1 * r_fc + d2 * sim_fcd) / (d1 + d2)
    return {"r_fc": r_fc, "ksd": ksd, "one_minus_ksd": sim_fcd, "mmf": mmf, "fc_mean": float(np.mean(fc_s[iu]))}


def plot_fig2_3_bifurcation(bif: Dict[str, np.ndarray]) -> plt.Figure:
    """Figs. 2–3: Single-node JR bifurcation diagram and wFIC attractor landscape."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].scatter(bif["fp_i_s"], bif["fp_y0_s"], s=10, color="#111827", label="Stable FP")
    axes[0].scatter(bif["fp_i_u"], bif["fp_y0_u"], s=10, color="#9ca3af", label="Unstable FP")
    axes[0].axhspan(0.02, 0.095, color="#fef3c7", alpha=0.6, label="Attractor gap [0.02, 0.095]")
    axes[0].set_xlabel(r"$I_{\mathrm{ext}}$"); axes[0].set_ylabel(r"$y_0$ (mV)")
    axes[0].set_title(r"A  JR Fixed Points ($w_{\mathrm{FIC}}=1$)", fontweight="bold")
    axes[0].legend(fontsize=7.5, frameon=False); axes[0].grid(alpha=0.2)

    axes[1].scatter(bif["fp_i_s"], bif["fp_psp_s"], s=10, color="#111827", label="Stable FP")
    axes[1].scatter(bif["fp_i_u"], bif["fp_psp_u"], s=10, color="#9ca3af", label="Unstable FP")
    axes[1].axhline(6.0, color="#d62728", ls="--", lw=1.0, label="Threshold c = 6 mV")
    axes[1].set_xlabel(r"$I_{\mathrm{ext}}$"); axes[1].set_ylabel(r"PSP = $y_1 - y_2$ (mV)")
    axes[1].set_title("B  PSP Bifurcation Structure", fontweight="bold")
    axes[1].legend(fontsize=7.5, frameon=False); axes[1].grid(alpha=0.2)

    im = axes[2].imshow(
        bif["surf_y0"], aspect="auto", origin="lower", cmap="viridis",
        extent=[bif["i_grid"][0], bif["i_grid"][-1], bif["w_grid"][0], bif["w_grid"][-1]],
    )
    axes[2].set_xlabel(r"$I_{\mathrm{ext}}$"); axes[2].set_ylabel(r"$w_{\mathrm{FIC}}$")
    axes[2].set_title(r"C  FP Sheet $y_0(I_{\mathrm{ext}}, w_{\mathrm{FIC}})$", fontweight="bold")
    fig.colorbar(im, ax=axes[2], shrink=0.82, label=r"$y_0$ (mV)")
    fig.suptitle("Stasinski et al. (2024) Figs. 2–3 — Uncoupled Jansen–Rit Bifurcation Landscape", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig4_single_node(cases: Sequence[Dict[str, object]]) -> plt.Figure:
    """Fig. 4: Single-node dFIC (solid) vs no-FIC (dashed) trajectories for 3 target regimes."""
    fig, axes = plt.subplots(2, len(cases), figsize=(13.0, 5.8), sharex=True)
    for col, c in enumerate(cases):
        t = c["t_s"]
        axes[0, col].plot(t, c["y0d_on"], color="#1f77b4", lw=1.8, label="dFIC (η>0)")
        axes[0, col].plot(t, c["y0d_off"], color="#374151", ls="--", lw=1.3, label="no-FIC (η=0)")
        axes[0, col].axhline(c["y0_target"], color="#d62728", ls=":", lw=1.1, label=r"$y_0^{\mathrm{target}}$")
        axes[0, col].set_title(c["title"], fontweight="bold", fontsize=9.5)
        axes[0, col].grid(alpha=0.2)
        if col == 0:
            axes[0, col].set_ylabel(r"Slow average $y_{0d}$ (mV)")
            axes[0, col].legend(fontsize=7.5, frameon=False)
        axes[1, col].plot(t, c["w_on"], color="#ff7f0e", lw=1.8, label="dFIC")
        axes[1, col].plot(t, c["w_off"], color="#6b7280", ls="--", lw=1.3, label="no-FIC")
        axes[1, col].set_xlabel("Time (s)"); axes[1, col].grid(alpha=0.2)
        if col == 0:
            axes[1, col].set_ylabel(r"$w_{\mathrm{FIC}}$")
    fig.suptitle("Stasinski et al. (2024) Fig. 4 — Single-Node Homeodynamic Feedback Inhibition Control", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig5_6_small_net(
    tau_vals: np.ndarray,
    eta_vals: np.ndarray,
    err_pct: np.ndarray,
    indegree: np.ndarray,
    pfic_by_g: Dict[float, np.ndarray],
) -> plt.Figure:
    """Figs. 5–6: Tuning convergence heatmap over (tau_d, eta) and learned pFIC vs in-degree."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    im = axes[0].imshow(np.clip(err_pct, 0.0, 50.0), origin="lower", aspect="auto", cmap="magma_r")
    axes[0].set_xticks(range(len(eta_vals))); axes[0].set_xticklabels([f"{e:g}" for e in eta_vals])
    axes[0].set_yticks(range(len(tau_vals))); axes[0].set_yticklabels([f"{t:g}" for t in tau_vals])
    axes[0].set_xlabel(r"Learning rate $\eta$"); axes[0].set_ylabel(r"Window $\tau_d$ (ms)")
    axes[0].set_title(r"A  Small-Network dFIC Error (×: $\leq$5%; paper: $\leq$1%)", fontweight="bold")
    for r_i in range(len(tau_vals)):
        for c_i in range(len(eta_vals)):
            if err_pct[r_i, c_i] <= 5.0:
                axes[0].text(c_i, r_i, "×", color="#fde047", ha="center", va="center", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=axes[0], shrink=0.82, label="Relative error (%)")

    for g_val, pf in pfic_by_g.items():
        axes[1].scatter(indegree, pf, s=55, label=f"G = {g_val:g}", edgecolors="#1f2937", lw=0.5)
        order = np.argsort(indegree)
        axes[1].plot(indegree[order], pf[order], lw=1.2, alpha=0.7)
    axes[1].set_xlabel(r"Node in-degree $d_i = \sum_j C_{ij}$")
    axes[1].set_ylabel(r"Converged $p_{\mathrm{FIC},i}$")
    axes[1].set_title("B  Heterogeneous Inhibition vs Structural In-Degree", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5); axes[1].grid(alpha=0.25)
    fig.suptitle("Stasinski et al. (2024) Figs. 5–6 — Small-Network Tuning Stability & Scaling", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig8_psd_and_pfic(
    psp_on: np.ndarray,
    psp_off: np.ndarray,
    fs_hz: float,
    indegree: np.ndarray,
    pfic: np.ndarray,
    y0_on: np.ndarray,
    y0_off: np.ndarray,
    t_s: np.ndarray,
    y0_target: float,
) -> plt.Figure:
    """Figs. 7–8: Whole-brain PSP Welch spectra, mean y0 regulation, and pFIC scaling."""
    f_on, psd_on = compute_welch_psd(psp_on - np.mean(psp_on, axis=0, keepdims=True), fs=fs_hz, axis=0)
    f_off, psd_off = compute_welch_psd(psp_off - np.mean(psp_off, axis=0, keepdims=True), fs=fs_hz, axis=0)
    fmask = (f_on >= 0.5) & (f_on <= 30.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    y_on_m = y0_on.mean(axis=1)
    y_off_m = y0_off.mean(axis=1)
    axes[0].plot(t_s, y_on_m, color="#1f77b4", lw=0.9, alpha=0.9, label="post-FIC")
    axes[0].plot(t_s, y_off_m, color="#111827", ls="--", lw=0.9, alpha=0.85, label="no-FIC")
    axes[0].axhline(y0_target, color="#d62728", ls=":", lw=1.1, label=r"$y_0^{\mathrm{target}}$")
    y_hi = float(max(y_on_m.max(), y_off_m.max(), y0_target))
    axes[0].set_ylim(0.0, y_hi * 1.24)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel(r"Mean $y_0$ (mV)")
    axes[0].set_title("A  Whole-Brain Activity Regulation", fontweight="bold")
    axes[0].legend(fontsize=7.3, frameon=False, ncol=3, loc="upper center"); axes[0].grid(alpha=0.2)

    axes[1].semilogy(f_on[fmask], np.mean(psd_on[fmask], axis=1) + 1e-12, color="#1f77b4", lw=1.8, label="post-FIC")
    axes[1].semilogy(f_off[fmask], np.mean(psd_off[fmask], axis=1) + 1e-12, color="#d62728", lw=1.5, ls="--", label="no-FIC")
    axes[1].axvspan(4, 8, color="#bfdbfe", alpha=0.35, label="θ (4–8 Hz)")
    axes[1].axvspan(8, 12, color="#fde68a", alpha=0.35, label="α (8–12 Hz)")
    axes[1].set_xlabel("Frequency (Hz)"); axes[1].set_ylabel("PSD (mV²/Hz)")
    axes[1].set_title("B  Node-Averaged Welch PSD", fontweight="bold")
    axes[1].legend(fontsize=7.5, frameon=False); axes[1].grid(alpha=0.2)

    axes[2].scatter(indegree, pfic, c=pfic, cmap="plasma", s=34, edgecolors="#222", lw=0.3)
    r_d = float(np.corrcoef(indegree, pfic)[0, 1]) if np.std(pfic) > 1e-8 else 0.0
    axes[2].text(
        0.04, 0.94, f"r = {r_d:+.2f}", transform=axes[2].transAxes, va="top", fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.88},
    )
    axes[2].set_xlabel("Node in-degree"); axes[2].set_ylabel(r"Learned $p_{\mathrm{FIC},i}$")
    axes[2].set_title("C  DK-68 Heterogeneous $p_{\\mathrm{FIC}}$ Map", fontweight="bold")
    axes[2].grid(alpha=0.2)
    fig.suptitle("Stasinski et al. (2024) Figs. 7–8 — Whole-Brain Post-FIC vs No-FIC Dynamics", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig12_15_fc_poincare(
    fc_on: np.ndarray,
    fc_off: np.ndarray,
    fcd_on: np.ndarray,
    fcd_off: np.ndarray,
    pairs_on: Sequence[np.ndarray],
    pairs_off: Sequence[np.ndarray],
    counts_on: np.ndarray,
    counts_off: np.ndarray,
    indegree: np.ndarray,
) -> plt.Figure:
    """Figs. 12 & 15: BOLD FC/FCD comparison and Poincaré recurrence regime switching."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.2))
    im0 = axes[0, 0].imshow(fc_on, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[0, 0].set_title("A  Post-FIC BOLD FC (180 s, GSR)", fontweight="bold")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.82)

    iu_on = fcd_on[np.triu_indices(fcd_on.shape[0], k=1)]
    iu_off = fcd_off[np.triu_indices(fcd_off.shape[0], k=1)]
    if iu_on.size > 0:
        axes[0, 1].hist(iu_on, bins=28, range=(-1, 1), density=True, alpha=0.65, color="#1f77b4", label="post-FIC")
    if iu_off.size > 0:
        axes[0, 1].hist(iu_off, bins=28, range=(-1, 1), density=True, alpha=0.55, color="#d62728", label="no-FIC")
    axes[0, 1].set_xlabel("FCD correlation"); axes[0, 1].set_ylabel("Density")
    axes[0, 1].set_title("B  BOLD FCD Distributions", fontweight="bold")
    axes[0, 1].legend(frameon=False, fontsize=8); axes[0, 1].grid(alpha=0.2)

    _draw_poincare(axes[1, 0], pairs_off, indegree, "C  Poincaré Map — no-FIC", counts_off)
    _draw_poincare(axes[1, 1], pairs_on, indegree, "D  Poincaré Map — post-FIC", counts_on)
    fig.suptitle("Stasinski et al. (2024) Figs. 12 & 15 — BOLD FC/FCD & PSP Regime Switching", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    return fig


def _draw_poincare(ax: plt.Axes, pairs: Sequence[np.ndarray], indegree: np.ndarray, title: str, counts: np.ndarray) -> None:
    xs, ys, cs = [], [], []
    for idx, pts in enumerate(pairs):
        if pts.shape[0] > 0:
            step = max(1, pts.shape[0] // 40)
            sub = pts[::step]
            xs.append(sub[:, 0]); ys.append(sub[:, 1]); cs.append(np.full(sub.shape[0], indegree[idx]))
    if xs:
        ax.scatter(np.concatenate(xs), np.concatenate(ys), c=np.concatenate(cs), cmap="viridis", s=10, alpha=0.55)
    ax.axvline(6.0, color="#d62728", ls="--", lw=0.9); ax.axhline(6.0, color="#d62728", ls="--", lw=0.9)
    fracs = [100.0 * np.mean(counts == k) for k in (1, 2, 3)]
    ax.text(
        0.03, 0.96, f"Regions visited (1/2/3): {fracs[0]:.0f}% / {fracs[1]:.0f}% / {fracs[2]:.0f}%",
        transform=ax.transAxes, va="top", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85},
    )
    ax.set_xlabel(r"$\mathrm{PSP}_{i,k}$ (mV)"); ax.set_ylabel(r"$\mathrm{PSP}_{i,k+1}$ (mV)")
    ax.set_title(title, fontweight="bold"); ax.grid(alpha=0.2)
