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
"""Kashyap et al. (2025) fMRI system identification, ACM separation, and NeuralODE bonus.

Reference:
    Kashyap, A., Geenjaar, E., Bey, P., Dhindsa, K., Glomb, K., Plis, S.,
    Keilholz, S., & Ritter, P. (2025). Using an ordinary differential equation
    model to separate rest and task signals in fMRI. Nature Communications,
    16:7128. https://doi.org/10.1038/s41467-025-62491-6
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from scipy import signal, stats

from tvb.analyzers.fcd import compute_fc
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.fit import (
    AdamWOptimizer,
    FeatureTarget,
    FitParameter,
    FitProblem,
    TrajectoryTarget,
    estimate_time_derivatives,
    fine_tune_neural_ode_whole_brain,
    fit_neural_ode_derivatives,
    simulate,
)
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra

from .pille2026 import _plot_axial_glass_brain, _safe_pearson, _split_fc_matrix


class SindyBoldNetworkExpr(models.Model):
    """Third-order polynomial SINDy network ODE compiled to C++ ``ExprVm``.

    Uses ``non_integrated_variables = ("X2", "X3")`` so three ``mosaic.intra``
    projections carry the identified effective connectivity tensors
    :math:`\\Xi^{(1)}, \\Xi^{(2)}, \\Xi^{(3)}` directly inside TVB's C++ engine.
    """

    lam = NArray(default=np.array([0.21]), domain=Range(lo=0.01, hi=2.0))
    state_variable_range = Final(
        default={
            "X": np.array([-4.0, 4.0]),
            "X2": np.array([0.0, 16.0]),
            "X3": np.array([-64.0, 64.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str, default=("X",), choices=("X", "X2", "X3")
    )
    state_variables = ("X", "X2", "X3")
    non_integrated_variables = ("X2", "X3")
    _nvar = 3
    cvar = np.array([0, 1, 2], dtype=np.int32)
    coupling_terms = ("c1", "c2", "c3")
    parameter_names = ("lam",)

    state_variable_dfuns = Final(
        default={
            "X": "-lam * X + c1 + c2 + c3",
            "X2": "X * X",
            "X3": "X * X * X",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        x = state_variables[0]
        return np.array([
            -self.lam * x + coupling[0] + coupling[1] + coupling[2],
            x * x,
            x * x * x,
        ])


def make_sindy_mosaic_net(
    xi_list: Sequence[np.ndarray],
    lam: float = 0.21,
    dt: float = 0.2,
    sigma: float = 0.0,
    seed: int = 42,
) -> NetworkSet:
    """Wrap polynomial SINDy matrices ``[Xi1, Xi2, Xi3]`` into a mosaic C++ network."""
    n_nodes = xi_list[0].shape[0]
    padded = [np.asarray(w, dtype=np.float64) for w in xi_list[:3]]
    while len(padded) < 3:
        padded.append(np.zeros((n_nodes, n_nodes), dtype=np.float64))

    if sigma > 0.0:
        nsig = np.array([0.5 * (float(sigma) ** 2), 0.0, 0.0])
        scheme = integrators.HeunStochastic(
            dt=dt, noise=noise.Additive(nsig=nsig, noise_seed=seed)
        )
    else:
        scheme = integrators.HeunDeterministic(dt=dt)

    sn = Subnetwork(
        name="sindy",
        model=SindyBoldNetworkExpr(lam=np.array([float(lam)])),
        scheme=scheme,
        nnodes=n_nodes,
    )
    sn.projections = [
        intra(sn, "X", 0, weights=sp.csr_matrix(padded[0]), coupling=Linear(a=np.array([1.0]))),
        intra(sn, "X2", 1, weights=sp.csr_matrix(padded[1]), coupling=Linear(a=np.array([1.0]))),
        intra(sn, "X3", 2, weights=sp.csr_matrix(padded[2]), coupling=Linear(a=np.array([1.0]))),
    ]
    return NetworkSet(subnets=[sn]).configure()


# ---------------------------------------------------------------------------
# Preprocessing, region masks, and constrained ridge SINDy identification
# ---------------------------------------------------------------------------

def _compute_fc(ts_tn: np.ndarray) -> np.ndarray:
    return compute_fc(np.asarray(ts_tn, dtype=np.float64), method="pearson", diag=1.0)


def _roi_deriv_corrs(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.array([_safe_pearson(pred[:, i], target[:, i]) for i in range(target.shape[1])])


def _hemisphere_masks(region_labels: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_r = len(region_labels)
    is_left = np.array([str(lab).startswith("L.") for lab in region_labels])
    base = [str(lab)[2:] if str(lab)[:2] in ("L.", "R.") else str(lab) for lab in region_labels]
    intra_m = np.zeros((n_r, n_r), dtype=bool)
    contra_m = np.zeros((n_r, n_r), dtype=bool)
    inter_m = np.zeros((n_r, n_r), dtype=bool)
    for i in range(n_r):
        for j in range(n_r):
            if i == j:
                continue
            if is_left[i] == is_left[j]:
                intra_m[i, j] = True
            elif base[i] == base[j]:
                contra_m[i, j] = True
            else:
                inter_m[i, j] = True
    return intra_m, contra_m, inter_m


def preprocess_runs(data: Dict[str, object]) -> Dict[str, List[Dict[str, object]]]:
    """Bandpass-filter (0.008–0.1 Hz, paper Methods), z-score, and spectrally differentiate BOLD ROI series."""
    tr = float(data["tr"])
    sos = signal.butter(3, [0.008, 0.1], btype="bandpass", fs=1.0 / tr, output="sos")
    out: Dict[str, List[Dict[str, object]]] = {}
    for task, items in data["scans"].items():
        task_runs = []
        for item in items:
            raw = np.asarray(item["bold"], dtype=np.float64)
            xf = signal.sosfiltfilt(sos, raw - raw.mean(axis=0, keepdims=True), axis=0)
            std = np.maximum(xf.std(axis=0, keepdims=True), 1e-8)
            x = np.clip(xf / std, -3.0, 3.0)
            # Paper "Handling artifacts, noise, and physiological processes": spectral derivative
            # (fastest option) with the bandpass upper edge as FFT cutoff.
            dx = estimate_time_derivatives(x, dt=tr, method="spectral", cutoff_freq=0.1)
            task_runs.append({"sid": item["sid"], "x": x, "dx": dx, "events": item["events"]})
        out[task] = task_runs
    return out


def fit_constrained_sindy(
    runs: Sequence[Dict[str, object]],
    *,
    lam: float = 0.21,
    order: int = 3,
    alpha: float = 120.0,
    sc: Optional[np.ndarray] = None,
    sc_prior: float = 0.0,
    threshold: float = 0.0,
) -> List[np.ndarray]:
    """Identify polynomial network ODE matrices with fixed decay ``-lam`` (Eq. 4–6).

    Excludes each ROI's self-coupling columns (``j == i`` across all polynomial orders
    ``p = 1..order``) *before* solving the ridge normal equations via the exact Schur
    complement, avoiding post-hoc zeroing bias on off-diagonal weights.
    """
    x_cat = np.concatenate([r["x"][4:-4] for r in runs], axis=0)
    dx_cat = np.concatenate([r["dx"][4:-4] for r in runs], axis=0)
    n_r = x_cat.shape[1]
    y_tgt = dx_cat + float(lam) * x_cat
    theta = np.concatenate([x_cat ** p for p in range(1, order + 1)], axis=1)
    gram = theta.T @ theta + float(alpha) * np.eye(order * n_r)
    rhs = theta.T @ y_tgt
    if sc is not None and sc_prior > 0.0:
        rhs[:n_r, :] += float(sc_prior) * (0.15 * np.asarray(sc, dtype=np.float64).T)
    g_inv = np.linalg.inv(gram)
    w_un = g_inv @ rhs
    w_all = np.zeros_like(w_un)
    for i in range(n_r):
        drop = [p * n_r + i for p in range(order)]
        c_dd = g_inv[np.ix_(drop, drop)]
        w_all[:, i] = w_un[:, i] - g_inv[:, drop] @ np.linalg.solve(c_dd, w_un[drop, i])

    xi_list = []
    for p in range(order):
        wp = w_all[p * n_r : (p + 1) * n_r, :].T.copy()
        np.fill_diagonal(wp, 0.0)
        if threshold > 0.0:
            wp[np.abs(wp) < threshold] = 0.0
        xi_list.append(wp)
    return xi_list


def eval_sindy_network(x: np.ndarray, xi_list: Sequence[np.ndarray]) -> np.ndarray:
    """Evaluate only the inter-regional network term :math:`\\sum_p X^p \\Xi^{(p)\\top}`."""
    out = np.zeros_like(x, dtype=np.float64)
    for p, wp in enumerate(xi_list, start=1):
        out = out + (x ** p) @ wp.T
    return out


def eval_sindy_rhs(x: np.ndarray, xi_list: Sequence[np.ndarray], lam: float = 0.21) -> np.ndarray:
    return -float(lam) * x + eval_sindy_network(x, xi_list)


def _fit_fixed_sc_baseline(
    sc: np.ndarray,
    train_runs: Sequence[Dict[str, object]],
    lam: float = 0.21,
) -> float:
    """Fit global coupling scalar ``g`` for a fixed-SC linear BNM via TVB ``FitProblem``."""
    seg = train_runs[0]["x"][20:32]
    n_nodes = sc.shape[0]
    sn = Subnetwork(
        name="b",
        model=models.Linear(gamma=np.array([-float(lam)])),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=n_nodes,
    )
    sn.projections = [
        intra(sn, "x", "x", weights=sp.csr_matrix(sc), coupling=Linear(a=np.array([0.05])))
    ]
    net = NetworkSet(subnets=[sn]).configure()
    prob = FitProblem(
        net,
        targets=[TrajectoryTarget(seg[1:].reshape(-1, 1, n_nodes, 1), voi=0, loss="mse")],
        params=[FitParameter("b.intra.a", bounds=(0.001, 0.5))],
        monitors=[monitors.SubSample(period=2.0)],
        n_steps=44,
        initial_states=[seg[0].reshape(1, n_nodes, 1).astype(np.float32)],
    )
    res = AdamWOptimizer(lr=0.05).run(prob, n_steps=18)
    return float(np.asarray(res.params["b.intra.a"]).ravel()[0])


# ---------------------------------------------------------------------------
# Figure 1 (Paper Fig. 1): Network ODE Decomposition & Unbiased EC-SC Check
# ---------------------------------------------------------------------------

def run_fig1_network_ode_decomposition(
    data: Dict[str, object],
    runs: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Fit unbiased SINDy vs Fixed-SC baseline on sub-0001..0004 and evaluate on held-out 0005..0006."""
    sc = data["sc"]
    rest_tr = runs["restingstate"][:4]
    rest_te = runs["restingstate"][4:]
    x_te = np.concatenate([r["x"][4:-4] for r in rest_te], axis=0)
    dx_te = np.concatenate([r["dx"][4:-4] for r in rest_te], axis=0)
    tril = np.tril_indices(sc.shape[0], k=-1)

    g_sc = _fit_fixed_sc_baseline(sc, rest_tr, lam=0.21)
    pred_sc_te = -0.21 * x_te + g_sc * (x_te @ sc.T)

    xi_p1 = fit_constrained_sindy(rest_tr, lam=0.21, order=1, alpha=120.0)
    xi_p3 = fit_constrained_sindy(rest_tr, lam=0.21, order=3, alpha=120.0)
    xi_p5 = fit_constrained_sindy(rest_tr, lam=0.21, order=5, alpha=120.0)

    pred_p1 = eval_sindy_rhs(x_te, xi_p1, lam=0.21)
    pred_p3 = eval_sindy_rhs(x_te, xi_p3, lam=0.21)

    # Purely data-driven (zero SC prior) EC-SC correlation across orders p=1..5
    intra_m, contra_m, inter_m = _hemisphere_masks(data["region_labels"])
    ec_sc_intra = [_safe_pearson(xi_p5[p][intra_m], sc[intra_m]) for p in range(5)]
    ec_sc_inter = [_safe_pearson(xi_p5[p][inter_m], sc[inter_m]) for p in range(5)]

    # Simulate stochastic C++ SindyBoldNetworkExpr FC using the stable first-order EC (xi_p1)
    ic0 = np.zeros((3, sc.shape[0], 1), dtype=np.float32)
    net_sim = make_sindy_mosaic_net(xi_p1, lam=0.21, dt=0.5, sigma=0.18, seed=42)
    (_, y_sim), = simulate(net_sim, monitors=[monitors.SubSample(period=2.0)], n_steps=800, burn_in_steps=120, initial_states=[ic0])
    fc_net = _compute_fc(y_sim[:, 0, :, 0])
    fc_meas = _compute_fc(x_te)
    resid_p1 = dx_te - pred_p1
    resid_te = dx_te - pred_p3
    fc_resid = _compute_fc(resid_te)
    denom_te = max(float(np.sum((dx_te - dx_te.mean(axis=0)) ** 2)), 1e-12)
    r2_p1_te = float(1.0 - np.sum(resid_p1 ** 2) / denom_te)
    r2_te = float(1.0 - np.sum(resid_te ** 2) / denom_te)

    # Held-out sample run (sub-0005) derivative decomposition
    s5_dx = rest_te[0]["dx"][6:76]
    s5_net = eval_sindy_rhs(rest_te[0]["x"][6:76], xi_p3, lam=0.21)
    s5_res = s5_dx - s5_net
    s5_r2 = float(1.0 - np.sum(s5_res ** 2) / max(float(np.sum((s5_dx - s5_dx.mean(axis=0)) ** 2)), 1e-12))

    return {
        "g_sc": g_sc,
        "xi_p1": xi_p1,
        "xi_p3": xi_p3,
        "intra_m": intra_m,
        "contra_m": contra_m,
        "inter_m": inter_m,
        "ec_sc_intra": np.asarray(ec_sc_intra),
        "ec_sc_inter": np.asarray(ec_sc_inter),
        "roi_r_sc": _roi_deriv_corrs(pred_sc_te, dx_te),
        "roi_r_p1": _roi_deriv_corrs(pred_p1, dx_te),
        "roi_r_p3": _roi_deriv_corrs(pred_p3, dx_te),
        "fc_meas": fc_meas,
        "fc_net": fc_net,
        "fc_resid": fc_resid,
        "mean_abs_fc_meas": float(np.mean(np.abs(fc_meas[tril]))),
        "mean_abs_fc_net": float(np.mean(np.abs(fc_net[tril]))),
        "mean_abs_fc_resid": float(np.mean(np.abs(fc_resid[tril]))),
        "fc_sim_r": _safe_pearson(fc_net[tril], fc_meas[tril]),
        "r2_p1_te": r2_p1_te,
        "r2_te": r2_te,
        "s5_r2": s5_r2,
        "s5_dx": s5_dx,
        "s5_net": s5_net,
        "s5_res": s5_res,
    }


def _plot_edge_functions(ax: plt.Axes, xi_p3: Sequence[np.ndarray], masks: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    """Fig. 1D-style derivative plot: individual edge functions (subsample) + median per category."""
    intra_m, contra_m, inter_m = masks
    xs = np.linspace(-2.0, 2.0, 120)
    pow_x = np.stack([xs ** p for p in range(1, 4)], axis=1)  # (120, 3)
    rng = np.random.RandomState(42)

    def _curves(mask: np.ndarray, n_sub: int = 200) -> np.ndarray:
        idx = np.where(mask)
        sel = rng.choice(len(idx[0]), size=min(n_sub, len(idx[0])), replace=False)
        coeffs = np.stack([w[idx][sel] for w in xi_p3], axis=1)  # (n_sel, 3)
        return pow_x @ coeffs.T  # (120, n_sel)

    def _median_curve(mask: np.ndarray) -> np.ndarray:
        idx = np.where(mask)
        coeffs = np.stack([w[idx] for w in xi_p3], axis=1)  # (n_edges, 3)
        return pow_x @ np.median(coeffs, axis=0)

    y_intra = _median_curve(intra_m)
    y_inter = _median_curve(inter_m)
    ax.plot(xs, -0.21 * xs, color="#111827", lw=2.0, ls="--", label="Diagonal (-λx)")
    ax.plot(xs, _curves(contra_m), color="#1d4ed8", lw=0.5, alpha=0.10)
    ax.plot(xs, _curves(intra_m), color="#059669", lw=0.5, alpha=0.06)
    ax.plot(xs, _curves(inter_m), color="#dc2626", lw=0.5, alpha=0.06)
    ax.plot(xs, _median_curve(contra_m), color="#1d4ed8", lw=2.2, label="Contralateral (median)")
    ax.plot(xs, y_intra, color="#059669", lw=2.0, label="Intrahemispheric (median)")
    ax.plot(xs, y_inter, color="#dc2626", lw=2.0, label="Interhem. (median)")
    ax.axhline(0.0, color="#9ca3af", lw=0.7)
    ax.set_xlabel(r"Neighbor Activity $x_k$ [z]")
    ax.set_ylabel(r"Edge Function $E(x_k)$")
    ax.set_title("c. Learned Edge Polynomials (p=3, Fig. 1D; thin = individual edges)", fontsize=9.6)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Zoom inset so flat intrahemispheric / non-contra interhemispheric medians are readable
    ax_in = ax.inset_axes([0.56, 0.56, 0.41, 0.39])
    ax_in.plot(xs, y_intra, color="#059669", lw=1.7)
    ax_in.plot(xs, y_inter, color="#dc2626", lw=1.7)
    ax_in.axhline(0.0, color="#9ca3af", lw=0.5)
    lim = max(float(np.max(np.abs(np.concatenate([y_intra, y_inter])))), 5e-4) * 1.25
    ax_in.set_ylim(-lim, lim)
    ax_in.set_title("Intra / Inter zoom", fontsize=7.0, pad=2)
    ax_in.tick_params(labelsize=6.2)
    ax_in.grid(alpha=0.25)


def plot_fig1_network_ode_decomposition(res: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Plot Kashyap et al. (2025) Fig. 1 reproduction on held-out OpenNeuro ds002790."""
    fig = plt.figure(figsize=(15.4, 8.6))
    gs_top = fig.add_gridspec(1, 3, left=0.055, right=0.975, top=0.93, bottom=0.56, wspace=0.40)
    gs_bot = fig.add_gridspec(1, 4, left=0.045, right=0.975, top=0.43, bottom=0.08, wspace=0.52)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_c = fig.add_subplot(gs_top[0, 2])
    ax_d = fig.add_subplot(gs_bot[0, 0])
    ax_e = fig.add_subplot(gs_bot[0, 1])
    ax_f = fig.add_subplot(gs_bot[0, 2])
    ax_g = fig.add_subplot(gs_bot[0, 3])

    # Panel a: Held-out derivative decomposition (per-strip z-clipped normalization)
    def _norm(a: np.ndarray) -> np.ndarray:
        return np.clip(a / max(float(np.std(a)) * 2.5, 1e-6), -1.0, 1.0)

    stack = np.concatenate([_norm(res["s5_dx"]).T, np.full((6, 70), np.nan), _norm(res["s5_net"]).T, np.full((6, 70), np.nan), _norm(res["s5_res"]).T], axis=0)
    im0 = ax_a.imshow(stack, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax_a.set_yticks([42, 132, 222])
    ax_a.set_yticklabels(["Measured\ndX/dt", "SINDy\nNetwork", "Residual"], fontsize=8.1)
    ax_a.set_xlabel("Time [TR = 2 s]")
    ax_a.set_title(f"a. Deriv. Sep. (p=3, per-strip norm, R²={res['s5_r2']:.2f})", fontsize=9.5)
    plt.colorbar(im0, ax=ax_a, fraction=0.046)

    # Panel b: Pure data-driven EC-SC correlation across odd vs even polynomial orders
    orders = np.arange(1, 6)
    ax_b.bar(orders - 0.18, res["ec_sc_intra"], width=0.36, color="#1d4ed8", label="Intrahemispheric")
    ax_b.bar(orders + 0.18, res["ec_sc_inter"], width=0.36, color="#eab308", label="Interhemispheric")
    ax_b.axhline(0.0, color="#6b7280", lw=0.8)
    ax_b.set_xticks(orders)
    ax_b.set_xticklabels([f"p^{k}" for k in orders])
    ax_b.set_ylabel("Correlation to DTI SC")
    ax_b.set_title("b. Unbiased EC–SC (p=1–5, α=120, Fig. 1C)", fontsize=9.5)
    ax_b.legend(fontsize=7.8, loc="upper right")
    ax_b.grid(alpha=0.25, axis="y")

    # Panel c: Learned polynomial edge functions + zoom inset
    _plot_edge_functions(ax_c, res["xi_p3"], (res["intra_m"], res["contra_m"], res["inter_m"]))

    # Panel d: Split FC matrix (Upper = Measured BOLD FC, Lower = C++ SINDy p=1 Sim FC)
    im3 = ax_d.imshow(_split_fc_matrix(res["fc_meas"], res["fc_net"]), cmap="cividis", vmin=-0.1, vmax=0.8)
    n_r = res["fc_meas"].shape[0]
    halo = [pe.withStroke(linewidth=2.0, foreground="#111827")]
    ax_d.text(n_r * 0.96, n_r * 0.06, "Upper:\nMeas", color="white", fontsize=7.0, ha="right", va="top", path_effects=halo)
    ax_d.text(n_r * 0.04, n_r * 0.94, "Lower:\nSim (p=1)", color="white", fontsize=7.0, ha="left", va="bottom", path_effects=halo)
    ax_d.set_xlabel("ROI Index")
    ax_d.set_ylabel("ROI Index")
    ax_d.set_title(
        f"d. FC (p=1 sim, r={res['fc_sim_r']:.2f})\n|Meas|={res['mean_abs_fc_meas']:.2f}, |Sim|={res['mean_abs_fc_net']:.2f}",
        fontsize=9.0,
    )
    plt.colorbar(im3, ax=ax_d, fraction=0.046)

    # Panel e: Residual FC matrix (Fig. 1F)
    im4 = ax_e.imshow(res["fc_resid"], cmap="cividis", vmin=-0.1, vmax=0.8)
    ax_e.set_xlabel("ROI Index")
    ax_e.set_title(f"e. Residual FC (p=3)\nmean |FC_res|={res['mean_abs_fc_resid']:.2f}", fontsize=9.1)
    plt.colorbar(im4, ax=ax_e, fraction=0.046)

    # Panel f: Axial MNI DK-84 glass-brain map of held-out ROI deriv r
    _plot_axial_glass_brain(
        ax_f, data, res["roi_r_p3"], cmap="cividis", vmin=0.0, vmax=0.65,
        title=f"f. ROI Deriv r (p=3, med={np.median(res['roi_r_p3']):.2f})",
        cbar_label="Pearson r",
    )

    # Panel g: Fixed-SC BNM vs Linear SINDy vs Cubic SINDy
    bp = ax_g.boxplot(
        [res["roi_r_sc"], res["roi_r_p1"], res["roi_r_p3"]],
        tick_labels=["Fixed-SC\n(FitProb)", "SINDy\n(p=1)", "SINDy\n(p=3)"],
        patch_artist=True,
    )
    for patch, col in zip(bp["boxes"], ["#9ca3af", "#60a5fa", "#1d4ed8"]):
        patch.set_facecolor(col)
    ax_g.set_ylabel("Held-Out ROI Deriv r")
    ax_g.set_title("g. System ID vs. Fixed-SC\n(sub-0005/0006)", fontsize=9.0)
    ax_g.tick_params(axis="x", labelsize=8.0)
    ax_g.grid(alpha=0.25, axis="y")

    return fig


# ---------------------------------------------------------------------------
# Figure 2 (Paper Fig. 5): Pareto Trade-Off & Emergent HRF in TVB C++
# ---------------------------------------------------------------------------

def _spm_hrf(t: np.ndarray) -> np.ndarray:
    g1 = stats.gamma.pdf(t, a=6.0, scale=1.0)
    g2 = stats.gamma.pdf(t, a=16.0, scale=1.0)
    h = g1 - g2 / 6.0
    return h / max(float(np.max(h)), 1e-12) * 0.50


def _simulate_impulse_hrf(xi_list: Sequence[np.ndarray], lam: float, roi_idx: int, n_steps: int = 350, dt: float = 0.1) -> np.ndarray:
    """Simulate a brief triangular/Gaussian stimulus pulse in TVB C++ ``SindyBoldNetworkExpr``."""
    from tvb.datatypes import equations, patterns
    from tvb.simulator.mosaic import Simulator

    n_nodes = xi_list[0].shape[0]
    net = make_sindy_mosaic_net(xi_list, lam=lam, dt=dt, sigma=0.0)
    sn = net.subnets[0]
    w_stim = np.zeros(n_nodes, dtype=np.float64)
    w_stim[roi_idx] = 1.0
    temp = equations.Gaussian(parameters={"amp": 0.45, "midpoint": 2.5, "sigma": 0.9, "offset": 0.0})
    stim = patterns.StimuliRegion(temporal=temp, weight=w_stim)
    sn.add_stimulus(stim, stimulus_cvar="X", projection_scale=1.0)
    net.configure()
    ic = np.zeros((3, n_nodes, 1), dtype=np.float32)
    sim = Simulator(nets=net, simulation_length=n_steps * dt, monitors=[monitors.Raw()], backend="cpp")
    sim.configure()
    (_, y), = sim.run(initial_conditions=[ic])
    return np.asarray(y[:, 0, roi_idx, 0], dtype=np.float64)


def run_fig2_hyperparameter_pareto_and_hrf(
    data: Dict[str, object],
    runs: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Sweep ridge alpha & decay lambda for Pareto trade-off and simulate C++ HRFs (Fig. 5)."""
    sc = data["sc"]
    intra_m, _, _ = _hemisphere_masks(data["region_labels"])
    rest_tr, rest_te = runs["restingstate"][:4], runs["restingstate"][4:]
    x_te = np.concatenate([r["x"][4:-4] for r in rest_te], axis=0)
    dx_te = np.concatenate([r["dx"][4:-4] for r in rest_te], axis=0)

    # Paper Fig. 5A: "models are varied using different sparsity thresholds, as well as
    # varying the diagonal constraint lambda" (lambda varied -0.06 to -0.4 in magnitude).
    thrs = [0.0, 0.005, 0.01, 0.02, 0.04]
    lams = [0.06, 0.10, 0.14, 0.21, 0.30, 0.40]
    pareto_sc = np.zeros((len(lams), len(thrs)))
    pareto_dyn = np.zeros((len(lams), len(thrs)))
    pareto_adj = np.zeros((len(lams), len(thrs)))
    n_te = x_te.shape[0]
    for li, lam in enumerate(lams):
        for ti, thr in enumerate(thrs):
            xi = fit_constrained_sindy(rest_tr, lam=lam, order=1, alpha=120.0, threshold=thr)
            pred = eval_sindy_rhs(x_te, xi, lam=lam)
            pareto_sc[li, ti] = _safe_pearson(xi[0][intra_m], sc[intra_m])
            pareto_dyn[li, ti] = float(np.median(_roi_deriv_corrs(pred, dx_te)))
            # sklearn-style adjusted R^2 per target ROI, k = nonzero coefficients after thresholding
            ss_res = np.sum((dx_te - pred) ** 2, axis=0)
            ss_tot = np.maximum(np.sum((dx_te - dx_te.mean(axis=0)) ** 2, axis=0), 1e-12)
            r2 = 1.0 - ss_res / ss_tot
            k = (np.abs(xi[0]) > 0.0).sum(axis=1)
            dof = n_te - k - 1
            adj = np.where(dof > 0, 1.0 - (1.0 - r2) * (n_te - 1) / np.maximum(dof, 1), -1.0)
            pareto_adj[li, ti] = float(np.median(adj))

    # Paper Methods "Optimization and hyperparameters" selection: adjusted R^2 > 0.1 AND
    # first-order EC-SC correlation > 0.4. At N = 6 no grid point may satisfy both; then
    # fall back honestly to the max EC-SC among adjusted-R^2-feasible points.
    crit_adj = pareto_adj > 0.1
    crit_ecsc = pareto_sc > 0.4
    sel_mask = crit_adj & crit_ecsc
    if sel_mask.any():
        cand = [tuple(p) for p in np.argwhere(sel_mask)]
        sel_li, sel_ti = max(cand, key=lambda p: pareto_dyn[p[0], p[1]])
        sel_note = "paper criteria (adj. R2 > 0.1 and EC-SC r > 0.4)"
    elif crit_adj.any():
        cand = [tuple(p) for p in np.argwhere(crit_adj)]
        sel_li, sel_ti = max(cand, key=lambda p: pareto_sc[p[0], p[1]])
        sel_note = "max EC-SC among adj. R2 > 0.1 (no point reaches EC-SC r > 0.4 at N=6)"
    else:
        sel_li, sel_ti = np.unravel_index(np.argmax(pareto_adj), pareto_adj.shape)
        sel_note = "max adj. R2 (no point meets the paper criteria at N=6)"

    # Order sweep p=1..7 (paper: "up to the maximum order of seven")
    ord_sc, ord_dyn = [], []
    for p_ord in range(1, 8):
        xi_o = fit_constrained_sindy(rest_tr, lam=0.21, order=p_ord, alpha=120.0)
        ord_sc.append(_safe_pearson(xi_o[0][intra_m], sc[intra_m]))
        ord_dyn.append(float(np.median(_roi_deriv_corrs(eval_sindy_rhs(x_te, xi_o, lam=0.21), dx_te))))

    # Emergent HRFs in TVB C++ across lambda (Thalamus) and across ROIs (lam=0.21)
    labels = list(data["region_labels"])
    thal_idx = labels.index("L.TH") if "L.TH" in labels else 0
    t_hrf = np.arange(1, 351) * 0.1
    hrf_by_lam = {}
    for lam in lams:
        xi_l = fit_constrained_sindy(rest_tr, lam=lam, order=3, alpha=120.0)
        hrf_by_lam[lam] = _simulate_impulse_hrf(xi_l, lam=lam, roi_idx=thal_idx, n_steps=350, dt=0.1)

    xi_21 = fit_constrained_sindy(rest_tr, lam=0.21, order=3, alpha=120.0)
    sample_rois = list(range(0, sc.shape[0], 3))
    hrf_rois = np.stack([_simulate_impulse_hrf(xi_21, lam=0.21, roi_idx=ri, n_steps=350, dt=0.1) for ri in sample_rois], axis=0)

    return {
        "lams": lams,
        "thrs": thrs,
        "pareto_sc": pareto_sc,
        "pareto_dyn": pareto_dyn,
        "pareto_adj": pareto_adj,
        "sel_li": int(sel_li),
        "sel_ti": int(sel_ti),
        "sel_note": sel_note,
        "sel_lam": float(lams[sel_li]),
        "sel_thr": float(thrs[sel_ti]),
        "sel_ecsc": float(pareto_sc[sel_li, sel_ti]),
        "sel_dyn": float(pareto_dyn[sel_li, sel_ti]),
        "sel_adj": float(pareto_adj[sel_li, sel_ti]),
        "ord_sc": np.asarray(ord_sc),
        "ord_dyn": np.asarray(ord_dyn),
        "t_hrf": t_hrf,
        "spm_hrf": _spm_hrf(t_hrf),
        "hrf_by_lam": hrf_by_lam,
        "hrf_rois": hrf_rois,
        "thal_label": labels[thal_idx],
    }


def plot_fig2_hyperparameter_pareto_and_hrf(res: Dict[str, object]) -> plt.Figure:
    """Plot Kashyap et al. (2025) Fig. 5A–D Pareto trade-off & TVB C++ emergent HRFs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    cmap = plt.cm.viridis

    for li, lam in enumerate(res["lams"]):
        col = cmap(li / max(len(res["lams"]) - 1, 1))
        axes[0, 0].plot(res["pareto_sc"][li], res["pareto_dyn"][li], "o-", color=col, lw=1.8, ms=6, label=rf"$\lambda={lam:.2f}$")
    axes[0, 0].scatter(
        [res["pareto_sc"][res["sel_li"], res["sel_ti"]]], [res["pareto_dyn"][res["sel_li"], res["sel_ti"]]],
        s=150, facecolors="none", edgecolors="#ec4899", lw=2.2, zorder=6, label="Selected",
    )
    sc_all = np.asarray(res["pareto_sc"], dtype=np.float64)
    sc_min, sc_max = float(np.min(sc_all)), float(np.max(sc_all))
    sc_pad = max(0.015 * max(sc_max - sc_min, 1e-3), 0.01)
    if sc_max >= 0.39:
        axes[0, 0].axvline(0.4, color="#ec4899", ls=":", lw=1.1, alpha=0.7)
        axes[0, 0].text(0.403, axes[0, 0].get_ylim()[0] + 0.005, "EC-SC > 0.4", fontsize=6.8, color="#ec4899", rotation=90, va="bottom")
    else:
        axes[0, 0].set_xlim(sc_min - sc_pad, sc_max + sc_pad)
        axes[0, 0].annotate(
            "Paper criterion:\nEC–SC > 0.4 →\n(off-scale)",
            xy=(0.985, 0.96), xycoords="axes fraction",
            ha="right", va="top", fontsize=6.9, color="#be185d",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fdf2f8", ec="#ec4899", lw=0.8, alpha=0.92),
        )
    axes[0, 0].set_xlabel(r"Intrahemispheric $p^1$ EC–SC Correlation")
    axes[0, 0].set_ylabel("Held-Out Median ROI Deriv r")
    axes[0, 0].set_title(
        f"a. Pareto: threshold × λ (Fig. 5A)\nSelected: λ={res['sel_lam']:.2f}, thr={res['sel_thr']:.3f}",
        fontsize=9.4,
    )
    axes[0, 0].legend(fontsize=7.2, loc="lower right", ncol=2)
    axes[0, 0].grid(alpha=0.25)

    orders = np.arange(1, 8)
    axes[0, 1].plot(orders, res["ord_dyn"], "o-", color="#1d4ed8", lw=2.0, ms=6, label="Dynamics r (left)")
    axes[0, 1].set_xlabel("Polynomial Order p")
    axes[0, 1].set_ylabel("Held-Out Median ROI Deriv r", color="#1d4ed8")
    ax_t = axes[0, 1].twinx()
    ax_t.plot(orders, res["ord_sc"], "s--", color="#d97706", lw=2.0, ms=6, label="Intra EC–SC r (right)")
    ax_t.set_ylim(0.15, 0.25)
    ax_t.set_ylabel(r"$p^1$ Intra EC–SC r", color="#d97706")
    h_b0, l_b0 = axes[0, 1].get_legend_handles_labels()
    h_b1, l_b1 = ax_t.get_legend_handles_labels()
    axes[0, 1].legend(h_b0 + h_b1, l_b0 + l_b1, fontsize=7.8, loc="center left")
    axes[0, 1].set_xticks(orders)
    axes[0, 1].set_title("b. Effect of Polynomial Order p=1–7 (Fig. 5B)\n(finite-sample N=4 trend may invert the paper's)", fontsize=9.2)
    axes[0, 1].grid(alpha=0.25)

    # Overlay Gaussian stimulus pulse used in _simulate_impulse_hrf
    pulse = 0.45 * np.exp(-0.5 * ((res["t_hrf"] - 2.5) / 0.9) ** 2)
    for li, lam in enumerate(res["lams"]):
        col = cmap(li / max(len(res["lams"]) - 1, 1))
        axes[1, 0].plot(res["t_hrf"], res["hrf_by_lam"][lam], color=col, lw=1.8, label=rf"$\lambda={lam:.2f}$")
    axes[1, 0].fill_between(res["t_hrf"], 0.0, pulse, color="#9ca3af", alpha=0.22, label="Input pulse")
    axes[1, 0].plot(res["t_hrf"], res["spm_hrf"], "k--", lw=1.8, label="SPM HRF")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Response (a.u.)")
    axes[1, 0].set_title(f"c. C++ Impulse HRF vs. λ ({res['thal_label']}, Fig. 5C)", fontsize=10.4)
    axes[1, 0].legend(fontsize=7.3, loc="upper right", ncol=2)
    axes[1, 0].grid(alpha=0.25)

    for row in res["hrf_rois"]:
        axes[1, 1].plot(res["t_hrf"], row, color="#3b82f6", alpha=0.35, lw=1.0)
    axes[1, 1].plot(res["t_hrf"], res["spm_hrf"], "k--", lw=2.0, label="SPM HRF")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Response (a.u.)")
    axes[1, 1].set_title(r"d. Regional HRF Variability ($\lambda=0.21$, Fig. 5D)", fontsize=10.4)
    axes[1, 1].legend(fontsize=8.0, loc="upper right")
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 3 (Paper Figs. 2 & 7): Cross-Task Specificity & LOSO RT Separation
# ---------------------------------------------------------------------------

def _integrate_trial_sep(x_win: np.ndarray, dx_sep: np.ndarray, tr: float) -> np.ndarray:
    inc = np.zeros_like(dx_sep)
    inc[1:] = np.cumsum(0.5 * (dx_sep[:-1] + dx_sep[1:]) * tr, axis=0)
    return x_win[0:1] + inc


def _trial_onset_slice(
    ev: Sequence[object],
    task_name: str,
    n_tr: int,
    tr: float,
    win_trs: int,
) -> Optional[Tuple[float, slice]]:
    onset, rt, ttype, acc = float(ev[0]), float(ev[1]), str(ev[2]), str(ev[3])
    if not np.isfinite(rt) or rt <= 0.15:
        return None
    if task_name == "workingmemory" and ("active" not in ttype or acc != "correct"):
        return None
    if task_name == "stopsignal" and ttype != "go":
        return None
    i0 = int(np.round(onset / tr))
    if i0 < 2 or i0 + win_trs >= n_tr - 2:
        return None
    return rt, slice(i0, i0 + win_trs)


def _collect_loso_trials(
    runs: Dict[str, List[Dict[str, object]]],
    task_name: str,
    tr: float = 2.0,
    win_trs: int = 7,
) -> Dict[str, object]:
    """Compute LOSO-separated trial trajectories for Unsep, RestBL, TaskBL, and ACM."""
    n_sub = len(runs[task_name])
    rts: List[float] = []
    subs: List[int] = []
    buckets: Dict[str, List[np.ndarray]] = {k: [] for k in ("unsep", "rest_bl", "task_bl", "acm")}
    d_rest_all: List[np.ndarray] = []
    d_task_all: List[np.ndarray] = []
    dx_all: List[np.ndarray] = []
    x0_all: List[np.ndarray] = []

    for ho_i in range(n_sub):
        xi_r = fit_constrained_sindy([r for k, r in enumerate(runs["restingstate"]) if k != ho_i], lam=0.21, order=3, alpha=120.0)
        xi_t = fit_constrained_sindy([r for k, r in enumerate(runs[task_name]) if k != ho_i], lam=0.21, order=3, alpha=120.0)
        run = runs[task_name][ho_i]
        nr = eval_sindy_rhs(run["x"], xi_r, lam=0.21)
        nt = eval_sindy_rhs(run["x"], xi_t, lam=0.21)
        for ev in run["events"]:
            parsed = _trial_onset_slice(ev, task_name, run["x"].shape[0], tr, win_trs)
            if parsed is None:
                continue
            rt, sl = parsed
            rts.append(rt)
            subs.append(ho_i)
            xw, dxw = run["x"][sl], run["dx"][sl]
            buckets["unsep"].append(xw)
            buckets["rest_bl"].append(_integrate_trial_sep(xw, dxw - nr[sl], tr))
            buckets["task_bl"].append(_integrate_trial_sep(xw, dxw - nt[sl], tr))
            buckets["acm"].append(_integrate_trial_sep(xw, dxw - (nr[sl] - nt[sl]), tr))
            d_rest_all.append(nr[sl])
            d_task_all.append(nt[sl])
            dx_all.append(dxw)
            x0_all.append(xw[0:1])

    return {
        "rts": np.asarray(rts),
        "subs": np.asarray(subs, dtype=np.int64),
        "arrays": {k: np.stack(v, axis=0) for k, v in buckets.items()},
        "d_rest": np.stack(d_rest_all, axis=0),
        "d_task": np.stack(d_task_all, axis=0),
        "dx": np.stack(dx_all, axis=0),
        "x0": np.stack(x0_all, axis=0),
    }


def _spatiotemporal_abs_r(arr: np.ndarray, rts: np.ndarray) -> np.ndarray:
    flat = arr.reshape(len(rts), -1)
    return np.array([abs(_safe_pearson(flat[:, j], rts)) for j in range(flat.shape[1])])


def run_fig3_rest_task_separation_and_rt(
    data: Dict[str, object],
    runs: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Cross-task specificity matrix (Fig. 7B) and LOSO RT separation (Fig. 2B–D)."""
    conds = ("restingstate", "workingmemory", "stopsignal")
    cross_mat = np.zeros((3, 3), dtype=np.float64)
    for ti, t_tr in enumerate(conds):
        xi_m = fit_constrained_sindy(runs[t_tr][:4], lam=0.21, order=3, alpha=120.0)
        for ej, t_ev in enumerate(conds):
            x_ev = np.concatenate([r["x"][4:-4] for r in runs[t_ev][4:]], axis=0)
            dx_ev = np.concatenate([r["dx"][4:-4] for r in runs[t_ev][4:]], axis=0)
            cross_mat[ti, ej] = float(np.median(_roi_deriv_corrs(eval_sindy_rhs(x_ev, xi_m, lam=0.21), dx_ev)))

    wm = _collect_loso_trials(runs, "workingmemory", tr=float(data["tr"]))
    ss = _collect_loso_trials(runs, "stopsignal", tr=float(data["tr"]))

    # Fix double-dipping (Paper pp. 4 & 15): select top-15 (t, roi) indices and peak ROI
    # strictly from the unseparated signal, then evaluate all 4 methods on those fixed indices.
    wm_unsep_r = _spatiotemporal_abs_r(wm["arrays"]["unsep"], wm["rts"])
    ss_unsep_r = _spatiotemporal_abs_r(ss["arrays"]["unsep"], ss["rts"])
    wm_idx = np.argsort(wm_unsep_r)[-15:]
    ss_idx = np.argsort(ss_unsep_r)[-15:]
    wm_top = {k: _spatiotemporal_abs_r(v, wm["rts"])[wm_idx] for k, v in wm["arrays"].items()}
    ss_top = {k: _spatiotemporal_abs_r(v, ss["rts"])[ss_idx] for k, v in ss["arrays"].items()}

    # Peak ROI time-resolved correlation for WM (selected strictly from unseparated signal)
    c_unsep_2d = wm_unsep_r.reshape(7, -1)
    c_acm_2d = _spatiotemporal_abs_r(wm["arrays"]["acm"], wm["rts"]).reshape(7, -1)
    c_task_bl_t = _spatiotemporal_abs_r(wm["arrays"]["task_bl"], wm["rts"]).reshape(7, -1)[:, int(np.argmax(c_unsep_2d.max(axis=0)))]
    c_rest_bl_t = _spatiotemporal_abs_r(wm["arrays"]["rest_bl"], wm["rts"]).reshape(7, -1)[:, int(np.argmax(c_unsep_2d.max(axis=0)))]
    peak_roi = int(np.argmax(c_unsep_2d.max(axis=0)))

    # Generalized (c1, c2) sweep on WM (Fig. 2D), evaluated on fixed unseparated top-15 indices
    base_max = float(wm_top["unsep"].mean())
    c1_vals = np.linspace(-1.0, 3.0, 11)
    c2_vals = np.linspace(-3.0, 1.0, 13)
    delta_grid = np.zeros((len(c1_vals), len(c2_vals)))
    for i, c1 in enumerate(c1_vals):
        for j, c2 in enumerate(c2_vals):
            dx_s = wm["dx"] - (c1 * wm["d_rest"] + c2 * wm["d_task"])
            inc = np.zeros_like(dx_s)
            inc[:, 1:, :] = np.cumsum(0.5 * (dx_s[:, :-1, :] + dx_s[:, 1:, :]) * float(data["tr"]), axis=1)
            xs = wm["x0"] + inc
            delta_grid[i, j] = float(_spatiotemporal_abs_r(xs, wm["rts"])[wm_idx].mean() - base_max)

    # Compact brain-behaviour decoding analog (Paper Figs. 3B/C): LOSO ridge prediction of RT
    # from trial windows (Unseparated vs ACM). The paper uses scikit-learn Elastic Net; sklearn
    # is unavailable in this environment, so closed-form ridge is used and disclosed.
    def _loso_ridge_r(arr: np.ndarray, rts: np.ndarray, subs: np.ndarray, alpha: float = 50.0) -> float:
        flat = arr.reshape(len(rts), -1)
        pred = np.full(len(rts), np.nan)
        for s in np.unique(subs):
            te = subs == s
            tr_ = ~te
            mu = flat[tr_].mean(axis=0, keepdims=True)
            sd = np.maximum(flat[tr_].std(axis=0, keepdims=True), 1e-8)
            z_tr = (flat[tr_] - mu) / sd
            z_te = (flat[te] - mu) / sd
            w = np.linalg.solve(z_tr.T @ z_tr + alpha * np.eye(z_tr.shape[1]), z_tr.T @ (rts[tr_] - rts[tr_].mean()))
            pred[te] = z_te @ w + rts[tr_].mean()
        return float(_safe_pearson(pred[~np.isnan(pred)], rts[~np.isnan(pred)]))

    enet_r = {
        "wm": {"unsep": _loso_ridge_r(wm["arrays"]["unsep"], wm["rts"], wm["subs"]),
               "acm": _loso_ridge_r(wm["arrays"]["acm"], wm["rts"], wm["subs"])},
        "ss": {"unsep": _loso_ridge_r(ss["arrays"]["unsep"], ss["rts"], ss["subs"]),
               "acm": _loso_ridge_r(ss["arrays"]["acm"], ss["rts"], ss["subs"])},
    }

    return {
        "cross_mat": cross_mat,
        "wm_n": len(wm["rts"]),
        "ss_n": len(ss["rts"]),
        "wm_top": wm_top,
        "ss_top": ss_top,
        "peak_roi": peak_roi,
        "peak_label": data["region_labels"][peak_roi],
        "t_win": np.arange(7) * float(data["tr"]),
        "c_unsep_t": c_unsep_2d[:, peak_roi],
        "c_task_bl_t": c_task_bl_t,
        "c_rest_bl_t": c_rest_bl_t,
        "c_acm_t": c_acm_2d[:, peak_roi],
        "c1_vals": c1_vals,
        "c2_vals": c2_vals,
        "delta_grid": delta_grid,
        "enet_r": enet_r,
    }


def plot_fig3_rest_task_separation_and_rt(res: Dict[str, object]) -> plt.Figure:
    """Plot Kashyap et al. (2025) Figs. 2B–D & 7B reproduction on OpenNeuro ds002790."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))

    # Panel a: Cross-task ODE prediction matrix
    im0 = axes[0, 0].imshow(res["cross_mat"], cmap="Purples")
    lbls = ["Rest", "WM", "StopSig"]
    axes[0, 0].set_xticks(range(3)); axes[0, 0].set_xticklabels(lbls)
    axes[0, 0].set_yticks(range(3)); axes[0, 0].set_yticklabels(lbls)
    for i in range(3):
        for j in range(3):
            axes[0, 0].text(j, i, f"{res['cross_mat'][i, j]:.3f}", ha="center", va="center",
                            color="white" if res["cross_mat"][i, j] > res["cross_mat"].mean() else "black", fontsize=9.5)
    axes[0, 0].set_xlabel("Evaluated Held-Out Condition")
    axes[0, 0].set_ylabel("Training Condition")
    axes[0, 0].set_title("a. Cross-Condition ODE Specificity (Fig. 7B)", fontsize=10.3)
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, label="Median ROI r")

    # Panel b: Time-resolved |r| with RT on peak WM ROI (Unsep, TaskBL, RestBL, ACM — Fig. 2B)
    axes[0, 1].plot(res["t_win"], res["c_unsep_t"], "o--", color="#6b7280", lw=1.8, label="Unseparated")
    axes[0, 1].plot(res["t_win"], res["c_task_bl_t"], "^-", color="#0ea5e9", lw=1.6, label="TaskBL (0, +1)")
    axes[0, 1].plot(res["t_win"], res["c_rest_bl_t"], "v-", color="#10b981", lw=1.6, label="RestBL (1, 0)")
    axes[0, 1].plot(res["t_win"], res["c_acm_t"], "s-", color="#7c3aed", lw=2.2, label="ACM (1, -1)")
    axes[0, 1].set_xlabel("Time from Stimulus Onset [s]")
    axes[0, 1].set_ylabel(r"$|r(\mathrm{BOLD}, \mathrm{RT})|$")
    axes[0, 1].set_title(f"b. Peak WM ROI RT Profile ({res['peak_label']}, Fig. 2B)", fontsize=10.3)
    axes[0, 1].legend(fontsize=7.6, loc="upper right")
    axes[0, 1].grid(alpha=0.25)

    # Panel c: Top-15 |r| boxplot across separation frameworks (WM & StopSignal)
    keys = ["unsep", "task_bl", "rest_bl", "acm"]
    cols = ["#9ca3af", "#93c5fd", "#6ee7b7", "#a78bfa"]
    pos_wm = np.arange(4) - 0.18
    pos_ss = np.arange(4) + 0.18
    for p, k, c in zip(pos_wm, keys, cols):
        bp = axes[1, 0].boxplot([res["wm_top"][k]], positions=[p], widths=0.30, patch_artist=True)
        bp["boxes"][0].set_facecolor(c)
    for p, k, c in zip(pos_ss, keys, cols):
        bp = axes[1, 0].boxplot([res["ss_top"][k]], positions=[p], widths=0.30, patch_artist=True)
        bp["boxes"][0].set_facecolor(c)
        bp["boxes"][0].set_hatch("//")
    axes[1, 0].set_xticks(range(4))
    axes[1, 0].set_xticklabels(["Unsep", "Task BL\n(0, 1)", "Rest BL\n(1, 0)", "ACM\n(1, -1)"], fontsize=8.8)
    axes[1, 0].set_ylabel("Fixed Unsep Top-15 |r| with RT")
    axes[1, 0].set_title(f"c. LOSO RT Correlates (WM N={res['wm_n']}, SS N={res['ss_n']})", fontsize=9.8)
    from matplotlib.patches import Patch
    axes[1, 0].legend(
        handles=[
            Patch(facecolor="#e5e7eb", edgecolor="#374151", label=f"WM (N={res['wm_n']})"),
            Patch(facecolor="#e5e7eb", edgecolor="#374151", hatch="//", label=f"SS (N={res['ss_n']})"),
        ],
        fontsize=7.8,
        loc="upper right",
    )
    axes[1, 0].grid(alpha=0.25, axis="y")

    # Panel d: (c1, c2) sweep on WM (Fig. 2D) — Task BL is (c1=0, c2=+1) per Eq. 7
    ext = [res["c2_vals"][0], res["c2_vals"][-1], res["c1_vals"][0], res["c1_vals"][-1]]
    vmax_d = max(float(np.max(np.abs(res["delta_grid"]))), 0.005)
    im3 = axes[1, 1].imshow(res["delta_grid"], origin="lower", extent=ext, aspect="auto", cmap="PuOr_r", vmin=-vmax_d, vmax=vmax_d)
    c2_mesh, c1_mesh = np.meshgrid(res["c2_vals"], res["c1_vals"])
    levels = np.linspace(-vmax_d * 0.75, vmax_d * 0.75, 7)
    axes[1, 1].contour(c2_mesh, c1_mesh, res["delta_grid"], levels=levels, colors="#1f2937", linewidths=0.45, alpha=0.45)
    axes[1, 1].plot([-3.0, 1.0], [3.0, -1.0], color="#111827", ls="--", lw=1.3, alpha=0.85, label="ACM diagonal (c1+c2=0)")
    axes[1, 1].scatter([0.0, 1.0, -1.0], [1.0, 0.0, 1.0], c=["#10b981", "#3b82f6", "#7c3aed"], s=75, edgecolor="white", zorder=5)
    halo = [pe.withStroke(linewidth=2.4, foreground="#111827")]
    axes[1, 1].text(0.06, 1.06, "Rest (1, 0)", color="white", fontsize=8.0, fontweight="bold", path_effects=halo)
    axes[1, 1].text(0.92, 0.12, "Task (0, +1)", color="white", fontsize=8.0, ha="right", fontweight="bold", path_effects=halo)
    axes[1, 1].text(-0.85, 1.22, "ACM (1, -1)", color="white", fontsize=8.0, ha="left", fontweight="bold", path_effects=halo)
    axes[1, 1].set_xlim(res["c2_vals"][0], res["c2_vals"][-1])
    axes[1, 1].set_ylim(res["c1_vals"][0], res["c1_vals"][-1])
    axes[1, 1].set_xlabel(r"$c_2$ (Task weight)")
    axes[1, 1].set_ylabel(r"$c_1$ (Rest weight)")
    axes[1, 1].set_title(r"d. $\Delta$ Fixed Top-15 RT |r| Sweep (WM, Fig. 2D; paper grid)", fontsize=9.2)
    axes[1, 1].legend(fontsize=7.6, loc="lower left", framealpha=0.85)
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, label=r"$\Delta |r|$ vs. Unsep")

    fig.tight_layout(w_pad=2.4)
    return fig


# ---------------------------------------------------------------------------
# Figure 4 (Bonus): Native TVB C++ models.NeuralODE + Whole-Brain Fine-Tuning
# ---------------------------------------------------------------------------

def run_fig4_neural_ode_bonus(
    data: Dict[str, object],
    runs: Dict[str, List[Dict[str, object]]],
    res1: Dict[str, object],
) -> Dict[str, object]:
    """Train a 2-stage TVB C++ ``NeuralODE`` (derivatives + whole-brain FC adjoint)."""
    sc = data["sc"]
    tril = np.tril_indices(sc.shape[0], k=-1)
    rest_tr, rest_te = runs["restingstate"][:4], runs["restingstate"][4:]
    x_tr = np.concatenate([r["x"][4:-4] for r in rest_tr], axis=0)
    dx_tr = np.concatenate([r["dx"][4:-4] for r in rest_tr], axis=0)
    x_te = np.concatenate([r["x"][4:-4] for r in rest_te], axis=0)
    dx_te = np.concatenate([r["dx"][4:-4] for r in rest_te], axis=0)
    fc_tr = _compute_fc(x_tr)
    fc_te = _compute_fc(x_te)

    # Use linear SINDy (xi_p1[0]) for a strictly apples-to-apples FC comparison against SINDy (p=1).
    xi_r = res1["xi_p3"]
    w1 = res1["xi_p1"][0]
    c_tr = (x_tr @ w1.T).reshape(-1, 1).astype(np.float32)
    c_te = (x_te @ w1.T).reshape(-1, 1).astype(np.float32)

    node_m = models.NeuralODE(
        state_variables=("X",),
        cvar=np.array([0], dtype=np.int32),
        hidden_dims=(16, 16),
        activation="tanh",
        seed=42,
    )
    node_m.configure()
    res_s1 = fit_neural_ode_derivatives(
        node_m,
        x_tr.reshape(-1, 1).astype(np.float32),
        dx_tr.reshape(-1, 1).astype(np.float32),
        coupling=c_tr,
        auto_normalize=True,
        lr=5e-3,
        n_steps=180,
        polish_lbfgs=True,
        lbfgs_maxiter=25,
    )

    # Evaluate Stage-1 BEFORE whole-brain fine-tuning
    pred_s1_te = node_m.dfun(x_te.reshape(1, -1, 1), c_te.reshape(1, -1, 1))[0, :, 0].reshape(x_te.shape)
    roi_r_s1 = _roi_deriv_corrs(pred_s1_te, dx_te)
    denom_te = max(float(np.sum((dx_te - dx_te.mean(axis=0)) ** 2)), 1e-12)
    r2_s1 = float(1.0 - np.sum((dx_te - pred_s1_te) ** 2) / denom_te)
    rmse_s1 = float(np.sqrt(np.mean((dx_te - pred_s1_te) ** 2)))

    sn_nd = Subnetwork(
        name="nd",
        model=node_m,
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.5 * (0.18 ** 2)]), noise_seed=42)
        ),
        nnodes=sc.shape[0],
    )
    sn_nd.projections = [intra(sn_nd, "X", "X", weights=sp.csr_matrix(w1), coupling=Linear(a=np.array([1.0])))]
    net_nd = NetworkSet(subnets=[sn_nd]).configure()
    res_s2 = fine_tune_neural_ode_whole_brain(
        net_nd,
        targets=[FeatureTarget("fc_tril", fc_tr[tril], voi=0, loss="pearson")],
        extra_params=[FitParameter("nd.intra.a", bounds=(0.3, 2.5))],
        trainable_layers=(-1,),
        anchor_std=0.05,
        anchor_weight=5e-2,
        warmup_macro_steps=5,
        joint_steps=10,
        lr_macro=0.08,
        lr_weights=1e-3,
        monitors=[monitors.SubSample(period=2.0)],
        n_steps=400,
        burn_in_steps=60,
        seed=42,
    )
    g_nd = float(np.asarray(res_s2.params["nd.intra.a"]).ravel()[0])
    fc_nd_sim = _compute_fc(np.asarray(res_s2.outputs[0][1], dtype=np.float64)[:, 0, :, 0])
    fc_r_s2 = _safe_pearson(fc_nd_sim[tril], fc_te[tril])

    pred_s2_te = node_m.dfun(x_te.reshape(1, -1, 1), (g_nd * (x_te @ w1.T)).reshape(1, -1, 1))[0, :, 0].reshape(x_te.shape)
    roi_r_s2 = _roi_deriv_corrs(pred_s2_te, dx_te)
    r2_s2 = float(1.0 - np.sum((dx_te - pred_s2_te) ** 2) / denom_te)
    rmse_s2 = float(np.sqrt(np.mean((dx_te - pred_s2_te) ** 2)))
    std_ratio_s2 = float(np.std(pred_s2_te) / max(float(np.std(dx_te)), 1e-12))

    # Vector-field slices f_theta(X, c) vs cubic SINDy
    x_grid = np.linspace(-2.5, 2.5, 100)
    vf_nd = {}
    for c_val in (-0.4, 0.0, 0.4):
        c_arr = np.full((1, 100, 1), c_val, dtype=np.float32)
        vf_nd[c_val] = np.asarray(node_m.dfun(x_grid.reshape(1, 100, 1), c_arr)[0, :, 0], dtype=np.float64)

    # Report median ROI (representative) alongside best ROI for honest visual evaluation
    order_r = np.argsort(roi_r_s2)
    sample_roi = int(order_r[len(order_r) // 2])
    best_roi = int(order_r[-1])
    s5_x = rest_te[0]["x"][10:80]
    s5_dx = rest_te[0]["dx"][10:80, sample_roi]
    s5_sindy = eval_sindy_rhs(s5_x, xi_r, lam=0.21)[:, sample_roi]
    s5_node = node_m.dfun(s5_x.reshape(1, -1, 1), (g_nd * (s5_x @ w1.T)).reshape(1, -1, 1))[0, :, 0].reshape(s5_x.shape)[:, sample_roi]

    return {
        "loss_s1": np.asarray(res_s1.history_loss),
        "loss_s2": np.asarray(res_s2.history_loss),
        "n_s1_adam": 180,
        "roi_r_s1": roi_r_s1,
        "roi_r_s2": roi_r_s2,
        "r2_s1": r2_s1,
        "r2_s2": r2_s2,
        "rmse_s1": rmse_s1,
        "rmse_s2": rmse_s2,
        "std_ratio_s2": std_ratio_s2,
        "fc_r_s2": fc_r_s2,
        "g_nd": g_nd,
        "x_grid": x_grid,
        "vf_nd": vf_nd,
        "sample_label": data["region_labels"][sample_roi],
        "sample_r": float(roi_r_s2[sample_roi]),
        "best_label": data["region_labels"][best_roi],
        "best_r": float(roi_r_s2[best_roi]),
        "s5_dx": s5_dx,
        "s5_sindy": s5_sindy,
        "s5_node": s5_node,
    }


def plot_fig4_neural_ode_bonus(res: Dict[str, object], res1: Dict[str, object]) -> plt.Figure:
    """Plot 2-stage TVB C++ NeuralODE bonus results vs Fixed-SC and SINDy."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.1))

    # Panel a: Unclipped sequential training losses (Stage 1 AdamW + L-BFGS probes vs running best | Stage 2 WB FC)
    n1 = len(res["loss_s1"])
    n2 = len(res["loss_s2"])
    x1 = np.arange(n1)
    x2 = np.arange(n1, n1 + n2)
    loss_s1 = np.asarray(res["loss_s1"], dtype=np.float64)
    loss_s1_best = np.minimum.accumulate(loss_s1)
    axes[0, 0].semilogy(x1, loss_s1, color="#93c5fd", lw=1.0, alpha=0.8, label="Stage 1: Raw eval (incl. L-BFGS probes)")
    axes[0, 0].semilogy(x1, loss_s1_best, color="#1d4ed8", lw=1.9, label="Stage 1: Best Deriv MSE")
    axes[0, 0].axvline(res["n_s1_adam"], color="#64748b", ls=":", lw=1.2, label="L-BFGS polish")
    axes[0, 0].axvline(n1 - 0.5, color="#111827", ls="--", lw=1.2)
    ax0_t = axes[0, 0].twinx()
    ax0_t.plot(x2, res["loss_s2"], "s-", color="#059669", lw=1.8, ms=4, label="Stage 2: WB FC Loss")
    axes[0, 0].set_xlabel("Sequential Step (Stage 1: Deriv | Stage 2: WB FC)")
    axes[0, 0].set_ylabel("Derivative Loss (log, unclipped)", color="#1d4ed8")
    ax0_t.set_ylabel("Whole-Brain FC Loss", color="#059669")
    axes[0, 0].set_title("a. Two-Stage C++ NeuralODE Training", fontsize=10.4)
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = ax0_t.get_legend_handles_labels()
    axes[0, 0].legend(h0 + h1, l0 + l1, fontsize=7.5, loc="upper left")
    axes[0, 0].grid(alpha=0.25)

    # Panel b: Learned vector-field slices f_theta(X, c)
    for c_val, col in zip((-0.4, 0.0, 0.4), ("#dc2626", "#111827", "#1d4ed8")):
        axes[0, 1].plot(res["x_grid"], res["vf_nd"][c_val], color=col, lw=2.0, label=f"NeuralODE (c={c_val:+.1f})")
    axes[0, 1].plot(res["x_grid"], -0.21 * res["x_grid"], "k:", lw=1.5, label=r"Linear $-\lambda X$")
    axes[0, 1].set_xlabel(r"ROI State $X$ [z]")
    axes[0, 1].set_ylabel(r"Predicted Derivative $\dot{X}$")
    axes[0, 1].set_title("b. Learned Bounded Vector Field (tanh MLP)", fontsize=10.4)
    axes[0, 1].legend(fontsize=7.8, loc="upper right")
    axes[0, 1].grid(alpha=0.25)

    # Panel c: Held-out benchmark across all 5 models + apples-to-apples FC r comparison
    labels = ["Fixed-SC", "SINDy\n(p=1)", "SINDy\n(p=3)", "NeuralODE\n(Stage 1)", "NeuralODE\n(S1+S2 WB)"]
    deriv_meds = [
        float(np.median(res1["roi_r_sc"])),
        float(np.median(res1["roi_r_p1"])),
        float(np.median(res1["roi_r_p3"])),
        float(np.median(res["roi_r_s1"])),
        float(np.median(res["roi_r_s2"])),
    ]
    x_pos = np.arange(5)
    bars = axes[1, 0].bar(
        x_pos, deriv_meds, width=0.58,
        color=["#9ca3af", "#93c5fd", "#60a5fa", "#34d399", "#059669"],
        edgecolor="#1f2937", lw=0.6, label="Median ROI Deriv r",
    )
    for idx_b, (b, val) in enumerate(zip(bars, deriv_meds)):
        if idx_b in (1, 4):
            axes[1, 0].text(b.get_x() + b.get_width() / 2.0, val - 0.025, f"{val:.3f}", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#111827" if idx_b == 1 else "white")
        else:
            axes[1, 0].text(b.get_x() + b.get_width() / 2.0, val + 0.010, f"{val:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    # Overlay WB FC r markers for apples-to-apples comparison (SINDy p=1 vs NeuralODE S1+S2)
    axes[1, 0].scatter([1, 4], [res1["fc_sim_r"], res["fc_r_s2"]], color="#d97706", marker="D", s=65, edgecolor="#111827", zorder=5, label="WB Sim FC r")
    axes[1, 0].text(1.0, res1["fc_sim_r"] + 0.022, f"FC={res1['fc_sim_r']:.2f}", ha="center", fontsize=7.6, color="#92400e", fontweight="bold")
    axes[1, 0].text(4.0, res["fc_r_s2"] + 0.022, f"FC={res['fc_r_s2']:.2f}", ha="center", fontsize=7.6, color="#92400e", fontweight="bold")
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(labels, fontsize=8.2)
    axes[1, 0].set_ylim(0.0, max(max(deriv_meds), res1["fc_sim_r"], res["fc_r_s2"]) + 0.22)
    axes[1, 0].set_ylabel("Held-Out Correlation (Pearson r)")
    axes[1, 0].set_title("c. Held-Out Deriv r & WB Sim FC r (sub-0005/0006)", fontsize=9.8)
    axes[1, 0].legend(fontsize=7.6, loc="upper center", ncol=2)
    axes[1, 0].grid(alpha=0.25, axis="y")

    # Panel d: Held-out sample ROI derivative trajectory (median ROI)
    t_s = np.arange(len(res["s5_dx"])) * 2.0
    axes[1, 1].plot(t_s, res["s5_dx"], color="#111827", lw=1.6, alpha=0.85, label="Measured dX/dt")
    axes[1, 1].plot(t_s, res["s5_sindy"], color="#2563eb", lw=1.6, ls="--", label="SINDy (p=3)")
    axes[1, 1].plot(t_s, res["s5_node"], color="#059669", lw=1.9, label="NeuralODE (S1+S2)")
    axes[1, 1].set_xlabel("Time [s] (sub-0005)")
    axes[1, 1].set_ylabel(r"Derivative $dX/dt$ [z/s]")
    axes[1, 1].set_title(f"d. Median ROI Derivative Fit ({res['sample_label']}, r={res['sample_r']:.2f})", fontsize=10.2)
    axes[1, 1].legend(fontsize=8.0, loc="upper right")
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    return fig
