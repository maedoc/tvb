# -*- coding: utf-8 -*-
"""Helpers to reproduce Delabays et al. (2025), Hypergraph reconstruction from dynamics.

Paper:
    Delabays, R., De Pasquale, G., Dörfler, F., & Zhang, Y. (2025).
    Hypergraph reconstruction from dynamics. Nature Communications 16:2691.
    DOI: 10.1038/s41467-025-57664-2. (arXiv:2402.00078v3, CC-BY 4.0)
    Repo: https://github.com/TaylorBasedHypergraphInference/THIS

Regularization & expansion notes:
    - Compared to ``this.jl`` defaults (``rho = 1.0``, tol ``1e-6``), we use
      ``rho = 1e-4`` (Fig. 2 noiseless) / ``1e-3`` (noisy brain motif) and tol
      ``1e-8`` to suit low-amplitude synthetic perturbations.
    - Sampling ``x0 ~ U[-0.8, 0.8]`` with ``delta = 0.2`` avoids the degenerate
      ``x0 = 0`` point where the degree-2 triadic cross-term
      ``-a3 * sin(x0_j + x0_k - 2*x0_i) * dx_j * dx_k`` vanishes identically.
"""

from __future__ import annotations

import hashlib
import itertools
import pathlib
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from tvb.simulator import integrators, models, monitors, mosaic
from tvb.simulator.backend import has_cpp
from tvb.simulator.fit import estimate_time_derivatives

from .data_utils import compose_paired_figure


def _demos_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def get_fig2_hypergraph() -> dict[str, Any]:
    """Return the 7-node hypergraph from Delabays et al. (2025) Fig. 2 (0-indexed)."""
    n_nodes = 7
    # Paper 1-indexed nodes 1..7 mapped to 0..6: 12 pairwise edges + 2 triadic 2-simplices.
    edges_1 = [
        (1, 7), (1, 3), (1, 5), (3, 7), (3, 2), (3, 4),
        (3, 5), (3, 6), (2, 5), (4, 5), (4, 6), (5, 6),
    ]
    tris_1 = [(3, 5, 6), (4, 5, 6)]
    edges = [(i - 1, j - 1) for i, j in edges_1]
    tris = [(i - 1, j - 1, k - 1) for i, j, k in tris_1]

    a2 = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i, j in edges:
        a2[i, j] = 1.0
        a2[j, i] = 1.0

    a3 = np.zeros((n_nodes, n_nodes, n_nodes), dtype=np.float64)
    for i, j, k in tris:
        for perm in itertools.permutations((i, j, k)):
            a3[perm] = 0.5
    omega = np.array([-0.55, -0.35, -0.15, 0.05, 0.25, 0.45, 0.65], dtype=np.float64)
    return {"n_nodes": n_nodes, "edges": edges, "tris": tris, "a2": a2, "a3": a3, "omega": omega}


def get_brain_motif_hypergraph() -> dict[str, Any]:
    """Build a 7-region HCP brain-motif hypergraph with directed hub triads into Area 1."""
    data_path = _demos_dir() / "data" / "hcp_84_connectome.npz"
    raw = np.load(data_path)
    w = np.asarray(raw["weights_avg"][:7, :7], dtype=np.float64)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    w = w / max(float(w.max()), 1e-12)
    a2 = np.where(w > 0.35, 0.8 * w, 0.0)
    edges = [(i, j) for i in range(7) for j in range(i + 1, 7) if a2[i, j] > 0]
    # All 6 triadic 2-simplices project strictly into hub node 0 (Area 1).
    tris_directed = [(0, 3, 6), (0, 3, 4), (0, 3, 5), (0, 4, 6), (0, 5, 6), (0, 2, 3)]
    a3 = np.zeros((7, 7, 7), dtype=np.float64)
    for i, j, k in tris_directed:
        a3[i, j, k] = 0.9
        a3[i, k, j] = 0.9
    omega = np.array([0.8, 1.0, 1.15, 0.9, 1.25, 0.75, 1.05], dtype=np.float64)
    return {
        "n_nodes": 7,
        "edges": edges,
        "tris": tris_directed,
        "a2": a2,
        "a3": a3,
        "omega": omega,
        "labels": [f"Area {i+1}" for i in range(7)],
    }


def _build_expr_dfuns(hg: dict[str, Any], k2: float = 1.0, k3: float = 1.0) -> dict[str, str]:
    """Generate canonical ExprModel ODE strings for Eq. (3) higher-order Kuramoto."""
    n = hg["n_nodes"]
    a2, a3, omega = hg["a2"], hg["a3"], hg["omega"]
    dfuns: dict[str, str] = {}
    for i in range(n):
        terms = [f"{omega[i]:.6f}"]
        for j in range(n):
            if abs(a2[i, j]) > 1e-12:
                terms.append(f"({k2 * a2[i, j]:.6f})*sin(th{j}-th{i})")
        for j in range(n):
            for k in range(j + 1, n):
                w3 = a3[i, j, k] + a3[i, k, j]
                if abs(w3) > 1e-12:
                    terms.append(f"({k3 * w3:.6f})*sin(th{j}+th{k}-2.0*th{i})")
        dfuns[f"th{i}"] = " + ".join(terms)
    return dfuns


def make_higher_order_kuramoto_model(
    hg: dict[str, Any], k2: float = 1.0, k3: float = 1.0
) -> models.Model:
    """Create a 7-variable TVB ``ExprModel.from_equations`` model for Eq. (3)."""
    dfuns = _build_expr_dfuns(hg, k2=k2, k3=k3)
    names = tuple(f"th{i}" for i in range(hg["n_nodes"]))
    expr_sig = hashlib.sha1(str(sorted(dfuns.items())).encode("utf-8")).hexdigest()[:8]
    cls = models.ExprModel.from_equations(
        name=f"HigherOrderKuramotoExpr_{expr_sig}",
        state_vars=names,
        params={},
        equations=dfuns,
        cvar=(0,),
        coupling_terms=("c_th",),
        ranges={nm: (-float(np.pi), float(np.pi)) for nm in names},
        voi=names,
        doc="7-node higher-order Kuramoto hypergraph (Delabays et al. 2025, Eq. 3).",
    )
    model = cls()
    model.configure()
    return model


def _run_mosaic_exprvm(
    model: models.Model, ic: np.ndarray, dt: float, sim_len: float, backend: str
) -> tuple[np.ndarray, np.ndarray]:
    mon = monitors.Raw(variables_of_interest=np.arange(model._nvar))
    sn = mosaic.Subnetwork(
        name=f"hg_{backend}",
        model=model,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=1,
        monitors=[mon],
    )
    net = mosaic.NetworkSet(subnets=[sn]).configure()
    sim = mosaic.Simulator(nets=net, simulation_length=sim_len, backend=backend)
    ic_arr = np.asarray(ic, dtype=np.float64).reshape(model._nvar, 1, 1)
    sim.run(initial_conditions=[ic_arr])
    ts = np.asarray(sn.monitors[0].samples, dtype=np.float64)[:, :, 0, 0]
    times = np.asarray(sn.monitors[0].times, dtype=np.float64)
    return times, ts


def simulate_hypergraph_exprvm(
    hg: dict[str, Any],
    ic: np.ndarray,
    dt: float = 0.02,
    sim_len: float = 20.0,
    k2: float = 1.0,
    k3: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate the ExprModel on C++ and report C++ vs Python parity error."""
    model_c = make_higher_order_kuramoto_model(hg, k2=k2, k3=k3)
    model_p = make_higher_order_kuramoto_model(hg, k2=k2, k3=k3)
    if has_cpp():
        times, ts = _run_mosaic_exprvm(model_c, ic, dt=dt, sim_len=sim_len, backend="cpp")
        _, ts_p = _run_mosaic_exprvm(model_p, ic, dt=dt, sim_len=min(sim_len, 2.0), backend="python")
        n_chk = min(ts.shape[0], ts_p.shape[0])
        parity_err = float(np.max(np.abs(ts[:n_chk] - ts_p[:n_chk])))
        return times, ts, parity_err
    times, ts_p = _run_mosaic_exprvm(model_p, ic, dt=dt, sim_len=sim_len, backend="python")
    return times, ts_p, 0.0


def kuramoto_rhs(
    x: np.ndarray, hg: dict[str, Any], k2: float = 1.0, k3: float = 1.0
) -> np.ndarray:
    """Evaluate exact analytical RHS of Eq. (3) for batch states x of shape (T, N)."""
    n = hg["n_nodes"]
    a2, a3, omega = hg["a2"], hg["a3"], hg["omega"]
    y = np.broadcast_to(omega[None, :], x.shape).copy()
    for i in range(n):
        for j in range(n):
            if abs(a2[i, j]) > 1e-12:
                y[:, i] += k2 * a2[i, j] * np.sin(x[:, j] - x[:, i])
        for j in range(n):
            for k in range(j + 1, n):
                w3 = a3[i, j, k] + a3[i, k, j]
                if abs(w3) > 1e-12:
                    y[:, i] += k3 * w3 * np.sin(x[:, j] + x[:, k] - 2.0 * x[:, i])
    return y


def build_taylor_library(
    x: np.ndarray, max_deg: int = 2
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Build Taylor monomial library Theta (T, M) and index tuples up to max_deg."""
    n_t, n_n = x.shape
    cols = [np.ones(n_t, dtype=np.float64)]
    monos: list[tuple[int, ...]] = [()]
    if max_deg >= 1:
        for j in range(n_n):
            cols.append(x[:, j])
            monos.append((j,))
    if max_deg >= 2:
        for j in range(n_n):
            for k in range(j, n_n):
                cols.append(x[:, j] * x[:, k])
                monos.append((j, k))
    return np.column_stack(cols), monos


def build_arni_mismatch_library(
    x: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Optional ablation: uncentered trigonometric ARNI library centered at 0."""
    n_t, n_n = x.shape
    cols = [np.ones(n_t, dtype=np.float64)]
    monos: list[tuple[int, ...]] = [()]
    for j in range(n_n):
        cols.append(np.sin(x[:, j]))
        monos.append((j,))
    for j in range(n_n):
        for k in range(j, n_n):
            cols.append(np.sin(x[:, j]) * np.sin(x[:, k]))
            monos.append((j, k))
    return np.column_stack(cols), monos


def my_sindy(
    theta: np.ndarray, y: np.ndarray, lam: float = 0.05, rho: float = 1e-3, niter: int = 10
) -> np.ndarray:
    """Port of THIS `mySINDy` (Delabays et al. 2025 `this.jl`) using Ridge + STLSQ."""
    n_m = theta.shape[1]
    n_out = y.shape[1]
    gram = theta.T @ theta + rho * np.eye(n_m)
    xi = np.linalg.solve(gram, theta.T @ y).T
    nz_prev = -1
    for _ in range(niter):
        small = np.abs(xi) < lam
        xi[small] = 0.0
        nz = int(np.sum(np.abs(xi) > 1e-8))
        if nz == nz_prev:
            break
        nz_prev = nz
        for i in range(n_out):
            big = ~small[i]
            if not np.any(big):
                continue
            th_b = theta[:, big]
            g_b = th_b.T @ th_b + rho * np.eye(int(np.sum(big)))
            xi[i, big] = np.linalg.solve(g_b, th_b.T @ y[:, i])
    return xi


def arni_regression(theta: np.ndarray, y: np.ndarray, max_terms: int = 18) -> np.ndarray:
    """Orthogonal projection baseline mirroring ARNI greedy basis selection."""
    n_m = theta.shape[1]
    n_out = y.shape[1]
    xi = np.zeros((n_out, n_m), dtype=np.float64)
    col_norms = np.linalg.norm(theta, axis=0) + 1e-12
    for i in range(n_out):
        resid = y[:, i].copy()
        active: list[int] = []
        for _ in range(min(max_terms, n_m)):
            scores = np.abs(theta.T @ resid) / col_norms
            scores[active] = -1.0
            best = int(np.argmax(scores))
            if scores[best] <= 1e-10:
                break
            active.append(best)
            coef, *_ = np.linalg.lstsq(theta[:, active], y[:, i], rcond=None)
            resid = y[:, i] - theta[:, active] @ coef
        if active:
            coef, *_ = np.linalg.lstsq(theta[:, active], y[:, i], rcond=None)
            xi[i, active] = coef
    return xi


def _score_hyperedges(
    xi: np.ndarray, monos: list[tuple[int, ...]], n_nodes: int
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int], float]]:
    """Aggregate coefficients into undirected pairwise & triadic scores (max over vertices)."""
    mono_map = {m: idx for idx, m in enumerate(monos)}
    s2: dict[tuple[int, int], float] = {}
    for j in range(n_nodes):
        for k in range(j + 1, n_nodes):
            s2[(j, k)] = float(max(abs(xi[j, mono_map[(k,)]]), abs(xi[k, mono_map[(j,)]])))
    s3: dict[tuple[int, int, int], float] = {}
    for i, j, k in itertools.combinations(range(n_nodes), 3):
        s3[(i, j, k)] = float(
            max(
                abs(xi[i, mono_map[(j, k)]]),
                abs(xi[j, mono_map[(i, k)]]),
                abs(xi[k, mono_map[(i, j)]]),
            )
        )
    return s2, s3


def _roc_and_auc(
    y_true: np.ndarray, y_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute tie-aware ROC curve (FPR, TPR) and trapezoidal AUC without sklearn."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(y_true) == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_score_sorted = y_score[order]
    yt = y_true[order]
    # Keep the last index of each distinct score so tied samples share one ROC segment.
    distinct_idx = np.where(np.diff(y_score_sorted) != 0.0)[0]
    threshold_idx = np.concatenate([distinct_idx, [len(yt) - 1]])
    tps = np.cumsum(yt)[threshold_idx]
    fps = np.cumsum(1.0 - yt)[threshold_idx]
    n_pos = max(float(yt.sum()), 1.0)
    n_neg = max(float(len(yt) - yt.sum()), 1.0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def _eval_scores(
    hg: dict[str, Any], xi: np.ndarray, monos: list[tuple[int, ...]]
) -> dict[str, Any]:
    s2, s3 = _score_hyperedges(xi, monos, hg["n_nodes"])
    e_set = {tuple(sorted(e)) for e in hg["edges"]}
    t_set = {tuple(sorted(t)) for t in hg["tris"]}
    keys2, keys3 = sorted(s2.keys()), sorted(s3.keys())
    y2 = np.array([1.0 if k in e_set else 0.0 for k in keys2])
    y3 = np.array([1.0 if k in t_set else 0.0 for k in keys3])
    sc2 = np.array([s2[k] for k in keys2])
    sc3 = np.array([s3[k] for k in keys3])
    return {
        "roc_all": _roc_and_auc(np.concatenate([y2, y3]), np.concatenate([sc2, sc3])),
        "roc_2": _roc_and_auc(y2, sc2),
        "roc_3": _roc_and_auc(y3, sc3),
        "scores_2": sc2,
        "scores_3": sc3,
    }


def _avg_roc_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Interpolate ROC curves across trials onto a shared FPR grid."""
    fpr_grid = np.linspace(0.0, 1.0, 101)
    out: dict[str, Any] = {}
    for key in ("roc_all", "roc_2", "roc_3"):
        tprs = [np.interp(fpr_grid, tr[key][0], tr[key][1]) for tr in trials]
        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        aucs = [tr[key][2] for tr in trials]
        out[key] = (fpr_grid, mean_tpr, float(np.mean(aucs)))
    return out


def run_fig2_roc_benchmark(
    hg: dict[str, Any] | None = None,
    sample_sizes: tuple[int, ...] = (10, 15, 25, 40, 60, 100, 150),
    n_trials: int = 10,
    delta: float = 0.2,
    stlsq_lam: float = 0.05,
    seed: int = 2025,
) -> dict[str, Any]:
    """Reproduce Fig. 2: THIS vs matched centered-Taylor ARNI (+ mismatched ablation)."""
    rng = np.random.default_rng(seed)
    if hg is None:
        hg = get_fig2_hypergraph()
    ic0 = rng.uniform(-delta / 2.0, delta / 2.0, size=hg["n_nodes"])
    _, _, parity_err = simulate_hypergraph_exprvm(hg, ic0, dt=0.02, sim_len=2.0)

    this_res: dict[int, dict[str, Any]] = {}
    arni_res: dict[int, dict[str, Any]] = {}
    arni_mis_res: dict[int, dict[str, Any]] = {}
    for n_s in sample_sizes:
        t_trials, a_trials, am_trials = [], [], []
        for _ in range(n_trials):
            x0 = rng.uniform(-0.8, 0.8, size=(1, hg["n_nodes"]))
            dx = rng.uniform(-delta / 2.0, delta / 2.0, size=(n_s, hg["n_nodes"]))
            x = x0 + dx
            y = kuramoto_rhs(x, hg, k2=1.0, k3=1.0)
            th_t, mo_t = build_taylor_library(dx, max_deg=2)
            xi_t = my_sindy(th_t, y, lam=stlsq_lam, rho=1e-4, niter=8)
            # Fair matched-basis ARNI on the exact same centered Taylor library
            xi_a = arni_regression(th_t, y, max_terms=18)
            # Optional mismatched uncentered trig-basis ablation
            th_m, mo_m = build_arni_mismatch_library(x)
            xi_m = arni_regression(th_m, y, max_terms=18)
            t_trials.append(_eval_scores(hg, xi_t, mo_t))
            a_trials.append(_eval_scores(hg, xi_a, mo_t))
            am_trials.append(_eval_scores(hg, xi_m, mo_m))
        this_res[n_s] = _avg_roc_trials(t_trials)
        arni_res[n_s] = _avg_roc_trials(a_trials)
        arni_mis_res[n_s] = _avg_roc_trials(am_trials)
    return {
        "hg": hg,
        "sample_sizes": sample_sizes,
        "n_trials": n_trials,
        "this": this_res,
        "arni": arni_res,
        "arni_mismatch": arni_mis_res,
        "parity_err": parity_err,
        "delta": delta,
        "stlsq_lam": stlsq_lam,
    }


def _compute_order_ratios(
    xi: np.ndarray, monos: list[tuple[int, ...]], theta: np.ndarray, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Eq. (4) interaction-order contribution ratios rho_2(t), rho_3(t)."""
    c2 = np.zeros(theta.shape[0], dtype=np.float64)
    c3 = np.zeros(theta.shape[0], dtype=np.float64)
    for col_idx, m in enumerate(monos):
        if len(m) == 1:
            mask = np.ones(n_nodes, dtype=bool)
            mask[m[0]] = False
            c2 += np.abs(theta[:, col_idx]) * float(np.sum(np.abs(xi[mask, col_idx])))
        elif len(m) == 2 and m[0] != m[1]:
            mask = np.ones(n_nodes, dtype=bool)
            mask[m[0]] = False
            mask[m[1]] = False
            c3 += np.abs(theta[:, col_idx]) * float(np.sum(np.abs(xi[mask, col_idx])))
    denom = c2 + c3 + 1e-12
    return c2 / denom, c3 / denom


def run_brain_motif_analysis(
    hg: dict[str, Any] | None = None,
    noise_std: float = 0.004,
    dt: float = 0.02,
    sim_len: float = 0.6,
    n_runs: int = 18,
    cutoff_freq: float = 4.0,
) -> dict[str, Any]:
    """Run THIS with spectral vs FD derivatives in a co-rotating equilibrium regime."""
    rng = np.random.default_rng(7)
    if hg is None:
        hg = get_brain_motif_hypergraph()
    # Co-rotating phase-locked equilibrium x0 so small perturbations stay |delta| <= 0.25 rad
    x0 = np.array([0.0, 0.35, -0.25, 0.45, -0.40, 0.20, -0.30], dtype=np.float64)
    hg_co = dict(hg)
    hg_co["omega"] = np.zeros(hg["n_nodes"], dtype=np.float64)
    hg_co["omega"] = -kuramoto_rhs(x0[None, :], hg_co)[0]

    sl = slice(4, -4)
    x_list, d_true_list, d_spec_list, d_fd_list = [], [], [], []
    example_t, example_ts, parity_err = None, None, 0.0
    for r in range(n_runs):
        delta0 = rng.uniform(-0.22, 0.22, size=hg_co["n_nodes"])
        times, ts, p_err = simulate_hypergraph_exprvm(hg_co, x0 + delta0, dt=dt, sim_len=sim_len)
        if r == 0:
            example_t, example_ts, parity_err = times, ts, p_err
        ts_noisy = ts + rng.normal(0.0, noise_std, size=ts.shape)
        d_true = kuramoto_rhs(ts, hg_co)
        d_spec = estimate_time_derivatives(
            ts_noisy, dt, method="spectral", detrend=True, cutoff_freq=cutoff_freq
        )
        d_fd = estimate_time_derivatives(ts_noisy, dt, method="fd")
        x_list.append(ts_noisy[sl] - x0[None, :])
        d_true_list.append(d_true[sl])
        d_spec_list.append(d_spec[sl])
        d_fd_list.append(d_fd[sl])

    x_c = np.vstack(x_list)
    dx_true = np.vstack(d_true_list)
    dx_spec = np.vstack(d_spec_list)
    dx_fd = np.vstack(d_fd_list)
    theta, monos = build_taylor_library(x_c, max_deg=2)
    thresholds = np.linspace(0.02, 0.40, 10)
    idx_lam = int(np.argmin(np.abs(thresholds - 0.10)))
    sweep_ratios = _sweep_order_ratios(theta, dx_spec, dx_fd, monos, hg_co["n_nodes"], thresholds, idx_lam)
    # Continuous ROC ranking uses unthresholded Ridge (lam=0.0, niter=1)
    roc_spec = _eval_scores(hg_co, my_sindy(theta, dx_spec, lam=0.0, rho=1e-3, niter=1), monos)
    roc_fd = _eval_scores(hg_co, my_sindy(theta, dx_fd, lam=0.0, rho=1e-3, niter=1), monos)
    return {
        "hg": hg_co,
        "times": example_t,
        "ts": example_ts,
        "max_delta": float(np.max(np.abs(x_c))),
        "err_spec": float(np.sqrt(np.mean((dx_spec - dx_true) ** 2))),
        "err_fd": float(np.sqrt(np.mean((dx_fd - dx_true) ** 2))),
        "parity_err": parity_err,
        "thresholds": thresholds,
        "idx_lam_010": idx_lam,
        "roc_spec": roc_spec,
        "roc_fd": roc_fd,
        **sweep_ratios,
    }


def _sweep_order_ratios(
    theta: np.ndarray,
    dx_spec: np.ndarray,
    dx_fd: np.ndarray,
    monos: list[tuple[int, ...]],
    n_nodes: int,
    thresholds: np.ndarray,
    idx_lam: int,
) -> dict[str, np.ndarray]:
    rho2_s, rho3_s, rho2_f, rho3_f = [], [], [], []
    rho3_samples = None
    for i, lam in enumerate(thresholds):
        xi_s = my_sindy(theta, dx_spec, lam=float(lam), rho=1e-3, niter=8)
        xi_f = my_sindy(theta, dx_fd, lam=float(lam), rho=1e-3, niter=8)
        r2_s, r3_s = _compute_order_ratios(xi_s, monos, theta, n_nodes)
        r2_f, r3_f = _compute_order_ratios(xi_f, monos, theta, n_nodes)
        rho2_s.append(float(np.median(r2_s)))
        rho3_s.append(float(np.median(r3_s)))
        rho2_f.append(float(np.median(r2_f)))
        rho3_f.append(float(np.median(r3_f)))
        if i == idx_lam:
            rho3_samples = r3_s
    return {
        "rho2_med": np.array(rho2_s),
        "rho3_med": np.array(rho3_s),
        "rho2_fd_med": np.array(rho2_f),
        "rho3_fd_med": np.array(rho3_f),
        "rho3_samples": rho3_samples,
    }


def _draw_hypergraph_inset(ax: plt.Axes, hg: dict[str, Any]) -> None:
    """Draw the 7-node Fig. 2 hypergraph inside an inset axes."""
    pos = {
        0: (0.0, 0.95),
        1: (0.0, -0.85),
        2: (-0.35, 0.15),
        3: (0.45, 0.55),
        4: (0.45, -0.55),
        5: (1.0, 0.0),
        6: (-0.95, 0.65),
    }
    colors = ["#7aa6da", "#7ec4b6"]
    for t_idx, tri in enumerate(hg["tris"]):
        pts = np.array([pos[i] for i in tri])
        ax.fill(pts[:, 0], pts[:, 1], color=colors[t_idx % len(colors)], alpha=0.65, edgecolor="none")
    for i, j in hg["edges"]:
        ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color="#333333", lw=1.0, zorder=2)
    for i, (x, y) in pos.items():
        ax.scatter([x], [y], s=220, color="white", edgecolor="k", lw=1.0, zorder=3)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=7.5, zorder=4)
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.15, 1.2)
    ax.set_axis_off()


def plot_fig2_roc(res: dict[str, Any], *, compact_vertical: bool = False) -> plt.Figure:
    """Plot THIS vs matched centered-Taylor ARNI ROC curves (and AUC vs N_s)."""
    sizes = res["sample_sizes"]
    cmap = plt.get_cmap("plasma")
    if compact_vertical:
        fig, axes = plt.subplots(2, 1, figsize=(5.2, 7.6))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.4))
    for k, n_s in enumerate(sizes):
        col = cmap(0.1 + 0.85 * k / max(len(sizes) - 1, 1))
        fpr, tpr, auc = res["this"][n_s]["roc_all"]
        axes[0].plot(fpr, tpr, color=col, lw=1.9, label=f"N={n_s} ({auc:.3f})")
        fpr_a, tpr_a, auc_a = res["arni"][n_s]["roc_all"]
        axes[1].plot(fpr_a, tpr_a, color=col, lw=1.9, label=f"N={n_s} ({auc_a:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"THIS (Taylor + STLSQ, {res['n_trials']} trials)")
    axes[0].legend(fontsize=6.8, loc="lower right")
    inset = axes[0].inset_axes([0.50, 0.36, 0.45, 0.45])
    _draw_hypergraph_inset(inset, res["hg"])
    axes[1].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[1].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ARNI (Matched Centered Taylor Basis)")
    axes[1].legend(fontsize=6.8, loc="lower right")

    if not compact_vertical:
        axes[2].plot(sizes, [res["this"][n]["roc_2"][2] for n in sizes], "o-", color="#1f77b4", lw=2, label="THIS: pairwise (1-simplex)")
        axes[2].plot(sizes, [res["this"][n]["roc_3"][2] for n in sizes], "s-", color="#d62728", lw=2, label="THIS: triadic (2-simplex)")
        axes[2].plot(sizes, [res["arni"][n]["roc_all"][2] for n in sizes], "^-", color="#2ca02c", lw=1.8, label="ARNI: matched Taylor")
        axes[2].plot(sizes, [res["arni_mismatch"][n]["roc_all"][2] for n in sizes], "v--", color="#777777", lw=1.4, label="ARNI: mismatched trig ablation")
        axes[2].set(xlabel="Sample size $N_s$", ylabel="ROC AUC", ylim=(0.25, 1.03), title="Order-resolved AUC vs. $N_s$")
        axes[2].grid(alpha=0.3)
        axes[2].legend(fontsize=7.2, loc="lower right")
        fig.suptitle("Delabays et al. (2025) Fig. 2 — Higher-Order Kuramoto Hypergraph Recovery", fontsize=11.5)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
    else:
        fig.tight_layout()
    return fig


def plot_brain_motif(bm: dict[str, Any]) -> plt.Figure:
    """Plot brain-motif ExprModel trajectories, Eq. (4) ratios & spectral vs FD ROC."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))
    for i in range(bm["hg"]["n_nodes"]):
        axes[0].plot(bm["times"], bm["ts"][:, i], lw=1.2, label=f"A{i+1}")
    axes[0].set(
        xlabel="Time [s]",
        ylabel=r"Phase $\theta_i$ [rad]",
        title=f"TVB ExprModel Perturbation (max|δ|={bm['max_delta']:.2f} rad)",
    )
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=6.8, ncol=4, loc="best")

    axes[1].plot(bm["thresholds"], bm["rho2_med"], "o-", color="#1f77b4", lw=2, label=r"$\rho_2$ (spectral)")
    axes[1].plot(bm["thresholds"], bm["rho3_med"], "s-", color="#ff7f0e", lw=2, label=r"$\rho_3$ (spectral)")
    axes[1].plot(bm["thresholds"], bm["rho2_fd_med"], "v--", color="#4e79a7", lw=1.4, label=r"$\rho_2$ (fd)")
    axes[1].plot(bm["thresholds"], bm["rho3_fd_med"], "^--", color="#2ca02c", lw=1.4, label=r"$\rho_3$ (fd)")
    axes[1].set(xlabel=r"SINDy threshold $\lambda$", ylabel=r"Contribution ratio $\rho_\ell$", ylim=(0, 1.05),
                title="Eq. (4) Order Contribution (Fig. 5 analog)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.0, ncol=2)

    fs, ts_, auc_s = bm["roc_spec"]["roc_3"]
    ff, tf_, auc_f = bm["roc_fd"]["roc_3"]
    axes[2].plot(fs, ts_, lw=2.2, color="#d62728", label=f"spectral (RMSE={bm['err_spec']:.2e}, AUC={auc_s:.3f})")
    axes[2].plot(ff, tf_, lw=2.0, ls="--", color="#1f77b4", label=f"fd (RMSE={bm['err_fd']:.2e}, AUC={auc_f:.3f})")
    axes[2].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[2].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="2-Simplex Recovery (Ridge, λ=0)")
    axes[2].legend(fontsize=7.2, loc="lower right")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_paired_reference(res: dict[str, Any]) -> plt.Figure:
    """Pair original Delabays et al. (2025) Fig. 2 with compact 2x1 TVB reproduction."""
    ref_path = _demos_dir() / "figures" / "Delabays_2025_ref_fig.jpg"
    repro = plot_fig2_roc(res, compact_vertical=True)
    try:
        fig = compose_paired_figure(
            ref_path,
            repro,
            ref_title="Original Fig. 2 (Delabays et al., 2025, arXiv:2402.00078v3, CC-BY)",
            repro_title="TVB ExprModel + THIS vs. Matched ARNI (10-trial avg)",
            layout="horizontal",
            figsize=(12.2, 6.8),
        )
    finally:
        plt.close(repro)
    return fig
