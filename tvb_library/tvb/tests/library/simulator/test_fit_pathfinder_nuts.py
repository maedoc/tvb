# -*- coding: utf-8 -*-
"""Verification of Stan-derived Pathfinder, Adaptive Multinomial NUTS,
stick-breaking Simplex lowering, CppFitPosterior vs Python fallback parity,
and high-dimensional curved banana FitProblem benchmarks.
"""

from __future__ import annotations

import typing

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.inference.priors import Gamma
from tvb.simulator import integrators, monitors
from tvb.simulator.fit import (
    CustomTarget,
    FitParameter,
    FitProblem,
    GaussianPrior,
    InferencePrior,
    Log,
    NutsResult,
    StanNutsSampler,
    PathfinderResult,
    StanPathfinderSampler,
    ShootingProblem,
    SigmoidBox,
    Simplex,
    Softplus,
    TrajectoryTarget,
    simulate,
)
from tvb.simulator.fit.samplers import _PosteriorHandle, _PyLayoutPosteriorBridge
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    coupling as mosaic_coupling,
)


def _central_fd_grad(fn, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    g = np.zeros_like(x, dtype=np.float64)
    xf = x.ravel()
    gf = g.ravel()
    for i in range(xf.size):
        xp = xf.copy()
        xm = xf.copy()
        xp[i] += eps
        xm[i] -= eps
        gf[i] = (float(fn(xp.reshape(x.shape))) - float(fn(xm.reshape(x.shape)))) / (2.0 * eps)
    return g


def _build_rww_network(
    *,
    dt: float = 0.5,
    n_nodes: int = 4,
    weights: np.ndarray | None = None,
    coupling_a: float = 0.35,
    I_o: float = 0.33,
    cv: float = 2.0,
):
    m = ModelsEnum("ReducedWongWang").get_class()()
    m.I_o = np.array([float(I_o)])
    m.configure()
    if weights is None:
        rng = np.random.default_rng(7)
        w = rng.uniform(0.05, 0.35, size=(n_nodes, n_nodes))
        np.fill_diagonal(w, 0.0)
        weights = 0.5 * (w + w.T)
    lengths = np.where(weights > 0.0, 4.0, 0.0)
    w_csr = sp.csr_matrix(weights)
    l_csr = sp.csr_matrix(
        (lengths[w_csr.nonzero()], w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=float(cv),
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_a)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


def _build_mpr_network(
    *,
    dt: float = 0.05,
    n_nodes: int = 10,
    weights: np.ndarray | None = None,
    coupling_a: float = 0.4,
    eta: float | np.ndarray = -3.0,
):
    m = ModelsEnum("MontbrioPazoRoxin").get_class()()
    m.eta = np.asarray(eta, dtype=np.float64).ravel()
    m.tau = np.array([1.0])
    m.Delta = np.array([1.0])
    m.J = np.array([15.0])
    m.configure()
    if weights is None:
        w = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for i in range(n_nodes):
            w[i, (i + 1) % n_nodes] = 0.25
            w[(i + 1) % n_nodes, i] = 0.25
        weights = w
    lengths = np.where(weights > 0.0, 1.0, 0.0)
    w_csr = sp.csr_matrix(weights)
    l_csr = sp.csr_matrix(
        (lengths[w_csr.nonzero()], w_csr.indices, w_csr.indptr), shape=w_csr.shape
    )
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=20.0,
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([float(coupling_a)])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[1],
    )
    sn = Subnetwork(
        name="mpr",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


def _build_linear_identity_network(n_nodes: int = 10, dt: float = 0.5):
    m = ModelsEnum("Linear").get_class()()
    m.gamma = np.array([-0.1])
    m.configure()
    w_csr = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    l_csr = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float64)
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=1.0,
        dt=float(dt),
        cfun=mosaic_coupling.Linear(a=np.array([0.0])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="lin",
        model=m,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        projections=[proj],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


# ---------------------------------------------------------------------------
# 1. Gradient, Stick-Breaking Simplex, and C++ vs Python Fallback Parity
# ---------------------------------------------------------------------------


def test_cpp_posterior_gradient_and_simplex_stick_breaking_parity():
    nets_true = _build_rww_network(dt=0.5, n_nodes=5, coupling_a=0.45)
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=6.0
    ).configure()
    (_, obs), = simulate(sim_true)

    nets_fit = _build_rww_network(dt=0.5, n_nodes=5, coupling_a=0.25)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=6.0
    ).configure()

    gamma_prior = Gamma(shape=2.0, rate=0.5, names=["ctx_intra.cv"])

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs, monitor_idx=0, loss="mse", weight=50.0)],
        params=[
            FitParameter(
                "ctx.I_o",
                per_node=True,
                initial=np.array([0.35, 0.25, 0.15, 0.15, 0.10]),
                bijector=Simplex(),
            ),
            FitParameter(
                "ctx_intra.a",
                bijector=SigmoidBox(0.05, 1.5),
                initial=0.28,
            ),
            FitParameter("ctx_intra.cv", bijector=Log(), initial=2.2),
            FitParameter("ctx.J_N", bijector=Softplus(lo=0.05), initial=0.26),
        ],
        priors=[
            GaussianPrior("ctx_intra.a", mean=0.4, std=0.5),
            GaussianPrior("ctx.I_o", mean=0.2, std=0.3),
            InferencePrior("ctx_intra.cv", gamma_prior),
        ],
    )

    h_cpp = _PosteriorHandle(prob, None, loss_scale=2.5)
    assert h_cpp.cpp_posterior is not None
    # K=5 simplex -> 4 active coords, plus 3 scalars = 7 active dims vs 8 theta dims.
    assert h_cpp.theta_dim == 8
    assert h_cpp.active_dim == 7

    py_bridge = _PyLayoutPosteriorBridge(prob, prob.initial_z(), loss_scale=2.5)
    assert py_bridge.active_dim == 7

    u_test = np.array([0.35, -0.4, 0.2, -0.15, -0.3, 0.5, -0.6], dtype=np.float64)
    th_cpp = h_cpp.cpp_posterior.u_to_theta(u_test)
    th_py = py_bridge.u_to_theta(u_test)
    np.testing.assert_allclose(th_cpp, th_py, rtol=1e-12, atol=1e-12)
    assert np.all(th_cpp[:5] > 0.0)
    assert np.sum(th_cpp[:5]) == pytest.approx(1.0, abs=1e-12)

    ok_lp, lp_cpp = h_cpp.cpp_posterior.eval_log_prob(u_test)
    ok_lpg, lp_cpp_g, g_cpp = h_cpp.cpp_posterior.eval_log_prob_and_grad(u_test)
    assert ok_lp and ok_lpg
    assert lp_cpp == pytest.approx(lp_cpp_g, abs=1e-12)

    lp_py, g_py = py_bridge.log_prob_and_grad(u_test)
    assert lp_cpp == pytest.approx(lp_py, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(g_cpp, g_py, rtol=1e-7, atol=1e-7)

    # Central finite difference verification including log|det J| and stick-breaking.
    def _lp_fd(u_v):
        ok_i, lp_i = h_cpp.cpp_posterior.eval_log_prob(u_v)
        assert ok_i
        return lp_i

    g_fd = _central_fd_grad(_lp_fd, u_test, eps=1e-5)
    np.testing.assert_allclose(g_cpp, g_fd, rtol=1e-4, atol=2e-4)

    # Freeze checks: scalar freeze decreases active_dim by 1; partial simplex freeze raises.
    prob.freeze(["ctx_intra.cv"])
    h_frz = _PosteriorHandle(prob, None, loss_scale=1.0)
    assert h_frz.cpp_posterior is not None
    assert h_frz.active_dim == 6
    u_frz = np.zeros(6, dtype=np.float64)
    th_frz = h_frz.cpp_posterior.u_to_theta(u_frz)
    assert th_frz[6] == pytest.approx(2.2, rel=1e-12)

    prob.unfreeze()
    prob._frozen_indices.add(1)  # Partially freeze index inside Simplex.
    with pytest.raises(ValueError, match="partially frozen"):
        _PosteriorHandle(prob, None, loss_scale=1.0)


# ---------------------------------------------------------------------------
# 2. Stick-Breaking Simplex Posterior Recovery
# ---------------------------------------------------------------------------


def test_fit_simplex_stick_breaking_bayesian_recovery():
    nets_fit = _build_rww_network(dt=0.5, n_nodes=4, coupling_a=0.3)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    w_true = np.array([0.48, 0.27, 0.15, 0.10], dtype=np.float64)

    prob = FitProblem(
        sim_fit,
        targets=[
            TrajectoryTarget(np.zeros((6, 1, 4, 1), dtype=np.float64), monitor_idx=0, loss="mse", weight=0.5)
        ],
        params=[
            FitParameter(
                "ctx.I_o",
                per_node=True,
                initial=np.array([0.25, 0.25, 0.25, 0.25]),
                bijector=Simplex(),
            ),
        ],
        priors=[GaussianPrior("ctx.I_o", mean=w_true, std=0.06)],
    )

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, seed=11
    ).sample(prob)
    assert pf.extra["backend"] == "cpp"
    assert pf.u.shape[1] == 3
    assert pf.theta.shape[1] == 4
    np.testing.assert_allclose(np.sum(pf.theta, axis=1), 1.0, atol=1e-12)

    nuts = StanNutsSampler(
        num_chains=4,
        num_warmup=350,
        num_samples=350,
        metric="dense",
        init="pathfinder",
        seed=12,
    ).sample(prob, pathfinder_result=pf)

    assert nuts.extra["backend"] == "cpp"
    assert nuts.u.shape == (4, 350, 3)
    assert nuts.theta.shape == (4, 350, 4)
    assert np.all(nuts.theta > 0.0)
    np.testing.assert_allclose(np.sum(nuts.theta, axis=-1), 1.0, atol=1e-12)
    assert int(np.sum(nuts.n_divergent)) == 0
    assert float(np.max(nuts.rhat)) < 1.05
    assert float(np.min(nuts.ebfmi)) > 0.3

    w_hat = nuts.params["ctx.I_o"]
    np.testing.assert_allclose(w_hat, w_true, atol=0.06)


# ---------------------------------------------------------------------------
# 3. High-Dim Curved Banana FitProblem #1: 10D TVB Montbrio Network Ridge
# ---------------------------------------------------------------------------


def test_fit_high_dim_tvb_network_banana_ridge():
    # 10D posterior over (ctx_intra.a, mpr.eta[0..8]) in a coupled MontbrioPazoRoxin
    # network where downstream firing rate & voltage depend nonlinearly on coupling
    # strength and regional excitability along a curved ridge (pure C++ fast path).
    n_nodes = 9
    eta_true = np.linspace(-3.2, -2.4, n_nodes)
    a_true = 0.55

    nets_true = _build_mpr_network(
        dt=0.05, n_nodes=n_nodes, coupling_a=a_true, eta=eta_true
    )
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()
    (_, obs_true), = simulate(sim_true)

    nets_fit = _build_mpr_network(
        dt=0.05, n_nodes=n_nodes, coupling_a=0.2, eta=-4.0
    )
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=1.0
    ).configure()

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs_true, monitor_idx=0, loss="mse", weight=80.0)],
        params=[
            FitParameter("mpr_intra.a", bijector=SigmoidBox(0.05, 1.5), initial=0.25),
            FitParameter("mpr.eta", per_node=True, initial=np.full(n_nodes, -3.5)),
        ],
        priors=[
            GaussianPrior("mpr_intra.a", mean=0.5, std=0.6),
            GaussianPrior("mpr.eta", mean=-2.8, std=1.5),
        ],
    )
    assert prob.dim == 10

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, seed=101
    ).sample(prob)
    assert pf.extra["backend"] == "cpp"
    assert pf.num_paths_succeeded >= 1
    assert np.isfinite(pf.elbo)
    assert pf.u.shape == (400, 10)

    nuts = StanNutsSampler(
        num_chains=4,
        num_warmup=400,
        num_samples=400,
        metric="dense",
        adapt_delta=0.85,
        init="pathfinder",
        seed=102,
    ).sample(prob, pathfinder_result=pf)

    summary = nuts.summary()
    assert nuts.extra["backend"] == "cpp"
    assert nuts.u.shape == (4, 400, 10)
    assert summary["total_divergent"] == 0
    assert summary["max_rhat"] < 1.05
    assert summary["min_ess_bulk"] > 80.0
    assert summary["min_ebfmi"] > 0.3

    ev_init = prob.evaluate(prob.initial_z(), compute_grad=False)
    ev_hat = prob.evaluate(nuts.z.reshape(-1, 10).mean(axis=0), compute_grad=False)
    assert ev_hat.data_loss < 0.1 * ev_init.data_loss
    assert ev_hat.data_loss / 80.0 < 0.005

    flat_lp = nuts.log_prob.reshape(-1)
    best_idx = int(np.argmax(flat_lp))
    ev_best = prob.evaluate(nuts.z.reshape(-1, 10)[best_idx], compute_grad=False)
    assert ev_best.data_loss < 0.25 * ev_init.data_loss
    assert ev_best.data_loss / 80.0 < 0.01


# ---------------------------------------------------------------------------
# 4. High-Dim Curved Banana FitProblem #2: 10D Exact Twisted Haario Banana
# ---------------------------------------------------------------------------


def test_fit_10d_analytical_banana_fit_problem():
    # 10-node Linear simulator starting at x0 (fitted in 10D unconstrained space),
    # observed via a CustomTarget forming 5 independent shifted anisotropic 2D banana pairs:
    #   z_0k = (u_{2k} - mu_x)/sx ~ N(0, 1),
    #   z_1k = (u_{2k+1} - mu_y)/sy | z_0k ~ N(b * (z_0k^2 - 1), sig_y^2)
    # Exact analytical moments:
    #   E[u_{2k}] = mu_x, Var(u_{2k}) = sx^2 = 2.25
    #   E[u_{2k+1}] = mu_y, Var(u_{2k+1}) = (2 * b^2 + sig_y^2) * sy^2 = 0.0134
    n_nodes = 10
    mu_vec = np.array([2.5, -1.5] * (n_nodes // 2), dtype=np.float64)
    scales = np.array([1.5, 0.2] * (n_nodes // 2), dtype=np.float64)
    sig_y = 0.3
    b_curve = 0.35

    nets = _build_linear_identity_network(n_nodes=n_nodes, dt=0.5)
    sim = MosaicSimulator(
        nets=nets, monitors=[monitors.Raw()], simulation_length=0.5
    ).configure()

    def _banana_target_loss_and_grad(data):
        # For Linear HeunDeterministic with dt=0.5, gamma=-0.1: 1 step scales x0 by (1 + h*g + 0.5*(h*g)^2).
        h_g = 0.5 * (-0.1)
        step_gain = 1.0 + h_g + 0.5 * h_g * h_g
        u = data[-1, 0, :, 0].astype(np.float64) / step_gain
        z = (u - mu_vec) / scales
        cot = np.zeros_like(data, dtype=np.float64)
        loss = 0.0
        inv_sy_sq = 1.0 / (sig_y * sig_y)
        for k in range(0, n_nodes, 2):
            xk = z[k]
            yk = z[k + 1]
            diff = yk - b_curve * (xk * xk - 1.0)
            loss += 0.5 * (xk * xk + diff * diff * inv_sy_sq)
            d_xk = (xk - 2.0 * b_curve * xk * diff * inv_sy_sq) / scales[k]
            d_yk = (diff * inv_sy_sq) / scales[k + 1]
            cot[-1, 0, k, 0] = d_xk / step_gain
            cot[-1, 0, k + 1, 0] = d_yk / step_gain
        return float(loss), cot

    prob = FitProblem(
        sim,
        targets=[CustomTarget(fn=_banana_target_loss_and_grad, monitor_idx=0, weight=1.0)],
        params=[FitParameter("x0.lin", initial=np.zeros((1, n_nodes, 1)))],
        initial_states=[np.zeros((1, n_nodes, 1), dtype=np.float32)],
    )
    assert prob.dim == 10

    pf = StanPathfinderSampler(
        num_paths=4, num_draws=400, num_psis_draws=400, init_radius=2.0, seed=301
    ).sample(prob)
    assert pf.num_paths_succeeded >= 1
    assert pf.u.shape == (400, 10)

    nuts_warm = StanNutsSampler(
        num_chains=4,
        num_warmup=300,
        num_samples=300,
        metric="dense",
        adapt_delta=0.9,
        init="pathfinder",
        seed=302,
    ).sample(prob, pathfinder_result=pf)

    # Compare warm-started Pathfinder->NUTS vs cold random UnitE under equal budget.
    nuts_cold = StanNutsSampler(
        num_chains=4,
        num_warmup=300,
        num_samples=300,
        metric="unit",
        adapt_delta=0.9,
        init="random",
        init_radius=2.0,
        seed=302,
    ).sample(prob)

    sw = nuts_warm.summary()
    assert sw["total_divergent"] == 0
    assert sw["max_rhat"] < 1.05
    assert sw["min_ess_bulk"] > 100.0
    assert sw["min_ebfmi"] > 0.3

    samples = nuts_warm.u.reshape(-1, 10)
    means = np.mean(samples, axis=0)
    stds_hat = np.std(samples, axis=0, ddof=1)
    expected_stds = np.sqrt(
        np.array(
            [
                scales[0] ** 2 if d % 2 == 0 else (2.0 * b_curve * b_curve + sig_y * sig_y) * (scales[1] ** 2)
                for d in range(10)
            ]
        )
    )
    np.testing.assert_allclose(means, mu_vec, atol=0.35)
    np.testing.assert_allclose(stds_hat, expected_stds, rtol=0.35)

    # Check exact conditional banana curve residuals (z1 - b*(z0^2 - 1))/sig_y ~ N(0, 1).
    z_samples = (samples - mu_vec) / scales
    for k in range(0, 10, 2):
        cond_res = (z_samples[:, k + 1] - b_curve * (z_samples[:, k] ** 2 - 1.0)) / sig_y
        assert abs(float(np.mean(cond_res))) < 0.15
        assert np.var(cond_res, ddof=1) == pytest.approx(1.0, rel=0.20)

    # Pathfinder dense metric warm-start yields higher ESS per leapfrog step than cold UnitE.
    warm_ess_per_lf = sw["min_ess_bulk"] / max(1.0, float(np.sum(nuts_warm.n_leapfrog)))
    cold_lf = max(1.0, float(np.sum(nuts_cold.n_leapfrog)))
    cold_ess_per_lf = float(np.min(nuts_cold.ess_bulk)) / cold_lf
    assert warm_ess_per_lf > cold_ess_per_lf


# ---------------------------------------------------------------------------
# 5. Review Regressions: Type Hints, PSIS Unresampled, Simplex Tail, Shooting, Errors
# ---------------------------------------------------------------------------


def test_result_typing_hints_and_zero_draw_summary():
    pf_hints = typing.get_type_hints(PathfinderResult)
    nuts_hints = typing.get_type_hints(NutsResult)
    assert "psis_resampled" in pf_hints
    assert "pathfinder_result" in nuts_hints
    assert "warmup_u" in nuts_hints

    cb = (2, lambda u: (-0.5 * float(np.dot(u, u)), -np.asarray(u, dtype=np.float64)))
    res = StanNutsSampler(
        num_chains=2, num_warmup=5, num_samples=0, init="z0", metric="unit", seed=41
    ).sample(cb)
    s = res.summary()
    assert s["num_chains"] == 2
    assert s["num_samples"] == 0
    assert np.all(np.isnan(s["param_means"]["u"]))
    assert np.all(np.isnan(s["param_stds"]["u"]))


def test_psis_unresampled_weighted_summary_and_warmstart():
    mu = np.array([1.2, -0.8], dtype=np.float64)
    sd = np.array([0.4, 0.25], dtype=np.float64)
    cb = (
        2,
        lambda u: (
            -0.5 * float(np.sum(((u - mu) / sd) ** 2)),
            -(u - mu) / (sd * sd),
        ),
    )

    pf = StanPathfinderSampler(
        num_paths=3, num_draws=200, psis_resample=False, seed=42
    ).sample(cb)
    assert not pf.psis_resampled
    assert pf.u.shape == (600, 2)
    assert pf.psis_weights.shape == (600,)

    s = pf.summary()
    w = np.asarray(pf.psis_weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w /= np.sum(w)
    m_ref = np.sum(w[:, None] * pf.u, axis=0)
    n_eff = 1.0 / float(np.sum(w * w))
    std_ref = np.sqrt((n_eff / (n_eff - 1.0)) * np.sum(w[:, None] * (pf.u - m_ref) ** 2, axis=0))
    np.testing.assert_allclose(s["param_means"]["u"], m_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(s["param_stds"]["u"], std_ref, rtol=1e-12, atol=1e-12)

    nuts = StanNutsSampler(
        num_chains=2, num_warmup=150, num_samples=150, init=pf, seed=43
    ).sample(cb)
    sn = nuts.summary()
    assert sn["total_divergent"] == 0
    assert sn["max_rhat"] < 1.05
    np.testing.assert_allclose(sn["param_means"]["u"], mu, atol=0.15)


def test_simplex_extreme_tail_cpp_vs_python_parity():
    nets_true = _build_rww_network(dt=0.5, n_nodes=3, coupling_a=0.4)
    sim_true = MosaicSimulator(
        nets=nets_true, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    (_, obs), = simulate(sim_true)

    nets_fit = _build_rww_network(dt=0.5, n_nodes=3, coupling_a=0.3)
    sim_fit = MosaicSimulator(
        nets=nets_fit, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()

    prob = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(obs, monitor_idx=0, loss="mse", weight=5.0)],
        params=[
            FitParameter("ctx.I_o", per_node=True, bijector=Simplex(), initial=np.full(3, 1.0 / 3.0)),
        ],
        priors=[GaussianPrior("ctx.I_o", mean=0.3, std=1.0)],
    )
    h = _PosteriorHandle(prob, None, loss_scale=1.0)
    assert h.cpp_posterior is not None
    bridge = _PyLayoutPosteriorBridge(prob, prob.initial_z(), loss_scale=1.0)

    # First simplex entry drops below 1e-200 while staying inside softmax -500 clip.
    u_tail = np.array([-465.0, 0.0], dtype=np.float64)
    ok_c, lp_c, g_c = h.cpp_posterior.eval_log_prob_and_grad(u_tail)
    lp_p, g_p = bridge.log_prob_and_grad(u_tail)
    assert ok_c and np.isfinite(lp_c) and np.isfinite(lp_p)
    assert lp_c == pytest.approx(lp_p, rel=1e-6, abs=1e-6)
    np.testing.assert_allclose(g_c, g_p, rtol=1e-4, atol=1e-4)


def test_shooting_problem_pathfinder_and_nuts():
    nets = _build_linear_identity_network(n_nodes=2, dt=0.5)
    sim = MosaicSimulator(
        nets=nets, monitors=[monitors.Raw()], simulation_length=3.0
    ).configure()
    (_, obs), = simulate(sim, initial_states=[np.array([[[0.5], [0.2]]], dtype=np.float32)])

    shoot_frozen = ShootingProblem(
        sim,
        obs,
        params=[FitParameter("lin.gamma", initial=-0.25)],
        priors=[GaussianPrior("lin.gamma", mean=-0.1, std=0.5)],
        n_windows=2,
        steps_per_window=3,
        continuity_weight=2.0,
        freeze_x0=True,
    )
    pf_frz = StanPathfinderSampler(
        num_paths=2, num_draws=40, num_psis_draws=40, max_lbfgs_iters=25, seed=7
    ).sample(shoot_frozen)
    z0_frz = shoot_frozen.initial_z()
    assert pf_frz.extra["backend"] == "python"
    assert pf_frz.u.shape == (40, 3)
    assert pf_frz.z.shape == (40, shoot_frozen.dim)
    np.testing.assert_allclose(pf_frz.z[:, 1:3], np.broadcast_to(z0_frz[1:3], (40, 2)))

    nuts_frz = StanNutsSampler(
        num_chains=2, num_warmup=20, num_samples=20, init="z0", metric="diag", seed=8
    ).sample(shoot_frozen)
    assert nuts_frz.u.shape == (2, 20, 3)
    assert nuts_frz.z.shape == (2, 20, shoot_frozen.dim)
    assert np.all(np.isfinite(nuts_frz.z))
    np.testing.assert_allclose(nuts_frz.z[:, :, 1:3], np.broadcast_to(z0_frz[1:3], (2, 20, 2)))

    shoot_free = ShootingProblem(
        sim,
        obs,
        params=[FitParameter("lin.gamma", initial=-0.25)],
        priors=[GaussianPrior("lin.gamma", mean=-0.1, std=0.5)],
        n_windows=2,
        steps_per_window=3,
        continuity_weight=2.0,
        freeze_x0=False,
    )
    pf_free = StanPathfinderSampler(
        num_paths=2, num_draws=30, num_psis_draws=30, max_lbfgs_iters=15, seed=9
    ).sample(shoot_free)
    assert pf_free.u.shape == (30, shoot_free.dim)
    nuts_free = StanNutsSampler(
        num_chains=2, num_warmup=10, num_samples=10, init=pf_free, metric="diag", seed=10
    ).sample(shoot_free)
    assert nuts_free.u.shape == (2, 10, shoot_free.dim)
    assert "lin.gamma" in nuts_free.params


def test_init_modes_metrics_callback_errors_and_invalid_seed():
    cb = (2, lambda u: (-0.5 * float(np.dot(u, u)), -np.asarray(u, dtype=np.float64)))
    for init_arg in ("map", "z0", "random", np.array([0.2, -0.1]), np.array([[0.1, 0.2], [-0.1, -0.2]])):
        for metric in ("unit", "diag", "dense"):
            res = StanNutsSampler(
                num_chains=2, num_warmup=15, num_samples=15, init=init_arg, metric=metric, seed=11
            ).sample(cb)
            assert res.u.shape == (2, 15, 2)
            assert np.all(np.isfinite(res.u))

    def _raising_lpg(u):
        raise ValueError("callback boom")

    cb_err = (2, _raising_lpg)
    with pytest.raises(ValueError, match="callback boom"):
        StanPathfinderSampler(num_paths=2, num_draws=10, seed=1).sample(cb_err)
    with pytest.raises(ValueError, match="callback boom"):
        StanNutsSampler(num_chains=2, num_warmup=5, num_samples=5, init="z0", seed=1).sample(cb_err)

    with pytest.raises(ValueError):
        StanPathfinderSampler(seed=-1)
    with pytest.raises(ValueError):
        StanNutsSampler(seed=-5)
    with pytest.raises(ValueError):
        StanPathfinderSampler(seed=0).sample(cb, seed=-2)
    with pytest.raises(ValueError):
        StanNutsSampler(seed=0).sample(cb, seed=-3)
