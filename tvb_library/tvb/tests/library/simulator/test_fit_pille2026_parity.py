# -*- coding: utf-8 -*-
"""Unit tests for Pille et al. (2026) parity features in ``tvb.simulator.fit``."""

from __future__ import annotations

import numpy as np

from tvb.simulator import integrators, models, monitors
from tvb.simulator.fit import (
    AdaBeliefOptimizer,
    FeatureTarget,
    FitParameter,
    FitProblem,
    RMSPropOptimizer,
    TrajectoryTarget,
    adiabatic_scan,
    analyze_identifiability,
    maximum_lyapunov_exponent,
    sample_parameter_space,
    simulate,
)
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra


def _make_small_rww(io_val: float = 0.35, ca_val: float = 0.6):
    w = np.array([[0.0, 0.4, 0.2], [0.35, 0.0, 0.3], [0.2, 0.25, 0.0]], dtype=np.float64)
    sn = Subnetwork(
        name="ctx",
        model=models.ReducedWongWang(I_o=np.array([io_val]), tau_s=np.array([15.0])),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=3,
    )
    sn.projections = [
        intra(sn, "S", "S", weights=w, lengths=2.0, cv=2.0, coupling=Linear(a=np.array([ca_val])))
    ]
    return NetworkSet(subnets=[sn]).configure()


def test_rmse_gradient_matches_finite_difference():
    x0 = np.full((1, 3, 1), 0.2, dtype=np.float32)
    _, y_tgt = simulate(_make_small_rww(0.38, 0.8), monitors=[monitors.Raw()], n_steps=40, initial_states=[x0])[0]
    net = _make_small_rww(0.32, 0.5)
    for tgt in [
        TrajectoryTarget(y_tgt, loss="rmse", weight=1.5),
        FeatureTarget("mean", y_tgt.mean(axis=0).ravel(), loss="rmse", weight=2.0),
    ]:
        prob = FitProblem(
            net,
            targets=[tgt],
            params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6)), FitParameter("coupling_a", bounds=(0.1, 2.0))],
            monitors=[monitors.Raw()],
            n_steps=40,
            initial_states=[x0],
        )
        z0 = prob.initial_z()
        ev = prob.evaluate(z0, compute_grad=True)
        eps = 1e-4
        fd = np.zeros_like(z0)
        for j in range(z0.size):
            zp, zm = z0.copy(), z0.copy()
            zp[j] += eps
            zm[j] -= eps
            fd[j] = (
                prob.evaluate(zp, compute_grad=False).loss - prob.evaluate(zm, compute_grad=False).loss
            ) / (2.0 * eps)
        assert np.allclose(ev.grad_z, fd, rtol=1e-2, atol=1e-4), f"{tgt}: {ev.grad_z} vs {fd}"


def test_adabelief_and_rmsprop_reduce_loss():
    x0 = np.full((1, 3, 1), 0.2, dtype=np.float32)
    _, y_tgt = simulate(_make_small_rww(0.38, 0.8), monitors=[monitors.Raw()], n_steps=40, initial_states=[x0])[0]
    prob = FitProblem(
        _make_small_rww(0.31, 0.45),
        targets=[TrajectoryTarget(y_tgt, loss="rmse")],
        params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6)), FitParameter("coupling_a", bounds=(0.1, 2.0))],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    loss0 = prob.evaluate(prob.initial_z(), compute_grad=False).loss
    res_ab = AdaBeliefOptimizer(lr=0.15, max_grad_norm=5.0, lr_multipliers={"ctx.I_o": 1.0, "coupling_a": 0.5}).run(
        prob, n_steps=20
    )
    res_rm = RMSPropOptimizer(lr=0.1, centered=True, max_grad_norm=5.0).run(prob, n_steps=20)
    assert res_ab.success and res_ab.loss < loss0 * 0.5
    assert res_rm.success and res_rm.loss < loss0 * 0.5


def test_sample_parameter_space_modes():
    bounds = {"G": (0.01, 1.0), "w": (0.1, 0.9)}
    g = sample_parameter_space(bounds, 5, mode="grid", log_scale=("G",))
    assert g["G"].shape == (5,) and np.isclose(g["G"][0], 0.01) and np.isclose(g["G"][-1], 1.0)
    for mode in ("random", "sobol", "lhs"):
        s = sample_parameter_space(bounds, 16, mode=mode, seed=7, log_scale=("G",))
        assert s["G"].shape == (16,) and s["w"].shape == (16,)
        assert np.all((s["G"] >= 0.01) & (s["G"] <= 1.0))
        assert np.all((s["w"] >= 0.1) & (s["w"] <= 0.9))


def test_lyapunov_and_adiabatic_scan_suphopf():
    def _build(a_val: float):
        sn = Subnetwork(
            name="h",
            model=models.SupHopf(a=np.array([a_val]), omega=np.array([0.05])),
            scheme=integrators.HeunDeterministic(dt=1.0),
            nnodes=1,
        )
        return NetworkSet(subnets=[sn]).configure()

    ic_hopf = [np.array([[[0.25]], [[0.0]]], dtype=np.float32)]
    ly_sub = maximum_lyapunov_exponent(
        lambda: _build(-0.15), segment_ms=20.0, n_rescales=4, warmup_ms=20.0, d0=1e-3, initial_states=ic_hopf
    )
    ly_sup = maximum_lyapunov_exponent(
        lambda: _build(0.15), segment_ms=40.0, n_rescales=4, warmup_ms=300.0, d0=1e-3, initial_states=ic_hopf
    )
    assert ly_sub.lambda_max_per_ms < -0.05
    assert abs(ly_sup.lambda_max_per_ms) < 0.05

    scan = adiabatic_scan(
        _build, np.array([-0.15, 0.0, 0.15]), step_ms=250.0, skip_ms=150.0, bothways=True, initial_states=ic_hopf
    )
    assert scan.param_values.shape == (6,) and scan.n_up == 3
    amp = scan.temporal_max - scan.temporal_min
    assert amp[2] > amp[0] * 5.0


def test_analyze_identifiability_detects_sloppy_direction():
    x0 = np.full((1, 3, 1), 0.2, dtype=np.float32)
    _, y_tgt = simulate(_make_small_rww(0.38, 0.8), monitors=[monitors.Raw()], n_steps=40, initial_states=[x0])[0]
    prob = FitProblem(
        _make_small_rww(0.38, 0.8),
        targets=[TrajectoryTarget(y_tgt, loss="mse")],
        params=[FitParameter("ctx.I_o", bounds=(0.1, 0.6)), FitParameter("coupling_a", bounds=(0.1, 2.0))],
        monitors=[monitors.Raw()],
        n_steps=40,
        initial_states=[x0],
    )
    res = analyze_identifiability(prob, prob.initial_z(), eps=1e-3)
    assert res.n_params == 2
    assert res.matrix.shape == (2, 2)
    assert np.allclose(res.matrix, res.matrix.T)
    assert res.condition_number() >= 1.0
    assert "IdentifiabilityResult" in res.summary()
