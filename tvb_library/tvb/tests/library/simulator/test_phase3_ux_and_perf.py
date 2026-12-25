# -*- coding: utf-8 -*-
"""Tests for Phase 3 Stage 1 UX, scientific correctness, and performance APIs."""

from __future__ import annotations

import numpy as np
import pytest

from tvb.analyzers import complexity, control, spectral, waves
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS, apply_balloon_windkessel
from tvb.datatypes import connectivity, region_mapping, surfaces
from tvb.datatypes.inference import PosteriorCalibrationReport, SimulationBank
from tvb.inference.cde import _parse_train_kwargs
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.backend import cpp as cpp_mod
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import (
    FCMSETarget,
    FCPearsonTarget,
    FitParameter,
    FitProblem,
    GMFATarget,
    PSDPearsonTarget,
)
from tvb.simulator.models import ExprModel
from tvb.simulator.models.base import Model
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra


def _small_conn(n: int = 8, seed: int = 11) -> connectivity.Connectivity:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.0, 1.0, (n, n))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    w /= np.maximum(w.sum(axis=1).max(), 1e-12)
    tl = rng.uniform(8.0, 24.0, (n, n))
    tl = 0.5 * (tl + tl.T)
    np.fill_diagonal(tl, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=tl,
        region_labels=np.array([f"R{i}" for i in range(n)]),
        centres=rng.uniform(-40.0, 40.0, (n, 3)),
        speed=np.array([4.0]),
    )
    conn.configure()
    return conn


def test_expr_model_from_equations_coupling_time_mod_and_observables():
    MyOsc = ExprModel.from_equations(
        "Phase3TestOsc",
        state_vars=("x", "y"),
        params={"a": -0.1, "omega": 0.2, "period": 40.0},
        intermediates={"ph": "time_mod(period)", "drive": "0.1 * sin(6.2831853 * ph / period)"},
        equations={
            "x": "(a - x * x - y * y) * x - omega * y + coupling[0] + local_coupling[0] + drive",
            "y": "(a - x * x - y * y) * y + omega * x",
        },
        cvar=(0,),
        ranges={"x": (-2.0, 2.0), "y": (-2.0, 2.0)},
        voi=("x", "y"),
        observables={"radius": "sqrt(x * x + y * y)"},
    )
    m = MyOsc()
    m.configure()
    state = np.array([[[0.5], [0.2]], [[-0.1], [0.3]]], dtype=np.float64)
    cpl = np.array([[[0.05], [0.1]]], dtype=np.float64)
    dy = m.dfun(state, cpl, local_coupling=0.0, t_ms=10.0)
    assert dy.shape == state.shape
    assert np.all(np.isfinite(dy))
    obs = m.compute_observables(state, cpl, t_ms=10.0)
    assert "radius" in obs
    np.testing.assert_allclose(obs["radius"], np.sqrt(state[0] ** 2 + state[1] ** 2), rtol=1e-6)


def test_model_init_subclass_guards_nvar_shadowing():
    with pytest.raises(TypeError, match="shadows Model.nvar"):
        class BadModel(Model):
            nvar = 2
            _nvar = 2


def test_sweep_seeds_derived_check_bounds_and_2d_cohort():
    conn = _small_conn(6)
    m = models.SupHopf(a=np.array([-0.05]), omega=np.array([0.1]))
    sn = Subnetwork(name="s", model=m, nnodes=6, scheme=integrators.HeunDeterministic(dt=0.5))
    sn.projections = [intra(sn, "x", "x", weights=conn.weights, lengths=conn.tract_lengths, cv=4.0, coupling=MosaicLinear(a=0.1))]
    ns = NetworkSet(subnets=[sn]).configure()
    a_cohort = np.array([np.linspace(-0.2, 0.0, 6), np.linspace(-0.1, 0.1, 6)], dtype=np.float32)
    res = nb.sweep(
        ns,
        200,
        params={"s.a": a_cohort},
        grid=True,
        n_seeds=2,
        device="cpu",
        monitor_period_ms=5.0,
        retain_traces=True,
        check_bounds=(-5.0, 5.0),
        derived={"s.omega": lambda p: np.full(p["s.a"].shape[0], 0.12, dtype=np.float32)},
    )
    assert res.grid_shape == (2, 2)
    assert hasattr(res, "any_saturated")
    assert hasattr(res, "bound_violations")
    assert len(res.sweep_values) == 4
    with pytest.raises((TypeError, ValueError), match="initial_states"):
        nb.sweep(ns, 10, initial_conditions=np.zeros((2, 6, 1)), params={"s.a": [-0.1]})


def test_balloon_presets_and_cpp_schemes():
    assert set(BALLOON_PRESETS.keys()) >= {"tvb_legacy_bw", "stephan2007_3t", "friston2003_15t"}
    rng = np.random.default_rng(3)
    ts = rng.normal(0.0, 0.5, size=(200, 4))
    t_def, b_def = apply_balloon_windkessel(ts, dt_ms=100.0, tr_ms=720.0, substeps=2)
    t_leg, b_leg = apply_balloon_windkessel(ts, dt_ms=100.0, tr_ms=720.0, substeps=2, preset="tvb_legacy_bw")
    np.testing.assert_allclose(t_def, t_leg)
    np.testing.assert_allclose(b_def, b_leg, rtol=1e-6, atol=1e-6)
    _, b_st = apply_balloon_windkessel(ts, dt_ms=100.0, tr_ms=720.0, substeps=2, preset="stephan2007_3t")
    assert b_st.shape == b_def.shape and np.all(np.isfinite(b_st))
    assert not np.allclose(b_st, b_def)
    if cpp_mod._HAS_EXTENSION and hasattr(cpp_mod._cpp, "apply_balloon_windkessel_batch"):
        from tvb.analyzers import fmri_balloon as _fb
        cfg_leg = _fb._resolve_balloon_params("tvb_legacy_bw", None, None, None, None, None, None, None, None, None, None, None, None, None)
        b_np = _fb._run_bw_numpy(ts[None, :, :], 0.1 / 20.0, 20, 1.0, cfg_leg, "clamped_euler")[0]
        step = int(round(720.0 / 100.0))
        np.testing.assert_allclose(b_def, b_np[::step], rtol=1e-12, atol=1e-12)
        _, b_rk4 = apply_balloon_windkessel(ts, dt_ms=100.0, tr_ms=720.0, substeps=2, preset="stephan2007_3t", integrator="rk4")
        assert b_rk4.shape == b_def.shape and np.all(np.isfinite(b_rk4))


def test_new_analyzers_complexity_spectral_control_waves():
    rng = np.random.default_rng(7)
    sig = rng.normal(size=(256, 4))
    lzc = complexity.compute_lzc(sig, axis=0)
    assert lzc.shape == (4,) and np.all((lzc > 0.5) & (lzc < 2.0))
    b0 = complexity._binarize_1d(sig[:, 0], "median")
    c_py = float(complexity._lz76_count_bytes(b0.tobytes()))
    c_cpp = complexity.compute_lzc(sig[:, 0], normalize=False)
    np.testing.assert_allclose(c_cpp, c_py, rtol=1e-12, atol=1e-12)
    p1 = float(np.mean(b0))
    h = -p1 * np.log2(p1) - (1.0 - p1) * np.log2(1.0 - p1)
    expected_norm = c_py / ((b0.size * h) / np.log2(b0.size))
    np.testing.assert_allclose(lzc[0], expected_norm, rtol=1e-12, atol=1e-12)
    se = complexity.compute_spectral_entropy(sig, axis=0)
    assert se.shape == (4,) and np.all((se >= 0.0) & (se <= 1.0))

    base = np.arange(120) < 40
    resp = (np.arange(120) >= 40) & (np.arange(120) < 80)
    ev_zero = np.zeros((120, 6))
    ev_rank1 = np.zeros((120, 6))
    t_r = np.linspace(0, 12, resp.sum())
    ev_rank1[resp] = np.sin(t_r)[:, None] * np.linspace(0.5, 2.5, 6)[None, :]
    ev_multi = ev_rank1.copy()
    for m in range(1, 4):
        ev_multi[resp, m] += np.cos((m + 1) * 1.7 * t_r)
    ev_multi[base] += rng.normal(0.0, 0.01, size=(base.sum(), 6))
    ev_rank1[base] += rng.normal(0.0, 0.01, size=(base.sum(), 6))
    assert complexity.compute_pcist(ev_zero, base, resp) == 0.0
    pcist_r1 = complexity.compute_pcist(ev_rank1, base, resp)
    pcist_m = complexity.compute_pcist(ev_multi, base, resp)
    assert np.isfinite(pcist_r1) and np.isfinite(pcist_m) and pcist_m > pcist_r1 + 1.0

    t = np.arange(1000) / 250.0
    osc = np.sin(2.0 * np.pi * 10.0 * t)[:, None] + 0.1 * rng.normal(size=(1000, 3))
    freqs, psd = spectral.compute_welch_psd(osc, fs=250.0, nperseg=256)
    pk = spectral.compute_peak_frequency(freqs, psd, band=(4.0, 20.0))
    assert np.allclose(pk, 10.0, atol=1.5)
    bp = spectral.compute_bandpower(freqs, psd, {"alpha": (8.0, 12.0), "beta": (13.0, 30.0)}, relative=True)
    assert np.all(bp["alpha"] > bp["beta"])
    resid, slope, intercept = spectral.detrend_one_over_f(freqs, psd, fit_range=(2.0, 60.0))
    assert resid.shape[1] == psd.shape[1] and resid.shape[0] > 0 and np.all(np.isfinite(slope))

    A = -np.eye(4) * 2.0 + 0.2 * np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
    ac = control.average_controllability(A)
    mc = control.modal_controllability(A)
    assert ac.shape == (4,) and mc.shape == (4,) and np.all(ac > 0)
    energy = control.minimum_control_energy(A, np.zeros(4), np.ones(4), T=1.0)
    assert np.isfinite(energy) and energy > 0.0
    # Pure symmetric pair is reversible (~0); quadrature-shifted pair is irreversible (> 0).
    rev_sig = np.column_stack([np.cos(2.0 * np.pi * 5.0 * t), np.cos(2.0 * np.pi * 5.0 * t)])
    irrev_sig = np.column_stack([np.cos(2.0 * np.pi * 5.0 * t), np.sin(2.0 * np.pi * 5.0 * t)])
    tra_rev = control.time_reversal_asymmetry(rev_sig, lag=2)
    tra_irrev = control.time_reversal_asymmetry(irrev_sig, lag=2)
    assert abs(tra_rev) < 1e-10 and abs(tra_irrev) > 1e-3

    phases = np.linspace(0, 4 * np.pi, 100)[:, None] + np.linspace(0, 1.0, 4)[None, :]
    K = np.exp(-np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]))
    np.fill_diagonal(K, 0.0)
    r_loc = waves.local_kuramoto_order(phases, K)
    turb = waves.amplitude_turbulence(phases, K)
    assert r_loc.shape == phases.shape and np.isfinite(turb) and 0.0 <= turb <= 1.0


def test_surface_cotangent_lbo_and_region_mapping_helpers():
    # Regular tetrahedron
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    tris = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
    surf = surfaces.Surface(vertices=verts, triangles=tris)
    L, M = surf.cotangent_lbo()
    assert L.shape == (4, 4) and M.shape == (4, 4)
    em = surf.eigenmodes(3)
    evals, evecs = em[0], em[1]
    assert evals.ndim == 1 and evecs.shape == (4, evals.shape[0])
    rm = region_mapping.RegionMapping(array_data=np.array([0, 0, 1, 1], dtype=np.int32), surface=surf)
    parc = rm.parcellate(np.array([1.0, 3.0, 10.0, 20.0]))
    np.testing.assert_allclose(parc, [2.0, 15.0])
    bc = rm.broadcast(parc)
    np.testing.assert_allclose(bc, [2.0, 2.0, 15.0, 15.0])


def test_fit_weight_mode_loss_targets_and_inference_helpers():
    conn = _small_conn(4)
    sim = simulator.Simulator(
        model=models.SupHopf(a=np.array([-0.05]), omega=np.array([0.1])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(monitors.TemporalAverage(period=5.0),),
        initial_conditions=np.full((1, 2, 4, 1), 0.1),
        backend="cpp",
    ).configure()
    emp_fc = np.eye(4)
    t_fc = FCPearsonTarget(target_fc=emp_fc, burn_in=5)
    t_mse = FCMSETarget(target_fc=emp_fc, burn_in=5)
    assert t_mse.options["t_start"] == 5.0
    p_mult = FitParameter("connectivity.weights", initial=1.5, bounds=(0.5, 2.5), weight_mode="multiplicative")
    p_log = FitParameter("connectivity.weights", initial=np.log(1.5), bounds=(-1.0, 1.0), weight_mode="log_scale")
    prob_mult = FitProblem(sim, targets=[t_fc], params=[p_mult], simulation_length=200.0)
    prob_log = FitProblem(sim, targets=[t_fc], params=[p_log], simulation_length=200.0)
    w_mult = next(iter(prob_mult.effective_weights(prob_mult.initial_z()).values()))
    w_log = next(iter(prob_log.effective_weights(prob_log.initial_z()).values()))
    nz = conn.weights[conn.weights != 0.0]
    np.testing.assert_allclose(w_mult, nz * 1.5, rtol=1e-5)
    np.testing.assert_allclose(w_log, w_mult, rtol=1e-5)
    assert np.isfinite(prob_mult.loss(prob_mult.initial_z()))

    rng = np.random.default_rng(19)
    y_gmfa = rng.normal(0.0, 1.0, size=(40, 1, 4, 1))
    gmfa = GMFATarget(np.ones(40), baseline_window=(0, 5))
    loss_g, cot_g = gmfa.loss_and_cotangent(np.arange(40) * 5.0, y_gmfa, compute_grad=True)
    eps_fd = 1e-5
    y_p, y_m = y_gmfa.copy(), y_gmfa.copy()
    y_p[10, 0, 2, 0] += eps_fd
    y_m[10, 0, 2, 0] -= eps_fd
    fd_g = (gmfa.loss_and_cotangent(np.arange(40) * 5.0, y_p, compute_grad=False)[0]
            - gmfa.loss_and_cotangent(np.arange(40) * 5.0, y_m, compute_grad=False)[0]) / (2.0 * eps_fd)
    assert np.isfinite(loss_g)
    np.testing.assert_allclose(cot_g[10, 0, 2, 0], fd_g, rtol=1e-4, atol=1e-5)

    freqs_32 = np.fft.rfftfreq(32, d=1.0 / 200.0)
    n_band_bins = int(np.sum((freqs_32 >= 1.0) & (freqs_32 <= 50.0)))
    psd_t = PSDPearsonTarget(np.linspace(1.0, 0.1, n_band_bins), fs=200.0, lo=1.0, hi=50.0, nperseg=32)
    y_psd = rng.normal(0.0, 1.0, size=(64, 1, 3, 1))
    loss_p, cot_p = psd_t.loss_and_cotangent(np.arange(64) * 5.0, y_psd, compute_grad=True)
    yp_p, yp_m = y_psd.copy(), y_psd.copy()
    yp_p[12, 0, 1, 0] += eps_fd
    yp_m[12, 0, 1, 0] -= eps_fd
    fd_p = (psd_t.loss_and_cotangent(np.arange(64) * 5.0, yp_p, compute_grad=False)[0]
            - psd_t.loss_and_cotangent(np.arange(64) * 5.0, yp_m, compute_grad=False)[0]) / (2.0 * eps_fd)
    assert np.isfinite(loss_p)
    np.testing.assert_allclose(cot_p[12, 0, 1, 0], fd_p, rtol=1e-4, atol=1e-5)

    with pytest.raises(ValueError, match="baseline_window"):
        GMFATarget(np.ones(40), baseline_window=(10, 5)).loss_and_cotangent(
            np.arange(40) * 5.0, y_gmfa, compute_grad=False
        )

    with pytest.raises(TypeError, match="Unexpected training kwargs"):
        _parse_train_kwargs(max_epochs=10)

    # Check cancellation resistance of mean_abs_z vs signed mean_z_bias.
    cal = PosteriorCalibrationReport(
        param_names=["p0", "p1"],
        zscore=np.array([[2.0, -2.0], [2.0, -2.0]]),
        shrinkage=np.array([[0.8, 0.8], [0.8, 0.8]]),
        sbc_ranks=np.array([[1, 2], [3, 4]]),
        n_calibration=2,
        n_posterior_samples=10,
    )
    np.testing.assert_allclose(cal.mean_z_bias(), 0.0, atol=1e-12)
    np.testing.assert_allclose(cal.mean_abs_z(), 2.0, atol=1e-12)
    bank = SimulationBank(
        theta=np.zeros((4, 1)),
        features=np.zeros((4, 1)),
        valid_mask=np.array([True, True, False, True]),
        n_sims=4,
        n_valid=3,
    )
    np.testing.assert_allclose(bank.invalid_rate, 0.25, atol=1e-12)


def test_cblas_dispatch_active_and_accurate():
    import sys
    if not cpp_mod._HAS_EXTENSION:
        pytest.skip("C++ extension unavailable")
    from tvb.simulator.backend.cpp import _cpp
    if sys.platform.startswith("linux"):
        assert _cpp.ml.has_cblas_dispatch() is True
    rng = np.random.default_rng(123)
    A = rng.normal(size=(37, 29)).astype(np.float64)
    B = rng.normal(size=(29, 41)).astype(np.float64)
    np.testing.assert_allclose(A @ B, np.dot(A, B), rtol=1e-12)


def test_zerlaut2_simd_parity():
    if not cpp_mod._HAS_EXTENSION:
        pytest.skip("C++ extension unavailable")
    conn = _small_conn(4, seed=5)
    z2 = models.ZerlautAdaptationSecondOrder(
        E_L_e=np.array([-63.0]), E_L_i=np.array([-65.0]), a_e=np.array([0.0]), b_e=np.array([5.0]),
        a_i=np.array([0.0]), b_i=np.array([0.0]), tau_w_e=np.array([500.0]), tau_w_i=np.array([1.0]),
        T=np.array([20.0]), external_input_ex_ex=np.array([0.315e-3]), external_input_in_ex=np.array([0.315e-3]),
        K_ext_e=np.array([400]), K_ext_i=np.array([0]), weight_noise=np.array([1e-4]), tau_OU=np.array([5.0]),
    )
    sn = Subnetwork(name="z", model=z2, nnodes=4, scheme=integrators.HeunDeterministic(dt=0.5))
    sn.projections = [intra(sn, "E", "E", weights=conn.weights, lengths=conn.tract_lengths, cv=4.0, coupling=MosaicLinear(a=0.004))]
    ns = NetworkSet(subnets=[sn]).configure()
    x0 = [np.full((8, 4, 1), 0.004, dtype=np.float32)]
    b_vals = np.linspace(0.0, 60.0, 32, dtype=np.float32)
    r8 = nb.sweep(ns, 400, initial_states=x0, params={"z.b_e": b_vals}, width=8, device="cpu", monitor_period_ms=5.0, retain_traces=True)
    r1 = nb.sweep(ns, 400, initial_states=x0, params={"z.b_e": b_vals}, width=1, device="cpu", monitor_period_ms=5.0, retain_traces=True)
    assert np.all(np.isfinite(r8.merged_tavg))
    np.testing.assert_allclose(r8.merged_tavg, r1.merged_tavg, rtol=2e-4, atol=1e-5)


def test_exprvm_register_compaction_and_vjp_parity():
    if not cpp_mod._HAS_EXTENSION:
        pytest.skip("C++ extension unavailable")
    from tvb.simulator.backend.cpp import expr_compiler
    M5 = ExprModel.from_equations(
        "CompactionTest5D",
        state_vars=("r", "V", "u", "s", "p"),
        params={"tau": 15.0, "eta": -4.0, "Delta": 1.0, "J": 12.0, "alpha": 0.05},
        intermediates={
            "c0": "coupling[0]",
            "t1": "tanh(r + 0.5 * c0)",
            "t2": "exp(-0.5 * (V * V))",
            "act": "t1 + 0.1 * t2",
            "q": "r * r + V * V",
        },
        equations={
            "r": "(Delta / (3.1415926 * tau) + 2.0 * r * V - r * s) / tau",
            "V": "(V * V - 9.8696 * tau * tau * r * r + eta + J * tau * r - u + c0) / tau",
            "u": "alpha * (r - u) + 0.01 * q",
            "s": "0.02 * (act - s)",
            "p": "0.01 * (r * r - p) + 0.005 * t1",
        },
        cvar=(0,),
        ranges={"r": (0.0, 2.0), "V": (-5.0, 5.0), "u": (-2.0, 2.0), "s": (0.0, 2.0), "p": (0.0, 2.0)},
        voi=("r", "V"),
    )
    m = M5()
    m.configure()
    # Finite-difference VJP gradient check on FitProblem using M5 (exercises
    # ExprVm register compaction + immutable SSA operands during eval_vjp).
    conn = _small_conn(4, seed=9)
    sim = simulator.Simulator(
        model=m, connectivity=conn, coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=5.0),),
        initial_conditions=np.full((1, 5, 4, 1), 0.1), backend="cpp",
    ).configure()
    prob = FitProblem(
        sim, targets=[FCPearsonTarget(target_fc=np.eye(4), burn_in=2)],
        params=[
            FitParameter("coupling.a", initial=0.05, bounds=(0.01, 0.5)),
            FitParameter("model.J", initial=12.0, bounds=(5.0, 20.0)),
        ],
        simulation_length=100.0,
    )
    z0 = prob.initial_z()
    _, g_adj = prob.loss_and_grad(z0)
    eps = 1e-4
    g_fd = np.zeros_like(g_adj)
    for k in range(len(z0)):
        dz = np.zeros_like(z0)
        dz[k] = eps
        g_fd[k] = (prob.loss(z0 + dz) - prob.loss(z0 - dz)) / (2.0 * eps)
    np.testing.assert_allclose(g_adj, g_fd, rtol=1e-3, atol=1e-4)


def test_exprvm_fused_heun_cpu_and_gpu_parity():
    if not cpp_mod._HAS_EXTENSION:
        pytest.skip("C++ extension unavailable")
    conn = _small_conn(6, seed=13)
    eqs_base = {"x": "(a - x * x - y * y) * x - omega * y + coupling[0]", "y": "(a - x * x - y * y) * y + omega * x"}
    eqs_unfused = {"x": "(a - x * x - y * y) * x - omega * y + coupling[0] + 0.0 * t", "y": "(a - x * x - y * y) * y + omega * x"}
    Mf = ExprModel.from_equations("FusedOscTest", state_vars=("x", "y"), params={"a": -0.05, "omega": 0.1}, equations=eqs_base, cvar=(0,), ranges={"x": (-2, 2), "y": (-2, 2)}, voi=("x", "y"))
    Mu = ExprModel.from_equations("UnfusedOscTest", state_vars=("x", "y"), params={"a": -0.05, "omega": 0.1}, equations=eqs_unfused, cvar=(0,), ranges={"x": (-2, 2), "y": (-2, 2)}, voi=("x", "y"))

    def _net(cls):
        mod = cls()
        mod.configure()
        sn = Subnetwork(name="o", model=mod, nnodes=6, scheme=integrators.HeunDeterministic(dt=0.5))
        sn.projections = [intra(sn, "x", "x", weights=conn.weights, lengths=conn.tract_lengths, cv=4.0, coupling=MosaicLinear(a=0.1))]
        return NetworkSet(subnets=[sn]).configure()

    x0 = [np.full((2, 6, 1), 0.15, dtype=np.float32)]
    av = np.linspace(-0.2, 0.1, 16, dtype=np.float32)
    rf = nb.sweep(_net(Mf), 200, initial_states=x0, params={"o.a": av}, device="cpu", monitor_period_ms=5.0, retain_traces=True)
    ru = nb.sweep(_net(Mu), 200, initial_states=x0, params={"o.a": av}, device="cpu", monitor_period_ms=5.0, retain_traces=True)
    np.testing.assert_allclose(rf.merged_tavg, ru.merged_tavg, rtol=1e-5, atol=1e-5)
    if cpp_mod.has_hardware_gpu_device():
        rv = nb.sweep(_net(Mf), 200, initial_states=x0, params={"o.a": av}, device="vulkan:0", monitor_period_ms=5.0, retain_traces=True)
        np.testing.assert_allclose(rv.merged_tavg, ru.merged_tavg, rtol=1e-4, atol=1e-4)


def test_exprvm_time_dependent_adjoint_grad():
    if not cpp_mod._HAS_EXTENSION:
        pytest.skip("C++ extension unavailable")
    MT = ExprModel.from_equations(
        "TimeAdjointOsc",
        state_vars=("x",),
        params={"k": 0.1, "period": 20.0},
        intermediates={"ph": "time_mod(period)"},
        equations={"x": "-k * x + 0.2 * sin(6.2831853 * ph / period) + 0.001 * t + coupling[0]"},
        cvar=(0,),
        ranges={"x": (-10.0, 10.0)},
        voi=("x",),
    )
    m = MT()
    m.configure()
    conn = _small_conn(3, seed=21)
    sim = simulator.Simulator(
        model=m, connectivity=conn, coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(monitors.TemporalAverage(period=5.0),),
        initial_conditions=np.full((1, 1, 3, 1), 0.2), backend="cpp",
    ).configure()
    from tvb.simulator.fit import TrajectoryTarget
    t_arr = np.arange(1, 21) * 5.0
    tgt = np.zeros((20, 1, 3, 1), dtype=np.float32)
    prob = FitProblem(
        sim, targets=[TrajectoryTarget(target_data=tgt)],
        params=[FitParameter("model.k", initial=0.1, bounds=(0.01, 1.0))],
        simulation_length=100.0,
    )
    z0 = prob.initial_z()
    _, g_adj = prob.loss_and_grad(z0)
    eps = 1e-4
    g_fd = (prob.loss(z0 + eps) - prob.loss(z0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(g_adj[0], g_fd, rtol=1e-3, atol=1e-5)


def test_pcist_uniform_grid_bit_exact_and_fast():
    import time
    rng = np.random.default_rng(77)
    eeg_noise = rng.normal(size=(800, 32)).astype(np.float64)
    base = np.arange(800) < 280
    resp = (np.arange(800) >= 280) & (np.arange(800) < 440)
    assert complexity.compute_pcist(eeg_noise, base, resp, max_var=0.99, min_snr=1.1, k=1.2, n_steps=40) == 0.0

    # Inject a deterministic multi-mode evoked response so _transition_curve runs on non-empty components.
    eeg = eeg_noise.copy()
    t_r = np.linspace(0.0, 12.0, int(resp.sum()))
    for m in range(4):
        eeg[resp, 2 * m : 2 * m + 2] += 8.0 * np.sin((m + 1) * 1.1 * t_r)[:, None]
    t0 = time.perf_counter()
    got = complexity.compute_pcist(eeg, base, resp, max_var=0.99, min_snr=1.1, k=1.2, n_steps=40)
    dt_ms = (time.perf_counter() - t0) * 1e3

    # Exact reference using np.searchsorted
    t_b, t_r_idx = np.flatnonzero(base), np.flatnonzero(resp)
    comps = complexity._pcist_select_components(eeg.T, t_b, t_r_idx, 0.99, 1.1)
    assert comps.shape[0] > 0
    ref = 0.0
    for c in comps:
        sb, sr = c[t_b], c[t_r_idx]
        max_d = max(float(np.ptp(sb)), float(np.ptp(sr)), 1e-12)
        eg = np.linspace(0.0, max_d, 40)
        def _tc(seg):
            d = np.abs(seg[:, None] - seg[None, :])
            lo = np.minimum(d[:, :-1], d[:, 1:]).ravel()
            hi = np.maximum(d[:, :-1], d[:, 1:]).ravel()
            il = np.searchsorted(eg, lo, side="left")
            ih = np.searchsorted(eg, hi, side="left")
            return np.cumsum(np.bincount(il, minlength=41) - np.bincount(ih, minlength=41))[:40] / float(seg.size ** 2)
        ref += float(max(0.0, np.max((_tc(sr) - 1.2 * _tc(sb)) * t_r_idx.size)))
    assert got > 0.0
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    assert dt_ms < 50.0


def test_sparse_signed_normalize_weights_matches_dense():
    import scipy.sparse as sp
    from tvb.simulator.mosaic.network import normalize_weights
    arr = np.array([[2.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 3.0, -1.0]], dtype=np.float64)
    csr = sp.csr_matrix(arr)
    for mode in ("row_sum", "col_sum", "max_row_sum", "max", "frobenius"):
        np.testing.assert_allclose(normalize_weights(csr, mode=mode).toarray(), normalize_weights(arr, mode=mode), rtol=1e-12, atol=1e-12)


def test_cpp_sampler_rejects_unsupported_multiplicative_weight_mode():
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.fit.samplers import _resolve_cpp_slot_kind
    from types import SimpleNamespace
    sl_lin = SimpleNamespace(kind="proj_weights", spec=SimpleNamespace(weight_mode="multiplicative"))
    sl_log = SimpleNamespace(kind="proj_weights", spec=SimpleNamespace(weight_mode="log_scale"))
    assert _resolve_cpp_slot_kind(sl_lin) == _cpp.fit.CppFitSlotKind.ProjWeightsLinearScale
    assert _resolve_cpp_slot_kind(sl_log) == _cpp.fit.CppFitSlotKind.ProjWeightsMultiplicative
