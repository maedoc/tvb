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
    ev = rng.normal(0.0, 0.2, size=(120, 6))
    ev[resp] += np.sin(np.linspace(0, 8, resp.sum()))[:, None] * np.linspace(0.5, 2.0, 6)[None, :]
    pcist = complexity.compute_pcist(ev, base, resp)
    assert np.isfinite(pcist) and pcist >= 0.0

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
    tra = control.time_reversal_asymmetry(osc, lag=2)
    assert np.isfinite(tra)

    phases = np.linspace(0, 4 * np.pi, 100)[:, None] + np.linspace(0, 1.0, 4)[None, :]
    K = np.exp(-np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]))
    np.fill_diagonal(K, 0.0)
    r_loc = waves.local_kuramoto_order(phases, K)
    turb = waves.amplitude_turbulence(phases, K)
    assert r_loc.shape == phases.shape and np.isfinite(turb)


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

    gmfa = GMFATarget(np.ones(40), baseline_window=(0, 5))
    psd_t = PSDPearsonTarget(np.ones(17), fs=200.0, lo=1.0, hi=50.0, nperseg=32)
    assert gmfa is not None and psd_t is not None

    with pytest.raises(TypeError, match="Unexpected training kwargs"):
        _parse_train_kwargs(max_epochs=10)

    assert hasattr(PosteriorCalibrationReport, "mean_abs_z")
    assert hasattr(PosteriorCalibrationReport, "mean_z_bias")
    assert hasattr(SimulationBank, "invalid_rate")
