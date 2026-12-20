# -*- coding: utf-8 -*-
"""Tests for Phase 1 C++ backend and Python API improvements."""

from __future__ import annotations

import numpy as np
import pytest

from tvb.analyzers import apply_balloon_windkessel, compute_gim, compute_plv
from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend import cpp as cpp_backend
from tvb.simulator.backend.cpp import CppBackend, expr_compiler, notebook as nb
from tvb.simulator.backend.cpp.ir_adapters import eval_model_dfun
from tvb.simulator.fit import (
    ECTarget,
    FCMSETarget,
    FCPearsonTarget,
    FitParameter,
    FitProblem,
    ShootingProblem,
    TrajectoryTarget,
    estimate_time_derivatives,
    fcd_quantile_length,
)
from tvb.simulator.mosaic import InterProjection, IntraProjection, NetworkSet, Subnetwork
from tvb.simulator.mosaic.cvar_utils import resolve_target_cvar
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator


def _tiny_conn(n: int = 4) -> Connectivity:
    w = np.ones((n, n), dtype=np.float64) - np.eye(n, dtype=np.float64)
    w /= w.sum(axis=1, keepdims=True)
    tl = np.full((n, n), 15.0, dtype=np.float64)
    np.fill_diagonal(tl, 0.0)
    conn = Connectivity(
        weights=w,
        tract_lengths=tl,
        region_labels=np.array([f"R{i}" for i in range(n)]),
        centres=np.zeros((n, 3), dtype=np.float64),
    )
    conn.configure()
    return conn


def test_wong_wang_lhopital_singularity_free():
    # ReducedWongWang: force a * x - b == 0 exactly
    m = models.ReducedWongWang()
    m.configure()
    s0 = 0.2
    c0 = 0.0
    m.I_o = np.array([m.b[0] / m.a[0] - m.w[0] * m.J_N[0] * s0])
    m.configure()
    x = np.array([[[s0]]])
    c = np.array([[[c0]]])
    d_py = m._numpy_dfun(x, c)
    d_cpp = eval_model_dfun(m, x, c)
    assert np.all(np.isfinite(d_py))
    assert np.all(np.isfinite(d_cpp))
    assert np.allclose(d_py, d_cpp, atol=1e-6)

    # ReducedWongWangExcInh and DecoBalancedExcInh
    for cls in (models.ReducedWongWangExcInh, models.DecoBalancedExcInh):
        mi = cls()
        mi.configure()
        se, si = 0.1, 0.1
        mi.I_ext = np.array([
            mi.b_e[0] / mi.a_e[0]
            - (mi.w_p[0] * mi.J_N[0] * se - mi.J_i[0] * si + mi.W_e[0] * mi.I_o[0])
        ])
        mi.configure()
        xi = np.array([[[se]], [[si]]])
        ci = np.array([[[0.0]]])
        assert np.all(np.isfinite(mi._numpy_dfun(xi, ci)))
        assert np.all(np.isfinite(eval_model_dfun(mi, xi, ci)))


def test_cpp_backend_info_and_vulkan_auto_sweep():
    info = CppBackend.info()
    assert "active_isa" in info and "devices" in info
    assert isinstance(info["devices"], list) and len(info["devices"]) >= 1

    conn = _tiny_conn(8)
    sim = simulator.Simulator(
        model=models.SupHopf(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.05]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=5.0),),
    )
    sim.configure()
    x0 = [np.full_like(sim.current_state, 0.05)]
    res_auto = nb.sweep(
        sim,
        simulation_length=100.0,
        initial_states=x0,
        grid=True,
        device="auto",
        monitor_period_ms=5.0,
        burn_in_ms=10.0,
        warmup=True,
        **{"coupling.a": np.linspace(0.02, 0.1, 4), "model.a": np.linspace(-0.2, 0.1, 3)},
    )
    assert res_auto.grid_shape == (4, 3)
    assert res_auto.device_used is not None
    std_grid = res_auto.grid_view("std")
    assert std_grid.shape[:2] == (4, 3)

    if cpp_backend.has_vulkan_device():
        res_vk = nb.sweep(
            sim,
            simulation_length=200.0,
            initial_states=x0,
            device="vulkan:0",
            **{"coupling.a": np.linspace(0.02, 0.1, 8)},
        )
        res_cpu = nb.sweep(
            sim,
            simulation_length=200.0,
            initial_states=x0,
            device="cpu",
            **{"coupling.a": np.linspace(0.02, 0.1, 8)},
        )
        assert np.allclose(res_vk.merged_tavg, res_cpu.merged_tavg, atol=1e-5)

    # Bare string feature name works
    f_single = res_auto.features("mean")
    assert "mean" in f_single


def test_exprvm_time_mod_exact_and_kahan_f32():
    class PulseDecay(models.Model):
        tau = NArray(default=np.array([100.0]), domain=Range(lo=1.0, hi=1000.0))
        period = NArray(default=np.array([10.0]), domain=Range(lo=1.0, hi=100.0))
        width = NArray(default=np.array([2.0]), domain=Range(lo=0.1, hi=50.0))
        state_variables = ["y", "obs"]
        _nvar = 2
        cvar = np.array([0], dtype=np.int32)
        state_variable_range = Final(default={"y": np.array([0.0, 1.0]), "obs": np.array([0.0, 1.0])})
        variables_of_interest = List(of=str, default=("y",))
        parameter_names = List(of=str, default=["tau", "period", "width"])
        dfun_intermediates = Final(
            default=[("phase", "time_mod(period, 0.0)"), ("p_on", "1.0 if phase < width else 0.0")]
        )
        state_variable_dfuns = Final(default={"y": "p_on - y / tau", "obs": "0.0"})
        observables = {"twice_y": "2.0 * y"}
        default_compensated_f32 = True

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    m = PulseDecay()
    m.configure()
    obs = expr_compiler.compute_model_observables(m, np.array([[3.0], [0.0]]))
    assert np.allclose(obs["twice_y"], [6.0])

    mi = expr_compiler.ensure_custom_expr_model(m)
    assert bool(mi.default_compensated_f32) is True

    sn = Subnetwork(
        name="pd",
        model=m,
        scheme=integrators.EulerDeterministic(dt=0.5),
        nnodes=2,
        accum_mode="auto",
    )
    msim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn]),
        monitors=[monitors.TemporalAverage(period=5.0)],
        simulation_length=100.0,
        backend="cpp",
    )
    [(ts, ys)] = msim.run(initial_conditions=[np.zeros((2, 2, 1))])
    assert ts.size > 0 and np.all(np.isfinite(ys))
    assert float(ys[-1, 0, 0, 0]) > 0.1  # time_mod pulses drove y upward


def test_sigmoidal_jansen_rit_forward_and_adjoint_parity():
    conn = _tiny_conn(6)
    x0 = np.zeros((1, 6, 6, 1), dtype=np.float64)
    x0[:, 0, :, 0] = 0.05
    sim = simulator.Simulator(
        model=models.JansenRit(),
        connectivity=conn,
        coupling=coupling.SigmoidalJansenRit(a=np.r_[0.5]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0),),
        initial_conditions=x0,
        backend="cpp",
    )
    sim.configure()
    [(t_cpp, y_cpp)] = sim.run(simulation_length=20.0)
    assert np.all(np.isfinite(y_cpp))

    # Adjoint gradient check vs finite difference for coupling.a
    prob = FitProblem(
        sim,
        targets=[TrajectoryTarget(target_data=y_cpp[:10], monitor_idx=0, loss="mse")],
        params=[FitParameter("coupling.a", initial=0.4, bounds=(0.05, 2.0))],
        n_steps=20,
        initial_states=[x0[0]],
    )
    z0 = prob.initial_z()
    est = prob.estimate_memory_bytes(z0)
    assert est.total_bytes > 0
    assert "coupling.a" in prob.apply_z(z0)
    res = prob.evaluate(z0, compute_grad=True)
    eps = 1e-3
    lp = prob.evaluate(z0 + np.array([eps]), compute_grad=False).loss
    lm = prob.evaluate(z0 - np.array([eps]), compute_grad=False).loss
    fd = (lp - lm) / (2.0 * eps)
    assert np.isclose(res.grad_z[0], fd, rtol=5e-2, atol=1e-4)


def test_shooting_problem_with_time_dependent_stimulus():
    conn = _tiny_conn(4)
    temporal = PulseTrain(parameters={"T": 20.0, "tau": 5.0, "onset": 5.0, "amp": 0.5})
    stim = StimuliRegion(
        temporal=temporal,
        connectivity=conn,
        weight=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.05]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        stimulus=stim,
        monitors=(monitors.TemporalAverage(period=1.0),),
        initial_conditions=np.zeros((1, 2, 4, 1)),
        backend="cpp",
    )
    sim.configure()
    [(ts, tgt)] = sim.run(simulation_length=40.0)
    sp = ShootingProblem(
        sim,
        target_data=tgt[:40],
        params=[FitParameter("coupling.a", initial=0.04, bounds=(0.0, 0.5))],
        n_windows=2,
        steps_per_window=40,
        initial_states=[np.zeros((2, 4, 1), dtype=np.float32)],
    )
    ev = sp.evaluate(sp.initial_z(), compute_grad=True)
    assert np.isfinite(ev.loss) and np.all(np.isfinite(ev.grad_z))


def test_mosaic_routing_guards_and_run_dict():
    m = models.Generic2dOscillator()
    m.configure()
    assert list(resolve_target_cvar(m, "Coupling_Term")) == [0]

    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=4,
    )
    w = np.eye(4, dtype=np.float64)
    ip = IntraProjection(weights=w, source_cvar=0, target_cvar=0, dt=0.5)
    with pytest.warns(UserWarning, match="IntraProjection"):
        NetworkSet(subnets=[sn], projections=[ip])

    w_asym = np.array([[0.0, 1.0], [0.0, 0.0]])
    s2 = Subnetwork(name="s2", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2)
    s2.model.configure()
    proj_st = InterProjection(
        source=s2, target=s2, weights=w_asym, source_cvar="V", target_cvar=0, dt=0.5, weight_convention="source_by_target"
    )
    assert np.allclose(proj_st.weights.toarray(), w_asym.T)

    msim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=10.0,
        backend="python",
    )
    out = msim.run_dict(initial_conditions=[np.zeros((2, 4, 1))])
    assert "temporalaverage" in out


def test_analyzers_targets_derivatives_and_continue_from():
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 2.0 * np.pi * 4.0, 400)
    sig = np.column_stack([np.sin(t), np.sin(t + 0.5)])
    plv = compute_plv(sig, fs=100.0)
    assert plv.shape == (2, 2) and plv[0, 1] > 0.99
    gim = compute_gim(sig + 0.05 * rng.normal(size=sig.shape), fs=100.0, band=(1.0, 5.0))
    assert np.isfinite(gim) and gim >= 0.0

    t_b, bold = apply_balloon_windkessel(np.ones((200, 3)) * 0.1, dt_ms=10.0, tr_ms=100.0)
    assert t_b.shape[0] == bold.shape[0] == 20 and np.all(np.isfinite(bold))

    dt = 2.0 * np.pi / 200.0
    t_s = np.arange(200) * dt
    dx = estimate_time_derivatives(np.sin(t_s)[:, None], dt, method="spectral")
    assert np.max(np.abs(dx[:, 0] - np.cos(t_s))) < 1e-4

    assert fcd_quantile_length(1000, 0.5, 10.0, 10, 2) > 0
    emp = np.eye(3) * 0.5 + 0.5
    assert FCPearsonTarget(emp).weight == 1.0
    assert FCMSETarget(emp).weight == 1.0
    assert ECTarget(emp, lag=2).weight == 1.0

    # Simulator.continue_from + noise docstring check
    assert "variance" in noise.Additive.nsig.doc.lower()
    conn = _tiny_conn(4)
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.02]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.SubSample(period=2.0, anti_alias=True),),
        backend="python",
    )
    sim.configure()
    [(t1, _)] = sim.run(simulation_length=10.0)
    [(t2, _)] = sim.continue_from(simulation_length=10.0)
    assert t1.size > 0 and t2.size > 0 and t2[0] > t1[-1]


def test_round2_cpp_and_api_fixes():
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.backend.cpp import features as feat
    from tvb.simulator.backend.cpp.ir_adapters import eval_model_dfun
    from tvb.simulator.models.base import Model
    from tvb.basic.neotraits.api import Final, List
    from tvb.simulator import noise as tvb_noise

    # 1. Coupled sweep axes + list_sweep_params + typo kwarg guards
    pmap, gshape, gaxes = nb._resolve_sweep_param_grid(
        {("a", "b"): np.array([1.0, 2.0, 3.0]), "c": np.array([10.0, 20.0])},
        grid=True,
    )
    assert gshape == (3, 2)
    assert "a+b" in gaxes and np.allclose(pmap["a"], pmap["b"])
    assert pmap["a"].size == 6

    conn = _tiny_conn(4)
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.02]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0),),
        backend="cpp",
    )
    sim.configure()
    assert isinstance(nb.list_sweep_params(sim), list)
    assert len(nb.list_sweep_params(sim)) > 0
    with pytest.raises(TypeError, match="initial_states"):
        nb.sweep(sim, 10, coupling_scale=[0.1, 0.2], initial_conditions=[])
    with pytest.raises(TypeError, match="burn_in_ms"):
        nb.sweep(sim, 10, coupling_scale=[0.1, 0.2], burn_in=5)

    # 2. Custom ExprVm eval_model_dfun with t_ms
    class TimeRamp(Model):
        _nvar = 1
        state_variables = ("y",)
        cvar = np.array([0], dtype=np.int32)
        state_variable_range = Final(default={"y": np.array([0.0, 1.0])})
        variables_of_interest = List(of=str, default=("y",))
        parameter_names = List(of=str, default=[])
        dfun_intermediates = Final(default=[("phase", "time_mod(10.0, 0.0)")])
        state_variable_dfuns = Final(default={"y": "phase - y"})

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    tr = TimeRamp()
    tr.configure()
    d_t3 = eval_model_dfun(tr, np.zeros((1, 2, 1)), np.zeros((1, 2, 1)), allow_custom=True, t_ms=3.5)
    assert np.allclose(d_t3, 3.5, atol=1e-5)

    # 3. mosaic monitor_period downsampling + Epileptor2D zero-coupling warning + noise_seed
    ep_sn = Subnetwork(
        name="ep",
        model=models.Epileptor2D(),
        scheme=integrators.HeunStochastic(dt=0.5, noise=tvb_noise.Additive(nsig=np.array([1e-3, 1e-3]))),
        nnodes=3,
    )
    proj = InterProjection(
        source=ep_sn,
        target=ep_sn,
        weights=np.ones((3, 3)) - np.eye(3),
        source_cvar=0,
        target_cvar=0,
        dt=0.5,
    )
    with pytest.warns(UserWarning, match="coupling gains"):
        ns_ep = NetworkSet(subnets=[ep_sn], projections=[proj]).configure()
    res_mp = nb.sweep(ns_ep, 200, monitor="tavg", monitor_period=10, params={"ep_to_ep.scale": [0.1, 0.2]})
    assert res_mp.merged_tavg.shape[1] == 20
    assert isinstance(res_mp.any_non_finite, bool)

    msim_seed = MosaicSimulator(
        nets=NetworkSet(subnets=[
            Subnetwork(
                name="g2",
                model=models.Generic2dOscillator(),
                scheme=integrators.HeunStochastic(dt=0.5, noise=tvb_noise.Additive(nsig=np.array([0.02, 0.02]))),
                nnodes=2,
            )
        ]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=20.0,
        backend="cpp",
    )
    ic = [np.zeros((2, 2, 1))]
    [(_, y_s1)] = msim_seed.run(initial_conditions=ic, noise_seed=11)
    [(_, y_s2)] = msim_seed.run(initial_conditions=ic, noise_seed=22)
    assert not np.allclose(y_s1, y_s2)

    # 4. EEG.from_region_gain + FCPearsonTarget target_fc alias
    gain = np.random.default_rng(0).normal(size=(5, 4))
    eeg = monitors.EEG.from_region_gain(gain, period=1.0, reference="average")
    assert eeg.obsnoise is None
    assert eeg.gain.shape == (5, 4) and eeg._gain_is_explicit and eeg._preserve_explicit_gain
    sim_eeg = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.02]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0), eeg),
        initial_conditions=np.zeros((1, 2, 4, 1)),
        backend="cpp",
    )
    sim_eeg.configure()
    [(_, y_tavg), (_, y_eeg)] = sim_eeg.run(simulation_length=5.0)
    expected_eeg = np.einsum("cn,tn->tc", gain, y_tavg[:, 0, :, 0])
    expected_eeg -= expected_eeg.mean(axis=1, keepdims=True)
    assert np.allclose(y_eeg[:, 0, :, 0], expected_eeg, atol=1e-4, rtol=1e-4)
    assert FCPearsonTarget(target_fc=np.eye(3)).weight == 1.0
    assert FCMSETarget(target_fc=np.eye(3)).weight == 1.0

    # 5. Balloon-Windkessel coarse dt guard + spectral derivative cutoff_freq
    t_b, b_coarse = apply_balloon_windkessel(np.ones((50, 2)) * 2.0, dt_ms=40.0, substeps=1)
    assert t_b.shape[0] == 50 and np.all(np.isfinite(b_coarse))

    rng = np.random.default_rng(1)
    dt = 0.01
    t = np.arange(400) * dt
    clean = np.sin(2.0 * np.pi * 1.0 * t)[:, None]
    noisy = clean + 0.05 * rng.normal(size=clean.shape)
    true_dx = (2.0 * np.pi * np.cos(2.0 * np.pi * 1.0 * t))[:, None]
    dx_raw = estimate_time_derivatives(noisy, dt, method="spectral")
    dx_cut = estimate_time_derivatives(noisy, dt, method="spectral", cutoff_freq=3.0)
    assert np.sqrt(np.mean((dx_cut - true_dx) ** 2)) < 0.25 * np.sqrt(np.mean((dx_raw - true_dx) ** 2))

    # 6. Non-pair features work with compute_features
    out_f = dict(feat.compute_features(np.zeros((20, 4, 3)), ["mean", "std"], fs=1.0))
    assert "mean" in out_f and "std" in out_f

    # 7. Single-subnet grid=True with monitors= preserves grid_shape and trims burn-in
    res_g = nb.sweep(
        msim_seed,
        40,
        monitors=[monitors.TemporalAverage(period=1.0)],
        grid=True,
        burn_in_ms=5.0,
        **{"g2.a": np.array([-2.0, -1.5]), "g2.b": np.array([-10.0, -9.0, -8.0])},
    )
    assert res_g.grid_shape == (2, 3)
    assert res_g.times[0] >= 5.0 - 1e-6

    # 8. Vulkan parity smoke check (auto device)
    x0_vk = [np.zeros((2, 4, 1), dtype=np.float32)]
    res_vk = nb.sweep(sim, 20, coupling_scale=np.linspace(0.01, 0.1, 8), initial_states=x0_vk, device="vulkan:0")
    res_cpu = nb.sweep(sim, 20, coupling_scale=np.linspace(0.01, 0.1, 8), initial_states=x0_vk, device="cpu")
    assert np.allclose(res_vk.merged_tavg, res_cpu.merged_tavg, atol=1e-4, rtol=1e-4)
