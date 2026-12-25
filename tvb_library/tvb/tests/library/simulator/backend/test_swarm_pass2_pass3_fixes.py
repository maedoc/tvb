# -*- coding: utf-8 -*-
"""Regression suite covering Wave-1 and Wave-2 Pass-2/Pass-3 fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tvb.analyzers.gsp_evoked import (
    compute_structural_decoupling_index,
    extract_ccep_n1_latency,
)
from tvb.datatypes.mode_decompositions import IndependentComponents
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.inference import BoxUniform, NPE
from tvb.inference.likelihood import laplace_approximation
from tvb.simulator import coupling, history, integrators, models, monitors, noise
from tvb.simulator.backend.cpp import _cpp, expr_compiler, features as cpp_features, session_cache
from tvb.simulator.backend.cpp.dl import backends as dlb
from tvb.simulator.backend.cpp.dl.cpu import run_tape as run_dl_numpy
from tvb.simulator.backend.cpp.dl.tape import Graph as DlGraph
from tvb.simulator.backend.cpp import _ir_lowering_monitors
from tvb.simulator.fit.shooting import ShootingProblem
from tvb.simulator.mosaic import NetworkSet, Subnetwork

ir = _cpp.ir
fit = _cpp.fit
ml = _cpp.ml


def _pick_vulkan_device() -> str | None:
    for d in ir.available_sweep_devices():
        if str(d.id).startswith("vulkan") and bool(getattr(d, "is_hardware_gpu", False)):
            return str(d.id)
    return None


def _run_dl_3way(build_fn, data_dict, *, atol=1e-5):
    g = DlGraph()
    out_t = build_fn(g)
    tape = g.build([data_dict], 1, out_t, False)
    off = int(tape.meta["final_out_off"])
    sz = out_t.size
    out_np = np.asarray(run_dl_numpy(tape)["out"], dtype=np.float32)[off : off + sz]
    out_cpu = np.asarray(dlb.run_tape(tape, device="cpu")["out"], dtype=np.float32)[off : off + sz]
    np.testing.assert_allclose(out_np, out_cpu, atol=atol, rtol=1e-4, equal_nan=True)
    vk_dev = _pick_vulkan_device()
    if vk_dev is not None:
        out_vk = np.asarray(dlb.run_tape(tape, device=vk_dev)["out"], dtype=np.float32)[off : off + sz]
        np.testing.assert_allclose(out_cpu, out_vk, atol=atol, rtol=1e-4, equal_nan=True)
    return out_np, out_cpu


def test_p2_v4_01_npe_rejects_seed_with_fit_hint():
    prior = BoxUniform([0.0], [1.0], names=["a"])
    with pytest.raises(TypeError, match=r"npe\.fit"):
        NPE(prior=prior, estimator="MAF", seed=77)


def test_p3_v2_01_cpp_shooting_posterior_cw_and_stim_ad_vs_fd():
    ns = ir.NetworkSpec()
    sn = ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = 2
    sn.n_modes = 1
    sn.dt = 0.5
    sn.integrator = ir.IntegratorKind.Heun
    sn.params = np.array([-0.35], dtype=np.float32)
    st = ir.StimSpec()
    st.target = ir.StimTarget.StateDerivative
    st.target_indices = [0]
    st.spatial_weights = np.array([1.0, -0.5], dtype=np.float32)
    disc = np.zeros(16, dtype=np.float32)
    disc[6:] = 2.5
    st.discrete_temporal = disc
    sn.stimuli = [st]
    ns.subnets = [sn]

    pr = ir.ProjectionSpec()
    pr.src_subnet = 0
    pr.tgt_subnet = 0
    pr.indptr = np.array([0, 1, 2], dtype=np.int32)
    pr.indices = np.array([1, 0], dtype=np.int32)
    pr.weights = np.array([0.8, 0.6], dtype=np.float32)
    pr.idelays = np.array([0, 1], dtype=np.int32)
    ch = ir.ChannelSpec()
    ch.src_cvars = [0]
    ch.tgt_cvar = 0
    ch.tgt_state_cvar = 0
    ch.target_scale = 1.0
    pr.channels = [ch]
    pr.coupling_kind = ir.CouplingKind.Linear
    pr.coupling_params = np.array([1.0, 0.0], dtype=np.float32)
    ns.projections = [pr]

    net = ir.compile_network(ns)
    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.subnet_idx = 0
    ms.period = 0.5
    plan = ir.plan_monitors(net, [ms])

    acfg0 = ir.AdjointConfig()
    acfg0.n_steps = 6
    acfg0.collect_outputs = True
    acfg0.initial_states = [np.array([0.8, -0.4], dtype=np.float32)]
    fwd0 = ir.AdjointRunner(net, plan, acfg0).forward()

    acfg1 = ir.AdjointConfig()
    acfg1.n_steps = 6
    acfg1.collect_outputs = True
    acfg1.initial_states = [np.array([0.2, 0.3], dtype=np.float32)]
    acfg1.initial_histories = [
        ir.InitialHistoryOverride(
            subnet_idx=0,
            history=np.array([0.2, 0.3], dtype=np.float32).reshape(1, 1, 2, 1),
            t_hist=1,
            hist_is_cvars_only=False,
            classic_circular=False,
            hist_n_nodes=2,
            abs_step=6,
            stim_step_init=6,
        )
    ]
    fwd1 = ir.AdjointRunner(net, plan, acfg1).forward()

    def _mk_tgt(out, shift):
        t = fit.TrajectoryTargetSpec()
        t.monitor_idx = 0
        t.loss = fit.LossKind.Mse
        t.weight = 10.0
        raw = out[1] if isinstance(out, tuple) else out.data
        arr = np.asarray(raw, dtype=np.float64).copy()
        arr.ravel()[0] += shift
        t.target_data = arr.ravel()
        t.target_shape = list(arr.shape)
        return [t]

    slot = fit.CppFitSlotSpec()
    slot.kind = fit.CppFitSlotKind.SubnetParam
    slot.sub_idx = 0
    slot.node_idx = -1
    slot.z_start = 0
    slot.z_stop = 1
    bij = fit.BijectorSpec()
    bij.kind = fit.BijectorKind.Identity
    bij.scale = 1.0
    slot.bijectors = [bij]

    scfg = fit.CppShootingPosteriorConfig()
    scfg.base_config = acfg0
    scfg.window_nets = [net, net]
    scfg.window_plans = [plan, plan]
    scfg.n_windows = 2
    scfg.resize_window_targets(2)
    scfg.set_window_targets(0, _mk_tgt(fwd0.outputs[0], 0.2))
    scfg.set_window_targets(1, _mk_tgt(fwd1.outputs[0], -0.15))
    scfg.param_slots = [slot]
    scfg.param_theta_dim = 1
    scfg.state_flat_dim = 2
    scfg.subnet_state_sizes = [2]
    scfg.continuity_weight = 5.0

    post = fit.CppShootingPosterior(scfg)
    u = np.array([-0.35, 0.8, -0.4, 0.2, 0.3], dtype=np.float64)
    ok, lp, grad = post.eval_log_prob_and_grad(u)
    assert ok and np.isfinite(lp) and np.all(np.isfinite(grad))

    eps = 1e-4
    fd = np.zeros_like(u)
    for d in range(u.size):
        up, um = u.copy(), u.copy()
        up[d] += eps
        um[d] -= eps
        okp, lpp = post.eval_log_prob(up)
        okm, lpm = post.eval_log_prob(um)
        assert okp and okm
        fd[d] = (float(lpp) - float(lpm)) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=5e-3, atol=5e-3)


def test_p3_v3_07_shooting_problem_multi_window_stimulus_and_cw_validation():
    from tvb.simulator.fit.params import FitParameter
    from tvb.simulator.fit.problem import FitProblem
    from tvb.simulator.fit.targets import TrajectoryTarget
    from tvb.simulator.mosaic import pulse_stim

    m = models.Linear(gamma=np.array([-0.3]))
    m.configure()
    sn = Subnetwork(
        name="s",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    ).configure()
    stim = pulse_stim(
        sn,
        amp=5.0,
        onset=6.0,
        T=100.0,
        tau=10.0,
        weight=np.array([1.0, -0.5]),
        target_kind="state_derivative",
        target_svar=[0],
        inclusive_onset=True,
    )
    sn = Subnetwork(
        name="s",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        stimuli=[stim],
    ).configure()
    net = NetworkSet(subnets=[sn]).configure()
    ic = [np.zeros((1, 2, 1), dtype=np.float64)]
    t_target = np.zeros((20, 1, 2, 1), dtype=np.float64)
    params = [FitParameter(path="s.gamma", bounds=(-2.0, 2.0), initial=-0.3)]
    with pytest.raises(ValueError, match="continuity_weight"):
        ShootingProblem(
            net, t_target, params, n_windows=2, continuity_weight=-1.0,
            monitors=[monitors.Raw()], initial_states=ic,
        )
    with pytest.raises(ValueError, match="continuity_weight"):
        ShootingProblem(
            net, t_target, params, n_windows=2, continuity_weight=float("nan"),
            monitors=[monitors.Raw()], initial_states=ic,
        )

    sp = ShootingProblem(
        net, t_target, params, n_windows=2, continuity_weight=2.0,
        monitors=[monitors.Raw()], initial_states=ic,
    )
    z = sp.initial_z()
    # Window-1 stimulus must be re-lowered across the full 20-step horizon (not truncated at 10).
    disc = np.asarray(sp.base_problem.net_spec.subnets[0].stimuli[0].discrete_temporal)
    assert disc.size >= 20 and float(np.max(disc)) == pytest.approx(5.0)
    lp_cpp, g_cpp = sp.loss_and_grad(z)
    assert np.isfinite(lp_cpp) and np.all(np.isfinite(g_cpp))
    # Verify finite-difference parity against sp.evaluate (float32-optimal central-diff step)
    eps = 5e-3
    fd = np.zeros_like(z)
    for d in range(z.size):
        zp, zm = z.copy(), z.copy()
        zp[d] += eps
        zm[d] -= eps
        fd[d] = (float(sp.evaluate(zp).loss) - float(sp.evaluate(zm).loss)) / (2.0 * eps)
    np.testing.assert_allclose(g_cpp, fd, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("n_modes", [1, 2, 3, 4])
def test_p3_v3_01_epileptor_codim3_slow_mod_multimode(n_modes):
    m = models.EpileptorCodim3SlowMod()
    m.configure()
    rng = np.random.default_rng(10 + n_modes)
    x = rng.normal(0.0, 0.1, size=(5, 2, n_modes))
    c = np.zeros((1, 2, n_modes))
    dx = m.dfun(x, c)
    assert dx.shape == (5, 2, n_modes) and np.all(np.isfinite(dx))
    dx0 = m.dfun(x[:, :, :1], c[:, :, :1])
    np.testing.assert_allclose(dx[:, :, :1], dx0, rtol=1e-12, atol=1e-12)


def test_p3_v3_02_rsfhn_asymmetric_nu_nv():
    for nu, nv in ((900, 1500), (1500, 900)):
        m = models.ReducedSetFitzHughNagumo()
        m.nu = nu
        m.nv = nv
        m.configure()
        assert m.Aik.shape == (3, 3) and m.Bik.shape == (3, 3) and m.Cik.shape == (3, 3)
        assert np.all(np.isfinite(m.Aik))


def test_p3_v3_03_epileptor_rs_modification_affects_py_and_cpp():
    m_off = models.EpileptorRestingState(modification=np.array([False]))
    m_on = models.EpileptorRestingState(modification=np.array([True]))
    m_off.configure()
    m_on.configure()
    x = np.array([0.2, -1.0, 3.5, -0.5, 0.1, 0.0, 0.0, 0.0], dtype=np.float64).reshape(8, 1, 1)
    c = np.zeros((3, 1, 1), dtype=np.float64)
    assert np.max(np.abs(m_on.dfun(x, c) - m_off.dfun(x, c))) > 1e-4
    py_on = expr_compiler.compile_python_dfun(m_on)(x, c, np.zeros((1, 1, 1)))
    py_off = expr_compiler.compile_python_dfun(m_off)(x, c, np.zeros((1, 1, 1)))
    np.testing.assert_allclose(py_on, m_on.dfun(x, c), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(py_off, m_off.dfun(x, c), rtol=1e-6, atol=1e-6)


def test_p3_v3_04_kionex_compiled_dfun_and_nan_propagation():
    m = models.KIonEx()
    m.configure()
    fn = expr_compiler.compile_python_dfun(m)
    x = np.array([0.1, -60.0, 0.2, 0.0, -20.0], dtype=np.float64).reshape(5, 1, 1)
    c = np.zeros((1, 1, 1), dtype=np.float64)
    lc = np.zeros((1, 1, 1), dtype=np.float64)
    dx_ref = m.dfun(x, c)
    dx_c = fn(x, c, lc)
    assert np.all(np.isfinite(dx_ref)) and np.all(np.isfinite(dx_c))
    np.testing.assert_allclose(dx_c, dx_ref, rtol=1e-10, atol=1e-10)
    x_nan = x.copy()
    x_nan[3, 0, 0] = float("nan")
    assert math.isnan(float(fn(x_nan, c, lc)[1, 0, 0]))


def test_p3_v3_16_laplace_approximation_rejects_negdef_and_nan():
    mode = np.array([0.0, 0.0])
    # Positive definite log-density (+0.5 * ||u||^2) has negative-definite precision -H = -I
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        laplace_approximation(lambda u: 0.5 * np.sum(np.asarray(u) ** 2, axis=-1), mode)
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        laplace_approximation(lambda u: np.full(np.atleast_2d(u).shape[0], np.nan), mode)


def test_p3_v3_28_29_30_31_session_cache():
    bw1 = monitors.BalloonWindkessel(transit_time_s=np.array([0.98]))
    bw2 = monitors.BalloonWindkessel(transit_time_s=np.array([1.25]))
    assert session_cache._monitors_signature([bw1]) != session_cache._monitors_signature([bw2])

    # P3-BUG-V3-31: typed scalars separate bool / int / float
    assert session_cache._hash_value(True) != session_cache._hash_value(1)
    assert session_cache._hash_value(0) != session_cache._hash_value(0.0)

    # P3-BUG-V3-30: copy isolation for 1D C-contiguous float32
    raw = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    key_arr = session_cache._hash_ndarray(raw, None)
    raw[0] = 999.0
    assert key_arr == session_cache._hash_ndarray(np.array([1.0, 2.0, 3.0], dtype=np.float32), None)

    # P3-BUG-V3-29: noise_seed included in subnet structural key, clear() empties _lru
    m_lin = models.Linear(gamma=np.array([-0.3]))
    m_lin.configure()
    sn1 = Subnetwork(
        name="s", model=m_lin,
        scheme=integrators.EulerStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.1]), noise_seed=1)),
        nnodes=2,
    ).configure()
    sn2 = Subnetwork(
        name="s", model=m_lin,
        scheme=integrators.EulerStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.1]), noise_seed=2)),
        nnodes=2,
    ).configure()
    assert session_cache._subnet_struct_and_params(sn1, {}, {}) != session_cache._subnet_struct_and_params(sn2, {}, {})
    cache = session_cache._SessionCacheStore()
    cache._lru["dummy"] = object()
    cache.clear()
    assert len(cache._lru) == 0


def test_p3_v3_32_33_expr_compiler_scoping_and_inv_hyperbolic():
    class _ScopeModel(models.Model):
        _nvar = 1
        state_variables = ["x"]
        state_variable_range = {"x": np.array([-1.0, 1.0])}
        variables_of_interest = ["x"]
        parameter_names = []
        cvar = np.array([0], dtype=np.int32)
        dfun_helpers = [("h", "a", "a + 1.0")]
        dfun_intermediates = [("a", "x * 10.0")]
        state_variable_dfuns = {"x": "h(x) + a"}

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            x = state_variables[0]
            return np.array([(x + 1.0) + 10.0 * x])

    m = _ScopeModel()
    m.configure()
    x = np.array([[[2.0]]])
    c = np.zeros((1, 1, 1))
    got = expr_compiler.compile_python_dfun(m)(x, c, c)
    np.testing.assert_allclose(got, m.dfun(x, c), rtol=1e-12, atol=1e-12)

    class _InvHyp(models.Model):
        _nvar = 2
        state_variables = ["x", "y"]
        state_variable_range = {"x": np.array([-10.0, 10.0]), "y": np.array([1.0, 10.0])}
        variables_of_interest = ["x", "y"]
        parameter_names = []
        cvar = np.array([0], dtype=np.int32)
        state_variable_dfuns = {"x": "asinh(x)", "y": "acosh(y)"}

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.array([np.arcsinh(state_variables[0]), np.arccosh(state_variables[1])])

    mh = _InvHyp()
    mh.configure()
    fnh = expr_compiler.compile_python_dfun(mh)
    for xv, yv in ((-1e8, 1.0), (1e8, 1e8), (-1e4, 1e4)):
        arr = np.array([[[xv]], [[yv]]], dtype=np.float64)
        np.testing.assert_allclose(fnh(arr, c, c), mh.dfun(arr, c), rtol=1e-10, atol=1e-10)


def test_p3_v3_45_independent_components_mixing_matrix_pinv():
    ts = TimeSeriesRegion(data=np.zeros((10, 1, 2, 1)))
    ic = IndependentComponents(source=ts)
    w = np.array([[1.0, 2.0], [3.0, 5.0]])
    k = np.array([[2.0, 0.0], [0.0, 0.5]])
    ic.unmixing_matrix = w[:, :, None, None]
    ic.prewhitening_matrix = k[:, :, None, None]
    ic.n_components = 2
    ic.compute_mixing_matrix()
    m_mat = w @ k
    a_mat = ic.mixing_matrix[:, :, 0, 0]
    np.testing.assert_allclose(m_mat @ a_mat, np.eye(2), atol=1e-12)


def test_p2_v3_49_gsp_evoked_si_volts_and_sdi_guard():
    with pytest.raises(ValueError, match="at least 2 nodes"):
        compute_structural_decoupling_index(np.zeros((1, 1)), np.zeros((10, 1)))
    rng = np.random.default_rng(0)
    t_ms = np.arange(-50, 50, dtype=np.float64)
    sig = rng.normal(0.0, 1e-10, size=(100, 1))
    sig[75] = -1e-9
    out = extract_ccep_n1_latency(t_ms, sig, stim_ms=0.0, baseline_window_ms=(-50.0, 0.0))
    assert bool(out["is_responder"][0]) is True
    assert out["latency_ms"][0] == pytest.approx(25.0)


def test_p2_v3_41_score_sweep_crn_warning_and_uint64_row_seeds():
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.fit.params import FitParameter
    from tvb.simulator.fit.problem import FitProblem
    from tvb.simulator.fit.targets import TrajectoryTarget

    m = models.Linear(gamma=np.array([-0.3]))
    m.configure()
    sn = Subnetwork(
        name="s",
        model=m,
        scheme=integrators.EulerStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.05]))
        ),
        nnodes=2,
    ).configure()
    net = NetworkSet(subnets=[sn]).configure()
    ic = [np.zeros((1, 2, 1), dtype=np.float64)]
    big_seed = (1 << 63) + 12345
    sw_bad = nb.sweep(
        net,
        nstep=4,
        params={"s.gamma": [-0.3, -0.4]},
        initial_states=ic,
        monitors=[monitors.Raw()],
        shared_noise=False,
        noise_seeds=[big_seed, big_seed + 1],
        device="cpu",
        width=1,
    )
    assert sw_bad.row_seeds.dtype == np.uint64
    assert int(sw_bad.row_seeds[0]) == big_seed
    prob = FitProblem(
        net,
        params=[FitParameter(path="s.gamma", bounds=(-2.0, 2.0), initial=-0.3)],
        targets=[TrajectoryTarget(target_data=np.zeros((4, 1, 2, 1)), monitor_idx=0, weight=1.0)],
        monitors=[monitors.Raw()],
        simulation_length=2.0,
        initial_states=ic,
        seed=big_seed,
    )
    with pytest.warns(UserWarning, match="shared_noise=False"):
        prob.score_sweep(sw_bad)


def test_p2_v1_02_12_13_models_finite_cpu_and_vulkan():
    cmf_py = models.CerebellarMF()
    cmf_py.configure()
    for p in ("Q_m", "Q_gr", "Q_go", "K_m_gr", "K_m_go", "K_gr_go", "K_go_go"):
        if hasattr(cmf_py, p):
            setattr(cmf_py, p, np.array([0.0]))
    z1 = models.ZerlautAdaptationFirstOrder()
    z1.configure()
    # Tv > 0, sigmaV == 0, muV < Vthre -> 0.0
    assert float(z1.estimate_firing_rate(np.array([-0.06]), np.array([0.0]), np.array([0.01]), np.array([-0.05]))[0]) == 0.0
    z2 = models.ZerlautAdaptationSecondOrder(N_tot=np.array([0]))
    z2.configure()
    x_z2 = np.zeros((8, 1, 1))
    assert np.all(np.isfinite(z2.dfun(x_z2, np.zeros((1, 1, 1)))))

    vk_dev = _pick_vulkan_device()
    cmf = ir.find_model_by_name("CerebellarMF")
    p_arr = np.asarray(cmf.default_params, dtype=np.float64).copy()
    for idx, pname in enumerate(cmf.parm_names):
        if pname.startswith(("Q_", "K_")):
            p_arr[idx] = 0.0
    ns = ir.NetworkSpec()
    sn = ir.SubnetSpec()
    sn.name = "cmf"
    sn.model_name = "CerebellarMF"
    sn.n_nodes = 1
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = ir.IntegratorKind.Euler
    sn.params = p_arr.astype(np.float32)
    ns.subnets = [sn]
    net = ir.compile_network(ns)
    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.subnet_idx = 0
    ms.period = 0.05
    plan = ir.plan_monitors(net, [ms])
    scfg = ir.SweepConfig(n_steps=1, retain_traces=True, device="cpu", device_explicit=True)
    scfg.initial_states = [np.zeros((len(cmf.svar_names), 1, 1), dtype=np.float32)]
    xc = np.asarray(ir.SweepRunner(net, plan, scfg).run().monitor_outputs[0][1], dtype=np.float64).ravel()
    assert np.all(np.isfinite(xc))
    if vk_dev is not None:
        scfg.device = vk_dev
        xv = np.asarray(ir.SweepRunner(net, plan, scfg).run().monitor_outputs[0][1], dtype=np.float64).ravel()
        np.testing.assert_allclose(xc, xv, atol=1e-5, rtol=1e-4)


def test_p2_v1_07_08_09_ou_rk4_zero_crossing():
    # P2-BUG-V1-07: exact OU constants
    nz = noise.Additive(ntau=10.0, nsig=np.array([1.0]))
    nz.configure_coloured(0.5, (1, 1))
    assert math.isclose(float(nz._sqrt_1_E2), float(np.sqrt(-np.expm1(-2.0 * 0.5 / 10.0))), rel_tol=1e-14)
    assert math.isclose(float(nz._dt_sqrt_lambda), 0.5 * math.sqrt(0.5 / 10.0), rel_tol=1e-14)

    # P2-BUG-V1-08: RK4 holds stimulus across k1..k4
    integ = integrators.RungeKutta4thOrderDeterministic(dt=0.5)
    integ.configure()
    x1 = integ.scheme(
        np.array([[[0.0]]]),
        lambda X, C, lc: -X,
        np.zeros((1, 1, 1)),
        0.0,
        np.array([[[10.0]]]),
    )
    expected = (0.5 / 6.0) * (10.0 + 2.0 * 7.5 + 2.0 * 8.125 + 5.9375)
    np.testing.assert_allclose(x1.ravel()[0], expected, rtol=1e-12)

    # P2-BUG-V1-09: symmetric zero_crossing
    fp = ir.FeatureParams()
    for seq, want in (
        ([-1.0, 0.0, -1.0], 0.0),
        ([-1.0, 0.0, 1.0], 1.0),
        ([0.0, -1.0], 0.0),
        ([0.0, -0.0, 0.0, -0.0], 0.0),
    ):
        arr = np.array(seq, dtype=np.float64).reshape(1, 1, 1, len(seq))
        got_py = float(np.asarray(cpp_features.compute_feature(np.array(seq), "zero_crossing", use_cpp=False)).ravel()[0])
        got_cpp = float(np.asarray(_cpp.compute_features_v2(arr, ["zero_crossing"], fp)["zero_crossing"]).ravel()[0])
        assert got_py == want and got_cpp == want


def test_p3_v1_01_02_03_05_06_bindings():
    # P3-BUG-V1-01
    tape = ml.DlTape()
    vals = np.array([[1.25, -2.5], [3.75, 0.5]], dtype=np.float32)
    tape.static_data = np.asfortranarray(vals.view(np.uint32))
    assert np.array_equal(np.asarray(tape.static_data, dtype=np.float32), vals.ravel(order="C"))
    src = np.array([9.0, 1.25, 8.0, -2.5, 7.0, 3.75, 6.0, 0.5], dtype=np.float32).view(np.uint32)[1::2]
    src.flags.writeable = False
    tape.sim_init = src
    assert np.array_equal(np.asarray(tape.sim_init, dtype=np.float32), [1.25, -2.5, 3.75, 0.5])

    # P3-BUG-V1-02
    a64 = np.ones(4, dtype=np.float64)
    with pytest.raises(TypeError):
        _cpp.isa_dot_probe(a64, a64)
    with pytest.raises(TypeError):
        _cpp.gdist.GeodesicMesh(np.zeros((3, 3), np.float32), np.array([[0, 1, 2]], np.int64))

    # P3-BUG-V1-03
    rs_info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    with pytest.raises(ValueError):
        ir.eval_model_jacobian(
            "ReducedSetFitzHughNagumo",
            np.zeros((4, 1, 7), np.float32),
            np.zeros((2, 1, 7), np.float32),
            np.asarray(rs_info.default_params, np.float32)[None, :],
            wrt="params",
        )
    rng = np.random.default_rng(7)
    x2 = rng.normal(0.0, 0.2, size=(4, 2, 3)).astype(np.float64)
    c2 = rng.normal(0.0, 0.1, size=(2, 2, 3)).astype(np.float64)
    p_base = np.asarray(rs_info.default_params, dtype=np.float64)
    p2 = np.stack([p_base, p_base], axis=0).copy()
    p2[1, 7] += 0.25
    j2 = ir.eval_model_jacobian("ReducedSetFitzHughNagumo", x2, c2, p2, wrt="params", dtype="float64")["J_p"]
    j1 = ir.eval_model_jacobian("ReducedSetFitzHughNagumo", x2[:, 1:2, :], c2[:, 1:2, :], p2[1:2, :], wrt="params", dtype="float64")["J_p"]
    np.testing.assert_allclose(j2[1], j1[0], atol=1e-10)

    # P3-BUG-V1-05 & P3-BUG-V1-06
    with pytest.raises((ValueError, TypeError)):
        ir.FeatureParams.from_options({"welch_log": "False"})
    with pytest.raises((ValueError, TypeError)):
        ir.FeatureParams.from_options({"bins": 3.9})
    with pytest.raises((ValueError, TypeError)):
        _cpp.kaspar_schuster_lz76(np.array([0.0, 1.0], dtype=np.float64))
    with pytest.raises((ValueError, TypeError)):
        _cpp.kaspar_schuster_lz76(np.array([0, 300], dtype=np.int64))
    assert float(_cpp.kaspar_schuster_lz76(np.array([0, 1, 0, 1, 1, 0], dtype=np.uint8))) > 0.0


def test_p2_v2_12_13_dltape_props_and_slots_cache():
    g = ml.DlGraph()
    x = g.param("x", [4], np.array([1.5, -2.5, 3.0, -0.5], dtype=np.float32))
    g.seal()
    g.finalize_data()
    y = g.act(x, "relu")
    tape = g.build([], 1, y, False)
    _ = np.asarray(tape.static_data, dtype=np.float32)
    _ = np.asarray(tape.sim_init, dtype=np.float32)
    r_cpu = dlb.run_tape(tape, device="cpu")["out"]
    assert np.allclose(r_cpu[-4:], [1.5, 0.0, 3.0, 0.0])

    # P2-BUG-V2-13: __slots__ tape without __dict__
    class _SlotsTape:
        __slots__ = ("static_data", "sim_init", "sim_total", "mf_total", "out_total", "n_iter", "pre", "iter_cmds", "post")

        def __init__(self):
            self.static_data = np.array([1.0, 2.0], dtype=np.float32)
            self.sim_init = np.zeros(0, dtype=np.float32)
            self.sim_total = 0
            self.mf_total = 0
            self.out_total = 0
            self.n_iter = 0
            self.pre = []
            self.iter_cmds = []
            self.post = []

        def expand(self):
            return []

    st = _SlotsTape()
    arrs = dlb.tape_arrays(st)
    assert arrs[0].dtype == np.uint32 and arrs[0].size == 2


def test_p3_v2_04_05_12_13_14_15_dltape_3way_parity():
    # P3-BUG-V2-04: hazard_nll non-finite obs
    def b_haz(g):
        g.seal()
        z = g.data("z", (2, 4))
        obs = g.data("obs", (2, 2))
        g.finalize_data()
        return g.hazard_nll(z, obs)

    _run_dl_3way(
        b_haz,
        {
            "z": np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 2.0, -1.0, 0.5]], dtype=np.float32),
            "obs": np.array([[float("inf"), 1.0], [float("-inf"), 1.0]], dtype=np.float32),
        },
    )

    # P3-BUG-V2-05: conn_kl unclamped exp
    def b_kl(g):
        g.seal()
        m, lv = g.data("m", (1,)), g.data("lv", (1,))
        m0, lv0 = g.data("m0", (1,)), g.data("lv0", (1,))
        g.finalize_data()
        return g.conn_kl(m, lv, m0, lv0)

    _, c_kl = _run_dl_3way(
        b_kl,
        {"m": np.zeros(1, np.float32), "lv": np.array([70.0], np.float32), "m0": np.zeros(1, np.float32), "lv0": np.array([-70.0], np.float32)},
    )
    assert not np.isfinite(c_kl[0])

    # P3-BUG-V2-12: expected_rt T=0
    def b_ert(g):
        g.seal()
        h = g.data("h", (1, 0))
        g.finalize_data()
        return g.expected_rt(h, t0=2.5)

    _, c_e = _run_dl_3way(b_ert, {"h": np.zeros((1, 0), np.float32)})
    np.testing.assert_allclose(c_e, [2.5])

    # P3-BUG-V2-13: relu NaN propagation
    def b_relu(g):
        g.seal()
        x = g.data("x", (5,))
        g.finalize_data()
        return g.act(x, "relu")

    _, c_r = _run_dl_3way(b_relu, {"x": np.array([float("nan"), -1.0, 0.0, 2.0, float("inf")], np.float32)})
    assert math.isnan(float(c_r[0]))

    # P3-BUG-V2-14: softmax +Inf tie-split
    def b_smax(g):
        g.seal()
        x = g.data("x", (1, 3))
        g.finalize_data()
        return g.softmax(x)

    _, c_s = _run_dl_3way(b_smax, {"x": np.array([[float("inf"), float("inf"), 1.0]], np.float32)})
    np.testing.assert_allclose(c_s, [0.5, 0.5, 0.0])

    # P3-BUG-V2-15: reduce_sum backward with dy=+Inf
    def b_rsum(g):
        x = g.param("x", (2, 3), np.zeros((2, 3), np.float32))
        g.seal()
        dy = g.data("dy", (2,))
        g.finalize_data()
        s = g.reduce_sum(x, axis=1)
        loss = g.reduce_sum(g.mul(s, dy))
        g.backward(loss)
        return g._g(x)

    _, c_rs = _run_dl_3way(b_rsum, {"dy": np.array([float("inf"), 1.0], np.float32)})
    assert np.all(np.isinf(c_rs[:3]))


def test_p3_v3_46_47_48_and_custom_obsnoise_guard():
    # P3-BUG-V3-46: empty region in _pool_surface_to_regions (nt=1, ns=1, n_node=3, nm=1)
    from types import SimpleNamespace

    buf = np.array([[[[1.0], [2.0], [3.0]]]])
    pooled = history.BaseHistory._pool_surface_to_regions(
        SimpleNamespace(add_at=np.add.at), np.array([0, 0, 2]), 3, buf
    )
    np.testing.assert_allclose(pooled, [[[[1.5], [0.0], [3.0]]]])

    # P3-BUG-V3-47: PreSigmoidal(dynamic=True, globalT=False) n_modes=3
    ps = coupling.PreSigmoidal(dynamic=True, globalT=False, G=np.array([1.0]), H=np.array([1.0]), Q=np.array([1.0]), P=np.array([1.0]))
    ps.configure()
    x_j = np.zeros((2, 2, 2, 3))
    x_j[:, 0, :, :] = np.array([0.0, 0.5, 1.5])[None, None, :]
    x_i = np.ones((2, 2, 3))
    hist_fake = SimpleNamespace(
        es_weights=np.ones((2, 1, 2, 1)),
        query=lambda _step: (x_i, x_j),
    )
    coupled = ps(0, hist_fake)
    assert coupled.shape == (2, 2, 3)
    assert not np.allclose(coupled[:, :, 0], coupled[:, :, 2])

    # P3-BUG-V3-48: Bold(dt=10.0) clamps _interim_istep >= 1
    b = monitors.Bold(period=2000.0)
    b.dt = 10.0
    b.compute_hrf()
    assert b._interim_istep >= 1

    # Custom obsnoise.generate() override must not be silently dropped by native IR
    class _CustomNoise(noise.Additive):
        def generate(self, shape, lo=-1.0, hi=1.0):
            return np.zeros(shape)

    with pytest.raises(NotImplementedError, match="obsnoise=None"):
        _ir_lowering_monitors._lower_obsnoise(
            _CustomNoise(), n_voi=1, n_sensors=2, profile=ir.ScientificProfile.UnifiedV2
        )
