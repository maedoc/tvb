# -*- coding: utf-8 -*-
"""Regression suite covering Wave A/B fixes from bug-hunt passes 4, 5, and 6."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.analyzers import complexity
from tvb.analyzers.phase_synchrony import compute_gim_matrix
from tvb.analyzers.waves import detect_phase_waves
from tvb.datatypes import connectivity, equations, projections, sensors
from tvb.inference import calibration
from tvb.io.eeg import _parse_vhdr, read_brainvision, read_eeglab_set
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator as classic_sim
from tvb.simulator.backend.cpp import (
    _cpp,
    _ir_lowering_monitors,
    backend as cpp_backend_mod,
    dl,
    ir_adapters,
    session_cache,
)
from tvb.simulator.backend.cpp.dl import cpu as dl_cpu, ops as O
from tvb.simulator.backend.matlab_ref import MatlabRefBackend
from tvb.simulator.backend.numpy_ref import NumpyRefBackend
from tvb.simulator.bifurcation.prc import _normalize_orbit_time
from tvb.simulator.fit import FitParameter, FitProblem
from tvb.simulator.fit.linearized import lyapunov_fc
from tvb.simulator.fit.params import SigmoidBox
from tvb.simulator.fit.shooting import ShootingProblem
from tvb.simulator.mosaic import (
    IntraProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Subnetwork,
    coupling as mosaic_coupling,
)

ir = _cpp.ir
fit = _cpp.fit


def _pick_vulkan_device() -> str | None:
    for d in ir.available_sweep_devices():
        if str(d.id).startswith("vulkan") and bool(getattr(d, "is_hardware_gpu", False)):
            return str(d.id)
    return None


def _run_dl_3way(cmds, sim_init, *, mf_total=4, out_total=64, static=None):
    tp = dl.Tape()
    tp.iter_cmds = cmds
    tp.n_iter = 1
    tp.sim_init = np.asarray(sim_init, dtype=np.float32)
    tp.sim_total = max(1, tp.sim_init.size)
    tp.mf_total = mf_total
    tp.out_total = out_total
    if static is not None:
        tp.static = np.asarray(static, dtype=np.float32)
    r_cpu = np.asarray(dl.run_tape(tp, device="cpu")["out"], dtype=np.float32)
    arena_np = np.zeros(tp.sim_total, dtype=np.float64)
    arena_np[: tp.sim_init.size] = tp.sim_init.astype(np.float64)
    mf_np = np.zeros(max(1, mf_total), dtype=np.float64)
    out_np = np.zeros(max(1, out_total), dtype=np.float64)
    st_np = (
        np.asarray(tp.static, dtype=np.float64)
        if hasattr(tp, "static") and len(tp.static)
        else np.zeros(0, dtype=np.float64)
    )
    dl_cpu.run_cmds(tp.expand(), st_np, arena_np, mf_np, out_np)
    r_vk = None
    if _pick_vulkan_device() is not None:
        r_vk = np.asarray(dl.run_tape(tp, device="vulkan")["out"], dtype=np.float32)
    return r_cpu, out_np, r_vk


def _make_simple_net(
    *,
    model_name="Generic2dOscillator",
    n_node=3,
    dt=0.25,
    integrator=ir.IntegratorKind.Heun,
    params=None,
    weights=None,
    delays=None,
):
    sn = ir.make_subnet_spec_from_model(
        model_name=model_name,
        n_nodes=n_node,
        dt=dt,
        integrator=integrator,
        n_modes=1,
    )
    if params is not None:
        sn.params = np.asarray(params, dtype=np.float32)
    projs = []
    if weights is not None:
        w = np.asarray(weights, dtype=np.float32)
        d = np.asarray(delays if delays is not None else np.zeros_like(w), dtype=np.float32)
        rows, cols = np.nonzero(w != 0.0)
        indptr = np.zeros(n_node + 1, dtype=np.int32)
        for r in rows:
            indptr[r + 1] += 1
        indptr = np.cumsum(indptr, dtype=np.int32)
        idelays = np.round(d[rows, cols] / dt).astype(np.int32)
        p = ir.ProjectionSpec(
            src_subnet=0,
            tgt_subnet=0,
            weights=w[rows, cols].astype(np.float32),
            indices=cols.astype(np.int32),
            indptr=indptr,
            idelays=idelays,
            channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=0)],
            coupling_params=[0.3, 0.05],
        )
        projs.append(p)
    return ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=projs))


def _make_classic_sim(model=None, coupling_obj=None, mon=None, *, dt=0.25, length=10.0, weights=None, tract_lengths=None):
    if weights is None:
        weights = np.array([[0.0, 0.3], [0.2, 0.0]], dtype=np.float64)
    n = weights.shape[0]
    if tract_lengths is None:
        tract_lengths = np.zeros((n, n), dtype=np.float64)
    conn = connectivity.Connectivity(
        weights=weights,
        tract_lengths=tract_lengths,
        region_labels=np.array([f"r{i}" for i in range(n)]),
        centres=np.zeros((n, 3)),
        speed=np.array([np.inf if np.all(tract_lengths == 0.0) else 2.0]),
    )
    conn.configure()
    m = model if model is not None else models.Generic2dOscillator()
    m.configure()
    cp = coupling_obj if coupling_obj is not None else coupling.Linear(a=np.array([0.2]))
    cp.configure()
    mon_obj = mon if mon is not None else monitors.TemporalAverage(period=1.0)
    sim = classic_sim.Simulator(
        model=m,
        connectivity=conn,
        coupling=cp,
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon_obj,),
        simulation_length=length,
    ).configure()
    return sim


# ---------------------------------------------------------------------------
# P0: R456-BUG-V1-06
# ---------------------------------------------------------------------------


def test_p0_v1_06_expr_program_local_connectivity_cpu_and_vulkan():
    name = "Swarm456LcProbe"
    try:
        ir.unregister_custom_expr_model(name)
    except Exception:
        pass
    spec = ir.CustomExprModelSpec(
        name=name,
        svar_names=["x"],
        dfun_exprs=["-0.2 * x + 0.5 * lc0"],
        parm_names=[],
        cvar_names=["c0"],
        cvar_indices=[0],
        stvar_indices=[0],
        n_cvar=1,
        lc_names=["lc0"],
        n_lc_channels=1,
        local_coupling_sources=[
            ir.CustomExprLocalSource(kind=ir.LocalSourceKind.StateVar, svar_a=0)
        ],
    )
    mid = ir.register_custom_expr_model(spec)
    try:
        lc = ir.LocalCouplingSpec(
            weights=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            indices=np.array([1, 2, 3, 0], dtype=np.int32),
            indptr=np.array([0, 1, 2, 3, 4], dtype=np.int32),
            sources=[ir.LocalSourceTerm(ir.LocalSourceKind.StateVar, 0, -1)],
        )
        sn = ir.SubnetSpec(
            model_name=name,
            n_nodes=4,
            n_modes=1,
            dt=0.1,
            integrator=ir.IntegratorKind.Heun,
            params=np.zeros((0,), dtype=np.float32),
            local_coupling=lc,
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        mon = ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.1, voi_indices=[0])
        plan = ir.plan_monitors(net, [mon])
        x0 = np.array([[[1.0], [-0.5], [0.25], [0.8]]], dtype=np.float32)
        cfg = ir.SweepConfig()
        cfg.n_steps = 20
        cfg.n_sweep = 2
        cfg.initial_states = [np.repeat(x0[None, ...], 2, axis=0)]
        cfg.device = "cpu-openmp"
        y_cpu = np.asarray(ir.SweepRunner(net, plan, cfg).run().monitor_outputs[0][1])
        y_nolc = x0[0, 0, 0] * math.exp(-0.2 * 2.0)
        assert abs(float(y_cpu[0, -1, 0, 0, 0]) - y_nolc) > 0.05
        vk = _pick_vulkan_device()
        if vk is None:
            pytest.skip("No hardware Vulkan GPU available for V1-06 parity check")
        cfg.device = vk
        y_vk = np.asarray(ir.SweepRunner(net, plan, cfg).run().monitor_outputs[0][1])
        np.testing.assert_allclose(y_vk, y_cpu, rtol=1e-4, atol=1e-4)
    finally:
        ir.unregister_custom_expr_model(mid)


# ---------------------------------------------------------------------------
# Decision 2: R456-BUG-V1-26 & R456-BUG-V2-50
# ---------------------------------------------------------------------------


def test_decision2_subsample_anti_alias_full_stack_and_ad():
    istep = 4
    dt = 0.25
    expected_alpha = -math.expm1(-2.0 * math.pi / float(istep))

    # 1. C++ IR (CPU + Vulkan + exact EMA + AdjointRunner AD vs central FD)
    net = _make_simple_net(
        n_node=2,
        dt=dt,
        weights=[[0.0, 0.3], [-0.2, 0.0]],
        delays=[[0.0, 0.25], [0.25, 0.0]],
    )
    m_aa = ir.MonitorSpec(
        kind=ir.MonitorKind.SubSample,
        scope=ir.MonitorScope.Global,
        period=istep * dt,
        voi_indices=[0],
        anti_alias=True,
    )
    m_raw = ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=dt, voi_indices=[0])
    plan = ir.plan_monitors(net, [m_aa, m_raw])
    cm_aa = plan.monitors[0]
    assert cm_aa.anti_alias is True
    assert abs(cm_aa.aa_alpha - expected_alpha) < 1e-12

    x0 = np.array([[[0.4], [-0.3]], [[0.1], [0.2]]], dtype=np.float32)
    n_steps = 16
    cfg = ir.SweepConfig(n_steps=n_steps, n_sweep=2, initial_states=[np.repeat(x0[None, ...], 2, axis=0)])
    cfg.device = "cpu-openmp"
    r_cpu = ir.SweepRunner(net, plan, cfg).run()
    y_cpu = np.asarray(r_cpu.monitor_outputs[0][1])
    raw_cpu = np.asarray(r_cpu.monitor_outputs[1][1])
    s = raw_cpu[:, 0].astype(np.float64).copy()
    emitted = []
    for step in range(1, n_steps + 1):
        x = raw_cpu[:, step - 1].astype(np.float64)
        s = x.copy() if step == 1 else (1.0 - expected_alpha) * s + expected_alpha * x
        if step % istep == 0:
            emitted.append(s.copy())
    np.testing.assert_allclose(y_cpu, np.stack(emitted, axis=1), rtol=1e-5, atol=1e-5)

    vk = _pick_vulkan_device()
    if vk is not None:
        cfg.device = vk
        y_vk = np.asarray(ir.SweepRunner(net, plan, cfg).run().monitor_outputs[0][1])
        np.testing.assert_allclose(y_vk, y_cpu, rtol=1e-4, atol=1e-4)

    plan_aa = ir.plan_monitors(net, [m_aa])
    acfg = ir.AdjointConfig(n_steps=n_steps, segment_length=5, initial_states=[x0], collect_outputs=True)
    fwd = ir.AdjointRunner(net, plan_aa, acfg).forward()
    np.testing.assert_allclose(fwd.outputs[0][1], y_cpu[0], rtol=1e-5, atol=1e-5)
    cy = np.random.default_rng(7).normal(size=fwd.outputs[0][1].shape).astype(np.float32)
    adj = ir.run_adjoint(net, plan_aa, acfg, [], [cy])
    eps = 2e-3
    xp = x0.copy(); xp[0, 0, 0] += eps
    xm = x0.copy(); xm[0, 0, 0] -= eps
    lp = float(np.sum(ir.AdjointRunner(net, plan_aa, ir.AdjointConfig(n_steps=n_steps, initial_states=[xp])).forward().outputs[0][1].astype(np.float64) * cy))
    lm = float(np.sum(ir.AdjointRunner(net, plan_aa, ir.AdjointConfig(n_steps=n_steps, initial_states=[xm])).forward().outputs[0][1].astype(np.float64) * cy))
    np.testing.assert_allclose(float(adj.grad_initial_states[0][0, 0, 0]), (lp - lm) / (2.0 * eps), rtol=5e-3, atol=2e-3)

    # 2. session_cache invalidation + Python repeat-run _aa_state reset + numpy_ref + matlab_ref
    mon_off = monitors.SubSample(period=1.0, anti_alias=False)
    mon_on = monitors.SubSample(period=1.0, anti_alias=True)
    assert session_cache._monitors_signature([mon_off]) != session_cache._monitors_signature([mon_on])

    def _build_mosaic(aa: bool):
        m = models.SupHopf()
        m.configure()
        sn = Subnetwork(name="s0", model=m, scheme=integrators.HeunDeterministic(dt=dt), nnodes=2).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        ic = np.array([[[0.5], [-0.4]], [[0.2], [0.3]]], dtype=np.float32)
        sim = MosaicSimulator(
            nets=ns,
            monitors=[monitors.SubSample(period=1.0, anti_alias=aa)],
            simulation_length=8.0,
            backend="python",
        ).configure()
        return sim, ic

    sim_aa, ic_aa = _build_mosaic(True)
    sim_no, _ = _build_mosaic(False)
    out_py_1 = np.asarray(sim_aa.run(initial_conditions=[ic_aa])[0][1])
    out_py_2 = np.asarray(sim_aa.run(initial_conditions=[ic_aa])[0][1])
    out_no = np.asarray(sim_no.run(initial_conditions=[ic_aa])[0][1])
    assert np.max(np.abs(out_py_1 - out_no)) > 1e-2
    np.testing.assert_allclose(out_py_1, out_py_2, rtol=1e-12, atol=1e-12)

    nr_res = NumpyRefBackend().run(sim_aa, initial_conditions=[ic_aa])
    nr_y = np.asarray(nr_res[0][1])
    np.testing.assert_allclose(np.squeeze(nr_y), np.squeeze(out_py_1), rtol=1e-4, atol=1e-4)

    ml_script = MatlabRefBackend().emit(sim_aa, initial_conditions=[ic_aa])
    assert "_aa_init" in ml_script and "_aa_alpha" in ml_script


# ---------------------------------------------------------------------------
# Decision 3: R456-BUG-V3-20 & R456-BUG-V3-27
# ---------------------------------------------------------------------------


def _make_ar1(rng: np.random.Generator, shape: tuple[int, int], phi: float) -> np.ndarray:
    n_t, n_ch = shape
    x = rng.normal(size=shape)
    out = np.empty_like(x)
    out[0] = x[0]
    s = math.sqrt(1.0 - phi * phi)
    for t in range(1, n_t):
        out[t] = phi * out[t - 1] + s * x[t]
    return out


def test_decision3_pcist_null_rejection_nan_scale_and_evoked():
    rng = np.random.default_rng(1234)
    for shape, b_end, r_end in (((250, 68), 100, 225), ((800, 32), 280, 440)):
        base = np.arange(shape[0]) < b_end
        resp = (np.arange(shape[0]) >= b_end) & (np.arange(shape[0]) < r_end)
        wn = rng.normal(size=shape)
        ar = _make_ar1(rng, shape, 0.8)
        assert complexity.compute_pcist(wn, base, resp, max_var=0.99, min_snr=1.1) == 0.0
        assert complexity.compute_pcist(ar, base, resp, max_var=0.99, min_snr=1.1) == 0.0

    base = np.arange(120) < 40
    resp = (np.arange(120) >= 40) & (np.arange(120) < 80)
    ev = rng.normal(0.0, 0.01, size=(120, 6))
    t_r = np.linspace(0.0, 12.0, int(resp.sum()))
    ev[resp] += np.sin(t_r)[:, None] * np.linspace(0.5, 2.5, 6)[None, :]
    for m in range(1, 4):
        ev[resp, m] += np.cos((m + 1) * 1.7 * t_r)
    ref = complexity.compute_pcist(ev, base, resp)
    assert np.isfinite(ref) and ref > 10.0
    for scale in (1e-200, 1e-15, 1.0, 1e200):
        got = complexity.compute_pcist(ev * scale, base, resp)
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    ev_nan = ev.copy()
    ev_nan[5, 0] = np.nan
    ev_inf = ev.copy()
    ev_inf[5, 0] = np.inf
    assert math.isnan(complexity.compute_pcist(ev_nan, base, resp))
    assert math.isnan(complexity.compute_pcist(ev_inf, base, resp))


# ---------------------------------------------------------------------------
# Decision 4: R456-BUG-V1-15 & R456-BUG-V3-55
# ---------------------------------------------------------------------------


def test_decision4_bw_multimode_rejection_and_equations_parity():
    # V1-15: numpy_ref rejects BalloonWindkessel on n_modes > 1 (ReducedSetHindmarshRose)
    from tvb.simulator.backend.numpy_ref import lowering as nr_lowering

    m_rshr = models.ReducedSetHindmarshRose()
    m_rshr.configure()
    sn_rshr = Subnetwork(name="rshr", model=m_rshr, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    ns_rshr = NetworkSet(subnets=[sn_rshr], projections=[]).configure()
    bw_mon = monitors.BalloonWindkessel(period=20.0, drive_baseline=0.2, drive_scale=40.0)
    with pytest.raises(NotImplementedError, match="one source mode"):
        nr_lowering._lower_bw_monitor(bw_mon, 0.5, {}, n_src_voi=1, n_src_modes=3)
    sim_rshr = MosaicSimulator(nets=ns_rshr, monitors=[bw_mon], simulation_length=20.0).configure()
    with pytest.raises(NotImplementedError, match="one source mode"):
        NumpyRefBackend().emit(sim_rshr)

    # V3-55: MixtureOfGammas(l=2) integral == 1 - c = 0.6
    mg = equations.MixtureOfGammas(parameters={"a_1": 6.0, "a_2": 13.0, "l": 2.0, "c": 0.4})
    t = np.linspace(0.0, 40.0, 4001)
    area = float(np.trapezoid(mg.evaluate(t), t))
    np.testing.assert_allclose(area, 0.6, atol=1e-5)

    # V3-55: FirstOrderVolterra all 3 discriminant regimes + causal x < 0 + NaN
    xs = np.array([-2.0, -1e-6, 0.0, 0.5, 1.5, 3.0, np.nan])
    # Underdamped: 1/tau_f - 1/(4*tau_s^2) > 0
    fv_u = equations.FirstOrderVolterra(parameters={"tau_s": 0.8, "tau_f": 0.4, "k_1": 5.6, "V_0": 0.02})
    yu = fv_u.evaluate(xs)
    assert yu[0] == 0.0 and yu[1] == 0.0 and yu[2] == 0.0 and math.isnan(yu[-1])
    om = math.sqrt(1.0 / 0.4 - 1.0 / (4.0 * 0.8 ** 2))
    np.testing.assert_allclose(yu[4], (1.0 / 3.0) * math.exp(-0.5 * 1.5 / 0.8) * math.sin(om * 1.5) / om, rtol=1e-12)
    # Critically damped: 1/tau_f == 1/(4*tau_s^2)
    fv_c = equations.FirstOrderVolterra(parameters={"tau_s": 0.5, "tau_f": 1.0, "k_1": 5.6, "V_0": 0.02})
    yc = fv_c.evaluate(xs)
    assert yc[0] == 0.0 and math.isnan(yc[-1])
    np.testing.assert_allclose(yc[4], (1.0 / 3.0) * math.exp(-0.5 * 1.5 / 0.5) * 1.5, rtol=1e-12)
    # Overdamped: 1/tau_f < 1/(4*tau_s^2)
    fv_o = equations.FirstOrderVolterra(parameters={"tau_s": 0.5, "tau_f": 2.0, "k_1": 5.6, "V_0": 0.02})
    yo = fv_o.evaluate(xs)
    assert yo[0] == 0.0 and math.isnan(yo[-1])
    beta = math.sqrt(1.0 / (4.0 * 0.5 ** 2) - 1.0 / 2.0)
    np.testing.assert_allclose(yo[4], (1.0 / 3.0) * math.exp(-0.5 * 1.5 / 0.5) * math.sinh(beta * 1.5) / beta, rtol=1e-12)
    assert fv_u.evaluate(-1.0) == 0.0


# ---------------------------------------------------------------------------
# Wave A (V1-01..05, 07..14, 16..25, 27)
# ---------------------------------------------------------------------------


def test_v1_01_02_17_18_19_ir_and_ad_contracts():
    # V1-01: partial-tail midpoint timestamp without +0.5*dt shift
    net = _make_simple_net(n_node=2, dt=0.25)
    m = ir.MonitorSpec(
        kind=ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Global,
        period=1.0,
        voi_indices=[0],
        sample_mode=ir.SampleMode.WindowAverage,
        flush_partial_tail=True,
        mosaic_legacy_timestamps=False,
    )
    r = ir.IrRunner(net, ir.plan_monitors(net, [m]))
    r.set_initial_state(0, np.zeros((2, 2, 1), dtype=np.float32))
    [(t, _)] = r.run(6)
    np.testing.assert_allclose(t, [0.5, 1.25], atol=1e-6)

    # V1-02: ZerlautAdaptationSecondOrder NaN state propagates through eval_model_jacobian
    z2_params = ir_adapters._pack_model_params(models.ZerlautAdaptationSecondOrder(), 1).astype(np.float32)
    j = np.asarray(
        ir.eval_model_jacobian(
            "ZerlautAdaptationSecondOrder",
            np.array([[np.nan], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32),
            params=z2_params,
            dtype="float64",
        )["J_x"]
    )
    assert np.any(np.isnan(j[0]))

    # V1-17: t_ms forwarded through jacobian/jvp/vjp
    t_name = "Swarm456TimeProbe"
    # V1-18: tvb_ad_pow fwd-AD vs eval_vjp for b <= 0 with integer exponent
    p_name = "Swarm456PowProbe"
    # V1-19: Op::Clip tie-break & NaN precedence
    c_name = "Swarm456ClipProbe"
    for nm in (t_name, p_name, c_name):
        try:
            ir.unregister_custom_expr_model(nm)
        except Exception:
            pass
    mids = [
        ir.register_custom_expr_model(
            ir.CustomExprModelSpec(
                name=t_name, svar_names=["x"], dfun_exprs=["sin(t) * x"], parm_names=[],
                cvar_names=["c0"], cvar_indices=[0], stvar_indices=[0], n_cvar=1,
            )
        ),
        ir.register_custom_expr_model(
            ir.CustomExprModelSpec(
                name=p_name, svar_names=["x"], dfun_exprs=["x**3 + x**2"], parm_names=[],
                cvar_names=["c0"], cvar_indices=[0], stvar_indices=[0], n_cvar=1,
            )
        ),
        ir.register_custom_expr_model(
            ir.CustomExprModelSpec(
                name=c_name, svar_names=["x"], dfun_exprs=["clip(x, 1.0, 1.0)"], parm_names=[],
                cvar_names=["c0"], cvar_indices=[0], stvar_indices=[0], n_cvar=1,
            )
        ),
    ]
    try:
        x1 = np.array([[1.0]], dtype=np.float64)
        j0 = float(np.asarray(ir.eval_model_jacobian(t_name, x1, dtype="float64", t_ms=0.0)["J_x"]).ravel()[0])
        j1 = float(np.asarray(ir.eval_model_jacobian(t_name, x1, dtype="float64", t_ms=math.pi / 2.0)["J_x"]).ravel()[0])
        vjp1 = float(np.asarray(ir.eval_model_vjp(t_name, x1, adj_dx=x1, t_ms=math.pi / 2.0)["adj_x"]).ravel()[0])
        jvp1 = float(np.asarray(ir.eval_model_jvp(t_name, x1, tx=x1, dtype="float64", t_ms=math.pi / 2.0)[1]).ravel()[0])
        np.testing.assert_allclose([j0, j1, jvp1, vjp1], [0.0, 1.0, 1.0, 1.0], atol=1e-12)

        xm2 = np.array([[-2.0]], dtype=np.float64)
        jvp_p = float(np.asarray(ir.eval_model_jvp(p_name, xm2, tx=x1, dtype="float64")[1]).ravel()[0])
        vjp_p = float(np.asarray(ir.eval_model_vjp(p_name, xm2, adj_dx=x1)["adj_x"]).ravel()[0])
        # d/dx (x^3 + x^2) at x=-2 is 12 - 4 = 8
        np.testing.assert_allclose([jvp_p, vjp_p], [8.0, 8.0], atol=1e-10)

        jvp_c = float(np.asarray(ir.eval_model_jvp(c_name, x1, tx=x1, dtype="float64")[1]).ravel()[0])
        vjp_c = float(np.asarray(ir.eval_model_vjp(c_name, x1, adj_dx=x1)["adj_x"]).ravel()[0])
        # expr_vm defines Op::Clip with lo >= hi as returning hi, so d/dx is strictly 0.0
        np.testing.assert_allclose([jvp_c, vjp_c], [0.0, 0.0], atol=1e-12)
    finally:
        for mid in mids:
            ir.unregister_custom_expr_model(mid)


def test_v1_03_04_05_v2_29_31_cpp_features_scaling_and_nan():
    ts_tiny = np.array([np.sin(np.linspace(0, 10 * np.pi, 256)), np.cos(np.linspace(0, 10 * np.pi, 256))]) * 1e-18
    coh = np.asarray(_cpp.compute_features(ts_tiny, ["spectral_coherence"], fs=100.0)["spectral_coherence"])
    assert np.all(np.isfinite(coh)) and 0.0 < float(np.max(coh)) <= 1.0 + 1e-12

    ent = np.asarray(_cpp.compute_features(np.full((2, 64), 3.0), ["entropy"], fs=100.0)["entropy"])
    assert np.all(ent == 0.0)

    mom = np.asarray(_cpp.compute_features(np.full((1, 16), np.nan), ["moments"], fs=100.0, order=3)["moments"])
    assert np.all(np.isnan(mom))

    t = np.linspace(0, 8 * np.pi, 128)
    fc = np.asarray(_cpp.compute_features(np.stack([np.sin(t), np.sin(t + 0.3), np.cos(t)]) * 1e-160, ["fc_tril"], fs=100.0)["fc_tril"])
    assert np.all(np.isfinite(fc)) and abs(float(fc[0]) - math.cos(0.3)) < 1e-3

    kur = np.asarray(_cpp.compute_features(np.stack([np.sin(t), np.sin(t + 0.1)]) * 1e-10, ["kuramoto"], fs=100.0)["kuramoto_sync"])
    assert np.all(np.isfinite(kur)) and float(kur[0, 0]) > 0.5


def test_v1_07_08_09_10_11_12_13_20_21_dltape_3way():
    # V1-07: PID_RL_LIK +inf ties
    B, A = 4, 4
    logits = np.array(
        [[np.inf, -1.0, np.inf, 0.0], [np.inf, -1.0, np.inf, 0.0], [np.inf, 1.0, 2.0, 3.0], [-np.inf] * 4],
        dtype=np.float32,
    )
    act = np.array([[1.0, 1.0], [0.0, 1.0], [3.0, -1.0], [2.0, 1.0]], dtype=np.float32)
    init = np.zeros(B * A + B * 2 + B, dtype=np.float32)
    init[: B * A] = logits.ravel()
    init[B * A : B * A + B * 2] = act.ravel()
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_RL_LIK, [0, 0, B * A, B * A + B * 2, 0, B, A, O.fbits(0.01), O.fbits(1.0)], B),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, B * A + B * 2, 0, 0, B], B)],
        init, out_total=B,
    )
    assert np.isposinf(c[0]) and np.isposinf(n[0]) and np.isneginf(c[2]) and np.isneginf(n[2])
    if v is not None:
        assert np.isposinf(v[0]) and np.isneginf(v[2])
        np.testing.assert_allclose(v[[1, 3]], c[[1, 3]], rtol=1e-5, atol=1e-5)

    # V1-08: PID_FOVEA_POLAR alpha_r=100
    C, H, W, nr, ny = 1, 16, 16, 10, 8
    img = np.random.default_rng(123).normal(size=(C * H * W,)).astype(np.float32)
    out_sz = C * nr * ny
    init_f = np.zeros(img.size + 2 + out_sz, dtype=np.float32)
    init_f[: img.size] = img
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_FOVEA_POLAR, [0, 0, img.size, img.size + 2, 0, 1, C, H, W, nr | (ny << 16), O.fbits(1.0), O.fbits(100.0)], out_sz),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, img.size + 2, 0, 0, out_sz], out_sz)],
        init_f, out_total=out_sz,
    )
    assert np.all(np.isfinite(c)) and np.all(np.isfinite(n))
    np.testing.assert_allclose(c, n, rtol=1e-4, atol=1e-4)
    if v is not None:
        np.testing.assert_allclose(v, c, rtol=1e-4, atol=1e-4)
        assert float(np.max(np.abs(v[(nr - 1) * ny :]))) > 0.0

    # V1-09: PID_EXPECTED_RT large z (normal f32 + subnormal z=100)
    zs = np.array([[15.0, 15.0], [20.0, 20.0], [30.0, 30.0], [85.0, 85.0], [100.0, 100.0]], dtype=np.float32)
    s1 = 1.0 / (1.0 + np.exp(zs[:, 0].astype(np.float64)))
    ref = s1 + s1 * s1
    init_rt = np.zeros(15, dtype=np.float32); init_rt[:10] = zs.ravel()
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_EXPECTED_RT, [0, 0, 10, O.NO_BIAS, 5, 2, O.fbits(0.0), O.fbits(1.0)], 5),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 10, 0, 0, 5], 5)],
        init_rt, out_total=5,
    )
    np.testing.assert_allclose(n, ref, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(c[:4], ref[:4], rtol=1e-5, atol=0.0)
    if v is not None:
        np.testing.assert_allclose(v[:4], ref[:4], rtol=1e-4, atol=0.0)
        assert np.isfinite(v[4]) and v[4] >= 0.0

    # V1-10: _op_hazard_nll B=0 / T=0 leaves buffer untouched
    arena = np.full(16, 42.0, dtype=np.float64)
    dl_cpu._op_hazard_nll([0, 0, 0, 8, 0, 0, 4, O.fbits(1.0)], np.zeros(0), arena, np.zeros(0), np.zeros(0), np.float64)
    dl_cpu._op_hazard_nll([0, 0, 0, 8, 0, 2, 0, O.fbits(1.0)], np.zeros(0), arena, np.zeros(0), np.zeros(0), np.float64)
    assert np.all(arena == 42.0)

    # V1-11: PID_CONN_KL small |lv - lv0|
    ds = np.array([1e-4, -1e-4, 1e-6, -1e-6], dtype=np.float32)
    ref_kl = 0.5 * (np.expm1(ds.astype(np.float64)) - ds.astype(np.float64))
    init_kl = np.zeros(20, dtype=np.float32); init_kl[4:8] = ds
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_CONN_KL, [0, 0, 4, 8, 12, 16, O.NO_BIAS, O.NO_BIAS, 4, O.fbits(1.0)], 4),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 16, 0, 0, 4], 4)],
        init_kl, out_total=4,
    )
    np.testing.assert_allclose(n, ref_kl, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(c, ref_kl, rtol=1e-4, atol=0.0)
    if v is not None:
        np.testing.assert_allclose(v, ref_kl, rtol=1e-4, atol=0.0)

    # V1-12: _op_maxpool2d_2x2 backward on nan/inf/OOB indices
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ap = np.zeros(64, dtype=np.float64)
        ap[16:20] = [1.0, 2.0, 3.0, 4.0]
        ap[20:24] = [np.nan, np.inf, 1e30, 3.6]
        dl_cpu._op_maxpool2d_2x2([1, 0, 16, 20, 1, 4, 4], np.zeros(0), ap, np.zeros(0), np.zeros(0), np.float64)
        assert np.all(ap[:16] == 0.0)

    # V1-13: PID_BIN B_SUB alpha=0.0 with inf/-inf/nan
    init_sub = np.array([1.0, 2.0, 3.0, np.inf, -np.inf, np.nan, 0.0, 0.0, 0.0], dtype=np.float32)
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_BIN, [0, 3, 6, 3, O.B_SUB, 3, O.fbits(0.0), 3], 3),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 6, 0, 0, 3], 3)],
        init_sub, out_total=3,
    )
    np.testing.assert_array_equal(c, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(n, [1.0, 2.0, 3.0])
    if v is not None:
        np.testing.assert_array_equal(v, [1.0, 2.0, 3.0])

    # V1-20: PID_BOLD_STEP f=v=1e20
    init_b = np.array([0.0, 0.0, 1e20, 1e20, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_BOLD_STEP, [0, 0, 5, 0, 1, O.fbits(0.05), O.fbits(0.65), O.fbits(0.41), O.fbits(0.98), O.fbits(0.32), O.fbits(0.4), O.fbits(0.04)], 1),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 5, 0, 0, 5], 5)],
        init_b, out_total=5,
    )
    assert np.all(np.isfinite(c)) and np.all(np.isfinite(n))
    np.testing.assert_allclose(c, n, rtol=1e-4, atol=1e-4)
    if v is not None:
        np.testing.assert_allclose(v, c, rtol=1e-4, atol=1e-4)

    # V1-21: PID_BIN B_GELU_BWD for |x| > 1.84467e19
    xs_g = np.array([-1e20, -1.9e19, 0.0, 1.9e19, 1e20, np.inf, -np.inf, np.nan], dtype=np.float32)
    init_g = np.zeros(24, dtype=np.float32); init_g[:8] = 1.0; init_g[8:16] = xs_g
    c, n, v = _run_dl_3way(
        [O.Cmd(O.PID_BIN, [0, 8, 16, 8, O.B_GELU_BWD, 8, O.fbits(1.0), 8], 8),
         O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 16, 0, 0, 8], 8)],
        init_g, out_total=8,
    )
    exp_g = np.array([0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(c[:7], exp_g, atol=1e-6)
    np.testing.assert_allclose(n[:7], exp_g, atol=1e-6)
    assert math.isnan(float(c[7])) and math.isnan(float(n[7]))
    if v is not None:
        np.testing.assert_allclose(v[:7], exp_g, atol=1e-6)
        assert math.isnan(float(v[7]))


def test_v1_14_16_22_23_24_25_27():
    # V1-14: tvb_pow_f guards inf exponents and bases (executed on CPU + Vulkan)
    pw_name = "Swarm456PowInf"
    try:
        ir.unregister_custom_expr_model(pw_name)
    except Exception:
        pass
    pw_mid = ir.register_custom_expr_model(
        ir.CustomExprModelSpec(
            name=pw_name, svar_names=["x", "y", "z"], dfun_exprs=["0.0", "0.0", "x**y"],
            parm_names=[], cvar_names=["c0"], cvar_indices=[0], stvar_indices=[0], n_cvar=1,
        )
    )
    try:
        pairs = [
            (2.0, np.inf, np.inf),
            (2.0, -np.inf, 0.0),
            (0.5, np.inf, 0.0),
            (0.5, -np.inf, np.inf),
            (1.0, np.inf, 1.0),
            (-1.0, np.inf, 1.0),
            (-np.inf, 3.0, -np.inf),
            (-np.inf, 2.0, np.inf),
            (-np.inf, -3.0, 0.0),
        ]
        n_pw = len(pairs)
        sn_pw = ir.SubnetSpec(
            model_name=pw_name, n_nodes=n_pw, n_modes=1, dt=1.0,
            integrator=ir.IntegratorKind.Euler, params=np.zeros((0,), dtype=np.float32),
        )
        net_pw = ir.compile_network(ir.NetworkSpec(subnets=[sn_pw], projections=[]))
        plan_pw = ir.plan_monitors(net_pw, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=1.0, voi_indices=[2])])
        x_pw = np.zeros((3, n_pw, 1), dtype=np.float32)
        for i, (bv, ev, _) in enumerate(pairs):
            x_pw[0, i, 0] = bv
            x_pw[1, i, 0] = ev
        exp_pw = np.array([e_v for _, _, e_v in pairs], dtype=np.float32)
        scfg_pw = ir.SweepConfig(n_steps=1, n_sweep=1, initial_states=[x_pw[None, ...]])
        scfg_pw.device = "cpu-openmp"
        y_pw_cpu = np.asarray(ir.SweepRunner(net_pw, plan_pw, scfg_pw).run().monitor_outputs[0][1])[0, 0, 0, :, 0]
        np.testing.assert_array_equal(y_pw_cpu + 0.0, exp_pw + 0.0)
        vk_pw = _pick_vulkan_device()
        if vk_pw is not None:
            scfg_pw.device = vk_pw
            y_pw_vk = np.asarray(ir.SweepRunner(net_pw, plan_pw, scfg_pw).run().monitor_outputs[0][1])[0, 0, 0, :, 0]
            np.testing.assert_array_equal(y_pw_vk + 0.0, exp_pw + 0.0)
    finally:
        ir.unregister_custom_expr_model(pw_mid)

    # V1-16: AdjointRunner ProjectionMon partial-tail flush forward & reverse AD vs central FD
    x0 = np.array([[[0.3], [-0.2], [0.5]], [[-0.1], [0.4], [-0.25]]], dtype=np.float32)
    net = _make_simple_net(
        n_node=3, dt=0.25,
        weights=[[0.0, 0.3, -0.1], [0.2, 0.0, 0.25], [-0.15, 0.2, 0.0]],
        delays=[[0.0, 0.5, 0.25], [0.25, 0.0, 0.5], [0.5, 0.25, 0.0]],
    )
    gain = np.array([[1.0, -0.5, 0.25], [-0.2, 0.8, 0.6]], dtype=np.float32)
    obs = ir.NoiseSpec()
    obs.kind = ir.NoiseKind.Multiplicative
    obs.rng_kind = ir.RngKind.Philox4x32
    obs.seed = 99
    obs.ntau = 1.0
    obs.nsig = np.array([0.02], dtype=np.float32)
    obs.mul_equation = ir.EquationSpec(kind=ir.EquationKind.Linear, params=[0.8, 0.2])
    m = ir.MonitorSpec(
        kind=ir.MonitorKind.EEG, scope=ir.MonitorScope.Global, period=0.75, voi_indices=[0],
        sample_mode=ir.SampleMode.WindowAverage, mode_reduction=ir.ModeReduction.Sum,
        gain=gain.ravel(), n_sensors=2, ref_vec=np.array([0.5, 0.5], dtype=np.float32),
        obsnoise=obs, flush_partial_tail=True,
    )
    plan = ir.plan_monitors(net, [m])
    ir_r = ir.IrRunner(net, plan); ir_r.set_initial_state(0, x0)
    ir_out = ir_r.run(11)
    cfg = ir.AdjointConfig(n_steps=11, segment_length=4, initial_states=[x0], collect_outputs=True)
    fwd = ir.AdjointRunner(net, plan, cfg).forward()
    np.testing.assert_allclose(fwd.outputs[0][0], ir_out[0][0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fwd.outputs[0][1], ir_out[0][1], rtol=1e-5, atol=1e-5)
    y = fwd.outputs[0][1]
    assert y.shape[0] == 4
    cy = np.zeros_like(y, dtype=np.float32); cy[-1] = np.array([[[1.5], [-0.75]]], dtype=np.float32)
    res = ir.run_adjoint(net, plan, cfg, [], [cy])
    eps = 2e-3
    xp = x0.copy(); xp[0, 1, 0] += eps
    xm = x0.copy(); xm[0, 1, 0] -= eps
    lp = float(np.sum(ir.AdjointRunner(net, plan, ir.AdjointConfig(n_steps=11, initial_states=[xp])).forward().outputs[0][1].astype(np.float64) * cy))
    lm = float(np.sum(ir.AdjointRunner(net, plan, ir.AdjointConfig(n_steps=11, initial_states=[xm])).forward().outputs[0][1].astype(np.float64) * cy))
    np.testing.assert_allclose(float(res.grad_initial_states[0][0, 1, 0]), (lp - lm) / (2.0 * eps), rtol=5e-3, atol=2e-3)

    # V1-22: SigmoidBox overflowing span rejected in both C++ and Python
    bspec = fit.BijectorSpec(); bspec.kind = fit.BijectorKind.SigmoidBox; bspec.lo = -1e308; bspec.hi = 1e308
    with pytest.raises(ValueError):
        fit.bijector_forward([bspec], np.array([0.0], dtype=np.float64))
    with pytest.raises(ValueError):
        SigmoidBox(lo=-1e308, hi=1e308)

    # V1-24: slim f32 WGSL Op::Ne/And/Or/Where on NaN
    nb_name = "Swarm456NanBool"
    try:
        ir.unregister_custom_expr_model(nb_name)
    except Exception:
        pass
    mid = ir.register_custom_expr_model(
        ir.CustomExprModelSpec(
            name=nb_name, svar_names=["x", "y0", "y1", "y2", "y3"],
            dfun_exprs=["0.0", "where(x, 1.0, 2.0)", "where(x != x, 1.0, 2.0)", "where(x and 1.0, 1.0, 2.0)", "where(x or 0.0, 1.0, 2.0)"],
            parm_names=[], cvar_names=["c0"], cvar_indices=[0], stvar_indices=[0], n_cvar=1,
        )
    )
    try:
        sn = ir.SubnetSpec(model_name=nb_name, n_nodes=1, n_modes=1, dt=1.0, integrator=ir.IntegratorKind.Euler, params=np.zeros((0,), dtype=np.float32))
        net_b = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        plan_b = ir.plan_monitors(net_b, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=1.0, voi_indices=[1, 2, 3, 4])])
        x_nan = np.array([[[np.nan], [0.0], [0.0], [0.0], [0.0]]], dtype=np.float32)
        scfg = ir.SweepConfig(n_steps=1, n_sweep=1, initial_states=[x_nan[None, ...]])
        scfg.device = "cpu-openmp"
        np.testing.assert_array_equal(np.asarray(ir.SweepRunner(net_b, plan_b, scfg).run().monitor_outputs[0][1])[0, 0, :, 0, 0], [1.0, 1.0, 1.0, 1.0])
        vk = _pick_vulkan_device()
        if vk is not None:
            scfg.device = vk
            np.testing.assert_array_equal(np.asarray(ir.SweepRunner(net_b, plan_b, scfg).run().monitor_outputs[0][1])[0, 0, :, 0, 0], [1.0, 1.0, 1.0, 1.0])
    finally:
        ir.unregister_custom_expr_model(mid)

    # V1-25: webgpu_runner validate_sweep_batch_payload rejects out-of-range pc slots
    from tvb.simulator.backend.cpp import webgpu_runner
    bad_meta = np.array([0, 1, 2, 0, 0, 1, 0, 0], dtype=np.uint32)
    bad_pc = np.zeros(2 * 16, dtype=np.uint32)
    with pytest.raises(ValueError, match="slot"):
        webgpu_runner.validate_sweep_batch_payload(
            ubo_bytes=np.zeros(32, dtype=np.uint32),
            static_words=np.zeros(0, dtype=np.uint32),
            sim_init_words=np.zeros(0, dtype=np.uint32),
            mf_init_words=np.zeros(0, dtype=np.uint32),
            sim_total_words=1,
            mf_total_words=1,
            out_total_words=1,
            flags_total_words=1,
            b_stride=1,
            used_pids_mask=0,
            need_hybrid_host_mf_readback=False,
            chunks=[(bad_meta, bad_pc)],
        )
    ok_meta = np.array([0, 1, 1, 0, 0, 1, 0, 0], dtype=np.uint32)
    ok_payload = webgpu_runner.validate_sweep_batch_payload(
        ubo_bytes=np.zeros(32, dtype=np.uint32),
        static_words=np.zeros(0, dtype=np.uint32),
        sim_init_words=np.zeros(0, dtype=np.uint32),
        mf_init_words=np.zeros(0, dtype=np.uint32),
        sim_total_words=1,
        mf_total_words=1,
        out_total_words=1,
        flags_total_words=1,
        b_stride=1,
        used_pids_mask=0,
        need_hybrid_host_mf_readback=False,
        chunks=[(ok_meta, bad_pc)],
    )
    assert ok_payload["max_pc_slots"] >= 2

    # V1-27: apply_balloon_windkessel_batch accepts >f4 and >f8
    for dt_str in (">f4", ">f8"):
        _, b = _cpp.apply_balloon_windkessel_batch(np.zeros((10, 2), dtype=dt_str), dt_ms=1.0)
        assert b.shape == (10, 2) and np.all(np.isfinite(b))


# ---------------------------------------------------------------------------
# Wave B Engine/API (V2-01..04, 10, 18, 19, 27, 49 & V3-01..04, 07, 17, 18, 22, 24, 38, 44..48)
# ---------------------------------------------------------------------------


def test_v2_01_02_03_session_cache_signatures():
    # V2-01: state_variable_boundaries / clamped_state_variable_*
    m = models.Generic2dOscillator(); m.configure()
    m.state_variable_boundaries = {"V": np.array([-2.0, 2.0])}
    sn = Subnetwork(name="s", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2).configure()
    s1 = session_cache._subnet_struct_and_params(sn, {}, {})
    sn.scheme.state_variable_boundaries[0, 1] = 3.0
    s2 = session_cache._subnet_struct_and_params(sn, {}, {})
    assert s1 != s2

    # V2-02: colored OU noise._eta
    m_n = models.Generic2dOscillator(); m_n.configure()
    sn_n = Subnetwork(
        name="s_n",
        model=m_n,
        scheme=integrators.HeunStochastic(dt=0.25, noise=noise.Additive(ntau=2.0, nsig=np.array([0.1]))),
        nnodes=2,
    ).configure()
    sn_n.scheme.noise._eta = np.array([[[0.1], [0.2]]])
    k1 = session_cache._subnet_struct_and_params(sn_n, {}, {})
    sn_n.scheme.noise._eta = np.array([[[0.5], [-0.2]]])
    k2 = session_cache._subnet_struct_and_params(sn_n, {}, {})
    assert k1 != k2

    # V2-03: EEG _ref_vec, _ref_vec_mask, projection, sensor geometry
    sens = sensors.SensorsEEG(labels=np.array(["A", "B"]), locations=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    eeg = monitors.EEG(period=1.0, sensors=sens, projection=projections.ProjectionSurfaceEEG(projection_data=np.eye(2)))
    sig0 = session_cache._monitors_signature([eeg])
    eeg._ref_vec = np.array([0.5, 0.5])
    sig1 = session_cache._monitors_signature([eeg])
    eeg.sensors.locations[0, 0] = 0.25
    sig2 = session_cache._monitors_signature([eeg])
    assert sig0 != sig1 and sig1 != sig2


def test_v2_04_bold_hrf_length_preserved_across_dt():
    for dt in (1.0, 4.0, 6.0, 10.0):
        b = monitors.Bold(period=2000.0)
        b.dt = dt
        b.compute_hrf()
        step_s = b._interim_istep * dt * 1e-3
        assert abs(float(b._stock_time[-1]) - b.hrf_length * 1e-3) <= step_s + 1e-6
        ker, _ = _ir_lowering_monitors._extract_bold_hrf_kernel(b, dt)
        assert np.asarray(ker).size == b._stock_steps


def test_v2_10_kionex_nonfinite_propagation_cpu_and_vulkan():
    root = Path(__file__).resolve().parents[5]
    wgsl_k = (root / "cpp" / "src" / "shaders_sweep" / "models_gen" / "model_115_KIonEx.wgsl").read_text(encoding="utf-8")
    assert "((v_a) - (v_a))) == (0.0)" in wgsl_k or "(v_a - v_a) == 0.0" in wgsl_k

    m = models.KIonEx(); m.configure()
    sv = np.array([[[1.0]], [[0.1]], [[0.2]], [[-np.inf]], [[0.0]]], dtype=np.float64)
    c = np.zeros((1, 1, 1), dtype=np.float64)
    assert np.all(np.isnan(m.dfun(sv, c)[[1, 3]]))

    sn = ir.make_subnet_spec_from_model(model_name="KIonEx", n_nodes=1, dt=0.1, integrator=ir.IntegratorKind.Euler, n_modes=1)
    sn.params = ir_adapters._pack_model_params(m, 1).astype(np.float32)
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.1, voi_indices=[0])])
    x0 = sv.astype(np.float32)
    cfg = ir.SweepConfig(n_steps=2, n_sweep=1, initial_states=[x0[None, ...]])
    cfg.device = "cpu-openmp"
    y_cpu = np.asarray(ir.SweepRunner(net, plan, cfg).run().monitor_outputs[0][1])
    assert np.isnan(float(y_cpu[0, 1, 0, 0, 0]))
    vk = _pick_vulkan_device()
    if vk is not None:
        cfg.device = vk
        y_vk = np.asarray(ir.SweepRunner(net, plan, cfg).run().monitor_outputs[0][1])
        assert np.isnan(float(y_vk[0, 1, 0, 0, 0]))


def test_v2_18_19_presigmoidal_parity():
    from tvb.simulator.backend.cpp._ir_lowering_network import run_classic_simulator

    # V2-18: static PreSigmoidal(dynamic=False) Python == numpy_ref == C++ IR
    w = np.array([[0.0, 0.4], [0.2, 0.0]], dtype=np.float64)
    ic = np.array([[[0.5], [-0.2]], [[0.1], [0.3]]], dtype=np.float32)
    m = models.Generic2dOscillator(); m.configure()
    cp_stat = coupling.PreSigmoidal(dynamic=False, globalT=True, H=np.array([1.0]), Q=np.array([0.0]), G=np.array([1.0]))
    sim_s = _make_classic_sim(model=m, coupling_obj=cp_stat, mon=monitors.Raw(), dt=0.25, length=2.0, weights=w)
    def _init_sim_ic(sim, arr):
        sim.current_state[...] = arr.astype(np.float64)
        sim.history.buffer[...] = arr[sim.model.cvar].astype(np.float64)[None, ...]

    _init_sim_ic(sim_s, ic)
    y_nr = np.asarray(NumpyRefBackend().run(sim_s, initial_conditions=[ic])[0][1])
    _init_sim_ic(sim_s, ic)
    y_cpp = np.asarray(run_classic_simulator(sim_s, simulation_length=2.0)[0][1])
    _init_sim_ic(sim_s, ic)
    y_py = np.asarray(sim_s.run(simulation_length=2.0)[0][1])
    np.testing.assert_allclose(np.squeeze(y_nr), np.squeeze(y_py), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.squeeze(y_cpp), np.squeeze(y_py), rtol=1e-4, atol=1e-4)

    # V2-19: dynamic PreSigmoidal(dynamic=True, globalT=True) zero-masking & nonzero diag
    ic_wc = np.array([[[0.5], [0.2]], [[0.1], [0.3]]], dtype=np.float32)
    for w_mat in (np.array([[0.0, 0.4], [0.2, 0.0]]), np.array([[0.3, 0.4], [0.2, 0.5]])):
        cp_dyn = coupling.PreSigmoidal(
            dynamic=True, globalT=True, H=np.array([1.0]), Q=np.array([0.2]), G=np.array([1.5]), P=np.array([0.5])
        )
        m2 = models.WilsonCowan(); m2.configure()
        sim_d = _make_classic_sim(model=m2, coupling_obj=cp_dyn, mon=monitors.Raw(), dt=0.25, length=2.0, weights=w_mat)
        _init_sim_ic(sim_d, ic_wc)
        yd_nr = np.asarray(NumpyRefBackend().run(sim_d, initial_conditions=[ic_wc])[0][1])
        _init_sim_ic(sim_d, ic_wc)
        yd_cpp = np.asarray(run_classic_simulator(sim_d, simulation_length=2.0)[0][1])
        _init_sim_ic(sim_d, ic_wc)
        yd_py = np.asarray(sim_d.run(simulation_length=2.0)[0][1])
        np.testing.assert_allclose(np.squeeze(yd_nr), np.squeeze(yd_py), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.squeeze(yd_cpp), np.squeeze(yd_py), rtol=1e-4, atol=1e-4)


def test_v2_27_mosaic_snapshot_restore_continue_delayed():
    w = np.array([[0.0, 0.4], [0.3, 0.0]], dtype=np.float64)
    l = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    for backend in ("python", "cpp"):
        ic = np.array([[[0.2], [0.35]]], dtype=np.float32)
        def _mk(sim_len=8.0):
            m = models.ReducedWongWang(); m.configure()
            proj = IntraProjection(
                weights=sp.csr_matrix(w), lengths=sp.csr_matrix(l), cv=2.0, dt=0.5,
                cfun=mosaic_coupling.Linear(a=np.array([0.3])), source_cvar=np.r_[0], target_cvar=np.r_[0],
            )
            sn = Subnetwork(name="ctx", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, projections=[proj]).configure()
            ns = NetworkSet(subnets=[sn], projections=[]).configure()
            return MosaicSimulator(nets=ns, monitors=[monitors.Raw()], simulation_length=sim_len, backend=backend).configure()

        y_full = np.asarray(_mk(8.0).run(initial_conditions=[ic])[0][1])
        sim_s = _mk(4.0)
        y_a = np.asarray(sim_s.run(initial_conditions=[ic])[0][1])
        snap = sim_s.snapshot()
        sim_r = _mk(4.0)
        sim_r.restore(snap)
        y_b = np.asarray(sim_r.continue_from(snap, simulation_length=4.0)[0][1])
        np.testing.assert_allclose(np.concatenate([y_a, y_b], axis=0), y_full, rtol=1e-4, atol=1e-4)


def test_v2_49_v3_41_feature_params_fs_explicit_and_times_ms():
    assert ir.FeatureParams().fs == 1.0 and ir.FeatureParams().fs_explicit is False
    assert ir.FeatureParams(fs=1.0).fs_explicit is True
    assert ir.FeatureParams.from_options({"bins": 8}).fs_explicit is False
    assert ir.FeatureParams.from_options({"fs": 1.0}).fs_explicit is True
    fp_mut = ir.FeatureParams(); fp_mut.fs = 20.0
    assert fp_mut.fs_explicit is True
    assert ir.FeatureParams(fs=1.0, fs_explicit=False).fs_explicit is False

    # dt_samp = 2.0 ms -> default auto fs = 500.0 Hz (not 0.5 kHz)
    auto_out = cpp_backend_mod.CppBackend._build_v2_feat_params(["spectral_centroid"], ir.FeatureParams(), 2.0)
    assert auto_out.fs == 500.0 and auto_out.fs_explicit is False
    exp_out = cpp_backend_mod.CppBackend._build_v2_feat_params(["spectral_centroid"], ir.FeatureParams(fs=1.0), 2.0)
    assert exp_out.fs == 1.0 and exp_out.fs_explicit is True

    # V3-41: compute_features_v2 infers fs from times_ms
    t = np.arange(0.0, 2000.0, 5.0, dtype=np.float64)
    sig = np.sin(2.0 * np.pi * 10.0 * t * 1e-3)[None, None, None, :]
    freqs, psd = _cpp.compute_features_v2(sig, ["psd_raw"], times_ms=t)["psd_raw"]
    assert abs(float(freqs[int(np.argmax(np.asarray(psd)[0, 0, 0]))]) - 10.0) < 1.0


def test_v3_01_02_03_04_07_17_18_22_24_38_44_to_48(tmp_path):
    # V3-01 & V3-17: read_brainvision optional missing MarkerFile, lowercase ch1=, negative durations
    vhdr_txt = (
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\nDataFile=rec.eeg\nMarkerFile=missing.vmrk\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nNumberOfChannels=2\nSamplingInterval=100000\n"
        "[Binary Infos]\nBinaryFormat=INT_16\n"
        "[Channel Infos]\nch1=Fz,,0.5,uV\nch2=Cz,,1.0,uV\n"
    )
    meta = _parse_vhdr(vhdr_txt)
    assert meta["ch_names"] == ["Fz", "Cz"]
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(vhdr_txt, encoding="utf-8")
    (tmp_path / "rec.eeg").write_bytes(b"")
    with pytest.warns(UserWarning):
        bv = read_brainvision(vhdr)
    assert bv["markers"] == [] and bv["data"].shape == (2, 0)
    with pytest.raises(ValueError):
        read_brainvision(vhdr, duration_s=-1.0)
    with pytest.raises(ValueError):
        read_eeglab_set(tmp_path / "dummy.set", max_seconds=-1.0)

    # V3-02, V3-44, V3-45, V3-46, V3-47: HasTraits.__deepcopy__ & mutable Final defaults
    m_a, m_b = models.Generic2dOscillator(), models.Generic2dOscillator()
    m_a.state_variable_range["V"][0] = -9.9
    assert m_b.state_variable_range["V"][0] != -9.9
    conn = connectivity.Connectivity(
        weights=np.array([[0.0, 1.0], [1.0, 0.0]]), tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]), centres=np.zeros((2, 3)),
    )
    conn.title = "CustomTitle"
    conn.tags["k"] = "v"
    conn_c = copy.deepcopy(conn)
    assert conn_c.title == "CustomTitle" and conn_c.tags["k"] == "v"
    assert not np.shares_memory(conn.weights, conn_c.weights)
    eeg_c = copy.deepcopy(monitors.EEG.from_file())
    assert isinstance(eeg_c, monitors.EEG)

    # V3-03: ShootingProblem rejects idelay > 0 on n_windows >= 2
    m_rw = models.ReducedWongWang(); m_rw.configure()
    w = np.array([[0.0, 0.4], [0.3, 0.0]])
    pr = IntraProjection(
        weights=sp.csr_matrix(w), lengths=sp.csr_matrix(np.where(w > 0, 4.0, 0.0)), cv=2.0, dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.3])), source_cvar=np.r_[0], target_cvar=np.r_[0],
    )
    ns_del = NetworkSet(subnets=[Subnetwork(name="ctx", model=m_rw, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, projections=[pr]).configure()]).configure()
    with pytest.raises(ValueError, match="delayed|idelay|window"):
        ShootingProblem(ns_del, np.ones((8, 1, 2, 1)) * 0.25, [FitParameter("ctx.I_o")], monitors=[monitors.Raw()], n_windows=2)

    # V3-04: lyapunov_fc scaled symmetry & PSD tolerance
    A = -np.eye(2)
    with pytest.raises(ValueError):
        lyapunov_fc(A, np.array([[1e-9, 0.0], [0.0, -1e-12]]))
    with pytest.raises(ValueError):
        lyapunov_fc(A, np.array([[1e-11, 2e-11], [0.0, 1e-11]]))
    fc_ok = lyapunov_fc(A, np.array([[1e-12, 5e-13], [5e-13, 1e-12]]))
    np.testing.assert_allclose(fc_ok, [[1.0, 0.5], [0.5, 1.0]], atol=1e-12)

    # V3-07: detect_phase_waves(directed=False) keeps lower-triangle edges with warning
    adj_lo = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float)
    ph = np.linspace(0.0, 1.0, 20)[:, None] + np.array([0.0, 0.3, 0.6, 0.9])[None, :]
    with pytest.warns(UserWarning):
        wv = detect_phase_waves(ph, adj_lo, dt_s=0.1, is_adjacency=True, directed=False)
    assert np.all(np.isfinite(wv["wave_coherence"])) and float(np.mean(wv["wave_coherence"])) > 0.5
    assert float(wv["wave_speed"]) > 0.0

    # V3-18: _normalize_orbit_time closes fine half-open orbit with period=1.0, N=20000
    t_ho = np.linspace(0.0, 1.0, 20000, endpoint=False)
    u_ho = np.sin(2.0 * np.pi * t_ho)[:, None]
    tc, uc = _normalize_orbit_time(t_ho, u_ho, 1.0, is_mesh=False)
    assert tc.size == 20001 and tc[-1] == 1.0 and uc[-1, 0] == uc[0, 0]

    # V3-22: calibration NaN handling & -1 sentinel (Python + C++)
    samples = np.array([[[0.0], [1.0], [2.0]], [[0.0], [1.0], [2.0]]], dtype=np.float64)
    theta = np.array([[1.0], [np.nan]], dtype=np.float64)
    cov_cpp = np.asarray(_cpp.infer.central_coverage(samples, theta, [0.5]))
    cov_py = np.asarray(calibration.central_coverage(samples, theta, [0.5]))
    np.testing.assert_allclose(cov_py, cov_cpp, rtol=1e-12, atol=1e-12)
    assert np.all(np.isnan(calibration.central_coverage(samples[1:], theta[1:], [0.5])))
    assert np.all(np.isnan(_cpp.infer.central_coverage(np.array([[-1]], dtype=np.int64), 3, [0.5])))

    # V3-24: compute_gim_matrix scale invariance across 1e-200..1e200
    tt = np.arange(512, dtype=np.float64) / 100.0
    ts_g = np.stack([np.sin(2 * np.pi * 10 * tt), np.sin(2 * np.pi * 10 * tt + 0.5)], axis=1)
    gim_ref = compute_gim_matrix(ts_g, fs=100.0, fmin=8.0, fmax=12.0)
    for sc in (1e-200, 1e-15, 1e200):
        np.testing.assert_allclose(compute_gim_matrix(ts_g * sc, fs=100.0, fmin=8.0, fmax=12.0), gim_ref, rtol=1e-12, atol=1e-12)

    # V3-38: FitProblem.score_sweep uses bold_times for Bold monitors
    from tvb.simulator.backend.mosaic_common import SweepResult
    from tvb.simulator.fit.targets import FeatureTarget
    fake_sr = SweepResult(
        tavg={},
        merged_tavg=None,
        ctavg={},
        times=np.arange(0.0, 200.0, 1.0),
        bold_times=np.arange(0.0, 10000.0, 2000.0),
        bold={"ctx": np.broadcast_to(np.sin(2 * np.pi * 0.05 * np.arange(5) * 2.0)[None, :, None, None, None], (1, 5, 1, 2, 1)).copy()},
        sweep_values=np.array([[0.3]]),
        param_keys=["ctx.I_o"],
    )
    prob_b = FitProblem(
        ns_del,
        targets=[FeatureTarget(feature="spectral_centroid", target_value=np.full((1, 2, 1), 0.05), monitor_idx=0)],
        params=[FitParameter("ctx.I_o")],
        monitors=[monitors.Bold(period=2000.0)],
        n_steps=20,
    )
    scored = prob_b.score_sweep(fake_sr)
    exp_loss, _, _ = prob_b._eval_targets(
        [(fake_sr.bold_times, np.ascontiguousarray(fake_sr.bold["ctx"][0], dtype=np.float32))],
        compute_grad=False,
    )
    wrong_loss, _, _ = prob_b._eval_targets(
        [(np.arange(0.0, 5.0, 1.0), np.ascontiguousarray(fake_sr.bold["ctx"][0], dtype=np.float32))],
        compute_grad=False,
    )
    assert np.all(np.isfinite(scored["losses"]))
    np.testing.assert_allclose(scored["losses"][0], float(exp_loss), rtol=1e-10, atol=1e-12)
    assert float(scored["losses"][0]) < 1e-2 and float(wrong_loss) > 10.0 * float(scored["losses"][0])

    # V3-48: Connectivity rejects negative, NaN, and +inf tract_lengths
    for bad in (-5.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            c_bad = connectivity.Connectivity(
                weights=np.array([[0.0, 1.0], [1.0, 0.0]]),
                tract_lengths=np.array([[0.0, bad], [bad, 0.0]]),
                region_labels=np.array(["a", "b"]),
                centres=np.zeros((2, 3)),
            )
            c_bad.configure()


def test_wave_d_verifier_followups():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tvb.datatypes import time_series as ts_mod
    from tvb.inference import npe as npe_mod, priors as priors_mod
    from tvb.simulator.backend.cpp import _ir_lowering_monitors as ir_mon, notebook as nb
    from tvb.simulator.backend.numpy_ref import _exprs as nr_exprs
    from tvb.simulator.plot.time_series_plotter import TimeSeriesPlotter

    # 1. V1-10: 16_hazard_nll_fwd_bwd.wgsl B==0u guard (leaves output arena untouched)
    fbits = lambda v: int(np.uint32(np.float32(v).view(np.uint32)))
    init_h = np.array([0.0, 0.0, 0.0, 0.0, 777.0, 777.0], dtype=np.float32)
    args_h = [0, 0, 0, 4, O.NO_BIAS, 0, 3, fbits(1.0), 0, 0, 0, 0]
    cmds_h = [
        O.Cmd(O.PID_HAZARD_NLL, args_h, 0),
        O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0], 6),
    ]
    r_cpu_h, r_np_h, r_vk_h = _run_dl_3way(cmds_h, init_h, out_total=6)
    np.testing.assert_allclose(r_cpu_h[4:6], [777.0, 777.0])
    np.testing.assert_allclose(r_np_h[4:6], [777.0, 777.0])
    if r_vk_h is not None:
        np.testing.assert_allclose(r_vk_h[4:6], [777.0, 777.0])

    # 2. V2-27: Python cross-instance continue_from() on an unconfigured fresh Simulator
    w2 = np.array([[0.3, 0.1], [0.2, 0.3]], dtype=np.float64)
    l2 = np.array([[2.0, 2.5], [1.5, 2.0]], dtype=np.float64)
    ic2 = np.array([[[0.2], [0.35]], [[0.1], [0.25]]], dtype=np.float32)
    def _mk_g2d(sim_len=12.0):
        m = models.Generic2dOscillator(); m.configure()
        pr = IntraProjection(
            weights=sp.csr_matrix(w2), lengths=sp.csr_matrix(l2), cv=1.0, dt=0.5,
            cfun=mosaic_coupling.Linear(a=np.array([0.2])), source_cvar=np.r_[0], target_cvar=np.r_[0],
        )
        sn = Subnetwork(name="ctx", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, projections=[pr]).configure()
        return MosaicSimulator(nets=NetworkSet(subnets=[sn], projections=[]).configure(), monitors=[monitors.Raw()], simulation_length=sim_len, backend="python")
    sf = _mk_g2d(12.0); sf.configure()
    yf = np.asarray(sf.run(initial_conditions=[ic2])[0][1])
    sp1 = _mk_g2d(5.5); sp1.configure()
    ya = np.asarray(sp1.run(initial_conditions=[ic2])[0][1])
    snap = sp1.snapshot()
    so = _mk_g2d(6.5)  # intentionally unconfigured before continue_from()
    yb = np.asarray(so.continue_from(snap, simulation_length=6.5)[0][1])
    np.testing.assert_allclose(np.concatenate([ya, yb], axis=0), yf, rtol=1e-12, atol=1e-12)

    # 3. V2-28: C++ GlobalAverage with sparse non-contiguous node_indices
    m_a = models.Generic2dOscillator(); m_a.configure()
    m_b = models.Generic2dOscillator(); m_b.configure()
    sn_a = Subnetwork(name="a", model=m_a, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=3, node_indices=np.array([7, 1, 4])).configure()
    sn_b = Subnetwork(name="b", model=m_b, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, node_indices=np.array([2, 9])).configure()
    ns_sp = NetworkSet(subnets=[sn_a, sn_b], projections=[]).configure()
    ic_a = np.full((2, 3, 1), 0.2, dtype=np.float32)
    ic_b = np.full((2, 2, 1), -0.1, dtype=np.float32)
    y_ga_cpp = np.asarray(MosaicSimulator(nets=ns_sp, monitors=[monitors.GlobalAverage(period=1.0)], simulation_length=2.0, backend="cpp").configure().run(initial_conditions=[ic_a, ic_b])[0][1])
    y_ga_nr = np.asarray(MosaicSimulator(nets=ns_sp, monitors=[monitors.GlobalAverage(period=1.0)], simulation_length=2.0, backend="numpy_ref").configure().run(initial_conditions=[ic_a, ic_b])[0][1])
    assert y_ga_cpp.shape == (2, 1, 1, 1)
    np.testing.assert_allclose(y_ga_cpp, y_ga_nr, rtol=1e-4, atol=1e-4)

    # 4. V2-37 + V2-08xV2-13: mosaic_ir row_seeds & classic EEG subclass canonical trim key
    m_sw = models.Generic2dOscillator(); m_sw.configure()
    sn_sw = Subnetwork(name="sn", model=m_sw, scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([1e-4]))), nnodes=2).configure()
    ns_sw = NetworkSet(subnets=[sn_sw], projections=[]).configure()
    res_ir = nb.sweep(ns_sw, 8, **{"sn.a": [1.0, 2.0]}, monitors=[monitors.TemporalAverage(period=1.0)], seed=99, shared_noise=True, device="cpu-openmp")
    assert res_ir.row_seeds is not None
    np.testing.assert_array_equal(np.asarray(res_ir.row_seeds, dtype=np.uint64), np.array([99, 99], dtype=np.uint64))

    class MyEEG(monitors.EEG):
        pass
    s_eeg = sensors.SensorsEEG(
        labels=np.array(["C1"]),
        locations=np.array([[0.0, 0.0, 1.0]]),
        orientations=np.array([[0.0, 0.0, 1.0]]),
    )
    s_eeg.configure()
    proj_eeg = projections.ProjectionSurfaceEEG(
        sensors=s_eeg,
        projection_data=np.array([[1.0]], dtype=np.float64),
    )
    sim_eeg = _make_classic_sim(model=models.Generic2dOscillator(), coupling_obj=coupling.Linear(a=np.array([0.0])), mon=monitors.Raw(), dt=0.5, length=3.0, weights=np.zeros((1, 1)))
    eeg_sub = MyEEG(sensors=s_eeg, projection=proj_eeg, period=1.0)
    res_eeg = nb.sweep(sim_eeg, 4, **{"coupling.a": [0.0]}, monitors=[eeg_sub], burn_in_ms=1.5, device="cpu-openmp")
    assert res_eeg.eeg is not None and res_eeg.eeg.shape == (1, 1, 1, 1, 1)
    assert "eeg" in res_eeg.projection_times
    np.testing.assert_allclose(res_eeg.projection_times["eeg"], [1.5])

    # 5. V2-47: classic HyperbolicTangent.pre & SigmoidalJansenRit.pre ambiguous/unambiguous shape checks
    x33 = np.ones((1, 3, 3), dtype=np.float64)
    x32 = np.ones((1, 3, 2), dtype=np.float64)
    with pytest.raises(ValueError):
        coupling.HyperbolicTangent(a=np.array([10.0, 20.0, 30.0])).pre(x33, x33)
    with pytest.raises(ValueError):
        coupling.SigmoidalJansenRit(cmax=np.array([1.0, 2.0, 3.0])).pre(x33, x33)
    out_ht = coupling.HyperbolicTangent(a=np.array([10.0, 20.0, 30.0])).pre(x32, x32)
    assert out_ht.shape == (1, 3, 2)

    # 6. V2-57: numpy_ref rejects duplicate intra-subnet node_indices
    m_dup = models.Generic2dOscillator(); m_dup.configure()
    sn_dup = Subnetwork(name="s", model=m_dup, nnodes=3, node_indices=np.array([0, 0, 1]), scheme=integrators.HeunDeterministic(dt=0.5))
    with pytest.raises(ValueError):
        MosaicSimulator(nets=NetworkSet(subnets=[sn_dup]), monitors=[monitors.TemporalAverage(period=1.0)], simulation_length=2.0, backend="numpy_ref").run()

    # 7. V3-20: AR(1) phi=0.9 null calibration across seeds 1000..1024 (incl. seed=1015)
    bm_ar = np.zeros(250, dtype=bool); bm_ar[:100] = True
    rm_ar = np.zeros(250, dtype=bool); rm_ar[100:225] = True
    for sd in range(1000, 1025):
        rng_ar = np.random.default_rng(sd)
        x_ar = rng_ar.standard_normal((68, 250))
        for t_i in range(1, 250):
            x_ar[:, t_i] = 0.9 * x_ar[:, t_i - 1] + math.sqrt(1.0 - 0.81) * x_ar[:, t_i]
        assert complexity.compute_pcist(x_ar, bm_ar, rm_ar, time_axis=1) == 0.0

    # 8. V3-22: bounded-prior theta_true=NaN yields hpd_coverage=NaN (and mixed finite+NaN stays finite)
    rng_cal = np.random.default_rng(0)
    pr_cal = priors_mod.BoxUniform(np.array([-2.0]), np.array([2.0]))
    th_tr = pr_cal.sample(32, rng=rng_cal)
    x_tr = th_tr + 0.1 * rng_cal.standard_normal(th_tr.shape)
    est = npe_mod.NPE(estimator="MAF", n_blocks=1, hidden_dims=[8]).fit(pr_cal, th_tr, x_tr, epochs=2)
    for bkend in ("cpp", "numpy"):
        rep_nan = calibration.evaluate_calibration(est, pr_cal, np.full((2, 1), np.nan), x_tr[:2], n_posterior_samples=8, backend=bkend)
        assert np.all(np.isnan(rep_nan.hpd_coverage))
        th_mix = np.array([[float(th_tr[0, 0])], [np.nan]], dtype=np.float64)
        rep_mix = calibration.evaluate_calibration(est, pr_cal, th_mix, x_tr[:2], n_posterior_samples=8, backend=bkend)
        assert np.all(np.isfinite(rep_mix.hpd_coverage))

    # 9. V3-55 + bonus: WGSL MixtureOfGammas leading l* & numpy_ref FirstOrderVolterra +inf/NaN
    mg_eq = equations.MixtureOfGammas(parameters={"a_1": 6.0, "a_2": 13.0, "l": 2.0, "c": 0.4, "gamma_a_1": 1.0, "gamma_a_2": 1.0})
    mg_eq1 = equations.MixtureOfGammas(parameters={"a_1": 6.0, "a_2": 13.0, "l": 1.0, "c": 0.4, "gamma_a_1": 1.0, "gamma_a_2": 1.0})
    sn_mg = ir.make_subnet_spec_from_model(model_name="Generic2dOscillator", n_nodes=1, dt=0.5, integrator=ir.IntegratorKind.Euler, n_modes=1)

    def _run_mg(eq_obj, device):
        st = ir.StimSpec()
        st.target = ir.StimTarget.StateDerivative
        st.target_indices = [0]
        st.spatial_weights = np.array([1.0], dtype=np.float32)
        st.temporal_eq = ir_mon._lower_equation(eq_obj)
        st.continuous_time = True
        st.use_analytic_temporal = True
        st.stim_dt = 0.5
        sn_st = ir.make_subnet_spec_from_model(model_name="Generic2dOscillator", n_nodes=1, dt=0.5, integrator=ir.IntegratorKind.Euler, n_modes=1)
        sn_st.stimuli = [st]
        cnet = ir.compile_network(ir.NetworkSpec(subnets=[sn_st], projections=[]))
        mp = ir.plan_monitors(cnet, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.5, voi_indices=[0])])
        cfg_local = ir.SweepConfig(n_steps=20, n_sweep=1, initial_states=[np.zeros((1, 2, 1, 1), dtype=np.float32)])
        cfg_local.device = device
        return np.asarray(ir.SweepRunner(cnet, mp, cfg_local).run().monitor_outputs[0][1])

    cnet_ns = ir.compile_network(ir.NetworkSpec(subnets=[sn_mg], projections=[]))
    mp_ns = ir.plan_monitors(cnet_ns, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global, period=0.5, voi_indices=[0])])
    cfg_mg = ir.SweepConfig(n_steps=20, n_sweep=1, initial_states=[np.zeros((1, 2, 1, 1), dtype=np.float32)])
    cfg_mg.device = "cpu-openmp"
    y_mg_cpu = _run_mg(mg_eq, "cpu-openmp")
    y_mg1_cpu = _run_mg(mg_eq1, "cpu-openmp")
    y_ns_cpu = np.asarray(ir.SweepRunner(cnet_ns, mp_ns, cfg_mg).run().monitor_outputs[0][1])
    diff2 = y_mg_cpu[0, :, 0, 0, 0] - y_ns_cpu[0, :, 0, 0, 0]
    diff1 = y_mg1_cpu[0, :, 0, 0, 0] - y_ns_cpu[0, :, 0, 0, 0]
    nz_idx = np.flatnonzero(np.abs(diff2) > 1e-9)
    assert nz_idx.size > 0
    k_nz = int(nz_idx[0])
    # First nonzero Euler step compares l=2.0 vs l=1.0 analytically (catches dropped leading l*)
    t_first = 0.5
    ref_ratio = float(mg_eq.evaluate(np.array([t_first]))[0]) / float(mg_eq1.evaluate(np.array([t_first]))[0])
    np.testing.assert_allclose(float(diff2[k_nz]) / float(diff1[k_nz]), ref_ratio, rtol=1e-3, atol=1e-3)
    vk_dev = _pick_vulkan_device()
    if vk_dev is not None:
        y_mg_vk = _run_mg(mg_eq, vk_dev)
        np.testing.assert_allclose(y_mg_vk, y_mg_cpu, rtol=1e-4, atol=1e-4)

    fov_eq = equations.FirstOrderVolterra(parameters={"tau_s": 0.8, "tau_f": 0.4, "k_1": 5.6, "V_0": 0.02})
    fov_expr, fov_params = nr_exprs._plain_equation(fov_eq, "x")
    x_fov = np.array([-1.0, 0.0, 1.0, np.inf, np.nan], dtype=np.float64)
    y_fov = np.asarray(eval(fov_expr, {"np": np, "math": math, "exp": np.exp, "sin": np.sin, "where": np.where, "sqrt": np.sqrt, "x": x_fov, **fov_params}), dtype=np.float64)
    np.testing.assert_allclose(y_fov[:4], [0.0, 0.0, float(fov_eq.evaluate(np.array([1.0]))[0]), 0.0], rtol=1e-12, atol=1e-12)
    assert np.isnan(y_fov[4])

    # 10. V3-60 + bonus: PowerSpectraInteractive.show(block=...) & constant TimeSeriesInteractive
    from tvb.simulator.plot.power_spectra_interactive import PowerSpectraInteractive

    ts_sin = ts_mod.TimeSeries(data=np.sin(np.linspace(0.0, 10.0, 64))[:, None, None, None], sample_period=0.01)
    psi = PowerSpectraInteractive(time_series=ts_sin)
    psi.show(block=False)
    assert psi.spectra is not None and np.all(np.isfinite(psi.spectra))
    ts_const = ts_mod.TimeSeries(data=np.zeros((20, 1, 2, 1), dtype=np.float64), sample_period=0.01)
    TimeSeriesPlotter().plot_time_series_interactive(ts_const)
    plt.close("all")


def test_post_fix_669_file_audit_regressions():
    """Regressions from the 669-file post-fix audit (rev-cpp-1/2, rev-py-1/2/3)."""
    import threading
    from tvb.analyzers import control, fcd, gsp_evoked
    from tvb.basic.neotraits.api import Attr, HasTraits
    from tvb.datatypes.region_mapping import RegionMapping
    from tvb.inference import npe as npe_mod, priors as priors_mod
    from tvb.simulator.backend.cpp import notebook as nb
    from tvb.simulator.backend.mosaic_common import SweepResult

    # --- rev-cpp-2: FeatureParams.fs_explicit ignored + fs=True setter rejection ---
    t_ms = np.arange(0, 2000, 5, dtype=np.float64)
    sig_10hz = np.ascontiguousarray(np.sin(2.0 * np.pi * 10.0 * (t_ms / 1000.0))[None, None, None, :], dtype=np.float64)
    fp_auto = ir.FeatureParams(bins=10)
    assert fp_auto.fs_explicit is False
    st_auto = np.asarray(
        _cpp.compute_features_v2(sig_10hz, ["spectrum_stats"], params=fp_auto, times_ms=t_ms)["spectrum_stats"]
    )
    st_none = np.asarray(
        _cpp.compute_features_v2(sig_10hz, ["spectrum_stats"], params=None, times_ms=t_ms)["spectrum_stats"]
    )
    np.testing.assert_allclose(st_auto, st_none, rtol=1e-6, atol=1e-6)
    with pytest.raises((TypeError, ValueError)):
        fp_bad = ir.FeatureParams()
        fp_bad.fs = True

    # --- rev-cpp-2: 15_conn_kl mu == mu0 && lv0 = -100 ---
    init_kl2 = np.array(
        [0.0, 0.0, 0.0, -100.0, 0.0, 0.0, 0.0, -100.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float32,
    )
    c_kl, n_kl, v_kl = _run_dl_3way(
        [
            O.Cmd(O.PID_CONN_KL, [0, 0, 2, 4, 6, 8, O.NO_BIAS, O.NO_BIAS, 2, O.fbits(1.0)], 2),
            O.Cmd(O.PID_CONN_KL, [1 | O.ACC, 0, 2, 4, 6, 10, 12, 14, 2, O.fbits(1.0)], 2),
            O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 8, 0, 0, 8], 8),
        ],
        init_kl2,
        out_total=8,
    )
    np.testing.assert_allclose(c_kl[:2], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(c_kl[4:8], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(n_kl[:2], [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(n_kl[4:8], [0.0, 0.0, 0.0, 0.0], atol=1e-6)
    if v_kl is not None:
        np.testing.assert_allclose(v_kl[:2], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(v_kl[4:8], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

    # --- rev-cpp-1: centroid overflow on [1e308, 1e308] returns NaN ---
    cent = np.asarray(
        _cpp.compute_features(np.array([[1e308, 1e308]], dtype=np.float64), ["centroid"], fs=1.0)["centroid"]
    )
    assert np.all(np.isnan(cent))

    # --- rev-cpp-2: eval_model_jvp explicit error when derived=None and t_derived!=None ---
    with pytest.raises(ValueError, match="derived"):
        ir.eval_model_jvp(
            "ReducedSetFitzHughNagumo",
            np.zeros((4, 1, 3), dtype=np.float64),
            None,
            np.ones(8, dtype=np.float64),
            t_derived=np.zeros(45, dtype=np.float32),
        )

    # --- rev-py-2: Sigmoidal.post / SigmoidalJansenRit.post shapes & HyperbolicTangent.pre sparse ---
    sig_c = coupling.Sigmoidal(a=np.array([0.5, 1.0, 2.0]))
    out_sig = sig_c.post(np.zeros((3, 1, 1), dtype=np.float64))
    assert out_sig.shape == (3, 1, 1)
    sjr_c = coupling.SigmoidalJansenRit(a=np.array([0.5, 1.0, 2.0]))
    out_sjr = sjr_c.post(np.zeros((3, 2, 1), dtype=np.float64))
    assert out_sjr.shape == (3, 2, 1)
    from tvb.simulator.history import SparseHistory
    ht_c = coupling.HyperbolicTangent(a=np.array([1.0, 10.0, 100.0]))
    w_ht = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    sh_ht = SparseHistory(weights=w_ht, delays=np.zeros((3, 3), dtype=np.int64), cvars=np.array([0]), n_mode=1)
    sh_ht.initialize(np.ones((1, 1, 3, 1), dtype=np.float64))
    ht_sum = np.ravel(ht_c(1, sh_ht))
    # Edges are 0<-1 (w=1, src=1 -> a=10), 0<-2 (w=2, src=2 -> a=100), 1<-0 (w=1, src=0 -> a=1)
    th1 = 1.0 + math.tanh(1.0)
    np.testing.assert_allclose(ht_sum, [1.0 * 10.0 * th1 + 2.0 * 100.0 * th1, 1.0 * 1.0 * th1, 0.0], rtol=1e-6, atol=1e-6)

    # --- rev-py-2: mosaic stale _last_cpp_snapshot & pre-run proj_buffers ---
    w_m = np.array([[0.0, 0.4], [0.3, 0.0]], dtype=np.float64)
    l_m = np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64)
    ic_m = np.array([[[0.2], [0.35]]], dtype=np.float32)

    def _mk_mos(backend):
        m_w = models.ReducedWongWang(); m_w.configure()
        proj = IntraProjection(
            weights=sp.csr_matrix(w_m), lengths=sp.csr_matrix(l_m), cv=2.0, dt=0.5,
            cfun=mosaic_coupling.Linear(a=np.array([0.3])), source_cvar=np.r_[0], target_cvar=np.r_[0],
        )
        sn = Subnetwork(name="ctx", model=m_w, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2, projections=[proj]).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        return MosaicSimulator(nets=ns, monitors=[monitors.Raw()], simulation_length=2.0, backend=backend).configure()

    sim_mc = _mk_mos("cpp")
    sim_mc.run(initial_conditions=[ic_m])
    snap_mc = sim_mc.snapshot()
    sim_mc.restore(snap_mc, reset_vars={"ctx": {"S": 0.9}})
    snap_after_reset = sim_mc.snapshot()
    assert snap_after_reset.get("cpp_snapshot") is None
    sim_mp = _mk_mos("python")
    snap_mp0 = sim_mp.snapshot()
    assert snap_mp0.get("proj_buffers") is None

    # --- rev-py-3: compute_ph_fcd constant channel & fcd_ks_distance method='exact' with inf ---
    tt_f = np.linspace(0.0, 12.0 * np.pi, 40)
    ts_const_ch = np.stack([np.sin(tt_f), np.cos(tt_f), np.full_like(tt_f, 5.0)], axis=1)
    ph_mat, _ = fcd.compute_ph_fcd(ts_const_ch, discard_offset=2, avg_window=3)
    assert np.all(np.isfinite(ph_mat))
    ts_nan_ch = np.stack([np.sin(tt_f), np.full_like(tt_f, np.nan)], axis=1)
    ph_nan, _ = fcd.compute_ph_fcd(ts_nan_ch, discard_offset=2, avg_window=3)
    assert np.any(np.isnan(ph_nan))
    assert math.isnan(fcd.fcd_ks_distance(np.array([0.1, np.inf]), np.array([0.1, 0.2]), method="exact"))

    # --- rev-py-3: controllability_gramian overflow & _lagged_corr strict zero ---
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        w_huge = control.controllability_gramian(np.array([[-1e308]]), 10.0, B=np.array([[1.0]]))
        assert w_huge.shape == (1, 1) and not np.any(np.isnan(w_huge))
        w_binf = control.controllability_gramian(np.array([[-1.0]]), 1.0, B=np.array([[1e200]]))
        assert np.all(np.isposinf(w_binf))
    lc_zero = control._lagged_corr(
        np.array([[1.0], [1.0 + 1e-13], [1.0], [1.0 + 1e-13]]),
        np.array([[0.0], [1.0], [0.0], [1.0]]),
    )
    assert float(lc_zero[0, 0]) == 0.0

    # --- rev-py-3: waves.detect_phase_waves & gsp_evoked ---
    tt_w = np.linspace(0.0, 2.0 * np.pi, 16)
    xs_w = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    phi_w = tt_w[:, None] - 0.5 * xs_w[None, :, 0]
    res_w1 = detect_phase_waves(phi_w, xs_w, dt_s=0.1)
    res_wh = detect_phase_waves(phi_w, xs_w * 1e200, dt_s=0.1)
    assert res_wh["direction_coherence"] == pytest.approx(res_w1["direction_coherence"], rel=1e-6, abs=1e-6)
    sdi_inf = gsp_evoked.compute_structural_decoupling_index(
        np.array([[0.0, np.inf], [np.inf, 0.0]]), np.ones((8, 2))
    )
    assert np.all(np.isnan(sdi_inf["sdi"]))
    sdi_big = gsp_evoked.compute_structural_decoupling_index(
        np.array([[0.0, 1.0], [1.0, 0.0]]),
        np.stack([np.sin(tt_w), np.cos(tt_w)], axis=1) * 1e200,
    )
    assert np.all(np.isfinite(sdi_big["sdi"])) and not np.any(np.isnan(sdi_big["psd"]))

    # --- rev-py-3: HasTraits.__deepcopy__ with Lock & Generator ---
    class _GenTraits(HasTraits):
        gen = Attr(field_type=np.random.Generator, default=lambda: np.random.default_rng(0))

    gt1 = _GenTraits()
    _ = gt1.gen
    gt1._lock = threading.Lock()
    gt2 = copy.deepcopy(gt1)
    assert gt2.gen is not gt1.gen and gt2._lock is gt1._lock

    # --- rev-py-3: Alpha / Gamma / DoubleExponential NaN, +inf, 0-D scalar, near-equal ---
    al_eq = equations.Alpha(parameters={"onset": 0.5, "alpha": 10.0, "beta": 10.0})
    y_al = al_eq.evaluate(np.array([np.nan, np.inf, 1.0]))
    assert math.isnan(float(y_al[0])) and float(y_al[1]) == 0.0
    np.testing.assert_allclose(float(y_al[2]), 100.0 * 0.5 * math.exp(-5.0), rtol=1e-12)
    assert np.isscalar(al_eq.evaluate(np.array(1.0)))
    al_near = equations.Alpha(parameters={"onset": 0.5, "alpha": 10.0, "beta": 10.0 + 1e-12})
    np.testing.assert_allclose(float(al_near.evaluate(0.6)), 100.0 * 0.1 * math.exp(-1.0), rtol=1e-9)
    y_gm = equations.Gamma().evaluate(np.array([1.0, np.nan, 2.0]))
    assert np.isfinite(y_gm[0]) and math.isnan(float(y_gm[1])) and np.isfinite(y_gm[2])
    y_de = equations.DoubleExponential().evaluate(np.array([1.0, np.nan, 2.0]))
    assert np.isfinite(y_de[0]) and math.isnan(float(y_de[1])) and np.isfinite(y_de[2])

    # --- rev-py-3: RegionMapping.broadcast n_reg==0 ---
    rm_out = RegionMapping(array_data=np.array([0, 1])).broadcast(np.zeros((0,)))
    assert rm_out.shape == (2,) and np.all(np.isnan(rm_out))

    # --- rev-py-3: sbc_histogram -1 sentinel ---
    cnts, band = calibration.sbc_histogram(np.array([2, -1], dtype=np.int64), n_samples=3, n_bins=4)
    assert int(np.sum(cnts)) == 1 and len(band) == 2

    # --- rev-py-3: NPE real-float64 validation, MDN kwargs, simulator_output='features' ---
    pr_n = priors_mod.BoxUniform(np.array([-1.0]), np.array([1.0]))
    npe_mdn = npe_mod.NPE("MDN", diag_floor=1e-3, log_diag_limit=15.0, backend="numpy")
    with pytest.raises((TypeError, ValueError)):
        npe_mdn.fit(pr_n, np.array([[0.1 + 1j]]), np.zeros((1, 2)), epochs=1)
    with pytest.raises(ValueError, match="features"):
        npe_mod.sample_prior_predictive(
            lambda th, seed=0: np.zeros((4, 2)),
            pr_n,
            n_sims=2,
            simulator_output="features",
        )

    # --- rev-py-1: _resolve_callable_feature_trace_source fallback dt_samp ---
    sr_fb = SweepResult(
        tavg={"ctx": np.zeros((1, 4, 1, 2, 1))},
        merged_tavg=None,
        ctavg={},
        times=np.arange(4, dtype=np.float64) * 2.0,
    )
    _, dt_b = cpp_backend_mod.CppBackend._resolve_callable_feature_trace_source(
        sr_fb, "bold", 0.5, 2, 4, 2000.0
    )
    _, dt_r = cpp_backend_mod.CppBackend._resolve_callable_feature_trace_source(
        sr_fb, "raw", 0.5, 2, 4, 2000.0
    )
    assert dt_b == pytest.approx(2.0) and dt_r == pytest.approx(2.0)

    # --- rev-py-1: _trim_projection_streams ignores eeg_custom ---
    sr_tr = SweepResult(
        tavg={}, merged_tavg=None, ctavg={}, times=np.arange(4, dtype=np.float64),
        projection_traces={"eeg_custom": np.ones((1, 4, 1, 2, 1))},
        projection_times={"eeg_custom": np.arange(4, dtype=np.float64)},
    )
    nb._trim_projection_streams(sr_tr, 2.0, np.array([False, False, True, True]))
    assert getattr(sr_tr, "eeg", None) is None

    # --- rev-py-1: _op_rope odd D leaves no stale channel when acc=False ---
    ar_rope = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 999.0, 999.0, 999.0, 999.0, 999.0, 999.0], dtype=np.float64)
    dl_cpu._op_rope([0, 6, 1, 2, 1, 3, 0, 0, 0], np.zeros(0), ar_rope, np.zeros(0), np.zeros(0), np.float64)
    assert float(ar_rope[8]) != 999.0 and float(ar_rope[11]) != 999.0

    # --- rev-py-1: session_cache _monitors_signature distinguishes period=None vs 0.0 ---
    m_pnone = monitors.Raw(period=0.0)
    m_pnone.__dict__["period"] = None
    sig_none = session_cache._monitors_signature([m_pnone])
    sig_zero = session_cache._monitors_signature([monitors.Raw(period=0.0)])
    assert sig_none != sig_zero
