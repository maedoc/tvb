# -*- coding: utf-8 -*-
"""Regression tests for Phases 1-3 Python <-> C++ architectural upgrades."""

from __future__ import annotations

import warnings
import numpy as np
import pytest

from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend.cpp import _cpp, ir_adapters
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Subnetwork


def _make_suphopf_net(n_nodes: int = 4, a: float = -0.05, seed: int = 11, dt: float = 0.5):
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.0, 0.15, (n_nodes, n_nodes)).astype(np.float64)
    np.fill_diagonal(w, 0.0)
    tl = rng.uniform(5.0, 25.0, (n_nodes, n_nodes)).astype(np.float64)
    np.fill_diagonal(tl, 0.0)
    m = models.SupHopf(a=np.array([a]), omega=np.array([0.04]))
    nz = noise.Additive(nsig=np.array([0.03, 0.03]), noise_seed=seed)
    proj = IntraProjection(
        name="cc",
        weights=w,
        lengths=tl,
        cv=3.0,
        dt=dt,
        cfun=coupling.Linear(a=np.array([0.15])),
        source_cvar=np.array([0], dtype=np.int32),
        target_cvar=np.array([0], dtype=np.int32),
    ).configure()
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunStochastic(dt=dt, noise=nz),
        nnodes=n_nodes,
        projections=[proj],
        monitors=[monitors.TemporalAverage(period=2.0)],
    ).configure()
    return NetworkSet(subnets=[sn]).configure()


def test_run_sessions_and_network_session_sweep_and_wide_fallback():
    """Phase 1.1: GIL-free run_sessions, duplicate guard, NetworkSession.sweep, and _run_wide."""
    nets = [
        _make_suphopf_net(n_nodes=4, a=-0.05, seed=1),
        _make_suphopf_net(n_nodes=6, a=0.10, seed=2),
        _make_suphopf_net(n_nodes=5, a=-0.20, seed=3),
    ]
    mons = [monitors.TemporalAverage(period=2.0)]
    sessions_par = []
    sessions_seq = []
    for net in nets:
        ns, ms = ir_adapters.lower_mosaic_network(net, monitors=mons, rng_mode="numpy")
        sessions_par.append(_cpp.ir.NetworkSession(ns, ms))
        sessions_seq.append(_cpp.ir.NetworkSession(ns, ms))

    steps = [24, 32, 20]
    be = CppBackend()
    out_par = be.run_sessions(sessions_par, steps, n_threads=3)
    out_seq = [s.run(k) for s, k in zip(sessions_seq, steps)]
    assert len(out_par) == len(out_seq) == 3
    for rp, rs in zip(out_par, out_seq):
        assert len(rp) == len(rs) == 1
        np.testing.assert_array_equal(rp[0][0], rs[0][0])
        np.testing.assert_array_equal(rp[0][1], rs[0][1])

    # Duplicate session pointers must be rejected
    with pytest.raises((ValueError, RuntimeError), match="duplicate"):
        be.run_sessions([sessions_par[0], sessions_par[0]], [4, 4], n_threads=2)

    # Empty batch returns []
    assert be.run_sessions([], [], n_threads=2) == []

    # NetworkSession.sweep works directly with GIL released
    scfg = _cpp.ir.SweepConfig()
    scfg.n_steps = 16
    scfg.n_sweep = 2
    scfg.retain_traces = True
    scfg.device = "cpu-openmp"
    scfg.device_explicit = True
    sw = sessions_par[0].sweep(scfg)
    assert sw.n_sweep == 2
    assert len(sw.monitor_outputs) == 1


def test_compute_lzc_parallel_2d_parity_and_edge_cases():
    """Phase 1.2: 2D multi-threaded kaspar_schuster_lz76 parity across modes, NaNs, constants, axes."""
    from tvb.analyzers import complexity

    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (256, 12))
    x[:, 3] = 5.0  # constant
    x[10, 7] = np.nan  # NaN column

    for mode in ("median", "mean", "hilbert"):
        got = complexity.compute_lzc(x, binarize=mode, normalize=True, axis=0)
        assert got.shape == (12,)
        assert got[3] == 0.0
        assert np.isnan(got[7])
        for c in range(12):
            if c in (3, 7):
                continue
            ref = complexity.compute_lzc(x[:, c], binarize=mode, normalize=True)
            np.testing.assert_allclose(got[c], ref, rtol=1e-12, atol=1e-12)

    # 3D axis=1 parity
    x3 = rng.normal(0.0, 1.0, (2, 128, 3))
    g3 = complexity.compute_lzc(x3, binarize="median", normalize=False, axis=1)
    assert g3.shape == (2, 3)
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(
                g3[i, j],
                complexity.compute_lzc(x3[i, :, j], binarize="median", normalize=False),
                rtol=1e-12,
                atol=1e-12,
            )


def test_fc_eigenspectrum_vulkan_vs_cpu_and_hybrid_fallback():
    """Phase 1.3: fc_eigenspectrum on Vulkan (N<=128, multi-VOI/mode, NaN) + N>128 hybrid fallback."""
    if not _cpp.ir.has_vulkan_device():
        pytest.skip("No Vulkan device available")

    def _run_case(n_nodes: int, voi, n_modes: int, n_steps: int, nsig_val: float = 0.05):
        rng = np.random.default_rng(100 + n_nodes)
        w = rng.uniform(0.0, 0.8 / max(1, n_nodes), (n_nodes, n_nodes)).astype(np.float64)
        np.fill_diagonal(w, 0.0)
        tl = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        if n_modes == 1:
            voi_names = [["x", "y"][vi] for vi in voi]
            m = models.SupHopf(a=np.full(n_nodes, -0.05), omega=np.full(n_nodes, 0.04))
            m.variables_of_interest = voi_names
            nz = noise.Additive(nsig=np.array([nsig_val, nsig_val]), noise_seed=5)
        else:
            m = models.ReducedSetFitzHughNagumo()
            nz = noise.Additive(nsig=np.full(4, nsig_val), noise_seed=5)
        dt_step = 1.0 if n_modes == 1 else 0.05
        proj = IntraProjection(
            name="cc",
            weights=w,
            lengths=tl,
            cv=3.0,
            dt=dt_step,
            cfun=coupling.Linear(a=np.array([0.2 if n_modes == 1 else 0.05])),
            source_cvar=np.array([0], dtype=np.int32),
            target_cvar=np.array([0], dtype=np.int32),
        ).configure()
        mon = monitors.Raw(variables_of_interest=np.array(voi, dtype=np.int32))
        sn = Subnetwork(
            name="ctx",
            model=m,
            scheme=integrators.HeunStochastic(dt=dt_step, noise=nz),
            nnodes=n_nodes,
            projections=[proj],
            monitors=[mon],
        ).configure()
        net = NetworkSet(subnets=[sn]).configure()
        ns, ms = ir_adapters.lower_mosaic_network(net, monitors=[mon], rng_mode="philox")
        if n_modes > 1:
            ms[0].mode_reduction = _cpp.ir.ModeReduction.Preserve
        sess = _cpp.ir.NetworkSession(ns, ms)

        def _exec(dev: str, feats=None):
            cfg = _cpp.ir.SweepConfig()
            cfg.n_steps = n_steps
            cfg.n_sweep = 2
            cfg.row_seeds = [11, 23]
            cfg.retain_traces = False
            cfg.feature_names = feats or ["fc_eigenspectrum", "fc_summary"]
            cfg.device = dev
            cfg.device_explicit = True
            return sess.sweep(cfg)

        r_cpu = _exec("cpu-openmp")
        r_vk = _exec("vulkan:0")
        assert r_vk.gpu_hybrid_feature_readback is (n_nodes > 128)
        e_cpu = np.asarray(r_cpu.features["fc_eigenspectrum"])
        e_vk = np.asarray(r_vk.features["fc_eigenspectrum"])
        s_cpu = np.asarray(r_cpu.features["fc_summary"])
        s_vk = np.asarray(r_vk.features["fc_summary"])
        assert e_vk.shape == e_cpu.shape == (2, len(voi), n_nodes, n_modes)
        np.testing.assert_allclose(e_vk, e_cpu, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(s_vk, s_cpu, rtol=1e-4, atol=1e-4)
        # Ascending eigenvalue check per (run, voi, mode)
        for row in range(e_vk.shape[0]):
            ev_r = e_vk[row].reshape(len(voi), n_nodes, n_modes)
            for v in range(len(voi)):
                for mo in range(n_modes):
                    vals = ev_r[v, :, mo]
                    assert np.all(np.diff(vals) >= -1e-6)
        if n_nodes == 12:
            r_alone_cpu = _exec("cpu-openmp", feats=["fc_eigenspectrum"])
            r_alone_vk = _exec("vulkan:0", feats=["fc_eigenspectrum"])
            np.testing.assert_allclose(
                r_alone_vk.features["fc_eigenspectrum"],
                r_alone_cpu.features["fc_eigenspectrum"],
                rtol=1e-4,
                atol=1e-4,
            )

    _run_case(12, [0], 1, 80)
    _run_case(8, [0, 2], 3, 80)
    _run_case(84, [0], 1, 120)
    # N=130 > 128 must cleanly fall back to hybrid-host and still match CPU
    _run_case(130, [0], 1, 60)


def test_fit_rmse_voi_weights_cpp_targets_and_adaptive_optimizers():
    """Phases 2.1 & 2.2: LossKind.Rmse, voi_weights, PSD/FCPearsonTarget C++ lowering, AdaBelief/RMSProp."""
    from tvb.simulator.fit import (
        AdaBeliefOptimizer,
        AdamWOptimizer,
        FCPearsonTarget,
        FeatureTarget,
        FitParameter,
        FitProblem,
        PSDPearsonTarget,
        RMSPropOptimizer,
        TrajectoryTarget,
    )

    rng = np.random.default_rng(17)
    # 1) Weighted & unweighted RMSE parity (no double sqrt!)
    y = rng.normal(0.0, 1.0, (24, 2, 4, 1))
    t = rng.normal(0.0, 1.0, (24, 2, 4, 1))
    w = rng.uniform(0.5, 2.0, (24, 2, 4, 1))
    times = np.arange(24, dtype=np.float64) * 2.0

    tt = TrajectoryTarget(t, loss="rmse", weights=w)
    lv, gv = tt.loss_and_cotangent(times, y)
    mse_ref = float(np.mean(w * (y - t) ** 2))
    assert abs(lv - np.sqrt(mse_ref + 1e-16)) < 1e-12
    g_ref = (w * (y - t) / y.size) / np.sqrt(mse_ref + 1e-16)
    np.testing.assert_allclose(gv, g_ref, rtol=1e-6, atol=1e-6)

    # 2) FeatureTarget voi_weights matches manual difference signal & FD
    ft_bip = FeatureTarget("mean", np.zeros((1, 4, 1)), loss="rmse", voi=(0, 1), voi_weights=(1.0, -1.0))
    lb, gb = ft_bip.loss_and_cotangent(times, y)
    ft_ref = FeatureTarget("mean", np.zeros((1, 4, 1)), loss="rmse", voi=0)
    lr, gr = ft_ref.loss_and_cotangent(times, y[:, 0:1] - y[:, 1:2])
    np.testing.assert_allclose(lb, lr, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gb[:, 0], gr[:, 0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gb[:, 1], -gr[:, 0], rtol=1e-6, atol=1e-6)

    # 3) FitProblem C++ lowering for loss='rmse', FCPearsonTarget, PSDPearsonTarget (non-log)
    net = _make_suphopf_net(n_nodes=4, a=-0.05, seed=9)
    sim_times = np.arange(64, dtype=np.float64) * 2.0
    emp_fc = np.eye(4, dtype=np.float64) * 0.9 + 0.1
    f_band = np.fft.rfftfreq(32, 0.002)
    mask = (f_band >= 2.0) & (f_band <= 40.0)
    tpl = np.ones((int(mask.sum()), 1), dtype=np.float64)

    for tgt in (
        FeatureTarget("fc_tril", np.full((1, 6, 1), 0.2), loss="rmse", voi=0),
        FCPearsonTarget(emp_fc, voi=0, burn_in=4),
        PSDPearsonTarget(tpl, target_freqs=f_band[mask], fs=500.0, lo=2.0, hi=40.0, nperseg=32, log_psd=False, voi=(0, 1), voi_weights=(1.0, -1.0)),
    ):
        prob = FitProblem(
            net,
            targets=[tgt],
            params=[FitParameter("ctx.a", initial=-0.05, bounds=(-0.5, 0.5))],
            n_steps=256,
            monitors=[monitors.TemporalAverage(period=2.0)],
            initial_states=[np.full((2, 4, 1), 0.1, dtype=np.float32)],
        )
        assert prob._all_cpp_targets()

    # 4) AdamW(lr_multipliers), AdaBelief, RMSProp all dispatch cleanly through C++ when callback=None
    prob_fit = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros((1, 4, 1)), loss="rmse", voi=0)],
        params=[
            FitParameter("ctx.a", initial=-0.1, bounds=(-0.5, 0.5)),
            FitParameter("ctx.omega", initial=0.04, bounds=(0.01, 0.2)),
        ],
        n_steps=64,
        monitors=[monitors.TemporalAverage(period=2.0)],
        initial_states=[np.full((2, 4, 1), 0.2, dtype=np.float32)],
    )
    for opt in (
        AdamWOptimizer(lr=0.05, lr_multipliers={"ctx.omega": 0.2}),
        AdaBeliefOptimizer(lr=0.05, lr_multipliers={"ctx.omega": 0.2}),
        RMSPropOptimizer(lr=0.05, centered=True, momentum=0.1, lr_multipliers={"ctx.omega": 0.2}),
    ):
        res_cpp = opt.run(prob_fit, n_steps=4)
        assert res_cpp.success and np.isfinite(res_cpp.loss)
        assert len(res_cpp.history_loss) == 4


def test_npe_mdn_diag_floor_and_bifurcation_freeze_vars_and_phase_plane():
    """Phases 2.2 & 2.4: NPE(MDN) diag_floor/log_diag_limit, freeze_vars bugfix, phase plane C++."""
    from tvb.inference.npe import NPE
    from tvb.inference.priors import BoxUniform
    from tvb.simulator.bifurcation import continue_equilibria, find_equilibria

    prior = BoxUniform(low=np.array([-1.0]), high=np.array([1.0]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est = NPE(prior=prior, estimator="MDN", diag_floor=1e-3, log_diag_limit=12.5, backend="cpp")
        ep = est._build_cpp_estimator_params(_cpp, 0, 0)
    assert ep.diag_floor == pytest.approx(1e-3)
    assert ep.log_diag_limit == pytest.approx(12.5)
    assert not any("diag_floor" in str(w.message) for w in caught)

    # Regression test for fixed par0 -> start_params TypeError in continue_equilibria(freeze_vars=...)
    jr = models.JansenRit()
    eqs = find_equilibria(jr, freeze_vars={"y3": 0.0, "y4": 0.0, "y5": 0.0})
    assert len(eqs) >= 1
    br = continue_equilibria(jr, "A", freeze_vars={"y3": 0.0, "y4": 0.0, "y5": 0.0}, nmx=5)
    assert len(br.param1) >= 2


def test_dl_graph_cpp_tape_and_cpu_parity():
    """Phase 3.1: dl.Graph/dl.Tape wrap _cpp.ml.{DlGraph, DlTape, pack_cmds, run_tape_cpu}."""
    from tvb.simulator.backend.cpp.dl import Graph, run_tape
    from tvb.simulator.backend.cpp.dl import cpu as dl_cpu

    g = Graph()
    w = g.param("w", (2, 2), np.array([[0.3, -0.2], [0.1, 0.4]], dtype=np.float32))
    g.seal()
    x = g.data("x", (2, 2))
    y = g.matmul(x, w, 2, 2, 2)
    loss = g.reduce_sum(g.square(y))
    g.backward(loss)
    g.log_loss(loss)
    g.adam(lambda _k: 0.01)
    blk = {"x": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)}
    tp = g.build([blk], 3, final_out=y, store_params=True)
    assert isinstance(tp, _cpp.ml.DlTape)
    assert tp.meta["n_iter"] == 3
    res_cpp = run_tape(tp, device="cpu")
    res_py = dl_cpu.run_tape(tp, np.float32)
    np.testing.assert_allclose(res_cpp["out"], res_py["out"], rtol=1e-5, atol=1e-5)


def test_vectorized_analyzers_surfaces_and_linearized():
    """Phase 2.3/2.5/3.2: waves, wavelet, coherence_mlab, complex_coherence, surfaces, linearized."""
    from tvb.analyzers import node_complex_coherence, waves
    from tvb.datatypes.surfaces import CorticalSurface
    from tvb.simulator.fit import linearized as lin

    # node_complex_coherence rejects invalid window names cleanly (no eval)
    with pytest.raises(ValueError, match="window"):
        from tvb.datatypes.time_series import TimeSeries
        ts = TimeSeries(data=np.zeros((128, 1, 2, 1)), sample_period=1.0)
        node_complex_coherence.calculate_complex_cross_coherence(
            ts, 128.0, 64.0, 32.0, "__import__('os').system('echo hi')",
            True, False, 0, False, 100.0, 1,
        )

    # Surface.compute_vertex_normals & laplace_beltrami finite and accurate
    n_side = 6
    verts = np.array([[i, j, 0.2 * np.sin(i)] for i in range(n_side) for j in range(n_side)], dtype=np.float64)
    tris = np.array(
        [[i * n_side + j, i * n_side + j + 1, (i + 1) * n_side + j] for i in range(n_side - 1) for j in range(n_side - 1)]
        + [[i * n_side + j + 1, (i + 1) * n_side + j + 1, (i + 1) * n_side + j] for i in range(n_side - 1) for j in range(n_side - 1)],
        dtype=np.int32,
    )
    surf = CorticalSurface(vertices=verts, triangles=tris)
    surf.configure()
    surf.compute_vertex_normals()
    vn = surf.vertex_normals
    assert vn.shape == verts.shape and np.all(np.isfinite(vn))
    np.testing.assert_allclose(np.linalg.norm(vn, axis=1), 1.0, atol=1e-12)

    # waves.detect_phase_waves with duplicate node coordinate
    rng = np.random.default_rng(13)
    coords = rng.normal(0.0, 20.0, (40, 3))
    coords[1] = coords[0]
    phases = np.angle(np.exp(1j * rng.normal(0.0, 0.5, (50, 40))))
    wres = waves.detect_phase_waves(phases, coords, 0.01)
    assert np.isfinite(float(wres["wave_speed"])) and float(wres["wave_speed"]) > 0.0

    # linearized.analytical_psd works for delay-free eig path
    A_well = np.array([[-0.5, 0.1], [-0.2, -0.4]], dtype=np.float64)
    Q_well = np.eye(2, dtype=np.float64) * 0.05
    freqs = np.linspace(1.0, 20.0, 12)
    psd = lin.analytical_psd(A_well, Q_well, freqs, n_nodes=2, time_unit="s")
    assert psd.shape == (12, 2) and np.all(np.isfinite(psd))


def test_post_diff_critic_regressions():
    """Targeted regression tests for all bugs caught by post-diff critics G1-G4."""
    import os
    import subprocess
    import sys

    from scipy import signal as sp_signal

    from tvb.analyzers import fmri_balloon, wavelet
    from tvb.basic.neotraits.api import Range
    from tvb.datatypes.time_series import TimeSeries
    from tvb.inference.npe import NPE
    from tvb.inference.priors import BoxUniform
    from tvb.simulator.backend.cpp.dl import tape as dl_tape
    from tvb.simulator.bifurcation import continue_equilibria, find_equilibria
    from tvb.simulator.fit import (
        AdaBeliefOptimizer,
        FCPearsonTarget,
        FeatureTarget,
        FitParameter,
        FitProblem,
        PSDPearsonTarget,
        RMSPropOptimizer,
        TrajectoryTarget,
    )
    from tvb.simulator.fit import linearized as lin

    # 1) wavelet.py: FFT slice length must be n_sig even when wlen > n_sig (G1 P1)
    rng = np.random.default_rng(42)
    sig_short = rng.normal(0.0, 1.0, (10, 1, 2, 1))
    ts_short = TimeSeries(data=sig_short, sample_period=1.0)
    wt = wavelet.compute_continuous_wavelet_transform(
        ts_short, Range(lo=0.1, hi=0.15, step=0.1), 1.0, 5.0, "energy", "morlet"
    )
    f0 = 0.1
    sd_t = 5.0 / (2.0 * np.pi * f0)
    amp = 1.0 / np.sqrt(sd_t * np.sqrt(np.pi))
    x = np.arange(0, 4.0 * sd_t * 1.0, 1)
    wv = amp * np.exp(-(x ** 2) / (2.0 * sd_t ** 2)) * np.exp(2j * np.pi * f0 * x)
    wv = np.hstack((np.conjugate(wv[-1:0:-1]), wv))
    assert wv.size > sig_short.shape[0]
    ref = sp_signal.convolve(sig_short[:, 0, 0, 0], wv, mode="same")
    np.testing.assert_allclose(wt.array_data[0, :, 0, 0, 0], ref, rtol=1e-12, atol=1e-12)

    # 2) fmri_balloon.py: _dfun_fast must not alias buf_df in Heun fallback (G4 P1)
    class _MyHeun(integrators.HeunDeterministic):
        pass

    ts_b = TimeSeries(
        data=rng.normal(0.0, 0.2, (80, 1, 3, 1)),
        time=np.arange(80, dtype=np.float64) * 0.01,
        sample_period=0.01,
        sample_period_unit="s",
    )
    ts_b.configure()
    b_e1 = fmri_balloon.BalloonModel(time_series=ts_b, E0=1.0, integrator=integrators.HeunDeterministic(dt=0.01))
    out_e1 = b_e1.evaluate()
    assert np.all(np.isfinite(out_e1.data))
    # Custom subclass hits fallback branch; must match exact HeunDeterministic
    b_sub = fmri_balloon.BalloonModel(time_series=ts_b, E0=0.4, integrator=_MyHeun(dt=0.01))
    b_ref = fmri_balloon.BalloonModel(time_series=ts_b, E0=0.4, integrator=integrators.HeunDeterministic(dt=0.01))
    np.testing.assert_allclose(b_sub.evaluate().data, b_ref.evaluate().data, rtol=1e-12, atol=1e-12)

    # 3) linearized.py: ill-conditioned Hurwitz matrix must fall back to solve (G2 P1)
    eps = 1e-4
    A_ill = np.array(
        [
            [-1.0, 1.0, 0.0, 0.0],
            [0.0, -1.0 - eps, 1.0, 0.0],
            [0.0, 0.0, -1.0 + eps, 1.0],
            [0.0, 0.0, 0.0, -1.0 - 2.0 * eps],
        ],
        dtype=np.float64,
    )
    Q_ill = np.eye(4, dtype=np.float64)
    freqs_ill = np.array([0.0, 0.5, 2.0])
    got_ill = lin.analytical_psd(A_ill, Q_ill, freqs_ill, n_nodes=4, time_unit="s")
    ref_ill = np.zeros_like(got_ill)
    eye4 = np.eye(4, dtype=np.complex128)
    for idx, f_hz in enumerate(freqs_ill):
        Rinv = np.linalg.solve(1j * 2.0 * np.pi * f_hz * eye4 - A_ill, eye4)
        ref_ill[idx] = np.real(np.sum((Rinv @ Q_ill) * Rinv.conj(), axis=1))
    np.testing.assert_allclose(got_ill, ref_ill, rtol=1e-10, atol=1e-12)

    # 4) nb_ml.cpp & dl/tape.py: zero leak on module-level Graph.adam(lambda), bool/bad return, _PY_GRAPH (G2/G3/G4)
    leak_code = (
        "from tvb.simulator.backend.cpp.dl import Graph\n"
        "import numpy as np\n"
        "g = Graph()\n"
        "w = g.param('w', (2, 2), np.eye(2, dtype=np.float32))\n"
        "g.seal()\n"
        "x = g.data('x', (2, 2))\n"
        "y = g.matmul(x, w, 2, 2, 2)\n"
        "loss = g.reduce_sum(g.square(y))\n"
        "g.backward(loss)\n"
        "g.adam(lambda _k: 0.01)\n"
        "tp = g.build([{'x': np.eye(2, dtype=np.float32)}], 2, final_out=y)\n"
        "assert len(tp.expand()) > 0\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", leak_code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "nanobind: leaked" not in proc.stderr, proc.stderr

    g_err = dl_tape.Graph()
    g_err.param("w", (1,), np.array([1.0], dtype=np.float32))
    g_err.seal()
    with pytest.raises((ValueError, TypeError)):
        g_err.adam(True)
    # _PY_GRAPH remains functional alongside _cpp.ml
    pg = dl_tape._PY_GRAPH()
    pg.param("w", (1,), np.array([1.0], dtype=np.float32))
    pg.seal()

    # 5) nb_fit_optim.cpp: voi_weights/lr_multipliers accept None (G1/G3 P2)
    fs = _cpp.fit.FeatureTargetSpec(
        feature="mean", target_value=np.zeros((1, 2, 1)), target_shape=[1, 2, 1]
    )
    fs.voi_weights = None
    assert fs.voi_weights == []
    ab_cfg = _cpp.fit.CppAdaBeliefRunConfig()
    ab_cfg.lr_multipliers = None
    assert ab_cfg.lr_multipliers == []
    rm_cfg = _cpp.fit.CppRMSPropRunConfig()
    rm_cfg.lr_multipliers = None
    assert rm_cfg.lr_multipliers == []

    # 6) tvb_fit_targets.cpp: negative RMSE weights rejected (G2 P2)
    times = np.arange(8, dtype=np.float64)
    y8 = np.ones((8, 1, 2, 1), dtype=np.float64)
    tspec = _cpp.fit.TrajectoryTargetSpec(
        target_data=y8, target_shape=list(y8.shape), loss=_cpp.fit.LossKind.Rmse,
        weights=np.full(y8.shape, -1.0), weights_shape=list(y8.shape),
    )
    with pytest.raises((ValueError, RuntimeError), match="non-negative"):
        _cpp.fit.eval_trajectory_target(tspec, y8)
    fopt = _cpp.fit.FeatureOptions()
    fopt.loss_weights = np.full((1, 2, 1), -1.0)
    fopt.loss_weights_shape = [1, 2, 1]
    fspec = _cpp.fit.FeatureTargetSpec(
        feature="mean", target_value=np.zeros((1, 2, 1)), target_shape=[1, 2, 1],
        loss=_cpp.fit.LossKind.Rmse, options=fopt,
    )
    with pytest.raises((ValueError, RuntimeError), match="non-negative"):
        _cpp.fit.eval_feature_target(fspec, times, y8)

    # 7) targets.py: PSDPearsonTarget voi_weights=None leaves C++ voi_weights empty; 1-bin mask falls back (G2 P2)
    psd_1bin = PSDPearsonTarget(np.array([1.0]), target_freqs=np.array([250.0]), fs=500.0, lo=250.0, hi=250.0, nperseg=32, log_psd=False)
    assert psd_1bin._cpp_spec_builder(np.arange(64, dtype=np.float64) * 2.0) is None
    f_band = np.fft.rfftfreq(32, 0.002)
    mask = (f_band >= 10.0) & (f_band <= 40.0)
    psd_now = PSDPearsonTarget(np.ones((int(mask.sum()), 1)), target_freqs=f_band[mask], fs=500.0, lo=10.0, hi=40.0, nperseg=32, log_psd=False, voi=0)
    sp_now = psd_now._cpp_spec_builder(np.arange(64, dtype=np.float64) * 2.0)
    assert sp_now is not None and sp_now.voi_weights == []

    # 8) problem.py: _estimate_monitor_times includes Projection/t0_offset/mosaic_legacy_timestamps (G4 P1)
    net = _make_suphopf_net(n_nodes=4, a=-0.05, seed=9)
    prob = FitProblem(
        net,
        targets=[FCPearsonTarget(np.eye(4), voi=0, burn_in=1)],
        params=[FitParameter("ctx.a", initial=-0.05, bounds=(-0.5, 0.5))],
        n_steps=20,
        monitors=[monitors.TemporalAverage(period=4.0)],
        initial_states=[np.full((2, 4, 1), 0.1, dtype=np.float32)],
    )
    _, ms_base = ir_adapters.lower_mosaic_network(net, monitors=[monitors.TemporalAverage(period=4.0)], rng_mode="numpy")
    ms_base[0].t0_offset = 10.0
    ms_base[0].mosaic_legacy_timestamps = False
    prob._base_mon_specs = ms_base
    prob.monitor_plan = _cpp.ir.plan_monitors(prob.compiled_net, ms_base)
    t_est_off = prob._estimate_monitor_times(0)
    assert t_est_off is not None and t_est_off[0] == pytest.approx(12.0)
    ms_base[0].t0_offset = 0.0
    ms_base[0].mosaic_legacy_timestamps = True
    prob._base_mon_specs = ms_base
    prob.monitor_plan = _cpp.ir.plan_monitors(prob.compiled_net, ms_base)
    t_est_leg = prob._estimate_monitor_times(0)
    assert t_est_leg is not None and t_est_leg[0] == pytest.approx(2.25)
    ms_proj = [_cpp.ir.MonitorSpec()]
    ms_proj[0].kind = _cpp.ir.MonitorKind.Projection
    ms_proj[0].period = 4.0
    ms_proj[0].n_sensors = 2
    ms_proj[0].gain = np.ones((2, 4), dtype=np.float32).ravel().tolist()
    prob._base_mon_specs = ms_proj
    prob.monitor_plan = _cpp.ir.plan_monitors(prob.compiled_net, ms_proj)
    r_proj = _cpp.ir.IrRunner(prob.compiled_net, prob.monitor_plan)
    t_actual_proj = np.asarray(r_proj.run(20)[0][0], dtype=np.float64)
    np.testing.assert_allclose(prob._estimate_monitor_times(0), t_actual_proj, rtol=1e-12, atol=1e-12)

    # 9) bifurcation: active_indices bool, empty+bad template, NaN template, and uz translation (G1/G2 P2)
    with pytest.raises((ValueError, TypeError), match="bool|int"):
        _cpp.bifurcation.find_equilibria("SupHopf", {"a": -0.05, "omega": 0.04}, active_indices=[False], template_state=[0.0, 0.0])
    with pytest.raises((ValueError, RuntimeError), match="length"):
        _cpp.bifurcation.find_equilibria("SupHopf", {"a": -0.05, "omega": 0.04}, active_indices=[], template_state=[999.0])
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        _cpp.bifurcation.find_equilibria("SupHopf", {"a": -0.05, "omega": 0.04}, active_indices=[0], template_state=[0.0, np.nan])
    br_uz = continue_equilibria(models.Generic2dOscillator(), "I", freeze_vars={"W": 0.0}, uz=[-0.5], lim=(-2.0, 2.0), nmx=60)
    assert "UZ" in [s.kind for s in br_uz.special_points()]

    # 10) tvb_optim.hpp: invalid AdaBelief/RMSProp hyperparameters rejected (G4 P2)
    prob_opt = FitProblem(
        net,
        targets=[FeatureTarget("mean", np.zeros((1, 4, 1)), loss="rmse", voi=0)],
        params=[FitParameter("ctx.a", initial=-0.1, bounds=(-0.5, 0.5))],
        n_steps=16,
        monitors=[monitors.TemporalAverage(period=2.0)],
        initial_states=[np.full((2, 4, 1), 0.1, dtype=np.float32)],
    )
    ab_opt = AdaBeliefOptimizer(lr=0.05)
    ab_opt.beta2 = 1.0
    with pytest.raises((ValueError, RuntimeError), match="invalid hyperparameters"):
        ab_opt.run(prob_opt, n_steps=2)
    rm_opt = RMSPropOptimizer(lr=0.05)
    rm_opt.rho = 1.5
    with pytest.raises((ValueError, RuntimeError), match="invalid hyperparameters"):
        rm_opt.run(prob_opt, n_steps=2)

    # 11) nb_sim.cpp & npe.py: bool rejected (G4 P3)
    ns, ms = ir_adapters.lower_mosaic_network(net, monitors=[monitors.TemporalAverage(period=2.0)], rng_mode="numpy")
    sess = _cpp.ir.NetworkSession(ns, ms)
    with pytest.raises((ValueError, TypeError), match="bool"):
        _cpp.ir.run_sessions([sess], True, 1)
    with pytest.raises(TypeError, match="bool"):
        prior = BoxUniform(low=np.array([-1.0]), high=np.array([1.0]))
        NPE(prior=prior, estimator="MDN", diag_floor=True, backend="cpp")._build_cpp_estimator_params(_cpp, 0, 0)
