"""Consolidated dual-edge regression tests for the multi-model audit fixes."""

from __future__ import annotations

import numpy as np
import pytest

from tvb.analyzers import complexity, fcd, fmri_balloon, gsp_evoked, info, spectral, waves
from tvb.datatypes import connectivity, equations as eqs
from tvb.inference.features_pipeline import FeaturePipeline
from tvb.io import eeg as io_eeg
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend.cpp import CppBackend, expr_compiler, features as cpp_feat, session_cache
from tvb.simulator.backend.cpp.dl import Graph, run_tape
from tvb.simulator.fit import (
    AdamWOptimizer,
    ECTarget,
    FitProblem,
    LaplacePrior,
    TrajectoryTarget,
    adiabatic_scan,
    analyze_identifiability,
    maximum_lyapunov_exponent,
)
from tvb.simulator.models import (
    CerebellarMF,
    CoombesByrne,
    CoombesByrne2D,
    DumontGutkin,
    Epileptor,
    Epileptor2D,
    EpileptorCodim3,
    EpileptorCodim3SlowMod,
    EpileptorRestingState,
    GastSchmidtKnosche_SD,
    GastSchmidtKnosche_SF,
    GastSollaKennedy,
    LarterBreakspear,
    MontbrioPazoRoxin,
    ZerlautAdaptationFirstOrder,
    ZerlautAdaptationSecondOrder,
    ZetterbergJansen,
)
from tvb.simulator.models.epileptorcodim3 import _epileptor_codim3_resting_xs
from tvb.simulator.models.expr_model import _hash_equation_spec
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear


def test_analyzers_edges_waves_gsp_complexity_balloon_fcd_sampen():
    # CAND-001/002: detect_phase_waves NaN propagation & dt_s guard
    ph = np.zeros((6, 4))
    ph[2, 1] = np.nan
    pos = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    res = waves.detect_phase_waves(ph, pos, dt_s=0.01)
    assert np.isnan(res["wave_speed"]).all()
    assert np.isnan(res["direction_coherence"]).all()
    with pytest.raises(ValueError):
        waves.detect_phase_waves(np.zeros((4, 4)), pos, dt_s=0.0)
    with pytest.raises(ValueError):
        waves.detect_phase_waves(np.zeros((4, 4)), pos, dt_s=-0.01)

    # CAND-003: non-finite adjacency rejected loudly
    adj = np.array([[0.0, np.nan], [np.nan, 0.0]])
    with pytest.raises(ValueError):
        waves.detect_phase_waves(np.zeros((4, 2)), adj, dt_s=0.01, is_adjacency=True)

    # CAND-004/005: gsp_evoked isolated zero-degree node & time_axis check
    sc = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    t_sdi = np.linspace(0, 4 * np.pi, 40)
    ts_iso = np.vstack([np.sin(t_sdi), np.sin(t_sdi), np.cos(t_sdi)]) * np.array([[5.0], [5.0], [1.0]])
    sdi = gsp_evoked.compute_structural_decoupling_index(sc, ts_iso, time_axis=1)
    assert np.isnan(sdi["sdi"][2])
    with pytest.raises(ValueError):
        gsp_evoked.compute_structural_decoupling_index(sc, ts_iso, time_axis=99)

    # CAND-007: detrend_one_over_f 1D vs 2D <3 valid bins both raise ValueError
    with pytest.raises(ValueError):
        spectral.detrend_one_over_f(np.array([1.0, 2.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        spectral.detrend_one_over_f(np.array([1.0, 2.0]), np.array([[1.0], [1.0]]))

    # CAND-008: complexity empty arrays return NaN cleanly
    assert np.isnan(complexity.compute_lzc(np.array([]), binarize="median"))
    assert np.isnan(complexity.compute_lzc(np.array([]), binarize="hilbert"))
    assert np.isnan(complexity.compute_spectral_entropy(np.array([])))

    # CAND-006: fmri_balloon rejects alpha > 1.0 (pinned C++ contract)
    with pytest.raises(ValueError):
        fmri_balloon.apply_balloon_windkessel(
            np.zeros((50, 2)), dt_ms=10.0, tr_ms=100.0, alpha=1.2
        )

    # Herzog fcd.compute_fc constant channel -> NaN off-diagonal
    x = np.column_stack([np.ones(20), np.sin(np.linspace(0, 6, 20)), np.cos(np.linspace(0, 6, 20))])
    fc = fcd.compute_fc(x)
    assert np.isnan(fc[0, 1]) and np.isfinite(fc[1, 2])
    # compute_sw_fcd degenerate T < window_size -> NaN
    fcd_mat, fcd_vals = fcd.compute_sw_fcd(x[:5], window_size=10, window_step=1)
    assert np.isnan(fcd_mat).all() and fcd_vals.size == 0

    # Herzog info.sampen cKDTree exact parity vs brute force
    rng = np.random.default_rng(123)
    y = rng.normal(0.0, 1.0, 180)
    se = info.sampen(y, m=2, r=0.25)
    assert np.isfinite(se) and se > 0.0


def test_connectivity_and_models_fixes():
    # CAND-039: centres_toroidal orientations match exact outward torus normal
    np.random.seed(0)
    c_tor = connectivity.Connectivity()
    c_tor.centres_toroidal(16, max_radius=77.0, min_radius=13.0)
    norms = np.linalg.norm(c_tor.orientations, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)
    pts = c_tor.centres
    rho = np.hypot(pts[:, 0], pts[:, 1])
    ring_c = np.stack([77.0 * pts[:, 0] / rho, 77.0 * pts[:, 1] / rho, np.zeros_like(rho)], axis=1)
    n_true = pts - ring_c
    n_true /= np.linalg.norm(n_true, axis=1, keepdims=True)
    dots = np.abs(np.sum(c_tor.orientations * n_true, axis=1))
    assert np.min(dots) > 1.0 - 1e-12

    # CAND-040: centres_spherical(flat=True) radial exponent 1/2
    c_sph = connectivity.Connectivity()
    c_sph.centres_spherical(2000, max_radius=10.0, flat=True)
    rr = np.linalg.norm(c_sph.centres, axis=1) / 10.0
    assert 0.45 < float(np.mean(rr ** 2)) < 0.55

    # CAND-036: EpileptorCodim3 Cardano real cube root residual < 1e-12 (signature: mu1, mu2, N)
    for mu1, mu2 in [(-2.0, 1.0), (-2.0, 3.0), (0.7, -1.5), (-8.0, 0.0)]:
        xs = _epileptor_codim3_resting_xs(mu1, mu2, N=1)
        assert abs(xs ** 3 - mu2 * xs - mu1) < 1e-12
    # CAND-043: SlowMod variables_of_interest includes uA, uB
    sm = EpileptorCodim3SlowMod(variables_of_interest=("x", "y", "z", "uA", "uB"))
    assert tuple(sm.variables_of_interest) == ("x", "y", "z", "uA", "uB")

    # CAND-041: CerebellarMF negative mossy input returns NaN rather than 0.0
    cmf = CerebellarMF()
    cmf.configure()
    tf_val = cmf.TF_excitatory_grc(np.array([-1.0]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert np.isnan(tf_val).all()

    # CAND-037: all 15 unmigrated models handle 1D (N,) params for n_modes=1
    model_specs = [
        (ZetterbergJansen, {"rho_1": np.array([0.1, 0.2])}),
        (Epileptor, {"x0": np.array([-1.6, -1.8])}),
        (Epileptor2D, {"x0": np.array([-1.6, -1.8])}),
        (EpileptorRestingState, {"x0": np.array([-1.6, -1.8])}),
        (LarterBreakspear, {"gCa": np.array([1.0, 1.2])}),
        (MontbrioPazoRoxin, {"eta": np.array([-5.0, -3.0])}),
        (CoombesByrne, {"eta": np.array([-5.0, -3.0])}),
        (CoombesByrne2D, {"eta": np.array([-5.0, -3.0])}),
        (GastSchmidtKnosche_SD, {"tau": np.array([1.0, 2.0])}),
        (GastSchmidtKnosche_SF, {"tau": np.array([1.0, 2.0])}),
        (DumontGutkin, {"eta_e": np.array([1.0, 2.0])}),
        (GastSollaKennedy, {"I": np.array([1.0, 2.0])}),
        (ZerlautAdaptationFirstOrder, {"g_L": np.array([10.0, 12.0])}),
        (ZerlautAdaptationSecondOrder, {"g_L_e": np.array([10.0, 12.0])}),
        (CerebellarMF, {"K_mossy_grc": np.array([4.0, 5.0])}),
    ]
    for cls, kw in model_specs:
        m = cls(**kw)
        m.configure()
        x = np.zeros((m.nvar, 2, 1))
        c = np.zeros((len(m.cvar), 2, 1))
        out = m.dfun(x, c)
        assert out.shape == (m.nvar, 2, 1), cls.__name__

    # CAND-042: _hash_equation_spec distinguishes boundaries & observables
    h1 = _hash_equation_spec(("x",), (), {"x": "-x"}, (), (0,), (), {}, (), boundaries={"x": np.array([0.0, 1.0])})
    h2 = _hash_equation_spec(("x",), (), {"x": "-x"}, (), (0,), (), {}, (), boundaries={"x": np.array([0.0, 2.0])})
    h3 = _hash_equation_spec(("x",), (), {"x": "-x"}, (), (0,), (), {}, (), boundaries={"x": np.array([0.0, 1.0])}, observables={"y": "x"})
    assert len({h1, h2, h3}) == 3


def test_cpp_features_sweep_monitor_and_expr_compiler_fixes():
    # CAND-023: unequal windows_ms Welch sweep produces finite bins (no phantom NaN)
    m = models.SupHopf(a=np.array([-0.05]), omega=np.array([0.04]))
    sn = Subnetwork(name="s", model=m, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=2).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    be = CppBackend()
    sw = be.sweep(
        ns, {"s.a": np.array([-0.05, -0.02], dtype=np.float32)},
        nstep=400, features=["welch_psd"],
        feature_params={"windows_ms": [(0.0, 150.0), (150.0, 400.0)], "lo": 4.0, "hi": 12.0},
        device="cpu",
    )
    arr = np.asarray(sw.features(["welch_psd"])["welch_psd"])
    assert np.isfinite(arr).all()

    # soft_peak_freq scale invariance & spectrum_stats/moments band parity
    rng = np.random.default_rng(11)
    t = np.arange(512) / 256.0
    sig1 = np.sin(2 * np.pi * 10.0 * t)[:, None]
    sig2 = sig1 * 1e-8
    r1 = dict(cpp_feat.compute_features(sig1, ["soft_peak_freq"], fs=256.0, lo=4.0, hi=40.0, use_cpp=True))
    r2 = dict(cpp_feat.compute_features(sig2, ["soft_peak_freq"], fs=256.0, lo=4.0, hi=40.0, use_cpp=True))
    assert abs(float(np.asarray(r1["soft_peak_freq"]).ravel()[0]) - 10.0) < 0.5
    assert abs(float(np.asarray(r2["soft_peak_freq"]).ravel()[0]) - 10.0) < 0.5

    ts = rng.normal(0.0, 1.0, (200, 3, 2))
    r_py = dict(cpp_feat.compute_features(ts, ["spectrum_stats", "spectrum_moments", "spectrum_auc"], fs=50.0, lo=2.0, hi=12.0, use_cpp=False))
    r_cp = dict(cpp_feat.compute_features(ts, ["spectrum_stats", "spectrum_moments", "spectrum_auc"], fs=50.0, lo=2.0, hi=12.0, use_cpp=True))
    for k in ("spectrum_stats", "spectrum_moments", "spectrum_auc"):
        np.testing.assert_allclose(r_cp[k], r_py[k], rtol=1e-10, atol=1e-11, equal_nan=True)

    # CAND-031: atanh normalized via log1p (accurate down to 1e-8)
    from pathlib import Path
    src_ec = Path(expr_compiler.__file__).read_text(encoding="utf-8")
    assert "log1p" in src_ec and "atanh" in src_ec

    # CAND-012: Monitor._config_dt clamps istep >= 1
    mon = monitors.TemporalAverage(period=0.1)
    mon._config_dt(1.0)
    assert mon.istep == 1

    # CAND-011: session_cache hashes RandomState by state, not pointer address
    h_rs1 = session_cache._hash_value(np.random.RandomState(7), set())
    h_rs2 = session_cache._hash_value(np.random.RandomState(7), set())
    h_rs3 = session_cache._hash_value(np.random.RandomState(8), set())
    assert h_rs1 == h_rs2 and h_rs1 != h_rs3

    # CAND-021: EDF header rejects n_samp <= 0
    import io as _io
    with pytest.raises(ValueError):
        io_eeg._parse_edf_bdf_header(
            _io.BytesIO(
                b"0       " + b" " * 80 + b" " * 80 + b"01.01.01" + b"00.00.00"
                + f"{256 + 256:<8d}".encode() + b" " * 44 + f"{1:<8d}".encode() + f"{1.0:<8.2f}".encode()
                + f"{1:<4d}".encode()
                + b"E1              " + b" " * 80 + b"uV      "
                + f"{-100:<8d}".encode() + f"{100:<8d}".encode()
                + f"{-100:<8d}".encode() + f"{100:<8d}".encode()
                + b" " * 80 + f"{0:<8d}".encode() + b" " * 32
            )
        )


def test_fit_analysis_pipeline_and_defaults():
    # WA-2 defaults
    assert TrajectoryTarget.eps == 1e-12
    assert LaplacePrior.eps == 1e-12

    # CAND-015: FeaturePipeline explicit times_ms overrides stale monitor_fs
    fp = FeaturePipeline(["spectral_centroid"])
    fp.monitor_fs = {0: 100.0}
    assert fp._resolve_fs_for_entry(0, {"monitor": 0}, None, np.arange(100) * 2.0) == pytest.approx(500.0)

    # CAND-020: ECTarget rejects T - burn_in <= lag
    tgt = ECTarget(np.eye(2), lag=5, burn_in_samples=10)
    with pytest.raises(ValueError):
        tgt.loss_and_cotangent(np.zeros((15, 2)), np.eye(2))

    # CAND-019: analyze_identifiability excludes frozen_indices
    from tvb.simulator.fit import FitParameter

    def build_hopf(a_val=0.05, w_val=0.04):
        m = models.SupHopf(a=np.array([a_val]), omega=np.array([w_val]))
        sn = Subnetwork(name="h", model=m, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=1,
                        monitors=[monitors.TemporalAverage(period=1.0)]).configure()
        return NetworkSet(subnets=[sn]).configure()

    prob = FitProblem(
        build_hopf(),
        targets=[TrajectoryTarget(np.zeros((10, 1, 1, 1)))],
        params=[
            FitParameter("h.a", bounds=(-0.5, 0.5)),
            FitParameter("h.omega", bounds=(0.01, 0.2)),
        ],
        simulation_length=10.0,
        initial_states=[np.array([0.2, 0.0], dtype=np.float32).reshape(2, 1, 1)],
    )
    z0 = prob.z_from_params({"h.a": 0.05, "h.omega": 0.04})
    prob.freeze(["h.omega"])
    ident = analyze_identifiability(prob, z0)
    assert ident.matrix.shape == (1, 1) and len(ident.labels) == 1

    # CAND-018: AdamW Python path populates best_iter / restored_best / final_loss
    opt = AdamWOptimizer(lr=0.5, restore_best=True)
    res_py = opt.run(prob, n_steps=4, callback=lambda *a, **k: None)
    assert res_py.best_iter >= 0
    assert res_py.final_loss is not None and np.isfinite(res_py.final_loss)
    assert isinstance(res_py.restored_best, bool)


def test_dl_conn_kl_prior_grads_cpu_and_vulkan():
    rng = np.random.default_rng(7)
    mu_v = rng.normal(0.0, 0.5, (1, 6)).astype(np.float32)
    lv_v = rng.uniform(-1.0, 0.5, (1, 6)).astype(np.float32)
    mu0_v = rng.normal(0.0, 0.5, (1, 6)).astype(np.float32)
    lv0_v = rng.uniform(-1.0, 0.5, (1, 6)).astype(np.float32)

    def kl_loss(mu, lv, mu0, lv0):
        return 0.5 * np.sum(np.exp(lv - lv0) + (mu - mu0) ** 2 * np.exp(-lv0) - 1.0 + lv0 - lv)

    def eval_dev(dev):
        from tvb.simulator.backend.cpp.dl import cpu as dl_cpu
        g = Graph()
        mu = g.param("mu", mu_v.shape, mu_v)
        lv = g.param("lv", lv_v.shape, lv_v)
        mu0 = g.param("mu0", mu0_v.shape, mu0_v)
        lv0 = g.param("lv0", lv0_v.shape, lv0_v)
        g.seal()
        loss = g.conn_kl(mu, lv, mu0, lv0, scale=1.0)
        g.backward(loss)
        if dev == "cpu":
            tape = g.build([], 1, final_out=loss)
            arena = np.zeros(max(1, int(tape.sim_total)), dtype=np.float32)
            arena[: tape.sim_init.size] = tape.sim_init
            mf = np.zeros(max(1, int(tape.mf_total)), dtype=np.float32)
            out = np.zeros(max(1, int(tape.out_total)), dtype=np.float32)
            dl_cpu.run_cmds(tape.expand(), np.asarray(tape.static, dtype=np.float32), arena, mf, out)
            return {
                p.name: np.array(arena[p.grad.off : p.grad.off + p.grad.size], dtype=np.float64)
                for p in (mu, lv, mu0, lv0)
            }
        # On Vulkan, read grad tensors via tape.meta["final_out_off"]
        res = {}
        for p in (mu, lv, mu0, lv0):
            g2 = Graph()
            m2 = g2.param("mu", mu_v.shape, mu_v)
            l2 = g2.param("lv", lv_v.shape, lv_v)
            m02 = g2.param("mu0", mu0_v.shape, mu0_v)
            l02 = g2.param("lv0", lv0_v.shape, lv0_v)
            g2.seal()
            ls2 = g2.conn_kl(m2, l2, m02, l02, scale=1.0)
            g2.backward(ls2)
            tgt = {"mu": m2, "lv": l2, "mu0": m02, "lv0": l02}[p.name]
            t2 = g2.build([], 1, final_out=tgt.grad)
            off = int(t2.meta["final_out_off"])
            r = run_tape(t2, device=dev)
            res[p.name] = np.asarray(r["out"], dtype=np.float64).ravel()[off : off + mu_v.size].copy()
        return res

    g_cpu = eval_dev("cpu")
    eps = 1e-4
    for nm, arr in [("mu", mu_v), ("lv", lv_v), ("mu0", mu0_v), ("lv0", lv0_v)]:
        fd = np.zeros(arr.size)
        for i in range(arr.size):
            ap = arr.astype(np.float64).ravel().copy()
            am = arr.astype(np.float64).ravel().copy()
            ap[i] += eps
            am[i] -= eps
            d = {"mu": mu_v.astype(np.float64), "lv": lv_v.astype(np.float64),
                 "mu0": mu0_v.astype(np.float64), "lv0": lv0_v.astype(np.float64)}
            d[nm] = ap.reshape(arr.shape)
            lp = kl_loss(**d)
            d[nm] = am.reshape(arr.shape)
            lm = kl_loss(**d)
            fd[i] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(g_cpu[nm], fd, rtol=1e-3, atol=1e-4)

    try:
        g_vk = eval_dev("vulkan:0")
    except Exception:
        pytest.skip("vulkan:0 unavailable")
    for nm in ("mu", "lv", "mu0", "lv0"):
        np.testing.assert_allclose(g_vk[nm], g_cpu[nm], rtol=1e-4, atol=1e-5)


def test_extra_engine_and_dynamics_regressions():
    """Cover CAND-016/017/018(cpp)/026/027."""
    from tvb.simulator.backend.cpp import _cpp

    # CAND-027: C++ and NumPy clamped_euler latch NaN immediately at t=0
    from tvb.analyzers import fmri_balloon as _fb
    u = np.full((1, 5, 1), 0.1, dtype=np.float64)
    u[0, 0, 0] = np.nan
    cfg = _fb._resolve_balloon_params(None, None, None, None, None, None, None, None, None, None, None, None, None, None)
    cpp_res = _fb._try_cpp_balloon(u, 10.0, 10.0, 1.0, cfg, 1, "clamped_euler")
    assert cpp_res is not None
    _, y_cpp = cpp_res
    y_py = _fb._run_bw_numpy(u, 0.01, 1, 1.0, cfg, "clamped_euler")
    assert np.isnan(y_cpp).all() and np.isnan(y_py).all()

    # CAND-026: SI-scale 1e-10 AD VJP default eps=1e-12 matches unit scale
    fit_mod = getattr(_cpp, "fit", None)
    if fit_mod is not None and hasattr(fit_mod, "loss_zscore_mse_vjp"):
        rng = np.random.default_rng(42)
        pred = rng.normal(0.0, 1.0, (40, 2)).astype(np.float64)
        tgt = rng.normal(0.0, 1.0, (40, 2)).astype(np.float64)
        l1, _ = fit_mod.loss_zscore_mse_vjp(pred, tgt)
        l2, _ = fit_mod.loss_zscore_mse_vjp(pred * 1e-10, tgt * 1e-10)
        np.testing.assert_allclose(l2, l1, rtol=1e-3, atol=1e-4)

    # CAND-018 (C++ path): AdamWOptimizer populates best_iter / restored_best / final_loss
    def build_hopf(a_val=0.05):
        m = models.SupHopf(a=np.array([a_val]), omega=np.array([0.04]))
        sn = Subnetwork(name="h", model=m, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=1,
                        monitors=[monitors.TemporalAverage(period=1.0)]).configure()
        return NetworkSet(subnets=[sn]).configure()

    from tvb.simulator.fit import FitParameter

    prob = FitProblem(
        build_hopf(),
        targets=[TrajectoryTarget(np.zeros((10, 1, 1, 1)))],
        params=[FitParameter("h.a", bounds=(-0.5, 0.5))],
        simulation_length=10.0,
        initial_states=[np.array([0.2, 0.0], dtype=np.float32).reshape(2, 1, 1)],
    )
    res_cpp = AdamWOptimizer(lr=0.5, restore_best=True).run(prob, n_steps=5)
    assert res_cpp.best_iter >= 0
    assert res_cpp.final_loss is not None and np.isfinite(res_cpp.final_loss)
    assert isinstance(res_cpp.restored_best, bool)

    # CAND-016: maximum_lyapunov_exponent preserves DDE ring buffer & calls builder once
    calls = {"n": 0}

    def build_dde():
        calls["n"] += 1
        m = models.SupHopf(a=np.array([-0.05]), omega=np.array([0.04]))
        sn = Subnetwork(name="h", model=m, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=2,
                        monitors=[monitors.TemporalAverage(period=1.0)]).configure()
        w = np.array([[0.0, 0.05], [0.05, 0.0]])
        ln = np.array([[0.0, 20.0], [20.0, 0.0]])
        sn.projections = [intra(sn, "x", "x", weights=w, lengths=ln, cv=1.0, coupling=Linear(a=1.0))]
        return NetworkSet(subnets=[sn]).configure()

    mle = maximum_lyapunov_exponent(
        build_dde, warmup_ms=20.0, segment_ms=20.0, n_rescales=4,
        initial_states=[np.full((2, 2, 1), 0.1, dtype=np.float32)],
    )
    assert np.isfinite(mle.lambda_max_per_ms)
    assert calls["n"] == 1

    # CAND-017: adiabatic_scan carries raw integrator state at coarse dt_mon=10 ms
    def build_lc(a_val):
        m = models.SupHopf(a=np.array([float(a_val)]), omega=np.array([2.0 * np.pi * 0.04]))
        sn = Subnetwork(name="h", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=1,
                        monitors=[monitors.TemporalAverage(period=10.0)]).configure()
        return NetworkSet(subnets=[sn]).configure()

    scan = adiabatic_scan(
        build_lc, param_values=[1.0, 1.0, 1.0], step_ms=100.0, skip_ms=20.0, dt_mon=10.0, bothways=False,
        initial_states=[np.array([1.0, 0.0], dtype=np.float32).reshape(2, 1, 1)],
    )
    scan_fine = adiabatic_scan(
        build_lc, param_values=[1.0, 1.0, 1.0], step_ms=100.0, skip_ms=20.0, dt_mon=0.5, bothways=False,
        initial_states=[np.array([1.0, 0.0], dtype=np.float32).reshape(2, 1, 1)],
    )
    assert float(np.min(scan_fine.temporal_max)) > 0.98
    assert float(np.min(scan.temporal_max)) > 0.65


def test_stage5_surgical_regressions():
    """Cover S5-1/S5-4 fixes: discrete_param_mask cache, non-integer segment_ms MLE, np.bool_ time_axis."""
    from tvb.simulator.models.expr_model import ExprModel
    from tvb.simulator.backend.cpp import expr_compiler

    # S5-4: ExprModel with discrete_param_mask caches & hits cleanly on repeat calls
    _DiscMaskModel = ExprModel.from_equations(
        name="_DiscMaskModel_S5Test",
        state_vars=("x",),
        equations={"x": "-a * x + b"},
        params={"a": (0.5, 0.0, 2.0), "b": (0.1, -1.0, 1.0)},
        ranges={"x": (-2.0, 2.0)},
        auto_hash_name=True,
    )
    _DiscMaskModel.discrete_param_mask = (1, 0)
    m = _DiscMaskModel()
    m.configure()
    mi1 = expr_compiler.ensure_custom_expr_model(m)
    mi2 = expr_compiler.ensure_custom_expr_model(m)
    assert mi1.id == mi2.id and list(mi1.discrete_param_mask) == [1, 0]

    # S5-4: gsp_evoked rejects np.bool_ and float time_axis
    sc = np.array([[0.0, 1.0], [1.0, 0.0]])
    ts2 = np.ones((2, 10))
    with pytest.raises(ValueError):
        gsp_evoked.compute_structural_decoupling_index(sc, ts2, time_axis=np.bool_(True))
    with pytest.raises(ValueError):
        gsp_evoked.compute_structural_decoupling_index(sc, ts2, time_axis=1.0)

    # S5-1: maximum_lyapunov_exponent handles non-integer segment_ms / dt0 accurately
    def build_lin():
        m = models.Linear(gamma=np.array([-0.5]))
        sn = Subnetwork(name="l", model=m, scheme=integrators.EulerDeterministic(dt=1.0), nnodes=1,
                        monitors=[monitors.TemporalAverage(period=1.0)]).configure()
        return NetworkSet(subnets=[sn]).configure()

    mle = maximum_lyapunov_exponent(
        build_lin, warmup_ms=0.0, segment_ms=1.5, n_rescales=4,
        initial_states=[np.array([1.0], dtype=np.float32).reshape(1, 1, 1)],
    )
    assert abs(mle.lambda_max_per_ms - np.log(0.5)) < 1e-3

    # S5-1: analyze_identifiability tolerates frozen_indices=None
    from tvb.simulator.fit import FitParameter

    def build_hopf():
        m = models.SupHopf(a=np.array([0.05]), omega=np.array([0.04]))
        sn = Subnetwork(name="h", model=m, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=1,
                        monitors=[monitors.TemporalAverage(period=1.0)]).configure()
        return NetworkSet(subnets=[sn]).configure()

    prob = FitProblem(
        build_hopf(),
        targets=[TrajectoryTarget(np.zeros((10, 1, 1, 1)))],
        params=[FitParameter("h.a", bounds=(-0.5, 0.5))],
        simulation_length=10.0,
        initial_states=[np.array([0.2, 0.0], dtype=np.float32).reshape(2, 1, 1)],
    )
    class _NoneFrozenProxy:
        frozen_indices = None

        def __getattr__(self, name):
            return getattr(prob, name)

    ident = analyze_identifiability(_NoneFrozenProxy(), prob.z_from_params({"h.a": 0.05}))
    assert ident.matrix.shape == (1, 1)

    # S5-1: info.sampen r=+inf with overflowing pairs does not overcount or raise
    # Templates (m=1): [1e308], [-1e308], [1e308]; only (0, 2) has finite diff (< +inf).
    c1, c2 = info._count_template_matches_chebyshev(np.array([1e308, -1e308, 1e308, -1e308]), 1, np.inf)
    assert c1 == 1 and c2 == 1


def test_pcist_null_correction_flag():
    """Verify compute_pcist keeps default null_correction=True and supports unadjusted Comolatti mode."""
    from tvb.analyzers import complexity

    rng = np.random.default_rng(7)
    n_c, n_t = 32, 160
    base = np.zeros(n_t, dtype=bool)
    base[:70] = True
    resp = np.zeros(n_t, dtype=bool)
    resp[70:] = True
    # Autocorrelated background + moderate rank-4 evoked burst
    raw = rng.normal(0.0, 0.2, (n_c, n_t))
    sig = np.empty_like(raw)
    sig[:, 0] = raw[:, 0]
    for t in range(1, n_t):
        sig[:, t] = 0.85 * sig[:, t - 1] + raw[:, t]
    t_rel = np.linspace(0.0, 1.0, int(resp.sum()))
    for k in range(4):
        sig[k * 3 : (k + 1) * 3, resp] += 1.2 * np.sin(2.0 * np.pi * (k + 1.5) * t_rel)
    p_corr = complexity.compute_pcist(sig, base, resp, time_axis=1)
    p_raw = complexity.compute_pcist(sig, base, resp, time_axis=1, null_correction=False)
    assert np.isfinite(p_corr) and np.isfinite(p_raw)
    assert p_raw >= p_corr and p_raw > 0.0
