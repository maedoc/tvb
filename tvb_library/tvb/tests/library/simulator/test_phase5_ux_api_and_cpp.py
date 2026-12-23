# -*- coding: utf-8 -*-
"""Comprehensive offline tests for Phase 5 UX, API, and C++ engine improvements."""

from __future__ import annotations

import typing
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from tvb.analyzers import (
    circular_linear_corr,
    circular_shift_surrogates,
    complexity,
    control,
    cross_scale_information_cascade,
    phase_randomize_surrogate,
    phase_synchrony,
    spectral,
    waves,
)
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS, apply_balloon_windkessel
from tvb.datatypes import connectivity
from tvb.datatypes.atlases import (
    FREESURFER_DK68_LABELS,
    TVB_DK68_LABELS,
    align_matrix_by_labels,
    check_parcel_alignment,
)
from tvb.inference import calibration
from tvb.io import read_bids_json, read_bids_tsv, read_nifti1
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import _cpp
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import (
    FCMSETarget,
    FCPearsonTarget,
    FitParameter,
    FitProblem,
    PSDPearsonTarget,
    ScipyOptimizer,
    TrajectoryTarget,
)
from tvb.simulator.fit.samplers import _resolve_cpp_slot_kind
from tvb.simulator.models import ExprModel
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    SigmoidalJansenRit as MosaicSJR,
    Subnetwork,
    intra,
)
from tvb.simulator.mosaic.stimulus_utils import efield_param_grid


def _small_conn(n: int = 6, seed: int = 7) -> connectivity.Connectivity:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.0, 1.0, (n, n))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    w /= np.maximum(w.sum(axis=1).max(), 1e-12)
    tl = rng.uniform(8.0, 20.0, (n, n))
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


def _make_suphopf_net(
    n: int = 4, *, stoch: bool = True, seed: int = 42, dt: float = 0.5, mon_list=None
) -> NetworkSet:
    rng = np.random.default_rng(3)
    w = rng.uniform(0.0, 0.1, (n, n))
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    tl = np.full((n, n), 10.0)
    np.fill_diagonal(tl, 0.0)
    if stoch:
        scheme = integrators.HeunStochastic(
            dt=dt, noise=integrators.noise.Additive.from_sigma(0.01, noise_seed=seed)
        )
    else:
        scheme = integrators.HeunDeterministic(dt=dt)
    sn = Subnetwork(
        name="ctx",
        model=models.SupHopf(a=np.array([-0.05]), omega=np.array([0.06])),
        scheme=scheme,
        nnodes=n,
        monitors=mon_list if mon_list is not None else [monitors.TemporalAverage(period=1.0)],
    )
    sn.projections = [intra(sn, "x", "x", weights=w, lengths=tl, cv=5.0, coupling=MosaicLinear(a=0.1))]
    return NetworkSet(subnets=[sn]).configure()


def test_connectivity_coord_frame_and_repair(caplog):
    import logging

    c68 = connectivity.Connectivity.from_file("connectivity_68.zip")
    c68.configure()
    assert c68.coord_frame == "PLS"
    ap = c68.anterior_posterior_axis()
    assert ap.shape == (68,)
    ras = c68.centres_in_frame("RAS")
    assert ras.shape == (68, 3)
    assert np.allclose(c68.mni_centres, ras)

    c76 = connectivity.Connectivity.from_file("connectivity_76.zip")
    c76.configure()
    assert c76.coord_frame == "ALS"

    conn = _small_conn(6)
    conn.tract_lengths[0, 1] = conn.tract_lengths[1, 0] = 0.0
    conn.weights[0, 1] = conn.weights[1, 0] = 0.5
    with caplog.at_level(logging.WARNING, logger="tvb.datatypes.connectivity"):
        conn.configure()
    assert any("tract_lengths" in rec.message for rec in caplog.records)
    repaired = conn.repair_tract_lengths(mode="euclidean", in_place=True)
    expected = float(np.linalg.norm(conn.centres[0] - conn.centres[1]))
    assert np.isclose(repaired[0, 1], expected)
    assert np.isclose(conn.tract_lengths[0, 1], expected)


def test_atlases_alignment_and_mismatch_warning():
    assert len(FREESURFER_DK68_LABELS) == 68
    assert len(TVB_DK68_LABELS) == 68
    rng = np.random.default_rng(0)
    m = rng.normal(size=(68, 68))
    m = 0.5 * (m + m.T)
    aligned, info = align_matrix_by_labels(FREESURFER_DK68_LABELS, m, TVB_DK68_LABELS)
    assert aligned.shape == (68, 68)
    assert info["matched"] == 68
    assert not info["unmatched_target"]

    bad = np.zeros((68, 68))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rep = check_parcel_alignment(bad)
    assert isinstance(rep, dict)
    assert any("mismatch" in str(w.message).lower() or "homotopic" in str(w.message).lower() for w in caught)


def test_tvb_io_nifti_and_bids_roundtrip(tmp_path):
    import struct

    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, 2, 3, 4, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 16)  # float32
    struct.pack_into("<h", hdr, 72, 32)
    struct.pack_into("<8f", hdr, 76, 1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    struct.pack_into("<ff", hdr, 112, 2.0, 1.0)  # slope=2, inter=1
    struct.pack_into("<h", hdr, 254, 1)  # sform_code=1
    struct.pack_into("<4f", hdr, 280, 2.0, 0.0, 0.0, -10.0)
    struct.pack_into("<4f", hdr, 296, 0.0, 2.0, 0.0, -20.0)
    struct.pack_into("<4f", hdr, 312, 0.0, 0.0, 2.0, -30.0)
    hdr[344:348] = b"n+1\x00"
    raw_arr = np.arange(24, dtype=np.float32).reshape((2, 3, 4), order="F")
    nii_path = tmp_path / "test.nii"
    nii_path.write_bytes(bytes(hdr) + raw_arr.tobytes(order="F"))

    vol, aff, h = read_nifti1(nii_path)
    assert vol.shape == (2, 3, 4)
    assert np.allclose(vol, 2.0 * raw_arr + 1.0)
    assert np.isclose(aff[0, 3], -10.0)
    assert h["dims"][1] == 2

    tsv = tmp_path / "sub.tsv"
    tsv.write_text("\ufeffparticipant_id\tage\nsub-01\t25\nsub-02\tn/a\n", encoding="utf-8")
    rows = read_bids_tsv(tsv)
    assert rows[0]["participant_id"] == "sub-01"
    js = tmp_path / "meta.json"
    js.write_text('{"SamplingFrequency": 250.0}', encoding="utf-8")
    assert read_bids_json(js)["SamplingFrequency"] == 250.0


def test_additive_from_sigma_and_model_dfun_autopromotion():
    n = integrators.noise.Additive.from_sigma(0.05, time_scale=1e-3)
    assert np.isclose(n.nsig[0], 0.5 * (0.05 ** 2) * 1e-3)

    x = np.full((2, 5, 1), 0.1)
    c = np.full((1, 5, 1), 0.05)
    m_1d = models.ReducedWongWangExcInh(G=np.full(5, 1.0), J_i=np.linspace(0.8, 1.2, 5))
    m_2d = models.ReducedWongWangExcInh(G=np.full((5, 1), 1.0), J_i=np.linspace(0.8, 1.2, 5)[:, None])
    m_1d.configure()
    m_2d.configure()
    dy1 = m_1d.dfun(x, c)
    dy2 = m_2d.dfun(x, c)
    assert dy1.shape == (2, 5, 1)
    assert np.allclose(dy1, dy2)

    sh_1d = models.SupHopf(a=np.linspace(-0.2, 0.1, 5))
    sh_2d = models.SupHopf(a=np.linspace(-0.2, 0.1, 5)[:, None])
    sh_1d.configure()
    sh_2d.configure()
    assert sh_1d.dfun(x, np.zeros((2, 5, 1))).shape == (2, 5, 1)
    assert np.allclose(sh_1d.dfun(x, np.zeros((2, 5, 1))), sh_2d.dfun(x, np.zeros((2, 5, 1))))

    # Also test N == 1 and n_modes == 2
    m_n1 = models.ReducedWongWangExcInh(J_i=np.array([1.0]))
    m_n1.configure()
    assert m_n1.dfun(np.full((2, 1, 2), 0.1), np.zeros((1, 1, 2))).shape == (2, 1, 2)


def test_expr_model_named_coupling_terms_and_unused_param_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        NamedOsc = ExprModel.from_equations(
            "Phase5NamedOsc",
            state_vars=("y", "e"),
            params={"tau": 10.0, "damp": 1.0, "unused_p": 99.0},
            equations={
                "y": "(-damp * y + e + c_bw) / tau",
                "e": "(-damp * e - y + c_fw) / tau",
            },
            cvar=(0, 1),
            coupling_terms=("c_fw", "c_bw"),
            voi=("y",),
        )
    assert any("unused_p" in str(w.message) for w in caught)
    assert getattr(NamedOsc, "coupling_summary", None) is not None
    sn = Subnetwork(
        name="ctx",
        model=NamedOsc(),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=3,
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    w = np.array([[0.0, 0.2, 0.0], [0.2, 0.0, 0.2], [0.0, 0.2, 0.0]])
    sn.projections = [
        intra(sn, "y", "c_fw", weights=w, lengths=np.zeros_like(w), cv=1.0, coupling=MosaicLinear(a=1.0)),
        intra(sn, "y", "c_bw", weights=w, lengths=np.zeros_like(w), cv=1.0, coupling=MosaicLinear(a=1.0)),
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    summ = ns.summary()
    assert "c_fw" in summ or "c_bw" in summ


def test_sweep_initial_states_raw_guard_burnin_labels_and_paired():
    ns = _make_suphopf_net(n=3, stoch=True)
    ic0 = np.zeros((2, 3, 1), dtype=np.float32)
    ic1 = np.full((2, 3, 1), 0.25, dtype=np.float32)

    # Silent initial_states drop must now raise ValueError
    with pytest.raises(ValueError, match="initial_states"):
        nb.sweep(ns, 6, initial_states=[ic0, ic1], seeds=[1, 2], device="cpu")

    # Bare seed= and 4-D batched initial_states work without dummy swept param
    res_single = nb.sweep(ns, 10, seed=42, device="cpu")
    assert res_single.tavg["ctx"].shape[0] == 1

    res_ic = nb.sweep(ns, 10, initial_states=np.stack([ic0, ic1]), seed=42, shared_noise=True, device="cpu")
    assert res_ic.tavg["ctx"].shape[0] == 2
    assert not np.allclose(res_ic.tavg["ctx"][0], res_ic.tavg["ctx"][1])

    # monitor='raw' rejects monitor_period_ms > dt
    with pytest.raises(ValueError, match="raw"):
        nb.sweep(ns, simulation_length=10.0, monitor="raw", monitor_period_ms=5.0, seed=42, device="cpu")

    # labels= and sel()
    res_lbl = nb.sweep(
        ns, 8, labels=["low", "high"], device="cpu", **{"ctx.a": np.array([-0.1, -0.02])}
    )
    assert np.allclose(res_lbl.sel(label="high"), res_lbl.tavg["ctx"][1])

    # Streaming progress callback via run_groups()
    seen = []
    res_prog = nb.sweep(
        ns, 6, device="cpu", progress=lambda d, t: seen.append((d, t)) or True, **{"ctx.a": np.array([-0.1, -0.05])}
    )
    assert res_prog.tavg["ctx"].shape[0] == 2
    assert len(seen) >= 1 and seen[-1][0] == seen[-1][1]

    # paired_sweep CRN: identical sham & stim give exact zero delta
    pr = nb.paired_sweep(
        ns, nstep=12, sham_params={"ctx.a": -0.05}, stim_params={"ctx.a": -0.05}, n_seeds=2, seed=7, device="cpu"
    )
    assert np.allclose(pr.delta, 0.0, atol=1e-6)

    # efield_param_grid
    arr, lbls = efield_param_grid(np.zeros(4), {"F3": np.array([1.0, 0.0, -1.0, 0.0])}, {"F3": [0.5, 1.0]})
    assert arr.shape == (3, 4)
    assert lbls[0] == "Sham"


def test_sweep_multigrid_burn_in_and_sjr_warning():
    mon_list = [monitors.TemporalAverage(period=100.0), monitors.Bold(period=1000.0)]
    ns = _make_suphopf_net(n=2, stoch=False, dt=2.0, mon_list=mon_list)
    res = nb.sweep(
        ns, simulation_length=4000.0, burn_in_ms=2000.0, monitors=mon_list, device="cpu", **{"ctx.a": np.array([-0.05])}
    )
    assert res.tavg["ctx"].shape[1] == 20
    assert res.bold["ctx"].shape[1] == 3
    assert res.bold_times is not None and res.bold_times[0] >= 2000.0

    # SigmoidalJansenRitLegacy RuntimeWarning (Decision D2: warn, do NOT raise)
    jr_sn = Subnetwork(
        name="jr",
        model=models.JansenRit(),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=3,
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    w = np.zeros((3, 3))
    jr_sn.projections = [intra(jr_sn, "y1", "y1", weights=w, lengths=w, cv=4.0, coupling=MosaicSJR(a=1.0))]
    ns_jr = NetworkSet(subnets=[jr_sn]).configure()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nb.sweep(ns_jr, 4, device="cpu", **{"jr.mu": np.array([0.22])})
    assert any(issubclass(w_i.category, RuntimeWarning) for w_i in caught)


def test_analyzers_phase5_fixes_and_additions():
    # A-01: typing.get_type_hints succeeds
    assert "is_adjacency" in typing.get_type_hints(waves.detect_phase_waves)
    assert "time_axis" in typing.get_type_hints(complexity.compute_pcist)

    # A-02: 1D chain detect_phase_waves exact speed without k=8 wrap inversion
    fs = 250.0
    t = np.arange(400) / fs
    pos = np.arange(16, dtype=np.float64) * 10.0
    dphi = 0.55
    k = dphi / 10.0
    omega = 2.0 * np.pi * 10.0
    phi = np.angle(np.exp(1j * (omega * t[:, None] - k * pos[None, :])))
    res = waves.detect_phase_waves(phi, pos[:, None], dt_s=1.0 / fs, is_adjacency=False)
    true_v = omega / k
    assert np.allclose(res["velocity"][:, :, 0], true_v, rtol=1e-2)
    assert np.isclose(res["signed_speed"], true_v, rtol=1e-2)

    # A-03 / A-04
    dist = np.abs(pos[:, None] - pos[None, :])
    casc = cross_scale_information_cascade(phi, dist, lambdas=(0.2, 0.1, 0.05), lags=(1, 2))
    assert "cascade_mean" in casc and np.isfinite(casc["cascade_mean"])
    lin = np.linspace(0.0, 1.0, 100)
    ang = (2.0 * np.pi * lin) % (2.0 * np.pi)
    r_cl, p_cl = circular_linear_corr(ang, lin)
    assert r_cl > 0.5 and p_cl < 0.01

    # A-05
    freqs = np.linspace(1.0, 40.0, 80)
    psd = 10.0 * (freqs ** -1.5)
    psd[(freqs >= 8.0) & (freqs <= 12.0)] *= 5.0
    _, slope, _, info = spectral.detrend_one_over_f(
        freqs, psd, fit_range=(2.0, 40.0), exclude_bands=((7.0, 13.0),), return_info=True
    )
    assert np.isclose(slope, -1.5, atol=0.05) and info["r2"] > 0.99

    # A-06 / A-07 / A-08 / A-09 / A-10
    assert 0.95 < complexity.compute_higuchi_fd(np.sin(2 * np.pi * 5 * t), k_max=8) < 1.15
    _, sync, _ = phase_synchrony.compute_kuramoto_order(
        np.sin(2 * np.pi * 10 * t)[:, None] * np.ones((1, 4)), fs=fs, band=(8.0, 12.0), trim=20
    )
    assert sync > 0.99

    rng = np.random.default_rng(1)
    ts = rng.normal(size=(200, 4))
    ts[:, 1] = 0.8 * ts[:, 0] + 0.6 * ts[:, 1]
    surr = phase_randomize_surrogate(ts, joint=True, seed=0)
    assert np.allclose(np.corrcoef(ts, rowvar=False), np.corrcoef(surr, rowvar=False), atol=0.15)
    shifts = circular_shift_surrogates(ts, n_surrogates=10, seed=0)
    assert shifts.shape == (10, 200, 4)

    pac = phase_synchrony.compute_pac_mi(ts[:, 0], ts[:, 1], fs=250.0, phase_band=(4.0, 8.0), amp_band=(30.0, 60.0), n_surrogates=10, seed=0)
    assert "mi" in pac and "zscore" in pac

    jac_sym = -np.eye(3) + 0.2 * (np.ones((3, 3)) - np.eye(3))
    th_sym = control.langevin_thermodynamics(jac_sym, np.eye(3), taus=np.array([0.0, 1.0, 2.0]))
    assert th_sym["epr"] < 1e-12


def test_fit_targets_multistart_and_posterior_contraction():
    # F-01: explicit burn_in_samples / burn_in_ms conflict check
    with pytest.raises(ValueError):
        FCPearsonTarget(np.eye(3), burn_in=5, burn_in_samples=5)
    t_fc = FCPearsonTarget(np.eye(3), burn_in_samples=2)
    assert t_fc is not None
    t_mse = FCMSETarget(np.eye(3), burn_in_ms=100.0)
    assert t_mse is not None

    # F-02: PSDPearsonTarget target_freqs interpolation & nperseg warning
    emp_f = np.linspace(2.0, 25.0, 10)
    emp_p = np.exp(-0.1 * emp_f)
    tgt_psd = PSDPearsonTarget(emp_p, target_freqs=emp_f, fs=250.0, lo=2.0, hi=25.0, nperseg=512)
    y_short = np.random.default_rng(0).normal(size=(400, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss, grad = tgt_psd.loss_and_cotangent(np.arange(400) * 4.0, y_short)
    assert np.isfinite(loss) and grad.shape == y_short.shape
    assert any("nperseg" in str(w.message) for w in caught)

    # F-03: C++ native TrajectoryTargetSpec.baseline_window with MSE weights + Huber FD check
    rng = np.random.default_rng(5)
    y = rng.normal(size=(10, 2))
    y_tgt = rng.normal(size=(10, 2))
    w_arr = np.linspace(0.5, 1.5, 2)[None, :] * np.ones((10, 2))
    for tt in (
        TrajectoryTarget(y_tgt, loss="mse", weights=w_arr, baseline_window=(0, 3)),
        TrajectoryTarget(y_tgt, loss="huber", delta=0.5, baseline_window=(0, 3)),
    ):
        spec = tt.to_cpp_spec()
        assert spec.baseline_window == (0, 3)
        _, grad = tt.loss_and_cotangent(np.arange(10, dtype=float), y)
        eps = 1e-5
        yp = y.copy()
        yp[1, 0] += eps
        ym = y.copy()
        ym[1, 0] -= eps
        lp, _ = tt.loss_and_cotangent(np.arange(10, dtype=float), yp, compute_grad=False)
        lm, _ = tt.loss_and_cotangent(np.arange(10, dtype=float), ym, compute_grad=False)
        assert np.isclose(grad[1, 0], (lp - lm) / (2 * eps), rtol=1e-3, atol=1e-4)

    # FIT-1: ProjWeightsLinearScale slot kind mapped for weight_mode='multiplicative'
    sl_lin = SimpleNamespace(kind="proj_weights", spec=SimpleNamespace(weight_mode="multiplicative"))
    sl_log = SimpleNamespace(kind="proj_weights", spec=SimpleNamespace(weight_mode="log_scale"))
    assert _resolve_cpp_slot_kind(sl_lin) == _cpp.fit.CppFitSlotKind.ProjWeightsLinearScale
    assert _resolve_cpp_slot_kind(sl_log) == _cpp.fit.CppFitSlotKind.ProjWeightsMultiplicative

    # F-04: posterior_contraction
    prior = SimpleNamespace(std=np.array([1.0, 2.0]), low=np.array([-1.0, -2.0]), high=np.array([1.0, 2.0]))
    samples = np.random.default_rng(0).normal(scale=[0.2, 1.8], size=(500, 2))
    pc = calibration.posterior_contraction(samples, prior)
    assert pc["std_ratio"][0] < pc["std_ratio"][1]
    assert "oob_fraction" in pc

    # F-06: FitResult warm-start compatibility
    ns = _make_suphopf_net(n=2, stoch=False)
    prob = FitProblem(
        ns,
        params=[FitParameter("ctx.a", -0.1, bounds=(-0.3, 0.05))],
        targets=[TrajectoryTarget(np.zeros((10, 2)))],
        simulation_length=10.0,
    )
    r1 = prob.multi_start(ScipyOptimizer("L-BFGS-B", maxiter=2), n_starts=2, seed=1)
    r2 = ScipyOptimizer("L-BFGS-B", maxiter=2).run(prob, r1)
    assert np.isfinite(r2.loss)


def test_cpp_engine_exprvm_bw_and_cached_vjp():
    # T0-1: binary ops no longer trip uses_time_ / uses_time_mod_ (verify fused Heun WGSL/CPU path runs)
    OscBin = ExprModel.from_equations(
        "Phase5AutoW",
        state_vars=("x", "y"),
        params={"a": -0.05, "w": 0.1},
        equations={"x": "(a * x - w * y + c_0)", "y": "(a * y + w * x)"},
        cvar=(0,),
        voi=("x",),
    )
    sn = Subnetwork(
        name="ctx",
        model=OscBin(),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=8,
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    sn.projections = [intra(sn, "x", "x", weights=np.zeros((8, 8)), lengths=np.zeros((8, 8)), cv=1.0, coupling=MosaicLinear(a=0.0))]
    ns = NetworkSet(subnets=[sn]).configure()
    res = nb.sweep(ns, 10, device="cpu", **{"ctx.a": np.array([-0.05])})
    assert res.tavg["ctx"].shape == (1, 10, 1, 8, 1)

    # T0-11 (D5): BalloonWindkessel presets parity vs Python fmri_balloon.py
    assert "stephan2007_3t" in BALLOON_PRESETS and "friston2003_15t" in BALLOON_PRESETS
    x_in = np.zeros((1, 201, 2), dtype=np.float32)
    x_in[0, 10:30, 0] = 1.0
    for preset in ("tvb_legacy_bw", "stephan2007_3t", "friston2003_15t"):
        _, bold_cpp = _cpp.apply_balloon_windkessel_batch(
            x_in, dt_ms=100.0, preset=preset
        )
        _, bold_py = apply_balloon_windkessel(x_in[0], dt_ms=100.0, preset=preset)
        assert bold_cpp.shape == (1, 201, 2)
        assert np.allclose(bold_cpp[0], bold_py, rtol=1e-2, atol=1e-3)

    # ML-1: CBLAS dispatch active
    assert _cpp.ml.has_cblas_dispatch()


def test_exprvm_time_dep_ou_and_cached_target_vjps():
    # Time-dependent + colored OU ExprModel runs cleanly on CPU (and matches Vulkan when available)
    TimedOsc = ExprModel.from_equations(
        "Phase5TimedOU",
        state_vars=("x", "y"),
        params={"a": -0.05, "w": 0.1, "period": 20.0},
        intermediates={"drive": "0.02 * sin(6.2831853 * time_mod(period) / period)"},
        equations={"x": "a * x - w * y + c_0 + drive", "y": "a * y + w * x"},
        cvar=(0,),
        voi=("x",),
    )
    sn = Subnetwork(
        name="ctx",
        model=TimedOsc(),
        scheme=integrators.HeunStochastic(
            dt=1.0,
            noise=integrators.noise.Additive.from_sigma(0.005, ntau=5.0, noise_seed=11),
        ),
        nnodes=4,
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    w = np.full((4, 4), 0.05)
    np.fill_diagonal(w, 0.0)
    sn.projections = [intra(sn, "x", "x", weights=w, lengths=np.zeros((4, 4)), cv=1.0, coupling=MosaicLinear(a=0.1))]
    ns = NetworkSet(subnets=[sn]).configure()
    res_cpu = nb.sweep(ns, 20, seed=11, rng_mode="philox", device="cpu")
    assert np.all(np.isfinite(res_cpu.tavg["ctx"]))
    from tvb.simulator.backend import cpp as cpp_mod
    if "vulkan:0" in {d.id for d in cpp_mod.available_sweep_devices()}:
        try:
            res_gpu = nb.sweep(ns, 20, seed=11, rng_mode="philox", device="vulkan:0")
            assert np.allclose(res_cpu.tavg["ctx"], res_gpu.tavg["ctx"], rtol=5e-3, atol=5e-3)
        except RuntimeError:
            pass

    # Cached FC Pearson VJP matches finite differences
    rng = np.random.default_rng(17)
    y = rng.normal(size=(80, 3))
    emp_fc = np.corrcoef(rng.normal(size=(80, 3)), rowvar=False)
    tgt = FCPearsonTarget(emp_fc)
    _, grad = tgt.loss_and_cotangent(np.arange(80, dtype=float), y)
    eps = 1e-4
    yp, ym = y.copy(), y.copy()
    yp[5, 1] += eps
    ym[5, 1] -= eps
    lp, _ = tgt.loss_and_cotangent(np.arange(80, dtype=float), yp, compute_grad=False)
    lm, _ = tgt.loss_and_cotangent(np.arange(80, dtype=float), ym, compute_grad=False)
    assert np.isclose(grad[5, 1], (lp - lm) / (2 * eps), rtol=1e-2, atol=1e-3)

    # Also check C++ cached FeatureTarget("fc") VJP matches finite differences
    from tvb.simulator.fit import FeatureTarget
    ft = FeatureTarget("fc", target_value=emp_fc[np.tril_indices(3, k=-1)])
    _, g_ft = ft.loss_and_cotangent(np.arange(80, dtype=float), y)
    lp_f, _ = ft.loss_and_cotangent(np.arange(80, dtype=float), yp, compute_grad=False)
    lm_f, _ = ft.loss_and_cotangent(np.arange(80, dtype=float), ym, compute_grad=False)
    assert np.isclose(g_ft[5, 1], (lp_f - lm_f) / (2 * eps), rtol=1e-2, atol=1e-3)


def test_phase5_critical_review_regressions(tmp_path):
    from tvb.io import read_brainvision, read_bids_tsv
    from tvb.io.eeg import _decode_h5_eeg_data

    # REV5-3 B1: BrainVision path traversal blocked
    vhdr = tmp_path / "sub.vhdr"
    vhdr.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\nDataFile=../escape.eeg\nNumberOfChannels=2\nSamplingInterval=1000\n"
        "[Binary Infos]\nBinaryFormat=INT_16\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escape|outside|parent|traversal|resolve"):
        read_brainvision(vhdr)

    # REV5-3 B2: int16 NIfTI identity scaling preserves integer dtype; negative dims rejected
    import struct
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, 2, 2, 2, 1, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 4)  # int16
    struct.pack_into("<h", hdr, 72, 16)
    struct.pack_into("<ff", hdr, 112, 1.0, 0.0)
    hdr[344:348] = b"n+1\x00"
    p_int = tmp_path / "int16.nii"
    p_int.write_bytes(bytes(hdr) + np.arange(8, dtype=np.int16).tobytes(order="F"))
    vol_i, _, _ = read_nifti1(p_int)
    assert vol_i.dtype == np.int16

    struct.pack_into("<8h", hdr, 40, 3, 2, -2, 2, 1, 1, 1, 1)
    p_bad = tmp_path / "bad.nii"
    p_bad.write_bytes(bytes(hdr) + np.zeros(16, dtype=np.uint8).tobytes())
    with pytest.raises(ValueError):
        read_nifti1(p_bad)

    # REV5-3 B3: 1-3ch float32 EEG array not misclassified as string
    arr_f = np.ones((2, 10), dtype=np.float32)
    assert isinstance(_decode_h5_eeg_data(arr_f), np.ndarray)

    # REV5-3 I9: BIDS TSV rejects extra columns
    tsv = tmp_path / "bad.tsv"
    tsv.write_text("a\tb\n1\t2\t3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_bids_tsv(tsv, na_as_none=True)

    # REV5-4 B1: posterior_contraction accepts np.ndarray prior_std without hitting .std method
    s = np.random.default_rng(0).normal(scale=[0.2, 1.0], size=(200, 2))
    pc = calibration.posterior_contraction(s, np.array([1.0, 2.0]))
    assert pc["std_ratio"].shape == (2,)

    # REV5-4 I1: PSDPearsonTarget sorts unsorted target_freqs
    f_asc = np.linspace(2.0, 25.0, 12)
    p_asc = np.exp(-0.1 * f_asc)
    y_psd = np.random.default_rng(0).normal(size=(256, 2))
    l_a, _ = PSDPearsonTarget(p_asc, target_freqs=f_asc, fs=250.0, lo=2.0, hi=25.0, nperseg=128).loss_and_cotangent(np.arange(256), y_psd)
    l_r, _ = PSDPearsonTarget(p_asc[::-1], target_freqs=f_asc[::-1], fs=250.0, lo=2.0, hi=25.0, nperseg=128).loss_and_cotangent(np.arange(256), y_psd)
    assert np.isclose(l_a, l_r, atol=1e-12)

    # REV5-4 I9 & I10: binary {0, pi} circular_linear_corr & unsorted taus + unstable J
    r_bin, p_bin = circular_linear_corr(np.array([0.0, np.pi, 0.0, np.pi, 0.0, np.pi]), np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    assert np.isclose(r_bin, 1.0) and p_bin < 0.05
    j_asym = np.array([[-1.0, -2.0], [2.0, -1.0]])
    t_asc = control.langevin_thermodynamics(j_asym, np.eye(2), taus=np.array([0.0, 1.0, 2.0]))
    t_uns = control.langevin_thermodynamics(j_asym, np.eye(2), taus=np.array([2.0, 0.0, 1.0]))
    assert np.isclose(t_asc["fdt_integral"], t_uns["fdt_integral"], atol=1e-12)
    with pytest.raises(ValueError, match="Hurwitz|stable|eigenvalue"):
        control.langevin_thermodynamics(np.eye(2), np.eye(2))

    # REV5-4 I11: FitProblem rejects burn_in_samples
    ns = _make_suphopf_net(n=2, stoch=False)
    with pytest.raises(ValueError, match="burn_in_samples"):
        FitProblem(ns, params=[FitParameter("ctx.a", -0.1, bounds=(-0.3, 0.05))], targets=[TrajectoryTarget(np.zeros((10, 2)))], simulation_length=10.0, burn_in_samples=2)
