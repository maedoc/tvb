# -*- coding: utf-8 -*-
"""Focused regression tests for Wave-1 & Wave-2 swarm bug-audit fixes."""

import pathlib
import numpy as np
import pytest
import scipy.signal as signal
import scipy.sparse as sp

from tvb.analyzers import complexity, fcd, fmri_balloon, graph, phase_synchrony
from tvb.basic.neotraits.api import Final, List
from tvb.datatypes import connectivity, equations, surfaces, time_series
from tvb.datatypes.patterns import StimuliRegion
from tvb.io import eeg as tvb_eeg
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.backend.cpp import CppBackend, _cpp, has_vulkan_device, notebook as nb
from tvb.simulator.backend.cpp import features as cpp_feat
from tvb.simulator.backend.cpp.ir_adapters import lower_mosaic_network
from tvb.simulator.models.zerlaut import _get_fluct_regime_vars_numpy
from tvb.simulator.mosaic import (
    InterProjection,
    NetworkSet,
    Stim,
    Subnetwork,
    coupling as mosaic_coupling,
)
from tvb.simulator.mosaic.recorder import Recorder
from tvb.simulator.mosaic.simulator import MosaicSimulator


def _tiny_conn(n: int = 4) -> connectivity.Connectivity:
    rng = np.random.default_rng(7)
    w = rng.uniform(0.1, 0.5, size=(n, n))
    np.fill_diagonal(w, 0.0)
    lengths = np.full((n, n), 10.0)
    np.fill_diagonal(lengths, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=lengths,
        region_labels=np.array([f"R{i}" for i in range(n)]),
        centres=np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)]),
        speed=np.array([4.0]),
    )
    conn.configure()
    return conn


def _make_time_ramp_model():
    class SwarmTimeRamp(models.Model):
        _nvar = 1
        state_variables = ["x"]
        state_variable_range = Final(default={"x": np.array([0.0, 100.0])})
        variables_of_interest = List(of=str, default=("x",))
        parameter_names = List(of=str, default=[])
        state_variable_dfuns = Final(default={"x": "t"})
        cvar = np.array([0], dtype=np.int32)

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    m = SwarmTimeRamp()
    m.configure()
    return m


def _run_time_ramp(scheme, nstep: int):
    m = _make_time_ramp_model()
    sn = Subnetwork(name="r", model=m, scheme=scheme, nnodes=1).configure()
    net = NetworkSet(subnets=[sn]).configure()
    ic = [np.zeros((1, 1, 1, 1), dtype=np.float64)]
    sw = nb.sweep(net, nstep=nstep, device="cpu", width=1, initial_states=ic, monitors=[monitors.Raw()])
    return np.asarray(sw.raw["r"][0]).ravel()


def test_bug_v1_10_zero_based_t_ms_and_v2_06_adjoint_grad():
    # Integral of t from 0 to k with dt=1: Heun [0.5, 2, 4.5, 8, 12.5], Euler [0, 1, 3, 6]
    got_heun = _run_time_ramp(integrators.HeunDeterministic(dt=1.0), nstep=5)
    np.testing.assert_allclose(got_heun, [0.5, 2.0, 4.5, 8.0, 12.5], rtol=1e-6, atol=1e-6)

    got_euler = _run_time_ramp(integrators.EulerDeterministic(dt=1.0), nstep=4)
    np.testing.assert_allclose(got_euler, [0.0, 1.0, 3.0, 6.0], rtol=1e-6, atol=1e-6)

    from tvb.basic.neotraits.api import NArray, Range

    # AdjointRunner matches central FD for 0-based t_ms on ScaledTimeRamp (dx/dt = a * t)
    class ScaledTimeRamp(models.Model):
        a = NArray(default=np.array([1.0]), domain=Range(lo=-5.0, hi=5.0))
        _nvar = 1
        state_variables = ["x"]
        state_variable_range = Final(default={"x": np.array([0.0, 100.0])})
        variables_of_interest = List(of=str, default=("x",))
        parameter_names = List(of=str, default=["a"])
        state_variable_dfuns = Final(default={"x": "a * t"})
        cvar = np.array([0], dtype=np.int32)

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    m_ad = ScaledTimeRamp()
    m_ad.configure()
    sn_ad = Subnetwork(name="r", model=m_ad, scheme=integrators.HeunDeterministic(dt=1.0), nnodes=1).configure()
    net_ad = NetworkSet(subnets=[sn_ad]).configure()
    ir = _cpp.ir
    ns_ad, _ = lower_mosaic_network(net_ad, nstep=4)
    cnet_ad = ir.compile_network(ns_ad)
    mon_ad = ir.MonitorSpec()
    mon_ad.kind = ir.MonitorKind.Raw
    mon_ad.subnet_idx = 0
    mon_ad.period = 1.0
    mon_ad.voi_indices = [0]
    plan_ad = ir.plan_monitors(cnet_ad, [mon_ad])
    cfg_ad = ir.AdjointConfig(
        n_steps=4,
        initial_states=[np.zeros((1, 1, 1), dtype=np.float32)],
        want_grad_subnet_params=True,
    )
    y_ad = ir.AdjointRunner(cnet_ad, plan_ad, cfg_ad).forward().outputs[0][1]
    cy = np.ones_like(y_ad, dtype=np.float32)
    ad = ir.run_adjoint(cnet_ad, plan_ad, cfg_ad, [], [cy])
    # Exact d/da of integral_0^k a*t dt = [0.5, 2.0, 4.5, 8.0] -> sum = 15.0
    assert np.all(np.isfinite(ad.grad_subnet_params[0]))
    np.testing.assert_allclose(float(np.asarray(ad.grad_subnet_params[0]).ravel()[0]), 15.0, rtol=1e-3, atol=1e-3)


def test_bug_v1_09_coupling_slot_matches_state_derivative():
    m = models.Generic2dOscillator()
    m.configure()
    pat = StimuliRegion(
        connectivity=_tiny_conn(2),
        weight=np.array([1.0, 0.0]),
        temporal=equations.PulseTrain(
            parameters={"T": 4.0, "tau": 1.0, "amp": 2.0, "onset": 1.0}
        ),
    )
    pat.configure_space()
    pat.configure_time(np.arange(0, 6, dtype=np.float64))

    def _run(mode: str):
        sn = Subnetwork(
            name="g",
            model=m,
            scheme=integrators.EulerDeterministic(dt=1.0),
            nnodes=2,
        ).configure()
        sn.stimuli = [
            Stim(target=sn, stimulus=pat, target_cvar=np.array([0]), projection_scale=1.0)
        ]
        net = NetworkSet(subnets=[sn]).configure()
        z0 = [np.zeros((m.nvar, 2, 1), dtype=np.float64)]
        if mode == "python":
            from tvb.tests.library.simulator.backend._cpp_helpers import run_python_network

            return run_python_network(net, 5, initial_states=z0)[0][1]
        return CppBackend().run_network(net, 5, initial_states=z0)[0][1]

    np.testing.assert_allclose(_run("python"), _run("cpp"), rtol=1e-5, atol=1e-5)


def test_bug_v1_13_v2_03_v3_33_zerlaut2_zero_drive_finite():
    res_np = _get_fluct_regime_vars_numpy(
        0.0, 0.0, 0.0, 0.0, 0.0,
        1.5e-3, 5.0, 0.0, 5.0e-3, 5.0, -80.0, 10.0e-3, 200.0e-3, -65.0, 5000.0,
        0.05, 0.05, 0.2, 400.0, 0.0,
    )
    assert all(np.all(np.isfinite(x)) for x in res_np)

    m = models.ZerlautAdaptationSecondOrder()
    m.configure()
    sn = Subnetwork(
        name="z2", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2
    ).configure()
    net = NetworkSet(subnets=[sn]).configure()
    devs = ["cpu"] + (["vulkan:0"] if has_vulkan_device() else [])
    for dev in devs:
        sw = nb.sweep(
            net,
            nstep=20,
            device=dev,
            width=4,
            initial_states=[np.zeros((1, m.nvar, 2, 1), dtype=np.float64)],
            **{"z2.external_input_ex_ex": np.zeros(4, dtype=np.float32)},
        )
        assert np.all(np.isfinite(sw.tavg["z2"]))


def test_bug_v2_08_welch_dc_detrending_parity():
    rng = np.random.default_rng(11)
    t = np.arange(512, dtype=np.float64) / 256.0
    sig = 10.0 + np.sin(2.0 * np.pi * 10.0 * t) + 0.05 * rng.normal(size=t.shape)
    freqs_ref, psd_ref = signal.welch(sig, fs=256.0, nperseg=128, noverlap=64, detrend="constant")
    freqs_py, psd_py = cpp_feat._spec(sig[None, :], 256.0, nperseg=128, noverlap=64)
    np.testing.assert_allclose(freqs_py, freqs_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(psd_py[0], psd_ref, rtol=1e-10, atol=1e-10)
    assert abs(freqs_py[int(np.argmax(psd_py[0]))] - 10.0) <= 2.5


def test_bug_v3_45_compute_gim_volume_conduction_and_quadrature():
    rng = np.random.default_rng(19)
    n_t = 2048
    t = np.arange(n_t, dtype=np.float64) / 256.0
    src = rng.normal(size=(n_t, 2))
    mix = np.array([[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]])
    gim_real = phase_synchrony.compute_gim(src @ mix.T, fs=256.0, nperseg=256)
    s0 = np.sin(2.0 * np.pi * 10.0 * t)
    s1 = np.cos(2.0 * np.pi * 10.0 * t)
    quad = np.column_stack([s0, s1]) + 0.01 * rng.normal(size=(n_t, 2))
    gim_quad = phase_synchrony.compute_gim(quad, fs=256.0, band=(8.0, 12.0), nperseg=256)
    assert np.isfinite(gim_real) and gim_real < 0.05
    assert np.isfinite(gim_quad) and gim_quad > gim_real


def test_bug_v3_18_sequential_targeted_deletion_weighted():
    wm = np.array(
        [
            [0.0, 2.5, 0.1, 0.0],
            [2.5, 0.0, 3.0, 0.2],
            [0.1, 3.0, 0.0, 1.5],
            [0.0, 0.2, 1.5, 0.0],
        ]
    )
    conn = connectivity.Connectivity(
        weights=wm,
        tract_lengths=np.zeros((4, 4)),
        region_labels=np.array(["r0", "r1", "r2", "r3"]),
        centres=np.zeros((4, 3)),
    )
    conn.configure()
    out = graph.sequential_targeted_deletion(conn, 4)
    assert len(out) >= 2
    assert all(np.all(np.isfinite(np.asarray(v))) for v in out)


def test_bug_v3_11_v1_08_compute_sw_fcd_properties():
    rng = np.random.default_rng(23)
    ts = rng.normal(size=(40, 4))
    fcd_mat, _ = fcd.compute_sw_fcd(ts, window_size=10, window_step=5)
    assert fcd_mat.shape == (7, 7)
    np.testing.assert_allclose(np.diag(fcd_mat), 1.0, atol=1e-12)
    np.testing.assert_allclose(fcd_mat, fcd_mat.T, atol=1e-12)


def test_bug_v3_06_compute_fluidity_exclude_overlap_and_autodetect():
    rng = np.random.default_rng(31)
    m = rng.normal(size=(20, 20))
    sim = 0.5 * (m + m.T)
    sim = np.clip(sim / (np.max(np.abs(sim)) + 1e-6), -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    fl_auto = complexity.compute_fluidity(sim, window_size=6, window_step=2, exclude_overlap=True)
    fl_expl = complexity.compute_fluidity(
        sim, window_size=6, window_step=2, exclude_overlap=True, is_fcd=True
    )
    assert np.isfinite(fl_auto)
    assert np.isclose(fl_auto, fl_expl)


def test_bug_v3_22_balloon_model_obata2004_coeffs():
    ts = time_series.TimeSeries(data=np.zeros((10, 1, 2, 1)), sample_period=100.0)
    bm = fmri_balloon.BalloonModel(time_series=ts, RBM=False)
    bm.configure()
    k1, k2, k3 = bm.compute_derived_parameters()
    assert k1 == pytest.approx(7.0 * float(bm.E0))
    assert k2 == pytest.approx(2.0)
    assert k3 == pytest.approx(2.0 * float(bm.E0) - 0.2)
    out = bm.balloon_dfun(np.array([[-1.0], [0.0], [0.0], [0.0]]), np.array([[0.0]]))
    assert np.all(np.isfinite(out))


def test_bug_v3_19_read_eeglab_set_3d_hdf5(tmp_path: pathlib.Path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "epoch3d.set"
    nbchan, pnts, trials = 3, 16, 2
    expected = np.arange(nbchan * pnts * trials, dtype=np.float64).reshape(nbchan, pnts, trials)
    with h5py.File(p, "w") as hf:
        hf.create_dataset("srate", data=np.array([[250.0]]))
        hf.create_dataset("nbchan", data=np.array([[nbchan]]))
        hf.create_dataset("pnts", data=np.array([[pnts]]))
        hf.create_dataset("trials", data=np.array([[trials]]))
        hf.create_dataset("data", data=np.transpose(expected))
        grp = hf.create_group("chanlocs")
        refs = grp.create_dataset("labels", shape=(nbchan,), dtype=h5py.ref_dtype)
        for i, name in enumerate(("Fp1", "Cz", "O2")):
            ds = hf.create_dataset(
                f"_lbl_{i}", data=np.array([ord(c) for c in name], dtype=np.uint16)
            )
            refs[i] = ds.ref
    res = tvb_eeg.read_eeglab_set(p)
    assert res["data"].shape == (nbchan, pnts * trials)
    np.testing.assert_allclose(res["data"], expected.reshape((nbchan, -1), order="F"))
    assert res["ch_names"] == ["Fp1", "Cz", "O2"]


def test_bug_v3_29_read_brainvision_vectorized(tmp_path: pathlib.Path):
    vhdr = tmp_path / "vec.vhdr"
    eeg_bin = tmp_path / "vec.eeg"
    n_chan, n_samp = 3, 10
    expected = np.arange(n_chan * n_samp, dtype=np.float32).reshape(n_chan, n_samp)
    expected.tofile(eeg_bin)
    vhdr.write_text(
        "\n".join(
            [
                "Brain Vision Data Exchange Header File Version 1.0",
                "[Common Infos]",
                "DataFile=vec.eeg",
                "BinaryFormat=IEEE_FLOAT_32",
                "DataOrientation=VECTORIZED",
                f"NumberOfChannels={n_chan}",
                "SamplingInterval=1000",
                "[Channel Infos]",
                "Ch1=F3,,1,uV",
                "Ch2=Cz,,1,uV",
                "Ch3=P4,,1,uV",
            ]
        )
    )
    res = tvb_eeg.read_brainvision(vhdr)
    assert res["data"].shape == (n_chan, n_samp)
    np.testing.assert_allclose(res["data"], expected)


def test_bug_v3_46_surface_laplace_beltrami_float64():
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    surf = surfaces.Surface(vertices=verts, triangles=tris)
    surf.configure()
    surf.geodesic_distance_matrix = sp.csc_matrix(
        np.array(
            [
                [0.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, np.sqrt(2.0), np.sqrt(2.0)],
                [1.0, np.sqrt(2.0), 0.0, np.sqrt(2.0)],
                [1.0, np.sqrt(2.0), np.sqrt(2.0), 0.0],
            ],
            dtype=np.float64,
        )
    )
    lb = surf.laplace_beltrami(np.array([0.0, 1.0, 2.0, 3.0]), h=1.0)
    assert lb.dtype == np.float64
    assert lb.shape == (4,)


def test_bug_v3_01_02_03_27_28_notebook_sweep_and_paired_sweep():
    conn = _tiny_conn(2)
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.r_[0.05]),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0),),
    )
    sim.configure()
    fp = _cpp.ir.FeatureParams()
    fp.burn_in_ms = 2.0
    ic_4d = np.full((1, 2, 2, 1), 0.1, dtype=np.float64)
    res = nb.sweep(
        sim,
        simulation_length=10.0,
        initial_states=ic_4d,
        grid=False,
        device="cpu",
        feature_params=fp,
        warmup=True,
        **{"coupling.a": np.array([0.02, 0.05], dtype=np.float32)},
    )
    assert res.merged_tavg.shape[0] == 2
    assert np.all(np.isfinite(res.merged_tavg))

    paired = nb.paired_sweep(
        sim,
        simulation_length=6.0,
        initial_states=[np.full((2, 2, 1), 0.05, dtype=np.float64)],
        stim_params={"coupling.a": 0.1},
        sham_params={"coupling.a": 0.0},
        seeds=[1, 2],
        device="cpu",
    )
    assert paired.stim.shape[0] == 2
    assert paired.sham.shape[0] == 2


def test_bug_v3_34_kuramoto_coupling_params_1():
    m = models.Kuramoto()
    m.configure()
    sn_a = Subnetwork(
        name="A", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=3
    ).configure()
    sn_b = Subnetwork(
        name="B", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=3
    ).configure()
    w = sp.csr_matrix(np.ones((3, 3)) - np.eye(3))
    l = sp.csr_matrix(np.full((3, 3), 2.0) - 2.0 * np.eye(3))
    proj = InterProjection(
        source=sn_a,
        target=sn_b,
        weights=w,
        lengths=l,
        cv=4.0,
        dt=0.5,
        cfun=mosaic_coupling.Kuramoto(),
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
    )
    net = NetworkSet(subnets=[sn_a, sn_b], projections=[proj]).configure()
    ns, _ = lower_mosaic_network(net, nstep=4)
    cnet = _cpp.ir.compile_network(ns)
    assert cnet.projections[0].coupling_params[1] == pytest.approx(1.0)


def test_bug_v3_40_mosaic_recorder_times_float64():
    mon = monitors.Raw()
    mon.dt = 0.5
    rec = Recorder(monitor=mon)
    rec.configure(simulation_length=10.0)
    rec._allocate_arrays((1, 2, 1))
    assert rec.times.dtype == np.float64


def test_bug_v3_42_disjoint_node_indices():
    def _make_sn(name: str, indices: list[int]):
        m = models.Generic2dOscillator()
        m.configure()
        return Subnetwork(
            name=name,
            model=m,
            scheme=integrators.HeunDeterministic(dt=1.0),
            nnodes=len(indices),
            node_indices=np.array(indices, dtype=np.intp),
        ).configure()

    overlap_net = NetworkSet(
        subnets=[_make_sn("a", [0, 1]), _make_sn("b", [1, 2])]
    ).configure()
    assert overlap_net._is_merged_mode() is True
    with pytest.raises(ValueError, match="must be disjoint"):
        overlap_net._validate_disjoint_node_indices()
    with pytest.raises(ValueError, match="must be disjoint"):
        overlap_net.observe(overlap_net.zero_states(), flat=True)

    disjoint_net = NetworkSet(
        subnets=[_make_sn("a", [0, 1]), _make_sn("b", [2, 3])]
    ).configure()
    assert disjoint_net._is_merged_mode() is True
    obs = disjoint_net.observe(disjoint_net.zero_states(), flat=True)
    assert obs.shape == (len(disjoint_net.subnets[0].model.variables_of_interest), 4, 1)
