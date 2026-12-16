# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Tests for ``tvb.mne.forward`` including Classic/C++, Mosaic/C++, and FitProblem adjoints."""

from __future__ import annotations

import scipy.sparse as sp
import numpy as np
import pytest

from tvb.datatypes.sensors import SensorsEEG
from tvb.mne.connectome import connectivity_from_mne
from tvb.mne.forward import (
    ForwardOperator,
    forward_operator_from_mne,
    group_seeg_bipolar_pairs,
    project_seeg_to_parcels,
    vep_inv_square_operator,
)
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.fit import FitParameter, FitProblem, TrajectoryTarget
from tvb.simulator.mosaic import InterProjection, NetworkSet, Subnetwork
from tvb.simulator.mosaic import Simulator as MosaicSimulator
from tvb.simulator.simulator import Simulator

from .conftest import make_synthetic_forward, make_synthetic_labels


def test_group_seeg_bipolar_pairs():
    ch_names = ["A1", "A2", "A3", "A'1", "A'2", "TB'1", "TB'2", "B1", "B3", "A1-A2"]
    pairs, M = group_seeg_bipolar_pairs(ch_names)
    assert pairs == [
        ("A1", "A2", "A1-A2"),
        ("A2", "A3", "A2-A3"),
        ("A'1", "A'2", "A'1-A'2"),
        ("TB'1", "TB'2", "TB'1-TB'2"),
    ]
    assert M.shape == (4, len(ch_names))
    # Verify +1 on anode, -1 on cathode
    assert M[0, 0] == 1.0 and M[0, 1] == -1.0
    assert M[2, 3] == 1.0 and M[2, 4] == -1.0
    assert M[3, 5] == 1.0 and M[3, 6] == -1.0


def test_forward_operator_eeg_car_medial_wall_and_reductions(synthetic_surf_src, synthetic_eeg_info):
    info = synthetic_eeg_info.copy()
    info["bads"] = ["EEG008"]
    fwd = make_synthetic_forward(synthetic_surf_src, info, fixed=False)
    labels_with_unknown = make_synthetic_labels(synthetic_surf_src, include_medial_wall=True)

    op_area = forward_operator_from_mne(
        fwd,
        labels=labels_with_unknown,
        info=info,
        reference="average",
        reduction="area_weighted_normal",
        dipole_scale=1e-9,
    )
    assert op_area.modality == "EEG"
    assert op_area.gain.shape == (7, 4)  # 8 - 1 bad = 7; 6 labels - 2 unknown = 4
    assert "EEG008" not in op_area.ch_names
    assert len(op_area.source_names) == 4
    # CAR means column sums of G_eff vanish
    assert np.allclose(op_area.gain.sum(axis=0), 0.0, atol=1e-18)

    # Compare reductions: mean vs sum
    op_mean = forward_operator_from_mne(fwd, labels=labels_with_unknown, info=info, reduction="mean")
    op_sum = forward_operator_from_mne(fwd, labels=labels_with_unknown, info=info, reduction="sum")
    assert op_mean.gain.shape == op_sum.gain.shape == (7, 4)
    # Each label has >1 vertex, so sum has strictly larger norm than mean
    assert np.linalg.norm(op_sum.gain) > np.linalg.norm(op_mean.gain)

    # Verify monitor has reference=None so CAR is never double-applied
    mon = op_area.to_tvb_monitor(period_ms=4.0, obsnoise=None)
    assert isinstance(mon, monitors.EEG)
    assert mon.reference is None
    assert mon._gain_is_explicit is True


def test_forward_operator_mixed_meeg_ssp_whitener_and_apply_to_data(
    synthetic_surf_src, synthetic_mixed_meeg_info, synthetic_labels
):
    mne = pytest.importorskip("mne")
    info = synthetic_mixed_meeg_info.copy()
    fwd = make_synthetic_forward(synthetic_surf_src, info, fixed=False)

    # Build a valid MNE noise covariance across mag + grad + eeg
    good_names = [c for c in info["ch_names"] if c not in info["bads"]]
    diag_vars = []
    for c in good_names:
        if c.startswith("MAG"):
            diag_vars.append(1e-26)
        elif c.startswith("GRAD"):
            diag_vars.append(1e-24)
        else:
            diag_vars.append(1e-12)
    cov_data = np.diag(diag_vars)
    noise_cov = mne.Covariance(
        data=cov_data,
        names=good_names,
        bads=[],
        projs=info["projs"],
        nfree=100,
    )

    op = forward_operator_from_mne(
        fwd,
        labels=synthetic_labels,
        info=info,
        noise_cov=noise_cov,
        apply_ssp=True,
        dipole_scale=1e-9,
    )
    assert op.modality == "Projection"
    assert op.gain.shape == (11, 4)  # 4 mag + 4 grad + 3 good eeg
    assert op.ssp_projector is not None
    assert op.whitener is not None

    # Exact algebraic consistency: apply_to_data(raw_gain @ s * dipole_scale) == gain @ s
    rng = np.random.default_rng(7)
    s = rng.normal(size=(4, 30))
    raw_sensor = op.raw_gain @ s * op.dipole_scale
    y_from_arr = op.apply_to_data(raw_sensor)
    y_expected = op.gain @ s
    assert np.allclose(y_from_arr, y_expected, rtol=1e-10, atol=1e-10)

    # Verify (n_t, n_ch) ndarray transpose handling and as_tvb_target=True
    y_tvb = op.apply_to_data(raw_sensor.T, as_tvb_target=True)
    assert y_tvb.shape == (30, 1, 11, 1)
    assert np.allclose(y_tvb[:, 0, :, 0].T, y_expected, rtol=1e-10, atol=1e-10)

    # Verify Raw, Evoked, and Epochs inputs
    full_data = np.zeros((len(info["ch_names"]), 30))
    for i, cname in enumerate(op.ch_names):
        full_data[info["ch_names"].index(cname)] = raw_sensor[i]
    raw = mne.io.RawArray(full_data, info.copy(), verbose=False)
    evoked = mne.EvokedArray(full_data, info.copy(), tmin=0.0, verbose=False)
    epochs = mne.EpochsArray(np.stack([full_data, 2.0 * full_data], axis=0), info.copy(), verbose=False)

    assert np.allclose(op.apply_to_data(raw), y_expected, rtol=1e-10, atol=1e-10)
    assert np.allclose(op.apply_to_data(evoked), y_expected, rtol=1e-10, atol=1e-10)
    y_ep = op.apply_to_data(epochs, as_tvb_target=True)
    assert y_ep.shape == (30, 1, 11, 2)
    assert np.allclose(y_ep[:, 0, :, 0].T, y_expected, rtol=1e-10, atol=1e-10)
    assert np.allclose(y_ep[:, 0, :, 1].T, 2.0 * y_expected, rtol=1e-10, atol=1e-10)


def test_forward_operator_seeg_bipolar_and_mixed_src(
    synthetic_mixed_src, synthetic_seeg_info, synthetic_labels
):
    mne = pytest.importorskip("mne")
    fwd_mix = make_synthetic_forward(synthetic_mixed_src, synthetic_seeg_info, fixed=False)
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]

    # Monopolar noise covariance on good sEEG contacts
    good_ch = [c for c in synthetic_seeg_info["ch_names"] if c not in synthetic_seeg_info["bads"]]
    noise_cov = mne.Covariance(
        data=np.diag(np.linspace(1.0, 2.0, len(good_ch)) * 1e-10),
        names=good_ch,
        bads=[],
        projs=[],
        nfree=50,
    )

    op = forward_operator_from_mne(
        fwd_mix,
        labels=mixed_labels,
        info=synthetic_seeg_info,
        noise_cov=noise_cov,
        auto_bipolar_seeg=True,
    )
    assert op.modality == "SEEG"
    # Good contacts: A1, A2, A3, A'1, A'2, A'3 -> 4 bipolar pairs
    assert op.out_ch_names == ["A1-A2", "A2-A3", "A'1-A'2", "A'2-A'3"]
    assert op.gain.shape == (4, 5)  # 4 bipolar channels x (4 cortical + 1 subcortical)
    assert np.all(np.isfinite(op.gain))
    assert np.linalg.norm(op.gain[:, 4]) > 0.0  # Subcortical column populated via SVD

    # Algebraic consistency with monopolar data
    rng = np.random.default_rng(11)
    s = rng.normal(size=(5, 20))
    mono_data = op.raw_gain @ s
    assert np.allclose(op.apply_to_data(mono_data), op.gain @ s, rtol=1e-10, atol=1e-10)


def test_forward_operator_monitor_in_classic_cpp_mosaic_and_fit_problem(
    synthetic_mixed_src, synthetic_eeg_info, synthetic_labels
):
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]
    conn = connectivity_from_mne(synthetic_mixed_src, mixed_labels, speed=4.0)
    assert not conn.cortical[4]  # Includes a subcortical node!

    fwd = make_synthetic_forward(synthetic_mixed_src, synthetic_eeg_info, fixed=False)
    op = forward_operator_from_mne(
        fwd,
        labels=mixed_labels,
        info=synthetic_eeg_info,
        reference="average",
        dipole_scale=1e-3,
    )
    assert op.gain.shape == (8, 5)
    expected_subcort_col = op.gain[:, 4].copy()

    dt = 0.5
    period = 2.0
    sim_len = 20.0
    conn.set_idelays(dt)
    horizon = int(conn.horizon)
    ic = np.zeros((horizon, 2, 5, 1), dtype=np.float64)
    ic[:, 0, :, 0] = np.linspace(-0.5, 0.5, 5)

    # 1. Classic Simulator: Python vs C++ backend parity + subcortical gain preserved
    mon_py = op.to_tvb_monitor(period_ms=period, obsnoise=None)
    mon_cpp = op.to_tvb_monitor(period_ms=period, obsnoise=None)

    sim_py = Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.02])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon_py,),
        initial_conditions=ic.copy(),
        simulation_length=sim_len,
        backend="python",
    ).configure()
    sim_cpp = Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.02])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon_cpp,),
        initial_conditions=ic.copy(),
        simulation_length=sim_len,
        backend="cpp",
    ).configure()

    # Subcortical gain column MUST NOT be overwritten by analytic()
    assert np.allclose(mon_py.gain[:, 4], expected_subcort_col)
    assert np.allclose(mon_cpp.gain[:, 4], expected_subcort_col)

    (t_py, y_py), = sim_py.run()
    (t_cpp, y_cpp), = sim_cpp.run()
    assert y_py.shape == y_cpp.shape
    assert y_cpp.shape[2] == op.n_out
    assert np.allclose(t_py, t_cpp, atol=1e-4)
    assert np.allclose(y_py, y_cpp, rtol=1e-3, atol=1e-4)

    # 2. Mosaic Simulator (backend="cpp")
    sub = Subnetwork(
        name="brain",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=conn.number_of_regions,
        node_indices=np.arange(conn.number_of_regions, dtype=int),
    )
    proj = InterProjection(
        source=sub,
        target=sub,
        source_cvar="V",
        target_cvar="V",
        weights=sp.csr_matrix(conn.weights),
        lengths=sp.csr_matrix(conn.tract_lengths),
        cv=float(conn.speed[0]),
        dt=dt,
        cfun=coupling.Linear(a=np.array([0.02])),
    )
    nets = NetworkSet(subnets=[sub], projections=[proj])
    mon_mosaic = op.to_tvb_monitor(period_ms=period, obsnoise=None)
    msim = MosaicSimulator(
        nets=nets,
        monitors=[mon_mosaic],
        simulation_length=sim_len,
        backend="cpp",
    )
    msim.configure()
    (t_m, y_m), = msim.run()
    assert y_m.shape[2] == op.n_out
    assert np.all(np.isfinite(y_m))

    # 3. FitProblem C++ adjoint gradient verification through ForwardOperator monitor!
    sim_fit = Simulator(
        model=models.Generic2dOscillator(a=np.array([-2.0])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.02])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(op.to_tvb_monitor(period_ms=period, obsnoise=None),),
        initial_conditions=ic.copy(),
        simulation_length=sim_len,
        backend="cpp",
    ).configure()
    target_data = y_cpp * 1.15  # perturbed sensor target
    problem = FitProblem(
        sim_fit,
        targets=[TrajectoryTarget(target_data=target_data, monitor_idx=0)],
        params=[FitParameter(path="model.a", initial=-2.0)],
        simulation_length=sim_len,
    )
    z0 = problem.initial_z()
    loss0, grad0 = problem.loss_and_grad(z0)
    assert np.isfinite(loss0) and loss0 > 0.0
    assert np.all(np.isfinite(grad0))

    # Finite-difference check on C++ adjoint gradient through the EEG ForwardOperator
    eps = 1e-3
    lp, _ = problem.loss_and_grad(z0 + eps)
    lm, _ = problem.loss_and_grad(z0 - eps)
    fd_grad = (lp - lm) / (2.0 * eps)
    assert np.isclose(grad0[0], fd_grad, rtol=1e-2, atol=1e-4)


def test_vep_inv_square_operator_and_project_seeg_to_parcels():
    # 3 parcels, 2 points each
    src_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [30.0, 0.0, 0.0],
            [31.0, 0.0, 0.0],
            [60.0, 0.0, 0.0],
            [61.0, 0.0, 0.0],
        ]
    )
    src_labels = ["P0", "P0", "P1", "P1", "P2", "P2"]
    # 2 shafts: A1..A3 near P0, B1..B2 near P2
    sen_pos = np.array(
        [
            [2.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [58.0, 0.0, 0.0],
            [62.0, 0.0, 0.0],
        ]
    )
    sen_names = ["A1", "A2", "A3", "B1", "B2"]
    op = vep_inv_square_operator(
        src_pts,
        sen_pos,
        sen_names,
        ["P0", "P1", "P2"],
        source_labels_per_point=src_labels,
        eps_mm=2.0,
        auto_bipolar_seeg=True,
    )
    assert isinstance(op, ForwardOperator)
    assert op.out_ch_names == ["A1-A2", "A2-A3", "B1-B2"]
    assert op.gain.shape == (3, 3)
    # Midpoint of A1-A2 is (3, 0, 0): closest to P0
    assert op.gain[0, 0] > op.gain[0, 1] > op.gain[0, 2]
    # Midpoint of B1-B2 is (60, 0, 0): closest to P2
    assert op.gain[2, 2] > op.gain[2, 1] > op.gain[2, 0]

    # Back-project a synthetic seizure envelope active on B1-B2 (near P2)
    t = np.linspace(0.0, 1.0, 40)
    slp = np.zeros((40, 3))
    slp[:, 2] = 5.0 * np.exp(-2.0 * t)  # strong early activity on B1-B2
    feats = project_seeg_to_parcels(slp, op)
    assert feats["parcel_ts"].shape == (3, 40)
    assert np.argmax(feats["ptp_z"]) == 2
    assert np.argmax(feats["early_mean_z"]) == 2
    assert np.allclose(feats["gain_norm"].sum(axis=0), 1.0)

    # Bounds guards on project_seeg_to_parcels
    with pytest.raises(ValueError, match="early_fraction"):
        project_seeg_to_parcels(slp, op, early_fraction=0.0)
    with pytest.raises(ValueError, match="early_fraction"):
        project_seeg_to_parcels(slp, op, early_fraction=1.5)
    with pytest.raises(ValueError, match="time sample"):
        project_seeg_to_parcels(np.zeros((0, 3)), op)


def test_mixed_forward_head_frame_src_no_double_rotation_and_surf_ori_free(
    synthetic_mixed_src, synthetic_eeg_info, synthetic_labels
):
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    # Non-identity 90-degree rotation MRI -> HEAD
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.array([0.01, -0.02, 0.005])
    mri_head_t = mne.Transform("mri", "head", T)

    # 1. Reference mixed forward with MRI-frame src (normals rotated once by mri_head_t)
    fwd_mri_src = make_synthetic_forward(
        synthetic_mixed_src, synthetic_eeg_info, fixed=False, trans=mri_head_t
    )
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]
    op_ref = forward_operator_from_mne(
        fwd_mri_src, labels=mixed_labels, info=synthetic_eeg_info, reduction="mean"
    )

    # 2. Real-MNE HEAD-frame src inside fwd (src['rr'] and src['nn'] already transformed to HEAD)
    fwd_head_src = fwd_mri_src.copy()
    head_src_spaces = []
    for s in fwd_mri_src["src"]:
        sc = s.copy()
        sc["rr"] = mne.transforms.apply_trans(mri_head_t, s["rr"], move=True)
        sc["nn"] = mne.transforms.apply_trans(mri_head_t, s["nn"], move=False)
        sc["coord_frame"] = FIFF.FIFFV_COORD_HEAD
        head_src_spaces.append(sc)
    fwd_head_src["src"] = mne.SourceSpaces(head_src_spaces)

    op_head = forward_operator_from_mne(
        fwd_head_src, labels=mixed_labels, info=synthetic_eeg_info, reduction="mean"
    )
    np.testing.assert_allclose(op_head.gain, op_ref.gain, rtol=1e-10, atol=1e-12)

    # 3. surf_ori=True free-orientation mixed forward: 3rd local axis [:, :, 2] is surface normal
    fwd_surf_ori = fwd_mri_src.copy()
    G_raw = fwd_mri_src["sol"]["data"].copy()
    n_ch = G_raw.shape[0]
    G_rot = G_raw.copy()
    v_off = 0
    for s in fwd_mri_src["src"]:
        nv = len(s["vertno"])
        if s["type"] == "surf":
            vno = s["vertno"]
            nn_head = mne.transforms.apply_trans(mri_head_t, s["nn"][vno], move=False)
            nn_head = nn_head / np.linalg.norm(nn_head, axis=1, keepdims=True)
            G_blk = G_raw[:, 3 * v_off : 3 * (v_off + nv)].reshape(n_ch, nv, 3)
            G_local = np.zeros_like(G_blk)
            # Put exact surface-normal projection in local z-axis [:, :, 2]
            G_local[:, :, 2] = np.einsum("cvk,vk->cv", G_blk, nn_head)
            G_rot[:, 3 * v_off : 3 * (v_off + nv)] = G_local.reshape(n_ch, 3 * nv)
        v_off += nv
    fwd_surf_ori["sol"] = dict(fwd_mri_src["sol"], data=G_rot)
    fwd_surf_ori["surf_ori"] = True

    op_surf_ori = forward_operator_from_mne(
        fwd_surf_ori, labels=mixed_labels, info=synthetic_eeg_info, reduction="mean"
    )
    np.testing.assert_allclose(op_surf_ori.gain, op_ref.gain, rtol=1e-10, atol=1e-12)


def test_mixed_meeg_car_whitener_preserves_magnetometers_and_apply_ssp_false(
    synthetic_surf_src, synthetic_mixed_meeg_info, synthetic_labels
):
    mne = pytest.importorskip("mne")
    info = synthetic_mixed_meeg_info.copy()
    fwd = make_synthetic_forward(synthetic_surf_src, info, fixed=False)

    good_names = [c for c in info["ch_names"] if c not in info["bads"]]
    diag_vars = []
    for c in good_names:
        if c.startswith("MAG"):
            diag_vars.append(1e-26)
        elif c.startswith("GRAD"):
            diag_vars.append(1e-24)
        else:
            diag_vars.append(1e-12)
    noise_cov = mne.Covariance(
        data=np.diag(diag_vars),
        names=good_names,
        bads=[],
        projs=info["projs"],
        nfree=100,
    )

    # Combined mixed MEG+EEG + reference="average" exercises the post-montage whitener path!
    op_car = forward_operator_from_mne(
        fwd,
        labels=synthetic_labels,
        info=info,
        noise_cov=noise_cov,
        reference="average",
        apply_ssp=False,
    )
    assert op_car.whitener is not None
    # Magnetometer rows (0..3) MUST NOT be zeroed alongside 1e-12 EEG variances!
    W = op_car.whitener
    C_post = op_car.montage_matrix @ np.diag(diag_vars) @ op_car.montage_matrix.T
    WCWt = W @ C_post @ W.T
    # All 4 MAG + 4 GRAD diagonals must be 1.0 (not 0.0!)
    np.testing.assert_allclose(np.diag(WCWt)[:8], 1.0, atol=1e-10)
    # EEG CAR subspace has rank 3 - 1 = 2 -> trace of EEG block == 2.0
    np.testing.assert_allclose(np.trace(WCWt[8:, 8:]), 2.0, atol=1e-10)
    assert np.all(np.linalg.norm(op_car.gain[:4], axis=1) > 0.0)

    # apply_ssp=False without montage_matrix clears projs before mne.cov.compute_whitener
    op_no_ssp = forward_operator_from_mne(
        fwd,
        labels=synthetic_labels,
        info=info,
        noise_cov=noise_cov,
        apply_ssp=False,
    )
    assert op_no_ssp.ssp_projector is None
    W_ns = op_no_ssp.whitener
    # Full rank (all 11 channels whitened to identity without SSP rank reduction)
    np.testing.assert_allclose(W_ns @ np.diag(diag_vars) @ W_ns.T, np.eye(11), atol=1e-10)


def test_pure_surface_forward_raises_on_unmatched_volume_label_and_bipolar_eeg_sensors(
    synthetic_surf_src, synthetic_eeg_info, synthetic_labels
):
    fwd = make_synthetic_forward(synthetic_surf_src, synthetic_eeg_info, fixed=False)
    with pytest.raises(KeyError, match="pure-surface"):
        forward_operator_from_mne(
            fwd,
            labels=list(synthetic_labels) + ["Left-Hippocampus"],
            info=synthetic_eeg_info,
        )

    # Bipolar EEG montage creates SensorsEEG (not SensorsInternal)
    op_bip_eeg = forward_operator_from_mne(
        fwd,
        labels=synthetic_labels,
        info=synthetic_eeg_info,
        bipolar_pairs=[("EEG001", "EEG002"), ("EEG003", "EEG004")],
    )
    assert isinstance(op_bip_eeg.sensors, SensorsEEG)
    assert list(op_bip_eeg.sensors.labels) == ["EEG001-EEG002", "EEG003-EEG004"]
