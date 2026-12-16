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

"""Validation tests for cortical neural-field patch dipole fitting (``tvb.mne.patch``)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.mne.patch import (
    CorticalPatch,
    PatchForward,
    build_local_field_connectivity,
    build_local_field_lengths,
    build_patch_mosaic_simulator,
    extract_cortical_patch,
    fit_neural_field_patch,
    geodesic_gaussian_kernel,
    patch_vertex_forward,
)


# ---------------------------------------------------------------------------
# Deterministic folded-sulcus cortical sheet & Biot-Savart MEG fixture
# ---------------------------------------------------------------------------


def _make_folded_sulcus_mesh(nx: int = 15, ny: int = 13, span_mm: float = 56.0):
    """Build a folded cortical sheet with a deep central sulcus and opposing walls.

    Returns ``(rr_m, nn, tris)`` where ``rr_m`` is in meters, ``nn`` are unit
    outward surface normals (reversing orientation across the sulcal fold), and
    ``tris`` are consistent outward-oriented triangles.
    """
    u = np.linspace(-0.5 * span_mm, 0.5 * span_mm, nx)
    v = np.linspace(-0.5 * span_mm, 0.5 * span_mm, ny)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    # Deep central sulcus along u = 0 with two gyral crowns at u = +-14 mm
    # z(u, v) creates steep opposing sulcal walls whose normals flip sign in x!
    sulcus_depth_mm = 16.0
    sulcus_width_mm = 7.5
    z_mm = (
        65.0
        - sulcus_depth_mm * np.exp(-0.5 * (uu / sulcus_width_mm) ** 2)
        + 3.5 * np.sin(2.0 * np.pi * vv / span_mm)
    )
    # Slight folding overhang / curvature in x, y
    x_mm = 38.0 + uu
    y_mm = -18.0 + vv

    rr_mm = np.column_stack([x_mm.ravel(), y_mm.ravel(), z_mm.ravel()])

    # Build regular grid triangles
    tris = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a = i * ny + j
            b = (i + 1) * ny + j
            c = (i + 1) * ny + (j + 1)
            d = i * ny + (j + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    tris = np.asarray(tris, dtype=np.int32)

    # Exact outward vertex normals from averaged face cross-products
    p0 = rr_mm[tris[:, 0]]
    p1 = rr_mm[tris[:, 1]]
    p2 = rr_mm[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    nn = np.zeros_like(rr_mm)
    for k in range(3):
        np.add.at(nn, tris[:, k], fn)
    norms = np.linalg.norm(nn, axis=1, keepdims=True)
    nn = nn / np.maximum(norms, 1e-12)
    # Orient consistently outward (+z on gyral crowns)
    if np.mean(nn[:, 2]) < 0.0:
        nn = -nn
        tris = tris[:, [0, 2, 1]]

    return rr_mm * 1e-3, nn, tris


def _make_folded_sulcus_mne_objects():
    """Build synthetic MNE SourceSpaces, Forward, Info, and NoiseCov on a folded sulcus."""
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    rr_r, nn_r, tris_r = _make_folded_sulcus_mesh(nx=15, ny=13, span_mm=56.0)
    # Mirror for left hemisphere (inactive in our rh patch tests)
    rr_l = rr_r.copy()
    rr_l[:, 0] = -rr_l[:, 0]
    nn_l = nn_r.copy()
    nn_l[:, 0] = -nn_l[:, 0]
    tris_l = tris_r[:, [0, 2, 1]].copy()

    def _hemi(rr, nn, tris, sid):
        n = len(rr)
        return {
            "id": sid,
            "type": "surf",
            "coord_frame": FIFF.FIFFV_COORD_MRI,
            "np": n,
            "ntri": len(tris),
            "rr": rr,
            "nn": nn,
            "tris": tris,
            "use_tris": tris,
            "nuse": n,
            "nuse_tri": len(tris),
            "vertno": np.arange(n, dtype=np.int64),
            "inuse": np.ones(n, dtype=np.int32),
            "subject_his_id": "folded_synth",
            "dist": None,
            "dist_limit": None,
            "nearest": None,
            "nearest_dist": None,
            "pinfo": None,
            "patch_inds": None,
        }

    src = mne.SourceSpaces(
        [
            _hemi(rr_l, nn_l, tris_l, FIFF.FIFFV_MNE_SURF_LEFT_HEMI),
            _hemi(rr_r, nn_r, tris_r, FIFF.FIFFV_MNE_SURF_RIGHT_HEMI),
        ]
    )

    # On-scalp 24-sensor magnetometer grid positioned ~14 mm above the folded rh sheet
    sx = np.linspace(14.0, 62.0, 6)
    sy = np.linspace(-42.0, 6.0, 4)
    sxx, syy = np.meshgrid(sx, sy, indexing="ij")
    sens_pos_m = np.column_stack(
        [sxx.ravel(), syy.ravel(), np.full(sxx.size, 81.0)]
    ) * 1e-3
    # Radial + tilted magnetometer orientations so both radial & tangential dipoles couple cleanly
    sens_ori = np.zeros_like(sens_pos_m)
    sens_ori[:, 2] = 1.0
    sens_ori[:, 0] = 0.25 * (sxx.ravel() - 38.0) / 24.0
    sens_ori[:, 1] = 0.25 * (syy.ravel() - (-18.0)) / 24.0
    sens_ori /= np.linalg.norm(sens_ori, axis=1, keepdims=True)

    n_ch = sens_pos_m.shape[0]
    ch_names = [f"OPM{i + 1:02d}" for i in range(n_ch)]
    info = mne.create_info(ch_names=ch_names, sfreq=500.0, ch_types="mag")
    with info._unlock():
        for i in range(n_ch):
            loc = np.zeros(12, dtype=np.float64)
            loc[:3] = sens_pos_m[i]
            loc[9:12] = sens_ori[i]
            info["chs"][i]["loc"] = loc
            info["chs"][i]["coord_frame"] = FIFF.FIFFV_COORD_HEAD

    # Exact free-space Biot-Savart magnetic leadfield: B(r) = (mu0 / 4pi) * (q x R) / |R|^3
    mu0_4pi = 1e-7
    all_rr = np.vstack([rr_l, rr_r])
    all_nn = np.vstack([nn_l, nn_r])
    n_src = all_rr.shape[0]
    G_free = np.zeros((n_ch, 3 * n_src), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for ci in range(n_ch):
        R = sens_pos_m[ci][None, :] - all_rr  # (n_src, 3)
        r3 = np.maximum(np.linalg.norm(R, axis=1) ** 3, 1e-12)
        for ax in range(3):
            q_cross_R = np.cross(eye3[ax][None, :], R)  # (n_src, 3)
            b_proj = mu0_4pi * (q_cross_R @ sens_ori[ci]) / r3
            G_free[ci, ax::3] = b_proj

    fwd = mne.Forward(
        {
            "source_ori": FIFF.FIFFV_MNE_FREE_ORI,
            "coord_frame": FIFF.FIFFV_COORD_HEAD,
            "nsource": n_src,
            "nchan": n_ch,
            "sol": {
                "data": G_free,
                "row_names": ch_names,
                "col_names": [],
                "nrow": n_ch,
                "ncol": 3 * n_src,
            },
            "sol_grad": None,
            "_orig_sol": G_free.copy(),
            "_orig_sol_grad": None,
            "_orig_source_ori": FIFF.FIFFV_MNE_FREE_ORI,
            "mri_head_t": mne.Transform("mri", "head", np.eye(4)),
            "info": info.copy(),
            "src": src.copy(),
            "source_rr": all_rr,
            "source_nn": np.repeat(eye3[None, :, :], n_src, axis=0).reshape(-1, 3),
            "surf_ori": False,
        }
    )

    noise_std = 15e-15  # 15 fT sensor noise
    cov_data = (noise_std ** 2) * np.eye(n_ch, dtype=np.float64)
    noise_cov = mne.Covariance(
        data=cov_data,
        names=ch_names,
        bads=[],
        projs=[],
        nfree=200,
    )
    return src, fwd, info, noise_cov


# ---------------------------------------------------------------------------
# Pure-NumPy / lazy-import unit tests (no MNE required)
# ---------------------------------------------------------------------------


def test_patch_module_does_not_eagerly_import_mne():
    """Importing ``tvb.mne.patch`` must not pull ``mne`` into ``sys.modules``."""
    code = (
        "import sys; import tvb.mne.patch; "
        "assert 'mne' not in sys.modules, 'mne was eagerly imported!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import failed: {proc.stderr}"


def test_geodesic_gaussian_kernel_and_local_connectivity_pure_numpy():
    """Verify Kronecker delta at sigma=0, area-weighted Gaussian, and CSR normalization."""
    d = np.array(
        [
            [0.0, 4.0, 9.0, 18.0],
            [4.0, 0.0, 5.0, 14.0],
            [9.0, 5.0, 0.0, 9.0],
            [18.0, 14.0, 9.0, 0.0],
        ],
        dtype=np.float64,
    )
    areas = np.array([10.0, 12.0, 8.0, 15.0], dtype=np.float64)

    # sigma = 0 -> exact Kronecker delta identity matrix
    k0 = geodesic_gaussian_kernel(d, 0.0, vertex_areas_mm2=areas)
    np.testing.assert_allclose(k0, np.eye(4), atol=1e-12)

    # 1D sigma = 0 -> exact one-hot at center
    k0_1d = geodesic_gaussian_kernel(d[2], 0.0, vertex_areas_mm2=areas)
    np.testing.assert_allclose(k0_1d, [0.0, 0.0, 1.0, 0.0], atol=1e-12)

    # Positive sigma -> normalized, strictly decreasing with distance (for unit areas)
    k6 = geodesic_gaussian_kernel(d[0], 6.0, normalize=True)
    assert np.isclose(k6.sum(), 1.0)
    assert np.all(np.diff(k6) < 0.0)

    # Sparse CSR Gaussian connectivity: zero diagonal, row-sum == 1
    W = build_local_field_connectivity(d, kernel_sigma_mm=6.0, mexican_hat=False)
    assert sp.isspmatrix_csr(W)
    np.testing.assert_allclose(W.diagonal(), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0, atol=1e-12)

    # Matching geodesic lengths CSR
    L = build_local_field_lengths(d, W)
    assert sp.isspmatrix_csr(L)
    assert L.nnz == W.nnz
    assert np.all(L.data > 0.0)

    # Mexican-hat kernel produces both excitatory (>0) and inhibitory (<0) weights
    W_mh = build_local_field_connectivity(
        d, kernel_sigma_mm=5.0, mexican_hat=True, inhib_sigma_mm=10.0, inhib_ratio=0.6
    )
    assert sp.isspmatrix_csr(W_mh)
    assert np.any(W_mh.data > 0.0) and np.any(W_mh.data < 0.0)


# ---------------------------------------------------------------------------
# MNE-backed cortical patch geometry, sulcal cancellation & recovery tests
# ---------------------------------------------------------------------------


def test_extract_cortical_patch_geodesic_axioms():
    """Verify exact geodesic metric properties on folded cortical submesh."""
    src, _, _, _ = _make_folded_sulcus_mne_objects()
    # Seed right inside the central sulcus wall
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=32.0,
    )
    assert isinstance(patch, CorticalPatch)
    assert patch.hemi == "rh"
    assert patch.n_vertices >= 40
    assert patch.tris.shape[1] == 3

    D = patch.geodesic_mm
    assert D.shape == (patch.n_vertices, patch.n_vertices)
    assert np.all(np.isfinite(D))

    # 1. Zero self-distance
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-12)
    # 2. Symmetry
    np.testing.assert_allclose(D, D.T, atol=1e-10)
    # 3. Geodesic >= Euclidean everywhere
    euc = np.linalg.norm(patch.rr_mm[:, None, :] - patch.rr_mm[None, :, :], axis=2)
    assert np.all(D + 1e-9 >= euc)
    # Because of the central sulcus fold, geodesic exceeds Euclidean significantly across the fold
    assert float(np.max(D - euc)) > 3.0

    # 4. Triangle inequality on sampled triples
    rng = np.random.default_rng(7)
    idx = rng.integers(0, patch.n_vertices, size=(300, 3))
    lhs = D[idx[:, 0], idx[:, 2]]
    rhs = D[idx[:, 0], idx[:, 1]] + D[idx[:, 1], idx[:, 2]]
    assert np.all(lhs <= rhs + 1e-6)

    # 5. Positive vertex areas & unit normals
    assert np.all(patch.vertex_areas_mm2 > 0.0)
    np.testing.assert_allclose(np.linalg.norm(patch.nn, axis=1), 1.0, atol=1e-6)


def test_sulcal_wall_cancellation_on_folded_cortex():
    """Verify genuine geometric cancellation as a patch straddles opposing sulcal banks."""
    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=35.0,
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=100)
    assert isinstance(pf, PatchForward)
    assert pf.gain.shape == (len(info["ch_names"]), patch.n_vertices)

    # Pick a vertex inside the sulcal wall (high |nx| component)
    wall_idx = int(np.argmax(np.abs(patch.nn[:, 0])))
    G = pf.gain
    col_norms = np.linalg.norm(G, axis=0)

    def _cancel(sigma_mm: float) -> float:
        w = geodesic_gaussian_kernel(
            patch.geodesic_mm[wall_idx],
            sigma_mm,
            vertex_areas_mm2=patch.vertex_areas_mm2,
            normalize=True,
        )
        coh = float(np.linalg.norm(G @ w))
        incoh = float(np.dot(col_norms, w))
        return 1.0 - coh / max(incoh, 1e-15)

    c0 = _cancel(0.0)
    c8 = _cancel(8.0)
    c18 = _cancel(18.0)

    assert np.isclose(c0, 0.0, atol=1e-12)
    assert c8 > 0.08, f"Expected noticeable cancellation at sigma=8mm, got {c8:.3f}"
    assert c18 > c8 + 0.10, f"Expected growing sulcal cancellation across banks: c8={c8:.3f}, c18={c18:.3f}"
    assert c18 > 0.25, f"Expected substantial (>25%) sulcal cancellation at sigma=18mm, got {c18:.3f}"


@pytest.mark.parametrize(
    ("sigma_true", "max_sigma_err", "max_pos_err"),
    [
        (0.0, 3.0, 5.0),
        (10.0, 3.0, 5.0),
        (20.0, 4.0, 5.0),
    ],
)
def test_ground_truth_synthetic_extent_recovery(sigma_true, max_sigma_err, max_pos_err):
    """Benchmark ground-truth recovery of sigma in {0, 10, 20} mm on a folded sulcus."""
    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=36.0,
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=200)

    # Place ground-truth patch on the anterior sulcal wall (high tangential sensitivity)
    wall_candidates = np.where((patch.rr_mm[:, 0] > 38.0) & (patch.rr_mm[:, 0] < 48.0) & (np.abs(patch.rr_mm[:, 1] + 18.0) < 6.0))[0]
    true_idx = int(wall_candidates[np.argmax(np.abs(patch.nn[wall_candidates, 0]))])

    w_true = geodesic_gaussian_kernel(
        patch.geodesic_mm[true_idx],
        sigma_true,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=True,
    )
    g_true = pf.gain @ w_true

    # Realistic evoked temporal waveform (30 samples, whitened SNR ~ 12)
    rng = np.random.default_rng(100 + int(sigma_true))
    n_t = 30
    times = np.arange(n_t, dtype=np.float64) * 0.002
    wf = np.sin(np.linspace(0.0, np.pi, n_t))
    # Scale so peak whitened signal RMS across channels is ~12 sigma
    scale = 12.0 * np.sqrt(pf.n_channels) / max(float(np.linalg.norm(g_true)), 1e-15)
    Y_clean = np.outer(g_true, scale * wf)
    Y_obs = Y_clean + rng.normal(0.0, 1.0, size=Y_clean.shape)

    sigma_grid = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 20.0, 24.0, 28.0)
    res = fit_neural_field_patch(
        Y_obs,
        pf,
        patch,
        times=times,
        sigma_grid_mm=sigma_grid,
        overdispersion="none",
        refine_neural_field=False,
        return_stc=True,
    )

    sigma_err = abs(res.sigma_map_mm - sigma_true)
    pos_err = float(patch.geodesic_mm[true_idx, res.center_vertex])

    assert sigma_err <= max_sigma_err, (
        f"sigma_true={sigma_true}mm: MAP={res.sigma_map_mm}mm (mean={res.sigma_mean_mm:.1f}mm, "
        f"CI90={res.sigma_ci90_mm}), err={sigma_err:.1f}mm > {max_sigma_err}mm"
    )
    assert pos_err <= max_pos_err, (
        f"sigma_true={sigma_true}mm: pos_err={pos_err:.2f}mm > {max_pos_err}mm"
    )
    assert np.isclose(np.sum(res.posterior_v0_sigma), 1.0, atol=1e-10)
    assert res.stc_patch is not None
    assert res.stc_patch.data.shape == (patch.n_vertices, n_t)

    if sigma_true >= 10.0:
        assert res.log_bayes_factor_patch_vs_point > 5.0
        assert res.gof_patch > res.gof_point_dipole


def test_stage2_mosaic_local_projection_adjoint_recovery():
    """Verify C++ reverse-mode adjoints recover stimulus scale & lateral field coupling."""
    from tvb.simulator.fit import (
        FitParameter,
        FitProblem,
        ScipyOptimizer,
        TrajectoryTarget,
    )

    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=24.0,
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=200)

    # Normalize gain so O(1) cortical states produce O(1) whitened sensor signals
    g_norm = float(np.linalg.norm(pf.gain[:, patch.center_vertex]))
    G_scaled = pf.gain * (np.sqrt(pf.n_channels) / max(g_norm, 1e-15))

    true_stim_scale = 2.2
    true_lat_scale = 0.42
    true_g = -0.85

    sim_true, ic0, W_lat = build_patch_mosaic_simulator(
        patch,
        G_scaled,
        center_vertex=patch.center_vertex,
        stim_sigma_mm=6.0,
        stim_onset_ms=8.0,
        stim_tau_ms=10.0,
        stim_scale=1.0,
        kernel_sigma_mm=6.0,
        lateral_scale=true_lat_scale,
        lateral_cv_mm_ms=1.5,
        model_a=0.0,
        model_b=-0.30,
        model_d=0.08,
        model_g=true_g,
        dt_ms=1.0,
        period_ms=2.0,
        simulation_length_ms=50.0,
    )
    assert sp.isspmatrix_csr(W_lat)
    assert W_lat.nnz > 0

    # Generate exact synthetic target through the C++ compiled forward rollout
    prob_gen = FitProblem(
        sim_true,
        params=[FitParameter("stimulus.scale", initial=true_stim_scale)],
        targets=[TrajectoryTarget(np.zeros((25, 1, pf.n_channels, 1)))],
        initial_states=ic0,
    )
    y_true_tvb = np.asarray(prob_gen.predict(prob_gen.initial_z())[0][1], dtype=np.float64)

    # Perturbed initial guess for L-BFGS-B adjoint inversion
    sim_init, ic_init, _ = build_patch_mosaic_simulator(
        patch,
        G_scaled,
        center_vertex=patch.center_vertex,
        stim_sigma_mm=6.0,
        stim_onset_ms=8.0,
        stim_tau_ms=10.0,
        stim_scale=1.0,
        kernel_sigma_mm=6.0,
        lateral_scale=0.12,
        lateral_cv_mm_ms=1.5,
        model_a=0.0,
        model_b=-0.30,
        model_d=0.08,
        model_g=-1.20,
        dt_ms=1.0,
        period_ms=2.0,
        simulation_length_ms=50.0,
    )
    prob = FitProblem(
        sim_init,
        params=[
            FitParameter("stimulus.scale", initial=1.1, bounds=(0.1, 6.0)),
            FitParameter("patch.g", initial=-1.20, bounds=(-2.5, -0.35)),
            FitParameter("patch.intra.scale", initial=0.12, bounds=(0.0, 0.70)),
        ],
        targets=[TrajectoryTarget(y_true_tvb)],
        initial_states=ic_init,
    )

    init_loss, init_grad = prob.loss_and_grad(prob.initial_z())
    assert np.all(np.isfinite(init_grad))
    assert float(np.linalg.norm(init_grad)) > 1e-6

    res = ScipyOptimizer("L-BFGS-B", maxiter=45).run(prob)
    assert res.loss < 1e-3 * init_loss, (
        f"Expected >1000x loss reduction, got {init_loss:.4e} -> {res.loss:.4e}"
    )

    rec_stim = float(np.asarray(res.params["stimulus.scale"]).ravel()[0])
    rec_g = float(np.asarray(res.params["patch.g"]).ravel()[0])
    rec_lat = float(np.asarray(res.params["patch.intra.scale"]).ravel()[0])

    assert abs(rec_stim - true_stim_scale) < 0.08, f"stim: {rec_stim} vs {true_stim_scale}"
    assert abs(rec_g - true_g) < 0.05, f"g: {rec_g} vs {true_g}"
    assert abs(rec_lat - true_lat_scale) < 0.05, f"intra.scale: {rec_lat} vs {true_lat_scale}"


def test_fit_neural_field_patch_end_to_end_evoked():
    """End-to-end two-stage fit on an MNE EvokedArray with Stage-2 neural-field refinement."""
    mne = pytest.importorskip("mne")
    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=24.0,
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=200)

    # Synthesize a realistic evoked field using the Mosaic neural field itself
    g_norm = float(np.linalg.norm(pf.gain[:, patch.center_vertex]))
    G_scaled = pf.gain * (np.sqrt(pf.n_channels) / max(g_norm, 1e-15))
    sim_true, ic0, _ = build_patch_mosaic_simulator(
        patch,
        G_scaled,
        center_vertex=patch.center_vertex,
        stim_sigma_mm=8.0,
        stim_onset_ms=8.0,
        stim_tau_ms=12.0,
        stim_scale=1.8,
        kernel_sigma_mm=6.0,
        lateral_scale=0.30,
        lateral_cv_mm_ms=1.5,
        model_a=0.0,
        model_b=-0.25,
        model_d=0.08,
        model_g=-0.90,
        dt_ms=1.0,
        period_ms=2.0,
        simulation_length_ms=50.0,
    )
    ((_, y_w_tvb),) = sim_true.run(initial_conditions=ic0)
    y_w = y_w_tvb[:, 0, :, 0].T * 10.0  # (C, 25), ~10 sigma SNR

    # Map back to unwhitened Tesla units to wrap in mne.EvokedArray
    y_tesla = np.linalg.pinv(pf.whitener) @ y_w
    evoked = mne.EvokedArray(y_tesla, info, tmin=0.0, nave=200, verbose=False)

    res = fit_neural_field_patch(
        evoked,
        fwd,
        patch,
        noise_cov=cov,
        sigma_grid_mm=(0.0, 4.0, 8.0, 12.0, 18.0),
        dt_ms=1.0,
        refine_neural_field=True,
        maxiter=30,
        return_stc=True,
    )

    assert res.gof_patch > 90.0
    assert res.gof_neural_field is not None and res.gof_neural_field > 90.0
    assert res.mosaic_loss_final is not None and res.mosaic_loss_init is not None
    assert res.mosaic_loss_final < res.mosaic_loss_init
    assert isinstance(res.stc_patch, mne.SourceEstimate)
    assert isinstance(res.evoked_pred, mne.EvokedArray)
    assert res.evoked_pred.data.shape == evoked.data.shape


def test_patch_forward_to_forward_operator_and_picks_and_ssp():
    """Verify PatchForward.to_forward_operator().to_tvb_monitor(), picks, and SSP."""
    mne = pytest.importorskip("mne")
    from tvb.mne.forward import ForwardOperator
    from tvb.simulator import monitors

    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src,
        center_mri_mm=[38.0, -18.0, 50.0],
        hemi="rh",
        radius_mm=24.0,
    )

    # 1. to_forward_operator() -> to_tvb_monitor()
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=100)
    assert pf.ch_types == ["mag"] * len(info["ch_names"])
    fop = pf.to_forward_operator()
    assert isinstance(fop, ForwardOperator)
    assert fop.out_ch_names == pf.ch_names
    assert fop.ch_types == pf.ch_types
    np.testing.assert_allclose(fop.gain, pf.gain)
    np.testing.assert_allclose(fop.raw_gain, pf.raw_gain)
    mon = fop.to_tvb_monitor(period_ms=2.0)
    assert isinstance(mon, monitors.Projection)
    np.testing.assert_allclose(mon.gain, pf.gain)

    # 2. picks="all" and single channel name
    pf_all = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, picks="all")
    assert pf_all.ch_names == pf.ch_names
    pf_single = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, picks="OPM01")
    assert pf_single.ch_names == ["OPM01"]
    assert pf_single.gain.shape == (1, patch.n_vertices)

    # 3. Preserve fwd["info"]["projs"] when info=None and noise_cov is provided
    proj_vec = np.ones(len(info["ch_names"]), dtype=np.float64)
    proj_vec /= np.linalg.norm(proj_vec)
    ssp = mne.Projection(
        kind=1,
        active=False,
        desc="Average MAG",
        data={
            "nrow": 1,
            "ncol": len(info["ch_names"]),
            "row_names": None,
            "col_names": list(info["ch_names"]),
            "data": proj_vec[np.newaxis, :],
        },
    )
    fwd_ssp = fwd.copy()
    with fwd_ssp["info"]._unlock():
        fwd_ssp["info"]["projs"] = [ssp]
    pf_ssp = patch_vertex_forward(
        fwd_ssp, patch, info=None, noise_cov=cov, apply_ssp=True
    )
    assert pf_ssp.rank == len(info["ch_names"]) - 1
    assert pf_ssp.ssp_projector is not None
    # Constant vector across sensors must lie in the whitener nullspace (relative to ||W||)
    w_norm = float(np.linalg.norm(pf_ssp.whitener))
    assert float(np.linalg.norm(pf_ssp.whitener @ proj_vec)) / max(w_norm, 1.0) < 1e-12


def test_extract_cortical_patch_head_frame_transform_and_forward_input():
    """Verify HEAD->MRI transformation with rotation+translation and error without mri_head_t."""
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    src_mri, fwd_base, _, _ = _make_folded_sulcus_mne_objects()
    seed_mri_mm = np.array([38.0, -18.0, 50.0], dtype=np.float64)
    patch_ref = extract_cortical_patch(
        src_mri, center_mri_mm=seed_mri_mm, hemi="rh", radius_mm=26.0
    )

    # Build a non-trivial rigid MRI -> HEAD transform (35 deg rotation + 40 mm translation)
    theta = np.deg2rad(35.0)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = np.array([0.025, -0.030, 0.015], dtype=np.float64)
    mri_head_t = mne.Transform("mri", "head", T)

    # Transform src into HEAD coordinates
    src_head = src_mri.copy()
    for sp_h in src_head:
        sp_h["rr"] = mne.transforms.apply_trans(mri_head_t, sp_h["rr"], move=True)
        sp_h["nn"] = mne.transforms.apply_trans(mri_head_t, sp_h["nn"], move=False)
        sp_h["coord_frame"] = FIFF.FIFFV_COORD_HEAD

    # 1. Missing mri_head_t with center_mri_mm on HEAD-frame src must raise ValueError
    with pytest.raises(ValueError, match="HEAD coordinates"):
        extract_cortical_patch(src_head, center_mri_mm=seed_mri_mm, hemi="rh", radius_mm=26.0)

    # 2. Supplying mri_head_t recovers exact MRI patch (including auto-hemi selection)
    patch_from_head = extract_cortical_patch(
        src_head,
        center_mri_mm=seed_mri_mm,
        hemi=None,
        radius_mm=26.0,
        mri_head_t=mri_head_t,
    )
    assert patch_from_head.hemi == patch_ref.hemi
    np.testing.assert_array_equal(patch_from_head.vertices, patch_ref.vertices)
    np.testing.assert_allclose(patch_from_head.rr_mm, patch_ref.rr_mm, atol=1e-9)
    np.testing.assert_allclose(patch_from_head.nn, patch_ref.nn, atol=1e-9)
    np.testing.assert_allclose(patch_from_head.center_mri_mm, patch_ref.center_mri_mm, atol=1e-9)

    # 3. Passing mne.Forward directly auto-extracts src and mri_head_t
    fwd_head = fwd_base.copy()
    fwd_head["src"] = src_head
    fwd_head["mri_head_t"] = mri_head_t
    patch_from_fwd = extract_cortical_patch(
        fwd_head, center_mri_mm=seed_mri_mm, radius_mm=26.0
    )
    np.testing.assert_array_equal(patch_from_fwd.vertices, patch_ref.vertices)
    np.testing.assert_allclose(patch_from_fwd.rr_mm, patch_ref.rr_mm, atol=1e-9)


def test_stage1_continuous_sigma_prior_grid_invariance():
    """Verify uniform_continuous quadrature prevents non-uniform sigma grid bias in log BF."""
    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src, center_mri_mm=[38.0, -18.0, 50.0], hemi="rh", radius_mm=28.0
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=200)

    # Synthesize a true 10 mm patch
    w_true = geodesic_gaussian_kernel(
        patch.geodesic_mm[patch.center_vertex],
        10.0,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=True,
    )
    g_true = pf.gain @ w_true
    rng = np.random.default_rng(42)
    n_t = 20
    times = np.arange(n_t, dtype=np.float64) * 0.002
    wf = np.sin(np.linspace(0.0, np.pi, n_t))
    scale = 6.0 * np.sqrt(pf.n_channels) / max(float(np.linalg.norm(g_true)), 1e-15)
    Y_obs = np.outer(g_true, scale * wf) + rng.normal(0.0, 1.0, size=(pf.n_channels, n_t))

    grid_even = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0)
    # Heavily oversample small radii [2..8] while keeping same [4, 24] support
    grid_clustered = (0.0, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0, 12.0, 16.0, 20.0, 24.0)

    r_even_cont = fit_neural_field_patch(
        Y_obs, pf, patch, times=times, sigma_grid_mm=grid_even,
        sigma_prior="uniform_continuous", overdispersion="none",
        refine_neural_field=False, return_stc=False,
    )
    r_clus_cont = fit_neural_field_patch(
        Y_obs, pf, patch, times=times, sigma_grid_mm=grid_clustered,
        sigma_prior="uniform_continuous", overdispersion="none",
        refine_neural_field=False, return_stc=False,
    )
    r_even_disc = fit_neural_field_patch(
        Y_obs, pf, patch, times=times, sigma_grid_mm=grid_even,
        sigma_prior="uniform_grid", overdispersion="none",
        refine_neural_field=False, return_stc=False,
    )
    r_clus_disc = fit_neural_field_patch(
        Y_obs, pf, patch, times=times, sigma_grid_mm=grid_clustered,
        sigma_prior="uniform_grid", overdispersion="none",
        refine_neural_field=False, return_stc=False,
    )

    diff_cont = abs(
        r_clus_cont.log_bayes_factor_patch_vs_point - r_even_cont.log_bayes_factor_patch_vs_point
    )
    diff_disc = abs(
        r_clus_disc.log_bayes_factor_patch_vs_point - r_even_disc.log_bayes_factor_patch_vs_point
    )
    assert diff_cont < 0.35, f"Continuous quadrature BF shifted too much: {diff_cont:.3f}"
    assert diff_cont < diff_disc, (
        f"Expected continuous prior ({diff_cont:.3f}) to be more grid-invariant than discrete ({diff_disc:.3f})"
    )


def test_fit_neural_field_patch_fit_cv_and_input_validation():
    """Verify Stage-2 fit_cv=True delay adjoints and ndarray input validation."""
    src, fwd, info, cov = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src, center_mri_mm=[38.0, -18.0, 50.0], hemi="rh", radius_mm=22.0
    )
    pf = patch_vertex_forward(fwd, patch, info=info, noise_cov=cov, nave=200)

    # Validation checks on bad ndarray / times inputs
    with pytest.raises(ValueError, match="1D or 2D"):
        fit_neural_field_patch(
            np.zeros((2, pf.n_channels, 10)), pf, patch, refine_neural_field=False
        )
    with pytest.raises(ValueError, match="channel count"):
        fit_neural_field_patch(
            np.ones((pf.n_channels - 1, 10)), pf, patch, refine_neural_field=False
        )
    with pytest.raises(ValueError, match="does not match sensor data time axis"):
        fit_neural_field_patch(
            np.ones((pf.n_channels, 10)), pf, patch, times=np.arange(8) * 0.002,
            refine_neural_field=False,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        fit_neural_field_patch(
            np.ones((pf.n_channels, 5)), pf, patch,
            times=np.array([0.0, 0.002, 0.002, 0.004, 0.006]),
            refine_neural_field=False,
        )

    # Synthesize wave-spreading Mosaic target and fit with fit_cv=True
    g_norm = float(np.linalg.norm(pf.gain[:, patch.center_vertex]))
    G_scaled = pf.gain * (np.sqrt(pf.n_channels) / max(g_norm, 1e-15))
    sim_true, ic0, _ = build_patch_mosaic_simulator(
        patch,
        G_scaled,
        center_vertex=patch.center_vertex,
        stim_sigma_mm=6.0,
        stim_onset_ms=6.0,
        stim_tau_ms=10.0,
        stim_scale=1.8,
        kernel_sigma_mm=6.0,
        lateral_scale=0.35,
        lateral_cv_mm_ms=1.8,
        model_a=0.0,
        model_b=-0.25,
        model_d=0.08,
        model_g=-0.90,
        dt_ms=1.0,
        period_ms=2.0,
        simulation_length_ms=44.0,
    )
    ((t_ms_true, y_w_tvb),) = sim_true.run(initial_conditions=ic0)
    y_w = y_w_tvb[:, 0, :, 0].T * 10.0

    res = fit_neural_field_patch(
        y_w,
        pf,
        patch,
        times=t_ms_true * 1e-3,
        sigma_grid_mm=(0.0, 4.0, 8.0, 14.0),
        dt_ms=1.0,
        lateral_cv_mm_ms=1.2,
        refine_neural_field=True,
        fit_cv=True,
        maxiter=20,
        return_stc=False,
    )
    assert res.mosaic_params is not None
    assert "patch.intra.cv" in res.mosaic_params
    assert np.isfinite(res.mosaic_params["patch.intra.cv"])
    assert 0.3 <= res.mosaic_params["patch.intra.cv"] <= 6.0
    assert res.mosaic_loss_final is not None and res.mosaic_loss_init is not None
    assert res.mosaic_loss_final < res.mosaic_loss_init
    assert res.gof_neural_field is not None and res.gof_neural_field > 90.0


def test_mixed_meg_eeg_evoked_pred_reconstruction():
    """Verify evoked_pred via raw_gain preserves EEG channels alongside MEG (~1e7 scale ratio)."""
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    src, fwd_meg, info_meg, _ = _make_folded_sulcus_mne_objects()
    patch = extract_cortical_patch(
        src, center_mri_mm=[38.0, -18.0, 50.0], hemi="rh", radius_mm=26.0
    )

    # Append 8 synthetic EEG channels with realistic ~1e-6 V/nAm scale (1e7x larger than MEG T/nAm)
    n_meg = len(info_meg["ch_names"])
    n_eeg = 8
    n_tot = n_meg + n_eeg
    eeg_names = [f"EEG{i + 1:02d}" for i in range(n_eeg)]
    all_names = list(info_meg["ch_names"]) + eeg_names
    all_types = ["mag"] * n_meg + ["eeg"] * n_eeg
    info_mix = mne.create_info(ch_names=all_names, sfreq=500.0, ch_types=all_types)

    n_src = fwd_meg["nsource"]
    all_rr = fwd_meg["source_rr"]
    # Place EEG electrodes above the folded patch
    ex = np.linspace(18.0, 58.0, 4)
    ey = np.linspace(-34.0, -2.0, 2)
    exx, eyy = np.meshgrid(ex, ey, indexing="ij")
    eeg_pos_m = np.column_stack([exx.ravel(), eyy.ravel(), np.full(n_eeg, 86.0)]) * 1e-3

    # Dipole potential leadfield in homogeneous conductor: V = (q . R) / (4pi sigma |R|^3)
    sigma_cond = 0.33
    G_eeg_free = np.zeros((n_eeg, 3 * n_src), dtype=np.float64)
    for ci in range(n_eeg):
        R = eeg_pos_m[ci][None, :] - all_rr
        r3 = np.maximum(np.linalg.norm(R, axis=1) ** 3, 1e-12)
        for ax in range(3):
            G_eeg_free[ci, ax::3] = R[:, ax] / (4.0 * np.pi * sigma_cond * r3)

    G_mix_free = np.vstack([fwd_meg["sol"]["data"], G_eeg_free])
    fwd_mix = mne.Forward(
        {
            "source_ori": FIFF.FIFFV_MNE_FREE_ORI,
            "coord_frame": FIFF.FIFFV_COORD_HEAD,
            "nsource": n_src,
            "nchan": n_tot,
            "sol": {
                "data": G_mix_free,
                "row_names": all_names,
                "col_names": [],
                "nrow": n_tot,
                "ncol": 3 * n_src,
            },
            "sol_grad": None,
            "_orig_sol": G_mix_free.copy(),
            "_orig_sol_grad": None,
            "_orig_source_ori": FIFF.FIFFV_MNE_FREE_ORI,
            "mri_head_t": fwd_meg["mri_head_t"],
            "info": info_mix.copy(),
            "src": src.copy(),
            "source_rr": all_rr.copy(),
            "source_nn": fwd_meg["source_nn"].copy(),
            "surf_ori": False,
        }
    )

    # Mixed noise covariance: 15 fT MEG, 1.5 uV EEG (1e8 ratio in std, 1e16 in variance!)
    diag_var = np.concatenate(
        [np.full(n_meg, (15e-15) ** 2), np.full(n_eeg, (1.5e-6) ** 2)]
    )
    cov_mix = mne.Covariance(
        data=np.diag(diag_var),
        names=all_names,
        bads=[],
        projs=[],
        nfree=200,
    )

    pf_mix = patch_vertex_forward(fwd_mix, patch, info=info_mix, noise_cov=cov_mix, nave=100)
    assert pf_mix.ch_types == all_types

    # Generate noiseless ground-truth mixed MEG + EEG evoked from an 8 mm patch
    w_true = geodesic_gaussian_kernel(
        patch.geodesic_mm[patch.center_vertex],
        8.0,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=True,
    )
    n_t = 20
    wf = 10e-9 * np.sin(np.linspace(0.0, np.pi, n_t))
    Y_true_sens = np.outer(pf_mix.raw_gain @ w_true, wf)
    evoked_mix = mne.EvokedArray(Y_true_sens, info_mix, tmin=0.0, nave=100, verbose=False)

    res = fit_neural_field_patch(
        evoked_mix,
        pf_mix,
        patch,
        sigma_grid_mm=(0.0, 4.0, 8.0, 12.0),
        overdispersion="none",
        refine_neural_field=False,
        return_stc=False,
    )
    assert res.evoked_pred is not None
    # Both MEG and EEG channels must be accurately reconstructed (NOT zeroed by whitener pinv!)
    meg_true = Y_true_sens[:n_meg]
    meg_pred = res.evoked_pred.data[:n_meg]
    eeg_true = Y_true_sens[n_meg:]
    eeg_pred = res.evoked_pred.data[n_meg:]
    assert float(np.linalg.norm(eeg_pred)) > 0.5 * float(np.linalg.norm(eeg_true))
    np.testing.assert_allclose(meg_pred, meg_true, rtol=1e-4, atol=1e-18)
    np.testing.assert_allclose(eeg_pred, eeg_true, rtol=1e-4, atol=1e-10)
