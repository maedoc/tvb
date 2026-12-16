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

"""Tests for ``tvb.mne.connectome`` (:class:`LatentConnectome` and :func:`connectivity_from_mne`)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from tvb.mne.connectome import LatentConnectome, connectivity_from_mne


def _build_synthetic_latent(
    *,
    norm: str = "center",
    nonneg: bool = True,
    has_lengths: bool = True,
    mode: str = "deterministic",
    scalar_std: bool = False,
    with_labels: bool = False,
    parcs=("070-DesikanKilliany", "150-Destrieux"),
    sizes=(6, 8),
    nlat: int = 4,
    seed: int = 123,
) -> LatentConnectome:
    rng = np.random.default_rng(seed)
    A = rng.normal(0.0, 0.3, size=(nlat, nlat))
    prior_cov = A @ A.T + 0.25 * np.eye(nlat)
    prior_mean = rng.normal(0.0, 0.2, size=(nlat,))

    atlas_params = []
    for n in sizes:
        ne = n * (n - 1) // 2
        w_enc = rng.normal(0.0, 0.2, size=(ne, nlat))
        b_enc = rng.normal(0.0, 0.05, size=(nlat,))
        w_dec = rng.normal(0.0, 0.25, size=(nlat, ne))
        b_dec = rng.normal(0.0, 0.05, size=(ne,))
        if norm == "logit":
            mean = rng.normal(-0.5, 0.4, size=(ne,))
        else:
            mean = rng.uniform(-0.1, 0.6, size=(ne,))
        std = np.asarray(1.3) if scalar_std else rng.uniform(0.5, 1.5, size=(ne,))

        entry = {
            "w_enc": w_enc,
            "b_enc": b_enc,
            "w_dec": w_dec,
            "b_dec": b_dec,
            "mean": mean,
            "std": std,
        }
        if mode == "variational":
            entry["w_lv"] = rng.normal(0.0, 0.1, size=(ne, nlat))
            entry["b_lv"] = rng.normal(-1.0, 0.1, size=(nlat,))
        if with_labels:
            entry["labels"] = np.array([f"R{i:02d}" for i in range(n)], dtype="U128")
        if has_lengths:
            entry["w_dec_len"] = rng.normal(0.0, 2.0, size=(nlat, ne))
            entry["b_dec_len"] = rng.normal(0.0, 0.5, size=(ne,))
            entry["mean_len"] = rng.uniform(20.0, 60.0, size=(ne,))
            entry["std_len"] = np.asarray(1.0) if scalar_std else rng.uniform(0.8, 1.2, size=(ne,))
        atlas_params.append(entry)

    return LatentConnectome(
        format_version="1.0",
        parcs=parcs,
        nlat=nlat,
        mode=mode,
        norm=norm,
        nonneg=nonneg,
        has_lengths=has_lengths,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        atlas_params=atlas_params,
    )


def test_latent_connectome_npz_roundtrip_and_api(tmp_path):
    lc = _build_synthetic_latent(
        norm="zscore", nonneg=True, has_lengths=True, mode="variational", with_labels=True
    )
    out = tmp_path / "toy_crosscoder.npz"
    lc.save_npz(out)
    loaded = LatentConnectome.from_npz(out)

    assert loaded.list_parcellations() == ["070-DesikanKilliany", "150-Destrieux"]
    assert loaded.resolve_parcellation("aparc") == "070-DesikanKilliany"
    assert loaded.resolve_parcellation("dk") == "070-DesikanKilliany"
    assert loaded.resolve_parcellation("aparc.a2009s") == "150-Destrieux"
    assert loaded.resolve_parcellation("destrieux") == "150-Destrieux"
    assert loaded.n_regions("dk") == 6
    assert loaded.n_regions("destrieux") == 8

    W = loaded.mean_weights("dk")
    L = loaded.mean_lengths("dk")
    assert W.shape == (6, 6)
    assert L.shape == (6, 6)
    assert np.allclose(W, W.T)
    assert np.allclose(np.diag(W), 0.0)
    assert np.all(W >= 0.0)
    assert np.all(L >= 0.0)

    mu, logvar = loaded.encode(W, "dk", return_logvar=True)
    assert mu.shape == (loaded.nlat,)
    assert logvar is not None and logvar.shape == (loaded.nlat,)

    W_dst = loaded.translate(W, "dk", "destrieux")
    assert W_dst.shape == (8, 8)
    assert np.allclose(W_dst, W_dst.T)

    samples = loaded.sample_prior(16, rng=7)
    assert samples.shape == (16, loaded.nlat)

    xi = loaded.latent_to_whitened(samples)
    z_rec = loaded.whitened_to_latent(xi)
    assert np.allclose(z_rec, samples, atol=1e-10)


@pytest.mark.parametrize("norm", ["center", "zscore", "logit", "none"])
@pytest.mark.parametrize("nonneg", [True, False])
@pytest.mark.parametrize("scalar_std", [False, True])
def test_latent_connectome_vjp_matches_finite_differences(norm, nonneg, scalar_std):
    lc = _build_synthetic_latent(
        norm=norm, nonneg=nonneg, has_lengths=False, scalar_std=scalar_std, seed=99
    )
    rng = np.random.default_rng(1234)
    z = rng.normal(0.0, 0.3, size=(lc.nlat,))
    xi = rng.normal(0.0, 0.3, size=(lc.nlat,))
    grad_W = rng.normal(0.0, 1.0, size=(6, 6))  # Intentionally asymmetric cotangent!

    # Avoid testing right on a ReLU kink at exactly 0
    eps = 1e-6

    # Check vjp_weights (1D)
    g_z = lc.vjp_weights(z, grad_W, "dk")
    fd_z = np.zeros_like(z)
    for k in range(lc.nlat):
        zp = z.copy()
        zm = z.copy()
        zp[k] += eps
        zm[k] -= eps
        lp = float(np.sum(grad_W * lc.decode_weights(zp, "dk")))
        lm = float(np.sum(grad_W * lc.decode_weights(zm, "dk")))
        fd_z[k] = (lp - lm) / (2.0 * eps)
    assert np.allclose(g_z, fd_z, rtol=1e-5, atol=1e-6), f"norm={norm}, nonneg={nonneg}: {g_z} vs {fd_z}"

    # Check vjp_whitened_weights (1D)
    g_xi = lc.vjp_whitened_weights(xi, grad_W, "dk")
    fd_xi = np.zeros_like(xi)
    for k in range(lc.nlat):
        xp = xi.copy()
        xm = xi.copy()
        xp[k] += eps
        xm[k] -= eps
        lp = float(np.sum(grad_W * lc.decode_weights(lc.whitened_to_latent(xp), "dk")))
        lm = float(np.sum(grad_W * lc.decode_weights(lc.whitened_to_latent(xm), "dk")))
        fd_xi[k] = (lp - lm) / (2.0 * eps)
    assert np.allclose(g_xi, fd_xi, rtol=1e-5, atol=1e-6)

    # Check batched VJP consistency
    z_batch = np.stack([z, z + 0.1], axis=0)
    gW_batch = np.stack([grad_W, 0.5 * grad_W], axis=0)
    gb = lc.vjp_weights(z_batch, gW_batch, "dk")
    assert gb.shape == (2, lc.nlat)
    assert np.allclose(gb[0], g_z, atol=1e-12)


def test_latent_connectome_default_cache_if_available():
    cache_20 = Path.home() / ".cache" / "tvb" / "cap" / "crosscoder_20atlas_stopgap.npz"
    if not cache_20.is_file():
        pytest.skip("~/.cache/tvb/cap/crosscoder_20atlas_stopgap.npz not present")

    lc20 = LatentConnectome.from_default_cache("20atlas")
    assert lc20.resolve_parcellation("aparc") == "070-DesikanKilliany"
    assert lc20.resolve_parcellation("destrieux") == "150-Destrieux"
    assert lc20.resolve_parcellation("schaefer100") == "100-Schaefer17Networks"
    assert lc20.resolve_parcellation("schaefer200") == "200-Schaefer17Networks"
    assert lc20.resolve_parcellation("julich") in ("294-JuBrain", "294-Julich-Brain")
    W_dk = lc20.mean_weights("aparc")
    assert W_dk.shape == (70, 70)
    assert np.all(W_dk >= 0.0)
    assert np.allclose(W_dk, W_dk.T)

    cache_vep = Path.home() / ".cache" / "tvb" / "cap" / "crosscoder_vep162_stopgap.npz"
    if cache_vep.is_file():
        lc_vep = LatentConnectome.from_default_cache("vep162")
        assert lc_vep.n_regions("vep162") == 162
        W_vep = lc_vep.mean_weights("vep162")
        assert W_vep.shape == (162, 162)


def test_connectivity_from_mne_surface_and_mixed(synthetic_surf_src, synthetic_mixed_src, synthetic_labels):
    # Surface connectivity with distance-decay fallback
    conn = connectivity_from_mne(synthetic_surf_src, synthetic_labels, speed=5.0)
    assert conn.number_of_regions == 4
    assert conn.centres.shape == (4, 3)
    # Centres converted m -> mm (magnitude ~ 30-50 mm)
    assert np.all(np.linalg.norm(conn.centres, axis=1) > 10.0)
    assert np.all(conn.areas > 0.0)
    assert np.allclose(np.linalg.norm(conn.orientations, axis=1), 1.0)
    assert list(conn.hemispheres) == [False, False, True, True]
    assert np.all(conn.cortical)
    assert np.isclose(conn.weights.max(), 1.0)
    assert np.isclose(conn.speed[0], 5.0)
    assert np.allclose(np.diag(conn.tract_lengths), 0.0)

    # Mixed surface + subcortical volume connectivity
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]
    conn_mix = connectivity_from_mne(synthetic_mixed_src, mixed_labels)
    assert conn_mix.number_of_regions == 5
    assert list(conn_mix.cortical) == [True, True, True, True, False]
    assert conn_mix.hemispheres[4] is np.False_

    # LatentConnectome subset alignment (M == N + 2 without labels__{i} warns and drops [0, M//2])
    lc_stopgap = _build_synthetic_latent(parcs=("070-DesikanKilliany",), sizes=(6,), with_labels=False)
    with pytest.warns(UserWarning, match="Dropping indices"):
        conn_lc = connectivity_from_mne(
            synthetic_surf_src,
            synthetic_labels,
            latent_connectome=lc_stopgap,
            parc="aparc",
        )
    assert conn_lc.number_of_regions == 4
    assert np.all(conn_lc.tract_lengths >= 0.0)

    # Exact label-by-name alignment when labels__{i} is present
    lc_labeled = _build_synthetic_latent(parcs=("custom",), sizes=(6,), with_labels=True)
    lc_labeled._atlas_params[0]["labels"] = np.array(
        ["unknown-lh", "frontal-lh", "occipital-lh", "unknown-rh", "frontal-rh", "occipital-rh"],
        dtype="U128",
    )
    conn_exact = connectivity_from_mne(
        synthetic_surf_src,
        synthetic_labels,
        latent_connectome=lc_labeled,
        parc="custom",
        normalize_weights=None,
    )
    W_full = lc_labeled.mean_weights("custom")
    idx = [1, 2, 4, 5]
    assert np.allclose(conn_exact.weights, W_full[np.ix_(idx, idx)])


def test_latent_connectome_logit_decode_lengths_and_zero_std_guard():
    lc = _build_synthetic_latent(norm="logit", nonneg=True, has_lengths=True, seed=77)
    L = lc.mean_lengths("dk")
    assert L.shape == (6, 6)
    assert np.allclose(L, L.T)
    assert np.allclose(np.diag(L), 0.0)
    # Lengths are in mm (~20-60 mm), NOT squashed into (0, 1) by a sigmoid!
    off_diag = L[~np.eye(6, dtype=bool)]
    assert float(off_diag.mean()) > 10.0

    # Zero-std guard in _normalize_edges (both zscore and logit must not emit NaN/Inf)
    for norm_mode in ("zscore", "logit"):
        lc_zero = _build_synthetic_latent(norm=norm_mode, has_lengths=False, seed=88)
        lc_zero._atlas_params[0]["std"] = np.zeros_like(lc_zero._atlas_params[0]["std"])
        W = np.full((6, 6), 0.3, dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        z_enc = lc_zero.encode(W, "dk")
        assert np.all(np.isfinite(z_enc))


def test_connectivity_from_mne_warnings_explicit_zero_lengths_and_medial_wall_consistency(
    synthetic_surf_src, synthetic_labels, synthetic_eeg_info
):
    from mne.io.constants import FIFF
    from tvb.mne.forward import forward_operator_from_mne
    from tvb.mne.simulation import TVBSourceSimulator
    from .conftest import make_synthetic_forward, make_synthetic_labels

    # 1. Explicit tract_lengths=0 is preserved (1.0 mm floor applies only to Euclidean fallback)
    zero_L = np.zeros((4, 4), dtype=np.float64)
    conn_zero = connectivity_from_mne(synthetic_surf_src, synthetic_labels, tract_lengths=zero_L)
    assert np.all(conn_zero.tract_lengths == 0.0)

    # 2. M == N without atlas_labels emits a UserWarning
    lc_eq = _build_synthetic_latent(parcs=("toy",), sizes=(4,), with_labels=False, has_lengths=False)
    with pytest.warns(UserWarning, match="assuming identical region ordering"):
        connectivity_from_mne(
            synthetic_surf_src, synthetic_labels, latent_connectome=lc_eq, parc="toy"
        )

    # 3. HEAD-frame src emits a UserWarning
    src_head = synthetic_surf_src.copy()
    for s in src_head:
        s["coord_frame"] = FIFF.FIFFV_COORD_HEAD
    with pytest.warns(UserWarning, match="HEAD coordinates"):
        connectivity_from_mne(src_head, synthetic_labels)

    # 4. Medial-wall filtering consistency across connectivity_from_mne,
    #    forward_operator_from_mne, and TVBSourceSimulator
    labels_with_unknown = make_synthetic_labels(synthetic_surf_src, include_medial_wall=True)
    assert len(labels_with_unknown) == 6  # 4 cortical + 2 unknown-{lh,rh}

    conn_mw = connectivity_from_mne(synthetic_surf_src, labels_with_unknown)
    fwd = make_synthetic_forward(synthetic_surf_src, synthetic_eeg_info, fixed=False)
    fwd_op = forward_operator_from_mne(fwd, labels=labels_with_unknown, info=synthetic_eeg_info)
    sim = TVBSourceSimulator(synthetic_surf_src, labels_with_unknown, dt_ms=0.5)

    assert conn_mw.number_of_regions == 4
    assert fwd_op.n_sources == 4
    assert sim.connectivity.number_of_regions == 4
    assert list(conn_mw.region_labels) == fwd_op.source_names == list(sim.connectivity.region_labels)

    # Opting out via drop_medial_wall=False keeps all 6 labels consistently
    conn_keep = connectivity_from_mne(
        synthetic_surf_src, labels_with_unknown, drop_medial_wall=False
    )
    fwd_keep = forward_operator_from_mne(
        fwd, labels=labels_with_unknown, info=synthetic_eeg_info, drop_medial_wall=False
    )
    sim_keep = TVBSourceSimulator(
        synthetic_surf_src, labels_with_unknown, dt_ms=0.5, drop_medial_wall=False
    )
    assert conn_keep.number_of_regions == 6
    assert fwd_keep.n_sources == 6
    assert sim_keep.connectivity.number_of_regions == 6


def test_latent_connectome_decoder_only_and_explicit_tvb_cap_dir(tmp_path, monkeypatch):
    lc = _build_synthetic_latent(norm="center", nonneg=True, has_lengths=False, seed=321)
    # Strip encoder weights to construct a decoder-only bundle
    for entry in lc._atlas_params:
        entry["w_enc"] = None
        entry["b_enc"] = None

    dec_path = tmp_path / "decoder_only.npz"
    lc.save_npz(dec_path)
    with np.load(dec_path, allow_pickle=False) as raw:
        assert "w_enc__0" not in raw.files
        assert "b_enc__0" not in raw.files
        assert "w_dec__0" in raw.files

    loaded = LatentConnectome.from_npz(dec_path)
    W = loaded.mean_weights("dk")
    assert W.shape == (6, 6)
    assert np.all(W >= 0.0)
    assert np.allclose(W, W.T)

    # Analytical VJP works without encoder weights
    g_xi = loaded.vjp_whitened_weights(np.zeros(loaded.nlat), np.ones((6, 6)), "dk")
    assert g_xi.shape == (loaded.nlat,)
    assert np.all(np.isfinite(g_xi))

    # encode() raises a clear ValueError on decoder-only instances
    with pytest.raises(ValueError, match="decoder-only"):
        loaded.encode(W, "dk")

    # Explicit TVB_CAP_DIR does not silently fall back to ~/.cache/tvb/cap
    empty_dir = tmp_path / "empty_cap"
    empty_dir.mkdir()
    monkeypatch.setenv("TVB_CAP_DIR", str(empty_dir))
    with pytest.raises(FileNotFoundError, match=str(empty_dir)):
        LatentConnectome.from_default_cache("20atlas")

    # Placing the archive inside TVB_CAP_DIR loads it cleanly
    lc.save_npz(empty_dir / "crosscoder_20atlas_stopgap.npz")
    loaded_env = LatentConnectome.from_default_cache("20atlas")
    assert loaded_env.n_regions("dk") == 6
