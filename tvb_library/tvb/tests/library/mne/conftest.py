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

"""Fast, deterministic synthetic MNE-Python fixtures for ``tvb.mne`` tests."""

from __future__ import annotations

import numpy as np
import pytest


def _import_mne_and_fiff():
    mne = pytest.importorskip("mne")
    from mne.io.constants import FIFF

    return mne, FIFF


def _make_sphere_mesh(center_m: np.ndarray, radius_m: float, n_lat: int = 4, n_lon: int = 6):
    """Build a small closed-ish triangulated sphere mesh (rr, nn, tris) in meters."""
    verts = []
    # Top pole
    verts.append([0.0, 0.0, 1.0])
    for i in range(1, n_lat):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            verts.append([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    # Bottom pole
    verts.append([0.0, 0.0, -1.0])
    unit = np.asarray(verts, dtype=np.float64)
    rr = center_m[None, :] + radius_m * unit
    nn = unit.copy()

    tris = []
    # Top cap
    for j in range(n_lon):
        tris.append([0, 1 + j, 1 + (j + 1) % n_lon])
    # Middle bands
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            tris.append([row0 + j, row1 + j, row1 + jn])
            tris.append([row0 + j, row1 + jn, row0 + jn])
    # Bottom cap
    bot = len(unit) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        tris.append([bot, last_row + (j + 1) % n_lon, last_row + j])

    return rr, nn, np.asarray(tris, dtype=np.int32)


def make_synthetic_surface_src(subject: str = "synthetic"):
    """Build a valid 2-hemisphere surface ``mne.SourceSpaces`` (20 active vertices/hemi)."""
    mne, FIFF = _import_mne_and_fiff()
    rr_l, nn_l, tris_l = _make_sphere_mesh(np.array([-0.035, 0.0, 0.02]), 0.03)
    rr_r, nn_r, tris_r = _make_sphere_mesh(np.array([0.035, 0.0, 0.02]), 0.03)
    n_l = len(rr_l)
    n_r = len(rr_r)

    def _hemi_dict(rr, nn, tris, surf_id):
        n = len(rr)
        vertno = np.arange(n, dtype=np.int64)
        return {
            "id": surf_id,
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
            "vertno": vertno,
            "inuse": np.ones(n, dtype=np.int32),
            "subject_his_id": subject,
            "dist": None,
            "dist_limit": None,
            "nearest": None,
            "nearest_dist": None,
            "pinfo": None,
            "patch_inds": None,
        }

    src = mne.SourceSpaces(
        [
            _hemi_dict(rr_l, nn_l, tris_l, FIFF.FIFFV_MNE_SURF_LEFT_HEMI),
            _hemi_dict(rr_r, nn_r, tris_r, FIFF.FIFFV_MNE_SURF_RIGHT_HEMI),
        ]
    )
    return src


def make_synthetic_vol_src(seg_name: str = "Left-Hippocampus", center_m=None, subject: str = "synthetic"):
    """Build a valid single-structure volumetric ``mne.SourceSpaces`` (8 voxels)."""
    mne, FIFF = _import_mne_and_fiff()
    center = np.array([-0.022, -0.015, -0.010]) if center_m is None else np.asarray(center_m, dtype=np.float64)
    offsets = np.array(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ],
        dtype=np.float64,
    ) * 0.004
    rr = center[None, :] + offsets
    nn = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(rr), 1))
    vertno = np.arange(len(rr), dtype=np.int64)
    vol_dict = {
        "id": FIFF.FIFFV_MNE_SURF_UNKNOWN,
        "type": "vol",
        "seg_name": seg_name,
        "coord_frame": FIFF.FIFFV_COORD_MRI,
        "np": len(rr),
        "ntri": 0,
        "rr": rr,
        "nn": nn,
        "tris": None,
        "use_tris": None,
        "nuse": len(rr),
        "nuse_tri": 0,
        "vertno": vertno,
        "inuse": np.ones(len(rr), dtype=np.int32),
        "subject_his_id": subject,
        "shape": (2, 2, 2),
        "src_mri_t": {"trans": np.eye(4)},
        "mri_ras_t": {"trans": np.eye(4)},
        "mri_width": 2,
        "mri_height": 2,
        "mri_depth": 2,
        "dist": None,
        "dist_limit": None,
        "nearest": None,
        "nearest_dist": None,
        "pinfo": None,
        "patch_inds": None,
    }
    return mne.SourceSpaces([vol_dict])


def make_synthetic_labels(src, *, include_medial_wall: bool = False):
    """Partition a 2-hemi surface ``src`` into 4 cortical ``mne.Label``s (2 LH, 2 RH)."""
    mne, _ = _import_mne_and_fiff()
    labels = []
    for hemi_idx, hemi in enumerate(("lh", "rh")):
        s = src[hemi_idx]
        n = len(s["vertno"])
        half = n // 2
        v1 = s["vertno"][:half]
        v2 = s["vertno"][half:]
        labels.append(mne.Label(v1, pos=s["rr"][v1], hemi=hemi, name=f"frontal-{hemi}", subject="synthetic"))
        labels.append(mne.Label(v2, pos=s["rr"][v2], hemi=hemi, name=f"occipital-{hemi}", subject="synthetic"))
        if include_medial_wall:
            labels.append(mne.Label(np.array([], dtype=np.int64), hemi=hemi, name=f"unknown-{hemi}", subject="synthetic"))
    return labels


def make_synthetic_forward(src, info, *, fixed: bool = False, seed: int = 42, trans=None):
    """Build a synthetic ``mne.Forward`` dict with physically plausible 1/r^2 dipole leadfields."""
    mne, FIFF = _import_mne_and_fiff()
    rng = np.random.default_rng(seed)
    n_ch = len(info["ch_names"])
    ch_types = info.get_channel_types()
    mri_head_t = trans if trans is not None else mne.Transform("mri", "head", np.eye(4))

    src_rr_list = []
    src_nn_list = []
    for s in src:
        v = s["vertno"]
        rr_head = mne.transforms.apply_trans(mri_head_t, s["rr"][v])
        nn_head = mne.transforms.apply_trans(mri_head_t, s["nn"][v], move=False)
        src_rr_list.append(rr_head)
        src_nn_list.append(nn_head)

    source_rr = np.vstack(src_rr_list)
    source_nn_surf = np.vstack(src_nn_list)
    n_verts = source_rr.shape[0]

    # Build 3-component lead field (n_ch, 3 * n_verts)
    G_free = np.zeros((n_ch, n_verts, 3), dtype=np.float64)
    for ci in range(n_ch):
        loc = np.asarray(info["chs"][ci]["loc"][:3], dtype=np.float64)
        if not np.all(np.isfinite(loc)) or np.allclose(loc, 0.0):
            loc = rng.normal(0.0, 0.08, size=3)
        diff = loc[None, :] - source_rr
        dist = np.linalg.norm(diff, axis=1, keepdims=True) + 0.015
        scale = 1e-7 if ch_types[ci] in ("mag", "grad") else 1.0
        G_free[ci] = scale * (diff / (dist ** 3))

    if fixed:
        data = np.einsum("cvk,vk->cv", G_free, source_nn_surf)
        source_ori = FIFF.FIFFV_MNE_FIXED_ORI
        source_nn = source_nn_surf
    else:
        data = G_free.reshape(n_ch, 3 * n_verts)
        source_ori = FIFF.FIFFV_MNE_FREE_ORI
        source_nn = np.tile(np.eye(3), (n_verts, 1))

    sol = {
        "data": data,
        "nrow": data.shape[0],
        "ncol": data.shape[1],
        "row_names": list(info["ch_names"]),
        "col_names": [],
    }
    fwd = mne.Forward(
        {
            "source_ori": source_ori,
            "coord_frame": FIFF.FIFFV_COORD_HEAD,
            "nsource": n_verts,
            "nchan": n_ch,
            "sol": sol,
            "mri_head_t": mri_head_t,
            "info": info.copy(),
            "src": src.copy(),
            "source_rr": source_rr,
            "source_nn": source_nn,
            "surf_ori": bool(fixed),
            "sol_grad": None,
            "_orig_sol": data.copy(),
            "_orig_sol_grad": None,
            "_orig_source_ori": source_ori,
        }
    )
    return fwd


@pytest.fixture
def synthetic_surf_src():
    return make_synthetic_surface_src()


@pytest.fixture
def synthetic_vol_src():
    return make_synthetic_vol_src()


@pytest.fixture
def synthetic_mixed_src():
    mne, _ = _import_mne_and_fiff()
    surf = make_synthetic_surface_src()
    vol = make_synthetic_vol_src("Left-Hippocampus")
    return mne.SourceSpaces(list(surf) + list(vol))


@pytest.fixture
def synthetic_labels(synthetic_surf_src):
    return make_synthetic_labels(synthetic_surf_src, include_medial_wall=False)


@pytest.fixture
def synthetic_eeg_info():
    mne, _ = _import_mne_and_fiff()
    ch_names = [f"EEG{i:03d}" for i in range(1, 9)]
    info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types="eeg")
    angles = np.linspace(0, 2 * np.pi, len(ch_names), endpoint=False)
    ch_pos = {
        name: np.array([0.08 * np.cos(a), 0.08 * np.sin(a), 0.06])
        for name, a in zip(ch_names, angles)
    }
    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    info.set_montage(montage)
    return info


@pytest.fixture
def synthetic_mixed_meeg_info():
    """Info containing 4 mag + 4 grad + 4 eeg channels + 1 bad channel + 1 SSP projector."""
    mne, FIFF = _import_mne_and_fiff()
    ch_names = (
        [f"MAG{i:02d}" for i in range(1, 5)]
        + [f"GRAD{i:02d}" for i in range(1, 5)]
        + [f"EEG{i:02d}" for i in range(1, 5)]
    )
    ch_types = ["mag"] * 4 + ["grad"] * 4 + ["eeg"] * 4
    info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types=ch_types)
    angles = np.linspace(0, 2 * np.pi, len(ch_names), endpoint=False)
    for i, a in enumerate(angles):
        pos = np.array([0.095 * np.cos(a), 0.095 * np.sin(a), 0.05])
        ez = pos / np.linalg.norm(pos)
        ref = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ex = np.cross(ref, ez)
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        info["chs"][i]["loc"][:3] = pos
        info["chs"][i]["loc"][3:6] = ex
        info["chs"][i]["loc"][6:9] = ey
        info["chs"][i]["loc"][9:12] = ez
        info["chs"][i]["coord_frame"] = FIFF.FIFFV_COORD_HEAD

    info["bads"] = ["EEG04"]
    # Add a 1-component SSP projector on MAG channels + standard EEG average reference projector
    mag_names = [f"MAG{i:02d}" for i in range(1, 5)]
    vec = np.ones((1, 4), dtype=np.float64) / 2.0
    proj_mag = mne.Projection(
        data=dict(col_names=mag_names, row_names=None, data=vec, nrow=1, ncol=4),
        desc="MAG-avg-SSP",
        kind=FIFF.FIFFV_PROJ_ITEM_FIELD,
        active=False,
    )
    good_eeg_names = [f"EEG{i:02d}" for i in range(1, 4)]
    eeg_vec = np.ones((1, 3), dtype=np.float64) / np.sqrt(3.0)
    proj_eeg = mne.Projection(
        data=dict(col_names=good_eeg_names, row_names=None, data=eeg_vec, nrow=1, ncol=3),
        desc="Average EEG reference",
        kind=FIFF.FIFFV_PROJ_ITEM_EEG_AVREF,
        active=False,
    )
    with info._unlock():
        info["projs"] = [proj_mag, proj_eeg]
    return info


@pytest.fixture
def synthetic_seeg_info():
    """sEEG info with two shafts (A1..A4, A'1..A'3) and one bad contact (A4)."""
    mne, _ = _import_mne_and_fiff()
    ch_names = ["A1", "A2", "A3", "A4", "A'1", "A'2", "A'3"]
    info = mne.create_info(ch_names=ch_names, sfreq=500.0, ch_types="seeg")
    positions = {
        "A1": np.array([0.025, 0.005, 0.015]),
        "A2": np.array([0.030, 0.005, 0.015]),
        "A3": np.array([0.035, 0.005, 0.015]),
        "A4": np.array([0.040, 0.005, 0.015]),
        "A'1": np.array([-0.025, -0.010, 0.010]),
        "A'2": np.array([-0.030, -0.010, 0.010]),
        "A'3": np.array([-0.035, -0.010, 0.010]),
    }
    montage = mne.channels.make_dig_montage(ch_pos=positions, coord_frame="head")
    info.set_montage(montage)
    info["bads"] = ["A4"]
    return info
