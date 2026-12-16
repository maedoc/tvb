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

"""Tests for ``tvb.mne.io`` bidirectional MNE <-> TVB converters."""

from __future__ import annotations

import numpy as np
import pytest

mne = pytest.importorskip("mne")
from mne.io.constants import FIFF

from tvb.datatypes.sensors import SensorsEEG, SensorsMEG
from tvb.datatypes.time_series import (
    TimeSeriesEEG,
    TimeSeriesMEG,
    TimeSeriesRegion,
    TimeSeriesSEEG,
    TimeSeriesSurface,
)
from tvb.mne.io import (
    epochs_to_tvb,
    evoked_to_tvb,
    raw_to_tvb,
    sensors_from_mne_info,
    stc_to_tvb,
    tvb_to_evoked,
    tvb_to_raw,
    tvb_to_stc,
)


def test_raw_to_tvb_and_roundtrip_eeg_with_trans_and_bads(synthetic_eeg_info):
    info = synthetic_eeg_info.copy()
    info["bads"] = ["EEG003"]
    rng = np.random.default_rng(0)
    data = rng.normal(0.0, 1e-5, size=(len(info["ch_names"]), 100))
    raw = mne.io.RawArray(data, info, verbose=False)

    # Rigid head -> mri translation (+10 mm in z)
    T_head_to_mri = np.eye(4)
    T_head_to_mri[:3, 3] = np.array([0.0, 0.0, 0.01])
    head_mri_t = mne.Transform("head", "mri", T_head_to_mri)
    mri_head_t = mne.transforms.invert_transform(head_mri_t)

    ts = raw_to_tvb(raw, tmin=0.04, tmax=0.20, scale=1e6, trans=mri_head_t)
    assert isinstance(ts, TimeSeriesEEG)
    assert np.isclose(ts.sample_period, 4.0)  # 250 Hz -> 4 ms
    assert np.isclose(ts.start_time, 40.0)
    assert ts.data.shape[1] == 1 and ts.data.shape[2] == 8 and ts.data.shape[3] == 1
    assert ts.sensors.usable[2] is np.False_
    assert ts.sensors.usable.sum() == 7

    # Check coordinate conversion m -> mm + trans (+10 mm shift in z: 60 mm -> 70 mm)
    assert np.allclose(ts.sensors.locations[:, 2], 70.0, atol=1e-6)

    # Also test passing head_mri_t directly gives identical result
    ts_direct = raw_to_tvb(raw, tmin=0.04, tmax=0.20, scale=1e6, trans=head_mri_t)
    assert np.allclose(ts_direct.sensors.locations, ts.sensors.locations, atol=1e-10)

    # Roundtrip TVB -> RawArray without supplying info (auto-built Info + DigMontage)
    raw_back = tvb_to_raw(ts, scale=1e-6)
    assert isinstance(raw_back, mne.io.RawArray)
    assert np.isclose(raw_back.info["sfreq"], 250.0)
    assert raw_back.info["bads"] == ["EEG003"]
    assert raw_back.get_montage() is not None
    expected_slice = raw.get_data(start=10, stop=51)
    assert np.allclose(raw_back.get_data(), expected_slice, atol=1e-12)


def test_raw_to_tvb_meg_orientations_and_seeg(synthetic_mixed_meeg_info, synthetic_seeg_info):
    rng = np.random.default_rng(1)
    raw_meeg = mne.io.RawArray(
        rng.normal(size=(len(synthetic_mixed_meeg_info["ch_names"]), 50)),
        synthetic_mixed_meeg_info.copy(),
        verbose=False,
    )
    ts_meg = raw_to_tvb(raw_meeg, picks="meg")
    assert isinstance(ts_meg, TimeSeriesMEG)
    assert ts_meg.data.shape == (50, 1, 8, 1)
    assert ts_meg.sensors.orientations.shape == (8, 3)
    assert np.allclose(np.linalg.norm(ts_meg.sensors.orientations, axis=1), 1.0)

    raw_seeg = mne.io.RawArray(
        rng.normal(size=(len(synthetic_seeg_info["ch_names"]), 60)),
        synthetic_seeg_info.copy(),
        verbose=False,
    )
    ts_seeg = raw_to_tvb(raw_seeg)
    assert isinstance(ts_seeg, TimeSeriesSEEG)
    assert ts_seeg.data.shape == (60, 1, 7, 1)
    assert ts_seeg.sensors.usable[3] is np.False_  # A4 is bad

    # Tuple input to tvb_to_raw
    raw_from_tuple = tvb_to_raw((ts_seeg.time, ts_seeg.data), sensors=ts_seeg.sensors)
    assert np.allclose(raw_from_tuple.get_data(), raw_seeg.get_data())
    assert np.isclose(raw_from_tuple.info["sfreq"], 500.0)


def test_evoked_and_epochs_conversions(synthetic_eeg_info):
    rng = np.random.default_rng(2)
    n_ch = len(synthetic_eeg_info["ch_names"])
    n_t = 75
    evoked = mne.EvokedArray(
        rng.normal(size=(n_ch, n_t)),
        synthetic_eeg_info.copy(),
        tmin=-0.1,
        comment="auditory",
        nave=12,
        verbose=False,
    )
    ts_ev = evoked_to_tvb(evoked)
    assert isinstance(ts_ev, TimeSeriesEEG)
    assert np.isclose(ts_ev.start_time, -100.0)
    assert np.isclose(ts_ev.time[0], -100.0)

    ev_back = tvb_to_evoked(ts_ev, comment="roundtrip", nave=12)
    assert isinstance(ev_back, mne.EvokedArray)
    assert np.isclose(ev_back.tmin, -0.1)
    assert ev_back.nave == 12
    assert np.allclose(ev_back.data, evoked.data)

    # Epochs: average=False -> trials on Mode axis; average=True -> Evoked TimeSeries
    n_ep = 5
    ep_data = rng.normal(size=(n_ep, n_ch, n_t))
    events = np.column_stack([np.arange(n_ep) * 100, np.zeros(n_ep, dtype=int), np.ones(n_ep, dtype=int)])
    epochs = mne.EpochsArray(ep_data, synthetic_eeg_info.copy(), events=events, tmin=-0.05, verbose=False)

    ts_ep, events_out = epochs_to_tvb(epochs, average=False)
    assert ts_ep.data.shape == (n_t, 1, n_ch, n_ep)
    assert np.array_equal(events_out, events)
    assert np.isclose(ts_ep.start_time, epochs.tmin * 1e3)
    for k in range(n_ep):
        assert np.allclose(ts_ep.data[:, 0, :, k].T, ep_data[k])

    ts_avg = epochs_to_tvb(epochs, average=True)
    assert ts_avg.data.shape == (n_t, 1, n_ch, 1)
    assert np.allclose(ts_avg.data[:, 0, :, 0].T, ep_data.mean(axis=0))


def test_stc_roundtrip_surface_volume_and_mixed(
    synthetic_surf_src, synthetic_vol_src, synthetic_mixed_src, synthetic_labels
):
    rng = np.random.default_rng(3)
    n_t = 40
    times_ms = np.arange(n_t, dtype=np.float64) * 4.0  # 250 Hz

    # 1. Surface regional -> SourceEstimate -> TimeSeriesRegion
    reg_data = rng.normal(size=(n_t, 1, len(synthetic_labels), 1))
    stc_surf = tvb_to_stc((times_ms, reg_data), synthetic_surf_src, labels=synthetic_labels, subject="synthetic")
    assert isinstance(stc_surf, mne.SourceEstimate)
    assert not isinstance(stc_surf, (mne.VolSourceEstimate, mne.MixedSourceEstimate))
    assert np.isclose(stc_surf.tstep, 0.004)

    ts_reg_back = stc_to_tvb(stc_surf, labels=synthetic_labels, src=synthetic_surf_src, mode="mean")
    assert isinstance(ts_reg_back, TimeSeriesRegion)
    assert ts_reg_back.data.shape == (n_t, 1, len(synthetic_labels), 1)
    assert np.allclose(ts_reg_back.data, reg_data, atol=1e-10)

    # 2. Surface vertex-level -> SourceEstimate -> TimeSeriesSurface
    n_v_surf = sum(len(s["vertno"]) for s in synthetic_surf_src)
    vert_data = rng.normal(size=(n_t, 1, n_v_surf, 1))
    stc_v = tvb_to_stc((times_ms, vert_data), synthetic_surf_src, labels=None)
    assert isinstance(stc_v, mne.SourceEstimate)
    ts_surf_back = stc_to_tvb(stc_v)
    assert isinstance(ts_surf_back, TimeSeriesSurface)
    assert np.allclose(ts_surf_back.data, vert_data)

    # 3. Volume -> VolSourceEstimate -> TimeSeriesRegion
    vol_reg_data = rng.normal(size=(n_t, 1, 1, 1))
    stc_vol = tvb_to_stc((times_ms, vol_reg_data), synthetic_vol_src, labels=["Left-Hippocampus"])
    assert isinstance(stc_vol, mne.VolSourceEstimate)
    ts_vol_back = stc_to_tvb(stc_vol, labels=["Left-Hippocampus"], src=synthetic_vol_src)
    assert isinstance(ts_vol_back, TimeSeriesRegion)
    assert np.allclose(ts_vol_back.data, vol_reg_data, atol=1e-10)

    # 4. Mixed surface + volume -> MixedSourceEstimate -> TimeSeriesRegion
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]
    mix_data = rng.normal(size=(n_t, 1, len(mixed_labels), 1))
    stc_mix = tvb_to_stc((times_ms, mix_data), synthetic_mixed_src, labels=mixed_labels)
    assert isinstance(stc_mix, mne.MixedSourceEstimate)
    ts_mix_back = stc_to_tvb(stc_mix, labels=mixed_labels, src=synthetic_mixed_src, mode="mean")
    assert isinstance(ts_mix_back, TimeSeriesRegion)
    assert ts_mix_back.data.shape == (n_t, 1, len(mixed_labels), 1)
    assert np.allclose(ts_mix_back.data, mix_data, atol=1e-10)


def test_sensors_from_mne_info_meg_device_to_head_to_mri_and_string_picks(
    synthetic_mixed_meeg_info,
):
    info = synthetic_mixed_meeg_info.copy()
    # Place MEG channels in FIFFV_COORD_DEVICE with a non-trivial dev_head_t (90 deg rot + shift)
    R_dh = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    T_dh = np.eye(4)
    T_dh[:3, :3] = R_dh
    T_dh[:3, 3] = np.array([0.01, -0.02, 0.03])
    dev_head_t = mne.Transform("meg", "head", T_dh)
    with info._unlock():
        info["dev_head_t"] = dev_head_t

    pos_dev = np.array([0.05, 0.02, 0.04])
    ori_dev = np.array([1.0, 0.0, 0.0])
    for i in range(4):  # MAG01..MAG04
        info["chs"][i]["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
        info["chs"][i]["loc"][:3] = pos_dev
        info["chs"][i]["loc"][9:12] = ori_dev

    # Head -> MRI transform (another 90 deg rotation around x + shift)
    R_hm = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    T_hm = np.eye(4)
    T_hm[:3, :3] = R_hm
    T_hm[:3, 3] = np.array([0.005, 0.01, -0.015])
    head_mri_t = mne.Transform("head", "mri", T_hm)

    # String pick ("mag") and list pick (["EEG01", "EEG02"]) both work
    sen_meg = sensors_from_mne_info(info, picks="mag", trans=head_mri_t)
    assert isinstance(sen_meg, SensorsMEG)
    expected_pos_m = mne.transforms.apply_trans(
        head_mri_t, mne.transforms.apply_trans(dev_head_t, pos_dev, move=True), move=True
    )
    expected_ori = mne.transforms.apply_trans(
        head_mri_t, mne.transforms.apply_trans(dev_head_t, ori_dev, move=False), move=False
    )
    expected_ori /= np.linalg.norm(expected_ori)
    np.testing.assert_allclose(sen_meg.locations[0], expected_pos_m * 1e3, atol=1e-10)
    np.testing.assert_allclose(sen_meg.orientations[0], expected_ori, atol=1e-10)

    sen_eeg_sub = sensors_from_mne_info(info, picks=["EEG01", "EEG02"])
    assert isinstance(sen_eeg_sub, SensorsEEG)
    assert list(sen_eeg_sub.labels) == ["EEG01", "EEG02"]


def test_tvb_to_raw_evoked_prefers_inferred_sfreq_coord_frame_and_raw_bounds(synthetic_eeg_info):
    info_100 = synthetic_eeg_info.copy()
    with info_100._unlock():
        info_100["sfreq"] = 100.0
    n_ch = len(info_100["ch_names"])
    # TVB tuple sampled at 500 Hz (dt = 2 ms) passed with info having sfreq=100 Hz
    times_ms = np.arange(20, dtype=np.float64) * 2.0
    data_4d = np.zeros((20, 1, n_ch, 1), dtype=np.float64)

    raw_out = tvb_to_raw((times_ms, data_4d), info=info_100)
    assert np.isclose(raw_out.info["sfreq"], 500.0)

    ev_out = tvb_to_evoked((times_ms, data_4d), info=info_100)
    assert np.isclose(ev_out.info["sfreq"], 500.0)

    # coord_frame="mri" is respected on auto-built DigMontage
    sen = sensors_from_mne_info(synthetic_eeg_info)
    raw_mri = tvb_to_raw((times_ms, data_4d), sensors=sen, coord_frame="mri")
    montage = raw_mri.get_montage()
    assert montage is not None
    assert montage.get_positions()["coord_frame"] == "mri"

    # raw_to_tvb raises ValueError when tmin > tmax
    raw_bad = mne.io.RawArray(np.zeros((n_ch, 50)), synthetic_eeg_info.copy(), verbose=False)
    with pytest.raises(ValueError, match="Invalid time window"):
        raw_to_tvb(raw_bad, tmin=0.12, tmax=0.04)


def test_stc_to_tvb_uses_stc_vertices_offsets_and_validates_len(
    synthetic_mixed_src, synthetic_labels
):
    # Subsetted vertices in stc (fewer vertices per space than src[i]["vertno"])
    v_lh = synthetic_mixed_src[0]["vertno"][:12]
    v_rh = synthetic_mixed_src[1]["vertno"][:10]
    v_vol = synthetic_mixed_src[2]["vertno"][:5]
    n_t = 10
    data = np.zeros((len(v_lh) + len(v_rh) + len(v_vol), n_t), dtype=np.float64)
    # Put distinct constant signal 7.5 strictly in the volume slice [len(v_lh)+len(v_rh):]
    data[len(v_lh) + len(v_rh) :] = 7.5
    stc_sub = mne.MixedSourceEstimate(
        data, vertices=[v_lh, v_rh, v_vol], tmin=0.0, tstep=0.004, subject="synthetic"
    )
    mixed_labels = list(synthetic_labels) + ["Left-Hippocampus"]
    ts = stc_to_tvb(stc_sub, labels=mixed_labels, src=synthetic_mixed_src, mode="mean")
    np.testing.assert_allclose(ts.data[:, 0, -1, 0], 7.5, atol=1e-12)

    # Mismatched len(stc.vertices) != len(src) raises ValueError
    with pytest.raises(ValueError, match="source spaces"):
        stc_to_tvb(
            stc_sub,
            labels=mixed_labels,
            src=mne.SourceSpaces(list(synthetic_mixed_src[:2])),
            mode="mean",
        )


def test_tvb_to_stc_single_frame_and_sfreq_tstep_options(synthetic_surf_src, synthetic_labels):
    n_reg = len(synthetic_labels)
    static_map = np.arange(1, n_reg + 1, dtype=np.float64)[None, None, :, None]  # (1, 1, n_reg, 1)

    # Static 1-frame export with times=None defaults tstep to 1.0 s cleanly
    stc_static = tvb_to_stc(
        (None, static_map),
        synthetic_surf_src,
        labels=synthetic_labels,
        subject="synthetic",
    )
    assert isinstance(stc_static, mne.SourceEstimate)
    assert stc_static.data.shape[1] == 1
    assert np.isclose(stc_static.tstep, 1.0)
    assert np.isclose(stc_static.tmin, 0.0)

    # Explicit sfreq and tstep overrides
    stc_sf = tvb_to_stc(
        (None, static_map),
        synthetic_surf_src,
        labels=synthetic_labels,
        sfreq=250.0,
    )
    assert np.isclose(stc_sf.tstep, 0.004)

    stc_ts = tvb_to_stc(
        (None, static_map),
        synthetic_surf_src,
        labels=synthetic_labels,
        tstep=0.25,
    )
    assert np.isclose(stc_ts.tstep, 0.25)

    with pytest.raises(ValueError, match="at most one"):
        tvb_to_stc(
            (None, static_map),
            synthetic_surf_src,
            labels=synthetic_labels,
            sfreq=250.0,
            tstep=0.004,
        )
