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

"""Tests for ``tvb.mne.simulation`` (:class:`TVBSourceSimulator`)."""

from __future__ import annotations

import numpy as np
import pytest

mne = pytest.importorskip("mne")

from tvb.datatypes import equations
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.mne.simulation import TVBSourceSimulator

from .conftest import make_synthetic_forward


def test_tvb_source_simulator_run_stc_raw_and_evoked(
    synthetic_surf_src, synthetic_labels, synthetic_eeg_info
):
    fwd = make_synthetic_forward(synthetic_surf_src, synthetic_eeg_info, fixed=False)

    # 1. Baseline C++ run + stock PulseTrain stimulus
    sim = TVBSourceSimulator(
        synthetic_surf_src,
        synthetic_labels,
        backend="cpp",
        dt_ms=0.5,
    )
    pulse = equations.PulseTrain(parameters={"onset": 20.0, "T": 200.0, "tau": 5.0, "amp": 2.0})
    sim.add_stimulus(synthetic_labels[0], pulse, weight=1.0)
    ts = sim.run(duration_s=0.1, sfreq=250.0)
    assert isinstance(ts, TimeSeriesRegion)
    assert ts.data.shape[2] == len(synthetic_labels)
    assert np.isclose(ts.sample_rate, 250.0)
    assert np.all(np.isfinite(ts.data))

    stc = sim.to_stc(tmin=-0.02)
    assert isinstance(stc, mne.SourceEstimate)
    assert np.isclose(stc.tmin, -0.02)
    assert np.isclose(stc.tstep, 1.0 / 250.0)

    # 2. Sensor-level RawArray with noise covariance and SNR control
    cov = mne.Covariance(
        data=np.eye(len(synthetic_eeg_info["ch_names"])) * 1e-12,
        names=list(synthetic_eeg_info["ch_names"]),
        bads=[],
        projs=[],
        nfree=100,
    )
    raw_clean = sim.simulate_raw(synthetic_eeg_info, fwd, dipole_scale=1e-9)
    raw_noisy = sim.simulate_raw(
        synthetic_eeg_info, fwd, cov=cov, snr=10.0, dipole_scale=1e-9, random_state=42
    )
    assert isinstance(raw_noisy, mne.io.RawArray)
    assert raw_noisy.ch_names == synthetic_eeg_info["ch_names"]
    sig = raw_clean.get_data()
    diff = raw_noisy.get_data() - sig
    emp_snr = 10.0 * np.log10(np.mean(sig ** 2) / np.mean(diff ** 2))
    assert np.isclose(emp_snr, 10.0, atol=0.1)

    # 3. Sensor-level EvokedArray (tmin=-0.048 is exact multiple of 1/250 s = 4 ms)
    evoked = sim.simulate_evoked(
        synthetic_eeg_info,
        fwd,
        cov=cov,
        nave=25,
        tmin=-0.048,
        comment="TVB-ERP",
        dipole_scale=1e-9,
        random_state=7,
    )
    assert isinstance(evoked, mne.EvokedArray)
    assert np.isclose(evoked.tmin, -0.048)
    assert evoked.nave == 25
    assert evoked.comment == "TVB-ERP"


def test_tvb_source_simulator_waveform_and_events_stimulus(
    synthetic_surf_src, synthetic_labels
):
    sim = TVBSourceSimulator(synthetic_surf_src, synthetic_labels, dt_ms=0.5)
    ts_base = sim.run(duration_s=0.08, sfreq=250.0)

    wf = np.sin(np.linspace(0.0, np.pi, 5)) * 3.0
    events = np.array([[5, 0, 1], [12, 0, 1]], dtype=int)
    sim.add_stimulus("frontal-lh", wf, weight=1.5, events=events)
    ts_stim = sim.run(duration_s=0.08, sfreq=250.0)

    # Stimulus must measurably alter region 0 activity relative to unstimulated run
    assert not np.allclose(ts_stim.data[:, 0, 0, 0], ts_base.data[:, 0, 0, 0])


def test_tvb_source_simulator_car_ssp_noise_period_quantization_and_bipolar_positions(
    synthetic_surf_src, synthetic_labels, synthetic_eeg_info, synthetic_seeg_info
):
    # 1. Non-multiple sfreq emits warning and stores actual discrete sample_period / _last_sfreq
    sim = TVBSourceSimulator(synthetic_surf_src, synthetic_labels, dt_ms=0.5)
    with pytest.warns(UserWarning, match="not an integer multiple"):
        ts = sim.run(duration_s=0.05, sfreq=300.0)
    # 1000 / 300 = 3.3333 ms -> int(3.3333 / 0.5) * 0.5 = 3.0 ms
    assert np.isclose(ts.sample_period, 3.0)
    assert np.isclose(sim._last_sfreq, 1000.0 / 3.0)
    if ts.time.size >= 2:
        np.testing.assert_allclose(np.diff(ts.time), 3.0, atol=1e-9)

    # 2. duration_s=0.0 raises ValueError (not silently converted to 1.0 s)
    fwd_eeg = make_synthetic_forward(synthetic_surf_src, synthetic_eeg_info, fixed=False)
    with pytest.raises(ValueError, match="positive"):
        sim.simulate_raw(synthetic_eeg_info, fwd_eeg, duration_s=0.0)

    # 3. Monopolar noise cov with EEG reference="average" produces zero-mean CAR noise
    cov_eeg = mne.Covariance(
        data=np.eye(len(synthetic_eeg_info["ch_names"])) * 1e-10,
        names=list(synthetic_eeg_info["ch_names"]),
        bads=[],
        projs=[],
        nfree=100,
    )
    raw_car = sim.simulate_raw(
        synthetic_eeg_info,
        fwd_eeg,
        cov=cov_eeg,
        reference="average",
        duration_s=0.04,
        sfreq=250.0,
        dipole_scale=1e-9,
        random_state=19,
    )
    # Both signal (via CAR gain) and noise (propagated through CAR montage_matrix) sum to 0
    np.testing.assert_allclose(raw_car.get_data().mean(axis=0), 0.0, atol=1e-14)

    # 4. Bipolar sEEG simulate_raw/evoked preserve midpoint sensor positions on returned MNE objects
    fwd_seeg = make_synthetic_forward(synthetic_surf_src, synthetic_seeg_info, fixed=False)
    raw_bip = sim.simulate_raw(
        synthetic_seeg_info,
        fwd_seeg,
        auto_bipolar_seeg=True,
        duration_s=0.04,
        sfreq=250.0,
    )
    assert raw_bip.ch_names == ["A1-A2", "A2-A3", "A'1-A'2", "A'2-A'3"]
    assert raw_bip.get_montage() is not None
    # Verify A1-A2 midpoint position equals 0.5 * (A1 + A2)
    p_a1 = synthetic_seeg_info["chs"][0]["loc"][:3]
    p_a2 = synthetic_seeg_info["chs"][1]["loc"][:3]
    np.testing.assert_allclose(raw_bip.info["chs"][0]["loc"][:3], 0.5 * (p_a1 + p_a2), atol=1e-10)

    ev_bip = sim.simulate_evoked(
        synthetic_seeg_info,
        fwd_seeg,
        auto_bipolar_seeg=True,
        tmin=-0.008,
    )
    assert ev_bip.get_montage() is not None
    np.testing.assert_allclose(ev_bip.info["chs"][0]["loc"][:3], 0.5 * (p_a1 + p_a2), atol=1e-10)


def test_tvb_source_simulator_initial_conditions_zero_and_tiling(
    synthetic_surf_src, synthetic_labels
):
    sim = TVBSourceSimulator(synthetic_surf_src, synthetic_labels, dt_ms=0.5, backend="cpp")
    ts_zero_1 = sim.run(duration_s=0.04, sfreq=250.0, initial_conditions="zero")
    ts_zero_2 = sim.run(duration_s=0.04, sfreq=250.0, initial_conditions="zero")
    np.testing.assert_allclose(ts_zero_1.data, ts_zero_2.data, atol=1e-12)

    # 2D (n_svar, n_reg) and 3D (n_svar, n_reg, 1) auto-tile across delay horizon
    n_reg = len(synthetic_labels)
    ic_2d = np.zeros((2, n_reg), dtype=np.float64)
    ic_3d = np.zeros((2, n_reg, 1), dtype=np.float64)
    ts_2d = sim.run(duration_s=0.04, sfreq=250.0, initial_conditions=ic_2d)
    ts_3d = sim.run(duration_s=0.04, sfreq=250.0, initial_conditions=ic_3d)
    np.testing.assert_allclose(ts_2d.data, ts_zero_1.data, atol=1e-12)
    np.testing.assert_allclose(ts_3d.data, ts_zero_1.data, atol=1e-12)

    with pytest.raises(ValueError, match="Unknown string initial_conditions"):
        sim.run(duration_s=0.04, sfreq=250.0, initial_conditions="invalid_mode")
