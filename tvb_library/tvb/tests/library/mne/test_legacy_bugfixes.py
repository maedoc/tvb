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

"""Regression tests for the 4 targeted legacy TVB bugfixes."""

from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pytest

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.sensors import SensorsEEG
from tvb.datatypes.time_series import TimeSeries
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.simulator import Simulator


def test_timeseries_check_space_indices_uses_axis_2():
    # Shape: (n_time=10, n_sv=1, n_space=5, n_mode=1)
    data = np.arange(50, dtype=np.float64).reshape((10, 1, 5, 1))
    ts = TimeSeries(
        data=data,
        labels_dimensions={"Space": ["s0", "s1", "s2", "s3", "s4"]},
    )
    # Previously failed for index >= n_sv (1) because it checked shape[1] instead of shape[2]!
    sub = ts.get_subspace_by_index([0, 3, 4])
    assert sub.data.shape == (10, 1, 3, 1)
    assert np.allclose(sub.data[:, 0, 1, 0], data[:, 0, 3, 0])

    # Boundary checks: index == shape[2] and index < 0 must raise IndexError
    with pytest.raises(IndexError):
        ts.get_subspace_by_index([5])
    with pytest.raises(IndexError):
        ts.get_subspace_by_index([-1])


def test_projection_rmap_setter_sets_when_none():
    mon = monitors.Projection()
    assert mon._rmap is None
    rmap = np.array([0, 0, 1, 1], dtype=np.int64)
    mon.rmap = rmap
    assert mon._rmap is not None
    assert np.array_equal(mon.rmap, rmap)


def test_projection_explicit_gain_preserves_subcortical_columns():
    conn = Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.cortical = np.array([True, True, False, False], dtype=bool)
    conn.configure()

    sen = SensorsEEG(
        labels=np.array(["E0", "E1", "E2"], dtype="U128"),
        locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    )
    sen.configure()

    explicit_gain = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ],
        dtype=np.float64,
    )
    mon = monitors.EEG(period=2.0, sensors=sen, reference=None, obsnoise=None)
    mon.gain = explicit_gain.copy()
    assert mon._gain_is_explicit is True

    sim = Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.01])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(mon,),
        simulation_length=10.0,
    ).configure()
    assert np.allclose(mon.gain, explicit_gain)
    assert mon._gain_is_explicit is True


def test_projection_configure_without_sensors_does_not_raise():
    mon = monitors.Projection()
    mon.configure()


def test_eeg_car_usable_zeroes_gain_preserves_cpp_parity_and_forward_op_excludes_bads():
    conn = Connectivity()
    conn.generate_surrogate_connectivity(4)
    conn.cortical = np.array([True, True, True, True], dtype=bool)
    conn.configure()

    sen = SensorsEEG(
        labels=np.array(["E0", "E1", "E2", "E3"], dtype="U128"),
        locations=np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
        ),
        usable=np.array([True, False, True, True], dtype=bool),
    )
    sen.configure()

    gain = np.arange(1.0, 17.0, dtype=np.float64).reshape((4, 4))
    mon_py = monitors.EEG(period=2.0, sensors=sen, reference="average", obsnoise=None)
    mon_py.gain = gain.copy()
    mon_cpp = monitors.EEG(period=2.0, sensors=sen, reference="average", obsnoise=None)
    mon_cpp.gain = gain.copy()

    conn.set_idelays(0.5)
    ic = np.zeros((int(conn.horizon), 2, 4, 1), dtype=np.float64)
    ic[:, 0, :, 0] = np.array([0.1, 0.2, 0.3, 0.4])

    sim_py = Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.01])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(mon_py,),
        initial_conditions=ic.copy(),
        simulation_length=8.0,
        backend="python",
    ).configure()
    sim_cpp = Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.01])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(mon_cpp,),
        initial_conditions=ic.copy(),
        simulation_length=8.0,
        backend="cpp",
    ).configure()

    # Unusable sensor row is zeroed while _ref_vec stays 1 / N for ClassicCompat C++ parity
    assert np.allclose(mon_py.gain[1], 0.0)
    assert np.allclose(mon_py._ref_vec, np.full(4, 0.25))
    (_t_py, y_py), = sim_py.run()
    (_t_cpp, y_cpp), = sim_cpp.run()
    assert np.allclose(y_py, y_cpp, rtol=1e-3, atol=1e-4)

    # When MNE is available, verify forward_operator_from_mne(..., reference="average")
    # cleanly drops bad channels before applying CAR so good-channel column sums vanish.
    try:
        import mne
    except ImportError:
        return
    from tvb.mne.forward import forward_operator_from_mne
    from .conftest import make_synthetic_forward, make_synthetic_labels, make_synthetic_surface_src

    src = make_synthetic_surface_src()
    labels = make_synthetic_labels(src)
    info = mne.create_info(ch_names=["E0", "E1", "E2", "E3"], sfreq=250.0, ch_types="eeg")
    ch_pos = {
        "E0": np.array([0.08, 0.0, 0.05]),
        "E1": np.array([0.0, 0.08, 0.05]),
        "E2": np.array([-0.08, 0.0, 0.05]),
        "E3": np.array([0.0, -0.08, 0.05]),
    }
    info.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head"))
    info["bads"] = ["E1"]
    fwd = make_synthetic_forward(src, info, fixed=False)
    op = forward_operator_from_mne(fwd, labels=labels, info=info, reference="average")
    assert op.ch_names == ["E0", "E2", "E3"]
    assert op.gain.shape == (3, 4)
    assert np.allclose(op.gain.sum(axis=0), 0.0, atol=1e-12)


def test_tvb_contrib_sensors_and_projections_import_sensortypesenum():
    repo_root = Path(__file__).resolve().parents[5]
    for rel in (
        "tvb_contrib/tvb/contrib/scripts/datatypes/sensors.py",
        "tvb_contrib/tvb/contrib/scripts/datatypes/projections.py",
    ):
        fpath = repo_root / rel
        if not fpath.is_file():
            pytest.skip(f"{rel} not present in this checkout")
        tree = ast.parse(fpath.read_text(encoding="utf-8"))
        imported = [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "tvb.datatypes.sensors"
            for alias in node.names
        ]
        assert "SensorTypesEnum" in imported
        assert "SensorTypes" not in imported
