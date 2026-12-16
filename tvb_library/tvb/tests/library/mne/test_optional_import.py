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

"""Verify that ``mne`` remains strictly optional across ``tvb`` and ``tvb.mne``."""

from __future__ import annotations

import subprocess
import sys


def test_importing_tvb_and_tvb_mne_does_not_import_mne():
    code = (
        "import sys, tvb, tvb.mne, tvb.mne.connectome; "
        "assert 'mne' not in sys.modules, 'mne was eagerly imported!'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_pure_numpy_paths_work_without_mne_and_mne_paths_raise_clear_error():
    code = """
import sys, numpy as np
sys.modules['mne'] = None  # Block mne import

import tvb.mne
from tvb.mne.connectome import LatentConnectome, connectivity_from_mne
from tvb.mne.forward import (
    group_seeg_bipolar_pairs,
    vep_inv_square_operator,
    project_seeg_to_parcels,
    forward_operator_from_mne,
)
from tvb.mne.io import raw_to_tvb

# Pure-NumPy LatentConnectome works without mne
n = 4
ne = n * (n - 1) // 2
lc = LatentConnectome(
    format_version='1.0',
    parcs=['toy'],
    nlat=2,
    mode='deterministic',
    norm='center',
    nonneg=True,
    has_lengths=False,
    prior_mean=np.zeros(2),
    prior_cov=np.eye(2),
    atlas_params=[{
        'w_enc': np.ones((ne, 2)),
        'b_enc': np.zeros(2),
        'w_dec': np.ones((2, ne)),
        'b_dec': np.zeros(ne),
        'mean': np.full(ne, 0.2),
        'std': np.ones(ne),
    }],
)
W = lc.mean_weights('toy')
assert W.shape == (4, 4)

# Pure-NumPy sEEG utilities work without mne
pairs, M = group_seeg_bipolar_pairs(['A1', 'A2', 'A3'])
assert len(pairs) == 2 and M.shape == (2, 3)

op = vep_inv_square_operator(
    np.eye(3) * 20.0,
    np.array([[10.0, 0.0, 0.0], [15.0, 0.0, 0.0]]),
    ['A1', 'A2'],
    ['r0', 'r1', 'r2'],
)
assert op.gain.shape == (1, 3)
res = project_seeg_to_parcels(np.ones((10, 1)), op)
assert res['parcel_ts'].shape == (3, 10)

# MNE-requiring functions raise clear ImportError mentioning tvb-library[mne]
for fn in (
    lambda: raw_to_tvb(None),
    lambda: connectivity_from_mne(None, []),
    lambda: forward_operator_from_mne(None),
):
    try:
        fn()
    except ImportError as exc:
        assert 'pip install tvb-library[mne]' in str(exc), str(exc)
    else:
        raise AssertionError('Expected ImportError when mne is unavailable')
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
