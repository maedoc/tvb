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
"""
Created on Mar 20, 2013

.. moduleauthor:: Bogdan Neacsa <bogdan.neacsa@codemart.ro>
"""

import numpy
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import mode_decompositions, time_series


class TestModeDecompositions(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.mode_decompositions` module.
    """

    def test_principalcomponents(self):
        data = numpy.random.random((10, 10, 10, 10))
        ts = time_series.TimeSeries(data=data)
        dt = mode_decompositions.PrincipalComponents(source=ts,
                                                     fractions=numpy.random.random((10, 10, 10)),
                                                     weights=data)
        dt.compute_norm_source()
        dt.compute_component_time_series()
        dt.compute_normalised_component_time_series()
        dt.configure()
        summary = dt.summary_info()
        assert summary['Mode decomposition type'] == 'PrincipalComponents'
        assert dt.source is not None
        assert dt.weights.shape == (10, 10, 10, 10)
        assert dt.fractions.shape == (10, 10, 10)
        assert dt.norm_source.shape == (10, 10, 10, 10)
        assert dt.component_time_series.shape == (10, 10, 10, 10)
        assert dt.normalised_component_time_series.shape == (10, 10, 10, 10)

    def test_independentcomponents(self):
        data = numpy.random.random((10, 10, 10, 10))
        ts = time_series.TimeSeries(data=data)
        n_comp = 5
        dt = mode_decompositions.IndependentComponents(source=ts,
                                                       component_time_series=numpy.random.random((10, n_comp, 10, 10)),
                                                       prewhitening_matrix=numpy.random.random((n_comp, 10, 10, 10)),
                                                       unmixing_matrix=numpy.random.random((n_comp, n_comp, 10, 10)),
                                                       n_components=n_comp)
        dt.compute_norm_source()
        dt.compute_component_time_series()
        dt.compute_normalised_component_time_series()
        summary = dt.summary_info()
        assert summary['Mode decomposition type'] == 'IndependentComponents'
        assert dt.source is not None
        assert dt.mixing_matrix is None
        assert dt.unmixing_matrix.shape == (n_comp, n_comp, 10, 10)
        assert dt.prewhitening_matrix.shape == (n_comp, 10, 10, 10)
        assert dt.norm_source.shape == (10, 10, 10, 10)
        assert dt.component_time_series.shape == (10, 10, n_comp, 10)


def test_analyzers_ica_does_not_mutate_input_timeseries():
    from tvb.analyzers.ica import compute_ica_decomposition
    from tvb.analyzers.ica_algorithm import fastica

    rng = numpy.random.default_rng(0)
    data = rng.standard_normal((100, 1, 3, 1)) + 50.0
    orig = data.copy()
    ts = time_series.TimeSeries(data=data, sample_period=1.0)
    ic = compute_ica_decomposition(ts, n_components=2)
    numpy.testing.assert_array_equal(ts.data, orig)
    numpy.testing.assert_array_equal(ic.source.data, orig)

    ts_ro = time_series.TimeSeries(data=orig.copy(), sample_period=1.0)
    ts_ro.data.setflags(write=False)
    ic_ro = compute_ica_decomposition(ts_ro, n_components=2)
    assert ic_ro.component_time_series.shape == (100, 2, 1, 1)

    int_x = rng.integers(0, 100, size=(80, 3))
    int_orig = int_x.copy()
    K, W, S = fastica(int_x, n_components=2, random_state=0)
    numpy.testing.assert_array_equal(int_x, int_orig)
    assert S.shape == (80, 2)


def test_independent_components_compute_mixing_matrix_inverts_unmixing():
    """compute_mixing_matrix must return the right pseudoinverse A of W @ K so (W @ K) @ A == I."""
    from tvb.analyzers.ica import compute_ica_decomposition

    rng = numpy.random.default_rng(0)
    n_time = 200
    S_true = numpy.column_stack([
        numpy.sin(numpy.linspace(0, 20, n_time)),
        numpy.sign(numpy.sin(numpy.linspace(0, 31, n_time))),
        rng.laplace(size=n_time),
    ])
    A_true = numpy.array([[2.0, 0.5, -1.0], [0.3, 3.0, 0.7], [-0.8, 0.2, 4.0]])
    X = S_true @ A_true.T
    ts = time_series.TimeSeries(data=X[:, None, :, None], sample_period=1.0)
    ic = compute_ica_decomposition(ts, n_components=3)
    ic.compute_mixing_matrix()

    WK = ic.unmixing_matrix[:, :, 0, 0] @ ic.prewhitening_matrix[:, :, 0, 0]
    A_got = ic.mixing_matrix[:, :, 0, 0]
    S_got = ic.component_time_series[:, :, 0, 0]
    X_centered = X - X.mean(axis=0)
    numpy.testing.assert_allclose(WK @ A_got, numpy.eye(3), rtol=1e-10, atol=1e-10)
    numpy.testing.assert_allclose(A_got @ S_got.T, X_centered.T, rtol=1e-10, atol=1e-10)


def test_analyzers_ica_clamps_n_components_to_n_node():
    """compute_ica_decomposition must clamp n_components to n_node when n_node < n_components <= n_time."""
    import pytest
    from tvb.analyzers.ica import compute_ica_decomposition

    rng = numpy.random.default_rng(0)
    ts = time_series.TimeSeries(data=rng.standard_normal((20, 1, 3, 1)), sample_period=1.0)
    with pytest.warns(UserWarning, match="n_components is too large"):
        ic = compute_ica_decomposition(ts, n_components=5)
    assert ic.n_components == 3
    assert ic.unmixing_matrix.shape == (3, 3, 1, 1)
    assert ic.prewhitening_matrix.shape == (3, 3, 1, 1)
    assert ic.component_time_series.shape == (20, 3, 1, 1)



