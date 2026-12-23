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
# PARTICULAR PURPOSE.  See the GNU General Public License for more details. You should
# have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#

"""
Regression tests for the mosaic-simulator coupling pipeline.

The original ``BaseProjection.apply()`` applied the
coupling ``pre()`` transform *after* the weighted sum over source nodes:

    post(scale * pre(Σ_j w_ij · x_j))

instead of the correct per-edge order:

    scale * post(Σ_j w_ij · pre(x_j))

This bug is invisible when ``pre()`` is the identity (Linear, Scaling,
Sigmoidal) but produces wrong results for nonlinear ``pre()`` functions such as
HyperbolicTangent, SigmoidalJansenRit, and PreSigmoidal.

These tests verify that the corrected pipeline is in place and will **fail**
if the pre/post ordering is ever reverted.

"""

import numpy as np
import pytest
from scipy import sparse as sp

from tvb.simulator.mosaic.base_projection import BaseProjection
from tvb.simulator.mosaic.coupling import HyperbolicTangent, Linear


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_ring_weights(n_nodes: int, weight: float = 1.0, dtype=np.float32):
    """Return a sparse CSR weight matrix for a directed n-node ring where
    each node receives from every other node with the given weight.
    """
    rows, cols, data = [], [], []
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i != j:
                rows.append(i)
                cols.append(j)
                data.append(weight)
    return sp.csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes), dtype=dtype)


class TestCouplingPipelineCorrectness:
    """NumPy-backend tests that ``BaseProjection.apply()`` applies ``pre()``
    per-edge *before* the weighted sum.
    """

    def test_tanh_pre_is_per_edge(self):
        """HyperbolicTangent ``pre()`` must be evaluated on each individual
        delayed source state *before* weighting and summation.

        Setup: 3-node ring, unit weights, states [1.0, 2.0, -1.0].
        With ``pre(x) = 1 + tanh(x)``, the correct coupling at each target is
        ``Σ_j w_ij · (1 + tanh(x_j))``.  If ``pre()`` were applied after the
        sum (the old bug), the result would be ``1 + tanh(Σ_j w_ij · x_j)``,
        which differs by ~0.44 for these values.
        """
        n_nodes = 3
        weights = _make_ring_weights(n_nodes, weight=1.0, dtype=np.float32)
        lengths = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)

        cfun = HyperbolicTangent(
            a=np.array([1.0]), midpoint=np.array([0.0]), sigma=np.array([1.0])
        )

        proj = BaseProjection(
            weights=weights,
            lengths=lengths,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            scale=1.0,
            cfun=cfun,
            cv=1.0,
            dt=0.1,
        )
        proj.configure_buffer(n_vars_src=2, n_nodes_src=n_nodes, n_modes_src=1)

        state = np.zeros((2, n_nodes, 1), dtype=np.float32)
        state[0, :, 0] = [1.0, 2.0, -1.0]
        proj.update_buffer(state, t=0)

        tgt = np.zeros((2, n_nodes, 1), dtype=np.float32)
        mode_map = np.eye(1, dtype=np.int_)
        proj.apply(tgt, t=1, mode_map=mode_map)

        # Compute the correct reference using the *already-eps-trick* weights
        W = proj.weights.toarray().astype(np.float32)
        x = state[0, :, 0]
        pre_x = cfun.pre(x).ravel()  # per-edge pre-transform
        correct = np.dot(W, pre_x)   # Σ w · pre(x_j)
        actual = tgt[0, :, 0]

        np.testing.assert_allclose(
            actual, correct, rtol=1e-4, atol=1e-5,
            err_msg=(
                "BaseProjection.apply() does not compute scale*post(Σ w*pre(x)). "
                "The pre() function is likely being applied after the weighted sum "
                "instead of per-edge before it."
            ),
        )

    def test_linear_coupling_unaffected(self):
        """Linear coupling with default ``a=1, b=0`` has ``pre()`` = identity,
        so the pipeline order does not matter.  This control test should pass
        both before and after any fix.
        """
        n_nodes = 3
        weights = _make_ring_weights(n_nodes, weight=1.0, dtype=np.float32)
        lengths = sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)

        cfun = Linear()  # defaults: a=1.0, b=0.0 → identity

        proj = BaseProjection(
            weights=weights,
            lengths=lengths,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            scale=1.0,
            cfun=cfun,
            cv=1.0,
            dt=0.1,
        )
        proj.configure_buffer(n_vars_src=2, n_nodes_src=n_nodes, n_modes_src=1)

        state = np.zeros((2, n_nodes, 1), dtype=np.float32)
        state[0, :, 0] = [1.0, 2.0, -1.0]
        proj.update_buffer(state, t=0)

        tgt = np.zeros((2, n_nodes, 1), dtype=np.float32)
        mode_map = np.eye(1, dtype=np.int_)
        proj.apply(tgt, t=1, mode_map=mode_map)

        W = proj.weights.toarray().astype(np.float32)
        x = state[0, :, 0]
        correct = np.dot(W, x)   # identity → just weighted sum
        actual = tgt[0, :, 0]

        np.testing.assert_allclose(actual, correct, rtol=1e-4, atol=1e-5)


class TestCppCouplingPipeline:
    """Verify that the C++ backend also applies ``pre()`` per-edge.

    Runs a minimal one-step simulation and checks the first-step coupling
    values against a hand-computed reference.
    """

    def test_cpp_tanh_pre_per_edge(self):
        """Run a 1-step CppBackend simulation with MontbrioPazoRoxin
        and HyperbolicTangent intra-coupling.  ``ctavg`` must match the
        per-edge-pre reference.
        """
        pytest.importorskip("tvb.simulator.backend.cpp._cpp")
        cpp = pytest.importorskip("tvb.simulator.backend.cpp")
        from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
        from tvb.simulator.integrators import HeunDeterministic
        from tvb.simulator.mosaic import Subnetwork, NetworkSet
        from tvb.simulator.mosaic.intra_projection import IntraProjection

        model = MontbrioPazoRoxin()
        model.configure()
        scheme = HeunDeterministic(dt=0.1)
        subnet = Subnetwork(name="mpr", model=model, scheme=scheme, nnodes=3)

        w = sp.csr_matrix(
            np.array(
                [[0.0, 0.5, 0.5],
                 [0.5, 0.0, 0.5],
                 [0.5, 0.5, 0.0]],
                dtype=np.float64,
            )
        )
        l = sp.csr_matrix((3, 3), dtype=np.float64)

        cfun = HyperbolicTangent(
            a=np.array([1.0]), midpoint=np.array([0.0]), sigma=np.array([1.0])
        )
        proj = IntraProjection(
            source_cvar=model.cvar[:1],
            target_cvar=np.array([0], dtype=np.int32),
            weights=w,
            lengths=l,
            cv=1.0,
            dt=0.1,
            scale=1.0,
            cfun=cfun,
        )
        subnet.projections = [proj]
        subnet.configure()

        nets = NetworkSet(subnets=[subnet], projections=[])
        nets.configure()

        # Deterministic ICs so we can compute the reference by hand
        ic = np.zeros((model.nvar, 3, 1), dtype=np.float64)
        ic[0, :, 0] = [0.1, 0.2, 0.3]   # r (cvar)
        ic[1, :, 0] = [0.0, 0.0, 0.0]   # V

        be = cpp.CppBackend()
        result = be.run_network(nets, nstep=1, initial_states=[ic])
        times, data, ctavg = result[0]

        # Reference using the CORRECT pipeline: scale * post(Σ w · pre(x_j))
        r = np.array([0.1, 0.2, 0.3], dtype=np.float64)
        pre_r = 1.0 + np.tanh(r)
        W = w.toarray()
        correct = W @ pre_r

        actual = ctavg[0, 0, :, 0]
        np.testing.assert_allclose(
            actual, correct, rtol=1e-4, atol=1e-5,
            err_msg=(
                "C++ backend coupling does not match the per-edge-pre reference. "
                "The kernel may be applying pre() after the weighted sum."
            ),
        )


class TestQuantitativeDiscrepancy:
    """Pure-numpy test (no TVB imports) demonstrating mathematically that
    ``Σ w·pre(x_j) ≠ pre(Σ w·x_j)`` for a nonlinear ``pre``.

    Uses the 4-node example from FIX_COUPLING_PIPELINE.md.
    """

    def test_nonlinear_pre_order_matters(self):
        """For a nonlinear ``pre`` (here ``1 + tanh(x)``), applying it before
        vs. after the weighted sum yields different results.  If the two
        quantities were equal, the pre/post ordering bug would be invisible.
        """
        W = np.array(
            [
                [0.0, 0.2, 0.3, 0.1],
                [0.2, 0.0, 0.1, 0.3],
                [0.3, 0.1, 0.0, 0.2],
                [0.1, 0.3, 0.2, 0.0],
            ],
            dtype=np.float32,
        )
        x = np.array([1.0, -0.5, 2.0, -1.0], dtype=np.float32)

        def pre(x):
            return 1.0 * (1.0 + np.tanh(x))

        correct = W @ pre(x)   # Σ w · pre(x_j)  — correct order
        buggy = pre(W @ x)     # pre(Σ w · x_j)  — old buggy order

        # The discrepancy must be non-negligible; otherwise the test is moot
        assert not np.allclose(correct, buggy, atol=1e-3), (
            "For a linear pre, pre(sum) == sum(pre).  With tanh they must differ. "
            "If they don't, the chosen weights/states are accidentally degenerate."
        )

        np.testing.assert_allclose(correct, [0.721, 0.620, 0.630, 0.730], atol=1e-3)
        np.testing.assert_allclose(buggy, [1.380, 1.100, 1.050, 1.336], atol=1e-3)


def test_kuramoto_single_source_multi_target_cvar_matches_split_and_cpp():
    """Kuramoto with source_cvar=[0] and target_cvar=[0, 1] must normalize by len(source_cvar), matching split projections and C++."""
    from scipy import sparse as sp
    from tvb.simulator import integrators, models, monitors, mosaic

    w = sp.csr_matrix(np.array([[0.0, 0.5, 0.2], [0.3, 0.0, 0.4], [0.1, 0.6, 0.0]]))
    p = mosaic.IntraProjection(
        weights=w,
        source_cvar=[0],
        target_cvar=[0, 1],
        scale=0.5,
        cfun=mosaic.Kuramoto(a=np.array([1.3])),
    )
    p.set_model_for_cvar_resolution(models.Epileptor())
    p.configure_buffer(6, 3, 1)
    h = np.array([0.3, -0.7, 1.1], dtype=np.float32)
    p._history_buffer[0, :, 0, :] = h[:, None]
    x = np.arange(1, 19, dtype=np.float64).reshape(6, 3, 1) * 0.2
    tgt = np.zeros((2, 3, 1))
    p.apply(tgt, 0, n_modes=1, x_i=x)
    exp0 = 0.5 * 1.3 * np.sum(w.toarray() * np.sin(h[None, :] - x[0].ravel()[:, None]), axis=1)
    exp1 = 0.5 * 1.3 * np.sum(w.toarray() * np.sin(h[None, :] - x[3].ravel()[:, None]), axis=1)
    np.testing.assert_allclose(tgt[0].ravel(), exp0, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(tgt[1].ravel(), exp1, rtol=1e-6, atol=1e-7)

    def run_kura(tc_list, backend):
        np.random.seed(1234)
        m = models.Epileptor(Kvf=np.array([1.0]), Kf=np.array([1.0]), Ks=np.array([1.0]))
        sn = mosaic.Subnetwork(name="A", model=m, scheme=integrators.EulerDeterministic(dt=0.1), nnodes=3)
        sn.configure()
        sn.add_monitor(monitors.Raw(period=0.1))
        sn.projections = tuple(
            mosaic.IntraProjection(
                weights=w.copy(),
                source_cvar=[0],
                target_cvar=tc,
                scale=0.5,
                cfun=mosaic.Kuramoto(a=np.array([1.3])),
            )
            for tc in tc_list
        )
        sim = mosaic.MosaicSimulator(nets=mosaic.NetworkSet(subnets=(sn,)), simulation_length=1.0, backend=backend)
        sim.configure()
        sim.run()
        return sim.nets.subnets[0].monitors[0].to_arrays()[1]

    py_pair = run_kura([[0, 1]], "python")
    py_split = run_kura([[0], [1]], "python")
    np.testing.assert_allclose(py_pair, py_split, rtol=1e-6, atol=1e-6)
    cpp_pair = run_kura([[0, 1]], "cpp")
    np.testing.assert_allclose(py_pair, cpp_pair, rtol=1e-5, atol=1e-5)

