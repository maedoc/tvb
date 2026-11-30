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

"""Tier 2 verification tests for Pseudospectral Stefanescu-Jirsa models.

Covers dynamic ``neotraits`` synthesis, ``_spatialize_model_parameters`` safety
when ``n_nodes == M``, vectorized NumPy derivative parity against base model
ensembles, exact dynamical invariants (zero-dispersion invariance, zero-coupling
mode independence, no-M-fold coupling/stimulus scaling across ``IntraProjection``,
``InterProjection``, and classic ``Simulator``), ``KIonEx`` domain safety, and
Phase-3 read-only ``dfungen`` emission readiness.
"""

import numpy as np
import pytest
from scipy import sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.backend.cpp_hybrid import dfungen
from tvb.simulator.coupling import SigmoidalJansenRit
from tvb.simulator.hybrid import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Subnetwork,
)
from tvb.simulator.hybrid.coupling import (
    SigmoidalJansenRit as HybridSigmoidalJansenRit,
)
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.jansen_rit import JansenRit
from tvb.simulator.models.k_ion_exchange import KIonEx
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.models.pseudospectral_sj import create_pseudospectral_model
from tvb.simulator.models.sj_models import (
    KIONEX_RECRUITMENT_KBATH_MU,
    KIONEX_RECRUITMENT_KBATH_SIGMA,
    KIONEX_REFERENCE_IC,
    SJ3_JansenRit_Mu,
    SJ3_KIonEx_KBath,
    SJ5_JansenRit_Mu,
    SJ5_KIonEx_KBath,
    SJ7_JansenRit_MuAB,
    SJ9_JansenRit_AB,
)
from tvb.simulator.models.sj_quadrature import (
    DistParamSpec,
    LocalCouplingSpec,
    PseudospectralSJSpec,
)
from tvb.simulator.monitors import Raw
from tvb.simulator.simulator import Simulator

CANONICAL_MODELS = (
    SJ3_JansenRit_Mu,
    SJ5_JansenRit_Mu,
    SJ9_JansenRit_AB,
    SJ7_JansenRit_MuAB,
    SJ3_KIonEx_KBath,
    SJ5_KIonEx_KBath,
)


def _heun_step(model, state, coupling, dt, noise=None):
    """Single deterministic or stochastic Heun step with boundary clamping."""
    k1 = model.dfun(state, coupling)
    inter = state + dt * k1 + (0.0 if noise is None else noise)
    _apply_bounds(model, inter)
    k2 = model.dfun(inter, coupling)
    nxt = state + 0.5 * dt * (k1 + k2) + (0.0 if noise is None else noise)
    _apply_bounds(model, nxt)
    return nxt


def _apply_bounds(model, state):
    svb = getattr(model, "state_variable_boundaries", None)
    if not svb:
        return
    for si, sv in enumerate(model.state_variables):
        if sv in svb:
            lo, hi = svb[sv]
            state[si] = np.clip(state[si], lo, hi)


def _make_connectivity(n_nodes: int) -> Connectivity:
    rng = np.random.default_rng(1234)
    w = rng.uniform(0.05, 0.25, size=(n_nodes, n_nodes))
    np.fill_diagonal(w, 0.0)
    lengths = rng.uniform(2.0, 10.0, size=(n_nodes, n_nodes))
    np.fill_diagonal(lengths, 0.0)
    conn = Connectivity(
        weights=w,
        tract_lengths=lengths,
        region_labels=np.array([f"R{i}" for i in range(n_nodes)]),
        centres=np.zeros((n_nodes, 3)),
        speed=np.array([4.0]),
    )
    conn.configure()
    return conn


class TestModelSynthesisAndNeotraitsSafety:
    @pytest.mark.parametrize("cls", CANONICAL_MODELS)
    def test_configure_module_and_spatialize_when_nnodes_equals_modes(self, cls):
        m = cls()
        m.configure()
        assert cls.__module__ == "tvb.simulator.models.sj_models"
        assert m.dfun_mode == "combined"
        assert m.mode_weights.shape == (m.number_of_modes,)
        assert abs(float(m.mode_weights.sum()) - 1.0) < 1e-14

        # Critical trap test: n_nodes == M must NOT crash or corrupt mode_weights / SJ_Z_*
        class _DummySim:
            number_of_nodes = m.number_of_modes
            surface = None

        m._spatialize_model_parameters(_DummySim())
        assert m.mode_weights.shape == (m.number_of_modes,)
        assert m.SJ_Z_0.shape == (m.number_of_modes,)
        assert m.SJ_W_MAT.shape == (m.number_of_modes, m.number_of_modes)

    def test_lognormal_default_mu_is_log_adjusted(self):
        LogJR = create_pseudospectral_model(
            PseudospectralSJSpec(
                base_cls=JansenRit,
                class_name="SJ3_JR_LogA_Test",
                dist_params=(DistParamSpec("A", family="lognormal", n_points=3),),
            )
        )
        m = LogJR()
        m.configure()
        # At sigma=0, exp(A_mu) must reproduce JansenRit.A default (3.25)
        assert float(m.A_mu[0]) == pytest.approx(np.log(3.25), rel=1e-12)
        nodes = m.parameter_nodes("A")
        assert np.allclose(nodes, 3.25, rtol=1e-12, atol=1e-12)

    def test_replace_var_rejects_silent_noop_model(self):
        spec = PseudospectralSJSpec(
            base_cls=MontbrioPazoRoxin,
            class_name="Bad_MPR_ReplaceVar",
            dist_params=(DistParamSpec("eta", family="gaussian", n_points=3),),
            local_couplings=(
                LocalCouplingSpec(
                    gain_param="K_local",
                    mean_ops=(("r_mean", "r"),),
                    mode="replace_var",
                    target="r",
                    expr="(1.0 - K_local) * r_{m} + K_local * r_mean_{m}",
                ),
            ),
        )
        with pytest.raises(ValueError, match="matched zero occurrences"):
            create_pseudospectral_model(spec)


class TestEnsembleDerivativeParity:
    @pytest.mark.parametrize(
        "cls,base_cls,dist_names,zero_gains",
        [
            (SJ3_JansenRit_Mu, JansenRit, ("mu",), {"K_local": np.array([0.0])}),
            (SJ5_JansenRit_Mu, JansenRit, ("mu",), {"K_local": np.array([0.0])}),
            (SJ9_JansenRit_AB, JansenRit, ("A", "B"), {"K_local": np.array([0.0])}),
            (SJ7_JansenRit_MuAB, JansenRit, ("mu", "A", "B"), {"K_local": np.array([0.0])}),
            (
                SJ3_KIonEx_KBath,
                KIonEx,
                ("K_bath",),
                {"K_syn": np.array([0.0]), "K_diff": np.array([0.0])},
            ),
            (
                SJ5_KIonEx_KBath,
                KIonEx,
                ("K_bath",),
                {"K_syn": np.array([0.0]), "K_diff": np.array([0.0])},
            ),
        ],
    )
    def test_single_step_dfun_matches_base_ensemble_with_spatial_nnodes_eq_M(
        self, cls, base_cls, dist_names, zero_gains
    ):
        """Include spatialized per-node sigma with n_nodes == M to catch broadcast bugs."""
        m = cls(**zero_gains)
        M = m.number_of_modes
        n_nodes = M  # Deliberately n_nodes == M!
        # Spatialize first distributed parameter's sigma as a 1D (n_nodes,) array
        first_dp = m.sj_spec.dist_params[0]
        spatial_sigma = np.linspace(0.02, 0.08, n_nodes)
        setattr(m, first_dp.resolved_sigma_param, spatial_sigma)
        m.configure()

        rng = np.random.default_rng(77)
        if base_cls is JansenRit:
            state = rng.uniform(-2.0, 2.0, size=(m.nvar, n_nodes, M))
        else:
            state = np.empty((m.nvar, n_nodes, M), dtype=np.float64)
            for si, base_val in enumerate(KIONEX_REFERENCE_IC):
                state[si] = base_val + rng.uniform(-0.1, 0.1, size=(n_nodes, M))
            state[0] = np.maximum(state[0], 0.05)
            state[2] = np.clip(state[2], 0.05, 0.95)

        # Coupling already identical across modes (e.g. post-contraction)
        c_node = rng.uniform(0.0, 0.3, size=(1, n_nodes, 1))
        coupling_m = np.repeat(c_node, M, axis=-1)

        dx_sj = m.dfun(state, coupling_m)
        assert dx_sj.shape == (m.nvar, n_nodes, M)

        # Compare each mode m against independent base_cls instance at theta[:, m]
        param_tables = {p: m.parameter_nodes(p) for p in dist_names}
        for mode in range(M):
            bm = base_cls()
            for p, tbl in param_tables.items():
                vals = tbl[:, mode]
                setattr(
                    bm,
                    p,
                    vals.reshape(bm.spatial_param_reshape)
                    if vals.size > 1
                    else np.array([vals[0]]),
                )
            bm.configure()
            dx_ref = bm.dfun(state[:, :, mode : mode + 1], c_node)
            assert np.allclose(
                dx_sj[:, :, mode], dx_ref[:, :, 0], rtol=1e-12, atol=1e-12
            )


class TestDynamicalInvariantsTier2:
    def test_zero_dispersion_invariance_jansen_rit_hybrid_network(self):
        """4-node delayed SigmoidalJansenRit IntraProjection: sigma=0 matches M=1."""
        n_nodes = 4
        dt = 0.1
        n_steps = 200
        conn = _make_connectivity(n_nodes)
        w_csr = sp.csr_matrix(conn.weights)
        l_csr = sp.csr_matrix(conn.tract_lengths)

        m_base = JansenRit(mu=np.array([0.22]))
        m_base.configure()
        m_sj = SJ3_JansenRit_Mu(
            mu_mu=np.array([0.22]),
            mu_sigma=np.array([0.0]),
            K_local=np.array([0.7]),
        )
        m_sj.configure()

        def _build_net(model):
            sn = Subnetwork(
                name="ctx",
                model=model,
                scheme=HeunDeterministic(dt=dt),
                nnodes=n_nodes,
            )
            proj = IntraProjection(
                weights=w_csr.copy(),
                lengths=l_csr.copy(),
                cv=4.0,
                dt=dt,
                source_cvar=np.array([1, 2]),
                target_cvar=np.array([0]),
                cfun=HybridSigmoidalJansenRit(a=np.array([0.2])),
            )
            sn.projections = [proj]
            sn.configure()
            ns = NetworkSet(subnets=[sn], projections=[])
            ns.configure()
            return ns

        ns_base = _build_net(m_base)
        ns_sj = _build_net(m_sj)

        ic_base = np.array([0.05, 10.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float64)[
            :, None, None
        ]
        ic_base = np.broadcast_to(ic_base, (6, n_nodes, 1)).copy()
        ic_base[1, :, 0] += np.linspace(0.0, 1.5, n_nodes)
        ic_sj = np.repeat(ic_base, 3, axis=-1)

        xs_base = ns_base.zero_states([ic_base.copy()])
        ns_base.init_projection_buffers(xs_base)
        xs_sj = ns_sj.zero_states([ic_sj.copy()])
        ns_sj.init_projection_buffers(xs_sj)

        for step in range(1, n_steps + 1):
            xs_base = ns_base.step(step, xs_base)
            xs_sj = ns_sj.step(step, xs_sj)

        st_base = xs_base.ctx[:, :, 0]
        st_sj = xs_sj.ctx
        for mode in range(3):
            assert np.allclose(st_sj[:, :, mode], st_base, rtol=1e-6, atol=1e-6)
        assert np.allclose(
            m_sj.population_mean(st_sj, axis=-1), st_base, rtol=1e-6, atol=1e-6
        )

    def test_zero_dispersion_invariance_kionex_and_shared_noise_jr(self):
        """Exact sigma=0 invariance for KIonEx (with K_syn & K_diff) and shared-noise JR."""
        # 1. KIonEx deterministic Heun (dt=0.02 ms, 200 steps)
        n_nodes = 3
        dt_ki = 0.02
        m_ki = KIonEx(K_bath=np.array([5.5]))
        m_ki.configure()
        m_sj_ki = SJ3_KIonEx_KBath(
            K_bath_mu=np.array([5.5]),
            K_bath_sigma=np.array([0.0]),
            K_syn=np.array([0.5]),
            K_diff=np.array([0.01]),
        )
        m_sj_ki.configure()

        y1 = np.tile(np.array(KIONEX_REFERENCE_IC)[:, None, None], (1, n_nodes, 1))
        y1[1, :, 0] += np.array([0.0, 1.0, -1.0])
        y3 = np.repeat(y1, 3, axis=-1)
        c1 = np.full((1, n_nodes, 1), 0.05)
        c3 = np.repeat(c1, 3, axis=-1)

        for _ in range(200):
            y1 = _heun_step(m_ki, y1, c1, dt_ki)
            y3 = _heun_step(m_sj_ki, y3, c3, dt_ki)

        for mode in range(3):
            assert np.allclose(y3[:, :, mode], y1[:, :, 0], rtol=1e-12, atol=1e-12)
        assert np.allclose(
            m_sj_ki.population_mean(y3, axis=-1), y1[:, :, 0], rtol=1e-12, atol=1e-12
        )

        # 2. Shared-noise stochastic Heun invariance for SJ3_JansenRit_Mu
        m_jr = JansenRit(mu=np.array([0.22]))
        m_jr.configure()
        m_sj_jr = SJ3_JansenRit_Mu(
            mu_mu=np.array([0.22]),
            mu_sigma=np.array([0.0]),
            K_local=np.array([0.7]),
        )
        m_sj_jr.configure()

        rng = np.random.default_rng(99)
        s1 = np.zeros((6, 2, 1))
        s3 = np.zeros((6, 2, 3))
        cz1 = np.zeros((1, 2, 1))
        cz3 = np.zeros((1, 2, 3))
        for _ in range(200):
            nz1 = rng.normal(0.0, 1e-3, size=(6, 2, 1))
            nz3 = np.repeat(nz1, 3, axis=-1)  # shared_mode_noise
            s1 = _heun_step(m_jr, s1, cz1, 0.1, noise=nz1)
            s3 = _heun_step(m_sj_jr, s3, cz3, 0.1, noise=nz3)
        for mode in range(3):
            assert np.allclose(s3[:, :, mode], s1[:, :, 0], rtol=1e-12, atol=1e-12)

    def test_zero_coupling_mode_independence_jr_and_kionex(self):
        """With K_local=0 (or K_syn=K_diff=0), each mode matches an isolated base model."""
        # SJ5_JansenRit_Mu
        m_sj = SJ5_JansenRit_Mu(
            mu_mu=np.array([0.22]),
            mu_sigma=np.array([0.08]),
            K_local=np.array([0.0]),
        )
        m_sj.configure()
        mu_nodes = m_sj.parameter_nodes("mu")[0]
        base_models = []
        for mu_v in mu_nodes:
            bm = JansenRit(mu=np.array([mu_v]))
            bm.configure()
            base_models.append(bm)

        y_sj = np.zeros((6, 1, 5))
        y_sj[1] = 8.0
        y_bases = [y_sj[:, :, m : m + 1].copy() for m in range(5)]
        c_sj = np.zeros((1, 1, 5))
        c_1 = np.zeros((1, 1, 1))
        for _ in range(300):
            y_sj = _heun_step(m_sj, y_sj, c_sj, 0.1)
            for m in range(5):
                y_bases[m] = _heun_step(base_models[m], y_bases[m], c_1, 0.1)
        for m in range(5):
            assert np.allclose(y_sj[:, :, m], y_bases[m][:, :, 0], rtol=1e-12, atol=1e-12)

        # SJ5_KIonEx_KBath
        m_ski = SJ5_KIonEx_KBath(
            K_bath_mu=np.array([KIONEX_RECRUITMENT_KBATH_MU]),
            K_bath_sigma=np.array([KIONEX_RECRUITMENT_KBATH_SIGMA]),
            K_syn=np.array([0.0]),
            K_diff=np.array([0.0]),
        )
        m_ski.configure()
        kb_nodes = m_ski.parameter_nodes("K_bath")[0]
        ki_models = []
        for kb_v in kb_nodes:
            bm = KIonEx(K_bath=np.array([kb_v]))
            bm.configure()
            ki_models.append(bm)

        yk_sj = np.repeat(np.array(KIONEX_REFERENCE_IC)[:, None, None], 5, axis=-1)
        yk_bases = [yk_sj[:, :, m : m + 1].copy() for m in range(5)]
        for _ in range(300):
            yk_sj = _heun_step(m_ski, yk_sj, c_sj, 0.02)
            for m in range(5):
                yk_bases[m] = _heun_step(ki_models[m], yk_bases[m], c_1, 0.02)
        for m in range(5):
            assert np.allclose(
                yk_sj[:, :, m], yk_bases[m][:, :, 0], rtol=1e-12, atol=1e-12
            )

    def test_no_m_fold_scaling_across_inter_projection_stimulus_and_classic_sim(self):
        """Option B contract: InterProjection, broadcast stimulus, and classic Simulator
        never multiply coupling or stimulus by M at sigma=0."""
        dt = 0.1
        n_steps = 80
        w_2 = sp.csr_matrix(np.array([[0.0, 0.3], [0.2, 0.0]], dtype=np.float64))
        l_2 = sp.csr_matrix(np.array([[0.0, 4.0], [4.0, 0.0]], dtype=np.float64))

        # (a) InterProjection: SJ5 -> SJ3 vs M=1 -> M=1 (default mode_map uses mode_weights!)
        def _run_inter_pair(src_cls, tgt_cls, src_kw, tgt_kw):
            ms = src_cls(**src_kw)
            ms.configure()
            mt = tgt_cls(**tgt_kw)
            mt.configure()
            sn_s = Subnetwork(name="S", model=ms, scheme=HeunDeterministic(dt=dt), nnodes=2)
            sn_t = Subnetwork(name="T", model=mt, scheme=HeunDeterministic(dt=dt), nnodes=2)
            sn_s.configure()
            sn_t.configure()
            ip = InterProjection(
                source=sn_s,
                target=sn_t,
                weights=w_2.copy(),
                lengths=l_2.copy(),
                cv=4.0,
                dt=dt,
                source_cvar=np.array([1, 2]),
                target_cvar=np.array([0]),
                cfun=HybridSigmoidalJansenRit(a=np.array([0.4])),
            )
            ns = NetworkSet(subnets=[sn_s, sn_t], projections=[ip])
            ns.configure()

            ic_1 = np.array([0.05, 10.0, 5.0, 0.0, 0.0, 0.0])[:, None, None]
            ic_s = np.broadcast_to(ic_1, (6, 2, ms.number_of_modes)).copy()
            ic_t = np.broadcast_to(ic_1, (6, 2, mt.number_of_modes)).copy()
            xs = ns.zero_states([ic_s, ic_t])
            ns.init_projection_buffers(xs)

            for step in range(1, n_steps + 1):
                xs = ns.step(step, xs)
            return ip.mode_map, xs.T

        mm_11, st_11 = _run_inter_pair(
            JansenRit, JansenRit, {"mu": np.array([0.22])}, {"mu": np.array([0.22])}
        )
        mm_53, st_53 = _run_inter_pair(
            SJ5_JansenRit_Mu,
            SJ3_JansenRit_Mu,
            {"mu_mu": np.array([0.22]), "mu_sigma": np.array([0.0])},
            {"mu_mu": np.array([0.22]), "mu_sigma": np.array([0.0])},
        )
        assert mm_11.dtype == np.float64 and np.allclose(mm_11, [[1.0]])
        assert mm_53.dtype == np.float64 and mm_53.shape == (5, 3)
        assert np.allclose(mm_53.sum(axis=0), 1.0, atol=1e-14)
        for mode in range(3):
            assert np.allclose(st_53[:, :, mode], st_11[:, :, 0], rtol=1e-6, atol=1e-6)

        # (b) Classic tvb.simulator.Simulator: SJ3 (sigma=0) matches M=1 JansenRit!
        conn = _make_connectivity(3)
        ic_classic = np.zeros((conn.horizon(dt) if hasattr(conn, "horizon") else 30, 6, 3, 1))
        ic_classic[:, 1, :, 0] = 10.0
        ic_classic[:, 2, :, 0] = 5.0

        sim_1 = Simulator(
            model=JansenRit(mu=np.array([0.22])),
            connectivity=conn,
            coupling=SigmoidalJansenRit(a=np.array([0.3])),
            integrator=HeunDeterministic(dt=dt),
            monitors=(Raw(),),
            initial_conditions=ic_classic.copy(),
            simulation_length=8.0,
        ).configure()
        (_, data_1), = sim_1.run()

        sim_3 = Simulator(
            model=SJ3_JansenRit_Mu(
                mu_mu=np.array([0.22]),
                mu_sigma=np.array([0.0]),
                K_local=np.array([0.5]),
            ),
            connectivity=conn,
            coupling=SigmoidalJansenRit(a=np.array([0.3])),
            integrator=HeunDeterministic(dt=dt),
            monitors=(Raw(),),
            initial_conditions=np.repeat(ic_classic, 3, axis=-1),
            simulation_length=8.0,
        ).configure()
        (_, data_3), = sim_3.run()

        for mode in range(3):
            assert np.allclose(data_3[:, :, :, mode], data_1[:, :, :, 0], rtol=1e-11, atol=1e-11)

        # (c) Broadcast stimulus equivalence inside dfun (no M-fold scaling)
        m1 = JansenRit(mu=np.array([0.22]))
        m1.configure()
        m5 = SJ5_JansenRit_Mu(mu_mu=np.array([0.22]), mu_sigma=np.array([0.0]))
        m5.configure()
        x1 = np.zeros((6, 2, 1))
        x5 = np.zeros((6, 2, 5))
        stim1 = np.full((1, 2, 1), 0.17)
        stim5 = np.full((1, 2, 5), 0.17)
        dx1 = m1.dfun(x1, stim1)
        dx5 = m5.dfun(x5, stim5)
        for mode in range(5):
            assert np.allclose(dx5[:, :, mode], dx1[:, :, 0], rtol=1e-12, atol=1e-12)


class TestKIonExSafetyAndDfunGenReadiness:
    def test_kionex_safe_ranges_boundaries_and_safe_math(self):
        m = SJ3_KIonEx_KBath()
        m.configure()
        assert m.state_variable_boundaries["DKi"][0] == pytest.approx(-45.0)
        assert m.state_variable_boundaries["DKi"][1] == pytest.approx(15.5)
        assert m.state_variable_boundaries["n"][0] == pytest.approx(0.0)
        assert m.state_variable_boundaries["n"][1] == pytest.approx(1.0)
        assert m.inner_precision == "float64"

        # Sample random initial conditions from overridden state_variable_range:
        # every concentration entering log(...) must be strictly positive!
        rng = np.random.default_rng(42)
        ic = m.initial(0.02, (10, 5, 16, 3), rng=rng)
        dki = ic[:, 3]
        kg = ic[:, 4]
        assert np.all(130.0 + dki > 0.0)
        assert np.all(16.0 - dki > 0.0)
        assert np.all(138.0 + 3.0 * dki > 0.0)
        assert np.all(4.8 - 3.0 * dki + kg > 0.0)

        # Adversarial negative K_o state: safe_math (cph_safe_log) keeps dfun finite!
        bad_state = np.repeat(np.array(KIONEX_REFERENCE_IC)[:, None, None], 3, axis=-1)
        bad_state[3] = 5.0   # DKi = +5
        bad_state[4] = -5.0  # Kg = -5 => K_o = 4.8 - 15 - 5 = -15.2 < 0
        dx = m.dfun(bad_state, np.zeros((1, 1, 3)))
        assert np.all(np.isfinite(dx))

    @pytest.mark.parametrize("cls", CANONICAL_MODELS)
    def test_dfungen_emit_sources_dry_run_readiness(self, cls):
        """Confirm every canonical model lowers cleanly through dfungen without editing C++."""
        assert dfungen._declares_dfuns(cls)
        inst = cls()
        inst.configure()
        src, meta = dfungen.emit_sources({cls.__name__: inst}, strict=True)
        assert cls.__name__ in meta
        assert "np.float64" not in src
        assert "SJ_W_MAT_lit" in src
        assert "SJ_Z_0_lit" in src
        if cls in (SJ3_KIonEx_KBath, SJ5_KIonEx_KBath):
            # cph_safe_log must be emitted before I_K_form and I_Na_form
            assert src.index("cph_safe_log(") < src.index("I_K_form(")
            assert src.index("cph_safe_log(") < src.index("I_Na_form(")
