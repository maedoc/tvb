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
Unit and integration tests for Cohort-Amortized Personalization (CAP),
CrossCoder / LatentConnectome, MVN / Mixture / HalfNormal priors,
LinearParameterBasis, per-simulation C++/WGSL ProjectionWeights &
ProjectionLengths sweeps, LatentSurrogate, and CohortAmortizedEC (CAPEC).
"""

from __future__ import annotations

import numpy as np
import pytest

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import AmortizedPosterior
from tvb.inference import (
    BoxUniform,
    CohortAmortizedEC,
    CrossCoder,
    GainInverseProjection,
    GaussianMixture,
    HalfNormal,
    LatentConnectome,
    LatentSurrogate,
    LinearParameterBasis,
    MultivariateNormal,
    NPE,
    ProductPrior,
    build_cohort_connectivity_overrides,
    homotopic_fc_features,
    leave_one_out_alignment,
    make_union_connectivity,
    mat_to_triu,
    prior_from_dict,
    ptp_features,
    simulate_cohort_bank,
    sweep_crosscoder,
    triu_to_mat,
)
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.fit.inference_bridge import (
    MultivariateGaussianPrior,
    basis_param_loss_and_grad,
    latent_connectome_loss_and_grad,
)


def _make_synthetic_cohort(n_subj: int = 48, seed: int = 123):
    """Build a synthetic 2-parcellation cohort with known latent manifold + lengths."""
    rng = np.random.default_rng(seed)
    z_true = rng.standard_normal((n_subj, 3))

    def _gen_view(n_nodes: int, s_offset: int, scale: float = 1.0):
        r = np.random.default_rng(seed + s_offset)
        d = n_nodes * (n_nodes - 1) // 2
        w_map = r.standard_normal((3, d)) * 0.25
        base = r.uniform(0.4, 0.8, size=(1, d))
        raw = np.maximum(base + z_true @ w_map + 0.01 * r.standard_normal((n_subj, d)), 0.02)
        return triu_to_mat(raw * scale)

    w_a = _gen_view(6, 11, scale=1.0)
    l_a = _gen_view(6, 22, scale=18.0)
    w_b = _gen_view(8, 33, scale=1.0)
    return z_true, w_a, l_a, w_b


# ---------------------------------------------------------------------------
# 1. Priors: MultivariateNormal, HalfNormal, GaussianMixture, mixed ProductPrior
# ---------------------------------------------------------------------------


def test_cap_priors_gradients_bijections_and_serialization():
    mvn = MultivariateNormal(
        mean=[0.2, -0.3, 0.1],
        cov=[[1.0, 0.35, -0.1], [0.35, 0.8, 0.2], [-0.1, 0.2, 0.6]],
        names=["z0", "z1", "z2"],
    )
    hn = HalfNormal(scale=0.5, loc=0.5, name="K")
    gm = GaussianMixture(weights=[0.7, 0.3], means=[-2.3, -2.7], stds=[0.2, 0.3], name="mu_base")
    bu = BoxUniform([0.1], [0.4], names=["D"])
    joint = ProductPrior([mvn, hn, gm, bu])

    assert joint.dim == 6
    assert joint.names == ["z0", "z1", "z2", "K", "mu_base", "D"]

    samples = joint.sample(40, seed=19)
    assert samples.shape == (40, 6)
    assert np.all(joint.in_support(samples, strict=True))

    # Bijection round-trip
    u = joint.to_unconstrained(samples)
    rec = joint.from_unconstrained(u)
    assert np.allclose(rec, samples, atol=1e-10, rtol=1e-10)

    # Exact finite-difference checks on log_prob and log_abs_det_jacobian
    eps = 1e-6
    x0 = samples[0]
    g_lp = joint.grad_log_prob(x0)
    g_ladj = joint.d_log_abs_det_jacobian_dtheta(x0)
    du = joint.du_dtheta(x0)
    for j in range(joint.dim):
        xp, xm = x0.copy(), x0.copy()
        xp[j] += eps
        xm[j] -= eps
        fd_lp = (joint.log_prob(xp)[0] - joint.log_prob(xm)[0]) / (2.0 * eps)
        fd_ladj = (joint.log_abs_det_jacobian(xp)[0] - joint.log_abs_det_jacobian(xm)[0]) / (2.0 * eps)
        fd_u = (joint.to_unconstrained(xp)[j] - joint.to_unconstrained(xm)[j]) / (2.0 * eps)
        assert np.isclose(g_lp[j], fd_lp, atol=1e-5, rtol=1e-5)
        assert np.isclose(g_ladj[j], fd_ladj, atol=1e-5, rtol=1e-5)
        assert np.isclose(du[j], fd_u, atol=1e-5, rtol=1e-5)

    # JSON round-trip
    restored = prior_from_dict(joint.to_dict())
    assert restored.names == joint.names
    assert np.allclose(restored.log_prob(samples), joint.log_prob(samples))
    assert np.allclose(restored.grad_log_prob(samples), joint.grad_log_prob(samples))

    # Out-of-support checks for HalfNormal
    assert not bool(hn.in_support(np.array([0.49]), strict=False))
    assert np.isneginf(hn.log_prob(np.array([0.49]))[0])


@pytest.mark.parametrize("estimator", ["MAF", "NSF"])
def test_npe_hybrid_cpp_with_mvn_mixture_prior(estimator):
    mvn = MultivariateNormal([0.0, 0.0], [[1.0, 0.3], [0.3, 1.0]], names=["z0", "z1"])
    hn = HalfNormal(0.5, loc=0.5, name="K")
    gm = GaussianMixture([0.6, 0.4], [-2.0, -2.5], [0.2, 0.25], name="mu")
    prior = ProductPrior([mvn, hn, gm])

    rng = np.random.default_rng(7)
    theta = prior.sample(64, seed=7)
    w_proj = rng.standard_normal((4, 3))
    x = theta @ w_proj + 0.05 * rng.standard_normal((64, 3))

    npe = NPE(estimator=estimator, backend="auto", hidden_units=16, n_blocks=2)
    npe.fit(prior, theta, x, epochs=5, batch_size=32, seed=11)
    assert npe.is_trained

    draws = npe.sample(x[0], n_samples=16, seed=3)
    assert draws.shape == (16, 4)
    assert np.all(prior.in_support(draws, strict=True))

    lp = npe.log_prob(draws, x[0])
    assert lp.shape == (16,)
    assert np.all(np.isfinite(lp))

    blob = npe.to_bytes()
    npe_loaded = NPE.from_bytes(blob, backend="auto")
    assert np.allclose(npe_loaded.log_prob(draws, x[0]), lp, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. CrossCoder & LatentConnectome (v1.0 .npz contract + VJP)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variational", [False, True])
@pytest.mark.parametrize("normalize", ["center", "zscore", "logit"])
def test_crosscoder_train_export_contract_and_vjp(tmp_path, variational, normalize):
    _, w_a, l_a, w_b = _make_synthetic_cohort(n_subj=44, seed=21)
    labels_a = [f"A_{i}" for i in range(6)]
    labels_b = [f"B_{i}" for i in range(8)]

    cc = CrossCoder(variational=variational)
    cc.add_view(
        w_a,
        "006-AtlasA",
        normalize=normalize,
        nonneg=True,
        lengths=l_a,
        normalize_lengths="zscore",
        labels=labels_a,
    )
    cc.add_view(w_b, "008-AtlasB", normalize=normalize, nonneg=True, labels=labels_b)
    cc.shuffle(seed=99)

    trace, ta, cr = cc.train(
        nlat=3, niter=220, tts=32, lr=5e-3, mb=16, beta_end=1e-4, anneal_steps=100, seed=42
    )
    assert trace.ndim == 2
    assert ta.nlat == 3
    assert cr < 0.35

    cm = cc.confusion_matrix(3)
    assert cm.shape == (2, 2)
    decomp = cc.decompose_latent(3)
    assert decomp["components"].shape == (3, 3)

    # Save v1.0 .npz contract and inspect exact keys
    npz_path = tmp_path / "cc_v1.npz"
    cc.save_npz(npz_path, arch=3)

    with np.load(npz_path, allow_pickle=False) as zf:
        keys = set(zf.files)
        for req in (
            "format_version",
            "parcs",
            "nlat",
            "mode",
            "norm",
            "nonneg",
            "prior_mean",
            "prior_cov",
            "has_lengths",
            "w_enc__0",
            "b_enc__0",
            "w_dec__0",
            "b_dec__0",
            "mean__0",
            "std__0",
            "labels__0",
            "w_dec_len__0",
            "b_dec_len__0",
            "mean_len__0",
            "std_len__0",
        ):
            assert req in keys, f"Missing required v1.0 key {req}"
        assert str(zf["format_version"].item()) == "1.0"
        assert str(zf["mode"].item()) == ("variational" if variational else "deterministic")
        assert bool(zf["has_lengths"].item()) is True
        if variational:
            assert "w_lv__0" in keys and "b_lv__0" in keys

    # Reload into privacy-safe LatentConnectome
    lc = LatentConnectome.load(npz_path)
    assert lc.parcs == ["006-AtlasA", "008-AtlasB"]
    assert lc.nlat == 3
    assert lc.has_lengths
    assert list(lc.region_labels("006-AtlasA")) == labels_a

    # Cross-parcellation translation A -> B
    w_b_from_a = lc.translate(w_a[:4], "006-AtlasA", "008-AtlasB")
    assert w_b_from_a.shape == (4, 8, 8)
    assert np.allclose(w_b_from_a, np.swapaxes(w_b_from_a, -1, -2))

    # Decode into configured TVB Connectivity
    z0 = lc.prior().mean
    conn = lc.decode_connectivity(z0, "006-AtlasA")
    assert isinstance(conn, Connectivity)
    assert conn.weights.shape == (6, 6)
    assert conn.tract_lengths.shape == (6, 6)
    assert list(conn.region_labels) == labels_a

    # Exact VJP parity (including fit bridge prior term)
    rng = np.random.default_rng(5)
    target_w = rng.uniform(0.1, 1.0, size=(6, 6))
    target_w = 0.5 * (target_w + target_w.T)
    np.fill_diagonal(target_w, 0.0)

    def _w_loss_and_grad(w_mat):
        diff = w_mat - target_w
        return 0.5 * float(np.sum(diff * diff)), diff

    loss0, grad_z = latent_connectome_loss_and_grad(
        lc, "006-AtlasA", z0, _w_loss_and_grad, prior_weight=0.5
    )
    assert np.isfinite(loss0)
    eps = 1e-6
    grad_fd = np.zeros_like(z0)
    for k in range(z0.size):
        zp, zm = z0.copy(), z0.copy()
        zp[k] += eps
        zm[k] -= eps
        lp_p, _ = latent_connectome_loss_and_grad(
            lc, "006-AtlasA", zp, _w_loss_and_grad, prior_weight=0.5
        )
        lp_m, _ = latent_connectome_loss_and_grad(
            lc, "006-AtlasA", zm, _w_loss_and_grad, prior_weight=0.5
        )
        grad_fd[k] = (lp_p - lp_m) / (2.0 * eps)
    assert np.allclose(grad_z, grad_fd, atol=1e-4, rtol=1e-4)


def test_crosscoder_combine_and_sweep():
    _, w_a, _, w_b = _make_synthetic_cohort(n_subj=30, seed=55)
    cc1 = CrossCoder(variational=False)
    cc1.add_view(w_a[:15], "A", normalize="center")
    cc1.add_view(w_b[:15], "B", normalize="center")
    cc1.tts = 10

    cc2 = CrossCoder(variational=False)
    cc2.add_view(w_a[15:], "A", normalize="center")
    cc2.add_view(w_b[15:], "B", normalize="center")
    cc2.tts = 10

    comb = CrossCoder.combine(cc1, cc2, shuffle=True, seed=7)
    assert comb.n_subjects == 30 and comb.tts == 20
    results, best = sweep_crosscoder(
        comb, dims=[2, 3], n_trials=2, niter_range=(40, 60), keep_best=True, seed=1
    )
    assert len(results) == 4 and best is not None
    assert len(comb.archs) == 1


# ---------------------------------------------------------------------------
# 3. LinearParameterBasis + Fit Bridge
# ---------------------------------------------------------------------------


def test_linear_parameter_basis_and_vjp(tmp_path):
    rng = np.random.default_rng(13)
    pop = rng.standard_normal((16, 12))
    sc = rng.uniform(0.0, 1.0, size=(12, 12))
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)

    b_pca = LinearParameterBasis.from_pca(pop, 4, clip_low=-3.0, clip_high=-1.5, param_name="x0")
    b_sc = LinearParameterBasis.from_sc_eigenvectors(sc, 2, laplacian=False, param_name="x0")
    b_lap = LinearParameterBasis.from_sc_eigenvectors(sc, 2, laplacian=True, param_name="x0")
    assert b_lap.basis.shape == (12, 2)

    comb = LinearParameterBasis.combine([b_pca, b_sc], include_scalar_baseline=True)
    assert comb.input_dim == 7

    path = tmp_path / "basis.npz"
    comb.save(path)
    comb2 = LinearParameterBasis.load(path)
    c0 = np.array([0.05, -0.04, 0.03, -0.02, 0.02, -0.01, -2.2])
    assert np.allclose(comb.expand(c0), comb2.expand(c0))

    # VJP check via basis_param_loss_and_grad
    target = np.full(12, -2.1)
    prior = MultivariateNormal(np.zeros(7), np.eye(7))

    def _reg_loss(p):
        d = p - target
        return 0.5 * float(np.sum(d * d)), d

    loss0, grad_c = basis_param_loss_and_grad(comb2, c0, _reg_loss, prior=prior)
    assert np.isfinite(loss0)
    eps = 1e-6
    grad_fd = np.zeros_like(c0)
    for k in range(c0.size):
        cp, cm = c0.copy(), c0.copy()
        cp[k] += eps
        cm[k] -= eps
        lp_p, _ = basis_param_loss_and_grad(comb2, cp, _reg_loss, prior=prior)
        lp_m, _ = basis_param_loss_and_grad(comb2, cm, _reg_loss, prior=prior)
        grad_fd[k] = (lp_p - lp_m) / (2.0 * eps)
    assert np.allclose(grad_c, grad_fd, atol=1e-5, rtol=1e-5)

    loo = leave_one_out_alignment(pop, 4)
    assert 0.0 <= loo["min"] <= loo["mean"] <= 1.0

    # MultivariateGaussianPrior check
    mgp = MultivariateGaussianPrior(param="z", prior=prior, weight=1.0)
    nll, g_nll, _ = mgp.nll_and_grad(c0)
    assert np.isclose(nll, -prior.log_prob(c0)[0])
    assert np.allclose(g_nll, -prior.grad_log_prob(c0))


# ---------------------------------------------------------------------------
# 4. C++ / WGSL ProjectionWeights & ProjectionLengths Sweep Parity
# ---------------------------------------------------------------------------


def _build_mpr_sim(weights: np.ndarray, lengths: np.ndarray, sim_len: float = 30.0):
    nn = weights.shape[0]
    conn = Connectivity(
        weights=weights.copy(),
        tract_lengths=lengths.copy(),
        region_labels=np.array([f"R{i}" for i in range(nn)]),
        centres=np.zeros((nn, 3)),
        speed=np.array([4.0]),
    )
    conn.configure()
    sim = simulator.Simulator(
        model=models.MontbrioPazoRoxin(eta=np.array([-4.6]), J=np.array([14.5]), Delta=np.array([0.7])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(),),
        simulation_length=sim_len,
    )
    sim.configure()
    return sim


def test_cpp_sweep_projection_weights_and_lengths_parity():
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.backend.cpp.ir_adapters import lower_classic_simulator

    ir = _cpp.ir
    rng = np.random.default_rng(101)
    nn = 6
    n_sweep = 4

    w_batch = np.zeros((n_sweep, nn, nn), dtype=np.float64)
    l_batch = np.zeros((n_sweep, nn, nn), dtype=np.float64)
    for k in range(n_sweep):
        w = rng.uniform(0.05, 1.0, size=(nn, nn))
        w = 0.5 * (w + w.T)
        np.fill_diagonal(w, 0.0)
        tl = rng.uniform(8.0, 40.0, size=(nn, nn))
        tl = 0.5 * (tl + tl.T)
        np.fill_diagonal(tl, 0.0)
        w_batch[k] = w
        l_batch[k] = tl

    # Reference: run each simulation individually with its own connectivity & tract lengths
    ref_traces = []
    for k in range(n_sweep):
        sim_k = _build_mpr_sim(w_batch[k], l_batch[k], sim_len=25.0)
        ns_k, ms_k, n_steps = lower_classic_simulator(
            sim_k, simulation_length=25.0, profile=ir.ScientificProfile.UnifiedV2
        )
        cn_k = ir.compile_network(ns_k)
        mp_k = ir.plan_monitors(cn_k, ms_k)
        cfg_k = ir.SweepConfig()
        cfg_k.n_sweep = 1
        cfg_k.n_steps = n_steps
        cfg_k.retain_traces = True
        res_k = ir.SweepRunner(cn_k, mp_k, cfg_k).run()
        _, data_k = res_k.monitor_outputs[0]
        ref_traces.append(np.asarray(data_k, dtype=np.float32))
    ref_all = np.concatenate(ref_traces, axis=0)

    # Batched sweep with union CSR + ProjectionWeights + ProjectionLengths
    base_w = np.ones((nn, nn), dtype=np.float64) - np.eye(nn)
    base_l = np.full((nn, nn), 12.0, dtype=np.float64) * (1.0 - np.eye(nn))
    sim_base = _build_mpr_sim(base_w, base_l, sim_len=25.0)
    ns, ms, n_steps = lower_classic_simulator(
        sim_base, simulation_length=25.0, profile=ir.ScientificProfile.UnifiedV2
    )
    cn = ir.compile_network(ns)
    mp = ir.plan_monitors(cn, ms)

    ovs_direct = build_cohort_connectivity_overrides(cn, w_batch, lengths_batch=l_batch)
    cfg = ir.SweepConfig()
    cfg.n_sweep = n_sweep
    cfg.n_steps = n_steps
    cfg.retain_traces = True
    cfg.overrides = ovs_direct
    res_direct = ir.SweepRunner(cn, mp, cfg).run()
    _, data_direct = res_direct.monitor_outputs[0]
    got_direct = np.asarray(data_direct, dtype=np.float32)

    assert got_direct.shape == ref_all.shape
    assert np.allclose(got_direct, ref_all, atol=1e-4, rtol=1e-4)

    # Pooled mode: reverse order via pool_indices
    pool_idx = np.array([3, 1, 0, 2], dtype=np.int32)
    ovs_pool = build_cohort_connectivity_overrides(
        cn, w_batch, lengths_batch=l_batch, pool_indices=pool_idx
    )
    cfg_p = ir.SweepConfig()
    cfg_p.n_sweep = n_sweep
    cfg_p.n_steps = n_steps
    cfg_p.retain_traces = True
    cfg_p.overrides = ovs_pool
    res_pool = ir.SweepRunner(cn, mp, cfg_p).run()
    _, data_pool = res_pool.monitor_outputs[0]
    got_pool = np.asarray(data_pool, dtype=np.float32)

    assert np.allclose(got_pool, ref_all[pool_idx], atol=1e-4, rtol=1e-4)

    # Also test WGSL GPU path (Vulkan / lavapipe / Metal / WebGPU) whenever a Vulkan/GPU device is present
    gpu_devs = [d for d in ir.available_sweep_devices() if str(d.kind).split(".")[-1] != "Cpu"]
    if gpu_devs:
        cfg_g = ir.SweepConfig()
        cfg_g.n_sweep = n_sweep
        cfg_g.n_steps = n_steps
        cfg_g.retain_traces = True
        cfg_g.overrides = ovs_direct
        cfg_g.device = gpu_devs[0].id
        cfg_g.device_explicit = True
        res_g = ir.SweepRunner(cn, mp, cfg_g).run()
        _, data_g = res_g.monitor_outputs[0]
        got_g = np.asarray(data_g, dtype=np.float32)
        assert np.allclose(got_g, ref_all, atol=1e-3, rtol=1e-3)

        # Pooled GPU parity too
        cfg_gp = ir.SweepConfig()
        cfg_gp.n_sweep = n_sweep
        cfg_gp.n_steps = n_steps
        cfg_gp.retain_traces = True
        cfg_gp.overrides = ovs_pool
        cfg_gp.device = gpu_devs[0].id
        cfg_gp.device_explicit = True
        res_gp = ir.SweepRunner(cn, mp, cfg_gp).run()
        _, data_gp = res_gp.monitor_outputs[0]
        got_gp = np.asarray(data_gp, dtype=np.float32)
        assert np.allclose(got_gp, ref_all[pool_idx], atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# 5. LatentSurrogate (tvb-max compiled surrogate)
# ---------------------------------------------------------------------------


def test_latent_surrogate_fit_vjp_inversion_and_io(tmp_path):
    rng = np.random.default_rng(77)
    n_train, n_test = 240, 40
    theta_all = rng.uniform(-1.0, 1.0, size=(n_train + n_test, 3))

    def _true_fn(th):
        return np.column_stack(
            [
                np.sin(th[:, 0]) + 0.5 * th[:, 1],
                np.cos(th[:, 1]) - 0.3 * th[:, 2],
                0.7 * th[:, 0] * th[:, 2] + 0.4 * th[:, 1],
                th[:, 0] - th[:, 2],
            ]
        )

    x_all = _true_fn(theta_all)
    surr = LatentSurrogate(hidden_dims=(32, 32), ensemble_size=2, param_names=["z0", "z1", "k"])
    surr.fit(theta_all[:n_train], x_all[:n_train], epochs=120, lr=5e-3, batch_size=32, seed=42)

    metrics = surr.evaluate(theta_all[n_train:], x_all[n_train:])
    assert metrics["r2"] > 0.90

    # Exact VJP & Jacobian check
    th0 = theta_all[n_train]
    gx = rng.standard_normal(4)
    vjp_a = surr.vjp(th0, gx)
    eps = 1e-6
    vjp_fd = np.zeros_like(th0)
    for k in range(3):
        tp, tm = th0.copy(), th0.copy()
        tp[k] += eps
        tm[k] -= eps
        vjp_fd[k] = float(np.dot(gx, surr.predict(tp) - surr.predict(tm))) / (2.0 * eps)
    assert np.allclose(vjp_a, vjp_fd, atol=1e-5, rtol=1e-5)

    jac = surr.jacobian(th0)
    assert jac.shape == (4, 3)
    assert np.allclose(gx @ jac, vjp_a, atol=1e-6)

    sens = surr.sensitivity(theta_all[n_train : n_train + 10])
    assert sens["rms_sensitivity"].shape == (3,)
    assert np.all(sens["rms_sensitivity"] > 0.0)

    # Fast point-estimate inversion
    inv = surr.fit_point_estimate(x_all[n_train], theta_init=th0 + 0.1, n_restarts=2)
    assert np.linalg.norm(inv["x_pred"] - x_all[n_train]) < 0.2

    # Save / load round-trip
    sp = tmp_path / "surrogate.npz"
    surr.save(sp)
    surr2 = LatentSurrogate.load(sp)
    p1, s1 = surr.predict(theta_all[n_train:], return_std=True)
    p2, s2 = surr2.predict(theta_all[n_train:], return_std=True)
    assert np.allclose(p1, p2, atol=1e-5)
    assert np.allclose(s1, s2, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. CAP Observation Helpers & End-to-End CAPEC Workflow
# ---------------------------------------------------------------------------


def test_observation_helpers_gain_inverse_ptp_and_homotopic():
    rng = np.random.default_rng(31)
    src = rng.standard_normal((40, 8))
    gain = rng.uniform(0.1, 1.0, size=(12, 8))

    proj_pinv = GainInverseProjection(gain, method="pinv", rcond=1e-6)
    rt = proj_pinv.roundtrip_source(src)
    assert rt.shape == src.shape
    assert np.allclose(rt, src, atol=1e-5)

    proj_nt = GainInverseProjection(gain, method="normalized_transpose")
    assert proj_nt.project_to_source(proj_nt.forward_project(src)).shape == src.shape

    ptp_raw = ptp_features(src, time_axis=0, zscore=False)
    ptp_z = ptp_features(src, time_axis=0, zscore=True)
    assert ptp_raw.shape == (8,) and np.all(ptp_raw > 0.0)
    assert abs(float(np.mean(ptp_z))) < 1e-10

    hf = homotopic_fc_features(src, left_idx=[0, 1, 2, 3], right_idx=[4, 5, 6, 7], fcd_window=6)
    assert set(hf.keys()) == {
        "fc_mean",
        "fc_std",
        "fc_homotopic_mean",
        "fc_homotopic_std",
        "fc_interh_mean",
        "fc_interh_std",
        "fcd_interh_var",
    }
    assert all(np.isfinite(v) for v in hf.values())


def test_end_to_end_cohort_amortized_ec_workflow(tmp_path):
    _, w_a, l_a, _ = _make_synthetic_cohort(n_subj=36, seed=9)
    cc = CrossCoder(variational=False)
    cc.add_view(w_a, "006-Toy", normalize="center", nonneg=True, lengths=l_a)
    cc.train(nlat=2, niter=120, tts=26, lr=5e-3, seed=42)
    lc = cc.to_latent_connectome(arch=2)

    base_conn = make_union_connectivity(lc, parc="006-Toy")
    sim = simulator.Simulator(
        model=models.MontbrioPazoRoxin(eta=np.array([-4.6]), J=np.array([14.5]), Delta=np.array([0.7])),
        connectivity=base_conn,
        coupling=coupling.Linear(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(),),
        simulation_length=25.0,
    )
    sim.configure()

    # Modality-agnostic custom feature extractor (works for ERP / CSD / BOLD / etc.)
    def _extract_summary(times, data):
        # data shape: (n_emit, n_voi, n_space, n_modes)
        r_ts = data[:, 0, :, 0]
        v_ts = data[:, 1, :, 0]
        return np.concatenate([np.var(r_ts, axis=0), np.var(v_ts, axis=0), ptp_features(r_ts)])

    dyn_prior = BoxUniform([0.08], [0.25], names=["coupling.a"])
    capec = CohortAmortizedEC(
        latent_connectome=lc,
        parc="006-Toy",
        dynamics_prior=dyn_prior,
        coupling_param="coupling.a",
        estimator="MAF",
        estimator_kwargs={"hidden_units": 16, "n_blocks": 2},
        backend="auto",
    )

    capec.fit(
        sim,
        _extract_summary,
        n_samples=32,
        simulation_length=25.0,
        burn_in_ms=5.0,
        chunk_size=16,
        seed=12,
        fit_surrogate=True,
        surrogate_kwargs={"hidden_dims": (16, 16), "epochs": 25, "batch_size": 16},
        epochs=6,
        batch_size=16,
    )
    assert capec.bank is not None and int(np.sum(capec.bank.valid_mask)) >= 20
    assert capec.surrogate is not None and capec.surrogate.is_trained

    valid_idx = np.where(capec.bank.valid_mask)[0]
    x_obs = capec.bank.features[valid_idx[0]]
    ec_res = capec.infer(x_obs, n_samples=40, seed=5)
    assert ec_res.sc_mean.shape == (6, 6)
    assert ec_res.ec_mean.shape == (6, 6)
    assert ec_res.lengths_mean is not None and ec_res.lengths_mean.shape == (6, 6)
    assert "coupling.a" in ec_res.dynamics_mean
    gm = ec_res.graph_metrics()
    assert np.isfinite(gm["ec_index"]) and gm["node_strength"].shape == (6,)
    conn_out = ec_res.to_connectivity(use_ec=True)
    assert isinstance(conn_out, Connectivity) and conn_out.weights.shape == (6, 6)

    # Save & reload native AmortizedPosterior
    post_path = tmp_path / "capec_posterior.npz"
    capec.save_posterior(post_path)
    loaded = AmortizedPosterior.from_file(post_path)
    npe_rt = NPE.from_bytes(loaded.blob_bytes, backend="auto")
    assert npe_rt.sample(x_obs, n_samples=5, seed=1).shape == (5, 3)

    # Also test SC-pool simulation bank mode (e.g. CAP-VEP style)
    pool_bank = simulate_cohort_bank(
        sim,
        dyn_prior,
        _extract_summary,
        n_samples=12,
        latent_connectome=lc,
        parc="006-Toy",
        sc_pool_size=4,
        simulation_length=20.0,
        chunk_size=6,
        seed=23,
    )
    assert pool_bank.theta.shape == (12, 1)
    assert int(np.sum(pool_bank.valid_mask)) >= 8


def test_review_edge_cases_and_guards():
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.backend.cpp.ir_adapters import lower_classic_simulator
    from tvb.simulator.fit.inference_bridge import (
        coerce_fit_priors,
        fit_params_from_prior,
    )

    ir = _cpp.ir

    # 1. Combined ProjectionLengths + ProjectionCv order independence
    nn = 4
    w0 = np.ones((nn, nn)) - np.eye(nn)
    l0 = np.full((nn, nn), 10.0) * (1.0 - np.eye(nn))
    sim = _build_mpr_sim(w0, l0, sim_len=20.0)
    ns, ms, n_steps = lower_classic_simulator(
        sim, simulation_length=20.0, profile=ir.ScientificProfile.UnifiedV2
    )
    cn = ir.compile_network(ns)
    mp = ir.plan_monitors(cn, ms)

    # Large lengths (80mm) paired with slow cv (1.0 mm/ms) -> 160 steps delay (> default H_cap)
    l_big = np.stack([l0 * 2.0, l0 * 8.0], axis=0)
    ovs_len = build_cohort_connectivity_overrides(cn, np.stack([w0, w0], axis=0), lengths_batch=l_big)
    ov_cv = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.ProjectionCv, index=0, values=np.array([4.0, 1.0], dtype=np.float32)
    )
    # Order A: Lengths before Cv; Order B: Cv before Lengths -> must produce identical traces
    cfg_a = ir.SweepConfig()
    cfg_a.n_sweep = 2
    cfg_a.n_steps = n_steps
    cfg_a.retain_traces = True
    cfg_a.overrides = list(ovs_len) + [ov_cv]
    _, tr_a = ir.SweepRunner(cn, mp, cfg_a).run().monitor_outputs[0]

    cfg_b = ir.SweepConfig()
    cfg_b.n_sweep = 2
    cfg_b.n_steps = n_steps
    cfg_b.retain_traces = True
    cfg_b.overrides = [ov_cv] + list(ovs_len)
    _, tr_b = ir.SweepRunner(cn, mp, cfg_b).run().monitor_outputs[0]
    assert np.allclose(tr_a, tr_b, atol=1e-6)

    # 2. pool_indices rejected on non-projection override targets
    bad_pool = ir.SweepOverrideSpec(
        target=ir.OverrideTarget.CouplingScale,
        index=0,
        values=np.array([1.0, 1.0], dtype=np.float32),
        pool_indices=np.array([0, 1], dtype=np.int32),
    )
    cfg_bad = ir.SweepConfig()
    cfg_bad.n_sweep = 2
    cfg_bad.n_steps = 5
    cfg_bad.overrides = [bad_pool]
    with pytest.raises(ValueError, match="pool_indices"):
        ir.SweepRunner(cn, mp, cfg_bad)

    # 3. Shape mismatch rejected in build_cohort_connectivity_overrides
    with pytest.raises(ValueError, match="incompatible"):
        build_cohort_connectivity_overrides(cn, np.ones((2, nn + 1, nn + 1)))

    # 4. Negative values rejected in CrossCoder logit normalization
    cc_bad = CrossCoder(variational=False)
    with pytest.raises(ValueError, match="non-negative"):
        cc_bad.add_view(-np.ones((6, nn, nn)), "bad", normalize="logit")

    # 5. Surrogate constrained MAP inversion in unconstrained prior coordinates
    rng = np.random.default_rng(5)
    prior_bounded = ProductPrior([BoxUniform([0.2], [0.8], names=["a"]), HalfNormal(0.5, loc=0.5, name="b")])
    th = prior_bounded.sample(120, seed=5)
    y = np.column_stack([th[:, 0] ** 2 + th[:, 1], th[:, 0] - 0.5 * th[:, 1]])
    surr = LatentSurrogate(hidden_dims=(24, 24)).fit(th, y, epochs=80, lr=5e-3, seed=5)
    inv = surr.fit_point_estimate(y[0], prior=prior_bounded, obs_std=0.05, n_restarts=2, seed=1)
    assert inv["success"]
    assert bool(prior_bounded.in_support(inv["theta"], strict=True))
    assert np.linalg.norm(inv["x_pred"] - y[0]) < 0.15

    # 6. fit_params_from_prior with HalfNormal + GaussianMixture and coerce_fit_priors with MVN
    p1d = ProductPrior([HalfNormal(0.5, loc=0.5, name="K"), GaussianMixture([0.7, 0.3], [-2.3, -2.7], [0.2, 0.3], name="mu")])
    fps, fprs = fit_params_from_prior(p1d)
    assert len(fps) == 2 and len(fprs) == 2
    mvn = MultivariateNormal([0.0, 0.0], np.eye(2), names=["z0", "z1"])
    coerced = coerce_fit_priors([mvn])
    assert len(coerced) == 1 and isinstance(coerced[0], MultivariateGaussianPrior)
    with pytest.raises(ValueError, match="MultivariateGaussianPrior"):
        fit_params_from_prior(ProductPrior([mvn, BoxUniform([0.0], [1.0], names=["k"])]))
