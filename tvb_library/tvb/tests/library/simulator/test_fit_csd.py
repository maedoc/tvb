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

"""Comprehensive tests for differentiable whole-brain DCM-CSD fitting."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tvb.mne.connectome import LatentConnectome
from tvb.simulator import models
from tvb.simulator.backend.cpp.ir_adapters import pack_model_params
from tvb.simulator.fit import (
    AdamWOptimizer,
    CSDFitProblem,
    FitParameter,
    GaussianPrior,
    LaplaceEvidenceResult,
    LinearizedMoments,
    RegularizedHorseshoePrior,
    ScipyOptimizer,
    analytical_sensor_csd,
    csd_to_coherence,
    csd_to_psd,
    laplace_evidence,
)


def _make_toy_connectome(n_nodes: int = 4, seed: int = 7):
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.15, 0.85, (n_nodes, n_nodes))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    W /= W.max()
    L = rng.uniform(25.0, 90.0, (n_nodes, n_nodes))
    L = 0.5 * (L + L.T)
    np.fill_diagonal(L, 0.0)
    return W, L


def _make_synthetic_latent_connectome(n_nodes: int = 4, nlat: int = 2, seed: int = 13) -> LatentConnectome:
    rng = np.random.default_rng(seed)
    n_edges = n_nodes * (n_nodes - 1) // 2
    # Orthogonal zero-mean spatial patterns so latent_z is identifiable alongside coupling.a
    raw = rng.normal(0.0, 1.0, (nlat, n_edges))
    raw -= raw.mean(axis=1, keepdims=True)
    q_mat, _ = np.linalg.qr(raw.T)
    w_dec = 0.45 * q_mat.T
    w_enc = np.linalg.pinv(w_dec)
    b_dec = np.zeros(n_edges)
    b_enc = np.zeros(nlat)
    mean = np.full(n_edges, 0.55)
    std = np.full(n_edges, 0.5)
    A = rng.normal(0.0, 0.25, (nlat, nlat))
    prior_cov = A @ A.T + 0.6 * np.eye(nlat)
    prior_mean = rng.normal(0.0, 0.1, (nlat,))
    return LatentConnectome(
        format_version="1.0",
        parcs=["toy"],
        nlat=nlat,
        mode="deterministic",
        norm="zscore",
        nonneg=True,
        has_lengths=False,
        prior_mean=prior_mean,
        prior_cov=prior_cov,
        atlas_params=[
            {
                "w_enc": w_enc,
                "b_enc": b_enc,
                "w_dec": w_dec,
                "b_dec": b_dec,
                "mean": mean,
                "std": std,
            }
        ],
    )


def _finite_diff_grad(problem: CSDFitProblem, z: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    g_fd = np.zeros_like(z, dtype=np.float64)
    for i in range(z.size):
        h = eps * max(1.0, abs(float(z[i])))
        zp = z.copy()
        zm = z.copy()
        zp[i] += h
        zm[i] -= h
        lp = problem.evaluate(zp, compute_grad=False).loss
        lm = problem.evaluate(zm, compute_grad=False).loss
        g_fd[i] = (lp - lm) / (2.0 * h)
    return g_fd


def _assert_grad_close(g_ana: np.ndarray, g_fd: np.ndarray, rtol: float = 1e-4, atol: float = 1e-6):
    np.testing.assert_allclose(g_ana, g_fd, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy / zero-MNE dependency & consistency with LinearizedMoments
# ---------------------------------------------------------------------------


def test_fit_csd_has_zero_mne_dependency():
    code = (
        "import sys; sys.modules['mne'] = None; "
        "import tvb.simulator.fit.csd as c; "
        "assert hasattr(c, 'CSDFitProblem') and hasattr(c, 'analytical_sensor_csd'); "
        "assert sys.modules['mne'] is None"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_analytical_sensor_csd_matches_linearized_moments_and_helpers():
    W, L = _make_toy_connectome(4, seed=3)
    freqs = np.linspace(2.0, 35.0, 12)
    rww = models.ReducedWongWang()
    rww.configure()
    p = pack_model_params(rww, n_nodes=4).astype(np.float64)
    x0 = np.full((1, 4, 1), 0.1)
    xs, ok = LinearizedMoments.find_fixed_point(
        "ReducedWongWang", x0, p, weights=W, cvar_idx=0, coupling_a=0.06
    )
    assert ok
    A0, Ac = LinearizedMoments.network_jacobian(
        "ReducedWongWang", xs, p, W, cvar_idx=0, coupling_a=0.06
    )
    Q = 0.05 * np.eye(4)
    speed = 5.0

    # Undelayed match
    psd_ref = LinearizedMoments.analytical_psd(A0, Q, freqs, Ac_full=Ac, n_nodes=4)
    csd = analytical_sensor_csd(
        freqs, model=rww, weights=W, coupling_a=0.06, noise_cov=Q
    )
    assert csd.shape == (12, 4, 4)
    assert np.allclose(csd, np.conj(np.swapaxes(csd, -1, -2)), atol=1e-13)
    np.testing.assert_allclose(csd_to_psd(csd), psd_ref, rtol=1e-9, atol=1e-12)

    # Delayed match
    edges = []
    for j in range(4):
        for k in range(4):
            if Ac[j, k] != 0.0:
                edges.append((j, k, float(Ac[j, k]), float(L[j, k] / speed)))
    psd_del_ref = LinearizedMoments.analytical_psd(
        A0, Q, freqs, A_delayed_edges=edges, n_nodes=4
    )
    csd_del = analytical_sensor_csd(
        freqs,
        model=rww,
        weights=W,
        tract_lengths=L,
        speed=speed,
        coupling_a=0.06,
        noise_cov=Q,
    )
    np.testing.assert_allclose(csd_to_psd(csd_del), psd_del_ref, rtol=1e-9, atol=1e-12)

    # Coherence bounds and PSD positivity
    coh = csd_to_coherence(csd_del)
    coh2 = csd_to_coherence(csd_del, squared=True)
    cohy = csd_to_coherence(csd_del, complex_coherency=True)
    assert coh.shape == (12, 4, 4)
    np.testing.assert_allclose(np.diagonal(coh, axis1=-2, axis2=-1), 1.0, atol=1e-12)
    assert np.all((coh >= 0.0) & (coh <= 1.0 + 1e-12))
    np.testing.assert_allclose(coh2, coh ** 2, atol=1e-12)
    np.testing.assert_allclose(np.abs(cohy), coh, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Finite-difference gradient verification across 4 distinct neural masses
# ---------------------------------------------------------------------------


def test_gradients_jansen_rit_pyramidal_psp_and_all_param_types():
    W, L = _make_toy_connectome(3, seed=11)
    rng = np.random.default_rng(11)
    gain = rng.normal(0.0, 1.0, (4, 3))
    freqs = np.linspace(3.0, 30.0, 10)

    # Stable alpha-focus regime for JansenRit (mu=0.06, pyramidal readout y1 - y2)
    jr_true = models.JansenRit(mu=np.array([0.06]))
    jr_true.configure()
    target = analytical_sensor_csd(
        freqs,
        model=jr_true,
        weights=W,
        tract_lengths=L,
        speed=4.5,
        coupling_a=0.002,
        gain=gain,
        obs_weights={1: 1.0, 2: -1.0},
        obs_scale=1.2,
        inn_sigma=0.6,
        inn_alpha=0.4,
        noise_svars=[4],
        obs_sigma=0.25,
        obs_alpha=0.2,
    )

    jr_init = models.JansenRit(mu=np.array([0.05]))
    jr_init.configure()
    params = [
        FitParameter("model.mu", initial=0.055, bounds=(0.01, 0.095)),
        FitParameter("model.A", per_node=True, initial=np.array([3.1, 3.25, 3.4]), bounds=(2.0, 4.5)),
        FitParameter("coupling.a", initial=0.0015, bounds=(1e-4, 0.01)),
        FitParameter("cv", initial=3.8, bounds=(1.0, 15.0)),
        FitParameter("noise.inn_sigma", initial=0.5, positive=True),
        FitParameter("noise.inn_alpha", initial=0.25, bounds=(-1.0, 3.0)),
        FitParameter("noise.obs_sigma", initial=0.3, positive=True),
        FitParameter("noise.obs_alpha", initial=0.1, bounds=(-1.0, 3.0)),
        FitParameter("obs.scale", initial=1.0, positive=True),
    ]

    for loss_kind in ("csd_mse", "log_csd_mse", "whittle_nll"):
        prob = CSDFitProblem(
            jr_init,
            weights=W,
            tract_lengths=L,
            speed=3.8,
            freqs_hz=freqs,
            target_csd=target,
            params=params,
            gain=gain,
            obs_weights={1: 1.0, 2: -1.0},
            noise_svars=[4],
            loss=loss_kind,
            n_eff=2.5,
        )
        z0 = prob.initial_z()
        ev = prob.evaluate(z0, compute_grad=True)
        g_fd = _finite_diff_grad(prob, z0, eps=1e-6)
        assert np.all(np.isfinite(ev.grad_z))
        assert np.linalg.norm(ev.grad_z) > 1e-6
        _assert_grad_close(ev.grad_z, g_fd, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("loss_kind", ["csd_mse", "log_csd_mse", "log_psd_mse", "whittle_nll"])
def test_gradients_reduced_wong_wang_all_losses_and_weights_latent(loss_kind):
    lc = _make_synthetic_latent_connectome(n_nodes=4, nlat=2, seed=21)
    _, L = _make_toy_connectome(4, seed=21)
    rng = np.random.default_rng(21)
    gain = rng.normal(0.0, 0.8, (5, 4))
    freqs = np.linspace(1.0, 25.0, 9)

    xi_true = np.array([0.4, -0.3])
    W_true = lc.decode_weights(lc.whitened_to_latent(xi_true), "toy")
    rww_true = models.ReducedWongWang(I_o=np.array([0.31]))
    rww_true.configure()
    target_3d = analytical_sensor_csd(
        freqs,
        model=rww_true,
        weights=W_true,
        tract_lengths=L,
        speed=5.5,
        coupling_a=0.14,
        gain=gain,
        inn_sigma=0.8,
        inn_alpha=0.5,
        obs_sigma=0.2,
        obs_alpha=0.3,
    )
    target = csd_to_psd(target_3d) if loss_kind == "log_psd_mse" else target_3d

    rww_init = models.ReducedWongWang(I_o=np.array([0.30]))
    rww_init.configure()
    params = [
        FitParameter("model.I_o", per_node=True, initial=np.array([0.29, 0.30, 0.305, 0.315]), bounds=(0.15, 0.45)),
        FitParameter("model.w", initial=0.62, bounds=(0.3, 0.9)),
        FitParameter("coupling.a", initial=0.11, bounds=(0.01, 0.5)),
        FitParameter("cv", initial=4.2, bounds=(1.0, 20.0)),
        FitParameter("latent_z", initial=np.array([0.1, -0.1])),
        FitParameter("weights", weight_mode="additive"),
        FitParameter("noise.inn_sigma", initial=0.7, positive=True),
        FitParameter("noise.obs_sigma", initial=0.25, positive=True),
    ]
    priors = [
        GaussianPrior("latent_z", mean=0.0, std=1.0),
        RegularizedHorseshoePrior("weights", mode="joint", scale_0=0.2),
    ]
    prob = CSDFitProblem(
        rww_init,
        tract_lengths=L,
        speed=4.2,
        freqs_hz=freqs,
        target_csd=target,
        params=params,
        priors=priors,
        gain=gain,
        latent_connectome=lc,
        parc="toy",
        loss=loss_kind,
        n_eff=3.0,
    )
    z0 = prob.initial_z()
    # Perturb weights slightly away from 0 to exercise non-zero gradient & horseshoe aux
    w_sl = prob.layout.slot_by_path["weights"]
    z0[w_sl.z_start : w_sl.z_stop] = rng.normal(0.0, 0.02, w_sl.z_stop - w_sl.z_start)
    ev = prob.evaluate(z0, compute_grad=True)
    g_fd = _finite_diff_grad(prob, z0, eps=1e-6)
    _assert_grad_close(ev.grad_z, g_fd, rtol=1e-4, atol=1e-5)


def test_gradients_generic2d_oscillator_delayed_and_multiplicative_weights():
    W, L = _make_toy_connectome(4, seed=31)
    rng = np.random.default_rng(31)
    gain = rng.normal(0.0, 1.0, (3, 4))
    freqs = np.linspace(2.0, 32.0, 12)

    g2d_true = models.Generic2dOscillator(
        a=np.array([-0.5]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    g2d_true.configure()
    target = analytical_sensor_csd(
        freqs,
        model=g2d_true,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        coupling_a=0.06,
        gain=gain,
        inn_sigma=0.9,
        inn_alpha=0.3,
        obs_sigma=0.2,
    )

    params = [
        FitParameter("model.a", initial=-0.6, bounds=(-2.0, -0.1)),
        FitParameter("model.b", per_node=True, initial=np.array([-9.5, -10.2, -10.5, -9.8]), bounds=(-20.0, -2.0)),
        FitParameter("coupling.a", initial=0.04, bounds=(0.005, 0.3)),
        FitParameter("cv", initial=4.0, bounds=(1.0, 20.0)),
        FitParameter("weights", weight_mode="multiplicative"),
        FitParameter("noise.inn_sigma", initial=0.75, positive=True),
        FitParameter("noise.inn_alpha", initial=0.1, bounds=(-1.0, 3.0)),
        FitParameter("noise.obs_sigma", initial=0.25, positive=True),
    ]
    prob = CSDFitProblem(
        g2d_true,
        weights=W,
        tract_lengths=L,
        speed=4.0,
        freqs_hz=freqs,
        target_csd=target,
        params=params,
        priors=[RegularizedHorseshoePrior("weights", mode="collapsed", tau=0.2)],
        gain=gain,
        loss="whittle_nll",
        n_eff=2.0,
    )
    z0 = prob.initial_z()
    w_sl = prob.layout.slot_by_path["weights"]
    z0[w_sl.z_start : w_sl.z_stop] = rng.normal(0.0, 0.05, w_sl.z_stop - w_sl.z_start)
    ev = prob.evaluate(z0, compute_grad=True)
    g_fd = _finite_diff_grad(prob, z0, eps=1e-6)
    _assert_grad_close(ev.grad_z, g_fd, rtol=1e-4, atol=1e-5)


def test_gradients_montbrio_pazo_roxin():
    W, L = _make_toy_connectome(3, seed=41)
    rng = np.random.default_rng(41)
    gain = rng.normal(0.0, 1.0, (4, 3))
    freqs = np.linspace(1.0, 35.0, 10)

    mpr = models.MontbrioPazoRoxin(
        eta=np.array([-5.0]),
        Delta=np.array([1.0]),
        J=np.array([15.0]),
        tau=np.array([1.0]),
        cr=np.array([1.0]),
        cv=np.array([0.2]),
    )
    mpr.configure()
    target = analytical_sensor_csd(
        freqs,
        model=mpr,
        weights=W,
        tract_lengths=L,
        speed=6.0,
        coupling_a=0.25,
        gain=gain,
        obs_svar=0,
        inn_sigma=0.7,
        obs_sigma=0.15,
    )

    params = [
        FitParameter("model.eta", initial=-4.6, bounds=(-8.0, -2.5)),
        FitParameter("model.J", initial=14.2, bounds=(8.0, 20.0)),
        FitParameter("coupling.a", initial=0.18, bounds=(0.01, 1.0)),
        FitParameter("cv", initial=4.5, bounds=(1.0, 20.0)),
        FitParameter("noise.inn_sigma", initial=0.55, positive=True),
        FitParameter("noise.obs_sigma", initial=0.2, positive=True),
    ]
    for loss_kind in ("csd_mse", "whittle_nll"):
        prob = CSDFitProblem(
            mpr,
            weights=W,
            tract_lengths=L,
            speed=4.5,
            freqs_hz=freqs,
            target_csd=target,
            params=params,
            gain=gain,
            obs_svar=0,
            loss=loss_kind,
            n_eff=2.0,
        )
        z0 = prob.initial_z()
        ev = prob.evaluate(z0, compute_grad=True)
        g_fd = _finite_diff_grad(prob, z0, eps=1e-6)
        _assert_grad_close(ev.grad_z, g_fd, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. End-to-end parameter recovery with ScipyOptimizer & AdamWOptimizer
# ---------------------------------------------------------------------------


def test_end_to_end_parameter_recovery_scipy_and_adamw():
    lc = _make_synthetic_latent_connectome(n_nodes=4, nlat=2, seed=55)
    _, L = _make_toy_connectome(4, seed=55)
    rng = np.random.default_rng(55)
    freqs = np.linspace(2.0, 28.0, 24)

    # True generative parameters on Generic2dOscillator (clear alpha-band resonance + strong delay phase)
    xi_true = np.array([0.7, -0.5])
    W_true = lc.decode_weights(lc.whitened_to_latent(xi_true), "toy")
    a_true = -0.55
    ca_true = 0.22
    cv_true = 4.5

    g2d_true = models.Generic2dOscillator(
        a=np.array([a_true]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    g2d_true.configure()
    S_clean = analytical_sensor_csd(
        freqs,
        model=g2d_true,
        weights=W_true,
        tract_lengths=L,
        speed=cv_true,
        coupling_a=ca_true,
        inn_sigma=4.0,
        obs_sigma=0.005,
    )
    # Add realistic Hermitian Wishart finite-sample noise (n_samples=2000)
    n_samples = 2000
    S_noisy = np.empty_like(S_clean)
    for fi in range(freqs.size):
        chol = np.linalg.cholesky(S_clean[fi])
        z_c = (
            rng.standard_normal((4, n_samples)) + 1j * rng.standard_normal((4, n_samples))
        ) / np.sqrt(2.0)
        Y = chol @ z_c
        S_noisy[fi] = (Y @ Y.conj().T) / n_samples

    params = [
        FitParameter("model.a", initial=-0.95, bounds=(-2.0, -0.1)),
        FitParameter("coupling.a", initial=0.08, bounds=(0.005, 0.45)),
        FitParameter("cv", initial=3.0, bounds=(1.5, 15.0)),
        FitParameter("latent_z", initial=np.zeros(2)),
    ]
    prob = CSDFitProblem(
        g2d_true,
        tract_lengths=L,
        speed=3.0,
        freqs_hz=freqs,
        target_csd=S_noisy,
        params=params,
        priors=[GaussianPrior("latent_z", mean=0.0, std=2.0)],
        latent_connectome=lc,
        parc="toy",
        inn_sigma=4.0,
        obs_sigma=0.005,
        loss="whittle_nll",
        n_eff=float(n_samples),
    )

    assert len(prob.bounds_z()) == prob.dim
    assert "latent_z" in prob.available_params()
    assert "cv" in prob.available_params()

    opt = ScipyOptimizer("L-BFGS-B", maxiter=100, ftol=1e-13, gtol=1e-8)
    res = opt.run(prob)
    assert res.success or res.loss < prob.evaluate(prob.initial_z(), compute_grad=False).loss
    assert abs(float(res.params["model.a"][0]) - a_true) < 0.05
    assert abs(float(res.params["coupling.a"][0]) - ca_true) < 0.02
    assert abs(float(res.params["cv"][0]) - cv_true) < 0.5
    np.testing.assert_allclose(res.params["latent_z"], xi_true, atol=0.35)
    W_rec = lc.decode_weights(lc.whitened_to_latent(res.params["latent_z"]), "toy")
    np.testing.assert_allclose(W_rec, W_true, atol=0.08)

    # Verify predict() shape & AdamWOptimizer compatibility (including lr_multipliers)
    f_pred, S_pred = prob.predict(res.z)
    assert f_pred.shape == freqs.shape
    assert S_pred.shape == S_noisy.shape
    adam = AdamWOptimizer(lr=5e-2, lr_multipliers={"cv": 0.5})
    res_adam = adam.run(prob, n_steps=15)
    assert res_adam.loss < prob.evaluate(prob.initial_z(), compute_grad=False).loss


# ---------------------------------------------------------------------------
# 4. Bayesian Model Comparison (Laplace Free Energy & BIC)
# ---------------------------------------------------------------------------


def test_laplace_evidence_and_bic_select_true_generative_model():
    W, L = _make_toy_connectome(3, seed=77)
    rng = np.random.default_rng(77)
    freqs = np.linspace(2.0, 30.0, 22)

    # True data generated by oscillatory 2D Generic2dOscillator (~10 Hz damped resonance)
    g2d_true = models.Generic2dOscillator(
        a=np.array([-0.45]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    g2d_true.configure()
    S_clean = analytical_sensor_csd(
        freqs,
        model=g2d_true,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        coupling_a=0.10,
        inn_sigma=4.0,
        obs_sigma=0.005,
    )
    # Mild Wishart sample noise (n_eff=60)
    n_eff = 60
    S_obs = np.empty_like(S_clean)
    for fi in range(freqs.size):
        chol = np.linalg.cholesky(S_clean[fi])
        z_c = (rng.standard_normal((3, n_eff)) + 1j * rng.standard_normal((3, n_eff))) / np.sqrt(2.0)
        Y = chol @ z_c
        S_obs[fi] = (Y @ Y.conj().T) / n_eff

    # Candidate Model 1: True generative model (Generic2dOscillator)
    prob_g2d = CSDFitProblem(
        g2d_true,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        freqs_hz=freqs,
        target_csd=S_obs,
        params=[
            FitParameter("model.a", initial=-0.8, bounds=(-2.0, -0.05)),
            FitParameter("coupling.a", initial=0.05, bounds=(0.001, 0.3)),
            FitParameter("noise.inn_sigma", initial=2.5, positive=True),
            FitParameter("noise.obs_sigma", initial=0.02, positive=True),
        ],
        priors=[
            GaussianPrior("model.a", mean=-0.5, std=1.0),
            GaussianPrior("coupling.a", mean=0.1, std=0.2),
        ],
        loss="whittle_nll",
        n_eff=float(n_eff),
    )

    # Candidate Model 2: Competing 1D first-order low-pass model (ReducedWongWang)
    rww = models.ReducedWongWang(I_o=np.array([0.30]))
    rww.configure()
    prob_rww = CSDFitProblem(
        rww,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        freqs_hz=freqs,
        target_csd=S_obs,
        params=[
            FitParameter("model.I_o", initial=0.30, bounds=(0.1, 0.5)),
            FitParameter("coupling.a", initial=0.05, bounds=(0.001, 0.5)),
            FitParameter("noise.inn_sigma", initial=2.5, positive=True),
            FitParameter("noise.obs_sigma", initial=0.02, positive=True),
        ],
        priors=[
            GaussianPrior("model.I_o", mean=0.30, std=0.5),
            GaussianPrior("coupling.a", mean=0.1, std=0.3),
        ],
        loss="whittle_nll",
        n_eff=float(n_eff),
    )

    opt = ScipyOptimizer("L-BFGS-B", maxiter=80)
    res_g2d = opt.run(prob_g2d)
    res_rww = opt.run(prob_rww)

    ev_g2d = laplace_evidence(res_g2d, prob_g2d)
    ev_rww = prob_rww.laplace_evidence(res_rww)

    assert isinstance(ev_g2d, LaplaceEvidenceResult)
    assert ev_g2d["log_evidence"] == ev_g2d.log_evidence
    assert "bic" in ev_g2d and "aic" in ev_g2d
    assert ev_g2d.posterior_cov.shape == (4, 4)
    np.testing.assert_allclose(ev_g2d.posterior_cov, ev_g2d.posterior_cov.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(ev_g2d.posterior_cov) > 0.0)
    assert np.all(np.isfinite(ev_g2d.posterior_std)) and np.all(ev_g2d.posterior_std > 0.0)
    assert np.all(np.isfinite(ev_g2d.posterior_std_theta)) and np.all(ev_g2d.posterior_std_theta > 0.0)

    # True generative oscillatory model must decisively beat the 1D low-pass model
    assert ev_g2d.log_evidence > ev_rww.log_evidence + 10.0
    assert ev_g2d.bic < ev_rww.bic - 20.0
    assert ev_g2d.aic < ev_rww.aic - 20.0


def test_unstable_equilibrium_returns_finite_penalty():
    W, L = _make_toy_connectome(3, seed=91)
    freqs = np.linspace(2.0, 20.0, 6)
    # Generic2dOscillator with a > 0 (positive trace -> unstable focus!)
    g2d = models.Generic2dOscillator(
        a=np.array([-0.5]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    g2d.configure()
    target = analytical_sensor_csd(freqs, model=g2d, weights=W, coupling_a=0.05)
    prob = CSDFitProblem(
        g2d,
        weights=W,
        freqs_hz=freqs,
        target_csd=target,
        params=[FitParameter("model.a", initial=-0.5)],
        loss="csd_mse",
    )
    ev_unstable = prob.evaluate(np.array([5.0]), compute_grad=True)
    assert np.isfinite(ev_unstable.loss) and ev_unstable.loss >= 1e6
    assert np.all(np.isfinite(ev_unstable.grad_z))


def test_laplace_evidence_log_z_zero_bijector_invariance_and_matrix_vjp():
    from tvb.simulator.fit.params import Bijector, Identity, Log, SigmoidBox

    W, _ = _make_toy_connectome(2, seed=101)
    freqs = np.linspace(5.0, 15.0, 4)
    rww = models.ReducedWongWang(I_o=np.array([0.30]))
    rww.configure()
    target = analytical_sensor_csd(freqs, model=rww, weights=W, coupling_a=0.1)

    mu = 0.45
    sigma = 0.08
    # n_eff=0.0 gives exact zero data_loss/nll so the posterior equals the normalized Gaussian prior -> log Z == 0
    for bijector in (Identity(), Log(), SigmoidBox(0.05, 1.5)):
        prob = CSDFitProblem(
            rww,
            weights=W,
            freqs_hz=freqs,
            target_csd=target,
            params=[FitParameter("coupling.a", initial=mu, bijector=bijector)],
            priors=[GaussianPrior("coupling.a", mean=mu, std=sigma, weight=1.0)],
            loss="whittle_nll",
            n_eff=0.0,
        )
        z_map = prob.initial_z()
        ev = laplace_evidence(z_map, prob, step=1e-4, ridge=1e-12)
        assert abs(ev.log_evidence) < 1e-5, f"{bijector}: log_evidence={ev.log_evidence}"
        np.testing.assert_allclose(ev.posterior_std_theta, [sigma], rtol=1e-4, atol=1e-6)

    # Non-diagonal matrix-VJP bijector: theta = A @ z (tests slogdet(J) and full J @ Cov @ J^T)
    class _LinearMixBijector(Bijector):
        has_matrix_vjp: bool = True

        def __init__(self, mat: np.ndarray):
            self.A = np.asarray(mat, dtype=np.float64)
            self.A_inv = np.linalg.inv(self.A)

        def forward_and_jac(self, z: np.ndarray):
            zf = np.asarray(z, dtype=np.float64).ravel()
            return self.A @ zf, self.A.copy()

        def inverse(self, theta: np.ndarray):
            return self.A_inv @ np.asarray(theta, dtype=np.float64).ravel()

        def vjp(self, theta: np.ndarray, grad_theta: np.ndarray):
            return self.A.T @ np.asarray(grad_theta, dtype=np.float64).ravel()

    A_mix = np.array([[1.2, 0.7], [-0.5, 0.9]], dtype=np.float64)
    mu_vec = np.array([0.30, 0.32])
    sig_vec = np.array([0.04, 0.07])
    prob_mat = CSDFitProblem(
        rww,
        weights=W,
        coupling_a=0.1,
        freqs_hz=freqs,
        target_csd=target,
        params=[
            FitParameter(
                "model.I_o",
                per_node=True,
                initial=mu_vec,
                bijector=_LinearMixBijector(A_mix),
            )
        ],
        priors=[GaussianPrior("model.I_o", mean=mu_vec, std=sig_vec, weight=1.0)],
        loss="whittle_nll",
        n_eff=0.0,
    )
    z_mat = prob_mat.initial_z()
    ev_mat = laplace_evidence(z_mat, prob_mat, step=1e-4, ridge=1e-12)
    assert abs(ev_mat.log_evidence) < 1e-5
    np.testing.assert_allclose(ev_mat.posterior_std_theta, sig_vec, rtol=1e-4, atol=1e-6)


def test_laplace_evidence_frozen_and_zero_weight_priors_and_warm_start():
    from tvb.simulator.fit.csd import _gaussian_prior_log_norm

    W, _ = _make_toy_connectome(2, seed=102)
    freqs = np.linspace(5.0, 15.0, 4)
    rww = models.ReducedWongWang(I_o=np.array([0.30]))
    rww.configure()
    target = analytical_sensor_csd(freqs, model=rww, weights=W, coupling_a=0.1)

    prob = CSDFitProblem(
        rww,
        weights=W,
        freqs_hz=freqs,
        target_csd=target,
        params=[
            FitParameter("coupling.a", initial=0.15, positive=True),
            FitParameter("model.I_o", initial=0.30, bounds=(0.1, 0.5)),
            FitParameter("noise.inn_sigma", initial=0.8, positive=True),
        ],
        priors=[
            GaussianPrior("coupling.a", mean=0.15, std=0.05, weight=1.0),
            GaussianPrior("model.I_o", mean=0.30, std=0.04, weight=1.0),
            GaussianPrior("noise.inn_sigma", mean=0.8, std=0.2, weight=0.0),
        ],
        loss="whittle_nll",
        n_eff=0.0,
    )
    # Freeze model.I_o and noise.inn_sigma (weight=0 prior should also be skipped)
    prob.freeze(["model.I_o", "noise.inn_sigma"])
    # Only coupling.a (index 0) is active with weight=1.0 -> log Z == 0!
    ev = laplace_evidence(prob.initial_z(), prob, step=1e-4, ridge=1e-12)
    assert ev.n_params == 1
    assert abs(ev.log_evidence) < 1e-5

    # Explicitly verify weight=0 prior contributes 0.0 to _gaussian_prior_log_norm
    prob.unfreeze()
    prob.freeze(["coupling.a", "model.I_o"])
    assert _gaussian_prior_log_norm(prob) == 0.0

    # Warm-start snapshot: laplace_evidence preserves _last_x_star, and warm_start=False / reset work
    prob_ws = CSDFitProblem(
        rww,
        weights=W,
        freqs_hz=freqs,
        target_csd=target,
        params=[FitParameter("coupling.a", initial=0.12, positive=True)],
        loss="csd_mse",
        warm_start=True,
    )
    z0 = prob_ws.initial_z()
    prob_ws.evaluate(z0, compute_grad=False)
    assert prob_ws._last_x_star is not None
    saved = prob_ws._last_x_star.copy()
    _ = laplace_evidence(z0, prob_ws, step=1e-4)
    np.testing.assert_array_equal(prob_ws._last_x_star, saved)
    prob_ws.reset_warm_start()
    assert prob_ws._last_x_star is None

    prob_nows = CSDFitProblem(
        rww,
        weights=W,
        freqs_hz=freqs,
        target_csd=target,
        params=[FitParameter("coupling.a", initial=0.12, positive=True)],
        loss="csd_mse",
        warm_start=False,
    )
    prob_nows.evaluate(prob_nows.initial_z(), compute_grad=True)
    assert prob_nows._last_x_star is None


def test_csd_single_channel_coupling_b_grad_and_latent_region_mismatch():
    W, L = _make_toy_connectome(3, seed=103)
    freqs = np.linspace(2.0, 22.0, 8)
    rww = models.ReducedWongWang(I_o=np.array([0.30]))
    rww.configure()
    # Single channel (C=1) observation gain
    gain_1ch = np.array([[0.6, -0.4, 0.8]], dtype=np.float64)
    target_3d = analytical_sensor_csd(
        freqs,
        model=rww,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        coupling_a=0.10,
        coupling_b=0.05,
        gain=gain_1ch,
        inn_sigma=0.7,
        obs_sigma=0.15,
    )
    assert target_3d.shape == (8, 1, 1)

    for loss_kind in ("csd_mse", "log_csd_mse", "log_psd_mse", "whittle_nll"):
        tgt = csd_to_psd(target_3d) if loss_kind == "log_psd_mse" else target_3d
        prob = CSDFitProblem(
            rww,
            weights=W,
            tract_lengths=L,
            speed=4.2,
            freqs_hz=freqs,
            target_csd=tgt,
            params=[
                FitParameter("coupling.a", initial=0.08, bounds=(0.01, 0.4)),
                FitParameter("coupling.b", initial=0.02, bounds=(-0.2, 0.2)),
                FitParameter("noise.inn_sigma", initial=0.6, positive=True),
            ],
            gain=gain_1ch,
            loss=loss_kind,
            n_eff=2.0,
        )
        z0 = prob.initial_z()
        ev = prob.evaluate(z0, compute_grad=True)
        g_fd = _finite_diff_grad(prob, z0, eps=1e-6)
        assert np.all(np.isfinite(ev.grad_z))
        assert abs(ev.grad_z[1]) > 1e-8  # coupling.b has non-trivial IFT gradient
        _assert_grad_close(ev.grad_z, g_fd, rtol=1e-4, atol=1e-5)

    # Eager validation: latent_connectome with 4 regions vs 3-node weights must fail in __init__
    lc_4 = _make_synthetic_latent_connectome(n_nodes=4, nlat=2, seed=104)
    with pytest.raises(ValueError, match="regions"):
        CSDFitProblem(
            rww,
            weights=W,
            freqs_hz=freqs,
            target_csd=target_3d,
            gain=gain_1ch,
            latent_connectome=lc_4,
            parc="toy",
            params=[FitParameter("latent_z", initial=np.zeros(2))],
        )


def test_csd_blas_thread_guard_invoked_and_fallback(monkeypatch):
    import contextlib
    from tvb.simulator.fit import csd as csd_mod

    calls = []

    @contextlib.contextmanager
    def _fake_limits(limits=None):
        calls.append(limits)
        yield

    monkeypatch.setattr(csd_mod, "_threadpool_limits", _fake_limits)

    W, L = _make_toy_connectome(3, seed=105)
    freqs = np.linspace(4.0, 16.0, 5)
    rww = models.ReducedWongWang(I_o=np.array([0.30]))
    rww.configure()

    S = analytical_sensor_csd(freqs, model=rww, weights=W, tract_lengths=L, speed=5.0)
    assert S.shape == (5, 3, 3)
    assert 1 in calls

    calls.clear()
    prob = CSDFitProblem(
        rww,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        freqs_hz=freqs,
        target_csd=S,
        params=[FitParameter("coupling.a", initial=0.1, bounds=(0.01, 0.5))],
        loss="csd_mse",
    )
    ev = prob.evaluate(prob.initial_z(), compute_grad=True)
    assert np.isfinite(ev.loss)
    assert 1 in calls

    # Fallback when threadpoolctl is unavailable
    monkeypatch.setattr(csd_mod, "_threadpool_limits", None)
    with csd_mod._blas_thread_guard(1):
        S_fb = analytical_sensor_csd(freqs, model=rww, weights=W, tract_lengths=L, speed=5.0)
    np.testing.assert_allclose(S_fb, S, atol=1e-12)
