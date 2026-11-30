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

"""Tier 1 verification tests for Pseudospectral Stefanescu-Jirsa quadrature rules."""

import math

import numpy as np
import pytest
from scipy.stats import beta as stats_beta
from scipy.stats import norm as stats_norm

from tvb.simulator.models.jansen_rit import JansenRit
from tvb.simulator.models.k_ion_exchange import KIonEx
from tvb.simulator.models.sj_quadrature import (
    DistParamSpec,
    LocalCouplingSpec,
    PseudospectralSJSpec,
    build_lognormal_norm_intermediates,
    build_quadrature,
    jacobi_mean_shift,
)


def _eval_norm_intermediates(inters, sigma_val: float) -> float:
    ns = {"exp": np.exp, "sigma": float(sigma_val)}
    for name, expr in inters:
        ns[name] = float(eval(expr, {"__builtins__": {}}, ns))
    return ns[inters[-1][0]]


class TestQuadratureNormalizationAndPositivity:
    @pytest.mark.parametrize("M", range(2, 10))
    def test_gauss_hermite_normalization_and_moments(self, M):
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name=f"SJ{M}_JR_Mu_Test",
            dist_params=(DistParamSpec("mu", family="gaussian", n_points=M),),
        )
        Z, W = build_quadrature(spec)
        assert Z.dtype == np.float64 and W.dtype == np.float64
        assert Z.shape == (M, 1) and W.shape == (M,)
        assert np.all(W > 0.0)
        assert abs(float(W.sum()) - 1.0) < 1e-14

        z = Z[:, 0]
        assert np.allclose(z, -z[::-1], atol=0.0, rtol=0.0)
        assert np.allclose(W, W[::-1], atol=0.0, rtol=0.0)
        for k in range(2 * M):
            terms = W * (z ** k)
            quad_m = math.fsum(terms)
            exact_m = float(stats_norm.moment(k))
            scale = max(1.0, float(np.sum(np.abs(terms))))
            assert np.isclose(quad_m, exact_m, rtol=1e-12, atol=1e-12 * scale), (
                M,
                k,
                quad_m,
                exact_m,
            )

    @pytest.mark.parametrize("M", range(2, 10))
    @pytest.mark.parametrize("alpha,beta_p", [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (1.0, 3.0)])
    def test_gauss_jacobi_normalization_and_zero_mean(self, M, alpha, beta_p):
        spec = PseudospectralSJSpec(
            base_cls=KIonEx,
            class_name=f"SJ{M}_KI_Test",
            dist_params=(
                DistParamSpec(
                    "K_bath", family="jacobi", n_points=M, alpha=alpha, beta=beta_p
                ),
            ),
        )
        Z, W = build_quadrature(spec)
        assert Z.shape == (M, 1) and W.shape == (M,)
        assert np.all(W > 0.0)
        assert abs(float(W.sum()) - 1.0) < 1e-14
        # Mean-centered Jacobi nodes preserve exact distributional mean E[theta] == p_mu
        assert abs(float(np.sum(W * Z[:, 0]))) < 1e-14

    def test_from_beta_asymmetric_moments_and_mean_invariance(self):
        """Verify Beta(2.5, 4.0) <-> Jacobi(alpha=3.0, beta=1.5) exact moments."""
        a, b = 2.5, 4.0
        dp = DistParamSpec.from_beta("K_bath", a=a, b=b, n_points=4)
        assert dp.family == "jacobi"
        assert dp.alpha == pytest.approx(b - 1.0)
        assert dp.beta == pytest.approx(a - 1.0)

        spec = PseudospectralSJSpec(
            base_cls=KIonEx,
            class_name="SJ4_KI_BetaAsym",
            dist_params=(dp,),
        )
        Z, W = build_quadrature(spec)
        z = Z[:, 0]

        # Sweeping p_sigma never drifts E[theta] away from p_mu
        for p_mu, p_sigma in [(7.5, 0.0), (7.5, 1.0), (7.5, 2.5)]:
            theta = p_mu + p_sigma * z
            assert abs(float(np.sum(W * theta)) - p_mu) < 1e-14

        # Recover underlying unit-interval u_m in (0, 1) and check Beta(a, b) moments 1..7
        shift = jacobi_mean_shift(dp.alpha, dp.beta)
        z_raw = z + shift
        assert np.all((z_raw > -1.0) & (z_raw < 1.0))
        u = 0.5 * (z_raw + 1.0)
        for k in range(1, 8):
            quad_m = float(np.sum(W * (u ** k)))
            exact_m = float(stats_beta(a, b).moment(k))
            assert np.isclose(quad_m, exact_m, atol=1e-12), (k, quad_m, exact_m)

    def test_tensor_product_3x3_mixed_families(self):
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="SJ9_JR_Mixed",
            dist_params=(
                DistParamSpec("mu", family="gaussian", n_points=3),
                DistParamSpec("A", family="lognormal_mean", n_points=3),
            ),
            multi_param_rule="tensor",
        )
        Z, W = build_quadrature(spec)
        assert Z.shape == (9, 2) and W.shape == (9,)
        assert np.all(W > 0.0)
        assert abs(float(W.sum()) - 1.0) < 1e-14
        # Cross-moment E[Z_0^2 Z_1^2] = 1 * 1 = 1
        assert np.isclose(np.sum(W * (Z[:, 0] ** 2) * (Z[:, 1] ** 2)), 1.0, atol=1e-13)

    @pytest.mark.parametrize("P", [2, 3, 4, 5])
    def test_unscented_cubature_weights_and_degree3_moments(self, P):
        param_pool = ("mu", "A", "B", "a", "b")
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name=f"SJ_U{P}_JR",
            dist_params=tuple(
                DistParamSpec(p, family="gaussian") for p in param_pool[:P]
            ),
            multi_param_rule="unscented",
            unscented_kappa=1.0,
        )
        Z, W = build_quadrature(spec)
        assert Z.shape == (2 * P + 1, P)
        assert W.shape == (2 * P + 1,)
        assert np.all(W > 0.0)
        assert abs(float(W.sum()) - 1.0) < 1e-14

        if P == 3:
            for i in range(4):
                for j in range(4 - i):
                    for k in range(4 - i - j):
                        m_u = float(
                            np.sum(W * (Z[:, 0] ** i) * (Z[:, 1] ** j) * (Z[:, 2] ** k))
                        )
                        m_ex = float(
                            stats_norm.moment(i)
                            * stats_norm.moment(j)
                            * stats_norm.moment(k)
                        )
                        assert np.isclose(m_u, m_ex, atol=1e-13)

    def test_cholesky_correlation_reproduces_covariance(self):
        rho_01, rho_02, rho_12 = 0.6, -0.3, 0.25
        corr = np.array(
            [
                [1.0, rho_01, rho_02],
                [rho_01, 1.0, rho_12],
                [rho_02, rho_12, 1.0],
            ],
            dtype=np.float64,
        )
        L = np.linalg.cholesky(corr)
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="SJ7_JR_Corr",
            dist_params=(
                DistParamSpec("mu", family="gaussian"),
                DistParamSpec("A", family="lognormal_mean"),
                DistParamSpec("B", family="lognormal_mean"),
            ),
            multi_param_rule="unscented",
            unscented_kappa=1.0,
            cholesky_corr=L,
        )
        # Frozen dataclass equality works cleanly even when constructed with ndarray
        spec2 = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="SJ7_JR_Corr",
            dist_params=spec.dist_params,
            multi_param_rule="unscented",
            unscented_kappa=1.0,
            cholesky_corr=L.copy(),
        )
        assert spec == spec2

        Z, W = build_quadrature(spec)
        cov = (Z.T * W) @ Z
        assert np.allclose(cov, corr, atol=1e-13)


class TestSelfNormalizedLognormalMean:
    @pytest.mark.parametrize("sigma", [0.0, 0.05, 0.25, 0.8])
    def test_hermite_and_unscented_exact_mean_and_exp_folding(self, sigma):
        p_mu = 3.25
        # 1D Hermite M=3
        spec_h = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="SJ3_A",
            dist_params=(DistParamSpec("A", family="lognormal_mean", n_points=3),),
        )
        Z_h, W_h = build_quadrature(spec_h)
        inters_h = build_lognormal_norm_intermediates(W_h, Z_h[:, 0], "A", "sigma")
        # Only 1 exp() call needed for symmetric M=3 Hermite
        assert sum(expr.count("exp(") for _, expr in inters_h) == 1
        assert all("float64" not in expr for _, expr in inters_h)

        z_norm_h = _eval_norm_intermediates(inters_h, sigma)
        z_norm_naive = float(np.sum(W_h * np.exp(sigma * Z_h[:, 0])))
        assert abs(z_norm_h - z_norm_naive) < 1e-14
        theta_h = p_mu * np.exp(sigma * Z_h[:, 0]) / z_norm_h
        assert np.all(theta_h > 0.0)
        assert abs(float(np.sum(W_h * theta_h)) - p_mu) < 1e-14

        # 3D Unscented P=3 (M=7)
        spec_u = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="SJ7_MuAB",
            dist_params=(
                DistParamSpec("mu", family="gaussian"),
                DistParamSpec("A", family="lognormal_mean"),
                DistParamSpec("B", family="lognormal_mean"),
            ),
            multi_param_rule="unscented",
            unscented_kappa=1.0,
        )
        Z_u, W_u = build_quadrature(spec_u)
        inters_u = build_lognormal_norm_intermediates(W_u, Z_u[:, 1], "A", "sigma")
        # 5 zero nodes + 1 symmetric ±2 pair -> only 1 exp() call!
        assert sum(expr.count("exp(") for _, expr in inters_u) == 1

        z_norm_u = _eval_norm_intermediates(inters_u, sigma)
        theta_u = p_mu * np.exp(sigma * Z_u[:, 1]) / z_norm_u
        assert np.all(theta_u > 0.0)
        assert abs(float(np.sum(W_u * theta_u)) - p_mu) < 1e-14


class TestValidationGuardrails:
    def test_rejects_unscented_with_jacobi(self):
        spec = PseudospectralSJSpec(
            base_cls=KIonEx,
            class_name="Bad_UJ",
            dist_params=(
                DistParamSpec("K_bath", family="jacobi"),
                DistParamSpec("eta", family="gaussian"),
            ),
            multi_param_rule="unscented",
        )
        with pytest.raises(ValueError, match="Unscented cubature"):
            build_quadrature(spec)

    def test_rejects_cholesky_with_jacobi_even_on_tensor(self):
        L = np.linalg.cholesky(np.array([[1.0, 0.5], [0.5, 1.0]]))
        spec = PseudospectralSJSpec(
            base_cls=KIonEx,
            class_name="Bad_CholJ",
            dist_params=(
                DistParamSpec("K_bath", family="jacobi", n_points=3),
                DistParamSpec("eta", family="gaussian", n_points=3),
            ),
            multi_param_rule="tensor",
            cholesky_corr=L,
        )
        with pytest.raises(ValueError, match="cholesky_corr.*jacobi"):
            build_quadrature(spec)

    def test_rejects_nonpositive_kappa(self):
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="Bad_Kappa",
            dist_params=(
                DistParamSpec("mu", family="gaussian"),
                DistParamSpec("A", family="lognormal_mean"),
            ),
            multi_param_rule="unscented",
            unscented_kappa=0.0,
        )
        with pytest.raises(ValueError, match="unscented_kappa"):
            build_quadrature(spec)

    def test_rejects_unknown_base_param(self):
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="Bad_Param",
            dist_params=(DistParamSpec("not_a_param", family="gaussian"),),
        )
        with pytest.raises(ValueError, match="not in JansenRit.parameter_names"):
            build_quadrature(spec)

    def test_rejects_parameter_name_collision(self):
        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="Bad_Collide",
            dist_params=(
                DistParamSpec("mu", family="gaussian", mu_param="A"),
            ),
        )
        with pytest.raises(ValueError, match="collides"):
            build_quadrature(spec)

    def test_rejects_gain_param_collision_and_bad_beta_shapes(self):
        with pytest.raises(ValueError, match="Beta shape parameters"):
            DistParamSpec.from_beta("K_bath", a=0.0, b=2.0)

        spec = PseudospectralSJSpec(
            base_cls=JansenRit,
            class_name="Bad_Gain",
            dist_params=(DistParamSpec("mu", family="gaussian"),),
            local_couplings=(
                LocalCouplingSpec(
                    gain_param="y0",
                    mean_ops=(("y0_mean", "y0"),),
                    mode="replace_var",
                    target="y0",
                    expr="y0",
                ),
            ),
        )
        with pytest.raises(ValueError, match="collides"):
            build_quadrature(spec)
