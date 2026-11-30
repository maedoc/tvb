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

"""Canonical Ahead-of-Time (AOT) Pseudospectral Stefanescu-Jirsa pilot models.

Defines six concrete, importable :class:`PseudospectralReducedBase` subclasses
covering the two reference use cases:

1. Heterogeneous cortical columns based on :class:`JansenRit`:
   - :class:`SJ3_JansenRit_Mu` (3-mode Gauss-Hermite over ``mu``)
   - :class:`SJ5_JansenRit_Mu` (5-mode Gauss-Hermite over ``mu``)
   - :class:`SJ9_JansenRit_AB` (3x3 tensor ``lognormal_mean`` over ``A, B``)
   - :class:`SJ7_JansenRit_MuAB` (7-mode unscented over ``mu, A, B``)

2. Heterogeneous extracellular potassium buffering based on :class:`KIonEx`:
   - :class:`SJ3_KIonEx_KBath` (3-mode ``Beta(3, 3)`` / ``Jacobi(2, 2)`` over ``K_bath``)
   - :class:`SJ5_KIonEx_KBath` (5-mode ``Beta(3, 3)`` / ``Jacobi(2, 2)`` over ``K_bath``)

All six classes declare standard expression-driven TVB metadata
(``dfun_mode = "combined"``, ``state_variable_dfuns``, ``dfun_intermediates``,
``dfun_helpers``, ``derived_matrix_names``, ``derived_matrix_ops``) so they
can be discovered and compiled AOT by ``dfungen`` in Phase 3 without runtime
compilation.
"""

from __future__ import annotations

from tvb.simulator.models.jansen_rit import JansenRit
from tvb.simulator.models.k_ion_exchange import KIonEx
from tvb.simulator.models.pseudospectral_sj import create_pseudospectral_model
from tvb.simulator.models.sj_quadrature import (
    DistParamSpec,
    LocalCouplingSpec,
    PseudospectralSJSpec,
)

# Validated biophysical initial condition (x, V, n, DKi, Kg) for KIonEx
# ensuring strictly positive Nernst concentrations (Ki=128, Ko=11.3, Nai=18, Nao=132).
KIONEX_REFERENCE_IC = (0.3, -55.0, 0.4, -2.0, 0.5)

# Reference sub-threshold K_bath center & half-width for partial seizure
# recruitment demos/tests (homogeneous KIonEx seizure onset at default eta=0
# is K_bath* ~ 6.6 mM).
KIONEX_RECRUITMENT_KBATH_MU = 6.3
KIONEX_RECRUITMENT_KBATH_SIGMA = 2.0


_JR_LOCAL_COUPLING = (
    LocalCouplingSpec(
        gain_param="K_local",
        mean_ops=(("y0_mean", "y0"),),
        mode="replace_var",
        target="y0",
        expr="(1.0 - K_local) * y0_{m} + K_local * y0_mean_{m}",
        gain_default=0.5,
        gain_lo=0.0,
        gain_hi=1.0,
        target_intermediates=("sigm_y0_1", "sigm_y0_3"),
    ),
)

_KIONEX_LOCAL_COUPLINGS = (
    LocalCouplingSpec(
        gain_param="K_syn",
        mean_ops=(("x_mean", "x"),),
        mode="replace_var",
        target="x",
        expr="(1.0 - K_syn) * x_{m} + K_syn * x_mean_{m}",
        gain_default=0.4,
        gain_lo=0.0,
        gain_hi=1.0,
        target_intermediates=("r",),
    ),
    LocalCouplingSpec(
        gain_param="K_diff",
        mean_ops=(("DKi_mean", "DKi"), ("Kg_mean", "Kg")),
        mode="additive_rhs",
        target="Kg",
        expr="K_diff * (-beta * (DKi_mean_{m} - DKi_{m}) + (Kg_mean_{m} - Kg_{m}))",
        gain_default=0.002,
        gain_lo=0.0,
        gain_hi=0.5,
    ),
)

_KIONEX_BOUNDARY_OVERRIDES = {
    "DKi": (-45.0, 15.5),
    "n": (0.0, 1.0),
}

_KIONEX_RANGE_OVERRIDES = {
    "DKi": (-4.0, 0.0),
    "Kg": (0.0, 5.0),
}


SJ3_JansenRit_Mu = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=JansenRit,
        class_name="SJ3_JansenRit_Mu",
        dist_params=(
            DistParamSpec(
                name="mu",
                family="gaussian",
                n_points=3,
                default_mu=0.22,
                default_sigma=0.06,
            ),
        ),
        multi_param_rule="tensor",
        local_couplings=_JR_LOCAL_COUPLING,
        inner_precision="float32",
        noise_correlation="shared",
    ),
    module=__name__,
)

SJ5_JansenRit_Mu = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=JansenRit,
        class_name="SJ5_JansenRit_Mu",
        dist_params=(
            DistParamSpec(
                name="mu",
                family="gaussian",
                n_points=5,
                default_mu=0.22,
                default_sigma=0.06,
            ),
        ),
        multi_param_rule="tensor",
        local_couplings=_JR_LOCAL_COUPLING,
        inner_precision="float32",
        noise_correlation="shared",
    ),
    module=__name__,
)

SJ9_JansenRit_AB = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=JansenRit,
        class_name="SJ9_JansenRit_AB",
        dist_params=(
            DistParamSpec(
                name="A",
                family="lognormal_mean",
                n_points=3,
                default_mu=3.25,
                default_sigma=0.15,
            ),
            DistParamSpec(
                name="B",
                family="lognormal_mean",
                n_points=3,
                default_mu=22.0,
                default_sigma=0.15,
            ),
        ),
        multi_param_rule="tensor",
        local_couplings=_JR_LOCAL_COUPLING,
        inner_precision="float32",
        noise_correlation="shared",
    ),
    module=__name__,
)

SJ7_JansenRit_MuAB = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=JansenRit,
        class_name="SJ7_JansenRit_MuAB",
        dist_params=(
            DistParamSpec(
                name="mu",
                family="gaussian",
                default_mu=0.22,
                default_sigma=0.06,
            ),
            DistParamSpec(
                name="A",
                family="lognormal_mean",
                default_mu=3.25,
                default_sigma=0.15,
            ),
            DistParamSpec(
                name="B",
                family="lognormal_mean",
                default_mu=22.0,
                default_sigma=0.15,
            ),
        ),
        multi_param_rule="unscented",
        unscented_kappa=1.0,
        local_couplings=_JR_LOCAL_COUPLING,
        inner_precision="float32",
        noise_correlation="shared",
    ),
    module=__name__,
)

SJ3_KIonEx_KBath = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=KIonEx,
        class_name="SJ3_KIonEx_KBath",
        dist_params=(
            DistParamSpec.from_beta(
                name="K_bath",
                a=3.0,
                b=3.0,
                n_points=3,
                default_mu=5.5,
                default_sigma=0.5,
            ),
        ),
        multi_param_rule="tensor",
        local_couplings=_KIONEX_LOCAL_COUPLINGS,
        inner_precision="float64",
        noise_correlation="shared",
        safe_math=True,
        boundary_overrides=_KIONEX_BOUNDARY_OVERRIDES,
        range_overrides=_KIONEX_RANGE_OVERRIDES,
    ),
    module=__name__,
)

SJ5_KIonEx_KBath = create_pseudospectral_model(
    PseudospectralSJSpec(
        base_cls=KIonEx,
        class_name="SJ5_KIonEx_KBath",
        dist_params=(
            DistParamSpec.from_beta(
                name="K_bath",
                a=3.0,
                b=3.0,
                n_points=5,
                default_mu=5.5,
                default_sigma=0.5,
            ),
        ),
        multi_param_rule="tensor",
        local_couplings=_KIONEX_LOCAL_COUPLINGS,
        inner_precision="float64",
        noise_correlation="shared",
        safe_math=True,
        boundary_overrides=_KIONEX_BOUNDARY_OVERRIDES,
        range_overrides=_KIONEX_RANGE_OVERRIDES,
    ),
    module=__name__,
)

__all__ = [
    "KIONEX_REFERENCE_IC",
    "KIONEX_RECRUITMENT_KBATH_MU",
    "KIONEX_RECRUITMENT_KBATH_SIGMA",
    "SJ3_JansenRit_Mu",
    "SJ5_JansenRit_Mu",
    "SJ9_JansenRit_AB",
    "SJ7_JansenRit_MuAB",
    "SJ3_KIonEx_KBath",
    "SJ5_KIonEx_KBath",
]
