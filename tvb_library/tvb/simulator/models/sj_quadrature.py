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

"""Standardized quadrature rules and specifications for Pseudospectral
Stefanescu-Jirsa (SJ) mode decomposition.

All quadrature nodes ``Z`` and normalized probability weights ``W`` depend
only on the distribution family and mode count ``M``—never on runtime
hyperparameters (``*_mu``, ``*_sigma``, local mode-coupling gains).  This
scale-location separation allows canonical SJ model subclasses to be lowered
ahead-of-time into expression-driven C++ kernels while keeping distribution
parameters sweepable at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
from typing import Mapping

import numpy as np
from scipy.special import roots_hermitenorm, roots_jacobi

SUPPORTED_FAMILIES = ("gaussian", "lognormal", "lognormal_mean", "jacobi")
SUPPORTED_MULTI_PARAM_RULES = ("tensor", "unscented")
SUPPORTED_LOCAL_COUPLING_MODES = (
    "replace_var",
    "additive_rhs",
    "additive_coupling",
)
SUPPORTED_INNER_PRECISIONS = ("float32", "float64")
SUPPORTED_NOISE_CORRELATIONS = ("shared", "independent")


def _cls_attr_default(cls, name: str, default=None):
    """Read class attribute *name*, unwrapping neotraits ``.default`` if present."""
    val = getattr(cls, name, default)
    if val is not None and hasattr(val, "default"):
        val = val.default
    return default if val is None else val


def jacobi_mean_shift(alpha: float, beta: float) -> float:
    """Return ``E[z_raw]`` on ``[-1, 1]`` for weight ``(1 - z)^alpha (1 + z)^beta``.

    Under the unit-interval map ``u = (z_raw + 1) / 2 ~ Beta(a = beta + 1, b = alpha + 1)``,
    ``E[u] = a / (a + b)`` so ``E[z_raw] = 2 * E[u] - 1 = (beta - alpha) / (alpha + beta + 2)``.
    Subtracting this shift yields zero-mean latent nodes ``z = z_raw - shift`` so
    that ``theta_m = p_mu + p_sigma * z_m`` preserves ``sum_m w_m theta_m == p_mu``
    over a compact support of total width ``2 * p_sigma``.  When ``alpha == beta``,
    the shift is identically ``0.0``.
    """
    return float((beta - alpha) / (alpha + beta + 2.0))


@dataclass(frozen=True)
class DistParamSpec:
    """Distribution specification for a single heterogeneous model parameter.

    Parameters
    ----------
    name : str
        Name of the parameter on ``base_cls`` (must be in ``base_cls.parameter_names``).
    family : {"gaussian", "lognormal", "lognormal_mean", "jacobi"}
        Standardized quadrature family:
        - ``"gaussian"``: Probabilists' Gauss-Hermite, ``theta_m = p_mu + p_sigma * z_m``.
        - ``"lognormal"``: Median/log-space Gauss-Hermite, ``theta_m = exp(p_mu + p_sigma * z_m)``.
        - ``"lognormal_mean"``: Self-normalized positive Gauss-Hermite preserving
          ``sum_m w_m theta_m == p_mu`` to machine precision.
        - ``"jacobi"``: Mean-centered compact-support Gauss-Jacobi on total width
          ``2 * p_sigma``, preserving ``sum_m w_m theta_m == p_mu`` for both symmetric
          and asymmetric Beta distributions.
    n_points : int, default 3
        Quadrature order along this axis (>= 2; ignored when ``multi_param_rule == "unscented"``).
    alpha : float, default 2.0
        Jacobi exponent on ``(1 - z)`` (for ``Beta(a, b)``, ``alpha = b - 1``).
    beta : float, default 2.0
        Jacobi exponent on ``(1 + z)`` (for ``Beta(a, b)``, ``beta = a - 1``).
    mu_param : str, optional
        Generated location/mean parameter name; defaults to ``f"{name}_mu"``.
    sigma_param : str, optional
        Generated dispersion/half-width parameter name; defaults to ``f"{name}_sigma"``.
    default_mu : float, optional
        Default value for ``mu_param``.  When omitted, inherited from ``base_cls``
        (``np.log(default)`` for ``family == "lognormal"``).
    default_sigma : float, default 0.0
        Default value for ``sigma_param`` (must be >= 0).
    """

    name: str
    family: str = "gaussian"
    n_points: int = 3
    alpha: float = 2.0
    beta: float = 2.0
    mu_param: str | None = None
    sigma_param: str | None = None
    default_mu: float | None = None
    default_sigma: float = 0.0

    @property
    def resolved_mu_param(self) -> str:
        return self.mu_param if self.mu_param is not None else f"{self.name}_mu"

    @property
    def resolved_sigma_param(self) -> str:
        return self.sigma_param if self.sigma_param is not None else f"{self.name}_sigma"

    @staticmethod
    def from_beta(
        name: str,
        a: float,
        b: float,
        n_points: int = 3,
        **kwargs,
    ) -> "DistParamSpec":
        """Construct a bounded ``jacobi`` spec matching ``Beta(a, b)``.

        Because ``scipy.special.roots_jacobi(M, alpha, beta)`` integrates against
        ``(1 - z)^alpha * (1 + z)^beta`` on ``[-1, 1]``, mapping ``u = (z + 1) / 2``
        produces ``u^beta * (1 - u)^alpha``, which is ``Beta(a = beta + 1, b = alpha + 1)``.
        Therefore ``alpha = b - 1`` and ``beta = a - 1``.
        """
        if a <= 0.0 or b <= 0.0:
            raise ValueError(
                f"Beta shape parameters must be > 0; got a={a}, b={b}"
            )
        return DistParamSpec(
            name=name,
            family="jacobi",
            n_points=n_points,
            alpha=float(b - 1.0),
            beta=float(a - 1.0),
            **kwargs,
        )


@dataclass(frozen=True)
class LocalCouplingSpec:
    """Specification for intra-node cross-mode coupling in a pseudospectral SJ model.

    Parameters
    ----------
    gain_param : str
        Name of the scalar/spatial gain parameter (e.g. ``"K_local"``, ``"K_syn"``, ``"K_diff"``).
    mean_ops : tuple of (op_name, source_svar)
        Quadrature-weighted mode averages computed via ``derived_matrix_ops`` using ``SJ_W_MAT``.
    mode : {"replace_var", "additive_rhs", "additive_coupling"}
        How ``expr`` is wired into the base model's symbolic equations:
        - ``"replace_var"``: introduces an effective intermediate ``_sj_eff_<target> = expr``
          and AST-substitutes ``target`` in base ``dfun_intermediates`` (or only those named
          in ``target_intermediates`` when provided).
        - ``"additive_rhs"``: appends ``+ (expr)`` to ``state_variable_dfuns[target]``
          (parenthesizing the base expression so Python ternary precedence is preserved).
        - ``"additive_coupling"``: adds ``expr`` to coupling term ``target`` before
          subsequent intermediates and ``state_variable_dfuns``.
    target : str
        Target state variable name (for ``replace_var`` / ``additive_rhs``) or coupling
        term name (for ``additive_coupling``).
    expr : str
        Symbolic expression using ``gain_param``, ``mean_ops`` names, and state variables.
    gain_default : float, default 0.0
        Default value for ``gain_param``.
    gain_lo : float, default 0.0
        Lower domain bound for ``gain_param``.
    gain_hi : float, default 1.0
        Upper domain bound for ``gain_param``.
    target_intermediates : tuple of str, optional
        For ``mode == "replace_var"``, restricts substitution to these named base
        ``dfun_intermediates``.  When ``None``, substitutes across all base intermediates
        and validates that at least one replacement occurs.
    """

    gain_param: str
    mean_ops: tuple[tuple[str, str], ...]
    mode: str
    target: str
    expr: str
    gain_default: float = 0.0
    gain_lo: float = 0.0
    gain_hi: float = 1.0
    target_intermediates: tuple[str, ...] | None = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "mean_ops",
            tuple((str(op), str(sv)) for op, sv in self.mean_ops),
        )
        if self.target_intermediates is not None:
            object.__setattr__(
                self,
                "target_intermediates",
                tuple(str(t) for t in self.target_intermediates),
            )


@dataclass(frozen=True)
class PseudospectralSJSpec:
    """Declarative specification for synthesizing a Pseudospectral SJ Model subclass."""

    base_cls: type
    class_name: str
    dist_params: tuple[DistParamSpec, ...]
    multi_param_rule: str = "tensor"
    unscented_kappa: float = 1.0
    cholesky_corr: tuple[tuple[float, ...], ...] | np.ndarray | None = None
    local_couplings: tuple[LocalCouplingSpec, ...] = ()
    inner_precision: str = "float32"
    noise_correlation: str = "shared"
    safe_math: bool = False
    boundary_overrides: Mapping[str, tuple[float | None, float | None]] = field(
        default_factory=dict
    )
    range_overrides: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "dist_params", tuple(self.dist_params))
        object.__setattr__(self, "local_couplings", tuple(self.local_couplings))
        if self.cholesky_corr is not None:
            arr = np.asarray(self.cholesky_corr, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(
                    f"cholesky_corr must be a 2D matrix; got shape {arr.shape}"
                )
            rows = tuple(tuple(float(v) for v in row) for row in arr)
            object.__setattr__(self, "cholesky_corr", rows)
        object.__setattr__(
            self,
            "boundary_overrides",
            dict(self.boundary_overrides),
        )
        object.__setattr__(
            self,
            "range_overrides",
            dict(self.range_overrides),
        )


def validate_spec(spec: PseudospectralSJSpec) -> None:
    """Strictly validate a :class:`PseudospectralSJSpec` before quadrature or codegen."""
    if not isinstance(spec.class_name, str) or not spec.class_name.isidentifier():
        raise ValueError(f"Invalid class_name {spec.class_name!r}")

    if len(spec.dist_params) < 1:
        raise ValueError("PseudospectralSJSpec requires at least one DistParamSpec")

    if spec.multi_param_rule not in SUPPORTED_MULTI_PARAM_RULES:
        raise ValueError(
            f"Unsupported multi_param_rule {spec.multi_param_rule!r}; "
            f"expected one of {SUPPORTED_MULTI_PARAM_RULES}"
        )

    if spec.inner_precision not in SUPPORTED_INNER_PRECISIONS:
        raise ValueError(
            f"Unsupported inner_precision {spec.inner_precision!r}; "
            f"expected one of {SUPPORTED_INNER_PRECISIONS}"
        )

    if spec.noise_correlation not in SUPPORTED_NOISE_CORRELATIONS:
        raise ValueError(
            f"Unsupported noise_correlation {spec.noise_correlation!r}; "
            f"expected one of {SUPPORTED_NOISE_CORRELATIONS}"
        )

    base_params = [str(p) for p in _cls_attr_default(spec.base_cls, "parameter_names", ())]
    base_svars = [str(s) for s in _cls_attr_default(spec.base_cls, "state_variables", ())]
    base_cvars = [str(c) for c in _cls_attr_default(spec.base_cls, "coupling_terms", ())]
    base_consts = dict(_cls_attr_default(spec.base_cls, "dfun_constants", {}) or {})
    base_svd = dict(_cls_attr_default(spec.base_cls, "state_variable_dfuns", {}) or {})
    if not base_svd:
        raise ValueError(
            f"Base model {spec.base_cls.__name__!r} does not declare state_variable_dfuns"
        )

    dist_names = set()
    generated_names = set()
    for idx, dp in enumerate(spec.dist_params):
        if dp.family not in SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported distribution family {dp.family!r} for {dp.name!r}; "
                f"expected one of {SUPPORTED_FAMILIES}"
            )
        if dp.name not in base_params:
            raise ValueError(
                f"Distributed parameter {dp.name!r} is not in "
                f"{spec.base_cls.__name__}.parameter_names ({base_params})"
            )
        if dp.name in dist_names:
            raise ValueError(f"Duplicate distributed parameter {dp.name!r}")
        dist_names.add(dp.name)

        if spec.multi_param_rule == "tensor" and int(dp.n_points) < 2:
            raise ValueError(
                f"n_points must be >= 2 for tensor quadrature; "
                f"got {dp.n_points} for {dp.name!r}"
            )
        if dp.family == "jacobi":
            if dp.alpha <= -1.0 or dp.beta <= -1.0:
                raise ValueError(
                    f"Jacobi parameters must satisfy alpha > -1 and beta > -1; "
                    f"got alpha={dp.alpha}, beta={dp.beta} for {dp.name!r}"
                )
        if dp.default_sigma < 0.0:
            raise ValueError(
                f"default_sigma must be >= 0; got {dp.default_sigma} for {dp.name!r}"
            )

        mu_p = dp.resolved_mu_param
        sig_p = dp.resolved_sigma_param
        for pname in (mu_p, sig_p):
            if not pname.isidentifier():
                raise ValueError(f"Invalid generated parameter identifier {pname!r}")
            if pname in generated_names:
                raise ValueError(f"Parameter name collision on {pname!r}")
            generated_names.add(pname)

    P = len(spec.dist_params)
    if spec.multi_param_rule == "unscented":
        if P < 2:
            raise ValueError(
                "multi_param_rule='unscented' requires len(dist_params) >= 2"
            )
        if any(dp.family == "jacobi" for dp in spec.dist_params):
            raise ValueError(
                "Unscented cubature assumes Gaussian latent coordinates and cannot "
                "be combined with bounded 'jacobi' marginals; use multi_param_rule='tensor'."
            )
        if spec.unscented_kappa <= 0.0:
            raise ValueError(
                f"unscented_kappa must be > 0 so all weights stay positive; "
                f"got {spec.unscented_kappa}"
            )

    if spec.cholesky_corr is not None:
        if any(dp.family == "jacobi" for dp in spec.dist_params):
            raise ValueError(
                "cholesky_corr assumes Gaussian latent coordinates and cannot "
                "be combined with bounded 'jacobi' marginals."
            )
        L = np.asarray(spec.cholesky_corr, dtype=np.float64)
        if L.shape != (P, P):
            raise ValueError(
                f"cholesky_corr must have shape ({P}, {P}); got {L.shape}"
            )
        if not np.all(np.isfinite(L)):
            raise ValueError("cholesky_corr contains non-finite values")
        if not np.allclose(np.triu(L, 1), 0.0, atol=1e-12):
            raise ValueError("cholesky_corr must be lower-triangular")
        if not np.all(np.diag(L) > 0.0):
            raise ValueError("cholesky_corr must have strictly positive diagonal entries")
        row_norms = np.sum(L * L, axis=1)
        if not np.allclose(row_norms, 1.0, atol=1e-12):
            raise ValueError(
                f"cholesky_corr rows must have unit norm (diag(L L^T) == 1); "
                f"got diag(L L^T) = {row_norms.tolist()}"
            )

    retained_base_params = set(base_params) - dist_names
    reserved = (
        retained_base_params
        | dist_names
        | set(base_svars)
        | set(base_cvars)
        | set(base_consts)
        | {"SJ_W_MAT"}
        | {f"SJ_Z_{i}" for i in range(P)}
    )
    for pname in generated_names:
        if pname in reserved:
            raise ValueError(
                f"Generated parameter {pname!r} collides with an existing "
                f"model identifier on {spec.base_cls.__name__}"
            )

    seen_gains = set()
    seen_ops: dict[str, str] = {}
    for lc in spec.local_couplings:
        if lc.mode not in SUPPORTED_LOCAL_COUPLING_MODES:
            raise ValueError(
                f"Unsupported LocalCouplingSpec mode {lc.mode!r}; "
                f"expected one of {SUPPORTED_LOCAL_COUPLING_MODES}"
            )
        if not lc.gain_param.isidentifier():
            raise ValueError(f"Invalid gain_param identifier {lc.gain_param!r}")
        if lc.gain_param in reserved or lc.gain_param in generated_names:
            raise ValueError(
                f"Local coupling gain_param {lc.gain_param!r} collides with "
                f"an existing parameter or model identifier"
            )
        if lc.gain_lo > lc.gain_hi:
            raise ValueError(
                f"gain_lo ({lc.gain_lo}) > gain_hi ({lc.gain_hi}) for {lc.gain_param!r}"
            )
        seen_gains.add(lc.gain_param)

        if lc.mode in ("replace_var", "additive_rhs") and lc.target not in base_svars:
            raise ValueError(
                f"LocalCouplingSpec target {lc.target!r} is not a state variable "
                f"of {spec.base_cls.__name__} ({base_svars})"
            )
        if lc.mode == "additive_coupling" and lc.target not in base_cvars:
            raise ValueError(
                f"LocalCouplingSpec target {lc.target!r} is not a coupling term "
                f"of {spec.base_cls.__name__} ({base_cvars})"
            )
        for op_name, src_svar in lc.mean_ops:
            if not op_name.isidentifier():
                raise ValueError(f"Invalid mean_op identifier {op_name!r}")
            if src_svar not in base_svars:
                raise ValueError(
                    f"mean_op source {src_svar!r} is not in "
                    f"{spec.base_cls.__name__}.state_variables ({base_svars})"
                )
            if op_name in seen_ops and seen_ops[op_name] != src_svar:
                raise ValueError(
                    f"Conflicting mean_op {op_name!r}: mapped to both "
                    f"{seen_ops[op_name]!r} and {src_svar!r}"
                )
            seen_ops[op_name] = src_svar


def _build_1d_rule(dp: DistParamSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D standardized nodes ``z`` and probability weights ``w`` in float64."""
    M = int(dp.n_points)
    if dp.family in ("gaussian", "lognormal", "lognormal_mean"):
        z_raw, w_raw = roots_hermitenorm(M)
        z = np.asarray(z_raw, dtype=np.float64)
        w = np.asarray(w_raw, dtype=np.float64) / math.sqrt(2.0 * math.pi)
        # Enforce exact odd/even symmetry so high-order odd moments vanish identically
        # and symmetric ±z folding pairs cleanly.
        z = 0.5 * (z - z[::-1])
        w = 0.5 * (w + w[::-1])
        z[np.abs(z) < 1e-15] = 0.0
        return z, w
    if dp.family == "jacobi":
        z_raw, w_raw, mu_0 = roots_jacobi(M, dp.alpha, dp.beta, mu=True)
        w = np.asarray(w_raw, dtype=np.float64) / float(mu_0)
        shift = jacobi_mean_shift(dp.alpha, dp.beta)
        z = np.asarray(z_raw, dtype=np.float64) - shift
        if dp.alpha == dp.beta:
            z = 0.5 * (z - z[::-1])
            w = 0.5 * (w + w[::-1])
        z[np.abs(z) < 1e-15] = 0.0
        return z, w
    raise ValueError(f"Unsupported distribution family {dp.family!r}")


def build_quadrature(spec: PseudospectralSJSpec) -> tuple[np.ndarray, np.ndarray]:
    """Build standardized quadrature nodes ``Z`` and weights ``W`` in ``float64``.

    Returns
    -------
    Z : ndarray of float64, shape (M_total, P)
        Standardized latent collocation nodes.
    W : ndarray of float64, shape (M_total,)
        Strictly positive normalized probability weights (``sum(W) == 1.0``).
    """
    validate_spec(spec)
    P = len(spec.dist_params)

    if spec.multi_param_rule == "tensor":
        rules = [_build_1d_rule(dp) for dp in spec.dist_params]
        z_lists = [r[0] for r in rules]
        w_lists = [r[1] for r in rules]
        M_total = 1
        for z_axis in z_lists:
            M_total *= len(z_axis)
        Z = np.empty((M_total, P), dtype=np.float64)
        W = np.empty((M_total,), dtype=np.float64)
        for idx, (z_tup, w_tup) in enumerate(
            zip(itertools.product(*z_lists), itertools.product(*w_lists))
        ):
            Z[idx, :] = z_tup
            w_prod = 1.0
            for wk in w_tup:
                w_prod *= float(wk)
            W[idx] = w_prod
    elif spec.multi_param_rule == "unscented":
        kappa = float(spec.unscented_kappa)
        M_total = 2 * P + 1
        Z = np.zeros((M_total, P), dtype=np.float64)
        W = np.empty((M_total,), dtype=np.float64)
        W[0] = kappa / (P + kappa)
        scale = math.sqrt(P + kappa)
        w_side = 1.0 / (2.0 * (P + kappa))
        for p in range(P):
            Z[2 * p + 1, p] = +scale
            Z[2 * p + 2, p] = -scale
            W[2 * p + 1] = w_side
            W[2 * p + 2] = w_side
    else:
        raise ValueError(f"Unsupported multi_param_rule {spec.multi_param_rule!r}")

    if spec.cholesky_corr is not None:
        L = np.asarray(spec.cholesky_corr, dtype=np.float64)
        Z = Z @ L.T
        Z[np.abs(Z) < 1e-15] = 0.0

    if not np.all(W > 0.0):
        raise ValueError(f"Quadrature weights must be strictly positive; got {W}")
    if abs(float(W.sum()) - 1.0) >= 1e-14:
        raise ValueError(
            f"Quadrature weights failed normalization: sum(W) = {float(W.sum())!r}"
        )
    return Z, W


def build_lognormal_norm_intermediates(
    W: np.ndarray,
    z_col: np.ndarray,
    param_name: str,
    sigma_param: str,
) -> list[tuple[str, str]]:
    """Build compact, NumPy-2.x-safe normalization intermediates for ``lognormal_mean``.

    Groups repeated latent coordinates (e.g., along tensor-product or unscented
    axes), folds ``z == 0`` to a scalar weight, and pairs symmetric ``±z`` nodes
    into ``w * (t + 1.0 / t)`` with a single ``exp(sigma * z)`` call so generated
    C++ kernels avoid redundant transcendental evaluations while preserving exact
    ``sum_m w_m theta_m == p_mu`` to IEEE-754 machine precision.
    """
    W_f = np.asarray(W, dtype=np.float64).ravel()
    z_f = np.asarray(z_col, dtype=np.float64).ravel()
    if W_f.shape != z_f.shape:
        raise ValueError(f"Shape mismatch: W {W_f.shape} vs z_col {z_f.shape}")

    # Group identical z values (within 1e-14).
    groups: list[list[float]] = []  # [z_val, w_sum]
    for wk, zk in zip(W_f, z_f):
        zf = float(zk)
        wf = float(wk)
        if abs(zf) <= 1e-14:
            zf = 0.0
        merged = False
        for g in groups:
            if abs(g[0] - zf) <= 1e-14:
                g[1] += wf
                merged = True
                break
        if not merged:
            groups.append([zf, wf])

    # Sort deterministically by z value.
    groups.sort(key=lambda g: g[0])

    inter: list[tuple[str, str]] = []
    terms: list[str] = []
    used = [False] * len(groups)
    pair_idx = 0

    for i, (zi, wi) in enumerate(groups):
        if used[i]:
            continue
        if zi == 0.0:
            used[i] = True
            terms.append(f"{float(wi)!r}")
            continue
        # Look for symmetric partner -zi with equal weight.
        partner = None
        if zi > 0.0:
            for j, (zj, wj) in enumerate(groups):
                if (
                    not used[j]
                    and j != i
                    and abs(zj + zi) <= 1e-13
                    and abs(wj - wi) <= 1e-13
                ):
                    partner = j
                    break
        elif zi < 0.0:
            for j, (zj, wj) in enumerate(groups):
                if (
                    not used[j]
                    and j != i
                    and abs(zj + zi) <= 1e-13
                    and abs(wj - wi) <= 1e-13
                ):
                    partner = j
                    break

        if partner is not None:
            z_pos = abs(zi)
            w_sym = 0.5 * (wi + groups[partner][1])
            used[i] = True
            used[partner] = True
            ez_name = f"_sj_ez_{param_name}_{pair_idx}"
            pair_idx += 1
            inter.append((ez_name, f"exp({sigma_param} * {float(z_pos)!r})"))
            terms.append(f"{float(w_sym)!r} * ({ez_name} + 1.0 / {ez_name})")
        else:
            used[i] = True
            terms.append(f"{float(wi)!r} * exp({sigma_param} * {float(zi)!r})")

    inter.append((f"_sj_norm_{param_name}", " + ".join(terms)))
    return inter
