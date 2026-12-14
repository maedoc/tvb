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
Prior distributions with smooth unconstrained bijections, analytical
derivatives, deterministic sampling, JSON serialization, and ``_cpp.infer``
conversion for TVB Simulation-Based Inference.

Parameter space convention:
    All prior distributions operate on **prior-support space** ``theta``
    (stored in ``SimulationBank.theta`` and ``PosteriorResult.samples``).
    When a prior specifies a non-identity ``transform`` (e.g. ``"exp"`` or
    ``"softplus"``), simulator evaluations receive ``prior.apply_transform(...)``
    (or ``prior.apply_transform_batch(...)`` for 2D batches) while inference,
    densities, and bijections remain defined directly over ``theta``.
"""

from __future__ import annotations

import math
import sys
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import special, stats

__all__ = [
    "BoxUniform",
    "Gamma",
    "GaussianMixture",
    "HalfNormal",
    "LogNormal",
    "MultivariateNormal",
    "Normal",
    "TruncatedNormal",
    "ProductPrior",
    "prior_from_dict",
]

_VALID_TRANSFORMS = ("identity", "exp", "softplus")
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _get_cpp_infer():
    if (
        ("tvb.simulator.backend.cpp" in sys.modules and sys.modules["tvb.simulator.backend.cpp"] is None)
        or (
            "tvb.simulator.backend.cpp._cpp" in sys.modules
            and sys.modules["tvb.simulator.backend.cpp._cpp"] is None
        )
    ):
        return None
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None)
    except Exception:
        return None


def _cpp_transform_map(cpp_inf) -> dict:
    return {
        "identity": cpp_inf.ParamTransformKind.Identity,
        "exp": cpp_inf.ParamTransformKind.Exp,
        "softplus": cpp_inf.ParamTransformKind.Softplus,
    }


def _normalize_transform(t: Optional[str]) -> str:
    if t is None:
        return "identity"
    s = str(t).strip().lower()
    if s not in _VALID_TRANSFORMS:
        raise ValueError(
            f"Unsupported parameter transform {t!r}; expected one of {_VALID_TRANSFORMS}."
        )
    return s


def _normalize_names(
    dim: int,
    name: Optional[str] = None,
    names: Optional[Sequence[str]] = None,
    prefix: str = "theta",
) -> List[str]:
    if names is not None:
        out = [str(n) for n in names]
        if len(out) != dim:
            raise ValueError(f"Expected {dim} parameter names, got {len(out)}.")
        return out
    if name is not None:
        if dim == 1:
            return [str(name)]
        return [f"{name}_{i}" for i in range(dim)]
    if dim == 1:
        return [f"{prefix}_0"]
    return [f"{prefix}_{i}" for i in range(dim)]


def _normalize_transforms(
    dim: int,
    transform: Optional[str] = None,
    transforms: Optional[Sequence[str]] = None,
) -> List[str]:
    if transforms is not None:
        if isinstance(transforms, str):
            return [_normalize_transform(transforms)] * dim
        out = [_normalize_transform(t) for t in transforms]
        if len(out) != dim:
            raise ValueError(f"Expected {dim} parameter transforms, got {len(out)}.")
        return out
    return [_normalize_transform(transform)] * dim


def _apply_transform_1d(kind: str, vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if kind == "identity":
        return arr
    if kind == "exp":
        return np.exp(arr)
    if kind == "softplus":
        return np.where(arr > 32.0, arr, np.where(arr < -32.0, np.exp(arr), np.log1p(np.exp(np.minimum(arr, 32.0)))))
    raise ValueError(f"Unsupported transform kind {kind!r}.")


def _log_norm_cdf_diff(alpha: float, beta: float) -> float:
    """Numerically stable ``log(Phi(beta) - Phi(alpha))`` matching ``tvb_priors.hpp``."""
    if not (alpha < beta):
        return -np.inf
    if alpha >= 0.0:
        diff = 0.5 * (math.erfc(alpha * math.sqrt(0.5)) - math.erfc(beta * math.sqrt(0.5)))
    elif beta <= 0.0:
        diff = 0.5 * (math.erfc(-beta * math.sqrt(0.5)) - math.erfc(-alpha * math.sqrt(0.5)))
    else:
        diff = 0.5 * (math.erf(beta * math.sqrt(0.5)) - math.erf(alpha * math.sqrt(0.5)))
    if diff > 1e-300 and math.isfinite(diff):
        return math.log(diff)
    a, b = (alpha, beta) if alpha <= 0.0 else (-beta, -alpha)
    lcb = float(special.log_ndtr(b))
    lca = float(special.log_ndtr(a))
    if not math.isfinite(lcb):
        return -np.inf
    delta = (lca - lcb) if math.isfinite(lca) else -np.inf
    if delta >= 0.0:
        return -np.inf
    if delta > -1e-12:
        return lcb + math.log(max(1e-300, -math.expm1(delta)))
    return lcb + math.log1p(-math.exp(delta))


def _sample_truncnorm_1d_numpy(
    mu: float,
    sigma: float,
    low: float,
    high: float,
    alpha: float,
    beta: float,
    n: int,
    rng,
) -> np.ndarray:
    """Draw ``n`` samples from scalar N(mu, sigma^2) truncated to ``[low, high]``."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    flip = alpha > 0.0
    if flip:
        alpha, beta = -beta, -alpha
    log_mass = _log_norm_cdf_diff(alpha, beta)
    if log_mass >= -14.0:
        pa = float(special.ndtr(alpha))
        mass = math.exp(log_mass)
        u = rng.uniform(0.0, 1.0, size=n)
        p = np.clip(pa + u * mass, 1e-300, 1.0 - 1e-16)
        z = np.clip(special.ndtri(p), alpha, beta)
    else:
        neg_flipped = beta <= 0.0
        a_pos = -beta if neg_flipped else 0.0
        b_pos = -alpha if neg_flipped else beta
        z = np.empty(n, dtype=np.float64)
        filled = 0
        max_rounds = 10000
        if a_pos > 0.0:
            w = b_pos - a_pos
            if w > 2.0:
                a_star = 0.5 * (a_pos + math.hypot(a_pos, 2.0))
                rnd = 0
                while filled < n and rnd < max_rounds:
                    rnd += 1
                    batch = max(64, (n - filled) * 2)
                    u1 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    cand = a_pos - np.log(u1) / a_star
                    diff = cand - a_star
                    acc = (cand <= b_pos) & (np.log(u2) <= -0.5 * diff * diff)
                    vals = cand[acc]
                    take = min(vals.size, n - filled)
                    if take > 0:
                        z[filled : filled + take] = -vals[:take] if neg_flipped else vals[:take]
                        filled += take
                if filled < n:
                    raise RuntimeError("TruncatedNormal: exceeded Robert rejection iterations.")
            else:
                e_m_aw = math.expm1(-a_pos * w)
                rnd = 0
                while filled < n and rnd < max_rounds:
                    rnd += 1
                    batch = max(64, (n - filled) * 2)
                    u1 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                    if math.isclose(e_m_aw, 0.0, rel_tol=0.0, abs_tol=0.0):
                        t = u1 * w
                    else:
                        t = np.minimum(w, -np.log1p(u1 * e_m_aw) / a_pos)
                    acc = np.log(u2) <= -0.5 * t * t
                    cand = a_pos + t[acc]
                    take = min(cand.size, n - filled)
                    if take > 0:
                        z[filled : filled + take] = -cand[:take] if neg_flipped else cand[:take]
                        filled += take
                if filled < n:
                    mid = a_pos + 0.5 * w
                    z[filled:] = -mid if neg_flipped else mid
        else:
            z_mode = (
                0.0
                if (alpha <= 0.0 <= beta)
                else (alpha if abs(alpha) < abs(beta) else beta)
            )
            log_pmax = -0.5 * z_mode * z_mode
            rnd = 0
            while filled < n and rnd < max_rounds:
                rnd += 1
                batch = max(64, (n - filled) * 2)
                u1 = rng.uniform(0.0, 1.0, size=batch)
                u2 = np.maximum(1e-300, rng.uniform(0.0, 1.0, size=batch))
                cand = alpha + (beta - alpha) * u1
                acc = np.log(u2) <= (-0.5 * cand * cand - log_pmax)
                vals = cand[acc]
                take = min(vals.size, n - filled)
                if take > 0:
                    z[filled : filled + take] = vals[:take]
                    filled += take
            if filled < n:
                z[filled:] = 0.5 * (alpha + beta)
    if flip:
        z = -z
    return np.clip(mu + sigma * z, np.nextafter(low, high), np.nextafter(high, low))


def _truncnorm_far_tail_logpdf_1d(
    z: np.ndarray,
    sigma: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Asymptotic Mills-ratio log-density fallback matching ``tvb_priors.hpp``."""
    flip = alpha > 0.0
    a = -beta if flip else alpha
    b = -alpha if flip else beta
    z_f = -z if flip else z
    if not (a < b < -10.0):
        return np.full(z.shape, -np.inf, dtype=np.float64)
    diff_zb = 0.5 * (b - z_f) * (z_f + b)
    inv_b = 1.0 / b
    inv_b2 = inv_b * inv_b
    mb = max(1e-300, 1.0 - inv_b2 * (1.0 - inv_b2 * (3.0 - inv_b2 * 15.0)))
    inv_a = 1.0 / a
    inv_a2 = inv_a * inv_a
    ma = max(1e-300, 1.0 - inv_a2 * (1.0 - inv_a2 * (3.0 - inv_a2 * 15.0)))
    diff_ab = 0.5 * (b - a) * (a + b)
    log_sub = 0.0
    if math.isfinite(diff_ab) and diff_ab > -745.0:
        log_term = diff_ab + math.log((b / a) * (ma / mb))
        if log_term >= 0.0:
            return np.full(z.shape, -np.inf, dtype=np.float64)
        if log_term > -1e-12:
            log_sub = math.log(max(1e-300, -math.expm1(log_term)))
        else:
            log_sub = math.log1p(-math.exp(log_term))
    out = -math.log(sigma) + diff_zb + math.log(-b) - math.log(mb) - log_sub
    return np.where(np.isfinite(diff_zb), out, -np.inf)


def _clamp_strict_open(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Clamp values strictly inside ``(low, high)`` in float64."""
    lo_next = np.nextafter(low, high)
    hi_next = np.nextafter(high, low)
    return np.clip(x, lo_next, hi_next)


class _PriorBase:
    """
    Base interface shared by 1D (``Prior1D``) and heterogeneous ``ProductPrior``.

    All densities, support checks, bijections, ``SimulationBank.theta``, and
    ``PosteriorResult.samples`` operate in **prior-support space** ``theta``.
    Simulator parameter overrides are mapped via :meth:`apply_transform` /
    :meth:`apply_transform_batch` right before executing forward simulations.
    """

    dim: int
    names: List[str]
    transforms: List[str]
    _supports_cpp_prior: bool = True

    def _check_shape(self, arr, name: str = "theta") -> Tuple[np.ndarray, bool]:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 0:
            if self.dim != 1:
                raise ValueError(
                    f"Scalar {name} is only valid for dim=1 priors, got dim={self.dim}."
                )
            return a.reshape(1, 1), True
        is_1d = a.ndim == 1
        if is_1d:
            if a.shape[0] != self.dim:
                raise ValueError(
                    f"1D {name} length ({a.shape[0]}) must match prior.dim ({self.dim})."
                )
            return a.reshape(1, self.dim), True
        if a.ndim == 2:
            if a.shape[1] != self.dim:
                raise ValueError(
                    f"{name}.shape[1] ({a.shape[1]}) must match prior.dim ({self.dim})."
                )
            return a, False
        raise ValueError(f"{name} must be 1D (D,) or 2D (N, D), got shape {a.shape}.")

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_cpp_prior_cache", None)
        return state

    def _get_cached_cpp_prior(self, *, require_f32_interior: bool = False):
        if not getattr(self, "_supports_cpp_prior", True):
            return None
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            return None
        key = (
            id(cpp_inf),
            bool(require_f32_interior),
            tuple(self.names),
            tuple(self.transforms),
        )
        cache = getattr(self, "_cpp_prior_cache", None)
        if cache is None:
            cache = {}
            self._cpp_prior_cache = cache
        cached = cache.get(key)
        if cached is None:
            specs = self._to_cpp_specs(require_f32_interior=bool(require_f32_interior))
            cached = cpp_inf.ProductPrior(
                specs, require_f32_interior=bool(require_f32_interior)
            )
            cache[key] = cached
        return cached

    def _delegate_cpp_or_numpy(
        self,
        arr,
        cpp_method: str,
        numpy_method: str,
        *,
        preserve_1d: bool,
        name: str = "theta",
    ) -> np.ndarray:
        th2, was_1d = self._check_shape(arr, name)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                getattr(cpp_prior, cpp_method)(np.ascontiguousarray(th2, dtype=np.float64)),
                dtype=np.float64,
            )
        else:
            out = getattr(self, numpy_method)(th2)
        return (out[0] if was_1d else out) if preserve_1d else out

    def in_support(self, theta, strict: bool = False) -> Union[bool, np.ndarray]:
        th2, was_single = self._check_shape(theta, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            ok = np.asarray(
                cpp_prior.in_support(
                    np.ascontiguousarray(th2, dtype=np.float64), strict=bool(strict)
                ),
                dtype=bool,
            )
        else:
            ok = self._in_support_2d_numpy(th2, strict=bool(strict))
        return bool(ok[0]) if was_single else ok

    def log_prob(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "log_prob", "_log_prob_2d_numpy", preserve_1d=False
        )

    def grad_log_prob(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "grad_log_prob", "_grad_log_prob_2d_numpy", preserve_1d=True
        )

    def to_unconstrained(self, theta) -> np.ndarray:
        th2, was_1d = self._check_shape(theta, "theta")
        th_prep = self._prepare_to_unconstrained(th2)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                cpp_prior.to_unconstrained(
                    np.ascontiguousarray(th_prep, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        else:
            out = self._to_unconstrained_2d_numpy(th_prep)
        return out[0] if was_1d else out

    def from_unconstrained(self, u) -> np.ndarray:
        u2, was_1d = self._check_shape(u, "u")
        self._validate_from_unconstrained(u2)
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None and np.all(np.isfinite(u2)):
            out = np.asarray(
                cpp_prior.from_unconstrained(
                    np.ascontiguousarray(u2, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        else:
            out = self._from_unconstrained_2d_numpy(u2)
        return out[0] if was_1d else out

    def du_dtheta(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta, "du_dtheta", "_du_dtheta_2d_numpy", preserve_1d=True
        )

    def log_abs_det_jacobian(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta,
            "log_abs_det_jacobian",
            "_log_abs_det_jacobian_2d_numpy",
            preserve_1d=False,
        )

    def d_log_abs_det_jacobian_dtheta(self, theta) -> np.ndarray:
        return self._delegate_cpp_or_numpy(
            theta,
            "d_log_abs_det_jacobian_dtheta",
            "_d_log_abs_det_jacobian_dtheta_2d_numpy",
            preserve_1d=True,
        )

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        return th2

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        return None

    def to_unbounded(self, theta):
        """Alias for :meth:`to_unconstrained`."""
        return self.to_unconstrained(theta)

    def from_unbounded(self, u):
        """Alias for :meth:`from_unconstrained`."""
        return self.from_unconstrained(u)

    def _apply_transform_2d(self, th2: np.ndarray) -> np.ndarray:
        out = np.empty_like(th2, dtype=np.float64)
        for j, tk in enumerate(self.transforms):
            out[:, j] = _apply_transform_1d(tk, th2[:, j])
        return out

    def apply_transform(self, theta):
        """
        Map prior-support parameters ``theta`` to physical simulator overrides.

        ``SimulationBank.theta`` and ``PosteriorResult.samples`` always remain
        in prior-support space; this transform is applied only when populating
        simulator overrides.
        """
        arr = np.asarray(theta, dtype=np.float64)
        th2, was_1d = self._check_shape(arr, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            out = np.asarray(
                cpp_prior.apply_transform(np.ascontiguousarray(th2, dtype=np.float64)),
                dtype=np.float64,
            )
        else:
            out = self._apply_transform_2d(th2)
        if arr.ndim == 0:
            return float(out[0, 0])
        return out[0] if was_1d else out

    def apply_transform_batch(self, theta) -> np.ndarray:
        """
        Batch transform mapping ``theta`` of shape ``(N, dim)`` (or ``(dim,)``)
        in prior-support space to physical simulator overrides of shape ``(N, dim)``.
        """
        th2, _ = self._check_shape(theta, "theta")
        cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
        if cpp_prior is not None:
            return np.asarray(
                cpp_prior.apply_transform_batch(
                    np.ascontiguousarray(th2, dtype=np.float64)
                ),
                dtype=np.float64,
            )
        return self._apply_transform_2d(th2)

    def _resolve_rng_or_seed(self, seed=None, rng=None):
        if rng is not None:
            return rng, None
        if isinstance(seed, (np.random.RandomState, np.random.Generator)):
            return seed, None
        if seed is None:
            return None, 42
        return None, int(seed)

    def sample(self, n: int, seed: Union[int, np.random.RandomState, np.random.Generator, None] = None, *, rng=None):
        """Draw ``(n, dim)`` samples from the prior."""
        n_int = int(n)
        if n_int < 0:
            raise ValueError(f"n must be >= 0, got {n_int}.")
        rng_obj, seed_int = self._resolve_rng_or_seed(seed=seed, rng=rng)
        if rng_obj is None:
            cpp_prior = self._get_cached_cpp_prior(require_f32_interior=False)
            if cpp_prior is not None:
                return np.asarray(cpp_prior.sample(n_int, int(seed_int)), dtype=np.float64)
            rng_obj = np.random.default_rng(int(seed_int))
        return self._sample_numpy(n_int, rng_obj)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        raise NotImplementedError

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        raise NotImplementedError

    def to_cpp(self, *, require_f32_interior: bool = False):
        """Convert this prior into a C++ ``_cpp.infer.ProductPrior``."""
        cached = self._get_cached_cpp_prior(require_f32_interior=require_f32_interior)
        if cached is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        return cached

    def _to_spec_dicts(self) -> List[dict]:
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Serialize this prior into a JSON-compatible dictionary."""
        return {
            "kind": "ProductPrior",
            "dim": int(self.dim),
            "names": list(self.names),
            "transforms": list(self.transforms),
            "dims": self._to_spec_dicts(),
        }

    @classmethod
    def from_dict(cls, data: dict):
        """Reconstruct a prior from :meth:`to_dict` output."""
        return prior_from_dict(data)


class BoxUniform(_PriorBase):
    """Independent uniform prior on ``[low, high]`` with logit unconstrained bijection."""

    def __init__(
        self,
        low,
        high,
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.low = np.array(low, dtype=np.float64, copy=True).reshape(-1)
        self.high = np.array(high, dtype=np.float64, copy=True).reshape(-1)
        if self.low.shape != self.high.shape or self.low.size == 0:
            raise ValueError("low and high must be non-empty arrays with the same shape.")
        with np.errstate(over="ignore", invalid="ignore"):
            span_finite = bool(np.all(np.isfinite(self.high - self.low)))
        if (
            np.any(~np.isfinite(self.low))
            or np.any(~np.isfinite(self.high))
            or not span_finite
            or np.any(self.high <= self.low)
            or not np.all(np.nextafter(self.low, self.high) < self.high)
        ):
            raise ValueError(
                "BoxUniform requires finite low < high with finite span and non-empty interior in every dimension."
            )
        self.low.setflags(write=False)
        self.high.setflags(write=False)
        self.dim = int(self.low.size)
        self.names = _normalize_names(self.dim, names=names)
        self.transforms = _normalize_transforms(self.dim, transforms=transforms)

    @property
    def mean(self) -> np.ndarray:
        return 0.5 * (self.low + self.high)

    @property
    def std(self) -> np.ndarray:
        return (self.high - self.low) / math.sqrt(12.0)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        if strict:
            return np.all((th2 > self.low) & (th2 < self.high) & np.isfinite(th2), axis=-1)
        return np.all((th2 >= self.low) & (th2 <= self.high) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        return rng.uniform(self.low, self.high, size=(n, self.dim)).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        inside = self._in_support_2d_numpy(th2, strict=False)
        lp_val = -float(np.sum(np.log(self.high - self.low)))
        return np.where(inside, lp_val, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        return np.where(ok, np.zeros_like(th2, dtype=np.float64), np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 < self.low) | (th2 > self.high) | ~np.isfinite(th2)):
            raise ValueError("BoxUniform.to_unconstrained: theta outside support [low, high].")
        return _clamp_strict_open(th2, self.low, self.high)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        th_c = _clamp_strict_open(th2, self.low, self.high)
        return np.log(th_c - self.low) - np.log(self.high - th_c)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        s = special.expit(u2)
        return _clamp_strict_open(self.low + (self.high - self.low) * s, self.low, self.high)

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.high - self.low) / ((th2 - self.low) * (self.high - th2))
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        th_c = _clamp_strict_open(th2, self.low, self.high)
        val = np.sum(
            np.log(self.high - self.low)
            - np.log(th_c - self.low)
            - np.log(self.high - th_c),
            axis=-1,
        )
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / (th2 - self.low) + 1.0 / (self.high - th2)
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.box_uniform(
                float(self.low[j]),
                float(self.high[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
                require_f32_interior=bool(require_f32_interior),
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "BoxUniform",
                "low": float(self.low[j]),
                "high": float(self.high[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class Gamma(_PriorBase):
    """Independent Gamma prior on ``(0, +inf)`` with log unconstrained bijection."""

    def __init__(
        self,
        shape,
        rate,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.shape = np.array(shape, dtype=np.float64, copy=True).reshape(-1)
        self.rate = np.array(rate, dtype=np.float64, copy=True).reshape(-1)
        if self.shape.shape != self.rate.shape or self.shape.size == 0:
            raise ValueError("shape and rate must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.shape))
            or np.any(~np.isfinite(self.rate))
            or np.any(self.shape <= 0.0)
            or np.any(self.rate <= 0.0)
        ):
            raise ValueError("Gamma requires finite shape > 0 and rate > 0.")
        self.shape.setflags(write=False)
        self.rate.setflags(write=False)
        self.dim = int(self.shape.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return self.shape / self.rate

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.shape) / self.rate

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all((th2 > 0.0) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        return rng.gamma(self.shape, 1.0 / self.rate, size=(n, self.dim)).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.sum(
                self.shape * np.log(self.rate)
                - special.gammaln(self.shape)
                + (self.shape - 1.0) * np.log(th2)
                - self.rate * th2,
                axis=-1,
            )
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.shape - 1.0) / th2 - self.rate
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 <= 0.0) | ~np.isfinite(th2)):
            raise ValueError("Gamma.to_unconstrained: theta must be finite and > 0.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.log(th2)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(u2, -700.0, 700.0))

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 / th2
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -np.sum(np.log(th2), axis=-1)
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / th2
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.gamma(
                float(self.shape[j]),
                float(self.rate[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "Gamma",
                "shape": float(self.shape[j]),
                "rate": float(self.rate[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class LogNormal(_PriorBase):
    """Independent Log-Normal prior on ``(0, +inf)`` with log unconstrained bijection."""

    def __init__(
        self,
        mu,
        sigma,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        if self.mu.shape != self.sigma.shape or self.mu.size == 0:
            raise ValueError("mu and sigma must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
        ):
            raise ValueError("LogNormal requires finite mu and sigma > 0.")
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return np.exp(self.mu + 0.5 * self.sigma ** 2)

    @property
    def std(self) -> np.ndarray:
        s2 = self.sigma ** 2
        return np.sqrt((np.exp(s2) - 1.0) * np.exp(2.0 * self.mu + s2))

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all((th2 > 0.0) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        z = rng.standard_normal((n, self.dim))
        return np.exp(np.clip(self.mu + self.sigma * z, -700.0, 700.0)).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(th2) - self.mu) / self.sigma
            lp = np.sum(
                -np.log(th2) - np.log(self.sigma) - _HALF_LOG_2PI - 0.5 * z ** 2,
                axis=-1,
            )
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (np.log(th2) - self.mu) / self.sigma
            val = -(1.0 + z / self.sigma) / th2
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 <= 0.0) | ~np.isfinite(th2)):
            raise ValueError("LogNormal.to_unconstrained: theta must be finite and > 0.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.log(th2)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.exp(np.clip(u2, -700.0, 700.0))

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 / th2
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -np.sum(np.log(th2), axis=-1)
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > 0.0) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / th2
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.log_normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "LogNormal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class Normal(_PriorBase):
    """Independent Gaussian prior on ``(-inf, +inf)`` with identity bijection."""

    def __init__(
        self,
        mu,
        sigma,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        if self.mu.shape != self.sigma.shape or self.mu.size == 0:
            raise ValueError("mu and sigma must be non-empty arrays with the same shape.")
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
        ):
            raise ValueError("Normal requires finite mu and sigma > 0.")
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def mean(self) -> np.ndarray:
        return self.mu.copy()

    @property
    def std(self) -> np.ndarray:
        return self.sigma.copy()

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        _ = strict
        return np.all(np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        return (self.mu + self.sigma * rng.standard_normal((n, self.dim))).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        z = (th2 - self.mu) / self.sigma
        lp = np.sum(-np.log(self.sigma) - _HALF_LOG_2PI - 0.5 * z ** 2, axis=-1)
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = np.isfinite(th2)
        val = -(th2 - self.mu) / (self.sigma ** 2)
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(th2)):
            raise ValueError("Normal.to_unconstrained: theta must be finite.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return th2.copy()

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        if not np.all(np.isfinite(u2)):
            raise ValueError("Normal.from_unconstrained: u must be finite.")

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return u2.copy()

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 1.0, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        return np.where(ok, 0.0, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 0.0, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        _ = require_f32_interior
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "Normal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class TruncatedNormal(_PriorBase):
    """Independent Truncated Normal prior on ``[low, high]`` with logit bijection."""

    def __init__(
        self,
        mu,
        sigma,
        low,
        high,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.mu = np.array(mu, dtype=np.float64, copy=True).reshape(-1)
        self.sigma = np.array(sigma, dtype=np.float64, copy=True).reshape(-1)
        self.low = np.array(low, dtype=np.float64, copy=True).reshape(-1)
        self.high = np.array(high, dtype=np.float64, copy=True).reshape(-1)
        if not (self.mu.shape == self.sigma.shape == self.low.shape == self.high.shape) or self.mu.size == 0:
            raise ValueError("mu, sigma, low, high must be non-empty arrays with the same shape.")
        with np.errstate(over="ignore", invalid="ignore"):
            span_finite = bool(np.all(np.isfinite(self.high - self.low)))
        if (
            np.any(~np.isfinite(self.mu))
            or np.any(~np.isfinite(self.sigma))
            or np.any(self.sigma <= 0.0)
            or np.any(~np.isfinite(self.low))
            or np.any(~np.isfinite(self.high))
            or not span_finite
            or np.any(self.high <= self.low)
            or not np.all(np.nextafter(self.low, self.high) < self.high)
        ):
            raise ValueError(
                "TruncatedNormal requires finite mu, sigma > 0, and finite low < high with finite span and non-empty interior."
            )
        self.mu.setflags(write=False)
        self.sigma.setflags(write=False)
        self.low.setflags(write=False)
        self.high.setflags(write=False)
        self.dim = int(self.mu.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )
        self._alpha = (self.low - self.mu) / self.sigma
        self._beta = (self.high - self.mu) / self.sigma
        self._log_norm_z = np.array(
            [_log_norm_cdf_diff(float(self._alpha[j]), float(self._beta[j])) for j in range(self.dim)],
            dtype=np.float64,
        )
        self._alpha.setflags(write=False)
        self._beta.setflags(write=False)
        self._log_norm_z.setflags(write=False)

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(
            stats.truncnorm.mean(self._alpha, self._beta, loc=self.mu, scale=self.sigma),
            dtype=np.float64,
        ).reshape(self.dim)

    @property
    def std(self) -> np.ndarray:
        return np.asarray(
            stats.truncnorm.std(self._alpha, self._beta, loc=self.mu, scale=self.sigma),
            dtype=np.float64,
        ).reshape(self.dim)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        if strict:
            return np.all((th2 > self.low) & (th2 < self.high) & np.isfinite(th2), axis=-1)
        return np.all((th2 >= self.low) & (th2 <= self.high) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        out = np.empty((n, self.dim), dtype=np.float64)
        for j in range(self.dim):
            out[:, j] = _sample_truncnorm_1d_numpy(
                float(self.mu[j]),
                float(self.sigma[j]),
                float(self.low[j]),
                float(self.high[j]),
                float(self._alpha[j]),
                float(self._beta[j]),
                n,
                rng,
            )
        return _clamp_strict_open(out, self.low, self.high)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=False)
        lp = np.zeros(th2.shape[0], dtype=np.float64)
        for j in range(self.dim):
            z = (th2[:, j] - self.mu[j]) / self.sigma[j]
            log_z = float(self._log_norm_z[j])
            with np.errstate(over="ignore", invalid="ignore"):
                log_pdf = -_HALF_LOG_2PI - 0.5 * z ** 2
            if math.isfinite(log_z) and np.all(np.isfinite(log_pdf[ok])):
                lp += -math.log(float(self.sigma[j])) + log_pdf - log_z
            else:
                col_lp = _truncnorm_far_tail_logpdf_1d(
                    z,
                    float(self.sigma[j]),
                    float(self._alpha[j]),
                    float(self._beta[j]),
                )
                if math.isfinite(log_z):
                    direct = -math.log(float(self.sigma[j])) + log_pdf - log_z
                    col_lp = np.where(np.isfinite(direct), direct, col_lp)
                lp += col_lp
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        val = -(th2 - self.mu) / (self.sigma ** 2)
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 < self.low) | (th2 > self.high) | ~np.isfinite(th2)):
            raise ValueError("TruncatedNormal.to_unconstrained: theta outside support [low, high].")
        return _clamp_strict_open(th2, self.low, self.high)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        th_c = _clamp_strict_open(th2, self.low, self.high)
        return np.log(th_c - self.low) - np.log(self.high - th_c)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        s = special.expit(u2)
        return _clamp_strict_open(self.low + (self.high - self.low) * s, self.low, self.high)

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = (self.high - self.low) / ((th2 - self.low) * (self.high - th2))
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        th_c = _clamp_strict_open(th2, self.low, self.high)
        val = np.sum(
            np.log(self.high - self.low)
            - np.log(th_c - self.low)
            - np.log(self.high - th_c),
            axis=-1,
        )
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.low) & (th2 < self.high) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / (th2 - self.low) + 1.0 / (self.high - th2)
        return np.where(ok, val, np.nan)

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        return [
            cpp_inf.PriorSpec1D.truncated_normal(
                float(self.mu[j]),
                float(self.sigma[j]),
                float(self.low[j]),
                float(self.high[j]),
                name=self.names[j],
                transform_kind=tk_map[self.transforms[j]],
                require_f32_interior=bool(require_f32_interior),
            )
            for j in range(self.dim)
        ]

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "TruncatedNormal",
                "mu": float(self.mu[j]),
                "sigma": float(self.sigma[j]),
                "low": float(self.low[j]),
                "high": float(self.high[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class HalfNormal(_PriorBase):
    """Shifted half-normal prior on ``(loc, +inf)`` with log unconstrained bijection.

    Density for ``theta >= loc``:
        ``p(theta) = sqrt(2 / pi) / sigma * exp(-0.5 * ((theta - loc) / sigma)^2)``.
    """

    _supports_cpp_prior = False

    def __init__(
        self,
        scale,
        loc=0.0,
        name: Optional[str] = None,
        transform: str = "identity",
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.scale = np.array(scale, dtype=np.float64, copy=True).reshape(-1)
        self.loc = np.broadcast_to(
            np.asarray(loc, dtype=np.float64).reshape(-1), self.scale.shape
        ).copy()
        if self.scale.size == 0 or np.any(~np.isfinite(self.scale)) or np.any(self.scale <= 0.0):
            raise ValueError("HalfNormal requires finite scale > 0.")
        if np.any(~np.isfinite(self.loc)):
            raise ValueError("HalfNormal requires finite loc.")
        self.scale.setflags(write=False)
        self.loc.setflags(write=False)
        self.dim = int(self.scale.size)
        self.names = _normalize_names(self.dim, name=name, names=names)
        self.transforms = _normalize_transforms(
            self.dim, transform=transform, transforms=transforms
        )

    @property
    def low(self) -> np.ndarray:
        return self.loc.copy()

    @property
    def high(self) -> np.ndarray:
        return np.full(self.dim, np.inf, dtype=np.float64)

    @property
    def mean(self) -> np.ndarray:
        return self.loc + self.scale * math.sqrt(2.0 / math.pi)

    @property
    def std(self) -> np.ndarray:
        return self.scale * math.sqrt(1.0 - 2.0 / math.pi)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        if strict:
            return np.all((th2 > self.loc) & np.isfinite(th2), axis=-1)
        return np.all((th2 >= self.loc) & np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        z = np.abs(rng.normal(0.0, 1.0, size=(n, self.dim)))
        return self.loc + self.scale * np.maximum(z, 1e-15)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=False)
        z = (th2 - self.loc) / self.scale
        c = math.log(2.0) - _HALF_LOG_2PI
        lp = np.sum(c - np.log(self.scale) - 0.5 * z * z, axis=-1)
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.loc) & np.isfinite(th2)
        val = -(th2 - self.loc) / (self.scale * self.scale)
        return np.where(ok, val, np.nan)

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        if np.any((th2 <= self.loc) | ~np.isfinite(th2)):
            raise ValueError("HalfNormal.to_unconstrained: theta must be strictly > loc.")
        return th2

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.log(th2 - self.loc)

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return self.loc + np.exp(np.clip(u2, -500.0, 500.0))

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.loc) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = 1.0 / (th2 - self.loc)
        return np.where(ok, val, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -np.sum(np.log(np.maximum(th2 - self.loc, 1e-300)), axis=-1)
        return np.where(ok, val, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = (th2 > self.loc) & np.isfinite(th2)
        with np.errstate(divide="ignore", invalid="ignore"):
            val = -1.0 / (th2 - self.loc)
        return np.where(ok, val, np.nan)

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "HalfNormal",
                "scale": float(self.scale[j]),
                "loc": float(self.loc[j]),
                "name": self.names[j],
                "transform": self.transforms[j],
            }
            for j in range(self.dim)
        ]


class GaussianMixture(_PriorBase):
    """1D Gaussian mixture prior ``sum_k w_k N(mu_k, sigma_k^2)`` on ``(-inf, +inf)``."""

    _supports_cpp_prior = False

    def __init__(
        self,
        weights: Sequence[float],
        means: Sequence[float],
        stds: Sequence[float],
        name: Optional[str] = None,
        transform: str = "identity",
    ):
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        m = np.asarray(means, dtype=np.float64).reshape(-1)
        s = np.asarray(stds, dtype=np.float64).reshape(-1)
        if not (w.shape == m.shape == s.shape) or w.size == 0:
            raise ValueError("weights, means, and stds must be non-empty 1D arrays of equal length.")
        if np.any(~np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("GaussianMixture weights must be finite and strictly positive.")
        if np.any(~np.isfinite(m)) or np.any(~np.isfinite(s)) or np.any(s <= 0.0):
            raise ValueError("GaussianMixture requires finite means and stds > 0.")
        w = w / np.sum(w)
        self.weights = w.copy()
        self.means = m.copy()
        self.stds = s.copy()
        self._log_weights = np.log(self.weights)
        self.weights.setflags(write=False)
        self.means.setflags(write=False)
        self.stds.setflags(write=False)
        self._log_weights.setflags(write=False)
        self.dim = 1
        self.names = _normalize_names(1, name=name)
        self.transforms = _normalize_transforms(1, transform=transform)

    @property
    def mean(self) -> np.ndarray:
        return np.array([float(np.sum(self.weights * self.means))], dtype=np.float64)

    @property
    def std(self) -> np.ndarray:
        mu = float(self.mean[0])
        var = float(np.sum(self.weights * (self.stds ** 2 + (self.means - mu) ** 2)))
        return np.array([math.sqrt(max(var, 0.0))], dtype=np.float64)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        return np.all(np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        if n == 0:
            return np.empty((0, 1), dtype=np.float64)
        comps = rng.choice(self.weights.size, size=n, p=self.weights)
        vals = rng.normal(self.means[comps], self.stds[comps])
        return vals.reshape(n, 1).astype(np.float64)

    def _component_log_terms(self, th2: np.ndarray) -> np.ndarray:
        # Returns (N, K) log(w_k * N(theta; mu_k, sigma_k^2))
        z = (th2 - self.means[None, :]) / self.stds[None, :]
        return self._log_weights[None, :] - _HALF_LOG_2PI - np.log(self.stds)[None, :] - 0.5 * z * z

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=False)
        lt = self._component_log_terms(th2)
        mx = np.max(lt, axis=1, keepdims=True)
        lp = mx[:, 0] + np.log(np.sum(np.exp(lt - mx), axis=1))
        return np.where(ok, lp, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = np.isfinite(th2)
        lt = self._component_log_terms(th2)
        mx = np.max(lt, axis=1, keepdims=True)
        resp = np.exp(lt - mx)
        resp /= np.sum(resp, axis=1, keepdims=True)
        comp_score = -(th2 - self.means[None, :]) / (self.stds[None, :] ** 2)
        grad = np.sum(resp * comp_score, axis=1, keepdims=True)
        return np.where(ok, grad, np.nan)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return th2.copy()

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return u2.copy()

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 1.0, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(self._in_support_2d_numpy(th2, strict=True), 0.0, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 0.0, np.nan)

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "GaussianMixture",
                "weights": self.weights.tolist(),
                "means": self.means.tolist(),
                "stds": self.stds.tolist(),
                "name": self.names[0],
                "transform": self.transforms[0],
            }
        ]


class MultivariateNormal(_PriorBase):
    """Correlated multivariate normal prior ``N(mean, cov)`` on ``R^K``.

    Used for CrossCoder cohort latent connectome priors ``p(z) = N(mu_z, Sigma_z)``
    with exact Cholesky sampling, log-density, analytical score, and JSON
    serialization. Operates on unconstrained ``R^K`` with identity bijection.
    """

    _supports_cpp_prior = False

    def __init__(
        self,
        mean: Sequence[float],
        cov: np.ndarray,
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
        jitter: float = 1e-6,
    ):
        mu = np.asarray(mean, dtype=np.float64).reshape(-1)
        if mu.size == 0 or np.any(~np.isfinite(mu)):
            raise ValueError("MultivariateNormal requires finite non-empty mean.")
        d = int(mu.size)
        c = np.asarray(cov, dtype=np.float64)
        if c.shape != (d, d) or np.any(~np.isfinite(c)):
            raise ValueError(f"MultivariateNormal cov must be finite ({d}, {d}), got {c.shape}.")
        c_sym = 0.5 * (c + c.T)
        chol = None
        eps = 0.0
        for scale in (0.0, float(jitter), float(jitter) * 10.0, float(jitter) * 100.0):
            try:
                chol = np.linalg.cholesky(c_sym + scale * np.eye(d, dtype=np.float64))
                eps = scale
                break
            except np.linalg.LinAlgError:
                continue
        if chol is None:
            raise ValueError("MultivariateNormal covariance matrix is not positive definite.")
        self._mean = mu.copy()
        self._cov = (c_sym + eps * np.eye(d, dtype=np.float64)).copy()
        self._chol = chol.copy()
        self._chol_inv = np.linalg.inv(self._chol)
        self._precision = self._chol_inv.T @ self._chol_inv
        self._log_det = float(2.0 * np.sum(np.log(np.diag(self._chol))))
        self._log_norm = -0.5 * (d * math.log(2.0 * math.pi) + self._log_det)
        for arr in (self._mean, self._cov, self._chol, self._chol_inv, self._precision):
            arr.setflags(write=False)
        self.dim = d
        self.names = _normalize_names(d, names=names, prefix="z")
        self.transforms = _normalize_transforms(d, transforms=transforms)

    @property
    def mean(self) -> np.ndarray:
        return self._mean.copy()

    @property
    def cov(self) -> np.ndarray:
        return self._cov.copy()

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.diag(self._cov), 0.0))

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        return np.all(np.isfinite(th2), axis=-1)

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float64)
        z = rng.standard_normal((n, self.dim))
        return (self._mean[None, :] + z @ self._chol.T).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = self._in_support_2d_numpy(th2, strict=False)
        diff = th2 - self._mean[None, :]
        whitened = diff @ self._chol_inv.T
        maha = np.sum(whitened * whitened, axis=-1)
        return np.where(ok, self._log_norm - 0.5 * maha, -np.inf)

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        ok = np.all(np.isfinite(th2), axis=-1, keepdims=True)
        diff = th2 - self._mean[None, :]
        grad = -(diff @ self._precision)
        return np.where(ok, grad, np.nan)

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return th2.copy()

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return u2.copy()

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 1.0, np.nan)

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(self._in_support_2d_numpy(th2, strict=True), 0.0, np.nan)

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(th2), 0.0, np.nan)

    def _to_spec_dicts(self) -> List[dict]:
        return [
            {
                "kind": "MultivariateNormal",
                "mean": self._mean.tolist(),
                "cov": self._cov.tolist(),
                "names": list(self.names),
                "transforms": list(self.transforms),
            }
        ]

    def to_dict(self) -> dict:
        return {
            "kind": "MultivariateNormal",
            "dim": int(self.dim),
            "mean": self._mean.tolist(),
            "cov": self._cov.tolist(),
            "names": list(self.names),
            "transforms": list(self.transforms),
        }


def _flatten_components(marginals: Sequence[_PriorBase]) -> List[_PriorBase]:
    """Expand nested ProductPriors and 1D-factorizable multi-D priors into atomic blocks."""
    blocks: List[_PriorBase] = []
    for m in marginals:
        if isinstance(m, ProductPrior):
            blocks.extend(_flatten_components(m.components))
        elif isinstance(m, _PriorBase):
            for sd in m._to_spec_dicts():
                blocks.append(_prior_block_from_spec_dict(sd))
        else:
            raise TypeError(
                f"Expected a TVB inference prior instance, got {type(m).__name__}."
            )
    if not blocks:
        raise ValueError("ProductPrior requires at least one component prior.")
    return blocks


class ProductPrior(_PriorBase):
    """
    Independent product of heterogeneous 1D and/or multi-D block priors
    (e.g. ``[MultivariateNormal(...), BoxUniform(...), HalfNormal(...)]``).

    Samples, densities, ``SimulationBank.theta``, and ``PosteriorResult.samples``
    live in **prior-support space** ``theta``; use :meth:`apply_transform` or
    :meth:`apply_transform_batch` to map ``theta`` into physical simulator
    override values when a component configures ``transform`` as ``"exp"`` or
    ``"softplus"``.
    """

    def __init__(
        self,
        marginals: Sequence[_PriorBase],
        names: Optional[Sequence[str]] = None,
        transforms: Optional[Sequence[str]] = None,
    ):
        self.components: List[_PriorBase] = _flatten_components(marginals)
        self._slices: List[slice] = []
        offset = 0
        for comp in self.components:
            self._slices.append(slice(offset, offset + comp.dim))
            offset += comp.dim
        self.dim = int(offset)
        self._supports_cpp_prior = all(
            getattr(c, "_supports_cpp_prior", True) and c.dim == 1 for c in self.components
        )
        # Backward-compatible `marginals` attribute (always present; equals components)
        self.marginals = self.components

        if names is not None:
            self.names = _normalize_names(self.dim, names=names)
            for comp, sl in zip(self.components, self._slices):
                comp.names = list(self.names[sl])
        else:
            self.names = [nm for comp in self.components for nm in comp.names]

        if transforms is not None:
            self.transforms = _normalize_transforms(self.dim, transforms=transforms)
            for comp, sl in zip(self.components, self._slices):
                comp.transforms = list(self.transforms[sl])
        else:
            self.transforms = [tk for comp in self.components for tk in comp.transforms]

    @property
    def mean(self) -> np.ndarray:
        return np.concatenate([np.asarray(c.mean, dtype=np.float64).reshape(-1) for c in self.components])

    @property
    def std(self) -> np.ndarray:
        return np.concatenate([np.asarray(c.std, dtype=np.float64).reshape(-1) for c in self.components])

    @property
    def low(self) -> np.ndarray:
        vals: List[np.ndarray] = []
        for c in self.components:
            if hasattr(c, "low"):
                vals.append(np.asarray(c.low, dtype=np.float64).reshape(c.dim))
            elif isinstance(c, (Gamma, LogNormal)):
                vals.append(np.zeros(c.dim, dtype=np.float64))
            else:
                vals.append(np.full(c.dim, -np.inf, dtype=np.float64))
        return np.concatenate(vals)

    @property
    def high(self) -> np.ndarray:
        vals: List[np.ndarray] = []
        for c in self.components:
            if hasattr(c, "high"):
                vals.append(np.asarray(c.high, dtype=np.float64).reshape(c.dim))
            else:
                vals.append(np.full(c.dim, np.inf, dtype=np.float64))
        return np.concatenate(vals)

    def _in_support_2d_numpy(self, th2: np.ndarray, strict: bool = False) -> np.ndarray:
        ok = np.ones(th2.shape[0], dtype=bool)
        for c, sl in zip(self.components, self._slices):
            ok &= c._in_support_2d_numpy(th2[:, sl], strict=strict)
        return ok

    def _sample_numpy(self, n: int, rng) -> np.ndarray:
        cols = [c._sample_numpy(n, rng) for c in self.components]
        return np.hstack(cols).astype(np.float64)

    def _log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        lp = np.zeros(th2.shape[0], dtype=np.float64)
        for c, sl in zip(self.components, self._slices):
            lp += c._log_prob_2d_numpy(th2[:, sl])
        return lp

    def _grad_log_prob_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [c._grad_log_prob_2d_numpy(th2[:, sl]) for c, sl in zip(self.components, self._slices)]
        )

    def _prepare_to_unconstrained(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [c._prepare_to_unconstrained(th2[:, sl]) for c, sl in zip(self.components, self._slices)]
        )

    def _to_unconstrained_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [c._to_unconstrained_2d_numpy(th2[:, sl]) for c, sl in zip(self.components, self._slices)]
        )

    def _validate_from_unconstrained(self, u2: np.ndarray) -> None:
        if np.all(np.isfinite(u2)):
            return
        for c, sl in zip(self.components, self._slices):
            c._validate_from_unconstrained(u2[:, sl])

    def _from_unconstrained_2d_numpy(self, u2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [c._from_unconstrained_2d_numpy(u2[:, sl]) for c, sl in zip(self.components, self._slices)]
        )

    def _du_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [c._du_dtheta_2d_numpy(th2[:, sl]) for c, sl in zip(self.components, self._slices)]
        )

    def _log_abs_det_jacobian_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        acc = np.zeros(th2.shape[0], dtype=np.float64)
        for c, sl in zip(self.components, self._slices):
            acc += c._log_abs_det_jacobian_2d_numpy(th2[:, sl])
        return acc

    def _d_log_abs_det_jacobian_dtheta_2d_numpy(self, th2: np.ndarray) -> np.ndarray:
        return np.hstack(
            [
                c._d_log_abs_det_jacobian_dtheta_2d_numpy(th2[:, sl])
                for c, sl in zip(self.components, self._slices)
            ]
        )

    def _to_cpp_specs(self, require_f32_interior: bool = False) -> list:
        if not self._supports_cpp_prior:
            raise TypeError(
                "ProductPrior contains a component (e.g. MultivariateNormal, HalfNormal, or "
                "GaussianMixture) without a 1D C++ PriorSpec1D lowering."
            )
        cpp_inf = _get_cpp_infer()
        if cpp_inf is None:
            raise ImportError(
                "C++ extension '_cpp.infer' is unavailable; cannot convert prior to C++."
            )
        tk_map = _cpp_transform_map(cpp_inf)
        specs = []
        for j, m in enumerate(self.components):
            for sp in m._to_cpp_specs(require_f32_interior=bool(require_f32_interior)):
                sp.name = str(self.names[j])
                sp.transform_kind = tk_map[self.transforms[j]]
                specs.append(sp)
        return specs

    def _to_spec_dicts(self) -> List[dict]:
        out: List[dict] = []
        for c, sl in zip(self.components, self._slices):
            for sd in c._to_spec_dicts():
                d = dict(sd)
                if c.dim == 1:
                    d["name"] = str(self.names[sl.start])
                    d["transform"] = str(self.transforms[sl.start])
                else:
                    d["names"] = list(self.names[sl])
                    d["transforms"] = list(self.transforms[sl])
                out.append(d)
        return out


def _prior_block_from_spec_dict(d: dict) -> _PriorBase:
    kind = d["kind"]
    name = d.get("name")
    transform = d.get("transform", "identity")
    if kind == "BoxUniform":
        return BoxUniform(
            [d["low"]],
            [d["high"]],
            names=[name] if name is not None else None,
            transforms=[transform],
        )
    if kind == "Gamma":
        return Gamma(d["shape"], d["rate"], name=name, transform=transform)
    if kind == "LogNormal":
        return LogNormal(d["mu"], d["sigma"], name=name, transform=transform)
    if kind == "Normal":
        return Normal(d["mu"], d["sigma"], name=name, transform=transform)
    if kind == "TruncatedNormal":
        return TruncatedNormal(
            d["mu"], d["sigma"], d["low"], d["high"], name=name, transform=transform
        )
    if kind == "HalfNormal":
        return HalfNormal(
            d["scale"], loc=d.get("loc", 0.0), name=name, transform=transform
        )
    if kind == "GaussianMixture":
        return GaussianMixture(
            d["weights"], d["means"], d["stds"], name=name, transform=transform
        )
    if kind == "MultivariateNormal":
        return MultivariateNormal(
            d["mean"],
            d["cov"],
            names=d.get("names"),
            transforms=d.get("transforms"),
        )
    raise ValueError(f"Unknown prior kind {kind!r} in prior specification.")


_prior_1d_from_spec_dict = _prior_block_from_spec_dict


def prior_from_dict(data: dict) -> _PriorBase:
    """Reconstruct a prior instance from a dictionary produced by ``to_dict()``."""
    if not isinstance(data, dict):
        raise TypeError(f"Expected dict for prior_from_dict, got {type(data).__name__}.")
    kind = data.get("kind", "ProductPrior")
    if kind == "ProductPrior":
        dims = data.get("dims")
        if not dims:
            raise ValueError("ProductPrior dict must contain non-empty 'dims'.")
        components = [_prior_block_from_spec_dict(spec) for spec in dims]
        return ProductPrior(
            components,
            names=data.get("names"),
            transforms=data.get("transforms"),
        )
    return _prior_block_from_spec_dict(data)
