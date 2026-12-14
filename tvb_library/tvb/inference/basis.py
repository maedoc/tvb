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
Low-rank spatial parameter bases for Cohort-Amortized Personalization (CAP).

Parameterizes a regional parameter vector ``p in R^N`` as a low-rank
perturbation around a scalar or regional baseline:

    p(alpha, mu_base) = baseline + mu_base * 1 + V @ alpha

with optional clipping ``[clip_low, clip_high]``, SVD/PCA and structural
connectivity eigenvector constructors, leave-one-out subspace alignment
diagnostics, exact VJP pullbacks for ``tvb.simulator.fit``, and ``.npz``
persistence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "LinearParameterBasis",
    "leave_one_out_alignment",
]


class LinearParameterBasis:
    """Low-rank linear spatial basis ``p = base + mu_base * 1 + V @ alpha``."""

    def __init__(
        self,
        basis: np.ndarray,
        *,
        mean: Optional[np.ndarray] = None,
        singular_values: Optional[np.ndarray] = None,
        include_scalar_baseline: bool = True,
        clip_low: Optional[float] = None,
        clip_high: Optional[float] = None,
        region_labels: Optional[Sequence[str]] = None,
        component_names: Optional[Sequence[str]] = None,
        param_name: str = "x0",
    ) -> None:
        v = np.asarray(basis, dtype=np.float64)
        if v.ndim != 2 or v.shape[0] == 0 or v.shape[1] == 0:
            raise ValueError(f"basis must be a non-empty 2D array (N, K), got shape {v.shape}.")
        if not np.all(np.isfinite(v)):
            raise ValueError("basis contains non-finite entries.")
        self.basis = v.copy()
        self.n_regions = int(v.shape[0])
        self.n_components = int(v.shape[1])
        self.include_scalar_baseline = bool(include_scalar_baseline)
        self.param_name = str(param_name)

        if mean is not None:
            m = np.asarray(mean, dtype=np.float64).reshape(-1)
            if m.size != self.n_regions:
                raise ValueError(f"mean length {m.size} != n_regions {self.n_regions}.")
            self.mean = m.copy()
        else:
            self.mean = np.zeros(self.n_regions, dtype=np.float64)

        if singular_values is not None:
            sv = np.asarray(singular_values, dtype=np.float64).reshape(-1)
            if sv.size != self.n_components:
                raise ValueError(
                    f"singular_values length {sv.size} != n_components {self.n_components}."
                )
            self.singular_values = sv.copy()
        else:
            self.singular_values = np.ones(self.n_components, dtype=np.float64)

        self.clip_low = None if clip_low is None else float(clip_low)
        self.clip_high = None if clip_high is None else float(clip_high)
        if (
            self.clip_low is not None
            and self.clip_high is not None
            and self.clip_low >= self.clip_high
        ):
            raise ValueError(
                f"clip_low ({self.clip_low}) must be < clip_high ({self.clip_high})."
            )

        if region_labels is not None:
            lb = np.asarray(list(region_labels), dtype=str)
            if lb.size != self.n_regions:
                raise ValueError(
                    f"region_labels length {lb.size} != n_regions {self.n_regions}."
                )
            self.region_labels: Optional[np.ndarray] = lb
        else:
            self.region_labels = None

        if component_names is not None:
            cn = [str(c) for c in component_names]
            if len(cn) != self.n_components:
                raise ValueError(
                    f"component_names length {len(cn)} != n_components {self.n_components}."
                )
            self.component_names = cn
        else:
            self.component_names = [f"{self.param_name}_mode_{k}" for k in range(self.n_components)]

    @property
    def input_dim(self) -> int:
        """Expected input vector dimension: ``K + 1`` if ``include_scalar_baseline`` else ``K``."""
        return self.n_components + (1 if self.include_scalar_baseline else 0)

    @property
    def input_names(self) -> list[str]:
        if self.include_scalar_baseline:
            return list(self.component_names) + [f"{self.param_name}_mu_base"]
        return list(self.component_names)

    def _split_input(
        self, coeffs: np.ndarray, mu_base: Optional[Union[float, np.ndarray]] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
        arr = np.asarray(coeffs, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D coeffs, got shape {arr.shape}.")

        if mu_base is not None:
            if arr.shape[1] != self.n_components:
                raise ValueError(
                    f"When mu_base is passed explicitly, expected width {self.n_components}, got {arr.shape[1]}."
                )
            alpha = arr
            mu_arr = np.broadcast_to(
                np.asarray(mu_base, dtype=np.float64).reshape(-1, 1), (arr.shape[0], 1)
            )
            return alpha, mu_arr, single

        if self.include_scalar_baseline and arr.shape[1] == self.n_components + 1:
            return arr[:, : self.n_components], arr[:, -1:], single
        if arr.shape[1] == self.n_components:
            return arr, None, single
        raise ValueError(
            f"Expected width {self.input_dim} (or {self.n_components}), got {arr.shape[1]}."
        )

    def expand(
        self,
        coeffs: np.ndarray,
        *,
        mu_base: Optional[Union[float, np.ndarray]] = None,
        apply_clip: bool = True,
    ) -> np.ndarray:
        """Map basis coefficients (and optional ``mu_base``) to regional vectors ``(..., N)``."""
        alpha, mu_arr, single = self._split_input(coeffs, mu_base=mu_base)
        out = alpha @ self.basis.T + self.mean[None, :]
        if mu_arr is not None:
            out = out + mu_arr
        if apply_clip and (self.clip_low is not None or self.clip_high is not None):
            out = np.clip(out, self.clip_low, self.clip_high)
        return out[0] if single else out

    def project(self, regional: np.ndarray) -> np.ndarray:
        """Least-squares projection of regional vector(s) ``(..., N)`` onto basis coordinates."""
        arr = np.asarray(regional, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.shape[1] != self.n_regions:
            raise ValueError(f"Expected width {self.n_regions}, got {arr.shape[1]}.")
        centered = arr - self.mean[None, :]
        if self.include_scalar_baseline:
            design = np.column_stack([self.basis, np.ones(self.n_regions, dtype=np.float64)])
        else:
            design = self.basis
        pinv = np.linalg.pinv(design)
        coords = centered @ pinv.T
        return coords[0] if single else coords

    def vjp(
        self,
        coeffs: np.ndarray,
        grad_regional: np.ndarray,
        *,
        mu_base: Optional[Union[float, np.ndarray]] = None,
        apply_clip: bool = True,
    ) -> np.ndarray:
        """Exact analytical pullback ``dL/d(coeffs)`` given ``dL/d(regional)``."""
        alpha, mu_arr, single = self._split_input(coeffs, mu_base=mu_base)
        g = np.asarray(grad_regional, dtype=np.float64)
        if g.ndim == 1:
            g = g[None, :]
        if g.shape != (alpha.shape[0], self.n_regions):
            raise ValueError(
                f"grad_regional shape {g.shape} != expected {(alpha.shape[0], self.n_regions)}."
            )
        pre = alpha @ self.basis.T + self.mean[None, :]
        if mu_arr is not None:
            pre = pre + mu_arr
        if apply_clip and (self.clip_low is not None or self.clip_high is not None):
            mask = np.ones_like(pre, dtype=bool)
            if self.clip_low is not None:
                mask &= pre > self.clip_low
            if self.clip_high is not None:
                mask &= pre < self.clip_high
            g = np.where(mask, g, 0.0)

        g_alpha = g @ self.basis  # (B, K)
        if mu_base is None and self.include_scalar_baseline and np.asarray(coeffs).shape[-1] == self.n_components + 1:
            g_mu = np.sum(g, axis=1, keepdims=True)
            out = np.hstack([g_alpha, g_mu])
        else:
            out = g_alpha
        return out[0] if single else out

    @classmethod
    def from_pca(
        cls,
        population_matrix: np.ndarray,
        n_components: int,
        *,
        center: bool = True,
        include_scalar_baseline: bool = True,
        clip_low: Optional[float] = None,
        clip_high: Optional[float] = None,
        region_labels: Optional[Sequence[str]] = None,
        param_name: str = "x0",
    ) -> "LinearParameterBasis":
        """Build a basis from the top ``n_components`` right singular vectors of ``(n_subj, n_regions)``."""
        x = np.asarray(population_matrix, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 1:
            raise ValueError(f"Expected 2D matrix (n_subj, n_regions), got {x.shape}.")
        k = int(n_components)
        max_k = min(x.shape[0], x.shape[1])
        if k <= 0 or k > max_k:
            raise ValueError(f"n_components={k} out of valid range [1, {max_k}].")
        mean = np.mean(x, axis=0) if center else np.zeros(x.shape[1], dtype=np.float64)
        xc = x - mean[None, :]
        _, s, vh = np.linalg.svd(xc, full_matrices=False)
        basis = vh[:k].T  # (n_regions, k)
        return cls(
            basis=basis,
            mean=mean if center else None,
            singular_values=s[:k],
            include_scalar_baseline=include_scalar_baseline,
            clip_low=clip_low,
            clip_high=clip_high,
            region_labels=region_labels,
            component_names=[f"{param_name}_pca_{i}" for i in range(k)],
            param_name=param_name,
        )

    @classmethod
    def from_sc_eigenvectors(
        cls,
        sc_matrix: np.ndarray,
        n_components: int,
        *,
        laplacian: bool = False,
        include_scalar_baseline: bool = True,
        clip_low: Optional[float] = None,
        clip_high: Optional[float] = None,
        region_labels: Optional[Sequence[str]] = None,
        param_name: str = "x0",
    ) -> "LinearParameterBasis":
        """Build a spatial basis from leading structural connectivity eigenvectors.

        If ``laplacian=False`` (default, matching CAP-VEP), selects the top
        ``n_components`` eigenvectors of the symmetrized structural connectivity
        matrix (largest eigenvalues). If ``laplacian=True``, selects the
        smoothest non-constant eigenvectors of the normalized graph Laplacian.
        """
        w = np.asarray(sc_matrix, dtype=np.float64)
        if w.ndim == 3:
            w = np.mean(w, axis=0)
        if w.ndim != 2 or w.shape[0] != w.shape[1]:
            raise ValueError(f"Expected square SC matrix (N, N) or (M, N, N), got {w.shape}.")
        w_sym = 0.5 * (w + w.T)
        nn = w_sym.shape[0]
        k = int(n_components)
        if k <= 0 or k > nn:
            raise ValueError(f"n_components={k} out of range [1, {nn}].")

        if laplacian:
            deg = np.sum(np.maximum(w_sym, 0.0), axis=1)
            inv_sqrt_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            lap = np.eye(nn) - (inv_sqrt_d[:, None] * w_sym) * inv_sqrt_d[None, :]
            lap = 0.5 * (lap + lap.T)
            evals, evecs = np.linalg.eigh(lap)
            start = 1 if nn > k else 0
            sel_vecs = evecs[:, start : start + k]
            sel_vals = np.maximum(evals[start : start + k], 1e-12)
        else:
            evals, evecs = np.linalg.eigh(w_sym)
            order = np.argsort(evals)[::-1][:k]
            sel_vecs = evecs[:, order]
            sel_vals = np.maximum(np.abs(evals[order]), 1e-12)

        return cls(
            basis=sel_vecs,
            mean=np.zeros(nn, dtype=np.float64),
            singular_values=sel_vals,
            include_scalar_baseline=include_scalar_baseline,
            clip_low=clip_low,
            clip_high=clip_high,
            region_labels=region_labels,
            component_names=[f"{param_name}_sc_{i}" for i in range(k)],
            param_name=param_name,
        )

    @classmethod
    def combine(
        cls,
        bases: Sequence["LinearParameterBasis"],
        *,
        orthonormalize: bool = False,
        include_scalar_baseline: Optional[bool] = None,
        clip_low: Optional[float] = None,
        clip_high: Optional[float] = None,
        param_name: Optional[str] = None,
    ) -> "LinearParameterBasis":
        """Concatenate multiple spatial bases (e.g. CAP-VEP's PCA + SC eigenvector basis)."""
        if not bases:
            raise ValueError("combine() requires at least one LinearParameterBasis.")
        nn = bases[0].n_regions
        for b in bases[1:]:
            if b.n_regions != nn:
                raise ValueError(f"Region count mismatch: {b.n_regions} != {nn}.")
        v = np.hstack([b.basis for b in bases])
        if orthonormalize:
            v, _ = np.linalg.qr(v, mode="reduced")
        sv = np.concatenate([b.singular_values for b in bases])
        names: list[str] = []
        for b in bases:
            names.extend(b.component_names)
        return cls(
            basis=v,
            mean=np.sum([b.mean for b in bases], axis=0),
            singular_values=sv,
            include_scalar_baseline=(
                bases[0].include_scalar_baseline
                if include_scalar_baseline is None
                else bool(include_scalar_baseline)
            ),
            clip_low=bases[0].clip_low if clip_low is None else clip_low,
            clip_high=bases[0].clip_high if clip_high is None else clip_high,
            region_labels=bases[0].region_labels,
            component_names=names,
            param_name=bases[0].param_name if param_name is None else param_name,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Save basis to a pure-NumPy ``.npz`` artifact."""
        out_path = Path(path)
        arrays: Dict[str, np.ndarray] = {
            "basis": np.asarray(self.basis, dtype=np.float64),
            "mean": np.asarray(self.mean, dtype=np.float64),
            "singular_values": np.asarray(self.singular_values, dtype=np.float64),
            "include_scalar_baseline": np.asarray(self.include_scalar_baseline),
            "has_clip_low": np.asarray(self.clip_low is not None),
            "clip_low": np.asarray(0.0 if self.clip_low is None else self.clip_low, dtype=np.float64),
            "has_clip_high": np.asarray(self.clip_high is not None),
            "clip_high": np.asarray(0.0 if self.clip_high is None else self.clip_high, dtype=np.float64),
            "component_names": np.asarray(self.component_names, dtype=str),
            "param_name": np.asarray(self.param_name),
        }
        if self.region_labels is not None:
            arrays["region_labels"] = np.asarray(self.region_labels, dtype=str)
        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LinearParameterBasis":
        """Load a :class:`LinearParameterBasis` from ``.npz``."""
        with np.load(Path(path), allow_pickle=False) as zf:
            files = set(zf.files)
            clip_low = float(zf["clip_low"].item()) if bool(zf["has_clip_low"].item()) else None
            clip_high = float(zf["clip_high"].item()) if bool(zf["has_clip_high"].item()) else None
            labels = zf["region_labels"].tolist() if "region_labels" in files else None
            return cls(
                basis=np.asarray(zf["basis"], dtype=np.float64),
                mean=np.asarray(zf["mean"], dtype=np.float64),
                singular_values=np.asarray(zf["singular_values"], dtype=np.float64),
                include_scalar_baseline=bool(zf["include_scalar_baseline"].item()),
                clip_low=clip_low,
                clip_high=clip_high,
                region_labels=labels,
                component_names=[str(x) for x in zf["component_names"].tolist()],
                param_name=str(zf["param_name"].item()),
            )


def leave_one_out_alignment(
    population_matrix: np.ndarray,
    n_components: int,
    *,
    center: bool = True,
) -> Dict[str, Any]:
    """Leave-one-out subspace alignment diagnostic (mean principal-angle cosine).

    Measures stability of a population PCA basis when each subject is excluded.
    """
    x = np.asarray(population_matrix, dtype=np.float64)
    n_subj = int(x.shape[0])
    if n_subj < 3:
        raise ValueError("leave_one_out_alignment requires at least 3 subjects.")
    full = LinearParameterBasis.from_pca(x, n_components, center=center).basis
    alignments = np.empty(n_subj, dtype=np.float64)
    for i in range(n_subj):
        sub = np.delete(x, i, axis=0)
        loo = LinearParameterBasis.from_pca(sub, n_components, center=center).basis
        svals = np.linalg.svd(full.T @ loo, compute_uv=False)
        alignments[i] = float(np.mean(np.clip(svals, 0.0, 1.0)))
    return {
        "per_subject": alignments,
        "mean": float(np.mean(alignments)),
        "std": float(np.std(alignments)),
        "min": float(np.min(alignments)),
    }
