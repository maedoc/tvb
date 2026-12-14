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
Cohort-Amortized Personalization (CAP) CrossCoder and privacy-safe
``LatentConnectome`` artifact support for The Virtual Brain.

Implements a pure-NumPy/BLAS multi-view linear autoencoder / variational
autoencoder (CrossCoder) over upper-triangular structural connectomes (weights
and optional paired tract lengths) across multiple anatomical parcellations,
with zero JAX or PyTorch runtime dependencies.

Serialization conforms to the shared v1.0 ``.npz`` artifact contract used by
``tvb.inference`` and ``tvb.mne``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes.connectivity import Connectivity
from tvb.inference.priors import MultivariateNormal

__all__ = [
    "FORMAT_VERSION",
    "TrainedArch",
    "CrossCoder",
    "LatentConnectome",
    "mat_to_triu",
    "triu_to_mat",
    "sweep_crosscoder",
]

FORMAT_VERSION = "1.0"
_LOGVAR_CLIP = (-15.0, 5.0)
_GRAD_CLIP = 5.0
_LOGIT_EPS = 1e-6


def _n_regions_from_triu(n_edges: int) -> int:
    """Recover matrix side length ``n`` from upper-triangular edge count ``n*(n-1)//2``."""
    n = int(round((1.0 + np.sqrt(1.0 + 8.0 * float(n_edges))) / 2.0))
    if n * (n - 1) // 2 != int(n_edges):
        raise ValueError(
            f"Edge count {n_edges} is not a valid strict upper-triangular size n*(n-1)//2."
        )
    return n


def mat_to_triu(mat: np.ndarray) -> np.ndarray:
    """Extract strict upper-triangular vectors from symmetric ``(..., n, n)`` matrices."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f"Expected square matrices (..., N, N), got shape {arr.shape}.")
    n = int(arr.shape[-1])
    iu, ju = np.triu_indices(n, k=1)
    return np.ascontiguousarray(arr[..., iu, ju])


def triu_to_mat(triu: np.ndarray) -> np.ndarray:
    """Fold flat upper-triangular vectors ``(..., d)`` into symmetric ``(..., n, n)`` matrices."""
    arr = np.asarray(triu)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    if arr.ndim < 2:
        raise ValueError(f"Expected at least 1D upper-triangular array, got shape {arr.shape}.")
    lead_shape = arr.shape[:-1]
    n_edges = int(arr.shape[-1])
    nn = _n_regions_from_triu(n_edges)
    flat = arr.reshape(-1, n_edges)
    iu, ju = np.triu_indices(nn, k=1)
    mat = np.zeros((flat.shape[0], nn, nn), dtype=arr.dtype)
    mat[:, iu, ju] = flat
    mat[:, ju, iu] = flat
    out = mat.reshape(lead_shape + (nn, nn))
    return out[0] if squeeze else out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _normalize_view(
    data: np.ndarray, normalize: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Normalize flat upper-tri data ``(N, d)`` returning ``(norm, mean, std_vec, scale)``."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D view array (N, d), got shape {arr.shape}.")
    d = int(arr.shape[1])
    ntype = str(normalize).strip().lower()
    if ntype not in ("center", "zscore", "logit", "none"):
        raise ValueError(
            f"Unsupported normalize mode {normalize!r}; expected 'center', 'zscore', 'logit', or 'none'."
        )
    scale = 1.0
    if ntype == "zscore":
        mean = np.mean(arr, axis=0)
        centered = arr - mean
        s = float(np.std(centered) + 1e-9)
        std_vec = np.full(d, s, dtype=np.float64)
        norm = centered / std_vec
    elif ntype == "center":
        mean = np.mean(arr, axis=0)
        std_vec = np.ones(d, dtype=np.float64)
        norm = arr - mean
    elif ntype == "logit":
        if np.any(arr < 0.0):
            raise ValueError(
                "CrossCoder 'logit' normalization requires non-negative input values."
            )
        scale = float(np.max(arr))
        if scale <= 0.0:
            scale = 1.0
        x = (arr / (scale + 1e-9)) * (1.0 - 2.0 * _LOGIT_EPS) + _LOGIT_EPS
        x = np.clip(x, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
        logits = np.log(x / (1.0 - x))
        mean = np.mean(logits, axis=0)
        s = float(np.std(logits) + 1e-9)
        std_vec = np.full(d, s, dtype=np.float64)
        norm = (logits - mean) / std_vec
    else:
        mean = np.zeros(d, dtype=np.float64)
        std_vec = np.ones(d, dtype=np.float64)
        norm = arr.copy()
    return np.ascontiguousarray(norm), mean, std_vec, float(scale)


def _apply_view_norm(
    raw: np.ndarray, ntype: str, mean: np.ndarray, std: np.ndarray, scale: float
) -> np.ndarray:
    """Apply saved per-view normalization to new raw upper-tri connectomes."""
    arr = np.asarray(raw, dtype=np.float64)
    if ntype == "logit":
        x = (arr / (float(scale) + 1e-9)) * (1.0 - 2.0 * _LOGIT_EPS) + _LOGIT_EPS
        x = np.clip(x, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
        logits = np.log(x / (1.0 - x))
        return (logits - mean) / std
    if ntype == "none":
        return arr.copy()
    return (arr - mean) / std


def _denorm(
    flat: np.ndarray,
    ntype: str,
    mean: np.ndarray,
    std: np.ndarray,
    scale: float,
    nonneg: bool,
) -> np.ndarray:
    """Invert per-view normalization."""
    arr = np.asarray(flat, dtype=np.float64)
    if ntype == "logit":
        probs = _sigmoid(arr * std + mean)
        out = (probs - _LOGIT_EPS) / (1.0 - 2.0 * _LOGIT_EPS) * float(scale)
    elif ntype == "none":
        out = arr.copy()
    else:
        out = arr * std + mean
    if nonneg:
        out = np.maximum(out, 0.0)
    return out


def _denorm_deriv(
    flat: np.ndarray,
    ntype: str,
    mean: np.ndarray,
    std: np.ndarray,
    scale: float,
    nonneg: bool,
) -> np.ndarray:
    """Elementwise derivative ``d(denorm(flat)) / d(flat)`` for exact VJP pullback."""
    arr = np.asarray(flat, dtype=np.float64)
    if ntype == "logit":
        u = arr * std + mean
        probs = _sigmoid(u)
        pre = (probs - _LOGIT_EPS) / (1.0 - 2.0 * _LOGIT_EPS) * float(scale)
        deriv = (
            probs * (1.0 - probs) * std * (float(scale) / (1.0 - 2.0 * _LOGIT_EPS))
        )
    elif ntype == "none":
        pre = arr
        deriv = np.ones_like(arr, dtype=np.float64)
    else:
        pre = arr * std + mean
        deriv = np.broadcast_to(np.asarray(std, dtype=np.float64), arr.shape).copy()
    if nonneg:
        deriv = np.where(pre > 0.0, deriv, 0.0)
    return deriv


def _xavier(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    return rng.standard_normal(shape) * np.sqrt(float(scale) / float(shape[0]))


def _pairwise_sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance matrix between rows of ``a`` and ``b``."""
    a2 = np.sum(a * a, axis=-1, keepdims=True)
    b2 = np.sum(b * b, axis=-1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)


@dataclass
class _AdamState:
    m: List[np.ndarray]
    v: List[np.ndarray]
    t: int = 0


def _adam_init(params: Sequence[np.ndarray]) -> _AdamState:
    return _AdamState(
        m=[np.zeros_like(p, dtype=np.float64) for p in params],
        v=[np.zeros_like(p, dtype=np.float64) for p in params],
        t=0,
    )


def _adam_step(
    params: List[np.ndarray],
    grads: Sequence[np.ndarray],
    state: _AdamState,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    grad_clip: float = _GRAD_CLIP,
) -> None:
    state.t += 1
    bc1 = 1.0 - beta1 ** state.t
    bc2 = 1.0 - beta2 ** state.t
    step_lr = lr * np.sqrt(bc2) / bc1
    for p, g, m, v in zip(params, grads, state.m, state.v):
        gc = np.clip(g, -grad_clip, grad_clip)
        m *= beta1
        m += (1.0 - beta1) * gc
        v *= beta2
        v += (1.0 - beta2) * (gc * gc)
        p -= step_lr * m / (np.sqrt(v) + eps)


@dataclass
class _ViewWeights:
    """Linear weights for one parcellation view in a trained CrossCoder."""

    w_enc: np.ndarray  # (d, K) — w_mu in variational mode
    b_enc: np.ndarray  # (K,)
    w_dec: np.ndarray  # (K, d)
    b_dec: np.ndarray  # (d,)
    w_lv: Optional[np.ndarray] = None  # (d, K)
    b_lv: Optional[np.ndarray] = None  # (K,)
    w_dec_len: Optional[np.ndarray] = None  # (K, d)
    b_dec_len: Optional[np.ndarray] = None  # (d,)


@dataclass
class TrainedArch:
    """One trained CrossCoder architecture at latent dimension ``nlat``."""

    nlat: int
    views: List[_ViewWeights]
    history: Dict[str, Any] = field(default_factory=dict)
    variational: bool = False


class LatentConnectome:
    """Privacy-safe, pure-NumPy multi-atlas latent connectome artifact.

    Stores only learned CrossCoder linear maps, per-view normalization
    statistics, cohort latent prior ``N(prior_mean, prior_cov)``, and optional
    verified ROI labels and paired tract-length decoders. No raw subject
    connectomes are retained.

    Conforms to the shared v1.0 ``.npz`` artifact contract compatible with
    ``tvb.mne.connectome.LatentConnectome``.
    """

    def __init__(
        self,
        parcs: Sequence[str],
        nlat: int,
        mode: str,
        prior_mean: np.ndarray,
        prior_cov: np.ndarray,
        *,
        w_dec: Sequence[np.ndarray],
        b_dec: Sequence[np.ndarray],
        means: Sequence[np.ndarray],
        stds: Sequence[np.ndarray],
        norm_types: Sequence[str],
        scales: Optional[Sequence[float]] = None,
        nonneg: Optional[Sequence[bool]] = None,
        w_enc: Optional[Sequence[Optional[np.ndarray]]] = None,
        b_enc: Optional[Sequence[Optional[np.ndarray]]] = None,
        w_lv: Optional[Sequence[Optional[np.ndarray]]] = None,
        b_lv: Optional[Sequence[Optional[np.ndarray]]] = None,
        labels: Optional[Sequence[Optional[np.ndarray]]] = None,
        w_dec_len: Optional[Sequence[Optional[np.ndarray]]] = None,
        b_dec_len: Optional[Sequence[Optional[np.ndarray]]] = None,
        means_len: Optional[Sequence[Optional[np.ndarray]]] = None,
        stds_len: Optional[Sequence[Optional[np.ndarray]]] = None,
        norm_types_len: Optional[Sequence[str]] = None,
        scales_len: Optional[Sequence[float]] = None,
        nonneg_len: Optional[Sequence[bool]] = None,
    ) -> None:
        self.parcs = [str(p) for p in parcs]
        n_views = len(self.parcs)
        if n_views == 0:
            raise ValueError("LatentConnectome requires at least one parcellation view.")
        self.nlat = int(nlat)
        self.mode = str(mode).strip().lower()
        if self.mode not in ("deterministic", "variational"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'deterministic' or 'variational'.")

        self.prior_mean = np.asarray(prior_mean, dtype=np.float64).reshape(self.nlat)
        self.prior_cov = np.asarray(prior_cov, dtype=np.float64).reshape(self.nlat, self.nlat)

        self.w_dec = [np.asarray(a, dtype=np.float64) for a in w_dec]
        self.b_dec = [np.asarray(a, dtype=np.float64).reshape(-1) for a in b_dec]
        self.means = [np.asarray(a, dtype=np.float64).reshape(-1) for a in means]
        self.stds = [np.asarray(a, dtype=np.float64).reshape(-1) for a in stds]
        self.norm_types = [str(nt).strip().lower() for nt in norm_types]
        self.scales = (
            [float(s) for s in scales] if scales is not None else [1.0] * n_views
        )
        self.nonneg = (
            [bool(v) for v in nonneg] if nonneg is not None else [False] * n_views
        )

        self.w_enc: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64) for a in w_enc]
            if w_enc is not None
            else [None] * n_views
        )
        self.b_enc: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64).reshape(self.nlat) for a in b_enc]
            if b_enc is not None
            else [None] * n_views
        )
        self.w_lv: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64) for a in w_lv]
            if w_lv is not None
            else [None] * n_views
        )
        self.b_lv: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64).reshape(self.nlat) for a in b_lv]
            if b_lv is not None
            else [None] * n_views
        )
        self.labels: List[Optional[np.ndarray]] = (
            [None if lb is None else np.asarray(lb, dtype=str) for lb in labels]
            if labels is not None
            else [None] * n_views
        )

        self.has_lengths = bool(
            w_dec_len is not None and any(a is not None for a in w_dec_len)
        )
        self.w_dec_len: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64) for a in w_dec_len]
            if w_dec_len is not None
            else [None] * n_views
        )
        self.b_dec_len: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64).reshape(-1) for a in b_dec_len]
            if b_dec_len is not None
            else [None] * n_views
        )
        self.means_len: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64).reshape(-1) for a in means_len]
            if means_len is not None
            else [None] * n_views
        )
        self.stds_len: List[Optional[np.ndarray]] = (
            [None if a is None else np.asarray(a, dtype=np.float64).reshape(-1) for a in stds_len]
            if stds_len is not None
            else [None] * n_views
        )
        self.norm_types_len = (
            [str(nt).strip().lower() for nt in norm_types_len]
            if norm_types_len is not None
            else ["zscore"] * n_views
        )
        self.scales_len = (
            [float(s) for s in scales_len] if scales_len is not None else [1.0] * n_views
        )
        self.nonneg_len = (
            [bool(v) for v in nonneg_len] if nonneg_len is not None else [True] * n_views
        )

        for i in range(n_views):
            d = self.b_dec[i].size
            if self.w_dec[i].shape != (self.nlat, d):
                raise ValueError(
                    f"View {self.parcs[i]!r}: w_dec shape {self.w_dec[i].shape} != ({self.nlat}, {d})."
                )
            if self.means[i].size != d or self.stds[i].size != d:
                raise ValueError(
                    f"View {self.parcs[i]!r}: mean/std lengths must equal edge count {d}."
                )
            nn = _n_regions_from_triu(d)
            if self.labels[i] is not None and self.labels[i].size != nn:
                raise ValueError(
                    f"View {self.parcs[i]!r}: labels length {self.labels[i].size} != {nn} regions."
                )

    @property
    def variational(self) -> bool:
        return self.mode == "variational"

    def _parc_index(self, parc: Union[str, int]) -> int:
        if isinstance(parc, (int, np.integer)):
            idx = int(parc)
            if idx < 0 or idx >= len(self.parcs):
                raise IndexError(f"Parcellation index {idx} out of range [0, {len(self.parcs)}).")
            return idx
        try:
            return self.parcs.index(str(parc))
        except ValueError as exc:
            raise KeyError(
                f"Unknown parcellation {parc!r}; available: {self.parcs}."
            ) from exc

    def n_regions(self, parc: Union[str, int]) -> int:
        idx = self._parc_index(parc)
        return _n_regions_from_triu(int(self.b_dec[idx].size))

    def n_edges(self, parc: Union[str, int]) -> int:
        idx = self._parc_index(parc)
        return int(self.b_dec[idx].size)

    def region_labels(self, parc: Union[str, int]) -> np.ndarray:
        idx = self._parc_index(parc)
        lb = self.labels[idx]
        if lb is not None:
            return lb.copy()
        nn = self.n_regions(idx)
        return np.array([f"R{k:03d}" for k in range(nn)], dtype=str)

    def prior(
        self,
        names: Optional[Sequence[str]] = None,
        prefix: str = "z_sc",
    ) -> MultivariateNormal:
        """Return the cohort latent prior ``N(prior_mean, prior_cov)``."""
        if names is None:
            names = [f"{prefix}_{k}" for k in range(self.nlat)]
        return MultivariateNormal(self.prior_mean, self.prior_cov, names=names)

    def encode(
        self,
        weights: np.ndarray,
        parc: Union[str, int],
        *,
        sample: bool = False,
        seed: Optional[int] = None,
        return_logvar: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Encode square ``(..., N, N)`` or flat ``(..., d)`` connectomes into latent space."""
        idx = self._parc_index(parc)
        if self.w_enc[idx] is None or self.b_enc[idx] is None:
            raise RuntimeError(
                f"View {self.parcs[idx]!r} has no encoder weights (decoder-only bundle)."
            )
        arr = np.asarray(weights, dtype=np.float64)
        d = self.n_edges(idx)
        nn = self.n_regions(idx)
        if arr.ndim >= 2 and arr.shape[-2:] == (nn, nn):
            flat = mat_to_triu(arr)
            single = arr.ndim == 2
        elif arr.shape[-1] == d:
            flat = arr
            single = arr.ndim == 1
        else:
            raise ValueError(
                f"Expected shape (..., {nn}, {nn}) or (..., {d}) for {self.parcs[idx]!r}, got {arr.shape}."
            )
        if single:
            flat = flat[None, :]
        norm = _apply_view_norm(
            flat, self.norm_types[idx], self.means[idx], self.stds[idx], self.scales[idx]
        )
        mu = norm @ self.w_enc[idx] + self.b_enc[idx]
        if self.variational and self.w_lv[idx] is not None and self.b_lv[idx] is not None:
            lv = np.clip(norm @ self.w_lv[idx] + self.b_lv[idx], *_LOGVAR_CLIP)
            if return_logvar:
                return (mu[0], lv[0]) if single else (mu, lv)
            if sample:
                rng = np.random.default_rng(42 if seed is None else int(seed))
                z = mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)
                return z[0] if single else z
        elif return_logvar:
            zeros = np.full_like(mu, -np.inf)
            return (mu[0], zeros[0]) if single else (mu, zeros)
        return mu[0] if single else mu

    def decode_flat(
        self,
        z: np.ndarray,
        parc: Union[str, int],
        *,
        raw: bool = False,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Decode latent vector(s) ``(..., K)`` into flat upper-triangular edge weights."""
        idx = self._parc_index(parc)
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(f"Expected latent dim {self.nlat}, got shape {z_arr.shape}.")
        rec = z_arr @ self.w_dec[idx] + self.b_dec[idx]
        if raw:
            return rec
        nonneg = self.nonneg[idx] if clip_positive is None else bool(clip_positive)
        return _denorm(
            rec, self.norm_types[idx], self.means[idx], self.stds[idx], self.scales[idx], nonneg
        )

    def decode_weights(
        self,
        z: np.ndarray,
        parc: Union[str, int],
        *,
        clip_positive: Optional[bool] = None,
        normalize_max: bool = False,
    ) -> np.ndarray:
        """Decode latent vector(s) ``(..., K)`` into symmetric ``(..., N, N)`` weight matrices."""
        flat = self.decode_flat(z, parc, raw=False, clip_positive=clip_positive)
        mat = triu_to_mat(flat)
        if normalize_max:
            mx = np.max(mat, axis=(-2, -1), keepdims=True)
            mat = np.where(mx > 0.0, mat / np.where(mx > 0.0, mx, 1.0), mat)
        return mat

    def decode_lengths_flat(
        self,
        z: np.ndarray,
        parc: Union[str, int],
        *,
        raw: bool = False,
    ) -> np.ndarray:
        """Decode latent vector(s) ``(..., K)`` into flat upper-triangular tract lengths (mm)."""
        idx = self._parc_index(parc)
        if self.w_dec_len[idx] is None or self.b_dec_len[idx] is None:
            raise RuntimeError(f"View {self.parcs[idx]!r} has no paired tract-length decoder.")
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(f"Expected latent dim {self.nlat}, got shape {z_arr.shape}.")
        rec = z_arr @ self.w_dec_len[idx] + self.b_dec_len[idx]
        if raw:
            return rec
        return _denorm(
            rec,
            self.norm_types_len[idx],
            self.means_len[idx],
            self.stds_len[idx],
            self.scales_len[idx],
            self.nonneg_len[idx],
        )

    def decode_lengths(self, z: np.ndarray, parc: Union[str, int]) -> np.ndarray:
        """Decode latent vector(s) ``(..., K)`` into symmetric ``(..., N, N)`` tract lengths (mm)."""
        return triu_to_mat(self.decode_lengths_flat(z, parc, raw=False))

    def decode_connectivity(
        self,
        z: np.ndarray,
        parc: Union[str, int],
        *,
        speed: float = 3.0,
        clip_positive: Optional[bool] = True,
        normalize_max: bool = False,
        default_tract_length: float = 10.0,
    ) -> Connectivity:
        """Decode a single latent vector ``(K,)`` into a configured TVB ``Connectivity``."""
        z1 = np.asarray(z, dtype=np.float64).reshape(-1)
        if z1.size != self.nlat:
            raise ValueError(f"decode_connectivity expects 1D z of length {self.nlat}, got {z1.shape}.")
        idx = self._parc_index(parc)
        w = self.decode_weights(z1, idx, clip_positive=clip_positive, normalize_max=normalize_max)
        nn = w.shape[0]
        if self.w_dec_len[idx] is not None:
            tl = self.decode_lengths(z1, idx)
        else:
            tl = np.full((nn, nn), float(default_tract_length), dtype=np.float64)
            np.fill_diagonal(tl, 0.0)
        labels = self.region_labels(idx)
        centres = np.zeros((nn, 3), dtype=np.float64)
        conn = Connectivity(
            weights=w,
            tract_lengths=tl,
            region_labels=labels,
            centres=centres,
            speed=np.array([float(speed)], dtype=np.float64),
            undirected=True,
        )
        conn.configure()
        return conn

    def translate(
        self,
        weights: np.ndarray,
        src_parc: Union[str, int],
        dst_parc: Union[str, int],
        *,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Translate connectome(s) from ``src_parc`` to ``dst_parc`` via the shared latent space."""
        z = self.encode(weights, src_parc, sample=False)
        return self.decode_weights(z, dst_parc, clip_positive=clip_positive)

    def vjp_flat(
        self,
        z: np.ndarray,
        grad_flat: np.ndarray,
        parc: Union[str, int],
        *,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Exact analytical pullback ``dL/dz`` given ``dL/d(weights_triu)``."""
        idx = self._parc_index(parc)
        z_arr = np.asarray(z, dtype=np.float64)
        g_arr = np.asarray(grad_flat, dtype=np.float64)
        rec = z_arr @ self.w_dec[idx] + self.b_dec[idx]
        nonneg = self.nonneg[idx] if clip_positive is None else bool(clip_positive)
        d_denorm = _denorm_deriv(
            rec, self.norm_types[idx], self.means[idx], self.stds[idx], self.scales[idx], nonneg
        )
        return (g_arr * d_denorm) @ self.w_dec[idx].T

    def vjp_weights(
        self,
        z: np.ndarray,
        grad_weights: np.ndarray,
        parc: Union[str, int],
        *,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Exact analytical pullback ``dL/dz`` given ``dL/dW`` for symmetric ``W = triu_to_mat(flat)``."""
        idx = self._parc_index(parc)
        nn = self.n_regions(idx)
        g_mat = np.asarray(grad_weights, dtype=np.float64)
        if g_mat.ndim < 2 or g_mat.shape[-2:] != (nn, nn):
            raise ValueError(
                f"Expected grad_weights shape (..., {nn}, {nn}) for {self.parcs[idx]!r}, got {g_mat.shape}."
            )
        # Because W[i, j] = W[j, i] = flat[k], dL/d(flat[k]) = g_mat[i, j] + g_mat[j, i].
        g_sym = g_mat + np.swapaxes(g_mat, -1, -2)
        g_flat = mat_to_triu(g_sym)
        return self.vjp_flat(z, g_flat, idx, clip_positive=clip_positive)

    def sample_connectome_pool(
        self,
        n: int,
        parc: Union[str, int],
        *,
        seed: int = 42,
        clip_positive: Optional[bool] = True,
        normalize_max: bool = False,
        include_lengths: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Sample ``n`` synthetic cohort connectomes from the latent MVN prior."""
        z = self.prior().sample(int(n), seed=int(seed))
        w = self.decode_weights(z, parc, clip_positive=clip_positive, normalize_max=normalize_max)
        if include_lengths:
            tl = self.decode_lengths(z, parc)
            return w, tl
        return w

    def save(self, path: Union[str, Path], *, include_encoders: bool = True) -> Path:
        """Save to the shared v1.0 ``.npz`` CrossCoder artifact format."""
        out_path = Path(path)
        n_views = len(self.parcs)
        arrays: Dict[str, np.ndarray] = {
            "format_version": np.asarray(FORMAT_VERSION),
            "parcs": np.asarray(self.parcs, dtype=str),
            "nlat": np.asarray(self.nlat, dtype=np.int32),
            "mode": np.asarray(self.mode),
            "norm": np.asarray(self.norm_types[0]),
            "nonneg": np.asarray(bool(self.nonneg[0])),
            "prior_mean": np.asarray(self.prior_mean, dtype=np.float32),
            "prior_cov": np.asarray(self.prior_cov, dtype=np.float32),
            "has_lengths": np.asarray(bool(self.has_lengths)),
            "norm_types": np.asarray(self.norm_types, dtype=str),
            "scales": np.asarray(self.scales, dtype=np.float32),
            "nonneg_views": np.asarray(self.nonneg, dtype=bool),
        }
        if self.has_lengths:
            arrays["norm_types_len"] = np.asarray(self.norm_types_len, dtype=str)
            arrays["scales_len"] = np.asarray(self.scales_len, dtype=np.float32)
            arrays["nonneg_len"] = np.asarray(self.nonneg_len, dtype=bool)

        for i in range(n_views):
            if include_encoders and self.w_enc[i] is not None and self.b_enc[i] is not None:
                arrays[f"w_enc__{i}"] = np.asarray(self.w_enc[i], dtype=np.float32)
                arrays[f"b_enc__{i}"] = np.asarray(self.b_enc[i], dtype=np.float32)
                if self.variational and self.w_lv[i] is not None and self.b_lv[i] is not None:
                    arrays[f"w_lv__{i}"] = np.asarray(self.w_lv[i], dtype=np.float32)
                    arrays[f"b_lv__{i}"] = np.asarray(self.b_lv[i], dtype=np.float32)
            arrays[f"w_dec__{i}"] = np.asarray(self.w_dec[i], dtype=np.float32)
            arrays[f"b_dec__{i}"] = np.asarray(self.b_dec[i], dtype=np.float32)
            arrays[f"mean__{i}"] = np.asarray(self.means[i], dtype=np.float32)
            arrays[f"std__{i}"] = np.asarray(self.stds[i], dtype=np.float32)
            if self.labels[i] is not None:
                arrays[f"labels__{i}"] = np.asarray(self.labels[i], dtype=str)
            if self.w_dec_len[i] is not None and self.b_dec_len[i] is not None:
                arrays[f"w_dec_len__{i}"] = np.asarray(self.w_dec_len[i], dtype=np.float32)
                arrays[f"b_dec_len__{i}"] = np.asarray(self.b_dec_len[i], dtype=np.float32)
                arrays[f"mean_len__{i}"] = np.asarray(self.means_len[i], dtype=np.float32)
                arrays[f"std_len__{i}"] = np.asarray(self.stds_len[i], dtype=np.float32)

        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LatentConnectome":
        """Load a v1.0 ``.npz`` CrossCoder artifact (strictly ``allow_pickle=False``)."""
        with np.load(Path(path), allow_pickle=False) as zf:
            files = set(zf.files)
            ver = str(zf["format_version"].item()) if "format_version" in files else "1.0"
            if ver != "1.0":
                raise ValueError(f"Unsupported LatentConnectome format_version {ver!r}.")
            parcs = [str(p) for p in zf["parcs"].tolist()]
            n_views = len(parcs)
            nlat = int(zf["nlat"].item())
            mode = str(zf["mode"].item())
            default_norm = str(zf["norm"].item()) if "norm" in files else "center"
            default_nonneg = bool(zf["nonneg"].item()) if "nonneg" in files else False
            prior_mean = np.asarray(zf["prior_mean"], dtype=np.float64)
            prior_cov = np.asarray(zf["prior_cov"], dtype=np.float64)

            norm_types = (
                [str(x) for x in zf["norm_types"].tolist()]
                if "norm_types" in files
                else [default_norm] * n_views
            )
            scales = (
                [float(x) for x in zf["scales"].tolist()]
                if "scales" in files
                else [1.0] * n_views
            )
            nonneg = (
                [bool(x) for x in zf["nonneg_views"].tolist()]
                if "nonneg_views" in files
                else [default_nonneg] * n_views
            )
            norm_types_len = (
                [str(x) for x in zf["norm_types_len"].tolist()]
                if "norm_types_len" in files
                else [default_norm] * n_views
            )
            scales_len = (
                [float(x) for x in zf["scales_len"].tolist()]
                if "scales_len" in files
                else [1.0] * n_views
            )
            nonneg_len = (
                [bool(x) for x in zf["nonneg_len"].tolist()]
                if "nonneg_len" in files
                else [True] * n_views
            )

            w_enc, b_enc, w_lv, b_lv = [], [], [], []
            w_dec, b_dec, means, stds, labels = [], [], [], [], []
            w_dec_len, b_dec_len, means_len, stds_len = [], [], [], []

            for i in range(n_views):
                w_enc.append(np.asarray(zf[f"w_enc__{i}"], dtype=np.float64) if f"w_enc__{i}" in files else None)
                b_enc.append(np.asarray(zf[f"b_enc__{i}"], dtype=np.float64) if f"b_enc__{i}" in files else None)
                w_lv.append(np.asarray(zf[f"w_lv__{i}"], dtype=np.float64) if f"w_lv__{i}" in files else None)
                b_lv.append(np.asarray(zf[f"b_lv__{i}"], dtype=np.float64) if f"b_lv__{i}" in files else None)
                w_dec.append(np.asarray(zf[f"w_dec__{i}"], dtype=np.float64))
                b_dec.append(np.asarray(zf[f"b_dec__{i}"], dtype=np.float64))
                means.append(np.asarray(zf[f"mean__{i}"], dtype=np.float64))
                stds.append(np.asarray(zf[f"std__{i}"], dtype=np.float64))
                labels.append(np.asarray(zf[f"labels__{i}"], dtype=str) if f"labels__{i}" in files else None)

                if f"w_dec_len__{i}" in files:
                    w_dec_len.append(np.asarray(zf[f"w_dec_len__{i}"], dtype=np.float64))
                    b_dec_len.append(np.asarray(zf[f"b_dec_len__{i}"], dtype=np.float64))
                    means_len.append(np.asarray(zf[f"mean_len__{i}"], dtype=np.float64))
                    stds_len.append(np.asarray(zf[f"std_len__{i}"], dtype=np.float64))
                else:
                    w_dec_len.append(None)
                    b_dec_len.append(None)
                    means_len.append(None)
                    stds_len.append(None)

        return cls(
            parcs=parcs,
            nlat=nlat,
            mode=mode,
            prior_mean=prior_mean,
            prior_cov=prior_cov,
            w_dec=w_dec,
            b_dec=b_dec,
            means=means,
            stds=stds,
            norm_types=norm_types,
            scales=scales,
            nonneg=nonneg,
            w_enc=w_enc,
            b_enc=b_enc,
            w_lv=w_lv,
            b_lv=b_lv,
            labels=labels,
            w_dec_len=w_dec_len,
            b_dec_len=b_dec_len,
            means_len=means_len,
            stds_len=stds_len,
            norm_types_len=norm_types_len,
            scales_len=scales_len,
            nonneg_len=nonneg_len,
        )


class CrossCoder:
    """Multi-view linear CrossCoder over upper-triangular connectome cohorts.

    Supports both deterministic linear autoencoders and variational linear
    autoencoders (``MSE + beta(t) * KL``) with exact analytical gradients in
    pure NumPy/BLAS, optional paired tract-length decoders, subject
    fingerprinting diagnostics (confusion matrix), Law-of-Total-Variance
    cohort MVN prior estimation, and privacy-safe export to
    :class:`LatentConnectome` (v1.0 ``.npz``).
    """

    def __init__(self, variational: bool = True) -> None:
        self.variational = bool(variational)
        self.conns: List[np.ndarray] = []
        self.means: List[np.ndarray] = []
        self.stds: List[np.ndarray] = []
        self.scales: List[float] = []
        self.parcs: List[str] = []
        self.norm_types: List[str] = []
        self.nonneg: List[bool] = []
        self.labels: List[Optional[np.ndarray]] = []

        # Optional paired tract-length views (same subject ordering, decoded from shared z)
        self.lengths: List[Optional[np.ndarray]] = []
        self.means_len: List[Optional[np.ndarray]] = []
        self.stds_len: List[Optional[np.ndarray]] = []
        self.scales_len: List[float] = []
        self.norm_types_len: List[str] = []
        self.nonneg_len: List[bool] = []

        self.tts: Optional[int] = None
        self.archs: List[TrainedArch] = []

    @classmethod
    def from_numpy_array(
        cls,
        weights: np.ndarray,
        *,
        tts: Optional[int] = None,
        parc: str = "Schaefer-17Networks",
        variational: bool = False,
        normalize: str = "center",
        nonneg: bool = True,
        lengths: Optional[np.ndarray] = None,
        labels: Optional[Sequence[str]] = None,
    ) -> "CrossCoder":
        """Build a single-view CrossCoder from an ``(ns, nn, nn)`` connectome stack."""
        arr = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
            raise ValueError(f"Expected weights shape (ns, nn, nn), got {arr.shape}.")
        ns, nn, _ = arr.shape
        cc = cls(variational=variational)
        cc.tts = int(tts) if tts is not None else max(1, ns // 2)
        cc.add_view(
            arr,
            f"{nn}-{parc}",
            normalize=normalize,
            nonneg=nonneg,
            lengths=lengths,
            labels=labels,
        )
        return cc

    def add_view(
        self,
        data: np.ndarray,
        parc_name: str,
        *,
        normalize: str = "zscore",
        nonneg: bool = False,
        lengths: Optional[np.ndarray] = None,
        normalize_lengths: str = "zscore",
        nonneg_lengths: bool = True,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        """Register a parcellation view from ``(ns, nn, nn)`` matrices or ``(ns, d)`` upper-tri vectors."""
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 3:
            if arr.shape[1] != arr.shape[2]:
                raise ValueError(f"3D connectome array must be square, got {arr.shape}.")
            flat = mat_to_triu(arr)
        elif arr.ndim == 2:
            _n_regions_from_triu(arr.shape[1])
            flat = arr
        else:
            raise ValueError(f"Expected 2D (ns, d) or 3D (ns, nn, nn) view data, got {arr.shape}.")

        if self.conns and flat.shape[0] != self.conns[0].shape[0]:
            raise ValueError(
                f"View {parc_name!r} has {flat.shape[0]} subjects, expected {self.conns[0].shape[0]}."
            )
        if parc_name in self.parcs:
            raise ValueError(f"Duplicate parcellation view {parc_name!r}.")

        norm, mean, std_vec, scale = _normalize_view(flat, normalize)
        nn = _n_regions_from_triu(flat.shape[1])
        lb_arr = None
        if labels is not None:
            lb_arr = np.asarray(list(labels), dtype=str)
            if lb_arr.size != nn:
                raise ValueError(
                    f"View {parc_name!r}: expected {nn} region labels, got {lb_arr.size}."
                )

        if lengths is not None:
            l_arr = np.asarray(lengths, dtype=np.float64)
            l_flat = mat_to_triu(l_arr) if l_arr.ndim == 3 else l_arr
            if l_flat.shape != flat.shape:
                raise ValueError(
                    f"View {parc_name!r}: lengths flat shape {l_flat.shape} != weights flat shape {flat.shape}."
                )
            l_norm, l_mean, l_std, l_scale = _normalize_view(l_flat, normalize_lengths)
        else:
            l_norm, l_mean, l_std, l_scale = None, None, None, 1.0

        self.conns.append(norm)
        self.means.append(mean)
        self.stds.append(std_vec)
        self.scales.append(scale)
        self.parcs.append(str(parc_name))
        self.norm_types.append(str(normalize).strip().lower())
        self.nonneg.append(bool(nonneg))
        self.labels.append(lb_arr)

        self.lengths.append(l_norm)
        self.means_len.append(l_mean)
        self.stds_len.append(l_std)
        self.scales_len.append(l_scale)
        self.norm_types_len.append(str(normalize_lengths).strip().lower())
        self.nonneg_len.append(bool(nonneg_lengths))

    @property
    def n_views(self) -> int:
        return len(self.conns)

    @property
    def n_subjects(self) -> int:
        return int(self.conns[0].shape[0]) if self.conns else 0

    @property
    def arch(self) -> List[int]:
        """List of trained latent dimensions."""
        return [a.nlat for a in self.archs]

    def shuffle(self, seed: Optional[int] = 42) -> np.ndarray:
        """Atomically permute subject order across all views and paired tract lengths."""
        if not self.conns:
            raise ValueError("Cannot shuffle an empty CrossCoder.")
        n = self.conns[0].shape[0]
        rng = np.random.default_rng(42 if seed is None else int(seed))
        perm = rng.permutation(n)
        self.conns = [c[perm] for c in self.conns]
        self.lengths = [None if l is None else l[perm] for l in self.lengths]
        return perm

    def _init_views(self, nlat: int, rng: np.random.Generator) -> List[_ViewWeights]:
        views: List[_ViewWeights] = []
        for idx, c in enumerate(self.conns):
            d = int(c.shape[1])
            if self.variational:
                w_enc = _xavier(rng, (d, nlat), scale=1.0)
                b_enc = np.zeros(nlat, dtype=np.float64)
                w_lv = _xavier(rng, (d, nlat), scale=1e-4)
                b_lv = np.full(nlat, -10.0, dtype=np.float64)
                w_dec = _xavier(rng, (nlat, d), scale=1.0)
                b_dec = np.zeros(d, dtype=np.float64)
            else:
                w_enc = _xavier(rng, (d, nlat), scale=1e-4)
                b_enc = np.zeros(nlat, dtype=np.float64)
                w_lv = None
                b_lv = None
                w_dec = _xavier(rng, (nlat, d), scale=1e-4)
                b_dec = np.zeros(d, dtype=np.float64)

            if self.lengths[idx] is not None:
                scale_l = 1.0 if self.variational else 1e-4
                w_dec_len = _xavier(rng, (nlat, d), scale=scale_l)
                b_dec_len = np.zeros(d, dtype=np.float64)
            else:
                w_dec_len = None
                b_dec_len = None

            views.append(
                _ViewWeights(
                    w_enc=w_enc,
                    b_enc=b_enc,
                    w_dec=w_dec,
                    b_dec=b_dec,
                    w_lv=w_lv,
                    b_lv=b_lv,
                    w_dec_len=w_dec_len,
                    b_dec_len=b_dec_len,
                )
            )
        return views

    def _collect_params(self, views: List[_ViewWeights]) -> List[np.ndarray]:
        params: List[np.ndarray] = []
        for vw in views:
            params.extend([vw.w_enc, vw.b_enc, vw.w_dec, vw.b_dec])
            if vw.w_lv is not None and vw.b_lv is not None:
                params.extend([vw.w_lv, vw.b_lv])
            if vw.w_dec_len is not None and vw.b_dec_len is not None:
                params.extend([vw.w_dec_len, vw.b_dec_len])
        return params

    def _loss_and_grads(
        self,
        views: List[_ViewWeights],
        batch_c: List[np.ndarray],
        batch_l: List[Optional[np.ndarray]],
        *,
        beta: float,
        rng: Optional[np.random.Generator],
        length_weight: float,
    ) -> Tuple[float, float, float, List[np.ndarray]]:
        """Exact forward loss and analytical gradients for one mini-batch."""
        n_views = len(views)
        bsz = int(batch_c[0].shape[0])
        inv_b = 1.0 / float(bsz)

        gw_enc = [np.zeros_like(vw.w_enc) for vw in views]
        gb_enc = [np.zeros_like(vw.b_enc) for vw in views]
        gw_dec = [np.zeros_like(vw.w_dec) for vw in views]
        gb_dec = [np.zeros_like(vw.b_dec) for vw in views]
        gw_lv = [None if vw.w_lv is None else np.zeros_like(vw.w_lv) for vw in views]
        gb_lv = [None if vw.b_lv is None else np.zeros_like(vw.b_lv) for vw in views]
        gw_dec_l = [None if vw.w_dec_len is None else np.zeros_like(vw.w_dec_len) for vw in views]
        gb_dec_l = [None if vw.b_dec_len is None else np.zeros_like(vw.b_dec_len) for vw in views]

        recon_tot = 0.0
        kl_tot = 0.0

        for i in range(n_views):
            vw_i = views[i]
            ci = batch_c[i]
            mu = ci @ vw_i.w_enc + vw_i.b_enc
            if self.variational:
                lv_raw = ci @ vw_i.w_lv + vw_i.b_lv
                lv = np.clip(lv_raw, *_LOGVAR_CLIP)
                exp_lv = np.exp(lv)
                std_z = np.sqrt(exp_lv)
                eps = rng.standard_normal(mu.shape) if rng is not None else np.zeros_like(mu)
                z = mu + std_z * eps
                kl_tot += float(
                    np.mean(-0.5 * np.sum(1.0 + lv - mu * mu - exp_lv, axis=-1))
                )
            else:
                z = mu
                lv_raw = None
                std_z = None
                exp_lv = None
                eps = None

            gz = np.zeros_like(z)
            for j in range(n_views):
                vw_j = views[j]
                cj = batch_c[j]
                diff = (z @ vw_j.w_dec + vw_j.b_dec) - cj
                inv_bd = 1.0 / float(bsz * cj.shape[1])
                recon_tot += float(np.sum(diff * diff) * inv_bd)
                e_ij = (2.0 * inv_bd) * diff
                gw_dec[j] += z.T @ e_ij
                gb_dec[j] += np.sum(e_ij, axis=0)
                gz += e_ij @ vw_j.w_dec.T

                if vw_j.w_dec_len is not None and batch_l[j] is not None and length_weight > 0.0:
                    lj = batch_l[j]
                    diff_l = (z @ vw_j.w_dec_len + vw_j.b_dec_len) - lj
                    inv_bd_l = 1.0 / float(bsz * lj.shape[1])
                    recon_tot += float(length_weight * np.sum(diff_l * diff_l) * inv_bd_l)
                    e_l = (2.0 * length_weight * inv_bd_l) * diff_l
                    gw_dec_l[j] += z.T @ e_l
                    gb_dec_l[j] += np.sum(e_l, axis=0)
                    gz += e_l @ vw_j.w_dec_len.T

            if self.variational:
                g_mu = gz + (beta * inv_b) * mu
                g_lv = gz * (0.5 * std_z * eps) + (0.5 * beta * inv_b) * (exp_lv - 1.0)
                in_bounds = (lv_raw > _LOGVAR_CLIP[0]) & (lv_raw < _LOGVAR_CLIP[1])
                g_lv_raw = np.where(in_bounds, g_lv, 0.0)
                gw_enc[i] += ci.T @ g_mu
                gb_enc[i] += np.sum(g_mu, axis=0)
                gw_lv[i] += ci.T @ g_lv_raw
                gb_lv[i] += np.sum(g_lv_raw, axis=0)
            else:
                gw_enc[i] += ci.T @ gz
                gb_enc[i] += np.sum(gz, axis=0)

        grads: List[np.ndarray] = []
        for i in range(n_views):
            grads.extend([gw_enc[i], gb_enc[i], gw_dec[i], gb_dec[i]])
            if gw_lv[i] is not None and gb_lv[i] is not None:
                grads.extend([gw_lv[i], gb_lv[i]])
            if gw_dec_l[i] is not None and gb_dec_l[i] is not None:
                grads.extend([gw_dec_l[i], gb_dec_l[i]])

        total_loss = recon_tot + beta * kl_tot
        return float(total_loss), float(recon_tot), float(kl_tot), grads

    def _eval_loss(
        self,
        views: List[_ViewWeights],
        conns: List[np.ndarray],
        lengths: List[Optional[np.ndarray]],
        *,
        beta: float,
        length_weight: float,
    ) -> Tuple[float, float, float]:
        n_views = len(views)
        recon_tot = 0.0
        kl_tot = 0.0
        for i in range(n_views):
            vw_i = views[i]
            ci = conns[i]
            mu = ci @ vw_i.w_enc + vw_i.b_enc
            if self.variational:
                lv = np.clip(ci @ vw_i.w_lv + vw_i.b_lv, *_LOGVAR_CLIP)
                kl_tot += float(
                    np.mean(-0.5 * np.sum(1.0 + lv - mu * mu - np.exp(lv), axis=-1))
                )
            for j in range(n_views):
                vw_j = views[j]
                diff = (mu @ vw_j.w_dec + vw_j.b_dec) - conns[j]
                recon_tot += float(np.mean(diff * diff))
                if vw_j.w_dec_len is not None and lengths[j] is not None and length_weight > 0.0:
                    diff_l = (mu @ vw_j.w_dec_len + vw_j.b_dec_len) - lengths[j]
                    recon_tot += float(length_weight * np.mean(diff_l * diff_l))
        return float(recon_tot + beta * kl_tot), float(recon_tot), float(kl_tot)

    def train(
        self,
        nlat: int,
        *,
        lr: float = 3e-4,
        niter: int = 2000,
        tts: Optional[int] = None,
        mb: int = 64,
        beta_start: float = 0.0,
        beta_end: float = 1e-3,
        anneal_steps: int = 1500,
        length_weight: float = 1.0,
        seed: int = 42,
        log_freq: int = 50,
    ) -> Tuple[np.ndarray, TrainedArch, float]:
        """Train a CrossCoder architecture at latent dimension ``nlat``.

        Returns ``(trace, trained_arch, confusion_rate)``.
        """
        if not self.conns:
            raise ValueError("Add at least one view via add_view() before training.")
        if int(nlat) <= 0:
            raise ValueError(f"nlat must be positive, got {nlat}.")
        if float(lr) <= 0.0 or not np.isfinite(lr):
            raise ValueError(f"lr must be finite and > 0, got {lr}.")
        if int(niter) <= 0:
            raise ValueError(f"niter must be positive, got {niter}.")
        if int(mb) <= 0:
            raise ValueError(f"mb must be positive, got {mb}.")
        n_subj = self.n_subjects
        if tts is None:
            tts = self.tts if self.tts is not None else max(1, (4 * n_subj) // 5)
        tts = int(tts)
        if tts <= 0 or tts > n_subj:
            raise ValueError(f"Invalid train/test split tts={tts} for {n_subj} subjects.")
        self.tts = tts

        train_c = [c[:tts] for c in self.conns]
        test_c = [c[tts:] for c in self.conns] if tts < n_subj else train_c
        train_l = [None if l is None else l[:tts] for l in self.lengths]
        test_l = [None if l is None else (l[tts:] if tts < n_subj else l[:tts]) for l in self.lengths]

        rng = np.random.default_rng(int(seed))
        views = self._init_views(int(nlat), rng)
        params = self._collect_params(views)
        adam = _adam_init(params)

        eff_mb = min(int(mb), tts)
        trace_rows: List[Tuple[float, ...]] = []
        eff_anneal = max(1, int(anneal_steps))

        for it in range(int(niter)):
            beta = (
                min(beta_start + (beta_end - beta_start) * (float(it) / float(eff_anneal)), beta_end)
                if self.variational
                else 0.0
            )
            idx = rng.integers(0, tts, size=eff_mb)
            mb_c = [c[idx] for c in train_c]
            mb_l = [None if l is None else l[idx] for l in train_l]
            tot_tr, rec_tr, kl_tr, grads = self._loss_and_grads(
                views,
                mb_c,
                mb_l,
                beta=beta,
                rng=rng if self.variational else None,
                length_weight=float(length_weight),
            )
            _adam_step(params, grads, adam, lr=float(lr))

            if (it + 1) % max(1, int(log_freq)) == 0 or it == int(niter) - 1:
                tot_te, rec_te, kl_te = self._eval_loss(
                    views, test_c, test_l, beta=beta, length_weight=float(length_weight)
                )
                if self.variational:
                    trace_rows.append((tot_tr, tot_te, rec_tr, kl_tr, beta))
                else:
                    trace_rows.append((tot_tr, tot_te))

        trace = np.asarray(trace_rows, dtype=np.float64)
        hist = {
            "nlat": int(nlat),
            "trace": trace,
            "log_freq": int(log_freq),
            "variational": self.variational,
            "lr": float(lr),
            "niter": int(niter),
            "beta_end": float(beta_end) if self.variational else 0.0,
        }
        ta = TrainedArch(
            nlat=int(nlat), views=views, history=hist, variational=self.variational
        )
        # Replace existing arch with same nlat or append
        for idx_a, existing in enumerate(self.archs):
            if existing.nlat == int(nlat):
                self.archs[idx_a] = ta
                break
        else:
            self.archs.append(ta)

        cr = self.calc_confusion_rate(int(nlat), tts=tts)
        return trace, ta, cr

    def _get_arch(self, arch: Optional[int] = None) -> TrainedArch:
        if not self.archs:
            raise ValueError("No trained CrossCoder architectures found; call train() first.")
        if arch is None:
            return self.archs[-1]
        for ta in self.archs:
            if ta.nlat == int(arch):
                return ta
        raise ValueError(
            f"Architecture nlat={arch} not found; trained: {[a.nlat for a in self.archs]}."
        )

    def _parc_index(self, parc: Union[str, int]) -> int:
        if isinstance(parc, (int, np.integer)):
            return int(parc)
        return self.parcs.index(str(parc))

    def encode(
        self,
        arch: int,
        parc: Union[str, int],
        *,
        tts: Optional[int] = None,
        sample: bool = False,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Encode stored connectomes of ``parc`` into latent space."""
        ta = self._get_arch(arch)
        iparc = self._parc_index(parc)
        c = self.conns[iparc] if tts is None else self.conns[iparc][int(tts) :]
        vw = ta.views[iparc]
        mu = c @ vw.w_enc + vw.b_enc
        if self.variational and sample and vw.w_lv is not None and vw.b_lv is not None:
            lv = np.clip(c @ vw.w_lv + vw.b_lv, *_LOGVAR_CLIP)
            rng = np.random.default_rng(42 if seed is None else int(seed))
            return mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)
        return mu

    def encode_all(
        self,
        arch: int,
        *,
        tts: Optional[int] = None,
        sample: bool = False,
        seed: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        return {
            parc: self.encode(arch, parc, tts=tts, sample=sample, seed=seed)
            for parc in self.parcs
        }

    def decode(
        self,
        arch: int,
        parc: Union[str, int],
        z: np.ndarray,
        *,
        raw: bool = False,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Decode latent vectors ``z`` into flat upper-triangular connectomes."""
        ta = self._get_arch(arch)
        iparc = self._parc_index(parc)
        vw = ta.views[iparc]
        rec = np.asarray(z, dtype=np.float64) @ vw.w_dec + vw.b_dec
        if raw:
            return rec
        nonneg = self.nonneg[iparc] if clip_positive is None else bool(clip_positive)
        return _denorm(
            rec, self.norm_types[iparc], self.means[iparc], self.stds[iparc], self.scales[iparc], nonneg
        )

    def decode_conn(
        self,
        arch: int,
        parc: Union[str, int],
        z: np.ndarray,
        *,
        clip_positive: Optional[bool] = None,
    ) -> np.ndarray:
        """Decode latent vectors into full symmetric ``(..., nn, nn)`` connectomes."""
        flat = self.decode(arch, parc, z, raw=False, clip_positive=clip_positive)
        return triu_to_mat(flat)

    def decode_lengths(
        self,
        arch: int,
        parc: Union[str, int],
        z: np.ndarray,
    ) -> np.ndarray:
        """Decode latent vectors into full symmetric ``(..., nn, nn)`` tract lengths (mm)."""
        ta = self._get_arch(arch)
        iparc = self._parc_index(parc)
        vw = ta.views[iparc]
        if vw.w_dec_len is None or vw.b_dec_len is None:
            raise RuntimeError(f"View {self.parcs[iparc]!r} has no paired tract-length decoder.")
        rec = np.asarray(z, dtype=np.float64) @ vw.w_dec_len + vw.b_dec_len
        flat = _denorm(
            rec,
            self.norm_types_len[iparc],
            self.means_len[iparc],
            self.stds_len[iparc],
            self.scales_len[iparc],
            self.nonneg_len[iparc],
        )
        return triu_to_mat(flat)

    def confusion_matrix(
        self,
        arch: int,
        *,
        tts: Optional[int] = None,
        n_samples: int = 0,
        seed: int = 42,
    ) -> np.ndarray:
        """Compute ``(n_views, n_views)`` cross-view subject confusion rate matrix."""
        ta = self._get_arch(arch)
        split = self.tts if tts is None else int(tts)
        if split is None or split >= self.n_subjects:
            eval_c = self.conns
        else:
            eval_c = [c[split:] for c in self.conns]

        nv = len(ta.views)
        crs = np.zeros((nv, nv), dtype=np.float64)
        rng = np.random.default_rng(int(seed))

        for i, vw_i in enumerate(ta.views):
            mu = eval_c[i] @ vw_i.w_enc + vw_i.b_enc
            if self.variational and n_samples > 0 and vw_i.w_lv is not None:
                lv = np.clip(eval_c[i] @ vw_i.w_lv + vw_i.b_lv, *_LOGVAR_CLIP)
                std = np.exp(0.5 * lv)
                eps = rng.standard_normal((int(n_samples),) + mu.shape)
                z_s = mu[None, ...] + std[None, ...] * eps
                recs = [
                    np.mean(z_s @ vw_j.w_dec + vw_j.b_dec, axis=0) for vw_j in ta.views
                ]
            else:
                recs = [mu @ vw_j.w_dec + vw_j.b_dec for vw_j in ta.views]

            n_eval = eval_c[0].shape[0]
            expected = np.arange(n_eval)
            for j in range(nv):
                dmat = _pairwise_sq_dist(eval_c[j], recs[j])
                ok = np.argmin(dmat, axis=1) == expected
                crs[i, j] = float(1.0 - np.mean(ok))
        return crs

    def calc_confusion_rate(
        self,
        arch: int,
        *,
        tts: Optional[int] = None,
        self_recon_only: bool = True,
        n_samples: int = 0,
    ) -> float:
        """Scalar test-set subject confusion rate."""
        cm = self.confusion_matrix(arch, tts=tts, n_samples=n_samples)
        return float(np.diag(cm).mean() if self_recon_only else cm.mean())

    def _compute_prior_stats(
        self, arch: int, tts: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute cohort latent codes, mean, and covariance (Law of Total Variance in variational mode)."""
        ta = self._get_arch(arch)
        split = self.tts if tts is None else int(tts)
        use_slice = slice(split, None) if (split is not None and split < self.n_subjects) else slice(None)

        us_list: List[np.ndarray] = []
        var_list: List[np.ndarray] = []
        for i, vw in enumerate(ta.views):
            c = self.conns[i][use_slice]
            mu = c @ vw.w_enc + vw.b_enc
            us_list.append(mu)
            if self.variational and vw.w_lv is not None and vw.b_lv is not None:
                lv = np.clip(c @ vw.w_lv + vw.b_lv, *_LOGVAR_CLIP)
                var_list.append(np.exp(lv))

        us = np.concatenate(us_list, axis=0)
        mean = np.mean(us, axis=0)
        if us.shape[0] < 2:
            cov = np.eye(ta.nlat, dtype=np.float64) * 1e-3
        else:
            cov = np.atleast_2d(np.cov(us.T))
        if self.variational and var_list:
            mean_var = np.mean(np.concatenate(var_list, axis=0), axis=0)
            cov = cov + np.diag(mean_var)
        cov = 0.5 * (cov + cov.T)
        return us, mean, cov

    def fit_prior(
        self,
        arch: Optional[int] = None,
        *,
        tts: Optional[int] = None,
        names: Optional[Sequence[str]] = None,
        prefix: str = "z_sc",
    ) -> MultivariateNormal:
        """Estimate the cohort latent MVN prior ``N(mu_z, Sigma_z)``."""
        ta = self._get_arch(arch)
        _, mean, cov = self._compute_prior_stats(ta.nlat, tts=tts)
        if names is None:
            names = [f"{prefix}_{k}" for k in range(ta.nlat)]
        return MultivariateNormal(mean, cov, names=names)

    def decompose_latent(
        self, arch: Optional[int] = None, *, tts: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """SVD of centered cohort latents for a trained architecture."""
        ta = self._get_arch(arch)
        us, mean, _ = self._compute_prior_stats(ta.nlat, tts=tts)
        x = us - mean
        _, s, vh = np.linalg.svd(x, full_matrices=False)
        denom = max(1, x.shape[0] - 1)
        return {
            "components": vh,
            "explained_variance": (s * s) / float(denom),
            "projected": x @ vh.T,
            "mean": mean,
        }

    def to_latent_connectome(
        self,
        arch: Optional[int] = None,
        *,
        tts: Optional[int] = None,
        include_encoders: bool = True,
    ) -> LatentConnectome:
        """Export a privacy-safe :class:`LatentConnectome` (zero raw subject data)."""
        ta = self._get_arch(arch)
        _, mean, cov = self._compute_prior_stats(ta.nlat, tts=tts)
        return LatentConnectome(
            parcs=self.parcs,
            nlat=ta.nlat,
            mode="variational" if self.variational else "deterministic",
            prior_mean=mean,
            prior_cov=cov,
            w_dec=[vw.w_dec.copy() for vw in ta.views],
            b_dec=[vw.b_dec.copy() for vw in ta.views],
            means=[m.copy() for m in self.means],
            stds=[s.copy() for s in self.stds],
            norm_types=self.norm_types,
            scales=self.scales,
            nonneg=self.nonneg,
            w_enc=[vw.w_enc.copy() if include_encoders else None for vw in ta.views],
            b_enc=[vw.b_enc.copy() if include_encoders else None for vw in ta.views],
            w_lv=[
                vw.w_lv.copy() if (include_encoders and vw.w_lv is not None) else None
                for vw in ta.views
            ],
            b_lv=[
                vw.b_lv.copy() if (include_encoders and vw.b_lv is not None) else None
                for vw in ta.views
            ],
            labels=[None if lb is None else lb.copy() for lb in self.labels],
            w_dec_len=[
                None if vw.w_dec_len is None else vw.w_dec_len.copy() for vw in ta.views
            ],
            b_dec_len=[
                None if vw.b_dec_len is None else vw.b_dec_len.copy() for vw in ta.views
            ],
            means_len=[None if m is None else m.copy() for m in self.means_len],
            stds_len=[None if s is None else s.copy() for s in self.stds_len],
            norm_types_len=self.norm_types_len,
            scales_len=self.scales_len,
            nonneg_len=self.nonneg_len,
        )

    def save_npz(
        self,
        path: Union[str, Path],
        *,
        arch: Optional[int] = None,
        tts: Optional[int] = None,
        include_encoders: bool = True,
    ) -> Path:
        """Export trained architecture directly to the v1.0 ``.npz`` contract."""
        lc = self.to_latent_connectome(
            arch=arch, tts=tts, include_encoders=include_encoders
        )
        return lc.save(path, include_encoders=include_encoders)

    @staticmethod
    def load_npz(path: Union[str, Path]) -> LatentConnectome:
        """Load a v1.0 ``.npz`` CrossCoder artifact as a :class:`LatentConnectome`."""
        return LatentConnectome.load(path)

    @classmethod
    def combine(
        cls, cc1: "CrossCoder", cc2: "CrossCoder", *, shuffle: bool = True, seed: int = 42
    ) -> "CrossCoder":
        """Concatenate two CrossCoders with identical parcellation views and normalizations."""
        if cc1.variational != cc2.variational:
            raise ValueError("Cannot combine deterministic and variational CrossCoders.")
        if cc1.parcs != cc2.parcs:
            raise ValueError(f"Parcellation mismatch: {cc1.parcs} != {cc2.parcs}.")
        cc = cls(variational=cc1.variational)
        cc.conns = [np.concatenate([a, b], axis=0) for a, b in zip(cc1.conns, cc2.conns)]
        cc.lengths = [
            None if (a is None or b is None) else np.concatenate([a, b], axis=0)
            for a, b in zip(cc1.lengths, cc2.lengths)
        ]
        cc.means = [m.copy() for m in cc1.means]
        cc.stds = [s.copy() for s in cc1.stds]
        cc.scales = list(cc1.scales)
        cc.norm_types = list(cc1.norm_types)
        cc.nonneg = list(cc1.nonneg)
        cc.parcs = list(cc1.parcs)
        cc.labels = [None if lb is None else lb.copy() for lb in cc1.labels]
        cc.means_len = [None if m is None else m.copy() for m in cc1.means_len]
        cc.stds_len = [None if s is None else s.copy() for s in cc1.stds_len]
        cc.scales_len = list(cc1.scales_len)
        cc.norm_types_len = list(cc1.norm_types_len)
        cc.nonneg_len = list(cc1.nonneg_len)
        if shuffle:
            cc.shuffle(seed=seed)
        if cc1.tts is not None and cc2.tts is not None:
            cc.tts = int(cc1.tts) + int(cc2.tts)
        else:
            cc.tts = cc.n_subjects // 2
        return cc


def sweep_crosscoder(
    model: CrossCoder,
    dims: Sequence[int],
    *,
    n_trials: int = 10,
    seed: int = 42,
    keep_best: bool = False,
    lr_range: Tuple[float, float] = (1e-4, 5e-3),
    niter_range: Tuple[int, int] = (400, 2000),
    mb_choices: Sequence[int] = (32, 64),
    beta_end_range: Tuple[float, float] = (1e-5, 1e-3),
    anneal_range: Tuple[int, int] = (200, 1500),
    score_fn: Optional[Callable[[float, float, float], float]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Random hyperparameter sweep over :meth:`CrossCoder.train`."""
    rng = np.random.default_rng(int(seed))
    scorer = score_fn or (lambda cr, mse, std_min: cr)
    results: List[Dict[str, Any]] = []
    best_arch: Optional[TrainedArch] = None
    best_score = float("inf")
    saved_archs = list(model.archs)

    for dim in dims:
        for trial in range(int(n_trials)):
            lr = float(np.exp(rng.uniform(np.log(lr_range[0]), np.log(lr_range[1]))))
            niter = int(rng.integers(niter_range[0], max(niter_range[0] + 1, niter_range[1])))
            mb = int(rng.choice(list(mb_choices)))
            if model.variational:
                beta_end = float(
                    np.exp(rng.uniform(np.log(beta_end_range[0]), np.log(beta_end_range[1])))
                )
                anneal = int(
                    rng.integers(anneal_range[0], max(anneal_range[0] + 1, anneal_range[1]))
                )
            else:
                beta_end, anneal = 0.0, 1

            trace, ta, cr = model.train(
                nlat=int(dim),
                lr=lr,
                niter=niter,
                mb=mb,
                beta_start=0.0,
                beta_end=beta_end,
                anneal_steps=anneal,
                seed=int(seed) + trial * 1009 + int(dim) * 37,
            )
            mu = model.encode(int(dim), model.parcs[0], sample=False)
            std_z = np.std(mu, axis=0)
            final_mse = float(trace[-1, 2] if model.variational else trace[-1, 1])
            score = float(scorer(cr, final_mse, float(std_z.min())))
            rec = {
                "dim": int(dim),
                "lr": lr,
                "niter": niter,
                "mb": mb,
                "beta_end": beta_end,
                "anneal_steps": anneal,
                "cr": float(cr),
                "mse": final_mse,
                "latent_std_min": float(std_z.min()),
                "latent_std_max": float(std_z.max()),
                "score": score,
            }
            results.append(rec)
            if keep_best and score < best_score:
                best_score = score
                best_arch = ta

    model.archs = list(saved_archs)
    if keep_best and best_arch is not None:
        model.archs.append(best_arch)
    results.sort(key=lambda r: r["score"])
    return results, (results[0] if results else None)
