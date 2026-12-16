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
Latent connectome priors and MNE-Python -> TVB Connectivity builders.

:class:`LatentConnectome` is strictly pure-NumPy and does not import ``mne``.
:func:`connectivity_from_mne` lazily imports ``mne`` when called.
"""

from __future__ import annotations

import math
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes.connectivity import Connectivity


_MNE_INSTALL_MSG = (
    "MNE-Python is required for this function. "
    "Install the optional extra with: pip install tvb-library[mne]"
)

# Friendly parcellation aliases -> ordered candidate canonical names.
_PARCELLATION_ALIASES: Dict[str, Tuple[str, ...]] = {
    "aparc": ("070-DesikanKilliany",),
    "dk": ("070-DesikanKilliany",),
    "desikan": ("070-DesikanKilliany",),
    "desikan-killiany": ("070-DesikanKilliany",),
    "desikankilliany": ("070-DesikanKilliany",),
    "destrieux": ("150-Destrieux",),
    "aparc.a2009s": ("150-Destrieux",),
    "a2009s": ("150-Destrieux",),
    "schaefer100": ("100-Schaefer17Networks",),
    "schaefer200": ("200-Schaefer17Networks",),
    "julich": ("294-Julich-Brain", "294-JuBrain"),
    "julich-brain": ("294-Julich-Brain", "294-JuBrain"),
    "jubrain": ("294-JuBrain", "294-Julich-Brain"),
    "vep162": ("vep162",),
    "vep": ("vep162",),
}

_LOGIT_EPS = 1e-6


def _require_mne():
    """Import and return ``mne`` or raise a clear ``ImportError``."""
    try:
        import mne  # type: ignore
    except ImportError as exc:
        raise ImportError(_MNE_INSTALL_MSG) from exc
    return mne


def _n_regions_from_edges(n_edges: int) -> int:
    """Invert ``n * (n - 1) // 2 == n_edges`` for symmetric hollow matrices."""
    disc = 1 + 8 * int(n_edges)
    root = int(math.isqrt(disc))
    if root * root != disc or (root + 1) % 2 != 0:
        raise ValueError(
            f"Edge count {n_edges} is not of the form n*(n-1)//2 for any integer n."
        )
    return (1 + root) // 2


def _sigmoid(u: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    u = np.asarray(u, dtype=np.float64)
    pos = u >= 0
    out = np.empty_like(u, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-u[pos]))
    exp_u = np.exp(u[~pos])
    out[~pos] = exp_u / (1.0 + exp_u)
    return out


def _as_scalar_str(val: Any) -> str:
    arr = np.asarray(val)
    if arr.ndim == 0:
        item = arr.item()
    else:
        item = arr.ravel()[0]
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _as_scalar_bool(val: Any) -> bool:
    arr = np.asarray(val)
    return bool(arr.item() if arr.ndim == 0 else arr.ravel()[0])


def _as_scalar_int(val: Any) -> int:
    arr = np.asarray(val)
    return int(arr.item() if arr.ndim == 0 else arr.ravel()[0])


class LatentConnectome:
    """Pure-NumPy multi-atlas latent structural connectome model (CAP crosscoder).

    Implements the ``.npz`` contract for linear/variational multi-parcellation
    connectome encoders and decoders with exact analytical vector-Jacobian
    products (VJPs) for gradient-based whole-brain fitting.

    Parameters
    ----------
    format_version : str
        Schema version string (e.g. ``"1.0"``).
    parcs : sequence of str
        Ordered parcellation identifiers.
    nlat : int
        Latent dimensionality.
    mode : str
        ``"deterministic"`` or ``"variational"``.
    norm : str
        Edge normalization mode: ``"center"``, ``"zscore"``, ``"logit"``, or ``"none"``.
    nonneg : bool
        If ``True`` (and ``norm != "logit"``), clamp decoded edge weights at ``0``.
    has_lengths : bool
        Whether tract-length decoders are bundled.
    prior_mean : np.ndarray, shape ``(nlat,)``
        Gaussian latent prior mean.
    prior_cov : np.ndarray, shape ``(nlat, nlat)``
        Gaussian latent prior covariance.
    atlas_params : list of dict
        Per-parcellation parameter dictionaries matching ``parcs``.
    """

    def __init__(
        self,
        *,
        format_version: str,
        parcs: Sequence[str],
        nlat: int,
        mode: str,
        norm: str,
        nonneg: bool,
        has_lengths: bool,
        prior_mean: np.ndarray,
        prior_cov: np.ndarray,
        atlas_params: Sequence[Dict[str, Optional[np.ndarray]]],
    ) -> None:
        self.format_version = str(format_version)
        self.parcs: Tuple[str, ...] = tuple(str(p) for p in parcs)
        self.nlat = int(nlat)
        self.mode = str(mode)
        self.norm = str(norm).lower()
        if self.norm not in ("center", "zscore", "logit", "none"):
            raise ValueError(f"Unsupported norm {self.norm!r}; expected center/zscore/logit/none.")
        self.nonneg = bool(nonneg)
        self.has_lengths = bool(has_lengths)
        self.prior_mean = np.asarray(prior_mean, dtype=np.float64).reshape((self.nlat,))
        self.prior_cov = np.asarray(prior_cov, dtype=np.float64).reshape((self.nlat, self.nlat))
        self._atlas_params: List[Dict[str, Optional[np.ndarray]]] = [
            dict(p) for p in atlas_params
        ]
        if len(self._atlas_params) != len(self.parcs):
            raise ValueError(
                f"atlas_params length ({len(self._atlas_params)}) != len(parcs) ({len(self.parcs)})."
            )
        self._parc_to_idx: Dict[str, int] = {p: i for i, p in enumerate(self.parcs)}
        self._triu_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._prior_chol = self._compute_prior_chol(self.prior_cov)

    @staticmethod
    def _compute_prior_chol(cov: np.ndarray) -> np.ndarray:
        """Compute a robust lower-triangular Cholesky factor of ``prior_cov``."""
        sym = 0.5 * (cov + cov.T)
        eye = np.eye(sym.shape[0], dtype=np.float64)
        for jitter in (0.0, 1e-10, 1e-8, 1e-6, 1e-4):
            try:
                return np.linalg.cholesky(sym + jitter * eye)
            except np.linalg.LinAlgError:
                continue
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 1e-8)
        psd = (eigvecs * eigvals) @ eigvecs.T
        return np.linalg.cholesky(0.5 * (psd + psd.T) + 1e-8 * eye)

    @classmethod
    def from_npz(cls, path: Union[str, os.PathLike]) -> "LatentConnectome":
        """Load a :class:`LatentConnectome` from a CAP crosscoder ``.npz`` archive."""
        path = Path(path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"LatentConnectome archive not found: {path}")

        with np.load(path, allow_pickle=False) as d:
            keys = set(d.files)
            format_version = _as_scalar_str(d["format_version"]) if "format_version" in keys else "1.0"
            parcs = [_as_scalar_str(p) for p in np.asarray(d["parcs"]).ravel()]
            nlat = _as_scalar_int(d["nlat"])
            mode = _as_scalar_str(d["mode"]) if "mode" in keys else "deterministic"
            norm = _as_scalar_str(d["norm"]) if "norm" in keys else "center"
            nonneg = _as_scalar_bool(d["nonneg"]) if "nonneg" in keys else True
            has_lengths = _as_scalar_bool(d["has_lengths"]) if "has_lengths" in keys else False
            prior_mean = (
                np.asarray(d["prior_mean"], dtype=np.float64)
                if "prior_mean" in keys
                else np.zeros(nlat, dtype=np.float64)
            )
            prior_cov = (
                np.asarray(d["prior_cov"], dtype=np.float64)
                if "prior_cov" in keys
                else np.eye(nlat, dtype=np.float64)
            )

            atlas_params: List[Dict[str, Optional[np.ndarray]]] = []
            for i in range(len(parcs)):
                has_enc = f"w_enc__{i}" in keys and f"b_enc__{i}" in keys
                entry: Dict[str, Optional[np.ndarray]] = {
                    "w_enc": (
                        np.asarray(d[f"w_enc__{i}"], dtype=np.float64)
                        if has_enc
                        else None
                    ),
                    "b_enc": (
                        np.asarray(d[f"b_enc__{i}"], dtype=np.float64)
                        if has_enc
                        else None
                    ),
                    "w_dec": np.asarray(d[f"w_dec__{i}"], dtype=np.float64),
                    "b_dec": np.asarray(d[f"b_dec__{i}"], dtype=np.float64),
                    "mean": np.asarray(d[f"mean__{i}"], dtype=np.float64),
                    "std": np.asarray(d[f"std__{i}"], dtype=np.float64),
                }
                if f"w_lv__{i}" in keys and f"b_lv__{i}" in keys:
                    entry["w_lv"] = np.asarray(d[f"w_lv__{i}"], dtype=np.float64)
                    entry["b_lv"] = np.asarray(d[f"b_lv__{i}"], dtype=np.float64)
                if f"labels__{i}" in keys:
                    entry["labels"] = np.asarray(
                        [_as_scalar_str(x) for x in np.asarray(d[f"labels__{i}"]).ravel()],
                        dtype="U128",
                    )
                if f"w_dec_len__{i}" in keys:
                    entry["w_dec_len"] = np.asarray(d[f"w_dec_len__{i}"], dtype=np.float64)
                    entry["b_dec_len"] = np.asarray(d[f"b_dec_len__{i}"], dtype=np.float64)
                    entry["mean_len"] = np.asarray(d[f"mean_len__{i}"], dtype=np.float64)
                    entry["std_len"] = (
                        np.asarray(d[f"std_len__{i}"], dtype=np.float64)
                        if f"std_len__{i}" in keys
                        else np.asarray(1.0, dtype=np.float64)
                    )
                atlas_params.append(entry)

        return cls(
            format_version=format_version,
            parcs=parcs,
            nlat=nlat,
            mode=mode,
            norm=norm,
            nonneg=nonneg,
            has_lengths=has_lengths,
            prior_mean=prior_mean,
            prior_cov=prior_cov,
            atlas_params=atlas_params,
        )

    def save_npz(self, path: Union[str, os.PathLike]) -> Path:
        """Persist this :class:`LatentConnectome` to a ``.npz`` archive."""
        out_path = Path(path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {
            "format_version": np.asarray(self.format_version),
            "parcs": np.asarray(self.parcs, dtype="U64"),
            "nlat": np.asarray(self.nlat, dtype=np.int32),
            "mode": np.asarray(self.mode),
            "norm": np.asarray(self.norm),
            "nonneg": np.asarray(self.nonneg, dtype=np.bool_),
            "has_lengths": np.asarray(self.has_lengths, dtype=np.bool_),
            "prior_mean": np.asarray(self.prior_mean, dtype=np.float32),
            "prior_cov": np.asarray(self.prior_cov, dtype=np.float32),
        }
        for i, entry in enumerate(self._atlas_params):
            if entry.get("w_enc") is not None and entry.get("b_enc") is not None:
                arrays[f"w_enc__{i}"] = np.asarray(entry["w_enc"], dtype=np.float32)
                arrays[f"b_enc__{i}"] = np.asarray(entry["b_enc"], dtype=np.float32)
            for key in ("w_dec", "b_dec", "mean", "std"):
                arrays[f"{key}__{i}"] = np.asarray(entry[key], dtype=np.float32)
            if entry.get("w_lv") is not None and entry.get("b_lv") is not None:
                arrays[f"w_lv__{i}"] = np.asarray(entry["w_lv"], dtype=np.float32)
                arrays[f"b_lv__{i}"] = np.asarray(entry["b_lv"], dtype=np.float32)
            if entry.get("labels") is not None:
                arrays[f"labels__{i}"] = np.asarray(entry["labels"], dtype="U128")
            if entry.get("w_dec_len") is not None:
                arrays[f"w_dec_len__{i}"] = np.asarray(entry["w_dec_len"], dtype=np.float32)
                arrays[f"b_dec_len__{i}"] = np.asarray(entry["b_dec_len"], dtype=np.float32)
                arrays[f"mean_len__{i}"] = np.asarray(entry["mean_len"], dtype=np.float32)
                arrays[f"std_len__{i}"] = np.asarray(entry["std_len"], dtype=np.float32)
        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def from_default_cache(cls, kind: str = "20atlas") -> "LatentConnectome":
        """Load a cached CAP crosscoder archive from ``TVB_CAP_DIR`` or ``~/.cache/tvb/cap``."""
        valid_kinds = ("20atlas", "vep162")
        if kind not in valid_kinds:
            raise ValueError(f"Unknown cache kind {kind!r}; expected one of {valid_kinds}.")
        fname = f"crosscoder_{kind}_stopgap.npz"
        env_dir = os.environ.get("TVB_CAP_DIR")
        if env_dir is not None and env_dir.strip():
            search_dirs: List[Path] = [Path(env_dir).expanduser()]
        else:
            search_dirs = [Path.home() / ".cache" / "tvb" / "cap"]
        for directory in search_dirs:
            candidate = directory / fname
            if candidate.is_file():
                return cls.from_npz(candidate)
        searched = ", ".join(str(d / fname) for d in search_dirs)
        raise FileNotFoundError(
            f"Could not find {fname}. Searched: {searched}. "
            "Set TVB_CAP_DIR or place the crosscoder .npz archive in ~/.cache/tvb/cap/."
        )

    def list_parcellations(self) -> List[str]:
        """Return the list of parcellation names stored in this model."""
        return list(self.parcs)

    def resolve_parcellation(self, name: str) -> str:
        """Resolve a canonical parcellation name or friendly alias."""
        if name in self._parc_to_idx:
            return name
        lower = name.strip().lower()
        # Case-insensitive exact match
        for p in self.parcs:
            if p.lower() == lower:
                return p
        # Friendly aliases
        if lower in _PARCELLATION_ALIASES:
            for candidate in _PARCELLATION_ALIASES[lower]:
                if candidate in self._parc_to_idx:
                    return candidate
                for p in self.parcs:
                    if p.lower() == candidate.lower():
                        return p
        # Unique substring match (case-insensitive)
        matches = [p for p in self.parcs if lower in p.lower()]
        if len(matches) == 1:
            return matches[0]
        raise KeyError(
            f"Unknown parcellation {name!r}. Available parcellations: {list(self.parcs)}"
        )

    def _get_entry(self, parc: str) -> Dict[str, Optional[np.ndarray]]:
        canon = self.resolve_parcellation(parc)
        return self._atlas_params[self._parc_to_idx[canon]]

    def _triu(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if n not in self._triu_cache:
            self._triu_cache[n] = np.triu_indices(n, k=1)
        return self._triu_cache[n]

    def n_regions(self, parc: str) -> int:
        """Return the number of regions for parcellation ``parc``."""
        entry = self._get_entry(parc)
        n_edges = int(entry["w_dec"].shape[1])  # type: ignore[index]
        return _n_regions_from_edges(n_edges)

    def region_labels(self, parc: str) -> Optional[np.ndarray]:
        """Return region labels for ``parc`` if bundled, else ``None``."""
        entry = self._get_entry(parc)
        labels = entry.get("labels")
        return None if labels is None else labels.copy()

    def _normalize_edges(
        self, x: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> np.ndarray:
        if self.norm == "center":
            return x - mean
        if self.norm == "zscore":
            safe_std = np.where(std > 0.0, std, 1.0)
            return np.where(std > 0.0, (x - mean) / safe_std, 0.0)
        if self.norm == "logit":
            clipped = np.clip(x, _LOGIT_EPS, 1.0 - _LOGIT_EPS)
            logit_x = np.log(clipped / (1.0 - clipped))
            safe_std = np.where(std > 0.0, std, 1.0)
            return np.where(std > 0.0, (logit_x - mean) / safe_std, 0.0)
        return x

    def _unnormalize_edges(
        self, y: np.ndarray, mean: np.ndarray, std: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return ``(x_raw, aux_sigmoid)`` before optional nonneg clamping."""
        if self.norm == "center":
            return y + mean, None
        if self.norm == "zscore":
            return y * std + mean, None
        if self.norm == "logit":
            u = y * std + mean
            s = _sigmoid(u)
            return s, s
        return y, None

    def _edges_to_symmetric(self, x: np.ndarray, n: int) -> np.ndarray:
        iu0, iu1 = self._triu(n)
        batch_shape = x.shape[:-1]
        W = np.zeros(batch_shape + (n, n), dtype=np.float64)
        W[..., iu0, iu1] = x
        W[..., iu1, iu0] = x
        return W

    def encode(
        self, W: np.ndarray, parc: str, *, return_logvar: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Encode a symmetric ``(n, n)`` (or batched ``(..., n, n)``) weight matrix to latent ``z``."""
        entry = self._get_entry(parc)
        w_enc = entry.get("w_enc")
        b_enc = entry.get("b_enc")
        if w_enc is None or b_enc is None:
            raise ValueError(
                f"Cannot encode(): this LatentConnectome is decoder-only "
                f"(missing encoder weights w_enc/b_enc for parcellation {parc!r})."
            )
        mean = entry["mean"]
        std = entry["std"]
        n = _n_regions_from_edges(int(w_enc.shape[0]))

        W_arr = np.asarray(W, dtype=np.float64)
        if W_arr.ndim < 2 or W_arr.shape[-2:] != (n, n):
            raise ValueError(
                f"Expected weight matrix with trailing shape ({n}, {n}) for {parc!r}, got {W_arr.shape}."
            )
        iu0, iu1 = self._triu(n)
        x = 0.5 * (W_arr[..., iu0, iu1] + W_arr[..., iu1, iu0])
        x_norm = self._normalize_edges(x, mean, std)  # type: ignore[arg-type]
        mu = x_norm @ w_enc + b_enc  # type: ignore[operator]
        if return_logvar:
            w_lv = entry.get("w_lv")
            b_lv = entry.get("b_lv")
            logvar = None if (w_lv is None or b_lv is None) else (x_norm @ w_lv + b_lv)
            return mu, logvar
        return mu

    def decode_weights(self, z: np.ndarray, parc: str) -> np.ndarray:
        """Decode latent vector ``z`` (``(nlat,)`` or ``(..., nlat)``) to symmetric ``W``."""
        entry = self._get_entry(parc)
        w_dec = entry["w_dec"]
        b_dec = entry["b_dec"]
        mean = entry["mean"]
        std = entry["std"]
        n = _n_regions_from_edges(int(w_dec.shape[1]))  # type: ignore[index]

        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(
                f"Expected latent trailing dimension {self.nlat}, got {z_arr.shape}."
            )
        y = z_arr @ w_dec + b_dec  # type: ignore[operator]
        x_raw, _ = self._unnormalize_edges(y, mean, std)  # type: ignore[arg-type]
        if self.nonneg and self.norm != "logit":
            x = np.maximum(x_raw, 0.0)
        else:
            x = x_raw
        return self._edges_to_symmetric(x, n)

    def decode_lengths(self, z: np.ndarray, parc: str) -> np.ndarray:
        """Decode latent vector ``z`` to symmetric non-negative tract-length matrix."""
        entry = self._get_entry(parc)
        if not self.has_lengths or entry.get("w_dec_len") is None:
            raise ValueError(
                f"LatentConnectome does not include tract-length decoders for {parc!r}."
            )
        w_dec_len = entry["w_dec_len"]
        b_dec_len = entry["b_dec_len"]
        mean_len = entry["mean_len"]
        std_len = entry["std_len"]
        n = _n_regions_from_edges(int(w_dec_len.shape[1]))  # type: ignore[index]

        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(
                f"Expected latent trailing dimension {self.nlat}, got {z_arr.shape}."
            )
        y = z_arr @ w_dec_len + b_dec_len  # type: ignore[operator]
        if self.norm == "center":
            x_raw = y + mean_len  # type: ignore[operator]
        elif self.norm == "none":
            x_raw = y
        else:
            # Tract lengths are in mm; always unnormalize linearly (never apply logit sigmoid)
            x_raw = y * std_len + mean_len  # type: ignore[operator]
        x = np.maximum(x_raw, 0.0)
        return self._edges_to_symmetric(x, n)

    def mean_weights(self, parc: str) -> np.ndarray:
        """Decode the prior-mean weight matrix for parcellation ``parc``."""
        return self.decode_weights(self.prior_mean, parc)

    def mean_lengths(self, parc: str) -> np.ndarray:
        """Decode the prior-mean tract-length matrix for parcellation ``parc``."""
        return self.decode_lengths(self.prior_mean, parc)

    def sample_prior(
        self, n: int = 1, rng: Optional[Union[int, np.random.Generator, np.random.RandomState]] = None
    ) -> np.ndarray:
        """Draw ``n`` latent samples from ``N(prior_mean, prior_cov)``, shape ``(n, nlat)``."""
        if isinstance(rng, np.random.RandomState):
            xi = rng.standard_normal((int(n), self.nlat))
        else:
            gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
            xi = gen.standard_normal((int(n), self.nlat))
        return self.whitened_to_latent(xi)

    def whitened_to_latent(self, xi: np.ndarray) -> np.ndarray:
        """Map standard-normal whitened coordinates ``xi`` to ``z = prior_mean + L @ xi``."""
        xi_arr = np.asarray(xi, dtype=np.float64)
        if xi_arr.shape[-1] != self.nlat:
            raise ValueError(
                f"Expected whitened trailing dimension {self.nlat}, got {xi_arr.shape}."
            )
        return self.prior_mean + xi_arr @ self._prior_chol.T

    def latent_to_whitened(self, z: np.ndarray) -> np.ndarray:
        """Invert ``whitened_to_latent``: ``xi = L^{-1} (z - prior_mean)``."""
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(
                f"Expected latent trailing dimension {self.nlat}, got {z_arr.shape}."
            )
        diff = z_arr - self.prior_mean
        if diff.ndim == 1:
            return np.linalg.solve(self._prior_chol, diff)
        flat = diff.reshape(-1, self.nlat).T
        solved = np.linalg.solve(self._prior_chol, flat).T
        return solved.reshape(diff.shape)

    def translate(self, W: np.ndarray, src_parc: str, dst_parc: str) -> np.ndarray:
        """Translate a weight matrix from ``src_parc`` to ``dst_parc`` via the shared latent space."""
        z = self.encode(W, src_parc)
        return self.decode_weights(z, dst_parc)

    def vjp_weights(self, z: np.ndarray, grad_W: np.ndarray, parc: str) -> np.ndarray:
        """Exact analytical VJP ``dL/dz`` given upstream cotangent ``grad_W = dL/dW``."""
        entry = self._get_entry(parc)
        w_dec = entry["w_dec"]
        b_dec = entry["b_dec"]
        mean = entry["mean"]
        std = entry["std"]
        n = _n_regions_from_edges(int(w_dec.shape[1]))  # type: ignore[index]

        z_arr = np.asarray(z, dtype=np.float64)
        gW = np.asarray(grad_W, dtype=np.float64)
        if z_arr.shape[-1] != self.nlat:
            raise ValueError(f"Expected latent trailing dimension {self.nlat}, got {z_arr.shape}.")
        if gW.shape[-2:] != (n, n):
            raise ValueError(f"Expected grad_W trailing shape ({n}, {n}), got {gW.shape}.")
        if z_arr.shape[:-1] != gW.shape[:-2]:
            raise ValueError(
                f"Batch shape mismatch between z {z_arr.shape[:-1]} and grad_W {gW.shape[:-2]}."
            )

        y = z_arr @ w_dec + b_dec  # type: ignore[operator]
        x_raw, aux_s = self._unnormalize_edges(y, mean, std)  # type: ignore[arg-type]

        iu0, iu1 = self._triu(n)
        # W is symmetric: x_e populates both (iu0, iu1) and (iu1, iu0).
        grad_x = gW[..., iu0, iu1] + gW[..., iu1, iu0]

        if self.nonneg and self.norm != "logit":
            grad_x_raw = grad_x * (x_raw > 0.0)
        else:
            grad_x_raw = grad_x

        if self.norm == "center" or self.norm == "none":
            grad_y = grad_x_raw
        elif self.norm == "zscore":
            grad_y = grad_x_raw * std  # type: ignore[operator]
        elif self.norm == "logit":
            assert aux_s is not None
            grad_y = grad_x_raw * (aux_s * (1.0 - aux_s)) * std  # type: ignore[operator]
        else:  # pragma: no cover
            raise ValueError(f"Unsupported norm {self.norm!r}")

        return grad_y @ w_dec.T  # type: ignore[union-attr]

    def vjp_whitened_weights(self, xi: np.ndarray, grad_W: np.ndarray, parc: str) -> np.ndarray:
        """Exact analytical VJP ``dL/dxi`` with respect to whitened latent coordinates ``xi``."""
        z = self.whitened_to_latent(xi)
        grad_z = self.vjp_weights(z, grad_W, parc)
        return grad_z @ self._prior_chol


_MEDIAL_WALL_TOKENS = frozenset(
    {
        "unknown",
        "medial_wall",
        "medialwall",
        "corpuscallosum",
        "???",
    }
)


def is_medial_wall_label(name: str) -> bool:
    """Return ``True`` for FreeSurfer ``unknown`` / ``medial_wall`` labels."""
    low = name.strip().lower()
    for suffix in ("-lh", "-rh", "_lh", "_rh"):
        if low.endswith(suffix):
            low = low[: -len(suffix)]
            break
    for prefix in ("lh-", "rh-", "lh_", "rh_", "ctx-lh-", "ctx-rh-"):
        if low.startswith(prefix):
            low = low[len(prefix) :]
            break
    return low in _MEDIAL_WALL_TOKENS


def _label_name(lbl: Any) -> str:
    """Extract string label name from an ``mne.Label`` or plain string."""
    if isinstance(lbl, str):
        return lbl
    name = getattr(lbl, "name", None)
    return str(name) if name is not None else str(lbl)


def _filter_labels(labels: Sequence[Any], drop_medial_wall: bool) -> List[Any]:
    """Filter optional FreeSurfer medial-wall / unknown labels consistently."""
    if not drop_medial_wall:
        return list(labels)
    return [lbl for lbl in labels if not is_medial_wall_label(_label_name(lbl))]


def _normalize_label_name(name: str) -> str:
    """Normalize a region/atlas label name for robust cross-parcellation matching."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _vertex_areas_mm2(rr_m: np.ndarray, tris: Optional[np.ndarray]) -> np.ndarray:
    """Compute per-vertex cortical surface area in mm^2 (1/3 of incident triangles)."""
    n_verts = rr_m.shape[0]
    areas = np.zeros(n_verts, dtype=np.float64)
    if tris is None or len(tris) == 0:
        return areas
    tris = np.asarray(tris, dtype=np.intp)
    rr_mm = np.asarray(rr_m, dtype=np.float64) * 1e3
    v0 = rr_mm[tris[:, 0]]
    v1 = rr_mm[tris[:, 1]]
    v2 = rr_mm[tris[:, 2]]
    tri_areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    third = tri_areas / 3.0
    np.add.at(areas, tris[:, 0], third)
    np.add.at(areas, tris[:, 1], third)
    np.add.at(areas, tris[:, 2], third)
    return areas


def _infer_hemisphere(name: str, centre_mm: np.ndarray) -> bool:
    """Infer TVB hemisphere flag (``True`` = Right, ``False`` = Left)."""
    low = name.strip().lower()
    if low.endswith("-rh") or low.endswith("_rh") or low.startswith("rh-") or low.startswith("rh_"):
        return True
    if low.endswith("-lh") or low.endswith("_lh") or low.startswith("lh-") or low.startswith("lh_"):
        return False
    if low.startswith("right-") or low.startswith("right_") or low.startswith("r_"):
        return True
    if low.startswith("left-") or low.startswith("left_") or low.startswith("l_"):
        return False
    return bool(centre_mm[0] > 0.0)


def _align_atlas_matrix(
    mat: np.ndarray,
    target_labels: Sequence[str],
    atlas_labels: Optional[np.ndarray],
    parc_name: str,
    label_alignment: str = "auto",
) -> np.ndarray:
    """Align an ``(M, M)`` atlas matrix to ``N = len(target_labels)`` labels."""
    M = mat.shape[0]
    N = len(target_labels)

    if atlas_labels is not None and len(atlas_labels) == M:
        exact_map = {str(lbl): idx for idx, lbl in enumerate(atlas_labels)}
        norm_map = {_normalize_label_name(str(lbl)): idx for idx, lbl in enumerate(atlas_labels)}
        indices: List[int] = []
        matched = True
        for lbl in target_labels:
            if lbl in exact_map:
                indices.append(exact_map[lbl])
            elif _normalize_label_name(lbl) in norm_map:
                indices.append(norm_map[_normalize_label_name(lbl)])
            else:
                matched = False
                break
        if matched:
            idx_arr = np.asarray(indices, dtype=np.intp)
            return np.ascontiguousarray(mat[np.ix_(idx_arr, idx_arr)], dtype=np.float64)

    if M == N:
        if atlas_labels is None:
            warnings.warn(
                f"LatentConnectome parcellation {parc_name!r} has {M} regions matching "
                f"the {N} MNE labels, but bundled labels__{{i}} metadata is absent; "
                "assuming identical region ordering. Supply explicit weights or "
                "labels__{i} metadata for exact label-by-name alignment.",
                UserWarning,
                stacklevel=3,
            )
        return np.ascontiguousarray(mat, dtype=np.float64)

    if M == N + 2 and label_alignment in ("auto", "drop_medial_wall"):
        drop = (0, M // 2)
        keep = np.array([i for i in range(M) if i not in drop], dtype=np.intp)
        warnings.warn(
            f"LatentConnectome parcellation {parc_name!r} has {M} regions while {N} MNE labels "
            f"were provided, and bundled labels__{{i}} metadata is absent. Dropping indices {drop} "
            "(standard FreeSurfer LH/RH unknown/medial-wall slots) to align to the cortical labels. "
            "Supply explicit weights or labels__{i} metadata for exact label-by-name alignment.",
            UserWarning,
            stacklevel=3,
        )
        return np.ascontiguousarray(mat[np.ix_(keep, keep)], dtype=np.float64)

    if M > N and label_alignment == "truncate":
        warnings.warn(
            f"Truncating {parc_name!r} matrix from ({M}, {M}) to ({N}, {N}) because "
            "labels__{i} metadata is absent.",
            UserWarning,
            stacklevel=3,
        )
        return np.ascontiguousarray(mat[:N, :N], dtype=np.float64)

    raise ValueError(
        f"Cannot align {parc_name!r} matrix of shape ({M}, {M}) to {N} labels "
        "(labels__{i} metadata absent or did not match all label names). "
        "Pass an explicit `weights` array of shape (N, N) or a LatentConnectome with labels__{i}."
    )


def connectivity_from_mne(
    src: Any,
    labels: Sequence[Any],
    *,
    weights: Optional[np.ndarray] = None,
    tract_lengths: Optional[np.ndarray] = None,
    latent_connectome: Optional[LatentConnectome] = None,
    parc: Optional[str] = None,
    z: Optional[np.ndarray] = None,
    speed: float = 4.0,
    normalize_weights: Optional[str] = "max",
    label_alignment: str = "auto",
    drop_medial_wall: bool = True,
) -> Connectivity:
    """Build a configured TVB :class:`~tvb.datatypes.connectivity.Connectivity` from MNE objects.

    Parameters
    ----------
    src : mne.SourceSpaces
        Surface, volumetric, or mixed MNE source space (coordinates in meters, Surface RAS).
    labels : sequence of mne.Label or str
        Ordered parcellation labels defining the TVB connectivity nodes. Cortical
        regions are given as :class:`mne.Label`; subcortical/volume regions may be
        specified as volume :class:`mne.Label` or by matching ``seg_name`` strings in ``src``.
    weights : np.ndarray, optional
        Explicit ``(N, N)`` structural connectivity weights. If omitted and
        ``latent_connectome`` is provided, decoded from ``latent_connectome``;
        otherwise a smooth distance-decaying fallback matrix is constructed.
    tract_lengths : np.ndarray, optional
        Explicit ``(N, N)`` tract lengths in ``mm``. If omitted, uses decoded lengths
        from ``latent_connectome`` when available, otherwise Euclidean distances
        between region centres in ``mm``.
    latent_connectome : LatentConnectome, optional
        Optional prior connectome decoder used when ``weights`` is ``None``.
    parc : str, optional
        Parcellation name (or alias) inside ``latent_connectome``.
    z : np.ndarray, optional
        Latent vector to decode from ``latent_connectome`` (defaults to ``prior_mean``).
    speed : float
        Conduction speed in ``mm/ms`` (default ``4.0``).
    normalize_weights : {"max", "region", "row", None, "none"}
        Optional weight matrix normalization.
    label_alignment : {"auto", "drop_medial_wall", "truncate", "strict"}
        Strategy for aligning stopgap ``LatentConnectome`` matrices when ``labels__{i}``
        is missing and ``M != N`` (e.g. 70 vs 68 Desikan-Killiany or 150 vs 148 Destrieux).
    drop_medial_wall : bool
        If ``True`` (default), filter out FreeSurfer ``unknown`` / ``medial_wall`` /
        ``corpuscallosum`` labels consistently with :func:`~tvb.mne.forward.forward_operator_from_mne`
        and :class:`~tvb.mne.simulation.TVBSourceSimulator`.

    Returns
    -------
    Connectivity
        Configured TVB ``Connectivity`` aligned 1-to-1 with the kept ``labels`` in Surface RAS ``mm``.
    """
    mne = _require_mne()
    from mne.io.constants import FIFF

    if any(s.get("coord_frame") == FIFF.FIFFV_COORD_HEAD for s in src):
        warnings.warn(
            "One or more source spaces in `src` use MNE HEAD coordinates rather than "
            "FreeSurfer Surface RAS (MRI). TVB Connectivity centres and orientations are "
            "expected in Surface RAS (mm).",
            UserWarning,
            stacklevel=2,
        )

    eff_labels = _filter_labels(labels, drop_medial_wall=drop_medial_wall)

    # Index surface & volume entries in src
    surf_by_hemi: Dict[str, Any] = {}
    surf_areas_by_hemi: Dict[str, np.ndarray] = {}
    vol_by_name: Dict[str, Any] = {}
    vol_spaces: List[Any] = []

    for s in src:
        stype = s.get("type", "")
        if stype == "surf":
            sid = s.get("id")
            if sid == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
                h = "lh"
            elif sid == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
                h = "rh"
            else:
                h = "lh" if "lh" not in surf_by_hemi else "rh"
            surf_by_hemi[h] = s
            surf_areas_by_hemi[h] = _vertex_areas_mm2(s["rr"], s.get("tris"))
        elif stype == "vol":
            vol_spaces.append(s)
            seg_name = s.get("seg_name")
            if seg_name:
                vol_by_name[str(seg_name)] = s
                vol_by_name[_normalize_label_name(str(seg_name))] = s

    n_regions = len(eff_labels)
    if n_regions == 0:
        raise ValueError("labels must be a non-empty sequence.")

    region_names: List[str] = []
    centres = np.zeros((n_regions, 3), dtype=np.float64)
    areas = np.zeros(n_regions, dtype=np.float64)
    orientations = np.zeros((n_regions, 3), dtype=np.float64)
    hemispheres = np.zeros(n_regions, dtype=bool)
    cortical = np.zeros(n_regions, dtype=bool)

    for idx, lbl in enumerate(eff_labels):
        if isinstance(lbl, mne.Label):
            name = str(lbl.name) if lbl.name else f"region_{idx:03d}"
            hemi = str(lbl.hemi)
            region_names.append(name)
            if hemi in surf_by_hemi:
                s = surf_by_hemi[hemi]
                v_areas = surf_areas_by_hemi[hemi]
                verts = np.asarray(lbl.vertices, dtype=np.intp)
                verts = verts[(verts >= 0) & (verts < len(s["rr"]))]
                if verts.size > 0:
                    pts_mm = np.asarray(s["rr"][verts], dtype=np.float64) * 1e3
                    w = v_areas[verts]
                    total_a = float(w.sum())
                    if total_a > 0.0:
                        centres[idx] = (pts_mm * w[:, None]).sum(axis=0) / total_a
                        ori = (np.asarray(s["nn"][verts], dtype=np.float64) * w[:, None]).sum(axis=0)
                    else:
                        centres[idx] = pts_mm.mean(axis=0)
                        ori = np.asarray(s["nn"][verts], dtype=np.float64).mean(axis=0)
                    areas[idx] = total_a
                else:
                    pts_mm = np.asarray(lbl.pos, dtype=np.float64) * 1e3
                    centres[idx] = pts_mm.mean(axis=0) if pts_mm.size else np.zeros(3)
                    ori = np.array([0.0, 0.0, 1.0])
                    areas[idx] = 0.0
                norm_o = float(np.linalg.norm(ori))
                orientations[idx] = ori / norm_o if norm_o > 0.0 else np.array([0.0, 0.0, 1.0])
                hemispheres[idx] = hemi == "rh"
                cortical[idx] = True
            else:
                pts_mm = np.asarray(lbl.pos, dtype=np.float64) * 1e3
                centres[idx] = pts_mm.mean(axis=0) if pts_mm.size else np.zeros(3)
                orientations[idx] = np.array([0.0, 0.0, 1.0])
                areas[idx] = 0.0
                hemispheres[idx] = _infer_hemisphere(name, centres[idx])
                cortical[idx] = hemi in ("lh", "rh")
        else:
            name = str(lbl)
            region_names.append(name)
            vol_s = vol_by_name.get(name) or vol_by_name.get(_normalize_label_name(name))
            if vol_s is None:
                raise KeyError(
                    f"Volume/string label {name!r} not found in source space seg_names "
                    f"({[s.get('seg_name') for s in vol_spaces]})."
                )
            verts = np.asarray(vol_s["vertno"], dtype=np.intp)
            pts_mm = np.asarray(vol_s["rr"][verts], dtype=np.float64) * 1e3
            centres[idx] = pts_mm.mean(axis=0) if pts_mm.size else np.zeros(3)
            nn = np.asarray(vol_s["nn"][verts], dtype=np.float64)
            ori = nn.mean(axis=0) if nn.size else np.array([0.0, 0.0, 1.0])
            norm_o = float(np.linalg.norm(ori))
            orientations[idx] = ori / norm_o if norm_o > 0.0 else np.array([0.0, 0.0, 1.0])
            areas[idx] = 0.0
            hemispheres[idx] = _infer_hemisphere(name, centres[idx])
            cortical[idx] = False

    # Pairwise Euclidean distance matrix in mm
    diff = centres[:, None, :] - centres[None, :, :]
    dist_mm = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(dist_mm, 0.0)

    # Resolve weights and optional tract_lengths
    W: np.ndarray
    L: Optional[np.ndarray] = None if tract_lengths is None else np.asarray(tract_lengths, dtype=np.float64).copy()

    if weights is not None:
        W = np.asarray(weights, dtype=np.float64).copy()
        if W.shape != (n_regions, n_regions):
            raise ValueError(
                f"weights shape {W.shape} does not match number of labels ({n_regions}, {n_regions})."
            )
    elif latent_connectome is not None:
        if parc is None:
            if len(latent_connectome.parcs) == 1:
                parc_canon = latent_connectome.parcs[0]
            else:
                raise ValueError(
                    "parc must be specified when latent_connectome contains multiple parcellations."
                )
        else:
            parc_canon = latent_connectome.resolve_parcellation(parc)
        W_full = (
            latent_connectome.mean_weights(parc_canon)
            if z is None
            else latent_connectome.decode_weights(z, parc_canon)
        )
        atlas_labels = latent_connectome.region_labels(parc_canon)
        W = _align_atlas_matrix(
            W_full, region_names, atlas_labels, parc_canon, label_alignment=label_alignment
        )
        if L is None and latent_connectome.has_lengths:
            L_full = (
                latent_connectome.mean_lengths(parc_canon)
                if z is None
                else latent_connectome.decode_lengths(z, parc_canon)
            )
            L = _align_atlas_matrix(
                L_full, region_names, atlas_labels, parc_canon, label_alignment=label_alignment
            )
    else:
        W = np.exp(-dist_mm / 30.0)
        np.fill_diagonal(W, 0.0)

    if normalize_weights is not None and str(normalize_weights).lower() != "none":
        mode_norm = str(normalize_weights).lower()
        if mode_norm in ("max", "tract", "edge"):
            denom = float(np.abs(W).max())
            if denom > 0.0:
                W = W / denom
        elif mode_norm in ("row", "region", "node"):
            denom = float(np.abs(W.sum(axis=1)).max())
            if denom > 0.0:
                W = W / denom
        else:
            raise ValueError(
                f"Unknown normalize_weights={normalize_weights!r}; expected 'max', 'region', or None."
            )

    used_euclidean_fallback = L is None
    if L is None:
        L = dist_mm.copy()
    else:
        if L.shape != (n_regions, n_regions):
            raise ValueError(
                f"tract_lengths shape {L.shape} does not match ({n_regions}, {n_regions})."
            )
        L = np.maximum(L, 0.0)

    # Ensure positive edges have a small non-zero tract length floor only for the
    # Euclidean-centroid fallback (avoid zero-delay artifacts on coincident centroids),
    # preserving explicit or latent-decoded tract_lengths and keeping diagonal strictly zero.
    if used_euclidean_fallback:
        off_diag = ~np.eye(n_regions, dtype=bool)
        pos_zero = off_diag & (W > 0.0) & (L <= 0.0)
        if np.any(pos_zero):
            L[pos_zero] = 1.0
    np.fill_diagonal(L, 0.0)

    conn = Connectivity(
        region_labels=np.asarray(region_names, dtype="U128"),
        weights=W,
        tract_lengths=L,
        centres=centres,
        areas=areas,
        orientations=orientations,
        hemispheres=hemispheres,
        cortical=cortical,
        speed=np.array([float(speed)], dtype=np.float64),
    )
    conn.configure()
    return conn
