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
Cortical neural-field patch dipole fitting for MNE-Python MEG/EEG data.

Upgrades classical single-point equivalent current dipole fitting
(:func:`mne.fit_dipole`) to a folded-cortex neural-field patch model that
jointly infers:

1. **Cortical position** :math:`v_0` on the subject's triangulated cortical sheet.
2. **Spatial extent (patch radius)** :math:`\\sigma` (mm) along exact cortical
   geodesic distances, naturally incorporating opposing sulcal-wall dipole
   cancellation at full vertex resolution.
3. **Spatiotemporal lateral wave spread** via a vertex-level TVB Mosaic
   neural-field subnetwork (sparse geodesic lateral coupling + exact C++
   reverse-mode adjoint optimization via :class:`~tvb.simulator.fit.FitProblem`).

Pure-NumPy / SciPy geometric and kernel utilities
(:func:`geodesic_gaussian_kernel`, :func:`build_local_field_connectivity`,
:func:`build_local_field_lengths`) do not require ``mne`` to be installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from tvb.mne.connectome import _require_mne, _vertex_areas_mm2
from tvb.mne.forward import ForwardOperator, _make_projector_fn


# ---------------------------------------------------------------------------
# Pure-NumPy / SciPy geodesic distance & neural-field kernel helpers
# ---------------------------------------------------------------------------


def _picks_to_idx_fn():
    """Return MNE's ``_picks_to_idx`` across MNE >= 1.6 (``_fiff`` or ``io``)."""
    _require_mne()
    try:
        from mne._fiff.pick import _picks_to_idx
    except ImportError:  # pragma: no cover - older MNE fallback
        from mne.io.pick import _picks_to_idx  # type: ignore
    return _picks_to_idx


def _symmetrize_geodesic_matrix(
    dist: np.ndarray,
    rr_mm: np.ndarray,
) -> np.ndarray:
    """Symmetrize a square geodesic distance matrix and enforce metric lower bounds."""
    verts = np.ascontiguousarray(rr_mm, dtype=np.float64)
    both_fin = np.isfinite(dist) & np.isfinite(dist.T)
    only_fwd = np.isfinite(dist) & ~np.isfinite(dist.T)
    only_bwd = ~np.isfinite(dist) & np.isfinite(dist.T)
    sym = np.full_like(dist, np.inf)
    sym[both_fin] = 0.5 * (dist[both_fin] + dist.T[both_fin])
    sym[only_fwd] = dist[only_fwd]
    sym[only_bwd] = dist.T[only_bwd]
    np.fill_diagonal(sym, 0.0)
    # Enforce geodesic >= Euclidean (guarding tiny floating-point rounding)
    euc = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=2)
    sym = np.where(np.isfinite(sym), np.maximum(sym, euc), np.inf)
    np.fill_diagonal(sym, 0.0)
    return sym


def _compute_mesh_geodesic_matrix(
    rr_mm: np.ndarray,
    tris: np.ndarray,
    *,
    source_indices: Optional[np.ndarray] = None,
    max_distance: Optional[float] = None,
) -> np.ndarray:
    """Compute exact geodesic distances (mm) on a triangulated surface mesh.

    Uses ``tvb-gdist`` (:func:`gdist.compute_gdist`) when installed, with a
    graph shortest-path fallback along triangle edges for any disconnected
    vertices or when ``gdist`` is unavailable.
    """
    verts = np.ascontiguousarray(rr_mm, dtype=np.float64)
    faces = np.ascontiguousarray(tris, dtype=np.int32)
    n_verts = int(verts.shape[0])

    if source_indices is None:
        src_idx = np.arange(n_verts, dtype=np.int32)
        is_all_pairs = True
    else:
        src_idx = np.asarray(source_indices, dtype=np.int32).ravel()
        is_all_pairs = False

    n_src = int(src_idx.size)
    dist = np.full((n_src, n_verts), np.inf, dtype=np.float64)

    use_gdist = faces.size > 0
    gdist_mod = None
    if use_gdist:
        try:
            import gdist as gdist_mod  # type: ignore
        except ImportError:
            gdist_mod = None

    if gdist_mod is not None:
        gdist_kwargs: Dict[str, Any] = {}
        if max_distance is not None and np.isfinite(max_distance):
            gdist_kwargs["max_distance"] = float(max_distance)
        for row_i, s_v in enumerate(src_idx):
            d_row = gdist_mod.compute_gdist(
                verts,
                faces,
                source_indices=np.array([int(s_v)], dtype=np.int32),
                **gdist_kwargs,
            )
            dist[row_i] = np.asarray(d_row, dtype=np.float64)
    else:
        # Graph shortest-path fallback on triangle edges
        if faces.size > 0:
            edges = np.vstack(
                [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
            )
            e_len = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
            row_e = np.concatenate([edges[:, 0], edges[:, 1]])
            col_e = np.concatenate([edges[:, 1], edges[:, 0]])
            val_e = np.concatenate([e_len, e_len])
            adj = sp.csr_matrix((val_e, (row_e, col_e)), shape=(n_verts, n_verts))
            dist = shortest_path(adj, directed=False, indices=src_idx)
            if dist.ndim == 1:
                dist = dist[np.newaxis, :]
            if max_distance is not None and np.isfinite(max_distance):
                dist = np.where(dist <= float(max_distance), dist, np.inf)
        else:
            euc = np.linalg.norm(verts[src_idx, None, :] - verts[None, :, :], axis=2)
            if max_distance is not None and np.isfinite(max_distance):
                dist = np.where(euc <= float(max_distance), euc, np.inf)
            else:
                dist = euc

    # Ensure zero self-distance and exact symmetry for all-pairs matrices
    for row_i, s_v in enumerate(src_idx):
        dist[row_i, int(s_v)] = 0.0

    if is_all_pairs:
        return _symmetrize_geodesic_matrix(dist, verts)

    return dist


def geodesic_gaussian_kernel(
    geodesic_mm: np.ndarray,
    sigma_mm: float,
    *,
    vertex_areas_mm2: Optional[np.ndarray] = None,
    normalize: bool = True,
) -> np.ndarray:
    """Evaluate an area-weighted geodesic Gaussian cortical patch kernel.

    Cleanly reduces to an exact single-vertex point-dipole Kronecker delta
    :math:`\\delta_{v, v_0}` when ``sigma_mm <= 0``.

    Parameters
    ----------
    geodesic_mm : np.ndarray, shape ``(V,)`` or ``(M, V)``
        Geodesic distances in millimeters from one center vertex (1D) or
        ``M`` candidate centers (2D) to ``V`` patch vertices.
    sigma_mm : float
        Gaussian spatial extent (standard deviation) along the folded cortex
        in millimeters. ``sigma_mm <= 0`` selects the point-dipole limit.
    vertex_areas_mm2 : np.ndarray, shape ``(V,)``, optional
        Per-vertex cortical surface area weights in :math:`\\text{mm}^2`.
    normalize : bool, default True
        If ``True``, normalize each kernel row to unit sum.

    Returns
    -------
    np.ndarray, shape ``(V,)`` or ``(M, V)``
        Non-negative cortical patch weights.
    """
    d = np.asarray(geodesic_mm, dtype=np.float64)
    is_1d = d.ndim == 1
    if is_1d:
        d2 = d[np.newaxis, :]
    elif d.ndim == 2:
        d2 = d
    else:
        raise ValueError(f"geodesic_mm must be 1D or 2D, got shape {d.shape}.")

    m_centers, n_verts = d2.shape
    sigma = float(sigma_mm)

    if sigma <= 0.0:
        w = np.zeros((m_centers, n_verts), dtype=np.float64)
        idx_min = np.argmin(d2, axis=1)
        w[np.arange(m_centers), idx_min] = 1.0
        return w[0] if is_1d else w

    inv_2s2 = 0.5 / (sigma * sigma)
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.where(np.isfinite(d2), np.exp(-inv_2s2 * (d2 * d2)), 0.0)

    if vertex_areas_mm2 is not None:
        areas = np.asarray(vertex_areas_mm2, dtype=np.float64).ravel()
        if areas.size != n_verts:
            raise ValueError(
                f"vertex_areas_mm2 length {areas.size} does not match V={n_verts}."
            )
        w = w * np.maximum(areas, 0.0)[np.newaxis, :]

    if normalize:
        row_sums = w.sum(axis=1, keepdims=True)
        zero_rows = row_sums.ravel() <= 0.0
        if np.any(zero_rows):
            idx_min = np.argmin(d2[zero_rows], axis=1)
            w[zero_rows] = 0.0
            w[np.where(zero_rows)[0], idx_min] = 1.0
            row_sums = w.sum(axis=1, keepdims=True)
        w = w / row_sums

    return w[0] if is_1d else w


def build_local_field_connectivity(
    patch: Union["CorticalPatch", np.ndarray],
    kernel_sigma_mm: float = 6.0,
    *,
    mexican_hat: bool = False,
    inhib_sigma_mm: Optional[float] = None,
    inhib_ratio: float = 0.5,
    cutoff_sigma: float = 3.5,
    zero_diagonal: bool = True,
) -> sp.csr_matrix:
    """Build a normalized sparse CSR geodesic lateral neural-field matrix.

    Suitable for TVB Mosaic :class:`~tvb.simulator.mosaic.IntraProjection`.

    Parameters
    ----------
    patch : CorticalPatch or np.ndarray
        Extracted cortical patch or square ``(V, V)`` geodesic distance matrix
        in millimeters.
    kernel_sigma_mm : float, default 6.0
        Excitatory Gaussian lateral spread length scale (mm).
    mexican_hat : bool, default False
        If ``True``, subtract a broader inhibitory Gaussian of width
        ``inhib_sigma_mm`` (default ``2.0 * kernel_sigma_mm``) weighted by
        ``inhib_ratio``.
    inhib_sigma_mm : float, optional
        Inhibitory Gaussian spread (mm) when ``mexican_hat=True``.
    inhib_ratio : float, default 0.5
        Relative inhibitory weight when ``mexican_hat=True``.
    cutoff_sigma : float, default 3.5
        Truncate sparse support beyond ``cutoff_sigma * max_sigma`` (mm).
    zero_diagonal : bool, default True
        If ``True``, set self-connections to zero so lateral coupling strictly
        represents neighbor-to-neighbor field spread.

    Returns
    -------
    scipy.sparse.csr_matrix, shape ``(V, V)``
        Normalized sparse lateral neural-field connectivity matrix.
    """
    if isinstance(patch, CorticalPatch):
        geodesic_mm = patch.geodesic_mm
        areas = patch.vertex_areas_mm2
    else:
        geodesic_mm = np.asarray(patch, dtype=np.float64)
        areas = None

    if geodesic_mm.ndim != 2 or geodesic_mm.shape[0] != geodesic_mm.shape[1]:
        raise ValueError(
            f"Expected square (V, V) geodesic distance matrix, got shape {geodesic_mm.shape}."
        )

    sigma_exc = float(kernel_sigma_mm)
    if sigma_exc <= 0.0:
        raise ValueError(f"kernel_sigma_mm must be positive, got {kernel_sigma_mm}.")

    n_v = geodesic_mm.shape[0]
    sigma_inh = (
        float(inhib_sigma_mm)
        if inhib_sigma_mm is not None
        else 2.0 * sigma_exc
    )
    max_sigma = max(sigma_exc, sigma_inh) if mexican_hat else sigma_exc
    cutoff_mm = float(cutoff_sigma) * max_sigma

    mask = np.isfinite(geodesic_mm) & (geodesic_mm <= cutoff_mm)
    if zero_diagonal:
        np.fill_diagonal(mask, False)

    rows, cols = np.where(mask)
    if rows.size == 0:
        return sp.csr_matrix((n_v, n_v), dtype=np.float64)

    d_nz = geodesic_mm[rows, cols]
    w_exc = np.exp(-0.5 * (d_nz / sigma_exc) ** 2)
    if areas is not None:
        area_col = np.maximum(np.asarray(areas, dtype=np.float64)[cols], 1e-12)
    else:
        area_col = np.ones_like(d_nz)

    if mexican_hat:
        w_inh = np.exp(-0.5 * (d_nz / sigma_inh) ** 2)
        # Normalize excitatory and inhibitory lobes separately per row before combining
        mat_exc = sp.csr_matrix((w_exc * area_col, (rows, cols)), shape=(n_v, n_v))
        mat_inh = sp.csr_matrix((w_inh * area_col, (rows, cols)), shape=(n_v, n_v))
        exc_sum = np.asarray(mat_exc.sum(axis=1)).ravel()
        inh_sum = np.asarray(mat_inh.sum(axis=1)).ravel()
        inv_exc = np.where(exc_sum > 1e-15, 1.0 / exc_sum, 0.0)
        inv_inh = np.where(inh_sum > 1e-15, 1.0 / inh_sum, 0.0)
        mat = (sp.diags(inv_exc) @ mat_exc - float(inhib_ratio) * (sp.diags(inv_inh) @ mat_inh)).tocsr()
    else:
        mat = sp.csr_matrix((w_exc * area_col, (rows, cols)), shape=(n_v, n_v))
        row_sum = np.asarray(mat.sum(axis=1)).ravel()
        inv_row = np.where(row_sum > 1e-15, 1.0 / row_sum, 0.0)
        mat = (sp.diags(inv_row) @ mat).tocsr()

    mat.sum_duplicates()
    mat.sort_indices()
    mat.eliminate_zeros()
    return mat


def build_local_field_lengths(
    patch: Union["CorticalPatch", np.ndarray],
    weights_csr: sp.spmatrix,
) -> sp.csr_matrix:
    """Return a sparse CSR geodesic path-length matrix aligned to ``weights_csr``."""
    geodesic_mm = (
        patch.geodesic_mm
        if isinstance(patch, CorticalPatch)
        else np.asarray(patch, dtype=np.float64)
    )
    w_coo = weights_csr.tocoo()
    lengths_vals = np.maximum(geodesic_mm[w_coo.row, w_coo.col], 1e-3)
    mat = sp.csr_matrix((lengths_vals, (w_coo.row, w_coo.col)), shape=weights_csr.shape, dtype=np.float64)
    mat.sum_duplicates()
    mat.sort_indices()
    return mat


# ---------------------------------------------------------------------------
# Dataclasses: CorticalPatch, PatchForward, PatchFitResult
# ---------------------------------------------------------------------------


@dataclass
class CorticalPatch:
    """Local triangulated cortical submesh with exact geodesic distances.

    Attributes
    ----------
    hemi : str
        Hemisphere tag (``"lh"`` or ``"rh"``).
    hemi_idx : int
        Hemisphere index inside the MNE ``SourceSpaces`` (``0`` or ``1``).
    subject : str
        FreeSurfer subject identifier.
    center_vertex : int
        Local vertex index ``0 .. n_vertices - 1`` of the extraction seed.
    center_src_vertex : int
        Full FreeSurfer surface vertex ID of the extraction seed.
    center_mri_mm : np.ndarray, shape ``(3,)``
        Seed coordinate in FreeSurfer Surface RAS (MRI) millimeters.
    radius_mm : float
        Geodesic extraction radius in millimeters.
    vertices : np.ndarray, shape ``(V,)``
        Full FreeSurfer surface vertex IDs included in the patch.
    active_indices : np.ndarray, shape ``(V,)``
        Indices into ``src[hemi_idx]["vertno"]`` for each patch vertex.
    fwd_col_indices : np.ndarray, shape ``(V,)``
        Column indices into a fixed-orientation MNE forward matrix
        ``fwd["sol"]["data"]`` corresponding to each patch vertex.
    rr_mm : np.ndarray, shape ``(V, 3)``
        Vertex coordinates in FreeSurfer MRI millimeters.
    nn : np.ndarray, shape ``(V, 3)``
        Unit outward cortical surface normals at each patch vertex.
    tris : np.ndarray, shape ``(F, 3)``
        Local triangle connectivity indexing ``0 .. V - 1``.
    vertex_areas_mm2 : np.ndarray, shape ``(V,)``
        Barycentric per-vertex surface area weights in :math:`\\text{mm}^2`.
    geodesic_mm : np.ndarray, shape ``(V, V)``
        Symmetric all-pairs geodesic distance matrix along the folded mesh (mm).
    """

    hemi: str
    hemi_idx: int
    subject: str
    center_vertex: int
    center_src_vertex: int
    center_mri_mm: np.ndarray
    radius_mm: float
    vertices: np.ndarray
    active_indices: np.ndarray
    fwd_col_indices: np.ndarray
    rr_mm: np.ndarray
    nn: np.ndarray
    tris: np.ndarray
    vertex_areas_mm2: np.ndarray
    geodesic_mm: np.ndarray

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.size)

    def to_source_estimate(
        self,
        data: np.ndarray,
        *,
        tmin: float = 0.0,
        tstep: float = 0.001,
    ) -> Any:
        """Export patch-level source activity ``(V,)`` or ``(V, T)`` to ``mne.SourceEstimate``."""
        mne = _require_mne()
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[0] != self.n_vertices:
            raise ValueError(
                f"Expected data with first axis V={self.n_vertices}, got shape {arr.shape}."
            )
        order = np.argsort(self.vertices)
        verts_sorted = np.asarray(self.vertices[order], dtype=np.int64)
        data_sorted = np.ascontiguousarray(arr[order], dtype=np.float64)
        empty = np.array([], dtype=np.int64)
        vert_pair = [verts_sorted, empty] if self.hemi == "lh" else [empty, verts_sorted]
        return mne.SourceEstimate(
            data_sorted,
            vertices=vert_pair,
            tmin=float(tmin),
            tstep=float(tstep),
            subject=self.subject,
        )


@dataclass
class PatchForward:
    """Vertex-level whitened cortical normal leadfield for a :class:`CorticalPatch`.

    Supports NumPy array conversion (``np.asarray(pf)`` returns ``pf.gain``).
    """

    gain: np.ndarray
    raw_gain: np.ndarray
    ch_names: List[str]
    patch: CorticalPatch
    ch_types: List[str] = field(default_factory=list)
    whitener: Optional[np.ndarray] = None
    ssp_projector: Optional[np.ndarray] = None
    nave: float = 1.0
    rank: int = 0
    modality: str = "MEG"

    @property
    def n_channels(self) -> int:
        return int(self.gain.shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.gain.shape[1])

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.gain, dtype=dtype) if dtype is not None else self.gain

    def whiten_data(self, data_or_evoked: Any) -> np.ndarray:
        """Apply the exact same channel picking, SSP, and whitening to sensor data."""
        if isinstance(data_or_evoked, np.ndarray):
            X = np.asarray(data_or_evoked, dtype=np.float64)
            if X.ndim == 1:
                X = X[:, np.newaxis]
            if X.shape[0] != len(self.ch_names):
                raise ValueError(
                    f"Data channel count {X.shape[0]} does not match forward ({len(self.ch_names)})."
                )
        else:
            mne = _require_mne()
            if isinstance(data_or_evoked, mne.Evoked):
                pick_idx = mne.pick_channels(
                    data_or_evoked.ch_names, include=self.ch_names, ordered=True
                )
                if len(pick_idx) != len(self.ch_names):
                    missing = sorted(set(self.ch_names) - set(data_or_evoked.ch_names))
                    raise ValueError(f"Evoked is missing channels: {missing}")
                X = np.asarray(data_or_evoked.data[pick_idx], dtype=np.float64)
            else:
                raise TypeError(
                    f"Expected mne.Evoked or np.ndarray, got {type(data_or_evoked).__name__}."
                )

        if self.whitener is not None:
            return np.ascontiguousarray(self.whitener @ X, dtype=np.float64)
        if self.ssp_projector is not None:
            return np.ascontiguousarray(self.ssp_projector @ X, dtype=np.float64)
        return np.ascontiguousarray(X, dtype=np.float64)

    def to_forward_operator(self, *, gain_override: Optional[np.ndarray] = None) -> ForwardOperator:
        """Wrap the patch leadfield as a :class:`~tvb.mne.forward.ForwardOperator`."""
        g_use = self.gain if gain_override is None else np.asarray(gain_override, dtype=np.float64)
        src_names = [f"{self.patch.hemi}_{int(v)}" for v in self.patch.vertices]
        ch_types = (
            list(self.ch_types)
            if len(self.ch_types) == len(self.ch_names)
            else [self.modality.lower()] * len(self.ch_names)
        )
        return ForwardOperator(
            gain=g_use.copy(),
            raw_gain=self.raw_gain.copy(),
            ch_names=list(self.ch_names),
            out_ch_names=list(self.ch_names),
            ch_types=ch_types,
            source_names=src_names,
            modality=self.modality,
            whitener=None if self.whitener is None else self.whitener.copy(),
            ssp_projector=None if self.ssp_projector is None else self.ssp_projector.copy(),
            source_weights=self.patch.vertex_areas_mm2.copy(),
        )


@dataclass
class PatchFitResult:
    """Result of two-stage cortical neural-field patch dipole fitting."""

    patch: CorticalPatch
    center_vertex: int
    center_src_vertex: int
    center_mri_mm: np.ndarray
    sigma_grid_mm: np.ndarray
    sigma_map_mm: float
    sigma_mean_mm: float
    sigma_ci90_mm: Tuple[float, float]
    posterior_v0_sigma: np.ndarray
    posterior_sigma: np.ndarray
    posterior_v0: np.ndarray
    log_bayes_factor_patch_vs_point: float
    gof_point_dipole: float
    gof_patch: float
    gof_neural_field: Optional[float]
    sulcal_cancellation_curve: np.ndarray
    patch_weights_map: np.ndarray
    waveform_map: np.ndarray
    times: np.ndarray
    stc_patch: Optional[Any]
    evoked_pred: Optional[Any]
    evoked_pred_whitened: np.ndarray
    mosaic_fit_result: Optional[Any] = None
    mosaic_params: Optional[Dict[str, float]] = None
    mosaic_loss_init: Optional[float] = None
    mosaic_loss_final: Optional[float] = None
    noise_scale_eff: float = 1.0
    n_eff_time: float = 1.0
    stage1_gof_grid: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))


# ---------------------------------------------------------------------------
# Stage 0: Cortical patch extraction & vertex-level forward operator
# ---------------------------------------------------------------------------


def _resolve_hemi_index(src: Any, hemi: Optional[str]) -> Optional[int]:
    from mne.io.constants import FIFF

    if hemi is None:
        return None
    h = str(hemi).strip().lower()
    if h in ("lh", "left", "l"):
        for idx, s in enumerate(src):
            if s.get("id") == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
                return idx
        return 0
    if h in ("rh", "right", "r"):
        for idx, s in enumerate(src):
            if s.get("id") == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
                return idx
        return 1 if len(src) > 1 else 0
    raise ValueError(f"Unrecognized hemisphere {hemi!r}; expected 'lh' or 'rh'.")


def _hemi_tag_for_space(space: Dict[str, Any], idx: int) -> str:
    from mne.io.constants import FIFF

    sid = space.get("id")
    if sid == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
        return "lh"
    if sid == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
        return "rh"
    return "lh" if idx == 0 else "rh"


def _resolve_head_to_mri_trans(mri_head_t: Any) -> Any:
    """Return a ``head -> MRI`` MNE Transform from either direction."""
    mne = _require_mne()
    from mne.io.constants import FIFF

    cf_from = mri_head_t.get("from")
    cf_to = mri_head_t.get("to")
    if cf_from == FIFF.FIFFV_COORD_HEAD and cf_to == FIFF.FIFFV_COORD_MRI:
        return mri_head_t
    if cf_from == FIFF.FIFFV_COORD_MRI and cf_to == FIFF.FIFFV_COORD_HEAD:
        return mne.transforms.invert_transform(mri_head_t)
    raise ValueError(
        f"mri_head_t must map between MRI and HEAD coordinates, got from={cf_from!r} -> to={cf_to!r}."
    )


def _space_rr_nn_in_mri(
    space: Dict[str, Any],
    *,
    mri_head_t: Optional[Any],
    require_mri: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(rr_mm, nn)`` for a SourceSpace hemisphere transformed to FreeSurfer MRI."""
    mne = _require_mne()
    from mne.io.constants import FIFF

    rr_m = np.asarray(space["rr"], dtype=np.float64)
    nn = np.asarray(space["nn"], dtype=np.float64)
    cf = space.get("coord_frame")

    if cf == FIFF.FIFFV_COORD_HEAD:
        if mri_head_t is not None:
            head_to_mri = _resolve_head_to_mri_trans(mri_head_t)
            rr_m = mne.transforms.apply_trans(head_to_mri, rr_m, move=True)
            nn = mne.transforms.apply_trans(head_to_mri, nn, move=False)
        elif require_mri:
            raise ValueError(
                "SourceSpaces is in HEAD coordinates (FIFFV_COORD_HEAD), so `center_mri_mm` "
                "cannot be matched without `mri_head_t`. Pass `mri_head_t=fwd['mri_head_t']` "
                "or pass the `mne.Forward` object directly to `extract_cortical_patch()`."
            )

    return rr_m * 1e3, nn


def extract_cortical_patch(
    src: Any,
    *,
    center_mri_mm: Optional[Sequence[float]] = None,
    center_vertex: Optional[int] = None,
    hemi: Optional[str] = None,
    radius_mm: float = 45.0,
    subjects_dir: Optional[Union[str, os.PathLike]] = None,
    subject: Optional[str] = None,
    surf: str = "white",
    mri_head_t: Optional[Any] = None,
) -> CorticalPatch:
    """Extract a local triangulated cortical submesh with exact geodesic distances.

    Parameters
    ----------
    src : mne.SourceSpaces or mne.Forward
        Surface source space or ``mne.Forward`` (from which ``fwd["src"]`` and
        ``fwd["mri_head_t"]`` are extracted automatically). If ``src`` is in
        ``HEAD`` coordinates (``FIFFV_COORD_HEAD``), vertices and surface normals
        are transformed into FreeSurfer Surface RAS (MRI) coordinates via
        ``invert_transform(mri_head_t)``.
    center_mri_mm : sequence of 3 floats, optional
        Seed location in FreeSurfer MRI millimeters (e.g. from
        :func:`mne.fit_dipole` transformed to MRI, or a dSPM peak). Mutually
        optional with ``center_vertex``.
    center_vertex : int, optional
        Full FreeSurfer surface vertex ID (must be present in ``src[h]["vertno"]``
        or snapped to the nearest active vertex in ``src[h]``).
    hemi : {"lh", "rh"}, optional
        Hemisphere to extract from. Required when ``center_vertex`` is given
        without ``center_mri_mm``; inferred automatically from ``center_mri_mm``
        when omitted.
    radius_mm : float, default 45.0
        Geodesic extraction radius (mm) along the folded cortical mesh.
    subjects_dir : str or PathLike, optional
        Optional FreeSurfer ``SUBJECTS_DIR`` used if surface coordinates need
        to be read from ``surf`` (when ``src`` lacks surface geometry).
    subject : str, optional
        Subject identifier (defaults to ``src[hemi_idx]["subject_his_id"]``).
    surf : str, default "white"
        FreeSurfer surface name (used only as fallback when ``subjects_dir``
        is supplied and ``src`` lacks triangles).
    mri_head_t : mne.Transform, optional
        MRI-to-HEAD (or HEAD-to-MRI) coordinate transform used when ``src`` is in
        ``FIFFV_COORD_HEAD`` coordinates. Auto-extracted if ``src`` is an
        ``mne.Forward``.

    Returns
    -------
    CorticalPatch
        Local cortical submesh with exact full-hemisphere geodesic distances,
        vertex areas, unit outward normals, and column indices into
        ``fwd["sol"]["data"]``.
    """
    mne = _require_mne()

    if center_mri_mm is None and center_vertex is None:
        raise ValueError("Provide either `center_mri_mm` or `center_vertex`.")
    if float(radius_mm) <= 0.0:
        raise ValueError(f"radius_mm must be positive, got {radius_mm}.")

    # Accept mne.Forward directly, auto-extracting src and mri_head_t
    if isinstance(src, mne.Forward) or (isinstance(src, dict) and "src" in src and "sol" in src):
        if mri_head_t is None:
            mri_head_t = src.get("mri_head_t")
        src = src["src"]

    n_spaces = len(src)
    if n_spaces == 0:
        raise ValueError("Empty SourceSpaces supplied.")

    # Resolve hemisphere and seed active vertex index
    hemi_idx = _resolve_hemi_index(src, hemi)
    seed_pos_mm = (
        np.asarray(center_mri_mm, dtype=np.float64).ravel()
        if center_mri_mm is not None
        else None
    )
    if seed_pos_mm is not None and seed_pos_mm.size != 3:
        raise ValueError(f"center_mri_mm must have length 3, got shape {seed_pos_mm.shape}.")

    if hemi_idx is None:
        if seed_pos_mm is None:
            raise ValueError("Specify `hemi` ('lh' or 'rh') when seeding by `center_vertex`.")
        best_dist = np.inf
        best_h = 0
        for hi, s in enumerate(src):
            vno = np.asarray(s["vertno"], dtype=np.int64)
            if vno.size == 0:
                continue
            rr_s_mm, _ = _space_rr_nn_in_mri(s, mri_head_t=mri_head_t, require_mri=True)
            rr_h_mm = rr_s_mm[vno]
            d_min = float(np.min(np.linalg.norm(rr_h_mm - seed_pos_mm[None, :], axis=1)))
            if d_min < best_dist:
                best_dist = d_min
                best_h = hi
        hemi_idx = best_h

    space = src[hemi_idx]
    hemi_tag = _hemi_tag_for_space(space, hemi_idx)
    subj_name = (
        str(subject)
        if subject is not None
        else str(space.get("subject_his_id", "unknown"))
    )

    vertno = np.asarray(space["vertno"], dtype=np.int64)
    if vertno.size == 0:
        raise ValueError(f"SourceSpaces hemisphere {hemi_tag!r} has zero active vertices.")

    rr_full_mm, nn_full = _space_rr_nn_in_mri(
        space,
        mri_head_t=mri_head_t,
        require_mri=(seed_pos_mm is not None),
    )
    tris_full = space.get("tris")
    use_tris = space.get("use_tris")

    # Optional fallback to FreeSurfer surf if triangles absent
    if (tris_full is None or len(tris_full) == 0) and subjects_dir is not None:
        surf_path = os.path.join(str(subjects_dir), subj_name, "surf", f"{hemi_tag}.{surf}")
        if os.path.exists(surf_path):
            rr_fs, tris_fs = mne.read_surface(surf_path)
            if rr_fs.shape[0] == rr_full_mm.shape[0]:
                tris_full = np.asarray(tris_fs, dtype=np.int32)

    rr_act_mm = rr_full_mm[vertno]
    nn_act = nn_full[vertno].copy()
    nn_norms = np.linalg.norm(nn_act, axis=1, keepdims=True)
    nn_act = np.where(nn_norms > 1e-12, nn_act / np.maximum(nn_norms, 1e-12), 0.0)

    # Locate seed active vertex index
    if center_vertex is not None:
        cv = int(center_vertex)
        matches = np.where(vertno == cv)[0]
        if matches.size > 0:
            seed_act_idx = int(matches[0])
        elif 0 <= cv < rr_full_mm.shape[0]:
            # Snap full-mesh vertex ID to nearest active source vertex
            seed_act_idx = int(
                np.argmin(np.linalg.norm(rr_act_mm - rr_full_mm[cv][None, :], axis=1))
            )
        else:
            raise ValueError(
                f"center_vertex={cv} is out of range for hemisphere {hemi_tag!r} "
                f"(np={rr_full_mm.shape[0]})."
            )
    else:
        assert seed_pos_mm is not None
        seed_act_idx = int(
            np.argmin(np.linalg.norm(rr_act_mm - seed_pos_mm[None, :], axis=1))
        )

    # Build active-vertex triangulated mesh (preferring use_tris when decimated)
    full_to_act = np.full(rr_full_mm.shape[0], -1, dtype=np.int32)
    full_to_act[vertno] = np.arange(vertno.size, dtype=np.int32)

    tris_act = np.empty((0, 3), dtype=np.int32)
    if use_tris is not None and len(use_tris) > 0:
        t_mapped = full_to_act[np.asarray(use_tris, dtype=np.int64)]
        valid_t = np.all(t_mapped >= 0, axis=1)
        if np.any(valid_t):
            tris_act = np.ascontiguousarray(t_mapped[valid_t], dtype=np.int32)

    if tris_act.size == 0 and tris_full is not None and len(tris_full) > 0:
        t_mapped = full_to_act[np.asarray(tris_full, dtype=np.int64)]
        valid_t = np.all(t_mapped >= 0, axis=1)
        if np.any(valid_t):
            tris_act = np.ascontiguousarray(t_mapped[valid_t], dtype=np.int32)

    # Compute geodesic distance from seed on active mesh to select patch <= radius_mm
    if tris_act.size > 0:
        d_seed = _compute_mesh_geodesic_matrix(
            rr_act_mm,
            tris_act,
            source_indices=np.array([seed_act_idx], dtype=np.int32),
            max_distance=float(radius_mm) * 1.05,
        )[0]
        keep_act = np.where(np.isfinite(d_seed) & (d_seed <= float(radius_mm)))[0]
    else:
        d_seed = np.linalg.norm(rr_act_mm - rr_act_mm[seed_act_idx][None, :], axis=1)
        keep_act = np.where(d_seed <= float(radius_mm))[0]

    # Guarantee seed is included and patch has at least 1 vertex
    if seed_act_idx not in keep_act:
        keep_act = np.sort(np.unique(np.append(keep_act, seed_act_idx)))
    else:
        keep_act = np.sort(keep_act)

    # Extract local submesh triangles
    act_to_local = np.full(vertno.size, -1, dtype=np.int32)
    act_to_local[keep_act] = np.arange(keep_act.size, dtype=np.int32)
    if tris_act.size > 0:
        t_local = act_to_local[tris_act]
        tris_sub = np.ascontiguousarray(t_local[np.all(t_local >= 0, axis=1)], dtype=np.int32)
    else:
        tris_sub = np.empty((0, 3), dtype=np.int32)

    rr_sub_mm = np.ascontiguousarray(rr_act_mm[keep_act], dtype=np.float64)
    nn_sub = np.ascontiguousarray(nn_act[keep_act], dtype=np.float64)
    local_seed_idx = int(act_to_local[seed_act_idx])

    # Compute exact all-pairs geodesic distances on the full active hemisphere mesh
    # (max_distance = 2.1 * radius_mm guarantees all true shortest paths within the
    # disk are exact by triangle inequality without cropped-boundary detours!)
    if tris_act.size > 0:
        full_d = _compute_mesh_geodesic_matrix(
            rr_act_mm,
            tris_act,
            source_indices=keep_act,
            max_distance=2.1 * float(radius_mm),
        )
        geodesic_mm = _symmetrize_geodesic_matrix(
            np.ascontiguousarray(full_d[:, keep_act], dtype=np.float64),
            rr_sub_mm,
        )
    else:
        geodesic_mm = _compute_mesh_geodesic_matrix(rr_sub_mm, tris_sub)

    # Exact per-vertex barycentric triangle areas in mm^2
    if tris_sub.size > 0:
        areas_mm2 = _vertex_areas_mm2(rr_sub_mm * 1e-3, tris_sub)
        # Guard any isolated boundary vertices with median non-zero area
        pos_areas = areas_mm2[areas_mm2 > 0.0]
        fallback_area = float(np.median(pos_areas)) if pos_areas.size > 0 else 1.0
        areas_mm2 = np.where(areas_mm2 > 0.0, areas_mm2, fallback_area)
    else:
        areas_mm2 = np.ones(keep_act.size, dtype=np.float64)

    # Compute column offsets into fixed-orientation fwd["sol"]["data"]
    col_offset = int(sum(len(src[i]["vertno"]) for i in range(hemi_idx)))
    fwd_cols = np.asarray(col_offset + keep_act, dtype=np.int64)

    return CorticalPatch(
        hemi=hemi_tag,
        hemi_idx=hemi_idx,
        subject=subj_name,
        center_vertex=local_seed_idx,
        center_src_vertex=int(vertno[seed_act_idx]),
        center_mri_mm=rr_sub_mm[local_seed_idx].copy(),
        radius_mm=float(radius_mm),
        vertices=np.asarray(vertno[keep_act], dtype=np.int64),
        active_indices=np.asarray(keep_act, dtype=np.int64),
        fwd_col_indices=fwd_cols,
        rr_mm=rr_sub_mm,
        nn=nn_sub,
        tris=tris_sub,
        vertex_areas_mm2=np.asarray(areas_mm2, dtype=np.float64),
        geodesic_mm=geodesic_mm,
    )


def patch_vertex_forward(
    fwd: Any,
    patch: CorticalPatch,
    *,
    info: Optional[Any] = None,
    noise_cov: Optional[Any] = None,
    picks: Any = None,
    nave: float = 1.0,
    apply_ssp: bool = True,
) -> PatchForward:
    """Extract the exact vertex-level whitened cortical normal leadfield for a patch.

    Converts ``fwd`` to surface-normal fixed orientation (``surf_ori=True``,
    ``force_fixed=True``) so opposing sulcal-wall cancellation is preserved
    exactly at vertex resolution, aligns channels to ``info``/``picks``, and
    applies SSP projection and scale-free ``noise_cov`` whitening (including
    ``sqrt(nave)`` scaling for averaged evoked responses).

    Parameters
    ----------
    fwd : mne.Forward
        MNE forward solution whose ``fwd["src"]`` matches ``patch``.
    patch : CorticalPatch
        Extracted cortical patch.
    info : mne.Info, optional
        Measurement info (used for channel picking, SSP projectors, and noise
        covariance whitening). Falls back to ``fwd["info"]`` when omitted.
    noise_cov : mne.Covariance, optional
        Empirical noise covariance for channel whitening.
    picks : str or list of str, optional
        Optional channel selection passed to ``mne.pick_channels_forward``.
    nave : float, default 1.0
        Number of averaged trials (evoked noise covariance is ``noise_cov / nave``,
        so the whitener is scaled by ``sqrt(nave)``).
    apply_ssp : bool, default True
        Whether to apply active SSP projectors from ``info`` when whitening is
        not already handling them.

    Returns
    -------
    PatchForward
        Vertex-level leadfield container with ``gain`` of shape ``(C, V_patch)``.
    """
    mne = _require_mne()

    # Convert to fixed cortical normal orientation (preserving exact sulcal normals)
    fwd_fixed = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, copy=True, verbose=False
    )

    # Determine channel ordering matching info/picks/noise_cov
    fwd_ch_names = list(fwd_fixed["info"]["ch_names"])
    fwd_ch_set = set(fwd_ch_names)
    ref_info = info if info is not None else fwd_fixed["info"]
    bads = set(ref_info.get("bads", ())) | set(fwd_fixed["info"].get("bads", ()))
    if picks is not None:
        picks_to_idx = _picks_to_idx_fn()
        pick_idx = picks_to_idx(ref_info, picks, exclude="bads", allow_empty=False)
        target_chs = [
            ref_info["ch_names"][int(i)]
            for i in pick_idx
            if ref_info["ch_names"][int(i)] in fwd_ch_set
            and ref_info["ch_names"][int(i)] not in bads
        ]
    elif info is not None:
        target_chs = [c for c in info["ch_names"] if c in fwd_ch_set and c not in bads]
    else:
        target_chs = [c for c in fwd_ch_names if c not in bads]

    if noise_cov is not None:
        cov_chs = set(noise_cov["names"])
        target_chs = [c for c in target_chs if c in cov_chs]

    if not target_chs:
        raise ValueError("No common good channels found between forward, info, and noise_cov.")

    fwd_picked = mne.pick_channels_forward(
        fwd_fixed, include=target_chs, ordered=True, verbose=False
    )
    ch_names = list(fwd_picked["info"]["ch_names"])

    # Resolve patch vertex columns inside fwd_picked["src"]
    # (supports both full-brain fwd and local-patch fwd built on a subset src!)
    fwd_src = fwd_picked["src"]
    hemi_idx = patch.hemi_idx if patch.hemi_idx < len(fwd_src) else 0
    fwd_vertno = np.asarray(fwd_src[hemi_idx]["vertno"], dtype=np.int64)
    col_offset = int(sum(len(fwd_src[i]["vertno"]) for i in range(hemi_idx)))

    v_to_col = {int(v): col_offset + i for i, v in enumerate(fwd_vertno)}
    cols: List[int] = []
    missing_v: List[int] = []
    for v in patch.vertices:
        c = v_to_col.get(int(v))
        if c is None:
            missing_v.append(int(v))
        else:
            cols.append(c)
    if missing_v:
        raise ValueError(
            f"{len(missing_v)} patch vertices are not present in fwd['src'][{hemi_idx}]['vertno']."
        )

    G_raw = np.ascontiguousarray(
        np.asarray(fwd_picked["sol"]["data"], dtype=np.float64)[:, cols],
        dtype=np.float64,
    )

    # Determine modality tag and channel types
    ch_types_list = list(fwd_picked["info"].get_channel_types())
    ch_types = set(ch_types_list)
    if ch_types.issubset({"eeg"}):
        modality = "EEG"
    elif ch_types.issubset({"seeg", "ecog", "dbs"}):
        modality = "SEEG"
    else:
        modality = "MEG"

    # Optional SSP projector & noise whitening
    ssp_proj: Optional[np.ndarray] = None
    whitener: Optional[np.ndarray] = None
    rank = len(ch_names)
    nave_f = max(float(nave), 1.0)

    if noise_cov is not None:
        # Ensure info passed to compute_whitener has 'projs' and 'bads'
        if apply_ssp:
            if info is not None and "projs" in info:
                w_info = info
            else:
                w_info = mne.create_info(
                    ch_names=ch_names,
                    sfreq=1000.0,
                    ch_types=ch_types_list,
                )
                with w_info._unlock():
                    w_info["projs"] = list(fwd_picked["info"].get("projs", []))
            eff_cov = noise_cov
        else:
            w_info = mne.create_info(
                ch_names=ch_names,
                sfreq=1000.0,
                ch_types=ch_types_list,
            )
            with w_info._unlock():
                w_info["projs"] = []
            eff_cov = noise_cov.copy()
            eff_cov["projs"] = []

        if apply_ssp and len(w_info.get("projs", ())) > 0:
            make_proj = _make_projector_fn()
            ssp_proj_arr, ncomp_w, _ = make_proj(w_info["projs"], ch_names)
            if int(ncomp_w) > 0:
                ssp_proj = np.ascontiguousarray(ssp_proj_arr, dtype=np.float64)

        W_mat, ch_w = mne.cov.compute_whitener(
            eff_cov,
            w_info,
            picks=ch_names,
            verbose=False,
        )
        W_arr = np.asarray(W_mat, dtype=np.float64)
        if list(ch_w) != ch_names:
            order = [list(ch_w).index(c) for c in ch_names]
            W_arr = W_arr[np.ix_(order, order)]
        # Scale by sqrt(nave) so whitened evoked noise has unit variance
        whitener = np.ascontiguousarray(W_arr * np.sqrt(nave_f))
        # Numerical rank of whitener
        sv = np.linalg.svd(whitener, compute_uv=False)
        rank = int(np.sum(sv > 1e-10 * (sv[0] if sv.size > 0 else 1.0)))
        G_eff = np.ascontiguousarray(whitener @ G_raw, dtype=np.float64)
    else:
        proj_info = info if info is not None else fwd_picked["info"]
        if apply_ssp and len(proj_info.get("projs", ())) > 0:
            make_proj = _make_projector_fn()
            ssp_proj_arr, ncomp, _ = make_proj(proj_info["projs"], ch_names)
            ssp_proj = np.ascontiguousarray(ssp_proj_arr, dtype=np.float64)
            rank = max(len(ch_names) - int(ncomp), 1)
            G_eff = np.ascontiguousarray(ssp_proj @ G_raw, dtype=np.float64)
        else:
            G_eff = G_raw.copy()

    return PatchForward(
        gain=G_eff,
        raw_gain=G_raw,
        ch_names=ch_names,
        patch=patch,
        ch_types=ch_types_list,
        whitener=whitener,
        ssp_projector=ssp_proj,
        nave=nave_f,
        rank=rank,
        modality=modality,
    )


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2: Two-Stage Neural-Field Patch Dipole Fitter
# ---------------------------------------------------------------------------


def _compute_sulcal_cancellation_curve(
    G_vert: np.ndarray,
    patch: CorticalPatch,
    center_idx: int,
    sigma_grid_mm: np.ndarray,
) -> np.ndarray:
    """Compute geometric sulcal-cancellation fraction across patch radii at ``center_idx``.

    Defined as ``1 - ||G_vert @ w(sigma)||_2 / sum_v (||G_vert[:, v]||_2 * w_v(sigma))``.
    Equals ``0`` for a point dipole (``sigma = 0``) and approaches ``1`` when
    opposing sulcal walls cancel out.
    """
    col_norms = np.linalg.norm(G_vert, axis=0)
    d_row = patch.geodesic_mm[int(center_idx)]
    curve = np.zeros(len(sigma_grid_mm), dtype=np.float64)
    for si, sigma in enumerate(sigma_grid_mm):
        w = geodesic_gaussian_kernel(
            d_row,
            float(sigma),
            vertex_areas_mm2=patch.vertex_areas_mm2,
            normalize=True,
        )
        coherent = float(np.linalg.norm(G_vert @ w))
        incoherent = float(np.dot(col_norms, w))
        curve[si] = 0.0 if incoherent <= 1e-15 else float(np.clip(1.0 - coherent / incoherent, 0.0, 1.0))
    return curve


def _trapezoidal_quadrature_weights(grid: np.ndarray) -> np.ndarray:
    """Return normalized trapezoidal quadrature weights for a 1D parameter grid."""
    g = np.asarray(grid, dtype=np.float64).ravel()
    n = g.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    order = np.argsort(g)
    gs = g[order]
    ds = np.diff(gs)
    w_sorted = np.zeros(n, dtype=np.float64)
    w_sorted[0] = 0.5 * ds[0]
    w_sorted[-1] = 0.5 * ds[-1]
    if n > 2:
        w_sorted[1:-1] = 0.5 * (ds[:-1] + ds[1:])
    total = float(np.sum(w_sorted))
    if total <= 1e-15:
        w_sorted = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w_sorted = w_sorted / total

    w_out = np.empty(n, dtype=np.float64)
    w_out[order] = w_sorted
    return w_out


def _stage1_grid_posterior(
    Y_w: np.ndarray,
    G_w: np.ndarray,
    patch: CorticalPatch,
    sigma_grid_mm: np.ndarray,
    *,
    rank: int,
    overdispersion: str = "auto",
    n_eff_time: Optional[float] = None,
    sigma_prior: str = "uniform_continuous",
) -> Dict[str, Any]:
    """Exact Stage-1 profile-likelihood / Bayesian grid posterior over ``(v0, sigma)``.

    Notes
    -----
    At each candidate ``(v0, sigma)``, the scalar temporal waveform ``q(t)`` is
    profiled out in whitened sensor space via orthogonal projection onto the
    unit spatial topography ``u(v0, sigma) = (G_w @ w) / ||G_w @ w||_2``. This
    implicitly places a flat (uninformative) prior on the projected *sensor*
    amplitude ``a(t) = ||G_w @ w||_2 * q(t)`` rather than a fixed prior on the
    unnormalized source moment ``q(t)``, so sulcal-wall cancellation affects
    the likelihood strictly through the normalized spatial topography.

    Candidate cortical centers ``v0`` are area-weighted by
    ``patch.vertex_areas_mm2`` (uniform prior per unit cortical surface area).
    When ``sigma_prior="uniform_continuous"`` (default), candidate patch radii
    use normalized trapezoidal quadrature weights ``Delta sigma_i`` so that
    non-uniform ``sigma_grid_mm`` spacing does not bias posterior marginals or
    ``log_bayes_factor_patch_vs_point``.
    """
    if sigma_prior not in ("uniform_continuous", "uniform_grid"):
        raise ValueError(
            f"Unsupported sigma_prior={sigma_prior!r}; expected 'uniform_continuous' or 'uniform_grid'."
        )

    n_ch, n_t = Y_w.shape
    n_v = patch.n_vertices
    n_s = int(sigma_grid_mm.size)

    tot_energy = float(np.sum(Y_w * Y_w))
    if tot_energy <= 1e-30:
        raise ValueError("Target sensor data has zero energy.")

    sse_grid = np.empty((n_v, n_s), dtype=np.float64)
    gof_grid = np.empty((n_v, n_s), dtype=np.float64)
    u_cache: List[np.ndarray] = []
    norm_cache: List[np.ndarray] = []

    for si, sigma in enumerate(sigma_grid_mm):
        K = geodesic_gaussian_kernel(
            patch.geodesic_mm,
            float(sigma),
            vertex_areas_mm2=patch.vertex_areas_mm2,
            normalize=True,
        )  # (V_cand, V)
        G_eff = G_w @ K.T  # (C, V_cand)
        norms = np.linalg.norm(G_eff, axis=0)  # (V_cand,)
        valid = norms > 1e-15
        U = np.zeros_like(G_eff)
        U[:, valid] = G_eff[:, valid] / norms[None, valid]
        u_cache.append(U)
        norm_cache.append(norms)

        # Profile projection onto unit spatial topography u(v0, sigma)
        proj = U.T @ Y_w  # (V_cand, T)
        expl = np.sum(proj * proj, axis=1)  # (V_cand,)
        sse_s = np.maximum(tot_energy - expl, 0.0)
        sse_s[~valid] = tot_energy
        sse_grid[:, si] = sse_s
        gof_grid[:, si] = 100.0 * (1.0 - sse_s / tot_energy)

    # Effective temporal degrees of freedom & overdispersion calibration
    t_eff = float(n_t) if n_eff_time is None else float(max(min(n_eff_time, n_t), 1.0))
    time_scale = t_eff / float(n_t)
    sse_min = float(np.min(sse_grid))
    dof_resid = max(float(max(rank, 1) - 1) * t_eff, 1.0)

    if overdispersion == "none":
        tau2 = 1.0
    elif overdispersion == "auto":
        # Calibrate to max(1.0, reduced chi-square): exact unit-variance Gaussian
        # on well-specified synthetic data, well-calibrated credible intervals on real MEG!
        tau2 = max(1.0, (time_scale * sse_min) / dof_resid)
    elif overdispersion == "empirical":
        tau2 = max((time_scale * sse_min) / dof_resid, 1e-12)
    else:
        raise ValueError(
            f"Unsupported overdispersion={overdispersion!r}; expected 'auto', 'none', or 'empirical'."
        )

    # Surface-area prior weights over cortical centers v0
    areas = np.maximum(np.asarray(patch.vertex_areas_mm2, dtype=np.float64).ravel(), 0.0)
    area_sum = float(np.sum(areas))
    p_v0 = areas / area_sum if area_sum > 1e-15 else np.full(n_v, 1.0 / max(n_v, 1), dtype=np.float64)

    # Prior quadrature weights over sigma
    if sigma_prior == "uniform_continuous":
        p_sigma_full = _trapezoidal_quadrature_weights(sigma_grid_mm)
    else:
        p_sigma_full = np.full(n_s, 1.0 / float(n_s), dtype=np.float64)

    prior_grid = np.outer(p_v0, p_sigma_full)  # (V, S), sums to 1

    # Log profile likelihood up to additive constant
    log_lik = -0.5 * (time_scale / tau2) * sse_grid  # (V, S)
    log_lik_shift = log_lik - float(np.max(log_lik))
    unnorm = prior_grid * np.exp(log_lik_shift)
    post = unnorm / max(float(np.sum(unnorm)), 1e-300)

    post_v0 = np.sum(post, axis=1)
    post_sigma = np.sum(post, axis=0)

    # Continuous MAP mode under uniform density over cortical area x sigma
    v_map, s_map_idx = np.unravel_index(int(np.argmax(log_lik)), log_lik.shape)
    v_map = int(v_map)
    s_map_idx = int(s_map_idx)
    sigma_map = float(sigma_grid_mm[s_map_idx])
    sigma_mean = float(np.sum(post_sigma * sigma_grid_mm))

    # 90% posterior credible interval via marginal CDF (respecting sorted sigma order)
    s_order = np.argsort(sigma_grid_mm)
    s_sorted = sigma_grid_mm[s_order]
    cdf = np.cumsum(post_sigma[s_order])
    ci_lo = float(s_sorted[min(int(np.searchsorted(cdf, 0.05)), n_s - 1)])
    ci_hi = float(s_sorted[min(int(np.searchsorted(cdf, 0.95)), n_s - 1)])

    # Marginal log Bayes factor: finite patch (sigma > 0) vs point dipole (sigma == 0)
    zero_mask = sigma_grid_mm <= 0.0
    pos_mask = ~zero_mask
    if np.any(zero_mask) and np.any(pos_mask):
        def _weighted_logsumexp(ll: np.ndarray, weights: np.ndarray) -> float:
            m = float(np.max(ll))
            val = float(np.sum(weights * np.exp(ll - m)))
            return m + float(np.log(max(val, 1e-300)))

        if sigma_prior == "uniform_continuous":
            w_pos_s = _trapezoidal_quadrature_weights(sigma_grid_mm[pos_mask])
        else:
            n_pos = int(np.sum(pos_mask))
            w_pos_s = np.full(n_pos, 1.0 / float(n_pos), dtype=np.float64)
        n_zero = int(np.sum(zero_mask))
        w_zero_s = np.full(n_zero, 1.0 / float(n_zero), dtype=np.float64)

        w_pos_grid = np.outer(p_v0, w_pos_s)
        w_zero_grid = np.outer(p_v0, w_zero_s)

        log_bf = (
            _weighted_logsumexp(log_lik[:, pos_mask], w_pos_grid)
            - _weighted_logsumexp(log_lik[:, zero_mask], w_zero_grid)
        )
        gof_point = float(np.max(gof_grid[:, zero_mask]))
    else:
        log_bf = 0.0
        gof_point = float(np.max(gof_grid[:, 0]))

    gof_patch = float(gof_grid[v_map, s_map_idx])

    # MAP cortical spatial weights & temporal waveform q*(t)
    w_map = geodesic_gaussian_kernel(
        patch.geodesic_mm[v_map],
        sigma_map,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=True,
    )
    u_map = u_cache[s_map_idx][:, v_map]
    g_norm_map = float(norm_cache[s_map_idx][v_map])
    # Projected whitened waveform along unit vector u_map, converted to dipole amplitude q*(t)
    y_proj_t = u_map @ Y_w  # (T,)
    q_map = y_proj_t / max(g_norm_map, 1e-30)
    y_pred_w = np.outer(u_map, y_proj_t)  # (C, T)

    cancel_curve = _compute_sulcal_cancellation_curve(G_w, patch, v_map, sigma_grid_mm)

    return {
        "v_map": v_map,
        "s_map_idx": s_map_idx,
        "sigma_map": sigma_map,
        "sigma_mean": sigma_mean,
        "sigma_ci90": (ci_lo, ci_hi),
        "posterior_v0_sigma": post,
        "posterior_sigma": post_sigma,
        "posterior_v0": post_v0,
        "log_bf": float(log_bf),
        "gof_point": gof_point,
        "gof_patch": gof_patch,
        "gof_grid": gof_grid,
        "w_map": w_map,
        "q_map": q_map,
        "y_pred_w": y_pred_w,
        "cancel_curve": cancel_curve,
        "noise_scale_eff": float(np.sqrt(tau2)),
        "n_eff_time": t_eff,
    }


def build_patch_mosaic_simulator(
    patch: CorticalPatch,
    gain_matrix: np.ndarray,
    *,
    center_vertex: Optional[int] = None,
    stim_sigma_mm: float = 6.0,
    stim_onset_ms: float = 5.0,
    stim_tau_ms: float = 12.0,
    stim_scale: float = 1.0,
    kernel_sigma_mm: float = 6.0,
    lateral_scale: float = 0.25,
    lateral_cv_mm_ms: float = 1.5,
    model_a: float = 0.0,
    model_b: float = -0.35,
    model_d: float = 0.07,
    model_g: float = -0.65,
    model_tau: float = 1.0,
    dt_ms: float = 0.5,
    period_ms: float = 2.0,
    simulation_length_ms: float = 60.0,
    mexican_hat: bool = False,
    cutoff_sigma: float = 2.8,
) -> Tuple[Any, List[np.ndarray], sp.csr_matrix]:
    """Construct a vertex-level TVB Mosaic neural-field simulator on ``patch``.

    Uses a resting-centered ``Generic2dOscillator`` subnetwork with sparse
    geodesic ``IntraProjection`` lateral coupling, a geodesic Gaussian
    thalamocortical ``StimuliRegion`` pulse, and an explicit vertex-level
    ``monitors.Projection`` sensor gain matrix.

    Returns
    -------
    msim : tvb.simulator.mosaic.Simulator
        Configured Mosaic simulator ready for ``.run()`` or ``FitProblem``.
    initial_conditions : list of np.ndarray
        Exact zero resting state ``[np.zeros((2, V, 1))]``.
    W_lat : scipy.sparse.csr_matrix
        Normalized sparse geodesic lateral coupling matrix.
    """
    from tvb.datatypes import connectivity, equations, patterns
    from tvb.simulator import integrators, models, monitors
    from tvb.simulator.mosaic import (
        IntraProjection,
        NetworkSet,
        Simulator as MosaicSimulator,
        Subnetwork,
        coupling as mosaic_coupling,
    )

    n_v = patch.n_vertices
    c_idx = patch.center_vertex if center_vertex is None else int(center_vertex)

    W_lat = build_local_field_connectivity(
        patch,
        kernel_sigma_mm=float(kernel_sigma_mm),
        mexican_hat=mexican_hat,
        cutoff_sigma=float(cutoff_sigma),
    )
    L_lat = build_local_field_lengths(patch, W_lat)

    model = models.Generic2dOscillator(
        a=np.array([float(model_a)]),
        b=np.array([float(model_b)]),
        c=np.array([0.0]),
        d=np.array([float(model_d)]),
        e=np.array([0.0]),
        f=np.array([1.0]),
        g=np.array([float(model_g)]),
        tau=np.array([float(model_tau)]),
        I=np.array([0.0]),
    )
    model.configure()

    proj = IntraProjection(
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=W_lat,
        lengths=L_lat,
        cv=float(lateral_cv_mm_ms),
        dt=float(dt_ms),
        scale=float(lateral_scale),
        cfun=mosaic_coupling.Linear(a=np.array([1.0])),
    )

    subnet = Subnetwork(
        name="patch",
        model=model,
        scheme=integrators.HeunDeterministic(dt=float(dt_ms)),
        nnodes=n_v,
        node_indices=np.arange(n_v, dtype=np.int64),
        projections=[proj],
    )

    # Spatial geodesic Gaussian stimulus profile centered on MAP vertex (peak = 1)
    sigma_eff = max(float(stim_sigma_mm), 2.5)
    w_stim = geodesic_gaussian_kernel(
        patch.geodesic_mm[c_idx],
        sigma_eff,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=False,
    )
    w_stim = w_stim / max(float(np.max(w_stim)), 1e-12)

    mini_conn = connectivity.Connectivity(
        weights=np.zeros((n_v, n_v), dtype=np.float64),
        tract_lengths=np.zeros((n_v, n_v), dtype=np.float64),
        centres=patch.rr_mm.copy(),
        region_labels=np.array([f"{patch.hemi}_{int(v)}" for v in patch.vertices]),
        speed=np.array([float(lateral_cv_mm_ms)]),
    )
    mini_conn.configure()

    # Smooth Gaussian afferent pulse volley
    sigma_t = max(float(stim_tau_ms) / 2.355, float(dt_ms))
    temporal_eq = equations.Gaussian(
        parameters={
            "amp": 1.0,
            "midpoint": float(stim_onset_ms) + 1.0 * sigma_t,
            "sigma": sigma_t,
            "offset": 0.0,
        }
    )
    stim = patterns.StimuliRegion(
        connectivity=mini_conn,
        temporal=temporal_eq,
        weight=w_stim,
    )
    subnet.add_stimulus(
        stimulus=stim,
        stimulus_cvar=np.r_[0],
        projection_scale=float(stim_scale),
    )

    nets = NetworkSet(subnets=[subnet], projections=[]).configure()

    mon = monitors.Projection(period=float(period_ms), obsnoise=None)
    mon.gain = np.ascontiguousarray(gain_matrix, dtype=np.float64)

    msim = MosaicSimulator(
        nets=nets,
        monitors=[mon],
        simulation_length=float(simulation_length_ms),
    )
    msim.configure()

    ic0 = [np.zeros((2, n_v, 1), dtype=np.float64)]
    return msim, ic0, W_lat


def _stage2_mosaic_refinement(
    Y_w: np.ndarray,
    G_w: np.ndarray,
    patch: CorticalPatch,
    stage1: Dict[str, Any],
    times_s: np.ndarray,
    *,
    dt_ms: float = 0.5,
    kernel_sigma_mm: float = 6.0,
    lateral_cv_mm_ms: float = 1.5,
    stim_onset_ms: Optional[float] = None,
    stim_tau_ms: Optional[float] = None,
    maxiter: int = 40,
    fit_cv: bool = False,
) -> Dict[str, Any]:
    """Stage-2 differentiable spatiotemporal neural-field refinement via C++ adjoints."""
    from tvb.simulator.fit import (
        FitParameter,
        FitProblem,
        GaussianPrior,
        ScipyOptimizer,
        TrajectoryTarget,
    )

    n_ch, n_t = Y_w.shape
    t_ms = (times_s - times_s[0]) * 1e3
    if n_t < 4:
        raise ValueError("Stage-2 neural-field refinement requires at least 4 time samples.")

    # Resample target cleanly onto an integer multiple of dt_ms (target period ~ 2.0 ms)
    # matching monitors.Projection midpoint emission timestamps (k + 0.5) * period_ms
    raw_dt_ms = float(np.median(np.diff(t_ms)))
    target_period_ms = max(float(dt_ms), round(max(raw_dt_ms, 2.0) / float(dt_ms)) * float(dt_ms))
    sim_len_ms = max(float(t_ms[-1] - t_ms[0]) + target_period_ms, 4.0 * target_period_ms)
    n_out_steps = int(round(sim_len_ms / target_period_ms))
    sim_len_ms = n_out_steps * target_period_ms
    t_grid_ms = (np.arange(n_out_steps, dtype=np.float64) + 0.5) * target_period_ms

    # Linearly interpolate Y_w onto the monitor sample times
    Y_grid = np.empty((n_ch, n_out_steps), dtype=np.float64)
    for ci in range(n_ch):
        Y_grid[ci] = np.interp(t_grid_ms, t_ms, Y_w[ci])

    # Normalize sensor scale so neural-field states O(1) directly match target O(1)
    y_rms = float(np.sqrt(np.mean(Y_grid * Y_grid)))
    if y_rms <= 1e-15:
        y_rms = 1.0
    Y_norm = Y_grid / y_rms

    v_map = int(stage1["v_map"])
    sigma_map = float(stage1["sigma_map"])
    sigma_stim_eff = max(sigma_map, 2.5)
    # Match exact w_stim profile used inside build_patch_mosaic_simulator
    w_stim_ref = geodesic_gaussian_kernel(
        patch.geodesic_mm[v_map],
        sigma_stim_eff,
        vertex_areas_mm2=patch.vertex_areas_mm2,
        normalize=False,
    )
    w_stim_ref = w_stim_ref / max(float(np.max(w_stim_ref)), 1e-12)
    g_patch_norm = float(np.linalg.norm(G_w @ w_stim_ref))
    if g_patch_norm <= 1e-15:
        g_patch_norm = float(np.linalg.norm(G_w[:, v_map]))
    gain_scale = np.sqrt(float(n_ch)) / max(g_patch_norm, 1e-15)
    G_scaled = G_w * gain_scale

    # Determine polarity, afferent onset & pulse width directly from Stage-1 MAP waveform
    q_map = stage1["q_map"]
    peak_idx = int(np.argmax(np.abs(q_map)))
    polarity = 1.0 if q_map[peak_idx] >= 0.0 else -1.0
    q_aligned = polarity * q_map
    q_peak = max(float(q_aligned[peak_idx]), 1e-30)

    # Estimate rise-to-peak width from half-maximum of dominant deflection
    above_half = np.where(q_aligned >= 0.5 * q_peak)[0]
    if above_half.size >= 2:
        t_half_start = float(t_ms[above_half[0]])
        t_peak_ms = float(t_ms[peak_idx])
        rise_ms = max(t_peak_ms - t_half_start, 4.0)
        est_tau_ms = float(np.clip(1.6 * rise_ms, 8.0, 35.0))
        est_onset_ms = max(float(dt_ms), t_half_start - 0.15 * est_tau_ms)
    else:
        est_tau_ms = 14.0
        est_onset_ms = max(float(dt_ms), float(t_ms[peak_idx]) - 10.0)

    tau_use = est_tau_ms if stim_tau_ms is None else float(stim_tau_ms)
    onset_use = est_onset_ms if stim_onset_ms is None else max(float(dt_ms), float(stim_onset_ms))

    # Build Mosaic neural-field simulator with exact (V=0, W=0) resting baseline (a=0)
    # and unit projection_scale=1.0 so FitParameter("stimulus.scale") equals the exact amplitude!
    G_oriented = polarity * G_scaled
    msim, ic0, W_lat = build_patch_mosaic_simulator(
        patch,
        G_oriented,
        center_vertex=v_map,
        stim_sigma_mm=sigma_stim_eff,
        stim_onset_ms=onset_use,
        stim_tau_ms=tau_use,
        stim_scale=1.0,
        kernel_sigma_mm=float(kernel_sigma_mm),
        lateral_scale=0.20,
        lateral_cv_mm_ms=float(lateral_cv_mm_ms),
        model_a=0.0,
        model_b=-0.25,
        model_d=0.08,
        model_g=-0.90,
        model_tau=1.0,
        dt_ms=float(dt_ms),
        period_ms=target_period_ms,
        simulation_length_ms=sim_len_ms,
    )

    # Target tensor shape (T, 1, C, 1) for FitProblem
    target_tvb = np.ascontiguousarray(Y_norm.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)

    fit_params = [
        FitParameter("stimulus.scale", initial=1.5, bounds=(0.05, 15.0)),
        FitParameter("patch.g", initial=-0.90, bounds=(-3.0, -0.35)),
        FitParameter("patch.b", initial=-0.25, bounds=(-2.5, 0.0)),
        FitParameter("patch.d", initial=0.08, bounds=(0.015, 0.35)),
        FitParameter("patch.intra.scale", initial=0.20, bounds=(0.0, 0.60)),
    ]
    priors = [
        GaussianPrior("patch.g", mean=-0.90, std=1.0),
        GaussianPrior("patch.b", mean=-0.25, std=1.0),
        GaussianPrior("patch.d", mean=0.08, std=0.15),
        GaussianPrior("patch.intra.scale", mean=0.20, std=0.40),
    ]
    if fit_cv:
        fit_params.append(
            FitParameter("patch.intra.cv", initial=float(lateral_cv_mm_ms), bounds=(0.3, 6.0))
        )
        priors.append(GaussianPrior("patch.intra.cv", mean=float(lateral_cv_mm_ms), std=2.0))

    prob = FitProblem(
        msim,
        params=fit_params,
        targets=[TrajectoryTarget(target_tvb)],
        priors=priors,
        initial_states=ic0,
    )

    z0 = prob.initial_z()
    loss_init, _ = prob.loss_and_grad(z0)
    opt = ScipyOptimizer("L-BFGS-B", maxiter=int(maxiter))
    fit_res = opt.run(prob)

    # Predict fitted whitened sensor trajectory on grid, then interpolate back to times_s
    pred_list = prob.predict(fit_res.z)
    pred_item = pred_list[0]
    if isinstance(pred_item, tuple):
        t_pred_ms = np.asarray(pred_item[0], dtype=np.float64).ravel()
        pred_arr = pred_item[1]
    else:
        t_pred_ms = t_grid_ms
        pred_arr = pred_item
    y_pred_grid_norm = np.asarray(pred_arr[:, 0, :, 0], dtype=np.float64).T  # (C, n_out)
    y_pred_grid = y_pred_grid_norm * y_rms
    if t_pred_ms.size != y_pred_grid.shape[1]:
        t_pred_ms = t_grid_ms[: y_pred_grid.shape[1]]

    y_pred_orig = np.empty((n_ch, n_t), dtype=np.float64)
    for ci in range(n_ch):
        y_pred_orig[ci] = np.interp(t_ms, t_pred_ms, y_pred_grid[ci])

    # Compute exact GOF on original time grid
    sse_nf = float(np.sum((Y_w - y_pred_orig) ** 2))
    tot_energy = float(np.sum(Y_w ** 2))
    gof_nf = float(100.0 * (1.0 - sse_nf / max(tot_energy, 1e-30)))

    # Also extract vertex-level source trajectories V(v, t) at fitted parameters for stc export
    fitted_params = {k: float(np.asarray(v).ravel()[0]) for k, v in fit_res.params.items()}
    sim_src, ic_src, _ = build_patch_mosaic_simulator(
        patch,
        np.eye(patch.n_vertices, dtype=np.float64),
        center_vertex=v_map,
        stim_sigma_mm=sigma_stim_eff,
        stim_onset_ms=onset_use,
        stim_tau_ms=tau_use,
        stim_scale=fitted_params["stimulus.scale"],
        kernel_sigma_mm=float(kernel_sigma_mm),
        lateral_scale=fitted_params["patch.intra.scale"],
        lateral_cv_mm_ms=fitted_params.get("patch.intra.cv", float(lateral_cv_mm_ms)),
        model_a=0.0,
        model_b=fitted_params["patch.b"],
        model_d=fitted_params["patch.d"],
        model_g=fitted_params["patch.g"],
        model_tau=1.0,
        dt_ms=float(dt_ms),
        period_ms=target_period_ms,
        simulation_length_ms=sim_len_ms,
    )
    ((t_src_raw, v_traj_raw),) = sim_src.run(initial_conditions=ic_src)
    t_src_ms = np.asarray(t_src_raw, dtype=np.float64).ravel()
    v_grid = np.asarray(v_traj_raw[:, 0, :, 0], dtype=np.float64).T * (polarity * y_rms * gain_scale)
    if t_src_ms.size != v_grid.shape[1]:
        t_src_ms = t_grid_ms[: v_grid.shape[1]]
    v_orig = np.empty((patch.n_vertices, n_t), dtype=np.float64)
    for vi in range(patch.n_vertices):
        v_orig[vi] = np.interp(t_ms, t_src_ms, v_grid[vi])

    return {
        "fit_result": fit_res,
        "params": fitted_params,
        "loss_init": float(loss_init),
        "loss_final": float(fit_res.loss),
        "y_pred_w": y_pred_orig,
        "gof_nf": gof_nf,
        "source_activity": v_orig,
    }


def fit_neural_field_patch(
    evoked: Union[Any, np.ndarray],
    fwd: Union[Any, PatchForward],
    patch: CorticalPatch,
    noise_cov: Optional[Any] = None,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    times: Optional[np.ndarray] = None,
    picks: Any = None,
    sigma_grid_mm: Sequence[float] = (0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0, 34.0),
    sigma_prior: str = "uniform_continuous",
    overdispersion: str = "auto",
    n_eff_time: Optional[Union[float, str]] = None,
    refine_neural_field: bool = True,
    dt_ms: float = 0.5,
    kernel_sigma_mm: float = 6.0,
    lateral_cv_mm_ms: float = 1.5,
    stim_onset_ms: Optional[float] = None,
    stim_tau_ms: Optional[float] = None,
    maxiter: int = 40,
    fit_cv: bool = False,
    return_stc: bool = True,
) -> PatchFitResult:
    """Fit a folded-cortex neural-field patch model (position + extent + wave spread).

    **Stage 1** evaluates the exact whitened sensor-space profile likelihood and
    Bayesian posterior :math:`P(v_0, \\sigma \\mid Y)` over all candidate patch
    centers :math:`v_0` (area-weighted by ``patch.vertex_areas_mm2``) and
    geodesic radii :math:`\\sigma` (including the exact point-dipole control
    :math:`\\sigma = 0`). The temporal waveform is profiled out in whitened
    sensor space (implicit flat prior on projected sensor amplitude), and
    ``sigma_prior="uniform_continuous"`` integrates over :math:`\\sigma` with
    trapezoidal quadrature weights so non-uniform grids do not bias the
    marginal Bayes factor.

    **Stage 2** (when ``refine_neural_field=True``) constructs a vertex-level
    TVB Mosaic neural-field subnetwork on ``patch`` with sparse geodesic lateral
    coupling (``IntraProjection``) and optimizes afferent drive
    (``stimulus.scale``), local neural-mass dynamics (``patch.g``, ``patch.b``,
    ``patch.d``), and lateral field coupling strength (``patch.intra.scale``,
    plus optional ``patch.intra.cv`` when ``fit_cv=True``) against the
    whitened spatiotemporal sensor waveforms via C++ reverse-mode adjoints.

    Parameters
    ----------
    evoked : mne.Evoked or np.ndarray, shape ``(C, T)``
        Evoked sensor recording (or pre-whitened NumPy array when ``fwd`` is a
        :class:`PatchForward`).
    fwd : mne.Forward or PatchForward
        MNE forward solution or precomputed :class:`PatchForward`.
    patch : CorticalPatch
        Extracted cortical submesh around the region of interest.
    noise_cov : mne.Covariance, optional
        Noise covariance for whitening (used when ``fwd`` is an ``mne.Forward``).
    tmin, tmax : float, optional
        Time window in seconds for cropping ``evoked``.
    times : np.ndarray, optional
        Time vector in seconds when ``evoked`` is a NumPy array.
    picks : str or list of str, optional
        Optional channel picks passed to :func:`patch_vertex_forward`.
    sigma_grid_mm : sequence of float
        Candidate geodesic patch radii (mm). Include ``0.0`` for exact
        point-dipole comparison and Bayes factor.
    sigma_prior : {"uniform_continuous", "uniform_grid"}, default "uniform_continuous"
        Prior quadrature weighting over ``sigma_grid_mm`` for posterior
        marginals and ``log_bayes_factor_patch_vs_point``.
        ``"uniform_continuous"`` uses normalized trapezoidal weights
        :math:`\\Delta\\sigma_i`; ``"uniform_grid"`` weights each grid point
        equally.
    overdispersion : {"auto", "none", "empirical"}, default "auto"
        Residual noise calibration for Stage-1 posterior credible intervals.
    n_eff_time : float or "bandwidth", optional
        Effective independent temporal degrees of freedom (defaults to ``T``;
        ``"bandwidth"`` uses the filter bandwidth-time product ``2 * BW * dur``).
    refine_neural_field : bool, default True
        Whether to run Stage-2 differentiable Mosaic neural-field refinement.
    dt_ms : float, default 0.5
        Integration time step (ms) for Stage-2 neural-field dynamics.
    kernel_sigma_mm : float, default 6.0
        Geodesic lateral coupling length scale (mm) for Stage 2.
    lateral_cv_mm_ms : float, default 1.5
        Lateral intracortical wave conduction velocity (mm/ms) for Stage 2.
    stim_onset_ms : float, optional
        Onset time (ms relative to window start) of afferent drive in Stage 2
        (estimated automatically from the Stage-1 MAP waveform when omitted).
    stim_tau_ms : float, optional
        FWHM duration (ms) of the smooth Gaussian afferent volley in Stage 2
        (estimated automatically from the Stage-1 MAP waveform when omitted).
    maxiter : int, default 40
        Maximum L-BFGS-B iterations in Stage 2.
    fit_cv : bool, default False
        Whether to also jointly optimize lateral conduction velocity
        ``patch.intra.cv`` via CubicHermite delay adjoints in Stage 2.
    return_stc : bool, default True
        Whether to construct an ``mne.SourceEstimate`` when MNE is available.

    Returns
    -------
    PatchFitResult
        Posterior summary, GOF comparisons, predicted sensor waveforms,
        optional ``SourceEstimate``, and Stage-2 Mosaic adjoint fit details.
    """
    sigma_arr = np.asarray(sigma_grid_mm, dtype=np.float64).ravel()
    if sigma_arr.size == 0 or np.any(sigma_arr < 0.0):
        raise ValueError("sigma_grid_mm must be a non-empty sequence of non-negative radii.")

    # Resolve Evoked vs NumPy input and PatchForward
    is_numpy_input = isinstance(evoked, np.ndarray)
    evoked_win = None
    if is_numpy_input:
        Y_raw_or_w = np.asarray(evoked, dtype=np.float64)
        if Y_raw_or_w.ndim == 1:
            Y_raw_or_w = Y_raw_or_w[:, np.newaxis]
        elif Y_raw_or_w.ndim != 2:
            raise ValueError(
                f"Expected 1D or 2D NumPy sensor array (C, T), got shape {Y_raw_or_w.shape}."
            )
        n_ch_in, n_t = Y_raw_or_w.shape
        if n_t == 0:
            raise ValueError("Sensor data array has zero time samples (T=0).")
        times_s = (
            np.arange(n_t, dtype=np.float64) * 0.001
            if times is None
            else np.asarray(times, dtype=np.float64).ravel()
        )
        if times_s.size != n_t:
            raise ValueError(
                f"`times` length ({times_s.size}) does not match sensor data time axis (T={n_t})."
            )
        if times_s.size > 1 and np.any(np.diff(times_s) <= 0.0):
            raise ValueError("`times` must be strictly increasing.")
        if isinstance(fwd, PatchForward):
            pf = fwd
            if n_ch_in != pf.n_channels:
                raise ValueError(
                    f"Sensor data channel count ({n_ch_in}) does not match PatchForward ({pf.n_channels})."
                )
            Y_w = Y_raw_or_w.copy()
        else:
            pf = patch_vertex_forward(fwd, patch, noise_cov=noise_cov, picks=picks)
            Y_w = pf.whiten_data(Y_raw_or_w)
    else:
        mne = _require_mne()
        evoked_win = evoked.copy()
        if tmin is not None or tmax is not None:
            evoked_win.crop(tmin=tmin, tmax=tmax)
        times_s = np.asarray(evoked_win.times, dtype=np.float64)
        if isinstance(fwd, PatchForward):
            pf = fwd
        else:
            pf = patch_vertex_forward(
                fwd,
                patch,
                info=evoked_win.info,
                noise_cov=noise_cov,
                picks=picks,
                nave=float(getattr(evoked_win, "nave", 1.0)),
            )
        Y_w = pf.whiten_data(evoked_win)

    if pf.n_vertices != patch.n_vertices:
        raise ValueError(
            f"PatchForward vertex count ({pf.n_vertices}) does not match CorticalPatch ({patch.n_vertices})."
        )

    # Resolve effective temporal degrees of freedom (optional bandwidth-time product)
    resolved_n_eff: Optional[float]
    if isinstance(n_eff_time, str):
        if n_eff_time.lower() != "bandwidth":
            raise ValueError(
                f"Unsupported n_eff_time={n_eff_time!r}; expected float, None, or 'bandwidth'."
            )
        dur_s = float(times_s[-1] - times_s[0]) if times_s.size > 1 else 0.0
        if evoked_win is not None and dur_s > 0.0:
            lp = float(evoked_win.info.get("lowpass") or (0.5 * evoked_win.info["sfreq"]))
            hp = float(evoked_win.info.get("highpass") or 0.0)
            bw = max(lp - hp, 1.0)
            resolved_n_eff = float(np.clip(2.0 * bw * dur_s, 1.0, float(Y_w.shape[1])))
        else:
            resolved_n_eff = float(Y_w.shape[1])
    elif n_eff_time is not None:
        resolved_n_eff = float(n_eff_time)
    else:
        resolved_n_eff = None

    # Stage 1: Exact profile-likelihood Bayesian grid posterior over (v0, sigma)
    s1 = _stage1_grid_posterior(
        Y_w,
        pf.gain,
        patch,
        sigma_arr,
        rank=pf.rank,
        overdispersion=overdispersion,
        n_eff_time=resolved_n_eff,
        sigma_prior=sigma_prior,
    )

    v_map = int(s1["v_map"])
    y_pred_w = s1["y_pred_w"]
    gof_nf: Optional[float] = None
    mosaic_res = None
    mosaic_params = None
    mosaic_loss_init = None
    mosaic_loss_final = None
    source_act = np.outer(s1["w_map"], s1["q_map"])  # (V, T)

    # Stage 2: Differentiable Mosaic neural-field refinement
    if refine_neural_field:
        s2 = _stage2_mosaic_refinement(
            Y_w,
            pf.gain,
            patch,
            s1,
            times_s,
            dt_ms=dt_ms,
            kernel_sigma_mm=kernel_sigma_mm,
            lateral_cv_mm_ms=lateral_cv_mm_ms,
            stim_onset_ms=stim_onset_ms,
            stim_tau_ms=stim_tau_ms,
            maxiter=maxiter,
            fit_cv=fit_cv,
        )
        gof_nf = float(s2["gof_nf"])
        mosaic_res = s2["fit_result"]
        mosaic_params = s2["params"]
        mosaic_loss_init = float(s2["loss_init"])
        mosaic_loss_final = float(s2["loss_final"])
        y_pred_w = s2["y_pred_w"]
        source_act = s2["source_activity"]

    # Build MNE SourceEstimate and predicted EvokedArray when requested
    stc_patch = None
    if return_stc:
        try:
            tstep = float(np.median(np.diff(times_s))) if times_s.size > 1 else 0.001
            stc_patch = patch.to_source_estimate(
                source_act,
                tmin=float(times_s[0]),
                tstep=tstep,
            )
        except ImportError:
            stc_patch = None

    evoked_pred = None
    if evoked_win is not None:
        mne = _require_mne()
        ev_info = evoked_win.copy().pick(pf.ch_names).reorder_channels(pf.ch_names).info
        # Reconstruct physical sensor waveforms directly via raw_gain (exact across
        # mixed MEG + EEG scalings without pseudoinverting the whitener)
        y_pred_sens = np.ascontiguousarray(pf.raw_gain @ source_act, dtype=np.float64)
        if pf.ssp_projector is not None:
            y_pred_sens = np.ascontiguousarray(pf.ssp_projector @ y_pred_sens, dtype=np.float64)
        evoked_pred = mne.EvokedArray(
            y_pred_sens,
            ev_info,
            tmin=float(times_s[0]),
            nave=int(round(pf.nave)),
            comment="TVB Neural-Field Patch Fit",
            verbose=False,
        )

    return PatchFitResult(
        patch=patch,
        center_vertex=v_map,
        center_src_vertex=int(patch.vertices[v_map]),
        center_mri_mm=patch.rr_mm[v_map].copy(),
        sigma_grid_mm=sigma_arr,
        sigma_map_mm=float(s1["sigma_map"]),
        sigma_mean_mm=float(s1["sigma_mean"]),
        sigma_ci90_mm=s1["sigma_ci90"],
        posterior_v0_sigma=s1["posterior_v0_sigma"],
        posterior_sigma=s1["posterior_sigma"],
        posterior_v0=s1["posterior_v0"],
        log_bayes_factor_patch_vs_point=float(s1["log_bf"]),
        gof_point_dipole=float(s1["gof_point"]),
        gof_patch=float(s1["gof_patch"]),
        gof_neural_field=gof_nf,
        sulcal_cancellation_curve=s1["cancel_curve"],
        patch_weights_map=s1["w_map"],
        waveform_map=s1["q_map"],
        times=times_s,
        stc_patch=stc_patch,
        evoked_pred=evoked_pred,
        evoked_pred_whitened=y_pred_w,
        mosaic_fit_result=mosaic_res,
        mosaic_params=mosaic_params,
        mosaic_loss_init=mosaic_loss_init,
        mosaic_loss_final=mosaic_loss_final,
        noise_scale_eff=float(s1["noise_scale_eff"]),
        n_eff_time=float(s1["n_eff_time"]),
        stage1_gof_grid=s1["gof_grid"],
    )


__all__ = [
    "CorticalPatch",
    "PatchForward",
    "PatchFitResult",
    "extract_cortical_patch",
    "patch_vertex_forward",
    "geodesic_gaussian_kernel",
    "build_local_field_connectivity",
    "build_local_field_lengths",
    "build_patch_mosaic_simulator",
    "fit_neural_field_patch",
]
