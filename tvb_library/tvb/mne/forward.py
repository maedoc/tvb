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
MNE-Python forward-model bridge and VEP inverse-square sEEG operators for TVB.

Provides :class:`ForwardOperator`, :func:`forward_operator_from_mne`,
:func:`group_seeg_bipolar_pairs`, :func:`vep_inv_square_operator`, and
:func:`project_seeg_to_parcels`.

Pure-NumPy utilities (:func:`group_seeg_bipolar_pairs`,
:func:`vep_inv_square_operator`, :func:`project_seeg_to_parcels`, and
:class:`ForwardOperator` on NumPy arrays) do not require ``mne`` to be installed.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes.sensors import (
    Sensors,
    SensorsEEG,
    SensorsInternal,
    SensorsMEG,
)
from tvb.mne.connectome import (
    _normalize_label_name,
    _require_mne,
    _vertex_areas_mm2,
    is_medial_wall_label,
)
from tvb.mne.io import _EEG_TYPES, _MEG_TYPES, _SEEG_TYPES, sensors_from_mne_info
from tvb.simulator import monitors


_SEEG_CONTACT_RE = re.compile(r"^(?P<shaft>.*?\D)(?P<contact>\d+)$")
_is_medial_wall_label = is_medial_wall_label


def _make_projector_fn():
    """Return MNE's ``make_projector`` across MNE >= 1.6 (``_fiff`` or ``io``)."""
    _require_mne()
    try:
        from mne._fiff.proj import make_projector
    except ImportError:  # pragma: no cover - older MNE fallback
        from mne.io.proj import make_projector  # type: ignore
    return make_projector


def group_seeg_bipolar_pairs(
    ch_names: Sequence[str],
) -> Tuple[List[Tuple[str, str, str]], np.ndarray]:
    """Group monopolar sEEG contacts into adjacent bipolar pairs along each shaft.

    Supports standard clinical/Marseille shaft naming including primed
    left-hemisphere shafts (e.g. ``A1, A2, A'1, A'2, TB'1, TB'2, POL01, POL02``).
    Only strictly consecutive contact indices (``c_{k+1} - c_k == 1``) on the
    same shaft are paired so missing or bad contacts never produce jump pairs.

    Parameters
    ----------
    ch_names : sequence of str
        Ordered monopolar channel names.

    Returns
    -------
    bipolar_pairs : list of (anode, cathode, pair_name)
        Adjacent contact pairs with ``pair_name = f"{anode}-{cathode}"``.
    montage_matrix : np.ndarray, shape ``(n_pairs, len(ch_names))``
        Float64 differencing matrix with ``+1`` on anode and ``-1`` on cathode.
    """
    names = [str(c) for c in ch_names]
    name_to_idx = {c: i for i, c in enumerate(names)}
    shafts: Dict[str, List[Tuple[int, int, str]]] = {}
    shaft_order: List[str] = []

    for orig_idx, raw_name in enumerate(names):
        cleaned = raw_name.strip()
        # Skip channels that are already bipolar (contain '-' separating contacts)
        if "-" in cleaned:
            parts = cleaned.split("-", 1)
            if _SEEG_CONTACT_RE.match(parts[0]) and _SEEG_CONTACT_RE.match(parts[1]):
                continue
        match = _SEEG_CONTACT_RE.match(cleaned)
        if match is None:
            continue
        shaft = match.group("shaft")
        contact_num = int(match.group("contact"))
        if shaft not in shafts:
            shafts[shaft] = []
            shaft_order.append(shaft)
        shafts[shaft].append((contact_num, orig_idx, raw_name))

    bipolar_pairs: List[Tuple[str, str, str]] = []
    for shaft in shaft_order:
        contacts = sorted(shafts[shaft], key=lambda item: (item[0], item[1]))
        for (c0, _i0, n0), (c1, _i1, n1) in zip(contacts[:-1], contacts[1:]):
            if c1 - c0 == 1:
                bipolar_pairs.append((n0, n1, f"{n0}-{n1}"))

    montage = np.zeros((len(bipolar_pairs), len(names)), dtype=np.float64)
    for row, (anode, cathode, _pair_name) in enumerate(bipolar_pairs):
        montage[row, name_to_idx[anode]] = 1.0
        montage[row, name_to_idx[cathode]] = -1.0

    return bipolar_pairs, montage


def _build_explicit_bipolar_montage(
    ch_names: Sequence[str],
    bipolar_pairs: Sequence[Sequence[str]],
) -> Tuple[List[Tuple[str, str, str]], np.ndarray]:
    """Build ``(pairs, montage_matrix)`` from user-specified bipolar pairs."""
    name_to_idx = {str(c): i for i, c in enumerate(ch_names)}
    norm_pairs: List[Tuple[str, str, str]] = []
    for pair in bipolar_pairs:
        if len(pair) == 2:
            anode, cathode = str(pair[0]), str(pair[1])
            pname = f"{anode}-{cathode}"
        elif len(pair) == 3:
            anode, cathode, pname = str(pair[0]), str(pair[1]), str(pair[2])
        else:
            raise ValueError(
                f"Each bipolar pair must have 2 or 3 elements (anode, cathode[, name]), got {pair!r}."
            )
        if anode not in name_to_idx or cathode not in name_to_idx:
            continue
        norm_pairs.append((anode, cathode, pname))

    montage = np.zeros((len(norm_pairs), len(ch_names)), dtype=np.float64)
    for row, (anode, cathode, _pname) in enumerate(norm_pairs):
        montage[row, name_to_idx[anode]] = 1.0
        montage[row, name_to_idx[cathode]] = -1.0
    return norm_pairs, montage


@dataclass
class ForwardOperator:
    """Effective linear forward operator bridging MNE-Python leadfields and TVB monitors.

    Encapsulates ``G_eff = W_cov @ M_montage @ P_ssp @ G_parcel * dipole_scale``
    together with the exact channel picking, SSP projection, montage/referencing,
    and covariance whitening transforms so empirical MNE data and simulated TVB
    monitor outputs live in the exact same observation space.
    """

    gain: np.ndarray
    raw_gain: np.ndarray
    ch_names: List[str]
    out_ch_names: List[str]
    ch_types: List[str]
    source_names: List[str]
    modality: str
    info: Any = None
    sensors: Optional[Sensors] = None
    montage_matrix: Optional[np.ndarray] = None
    whitener: Optional[np.ndarray] = None
    bipolar_pairs: Optional[List[Tuple[str, str, str]]] = None
    source_weights: Optional[np.ndarray] = None
    dipole_scale: float = 1.0
    ssp_projector: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.gain = np.ascontiguousarray(self.gain, dtype=np.float64)
        self.raw_gain = np.ascontiguousarray(self.raw_gain, dtype=np.float64)
        self.ch_names = [str(c) for c in self.ch_names]
        self.out_ch_names = [str(c) for c in self.out_ch_names]
        self.ch_types = [str(t) for t in self.ch_types]
        self.source_names = [str(s) for s in self.source_names]
        self.dipole_scale = float(self.dipole_scale)

    @property
    def n_out(self) -> int:
        return int(self.gain.shape[0])

    @property
    def n_sources(self) -> int:
        return int(self.gain.shape[1])

    def _effective_sensor_operator(self) -> Optional[np.ndarray]:
        """Compose ``W_cov @ M_montage @ P_ssp`` acting on picked sensor data."""
        op: Optional[np.ndarray] = None
        for mat in (self.ssp_projector, self.montage_matrix, self.whitener):
            if mat is None:
                continue
            mat_arr = np.asarray(mat, dtype=np.float64)
            op = mat_arr if op is None else (mat_arr @ op)
        return op

    def apply_to_data(
        self,
        data_or_mne: Any,
        *,
        as_tvb_target: bool = False,
    ) -> np.ndarray:
        """Apply channel picking, SSP, montage, and whitener to MNE data or an ndarray.

        Parameters
        ----------
        data_or_mne : mne.io.BaseRaw, mne.Evoked, mne.Epochs, or np.ndarray
            Empirical or synthetic sensor recording. NumPy arrays may have shape
            ``(n_ch, n_t)`` (MNE convention) or ``(n_t, n_ch)`` when unambiguous.
        as_tvb_target : bool
            If ``True``, reshape output to TVB monitor target layout
            ``(n_t, 1, n_out, 1)`` (or ``(n_t, 1, n_out, n_epochs)`` for ``Epochs``).
            Otherwise returns ``(n_out, n_t)`` (or ``(n_epochs, n_out, n_t)``).
        """
        is_epochs = False
        if isinstance(data_or_mne, np.ndarray):
            arr = np.asarray(data_or_mne, dtype=np.float64)
            if arr.ndim == 2:
                n_picked = len(self.ch_names)
                if arr.shape[0] == n_picked:
                    X = arr
                elif arr.shape[1] == n_picked:
                    X = arr.T
                else:
                    raise ValueError(
                        f"ndarray shape {arr.shape} does not match picked channel count {n_picked}."
                    )
            elif arr.ndim == 3:
                is_epochs = True
                if arr.shape[1] != len(self.ch_names):
                    raise ValueError(
                        f"3D ndarray shape {arr.shape} does not match picked channel count {len(self.ch_names)}."
                    )
                X = arr
            else:
                raise ValueError(f"Expected 2D or 3D ndarray, got shape {arr.shape}.")
        else:
            mne = _require_mne()
            if isinstance(data_or_mne, mne.io.BaseRaw):
                pick_idx = mne.pick_channels(
                    data_or_mne.ch_names, include=self.ch_names, ordered=True
                )
                if len(pick_idx) != len(self.ch_names):
                    missing = set(self.ch_names) - set(data_or_mne.ch_names)
                    raise ValueError(f"Raw is missing required channels: {sorted(missing)}")
                X = np.asarray(data_or_mne.get_data(picks=pick_idx), dtype=np.float64)
            elif isinstance(data_or_mne, mne.Evoked):
                pick_idx = mne.pick_channels(
                    data_or_mne.ch_names, include=self.ch_names, ordered=True
                )
                if len(pick_idx) != len(self.ch_names):
                    missing = set(self.ch_names) - set(data_or_mne.ch_names)
                    raise ValueError(f"Evoked is missing required channels: {sorted(missing)}")
                X = np.asarray(data_or_mne.data[pick_idx], dtype=np.float64)
            elif isinstance(data_or_mne, mne.BaseEpochs):
                is_epochs = True
                pick_idx = mne.pick_channels(
                    data_or_mne.ch_names, include=self.ch_names, ordered=True
                )
                if len(pick_idx) != len(self.ch_names):
                    missing = set(self.ch_names) - set(data_or_mne.ch_names)
                    raise ValueError(f"Epochs is missing required channels: {sorted(missing)}")
                X = np.asarray(data_or_mne.get_data(picks=pick_idx), dtype=np.float64)
            else:
                raise TypeError(
                    "data_or_mne must be an mne Raw/Evoked/Epochs or numpy.ndarray, "
                    f"got {type(data_or_mne).__name__}."
                )

        op = self._effective_sensor_operator()
        if op is not None:
            if is_epochs:
                Y = np.einsum("oc,ect->eot", op, X)
            else:
                Y = op @ X
        else:
            Y = X.copy()

        if as_tvb_target:
            if is_epochs:
                # (n_epochs, n_out, n_t) -> (n_t, 1, n_out, n_epochs)
                return np.ascontiguousarray(
                    np.transpose(Y, (2, 1, 0))[:, np.newaxis, :, :], dtype=np.float64
                )
            # (n_out, n_t) -> (n_t, 1, n_out, 1)
            return np.ascontiguousarray(
                Y.T[:, np.newaxis, :, np.newaxis], dtype=np.float64
            )
        return np.ascontiguousarray(Y, dtype=np.float64)

    def to_tvb_monitor(
        self,
        period_ms: float,
        obsnoise: Any = None,
        voi: Optional[Sequence[int]] = None,
    ) -> monitors.Projection:
        """Build a TVB monitor configured with this operator's explicit gain matrix.

        Works directly inside classic :class:`tvb.simulator.simulator.Simulator`
        (both Python and ``backend="cpp"``), :class:`tvb.simulator.mosaic.Simulator`,
        and :class:`tvb.simulator.fit.FitProblem`. Referencing and whitening are
        already fused into ``self.gain``, so ``EEG.reference`` is set to ``None``
        to prevent double-referencing.
        """
        n_out = self.n_out
        sensors_copy: Optional[Sensors] = None
        if self.sensors is not None:
            sensors_copy = copy.deepcopy(self.sensors)
            sensors_copy.configure()
            if sensors_copy.labels.shape != (n_out,):
                sensors_copy = None

        kwargs: Dict[str, Any] = {
            "period": float(period_ms),
            "obsnoise": obsnoise,
        }
        if voi is not None:
            kwargs["variables_of_interest"] = np.asarray(voi, dtype=int).ravel()

        if self.modality == "EEG" and sensors_copy is not None and isinstance(sensors_copy, SensorsEEG):
            mon: monitors.Projection = monitors.EEG(
                sensors=sensors_copy,
                reference=None,
                **kwargs,
            )
        elif self.modality == "MEG" and sensors_copy is not None and isinstance(sensors_copy, SensorsMEG):
            mon = monitors.MEG(sensors=sensors_copy, **kwargs)
        elif self.modality == "SEEG" and sensors_copy is not None and isinstance(sensors_copy, SensorsInternal):
            mon = monitors.iEEG(sensors=sensors_copy, **kwargs)
        else:
            mon = monitors.Projection(**kwargs)

        # Assign explicit gain (sets _gain and _gain_is_explicit = True)
        mon.gain = self.gain.copy()
        return mon


def _collapse_free_source_space(
    fwd_picked: Any,
    labels: Optional[Sequence[Any]],
    reduction: str,
    *,
    drop_medial_wall: bool = True,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Reduce a surface, volume, or mixed MNE forward solution to ``(n_ch, n_sources)``."""
    mne = _require_mne()
    from mne.io.constants import FIFF

    src = fwd_picked["src"]
    n_ch = int(fwd_picked["sol"]["data"].shape[0])
    src_types = [s.get("type", "") for s in src]
    is_pure_surf = all(t == "surf" for t in src_types)
    is_fixed = fwd_picked["source_ori"] == FIFF.FIFFV_MNE_FIXED_ORI

    if is_pure_surf:
        fwd_fixed = mne.convert_forward_solution(
            fwd_picked, surf_ori=True, force_fixed=True, copy=True, verbose=False
        )
        G_vert = np.asarray(fwd_fixed["sol"]["data"], dtype=np.float64)
        # Precompute per-vertex areas (mm^2) per hemisphere
        surf_areas = [_vertex_areas_mm2(s["rr"], s.get("tris")) for s in src]
        offsets = np.cumsum([0] + [len(s["vertno"]) for s in src])

        if labels is None:
            src_names: List[str] = []
            w_list: List[np.ndarray] = []
            for si, s in enumerate(src):
                hemi_tag = "lh" if s.get("id") == FIFF.FIFFV_MNE_SURF_LEFT_HEMI else "rh"
                vno = np.asarray(s["vertno"], dtype=np.int64)
                src_names.extend([f"{hemi_tag}_{int(v)}" for v in vno])
                w_list.append(surf_areas[si][vno])
            return G_vert, src_names, np.concatenate(w_list) if w_list else np.ones(0)

        surf_idx_by_hemi: Dict[str, int] = {}
        for si, s in enumerate(src):
            if s.get("id") == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
                surf_idx_by_hemi["lh"] = si
            elif s.get("id") == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
                surf_idx_by_hemi["rh"] = si
            else:
                surf_idx_by_hemi["lh" if "lh" not in surf_idx_by_hemi else "rh"] = si

        kept_cols: List[np.ndarray] = []
        kept_names: List[str] = []
        kept_weights: List[float] = []
        for lbl in labels:
            lname = str(lbl.name) if isinstance(lbl, mne.Label) else str(lbl)
            if drop_medial_wall and is_medial_wall_label(lname):
                continue
            if not isinstance(lbl, mne.Label):
                raise KeyError(
                    f"Volume/string label {lname!r} cannot be matched in a pure-surface "
                    "forward source space."
                )
            hemi = str(lbl.hemi)
            if hemi not in surf_idx_by_hemi:
                continue
            si = surf_idx_by_hemi[hemi]
            vno = np.asarray(src[si]["vertno"], dtype=np.int64)
            mask = np.isin(vno, np.asarray(lbl.vertices, dtype=np.int64))
            local_idx = np.flatnonzero(mask)
            if local_idx.size == 0:
                kept_cols.append(np.zeros(n_ch, dtype=np.float64))
                kept_names.append(lname)
                kept_weights.append(0.0)
                continue
            cols = int(offsets[si]) + local_idx
            v_areas = surf_areas[si][vno[local_idx]]
            total_area = float(v_areas.sum())
            if reduction == "area_weighted_normal":
                if total_area > 0.0:
                    w = v_areas / total_area
                else:
                    w = np.full(local_idx.size, 1.0 / local_idx.size, dtype=np.float64)
                col_vec = G_vert[:, cols] @ w
            elif reduction == "mean":
                col_vec = G_vert[:, cols].mean(axis=1)
            elif reduction == "sum":
                col_vec = G_vert[:, cols].sum(axis=1)
            else:
                raise ValueError(
                    f"Unknown reduction {reduction!r}; expected 'area_weighted_normal', 'mean', or 'sum'."
                )
            kept_cols.append(col_vec)
            kept_names.append(lname)
            kept_weights.append(total_area if total_area > 0.0 else float(local_idx.size))

        G_out = np.column_stack(kept_cols) if kept_cols else np.zeros((n_ch, 0), dtype=np.float64)
        return G_out, kept_names, np.asarray(kept_weights, dtype=np.float64)

    # Volumetric or Mixed source space
    G_raw = np.asarray(fwd_picked["sol"]["data"], dtype=np.float64)
    source_nn = np.asarray(fwd_picked["source_nn"], dtype=np.float64)
    mri_head_t = fwd_picked.get("mri_head_t")
    in_head = fwd_picked.get("coord_frame") == FIFF.FIFFV_COORD_HEAD

    # Precompute offsets in vertex units (multiply by 3 when free orientation)
    vert_counts = [len(s["vertno"]) for s in src]
    vert_offsets = np.cumsum([0] + vert_counts)
    surf_areas_map: Dict[int, np.ndarray] = {}
    surf_idx_by_hemi = {}
    vol_idx_by_name: Dict[str, int] = {}

    for si, s in enumerate(src):
        if s.get("type") == "surf":
            surf_areas_map[si] = _vertex_areas_mm2(s["rr"], s.get("tris"))
            if s.get("id") == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
                surf_idx_by_hemi["lh"] = si
            elif s.get("id") == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
                surf_idx_by_hemi["rh"] = si
            else:
                surf_idx_by_hemi["lh" if "lh" not in surf_idx_by_hemi else "rh"] = si
        elif s.get("type") == "vol":
            seg_name = s.get("seg_name")
            if seg_name:
                vol_idx_by_name[str(seg_name)] = si
                vol_idx_by_name[_normalize_label_name(str(seg_name))] = si

    def _surface_normal_gain(si: int) -> np.ndarray:
        """Project surface space ``si`` onto cortical normals -> ``(n_ch, n_v)``."""
        v0, v1 = int(vert_offsets[si]), int(vert_offsets[si + 1])
        if is_fixed:
            return G_raw[:, v0:v1]
        if fwd_picked.get("surf_ori"):
            return G_raw[:, 3 * v0 : 3 * v1].reshape(n_ch, v1 - v0, 3)[:, :, 2]
        vno = np.asarray(src[si]["vertno"], dtype=np.intp)
        nn = np.asarray(src[si]["nn"][vno], dtype=np.float64)
        src_cf = src[si].get("coord_frame")
        if mri_head_t is not None:
            if in_head and src_cf == FIFF.FIFFV_COORD_MRI:
                nn = mne.transforms.apply_trans(mri_head_t, nn, move=False)
            elif (not in_head) and src_cf == FIFF.FIFFV_COORD_HEAD:
                head_mri_t = mne.transforms.invert_transform(mri_head_t)
                nn = mne.transforms.apply_trans(head_mri_t, nn, move=False)
        nrms = np.linalg.norm(nn, axis=1, keepdims=True)
        nn = np.where(nrms > 0.0, nn / np.maximum(nrms, 1e-12), np.array([[0.0, 0.0, 1.0]]))
        G_blk = G_raw[:, 3 * v0 : 3 * v1].reshape(n_ch, v1 - v0, 3)
        return np.einsum("cvk,vk->cv", G_blk, nn)

    def _volume_principal_gain(si: int) -> np.ndarray:
        """Collapse volume space ``si`` to 1D via principal SVD orientation -> ``(n_ch,)``."""
        v0, v1 = int(vert_offsets[si]), int(vert_offsets[si + 1])
        nv = v1 - v0
        if nv == 0:
            return np.zeros(n_ch, dtype=np.float64)
        if is_fixed:
            blk = G_raw[:, v0:v1]
            return blk.sum(axis=1) if reduction == "sum" else blk.mean(axis=1)
        G_blk = G_raw[:, 3 * v0 : 3 * v1].reshape(n_ch, nv, 3)
        G_agg = G_blk.sum(axis=1) if reduction == "sum" else G_blk.mean(axis=1)
        # Principal 3D dipole orientation maximizing sensor energy ||G_agg @ u||
        _u, _s, vt = np.linalg.svd(G_agg, full_matrices=False)
        ori = vt[0]
        # Deterministic sign convention: largest-magnitude component positive
        if ori[int(np.argmax(np.abs(ori)))] < 0.0:
            ori = -ori
        return G_agg @ ori

    if labels is None:
        cols_list: List[np.ndarray] = []
        names_list: List[str] = []
        weights_list: List[np.ndarray] = []
        for si, s in enumerate(src):
            v0, v1 = int(vert_offsets[si]), int(vert_offsets[si + 1])
            vno = np.asarray(s["vertno"], dtype=np.int64)
            if s.get("type") == "surf":
                g_s = _surface_normal_gain(si)
                hemi_tag = "lh" if s.get("id") == FIFF.FIFFV_MNE_SURF_LEFT_HEMI else "rh"
                cols_list.append(g_s)
                names_list.extend([f"{hemi_tag}_{int(v)}" for v in vno])
                weights_list.append(surf_areas_map[si][vno])
            else:
                seg_tag = str(s.get("seg_name") or f"vol{si}")
                if is_fixed:
                    g_v = G_raw[:, v0:v1]
                else:
                    G_blk = G_raw[:, 3 * v0 : 3 * v1].reshape(n_ch, v1 - v0, 3)
                    g_v = np.empty((n_ch, v1 - v0), dtype=np.float64)
                    for k in range(v1 - v0):
                        _u, _sv, vt = np.linalg.svd(G_blk[:, k, :], full_matrices=False)
                        ori = vt[0]
                        if ori[int(np.argmax(np.abs(ori)))] < 0.0:
                            ori = -ori
                        g_v[:, k] = G_blk[:, k, :] @ ori
                cols_list.append(g_v)
                names_list.extend([f"{seg_tag}_{int(v)}" for v in vno])
                weights_list.append(np.ones(v1 - v0, dtype=np.float64))
        G_out = np.hstack(cols_list) if cols_list else np.zeros((n_ch, 0), dtype=np.float64)
        w_out = np.concatenate(weights_list) if weights_list else np.ones(0, dtype=np.float64)
        return G_out, names_list, w_out

    # Regional reduction over mixed / volume labels
    surf_gains_cache: Dict[int, np.ndarray] = {}
    kept_cols = []
    kept_names = []
    kept_weights = []

    for lbl in labels:
        lname = str(lbl.name) if isinstance(lbl, mne.Label) else str(lbl)
        if drop_medial_wall and is_medial_wall_label(lname):
            continue
        if isinstance(lbl, mne.Label):
            hemi = str(lbl.hemi)
            if hemi not in surf_idx_by_hemi:
                continue
            si = surf_idx_by_hemi[hemi]
            if si not in surf_gains_cache:
                surf_gains_cache[si] = _surface_normal_gain(si)
            g_s = surf_gains_cache[si]
            vno = np.asarray(src[si]["vertno"], dtype=np.int64)
            local_idx = np.flatnonzero(np.isin(vno, np.asarray(lbl.vertices, dtype=np.int64)))
            if local_idx.size == 0:
                kept_cols.append(np.zeros(n_ch, dtype=np.float64))
                kept_names.append(lname)
                kept_weights.append(0.0)
                continue
            v_areas = surf_areas_map[si][vno[local_idx]]
            total_area = float(v_areas.sum())
            if reduction == "area_weighted_normal":
                w = (v_areas / total_area) if total_area > 0.0 else np.full(local_idx.size, 1.0 / local_idx.size)
                col_vec = g_s[:, local_idx] @ w
            elif reduction == "mean":
                col_vec = g_s[:, local_idx].mean(axis=1)
            elif reduction == "sum":
                col_vec = g_s[:, local_idx].sum(axis=1)
            else:
                raise ValueError(f"Unknown reduction {reduction!r}.")
            kept_cols.append(col_vec)
            kept_names.append(lname)
            kept_weights.append(total_area if total_area > 0.0 else float(local_idx.size))
        else:
            si = vol_idx_by_name.get(lname)
            if si is None:
                si = vol_idx_by_name.get(_normalize_label_name(lname))
            if si is None:
                raise KeyError(
                    f"Volume label {lname!r} not found in forward source space seg_names."
                )
            kept_cols.append(_volume_principal_gain(si))
            kept_names.append(lname)
            kept_weights.append(float(len(src[si]["vertno"])))

    G_out = np.column_stack(kept_cols) if kept_cols else np.zeros((n_ch, 0), dtype=np.float64)
    return G_out, kept_names, np.asarray(kept_weights, dtype=np.float64)


def _compute_cov_whitener_matrix(
    noise_cov: Any,
    picked_info: Any,
    picked_ch_names: List[str],
    out_ch_names: List[str],
    montage_matrix: Optional[np.ndarray],
    ssp_projector: Optional[np.ndarray] = None,
    *,
    apply_ssp: bool = True,
) -> np.ndarray:
    """Compute a covariance whitening matrix ``W_cov`` matching the post-montage sensor space."""
    _require_mne()
    from mne.cov import compute_whitener

    cov_names = list(noise_cov["names"])
    # Case 1: no montage transformation -> delegate directly to mne.cov.compute_whitener
    # (handles mixed mag/grad/eeg scalings, SSP rank, and regularization).
    if montage_matrix is None and all(ch in cov_names for ch in out_ch_names):
        if not apply_ssp:
            eff_info = picked_info.copy()
            with eff_info._unlock():
                eff_info["projs"] = []
            eff_cov = noise_cov.copy()
            eff_cov["projs"] = []
        else:
            eff_info = picked_info
            eff_cov = noise_cov
        W_cov, ch_w = compute_whitener(
            eff_cov, eff_info, picks=picked_ch_names, pca=False, verbose=False
        )
        W_cov = np.asarray(W_cov, dtype=np.float64)
        if list(ch_w) != out_ch_names:
            order = [list(ch_w).index(c) for c in out_ch_names]
            W_cov = W_cov[np.ix_(order, order)]
        return W_cov

    if out_ch_names != picked_ch_names and all(ch in cov_names for ch in out_ch_names):
        # Covariance already computed directly on bipolar / out_ch_names
        idx = [cov_names.index(c) for c in out_ch_names]
        C_raw = np.asarray(noise_cov["data"], dtype=np.float64)
        if C_raw.ndim == 1:
            C = np.diag(C_raw[idx])
        else:
            C = C_raw[np.ix_(idx, idx)]
    else:
        # Propagate monopolar covariance through SSP + montage_matrix: C_out = M P C_in P^T M^T
        if montage_matrix is None:
            raise ValueError(
                "noise_cov does not contain all required channels and no montage_matrix is present."
            )
        missing = [c for c in picked_ch_names if c not in cov_names]
        if missing:
            raise ValueError(f"noise_cov is missing channels: {missing}")
        idx = [cov_names.index(c) for c in picked_ch_names]
        C_raw = np.asarray(noise_cov["data"], dtype=np.float64)
        if C_raw.ndim == 1:
            C_in = np.diag(C_raw[idx])
        else:
            C_in = C_raw[np.ix_(idx, idx)]
        if ssp_projector is not None:
            C_in = ssp_projector @ C_in @ ssp_projector.T
        C = montage_matrix @ C_in @ montage_matrix.T

    # Scale-free symmetric eigendecomposition whitener C^{+1/2}:
    # Pre-scale C_sym to unit diagonal so mixed MEG (~1e-26 T^2) + EEG (~1e-12 V^2)
    # channels are never zeroed by a single global eigenvalue threshold.
    C_sym = 0.5 * (C + C.T)
    s = np.sqrt(np.maximum(np.diag(C_sym), 0.0))
    d_inv = np.where(s > 0.0, 1.0 / s, 0.0)
    C_corr = (d_inv[:, None] * C_sym) * d_inv[None, :]
    C_corr = 0.5 * (C_corr + C_corr.T)
    eigvals, eigvecs = np.linalg.eigh(C_corr)
    tol = 1e-12
    inv_sqrt = np.where(eigvals > tol, 1.0 / np.sqrt(np.maximum(eigvals, tol)), 0.0)
    W_corr = (eigvecs * inv_sqrt) @ eigvecs.T
    return W_corr * d_inv[None, :]


def forward_operator_from_mne(
    fwd: Any,
    labels: Optional[Sequence[Any]] = None,
    info: Any = None,
    picks: Any = None,
    noise_cov: Any = None,
    reference: Optional[str] = None,
    bipolar_pairs: Optional[Sequence[Sequence[str]]] = None,
    auto_bipolar_seeg: bool = False,
    reduction: str = "area_weighted_normal",
    apply_ssp: bool = True,
    dipole_scale: float = 1.0,
    drop_medial_wall: bool = True,
) -> ForwardOperator:
    """Build a :class:`ForwardOperator` from an MNE :class:`mne.Forward`.

    Fuses bad-channel exclusion (from ``info['bads']``), cortical/volume parcel
    reduction, SSP projectors, EEG referencing (e.g. ``reference="average"``),
    sEEG bipolar differencing, and optional noise-covariance whitening into:

    .. math::

        G_{\\mathrm{eff}} = W_{\\mathrm{cov}} \\, M_{\\mathrm{montage}} \\,
        P_{\\mathrm{ssp}} \\, G_{\\mathrm{parcel}} \\cdot \\mathrm{dipole\\_scale}

    .. note::

        ``mne.make_forward_solution`` does not support pure ``seeg`` channels.
        For penetrating sEEG electrodes, use :func:`vep_inv_square_operator`
        for VEP envelope sensitivity modeling, or wrap a custom infinite-medium
        dipole, OpenMEEG, or FEM leadfield matrix directly in
        :class:`ForwardOperator`.
    """
    mne = _require_mne()
    from mne._fiff.pick import _picks_to_idx

    eff_info = info if info is not None else fwd["info"]
    fwd_ch_names = list(fwd["info"]["ch_names"])
    fwd_ch_set = set(fwd_ch_names)
    bads = set(eff_info.get("bads", ())) | set(fwd["info"].get("bads", ()))

    if picks is None:
        all_idx = _picks_to_idx(eff_info, "data", exclude=(), allow_empty=False)
        picked_ch_names = [
            eff_info["ch_names"][int(i)]
            for i in all_idx
            if eff_info["ch_names"][int(i)] in fwd_ch_set
            and eff_info["ch_names"][int(i)] not in bads
            and eff_info.get_channel_types(picks=[int(i)])[0]
            in (_EEG_TYPES | _MEG_TYPES | _SEEG_TYPES)
        ]
    else:
        raw_idx = _picks_to_idx(eff_info, picks, exclude="bads", allow_empty=False)
        picked_ch_names = [
            eff_info["ch_names"][int(i)]
            for i in raw_idx
            if eff_info["ch_names"][int(i)] in fwd_ch_set
            and eff_info["ch_names"][int(i)] not in bads
        ]

    if not picked_ch_names:
        raise ValueError("No valid good channels remain after picking and bad-channel exclusion.")

    fwd_picked = mne.pick_channels_forward(
        fwd, include=picked_ch_names, ordered=True, copy=True, verbose=False
    )
    info_indices = [eff_info["ch_names"].index(c) for c in picked_ch_names]
    picked_info = mne.pick_info(eff_info, info_indices, copy=True)
    ch_types = list(picked_info.get_channel_types())
    type_set = set(ch_types)

    if type_set.issubset(_EEG_TYPES):
        modality = "EEG"
    elif type_set.issubset(_MEG_TYPES):
        modality = "MEG"
    elif type_set.issubset(_SEEG_TYPES):
        modality = "SEEG"
    else:
        modality = "Projection"

    # Parcellation / orientation reduction -> G_parcel (n_picked, n_sources)
    G_parcel, source_names, source_weights = _collapse_free_source_space(
        fwd_picked,
        labels=labels,
        reduction=reduction,
        drop_medial_wall=drop_medial_wall,
    )

    # SSP projector P_ssp
    P_ssp: Optional[np.ndarray] = None
    if apply_ssp and picked_info.get("projs"):
        make_projector = _make_projector_fn()
        proj_mat, ncomp, _ = make_projector(
            picked_info["projs"], picked_ch_names, bads=[]
        )
        if int(ncomp) > 0:
            P_ssp = np.asarray(proj_mat, dtype=np.float64)

    # Montage / referencing M_montage
    M_montage: Optional[np.ndarray] = None
    out_ch_names = list(picked_ch_names)
    resolved_bipolar_pairs: Optional[List[Tuple[str, str, str]]] = None

    if bipolar_pairs is not None:
        resolved_bipolar_pairs, M_montage = _build_explicit_bipolar_montage(
            picked_ch_names, bipolar_pairs
        )
        if not resolved_bipolar_pairs:
            raise ValueError("None of the specified bipolar_pairs matched the picked good channels.")
        out_ch_names = [p[2] for p in resolved_bipolar_pairs]
    elif auto_bipolar_seeg and modality == "SEEG":
        resolved_bipolar_pairs, M_montage = group_seeg_bipolar_pairs(picked_ch_names)
        if resolved_bipolar_pairs:
            out_ch_names = [p[2] for p in resolved_bipolar_pairs]
        else:
            resolved_bipolar_pairs = None
            M_montage = None
    elif reference is not None:
        n_p = len(picked_ch_names)
        if str(reference).lower() == "average":
            eeg_idx = [i for i, t in enumerate(ch_types) if t in _EEG_TYPES]
            if not eeg_idx:
                eeg_idx = list(range(n_p))
            M_montage = np.eye(n_p, dtype=np.float64)
            n_e = len(eeg_idx)
            for i in eeg_idx:
                for j in eeg_idx:
                    M_montage[i, j] -= 1.0 / n_e
        else:
            ref_name = str(reference)
            if ref_name not in picked_ch_names:
                raise ValueError(
                    f"Reference channel {ref_name!r} not found among picked channels."
                )
            ref_i = picked_ch_names.index(ref_name)
            M_montage = np.eye(n_p, dtype=np.float64)
            M_montage[:, ref_i] -= 1.0

    # Covariance whitener W_cov
    W_cov: Optional[np.ndarray] = None
    if noise_cov is not None:
        W_cov = _compute_cov_whitener_matrix(
            noise_cov,
            picked_info,
            picked_ch_names,
            out_ch_names,
            M_montage,
            P_ssp,
            apply_ssp=apply_ssp,
        )

    # Compose G_eff = W_cov @ M_montage @ P_ssp @ G_parcel * dipole_scale
    G_eff = G_parcel.copy()
    if P_ssp is not None:
        G_eff = P_ssp @ G_eff
    if M_montage is not None:
        G_eff = M_montage @ G_eff
    if W_cov is not None:
        G_eff = W_cov @ G_eff
    G_eff = G_eff * float(dipole_scale)

    # Build TVB Sensors in FreeSurfer Surface RAS mm (transforming via mri_head_t if available)
    mri_head_t = fwd_picked.get("mri_head_t")
    mono_sensors = sensors_from_mne_info(
        picked_info,
        picks=np.arange(len(picked_ch_names), dtype=np.intp),
        modality=modality if modality != "Projection" else "MISC",
        trans=mri_head_t,
    )

    if resolved_bipolar_pairs is not None:
        name_to_idx = {c: i for i, c in enumerate(picked_ch_names)}
        bip_locs = np.zeros((len(resolved_bipolar_pairs), 3), dtype=np.float64)
        for row, (anode, cathode, _pname) in enumerate(resolved_bipolar_pairs):
            bip_locs[row] = 0.5 * (
                mono_sensors.locations[name_to_idx[anode]]
                + mono_sensors.locations[name_to_idx[cathode]]
            )
        bip_labels = np.asarray(out_ch_names, dtype="U128")
        bip_usable = np.ones(len(out_ch_names), dtype=bool)
        if modality == "EEG":
            out_sensors: Sensors = SensorsEEG(
                labels=bip_labels,
                locations=bip_locs,
                usable=bip_usable,
            )
        elif modality == "SEEG":
            out_sensors = SensorsInternal(
                labels=bip_labels,
                locations=bip_locs,
                usable=bip_usable,
            )
        else:
            out_sensors = Sensors(
                sensors_type=modality if modality != "Projection" else "MISC",
                labels=bip_labels,
                locations=bip_locs,
                usable=bip_usable,
            )
        out_sensors.configure()
    else:
        out_sensors = mono_sensors

    return ForwardOperator(
        gain=G_eff,
        raw_gain=G_parcel,
        ch_names=picked_ch_names,
        out_ch_names=out_ch_names,
        ch_types=ch_types,
        source_names=source_names,
        modality=modality,
        info=picked_info,
        sensors=out_sensors,
        montage_matrix=M_montage,
        whitener=W_cov,
        bipolar_pairs=resolved_bipolar_pairs,
        source_weights=source_weights,
        dipole_scale=float(dipole_scale),
        ssp_projector=P_ssp,
    )


def vep_inv_square_operator(
    source_positions_mm: np.ndarray,
    sensor_positions_mm: np.ndarray,
    sensor_names: Sequence[str],
    source_names: Sequence[str],
    source_weights: Optional[np.ndarray] = None,
    source_labels_per_point: Optional[Sequence[Union[int, str]]] = None,
    eps_mm: float = 2.0,
    bipolar_pairs: Optional[Sequence[Sequence[str]]] = None,
    auto_bipolar_seeg: bool = True,
) -> ForwardOperator:
    """Compute a VEP distance-attenuated inverse-square sEEG sensitivity operator.

    Pure-NumPy (does not require ``mne``). Computes:

    .. math::

        G_{ij} = \\sum_{v \\in R_j} \\frac{w_v}{(\\|r_i - r_v\\|_2 + \\varepsilon)^2}

    When bipolar pairs are active (via ``bipolar_pairs`` or ``auto_bipolar_seeg=True``),
    the effective bipolar gain ``gain`` is evaluated as the strictly positive
    inverse-square envelope sensitivity at the midpoint of each bipolar contact
    pair (for VEP log-power / seizure-envelope modeling, so ``gain`` is not
    ``montage_matrix @ raw_gain``), while ``montage_matrix`` holds the
    corresponding ``+1 / -1`` bipolar voltage-differencing matrix for
    transforming monopolar raw sEEG recordings before envelope extraction.

    .. note::

        Because ``mne.make_forward_solution`` does not support pure ``seeg``
        channels, this function is the recommended pure-NumPy sensitivity
        builder for sEEG envelope / VEP workflows. Users needing signed
        bipolar LFP waveforms can alternatively construct an analytical dipole,
        OpenMEEG, or FEM leadfield and wrap it in :class:`ForwardOperator`.
    """
    src_pos = np.asarray(source_positions_mm, dtype=np.float64)
    sen_pos = np.asarray(sensor_positions_mm, dtype=np.float64)
    if src_pos.ndim != 2 or src_pos.shape[1] != 3:
        raise ValueError(f"source_positions_mm must have shape (n_points, 3), got {src_pos.shape}.")
    if sen_pos.ndim != 2 or sen_pos.shape[1] != 3:
        raise ValueError(f"sensor_positions_mm must have shape (n_sensors, 3), got {sen_pos.shape}.")

    ch_names = [str(s) for s in sensor_names]
    src_names = [str(s) for s in source_names]
    n_points = src_pos.shape[0]
    n_sensors = sen_pos.shape[0]
    n_sources = len(src_names)

    if len(ch_names) != n_sensors:
        raise ValueError(
            f"len(sensor_names) ({len(ch_names)}) != sensor_positions_mm.shape[0] ({n_sensors})."
        )

    if source_weights is None:
        pt_weights = np.ones(n_points, dtype=np.float64)
    else:
        pt_weights = np.asarray(source_weights, dtype=np.float64).ravel()
        if pt_weights.size != n_points:
            raise ValueError(
                f"source_weights size ({pt_weights.size}) != n_points ({n_points})."
            )

    if source_labels_per_point is None:
        if n_points != n_sources:
            raise ValueError(
                f"Without source_labels_per_point, source_positions_mm rows ({n_points}) "
                f"must equal len(source_names) ({n_sources})."
            )
        pt_region_idx = np.arange(n_sources, dtype=np.intp)
    else:
        if len(source_labels_per_point) != n_points:
            raise ValueError(
                f"len(source_labels_per_point) ({len(source_labels_per_point)}) != n_points ({n_points})."
            )
        name_to_ridx = {name: i for i, name in enumerate(src_names)}
        pt_region_idx = np.empty(n_points, dtype=np.intp)
        for k, lbl in enumerate(source_labels_per_point):
            if isinstance(lbl, (int, np.integer)):
                pt_region_idx[k] = int(lbl)
            else:
                pt_region_idx[k] = name_to_ridx[str(lbl)]

    def _eval_inv_sq(eval_pos: np.ndarray) -> np.ndarray:
        # eval_pos: (M, 3), src_pos: (P, 3) -> (M, n_sources)
        diff = eval_pos[:, None, :] - src_pos[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        inv_sq = pt_weights[None, :] / np.square(dist + float(eps_mm))
        if source_labels_per_point is None:
            return inv_sq
        G = np.zeros((eval_pos.shape[0], n_sources), dtype=np.float64)
        for j in range(n_sources):
            mask = pt_region_idx == j
            if np.any(mask):
                G[:, j] = inv_sq[:, mask].sum(axis=1)
        return G

    raw_gain = _eval_inv_sq(sen_pos)

    resolved_pairs: Optional[List[Tuple[str, str, str]]] = None
    M_montage: Optional[np.ndarray] = None
    if bipolar_pairs is not None:
        resolved_pairs, M_montage = _build_explicit_bipolar_montage(ch_names, bipolar_pairs)
        if not resolved_pairs:
            raise ValueError("None of the specified bipolar_pairs matched sensor_names.")
    elif auto_bipolar_seeg:
        pairs, mat = group_seeg_bipolar_pairs(ch_names)
        if pairs:
            resolved_pairs, M_montage = pairs, mat

    if resolved_pairs is not None:
        name_to_idx = {c: i for i, c in enumerate(ch_names)}
        eval_pos = np.array(
            [
                0.5 * (sen_pos[name_to_idx[a]] + sen_pos[name_to_idx[c]])
                for a, c, _name in resolved_pairs
            ],
            dtype=np.float64,
        )
        out_ch_names = [name for _a, _c, name in resolved_pairs]
        gain = _eval_inv_sq(eval_pos)
    else:
        eval_pos = sen_pos
        out_ch_names = list(ch_names)
        gain = raw_gain.copy()

    sensors_obj = SensorsInternal(
        labels=np.asarray(out_ch_names, dtype="U128"),
        locations=eval_pos,
        usable=np.ones(len(out_ch_names), dtype=bool),
    )
    sensors_obj.configure()

    region_weights = np.zeros(n_sources, dtype=np.float64)
    np.add.at(region_weights, pt_region_idx, pt_weights)

    return ForwardOperator(
        gain=gain,
        raw_gain=raw_gain,
        ch_names=ch_names,
        out_ch_names=out_ch_names,
        ch_types=["seeg"] * len(ch_names),
        source_names=src_names,
        modality="SEEG",
        info=None,
        sensors=sensors_obj,
        montage_matrix=M_montage,
        whitener=None,
        bipolar_pairs=resolved_pairs,
        source_weights=region_weights,
        dipole_scale=1.0,
    )


def project_seeg_to_parcels(
    slp: np.ndarray,
    gain: Union[np.ndarray, ForwardOperator],
    *,
    early_fraction: float = 0.25,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Back-project sEEG log-power envelopes ``slp`` to parcels and compute VEP features.

    Normalizes columns of ``gain`` (shape ``(n_ch, n_parcels)``) so each parcel's
    sensor weights sum to 1, projects ``parcel_ts = gain_norm.T @ slp_ch_t``, and
    computes z-scored peak-to-peak (PTP) and early-window mean features matching
    the Virtual Epileptic Patient (VEP) epileptogenicity feature pipeline.

    Parameters
    ----------
    slp : np.ndarray
        sEEG log-power envelope of shape ``(n_t, n_ch)`` or ``(n_ch, n_t)``.
    gain : np.ndarray or ForwardOperator
        Sensitivity matrix of shape ``(n_ch, n_parcels)``.
    early_fraction : float
        Fraction of the recording used for the ``early_mean`` window (default ``0.25``).
    eps : float
        Numerical floor for normalization and z-scoring.

    Returns
    -------
    dict of str -> np.ndarray
        Dictionary with keys ``"parcel_ts"`` ``(n_parcels, n_t)``, ``"ptp"``,
        ``"ptp_z"``, ``"early_mean"``, ``"early_mean_z"``, and ``"gain_norm"``.
    """
    G = np.asarray(gain.gain if isinstance(gain, ForwardOperator) else gain, dtype=np.float64)
    if G.ndim != 2:
        raise ValueError(f"gain must be 2D (n_ch, n_parcels), got shape {G.shape}.")
    n_ch, n_parcels = G.shape
    if n_ch == 0 or n_parcels == 0:
        raise ValueError(f"gain must be non-empty, got shape {G.shape}.")
    if not (0.0 < float(early_fraction) <= 1.0):
        raise ValueError(f"early_fraction must be in (0, 1], got {early_fraction}.")

    slp_arr = np.asarray(slp, dtype=np.float64)
    if slp_arr.ndim != 2:
        raise ValueError(f"slp must be 2D, got shape {slp_arr.shape}.")
    if slp_arr.shape[1] == n_ch:
        slp_ch_t = slp_arr.T
    elif slp_arr.shape[0] == n_ch:
        slp_ch_t = slp_arr
    else:
        raise ValueError(
            f"slp shape {slp_arr.shape} is incompatible with gain channel count {n_ch}."
        )
    if slp_ch_t.shape[1] == 0:
        raise ValueError("slp must contain at least one time sample.")

    col_norm = np.maximum(np.abs(G).sum(axis=0, keepdims=True), float(eps))
    gain_norm = G / col_norm
    parcel_ts = gain_norm.T @ slp_ch_t  # (n_parcels, n_t)

    ptp = np.ptp(parcel_ts, axis=1)
    n_t = parcel_ts.shape[1]
    n_early = min(n_t, max(1, int(round(float(early_fraction) * n_t))))
    early_mean = parcel_ts[:, :n_early].mean(axis=1)

    def _zscore(v: np.ndarray) -> np.ndarray:
        std = float(np.std(v))
        if std <= eps:
            return np.zeros_like(v)
        return (v - float(np.mean(v))) / std

    return {
        "parcel_ts": parcel_ts,
        "ptp": ptp,
        "ptp_z": _zscore(ptp),
        "early_mean": early_mean,
        "early_mean_z": _zscore(early_mean),
        "gain_norm": gain_norm,
    }
