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

"""Lightweight canonical atlas label tables and parcel-alignment helpers.

Contains string-only label orderings (no binary meshes or atlas volumes) to
prevent silent hemisphere swaps (left-first FreeSurfer vs. right-first TVB) and
parcel-order mismatches across matrices.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_APARC_34: Tuple[str, ...] = (
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal",
    "fusiform", "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital",
    "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal",
    "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine",
    "postcentral", "posteriorcingulate", "precentral", "precuneus", "rostralanteriorcingulate",
    "rostralmiddlefrontal", "superiorfrontal", "superiorparietal", "superiortemporal", "supramarginal",
    "frontalpole", "temporalpole", "transversetemporal", "insula",
)

# Left-hemisphere first (0..33 lh_*, 34..67 rh_*), alphabetical aparc order.
FREESURFER_DK68_LABELS: Tuple[str, ...] = tuple(
    [f"lh_{r}" for r in _APARC_34] + [f"rh_{r}" for r in _APARC_34]
)

# Right-hemisphere first (0..33 r_*, 34..67 l_*), exact TVB connectivity_68.zip order.
TVB_DK68_LABELS: Tuple[str, ...] = (
    "r_lateralorbitofrontal", "r_parsorbitalis", "r_frontalpole", "r_medialorbitofrontal",
    "r_parstriangularis", "r_parsopercularis", "r_rostralmiddlefrontal", "r_superiorfrontal",
    "r_caudalmiddlefrontal", "r_precentral", "r_paracentral", "r_rostralanteriorcingulate",
    "r_caudalanteriorcingulate", "r_posteriorcingulate", "r_isthmuscingulate", "r_postcentral",
    "r_supramarginal", "r_superiorparietal", "r_inferiorparietal", "r_precuneus",
    "r_cuneus", "r_pericalcarine", "r_lateraloccipital", "r_lingual",
    "r_fusiform", "r_parahippocampal", "r_entorhinal", "r_temporalpole",
    "r_inferiortemporal", "r_middletemporal", "r_bankssts", "r_superiortemporal",
    "r_transversetemporal", "r_insula",
    "l_lateralorbitofrontal", "l_parsorbitalis", "l_frontalpole", "l_medialorbitofrontal",
    "l_parstriangularis", "l_parsopercularis", "l_rostralmiddlefrontal", "l_superiorfrontal",
    "l_caudalmiddlefrontal", "l_precentral", "l_paracentral", "l_rostralanteriorcingulate",
    "l_caudalanteriorcingulate", "l_posteriorcingulate", "l_isthmuscingulate", "l_postcentral",
    "l_supramarginal", "l_superiorparietal", "l_inferiorparietal", "l_precuneus",
    "l_cuneus", "l_pericalcarine", "l_lateraloccipital", "l_lingual",
    "l_fusiform", "l_parahippocampal", "l_entorhinal", "l_temporalpole",
    "l_inferiortemporal", "l_middletemporal", "l_bankssts", "l_superiortemporal",
    "l_transversetemporal", "l_insula",
)

# Partial Destrieux -> DK68 parcel mapping (17 parcels per hemisphere; not all
# 74 FreeSurfer Destrieux labels are represented here). See BUG-V3-17.
_DESTRIEUX_TO_DK68_LH: Dict[str, str] = {
    "lh_g_temporal_inf": "l_inferiortemporal",
    "lh_s_temporal_inf": "l_inferiortemporal",
    "lh_g_temporal_middle": "l_middletemporal",
    "lh_g_temp_sup-lateral": "l_superiortemporal",
    "lh_s_temporal_sup": "l_bankssts",
    "lh_pole_temporal": "l_temporalpole",
    "lh_g_oc-temp_lat-fusifor": "l_fusiform",
    "lh_s_oc-temp_lat": "l_fusiform",
    "lh_g_oc-temp_med-parahip": "l_parahippocampal",
    "lh_g_oc-temp_med-lingual": "l_lingual",
    "lh_s_oc-temp_med&lingual": "l_lingual",
    "lh_g_occipital_middle": "l_lateraloccipital",
    "lh_g&s_occipital_inf": "l_lateraloccipital",
    "lh_g_pariet_inf-supramar": "l_supramarginal",
    "lh_g_pariet_inf-angular": "l_inferiorparietal",
    "lh_g_postcentral": "l_postcentral",
    "lh_g&s_subcentral": "l_postcentral",
}
DESTRIEUX_TO_DK68: Dict[str, str] = {
    **_DESTRIEUX_TO_DK68_LH,
    **{k.replace("lh_", "rh_", 1): v.replace("l_", "r_", 1) for k, v in _DESTRIEUX_TO_DK68_LH.items()},
}


_HEMI_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("ctx-lh-", "l"),
    ("ctx-rh-", "r"),
    ("left_", "l"),
    ("right_", "r"),
    ("left-", "l"),
    ("right-", "r"),
    ("lh_", "l"),
    ("rh_", "r"),
    ("lh-", "l"),
    ("rh-", "r"),
    ("l_", "l"),
    ("r_", "r"),
    ("l-", "l"),
    ("r-", "r"),
)

_HEMI_SUFFIXES: Tuple[Tuple[str, str], ...] = (
    ("_lh", "l"),
    ("_rh", "r"),
    ("-lh", "l"),
    ("-rh", "r"),
)


def canon_parcel_label(label: str) -> str:
    """Normalize hemisphere prefixes/suffixes and separators for parcel matching."""
    s = str(label).strip().lower()
    hemi = ""
    for prefix, repl in _HEMI_PREFIXES:
        if s.startswith(prefix):
            hemi, s = repl, s[len(prefix):]
            break
    if not hemi:
        for suffix, repl in _HEMI_SUFFIXES:
            if s.endswith(suffix):
                hemi, s = repl, s[: -len(suffix)]
                break
    core = s.replace("-", "").replace("_", "").replace(" ", "")
    return f"{hemi}:{core}" if hemi else core


def _build_canon_index(labels: Sequence[str], role: str) -> Dict[str, int]:
    index: Dict[str, int] = {}
    for i, lbl in enumerate(labels):
        c_lbl = canon_parcel_label(lbl)
        if c_lbl in index:
            prev_i = index[c_lbl]
            raise ValueError(
                f"Duplicate canonical {role} label {c_lbl!r}: "
                f"{labels[prev_i]!r} (index {prev_i}) and {lbl!r} (index {i}) collide."
            )
        index[c_lbl] = i
    return index


def align_matrix_by_labels(
    source_labels: Sequence[str],
    matrix: np.ndarray,
    target_labels: Sequence[str],
    *,
    fill: float = np.nan,
    warn_unmatched: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Reindex a square matrix from *source_labels* ordering into *target_labels* ordering.

    Returns ``(aligned_matrix, info_dict)`` where ``info_dict`` reports matched
    count and unmatched source/target labels.
    """
    src = np.asarray(matrix, dtype=np.float64)
    if src.ndim != 2 or src.shape[0] != src.shape[1] or src.shape[0] != len(source_labels):
        raise ValueError(
            f"Expected square matrix matching len(source_labels)={len(source_labels)}, got shape {src.shape}"
        )
    src_map = _build_canon_index(source_labels, "source")
    tgt_map = _build_canon_index(target_labels, "target")
    tgt_canon = list(tgt_map.keys())
    tgt_set = set(tgt_map)

    n_tgt = len(target_labels)
    out = np.full((n_tgt, n_tgt), fill, dtype=np.float64)
    src_idx: List[int] = []
    tgt_idx: List[int] = []
    unmatched_target: List[str] = []
    for j, (raw_lbl, c_lbl) in enumerate(zip(target_labels, tgt_canon)):
        si = src_map.get(c_lbl)
        if si is None:
            unmatched_target.append(str(raw_lbl))
        else:
            src_idx.append(si)
            tgt_idx.append(j)
    if tgt_idx:
        out[np.ix_(tgt_idx, tgt_idx)] = src[np.ix_(src_idx, src_idx)]
    unmatched_source = [str(lbl) for lbl in source_labels if canon_parcel_label(lbl) not in tgt_set]

    if warn_unmatched and (unmatched_target or unmatched_source):
        warnings.warn(
            f"align_matrix_by_labels matched {len(tgt_idx)}/{n_tgt} target parcels "
            f"({len(unmatched_target)} unmatched target, {len(unmatched_source)} unmatched source).",
            UserWarning,
            stacklevel=2,
        )
    info: Dict[str, object] = {
        "matched": len(tgt_idx),
        "unmatched_source": unmatched_source,
        "unmatched_target": unmatched_target,
    }
    return out, info


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if int(np.count_nonzero(mask)) < 3:
        return float("nan")
    xa, xb = a[mask], b[mask]
    sa, sb = float(np.std(xa)), float(np.std(xb))
    if sa == 0.0 or sb == 0.0:
        return float("nan")
    return float(np.corrcoef(xa, xb)[0, 1])


def _nanmean_finite(vals: np.ndarray) -> float:
    return float(np.nanmean(vals)) if vals.size and np.any(np.isfinite(vals)) else float("nan")


def _default_homotopic_pairs(
    n: int,
    homotopic_pairs: Optional[Sequence[Tuple[int, int]]],
) -> List[Tuple[int, int]]:
    if homotopic_pairs is not None:
        return list(homotopic_pairs)
    if n % 2 == 0 and n >= 4:
        return [(i, i + n // 2) for i in range(n // 2)]
    return []


def check_parcel_alignment(
    mat: np.ndarray,
    *,
    homotopic_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    expected_sc: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Check a parcel matrix for signs of label scrambling or hemisphere swap.

    If *homotopic_pairs* is omitted and ``N`` is even, defaults to ``(i, i + N // 2)``.
    Emits a ``UserWarning`` when homotopic coupling does not exceed the off-diagonal
    global mean or when correlation with *expected_sc* is non-positive.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square 2D matrix, got shape {arr.shape}")
    n = arr.shape[0]
    pairs = _default_homotopic_pairs(n, homotopic_pairs)
    off = ~np.eye(n, dtype=bool)
    global_mean = _nanmean_finite(arr[off])
    homo_vals = np.array([arr[i, j] for i, j in pairs], dtype=np.float64) if pairs else np.empty(0)
    homo_mean = _nanmean_finite(homo_vals)

    report: Dict[str, float] = {
        "global_mean": global_mean,
        "homotopic_mean": homo_mean,
    }
    if np.isfinite(homo_mean) and np.isfinite(global_mean) and homo_mean <= global_mean:
        warnings.warn(
            f"Possible parcel-order mismatch: homotopic mean ({homo_mean:.4f}) <= "
            f"global off-diagonal mean ({global_mean:.4f}).",
            UserWarning,
            stacklevel=2,
        )
    if expected_sc is not None:
        exp = np.asarray(expected_sc, dtype=np.float64)
        if exp.shape != arr.shape:
            raise ValueError(
                f"expected_sc shape {exp.shape} does not match matrix shape {arr.shape}"
            )
        sc_r = _safe_pearson(arr[off], exp[off])
        report["expected_sc_corr"] = sc_r
        if np.isfinite(sc_r) and sc_r <= 0.0:
            warnings.warn(
                f"Possible parcel-order mismatch: correlation with expected_sc is {sc_r:.4f} (<= 0).",
                UserWarning,
                stacklevel=2,
            )
    return report


__all__ = [
    "FREESURFER_DK68_LABELS",
    "TVB_DK68_LABELS",
    "DESTRIEUX_TO_DK68",
    "canon_parcel_label",
    "align_matrix_by_labels",
    "check_parcel_alignment",
]
