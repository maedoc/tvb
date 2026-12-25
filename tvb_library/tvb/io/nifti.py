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

"""Lightweight zero-extra-dependency local NIfTI-1 reader (stdlib + NumPy).

Users who need full NIfTI-2, CIFTI, GIfTI, or resampling/reorientation support
can install ``nibabel``.
"""

from __future__ import annotations

import gzip
import math
import pathlib
import struct
from typing import Dict, Tuple, Union

import numpy as np

_NIFTI_DTYPES: Dict[int, str] = {
    2: "u1",     # uint8
    4: "i2",     # int16
    8: "i4",     # int32
    16: "f4",    # float32
    64: "f8",    # float64
    256: "i1",   # int8
    512: "u2",   # uint16
    768: "u4",   # uint32
    1024: "i8",  # int64
    1280: "u8",  # uint64
}

_NIFTI_SPACE_UNITS: Dict[int, str] = {
    0: "unknown",
    1: "m",
    2: "mm",
    3: "um",
}

_NIFTI_TIME_UNITS: Dict[int, str] = {
    0: "unknown",
    8: "s",
    16: "ms",
    24: "us",
    32: "hz",
    40: "ppm",
    48: "rads",
}


def _detect_endian(raw: bytes) -> str:
    if len(raw) < 352:
        raise ValueError(f"NIfTI-1 payload too short ({len(raw)} bytes; expected >= 352)")
    le_sz = struct.unpack_from("<i", raw, 0)[0]
    if le_sz == 348:
        return "<"
    be_sz = struct.unpack_from(">i", raw, 0)[0]
    if be_sz == 348:
        return ">"
    raise ValueError(
        f"Invalid NIfTI-1 header size (LE={le_sz}, BE={be_sz}; expected 348)"
    )


def _qform_to_affine(raw: bytes, endian: str, pixdim: Tuple[float, ...]) -> np.ndarray:
    qb, qc, qd, qx, qy, qz = struct.unpack_from(f"{endian}6f", raw, 256)
    qa = float(np.sqrt(max(0.0, 1.0 - (qb * qb + qc * qc + qd * qd))))
    qfac = -1.0 if pixdim[0] < 0.0 else 1.0
    rot = np.array(
        [
            [qa * qa + qb * qb - qc * qc - qd * qd, 2.0 * (qb * qc - qa * qd), 2.0 * (qb * qd + qa * qc)],
            [2.0 * (qb * qc + qa * qd), qa * qa + qc * qc - qb * qb - qd * qd, 2.0 * (qc * qd - qa * qb)],
            [2.0 * (qb * qd - qa * qc), 2.0 * (qc * qd + qa * qb), qa * qa + qd * qd - qb * qb - qc * qc],
        ],
        dtype=np.float64,
    )
    scales = np.array([abs(pixdim[1]), abs(pixdim[2]), abs(pixdim[3]) * qfac], dtype=np.float64)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = rot * scales[np.newaxis, :]
    affine[:3, 3] = (qx, qy, qz)
    return affine


def _extract_affine(
    raw: bytes,
    endian: str,
    sform_code: int,
    qform_code: int,
    pixdim: Tuple[float, ...],
) -> np.ndarray:
    if sform_code > 0:
        sx = struct.unpack_from(f"{endian}4f", raw, 280)
        sy = struct.unpack_from(f"{endian}4f", raw, 296)
        sz = struct.unpack_from(f"{endian}4f", raw, 312)
        return np.array([sx, sy, sz, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
    if qform_code > 0:
        return _qform_to_affine(raw, endian, pixdim)
    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = pixdim[1] if pixdim[1] != 0.0 else 1.0
    affine[1, 1] = pixdim[2] if pixdim[2] != 0.0 else 1.0
    affine[2, 2] = pixdim[3] if pixdim[3] != 0.0 else 1.0
    return affine


def _read_nifti1_header(raw: bytes) -> Dict[str, object]:
    endian = _detect_endian(raw)
    dims = struct.unpack_from(f"{endian}8h", raw, 40)
    datatype = int(struct.unpack_from(f"{endian}h", raw, 70)[0])
    pixdim = tuple(float(p) for p in struct.unpack_from(f"{endian}8f", raw, 76))
    vox_offset_f = float(struct.unpack_from(f"{endian}f", raw, 108)[0])
    if not math.isfinite(vox_offset_f) or vox_offset_f < 0.0:
        raise ValueError(f"Invalid NIfTI-1 vox_offset: {vox_offset_f!r}")
    vox_offset = int(vox_offset_f)
    scl_slope, scl_inter = struct.unpack_from(f"{endian}ff", raw, 112)
    xyzt_units = int(raw[123])
    qform_code, sform_code = struct.unpack_from(f"{endian}hh", raw, 252)
    return {
        "endian": endian,
        "dims": dims,
        "datatype": datatype,
        "pixdim": pixdim,
        "vox_offset": vox_offset,
        "scl_slope": float(scl_slope),
        "scl_inter": float(scl_inter),
        "xyzt_units": xyzt_units,
        "space_unit": _NIFTI_SPACE_UNITS.get(xyzt_units & 0x07, "unknown"),
        "time_unit": _NIFTI_TIME_UNITS.get(xyzt_units & 0x38, "unknown"),
        "qform_code": int(qform_code),
        "sform_code": int(sform_code),
    }


def _decode_nifti1_bytes(
    raw: bytes,
    *,
    apply_scaling: bool = True,
    squeeze: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Decode uncompressed or gzipped NIfTI-1 bytes into ``(data, affine, header)``."""
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    hdr = _read_nifti1_header(raw)
    endian = str(hdr["endian"])
    dims: Tuple[int, ...] = hdr["dims"]  # type: ignore[assignment]
    datatype = int(hdr["datatype"])
    if datatype not in _NIFTI_DTYPES:
        raise ValueError(f"Unsupported NIfTI-1 datatype code: {datatype}")
    np_dtype = np.dtype(f"{endian}{_NIFTI_DTYPES[datatype]}")
    ndim = int(dims[0])
    if ndim < 1 or ndim > 7:
        raise ValueError(f"Invalid NIfTI-1 header dim[0]={ndim}; expected 1..7")
    shape = tuple(int(dims[i]) for i in range(1, 1 + ndim))
    if any(d <= 0 for d in shape):
        raise ValueError(f"Invalid NIfTI-1 header dimensions {shape}; all must be > 0")
    vox_offset = max(352, int(hdr["vox_offset"]))
    n_vox = int(np.prod(shape, dtype=np.int64))
    arr = np.frombuffer(raw, dtype=np_dtype, count=n_vox, offset=vox_offset)
    data = np.reshape(arr, shape, order="F")
    scl_slope = float(hdr["scl_slope"])
    scl_inter = float(hdr["scl_inter"])
    is_identity_scale = (
        scl_slope == 0.0
        or not np.isfinite(scl_slope)
        or (scl_slope == 1.0 and scl_inter == 0.0)
    )
    if apply_scaling and not is_identity_scale:
        data = data.astype(np.float64) * scl_slope + scl_inter
    else:
        data = data.copy()
    if squeeze:
        while data.ndim > 3 and data.shape[-1] == 1:
            data = data[..., 0]
    affine = _extract_affine(
        raw,
        endian,
        int(hdr["sform_code"]),
        int(hdr["qform_code"]),
        hdr["pixdim"],  # type: ignore[arg-type]
    )
    return data, affine, hdr


def read_nifti1(
    path: Union[str, pathlib.Path],
    *,
    apply_scaling: bool = True,
    squeeze: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Read an uncompressed or gzipped NIfTI-1 file in canonical ``(x, y, z[, t])`` order.

    Returns ``(data, affine_4x4, header_dict)`` using Fortran voxel ordering per
    the NIfTI-1 specification. Applies ``scl_slope`` / ``scl_inter`` when
    ``apply_scaling=True``, ``scl_slope != 0`` and finite, and scaling is not the
    identity ``(slope=1, inter=0)``; uses ``sform`` with ``qform`` fallback.
    Trailing singleton dimensions beyond 3D are preserved unless ``squeeze=True``.
    """
    raw = pathlib.Path(path).read_bytes()
    return _decode_nifti1_bytes(raw, apply_scaling=apply_scaling, squeeze=squeeze)


__all__ = ["read_nifti1", "_decode_nifti1_bytes"]
