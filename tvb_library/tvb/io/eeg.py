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

"""Lightweight zero-extra-dependency local EEG/MEG file readers.

Supports EDF/BDF, BrainVision (``.vhdr``/``.vmrk``/``.eeg``), and EEGLAB
``.set`` (embedded or companion ``.fdt``). MATLAB v7.3 ``.set`` files use an
optional lazy ``h5py`` import.

Users needing full electrophysiology workflows (filters, ICA, epochs, montage
fitting, or additional vendor formats) can install ``mne``.
"""

from __future__ import annotations

import pathlib
import re
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.io import loadmat


def _parse_edf_bdf_header(fh) -> Dict[str, object]:
    fixed = fh.read(256)
    is_bdf = fixed[0:1] == b"\xff" or fixed[1:4] == b"BIO"
    n_rec = int(fixed[236:244].decode("ascii").strip() or "-1")
    rec_dur = float(fixed[244:252].decode("ascii").strip() or "1")
    n_sig = int(fixed[252:256].decode("ascii").strip())

    def _fields(width: int) -> List[str]:
        return [fh.read(width).decode("latin1").strip() for _ in range(n_sig)]

    labels = _fields(16)
    _fields(80)  # transducer
    _fields(8)   # physical dimension
    phys_min = np.array([float(x or 0.0) for x in _fields(8)], dtype=np.float64)
    phys_max = np.array([float(x or 1.0) for x in _fields(8)], dtype=np.float64)
    dig_min = np.array([float(x or -32768.0) for x in _fields(8)], dtype=np.float64)
    dig_max = np.array([float(x or 32767.0) for x in _fields(8)], dtype=np.float64)
    _fields(80)  # prefiltering
    n_samp = np.array([int(x or 0) for x in _fields(8)], dtype=np.int64)
    if np.any(n_samp <= 0):
        bad = [(labels[i], int(n_samp[i])) for i in range(len(n_samp)) if n_samp[i] <= 0]
        raise ValueError(
            f"EDF/BDF header has non-positive samples-per-record for channel(s): {bad}"
        )
    _fields(32)  # reserved
    reserved = fixed[192:236].decode("latin1").strip()
    scale = (phys_max - phys_min) / np.where(dig_max == dig_min, 1.0, dig_max - dig_min)
    offset = phys_min - dig_min * scale
    return {
        "is_bdf": is_bdf,
        "reserved": reserved,
        "n_rec": n_rec,
        "rec_dur": rec_dur,
        "n_sig": n_sig,
        "labels": labels,
        "n_samp": n_samp,
        "scale": scale,
        "offset": offset,
    }


def _decode_int24_le(raw: bytes) -> np.ndarray:
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    vals = (
        buf[:, 0].astype(np.int32)
        | (buf[:, 1].astype(np.int32) << 8)
        | (buf[:, 2].astype(np.int32) << 16)
    )
    vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
    return vals.astype(np.float64)


def _choose_canonical_nsamp(
    labels: List[str],
    n_samp: np.ndarray,
    cand: List[int],
) -> int:
    """Choose the modal sample count among candidates (tie-break: EEG-like labels, highest rate)."""
    eeg_prefixes = ("EEG", "FP", "AF", "F", "C", "T", "P", "O", "A", "M", "E")
    groups: Dict[int, List[str]] = {}
    for ci in cand:
        rate = int(n_samp[ci])
        groups.setdefault(rate, []).append(labels[ci])

    def _score(item: Tuple[int, List[str]]) -> Tuple[int, int, int]:
        rate, grp_labels = item
        eeg_hits = sum(1 for lab in grp_labels if lab.strip().upper().startswith(eeg_prefixes))
        return (len(grp_labels), eeg_hits, rate)

    return max(groups.items(), key=_score)[0]


def _select_edf_channels(
    labels: List[str],
    n_samp: np.ndarray,
    channels: Optional[Sequence[str]],
) -> Tuple[List[int], int]:
    is_non_data = ("EDF ANN", "BDF ANN", "STATUS")
    if channels is not None:
        label_map: Dict[str, int] = {}
        for i, lab in enumerate(labels):
            label_map.setdefault(lab.strip().upper(), i)
        cand: List[int] = []
        seen: set[int] = set()
        for req in channels:
            idx = label_map.get(str(req).strip().upper())
            if idx is None or idx in seen:
                continue
            if labels[idx].upper().startswith(is_non_data):
                raise ValueError(
                    f"Cannot read non-data/annotation EDF/BDF channel {labels[idx]!r} as signal data"
                )
            seen.add(idx)
            cand.append(idx)
    else:
        cand = [i for i, lab in enumerate(labels) if not lab.upper().startswith(is_non_data)]
    if not cand:
        raise ValueError("No matching data channels found in EDF/BDF header")
    n_ch0 = _choose_canonical_nsamp(labels, n_samp, cand)
    keep_idx: List[int] = []
    skipped: List[str] = []
    for ci in cand:
        if int(n_samp[ci]) == n_ch0:
            keep_idx.append(ci)
        else:
            skipped.append(labels[ci])
    if skipped:
        warnings.warn(
            f"Skipping {len(skipped)} multi-rate EDF/BDF channel(s) with sample count != {n_ch0}: {skipped}",
            UserWarning,
            stacklevel=3,
        )
    return keep_idx, n_ch0


def read_edf_bdf(
    path: Union[str, pathlib.Path],
    max_seconds: Optional[float] = None,
    channels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Read a BioSemi 24-bit ``.bdf`` or standard 16-bit ``.edf`` file into physical units."""
    with open(path, "rb") as fh:
        hdr = _parse_edf_bdf_header(fh)
        is_bdf = bool(hdr["is_bdf"])
        bps = 3 if is_bdf else 2
        n_samp: np.ndarray = hdr["n_samp"]  # type: ignore[assignment]
        labels: List[str] = hdr["labels"]  # type: ignore[assignment]
        if np.any(n_samp <= 0):
            bad = [(labels[i], int(n_samp[i])) for i in range(len(n_samp)) if n_samp[i] <= 0]
            raise ValueError(
                f"EDF/BDF header has non-positive samples-per-record for channel(s): {bad}"
            )
        keep_idx, n_ch0 = _select_edf_channels(labels, n_samp, channels)
        reserved = str(hdr.get("reserved", "")).upper()
        if reserved.startswith(("EDF+D", "BDF+D")):
            warnings.warn(
                f"EDF+/BDF+ file {path} is discontinuous ({hdr['reserved']!r}); "
                "reading data records contiguously without TAL timestamp alignment.",
                UserWarning,
                stacklevel=2,
            )
        rec_bytes = int(np.sum(n_samp)) * bps
        if rec_bytes <= 0:
            raise ValueError(
                f"EDF/BDF data record byte size must be strictly positive, got {rec_bytes}"
            )
        rec_dur = float(hdr["rec_dur"])
        if not np.isfinite(rec_dur) or rec_dur <= 0.0:
            raise ValueError(f"EDF/BDF data record duration must be positive and finite, got {rec_dur}")
        n_rec = int(hdr["n_rec"])
        if max_seconds is not None:
            if max_seconds < 0.0:
                raise ValueError(f"max_seconds must be non-negative, got {max_seconds}")
            if max_seconds == 0.0:
                raw_all = b""
            else:
                n_rec = min(n_rec if n_rec > 0 else 10**9, max(1, int(np.ceil(max_seconds / rec_dur))))
                raw_all = fh.read(rec_bytes * n_rec)
        else:
            raw_all = fh.read(rec_bytes * n_rec) if n_rec > 0 else fh.read()

    actual_rec = len(raw_all) // rec_bytes
    out = np.zeros((len(keep_idx), actual_rec * n_ch0), dtype=np.float64)
    scale: np.ndarray = hdr["scale"]  # type: ignore[assignment]
    offset: np.ndarray = hdr["offset"]  # type: ignore[assignment]
    offsets_s = np.concatenate([[0], np.cumsum(n_samp)])
    for r in range(actual_rec):
        rb = raw_all[r * rec_bytes : (r + 1) * rec_bytes]
        dst0, dst1 = r * n_ch0, (r + 1) * n_ch0
        for out_i, ch_i in enumerate(keep_idx):
            s0, s1 = int(offsets_s[ch_i]) * bps, int(offsets_s[ch_i + 1]) * bps
            raw_ch = rb[s0:s1]
            seg = _decode_int24_le(raw_ch) if is_bdf else np.frombuffer(raw_ch, dtype="<i2").astype(np.float64)
            out[out_i, dst0:dst1] = seg * scale[ch_i] + offset[ch_i]
    sfreq = n_ch0 / rec_dur
    if max_seconds is not None:
        max_samples = 0 if max_seconds == 0.0 else min(out.shape[1], int(round(max_seconds * sfreq)))
        out = out[:, :max_samples]
    return {"data": out, "sfreq": float(sfreq), "ch_names": [labels[i] for i in keep_idx]}


def _parse_vhdr(text: str) -> Dict[str, object]:
    """Parse key metadata fields from a BrainVision ``.vhdr`` header string."""
    n_chan = 0
    samp_us = 1000.0
    bin_fmt = "INT_16"
    data_format = "BINARY"
    data_orientation = "MULTIPLEXED"
    data_file = ""
    marker_file = ""
    ch_names: List[str] = []
    resolutions: List[float] = []
    section: Optional[str] = None
    for line in text.lstrip("\ufeff").splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1].strip().lower()
            continue
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        val = val.strip()
        key_l = key.lower()
        if section in (None, "common infos"):
            if key_l == "numberofchannels":
                n_chan = int(val)
            elif key_l == "samplinginterval":
                samp_us = float(val)
            elif key_l == "binaryformat":
                bin_fmt = val.upper()
            elif key_l == "dataformat":
                data_format = val.upper()
            elif key_l == "dataorientation":
                data_orientation = val.upper()
            elif key_l == "datafile":
                data_file = val
            elif key_l == "markerfile":
                marker_file = val
        elif section == "binary infos":
            if key_l == "binaryformat":
                bin_fmt = val.upper()
        elif section == "channel infos":
            if re.match(r"^Ch\d+$", key, re.IGNORECASE):
                parts = val.split(",")
                ch_names.append(parts[0].strip())
                res = float(parts[2].strip()) if len(parts) > 2 and parts[2].strip() else 1.0
                resolutions.append(res)
    if not np.isfinite(samp_us) or samp_us <= 0.0:
        raise ValueError(f"BrainVision SamplingInterval must be positive, got {samp_us}")
    return {
        "n_chan": n_chan,
        "sfreq": 1e6 / samp_us,
        "bin_fmt": bin_fmt,
        "data_format": data_format,
        "data_orientation": data_orientation,
        "data_file": data_file,
        "marker_file": marker_file,
        "ch_names": ch_names,
        "res": np.array(resolutions, dtype=np.float64),
    }


def _parse_vmrk(text: str) -> List[Dict[str, object]]:
    """Parse marker entries from a BrainVision ``.vmrk`` file string."""
    markers: List[Dict[str, object]] = []
    for line in text.splitlines():
        m = re.match(r"^Mk\d+=([^,]*),([^,]*),(\d+),(\d+)", line.strip())
        if m:
            markers.append(
                {
                    "type": m.group(1),
                    "desc": m.group(2),
                    "sample": int(m.group(3)) - 1,
                    "duration": int(m.group(4)),
                }
            )
    return markers


def _resolve_companion(
    base_path: pathlib.Path,
    name: str,
    suffix: str,
    *,
    required: bool = True,
) -> pathlib.Path:
    if name:
        base_dir = base_path.parent.resolve()
        cand = (base_dir / name).resolve()
        if not cand.is_relative_to(base_dir):
            raise ValueError(f"Companion path {name!r} escapes directory {base_dir}")
        if not cand.exists():
            if required:
                raise FileNotFoundError(cand)
            warnings.warn(
                f"Optional companion file {cand} not found; continuing without it.",
                UserWarning,
                stacklevel=2,
            )
        return cand
    return base_path.with_suffix(suffix)


def _read_bv_slice(
    mm: np.memmap,
    n_chan: int,
    n_total: int,
    s0: int,
    s1: int,
    orientation: str,
) -> np.ndarray:
    """Slice ``(n_chan, s1 - s0)`` from a BrainVision memmap by orientation."""
    n_keep = max(0, s1 - s0)
    if orientation == "MULTIPLEXED":
        seg = np.asarray(mm[s0 * n_chan : s1 * n_chan], dtype=np.float64)
        return seg.reshape((n_keep, n_chan)).T.copy()
    if orientation == "VECTORIZED":
        arr = np.empty((n_chan, n_keep), dtype=np.float64)
        for ch in range(n_chan):
            base = ch * n_total
            arr[ch] = mm[base + s0 : base + s1]
        return arr
    raise ValueError(f"Unsupported BrainVision DataOrientation: {orientation!r}")


def read_brainvision(
    vhdr_path: Union[str, pathlib.Path],
    start_s: float = 0.0,
    duration_s: Optional[float] = None,
) -> Dict[str, object]:
    """Read a local BrainVision ``.vhdr/.vmrk/.eeg`` recording (memmap-backed windowing)."""
    if duration_s is not None and duration_s < 0.0:
        raise ValueError(f"duration_s must be non-negative, got {duration_s}")
    vp = pathlib.Path(vhdr_path)
    meta = _parse_vhdr(vp.read_text(encoding="utf-8", errors="replace"))
    mp = _resolve_companion(vp, str(meta["marker_file"]), ".vmrk", required=False)
    markers = _parse_vmrk(mp.read_text(encoding="utf-8", errors="replace")) if mp.exists() else []
    ep = _resolve_companion(vp, str(meta["data_file"]), ".eeg")
    data_format = str(meta.get("data_format", "BINARY")).upper()
    if data_format != "BINARY":
        raise ValueError(f"Unsupported BrainVision DataFormat: {data_format!r} (only 'BINARY' is supported)")
    dtype_map = {"INT_16": np.dtype("<i2"), "INT_32": np.dtype("<i4"), "IEEE_FLOAT_32": np.dtype("<f4")}
    bin_fmt = str(meta["bin_fmt"]).upper()
    if bin_fmt not in dtype_map:
        raise ValueError(f"Unsupported BrainVision BinaryFormat: {bin_fmt!r}")
    orientation = str(meta.get("data_orientation", "MULTIPLEXED")).upper()
    if orientation not in ("MULTIPLEXED", "VECTORIZED"):
        raise ValueError(f"Unsupported BrainVision DataOrientation: {orientation!r}")
    dt = dtype_map[bin_fmt]
    n_chan = int(meta["n_chan"])
    if n_chan <= 0:
        raise ValueError(f"BrainVision NumberOfChannels must be positive, got {n_chan}")
    sfreq = float(meta["sfreq"])
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"BrainVision sampling rate must be positive, got {sfreq}")
    if ep.stat().st_size == 0:
        mm = np.empty((0,), dtype=dt)
        n_total = 0
    else:
        mm = np.memmap(ep, dtype=dt, mode="r")
        n_total = mm.size // n_chan
    s0 = max(0, int(round(start_s * sfreq)))
    s1 = n_total if duration_s is None else min(n_total, s0 + max(0, int(round(duration_s * sfreq))))
    arr = _read_bv_slice(mm, n_chan, n_total, s0, s1, orientation)
    res = meta["res"]
    if isinstance(res, np.ndarray) and res.size == n_chan:
        arr = arr * res[:, np.newaxis]
    return {
        "data": arr,
        "sfreq": sfreq,
        "ch_names": list(meta["ch_names"]),
        "markers": markers,
        "start_sample": s0,
    }


def _extract_chan_names(chanlocs, nbchan: int) -> List[str]:
    if isinstance(chanlocs, np.ndarray):
        names = [str(getattr(c, "labels", f"Ch{i}")) for i, c in enumerate(chanlocs.ravel())]
        if names:
            return names
    if hasattr(chanlocs, "labels"):
        return [str(chanlocs.labels)]
    return [f"Ch{i}" for i in range(max(0, nbchan))]


def _decode_scalar_str(item: object) -> str:
    if isinstance(item, (bytes, np.bytes_)):
        return item.decode("utf-8", errors="replace")
    return str(item)


def _decode_h5_char_array(data_obj) -> str:
    raw = np.asarray(data_obj).ravel()
    return "".join(chr(int(c)) for c in raw if int(c) != 0)


def _is_fdt_filename_codes(raw: np.ndarray) -> bool:
    if raw.size == 0 or np.any(raw < 0) or np.any(raw >= 0x110000):
        return False
    text = "".join(chr(int(c)) for c in raw if int(c) != 0).strip()
    return text.lower().endswith(".fdt") and all(ch.isprintable() for ch in text)


def _decode_h5_eeg_data(data_obj, *, expected_samples: Optional[int] = None) -> object:
    kind = data_obj.dtype.kind
    if kind in ("U", "S"):
        raw = np.asarray(data_obj).ravel()
        return _decode_scalar_str(raw[0]) if raw.size else ""
    if kind == "O" and data_obj.size == 1:
        val = np.asarray(data_obj).ravel()[0]
        if isinstance(val, (bytes, np.bytes_, str)):
            return _decode_scalar_str(val)
    is_char_vec = data_obj.ndim == 1 or (data_obj.ndim == 2 and min(data_obj.shape) == 1)
    if kind in ("u", "i") and is_char_vec:
        attrs = getattr(data_obj, "attrs", None)
        matlab_class = attrs.get("MATLAB_class") if attrs is not None else None
        if isinstance(matlab_class, np.ndarray) and matlab_class.size == 1:
            matlab_class = matlab_class.ravel()[0]
        if matlab_class in (b"char", "char"):
            return _decode_h5_char_array(data_obj)
        if matlab_class is None:
            raw = np.asarray(data_obj).ravel()
            if (expected_samples is None or data_obj.size != expected_samples) and _is_fdt_filename_codes(raw):
                return _decode_h5_char_array(data_obj)
    return np.asarray(data_obj, dtype=np.float64)


_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def _is_hdf5_file(path: pathlib.Path) -> bool:
    """Return ``True`` if ``path`` begins with the HDF5 file signature."""
    with open(path, "rb") as fh:
        return fh.read(len(_HDF5_MAGIC)) == _HDF5_MAGIC


def _decode_h5_label_item(hf, item: object, h5py_mod) -> str:
    """Decode one HDF5 channel-label element (object ref, bytes, str, or char array)."""
    if isinstance(item, h5py_mod.Reference):
        target = hf[item]
        if target.dtype.kind in ("u", "i"):
            return _decode_h5_char_array(target)
        return str(_decode_h5_eeg_data(target))
    if isinstance(item, (bytes, np.bytes_, str)):
        return _decode_scalar_str(item)
    return str(item)


def _extract_h5_chan_names(hf, root, nbchan: int, h5py_mod) -> List[str]:
    """Read channel labels from HDF5 ``chanlocs/labels`` when present."""
    default = [f"Ch{i}" for i in range(max(0, nbchan))]
    if "chanlocs" not in root:
        return default
    chanlocs = root["chanlocs"]
    if not hasattr(chanlocs, "keys") or "labels" not in chanlocs:
        return default
    labels_ds = chanlocs["labels"]
    if labels_ds.dtype.kind in ("O", "S", "U"):
        raw_items = np.asarray(labels_ds).ravel()
        names = [_decode_h5_label_item(hf, item, h5py_mod) for item in raw_items]
        return names if len(names) == nbchan else default
    if nbchan == 1 and labels_ds.dtype.kind in ("u", "i"):
        return [_decode_h5_char_array(labels_ds)]
    return default


def _extract_h5_eeg_meta(set_path: pathlib.Path) -> Dict[str, object]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Install h5py to read MATLAB v7.3 (HDF5) EEGLAB .set files."
        ) from exc
    with h5py.File(set_path, "r") as hf:
        root = hf["EEG"] if "EEG" in hf else hf
        srate = float(np.asarray(root["srate"]).ravel()[0])
        nbchan = int(np.asarray(root["nbchan"]).ravel()[0])
        pnts = int(np.asarray(root["pnts"]).ravel()[0])
        trials = int(np.asarray(root["trials"]).ravel()[0]) if "trials" in root else 1
        expected_samples = nbchan * pnts * trials if nbchan > 0 and pnts > 0 and trials > 0 else None
        data_field = _decode_h5_eeg_data(root["data"], expected_samples=expected_samples)
        # MATLAB v7.3 / HDF5 stores numeric arrays with reversed axes:
        # (pnts, nbchan) or (trials, pnts, nbchan) -> transpose to (nbchan, pnts[, trials]).
        if isinstance(data_field, np.ndarray) and data_field.ndim >= 2:
            data_field = np.transpose(data_field)
        ch_names = _extract_h5_chan_names(hf, root, nbchan, h5py)
    return {
        "srate": srate,
        "nbchan": nbchan,
        "pnts": pnts,
        "trials": trials,
        "data": data_field,
        "ch_names": ch_names,
    }


def _extract_mat_eeg_meta(set_path: pathlib.Path) -> Dict[str, object]:
    if _is_hdf5_file(set_path):
        return _extract_h5_eeg_meta(set_path)
    try:
        mat = loadmat(set_path, squeeze_me=True, struct_as_record=False)
        eeg = mat["EEG"] if "EEG" in mat else mat
        get = (lambda k, d=None: getattr(eeg, k, d)) if not isinstance(eeg, dict) else eeg.get
        nbchan = int(get("nbchan", 0))
        return {
            "srate": float(get("srate", 250.0)),
            "nbchan": nbchan,
            "pnts": int(get("pnts", 0)),
            "trials": int(get("trials", 1)),
            "data": get("data", None),
            "ch_names": _extract_chan_names(get("chanlocs", ()), nbchan),
        }
    except (NotImplementedError, ValueError):
        return _extract_h5_eeg_meta(set_path)


def _read_fdt_samples(fdt_path: pathlib.Path, nbchan: int, n_keep: Optional[int]) -> np.ndarray:
    raw = np.memmap(fdt_path, dtype="<f4", mode="r")
    n_total = raw.size // nbchan
    n_use = max(0, min(n_total, int(n_keep))) if n_keep is not None else n_total
    return np.asarray(raw[: n_use * nbchan], dtype=np.float64).reshape((n_use, nbchan)).T.copy()


def read_eeglab_set(
    set_path: Union[str, pathlib.Path],
    max_seconds: Optional[float] = None,
) -> Dict[str, object]:
    """Read an EEGLAB ``.set`` file (embedded array or companion ``.fdt`` memmap)."""
    if max_seconds is not None and max_seconds < 0.0:
        raise ValueError(f"max_seconds must be non-negative, got {max_seconds}")
    sp = pathlib.Path(set_path)
    meta = _extract_mat_eeg_meta(sp)
    srate = float(meta["srate"])
    nbchan = int(meta["nbchan"])
    pnts = int(meta.get("pnts", 0))
    trials = int(meta.get("trials", 1))
    n_keep = max(0, int(round(max_seconds * srate))) if max_seconds is not None else None
    data_field = meta["data"]
    if isinstance(data_field, str):
        fdt = _resolve_companion(sp, data_field, ".fdt")
        arr = _read_fdt_samples(fdt, nbchan, n_keep)
    elif isinstance(data_field, (np.ndarray, int, float, np.number)):
        arr = np.asarray(data_field, dtype=np.float64)
        if nbchan == 1:
            if arr.ndim == 0:
                arr = arr.reshape((1, 1))
            elif arr.ndim == 1:
                arr = arr.reshape((1, -1))
            elif arr.ndim == 3:
                arr = arr.reshape((arr.shape[0], -1), order="F")
            elif arr.ndim == 2 and trials > 1 and arr.shape[0] != 1 and (pnts <= 0 or arr.shape == (pnts, trials)):
                arr = arr.reshape((1, -1), order="F")
            elif arr.ndim == 2 and arr.shape[0] != 1 and arr.shape[1] == 1:
                arr = arr.T
        else:
            if arr.ndim == 3:
                arr = arr.reshape((arr.shape[0], -1), order="F")
            elif arr.ndim < 2:
                raise ValueError(f"EEGLAB data shape {arr.shape} is incompatible with nbchan={nbchan}")
            if arr.shape[0] != nbchan and arr.shape[1] == nbchan:
                arr = arr.T
        if n_keep is not None:
            arr = arr[:, :n_keep]
    else:
        raise RuntimeError(f"Unsupported EEGLAB data payload in {sp.name}")
    ch_names = list(meta["ch_names"])
    if len(ch_names) != arr.shape[0]:
        ch_names = [f"Ch{i}" for i in range(arr.shape[0])]
    return {"data": arr, "sfreq": srate, "ch_names": ch_names}


__all__ = ["read_edf_bdf", "read_brainvision", "read_eeglab_set", "_parse_vhdr", "_parse_vmrk"]
