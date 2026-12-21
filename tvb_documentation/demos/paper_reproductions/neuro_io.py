# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Lightweight zero-auth neuroimaging I/O & HTTP Range helpers (no mne/nibabel/netCDF4)."""

from __future__ import annotations

import pathlib
import re
import struct
import subprocess
import urllib.error
import urllib.request
import zipfile
import zlib
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
from scipy.io import loadmat, netcdf_file

from .data_utils import cache_dir, ensure_file

OPENNEURO_S3_BASE = "https://s3.amazonaws.com/openneuro.org"
_DEFAULT_UA = "tvb-paper-reproductions/1.0"


def fetch_openneuro_s3_file(
    dataset_id: str,
    rel_path: str,
    subdir: Optional[str] = None,
    timeout: int = 180,
) -> pathlib.Path:
    """Download a single file from OpenNeuro S3 HTTPS into ``cache_dir``."""
    clean_rel = rel_path.lstrip("/")
    url = f"{OPENNEURO_S3_BASE}/{dataset_id}/{clean_rel}"
    dest = cache_dir(subdir or dataset_id) / clean_rel
    return ensure_file(url, dest, timeout=timeout)


def _curl_range(url: str, range_spec: str, timeout: int, user_agent: str) -> bytes:
    cmd = [
        "curl",
        "-fsSL",
        "--max-time",
        str(timeout),
        "-A",
        user_agent,
        "-r",
        range_spec,
        url,
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    return proc.stdout


def fetch_http_range(
    url: str,
    start: int,
    end_inclusive: int,
    timeout: int = 120,
    user_agent: str = _DEFAULT_UA,
) -> bytes:
    """Fetch an inclusive byte range ``[start, end_inclusive]`` with ``curl`` fallback."""
    range_spec = f"{int(start)}-{int(end_inclusive)}"
    req = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Range": f"bytes={range_spec}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError):
        return _curl_range(url, range_spec, timeout, user_agent)


def fetch_http_suffix(
    url: str,
    n_bytes: int,
    timeout: int = 120,
    user_agent: str = _DEFAULT_UA,
) -> bytes:
    """Fetch the final ``n_bytes`` of *url* via HTTP Range suffix request."""
    range_spec = f"-{int(n_bytes)}"
    req = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Range": f"bytes={range_spec}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError):
        return _curl_range(url, range_spec, timeout, user_agent)


def _parse_zip_eocd(tail: bytes) -> Tuple[int, int]:
    """Return ``(cd_size, cd_offset)`` from a ZIP End-of-Central-Directory record."""
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0 or pos + 22 > len(tail):
        raise RuntimeError("Remote ZIP End-of-Central-Directory signature not found")
    cd_size, cd_offset = struct.unpack_from("<II", tail, pos + 12)
    return int(cd_size), int(cd_offset)


def _iter_cd_entries(cd_bytes: bytes):
    """Yield ``(name, method, comp_size, uncomp_size, local_hdr_offset)`` tuples."""
    off = 0
    while off + 46 <= len(cd_bytes) and cd_bytes[off : off + 4] == b"PK\x01\x02":
        method = struct.unpack_from("<H", cd_bytes, off + 10)[0]
        comp_size, uncomp_size = struct.unpack_from("<II", cd_bytes, off + 20)
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", cd_bytes, off + 28)
        lh_off = struct.unpack_from("<I", cd_bytes, off + 42)[0]
        name = cd_bytes[off + 46 : off + 46 + name_len].decode("utf-8", errors="replace")
        yield name, int(method), int(comp_size), int(uncomp_size), int(lh_off)
        off += 46 + name_len + extra_len + comment_len


def _decompress_zip_member(raw: bytes, method: int) -> bytes:
    if method == 0:
        return raw
    if method == 8:
        return zlib.decompress(raw, -zlib.MAX_WBITS)
    raise RuntimeError(f"Unsupported ZIP compression method: {method}")


def fetch_remote_zip_member(
    url: str,
    member_substr: str,
    dest: pathlib.Path,
    timeout: int = 120,
    tail_bytes: int = 65536,
) -> pathlib.Path:
    """Extract a single member from a large remote ZIP using HTTP Range requests."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tail = fetch_http_suffix(url, tail_bytes, timeout=timeout)
    cd_size, cd_offset = _parse_zip_eocd(tail)
    cd_bytes = fetch_http_range(url, cd_offset, cd_offset + cd_size - 1, timeout=timeout)
    match = next((e for e in _iter_cd_entries(cd_bytes) if member_substr in e[0]), None)
    if match is None:
        raise FileNotFoundError(f"Member matching {member_substr!r} not found in {url}")
    _, method, comp_size, _, lh_off = match
    lh = fetch_http_range(url, lh_off, lh_off + 29, timeout=timeout)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid ZIP local file header signature")
    fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
    data_start = lh_off + 30 + fn_len + ex_len
    comp_data = fetch_http_range(url, data_start, data_start + comp_size - 1, timeout=timeout)
    payload = _decompress_zip_member(comp_data, method)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(dest)
    return dest


def extract_archive(archive_path: pathlib.Path, dest_dir: pathlib.Path) -> pathlib.Path:
    """Extract a ``.zip`` or ``.rar`` archive into *dest_dir* (via ``zipfile`` or ``7z``)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest_dir)
        return dest_dir
    if suffix == ".rar":
        subprocess.run(["7z", "x", "-y", f"-o{dest_dir}", str(archive_path)], check=True, capture_output=True)
        return dest_dir
    raise ValueError(f"Unsupported archive format: {archive_path.name}")


def _extract_mat_eeg_meta(set_path: pathlib.Path) -> Dict[str, object]:
    """Read EEGLAB ``.set`` metadata via SciPy (v5) with HDF5 (v7.3) fallback."""
    try:
        mat = loadmat(set_path, squeeze_me=True, struct_as_record=False)
        eeg = mat["EEG"] if "EEG" in mat else mat
        get = (lambda k, d=None: getattr(eeg, k, d)) if not isinstance(eeg, dict) else eeg.get
        srate = float(get("srate", 250.0))
        nbchan = int(get("nbchan", 0))
        pnts = int(get("pnts", 0))
        trials = int(get("trials", 1))
        data_field = get("data", None)
        chanlocs = get("chanlocs", ())
        ch_names = _extract_chan_names(chanlocs, nbchan)
        return {"srate": srate, "nbchan": nbchan, "pnts": pnts, "trials": trials, "data": data_field, "ch_names": ch_names}
    except NotImplementedError:
        return _extract_h5_eeg_meta(set_path)


def _extract_chan_names(chanlocs, nbchan: int) -> List[str]:
    if isinstance(chanlocs, np.ndarray):
        names = [str(getattr(c, "labels", f"Ch{i}")) for i, c in enumerate(chanlocs.ravel())]
        if names:
            return names
    if hasattr(chanlocs, "labels"):
        return [str(chanlocs.labels)]
    return [f"Ch{i}" for i in range(max(0, nbchan))]


def _extract_h5_eeg_meta(set_path: pathlib.Path) -> Dict[str, object]:
    with h5py.File(set_path, "r") as hf:
        root = hf["EEG"] if "EEG" in hf else hf
        srate = float(np.asarray(root["srate"]).ravel()[0])
        nbchan = int(np.asarray(root["nbchan"]).ravel()[0])
        pnts = int(np.asarray(root["pnts"]).ravel()[0])
        trials = int(np.asarray(root["trials"]).ravel()[0]) if "trials" in root else 1
        data_obj = root["data"]
        if data_obj.dtype.kind in ("U", "S") or data_obj.shape == (1, 1) or data_obj.ndim == 2 and data_obj.shape[0] < 4:
            raw = np.asarray(data_obj).ravel()
            data_field: object = "".join(chr(int(c)) for c in raw) if raw.dtype.kind in ("u", "i") else str(raw[0])
        else:
            data_field = np.asarray(data_obj, dtype=np.float64)
    return {"srate": srate, "nbchan": nbchan, "pnts": pnts, "trials": trials, "data": data_field, "ch_names": [f"Ch{i}" for i in range(nbchan)]}


def _read_fdt_samples(fdt_path: pathlib.Path, nbchan: int, n_keep: Optional[int]) -> np.ndarray:
    """Read EEGLAB ``.fdt`` float32 little-endian matrix ``(nbchan, n_samples)``."""
    raw = np.memmap(fdt_path, dtype="<f4", mode="r")
    n_total = raw.size // nbchan
    n_use = min(n_total, int(n_keep)) if n_keep is not None else n_total
    return np.asarray(raw[: n_use * nbchan], dtype=np.float64).reshape((n_use, nbchan)).T.copy()


def read_eeglab_set(
    set_path: pathlib.Path,
    max_seconds: Optional[float] = None,
) -> Dict[str, object]:
    """Read an EEGLAB ``.set`` (embedded or companion ``.fdt``) without MNE."""
    meta = _extract_mat_eeg_meta(set_path)
    srate = float(meta["srate"])
    nbchan = int(meta["nbchan"])
    n_keep = int(round(max_seconds * srate)) if max_seconds is not None else None
    data_field = meta["data"]
    if isinstance(data_field, str):
        fdt = set_path.parent / data_field
        if not fdt.exists():
            fdt = set_path.with_suffix(".fdt")
        arr = _read_fdt_samples(fdt, nbchan, n_keep)
    elif isinstance(data_field, np.ndarray):
        arr = np.asarray(data_field, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr.reshape((arr.shape[0], -1), order="F")
        if arr.shape[0] != nbchan and arr.shape[1] == nbchan:
            arr = arr.T
        if n_keep is not None:
            arr = arr[:, :n_keep]
    else:
        raise RuntimeError(f"Unsupported EEGLAB data payload in {set_path.name}")
    ch_names = list(meta["ch_names"])
    if len(ch_names) != arr.shape[0]:
        ch_names = [f"Ch{i}" for i in range(arr.shape[0])]
    return {"data": arr, "sfreq": srate, "ch_names": ch_names}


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
    _fields(8)  # physical dimension
    phys_min = np.array([float(x or 0.0) for x in _fields(8)], dtype=np.float64)
    phys_max = np.array([float(x or 1.0) for x in _fields(8)], dtype=np.float64)
    dig_min = np.array([float(x or -32768.0) for x in _fields(8)], dtype=np.float64)
    dig_max = np.array([float(x or 32767.0) for x in _fields(8)], dtype=np.float64)
    _fields(80)  # prefiltering
    n_samp = np.array([int(x or 0) for x in _fields(8)], dtype=np.int64)
    _fields(32)  # reserved
    scale = (phys_max - phys_min) / np.where(dig_max == dig_min, 1.0, dig_max - dig_min)
    offset = phys_min - dig_min * scale
    return {
        "is_bdf": is_bdf,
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


def read_bdf(
    bdf_path: pathlib.Path,
    max_seconds: Optional[float] = None,
) -> Dict[str, object]:
    """Read a BioSemi 24-bit ``.bdf`` or standard 16-bit ``.edf`` file into physical units."""
    with open(bdf_path, "rb") as fh:
        hdr = _parse_edf_bdf_header(fh)
        is_bdf = bool(hdr["is_bdf"])
        bps = 3 if is_bdf else 2
        n_samp: np.ndarray = hdr["n_samp"]  # type: ignore[assignment]
        labels: List[str] = hdr["labels"]  # type: ignore[assignment]
        keep_idx = [i for i, lab in enumerate(labels) if not lab.upper().startswith(("EDF ANN", "BDF ANN", "STATUS"))]
        rec_bytes = int(np.sum(n_samp)) * bps
        rec_dur = float(hdr["rec_dur"])
        n_rec = int(hdr["n_rec"])
        if max_seconds is not None and rec_dur > 0.0:
            n_rec = min(n_rec if n_rec > 0 else 10**9, max(1, int(np.ceil(max_seconds / rec_dur))))
        raw_all = fh.read(rec_bytes * n_rec) if n_rec > 0 else fh.read()
    actual_rec = len(raw_all) // max(1, rec_bytes)
    n_ch0 = int(n_samp[keep_idx[0]])
    out = np.zeros((len(keep_idx), actual_rec * n_ch0), dtype=np.float64)
    scale = hdr["scale"]
    offset = hdr["offset"]
    offsets_s = np.concatenate([[0], np.cumsum(n_samp)])
    for r in range(actual_rec):
        rb = raw_all[r * rec_bytes : (r + 1) * rec_bytes]
        for out_i, ch_i in enumerate(keep_idx):
            s0, s1 = int(offsets_s[ch_i]) * bps, int(offsets_s[ch_i + 1]) * bps
            if int(n_samp[ch_i]) != n_ch0:
                continue
            seg = _decode_int24_le(rb[s0:s1]) if is_bdf else np.frombuffer(rb[s0:s1], dtype="<i2").astype(np.float64)
            out[out_i, r * n_ch0 : (r + 1) * n_ch0] = seg * scale[ch_i] + offset[ch_i]
    sfreq = n_ch0 / max(rec_dur, 1e-12)
    return {"data": out, "sfreq": float(sfreq), "ch_names": [labels[i] for i in keep_idx]}


def _parse_vhdr(text: str) -> Dict[str, object]:
    n_chan = 0
    samp_us = 1000.0
    bin_fmt = "INT_16"
    ch_names: List[str] = []
    resolutions: List[float] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("NumberOfChannels="):
            n_chan = int(s.split("=", 1)[1])
        elif s.startswith("SamplingInterval="):
            samp_us = float(s.split("=", 1)[1])
        elif s.startswith("BinaryFormat="):
            bin_fmt = s.split("=", 1)[1].strip()
        elif re.match(r"^Ch\d+=", s):
            parts = s.split("=", 1)[1].split(",")
            ch_names.append(parts[0].strip())
            res = float(parts[2].strip()) if len(parts) > 2 and parts[2].strip() else 1.0
            resolutions.append(res)
    return {
        "n_chan": n_chan,
        "sfreq": 1e6 / samp_us,
        "bin_fmt": bin_fmt,
        "ch_names": ch_names,
        "res": np.array(resolutions, dtype=np.float64),
    }


def _parse_vmrk(text: str) -> List[Dict[str, object]]:
    markers: List[Dict[str, object]] = []
    for line in text.splitlines():
        m = re.match(r"^Mk\d+=([^,]*),([^,]*),(\d+),(\d+)", line.strip())
        if m:
            markers.append(
                {"type": m.group(1), "desc": m.group(2), "sample": int(m.group(3)) - 1, "duration": int(m.group(4))}
            )
    return markers


def fetch_brainvision_window(
    base_url_no_ext: str,
    subdir: str,
    start_s: float = 0.0,
    duration_s: float = 30.0,
    timeout: int = 120,
) -> Dict[str, object]:
    """Range-fetch a time window from a remote BrainVision ``.vhdr/.vmrk/.eeg`` triple."""
    cdir = cache_dir(subdir)
    stem = pathlib.Path(base_url_no_ext).name
    vhdr_path = ensure_file(f"{base_url_no_ext}.vhdr", cdir / f"{stem}.vhdr", timeout=timeout)
    meta = _parse_vhdr(vhdr_path.read_text(encoding="utf-8", errors="replace"))
    markers: List[Dict[str, object]] = []
    try:
        vmrk_path = ensure_file(f"{base_url_no_ext}.vmrk", cdir / f"{stem}.vmrk", timeout=timeout)
        markers = _parse_vmrk(vmrk_path.read_text(encoding="utf-8", errors="replace"))
    except (urllib.error.URLError, subprocess.CalledProcessError, OSError):
        markers = []
    dtype_map = {"INT_16": np.dtype("<i2"), "INT_32": np.dtype("<i4"), "IEEE_FLOAT_32": np.dtype("<f4")}
    dt = dtype_map.get(str(meta["bin_fmt"]), np.dtype("<i2"))
    n_chan = int(meta["n_chan"])
    sfreq = float(meta["sfreq"])
    s0 = max(0, int(round(start_s * sfreq)))
    n_samp = max(1, int(round(duration_s * sfreq)))
    frame_bytes = n_chan * dt.itemsize
    raw = fetch_http_range(
        f"{base_url_no_ext}.eeg",
        s0 * frame_bytes,
        (s0 + n_samp) * frame_bytes - 1,
        timeout=timeout,
    )
    n_got = len(raw) // max(1, frame_bytes)
    arr = np.frombuffer(raw[: n_got * frame_bytes], dtype=dt).astype(np.float64).reshape((n_got, n_chan)).T
    res = meta["res"]
    if isinstance(res, np.ndarray) and res.size == n_chan:
        arr = arr * res[:, None]
    return {"data": arr, "sfreq": sfreq, "ch_names": list(meta["ch_names"]), "markers": markers, "start_sample": s0}


def load_netcdf_arrays(nc_path: pathlib.Path) -> Dict[str, np.ndarray]:
    """Load all numeric variables from a NetCDF-4 (HDF5) or NetCDF-3 file."""
    try:
        with h5py.File(nc_path, "r") as hf:
            out: Dict[str, np.ndarray] = {}
            for k, v in hf.items():
                if isinstance(v, h5py.Dataset) and v.dtype.kind in ("f", "i", "u", "b"):
                    out[k] = np.asarray(v)
            return out
    except OSError:
        with netcdf_file(nc_path, "r", mmap=False) as nc:
            return {k: np.array(v.data) for k, v in nc.variables.items()}
