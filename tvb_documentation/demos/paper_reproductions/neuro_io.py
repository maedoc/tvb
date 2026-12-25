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
import struct
import subprocess
import urllib.error
import urllib.request
import zipfile
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import netcdf_file
from tvb.io.eeg import _parse_vhdr, _parse_vmrk, read_edf_bdf, read_eeglab_set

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


def _fetch_member_at_local_offset(
    url: str,
    lh_off: int,
    comp_size: int,
    method: int,
    timeout: int,
    expected_name: Optional[str] = None,
) -> bytes:
    lh = fetch_http_range(url, lh_off, lh_off + 29, timeout=timeout)
    if lh[:4] != b"PK\x03\x04":
        raise RuntimeError("Invalid ZIP local file header signature")
    fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
    if expected_name is not None:
        name_bytes = fetch_http_range(url, lh_off + 30, lh_off + 29 + fn_len, timeout=timeout)
        if not name_bytes.decode("utf-8", errors="replace").endswith(expected_name):
            raise RuntimeError("Local header filename mismatch")
    data_start = lh_off + 30 + fn_len + ex_len
    comp_data = fetch_http_range(url, data_start, data_start + comp_size - 1, timeout=timeout)
    return _decompress_zip_member(comp_data, method)


def fetch_remote_zip_member(
    url: str,
    member_substr: str,
    dest: pathlib.Path,
    timeout: int = 120,
    tail_bytes: int = 65536,
    *,
    local_hdr_offset: Optional[int] = None,
    comp_size: Optional[int] = None,
    method: Optional[int] = None,
) -> pathlib.Path:
    """Extract a single member from a large remote ZIP using HTTP Range requests."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    payload: Optional[bytes] = None
    if local_hdr_offset is not None and comp_size is not None and method is not None:
        try:
            payload = _fetch_member_at_local_offset(
                url,
                local_hdr_offset,
                comp_size,
                method,
                timeout=min(timeout, 60),
                expected_name=pathlib.Path(member_substr).name,
            )
        except Exception:
            payload = None
    if payload is None:
        tail = fetch_http_suffix(url, tail_bytes, timeout=timeout)
        cd_size, cd_offset = _parse_zip_eocd(tail)
        cd_bytes = fetch_http_range(url, cd_offset, cd_offset + cd_size - 1, timeout=timeout)
        match = next((e for e in _iter_cd_entries(cd_bytes) if member_substr in e[0]), None)
        if match is None:
            raise FileNotFoundError(f"Member matching {member_substr!r} not found in {url}")
        _, cd_method, cd_comp_size, _, cd_lh_off = match
        payload = _fetch_member_at_local_offset(url, cd_lh_off, cd_comp_size, cd_method, timeout=timeout)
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


def read_bdf(
    bdf_path: pathlib.Path,
    max_seconds: Optional[float] = None,
) -> Dict[str, object]:
    """Read a BioSemi 24-bit ``.bdf`` or standard 16-bit ``.edf`` file into physical units."""
    return read_edf_bdf(bdf_path, max_seconds=max_seconds)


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
    data_format = str(meta.get("data_format", "BINARY")).upper()
    if data_format != "BINARY":
        raise ValueError(
            f"Unsupported BrainVision DataFormat {data_format!r}; only 'BINARY' is supported"
        )
    orient = str(meta.get("data_orientation", "MULTIPLEXED")).upper()
    if orient != "MULTIPLEXED":
        raise ValueError(
            f"fetch_brainvision_window only supports DataOrientation=MULTIPLEXED, got {orient!r}"
        )
    dtype_map = {"INT_16": np.dtype("<i2"), "INT_32": np.dtype("<i4"), "IEEE_FLOAT_32": np.dtype("<f4")}
    bin_fmt = str(meta["bin_fmt"]).upper()
    if bin_fmt not in dtype_map:
        raise ValueError(
            f"Unsupported BrainVision BinaryFormat {bin_fmt!r}; expected one of {sorted(dtype_map)}"
        )
    dt = dtype_map[bin_fmt]
    n_chan = int(meta["n_chan"])
    if n_chan <= 0:
        raise ValueError(f"BrainVision NumberOfChannels must be positive, got {n_chan}")
    sfreq = float(meta["sfreq"])
    if not np.isfinite(sfreq) or sfreq <= 0.0:
        raise ValueError(f"BrainVision sampling rate must be positive, got {sfreq}")
    if duration_s < 0.0:
        raise ValueError(f"BrainVision duration_s must be non-negative, got {duration_s}")
    s0 = max(0, int(round(start_s * sfreq)))
    n_samp = max(0, int(round(duration_s * sfreq)))
    if n_samp == 0:
        return {
            "data": np.empty((n_chan, 0), dtype=np.float64),
            "sfreq": sfreq,
            "ch_names": list(meta["ch_names"]),
            "markers": markers,
            "start_sample": s0,
        }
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
        import h5py
    except ImportError:
        with netcdf_file(nc_path, "r", mmap=False) as nc:
            return {k: np.array(v.data) for k, v in nc.variables.items()}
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
