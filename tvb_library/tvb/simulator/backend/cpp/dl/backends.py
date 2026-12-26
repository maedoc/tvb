# -*- coding: utf-8 -*-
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

"""Synchronous backend discovery and dispatch for DL training tapes."""

from __future__ import annotations

import hashlib
import re
import struct
import sys
import time
from typing import Any
import weakref

import numpy as np

from . import ops as O
from .cpu import run_tape as _run_numpy

_FLAGS_TOTAL_WORDS = 16
_PACKED_CMDS_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, np.ndarray, np.ndarray]] = (
    weakref.WeakKeyDictionary()
)


def _to_f32_bits_u32(raw: Any, *, empty_one: bool = False) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.size == 0:
        return np.zeros(1 if empty_one else 0, dtype=np.uint32)
    if arr.dtype == np.uint32:
        return np.ascontiguousarray(arr, dtype=np.uint32).reshape(-1)
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    return np.ascontiguousarray(f32.view(np.uint32))


def _cpp_ir():
    try:
        from .. import _cpp

        return getattr(_cpp, "ir", None)
    except Exception:
        return None


def _cpp_ml():
    try:
        from .. import _cpp

        return getattr(_cpp, "ml", None)
    except Exception:
        return None


def _run_cpu_tape(tape) -> dict[str, Any]:
    ml = _cpp_ml()
    if ml is not None and hasattr(ml, "DlTape") and isinstance(tape, ml.DlTape) and hasattr(ml, "run_tape_cpu"):
        res = ml.run_tape_cpu(tape)
        return {
            "out": np.asarray(res["out"], dtype=np.float32),
            "device_used": "cpu",
            "device_name": str(res.get("device_name", "cpp-cpu")),
        }
    run_cpu = getattr(ml, "run_dl_tape_cpu", None) if ml is not None else None
    if run_cpu is not None:
        static_u32, sim_init_u32, _, meta_u32, pc_u32, sim_total, mf_total, out_total, _ = (
            tape_arrays(tape)
        )
        res = run_cpu(
            static_u32,
            sim_init_u32,
            meta_u32,
            pc_u32,
            sim_total,
            mf_total,
            out_total,
        )
        return {
            "out": np.asarray(res["out"], dtype=np.float32),
            "device_used": "cpu",
            "device_name": str(res.get("device_name", "cpp-cpu")),
        }
    res = _run_numpy(tape, np.float32)
    return {
        "out": np.asarray(res["out"], dtype=np.float32),
        "device_used": "cpu",
        "device_name": str(res.get("device_name", "numpy-cpu")),
    }


def _has_metal() -> bool:
    ir = _cpp_ir()
    fn = getattr(ir, "has_metal_device", None) if ir is not None else None
    return bool(fn()) if fn is not None else False


def _has_vulkan() -> bool:
    ir = _cpp_ir()
    fn = getattr(ir, "has_vulkan_device", None) if ir is not None else None
    return bool(fn()) if fn is not None else False


def _has_webgpu() -> bool:
    ir = _cpp_ir()
    fn = getattr(ir, "has_webgpu_device", None) if ir is not None else None
    if fn is not None:
        try:
            return bool(fn())
        except Exception:
            pass
    try:
        from .. import has_webgpu_device

        return bool(has_webgpu_device())
    except Exception:
        return False


def _has_hardware_gpu() -> bool:
    ir = _cpp_ir()
    fn = getattr(ir, "has_hardware_gpu_device", None) if ir is not None else None
    return bool(fn()) if fn is not None else False


def available_dl_backends() -> list[str]:
    """Return available DL tape execution backends (always starts with ``'cpu'``)."""
    backends = ["cpu"]
    if sys.platform == "emscripten":
        if _has_webgpu():
            backends.append("webgpu")
        return backends
    if _has_metal():
        backends.append("metal")
    if _has_vulkan():
        backends.append("vulkan")
    if _has_webgpu():
        backends.append("webgpu")
    return backends


def _auto_native_gpu_device() -> str:
    """Choose default native GPU backend ('metal', 'vulkan', or 'cpu')."""
    if not _has_hardware_gpu():
        return "cpu"
    ir = _cpp_ir()
    avail_fn = getattr(ir, "available_sweep_devices", None) if ir is not None else None
    if avail_fn is not None:
        devs = avail_fn()
        for backend_name, probe_fn in (("metal", _has_metal), ("vulkan", _has_vulkan)):
            has_hw = any(
                bool(getattr(d, "is_hardware_gpu", False))
                and str(getattr(d, "id", "")).startswith(backend_name)
                for d in devs
            )
            if has_hw and probe_fn():
                return backend_name
    if _has_metal():
        return "metal"
    return "vulkan" if _has_vulkan() else "cpu"


def resolve_dl_device(device: str | None = "auto") -> str:
    """Resolve ``'auto'`` or normalize an explicit DL backend device string."""
    raw = "auto" if device is None else str(device).strip()
    norm = raw.lower()
    if norm in ("", "auto"):
        if sys.platform == "emscripten":
            return "webgpu" if _has_webgpu() else "cpu"
        return _auto_native_gpu_device()
    if norm in ("cpu", "cpu-openmp"):
        return "cpu"
    if re.fullmatch(r"(vulkan|metal|webgpu)(:\d+)?", norm):
        return norm
    raise ValueError(
        f"Unsupported DL tape device {device!r}; expected 'auto', 'cpu', "
        "'vulkan', 'metal', or 'webgpu' (with optional ':<index>' suffix)."
    )


def _cmds_digest(cmds) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    pack_hdr = struct.Struct("<QQ").pack
    for c in cmds:
        h.update(pack_hdr(int(c.pid), int(c.total)))
        h.update(struct.pack(f"<{len(c.args)}Q", *(int(a) & 0xFFFFFFFF for a in c.args)))
        h.update(b"\x01" if getattr(c, "patch", None) is not None else b"\x00")
    return h.digest()


def tape_arrays(
    tape,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Expand and pack a ``Tape`` into flat uint32 arrays for ``ir.run_gpu_tape``."""
    sim_total = max(1, int(tape.sim_total))
    mf_total = max(1, int(tape.mf_total))
    out_total = max(1, int(tape.out_total))
    has_patch = any(getattr(c, "patch", None) is not None for c in tape.pre) or any(
        getattr(c, "patch", None) is not None for c in tape.iter_cmds
    ) or any(getattr(c, "patch", None) is not None for c in tape.post)
    expanded_cmds = tape.expand() if has_patch else None
    if expanded_cmds is not None:
        cmds_sig: Any = ("exp", len(expanded_cmds), _cmds_digest(expanded_cmds))
    else:
        cmds_sig = (
            "raw",
            len(tape.pre),
            _cmds_digest(tape.pre),
            len(tape.iter_cmds),
            _cmds_digest(tape.iter_cmds),
            len(tape.post),
            _cmds_digest(tape.post),
        )
    key = (
        cmds_sig,
        int(tape.n_iter),
        sim_total,
        mf_total,
        out_total,
    )
    cached = None
    can_cache = True
    try:
        cached = _PACKED_CMDS_CACHE.get(tape)
    except TypeError:
        can_cache = False
    if cached is None or cached[0] != key:
        cmds = expanded_cmds if expanded_cmds is not None else tape.expand()
        ml = _cpp_ml()
        pack_cpp = getattr(ml, "pack_cmds", None) if ml is not None else None
        cmd_cls = getattr(ml, "Cmd", None) if ml is not None else None
        if pack_cpp is not None and cmd_cls is not None and (
            not cmds
            or all(isinstance(c, cmd_cls) for c in cmds)
            or all(getattr(c, "patch", None) is None for c in cmds)
        ):
            cpp_cmds = (
                cmds
                if (not cmds or all(isinstance(c, cmd_cls) for c in cmds))
                else [
                    c if isinstance(c, cmd_cls) else cmd_cls(int(c.pid), c.args, int(c.total))
                    for c in cmds
                ]
            )
            meta, pc = pack_cpp(cpp_cmds)
        else:
            meta, pc = O.pack_cmds(cmds)
        cached = (
            key,
            np.ascontiguousarray(meta, dtype=np.uint32),
            np.ascontiguousarray(pc, dtype=np.uint32),
        )
        if can_cache:
            try:
                _PACKED_CMDS_CACHE[tape] = cached
            except TypeError:
                pass
    _, meta_u32, pc_u32 = cached
    raw_static = tape.static_data if hasattr(tape, "static_data") else tape.static
    static_u32 = _to_f32_bits_u32(raw_static, empty_one=True)
    sim_init_u32 = _to_f32_bits_u32(tape.sim_init, empty_one=False)
    if sim_total < int(sim_init_u32.size):
        raise ValueError(
            f"tape.sim_total ({sim_total}) < len(tape.sim_init) ({sim_init_u32.size})"
        )
    mf_init_u32 = np.zeros(0, dtype=np.uint32)
    return (
        static_u32,
        sim_init_u32,
        mf_init_u32,
        meta_u32,
        pc_u32,
        sim_total,
        mf_total,
        out_total,
        _FLAGS_TOTAL_WORDS,
    )


def run_tape(tape, device: str = "auto") -> dict[str, Any]:
    """Synchronously execute a compiled ``Tape`` on ``device``.

    Returns
    -------
    dict
        ``{"out": float32[...], "device_used": str, "device_name": str, "wall_s": float}``.
    """
    t0 = time.perf_counter()
    resolved = resolve_dl_device(device)
    if resolved == "cpu":
        out = _run_cpu_tape(tape)
        out["wall_s"] = time.perf_counter() - t0
        return out

    ir = _cpp_ir()
    run_fn = getattr(ir, "run_gpu_tape", None) if ir is not None else None
    if run_fn is None:
        raise RuntimeError(
            f"DL GPU backend {resolved!r} requested, but '_cpp.ir.run_gpu_tape' is not available "
            "(rebuild the C++ extension or pass device='cpu')."
        )
    args = tape_arrays(tape)
    res = run_fn(resolved, *args)
    return {
        "out": np.asarray(res["out"], dtype=np.float32),
        "device_used": str(res["device_used"]),
        "device_name": str(res.get("device_name", "")),
        "wall_s": time.perf_counter() - t0,
    }
