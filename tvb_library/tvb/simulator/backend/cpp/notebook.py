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

"""Notebook-friendly sugar over the SIMD C++ parameter sweep.

Wraps :class:`CppBackend.sweep` with ergonomics for interactive use:

* build the swept-parameter dict from bare names (``subnet.param``,
  ``proj.attr`` or the ``coupling_scale`` alias), with helpful errors that
  list valid choices;
* tqdm progress; auto SIMD lane width;
* results come back as a :class:`SweepResult` with pandas
  :meth:`to_dataframe` and a floating :meth:`features` table computed over
  the per-sweep monitor time series (see ``tvb.simulator.backend.cpp.features``).

Example
-------
.. code-block:: python

    from tvb.simulator.backend.cpp import notebook as nb

    res = nb.sweep(network, 2000,
                   coupling_scale=np.linspace(0.2, 2.0, 40),
                   progress=True)
    df  = res.to_dataframe(svar=0)                 # param + per-node columns
    f   = res.features(["mean", "std", "rms"], fs=1/dt)
    ax  = plt.plot(res.sweep_values[:, 0], f["rms"].mean(axis=1))
"""

from __future__ import annotations

import dataclasses
import difflib
import os
import platform
import re
import sys
import time
import warnings

from typing import Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np

from tvb.simulator.backend.mosaic_common import (
    SweepResult,
    _NAMED_PARAM_ALIASES,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)
from .backend import CppBackend

__all__ = [
    "sweep",
    "paired_sweep",
    "PairedSweepResult",
    "available_sweep_params",
    "list_sweep_params",
    "default_width",
    "default_gpu_device",
    "SweepResult",
]

_VALID_WIDTHS = (1, 4, 8, 16)
_GPU_WARNED_ONCE = False
_DET_SEED_WARNED_ONCE = False

_KNOWN_CONTROL_KWARGS = frozenset({
    "progress", "width", "workers", "n_workers", "monitor", "monitors",
    "monitor_period", "monitor_period_ms", "burn_in_steps", "burn_in_ms",
    "warmup", "bold_period", "chunk_size", "initial_states", "node_indices",
    "features", "grid", "bw", "rng_mode", "seed", "seeds", "n_seeds",
    "noise_seeds", "shared_noise", "retain_traces", "n_steps",
    "simulation_length", "feature_params", "device", "params",
    "derived", "check_bounds", "stop_conditions", "labels",
})

_SWEEP_TYPO_MAP = {
    "initial_conditions": "initial_states=",
    "burn_in": "burn_in_ms=' or 'burn_in_steps=",
    "noise_seed": "seed=' or 'noise_seeds=' or 'seeds=",
    "n_threads": "workers=' or 'n_workers=",
    "threads": "workers=' or 'n_workers=",
    "warmup_steps": "warmup=",
    "warm_up": "warmup=",
    "devices": "device=",
    "moniter": "monitor=",
    "rng": "rng_mode=",
    "monitor_period_steps": "monitor_period=",
}

_KNOWN_BARE_SWEEP_KEYS = frozenset(_NAMED_PARAM_ALIASES) | frozenset({
    "cv", "conduction_speed", "noise_scale", "scale", "coupling_scale",
})


def _default_workers():
    if sys.platform == "emscripten":
        return 1
    return max(1, (os.cpu_count() or 2) // 2)


def default_width(n_sweeps: int, ns: "NetworkSet" = None) -> int:
    """SIMD lane width.  The C++ core instantiates widths ``(1, 4, 8, 16)``;
    we default to ``4`` on Emscripten/WASM (128-bit ``-msimd128``) and
    ARM64/AArch64 (128-bit NEON) and ``8`` on x86_64, clamped for tiny sweeps
    (``B <= 1 -> 1``, ``B <= 4 -> min(w, 4)``) and falling back to ``1``
    for very large networks where a SIMD block would be memory-heavy."""
    if n_sweeps <= 1:
        return 1
    arch = platform.machine().lower()
    if sys.platform == "emscripten" or arch in ("arm64", "aarch64"):
        w = 4
    else:
        w = 8
    if n_sweeps <= 4:
        w = min(w, 4)
    if ns is not None:
        if _is_classic_simulator(ns):
            nodes = int(
                getattr(ns, "number_of_nodes", 0)
                or getattr(getattr(ns, "connectivity", None), "number_of_regions", 0)
            )
        else:
            target = ns.nets if _is_mosaic_simulator(ns) else ns
            nodes = sum(int(getattr(sn, "nnodes", 0)) for sn in target.subnets)
        if nodes * w > 100_000:
            return 1
    return w


def default_gpu_device() -> Optional[str]:
    """Return the first detected hardware GPU sweep device ID, or ``None``."""
    try:
        from . import available_sweep_devices, has_hardware_gpu_device

        if not has_hardware_gpu_device():
            return None
        for dev in available_sweep_devices():
            if getattr(dev, "is_hardware_gpu", False):
                return str(dev.id)
    except Exception:
        return None
    return None


def _normalize_device_arg(device: Optional[str]) -> Optional[str]:
    if device is None:
        return None
    d = str(device).strip()
    if d.lower() == "cpu-openmp":
        return "cpu"
    return d


def _maybe_warn_gpu_available(device: Optional[str]) -> None:
    """Emit ``TvbGpuAvailableWarning`` at most once per process when GPU exists."""
    global _GPU_WARNED_ONCE
    if device is not None or _GPU_WARNED_ONCE:
        return
    if os.environ.get("TVB_SILENCE_GPU_WARNING") == "1":
        return
    gpu_id = default_gpu_device()
    if gpu_id is None:
        return
    _GPU_WARNED_ONCE = True
    try:
        from . import TvbGpuAvailableWarning
    except ImportError:
        TvbGpuAvailableWarning = UserWarning
    warnings.warn(
        f"Hardware GPU {gpu_id!r} detected; sweep() is running on 'cpu' by default. "
        "Pass device='auto' or device='vulkan:0' (or set TVB_SILENCE_GPU_WARNING=1 to silence).",
        TvbGpuAvailableWarning,
        stacklevel=3,
    )


def available_sweep_params(ns: "NetworkSet", monitors=None, subnet_monitors=None):
    """List valid swept-parameter keys for *ns*.

    Accepts a :class:`~tvb.simulator.mosaic.NetworkSet`,
    :class:`~tvb.simulator.mosaic.Simulator` (unwrapping ``sim.nets``),
    or classic :class:`~tvb.simulator.simulator.Simulator`.
    """
    if _is_classic_simulator(ns):
        from tvb.simulator.fit import available_fit_params

        return available_fit_params(ns, monitors=monitors)
    if _is_mosaic_simulator(ns):
        return ns.nets.available_sweep_params(
            monitors=monitors, subnet_monitors=subnet_monitors
        )
    return ns.available_sweep_params(
        monitors=monitors, subnet_monitors=subnet_monitors
    )


def _raise_sweep_param_hint(exc: ValueError, target: Any, monitors=None) -> None:
    """Re-raise unknown-parameter sweep ValueErrors with valid parameter suggestions."""
    err_l = str(exc).lower()
    tokens = (
        "cannot resolve sweep parameter",
        "unknown coupling parameter",
        "unknown parameter",
        "not in compiled parameter table",
        "not found",
        "could not match parameter",
    )
    if target is None or not any(tok in err_l for tok in tokens):
        raise exc
    try:
        opts = available_sweep_params(target, monitors=monitors)
    except Exception:
        raise exc
    if hasattr(opts, "pretty"):
        msg = f"{exc}\nAvailable parameters:\n{opts.pretty()}"
    else:
        msg = (
            f"{exc}\nTry one of: coupling {opts['coupling']}; "
            f"model {opts['model'][:12]}...; "
            f"projection attrs e.g. {opts['projection'][:6]}"
        )
        if opts.get("stimulus"):
            msg += f"; stimulus {opts['stimulus'][:6]}"
    raise ValueError(msg) from exc


def list_sweep_params(ns: "NetworkSet", monitors=None, subnet_monitors=None) -> list[str]:
    """Return a flat deduplicated list of valid sweep parameter names for *ns*."""
    opts = available_sweep_params(ns, monitors=monitors, subnet_monitors=subnet_monitors)
    names: list[str] = []
    if hasattr(opts, "names"):
        names.extend(str(n) for n in opts.names())
    elif isinstance(opts, Mapping):
        for vals in opts.values():
            if isinstance(vals, (list, tuple)):
                names.extend(str(v) for v in vals)
    elif isinstance(opts, (list, tuple)):
        names.extend(str(v) for v in opts)
    else:
        for line in str(opts).splitlines():
            tok = line.strip().split()[0] if line.strip() else ""
            if tok and not tok.endswith(":") and not tok.startswith("-"):
                names.append(tok)
    seen = set()
    return [n for n in names if not (n in seen or seen.add(n))]


def _normalize_coupled_axis(key, raw_vals):
    """Parse a single or coupled sweep axis entry into ``(names, cols_list, axis_label)``."""
    if isinstance(key, (tuple, list)):
        names = [str(k).strip() for k in key]
    elif isinstance(key, str) and "+" in key:
        names = [p.strip() for p in key.split("+") if p.strip()]
    else:
        names = [str(key)]
    if not names:
        raise ValueError(f"Empty sweep parameter key: {key!r}")
    if len(names) == 1:
        arr = np.asarray(raw_vals, dtype=np.float32)
        if arr.ndim not in (1, 2) or arr.shape[0] == 0 or arr.size == 0:
            raise ValueError(
                f"sweep parameter {names[0]!r} must be a nonempty 1-D (or 2-D per-node) array"
            )
        return names, [arr], names[0]
    label = "+".join(names)
    arr = np.asarray(raw_vals, dtype=np.float32)
    if arr.ndim == 1 and arr.size > 0:
        return names, [arr.copy() for _ in names], label
    if arr.ndim == 2 and arr.shape[1] == len(names) and arr.shape[0] > 0:
        return names, [arr[:, j].copy() for j in range(len(names))], label
    if arr.ndim == 2 and arr.shape[0] == len(names) and arr.shape[1] > 0:
        return names, [arr[j].copy() for j in range(len(names))], label
    raise ValueError(
        f"Coupled sweep axis {key!r} must be a 1-D array (shared values) or 2-D "
        f"array matching {len(names)} parameters, got shape {arr.shape}."
    )


def _resolve_sweep_param_grid(sweeps: Mapping[str, Any], *, grid: bool, allow_empty: bool = False):
    """Validate sweep parameter arrays (including coupled axes) and expand Cartesian grids.

    Coupled/tied axes may be passed either as tuple keys ``("p1", "p2")`` in ``params=``
    or as ``"p1+p2"`` strings. 2-D per-node arrays ``(n_cohort, n_nodes)`` are
    supported with both ``grid=False`` and ``grid=True`` (indexed along axis 0).
    Returns ``(param_map, grid_shape, grid_axes)``.
    """
    if not sweeps:
        if allow_empty:
            return {}, (), {}
        raise ValueError("sweep() needs at least one swept parameter, e.g. "
                         "sweep(ns, nstep, coupling_scale=[...]) or seeds=/n_seeds=")
    axes = [_normalize_coupled_axis(k, v) for k, v in sweeps.items()]
    if grid:
        grid_shape = tuple(int(cols[0].shape[0]) for _, cols, _ in axes)
        grid_axes = {label: cols[0].copy() for _, cols, label in axes}
        idx_grids = np.meshgrid(*[np.arange(n) for n in grid_shape], indexing="ij")
        param_map: dict[str, np.ndarray] = {}
        for ax_idx, (names, cols, _) in enumerate(axes):
            flat_idx = idx_grids[ax_idx].ravel()
            for pname, col in zip(names, cols):
                if pname in param_map:
                    raise ValueError(f"Duplicate parameter {pname!r} across sweep axes.")
                param_map[pname] = col[flat_idx]
        return param_map, grid_shape, grid_axes
    lengths = {label: int(cols[0].shape[0]) for _, cols, label in axes}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f"sweep parameters must have the same length when grid=False, got {lengths}"
        )
    param_map = {}
    for names, cols, _ in axes:
        for pname, col in zip(names, cols):
            if pname in param_map:
                raise ValueError(f"Duplicate parameter {pname!r} across sweep axes.")
            param_map[pname] = col
    return param_map, None, None


def _check_sweep_kwarg_typos(sweeps: Mapping[str, Any]) -> None:
    """Reject mistyped control kwargs passed through ``**sweeps`` with helpful TypeErrors."""
    for key in sweeps:
        if "." in key or "+" in key:
            continue
        if key in _SWEEP_TYPO_MAP:
            raise TypeError(f"Unknown sweep kwarg {key!r}. Did you mean '{_SWEEP_TYPO_MAP[key]}'?")
        if key in _KNOWN_BARE_SWEEP_KEYS:
            continue
        matches = difflib.get_close_matches(key, sorted(_KNOWN_CONTROL_KWARGS), n=2, cutoff=0.75)
        if matches:
            sug = "' or '".join(f"{m}=" for m in matches)
            raise TypeError(f"Unknown sweep kwarg {key!r}. Did you mean '{sug}'?")


def _validate_uint64_seed(value, name: str) -> int:
    """Validate a single non-negative integer seed within uint64 range."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"'{name}=' entries must be non-negative integers, got {type(value).__name__}: {value!r}.")
    ival = int(value)
    if ival < 0 or ival >= (1 << 64):
        raise ValueError(f"'{name}=' entries must be in [0, 2**64 - 1], got {ival}.")
    return ival


def _resolve_seed_axis(seeds, n_seeds, seed, noise_seeds):
    """Validate and materialize ``seeds=`` / ``n_seeds=`` replicate axis."""
    if seeds is not None and n_seeds is not None:
        raise ValueError("Pass at most one of 'seeds=' or 'n_seeds='.")
    if (seeds is not None or n_seeds is not None) and noise_seeds is not None:
        raise ValueError("'seeds='/'n_seeds=' cannot be combined with 'noise_seeds='.")
    if seeds is not None:
        raw = list(seeds)
        if not raw:
            raise ValueError("'seeds=' must be non-empty.")
        vals = [_validate_uint64_seed(s, "seeds") for s in raw]
        if len(set(vals)) != len(vals):
            raise ValueError(
                "Duplicate seed values in 'seeds=' are not allowed ('seeds=' defines a "
                "replicate axis crossed with every parameter row). To assign one seed per "
                "sweep row in 1:1 lockstep with swept parameters (allowing repeated seeds), "
                "pass 'noise_seeds=' instead."
            )
        return np.asarray(vals, dtype=np.uint64), True
    if n_seeds is not None:
        if isinstance(n_seeds, (bool, np.bool_)) or not isinstance(n_seeds, (int, np.integer)):
            raise TypeError(f"'n_seeds=' must be a positive integer, got {type(n_seeds).__name__}: {n_seeds!r}.")
        count = int(n_seeds)
        if count <= 0:
            raise ValueError(f"'n_seeds=' must be positive, got {count}.")
        base = 0 if seed is None else _validate_uint64_seed(seed, "seed")
        if base + count > (1 << 64):
            raise ValueError(
                f"'seed=' ({base}) + 'n_seeds=' ({count}) exceeds uint64 range [0, 2**64 - 1]."
            )
        return np.uint64(base) + np.arange(count, dtype=np.uint64), True
    return None, False


def _cross_params_with_seeds(param_map, grid_shape, grid_axes, eff_seeds, *, grid: bool):
    """Expand ``param_map`` across ``eff_seeds`` as the trailing fastest-varying axis."""
    n_s = int(eff_seeds.size)
    if not param_map:
        return {}, n_s, eff_seeds.tolist(), (n_s,) if grid else (n_s,), {"seed": eff_seeds.copy()}
    n_param_rows = int(len(next(iter(param_map.values()))))
    new_map = {k: np.repeat(np.asarray(v), n_s, axis=0) for k, v in param_map.items()}
    row_seeds = np.tile(eff_seeds, n_param_rows).tolist()
    eff_n_sweep = n_param_rows * n_s
    if grid:
        new_shape = tuple(grid_shape or (n_param_rows,)) + (n_s,)
        new_axes = dict(grid_axes or {})
        new_axes["seed"] = eff_seeds.copy()
        return new_map, eff_n_sweep, row_seeds, new_shape, new_axes
    return new_map, eff_n_sweep, row_seeds, (n_param_rows, n_s), {
        "param_row": np.arange(n_param_rows, dtype=np.int64),
        "seed": eff_seeds.copy(),
    }


def _apply_derived_params(param_map: dict, n_sweep: int, derived) -> dict:
    """Evaluate ``derived=`` callable or mapping over expanded sweep rows before lowering."""
    if derived is None:
        return param_map
    if callable(derived):
        updates = dict(derived(dict(param_map)) or {})
    elif isinstance(derived, Mapping):
        updates = {str(k): fn(dict(param_map)) for k, fn in derived.items()}
    else:
        raise TypeError("derived= must be a callable or mapping of {param_name: callable}.")
    out = dict(param_map)
    for k, raw_val in updates.items():
        arr = np.asarray(raw_val, dtype=np.float32)
        if arr.ndim == 0:
            arr = np.full(n_sweep, float(arr), dtype=np.float32)
        elif arr.shape[0] != n_sweep or arr.ndim not in (1, 2):
            raise ValueError(
                f"derived parameter {k!r} must have shape ({n_sweep},) or ({n_sweep}, n_nodes), "
                f"got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"derived parameter {k!r} contains non-finite values.")
        out[str(k)] = arr
    keep_keys = set(updates.keys()) | _KNOWN_BARE_SWEEP_KEYS
    for k in list(out.keys()):
        if "." not in k and k not in keep_keys:
            out.pop(k)
    return out


def _apply_post_checks(res: SweepResult, *, check_bounds=None, stop_conditions=None) -> None:
    """Evaluate optional post-run ``check_bounds`` / ``stop_conditions`` on returned traces."""
    if not isinstance(res, SweepResult):
        return
    if check_bounds is not None and (res.merged_tavg is not None or res.tavg):
        res.check_bounds(check_bounds)
    if stop_conditions is not None:
        if callable(stop_conditions):
            mask = np.asarray(stop_conditions(res), dtype=bool).ravel()
            res.stop_triggered = mask
        elif isinstance(stop_conditions, Mapping):
            bounds = stop_conditions.get("bounds") or stop_conditions.get("check_bounds")
            svar = stop_conditions.get("svar")
            subnet = stop_conditions.get("subnet")
            if bounds is None and ("min" in stop_conditions or "max" in stop_conditions):
                lo = float(stop_conditions.get("min", -np.inf))
                hi = float(stop_conditions.get("max", np.inf))
                bounds = (lo, hi)
            if bounds is not None and (res.merged_tavg is not None or res.tavg):
                rep = res.check_bounds(bounds, subnet=subnet, svar=svar)
                res.stop_triggered = np.asarray(rep["mask"], dtype=bool)
        elif isinstance(stop_conditions, (tuple, list)) and len(stop_conditions) == 2:
            if res.merged_tavg is not None or res.tavg:
                rep = res.check_bounds(stop_conditions)
                res.stop_triggered = np.asarray(rep["mask"], dtype=bool)
    if res.any_saturated:
        n_bad = int(
            res.bound_violations["n_saturated"]
            if isinstance(res.bound_violations, dict)
            else np.sum(res.stop_triggered)
        )
        warnings.warn(
            f"Sweep detected {n_bad} saturated/out-of-bounds row(s) "
            "(inspect res.bound_violations or res.stop_triggered).",
            UserWarning,
            stacklevel=3,
        )


def _is_gpu_device_id(device: Optional[str]) -> bool:
    if device is None:
        return False
    d = str(device).strip().lower()
    return bool(d) and not d.startswith("cpu")


def _auto_select_sweep_device(device: Optional[str]) -> Optional[str]:
    if device is None:
        return None
    d = str(device).strip().lower()
    if d != "auto":
        return device
    try:
        from . import available_sweep_devices, has_hardware_gpu_device

        if has_hardware_gpu_device():
            for dev in available_sweep_devices():
                if getattr(dev, "is_hardware_gpu", False):
                    return str(dev.id)
    except Exception:
        pass
    return "cpu"


def _is_gpu_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "vulkan",
            "spir-v",
            "naga",
            "no gpu",
            "no hardware gpu",
            "not supported on gpu",
            "not supported on vulkan",
            "unsupported device",
            "exprvm",
        )
    )


def _split_projection_monitors(monitors):
    if monitors is None:
        return [], []
    from tvb.simulator.monitors import Projection as _ProjMon

    mon_list = list(monitors) if hasattr(monitors, "__iter__") and not isinstance(monitors, (str, bytes)) else [monitors]
    base_mons, proj_mons = [], []
    for m in mon_list:
        if isinstance(m, _ProjMon):
            proj_mons.append(m)
        else:
            base_mons.append(m)
    return base_mons, proj_mons


def _slice_warmup_ics(initial_states):
    """Slice 4-D batched initial_states to ``[:1]`` for single-row warmup runs."""
    if initial_states is None:
        return None
    if isinstance(initial_states, np.ndarray):
        return initial_states[:1] if initial_states.ndim == 4 else initial_states
    if isinstance(initial_states, Mapping):
        return {
            k: (np.asarray(v)[:1] if (v is not None and np.asarray(v).ndim == 4) else v)
            for k, v in initial_states.items()
        }
    if isinstance(initial_states, (list, tuple)):
        sliced = [
            (np.asarray(a)[:1] if (a is not None and np.asarray(a).ndim == 4) else a)
            for a in initial_states
        ]
        return type(initial_states)(sliced)
    return initial_states


def _store_classic_projection_outputs(res: SweepResult, eff_monitors, mon_outputs: list) -> None:
    from tvb.simulator.monitors import EEG, MEG, iEEG, Projection

    if not eff_monitors or not mon_outputs:
        return
    proj_traces: dict = {}
    proj_times: dict = {}
    for mon, pair in zip(eff_monitors, mon_outputs):
        if not isinstance(mon, Projection):
            continue
        t_arr = np.asarray(pair[0], dtype=np.float64)
        d_arr = np.asarray(pair[1], dtype=np.float32)
        if isinstance(mon, EEG):
            base_key = "eeg"
        elif isinstance(mon, MEG):
            base_key = "meg"
        elif isinstance(mon, iEEG):
            base_key = "ieeg"
        else:
            base_key = type(mon).__name__.lower()
        key = base_key
        if key in proj_traces:
            idx = 1
            while f"{base_key}_{idx}" in proj_traces:
                idx += 1
            key = f"{base_key}_{idx}"
        proj_traces[key] = d_arr
        proj_times[key] = t_arr
        if isinstance(mon, EEG) and res.eeg is None:
            res.eeg = d_arr
        elif isinstance(mon, MEG) and res.meg is None:
            res.meg = d_arr
        elif isinstance(mon, iEEG) and res.seeg is None:
            res.seeg = d_arr
    if proj_traces:
        res.projection_traces = proj_traces
        res.projection_times = proj_times


def _project_sweep_traces(res: SweepResult, proj_mons: list, dt_ms: float) -> None:
    if not proj_mons or res.merged_tavg is None:
        return
    raise NotImplementedError(
        "Legacy raw einsum projection fallback is disabled; pass EEG/MEG/iEEG monitors "
        "directly to sweep() so C++ ProjectionMon applies obsnoise, reference, VOI, "
        "usable mask, and period accurately."
    )


def _trim_stream_by_times(times, data, t_cut: float):
    """Trim a time-series array ``(S, T, ...)`` against its own 1-D ``times`` vector."""
    if times is None or data is None:
        return times, data
    t_arr = np.asarray(times, dtype=np.float64)
    d_arr = np.asarray(data)
    if t_arr.ndim != 1 or t_arr.size == 0 or d_arr.ndim < 2 or d_arr.shape[1] != t_arr.size:
        return times, data
    keep = t_arr >= t_cut
    if np.all(keep):
        return times, data
    if not np.any(keep):
        warnings.warn(
            f"burn_in cutoff ({t_cut:.4g} ms) trimmed all {t_arr.size} samples "
            f"(stream ends at {t_arr[-1]:.4g} ms); returning empty trace.",
            UserWarning,
            stacklevel=3,
        )
    return t_arr[keep], d_arr[:, keep, ...]


def _trim_dict_by_mask(d, keep: np.ndarray, *, label: str = "stream") -> None:
    if not isinstance(d, dict):
        return
    for k, v in list(d.items()):
        if not isinstance(v, np.ndarray) or v.ndim < 2:
            continue
        if v.shape[1] == keep.size:
            d[k] = v[:, keep, ...]
        else:
            warnings.warn(
                f"burn_in trimming skipped {label}[{k!r}]: time axis length "
                f"{v.shape[1]} does not match reference grid ({keep.size}).",
                UserWarning,
                stacklevel=3,
            )


def _trim_raw_streams(res: SweepResult, t_cut: float) -> None:
    raw_map = getattr(res, "raw", None)
    rt_map = getattr(res, "raw_times_by_subnet", None)
    if not isinstance(raw_map, dict) or not isinstance(rt_map, dict):
        return
    for k, v in list(raw_map.items()):
        if k in rt_map and isinstance(v, np.ndarray):
            t_new, v_new = _trim_stream_by_times(rt_map[k], v, t_cut)
            rt_map[k] = t_new
            raw_map[k] = v_new
    if not rt_map:
        return
    vals = list(rt_map.values())
    all_same = all(
        o.shape == vals[0].shape and (vals[0].size == 0 or np.allclose(o, vals[0], rtol=1e-5, atol=1e-5))
        for o in vals[1:]
    )
    res.raw_times = vals[0] if all_same else None


def _trim_bw_streams(res: SweepResult, t_cut: float) -> None:
    bw_g = getattr(res, "bw_global", None)
    if isinstance(bw_g, tuple) and len(bw_g) == 2:
        res.bw_global = _trim_stream_by_times(bw_g[0], bw_g[1], t_cut)
    bw_l = getattr(res, "bw_local", None)
    if not isinstance(bw_l, dict):
        return
    for k, pair in list(bw_l.items()):
        if isinstance(pair, tuple) and len(pair) == 2:
            bw_l[k] = _trim_stream_by_times(pair[0], pair[1], t_cut)


def _trim_raw_and_bw_streams(res: SweepResult, t_cut: float) -> None:
    _trim_raw_streams(res, t_cut)
    _trim_bw_streams(res, t_cut)


def _trim_bold_stream(res: SweepResult, t_cut: float, fallback_keep: Optional[np.ndarray]) -> None:
    bold_map = getattr(res, "bold", None)
    if not isinstance(bold_map, dict) or not bold_map:
        return
    bt = getattr(res, "bold_times", None)
    if bt is None or np.asarray(bt).size == 0:
        if fallback_keep is not None:
            _trim_dict_by_mask(bold_map, fallback_keep, label="bold")
        return
    bt_arr = np.asarray(bt, dtype=np.float64)
    keep_b = bt_arr >= t_cut
    if np.all(keep_b):
        return
    if not np.any(keep_b):
        warnings.warn(
            f"burn_in cutoff ({t_cut:.4g} ms) trimmed all {bt_arr.size} BOLD samples "
            f"(stream ends at {bt_arr[-1]:.4g} ms); returning empty BOLD trace.",
            UserWarning,
            stacklevel=3,
        )
    res.bold_times = bt_arr[keep_b]
    _trim_dict_by_mask(bold_map, keep_b, label="bold")


def _trim_monitor_outputs_list(res: SweepResult, t_cut: float) -> None:
    mon_outs = getattr(res, "monitor_outputs", None)
    if not mon_outs:
        return
    trimmed_mons = []
    for entry in mon_outs:
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            t_new, d_new = _trim_stream_by_times(entry[0], entry[1], t_cut)
            trimmed_mons.append((t_new, d_new))
        else:
            trimmed_mons.append(entry)
    res.monitor_outputs = trimmed_mons


def _has_nonempty_secondary_stream(res: SweepResult) -> bool:
    bt = getattr(res, "bold_times", None)
    if bt is not None and np.asarray(bt).size > 0:
        return True
    rt_map = getattr(res, "raw_times_by_subnet", None)
    if isinstance(rt_map, dict) and any(np.asarray(v).size > 0 for v in rt_map.values()):
        return True
    bw_g = getattr(res, "bw_global", None)
    if isinstance(bw_g, tuple) and len(bw_g) == 2 and np.asarray(bw_g[0]).size > 0:
        return True
    bw_l = getattr(res, "bw_local", None)
    if isinstance(bw_l, dict) and any(isinstance(p, tuple) and len(p) == 2 and np.asarray(p[0]).size > 0 for p in bw_l.values()):
        return True
    mon_outs = getattr(res, "monitor_outputs", None)
    return bool(mon_outs and any(isinstance(e, (tuple, list)) and len(e) == 2 and np.asarray(e[0]).size > 0 for e in mon_outs))


_PROJ_KEY_RE = re.compile(r"^(eeg|meg|ieeg)(?:_\d+)?$")


def _trim_projection_streams(res: SweepResult, t_cut: float, keep: Optional[np.ndarray]) -> None:
    pt_map = getattr(res, "projection_traces", None)
    ptimes_map = getattr(res, "projection_times", None)
    if isinstance(pt_map, dict):
        first_by_cls: dict = {}
        for k, v in list(pt_map.items()):
            if not isinstance(v, np.ndarray) or v.ndim < 2:
                continue
            p_t = ptimes_map.get(k) if isinstance(ptimes_map, dict) else None
            if p_t is not None and np.asarray(p_t).size == v.shape[1]:
                new_t, new_v = _trim_stream_by_times(p_t, v, t_cut)
                ptimes_map[k] = new_t
                pt_map[k] = new_v
            elif keep is not None and v.shape[1] == keep.size:
                pt_map[k] = v[:, keep, ...]
            if isinstance(k, str):
                m_key = _PROJ_KEY_RE.match(k)
                if m_key:
                    first_by_cls.setdefault(m_key.group(1), pt_map[k])
        if res.eeg is not None and "eeg" in first_by_cls:
            res.eeg = first_by_cls["eeg"]
        if res.meg is not None and "meg" in first_by_cls:
            res.meg = first_by_cls["meg"]
        if res.seeg is not None and "ieeg" in first_by_cls:
            res.seeg = first_by_cls["ieeg"]
    elif keep is not None:
        for attr in ("eeg", "meg", "seeg"):
            v = getattr(res, attr, None)
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == keep.size:
                setattr(res, attr, v[:, keep, ...])


def _trim_primary_streams(res: SweepResult, t_cut: float) -> tuple[Optional[np.ndarray], Optional[tuple[int, float]]]:
    if res.times is None or res.times.size == 0:
        return None, None
    t_arr = np.asarray(res.times, dtype=np.float64)
    keep = t_arr >= t_cut
    if np.all(keep):
        return None, None
    empty_info = (int(t_arr.size), float(t_arr[-1])) if not np.any(keep) else None
    res.times = t_arr[keep]
    if res.merged_tavg is not None and res.merged_tavg.shape[1] == keep.size:
        res.merged_tavg = res.merged_tavg[:, keep, ...]
    _trim_dict_by_mask(res.tavg, keep, label="tavg")
    _trim_dict_by_mask(getattr(res, "ctavg", None), keep, label="ctavg")
    return keep, empty_info


def _extract_feature_burn_in_ms(feature_params) -> Optional[float]:
    if feature_params is None:
        return None
    if isinstance(feature_params, Mapping):
        val = feature_params.get("burn_in_ms")
        return float(val) if val is not None else None
    val = getattr(feature_params, "burn_in_ms", None)
    return float(val) if val is not None else None


def _handle_stale_online_features(res: SweepResult, eff_ms: float, features_burn_in_ms: Optional[float]) -> None:
    online = getattr(res, "online_features", None)
    if not online:
        return
    if features_burn_in_ms is not None and abs(float(features_burn_in_ms) - eff_ms) <= 1e-6:
        return
    warnings.warn(
        f"burn_in cutoff ({eff_ms:.4g} ms) invalidated precomputed online_features "
        "without matching burn_in_ms; clearing res.online_features.",
        UserWarning,
        stacklevel=3,
    )
    res.online_features = None


def _trim_sweep_burn_in(
    res: SweepResult,
    *,
    burn_in_steps: int,
    burn_in_ms: Optional[float],
    dt_ms: float,
    features_burn_in_ms: Optional[float] = None,
) -> None:
    """Trim sweep traces using an absolute ``burn_in_ms`` cutoff relative to ``t = 0``."""
    eff_ms = float(burn_in_ms) if burn_in_ms is not None else float(burn_in_steps) * float(dt_ms)
    if eff_ms <= 0.0:
        return
    # Anchor cutoff to absolute t = 0 (matching features.py burn_in_ms convention).
    t_cut = eff_ms - 1e-9
    fallback_keep, empty_primary = _trim_primary_streams(res, t_cut)
    _trim_projection_streams(res, t_cut, fallback_keep)
    _trim_bold_stream(res, t_cut, fallback_keep)
    _trim_raw_and_bw_streams(res, t_cut)
    _trim_monitor_outputs_list(res, t_cut)
    if empty_primary is not None:
        n_orig, t_end = empty_primary
        scope = "primary stream" if _has_nonempty_secondary_stream(res) else "traces"
        warnings.warn(
            f"burn_in cutoff ({t_cut:.4g} ms) trimmed all {n_orig} samples "
            f"(stream ends at {t_end:.4g} ms); returning empty {scope}.",
            UserWarning,
            stacklevel=3,
        )
    _handle_stale_online_features(res, eff_ms, features_burn_in_ms)


def _sweep_classic_simulator(
    sim,
    param_map: dict[str, np.ndarray],
    *,
    nstep: Optional[int],
    n_steps: Optional[int],
    simulation_length: Optional[float],
    width,
    workers: Optional[int],
    monitor: Optional[str],
    monitors: Optional[Any],
    monitor_period: int,
    initial_states: Optional[list],
    features,
    feature_params: dict = None,
    rng_mode: Optional[str],
    seed: Optional[int],
    noise_seeds,
    shared_noise: bool,
    retain_traces: bool,
    progress,
    device: Optional[str] = None,
    grid_shape: Optional[tuple] = None,
    grid_axes: Optional[dict] = None,
    burn_in_steps: int = 0,
    burn_in_ms: Optional[float] = None,
    warmup: bool = False,
) -> SweepResult:
    """Run a SIMD IR sweep over a classic Simulator and package as SweepResult."""
    from . import ir_adapters as _ir_adapters

    if getattr(sim, "current_state", None) is None or getattr(sim, "history", None) is None:
        sim.configure()
    if param_map:
        n = len(next(iter(param_map.values())))
    elif noise_seeds is not None:
        n = len(noise_seeds)
    else:
        n = 1
    if width is None or width == "auto":
        width = default_width(n, sim)
    if isinstance(width, bool) or width not in _VALID_WIDTHS:
        raise ValueError(
            f"width={width}: supported SIMD widths are {_VALID_WIDTHS}. "
            f"Pass width in {_VALID_WIDTHS} or leave it auto."
        )
    width = int(width)
    eff_workers = _default_workers() if workers is None else int(workers)
    if rng_mode is not None and rng_mode not in ("numpy", "philox"):
        raise ValueError(f"rng_mode must be 'numpy' or 'philox', got {rng_mode!r}")

    if monitors is not None:
        eff_monitors = (
            list(monitors)
            if hasattr(monitors, "__iter__") and not isinstance(monitors, (str, bytes))
            else [monitors]
        )
    else:
        eff_monitors = []
    dt_cl = float(sim.integrator.dt)
    if not eff_monitors and monitor is not None:
        from tvb.simulator import monitors as tvb_mon

        mon_k = str(monitor).lower()
        if mon_k == "raw":
            eff_monitors = [tvb_mon.Raw()]
        elif mon_k == "tavg":
            eff_monitors = [tvb_mon.TemporalAverage(period=max(dt_cl, monitor_period * dt_cl))]
        elif mon_k == "bold":
            eff_monitors = [tvb_mon.Bold()]
        else:
            raise ValueError(f"Unsupported monitor shorthand {monitor!r} for classic sweep; pass monitors=[...].")
    if not eff_monitors:
        eff_monitors = None

    if nstep is None and n_steps is None and simulation_length is None:
        simulation_length = float(sim.simulation_length)

    t0 = time.perf_counter()
    warmup_seconds = 0.0
    try:
        ir_kw = dict(
            nstep=nstep,
            param_grid=param_map,
            monitors=eff_monitors,
            initial_states=initial_states,
            width=width,
            n_workers=eff_workers,
            retain_traces=bool(retain_traces),
            features=features,
            shared_noise=bool(shared_noise),
            seed=seed,
            row_seeds=noise_seeds,
            rng_mode=rng_mode,
            n_steps=n_steps,
            simulation_length=simulation_length,
            n_sweep=(n if not param_map else None),
        )
        if feature_params is not None:
            ir_kw["feature_params"] = feature_params
        is_auto_dev = device is not None and str(device).strip().lower() == "auto"
        eff_device = _auto_select_sweep_device(device)
        if eff_device is not None:
            ir_kw["device"] = eff_device
        # Classic Simulator defaults to sequential MT19937, which is orders of
        # magnitude slower than Philox4x32 on GPU. Auto-promote to Philox on GPU
        # when rng_mode is unset; explicit rng_mode="numpy" is always honored.
        from tvb.simulator import integrators as _tvb_int

        is_stoch_classic = isinstance(
            getattr(sim, "integrator", None), _tvb_int.IntegratorStochastic
        )
        if rng_mode is None and _is_gpu_device_id(eff_device) and is_stoch_classic:
            ir_kw["rng_mode"] = "philox"
        if warmup:
            tw0 = time.perf_counter()
            wk = dict(ir_kw)
            wk["nstep"] = min(2, int(nstep)) if nstep is not None else 2
            wk["n_steps"] = None
            wk["simulation_length"] = None
            wk["param_grid"] = {k: v[:1] for k, v in param_map.items()}
            wk["n_sweep"] = 1 if not param_map else None
            wk["row_seeds"] = noise_seeds[:1] if noise_seeds is not None else None
            wk["initial_states"] = _slice_warmup_ics(initial_states)
            wk["retain_traces"] = False
            try:
                _ir_adapters.run_ir_sweep(sim, **wk)
            except Exception as gpu_exc:
                if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(gpu_exc):
                    eff_device = "cpu"
                    ir_kw["device"] = "cpu"
                    ir_kw["rng_mode"] = rng_mode
                else:
                    raise
            warmup_seconds = time.perf_counter() - tw0
            t0 = time.perf_counter()
        try:
            ir_res = _ir_adapters.run_ir_sweep(sim, **ir_kw)
        except Exception as gpu_exc:
            if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(gpu_exc):
                eff_device = "cpu"
                ir_kw["device"] = "cpu"
                ir_kw["rng_mode"] = rng_mode
                ir_res = _ir_adapters.run_ir_sweep(sim, **ir_kw)
            else:
                raise
    except ValueError as e:
        _raise_sweep_param_hint(e, sim, monitors=eff_monitors)
    elapsed = time.perf_counter() - t0

    param_keys = [str(k) for k in param_map.keys()]
    if param_map:
        cols = [
            (np.asarray(v, dtype=np.float32).mean(axis=1) if np.asarray(v).ndim == 2 else np.asarray(v, dtype=np.float32).ravel())
            for v in param_map.values()
        ]
        sweep_values = (
            np.column_stack(cols).astype(np.float32)
            if len(cols) > 1
            else cols[0].reshape(-1, 1)
        )
    else:
        sweep_values = np.zeros((n, 0), dtype=np.float32)
    take_mon = getattr(ir_res, "take_monitor_outputs", None)
    mon_outputs = list((take_mon() if callable(take_mon) else getattr(ir_res, "monitor_outputs", ())) or ())
    from tvb.simulator.monitors import Projection as _ProjMonCls

    primary_pair = None
    if mon_outputs and bool(retain_traces):
        if eff_monitors:
            for mon, pair in zip(eff_monitors, mon_outputs):
                if not isinstance(mon, _ProjMonCls):
                    primary_pair = pair
                    break
        else:
            primary_pair = mon_outputs[0]
    if primary_pair is not None:
        t0_arr, d0_arr = primary_pair
        times = np.asarray(t0_arr, dtype=np.float64)
        d0 = np.asarray(d0_arr, dtype=np.float32)
        tavg = {"classic": d0}
        merged_tavg = d0
    elif mon_outputs and bool(retain_traces):
        times = np.asarray(mon_outputs[0][0], dtype=np.float64)
        tavg = {}
        merged_tavg = None
    else:
        times = np.zeros(0, dtype=np.float64)
        tavg = {}
        merged_tavg = None
    take_feats = getattr(ir_res, "take_features", None)
    raw_src = take_feats() if callable(take_feats) else getattr(ir_res, "features", None)
    raw_feats = dict(raw_src) if raw_src else None
    online_features = (
        {"classic": _ir_adapters._normalize_sweep_feature_dict(raw_feats)}
        if raw_feats
        else None
    )
    fp_wins = None
    if feature_params is not None:
        eff_fp_nb = _ir_adapters._lower_feature_params(feature_params)
        if eff_fp_nb.windows_ms:
            fp_wins = [tuple(map(float, w)) for w in eff_fp_nb.windows_ms]
    n_sw = int(getattr(ir_res, "n_sweep", sweep_values.shape[0]))
    if noise_seeds is not None:
        eff_row_seeds = np.asarray(noise_seeds, dtype=np.uint64)
    elif seed is not None and (bool(shared_noise) or n_sw == 1):
        eff_row_seeds = np.full(n_sw, int(seed), dtype=np.uint64)
    else:
        eff_row_seeds = None
    res = SweepResult(
        tavg=tavg,
        merged_tavg=merged_tavg,
        ctavg={},
        times=times,
        sweep_values=sweep_values,
        backend=f"cpp-ir(width={width},threads={eff_workers})",
        elapsed=float(elapsed),
        param_keys=param_keys,
        online_features=online_features,
        online_feature_windows=fp_wins,
        device_used=str(getattr(ir_res, "device_used", None) or eff_device or "cpu"),
        grid_shape=grid_shape,
        grid_axes=grid_axes,
        warmup_seconds=float(warmup_seconds),
        shared_noise=bool(shared_noise),
        row_seeds=eff_row_seeds,
    )
    res.monitor_outputs = mon_outputs
    res.n_sweep = n_sw
    raw_n_comp = getattr(ir_res, "n_completed", None)
    res.n_completed = int(raw_n_comp) if raw_n_comp is not None else n_sw
    if eff_monitors and bool(retain_traces):
        _store_classic_projection_outputs(res, eff_monitors, mon_outputs)
    _trim_sweep_burn_in(
        res,
        burn_in_steps=burn_in_steps,
        burn_in_ms=burn_in_ms,
        dt_ms=dt_cl,
        features_burn_in_ms=_extract_feature_burn_in_ms(feature_params),
    )
    return res


def _validate_raw_monitor_period(monitor, monitor_period: int, monitor_period_ms: Optional[float]) -> None:
    if monitor is None or str(monitor).lower() != "raw":
        return
    if int(monitor_period) != 1 or monitor_period_ms is not None:
        detail = (
            f"monitor_period_ms={monitor_period_ms}"
            if monitor_period_ms is not None
            else f"monitor_period={int(monitor_period)}"
        )
        raise ValueError(
            f"monitor='raw' records every integration step and ignores {detail}. "
            "Use monitor='subsample' (point sampling) or monitor='tavg' (window average), "
            "or omit monitor_period / monitor_period_ms."
        )


def _target_subnet_count(network_set) -> int:
    if _is_classic_simulator(network_set):
        return 1
    if _is_mosaic_simulator(network_set):
        return len(network_set.nets.subnets)
    return len(getattr(network_set, "subnets", ()))


def _infer_batched_ic_count(initial_states, network_set) -> Optional[int]:
    if initial_states is None:
        return None
    n_sn = _target_subnet_count(network_set)
    if isinstance(initial_states, np.ndarray):
        if n_sn == 1 and initial_states.ndim == 4:
            return int(initial_states.shape[0])
        raise ValueError(
            f"initial_states must be a length-{n_sn} list of per-subnet arrays "
            f"(got ndarray with shape {initial_states.shape}). For single-subnet batched ICs, "
            f"pass initial_states=[np.stack([ic0, ic1])] or a 4-D ndarray (B, V, N, M)."
        )
    seq = list(initial_states)
    if len(seq) != n_sn:
        hint = " For single-subnet batched ICs, pass initial_states=[np.stack([ic0, ic1])]." if n_sn == 1 else ""
        raise ValueError(
            f"initial_states has length {len(seq)}, expected {n_sn} (one entry per subnetwork).{hint}"
        )
    ic_counts = [int(np.asarray(x).shape[0]) for x in seq if x is not None and np.asarray(x).ndim == 4]
    if not ic_counts:
        return None
    if len(set(ic_counts)) > 1:
        raise ValueError(f"Mismatched 4-D initial_states batch sizes across subnetworks: {ic_counts}")
    return ic_counts[0]


def _normalize_ic_list_for_crossing(initial_states, n_sn: int) -> list:
    if isinstance(initial_states, np.ndarray) and n_sn == 1 and initial_states.ndim == 4:
        return [initial_states]
    return list(initial_states)


def _tile_batched_ics(ic_seq: list, n_existing: int) -> list:
    return [
        (np.tile(np.asarray(arr), (n_existing, 1, 1, 1)) if (arr is not None and np.asarray(arr).ndim == 4) else arr)
        for arr in ic_seq
    ]


def _resolve_existing_sweep_len(param_map, n_sweep_override, eff_noise_seeds) -> int:
    if n_sweep_override is not None:
        return int(n_sweep_override)
    return len(next(iter(param_map.values()))) if param_map else len(eff_noise_seeds)


def _cross_initial_states_with_grid(
    initial_states, n_ic: Optional[int], network_set, param_map, n_sweep_override, eff_noise_seeds,
    grid_shape, grid_axes, *, grid: bool,
):
    if n_ic is None:
        return initial_states, param_map, n_sweep_override, eff_noise_seeds, grid_shape, grid_axes
    ic_seq = _normalize_ic_list_for_crossing(initial_states, _target_subnet_count(network_set))
    if not param_map and eff_noise_seeds is None:
        return (
            ic_seq, param_map, int(n_ic), eff_noise_seeds,
            (int(n_ic),) if grid else grid_shape,
            {"ic_idx": np.arange(int(n_ic), dtype=np.int64)} if grid else grid_axes,
        )
    n_existing = _resolve_existing_sweep_len(param_map, n_sweep_override, eff_noise_seeds)
    if not grid:
        if int(n_ic) == 1:
            squeezed = [
                (np.asarray(arr)[0] if (arr is not None and np.asarray(arr).ndim == 4) else arr)
                for arr in ic_seq
            ]
            return squeezed, param_map, n_sweep_override, eff_noise_seeds, grid_shape, grid_axes
        if n_existing != int(n_ic):
            raise ValueError(
                f"4-D initial_states batch size ({n_ic}) does not match sweep length ({n_existing}) "
                "with grid=False. Pass matching lengths or set grid=True to cross them."
            )
        return ic_seq, param_map, n_sweep_override, eff_noise_seeds, grid_shape, grid_axes
    new_map = {k: np.repeat(np.asarray(v), int(n_ic), axis=0) for k, v in param_map.items()}
    new_seeds = np.repeat(np.asarray(eff_noise_seeds), int(n_ic)).tolist() if eff_noise_seeds is not None else None
    new_axes = dict(grid_axes or {})
    new_axes["ic_idx"] = np.arange(int(n_ic), dtype=np.int64)
    return _tile_batched_ics(ic_seq, n_existing), new_map, n_existing * int(n_ic), new_seeds, tuple(grid_shape or (n_existing,)) + (int(n_ic),), new_axes


def _check_burn_in_conflict(existing: float, eff_ms: float, label: str) -> None:
    if abs(existing - eff_ms) > 1e-6:
        raise ValueError(
            f"Conflicting burn_in_ms: sweep burn_in implies {eff_ms} ms, but {label}={existing} ms."
        )


def _clone_feature_params_with_burn_in(feature_params, eff_ms: float):
    """Clone a FeatureParams-like object without relying on pickle/copy.copy."""
    cls = type(feature_params)
    if cls.__name__ == "FeatureParams":
        fp_copy = cls()
        for name in dir(feature_params):
            if name.startswith("_"):
                continue
            val = getattr(feature_params, name)
            if callable(val):
                continue
            setattr(fp_copy, name, val)
        fp_copy.burn_in_ms = eff_ms
        return fp_copy
    import copy as _copy
    fp_copy = _copy.copy(feature_params)
    fp_copy.burn_in_ms = eff_ms
    return fp_copy


def _propagate_burn_in_to_feature_params(features, feature_params, burn_in_steps: int, burn_in_ms: Optional[float], dt_ms: float):
    if not features:
        return feature_params
    eff_ms = float(burn_in_ms) if burn_in_ms is not None else float(burn_in_steps) * float(dt_ms)
    if eff_ms <= 0.0:
        return feature_params
    if feature_params is None:
        return {"burn_in_ms": eff_ms}
    if isinstance(feature_params, Mapping):
        if feature_params.get("burn_in_ms") is not None:
            _check_burn_in_conflict(float(feature_params["burn_in_ms"]), eff_ms, "feature_params['burn_in_ms']")
        return {**feature_params, "burn_in_ms": eff_ms}
    if hasattr(feature_params, "burn_in_ms"):
        raw_existing = getattr(feature_params, "burn_in_ms")
        is_cpp_fp = type(feature_params).__name__ == "FeatureParams"
        if raw_existing is not None:
            existing = float(raw_existing)
            if is_cpp_fp and existing == 0.0:
                warnings.warn(
                    f"Overriding ir.FeatureParams.burn_in_ms=0.0 (indistinguishable from default) "
                    f"with sweep burn_in={eff_ms} ms; pass feature_params={{'burn_in_ms': 0.0}} "
                    "for strict conflict checking.",
                    UserWarning,
                    stacklevel=3,
                )
            else:
                _check_burn_in_conflict(existing, eff_ms, "feature_params.burn_in_ms")
        return _clone_feature_params_with_burn_in(feature_params, eff_ms)
    return feature_params


def _validate_and_attach_labels(res: SweepResult, labels: Optional[Sequence[str]]) -> None:
    if labels is None or not isinstance(res, SweepResult):
        return
    lbl_list = [str(x) for x in labels]
    n_rows = int(res.sweep_values.shape[0]) if res.sweep_values is not None else len(lbl_list)
    if len(lbl_list) != n_rows:
        raise ValueError(f"labels length ({len(lbl_list)}) must match sweep size ({n_rows}).")
    seen = set()
    dups = []
    for lbl in lbl_list:
        if lbl in seen and lbl not in dups:
            dups.append(lbl)
        seen.add(lbl)
    if dups:
        raise ValueError(f"Sweep labels must be unique; found duplicate label(s): {dups}.")
    res.labels = lbl_list


def _maybe_warn_deterministic_seed(network_set, seed, seeds, n_seeds, shared_noise: bool) -> None:
    global _DET_SEED_WARNED_ONCE
    if _DET_SEED_WARNED_ONCE or shared_noise:
        return
    if seed is None and seeds is None and n_seeds is None:
        return
    if _is_classic_simulator(network_set):
        from tvb.simulator import integrators as _tvb_int
        is_det = not isinstance(getattr(network_set, "integrator", None), _tvb_int.IntegratorStochastic)
    else:
        nets = network_set.nets if _is_mosaic_simulator(network_set) else network_set
        subnets = getattr(nets, "subnets", ())
        is_det = bool(subnets) and all(
            getattr(getattr(sn, "scheme", None), "noise", None) is None for sn in subnets
        )
    if is_det:
        _DET_SEED_WARNED_ONCE = True
        warnings.warn(
            "seed=/seeds=/n_seeds= only controls noise RNG (never initial conditions), "
            "and this network is deterministic. Trajectories will be identical across seeds "
            "unless initial_states varies.",
            UserWarning,
            stacklevel=3,
        )


def _split_mosaic_monitors_for_proj(monitors, msim_src, monitor_period: int, dt_ref: float):
    base_mons, proj_mons = _split_projection_monitors(monitors)
    if monitors is None and msim_src is not None and getattr(msim_src, "monitors", None):
        base_mons, proj_mons = _split_projection_monitors(msim_src.monitors)
    if proj_mons and not base_mons:
        from tvb.simulator import monitors as tvb_mon
        has_sn_mons = msim_src is not None and any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets)
        if not has_sn_mons:
            base_mons = [tvb_mon.TemporalAverage(period=max(dt_ref, monitor_period * dt_ref))]
    return (base_mons if base_mons else None), proj_mons


def sweep(
    network_set,
    nstep: Optional[int] = None,
    *,
    progress: bool = False,
    width=None,
    workers: int = None,
    n_workers: Optional[int] = None,
    monitor: Optional[str] = None,
    monitors: Optional[Any] = None,
    monitor_period: int = 1,
    monitor_period_ms: Optional[float] = None,
    burn_in_steps: int = 0,
    burn_in_ms: Optional[float] = None,
    warmup: bool = False,
    bold_period: float = None,
    chunk_size: int = None,
    initial_states: list = None,
    node_indices: dict = None,
    features=None,
    grid: bool = False,
    bw: dict = None,
    rng_mode: str = None,
    seed: int = None,
    seeds: Optional[Sequence[int]] = None,
    n_seeds: Optional[int] = None,
    noise_seeds=None,
    shared_noise: bool = False,
    retain_traces: bool = True,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    feature_params: dict = None,
    device: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
    derived: Optional[Union[Callable, Mapping[str, Callable]]] = None,
    check_bounds=None,
    stop_conditions=None,
    labels: Optional[Sequence[str]] = None,
    **sweeps,
) -> SweepResult:
    """Run a multithreaded SIMD parameter sweep on *network_set*.

    Parameters
    ----------
    network_set : tvb.simulator.mosaic.NetworkSet
        The (arbitrarily complex, multi-subnet / multi-mode) network to sweep.
    nstep : int
        Integration steps per sweep member.
    progress : bool
        Show a tqdm progress bar over the SIMD lane-groups.
    width : int or "auto"/None
        SIMD lane count per batch in ``(1, 4, 8, 16)``; defaults to
        :func:`default_width`.
    workers : int
        Parallel lane-group threads; defaults to half the CPU count (1 on
        Emscripten).
    monitor : str
        Monitor mode forwarded to :meth:`CppBackend.sweep` (defaults to
        ``'tavg'`` for ``NetworkSet``, or inherits configured monitors when
        passed a ``mosaic.Simulator`` with attached monitors).
    monitor_period : int
        Sampling period in steps for temporal-average monitors.
    burn_in_steps : int, default=0
        Initial transient to discard in integration steps (not monitor samples).
        Mutually exclusive with ``burn_in_ms``.
    burn_in_ms : float, optional
        Initial transient to discard in milliseconds.
    bold_period : float, optional
        BOLD repetition time in ms when requested.
    chunk_size : int, optional
        Step chunk size forwarded to :meth:`CppBackend.sweep`.
    initial_states : list, optional
        Per-subnet initial state arrays forwarded to
        :meth:`CppBackend.sweep`.
    node_indices : dict, optional
        Mapping from subnetwork name to global node indices forwarded to
        :meth:`CppBackend.sweep`.
    features : sequence of str, optional
        Optional online streaming feature names to compute during the sweep.
    grid : bool
        If True, sweep the Cartesian product rather than pairing values.
        Parameters follow keyword insertion order, with the last varying
        fastest (equivalent to ``meshgrid(..., indexing="ij")`` flattened in
        C order). Each row of ``result.sweep_values`` aligns with the same
        sweep axis in monitor outputs and feature tables.
    bw : dict, optional
        Explicit BW placements forwarded to the backend: ``global`` is a
        BalloonWindkessel monitor and ``local`` maps subnetwork names to such
        monitors. Each result has its own midpoint grid in ``bw_global`` or
        ``bw_local``. BW is fractional BOLD change, not HRF ``monitor='bold'``.
    rng_mode : {"numpy", "philox"}, optional
        Stochastic RNG mode forwarded when supported by
        :meth:`CppBackend.sweep`. Defaults to the backend's sweep default
        (or ``msim.rng_mode`` for a ``mosaic.Simulator``).
    seed : int, optional
        Base random seed for stochastic sweeps.
    seeds : sequence of int, optional
        Unique replicate seeds crossed against every parameter row (trailing
        fastest-varying axis of length ``len(seeds)``). Duplicate values raise
        ``ValueError``; use ``noise_seeds=`` for 1:1 per-row seeds.
    n_seeds : int, optional
        Convenience replicate axis ``range(seed, seed + n_seeds)`` crossed
        against every parameter row.
    noise_seeds : sequence of int, optional
        Explicit 1:1 per-row seed vector matching the sweep length (allows
        repeated seeds without Cartesian expansion).
    shared_noise : bool, default=False
        If True, share the same noise realization across sweep members.
    retain_traces : bool, default=True
        Whether to retain full monitor time-series traces in the result.
    **sweeps : dict[str, array-like]
        Each key names a parameter to sweep and its value the 1-D values.
        Valid key forms (see :func:`available_sweep_params`):
        ``'coupling_scale'`` alias, ``'{proj_name}.{attr}'`` projection cfun
        attribute, ``'{proj_name}.scale'``, ``'{subnet}.{param}'`` model
        parameter, or ``'{subnet}.stim.{idx}.scale'``.  All arrays must
        have the same length and are paired elementwise (lockstep zip) by
        default. With ``grid=True`` lengths may differ; each must be nonempty
        and one-dimensional.
    """
    _check_sweep_kwarg_typos(sweeps)
    if isinstance(nstep, Mapping) and params is None:
        params = nstep
        nstep = None
    device = _normalize_device_arg(device)
    _maybe_warn_gpu_available(device)
    merged_sweeps: dict[str, Any] = {}
    if params is not None:
        merged_sweeps.update(params)
    overlap = set(merged_sweeps).intersection(sweeps)
    if overlap:
        raise ValueError(
            f"Duplicate sweep parameter(s) specified in both params= and kwargs: {sorted(overlap)}"
        )
    merged_sweeps.update(sweeps)

    if workers is None and n_workers is not None:
        workers = n_workers

    eff_seeds, has_seed_axis = _resolve_seed_axis(seeds, n_seeds, seed, noise_seeds)
    n_ic = _infer_batched_ic_count(initial_states, network_set)
    allow_empty = has_seed_axis or (seed is not None) or (noise_seeds is not None) or (n_ic is not None and n_ic > 0)
    param_map, grid_shape, grid_axes = _resolve_sweep_param_grid(
        merged_sweeps, grid=grid, allow_empty=allow_empty
    )
    eff_noise_seeds = noise_seeds
    eff_n_sweep_override: Optional[int] = None
    if has_seed_axis:
        param_map, eff_n_sweep_override, eff_noise_seeds, grid_shape, grid_axes = (
            _cross_params_with_seeds(param_map, grid_shape, grid_axes, eff_seeds, grid=grid)
        )
    elif not param_map and eff_noise_seeds is not None:
        eff_n_sweep_override = len(eff_noise_seeds)
    elif not param_map and seed is not None and n_ic is None:
        eff_n_sweep_override = 1
    initial_states, param_map, eff_n_sweep_override, eff_noise_seeds, grid_shape, grid_axes = (
        _cross_initial_states_with_grid(
            initial_states, n_ic, network_set, param_map, eff_n_sweep_override,
            eff_noise_seeds, grid_shape, grid_axes, grid=grid,
        )
    )
    _maybe_warn_deterministic_seed(network_set, seed, seeds, n_seeds, shared_noise)
    if derived is not None:
        n_rows_for_derived = (
            eff_n_sweep_override
            if eff_n_sweep_override is not None
            else (len(next(iter(param_map.values()))) if param_map else 0)
        )
        param_map = _apply_derived_params(param_map, n_rows_for_derived, derived)

    if _is_classic_simulator(network_set):
        _dt_ref = float(network_set.integrator.dt)
    elif _is_mosaic_simulator(network_set):
        _dt_ref = float(min(sn.scheme.dt for sn in network_set.nets.subnets))
    elif getattr(network_set, "subnets", None):
        _dt_ref = float(min(sn.scheme.dt for sn in network_set.subnets))
    else:
        _dt_ref = None
    if monitor_period_ms is not None and _dt_ref is not None:
        monitor_period = max(1, int(round(float(monitor_period_ms) / _dt_ref)))
    _validate_raw_monitor_period(monitor, monitor_period, monitor_period_ms)
    if _dt_ref is not None:
        feature_params = _propagate_burn_in_to_feature_params(features, feature_params, burn_in_steps, burn_in_ms, _dt_ref)

    if _is_classic_simulator(network_set):
        res_cl = _sweep_classic_simulator(
            network_set,
            param_map,
            nstep=nstep,
            n_steps=n_steps,
            simulation_length=simulation_length,
            width=width,
            workers=workers,
            monitor=monitor,
            monitors=monitors,
            monitor_period=monitor_period,
            initial_states=initial_states,
            features=features,
            feature_params=feature_params,
            rng_mode=rng_mode,
            seed=seed,
            noise_seeds=eff_noise_seeds,
            shared_noise=shared_noise,
            retain_traces=retain_traces,
            progress=progress,
            device=device,
            grid_shape=grid_shape,
            grid_axes=grid_axes,
            burn_in_steps=burn_in_steps,
            burn_in_ms=burn_in_ms,
            warmup=warmup,
        )
        _validate_and_attach_labels(res_cl, labels)
        _apply_post_checks(res_cl, check_bounds=check_bounds, stop_conditions=stop_conditions)
        return res_cl

    msim_src = None
    eff_rng_mode = rng_mode
    if _is_mosaic_simulator(network_set):
        msim_src = network_set
        if not getattr(msim_src, "_configured", False):
            msim_src.configure()
        network_set = msim_src.nets
        if (
            nstep is None
            and n_steps is None
            and simulation_length is None
            and getattr(msim_src, "simulation_length", None) is not None
            and float(msim_src.simulation_length) > 0.0
        ):
            simulation_length = float(msim_src.simulation_length)
        if eff_rng_mode is None:
            eff_rng_mode = str(getattr(msim_src, "rng_mode", "philox"))
    eff_nstep = _resolve_sweep_steps(
        lambda: _validate_multi_dt(network_set),
        nstep=nstep,
        n_steps=n_steps,
        simulation_length=simulation_length,
        default_nstep=100,
        min_steps=1,
    )
    n = (
        eff_n_sweep_override
        if eff_n_sweep_override is not None
        else (len(next(iter(param_map.values()))) if param_map else 1)
    )
    if width is None or width == "auto":
        width = default_width(n, network_set)
    if isinstance(width, bool) or width not in _VALID_WIDTHS:
        raise ValueError(
            f"width={width}: supported SIMD widths are {_VALID_WIDTHS}. "
            f"Pass width in {_VALID_WIDTHS} or leave it auto."
        )
    width = int(width)
    if workers is None:
        workers = _default_workers()
    if eff_rng_mode is not None and eff_rng_mode not in ("numpy", "philox"):
        raise ValueError(
            f"rng_mode must be 'numpy' or 'philox', got {eff_rng_mode!r}"
        )

    use_msim_monitors = (
        monitors is not None
        or (
            msim_src is not None
            and monitor is None
            and bold_period is None
            and bw is None
            and chunk_size is None
            and (bool(msim_src.monitors) or any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets))
        )
    )
    if use_msim_monitors:
        from . import ir_adapters as _ir_adapters

        if monitor_period_ms is not None:
            raise ValueError(
                "monitor_period_ms cannot override explicit monitors attached to "
                "MosaicSimulator or monitors=; pass monitors=[...] with the desired period instead."
            )
        if monitors is not None:
            eff_monitors = (
                list(monitors)
                if hasattr(monitors, "__iter__") and not isinstance(monitors, (str, bytes))
                else [monitors]
            )
        elif msim_src is not None and getattr(msim_src, "monitors", None):
            eff_monitors = list(msim_src.monitors)
        else:
            eff_monitors = None
        sn_mons = None
        if monitors is not None:
            if monitor is not None or bold_period is not None or bw is not None or chunk_size is not None:
                raise ValueError(
                    "monitors= cannot be combined with monitor=, bold_period=, bw=, or chunk_size=."
                )
            if msim_src is not None and any(getattr(sn, "monitors", None) for sn in msim_src.nets.subnets):
                sn_mons = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in msim_src.nets.subnets
                    if sn.monitors
                }
        ir_target = msim_src if msim_src is not None else network_set
        is_auto_dev = device is not None and str(device).strip().lower() == "auto"
        eff_device = _auto_select_sweep_device(device)
        ir_call_kw = dict(
            monitors=eff_monitors,
            subnet_monitors=sn_mons,
            initial_states=initial_states,
            width=width,
            n_workers=workers,
            retain_traces=bool(retain_traces),
            features=features,
            feature_params=feature_params,
            shared_noise=bool(shared_noise),
            seed=seed,
            row_seeds=eff_noise_seeds,
            rng_mode=eff_rng_mode,
            node_indices=node_indices,
            progress=progress,
            device=eff_device,
            n_sweep=(eff_n_sweep_override if not param_map else None),
        )
        warmup_seconds = 0.0
        if warmup:
            tw0 = time.perf_counter()
            wk = dict(ir_call_kw)
            wk["progress"] = False
            wk["n_sweep"] = 1 if not param_map else None
            wk["row_seeds"] = eff_noise_seeds[:1] if eff_noise_seeds is not None else None
            wk["initial_states"] = _slice_warmup_ics(initial_states)
            w_params = {k: v[:1] for k, v in param_map.items()}
            wk["retain_traces"] = False
            try:
                _ir_adapters.run_ir_sweep_result(ir_target, min(2, int(eff_nstep)), w_params, **wk)
            except Exception as gpu_exc:
                if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(gpu_exc):
                    eff_device = "cpu"
                    ir_call_kw["device"] = "cpu"
                else:
                    raise
            warmup_seconds = time.perf_counter() - tw0
        try:
            res_ir = _ir_adapters.run_ir_sweep_result(
                ir_target, eff_nstep, param_map, **ir_call_kw,
            )
        except ValueError as e:
            if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(e):
                ir_call_kw["device"] = "cpu"
                res_ir = _ir_adapters.run_ir_sweep_result(
                    ir_target, eff_nstep, param_map, **ir_call_kw,
                )
            else:
                _raise_sweep_param_hint(e, network_set)
        except RuntimeError as e:
            if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(e):
                ir_call_kw["device"] = "cpu"
                res_ir = _ir_adapters.run_ir_sweep_result(
                    ir_target, eff_nstep, param_map, **ir_call_kw,
                )
            else:
                raise
        if grid_shape is not None and hasattr(res_ir, "grid_shape"):
            res_ir.grid_shape = grid_shape
            res_ir.grid_axes = grid_axes
        if isinstance(res_ir, SweepResult):
            res_ir.warmup_seconds = float(warmup_seconds)
            res_ir.shared_noise = bool(shared_noise)
            if eff_noise_seeds is not None:
                res_ir.row_seeds = np.asarray(eff_noise_seeds, dtype=np.uint64)
            elif seed is not None and (bool(shared_noise) or int(n) == 1):
                res_ir.row_seeds = np.full(int(n), int(seed), dtype=np.uint64)
            else:
                res_ir.row_seeds = None
            _dt_ms = float(min(sn.scheme.dt for sn in network_set.subnets))
            _trim_sweep_burn_in(
                res_ir,
                burn_in_steps=burn_in_steps,
                burn_in_ms=burn_in_ms,
                dt_ms=_dt_ms,
                features_burn_in_ms=_extract_feature_burn_in_ms(feature_params),
            )
            _validate_and_attach_labels(res_ir, labels)
            _apply_post_checks(res_ir, check_bounds=check_bounds, stop_conditions=stop_conditions)
        return res_ir

    eff_monitor = "tavg" if monitor is None else monitor
    sweep_kwargs = dict(
        nstep=eff_nstep,
        progress=progress,
        width=width,
        n_workers=workers,
        monitor=eff_monitor,
        monitor_period=monitor_period,
        bold_period=bold_period,
        chunk_size=chunk_size,
        initial_states=initial_states,
        shared_noise=bool(shared_noise),
        retain_traces=bool(retain_traces),
    )
    if node_indices is not None:
        sweep_kwargs["node_indices"] = node_indices
    if bw is not None:
        sweep_kwargs["bw"] = bw
    if features is not None:
        sweep_kwargs["features"] = features
    if feature_params is not None:
        sweep_kwargs["feature_params"] = feature_params
    if eff_rng_mode is not None:
        sweep_kwargs["rng_mode"] = eff_rng_mode
    if seed is not None:
        sweep_kwargs["seed"] = int(seed)
    if eff_noise_seeds is not None:
        sweep_kwargs["noise_seeds"] = eff_noise_seeds
    if not param_map and eff_n_sweep_override is not None:
        sweep_kwargs["n_sweep"] = int(eff_n_sweep_override)
    is_auto_dev = device is not None and str(device).strip().lower() == "auto"
    eff_device = _auto_select_sweep_device(device)
    if eff_device is not None:
        sweep_kwargs["device"] = eff_device
    any_stoch_sn = any(
        getattr(getattr(sn, "scheme", None), "noise", None) is not None
        for sn in getattr(network_set, "subnets", ())
    )
    if eff_rng_mode is None and _is_gpu_device_id(eff_device) and any_stoch_sn:
        sweep_kwargs["rng_mode"] = "philox"

    warmup_seconds = 0.0
    if warmup:
        tw0 = time.perf_counter()
        wk = dict(sweep_kwargs)
        wk["nstep"] = min(2, int(eff_nstep))
        wk["progress"] = False
        wk["n_sweep"] = 1 if not param_map else None
        wk["noise_seeds"] = eff_noise_seeds[:1] if eff_noise_seeds is not None else None
        wk["initial_states"] = _slice_warmup_ics(initial_states)
        w_params = {k: v[:1] for k, v in param_map.items()}
        try:
            CppBackend().sweep(network_set, w_params, **wk)
        except Exception as gpu_exc:
            if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(gpu_exc):
                eff_device = "cpu"
                sweep_kwargs["device"] = "cpu"
                if eff_rng_mode is None:
                    sweep_kwargs.pop("rng_mode", None)
            else:
                raise
        warmup_seconds = time.perf_counter() - tw0

    try:
        res_ms = CppBackend().sweep(
            network_set, param_map, **sweep_kwargs,
        )
    except ValueError as e:
        if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(e):
            sweep_kwargs["device"] = "cpu"
            if eff_rng_mode is None:
                sweep_kwargs.pop("rng_mode", None)
            res_ms = CppBackend().sweep(network_set, param_map, **sweep_kwargs)
        else:
            _raise_sweep_param_hint(e, network_set)
    except RuntimeError as e:
        if is_auto_dev and eff_device != "cpu" and _is_gpu_unsupported_error(e):
            sweep_kwargs["device"] = "cpu"
            if eff_rng_mode is None:
                sweep_kwargs.pop("rng_mode", None)
            res_ms = CppBackend().sweep(network_set, param_map, **sweep_kwargs)
        else:
            raise
    if grid_shape is not None and hasattr(res_ms, "grid_shape"):
        res_ms.grid_shape = grid_shape
        res_ms.grid_axes = grid_axes
    if isinstance(res_ms, SweepResult):
        res_ms.warmup_seconds = float(warmup_seconds)
        res_ms.shared_noise = bool(shared_noise)
        n_sw_ms = int(getattr(res_ms, "n_sweep", len(res_ms.sweep_values)))
        if eff_noise_seeds is not None:
            res_ms.row_seeds = np.asarray(eff_noise_seeds, dtype=np.uint64)
        elif seed is not None and (bool(shared_noise) or n_sw_ms == 1):
            res_ms.row_seeds = np.full(n_sw_ms, int(seed), dtype=np.uint64)
        else:
            res_ms.row_seeds = None
        _dt_ms = float(min(sn.scheme.dt for sn in network_set.subnets))
        _trim_sweep_burn_in(
            res_ms,
            burn_in_steps=burn_in_steps,
            burn_in_ms=burn_in_ms,
            dt_ms=_dt_ms,
            features_burn_in_ms=_extract_feature_burn_in_ms(feature_params),
        )
        _validate_and_attach_labels(res_ms, labels)
        _apply_post_checks(res_ms, check_bounds=check_bounds, stop_conditions=stop_conditions)
    return res_ms


@dataclasses.dataclass
class PairedSweepResult:
    """Result container for :func:`paired_sweep` CRN ``stim`` vs ``sham`` runs."""

    stim: Any
    sham: Any
    delta: Any
    times: np.ndarray
    seeds: np.ndarray
    sweep_result: SweepResult


def _build_paired_param_array(sham_val, stim_val, n_pairs: int) -> np.ndarray:
    sh = np.asarray(sham_val, dtype=np.float32)
    st = np.asarray(stim_val, dtype=np.float32)
    if sh.ndim == 0 and st.ndim == 0:
        return np.tile(np.array([float(sh), float(st)], dtype=np.float32), n_pairs)
    if sh.ndim == 1 and st.ndim == 1 and sh.shape == st.shape:
        pair = np.stack([sh, st], axis=0)
        return np.tile(pair, (n_pairs, 1))
    if sh.ndim == 2 and st.ndim == 2 and sh.shape == st.shape and sh.shape[0] == n_pairs:
        out = np.empty((2 * n_pairs, sh.shape[1]), dtype=np.float32)
        out[0::2] = sh
        out[1::2] = st
        return out
    raise ValueError(f"Incompatible paired parameter shapes: sham={sh.shape}, stim={st.shape}, n_pairs={n_pairs}.")


def _build_paired_params(stim_params, sham_params, n_pairs: int) -> dict:
    st_map = dict(stim_params or {})
    sh_map = dict(sham_params or {})
    keys = list(dict.fromkeys([*st_map.keys(), *sh_map.keys()]))
    out = {}
    for k in keys:
        has_st, has_sh = k in st_map, k in sh_map
        if has_st and has_sh:
            out[k] = _build_paired_param_array(sh_map[k], st_map[k], n_pairs)
        elif has_st and k.endswith(".scale") and (".stim." in k or k.startswith("stim.")):
            out[k] = _build_paired_param_array(0.0, st_map[k], n_pairs)
        else:
            raise ValueError(
                f"paired_sweep() requires both stim_params and sham_params for {k!r} "
                "(only stim.*.scale keys default sham to 0.0)."
            )
    return out


def _pair_single_ic(sh, st, n_pairs: int):
    if sh is None and st is None:
        return None
    sh_a = np.asarray(sh, dtype=np.float32)
    st_a = np.asarray(st, dtype=np.float32)
    if sh_a.shape != st_a.shape:
        raise ValueError(f"Mismatched IC shapes: sham={sh_a.shape}, stim={st_a.shape}.")
    if sh_a.ndim == 4:
        if sh_a.shape[0] != n_pairs:
            raise ValueError(
                f"4-D sham_ic/stim_ic batch size ({sh_a.shape[0]}) must match number of pairs ({n_pairs})."
            )
        out = np.empty((2 * n_pairs, *sh_a.shape[1:]), dtype=np.float32)
        out[0::2] = sh_a
        out[1::2] = st_a
        return out
    return np.tile(np.stack([sh_a, st_a], axis=0), (n_pairs, 1, 1, 1))


def _build_paired_ics(target, sham_ic, stim_ic, n_pairs: int):
    if sham_ic is None and stim_ic is None:
        return None
    if sham_ic is None or stim_ic is None:
        raise ValueError("paired_sweep() requires both sham_ic and stim_ic when perturbing initial states.")
    n_sn = _target_subnet_count(target)
    sh_list = [sham_ic] if (isinstance(sham_ic, np.ndarray) and n_sn == 1) else list(sham_ic)
    st_list = [stim_ic] if (isinstance(stim_ic, np.ndarray) and n_sn == 1) else list(stim_ic)
    if len(sh_list) != n_sn or len(st_list) != n_sn:
        raise ValueError(f"sham_ic/stim_ic must each have length {n_sn} (one entry per subnetwork).")
    return [_pair_single_ic(sh, st, n_pairs) for sh, st in zip(sh_list, st_list)]


def _split_paired_traces(res: SweepResult, contrast):
    if res.merged_tavg is not None:
        base = np.asarray(res.merged_tavg)
        sham, stim = base[0::2], base[1::2]
        delta = contrast(stim, sham) if contrast is not None else (stim - sham)
        return stim, sham, delta
    if len(res.tavg) == 1:
        base = np.asarray(next(iter(res.tavg.values())))
        sham, stim = base[0::2], base[1::2]
        delta = contrast(stim, sham) if contrast is not None else (stim - sham)
        return stim, sham, delta
    sham = {k: np.asarray(v)[0::2] for k, v in res.tavg.items()}
    stim = {k: np.asarray(v)[1::2] for k, v in res.tavg.items()}
    delta = {k: (contrast(stim[k], sham[k]) if contrast is not None else (stim[k] - sham[k])) for k in stim}
    return stim, sham, delta


def paired_sweep(
    target,
    *,
    simulation_length: Optional[float] = None,
    nstep: Optional[int] = None,
    stim_params: Optional[Mapping[str, Any]] = None,
    sham_params: Optional[Mapping[str, Any]] = None,
    stim_ic=None,
    sham_ic=None,
    seeds: Optional[Sequence[int]] = None,
    n_seeds: Optional[int] = None,
    seed: Optional[int] = 42,
    contrast: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    **sweep_kwargs,
) -> PairedSweepResult:
    """Run paired ``[sham, stim]`` counterfactual sweeps with matched CRN noise."""
    eff_seeds, has_seed_axis = _resolve_seed_axis(seeds, n_seeds, seed, None)
    if not has_seed_axis:
        eff_seeds = np.array(
            [42 if seed is None else _validate_uint64_seed(seed, "seed")],
            dtype=np.uint64,
        )
    n_pairs = int(eff_seeds.size)
    row_seeds = np.repeat(eff_seeds, 2).tolist()
    user_ics = sweep_kwargs.pop("initial_states", None)
    if user_ics is not None and (sham_ic is not None or stim_ic is not None):
        raise ValueError(
            "paired_sweep() received both initial_states and sham_ic/stim_ic; pass only one."
        )
    paired_params = _build_paired_params(stim_params, sham_params, n_pairs)
    paired_ics = _build_paired_ics(target, sham_ic, stim_ic, n_pairs)
    eff_ics = paired_ics if paired_ics is not None else user_ics
    if not paired_params and paired_ics is None:
        raise ValueError("paired_sweep() requires stim_params=/sham_params= and/or stim_ic=/sham_ic=.")
    res = sweep(
        target,
        nstep=nstep,
        simulation_length=simulation_length,
        params=paired_params or None,
        initial_states=eff_ics,
        noise_seeds=row_seeds,
        shared_noise=True,
        **sweep_kwargs,
    )
    stim, sham, delta = _split_paired_traces(res, contrast)
    times = np.asarray(res.times, dtype=np.float64) if res.times is not None else np.zeros(0, dtype=np.float64)
    return PairedSweepResult(stim=stim, sham=sham, delta=delta, times=times, seeds=eff_seeds, sweep_result=res)
