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

import difflib
import os
import platform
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
    "available_sweep_params",
    "list_sweep_params",
    "default_width",
    "default_gpu_device",
    "SweepResult",
]

_VALID_WIDTHS = (1, 4, 8, 16)
_GPU_WARNED_ONCE = False

_KNOWN_CONTROL_KWARGS = frozenset({
    "progress", "width", "workers", "n_workers", "monitor", "monitors",
    "monitor_period", "monitor_period_ms", "burn_in_steps", "burn_in_ms",
    "warmup", "bold_period", "chunk_size", "initial_states", "node_indices",
    "features", "grid", "bw", "rng_mode", "seed", "seeds", "n_seeds",
    "noise_seeds", "shared_noise", "retain_traces", "n_steps",
    "simulation_length", "feature_params", "device", "params",
    "derived", "check_bounds", "stop_conditions",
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
    opts = available_sweep_params(target, monitors=monitors)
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


def _resolve_seed_axis(seeds, n_seeds, seed, noise_seeds):
    """Validate and materialize ``seeds=`` / ``n_seeds=`` replicate axis."""
    if seeds is not None and n_seeds is not None:
        raise ValueError("Pass at most one of 'seeds=' or 'n_seeds='.")
    if (seeds is not None or n_seeds is not None) and noise_seeds is not None:
        raise ValueError("'seeds='/'n_seeds=' cannot be combined with 'noise_seeds='.")
    if seeds is not None:
        arr = np.asarray(list(seeds), dtype=np.int64).ravel()
        if arr.size == 0:
            raise ValueError("'seeds=' must be non-empty.")
        return arr, True
    if n_seeds is not None:
        count = int(n_seeds)
        if count <= 0:
            raise ValueError(f"'n_seeds=' must be positive, got {count}.")
        base = 0 if seed is None else int(seed)
        return np.arange(base, base + count, dtype=np.int64), True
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
    return new_map, eff_n_sweep, row_seeds, (n_param_rows, n_s), {"seed": eff_seeds.copy()}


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


def _project_sweep_traces(res: SweepResult, proj_mons: list, dt_ms: float) -> None:
    if not proj_mons or res.merged_tavg is None:
        return
    from tvb.simulator.monitors import EEG, MEG, iEEG

    traces = np.asarray(res.merged_tavg, dtype=np.float32)  # (S, T, V, N, M)
    if traces.ndim < 4:
        return
    res.projection_traces = {}
    for mon in proj_mons:
        gain = getattr(mon, "_gain", None)
        if gain is None and getattr(mon, "projection", None) is not None:
            gain = getattr(mon.projection, "gain", None)
        if gain is None:
            continue
        gain_arr = np.asarray(gain, dtype=np.float32)
        if gain_arr.ndim != 2 or gain_arr.shape[1] != traces.shape[3]:
            continue
        # (S, T, V, N, M) -> (S, T, V, sensors, M)
        proj = np.einsum("cn,stvnm->stvcm", gain_arr, traces, optimize=True)
        key = type(mon).__name__.lower()
        res.projection_traces[key] = proj
        if isinstance(mon, EEG):
            res.eeg = proj
        elif isinstance(mon, MEG):
            res.meg = proj
        elif isinstance(mon, iEEG):
            res.seeg = proj


def _trim_sweep_burn_in(res: SweepResult, *, burn_in_steps: int, burn_in_ms: Optional[float], dt_ms: float) -> None:
    eff_ms = float(burn_in_ms) if burn_in_ms is not None else float(burn_in_steps) * float(dt_ms)
    if eff_ms <= 0.0 or res.times is None or res.times.size == 0:
        return
    keep = np.asarray(res.times, dtype=np.float64) >= (float(res.times[0]) + eff_ms - 1e-9)
    if not np.any(keep) or np.all(keep):
        return
    res.times = res.times[keep]
    if res.merged_tavg is not None and res.merged_tavg.shape[1] == keep.size:
        res.merged_tavg = res.merged_tavg[:, keep, ...]
    if isinstance(res.tavg, dict):
        for k, v in list(res.tavg.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == keep.size:
                res.tavg[k] = v[:, keep, ...]
    if isinstance(getattr(res, "bold", None), dict):
        for k, v in list(res.bold.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == keep.size:
                res.bold[k] = v[:, keep, ...]
    if getattr(res, "projection_traces", None):
        for k, v in list(res.projection_traces.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == keep.size:
                res.projection_traces[k] = v[:, keep, ...]
        for attr in ("eeg", "meg", "seeg"):
            v = getattr(res, attr, None)
            if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[1] == keep.size:
                setattr(res, attr, v[:, keep, ...])
    mon_outs = getattr(res, "monitor_outputs", None)
    if mon_outs:
        trimmed_mons = []
        for entry in mon_outs:
            if isinstance(entry, (tuple, list)) and len(entry) == 2:
                tm, dm = entry
                t_arr = np.asarray(tm)
                d_arr = np.asarray(dm)
                if t_arr.ndim == 1 and t_arr.shape[0] == keep.size and d_arr.ndim >= 2 and d_arr.shape[1] == keep.size:
                    trimmed_mons.append((t_arr[keep], d_arr[:, keep, ...]))
                    continue
            trimmed_mons.append(entry)
        res.monitor_outputs = trimmed_mons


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

    eff_monitors, proj_mons = _split_projection_monitors(monitors)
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
    elif not eff_monitors and proj_mons:
        from tvb.simulator import monitors as tvb_mon

        eff_monitors = [tvb_mon.TemporalAverage(period=max(dt_cl, monitor_period * dt_cl))]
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
            wk["n_steps"] = 2 if nstep is None else None
            wk["simulation_length"] = None
            wk["param_grid"] = {k: v[:1] for k, v in param_map.items()}
            wk["n_sweep"] = 1 if not param_map else None
            wk["row_seeds"] = noise_seeds[:1] if noise_seeds is not None else None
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
    mon_outputs = list(getattr(ir_res, "monitor_outputs", ()) or ())
    if mon_outputs and bool(retain_traces):
        t0_arr, d0_arr = mon_outputs[0]
        times = np.asarray(t0_arr, dtype=np.float64)
        d0 = np.asarray(d0_arr, dtype=np.float32)
        tavg = {"classic": d0}
        merged_tavg = d0
    else:
        times = np.zeros(0, dtype=np.float64)
        tavg = {}
        merged_tavg = None
    raw_feats = dict(ir_res.features) if getattr(ir_res, "features", None) else None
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
    )
    res.monitor_outputs = mon_outputs
    res.n_sweep = int(getattr(ir_res, "n_sweep", sweep_values.shape[0]))
    if proj_mons and bool(retain_traces):
        _project_sweep_traces(res, proj_mons, dt_cl)
    _trim_sweep_burn_in(res, burn_in_steps=burn_in_steps, burn_in_ms=burn_in_ms, dt_ms=dt_cl)
    return res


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
    param_map, grid_shape, grid_axes = _resolve_sweep_param_grid(
        merged_sweeps, grid=grid, allow_empty=has_seed_axis
    )
    eff_noise_seeds = noise_seeds
    eff_n_sweep_override: Optional[int] = None
    if has_seed_axis:
        param_map, eff_n_sweep_override, eff_noise_seeds, grid_shape, grid_axes = (
            _cross_params_with_seeds(param_map, grid_shape, grid_axes, eff_seeds, grid=grid)
        )
    if derived is not None:
        n_rows_for_derived = (
            eff_n_sweep_override
            if eff_n_sweep_override is not None
            else (len(next(iter(param_map.values()))) if param_map else 0)
        )
        param_map = _apply_derived_params(param_map, n_rows_for_derived, derived)

    if monitor_period_ms is not None:
        if _is_classic_simulator(network_set):
            _dt_ref = float(network_set.integrator.dt)
        elif _is_mosaic_simulator(network_set):
            _dt_ref = float(min(sn.scheme.dt for sn in network_set.nets.subnets))
        else:
            _dt_ref = float(min(sn.scheme.dt for sn in network_set.subnets))
        monitor_period = max(1, int(round(float(monitor_period_ms) / _dt_ref)))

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

        eff_monitors = None
        sn_mons = None
        if monitors is not None:
            if monitor is not None or bold_period is not None or bw is not None or chunk_size is not None:
                raise ValueError(
                    "monitors= cannot be combined with monitor=, bold_period=, bw=, or chunk_size=."
                )
            eff_monitors = (
                list(monitors)
                if hasattr(monitors, "__iter__") and not isinstance(monitors, (str, bytes))
                else [monitors]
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
            _dt_ms = float(min(sn.scheme.dt for sn in network_set.subnets))
            _trim_sweep_burn_in(res_ir, burn_in_steps=burn_in_steps, burn_in_ms=burn_in_ms, dt_ms=_dt_ms)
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
        w_params = {k: v[:1] for k, v in param_map.items()}
        try:
            CppBackend().sweep(network_set, w_params, **wk)
        except Exception:
            if is_auto_dev and eff_device != "cpu":
                eff_device = "cpu"
                sweep_kwargs["device"] = "cpu"
                if eff_rng_mode is None:
                    sweep_kwargs.pop("rng_mode", None)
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
        _dt_ms = float(min(sn.scheme.dt for sn in network_set.subnets))
        _trim_sweep_burn_in(res_ms, burn_in_steps=burn_in_steps, burn_in_ms=burn_in_ms, dt_ms=_dt_ms)
        _apply_post_checks(res_ms, check_bounds=check_bounds, stop_conditions=stop_conditions)
    return res_ms
