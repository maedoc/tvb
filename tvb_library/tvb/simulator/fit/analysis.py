# -*- coding: utf-8 -*-
"""Exploration, stability, adiabatic scan, and identifiability tools for ``tvb.simulator.fit``.

Provides non-JAX compiled-C++ equivalents of the workflow analysis utilities in
Pille et al. (2026), *Communications AI & Computing* 1:28 (DOI: 10.1038/s44488-026-00026-8):

- :func:`sample_parameter_space`: Cartesian grid, random, Sobol QMC, and LHS sampling.
- :func:`maximum_lyapunov_exponent`: Benettin two-trajectory rescaling algorithm (Eq. 15).
- :func:`adiabatic_scan`: Two-way state-carrying network bifurcation sweep.
- :func:`analyze_identifiability`: Local loss-Hessian eigenspectrum via reverse-mode gradients.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from tvb.simulator import monitors
from tvb.simulator.mosaic import NetworkSet, Simulator


def _map_unit_axis(u: np.ndarray, lo: float, hi: float, use_log: bool) -> np.ndarray:
    if use_log:
        if lo <= 0.0 or hi <= 0.0:
            raise ValueError(f"log_scale bounds must be strictly positive, got ({lo}, {hi})")
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    return lo + u * (hi - lo)


def sample_parameter_space(
    bounds: Mapping[str, Tuple[float, float]],
    n_samples: int,
    *,
    mode: str = "sobol",
    seed: int = 42,
    log_scale: Sequence[str] = (),
) -> Dict[str, np.ndarray]:
    """Sample parameter dictionaries for ``tvb.simulator.backend.sweep``.

    Args:
        bounds: Mapping ``param_path -> (low, high)``.
        n_samples: Points per axis when ``mode='grid'``, or total points otherwise.
        mode: One of ``'grid'``, ``'random'``, ``'sobol'``, or ``'lhs'``.
        seed: Random seed for reproducible scrambled sampling.
        log_scale: Parameter names to sample uniformly in log space.
    """
    names = list(bounds.keys())
    if not names:
        raise ValueError("bounds must not be empty")
    n_pts = int(n_samples)
    if n_pts < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    log_set = set(log_scale)
    mode_l = str(mode).lower()

    if mode_l == "grid":
        out: Dict[str, np.ndarray] = {}
        u_lin = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        for name in names:
            lo, hi = bounds[name]
            out[name] = _map_unit_axis(u_lin, float(lo), float(hi), name in log_set)
        return out

    dim = len(names)
    if mode_l == "random":
        u_mat = np.random.default_rng(seed).uniform(0.0, 1.0, size=(n_pts, dim))
    elif mode_l == "sobol":
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        u_mat = sampler.random(n=n_pts)
    elif mode_l == "lhs":
        sampler = qmc.LatinHypercube(d=dim, seed=seed)
        u_mat = sampler.random(n=n_pts)
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'grid', 'random', 'sobol', or 'lhs'")

    return {
        name: _map_unit_axis(u_mat[:, j], float(bounds[name][0]), float(bounds[name][1]), name in log_set)
        for j, name in enumerate(names)
    }


@dataclass
class LyapunovResult:
    """Result from Benettin's two-trajectory maximum Lyapunov exponent estimate."""

    lambda_max_per_ms: float
    lambda_max_per_s: float
    local_exponents_per_ms: np.ndarray
    segment_times_ms: np.ndarray


def _clone_fresh_nets(
    net_builder: Callable[[], NetworkSet],
    mon_period: float,
) -> NetworkSet:
    nets = net_builder()
    for sn in nets.subnets:
        sn.monitors = []
        sn.add_monitor(monitors.Raw() if mon_period <= 0.0 else monitors.TemporalAverage(period=mon_period))
    nets.configure()
    return nets


def _try_compile_ir_runner(
    nets: NetworkSet,
    *,
    subnet_monitors: Optional[Dict[str, list]] = None,
) -> Optional[Tuple[Any, Any, Any, List[bool], float]]:
    """Compile *nets* once into ``(runner, cnet, mplan, has_delay, dt0)`` if C++ IR is available."""
    try:
        from tvb.simulator.backend.cpp import _cpp, _ir_lowering_network as ir_low

        if subnet_monitors:
            net_spec, mon_specs = ir_low.lower_mosaic_network(nets, subnet_monitors=subnet_monitors)
            cnet = _cpp.ir.compile_network(net_spec)
            mplan = _cpp.ir.plan_monitors(cnet, mon_specs)
            runner = _cpp.ir.IrRunner(cnet, mplan)
        else:
            net_spec, _ = ir_low.lower_mosaic_network(nets)
            cnet = _cpp.ir.compile_network(net_spec)
            mplan = None
            runner = _cpp.ir.IrRunner(cnet)
    except Exception:
        return None
    n_sn = len(cnet.subnets)
    has_delay = [False] * n_sn
    for si, sn_ir in enumerate(cnet.subnets):
        if len(sn_ir.hist_cvars) == 0 or int(sn_ir.H_cap) <= 1:
            continue
        for proj in cnet.projections:
            if int(proj.src_subnet) == si and np.any(np.asarray(proj.idelays) > 0):
                has_delay[si] = True
                break
    dt0 = min(float(sn_ir.dt) for sn_ir in cnet.subnets)
    if not np.isfinite(dt0) or dt0 <= 0.0:
        return None
    return runner, cnet, mplan, has_delay, dt0


def _capture_ir_state(
    runner: Any,
    cnet: Any,
    has_delay: Sequence[bool],
) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], int, int]:
    """Capture raw states and (when delayed) circular delay histories from *runner*."""
    states: List[np.ndarray] = []
    hists: List[Optional[np.ndarray]] = []
    for si, sn_ir in enumerate(cnet.subnets):
        states.append(np.ascontiguousarray(runner.state(si), dtype=np.float32).copy())
        if has_delay[si]:
            hists.append(
                np.ascontiguousarray(
                    runner.export_classic_history(si, int(sn_ir.H_cap)), dtype=np.float32
                ).copy()
            )
        else:
            hists.append(None)
    return states, hists, int(runner.t_abs), int(runner.stim_step)


def _load_ir_state(
    runner: Any,
    has_delay: Sequence[bool],
    states: Optional[Sequence[np.ndarray]],
    hists: Optional[Sequence[Optional[np.ndarray]]],
    abs_step: int,
    stim_step: int,
) -> None:
    """Reset *runner* and load raw states plus (when provided) circular delay histories."""
    runner.reset()
    if states is None:
        return
    for si, s_arr in enumerate(states):
        s_f32 = np.ascontiguousarray(s_arr, dtype=np.float32)
        h_arr = hists[si] if (hists is not None and si < len(hists)) else None
        if has_delay[si] and h_arr is not None:
            runner.set_initial_history(
                si,
                np.ascontiguousarray(h_arr, dtype=np.float32),
                s_f32,
                abs_step=int(abs_step),
                stim_step_init=int(stim_step),
                hist_is_cvars_only=True,
                classic_circular=True,
            )
        else:
            runner.set_initial_state(si, s_f32)


def _flatten_dde_state(
    states: Sequence[np.ndarray],
    hists: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    parts = [np.asarray(s, dtype=np.float64).ravel() for s in states]
    if hists is not None:
        for h in hists:
            if h is not None:
                parts.append(np.asarray(h, dtype=np.float64).ravel())
    return np.concatenate(parts)


def _unflatten_dde_state(
    vec: np.ndarray,
    state_template: Sequence[np.ndarray],
    hist_template: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]]]:
    states_out: List[np.ndarray] = []
    cursor = 0
    for arr in state_template:
        sz = arr.size
        states_out.append(vec[cursor : cursor + sz].reshape(arr.shape).astype(np.float32))
        cursor += sz
    if hist_template is None:
        return states_out, None
    hists_out: List[Optional[np.ndarray]] = []
    for h_arr in hist_template:
        if h_arr is None:
            hists_out.append(None)
        else:
            sz = h_arr.size
            hists_out.append(vec[cursor : cursor + sz].reshape(h_arr.shape).astype(np.float32))
            cursor += sz
    return states_out, hists_out


def _prepare_f32_dde_perturbation(
    f1: np.ndarray,
    direction: np.ndarray,
    d0: float,
    state_template: Sequence[np.ndarray],
    hist_template: Optional[Sequence[Optional[np.ndarray]]],
    warned: List[bool],
) -> Tuple[List[np.ndarray], Optional[List[Optional[np.ndarray]]], float]:
    """Construct float32-quantized perturbed DDE state ``(states, hists)`` and realized L2 norm."""
    f1_scale = max(1.0, float(np.max(np.abs(f1)))) if f1.size else 1.0
    d_min = 10.0 * float(np.finfo(np.float32).eps) * f1_scale
    d_target = float(d0)
    if not np.isfinite(d_target) or d_target <= 0.0:
        raise ValueError(
            f"maximum_lyapunov_exponent: d0 must be finite and > 0, got {d0!r}"
        )
    if d_target < d_min:
        if not warned[0]:
            warnings.warn(
                f"maximum_lyapunov_exponent: d0={d0:.3e} is below float32 resolution floor "
                f"{d_min:.3e} at state magnitude {f1_scale:.3e}; scaling perturbation to {d_min:.3e}.",
                UserWarning,
                stacklevel=3,
            )
            warned[0] = True
        d_target = d_min
    s1_q, h1_q = _unflatten_dde_state(f1, state_template, hist_template)
    f1_q = _flatten_dde_state(s1_q, h1_q)
    s2, h2 = _unflatten_dde_state(f1_q + d_target * direction, state_template, hist_template)
    d0_eff = float(np.linalg.norm(_flatten_dde_state(s2, h2) - f1_q))
    for _ in range(16):
        if d0_eff > 0.0 and np.isfinite(d0_eff):
            break
        d_target *= 2.0
        s2, h2 = _unflatten_dde_state(f1_q + d_target * direction, state_template, hist_template)
        d0_eff = float(np.linalg.norm(_flatten_dde_state(s2, h2) - f1_q))
    if not np.isfinite(d0_eff) or d0_eff <= 0.0:
        raise ValueError(
            f"maximum_lyapunov_exponent: failed to construct finite positive perturbation "
            f"from d0={d0!r} (got d0_eff={d0_eff!r})"
        )
    return s2, h2, d0_eff


def _run_segment_final_state(
    nets: NetworkSet,
    duration_ms: float,
    ic_list: Optional[List[np.ndarray]],
    *,
    sim: Optional[Simulator] = None,
) -> List[np.ndarray]:
    if sim is None:
        sim = Simulator(nets=nets, simulation_length=duration_ms)
        sim.configure()
    else:
        sim.simulation_length = float(duration_ms)
    if ic_list is not None:
        sim.run(initial_conditions=ic_list)
    else:
        sim.run()
    raw_states = getattr(sim, "_last_state", None)
    if raw_states is not None and len(raw_states) == len(nets.subnets):
        return [np.ascontiguousarray(s, dtype=np.float32).copy() for s in raw_states]
    finals: List[np.ndarray] = []
    for sn in nets.subnets:
        _, y = sn.recorded[0]
        # Shape (T, n_svar, n_nodes, n_modes) -> last state (n_svar, n_nodes, n_modes)
        finals.append(np.ascontiguousarray(y[-1], dtype=np.float32))
    return finals


def _flatten_states(states: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in states])


def _unflatten_states(vec: np.ndarray, template: Sequence[np.ndarray]) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    cursor = 0
    for arr in template:
        sz = arr.size
        out.append(vec[cursor : cursor + sz].reshape(arr.shape).astype(np.float32))
        cursor += sz
    return out


def _ensure_all_sv_recorded(net_builder: Callable[[], NetworkSet]) -> Callable[[], NetworkSet]:
    """Wrap *net_builder* so every subnet exposes all state variables for Benettin state carry."""
    def _wrapped() -> NetworkSet:
        nets = net_builder()
        for sn in nets.subnets:
            sv = list(sn.model.state_variables)
            sn.model.variables_of_interest = sv
            sn.model.configure()
            sn.monitors = []
            sn.add_monitor(monitors.Raw(variables_of_interest=np.arange(len(sv), dtype=np.int32)))
        nets.configure()
        return nets
    return _wrapped


def _prepare_f32_perturbation(
    f1: np.ndarray,
    direction: np.ndarray,
    d0: float,
    template: Sequence[np.ndarray],
    warned: List[bool],
) -> Tuple[List[np.ndarray], float]:
    """Construct float32-quantized perturbed state and return its realized L2 norm."""
    f1_scale = max(1.0, float(np.max(np.abs(f1)))) if f1.size else 1.0
    d_min = 10.0 * float(np.finfo(np.float32).eps) * f1_scale
    d_target = float(d0)
    if not np.isfinite(d_target) or d_target <= 0.0:
        raise ValueError(
            f"maximum_lyapunov_exponent: d0 must be finite and > 0, got {d0!r}"
        )
    if d_target < d_min:
        if not warned[0]:
            warnings.warn(
                f"maximum_lyapunov_exponent: d0={d0:.3e} is below float32 resolution floor "
                f"{d_min:.3e} at state magnitude {f1_scale:.3e}; scaling perturbation to {d_min:.3e}.",
                UserWarning,
                stacklevel=3,
            )
            warned[0] = True
        d_target = d_min
    s1_q = _unflatten_states(f1, template)
    f1_q = _flatten_states(s1_q)
    s2 = _unflatten_states(f1_q + d_target * direction, template)
    d0_eff = float(np.linalg.norm(_flatten_states(s2) - f1_q))
    for _ in range(16):
        if d0_eff > 0.0 and np.isfinite(d0_eff):
            break
        d_target *= 2.0
        s2 = _unflatten_states(f1_q + d_target * direction, template)
        d0_eff = float(np.linalg.norm(_flatten_states(s2) - f1_q))
    if not np.isfinite(d0_eff) or d0_eff <= 0.0:
        raise ValueError(
            f"maximum_lyapunov_exponent: failed to construct finite positive perturbation "
            f"from d0={d0!r} (got d0_eff={d0_eff!r})"
        )
    return s2, d0_eff


def maximum_lyapunov_exponent(
    net_builder: Callable[[], NetworkSet],
    *,
    segment_ms: float = 200.0,
    n_rescales: int = 12,
    warmup_ms: float = 400.0,
    d0: float = 1e-5,
    seed: int = 42,
    initial_states: Optional[Sequence[np.ndarray]] = None,
) -> LyapunovResult:
    """Estimate maximum Lyapunov exponent via Benettin's two-trajectory rescaling (Eq. 15).

    Args:
        net_builder: Zero-argument callable returning a fresh ``NetworkSet``.
        segment_ms: Integration duration ``T`` (ms) between rescalings.
        n_rescales: Number of rescaling intervals ``N_lambda``.
        warmup_ms: Settling simulation duration (ms) before perturbation.
        d0: Initial Euclidean perturbation norm ``epsilon_0``.
        seed: Random seed for perturbation direction.
        initial_states: Optional starting states per subnetwork.
    """
    ic_cur = [np.asarray(x, dtype=np.float32) for x in initial_states] if initial_states is not None else None
    nets = net_builder()
    ir_bundle = _try_compile_ir_runner(nets)

    if ir_bundle is not None:
        runner, cnet, _mplan, has_delay, dt0 = ir_bundle
        use_delay = any(has_delay)
        if warmup_ms > 0.0:
            w_steps = max(1, int(math.ceil(warmup_ms / dt0)))
            _load_ir_state(runner, has_delay, ic_cur, None, 0, 0)
            runner.run(w_steps)
            s1, h1, t_cur, stim_cur = _capture_ir_state(runner, cnet, has_delay)
        elif ic_cur is None:
            w_steps = max(1, int(math.ceil(max(segment_ms * 0.25, 10.0) / dt0)))
            _load_ir_state(runner, has_delay, None, None, 0, 0)
            runner.run(w_steps)
            s1, h1, t_cur, stim_cur = _capture_ir_state(runner, cnet, has_delay)
        else:
            _load_ir_state(runner, has_delay, ic_cur, None, 0, 0)
            s1, h1, t_cur, stim_cur = _capture_ir_state(runner, cnet, has_delay)
        h_arg: Optional[List[Optional[np.ndarray]]] = h1 if use_delay else None

        v1 = _flatten_dde_state(s1, h_arg)
        rng = np.random.default_rng(seed)
        direction = rng.normal(size=v1.size)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        warned = [False]
        s1, h_arg = _unflatten_dde_state(v1, s1, h_arg)
        s2, h2, d0_eff = _prepare_f32_dde_perturbation(
            _flatten_dde_state(s1, h_arg), direction, d0, s1, h_arg, warned
        )

        seg_steps = max(1, int(math.ceil(segment_ms / dt0)))
        local_exp = np.full(n_rescales, np.nan, dtype=np.float64)
        seg_times = np.zeros(n_rescales, dtype=np.float64)

        for idx in range(n_rescales):
            _load_ir_state(runner, has_delay, s1, h_arg, t_cur, stim_cur)
            runner.run(seg_steps)
            s1_next, h1_next, t_next, stim_next = _capture_ir_state(runner, cnet, has_delay)

            _load_ir_state(runner, has_delay, s2, h2, t_cur, stim_cur)
            runner.run(seg_steps)
            s2_next, h2_next, _, _ = _capture_ir_state(runner, cnet, has_delay)

            h1_cmp: Optional[List[Optional[np.ndarray]]] = h1_next if use_delay else None
            h2_cmp: Optional[List[Optional[np.ndarray]]] = h2_next if use_delay else None
            f1 = _flatten_dde_state(s1_next, h1_cmp)
            f2 = _flatten_dde_state(s2_next, h2_cmp)
            diff = f2 - f1
            dist = float(np.linalg.norm(diff))
            seg_dt_ms = float(seg_steps) * float(dt0)
            if (
                not np.isfinite(dist)
                or dist <= 0.0
                or not np.isfinite(d0_eff)
                or d0_eff <= 0.0
            ):
                local_exp[idx] = float("nan")
            else:
                local_exp[idx] = float(np.log(dist / d0_eff)) / seg_dt_ms
                direction = diff / dist
            s1, h_arg, t_cur, stim_cur = s1_next, h1_cmp, t_next, stim_next
            s2, h2, d0_eff = _prepare_f32_dde_perturbation(
                f1, direction, d0, s1_next, h1_cmp, warned
            )
            seg_times[idx] = (idx + 1) * seg_dt_ms

        valid = np.isfinite(local_exp)
        lam_ms = float(np.mean(local_exp[valid])) if np.any(valid) else float("nan")
        return LyapunovResult(
            lambda_max_per_ms=lam_ms,
            lambda_max_per_s=lam_ms * 1000.0,
            local_exponents_per_ms=local_exp,
            segment_times_ms=seg_times,
        )

    # Pure-Python / fallback path: reuse the single wrapped NetworkSet & Simulator.
    for sn in nets.subnets:
        sv = list(sn.model.state_variables)
        sn.model.variables_of_interest = sv
        sn.model.configure()
        sn.monitors = []
        sn.add_monitor(monitors.Raw(variables_of_interest=np.arange(len(sv), dtype=np.int32)))
    nets.configure()
    sim_reuse = Simulator(nets=nets, simulation_length=max(segment_ms, 1.0))
    sim_reuse.configure()

    if warmup_ms > 0.0:
        ic_cur = _run_segment_final_state(nets, warmup_ms, ic_cur, sim=sim_reuse)
    elif ic_cur is None:
        ic_cur = _run_segment_final_state(nets, max(segment_ms * 0.25, 10.0), None, sim=sim_reuse)

    v1 = _flatten_states(ic_cur)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=v1.size)
    direction /= max(float(np.linalg.norm(direction)), 1e-12)
    warned = [False]
    s1 = _unflatten_states(v1, ic_cur)
    s2, d0_eff = _prepare_f32_perturbation(_flatten_states(s1), direction, d0, ic_cur, warned)

    local_exp = np.full(n_rescales, np.nan, dtype=np.float64)
    seg_times = np.zeros(n_rescales, dtype=np.float64)

    for idx in range(n_rescales):
        s1_next = _run_segment_final_state(nets, segment_ms, s1, sim=sim_reuse)
        s2_next = _run_segment_final_state(nets, segment_ms, s2, sim=sim_reuse)
        f1 = _flatten_states(s1_next)
        f2 = _flatten_states(s2_next)
        diff = f2 - f1
        dist = float(np.linalg.norm(diff))
        if (
            not np.isfinite(dist)
            or dist <= 0.0
            or not np.isfinite(d0_eff)
            or d0_eff <= 0.0
        ):
            local_exp[idx] = float("nan")
        else:
            local_exp[idx] = float(np.log(dist / d0_eff)) / segment_ms
            direction = diff / dist
        s1 = s1_next
        s2, d0_eff = _prepare_f32_perturbation(f1, direction, d0, s1_next, warned)
        seg_times[idx] = (idx + 1) * segment_ms

    valid = np.isfinite(local_exp)
    lam_ms = float(np.mean(local_exp[valid])) if np.any(valid) else float("nan")
    return LyapunovResult(
        lambda_max_per_ms=lam_ms,
        lambda_max_per_s=lam_ms * 1000.0,
        local_exponents_per_ms=local_exp,
        segment_times_ms=seg_times,
    )


@dataclass
class AdiabaticScanResult:
    """Result from a two-way state-carrying network adiabatic parameter scan."""

    param_values: np.ndarray
    n_up: int
    mean: np.ndarray
    temporal_min: np.ndarray
    temporal_max: np.ndarray
    node_means: np.ndarray


def _attach_full_tavg_monitors(nets: NetworkSet, dt_mon: float) -> List[Tuple[str, ...]]:
    """Record all state variables via TemporalAverage and return original VOI tuples."""
    orig_vois = [tuple(sn.model.variables_of_interest) for sn in nets.subnets]
    for sn in nets.subnets:
        sv = list(sn.model.state_variables)
        sn.model.variables_of_interest = sv
        sn.model.configure()
        sn.monitors = []
        sn.add_monitor(
            monitors.TemporalAverage(
                period=dt_mon,
                variables_of_interest=np.arange(len(sv), dtype=np.int32),
            )
        )
    nets.configure()
    return orig_vois


def _collect_adiabatic_step(
    nets: NetworkSet,
    orig_vois: List[Tuple[str, ...]],
    skip_ms: float,
    voi: int,
    *,
    sim: Optional[Simulator] = None,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Extract next raw integrator states and post-transient observable matrix from a scan step."""
    next_ic: List[np.ndarray] = []
    obs_parts: List[np.ndarray] = []
    raw_states = getattr(sim, "_last_state", None) if sim is not None else None
    for si, (sn, o_vois) in enumerate(zip(nets.subnets, orig_vois)):
        t, y = sn.recorded[0]
        if raw_states is not None and si < len(raw_states):
            next_ic.append(np.ascontiguousarray(raw_states[si], dtype=np.float32).copy())
        else:
            next_ic.append(np.ascontiguousarray(y[-1], dtype=np.float32))
        keep = t >= skip_ms
        if not np.any(keep):
            keep = np.ones(len(t), dtype=bool)
        sv_names = list(sn.model.state_variables)
        v_idx = sv_names.index(o_vois[voi]) if voi < len(o_vois) and o_vois[voi] in sv_names else int(voi)
        obs_parts.append(y[keep, v_idx, :, 0])
    return next_ic, np.concatenate(obs_parts, axis=1)


def adiabatic_scan(
    net_builder: Callable[[float], NetworkSet],
    param_values: Sequence[float],
    *,
    step_ms: float = 800.0,
    skip_ms: float = 400.0,
    dt_mon: float = 2.0,
    bothways: bool = True,
    voi: int = 0,
    initial_states: Optional[Sequence[np.ndarray]] = None,
) -> AdiabaticScanResult:
    """Slowly ramp a scalar parameter across a network, carrying states forward.

    Implements Pille et al. (2026) Methods p. 15 network-level adiabatic scanning
    to reveal bifurcations, oscillation envelopes, and hysteresis between ascending
    and descending branches.
    """
    p_up = np.asarray(param_values, dtype=np.float64).ravel()
    if p_up.size == 0:
        raise ValueError("param_values must not be empty")
    p_seq = np.concatenate([p_up, p_up[::-1]]) if bothways else p_up.copy()
    n_total = p_seq.size

    mean_arr = np.zeros(n_total, dtype=np.float64)
    tmin_arr = np.zeros(n_total, dtype=np.float64)
    tmax_arr = np.zeros(n_total, dtype=np.float64)
    node_means: List[np.ndarray] = []

    ic_cur = [np.asarray(x, dtype=np.float32) for x in initial_states] if initial_states is not None else None
    hist_cur: Optional[List[Optional[np.ndarray]]] = None
    t_abs_cur = 0
    stim_step_cur = 0
    for idx, p_val in enumerate(p_seq):
        nets = net_builder(float(p_val))
        orig_vois = _attach_full_tavg_monitors(nets, dt_mon)
        subnet_mons = {
            sn.name: [rec.monitor for rec in sn.monitors]
            for sn in nets.subnets
            if sn.monitors
        }
        ir_bundle = _try_compile_ir_runner(nets, subnet_monitors=subnet_mons)
        if ir_bundle is not None:
            runner, cnet, _mplan, has_delay, dt0 = ir_bundle
            nstep = max(1, int(math.ceil(step_ms / dt0)))
            compat_hist = (
                hist_cur
                if (
                    hist_cur is not None
                    and len(hist_cur) == len(cnet.subnets)
                    and all(
                        (not has_delay[si])
                        or (
                            hist_cur[si] is not None
                            and hist_cur[si].shape
                            == (
                                int(cnet.subnets[si].H_cap),
                                len(cnet.subnets[si].hist_cvars),
                                int(cnet.subnets[si].hist_n_nodes),
                                int(cnet.subnets[si].n_modes),
                            )
                        )
                        for si in range(len(cnet.subnets))
                    )
                )
                else None
            )
            _load_ir_state(
                runner,
                has_delay,
                ic_cur,
                compat_hist,
                t_abs_cur if compat_hist is not None else 0,
                stim_step_cur if compat_hist is not None else 0,
            )
            t_start_ms = float(runner.t_abs) * dt0
            mon_outs = runner.run(nstep)
            ic_cur, h_next, t_abs_cur, stim_step_cur = _capture_ir_state(
                runner, cnet, has_delay
            )
            hist_cur = h_next if any(has_delay) else None
            obs_parts: List[np.ndarray] = []
            for si, (sn, o_vois) in enumerate(zip(nets.subnets, orig_vois)):
                t_raw, y_raw = mon_outs[si]
                t_rel = np.asarray(t_raw, dtype=np.float64) - t_start_ms
                y_arr = np.asarray(y_raw, dtype=np.float64)
                keep = t_rel >= skip_ms
                if not np.any(keep):
                    keep = np.ones(len(t_rel), dtype=bool)
                sv_names = list(sn.model.state_variables)
                v_idx = (
                    sv_names.index(o_vois[voi])
                    if voi < len(o_vois) and o_vois[voi] in sv_names
                    else int(voi)
                )
                obs_parts.append(y_arr[keep, v_idx, :, 0])
            sig = np.concatenate(obs_parts, axis=1)
        else:
            sim = Simulator(nets=nets, simulation_length=step_ms)
            sim.configure()
            sim.run(initial_conditions=ic_cur) if ic_cur is not None else sim.run()
            ic_cur, sig = _collect_adiabatic_step(nets, orig_vois, skip_ms, voi, sim=sim)
            hist_cur = None
            t_abs_cur = 0
            stim_step_cur = 0
        nm = np.mean(sig, axis=0)
        node_means.append(nm)
        mean_arr[idx] = float(np.mean(nm))
        tmin_arr[idx] = float(np.mean(np.min(sig, axis=0)))
        tmax_arr[idx] = float(np.mean(np.max(sig, axis=0)))

    return AdiabaticScanResult(
        param_values=p_seq,
        n_up=int(p_up.size),
        mean=mean_arr,
        temporal_min=tmin_arr,
        temporal_max=tmax_arr,
        node_means=np.stack(node_means, axis=0),
    )


@dataclass
class IdentifiabilityResult:
    """Eigendecomposition of the local loss Hessian around a parameter vector."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    matrix: np.ndarray
    labels: List[str]
    z: np.ndarray
    gradient_norm: float

    @property
    def n_params(self) -> int:
        return len(self.labels)

    def condition_number(self) -> float:
        if self.eigenvalues.size == 0:
            return float("nan")
        abs_ev = np.abs(self.eigenvalues)
        lo = float(abs_ev.min())
        hi = float(abs_ev.max())
        return float("inf") if lo == 0.0 else hi / lo

    def rank(self, rtol: float = 1e-8) -> int:
        if self.eigenvalues.size == 0:
            return 0
        abs_ev = np.abs(self.eigenvalues)
        return int(np.sum(abs_ev > rtol * float(abs_ev.max())))

    def _direction(self, idx: int) -> Dict[str, Any]:
        vec = self.eigenvectors[:, idx]
        order = np.argsort(-np.abs(vec))
        return {
            "eigenvalue": float(self.eigenvalues[idx]),
            "loadings": {self.labels[j]: float(vec[j]) for j in order},
        }

    def sloppy_directions(self, n: int = 3) -> List[Dict[str, Any]]:
        return [self._direction(i) for i in range(min(n, self.n_params))]

    def stiff_directions(self, n: int = 3) -> List[Dict[str, Any]]:
        return [self._direction(self.n_params - 1 - i) for i in range(min(n, self.n_params))]

    def summary(self) -> str:
        if self.n_params == 0 or self.eigenvalues.size == 0:
            return "IdentifiabilityResult(n_params=0)"
        sloppy = self.sloppy_directions(1)[0]
        top_load = ", ".join(f"{k}:{v:+.3f}" for k, v in list(sloppy["loadings"].items())[:4])
        return (
            f"IdentifiabilityResult(n_params={self.n_params}, rank={self.rank()}/{self.n_params}, "
            f"cond={self.condition_number():.2e}, grad_norm={self.gradient_norm:.2e}, "
            f"flattest={sloppy['eigenvalue']:.2e} [{top_load}])"
        )


def _layout_labels(problem: Any) -> List[str]:
    layout = getattr(problem, "layout", None)
    if layout is None or not hasattr(layout, "slots"):
        return [f"z[{i}]" for i in range(problem.initial_z().size)]
    labels: List[str] = []
    for sl in layout.slots:
        dim = sl.z_stop - sl.z_start
        if dim == 1:
            labels.append(str(sl.spec.path))
        else:
            labels.extend(f"{sl.spec.path}[{i}]" for i in range(dim))
    return labels


def analyze_identifiability(
    problem: Any,
    z: Optional[np.ndarray] = None,
    *,
    eps: float = 1e-3,
) -> IdentifiabilityResult:
    """Estimate local loss Hessian and eigenspectrum via central-diff exact C++ gradients."""
    z0 = np.ascontiguousarray(problem.initial_z() if z is None else z, dtype=np.float64).copy()
    dim = z0.size
    frozen = {int(i) for i in (getattr(problem, "frozen_indices", None) or ())}
    active = [i for i in range(dim) if i not in frozen]
    all_labels = _layout_labels(problem)
    active_labels = [all_labels[i] for i in active]
    if not active:
        return IdentifiabilityResult(
            eigenvalues=np.empty(0, dtype=np.float64),
            eigenvectors=np.empty((0, 0), dtype=np.float64),
            matrix=np.empty((0, 0), dtype=np.float64),
            labels=[],
            z=z0,
            gradient_norm=0.0,
        )
    ev0 = problem.evaluate(z0, compute_grad=True)
    g0 = np.asarray(ev0.grad_z, dtype=np.float64)
    gnorm = float(np.linalg.norm(g0[active]))
    n_act = len(active)
    hess = np.zeros((n_act, n_act), dtype=np.float64)

    for col_j, j in enumerate(active):
        zp = z0.copy()
        zm = z0.copy()
        zp[j] += eps
        zm[j] -= eps
        gp = np.asarray(problem.evaluate(zp, compute_grad=True).grad_z, dtype=np.float64)[active]
        gm = np.asarray(problem.evaluate(zm, compute_grad=True).grad_z, dtype=np.float64)[active]
        hess[:, col_j] = (gp - gm) / (2.0 * eps)

    hess = 0.5 * (hess + hess.T)
    eigvals, eigvecs = np.linalg.eigh(hess)
    return IdentifiabilityResult(
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        matrix=hess,
        labels=active_labels,
        z=z0,
        gradient_norm=gnorm,
    )
