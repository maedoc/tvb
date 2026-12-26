# -*- coding: utf-8 -*-
"""Gradient-based optimizers (``CppAdamW`` and ``SciPy`` L-BFGS-B / least_squares)."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from scipy import optimize as sp_optimize

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from ._ext import _cpp

from .result import FitResult

_cpp_fit = _cpp.fit


def _weight_axis_slice(axis_len: int, idx: Optional[int]):
    if idx is None:
        return slice(None)
    return 0 if axis_len == 1 else int(idx)


def _resolve_init_z(
    problem: Any, z0: Optional[Union[np.ndarray, Mapping[str, Any], FitResult]]
) -> np.ndarray:
    if z0 is None:
        return problem.initial_z()
    if isinstance(z0, Mapping):
        if not hasattr(problem, "z_from_params"):
            raise TypeError(
                f"{type(problem).__name__} does not support mapping z0 (missing z_from_params)"
            )
        return np.ascontiguousarray(problem.z_from_params(z0), dtype=np.float64).copy()
    if hasattr(z0, "z") and not isinstance(z0, np.ndarray):
        return np.ascontiguousarray(z0.z, dtype=np.float64).ravel().copy()
    return np.ascontiguousarray(z0, dtype=np.float64).copy()


def _try_cpp_z_posterior(problem: Any, init_z: np.ndarray) -> Optional[Tuple[Any, np.ndarray, np.ndarray]]:
    """Build or reuse a Z-space CppPosterior when all slots use scalar bijectors."""
    from .params import Simplex
    from .problem import FitProblem
    from .samplers import _try_build_cpp_posterior, _try_build_cpp_shooting_posterior
    from .shooting import ShootingProblem

    if not isinstance(problem, (FitProblem, ShootingProblem)):
        return None
    layout = getattr(problem, "layout", None)
    if layout is None or getattr(layout, "_custom_bijector_slots", None):
        return None
    if any(isinstance(sl.bijector, Simplex) for sl in layout.slots):
        return None
    frozen = set(getattr(problem, "frozen_indices", ()))
    active = np.array([i for i in range(init_z.size) if i not in frozen], dtype=np.intp)
    if active.size == 0:
        return None
    if isinstance(problem, FitProblem):
        cpp_post = _try_build_cpp_posterior(
            problem, init_z, loss_scale=1.0, include_bijector_log_jac=False
        )
    else:
        cpp_post = _try_build_cpp_shooting_posterior(
            problem, init_z, loss_scale=1.0, include_bijector_log_jac=False
        )
    if cpp_post is None or int(cpp_post.dim) != int(active.size):
        return None
    return cpp_post, np.ascontiguousarray(init_z[active], dtype=np.float64), active


def _run_cpp_adamw(
    opt: AdamWOptimizer,
    problem: Any,
    init_z: np.ndarray,
    total_sched: int,
    n_steps: int,
    t0: float,
) -> Optional[FitResult]:
    cpp_bundle = _try_cpp_z_posterior(problem, init_z)
    if cpp_bundle is None:
        return None
    cpp_post, u0, active = cpp_bundle
    rcfg = _cpp_fit.CppAdamWRunConfig()
    rcfg.lr = opt.lr
    rcfg.beta1 = opt.beta1
    rcfg.beta2 = opt.beta2
    rcfg.eps = opt.eps
    rcfg.weight_decay = opt.weight_decay
    rcfg.max_grad_norm = opt.max_grad_norm
    rcfg.warmup_steps = int(opt.warmup_steps)
    rcfg.total_steps = total_sched
    rcfg.n_steps = int(n_steps)
    rcfg.restore_best = bool(opt.restore_best)
    rcfg.tol = opt.tol
    if opt.lr_multipliers:
        mult = _build_lr_mult_vec(problem, init_z.size, opt.lr_multipliers)
        rcfg.lr_multipliers = mult[active].tolist()
    try:
        rres = _cpp_fit.run_adamw_cpp(cpp_post, rcfg, u0)
    except RuntimeError as exc:
        ev0 = problem.evaluate(init_z, compute_grad=False)
        return FitResult(
            params=problem.params_dict(init_z),
            theta=ev0.theta,
            z=init_z.copy(),
            loss=ev0.loss,
            data_loss=ev0.data_loss,
            prior_loss=ev0.prior_loss,
            success=False,
            n_iter=0,
            message=f"CppAdamW aborted: {exc}",
            history_loss=[float(ev0.loss)] if np.isfinite(ev0.loss) else [],
            history_grad_norm=[],
            outputs=ev0.outputs,
            elapsed_seconds=time.perf_counter() - t0,
        )
    z_final = init_z.copy()
    z_final[active] = np.asarray(rres.z_opt, dtype=np.float64)
    final_ev = problem.evaluate(z_final, compute_grad=False)
    return FitResult(
        params=problem.params_dict(z_final),
        theta=final_ev.theta,
        z=z_final,
        loss=final_ev.loss,
        data_loss=final_ev.data_loss,
        prior_loss=final_ev.prior_loss,
        success=bool(rres.success and np.isfinite(final_ev.loss)),
        n_iter=int(rres.n_iter),
        message="CppAdamW completed",
        history_loss=[float(v) for v in rres.history_loss],
        history_grad_norm=[float(v) for v in rres.history_grad_norm],
        outputs=final_ev.outputs,
        elapsed_seconds=time.perf_counter() - t0,
        best_iter=int(rres.best_iter),
        restored_best=bool(rres.restored_best),
        final_loss=float(rres.final_loss),
    )


def _run_cpp_lbfgs(
    opt: ScipyOptimizer,
    problem: Any,
    init_z: np.ndarray,
    maxit: int,
    t0: float,
) -> Optional[FitResult]:
    if maxit <= 0:
        return None
    cpp_bundle = _try_cpp_z_posterior(problem, init_z)
    if cpp_bundle is None:
        return None
    cpp_post, u0, active_cpp = cpp_bundle
    lcfg = _cpp_fit.LbfgsConfig()
    lcfg.max_iters = maxit
    lcfg.tol_obj = 0.0
    lcfg.tol_rel_obj = max(0.0, float(opt.ftol)) / float(np.finfo(np.float64).eps)
    lcfg.tol_grad = max(0.0, float(opt.gtol))
    lcfg.tol_rel_grad = 0.0
    lcfg.tol_param = 0.0
    lcfg.save_trajectory = True
    try:
        lres = _cpp_fit.run_lbfgs_cpp(cpp_post, lcfg, u0)
    except RuntimeError:
        return None
    if not lres.success and int(lres.term_code) < 0:
        return None
    z_opt = init_z.copy()
    z_opt[active_cpp] = np.asarray(lres.u_opt, dtype=np.float64)
    ev = problem.evaluate(z_opt, compute_grad=False)
    traj_lp = np.asarray(lres.trajectory_lp, dtype=np.float64)
    traj_g = np.asarray(lres.trajectory_grad, dtype=np.float64)
    hist_l = [float(-v) for v in traj_lp.tolist()]
    hist_g = (
        [float(np.linalg.norm(row)) for row in traj_g]
        if traj_g.ndim == 2
        else [float(lres.grad_norm)]
    )
    return FitResult(
        params=problem.params_dict(z_opt),
        theta=ev.theta,
        z=z_opt,
        loss=ev.loss,
        data_loss=ev.data_loss,
        prior_loss=ev.prior_loss,
        success=bool(lres.success and np.isfinite(ev.loss)),
        n_iter=int(lres.n_iters),
        message=f"CppLBFGS completed (term_code={lres.term_code})",
        history_loss=hist_l,
        history_grad_norm=hist_g,
        outputs=ev.outputs,
        elapsed_seconds=time.perf_counter() - t0,
    )


class AdamWOptimizer(ReprHTMLMixin):
    """First-class non-JAX optimizer wrapping GIL-free C++ ``CppAdamW``."""

    def __init__(
        self,
        lr: float = 1e-2,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_grad_norm: float = 10.0,
        warmup_steps: int = 0,
        total_steps: Optional[int] = None,
        restore_best: bool = True,
        tol: float = 1e-9,
        lr_multipliers: Optional[Mapping[str, float]] = None,
    ):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = total_steps
        self.restore_best = bool(restore_best)
        self.tol = float(tol)
        self.lr_multipliers: Optional[Dict[str, float]] = (
            {str(k): float(v) for k, v in lr_multipliers.items()}
            if lr_multipliers is not None
            else None
        )

    def run(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any], FitResult]] = None,
        *,
        n_steps: int = 100,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> FitResult:
        t0 = time.perf_counter()
        init_z = _resolve_init_z(problem, z0)
        total_sched = int(self.total_steps) if self.total_steps is not None else int(n_steps)
        use_groups = bool(self.lr_multipliers)
        if callback is None:
            res = _run_cpp_adamw(self, problem, init_z, total_sched, int(n_steps), t0)
            if res is not None:
                return res
        if use_groups:
            layout = getattr(problem, "layout", None)
            if layout is None or not hasattr(layout, "slot_by_path"):
                raise ValueError(
                    "AdamWOptimizer(lr_multipliers=...) requires a problem exposing layout.slot_by_path"
                )
            mult_vec = np.ones(init_z.size, dtype=np.float64)
            for p_path, m_val in self.lr_multipliers.items():
                if not np.isfinite(m_val) or m_val < 0.0:
                    raise ValueError(
                        f"lr_multipliers[{p_path!r}] must be finite and >= 0, got {m_val!r}"
                    )
                if p_path not in layout.slot_by_path:
                    raise ValueError(
                        f"Unknown parameter path {p_path!r} in lr_multipliers "
                        f"(available: {list(layout.slot_by_path.keys())})"
                    )
                sl = layout.slot_by_path[p_path]
                mult_vec[sl.z_start : sl.z_stop] = float(m_val)
            # Group indices by unique multiplier
            group_map: Dict[float, List[int]] = {}
            for idx_i, mv in enumerate(mult_vec.tolist()):
                group_map.setdefault(mv, []).append(idx_i)
            groups = []
            for mv, idxs in group_map.items():
                idx_arr = np.asarray(idxs, dtype=np.intp)
                sub_opt = _cpp_fit.CppAdamW(
                    np.ascontiguousarray(init_z[idx_arr], dtype=np.float64),
                    lr=self.lr * float(mv),
                    beta1=self.beta1,
                    beta2=self.beta2,
                    eps=self.eps,
                    weight_decay=self.weight_decay,
                    max_grad_norm=0.0,  # global norm clipping applied across all groups below
                    warmup_steps=int(self.warmup_steps),
                    total_steps=total_sched,
                )
                groups.append((idx_arr, sub_opt))
            opt = None
        else:
            groups = []
            opt = _cpp_fit.CppAdamW(
                init_z,
                lr=self.lr,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
                weight_decay=self.weight_decay,
                max_grad_norm=self.max_grad_norm,
                warmup_steps=int(self.warmup_steps),
                total_steps=total_sched,
            )
            frozen = getattr(problem, "frozen_indices", [])
            if frozen:
                opt.freeze(frozen)

        def _current_z() -> np.ndarray:
            if not use_groups:
                return np.asarray(opt.params, dtype=np.float64).copy()
            z_out = np.empty(init_z.size, dtype=np.float64)
            for idx_arr, sub_opt in groups:
                z_out[idx_arr] = np.asarray(sub_opt.params, dtype=np.float64)
            return z_out

        def _sync_frozen(cur_frozen_set: set) -> None:
            if not use_groups:
                mask_cur = np.asarray(opt.frozen_mask, dtype=np.uint8)
                all_idx = range(opt.dim)
                unfrz = [i for i in all_idx if mask_cur[i] != 0 and i not in cur_frozen_set]
                frz = [i for i in cur_frozen_set if mask_cur[i] == 0]
                if unfrz:
                    opt.unfreeze(unfrz)
                if frz:
                    opt.freeze(frz)
                return
            for idx_arr, sub_opt in groups:
                mask_cur = np.asarray(sub_opt.frozen_mask, dtype=np.uint8)
                unfrz = []
                frz = []
                for loc_i, glob_i in enumerate(idx_arr.tolist()):
                    is_frz = glob_i in cur_frozen_set
                    if mask_cur[loc_i] != 0 and not is_frz:
                        unfrz.append(loc_i)
                    elif mask_cur[loc_i] == 0 and is_frz:
                        frz.append(loc_i)
                if unfrz:
                    sub_opt.unfreeze(unfrz)
                if frz:
                    sub_opt.freeze(frz)

        best_loss = float("inf")
        best_z = init_z.copy()
        best_iter = -1
        history_loss: List[float] = []
        history_gnorm: List[float] = []
        last_ev = None

        took_step = False
        best_ev = None
        for step_i in range(int(n_steps)):
            z_cur = _current_z()
            ev = problem.evaluate(z_cur, compute_grad=True)
            last_ev = ev
            history_loss.append(float(ev.loss))
            if ev.loss < best_loss:
                best_loss = float(ev.loss)
                best_z = z_cur.copy()
                best_ev = ev
                best_iter = step_i
            if callback is not None:
                callback(step_i, float(ev.loss), z_cur)

            cur_frozen = set(getattr(problem, "frozen_indices", ()))
            if (
                len(history_loss) >= 2
                and abs(history_loss[-1] - history_loss[-2])
                <= self.tol * max(1.0, abs(history_loss[-1]))
            ):
                g_chk = np.asarray(ev.grad_z, dtype=np.float64)
                if cur_frozen:
                    g_chk = g_chk.copy()
                    g_chk[list(cur_frozen)] = 0.0
                gnorm_pre = float(np.linalg.norm(g_chk))
                if gnorm_pre < 1e-6:
                    history_gnorm.append(gnorm_pre)
                    break

            _sync_frozen(cur_frozen)

            g_raw = np.asarray(ev.grad_z, dtype=np.float64)
            if not np.all(np.isfinite(g_raw)):
                g_raw = np.nan_to_num(g_raw, nan=0.0, posinf=0.0, neginf=0.0)
            if not use_groups:
                gnorm, _ = opt.step(np.ascontiguousarray(g_raw, dtype=np.float64))
            else:
                g_full = g_raw.copy()
                if cur_frozen:
                    g_full[list(cur_frozen)] = 0.0
                gnorm = float(np.linalg.norm(g_full))
                if self.max_grad_norm > 0.0 and np.isfinite(gnorm) and gnorm > self.max_grad_norm:
                    g_full *= self.max_grad_norm / gnorm
                for idx_arr, sub_opt in groups:
                    sub_opt.step(np.ascontiguousarray(g_full[idx_arr], dtype=np.float64))
            took_step = True
            history_gnorm.append(float(gnorm))

        z_post = _current_z()
        if took_step or last_ev is None:
            post_ev = problem.evaluate(z_post, compute_grad=False)
            if post_ev.loss < best_loss:
                best_loss = float(post_ev.loss)
                best_z = z_post.copy()
                best_ev = post_ev
                best_iter = len(history_loss)
        else:
            post_ev = last_ev

        restored = bool(
            self.restore_best
            and best_ev is not None
            and best_iter >= 0
            and (not np.isfinite(post_ev.loss) or post_ev.loss > best_ev.loss)
        )
        if self.restore_best and best_ev is not None:
            z_final = best_z
            final_ev = best_ev
        else:
            z_final = z_post
            final_ev = post_ev
        elapsed = time.perf_counter() - t0
        return FitResult(
            params=problem.params_dict(z_final),
            theta=final_ev.theta,
            z=z_final,
            loss=final_ev.loss,
            data_loss=final_ev.data_loss,
            prior_loss=final_ev.prior_loss,
            success=bool(np.isfinite(final_ev.loss)),
            n_iter=len(history_loss),
            message="CppAdamW completed",
            history_loss=history_loss,
            history_grad_norm=history_gnorm,
            outputs=final_ev.outputs,
            elapsed_seconds=elapsed,
            best_iter=int(best_iter),
            restored_best=restored,
            final_loss=float(post_ev.loss),
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {
            "lr": format_value(self.lr),
            "beta1": format_value(self.beta1),
            "beta2": format_value(self.beta2),
            "eps": format_value(self.eps),
            "weight_decay": format_value(self.weight_decay),
            "max_grad_norm": format_value(self.max_grad_norm),
            "warmup_steps": self.warmup_steps,
            "restore_best": self.restore_best,
            "tol": format_value(self.tol),
        }
        if self.total_steps is not None:
            details["total_steps"] = self.total_steps
        if self.lr_multipliers:
            details["lr_multipliers"] = format_value(self.lr_multipliers)
        return VisualBlock(
            "single",
            (),
            names="AdamWOptimizer",
            subtitles=f"lr={format_value(self.lr)}, wd={format_value(self.weight_decay)}",
            details=details,
            status="neutral",
        )


class ScipyOptimizer(ReprHTMLMixin):
    """First-class non-JAX SciPy optimizer (``L-BFGS-B`` and ``least_squares``)."""

    def __init__(
        self,
        method: str = "L-BFGS-B",
        *,
        maxiter: int = 80,
        ftol: float = 1e-12,
        gtol: float = 1e-10,
        diff_step: Optional[float] = None,
    ):
        self.method = str(method)
        self.maxiter = int(maxiter)
        self.ftol = float(ftol)
        self.gtol = float(gtol)
        self.diff_step = float(diff_step) if diff_step is not None else None

    def run(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any], FitResult]] = None,
        *,
        residual_fn: Optional[Callable[[np.ndarray], Any]] = None,
        n_steps: Optional[int] = None,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> FitResult:
        t0 = time.perf_counter()
        init_z = _resolve_init_z(problem, z0)
        maxit = int(n_steps) if n_steps is not None else self.maxiter
        if maxit < 0:
            raise ValueError(f"n_steps must be >= 0, got {maxit}")
        history_loss: List[float] = []
        history_gnorm: List[float] = []
        cb_iter = 0

        frozen = set(getattr(problem, "frozen_indices", ()))
        active = np.array([i for i in range(init_z.size) if i not in frozen], dtype=np.intp)
        if active.size == 0:
            if self.method == "least_squares":
                raise ValueError("All parameters are frozen; nothing to optimize")
            ev0 = problem.evaluate(init_z, compute_grad=False)
            history_loss.append(float(ev0.loss))
            return FitResult(
                params=problem.params_dict(init_z),
                theta=ev0.theta,
                z=init_z.copy(),
                loss=ev0.loss,
                data_loss=ev0.data_loss,
                prior_loss=ev0.prior_loss,
                success=True,
                n_iter=0,
                message="All parameters frozen",
                history_loss=history_loss,
                history_grad_norm=[0.0],
                outputs=ev0.outputs,
                elapsed_seconds=time.perf_counter() - t0,
            )

        if maxit == 0:
            ev0 = problem.evaluate(init_z, compute_grad=False)
            return FitResult(
                params=problem.params_dict(init_z),
                theta=ev0.theta,
                z=init_z.copy(),
                loss=ev0.loss,
                data_loss=ev0.data_loss,
                prior_loss=ev0.prior_loss,
                success=False,
                n_iter=0,
                message="n_steps=0",
                history_loss=[float(ev0.loss)] if np.isfinite(ev0.loss) else [],
                history_grad_norm=[],
                outputs=ev0.outputs,
                elapsed_seconds=time.perf_counter() - t0,
            )

        if self.method == "least_squares":
            if residual_fn is None and getattr(problem, "priors", ()):
                raise ValueError(
                    "ScipyOptimizer('least_squares') does not include priors without explicit "
                    "residual_fn=; use method='L-BFGS-B' or AdamWOptimizer."
                )

            def _expand(z_sub: np.ndarray) -> np.ndarray:
                if active.size == init_z.size:
                    return np.ascontiguousarray(z_sub, dtype=np.float64)
                full = init_z.copy()
                full[active] = z_sub
                return full

            if residual_fn is not None:
                probe_out = residual_fn(init_z)
                has_jac = isinstance(probe_out, tuple) and len(probe_out) == 2

                def _custom_res(z_sub):
                    nonlocal cb_iter
                    z_full = _expand(z_sub)
                    out = residual_fn(z_full)
                    r = np.asarray(out[0] if has_jac else out, dtype=np.float64).ravel()
                    loss_val = float(np.sum(r * r))
                    history_loss.append(loss_val)
                    if callback is not None:
                        callback(cb_iter, loss_val, z_full)
                        cb_iter += 1
                    return r

                if has_jac:
                    def _custom_jac(z_sub):
                        z_full = _expand(z_sub)
                        _, j = residual_fn(z_full)
                        j_arr = np.asarray(j, dtype=np.float64)
                        return j_arr[:, active] if active.size < init_z.size else j_arr

                    jac_arg: Any = _custom_jac
                else:
                    jac_arg = "2-point"

                res = sp_optimize.least_squares(
                    _custom_res,
                    init_z[active],
                    jac=jac_arg,
                    diff_step=None if has_jac else self.diff_step,
                    max_nfev=maxit * (active.size + 1),
                )
            elif hasattr(problem, "continuity_weight") and hasattr(problem, "n_windows"):
                if getattr(problem, "loss_kind", "mse") != "mse":
                    raise ValueError(
                        f"ScipyOptimizer('least_squares') requires ShootingProblem loss='mse', "
                        f"got {getattr(problem, 'loss_kind', None)!r}"
                    )
                tgt_arr = np.asarray(problem.target_data, dtype=np.float64)
                sqrt_w = float(np.sqrt(1.0 / max(1, tgt_arr.size)))
                sqrt_c = float(np.sqrt(max(0.0, float(problem.continuity_weight))))
                sqrt_a = float(np.sqrt(max(0.0, float(getattr(problem, "anchor_x0_weight", 0.0)))))

                def _shoot_res(z_sub):
                    nonlocal cb_iter
                    z_full = _expand(z_sub)
                    ev = problem.evaluate(z_full, compute_grad=False)
                    parts = [
                        (
                            np.asarray(ev.outputs[w][problem.monitor_idx][1], dtype=np.float64)
                            - tgt_arr[
                                w * problem.emit_per_window : (w + 1) * problem.emit_per_window
                            ].reshape(ev.outputs[w][problem.monitor_idx][1].shape)
                        ).ravel()
                        * sqrt_w
                        for w in range(problem.n_windows)
                    ]
                    if sqrt_c > 0.0 or sqrt_a > 0.0:
                        _, win_x0 = problem._split_z(z_full)
                        if sqrt_c > 0.0:
                            win_finals = (
                                ev.adjoint_result.get("win_final_states")
                                if isinstance(ev.adjoint_result, dict)
                                else None
                            )
                            if win_finals is not None:
                                for w in range(problem.n_windows - 1):
                                    for s, x_end in enumerate(win_finals[w]):
                                        diff = np.asarray(x_end, dtype=np.float64) - win_x0[w + 1][s].astype(np.float64)
                                        parts.append((sqrt_c * diff).ravel())
                        if sqrt_a > 0.0 and getattr(problem, "_x0_anchor", None):
                            for s, x_ref in enumerate(problem._x0_anchor):
                                diff0 = win_x0[0][s].astype(np.float64) - x_ref
                                parts.append((sqrt_a * diff0).ravel())
                    r = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)
                    loss_val = float(ev.loss)
                    history_loss.append(loss_val)
                    if callback is not None:
                        callback(cb_iter, loss_val, z_full)
                        cb_iter += 1
                    return r

                fd_step = self.diff_step if self.diff_step is not None else 1e-4
                res = sp_optimize.least_squares(
                    _shoot_res,
                    init_z[active],
                    diff_step=fd_step,
                    max_nfev=maxit * (active.size + 1),
                )
            else:
                from .targets import TrajectoryTarget, _align_target_shape, _broadcast_weights

                if len(problem.targets) != 1 or not isinstance(
                    problem.targets[0], TrajectoryTarget
                ):
                    raise ValueError(
                        "ScipyOptimizer('least_squares') requires explicit residual_fn or a single TrajectoryTarget"
                    )
                tgt = problem.targets[0]
                if tgt.loss != "mse":
                    raise ValueError(
                        f"ScipyOptimizer('least_squares') requires TrajectoryTarget with loss='mse', got {tgt.loss!r}"
                    )
                if not np.isfinite(float(tgt.weight)) or float(tgt.weight) < 0.0:
                    raise ValueError(
                        f"least_squares requires finite non-negative target weights, got {tgt.weight!r}"
                    )

                def _res(z_sub):
                    nonlocal cb_iter
                    z_full = _expand(z_sub)
                    outs = problem.predict(z_full)
                    full_y = np.asarray(outs[tgt.monitor_idx][1], dtype=np.float64)
                    w_eff = tgt.weights
                    if (tgt.voi is not None or tgt.mode is not None) and full_y.ndim == 4:
                        v_sl = slice(None) if tgt.voi is None else int(tgt.voi)
                        m_sl = slice(None) if tgt.mode is None else int(tgt.mode)
                        sim_y = np.ascontiguousarray(full_y[:, v_sl, :, m_sl], dtype=np.float64)
                        tgt_arr = _align_target_shape(tgt.target_data, sim_y, "TrajectoryTarget")
                        if w_eff is not None:
                            w_arr = np.asarray(w_eff, dtype=np.float64)
                            if (
                                w_arr.ndim == 4
                                and w_arr.shape[1] in (full_y.shape[1], 1)
                                and w_arr.shape[3] in (full_y.shape[3], 1)
                            ):
                                wv_sl = _weight_axis_slice(w_arr.shape[1], tgt.voi)
                                wm_sl = _weight_axis_slice(w_arr.shape[3], tgt.mode)
                                w_eff = w_arr[:, wv_sl, :, wm_sl]
                    else:
                        sim_y = full_y
                        tgt_arr = _align_target_shape(tgt.target_data, sim_y, "TrajectoryTarget")
                    diff = sim_y - tgt_arr
                    if w_eff is not None:
                        w_b = _broadcast_weights(w_eff, tgt_arr, "TrajectoryTarget weights")
                        diff = diff * np.sqrt(np.maximum(w_b, 0.0))
                    scale = float(np.sqrt(float(tgt.weight) / max(1, diff.size)))
                    r = (scale * diff).ravel()
                    loss_val = float(np.sum(r * r))
                    history_loss.append(loss_val)
                    if callback is not None:
                        callback(cb_iter, loss_val, z_full)
                        cb_iter += 1
                    return r

                fd_step = self.diff_step if self.diff_step is not None else 1e-4
                res = sp_optimize.least_squares(
                    _res,
                    init_z[active],
                    diff_step=fd_step,
                    max_nfev=maxit * (active.size + 1),
                )

            z_opt = _expand(np.asarray(res.x, dtype=np.float64))
            ev = problem.evaluate(z_opt, compute_grad=False)
            return FitResult(
                params=problem.params_dict(z_opt),
                theta=ev.theta,
                z=z_opt,
                loss=ev.loss,
                data_loss=ev.data_loss,
                prior_loss=ev.prior_loss,
                success=bool(res.success),
                n_iter=int(res.nfev),
                message=str(res.message),
                history_loss=history_loss,
                history_grad_norm=history_gnorm,
                outputs=ev.outputs,
                elapsed_seconds=time.perf_counter() - t0,
            )

        if self.method == "L-BFGS-B" and callback is None and residual_fn is None:
            res = _run_cpp_lbfgs(self, problem, init_z, maxit, t0)
            if res is not None:
                return res

        def _expand_min(z_sub: np.ndarray) -> np.ndarray:
            if active.size == init_z.size:
                return np.ascontiguousarray(z_sub, dtype=np.float64)
            full = init_z.copy()
            full[active] = z_sub
            return full

        last_cb_loss = float("nan")

        def _obj_and_grad(z_sub):
            nonlocal last_cb_loss
            z_vec = _expand_min(z_sub)
            loss, grad = problem.loss_and_grad(z_vec)
            last_cb_loss = float(loss)
            history_loss.append(last_cb_loss)
            grad_sub = np.ascontiguousarray(grad[active], dtype=np.float64)
            history_gnorm.append(float(np.linalg.norm(grad_sub)))
            return last_cb_loss, grad_sub

        def _scipy_cb(xk):
            nonlocal cb_iter
            if callback is not None:
                callback(cb_iter, last_cb_loss, _expand_min(xk))
                cb_iter += 1

        opts: Dict[str, Any] = {"maxiter": maxit}
        if self.method in ("L-BFGS-B", "SLSQP", "TNC"):
            opts["ftol"] = self.ftol
        if self.method in ("L-BFGS-B", "BFGS", "CG", "Newton-CG", "TNC", "trust-ncg", "dogleg"):
            opts["gtol"] = self.gtol

        res = sp_optimize.minimize(
            _obj_and_grad,
            init_z[active],
            method=self.method,
            jac=True,
            callback=_scipy_cb if callback is not None else None,
            options=opts,
        )
        z_opt = _expand_min(np.asarray(res.x, dtype=np.float64))
        ev = problem.evaluate(z_opt, compute_grad=False)
        return FitResult(
            params=problem.params_dict(z_opt),
            theta=ev.theta,
            z=z_opt,
            loss=ev.loss,
            data_loss=ev.data_loss,
            prior_loss=ev.prior_loss,
            success=bool(res.success),
            n_iter=int(getattr(res, "nit", len(history_loss))),
            message=str(res.message),
            history_loss=history_loss,
            history_grad_norm=history_gnorm,
            outputs=ev.outputs,
            elapsed_seconds=time.perf_counter() - t0,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {
            "method": self.method,
            "maxiter": self.maxiter,
            "ftol": format_value(self.ftol),
            "gtol": format_value(self.gtol),
        }
        if self.diff_step is not None:
            details["diff_step"] = format_value(self.diff_step)
        return VisualBlock(
            "single",
            (),
            names=f"ScipyOptimizer({self.method})",
            subtitles=f"maxiter={self.maxiter}, ftol={format_value(self.ftol)}",
            details=details,
            status="neutral",
        )


def _scheduled_lr(base_lr: float, step_i: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup followed by cosine decay when ``total_steps > warmup_steps``."""
    if warmup_steps > 0 and step_i < warmup_steps:
        return base_lr * float(step_i + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = min(1.0, max(0.0, float(step_i - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return base_lr * 0.5 * (1.0 + float(np.cos(np.pi * progress)))


def _clip_and_mask_grad(
    grad_z: np.ndarray,
    frozen_set: set,
    max_grad_norm: float,
) -> Tuple[np.ndarray, float]:
    """Zero frozen entries and apply global L2 gradient clipping (Pille et al. Eq. 14)."""
    g = np.asarray(grad_z, dtype=np.float64).copy()
    if not np.all(np.isfinite(g)):
        g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    if frozen_set:
        g[list(frozen_set)] = 0.0
    gnorm = float(np.linalg.norm(g))
    if max_grad_norm > 0.0 and np.isfinite(gnorm) and gnorm > max_grad_norm:
        g *= max_grad_norm / gnorm
    return g, gnorm


def _build_lr_mult_vec(
    problem: Any,
    dim: int,
    lr_multipliers: Optional[Mapping[str, float]],
) -> np.ndarray:
    """Build per-coordinate learning-rate multiplier array from ``lr_multipliers``."""
    mult_vec = np.ones(dim, dtype=np.float64)
    if not lr_multipliers:
        return mult_vec
    layout = getattr(problem, "layout", None)
    if layout is None or not hasattr(layout, "slot_by_path"):
        raise ValueError("lr_multipliers requires a problem exposing layout.slot_by_path")
    for p_path, m_val in lr_multipliers.items():
        if not np.isfinite(m_val) or m_val < 0.0:
            raise ValueError(f"lr_multipliers[{p_path!r}] must be finite and >= 0, got {m_val!r}")
        if p_path not in layout.slot_by_path:
            raise ValueError(
                f"Unknown parameter path {p_path!r} in lr_multipliers "
                f"(available: {list(layout.slot_by_path.keys())})"
            )
        sl = layout.slot_by_path[p_path]
        mult_vec[sl.z_start : sl.z_stop] = float(m_val)
    return mult_vec


def _finalize_adaptive_run(
    problem: Any,
    z_cur: np.ndarray,
    best_z: np.ndarray,
    best_ev: Any,
    best_loss: float,
    best_iter: int,
    last_ev: Any,
    took_step: bool,
    restore_best: bool,
    history_loss: List[float],
    history_gnorm: List[float],
    message: str,
    t0: float,
) -> FitResult:
    if took_step or last_ev is None:
        post_ev = problem.evaluate(z_cur, compute_grad=False)
        if post_ev.loss < best_loss:
            best_z, best_ev = z_cur.copy(), post_ev
            best_iter = len(history_loss)
    else:
        post_ev = last_ev
    restored = bool(
        restore_best
        and best_ev is not None
        and best_iter >= 0
        and (not np.isfinite(post_ev.loss) or post_ev.loss > best_ev.loss)
    )
    z_final, final_ev = (best_z, best_ev) if (restore_best and best_ev is not None) else (z_cur, post_ev)
    return FitResult(
        params=problem.params_dict(z_final),
        theta=final_ev.theta,
        z=z_final,
        loss=final_ev.loss,
        data_loss=final_ev.data_loss,
        prior_loss=final_ev.prior_loss,
        success=bool(np.isfinite(final_ev.loss)),
        n_iter=len(history_loss),
        message=message,
        history_loss=history_loss,
        history_grad_norm=history_gnorm,
        outputs=final_ev.outputs,
        elapsed_seconds=time.perf_counter() - t0,
        best_iter=int(best_iter),
        restored_best=restored,
        final_loss=float(post_ev.loss),
    )


def _should_early_stop(history_loss: List[float], tol: float, grad_z: np.ndarray, frozen: set) -> bool:
    if len(history_loss) < 2:
        return False
    if abs(history_loss[-1] - history_loss[-2]) > tol * max(1.0, abs(history_loss[-1])):
        return False
    g_chk = np.asarray(grad_z, dtype=np.float64)
    if frozen:
        g_chk = g_chk.copy()
        g_chk[list(frozen)] = 0.0
    return float(np.linalg.norm(g_chk)) < 1e-6


def _run_adaptive_loop(
    problem: Any,
    init_z: np.ndarray,
    *,
    n_steps: int,
    base_lr: float,
    warmup_steps: int,
    total_sched: int,
    max_grad_norm: float,
    tol: float,
    restore_best: bool,
    step_fn: Callable[[np.ndarray, np.ndarray, float, int], np.ndarray],
    callback: Optional[Callable[[int, float, np.ndarray], None]],
    message: str,
) -> FitResult:
    """Shared execution loop for first-order adaptive optimizers."""
    t0 = time.perf_counter()
    z_cur = init_z.copy()
    best_z = init_z.copy()
    best_loss = float("inf")
    best_iter = -1
    best_ev = None
    last_ev = None
    history_loss: List[float] = []
    history_gnorm: List[float] = []
    took_step = False

    for step_i in range(int(n_steps)):
        ev = problem.evaluate(z_cur, compute_grad=True)
        last_ev = ev
        history_loss.append(float(ev.loss))
        if ev.loss < best_loss:
            best_loss, best_z, best_ev, best_iter = float(ev.loss), z_cur.copy(), ev, step_i
        if callback is not None:
            callback(step_i, float(ev.loss), z_cur)

        frozen = set(getattr(problem, "frozen_indices", ()))
        if _should_early_stop(history_loss, tol, ev.grad_z, frozen):
            g_chk = np.asarray(ev.grad_z, dtype=np.float64)
            if frozen:
                g_chk = g_chk.copy()
                g_chk[list(frozen)] = 0.0
            history_gnorm.append(float(np.linalg.norm(g_chk)))
            break

        g_eff, gnorm = _clip_and_mask_grad(ev.grad_z, frozen, max_grad_norm)
        lr_t = _scheduled_lr(base_lr, step_i, warmup_steps, total_sched)
        z_next = step_fn(z_cur, g_eff, lr_t, step_i + 1)
        if frozen:
            z_next[list(frozen)] = z_cur[list(frozen)]
        z_cur = z_next
        took_step = True
        history_gnorm.append(gnorm)

    return _finalize_adaptive_run(
        problem, z_cur, best_z, best_ev, best_loss, best_iter, last_ev, took_step, restore_best, history_loss, history_gnorm, message, t0
    )


def _run_cpp_adaptive(
    cpp_runner: Callable[[Any, Any, np.ndarray], Any],
    rcfg: Any,
    problem: Any,
    init_z: np.ndarray,
    mult: np.ndarray,
    has_lr_mult: bool,
    message: str,
    abort_prefix: str,
    t0: float,
) -> Optional[FitResult]:
    cpp_bundle = _try_cpp_z_posterior(problem, init_z)
    if cpp_bundle is None:
        return None
    cpp_post, u0, active = cpp_bundle
    if has_lr_mult:
        rcfg.lr_multipliers = mult[active].tolist()
    try:
        rres = cpp_runner(cpp_post, rcfg, u0)
    except RuntimeError as exc:
        ev0 = problem.evaluate(init_z, compute_grad=False)
        return FitResult(
            params=problem.params_dict(init_z),
            theta=ev0.theta,
            z=init_z.copy(),
            loss=ev0.loss,
            data_loss=ev0.data_loss,
            prior_loss=ev0.prior_loss,
            success=False,
            n_iter=0,
            message=f"{abort_prefix}: {exc}",
            history_loss=[float(ev0.loss)] if np.isfinite(ev0.loss) else [],
            history_grad_norm=[],
            outputs=ev0.outputs,
            elapsed_seconds=time.perf_counter() - t0,
        )
    z_final = init_z.copy()
    z_final[active] = np.asarray(rres.z_opt, dtype=np.float64)
    final_ev = problem.evaluate(z_final, compute_grad=False)
    return FitResult(
        params=problem.params_dict(z_final),
        theta=final_ev.theta,
        z=z_final,
        loss=final_ev.loss,
        data_loss=final_ev.data_loss,
        prior_loss=final_ev.prior_loss,
        success=bool(rres.success and np.isfinite(final_ev.loss)),
        n_iter=int(rres.n_iter),
        message=message,
        history_loss=[float(v) for v in rres.history_loss],
        history_grad_norm=[float(v) for v in rres.history_grad_norm],
        outputs=final_ev.outputs,
        elapsed_seconds=time.perf_counter() - t0,
        best_iter=int(rres.best_iter),
        restored_best=bool(rres.restored_best),
        final_loss=float(rres.final_loss),
    )


def _run_cpp_adabelief(
    opt: AdaBeliefOptimizer,
    problem: Any,
    init_z: np.ndarray,
    mult: np.ndarray,
    total_sched: int,
    n_steps: int,
    t0: float,
) -> Optional[FitResult]:
    rcfg = _cpp_fit.CppAdaBeliefRunConfig()
    rcfg.lr = opt.lr
    rcfg.beta1 = opt.beta1
    rcfg.beta2 = opt.beta2
    rcfg.eps = opt.eps
    rcfg.weight_decay = opt.weight_decay
    rcfg.max_grad_norm = opt.max_grad_norm
    rcfg.warmup_steps = int(opt.warmup_steps)
    rcfg.total_steps = total_sched
    rcfg.n_steps = int(n_steps)
    rcfg.restore_best = bool(opt.restore_best)
    rcfg.tol = opt.tol
    return _run_cpp_adaptive(
        _cpp_fit.run_adabelief_cpp,
        rcfg,
        problem,
        init_z,
        mult,
        bool(opt.lr_multipliers),
        "AdaBelief completed",
        "CppAdaBelief aborted",
        t0,
    )


def _run_cpp_rmsprop(
    opt: RMSPropOptimizer,
    problem: Any,
    init_z: np.ndarray,
    mult: np.ndarray,
    total_sched: int,
    n_steps: int,
    t0: float,
) -> Optional[FitResult]:
    rcfg = _cpp_fit.CppRMSPropRunConfig()
    rcfg.lr = opt.lr
    rcfg.rho = opt.rho
    rcfg.eps = opt.eps
    rcfg.momentum = opt.momentum
    rcfg.centered = bool(opt.centered)
    rcfg.weight_decay = opt.weight_decay
    rcfg.max_grad_norm = opt.max_grad_norm
    rcfg.warmup_steps = int(opt.warmup_steps)
    rcfg.total_steps = total_sched
    rcfg.n_steps = int(n_steps)
    rcfg.restore_best = bool(opt.restore_best)
    rcfg.tol = opt.tol
    return _run_cpp_adaptive(
        _cpp_fit.run_rmsprop_cpp,
        rcfg,
        problem,
        init_z,
        mult,
        bool(opt.lr_multipliers),
        "RMSProp completed",
        "CppRMSProp aborted",
        t0,
    )


class AdaBeliefOptimizer(ReprHTMLMixin):
    """AdaBelief adaptive optimizer (Zhuang et al. 2020; Pille et al. 2026 Eq. 13)."""

    def __init__(
        self,
        lr: float = 1e-2,
        *,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-16,
        weight_decay: float = 0.0,
        max_grad_norm: float = 10.0,
        warmup_steps: int = 0,
        total_steps: Optional[int] = None,
        restore_best: bool = True,
        tol: float = 1e-9,
        lr_multipliers: Optional[Mapping[str, float]] = None,
    ):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = total_steps
        self.restore_best = bool(restore_best)
        self.tol = float(tol)
        self.lr_multipliers: Optional[Dict[str, float]] = (
            {str(k): float(v) for k, v in lr_multipliers.items()}
            if lr_multipliers is not None
            else None
        )

    def run(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any], FitResult]] = None,
        *,
        n_steps: int = 100,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> FitResult:
        init_z = _resolve_init_z(problem, z0)
        mult = _build_lr_mult_vec(problem, init_z.size, self.lr_multipliers)
        total_sched = int(self.total_steps) if self.total_steps is not None else 0
        if callback is None:
            res = _run_cpp_adabelief(
                self, problem, init_z, mult, total_sched, int(n_steps), time.perf_counter()
            )
            if res is not None:
                return res
        m = np.zeros_like(init_z)
        s = np.zeros_like(init_z)

        def _step(z: np.ndarray, g: np.ndarray, lr_t: float, t: int) -> np.ndarray:
            nonlocal m, s
            m = self.beta1 * m + (1.0 - self.beta1) * g
            diff = g - m
            s = self.beta2 * s + (1.0 - self.beta2) * (diff * diff) + self.eps
            m_hat = m / (1.0 - (self.beta1 ** t))
            s_hat = s / (1.0 - (self.beta2 ** t))
            upd = m_hat / (np.sqrt(np.maximum(s_hat, 0.0)) + self.eps)
            if self.weight_decay > 0.0:
                upd = upd + self.weight_decay * z
            return z - (lr_t * mult) * upd

        return _run_adaptive_loop(
            problem, init_z, n_steps=n_steps, base_lr=self.lr, warmup_steps=self.warmup_steps,
            total_sched=total_sched, max_grad_norm=self.max_grad_norm, tol=self.tol,
            restore_best=self.restore_best, step_fn=_step, callback=callback,
            message="AdaBelief completed",
        )

    def _tvb_visual_block_(self):
        details: Dict[str, Any] = {
            "lr": format_value(self.lr),
            "beta1": format_value(self.beta1),
            "beta2": format_value(self.beta2),
            "eps": format_value(self.eps),
            "weight_decay": format_value(self.weight_decay),
            "max_grad_norm": format_value(self.max_grad_norm),
        }
        return VisualBlock(
            "single", (), names="AdaBeliefOptimizer",
            subtitles=f"lr={format_value(self.lr)}, wd={format_value(self.weight_decay)}",
            details=details, status="neutral",
        )


class RMSPropOptimizer(ReprHTMLMixin):
    """RMSProp adaptive optimizer (Tieleman & Hinton 2012; Pille et al. 2026 Eq. 13)."""

    def __init__(
        self,
        lr: float = 1e-3,
        *,
        rho: float = 0.9,
        eps: float = 1e-8,
        momentum: float = 0.0,
        centered: bool = False,
        weight_decay: float = 0.0,
        max_grad_norm: float = 10.0,
        warmup_steps: int = 0,
        total_steps: Optional[int] = None,
        restore_best: bool = True,
        tol: float = 1e-9,
        lr_multipliers: Optional[Mapping[str, float]] = None,
    ):
        self.lr = float(lr)
        self.rho = float(rho)
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.centered = bool(centered)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = total_steps
        self.restore_best = bool(restore_best)
        self.tol = float(tol)
        self.lr_multipliers: Optional[Dict[str, float]] = (
            {str(k): float(v) for k, v in lr_multipliers.items()}
            if lr_multipliers is not None
            else None
        )

    def run(
        self,
        problem: Any,
        z0: Optional[Union[np.ndarray, Mapping[str, Any], FitResult]] = None,
        *,
        n_steps: int = 100,
        callback: Optional[Callable[[int, float, np.ndarray], None]] = None,
    ) -> FitResult:
        init_z = _resolve_init_z(problem, z0)
        mult = _build_lr_mult_vec(problem, init_z.size, self.lr_multipliers)
        total_sched = int(self.total_steps) if self.total_steps is not None else 0
        if callback is None:
            res = _run_cpp_rmsprop(
                self, problem, init_z, mult, total_sched, int(n_steps), time.perf_counter()
            )
            if res is not None:
                return res
        v = np.zeros_like(init_z)
        g_avg = np.zeros_like(init_z)
        buf = np.zeros_like(init_z)

        def _step(z: np.ndarray, g: np.ndarray, lr_t: float, _t: int) -> np.ndarray:
            nonlocal v, g_avg, buf
            v = self.rho * v + (1.0 - self.rho) * (g * g)
            if self.centered:
                g_avg = self.rho * g_avg + (1.0 - self.rho) * g
                denom = np.sqrt(np.maximum(v - g_avg * g_avg, 0.0) + self.eps)
            else:
                denom = np.sqrt(np.maximum(v, 0.0) + self.eps)
            raw_step = g / denom
            buf = self.momentum * buf + raw_step
            upd = buf + self.weight_decay * z if self.weight_decay > 0.0 else buf
            return z - (lr_t * mult) * upd

        return _run_adaptive_loop(
            problem, init_z, n_steps=n_steps, base_lr=self.lr, warmup_steps=self.warmup_steps,
            total_sched=total_sched, max_grad_norm=self.max_grad_norm, tol=self.tol,
            restore_best=self.restore_best, step_fn=_step, callback=callback,
            message="RMSProp completed",
        )

    def _tvb_visual_block_(self):
        details: Dict[str, Any] = {
            "lr": format_value(self.lr),
            "rho": format_value(self.rho),
            "eps": format_value(self.eps),
            "momentum": format_value(self.momentum),
            "centered": self.centered,
            "weight_decay": format_value(self.weight_decay),
        }
        return VisualBlock(
            "single", (), names="RMSPropOptimizer",
            subtitles=f"lr={format_value(self.lr)}, rho={format_value(self.rho)}",
            details=details, status="neutral",
        )
