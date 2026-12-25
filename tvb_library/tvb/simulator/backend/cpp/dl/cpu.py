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

"""NumPy reference interpreter for the 20-op PR #820 training tape.

Supports both ``dtype=np.float32`` (CPU backend) and ``dtype=np.float64``
(central finite-difference gradient oracle). All intermediate reductions,
exponentials, logarithms, and softplus evaluations stay in ``arena.dtype``.

Conventions
-----------
* ``PID_ROPE`` rotates interleaved adjacent pairs ``(2k, 2k + 1)`` along the
  head dimension ``D`` of ``(B, T, H, D)`` using ``theta = (t + t_offset) *
  base_freq ** (-2k / D)``.
* ``PID_CONV2D_3X3`` uses NCHW layout with zero-padding ``pad = 1``, so
  ``H_out = (H_in - 1) // stride + 1`` and ``W_out = (W_in - 1) // stride + 1``.
* ``PID_FOVEA_POLAR`` samples ``img (B, C, H_img, W_img)`` around ``gaze (B, 2)``
  in normalized ``[-1, 1]`` ``(x, y)`` coordinates (``align_corners=True``),
  with ring midpoints ``u = (r + 0.5) / n_rings`` and exponential/linear
  mapping ``r = r_max * expm1(alpha_r * u) / expm1(alpha_r)``.
* ``PID_BOLD_STEP`` uses SoA state layout ``(5, N)``:
  ``state_in = [x, s, f, v, q]`` -> ``state_out = [s', f', v', q', bold]``,
  with smooth positive floor ``0.5 * (u + sqrt(u^2 + 1e-6)) + 1e-3`` and
  classical Friston/Obata readout ``k1 = 7 * E0, k2 = 2, k3 = 2 * E0 - 0.2``.
* ``PID_HAZARD_NLL`` takes logits ``z (B, T)`` and ``obs (B, 2)`` holding
  ``(t_obs, censored)`` per row (where ``t_obs < 0`` gives zero NLL/grad).
"""

from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from . import ops as O

_GELU_C = np.sqrt(2.0 / np.pi)
_BW_K1_FACTOR = 4.3 * 40.3 * 0.04
_BW_K2_FACTOR = 0.5 * 25.0 * 0.04
_BW_K3 = 0.5


def _gelu(x: np.ndarray) -> np.ndarray:
    c = x.dtype.type(_GELU_C)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = x.dtype.type(_GELU_C)
    xs = np.where(np.abs(x) <= 10.0, x, x.dtype.type(0.0))
    u = c * (xs + 0.044715 * xs * xs * xs)
    t = np.tanh(u)
    mid = 0.5 * (1.0 + t) + 0.5 * xs * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * xs * xs)
    out = np.where(x > 10.0, x.dtype.type(1.0), np.where(x < -10.0, x.dtype.type(0.0), mid))
    return np.where(np.isnan(x), x, out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0.0
    z = np.where(pos, np.exp(-np.where(pos, x, 0.0)), np.exp(np.where(pos, 0.0, x)))
    return np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def _bcast_slice(arena: np.ndarray, off: int, n_src: int, n: int) -> np.ndarray:
    src = arena[off : off + n_src]
    if n_src == n:
        return src
    if n % n_src == 0:
        return np.tile(src, n // n_src)
    return src[np.arange(n) % n_src]


def _write_or_acc(dst: np.ndarray, val: np.ndarray, acc: bool) -> None:
    val_dt = np.asarray(val, dtype=dst.dtype)
    if acc:
        dst += val_dt
    else:
        dst[...] = val_dt


def _conv2d_pad_x(x: np.ndarray, H_out: int, W_out: int, stride: int) -> np.ndarray:
    _, _, H_in, W_in = x.shape
    pad_h_hi = max(1, (H_out - 1) * stride + 2 - H_in)
    pad_w_hi = max(1, (W_out - 1) * stride + 2 - W_in)
    return np.pad(x, ((0, 0), (0, 0), (1, pad_h_hi), (1, pad_w_hi)), mode="constant")


def _fovea_offsets(
    n_rings: int, n_rays: int, r_max: float, alpha_r: float, dt: type
) -> tuple[np.ndarray, np.ndarray]:
    u = (np.arange(n_rings, dtype=dt) + dt(0.5)) / dt(max(1, n_rings))
    if alpha_r > 1e-4:
        a = dt(alpha_r)
        # Factor exp(a) so all exp/expm1 arguments are <= 0.
        radii = dt(r_max) * np.exp(a * (u - dt(1.0))) * (-np.expm1(-a * u)) / (-np.expm1(-a))
    elif alpha_r < -1e-4:
        a = dt(alpha_r)
        radii = dt(r_max) * np.expm1(a * u) / np.expm1(a)
    else:
        radii = dt(r_max) * u
    angles = (dt(2.0 * np.pi) / dt(max(1, n_rays))) * np.arange(n_rays, dtype=dt)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    if n_rays > 0:
        if (n_rays & 3) == 0:
            q = n_rays >> 2
            cos_a[0], sin_a[0] = dt(1.0), dt(0.0)
            cos_a[q], sin_a[q] = dt(0.0), dt(1.0)
            cos_a[2 * q], sin_a[2 * q] = dt(-1.0), dt(0.0)
            cos_a[3 * q], sin_a[3 * q] = dt(0.0), dt(-1.0)
        elif (n_rays & 1) == 0:
            h = n_rays >> 1
            cos_a[0], sin_a[0] = dt(1.0), dt(0.0)
            cos_a[h], sin_a[h] = dt(-1.0), dt(0.0)
        else:
            cos_a[0], sin_a[0] = dt(1.0), dt(0.0)
    dx = radii[:, None] * cos_a[None, :]
    dy = radii[:, None] * sin_a[None, :]
    return dx, dy


def _pos_floor(u: np.ndarray, dt: type) -> np.ndarray:
    eps = dt(1.0e-6)
    a = np.abs(u)
    large = a >= dt(1.0e10)
    mid = (a >= dt(1.0)) & (~large)
    a_mid = np.where(mid, a, dt(1.0))
    u_small = np.where(large | mid, dt(0.0), u)
    s_small = np.sqrt(u_small * u_small + eps)
    s_mid = a_mid * np.sqrt(dt(1.0) + (eps / a_mid) / a_mid)
    s = np.where(mid, s_mid, s_small)
    neg = u < dt(0.0)
    u_safe = np.where(large, dt(0.0), u)
    half_pos = np.where(
        neg,
        (dt(0.5) * eps) / np.where(neg, s - u_safe, dt(1.0)),
        dt(0.5) * u_safe + dt(0.5) * s,
    ) + eps
    large_res = np.where(u > dt(0.0), u + eps, eps)
    return np.where(large, large_res, half_pos)


def _pos_floor_grad(u: np.ndarray, dt: type) -> np.ndarray:
    eps = dt(1.0e-6)
    a = np.abs(u)
    large = a >= dt(1.0e10)
    mid = (a >= dt(1.0)) & (~large)
    a_mid = np.where(mid, a, dt(1.0))
    u_small = np.where(large | mid, dt(0.0), u)
    s_small = np.sqrt(u_small * u_small + eps)
    s_mid = a_mid * np.sqrt(dt(1.0) + (eps / a_mid) / a_mid)
    s = np.where(mid, s_mid, s_small)
    neg = u < dt(0.0)
    u_safe = np.where(large, dt(0.0), u)
    s_neg = np.where(neg, s, dt(1.0))
    denom_neg = np.where(neg, s - u_safe, dt(1.0))
    grad = np.where(
        neg,
        ((dt(0.5) * eps) / s_neg) / denom_neg,
        dt(0.5) * (dt(1.0) + u_safe / s),
    )
    large_res = np.where(u > dt(0.0), dt(1.0), dt(0.0))
    return np.where(large, large_res, grad)


def _bold_coeffs(E0: float, dt: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e0 = dt(E0)
    k1 = dt(7.0) * e0
    k2 = dt(2.0)
    k3 = dt(2.0) * e0 - dt(0.2)
    return k1, k2, k3


def _dout_or_ones(arena: np.ndarray, off: int, n: int, dt: type) -> np.ndarray:
    if off != O.NO_BIAS:
        return arena[off : off + n]
    return np.ones(n, dtype=dt)


def _bin_silu_bwd(x: np.ndarray, y: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    s = _sigmoid(y)
    return alpha * x * s * (1.0 + y * (1.0 - s))


_UN_OPS = {
    O.U_TANH: np.tanh,
    O.U_RELU: lambda x: np.maximum(x, 0.0),
    O.U_GELU: _gelu,
    O.U_SIGMOID: _sigmoid,
    O.U_SILU: lambda x: x * _sigmoid(x),
    O.U_EXP: np.exp,
    O.U_LOG: np.log,
    O.U_SQUARE: lambda x: x * x,
    O.U_SQRT: np.sqrt,
    O.U_SOFTPLUS: _softplus,
}

_BIN_OPS = {
    O.B_ADD: lambda x, y, a: x if a == 0.0 else x + a * y,
    O.B_SUB: lambda x, y, a: x if a == 0.0 else x - a * y,
    O.B_MUL: lambda x, y, a: a * x * y,
    O.B_DIV: lambda x, y, a: a * x / y,
    O.B_TANH_BWD: lambda x, y, a: a * x * (1.0 - y * y),
    O.B_RELU_BWD: lambda x, y, a: np.where(np.isnan(y), y, np.where(y > 0.0, a * x, x.dtype.type(0.0))),
    O.B_GELU_BWD: lambda x, y, a: a * x * _gelu_grad(y),
    O.B_SIG_BWD: lambda x, y, a: a * x * y * (1.0 - y),
    O.B_SILU_BWD: _bin_silu_bwd,
    O.B_SOFTPLUS_BWD: lambda x, y, a: a * x * _sigmoid(y),
}


def _op_un(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    f = O.bits_f
    oa, oc, n, op_flags, al, be = a[:6]
    alpha = dt(f(al))
    beta = dt(f(be))
    acc = (op_flags & O.ACC) != 0
    op = op_flags & 0xFF
    if op == O.U_AFFINE:
        if math.isclose(float(alpha), 0.0, abs_tol=0.0):
            r = np.full(n, beta, dtype=dt)
        else:
            r = alpha * arena[oa : oa + n] + beta
    else:
        fn = _UN_OPS.get(op)
        if fn is None:
            raise ValueError(f"Unknown UN sub-op {op}")
        r = fn(arena[oa : oa + n])
    _write_or_acc(arena[oc : oc + n], r, acc)


def _op_bin(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    f = O.bits_f
    oa, ob, oc, n, op_flags, nb, al, na = a[:8]
    alpha = dt(f(al))
    acc = (op_flags & O.ACC) != 0
    op = op_flags & 0xFF
    fn = _BIN_OPS.get(op)
    if fn is None:
        raise ValueError(f"Unknown BIN sub-op {op}")
    x = _bcast_slice(arena, oa, na or n, n)
    y = _bcast_slice(arena, ob, nb or n, n)
    _write_or_acc(arena[oc : oc + n], fn(x, y, alpha), acc)


def _op_ln(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    f = O.bits_f
    ox, og, ob, oy, os_, rows, cols, eps_bits = a[:8]
    eps = dt(O.LN_EPS if eps_bits == 0 else f(eps_bits))
    x = arena[ox : ox + rows * cols].reshape(rows, cols)
    mu = x.mean(axis=1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=1, keepdims=True)
    rs = 1.0 / np.sqrt(var + eps)
    gamma = arena[og : og + cols] if og != O.NO_BIAS else np.ones(cols, dtype=dt)
    beta = arena[ob : ob + cols] if ob != O.NO_BIAS else np.zeros(cols, dtype=dt)
    y = (x - mu) * rs * gamma + beta
    arena[oy : oy + rows * cols] = y.reshape(-1).astype(dt)
    st = arena[os_ : os_ + 2 * rows].reshape(rows, 2)
    st[:, 0] = mu[:, 0]
    st[:, 1] = rs[:, 0]


def _op_ln_bwd(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    ox, og, ody, odx_or_odg, ostats, rows, cols, mode, acc, odb = a[:10]
    x = arena[ox : ox + rows * cols].reshape(rows, cols)
    st = arena[ostats : ostats + 2 * rows].reshape(rows, 2)
    dy = arena[ody : ody + rows * cols].reshape(rows, cols)
    xh = (x - st[:, :1]) * st[:, 1:2]
    if mode == 0:
        gamma = arena[og : og + cols] if og != O.NO_BIAS else np.ones(cols, dtype=dt)
        g = dy * gamma
        dx = st[:, 1:2] * (
            g - g.mean(axis=1, keepdims=True) - xh * (g * xh).mean(axis=1, keepdims=True)
        )
        _write_or_acc(arena[odx_or_odg : odx_or_odg + rows * cols], dx.reshape(-1), bool(acc))
        return
    if mode == 1:
        if odx_or_odg != O.NO_BIAS:
            _write_or_acc(arena[odx_or_odg : odx_or_odg + cols], (dy * xh).sum(axis=0), bool(acc))
        if odb != O.NO_BIAS:
            _write_or_acc(arena[odb : odb + cols], dy.sum(axis=0), bool(acc))
        return
    raise ValueError(f"Unknown LN_BWD mode {mode}")


def _smax_causal_mask(rows: int, cols: int, seq_q: int) -> np.ndarray:
    sq = seq_q if seq_q > 0 else cols
    r_idx = np.arange(rows)[:, None] % sq
    c_idx = np.arange(cols)[None, :]
    return c_idx > r_idx


def _op_smax(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_flags, ox_or_oy, oy_or_ody, odx, rows, cols, sc_bits, seq_q, acc = a[:9]
    mode = mode_flags & 1
    scale = dt(O.bits_f(sc_bits))
    masked = _smax_causal_mask(rows, cols, seq_q) if (mode_flags & O.SMAX_CAUSAL) != 0 else None
    if mode == 0:
        x = arena[ox_or_oy : ox_or_oy + rows * cols].reshape(rows, cols) * scale
        if masked is not None:
            x_eff = np.where(masked, dt(-np.inf), x)
            valid_mask = ~masked
            valid_cnt = np.maximum(1, valid_mask.sum(axis=1, keepdims=True)).astype(dt)
        else:
            x_eff = x
            valid_mask = np.ones_like(x, dtype=bool)
            valid_cnt = np.full((rows, 1), dt(cols), dtype=dt)
        has_nan = np.any(np.isnan(x_eff) & valid_mask, axis=1, keepdims=True)
        mx = np.max(np.where(valid_mask, x_eff, dt(-np.inf)), axis=1, keepdims=True)
        all_neginf = (~has_nan) & np.isneginf(mx)
        has_posinf = (~has_nan) & np.isposinf(mx)
        is_posinf = valid_mask & np.isposinf(x_eff)
        n_posinf = np.maximum(1, is_posinf.sum(axis=1, keepdims=True)).astype(dt)
        finite_row = (~has_nan) & (~all_neginf) & (~has_posinf)
        mx_safe = np.where(finite_row, mx, dt(0.0))
        x_shift = np.where(valid_mask & finite_row, x_eff - mx_safe, dt(-np.inf))
        e = np.where(valid_mask & finite_row, np.exp(x_shift), dt(0.0))
        s = e.sum(axis=1, keepdims=True)
        bad_sum = finite_row & ((~(s > dt(0.0))) | (~np.isfinite(s)))
        uni = dt(1.0) / valid_cnt
        s_safe = np.where(finite_row & (~bad_sum), s, dt(1.0))
        y = np.where(valid_mask & finite_row & (~bad_sum), e / s_safe, dt(0.0))
        y = np.where(valid_mask & (all_neginf | bad_sum), uni, y)
        y = np.where(valid_mask & has_posinf, np.where(is_posinf, dt(1.0) / n_posinf, dt(0.0)), y)
        y = np.where(valid_mask & has_nan, dt(np.nan), y)
        arena[oy_or_ody : oy_or_ody + rows * cols] = y.reshape(-1).astype(dt)
        return
    y = arena[ox_or_oy : ox_or_oy + rows * cols].reshape(rows, cols)
    dy = arena[oy_or_ody : oy_or_ody + rows * cols].reshape(rows, cols)
    if masked is not None:
        y_eff = np.where(masked, 0.0, y)
        dot = (dy * y_eff).sum(axis=1, keepdims=True)
        dx = np.where(masked, 0.0, scale * y_eff * (dy - dot))
    else:
        dx = scale * y * (dy - (dy * y).sum(axis=1, keepdims=True))
    _write_or_acc(arena[odx : odx + rows * cols], dx.reshape(-1), bool(acc))


def _op_gemm(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    oa, ob, oc, M, N, K, batch, fl, al_bits = a[:9]
    alpha = dt(O.bits_f(al_bits))
    bA = 1 if (fl & O.G_BCAST_A) else batch
    bB = 1 if (fl & O.G_BCAST_B) else batch
    A = arena[oa : oa + bA * M * K]
    A = A.reshape(bA, K, M).transpose(0, 2, 1) if (fl & O.G_TA) else A.reshape(bA, M, K)
    B = arena[ob : ob + bB * K * N]
    B = B.reshape(bB, N, K).transpose(0, 2, 1) if (fl & O.G_TB) else B.reshape(bB, K, N)
    R = alpha * np.matmul(A, B)
    C = arena[oc : oc + batch * M * N].reshape(batch, M, N)
    _write_or_acc(C, R, bool(fl & O.G_ACC))


def _op_rope(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    ox, oy, B, T, H, D, base_freq_bits, mode_acc, t_offset = a[:9]
    mode = mode_acc & 1
    acc = (mode_acc & O.ACC) != 0
    half = D // 2
    if B == 0 or T == 0 or H == 0 or D == 0:
        return
    dst = arena[oy : oy + B * T * H * D].reshape(B, T, H, D)
    if half == 0:
        if not acc:
            dst[..., D - 1] = dt(0.0)
        return
    base_freq = dt(10000.0 if base_freq_bits == 0 else O.bits_f(base_freq_bits))
    k = np.arange(half, dtype=dt)
    inv_freq = np.power(base_freq, -2.0 * k / dt(D))
    theta = (np.arange(T, dtype=dt) + dt(t_offset))[:, None] * inv_freq[None, :]
    cs = np.cos(theta)[None, :, None, :]
    sn = np.sin(theta)[None, :, None, :]
    x_arr = arena[ox : ox + B * T * H * D].reshape(B, T, H, D)
    x0, x1 = x_arr[..., : 2 * half : 2], x_arr[..., 1 : 2 * half : 2]
    if mode == 0:
        r0 = x0 * cs - x1 * sn
        r1 = x0 * sn + x1 * cs
    else:
        r0 = x0 * cs + x1 * sn
        r1 = -x0 * sn + x1 * cs
    if acc:
        dst[..., : 2 * half : 2] += np.asarray(r0, dtype=dt)
        dst[..., 1 : 2 * half : 2] += np.asarray(r1, dtype=dt)
    else:
        dst[..., : 2 * half : 2] = np.asarray(r0, dtype=dt)
        dst[..., 1 : 2 * half : 2] = np.asarray(r1, dtype=dt)
        if (D & 1) != 0:
            dst[..., D - 1] = dt(0.0)


def _xfer_emb_gather(a, arena: np.ndarray, dt: type) -> None:
    _, src_a, src_idx, out_off, n_elems, table_V, dim_D, acc = a[:8]
    idx_raw = arena[src_idx : src_idx + n_elems]
    idx_round = np.round(idx_raw)
    valid = np.isfinite(idx_raw) & (idx_round >= 0.0) & (idx_round < float(table_V))
    idx = np.where(valid, idx_round, 0.0).astype(np.int64)
    valid = valid & (idx >= 0) & (idx < table_V)
    table = arena[src_a : src_a + table_V * dim_D].reshape(table_V, dim_D)
    safe_idx = np.clip(idx, 0, max(0, table_V - 1))
    gathered = np.where(valid[:, None], table[safe_idx], dt(0.0))
    _write_or_acc(arena[out_off : out_off + n_elems * dim_D], gathered.reshape(-1), bool(acc))


def _xfer_emb_scatter(a, arena: np.ndarray, dt: type) -> None:
    _, src_a, src_idx, out_off, n_elems, table_V, dim_D, acc = a[:8]
    dy = arena[src_a : src_a + n_elems * dim_D].reshape(n_elems, dim_D)
    idx_raw = arena[src_idx : src_idx + n_elems]
    idx_round = np.round(idx_raw)
    valid = np.isfinite(idx_raw) & (idx_round >= 0.0) & (idx_round < float(table_V))
    idx = np.where(valid, idx_round, 0.0).astype(np.int64)
    valid = valid & (idx >= 0) & (idx < table_V)
    d_tab = np.zeros((table_V, dim_D), dtype=dt)
    if np.any(valid):
        np.add.at(d_tab, idx[valid], dy[valid])
    _write_or_acc(arena[out_off : out_off + table_V * dim_D], d_tab.reshape(-1), bool(acc))


def _op_xfer_emb(a, static: np.ndarray, arena: np.ndarray, mf, out: np.ndarray, dt: type) -> None:
    mode, src_a, _, out_off, n_elems, _, _, acc = a[:8]
    if mode == O.X_STATIC_TO_SIM:
        arena[out_off : out_off + n_elems] = static[src_a : src_a + n_elems]
    elif mode == O.X_SIM_TO_OUT:
        out[out_off : out_off + n_elems] = arena[src_a : src_a + n_elems]
    elif mode == O.X_SIM_TO_SIM:
        _write_or_acc(arena[out_off : out_off + n_elems], arena[src_a : src_a + n_elems].copy(), bool(acc))
    elif mode == O.X_EMB_GATHER:
        _xfer_emb_gather(a, arena, dt)
    elif mode == O.X_EMB_SCATTER_ADD:
        _xfer_emb_scatter(a, arena, dt)
    else:
        raise ValueError(f"Unknown XFER_EMB mode {mode}")


def _op_xent(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    ol, olab, odl, oloss, rows, cols, sc_bits = a[:7]
    if rows <= 0 or cols <= 0:
        return
    scale = dt(O.bits_f(sc_bits))
    z = arena[ol : ol + rows * cols].reshape(rows, cols)
    lab_raw = arena[olab : olab + rows]
    lab_round = np.round(lab_raw)
    valid = np.isfinite(lab_raw) & (lab_round >= 0.0) & (lab_round < float(cols))
    safe_lab = np.where(valid, lab_round, 0.0).astype(np.int64)
    valid = valid & (safe_lab >= 0) & (safe_lab < cols)
    safe_lab = np.where(valid, safe_lab, 0)
    idx = np.arange(rows)
    has_nan = np.any(np.isnan(z), axis=1, keepdims=True)
    mx = np.max(z, axis=1, keepdims=True)
    all_neginf = (~has_nan) & np.isneginf(mx)
    has_posinf = (~has_nan) & np.isposinf(mx)
    is_posinf = np.isposinf(z)
    n_posinf = np.maximum(1, is_posinf.sum(axis=1, keepdims=True)).astype(dt)
    finite_row = (~has_nan) & (~all_neginf) & (~has_posinf)
    mx_safe = np.where(finite_row, mx, dt(0.0))
    zm = np.where(finite_row, z - mx_safe, dt(-np.inf))
    e = np.where(finite_row, np.exp(zm), dt(0.0))
    s = e.sum(axis=1, keepdims=True)
    bad_sum = finite_row & ((~(s > dt(0.0))) | (~np.isfinite(s)))
    uni = dt(1.0) / dt(cols)
    log_cols = np.log(dt(cols))
    s_safe = np.where(finite_row & (~bad_sum), s, dt(1.0))
    p = np.where(finite_row & (~bad_sum), e / s_safe, dt(0.0))
    p = np.where(all_neginf | bad_sum, uni, p)
    p = np.where(has_posinf, np.where(is_posinf, dt(1.0) / n_posinf, dt(0.0)), p)
    loss_fin = np.log(s_safe[:, 0]) - zm[idx, safe_lab]
    lab_pinf = is_posinf[idx, safe_lab]
    loss_pinf = np.where(lab_pinf, np.log(n_posinf[:, 0]), dt(np.inf))
    loss = np.where(all_neginf[:, 0] | bad_sum[:, 0], log_cols, loss_fin)
    loss = np.where(has_posinf[:, 0], loss_pinf, loss)
    loss = np.where(has_nan[:, 0], dt(np.nan), loss)
    arena[oloss : oloss + rows] = np.where(valid, loss, dt(0.0)).astype(dt)
    d = p.copy()
    d[idx, safe_lab] -= dt(1.0)
    d = np.where(has_nan, dt(np.nan), d)
    d[~valid, :] = dt(0.0)
    arena[odl : odl + rows * cols] = (d * scale).reshape(-1).astype(dt)


def _op_red_axis(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    oi, oo, outer, axis_len, inner, acc, al_bits = a[:7]
    alpha = dt(O.bits_f(al_bits))
    arr = arena[oi : oi + outer * axis_len * inner].reshape(outer, axis_len, inner)
    _write_or_acc(arena[oo : oo + outer * inner], (alpha * arr.sum(axis=1)).reshape(-1), bool(acc))


def _op_transpose(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    ox, oy, D0, D1, D2, D3, acc = a[:7]
    n = D0 * D1 * D2 * D3
    x_t = arena[ox : ox + n].reshape(D0, D1, D2, D3).transpose(0, 2, 1, 3).reshape(-1)
    _write_or_acc(arena[oy : oy + n], x_t, bool(acc))


def _op_adamw(a, static, arena: np.ndarray, mf: np.ndarray, out, dt: type) -> None:
    ow, og, om, ov, n, lr_b, b1_b, b2_b, eps_b, wd_b, bc1_b, bc2_b = a[:12]
    lr, b1, b2, eps, wd, bc1, bc2 = (
        dt(O.bits_f(u)) for u in (lr_b, b1_b, b2_b, eps_b, wd_b, bc1_b, bc2_b)
    )
    g = arena[og : og + n]
    m = mf[om : om + n]
    v = mf[ov : ov + n]
    m[...] = b1 * m + (1.0 - b1) * g
    v[...] = b2 * v + (1.0 - b2) * g * g
    w = arena[ow : ow + n]
    w -= (lr * ((m * bc1) / (np.sqrt(v * bc2) + eps) + wd * w)).astype(dt)


def _conv2d_fwd(arena: np.ndarray, a, H_out: int, W_out: int, acc: bool, dt: type) -> None:
    _, ox, oW, ob, oy, B, C_in, H_in, W_in, C_out, stride = a[:11]
    x = arena[ox : ox + B * C_in * H_in * W_in].reshape(B, C_in, H_in, W_in)
    W = arena[oW : oW + C_out * C_in * 9].reshape(C_out, C_in, 3, 3)
    xp = _conv2d_pad_x(x, H_out, W_out, stride)
    y_out = np.zeros((B, C_out, H_out, W_out), dtype=dt)
    if ob != O.NO_BIAS:
        y_out[...] = arena[ob : ob + C_out][None, :, None, None]
    for kh in range(3):
        h_sl = slice(kh, kh + H_out * stride, stride)
        for kw in range(3):
            w_sl = slice(kw, kw + W_out * stride, stride)
            y_out += np.einsum("bchw,oc->bohw", xp[:, :, h_sl, w_sl], W[:, :, kh, kw])
    _write_or_acc(arena[oy : oy + B * C_out * H_out * W_out], y_out.reshape(-1), acc)


def _conv2d_dx(arena: np.ndarray, a, H_out: int, W_out: int, acc: bool, dt: type) -> None:
    _, ox, oW, _, oy, B, C_in, H_in, W_in, C_out, stride = a[:11]
    dy = arena[oy : oy + B * C_out * H_out * W_out].reshape(B, C_out, H_out, W_out)
    W = arena[oW : oW + C_out * C_in * 9].reshape(C_out, C_in, 3, 3)
    pad_h_hi = max(1, (H_out - 1) * stride + 2 - H_in)
    pad_w_hi = max(1, (W_out - 1) * stride + 2 - W_in)
    dx_pad = np.zeros((B, C_in, H_in + 1 + pad_h_hi, W_in + 1 + pad_w_hi), dtype=dt)
    for kh in range(3):
        h_sl = slice(kh, kh + H_out * stride, stride)
        for kw in range(3):
            w_sl = slice(kw, kw + W_out * stride, stride)
            dx_pad[:, :, h_sl, w_sl] += np.einsum("bohw,oc->bchw", dy, W[:, :, kh, kw])
    _write_or_acc(arena[ox : ox + B * C_in * H_in * W_in], dx_pad[:, :, 1 : 1 + H_in, 1 : 1 + W_in].reshape(-1), acc)


def _conv2d_dw(arena: np.ndarray, a, H_out: int, W_out: int, acc: bool, dt: type) -> None:
    _, ox, oW, ob, oy, B, C_in, H_in, W_in, C_out, stride = a[:11]
    x = arena[ox : ox + B * C_in * H_in * W_in].reshape(B, C_in, H_in, W_in)
    dy = arena[oy : oy + B * C_out * H_out * W_out].reshape(B, C_out, H_out, W_out)
    xp = _conv2d_pad_x(x, H_out, W_out, stride)
    dW = np.zeros((C_out, C_in, 3, 3), dtype=dt)
    for kh in range(3):
        h_sl = slice(kh, kh + H_out * stride, stride)
        for kw in range(3):
            w_sl = slice(kw, kw + W_out * stride, stride)
            dW[:, :, kh, kw] = np.einsum("bohw,bchw->oc", dy, xp[:, :, h_sl, w_sl])
    _write_or_acc(arena[oW : oW + C_out * C_in * 9], dW.reshape(-1), acc)
    if ob != O.NO_BIAS:
        _write_or_acc(arena[ob : ob + C_out], dy.sum(axis=(0, 2, 3)), acc)


def _op_conv2d_3x3(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, _, _, _, _, _, _, H_in, W_in, _, stride = a[:11]
    mode = mode_acc & 0xFF
    acc = (mode_acc & O.ACC) != 0
    H_out = (H_in - 1) // stride + 1
    W_out = (W_in - 1) // stride + 1
    if mode == 0:
        _conv2d_fwd(arena, a, H_out, W_out, acc, dt)
    elif mode == 1:
        _conv2d_dx(arena, a, H_out, W_out, acc, dt)
    elif mode == 2:
        _conv2d_dw(arena, a, H_out, W_out, acc, dt)
    else:
        raise ValueError(f"Unknown CONV2D_3X3 mode {mode}")


def _op_maxpool2d_2x2(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, ox, oy, oidx, B_C, H_in, W_in = a[:7]
    mode = mode_acc & 0xFF
    acc = (mode_acc & O.ACC) != 0
    H_out, W_out = H_in // 2, W_in // 2
    He, We = H_out * 2, W_out * 2
    if mode == 0:
        if H_out == 0 or W_out == 0:
            return
        x = arena[ox : ox + B_C * H_in * W_in].reshape(B_C, H_in, W_in)
        x_blocks = x[:, :He, :We].reshape(B_C, H_out, 2, W_out, 2).transpose(0, 1, 3, 2, 4).reshape(B_C, H_out, W_out, 4)
        # Match C++/Vulkan exec_pid_maxpool2d_2x2: propagate last NaN when present, else first max.
        nan_mask = np.isnan(x_blocks)
        has_nan = np.any(nan_mask, axis=-1)
        last_nan_idx = 3 - np.argmax(nan_mask[..., ::-1], axis=-1)
        local_idx = np.where(has_nan, last_nan_idx, np.argmax(x_blocks, axis=-1))
        y_val = np.take_along_axis(x_blocks, local_idx[..., None], axis=-1)[..., 0]
        _write_or_acc(arena[oy : oy + B_C * H_out * W_out], y_val.reshape(-1), acc)
        arena[oidx : oidx + B_C * H_out * W_out] = local_idx.reshape(-1).astype(dt)
        return
    if mode == 1:
        dx = np.zeros((B_C, H_in, W_in), dtype=dt)
        if H_out > 0 and W_out > 0:
            dy = arena[oy : oy + B_C * H_out * W_out].reshape(B_C, H_out, W_out)
            idx_raw = arena[oidx : oidx + B_C * H_out * W_out]
            idx_r = np.round(idx_raw)
            valid = np.isfinite(idx_raw) & (idx_r >= 0.0) & (idx_r < 4.0)
            local_idx = np.where(valid, idx_r, -1.0).astype(np.int64).reshape(B_C, H_out, W_out)
            for dh in range(2):
                for dw in range(2):
                    dx[:, dh:He:2, dw:We:2] = np.where(local_idx == (dh * 2 + dw), dy, dt(0.0))
        _write_or_acc(arena[ox : ox + B_C * H_in * W_in], dx.reshape(-1), acc)
        return
    raise ValueError(f"Unknown MAXPOOL2D_2X2 mode {mode}")


def _fovea_gather_corner(
    yi: np.ndarray, xi: np.ndarray, img_arr: np.ndarray, in_grid: np.ndarray, dt: type
) -> np.ndarray:
    B, C, H_img, W_img = img_arr.shape
    valid = in_grid & (yi >= 0) & (yi < H_img) & (xi >= 0) & (xi < W_img)
    ys = np.clip(yi, 0, max(0, H_img - 1))[:, None, :, :]
    xs = np.clip(xi, 0, max(0, W_img - 1))[:, None, :, :]
    b_idx = np.arange(B)[:, None, None, None]
    c_idx = np.arange(C)[None, :, None, None]
    return np.where(valid[:, None, :, :], img_arr[b_idx, c_idx, ys, xs], dt(0.0))


def _fovea_grid(
    arena: np.ndarray, ogaze: int, B: int, H_img: int, W_img: int, n_rings: int, n_rays: int,
    r_max: float, alpha_r: float, dt: type,
):
    dx_off, dy_off = _fovea_offsets(n_rings, n_rays, r_max, alpha_r, dt)
    gaze = arena[ogaze : ogaze + B * 2].reshape(B, 2)
    scale_x = dt(0.5 * (W_img - 1)) if W_img > 1 else dt(0.0)
    scale_y = dt(0.5 * (H_img - 1)) if H_img > 1 else dt(0.0)
    px = (gaze[:, 0:1, None] + dx_off[None, :, :] + 1.0) * scale_x
    py = (gaze[:, 1:2, None] + dy_off[None, :, :] + 1.0) * scale_y
    in_grid = (px > -1.0) & (px < dt(W_img)) & (py > -1.0) & (py < dt(H_img))
    px_s = np.where(in_grid, px, dt(0.0))
    py_s = np.where(in_grid, py, dt(0.0))
    x0 = np.floor(px_s).astype(np.int64)
    y0 = np.floor(py_s).astype(np.int64)
    fx = px_s - x0.astype(dt)
    fy = py_s - y0.astype(dt)
    return in_grid, x0, y0, fx, fy, scale_x, scale_y


def _fovea_dimg(
    arena: np.ndarray, oout: int, odest: int, B: int, C: int, H_img: int, W_img: int,
    n_rings: int, n_rays: int, in_grid: np.ndarray, x0: np.ndarray, y0: np.ndarray,
    fx: np.ndarray, fy: np.ndarray, acc: bool, dt: type,
) -> None:
    dout = arena[oout : oout + B * C * n_rings * n_rays].reshape(B, C, n_rings, n_rays)
    d_img = np.zeros((B, C, H_img, W_img), dtype=dt)
    om_fx, om_fy = 1.0 - fx[:, None, :, :], 1.0 - fy[:, None, :, :]
    fx_b, fy_b = fx[:, None, :, :], fy[:, None, :, :]
    b_idx = np.broadcast_to(np.arange(B)[:, None, None, None], dout.shape)
    c_idx = np.broadcast_to(np.arange(C)[None, :, None, None], dout.shape)
    for yi, xi, wt in (
        (y0, x0, om_fy * om_fx),
        (y0, x0 + 1, om_fy * fx_b),
        (y0 + 1, x0, fy_b * om_fx),
        (y0 + 1, x0 + 1, fy_b * fx_b),
    ):
        valid = np.broadcast_to((in_grid & (yi >= 0) & (yi < H_img) & (xi >= 0) & (xi < W_img))[:, None, :, :], dout.shape)
        if np.any(valid):
            yi_b = np.broadcast_to(yi[:, None, :, :], dout.shape)[valid]
            xi_b = np.broadcast_to(xi[:, None, :, :], dout.shape)[valid]
            np.add.at(d_img, (b_idx[valid], c_idx[valid], yi_b, xi_b), (dout * wt)[valid])
    _write_or_acc(arena[odest : odest + B * C * H_img * W_img], d_img.reshape(-1), acc)


def _op_fovea_polar(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, oimg, ogaze, oout, odest, B, C, H_img, W_img, n_rr, rm_b, ar_b = a[:12]
    mode = mode_acc & 0xFF
    acc = (mode_acc & O.ACC) != 0
    n_rings, n_rays = n_rr & 0xFFFF, (n_rr >> 16) & 0xFFFF
    in_grid, x0, y0, fx, fy, scale_x, scale_y = _fovea_grid(
        arena, ogaze, B, H_img, W_img, n_rings, n_rays, O.bits_f(rm_b), O.bits_f(ar_b), dt
    )
    if mode == 2:
        _fovea_dimg(arena, oout, odest, B, C, H_img, W_img, n_rings, n_rays, in_grid, x0, y0, fx, fy, acc, dt)
        return
    if mode not in (0, 1):
        raise ValueError(f"Unknown FOVEA_POLAR mode {mode}")
    img = arena[oimg : oimg + B * C * H_img * W_img].reshape(B, C, H_img, W_img)
    v00 = _fovea_gather_corner(y0, x0, img, in_grid, dt)
    v01 = _fovea_gather_corner(y0, x0 + 1, img, in_grid, dt)
    v10 = _fovea_gather_corner(y0 + 1, x0, img, in_grid, dt)
    v11 = _fovea_gather_corner(y0 + 1, x0 + 1, img, in_grid, dt)
    om_fx, om_fy = 1.0 - fx[:, None, :, :], 1.0 - fy[:, None, :, :]
    fx_b, fy_b = fx[:, None, :, :], fy[:, None, :, :]
    if mode == 0:
        y_out = om_fy * om_fx * v00 + om_fy * fx_b * v01 + fy_b * om_fx * v10 + fy_b * fx_b * v11
        _write_or_acc(arena[oout : oout + B * C * n_rings * n_rays], y_out.reshape(-1), acc)
    else:
        dout = arena[oout : oout + B * C * n_rings * n_rays].reshape(B, C, n_rings, n_rays)
        dgx = (dout * (om_fy * (v01 - v00) + fy_b * (v11 - v10))).sum(axis=(1, 2, 3)) * scale_x
        dgy = (dout * (om_fx * (v10 - v00) + fx_b * (v11 - v01))).sum(axis=(1, 2, 3)) * scale_y
        _write_or_acc(arena[odest : odest + B * 2], np.stack([dgx, dgy], axis=1).reshape(-1), acc)


def _op_conn_kl(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, omu, olv, omu0, olv0, oout_or_odout, odmu, odlv, n, sc_b = a[:10]
    mode, acc, scale = mode_acc & 3, (mode_acc & O.ACC) != 0, dt(O.bits_f(sc_b))
    if mode not in (0, 1, 2):
        raise ValueError(f"Unknown CONN_KL mode {mode}")
    mu, lv = arena[omu : omu + n], arena[olv : olv + n]
    mu0 = arena[omu0 : omu0 + n] if omu0 != O.NO_BIAS else np.zeros(n, dtype=dt)
    lv0 = arena[olv0 : olv0 + n] if olv0 != O.NO_BIAS else np.zeros(n, dtype=dt)
    with np.errstate(over="ignore", invalid="ignore"):
        d = lv - lv0
    if mode == 0:
        diff = mu - mu0
        small = np.abs(d) < dt(0.25)
        d_s = np.where(small, d, dt(0.0))
        taylor = d_s * d_s * (
            dt(0.5) + d_s * (dt(1.0 / 6.0) + d_s * (dt(1.0 / 24.0) + d_s * (dt(1.0 / 120.0)
            + d_s * (dt(1.0 / 720.0) + d_s * (dt(1.0 / 5040.0) + d_s * (dt(1.0 / 40320.0)
            + d_s * (dt(1.0 / 362880.0) + d_s * (dt(1.0 / 3628800.0) + d_s * (dt(1.0 / 39916800.0)
            + d_s * (dt(1.0 / 479001600.0) + d_s * dt(1.0 / 6227020800.0)))))))))))
        )
        with np.errstate(over="ignore", invalid="ignore"):
            var_kl = np.where(small, taylor, np.expm1(d) - d)
            mean_kl = np.where((diff == dt(0.0)) & np.isfinite(lv0), dt(0.0), (diff * diff) * np.exp(-lv0))
            kl = scale * dt(0.5) * (var_kl + mean_kl)
        _write_or_acc(arena[oout_or_odout : oout_or_odout + n], kl, acc)
        return
    w = scale * _dout_or_ones(arena, oout_or_odout, n, dt)
    if mode == 1:
        if odmu != O.NO_BIAS:
            with np.errstate(over="ignore", invalid="ignore"):
                dmu = mu - mu0
                g_mu = np.where(
                    (dmu == dt(0.0)) & np.isfinite(lv0) & np.isfinite(w),
                    dt(0.0),
                    w * dmu * np.exp(-lv0),
                )
                _write_or_acc(arena[odmu : odmu + n], g_mu, acc)
        if odlv != O.NO_BIAS:
            with np.errstate(over="ignore", invalid="ignore"):
                _write_or_acc(arena[odlv : odlv + n], w * dt(0.5) * np.expm1(d), acc)
        return
    # mode == 2: prior gradients dKL/dmu0 and dKL/dlv0
    with np.errstate(over="ignore", invalid="ignore"):
        dmu = mu - mu0
        inv_v0 = np.exp(-lv0)
        if odmu != O.NO_BIAS:
            g_mu0 = np.where(
                (dmu == dt(0.0)) & np.isfinite(lv0) & np.isfinite(w),
                dt(0.0),
                -(w * dmu * inv_v0),
            )
            _write_or_acc(arena[odmu : odmu + n], g_mu0, acc)
        if odlv != O.NO_BIAS:
            dmu_sq_term = np.where(
                (dmu == dt(0.0)) & np.isfinite(lv0),
                dt(0.0),
                (dmu * dmu) * inv_v0,
            )
            g_lv0 = -dt(0.5) * w * (np.expm1(d) + dmu_sq_term)
            _write_or_acc(arena[odlv : odlv + n], g_lv0, acc)


def _op_hazard_nll(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, oz, oobs, oout_or_odout, odz, B, T, sc_b = a[:8]
    if B == 0 or T == 0:
        return
    mode, acc, scale = mode_acc & 1, (mode_acc & O.ACC) != 0, dt(O.bits_f(sc_b))
    z = arena[oz : oz + B * T].reshape(B, T)
    obs_pair = arena[oobs : oobs + 2 * B].reshape(B, 2)
    t_obs_raw = obs_pair[:, 0]
    t_obs_round = np.round(t_obs_raw)
    valid_row = np.isfinite(t_obs_raw) & (t_obs_round >= 0.0)
    t_max = max(0, T - 1)
    t_obs_clipped = np.where(valid_row, np.minimum(t_obs_round, float(t_max)), 0.0)
    t_end = t_obs_clipped.astype(np.int64)[:, None]
    censored = obs_pair[:, 1] > 0.5
    t_idx = np.arange(T)[None, :]
    before_end = valid_row[:, None] & (t_idx < t_end)
    at_end = valid_row[:, None] & (t_idx == t_end)
    if mode == 0:
        sp_pos, sp_neg = _softplus(z), _softplus(-z)
        sp_end = np.where(censored[:, None], sp_pos, sp_neg)
        nll = scale * (np.where(before_end, sp_pos, dt(0.0)).sum(axis=1) + np.where(at_end, sp_end, dt(0.0)).sum(axis=1))
        _write_or_acc(arena[oout_or_odout : oout_or_odout + B], nll, acc)
        return
    dout = _dout_or_ones(arena, oout_or_odout, B, dt)[:, None]
    sig_pos, sig_neg = _sigmoid(z), _sigmoid(-z)
    g_end = np.where(censored[:, None], sig_pos, -sig_neg)
    dz = scale * dout * np.where(before_end, sig_pos, np.where(at_end, g_end, dt(0.0)))
    _write_or_acc(arena[odz : odz + B * T], dz.reshape(-1), acc)


def _op_expected_rt(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, oz, oout_or_odout, odz, B, T, t0_b, dt_rt_b = a[:8]
    mode, acc = mode_acc & 1, (mode_acc & O.ACC) != 0
    t0_v, dt_rt = dt(O.bits_f(t0_b)), dt(O.bits_f(dt_rt_b))
    z = arena[oz : oz + B * T].reshape(B, T)
    h = _sigmoid(z)
    one_m_h = _sigmoid(-z)
    S = np.empty((B, T + 1), dtype=dt)
    S[:, 0] = 1.0
    for t in range(T):
        S[:, t + 1] = S[:, t] * one_m_h[:, t]
    if mode == 0:
        _write_or_acc(arena[oout_or_odout : oout_or_odout + B], t0_v + dt_rt * S[:, 1:].sum(axis=1), acc)
        return
    dout = _dout_or_ones(arena, oout_or_odout, B, dt)[:, None]
    suf = np.cumsum(S[:, 1:][:, ::-1], axis=1)[:, ::-1]
    _write_or_acc(arena[odz : odz + B * T], (-dout * dt_rt * h * suf).reshape(-1), acc)


def _op_rl_lik(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, ologits, oact_adv, oout_or_odout, odlogits, B, A, ent_b, sc_b = a[:9]
    mode, acc = mode_acc & 1, (mode_acc & O.ACC) != 0
    ent_coef, scale = dt(O.bits_f(ent_b)), dt(O.bits_f(sc_b))
    logits = arena[ologits : ologits + B * A].reshape(B, A)
    act_adv = arena[oact_adv : oact_adv + B * 2].reshape(B, 2)
    act_raw = act_adv[:, 0]
    act_round = np.round(act_raw)
    valid = np.isfinite(act_raw) & (act_round >= 0.0) & (act_round < float(A))
    act = np.where(valid, act_round, 0.0).astype(np.int64)
    valid = valid & (act >= 0) & (act < A)
    adv = act_adv[:, 1]
    safe_act = np.clip(act, 0, max(0, A - 1))
    has_nan = np.any(np.isnan(logits), axis=1, keepdims=True)
    mx = np.max(logits, axis=1, keepdims=True)
    all_neginf = (~has_nan) & np.isneginf(mx)
    has_posinf = (~has_nan) & np.isposinf(mx)
    is_posinf = np.isposinf(logits)
    n_posinf = np.maximum(1, is_posinf.sum(axis=1, keepdims=True)).astype(dt)
    finite_row = (~has_nan) & (~all_neginf) & (~has_posinf)
    mx_safe = np.where(finite_row, mx, dt(0.0))
    zm = np.where(finite_row, logits - mx_safe, dt(-np.inf))
    e = np.where(finite_row, np.exp(zm), dt(0.0))
    s = e.sum(axis=1, keepdims=True)
    bad_sum = finite_row & ((~(s > dt(0.0))) | (~np.isfinite(s)))
    uni_p = dt(1.0) / dt(A)
    uni_lp = -np.log(dt(A))
    s_safe = np.where(finite_row & (~bad_sum), s, dt(1.0))
    pi_fin = np.where(finite_row & (~bad_sum), e / s_safe, dt(0.0))
    lp_fin = np.where(finite_row & (~bad_sum), zm - np.log(s_safe), dt(-np.inf))
    pi = np.where(all_neginf | bad_sum, uni_p, pi_fin)
    log_pi = np.where(all_neginf | bad_sum, uni_lp, lp_fin)
    pi = np.where(has_posinf, np.where(is_posinf, dt(1.0) / n_posinf, dt(0.0)), pi)
    log_pi = np.where(has_posinf, np.where(is_posinf, -np.log(n_posinf), dt(-np.inf)), log_pi)
    ent_mask = (pi > dt(0.0)) & np.isfinite(log_pi)
    safe_lp = np.where(ent_mask, log_pi, dt(0.0))
    H_ent = -np.where(ent_mask, pi * safe_lp, dt(0.0)).sum(axis=1)
    H_ent = np.where(all_neginf[:, 0] | bad_sum[:, 0], -uni_lp, H_ent)
    H_ent = np.where(has_posinf[:, 0], np.log(n_posinf[:, 0]), H_ent)
    if mode == 0:
        chosen_lp = np.where(valid, log_pi[np.arange(B), safe_act], dt(0.0))
        loss = np.where(has_nan[:, 0], dt(np.nan), scale * (-adv * chosen_lp - ent_coef * H_ent))
        _write_or_acc(arena[oout_or_odout : oout_or_odout + B], loss, acc)
        return
    dout = _dout_or_ones(arena, oout_or_odout, B, dt)[:, None]
    one_hot = np.zeros((B, A), dtype=dt)
    if np.any(valid):
        one_hot[np.arange(B)[valid], safe_act[valid]] = dt(1.0)
    d_ent = np.where(ent_mask, ent_coef * pi * (safe_lp + H_ent[:, None]), dt(0.0))
    dz = scale * dout * (adv[:, None] * (pi - one_hot) + d_ent)
    dz = np.where(has_nan, dt(np.nan), dz)
    _write_or_acc(arena[odlogits : odlogits + B * A], dz.reshape(-1), acc)


def _op_bold_step(a, static, arena: np.ndarray, mf, out, dt: type) -> None:
    mode_acc, os_in, os_out, od_in, N, dt_b, kap_b, gam_b, tau_b, alp_b, E0_b, V0_b = a[:12]
    mode, acc = mode_acc & 1, (mode_acc & O.ACC) != 0
    dt_step, kappa, gamma_bw, tau, alpha_bw, E0, V0 = (
        dt(O.bits_f(u)) for u in (dt_b, kap_b, gam_b, tau_b, alp_b, E0_b, V0_b)
    )
    st_in = arena[os_in : os_in + 5 * N].reshape(5, N)
    x, s, f_v, v, q = st_in[0], st_in[1], st_in[2], st_in[3], st_in[4]
    fp, vp = _pos_floor(f_v, dt), _pos_floor(v, dt)
    inv_alpha, inv_tau, inv_E0 = dt(1.0) / alpha_bw, dt(1.0) / tau, dt(1.0) / E0
    log_1mE0 = np.log1p(-E0)
    rho_arg = log_1mE0 / fp
    exp_rho = np.exp(np.clip(rho_arg, dt(-60.0), dt(60.0)))
    rho_e = dt(1.0) - exp_rho
    vout_arg = np.log(vp) * inv_alpha
    v_out = np.exp(np.clip(vout_arg, dt(-60.0), dt(60.0)))
    v_n = v + dt_step * (fp - v_out) * inv_tau
    v_np = _pos_floor(v_n, dt)
    q_n = q + dt_step * (fp * rho_e * inv_E0 - v_out * q / vp) * inv_tau
    k1, k2, k3 = _bold_coeffs(float(E0), dt)
    if mode == 0:
        s_n = s + dt_step * (x - kappa * s - gamma_bw * (f_v - dt(1.0)))
        f_n = f_v + dt_step * s
        y_bold = V0 * (k1 * (dt(1.0) - q_n) + k2 * (dt(1.0) - q_n / v_np) + k3 * (dt(1.0) - v_np))
        _write_or_acc(arena[os_out : os_out + 5 * N], np.stack([s_n, f_n, v_n, q_n, y_bold], axis=0).reshape(-1), acc)
        return
    d_out = arena[os_out : os_out + 5 * N].reshape(5, N)
    g_sn, g_fn, g_vn, g_qn, g_y = d_out[0], d_out[1], d_out[2], d_out[3], d_out[4]
    g_qn = g_qn + g_y * V0 * (-k1 - k2 / v_np)
    g_vn = g_vn + g_y * V0 * (k2 * (q_n / (v_np * v_np)) - k3) * _pos_floor_grad(v_n, dt)
    a_s, a_f = dt_step * g_sn, dt_step * g_fn
    a_v, a_q = dt_step * g_vn * inv_tau, dt_step * g_qn * inv_tau
    g_x = a_s
    g_s = g_sn - kappa * a_s + a_f
    g_q = g_qn - a_q * (v_out / vp)
    rho_active = np.where((rho_arg > dt(-60.0)) & (rho_arg < dt(60.0)), dt(1.0), dt(0.0))
    g_fp = a_v + a_q * rho_e * inv_E0 + (a_q * inv_E0) * (exp_rho * log_1mE0 / fp) * rho_active
    vout_active = np.where((vout_arg > dt(-60.0)) & (vout_arg < dt(60.0)), dt(1.0), dt(0.0))
    g_vout = -a_v - a_q * (q / vp)
    g_vp = a_q * ((v_out / vp) * (q / vp)) + g_vout * (v_out * inv_alpha / vp) * vout_active
    g_f = (g_fn - gamma_bw * a_s) + g_fp * _pos_floor_grad(f_v, dt)
    g_v = g_vn + g_vp * _pos_floor_grad(v, dt)
    _write_or_acc(arena[od_in : od_in + 5 * N], np.stack([g_x, g_s, g_f, g_v, g_q], axis=0).reshape(-1), acc)


_PID_HANDLERS = {
    O.PID_UN: _op_un,
    O.PID_BIN: _op_bin,
    O.PID_LN: _op_ln,
    O.PID_LN_BWD: _op_ln_bwd,
    O.PID_SMAX: _op_smax,
    O.PID_GEMM: _op_gemm,
    O.PID_ROPE: _op_rope,
    O.PID_XFER_EMB: _op_xfer_emb,
    O.PID_XENT: _op_xent,
    O.PID_RED_AXIS: _op_red_axis,
    O.PID_TRANSPOSE: _op_transpose,
    O.PID_ADAMW: _op_adamw,
    O.PID_CONV2D_3X3: _op_conv2d_3x3,
    O.PID_MAXPOOL2D_2X2: _op_maxpool2d_2x2,
    O.PID_FOVEA_POLAR: _op_fovea_polar,
    O.PID_CONN_KL: _op_conn_kl,
    O.PID_HAZARD_NLL: _op_hazard_nll,
    O.PID_EXPECTED_RT: _op_expected_rt,
    O.PID_RL_LIK: _op_rl_lik,
    O.PID_BOLD_STEP: _op_bold_step,
}


def run_cmds(
    cmds: Sequence[O.Cmd],
    static: np.ndarray,
    arena: np.ndarray,
    mf: np.ndarray,
    out: np.ndarray,
) -> None:
    """Execute a 20-op command stream over NumPy arenas (float32 or float64)."""
    dt = arena.dtype.type
    for c in cmds:
        handler = _PID_HANDLERS.get(c.pid)
        if handler is None:
            raise ValueError(f"Unknown pipeline id {c.pid}")
        handler(c.args, static, arena, mf, out, dt)


def run_tape(tape, dtype=np.float32) -> dict:
    """Execute a built ``Tape`` on the NumPy CPU interpreter."""
    t0 = time.perf_counter()
    arena = np.zeros(max(1, int(tape.sim_total)), dtype=dtype)
    if tape.sim_init.size:
        arena[: tape.sim_init.size] = tape.sim_init
    mf = np.zeros(max(1, int(tape.mf_total)), dtype=dtype)
    out = np.zeros(max(1, int(tape.out_total)), dtype=dtype)
    static = np.asarray(getattr(tape, "static_data", getattr(tape, "static", ())), dtype=dtype)
    cmds = tape.expand()
    run_cmds(cmds, static, arena, mf, out)
    return {
        "out": out.astype(np.float32),
        "arena": arena,
        "device_used": "cpu",
        "device_name": "numpy-cpu",
        "wall_s": time.perf_counter() - t0,
    }
