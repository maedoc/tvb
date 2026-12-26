# -*- coding: utf-8 -*-
"""Complexity, perturbational complexity (PCIst), spectral entropy, and fluidity analyzers."""

from __future__ import annotations

import math
import warnings
from typing import Optional, Union

import numpy as np
from scipy import signal

from tvb.analyzers.fcd import compute_sw_fcd


def _get_cpp_lz76():
    try:
        from tvb.simulator.backend.cpp import _cpp
        fn = getattr(_cpp, "kaspar_schuster_lz76", None)
        return fn if callable(fn) else None
    except ImportError:
        return None


def _lz76_count_bytes(seq: bytes) -> int:
    """Exact Kaspar-Schuster (1987) LZ76 complexity count using C-accelerated ``bytes.find``."""
    n = len(seq)
    if n <= 1:
        return n
    c_val = 1
    l_idx = 1
    k = 1
    while l_idx + k <= n:
        if seq.find(seq[l_idx : l_idx + k], 0, l_idx + k - 1) != -1:
            k += 1
        else:
            c_val += 1
            l_idx += k
            k = 1
    return c_val


def _binarize_1d(x: np.ndarray, binarize: str) -> np.ndarray:
    if binarize == "median":
        thr = float(np.median(x))
        return (x > thr).astype(np.uint8)
    if binarize == "mean":
        thr = float(np.mean(x))
        return (x > thr).astype(np.uint8)
    if binarize == "hilbert":
        env = np.abs(signal.hilbert(x - np.mean(x)))
        mean_env = float(np.mean(env))
        if float(np.ptp(env)) <= 1e-8 * max(mean_env, np.finfo(np.float64).tiny):
            return np.zeros(x.shape, dtype=np.uint8)
        return (env > mean_env).astype(np.uint8)
    raise ValueError(f"Unknown binarize mode {binarize!r}. Expected 'median', 'mean', or 'hilbert'.")


def _lzc_1d(b: np.ndarray, normalize: bool, cpp_fn) -> float:
    n = b.size
    if n < 2:
        return 0.0
    p1 = float(np.mean(b))
    p0 = 1.0 - p1
    if p1 <= 1e-12 or p0 <= 1e-12:
        return 0.0
    if cpp_fn is not None:
        cpp_norm = float(cpp_fn(np.ascontiguousarray(b, dtype=np.uint8)))
        count = float(round(cpp_norm * n / np.log2(n)))
    else:
        count = float(_lz76_count_bytes(b.tobytes()))
    if not normalize:
        return count
    h = -p1 * np.log2(p1) - p0 * np.log2(p0)
    norm = (n * h) / np.log2(n)
    return float(count / norm) if norm > 1e-12 else 0.0


def _binarize_2d(x_mat: np.ndarray, binarize: str) -> np.ndarray:
    """Vectorized column-wise binarization for finite 2-D arrays of shape ``(T, C)``."""
    if binarize == "median":
        thr = np.median(x_mat, axis=0, keepdims=True)
        return (x_mat > thr).astype(np.uint8)
    if binarize == "mean":
        thr = np.mean(x_mat, axis=0, keepdims=True)
        return (x_mat > thr).astype(np.uint8)
    if binarize == "hilbert":
        centered = x_mat - np.mean(x_mat, axis=0, keepdims=True)
        env = np.abs(signal.hilbert(centered, axis=0))
        mean_env = np.mean(env, axis=0, keepdims=True)
        ptp_env = np.ptp(env, axis=0, keepdims=True)
        tiny = np.finfo(np.float64).tiny
        flat_env = ptp_env <= 1e-8 * np.maximum(mean_env, tiny)
        return np.where(flat_env, 0, env > mean_env).astype(np.uint8)
    raise ValueError(f"Unknown binarize mode {binarize!r}. Expected 'median', 'mean', or 'hilbert'.")


def compute_lzc(
    sig: np.ndarray,
    binarize: str = "median",
    normalize: bool = True,
    axis: int = 0,
) -> Union[float, np.ndarray]:
    """Compute exact bit-level Kaspar-Schuster (1987) LZ76 complexity.

    Uses ``_cpp.kaspar_schuster_lz76`` when available (dispatching all finite,
    non-constant columns in a single multi-threaded ``(T, C)`` call), falling
    back to a fast exact ``bytes.find`` implementation. Constant signals return
    ``0.0`` (note: the raw ``_cpp.kaspar_schuster_lz76`` binding implements the
    unguarded Kaspar-Schuster recurrence whose raw phrase count is always
    ``>= 1``, so it returns ``log2(n) / n`` on constant arrays).
    """
    if binarize not in ("median", "mean", "hilbert"):
        raise ValueError(f"Unknown binarize mode {binarize!r}. Expected 'median', 'mean', or 'hilbert'.")
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 0:
        return float("nan") if not np.isfinite(arr) else 0.0
    cpp_fn = _get_cpp_lz76()
    if arr.ndim == 1:
        if arr.size < 2 or not np.all(np.isfinite(arr)):
            return float("nan")
        return _lzc_1d(_binarize_1d(arr, binarize), normalize, cpp_fn)
    moved = np.moveaxis(arr, axis, 0)
    n_t = moved.shape[0]
    if n_t < 2:
        return np.full(moved.shape[1:], np.nan, dtype=np.float64)
    flat = moved.reshape(n_t, -1)
    out = np.full(flat.shape[1], np.nan, dtype=np.float64)
    finite_cols = np.all(np.isfinite(flat), axis=0)
    if np.any(finite_cols):
        b_mat = _binarize_2d(flat[:, finite_cols], binarize)
        p1 = np.mean(b_mat, axis=0)
        p0 = 1.0 - p1
        nonconst = (p1 > 1e-12) & (p0 > 1e-12)
        fin_out = np.zeros(p1.size, dtype=np.float64)
        if np.any(nonconst):
            b_nc = np.ascontiguousarray(b_mat[:, nonconst], dtype=np.uint8)
            log2_n = np.log2(float(n_t))
            if cpp_fn is not None:
                cpp_norm = np.asarray(cpp_fn(b_nc), dtype=np.float64)
                counts = np.rint(cpp_norm * float(n_t) / log2_n)
            else:
                counts = np.array(
                    [float(_lz76_count_bytes(b_nc[:, c].tobytes())) for c in range(b_nc.shape[1])],
                    dtype=np.float64,
                )
            if normalize:
                p1_nc = p1[nonconst]
                p0_nc = p0[nonconst]
                h = -p1_nc * np.log2(p1_nc) - p0_nc * np.log2(p0_nc)
                norm = (float(n_t) * h) / log2_n
                safe = norm > 1e-12
                vals = np.where(safe, counts / np.where(safe, norm, 1.0), 0.0)
            else:
                vals = counts
            fin_out[nonconst] = vals
        out[finite_cols] = fin_out
    return out.reshape(moved.shape[1:])


def _pcist_null_snr_floor(
    centered: np.ndarray,
    t_base: np.ndarray,
    t_resp: np.ndarray,
    max_var: float = 0.99,
) -> float:
    """Estimate null SNR upper bound correcting Wishart, AR(1), and bandlimited bias.

    Combines Geyer initial-positive-sequence integrated autocorrelation time
    (which distinguishes oscillatory bandlimited EEG whose ACF crosses zero
    from persistent AR(1) drift) with Marchenko-Pastur-debiased effective
    spatial rank and the ``max_var``-subspace reverse baseline-SVD ratio.
    """
    tiny = np.finfo(np.float64).tiny
    xb = centered[:, t_base]
    n_c = centered.shape[0]
    n_b, n_r = int(t_base.size), int(t_resp.size)
    ub, sb, _ = np.linalg.svd(xb, full_matrices=False)
    vb = sb * sb
    sum_vb = float(np.sum(vb))
    if sum_vb <= tiny:
        return 1.0
    consec = bool(n_b > 2 and np.all(np.diff(t_base) == 1))
    tau = 1.0
    if consec:
        den = float(np.sum(xb * xb)) / float(n_b)
        if den > tiny:
            max_lag = min(n_b // 2, 32)
            bias = 2.25 / float(n_b)
            for lag in range(1, max_lag + 1):
                cov_k = float(np.sum(xb[:, :-lag] * xb[:, lag:])) / float(n_b - lag)
                rho_k = cov_k / den + bias
                if rho_k <= 0.0:
                    break
                tau += 2.0 * min(rho_k, 0.97)
    n_eff_r = max(1.5, float(n_r) / tau)
    n_eff_b = max(1.5, float(n_b) / tau)
    pr_c = (sum_vb * sum_vb) / max(float(np.sum(vb * vb)), tiny)
    denom_pr = 1.0 - pr_c / n_eff_b
    c_eff = float(n_c) if denom_pr <= 1e-6 else min(float(n_c), pr_c / denom_pr)
    mp_r = 1.0 + math.sqrt(c_eff / n_eff_r)
    mp_b = 1.0 + math.sqrt(c_eff / n_eff_b)
    cumb = np.cumsum(vb) / sum_vb
    n_kb = min(int(np.searchsorted(cumb, float(max_var))) + 1, ub.shape[1])
    pb = ub[:, :n_kb].T @ centered
    rb_b = np.sqrt(np.mean(pb[:, t_base] ** 2, axis=1))
    rb_r = np.sqrt(np.mean(pb[:, t_resp] ** 2, axis=1))
    rev_snr = np.where(rb_r > tiny, rb_b / np.where(rb_r > tiny, rb_r, 1.0), 1.0)
    rev_max = float(np.max(rev_snr)) if rev_snr.size else 1.0
    cc = math.sqrt((1.0 + 1.0 / n_eff_b) / max(1.0 - 1.0 / n_eff_b, 0.25))
    chi_denom = max(0.28, 1.0 - math.sqrt(2.2 / n_eff_b))
    mp_floor = (mp_r * cc) / chi_denom
    return max(1.0, rev_max * max(1.0, mp_r / mp_b), mp_floor)


def _pcist_select_components(
    sig_tc: np.ndarray,
    t_base: np.ndarray,
    t_resp: np.ndarray,
    max_var: float,
    min_snr: float,
    null_correction: bool = True,
) -> np.ndarray:
    tiny = np.finfo(np.float64).tiny
    raw_scale = float(np.max(np.abs(sig_tc)))
    if raw_scale <= tiny:
        return np.zeros((0, sig_tc.shape[1]), dtype=np.float64)
    scaled = sig_tc / raw_scale
    centered = scaled - scaled[:, t_base].mean(axis=1, keepdims=True)
    scale = float(np.max(np.abs(centered)))
    if scale <= tiny:
        return np.zeros((0, sig_tc.shape[1]), dtype=np.float64)
    centered = centered / scale
    u_mat, s_vals, _ = np.linalg.svd(centered[:, t_resp], full_matrices=False)
    var = s_vals * s_vals
    total_var = float(np.sum(var))
    if total_var <= tiny:
        return np.zeros((0, sig_tc.shape[1]), dtype=np.float64)
    cum = np.cumsum(var) / total_var
    n_keep = min(int(np.searchsorted(cum, float(max_var))) + 1, u_mat.shape[1])
    proj = u_mat[:, :n_keep].T @ centered
    rms_base = np.sqrt(np.mean(proj[:, t_base] ** 2, axis=1))
    rms_resp = np.sqrt(np.mean(proj[:, t_resp] ** 2, axis=1))
    snr = np.where(
        rms_base > tiny,
        rms_resp / np.where(rms_base > tiny, rms_base, 1.0),
        np.where(rms_resp > tiny, np.inf, 0.0),
    )
    if null_correction:
        eff_min_snr = float(min_snr) * _pcist_null_snr_floor(
            centered, t_base, t_resp, max_var=float(max_var)
        )
    else:
        eff_min_snr = float(min_snr)
    return proj[snr > eff_min_snr]


def _uniform_searchsorted_left(
    vals: np.ndarray,
    eps_grid: np.ndarray,
    inv_step: float,
) -> np.ndarray:
    """O(1) left-side bucket lookup on uniform ``[0, max_d]`` grid matching ``np.searchsorted``."""
    n_e = eps_grid.size
    last = n_e - 1
    idx = np.ceil(vals * inv_step).astype(np.intp)
    np.clip(idx, 0, n_e, out=idx)
    clamped_hi = np.minimum(idx, last)
    bump_up = (idx < n_e) & (eps_grid[clamped_hi] < vals)
    idx += bump_up
    clamped_lo = np.maximum(idx - 1, 0)
    bump_dn = (idx > 0) & (vals <= eps_grid[clamped_lo])
    idx -= bump_dn
    return idx


def _transition_curve(
    seg: np.ndarray,
    eps_grid: np.ndarray,
    inv_step: float,
) -> np.ndarray:
    """Exact transition-count curve across all ``eps_grid`` in one O(n^2) pass."""
    d = np.abs(seg[:, None] - seg[None, :])
    d0 = d[:, :-1]
    d1 = d[:, 1:]
    lo = np.minimum(d0, d1).ravel()
    hi = np.maximum(d0, d1).ravel()
    idx_lo = _uniform_searchsorted_left(lo, eps_grid, inv_step)
    idx_hi = _uniform_searchsorted_left(hi, eps_grid, inv_step)
    n_e = eps_grid.size
    diff = (
        np.bincount(idx_lo, minlength=n_e + 1)
        - np.bincount(idx_hi, minlength=n_e + 1)
    )
    counts = np.cumsum(diff[:n_e], dtype=np.float64)
    n = max(1, seg.size)
    return counts / float(n * n)


def _pcist_component_delta(
    comp: np.ndarray,
    t_base: np.ndarray,
    t_resp: np.ndarray,
    k: float,
    n_steps: int,
) -> float:
    sb = comp[t_base]
    sr = comp[t_resp]
    span_b = float(np.ptp(sb)) if sb.size else 0.0
    span_r = float(np.ptp(sr)) if sr.size else 0.0
    max_d = max(span_b, span_r)
    if max_d <= np.finfo(np.float64).tiny:
        return 0.0
    n_e = max(8, int(n_steps))
    eps_grid = np.linspace(0.0, max_d, n_e)
    inv_step = float(n_e - 1) / max_d
    tb = _transition_curve(sb, eps_grid, inv_step)
    tr = _transition_curve(sr, eps_grid, inv_step)
    vals = (tr - float(k) * tb) * float(max(1, t_resp.size))
    return float(max(0.0, np.max(vals)))


def compute_pcist(
    evoked: np.ndarray,
    base_mask: np.ndarray,
    resp_mask: np.ndarray,
    max_var: float = 0.99,
    min_snr: float = 1.1,
    k: float = 1.2,
    n_steps: int = 40,
    *,
    time_axis: Optional[int] = None,
    null_correction: bool = True,
) -> float:
    """Compute vectorized Comolatti et al. (2019) state-transition ``PCIst``.

    Parameters
    ----------
    evoked : ndarray, shape ``(T, C)`` or ``(C, T)``
        Trial-averaged evoked signal. Axis matching ``len(base_mask)`` is time
        unless disambiguated via ``time_axis`` (recommended for square arrays).
    base_mask, resp_mask : bool ndarray of length ``T``
        Boolean masks selecting baseline and response time samples.
    null_correction : bool, default=True
        When ``True`` (default), scales ``min_snr`` by the adaptive
        Geyer-IAT / Marchenko-Pastur null floor to suppress false positives on
        pure noise and AR(1) epochs. Set ``False`` to apply the unadjusted
        Comolatti et al. (2019) ``min_snr`` threshold directly on short
        autocorrelated TMS-EEG epochs.
    """
    arr = np.asarray(evoked, dtype=np.float64)
    b_mask = np.asarray(base_mask, dtype=bool)
    r_mask = np.asarray(resp_mask, dtype=bool)
    if b_mask.ndim != 1 or r_mask.ndim != 1 or b_mask.shape != r_mask.shape:
        raise ValueError(
            f"base_mask {b_mask.shape} and resp_mask {r_mask.shape} must be 1-D arrays of equal length."
        )
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D evoked array, got shape {arr.shape}.")
    if time_axis is not None:
        ax = int(time_axis) % 2
        sig_tc = arr.T if ax == 0 else arr
    else:
        sig_tc = arr.T if arr.shape[0] == b_mask.size else arr
    if sig_tc.shape[1] != b_mask.size:
        raise ValueError(
            f"No axis of evoked shape {arr.shape} matches mask length {b_mask.size}."
        )
    if not np.all(np.isfinite(sig_tc)):
        return float("nan")
    t_base = np.flatnonzero(b_mask)
    t_resp = np.flatnonzero(r_mask)
    if t_base.size < 4 or t_resp.size < 4:
        return 0.0
    comps = _pcist_select_components(
        sig_tc, t_base, t_resp, max_var, min_snr, null_correction=bool(null_correction)
    )
    if comps.shape[0] == 0:
        return 0.0
    return float(
        sum(_pcist_component_delta(comps[i], t_base, t_resp, k, n_steps) for i in range(comps.shape[0]))
    )


def compute_spectral_entropy(
    sig: np.ndarray,
    axis: int = 0,
) -> Union[float, np.ndarray]:
    """Compute normalized Shannon spectral entropy in ``[0, 1]``."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 0:
        return float("nan") if not np.isfinite(arr) else 0.0
    if arr.shape[axis] == 0:
        if arr.ndim == 1:
            return float("nan")
        return np.full(np.delete(arr.shape, axis), np.nan, dtype=np.float64)
    nonfinite = ~np.all(np.isfinite(arr), axis=axis)
    arr_safe = np.where(np.isfinite(arr), arr, 0.0) if np.any(nonfinite) else arr
    scale = np.max(np.abs(arr_safe), axis=axis, keepdims=True)
    arr_scaled = arr_safe / np.where(scale > 0.0, scale, 1.0)
    centered = arr_scaled - np.mean(arr_scaled, axis=axis, keepdims=True)
    raw_pwr = np.sum(arr_scaled ** 2, axis=axis, keepdims=True)
    spec = np.fft.rfft(centered, axis=axis)
    psd = np.abs(spec) ** 2
    # Drop DC bin when non-trivial spectrum exists.
    if psd.shape[axis] > 1:
        sl = [slice(None)] * psd.ndim
        sl[axis] = slice(1, None)
        psd = psd[tuple(sl)]
    n_bins = psd.shape[axis]
    if n_bins < 2:
        out = np.where(nonfinite, np.nan, 0.0)
        return float(out) if arr.ndim == 1 else out
    total = np.sum(psd, axis=axis, keepdims=True)
    pwr_floor = np.maximum(np.finfo(np.float64).tiny, 1e-24 * raw_pwr)
    has_power = total > pwr_floor
    p = np.where(has_power, psd / np.where(has_power, total, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, -p * np.log2(p), 0.0)
    ent = np.sum(terms, axis=axis) / np.log2(float(n_bins))
    zero_pwr = ~np.squeeze(has_power, axis=axis)
    ent = np.where(nonfinite, np.nan, np.where(zero_pwr, 0.0, np.clip(ent, 0.0, 1.0)))
    return float(ent) if arr.ndim == 1 else ent


def _is_fcd_like(arr: np.ndarray) -> bool:
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        return False
    if not bool(np.all(np.isfinite(arr))):
        return False
    if not bool(np.all((arr >= -1.0 - 1e-6) & (arr <= 1.0 + 1e-6))):
        return False
    if not bool(np.allclose(arr, arr.T, atol=1e-6)):
        return False
    return bool(np.allclose(np.diag(arr), 1.0, atol=1e-6))


def _fluidity_offset(
    exclude_overlap: bool,
    window_size: int,
    window_step: int,
    offset: Optional[int],
) -> int:
    if not exclude_overlap:
        return 1
    if offset is not None:
        return max(1, int(offset))
    return math.ceil(max(1, int(window_size)) / max(1, int(window_step))) + 1


def _extract_fluidity_values(
    arr: np.ndarray,
    *,
    window_size: int,
    window_step: int,
    exclude_overlap: bool,
    is_fcd: Optional[bool],
    offset: Optional[int],
) -> Optional[np.ndarray]:
    if is_fcd is True:
        if arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
            raise ValueError(f"Expected square FCD matrix (W, W) with W >= 2, got {arr.shape}.")
        if not _is_fcd_like(arr):
            warnings.warn(
                "Input marked is_fcd=True does not look like a correlation FCD matrix "
                "(expected finite symmetric values in [-1, 1] with unit diagonal).",
                UserWarning,
                stacklevel=3,
            )
        treat_as_fcd = True
    elif is_fcd is False:
        treat_as_fcd = False
    else:
        treat_as_fcd = _is_fcd_like(arr)

    if treat_as_fcd:
        k = max(1, int(offset)) if (exclude_overlap and offset is not None) else 1
        fcd_mat = arr
    else:
        fcd_mat, _ = compute_sw_fcd(arr, window_size=window_size, window_step=window_step)
        k = _fluidity_offset(exclude_overlap, window_size, window_step, offset)

    if fcd_mat.shape[0] <= k:
        warnings.warn(
            f"FCD matrix size ({fcd_mat.shape[0]}) leaves no pairs for upper-triangle "
            f"offset k={k}; returning NaN.",
            UserWarning,
            stacklevel=3,
        )
        return None
    return fcd_mat[np.triu_indices(fcd_mat.shape[0], k=k)]


def compute_fluidity(
    fcd_or_ts: np.ndarray,
    *,
    window_size: int = 30,
    window_step: int = 2,
    exclude_overlap: bool = True,
    is_fcd: Optional[bool] = None,
    offset: Optional[int] = None,
) -> float:
    """Compute resting-state fluidity (Breyton et al. 2025) as FCD off-diagonal variance.

    Accepts a 1-D vector of upper-triangular FCD values, a square ``(W, W)`` FCD
    matrix, or a ``(T, N)`` BOLD time series.

    Parameters
    ----------
    exclude_overlap : bool, default=True
        For ``(T, N)`` time-series inputs, exclude overlapping sliding-window pairs
        using diagonal offset ``k = ceil(window_size / window_step) + 1`` (per
        Breyton et al. 2025). Set ``False`` for legacy ``k = 1`` behavior.
    is_fcd : bool, optional
        Disambiguate square ``(T == N)`` 2-D inputs. When ``None`` (default), a
        square array is treated as an FCD matrix only if it is finite, symmetric,
        bounded in ``[-1, 1]``, and has unit diagonal.
    offset : int, optional
        Explicit upper-triangle diagonal offset ``k`` (overrides the automatic
        non-overlapping offset on time-series inputs, and enables stripping
        overlapping diagonals on precomputed square FCD matrices).
    """
    arr = np.asarray(fcd_or_ts, dtype=np.float64)
    if arr.ndim == 1:
        vals = arr
        if vals.size == 0:
            return 0.0
    elif arr.ndim == 2:
        vals = _extract_fluidity_values(
            arr,
            window_size=window_size,
            window_step=window_step,
            exclude_overlap=exclude_overlap,
            is_fcd=is_fcd,
            offset=offset,
        )
        if vals is None or vals.size == 0:
            return float("nan")
    else:
        raise ValueError(f"Expected 1-D FCD vector, square FCD matrix, or (T, N) time series, got {arr.shape}.")
    return float(np.var(vals))


def _higuchi_length_for_k(flat: np.ndarray, n_t: int, k: int) -> np.ndarray:
    acc = np.zeros(flat.shape[1], dtype=np.float64)
    count = 0
    for m in range(k):
        sub = flat[m::k]
        if sub.shape[0] < 2:
            continue
        diffs = np.abs(np.diff(sub, axis=0))
        norm = (n_t - 1.0) / (float(diffs.shape[0]) * float(k * k))
        acc += np.sum(diffs, axis=0) * norm
        count += 1
    return acc / float(max(count, 1))


def _higuchi_log_slope(
    log_x: np.ndarray,
    l_k: np.ndarray,
    col_scale: np.ndarray,
) -> np.ndarray:
    floor = np.maximum(np.finfo(np.float64).tiny, 1e-12 * col_scale)[None, :]
    valid = np.isfinite(l_k) & (l_k > floor)
    all_valid = np.all(valid, axis=0)
    out = np.zeros(l_k.shape[1], dtype=np.float64)
    if np.any(all_valid):
        ly = np.log(l_k[:, all_valid])
        xc = log_x - np.mean(log_x)
        yc = ly - np.mean(ly, axis=0, keepdims=True)
        out[all_valid] = (xc @ yc) / float(np.dot(xc, xc))
    for col in np.flatnonzero(~all_valid):
        mask = valid[:, col]
        if np.count_nonzero(mask) < 2:
            continue
        lx = log_x[mask]
        ly = np.log(l_k[mask, col])
        xc = lx - np.mean(lx)
        denom = float(np.dot(xc, xc))
        if denom > 1e-30:
            out[col] = float(np.dot(xc, ly - np.mean(ly)) / denom)
    return out


def compute_higuchi_fd(
    sig: np.ndarray,
    k_max: int = 8,
    *,
    axis: int = 0,
) -> Union[float, np.ndarray]:
    """Compute vectorized Higuchi (1988) fractal dimension along ``axis``.

    Returns ``0.0`` (or zeros) for constant or too-short (``T < 4``) finite signals,
    and ``np.nan`` for channels containing non-finite values.
    """
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 0:
        return float("nan") if not np.isfinite(arr) else 0.0
    moved = np.moveaxis(arr, axis, 0)
    n_t = moved.shape[0]
    nonfinite = ~np.all(np.isfinite(moved), axis=0)
    if n_t < 4:
        out = np.where(nonfinite, np.nan, 0.0)
        return float(out) if arr.ndim == 1 else out
    k_hi = min(max(2, int(k_max)), n_t - 1)
    flat = moved.reshape(n_t, -1)
    nf_flat = nonfinite.ravel()
    safe_flat = np.where(nf_flat[None, :], 0.0, flat)
    col_scale = np.max(np.abs(safe_flat), axis=0)
    scaled_flat = safe_flat / np.where(col_scale > 0.0, col_scale, 1.0)[None, :]
    l_k = np.stack([_higuchi_length_for_k(scaled_flat, n_t, k) for k in range(1, k_hi + 1)], axis=0)
    log_x = np.log(1.0 / np.arange(1, k_hi + 1, dtype=np.float64))
    unit_scale = np.where(col_scale > 0.0, 1.0, 0.0)
    fd = _higuchi_log_slope(log_x, l_k, unit_scale)
    if np.any(nf_flat):
        fd[nf_flat] = np.nan
    return float(fd[0]) if arr.ndim == 1 else fd.reshape(moved.shape[1:])


__all__ = [
    "compute_lzc",
    "compute_pcist",
    "compute_spectral_entropy",
    "compute_fluidity",
    "compute_higuchi_fd",
]
