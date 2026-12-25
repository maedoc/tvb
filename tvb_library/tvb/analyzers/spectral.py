# -*- coding: utf-8 -*-
"""Spectral analysis helpers: Welch PSD, parabolic peak frequency, bandpower, 1/f detrending."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import signal


def compute_welch_psd(
    ts: np.ndarray,
    fs: float,
    *,
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
    axis: int = 0,
    scaling: str = "density",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Welch power spectral density ``(freqs, psd)`` along ``axis``."""
    arr = np.asarray(ts, dtype=np.float64)
    n_t = arr.shape[axis]
    seg = int(min(n_t, 256 if nperseg is None else nperseg))
    freqs, psd = signal.welch(
        arr,
        fs=float(fs),
        nperseg=max(4, seg),
        noverlap=noverlap,
        axis=axis,
        scaling=scaling,
    )
    return freqs, psd


def _parabolic_peak_1d(freqs: np.ndarray, vals: np.ndarray) -> float:
    if not np.all(np.isfinite(vals)):
        return float("nan")
    idx = int(np.argmax(vals))
    if idx == 0 or idx == vals.size - 1:
        return float(freqs[idx])
    y0, y1, y2 = float(vals[idx - 1]), float(vals[idx]), float(vals[idx + 1])
    x0 = float(freqs[idx - 1] - freqs[idx])
    x2 = float(freqs[idx + 1] - freqs[idx])
    scale = max(abs(y0), abs(y1), abs(y2), 0.0)
    if scale == 0.0 or x0 >= 0.0 or x2 <= 0.0:
        return float(freqs[idx])
    s0 = (y0 - y1) / x0
    s2 = (y2 - y1) / x2
    span = x2 - x0
    a = (s2 - s0) / span
    if a >= 0.0 or abs(a * x0 * x2) <= 1e-12 * scale:
        return float(freqs[idx])
    b = (s0 * x2 - s2 * x0) / span
    x_star = -0.5 * b / a
    if not np.isfinite(x_star):
        return float(freqs[idx])
    x_star = float(np.clip(x_star, 0.5 * x0, 0.5 * x2))
    return float(freqs[idx] + x_star)


def compute_peak_frequency(
    freqs: np.ndarray,
    psd: np.ndarray,
    band: Optional[Tuple[float, float]] = None,
    *,
    interpolate: str = "parabolic",
    axis: int = 0,
) -> Union[float, np.ndarray]:
    """Estimate dominant spectral peak frequency in Hz with optional parabolic interpolation.

    Returns ``np.nan`` for any channel whose in-band PSD contains non-finite values.
    """
    f = np.asarray(freqs, dtype=np.float64).ravel()
    p = np.asarray(psd, dtype=np.float64)
    if band is not None:
        mask = (f >= float(band[0])) & (f <= float(band[1]))
    else:
        mask = f > 0.0
    if not np.any(mask):
        return np.nan if p.ndim == 1 else np.full(np.delete(p.shape, axis), np.nan, dtype=np.float64)
    f_sub = f[mask]
    p_sub = np.compress(mask, p, axis=axis)
    if interpolate == "none":
        bad = ~np.all(np.isfinite(p_sub), axis=axis)
        safe_p = np.where(np.isfinite(p_sub), p_sub, -np.inf)
        idx = np.argmax(safe_p, axis=axis)
        if p.ndim == 1:
            return float("nan") if bool(bad) else float(f_sub[idx])
        return np.where(bad, np.nan, f_sub[idx]).astype(np.float64)
    if interpolate != "parabolic":
        raise ValueError(f"Unknown interpolate mode {interpolate!r}. Expected 'parabolic' or 'none'.")
    if p.ndim == 1:
        return _parabolic_peak_1d(f_sub, p_sub)
    moved = np.moveaxis(p_sub, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    out = np.array([_parabolic_peak_1d(f_sub, flat[:, c]) for c in range(flat.shape[1])], dtype=np.float64)
    return out.reshape(moved.shape[1:])


def _trapz(y: np.ndarray, x: np.ndarray, axis: int) -> np.ndarray:
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is None:
        trap_fn = np.trapz
    return trap_fn(y, x=x, axis=axis)


def compute_bandpower(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: Dict[str, Tuple[float, float]],
    *,
    axis: int = 0,
    relative: bool = False,
) -> Dict[str, Union[float, np.ndarray]]:
    """Integrate PSD power inside each named ``(lo, hi)`` frequency band in Hz."""
    f = np.asarray(freqs, dtype=np.float64).ravel()
    p = np.asarray(psd, dtype=np.float64)
    if f.size >= 2 and np.any(np.diff(f) < 0.0):
        order = np.argsort(f, kind="mergesort")
        f = f[order]
        p = np.take(p, order, axis=axis)
    total = _trapz(p, f, axis=axis) if relative else None
    out: Dict[str, Union[float, np.ndarray]] = {}
    for name, (lo, hi) in bands.items():
        mask = (f >= float(lo)) & (f <= float(hi))
        if np.count_nonzero(mask) < 2:
            if relative and total is not None:
                total_arr = np.asarray(total, dtype=np.float64)
                val = np.where(~np.isfinite(total_arr), np.nan, 0.0)
            else:
                val = 0.0 if p.ndim == 1 else np.zeros(np.delete(p.shape, axis), dtype=np.float64)
        else:
            val = _trapz(np.compress(mask, p, axis=axis), f[mask], axis=axis)
            if relative and total is not None:
                total_arr = np.asarray(total, dtype=np.float64)
                bad_total = ~np.isfinite(total_arr)
                zero_total = np.isfinite(total_arr) & (total_arr <= 0.0)
                safe_total = np.where(bad_total | zero_total, 1.0, total_arr)
                val = np.where(bad_total, np.nan, np.where(zero_total, 0.0, val / safe_total))
        out[str(name)] = float(val) if p.ndim == 1 else val
    return out


def _build_fit_keep_mask(
    freqs_fit: np.ndarray,
    exclude_bands: Optional[Sequence[Tuple[float, float]]],
) -> np.ndarray:
    keep = np.ones(freqs_fit.size, dtype=bool)
    if not exclude_bands:
        return keep
    for lo, hi in exclude_bands:
        keep &= ~((freqs_fit >= float(lo)) & (freqs_fit <= float(hi)))
    return keep


def _fit_one_over_f_1d(
    log_f: np.ndarray,
    log_p: np.ndarray,
    peak_z: float,
    base_mask: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """Two-pass robust linear regression in log10-log10 space to separate 1/f background."""
    eff_base = base_mask & np.isfinite(log_p)
    if np.count_nonzero(eff_base) < 3:
        raise ValueError("Need at least 3 finite unexcluded frequency bins for 1/f detrending.")
    design = np.column_stack([log_f, np.ones_like(log_f)])
    slope1, intercept1 = np.linalg.lstsq(design[eff_base], log_p[eff_base], rcond=None)[0]
    resid1 = log_p - (slope1 * log_f + intercept1)
    r_base = resid1[eff_base]
    mad = float(np.median(np.abs(r_base - np.median(r_base))))
    scale = max(1.4826 * mad, float(np.std(r_base)) * 0.25, 1e-12)
    keep = eff_base & (np.abs(resid1) <= (float(peak_z) * scale))
    if np.count_nonzero(keep) >= 3:
        slope2, intercept2 = np.linalg.lstsq(design[keep], log_p[keep], rcond=None)[0]
    else:
        slope2, intercept2 = slope1, intercept1
    aperiodic = slope2 * log_f + intercept2
    resid = log_p - aperiodic
    lp_b = log_p[eff_base]
    ss_res = float(np.sum((lp_b - aperiodic[eff_base]) ** 2))
    ss_tot = float(np.sum((lp_b - np.mean(lp_b)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-30 else 0.0
    return resid, float(slope2), float(intercept2), float(r2)


def detrend_one_over_f(
    freqs: np.ndarray,
    psd: np.ndarray,
    *,
    fit_range: Optional[Tuple[float, float]] = None,
    exclude_bands: Optional[Sequence[Tuple[float, float]]] = None,
    peak_z: float = 1.0,
    axis: int = 0,
    return_info: bool = False,
) -> Union[
    Tuple[np.ndarray, Union[float, np.ndarray], Union[float, np.ndarray]],
    Tuple[np.ndarray, Union[float, np.ndarray], Union[float, np.ndarray], Dict[str, Any]],
]:
    """Remove aperiodic 1/f background via two-pass linear log10-log10 regression.

    Returns ``(detrended_log10_psd, slope, intercept)`` restricted to the fitted
    frequency mask (all ``freqs > 0`` when ``fit_range`` is omitted). When
    ``return_info=True``, returns a 4-tuple appending
    ``info = {"r2", "freqs", "periodic", "aperiodic_log10"}``.
    """
    f = np.asarray(freqs, dtype=np.float64).ravel()
    p = np.asarray(psd, dtype=np.float64)
    if fit_range is not None:
        mask = (f >= float(fit_range[0])) & (f <= float(fit_range[1])) & (f > 0.0)
    else:
        mask = f > 0.0
    if np.count_nonzero(mask) < 3:
        raise ValueError("Need at least 3 positive frequency bins inside fit_range for 1/f detrending.")
    f_fit = f[mask]
    base_mask = _build_fit_keep_mask(f_fit, exclude_bands)
    if np.count_nonzero(base_mask) < 3:
        raise ValueError("Need at least 3 unexcluded frequency bins for 1/f detrending.")
    log_f = np.log10(f_fit)
    p_sub = np.compress(mask, p, axis=axis)
    pos_fin = np.isfinite(p_sub) & (p_sub > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(pos_fin, np.log10(np.where(pos_fin, p_sub, 1.0)), np.nan)
    if p.ndim == 1:
        resid, slope, intercept, r2 = _fit_one_over_f_1d(log_f, log_p, peak_z, base_mask)
        if not return_info:
            return resid, slope, intercept
        return resid, slope, intercept, {
            "r2": r2,
            "freqs": f_fit,
            "periodic": np.power(10.0, resid),
            "aperiodic_log10": slope * log_f + intercept,
        }
    moved = np.moveaxis(log_p, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    resid_flat = np.empty_like(flat)
    slopes = np.empty(flat.shape[1], dtype=np.float64)
    intercepts = np.empty(flat.shape[1], dtype=np.float64)
    r2s = np.empty(flat.shape[1], dtype=np.float64)
    for col in range(flat.shape[1]):
        try:
            resid_flat[:, col], slopes[col], intercepts[col], r2s[col] = _fit_one_over_f_1d(
                log_f, flat[:, col], peak_z, base_mask
            )
        except ValueError:
            resid_flat[:, col] = np.nan
            slopes[col] = np.nan
            intercepts[col] = np.nan
            r2s[col] = np.nan
    resid = np.moveaxis(resid_flat.reshape(moved.shape), 0, axis)
    slopes_out = slopes.reshape(moved.shape[1:])
    intercepts_out = intercepts.reshape(moved.shape[1:])
    if not return_info:
        return resid, slopes_out, intercepts_out
    aperiodic = np.moveaxis(
        (log_f[:, None] * slopes[None, :] + intercepts[None, :]).reshape(moved.shape), 0, axis
    )
    return resid, slopes_out, intercepts_out, {
        "r2": r2s.reshape(moved.shape[1:]),
        "freqs": f_fit,
        "periodic": np.power(10.0, resid),
        "aperiodic_log10": aperiodic,
    }


__all__ = [
    "compute_welch_psd",
    "compute_peak_frequency",
    "compute_bandpower",
    "detrend_one_over_f",
]
