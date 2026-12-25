# -*- coding: utf-8 -*-
"""Phase-locking value (PLV) and global interaction measure (GIM) analyzers."""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, sosfiltfilt

from tvb.analyzers.surrogates import circular_shift_surrogates


def _analytic_phase(
    ts: np.ndarray,
    *,
    fs: Optional[float] = None,
    band: Optional[Tuple[float, float]] = None,
    axis: int = 0,
    order: int = 3,
) -> np.ndarray:
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if axis != 0:
        arr = np.moveaxis(arr, axis, 0)
    tiny = np.finfo(np.float64).tiny
    raw_scale = np.max(np.abs(arr), axis=0, keepdims=True)
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    dead = np.max(np.abs(centered), axis=0) <= 1e-12 * np.maximum(raw_scale[0], tiny)
    arr = centered
    if band is not None:
        if fs is None or fs <= 0.0:
            raise ValueError("fs > 0 is required when band=(lo, hi) is specified.")
        lo, hi = float(band[0]), float(band[1])
        nyq = 0.5 * float(fs)
        if not (0.0 < lo < hi < nyq):
            raise ValueError(f"Invalid band ({lo}, {hi}) for Nyquist {nyq} Hz.")
        sos = butter(int(order), [lo / nyq, hi / nyq], btype="band", output="sos")
        ntaps = 2 * sos.shape[0] + 1 - min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
        padlen = 3 * ntaps
        if arr.shape[0] <= padlen:
            raise ValueError(
                f"Signal length ({arr.shape[0]}) <= sosfiltfilt padlen ({padlen}) "
                f"for band=({lo}, {hi}); provide a longer signal."
            )
        arr = sosfiltfilt(sos, arr, axis=0)
        bp_scale = np.max(np.abs(arr), axis=0)
        dead = dead | (bp_scale <= 1e-12 * np.maximum(raw_scale[0], tiny))
    phase = np.angle(hilbert(arr, axis=0))
    if np.any(dead):
        phase[:, dead] = np.nan
    return phase


def compute_plv(
    ts: np.ndarray,
    *,
    fs: Optional[float] = None,
    band: Optional[Tuple[float, float]] = None,
    axis: int = 0,
    trim: int = 0,
    order: int = 3,
) -> np.ndarray:
    """Compute pairwise Phase-Locking Value (PLV) matrix across channels.

    Parameters
    ----------
    ts : ndarray
        Real-valued time series with time along ``axis`` and channels on the
        remaining axis (2-D array ``(T, N)`` when ``axis=0``).
    fs : float, optional
        Sampling rate in Hz (required if ``band`` is provided).
    band : tuple of (lo, hi), optional
        Band-pass filter frequencies in Hz applied before Hilbert transform.
    axis : int, default=0
        Time axis index.
    trim : int, default=0
        Number of samples to trim from both ends to suppress edge artifacts.
    order : int, default=3
        Butterworth band-pass filter order.

    Returns
    -------
    ndarray of shape ``(N, N)``
        Symmetric PLV matrix in ``[0, 1]`` with ones on the diagonal.
    """
    phase = _analytic_phase(ts, fs=fs, band=band, axis=axis, order=order)
    if trim > 0:
        if phase.shape[0] > 2 * trim:
            phase = phase[trim:-trim]
        else:
            warnings.warn(
                f"trim={trim} ignored because 2 * trim >= signal length ({phase.shape[0]}).",
                UserWarning,
                stacklevel=2,
            )
    z = np.exp(1j * phase)  # (T, N)
    plv = np.abs((z.T @ np.conj(z)) / float(z.shape[0]))
    np.fill_diagonal(plv, 1.0)
    return np.clip(plv, 0.0, 1.0)


def _epoched_csd(
    arr: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Hanning-windowed, epoch-averaged cross-spectral density ``(F, N, N)``."""
    n_t, n_ch = arr.shape
    seg = max(4, min(n_t, int(nperseg)))
    hop = max(1, seg - min(seg - 1, max(0, int(noverlap))))
    win = np.hanning(seg)
    norm_w = max(float(np.sum(win * win)), eps)
    freqs = np.fft.rfftfreq(seg, d=1.0 / float(fs))
    csd = np.zeros((freqs.size, n_ch, n_ch), dtype=np.complex128)
    n_win = 0
    for start in range(0, n_t - seg + 1, hop):
        chunk = arr[start : start + seg]
        chunk = (chunk - chunk.mean(axis=0, keepdims=True)) * win[:, None]
        spec = np.fft.rfft(chunk, axis=0)
        csd += np.einsum("fi,fj->fij", spec, np.conj(spec))
        n_win += 1
    if n_win > 0:
        csd /= float(n_win) * norm_w
    return freqs, csd


def compute_gim(
    ts: np.ndarray,
    *,
    fs: float,
    band: Optional[Tuple[float, float]] = None,
    nperseg: Optional[int] = None,
    eps: float = 1e-12,
) -> float:
    """Compute Global Interaction Measure (GIM; Ewald et al. 2012) across channels.

    Measures the average normalized multivariate imaginary part of coherency
    between all channels: ``GIM = mean_f tr(Im(C(f)) Re(C(f))^{-1} Im(C(f))^T Re(C(f))^{-1}) / (2 N)``.
    For a purely real / zero-lag instantaneous mixture, ``GIM == 0``.
    """
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (time, channels), got shape {arr.shape}.")
    n_t, n_ch = arr.shape
    if n_ch < 2 or n_t < 8:
        return 0.0
    seg = int(min(n_t, 256 if nperseg is None else nperseg))
    freqs, csd = _epoched_csd(arr, fs, seg, seg // 2, eps=eps)
    mask = ((freqs >= float(band[0])) & (freqs <= float(band[1]))) if band is not None else (freqs > 0.0)
    if not np.any(mask):
        return 0.0
    mats = csd[mask]
    re = mats.real
    im = mats.imag
    traces = np.trace(re, axis1=1, axis2=2) / float(n_ch)
    reg = eps * np.maximum(traces, 1e-30)
    re_reg = re + reg[:, None, None] * np.eye(n_ch, dtype=np.float64)[None, :, :]
    vals = []
    try:
        x = np.linalg.solve(re_reg, im)
        tr_vals = -np.einsum("fij,fji->f", x, x) / float(2 * n_ch)
        finite = tr_vals[np.isfinite(tr_vals)]
        if finite.size:
            vals.extend(np.maximum(0.0, finite).tolist())
    except np.linalg.LinAlgError:
        return 0.0
    return float(np.mean(vals)) if vals else 0.0


def compute_gim_matrix(
    ts: np.ndarray,
    fs: float,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    epoch_s: float = 1.0,
    overlap: float = 0.5,
    *,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute pairwise unnormalized Global Interaction Measure (GIM) FC matrix in ``[0, 1]``.

    Uses 50%-overlapping Hanning-windowed epochs (configurable via ``epoch_s`` and
    ``overlap``) to estimate the cross-spectral density ``C(f)`` and computes the
    exact bivariate Ewald et al. (2012) GIM for each channel pair:
    ``GIM_ij(f) = Im(C_ij)^2 / (Re(C_ii) Re(C_jj) - Re(C_ij)^2)``,
    averaged across frequencies in ``[fmin, fmax]``. Values are NOT max-normalized
    so single outlier pairs cannot suppress the rest of the matrix.
    """
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (time, channels), got shape {arr.shape}.")
    n_t, n_ch = arr.shape
    if n_ch < 2 or n_t < 8:
        return np.zeros((n_ch, n_ch), dtype=np.float64)
    arr_scale = float(np.max(np.abs(arr)))
    if arr_scale == 0.0:
        return np.zeros((n_ch, n_ch), dtype=np.float64)
    if np.isfinite(arr_scale):
        arr = arr / arr_scale
    seg = max(8, min(n_t, int(round(float(epoch_s) * float(fs)))))
    noverlap = int(round(seg * float(np.clip(overlap, 0.0, 0.95))))
    freqs, csd = _epoched_csd(arr, fs, seg, noverlap, eps=eps)
    lo = 0.0 if fmin is None else float(fmin)
    hi = float(freqs[-1]) if fmax is None else float(fmax)
    mask = (freqs >= lo) & (freqs <= hi) & (freqs > 0.0)
    if not np.any(mask):
        return np.zeros((n_ch, n_ch), dtype=np.float64)
    mats = csd[mask]
    re = mats.real
    im = mats.imag
    diag = np.maximum(np.diagonal(re, axis1=1, axis2=2), 0.0)
    denom = diag[:, :, None] * diag[:, None, :] - re * re
    scale = np.maximum(diag[:, :, None] * diag[:, None, :], np.finfo(np.float64).tiny)
    safe = denom > (eps * scale)
    gim_f = np.zeros_like(re)
    np.divide(im * im, denom, out=gim_f, where=safe)
    gim = np.mean(np.clip(gim_f, 0.0, 1.0), axis=0)
    gim = 0.5 * (gim + gim.T)
    np.fill_diagonal(gim, 0.0)
    return gim


def compute_kuramoto_order(
    phases_or_ts: np.ndarray,
    *,
    fs: Optional[float] = None,
    band: Optional[Tuple[float, float]] = None,
    is_phase: bool = False,
    axis: int = 0,
    trim: int = 0,
) -> Tuple[np.ndarray, float, float]:
    """Compute vectorized Kuramoto order parameter time series, synchrony, and metastability.

    Returns ``(order_t, synchrony, metastability)`` where ``synchrony = mean(order_t)``
    and ``metastability = std(order_t)``.
    """
    if is_phase:
        phase = np.asarray(phases_or_ts, dtype=np.float64)
        if phase.ndim == 1:
            phase = phase[:, None]
        if axis != 0:
            phase = np.moveaxis(phase, axis, 0)
    else:
        phase = _analytic_phase(phases_or_ts, fs=fs, band=band, axis=axis)
    if trim > 0:
        if phase.shape[0] > 2 * trim:
            phase = phase[trim:-trim]
        else:
            warnings.warn(
                f"trim={trim} ignored because 2 * trim >= signal length ({phase.shape[0]}).",
                UserWarning,
                stacklevel=2,
            )
    order_t = np.abs(np.mean(np.exp(1j * phase), axis=1))
    return order_t, float(np.mean(order_t)), float(np.std(order_t))


def _bandpass_hilbert_1d(
    sig: np.ndarray,
    fs: float,
    band: Tuple[float, float],
    order: int,
    *,
    allow_short: bool = False,
) -> Optional[np.ndarray]:
    arr = np.asarray(sig, dtype=np.float64).ravel()
    arr = arr - np.mean(arr)
    lo, hi = float(band[0]), float(band[1])
    nyq = 0.5 * float(fs)
    if not (0.0 < lo < hi < nyq):
        raise ValueError(f"Invalid band ({lo}, {hi}) for Nyquist {nyq} Hz.")
    b, a = butter(int(order), [lo / nyq, hi / nyq], btype="band")
    padlen = 3 * max(len(a), len(b))
    if arr.size <= padlen:
        if allow_short:
            return None
        raise ValueError(
            f"Signal length ({arr.size}) <= filtfilt padlen ({padlen}) for band=({lo}, {hi}); "
            "provide a longer signal or pass allow_short=True to return NaN."
        )
    return hilbert(filtfilt(b, a, arr))


def _nan_pac_result(nb: int, n_s: int) -> Dict[str, Any]:
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    out: Dict[str, Any] = {
        "mi": float("nan"),
        "bin_centers": 0.5 * (edges[:-1] + edges[1:]),
        "amp_dist": np.full(nb, np.nan, dtype=np.float64),
    }
    if n_s > 0:
        out["null_mean"] = float("nan")
        out["null_std"] = float("nan")
        out["null_p"] = float("nan")
        out["zscore"] = float("nan")
    return out


def _tort_mi_from_bins(
    bin_idx: np.ndarray,
    amp: np.ndarray,
    n_bins: int,
    counts: np.ndarray,
) -> Tuple[float, np.ndarray]:
    sums = np.bincount(bin_idx, weights=amp, minlength=n_bins)
    mean_amp = np.divide(sums, counts, out=np.zeros(n_bins, dtype=np.float64), where=counts > 0)
    total = float(np.sum(mean_amp))
    if total <= 1e-30:
        return 0.0, np.full(n_bins, 1.0 / float(n_bins), dtype=np.float64)
    p = mean_amp / total
    pos = p > 0.0
    entropy = -float(np.sum(p[pos] * np.log(p[pos])))
    log_n = float(np.log(n_bins))
    mi = float(np.clip((log_n - entropy) / log_n, 0.0, 1.0))
    return mi, p


def compute_pac_mi(
    v_phase: np.ndarray,
    v_amp: np.ndarray,
    fs: float,
    phase_band: Tuple[float, float],
    amp_band: Tuple[float, float],
    *,
    n_bins: int = 18,
    n_surrogates: int = 0,
    seed: Optional[int] = None,
    order: int = 3,
    trim: int = 0,
    allow_short: bool = False,
) -> Dict[str, Any]:
    """Compute Tort et al. (2010) KL-divergence PAC Modulation Index.

    Optionally evaluates circular-shift surrogates (``n_surrogates > 0``) to
    return ``null_mean``, ``null_std``, ``null_p``, and ``zscore``.
    Raises ``ValueError`` when signal length ``<= filtfilt padlen`` unless
    ``allow_short=True``, in which case ``np.nan`` metrics are returned instead
    of silently skipping the bandpass filter.
    """
    if float(fs) <= 0.0:
        raise ValueError(f"fs must be positive, got {fs!r}.")
    nb = int(n_bins)
    if nb < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")
    n_s = int(n_surrogates)
    phase_sig = _bandpass_hilbert_1d(v_phase, fs, phase_band, order, allow_short=allow_short)
    amp_sig = _bandpass_hilbert_1d(v_amp, fs, amp_band, order, allow_short=allow_short)
    if phase_sig is None or amp_sig is None:
        return _nan_pac_result(nb, n_s)
    phase = np.angle(phase_sig)
    amp = np.abs(amp_sig)
    if phase.size != amp.size:
        raise ValueError(f"v_phase length {phase.size} != v_amp length {amp.size}.")
    if trim > 0:
        if phase.size > 2 * trim:
            phase = phase[trim:-trim]
            amp = amp[trim:-trim]
        else:
            warnings.warn(
                f"trim={trim} ignored because 2 * trim >= signal length ({phase.size}).",
                UserWarning,
                stacklevel=2,
            )
    bin_idx = np.clip(
        np.floor((phase + np.pi) / (2.0 * np.pi) * nb).astype(np.intp), 0, nb - 1
    )
    counts = np.bincount(bin_idx, minlength=nb).astype(np.float64)
    mi, amp_dist = _tort_mi_from_bins(bin_idx, amp, nb, counts)
    edges = np.linspace(-np.pi, np.pi, nb + 1)
    out: Dict[str, Any] = {
        "mi": mi,
        "bin_centers": 0.5 * (edges[:-1] + edges[1:]),
        "amp_dist": amp_dist,
    }
    if n_s > 0:
        shifted = circular_shift_surrogates(amp, n_surrogates=n_s, seed=seed)
        null_mis = np.array(
            [_tort_mi_from_bins(bin_idx, shifted[i], nb, counts)[0] for i in range(n_s)],
            dtype=np.float64,
        )
        null_mean = float(np.mean(null_mis))
        null_std = float(np.std(null_mis))
        out["null_mean"] = null_mean
        out["null_std"] = null_std
        out["null_p"] = float((np.sum(null_mis >= mi) + 1.0) / float(n_s + 1))
        out["zscore"] = float((mi - null_mean) / max(null_std, 1e-12))
    return out


__all__ = [
    "compute_plv",
    "compute_gim",
    "compute_gim_matrix",
    "compute_kuramoto_order",
    "compute_pac_mi",
]
