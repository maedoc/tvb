# -*- coding: utf-8 -*-
"""Phase-locking value (PLV) and global interaction measure (GIM) analyzers."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert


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
    arr = arr - np.mean(arr, axis=0, keepdims=True)
    if band is not None:
        if fs is None or fs <= 0.0:
            raise ValueError("fs > 0 is required when band=(lo, hi) is specified.")
        lo, hi = float(band[0]), float(band[1])
        nyq = 0.5 * float(fs)
        if not (0.0 < lo < hi < nyq):
            raise ValueError(f"Invalid band ({lo}, {hi}) for Nyquist {nyq} Hz.")
        b, a = butter(int(order), [lo / nyq, hi / nyq], btype="band")
        if arr.shape[0] > 3 * max(len(a), len(b)):
            arr = filtfilt(b, a, arr, axis=0)
    return np.angle(hilbert(arr, axis=0))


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
    if trim > 0 and phase.shape[0] > 2 * trim:
        phase = phase[trim:-trim]
    z = np.exp(1j * phase)  # (T, N)
    plv = np.abs((z.T @ np.conj(z)) / float(z.shape[0]))
    np.fill_diagonal(plv, 1.0)
    return np.clip(plv, 0.0, 1.0)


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
    hop = max(1, seg // 2)
    win = np.hanning(seg)
    norm_w = float(np.sum(win * win))
    freqs = np.fft.rfftfreq(seg, d=1.0 / float(fs))
    csd = np.zeros((freqs.size, n_ch, n_ch), dtype=np.complex128)
    n_win = 0
    for start in range(0, n_t - seg + 1, hop):
        chunk = arr[start : start + seg]
        chunk = (chunk - chunk.mean(axis=0, keepdims=True)) * win[:, None]
        spec = np.fft.rfft(chunk, axis=0)
        csd += np.einsum("fi,fj->fij", spec, np.conj(spec))
        n_win += 1
    if n_win == 0:
        return 0.0
    csd /= float(n_win) * max(norm_w, eps)
    if band is not None:
        mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    else:
        mask = freqs > 0.0
    if not np.any(mask):
        return 0.0
    vals = []
    eye = np.eye(n_ch, dtype=np.float64)
    for mat in csd[mask]:
        re = mat.real
        im = mat.imag
        reg = eps * max(float(np.trace(re)) / float(n_ch), 1.0)
        re_reg = re + reg * eye
        try:
            x = np.linalg.solve(re_reg, im)
            val = float(np.trace(x @ x.T)) / float(2 * n_ch)
            if np.isfinite(val):
                vals.append(max(0.0, val))
        except np.linalg.LinAlgError:
            continue
    return float(np.mean(vals)) if vals else 0.0


__all__ = ["compute_plv", "compute_gim"]
