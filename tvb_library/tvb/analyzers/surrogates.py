# -*- coding: utf-8 -*-
"""Surrogate time-series generators for statistical null testing."""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

__all__ = [
    "phase_randomize_surrogate",
    "circular_shift_surrogates",
]


def _resolve_rng(
    seed: Optional[int],
    rng: Optional[np.random.Generator],
) -> np.random.Generator:
    if rng is not None and seed is not None:
        raise ValueError("Specify either seed or rng, not both.")
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def phase_randomize_surrogate(
    ts: np.ndarray,
    *,
    joint: bool = True,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    axis: int = 0,
) -> np.ndarray:
    """Generate a Fourier phase-randomized surrogate preserving power spectra.

    When ``joint=True`` (Prichard & Theiler 1994), a single random phase per
    frequency bin is applied across all channels, preserving both individual
    power spectra and static cross-spectra / functional connectivity. When
    ``joint=False``, each channel receives independent random phases.
    """
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim == 0:
        return arr.copy()
    ax = normalize_axis_index(int(axis), arr.ndim)
    moved = np.moveaxis(arr, ax, 0)
    n_t = moved.shape[0]
    if n_t < 4:
        return arr.copy()

    gen = _resolve_rng(seed, rng)
    spec = np.fft.rfft(moved, axis=0)
    n_freq = spec.shape[0]
    stop = n_freq - 1 if (n_t % 2 == 0) else n_freq
    n_pos = stop - 1
    if n_pos > 0:
        if joint:
            shape = (n_pos,) + (1,) * (spec.ndim - 1)
        else:
            shape = (n_pos,) + spec.shape[1:]
        phases = gen.uniform(0.0, 2.0 * np.pi, size=shape)
        spec[1:stop] = spec[1:stop] * np.exp(1j * phases)

    surr = np.fft.irfft(spec, n=n_t, axis=0)
    return np.moveaxis(surr, 0, ax)


def circular_shift_surrogates(
    ts: np.ndarray,
    n_surrogates: int = 50,
    *,
    min_shift_frac: float = 0.1,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    axis: int = 0,
) -> np.ndarray:
    """Generate circularly shifted surrogates of shape ``(n_surrogates, *ts.shape)``.

    Shifts are drawn uniformly from ``[lo, n_t - lo]`` along ``axis``, where
    ``lo = max(1, round(min_shift_frac * n_t))`` (falling back to ``[0, n_t)``
    when ``n_t <= 2``).
    """
    arr = np.asarray(ts, dtype=np.float64)
    n_s = int(n_surrogates)
    if n_s < 1:
        raise ValueError(f"n_surrogates must be >= 1, got {n_surrogates}.")
    frac = float(min_shift_frac)
    if not (0.0 <= frac < 0.5):
        raise ValueError(f"min_shift_frac must be in [0, 0.5), got {min_shift_frac}.")
    if arr.ndim == 0:
        raise ValueError("circular_shift_surrogates requires at least a 1-D array.")

    ax = normalize_axis_index(int(axis), arr.ndim)
    moved = np.moveaxis(arr, ax, 0)
    n_t = moved.shape[0]
    gen = _resolve_rng(seed, rng)
    if n_t <= 2:
        shifts = gen.integers(0, max(1, n_t), size=n_s)
    else:
        lo = max(1, int(round(frac * n_t)))
        hi = max(lo + 1, n_t - lo + 1)
        shifts = gen.integers(lo, hi, size=n_s)
    idx = (np.arange(n_t)[None, :] - shifts[:, None]) % max(1, n_t)
    out = moved[idx]  # (n_surrogates, n_t, *rest)
    return np.moveaxis(out, 1, ax + 1)
