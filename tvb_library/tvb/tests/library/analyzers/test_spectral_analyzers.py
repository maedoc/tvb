# -*- coding: utf-8 -*-
"""Unit tests for tvb.analyzers.spectral (bandpower single-bin bands, batched 1/f detrending)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tvb.analyzers.spectral import (
    _build_fit_keep_mask,
    _fit_one_over_f_1d,
    compute_bandpower,
    compute_welch_psd,
    detrend_one_over_f,
)


def _sine_psd(freq_sine: float = 10.0, fs: float = 1000.0, nperseg=None):
    t = np.arange(0.0, 10.0, 1.0 / fs)
    sig = np.sin(2.0 * np.pi * freq_sine * t)
    return compute_welch_psd(sig, fs, nperseg=nperseg)


def _single_bin_band_setup():
    # df = 3.90625 Hz, so 8-12 Hz holds exactly one Welch bin (11.71875 Hz).
    freqs, psd = _sine_psd()
    assert np.count_nonzero((freqs >= 8.0) & (freqs <= 12.0)) == 1
    return freqs, psd, int(np.flatnonzero((freqs >= 8.0) & (freqs <= 12.0))[0])


def test_single_bin_band_returns_bin_integral_and_warns():
    freqs, psd, k = _single_bin_band_setup()
    with pytest.warns(UserWarning, match=r"alpha.*8.*12.*df=3\.90625"):
        bp = compute_bandpower(freqs, psd, {"alpha": (8.0, 12.0)})
    alpha = bp["alpha"]
    assert alpha != 0.0
    # Same order as the fine-resolution truth (the single bin cannot capture the whole peak).
    freqs_fine, psd_fine = _sine_psd(nperseg=1000)
    truth = compute_bandpower(freqs_fine, psd_fine, {"alpha": (8.0, 12.0)})["alpha"]
    assert abs(alpha - truth) <= 0.5 * truth


def test_single_bin_band_absolute_equals_exact_closed_form():
    # Discriminating: the absolute single-bin value is exactly p[k] * (hi - lo).
    freqs, psd, k = _single_bin_band_setup()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bp = compute_bandpower(freqs, psd, {"alpha": (8.0, 12.0)})
    assert bp["alpha"] == psd[k] * (12.0 - 8.0)
    assert bp["alpha"] > 0.0


def test_single_bin_band_relative_equals_closed_form_over_total():
    # Discriminating (non-vacuous): relative == p[k]*(hi-lo) / total, total from the full grid,
    # and the value is strictly positive (the pre-fix code returned 0.0 here).
    freqs, psd, k = _single_bin_band_setup()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rel_bp = compute_bandpower(freqs, psd, {"alpha": (8.0, 12.0)}, relative=True)
    total = np.trapezoid(psd, x=freqs)
    expected = psd[k] * (12.0 - 8.0) / total
    assert expected > 0.0
    assert rel_bp["alpha"] > 0.0
    assert rel_bp["alpha"] == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_single_bin_band_propagates_nan_and_inf():
    # A single in-band bin holding NaN or Inf must propagate, not silently become 0.0.
    freqs, psd, k = _single_bin_band_setup()
    for bad in (np.nan, np.inf):
        psd_bad = psd.copy()
        psd_bad[k] = bad
        with pytest.warns(UserWarning):
            bp = compute_bandpower(freqs, psd_bad, {"alpha": (8.0, 12.0)})
        assert bp["alpha"] == bad or (np.isnan(bad) and np.isnan(bp["alpha"]))


def test_single_bin_band_nd_psd_any_axis():
    freqs, psd, k = _single_bin_band_setup()
    psd2 = np.stack([psd, 2.0 * psd], axis=1)  # (n_freqs, 2 channels), band along axis=0
    with pytest.warns(UserWarning):
        bp = compute_bandpower(freqs, psd2, {"alpha": (8.0, 12.0)}, axis=0)
    assert isinstance(bp["alpha"], np.ndarray) and bp["alpha"].shape == (2,)
    assert bp["alpha"][0] == psd2[k, 0] * (12.0 - 8.0)
    assert bp["alpha"][1] == pytest.approx(2.0 * bp["alpha"][0])


def test_single_bin_band_3d_psd():
    freqs, psd, k = _single_bin_band_setup()
    psd3 = np.stack([psd, 3.0 * psd], axis=1)[:, :, None] * np.ones((1, 2, 4))  # (n_f, 2, 4)
    with pytest.warns(UserWarning):
        bp = compute_bandpower(freqs, psd3, {"alpha": (8.0, 12.0)}, axis=0)
    assert bp["alpha"].shape == (2, 4)
    assert bp["alpha"][0, 0] == psd3[k, 0, 0] * (12.0 - 8.0)
    assert np.all(bp["alpha"] > 0.0)


def test_empty_band_stays_zero_without_warning():
    freqs = np.linspace(0.0, 128.0, 33)
    psd = np.exp(-freqs / 20.0)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        bp = compute_bandpower(freqs, psd, {"ultra": (200.0, 300.0)})
    assert bp["ultra"] == 0.0
    assert not [w for w in rec if issubclass(w.category, UserWarning)]


def test_multi_bin_band_matches_trapezoid_reference():
    freqs, psd = _sine_psd()
    bp = compute_bandpower(freqs, psd, {"beta": (13.0, 30.0)})
    mask = (freqs >= 13.0) & (freqs <= 30.0)
    assert np.count_nonzero(mask) >= 2
    ref = np.trapezoid(psd[mask], x=freqs[mask])
    assert bp["beta"] == pytest.approx(ref, rel=1e-12, abs=0.0)


def _reference_detrend_multichannel(freqs, psd, axis, peak_z=1.0, exclude_bands=None):
    """Pre-fix per-channel loop algorithm (reference for parity)."""
    f = np.asarray(freqs, dtype=np.float64).ravel()
    p = np.asarray(psd, dtype=np.float64)
    mask = f > 0.0
    f_fit = f[mask]
    base_mask = _build_fit_keep_mask(f_fit, exclude_bands)
    log_f = np.log10(f_fit)
    p_sub = np.compress(mask, p, axis=axis)
    pos_fin = np.isfinite(p_sub) & (p_sub > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(pos_fin, np.log10(np.where(pos_fin, p_sub, 1.0)), np.nan)
    moved = np.moveaxis(log_p, axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    resid_flat = np.empty_like(flat)
    slopes = np.empty(flat.shape[1])
    intercepts = np.empty(flat.shape[1])
    r2s = np.empty(flat.shape[1])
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
    return resid, slopes.reshape(moved.shape[1:]), intercepts.reshape(moved.shape[1:]), r2s.reshape(
        moved.shape[1:]
    )


@pytest.mark.parametrize(
    "shape,axis,exclude_bands",
    [
        ((129, 360), 0, None),
        ((68, 129), 1, None),
        ((129, 40), 0, ((2.0, 120.0),)),  # keep set narrowed to a few adjacent high bins
    ],
)
def test_detrend_batched_matches_per_channel_reference(shape, axis, exclude_bands):
    rng = np.random.default_rng(0)
    n_f = shape[axis]
    freqs = np.linspace(1.0, 128.0, n_f)
    base = 10.0 ** (-1.0 * np.log10(freqs) + 1.0)
    noise = 1.0 + 0.01 * rng.standard_normal(shape)
    psd = base[:, None] * noise if axis == 0 else noise * base[None, :]
    r_old, s_old, i_old, r2_old = _reference_detrend_multichannel(freqs, psd, axis, exclude_bands=exclude_bands)
    r_new, s_new, i_new = detrend_one_over_f(freqs, psd, axis=axis, exclude_bands=exclude_bands)
    _, _, _, info = detrend_one_over_f(freqs, psd, axis=axis, exclude_bands=exclude_bands, return_info=True)
    assert np.nanmax(np.abs(r_new - r_old)) <= 1e-12
    assert np.nanmax(np.abs(s_new - s_old)) <= 1e-12
    assert np.nanmax(np.abs(i_new - i_old)) <= 1e-12
    assert np.nanmax(np.abs(info["r2"] - r2_old)) <= 1e-12
    assert info["periodic"].shape == r_new.shape
    assert np.allclose(info["periodic"], 10.0 ** r_new)


def test_detrend_3d_psd_parity_and_shapes():
    rng = np.random.default_rng(1)
    freqs = np.linspace(1.0, 128.0, 65)
    base = 10.0 ** (-1.0 * np.log10(freqs) + 1.0)
    psd = base[:, None, None] * (1.0 + 0.01 * rng.standard_normal((65, 2, 3)))
    r_old, s_old, i_old, _ = _reference_detrend_multichannel(freqs, psd, 0)
    r_new, s_new, i_new = detrend_one_over_f(freqs, psd, axis=0)
    assert r_new.shape == psd.shape and s_new.shape == (2, 3) and i_new.shape == (2, 3)
    assert np.nanmax(np.abs(r_new - r_old)) <= 1e-12
    assert np.nanmax(np.abs(s_new - s_old)) <= 1e-12
    assert np.nanmax(np.abs(i_new - i_old)) <= 1e-12


def test_detrend_nan_isolation_per_channel():
    freqs = np.linspace(1.0, 128.0, 129)
    base = 10.0 ** (-1.0 * np.log10(freqs) + 1.0)
    psd = np.repeat(base[:, None], 5, axis=1)
    psd[2:, 2] = np.nan  # channel 2 keeps only 2 finite bins -> must come out NaN
    resid, slope, intercept = detrend_one_over_f(freqs, psd, axis=0)
    assert np.all(np.isnan(resid[:, 2])) and np.isnan(slope[2]) and np.isnan(intercept[2])
    others = [0, 1, 3, 4]
    assert np.all(np.isfinite(resid[:, others]))
    assert np.all(np.isfinite(slope[others])) and np.all(np.isfinite(intercept[others]))


def test_detrend_rank_deficient_design_is_nan():
    # Duplicate frequencies: every kept log_f is identical, so the design is rank-deficient
    # and the fit must come back NaN, not a plausible-looking finite line.
    freqs = np.full(16, 8.0)
    psd = np.repeat((10.0 ** np.linspace(-1.0, 1.0, 16))[:, None], 3, axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resid, slope, intercept = detrend_one_over_f(freqs, psd, axis=0)
    assert np.all(np.isnan(slope)) and np.all(np.isnan(intercept)) and np.all(np.isnan(resid))


def test_detrend_1d_pure_one_over_f():
    freqs = np.linspace(1.0, 128.0, 129)
    psd = 10.0 ** (-1.0 * np.log10(freqs) + 1.0)
    resid, slope, intercept, info = detrend_one_over_f(freqs, psd, return_info=True)
    assert slope == pytest.approx(-1.0, abs=1e-10)
    assert intercept == pytest.approx(1.0, abs=1e-10)
    assert np.max(np.abs(resid)) < 1e-10
    assert info["r2"] == pytest.approx(1.0, abs=1e-12)
    assert info["freqs"].shape == freqs.shape
