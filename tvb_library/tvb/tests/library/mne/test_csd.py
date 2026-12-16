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

"""End-to-end tests for MNE-Python CSD / PSD bridge and TVB DCM-CSD fitting."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tvb.mne import (
    ForwardOperator,
    csd_from_mne,
    spectrum_from_mne,
    tvb_csd_to_mne,
)
from tvb.simulator import models
from tvb.simulator.fit import (
    CSDFitProblem,
    FitParameter,
    ScipyOptimizer,
    csd_to_psd,
)


def _make_synthetic_forward_op(n_raw_ch: int = 6, n_sources: int = 4, seed: int = 101):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed)
    ch_names = [f"A{i + 1}" for i in range(n_raw_ch)]
    src_names = [f"roi_{i}" for i in range(n_sources)]
    raw_gain = rng.normal(0.0, 1.0, (n_raw_ch, n_sources))

    # Adjacent bipolar montage: (n_raw_ch - 1, n_raw_ch)
    n_out = n_raw_ch - 1
    M = np.zeros((n_out, n_raw_ch), dtype=np.float64)
    out_ch_names = []
    for i in range(n_out):
        M[i, i] = 1.0
        M[i, i + 1] = -1.0
        out_ch_names.append(f"{ch_names[i]}-{ch_names[i + 1]}")

    # Symmetric positive-definite whitener W_cov
    A = rng.normal(0.0, 0.25, (n_out, n_out))
    W_cov = 0.5 * (A + A.T) + 2.0 * np.eye(n_out)
    G_eff = W_cov @ M @ raw_gain

    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="seeg")
    fwd_op = ForwardOperator(
        gain=G_eff,
        raw_gain=raw_gain,
        ch_names=ch_names,
        out_ch_names=out_ch_names,
        ch_types=["seeg"] * n_raw_ch,
        source_names=src_names,
        modality="SEEG",
        info=info,
        montage_matrix=M,
        whitener=W_cov,
    )
    return fwd_op


def _make_oscillatory_raw_and_epochs(fwd_op: ForwardOperator, seed: int = 202):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed)
    sfreq = float(fwd_op.info["sfreq"])
    n_sec = 8.0
    n_times = int(sfreq * n_sec)
    t = np.arange(n_times) / sfreq
    n_src = fwd_op.n_sources

    # Synthetic parcel oscillations (~10 Hz alpha + pink/white background)
    src_ts = np.zeros((n_src, n_times), dtype=np.float64)
    for k in range(n_src):
        phase = 0.4 * k
        src_ts[k] = (
            1.5 * np.sin(2.0 * np.pi * 10.0 * t + phase)
            + 0.4 * np.sin(2.0 * np.pi * 18.0 * t + 1.1 * phase)
            + 0.3 * rng.standard_normal(n_times)
        )

    # Project to raw monopolar channels + sensor noise
    sensor_data = fwd_op.raw_gain @ src_ts + 0.15 * rng.standard_normal((len(fwd_op.ch_names), n_times))
    raw = mne.io.RawArray(sensor_data, fwd_op.info.copy(), verbose=False)
    epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose=False)
    return raw, epochs


def test_csd_from_mne_exact_montage_and_whitener_projection():
    mne = pytest.importorskip("mne")
    fwd_op = _make_synthetic_forward_op(n_raw_ch=6, n_sources=4, seed=101)
    raw, epochs = _make_oscillatory_raw_and_epochs(fwd_op, seed=202)

    csd_by_method = {}
    for method in ("multitaper", "fourier"):
        freqs, csd_eff = csd_from_mne(
            epochs, fmin=2.0, fmax=35.0, method=method, forward_op=fwd_op
        )
        csd_by_method[method] = (freqs, csd_eff)
        assert freqs.ndim == 1 and freqs.size > 5
        assert csd_eff.shape == (freqs.size, fwd_op.n_out, fwd_op.n_out)
        assert np.allclose(csd_eff, np.conj(np.swapaxes(csd_eff, -1, -2)), atol=1e-13)

        # Reference: explicitly apply W @ M to epoch waveforms first, then estimate CSD
        Y_epochs = fwd_op.apply_to_data(epochs, as_tvb_target=False)
        info_out = mne.create_info(
            ch_names=fwd_op.out_ch_names, sfreq=float(fwd_op.info["sfreq"]), ch_types="seeg"
        )
        ep_out = mne.EpochsArray(Y_epochs, info_out, verbose=False)
        freqs_ref, csd_ref = csd_from_mne(
            ep_out, fmin=2.0, fmax=35.0, method=method, forward_op=None
        )
        np.testing.assert_allclose(freqs, freqs_ref, atol=1e-12)
        np.testing.assert_allclose(csd_eff, csd_ref, rtol=1e-10, atol=1e-12)

    # Also verify RawArray input path matches Epochs multitaper result
    freqs_mt, csd_mt = csd_by_method["multitaper"]
    freqs_raw, csd_raw = csd_from_mne(
        raw, fmin=2.0, fmax=35.0, method="multitaper", forward_op=fwd_op, epoch_duration=2.0
    )
    assert freqs_raw.shape == freqs_mt.shape
    np.testing.assert_allclose(csd_raw, csd_mt, rtol=1e-10, atol=1e-12)


def test_spectrum_from_mne_matched_to_forward_op():
    mne = pytest.importorskip("mne")
    fwd_op = _make_synthetic_forward_op(n_raw_ch=6, n_sources=4, seed=103)
    raw, epochs = _make_oscillatory_raw_and_epochs(fwd_op, seed=204)

    freqs_r, psd_r = spectrum_from_mne(raw, fmin=2.0, fmax=35.0, method="welch", forward_op=fwd_op)
    assert psd_r.shape == (freqs_r.size, fwd_op.n_out)
    assert np.all(psd_r >= 0.0)
    # Peak should be near 10 Hz
    peak_freq = freqs_r[int(np.argmax(psd_r.mean(axis=1)))]
    assert 8.0 <= peak_freq <= 12.0

    freqs_e, psd_e = spectrum_from_mne(epochs, fmin=2.0, fmax=35.0, method="multitaper", forward_op=fwd_op)
    assert psd_e.shape == (freqs_e.size, fwd_op.n_out)
    assert np.all(psd_e >= 0.0)

    # Compare against explicit transformed raw
    Y_raw = fwd_op.apply_to_data(raw, as_tvb_target=False)
    info_out = mne.create_info(
        ch_names=fwd_op.out_ch_names, sfreq=float(fwd_op.info["sfreq"]), ch_types="seeg"
    )
    raw_out = mne.io.RawArray(Y_raw, info_out, verbose=False)
    freqs_ref, psd_ref = spectrum_from_mne(raw_out, fmin=2.0, fmax=35.0, method="welch")
    np.testing.assert_allclose(freqs_r, freqs_ref, atol=1e-12)
    np.testing.assert_allclose(psd_r, psd_ref, rtol=1e-10, atol=1e-12)

    # Verify tmin/tmax crop works identically with forward_op (montage+whitener)
    freqs_crop, psd_crop = spectrum_from_mne(
        raw, fmin=2.0, fmax=35.0, method="welch", forward_op=fwd_op, tmin=1.0, tmax=5.0
    )
    freqs_crop_ref, psd_crop_ref = spectrum_from_mne(
        raw_out, fmin=2.0, fmax=35.0, method="welch", tmin=1.0, tmax=5.0
    )
    np.testing.assert_allclose(freqs_crop, freqs_crop_ref, atol=1e-12)
    np.testing.assert_allclose(psd_crop, psd_crop_ref, rtol=1e-10, atol=1e-12)


def test_end_to_end_mne_csd_to_tvb_dcm_fit_and_back_to_mne():
    mne = pytest.importorskip("mne")
    fwd_op = _make_synthetic_forward_op(n_raw_ch=6, n_sources=4, seed=303)
    _, epochs = _make_oscillatory_raw_and_epochs(fwd_op, seed=404)

    # 1. Empirical CSD in ForwardOperator space (montage + whitener fused)
    freqs, emp_csd = csd_from_mne(
        epochs, fmin=4.0, fmax=28.0, method="multitaper", forward_op=fwd_op, bandwidth=3.0
    )
    # Subsample frequency grid for fast test execution
    sl = slice(None, None, 3)
    freqs_sub = freqs[sl]
    emp_csd_sub = emp_csd[sl]

    # 2. Fit TVB Generic2dOscillator whole-brain DCM-CSD through ForwardOperator
    rng = np.random.default_rng(505)
    W = rng.uniform(0.2, 0.8, (4, 4))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)
    L = rng.uniform(30.0, 80.0, (4, 4))
    L = 0.5 * (L + L.T)
    np.fill_diagonal(L, 0.0)

    g2d = models.Generic2dOscillator(
        a=np.array([-0.5]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([0.02]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    g2d.configure()

    prob = CSDFitProblem(
        g2d,
        weights=W,
        tract_lengths=L,
        speed=5.0,
        freqs_hz=freqs_sub,
        target_csd=emp_csd_sub,
        params=[
            FitParameter("model.a", initial=-0.5, bounds=(-2.0, -0.05)),
            FitParameter("coupling.a", initial=0.05, bounds=(0.001, 0.3)),
            FitParameter("noise.inn_sigma", initial=1.0, positive=True),
            FitParameter("noise.obs_sigma", initial=0.5, positive=True),
            FitParameter("obs.scale", initial=1.0, positive=True),
        ],
        gain=fwd_op,
        loss="log_csd_mse",
    )
    loss0 = prob.evaluate(prob.initial_z(), compute_grad=False).loss
    res = ScipyOptimizer("L-BFGS-B", maxiter=25).run(prob)
    assert res.loss < loss0

    # 3. Wrap predicted CSD back into MNE CrossSpectralDensity
    f_pred, csd_pred = prob.predict(res.z)
    mne_csd = tvb_csd_to_mne(f_pred, csd_pred, fwd_op)
    assert isinstance(mne_csd, mne.time_frequency.CrossSpectralDensity)
    assert list(mne_csd.ch_names) == fwd_op.out_ch_names
    np.testing.assert_allclose(mne_csd.frequencies, f_pred, atol=1e-12)
    for fi, f in enumerate(f_pred):
        np.testing.assert_allclose(mne_csd.get_data(frequency=float(f)), csd_pred[fi], atol=1e-12)

    # Also test tvb_csd_to_mne with ch_names list and with mne.Info
    mne_csd_names = tvb_csd_to_mne(f_pred, csd_pred, fwd_op.out_ch_names, n_fft=400)
    assert mne_csd_names.n_fft == 400
    assert csd_to_psd(csd_pred).shape == (f_pred.size, fwd_op.n_out)


def test_tvb_mne_csd_is_lazy_import():
    code = """
import sys
sys.modules['mne'] = None
import tvb.mne
from tvb.mne.csd import csd_from_mne, spectrum_from_mne, tvb_csd_to_mne
for fn in (
    lambda: csd_from_mne(None),
    lambda: spectrum_from_mne(None),
    lambda: tvb_csd_to_mne([1.0], [[[1.0]]], ['ch0']),
):
    try:
        fn()
    except ImportError as exc:
        assert 'pip install tvb-library[mne]' in str(exc), str(exc)
    else:
        raise AssertionError('Expected ImportError when mne is unavailable')
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
