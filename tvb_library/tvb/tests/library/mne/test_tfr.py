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

"""Unit and end-to-end tests for MNE-Python TFR, Hilbert envelope, STFT tokens,
and TVB FitProblem / AttnMAFEstimator integration (:mod:`tvb.mne.tfr`).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tvb.mne.forward import ForwardOperator
from tvb.mne.tfr import (
    TFRResult,
    band_envelope_from_mne,
    envelope_target_from_mne,
    stft_tokens_from_mne,
    tfr_from_mne,
)


def _make_synthetic_forward_op(n_raw_ch: int = 5, n_sources: int = 3, sfreq: float = 200.0, seed: int = 17):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed)
    ch_names = [f"A{i + 1}" for i in range(n_raw_ch)]
    src_names = [f"roi_{i}" for i in range(n_sources)]
    raw_gain = rng.normal(0.0, 0.8, (n_raw_ch, n_sources))
    raw_gain[:n_sources, :n_sources] += 1.5 * np.eye(n_sources)

    n_out = n_raw_ch - 1
    M = np.zeros((n_out, n_raw_ch), dtype=np.float64)
    out_ch_names = []
    for i in range(n_out):
        M[i, i] = 1.0
        M[i, i + 1] = -1.0
        out_ch_names.append(f"{ch_names[i]}-{ch_names[i + 1]}")

    A = rng.normal(0.0, 0.2, (n_out, n_out))
    W_cov = 0.5 * (A + A.T) + 1.8 * np.eye(n_out)
    G_eff = W_cov @ M @ raw_gain

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="seeg")
    return ForwardOperator(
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


def _make_beta_erd_ers_epochs(
    fwd_op: ForwardOperator,
    *,
    n_epochs: int = 12,
    tmin: float = -0.5,
    tmax: float = 1.5,
    freq_hz: float = 20.0,
    seed: int = 42,
):
    """Synthesize non-phase-locked 20 Hz beta ERD (0.15..0.55 s) -> ERS rebound (0.75..1.25 s)."""
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed)
    sfreq = float(fwd_op.info["sfreq"])
    n_times = int(round((tmax - tmin) * sfreq)) + 1
    times = tmin + np.arange(n_times, dtype=np.float64) / sfreq

    # Envelope modulation: baseline ~1.0, ERD trough ~0.28 around 0.35 s, ERS rebound ~2.2 around 1.0 s
    env_true = (
        1.0
        - 0.72 * np.exp(-0.5 * ((times - 0.35) / 0.14) ** 2)
        + 1.20 * np.exp(-0.5 * ((times - 1.00) / 0.16) ** 2)
    )

    n_src = fwd_op.n_sources
    n_raw = len(fwd_op.ch_names)
    ep_data = np.zeros((n_epochs, n_raw, n_times), dtype=np.float64)
    for e in range(n_epochs):
        src_ts = np.zeros((n_src, n_times), dtype=np.float64)
        for s in range(n_src):
            # Random trial phase so raw evoked average cancels out, testing induced power!
            phi = rng.uniform(0.0, 2.0 * np.pi)
            src_ts[s] = env_true * np.sin(2.0 * np.pi * freq_hz * times + phi) + 0.08 * rng.standard_normal(n_times)
        ep_data[e] = fwd_op.raw_gain @ src_ts + 0.03 * rng.standard_normal((n_raw, n_times))

    epochs = mne.EpochsArray(ep_data, fwd_op.info.copy(), tmin=tmin, verbose=False)
    return epochs, times, env_true


def test_tfr_module_imports_lazily_without_mne():
    code = (
        "import sys; "
        "import tvb.mne.tfr as tfr; "
        "assert 'mne' not in sys.modules, 'mne was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: {proc.stderr}"


def test_tfr_from_mne_forward_op_projection_and_erd_ers():
    mne = pytest.importorskip("mne")
    fwd_op = _make_synthetic_forward_op(n_raw_ch=5, n_sources=3, sfreq=200.0, seed=11)
    epochs, _times, _env = _make_beta_erd_ers_epochs(fwd_op, n_epochs=10, freq_hz=20.0, seed=21)
    freqs = np.arange(8.0, 32.0, 2.0)

    res = tfr_from_mne(
        epochs,
        freqs=freqs,
        n_cycles=freqs / 3.0,
        method="morlet",
        forward_op=fwd_op,
        baseline=(-0.4, -0.1),
        mode="logratio",
        average=True,
    )
    assert isinstance(res, TFRResult)
    assert res.power.shape == (fwd_op.n_out, freqs.size, epochs.times.size)
    assert res.ch_names == fwd_op.out_ch_names
    assert np.all(np.isfinite(res.power))
    # Mapping-style access compatibility
    assert "power" in res and res["power"] is res.power
    np.testing.assert_allclose(res.times_ms, res.times * 1e3)

    # Exact parity with manually applying forward_op before MNE compute_tfr
    Y = fwd_op.apply_to_data(epochs, as_tvb_target=False)
    info_out = mne.create_info(fwd_op.out_ch_names, sfreq=float(fwd_op.info["sfreq"]), ch_types="seeg")
    ep_out = mne.EpochsArray(Y, info_out, tmin=epochs.tmin, verbose=False)
    res_ref = tfr_from_mne(
        ep_out,
        freqs=freqs,
        n_cycles=freqs / 3.0,
        method="morlet",
        forward_op=None,
        baseline=(-0.4, -0.1),
        mode="logratio",
        average=True,
    )
    np.testing.assert_allclose(res.power, res_ref.power, rtol=1e-10, atol=1e-12)

    # Verify 20 Hz beta ERD (< 0 in 0.25..0.45 s) and ERS rebound (> 0 in 0.85..1.15 s)
    f_beta = (res.freqs >= 18.0) & (res.freqs <= 22.0)
    t_erd = (res.times >= 0.25) & (res.times <= 0.45)
    t_ers = (res.times >= 0.85) & (res.times <= 1.15)
    erd_val = float(res.power[:, f_beta, :][:, :, t_erd].mean())
    ers_val = float(res.power[:, f_beta, :][:, :, t_ers].mean())
    assert erd_val < -0.35, f"Expected strong beta ERD trough, got {erd_val:.3f}"
    assert ers_val > 0.35, f"Expected strong beta ERS rebound, got {ers_val:.3f}"

    # Single-trial EpochsTFR path (average=False) & multitaper method
    res_ep = tfr_from_mne(
        epochs[:4], freqs=freqs[::2], method="multitaper", forward_op=fwd_op, average=False
    )
    assert res_ep.power.shape == (4, fwd_op.n_out, freqs[::2].size, epochs.times.size)
    assert np.all(res_ep.power >= 0.0)


def test_band_envelope_from_mne_recovers_synthetic_beta_erd_ers():
    pytest.importorskip("mne")
    fwd_op = _make_synthetic_forward_op(n_raw_ch=5, n_sources=3, sfreq=200.0, seed=13)
    epochs, times, env_true = _make_beta_erd_ers_epochs(fwd_op, n_epochs=16, freq_hz=20.0, seed=31)

    times_ms, env_4d = band_envelope_from_mne(
        epochs,
        fmin=15.0,
        fmax=25.0,
        forward_op=fwd_op,
        baseline=(-0.4, -0.1),
        smooth_ms=25.0,
        average_epochs=True,
        baseline_mode="percent",
    )
    assert times_ms.shape == (times.size,)
    np.testing.assert_allclose(times_ms, times * 1e3, atol=1e-9)
    assert env_4d.shape == (times.size, 1, fwd_op.n_out, 1)
    assert np.all(np.isfinite(env_4d))

    mean_env = env_4d[:, 0, :, 0].mean(axis=1)
    t_base = (times >= -0.4) & (times <= -0.1)
    t_erd = (times >= 0.25) & (times <= 0.45)
    t_ers = (times >= 0.85) & (times <= 1.15)
    assert abs(float(mean_env[t_base].mean())) < 0.03
    assert float(mean_env[t_erd].mean()) < -0.45
    assert float(mean_env[t_ers].mean()) > 0.70

    # High correlation with ground-truth modulation over interior window
    interior = (times >= -0.35) & (times <= 1.35)
    corr = float(np.corrcoef(mean_env[interior], env_true[interior])[0, 1])
    assert corr > 0.95, f"Expected envelope correlation > 0.95, got {corr:.4f}"

    # Unaveraged trials -> (T, 1, C_out, E), ratio baseline stays strictly positive
    _t_ep, env_trials = band_envelope_from_mne(
        epochs[:5],
        fmin=15.0,
        fmax=25.0,
        forward_op=fwd_op,
        baseline=(-0.4, -0.1),
        average_epochs=False,
        baseline_mode="ratio",
    )
    assert env_trials.shape == (times.size, 1, fwd_op.n_out, 5)
    assert np.all(env_trials > 0.0)


def test_stft_tokens_from_mne_parity_and_attnmaf_compatibility():
    pytest.importorskip("mne")
    from tvb.inference import AttnMAFEstimator, FeaturePipeline

    fwd_op = _make_synthetic_forward_op(n_raw_ch=4, n_sources=2, sfreq=200.0, seed=51)
    epochs, _times, _env = _make_beta_erd_ers_epochs(fwd_op, n_epochs=10, freq_hz=20.0, seed=52)

    tokens, frame_t, freqs_sel = stft_tokens_from_mne(
        epochs,
        nperseg=64,
        noverlap=32,
        fmin=4.0,
        fmax=40.0,
        forward_op=fwd_op,
        log_power=True,
        return_meta=True,
    )
    n_t = epochs.times.size
    expected_frames = (n_t - 64) // 32 + 1
    assert np.all((freqs_sel >= 4.0 - 1e-12) & (freqs_sel <= 40.0 + 1e-12))
    assert tokens.shape == (10, expected_frames, fwd_op.n_out * freqs_sel.size)
    assert frame_t.shape == (expected_frames,)
    assert np.all(np.isfinite(tokens))

    # Linear power option should be non-negative and match 10**tokens where > floor
    tokens_lin = stft_tokens_from_mne(
        epochs[:2], nperseg=64, noverlap=32, fmin=4.0, fmax=40.0, forward_op=fwd_op, log_power=False
    )
    assert np.all(tokens_lin >= 0.0)
    np.testing.assert_allclose(tokens[:2], np.log10(np.maximum(tokens_lin, 1e-12)), rtol=1e-12, atol=1e-12)

    # Exact parity with TVB's FeaturePipeline(["stft_tokens"]) when fmin=0.0
    Y_ep0 = fwd_op.apply_to_data(epochs[0], as_tvb_target=True)  # (T, 1, C_out, 1)
    fp = FeaturePipeline(
        ["stft_tokens"],
        fs=200.0,
        stft_win_samples=64,
        stft_hop_samples=32,
        stft_f_max_hz=40.0,
    )
    tok_tvb = fp.transform(Y_ep0)  # (n_frames, C_out * n_f) or flattened
    tok_mne = stft_tokens_from_mne(
        epochs[0], nperseg=64, noverlap=32, fmin=0.0, fmax=40.0, forward_op=fwd_op, log_power=True
    )
    np.testing.assert_allclose(tok_mne[0].ravel(), np.asarray(tok_tvb).ravel(), rtol=1e-6, atol=1e-6)

    # Direct compatibility with tvb.inference.AttnMAFEstimator
    rng = np.random.default_rng(99)
    theta = rng.uniform(0.0, 1.0, size=(10, 2))
    seq_len, token_dim = tokens.shape[1], tokens.shape[2]
    est = AttnMAFEstimator(
        param_dim=2,
        seq_len=seq_len,
        token_dim=token_dim,
        d_model=8,
        n_heads=2,
        enc_blocks=1,
        flow_blocks=2,
        hidden_dims=(12, 12),
    )
    est.fit(theta, tokens, n_epochs=3, batch_size=5, lr=1e-3, seed=7)
    lp = est.log_prob(theta[:2], tokens[:2])
    assert lp.shape == (2,) and np.all(np.isfinite(lp))
    samples = est.sample(tokens[0], n_samples=16)
    assert samples.shape == (16, 2) and np.all(np.isfinite(samples))


def test_envelope_target_from_mne_fit_problem_recovers_oscillator_param():
    mne = pytest.importorskip("mne")
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, simulator
    from tvb.simulator.fit import FitParameter, FitProblem, ScipyOptimizer, TrajectoryTarget

    # 2-region SupHopf network observed through a 2-channel ForwardOperator
    conn = Connectivity(
        weights=np.array([[0.0, 0.3], [0.3, 0.0]], dtype=np.float64),
        tract_lengths=np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float64),
        region_labels=np.array(["S1", "M1"]),
        centres=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64),
    )
    conn.configure()

    gain = np.array([[0.9, 0.2], [-0.15, 0.85]], dtype=np.float64)
    sfreq = 200.0
    period_ms = 1000.0 / sfreq
    info = mne.create_info(["MEG1", "MEG2"], sfreq=sfreq, ch_types="mag")
    fwd_op = ForwardOperator(
        gain=gain,
        raw_gain=gain.copy(),
        ch_names=["MEG1", "MEG2"],
        out_ch_names=["MEG1", "MEG2"],
        ch_types=["mag", "mag"],
        source_names=["S1", "M1"],
        modality="MEG",
        info=info,
    )

    def _make_sim(a_val: float, omega_val: float):
        mod = models.SupHopf(
            a=np.array([float(a_val)]),
            omega=np.array([float(omega_val)]),
        )
        mon = fwd_op.to_tvb_monitor(period_ms=period_ms)
        sim = simulator.Simulator(
            model=mod,
            connectivity=conn,
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=1.0),
            monitors=(mon,),
            initial_conditions=np.full((1, 2, 2, 1), 0.25, dtype=np.float64),
            simulation_length=300.0,
            backend="cpp",
        )
        sim.configure()
        return sim

    # Ground-truth oscillatory trajectory (20 Hz -> omega = 2*pi*20/1000 rad/ms)
    a_true = 0.25
    omega_true = 2.0 * np.pi * 20.0 / 1000.0
    sim_true = _make_sim(a_true, omega_true)
    (times_ms, y_true), = sim_true.run()
    # Wrap as MNE Evoked (C, T)
    evoked = mne.EvokedArray(
        y_true[:, 0, :, 0].T,
        info.copy(),
        tmin=float(times_ms[0]) * 1e-3,
        verbose=False,
    )

    burn_in_ms = 50.0
    target = envelope_target_from_mne(
        evoked,
        forward_op=fwd_op,
        monitor_idx=0,
        w_env=1.0,
        w_phase=0.5,
        weight=1.0,
        burn_in_ms=burn_in_ms,
    )
    assert isinstance(target, TrajectoryTarget)
    assert target.loss == "envelope_phase"
    assert target.w_env == 1.0 and target.w_phase == 0.5
    # Exact sample count alignment with FitProblem(burn_in=burn_in_ms)
    expected_n_post = int(np.sum((times_ms - times_ms[0]) >= burn_in_ms - 1e-9))
    assert target.target_data.shape == (expected_n_post, 1, 2, 1)

    # Also verify averaged Epochs input produces identical target_data
    ep_dup = mne.EpochsArray(
        np.repeat(evoked.data[np.newaxis, :, :], 3, axis=0),
        info.copy(),
        tmin=evoked.tmin,
        verbose=False,
    )
    target_ep = envelope_target_from_mne(
        ep_dup, forward_op=fwd_op, w_env=1.0, w_phase=0.5, burn_in_ms=burn_in_ms
    )
    np.testing.assert_allclose(target_ep.target_data, target.target_data, rtol=1e-12, atol=1e-12)

    # Fit bifurcation excitability `a` (5x perturbed) and frequency `omega` (within phase basin)
    omega_init = omega_true * 0.94
    sim_fit = _make_sim(a_val=0.05, omega_val=omega_init)
    prob = FitProblem(
        sim_fit,
        params=[
            FitParameter("model.a", initial=0.05, bounds=(-0.1, 0.8)),
            FitParameter("model.omega", initial=omega_init, bounds=(0.05, 0.25)),
        ],
        targets=[target],
        simulation_length=300.0,
        burn_in=burn_in_ms,
    )
    z0 = prob.initial_z()
    loss0, grad0 = prob.loss_and_grad(z0)
    assert np.isfinite(loss0) and np.all(np.isfinite(grad0))
    assert float(np.linalg.norm(grad0)) > 1e-6

    res = ScipyOptimizer(method="L-BFGS-B", maxiter=40).run(prob)
    assert res.loss < 0.05 * loss0, f"Expected >20x loss drop: {loss0:.4e} -> {res.loss:.4e}"
    a_hat = float(np.asarray(res.params["model.a"]).item())
    omega_hat = float(np.asarray(res.params["model.omega"]).item())
    assert abs(a_hat - a_true) < 0.01, f"Failed to recover a={a_true}: got {a_hat}"
    assert abs(omega_hat - omega_true) < 0.002, (
        f"Failed to recover omega={omega_true}: got {omega_hat}"
    )


def test_tfr_edge_cases_and_numpy_paths():
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(77)
    sfreq = 200.0
    n_t = 300
    t = np.arange(n_t, dtype=np.float64) / sfreq
    sig = np.sin(2.0 * np.pi * 20.0 * t)[np.newaxis, :] + 0.05 * rng.standard_normal((2, n_t))

    # Pure-NumPy band_envelope_from_mne and stft_tokens_from_mne
    t_ms, env_np = band_envelope_from_mne(sig, fmin=15.0, fmax=25.0, sfreq=sfreq, baseline=(0.0, 0.3), baseline_mode="db")
    assert t_ms.shape == (n_t,) and env_np.shape == (n_t, 1, 2, 1)
    assert np.all(np.isfinite(env_np))

    tok_np = stft_tokens_from_mne(sig, fs=sfreq, nperseg=64, noverlap=32, fmin=4.0, fmax=40.0)
    assert tok_np.ndim == 3 and tok_np.shape[0] == 1 and np.all(np.isfinite(tok_np))

    # Raw input path to band_envelope_from_mne and Evoked input path to tfr_from_mne
    info = mne.create_info(["C1", "C2"], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(sig, info, verbose=False)
    t_raw_ms, env_raw = band_envelope_from_mne(raw, fmin=15.0, fmax=25.0, baseline_mode="zscore", baseline=(0.0, 0.3))
    assert t_raw_ms.shape == (n_t,) and env_raw.shape == (n_t, 1, 2, 1)

    evoked = mne.EvokedArray(sig, info, tmin=0.0, verbose=False)
    res_ev = tfr_from_mne(evoked, freqs=[10.0, 20.0], n_cycles=3.0, method="morlet")
    assert res_ev.power.shape == (2, 2, n_t)

    # Validation checks
    with pytest.raises(ValueError):
        band_envelope_from_mne(sig, fmin=25.0, fmax=15.0, sfreq=sfreq)
    with pytest.raises(ValueError):
        stft_tokens_from_mne(sig, fs=None)
    with pytest.raises(ValueError):
        envelope_target_from_mne(evoked, burn_in_ms=-5.0)


@pytest.mark.parametrize("burn_in_ms", [4.0, 16.0, 20.0, 24.0, 28.0])
def test_envelope_target_from_mne_non_multiple_burn_in_matches_fit_problem(burn_in_ms: float):
    """Verify exact monitor-vs-target length alignment for non-multiple burn_in_ms."""
    mne = pytest.importorskip("mne")
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, simulator
    from tvb.simulator.fit import FitParameter, FitProblem

    conn = Connectivity(
        weights=np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64),
        tract_lengths=np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float64),
        region_labels=np.array(["S1", "M1"]),
        centres=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64),
    )
    conn.configure()

    # period_ms = 8.0 ms (125 Hz), dt = 1.0 ms -> burn_in_ms=20.0 is 2.5 monitor periods
    period_ms = 8.0
    sfreq = 1000.0 / period_ms
    sim_len_ms = 320.0  # 40 monitor samples before burn-in
    gain = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    info = mne.create_info(["MEG1", "MEG2"], sfreq=sfreq, ch_types="mag")
    fwd_op = ForwardOperator(
        gain=gain,
        raw_gain=gain.copy(),
        ch_names=["MEG1", "MEG2"],
        out_ch_names=["MEG1", "MEG2"],
        ch_types=["mag", "mag"],
        source_names=["S1", "M1"],
        modality="MEG",
        info=info,
    )

    def _make_sim():
        sim = simulator.Simulator(
            model=models.SupHopf(a=np.array([0.2]), omega=np.array([2.0 * np.pi * 20.0 / 1000.0])),
            connectivity=conn,
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=1.0),
            monitors=(fwd_op.to_tvb_monitor(period_ms=period_ms),),
            initial_conditions=np.full((1, 2, 2, 1), 0.25, dtype=np.float64),
            simulation_length=sim_len_ms,
            backend="cpp",
        )
        sim.configure()
        return sim

    (times_ms, y_full), = _make_sim().run()
    assert y_full.shape[0] == 40
    evoked = mne.EvokedArray(
        y_full[:, 0, :, 0].T,
        info.copy(),
        tmin=float(times_ms[0]) * 1e-3,
        verbose=False,
    )

    target_mne = envelope_target_from_mne(evoked, forward_op=fwd_op, burn_in_ms=burn_in_ms)
    target_arr = envelope_target_from_mne(
        y_full, times_ms=times_ms, burn_in_ms=burn_in_ms
    )
    expected_drop = int(np.floor((burn_in_ms + 1e-9) / period_ms))
    expected_len = y_full.shape[0] - expected_drop
    assert target_mne.target_data.shape == (expected_len, 1, 2, 1)
    np.testing.assert_allclose(target_arr.target_data, target_mne.target_data, rtol=1e-12, atol=1e-12)

    # Confirm exact alignment inside a live C++ FitProblem (evaluate, predict, and adjoint gradient)
    prob = FitProblem(
        _make_sim(),
        params=[FitParameter("model.a", initial=0.1, bounds=(-0.2, 0.8))],
        targets=[target_mne],
        simulation_length=sim_len_ms,
        burn_in=burn_in_ms,
    )
    z0 = prob.initial_z()
    (_t_pred, y_pred), = prob.predict(z0)
    assert y_pred.shape == target_mne.target_data.shape
    loss, grad = prob.loss_and_grad(z0)
    assert np.isfinite(loss) and np.all(np.isfinite(grad))


