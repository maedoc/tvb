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

"""Unit and integration tests for :mod:`tvb.mne.sleep`."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from tvb.mne.sleep import (
    CANONICAL_SLEEP_BANDS,
    STAGE_MAP,
    SleepBifurcationReport,
    SleepStageSpectra,
    compute_stage_bifurcation_margins,
    extract_sleep_stage_spectra,
    fit_sleep_stage_trajectory,
)
from tvb.simulator import models
from tvb.simulator.fit import (
    CSDFitProblem,
    FitParameter,
    GaussianPrior,
    analytical_sensor_csd,
    csd_to_psd,
)


def test_sleep_module_lazy_mne_import():
    code = (
        "import sys\n"
        "import tvb.mne.sleep\n"
        "assert 'mne' not in sys.modules, 'tvb.mne.sleep eagerly imported mne!'\n"
        "sys.modules['mne'] = None\n"
        "try:\n"
        "    tvb.mne.sleep.extract_sleep_stage_spectra(None)\n"
        "except ImportError as exc:\n"
        "    assert 'pip install tvb-library[mne]' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('Expected ImportError when mne is unavailable')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"


def _make_synthetic_psg_raw(
    sfreq: float = 100.0,
    epoch_duration_s: float = 30.0,
    seed: int = 123,
    inject_wake_artifact: bool = True,
):
    """Build a synthetic 2-channel bipolar PSG RawArray with Sleep-EDF annotations."""
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(seed)

    # Sequence of 30s epochs:
    # 6 Wake (1 optional artifact), 3 N2 (13 Hz spindles), 2 Sleep stage 3 + 2 Sleep stage 4 (-> 4 N3, 1.5 Hz delta), 3 REM
    schedule = [
        ("Sleep stage W", 6),
        ("Sleep stage 2", 3),
        ("Sleep stage 3", 2),
        ("Sleep stage 4", 2),
        ("Sleep stage R", 3),
    ]
    n_ep_total = sum(cnt for _, cnt in schedule)
    n_per_ep = int(round(epoch_duration_s * sfreq))
    n_total = n_ep_total * n_per_ep
    data = np.zeros((2, n_total), dtype=np.float64)

    onsets = []
    durations = []
    descriptions = []

    t_ep = np.arange(n_per_ep, dtype=np.float64) / sfreq
    ep_cursor = 0
    for desc, cnt in schedule:
        onsets.append(ep_cursor * epoch_duration_s)
        durations.append(cnt * epoch_duration_s)
        descriptions.append(desc)
        for k in range(cnt):
            s0 = (ep_cursor + k) * n_per_ep
            s1 = s0 + n_per_ep
            bg0 = 2.0e-6 * rng.standard_normal(n_per_ep)
            bg1 = 2.0e-6 * rng.standard_normal(n_per_ep)
            if desc == "Sleep stage W":
                # Strong 10 Hz occipital alpha (stronger on Pz-Oz)
                sig0 = 10e-6 * np.sin(2.0 * np.pi * 10.0 * t_ep + 0.2 * k) + bg0
                sig1 = 22e-6 * np.sin(2.0 * np.pi * 10.0 * t_ep + 0.5 * k) + bg1
                if inject_wake_artifact and k == cnt - 1:
                    # Huge 2 mV movement spike to test IQR outlier rejection
                    sig0[500:700] += 2.0e-3
                    sig1[500:700] -= 2.0e-3
            elif desc == "Sleep stage 2":
                # 13 Hz sleep spindles (modulated bursts) + moderate theta/delta
                env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.25 * t_ep) ** 2
                sig0 = (
                    20e-6 * env * np.sin(2.0 * np.pi * 13.0 * t_ep + 0.1 * k)
                    + 8e-6 * np.sin(2.0 * np.pi * 2.0 * t_ep)
                    + bg0
                )
                sig1 = (
                    16e-6 * env * np.sin(2.0 * np.pi * 13.0 * t_ep + 0.4 * k)
                    + 7e-6 * np.sin(2.0 * np.pi * 2.0 * t_ep)
                    + bg1
                )
            elif desc in ("Sleep stage 3", "Sleep stage 4"):
                # Dominant 1.5 Hz slow-wave delta activity
                amp = 48e-6 if desc == "Sleep stage 4" else 38e-6
                sig0 = amp * np.sin(2.0 * np.pi * 1.5 * t_ep + 0.3 * k) + bg0
                sig1 = 0.85 * amp * np.sin(2.0 * np.pi * 1.5 * t_ep + 0.5 * k) + bg1
            else:
                # REM: low-amplitude mixed theta (6 Hz)
                sig0 = 9e-6 * np.sin(2.0 * np.pi * 6.0 * t_ep + 0.2 * k) + bg0
                sig1 = 8e-6 * np.sin(2.0 * np.pi * 6.0 * t_ep + 0.6 * k) + bg1
            data[0, s0:s1] = sig0
            data[1, s0:s1] = sig1
        ep_cursor += cnt

    info = mne.create_info(
        ch_names=["EEG Fpz-Cz", "EEG Pz-Oz"],
        sfreq=sfreq,
        ch_types=["eeg", "eeg"],
    )
    raw = mne.io.RawArray(data, info, verbose=False)
    annot = mne.Annotations(onset=onsets, duration=durations, description=descriptions)
    return raw, annot


def test_extract_sleep_stage_spectra_synthetic_psg():
    pytest.importorskip("mne")
    raw, annot = _make_synthetic_psg_raw(inject_wake_artifact=True)
    # Verify raw is not mutated when annotations are passed separately
    assert len(raw.annotations) == 0

    spectra = extract_sleep_stage_spectra(
        raw,
        annotations=annot,
        stages=("Wake", "N1", "N2", "N3", "REM"),
        epoch_duration_s=30.0,
        fmin=0.5,
        fmax=30.0,
        picks="eeg",
        max_epochs_per_stage=40,
        reject_iqr_factor=3.5,
        verbose=False,
    )
    assert len(raw.annotations) == 0, "extract_sleep_stage_spectra mutated input Raw!"
    assert isinstance(spectra, SleepStageSpectra)
    # N1 was absent -> cleanly omitted; Sleep stage 3 + 4 merged into N3
    assert spectra.stages == ("Wake", "N2", "N3", "REM")
    assert spectra.ch_names == ["EEG Fpz-Cz", "EEG Pz-Oz"]

    # Artifact rejection should drop the 1 injected Wake spike epoch (6 -> 5)
    assert spectra.n_epochs["Wake"] == 5
    assert spectra.n_rejected_epochs["Wake"] == 1
    assert spectra.n_epochs["N2"] == 3
    assert spectra.n_epochs["N3"] == 4
    assert spectra.n_epochs["REM"] == 3

    F = spectra.freqs_hz.size
    C = 2
    assert spectra.freqs_hz[0] >= 0.5 and spectra.freqs_hz[-1] <= 30.0
    for st in spectra.stages:
        assert spectra.psd[st].shape == (F, C)
        assert spectra.csd[st].shape == (F, C, C)
        assert np.all(np.isfinite(spectra.psd[st]))
        assert np.all(spectra.psd[st] >= 0.0)
        # Hermitian symmetry & exact diagonal consistency
        csd_st = spectra.csd[st]
        assert np.allclose(csd_st, np.conj(np.swapaxes(csd_st, -1, -2)), atol=1e-18)
        diag = np.real(np.diagonal(csd_st, axis1=1, axis2=2))
        assert np.allclose(diag, spectra.psd[st], rtol=1e-10, atol=1e-22)
        assert set(spectra.band_powers[st].keys()) == set(CANONICAL_SLEEP_BANDS.keys())

    # Canonical sleep electrophysiology checks
    assert spectra.mean_band_power("N3", "delta") > 10.0 * spectra.mean_band_power("Wake", "delta")
    assert spectra.mean_band_power("N3", "delta") > 10.0 * spectra.mean_band_power("REM", "delta")
    assert spectra.mean_band_power("N2", "sigma") > 5.0 * spectra.mean_band_power("N3", "sigma")
    assert spectra.mean_band_power("Wake", "alpha") > 5.0 * spectra.mean_band_power("N3", "alpha")
    assert spectra.mean_band_power("REM", "theta", relative=True) > 0.35

    # Peak frequencies match synthetic oscillators
    assert 9.0 <= spectra.peak_frequency("Wake", ch_idx=1) <= 11.0
    assert 12.0 <= spectra.peak_frequency("N2") <= 14.0
    assert 0.5 <= spectra.peak_frequency("N3") <= 2.5

    # Verify STAGE_MAP covers standard Sleep-EDF labels
    assert STAGE_MAP["Sleep stage 3"] == "N3"
    assert STAGE_MAP["Sleep stage 4"] == "N3"


def test_compute_stage_bifurcation_margins_jansen_rit_hopf():
    def build_jr(p):
        m = models.JansenRit(
            mu=np.array([p["mu"]]),
            A=np.array([3.25]),
            B=np.array([22.0]),
            a=np.array([0.10]),
            b=np.array([0.05]),
        )
        m.configure()
        return m

    # Upper stable focus branch approaches supercritical Hopf (~0.5161) as mu decreases
    stage_params = {
        "Far": {"mu": 0.72},
        "Mid": {"mu": 0.62},
        "Near": {"mu": 0.55},
    }
    report = compute_stage_bifurcation_margins(
        build_jr,
        stage_params,
        cont_param="mu",
        param_bounds=(-0.05, 0.85),
        per_stage_continuation=False,
    )
    assert isinstance(report, SleepBifurcationReport)
    assert report.model_name == "JansenRit"
    assert report.stages == ("Far", "Mid", "Near")

    # C++ AUTO-2000 must locate the exact upper Hopf (~0.516) and LP folds
    assert len(report.hopf_points) >= 1
    assert len(report.lp_points) >= 1
    hb_vals = [sp.param1 for sp in report.hopf_points]
    assert any(abs(v - 0.5161) < 2e-3 for v in hb_vals), f"Unexpected HB values: {hb_vals}"

    # Verify strictly monotonic damping margin and distance-to-Hopf
    p_far = report.stage_points["Far"]
    p_mid = report.stage_points["Mid"]
    p_near = report.stage_points["Near"]

    for pt in (p_far, p_mid, p_near):
        assert pt.stable
        assert pt.damping_margin > 0.0
        assert pt.damping_rate_s > 0.0
        assert 9.0 <= pt.natural_freq_hz <= 13.0
        assert pt.jacobian is not None and pt.jacobian.shape == (6, 6)
        assert pt.residual_norm < 1e-8
        assert np.isfinite(pt.dist_to_hopf)

    assert p_far.dist_to_hopf > p_mid.dist_to_hopf > p_near.dist_to_hopf > 0.0
    assert p_far.damping_margin > p_mid.damping_margin > p_near.damping_margin > 0.0
    assert "Bifurcation Report" in report.summary_table()


def test_fit_sleep_stage_trajectory_synthetic_recovery():
    """Recover distinct JansenRit stage parameters from synthetic stage spectra."""

    def build_jr(p):
        m = models.JansenRit(
            mu=np.array([p.get("mu", 0.62)]),
            A=np.array([p.get("A", 3.25)]),
            B=np.array([p.get("B", 22.0)]),
            a=np.array([p.get("a", 0.10)]),
            b=np.array([p.get("b", 0.05)]),
        )
        m.configure()
        return m

    freqs = np.linspace(1.0, 26.0, 26, dtype=np.float64)
    W = np.zeros((1, 1), dtype=np.float64)
    G = np.array([[1.0]], dtype=np.float64)
    x_init = np.array([[[0.2]], [[24.0]], [[16.0]], [[0.0]], [[0.0]], [[0.0]]], dtype=np.float64)

    # Distinct ground-truth regimes across Wake, N2, N3 on the stable upper focus branch
    truth = {
        "Wake": {"mu": 0.57, "b": 0.050, "inn_sigma": 2.0, "inn_alpha": 0.4},
        "N2": {"mu": 0.65, "b": 0.055, "inn_sigma": 2.2, "inn_alpha": 0.9},
        "N3": {"mu": 0.74, "b": 0.060, "inn_sigma": 3.0, "inn_alpha": 1.6},
    }

    psd_map = {}
    csd_map = {}
    bp_map = {}
    rel_bp_map = {}
    for st, tp in truth.items():
        m_true = build_jr(tp)
        prob_gen = CSDFitProblem(
            m_true,
            weights=W,
            freqs_hz=freqs,
            target_csd=np.ones((freqs.size, 1, 1), dtype=np.complex128),
            gain=G,
            obs_weights={1: 1.0, 2: -1.0},
            noise_svars=[4],
            coupling_a=0.0,
            inn_sigma=tp["inn_sigma"],
            inn_alpha=tp["inn_alpha"],
            obs_sigma=0.05,
            obs_alpha=0.2,
            x_init=x_init,
            params=[FitParameter("model.mu", initial=tp["mu"], bounds=(0.50, 0.90))],
            loss="log_csd_mse",
        )
        _, csd_true = prob_gen.predict(prob_gen.initial_z())
        psd_true = csd_to_psd(csd_true)
        csd_map[st] = csd_true
        psd_map[st] = psd_true
        bp_map[st] = {b: np.array([1.0]) for b in CANONICAL_SLEEP_BANDS}
        rel_bp_map[st] = {b: np.array([0.2]) for b in CANONICAL_SLEEP_BANDS}

    syn_spectra = SleepStageSpectra(
        stages=("Wake", "N2", "N3"),
        freqs_hz=freqs,
        ch_names=["EEG Pz-Oz"],
        psd=psd_map,
        csd=csd_map,
        n_epochs={"Wake": 20, "N2": 20, "N3": 20},
        band_powers=bp_map,
        relative_band_powers=rel_bp_map,
    )

    base_params = {"A": 3.25, "B": 22.0, "a": 0.10, "b": 0.06, "mu": 0.65}
    fit_params = [
        FitParameter("model.mu", initial=0.65, bounds=(0.53, 0.88)),
        FitParameter("model.b", initial=0.060, bounds=(0.045, 0.088)),
        FitParameter("noise.inn_sigma", initial=2.0, positive=True),
        FitParameter("noise.inn_alpha", initial=0.8, bounds=(-0.2, 2.5)),
    ]

    traj = fit_sleep_stage_trajectory(
        syn_spectra,
        build_jr,
        base_params,
        fit_params,
        weights=W,
        gain=G,
        obs_weights={1: 1.0, 2: -1.0},
        noise_svars=[4],
        coupling_a=0.0,
        obs_sigma=0.05,
        obs_alpha=0.2,
        x_init=x_init,
        maxiter=60,
        compute_laplace=True,
        cont_param="mu",
        param_bounds=(-0.05, 0.90),
    )

    assert traj.stages == ("Wake", "N2", "N3")
    assert traj.bifurcation_report is not None
    assert traj.total_log_evidence is not None and np.isfinite(traj.total_log_evidence)
    assert traj.total_bic is not None and np.isfinite(traj.total_bic)

    for st, tp in truth.items():
        assert traj.log_psd_corr[st] > 0.995, f"{st}: low corr {traj.log_psd_corr[st]}"
        est = traj.fitted_stage_params[st]
        assert abs(est["b"] - tp["b"]) < 0.005, f"{st}: b est={est['b']} vs true={tp['b']}"
        assert abs(est["mu"] - tp["mu"]) < 0.03, f"{st}: mu est={est['mu']} vs true={tp['mu']}"
        assert np.isfinite(traj.bifurcation_report.dist_to_hopf[st])

    # Ordering of inhibitory rate b and excitability mu across stages must be recovered cleanly
    assert traj.fitted_stage_params["Wake"]["b"] < traj.fitted_stage_params["N2"]["b"]
    assert traj.fitted_stage_params["N2"]["b"] < traj.fitted_stage_params["N3"]["b"]
    assert traj.fitted_stage_params["Wake"]["mu"] < traj.fitted_stage_params["N2"]["mu"]
    assert traj.fitted_stage_params["N2"]["mu"] < traj.fitted_stage_params["N3"]["mu"]


def test_fit_sleep_stage_trajectory_coupled_network_consistency():
    """Coupled fit_sleep_stage_trajectory must match CSDFitProblem's coupled x* and A0 + Ac."""

    def build_jr(p):
        m = models.JansenRit(
            mu=np.array([p.get("mu", 0.65)]),
            A=np.array([3.25]),
            B=np.array([22.0]),
            a=np.array([0.10]),
            b=np.array([0.05]),
        )
        m.configure()
        return m

    freqs = np.linspace(1.0, 25.0, 25, dtype=np.float64)
    W = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    G = 10.0 * np.array([[1.0, 0.15], [0.15, 1.0]], dtype=np.float64)
    x_init = np.zeros((6, 2, 1), dtype=np.float64)
    x_init[0, :, 0] = 0.2
    x_init[1, :, 0] = 24.0
    x_init[2, :, 0] = 16.0

    # Generate synthetic coupled 2-node spectra with distinct (mu, coupling.a) per stage
    truth = {
        "Light": {"mu": 0.62, "coupling_a": 0.008},
        "Deep": {"mu": 0.72, "coupling_a": 0.020},
    }
    psd_map = {}
    csd_map = {}
    bp_map = {}
    rel_bp_map = {}
    for st, tp in truth.items():
        m_true = build_jr(tp)
        csd_true = analytical_sensor_csd(
            freqs,
            model=m_true,
            weights=W,
            gain=G,
            obs_weights={1: 1.0, 2: -1.0},
            noise_svars=[4],
            coupling_a=tp["coupling_a"],
            inn_sigma=2.5,
            inn_alpha=0.8,
            obs_sigma=0.2,
            obs_alpha=0.3,
            x_init=x_init,
        )
        csd_map[st] = csd_true
        psd_map[st] = csd_to_psd(csd_true)
        bp_map[st] = {b: np.array([1.0, 1.0]) for b in CANONICAL_SLEEP_BANDS}
        rel_bp_map[st] = {b: np.array([0.2, 0.2]) for b in CANONICAL_SLEEP_BANDS}

    syn_spectra = SleepStageSpectra(
        stages=("Light", "Deep"),
        freqs_hz=freqs,
        ch_names=["EEG Fpz-Cz", "EEG Pz-Oz"],
        psd=psd_map,
        csd=csd_map,
        n_epochs={"Light": 20, "Deep": 20},
        band_powers=bp_map,
        relative_band_powers=rel_bp_map,
    )

    traj = fit_sleep_stage_trajectory(
        syn_spectra,
        build_jr,
        base_params={"mu": 0.65},
        fit_params=[
            FitParameter("model.mu", initial=0.65, bounds=(0.52, 0.95)),
            FitParameter("coupling.a", initial=0.012, bounds=(1e-3, 0.04)),
            FitParameter("noise.inn_sigma", initial=2.5, positive=True),
        ],
        weights=W,
        gain=G,
        obs_weights={1: 1.0, 2: -1.0},
        noise_svars=[4],
        coupling_a=0.012,
        inn_alpha=0.8,
        obs_sigma=0.2,
        obs_alpha=0.3,
        x_init=x_init,
        maxiter=40,
        cont_param="mu",
        param_bounds=(-0.05, 1.05),
    )

    report = traj.bifurcation_report
    assert report is not None
    assert report.coupled is True

    def _sort_eigs(arr: np.ndarray) -> np.ndarray:
        order = np.lexsort((np.round(arr.imag, 8), np.round(arr.real, 8)))
        return arr[order]

    for st in ("Light", "Deep"):
        sf = traj.stage_fits[st]
        pt = report.stage_points[st]
        fp = sf.fitted_params
        ca_fit = float(fp["coupling.a"])
        assert ca_fit > 0.0
        assert pt.coupled is True
        assert pt.n_nodes == 2
        assert np.isclose(pt.coupling_a, ca_fit, rtol=1e-12, atol=1e-12)
        assert pt.jacobian is not None and pt.jacobian.shape == (12, 12)
        assert pt.eigenvalues.shape == (12,)
        assert pt.network_equilibrium is not None and pt.network_equilibrium.shape == (6, 2, 1)

        # Reference coupled x* and A0 + Ac directly from analytical_sensor_csd (CSDFitProblem engine)
        m_fit = build_jr(fp)
        _, det = analytical_sensor_csd(
            freqs[:2],
            model=m_fit,
            weights=W,
            gain=G,
            obs_weights={1: 1.0, 2: -1.0},
            noise_svars=[4],
            coupling_a=ca_fit,
            x_init=sf.equilibrium,
            return_details=True,
        )
        A_ref = det["A0"] + det["Ac"]
        eigs_ref = np.linalg.eigvals(A_ref)

        assert np.allclose(pt.network_equilibrium, det["x_star"], atol=1e-9, rtol=1e-7)
        assert np.allclose(pt.equilibrium, det["x_star"][:, :, 0].mean(axis=1), atol=1e-9, rtol=1e-7)
        assert np.allclose(pt.jacobian, A_ref, atol=1e-9, rtol=1e-7)
        assert np.allclose(_sort_eigs(pt.eigenvalues), _sort_eigs(eigs_ref), atol=1e-9, rtol=1e-7)
        assert np.isclose(pt.damping_margin, -float(np.max(eigs_ref.real)), atol=1e-9, rtol=1e-7)
        assert pt.residual_norm < 1e-8

        # Confirm coupled report genuinely differs from uncoupled (coupling_a=0) Jacobian
        unc_rep = compute_stage_bifurcation_margins(
            build_jr,
            {st: fp},
            cont_param="mu",
            param_bounds=(-0.05, 1.05),
            weights=None,
            coupling_a=0.0,
        )
        unc_pt = unc_rep.stage_points[st]
        assert unc_pt.coupled is False
        assert unc_pt.jacobian is not None and unc_pt.jacobian.shape == (6, 6)
        assert abs(pt.damping_rate_s - unc_pt.damping_rate_s) > 0.5
