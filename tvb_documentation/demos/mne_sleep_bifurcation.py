# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sleep-Stage Spectral Dynamics & Bifurcation Trajectory on Real Human PSG (`sleep_physionet`)
#
# This demo walks end-to-end from a real overnight human polysomnography (PSG)
# recording (`mne.datasets.sleep_physionet`, Subject 0: `SC4001E0-PSG.edf` +
# `SC4001EC-Hypnogram.edf`) to a mechanistically fitted **`JansenRit`** neural
# mass trajectory and its exact **C++ AUTO-2000 bifurcation manifold**:
#
# 1. **Real Overnight PSG Spectral Extraction (`extract_sleep_stage_spectra`)**:
#    Ingest the 2 bipolar EEG channels (`Fpz-Cz`, `Pz-Oz`, `100 Hz`) and
#    clinical R&K hypnogram annotations, crop to the overnight sleep window
#    ($\pm 30\;\text{min}$ peri-sleep Wake padding), apply robust peak-to-peak
#    IQR artifact rejection, and compute clean `0.5–30 Hz` multitaper PSDs,
#    complex Hermitian CSDs, and canonical band powers (`delta`, `theta`,
#    `alpha`, `sigma/spindle`, `beta`) across all five sleep stages (`Wake`,
#    `N1`, `N2`, `N3`, `REM`).
# 2. **Mechanistic `CSDFitProblem` Trajectory & Bayesian Model Comparison**:
#    Fit two independent frontal/occipital (`Fpz-Cz` / `Pz-Oz`) **`JansenRit`**
#    cortical columns (`coupling_a = 0.0`, mixed into the two bipolar EEG
#    derivations via `G_BIPOLAR` with pyramidal PSP readout `y1 - y2`) across
#    all five sleep stages via `fit_sleep_stage_trajectory`, and compare
#    against a matched-DOF (`k = 5`, matched weakly-informative priors)
#    phenomenological **`Generic2dOscillator`** using prior-independent
#    `Delta BIC` alongside Laplace Free Energy (`laplace_evidence`).
# 3. **C++ `AUTO-2000` Bifurcation Continuation & Nonlinear Stage Rollouts**:
#    Because `coupling_a = 0.0`, `CSDFitProblem`, C++ `AUTO-2000` 1D
#    continuation (`compute_stage_bifurcation_margins`), and nonlinear C++
#    `Simulator(..., backend="cpp")` rollouts share the **exact same**
#    biophysical ODE, equilibrium $x^*(\mu)$, and Jacobian eigenvalues
#    $\lambda_k(\mu)$. We trace the `JansenRit` equilibrium S-curve along
#    afferent excitability `mu`, locate exact Hopf (`HB`) and saddle-node
#    (`LP`) bifurcations, quantify each sleep stage's damping rate, natural
#    oscillation frequency, and distance to criticality, and validate spectral
#    slowing with stochastic nonlinear C++ rollouts wrapped into MNE
#    `RawArray` objects via `tvb_to_raw`.

# %% [markdown]
# ## 1. Environment setup and imports

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pathlib
import time
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets.sleep_physionet.age import fetch_data

from tvb.datatypes.connectivity import Connectivity
from tvb.mne import tvb_to_raw
from tvb.mne.sleep import (
    CANONICAL_SLEEP_BANDS,
    CANONICAL_SLEEP_STAGES,
    extract_sleep_stage_spectra,
    fit_sleep_stage_trajectory,
)
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.fit import FitParameter, GaussianPrior

t_demo_start = time.perf_counter()

_FIG_DIR = pathlib.Path(
    os.environ.get(
        "TVB_DEMO_FIG_DIR",
        str(
            (pathlib.Path(__file__).resolve().parent / "figures")
            if "__file__" in globals()
            else pathlib.Path("figures")
        ),
    )
)
_FIG_DIR.mkdir(parents=True, exist_ok=True)

STAGE_COLORS = {
    "Wake": "#d95f02",
    "N1": "#7570b3",
    "N2": "#1b9e77",
    "N3": "#1f78b4",
    "REM": "#e7298a",
}

# %% [markdown]
# ## 2. Part I — Real Overnight PSG Ingestion (`sleep_physionet` Subject 0)
#
# We load PhysioNet Sleep-EDF Cassette Subject 0, Night 1 (`SC4001E0-PSG.edf`
# and `SC4001EC-Hypnogram.edf`, `100 Hz`), pick the two bipolar scalp EEG
# derivations (`Fpz-Cz` and `Pz-Oz`), and follow MNE's standard Sleep-EDF
# cropping convention (retaining 30 minutes of peri-sleep Wake before sleep
# onset and after final awakening). `extract_sleep_stage_spectra` segments
# clean 30-second scored epochs (rejecting extreme amplitude artifacts via
# robust peak-to-peak IQR) and computes `0.5–30 Hz` multitaper CSDs/PSDs and
# canonical band powers.

# %%
t0 = time.perf_counter()
_MNE_DATA_DIR = pathlib.Path(
    os.environ.get("MNE_DATA", str(pathlib.Path.home() / "mne_data"))
)
_SLEEP_DATA_DIR = _MNE_DATA_DIR / "physionet-sleep-data"
psg_path = _SLEEP_DATA_DIR / "SC4001E0-PSG.edf"
hyp_path = _SLEEP_DATA_DIR / "SC4001EC-Hypnogram.edf"
if not (psg_path.is_file() and hyp_path.is_file()):
    fetched_psg, fetched_hyp = fetch_data(
        subjects=[0], recording=[1], path=str(_MNE_DATA_DIR), verbose=False
    )[0]
    psg_path, hyp_path = pathlib.Path(fetched_psg), pathlib.Path(fetched_hyp)

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*(highpass|lowpass|Highpass|Lowpass).*",
        category=RuntimeWarning,
    )
    raw_psg = mne.io.read_raw_edf(
        str(psg_path),
        stim_channel="Event marker",
        infer_types=True,
        preload=False,
        verbose=False,
    )
annot_full = mne.read_annotations(str(hyp_path))

sleep_descs = {
    "Sleep stage 1",
    "Sleep stage 2",
    "Sleep stage 3",
    "Sleep stage 4",
    "Sleep stage R",
}
sleep_onsets = [a["onset"] for a in annot_full if a["description"] in sleep_descs]
sleep_ends = [
    a["onset"] + a["duration"] for a in annot_full if a["description"] in sleep_descs
]
t_crop_start = max(0.0, min(sleep_onsets) - 1800.0)
t_crop_end = min(float(raw_psg.times[-1]), max(sleep_ends) + 1800.0)

raw_psg.set_annotations(annot_full, emit_warning=False)
raw_psg.pick("eeg")
raw_psg.crop(tmin=t_crop_start, tmax=t_crop_end)
raw_psg.load_data(verbose=False)

stage_spectra = extract_sleep_stage_spectra(
    raw_psg,
    stages=CANONICAL_SLEEP_STAGES,
    epoch_duration_s=30.0,
    fmin=0.5,
    fmax=30.0,
    picks="eeg",
    max_epochs_per_stage=40,
    reject_iqr_factor=3.5,
    verbose=False,
)
ingest_elapsed = time.perf_counter() - t0

print(
    f"Loaded SC4001E0 overnight window ({(t_crop_end - t_crop_start) / 3600.0:.2f} h, "
    f"channels={stage_spectra.ch_names}, sfreq={stage_spectra.sfreq:.0f} Hz) "
    f"& extracted 5-stage spectra in {ingest_elapsed:.2f} s"
)
print(
    f"\n{'Stage':<6s} {'N_ep':>4s} {'Delta':>9s} {'Theta':>9s} {'Alpha':>9s} "
    f"{'Sigma':>9s} {'Beta':>8s} | {'PzOz Alp':>9s} {'FpzCz Sig':>10s} (uV^2)"
)
print("-" * 82)
SCALE_UV2 = 1e12
for st in stage_spectra.stages:
    print(
        f"{st:<6s} {stage_spectra.n_epochs[st]:4d} "
        f"{stage_spectra.mean_band_power(st, 'delta') * SCALE_UV2:9.2f} "
        f"{stage_spectra.mean_band_power(st, 'theta') * SCALE_UV2:9.2f} "
        f"{stage_spectra.mean_band_power(st, 'alpha') * SCALE_UV2:9.2f} "
        f"{stage_spectra.mean_band_power(st, 'sigma') * SCALE_UV2:9.2f} "
        f"{stage_spectra.mean_band_power(st, 'beta') * SCALE_UV2:8.2f} | "
        f"{stage_spectra.channel_band_power(st, 'alpha', 'Pz-Oz') * SCALE_UV2:9.2f} "
        f"{stage_spectra.channel_band_power(st, 'sigma', 'Fpz-Cz') * SCALE_UV2:10.2f}"
    )

# Verify iconic empirical human sleep electrophysiology
assert stage_spectra.stages == ("Wake", "N1", "N2", "N3", "REM")
n3_delta = stage_spectra.mean_band_power("N3", "delta")
wake_delta = stage_spectra.mean_band_power("Wake", "delta")
rem_delta = stage_spectra.mean_band_power("REM", "delta")
wake_alpha_pzoz = stage_spectra.channel_band_power("Wake", "alpha", "Pz-Oz")
n2_alpha_pzoz = stage_spectra.channel_band_power("N2", "alpha", "Pz-Oz")
n2_sigma_fpzcz = stage_spectra.channel_band_power("N2", "sigma", "Fpz-Cz")
rem_sigma_fpzcz = stage_spectra.channel_band_power("REM", "sigma", "Fpz-Cz")
n2_spindle_pk = stage_spectra.peak_frequency("N2", fmin=11.0, fmax=16.0, ch_idx=0)
wake_alpha_pk = stage_spectra.peak_frequency("Wake", fmin=8.0, fmax=12.0, ch_idx=1)

print(
    f"\nEmpirical hallmarks verified: N3/REM delta ratio = {n3_delta / rem_delta:.1f}x, "
    f"Wake Pz-Oz alpha peak = {wake_alpha_pk:.2f} Hz ({wake_alpha_pzoz / n2_alpha_pzoz:.1f}x N2), "
    f"N2 Fpz-Cz sigma/spindle peak = {n2_spindle_pk:.2f} Hz ({n2_sigma_fpzcz / rem_sigma_fpzcz:.1f}x REM)"
)
assert n3_delta > 2.0 * wake_delta, "Expected N3 delta power to dominate Wake"
assert n3_delta > 8.0 * rem_delta, "Expected N3 delta power to strongly exceed REM"
assert wake_alpha_pzoz > 2.0 * n2_alpha_pzoz, "Expected occipital Wake alpha > N2 alpha"
assert n2_sigma_fpzcz > 2.0 * rem_sigma_fpzcz, "Expected N2 frontal-central sigma > REM sigma"
assert 11.5 <= n2_spindle_pk <= 15.0, f"Expected N2 spindle peak in 11.5-15 Hz, got {n2_spindle_pk}"

# %% [markdown]
# ## 3. Part II — Mechanistic `JansenRit` DCM-CSD vs. `Generic2dOscillator` Across All 5 Sleep Stages
#
# We model two uncoupled (`coupling_a = 0.0`) frontal and occipital cortical
# columns observed through the two bipolar PSG derivations (`Fpz-Cz` and
# `Pz-Oz`, bipolar leadfield scaling `10 uV / mV` pyramidal PSP with mild
# volume-conduction cross-talk `0.15`). Keeping `coupling_a = 0.0` ensures
# **exact biophysical identity** between `CSDFitProblem`, single-node C++
# `AUTO-2000` 1D continuation, and nonlinear C++ `Simulator` rollouts.
#
# Fixing the canonical Jansen & Rit (1995) synaptic gains and time constants
# (`A = 3.25 mV`, `B = 22.0 mV`, `a = 0.10 ms^-1`, `b = 0.05 ms^-1`) places all
# five sleep stages onto the **exact same 1D cortical equilibrium & Hopf
# bifurcation manifold** parameterized by afferent excitability `mu`
# (bounded cleanly in `(0.517, 1.35)` just above the `HB = 0.5161` threshold),
# jointly fitted with colored $1/f^\alpha$ cortical innovation and observation
# noise (`k = 5` free parameters per stage).
#
# To validate mechanistic model selection fairly, we fit a matched-DOF
# (`k = 5`) phenomenological **`Generic2dOscillator`** across the exact same
# stages using matched weakly-informative Gaussian priors on all five
# parameters, reporting prior-independent `Delta BIC` as the primary model
# comparison metric alongside Laplace Free Energy (`laplace_evidence`).

# %%
W_CORTEX = np.zeros((2, 2), dtype=np.float64)
L_CORTEX = np.zeros((2, 2), dtype=np.float64)
G_BIPOLAR = 10.0 * np.array([[1.0, 0.15], [0.15, 1.0]], dtype=np.float64)


def build_jansen_rit(params):
    m = models.JansenRit(
        mu=np.array([params.get("mu", 0.65)]),
        A=np.array([params.get("A", 3.25)]),
        B=np.array([params.get("B", 22.0)]),
        a=np.array([params.get("a", 0.10)]),
        b=np.array([params.get("b", 0.05)]),
    )
    m.configure()
    return m


def build_generic_2d(params):
    m = models.Generic2dOscillator(
        tau=np.array([1.5]),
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
        I=np.array([params.get("I", 0.0)]),
    )
    m.configure()
    return m


x_init_jr = np.zeros((6, 2, 1), dtype=np.float64)
x_init_jr[0, :, 0] = 0.2
x_init_jr[1, :, 0] = 24.0
x_init_jr[2, :, 0] = 16.0

# Matched weakly-informative priors across all 5 fitted parameters for fair
# Laplace evidence evaluation (Delta BIC remains primary & prior-independent).
SHARED_NOISE_PRIORS = [
    GaussianPrior("noise.inn_sigma", mean=5.0, std=10.0, weight=0.01),
    GaussianPrior("noise.inn_alpha", mean=1.5, std=1.5, weight=0.01),
    GaussianPrior("noise.obs_sigma", mean=0.5, std=2.0, weight=0.01),
    GaussianPrior("noise.obs_alpha", mean=0.5, std=1.5, weight=0.01),
]

t_fit = time.perf_counter()
traj_jr = fit_sleep_stage_trajectory(
    stage_spectra,
    build_jansen_rit,
    base_params={"A": 3.25, "B": 22.0, "a": 0.10, "b": 0.05, "mu": 0.65},
    fit_params=[
        FitParameter("model.mu", initial=0.65, bounds=(0.517, 1.35)),
        FitParameter("noise.inn_sigma", initial=5.0, positive=True),
        FitParameter("noise.inn_alpha", initial=1.5, bounds=(-0.2, 3.2)),
        FitParameter("noise.obs_sigma", initial=0.5, bounds=(1e-3, 15.0)),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.2, 2.5)),
    ],
    priors=[
        GaussianPrior("model.mu", mean=0.75, std=0.35, weight=0.01),
        *SHARED_NOISE_PRIORS,
    ],
    weights=W_CORTEX,
    gain=G_BIPOLAR,
    obs_weights={1: 1.0, 2: -1.0},
    noise_svars=[4],
    coupling_a=0.0,
    x_init=x_init_jr,
    psd_scale=1e6,
    fmin=0.75,
    fmax=30.0,
    freq_slice=slice(None, None, 2),
    maxiter=60,
    compute_laplace=True,
    cont_param="mu",
    param_bounds=(-0.05, 1.40),
    bifurcation_kwargs={"per_stage_continuation": False},
)
jr_elapsed = time.perf_counter() - t_fit

t_g2d = time.perf_counter()
traj_g2d = fit_sleep_stage_trajectory(
    stage_spectra,
    build_generic_2d,
    base_params={"I": 0.0},
    fit_params=[
        FitParameter("model.I", initial=0.0, bounds=(-2.5, 2.5)),
        FitParameter("noise.inn_sigma", initial=5.0, positive=True),
        FitParameter("noise.inn_alpha", initial=1.5, bounds=(-0.2, 3.2)),
        FitParameter("noise.obs_sigma", initial=0.5, bounds=(1e-3, 15.0)),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.2, 2.5)),
    ],
    priors=[
        GaussianPrior("model.I", mean=0.0, std=1.5, weight=0.01),
        *SHARED_NOISE_PRIORS,
    ],
    weights=W_CORTEX,
    gain=G_BIPOLAR,
    obs_svar=0,
    noise_svars=[0],
    coupling_a=0.0,
    psd_scale=1e6,
    fmin=0.75,
    fmax=30.0,
    freq_slice=slice(None, None, 2),
    maxiter=60,
    compute_laplace=True,
)
g2d_elapsed = time.perf_counter() - t_g2d

print(
    f"\n=== Model Comparison (matched k=5 params/stage, matched priors, 5 stages) ===\n"
    f"  JansenRit          ({jr_elapsed:5.2f} s): total BIC = {traj_jr.total_bic:7.1f}, "
    f"total log Z = {traj_jr.total_log_evidence:8.1f}, mean r = {np.mean(list(traj_jr.log_psd_corr.values())):.4f}\n"
    f"  Generic2dOscillator({g2d_elapsed:5.2f} s): total BIC = {traj_g2d.total_bic:7.1f}, "
    f"total log Z = {traj_g2d.total_log_evidence:8.1f}, mean r = {np.mean(list(traj_g2d.log_psd_corr.values())):.4f}\n"
    f"  Primary (prior-independent) Delta BIC (G2D - JR) = +{traj_g2d.total_bic - traj_jr.total_bic:.1f} | "
    f"Delta log Z = +{traj_jr.total_log_evidence - traj_g2d.total_log_evidence:.1f} in favor of JansenRit!"
)

print(
    f"\n{'Stage':<6s} {'r_mean':>7s} {'r_FpzCz':>8s} {'r_PzOz':>7s} "
    f"{'mu':>8s} {'inn_sig':>8s} {'inn_alp':>8s} {'obs_sig':>8s} {'loss_0->1':>15s}"
)
print("-" * 82)
for st in traj_jr.stages:
    sf = traj_jr.stage_fits[st]
    fp = sf.fitted_params
    print(
        f"{st:<6s} {sf.log_psd_corr:7.4f} {sf.per_channel_log_psd_corr[0]:8.4f} "
        f"{sf.per_channel_log_psd_corr[1]:7.4f} {fp['mu']:8.4f} "
        f"{fp['noise.inn_sigma']:8.2f} {fp['noise.inn_alpha']:8.2f} "
        f"{fp['noise.obs_sigma']:8.2f} {sf.initial_data_loss:6.2f}->{sf.final_data_loss:<6.3f}"
    )

for st in traj_jr.stages:
    assert traj_jr.log_psd_corr[st] > 0.97, (
        f"Expected strong JansenRit log-PSD fit (>0.97) for {st}, got {traj_jr.log_psd_corr[st]:.4f}"
    )
    mu_fit = traj_jr.fitted_stage_params[st]["mu"]
    assert 0.517 + 1e-3 < mu_fit < 1.35 - 1e-3, (
        f"Expected strictly interior mu optimum for {st}, got mu={mu_fit:.5f}"
    )
assert traj_jr.total_bic < traj_g2d.total_bic, (
    f"Expected biophysical JansenRit BIC ({traj_jr.total_bic:.1f}) < Generic2dOscillator ({traj_g2d.total_bic:.1f})"
)
assert traj_jr.total_log_evidence > traj_g2d.total_log_evidence

# %% [markdown]
# ## 4. Part III — C++ `AUTO-2000` Bifurcation Continuation & Nonlinear Stage Simulations
#
# `traj_jr.bifurcation_report` automatically invoked TVB's embedded C++
# `AUTO-2000` engine (`continue_equilibria`) and exact forward-mode autodiff
# Jacobians (`_cpp.ir.eval_model_jacobian`) along `mu` $\in [-0.05, 1.40]$
# $\text{ms}^{-1}$ for the exact same uncoupled (`coupling_a = 0.0`)
# `JansenRit` cortical mass fitted in Part II:
#
# - **Activated / light / paradoxical states (`Wake`, `N1`, `REM`)** occupy the
#   least-damped portion of the fitted trajectory closest to the supercritical
#   Hopf boundary (`mu ~ 0.86–0.88`, `d(HB) ~ 0.34–0.36`, damping
#   `~18.8–20.3 s^-1`, natural frequency `~7.7–8.0 Hz` in the alpha/theta
#   transition), with **REM** showing the lowest cortical innovation drive
#   (desynchronized EEG).
# - **Intermediate NREM (`N2`)** shifts farther from Hopf into a more heavily
#   damped regime (`mu ~ 0.97`, `d(HB) ~ 0.45`, damping `~30 s^-1`, natural
#   frequency `~6.0 Hz`).
# - **Deep slow-wave sleep (`N3`)** sits deepest in the heavily damped regime
#   farthest from Hopf (`mu ~ 1.00`, `d(HB) ~ 0.49`, highest damping
#   `~34 s^-1`, lowest natural frequency `~5.2 Hz`, and strongest slow-wave
#   drive `inn_sigma`).

# %%
bif_report = traj_jr.bifurcation_report
assert bif_report is not None
assert bif_report.coupled is False
print("\n" + bif_report.summary_table())

hb_pts = sorted(bif_report.hopf_points, key=lambda sp: sp.param1)
lp_pts = sorted(bif_report.lp_points, key=lambda sp: sp.param1)
print("\nExact AUTO-2000 bifurcation points:")
for sp in lp_pts:
    print(f"  LP: mu = {sp.param1:+.6f} ms^-1, PSP (y1-y2) = {sp.state[1] - sp.state[2]:+.4f} mV")
for sp in hb_pts:
    print(f"  HB: mu = {sp.param1:+.6f} ms^-1, PSP (y1-y2) = {sp.state[1] - sp.state[2]:+.4f} mV")

assert len(hb_pts) >= 1 and len(lp_pts) >= 2
# Verify exact equilibrium identity between CSDFitProblem and AUTO-2000 report
for st in bif_report.stages:
    eq_csd = traj_jr.stage_fits[st].equilibrium[:, 0, 0]
    eq_bif = bif_report.stage_points[st].equilibrium
    assert np.allclose(eq_csd, eq_bif, atol=1e-7, rtol=1e-6), (
        f"Equilibrium mismatch for {st}: CSDFitProblem vs AUTO-2000"
    )
# Verify monotonic NREM sleep-depth progression away from Hopf: Wake/N1/REM < N2 < N3
assert (
    bif_report.dist_to_hopf["N3"]
    > bif_report.dist_to_hopf["N2"]
    > bif_report.dist_to_hopf["Wake"]
), "Expected distance to Hopf to increase with NREM sleep depth (Wake < N2 < N3)"
assert (
    bif_report.damping_rate_s["N3"]
    > bif_report.damping_rate_s["N2"]
    > bif_report.damping_rate_s["Wake"]
), "Expected damping rate to increase with NREM sleep depth (Wake < N2 < N3)"
assert (
    bif_report.natural_freq_hz["Wake"]
    > bif_report.natural_freq_hz["N2"]
    > bif_report.natural_freq_hz["N3"]
), "Expected natural frequency to slow with NREM sleep depth (Wake > N2 > N3)"

# Run stochastic nonlinear C++ Simulator rollouts at fitted Wake, N2, and N3 parameters
# using the exact same uncoupled (coupling_a = 0.0) configuration as CSDFitProblem & AUTO-2000.
t_sim = time.perf_counter()
conn_sim = Connectivity(
    weights=W_CORTEX,
    tract_lengths=L_CORTEX,
    speed=np.array([6.0]),
    region_labels=np.array(["Frontal_FpzCz", "Occipital_PzOz"]),
    centres=np.array([[0.0, 40.0, 30.0], [0.0, -50.0, 20.0]]),
)
conn_sim.configure()
DT_SIM = 0.25
conn_sim.set_idelays(DT_SIM)
horizon = int(conn_sim.idelays.max()) + 1

info_sim = mne.create_info(
    ch_names=list(stage_spectra.ch_names),
    sfreq=100.0,
    ch_types="eeg",
)

sim_raws = {}
sim_psds = {}
sim_alpha_delta = {}
sim_peaks_hz = {}
sim_freqs = None
sim_stages = ("Wake", "N2", "N3")
for idx_s, st in enumerate(sim_stages):
    fp = traj_jr.fitted_stage_params[st]
    pt = bif_report.stage_points[st]
    jr_s = models.JansenRit(
        mu=np.array([fp["mu"]]),
        A=np.array([3.25]),
        B=np.array([22.0]),
        a=np.array([0.10]),
        b=np.array([0.05]),
        variables_of_interest=("y1", "y2"),
    )
    jr_s.configure()
    ic_s = np.broadcast_to(
        pt.equilibrium[np.newaxis, :, np.newaxis, np.newaxis], (horizon, 6, 2, 1)
    ).copy()
    # Matched white stochastic forcing entering excitatory velocity state y4
    nsig = np.zeros((6, 2, 1), dtype=np.float64)
    nsig[4, :, 0] = 0.002
    sim = simulator.Simulator(
        model=jr_s,
        connectivity=conn_sim,
        coupling=coupling.Linear(a=np.array([0.0])),
        integrator=integrators.HeunStochastic(
            dt=DT_SIM,
            noise=noise.Additive(nsig=nsig, noise_seed=100 + idx_s),
        ),
        monitors=(monitors.TemporalAverage(period=10.0),),  # exact 100 Hz
        initial_conditions=ic_s,
        simulation_length=62000.0,  # 2 s burn-in + 60 s analysis
        backend="cpp",
    )
    sim.configure()
    (times_ms, data_y), = sim.run()
    keep = times_ms >= 2000.0
    psp = data_y[keep, 0, :, 0] - data_y[keep, 1, :, 0]  # (T, 2) mV
    psp_centered = psp - psp.mean(axis=0, keepdims=True)
    eeg_si = (G_BIPOLAR @ psp_centered.T).T * 1e-6  # (T, 2) Volts
    raw_s = tvb_to_raw(
        (times_ms[keep], eeg_si[:, np.newaxis, :, np.newaxis]),
        info=info_sim.copy(),
    )
    spec_s = raw_s.compute_psd(
        method="welch", fmin=0.5, fmax=30.0, n_fft=400, verbose=False
    )
    sim_raws[st] = raw_s
    sim_freqs = spec_s.freqs
    sim_psds[st] = spec_s.get_data().mean(axis=0) * SCALE_UV2
    pk_hz = float(sim_freqs[int(np.argmax(sim_psds[st]))])
    sim_peaks_hz[st] = pk_hz
    alpha_mask = (sim_freqs >= 7.0) & (sim_freqs <= 12.0)
    delta_mask = (sim_freqs >= 0.5) & (sim_freqs <= 4.0)
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    ad_ratio = float(
        trapz_fn(sim_psds[st][alpha_mask], sim_freqs[alpha_mask])
        / max(trapz_fn(sim_psds[st][delta_mask], sim_freqs[delta_mask]), 1e-30)
    )
    sim_alpha_delta[st] = ad_ratio
    std_uv = float(np.std(raw_s.get_data()) * 1e6)
    print(
        f"Nonlinear C++ rollout {st:<4s} (mu={fp['mu']:.4f}): "
        f"std={std_uv:5.2f} uV, Welch peak={pk_hz:5.2f} Hz, alpha/delta={ad_ratio:4.2f}"
    )
    assert np.all(np.isfinite(raw_s.get_data()))

print(f"Completed 3 nonlinear C++ rollouts (62 s each @ 100 Hz) in {time.perf_counter() - t_sim:.2f} s")
# Moving deeper from Hopf (Wake -> N2 -> N3) slows the nonlinear cortical resonance and
# shifts spectral power from alpha/theta into slow delta under matched white drive.
assert sim_alpha_delta["Wake"] > 2.0 * sim_alpha_delta["N3"], (
    f"Expected Wake alpha/delta ({sim_alpha_delta['Wake']:.2f}) > 2x N3 ({sim_alpha_delta['N3']:.2f})"
)
assert sim_peaks_hz["Wake"] > sim_peaks_hz["N3"], (
    f"Expected nonlinear Wake peak ({sim_peaks_hz['Wake']:.2f} Hz) > N3 ({sim_peaks_hz['N3']:.2f} Hz)"
)

# %% [markdown]
# ## 5. Publication-Quality Multi-Panel Figure (`mne_sleep_bifurcation.png`)

# %%
fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.2))

# --- Panel A: Overnight Hypnogram ---
ax = axes[0, 0]
hyp_order = {"N3": 0, "N2": 1, "N1": 2, "REM": 3, "Wake": 4}
hyp_t_h = (stage_spectra.hypnogram_times_s - stage_spectra.hypnogram_times_s[0]) / 3600.0
hyp_y = np.array([hyp_order[s] for s in stage_spectra.hypnogram_stages], dtype=np.float64)
ax.step(hyp_t_h, hyp_y, where="post", color="#333333", lw=1.1, alpha=0.85)
for st, yv in hyp_order.items():
    m = hyp_y == yv
    if np.any(m):
        ax.scatter(hyp_t_h[m], hyp_y[m], s=8, color=STAGE_COLORS[st], zorder=3)
ax.set_yticks([0, 1, 2, 3, 4])
ax.set_yticklabels(["N3", "N2", "N1", "REM", "Wake"], fontsize=9)
ax.set_ylim(-0.4, 4.4)
ax.set_xlabel("Time in Overnight Window (hours)")
ax.set_ylabel("Scored Sleep Stage")
ax.set_title("A. Real Human Hypnogram (SC4001E0, 7.0 h)")
ax.grid(alpha=0.25)

# --- Panel B: Empirical vs. Fitted JansenRit DCM-CSD Spectra ---
ax = axes[0, 1]
ax.axvspan(0.5, 4.0, color="#a6cee3", alpha=0.18, label="_nolegend_")
ax.axvspan(8.0, 12.0, color="#fdbf6f", alpha=0.18, label="_nolegend_")
ax.axvspan(11.0, 16.0, color="#b2df8a", alpha=0.18, label="_nolegend_")
for st in traj_jr.stages:
    sf = traj_jr.stage_fits[st]
    c = STAGE_COLORS[st]
    ax.semilogy(
        sf.freqs_hz,
        sf.emp_psd.mean(axis=1),
        color=c,
        lw=2.0,
        label=f"{st} (r={sf.log_psd_corr:.3f})",
    )
    ax.semilogy(
        sf.freqs_hz,
        sf.pred_psd.mean(axis=1),
        color=c,
        lw=1.4,
        ls="--",
        alpha=0.9,
    )
ax.text(2.1, 350.0, r"$\delta$", fontsize=9, color="#1f78b4", ha="center", fontweight="bold")
ax.text(9.6, 350.0, r"$\alpha$", fontsize=9, color="#d95f02", ha="center", fontweight="bold")
ax.text(13.8, 350.0, r"$\sigma$", fontsize=9, color="#1b9e77", ha="center", fontweight="bold")
ax.set_xlim(0.5, 30.0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Mean Bipolar PSD ($\mu\mathrm{V}^2/\mathrm{Hz}$)")
ax.set_title("B. Empirical (solid) vs. JansenRit DCM-CSD (dashed)")
ax.legend(fontsize=8, loc="lower left", ncol=2, framealpha=0.9)
ax.grid(alpha=0.25, which="both")

# --- Panel C: Canonical Band Powers & Bayesian Model Comparison ---
ax = axes[0, 2]
band_names = list(CANONICAL_SLEEP_BANDS.keys())
x_pos = np.arange(len(band_names))
width = 0.15
for i, st in enumerate(stage_spectra.stages):
    vals = [
        stage_spectra.mean_band_power(st, b, relative=True) * 100.0
        for b in band_names
    ]
    ax.bar(
        x_pos + (i - 2.0) * width,
        vals,
        width=width,
        color=STAGE_COLORS[st],
        label=st,
        alpha=0.9,
    )
ax.set_xticks(x_pos)
ax.set_xticklabels(["Delta\n0.5-4", "Theta\n4-8", "Alpha\n8-12", "Sigma\n11-16", "Beta\n16-30"], fontsize=8.5)
ax.set_ylabel("Relative Band Power (%)")
ax.set_title(
    f"C. Stage Band Profile | JR vs G2D: "
    f"$\\Delta$BIC = +{traj_g2d.total_bic - traj_jr.total_bic:.0f}"
)
ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.9)
ax.grid(alpha=0.25, axis="y")

# --- Panel D: C++ AUTO-2000 JansenRit 1D Bifurcation Manifold ---
ax = axes[1, 0]
br = bif_report.reference_branch
mu_br = br.param1
psp_br = br.u[:, 1] - br.u[:, 2]
stable_br = br.stable

# Plot contiguous stable/unstable segments cleanly
seg_start = 0
labeled_st = False
labeled_un = False
for k in range(1, len(mu_br) + 1):
    if k == len(mu_br) or stable_br[k] != stable_br[seg_start]:
        sl = slice(seg_start, min(k + 1, len(mu_br)))
        is_st = bool(stable_br[seg_start])
        lbl = None
        if is_st and not labeled_st:
            lbl = "Stable eq."
            labeled_st = True
        elif not is_st and not labeled_un:
            lbl = "Unstable eq."
            labeled_un = True
        ax.plot(
            mu_br[sl],
            psp_br[sl],
            color="#222222",
            lw=2.2 if is_st else 1.5,
            ls="-" if is_st else "--",
            label=lbl,
            zorder=2,
        )
        seg_start = k

# Mark exact AUTO-2000 LP and HB points
for idx_lp, sp in enumerate(lp_pts):
    ax.scatter(
        [sp.param1],
        [sp.state[1] - sp.state[2]],
        marker="^",
        s=70,
        color="#377eb8",
        edgecolor="k",
        zorder=5,
        label="LP (Fold)" if idx_lp == 0 else None,
    )
for idx_hb, sp in enumerate(hb_pts):
    ax.scatter(
        [sp.param1],
        [sp.state[1] - sp.state[2]],
        marker="D",
        s=75,
        color="#e41a1c",
        edgecolor="k",
        zorder=6,
        label=f"HB ({sp.param1:.3f})" if idx_hb == 0 else None,
    )

# Overlay all 5 real human sleep stages directly on the equilibrium curve
offsets = {
    "Wake": (-28, 22),
    "N1": (-48, 0),
    "N2": (-10, 26),
    "N3": (14, -18),
    "REM": (12, -26),
}
for st in bif_report.stages:
    pt = bif_report.stage_points[st]
    y_psp = float(pt.equilibrium[1] - pt.equilibrium[2])
    ax.scatter(
        [pt.param_value],
        [y_psp],
        s=95,
        color=STAGE_COLORS[st],
        edgecolor="k",
        linewidth=1.0,
        zorder=7,
    )
    dx, dy = offsets[st]
    ax.annotate(
        st,
        xy=(pt.param_value, y_psp),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=STAGE_COLORS[st],
        arrowprops={"arrowstyle": "-", "color": STAGE_COLORS[st], "lw": 0.9},
        zorder=8,
    )

ax.set_xlim(-0.06, 1.18)
ax.set_xlabel(r"Afferent Excitability $\mu$ ($\mathrm{ms}^{-1}$)")
ax.set_ylabel(r"Pyramidal Equilibrium PSP $y_1 - y_2$ (mV)")
ax.set_title("D. C++ AUTO-2000 Bifurcation Manifold & Sleep Stages")
ax.legend(fontsize=7.8, loc="lower right", framealpha=0.92)
ax.grid(alpha=0.25)

# --- Panel E: Dominant Linearized Eigenvalues & Bifurcation Margins ---
ax = axes[1, 1]
ax.axvline(0.0, color="#e41a1c", ls="--", lw=1.6, label="Hopf boundary Re($\\lambda$)=0")
eig_offsets = {
    "Wake": (-74, -22),
    "N1": (12, 16),
    "N2": (12, 12),
    "N3": (12, -16),
    "REM": (14, -14),
}
for st in bif_report.stages:
    pt = bif_report.stage_points[st]
    osc = pt.eigenvalues[pt.eigenvalues.imag > 1e-8]
    dom = osc[int(np.argmax(osc.real))]
    re_s = float(dom.real * 1000.0)
    im_hz = float(dom.imag * 1000.0 / (2.0 * np.pi))
    ax.scatter(
        [re_s],
        [im_hz],
        s=115,
        color=STAGE_COLORS[st],
        edgecolor="k",
        linewidth=1.0,
        zorder=5,
        label=f"{st}: d(HB)={pt.dist_to_hopf:.3f}",
    )
    dx_e, dy_e = eig_offsets[st]
    ax.annotate(
        f"{st} ({im_hz:.1f} Hz)",
        xy=(re_s, im_hz),
        xytext=(dx_e, dy_e),
        textcoords="offset points",
        fontsize=8.2,
        fontweight="bold",
        color=STAGE_COLORS[st],
        arrowprops={"arrowstyle": "-", "color": STAGE_COLORS[st], "lw": 0.9},
        zorder=6,
    )
ax.set_xlim(-38.0, 3.0)
ax.set_ylim(4.2, 9.6)
ax.set_xlabel(r"Dominant Mode Real Part $\mathrm{Re}(\lambda)$ ($\mathrm{s}^{-1}$)")
ax.set_ylabel(r"Natural Oscillation Frequency $|\mathrm{Im}(\lambda)| / 2\pi$ (Hz)")
ax.set_title("E. Linearized Eigenmodes (C++ AD Jacobian)")
ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
ax.grid(alpha=0.25)

# --- Panel F: Nonlinear C++ Rollouts (tvb_to_raw @ 100 Hz) ---
ax = axes[1, 2]
for st in sim_stages:
    c = STAGE_COLORS[st]
    ax.semilogy(
        sim_freqs,
        sim_psds[st],
        color=c,
        lw=2.0,
        label=f"C++ {st} (pk={sim_peaks_hz[st]:.1f} Hz, $\\alpha/\\delta$={sim_alpha_delta[st]:.1f})",
    )
ax.axvspan(0.5, 4.0, color="#a6cee3", alpha=0.16)
ax.axvspan(8.0, 12.0, color="#fdbf6f", alpha=0.16)
ax.set_xlim(0.5, 28.0)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Nonlinear C++ Welch PSD ($\mu\mathrm{V}^2/\mathrm{Hz}$)")
ax.set_title("F. Nonlinear C++ Rollouts (White Drive, 100 Hz)")
ax.legend(fontsize=7.8, loc="upper right", framealpha=0.92)
ax.grid(alpha=0.25, which="both")

fig.suptitle(
    "Real Human Sleep-Stage Spectral Dynamics -> JansenRit DCM-CSD -> C++ AUTO-2000 Bifurcation Trajectory",
    fontsize=13.0,
    fontweight="bold",
)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
out_fig = _FIG_DIR / "mne_sleep_bifurcation.png"
fig.savefig(out_fig, dpi=150)
plt.close(fig)

print(
    f"\nSaved figure to {out_fig} | Total wall-clock time: {time.perf_counter() - t_demo_start:.2f} s"
)
