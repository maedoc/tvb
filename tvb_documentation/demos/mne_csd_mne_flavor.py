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
# # Pure-Python Whole-Brain DCM-CSD & Bayesian Model Comparison on MNE `CrossSpectralDensity` (MNE-User Flavor)
#
# This demo is written from the perspective of an **MNE-Python user** who has
# resting-state EEG (`mne.io.Raw` / `mne.Epochs` / `mne.time_frequency.CrossSpectralDensity`)
# and a standard `fsaverage` BEM `mne.Forward`, **with zero diffusion MRI**:
#
# 1. **Zero-dMRI Whole-Brain Prior**: Load `LatentConnectome` (`aparc`, 68
#    cortical parcels) via `connectivity_from_mne` and pair it with
#    `forward_operator_from_mne` + `mne.time_frequency.csd_multitaper`.
# 2. **Bayesian Model Comparison (`laplace_evidence` & `BIC`)**: Fit three
#    mechanistically distinct TVB neural mass models directly to empirical
#    eyes-closed resting EEG (`S001R02`):
#    - **`JansenRit`** (3-population cortical column, pyramidal PSP `y1 - y2`)
#    - **`Generic2dOscillator`** (2D damped resonant oscillator)
#    - **`ReducedWongWang`** (1D non-oscillatory excitatory synaptic gating)
#    and compare them quantitatively via Laplace Free Energy (`log_evidence`)
#    and `BIC`.
# 3. **Berger Alpha-Blocking Contrast (`S001R02` Eyes-Closed vs. `S001R01` Eyes-Open)**:
#    Fit spatially smooth regional cortical excitability (`per_node=True` +
#    `GraphLaplacianPrior` on the structural connectome) to both conditions,
#    map the inferred regional excitability shift $\Delta a = a_{\text{EC}} - a_{\text{EO}}$
#    back into an `mne.SourceEstimate` (`tvb_to_stc`), and wrap the predicted
#    sensor CSD back into `mne.time_frequency.CrossSpectralDensity`
#    (`tvb_csd_to_mne`).

# %% [markdown]
# ## 1. Environment setup and imports
#
# As in the TVB-flavor demo, we cap BLAS threads to `1` before importing
# `numpy`/`scipy` so batched per-frequency complex LU solves run with minimal
# thread-synchronization overhead.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pathlib
import time

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci, fetch_fsaverage
from mne.time_frequency import CrossSpectralDensity, csd_multitaper

from tvb.mne import (
    LatentConnectome,
    connectivity_from_mne,
    csd_from_mne,
    forward_operator_from_mne,
    is_medial_wall_label,
    tvb_csd_to_mne,
    tvb_to_stc,
)
from tvb.simulator import models
from tvb.simulator.fit import (
    CSDFitProblem,
    FitParameter,
    GaussianPrior,
    GraphLaplacianPrior,
    ScipyOptimizer,
    csd_to_psd,
    laplace_evidence,
)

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

# %% [markdown]
# ## 2. Load Eyes-Closed (`S001R02`) and Eyes-Open (`S001R01`) EEG + `fsaverage` Forward
#
# We follow a standard MNE-Python preprocessing pipeline: load both resting
# runs, standardize channel names, apply `standard_1005`, filter `1-40 Hz`,
# pick the 19-channel 10-20 scalp array, apply common-average reference, epoch
# into 2-second segments, and compute multitaper `CrossSpectralDensity` objects
# directly with `mne.time_frequency.csd_multitaper`.

# %%
STANDARD_10_20 = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]


def _load_rest_run(run: int) -> mne.io.BaseRaw:
    edf_path = eegbci.load_data(subjects=1, runs=[run], update_path=False, verbose=False)[0]
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    eegbci.standardize(raw)
    raw.set_montage("standard_1005", verbose=False)
    raw.filter(1.0, 40.0, verbose=False)
    raw.pick(STANDARD_10_20)
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


t0 = time.perf_counter()
raw_eo = _load_rest_run(1)  # Eyes open
raw_ec = _load_rest_run(2)  # Eyes closed

epochs_eo = mne.make_fixed_length_epochs(
    raw_eo, duration=2.0, preload=True, proj=False, verbose=False
)
epochs_ec = mne.make_fixed_length_epochs(
    raw_ec, duration=2.0, preload=True, proj=False, verbose=False
)

# Standard MNE multitaper CrossSpectralDensity objects
mne_csd_ec_emp = csd_multitaper(
    epochs_ec, fmin=4.0, fmax=30.0, bandwidth=2.5, verbose=False
)
mne_csd_eo_emp = csd_multitaper(
    epochs_eo, fmin=4.0, fmax=30.0, bandwidth=2.5, verbose=False
)

# fsaverage 3-shell BEM forward + aparc cortical labels
fs_dir = fetch_fsaverage(verbose=False)
subjects_dir = fs_dir.parent
src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
bem = mne.read_bem_solution(
    fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False
)
labels_all = mne.read_labels_from_annot(
    "fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
)
labels_cort = [lbl for lbl in labels_all if not is_medial_wall_label(lbl.name)]

fwd = mne.make_forward_solution(
    raw_ec.info,
    trans="fsaverage",
    src=src,
    bem=bem,
    eeg=True,
    meg=False,
    mindist=5.0,
    n_jobs=1,
    verbose=False,
)
print(
    f"Prepared S001R01 (EO) & S001R02 (EC) MNE CSDs + fsaverage Forward in "
    f"{time.perf_counter() - t0:.2f} s"
)

# %% [markdown]
# ## 3. Zero-dMRI structural connectome (`LatentConnectome`) & fused `ForwardOperator`
#
# Without any subject-specific dMRI tractography, `LatentConnectome` supplies a
# normative 68-region Desikan-Killiany (`aparc`) structural connectome aligned
# 1-to-1 with `labels_cort`. Note that `crosscoder_20atlas_stopgap.npz` is a
# temporary stopgap lacking verified ROI LUTs (`labels__{i}`) and tract-length
# views (so `tract_lengths` fall back to Euclidean inter-centroid distances and
# exact stopgap edge-to-label alignment awaits verified `tvb-cap` LUTs).
# `csd_from_mne(..., forward_op=fwd_op)` extracts complex Hermitian `(F, C, C)`
# tensors in the exact same common-average referenced observation space as
# `fwd_op.gain` (matching `mne_csd_ec_emp`).

# %%
try:
    latent_conn = LatentConnectome.from_default_cache("20atlas")
    conn_label = "CAP 20atlas LatentConnectome ('aparc')"
except FileNotFoundError:
    latent_conn = None
    conn_label = "distance-decaying fallback"

conn = connectivity_from_mne(
    src,
    labels_all,
    latent_connectome=latent_conn,
    parc="aparc",
    normalize_weights="region",
    speed=6.0,
)
fwd_op = forward_operator_from_mne(
    fwd,
    labels=labels_all,
    info=raw_ec.info,
    reference="average",
    reduction="area_weighted_normal",
    dipole_scale=1e-7,
)

# Extract matched (F, C, C) CSD tensors and verify agreement with MNE csd_multitaper
freqs_full, csd_ec_full = csd_from_mne(
    epochs_ec, fmin=4.0, fmax=30.0, method="multitaper", forward_op=fwd_op, bandwidth=2.5
)
_, csd_eo_full = csd_from_mne(
    epochs_eo, fmin=4.0, fmax=30.0, method="multitaper", forward_op=fwd_op, bandwidth=2.5
)
# Cross-check exact consistency at 10 Hz with MNE's CrossSpectralDensity
idx_10 = int(np.argmin(np.abs(freqs_full - 10.0)))
np.testing.assert_allclose(
    csd_ec_full[idx_10],
    mne_csd_ec_emp.get_data(frequency=float(freqs_full[idx_10])),
    rtol=1e-6,
    atol=1e-18,
)

# 1.5 Hz grid (4.0, 5.5, ..., 10.0, ..., 29.5 Hz -> 18 bins, exact 10.0 Hz included)
# in uV^2/Hz for fast, well-conditioned optimization & Laplace Hessian evaluation
sl = slice(None, None, 3)
freqs_fit = freqs_full[sl]
SCALE_UV = 1e6
csd_ec_uV = csd_ec_full[sl] * (SCALE_UV ** 2)
csd_eo_uV = csd_eo_full[sl] * (SCALE_UV ** 2)
gain_uV = fwd_op.gain * SCALE_UV

psd_ec_uV = csd_to_psd(csd_ec_uV)
psd_eo_uV = csd_to_psd(csd_eo_uV)
alpha_mask = (freqs_fit >= 8.0) & (freqs_fit <= 13.0)
emp_alpha_ratio = float(psd_ec_uV[alpha_mask].mean() / psd_eo_uV[alpha_mask].mean())
emp_peak_ec = float(freqs_fit[np.argmax(psd_ec_uV.mean(axis=1))])

print(
    f"Zero-dMRI connectome: {conn_label} ({conn.number_of_regions} cortical parcels)\n"
    f"Empirical Berger effect (8-13 Hz): EC/EO mean alpha power ratio = {emp_alpha_ratio:.2f}x "
    f"(EC peak = {emp_peak_ec:.1f} Hz)"
)
assert emp_alpha_ratio > 3.0, f"Expected strong Berger alpha blocking (>3x), got {emp_alpha_ratio:.2f}x"

# %% [markdown]
# ## 4. Part I — Bayesian Model Comparison across 3 TVB neural mass models
#
# We fit three distinct biophysical generative models to the exact same
# eyes-closed empirical CSD (`csd_ec_uV`, `loss="log_csd_mse"`):
#
# 1. **`JansenRit`** (`obs_weights={1: 1.0, 2: -1.0}` pyramidal PSP `y1 - y2`)
# 2. **`Generic2dOscillator`** (2D damped resonant neural mass)
# 3. **`ReducedWongWang`** (1D non-oscillatory synaptic gating)
#
# and evaluate Laplace Free Energy (`laplace_evidence`) and `BIC` on each model.
# Note that under `loss="log_csd_mse"`, `laplace_evidence` evaluates a
# profile-Gaussian pseudo-log-likelihood (for an exact spectral likelihood on
# full-rank multi-epoch complex CSDs, use `loss="whittle_nll"`).

# %%
t_bmc = time.perf_counter()

# Model 1: JansenRit (pyramidal PSP y1 - y2, upper damped-alpha branch)
jr = models.JansenRit(
    mu=np.array([0.60]),
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.10]),
    b=np.array([0.05]),
)
jr.configure()
x_init_jr = np.zeros((6, conn.number_of_regions, 1), dtype=np.float64)
x_init_jr[0, :, 0] = 0.2
x_init_jr[1, :, 0] = 24.0
x_init_jr[2, :, 0] = 16.0

prob_jr = CSDFitProblem(
    jr,
    connectivity=conn,
    freqs_hz=freqs_fit,
    target_csd=csd_ec_uV,
    gain=gain_uV,
    obs_weights={1: 1.0, 2: -1.0},
    noise_svars=[4],
    coupling_a=0.005,
    speed=6.0,
    inn_sigma=2.0,
    inn_alpha=0.5,
    obs_sigma=1.0,
    obs_alpha=0.5,
    x_init=x_init_jr,
    params=[
        FitParameter("model.mu", initial=0.60, bounds=(0.52, 0.95)),
        FitParameter("model.a", initial=0.10, bounds=(0.075, 0.14)),
        FitParameter("model.b", initial=0.05, bounds=(0.03, 0.08)),
        FitParameter("coupling.a", initial=0.005, bounds=(1e-4, 0.05)),
        FitParameter("cv", initial=6.0, bounds=(1.5, 20.0)),
        FitParameter("noise.inn_sigma", initial=2.0, positive=True),
        FitParameter("noise.inn_alpha", initial=0.5, bounds=(-0.5, 3.0)),
        FitParameter("noise.obs_sigma", initial=1.0, positive=True),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.5, 3.0)),
    ],
    priors=[
        GaussianPrior("model.mu", mean=0.60, std=0.15),
        GaussianPrior("model.a", mean=0.10, std=0.025),
        GaussianPrior("model.b", mean=0.05, std=0.015),
        GaussianPrior("coupling.a", mean=0.005, std=0.02),
        GaussianPrior("cv", mean=6.0, std=4.0),
        GaussianPrior("noise.inn_alpha", mean=0.5, std=1.0),
        GaussianPrior("noise.obs_alpha", mean=0.5, std=1.0),
    ],
    loss="log_csd_mse",
)

# Model 2: Generic2dOscillator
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
prob_g2d = CSDFitProblem(
    g2d,
    connectivity=conn,
    freqs_hz=freqs_fit,
    target_csd=csd_ec_uV,
    gain=gain_uV,
    obs_svar=0,
    coupling_a=0.02,
    speed=6.0,
    inn_sigma=2.0,
    inn_alpha=0.5,
    obs_sigma=1.0,
    obs_alpha=0.5,
    params=[
        FitParameter("model.a", initial=-0.5, bounds=(-2.0, -0.05)),
        FitParameter("model.d", initial=0.02, bounds=(0.008, 0.04)),
        FitParameter("coupling.a", initial=0.02, bounds=(1e-4, 0.15)),
        FitParameter("cv", initial=6.0, bounds=(1.5, 20.0)),
        FitParameter("noise.inn_sigma", initial=2.0, positive=True),
        FitParameter("noise.inn_alpha", initial=0.5, bounds=(-0.5, 3.0)),
        FitParameter("noise.obs_sigma", initial=1.0, positive=True),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.5, 3.0)),
    ],
    priors=[
        GaussianPrior("model.a", mean=-0.5, std=0.5),
        GaussianPrior("model.d", mean=0.02, std=0.01),
        GaussianPrior("coupling.a", mean=0.02, std=0.05),
        GaussianPrior("cv", mean=6.0, std=4.0),
        GaussianPrior("noise.inn_alpha", mean=0.5, std=1.0),
        GaussianPrior("noise.obs_alpha", mean=0.5, std=1.0),
    ],
    loss="log_csd_mse",
)

# Model 3: ReducedWongWang (1D real exponential, no intrinsic alpha resonance)
rww = models.ReducedWongWang(I_o=np.array([0.33]))
rww.configure()
prob_rww = CSDFitProblem(
    rww,
    connectivity=conn,
    freqs_hz=freqs_fit,
    target_csd=csd_ec_uV,
    gain=gain_uV,
    obs_svar=0,
    coupling_a=0.05,
    speed=6.0,
    inn_sigma=2.0,
    inn_alpha=0.5,
    obs_sigma=1.0,
    obs_alpha=0.5,
    params=[
        FitParameter("model.I_o", initial=0.33, bounds=(0.15, 0.50)),
        FitParameter("model.tau_s", initial=100.0, bounds=(20.0, 200.0)),
        FitParameter("coupling.a", initial=0.05, bounds=(1e-4, 0.20)),
        FitParameter("cv", initial=6.0, bounds=(1.5, 20.0)),
        FitParameter("noise.inn_sigma", initial=2.0, positive=True),
        FitParameter("noise.inn_alpha", initial=0.5, bounds=(-0.5, 3.0)),
        FitParameter("noise.obs_sigma", initial=1.0, positive=True),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.5, 3.0)),
    ],
    priors=[
        GaussianPrior("model.I_o", mean=0.33, std=0.10),
        GaussianPrior("model.tau_s", mean=100.0, std=40.0),
        GaussianPrior("coupling.a", mean=0.05, std=0.05),
        GaussianPrior("cv", mean=6.0, std=4.0),
        GaussianPrior("noise.inn_alpha", mean=0.5, std=1.0),
        GaussianPrior("noise.obs_alpha", mean=0.5, std=1.0),
    ],
    loss="log_csd_mse",
)

bmc_models = [
    ("JansenRit", prob_jr, 25),
    ("Generic2dOscillator", prob_g2d, 30),
    ("ReducedWongWang", prob_rww, 30),
]

bmc_results = {}
print("\n=== Bayesian Model Comparison on Empirical Eyes-Closed EEG (S001R02) ===")
print(f"{'Model':22s} | {'Data Loss':>9s} | {'Log-Evidence':>12s} | {'BIC':>10s} | {'Alpha Peak':>16s}")
print("-" * 80)

for mname, prob, maxit in bmc_models:
    res = ScipyOptimizer("L-BFGS-B", maxiter=maxit).run(prob)
    lap = laplace_evidence(res, prob)
    _, csd_p = prob.predict(res.z)
    psd_p = csd_to_psd(csd_p)
    pk_p = float(freqs_fit[np.argmax(psd_p.mean(axis=1))])
    corr_p = float(
        np.corrcoef(np.log(psd_ec_uV.mean(axis=1)), np.log(psd_p.mean(axis=1)))[0, 1]
    )
    bmc_results[mname] = {
        "res": res,
        "lap": lap,
        "csd_uV": csd_p,
        "psd_uV": psd_p,
        "peak_hz": pk_p,
        "log_psd_r": corr_p,
    }
    pk_str = f"{pk_p:4.1f} Hz (r={corr_p:.2f})"
    print(
        f"{mname:22s} | {lap.data_loss:9.4f} | {lap.log_evidence:+12.2f} | "
        f"{lap.bic:10.2f} | {pk_str:>16s}"
    )

print(f"Bayesian model comparison completed in {time.perf_counter() - t_bmc:.2f} s")

# Verify oscillatory models decisively outperform non-oscillatory ReducedWongWang
assert bmc_results["JansenRit"]["lap"].log_evidence > bmc_results["ReducedWongWang"]["lap"].log_evidence
assert bmc_results["Generic2dOscillator"]["lap"].log_evidence > bmc_results["ReducedWongWang"]["lap"].log_evidence
assert bmc_results["JansenRit"]["lap"].bic < bmc_results["ReducedWongWang"]["lap"].bic
assert bmc_results["Generic2dOscillator"]["lap"].bic < bmc_results["ReducedWongWang"]["lap"].bic
assert abs(bmc_results["JansenRit"]["peak_hz"] - emp_peak_ec) <= 2.5
assert abs(bmc_results["Generic2dOscillator"]["peak_hz"] - emp_peak_ec) <= 2.5

# %% [markdown]
# ## 5. Part II — Berger Alpha-Blocking Contrast (`S001R02` EC vs. `S001R01` EO)
#
# To localize which cortical regions shift closer to the alpha Hopf bifurcation
# during eyes-closed rest relative to eyes-open rest, we first estimate shared
# global timescale and innovation parameters on the condition-averaged CSD
# $\tfrac{1}{2}(S_{\text{EC}} + S_{\text{EO}})$, then fit spatially smooth
# **per-region excitability** (`FitParameter("model.a", per_node=True)` +
# `GraphLaplacianPrior`) separately to `S001R02` (EC) and `S001R01` (EO).
# When `latent_conn` lacks verified `region_labels("aparc")` (stopgap mode),
# `L_graph` is built as a geometry-consistent within-hemisphere cortical
# spatial proximity normalized Laplacian directly from `conn.centres` so
# spatial smoothness is 100% anatomically aligned to MNE `aparc` order; once
# verified `labels__{i}` metadata is bundled, the structural connectome
# Laplacian $L = D - W$ is used automatically.
#
# Finally, we convert:
# - the inferred 68-parcel cortical excitability shift $\Delta a = a_{\text{EC}} - a_{\text{EO}}$
#   into an `mne.SourceEstimate` (`tvb_to_stc`), and
# - the predicted EC and EO sensor CSDs back into MNE `CrossSpectralDensity`
#   objects (`tvb_csd_to_mne`).

# %%
t_berger = time.perf_counter()

csd_avg_uV = 0.5 * (csd_ec_uV + csd_eo_uV)
g2d_shared = models.Generic2dOscillator(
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
g2d_shared.configure()
prob_shared = CSDFitProblem(
    g2d_shared,
    connectivity=conn,
    freqs_hz=freqs_fit,
    target_csd=csd_avg_uV,
    gain=gain_uV,
    obs_svar=0,
    coupling_a=0.02,
    speed=6.0,
    inn_sigma=2.0,
    inn_alpha=0.5,
    obs_sigma=1.0,
    obs_alpha=0.5,
    params=[
        FitParameter("model.a", initial=-0.5, bounds=(-2.0, -0.02)),
        FitParameter("model.d", initial=0.02, bounds=(0.01, 0.035)),
        FitParameter("coupling.a", initial=0.02, bounds=(1e-4, 0.15)),
        FitParameter("noise.inn_sigma", initial=2.0, positive=True),
        FitParameter("noise.inn_alpha", initial=0.5, bounds=(-0.5, 3.0)),
        FitParameter("noise.obs_sigma", initial=1.0, positive=True),
        FitParameter("noise.obs_alpha", initial=0.5, bounds=(-0.5, 3.0)),
    ],
    loss="log_csd_mse",
)
res_shared = ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob_shared)
bp = {k: float(np.asarray(v).ravel()[0]) for k, v in res_shared.params.items()}

W_sc = conn.weights
has_verified_lut = (
    latent_conn is not None and latent_conn.region_labels("aparc") is not None
)
if has_verified_lut:
    L_graph = np.diag(W_sc.sum(axis=1)) - W_sc
    lap_source = "verified structural connectome Laplacian"
else:
    centres = conn.centres
    hemi = np.asarray(conn.hemispheres, dtype=bool)
    same_hemi = (hemi[:, None] == hemi[None, :]).astype(np.float64)
    dist_mm = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    A_geom = np.exp(-dist_mm / 25.0) * same_hemi
    np.fill_diagonal(A_geom, 0.0)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(A_geom.sum(axis=1), 1e-12))
    L_graph = np.eye(conn.number_of_regions) - (inv_sqrt_d[:, None] * A_geom) * inv_sqrt_d[None, :]
    L_graph = 0.5 * (L_graph + L_graph.T)
    lap_source = "within-hemisphere cortical spatial proximity Laplacian (stopgap-safe)"
print(f"GraphLaplacianPrior: {lap_source}")


def _fit_regional_excitability(target_csd_uV: np.ndarray, label: str):
    m = models.Generic2dOscillator(
        a=np.array([bp["model.a"]]),
        b=np.array([-10.0]),
        c=np.array([0.0]),
        d=np.array([bp["model.d"]]),
        e=np.array([3.0]),
        f=np.array([1.0]),
        g=np.array([0.0]),
        alpha=np.array([1.0]),
        beta=np.array([1.0]),
        gamma=np.array([1.0]),
        tau=np.array([1.0]),
        I=np.array([0.0]),
    )
    m.configure()
    prob = CSDFitProblem(
        m,
        connectivity=conn,
        freqs_hz=freqs_fit,
        target_csd=target_csd_uV,
        gain=gain_uV,
        obs_svar=0,
        coupling_a=bp["coupling.a"],
        speed=6.0,
        inn_sigma=bp["noise.inn_sigma"],
        inn_alpha=bp["noise.inn_alpha"],
        obs_sigma=bp["noise.obs_sigma"],
        obs_alpha=bp["noise.obs_alpha"],
        params=[
            FitParameter("model.a", per_node=True, initial=bp["model.a"], bounds=(-3.0, -0.01)),
            FitParameter("noise.obs_sigma", initial=bp["noise.obs_sigma"], positive=True),
        ],
        priors=[
            GraphLaplacianPrior("model.a", laplacian=L_graph, alpha=2e-3),
            GaussianPrior("model.a", mean=bp["model.a"], std=1.0, weight=5e-4),
        ],
        loss="log_csd_mse",
    )
    ev0 = prob.evaluate(prob.initial_z(), compute_grad=False)
    res = ScipyOptimizer("L-BFGS-B", maxiter=40).run(prob)
    ev1 = prob.evaluate(res.z, compute_grad=False)
    a_reg = res.params["model.a"].ravel()
    _, csd_pred = prob.predict(res.z)
    psd_p = csd_to_psd(csd_pred)
    psd_t = csd_to_psd(target_csd_uV)
    r_log = float(np.corrcoef(np.log(psd_t.mean(axis=1)), np.log(psd_p.mean(axis=1)))[0, 1])
    print(
        f"  Regional {label}: data_loss {ev0.data_loss:.4f} -> {ev1.data_loss:.4f} | "
        f"log-PSD r={r_log:.3f} | a mean={a_reg.mean():.3f} [{a_reg.min():.3f}, {a_reg.max():.3f}]"
    )
    return a_reg, csd_pred, ev1.data_loss


print("\n=== Berger Contrast: Spatially Smooth Regional Excitability (GraphLaplacianPrior) ===")
a_ec, csd_ec_reg_uV, loss_ec_reg = _fit_regional_excitability(csd_ec_uV, "Eyes-Closed (S001R02)")
a_eo, csd_eo_reg_uV, loss_eo_reg = _fit_regional_excitability(csd_eo_uV, "Eyes-Open   (S001R01)")

delta_a = a_ec - a_eo
region_names = [str(r) for r in conn.region_labels]
occ_par_mask = np.array(
    [
        any(tok in nm.lower() for tok in ("occipital", "cuneus", "pericalcarine", "lingual", "precuneus"))
        for nm in region_names
    ]
)
frontal_mask = np.array(
    [any(tok in nm.lower() for tok in ("frontal", "precentral", "orbitofrontal")) for nm in region_names]
)
print(
    f"Inferred excitability shift (a_EC - a_EO) in {time.perf_counter() - t_berger:.2f} s: "
    f"global = {delta_a.mean():+.3f}, occipitoparietal = {delta_a[occ_par_mask].mean():+.3f}, "
    f"frontal = {delta_a[frontal_mask].mean():+.3f}"
)

assert delta_a.mean() > 0.2, (
    f"Expected positive EC > EO cortical excitability shift, got {delta_a.mean():+.4f}"
)
assert delta_a[occ_par_mask].mean() > delta_a[frontal_mask].mean(), (
    "Expected stronger occipitoparietal than frontal Berger excitability shift"
)

# Map regional excitability shift back into an MNE SourceEstimate (2 frames: [delta_a, a_ec])
stc_shift = tvb_to_stc(
    (np.array([0.0, 1000.0]), np.stack([delta_a, a_ec], axis=0)[:, None, :, None]),
    src=src,
    labels=labels_cort,
    subject="fsaverage",
)
assert isinstance(stc_shift, mne.SourceEstimate)
assert stc_shift.data.shape == (len(src[0]["vertno"]) + len(src[1]["vertno"]), 2)
assert np.all(np.isfinite(stc_shift.data))

# Wrap predicted sensor CSDs (in SI V^2/Hz) back into MNE CrossSpectralDensity objects
mne_csd_ec_pred = tvb_csd_to_mne(freqs_fit, csd_ec_reg_uV / (SCALE_UV ** 2), fwd_op)
mne_csd_eo_pred = tvb_csd_to_mne(freqs_fit, csd_eo_reg_uV / (SCALE_UV ** 2), fwd_op)
assert isinstance(mne_csd_ec_pred, CrossSpectralDensity)
assert isinstance(mne_csd_eo_pred, CrossSpectralDensity)
assert list(mne_csd_ec_pred.ch_names) == fwd_op.out_ch_names
idx_10_fit = int(np.argmin(np.abs(freqs_fit - 10.0)))
np.testing.assert_allclose(
    mne_csd_ec_pred.get_data(frequency=float(freqs_fit[idx_10_fit])),
    csd_ec_reg_uV[idx_10_fit] / (SCALE_UV ** 2),
    rtol=1e-12,
    atol=1e-24,
)
print(
    f"Exported MNE objects: SourceEstimate{stc_shift.data.shape} (subject={stc_shift.subject}) & "
    f"{mne_csd_ec_pred}"
)

# %% [markdown]
# ## 6. Diagnostic figure: Model comparison, Berger shift, and MNE CSD topomaps
#
# - **A**: Empirical S001R02 eyes-closed PSD vs. all 3 fitted TVB neural mass models.
# - **B**: Bayesian Model Comparison ($\Delta$ Laplace Log-Evidence relative to `ReducedWongWang`).
# - **C**: Eyes-Closed vs. Eyes-Open empirical & regional `GraphLaplacianPrior` predicted spectra.
# - **D**: Top 12 cortical `aparc` regions ranked by inferred excitability shift $\Delta a = a_{\text{EC}} - a_{\text{EO}}$ (stored in `stc_shift`).
# - **E-F**: Predicted 10 Hz alpha scalp topomaps reconstructed directly from the `tvb_csd_to_mne` `CrossSpectralDensity` objects (EC vs. EO).

# %%
fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4))

# Panel A: 3-model PSD overlay on eyes-closed EEG
ax = axes[0, 0]
ax.semilogy(freqs_fit, psd_ec_uV.mean(axis=1), "k-", lw=2.3, label="Empirical EC (S001R02)")
for mname, style in [
    ("JansenRit", "C0--"),
    ("Generic2dOscillator", "C2-."),
    ("ReducedWongWang", "C3:"),
]:
    r_val = bmc_results[mname]["log_psd_r"]
    ax.semilogy(
        freqs_fit,
        bmc_results[mname]["psd_uV"].mean(axis=1),
        style,
        lw=2.0,
        label=f"{mname} (r={r_val:.2f})",
    )
ax.axvspan(8.0, 13.0, color="gold", alpha=0.15)
ax.set_title("A. Eyes-Closed CSD Model Fits (68-ROI aparc)")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Mean PSD ($\mu\mathrm{V}^2/\mathrm{Hz}$)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Panel B: Bayesian Model Comparison (Delta Log-Evidence relative to ReducedWongWang)
ax = axes[0, 1]
model_names = ["JansenRit", "Generic2dOscillator", "ReducedWongWang"]
ref_ev = bmc_results["ReducedWongWang"]["lap"].log_evidence
delta_evs = [bmc_results[m]["lap"].log_evidence - ref_ev for m in model_names]
colors = ["C0", "C2", "C3"]
bars = ax.bar(range(len(model_names)), delta_evs, color=colors, edgecolor="k", alpha=0.88)
ax.set_xticks(range(len(model_names)))
ax.set_xticklabels(["JansenRit\n(y1 - y2)", "Generic2d\nOscillator", "Reduced\nWongWang"], fontsize=9)
ax.set_ylabel(r"$\Delta$ Laplace Log-Evidence (vs. RWW)")
ax.set_title("B. Bayesian Model Comparison (Free Energy)")
ax.axhline(0.0, color="k", lw=0.8)
ax.grid(axis="y", alpha=0.3)
for rect, val, m in zip(bars, delta_evs, model_names):
    bic_val = bmc_results[m]["lap"].bic
    ax.text(
        rect.get_x() + rect.get_width() / 2.0,
        val + max(delta_evs) * 0.03,
        f"+{val:.0f}\n(BIC {bic_val:.0f})",
        ha="center",
        va="bottom",
        fontsize=8,
    )
ax.set_ylim(0.0, max(delta_evs) * 1.24)

# Panel C: Berger Effect EC vs EO spectra (empirical + regional DCM-CSD)
ax = axes[0, 2]
ax.semilogy(freqs_fit, psd_ec_uV.mean(axis=1), "C0-", lw=2.2, label="Emp EC (S001R02)")
ax.semilogy(
    freqs_fit,
    csd_to_psd(csd_ec_reg_uV).mean(axis=1),
    "C0--",
    lw=1.8,
    label="Regional Fit EC",
)
ax.semilogy(freqs_fit, psd_eo_uV.mean(axis=1), "C1-", lw=2.2, label="Emp EO (S001R01)")
ax.semilogy(
    freqs_fit,
    csd_to_psd(csd_eo_reg_uV).mean(axis=1),
    "C1--",
    lw=1.8,
    label="Regional Fit EO",
)
ax.axvspan(8.0, 13.0, color="gold", alpha=0.15)
ax.set_title(f"C. Berger Effect (EC/EO alpha = {emp_alpha_ratio:.1f}x)")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Mean PSD ($\mu\mathrm{V}^2/\mathrm{Hz}$)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

# Panel D: Top 12 cortical parcels with largest EC > EO excitability shift
ax = axes[1, 0]
top_k = 12
top_idx = np.argsort(delta_a)[::-1][:top_k][::-1]
top_vals = delta_a[top_idx]
top_names = [region_names[i] for i in top_idx]
top_colors = ["C0" if occ_par_mask[i] else "slategray" for i in top_idx]
ax.barh(range(top_k), top_vals, color=top_colors, edgecolor="k", alpha=0.85)
ax.set_yticks(range(top_k))
ax.set_yticklabels(top_names, fontsize=7.5)
ax.set_xlabel(r"Inferred Excitability Shift $\Delta a = a_{\mathrm{EC}} - a_{\mathrm{EO}}$")
ax.set_title("D. Top Cortical Parcels (blue = occipitoparietal)")
ax.grid(axis="x", alpha=0.3)

# Panels E & F: 10 Hz predicted alpha topomaps directly from tvb_csd_to_mne outputs
psd10_ec = np.log10(
    np.maximum(np.real(np.diag(mne_csd_ec_pred.get_data(frequency=10.0))) * (SCALE_UV ** 2), 1e-12)
)
psd10_eo = np.log10(
    np.maximum(np.real(np.diag(mne_csd_eo_pred.get_data(frequency=10.0))) * (SCALE_UV ** 2), 1e-12)
)
vmin = float(min(psd10_ec.min(), psd10_eo.min()))
vmax = float(max(psd10_ec.max(), psd10_eo.max()))

for ax_t, vals, title in [
    (axes[1, 1], psd10_ec, "E. tvb_csd_to_mne 10 Hz Topomap (EC)"),
    (axes[1, 2], psd10_eo, "F. tvb_csd_to_mne 10 Hz Topomap (EO)"),
]:
    im_t, _ = mne.viz.plot_topomap(
        vals, fwd_op.info, axes=ax_t, vlim=(vmin, vmax), show=False, contours=4, cmap="YlOrRd"
    )
    ax_t.set_title(title, fontsize=10)
    fig.colorbar(im_t, ax=ax_t, fraction=0.046, pad=0.04, label="log10(uV^2/Hz)")

fig.suptitle(
    "MNE-User Workflow: Zero-dMRI Whole-Brain DCM-CSD, Bayesian Model Comparison & Berger Contrast",
    fontsize=12.2,
    fontweight="bold",
)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
out_fig = _FIG_DIR / "mne_csd_mne_flavor.png"
fig.savefig(out_fig, dpi=150)
plt.show()
plt.close(fig)
print(f"\nSaved figure to {out_fig} | Total wall-clock time: {time.perf_counter() - t_demo_start:.2f} s")
