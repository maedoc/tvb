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
# # Somatosensory Mu/Beta ERD–ERS Dynamics on Real BIDS `mne.datasets.somato`
#
# Median-nerve electrical stimulation of the left wrist elicits a canonical
# two-stage oscillatory response in contralateral right primary sensorimotor
# cortex (**S1** / `postcentral-rh`, **M1** / `precentral-rh`):
#
# 1. **Event-Related Desynchronization (ERD, `100–500 ms`)**: A rapid drop in
#    `15–25 Hz` beta (and `8–13 Hz` mu) power below baseline as the ascending
#    ventroposterolateral thalamic (**VPL**) volley perturbs resting cortical
#    oscillations.
# 2. **Post-Stimulus Beta Rebound (ERS, `500–1200 ms`)**: A pronounced surge of
#    `15–25 Hz` beta synchronization well above baseline driven by
#    post-inhibitory thalamic reticular (**TRN**) recovery.
#
# This demo connects real BIDS human MEG recordings from `mne.datasets.somato`
# directly to TVB's multi-rate `Mosaic` simulator, C++ adjoint `FitProblem`,
# and Transformer-based amortized inference (`AttnMAFEstimator`):
#
# - **Part I — Real BIDS `somato` Empirical Processing (`mne-bids`)**:
#   Load `sub-01` (111 median-nerve stimulation trials) via `mne_bids.read_raw_bids`,
#   estimate baseline noise covariance `cov`, compute real Morlet TFR (`6–35 Hz`)
#   and `15–25 Hz` Hilbert envelopes via `tfr_from_mne` / `band_envelope_from_mne`
#   in `ForwardOperator` whitened gradiometer space, and localize the peak
#   ERD→ERS contrast to contralateral right S1/M1 (`postcentral-rh`, `precentral-rh`)
#   using `sub-01_task-somato-fwd.fif` and FreeSurfer `aparc` labels.
# - **Part II — Multi-Rate Corticothalamic `Mosaic` + `FitProblem` (`envelope_phase`)**:
#   Couple a fast bilateral sensorimotor `WilsonCowan` E–I cortex (`dt = 0.5 ms`)
#   to a `4x` slower `Generic2dOscillator` VPL–TRN thalamus (`dt = 2.0 ms`) driven
#   by a `PulseTrain` median-nerve volley at `t = 0 ms`, and fit thalamic drive,
#   rebound frequency, and inhibitory recovery damping directly against the
#   empirical `somato` beta ERD–ERS curve via `envelope_target_from_mne`
#   (`TrajectoryTarget(..., loss="envelope_phase")`) and C++ adjoint `L-BFGS-B`.
# - **Part III — Amortized Time-Frequency Inference (`stft_tokens` + `AttnMAFEstimator`) & `tvb_to_stc` Export**:
#   Train TVB's Transformer `AttnMAFEstimator` online via `sbi_train_online` with
#   `FeaturePipeline(["stft_tokens"], ...)`, validate posterior recovery,
#   shrinkage, and SBC coverage on held-out simulations, infer posterior
#   distributions directly from `stft_tokens_from_mne` of the real `somato`
#   sensorimotor response (with posterior predictive check), and export inferred
#   cortical beta ERD–ERS activity back to an `mne.SourceEstimate` (`tvb_to_stc`).

# %% [markdown]
# ## 1. Environment setup and imports

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import pathlib
import time

import matplotlib.pyplot as plt
import mne
import mne_bids
import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from tvb.datatypes import connectivity, equations, patterns, projections, sensors
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    NPE,
    central_coverage,
    infer_posterior,
    sample_prior_predictive,
    shrinkage_zscore,
)
from tvb.mne import (
    forward_operator_from_mne,
    is_medial_wall_label,
    tvb_to_stc,
)
from tvb.mne.tfr import (
    band_envelope_from_mne,
    envelope_target_from_mne,
    stft_tokens_from_mne,
    tfr_from_mne,
)
from tvb.simulator import integrators, models, monitors
from tvb.simulator.fit import FitParameter, FitProblem, GaussianPrior, ScipyOptimizer
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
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
FIG_PATH = _FIG_DIR / "mne_somato_erd_ers.png"

# Common sampling grid: 125 Hz (period = 8.0 ms, exact multiple of dt_ctx=0.5 ms & dt_tha=2.0 ms)
SFREQ = 125.0
PERIOD_MS = 1000.0 / SFREQ  # 8.0 ms
BETA_BAND = (15.0, 25.0)
MU_BAND = (8.0, 13.0)
BASE_WIN_S = (-0.45, -0.05)
ERD_WIN_S = (0.10, 0.50)
ERS_WIN_S = (0.50, 1.20)

# %% [markdown]
# ## 2. Part I — Real BIDS `somato` Empirical Processing (`mne-bids`)
#
# We read the BIDS MEG recording (`sub-01_task-somato_meg.fif`) via
# `mne_bids.read_raw_bids`, extract all `111` median-nerve stimulation trials in
# `(-0.5, 1.5) s`, compute the baseline noise covariance `cov`, and build the
# noise-whitened `aparc` (68 cortical parcels) `ForwardOperator` from
# `sub-01_task-somato-fwd.fif`.

# %%
t0 = time.perf_counter()
somato_root = pathlib.Path(
    mne.datasets.somato.data_path(download=False, update_path=False, verbose=False)
)
bids_path = mne_bids.BIDSPath(
    subject="01", task="somato", datatype="meg", root=somato_root
)
raw = mne_bids.read_raw_bids(bids_path, verbose=False)
events, event_id = mne.events_from_annotations(raw, verbose=False)

epochs = mne.Epochs(
    raw,
    events,
    event_id=event_id,
    tmin=-0.5,
    tmax=1.5,
    baseline=(-0.5, 0.0),
    preload=True,
    picks="meg",
    verbose=False,
)
epochs.resample(SFREQ, verbose=False)
n_trials = len(epochs)
t_ep = np.asarray(epochs.times, dtype=np.float64)
n_times = t_ep.size

cov = mne.compute_covariance(
    epochs,
    tmin=-0.5,
    tmax=-0.05,
    method="empirical",
    rank="info",
    verbose=False,
)

fwd = mne.read_forward_solution(
    somato_root / "derivatives" / "sub-01" / "sub-01_task-somato-fwd.fif",
    verbose=False,
)
subjects_dir = somato_root / "derivatives" / "freesurfer" / "subjects"
labels_all = mne.read_labels_from_annot(
    "01", parc="aparc", subjects_dir=subjects_dir, verbose=False
)
labels_cort = [lbl for lbl in labels_all if not is_medial_wall_label(lbl.name)]
label_names = [lbl.name for lbl in labels_cort]

# Whitened 204-gradiometer x 68-parcel ForwardOperator (aligned to sub-01 aparc)
fwd_op = forward_operator_from_mne(
    fwd,
    labels=labels_cort,
    info=epochs.info,
    picks="grad",
    noise_cov=cov,
    apply_ssp=True,
)
t_load = time.perf_counter() - t0
print(
    f"[Part I] Loaded BIDS somato ({n_trials} trials, {n_times} samples @ {SFREQ:.0f} Hz), "
    f"ForwardOperator gain={fwd_op.gain.shape} in {t_load:.2f} s"
)

# %% [markdown]
# ### Sensor-space Morlet TFR (`6–35 Hz`) & `15–25 Hz` Beta Envelope in `ForwardOperator` Space
#
# We compute the real Morlet TFR (`6–35 Hz`) and analytic Hilbert beta envelope
# (`15–25 Hz`) in `ForwardOperator` whitened gradiometer space via
# `tfr_from_mne` and `band_envelope_from_mne`, plus unwhitened gradiometer TFR
# for channel-level inspection.

# %%
t_tfr0 = time.perf_counter()
tfr_freqs = np.arange(6.0, 36.0, 1.5)
tfr_n_cycles = tfr_freqs / 2.0

# Sensor-space Morlet TFR (planar gradiometers, log-ratio -> dB = 10 * log10)
tfr_grad = tfr_from_mne(
    epochs,
    freqs=tfr_freqs,
    n_cycles=tfr_n_cycles,
    method="morlet",
    baseline=BASE_WIN_S,
    mode="logratio",
    average=True,
    picks="grad",
)
tfr_db = 10.0 * tfr_grad.power  # (204, 20, 250)
f_beta_mask = (tfr_grad.freqs >= BETA_BAND[0]) & (tfr_grad.freqs <= BETA_BAND[1])
t_erd_mask = (t_ep >= ERD_WIN_S[0]) & (t_ep <= ERD_WIN_S[1])
t_ers_mask = (t_ep >= ERS_WIN_S[0]) & (t_ep <= ERS_WIN_S[1])
t_base_mask = (t_ep >= BASE_WIN_S[0]) & (t_ep <= BASE_WIN_S[1])

sensor_beta_db = tfr_db[:, f_beta_mask, :].mean(axis=1)
sensor_contrast = sensor_beta_db[:, t_ers_mask].max(axis=1) - sensor_beta_db[:, t_erd_mask].min(axis=1)
top_ch_idx = int(np.argmax(sensor_contrast))
top_ch_name = tfr_grad.ch_names[top_ch_idx]
top_ch_erd_db = float(sensor_beta_db[top_ch_idx, t_erd_mask].min())
top_ch_ers_db = float(sensor_beta_db[top_ch_idx, t_ers_mask].max())
top_ch_erd_ms = float(t_ep[t_erd_mask][int(np.argmin(sensor_beta_db[top_ch_idx, t_erd_mask]))] * 1e3)
top_ch_ers_ms = float(t_ep[t_ers_mask][int(np.argmax(sensor_beta_db[top_ch_idx, t_ers_mask]))] * 1e3)

# ForwardOperator-projected band-limited beta envelope across all 204 whitened gradiometers
t_env_ms, env_white_4d = band_envelope_from_mne(
    epochs,
    fmin=BETA_BAND[0],
    fmax=BETA_BAND[1],
    forward_op=fwd_op,
    baseline=BASE_WIN_S,
    smooth_ms=28.0,
    average_epochs=True,
    baseline_mode="db",
)

# Fast parcel-level dSPM inverse using ForwardOperator whitened gain G = W_cov @ G_parcel
G_w = fwd_op.gain  # (204, 68)
G_norm = G_w / np.maximum(np.linalg.norm(G_w, axis=0, keepdims=True), 1e-12)
lam2 = 0.1 * (float(np.trace(G_norm @ G_norm.T)) / float(G_norm.shape[0]))
K_parcel = G_norm.T @ np.linalg.inv(G_norm @ G_norm.T + lam2 * np.eye(G_norm.shape[0]))
# dSPM noise normalization (in whitened space, sensor noise covariance is I)
K_parcel = K_parcel / np.maximum(np.linalg.norm(K_parcel, axis=1, keepdims=True), 1e-12)

Y_white_ep = fwd_op.apply_to_data(epochs, as_tvb_target=False)  # (111, 204, 250)
src_epochs = np.einsum("pc,ect->ept", K_parcel, Y_white_ep)  # (111, 68, 250)

sos_beta = butter(4, [BETA_BAND[0] / (0.5 * SFREQ), BETA_BAND[1] / (0.5 * SFREQ)], btype="bandpass", output="sos")
src_beta_ep = sosfiltfilt(sos_beta, src_epochs, axis=-1)
parcel_env_raw = np.abs(hilbert(src_beta_ep, axis=-1)).mean(axis=0)  # (68, 250)
parcel_env = gaussian_filter1d(parcel_env_raw, sigma=3.5, axis=-1, mode="nearest")
parcel_base = parcel_env[:, t_base_mask].mean(axis=1, keepdims=True)
parcel_ratio = parcel_env / np.maximum(parcel_base, 1e-12)
parcel_db = 20.0 * np.log10(np.maximum(parcel_ratio, 1e-12))

parcel_erd_db = parcel_db[:, t_erd_mask].min(axis=1)
parcel_ers_db = parcel_db[:, t_ers_mask].max(axis=1)
parcel_contrast = parcel_ers_db - parcel_erd_db
top_parcels = np.argsort(parcel_contrast)[::-1]

idx_s1_rh = label_names.index("postcentral-rh")
idx_m1_rh = label_names.index("precentral-rh")
idx_s1_lh = label_names.index("postcentral-lh")
idx_m1_lh = label_names.index("precentral-lh")

emp_s1_ratio = parcel_ratio[idx_s1_rh]
emp_m1_ratio = parcel_ratio[idx_m1_rh]
emp_s1_db = parcel_db[idx_s1_rh]
emp_m1_db = parcel_db[idx_m1_rh]
emp_s1_erd_db = float(parcel_erd_db[idx_s1_rh])
emp_s1_ers_db = float(parcel_ers_db[idx_s1_rh])
emp_s1_erd_ms = float(t_ep[t_erd_mask][int(np.argmin(emp_s1_db[t_erd_mask]))] * 1e3)
emp_s1_ers_ms = float(t_ep[t_ers_mask][int(np.argmax(emp_s1_db[t_ers_mask]))] * 1e3)

print(
    f"[Part I] TFR & parcel dSPM ({time.perf_counter() - t_tfr0:.2f} s):\n"
    f"  Peak sensor  : {top_ch_name} | ERD = {top_ch_erd_db:+.2f} dB @ {top_ch_erd_ms:.0f} ms | "
    f"ERS = {top_ch_ers_db:+.2f} dB @ {top_ch_ers_ms:.0f} ms\n"
    f"  Top-3 parcels: {[label_names[i] for i in top_parcels[:3]]}\n"
    f"  postcentral-rh (S1-R): ERD = {emp_s1_erd_db:+.2f} dB @ {emp_s1_erd_ms:.0f} ms | "
    f"ERS = {emp_s1_ers_db:+.2f} dB @ {emp_s1_ers_ms:.0f} ms | "
    f"contrast = {parcel_contrast[idx_s1_rh]:.2f} dB\n"
    f"  precentral-rh  (M1-R): ERD = {parcel_erd_db[idx_m1_rh]:+.2f} dB | "
    f"ERS = {parcel_ers_db[idx_m1_rh]:+.2f} dB | contrast = {parcel_contrast[idx_m1_rh]:.2f} dB"
)

# Empirical assertions verifying real contralateral S1/M1 somatosensory beta ERD->ERS
assert n_trials == 111
assert top_ch_erd_db < -0.5 and top_ch_ers_db > 3.0
assert emp_s1_erd_db < -1.0 and emp_s1_ers_db > 3.0
assert label_names[top_parcels[0]] in ("postcentral-rh", "precentral-rh")
assert parcel_contrast[idx_s1_rh] > parcel_contrast[idx_s1_lh] + 2.0

# %% [markdown]
# ## 3. Part II — Multi-Rate Corticothalamic `Mosaic` + `FitProblem` (`envelope_phase`)
#
# We construct a biophysically grounded multi-rate corticothalamic `Mosaic`
# network:
#
# - **`cortex` (`dt = 0.5 ms`, `WilsonCowan`, 4 bilateral sensorimotor parcels)**:
#   `[postcentral-rh (S1-R), precentral-rh (M1-R), postcentral-lh (S1-L), precentral-lh (M1-L)]`,
#   operating near the upper supercritical ~20 Hz beta Hopf bifurcation
#   (`P = 1.85`, `tau_e = tau_i = 19.5 ms`).
# - **`thalamus` (`dt = 2.0 ms`, `4x` slower clock, `Generic2dOscillator`, 2 nuclei)**:
#   `[VPL/TRN-R, VPL/TRN-L]`, driven at `t = 0 ms` by a median-nerve
#   `StimuliRegion(PulseTrain)` volley into contralateral right VPL.
# - **Balanced E/I dual-pathway thalamocortical projections**:
#   - Ascending VPL relay burst (`state 0`, `+0.65`) onto cortical E and PV-I
#     (`0.95` E/I balance ratio -> zero DC drift!) pushes cortical E–I toward
#     desynchronization (**beta ERD**).
#   - Slower TRN inhibitory recovery (`state 1`, `-1.05`) transiently pulls
#     cortical E–I into the high-amplitude interior of the beta limit cycle
#     (**beta ERS rebound**).
#
# We fit thalamic volley gain (`thalamus.stim.0.scale`), rebound timescale
# (`thalamus.d`), VPL decay (`thalamus.g`), and TRN inhibitory recovery damping
# (`thalamus.beta`) against the real empirical `somato` S1-R & M1-R beta
# ERD–ERS curves via `envelope_target_from_mne(..., w_env=1.0, w_phase=0.0)`
# (C++ differentiable Hilbert envelope loss!).

# %%
P_CTX_BASE = 1.85
TAU_CTX_MS = 19.5
SIM_BURN_IN_MS = 200.0
STIM_ONSET_MS = 700.0  # burn_in (200 ms) + baseline (500 ms) -> epoch t = 0 ms
SIM_LENGTH_MS = 2200.0  # post-burn-in: 2000 ms (-500 .. +1500 ms) = 250 samples @ 8 ms


def _make_cortex_subnet(P_ctx: float = P_CTX_BASE, tau_ctx: float = TAU_CTX_MS, voi=("E",)):
    m_ctx = models.WilsonCowan(
        c_ee=np.array([16.0]),
        c_ei=np.array([12.0]),
        c_ie=np.array([15.0]),
        c_ii=np.array([3.0]),
        tau_e=np.array([float(tau_ctx)]),
        tau_i=np.array([float(tau_ctx)]),
        a_e=np.array([1.3]),
        b_e=np.array([4.0]),
        a_i=np.array([2.0]),
        b_i=np.array([3.7]),
        P=np.array([float(P_ctx)]),
        Q=np.array([0.0]),
        k_e=np.array([1.0]),
        k_i=np.array([1.0]),
        r_e=np.array([1.0]),
        r_i=np.array([1.0]),
        variables_of_interest=voi,
    )
    m_ctx.configure()
    w_ctx = np.array([
        [0.0, 0.25, 0.06, 0.02],
        [0.25, 0.0, 0.02, 0.06],
        [0.06, 0.02, 0.0, 0.25],
        [0.02, 0.06, 0.25, 0.0],
    ])
    p_intra = IntraProjection(
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix(w_ctx),
        lengths=sp.csr_matrix(np.full((4, 4), 15.0) - 15.0 * np.eye(4)),
        cv=5.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.04])),
    )
    return Subnetwork(
        name="cortex",
        model=m_ctx,
        scheme=integrators.HeunDeterministic(dt=0.5),
        projections=[p_intra],
        nnodes=4,
        node_indices=np.array([0, 1, 2, 3]),
    ).configure()


def make_corticothalamic_mosaic(
    *,
    P_ctx: float = P_CTX_BASE,
    d_tha: float = 0.0020,
    g_tha: float = -1.20,
    beta_tha: float = 1.20,
    stim_amp: float = 3.0,
    onset_ms: float = STIM_ONSET_MS,
    include_dc_ref: bool = True,
) -> NetworkSet:
    """Assemble multi-rate Wilson-Cowan cortex (0.5 ms) + VPL-TRN thalamus (2.0 ms)."""
    ctx = _make_cortex_subnet(P_ctx=P_ctx, tau_ctx=TAU_CTX_MS, voi=("E",))
    m_tha = models.Generic2dOscillator(
        tau=np.array([1.0]),
        a=np.array([0.0]),
        b=np.array([1.0]),
        c=np.array([0.0]),
        d=np.array([float(d_tha)]),
        e=np.array([0.0]),
        f=np.array([0.0]),
        g=np.array([float(g_tha)]),
        alpha=np.array([-1.0]),
        beta=np.array([float(beta_tha)]),
        gamma=np.array([1.0]),
        I=np.array([0.0]),
    )
    m_tha.configure()
    tha = Subnetwork(
        name="thalamus",
        model=m_tha,
        scheme=integrators.HeunDeterministic(dt=2.0),
        nnodes=2,
        node_indices=np.array([4, 5]),
    ).configure()

    conn_tha = connectivity.Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.ones((2, 2)) * 10.0,
        region_labels=np.array(["VPL-R", "VPL-L"]),
        centres=np.array([[10.0, 0.0, 0.0], [-10.0, 0.0, 0.0]]),
    )
    conn_tha.configure()
    stim_tha = patterns.StimuliRegion(
        temporal=equations.PulseTrain(
            parameters=dict(onset=float(onset_ms), T=20000.0, tau=60.0, amp=float(stim_amp))
        ),
        connectivity=conn_tha,
        weight=np.array([1.0, 0.02]),
    )
    stim_tha.configure_space()
    tha.add_stimulus(stim_tha, np.r_[0])

    # Balanced E/I thalamocortical pathways (0.95 PV-I / E ratio -> zero DC drift!)
    w_e = np.array([
        [1.00, 0.00],  # S1-R (postcentral-rh)
        [0.85, 0.00],  # M1-R (precentral-rh)
        [0.05, 1.00],  # S1-L (postcentral-lh)
        [0.02, 0.85],  # M1-L (precentral-lh)
    ])
    p_v_e = InterProjection(
        source=tha, target=ctx, source_cvar=np.r_[0], target_cvar=np.r_[0],
        weights=sp.csr_matrix(w_e), lengths=sp.csr_matrix(np.full((4, 2), 20.0)),
        cv=5.0, dt=2.0, cfun=mosaic_coupling.Linear(a=np.array([0.65])),
    )
    p_v_i = InterProjection(
        source=tha, target=ctx, source_cvar=np.r_[0], target_cvar=np.r_[1],
        weights=sp.csr_matrix(0.95 * w_e), lengths=sp.csr_matrix(np.full((4, 2), 20.0)),
        cv=5.0, dt=2.0, cfun=mosaic_coupling.Linear(a=np.array([0.65])),
    )
    p_w_e = InterProjection(
        source=tha, target=ctx, source_cvar=np.r_[1], target_cvar=np.r_[0],
        weights=sp.csr_matrix(w_e), lengths=sp.csr_matrix(np.full((4, 2), 20.0)),
        cv=5.0, dt=2.0, cfun=mosaic_coupling.Linear(a=np.array([-1.05])),
    )
    p_w_i = InterProjection(
        source=tha, target=ctx, source_cvar=np.r_[1], target_cvar=np.r_[1],
        weights=sp.csr_matrix(0.95 * w_e), lengths=sp.csr_matrix(np.full((4, 2), 20.0)),
        cv=5.0, dt=2.0, cfun=mosaic_coupling.Linear(a=np.array([-1.05])),
    )

    subnets = [ctx, tha]
    if include_dc_ref:
        m_ref = models.Generic2dOscillator(d=np.array([0.0]))
        m_ref.configure()
        ref = Subnetwork(
            name="dc_ref",
            model=m_ref,
            scheme=integrators.HeunDeterministic(dt=2.0),
            nnodes=1,
            node_indices=np.array([6]),
        ).configure()
        subnets.append(ref)

    return NetworkSet(subnets=subnets, projections=[p_v_e, p_v_i, p_w_e, p_w_i]).configure()


# Settle cortex alone onto its exact 20 Hz resting beta limit cycle so baseline is flat
net_settle = NetworkSet(subnets=[_make_cortex_subnet(voi=("E", "I"))], projections=[]).configure()
p_settle = FitProblem(
    net_settle,
    targets=[
        envelope_target_from_mne(
            mne.EvokedArray(
                np.zeros((4, 200)),
                mne.create_info(["S1R", "M1R", "S1L", "M1L"], SFREQ, "eeg"),
                verbose=False,
            )
        )
    ],
    params=[FitParameter("cortex.P")],
    monitors=[monitors.TemporalAverage(period=PERIOD_MS)],
    simulation_length=3500.0,
    burn_in=1900.0,
    initial_states=[
        np.array([[[0.29], [0.29], [0.29], [0.29]], [[0.21], [0.21], [0.21], [0.21]]], dtype=np.float32)
    ],
)
y_settle = p_settle.predict(p_settle.initial_z())[0][1]
X0_CTX = np.array([y_settle[-1, 0, :, :], y_settle[-1, 1, :, :]], dtype=np.float32)
DC_REST = float(y_settle[-100:, 0, 0, 0].mean())
BASE_BETA_AMP = float(np.abs(hilbert(y_settle[-100:, 0, 0, 0] - DC_REST)).mean())
X0_THA = np.zeros((2, 2, 1), dtype=np.float32)
X0_REF = np.array([[[DC_REST]], [[0.0]]], dtype=np.float32)

# Demeaned sensorimotor monitor observing [S1-R, M1-R, S1-L, M1-L] relative to resting DC
G_mon_2ch = np.array([
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0],
], dtype=np.float64)
sens_2ch = sensors.SensorsEEG(
    labels=np.array(["postcentral-rh", "precentral-rh"]),
    locations=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
)
sens_2ch.configure()
mon_fit = monitors.EEG(
    period=PERIOD_MS,
    sensors=sens_2ch,
    reference=None,
    projection=projections.ProjectionSurfaceEEG(projection_data=G_mon_2ch),
    obsnoise=None,
)
mon_fit._gain = G_mon_2ch.copy()

# Construct MNE Evoked beta-envelope carrier from the REAL empirical somato S1-R & M1-R envelopes
# Note: |Hilbert(A_emp(t) * cos(2*pi*20*t))| == A_emp(t), and w_phase=0 makes loss 100% phase-invariant!
carrier_20hz = np.cos(2.0 * np.pi * 20.0 * t_ep)
emp_carrier_evoked = mne.EvokedArray(
    np.vstack([
        BASE_BETA_AMP * emp_s1_ratio * carrier_20hz,
        BASE_BETA_AMP * emp_m1_ratio * carrier_20hz,
    ]),
    mne.create_info(["postcentral-rh", "precentral-rh"], sfreq=SFREQ, ch_types="eeg"),
    tmin=float(t_ep[0]),
    verbose=False,
)
target_erd_ers = envelope_target_from_mne(
    emp_carrier_evoked,
    monitor_idx=0,
    w_env=1.0,
    w_phase=0.0,
    weight=4e4,
)

# Deliberately mismatched initial guess (weak drive, slow rebound, heavy damping).
# A weak biophysical GaussianPrior on thalamus.beta breaks VPL/TRN loop-damping
# collinearity (|g| + beta) so the MAP estimate stays strictly inside the bounds.
net_fit = make_corticothalamic_mosaic(d_tha=0.0020, g_tha=-1.20, beta_tha=1.20, stim_amp=3.0)
prob_fit = FitProblem(
    net_fit,
    targets=[target_erd_ers],
    params=[
        FitParameter("thalamus.stim.0.scale", initial=0.30, bounds=(0.10, 3.00)),
        FitParameter("thalamus.d", initial=0.0020, bounds=(0.0012, 0.0080)),
        FitParameter("thalamus.g", initial=-1.20, bounds=(-2.50, -0.15)),
        FitParameter("thalamus.beta", initial=1.20, bounds=(0.04, 2.50)),
    ],
    priors=[GaussianPrior("thalamus.beta", mean=0.25, std=0.55)],
    monitors=[mon_fit],
    simulation_length=SIM_LENGTH_MS,
    burn_in=SIM_BURN_IN_MS,
    initial_states=[X0_CTX, X0_THA, X0_REF],
)

z_init = prob_fit.initial_z()
loss_init = float(prob_fit.evaluate(z_init, compute_grad=False).loss)
y_init_4d = prob_fit.predict(z_init)[0][1]

t_fit0 = time.perf_counter()
fit_res = ScipyOptimizer("L-BFGS-B", maxiter=55).run(prob_fit)
t_fit = time.perf_counter() - t_fit0
y_fit_4d = prob_fit.predict(fit_res.z)[0][1]


def _beta_envelope_metrics(sig_1d: np.ndarray):
    env_bp = np.abs(hilbert(sosfiltfilt(sos_beta, sig_1d)))
    ratio = env_bp / np.maximum(env_bp[t_base_mask].mean(), 1e-12)
    db = 20.0 * np.log10(np.maximum(ratio, 1e-6))
    r = float(np.corrcoef(ratio, emp_s1_ratio)[0, 1])
    rmse = float(np.sqrt(np.mean((ratio - emp_s1_ratio) ** 2)))
    erd_db = float(db[t_erd_mask].min())
    ers_db = float(db[t_ers_mask].max())
    erd_ms = float(t_ep[t_erd_mask][int(np.argmin(db[t_erd_mask]))] * 1e3)
    ers_ms = float(t_ep[t_ers_mask][int(np.argmax(db[t_ers_mask]))] * 1e3)
    return ratio, db, r, rmse, erd_db, ers_db, erd_ms, ers_ms


init_rat, init_db, r_init, rmse_init, init_erd, init_ers, init_erd_ms, init_ers_ms = _beta_envelope_metrics(
    y_init_4d[:, 0, 0, 0]
)
fit_rat, fit_db, r_fit, rmse_fit, fit_erd, fit_ers, fit_erd_ms, fit_ers_ms = _beta_envelope_metrics(
    y_fit_4d[:, 0, 0, 0]
)
fitted_params = {k: float(np.asarray(v).item()) for k, v in fit_res.params.items()}

print(
    f"[Part II] Corticothalamic Mosaic FitProblem ({t_fit:.2f} s):\n"
    f"  Loss : {loss_init:.4f} -> {fit_res.loss:.4f} ({loss_init / max(fit_res.loss, 1e-12):.2f}x reduction)\n"
    f"  Init : r = {r_init:.4f}, RMSE = {rmse_init:.4f}, "
    f"ERD = {init_erd:+.2f} dB @ {init_erd_ms:.0f} ms, ERS = {init_ers:+.2f} dB @ {init_ers_ms:.0f} ms\n"
    f"  Fit  : r = {r_fit:.4f}, RMSE = {rmse_fit:.4f}, "
    f"ERD = {fit_erd:+.2f} dB @ {fit_erd_ms:.0f} ms, ERS = {fit_ers:+.2f} dB @ {fit_ers_ms:.0f} ms\n"
    f"  Params: { {k: round(v, 4) for k, v in fitted_params.items()} }"
)

assert fit_res.loss < 0.65 * loss_init
assert r_fit > 0.76 and r_fit > r_init + 0.20
assert fit_erd < -0.8 and fit_ers > 2.0
assert 0.05 < fitted_params["thalamus.beta"] < 2.40

# %% [markdown]
# ## 4. Part III — Amortized Time-Frequency Inference (`stft_tokens` + `AttnMAFEstimator`) & `tvb_to_stc` Export
#
# Next we train TVB's Transformer-based conditional density estimator
# **`AttnMAFEstimator`** via `sample_prior_predictive` + `NPE(estimator="AttnMAF")`
# on our multi-rate corticothalamic `Mosaic` simulator over
# `(cortex.P, thalamus.d, thalamus.beta)`, conditioned directly on Part II's
# fitted `(thalamus.g, thalamus.stim_amp)` so MAP and SBI posteriors are
# compared on the exact same generative model.
#
# To ensure zero DC leakage, zero arbitrary amplitude rescaling, and exact
# domain parity between simulated Wilson-Cowan traces and real human MEG:
#
# 1. Both simulated and empirical (broadband `1–45 Hz`, demeaned) S1-R trials
#    are converted to **in-band beta (`12–28 Hz`, excluding `0 Hz` DC)**
#    baseline-referenced **dB STFT tokens** (`nperseg=16, noverlap=8` ->
#    30 frames x 2 wide Hann beta bins `[15.625, 23.4375] Hz`), living in the
#    exact same dimensionless dB ERD–ERS space.
# 2. Validate posterior recovery, shrinkage, and 90% SBC coverage on `32`
#    independent held-out simulations (reusing a single posterior draw batch).
# 3. Infer the real `somato` posterior directly from `stft_tokens_from_mne` of
#    the 111 broadband S1-R trials + 24-draw posterior predictive check (PPC),
#    and export inferred cortical beta ERD–ERS dynamics back to an
#    `mne.SourceEstimate` (`tvb_to_stc`) on `sub-01`'s 8,155-vertex surface.

# %%
t_sbi0 = time.perf_counter()

# 6-node SBI Mosaic conditioned directly on Part II's fitted (g_tha, stim_amp)
# (1000 ms settle + 500 ms baseline -> onset at 1500 ms, total 3000 ms)
SBI_G_THA = fitted_params["thalamus.g"]
SBI_STIM_AMP = 3.0 * fitted_params["thalamus.stim.0.scale"]
STFT_NPERSEG = 16
STFT_NOVERLAP = 8
STFT_HOP = STFT_NPERSEG - STFT_NOVERLAP
STFT_FMIN_HZ = 12.0
STFT_FMAX_HZ = 28.0

net_sbi = make_corticothalamic_mosaic(
    P_ctx=P_CTX_BASE,
    d_tha=fitted_params["thalamus.d"],
    g_tha=SBI_G_THA,
    beta_tha=fitted_params["thalamus.beta"],
    stim_amp=SBI_STIM_AMP,
    onset_ms=1500.0,
    include_dc_ref=False,
)
G_s1_only = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
sens_s1 = sensors.SensorsEEG(labels=np.array(["postcentral-rh"]), locations=np.array([[1.0, 0.0, 0.0]]))
sens_s1.configure()
mon_s1_sbi = monitors.EEG(
    period=PERIOD_MS,
    sensors=sens_s1,
    reference=None,
    projection=projections.ProjectionSurfaceEEG(projection_data=G_s1_only),
    obsnoise=None,
)
mon_s1_sbi._gain = G_s1_only.copy()

prior_sbi = BoxUniform(
    low=[1.72, 0.0018, 0.04],
    high=[1.92, 0.0065, 0.85],
    names=["cortex.P", "thalamus.d", "thalamus.beta"],
)
fp_stft = FeaturePipeline(
    ["stft_tokens"],
    fs=SFREQ,
    stft_win_samples=STFT_NPERSEG,
    stft_hop_samples=STFT_HOP,
    stft_f_max_hz=40.0,
    burn_in_ms=1000.0,
)

bank_train = sample_prior_predictive(
    net_sbi,
    prior_sbi,
    feature_pipeline=fp_stft,
    n_sims=512,
    chunk_size=128,
    simulation_length=3000.0,
    monitors=[mon_s1_sbi],
    backend="cpp",
    seed=42,
)

# Symmetric in-band (12-28 Hz, zero DC bin!) baseline-referenced dB STFT tokens
stft_freqs_all = np.arange(bank_train.features.shape[-1], dtype=np.float64) * (SFREQ / float(STFT_NPERSEG))
stft_beta_mask = (stft_freqs_all >= STFT_FMIN_HZ - 1e-9) & (stft_freqs_all <= STFT_FMAX_HZ + 1e-9)
stft_beta_freqs = stft_freqs_all[stft_beta_mask]
assert stft_beta_freqs[0] > 0.0, "DC (0 Hz) bin must be excluded from STFT tokens"

n_stft_frames = bank_train.features.shape[1]
frame_centers_s = float(t_ep[0]) + (
    np.arange(n_stft_frames, dtype=np.float64) * STFT_HOP + 0.5 * (STFT_NPERSEG - 1)
) / SFREQ
stft_base_frames = frame_centers_s < -0.05
assert int(np.sum(stft_base_frames)) >= 4


def _log10_stft_to_beta_db(log10_tokens: np.ndarray, *, slice_beta: bool = True) -> np.ndarray:
    """Convert log10 STFT tokens into dimensionless baseline-referenced beta dB tokens."""
    sub = log10_tokens[..., stft_beta_mask] if slice_beta else log10_tokens
    base_ref = sub[..., stft_base_frames, :].mean(axis=-2, keepdims=True)
    return np.ascontiguousarray(10.0 * (sub - base_ref), dtype=np.float32)


train_tokens_db = _log10_stft_to_beta_db(bank_train.features, slice_beta=True)

npe_attn = NPE(
    estimator="AttnMAF",
    estimator_kwargs={
        "seq_len": int(train_tokens_db.shape[1]),
        "token_dim": int(train_tokens_db.shape[2]),
        "d_model": 24,
        "n_heads": 4,
        "enc_blocks": 2,
        "flow_blocks": 4,
        "hidden_dims": (32, 32),
    },
    backend="cpp",
)
npe_attn.fit(prior_sbi, bank_train.theta, train_tokens_db, n_epochs=100, batch_size=64, lr=2e-3, seed=42)
post_attn = npe_attn.to_datatype(param_names=prior_sbi.names)
t_sbi_train = time.perf_counter() - t_sbi0

# Held-out SBC & posterior shrinkage diagnostic (32 independent simulations, single draw pass)
N_VAL = 32
val_bank = sample_prior_predictive(
    net_sbi,
    prior_sbi,
    feature_pipeline=fp_stft,
    n_sims=N_VAL,
    chunk_size=N_VAL,
    simulation_length=3000.0,
    monitors=[mon_s1_sbi],
    backend="cpp",
    seed=999,
)
val_tokens_db = _log10_stft_to_beta_db(val_bank.features, slice_beta=True)
val_post_samples = np.stack(
    [
        infer_posterior(
            post_attn, val_tokens_db[i], n_samples=200, seed=500 + i, backend="cpp"
        ).samples
        for i in range(N_VAL)
    ],
    axis=0,
)
prior_std = (prior_sbi.high - prior_sbi.low) / np.sqrt(12.0)
val_shrink, val_zscore = shrinkage_zscore(val_post_samples, val_bank.theta, prior_std)
val_cov = central_coverage(val_post_samples, val_bank.theta, levels=(0.5, 0.9))

sbi_metrics = {}
print(
    f"[Part III] AttnMAF trained on {train_tokens_db.shape[0]} sims "
    f"(dB STFT tokens={train_tokens_db.shape[1:]}, freqs={stft_beta_freqs.tolist()} Hz) in {t_sbi_train:.2f} s:"
)
for j, pname in enumerate(prior_sbi.names):
    r_rec = float(np.corrcoef(val_bank.theta[:, j], val_post_samples[:, :, j].mean(axis=1))[0, 1])
    sh_mean = float(val_shrink[:, j].mean())
    z_abs = float(np.abs(val_zscore[:, j]).mean())
    cov90 = float(val_cov[1, j])
    sbi_metrics[pname] = dict(corr=r_rec, shrinkage=sh_mean, abs_z=z_abs, cov90=cov90)
    print(
        f"  {pname:14s}: r = {r_rec:.3f}, shrinkage = {sh_mean:.3f}, "
        f"|z| = {z_abs:.2f}, 90% cov = {cov90:.2f}"
    )

assert all(m["corr"] > 0.85 for m in sbi_metrics.values())
assert all(m["shrinkage"] > 0.65 for m in sbi_metrics.values())

# %% [markdown]
# ### Posterior Inference on Real `somato` via `stft_tokens_from_mne` + Posterior Predictive Check
#
# We extract matching `(30, 2)` in-band (`12–28 Hz`, zero DC) baseline-referenced
# dB STFT tokens directly from the 111 real `somato` contralateral S1
# (`postcentral-rh`) broadband (`1–45 Hz`) demeaned source trials via
# `stft_tokens_from_mne(..., nperseg=16, noverlap=8, fmin=12.0, fmax=28.0)`,
# draw `500` posterior samples from `AttnMAF`, and run a 24-draw posterior
# predictive check (PPC) through the multi-rate Mosaic simulator.

# %%
# Real 111-trial broadband (1-45 Hz) demeaned S1-R trials -> exact same dB STFT space (no DC injection!)
sos_broadband = butter(4, [1.0 / (0.5 * SFREQ), 45.0 / (0.5 * SFREQ)], btype="bandpass", output="sos")
s1_real_bb_trials = sosfiltfilt(sos_broadband, src_epochs[:, idx_s1_rh, :], axis=-1)
s1_real_bb_trials = s1_real_bb_trials - s1_real_bb_trials.mean(axis=-1, keepdims=True)
s1_real_epochs_mne = mne.EpochsArray(
    s1_real_bb_trials[:, np.newaxis, :],
    mne.create_info(["postcentral-rh"], sfreq=SFREQ, ch_types="eeg"),
    tmin=float(t_ep[0]),
    verbose=False,
)
emp_tokens_trials_lin, emp_frame_t, emp_freqs_sel = stft_tokens_from_mne(
    s1_real_epochs_mne,
    nperseg=STFT_NPERSEG,
    noverlap=STFT_NOVERLAP,
    fmin=STFT_FMIN_HZ,
    fmax=STFT_FMAX_HZ,
    log_power=False,
    return_meta=True,
)
np.testing.assert_allclose(emp_freqs_sel, stft_beta_freqs, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(
    emp_frame_t - emp_frame_t[0], frame_centers_s - frame_centers_s[0], rtol=1e-12, atol=1e-12
)
assert np.array_equal(emp_frame_t < -0.05, stft_base_frames)

# Trial-averaged linear in-band PSD -> log10 -> identical baseline-referenced dB transform
emp_tokens_log = np.log10(np.maximum(emp_tokens_trials_lin.mean(axis=0), 1e-12))
emp_tokens_obs = _log10_stft_to_beta_db(emp_tokens_log, slice_beta=False)
assert emp_tokens_trials_lin.shape == (n_trials,) + train_tokens_db.shape[1:]
assert emp_tokens_obs.shape == train_tokens_db.shape[1:]

emp_post_res = infer_posterior(post_attn, emp_tokens_obs, n_samples=500, seed=2026, backend="cpp")
emp_samples = emp_post_res.samples  # (500, 3)
emp_post_mean = emp_samples.mean(axis=0)
emp_post_std = emp_samples.std(axis=0)
print(
    "[Part III] Real 111-trial somato AttnMAF posterior mean +/- sd:\n"
    + "\n".join(
        f"  {n:14s}: {m:.4f} +/- {s:.4f} "
        f"(5-95% CI: [{np.percentile(emp_samples[:, j], 5):.4f}, {np.percentile(emp_samples[:, j], 95):.4f}])"
        for j, (n, m, s) in enumerate(zip(prior_sbi.names, emp_post_mean, emp_post_std))
    )
)
# Ensure empirical posterior stays cleanly in the interior of the prior (no boundary saturation)
for j, pname in enumerate(prior_sbi.names):
    lo_j, hi_j = float(prior_sbi.low[j]), float(prior_sbi.high[j])
    span_j = hi_j - lo_j
    assert lo_j + 0.03 * span_j < emp_post_mean[j] < hi_j - 0.03 * span_j, (
        f"Posterior mean for {pname} ({emp_post_mean[j]:.4f}) saturated prior wall [{lo_j}, {hi_j}]"
    )

# Posterior predictive check: simulate 24 posterior draws through our multi-rate Mosaic!
rng_ppc = np.random.default_rng(123)
ppc_idx = rng_ppc.choice(emp_samples.shape[0], size=24, replace=False)
ppc_curves_db = []
ppc_curves_ratio = []
for k in ppc_idx:
    p_k, d_k, b_k = [float(np.clip(emp_samples[k, j], prior_sbi.low[j], prior_sbi.high[j])) for j in range(3)]
    net_k = make_corticothalamic_mosaic(
        P_ctx=p_k, d_tha=d_k, g_tha=SBI_G_THA, beta_tha=b_k, stim_amp=SBI_STIM_AMP,
        onset_ms=1500.0, include_dc_ref=False,
    )
    prob_k = FitProblem(
        net_k,
        targets=[
            envelope_target_from_mne(
                mne.EvokedArray(
                    np.zeros((1, n_times)),
                    mne.create_info(["S1-R"], SFREQ, "eeg"),
                    verbose=False,
                )
            )
        ],
        params=[FitParameter("thalamus.d")],
        monitors=[mon_s1_sbi],
        simulation_length=3000.0,
        burn_in=1000.0,
        initial_states=[X0_CTX, X0_THA],
    )
    yk = prob_k.predict(prob_k.initial_z())[0][1][:, 0, 0, 0]
    rat_k, db_k, *_ = _beta_envelope_metrics(yk)
    ppc_curves_ratio.append(rat_k)
    ppc_curves_db.append(db_k)

ppc_curves_db = np.asarray(ppc_curves_db, dtype=np.float64)
ppc_curves_ratio = np.asarray(ppc_curves_ratio, dtype=np.float64)
ppc_med_db = np.median(ppc_curves_db, axis=0)
ppc_lo_db = np.percentile(ppc_curves_db, 5.0, axis=0)
ppc_hi_db = np.percentile(ppc_curves_db, 95.0, axis=0)
r_ppc = float(np.corrcoef(np.median(ppc_curves_ratio, axis=0), emp_s1_ratio)[0, 1])
ppc_erd_db = float(ppc_med_db[t_erd_mask].min())
ppc_ers_db = float(ppc_med_db[t_ers_mask].max())
print(
    f"[Part III] Real somato PPC (24 draws): r = {r_ppc:.4f}, "
    f"ERD = {ppc_erd_db:+.2f} dB, ERS = {ppc_ers_db:+.2f} dB"
)
assert ppc_erd_db < -0.8 and ppc_ers_db > 1.5 and r_ppc > 0.55

# %% [markdown]
# ### Export Inferred Cortical Beta ERD–ERS Activity Back to `mne.SourceEstimate` (`tvb_to_stc`)
#
# We simulate all 4 bilateral sensorimotor parcels at the fitted/inferred
# parameters, embed their cortical beta ERD–ERS dB trajectories into `sub-01`'s
# 68 `aparc` parcels, and export them as a full 8,155-vertex `mne.SourceEstimate`
# via `tvb_to_stc` — confirming peak ERD–ERS contrast in `postcentral-rh`!

# %%
# Simulate all 6 nodes (4 bilateral sensorimotor parcels + 2 thalamic nuclei) at the fitted solution
net_export = make_corticothalamic_mosaic(
    d_tha=fitted_params["thalamus.d"],
    g_tha=fitted_params["thalamus.g"],
    beta_tha=fitted_params["thalamus.beta"],
    stim_amp=3.0 * fitted_params["thalamus.stim.0.scale"],
    onset_ms=STIM_ONSET_MS,
    include_dc_ref=False,
)
prob_export = FitProblem(
    net_export,
    targets=[
        envelope_target_from_mne(
            mne.EvokedArray(
                np.zeros((6, n_times)),
                mne.create_info(["S1R", "M1R", "S1L", "M1L", "VR", "VL"], SFREQ, "eeg"),
                verbose=False,
            )
        )
    ],
    params=[FitParameter("thalamus.d")],
    monitors=[monitors.TemporalAverage(period=PERIOD_MS)],
    simulation_length=SIM_LENGTH_MS,
    burn_in=SIM_BURN_IN_MS,
    initial_states=[X0_CTX, X0_THA],
)
y_export = prob_export.predict(prob_export.initial_z())[0][1]  # (250, 1, 6, 1)

# Embed 4 fitted sensorimotor parcel beta dB envelopes into the 68-parcel aparc TVB array
cortical_db_68 = np.zeros((n_times, 1, len(labels_cort), 1), dtype=np.float64)
sm_indices = [idx_s1_rh, idx_m1_rh, idx_s1_lh, idx_m1_lh]
for node_i, parc_idx in enumerate(sm_indices):
    _, db_i, *_ = _beta_envelope_metrics(y_export[:, 0, node_i, 0])
    cortical_db_68[:, 0, parc_idx, 0] = db_i

stc_inferred = tvb_to_stc(
    (t_ep * 1e3, cortical_db_68),
    src=fwd["src"],
    labels=labels_cort,
    subject="01",
    tmin=float(t_ep[0]),
    sfreq=SFREQ,
)
assert isinstance(stc_inferred, mne.SourceEstimate)
assert stc_inferred.data.shape == (fwd["nsource"], n_times)
assert np.all(np.isfinite(stc_inferred.data))

# Verify exported SourceEstimate preserves peak beta ERS in right postcentral S1
stc_parc_ts = mne.extract_label_time_course(
    stc_inferred, labels_cort, fwd["src"], mode="mean", verbose=False
)
stc_top_idx = int(np.argmax(stc_parc_ts[:, t_ers_mask].max(axis=1)))
print(
    f"[Part III] Exported mne.SourceEstimate: shape={stc_inferred.data.shape}, "
    f"tmin={stc_inferred.tmin:.2f} s, peak ERS parcel={label_names[stc_top_idx]} "
    f"({stc_parc_ts[stc_top_idx, t_ers_mask].max():+.2f} dB)"
)
assert label_names[stc_top_idx] in ("postcentral-rh", "precentral-rh")

# %% [markdown]
# ## 5. Publication-Quality 6-Panel Summary Figure

# %%
plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=150)
fig.suptitle(
    "Somatosensory Mu/Beta ERD–ERS on Real BIDS mne.datasets.somato -> Multi-Rate Mosaic Fit & AttnMAF SBI",
    fontsize=12.5,
    fontweight="bold",
    y=0.985,
)

# Panel A: Real BIDS somato Morlet TFR (6-35 Hz) at peak sensorimotor gradiometer
ax = axes[0, 0]
tfr_plot = tfr_db[top_ch_idx]
vmax = max(abs(float(np.percentile(tfr_plot, 2))), abs(float(np.percentile(tfr_plot, 98))), 4.0)
im = ax.pcolormesh(
    t_ep * 1e3,
    tfr_grad.freqs,
    tfr_plot,
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    shading="auto",
)
ax.axvline(0.0, color="k", ls="--", lw=1.1, alpha=0.8)
ax.axhline(BETA_BAND[0], color="#1b5e20", ls=":", lw=1.1)
ax.axhline(BETA_BAND[1], color="#1b5e20", ls=":", lw=1.1)
ax.text(
    1020,
    20.0,
    "Beta\n15–25 Hz",
    color="white",
    fontsize=7.8,
    fontweight="bold",
    va="center",
    bbox=dict(facecolor="black", alpha=0.45, pad=2.0, edgecolor="none"),
)
ax.set_title(f"A. Real BIDS somato Morlet TFR ({top_ch_name})")
ax.set_xlabel("Time relative to median-nerve pulse (ms)")
ax.set_ylabel("Frequency (Hz)")
cb = fig.colorbar(im, ax=ax, pad=0.02)
cb.set_label("Power (dB vs baseline)")

# Panel B: Top-10 aparc cortical parcels by ForwardOperator dSPM beta ERD->ERS contrast
ax = axes[0, 1]
top10 = top_parcels[:10][::-1]
y_pos = np.arange(len(top10))
bar_colors = [
    "#c62828" if label_names[i] in ("postcentral-rh", "precentral-rh") else "#546e7a"
    for i in top10
]
ax.barh(y_pos, parcel_contrast[top10], color=bar_colors, alpha=0.88, edgecolor="none")
ax.set_yticks(y_pos)
ax.set_yticklabels([label_names[i] for i in top10], fontsize=8.3)
ax.set_xlabel("Beta ERD→ERS contrast (dB)")
ax.set_title("B. Cortical Localization (sub-01 ForwardOperator dSPM)")
for k_bar, idx_p in enumerate(top10):
    ax.text(
        parcel_contrast[idx_p] + 0.12,
        k_bar,
        f"{parcel_contrast[idx_p]:.1f} dB",
        va="center",
        fontsize=7.6,
    )
ax.set_xlim(0.0, float(parcel_contrast[top_parcels[0]]) * 1.22)

# Panel C: Part II - Multi-rate Corticothalamic Mosaic FitProblem (envelope_phase)
ax = axes[0, 2]
ax.axvspan(100, 500, color="#1565c0", alpha=0.08, label="ERD window (100–500 ms)")
ax.axvspan(500, 1200, color="#c62828", alpha=0.08, label="ERS rebound (500–1200 ms)")
ax.axhline(0.0, color="0.5", ls=":", lw=0.9)
ax.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.7)
ax.plot(t_ep * 1e3, emp_s1_db, color="k", lw=2.2, label="Real somato S1-R (dSPM)")
ax.plot(t_ep * 1e3, init_db, color="#90a4ae", lw=1.4, ls="--", label=f"Init Mosaic (r={r_init:.2f})")
ax.plot(t_ep * 1e3, fit_db, color="#d84315", lw=2.0, label=f"Fitted Mosaic (r={r_fit:.2f})")
ax.set_title("C. Multi-Rate Mosaic Fit (envelope_phase)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Beta 15–25 Hz Envelope (dB)")
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", ncol=1)
ax.set_xlim(-450, 1400)
ax.set_ylim(-3.5, 5.8)

# Panel D: Part III - Real somato Posterior Predictive Check from AttnMAF
ax = axes[1, 0]
ax.axhline(0.0, color="0.5", ls=":", lw=0.9)
ax.axvline(0.0, color="k", ls="--", lw=1.0, alpha=0.7)
ax.fill_between(
    t_ep * 1e3, ppc_lo_db, ppc_hi_db, color="#2e7d32", alpha=0.22, label="AttnMAF PPC 5–95% CI"
)
ax.plot(t_ep * 1e3, ppc_med_db, color="#1b5e20", lw=2.0, label=f"AttnMAF PPC median (r={r_ppc:.2f})")
ax.plot(t_ep * 1e3, emp_s1_db, color="k", lw=2.0, ls="--", label="Real somato S1-R")
ax.set_title("D. AttnMAF Posterior Predictive Check (dB STFT 12–28 Hz)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Beta 15–25 Hz Envelope (dB)")
ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
ax.set_xlim(-450, 1400)
ax.set_ylim(-3.5, 5.8)

# Panel E: Part III - Real-data AttnMAF marginal posteriors (normalized to prior [0, 1])
ax = axes[1, 1]
param_colors = ["#1565c0", "#ef6c00", "#6a1b9a"]
param_labels_short = ["cortex.P\n(S1 excit.)", "thalamus.d\n(rebound rate)", "thalamus.beta\n(TRN damp.)"]
norm_samples = (emp_samples - prior_sbi.low[None, :]) / (prior_sbi.high - prior_sbi.low)[None, :]
norm_samples = np.clip(norm_samples, 0.0, 1.0)
parts = ax.violinplot(
    [norm_samples[:, j] for j in range(3)],
    positions=[0, 1, 2],
    showmeans=True,
    showextrema=False,
    widths=0.65,
)
for j, pc in enumerate(parts["bodies"]):
    pc.set_facecolor(param_colors[j])
    pc.set_alpha(0.65)
parts["cmeans"].set_color("k")
parts["cmeans"].set_linewidth(1.8)
# Overlay FitProblem point estimates for thalamus.d and thalamus.beta
fit_overlay = {
    0: (P_CTX_BASE - prior_sbi.low[0]) / (prior_sbi.high[0] - prior_sbi.low[0]),
    1: (fitted_params["thalamus.d"] - prior_sbi.low[1]) / (prior_sbi.high[1] - prior_sbi.low[1]),
    2: (fitted_params["thalamus.beta"] - prior_sbi.low[2]) / (prior_sbi.high[2] - prior_sbi.low[2]),
}
ax.scatter(
    [0, 1, 2],
    [fit_overlay[j] for j in range(3)],
    color="#d50000",
    marker="D",
    s=42,
    zorder=5,
    label="Part II MAP / Fixed P",
)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(param_labels_short)
ax.set_ylim(-0.08, 1.15)
ax.set_ylabel("Normalized Prior Support [0, 1]")
ax.set_title("E. Real somato Posteriors (AttnMAF vs FitProblem)")
ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
for j in range(3):
    ax.text(
        j,
        1.03,
        f"{emp_post_mean[j]:.3g}±{emp_post_std[j]:.2g}",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=param_colors[j],
        fontweight="bold",
    )

# Panel F: Part III - Held-out AttnMAF recovery & SBC calibration diagnostic (32 sims)
ax = axes[1, 2]
ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
val_pred_mean = val_post_samples.mean(axis=1)
for j, pname in enumerate(prior_sbi.names):
    lo_j, hi_j = float(prior_sbi.low[j]), float(prior_sbi.high[j])
    x_true_n = (val_bank.theta[:, j] - lo_j) / (hi_j - lo_j)
    y_hat_n = (val_pred_mean[:, j] - lo_j) / (hi_j - lo_j)
    m = sbi_metrics[pname]
    ax.scatter(
        x_true_n,
        y_hat_n,
        s=26,
        alpha=0.82,
        color=param_colors[j],
        label=f"{pname}: r={m['corr']:.2f}, sh={m['shrinkage']:.2f}, c90={m['cov90']:.2f}",
    )
ax.set_xlim(-0.04, 1.04)
ax.set_ylim(-0.04, 1.04)
ax.set_xlabel("True Parameter (normalized)")
ax.set_ylabel("AttnMAF Posterior Mean (normalized)")
ax.set_title("F. Held-Out SBI Recovery & Shrinkage (N=32)")
ax.legend(loc="lower right", frameon=False, fontsize=7.4)

fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
fig.savefig(FIG_PATH, dpi=150)
plt.close(fig)

total_elapsed = time.perf_counter() - t_demo_start
print(f"\nSaved figure -> {FIG_PATH}")
print(f"Total demo wall-clock runtime: {total_elapsed:.2f} s")
