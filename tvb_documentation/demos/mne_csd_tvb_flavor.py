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
# # Resting-State Whole-Brain Autodiff DCM-CSD -> Nonlinear TVB Simulation (TVB-User Flavor)
#
# This demo walks a **TVB user** end-to-end from empirical human resting-state
# scalp EEG to a fitted, delayed whole-brain **`JansenRit`** neural mass model
# and forward into full nonlinear stochastic C++ simulation + MNE spectral,
# coherence, and topographic analysis:
#
# 1. **Empirical EEG & `fsaverage` Head Model**: Load real eyes-closed resting
#    EEG (`eegbci` subject `S001`, run `R02`, 10-20 montage), build a 3-shell
#    `fsaverage` BEM `mne.Forward`, and parcellate into the `68` cortical regions
#    of FreeSurfer's `aparc` (Desikan-Killiany) atlas.
# 2. **Structural Connectome & Fused Forward Operator**: Build a configured TVB
#    `Connectivity` via `connectivity_from_mne(..., latent_connectome=...)`
#    (using the cached CAP `20atlas` `LatentConnectome` with graceful fallback)
#    and an average-referenced `ForwardOperator` via `forward_operator_from_mne`.
# 3. **Differentiable Whole-Brain DCM-CSD (`CSDFitProblem`)**: Compute empirical
#    multitaper cross-spectral density (`csd_from_mne`) and fit a delayed
#    68-region `JansenRit` model (pyramidal PSP readout `y1 - y2`) jointly over
#    excitability (`model.mu`), synaptic time-constants (`model.a`, `model.b`),
#    long-range coupling (`coupling.a`), conduction speed (`cv`), and colored
#    $1/f^\alpha$ innovation/observation noise using exact reverse-mode adjoint
#    resolvent gradients + implicit-function-theorem equilibrium sensitivities.
# 4. **Nonlinear Stochastic C++ Simulation & MNE Side-by-Side Analysis**: Plug
#    the fitted parameters into `tvb.simulator.Simulator(..., backend="cpp")`
#    with `fwd_op.to_tvb_monitor(...)`, convert the simulated EEG into an
#    `mne.io.RawArray` via `tvb_to_raw`, and compare empirical, linearized
#    DCM-CSD, and nonlinear simulated recordings with `raw.compute_psd`,
#    `mne_connectivity.spectral_connectivity_epochs`, and `mne.viz.plot_topomap`.

# %% [markdown]
# ## 1. Environment setup and imports
#
# Notice we cap BLAS thread count to `1` before importing `numpy`/`scipy` so
# per-frequency `408 x 408` complex LU solves (`6` Jansen-Rit states $\times$
# `68` cortical parcels) run without multi-thread oversubscription overhead.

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
from mne_connectivity import spectral_connectivity_epochs

from tvb.mne import (
    LatentConnectome,
    connectivity_from_mne,
    csd_from_mne,
    forward_operator_from_mne,
    tvb_to_raw,
)
from tvb.simulator import coupling, integrators, models, noise, simulator
from tvb.simulator.fit import (
    CSDFitProblem,
    FitParameter,
    GaussianPrior,
    ScipyOptimizer,
    csd_to_coherence,
    csd_to_psd,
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
# ## 2. Load real eyes-closed resting EEG & build the `fsaverage` BEM forward model
#
# We load PhysioNet EEGBCI subject 1, run 2 (`S001R02.edf`, 1 minute of
# eyes-closed resting EEG at `160 Hz`), standardize channel names, apply the
# `standard_1005` montage, bandpass-filter `1-40 Hz`, and select the classic
# 19-channel international 10-20 scalp array (`Fp1..O2`) for fast BEM forward
# assembly and clean scalp topomaps while retaining the full 68-region `aparc`
# whole-brain connectome.

# %%
STANDARD_10_20 = [
    "Fp1", "Fp2",
    "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
]

t0 = time.perf_counter()
edf_paths = eegbci.load_data(subjects=1, runs=[2], update_path=False, verbose=False)
raw_emp = mne.io.read_raw_edf(edf_paths[0], preload=True, verbose=False)
eegbci.standardize(raw_emp)
raw_emp.set_montage("standard_1005", verbose=False)
raw_emp.filter(1.0, 40.0, verbose=False)
raw_emp.pick(STANDARD_10_20)

fs_dir = fetch_fsaverage(verbose=False)
subjects_dir = fs_dir.parent
src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
bem = mne.read_bem_solution(
    fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", verbose=False
)
labels = mne.read_labels_from_annot(
    "fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
)

fwd = mne.make_forward_solution(
    raw_emp.info,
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
    f"Loaded S001R02 ({raw_emp.times[-1]:.1f} s, {len(raw_emp.ch_names)} ch @ "
    f"{raw_emp.info['sfreq']:.0f} Hz) & fsaverage 3-shell BEM forward in "
    f"{time.perf_counter() - t0:.2f} s"
)

# %% [markdown]
# ## 3. Assemble TVB `Connectivity` and average-referenced `ForwardOperator`
#
# `connectivity_from_mne` aligns the cached CAP `20atlas` `LatentConnectome`
# (Desikan-Killiany `aparc`, dropping the medial-wall slots) to the `68`
# cortical MNE labels. Note that `crosscoder_20atlas_stopgap.npz` is a temporary
# stopgap lacking verified ROI LUTs (`labels__{i}`) and tract-length views, so
# `tract_lengths` fall back to Euclidean inter-centroid distances and exact
# edge-to-label alignment awaits verified `tvb-cap` LUTs. `forward_operator_from_mne`
# fuses area-weighted cortical normal reduction with common-average referencing
# (`reference="average"`). We set `dipole_scale=1e-7` (`A·m` per unit TVB `mV`
# pyramidal PSP) so simulated sensor potentials land directly in physiological
# microvolt-range SI Volts.

# %%
try:
    latent_conn = LatentConnectome.from_default_cache("20atlas")
    conn_source = "CAP 20atlas LatentConnectome"
except FileNotFoundError:
    latent_conn = None
    conn_source = "distance-decaying fallback"

conn = connectivity_from_mne(
    src,
    labels,
    latent_connectome=latent_conn,
    parc="aparc",
    normalize_weights="region",
    speed=6.0,
)
fwd_op = forward_operator_from_mne(
    fwd,
    labels=labels,
    info=raw_emp.info,
    reference="average",
    reduction="area_weighted_normal",
    dipole_scale=1e-7,
)
assert conn.number_of_regions == 68
assert fwd_op.gain.shape == (len(STANDARD_10_20), 68)
print(
    f"Connectivity ({conn_source}): {conn.number_of_regions} regions, "
    f"tract lengths [{conn.tract_lengths.min():.1f}, {conn.tract_lengths.max():.1f}] mm | "
    f"ForwardOperator gain shape={fwd_op.gain.shape}"
)

# %% [markdown]
# ## 4. Extract empirical multitaper CSD in the fused observation space
#
# `csd_from_mne(..., forward_op=fwd_op)` automatically orders channels to match
# `fwd_op.ch_names` and projects the sensor CSD through the exact common-average
# reference operator $O S_{\text{raw}}(\omega) O^\top$. We subsample the `0.5 Hz`
# multitaper grid by `2` to a crisp `1.0 Hz` grid spanning `4-30 Hz` (`27` bins,
# including `10.0 Hz`) and work in $\mu\text{V}^2/\text{Hz}$ (`scale_uV = 1e6`)
# during optimization so spectral magnitudes are $\mathcal{O}(1\text{-}10^3)$,
# cleanly above numerical floors.

# %%
epochs_emp = mne.make_fixed_length_epochs(
    raw_emp, duration=2.0, preload=True, proj=False, verbose=False
)
freqs_full, csd_full = csd_from_mne(
    epochs_emp,
    fmin=4.0,
    fmax=30.0,
    method="multitaper",
    forward_op=fwd_op,
    bandwidth=2.5,
    verbose=False,
)
# 1.0 Hz grid (4, 5, ..., 30 Hz) -> 27 bins
sl = slice(None, None, 2)
freqs_fit = freqs_full[sl]
csd_emp_si = csd_full[sl]

SCALE_UV = 1e6
csd_emp_uV = csd_emp_si * (SCALE_UV ** 2)
gain_uV = fwd_op.gain * SCALE_UV
psd_emp_uV = csd_to_psd(csd_emp_uV)

alpha_mask = (freqs_fit >= 8.0) & (freqs_fit <= 13.0)
emp_peak_hz = float(freqs_fit[np.argmax(psd_emp_uV.mean(axis=1))])
print(
    f"Empirical CSD: {freqs_fit.size} freqs [{freqs_fit[0]:.1f}..{freqs_fit[-1]:.1f}] Hz, "
    f"shape={csd_emp_uV.shape}, peak={emp_peak_hz:.1f} Hz"
)

# %% [markdown]
# ## 5. Fit delayed 68-region `JansenRit` DCM-CSD (`y1 - y2` pyramidal PSP)
#
# In the Jansen-Rit cortical column, the scalp EEG dipole is proportional to the
# net pyramidal postsynaptic potential `y1 - y2` (`obs_weights={1: 1.0, 2: -1.0}`),
# driven by afferent noise entering the excitatory pyramidal velocity state `y4`
# (`noise_svars=[4]`). Initializing on the upper damped-alpha focus branch
# ($\mu \approx 0.60\,\text{ms}^{-1}$, just above the supercritical Hopf
# bifurcation in TVB's `JansenRit` parameterization) gives a stable 68-node
# equilibrium with a natural $\sim 10\,\text{Hz}$ damped resonance.

# %%
jr_init = models.JansenRit(
    mu=np.array([0.60]),
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.10]),
    b=np.array([0.05]),
)
jr_init.configure()

# Warm initial guess in the upper-branch stable alpha-focus basin
x_init_jr = np.zeros((6, conn.number_of_regions, 1), dtype=np.float64)
x_init_jr[0, :, 0] = 0.2
x_init_jr[1, :, 0] = 24.0
x_init_jr[2, :, 0] = 16.0

prob_jr = CSDFitProblem(
    jr_init,
    connectivity=conn,
    freqs_hz=freqs_fit,
    target_csd=csd_emp_uV,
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

ev_init = prob_jr.evaluate(prob_jr.initial_z(), compute_grad=False)
t_fit = time.perf_counter()
res_jr = ScipyOptimizer("L-BFGS-B", maxiter=30).run(prob_jr)
fit_elapsed = time.perf_counter() - t_fit
ev_fit = prob_jr.evaluate(res_jr.z, compute_grad=False)

_, csd_pred_uV = prob_jr.predict(res_jr.z)
psd_pred_uV = csd_to_psd(csd_pred_uV)
pred_peak_hz = float(freqs_fit[np.argmax(psd_pred_uV.mean(axis=1))])
log_psd_corr = float(
    np.corrcoef(np.log(psd_emp_uV.mean(axis=1)), np.log(psd_pred_uV.mean(axis=1)))[0, 1]
)

fitted = {k: float(np.asarray(v).ravel()[0]) for k, v in res_jr.params.items()}
print(
    f"\nJansenRit DCM-CSD fit ({fit_elapsed:.2f} s): "
    f"total loss {ev_init.loss:.4f} -> {res_jr.loss:.4f} "
    f"(data {ev_init.data_loss:.4f} -> {ev_fit.data_loss:.4f})"
)
for k, v in fitted.items():
    print(f"  {k:16s} = {v:.5f}")
print(
    f"Spectral match: mean log-PSD r = {log_psd_corr:.4f} | "
    f"empirical peak = {emp_peak_hz:.1f} Hz, DCM-CSD peak = {pred_peak_hz:.1f} Hz"
)

assert np.all(np.isfinite(csd_pred_uV))
assert ev_fit.data_loss < 0.70 * ev_init.data_loss, (
    f"Expected >30% data loss drop, got {ev_init.data_loss:.4f} -> {ev_fit.data_loss:.4f}"
)
assert log_psd_corr > 0.85, f"Expected log-PSD corr > 0.85, got {log_psd_corr:.4f}"
assert abs(pred_peak_hz - emp_peak_hz) <= 2.5, (
    f"Alpha peak mismatch: emp={emp_peak_hz} Hz vs pred={pred_peak_hz} Hz"
)

# %% [markdown]
# ## 6. Full nonlinear stochastic TVB C++ simulation & MNE spectral/coherence analysis
#
# We now plug the fitted biophysical parameters (`mu`, `a`, `b`, `coupling.a`,
# `cv`) into TVB's full nonlinear stochastic delayed `Simulator(..., backend="cpp")`
# initialized at the exact full-horizon equilibrium `x*` with
# `fwd_op.to_tvb_monitor(period_ms=6.25)` (`dt = 0.25 ms`, exact `160 Hz`
# sampling matching EEGBCI). Because TVB's `HeunStochastic` integrator drives
# state `y4` with spectrally flat (white) Gaussian noise whereas the analytical
# DCM-CSD model additionally fits colored $1/f^\alpha$ innovation/observation
# spectra, we rescale the nonlinear Welch PSD to match median empirical power
# when overlaying spectral shapes in Panel A. Recording
# `variables_of_interest=("y1", "y2")` lets us form the exact pyramidal EEG
# `y1 - y2`, wrap it back into an `mne.io.RawArray` via `tvb_to_raw`, and
# compare power spectra, `8-13 Hz` alpha coherence
# (`mne_connectivity.spectral_connectivity_epochs`), and scalp topomaps against
# the empirical recording.

# %%
t_sim = time.perf_counter()
jr_sim = models.JansenRit(
    mu=np.array([fitted["model.mu"]]),
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([fitted["model.a"]]),
    b=np.array([fitted["model.b"]]),
    variables_of_interest=("y1", "y2"),
)
jr_sim.configure()

conn_sim = connectivity_from_mne(
    src,
    labels,
    weights=conn.weights.copy(),
    tract_lengths=conn.tract_lengths.copy(),
    normalize_weights=None,
    speed=fitted["cv"],
)
DT_SIM = 0.25
conn_sim.set_idelays(DT_SIM)
horizon_sim = int(conn_sim.idelays.max()) + 1
x_eq_jr = prob_jr._last_x_star if prob_jr._last_x_star is not None else x_init_jr
ic_jr_sim = np.broadcast_to(
    x_eq_jr[np.newaxis, :, :, :], (horizon_sim, 6, conn_sim.number_of_regions, 1)
).copy()

# Stochastic innovation entering state y4 (index 4), matching noise_svars=[4]
# Convert frequency-domain innovation sigma to ms^-1/2 SDE diffusion scale
nsig = np.zeros((6, conn_sim.number_of_regions, 1), dtype=np.float64)
nsig[4, :, 0] = min(max(fitted["noise.inn_sigma"] * 0.02, 0.01), 0.10)

mon_eeg = fwd_op.to_tvb_monitor(period_ms=1000.0 / float(raw_emp.info["sfreq"]))
sim = simulator.Simulator(
    model=jr_sim,
    connectivity=conn_sim,
    coupling=coupling.Linear(a=np.array([fitted["coupling.a"]])),
    integrator=integrators.HeunStochastic(
        dt=DT_SIM,
        noise=noise.Additive(nsig=nsig, noise_seed=42),
    ),
    monitors=(mon_eeg,),
    initial_conditions=ic_jr_sim,
    simulation_length=18000.0,  # 18 s (2 s burn-in + 16 s analysis)
    backend="cpp",
)
sim.configure()
(times_ms, data_eeg), = sim.run()
sim_elapsed = time.perf_counter() - t_sim

# Pyramidal PSP scalp EEG: y1 - y2, discarding 2 s initial transient
keep = times_ms >= 2000.0
pyramidal_eeg = data_eeg[keep, 0:1, :, :] - data_eeg[keep, 1:2, :, :]
raw_sim = tvb_to_raw((times_ms[keep], pyramidal_eeg), info=fwd_op.info)
raw_sim.filter(1.0, 40.0, verbose=False)

# Apply the exact same common-average reference to empirical raw for side-by-side MNE PSD/coherence
raw_emp_car = raw_emp.copy().set_eeg_reference("average", projection=False, verbose=False)

spec_emp = raw_emp_car.compute_psd(method="welch", fmin=4.0, fmax=30.0, n_fft=320, verbose=False)
spec_sim = raw_sim.compute_psd(method="welch", fmin=4.0, fmax=30.0, n_fft=320, verbose=False)
sim_psd_mean = spec_sim.get_data().mean(axis=0)
emp_psd_mean = spec_emp.get_data().mean(axis=0)
sim_peak_hz = float(spec_sim.freqs[np.argmax(sim_psd_mean)])

# Alpha-band (8-13 Hz) sensor coherence via mne_connectivity
ep_emp_car = mne.make_fixed_length_epochs(
    raw_emp_car, duration=2.0, preload=True, proj=False, verbose=False
)
ep_sim = mne.make_fixed_length_epochs(
    raw_sim, duration=2.0, preload=True, proj=False, verbose=False
)
con_emp = spectral_connectivity_epochs(
    ep_emp_car, method="coh", fmin=8.0, fmax=13.0, faverage=True, verbose=False
)
con_sim = spectral_connectivity_epochs(
    ep_sim, method="coh", fmin=8.0, fmax=13.0, faverage=True, verbose=False
)

def _sym_coh(con_obj):
    m = con_obj.get_data(output="dense")[:, :, 0]
    m = m + m.T
    np.fill_diagonal(m, 1.0)
    return m

coh_emp = _sym_coh(con_emp)
coh_sim = _sym_coh(con_sim)
coh_dcm = csd_to_coherence(csd_pred_uV)[alpha_mask].mean(axis=0)
off = ~np.eye(len(STANDARD_10_20), dtype=bool)
coh_r_dcm = float(np.corrcoef(coh_emp[off], coh_dcm[off])[0, 1])
coh_r_sim = float(np.corrcoef(coh_emp[off], coh_sim[off])[0, 1])

print(
    f"\nNonlinear C++ simulation ({sim_elapsed:.2f} s, 16 s post-burnin @ "
    f"{raw_sim.info['sfreq']:.1f} Hz): peak = {sim_peak_hz:.1f} Hz"
)
print(
    f"Alpha (8-13 Hz) coherence off-diag mean: emp={coh_emp[off].mean():.3f}, "
    f"DCM-CSD={coh_dcm[off].mean():.3f} (r={coh_r_dcm:.3f}), "
    f"nonlinear TVB={coh_sim[off].mean():.3f} (r={coh_r_sim:.3f})"
)

assert np.all(np.isfinite(raw_sim.get_data()))
assert 7.0 <= sim_peak_hz <= 14.0, f"Expected simulated alpha peak in [7, 14] Hz, got {sim_peak_hz:.2f}"

# %% [markdown]
# ## 7. Diagnostic figure: PSD, alpha coherence, and scalp topomap comparison
#
# Top row: (A) Mean sensor PSD comparing empirical S001R02, fitted analytical
# `JansenRit` DCM-CSD, and normalized nonlinear C++ TVB simulation; (B-C)
# `8-13 Hz` sensor coherence matrices (empirical vs. nonlinear TVB simulation).
# Bottom row: (D-F) `8-13 Hz` alpha-band scalp topomaps (`mne.viz.plot_topomap`)
# for empirical EEG, DCM-CSD prediction, and nonlinear TVB simulation.

# %%
fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.2))

# Panel A: Normalized / log-scale PSD comparison
ax = axes[0, 0]
ax.semilogy(freqs_fit, psd_emp_uV.mean(axis=1), "k-", lw=2.2, label="Empirical S001R02 (EC)")
ax.semilogy(freqs_fit, psd_pred_uV.mean(axis=1), "C0--", lw=2.2, label=f"JansenRit DCM-CSD (r={log_psd_corr:.2f})")
# Scale nonlinear sim PSD to match median empirical power for visual shape overlay
sim_psd_uV = sim_psd_mean * (SCALE_UV ** 2)
sim_scale = float(np.median(psd_emp_uV.mean(axis=1)) / max(np.median(sim_psd_uV), 1e-12))
ax.semilogy(
    spec_sim.freqs,
    sim_psd_uV * sim_scale,
    "C1-",
    lw=1.6,
    alpha=0.85,
    label=f"Nonlinear TVB C++ (rescaled, pk={sim_peak_hz:.1f} Hz)",
)
ax.axvspan(8.0, 13.0, color="gold", alpha=0.16, label="Alpha (8-13 Hz)")
ax.set_title("A. Mean Scalp PSD (19-ch, 68-ROI aparc)")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"PSD ($\mu\mathrm{V}^2/\mathrm{Hz}$)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

# Panel B & C: Alpha coherence matrices
im_b = axes[0, 1].imshow(coh_emp, vmin=0.0, vmax=1.0, cmap="viridis")
axes[0, 1].set_title("B. Empirical Alpha Coherence (8-13 Hz)")
axes[0, 1].set_xticks(range(0, len(STANDARD_10_20), 2))
axes[0, 1].set_xticklabels(STANDARD_10_20[::2], rotation=45, fontsize=7)
axes[0, 1].set_yticks(range(0, len(STANDARD_10_20), 2))
axes[0, 1].set_yticklabels(STANDARD_10_20[::2], fontsize=7)
fig.colorbar(im_b, ax=axes[0, 1], fraction=0.046, pad=0.04)

im_c = axes[0, 2].imshow(coh_sim, vmin=0.0, vmax=1.0, cmap="viridis")
axes[0, 2].set_title(f"C. Nonlinear TVB Alpha Coherence (r={coh_r_sim:.2f})")
axes[0, 2].set_xticks(range(0, len(STANDARD_10_20), 2))
axes[0, 2].set_xticklabels(STANDARD_10_20[::2], rotation=45, fontsize=7)
axes[0, 2].set_yticks(range(0, len(STANDARD_10_20), 2))
axes[0, 2].set_yticklabels(STANDARD_10_20[::2], fontsize=7)
fig.colorbar(im_c, ax=axes[0, 2], fraction=0.046, pad=0.04)

# Panels D, E, F: Alpha-band scalp topomaps (log10 relative power)
alpha_emp_topo = np.log10(np.maximum(psd_emp_uV[alpha_mask].mean(axis=0), 1e-12))
alpha_dcm_topo = np.log10(np.maximum(psd_pred_uV[alpha_mask].mean(axis=0), 1e-12))
sim_alpha_mask = (spec_sim.freqs >= 8.0) & (spec_sim.freqs <= 13.0)
alpha_sim_topo = np.log10(np.maximum(spec_sim.get_data()[:, sim_alpha_mask].mean(axis=1) * (SCALE_UV ** 2), 1e-12))

for ax_t, vals, title in [
    (axes[1, 0], alpha_emp_topo, "D. Empirical Alpha Topomap (log10 uV^2/Hz)"),
    (axes[1, 1], alpha_dcm_topo, "E. Fitted JansenRit DCM-CSD Topomap"),
    (axes[1, 2], alpha_sim_topo, "F. Nonlinear TVB C++ Alpha Topomap"),
]:
    im_t, _ = mne.viz.plot_topomap(
        vals,
        fwd_op.info,
        axes=ax_t,
        vlim=(float(vals.min()), float(vals.max())),
        show=False,
        contours=4,
        cmap="YlOrRd",
    )
    ax_t.set_title(title, fontsize=10)
    fig.colorbar(im_t, ax=ax_t, fraction=0.046, pad=0.04)

fig.suptitle(
    "TVB-User Workflow: Empirical EEG -> Whole-Brain JansenRit DCM-CSD -> Nonlinear C++ TVB",
    fontsize=12.5,
    fontweight="bold",
)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
out_fig = _FIG_DIR / "mne_csd_tvb_flavor.png"
fig.savefig(out_fig, dpi=150)
plt.show()
plt.close(fig)
print(f"\nSaved figure to {out_fig} | Total wall-clock time: {time.perf_counter() - t_demo_start:.2f} s")
