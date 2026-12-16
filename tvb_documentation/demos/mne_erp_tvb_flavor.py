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
# # Evoked ERP / ERF on Simultaneous MEG + EEG -> C++ TVB Simulation & MNE dSPM Validation (TVB-User Flavor)
#
# This demo walks a **TVB user** end-to-end through simultaneous human
# **306-channel MEG + 60-channel EEG** auditory evoked responses from
# `mne.datasets.sample`:
#
# 1. **Real Simultaneous MEG + EEG Dataset & FreeSurfer Surface RAS Geometry**:
#    Load the empirical `"Left Auditory"` `mne.Evoked`, baseline noise covariance
#    `sample_audvis-cov.fif`, simultaneous MEG+EEG forward solution
#    `sample_audvis-meg-eeg-oct-6-fwd.fif`, FreeSurfer Surface RAS (`MRI`-frame)
#    source space `sample-oct-6-src.fif`, and `aparc` (Desikan-Killiany, `68`
#    cortical parcels) labels.
# 2. **Zero-dMRI Whole-Brain Connectome & Dual `ForwardOperator`s**:
#    Build a configured 68-region TVB `Connectivity` via
#    `connectivity_from_mne(..., latent_connectome=LatentConnectome.from_default_cache("20atlas"), parc="aparc")`
#    (with graceful fallback if the stopgap cache is absent), and construct BOTH:
#    - an **unwhitened physical MEG+EEG `ForwardOperator`** (`apply_ssp=True`)
#      producing SI physical sensor traces (`T`, `T/m`, `V`) for `mne.EvokedArray`
#      export and MNE source imaging, and
#    - a **noise-whitened simultaneous MEG+EEG `ForwardOperator`** (`noise_cov=cov`)
#      demonstrating `evoked_to_tvb` + `fwd_op_white.apply_to_data(evoked)`
#      uniting magnetometers (`fT`), planar gradiometers (`fT/cm`), and scalp EEG
#      (`uV`) into a single dimensionless whitened observation space.
# 3. **C++ Whole-Brain Evoked Simulation (`backend="cpp"`)**:
#    Drive contralateral right primary & superior auditory cortex
#    (`transversetemporal-rh`, `superiortemporal-rh`) with a regional
#    `StimuliRegion(PulseTrain)` inside `Generic2dOscillator` on the C++ backend,
#    recording both physical and noise-whitened 364-channel MEG+EEG monitors in
#    one pass.
# 4. **Round-Trip MNE Topomaps & dSPM Source Localization Validation**:
#    Convert the simulated physical MEG+EEG output into an `mne.EvokedArray` via
#    `tvb_to_evoked` and pass it directly into `sample`'s real precomputed MNE
#    minimum-norm **dSPM** inverse operator (`apply_inverse(..., method="dSPM")`),
#    verifying that MNE source imaging recovers the peak evoked current density
#    in right primary and superior auditory cortex (`transversetemporal-rh` /
#    `superiortemporal-rh`).

# %% [markdown]
# ## 1. Environment setup and imports
#
# We cap BLAS thread count to `1` before importing `numpy`/`scipy` for clean,
# predictable CPU timings and configure the figure output directory via
# `TVB_DEMO_FIG_DIR`.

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

from tvb.datatypes import equations, patterns
from tvb.mne import (
    LatentConnectome,
    connectivity_from_mne,
    evoked_to_tvb,
    forward_operator_from_mne,
    is_medial_wall_label,
    tvb_to_evoked,
)
from tvb.simulator import coupling, integrators, models, simulator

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
# ## 2. Load real `mne.datasets.sample` simultaneous MEG + EEG evoked data & head model
#
# Notice a key coordinate-frame convention: `sample_audvis-meg-eeg-oct-6-fwd.fif`
# stores `fwd["src"]` transformed into the `HEAD` frame for leadfield evaluation,
# whereas `subjects/sample/bem/sample-oct-6-src.fif` stays in FreeSurfer Surface
# RAS (`MRI`) coordinates. Passing `src_mri` to `connectivity_from_mne` guarantees
# true Surface RAS geometry in millimeters with zero coordinate-frame warnings.

# %%
t0 = time.perf_counter()
sample_root = pathlib.Path(
    mne.datasets.sample.data_path(download=False, update_path=False, verbose=False)
)
meg_dir = sample_root / "MEG" / "sample"
subjects_dir = sample_root / "subjects"

evoked_emp = mne.read_evokeds(
    meg_dir / "sample_audvis-ave.fif",
    condition="Left Auditory",
    baseline=(None, 0.0),
    verbose=False,
)
# Crop to the 0..250 ms post-stimulus ERP/ERF window and resample to 250 Hz (period = 4.0 ms)
SFREQ = 250.0
PERIOD_MS = 1000.0 / SFREQ
evoked_emp = evoked_emp.copy().crop(0.0, 0.25).resample(SFREQ, verbose=False)

cov = mne.read_cov(meg_dir / "sample_audvis-cov.fif", verbose=False)
fwd = mne.read_forward_solution(
    meg_dir / "sample_audvis-meg-eeg-oct-6-fwd.fif", verbose=False
)
inv = mne.minimum_norm.read_inverse_operator(
    meg_dir / "sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif", verbose=False
)
src_mri = mne.read_source_spaces(
    subjects_dir / "sample" / "bem" / "sample-oct-6-src.fif", verbose=False
)
labels_all = mne.read_labels_from_annot(
    "sample", parc="aparc", subjects_dir=subjects_dir, verbose=False
)
labels_cort = [lbl for lbl in labels_all if not is_medial_wall_label(lbl.name)]

print(
    f"Loaded sample 'Left Auditory' ({evoked_emp.times[0]*1e3:.0f}..{evoked_emp.times[-1]*1e3:.0f} ms, "
    f"{evoked_emp.data.shape[1]} samples @ {evoked_emp.info['sfreq']:.0f} Hz, nave={evoked_emp.nave}), "
    f"bads={evoked_emp.info['bads']} in {time.perf_counter() - t0:.2f} s"
)

# %% [markdown]
# ## 3. Zero-dMRI 68-region TVB `Connectivity` and dual physical / whitened `ForwardOperator`s
#
# Without diffusion MRI tractography, `LatentConnectome.from_default_cache("20atlas")`
# provides a normative Desikan-Killiany (`aparc`) structural connectome aligned to
# `sample`'s `68` cortical regions. Note that the current `crosscoder_20atlas_stopgap.npz`
# archive is a temporary stopgap lacking verified ROI LUTs (`labels__{i}`) and
# tract-length views, so `tract_lengths` fall back to Euclidean inter-centroid
# distances and exact stopgap edge-to-label alignment awaits verified `tvb-cap` LUTs.
# We build:
#
# - **`fwd_op_phys`**: unwhitened simultaneous 364-channel (`102` mag + `203` grad +
#   `59` EEG, bads excluded, SSP applied) forward operator in physical SI units
#   (`dipole_scale=1e-7` A·m per unit TVB activity) for simulating `mne.EvokedArray`
#   and feeding directly into MNE's dSPM inverse operator.
# - **`fwd_op_white`**: noise-whitened simultaneous 364-channel forward operator
#   (`noise_cov=cov`), fusing $W_{\text{cov}} P_{\text{SSP}} G_{\text{parcel}}$ so
#   magnetometers (`~10^-13 T`), gradiometers (`~10^-12 T/m`), and EEG (`~10^-6 V`)
#   share a single dimensionless SNR-normalized space.

# %%
try:
    latent_conn = LatentConnectome.from_default_cache("20atlas")
    conn_source = "CAP 20atlas LatentConnectome"
except FileNotFoundError:
    latent_conn = None
    conn_source = "distance-decaying fallback"

conn = connectivity_from_mne(
    src_mri,
    labels_all,
    latent_connectome=latent_conn,
    parc="aparc",
    normalize_weights="region",
    speed=6.0,
)
assert conn.number_of_regions == 68

DIPOLE_SCALE = 1e-7
fwd_op_phys = forward_operator_from_mne(
    fwd,
    labels=labels_all,
    info=evoked_emp.info,
    picks="data",
    apply_ssp=True,
    reduction="area_weighted_normal",
    dipole_scale=DIPOLE_SCALE,
)
fwd_op_white = forward_operator_from_mne(
    fwd,
    labels=labels_all,
    info=evoked_emp.info,
    picks="data",
    apply_ssp=True,
    noise_cov=cov,
    reduction="area_weighted_normal",
    dipole_scale=DIPOLE_SCALE,
)

# Demonstrate evoked_to_tvb on single modalities AND fused whitened projection across MEG + EEG
ts_emp_meg = evoked_to_tvb(evoked_emp, picks="meg")
ts_emp_eeg = evoked_to_tvb(evoked_emp, picks="eeg")
y_emp_white = fwd_op_white.apply_to_data(evoked_emp, as_tvb_target=True)  # (T, 1, 364, 1)

mag_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t == "mag"])
grad_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t == "grad"])
meg_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t in ("mag", "grad")])
eeg_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t == "eeg"])

raw_mag_rms = float(np.sqrt(np.mean(evoked_emp.copy().pick("mag", exclude="bads").data ** 2)))
raw_grad_rms = float(np.sqrt(np.mean(evoked_emp.copy().pick("grad", exclude="bads").data ** 2)))
raw_eeg_rms = float(np.sqrt(np.mean(evoked_emp.copy().pick("eeg", exclude="bads").data ** 2)))
w_mag_rms = float(np.sqrt(np.mean(y_emp_white[:, 0, mag_idx, 0] ** 2)))
w_grad_rms = float(np.sqrt(np.mean(y_emp_white[:, 0, grad_idx, 0] ** 2)))
w_meg_rms = float(np.sqrt(np.mean(y_emp_white[:, 0, meg_idx, 0] ** 2)))
w_eeg_rms = float(np.sqrt(np.mean(y_emp_white[:, 0, eeg_idx, 0] ** 2)))

print(
    f"Connectivity ({conn_source}): {conn.number_of_regions} regions, "
    f"tract lengths [{conn.tract_lengths.min():.1f}, {conn.tract_lengths.max():.1f}] mm"
)
print(
    f"ForwardOperator: gain={fwd_op_phys.gain.shape} "
    f"({len(mag_idx)} mag, {len(grad_idx)} grad, {len(eeg_idx)} eeg)"
)
print(
    f"evoked_to_tvb shapes: MEG={ts_emp_meg.data.shape}, EEG={ts_emp_eeg.data.shape}"
)
print(
    f"Physical SI RMS : mag={raw_mag_rms:.2e} T, grad={raw_grad_rms:.2e} T/m, eeg={raw_eeg_rms:.2e} V"
)
print(
    f"Whitened SNR RMS: mag={w_mag_rms:.3f}, grad={w_grad_rms:.3f}, eeg={w_eeg_rms:.3f} "
    "(all dimensionless O(0.1-1)!)"
)

assert fwd_op_phys.gain.shape == (364, 68)
assert fwd_op_white.gain.shape == (364, 68)
assert 0.25 < (w_eeg_rms / w_meg_rms) < 4.0, "Whitening should balance MEG and EEG scales"

# %% [markdown]
# ## 4. Simulate right auditory evoked propagation on TVB's C++ backend
#
# Monaural left-ear stimulation projects predominantly to contralateral **right**
# primary auditory cortex (`transversetemporal-rh`, Heschl's gyrus) and adjacent
# superior temporal gyrus (`superiortemporal-rh`). We stimulate these parcels with
# a transient inward-sink `PulseTrain` (`onset = 65 ms`, `tau = 25 ms`, `amp = -0.05`)
# in a damped resonant `Generic2dOscillator` (`b = -2.0, d = 0.02, g = -1.5`),
# running on `backend="cpp"` (`dt = 1.0 ms`, `period = 4.0 ms`) with both
# physical and whitened simultaneous MEG+EEG monitors attached.

# %%
t_sim = time.perf_counter()
region_names = [str(r) for r in conn.region_labels]
idx_tt_rh = region_names.index("transversetemporal-rh")
idx_st_rh = region_names.index("superiortemporal-rh")

w_stim = np.zeros(conn.number_of_regions, dtype=np.float64)
w_stim[idx_tt_rh] = 1.0
w_stim[idx_st_rh] = 0.5

model_g2d = models.Generic2dOscillator(
    a=np.array([0.0]),
    b=np.array([-2.0]),
    c=np.array([0.0]),
    d=np.array([0.02]),
    e=np.array([0.0]),
    f=np.array([1.0]),
    g=np.array([-1.5]),
    alpha=np.array([1.0]),
    beta=np.array([1.0]),
    gamma=np.array([1.0]),
    tau=np.array([1.0]),
    I=np.array([0.0]),
)
model_g2d.configure()

stim = patterns.StimuliRegion(
    connectivity=conn,
    weight=w_stim,
    temporal=equations.PulseTrain(
        parameters={"onset": 65.0, "T": 1000.0, "tau": 25.0, "amp": -0.05}
    ),
)

DT = 1.0
conn.set_idelays(DT)
horizon = int(conn.idelays.max()) + 1
ic_zero = np.zeros((horizon, 2, conn.number_of_regions, 1), dtype=np.float64)

n_samples = evoked_emp.data.shape[1]
sim_length_ms = n_samples * PERIOD_MS

mon_phys = fwd_op_phys.to_tvb_monitor(period_ms=PERIOD_MS)
mon_white = fwd_op_white.to_tvb_monitor(period_ms=PERIOD_MS)

sim = simulator.Simulator(
    model=model_g2d,
    connectivity=conn,
    coupling=coupling.Linear(a=np.array([0.45])),
    integrator=integrators.HeunDeterministic(dt=DT),
    monitors=(mon_phys, mon_white),
    stimulus=stim,
    initial_conditions=ic_zero,
    simulation_length=sim_length_ms,
    backend="cpp",
).configure()

(times_ms, y_sim_phys), (_, y_sim_white) = sim.run()
sim_elapsed = time.perf_counter() - t_sim

assert y_sim_phys.shape == (n_samples, 1, 364, 1)
assert y_sim_white.shape == (n_samples, 1, 364, 1)
assert np.all(np.isfinite(y_sim_phys)) and np.all(np.isfinite(y_sim_white))

# Whitened Global Field Power (GFP) comparison for MEG & EEG
gfp_emp_meg = np.sqrt(np.mean(y_emp_white[:, 0, meg_idx, 0] ** 2, axis=1))
gfp_emp_eeg = np.sqrt(np.mean(y_emp_white[:, 0, eeg_idx, 0] ** 2, axis=1))
gfp_sim_meg = np.sqrt(np.mean(y_sim_white[:, 0, meg_idx, 0] ** 2, axis=1))
gfp_sim_eeg = np.sqrt(np.mean(y_sim_white[:, 0, eeg_idx, 0] ** 2, axis=1))

gfp_r_meg = float(np.corrcoef(gfp_emp_meg, gfp_sim_meg)[0, 1])
gfp_r_eeg = float(np.corrcoef(gfp_emp_eeg, gfp_sim_eeg)[0, 1])
t_sim_ms = times_ms - times_ms[0]
t_pk_emp_ms = float(evoked_emp.times[int(np.argmax(gfp_emp_meg))] * 1e3)
t_pk_sim_ms = float(t_sim_ms[int(np.argmax(gfp_sim_meg))])

print(
    f"\nC++ TVB auditory evoked simulation ({sim_elapsed:.3f} s, {n_samples} samples @ {SFREQ:.0f} Hz):"
)
print(
    f"  Whitened GFP correlation vs empirical 'Left Auditory': "
    f"MEG r={gfp_r_meg:.3f}, EEG r={gfp_r_eeg:.3f} | "
    f"MEG peak: emp={t_pk_emp_ms:.1f} ms, sim={t_pk_sim_ms:.1f} ms"
)
assert gfp_r_meg > 0.60 and gfp_r_eeg > 0.50

# %% [markdown]
# ## 5. Export `mne.EvokedArray` (`tvb_to_evoked`) & validate with MNE dSPM source imaging
#
# We wrap the simulated physical MEG+EEG array back into a genuine MNE
# `EvokedArray` via `tvb_to_evoked` and pass it directly into `sample`'s real
# simultaneous MEG+EEG minimum-norm **dSPM** inverse operator. If our forward
# reduction, coordinate frames, SSP projectors, and unit conversions are exact,
# MNE's dSPM reconstruction must localize the TVB-simulated sensor response
# squarely to right primary & superior auditory cortex (`transversetemporal-rh`
# and `superiortemporal-rh`).

# %%
t_inv = time.perf_counter()
evoked_sim = tvb_to_evoked(
    (times_ms, y_sim_phys),
    info=fwd_op_phys.info,
    tmin=0.0,
    comment="TVB Right Auditory (MEG+EEG)",
    nave=evoked_emp.nave,
)
assert isinstance(evoked_sim, mne.EvokedArray)
assert evoked_sim.data.shape == (364, n_samples)

lambda2 = 1.0 / 9.0  # SNR = 3.0 standard MNE evoked regularization
stc_emp = mne.minimum_norm.apply_inverse(
    evoked_emp, inv, lambda2=lambda2, method="dSPM", verbose=False
)
stc_sim = mne.minimum_norm.apply_inverse(
    evoked_sim, inv, lambda2=lambda2, method="dSPM", verbose=False
)

ltc_emp = mne.extract_label_time_course(
    stc_emp.copy().crop(0.06, 0.16), labels_cort, inv["src"], mode="mean", verbose=False
)
ltc_sim = mne.extract_label_time_course(
    stc_sim.copy().crop(0.06, 0.16), labels_cort, inv["src"], mode="mean", verbose=False
)
dspm_emp_peak = np.max(np.abs(ltc_emp), axis=1)
dspm_sim_peak = np.max(np.abs(ltc_sim), axis=1)

top_sim_idx = np.argsort(dspm_sim_peak)[::-1]
top_emp_idx = np.argsort(dspm_emp_peak)[::-1]
top1_sim_name = labels_cort[int(top_sim_idx[0])].name
top2_sim_name = labels_cort[int(top_sim_idx[1])].name

print(f"\nMNE dSPM source localization validation ({time.perf_counter() - t_inv:.2f} s):")
print("  Empirical 'Left Auditory' top-4 dSPM parcels (60-160 ms):")
for rank, idx in enumerate(top_emp_idx[:4], start=1):
    print(f"    #{rank}: {labels_cort[int(idx)].name:28s} (dSPM = {dspm_emp_peak[idx]:.2f})")
print("  TVB-simulated Right Auditory top-4 dSPM parcels (60-160 ms):")
for rank, idx in enumerate(top_sim_idx[:4], start=1):
    print(f"    #{rank}: {labels_cort[int(idx)].name:28s} (dSPM = {dspm_sim_peak[idx]:.2f})")

# Verify dSPM peaks cleanly in right primary/superior auditory cortex
assert top1_sim_name == "transversetemporal-rh", (
    f"Expected dSPM #1 peak in 'transversetemporal-rh', got {top1_sim_name!r}"
)
assert "temporal-rh" in top2_sim_name, (
    f"Expected dSPM #2 peak in right temporal cortex, got {top2_sim_name!r}"
)

# %% [markdown]
# ## 6. Diagnostic figure: Whitened MEG+EEG GFP, physical butterflies, EEG topomaps & dSPM recovery
#
# - **A**: Empirical vs. TVB-simulated whitened GFP uniting 305 MEG and 59 EEG channels.
# - **B**: TVB-simulated physical MEG magnetometer (`102 ch`, `fT`) butterfly traces.
# - **C**: TVB-simulated physical scalp EEG (`59 ch`, $\mu\text{V}$) butterfly traces.
# - **D-E**: Scalp EEG N100 topomaps (`mne.viz.plot_topomap`) — empirical vs. TVB-simulated.
# - **F**: Real MNE dSPM source-space recovery on `evoked_sim`, peaking at #1 `transversetemporal-rh` and #2 `superiortemporal-rh`.

# %%
fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
t_emp_ms = evoked_emp.times * 1e3

# Panel A: Whitened MEG & EEG GFP (Empirical vs TVB C++)
ax = axes[0, 0]
ax.plot(t_emp_ms, gfp_emp_meg, "k-", lw=2.2, label="Empirical MEG (305 ch)")
ax.plot(t_emp_ms, gfp_emp_eeg, "k--", lw=1.8, alpha=0.8, label="Empirical EEG (59 ch)")
ax.plot(
    t_sim_ms,
    gfp_sim_meg,
    "C0-",
    lw=2.1,
    label=f"TVB C++ MEG (r={gfp_r_meg:.2f})",
)
ax.plot(
    t_sim_ms,
    gfp_sim_eeg,
    "C1--",
    lw=1.9,
    label=f"TVB C++ EEG (r={gfp_r_eeg:.2f})",
)
ax.axvspan(65.0, 90.0, color="gold", alpha=0.18, label="Auditory pulse (65-90 ms)")
ax.set_ylim(0.0, max(gfp_emp_meg.max(), gfp_emp_eeg.max(), gfp_sim_meg.max(), gfp_sim_eeg.max()) * 1.25)
ax.set_title("A. Noise-Whitened Simultaneous MEG+EEG GFP")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Whitened GFP (dimensionless)")
ax.legend(fontsize=7.6, loc="upper right")
ax.grid(alpha=0.3)

# Panel B: Simulated physical MEG magnetometers (fT)
ax = axes[0, 1]
ev_sim_mag = evoked_sim.copy().pick("mag")
mag_ft = ev_sim_mag.data * 1e15
ax.plot(ev_sim_mag.times * 1e3, mag_ft.T, color="C0", lw=0.6, alpha=0.45)
ax.axvline(t_pk_sim_ms, color="crimson", ls="--", lw=1.2, label=f"Peak ({t_pk_sim_ms:.0f} ms)")
ax.set_title(f"B. TVB Physical MEG Magnetometers ({len(mag_idx)} ch)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Magnetic Field (fT)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

# Panel C: Simulated physical EEG (uV)
ax = axes[0, 2]
ev_sim_eeg = evoked_sim.copy().pick("eeg")
eeg_uv = ev_sim_eeg.data * 1e6
ax.plot(ev_sim_eeg.times * 1e3, eeg_uv.T, color="C1", lw=0.7, alpha=0.55)
ax.axvline(t_pk_sim_ms, color="crimson", ls="--", lw=1.2, label=f"Peak ({t_pk_sim_ms:.0f} ms)")
ax.set_title(f"C. TVB Physical Scalp EEG ({len(eeg_idx)} ch)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel(r"Potential ($\mu\mathrm{V}$)")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)

# Panel D & E: Scalp EEG topomaps at N100 peak
ev_emp_eeg = evoked_emp.copy().pick("eeg", exclude="bads")
t_idx_emp = int(np.argmin(np.abs(ev_emp_eeg.times - (t_pk_emp_ms * 1e-3))))
t_idx_sim = int(np.argmin(np.abs(ev_sim_eeg.times - (t_pk_sim_ms * 1e-3))))
topo_emp_uv = ev_emp_eeg.data[:, t_idx_emp] * 1e6
topo_sim_uv = ev_sim_eeg.data[:, t_idx_sim] * 1e6

for ax_t, vals, info_t, title in [
    (
        axes[1, 0],
        topo_emp_uv,
        ev_emp_eeg.info,
        f"D. Empirical 'Left Auditory' EEG ({t_pk_emp_ms:.0f} ms)",
    ),
    (
        axes[1, 1],
        topo_sim_uv,
        ev_sim_eeg.info,
        f"E. TVB Right Auditory EEG ({t_pk_sim_ms:.0f} ms)",
    ),
]:
    lim = float(max(np.max(np.abs(vals)), 1e-6))
    im_t, _ = mne.viz.plot_topomap(
        vals,
        info_t,
        axes=ax_t,
        vlim=(-lim, lim),
        show=False,
        contours=5,
        cmap="RdBu_r",
    )
    ax_t.set_title(title, fontsize=10)
    fig.colorbar(im_t, ax=ax_t, fraction=0.046, pad=0.04, label=r"$\mu\mathrm{V}$")

# Panel F: MNE dSPM source-space recovery on TVB-simulated MEG+EEG
ax = axes[1, 2]
top_k = 10
show_idx = top_sim_idx[:top_k][::-1]
show_names = [labels_cort[int(i)].name for i in show_idx]
show_vals = dspm_sim_peak[show_idx]
bar_colors = [
    "C3" if nm in ("transversetemporal-rh", "superiortemporal-rh") else (
        "C0" if nm.endswith("-rh") else "slategray"
    )
    for nm in show_names
]
ax.barh(range(top_k), show_vals, color=bar_colors, edgecolor="k", alpha=0.88)
ax.set_yticks(range(top_k))
ax.set_yticklabels(show_names, fontsize=7.8)
ax.set_xlabel("Peak MNE dSPM |z-score| (60-160 ms)")
ax.set_title("F. MNE dSPM Recovery (red = RH aud)")
ax.grid(axis="x", alpha=0.3)

fig.suptitle(
    "TVB-User Workflow: Real Simultaneous MEG+EEG (sample) -> C++ Evoked TVB -> MNE dSPM Validation",
    fontsize=12.2,
    fontweight="bold",
)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
out_fig = _FIG_DIR / "mne_erp_tvb_flavor.png"
fig.savefig(out_fig, dpi=150)
plt.show()
plt.close(fig)
print(
    f"\nSaved figure to {out_fig} | Total wall-clock time: {time.perf_counter() - t_demo_start:.2f} s"
)
