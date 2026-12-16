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
# # Drop-In `TVBSourceSimulator` & Whole-Brain Delayed DCM-ERP Inversion on Simultaneous MEG + EEG (MNE-User Flavor)
#
# This demo is written from the perspective of an **MNE-Python user** working
# with simultaneous **306-channel MEG + 60-channel EEG** auditory evoked data
# (`mne.datasets.sample`, `"Left Auditory"`) and **zero diffusion MRI**:
#
# 1. **Part I — Drop-In `TVBSourceSimulator`**: Replace `mne.simulation.SourceSimulator`
#    with a whole-brain delayed neural mass network (`TVBSourceSimulator`) in a
#    handful of MNE-idiomatic lines: `add_stimulus(aud_labels, ...)` -> `.to_stc()`
#    -> `.simulate_evoked(evoked.info, fwd, cov=cov)` with realistic empirical
#    MEG+EEG sensor noise.
# 2. **Part II — Whole-Brain Delayed DCM-ERP Inversion (`tvb.simulator.fit.FitProblem`)**:
#    Invert the real noise-whitened simultaneous **305 MEG + 59 EEG** `"Left Auditory"`
#    evoked response (`0..220 ms` at `250 Hz`, `dt = 1.0 ms`, `period = 4.0 ms`)
#    through `fwd_op_white.to_tvb_monitor(period_ms=4.0)` using exact compiled C++
#    reverse-mode adjoints (`ScipyOptimizer("L-BFGS-B")`):
#    - **Stage 1 (Warm-Start)**: Jointly infer auditory stimulus scaling
#      (`"stimulus.scale"`), spatially smooth 68-parcel cortical excitability
#      (`FitParameter("model.a", per_node=True)` + `GraphLaplacianPrior`),
#      axonal conduction velocity (`FitParameter("cv", bounds=(1.0, 12.0))` via
#      $C^1$ `DelayInterp.CubicHermite` exact delay adjoints), and global
#      coupling (`"coupling.a"`).
#    - **Stage 2 (Sparse Directed Effective Connectivity $\Delta W$)**: Jointly
#      refine `"stimulus.scale"`, `"model.a"`, `"cv"`, and sparse directed
#      effective connectivity deviations (`FitParameter("connectivity.weights", weight_mode="additive")`
#      + `RegularizedHorseshoePrior` over active structural pathways).
# 3. **MNE Source-Space Export (`tvb_to_stc`)**: Map both the inferred 68-region
#    cortical excitability profile and the fitted evoked source dynamics back into
#    native `mne.SourceEstimate` objects aligned to `sample`'s FreeSurfer cortex.

# %% [markdown]
# ## 1. Environment setup and imports
#
# We cap BLAS thread count to `1` before importing `numpy`/`scipy` so C++
# adjoint rollouts and sparse linear algebra run cleanly without thread
# oversubscription.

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
    TVBSourceSimulator,
    connectivity_from_mne,
    forward_operator_from_mne,
    is_medial_wall_label,
    tvb_to_stc,
)
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
    GraphLaplacianPrior,
    RegularizedHorseshoePrior,
    ScipyOptimizer,
    TrajectoryTarget,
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
# ## 2. Load real `sample` simultaneous MEG + EEG evoked data & MRI-frame source space
#
# As in the TVB-flavor workflow, we load `sample-oct-6-src.fif` (FreeSurfer
# Surface RAS `MRI` frame) for cortical geometry and connectome construction,
# paired with `sample_audvis-meg-eeg-oct-6-fwd.fif`, `sample_audvis-cov.fif`,
# and the empirical `"Left Auditory"` `Evoked` cropped to `0..220 ms` at `250 Hz`
# (`55` samples, `period = 4.0 ms`).

# %%
t0 = time.perf_counter()
sample_root = pathlib.Path(
    mne.datasets.sample.data_path(download=False, update_path=False, verbose=False)
)
meg_dir = sample_root / "MEG" / "sample"
subjects_dir = sample_root / "subjects"

SFREQ = 250.0
PERIOD_MS = 1000.0 / SFREQ

evoked_emp = mne.read_evokeds(
    meg_dir / "sample_audvis-ave.fif",
    condition="Left Auditory",
    baseline=(None, 0.0),
    verbose=False,
)
evoked_emp = evoked_emp.copy().crop(0.0, 0.22).resample(SFREQ, verbose=False)

cov = mne.read_cov(meg_dir / "sample_audvis-cov.fif", verbose=False)
fwd = mne.read_forward_solution(
    meg_dir / "sample_audvis-meg-eeg-oct-6-fwd.fif", verbose=False
)
src_mri = mne.read_source_spaces(
    subjects_dir / "sample" / "bem" / "sample-oct-6-src.fif", verbose=False
)
labels_all = mne.read_labels_from_annot(
    "sample", parc="aparc", subjects_dir=subjects_dir, verbose=False
)
labels_cort = [lbl for lbl in labels_all if not is_medial_wall_label(lbl.name)]

try:
    latent_conn = LatentConnectome.from_default_cache("20atlas")
    conn_label = "CAP 20atlas LatentConnectome ('aparc')"
except FileNotFoundError:
    latent_conn = None
    conn_label = "distance-decaying fallback"

print(
    f"Loaded sample 'Left Auditory' ({evoked_emp.data.shape[1]} samples @ {SFREQ:.0f} Hz, "
    f"nave={evoked_emp.nave}) + {conn_label} in {time.perf_counter() - t0:.2f} s"
)

# %% [markdown]
# ## 3. Part I — Drop-in `TVBSourceSimulator` (MNE-idiomatic whole-brain simulation)
#
# An MNE user familiar with `mne.simulation.SourceSimulator` can synthesize a
# full 68-region delayed neural-mass ERP/ERF and realistic noisy simultaneous
# MEG+EEG `EvokedArray` in just a few lines, passing MNE `Label` objects and the
# empirical `cov` directly.

# %%
t_part1 = time.perf_counter()
aud_rh_labels = [
    lbl for lbl in labels_cort if lbl.name in ("transversetemporal-rh", "superiortemporal-rh")
]

g2d_dropin = models.Generic2dOscillator(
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
sim_mne = TVBSourceSimulator(
    src_mri,
    labels_all,
    latent_connectome=latent_conn,
    parc="aparc",
    model=g2d_dropin,
    coupling=coupling.Linear(a=np.array([0.35])),
    dt_ms=1.0,
    speed=6.0,
    subject="sample",
    backend="cpp",
)
sim_mne.add_stimulus(
    aud_rh_labels,
    equations.PulseTrain(
        parameters={"onset": 65.0, "T": 1000.0, "tau": 25.0, "amp": -0.05}
    ),
    weight=1.0,
)
sim_mne.run(duration_s=0.22, sfreq=SFREQ, initial_conditions="zero")
stc_dropin = sim_mne.to_stc()
evoked_dropin = sim_mne.simulate_evoked(
    evoked_emp.info,
    fwd,
    cov=cov,
    nave=evoked_emp.nave,
    picks="data",
    dipole_scale=1e-7,
    comment="TVBSourceSimulator MEG+EEG",
    random_state=42,
)

assert isinstance(stc_dropin, mne.SourceEstimate)
assert isinstance(evoked_dropin, mne.EvokedArray)
assert np.all(np.isfinite(stc_dropin.data)) and np.all(np.isfinite(evoked_dropin.data))
assert evoked_dropin.data.shape == (364, evoked_emp.data.shape[1])
print(
    f"Part I — TVBSourceSimulator ({time.perf_counter() - t_part1:.2f} s): "
    f"STC{stc_dropin.data.shape} (subject={stc_dropin.subject}) -> "
    f"EvokedArray{evoked_dropin.data.shape} (305 MEG + 59 EEG with empirical noise cov)"
)

# %% [markdown]
# ## 4. Part II — Whole-Brain Delayed DCM-ERP Inversion on Simultaneous MEG + EEG
#
# We now construct the noise-whitened simultaneous MEG+EEG observation operator
# `fwd_op_white` and verify that **both** MEG (`305 ch`) and scalp EEG (`59 ch`)
# contribute substantially to the whitened target tensor `(55, 1, 364, 1)`.
#
# For sparse effective connectivity inference (`RegularizedHorseshoePrior`), we
# retain a sparse anatomical backbone `W_sp` (the top-6 strongest incoming
# structural tracts per cortical parcel plus the bilateral perisylvian auditory
# core, row-normalized). Note that the current `crosscoder_20atlas_stopgap.npz`
# archive is a temporary stopgap lacking verified ROI LUTs (`labels__{i}`) and
# tract-length views (so `tract_lengths` fall back to Euclidean inter-centroid
# distances and stopgap edge names await verified `tvb-cap` LUTs). Accordingly,
# when `latent_conn.region_labels("aparc")` is absent we construct `L_graph` for
# `GraphLaplacianPrior` as a **geometry-consistent within-hemisphere cortical
# spatial proximity normalized Laplacian** directly from `conn_full.centres`,
# switching automatically to the structural connectome Laplacian once verified
# `labels__{i}` metadata is bundled.
#
# All fits start from deterministic rest (`ic_zero = 0`), letting the system
# relax cleanly across the `0..65 ms` pre-stimulus baseline prior to the
# auditory pulse.

# %%
conn_full = connectivity_from_mne(
    src_mri,
    labels_all,
    latent_connectome=latent_conn,
    parc="aparc",
    normalize_weights="region",
    speed=6.0,
)
region_names = [str(r) for r in conn_full.region_labels]
N_REG = conn_full.number_of_regions
assert N_REG == 68

DIPOLE_SCALE = 1e-7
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
y_target = fwd_op_white.apply_to_data(evoked_emp, as_tvb_target=True)  # (55, 1, 364, 1)

meg_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t in ("mag", "grad")])
eeg_idx = np.array([i for i, t in enumerate(fwd_op_white.ch_types) if t == "eeg"])

rms_meg = float(np.sqrt(np.mean(y_target[:, 0, meg_idx, 0] ** 2)))
rms_eeg = float(np.sqrt(np.mean(y_target[:, 0, eeg_idx, 0] ** 2)))
energy_meg = float(np.sum(y_target[:, 0, meg_idx, 0] ** 2))
energy_eeg = float(np.sum(y_target[:, 0, eeg_idx, 0] ** 2))
eeg_energy_frac = energy_eeg / (energy_meg + energy_eeg)
null_mse = float(np.mean(y_target ** 2))

# Theoretical 68-parcel forward subspace lower bound (unconstrained ridge projection)
Y_mat = y_target[:, 0, :, 0].T
S_ls, *_ = np.linalg.lstsq(fwd_op_white.gain, Y_mat, rcond=1e-2)
subspace_r2 = 1.0 - float(np.mean((Y_mat - fwd_op_white.gain @ S_ls) ** 2)) / null_mse

print(
    f"\nWhitened simultaneous MEG+EEG target: shape={y_target.shape}, "
    f"MEG RMS={rms_meg:.3f} ({len(meg_idx)} ch), EEG RMS={rms_eeg:.3f} ({len(eeg_idx)} ch), "
    f"EEG energy share={eeg_energy_frac:.1%}"
)
print(
    f"Null MSE={null_mse:.5f} | 68-parcel forward subspace ceiling R^2={subspace_r2:.3f}"
)
assert eeg_energy_frac > 0.10 and (1.0 - eeg_energy_frac) > 0.50

# Build geometry-consistent GraphLaplacianPrior matrix (stopgap-safe until verified LUTs)
W_full = conn_full.weights.copy()
has_verified_lut = (
    latent_conn is not None and latent_conn.region_labels("aparc") is not None
)
if has_verified_lut:
    L_graph = np.diag(W_full.sum(axis=1)) - W_full
    lap_source = "verified structural connectome Laplacian"
else:
    centres = conn_full.centres
    hemi = np.asarray(conn_full.hemispheres, dtype=bool)
    same_hemi = (hemi[:, None] == hemi[None, :]).astype(np.float64)
    dist_mm = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    A_geom = np.exp(-dist_mm / 25.0) * same_hemi
    np.fill_diagonal(A_geom, 0.0)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(A_geom.sum(axis=1), 1e-12))
    L_graph = np.eye(N_REG) - (inv_sqrt_d[:, None] * A_geom) * inv_sqrt_d[None, :]
    L_graph = 0.5 * (L_graph + L_graph.T)
    lap_source = "within-hemisphere cortical spatial proximity Laplacian (stopgap-safe)"
print(f"GraphLaplacianPrior: {lap_source}")

W_sp = np.zeros_like(W_full)
for i in range(N_REG):
    top_j = np.argsort(W_full[i])[::-1][:6]
    W_sp[i, top_j] = W_full[i, top_j]

aud_core = [
    "transversetemporal-rh",
    "superiortemporal-rh",
    "bankssts-rh",
    "supramarginal-rh",
    "insula-rh",
    "transversetemporal-lh",
    "superiortemporal-lh",
    "bankssts-lh",
    "supramarginal-lh",
    "insula-lh",
]
aud_core_idx = [region_names.index(nm) for nm in aud_core]
for i in aud_core_idx:
    for j in aud_core_idx:
        if i != j and W_full[i, j] > 0.0:
            W_sp[i, j] = W_full[i, j]
W_sp = W_sp / np.maximum(W_sp.sum(axis=1, keepdims=True), 1e-12)
nz_rows, nz_cols = np.where(W_sp > 0.0)
N_EDGES = int(nz_rows.size)
print(f"Sparse anatomical support W_sp: {N_EDGES} directed pathways across {N_REG} cortical parcels")

# Bilateral ascending auditory input (contralateral RH dominant + ipsilateral LH)
w_stim = np.zeros(N_REG, dtype=np.float64)
w_stim[region_names.index("transversetemporal-rh")] = 1.0
w_stim[region_names.index("superiortemporal-rh")] = 0.4
w_stim[region_names.index("transversetemporal-lh")] = 0.8
w_stim[region_names.index("superiortemporal-lh")] = 0.3

DT = 1.0
N_SAMPLES = evoked_emp.data.shape[1]
SIM_LEN_MS = N_SAMPLES * PERIOD_MS
LOSS_WEIGHT = 500.0


def _build_erp_simulator(
    a_vec: np.ndarray,
    cv_val: float,
    coupling_a_val: float,
    weights_mat: np.ndarray,
    extra_monitors=(),
):
    m = models.Generic2dOscillator(
        a=np.asarray(a_vec, dtype=np.float64),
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
    m.configure()
    c_obj = connectivity_from_mne(
        src_mri,
        labels_all,
        weights=weights_mat.copy(),
        tract_lengths=conn_full.tract_lengths.copy(),
        normalize_weights=None,
        speed=float(cv_val),
    )
    c_obj.set_idelays(DT)
    stim_obj = patterns.StimuliRegion(
        connectivity=c_obj,
        weight=w_stim.copy(),
        temporal=equations.PulseTrain(
            parameters={"onset": 65.0, "T": 1000.0, "tau": 25.0, "amp": -0.05}
        ),
    )
    ic_zero = np.zeros((int(c_obj.idelays.max()) + 1, 2, N_REG, 1), dtype=np.float64)
    mons = (fwd_op_white.to_tvb_monitor(period_ms=PERIOD_MS),) + tuple(extra_monitors)
    return simulator.Simulator(
        model=m,
        connectivity=c_obj,
        coupling=coupling.Linear(a=np.array([float(coupling_a_val)])),
        integrator=integrators.HeunDeterministic(dt=DT),
        monitors=mons,
        stimulus=stim_obj,
        initial_conditions=ic_zero,
        simulation_length=SIM_LEN_MS,
        backend="cpp",
    ).configure()


# %% [markdown]
# ### Stage 1 — Warm-start `"stimulus.scale"`, regional `"model.a"` (`GraphLaplacianPrior`), `"cv"` (`CubicHermite`), and `"coupling.a"`
#
# Including `FitParameter("cv", bounds=(1.0, 12.0))` automatically upgrades
# delayed coupling inside `FitProblem` to $C^1$-smooth `DelayInterp.CubicHermite`
# history interpolation and pre-allocates the ring buffer horizon for `cv_min = 1.0 m/s`.

# %%
t_s1 = time.perf_counter()
sim_s1 = _build_erp_simulator(
    a_vec=np.zeros(N_REG),
    cv_val=5.0,
    coupling_a_val=0.6,
    weights_mat=W_sp,
)
prob_s1 = FitProblem(
    sim_s1,
    targets=[TrajectoryTarget(y_target, loss="mse", weight=LOSS_WEIGHT)],
    params=[
        FitParameter("stimulus.scale", initial=0.5, bounds=(0.05, 10.0)),
        FitParameter("model.a", initial=np.zeros(N_REG), bounds=(-0.6, 0.6), per_node=True),
        FitParameter("cv", initial=5.0, bounds=(1.0, 12.0)),
        FitParameter("coupling.a", initial=0.6, bounds=(0.05, 4.0)),
    ],
    priors=[
        GraphLaplacianPrior("model.a", laplacian=L_graph, alpha=5e-2),
        GaussianPrior("model.a", mean=0.0, std=0.35, weight=5e-3),
    ],
)

z0_s1 = prob_s1.initial_z()
ev_init = prob_s1.evaluate(z0_s1, compute_grad=False)
_, y_init = prob_s1.predict(z0_s1)[0]

res_s1 = ScipyOptimizer("L-BFGS-B", maxiter=35).run(prob_s1)
ev_s1 = prob_s1.evaluate(res_s1.z, compute_grad=False)
s1_elapsed = time.perf_counter() - t_s1

stim_s1 = float(res_s1.params["stimulus.scale"][0])
cv_s1 = float(res_s1.params["cv"][0])
cpl_s1 = float(res_s1.params["coupling.a"][0])
a_s1 = np.asarray(res_s1.params["model.a"], dtype=np.float64).ravel()

null_loss = LOSS_WEIGHT * null_mse
print(
    f"\nStage 1 ({s1_elapsed:.2f} s, dim={prob_s1.dim}): "
    f"data_loss {ev_init.data_loss:.3f} -> {ev_s1.data_loss:.3f} (null={null_loss:.3f}) | "
    f"stim.scale={stim_s1:.3f}, cv={cv_s1:.2f} m/s, coupling.a={cpl_s1:.2f}"
)

# %% [markdown]
# ### Stage 2 — Joint refinement with sparse directed effective connectivity $\Delta W$ (`RegularizedHorseshoePrior`)
#
# Warm-starting from Stage 1, we fix `coupling.a` at Stage 1's estimate to avoid
# global scale collinearity with additive effective connectivity deviations, and
# add `FitParameter("connectivity.weights", weight_mode="additive")` paired with
# `RegularizedHorseshoePrior(..., mode="collapsed", scale_0=0.03, slab_scale=2.0, weight=1.5e-2)`.
# The heavy-tailed horseshoe shrinks inactive edges tightly toward zero while
# allowing key directed auditory and interhemispheric callosal pathways to adapt.

# %%
t_s2 = time.perf_counter()
sim_s2 = _build_erp_simulator(
    a_vec=a_s1,
    cv_val=cv_s1,
    coupling_a_val=cpl_s1,
    weights_mat=W_sp,
)
prob_s2 = FitProblem(
    sim_s2,
    targets=[TrajectoryTarget(y_target, loss="mse", weight=LOSS_WEIGHT)],
    params=[
        FitParameter("stimulus.scale", initial=stim_s1, bounds=(0.05, 10.0)),
        FitParameter("model.a", initial=a_s1, bounds=(-0.6, 0.6), per_node=True),
        FitParameter("cv", initial=cv_s1, bounds=(1.0, 12.0)),
        FitParameter("connectivity.weights", weight_mode="additive"),
    ],
    priors=[
        GraphLaplacianPrior("model.a", laplacian=L_graph, alpha=5e-2),
        GaussianPrior("model.a", mean=0.0, std=0.35, weight=5e-3),
        RegularizedHorseshoePrior(
            "connectivity.weights",
            mode="collapsed",
            scale_0=0.03,
            slab_scale=2.0,
            weight=1.5e-2,
        ),
    ],
)

res_s2 = ScipyOptimizer("L-BFGS-B", maxiter=40).run(prob_s2)
ev_s2 = prob_s2.evaluate(res_s2.z, compute_grad=False)
s2_elapsed = time.perf_counter() - t_s2

t_fit_ms, y_fit = res_s2.outputs[0]
stim_fit = float(res_s2.params["stimulus.scale"][0])
cv_fit = float(res_s2.params["cv"][0])
a_fit = np.asarray(res_s2.params["model.a"], dtype=np.float64).ravel()
dw_fit = np.asarray(res_s2.params["connectivity.weights"], dtype=np.float64).ravel()

# Quantitative simultaneous MEG + EEG fit diagnostics
r_all = float(np.corrcoef(y_target.ravel(), y_fit.ravel())[0, 1])
r_meg = float(np.corrcoef(y_target[:, 0, meg_idx, 0].ravel(), y_fit[:, 0, meg_idx, 0].ravel())[0, 1])
r_eeg = float(np.corrcoef(y_target[:, 0, eeg_idx, 0].ravel(), y_fit[:, 0, eeg_idx, 0].ravel())[0, 1])

gfp_emp_meg = np.sqrt(np.mean(y_target[:, 0, meg_idx, 0] ** 2, axis=1))
gfp_emp_eeg = np.sqrt(np.mean(y_target[:, 0, eeg_idx, 0] ** 2, axis=1))
gfp_init_meg = np.sqrt(np.mean(y_init[:, 0, meg_idx, 0] ** 2, axis=1))
gfp_init_eeg = np.sqrt(np.mean(y_init[:, 0, eeg_idx, 0] ** 2, axis=1))
gfp_fit_meg = np.sqrt(np.mean(y_fit[:, 0, meg_idx, 0] ** 2, axis=1))
gfp_fit_eeg = np.sqrt(np.mean(y_fit[:, 0, eeg_idx, 0] ** 2, axis=1))

gfp_r_meg = float(np.corrcoef(gfp_emp_meg, gfp_fit_meg)[0, 1])
gfp_r_eeg = float(np.corrcoef(gfp_emp_eeg, gfp_fit_eeg)[0, 1])
fit_r2 = 1.0 - (ev_s2.data_loss / null_loss)
frac_sparse_05 = float(np.mean(np.abs(dw_fit) < 0.05))
frac_sparse_10 = float(np.mean(np.abs(dw_fit) < 0.10))

print(
    f"\nStage 2 ({s2_elapsed:.2f} s, dim={prob_s2.dim}): "
    f"data_loss {ev_s1.data_loss:.3f} -> {ev_s2.data_loss:.3f} "
    f"(R^2 = {fit_r2:.3f}, {100.0 * fit_r2 / subspace_r2:.1f}% of 68-parcel ceiling)"
)
print(
    f"  Recovered: stimulus.scale = {stim_fit:.3f} | cv = {cv_fit:.2f} m/s | "
    f"model.a in [{a_fit.min():+.3f}, {a_fit.max():+.3f}]"
)
print(
    f"  Simultaneous fit: all r={r_all:.3f} | MEG r={r_meg:.3f} (GFP r={gfp_r_meg:.3f}) | "
    f"EEG r={r_eeg:.3f} (GFP r={gfp_r_eeg:.3f})"
)
print(
    f"  Horseshoe sparsity ({N_EDGES} edges): {frac_sparse_05:.1%} with |dW|<0.05, "
    f"{frac_sparse_10:.1%} with |dW|<0.10, max|dW|={np.max(np.abs(dw_fit)):.3f}"
)

top_edge_idx = np.argsort(np.abs(dw_fit))[::-1]
print("  Top 8 sparse directed effective pathways (source -> target):")
for ei in top_edge_idx[:8]:
    src_nm = region_names[int(nz_cols[ei])]
    tgt_nm = region_names[int(nz_rows[ei])]
    print(f"    {src_nm:25s} -> {tgt_nm:25s}: dW = {dw_fit[ei]:+.3f}")

assert np.all(np.isfinite(y_fit))
assert ev_s2.data_loss < ev_s1.data_loss < ev_init.data_loss
assert ev_s2.data_loss < 0.72 * null_loss, (
    f"Expected >28% variance reduction vs null, got {ev_s2.data_loss:.3f} vs {null_loss:.3f}"
)
assert r_meg > 0.45 and r_eeg > 0.45, f"Expected MEG/EEG r > 0.45, got {r_meg:.3f}/{r_eeg:.3f}"
assert gfp_r_meg > 0.85 and gfp_r_eeg > 0.70, (
    f"Expected MEG/EEG GFP r > 0.85/0.70, got {gfp_r_meg:.3f}/{gfp_r_eeg:.3f}"
)
assert frac_sparse_05 > 0.65, f"Expected >65% Horseshoe sparsity, got {frac_sparse_05:.1%}"
assert 1.0 < cv_fit < 12.0, f"Expected interior conduction velocity, got {cv_fit:.3f}"

# %% [markdown]
# ## 5. Export inferred regional excitability & evoked source trajectory to `mne.SourceEstimate`
#
# Finally, we simulate the converged effective connectome $W_{\text{eff}} = W_{\text{sp}} + \Delta W$
# with an added `monitors.TemporalAverage` source monitor so we can map BOTH:
# - the inferred 68-region cortical excitability map `a_fit` (`stc_excitability`,
#   exported as a clean static 1-frame `SourceEstimate`), and
# - the full 68-region evoked source time series `V_fit(t)` (`stc_evoked_fit`)
# directly back into native `mne.SourceEstimate` objects via `tvb_to_stc`.
# (Note: `FitProblem` uses $C^1$ `CubicHermite` delay interpolation when fitting
# `cv`, whereas the standalone `Simulator` export below uses discrete integer
# step delays at `dt = 1.0 ms`.)

# %%
W_eff = W_sp.copy()
W_eff[nz_rows, nz_cols] = W_sp[nz_rows, nz_cols] + dw_fit

sim_export = _build_erp_simulator(
    a_vec=a_fit,
    cv_val=cv_fit,
    coupling_a_val=cpl_s1,
    weights_mat=W_eff,
    extra_monitors=(monitors.TemporalAverage(period=PERIOD_MS),),
)
# Apply the fitted stimulus scale directly to the pulse amplitude for export parity
sim_export.stimulus.temporal.parameters["amp"] = -0.05 * stim_fit
sim_export.configure()
_, (t_src_ms, y_src_fit) = sim_export.run()

stc_evoked_fit = tvb_to_stc(
    (t_src_ms, y_src_fit),
    src=src_mri,
    labels=labels_cort,
    subject="sample",
    tmin=0.0,
)
# Static 1-frame SourceEstimate of converged Stage 2 cortical excitability
stc_excitability = tvb_to_stc(
    (None, a_fit[None, None, :, None]),
    src=src_mri,
    labels=labels_cort,
    subject="sample",
    tmin=0.0,
)
n_verts_total = len(src_mri[0]["vertno"]) + len(src_mri[1]["vertno"])
assert isinstance(stc_evoked_fit, mne.SourceEstimate)
assert isinstance(stc_excitability, mne.SourceEstimate)
assert stc_evoked_fit.data.shape == (n_verts_total, N_SAMPLES)
assert stc_excitability.data.shape == (n_verts_total, 1)
assert np.all(np.isfinite(stc_evoked_fit.data)) and np.all(np.isfinite(stc_excitability.data))
print(
    f"\nExported MNE SourceEstimates: evoked={stc_evoked_fit.data.shape}, "
    f"excitability={stc_excitability.data.shape} (subject={stc_excitability.subject})"
)

# %% [markdown]
# ## 6. Diagnostic figure: MEG+EEG whitened fits, convergence, sparse $\Delta W$, and cortical excitability
#
# - **A**: Whitened MEG (`305 ch`) Global Field Power — empirical vs. initial vs. Stage 2 DCM-ERP fit.
# - **B**: Whitened EEG (`59 ch`) Global Field Power — empirical vs. initial vs. Stage 2 DCM-ERP fit.
# - **C**: Stage-by-stage whitened loss & $R^2$ progression (Null -> Initial -> Stage 1 -> Stage 2 vs. 68-parcel subspace ceiling).
# - **D**: Top 10 sparse directed effective connectivity deviations $\Delta W$ recovered by `RegularizedHorseshoePrior`.
# - **E**: Spike-and-slab sparsity distribution of all $\Delta W$ edges.
# - **F**: Top 12 cortical `aparc` parcels by inferred excitability $|a_{\text{fit}}|$ (stored in `stc_excitability`).

# %%
fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6))
t_emp_ms = evoked_emp.times * 1e3
t_fit_plot_ms = t_fit_ms - t_fit_ms[0]

# Panel A: Whitened MEG GFP
ax = axes[0, 0]
ax.plot(t_emp_ms, gfp_emp_meg, "k-", lw=2.3, label="Empirical MEG GFP (305 ch)")
ax.plot(t_fit_plot_ms, gfp_init_meg, ":", color="gray", lw=1.6, label="Initial guess")
ax.plot(
    t_fit_plot_ms,
    gfp_fit_meg,
    "C0-",
    lw=2.2,
    label=f"Fitted DCM-ERP (GFP r={gfp_r_meg:.2f}, ch r={r_meg:.2f})",
)
ax.axvspan(65.0, 90.0, color="gold", alpha=0.16, label="Auditory pulse")
ax.set_ylim(0.0, max(gfp_emp_meg.max(), gfp_fit_meg.max()) * 1.28)
ax.set_title("A. Simultaneous Fit — Whitened MEG (305 ch)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Whitened GFP")
ax.legend(fontsize=7.6, loc="upper right")
ax.grid(alpha=0.3)

# Panel B: Whitened EEG GFP
ax = axes[0, 1]
ax.plot(t_emp_ms, gfp_emp_eeg, "k-", lw=2.3, label="Empirical EEG GFP (59 ch)")
ax.plot(t_fit_plot_ms, gfp_init_eeg, ":", color="gray", lw=1.6, label="Initial guess")
ax.plot(
    t_fit_plot_ms,
    gfp_fit_eeg,
    "C1-",
    lw=2.2,
    label=f"Fitted DCM-ERP (GFP r={gfp_r_eeg:.2f}, ch r={r_eeg:.2f})",
)
ax.axvspan(65.0, 90.0, color="gold", alpha=0.16, label="Auditory pulse")
ax.set_ylim(0.0, max(gfp_emp_eeg.max(), gfp_fit_eeg.max()) * 1.28)
ax.set_title("B. Simultaneous Fit — Whitened Scalp EEG (59 ch)")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Whitened GFP")
ax.legend(fontsize=7.6, loc="upper right")
ax.grid(alpha=0.3)

# Panel C: Stage-by-stage loss reduction & variance explained
ax = axes[0, 2]
stage_labels = ["Null\n(zero)", "Initial\nguess", "Stage 1\n(a,cv,stim)", "Stage 2\n(+sparse dW)"]
stage_losses = [null_loss, ev_init.data_loss, ev_s1.data_loss, ev_s2.data_loss]
stage_colors = ["#999999", "#bcbd22", "C0", "C2"]
bars = ax.bar(range(len(stage_labels)), stage_losses, color=stage_colors, edgecolor="k", alpha=0.88)
ceiling_loss = null_loss * (1.0 - subspace_r2)
ax.axhline(
    ceiling_loss,
    color="crimson",
    ls="--",
    lw=1.4,
    label=f"68-parcel ceiling (R^2={subspace_r2:.2f})",
)
ax.set_xticks(range(len(stage_labels)))
ax.set_xticklabels(stage_labels, fontsize=8.2)
ax.set_ylabel("Weighted Whitened MSE")
ax.set_title(f"C. Convergence (cv={cv_fit:.2f} m/s, R^2={fit_r2:.2f})", fontsize=10.5)
for rect, val in zip(bars, stage_losses):
    ax.text(
        rect.get_x() + rect.get_width() / 2.0,
        val + null_loss * 0.02,
        f"{val:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
ax.set_ylim(0.0, max(stage_losses) * 1.18)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.3)

# Panel D: Top 10 sparse directed effective connectivity pathways (RegularizedHorseshoePrior)
ax = axes[1, 0]
top_e = top_edge_idx[:10][::-1]
edge_labels = [
    f"{region_names[int(nz_cols[e])].replace('temporal', 'temp')} -> "
    f"{region_names[int(nz_rows[e])].replace('temporal', 'temp')}"
    for e in top_e
]
edge_vals = dw_fit[top_e]
edge_colors = ["C3" if v > 0 else "C0" for v in edge_vals]
ax.barh(range(len(top_e)), edge_vals, color=edge_colors, edgecolor="k", alpha=0.88)
ax.axvline(0.0, color="k", lw=0.8)
ax.set_yticks(range(len(top_e)))
ax.set_yticklabels(edge_labels, fontsize=7.0)
ax.set_xlabel(r"Effective Connectivity Deviation $\Delta W$")
ax.set_title("D. Top 10 Sparse Pathways (Horseshoe MAP)")
ax.grid(axis="x", alpha=0.3)

# Panel E: Horseshoe sparsity distribution across all active edges
ax = axes[1, 1]
ax.hist(dw_fit, bins=35, color="C0", edgecolor="k", alpha=0.82)
ax.axvline(-0.05, color="crimson", ls="--", lw=1.1)
ax.axvline(+0.05, color="crimson", ls="--", lw=1.1, label=f"|dW|<0.05: {frac_sparse_05:.0%}")
ax.set_xlabel(rf"Inferred $\Delta W_e$ across all {N_EDGES} pathways")
ax.set_ylabel("Edge count")
ax.set_title("E. Regularized Horseshoe Sparsity Profile")
ax.legend(fontsize=8.5)
ax.grid(alpha=0.3)

# Panel F: Top 12 cortical parcels by inferred excitability |a_fit|
ax = axes[1, 2]
top_a_k = 12
top_a_idx = np.argsort(np.abs(a_fit))[::-1][:top_a_k][::-1]
top_a_names = [region_names[int(i)] for i in top_a_idx]
top_a_vals = a_fit[top_a_idx]
a_colors = [
    "C1" if any(tok in nm for tok in ("temporal", "bankssts", "supramarginal", "insula")) else "slategray"
    for nm in top_a_names
]
ax.barh(range(top_a_k), top_a_vals, color=a_colors, edgecolor="k", alpha=0.88)
ax.axvline(0.0, color="k", lw=0.8)
ax.set_yticks(range(top_a_k))
ax.set_yticklabels(top_a_names, fontsize=7.6)
ax.set_xlabel("Inferred model.a (GraphLaplacian)")
ax.set_title("F. Excitability (orange = perisylvian)")
ax.grid(axis="x", alpha=0.3)

fig.suptitle(
    "MNE-User Workflow: Drop-In TVBSourceSimulator & Delayed Whole-Brain DCM-ERP on Simultaneous MEG+EEG",
    fontsize=12.0,
    fontweight="bold",
)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
out_fig = _FIG_DIR / "mne_erp_mne_flavor.png"
fig.savefig(out_fig, dpi=150)
plt.show()
plt.close(fig)
print(
    f"\nSaved figure to {out_fig} | Total wall-clock time: {time.perf_counter() - t_demo_start:.2f} s"
)
