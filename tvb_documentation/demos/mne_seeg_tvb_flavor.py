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
# # Clinical BIDS iEEG & Multi-Shaft Bipolar sEEG `Epileptor` Simulation (TVB-User Flavor)
#
# This demo walks a **TVB user** end-to-end through clinical intracranial EEG
# (iEEG / sEEG) epilepsy modeling grounded in real human BIDS ictal data and
# `fsaverage` cortical geometry:
#
# 1. **Part I — Empirical BIDS Clinical Ictal Data -> TVB (`mne-bids`)**:
#    - Load real human presurgical ictal iEEG (`mne.datasets.epilepsy_ecog`,
#      `sub-pt1`, `ses-presurgery`, `task-ictal`, Engel class I resection) via
#      `mne_bids.read_raw_bids`, automatically reading `electrodes.tsv` in
#      `fsaverage` coordinates and `events.tsv` seizure onset (`t = 75.95 s`).
#    - Quantify the empirical ictal high-gamma (`30-100 Hz`) Hilbert log-power
#      envelope surge around seizure onset and convert the recording into a TVB
#      `TimeSeriesSEEG` with `SensorsInternal` geometry via `raw_to_tvb`.
#    - Build a `68`-region `fsaverage` `aparc` structural connectome
#      (`connectivity_from_mne` + cached CAP `20atlas` `LatentConnectome`, with
#      graceful fallback) and a patient-to-`fsaverage` `vep_inv_square_operator`,
#      ranking the highest-ictal-power cortical parcels via
#      `project_seeg_to_parcels`.
# 2. **Part II — Multi-Shaft Bipolar sEEG `Epileptor` Simulation -> MNE**:
#    - Construct a realistic 6-shaft penetrating depth sEEG implantation
#      (`36` monopolar contacts -> `30` adjacent bipolar pairs with standard
#      Marseille primed left-hemisphere notation `A'1-A'2`) targeting the right
#      mesial temporal epileptogenic network (`entorhinal-rh`,
#      `parahippocampal-rh`, `temporalpole-rh`, `inferiortemporal-rh`,
#      `lateralorbitofrontal-rh`) plus contralateral control (`entorhinal-lh`).
#    - Build BOTH forward operators on the exact same implantation:
#      - a **signed dipole `ForwardOperator`** (`auto_bipolar_seeg=True`
#        differencing fused into `G_eff = M_bip @ G_mono`) for bipolar LFP
#        waveforms, and
#      - a strictly positive **`vep_inv_square_operator(..., auto_bipolar_seeg=True)`**
#        at bipolar midpoints for VEP seizure log-power envelopes.
#    - Simulate seizure onset & propagation in C++ with the full 6-D
#      `models.Epileptor` (`backend="cpp"`), export the simulated 30-channel
#      bipolar sEEG into `mne.io.RawArray` via `tvb_to_raw(..., ch_types="seeg")`,
#      and analyze ictal spectral power and time-frequency recruitment via MNE's
#      `raw.compute_psd` and `scipy.signal.spectrogram`.

# %% [markdown]
# ## 1. Environment setup and imports
#
# We cap BLAS thread count to `1` before importing `numpy`/`scipy` for clean,
# reproducible CPU timings and configure the diagnostic figure output folder
# via `TVB_DEMO_FIG_DIR`.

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
import mne_bids
import numpy as np
from scipy.signal import hilbert, spectrogram

from tvb.datatypes.sensors import SensorsInternal
from tvb.mne import (
    ForwardOperator,
    LatentConnectome,
    connectivity_from_mne,
    group_seeg_bipolar_pairs,
    is_medial_wall_label,
    project_seeg_to_parcels,
    raw_to_tvb,
    tvb_to_raw,
    vep_inv_square_operator,
)
from tvb.simulator import coupling, integrators, models, monitors, simulator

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
# ## 2. Part I — Empirical BIDS clinical ictal iEEG -> TVB (`mne-bids`)
#
# We read `sub-pt1_ses-presurgery_task-ictal_ieeg` from the cached
# `mne.datasets.epilepsy_ecog` BIDS dataset using `mne_bids.read_raw_bids`.
# BIDS metadata automatically attaches both:
# - the clinical seizure onset/offset annotations from `events.tsv`, and
# - the `fsaverage` (`mni_tal`) 3D intracranial contact coordinates from
#   `electrodes.tsv`.

# %%
t0 = time.perf_counter()
ecog_root = pathlib.Path(
    mne.datasets.epilepsy_ecog.data_path(
        download=False, update_path=False, verbose=False
    )
)
bids_path = mne_bids.BIDSPath(
    subject="pt1",
    session="presurgery",
    task="ictal",
    datatype="ieeg",
    root=ecog_root,
)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    raw_bids = mne_bids.read_raw_bids(bids_path, verbose=False)

onset_s = float(
    next(
        o
        for o, d in zip(raw_bids.annotations.onset, raw_bids.annotations.description)
        if str(d).strip().lower() == "onset"
    )
)
offset_s = float(
    next(
        (
            o
            for o, d in zip(
                raw_bids.annotations.onset, raw_bids.annotations.description
            )
            if str(d).strip().lower() == "offset"
        ),
        onset_s + 60.0,
    )
)

# Extract a 45 s peri-ictal window (-15 s pre-ictal baseline to +30 s ictal)
PRE_S = 15.0
POST_S = 30.0
SFREQ_EMP = 250.0

crop_tmin = max(0.0, onset_s - PRE_S)
crop_tmax = min(float(raw_bids.times[-1]), onset_s + POST_S)
raw_ictal = (
    raw_bids.copy()
    .pick(picks="ecog", exclude="bads")
    .crop(tmin=crop_tmin, tmax=crop_tmax)
    .load_data()
)
raw_ictal.resample(SFREQ_EMP, verbose=False)

# Convert empirical clinical iEEG directly into TVB TimeSeriesSEEG
ts_emp = raw_to_tvb(raw_ictal)
assert ts_emp.sensors is not None
assert ts_emp.data.shape[2] == len(raw_ictal.ch_names)
assert np.all(np.isfinite(ts_emp.sensors.locations))

print(
    f"Loaded BIDS epilepsy_ecog (sub-pt1, onset={onset_s:.2f} s, offset={offset_s:.2f} s) "
    f"-> TVB {type(ts_emp).__name__}{ts_emp.data.shape} ({len(raw_ictal.ch_names)} good iEEG ch) "
    f"in {time.perf_counter() - t0:.2f} s"
)

# %% [markdown]
# ### High-gamma (`30-100 Hz`) ictal envelope surge & `fsaverage` `aparc` parcel ranking
#
# High-gamma (`30-100 Hz`) broadband log-power tracks local fast ictal firing
# tightly in human iEEG. We common-average-reference the good contacts, compute
# the `30-100 Hz` Hilbert log-envelope z-scored to the pre-ictal baseline
# (`-13..-3 s`), and project it onto the `68` cortical regions of `fsaverage`
# `aparc` using `vep_inv_square_operator` + `project_seeg_to_parcels`.

# %%
t_hg = time.perf_counter()
raw_car = raw_ictal.copy().set_eeg_reference(
    "average", ch_type="ecog", verbose=False
)
raw_hg = raw_car.copy().filter(l_freq=30.0, h_freq=100.0, verbose=False)
hg_data = raw_hg.get_data()  # (n_ch, n_t)
hg_env = np.abs(hilbert(hg_data, axis=1))
slp_emp = np.log(hg_env + 1e-12)

t_rel_emp = raw_hg.times + crop_tmin - onset_s
base_mask = (t_rel_emp >= -13.0) & (t_rel_emp <= -3.0)
ictal_mask = (t_rel_emp >= 0.0) & (t_rel_emp <= 20.0)

slp_emp_z = (slp_emp - slp_emp[:, base_mask].mean(axis=1, keepdims=True)) / (
    slp_emp[:, base_mask].std(axis=1, keepdims=True) + 1e-12
)
# Smooth with a 0.5 s boxcar for clean seizure log-power envelopes
smooth_win = max(1, int(round(0.5 * SFREQ_EMP)))
kernel = np.ones(smooth_win, dtype=np.float64) / float(smooth_win)
slp_emp_smooth = np.apply_along_axis(
    lambda v: np.convolve(v, kernel, mode="same"), 1, slp_emp_z
)

ch_ictal_surge = slp_emp_smooth[:, ictal_mask].mean(axis=1)
top_emp_ch = np.argsort(ch_ictal_surge)[::-1]
print("\nEmpirical ictal 30-100 Hz log-envelope surge (top 6 contacts):")
for rank in range(6):
    idx = int(top_emp_ch[rank])
    print(f"  #{rank + 1}: {raw_ictal.ch_names[idx]:6s} -> {ch_ictal_surge[idx]:+.2f} z")

# Load fsaverage surface source space + aparc (68 cortical parcels) + CAP 20atlas connectome.
# Note: crosscoder_20atlas_stopgap.npz is a temporary stopgap lacking verified ROI LUTs
# (labels__{i}) and tract-length views, so tract_lengths fall back to Euclidean
# inter-centroid distances and stopgap edge names await verified tvb-cap LUTs.
fs_dir = pathlib.Path(mne.datasets.fetch_fsaverage(verbose=False))
subjects_dir = fs_dir.parent
src_fs = mne.read_source_spaces(
    fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False
)
labels_all = mne.read_labels_from_annot(
    "fsaverage", parc="aparc", subjects_dir=subjects_dir, verbose=False
)
labels_cort = [lbl for lbl in labels_all if not is_medial_wall_label(lbl.name)]

try:
    latent_conn = LatentConnectome.from_default_cache("20atlas")
    conn_source = "CAP 20atlas LatentConnectome ('aparc')"
except FileNotFoundError:
    latent_conn = None
    conn_source = "distance-decaying fallback"

conn68 = connectivity_from_mne(
    src_fs,
    labels_all,
    latent_connectome=latent_conn,
    parc="aparc",
    normalize_weights="region",
    speed=6.0,
)
region_names = [str(r) for r in conn68.region_labels]
N_REG = conn68.number_of_regions
assert N_REG == 68

# Map real epilepsy_ecog contacts (fsaverage mm) to 68 aparc parcel centroids
op_emp_vep = vep_inv_square_operator(
    source_positions_mm=conn68.centres,
    sensor_positions_mm=ts_emp.sensors.locations,
    sensor_names=[str(s) for s in ts_emp.sensors.labels],
    source_names=region_names,
    eps_mm=5.0,
    auto_bipolar_seeg=False,
)
ictal_proj_mask = t_rel_emp >= -2.0
emp_proj = project_seeg_to_parcels(
    slp_emp_smooth[:, ictal_proj_mask],
    op_emp_vep,
    early_fraction=0.25,
)
emp_early_z = emp_proj["early_mean_z"]
emp_ptp_z = emp_proj["ptp_z"]
emp_rank_score = 0.5 * (emp_early_z + emp_ptp_z)
top_emp_parcels = np.argsort(emp_rank_score)[::-1]

print(
    f"\nEmpirical VEP back-projection onto fsaverage aparc ({conn_source}, "
    f"{time.perf_counter() - t_hg:.2f} s):"
)
for rank in range(6):
    ridx = int(top_emp_parcels[rank])
    print(
        f"  #{rank + 1}: {region_names[ridx]:26s} | "
        f"early_z={emp_early_z[ridx]:+.2f}, ptp_z={emp_ptp_z[ridx]:+.2f}"
    )

# Confirm right mesial temporal lobe dominance (clinical ground truth of sub-pt1)
top5_names = {region_names[int(i)] for i in top_emp_parcels[:5]}
assert "entorhinal-rh" in top5_names and "parahippocampal-rh" in top5_names

# %% [markdown]
# ## 3. Part II — Multi-shaft bipolar sEEG forward operators & 6-D `Epileptor` simulation
#
# Guided by the empirical right mesial temporal ranking above, we implant `6`
# penetrating clinical depth sEEG shafts (`6` contacts per shaft at `4 mm`
# spacing = `36` monopolar contacts -> `30` adjacent bipolar pairs via
# `auto_bipolar_seeg=True`):
#
# - `A1..A6` -> `entorhinal-rh` (primary EZ)
# - `B1..B6` -> `parahippocampal-rh` (primary EZ)
# - `TP1..TP6` -> `temporalpole-rh` (propagation zone, PZ)
# - `IT1..IT6` -> `inferiortemporal-rh` (propagation zone, PZ)
# - `OF1..OF6` -> `lateralorbitofrontal-rh` (ipsilateral frontal control)
# - `A'1..A'6` -> `entorhinal-lh` (contralateral mirror control, Marseille primed notation)
#
# On this exact 6-shaft geometry we construct **both**:
# 1. a **signed dipole `ForwardOperator`** (`G_eff = M_bip @ G_mono`,
#    infinite-medium physical dipole leadfield using real `fsaverage` cortical
#    parcel surface normals, fused with the `+1 / -1` bipolar differencing matrix
#    from `group_seeg_bipolar_pairs`) for realistic bipolar LFP waveforms, and
# 2. a strictly positive **`vep_inv_square_operator(..., auto_bipolar_seeg=True)`**
#    evaluated at bipolar midpoints for VEP seizure log-power envelope modeling.

# %%
# Reuse area-weighted unit cortical outward normals computed by connectivity_from_mne
parcel_normals = np.asarray(conn68.orientations, dtype=np.float64)

shaft_specs = [
    ("A", "entorhinal-rh", np.array([1.0, -0.05, 0.05])),
    ("B", "parahippocampal-rh", np.array([1.0, -0.10, 0.05])),
    ("TP", "temporalpole-rh", np.array([0.85, 0.35, -0.10])),
    ("IT", "inferiortemporal-rh", np.array([0.95, 0.05, -0.15])),
    ("OF", "lateralorbitofrontal-rh", np.array([0.75, 0.55, 0.15])),
    ("A'", "entorhinal-lh", np.array([-1.0, -0.05, 0.05])),
]

mono_names = []
mono_pos_mm = []
for prefix, target_reg, direction in shaft_specs:
    c_mm = conn68.centres[region_names.index(target_reg)]
    u = direction / np.linalg.norm(direction)
    for k in range(1, 7):
        mono_names.append(f"{prefix}{k}")
        mono_pos_mm.append(c_mm + (k - 1) * 4.0 * u)
mono_pos_mm = np.asarray(mono_pos_mm, dtype=np.float64)

# 1) Signed dipole ForwardOperator with auto_bipolar_seeg differencing fused into G_eff
bipolar_pairs, M_bip = group_seeg_bipolar_pairs(mono_names)
bip_names = [p[2] for p in bipolar_pairs]
assert len(bipolar_pairs) == 30
assert "A1-A2" in bip_names and "A'1-A'2" in bip_names

# Infinite-homogeneous-medium dipole leadfield: G_ij = (n_j . (r_i - r_j)) / (||r_i - r_j|| + eps)^3
diff_mm = mono_pos_mm[:, None, :] - conn68.centres[None, :, :]  # (36, 68, 3)
dist_mm = np.linalg.norm(diff_mm, axis=-1)  # (36, 68)
dot_nr = np.einsum("ijk,jk->ij", diff_mm, parcel_normals)
G_mono_dipole = dot_nr / np.power(dist_mm + 4.0, 3)
# Normalize scale so realistic ~100 uV bipolar LFP amplitudes appear in SI volts (1e-4 V)
G_mono_dipole = G_mono_dipole / (np.max(np.abs(M_bip @ G_mono_dipole)) + 1e-12) * 1.5e-4
G_bip_dipole = M_bip @ G_mono_dipole

name_to_midx = {c: i for i, c in enumerate(mono_names)}
bip_midpoints_mm = np.array(
    [0.5 * (mono_pos_mm[name_to_midx[a]] + mono_pos_mm[name_to_midx[c]]) for a, c, _ in bipolar_pairs],
    dtype=np.float64,
)
bip_sensors = SensorsInternal(
    labels=np.asarray(bip_names, dtype="U128"),
    locations=bip_midpoints_mm,
    usable=np.ones(len(bip_names), dtype=bool),
)
bip_sensors.configure()

op_dipole_bip = ForwardOperator(
    gain=G_bip_dipole,
    raw_gain=G_mono_dipole,
    ch_names=mono_names,
    out_ch_names=bip_names,
    ch_types=["seeg"] * len(mono_names),
    source_names=region_names,
    modality="SEEG",
    sensors=bip_sensors,
    montage_matrix=M_bip,
    bipolar_pairs=bipolar_pairs,
)

# 2) Strictly positive VEP inverse-square bipolar envelope operator on the same contacts
op_vep_bip = vep_inv_square_operator(
    source_positions_mm=conn68.centres,
    sensor_positions_mm=mono_pos_mm,
    sensor_names=mono_names,
    source_names=region_names,
    eps_mm=4.0,
    auto_bipolar_seeg=True,
)
assert op_vep_bip.out_ch_names == op_dipole_bip.out_ch_names
assert np.all(op_vep_bip.gain > 0.0)
assert np.min(op_dipole_bip.gain) < 0.0 and np.max(op_dipole_bip.gain) > 0.0

print(
    f"\nConstructed dual 6-shaft bipolar sEEG operators ({len(mono_names)} mono -> "
    f"{op_dipole_bip.n_out} bipolar pairs): signed dipole G{op_dipole_bip.gain.shape} "
    f"& positive VEP inv-square G{op_vep_bip.gain.shape}"
)

# %% [markdown]
# ### Full 6-D `Epileptor` seizure onset & propagation (`backend="cpp"`)
#
# We retain a sparse connectome backbone (top-12 strongest incoming weights per
# region from `conn68`, accelerating compiled C++ CSR propagation by ~8x).
# Because `crosscoder_20atlas_stopgap.npz` lacks verified ROI LUTs (`labels__{i}`)
# and tract-length views (falling back to Euclidean inter-centroid distances),
# we explicitly inject a mesial-temporal propagation backbone
# (`entorhinal-rh`, `parahippocampal-rh` -> `temporalpole-rh`, `inferiortemporal-rh`)
# rather than relying on unverified stopgap edge ordering. We set `r = 0.0018`
# (an accelerated Epileptor slow-permittivity timescale so a complete seizure
# onset and propagation unfolds cleanly within a fast `2.5 s` demo window) and
# record **both** the 30-channel signed bipolar sEEG monitor
# (`op_dipole_bip.to_tvb_monitor`) and the 68-region cortical source
# `TemporalAverage` in a single C++ pass.

# %%
t_sim = time.perf_counter()

# Sparse structural connectome (top-12 strongest incoming tracts per node)
W_full = conn68.weights.copy()
W_sp = np.zeros_like(W_full)
for i in range(N_REG):
    top_j = np.argsort(W_full[i])[::-1][:12]
    W_sp[i, top_j] = W_full[i, top_j]
# Explicit mesial-temporal propagation backbone injection (stopgap-safe until verified LUTs)
ez_regions = ["entorhinal-rh", "parahippocampal-rh"]
pz_regions = ["temporalpole-rh", "inferiortemporal-rh"]
ctrl_region = "entorhinal-lh"
ez_idx = [region_names.index(r) for r in ez_regions]
pz_idx = [region_names.index(r) for r in pz_regions]
ctrl_idx = region_names.index(ctrl_region)
for p in pz_idx:
    for e in ez_idx:
        W_sp[p, e] = max(W_sp[p, e], 0.35)
W_sp = W_sp / np.maximum(W_sp.sum(axis=1, keepdims=True), 1e-12)

conn_sim = connectivity_from_mne(
    src_fs,
    labels_all,
    weights=W_sp,
    tract_lengths=conn68.tract_lengths.copy(),
    normalize_weights=None,
    speed=6.0,
)
DT_SIM = 0.05
conn_sim.set_idelays(DT_SIM)
horizon_ep = int(conn_sim.idelays.max()) + 1

x0_sim = np.full(N_REG, -2.25, dtype=np.float64)
x0_sim[ez_idx[0]] = -1.55
x0_sim[ez_idx[1]] = -1.65
x0_sim[pz_idx[0]] = -1.94
x0_sim[pz_idx[1]] = -1.96

ep_model = models.Epileptor(
    x0=x0_sim,
    r=np.array([0.0018]),  # accelerated slow-permittivity timescale for 2.5 s demo
    Ks=np.array([-1.5]),
    Kvf=np.array([0.0]),
    Kf=np.array([0.0]),
    tt=np.array([1.0]),
)

# Deterministic full-horizon interictal resting equilibrium history (healthy x0 = -2.25)
ic_ep = np.zeros((horizon_ep, 6, N_REG, 1), dtype=np.float64)
ic_ep[:, 0] = -1.51
ic_ep[:, 1] = -10.34
ic_ep[:, 2] = 2.98
ic_ep[:, 3] = -0.78
ic_ep[:, 4] = 0.0
ic_ep[:, 5] = -0.15

PERIOD_SIM_MS = 2.0  # 500 Hz bipolar sEEG
SFREQ_SIM = 1000.0 / PERIOD_SIM_MS
SIM_LEN_MS = 2500.0

mon_bip = op_dipole_bip.to_tvb_monitor(period_ms=PERIOD_SIM_MS, voi=(0,))
mon_reg = monitors.TemporalAverage(period=PERIOD_SIM_MS)

sim_ep = simulator.Simulator(
    model=ep_model,
    connectivity=conn_sim,
    coupling=coupling.Difference(a=np.array([1.0])),
    integrator=integrators.HeunDeterministic(dt=DT_SIM),
    monitors=(mon_bip, mon_reg),
    initial_conditions=ic_ep,
    simulation_length=SIM_LEN_MS,
    backend="cpp",
).configure()

(t_bip_ms, d_bip), (t_reg_ms, d_reg) = sim_ep.run()
sim_elapsed = time.perf_counter() - t_sim
assert np.all(np.isfinite(d_bip)) and np.all(np.isfinite(d_reg))

# Check seizure onset & propagation in source space (x2 - x1)
src_lfp = d_reg[:, 0, :, 0]  # (n_t, 68)
ez_ptp = float(np.ptp(src_lfp[:, ez_idx[0]]))
pz_ptp = float(np.ptp(src_lfp[:, pz_idx[0]]))
ctrl_ptp = float(np.ptp(src_lfp[:, ctrl_idx]))
assert ez_ptp > 1.5 and pz_ptp > 0.5 and ez_ptp > 5.0 * ctrl_ptp

# Verify positive VEP envelope projection + back-projection onto aparc
src_rect_env = np.abs(src_lfp - src_lfp[:20].mean(axis=0, keepdims=True))
sim_slp = src_rect_env @ op_vep_bip.gain.T  # (n_t, 30)
sim_vep_proj = project_seeg_to_parcels(sim_slp, op_vep_bip, early_fraction=0.25)
top_sim_parcels = np.argsort(sim_vep_proj["ptp_z"])[::-1]

print(
    f"\nSimulated 6-D Epileptor ({N_REG} regions, {SIM_LEN_MS:.0f} ms @ {SFREQ_SIM:.0f} Hz) "
    f"in {sim_elapsed:.2f} s:"
)
print(
    f"  Source x2-x1 PTP: EZ ({ez_regions[0]})={ez_ptp:.2f}, "
    f"PZ ({pz_regions[0]})={pz_ptp:.2f}, Ctrl ({ctrl_region})={ctrl_ptp:.2f}"
)
print(
    f"  Simulated VEP back-projection top-3 parcels: "
    f"{[region_names[int(i)] for i in top_sim_parcels[:3]]}"
)

# %% [markdown]
# ## 4. Export simulated bipolar sEEG to MNE (`tvb_to_raw`) & spectral analysis
#
# We convert the C++ bipolar sEEG output directly into an `mne.io.RawArray`
# (`ch_types="seeg"`, `coord_frame="mri"`) via `tvb_to_raw`, then apply
# standard MNE spectral analysis (`raw_sim.compute_psd`) and a time-frequency
# spectrogram (`scipy.signal.spectrogram`) comparing the EZ lead contact
# `A1-A2` against the contralateral mirror control `A'1-A'2`.

# %%
raw_sim = tvb_to_raw(
    (t_bip_ms, d_bip),
    sensors=op_dipole_bip.sensors,
    ch_types="seeg",
    coord_frame="mri",
)
assert isinstance(raw_sim, mne.io.RawArray)
assert raw_sim.ch_names == bip_names
assert np.isclose(raw_sim.info["sfreq"], SFREQ_SIM)

# MNE Welch PSD across all 30 simulated bipolar sEEG channels
psd_sim = raw_sim.compute_psd(
    method="welch", fmin=1.0, fmax=120.0, n_fft=512, verbose=False
)
freqs_psd = psd_sim.freqs
psd_vals = psd_sim.get_data()  # (30, n_freqs), V^2/Hz

idx_ez_ch = bip_names.index("A1-A2")
idx_pz_ch = bip_names.index("TP1-TP2")
idx_ctrl_ch = bip_names.index("A'1-A'2")

bb_mask = (freqs_psd >= 5.0) & (freqs_psd <= 80.0)
ez_pow = float(psd_vals[idx_ez_ch, bb_mask].mean())
pz_pow = float(psd_vals[idx_pz_ch, bb_mask].mean())
ctrl_pow = float(psd_vals[idx_ctrl_ch, bb_mask].mean())
ez_ctrl_db = 10.0 * np.log10((ez_pow + 1e-30) / (ctrl_pow + 1e-30))
assert ez_ctrl_db > 15.0

# Time-frequency spectrogram on EZ lead contact A1-A2
sig_ez_uv = raw_sim.get_data(picks=["A1-A2"])[0] * 1e6
f_spec, t_spec, Sxx = spectrogram(
    sig_ez_uv, fs=SFREQ_SIM, nperseg=128, noverlap=112
)
spec_mask = f_spec <= 100.0

print(
    f"\nMNE bipolar sEEG RawArray{raw_sim.get_data().shape} @ {raw_sim.info['sfreq']:.0f} Hz | "
    f"5-80 Hz PSD ratio A1-A2 vs A'1-A'2 = +{ez_ctrl_db:.1f} dB "
    f"(EZ={ez_pow:.2e}, PZ={pz_pow:.2e}, Ctrl={ctrl_pow:.2e} V^2/Hz)"
)

# %% [markdown]
# ## 5. Multi-panel diagnostic figure
#
# Panel A shows the empirical `epilepsy_ecog` (`sub-pt1`) ictal `30-100 Hz`
# high-gamma log-envelope surge across the top responding contacts around
# seizure onset (`t = 75.95 s`). Panel B ranks the empirical `fsaverage`
# `aparc` cortical parcels via `project_seeg_to_parcels`. Panel C displays the
# simulated 6-D `Epileptor` bipolar sEEG traces across shafts exported via
# `tvb_to_raw`. Panel D compares the MNE Welch PSD (`A1-A2`, `TP1-TP2`,
# `A'1-A'2`) alongside the `A1-A2` time-frequency spectrogram.

# %%
fig = plt.figure(figsize=(14, 9.5), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

# Panel A: Empirical epilepsy_ecog high-gamma ictal envelope surge
ax_a = fig.add_subplot(gs[0, 0])
show_emp_chs = [int(i) for i in top_emp_ch[:6]] + [int(top_emp_ch[-1])]
quiet_ch_name = raw_ictal.ch_names[show_emp_chs[-1]]
offsets_a = np.arange(len(show_emp_chs))[::-1] * 3.8
for k, ch_i in enumerate(show_emp_chs):
    color = "#c0392b" if k < 6 else "#7f8c8d"
    lbl_a = (
        "Top-6 ictal surge contacts"
        if k == 0
        else (f"Lowest-surge control ({quiet_ch_name})" if k == 6 else None)
    )
    ax_a.plot(
        t_rel_emp,
        slp_emp_smooth[ch_i] + offsets_a[k],
        lw=1.3,
        color=color,
        label=lbl_a,
    )
ax_a.axvline(0.0, color="k", ls="--", lw=1.2, label=f"Clinical onset ({onset_s:.2f} s)")
ax_a.set_yticks(offsets_a)
ax_a.set_yticklabels([raw_ictal.ch_names[i] for i in show_emp_chs], fontsize=9)
ax_a.set_xlim(-12.0, 28.0)
ax_a.set_xlabel("Time relative to seizure onset (s)")
ax_a.set_title("A. Empirical BIDS iEEG (sub-pt1): 30–100 Hz log-envelope")
ax_a.legend(loc="upper left", fontsize=7.6, frameon=True)
ax_a.grid(alpha=0.25)

# Panel B: Empirical fsaverage aparc parcel ranking via project_seeg_to_parcels
ax_b = fig.add_subplot(gs[0, 1])
top_k = 10
top_idx_b = top_emp_parcels[:top_k][::-1]
y_pos_b = np.arange(top_k)
ax_b.barh(
    y_pos_b - 0.18,
    emp_early_z[top_idx_b],
    height=0.35,
    color="#d35400",
    label="Early onset z-score",
)
ax_b.barh(
    y_pos_b + 0.18,
    emp_ptp_z[top_idx_b],
    height=0.35,
    color="#2980b9",
    label="Ictal PTP z-score",
)
ax_b.set_yticks(y_pos_b)
ax_b.set_yticklabels([region_names[int(i)] for i in top_idx_b], fontsize=8.5)
ax_b.axvline(0.0, color="k", lw=0.8)
ax_b.set_xlabel("VEP back-projected feature (z-score)")
ax_b.set_title("B. Empirical VEP inverse-square ranking on fsaverage aparc")
ax_b.legend(loc="lower right", fontsize=8, frameon=True)
ax_b.grid(axis="x", alpha=0.25)

# Panel C: Simulated 6-D Epileptor bipolar sEEG traces (MNE RawArray)
ax_c = fig.add_subplot(gs[1, 0])
rep_chs = ["A1-A2", "B1-B2", "TP1-TP2", "IT1-IT2", "OF1-OF2", "A'1-A'2"]
rep_tags = [
    "A1-A2 (EZ)",
    "B1-B2 (EZ)",
    "TP1-TP2 (PZ)",
    "IT1-IT2 (PZ)",
    "OF1-OF2 (Ipsi)",
    "A'1-A'2 (Ctrl)",
]
rep_colors = ["#c0392b", "#e74c3c", "#e67e22", "#f39c12", "#2980b9", "#7f8c8d"]
sim_data_uv = raw_sim.get_data(picks=rep_chs) * 1e6
t_sim_s = raw_sim.times
step_uv = max(float(np.ptp(sim_data_uv[0])) * 0.95, 50.0)
offsets_c = np.arange(len(rep_chs))[::-1] * step_uv
for k in range(len(rep_chs)):
    ax_c.plot(t_sim_s, sim_data_uv[k] + offsets_c[k], lw=1.0, color=rep_colors[k])
ax_c.set_yticks(offsets_c)
ax_c.set_yticklabels(rep_tags, fontsize=8.5)
ax_c.set_xlabel("Simulation time (s)")
ax_c.set_title("C. Simulated 6-D Epileptor bipolar sEEG (C++ -> MNE RawArray)")
ax_c.grid(alpha=0.25)

# Panel D: MNE Welch PSD + A1-A2 Spectrogram (inset/split)
sub_gs = gs[1, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.14)
ax_d1 = fig.add_subplot(sub_gs[0, 0])
ax_d1.semilogy(freqs_psd, psd_vals[idx_ez_ch], color="#c0392b", lw=1.6, label="A1-A2 (EZ)")
ax_d1.semilogy(freqs_psd, psd_vals[idx_pz_ch], color="#e67e22", lw=1.4, label="TP1-TP2 (PZ)")
ax_d1.semilogy(
    freqs_psd, psd_vals[idx_ctrl_ch], color="#7f8c8d", lw=1.3, ls="--", label="A'1-A'2 (Ctrl)"
)
ax_d1.set_xlim(1.0, 100.0)
ax_d1.set_xlabel("Frequency (Hz)")
ax_d1.set_ylabel("PSD (V²/Hz)")
ax_d1.set_title(f"D. MNE Welch PSD (+{ez_ctrl_db:.1f} dB EZ/Ctrl) & A1-A2 spectrogram")
ax_d1.legend(loc="upper right", fontsize=8, frameon=True)
ax_d1.grid(alpha=0.25)

ax_d2 = fig.add_subplot(sub_gs[1, 0])
pcm = ax_d2.pcolormesh(
    t_spec,
    f_spec[spec_mask],
    10.0 * np.log10(Sxx[spec_mask] + 1e-12),
    shading="gouraud",
    cmap="magma",
)
ax_d2.set_xlabel("Time (s)")
ax_d2.set_ylabel("Freq (Hz)")
fig.colorbar(pcm, ax=ax_d2, label="dB (µV²/Hz)", pad=0.02)

fig.suptitle(
    "TVB <-> MNE Clinical iEEG & Bipolar sEEG Epileptor Workflow (TVB-User Flavor)",
    fontsize=12.5,
    fontweight="bold",
)
fig_path = _FIG_DIR / "mne_seeg_tvb_flavor.png"
fig.savefig(fig_path, dpi=140)
plt.show()
plt.close(fig)

print(
    f"\nSaved diagnostic figure to {fig_path} | "
    f"total demo runtime = {time.perf_counter() - t_demo_start:.2f} s"
)
