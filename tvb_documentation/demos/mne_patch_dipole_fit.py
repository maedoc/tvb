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
# # Neural-Field Patch Dipole Fit on Real On-Scalp OPM-MEG & Matched Cryogenic SQUID-MEG
#
# Classical equivalent current dipole fitting (:func:`mne.fit_dipole`) collapses
# cortical activity into a zero-volume point source with no spatial extent,
# ignoring both **cortical folding / opposing sulcal-wall cancellation** and
# **lateral neural-field wave spread** across the evoked window.
#
# This demo applies :func:`tvb.mne.patch.fit_neural_field_patch` to the real
# `mne.datasets.opm` median-nerve somatosensory evoked field (SEF) dataset
# (`OPM_sample` — the same subject recorded with both wearable on-scalp
# **OPM-MEG** and whole-head cryogenic **SQUID-MEG**):
#
# 1. **Part I — Real On-Scalp OPM-MEG Median-Nerve SEF (vs. `mne.fit_dipole`)**:
#    - Localize the M50 peak with classical :func:`mne.fit_dipole` as baseline.
#    - Extract a folded cortical submesh around right S1 (`rh.BA3b_exvivo`) with
#      exact geodesic distances (`tvb-gdist`) and vertex-level whitened leadfields.
#    - **Stage 1**: Compute the exact Bayesian posterior $P(v_0, \sigma \mid Y)$
#      over cortical position $v_0$ and patch radius $\sigma$ (mm), capturing
#      opposing central-sulcus dipole cancellation and computing the marginal
#      Bayes factor for a finite patch vs. point dipole ($\sigma = 0$).
#    - **Stage 2**: Refine spatiotemporal evoked dynamics (`20..85 ms`) with a
#      vertex-level TVB Mosaic neural-field subnetwork (sparse geodesic
#      `IntraProjection` lateral coupling + exact C++ reverse-mode adjoints via
#      :class:`~tvb.simulator.fit.FitProblem`).
# 2. **Part II — On-Scalp OPM-MEG vs. Matched Cryogenic SQUID-MEG Ground-Truth
#    Spatial Extent Identifiability (`OPM_sample`, Same Subject)**:
#    - Build the matched cryogenic SQUID forward model on the exact same subject
#      and S1 cortical patch (`SQUID_SEF.fif`, `SQUID-trans.fif`, `SQUID_empty_room.fif`).
#    - Benchmark posterior recovery of ground-truth patches
#      $\sigma_{\text{true}} \in \{0\ \text{mm (point control)},\ 8\ \text{mm},\ 18\ \text{mm}\}$
#      across **On-Scalp OPM (9 ch)**, **Matched-Count SQUID (9 nearest mags over S1)**,
#      and **Whole-Head SQUID (306 ch)** under **both** matched physiological moment
#      (`Q = 10 nAm`, real empty-room noise) and matched whitened SNR (isolating pure
#      sensor proximity & leadfield geometry from hardware noise-floor differences).

# %% [markdown]
# ## 1. Environment setup and imports

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import copy
import pathlib
import time

import matplotlib.pyplot as plt
import mne
from mne.io.constants import FIFF
import numpy as np

from tvb.mne.patch import (
    extract_cortical_patch,
    fit_neural_field_patch,
    geodesic_gaussian_kernel,
    patch_vertex_forward,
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
# ## 2. Part I — Load real `mne.datasets.opm` on-scalp OPM-MEG SEF & run `mne.fit_dipole` baseline

# %%
t0 = time.perf_counter()
data_path = pathlib.Path(
    mne.datasets.opm.data_path(download=False, update_path=False, verbose=False)
)
subjects_dir = data_path / "subjects"
opm_dir = data_path / "MEG" / "OPM"
squid_dir = data_path / "MEG" / "SQUID"

# Load OPM SEF recording, empty-room noise, precomputed OPM forward, and BA3b label
raw_opm = mne.io.read_raw_fif(opm_dir / "OPM_SEF_raw.fif", preload=True, verbose=False)
er_opm = mne.io.read_raw_fif(opm_dir / "OPM_empty_room_raw.fif", preload=True, verbose=False)
fwd_opm = mne.read_forward_solution(opm_dir / "OPM_sample-fwd.fif", verbose=False)
ba3b_rh = mne.read_label(subjects_dir / "OPM_sample" / "label" / "rh.BA3b_exvivo.label")

events_opm = mne.find_events(raw_opm, min_duration=0.002, verbose=False)
raw_opm_filt = raw_opm.copy().notch_filter(np.arange(50, 251, 50), verbose=False).filter(2.0, 90.0, verbose=False)
er_opm_filt = er_opm.copy().notch_filter(np.arange(50, 251, 50), verbose=False).filter(2.0, 90.0, verbose=False)
cov_opm = mne.compute_raw_covariance(er_opm_filt, verbose=False)

# Median-nerve stimulation trigger (event_id = 257, 201 trials)
epochs_opm = mne.Epochs(
    raw_opm_filt,
    events_opm,
    event_id=257,
    tmin=-0.1,
    tmax=0.2,
    baseline=(-0.1, -0.005),
    preload=True,
    verbose=False,
)
evoked_opm = epochs_opm.average()
evoked_opm_win = evoked_opm.copy().crop(0.020, 0.085)

# Identify M50 peak latency for baseline mne.fit_dipole
gfp_opm = np.sqrt(np.mean(evoked_opm_win.data ** 2, axis=0))
peak_idx = int(np.argmax(gfp_opm))
t_peak_s = float(evoked_opm_win.times[peak_idx])

print(
    f"Loaded OPM SEF ({evoked_opm.nave} trials, {len(evoked_opm.ch_names)} ch, "
    f"M50 peak @ {t_peak_s * 1e3:.1f} ms, GFP={gfp_opm[peak_idx] * 1e15:.1f} fT) "
    f"in {time.perf_counter() - t0:.2f} s"
)

# Build fast 1-layer inner-skull MEG BEM solution (exact for MEG)
t_bem = time.perf_counter()
bem_1 = mne.make_bem_model(
    "OPM_sample", ico=3, conductivity=(0.3,), subjects_dir=subjects_dir, verbose=False
)
bem_sol_1 = mne.make_bem_solution(bem_1, verbose=False)
trans_opm = mne.transforms.Transform("head", "mri")  # OPM sensors are in MRI coordinates

# Baseline classical point dipole fit at M50 peak via mne.fit_dipole
t_dip = time.perf_counter()
with mne.use_coil_def(opm_dir / "coil_def.dat"):
    dip_opm, _ = mne.fit_dipole(
        evoked_opm.copy().crop(t_peak_s, t_peak_s),
        cov_opm,
        bem_sol_1,
        trans=trans_opm,
        verbose=False,
    )
trans_head_to_mri_opm = (
    mne.transforms.invert_transform(trans_opm)
    if trans_opm["from"] == FIFF.FIFFV_COORD_MRI
    else trans_opm
)
dip_pos_mm = (
    mne.transforms.apply_trans(
        trans_head_to_mri_opm, np.asarray(dip_opm.pos[0], dtype=np.float64)
    )
    * 1e3
)
dip_gof_peak = float(dip_opm.gof[0])

# Distance of classical dipole to nearest rh.BA3b_exvivo vertex
ba3b_pos_mm = np.asarray(ba3b_rh.pos, dtype=np.float64) * 1e3
dist_dip_to_ba3b_mm = float(np.min(np.linalg.norm(ba3b_pos_mm - dip_pos_mm[None, :], axis=1)))
dist_dip_to_ba3b_centroid_mm = float(np.linalg.norm(ba3b_pos_mm.mean(axis=0) - dip_pos_mm))

print(
    f"Baseline mne.fit_dipole @ {t_peak_s * 1e3:.1f} ms ({time.perf_counter() - t_dip:.2f} s): "
    f"pos={np.round(dip_pos_mm, 1)} mm | peak GOF={dip_gof_peak:.2f}% | "
    f"dist to rh.BA3b={dist_dip_to_ba3b_mm:.2f} mm (centroid {dist_dip_to_ba3b_centroid_mm:.2f} mm) | "
    f"extent=0.0 mm (unmodeled)"
)

# %% [markdown]
# ## 3. Extract folded S1 cortical patch & fit TVB neural-field patch model (Stage 1 + Stage 2)

# %%
t_patch = time.perf_counter()
patch = extract_cortical_patch(
    fwd_opm,
    center_mri_mm=dip_pos_mm,
    hemi="rh",
    radius_mm=40.0,
)
pf_opm = patch_vertex_forward(
    fwd_opm,
    patch,
    info=evoked_opm.info,
    noise_cov=cov_opm,
    nave=float(evoked_opm.nave),
)
print(
    f"Extracted folded S1 patch ({patch.hemi}, V={patch.n_vertices} vertices, "
    f"F={len(patch.tris)} tris, radius={patch.radius_mm:.0f} mm geodesic) "
    f"in {time.perf_counter() - t_patch:.2f} s"
)

SIGMA_GRID_REAL = (0.0, 2.0, 4.0, 6.0, 9.0, 12.0, 16.0, 20.0, 26.0, 34.0)

t_fit = time.perf_counter()
res_opm = fit_neural_field_patch(
    evoked_opm,
    pf_opm,
    patch,
    tmin=0.020,
    tmax=0.085,
    sigma_grid_mm=SIGMA_GRID_REAL,
    overdispersion="auto",
    n_eff_time="bandwidth",
    refine_neural_field=True,
    dt_ms=1.0,
    kernel_sigma_mm=6.0,
    lateral_cv_mm_ms=1.5,
    maxiter=45,
    return_stc=True,
)
fit_elapsed = time.perf_counter() - t_fit

dist_patch_to_ba3b_mm = float(
    np.min(np.linalg.norm(ba3b_pos_mm - res_opm.center_mri_mm[None, :], axis=1))
)
is_inside_ba3b = int(res_opm.center_src_vertex) in set(int(v) for v in ba3b_rh.vertices)

print(f"\n=== Part I: Real OPM-MEG Median-Nerve SEF (20-85 ms) [{fit_elapsed:.2f} s] ===")
print(
    f"  MAP center (MRI mm): {np.round(res_opm.center_mri_mm, 1)} "
    f"(src vertex {res_opm.center_src_vertex}, dist to rh.BA3b={dist_patch_to_ba3b_mm:.2f} mm, "
    f"inside BA3b={is_inside_ba3b})"
)
print(
    f"  Patch extent sigma : MAP={res_opm.sigma_map_mm:.1f} mm | "
    f"mean={res_opm.sigma_mean_mm:.1f} mm | 90% CI=[{res_opm.sigma_ci90_mm[0]:.1f}, {res_opm.sigma_ci90_mm[1]:.1f}] mm"
)
print(
    f"  Marginal log BF (patch vs point): {res_opm.log_bayes_factor_patch_vs_point:+.2f} "
    f"(n_eff_time={res_opm.n_eff_time:.1f}, tau_eff={res_opm.noise_scale_eff:.2f})"
)
print(
    f"  Window GOF (20-85 ms): cortical point dipole={res_opm.gof_point_dipole:.2f}% | "
    f"Stage-1 patch={res_opm.gof_patch:.2f}% | Stage-2 Mosaic neural field={res_opm.gof_neural_field:.2f}%"
)
print(
    f"  Stage-2 C++ adjoint loss: {res_opm.mosaic_loss_init:.4e} -> {res_opm.mosaic_loss_final:.4e} "
    f"({(1.0 - res_opm.mosaic_loss_final / res_opm.mosaic_loss_init) * 100.0:.1f}% reduction)"
)
print(f"  Stage-2 neural-field params: { {k: round(v, 4) for k, v in res_opm.mosaic_params.items()} }")
print(
    "  Central-sulcus cancellation @ MAP center: "
    + ", ".join(f"{s:.0f}mm:{c * 100:.0f}%" for s, c in zip(SIGMA_GRID_REAL, res_opm.sulcal_cancellation_curve))
)

# %% [markdown]
# ## 4. Part II — OPM-MEG vs. Matched Cryogenic SQUID-MEG Ground-Truth Extent Recovery (`OPM_sample`)
#
# We construct the cryogenic 306-channel SQUID forward operator on the **exact
# same subject (`OPM_sample`)** and **exact same 303-vertex S1 cortical patch**,
# whitened with the empirical SQUID empty-room noise covariance (`SQUID_empty_room.fif`).
#
# We compare three sensor geometries across
# $\sigma_{\text{true}} \in \{0.0, 8.0, 18.0\}\ \text{mm}$ centered in `rh.BA3b`:
#
# 1. **On-Scalp OPM-MEG (9 magnetometers)** — wearable array sitting right on the scalp over S1.
# 2. **Matched-Count Cryogenic SQUID-MEG (9 closest magnetometers over S1)** — isolates the
#    physical effect of on-scalp sensor proximity at identical channel count (`C = 9`).
# 3. **Whole-Head Cryogenic SQUID-MEG (306 channels: 102 mag + 204 grad)** — full cryogenic array.
#
# We report **two complementary regimes** (`5` Monte Carlo noise realizations per extent,
# with synthetic noise projected onto each whitener's non-null range subspace so SQUID-306
# noise never leaks into its ~13 SSP nullspace modes):
# - **Regime A (Matched physiological moment)**: `Q = 10 nAm`, `nave = 100` trials, using each
#   system's real empirical empty-room noise floor (cryogenic SQUID mag median ~74 fT vs. 2019
#   prototype single-axis OPM 171–2079 fT).
# - **Regime B (Matched whitened SNR)**: equal total whitened signal energy across all three
#   arrays, isolating pure sensor-to-cortex proximity and leadfield spatial resolution from
#   hardware noise-floor differences.

# %%
t_sq = time.perf_counter()
src_oct6 = mne.read_source_spaces(
    subjects_dir / "OPM_sample" / "bem" / "OPM_sample-oct6-src.fif", verbose=False
)
# Restrict SourceSpaces strictly to the exact 303 rh patch vertices for fast exact BEM forward
src_patch = copy.deepcopy(src_oct6)
src_patch[0]["vertno"] = np.array([], dtype=np.int64)
src_patch[0]["inuse"] = np.zeros_like(src_patch[0]["inuse"])
src_patch[0]["nuse"] = 0
src_patch[0]["use_tris"] = None
src_patch[0]["nuse_tri"] = 0

patch_verts_sorted = np.sort(patch.vertices)
src_patch[1]["vertno"] = patch_verts_sorted
src_patch[1]["inuse"] = np.zeros_like(src_patch[1]["inuse"])
src_patch[1]["inuse"][patch_verts_sorted] = 1
src_patch[1]["nuse"] = len(patch_verts_sorted)
src_patch[1]["use_tris"] = None
src_patch[1]["nuse_tri"] = 0

raw_sq = mne.io.read_raw_fif(squid_dir / "SQUID_SEF.fif", preload=False, verbose=False)
trans_sq = mne.read_trans(squid_dir / "SQUID-trans.fif", verbose=False)
fwd_sq = mne.make_forward_solution(
    raw_sq.info,
    trans=trans_sq,
    src=src_patch,
    bem=bem_sol_1,
    meg=True,
    eeg=False,
    verbose=False,
)

er_sq = mne.io.read_raw_fif(squid_dir / "SQUID_empty_room.fif", preload=True, verbose=False)
er_sq.notch_filter(np.arange(50, 251, 50), verbose=False).filter(2.0, 90.0, verbose=False)
cov_sq = mne.compute_raw_covariance(er_sq, verbose=False)

# Identify the 9 SQUID magnetometers closest to the S1 patch center (in MRI coordinates).
# Guard transform direction explicitly: SQUID-trans.fif is already head -> MRI!
trans_head_to_mri = (
    mne.transforms.invert_transform(trans_sq)
    if trans_sq["from"] == FIFF.FIFFV_COORD_MRI
    else trans_sq
)
dev_head_t = raw_sq.info["dev_head_t"]
mag_picks_sq = mne.pick_types(raw_sq.info, meg="mag", exclude="bads")
mag_pos_mri_mm = []
mag_names_sq = []
for idx in mag_picks_sq:
    loc_dev = raw_sq.info["chs"][idx]["loc"][:3]
    loc_head = mne.transforms.apply_trans(dev_head_t, loc_dev)
    loc_mri = mne.transforms.apply_trans(trans_head_to_mri, loc_head) * 1e3
    mag_pos_mri_mm.append(loc_mri)
    mag_names_sq.append(raw_sq.info["ch_names"][idx])
mag_pos_mri_mm = np.asarray(mag_pos_mri_mm, dtype=np.float64)
d_mag_to_s1 = np.linalg.norm(mag_pos_mri_mm - res_opm.center_mri_mm[None, :], axis=1)
nearest9_idx = np.argsort(d_mag_to_s1)[:9]
squid_9mag_names = [mag_names_sq[i] for i in nearest9_idx]

# For the 9-magnetometer SQUID subset, drop whole-head 13-vector autossp projectors
# (otherwise 13 whole-head SSP vectors collapse a 9-channel subspace!) to compare
# unprojected 9-sensor on-scalp OPM vs. unprojected 9-sensor cryogenic SQUID fairly.
er_sq9 = er_sq.copy().pick(squid_9mag_names)
er_sq9.del_proj()
cov_sq9 = mne.compute_raw_covariance(er_sq9, verbose=False)
info_sq9 = raw_sq.copy().pick(squid_9mag_names).info
with info_sq9._unlock():
    info_sq9["projs"] = []

# Empirical empty-room noise floor comparison (2-90 Hz filtered)
opm_er_stds_ft = np.std(er_opm_filt.get_data(picks="meg"), axis=1) * 1e15
sq_mag_er_stds_ft = np.std(er_sq.get_data(picks="mag"), axis=1) * 1e15

# Measure true stand-off distances from S1 MAP center to sensors in MRI coordinates
opm_dev_head_t = raw_opm.info["dev_head_t"]
opm_pos_mm = np.array(
    [
        mne.transforms.apply_trans(
            trans_head_to_mri_opm,
            mne.transforms.apply_trans(opm_dev_head_t, raw_opm.info["chs"][i]["loc"][:3]),
        )
        for i in mne.pick_types(raw_opm.info, meg=True)
    ]
) * 1e3
opm_min_dist_mm = float(np.min(np.linalg.norm(opm_pos_mm - res_opm.center_mri_mm[None, :], axis=1)))
sq_min_dist_mm = float(np.min(d_mag_to_s1))

NAVE_BENCH = 100.0
pf_opm_bench = patch_vertex_forward(
    fwd_opm, patch, info=evoked_opm.info, noise_cov=cov_opm, nave=NAVE_BENCH
)
pf_sq9_bench = patch_vertex_forward(
    fwd_sq, patch, info=info_sq9, noise_cov=cov_sq9, picks=squid_9mag_names, nave=NAVE_BENCH
)
pf_sq306_bench = patch_vertex_forward(
    fwd_sq, patch, info=raw_sq.info, noise_cov=cov_sq, picks="meg", nave=NAVE_BENCH
)

print(
    f"\nBuilt matched SQUID forward + empty-room cov in {time.perf_counter() - t_sq:.2f} s | "
    f"min sensor distance to S1: OPM={opm_min_dist_mm:.1f} mm vs SQUID={sq_min_dist_mm:.1f} mm"
)
print(f"  Nearest 9 SQUID mags over S1: {squid_9mag_names}")
print(
    f"  Empty-room noise floor (2-90 Hz): SQUID mag median={np.median(sq_mag_er_stds_ft):.1f} fT "
    f"(range {np.min(sq_mag_er_stds_ft):.1f}-{np.max(sq_mag_er_stds_ft):.1f} fT) vs. "
    f"2019 prototype OPM={np.min(opm_er_stds_ft):.1f}-{np.max(opm_er_stds_ft):.1f} fT "
    f"(median {np.median(opm_er_stds_ft):.1f} fT)"
)

# Ground-truth benchmark on rh.BA3b center across sigma_true in {0, 8, 18} mm
TRUE_SIGMAS = (0.0, 8.0, 18.0)
SIGMA_GRID_BENCH = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 22.0, 26.0, 32.0])
Q_AMP_AM = 10.0e-9  # 10 nA*m realistic physiological S1 evoked moment
MATCHED_FROB_SNR = 35.0  # Fixed total whitened Frobenius norm ||Y_clean||_F isolating geometry
N_T_BENCH = 24
TIMES_BENCH = np.arange(N_T_BENCH, dtype=np.float64) * 0.002
WF_BENCH = np.sin(np.linspace(0.0, np.pi, N_T_BENCH))
N_SEEDS = 5

# Ground-truth vertex inside rh.BA3b near the OPM MAP peak
ba3b_vset = set(int(v) for v in ba3b_rh.vertices)
in_ba3b_local = [i for i, v in enumerate(patch.vertices) if int(v) in ba3b_vset]
if in_ba3b_local:
    gt_center_idx = min(in_ba3b_local, key=lambda i: float(patch.geodesic_mm[res_opm.center_vertex, i]))
else:
    gt_center_idx = res_opm.center_vertex

modalities = [
    ("OPM (9 ch, on-scalp)", pf_opm_bench, "#d62728"),
    ("SQUID (9 nearest mag)", pf_sq9_bench, "#ff7f0e"),
    ("SQUID (306 ch, whole-head)", pf_sq306_bench, "#1f77b4"),
]


def _whitener_range_basis(pf_obj) -> np.ndarray:
    """Orthonormal basis U_range for the whitener's non-null subspace (excludes SSP nullspace)."""
    if pf_obj.whitener is None:
        return np.eye(pf_obj.n_channels, dtype=np.float64)
    U, s, _ = np.linalg.svd(pf_obj.whitener, full_matrices=False)
    keep = s > 1e-10 * (s[0] if s.size > 0 else 1.0)
    return np.ascontiguousarray(U[:, keep], dtype=np.float64)


def _run_benchmark(regime: str) -> dict:
    results = {}
    for mod_name, pf_mod, _ in modalities:
        results[mod_name] = {}
        U_range = _whitener_range_basis(pf_mod)
        eff_dof = max(int(U_range.shape[1]), 1) * N_T_BENCH
        for s_true in TRUE_SIGMAS:
            w_true = geodesic_gaussian_kernel(
                patch.geodesic_mm[gt_center_idx],
                s_true,
                vertex_areas_mm2=patch.vertex_areas_mm2,
                normalize=True,
            )
            g_true = pf_mod.gain @ w_true
            if regime == "matched_moment":
                Y_clean = np.outer(g_true, Q_AMP_AM * WF_BENCH)
            else:
                Y_raw = np.outer(g_true, WF_BENCH)
                Y_clean = Y_raw * (MATCHED_FROB_SNR / max(float(np.linalg.norm(Y_raw)), 1e-15))
            frob_snr = float(np.linalg.norm(Y_clean))
            snr_rms = frob_snr / np.sqrt(float(eff_dof))

            sigma_maps, sigma_means, ci_widths, pos_errs = [], [], [], []
            post_avg = np.zeros_like(SIGMA_GRID_BENCH)

            for seed in range(N_SEEDS):
                rng = np.random.default_rng(2026 + 100 * int(s_true) + seed)
                z_raw = rng.normal(0.0, 1.0, size=Y_clean.shape)
                # Project noise strictly onto the whitener's non-null range subspace
                noise_w = U_range @ (U_range.T @ z_raw)
                Y_obs = Y_clean + noise_w
                r_fit = fit_neural_field_patch(
                    Y_obs,
                    pf_mod,
                    patch,
                    times=TIMES_BENCH,
                    sigma_grid_mm=SIGMA_GRID_BENCH,
                    overdispersion="none",
                    refine_neural_field=False,
                    return_stc=False,
                )
                sigma_maps.append(r_fit.sigma_map_mm)
                sigma_means.append(r_fit.sigma_mean_mm)
                ci_widths.append(r_fit.sigma_ci90_mm[1] - r_fit.sigma_ci90_mm[0])
                pos_errs.append(float(patch.geodesic_mm[gt_center_idx, r_fit.center_vertex]))
                post_avg += r_fit.posterior_sigma

            post_avg /= float(N_SEEDS)
            results[mod_name][s_true] = {
                "frob_snr": frob_snr,
                "snr": snr_rms,
                "sigma_map_mean": float(np.mean(sigma_maps)),
                "sigma_mean_avg": float(np.mean(sigma_means)),
                "ci90_width_mean": float(np.mean(ci_widths)),
                "pos_err_mean": float(np.mean(pos_errs)),
                "posterior_sigma_avg": post_avg,
            }
            b = results[mod_name][s_true]
            print(
                f"  {mod_name:26s} | true={s_true:4.1f} mm (||Y||={b['frob_snr']:5.1f}, RMS={b['snr']:4.2f}) -> "
                f"MAP={b['sigma_map_mean']:4.1f} mm, E[sigma]={b['sigma_mean_avg']:4.1f} mm, "
                f"CI90_w={b['ci90_width_mean']:4.1f} mm, pos_err={b['pos_err_mean']:4.1f} mm"
            )
    return results


print(
    f"\n=== Part II-A: Matched Moment (Q={Q_AMP_AM * 1e9:.0f} nAm, nave={NAVE_BENCH:.0f}, "
    f"real empty-room noise, {N_SEEDS} seeds) ==="
)
bench_results = _run_benchmark("matched_moment")

print(
    f"\n=== Part II-B: Matched Whitened SNR (||Y_clean||_F={MATCHED_FROB_SNR:.0f}, "
    f"isolating pure leadfield geometry, {N_SEEDS} seeds) ==="
)
bench_results_snr = _run_benchmark("matched_snr")

# %% [markdown]
# ## 5. Publication Figure (`mne_patch_dipole_fit.png`)

# %%
fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=160)
plt.subplots_adjust(wspace=0.30, hspace=0.34, left=0.06, right=0.97, top=0.90, bottom=0.08)

fig.suptitle(
    "TVB Neural-Field Patch Dipole Fit vs. Classical mne.fit_dipole — Real OPM-MEG & Matched SQUID-MEG (OPM_sample)",
    fontsize=13.5,
    fontweight="bold",
    y=0.96,
)

# --- Panel A: Folded S1 cortical patch map (lateral sagittal projection Y vs Z) ---
ax = axes[0, 0]
yy = patch.rr_mm[:, 1]
zz = patch.rr_mm[:, 2]
ba3b_mask = np.array([int(v) in ba3b_vset for v in patch.vertices])
w_norm = res_opm.patch_weights_map / max(float(np.max(res_opm.patch_weights_map)), 1e-12)

# Background folded cortical patch colored by MAP spatial extent kernel
sc = ax.scatter(
    yy,
    zz,
    c=w_norm,
    cmap="magma",
    s=28,
    alpha=0.88,
    edgecolors="none",
    zorder=2,
)
# Highlight anatomical rh.BA3b_exvivo primary somatosensory vertices
ax.scatter(
    yy[ba3b_mask],
    zz[ba3b_mask],
    facecolors="none",
    edgecolors="#00b4d8",
    s=42,
    linewidths=0.9,
    alpha=0.75,
    label="rh.BA3b (S1 anatomy)",
    zorder=3,
)
# Classical mne.fit_dipole marker vs TVB MAP patch center
ax.scatter(
    [dip_pos_mm[1]],
    [dip_pos_mm[2]],
    marker="X",
    s=130,
    color="#2ec4b6",
    edgecolors="black",
    linewidths=1.0,
    label=f"mne.fit_dipole ({dist_dip_to_ba3b_mm:.1f} mm to BA3b)",
    zorder=5,
)
ax.scatter(
    [res_opm.center_mri_mm[1]],
    [res_opm.center_mri_mm[2]],
    marker="*",
    s=190,
    color="#ffd166",
    edgecolors="black",
    linewidths=1.0,
    label=f"TVB Patch MAP (σ={res_opm.sigma_map_mm:.0f} mm)",
    zorder=6,
)
cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("MAP Patch Weight w(v)", fontsize=8.5)
ax.set_xlabel("Anterior–Posterior Y (MRI mm)", fontsize=9.5)
ax.set_ylabel("Inferior–Superior Z (MRI mm)", fontsize=9.5)
ax.set_title("A. Real OPM-MEG SEF: Folded S1 Patch Map", fontsize=10.5, fontweight="bold")
ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
ax.grid(True, alpha=0.22)

# --- Panel B: Real OPM-MEG SEF Bayesian Extent Posterior P(sigma | Y) & Sulcal Cancellation ---
ax = axes[0, 1]
sig_r = np.asarray(SIGMA_GRID_REAL, dtype=np.float64)
ax.bar(
    sig_r,
    res_opm.posterior_sigma,
    width=1.7,
    color="#d62728",
    alpha=0.78,
    edgecolor="black",
    linewidth=0.6,
    label=r"$P(\sigma \mid Y)$ (Real OPM SEF)",
)
ax.axvline(
    res_opm.sigma_mean_mm,
    color="#7f0000",
    linestyle="--",
    linewidth=1.6,
    label=f"Mean={res_opm.sigma_mean_mm:.1f} mm (90% CI [{res_opm.sigma_ci90_mm[0]:.0f}, {res_opm.sigma_ci90_mm[1]:.0f}])",
)
ax.set_xlabel(r"Cortical Patch Extent $\sigma$ (mm geodesic)", fontsize=9.5)
ax.set_ylabel(r"Posterior Probability $P(\sigma \mid Y)$", color="#b2182b", fontsize=9.5)
ax.tick_params(axis="y", labelcolor="#b2182b")
ax.set_ylim(0.0, min(1.08, float(np.max(res_opm.posterior_sigma)) * 1.28))
ax.set_xlim(-1.5, 36.0)
ax.grid(True, alpha=0.22)

ax2 = ax.twinx()
ax2.plot(
    sig_r,
    res_opm.sulcal_cancellation_curve * 100.0,
    color="#1f77b4",
    marker="o",
    markersize=4.5,
    linewidth=2.0,
    label="Central-sulcus cancellation (%)",
)
ax2.set_ylabel("Sulcal-Wall Cancellation (%)", color="#1f77b4", fontsize=9.5)
ax2.tick_params(axis="y", labelcolor="#1f77b4")
ax2.set_ylim(-3.0, 105.0)
ax.set_title(
    f"B. Real OPM Extent Posterior (log BF={res_opm.log_bayes_factor_patch_vs_point:+.1f})",
    fontsize=10.5,
    fontweight="bold",
)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=7.6, framealpha=0.92)

# --- Panel C: Real OPM-MEG Spatiotemporal Waveforms + Stage-2 Mosaic Neural Field ---
ax = axes[0, 2]
t_ms = res_opm.times * 1e3
Yw_real = pf_opm.whiten_data(evoked_opm_win)
Ypred_w = res_opm.evoked_pred_whitened
# Plot top 4 highest-SNR OPM channels clearly (empirical solid vs neural-field dashed)
top_chs = np.argsort(np.max(np.abs(Yw_real), axis=1))[::-1][:4]
ch_colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
for rank_i, ch_i in enumerate(top_chs):
    lbl_emp = f"{pf_opm.ch_names[ch_i]} (emp)" if rank_i < 2 else None
    lbl_fit = "TVB Neural Field" if rank_i == 0 else None
    ax.plot(t_ms, Yw_real[ch_i], color=ch_colors[rank_i], linewidth=1.8, alpha=0.88, label=lbl_emp)
    ax.plot(t_ms, Ypred_w[ch_i], color=ch_colors[rank_i], linestyle="--", linewidth=1.5, alpha=0.95, label=lbl_fit)

ax.axhline(0.0, color="gray", linewidth=0.7, alpha=0.5)
ax.set_xlabel("Post-Stimulus Latency (ms)", fontsize=9.5)
ax.set_ylabel("Whitened OPM Field (z-score)", fontsize=9.5)
ax.set_title(
    f"C. Stage-2 Mosaic Neural Field (GOF={res_opm.gof_neural_field:.1f}%)",
    fontsize=10.5,
    fontweight="bold",
)
ax.text(
    0.03,
    0.81,
    f"Point GOF: {res_opm.gof_point_dipole:.1f}% → Patch: {res_opm.gof_patch:.1f}%\n"
    f"Mosaic NF GOF: {res_opm.gof_neural_field:.1f}% | lat.scale={res_opm.mosaic_params['patch.intra.scale']:.2f}",
    transform=ax.transAxes,
    fontsize=7.5,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="#cccccc"),
)
ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
ax.grid(True, alpha=0.22)

# --- Panel D: OPM vs Matched SQUID Ground-Truth Recovery (sigma_true = 0 mm Point Control) ---
ax = axes[1, 0]
for mod_name, _, col in modalities:
    b = bench_results[mod_name][0.0]
    ax.plot(
        SIGMA_GRID_BENCH,
        b["posterior_sigma_avg"],
        marker="o",
        markersize=4.5,
        linewidth=2.0,
        color=col,
        label=f"{mod_name}\n(CI90={b['ci90_width_mean']:.1f} mm, err={b['pos_err_mean']:.1f} mm)",
    )
ax.axvline(0.0, color="black", linestyle=":", linewidth=1.6, label=r"Ground truth $\sigma=0$ mm")
ax.set_xlabel(r"Candidate Patch Extent $\sigma$ (mm)", fontsize=9.5)
ax.set_ylabel(r"Mean Posterior $P(\sigma \mid Y)$", fontsize=9.5)
ax.set_title(r"D. Ground Truth $\sigma = 0$ mm (Point Control)", fontsize=10.5, fontweight="bold")
ax.set_xlim(-1.0, 28.0)
ax.set_ylim(-0.02, 1.08)
ax.legend(loc="upper right", fontsize=7.4, framealpha=0.92)
ax.grid(True, alpha=0.22)

# --- Panel E: OPM vs Matched SQUID Ground-Truth Recovery (sigma_true = 8 & 18 mm) ---
ax = axes[1, 1]
short_names = {
    "OPM (9 ch, on-scalp)": "OPM 9ch",
    "SQUID (9 nearest mag)": "SQUID 9mag",
    "SQUID (306 ch, whole-head)": "SQUID 306ch",
}
for s_true, ls in ((8.0, "-"), (18.0, "--")):
    for mod_name, _, col in modalities:
        b = bench_results[mod_name][s_true]
        lbl = f"{short_names[mod_name]} (σ={s_true:.0f} mm)"
        ax.plot(
            SIGMA_GRID_BENCH,
            b["posterior_sigma_avg"],
            linestyle=ls,
            marker="o" if s_true == 8.0 else "s",
            markersize=4.0,
            linewidth=1.9,
            color=col,
            alpha=0.90 if s_true == 8.0 else 0.72,
            label=lbl,
        )
ax.axvline(8.0, color="black", linestyle="-.", linewidth=1.3, alpha=0.8)
ax.axvline(18.0, color="black", linestyle=":", linewidth=1.3, alpha=0.8)
ax.text(7.5, 0.89, "True 8 mm", ha="right", va="top", fontsize=7.8, fontweight="bold")
ax.text(17.5, 0.89, "True 18 mm", ha="right", va="top", fontsize=7.8, fontweight="bold")
ax.set_xlabel(r"Candidate Patch Extent $\sigma$ (mm)", fontsize=9.5)
ax.set_ylabel(r"Mean Posterior $P(\sigma \mid Y)$", fontsize=9.5)
ax.set_title(r"E. Ground Truth $\sigma = 8$ mm (solid) & $18$ mm (dashed)", fontsize=10.5, fontweight="bold")
ax.set_xlim(-1.0, 33.5)
ax.set_ylim(-0.02, 0.95)
ax.legend(loc="upper right", fontsize=6.8, framealpha=0.92)
ax.grid(True, alpha=0.22)

# --- Panel F: Quantitative Summary — 90% CI Width & Geodesic Localization Error ---
ax = axes[1, 2]
x = np.arange(len(TRUE_SIGMAS), dtype=np.float64)
width = 0.25
for mi, (mod_name, _, col) in enumerate(modalities):
    ci_vals = [bench_results[mod_name][s]["ci90_width_mean"] for s in TRUE_SIGMAS]
    err_vals = [bench_results[mod_name][s]["pos_err_mean"] for s in TRUE_SIGMAS]
    ci_snr_vals = [bench_results_snr[mod_name][s]["ci90_width_mean"] for s in TRUE_SIGMAS]
    bars = ax.bar(
        x + (mi - 1) * width,
        ci_vals,
        width=width,
        color=col,
        alpha=0.82,
        edgecolor="black",
        linewidth=0.6,
        label=mod_name,
    )
    # Overlay diamond markers for matched-whitened-SNR CI90 (pure geometry)
    ax.scatter(
        x + (mi - 1) * width,
        ci_snr_vals,
        marker="D",
        s=26,
        color="white",
        edgecolors="black",
        linewidths=0.9,
        zorder=5,
        label="Matched-SNR CI90 (pure geometry)" if mi == 0 else None,
    )
    for bar, ev_mm, snr_ci in zip(bars, err_vals, ci_snr_vals):
        h = max(bar.get_height(), snr_ci)
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            h + 0.5,
            f"e={ev_mm:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color="#222222",
        )

ax.set_xticks(x)
ax.set_xticklabels([f"σ = {s:.0f} mm" for s in TRUE_SIGMAS], fontsize=9.5)
ax.set_ylabel("Mean Posterior 90% CI Width (mm)", fontsize=9.5)
ax.set_title("F. Uncertainty (bar: 10 nAm; ◇: matched SNR) & Err", fontsize=10.0, fontweight="bold")
ax.set_ylim(0.0, max(25.0, ax.get_ylim()[1] * 1.25))
ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
ax.grid(True, axis="y", alpha=0.25)

out_path = _FIG_DIR / "mne_patch_dipole_fit.png"
fig.savefig(out_path, dpi=160)
plt.close(fig)

total_elapsed = time.perf_counter() - t_demo_start
print(f"\nSaved publication figure -> {out_path} (total wall-clock: {total_elapsed:.2f} s)")
