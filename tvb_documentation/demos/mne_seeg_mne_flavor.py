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
# # Zero-Shot Amortized Clinical VEP Inference & C++ Adjoint Refinement (MNE-User Flavor)
#
# This demo is written from the perspective of an **MNE-Python user** analyzing
# a patient-specific bipolar sEEG seizure recording (`mne.io.RawArray`,
# `ch_types="seeg"`) with an **arbitrary implantation geometry**
# $G \in \mathbb{R}^{n_s \times 162}$ and **zero PyTorch / zero JAX** runtime
# dependencies:
#
# 1. **Part I — Native Dependency-Free Pretrained VEP `AmortizedPosterior`**:
#    - Load the `162`-region VEP atlas (`VepRegions.txt`) and the `vep162`
#      Variational CrossCoder (`LatentConnectome.from_default_cache("vep162")`),
#      falling back cleanly to a distance-decaying synthetic connectome if
#      `~/.cache/tvb/cap/` is absent, and construct a **100% synthetic
#      anatomical `15`-D epileptogenicity PCA subspace** (`X0_synth`, zero
#      clinical patient labels).
#    - Load a cached native `AmortizedPosterior` from
#      `~/.cache/tvb/cap/vep162_synth_ez_posterior.npz` — or fast-train it in
#      ~12-20 s using compiled C++17 `Epileptor2D` simulations across
#      CrossCoder-sampled patient connectomes, randomized multi-shaft sEEG
#      implantations, geometry-invariant `project_seeg_to_parcels` features,
#      and native `tvb.inference.NPE("MAF")`.
#    - Verify lossless `.npz` save/reload roundtrip (`AmortizedPosterior.save`
#      -> `AmortizedPosterior.from_file`).
# 2. **Part II — Zero-Shot Geometry-Invariant EZ Inference on an In-Silico Patient Seizure**:
#    - Synthesize an **in-silico patient seizure** using a canonical synthetic
#      right mesial temporal EZ prototype (`Right-Rhinal-cortex`,
#      `Right-Hippocampus-anterior`, `Right-Amygdala`) from `X0_synth` on an
#      unseen CrossCoder connectome sample and an unseen 10-shaft implantation
#      (`ch_types="seeg"`), construct its `vep_inv_square_operator(..., auto_bipolar_seeg=True)`,
#      back-project to the `162` VEP parcels via `project_seeg_to_parcels`, and
#      infer the full 162-region epileptogenicity posterior (`infer_posterior`)
#      **zero-shot in milliseconds**.
# 3. **Part III — In-Silico Sensor-Level C++ Adjoint Refinement & Real Empirical BIDS `SourceEstimate` Export**:
#    - Warm-start a 162-region `Epileptor2D` `tvb.simulator.fit.FitProblem`
#      from the zero-shot amortized posterior mean with a `GaussianPrior`
#      anchored on the amortized posterior mean/std, refining regional
#      `model.x0` (`per_node=True`) directly against the in-silico MNE bipolar
#      sEEG envelopes via C++ reverse-mode adjoints.
#    - Separately, load the **real empirical clinical BIDS** ictal recording
#      (`mne.datasets.epilepsy_ecog`, `sub-pt1`) and map its `30–90 Hz` ictal
#      recruitment onto an `fsaverage` `mne.SourceEstimate` via `tvb_to_stc`
#      for direct MNE cortical visualization.

# %% [markdown]
# ## 1. Environment setup and imports
#
# We cap BLAS thread count to `1` before importing `numpy`/`scipy` so C++17
# simulations, native MAF density estimation, and reverse-mode adjoint rollouts
# run deterministically without thread oversubscription.

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import hashlib
import pathlib
import tempfile
import time
import warnings

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import hilbert

from tvb.datatypes.connectivity import Connectivity
from tvb.inference import (
    NPE,
    AmortizedPosterior,
    Normal,
    infer_posterior,
)
from tvb.mne import (
    LatentConnectome,
    connectivity_from_mne,
    is_medial_wall_label,
    project_seeg_to_parcels,
    raw_to_tvb,
    tvb_to_raw,
    tvb_to_stc,
    vep_inv_square_operator,
)
from tvb.simulator import coupling, integrators, models, monitors, simulator
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    GaussianPrior,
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
# ## 2. Part I — Load `vep162` structural prior, build synthetic EZ basis & `AmortizedPosterior`
#
# We load the `162`-region VEP atlas labels (`VepRegions.txt`) and the `vep162`
# Variational CrossCoder (`crosscoder_vep162_stopgap.npz`) from `TVB_CAP_DIR`
# (defaulting to `~/.cache/tvb/cap/`). If the cache directory is absent (e.g.,
# on a fresh CI runner), the demo falls back cleanly to a deterministic
# distance-decaying 162-region connectome. In all cases, epileptogenicity priors
# are constructed purely from a **100% synthetic `15`-D anatomical focal-network
# subspace** (`X0_synth`, zero clinical patient EZ labels). Because
# `VepRegions.txt` does not bundle 3D centroids, `coords_162` below are
# **stylized lobe-grouped placeholder coordinates** pending verified VEP162
# centroids from `tvb-cap`.

# %%
t0 = time.perf_counter()
_env_cap_dir = os.environ.get("TVB_CAP_DIR")
CAP_DIR = (
    pathlib.Path(_env_cap_dir).expanduser()
    if (_env_cap_dir is not None and _env_cap_dir.strip())
    else (pathlib.Path.home() / ".cache" / "tvb" / "cap")
)
_env_post_cache = os.environ.get("TVB_CAP_POSTERIOR_CACHE")
VEP_N = 162
PCA_DIM = 15
X0_HEALTHY = -2.45
X0_SCALE = 0.70
X1_REST = -1.75
DT_MS = 1.0
PERIOD_MS = 5.0  # 200 Hz envelope sampling
SIM_LEN_MS = 500.0
POSTERIOR_SCHEMA = "vep162_ep2d_synth_maf_v1"

_cap_files_ok = (
    (CAP_DIR / "crosscoder_vep162_stopgap.npz").is_file()
    and (CAP_DIR / "VepRegions.txt").is_file()
)

if _cap_files_ok:
    lc_vep = LatentConnectome.from_npz(CAP_DIR / "crosscoder_vep162_stopgap.npz")
    vep_lines = [
        line.strip()
        for line in (CAP_DIR / "VepRegions.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    names_81 = [line.split()[1] for line in vep_lines]
    vep_names = [f"Left-{n}" for n in names_81] + [f"Right-{n}" for n in names_81]
    cap_source = f"cached {CAP_DIR} vep162 connectome + synthetic 15-D EZ basis"
else:
    lc_vep = None
    vep_names = [f"Left-VEP{i + 1:02d}" for i in range(81)] + [
        f"Right-VEP{i + 1:02d}" for i in range(81)
    ]
    vep_names[34] = "Left-Temporal-pole"
    vep_names[53] = "Left-Rhinal-cortex"
    vep_names[72] = "Left-Hippocampus-anterior"
    vep_names[73] = "Left-Hippocampus-posterior"
    vep_names[74] = "Left-Amygdala"
    vep_names[115] = "Right-Temporal-pole"
    vep_names[134] = "Right-Rhinal-cortex"
    vep_names[153] = "Right-Hippocampus-anterior"
    vep_names[154] = "Right-Hippocampus-posterior"
    vep_names[155] = "Right-Amygdala"
    cap_source = "synthetic distance-decaying connectome + synthetic 15-D EZ basis"

if _env_post_cache is not None and _env_post_cache.strip():
    POST_CACHE_PATH = pathlib.Path(_env_post_cache).expanduser()
elif CAP_DIR.is_dir():
    POST_CACHE_PATH = CAP_DIR / "vep162_synth_ez_posterior.npz"
else:
    POST_CACHE_PATH = None

assert len(vep_names) == VEP_N

# Stylized lobe-grouped placeholder 3D coordinates (mm) pending real VEP162 centroids from tvb-cap
coords_81 = np.zeros((81, 3), dtype=np.float64)
for i in range(81):
    if i < 20:  # Frontal lobe
        coords_81[i] = [-28.0 - 18.0 * np.sin(i * 0.3), 45.0 - i * 2.0, 15.0 + 25.0 * np.cos(i * 0.4)]
    elif i < 33:  # Central / cingulate / insula
        coords_81[i] = [-32.0 - 14.0 * np.sin(i * 0.5), 5.0 - (i - 20) * 2.5, 25.0 - (i - 20) * 2.0]
    elif i < 55:  # Temporal / rhinal / limbic
        coords_81[i] = [-42.0 - 12.0 * np.sin(i * 0.4), 10.0 - (i - 33) * 3.0, -25.0 + 15.0 * np.cos(i * 0.3)]
    elif i < 71:  # Parietal / occipital
        coords_81[i] = [-26.0 - 16.0 * np.sin(i * 0.4), -45.0 - (i - 55) * 2.5, 25.0 - (i - 55) * 2.0]
    else:  # Subcortical: Hippocampus, Amygdala, Thalamus, Basal ganglia, Cerebellum
        coords_81[i] = [-20.0 - (i - 71) * 1.5, -15.0 - (i - 71) * 3.0, -14.0 + (i - 71) * 1.2]
coords_162 = np.vstack([coords_81, coords_81 * np.array([-1.0, 1.0, 1.0])])

# Purely synthetic anatomical focal-network EZ basis (no clinical EZ labels)
dists_162 = np.linalg.norm(coords_162[:, None, :] - coords_162[None, :, :], axis=-1)
rng_syn = np.random.default_rng(101)
n_proto = 20
X0_synth = np.zeros((n_proto, VEP_N), dtype=np.float64)
# Prototype 0: canonical textbook right mesial temporal EZ + mild ipsilateral PZ
X0_synth[0, [134, 153, 155]] = [1.45, 1.50, 1.35]
X0_synth[0, [115, 154]] = [0.25, 0.25]
# Prototype 1: mirror left mesial temporal EZ + mild ipsilateral PZ
X0_synth[1, [53, 72, 74]] = [1.45, 1.50, 1.35]
X0_synth[1, [34, 73]] = [0.25, 0.25]
for p_i in range(2, n_proto):
    seed_reg = int(rng_syn.integers(0, VEP_N))
    same_hemi = (np.arange(VEP_N) < 81) == (seed_reg < 81)
    d_seed = np.where(same_hemi, dists_162[seed_reg], 1e6)
    nbrs = np.argsort(d_seed)
    n_ez = int(rng_syn.integers(2, 5))
    X0_synth[p_i, nbrs[:n_ez]] = rng_syn.uniform(1.25, 1.50, size=n_ez)
    X0_synth[p_i, nbrs[n_ez:n_ez + 1]] = 0.25
x0_mean = X0_synth.mean(axis=0)
_, _, vt_syn = np.linalg.svd(X0_synth - x0_mean, full_matrices=False)
V_x0 = vt_syn[:PCA_DIM].T.copy()
for j in range(PCA_DIM):
    if V_x0[np.argmax(np.abs(V_x0[:, j])), j] < 0.0:
        V_x0[:, j] *= -1.0
Z_synth = (X0_synth - x0_mean) @ V_x0
assert V_x0.shape == (VEP_N, PCA_DIM)


def _sample_vep_weights(rng: np.random.Generator, mean_only: bool = False) -> np.ndarray:
    if lc_vep is not None:
        if mean_only:
            W = lc_vep.mean_weights("vep162")
        else:
            z_lat = lc_vep.sample_prior(1, rng=rng)[0]
            W = lc_vep.decode_weights(z_lat, "vep162")
    else:
        dists = np.linalg.norm(coords_162[:, None, :] - coords_162[None, :, :], axis=-1)
        W = np.exp(-dists / 25.0)
        if not mean_only:
            W = W * rng.lognormal(0.0, 0.2, size=W.shape)
    W = np.clip(W, 0.0, None).copy()
    np.fill_diagonal(W, 0.0)
    return W


def _build_vep_connectivity(W_raw: np.ndarray, k_top: int = 10) -> Connectivity:
    """Keep top-k strongest incoming pathways per region (fast C++ CSR)."""
    W_sp = np.zeros_like(W_raw, dtype=np.float64)
    for i in range(VEP_N):
        top_j = np.argsort(W_raw[i])[::-1][:k_top]
        W_sp[i, top_j] = W_raw[i, top_j]
    W_sp /= np.maximum(W_sp.sum(axis=1, keepdims=True), 1e-12)
    conn = Connectivity(
        weights=W_sp,
        tract_lengths=np.ones((VEP_N, VEP_N), dtype=np.float64) * 20.0,
        region_labels=np.asarray(vep_names),
        centres=coords_162.copy(),
    )
    conn.configure()
    return conn


def _theta_to_x0(theta_15: np.ndarray) -> np.ndarray:
    """Map 15-D PCA coordinates to regional Epileptor2D x0 values."""
    dx0 = np.clip(x0_mean + V_x0 @ np.asarray(theta_15, dtype=np.float64), 0.0, 1.5)
    return X0_HEALTHY + X0_SCALE * dx0


_SHAFTS = ("A", "B", "C", "D", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q")


def _sample_random_seeg_operator(
    rng: np.random.Generator,
    *,
    n_shafts: int = 9,
    contacts_per_shaft: int = 6,
    anchor_regions=(),
):
    """Generate an arbitrary multi-shaft bipolar sEEG ForwardOperator with Marseille shaft names."""
    if n_shafts > len(_SHAFTS):
        raise ValueError(f"n_shafts={n_shafts} exceeds alphabetic Marseille shaft pool ({len(_SHAFTS)}).")
    chosen = list(anchor_regions)
    remaining = [i for i in range(VEP_N) if i not in chosen]
    n_extra = max(0, n_shafts - len(chosen))
    if n_extra > 0:
        chosen.extend(rng.choice(remaining, size=n_extra, replace=False).tolist())
    chosen = chosen[:n_shafts]

    sen_pos, sen_names = [], []
    for s_idx, reg in enumerate(chosen):
        c = coords_162[int(reg)]
        hemi_sign = -1.0 if c[0] < 0.0 else 1.0
        direction = np.array([hemi_sign, rng.normal(0.0, 0.25), rng.normal(0.0, 0.25)])
        direction /= np.linalg.norm(direction)
        prefix = _SHAFTS[s_idx] + ("'" if hemi_sign < 0.0 else "")
        for k in range(1, contacts_per_shaft + 1):
            sen_pos.append(c + (k - 1) * 4.5 * direction)
            sen_names.append(f"{prefix}{k}")

    op = vep_inv_square_operator(
        source_positions_mm=coords_162,
        sensor_positions_mm=np.asarray(sen_pos, dtype=np.float64),
        sensor_names=sen_names,
        source_names=vep_names,
        eps_mm=4.0,
        auto_bipolar_seeg=True,
    )
    assert op.n_out == n_shafts * (contacts_per_shaft - 1), (
        f"Expected {n_shafts * (contacts_per_shaft - 1)} bipolar pairs, got {op.n_out}"
    )
    return op


def _extract_vep_features(slp_t_ch: np.ndarray, op) -> np.ndarray:
    """Compute 30-D geometry-invariant parcel features in the V_x0 subspace."""
    proj = project_seeg_to_parcels(slp_t_ch, op, early_fraction=0.25)
    f_ptp = proj["ptp_z"] @ V_x0
    f_early = proj["early_mean_z"] @ V_x0
    return np.concatenate([f_ptp, f_early])


z_prior_std = np.maximum(Z_synth.std(axis=0) * 1.15, 0.35)
prior_x0 = Normal(
    mu=np.zeros(PCA_DIM),
    sigma=z_prior_std,
    names=[f"x0_pc{i + 1}" for i in range(PCA_DIM)],
)
feature_names = [f"ptp_pc{i + 1}" for i in range(PCA_DIM)] + [
    f"early_pc{i + 1}" for i in range(PCA_DIM)
]
ic_ep2d = np.zeros((1, 2, VEP_N, 1), dtype=np.float64)
ic_ep2d[0, 0] = -1.6
ic_ep2d[0, 1] = 3.5

print(f"Loaded {cap_source} ({VEP_N} regions, {PCA_DIM}-D x0 basis) in {time.perf_counter() - t0:.2f} s")

# %% [markdown]
# ### Train or load the native C++17 `AmortizedPosterior` & verify `.npz` roundtrip
#
# When `~/.cache/tvb/cap/vep162_synth_ez_posterior.npz` already exists with
# matching metadata, it loads instantly (~5 ms). Otherwise we generate `1,500`
# geometry-invariant training pairs across `5` CrossCoder-sampled patient
# connectomes $\times$ `60` C++17 `Epileptor2D` seizures $\times$ `5` randomized
# multi-shaft sEEG geometries and fit a native C++17 `NPE("MAF")` (~10 s total),
# saving it to the cache with zero PyTorch / zero JAX dependencies.

# %%
# Short SHA-256 fingerprint of basis, coordinates, and mean connectome for cache validation
_h = hashlib.sha256()
for _arr in (V_x0, x0_mean, coords_162, _sample_vep_weights(np.random.default_rng(0), mean_only=True)):
    _h.update(np.ascontiguousarray(_arr, dtype=np.float64).tobytes())
DATA_FINGERPRINT = _h.hexdigest()[:16]

t_post = time.perf_counter()
post_dt = None
post_origin = "trained fresh"

if POST_CACHE_PATH is not None and POST_CACHE_PATH.is_file():
    try:
        cand = AmortizedPosterior.from_file(POST_CACHE_PATH)
        meta = getattr(cand, "training_metadata", None) or {}
        if (
            meta.get("schema") == POSTERIOR_SCHEMA
            and meta.get("fingerprint") == DATA_FINGERPRINT
            and list(cand.param_names) == list(prior_x0.names)
            and list(cand.feature_names) == feature_names
        ):
            post_dt = cand
            post_origin = f"loaded from cache ({POST_CACHE_PATH.name})"
    except (OSError, ValueError, KeyError):
        post_dt = None

if post_dt is None:
    rng_tr = np.random.default_rng(42)
    n_conns = 5
    sims_per_conn = 60
    n_geom_per_sim = 5
    theta_list, feat_list = [], []

    for c_idx in range(n_conns):
        W_c = _sample_vep_weights(rng_tr, mean_only=(c_idx == 0))
        conn_c = _build_vep_connectivity(W_c)
        ep_c = models.Epileptor2D(
            x0=np.full(VEP_N, X0_HEALTHY),
            r=np.array([0.008]),
            Ks=np.array([-0.5]),
            tt=np.array([0.4]),
        )
        sim_c = simulator.Simulator(
            model=ep_c,
            connectivity=conn_c,
            coupling=coupling.Difference(a=np.array([0.3])),
            integrator=integrators.HeunDeterministic(dt=DT_MS),
            monitors=(monitors.TemporalAverage(period=PERIOD_MS),),
            initial_conditions=ic_ep2d,
            simulation_length=SIM_LEN_MS,
            backend="cpp",
        ).configure()
        n_steps_out = int(round(SIM_LEN_MS / PERIOD_MS))
        fp_c = FitProblem(
            sim_c,
            targets=[TrajectoryTarget(np.zeros((n_steps_out, 1, VEP_N, 1)), monitor_idx=0)],
            params=[
                FitParameter(
                    "model.x0",
                    initial=np.full(VEP_N, X0_HEALTHY),
                    bounds=(-3.0, -1.0),
                    per_node=True,
                )
            ],
        )
        bij = fp_c.layout.slots[0].bijector
        th_batch = prior_x0.sample(sims_per_conn, rng=rng_tr)

        for k in range(sims_per_conn):
            x0_vec = _theta_to_x0(th_batch[k])
            z_u = bij.inverse(x0_vec)
            (_, y_src), = fp_c.predict(z_u)
            src_env = y_src[:, 0, :, 0] - X1_REST  # ~0 at rest, >0 in seizure
            for _ in range(n_geom_per_sim):
                op_g = _sample_random_seeg_operator(
                    rng_tr,
                    n_shafts=int(rng_tr.integers(8, 12)),
                    contacts_per_shaft=6,
                )
                slp = src_env @ op_g.gain.T
                slp = slp + rng_tr.normal(
                    0.0, 0.025 * (float(slp.std()) + 1e-6), size=slp.shape
                )
                theta_list.append(th_batch[k])
                feat_list.append(_extract_vep_features(slp, op_g))

    theta_tr = np.asarray(theta_list, dtype=np.float64)
    feat_tr = np.asarray(feat_list, dtype=np.float64)

    npe = NPE(
        "MAF",
        estimator_kwargs={"n_blocks": 4, "hidden_dims": (48, 48), "context_units": 24},
        backend="auto",
    )
    npe.fit(
        prior_x0,
        theta_tr,
        feat_tr,
        n_epochs=70,
        batch_size=64,
        learning_rate=2e-3,
        patience=12,
        seed=7,
    )
    post_dt = npe.to_datatype(
        feature_names=feature_names,
        training_metadata={
            "schema": POSTERIOR_SCHEMA,
            "fingerprint": DATA_FINGERPRINT,
            "n_train": int(theta_tr.shape[0]),
            "n_connectomes": int(n_conns),
        },
    )
    if POST_CACHE_PATH is not None:
        POST_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        post_dt.save(POST_CACHE_PATH)
        post_origin = f"trained fresh ({theta_tr.shape[0]} pairs) & cached to {POST_CACHE_PATH.name}"
    else:
        post_origin = f"trained fresh ({theta_tr.shape[0]} pairs, synthetic mode)"

# Always verify lossless .npz save/reload roundtrip in a temporary file
with tempfile.TemporaryDirectory() as tmpdir:
    rt_path = pathlib.Path(tmpdir) / "vep162_roundtrip.npz"
    post_dt.save(rt_path)
    post_reloaded = AmortizedPosterior.from_file(rt_path)
    rt_bytes = rt_path.stat().st_size

# Verify bit-identical samples before and after .npz reload
probe_x = np.zeros(len(feature_names), dtype=np.float64)
s_orig = infer_posterior(post_dt, probe_x, n_samples=16, seed=123, compute_active_subspace=False).samples
s_reload = infer_posterior(post_reloaded, probe_x, n_samples=16, seed=123, compute_active_subspace=False).samples
np.testing.assert_allclose(s_orig, s_reload, rtol=1e-6, atol=1e-6)

print(
    f"AmortizedPosterior ({post_dt.estimator_kind}, backend={post_dt.backend_kind}, "
    f"{rt_bytes / 1024.0:.1f} KiB .npz): {post_origin} in {time.perf_counter() - t_post:.2f} s "
    f"(lossless .npz roundtrip verified)"
)

# %% [markdown]
# ## 3. Part II — Zero-shot geometry-invariant EZ inference on an in-silico patient seizure
#
# To benchmark zero-shot generalization against known regional ground truth, we
# synthesize an **in-silico patient seizure** combining:
# - an **unseen structural connectome sample** drawn from the `vep162` CrossCoder,
# - a **synthetic right mesial temporal EZ prototype** (`X0_synth[0]`:
#   `Right-Rhinal-cortex`, `Right-Hippocampus-anterior`, `Right-Amygdala`), and
# - a **completely unseen 10-shaft Marseille sEEG implantation** (`A..L` shafts,
#   `60` monopolar contacts -> `50` adjacent bipolar pairs) wrapped as an
#   `mne.io.RawArray` (`ch_types="seeg"`, `coord_frame="mri"`).
#
# From this MNE `RawArray` and its `vep_inv_square_operator`, the reloaded
# `AmortizedPosterior` infers the full 162-region `x0` posterior distribution
# **zero-shot in milliseconds** without retraining. (Real empirical human BIDS
# ictal data is processed separately in the `epilepsy_ecog -> fsaverage
# SourceEstimate` section below.)

# %%
rng_test = np.random.default_rng(2026)
W_patient = _sample_vep_weights(rng_test, mean_only=False)
conn_patient = _build_vep_connectivity(W_patient)

gt_dx0 = X0_synth[0].copy()
x0_gt = X0_HEALTHY + X0_SCALE * gt_dx0
gt_ez_indices = sorted(int(i) for i in np.flatnonzero(gt_dx0 > 0.5))
gt_ez_set = set(gt_ez_indices)

# Patient-specific unseen 10-shaft implantation (different shaft geometry from training)
op_patient = _sample_random_seeg_operator(
    rng_test,
    n_shafts=10,
    contacts_per_shaft=6,
    anchor_regions=(153, 134, 115, 72),  # temporal/hippocampal + contralateral control + 6 random
)
assert op_patient.n_out == 50

# Simulate true seizure with patient-specific bipolar sEEG monitor -> wrap as MNE RawArray
ep_patient = models.Epileptor2D(
    x0=x0_gt,
    r=np.array([0.008]),
    Ks=np.array([-0.5]),
    tt=np.array([0.4]),
)
mon_patient = op_patient.to_tvb_monitor(period_ms=PERIOD_MS)
sim_patient = simulator.Simulator(
    model=ep_patient,
    connectivity=conn_patient,
    coupling=coupling.Difference(a=np.array([0.3])),
    integrator=integrators.HeunDeterministic(dt=DT_MS),
    monitors=(mon_patient,),
    initial_conditions=ic_ep2d,
    simulation_length=SIM_LEN_MS,
    backend="cpp",
).configure()
(t_pat_ms, d_pat_raw), = sim_patient.run()

# Convert raw sensor output to seizure log-power envelope above resting baseline
rest_sensor = np.full(VEP_N, X1_REST, dtype=np.float64) @ op_patient.gain.T  # (50,)
slp_clean = d_pat_raw[:, 0, :, 0] - rest_sensor[None, :]
obs_noise_std = 0.025 * (float(slp_clean.std()) + 1e-6)
slp_obs = slp_clean + rng_test.normal(0.0, obs_noise_std, size=slp_clean.shape)

# Wrap unseen patient bipolar sEEG envelope as a native MNE RawArray
raw_patient = tvb_to_raw(
    (t_pat_ms, slp_obs[:, None, :, None]),
    sensors=op_patient.sensors,
    ch_types="seeg",
    coord_frame="mri",
)
assert isinstance(raw_patient, mne.io.RawArray)
assert raw_patient.get_data().shape == (op_patient.n_out, int(round(SIM_LEN_MS / PERIOD_MS)))

# Zero-shot amortized inference directly from the MNE RawArray!
slp_from_mne = raw_patient.get_data().T  # (n_t, n_bip)
x_obs_vep = _extract_vep_features(slp_from_mne, op_patient)

t_inf = time.perf_counter()
post_res = infer_posterior(
    post_reloaded,
    x_obs_vep,
    n_samples=1000,
    seed=0,
    compute_active_subspace=False,
)
inf_ms = (time.perf_counter() - t_inf) * 1e3

x0_samples = np.array([_theta_to_x0(th) for th in post_res.samples], dtype=np.float64)
x0_post_mean = x0_samples.mean(axis=0)
x0_post_std = x0_samples.std(axis=0)

zs_corr = float(np.corrcoef(x0_gt, x0_post_mean)[0, 1])
zs_ranking = np.argsort(x0_post_mean)[::-1]
zs_top5 = [int(i) for i in zs_ranking[:5]]
zs_ez_ranks = {idx: int(np.where(zs_ranking == idx)[0][0]) + 1 for idx in gt_ez_indices}
zs_hits_top5 = sum(1 for idx in gt_ez_indices if idx in zs_top5)

print(
    f"\nZero-shot amortized VEP inference on MNE RawArray{raw_patient.get_data().shape} "
    f"in {inf_ms:.1f} ms:"
)
print(f"  corr(x0_gt, x0_post_mean) = {zs_corr:.3f} | true EZ in top-5 = {zs_hits_top5}/{len(gt_ez_indices)}")
print("  Ground-truth EZ regions:", [(i, vep_names[i]) for i in gt_ez_indices])
print("  Zero-shot top-5 posterior candidates:")
for rank, ridx in enumerate(zs_top5, 1):
    tag = " <-- TRUE EZ" if ridx in gt_ez_set else ""
    print(
        f"    #{rank}: [{ridx:3d}] {vep_names[ridx]:32s} "
        f"x0 = {x0_post_mean[ridx]:+.2f} +/- {x0_post_std[ridx]:.2f}{tag}"
    )

assert zs_corr > 0.45 and zs_hits_top5 >= 2

# %% [markdown]
# ## 4. Part III — In-silico sensor-level C++ adjoint refinement (`FitProblem`) & empirical BIDS `SourceEstimate` export
#
# Zero-shot amortized inference gives a full posterior distribution in
# milliseconds; we now **warm-start** a 162-region `Epileptor2D` `FitProblem`
# directly from `x0_post_mean` on our in-silico patient seizure, placing a
# `GaussianPrior` centered on `(x0_post_mean, max(x0_post_std, 0.18))` and
# refining `model.x0` (`per_node=True`) directly against the MNE bipolar sEEG
# recording through `op_patient.to_tvb_monitor(...)` using exact compiled C++
# reverse-mode adjoints.

# %%
t_ref = time.perf_counter()

# Build target tensor in the exact monitor space (G @ x1(t) = slp_obs + G @ x1_rest)
target_sensor = (slp_from_mne + rest_sensor[None, :])[:, None, :, None]

ep_fit = models.Epileptor2D(
    x0=x0_post_mean.copy(),
    r=np.array([0.008]),
    Ks=np.array([-0.5]),
    tt=np.array([0.4]),
)
sim_fit = simulator.Simulator(
    model=ep_fit,
    connectivity=conn_patient,
    coupling=coupling.Difference(a=np.array([0.3])),
    integrator=integrators.HeunDeterministic(dt=DT_MS),
    monitors=(op_patient.to_tvb_monitor(period_ms=PERIOD_MS),),
    initial_conditions=ic_ep2d,
    simulation_length=SIM_LEN_MS,
    backend="cpp",
).configure()

# Normalize data loss by sensor variance so L-BFGS-B operates on O(1) dimensionless MSE
sensor_var = float(np.var(slp_from_mne)) + 1e-12
loss_scale = 1.0 / sensor_var

prior_std_ref = np.maximum(x0_post_std, 0.18)
fp_ref = FitProblem(
    sim_fit,
    targets=[TrajectoryTarget(target_sensor, monitor_idx=0, loss="mse", weight=loss_scale)],
    params=[
        FitParameter(
            "model.x0",
            initial=np.clip(x0_post_mean, -2.95, -1.05),
            bounds=(-3.0, -1.0),
            per_node=True,
        )
    ],
    priors=[
        GaussianPrior(
            "model.x0",
            mean=np.clip(x0_post_mean, -2.95, -1.05),
            std=prior_std_ref,
            weight=5e-4,
        )
    ],
)

z_init = fp_ref.initial_z()
ev_init = fp_ref.evaluate(z_init, compute_grad=False)
(_, y_pred_zs_raw), = fp_ref.predict(z_init)

opt_res = ScipyOptimizer("L-BFGS-B", maxiter=30).run(fp_ref)
ev_ref = fp_ref.evaluate(opt_res.z, compute_grad=False)
(_, y_pred_ref_raw), = fp_ref.predict(opt_res.z)
ref_elapsed = time.perf_counter() - t_ref

x0_refined = np.asarray(opt_res.params["model.x0"], dtype=np.float64).ravel()
ref_corr = float(np.corrcoef(x0_gt, x0_refined)[0, 1])
ref_ranking = np.argsort(x0_refined)[::-1]
ref_top5 = [int(i) for i in ref_ranking[:5]]
ref_hits_top5 = sum(1 for idx in gt_ez_indices if idx in ref_top5)

slp_pred_zs = y_pred_zs_raw[:, 0, :, 0] - rest_sensor[None, :]
slp_pred_ref = y_pred_ref_raw[:, 0, :, 0] - rest_sensor[None, :]
nmse_init = float(ev_init.data_loss)
nmse_ref = float(ev_ref.data_loss)
mse_drop_pct = 100.0 * (nmse_init - nmse_ref) / max(nmse_init, 1e-12)

print(
    f"\nSensor-level C++ adjoint refinement ({ref_elapsed:.2f} s, 162 per-node x0):"
)
print(
    f"  Normalized sensor MSE: {nmse_init:.4f} -> {nmse_ref:.4f} (-{mse_drop_pct:.1f}%) | "
    f"corr(x0_gt, x0_refined) = {ref_corr:.3f} | true EZ in top-5 = {ref_hits_top5}/{len(gt_ez_indices)}"
)
assert nmse_ref < nmse_init * 0.50
assert ref_corr > 0.65 and ref_hits_top5 >= 2

# %% [markdown]
# ### Real empirical clinical BIDS `epilepsy_ecog` -> `fsaverage` `mne.SourceEstimate` (`tvb_to_stc`)
#
# Distinct from the in-silico VEP162 benchmark above, we now load **real
# empirical human presurgical ictal iEEG** (`mne.datasets.epilepsy_ecog`,
# `sub-pt1`), project its `30–90 Hz` high-gamma ictal envelope onto the `68`
# `fsaverage` `aparc` parcels via `vep_inv_square_operator` +
# `project_seeg_to_parcels`, and export the resulting regional ictal
# recruitment time course directly into a native `mne.SourceEstimate` aligned
# to `fsaverage-ico-5-src.fif` using `tvb_to_stc`.

# %%
t_emp = time.perf_counter()
stc_emp = None
emp_top_labels = []
emp_parcel_ts = None
emp_t_rel = None
emp_aparc_names = []

raw_ecog = None
src_fs = None
labels_aparc = None
try:
    import mne_bids

    ecog_root = pathlib.Path(
        mne.datasets.epilepsy_ecog.data_path(
            download=False, update_path=False, verbose=False
        )
    )
    bp = mne_bids.BIDSPath(
        subject="pt1",
        session="presurgery",
        task="ictal",
        datatype="ieeg",
        root=ecog_root,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        raw_ecog = mne_bids.read_raw_bids(bp, verbose=False)
    fs_dir = pathlib.Path(mne.datasets.fetch_fsaverage(verbose=False))
    src_fs = mne.read_source_spaces(
        fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False
    )
    labels_aparc = [
        lbl
        for lbl in mne.read_labels_from_annot(
            "fsaverage", parc="aparc", subjects_dir=fs_dir.parent, verbose=False
        )
        if not is_medial_wall_label(lbl.name)
    ]
except (ImportError, FileNotFoundError, OSError) as exc:
    print(f"\nSkipped empirical epilepsy_ecog -> fsaverage SourceEstimate export: {exc}")

if raw_ecog is not None and src_fs is not None and labels_aparc is not None:
    onset_ecog = float(
        next(
            o
            for o, d in zip(
                raw_ecog.annotations.onset, raw_ecog.annotations.description
            )
            if str(d).strip().lower() == "onset"
        )
    )
    crop_tmin_ecog = max(0.0, onset_ecog - 10.0)
    raw_ecog_win = (
        raw_ecog.copy()
        .pick(picks="ecog", exclude="bads")
        .crop(tmin=crop_tmin_ecog, tmax=min(float(raw_ecog.times[-1]), onset_ecog + 25.0))
        .load_data()
    )
    raw_ecog_win.resample(200.0, verbose=False)
    raw_ecog_car = raw_ecog_win.copy().set_eeg_reference(
        "average", ch_type="ecog", verbose=False
    )
    raw_ecog_hg = raw_ecog_car.copy().filter(l_freq=30.0, h_freq=90.0, verbose=False)
    slp_ecog = np.log(np.abs(hilbert(raw_ecog_hg.get_data(), axis=1)) + 1e-12)
    emp_t_rel = raw_ecog_hg.times + crop_tmin_ecog - onset_ecog
    bmask = (emp_t_rel >= -9.0) & (emp_t_rel <= -2.0)
    slp_ecog_z = (slp_ecog - slp_ecog[:, bmask].mean(axis=1, keepdims=True)) / (
        slp_ecog[:, bmask].std(axis=1, keepdims=True) + 1e-12
    )
    win_s = max(1, int(round(0.5 * 200.0)))
    kern_s = np.ones(win_s, dtype=np.float64) / float(win_s)
    slp_ecog_sm = np.apply_along_axis(
        lambda v: np.convolve(v, kern_s, mode="same"), 1, slp_ecog_z
    )

    ts_ecog = raw_to_tvb(raw_ecog_win)
    conn_fs = connectivity_from_mne(src_fs, labels_aparc, weights=np.zeros((68, 68)))
    emp_aparc_names = [str(r) for r in conn_fs.region_labels]

    op_ecog_fs = vep_inv_square_operator(
        source_positions_mm=conn_fs.centres,
        sensor_positions_mm=ts_ecog.sensors.locations,
        sensor_names=[str(s) for s in ts_ecog.sensors.labels],
        source_names=emp_aparc_names,
        eps_mm=5.0,
        auto_bipolar_seeg=False,
    )
    ecog_proj = project_seeg_to_parcels(slp_ecog_sm, op_ecog_fs, early_fraction=0.35)
    emp_parcel_ts = ecog_proj["parcel_ts"]  # (68, n_t)

    # Export 68-region empirical ictal recruitment directly to fsaverage SourceEstimate!
    times_ecog_ms = emp_t_rel * 1e3
    stc_emp = tvb_to_stc(
        (times_ecog_ms, emp_parcel_ts.T[:, None, :, None]),
        src=src_fs,
        labels=labels_aparc,
        subject="fsaverage",
        tmin=float(emp_t_rel[0]),
    )
    assert isinstance(stc_emp, mne.SourceEstimate)
    assert np.all(np.isfinite(stc_emp.data))

    ictal_peak_per_reg = emp_parcel_ts[:, emp_t_rel >= 0.0].mean(axis=1)
    top_emp_i = np.argsort(ictal_peak_per_reg)[::-1][:4]
    emp_top_labels = [emp_aparc_names[int(i)] for i in top_emp_i]
    print(
        f"\nExported empirical epilepsy_ecog ictal map -> MNE SourceEstimate{stc_emp.data.shape} "
        f"(subject={stc_emp.subject}, {time.perf_counter() - t_emp:.2f} s) | "
        f"top fsaverage parcels: {emp_top_labels}"
    )

# %% [markdown]
# ## 5. Multi-panel diagnostic figure
#
# Panel A shows the unseen patient's MNE bipolar sEEG `RawArray` seizure
# envelopes. Panel B compares the zero-shot amortized posterior `x0`
# ($\text{mean} \pm 1\sigma$) and C++ adjoint-refined `x0` against ground truth
# across the top candidate VEP regions. Panel C compares the observed MNE
# bipolar sEEG traces against the zero-shot posterior predictive and
# adjoint-refined fits. Panel D displays the empirical `epilepsy_ecog` ictal
# recruitment exported into `fsaverage` `mne.SourceEstimate` (`tvb_to_stc`).

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), constrained_layout=True)

# Panel A: Unseen MNE bipolar sEEG RawArray traces
ax_a = axes[0, 0]
ch_ptp = np.ptp(slp_from_mne, axis=0)
top_bip_idx = np.argsort(ch_ptp)[::-1][:5].tolist() + [int(np.argmin(ch_ptp))]
t_pat_s = raw_patient.times
step_a = max(float(ch_ptp[top_bip_idx[0]]) * 0.95, 0.05)
offsets_a = np.arange(len(top_bip_idx))[::-1] * step_a
for k, c_i in enumerate(top_bip_idx):
    color = "#c0392b" if k < 5 else "#7f8c8d"
    ax_a.plot(t_pat_s, slp_from_mne[:, c_i] + offsets_a[k], lw=1.4, color=color)
ax_a.set_yticks(offsets_a)
ax_a.set_yticklabels([raw_patient.ch_names[i] for i in top_bip_idx], fontsize=9)
ax_a.set_xlabel("Time (s)")
ax_a.set_title(
    f"A. In-silico patient MNE bipolar sEEG ({raw_patient.get_data().shape[0]} ch, arbitrary G)"
)
ax_a.grid(alpha=0.25)

# Panel B: Zero-shot amortized posterior uncertainty vs ground truth & adjoint refinement
ax_b = axes[0, 1]
cand_idx = list(dict.fromkeys(gt_ez_indices + [int(i) for i in zs_ranking[:8]]))[:10]
cand_idx = sorted(cand_idx, key=lambda idx: x0_post_mean[idx])
y_b = np.arange(len(cand_idx))
ax_b.errorbar(
    x0_post_mean[cand_idx],
    y_b,
    xerr=x0_post_std[cand_idx],
    fmt="o",
    color="#2980b9",
    ecolor="#85c1e9",
    elinewidth=2.2,
    capsize=3,
    label=f"Zero-shot NPE ({inf_ms:.0f} ms, r={zs_corr:.2f})",
)
ax_b.scatter(
    x0_refined[cand_idx],
    y_b + 0.16,
    marker="s",
    s=36,
    color="#27ae60",
    zorder=4,
    label=f"C++ adjoint refined (r={ref_corr:.2f})",
)
ax_b.scatter(
    x0_gt[cand_idx],
    y_b - 0.16,
    marker="*",
    s=75,
    color="#c0392b",
    zorder=5,
    label="Ground-truth x0",
)
ax_b.axvline(-2.05, color="k", ls=":", lw=1.0, label="Bifurcation threshold")
ax_b.set_yticks(y_b)
ax_b.set_yticklabels(
    [
        f"{vep_names[i]} *" if i in gt_ez_set else vep_names[i]
        for i in cand_idx
    ],
    fontsize=8.2,
)
ax_b.set_xlabel("Epileptogenicity parameter $x_0$")
ax_b.set_title("B. Zero-shot VEP162 posterior ($\\mu \\pm \\sigma$) & adjoint refinement")
ax_b.legend(loc="lower right", fontsize=7.8, frameon=True)
ax_b.grid(axis="x", alpha=0.25)

# Panel C: Sensor-level posterior predictive fit (top 3 bipolar channels)
ax_c = axes[1, 0]
fit_chs = top_bip_idx[:3]
step_c = max(float(ch_ptp[fit_chs[0]]) * 1.05, 0.05)
offsets_c = np.arange(len(fit_chs))[::-1] * step_c
for k, c_i in enumerate(fit_chs):
    lbl_obs = "Observed MNE sEEG" if k == 0 else None
    lbl_zs = f"Zero-shot pred (nMSE={nmse_init:.3f})" if k == 0 else None
    lbl_ref = f"Adjoint refined (nMSE={nmse_ref:.3f}, -{mse_drop_pct:.0f}%)" if k == 0 else None
    ax_c.plot(t_pat_s, slp_from_mne[:, c_i] + offsets_c[k], color="k", lw=1.6, alpha=0.75, label=lbl_obs)
    ax_c.plot(t_pat_s, slp_pred_zs[:, c_i] + offsets_c[k], color="#2980b9", lw=1.3, ls="--", label=lbl_zs)
    ax_c.plot(t_pat_s, slp_pred_ref[:, c_i] + offsets_c[k], color="#27ae60", lw=1.4, label=lbl_ref)
ax_c.set_yticks(offsets_c)
ax_c.set_yticklabels([raw_patient.ch_names[i] for i in fit_chs], fontsize=9)
ax_c.set_xlabel("Time (s)")
ax_c.set_title("C. Sensor-level C++ reverse-mode adjoint fit (FitProblem)")
ax_c.legend(loc="upper right", fontsize=7.8, frameon=True)
ax_c.grid(alpha=0.25)

# Panel D: Empirical epilepsy_ecog ictal recruitment exported to fsaverage SourceEstimate
ax_d = axes[1, 1]
if stc_emp is not None and emp_parcel_ts is not None and emp_t_rel is not None:
    ictal_means = emp_parcel_ts[:, emp_t_rel >= 0.0].mean(axis=1)
    top3_e = np.argsort(ictal_means)[::-1][:3]
    ctrl_e = int(np.argmin(ictal_means))
    for r_i, col in zip(top3_e, ("#c0392b", "#e67e22", "#8e44ad")):
        ax_d.plot(emp_t_rel, emp_parcel_ts[int(r_i)], lw=1.5, color=col, label=emp_aparc_names[int(r_i)])
    ax_d.plot(
        emp_t_rel,
        emp_parcel_ts[ctrl_e],
        lw=1.2,
        ls="--",
        color="#7f8c8d",
        label=f"{emp_aparc_names[ctrl_e]} (ctrl)",
    )
    ax_d.axvline(0.0, color="k", ls=":", lw=1.1, label="Clinical onset")
    ax_d.set_xlabel("Time relative to onset (s)")
    ax_d.set_ylabel("Back-projected 30–90 Hz log-power (z)")
    ax_d.set_title(
        f"D. Empirical epilepsy_ecog -> fsaverage SourceEstimate ({stc_emp.data.shape[0]} verts)"
    )
    ax_d.legend(loc="upper left", fontsize=8, frameon=True)
    ax_d.grid(alpha=0.25)
else:
    ax_d.scatter(x0_gt, x0_refined, s=22, alpha=0.7, color="#27ae60")
    ax_d.plot([-2.6, -1.2], [-2.6, -1.2], "k--", lw=1.0)
    ax_d.set_xlabel("Ground-truth $x_0$")
    ax_d.set_ylabel("Refined $x_0$")
    ax_d.set_title("D. 162-region $x_0$ recovery (synthetic fallback)")
    ax_d.grid(alpha=0.25)

fig.suptitle(
    "Zero-Shot Amortized VEP162 Inference & C++ Adjoint Refinement (MNE-User Flavor)",
    fontsize=12.5,
    fontweight="bold",
)
fig_path = _FIG_DIR / "mne_seeg_mne_flavor.png"
fig.savefig(fig_path, dpi=140)
plt.show()
plt.close(fig)

print(
    f"\nSaved diagnostic figure to {fig_path} | "
    f"total demo runtime = {time.perf_counter() - t_demo_start:.2f} s"
)
