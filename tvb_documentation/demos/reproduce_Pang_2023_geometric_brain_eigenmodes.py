# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Pang et al. (2023): Geometric Constraints on Human Brain Function
#
# **Paper**: Pang, J. C., Aquino, K. M., Oldehinkel, M., Robinson, P. A., Fulcher, B. D., Breakspear, M., & Fornito, A. (2023).
# *Geometric constraints on human brain function.* **Nature**, 618(7965), 566–574.
# DOI: [10.1038/s41586-023-06098-1](https://doi.org/10.1038/s41586-023-06098-1) (CC-BY 4.0).
# **Companion Repositories**: [NSBLab/neuromodes](https://github.com/NSBLab/neuromodes) and [BMHLab/BrainEigenmodes_legacy](https://github.com/BMHLab/BrainEigenmodes_legacy).
#
# ## Governing Equations (Neural Field Damped Wave Model)
# In modal coordinates of the cortical Laplace–Beltrami Operator ($\Delta \psi_k = -\lambda_k \psi_k$),
# neural activity $\phi(\mathbf{r}, t) = \sum_k \phi_k(t)\psi_k(\mathbf{r})$ obeys (Robinson et al., 2003; Pang et al., 2023):
#
# $$\frac{d\phi_k}{dt} = v_k, \qquad \frac{dv_k}{dt} = \gamma_s^2\left[Q_k(t) - \frac{2}{\gamma_s}v_k - (1 + r_s^2\lambda_k)\phi_k\right]$$
#
# with damping rate $\gamma_s = 116\;\text{s}^{-1} = 0.116\;\text{ms}^{-1}$ and axonal length scale $r_s = 30.0\;\text{mm}$
# (matching `loadParameters_wave_func.m`; the Nature paper optimizes $r_s = 28.9\;\text{mm}$ for resting-state and V1-evoked waves).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Pang et al. (2023) | This TVB Demo |
# |---|---|---|
# | Cortical mesh | `fsLR_32k` midthickness LH (~32k vertices) | Bundled TVB `cortex_16384.zip` LH (`8,192` vertices) + `gdist` |
# | Geometric modes ($N=200$) | LaPy FEM LBO (mode 200 $\approx 30\;\text{mm}$) | Stage 1 **`CorticalSurface.eigenmodes(n_modes=200)`** (mode 200 $= 40.3\;\text{mm}$) |
# | EDR graph | Stochastic binary $P=e^{-0.12 d}$ (`1.55%` density) | Stochastic binary $P=e^{-0.12 d}$ on `cortex_16384` LH (`~1.04%` density) |
# | Connectome & DM | Empirical (`0.10%`) vs density-matched (`1.55%`; **DM > SC**) | Empirical (`~0.10%`) vs **edge-count-matched** SC (matches EDR `nnz`, **inverted**: `SC_DM=0.624 < SC=0.887`, disclosed below) |
# | Dynamics | `model_neural_waves.m` (1 ms V1 pulse, $t=1\text{–}2\;\text{ms}$) | Custom TVB C++ `ExprVm` (`DampedWaveModeExpr`, **1 ms pulse**) vs calibrated `ReducedWongWang` |
# | Hemodynamics | Balloon–Windkessel forward model | `tvb.analyzers.apply_balloon_windkessel(..., preset="stephan2007_3t", tr_ms=720.0)` |
# | Task / FC targets | HCP resting-state (`1200 TRs`) & 47 task contrasts ($N=255$) | 7 synthetic Gaussian **blob proxy maps** & distance-weighted `fc_proxy` (`151 TRs`) |
# | Reference figure | Published Nature Fig. 2 (CC-BY 4.0) | Paired comparison with `Pang_2023_ref_fig.jpg` |

# %% [markdown]
# ## 1. Load & Inspect Left-Hemisphere Cortical Surface, Region Mapping & Connectome
#
# We load TVB's bundled `cortex_16384.zip` left hemisphere (verified via `'l*'` region labels and positive mean $y$),
# wrap it in a `CorticalSurface` and Stage 1 `RegionMapping`, and inspect vertex/triangle counts and connectome shape.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import BALLOON_PRESETS
from tvb.simulator import integrators, monitors
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
from paper_reproductions import pang2023 as p23

data = p23.load_tvb_lh_cortex_and_connectome()
print(
    f"Loaded verified LH cortex (mean y={data['verts'][:, 1].mean():.1f} mm): "
    f"{len(data['verts'])} vertices, {len(data['tris'])} tris, {len(data['lh_regions'])} LH regions | "
    f"SC shape={data['sc_weights'].shape} | BALLOON_PRESETS={list(BALLOON_PRESETS.keys())}"
)

# %% [markdown]
# ## 2. Compute Eigenmode Bases & Construct TVB `ExprVm` Wave Model
#
# We compute 200 eigenmodes for four vertex bases:
# 1. **Geometric** via Stage 1 `CorticalSurface.eigenmodes(n_modes=200, method="cotangent")`.
# 2. **EDR**: stochastic binary graph with edge probability $P_{ij} = \exp(-0.12\,d_{ij})$.
# 3. **Connectome**: sparse empirical SC graph (`~0.10%` density, mirroring Pang et al. 2023).
# 4. **Connectome (density matched)**: empirical SC **expanded** (not pruned!) to match the exact nonzero edge count of EDR.
#
# We also verify single-step numerical parity between pure-Python `dfun` and TVB's compiled C++ `ExprVm`.

# %%
bases = p23.compute_all_eigenmode_bases(data, n_modes=200)
timing_lbl = (
    f"loaded from cache in {bases['elapsed_s']:.2f} s (cold solve was {bases['cold_elapsed_s']:.2f} s)"
    if bases.get("cache_hit")
    else f"cold solve in {bases['elapsed_s']:.2f} s"
)
d_pct = bases["densities_pct"]
nnz = bases["nnz_counts"]
print(f"4×200 eigenmode bases {timing_lbl}")
print(
    f"Graph densities: ring1={d_pct['ring1']:.3f}% ({nnz['ring1']:,} nnz) | "
    f"SC={d_pct['sc']:.3f}% ({nnz['sc']:,} nnz) | "
    f"EDR={d_pct['edr']:.3f}% ({nnz['edr']:,} nnz) | "
    f"SC_DM={d_pct['sc_dm']:.3f}% ({nnz['sc_dm']:,} nnz)"
)
print(
    f"Mode 2–200 wavelength range: {bases['wavelengths_mm'][0]:.1f} mm → {bases['wavelengths_mm'][-1]:.1f} mm "
    f"(vs ~30 mm on fsLR_32k) | lV1 seed #{bases['v1_seed']} | gdist max = {bases['gdist_v1'].max():.1f} mm"
)

eval_geo, _ = bases["Geometric"]
wave_check = p23.DampedWaveModeExpr(
    gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=np.array([float(eval_geo[5])])
)
parity_diff = p23.verify_exprvm_parity(wave_check, np.array([[0.2], [-0.01]]), np.array([[0.0]]))
print(f"DampedWaveModeExpr C++ ExprVm parity max |Δ| = {parity_diff:.2e} (float32 single-precision level)")

# %% [markdown]
# ## 3. Run 1 ms V1-Evoked Waves, BOLD FC, Calibrated `ReducedWongWang` & Modal Reconstruction
#
# Following Pang et al. (2023) Methods, we apply a **1 ms V1-localized pulse** ($Q=20\;\text{s}^{-1}$),
# record the exact end-of-pulse state via `monitors.Raw()` to preserve velocity continuity into free propagation,
# simulate `120 s` (`151` post-transient TRs) of resting-state waves transformed with `stephan2007_3t` BOLD,
# and sweep `ReducedWongWang` global coupling $a$ on row-sum-normalized `connectivity_76.zip`.

# %%
wave_res = p23.run_wave_model_and_wong_wang_baseline(data, bases)
recon = p23.run_modal_reconstruction_benchmark(data, bases, wave_res)
print(
    f"RWW coupling sweep (a, r_proxy): "
    + ", ".join(f"({a:.1f}, {r:.3f})" for a, r in wave_res["rww_curve"])
)
print(
    f"BOLD FC vs synthetic fc_proxy (151 TRs): Wave+BW r = {wave_res['r_fc_wave']:.3f} | "
    f"Calibrated RWW+BW (a={wave_res['rww_best_a']:.1f}) r = {wave_res['r_fc_rww']:.3f}"
)
print(
    "Mean blob-map accuracy @ N=200: "
    + ", ".join(f"{k}={v[-1].mean():.3f}" for k, v in recon["curves"].items())
)

# %% [markdown]
# ## 4. Eigenmodes, Graph Densities & Reconstruction Accuracy (Paper Fig. 2)

# %%
fig1 = p23.plot_eigenmodes_and_recon(data, bases, recon)
plt.show()

# %% [markdown]
# ## 5. Traveling Waves (Per-Frame Normalized), BOLD FC & Wavelength Removal (Paper Figs. 3–4)
#
# Because $\gamma_s = 0.116\;\text{ms}^{-1}$ yields an amplitude decay time constant of $1/\gamma_s \approx 8.6\;\text{ms}$,
# we mirror Pang et al. (2023) Fig. 4c by plotting **per-frame p99-normalized** snapshots at $t \approx 5.5, 15.5, 35.5, 41.5\;\text{ms}$
# (0.5 ms bin-center offset from `TemporalAverage`) with each frame's absolute p99 amplitude annotated in its title.

# %%
fig2 = p23.plot_waves_bold_and_spectrum(data, bases, wave_res, recon)
plt.show()

# %% [markdown]
# ## 6. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 2 of Pang et al. (2023) (Nature, CC-BY 4.0)
# directly above our TVB reproduction of geometric vs. EDR/connectome eigenmodes and
# modal reconstruction accuracy curves across $N = 1\dots 200$ modes (with sign-aligned $\psi_2$).

# %%
_ref = pathlib.Path("figures/Pang_2023_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Pang_2023_ref_fig.jpg")
fig_cmp = p23.plot_paired_comparison(_ref, data, bases, recon)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **Density-matching ordering inversion vs. Nature Fig. 2c**: Unlike pruning edges, matching the empirical connectome (`~0.10%` density)
#   to the stochastic binary EDR graph (`P = exp(-0.12 d)`, `~1.04%` density on `cortex_16384` LH vs `1.55%` on `fsLR_32k`)
#   **adds** SC-weighted inter-regional edges until both graphs share the exact same `nnz`. However, because
#   `_sample_sc_edges_to_count` adds `~646k` directed (`~323k` undirected) unweighted parcel-to-parcel jumps uniformly across
#   vertices without intra-parcel distance locality, those long-range edges drown out the `49,140` local `ring1` mesh edges
#   by `>13×` in `L_norm`. As a result, **`Connectome (density matched)` (`r = 0.624`) drops below sparse `Connectome`
#   (`r = 0.887`)**, inverting Nature Fig. 2c (`SC_DM > SC`), and `SC (DM) ψ_20` appears as high-frequency salt-and-pepper noise
#   (`Geometric = 0.991 ≈ EDR = 0.987 > SC = 0.887 > SC_DM = 0.624`).
# - **Synthetic proxy targets**: The 7 task-map rows are labeled `Proxy map 1…7` (random 3D Gaussian blobs, **not**
#   empirical HCP contrasts), `fc_proxy` is a distance-heavy synthetic matrix (`0.65·exp(-d/38) + 0.35·SC`), and the
#   *Modal FC fit* curve measures self-reconstruction of wave-model resting activity generated in the geometric basis.
# - **120 s simulation budget & RWW baseline**: Resting-state BOLD runs `120 s` (`151` post-transient TRs vs `1200` in HCP),
#   creating higher FC sampling variance. Calibrating `ReducedWongWang` on row-sum-normalized `connectivity_76.zip` improves
#   it from a saturated baseline (`a=0.04`, $S \approx 0.81$) to its peak working point (`rww_best_a`), though the comparison
#   against distance-dominated `fc_proxy` still does not replicate Pang Fig. 4b's empirical HCP result (`0.42` vs `0.41`).
# - **Model parameters & precision**: $r_s = 30.0\;\text{mm}$ follows `loadParameters_wave_func.m` (vs optimized $28.9\;\text{mm}$
#   in the paper), mode 200 wavelength is `40.3 mm` (vs `~30 mm` on `fsLR_32k`), and `DampedWaveModeExpr` matches pure Python
#   at `float32` single-precision level (`~1.9e-7`).
