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
# # Reproducing Vohryzek et al. (2025): Rare Long-Range Connections Beyond Cortical Geometry
#
# **Paper**: Vohryzek, J., Sanz-Perl, Y., Kringelbach, M. L., & Deco, G. (2025).
# *Human brain dynamics are shaped by rare long-range connections over and above cortical geometry.*
# **PNAS**, 122(1), e2415102122.
# DOI: [10.1073/pnas.2415102122](https://doi.org/10.1073/pnas.2415102122).
# **Companion Repository**: [jvohryzek/BrainEigenmodes_EDRLR](https://github.com/jvohryzek/BrainEigenmodes_EDRLR).
#
# ## Governing Priors & Equations
# Following Vohryzek et al. (2025):
# - **Pure EDR (continuous / binary)**: $W_{ij} = \exp(-\lambda x_{ij})$ with $\lambda = 0.12\;\text{mm}^{-1}$.
# - **EDR + rare Long-Range shortcuts (EDR+LR)**: local exponential decay $\lambda = 0.162\;\text{mm}^{-1}$
#   augmented with the strongest top-4% empirical SC exceptions at Euclidean distance $d_{ij} > 40\;\text{mm}$ (scaled by `0.65`).
# - **Specificity ablations**: distance-matched `Rewired_LR`, equal-count `Random_LR`, and `Short_only` ($d \le 40\;\text{mm}$).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Vohryzek et al. (2025) | This TVB Demo |
# |---|---|---|
# | Parcellation / SC | Glasser360 LH (`fsLR_32k`) + HCP DTI | Bundled bilateral TVB `connectivity_68.zip` (parcel-level `EDR_bin` on 68 centroids) |
# | Target dynamics | Empirical HCP 3T resting & task fMRI ($N=255$) | Synthetic `SupHopf` ($\omega = 0.02\;\text{rad/ms} = \mathbf{3.18\;\text{Hz}}$, no BOLD) |
# | Tract lengths | Empirical DTI lengths | Identical Euclidean distances `d_euc` across all 6 priors (unconfounded vs. target DTI lengths) |
# | Ablations | Distance-matched rewired / random LR | Greedy distance-matched `Rewired_LR`, `Random_LR`, `Short_only` (3 seeds, fixed $G=0.30, a=-0.02$) |
# | Whole-brain sweep | Offline MATLAB/CPU | **Vulkan GPU (`nb.sweep(..., retain_traces=True, seeds=...)`)** diagnostic **LR-FC** landscapes |
# | Low-dim manifold | Time-series projection onto modes | Two-sided matrix projection $P_k\,\mathrm{FC}_{\mathrm{gt}}\,P_k$ |
# | Wave dynamics | Eigenmode wave model | Seeded TVB C++ `ExprVm` (`DampedWaveModeExpr`, dimensionless $r_s = 3.0$ on graph $L = D - W$) |
# | Reference figure | PNAS PDF/image returned HTTP 403 | Omitted honestly (no WAF/challenge bypass) |

# %% [markdown]
# ## 1. Build & Inspect EDR, EDR+LR, and Specificity-Ablation Connectomes
#
# We load `connectivity_68.zip`, compute pairwise Euclidean centroid distances, and assemble all six
# connectome priors. We also detect the active Vulkan GPU device used for the $(G, a)$ sweeps below.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend.cpp import notebook as nb
from paper_reproductions import vohryzek2025 as v25

dev_id, dev_name = v25.detect_vulkan_device()
setup = v25.build_edr_and_lr_connectomes(lam_edr=0.12, lam_edr_lr=0.162, th_dis=40.0, lr_frac=0.04)
print(f"Active sweep device: {dev_id} ({dev_name})")
print(
    f"Built 68-region connectomes: EDR_cont (λ=0.12), parcel-level EDR_bin, "
    f"EDR_LR (λ=0.162 + {setup['n_lr']} top-4% empirical LR edges, d > {setup['th_dis']:.0f} mm), "
    f"Rewired_LR, Random_LR, Short_only."
)
for name, mat in setup["priors"].items():
    nnz = int(np.count_nonzero(mat))
    print(f"  {name:11s} | nnz={nnz:4d} ({100*nnz/(68*67):.1f}% density) | max row sum={mat.sum(axis=1).max():.2f}")

# %% [markdown]
# ## 2. Diagnostic Vulkan `SupHopf` LR-FC Sweeps & Multi-Seed Ablations
#
# We run `nb.sweep(..., retain_traces=True, seeds=[...], device=dev_id)` across $(G, a)$ for `EDR_cont`
# and `EDR_LR` to map their **long-range FC fit landscapes** directly against the empirical-SC `SupHopf` target FC.
# Note that the 3-seed cross-prior benchmark below evaluates all six priors at the **fixed** working point
# `(G = 0.30, a = -0.02)` (shown as an open white circle on Panels B–C alongside each prior's best grid point `★`).

# %%
sweep_res = v25.run_vulkan_suphopf_sweeps(setup, n_seeds=3)
for key in ("EDR_cont", "EDR_LR"):
    ginfo = sweep_res["vulkan_grids"][key]
    print(
        f"Vulkan LR-FC sweep {key:8s}: best LR-FC r={ginfo['best_lr_fc']:.3f} "
        f"at (G={ginfo['best_g']:.2f}, a={ginfo['best_a']:.2f}) in {ginfo['elapsed_s']:.2f} s"
    )
print(
    f"Total Vulkan sweep: {sweep_res['vulkan_points']} pts on {sweep_res['device_used']} "
    f"in {sweep_res['vulkan_total_s']:.2f} s ({sweep_res['vulkan_points'] / sweep_res['vulkan_total_s']:.1f} pts/s)"
)
for name, s in sweep_res["summary"].items():
    print(
        f"  {name:11s} | FC r={s['fc_r']:.3f}±{s['fc_r_sd']:.3f} | "
        f"LR-FC r={s['fc_lr_r']:.3f}±{s['fc_lr_r_sd']:.3f} | "
        f"FCD KS={s['fcd_ks']:.3f}±{s['fcd_ks_sd']:.3f} | "
        f"metastab={s['metastability']:.3f} | turb={s['turb_mean']:.3f}"
    )

# %% [markdown]
# ## 3. Eigenmode Manifold Projection & `DampedWaveModeExpr` Modal Dynamics
#
# For each prior we compute the symmetric graph Laplacian $L = D - W$, measure low-rank LR-FC projection
# $P_k\,\mathrm{FC}_{\mathrm{gt}}\,P_k$, and simulate damped modal waves with TVB's C++ `ExprVm`
# using `r_s = 3.0` on raw dimensionless graph eigenvalues (equivalent stiffness $r_s^2\lambda = 9\lambda$),
# scoring the resulting wave LR-FC against the synthetic **`SupHopf` target FC**.

# %%
man_res = v25.run_wave_manifold_analysis(setup, sweep_res, n_seeds=3)
for name in setup["priors"]:
    print(
        f"  Wave {name:11s} | LR-FC r (vs SupHopf)={man_res['wave_fc_r'][name]:.3f}±{man_res['wave_fc_r_sd'][name]:.3f} | "
        f"P_20 LR-FC recon={man_res['fc_lr_recon'][name][9]:.3f}"
    )

# %% [markdown]
# ## 4. Main Results: Fit Gain, Turbulent Hierarchy & Low-Dimensional Manifold

# %%
fig = v25.plot_vohryzek_results(setup, sweep_res, man_res)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **Rare empirical long-range exceptions selectively boost LR-FC**: Augmenting local EDR ($\lambda = 0.162\;\text{mm}^{-1}$)
#   with the top-4% empirical long-range edges ($d > 40\;\text{mm}$, weight-scaled by `0.65`) raises LR-FC far above
#   `EDR_cont`, parcel-level `EDR_bin`, `Rewired_LR`, and `Random_LR` across 3 noise seeds. Note the target-SC overlap:
#   these empirical LR edge weights originate from the same `connectivity_68.zip` SC used to generate `ts_gt`.
# - **Why `Short_only` remains competitive even with matched Euclidean delays**: Even with zero edges $d > 40\;\text{mm}$
#   and identical `d_euc` delay matrices across all six priors, `Short_only` preserves **exact** empirical local SC weights
#   (unlike the isotropic exponential decay in `EDR_LR`), allowing multi-hop local paths to capture correlation structure.
# - **Synthetic dynamics & model choices**: `SupHopf` uses $\omega = 0.02\;\text{rad/ms} = 3.18\;\text{Hz}$ (not slow
#   `~0.05 Hz` BOLD); wave LR-FC is evaluated against the `SupHopf` synthetic FC (not empirical fMRI); `r_s = 3.0`
#   transparently maps dimensionless graph Laplacian eigenvalues into `DampedWaveModeExpr`; and low-dim manifold curves
#   use two-sided matrix projection $P_k\,\mathrm{FC}_{\mathrm{gt}}\,P_k$ rather than time-series projection.
# - **FCD KS nuance & reference figure**: `Random_LR` can match the global correlation variance envelope (low FCD KS)
#   despite near-zero spatial FC/LR-FC pattern fit. The PNAS PDF/image endpoint returned HTTP 403 to automated requests,
#   so no published figure crop is bundled here.
