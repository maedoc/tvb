# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # Hashemi et al. (2024) — *Simulation-Based Inference on Virtual Brain Models of Disorders*
#
# **Paper reproduced**:
# > Hashemi, M., Ziaeemehr, A., Woodman, M. M., Fousek, J., Petkoski, S., & Jirsa, V. (2024).
# > *Simulation-based inference on virtual brain models of disorders.*
# > **Machine Learning: Science and Technology**, 5(3):035019.
# > DOI: [10.1088/2632-2153/ad6230](https://doi.org/10.1088/2632-2153/ad6230). (HAL OA: `hal-04654276`, CC-BY 4.0)
#
# **Reference repository**: [`ins-amu/SBI-VBMs`](https://github.com/ins-amu/SBI-VBMs).
#
# ---
#
# ## Paper vs. TVB Native Reproduction
#
# | Component | Hashemi et al. (2024) `SBI-VBMs` | This TVB Reproduction |
# |---|---|---|
# | **Connectome & disorder masks** | 84–88 ROI HCP SC + $M_{\mathrm{inter}}, M_{\mathrm{intra}}$ | Bundled **`data/hcp_84_connectome.npz`** + exact lesion-mask helper |
# | **Whole-brain model (Fig. 4)** | `MontbrioPazoRoxin` (6D `{G,α,β,J,η,Δ}`) | **`MontbrioPazoRoxin`** 4D `{G,J,η,Δ}` on **RTX 4090 Vulkan (`vulkan:0`)** |
# | **Epilepsy spatial inference** | Heterogeneous excitability $\eta_i$ / focus | 12-ROI **`Epileptor2D`** focus `x0[2]` + coupling `G` |
# | **Inference paradigms** | `sbi` PyTorch `MAF`/`NSF` (100k sims) | **`tvb.inference.NPE` (`MAF`)** vs. **`StanPathfinderSampler`** & **`StanLaplaceSampler`** (C++ adjoint) |
# | **Identifiability checks** | Active subspaces & Hessian | **`analyze_identifiability`** eigenvalue spectrum + **FC-only vs. spatio-temporal** ablation |
#
# > **Budget & scaling note**: To run in under ~2 min on a single workstation, we use `3,600` Vulkan simulations for the 4D `MPR` ridge recovery (vs. 100k in the paper) with a demo-scaled max-weight HCP-84 connectome (`G ∈ [0.05, 2.5]`) and compare `NPE` against adjoint-based `StanPathfinderSampler` and `StanLaplaceSampler` on a 2-subnet 12-ROI `Epileptor2D` cortical network (`focus`: 1 node, `healthy`: 11 nodes, `Ks = -0.5`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import hashemi2024 as h24

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
data = h24.load_disordered_connectome()
dev_id, dev_name = h24.detect_vulkan_device()
les = h24.summarize_disorder_lesions(data)
print(f"Connectome: HCP-{data['n_nodes']} | GPU: {dev_id} ({dev_name})")
print(
    f"Lesion mask check | intact={les['intact_sum']:.2f} | "
    f"inter(0.5)={les['inter_retained_pct']:.1f}% | "
    f"intra(0.5)={les['intra_retained_pct']:.1f}% | "
    f"both(0.4,0.4)={les['combined_retained_pct']:.1f}%"
)

# %% [markdown]
# ## 1. Figure 4 — Homogeneous `MontbrioPazoRoxin` Non-Identifiable Ridges
#
# Using `sample_prior_predictive(..., device="vulkan:0")` on the 84-region HCP
# connectome, we train `tvb.inference.NPE(estimator="MAF")` to recover
# $\theta = (G, J, \eta, \Delta)$ and compare **FC-only** summaries against
# **spatio-temporal + FC** summaries (`mean`, `std`, `skewness`, `kurtosis`, `fc_summary`).
# As in Hashemi et al. (2024) Figure 4, strong correlations emerge along the
# $(\eta, \Delta)$ and $(J, \eta)$ degeneracy ridges.

# %%
mpr = h24.run_mpr_homogeneous_sbi(data, n_train=3600, n_cal=400, n_steps=6000, epochs=90)
print(
    f"Vulkan MPR bank: {mpr['n_valid']} valid sims in {mpr['t_sim']:.2f}s "
    f"({mpr['n_valid']/mpr['t_sim']:.1f} sim/s)"
)
print(f"Mean shrinkage | FC-only={mpr['shrink_fc'].mean():.3f} vs Spatio-temp+FC={mpr['shrink_full'].mean():.3f}")
print(f"Ridge correlations: rho(eta, Delta)={mpr['corr'][2,3]:.2f}, rho(J, eta)={mpr['corr'][1,2]:.2f}, rho(J, Delta)={mpr['corr'][1,3]:.2f}")
fig_mpr = h24.plot_mpr_fig4_repro(mpr)
plt.show()

# %% [markdown]
# ## 2. Spatial Excitability Inference: Amortized `NPE` vs. `StanPathfinderSampler` & `StanLaplaceSampler`
#
# On a 2-subnet 12-region cortical network of `hcp_84` with `Epileptor2D` (`Ks = -0.5, Kvf = 0.0`),
# an epileptogenic `focus` (1 node, `focus.x0 = -1.48`), and `healthy` cortex (11 nodes, `x0 = -2.5`),
# all three samplers infer the **exact same** `("healthy_to_focus.a", "focus.x0")` on the exact same `obs_x`:
# - **Amortized `NPE` (`MAF`)** trained on a **RTX 4090 Vulkan** simulation bank,
# - **`StanPathfinderSampler`** (multi-path L-BFGS + PSIS variational approximation),
# - **`StanLaplaceSampler`** (exact reverse-mode C++ adjoint MAP + Hessian curvature),
# and validate all three via **posterior predictive seizure propagation checks** across all 12 ROIs.

# %%
epi = h24.run_epileptor_sbi_vs_fit(data, n_train=2000, n_steps=4000)
print(
    f"Params={epi['param_names']} | True={epi['theta_true']} | "
    f"NPE med={np.median(epi['npe_draws'], axis=0).round(3)} ({epi['t_vk']:.2f}s Vk) | "
    f"PF mean={epi['pf_draws'].mean(0).round(3)} ({epi['t_pf']:.2f}s) | "
    f"Laplace mode={epi['lap_mode'].round(3)} ({epi['t_lap']:.2f}s)"
)
print(f"Post-burn-in std | focus={epi['obs_std'][0]:.3f} vs healthy mean={epi['obs_std'][1:].mean():.3f}")
print(f"Hessian eigenvalues: {epi['hess_eigs']}")
fig_epi = h24.plot_epileptor_comparison(epi)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# Left: published Figure 4 from Hashemi et al. (2024), *Mach. Learn.: Sci. Technol.*
# 5(3):035019 (DOI: `10.1088/2632-2153/ad6230`, CC-BY 4.0; reproduced here for visual
# comparison only). Right: our native TVB + RTX 4090 Vulkan + `tvb.inference` reproduction.

# %%
fig_cmp = h24.plot_paired_reference(mpr)
plt.show()
