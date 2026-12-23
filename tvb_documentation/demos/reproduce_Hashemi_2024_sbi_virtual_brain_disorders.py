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
# ## Paper vs. TVB Native Reproduction
#
# | Component | Hashemi et al. (2024) `SBI-VBMs` | This TVB Reproduction |
# |---|---|---|
# | **Connectome & disorder masks** | **$N_n = 88$** ROI HCP SC + limbic-only $M_{\mathrm{intra}}$ | Bundled **`data/hcp_84_connectome.npz`** (`84` ROIs, no labels) + **full-hemisphere inter/intra proxy** (`m_intra_all`, **not** limbic-only) |
# | **Whole-brain model (Fig. 4)** | `MontbrioPazoRoxin` 6D `{G,α,β,J,η,Δ}`, `240 s` BOLD, $\sigma=\sqrt{0.03}\approx 0.173$ | `MontbrioPazoRoxin` **4D `{G,J,η,Δ}`** (`α,β` omitted), **`600 ms`** raw rate (`550 ms` post-burn-in = **436× shorter**), `nsig=0.002` (**~87× smaller**), **`dt=0.02 ms`** |
# | **4D Prior ranges** | $G\in[0,1], J\in[1,30], \eta\in[-6,-3.5], \Delta\in[0.1,2]$ | $G\in[0.05,2.5], J\in[8,22], \eta\in[-5.8,-3.7], \Delta\in[0.25,1.6]$ |
# | **Epilepsy spatial inference** | Heterogeneous excitability $\eta_i$ / focus | 12-ROI **`Epileptor2D`** (`focus`: `x0=-1.48`, `healthy` prop. zone: `x0=-2.05`), **`focus_to_healthy.a`** + **`focus.x0`** |
# | **Inference paradigms** | `sbi` PyTorch `MAF`/`NSF` (100k sims) | **`tvb.inference.NPE` (`MAF`, `ensemble_size=3`)** vs. **`StanPathfinderSampler`** & **`StanLaplaceSampler`** |
# | **Identifiability checks** | Active subspaces & Hessian | **`analyze_identifiability`** eigenvalue spectrum + eigenvector alignment + **FC-only vs. spatio-temporal** ablation |

# %% [markdown]
# ## 1. Load HCP-84 Connectome, Detect GPU & Inspect Full-Hemisphere Lesion Proxies
#
# We load the bundled 84-region HCP connectome (note: lacking ROI labels, `m_intra_all` covers **all**
# intra-hemispheric edges rather than the limbic-only `M_intra` in Hashemi et al. Section 2.2) and verify
# the lesion mask weights.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import hashemi2024 as h24

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
data = h24.load_disordered_connectome()
dev_id, dev_name = h24.detect_vulkan_device()
les = h24.summarize_disorder_lesions(data)
print(f"Connectome: HCP-{data['n_nodes']} (no ROI labels; paper uses N_n=88) | GPU: {dev_id} ({dev_name})")
print(
    f"Full-hemisphere lesion proxy (NOT limbic-only; alpha/beta not inferred in Sec. 2) | "
    f"intact={les['intact_sum']:.2f} | inter(0.5)={les['inter_retained_pct']:.1f}% | "
    f"intra_all(0.5)={les['intra_retained_pct']:.1f}% | both(0.4,0.4)={les['combined_retained_pct']:.1f}%"
)

# %% [markdown]
# ## 2. Figure 4 — Homogeneous `MontbrioPazoRoxin` Non-Identifiable Ridges (`dt = 0.02 ms`)
#
# Using `sample_prior_predictive(..., device=dev_id)` with **`dt = 0.02 ms`** (reducing `SimulationBank.invalid_rate`
# from **`28.9%`** at `dt = 0.1 ms` to **`~2.0%`**!), we train `tvb.inference.NPE(estimator="MAF")` on
# `n_train_actual` valid draws to recover $\theta = (G, J, \eta, \Delta)$ and compare **FC-only** summaries against
# **spatio-temporal + FC** summaries (`mean`, `std`, `skewness`, `kurtosis`, `average_power`, `fc_summary`).

# %%
mpr = h24.run_mpr_homogeneous_sbi(data, n_train=3600, n_cal=400, n_steps=30000, epochs=90)
print(
    f"Vulkan MPR bank (dt={mpr['dt']} ms): valid={mpr['n_valid']}/{mpr['n_requested']} "
    f"(invalid_rate={100*mpr['invalid_rate']:.2f}%, n_train_actual={mpr['n_train_actual']}) "
    f"in {mpr['t_sim']:.2f}s ({mpr['n_valid']/mpr['t_sim']:.1f} sim/s)"
)
print(f"Target={np.round(mpr['theta_target'], 3)} | Nearest th_obs={np.round(mpr['theta_true'], 3)}")
print(
    "Per-param shrinkage | "
    + ", ".join(f"{nm}: FC={sf:.3f}/Full={fl:.3f}" for nm, sf, fl in zip(["G", "J", "eta", "Delta"], mpr["shrink_fc"], mpr["shrink_full"]))
)
print(f"Mean shrinkage | FC-only={mpr['shrink_fc'].mean():.3f} vs Spatio-temp+FC={mpr['shrink_full'].mean():.3f}")
print(f"Ridge correlations: rho(eta, Delta)={mpr['corr'][2,3]:.2f}, rho(J, eta)={mpr['corr'][1,2]:.2f}, rho(J, Delta)={mpr['corr'][1,3]:.2f}")
fig_mpr = h24.plot_mpr_fig4_repro(mpr)
plt.show()

# %% [markdown]
# ## 3. Spatial Excitability & Propagation: `NPE` vs. `StanPathfinderSampler` & `StanLaplaceSampler`
#
# On a 2-subnet 12-region cortical network of `hcp_84` with `Epileptor2D` (`Ks = -0.5, Kvf = 0.0`),
# an epileptogenic `focus` (1 node, `focus.x0 = -1.48`), and propagation-zone `healthy` cortex
# (11 nodes, `x0 = -2.05`), all three samplers infer the **same** `("focus_to_healthy.a", "focus.x0")`
# (efferent seizure-propagation direction!) on the exact same `obs_x`. We report **full `NPE` wall time**
# (`bank + train + infer`) alongside `Pathfinder` and `Laplace`, inspect exact focus PPC 10–90% intervals,
# and check Hessian eigenvector alignment.

# %%
epi = h24.run_epileptor_sbi_vs_fit(data, n_train=2400, n_steps=4000)
print(
    f"Vulkan Epileptor2D bank: valid={epi['n_valid']}/{epi['n_requested']} "
    f"(invalid_rate={100*epi['invalid_rate']:.2f}%) | "
    f"NPE time={epi['t_npe_total']:.2f}s (bank={epi['t_vk']:.2f}s, train={epi['t_npe_train']:.2f}s, infer={epi['t_npe_infer']:.3f}s)"
)
print(
    f"Params={epi['param_names']} | True={epi['theta_true']} | "
    f"NPE med={np.median(epi['npe_draws'], axis=0).round(3)} | "
    f"PF mean={epi['pf_draws'].mean(0).round(3)} ({epi['t_pf']:.2f}s) | "
    f"Laplace mode={epi['lap_mode'].round(3)} ({epi['t_lap']:.2f}s)"
)
npe_f = np.quantile(epi["ppc_npe"][:, 0], [0.1, 0.9])
lap_f = np.quantile(epi["ppc_lap"][:, 0], [0.1, 0.9])
print(
    f"Post-burn-in std | focus={epi['obs_std'][0]:.3f} vs prop-zone mean={epi['obs_std'][1:].mean():.3f} | "
    f"focus PPC 10–90%: NPE=[{npe_f[0]:.3f}, {npe_f[1]:.3f}], Lap=[{lap_f[0]:.3f}, {lap_f[1]:.3f}]"
)
print(f"Hessian eigenvalues: {epi['hess_eigs']}")
fig_epi = h24.plot_epileptor_comparison(epi)
plt.show()

# %% [markdown]
# ## 4. Comparison with Original Manuscript Figure
#
# Left: published Figure 4 from Hashemi et al. (2024), *Mach. Learn.: Sci. Technol.*
# 5(3):035019 (DOI: `10.1088/2632-2153/ad6230`, CC-BY 4.0; reproduced here for visual comparison only).
# Right: our native TVB + Vulkan GPU + `tvb.inference` reproduction.

# %%
fig_cmp = h24.plot_paired_reference(mpr)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **MPR stability fix (`dt = 0.02 ms`)**: Reducing `dt` from `0.1 ms` to `0.02 ms` cuts `SimulationBank.invalid_rate`
#   from `28.9%` down to `~2.0%` (`2.02%`, `3919/4000` valid draws, leaving `n_train_actual = 3331` of the requested
#   `3600` training draws after the `85/15` train/cal split), preserving nearly the entire prior support.
# - **What Fig. 4 reproduces (and what it does not)**: At `550 ms` post-burn-in raw firing rate (`436×` shorter than
#   the paper's `240 s` BOLD) and `nsig = 0.002` (`~87×` smaller than $\sqrt{0.03} \approx 0.173$), the `(η, Δ)`, `(J, η)`,
#   and `(J, Δ)` degeneracy ridges are clearly recovered, whereas **global coupling `G` remains poorly shrunk** and
#   FC/FCD matrices lack slow-BOLD structure (shown explicitly via per-parameter shrinkage).
# - **Full-hemisphere `m_intra_all` caveat**: Because `hcp_84_connectome.npz` (`84` ROIs vs `N_n = 88` in Hashemi et al.)
#   omits ROI labels, `m_intra_all` masks all intra-hemispheric connections rather than limbic-only tracts, and `(α, β)`
#   are omitted from the 4D inference setup.
# - **Corrected seizure propagation direction & `focus_to_healthy.a` double-scaling fix**: Switching from
#   `healthy_to_focus.a` (quiescent cortex `x0 = -2.5`) to **`focus_to_healthy.a`** with propagation-zone cortex
#   (`x0 = -2.05`) produces genuine healthy-node recruitment and improves the sloppy Hessian eigenvalue by two orders
#   of magnitude. Setting `scale=1.0` with `coupling=Difference(a=scale)` on `focus -> healthy` prevents sweep/fit/SBI
#   overrides of `focus_to_healthy.a` from double-multiplying by a baked-in `scale=0.28` (which previously shrunk
#   the NPE prior bank's effective coupling range to `[0.014, 0.168]` and pushed `obs` at `a=0.28` out of distribution),
#   while explicit `fs=2000.0` is passed to `FeaturePipeline` as defense-in-depth.
