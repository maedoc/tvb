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
# | **Whole-brain model (Fig. 4)** | `MontbrioPazoRoxin` 6D `{G,α,β,J,η,Δ}`, `240 s` BOLD, `Difference` coupling, $\sigma=\sqrt{0.03}\approx 0.173$ in $\dot{v}_i$ only | `MontbrioPazoRoxin` **4D `{G,J,η,Δ}`** (`α,β` omitted), **`2000 ms`** raw rate (`1800 ms` post-burn-in = **133× shorter**), `coupling.Difference()`, `nsig=[0.0, 0.015]` ($\sigma=\sqrt{0.03}\approx 0.173$ in $\dot{v}_i$ only), **`dt=0.02 ms`**, **15 compact features** (10 `mean_std` spatio-temporal + 5 unreduced `84×84` `fc_summary`) |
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
# Using `sample_prior_predictive(..., device=dev_id)` with **`coupling.Difference()`**, **`dt = 0.02 ms`**, **`nsig = [0.0, 0.015]`** ($\sigma = \sqrt{2 \times 0.015} = \sqrt{0.03} \approx 0.173$ injected solely into $\dot{v}_i$, matching Hashemi et al. Eq. 2), and `2000 ms` (`1800 ms` post-burn-in), we compress the 5 spatio-temporal summaries via **`spatial_reduction="mean_std"`** (`10` features) and compute **`fc_summary`** (`5` features) separately **without** spatial reduction on the full `84×84` network (`15` compact features total instead of `425` raw node-wise features!) so unembedded `tvb.inference.NPE(estimator="MAF")` avoids the curse of dimensionality and preserves true pairwise FC statistics when inferring homogeneous $\theta = (G, J, \eta, \Delta)$. We compare **FC-only** (`5` features) against **spatio-temporal + FC** (`15` features).

# %%
mpr = h24.run_mpr_homogeneous_sbi(data, n_train=3600, n_cal=400, n_steps=100000, epochs=90)
print(
    f"Vulkan MPR bank (dt={mpr['dt']} ms, nsig={mpr['nsig']}, {mpr['n_features']} feat.): valid={mpr['n_valid']}/{mpr['n_requested']} "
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
# Left: published Figure 4 (HAL preprint Figure 5) from Hashemi et al. (2024), *Mach. Learn.: Sci. Technol.*
# 5(3):035019 (DOI: `10.1088/2632-2153/ad6230`, CC-BY 4.0; reproduced here for visual comparison only).
# Right: our native TVB + Vulkan GPU + `tvb.inference` reproduction.

# %%
fig_cmp = h24.plot_paired_reference(mpr)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **Eq. (2) `Difference` coupling & `v`-only noise fix (`15` features, `1800 ms`, `nsig = [0.0, 0.015]`)**: Switching from `coupling.Linear()` with noise in both `r` and `v` (`nsig = [0.02, 0.02]`, `16.48%` invalid draws) to Paper Eq. (2)'s `coupling.Difference()` and `v`-only noise (`nsig = [0.0, 0.015]`, $\sigma = \sqrt{0.03} \approx 0.173$) cuts invalid draws to **`0.28%`** (`3989/4000` valid at `dt = 0.02 ms`), eliminates the upper-bound pinning on `G`, and yields spike-free low-amplitude firing-rate traces.
# - **What VoR Fig. 4 (HAL preprint Fig. 5) reproduces (and what it does not)**: Running `fc_summary` unreduced on the full `84×84` network (separately from the `10` `mean_std` spatio-temporal features) fixes the `mean_std` FC collapse that previously yielded three dead zero columns. Even with true 5D `84×84` FC summaries, `1800 ms` raw firing rate carries minimal slow-timescale FC information (`FC-only` shrinkage: `G = -0.031, J = -0.009, η = -0.041, Δ = 0.005`; mean `-0.019`). On the `15`-feature spatio-temporal + FC summary, **`Δ` concentrates sharply** (`shrink = 0.985`) along a strong **`ρ(η, Δ) = -0.81`** ridge, while **`G`, `J`, and `η` remain nearly flat/uniform** (`shrink = -0.076, -0.036, -0.027`; mean shrinkage `0.212`). Pairwise correlations (`ρ(G,Δ)=-0.04`, `ρ(G,J)=-0.00`, `ρ(G,η)=-0.01`, `ρ(J,η)=-0.20`, `ρ(J,Δ)=-0.17`) do not recover the paper's BOLD-FCD ridges (`ρ(G,Δ)≈-0.7, ρ(G,J)≈-0.3, ρ(J,η)≈-0.9, ρ(J,Δ)≈+0.6`), because `1800 ms` raw firing rate lacks ultra-slow BOLD FCD dynamics.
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
