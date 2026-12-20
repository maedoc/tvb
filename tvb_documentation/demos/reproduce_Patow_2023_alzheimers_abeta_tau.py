# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Patow et al. (2023) — Differential Amyloid-$\beta$ & Tau in Alzheimer's Disease
#
# **Citation**:
# > Patow, G., Stefanovski, L., Ritter, P., Deco, G., Kobeleva, X., & ADNI (2023).
# > *Whole-brain modeling of the differential influences of amyloid-beta and tau in Alzheimer's disease.*
# > **Alzheimer's Research & Therapy**, 15, 210.
# > DOI: [10.1186/s13195-023-01349-9](https://doi.org/10.1186/s13195-023-01349-9) |
# > Code: [`decolab/patow_abeta_tau_brainmodel`](https://github.com/decolab/patow_abeta_tau_brainmodel) (CC-BY 4.0).
#
# ## Scientific Overview
# In Alzheimer's disease (AD), **amyloid-$\beta$ ($A\beta$)** and **tau** accumulate along distinct anatomical hierarchies and perturb excitation–inhibition balance in opposite directions. Here we reproduce the differential protein-burden findings using heterogeneous **`models.SupHopf`** oscillators:
# $$a_i = a_0 + b_{A\beta} \cdot A\beta_i + b_\tau \cdot \tau_i, \qquad W^{\mathrm{eff}}_{ij} = W_{ij} \exp\!\bigl(-c_\tau (\tau_i + \tau_j)/2\bigr)$$
# coupled to **`tvb.analyzers.fmri_balloon.apply_balloon_windkessel`** for BOLD synthesis, a 2D RTX 4090 Vulkan sweep (`device="vulkan:0", grid=True`) over $(G, a_0)$, and **`tvb.simulator.fit`** optimization.
#
# ### Citations
# - Patow, G., Stefanovski, L., Ritter, P., Deco, G., Kobeleva, X., & ADNI (2023). *Whole-brain modeling of the differential influences of amyloid-beta and tau in Alzheimer's disease.* **Alzheimers Res Ther** 15:210.
# - Deco, G., Ponce-Alvarez, A., Hagmann, P., Romani, G. L., Mantini, D., & Corbetta, M. (2014). *How local excitation–inhibition ratio impacts the whole brain dynamics.* **J Neurosci** 34(23):7886–7898.
# - Deco, G., Kringelbach, M. L., Jirsa, V. K., & Ritter, P. (2017). *The dynamics of resting fluctuations in the brain: metastability and its dynamical cortical core.* **Sci Rep** 7:3095.
# - Stephan, K. E., Weiskopf, N., Drysdale, P. M., Robinson, P. A., & Friston, K. J. (2007). *Comparing hemodynamic models with DCM.* **NeuroImage** 38(3):387–401.
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Patow et al. (2023) | This TVB Demo |
# |---|---|---|
# | Cohort & PET data | ADNI HC/MCI/AD fMRI, dMRI, AV45/AV1451 PET | Template 76-region TVB connectome + synthetic DMN $A\beta$ & Braak $\tau$ proxies |
# | Neural mass model | AD-adapted DMF (`DMF_AD.py`, Deco 2014) | Stochastic `models.SupHopf` ($\omega = 2\pi\cdot 0.05\times 10^{-3}$ rad/ms, `dt=1 ms`) |
# | Forward BOLD model | Friston/Stephan Balloon-Windkessel | `tvb.analyzers.fmri_balloon.apply_balloon_windkessel` (`TR = 720 ms`, `120–140 s` series) |
# | Global sweep | CPU 1D $G$ sweep | Stochastic 2D `(G, a_0)` grid sweep (`144 × 120 s` on `cpu-openmp`; `HeunStochastic` on `vulkan:0` stalled) |
# | Fitting / comparison | phFCD KS across $A\beta+\tau$, $A\beta$, $\tau$, BEI | Native `tvb.simulator.fit.FitProblem` + `FCPearsonTarget` + 5-seed stage ablations (`mean ± SD`) |

# %%
import matplotlib.pyplot as plt
from paper_reproductions import patow2023 as p23

data = p23.load_patow_template_data()
targets = p23.generate_synthetic_cohort_targets(data)
print(f"Loaded template connectome: N={data['n_regions']} regions | stages={list(data['stages'].keys())}")
for st in ("HC", "MCI", "AD"):
    print(f"  {st:3s}: mean Aβ={data['stages'][st]['abeta'].mean():.3f}, mean τ={data['stages'][st]['tau'].mean():.3f}")

# %% [markdown]
# ## 1. Stochastic 2D Grid Sweep — Global Coupling $G$ vs. Bifurcation Offset $a_0$
#
# We evaluate a $12 \times 12 = 144$ grid of stochastic `SupHopf` whole-brain simulations (`120 s` each at `dt = 1.0 ms`, `omega = 2π·0.05e-3 rad/ms` resting-state fMRI scale; note `SupHopf.omega` GUI `Range` docstring starts at `0.05`) with heterogeneous initial phases on **`cpu-openmp`** (note: `HeunStochastic` on `vulkan:0` stalled on `SupHopf` in this build, while `HeunDeterministic` on `vulkan:0` succeeded cleanly in ~30 s), converting neural activity to BOLD with `apply_balloon_windkessel` and mapping the phase-FCD KS landscape.

# %%
sweep_res = p23.run_vulkan_2d_grid_sweep(data, targets)
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps): "
    f"device_used={sweep_res['device_used']} ({sweep_res['cpu_s']:.2f} s)"
)
print(
    f"phFCD KS range: [{sweep_res['ks_map'].min():.3f}, {sweep_res['ks_map'].max():.3f}] | "
    f"Static FC Pearson r range: [{sweep_res['fc_map'].min():.3f}, {sweep_res['fc_map'].max():.3f}]"
)

# %% [markdown]
# ## 2. `tvb.simulator.fit` Fine-Tuning & Differential $A\beta$ vs. $\tau$ Stage Ablations
#
# We fine-tune global coupling $G$ via `tvb.simulator.fit.FitProblem` + `FCPearsonTarget` + `ScipyOptimizer(L-BFGS-B)` and evaluate the four nested protein-burden models (**$A\beta + \tau$**, **$A\beta$ only**, **$\tau$ only**, and **Homogeneous**) across **HC**, **MCI**, and **AD** over `5` independent seeds (`mean ± SD`). Note: because synthetic targets use a single stochastic realization per stage, interpret relative KS orderings strictly alongside the plotted `± SD` bars.

# %%
fit_res = p23.fit_and_ablate_stages(data, targets, n_seeds=5)
fi = fit_res["fit_info"]
print(f"Fine-tuning ({fi['method']}): G_opt={fi['g_opt']:.3f}, loss={fi['loss']:.4f}, n_iter={fi['n_iter']}")
for st in ("HC", "MCI", "AD"):
    row = " | ".join(
        f"{k}: KS={v['fcd_ks']:.3f}±{v['fcd_ks_std']:.3f} (r={v['fc_r']:.2f})"
        for k, v in fit_res["ablation"][st].items()
    )
    print(f"  {st:3s} -> {row}")
fig = p23.plot_main_figure(data, targets, sweep_res, fit_res)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# The reference figure on the left is the published **Figure 2** of Patow et al. (2023), *Alzheimer's Research & Therapy* 15:210 (open-access CC-BY 4.0; reproduced with attribution for comparison only), paired alongside our TVB `SupHopf` + Vulkan reproduction on the right.

# %%
fig_comp = p23.plot_paired_comparison(repro_fig=fig)
plt.show()
