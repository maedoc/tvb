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
#   augmented with the strongest rare empirical SC exceptions at Euclidean distance $d_{ij} > 40\;\text{mm}$.
# - **Specificity ablations**: distance-matched `Rewired_LR`, equal-count `Random_LR`, and `Short_only` ($d \le 40\;\text{mm}$).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Vohryzek et al. (2025) | This TVB Demo |
# |---|---|---|
# | Parcellation / SC | Glasser360 LH (`fsLR_32k`) + HCP DTI | Bundled bilateral TVB `connectivity_68.zip` (Euclidean distance) |
# | Target dynamics | Empirical HCP 3T resting & task fMRI ($N=255$) | Synthetic `SupHopf` ($\omega = 0.02\;\text{rad/ms}$) neural proxy (no BOLD) |
# | Ablations | Distance-matched rewired / random LR | Greedy distance-matched `Rewired_LR`, `Random_LR`, `Short_only` (3 seeds) |
# | Whole-brain sweep | Offline MATLAB/CPU | **RTX 4090 Vulkan (`device="vulkan:0"`)** `models.SupHopf` $(G, a)$ sweeps |
# | Wave dynamics | Eigenmode wave model | Seeded TVB C++ `ExprVm` (`DampedWaveModeExpr`) across all 6 priors |
# | Reference figure | PNAS PDF/image returned HTTP 403 | Omitted honestly (no WAF/challenge bypass) |

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import vohryzek2025 as v25

setup = v25.build_edr_and_lr_connectomes(lam_edr=0.12, lam_edr_lr=0.162, th_dis=40.0, lr_frac=0.04)
print(
    f"Built 68-region connectomes: EDR_cont (λ=0.12), EDR_bin, "
    f"EDR_LR (λ=0.162 + {setup['n_lr']} empirical LR edges, d > {setup['th_dis']:.0f} mm), "
    f"plus Rewired_LR, Random_LR, Short_only ablations."
)

# %% [markdown]
# ## 1. RTX 4090 Vulkan `SupHopf` Sweeps & Specificity Ablations
#
# We sweep `models.SupHopf` across global coupling `G` (`coupling.a`) and bifurcation parameter `a` (`model.a`)
# on `device="vulkan:0"`, then evaluate whole-brain FC, long-range exception FC ($d > 40\;\text{mm}$),
# FCD KS distance, Kuramoto metastability, and scale-dependent turbulent synchrony dispersion.

# %%
sweep_res = v25.run_vulkan_suphopf_sweeps(setup, n_seeds=3)
man_res = v25.run_wave_manifold_analysis(setup, sweep_res, n_seeds=3)

print(
    f"Vulkan sweep device={sweep_res['device_used']} | "
    f"{sweep_res['vulkan_points']} pts in {sweep_res['vulkan_total_s']:.2f} s "
    f"({sweep_res['vulkan_points'] / sweep_res['vulkan_total_s']:.1f} pts/s)"
)
for name, s in sweep_res["summary"].items():
    print(
        f"  {name:11s} | FC r={s['fc_r']:.3f}±{s['fc_r_sd']:.3f} | "
        f"LR-FC r={s['fc_lr_r']:.3f}±{s['fc_lr_r_sd']:.3f} | "
        f"FCD KS={s['fcd_ks']:.3f}±{s['fcd_ks_sd']:.3f} | "
        f"wave LR-FC={man_res['wave_fc_r'][name]:.3f}±{man_res['wave_fc_r_sd'][name]:.3f} | "
        f"metastab={s['metastability']:.3f} | turb={s['turb_mean']:.3f}"
    )

# %% [markdown]
# ## 2. Main Results: Fit Gain, Turbulent Hierarchy & Low-Dimensional Manifold

# %%
fig = v25.plot_vohryzek_results(setup, sweep_res, man_res)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Rare empirical long-range exceptions selectively boost LR-FC**: Augmenting local EDR ($\lambda = 0.162\;\text{mm}^{-1}$)
#   with the strongest empirical long-range edges ($d > 40\;\text{mm}$) lifts LR-FC correlation far above pure EDR
#   and both greedy distance-matched `Rewired_LR` and equal-count `Random_LR` ablations across 3 noise seeds.
# - **Why `Short_only` leads whole-brain FC while `EDR_LR` leads LR-FC**: `Short_only` retains exact local
#   empirical SC weights (unlike the isotropic exponential decay used in `EDR_LR`), so it achieves the highest
#   global FC fit even without long-range edges, whereas `EDR_LR` adds the specific long-range shortcuts needed
#   to capture LR-mediated FC and low-dimensional manifold compression.
# - **FCD KS nuance**: Because `Random_LR` adds dispersed long-range coupling across nodes, its global
#   correlation variance envelope can happen to match the target SC's FCD distribution closely (low KS distance)
#   even though its *spatial* FC/LR-FC pattern is near zero.
# - **Reference figure note**: The PNAS publisher PDF/image endpoint returned HTTP 403 to automated requests, so no
#   published figure crop is bundled here (no challenge/paywall bypass).
