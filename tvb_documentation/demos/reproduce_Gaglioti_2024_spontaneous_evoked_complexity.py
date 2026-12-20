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
# # Reproducing Gaglioti et al. (2024) — Spontaneous `LZc` vs. Evoked `PCIst` Complexity
#
# **Citation**:
# > Gaglioti, G., Nieus, T. R., Massimini, M., & Sarasso, S. (2024).
# > *Investigating the impact of local manipulations on spontaneous and evoked brain complexity indices: A large-scale computational model.*
# > **Applied Sciences**, 14(2), 890.
# > DOI: [10.3390/app14020890](https://doi.org/10.3390/app14020890) |
# > Code: [`gianlucagag/TVB-LB_complexity`](https://github.com/gianlucagag/TVB-LB_complexity) (CC-BY 4.0).
#
# ## Scientific Overview
# Brain complexity metrics distinguish conscious from unconscious states, yet how **localized cortical silencing** differentially impacts **spontaneous Lempel–Ziv complexity (`LZc`)** versus **evoked perturbational complexity (`PCIst`)** remains poorly understood. Using TVB's **`models.LarterBreakspear`** model on the 76-region **`connectivity_76.zip` (Dconn)** connectome with `HyperbolicTangent` coupling and `PulseTrain` local perturbations, Gaglioti et al. (2024) show that local silencing triggers widespread, site-dependent drops in perturbational complexity relative to spontaneous dynamics.
#
# ### Citations
# - Gaglioti, G., Nieus, T. R., Massimini, M., & Sarasso, S. (2024). *Investigating the impact of local manipulations on spontaneous and evoked brain complexity indices: A large-scale computational model.* **Applied Sciences** 14(2):890.
# - Casali, A. G., et al. (2013). *A theoretically based index of consciousness independent of sensory processing and behavior.* **Sci Transl Med** 5(198):198ra105.
# - Comolatti, R., et al. (2019). *A fast and general method to empirically estimate the complexity of brain responses to transcranial and intracranial stimulations.* **Brain Stimul** 12(5):1280–1289.
# - Larter, R., Speelman, B., & Worth, R. M. (1999). *A coupled ordinary differential equation lattice model for the simulation of epileptic seizures.* **Chaos** 9(3):795–804.
# - Breakspear, M., Terry, J. R., & Friston, K. J. (2003). *Modulation of excitatory synaptic coupling facilitates synchronization and complex dynamics in a biophysical model of neuronal dynamics.* **Network** 14(4):703–732.
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Gaglioti et al. (2024) | This TVB Demo |
# |---|---|---|
# | Connectomes | 76-node `Dconn` + 998-node `Hconn` | Exact 76-node `Dconn` (`connectivity_76.zip`) |
# | Neural mass model | TVB `models.LarterBreakspear` (`LB_DconnParams`) | Exact same `models.LarterBreakspear` parameters + `HyperbolicTangent` |
# | Perturbation | `PulseTrain` on 12 cortical sites × 21 local conditions | `PulseTrain` on 6 cortical sites × 7 conditions (`gk_manip=3.8, k=3`, `4` matched-seed trials) |
# | Parameter sweep | CPU simulations | RTX 4090 Vulkan 2D `(a, gK)` grid sweep (`144` runs, `device="vulkan:0"`) |
# | Complexity metrics | Spontaneous `LZc` + evoked `PCI` (LZ76) | Spontaneous `LZc` (LZ76) + SVD/SNR state-transition `PCIst` (Comolatti et al., 2019) |

# %%
import matplotlib.pyplot as plt
from paper_reproductions import gaglioti2024 as g24

data = g24.load_dconn_connectome()
print(f"Loaded Dconn: N={data['n_regions']} regions | Stim sites={data['stim_names']}")

# %% [markdown]
# ## 1. RTX 4090 Vulkan 2D Grid Sweep — Coupling Gain $a$ vs. Local $g_K$
#
# We sweep `12 × 12 = 144` `LarterBreakspear` whole-brain simulations (`1.6 s` each, `8,000` steps at `dt = 0.2 ms`) across global `HyperbolicTangent` coupling `a ∈ [0.05, 0.85]` and potassium conductance `gK ∈ [1.6, 3.6]` on **`vulkan:0`**, benchmarked against **`cpu-openmp`**.

# %%
sweep_res = g24.run_vulkan_lb_sweep(data)
speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps): "
    f"device_used={sweep_res['device_used']} ({sweep_res['gpu_s']:.3f} s) vs "
    f"CPU OpenMP ({sweep_res['cpu_s']:.3f} s) -> {speedup:.1f}× speedup"
)
print(
    f"Spontaneous LZc range: [{sweep_res['lzc_map'].min():.3f}, {sweep_res['lzc_map'].max():.3f}] | "
    f"MFR range: [{sweep_res['mfr_map'].min():.3f}, {sweep_res['mfr_map'].max():.3f}]"
)

# %% [markdown]
# ## 2. Spontaneous `LZc` vs. Evoked `PCIst` Under Local Conductance Silencing
#
# Each local manipulation increases `gK` from `2.5` to `3.8` across a target region and its `3` closest Euclidean neighbors (`k=3`). Using **matched seeds across conditions** (`seed = 100 + trial`, `4` trials per `(site, cond)`), we compare spontaneous `LZc` against the 6 × 7 trial-averaged evoked **Comolatti (2019) `PCIst`** matrix (`compute_pcist_comolatti`).

# %%
study = g24.run_local_manipulation_study(data, n_trials=4, gk_manip=3.8, k_patch=3)
print(
    f"Control LZc={study['lzc_vals'][0]:.3f}±{study['lzc_stds'][0]:.3f}, "
    f"silenced mean={study['lzc_vals'][1:].mean():.3f}"
)
print(
    f"Control PCIst mean={study['pci_mat'][:, 0].mean():.1f}, "
    f"silenced mean={study['pci_mat'][:, 1:].mean():.1f}"
)
fig = g24.plot_main_figure(sweep_res, study)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figures
#
# The top row shows the authors' original `LZc` and `PCI` plots from [`gianlucagag/TVB-LB_complexity/figures.ipynb`](https://github.com/gianlucagag/TVB-LB_complexity) (Gaglioti et al., 2024, *Applied Sciences* 14(2):890, CC-BY 4.0) directly above our TVB `LarterBreakspear` + RTX 4090 Vulkan reproduction.

# %%
fig_comp = g24.plot_paired_comparison(repro_fig=fig)
plt.show()
