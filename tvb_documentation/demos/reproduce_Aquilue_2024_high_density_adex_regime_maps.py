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
# # Reproducing Aquilué-Llorens, Goldman & Destexhe (2024): High-Density AdEx State Maps
#
# **Paper**: Aquilué-Llorens, D., Goldman, J. S., & Destexhe, A. (2024).
# *High-Density Exploration of Activity States in a Multi-Area Brain Model.*
# **Neuroinformatics**, 22(1), 75–87.
# DOI: [10.1007/s12021-023-09647-1](https://doi.org/10.1007/s12021-023-09647-1) (CC-BY 4.0).
# **Companion Repository**: [davidaquilue/TVBAdEx_ParSweep](https://github.com/davidaquilue/TVBAdEx_ParSweep).
#
# ## Governing Equations & Key Parameters (`models.ZerlautAdaptationSecondOrder`)
# Each region tracks excitatory/inhibitory firing rates $(\nu_e, \nu_i)$, rate covariances $(C_{ee}, C_{ei}, C_{ii})$,
# spike-frequency adaptation $(W_e, W_i)$, and Ornstein–Uhlenbeck noise:
#
# $$T\dot{\nu}_\mu = (\mathcal{F}_\mu - \nu_\mu) + \frac{1}{2}c_{\lambda\eta}\frac{\partial^2\mathcal{F}_\mu}{\partial\nu_\lambda\partial\nu_\eta}, \qquad
# \dot{W}_e = -\frac{W_e}{\tau_{w,e}} + b_e \nu_e$$
#
# Fixed baseline parameters: $E_{L,e} = -63\;\text{mV}$, $E_{L,i} = -65\;\text{mV}$, $T = 20\;\text{ms}$,
# $\tau_{w,e} = 500\;\text{ms}$, $K_{\text{ext},e} = 400$, $\tau_{\text{OU}} = 5\;\text{ms}$.
# In the $(\nu_{\text{ext}}, b_e)$ slice, `external_input_ex_ex` and `external_input_in_ex` are swept **together**
# via TVB's coupled sweep-axis API (`params={("model.external_input_ex_ex", "model.external_input_in_ex"): nu_vals, ...}`).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Aquilué-Llorens et al. (2024) | This TVB Demo |
# |---|---|---|
# | Compute backend | JUSUF HPC cluster (MPI + Python) | **Single RTX 4090 via TVB Vulkan (`device="vulkan:0"`)** |
# | Model | TVB-AdEx 2nd-order (`Zerlaut`) | Native `models.ZerlautAdaptationSecondOrder` |
# | Swept grids | 5D hypercube (`S, b_e, T, E_L,e, E_L,i`) | Two **32×32 = 1,024-point** 2D slices: `(b_e, G)` and coupled `(ν_ext, b_e)` (`sim_len = 2.5 s`, `dt = 0.5 ms`) |
# | Features & regimes | Post-processed firing rate mean/SD/Up duration | Online GPU `SweepResult.grid_view("mean" / "std")` + regime map |
# | Reference figure | Neuroinformatics Fig. 3 (CC-BY 4.0) | Paired comparison with `Aquilue_2024_ref_fig.jpg` (axes differ from Fig. 3) |

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import aquilue2024 as a24

grids = a24.run_high_density_vulkan_grids(n_axis=32, sim_len_ms=2_500.0, burn_in_ms=500.0)
for key, label in [("bg", "(b_e, G)"), ("nb", "(nu_ext, b_e)")]:
    info = grids[key]
    counts = {a24.REGIME_NAMES[i]: int((info["regime"] == i).sum()) for i in range(4)}
    print(
        f"Grid {label}: {grids['n_points_each']} pts on {grids['device_used']} in {info['elapsed_s']:.2f} s "
        f"({grids['n_points_each'] / info['elapsed_s']:.1f} pts/s) | regimes={counts}"
    )

# %% [markdown]
# ## 1. Representative Regime Traces & RTX 4090 Vulkan vs. CPU OpenMP Benchmark

# %%
traces = a24.run_representative_traces()
bench = a24.run_vulkan_vs_cpu_benchmark()
for n, vk, cp, sp in zip(bench["sizes"], bench["vk_s"], bench["cpu_s"], bench["speedup"]):
    print(f"  N={n:3d} pts | Vulkan={vk:5.2f} s ({n/vk:5.1f} pts/s) | CPU OpenMP={cp:5.2f} s ({n/cp:5.1f} pts/s) | speedup={sp:.2f}×")

fig1 = a24.plot_high_density_maps(grids, traces, bench)
plt.show()

# %% [markdown]
# ## 2. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 3 of Aquilué-Llorens, Goldman & Destexhe (2024)
# (Neuroinformatics, CC-BY 4.0) directly above our high-density RTX 4090 Vulkan `(b_e, G)` and
# coupled $(\nu_{\text{ext}}, b_e)$ state maps. Note that the published Fig. 3 plots different slice axes
# (coupling `S` and `b_e` across `T`, `E_L,e`, `E_L,i`), so the comparison is qualitative across regime structure.

# %%
_ref = pathlib.Path("figures/Aquilue_2024_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Aquilue_2024_ref_fig.jpg")
fig_cmp = a24.plot_paired_comparison(_ref, grids)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Single-GPU high-density exploration**: TVB's `sweep(..., grid=True, device="vulkan:0")` with coupled
#   sweep axes evaluates **2,048** coupled 68-region `ZerlautAdaptationSecondOrder` simulations (`2.5 s` each,
#   `dt = 0.5 ms`, `retain_traces=False, features=("mean", "std")`) on one RTX 4090 in **116.7 s**,
#   returning online GPU `grid_view("mean"/"std")` directly.
# - **Balanced E/I external drive eliminates artifacts**: Sweeping `external_input_ex_ex` and
#   `external_input_in_ex` together removes the previous unbalanced yellow-bar artifact and reveals a smooth
#   `(ν_ext, b_e)` boundary separating `AI (Wake)` (`37/1024` pts in `(b_e, G)`, `56/1024` pts in `(ν_ext, b_e)`)
#   from `Up-Down (SWS)` (`987/1024` and `968/1024` pts; `0` pts met the strict global-mean `Quiescent`/`Locked`
#   thresholds, though individual regions exhibit sparse bursting at low drive and hub locking at high `G`/`ν_ext`).
# - **Fair warmed-up GPU vs. CPU crossover**: With identical `warmup=True` and `grid_view("mean")` calls,
#   CPU OpenMP leads at `N = 16, 64, 256` (`0.34×`, `0.27×`, `0.63×`), while RTX 4090 Vulkan pulls ahead at
#   **`N = 1024`** (**`174.7` vs `88.8 pts/s`, `1.97×` speedup**), even though `model_011_Zerlaut2.wgsl` runs
#   software-emulated double-double `fp64` `ZJet2` `erfc`.
