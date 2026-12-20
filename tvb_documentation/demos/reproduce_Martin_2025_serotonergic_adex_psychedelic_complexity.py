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
# # Reproducing Martin, Cofré & Destexhe (2025) — 5-HT2A Receptors & Psychedelic Brain Complexity
#
# **Citation**:
# > Martin, H. M., Cofré, R., & Destexhe, A. (2025).
# > *Simulated 5-HT2A receptor activation accounts for the high complexity of brain activity during psychedelic states.*
# > **bioRxiv** (2025). DOI: [10.1101/2025.10.20.683366](https://doi.org/10.1101/2025.10.20.683366).
#
# **Reference repository**:
# [`Computational-NeuroPSI/simulated_serotonergic_receptors_tvb`](https://github.com/Computational-NeuroPSI/simulated_serotonergic_receptors_tvb)
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper | This TVB Reproduction |
# |---|---|---|
# | **Neural mass model** | Second-order AdEx mean-field (Zerlaut et al. 2018; Goldman et al. 2023) | Stock `models.ZerlautAdaptationSecondOrder` (native separate `g_L_e` / `g_L_i`) |
# | **Connectome** | DK68 (`connectivity_68_QL20120814.zip`) & Lausanne-463 | Exact DK68 connectome from authors' repo |
# | **5-HT2A receptor map** | Beliveau et al. (2017) PET map reordered to DK68 | Exact `5HT2a_reordered.txt` from authors' repo |
# | **Modulation mechanism** | Reduced $K^+$ leak conductance $g_K \Rightarrow$ lowered $g_{L,e}, g_{L,i}$, depolarized $E_{L,e}, E_{L,i}$ | Exact dual E/I conductance conversion (`apply_5ht2a_dual_modulation`, 3:1 $\Delta E_{L,e}:\Delta E_{L,i}$ ratio) |
# | **Forward model** | Source firing rates / cortical projections | Stock `monitors.EEG.from_region_gain` (32-ch radial-dipole spherical leadfield proxy) |
# | **Parameter sweep** | Multi-seed CPU multiprocessing | 4-way coupled 2D sweep (`("ctx.E_L_e", "ctx.g_L_e", "ctx.E_L_i", "ctx.g_L_i")` on `vulkan:0` fast-math `ZJet2F` vs. `cpu-openmp`) |
# | **Complexity metrics** | Spontaneous `LZc` & evoked `PCI` (Casali et al. 2013) | Spontaneous `LZc`, spectral entropy, and SVD+SNR `PCIst` (Comolatti et al. 2019) |
#
# > **Transparency & model notes**:
# > - Because the bioRxiv PDF URL returned `HTTP 429` during automated retrieval, the paired reference panel uses the authors' published notebook output figure from `5HT2a_asynch_single_parameter.ipynb` (note the authors' x-axis label quirk: it reads `Time (ms)` across `4.0–5.0`, corresponding to seconds).
# > - Stock `models.ZerlautAdaptationSecondOrder` now exposes separate `g_L_e` and `g_L_i` leak conductance parameters (default `0.0` falls back to shared `g_L` for backward compatibility), matching the authors' dual E/I 5-HT2A K+ leak blockade (`5HT2A_heterogeneity_study.ipynb`, 3:1 $\Delta E_{L,e}:\Delta E_{L,i}$ ratio).
# > - All conditions run `5` distinct `noise_seed` values for `4000 ms` (`dt = 0.25 ms`), using `t = 1000–2400 ms` for spontaneous metrics and a localized pulse at `t = 2400 ms` (`0.002 kHz`) for Comolatti `PCIst`.
#
# ## Biophysical Mechanism
#
# Serotonin 5-HT2A receptor activation closes leak potassium channels, lowering $g_K$ while holding sodium leak conductance $g_{Na}$ fixed:
# $$g_L = g_K + g_{Na}, \qquad E_L = \frac{g_K E_K + g_{Na} E_{Na}}{g_K + g_{Na}}.$$

# %%
import pathlib
import matplotlib.pyplot as plt
from paper_reproductions import martin_cofre2025 as m25

dataset = m25.load_martin2025_dataset()
print(
    f"Source: {dataset['source']} | DK68={dataset['weights'].shape} | "
    f"Leadfield={dataset['leadfield'].shape} | "
    f"5-HT2A range=[{dataset['receptors']['5HT2a'].min():.2f}, {dataset['receptors']['5HT2a'].max():.2f}]"
)

# %% [markdown]
# ## 1. Coupled 2D Parameter Sweep (`b_e` × `(E_L_e, g_L_e, E_L_i, g_L_i)`)
#
# We sweep excitatory spike-frequency adaptation `b_e` (`[5, 20, 40, 60] pA`, rendered with true spacing via `pcolormesh`) against co-varied dual E/I `(E_L_e, g_L_e, E_L_i, g_L_i)` (12 K+ leak levels derived from `apply_5ht2a_dual_modulation`, 48 whole-brain DK68 runs × `2000 ms` at `dt = 0.5 ms`) using `backend.sweep(..., params={("ctx.E_L_e", "ctx.g_L_e", "ctx.E_L_i", "ctx.g_L_i"): paired_4d, "ctx.b_e": b_vals}, grid=True)` on `vulkan:0` (with fast-math `f32` `ZJet2F` analytical jets) and report an honest wall-time comparison against `cpu-openmp`.

# %%
sweep_res = m25.run_vulkan_state_sweep(dataset)
print(
    f"Sweep ({sweep_res['n_runs']} runs x {sweep_res['duration_ms']:.0f} ms) | "
    f"device={sweep_res['device_used']} | grid_shape={sweep_res['grid_shape']} | "
    f"vulkan={sweep_res['t_vulkan']:.3f}s | cpu-openmp={sweep_res['t_cpu']:.3f}s | "
    f"had_non_finite={sweep_res['had_non_finite']}"
)

# %% [markdown]
# ## 2. Spontaneous EEG Complexity (`LZc`, Spectral Entropy) & Evoked `PCIst`
#
# We simulate all five conditions (`5` distinct C++ `noise_seed`s × `4000 ms` at `dt = 0.25 ms`) with stock `monitors.EEG.from_region_gain` (32-channel spherical radial-dipole leadfield, average-referenced). Spontaneous `LZc` and spectral entropy are computed on the strictly pre-stimulus window (`1000–2400 ms`), and Comolatti et al. (2019) `PCIst` uses baseline `1400–2400 ms` and post-stimulus `2400–3200 ms` after a `0.002 kHz` (`2 Hz`) pulse to node 14.

# %%
comp_res = m25.run_state_and_receptor_comparison(dataset)
for name, info in comp_res["conditions"].items():
    print(
        f"  {name:12s}: FR={info['mean_fr']:.2f}±{info['fr_sd']:.2f} Hz | "
        f"LZc={info['lzc']:.3f}±{info['lzc_sd']:.3f} | "
        f"H_spec={info['entropy']:.3f}±{info['ent_sd']:.3f} | "
        f"PCIst={info['pcist']:.2f}±{info['pcist_sd']:.2f}"
    )

fig = m25.plot_martin2025_main(sweep_res, comp_res)
plt.show()

# %% [markdown]
# ## 3. Comparison with Reference Repository Figure
#
# Below we pair the authors' published baseline vs. reduced $K^+$ leak conductance firing-rate trace from `Computational-NeuroPSI/simulated_serotonergic_receptors_tvb` (`5HT2a_asynch_single_parameter.ipynb`, top — note the authors' x-axis label reads `Time (ms)` across `4.0–5.0`, representing seconds) with our TVB DK68 `ZerlautAdaptationSecondOrder` reproduction (bottom) via `compose_paired_figure`.

# %%
ref_path = pathlib.Path("figures/Martin_2025_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Martin_2025_ref_fig.jpg")
fig_cmp = m25.plot_martin2025_paired_comparison(comp_res, ref_path)
plt.show()

# %% [markdown]
# ## 4. Takeaways
#
# - **Adaptation vs. depolarization**: Raising adaptation `b_e` pushes DK68 `ZerlautAdaptationSecondOrder` into lower-rate, lower-complexity **Slow-wave** dynamics (`1.14 Hz`, `LZc = 1.332`), while exact dual E/I 5-HT2A $K^+$ leak blockade (`g_L_e`/`g_L_i`, $\Delta E_{L,e} = 1.8\text{ mV}, \Delta E_{L,i} = 0.6\text{ mV}$) raises mean firing rate from `4.22 Hz` (**Wake**) to `6.16 Hz` (**5-HT2A**) and elevates spontaneous EEG `LZc` (`1.488 → 1.551`) and spectral entropy (`0.678 → 0.709`).
# - **Evoked `PCIst` ordering**: Read directly from Panel D — under the dual E/I stock model and single-trial `0.002 kHz` pulse, **Wake** (`12.91 ± 5.47`) and **5-HT2A** (`11.14 ± 4.83`) both exceed **Slow-wave** (`8.26 ± 3.43`), with high single-trial variance; we report the exact observed ordering rather than assuming monotonic elevation.
# - **Coupled 4-way sweep & `ZJet2F` GPU speedup**: `backend.sweep` natively couples `("ctx.E_L_e", "ctx.g_L_e", "ctx.E_L_i", "ctx.g_L_i")` with exact `grid_shape=(4, 12)`. With the fast-math `f32` `ZJet2F` analytical jet shader, even this modest 48-run × 2 s DK68 grid finishes on RTX 4090 `vulkan:0` in **`0.289 s`** vs **`5.340 s`** on `cpu-openmp` (**`18.5×`** speedup).
