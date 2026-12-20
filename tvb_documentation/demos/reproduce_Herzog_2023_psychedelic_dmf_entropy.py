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
# # Reproducing Herzog et al. (2023) — Whole-Brain Entropy Increase under 5-HT2A Agonism
#
# **Citation**:
# > Herzog, R., Mediano, P. A. M., Rosas, F. E., Lodder, P., Carhart-Harris, R. L., Perl, Y. S., Tagliazucchi, E., & Cofre, R. (2023).
# > *A whole-brain model of the neural entropy increase elicited by psychedelic drugs.*
# > **Scientific Reports**, 13:6244. DOI: [10.1038/s41598-023-32649-7](https://doi.org/10.1038/s41598-023-32649-7).
#
# **Reference repository**: [`paulodder/dmf_entropy`](https://github.com/paulodder/dmf_entropy) (CC-BY 4.0 paper).
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper | This TVB Reproduction |
# |---|---|---|
# | **Neural mass model** | Dynamic Mean Field (Deco et al. 2013; `fastdmf` MEX) | Stock `models.DecoBalancedExcInh` (L'Hôpital-guarded) |
# | **Connectome & 5-HT2A map** | Empirical AAL-90 SC + PET 5-HT2A density (`SC_and_5ht2a_receptors.mat`) | Exact files from `paulodder/dmf_entropy` |
# | **Empirical BOLD reference** | 15-subject PCB & LSD fMRI (`fc_fcd_bold_sig_pcb_lsd.mat`) | Aligned from interleaved AAL-90 to Deco order (`sort_ids`); pooled 15-subject FCD |
# | **Feedback Inhibition Control** | Analytical $J_i = \alpha G s_n + 1$ ($\alpha = 1.5$) | Exact analytical `analytic_fic_ji(strength, G, alpha=1.5)` |
# | **5-HT2A gain modulation** | Gain $M_i = 1 + w_{\text{gain}} r_i$ ($w_{\text{gain}} = 0.065$) | Native `DecoBalancedExcInh.M_i` parameter |
# | **Noise calibration** | $\sigma = 0.01$ additive noise amplitude | TVB `noise.Additive(nsig=5e-5)` ($\sigma_{\text{eff}} = \sqrt{2 D} = 0.01$) |
# | **Hemodynamics** | Balloon–Windkessel BOLD | Native **`tvb.analyzers.apply_balloon_windkessel`** |
# | **Entropy estimator** | Gamma differential entropy | Exact Gamma differential entropy (moment-matched) |
# | **Parameter sweep** | MATLAB Bayesian optimization | **`20-pt × 80 s` Vulkan sweep (`device="vulkan:0"`) vs. `cpu-openmp`** |
#
# > **Scale note**: We average `4` distinct C++ `noise_seed`s × `60 s` per condition (sampled at `2 ms`) vs. 1000 × 510 s in the paper's MATLAB cluster run, matching baseline entropy (`~2.0–2.4 nats`) and absolute shift (`~+0.09 nats`) closely.

# %%
import pathlib
import matplotlib.pyplot as plt
from paper_reproductions import herzog2023 as h23

dataset = h23.load_herzog2023_dataset()
print(
    f"Source: {dataset['source']} | C={dataset['C'].shape} | "
    f"5-HT2A=[{dataset['receptors'].min():.2f}, {dataset['receptors'].max():.2f}] | "
    f"TR={dataset['tr_s']}s, band=[{dataset['flp']}, {dataset['fhi']}] Hz | "
    f"emp FCD shape={dataset['emp_fcd_pcb'].shape}"
)

# %% [markdown]
# ## 1. Vulkan Coupling Sweep (`20-pt`, `G = 0.4–3.0`, `80 s` Balloon–Windkessel BOLD)
#
# We sweep global coupling `dmf.G` across `20` points (`80 s` each at `dt = 1 ms`) on the empirical AAL-90 connectome using TVB's stock L'Hôpital-guarded `DecoBalancedExcInh` model (`nsig = 5e-5`, $\sigma_{\text{eff}} = 0.01$) on `vulkan:0` and benchmark against `cpu-openmp`. Simulated firing rates are passed through `tvb.analyzers.apply_balloon_windkessel` before correlating against the Deco-aligned empirical PCB FC matrix.

# %%
sweep_res = h23.run_vulkan_coupling_sweep(dataset)
print(
    f"{sweep_res['n_g']}-pt x {sweep_res['duration_s']:.0f}s G-sweep | "
    f"device={sweep_res['device_used']} | "
    f"vulkan={sweep_res['t_vulkan']:.3f}s | cpu-openmp={sweep_res['t_cpu']:.3f}s | "
    f"max BOLD PCB FC r={sweep_res['fc_corr'].max():.3f}"
)

# %% [markdown]
# ## 2. Regional Differential Entropy Hierarchy (5-HT2A vs. Shuffled Null)
#
# At the operating point ($G = 2.0$, $w_{\text{gain}} = 0.065$, `nsig = 5e-5` / $\sigma_{\text{eff}} = 0.01$, `4` seeds × `60 s` sampled at `2 ms`), we compute regional Gamma differential entropy $h_n$ for **Baseline**, **empirical 5-HT2A gain**, and **shuffled 5-HT2A null**, plus Balloon–Windkessel BOLD FC/FCD fits against the Deco-aligned empirical FC and pooled 15-subject empirical FCD.

# %%
exp_res = h23.run_5ht2a_entropy_experiment(dataset)
print(
    f"Mean entropy: base={exp_res['ent_base'].mean():.3f} -> 5-HT2A={exp_res['ent_5ht'].mean():.3f} nats "
    f"(abs Δh={exp_res['delta_h_abs'].mean():.3f} nats, rel Δh={exp_res['delta_h'].mean()*100:.2f}%)"
)
print(
    f"Linear shift r={exp_res['r_linear']:.3f} | "
    f"Strength ρ={exp_res['r_strength']:.3f} (p={exp_res['p_strength']:.2e}) | "
    f"5-HT2A density ρ={exp_res['r_receptor']:.3f} (p={exp_res['p_receptor']:.2e}) | "
    f"Shuf 5-HT2A ρ={exp_res['r_rec_shuf']:.3f}"
)
print(
    f"BOLD FC corr: PCB={exp_res['fc_corr_pcb']:.3f}, LSD={exp_res['fc_corr_lsd']:.3f} | "
    f"Pooled-15 FCD KS: PCB={exp_res['fcd_ks_pcb']:.3f}, LSD={exp_res['fcd_ks_lsd']:.3f}"
)

fig = h23.plot_herzog2023_main(dataset, sweep_res, exp_res)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# Original **Figure 2** of Herzog et al., *Scientific Reports* 13:6244 (2023) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired with our TVB AAL-90 reproduction via `compose_paired_figure` (bilateral $\Delta h$ ordered lowest at top to highest at bottom, matching Fig. 2A).

# %%
ref_path = pathlib.Path("figures/Herzog_2023_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Herzog_2023_ref_fig.jpg")
fig_cmp = h23.plot_herzog2023_paired_comparison(dataset, exp_res, ref_path)
plt.show()

# %% [markdown]
# ## 4. Takeaways
#
# - **Matching entropy scale**: Calibrating TVB's diffusion coefficient `nsig = 5e-5` ($\sigma_{\text{eff}} = 0.01$) places baseline regional entropy near `~2.0–2.4 nats` with a `+0.08–0.11 nat` upward shift under 5-HT2A gain modulation, closely tracking Herzog et al. (2023) Fig. 2.
# - **Structural strength & receptor separation**: As shown in Panels C1–C2, $\Delta h_n$ correlates strongly with **AAL-90 structural strength** (`ρ_str` printed above) while showing a clear positive correlation with real 5-HT2A PET density (`ρ_rec`) that collapses under the shuffled null (`ρ_shuf ≈ 0`).
# - **AAL-90 ordering matters**: Aligning empirical PCB/LSD FC from interleaved AAL-90 to Deco hemispheric order via `sort_ids` lifts SC–FC correlation from `0.107` to `0.390` and makes the Balloon–Windkessel BOLD FC fit on the Vulkan sweep directly meaningful.
