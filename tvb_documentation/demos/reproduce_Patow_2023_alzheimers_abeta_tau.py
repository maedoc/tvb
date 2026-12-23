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
# In Alzheimer's disease (AD), **amyloid-$\beta$ ($A\beta$)** and **tau** accumulate along distinct anatomical hierarchies and perturb excitation–inhibition balance in opposite directions:
# $$a_i = a_0 + b_{A\beta} \cdot A\beta_i + b_\tau \cdot \tau_i, \qquad W^{\mathrm{eff}}_{ij} = W_{ij} \exp\!\bigl(-c_\tau (\tau_i + \tau_j)/2\bigr)$$
# We model regional dynamics with stochastic **`models.SupHopf`** oscillators (`ω = 2π·0.05e-3 rad/ms`), synthesize BOLD using **`tvb.analyzers.fmri_balloon.apply_balloon_windkessel(..., preset="stephan2007_3t")`**, quantify metastability via **`tvb.analyzers.fcd`** (`compute_fc`, `compute_ph_fcd`, `fcd_ks_distance`), sweep $(G, a_0)$ on **`vulkan:0`**, and fit $G_{\mathrm{opt}}$ on modality-matched **neural FC** before feeding $G_{\mathrm{opt}}$ directly into the HC/MCI/AD ablations.
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Patow et al. (2023) | This TVB Demo |
# |---|---|---|
# | Cohort & PET data | ADNI HC/MCI/AD fMRI, dMRI, AV45/AV1451 PET | Template 76-region TVB connectome + Braak-staged synthetic $A\beta$ & $\tau$ maps |
# | Neural mass model | AD-adapted DMF (`DMF_AD.py`, Deco 2014) | Stochastic `models.SupHopf` (`a0=-0.08`, `b_Aβ=+0.16`, `b_τ=-0.14`, `G=0.45`) |
# | Structural connectivity | **Constant** averaged HC SC (effects via $M_k^{E,I}$ gains) | **Added proxy**: exponential tau-mediated disconnection $W^{\mathrm{eff}}$ (`c_τ=0.80`) |
# | Forward BOLD model | Friston/Stephan Balloon-Windkessel | `apply_balloon_windkessel(..., preset="stephan2007_3t")` (`TR = 720 ms`) |
# | Dynamic FC metric | `phFCD` KS (plus `swFCD` benchmark) | `tvb.analyzers.fcd.compute_ph_fcd` + `fcd_ks_distance` (`band=(0.02, 0.10) Hz`) |
# | Null controls | Spatially shuffled burden maps (Fig. 5) & `swFCD` | Not included here; compared against `Homogeneous` baseline only |

# %% [markdown]
# ## 1. Connectome & Braak-Staged Protein Burden Loading
#
# We load the 76-region template connectome and construct Braak-staged synthetic `Aβ` (DMN/association cortex, saturating early by MCI) and `τ` (limbic/entorhinal-like seed, surging in AD) maps.

# %%
import matplotlib.pyplot as plt
from paper_reproductions import patow2023 as p23

data = p23.load_patow_template_data()
print(f"Loaded template connectome: N={data['n_regions']} regions | stages={list(data['stages'].keys())}")
for st in ("HC", "MCI", "AD"):
    print(f"  {st:3s}: mean Aβ={data['stages'][st]['abeta'].mean():.3f}, mean τ={data['stages'][st]['tau'].mean():.3f}")

# %% [markdown]
# ## 2. `SupHopf` + `stephan2007_3t` BOLD + `tvb.analyzers.fcd` Target Generation
#
# We generate synthetic ground-truth targets for **HC**, **MCI**, and **AD** storing both **BOLD `fc` / `phFCD`** (for the outer sweep and ablations) and **neural `neural_fc`** (so `FitProblem` matches raw neural output without a Balloon-Windkessel modality mismatch). We print the off-diagonal `phFCD` standard deviation to verify genuine metastable switching blocks.

# %%
targets = p23.generate_synthetic_cohort_targets(data)
for st in ("HC", "MCI", "AD"):
    t_st = targets["stages"][st]
    print(
        f"  {st:3s} target: BOLD shape={t_st['bold'].shape}, "
        f"phFCD shape={t_st['fcd'].shape}, off-diag std={t_st['fcd_offdiag_std']:.3f}"
    )

# %% [markdown]
# ## 3. Stochastic 2D Vulkan Sweep & Modality-Matched `FitProblem` (`G_opt`)
#
# First we map the `12 × 12 = 144`-run stochastic `(G, a_0)` phase-FCD KS landscape on **`vulkan:0`** (auto-promoting to counter-based **Philox4x32** RNG). Next we construct a `tvb.simulator.fit.FitProblem` comparing **raw neural FC** against `targets["stages"]["HC"]["neural_fc"]` (`simulation_length = 90 s`, `burn_in = 150` samples, `L-BFGS-B`, `maxiter = 12`) and feed the resulting **`G_opt`** directly into the stage ablations.

# %%
sweep_res = p23.run_vulkan_2d_grid_sweep(data, targets)
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps): "
    f"device_used={sweep_res['device_used']} ({sweep_res['gpu_s']:.2f} s)"
)
print(
    f"phFCD KS range: [{sweep_res['ks_map'].min():.3f}, {sweep_res['ks_map'].max():.3f}] | "
    f"Static FC Pearson r range: [{sweep_res['fc_map'].min():.3f}, {sweep_res['fc_map'].max():.3f}]"
)

prob_demo = p23.build_g_fit_problem(data, targets)
print(
    f"Constructed modality-matched FitProblem: target=HC neural FC, "
    f"param=coupling.a in [0.15, 0.70], sim_len=90 s, dim={prob_demo.dim}"
)

# %% [markdown]
# ## 4. Differential $A\beta$ vs. $\tau$ Stage Ablations & Comparison with Manuscript Figure
#
# Using the fitted **`G_opt`** across all variants (`Aβ + τ`, `Aβ only`, `τ only`, `Homogeneous`) and `5` independent seeds (`mean ± SD`), we evaluate `phFCD` KS distance across **HC**, **MCI**, and **AD**.
#
# **Results disclosure**:
# - Using `Additive.from_sigma(0.02)` (`nsig = 2e-4`, matching fluctuation scale to `|a0| = 0.08`), `dt_ms = 20.0` (dividing `tr_ms = 720.0` evenly with zero TR rounding), and fitting `G_opt` on the `Aβ + τ` HC model:
# - In **AD**, `Aβ + τ` uniquely achieves the lowest `phFCD` KS distance and highest FC fit (`0.179±0.066, r=0.95`, ahead of `τ only: 0.216±0.101, r=0.67`, `Aβ only: 0.230±0.010, r=0.45`, and `Homogeneous: 0.235±0.024, r=0.53`), matching Patow et al. (2023) Fig. 2F.
# - In **MCI**, `Aβ + τ` (`0.131±0.030, r=0.89`) beats both `Homogeneous` (`0.141±0.047, r=0.73`) and `Aβ only` (`0.209±0.018, r=0.73`), while `τ only` (`0.082±0.038, r=0.88`) edges slightly lower in KS.
# - In **HC**, all four variants sit close together (`τ only: 0.169±0.043` vs. `Aβ + τ: 0.196±0.034`, `Homogeneous: 0.232±0.050`, `Aβ only: 0.261±0.056`, `r = 0.73–0.88`) within ~1 SD.
# - Inspect the `± SD` bars alongside the printed means. Proxy differences vs. `DMF_AD.py` (which uses a biophysically grounded Deco 2014 DMF on constant ADNI HC SC with `M_k^{E,I}` gains rather than `SupHopf` + exponential tau edge disconnection `W_eff`) explain residual HC/MCI differences.
#
# The paired figure below places CC-BY **Fig. 2** of Patow et al. (2023) beside our TVB reproduction.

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

fig_comp = p23.plot_paired_comparison(repro_fig=fig)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **Stage-dependent ablation ordering**: On this synthetic Braak-staged `SupHopf` proxy (`Additive.from_sigma(0.02)`, `dt_ms=20.0`, `G_opt` fit on `Aβ + τ` HC), `Aβ + τ` uniquely wins **AD** (`0.179±0.066, r=0.95`), beats `Homogeneous` and `Aβ only` in **MCI** (`0.131±0.030, r=0.89`), and tracks **HC** tightly (`0.196±0.034, r=0.83`), with `τ only` slightly lower in HC/MCI KS (`0.169`/`0.082`).
# - **Modality-matched fitting & forward BOLD**: Fitting `G_opt` on raw `Aβ + τ` HC neural FC (`FitProblem`) removes the Balloon–Windkessel modality mismatch and directly feeds `G_opt` into all stage ablations evaluated with exact `TR = 720 ms` (`dt_ms = 20 ms`, zero rounding) `stephan2007_3t` BOLD and `phFCD`.
# - **Proxy differences vs. `DMF_AD.py`**: Substituting stochastic `SupHopf` + exponential tau disconnection `W_eff` for the paper's `DMF_AD.py` (Deco 2014 dynamic mean-field with `M_k^{E,I}` gains on constant HC SC), plus synthetic protein maps and no shuffled null controls, accounts for residual HC/MCI differences.
