# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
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
# # Reproducing Hofsähs et al. (2026) — TMS-Evoked Potentials & GABAergic Deficits in MDD
#
# **Citation**:
# > Hofsähs, T., Pille, M., Kern, L., Negi, A., Meier, J. M., & Ritter, P. (2026).
# > *The Virtual Brain links transcranial magnetic stimulation evoked potentials and inhibitory neurotransmitter changes in major depressive disorder.*
# > **Imaging Neuroscience**, 4, 2026. DOI: [10.1162/IMAG.a.1147](https://doi.org/10.1162/IMAG.a.1147).
#
# **Supporting references & open data**:
# - Reference code: [`virtual-twin/TMS_MDD`](https://github.com/virtual-twin/TMS_MDD)
# - Empirical 20-subject left-M1 TMS-EEG dataset: **Biabani, M., Fornito, A., Mutanen, T. P., Morrow, J., & Rogasch, N. C. (2019)**, *Brain Stimulation* 12(6):1537–1552 ([DOI: 10.26180/5c0c8bf85eb24](https://doi.org/10.26180/5c0c8bf85eb24)).
# - Connectome optimization framework & Schaefer-200 HCP-400 connectome / 62-channel leadfield: **Momi, D., Wang, Z., & Griffiths, J. D. (2023)**, *eLife* 12:e83232 ([`GriffithsLab/PyTepFit`](https://github.com/GriffithsLab/PyTepFit), MIT license).
# - Cortical column dynamics: **Jansen, B. H., & Rit, V. G. (1995)**, *Biological Cybernetics* 73(4):357–366.
#
# > **Data transparency note**: The Monash repository URL for raw `TEPs.mat` (`bridges.monash.edu`) sits behind an AWS WAF challenge. We therefore load the exact processed 20-subject, 62-channel, 120% RMT left-M1 TMS-EEG matrix (`only_high_trial.mat`, shape `(20, 62, 2000)` at `1 kHz`, pulse at sample `1000`) together with the HCP-400 Schaefer-200 SC, tract lengths, 62-channel EEG leadfield, and 5-parcel SimNIBS left-M1 stimulation weights directly from the upstream `GriffithsLab/PyTepFit` repository credited in `TMS_MDD/1_optimization.py`.
#
# ---
#
# ## Scientific Question: The GABA–TEP Paradox in Major Depressive Disorder
#
# In healthy controls, higher GABA concentration (MRS) and pharmacologically enhanced GABAergic inhibition amplify single-pulse TMS-evoked potential (TEP) peaks. Yet in **major depressive disorder (MDD)**, where cortical GABA is *reduced*, empirical TEP amplitudes — quantified by the **Global Mean Field Amplitude (GMFA)** — are paradoxically *elevated* to **~130% of healthy controls** (Voineskos et al., 2019; Dhami et al., 2020) and normalize with rTMS therapy.
#
# Hofsähs et al. (2026) resolve this paradox using individualized whole-brain **Jansen–Rit** digital twins in The Virtual Brain:
# 1. **Stage 1 — Personalization**: Optimize each subject's Schaefer-200 structural connectome ($M$) via gradient descent to reproduce empirical 62-channel left-M1 TEPs.
# 2. **Stage 2 — In-silico GABAergic deficits**: Sweep two distinct local inhibitory parameters from **$-50\%$ to $+50\%$ in $2\%$ steps** (51 values each):
#    - **Inhibitory synaptic decay rate $b$** (default `50 s⁻¹`, range `[25, 75] s⁻¹`): alters E/I **timing** $\to$ **U-shaped quadratic** GMFA relationship ($r = 0.99, p < 0.001$).
#    - **Number of inhibitory synapses $C_4$** (IIN $\to$ PC, default `33.75`, range `[16.875, 50.625]`): alters hyperpolarizing **strength** $\to$ **negative exponential** GMFA relationship ($r = 0.99, p < 0.001$).
#
# Here we implement Eqs. (4)–(12) as a custom **`ExprVm`** model (`JansenRitTMSMDDExpr`), assemble the delayed whole-brain circuit with **`mosaic`**, personalize SCs using **`tvb.simulator.fit.FitProblem`** (C++ reverse-mode adjoint BPTT), and execute all 51-point cohort sweeps plus the supplementary $C_3$ and 2D $(b, C_4)$ grid in seconds using **`backend.sweep(..., device="cpu-openmp")`**.
#
# ### Implementation & Modeling Notes
# - **Auxiliary state trick (`dv_psp/dt = y4 - y5`)**: TVB's `ExprVm` exposes state variables (not arbitrary algebraic combinations) as coupling variables (`cvar`). Adding `v_psp` integrated via `dv_psp/dt = y4 - y5` (initialized at `y1 - y2`) lets both long-range coupling and the global EEG leadfield read the pyramidal PSP directly inside C++ and reverse-mode adjoint differentiation.
# - **Unit conversion (`s⁻¹ → ms⁻¹`)**: Because TVB integrates in milliseconds, rate constants are scaled by `1e-3` (`a = 0.10 ms⁻¹ = 100 s⁻¹`, `b = 0.05 ms⁻¹ = 50 s⁻¹`), while plot axes display paper units (`s⁻¹`).
# - **Unpublished Eq. 11 & Table S1 defaults**: The paper states sigmoidal long-range coupling (Eq. 11) and references Table S1 parameters; here we use the repository defaults (`q_con = 0.068`, `g_cou = 0.095`, `speed = 2.5 m/s`, `stim_amp = 7.5`, `stim_tau = 10.0 ms`, `dt = 0.25 ms`).
# - **Virtual TMS E-field proxy**: Panel 1D shows a 1D parcel bar-chart proxy over the 5 left-M1 Schaefer-200 weights from `PyTepFit` rather than a 3D cortical surface mesh rendering.
# - **Forward-model scaling**: Stage 1 multiplies the leadfield by `STAGE1_EMPIRICAL_LF_GAIN = 7.5` (on top of `DEFAULT_LF_SCALE = 0.0005`) solely to match empirical `only_high_trial.mat` dipole amplitudes in `µV`. Stage-2 sweeps use `DEFAULT_LF_SCALE` with **extended pre-stimulus settling (`onset = 600 ms`, `sim_len = 900 ms`)** so slow `b = 25 s⁻¹` transients decay before stimulation (`pre-stim drift ≈ 0.30 µV`), and intentionally **do not** subtract per-channel pre-stimulus baseline — subtracting the shifted resting baseline removes the equilibrium excitability change that drives the paper's Quadratic `b` and negative-Exponential `C_4` GMFA laws (whereas `compute_gmfa` already common-average-references across channels at each sample).
# - **Optimization scale caveat**: To keep runtime well under 90 s, Stage 1 runs **`N = 8` subjects × `12` deterministic AdamW steps** (yielding `mean 62-ch PCC ≈ 0.13`), whereas Hofsähs et al. (2026) ran **`N = 20` subjects × `100` stochastic optimization repetitions** (`PCC = 0.633`).

# %%
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, hofsaehs2026 as h26

data = data_utils.load_hofsaehs2026_dataset()
print(
    f"Source: {data['source']} | SC={data['sc_norm'].shape} "
    f"(sparse nnz={(data['sc_sparse'] > 0).sum()}) | LF={data['leadfield'].shape} | "
    f"TEPs={data['teps'].shape} | L-M1 parcels={list(data['stim_indices'])}"
)
parity = h26.verify_custom_models_parity()
for name, err in parity.items():
    print(f"Custom ExprVm C++ vs Python parity — {name}: max|diff|={err:.2e}")

# %% [markdown]
# ## 1. Figure 1 — Whole-Brain Virtual TMS Workflow & SC Optimization
#
# We fit sparse Schaefer-200 connectomes (`ctx.intra.weights`), regional tonic drive (`ctx.q_con`), and stimulus gain (`ctx.stim.0.scale`) to an 8-subject cohort from Biabani & Rogasch (2019) (including highlighted subjects `sub-07`, `sub-08`, and `sub-15`) using `tvb.simulator.fit.FitProblem` + `AdamWOptimizer` on the global 62-channel `monitors.EEG` forward operator.

# %%
res1 = h26.run_fig1_workflow_and_optimization(data)
print(
    f"Cohort ({len(res1['subjects'])} subjects) optimized in {res1['elapsed_s']:.1f} s | "
    f"mean 62-ch PCC={res1['mean_pcc']:.3f} | mean GMFA PCC={res1['mean_gmfa_pcc']:.3f}"
)
fig1 = h26.plot_fig1_workflow(res1, data)
plt.show()

# %% [markdown]
# ## 2. Figures 2 & 3 — Single-Parameter Inhibitory Sweeps ($b$ and $C_4$, $-50\%$ to $+50\%$)
#
# For every optimized subject connectome we run 51-point parallel sweeps over `ctx.b` (`[25, 75] s⁻¹`) and `ctx.C4` (`[16.875, 50.625]`), compute post-stimulus GMFA area under the curve (`55–275 ms`), normalize to `100%` at default (`b = 50 s⁻¹`, `C_4 = 33.75`), and select the best regression model (**linear**, **quadratic**, or **exponential**) by minimum SSE (Section 2.4).
#
# - **Figure 2 ($b$)**: Disrupting inhibitory synaptic timing produces a **Quadratic** relationship with relative GMFA (`|r| = 0.970, p < 1e-16`, `[164.5, 100.0, 128.9]%`) — lowering $b$ prolongs and amplifies the inhibitory loop, driving MDD-like GMFA elevation (`>125%`), while increasing $b$ past default also raises average GMFA via altered E/I phase timing.
# - **Figure 3 ($C_4$)**: Reducing IIN $\to$ PC inhibitory synapses drives a steep GMFA elevation (`190.8%` as $C_4$ falls toward `16.9`). On this settled `N = 8` single-seed demo (`onset = 600 ms`), the high-$C_4$ tail shows a modest rebound (`124.7%` at `50.6`) so minimum-SSE selects **Quadratic** (`|r| = 0.935, p < 1e-16`) rather than the paper's monotonically plateauing negative Exponential (`N = 20` averaged across stochastic repetitions).

# %%
res2 = h26.run_fig2_fig3_inhibitory_sweeps(res1, data)
rb, rc = res2["reg_b"], res2["reg_c4"]
print(f"51-pt cohort sweeps completed in {res2['elapsed_s']:.1f} s")
print(f"  b  best fit: {rb['kind']:11s} |r|={rb['r']:.3f}, {h26._fmt_p_sci(rb['p'])} | rel GMFA [25,50,75]={res2['mean_b'][[0,25,50]].round(1)}")
print(f"  C4 best fit: {rc['kind']:11s} |r|={rc['r']:.3f} (decaying), {h26._fmt_p_sci(rc['p'])} | rel GMFA [16.9,33.8,50.6]={res2['mean_c4'][[0,25,50]].round(1)}")
fig2 = h26.plot_fig2_b_effect(res2)
plt.show()
fig3 = h26.plot_fig3_c4_effect(res2)
plt.show()

# %% [markdown]
# ## 3. Figure 4 — Peak-Specific GMFA Changes (`N45`, `P60`, `N100`, `P185`)
#
# Decomposing the post-stimulus GMFA into canonical early (`N45`, `P60`) and late recurrent (`N100`, `P185`) TEP components confirms significant nonlinear relationships across all four windows: all four **`b`** panels select **Quadratic** fits (`|r| = 0.74–0.96`, peaking highest in **`N100` at `181.4%`**, ahead of `P185` at `165.9%`), while for **`C_4`**, two early windows (`N45`, `P60`) select decaying **Exponential** fits (`|r| = 0.93`) and both late windows (`N100`, `P185`) select **Quadratic** fits (`|r| = 0.93–0.94`, peaking highest in **`N100` at `202.0%`**, ahead of `P60` `193.8%`, `P185` `184.2%`, and `N45` `181.5%`). Exact per-window statistics are printed directly below.

# %%
res4 = h26.extract_fig4_tep_peaks(res2)
for name, info in res4["peaks"].items():
    gb, gc = info["reg_b"], info["reg_c4"]
    print(
        f"  {name:4s}: b -> {gb['kind']:11s} (|r|={gb['r']:.2f}, {h26._fmt_p_sci(gb['p'])}, max={info['mean_b'].max():.1f}%) | "
        f"C4 -> {gc['kind']:11s} (|r|={gc['r']:.2f}, {h26._fmt_p_sci(gc['p'])}, max={info['mean_c4'].max():.1f}%)"
    )
fig4 = h26.plot_fig4_tep_peaks(res4)
plt.show()

# %% [markdown]
# ## 4. Supplementary Figures S2, S3 & S6 — Inhibitory Kernel, $C_3$, and 2D $(b, C_4)$ Interaction
#
# Finally, we dissect the single-node mechanics behind both main effects:
# - **A–B (Supp. S2)**: Lowering $b$ doubles the time-to-peak of the IPSP alpha kernel $h_\iota(t) = B b t e^{-bt}$ (`20 ms` $\to$ `40 ms`), whereas $C_4$ linearly scales the inhibitory feedback sigmoid $C_4 S(C_3 y_0)$.
# - **C (Supp. S6)**: Altering **$C_3$** (PC $\to$ IIN synapses driving the inhibitory loop) yields a parallel nonlinear GMFA increase when reduced.
# - **D (Supp. S3)**: A $15 \times 15$ simultaneous **`(b, C_4)`** grid via `backend.sweep(..., grid=True)` reveals strong nonlinear interaction — the largest GMFA elevation occurs along off-diagonal combinations that disrupt timing and strength simultaneously.

# %%
res5 = h26.run_fig5_supplementary_mechanisms(res1, data)
r3 = res5["reg_c3"]
print(f"  C3 best fit: {r3['kind']} |r|={r3['r']:.3f} (decaying), {h26._fmt_p_sci(r3['p'])} | 2D (b, C4) grid range: [{res5['rel_2d'].min():.1f}%, {res5['rel_2d'].max():.1f}%]")
fig5 = h26.plot_fig5_supplementary_mechanisms(res5)
plt.show()
