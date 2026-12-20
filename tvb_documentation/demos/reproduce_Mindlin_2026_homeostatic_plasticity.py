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
# # Reproducing Mindlin et al. (2026): Homeostatic Inhibitory Plasticity in a Generative Biophysical Model (`HDMF`)
#
# **Citation**: Mindlin, I., Coronel-Oliveros, C., Llabrés, M., Sitt, J. D., Cofré, R., Luppi, A., Andrillon, T., Sanz Perl, Y., & Herzog, R. (2026).
# *The impact of homeostatic inhibitory plasticity in a generative biophysical model*.
# **Network Neuroscience**. DOI: [10.1162/NETN.a.611](https://doi.org/10.1162/NETN.a.611).
#
# ## Scientific Motivation
# Standard Dynamic Mean-Field (`DMF`) models stabilize firing rates using a **static** heuristic Feedback Inhibition Control (`FIC`) weight $J_i = \alpha G \sum_j C_{ij} + 1$, which breaks down under strong global coupling ($G \gtrsim 2.5$) or neuromodulatory gain increases. Adding a local **homeostatic inhibitory plasticity rule** with decay,
# $$\frac{dJ_i}{dt} = -\frac{J_i}{\tau_{\text{decay}}} + \text{LR}\, r_i^{(I)}\!\left(r_i^{(E)} - \rho\right) \times 10^{-6},$$
# preserves target excitation $\rho = 3.44\text{ Hz}$ across coupling and neuromodulation regimes, unlocks emergent **slow-wave activity (SWA)** and **chimeric-like coexistence**, and improves resting-state fMRI functional connectivity dynamics (`FCD`).
#
# > **Unit & Timescale Notes**:
# > - **The $10^{-6}$ factor in $dJ_i/dt$**: Firing rates $r_i^{(E)}, r_i^{(I)}$ are in Hz ($\text{s}^{-1}$), so their product has units $\text{s}^{-2}$. Because TVB integrates in milliseconds ($t \to \text{ms}$), converting to $\text{ms}^{-1}$ and matching the dimensionless learning-rate convention of `dyn_fic_DMF.cpp` introduces a factor of $10^{-6}$.
# > - **Stationary covariance & static FIC heuristic**: At steady state ($\langle dJ_i/dt \rangle = 0$), linearizing the mean-field input balance gives $\langle r_i^{(E)} \rangle \approx \rho$ when $J_i \langle S_i \rangle \approx G J_N \sum_j C_{ij} \langle S_j \rangle + \text{const}$. Assuming roughly uniform $\langle S_j \rangle / \langle S_i \rangle$ yields the static linear ansatz $J_i = \alpha G \sum_j C_{ij} + 1$. With plasticity enabled, the decay term implies $\tau_{\text{decay}} \langle r_i^{(I)} (r_i^{(E)} - \rho) \rangle \approx \langle J_i \rangle / (\text{LR}\cdot 10^{-6})$, linking stationary covariance $\text{Cov}(r_i^{(I)}, r_i^{(E)})$ directly to the power-law ridge $\ln\tau_{\text{decay}} \approx m\ln\text{LR} + b$.
# > - **Balloon–Windkessel equation note**: Mindlin et al. (2026) Eq. (5) contains a typographical `+ 3` term in the vasodilatory signal ODE $ds_i/dt$. Following standard Friston/Deco conventions (and `dyn_fic_DMF.cpp`), we implement the corrected equation with the `0.5 * z_i` neurovascular coupling drive and sigmoid steepness `nvc_k = 0.25`: $ds_i/dt = 10^{-3}\,[0.5\, z_i - (1/0.65)\,s_i - (1/0.41)\,(f_i - 1)]$.
# > - **Timescale caveat ($\tau_j \approx 78\text{ s}$ vs. demo duration)**: At the default `LR = 3.5`, the fitted power-law gives $\tau_j \approx 78\text{ s}$. Our `<90 s` demo runs use 5–40 s windows (plus 72 s for the fMRI seeds), so slow variables $J_i$ and heterogeneous target rates $\rho_i$ only partially relax from their initial conditions; we highlight this honestly in the sections below.
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`HomeostaticDMFExpr`**: Single compiled C++ `ExprVm` model declaring `dfun_intermediates` and `state_variable_dfuns` for synaptic gating `(S_e, S_i)`, plastic inhibitory weight `J_gaba`, optional Ornstein–Uhlenbeck dynamic neuromodulatory gain `wgain_dyn`, and the saturating-NVC Balloon–Windkessel ODEs `(bw_s, bw_f, bw_v, bw_q)`. Passing `default_compensated_f32 = True` activates Kahan/compensated summation so tiny `1e-6` updates to `J_gaba` do not stall in `float32`.
# - **`mosaic` & `backend.sweep`**: The 90-node AAL connectome is wired via `intra(sn, "S_e", "S_e", weights=sc, coupling=Linear(a=1.0))`, while `backend.sweep(..., grid=True, n_workers=4)` compiles the model once and dispatches the entire Cartesian product of `(model.lr_j, model.tau_j)` across threads in C++.
#
# > **Data note**: We use the authors' public `fastHDMF-code` AAL-90 healthy connectome, Cimbi-36 5-HT2A receptor PET map, and empirical healthy-average FC/FCD matrices. The restricted HCP-99 Schaefer-100 cohort (used in the paper's Fig. 6) and the private LSD fMRI dataset (Supp. Fig. S5) are not publicly distributed in `fastHDMF-code`; Supp. Fig. S6 calibration is demonstrated on TVB's bundled `connectivity_68.zip` parcellation.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, mindlin2026 as md

data = data_utils.load_mindlin_dataset()
print("AAL SC:", data["sc"].shape, "| 5-HT2A:", data["receptor_5ht2a"].shape, "| emp FC:", data["emp_fc"].shape)

# %% [markdown]
# ## 1. Verify C++ `ExprVm` Parity for `HomeostaticDMFExpr`

# %%
m = md.HomeostaticDMFExpr()
x0 = np.array([[0.08], [0.06], [1.4], [0.0], [0.0], [1.0], [1.0], [1.0]])
diff = data_utils.verify_exprvm_parity(m, x0, np.zeros((1, 1)))
print(f"HomeostaticDMFExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# %% [markdown]
# ## 2. Homeostatic Calibration & Dynamic vs Static FIC (Figs. 1C & 2A–D)
#
# Using `backend.sweep(grid=True)`, we map the percent firing-rate mismatch across `(LR, τ_decay)` averaged over global coupling $G$, initializing `J_gaba` at the linear FIC baseline per $G$. We fit the power-law ridge $\tau_{\text{decay}}(\text{LR})$ **only on interior (non-boundary-clipped) minima** so edge saturation does not bias the slope (crosses mark clipped points). We then compare HDMF against Static DMF and Mixed DMF (time-averaged dynamic $J_i$ held constant). At $G = 0$, the static FIC vector is constant (`J_i = 1.0`), so its Pearson correlation is mathematically undefined (`NaN`) and omitted rather than artificially filled. Because $\tau_j \approx 78\text{ s}$ at `LR = 3.5` exceeds the 10 s demo window, HDMF only partially corrects the initial over-inhibition at extreme $G$ (e.g., $G = 8$).

# %%
res_12 = md.run_fig1_and_fig2(data)
print(f"Backend: {res_12['fig1']['backend']}")
fig_1c = md.plot_fig1c(res_12["fig1"])
plt.show()

# %%
fig_2 = md.plot_fig2(res_12)
plt.show()

# %% [markdown]
# ## 3. Stability Under 5-HT2A Neuromodulation (Fig. 3B–C & Supp. Fig. S3)
#
# Increasing global neuromodulatory gain along the empirical Cimbi-36 5-HT2A PET density map drives static DMF into runaway excitation (up to ~60 Hz), whereas HDMF keeps regional firing rates tightly bounded near $\rho = 3.44\text{ Hz}$ (slightly below in this 10 s demo window). Notice the **expected negative slope** vs. receptor density in Fig. 3C (inset): nodes with the highest 5-HT2A density receive the strongest multiplicative gain boost $1 + D_i w_{\text{gain}}$, triggering larger homeostatic increases in $J_i$ that temporarily suppress $r_i^{(E)}$ below baseline before full slow-timescale ($\tau_j \approx 78\text{ s}$) equilibrium is reached.

# %%
res_3 = md.run_fig3_neuromod(data)
fig_3 = md.plot_fig3_neuromod(res_3)
plt.show()

# %%
fig_s3 = md.plot_supp_fig3_neuromod(res_3)
plt.show()

# %% [markdown]
# ## 4. Emergence of Whole-Brain Slow-Wave Activity (Fig. 4A–F)
#
# At high global coupling ($G = 3.55$), tuning the plasticity learning rate `LR` continuously shifts dynamics from slow-wave delta oscillations (`LR = 3.0`) through mixed rhythms (`LR = 40.0`) to irregular asynchronous activity (`LR = 1500.0`).

# %%
res_4 = md.run_fig4_slow_waves(data)
fig_4 = md.plot_fig4(res_4)
plt.show()

# %% [markdown]
# ## 5. Heterogeneous Plasticity & Chimeric-Like States (Fig. 5A–D)
#
# Assigning distinct `LR` values to selected cortical subsets (`STR`, `S-CORE`, or `RANDOM`) produces coexisting slow-wave and asynchronous subnetworks quantified by the Regime Type Index (`RTI ∈ [-1, 1]`). Because demo runs use 8–10 s windows (rather than minutes-long recordings), peak-frequency estimates are noisier than in the full paper, so the RTI distributions should be read as qualitative coexistence rather than exact quantitative thresholds.

# %%
res_5 = md.run_fig5_heterogeneity(data)
fig_5 = md.plot_fig5(res_5)
plt.show()

# %% [markdown]
# ## 6. Resting-State fMRI FC & FCD Fit (Fig. 6A–F & Supp. Fig. S7)
#
# We compare Static DMF and HDMF against the empirical healthy-average AAL-90 FC matrix and FCD distribution across parameter grids and 10 paired random seeds (Panels C and D show paired violins for both FC correlation and FCD KS distance; Panel E marks the paper's optimum `(G=1.1, LR=0.8)`).
#
# > **Short-TR caveat**: To stay within the `<90 s` demo budget, each seed simulates **72 s** (`36` TRs at `TR = 2 s`; **56 s = 28 TRs** after discarding 8 burn-in TRs) rather than the paper's **600 s** (`300` TRs). With only ~16 sliding windows for FCD and 28 samples per region for FC, absolute FC correlations (`~0.11–0.14`) and FCD KS distances (`~0.4–0.7`) are substantially noisier than in the full-length HCP/AAL runs, and DMF can achieve a lower demo-scale FCD KS than HDMF. Full quantitative advantage of HDMF on FC/FCD requires long (600 s+) multi-seed runs.

# %%
res_6 = md.run_fig6_fmri_fit(data)
print(f"Mean FC r (DMF={res_6['seed_fc_d'].mean():.3f}, HDMF={res_6['seed_fc_h'].mean():.3f})")
print(f"Mean FCD KS (DMF={res_6['seed_ks_d'].mean():.3f}, HDMF={res_6['seed_ks_h'].mean():.3f})")
fig_6 = md.plot_fig6_fmri(res_6)
plt.show()

# %%
fig_6f = md.plot_fig6f_fcd_hist(res_6)
plt.show()

# %%
fig_s7 = md.plot_supp_fig7_grids(res_6)
plt.show()

# %% [markdown]
# ## 7. Supplemental Experiments (Supp. Figs. S1, S2, S4, S6, S8)
#
# In **S4**, the shaded gray region marks the initial ~2.5 s startup transient (rising from low `S_e` initial conditions), alongside a static baseline (`wgain = 0`) and the dynamic OU neuromodulatory gain trace `wgain_dyn` on the twin axis. In **S6**, the DK-68 calibration ridge is fitted on interior minima identically to Fig. 2A. In **S8**, the 12 s demo window ($\ll \tau_j \approx 78\text{ s}$) captures the positive monotonic ordering of achieved $r_i^{(E)}$ vs. heterogeneous target $\rho_i$, though extreme targets only partially relax toward the identity line.

# %%
supp = md.run_supplemental_experiments(data)
fig_supp = md.plot_supplemental_figs(supp)
plt.show()
