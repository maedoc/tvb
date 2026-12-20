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
# # Reproducing Kashyap et al. (2025): fMRI System Identification & Rest/Task Separation (SINDy + TVB `NeuralODE` Bonus)
#
# **Paper Citation**: Kashyap, A., Geenjaar, E., Bey, P., Dhindsa, K., Glomb, K., Plis, S., Keilholz, S., & Ritter, P. (2025).
# *Using an ordinary differential equation model to separate rest and task signals in fMRI*.
# **Nature Communications**, 16:7128.
# DOI: [10.1038/s41467-025-62491-6](https://doi.org/10.1038/s41467-025-62491-6).
#
# **Open Data Citation**: Because raw Human Connectome Project (HCP) scans are under restricted access, this demo streams and Desikan–Killiany (84-region; Desikan et al., 2006) parcellates open-access **OpenNeuro `ds002790` (AOMIC-PIOP2)** fMRI data (Snoek et al., 2021), paired with the normative DK-84 structural connectome (EBRAINS DOI: [10.25493/7T29-SSP](https://doi.org/10.25493/7T29-SSP)).
#
# > **Data-Scale & Preprocessing Caveat**: Kashyap et al. (2025) trained group ODEs on `N = 447` Rest and `N = 1,013–1,032` Task HCP scans sampled at `TR = 0.72 s` and differentiated with spectral derivatives. Here we run the exact same **native TVB system-identification workflow** on a compact **6-subject** OpenNeuro subset (`sub-0001`–`sub-0006` × Resting State, Working Memory, and Stop-Signal with trial-level reaction times) at **`TR = 2.0 s`**. Signals are bandpass-filtered at **`[0.008, 0.12] Hz`** (3rd-order Butterworth, zero-phase `sosfiltfilt`), z-scored and clipped to `[-3, 3]`, and differentiated using 4th-order central finite differences (`order=4`, replacing spectral differentiation at coarse TR). With only `N = 4` training subjects, higher-order polynomial terms (`p ≥ 3`) can overfit slightly compared to `p = 1`. **Paper Figs. 3–4** (large-cohort HCP ROI-level task localization maps and multi-task behavioral decoding) are omitted due to the `N = 6` open-data cohort size.
#
# ## TVB APIs Highlighted
# 1. `tvb.simulator.fit.estimate_time_derivatives(..., order=4)` (4th-order central finite-difference BOLD derivatives).
# 2. Custom C++ `ExprVm` model `SindyBoldNetworkExpr` (`non_integrated_variables = ("X2", "X3")`) wired in `mosaic.NetworkSet` to evaluate polynomial matrix products $\sum_p \Xi^{(p)} X^p$: TVB integrates only `X` while computing `X2 = X * X` and `X3 = X * X * X` algebraically at every step so three `mosaic.intra` linear projections carry $\Xi^{(1)}, \Xi^{(2)}, \Xi^{(3)}$ directly inside the compiled C++ engine.
# 3. `FitProblem` + `AdamWOptimizer` for the fixed-SC BNM baseline.
# 4. **Bonus**: Native C++ `models.NeuralODE` — a shared 1D `tanh` MLP $f_\theta(X, c)$ applied identically at every ROI node with inter-regional coupling $c$ — trained via `fit_neural_ode_derivatives` (Stage 1) and `fine_tune_neural_ode_whole_brain` (Stage 2 stochastic whole-brain FC adjoint).
#
# ## Additional References
# - Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *PNAS*, 113(15), 3932–3937. DOI: [10.1073/pnas.1517384113](https://doi.org/10.1073/pnas.1517384113).
# - Friston, K. J., Harrison, L., & Penny, W. (2003). Dynamic causal modelling. *NeuroImage*, 19(4), 1273–1302. DOI: [10.1016/S1053-8119(03)00202-7](https://doi.org/10.1016/S1053-8119(03)00202-7).
# - Desikan, R. S., et al. (2006). An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 31(3), 968–980. DOI: [10.1016/j.neuroimage.2006.01.021](https://doi.org/10.1016/j.neuroimage.2006.01.021).
# - Snoek, L., et al. (2021). The Amsterdam Open MRI Collection, a set of multimodal MRI datasets for individual difference analyses. *Scientific Data*, 8:85. DOI: [10.1038/s41597-021-00870-6](https://doi.org/10.1038/s41597-021-00870-6); dataset DOI: [10.18112/openneuro.ds002790.v2.0.0](https://doi.org/10.18112/openneuro.ds002790.v2.0.0).

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, kashyap2025 as k25

data = data_utils.load_kashyap2025_openneuro_dataset()
runs = k25.preprocess_runs(data)

m_sindy = k25.SindyBoldNetworkExpr()
diff = data_utils.verify_exprvm_parity(
    m_sindy, np.array([[0.4], [0.16], [0.064]]), np.array([[0.05], [-0.01], [0.02]])
)
assert diff < 1e-6, f"ExprVm parity failed: {diff}"
print(
    f"Loaded OpenNeuro ds002790 (TR={data['tr']} s, {len(data['subjects'])} subjects × 3 conditions, DK-84) | "
    f"SindyBoldNetworkExpr C++ parity max |Δ| = {diff:.2e}"
)

# %% [markdown]
# ## 1. Polynomial Network ODE Identification vs. Fixed-SC Baseline (Paper Fig. 1A–G)
#
# We fit constrained ridge SINDy models with **positive decay rate $\lambda = 0.21\;\text{s}^{-1}$** entering the ODE as $-\lambda X$ (zero diagonal, uniform ridge $\alpha = 350.0$ across `p = 1..5`) on `sub-0001`–`sub-0004` and evaluate **out-of-sample** on held-out `sub-0005` and `sub-0006`.
# - **Panel a (per-strip normalization)**: each horizontal strip (Measured $dX/dt$, SINDy Network, Residual) is independently scaled by $2.5\times\text{std}$ and clipped to `[-1, 1]` for visual contrast; the unnormalized held-out $R^2$ is printed below and in the panel title.
# - **Panel b**: even with zero SC prior and harmonized $\alpha = 350$, odd powers (`p^1`, `p^3`) correlate more strongly with DTI SC than even powers (`p^2`, `p^4`); the `p^5` drop reflects finite-sample overfitting at `N = 4`.
# - **Panel c**: inset zooms into the small-amplitude `Intrahemispheric` and non-contralateral `Interhemispheric` mean curves beside the larger diagonal decay $-\lambda x$ and contralateral coupling.
# - **Panels d–e (FC)**: stochastic whole-brain C++ simulation uses the stable linear effective connectivity **`xi_p1`** (not cubic `xi_p3`, which can diverge under stochastic forcing). We report `mean|FC_meas|`, `mean|FC_net|`, and `mean|FC_res|` alongside the residual FC matrix.

# %%
res1 = k25.run_fig1_network_ode_decomposition(data, runs)
print(
    f"Held-out median ROI deriv r: Fixed-SC={np.median(res1['roi_r_sc']):.3f}, "
    f"SINDy(p=1)={np.median(res1['roi_r_p1']):.3f}, SINDy(p=3)={np.median(res1['roi_r_p3']):.3f} | "
    f"R² (te)={res1['r2_te']:.3f}, (sub-0005 win)={res1['s5_r2']:.3f}"
)
print(
    f"FC summary (linear xi_p1 C++ sim): r={res1['fc_sim_r']:.3f} | "
    f"mean|FC_meas|={res1['mean_abs_fc_meas']:.3f}, "
    f"mean|FC_net|={res1['mean_abs_fc_net']:.3f}, "
    f"mean|FC_res|={res1['mean_abs_fc_resid']:.3f}"
)
fig1 = k25.plot_fig1_network_ode_decomposition(res1, data)
plt.show()

# %% [markdown]
# ## 2. Pareto Trade-Off & Emergent HRF Impulse Responses in TVB C++ (Paper Fig. 5A–D)
#
# Varying ridge penalty $\alpha$ and decay constraint $\lambda$ maps the Pareto frontier between anatomical plausibility (`EC–SC` similarity) and held-out derivative accuracy. Notice two finite-cohort features compared to Paper Fig. 5:
# - **Panel b (`p = 1 → 5`)**: held-out derivative correlation **declines** monotonically with polynomial order because `N = 4` training subjects overfit higher-order cross-region terms.
# - **Panels c–d**: injecting a brief Gaussian impulse (`amp=0.45, midpoint=2.5 s, sigma=0.9 s`, shaded in Panel c) into `SindyBoldNetworkExpr` inside TVB's C++ simulator yields monotonically decaying responses shaped by $\lambda$ and network topology — unlike the canonical SPM HRF, this simple 1-variable BOLD ODE lacks a pronounced post-stimulus cerebellar/vascular undershoot (amplitude shown in arbitrary units `a.u.` because curves are not peak-normalized).

# %%
res2 = k25.run_fig2_hyperparameter_pareto_and_hrf(data, runs)
fig2 = k25.plot_fig2_hyperparameter_pareto_and_hrf(res2)
plt.show()

# %% [markdown]
# ## 3. Cross-Condition Specificity & Single-Trial RT Separation (Paper Figs. 2B–D & 7B)
#
# Separate ODEs trained on Resting State, Working Memory, and Stop-Signal are cross-evaluated on held-out scans (Fig. 7B). Note that with `N = 4` training subjects, `Rest` and `WM` peak on the diagonal, whereas `StopSig` does **not** dominate its diagonal row (evaluated faithfully below). Under strict leave-one-subject-out (LOSO) evaluation, we prevent double-dipping (matching Paper pp. 4 & 15) by selecting **both** the peak ROI (Panel b) and the top-15 `(t, roi)` indices (Panel c) strictly from the **unseparated** signal, then evaluating `Unsep`, `Task BL (c1=0, c2=+1)`, `Rest BL (c1=+1, c2=0)`, and `ACM (c1=+1, c2=-1)` on those fixed indices.

# %%
res3 = k25.run_fig3_rest_task_separation_and_rt(data, runs)
print(
    f"LOSO fixed-index top-15 RT |r| (WM N={res3['wm_n']}): "
    f"Unsep={res3['wm_top']['unsep'].mean():.3f}, "
    f"TaskBL={res3['wm_top']['task_bl'].mean():.3f}, "
    f"RestBL={res3['wm_top']['rest_bl'].mean():.3f}, "
    f"ACM={res3['wm_top']['acm'].mean():.3f}"
)
print(
    f"LOSO fixed-index top-15 RT |r| (SS N={res3['ss_n']}): "
    f"Unsep={res3['ss_top']['unsep'].mean():.3f}, "
    f"TaskBL={res3['ss_top']['task_bl'].mean():.3f}, "
    f"RestBL={res3['ss_top']['rest_bl'].mean():.3f}, "
    f"ACM={res3['ss_top']['acm'].mean():.3f}"
)
print(
    f"Cross-condition matrix diagonal vs row max: "
    f"Rest={res3['cross_mat'][0,0]:.3f}/{res3['cross_mat'][0].max():.3f}, "
    f"WM={res3['cross_mat'][1,1]:.3f}/{res3['cross_mat'][1].max():.3f}, "
    f"StopSig={res3['cross_mat'][2,2]:.3f}/{res3['cross_mat'][2].max():.3f}"
)
fig3 = k25.plot_fig3_rest_task_separation_and_rt(res3)
plt.show()

# %% [markdown]
# ## 4. Bonus: Two-Stage Native TVB C++ `NeuralODE` + Whole-Brain FC Adjoint
#
# Finally, we replace the fixed polynomial basis with a shared 1D `tanh` MLP **`tvb.simulator.models.NeuralODE`** $f_\theta(X, c)$ applied identically across all 84 ROIs and driven by the SINDy linear effective connectivity matrix:
# - **Stage 1 (`fit_neural_ode_derivatives`)**: match empirical BOLD derivatives in C++ (180 AdamW steps + L-BFGS polish, unclipped loss curve plotted sequentially in Panel a), learning a smooth, bounded nonlinear vector field.
# - **Stage 2 (`fine_tune_neural_ode_whole_brain`)**: embed the `NeuralODE` inside the 84-region stochastic `mosaic` network and backpropagate through TVB's `AdjointRunner` to match empirical Resting-State FC (`GaussianPrior` elastic anchor). Panel c compares both derivative `r` and whole-brain simulated FC `r` directly against linear `SINDy (p=1)`, and Panel d shows the **median ROI** (rather than best ROI) for representative out-of-sample fidelity.

# %%
res4 = k25.run_fig4_neural_ode_bonus(data, runs, res1)
print(
    f"NeuralODE Stage-1 deriv r={np.median(res4['roi_r_s1']):.3f} | "
    f"Stage-1+2 WB deriv r={np.median(res4['roi_r_s2']):.3f}, "
    f"held-out WB FC r={res4['fc_r_s2']:.3f} vs SINDy(p=1) FC r={res1['fc_sim_r']:.3f} (G={res4['g_nd']:.2f}) | "
    f"sample median ROI={res4['sample_label']} (r={res4['sample_r']:.3f}), best={res4['best_label']} (r={res4['best_r']:.3f})"
)
fig4 = k25.plot_fig4_neural_ode_bonus(res4, res1)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **System identification closes the fixed-SC trajectory gap**: moving from a scalar-gain fixed-SC BNM to constrained polynomial SINDy (`SindyBoldNetworkExpr`) lifts held-out derivative correlation on unseen OpenNeuro `ds002790` subjects dramatically while preserving unbiased odd-order `EC–SC` structure at harmonized $\alpha = 350$.
# - **Emergent HRFs & finite-sample limits**: setting $\lambda \approx 0.21\;\text{s}^{-1}$ produces smooth, decaying impulse responses shaped by network topology (without the post-stimulus undershoot of a multi-state hemodynamic model), while higher polynomial orders (`p ≥ 3`) show expected overfitting at `N = 4` training subjects.
# - **Honest finite-cohort separation**: evaluating on fixed unseparated top-15 indices removes double-dipping; both `WM (N = 92)` and `SS (N = 384)` metrics are reported above, and on `N = 6` subjects neither `StopSig` diagonal dominance nor uniform ACM superiority over `Rest BL`/`Task BL` holds across tasks — matching the need for larger cohorts (`N = 447–1,032`) in Kashyap et al. (2025).
# - **`NeuralODE` bonus**: TVB's native two-stage `NeuralODE` pipeline improves held-out derivative accuracy with a smooth bounded shared 1D vector field and provides an apples-to-apples whole-brain FC comparison against `SINDy (p=1)`.
