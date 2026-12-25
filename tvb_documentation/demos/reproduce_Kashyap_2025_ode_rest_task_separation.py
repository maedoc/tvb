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
# > **Data-Scale & Preprocessing Caveat**: Kashyap et al. (2025) trained group ODEs on `N = 447` Rest and `N = 1,013–1,032` Task HCP scans sampled at `TR = 0.72 s` and differentiated with **spectral derivatives** (Methods, "Handling artifacts, noise, and physiological processes"). Here we run the same native TVB workflow on a compact **6-subject** OpenNeuro subset (`sub-0001`–`sub-0006` × Rest, WM, Stop-Signal) at **`TR = 2.0 s`**, bandpass-filtered to the paper's **`[0.008, 0.1] Hz`** (Methods, "Functional imaging data processing"), z-scored and clipped to `[-3, 3]`, and differentiated with the paper's primary method, `estimate_time_derivatives(..., method="spectral", cutoff_freq=0.1)`. Paper Methods approximate the SPM HRF decay as **`-0.22`** and paper Fig. 5A (p. 14) itself selects **`-0.21`** (matching this demo's `λ = 0.21` inside the paper's `λ ∈ [0.06, 0.40]` grid). **Paper Figs. 3–4** quantitative results are only partially reproduced at `N = 6`: the large-cohort HCP localization maps (Fig. 3A), the Elastic Net single-trial RT prediction (Figs. 3B/C; here: LOSO **ridge** analog, sklearn unavailable), and the 5-task classification/decoding accuracies (Figs. 4C/D: 0.42 unseparated vs. 0.66 ACM, p < 0.00001) are omitted or reduced to a 2-task analog (WM vs. Stop-Signal, chance = 0.5).
#
# ## Additional References
# - Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). *PNAS*, 113(15), 3932–3937.
# - Friston, K. J., Harrison, L., & Penny, W. (2003). *NeuroImage*, 19(4), 1273–1302.
# - Desikan, R. S., et al. (2006). *NeuroImage*, 31(3), 968–980.
# - Snoek, L., et al. (2021). *Scientific Data*, 8:85 (`ds002790`).

# %% [markdown]
# ## 1. Load & Inspect OpenNeuro `ds002790` + DK-84 Structural Connectome
#
# We load the 6-subject resting-state, working-memory, and stop-signal time series, bandpass them to the paper's `[0.008, 0.1] Hz`, and compute the paper's **spectral derivatives** with `tvb.simulator.fit.estimate_time_derivatives(..., method="spectral", cutoff_freq=0.1)`, then inspect shapes and value ranges.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra
from paper_reproductions import data_utils, kashyap2025 as k25

data = data_utils.load_kashyap2025_openneuro_dataset()
runs = k25.preprocess_runs(data)
sc = data["sc"]
sample_run = runs["restingstate"][0]
print(f"Loaded OpenNeuro ds002790 | TR={data['tr']} s | subjects={len(data['subjects'])} | ROIs={len(data['region_labels'])}")
print(f"SC shape={sc.shape}, nonzero={(sc > 0).sum()}, max={sc.max():.4f}")
print(f"Sample preprocessed rest run ({sample_run['sid']}): x shape={sample_run['x'].shape}, "
      f"x range=[{sample_run['x'].min():.2f}, {sample_run['x'].max():.2f}], "
      f"dx std={sample_run['dx'].std():.3f} z/s")

# %% [markdown]
# ## 2. Build & Verify `SindyBoldNetworkExpr` (`ExprVm` + `mosaic`)
#
# We instantiate `SindyBoldNetworkExpr` (`non_integrated_variables = ("X2", "X3")`), wire three `mosaic.intra` projections inside a `NetworkSet` representing $\Xi^{(1)} X + \Xi^{(2)} X^2 + \Xi^{(3)} X^3$, inspect `net.summary()`, and verify C++ vs. Python `ExprVm` parity.

# %%
m_sindy = k25.SindyBoldNetworkExpr(lam=np.array([0.21]))
sn_demo = Subnetwork(
    name="sindy",
    model=m_sindy,
    scheme=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.5 * 0.18**2, 0.0, 0.0]), noise_seed=42)),
    nnodes=sc.shape[0],
)
z_mat = sp.csr_matrix(np.zeros_like(sc))
sn_demo.projections = [
    intra(sn_demo, "X", 0, weights=sp.csr_matrix(sc * 0.05), coupling=Linear(a=np.array([1.0]))),
    intra(sn_demo, "X2", 1, weights=z_mat, coupling=Linear(a=np.array([1.0]))),
    intra(sn_demo, "X3", 2, weights=z_mat, coupling=Linear(a=np.array([1.0]))),
]
sindy_net = NetworkSet(subnets=[sn_demo]).configure()
print(sindy_net.summary())

diff = data_utils.verify_exprvm_parity(
    m_sindy, np.array([[0.4], [0.16], [0.064]]), np.array([[0.05], [-0.01], [0.02]])
)
assert diff < 1e-6, f"ExprVm parity failed: {diff}"
print(f"SindyBoldNetworkExpr C++ ExprVm parity max |Δ| = {diff:.2e}")

# %% [markdown]
# ## 3. Fit Fixed-SC Baseline & Constrained Ridge SINDy (Paper Fig. 1A–G)
#
# We fit both the scalar-gain fixed-SC BNM baseline (`FitProblem` + `AdamWOptimizer`) and constrained ridge SINDy models (`λ = 0.21 s⁻¹`, uniform diagonal-free ridge `α = 120.0` across `p = 1..5`) on `sub-0001`–`sub-0004`, then evaluate out-of-sample on held-out `sub-0005` and `sub-0006`.
#
# > **Out-of-sample `R²` vs. Pearson `r` disclosure:** While SINDy lifts held-out **Pearson `r`** above the fixed-SC baseline, **cubic `SINDy (p = 3)` yields a *negative* held-out `R²`** (`R² < 0`, exact values printed below for both `p = 1` and `p = 3`) because unregularized `x³` terms overshoot extreme spikes at `|x| ∈ [2, 3]` with `N = 4` training subjects (visible in Fig. 4d), whereas **linear `SINDy (p = 1)`** achieves higher derivative `r` and less variance overshoot. Every panel title in Fig. 1 explicitly notes its polynomial order (`p = 1`, `p = 3`, or `p = 1..5`).

# %%
res1 = k25.run_fig1_network_ode_decomposition(data, runs)
print(f"Fitted Fixed-SC coupling scalar g_sc = {res1['g_sc']:.4f}")
print(
    f"Held-out median ROI deriv r: Fixed-SC={np.median(res1['roi_r_sc']):.3f}, "
    f"SINDy(p=1)={np.median(res1['roi_r_p1']):.3f}, SINDy(p=3)={np.median(res1['roi_r_p3']):.3f}"
)
print(
    f"Held-out R²: SINDy(p=1)={res1['r2_p1_te']:.3f}, SINDy(p=3)={res1['r2_te']:.3f}, "
    f"(sub-0005 win, p=3)={res1['s5_r2']:.3f}"
)
print(
    f"FC summary (linear xi_p1 C++ sim): r={res1['fc_sim_r']:.3f} | "
    f"mean|FC_meas|={res1['mean_abs_fc_meas']:.3f}, "
    f"mean|FC_net|={res1['mean_abs_fc_net']:.3f}, "
    f"mean|FC_res (p=3)|={res1['mean_abs_fc_resid']:.3f}"
)
fig1 = k25.plot_fig1_network_ode_decomposition(res1, data)
plt.show()

# %% [markdown]
# ## 4. Pareto Trade-Off & Emergent HRF Impulse Responses in TVB C++ (Paper Fig. 5A–D)
#
# Following paper Fig. 5A ("models are varied using different sparsity thresholds, as well as varying the diagonal constraint lambda"), panel **(a)** sweeps the SINDy **sparsity threshold** × decay `λ ∈ [0.06, 0.40]` (paper grid) and places the "Selected" marker with the paper's own criteria (Methods: adjusted `R² > 0.1` **and** first-order EC–SC `r > 0.4`); at `N = 6` the fallback actually used is printed below. Panel **(b)** extends the polynomial-order sweep to the paper's maximum **`p = 7`**. Panels **(c–d)** inject a Gaussian impulse into `SindyBoldNetworkExpr` inside TVB's C++ simulator; panel (d) uses `λ = 0.21` (paper Fig. 5D uses `-0.22`).

# %%
res2 = k25.run_fig2_hyperparameter_pareto_and_hrf(data, runs)
print(f"Fig. 5A grid: λ={res2['lams']}, sparsity thresholds={res2['thrs']}")
print(
    f"Selected: λ={res2['sel_lam']:.2f}, threshold={res2['sel_thr']:.3f} | "
    f"adj. R²={res2['sel_adj']:.3f}, EC-SC r={res2['sel_ecsc']:.3f}, dynamics r={res2['sel_dyn']:.3f}"
)
print(f"Selection rule applied: {res2['sel_note']}")
print(f"Order sweep dynamics r (p=1..7): {np.round(res2['ord_dyn'], 3).tolist()}")
print(f"Order sweep intra EC-SC r (p=1..7): {np.round(res2['ord_sc'], 3).tolist()}")
fig2 = k25.plot_fig2_hyperparameter_pareto_and_hrf(res2)
plt.show()

# %% [markdown]
# ## 5. Cross-Condition Specificity & Single-Trial RT Separation (Paper Figs. 2B–D & 7B)
#
# Separate ODEs trained on Rest, WM, and Stop-Signal (`α = 120.0` diagonal-free standardized across all analyses, including LOSO trials) are cross-evaluated on held-out scans (Fig. 7B). Under strict leave-one-subject-out (LOSO) evaluation, both the peak ROI (Panel b) and the top-15 `(t, roi)` indices (Panel c) are selected strictly from the **unseparated** signal to prevent double-dipping. Panel (b) now shows all four frameworks (Unseparated, TaskBL, RestBL, ACM) as in paper Fig. 2B, and panel (d) uses the paper's full sweep grid (`c1 ∈ [-1, 3]`, `c2 ∈ [-3, 1]`, Fig. 2D). A compact LOSO **ridge** RT-prediction analog (paper used Elastic Net, Figs. 3B/C) is printed below; the 5-task classification/decoding results (Fig. 4C/D) are omitted, and Stop-Signal (AOMIC-PIOP2) is a surrogate for the paper's EM/REL/GB tasks, so Fig. 7B-style cross-task conclusions are indicative only.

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
    f"Cross-condition matrix (rows=train Rest/WM/StopSig, cols=eval):\n{np.round(res3['cross_mat'], 3)}"
)
print(
    f"LOSO ridge RT prediction r (paper Elastic Net analog, Figs. 3B/C): "
    f"WM Unsep={res3['enet_r']['wm']['unsep']:.3f}, WM ACM={res3['enet_r']['wm']['acm']:.3f}, "
    f"SS Unsep={res3['enet_r']['ss']['unsep']:.3f}, SS ACM={res3['enet_r']['ss']['acm']:.3f}"
)
_wm_base = res3["wm_top"]["unsep"].mean()
print(
    f"Fig. 2D operating-point Δ|r| vs. Unsep (WM top-15): "
    f"Rest(1,0)={res3['wm_top']['rest_bl'].mean() - _wm_base:+.4f}, "
    f"Task(0,+1)={res3['wm_top']['task_bl'].mean() - _wm_base:+.4f}, "
    f"ACM(1,-1)={res3['wm_top']['acm'].mean() - _wm_base:+.4f} | "
    f"grid range=[{res3['delta_grid'].min():+.4f}, {res3['delta_grid'].max():+.4f}]"
)
fig3 = k25.plot_fig3_rest_task_separation_and_rt(res3)
plt.show()

# %% [markdown]
# ## 6. Bonus: Two-Stage Native TVB C++ `NeuralODE` + Whole-Brain FC Adjoint
#
# Here we replace the fixed polynomial basis with a shared 1D `tanh` MLP **`tvb.simulator.models.NeuralODE`** $f_\theta(X, c)$ driven by the **matched linear `SINDy (p = 1)` effective connectivity `res1['xi_p1'][0]`** for a strictly apples-to-apples whole-brain FC comparison against `SINDy (p = 1)`:
# - **Stage 1 (`fit_neural_ode_derivatives`)**: 180 AdamW steps + L-BFGS polish. In Panel **(a)**, the pale curve shows all raw loss evaluations (any upward spike during L-BFGS is a **rejected line-search trial probe**), while the solid line traces the monotonic **running best**.
# - **Stage 2 (`fine_tune_neural_ode_whole_brain`)**: backpropagate through TVB's `AdjointRunner` to match empirical resting-state FC.
# - **Amplitude shrinkage disclosure (Panel d)**: `auto_normalize=True` + `tanh` saturation produces substantial **derivative amplitude shrinkage** (`std(pred) / std(meas)` printed below), so out-of-sample `R²` and `RMSE` are reported alongside scale-invariant Pearson `r`.

# %%
res4 = k25.run_fig4_neural_ode_bonus(data, runs, res1)
print(
    f"NeuralODE (matched xi_p1[0] coupling, G={res4['g_nd']:.2f}):\n"
    f"  Stage-1 deriv r={np.median(res4['roi_r_s1']):.3f}, R²={res4['r2_s1']:.3f}, RMSE={res4['rmse_s1']:.3f}\n"
    f"  Stage-1+2 WB deriv r={np.median(res4['roi_r_s2']):.3f}, R²={res4['r2_s2']:.3f}, RMSE={res4['rmse_s2']:.3f}, "
    f"std_ratio={res4['std_ratio_s2']:.2f}x\n"
    f"  Held-out WB FC r={res4['fc_r_s2']:.3f} vs SINDy(p=1) FC r={res1['fc_sim_r']:.3f} | "
    f"median ROI={res4['sample_label']} (r={res4['sample_r']:.3f}), best={res4['best_label']} (r={res4['best_r']:.3f})"
)
fig4 = k25.plot_fig4_neural_ode_bonus(res4, res1)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Paper-matched preprocessing**: bandpass `[0.008, 0.1] Hz` + spectral derivative (`cutoff_freq=0.1`; derivative std `0.271 z/s` on sub-0001, printed in Section 1) now match paper Methods "Functional imaging data processing" and "Handling artifacts, noise, and physiological processes".
# - **Derivative `r` improves, but cubic `R²` is negative at `N = 4`**: moving from a scalar-gain fixed-SC BNM to constrained SINDy (`SindyBoldNetworkExpr`) raises held-out **Pearson `r`** (`0.426` for p=1 vs. `0.007` fixed-SC), yet **`SINDy (p = 3)` yields negative out-of-sample `R²`** (`-0.238` held-out; `-0.310` on the sub-0005 window) because cubic `x³` terms overshoot spikes at `|x| ∈ [2, 3]`, whereas linear `SINDy (p = 1)` avoids that overshoot (`R² = 0.087`).
# - **Fig. 5A hyperparameters, honestly selected**: sweeping the paper's **sparsity threshold × λ ∈ [0.06, 0.40]** with the paper's criteria (adj. `R² > 0.1` and EC–SC `r > 0.4`), **no grid point reaches EC–SC `r > 0.4` at `N = 6`**; the marker therefore selects `λ = 0.10`, threshold `0.010` as max EC–SC (`0.135`) among adj.-`R² > 0.1` points (adj. `R² = 0.116`, dynamics `r = 0.474`). Order sweep `p = 1..7` (paper maximum): held-out dynamics `r` decreases monotonically (`0.426 → 0.124`), **opposite to the paper's Fig. 5B trend** — a disclosed finite-sample effect at `N = 4` training subjects. `λ ≈ 0.21` (paper Methods: `-0.22`) still yields smooth decaying impulse responses without a multi-state post-stimulus undershoot.
# - **Honest finite-cohort separation (harmonized diagonal-free `α = 120.0`, full Eq. 7 `-λx`)**: at `N = 6`, `ACM` does **not** beat `Unsep` in either `WM` (`0.256 < 0.294`) or `SS` (`0.063 < 0.078`), reversing Paper Fig. 2C. In the cross-condition matrix (rows=train Rest/WM/StopSig × cols=eval), only **Rest** is self-specific (`0.318` diagonal = row max), while the StopSig-trained ODE generalizes best to held-out **Rest** (`0.332`); StopSig is a surrogate task (AOMIC-PIOP2), so Fig. 7B-style conclusions are indicative only. The compact LOSO ridge RT-decoding analog (paper Figs. 3B/C use Elastic Net) gives `WM: 0.264 (Unsep) vs. 0.095 (ACM)` and `SS: -0.092 vs. -0.128` — i.e., separation does **not** improve single-trial RT decoding at this scale. The 5-task classification/decoding metrics (Fig. 4C/D) remain omitted.
# - **`NeuralODE` bonus (matched `xi_p1[0]` coupling)**: slightly improves held-out derivative `r` (`0.433` vs. `0.426`) and `R²` (`0.113` vs. `0.087`) relative to `SINDy (p = 1)`, while whole-brain FC `r` is slightly **higher** (`0.625` vs. `0.615`); `tanh` saturation + MSE training still causes pronounced derivative amplitude shrinkage (`std_ratio = 0.59x`).
