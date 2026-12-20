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
# # Reproducing Chen et al. (2026): Opposing Cortical Gradients in Resting-State FC and Stimulation-Derived EC
#
# **Citation**: Chen, X., Feng, Y., Yang, B., Li, S., & Zhou, D. (2026).
# *A dynamical mechanism for opposing cortical gradients in resting-state functional and stimulation-derived effective connectomes*.
# **bioRxiv**. DOI: [10.64898/2026.11.24.768811](https://doi.org/10.64898/2026.11.24.768811).
#
# ## Scientific Motivation
# Using group-level HCP resting-state fMRI functional connectivity (FC) and F-TRACT intracranial single-pulse stimulation effective connectivity (EC) on the 68-region Desikan–Killiany cortex, Chen et al. reveal a striking **opposing cortical gradient**: regional **EC node strength** (mean response to stimulation) *increases* along the sensory–association hierarchy, whereas **FC node strength** *decreases* ($r = -0.568$).
#
# By relaxing local recurrent strength $w_i$ to negative values (net feedback inhibition / **Global Balanced Amplification**) and optimizing $(G, w_i, I_i, \sigma_i)$ independently across all 68 regions, a differentiable reduced Wong–Wang–Deco mean-field model explains both connectomes simultaneously:
# - **Increasing $w_i$ (with compensating decrease in $I_i$)** slows local decay and amplifies evoked responses (higher EC NS along the hierarchy).
# - **Increasing intrinsic noise $\sigma_i$** decouples spontaneous resting-state fluctuations while leaving EC unchanged (lower FC NS along the hierarchy).
#
# ## TVB `ExprVm`, `mosaic`, `backend.sweep`, and `tvb.simulator.fit` Architecture
# - **`HeterogeneousDecoBalloonExpr`**: Custom C++ `ExprVm` model implementing the **piecewise quadratic/ReLU surrogate Abbott–Chance firing-rate curve** (replacing the removable $0/0$ singularity of $u / (1 - e^{-du})$ on $|u| \le 0.1$ with the smooth quadratic $(d/12) u^2 + 0.5 u + 1/d$ and clamping the high-drive asymptote to $\max(0, u)$ so forward and reverse-mode BPTT derivatives stay finite), inline single-pulse CCEP stimulation, and 3T HCP Balloon–Windkessel hemodynamics.
# - **Connectivity transpose (`weights=sc.T`)**: TVB's `Linear` coupling computes $\sum_j W_{ij} S_j$, whereas the authors' BrainPy `DecoModel` computes the row-vector product `S @ sc` ($\sum_j S_j C_{ji}$). Passing `weights=sc.T` aligns afferent/efferent node conventions exactly.
# - **Negative $w_i$ and $I_i$ compensation**: Allowing $w_i < 0$ turns self-coupling into net local feedback inhibition (**Global Balanced Amplification**). Whenever $w_i$ is shifted by $\Delta w_i$ while shifting $I_i \to I_i - J_N S_i^* \Delta w_i$, the deterministic equilibrium $S^*$ is unchanged while the Jacobian diagonal and evoked amplification change.
# - **Inline pulse idiom (`node_idx`, `stim_target`, `t_ms`)**: Instead of allocating a separate stimulus object per trial, each node stores its integer index `node_idx` and a clock state `t_ms`, firing `stim_amp / dt_step_ms` when `|node_idx - stim_target| < 0.25` and `t_ms ∈ [onset - 0.25, onset + 0.25)`. `backend.sweep(params={"model.stim_target": np.arange(68)}, grid=False)` then runs all 68 single-pulse CCEP trials in parallel inside a single compiled C++ kernel.
# - **12-node BPTT recovery scope**: Native reverse-mode autodiff (`FitProblem` + `AdamWOptimizer`) recovers heterogeneous regional $w_i$ directly through the C++ `ExprVm` integrator on a **12-node cortical subnetwork** (80 ms trajectory) to stay well within the `<90 s` demo runtime; the full 68-node two-stage ensemble shown in Figs. 4–6 uses the authors' released A100 checkpoints.
#
# > **Data Availability Note**: All processed empirical DK-68 matrices (`prepare_SC_EC_FC.npz`) and the 26 retained two-stage A100 checkpoints (plus the **single released hybrid $\alpha=0.75$ checkpoint**, shown as diamonds in Fig. 6C rather than a multi-seed distribution) are loaded automatically from the authors' public GitHub repository (`Dr-Chen-Xiaoyu/EC-FC-BPTT-DecoModel`). The remaining unshared ~4 GB 170-case A100 sweep checkpoints (Supp. Figs. S4–S5, S9, S15–S17) and external HCP-MMP-360 parcellation matrices (S2D–F) are not publicly released.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import chen2026 as ch, data_utils

data = data_utils.load_chen_dataset()
print(f"Loaded DK-68 SC/EC/FC | 26 retained models | optimal idx = {data['opt_idx']} (r_EC={data['r_ec_26'][data['opt_idx']]:.3f}, r_FC={data['r_fc_26'][data['opt_idx']]:.3f})")

# %%
m = ch.HeterogeneousDecoBalloonExpr()
x0 = ch._make_ic(np.full(1, 0.25)).astype(np.float64)
diff = data_utils.verify_exprvm_parity(m, x0, np.zeros((1, 1)))
print(f"HeterogeneousDecoBalloonExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# %% [markdown]
# ## 1. Empirical Edge-Level and Node-Level Divergence (Figs. 1, 2 & Supp. S1, S2J, S3B, S20)

# %%
fig_1 = ch.plot_fig1_empirical_edges(data)
plt.show()

# %%
fig_2 = ch.plot_fig2_empirical_hierarchy(data)
plt.show()

# %%
fig_s_emp = ch.plot_supp_empirical_controls(data)
plt.show()

# %% [markdown]
# ## 2. Live TVB C++ Verification, 68-Trial `backend.sweep` EC, and Native BPTT Recovery (Figs. 3, 5 & Supp. S7–S8, S13)

# %%
opt_tvb = ch.run_optimal_tvb_verification(data)
print(f"Live TVB C++ optimal model ({opt_tvb['ec']['backend']}): r_EC={opt_tvb['r_ec']:.3f}, r_FC(BOLD)={opt_tvb['r_fc_bold']:.3f}, r_FC(S)={opt_tvb['r_fc_neural']:.3f}")
bptt_res = ch.run_tvb_bptt_recovery_demo(data["sc"])
print(f"Native TVB C++ BPTT recovery of heterogeneous w_i: r={bptt_res['r_recovery']:.3f}")
fig_3 = ch.plot_fig3_pipeline_and_bptt(opt_tvb, bptt_res)
plt.show()

# %%
fig_5 = ch.plot_fig5_optimal_tvb_connectomes(data, opt_tvb)
plt.show()

# %% [markdown]
# ## 3. Two-Stage Ensemble & Emergent Parameter Hierarchy (Figs. 4 & 6)

# %%
fig_4 = ch.plot_fig4_two_stage_ensemble(data)
plt.show()

# %%
fig_6 = ch.plot_fig6_parameter_hierarchy(data)
plt.show()

# %% [markdown]
# ## 4. Linearized Analytical Theory & 50-Node Toy Mechanism (Fig. 7)

# %%
theory_res = ch.compute_analytical_theory(data)
toy_res = ch.run_toy_50node_model()
print(f"Analytical vs sim (mean across 26): EC r={np.nanmean(theory_res['r_ec_sim']):.3f}, FC(BOLD) r={np.nanmean(theory_res['r_fcb_sim']):.3f}, FC(S) r={np.nanmean(theory_res['r_fcn_sim']):.3f}")
fig_7 = ch.plot_fig7_analytical_and_toy(theory_res, toy_res)
plt.show()

# %% [markdown]
# ## 5. Homogeneous Limit, Gradient Perturbation & Multistability (Fig. 8 & Supp. S12, S18)
#
# Following paper Fig. 8A, each step applies the opposing gradient perturbation $(w_p, I_p, \sigma_p) = (w + 8\,\text{frac}\cdot h,\; I - 1\,\text{frac}\cdot h,\; 1 + 1\,\text{frac}\cdot h)$ across retained homogeneous baseline parameters. Supp. Fig. S12B–C show the resulting homogeneous EC–FC node-strength correlation `r_ns`, and Supp. Fig. S18 checks equilibrium basin gaps across **all 26** retained two-stage models from $S_0 = 0.01$ vs. $S_0 = 0.99$.

# %%
homo_res, pert_res = ch.run_homogeneous_and_perturbation_study(data)
fig_8 = ch.plot_fig8_heterogeneity_perturbation(homo_res, pert_res)
plt.show()

# %%
s18_res = ch.run_multistability_check(data)
fig_s18 = ch.plot_supp_s18_multistability(s18_res)
plt.show()
