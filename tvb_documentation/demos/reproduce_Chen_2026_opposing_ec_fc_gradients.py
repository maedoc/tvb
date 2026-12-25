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
# - **`HeterogeneousDecoBalloonExpr`**: Custom C++ `ExprVm` model implementing the **piecewise quadratic/ReLU surrogate Abbott–Chance firing-rate curve** (replacing the removable $0/0$ singularity of $u / (1 - e^{-du})$ on $|u| \le 0.1$ with $(d/12) u^2 + 0.5 u + 1/d$ and clamping high drive to $\max(0, u)$), inline single-pulse CCEP stimulation, and 3T HCP Balloon–Windkessel hemodynamics (`BALLOON_PRESETS["stephan2007_3t"]` rate convention: $\kappa = 0.65\text{ s}^{-1}, \gamma = 0.41\text{ s}^{-1}$).
# - **Connectivity transpose (`weights=sc.T`)**: TVB's `Linear` coupling computes $\sum_j W_{ij} S_j$, whereas the authors' BrainPy `DecoModel` computes `S @ sc` ($\sum_j S_j C_{ji}$). Passing `weights=sc.T` aligns afferent/efferent node conventions exactly.
# - **Inline pulse idiom (`node_idx`, `stim_target`, `t_ms`)**: Each node stores its integer index and local clock, firing `stim_amp / dt_step_ms` when `|node_idx - stim_target| < 0.25` and `t_ms ∈ [onset - 0.25, onset + 0.25)`. `backend.sweep(..., params={"model.stim_target": np.arange(68)}, device="cpu")` runs all 68 single-pulse CCEP trials in parallel inside one compiled C++ kernel.
# - **Scale & Data Disclosures**: Live resting-state TVB verification uses **`420 s` (`60 s` burn-in)** vs. the paper's `10 min` (`5 min` burn-in), accounting for the tiny difference `r_FC(BOLD) = 0.716` vs. `0.726`. In Fig. 5, the elevated mean FC (`0.56` vs. empirical `0.29`) is **inherited directly from the authors' released checkpoint** (`fcs_bold_26[13]` mean `0.552`, emp `0.291`), not a TVB discrepancy. The native BPTT recovery demo runs on a **12-node subnetwork** (`80 ms`) to fit comfortably inside the demo runtime.
#
# > **Data Availability Note**: All processed empirical DK-68 matrices (`prepare_SC_EC_FC.npz`) and the 26 retained two-stage A100 checkpoints (plus the single released hybrid $\alpha=0.75$ checkpoint) are loaded automatically from `Dr-Chen-Xiaoyu/EC-FC-BPTT-DecoModel`. Unshared ~4 GB 170-case sweep checkpoints and HCP-MMP-360 matrices are not publicly released.

# %% [markdown]
# ## 1. Data Loading, Connectome/Hierarchy Inspection & Empirical Controls (Figs. 1–2, Supp. S1/S2J/S3B/S20)
#
# We load the DK-68 structural/effective/functional connectomes, cortical hierarchy maps (`T1w/T2w`, `PV`, `SST`, `FC grad`), and 26 retained two-stage checkpoints, then inspect empirical edge-level and node-level opposing gradients.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.analyzers import fcd as fcd_analyzer
from tvb.simulator import backend, integrators, monitors
from tvb.simulator.fit import AdamWOptimizer, FitParameter, FitProblem, TrajectoryTarget
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra
from paper_reproductions import chen2026 as ch, data_utils

data = data_utils.load_chen_dataset()
sc, emp_ec, emp_fc = data["sc"], data["emp_ec"], data["emp_fc"]
opt_idx = int(data["opt_idx"])
print(
    f"Loaded DK-68 SC={sc.shape}, EC={emp_ec.shape}, FC={emp_fc.shape} | "
    f"hierarchy maps={data['hierarchy_ids']} | 26 retained models | "
    f"optimal idx={opt_idx} (r_EC={data['r_ec_26'][opt_idx]:.3f}, "
    f"r_FC={data['r_fc_26'][opt_idx]:.3f}, ckpt FC mean={np.nanmean(data['fcs_bold_26'][opt_idx]):.3f})"
)

fig_1 = ch.plot_fig1_empirical_edges(data)
plt.show()

fig_2 = ch.plot_fig2_empirical_hierarchy(data)
plt.show()

fig_s_emp = ch.plot_supp_empirical_controls(data)
plt.show()

# %% [markdown]
# ## 2. Explicit TVB Model, `mosaic` Subnetwork, Stimulus & BPTT `FitProblem` Setup
#
# We build `HeterogeneousDecoBalloonExpr` explicitly, verify C++ `ExprVm` vs. NumPy `dfun` parity, wire the 68-node cortical `Subnetwork` with `weights=sc.T` (matching BrainPy's `S @ sc` convention), and inspect the inline single-pulse CCEP stimulus parameters and `FitProblem` setup used for native reverse-mode BPTT recovery.

# %%
m = ch.HeterogeneousDecoBalloonExpr(
    G=np.array([float(data["G_26"][opt_idx])]),
    w=data["w_26"][opt_idx].copy(),
    I_bg=data["I_26"][opt_idx].copy(),
    node_idx=np.arange(sc.shape[0], dtype=np.float64),
    stim_target=np.array([0.0]),
    dt_step_ms=np.array([0.5]),
)
x0_parity = ch._make_ic(np.full(1, 0.25)).astype(np.float64)
diff = data_utils.verify_exprvm_parity(ch.HeterogeneousDecoBalloonExpr(), x0_parity, np.zeros((1, 1)))
# Multi-node 1D (68,) parameter shape check against (6, 68, 1) state slices
x0_68 = ch._make_ic(np.full(sc.shape[0], 0.25)).astype(np.float64)
d_68_1d = m.dfun(x0_68, np.zeros((1, sc.shape[0], 1)))
assert d_68_1d.shape == x0_68.shape and np.all(np.isfinite(d_68_1d))
print(f"HeterogeneousDecoBalloonExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e}; 68-node 1D param shape={d_68_1d.shape})")

# Explicit 68-node mosaic wiring preview with transposed SC weights
sn_preview = Subnetwork(
    name="ctx",
    model=m,
    scheme=integrators.EulerDeterministic(dt=0.5),
    nnodes=sc.shape[0],
    monitors=[monitors.TemporalAverage(period=0.5)],
)
sn_preview.projections = [intra(sn_preview, "S", "S", weights=sc.T, coupling=Linear(a=1.0))]
ns_preview = NetworkSet(subnets=[sn_preview]).configure()
print(
    f"Mosaic NetworkSet configured: {ns_preview.subnets[0].nnodes} nodes | "
    f"projection weight shape={ns_preview.subnets[0].projections[0].weights.shape} | "
    f"monitors={[type(mon).__name__ for mon in ns_preview.subnets[0].monitors]}"
)

# %% [markdown]
# ## 3. Live TVB C++ Verification, 68-Trial `backend.sweep` EC & Native BPTT Recovery (Figs. 3, 5 & Supp. S7–S8, S13)
#
# - `run_optimal_tvb_verification` launches all 68 CCEP trials via `backend.sweep(..., params={"model.stim_target": np.arange(68)}, device="cpu")` and runs a `420 s` (`60 s` burn-in) stochastic resting-state run using `tvb.analyzers.fcd.compute_fc`.
# - `run_tvb_bptt_recovery_demo` recovers heterogeneous regional $w_i$ on a 12-node cortical subnetwork (`stim_onset_ms = 10.0 ms` inside the `80 ms` window) via `FitProblem` + `TrajectoryTarget` + `AdamWOptimizer` through the C++ `ExprVm` adjoint.
# - **FC mean offset note**: Fig. 5 panel `D` shows elevated mean FC (`~0.56` vs. empirical `0.29`), inherited directly from the authors' released checkpoint `opt_idx=13` (`0.552`).

# %%
opt_tvb = ch.run_optimal_tvb_verification(data)
print(
    f"Live TVB C++ optimal model ({opt_tvb['ec']['backend']}): "
    f"r_EC={opt_tvb['r_ec']:.3f}, r_FC(BOLD)={opt_tvb['r_fc_bold']:.3f}, "
    f"r_FC(S)={opt_tvb['r_fc_neural']:.3f} | "
    f"FC mean={np.nanmean(opt_tvb['fc']['fc_bold']):.3f} (emp={np.nanmean(emp_fc):.3f})"
)
bptt_res = ch.run_tvb_bptt_recovery_demo(sc)
print(f"Native TVB C++ BPTT recovery of heterogeneous w_i (12 nodes): r={bptt_res['r_recovery']:.3f}")
fig_3 = ch.plot_fig3_pipeline_and_bptt(opt_tvb, bptt_res)
plt.show()

fig_5 = ch.plot_fig5_optimal_tvb_connectomes(data, opt_tvb)
plt.show()

# %% [markdown]
# ## 4. Two-Stage Ensemble & Emergent Parameter Hierarchy (Figs. 4 & 6)
#
# All 26 retained two-stage models achieve `r_EC > 0.6` and `r_FC > 0.6` while exhibiting emergent hierarchy alignment (`w_i`, `I_i`, `σ_i` vs. `T1w/T2w`, `PV`, `SST`). Panel `4A` omits the homogeneous bifurcation curve from the paper for clarity (see Chen et al. Fig. 4A). In Fig. `6C`, the released hybrid $\alpha = 0.75$ checkpoint is a single run (diamonds), not a multi-seed distribution.

# %%
fig_4 = ch.plot_fig4_two_stage_ensemble(data)
plt.show()

fig_6 = ch.plot_fig6_parameter_hierarchy(data)
plt.show()

# %% [markdown]
# ## 5. Linearized Analytical Theory & 50-Node Toy Mechanism (Fig. 7)
#
# Linearizing around the deterministic steady state $S^*$ yields closed-form EC ($-J^{-1}$) and FC (continuous Lyapunov equation). Note that in panels `7D–E`, a single nearly saturated/silent parcel sits isolated near the origin and pulls the OLS regression line slightly.

# %%
theory_res = ch.compute_analytical_theory(data)
toy_res = ch.run_toy_50node_model()
print(
    f"Analytical vs sim (mean across 26): EC r={np.nanmean(theory_res['r_ec_sim']):.3f}, "
    f"FC(BOLD) r={np.nanmean(theory_res['r_fcb_sim']):.3f}, FC(S) r={np.nanmean(theory_res['r_fcn_sim']):.3f}"
)
fig_7 = ch.plot_fig7_analytical_and_toy(theory_res, toy_res)
plt.show()

# %% [markdown]
# ## 6. Homogeneous Limit, Regime-Dependent Gradient Perturbation & Multistability (Fig. 8 & Supp. S12, S18)
#
# Following paper Fig. 8A, each step applies $(w_p, I_p, \sigma_p) = (w + 8\,\text{frac}\cdot h,\; I - 1\,\text{frac}\cdot h,\; 1 + 1\,\text{frac}\cdot h)$ across retained homogeneous baseline parameters.
# - **Why does Fig. 8B `r(h, EC NS aff.)` split into opposite branches?** Color-coding by baseline background current $I$ reveals clean **regime dependence**: low-activity baselines ($I = 0.5$, $S^* \approx 0.01\text{–}0.04$) yield strongly negative correlations (`≈ -0.60`), intermediate baselines ($I = 1.5$) stay near zero (`≈ 0.0`), and active baselines ($I = 3.0$, $S^* \approx 0.11\text{–}0.46$) yield positive correlations (`+0.13` to `+0.59`). Averaging blindly across regimes cancels the opposing slopes!
# - **Supp. Fig. S18 multistability**: Comparing equilibria from $S_0 = 0.01$ vs. $S_0 = 0.99$ shows that `2 / 26` retained checkpoints (typically indices `8` and `10`) are strongly bistable ($\max_i |S^*_{\text{high}} - S^*_{\text{low}}| > 0.95$), meaning linearizing from $S_0 = 1.0$ selects their upper branch.

# %%
homo_res, pert_res = ch.run_homogeneous_and_perturbation_study(data)
fig_8 = ch.plot_fig8_heterogeneity_perturbation(homo_res, pert_res)
plt.show()

s18_res = ch.run_multistability_check(data)
gaps = np.abs(s18_res["s_high"] - s18_res["s_low"]).max(axis=1)
bistable_idx = s18_res["indices"][gaps > 0.5]
print(f"Strongly bistable checkpoints (gap > 0.5): {len(bistable_idx)}/{len(gaps)} -> indices {bistable_idx.tolist()}")
fig_s18 = ch.plot_supp_s18_multistability(s18_res)
plt.show()
