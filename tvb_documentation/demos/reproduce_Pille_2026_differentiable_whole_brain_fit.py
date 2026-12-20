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
# # Reproducing Pille et al. (2026) (`TVB-Optim`): Differentiable Whole-Brain Parameter Estimation in Native TVB C++
#
# **Citation**: Pille, M., Martin, L., Richter, E., Perdikis, D., Schirner, M., & Ritter, P. (2026).
# *Fast and easy whole-brain network model parameter estimation with automatic differentiation*.
# **Communications AI & Computing**, 1:28.
# DOI: [10.1038/s44488-026-00026-8](https://doi.org/10.1038/s44488-026-00026-8).
#
# **Data Citation**: Population-averaged HCP Young Adult (`n = 650`) Desikan–Killiany 84-region structural/functional connectomes and MNI atlas, EBRAINS Knowledge Graph,
# DOI: [10.25493/7T29-SSP](https://doi.org/10.25493/7T29-SSP) (CC-BY-SA 4.0). Mirror provenance: `virtual-twin/tvboptim` EBRAINS mirror bundled via `data_utils.load_pille2026_dataset()`.
#
# ## Functional Parity: `TVB-Optim` (JAX) vs. Native `tvb_library` (C++ / `ExprVm` / `mosaic`)
#
# | Capability in Pille et al. (2026) | Native `tvb_library` Equivalent |
# |---|---|
# | Differentiable BNM simulation | `mosaic.NetworkSet` + compiled C++ `IrRunner` / `ExprVm` |
# | Custom multi-channel models (`ReducedWongWangEIB`) | `models.Model` subclass with `state_variable_dfuns` (`ExprVm`) |
# | Global / Regional / Connectivity parameters | `FitParameter(path)` / `per_node=True` / `weight_mode="multiplicative"` |
# | Constraints (`BoundedParameter`, `PositiveParameter`) | `SigmoidBox`, `Softplus`, `Log`, `Simplex`, `Identity` |
# | Losses ($\mathcal{L}_{\text{FC}}^{\rho_P}$, $\mathcal{L}_{\text{FC}}^{\text{RMSE}}$, $\mathcal{L}_{\text{FCD}}$, $\mathcal{L}_{\text{S}}^{\rho_P}$) | `FeatureTarget(..., loss="pearson" / "rmse" / "mse")` |
# | Optimizers (`Adam`, `AdaBelief`, `RMSProp`) | `AdamWOptimizer`, `AdaBeliefOptimizer`, `RMSPropOptimizer`, `ScipyOptimizer` |
# | Parallel exploration (`GridAxis`, Sobol, random) | `backend.sweep(..., grid=True/False)` + `sample_parameter_space` |
# | Stability (`adiabatic_scan`, Benettin $\lambda_{\max}$) | `fit.adiabatic_scan`, `fit.maximum_lyapunov_exponent` |
# | Local identifiability (Hessian eigenspectrum) | `fit.analyze_identifiability` |
# | **Beyond TVB-Optim**: differentiable conduction delays | `FitParameter("conduction_speed")` via `CubicHermite` interpolation |
# | **Beyond TVB-Optim**: Bayesian posteriors & shooting | `StanPathfinderSampler`, `StanLaplaceSampler`, `StanNutsSampler`, `ShootingProblem` |
#
# ## Paper vs. Demo Scale Comparison
#
# To keep every cell runnable on a single CPU in `< 90 s` total, this notebook uses shortened horizons and fewer optimization steps while running the exact same C++ `ExprVm`/BPTT code paths:
#
# | Experiment | Paper (`TVB-Optim` GPU) | This CPU Demo | Surrogate / Simplification |
# |---|---|---|---|
# | Fig. 2 Global RWW ($N_\theta = 2$) | $T_{\text{sim}} \approx 180$ s, fine grid, many starts | $T_{\text{sim}} = 18$ s (`dt = 4 ms`, `4,500` steps, `900` burn-in), `14×14` grid, `4` starts × `6` steps | `fcd_wasserstein` MSE quantiles aligned between sweep & `FitProblem` |
# | Fig. 3 Regional JR ($N_\theta = 168$) | Long MEG window, multi-seed | `2.2` s (`dt = 1 ms`, `2,200` steps, `600` burn-in), `2` runs × `12` steps | `SubSample(10 ms)` used consistently in sweep & `FitProblem` |
# | Fig. 4 EI-Tuning vs. AdaBelief ($N_\theta = 14{,}028$) | Long BOLD window, dozens of reps & steps | `12.96` s (`dt = 4 ms`, `3,240` steps, `720` burn-in), `2` reps × `8` steps | Both record step `0` (initial loss) fairly before update 1 |
# | Fig. 5 Multimodal Hopf ($N_\theta = 169$) | Long BOLD + MEG, `Difference` + delays | `22` s (`dt = 2 ms`, `11,000` steps, `3,500` burn-in), `10` RMSProp steps | Zero-delay `Difference(a=G)` (delays omitted; see note below) |
# | Fig. 6 Benchmarks & AD scaling | Multi-backend GPU/CPU | DK-84 `80` ms (`dt = 0.1 ms`, `σ = 10⁻⁴`), `N_θ ∈ {1, 84, 7056, 14028}` | `JR (Linear)` + `JR (Sigm.)` separated; theoretical forward-mode line |
#
# ### Key Numerical & Parameterization Notes
# - **`default_compensated_f32 = True`**: Enables Kahan/compensated float32 accumulation inside C++ `ExprVm` sweeps and adjoint loops, preventing catastrophic cancellation during long integrations.
# - **L'Hôpital guard**: Near $u = 0$, the Wong–Wang transfer function $u / (1 - e^{-\alpha u})$ hits $0/0$ with ill-conditioned float32 gradients; `where(abs(u) < 1e-4, 1/alpha, ...)` restores exact finite value and derivative.
# - **`weight_mode="multiplicative"`**: Optimizes positive edge multipliers $m_{ij} \ge 0$ applied to the fixed SC template ($W_{ij}^{\text{eff}} = m_{ij} W_{ij}^{\text{SC}}$), preserving anatomical sparsity.
# - **`SigmoidBox` / `Softplus` bijectors**: Unconstrained optimizer variables $z \in \mathbb{R}$ map smoothly to bounded intervals (`SigmoidBox` for $\omega_i \in [4, 16]$ Hz) or strictly positive domains (`Softplus` for $J_i, m_{ij} > 0$).
# - **`CubicHermite` delay interpolation**: Smoothly interpolates the delay ring buffer at continuous lags $d_{ij} = L_{ij} / v_c$, making conduction speed $v_c$ differentiable under reverse-mode BPTT.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, pille2026 as p26

data = data_utils.load_pille2026_dataset()
print(
    f"DK-84 SC: {data['sc'].shape} | FC: {data['emp_fc'].shape} | "
    f"FCD bins: {len(data['fcd_midpoints'])} | Target MEG range: "
    f"[{data['target_meg_freqs'].min():.2f}, {data['target_meg_freqs'].max():.2f}] Hz"
)

m_rww = p26.ReducedWongWangExpr()
diff_rww = data_utils.verify_exprvm_parity(m_rww, np.array([[0.25]]), np.zeros((1, 1)))
assert diff_rww < 1e-6, f"ReducedWongWangExpr parity failed: {diff_rww}"
m_eib = p26.ReducedWongWangEIBExpr()
diff = data_utils.verify_exprvm_parity(m_eib, np.array([[0.15], [0.10]]), np.zeros((2, 1)))
assert diff < 1e-6, f"ExprVm parity failed: {diff}"
print(
    f"C++ ExprVm parity verified: ReducedWongWangExpr={diff_rww:.2e}, "
    f"ReducedWongWangEIBExpr={diff:.2e}"
)

# %% [markdown]
# ## 1. Normative HCP-650 DK-84 Dataset & Synthetic MEG Hierarchy (Paper Figs. 8, 9, 10)
#
# Structural connectivity, white-matter tract lengths, resting-state empirical FC, the FCD distribution, and the distance-to-visual-cortex (`L.LOG` / `R.LOG`) synthetic peak-frequency gradient (Eq. 6: `11 Hz` visual cortex down to `7 Hz` frontal poles).

# %%
fig_data = p26.plot_normative_dataset(data)
plt.show()

# %% [markdown]
# ## 2. Global Parameters ($N_\theta = 2$): Exploration + Gradient Refinement (Paper Fig. 2a–g)
#
# We sweep $(G, w)$ in parallel across the 84-region `ReducedWongWang` network via `backend.sweep`, revealing the negative-correlation FC ridge and FCD landscape.
# Comparing random-start `AdamWOptimizer` against exploration-guided `AdamWOptimizer` highlights how coarse exploration avoids multimodal local minima and reduces wall time; `analyze_identifiability` quantifies the local Hessian conditioning at the optimum.

# %%
res_fig2 = p26.run_fig2_global_rww(data)
print(f"Best FC r={res_fig2['rho_fc']:.3f} | {res_fig2['ident'].summary()}")
fig2 = p26.plot_fig2_global_rww(res_fig2, data)
plt.show()

# %% [markdown]
# ## 3. Regional Parameters ($N_\theta = 168$): MEG Peak-Frequency Gradient (Paper Fig. 3a–d)
#
# Optimizing region-specific synaptic rate parameters $(a_i, b_i)$ across all 84 regions of the delayed `JansenRit` network reproduces the posterior-to-anterior frequency hierarchy while exposing the positively correlated $(a, b)$ degeneracy manifold across independent runs.

# %%
res_fig3 = p26.run_fig3_regional_jr(data)
print(
    f"Peak-freq Spearman r_S={res_fig3['rs_freq']:.3f} | "
    f"cross-run median r_S: a={res_fig3['rs_a_med']:.3f}, b={res_fig3['rs_b_med']:.3f}"
)
fig3 = p26.plot_fig3_regional_jr(res_fig3, data)
plt.show()

# %% [markdown]
# ## 4. Connectivity-Scale Parameters ($N_\theta = 14,028$): EI-Tuning vs. `AdaBeliefOptimizer` (Paper Fig. 4a–n)
#
# On the two-population `ReducedWongWangEIBExpr` model (`84 × 83 × 2 + 84 = 14,028` free parameters), we compare heuristic EI-Tuning (FIC + EIB updates) against reverse-mode C++ BPTT with `AdaBeliefOptimizer` minimizing $\mathcal{L}_{\text{EI}} = \mathcal{L}_{\text{FC}}^{\text{RMSE}} + \lambda \mathcal{L}_{\text{FIC}}$ (Eq. 1) and the extended FCD-constrained loss $\mathcal{L}_{\text{EI}}^+$ (Eq. 3).

# %%
res_fig4 = p26.run_fig4_connectivity_ei(data)
print(
    f"N_theta={res_fig4['n_params']:,} | Best FC rho: "
    f"EI-Tuning={res_fig4['ei_best']['rho']:.3f}, "
    f"AdaBelief={res_fig4['ab_best']['rho']:.3f}, "
    f"AdaBelief+FCD={res_fig4['fcd_best']['rho']:.3f}"
)
fig4 = p26.plot_fig4_connectivity_ei(res_fig4, data)
plt.show()

# %% [markdown]
# ## 5. Multimodal & Multiscale Optimization ($N_\theta = 169$): `SupHopf` + `RMSPropOptimizer` (Paper Fig. 5a–d)
#
# Using `RMSPropOptimizer`, we jointly fit regional bifurcation parameters $a_i$ (`84`), natural frequencies $\omega_i$ (`84`, bounded via `SigmoidBox`), and global diffusive `Difference(a=G)` coupling strength $G$ (`1`, matching Pille et al. Table 1; **zero axonal delay** is used here because `150 mm / 3 mm/ms = 50 ms` lags scramble `10 Hz` alpha phase sync and lengthen adjoint runtime) to slow BOLD FC and fast neural peak-frequency gradients simultaneously.

# %%
res_fig5 = p26.run_fig5_multimodal_hopf(data)
print(
    f"N_theta={res_fig5['n_params']} | BOLD FC rho_P={res_fig5['rho_fc']:.3f} | "
    f"Peak-freq rho_P={res_fig5['rho_f']:.3f}, r_S={res_fig5['rs_f']:.3f}"
)
fig5 = p26.plot_fig5_multimodal_hopf(res_fig5, data)
plt.show()

# %% [markdown]
# ## 6. Computational Performance & $O(1)$ Reverse-Mode AD Scaling (Paper Fig. 6a–f)
#
# We benchmark TVB's compiled C++ backend against Python `ReferenceBackend` across 10 neural mass models on the DK-84 network (with and without axonal delays), measure parallel sweep scaling, and verify near-constant reverse-mode C++ BPTT cost from `1` to `14,028` free parameters.

# %%
res_fig6 = p26.run_fig6_performance_benchmarks(data)
print(
    f"Median C++/Python speedup: no-delay={np.median(res_fig6['ratio_nodel']):.1f}x, "
    f"delayed={np.median(res_fig6['ratio_del']):.1f}x | "
    f"Reverse-mode ratio (1→14,028): {res_fig6['rev_norm'][0]:.2f}x → {res_fig6['rev_norm'][-1]:.2f}x"
)
fig6 = p26.plot_fig6_performance_benchmarks(res_fig6)
plt.show()

# %% [markdown]
# ## 7. Stability, Sobol QMC & Differentiable Conduction Velocity (`CubicHermite` AD)
#
# Concluding with the Methods utilities (pp. 7, 14–15) plus a key capability beyond discrete-history JAX indexing:
# - **Adiabatic scan & Benettin $\lambda_{\max}$** across the `SupHopf` bifurcation (a tiny `σ = 0.005` floor during the scan eliminates fixed-point dead-lag so forward and backward branches match cleanly without fake hysteresis; $\lambda_{\max}$ uses the deterministic oscillator).
# - **Sobol QMC vs. random sampling** via `sample_parameter_space`.
# - **Continuous `CubicHermite` conduction-velocity optimization** (`FitParameter("conduction_speed")` with full-waveform `TrajectoryTarget`), resolving the non-differentiable delay-history limitation noted in Pille et al. (2026) Discussion (p. 8).

# %%
res_fig7 = p26.run_fig7_stability_and_delay_ad(data)
print(f"CubicHermite conduction-speed fit: 1.60 → {res_fig7['cv_final']:.3f} mm/ms (target 3.000)")
fig7 = p26.plot_fig7_stability_and_delay_ad(res_fig7)
plt.show()
