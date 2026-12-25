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
# | Losses ($\mathcal{L}_{\text{FC}}^{\rho_P}$, $\mathcal{L}_{\text{FC}}^{\text{RMSE}}$, $\mathcal{L}_{\text{FCD}}$, $\mathcal{L}_{\text{S}}^{\rho_P}$) | `FeatureTarget(..., loss="pearson" / "rmse" / "mse")`, `PSDPearsonTarget`, `CustomTarget` |
# | Optimizers (`Adam`, `AdaBelief`, `RMSProp`) | `AdamWOptimizer`, `AdaBeliefOptimizer`, `RMSPropOptimizer`, `ScipyOptimizer` |
# | Parallel exploration (`GridAxis`, Sobol, random) | `backend.sweep(..., grid=True/False, device="cpu")` + `sample_parameter_space` |
# | Stability (`adiabatic_scan`, Benettin $\lambda_{\max}$) | `fit.adiabatic_scan`, `fit.maximum_lyapunov_exponent` |
# | Local identifiability (Hessian eigenspectrum) | `fit.analyze_identifiability` |
# | **Beyond TVB-Optim**: differentiable conduction delays | `FitParameter("conduction_speed")` via `CubicHermite` interpolation |
# | **Beyond TVB-Optim**: Bayesian posteriors & shooting | `StanPathfinderSampler`, `StanLaplaceSampler`, `StanNutsSampler`, `ShootingProblem` |
#
# ## Paper vs. Demo Scale Comparison & Substitutions
#
# To keep every cell runnable on a single CPU in `~3.5–4 min` total (`222.56 s` measured), this notebook uses shortened horizons and fewer optimization steps while running the exact same C++ `ExprVm`/BPTT code paths:
#
# | Experiment | Paper (`TVB-Optim` GPU) | This CPU Demo | Surrogate / Discrepancy Disclosure |
# |---|---|---|---|
# | Fig. 2 Global RWW ($N_\theta = 2$) | $T_{\text{sim}} = 10$ min (`600 s`), $c = 1$ m/s, $\mathcal{N}(0, 0.01)$ (Table 1) | $T_{\text{sim}} = 18$ s (`dt = 4 ms`, `4,500` steps, `900` burn-in), `14×14` grid, `4` starts × `6` steps | Zero axonal delay (matching author `RWW.ipynb`, not Table 1's $c=1$ m/s); noise $\sigma = 0.003$ vs. Table 1 $\mathcal{N}(0, 0.01)$; `fcd_wasserstein` MSE quantiles aligned between sweep & `FitProblem` |
# | Fig. 3 Regional JR ($N_\theta = 168$) | Long MEG window, Cauchy-PSD Pearson loss (Eq. 12) | `2.6` s (`dt = 1 ms`, `2,600` steps, `600` burn-in, `df = 0.50 Hz`), `2` runs × `12` steps | Eq. (12) Cauchy-PSD Pearson loss on bipolar EEG/MEG proxy `y1 - y2` via `CustomTarget` (since `PSDPearsonTarget` accepts a single integer `voi`); `SubSample(10 ms)` aligned with sweep grid |
# | Fig. 4 EI-Tuning vs. AdaBelief ($N_\theta = 14{,}028$) | Long BOLD window (`10 min`), $c = 3$ m/s (Table 1), Eq. 2 writes $4$ Hz | `12.96` s (`dt = 4 ms`, `3,240` steps, `720` burn-in), `2` reps × `8` steps | Zero axonal delay (vs. Table 1 $c = 3$ m/s); shared `x0 = 0.001` initial state; targets gating variable $S_e^* = 0.25$ ($\approx 5.20$ Hz steady-state $r_e$), matching `EI_Tuning.ipynb` rather than Eq. 2's $4$ Hz ($S_e^* = 0.204$) |
# | Fig. 5 Multimodal Hopf ($N_\theta = 169$) | Long BOLD + MEG, `Difference` + $c = 3$ m/s (Table 1), Eq. 12 | `22` s (`dt = 2 ms`, `11,000` steps, `3,500` burn-in), `10` RMSProp steps | Zero-delay `Difference(a=G)` (matching `Hopf_Pareto_ParallelOpt.ipynb`, not Table 1's $c=3$ m/s); $\omega_i$ initialized at `target_f` (disclosed); native `PSDPearsonTarget` with Cauchy PSD templates (Eq. 12) |
# | Fig. 6 Benchmarks & AD scaling | Multi-backend GPU/CPU | DK-84 `80` ms (`dt = 0.1 ms`, `σ = 10⁻⁴`), `N_θ ∈ {1, 84, 7056, 14028}` | `JR (Linear)` + `JR (Sigm.)` separated; theoretical forward-mode line |
#
# ### Key Numerical & Parameterization Notes
# - **`default_compensated_f32 = True`**: Enables Kahan/compensated float32 accumulation inside C++ `ExprVm` sweeps and adjoint loops, preventing catastrophic cancellation during long integrations.
# - **L'Hôpital guard**: Near $u = 0$, the Wong–Wang transfer function $u / (1 - e^{-\alpha u})$ hits $0/0$ with ill-conditioned float32 gradients; `where(abs(u) < 1e-4, 1/alpha, ...)` restores exact finite value and derivative.
# - **`weight_mode="multiplicative"`**: Optimizes positive linear edge multipliers $\theta_{ij} \ge 0$ applied to the fixed SC template ($W_{ij}^{\text{eff}} = \theta_{ij} W_{ij}^{\text{SC}}$), initialized at $\theta_{ij} = 1$, preserving anatomical sparsity (distinct from `weight_mode="log_scale"`, which computes $W_0 \exp(\delta)$).
# - **`SigmoidBox` / `Softplus` bijectors**: Unconstrained optimizer variables $z \in \mathbb{R}$ map smoothly to bounded intervals (`SigmoidBox` for $\omega_i \in [4, 16]$ Hz) or strictly positive domains (`Softplus` for $J_i, \theta_{ij} > 0$).
# - **`CubicHermite` delay interpolation**: Smoothly interpolates the delay ring buffer at continuous lags $d_{ij} = L_{ij} / v_c$, making conduction speed $v_c$ differentiable under reverse-mode BPTT.

# %% [markdown]
# ## 1. Data Loading, Connectome Inspection & C++ `ExprVm` Parity (Paper Figs. 8–10)
#
# We load the normative HCP-650 Desikan–Killiany 84-region structural connectivity (`sc`), tract lengths (`lengths`), resting-state empirical FC (`emp_fc`), empirical FCD CDF/PDF, and the distance-to-visual-cortex (`L.LOG` / `R.LOG`) synthetic MEG peak-frequency hierarchy (Eq. 6: `11 Hz` occipital down to `7 Hz` frontal pole). We then verify bit-level agreement between NumPy `dfun` and compiled C++ `ExprVm` bytecode for both custom Wong–Wang models.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp

from tvb.analyzers import fcd as fcd_analyzer
from tvb.simulator import backend, integrators, models, monitors, noise
from tvb.simulator.fit import (
    AdaBeliefOptimizer,
    AdamWOptimizer,
    FeatureTarget,
    FitParameter,
    FitProblem,
    RMSPropOptimizer,
    SigmoidBox,
    Softplus,
)
from tvb.simulator.mosaic import Difference, Linear, NetworkSet, Subnetwork, intra
from paper_reproductions import data_utils, pille2026 as p26

data = data_utils.load_pille2026_dataset()
sc, lengths, emp_fc = data["sc"], data["lengths"], data["emp_fc"]
n_nodes = sc.shape[0]
print(
    f"DK-84 SC: {sc.shape} (nnz={np.count_nonzero(sc)}) | "
    f"FC: {emp_fc.shape} (mean off-diag={emp_fc[~np.eye(n_nodes, dtype=bool)].mean():.3f}) | "
    f"Lengths: [{lengths.min():.1f}, {lengths.max():.1f}] mm | "
    f"FCD bins: {len(data['fcd_midpoints'])} | Target MEG range: "
    f"[{data['target_meg_freqs'].min():.2f}, {data['target_meg_freqs'].max():.2f}] Hz"
)

m_rww = p26.ReducedWongWangExpr()
diff_rww = data_utils.verify_exprvm_parity(m_rww, np.array([[0.25]]), np.zeros((1, 1)))
assert diff_rww < 1e-6, f"ReducedWongWangExpr parity failed: {diff_rww}"
m_eib = p26.ReducedWongWangEIBExpr()
diff_eib = data_utils.verify_exprvm_parity(m_eib, np.array([[0.15], [0.10]]), np.zeros((2, 1)))
assert diff_eib < 1e-6, f"ExprVm parity failed: {diff_eib}"
print(
    f"C++ ExprVm parity verified: ReducedWongWangExpr={diff_rww:.2e}, "
    f"ReducedWongWangEIBExpr={diff_eib:.2e}"
)

fig_data = p26.plot_normative_dataset(data)
plt.show()

# %% [markdown]
# ## 2. Explicit TVB Model, `mosaic` Subnetwork & `FitProblem` Construction
#
# Before launching each experiment, we inspect how TVB represents the core global Wong–Wang model, stochastic integrator, `intra` projection coupling, BOLD monitor, and differentiable `FitProblem` specification directly:
# - **Why `HeunStochastic(dt=4.0)` + `monitors.Bold(period=720.0)`?** Matches the HCP TR (`0.72 s`) with `nsig = 0.5 * 0.003²` matching TVB's additive variance convention.
# - **Why `weight_mode="multiplicative"` for connectivity fitting?** On the two-population EI network (`84 × 83 × 2 + 84 = 14,028` params), scaling `W0 * theta` with `initial=ones` and `Softplus(0.0)` lets weights both grow and shrink relative to the anatomical SC template while preserving exact structural zeros.

# %%
rww_sn = Subnetwork(
    name="rww",
    model=p26.ReducedWongWangExpr(w=np.array([0.4]), I_o=np.array([0.32]), tau_s=np.array([100.0])),
    scheme=integrators.HeunStochastic(
        dt=4.0,
        noise=noise.Additive(nsig=np.array([0.5 * (0.003 ** 2)]), noise_seed=42),
    ),
    nnodes=n_nodes,
)
rww_sn.projections = [intra(rww_sn, "S", "S", weights=sp.csr_matrix(sc), coupling=Linear(a=np.array([0.3])))]
rww_net_preview = NetworkSet(subnets=[rww_sn]).configure()

tril = np.tril_indices(n_nodes, k=-1)
x0_rww = np.full((1, n_nodes, 1), 0.25, dtype=np.float32)
preview_mons = [monitors.Bold(period=720.0)]
preview_steps, preview_burn = 4500, 900
rww_prob_preview = FitProblem(
    rww_net_preview,
    targets=[FeatureTarget("fc_tril", emp_fc[tril], monitor_idx=0, voi=0, loss="pearson", weight=1.0)],
    params=[FitParameter("rww.intra.a", bounds=(0.01, 0.75)), FitParameter("rww.w", bounds=(0.01, 0.75))],
    monitors=preview_mons,
    n_steps=preview_steps,
    burn_in_steps=preview_burn,
    initial_states=[x0_rww],
    seed=42,
)
print(
    f"Global RWW FitProblem: {rww_prob_preview.layout.dim} params | "
    f"monitors={[type(m).__name__ for m in preview_mons]} | "
    f"steps={preview_steps} (burn-in={preview_burn})"
)

# Connectivity-scale parameter spec preview (14,028 params)
off_mask = ~np.eye(n_nodes, dtype=bool)
ei_params_preview = [
    FitParameter("eib.J_i", per_node=True, bijector=Softplus(0.0)),
    FitParameter("eib.intra#0.weights", initial=np.ones(int(off_mask.sum())), weight_mode="multiplicative", bijector=Softplus(0.0)),
    FitParameter("eib.intra#1.weights", initial=np.ones(int(off_mask.sum())), weight_mode="multiplicative", bijector=Softplus(0.0)),
]
print("EI FitParameter specs:", [(p.path, p.weight_mode, p.per_node) for p in ei_params_preview])

# %% [markdown]
# ## 3. Global Parameters ($N_\theta = 2$): Exploration + Gradient Refinement (Paper Fig. 2a–g)
#
# We sweep $(G, w)$ in parallel across the 84-region `ReducedWongWangExpr` network via `backend.sweep(..., grid=True, device="cpu")`, revealing the FC correlation ridge and FCD landscape (with zero axonal delay matching `RWW.ipynb`, unlike paper Table 1's $c = 1$ m/s).
#
# **Honest timing & variance takeaway**: Guided initialization from the top exploration points **substantially reduces variance and improves mean loss** compared to random-start `AdamWOptimizer` by avoiding poor local minima. At this tiny CPU budget (`N = 4` starts, `n_steps = 6`), **Random AdamW finishes faster in wall time** than Guided AdamW (plus exploration overhead), and guided refinement can slightly drift around the coarse exploration optimum. With only `18 s` of simulated BOLD (`20` post-burn-in TRs), the estimated FCD distribution in panel `g` is bimodal (peaks near `0.05` and `0.60`), yielding elevated KS distance relative to long-horizon runs.

# %%
res_fig2 = p26.run_fig2_global_rww(data)
fc_check = fcd_analyzer.compute_fc(np.random.default_rng(0).normal(size=(25, 4)))  # Stage 1 analyzer sanity
print(
    f"Best FC r={res_fig2['rho_fc']:.3f} | "
    f"mean L: Explore={res_fig2['exp_top_losses'].mean():.3f}, "
    f"Random={res_fig2['rand_losses'].mean():.3f} (std={res_fig2['rand_losses'].std():.3f}, {res_fig2['t_rand']:.1f}s), "
    f"Guided={res_fig2['guided_losses'].mean():.3f} (std={res_fig2['guided_losses'].std():.3f}, {res_fig2['t_guided']:.1f}s) | "
    f"{res_fig2['ident'].summary()}"
)
fig2 = p26.plot_fig2_global_rww(res_fig2, data)
plt.show()

# %% [markdown]
# ## 4. Regional Parameters ($N_\theta = 168$): MEG Peak-Frequency Gradient (Paper Fig. 3a–d)
#
# Optimizing region-specific synaptic rate parameters $(a_i, b_i)$ across all 84 regions of the delayed `JansenRit` network (`cv = 3.0 mm/ms`, `SigmoidalJansenRit` coupling) reproduces the posterior-to-anterior frequency hierarchy while exposing the positively correlated $(a, b)$ degeneracy manifold.
# - **Eq. (12) bipolar Cauchy-PSD Pearson loss**: Optimizes `1 - mean_i r(PSD_i, Cauchy(f_i))` on the Jansen–Rit bipolar EEG/MEG proxy `y1 - y2` via `CustomTarget` (matching `tvb.simulator.fit.targets.PSDPearsonTarget`, which currently supports only a single integer `voi`) over `n_steps = 2600` (`200` post-burn-in samples, `df = 0.50 Hz`, aligned identically with the `(a, b)` sweep grid).
# - **Fine zoomed landscape**: Panel `d` runs a dedicated `16×16` grid inside $[0.04, 0.10]^2$ to resolve the degeneracy ridge cleanly, and panel `b` reports both Spearman $r_S$ and affine calibration error (`MAE`, `RMSE`) alongside the flattening at `7–9 Hz`.

# %%
res_fig3 = p26.run_fig3_regional_jr(data)
print(
    f"Peak-freq (y1-y2): r_S={res_fig3['rs_freq']:.3f}, MAE={res_fig3['mae_freq']:.2f} Hz, "
    f"RMSE={res_fig3['rmse_freq']:.2f} Hz | Cauchy-PSD r={res_fig3['psd_r_mean']:.3f} | "
    f"run 1 vs 2 r_S: a={res_fig3['rs_a_med']:.3f}, b={res_fig3['rs_b_med']:.3f}"
)
fig3 = p26.plot_fig3_regional_jr(res_fig3, data)
plt.show()

# %% [markdown]
# ## 5. Connectivity-Scale Parameters ($N_\theta = 14,028$): EI-Tuning vs. `AdaBeliefOptimizer` (Paper Fig. 4a–n)
#
# On the two-population `ReducedWongWangEIBExpr` model (`84 × 83 × 2 + 84 = 14,028` free parameters), we compare heuristic EI-Tuning (FIC + EIB updates) against reverse-mode C++ BPTT with `AdaBeliefOptimizer` minimizing $\mathcal{L}_{\text{EI}} = \mathcal{L}_{\text{FC}}^{\text{RMSE}} + \lambda \mathcal{L}_{\text{FIC}}$ (Eq. 1) and the extended FCD-constrained loss $\mathcal{L}_{\text{EI}}^+$ (Eq. 3).
# - **Fair initial-state parity**: Both algorithms start from the exact same `x0 = 0.001` initial state vector, and `AdaBeliefOptimizer` logs step `0` (pre-update) through step `8` (post-update) without duplicating `l_init`.
# - **FIC target convention**: Matching the authors' `EI_Tuning.ipynb` code, $\mathcal{L}_{\text{FIC}}$ targets the dimensionless excitatory gating variable $S_e^* = 0.25$ (corresponding to steady-state firing rate $r_e \approx 5.20$ Hz), rather than the $4$ Hz ($S_e^* = 0.204$) written in paper Eq. 2.
# - **Full asymmetric matrices**: Panels `c, d, f, g, i, j` display full asymmetric $w_{\text{LRE}}$ and $w_{\text{FFI}}$ matrices (diagonal masked to `NaN`) so all `14,028` parameters are visible.

# %%
res_fig4 = p26.run_fig4_connectivity_ei(data)
print(
    f"N_theta={res_fig4['n_params']:,} | Init loss parity: "
    f"EI={res_fig4['ei_runs'][0]['losses'][0]:.4f}, AB={res_fig4['ab_runs'][0]['losses'][0]:.4f} | "
    f"Best FC rho: EI-Tuning={res_fig4['ei_best']['rho']:.3f}, "
    f"AdaBelief={res_fig4['ab_best']['rho']:.3f}, AdaBelief+FCD={res_fig4['fcd_best']['rho']:.3f}"
)
fig4 = p26.plot_fig4_connectivity_ei(res_fig4, data)
plt.show()

# %% [markdown]
# ## 6. Multimodal & Multiscale Optimization ($N_\theta = 169$): `SupHopf` + `RMSPropOptimizer` (Paper Fig. 5a–d)
#
# Using `RMSPropOptimizer`, we jointly fit regional bifurcation parameters $a_i$ (`84`), natural frequencies $\omega_i$ (`84`, bounded via `SigmoidBox`), and global diffusive `Difference(a=G)` coupling strength $G$ (`1`) to slow BOLD FC and fast neural peak-frequency gradients simultaneously.
# - **Delay discrepancy disclosure**: Zero axonal delay matches `tvboptim`'s `Hopf_Pareto_ParallelOpt.ipynb` (`DenseGraph`, no delays), whereas paper Table 1 specifies $c = 3$ m/s (at $150$ mm tract lengths, `50 ms` lags scramble `10 Hz` alpha phase sync and lengthen BPTT).
# - **$\omega_i$ initialization disclosure**: Following `Hopf_Pareto_ParallelOpt.ipynb`, $\omega_i$ is initialized **at** the per-region target frequency `target_f` (so step-0 peak-frequency correlation is $\rho_P = 1.000$), with `lr_multipliers={"sh.omega": 0.15}`. The reported metrics quantify how well frequency alignment is *preserved* (and track $|\Delta\omega|$ drift in Hz) under competing BOLD FC coupling — not recovery from scratch.
# - **Native Eq. (12) loss & BOLD transient**: Uses native `PSDPearsonTarget` against Cauchy-peaked PSD templates centered on `target_f` (matching Eq. 12 directly). Panel `c` plots per-ROI mean-centered $\Delta$BOLD to remove the `7 s` hemodynamic startup offset.

# %%
res_fig5 = p26.run_fig5_multimodal_hopf(data)
print(
    f"N_theta={res_fig5['n_params']} | BOLD FC rho_P={res_fig5['rho_fc']:.3f} | "
    f"Cauchy-PSD r={res_fig5['psd_r_mean']:.3f} | "
    f"Peak-freq rho_P: 1.000 (init) -> {res_fig5['rho_f']:.3f} (r_S={res_fig5['rs_f']:.3f}) | "
    f"omega drift MAE={res_fig5['domega_mae_hz']:.3f} Hz"
)
fig5 = p26.plot_fig5_multimodal_hopf(res_fig5, data)
plt.show()

# %% [markdown]
# ## 7. Computational Performance & $O(1)$ Reverse-Mode AD Scaling (Paper Fig. 6a–f)
#
# We benchmark TVB's compiled C++ backend against Python `ReferenceBackend` across 11 model/coupling configurations on the DK-84 network (with and without axonal delays), measure parallel sweep scaling, and verify near-constant reverse-mode C++ BPTT cost from `1` to `14,028` free parameters.
# - **Why is delayed `JR (Sigm.)` an outlier (`~1.5×`)?** While un-delayed `JR (Sigm.)` achieves `~5.6×` speedup and `JR (Linear)` gets `~2.0×` (see panel `c`), the delayed `SigmoidalJansenRit` coupling evaluates an `exp()` nonlinearity per directed edge across the large delay ring buffer, making C++ and NumPy/vectorized Python closer in wall time on this short `80 ms` benchmark.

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
# ## 8. Stability, Sobol QMC & Differentiable Conduction Velocity (`CubicHermite` AD)
#
# Concluding with the Methods utilities (pp. 7, 14–15) plus a key capability beyond discrete-history JAX indexing:
# - **Adiabatic scan & Benettin $\lambda_{\max}$** across the `SupHopf` bifurcation (a tiny `σ = 0.005` floor during the scan eliminates fixed-point dead-lag so forward and backward branches match cleanly without fake hysteresis; $\lambda_{\max}$ uses the deterministic oscillator).
# - **Sobol QMC vs. random sampling** via `sample_parameter_space`.
# - **Continuous `CubicHermite` conduction-velocity optimization** (`FitParameter("conduction_speed")` with full-waveform `TrajectoryTarget`), resolving the non-differentiable delay-history limitation noted in Pille et al. (2026) Discussion (p. 8). With `AdamWOptimizer(lr=0.11, total_steps=25, restore_best=True)`, the learning rate decays smoothly to minimize overshoot past $v_c = 3.00$ mm/ms; both best and final iterates are reported explicitly.

# %%
res_fig7 = p26.run_fig7_stability_and_delay_ad(data)
print(
    f"CubicHermite conduction-speed fit: 1.60 → best {res_fig7['cv_final']:.3f} mm/ms "
    f"(iter {res_fig7['cv_best_idx']}), final iter {res_fig7['cv_last']:.3f} mm/ms (target 3.000)"
)
fig7 = p26.plot_fig7_stability_and_delay_ad(res_fig7)
plt.show()
