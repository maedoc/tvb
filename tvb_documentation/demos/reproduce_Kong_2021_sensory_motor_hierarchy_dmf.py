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
# # Reproducing Kong et al. (2021): Sensory-Motor Cortices Shape Functional Connectivity Dynamics
#
# **Citation**: Kong, X., Kong, R., Orban, C., Wang, P., Zhang, S., Anderson, K., Holmes, A., Murray, J. D., Deco, G., van den Heuvel, M., & Yeo, B. T. T. (2021).
# *Sensory-motor cortices shape functional connectivity dynamics in the human brain*.
# **Nature Communications**, 12, 6373.
# DOI: [10.1038/s41467-021-26704-y](https://doi.org/10.1038/s41467-021-26704-y).
#
# ## Mathematical Formulation: Parametric Dynamic Mean-Field Model (pMFM, Methods Eqs. 1–6)
# Each of the $N = 68$ Desikan–Killiany cortical regions evolves via the stochastic Wong–Wang synaptic gating equation (`models.ReducedWongWang`):
#
# $$\dot{S}_i = -\frac{S_i}{\tau_s} + r(1 - S_i)H(x_i) + \sigma_i v_i(t),$$
# $$H(x_i) = \frac{a x_i - b}{1 - \exp(-d(a x_i - b))}, \qquad x_i = w_i J S_i + G J \sum_j C_{ij} S_j + I_i,$$
#
# with $J = 0.2609\text{ nA}$, $a = 270\text{ n/C}$, $b = 108\text{ Hz}$, $d = 0.154\text{ s}$, $r = 0.641$, $\tau_s = 0.1\text{ s}$ (`100 ms`).
# Local circuit heterogeneity is parameterized along anatomical (T1w/T2w myelin) and functional (principal FC gradient) axes (Eqs. 4–6):
#
# $$w_i = a_w \mathrm{Mye}_i + b_w \mathrm{Grad}_i + c_w, \qquad I_i = a_I \mathrm{Mye}_i + b_I \mathrm{Grad}_i + c_I, \qquad \sigma_i = a_\sigma \mathrm{Mye}_i + b_\sigma \mathrm{Grad}_i + c_\sigma.$$
#
# Simulated synaptic activity $S_i(t)$ is passed through the revised 3T Balloon–Windkessel model (`BALLOON_PRESETS["stephan2007_3t"]`, $\mathrm{TR} = 0.72\text{ s}$).
# Model fit combines static FC correlation and FCD Kolmogorov–Smirnov distance: $\mathrm{Cost} = (1 - r) + \mathrm{KS}$.
#
# ## Paper vs. Demo Scope
# | Aspect | Kong et al. (2021) | This Demo |
# |---|---|---|
# | Connectome | HCP S1200 DK-68 (train/val/test) | TVB bundled `connectivity_68.zip` (DK-68) |
# | Spatial maps | HCP T1w/T2w, FC gradient 1, AHBA PVALB−SST | Connectome-derived structural gradient & sensory-motor myelin / PVALB−SST proxies (not bundled) |
# | Optimization | CMA-ES (5,000 candidates, 1000 test sims) | Direct `backend.sweep` over global coupling $G$ + 4-mode gradient ablation |
# | Hemodynamics | Stephan et al. (2007) 3T Balloon–Windkessel | `BALLOON_PRESETS["stephan2007_3t"]` at `TR = 0.72 s` |
# | Simulation length | 16.4 min (2 min burn-in) | 10.0 min (600 s; ~43 s / 60-TR burn-in) per main run; 3.0 min (180 s) perturbation ensemble |
# | Causal perturbation | 300 incoherent segments, top-5 vs bottom-5 ROIs (`0.8 * (S_max - S)` kick) | 8 paired trials, simplified 1-TR additive `I_o ± 0.25` pulse (restarts `Simulator` & resets Balloon state) |

# %% [markdown]
# ## 1. DK-68 Connectome & Cortical Hierarchy Gradient Setup
#
# We load the bundled 68-region Desikan–Killiany connectome and construct the proxy principal gradient (`Grad`), myelin axis (`Mye`), and `PVALB − SST` interneuron proxy aligned with sensory-motor vs. association cortex.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import fcd
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import data_utils, kong2021 as kg

dk68 = data_utils.load_dk68_connectome(speed_m_s=10.0)
grads = kg.build_proxy_gradients(dk68)
pmfm_p = kg.build_pmfm_params(grads, mode="dual", w0=0.60, i0=0.282, sig0=0.020)
print(f"DK-68 nodes: {dk68['weights'].shape[0]} | sensory-motor ROIs: {grads['sm_mask'].sum()}")
print(f"pMFM ranges — w: [{pmfm_p['w'].min():.3f}, {pmfm_p['w'].max():.3f}] | I_o: [{pmfm_p['I_o'].min():.3f}, {pmfm_p['I_o'].max():.3f}] | σ: [{pmfm_p['sigma'].min():.4f}, {pmfm_p['sigma'].max():.4f}]")
print(f"BOLD preset: stephan2007_3t -> kappa={BALLOON_PRESETS['stephan2007_3t']['kappa']}, gamma={BALLOON_PRESETS['stephan2007_3t']['gamma']}")

# %% [markdown]
# ## 2. Explicit Heterogeneous `ReducedWongWang` Mosaic & `G` Sweep (`nb.sweep`)
#
# We explicitly construct `models.ReducedWongWang` with Kong et al. (2021) constants and heterogeneous per-node `(w_i, I_i, σ_i)` arrays (noting TVB `EulerStochastic` uses $\sqrt{2\,\mathrm{nsig}\,dt}\,\xi$, so `nsig = 0.5 * σ_i^2`). We sweep global coupling $G$ via `backend.sweep` (which wraps `cpp.notebook.sweep`) to pinpoint the critical switching working point.

# %%
ns_base, rww_model = kg.build_pmfm_mosaic(dk68, pmfm_p, G=0.80, dt=5.0, tavg_period=100.0, seed=42)
g_grid = np.array([0.65, 0.72, 0.76, 0.79, 0.80, 0.82, 0.86])
ic_low = np.full((1, dk68["weights"].shape[0], 1), 0.15, dtype=np.float32)

# Explicit coupling sweep across G (note: scale via coupling_scale or rebuild per G cleanly)
sw_fcs, sw_stds, sw_ranges = [], [], []
for g_val in g_grid:
    ns_g, _ = kg.build_pmfm_mosaic(dk68, pmfm_p, G=float(g_val), dt=5.0, tavg_period=100.0, seed=42)
    sw_res = backend.sweep(
        ns_g, 40000, params={"model.I_o": np.array([pmfm_p["I_o"]])},
        grid=False, initial_states=[ic_low], n_workers=1, monitor_period=20,
    )
    s_sw = np.asarray(sw_res.tavg["ctx"][0, 100:, 0, :, 0], dtype=np.float64)
    sw_stds.append(float(s_sw.std()))
    sw_ranges.append((float(s_sw.mean(axis=1).min()), float(s_sw.mean(axis=1).max())))
    print(f"  G={g_val:.2f} | S_mean range=[{sw_ranges[-1][0]:.2f}, {sw_ranges[-1][1]:.2f}] | S_std={sw_stds[-1]:.3f}")

# %% [markdown]
# ## 3. Full Dual-Gradient pMFM vs. Single-Gradient & Homogeneous Ablations (Figs. 2–4)
#
# At the critical switching point $G = 0.80$, we run 10-minute simulations (`600 s`, 60-TR ≈ `43 s` burn-in, 3T `stephan2007_3t` BOLD at `TR = 0.72 s`) for all four parameterizations: **Homogeneous**, **Myelin-only**, **Grad-only**, and **Dual-gradient pMFM**. We evaluate static FC correlation $r$ and FCD KS distance (`tvb.analyzers.fcd.fcd_ks_distance`) against an out-of-seed dual-gradient pMFM reference run (no bundled empirical HCP FC/FCD, so Dual pMFM's advantage reflects within-model consistency rather than external empirical validation).

# %%
ref_ens = kg.simulate_ensemble_fc_fcd(dk68, pmfm_p, G=0.80, n_runs=4, sim_len_ms=600000.0, seed_base=200)
pmfm_ens = kg.simulate_ensemble_fc_fcd(dk68, pmfm_p, G=0.80, n_runs=4, sim_len_ms=600000.0, seed_base=42)
pmfm_res = pmfm_ens["sample"]
ablation_metrics = {}
hom_res = None
for label, mode in [("Homogeneous", "hom"), ("Myelin-only", "mye_only"), ("Grad-only", "grad_only"), ("Dual pMFM", "dual")]:
    p_m = kg.build_pmfm_params(grads, mode=mode, w0=0.60, i0=0.282, sig0=0.020)
    ens_m = pmfm_ens if mode == "dual" else kg.simulate_ensemble_fc_fcd(dk68, p_m, G=0.80, n_runs=4, sim_len_ms=600000.0, seed_base=42)
    if mode == "hom":
        hom_res = ens_m["sample"]
    r_fc, ks, cost = kg.compute_fc_fcd_cost(ens_m["fc_mean"], ref_ens["fc_mean"], ens_m["fcd_vals_all"], ref_ens["fcd_vals_all"])
    ablation_metrics[label] = {"r_fc": r_fc, "ks": ks, "cost": cost}
    print(f"  {label:12s} | FC r={r_fc:.3f} | FCD KS={ks:.3f} | Cost={cost:.3f} | FCD p90={np.percentile(ens_m['fcd_vals_all'], 90):.2f}")

fig_2_3 = kg.plot_fig2_3_ablation(pmfm_res, hom_res, ablation_metrics)
plt.show()

# %%
fig_4 = kg.plot_fig4_gradients(dk68, pmfm_p)
plt.show()

# %% [markdown]
# ## 4. Amplitude Tracks FCD Transitions & Sensory-Motor Causal Perturbation (Figs. 5–7)
#
# We correlate the first derivative of the cortex-wide FCD mean time course with the first derivative of each region's sliding-window BOLD standard deviation (`SW-STD`), compare `SW-STD` between coherent and incoherent states, and run a simplified **1-TR additive `I_o ± 0.25` causal perturbation** (demo-scale approximation of Methods p. 13) comparing the **top-5 high-gradient FCD–STD ROIs** against the **bottom-5 control ROIs**.
#
# > **Demo-scale statistical caveats**:
# > - **Fig. 5E (State Amplitude)**: Coherent vs. incoherent `SW-STD` is **not significant** (`p ≈ 0.11`) because the single demo trajectory locks into the high-`S` upstate after ~window 90 (collapsing `SW-STD` toward ~0.0004).
# > - **Fig. 6B (Driver Map)**: Sensory-motor vs. non-sensory-motor separation is near zero (`mean r(SM) ≈ 0.022` vs `mean r(other) ≈ 0.009`), and the top-5 list includes limbic/DMN regions (e.g., `rostralanteriorcingulate`, `medialorbitofrontal`) rather than exclusively sensory-motor ROIs.
# > - **Fig. 6D (Causal Kick)**: Both groups yield negative `Δ mean FCD` with no significant separation (`p ≈ 0.61`), opposite in sign to Kong et al. (2021), reflecting the short 8-trial additive-pulse approximation and reset Balloon state.
# > - **Fig. 7C (`PVALB − SST` proxy)**: The positive correlation (`r ≈ 0.38`) is evaluated over a narrow `fcd_std_r` span (`[-0.10, +0.06]`).

# %%
fcd_std_r = kg.compute_fcd_std_map(pmfm_res["fcd_mean"], pmfm_res["sw_std"])
order_idx = np.argsort(fcd_std_r)
top5 = order_idx[-5:]
bot5 = order_idx[:5]
print("Top-5 FCD-STD drivers:", [str(dk68["labels"][i]) for i in top5])
print("Bot-5 control ROIs:   ", [str(dk68["labels"][i]) for i in bot5])
print(f"Mean r(SM)={fcd_std_r[grads['sm_mask']].mean():.3f} vs mean r(other)={fcd_std_r[~grads['sm_mask']].mean():.3f}")

fig_5 = kg.plot_fig5_fcd_swstd(pmfm_res, fcd_std_r)
plt.show()

# %%
d_top = kg.run_causal_perturbation(dk68, pmfm_p, top5, G=0.80, n_trials=8, seed_base=100)
d_bot = kg.run_causal_perturbation(dk68, pmfm_p, bot5, G=0.80, n_trials=8, seed_base=100)
print(f"Causal perturbation Δ(mean FCD) — Top-5: {d_top.mean():+.4f} ± {d_top.std():.4f} | Bot-5: {d_bot.mean():+.4f} ± {d_bot.std():.4f}")

fig_6_7 = kg.plot_fig6_7_drivers(dk68, fcd_std_r, grads["pvalb_sst"], d_top, d_bot)
plt.show()
