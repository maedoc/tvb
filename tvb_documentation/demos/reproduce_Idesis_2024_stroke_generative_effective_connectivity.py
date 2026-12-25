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
# # Reproducing Idesis et al. (2024): Generative Effective Connectivity in Stroke
#
# **Citation**: Idesis, S., Allegra, M., Vohryzek, J., Perl, Y. S., Metcalf, N. V., Griffis, J. C., Corbetta, M., Shulman, G. L., & Deco, G. (2024).
# *Generative whole-brain dynamics models from healthy subjects predict functional alterations in stroke at the level of individual patients*.
# **Brain Communications**, 6(4), fcae237. DOI: [10.1093/braincomms/fcae237](https://doi.org/10.1093/braincomms/fcae237).
#
# ## Mathematical Formulation: Diffusive Hopf Model & GEC (Eqs. 1–8)
# Each parcel $j$ evolves as a Stuart–Landau oscillator poised just below its supercritical Hopf bifurcation ($a_j = -0.01$, $\omega_j / 2\pi \in [0.04, 0.07]\text{ Hz}$, $\beta = 0.04$):
#
# $$\dot{x}_j = (a_j - x_j^2 - y_j^2) x_j - \omega_j y_j + G \sum_k C_{jk}(x_k - x_j) + \beta \eta_j(t),$$
# $$\dot{y}_j = (a_j - x_j^2 - y_j^2) y_j + \omega_j x_j + G \sum_k C_{jk}(y_k - y_j) + \beta \eta_j(t).$$
#
# **Generative Effective Connectivity (GEC, Eq. 5)** iteratively updates the directional connectivity matrix $C$ to match both static (`FC`) and time-shifted (`FS(τ)`) normalized covariances:
#
# $$C_{jk} \leftarrow C_{jk} + \varepsilon\,(FC_{jk}^{\mathrm{emp}} - FC_{jk}^{\mathrm{mod}}) + \varepsilon\,(FS_{jk}^{\mathrm{emp}}(\tau) - FS_{jk}^{\mathrm{mod}}(\tau)).$$
#
# **Out-of-population stroke prediction (Fig. 1)**: Fit `GEC_healthy` using *only* healthy control data, then multiply element-wise by each patient's structural disconnection (SDC) mask (`GEC_healthy ⊙ SDC_p`) with **zero patient fMRI data** and **zero new free parameters**.
#
# ## Paper vs. Demo Scope
# | Aspect | Idesis et al. (2024) | This Demo |
# |---|---|---|
# | Cohort | 27 HC + 96 sub-acute stroke patients (WashU, restricted) | Synthetic cohort: 8 HC + 12 focal-lesion stroke patients with asymmetric ground-truth `C_true` |
# | Connectome | 234-parcel Schaefer-200 + AAL-34 SC (max = 0.2) | Bundled TVB `connectivity_68.zip` (DK-68, max = 0.2) |
# | GEC optimization | Stochastic Hopf, `ε = 0.001` | Exact linearized `lyapunov_lagged_fc` (`ε = 0.05`, 50 iters) + C++ `SupHopf` verification |
# | Graph & FC metrics | Global efficiency (Eq. 6), FC entropy (Eq. 7), avg degree (Eq. 8) | Exact Eqs. (6)–(8) + INSIDEOUT `time_reversal_asymmetry` (`DAN–DMN`, `modularity`, and `avg_degree` computed in `idesis2024.py` but omitted from Figs. 2B/2E–F) |

# %% [markdown]
# ## 1. Connectome Setup & Synthetic Healthy + Stroke Cohort (Fig. 1A)
#
# We load the bundled DK-68 connectome, symmetrize and max-normalize it to `0.2` (matching Paper Methods), sample intrinsic frequencies `f_j ∈ [0.04, 0.07] Hz`, and construct a synthetic cohort of `8` healthy controls and `12` stroke patients spanning mild to severe focal white-matter disconnections (SDC masks).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import backend as nb
from paper_reproductions import data_utils, idesis2024 as id24

dk68 = data_utils.load_dk68_connectome(speed_m_s=12.0)
sc_base = id24.prepare_hopf_sc(dk68)
labels = [str(l) for l in dk68["labels"]]
centres = dk68["centres"]
omega = id24.make_intrinsic_freqs(sc_base.shape[0], seed=42)
dan_idx, dmn_idx = id24.define_dan_dmn_indices(labels)
cohort = id24.generate_synthetic_cohort(sc_base, centres, omega, n_hc=8, n_pat=12, g=0.75, seed=2024)
disc_vals = [p["total_disc"] for p in cohort["patients"]]
print(
    f"DK-68 SC shape: {sc_base.shape} | max weight: {sc_base.max():.3f} | "
    f"DAN/DMN sizes: {len(dan_idx)}/{len(dmn_idx)}"
)
print(
    f"Synthetic cohort: {len(cohort['hc_fcs'])} HC + {len(cohort['patients'])} patients | "
    f"disconnection range: [{min(disc_vals)}, {max(disc_vals)}] edges"
)

# %% [markdown]
# ## 2. Healthy Group GEC Fitting via `lyapunov_lagged_fc` (Eq. 5)
#
# Using TVB's Stage 1 `tvb.analyzers.control.lyapunov_lagged_fc`, we solve the exact linearized Hopf Lyapunov equation at each iteration to update the directional healthy `GEC` matrix (`50` steps, `ε = 0.05`, `G = 0.75`, `τ = 2.0 s`), using **only** healthy control FC and time-shifted covariance `FS(τ)`.

# %%
nz_mask = sc_base > 0
gec_hc, gec_errs = id24.fit_gec_eq5(
    sc_base, cohort["hc_fc_mean"], cohort["hc_fs_mean"], omega,
    a=-0.01, g=0.75, beta=0.04, tau_s=2.0, eps=0.05, n_iter=50, allow_mask=nz_mask,
)
fc_hc_fit, _ = id24.analytical_hopf_fc_fs(gec_hc, omega, g=0.75)
iu = np.triu_indices(68, k=1)
r_sc_iu = float(np.corrcoef(sc_base[iu], cohort["c_true"][iu])[0, 1])
r_gec_iu = float(np.corrcoef(gec_hc[iu], cohort["c_true"][iu])[0, 1])
r_sc_true = float(np.corrcoef(sc_base.ravel()[nz_mask.ravel()], cohort["c_true"].ravel()[nz_mask.ravel()])[0, 1])
r_gec_true = float(np.corrcoef(gec_hc.ravel()[nz_mask.ravel()], cohort["c_true"].ravel()[nz_mask.ravel()])[0, 1])
print(
    f"GEC MSE: {gec_errs[0]:.5f} → {gec_errs[-1]:.5f} | max|GEC − GECᵀ|: {np.max(np.abs(gec_hc - gec_hc.T)):.4f}"
)
print(
    f"Directed recovery vs ground-truth C_true — "
    f"nz mask: SC r={r_sc_true:.3f} vs GEC r={r_gec_true:.3f} | "
    f"upper-tri (incl. zeros): SC r={r_sc_iu:.3f} vs GEC r={r_gec_iu:.3f}"
)
fig_1 = id24.plot_fig1_gec_fit(sc_base, gec_hc, gec_errs, cohort["hc_fc_mean"], fc_hc_fit)
plt.show()

# %% [markdown]
# ## 3. Nonlinear C++ `SupHopf` Verification & `backend.sweep` Over Coupling `G`
#
# We verify that our analytical GEC-fitted model agrees with stochastic **nonlinear** `SupHopf` simulations built explicitly with `mosaic.Subnetwork`, `Difference` diffusive coupling, and C++ `Simulator` (using TVB's `nsig = 0.5 * beta^2 = 0.0008` so noise variance matches the Lyapunov equation `beta^2`), and compute INSIDEOUT time-reversal asymmetry (`tvb.analyzers.control.time_reversal_asymmetry`). We also sweep global coupling `G ∈ {0.25, 0.5, 0.75, 1.0, 1.25}` via `backend.sweep`.

# %%
ns_sw = id24.build_hopf_mosaic(gec_hc, omega, a=-0.01, g=0.75, beta=0.04, dt_s=0.2, tavg_s=2.0, seed=7)
g_grid = np.array([0.25, 0.50, 0.75, 1.00, 1.25])
ic_hopf = np.random.default_rng(7).normal(0.0, 0.05, size=(2, 68, 1)).astype(np.float32)
sw_g = nb.sweep(
    ns_sw, 2000,
    params={"ctx.intra#0.a": g_grid, "ctx.intra#1.a": g_grid},
    grid=False, initial_states=[ic_hopf], n_workers=3, monitor_period=10,
)
hc_fc_emp = cohort["hc_fc_mean"]
g_corrs = []
for k in range(len(g_grid)):
    x_k = sw_g.tavg["ctx"][k, 20:, 0, :, 0]
    fc_k = np.corrcoef(x_k.T)
    g_corrs.append(float(np.corrcoef(fc_k[iu], hc_fc_emp[iu])[0, 1]))
sim_nl = id24.simulate_hopf_bold(gec_hc, omega, sim_len_s=600.0, seed=19, g=0.75)
r_nl_ana = float(np.corrcoef(sim_nl["fc"][iu], fc_hc_fit[iu])[0, 1])
print(f"G sweep r(Sim, HC) for G={g_grid.tolist()}: {[round(r, 3) for r in g_corrs]}")
print(f"Nonlinear C++ SupHopf (600 s) vs Lyapunov FC: r={r_nl_ana:.3f} | time-reversal asym={sim_nl['tr_asym']:.5e}")

# %% [markdown]
# ## 4. Out-of-Population Stroke Prediction & Model Comparisons (Figs. 2–4)
#
# Applying each patient's SDC mask directly to `gec_hc` with **zero patient fMRI**, we evaluate the **Full Predictive**, **No-Mask**, **Surrogate-Mask**, **G-DSC (no GEC)**, and **Non-Predictive Patient-Specific** models across all 12 patients, along with stroke FC markers, z-scored abnormality correlations, graph metrics (Eqs. 6–8), and direct vs indirect edge accuracy. Because the synthetic patients share the exact linearized Lyapunov generator with multiplicative SC noise (`0.08` HC, `0.07` patients), `0.02` additive FC/FS noise on HC only, and **zero patient observation noise**, a narrow `0.0008` ceiling spread (`r ∈ [0.9958, 0.9966]` at `n_pat = 12`) reverses several manuscript signs and orderings relative to Idesis et al. (2024): Fig. 2D Disconnection `r = +0.55` (paper Fig. 3A `-0.58`), Fig. 2E Efficiency `r = -0.67` (paper Fig. 3B `+0.54`), Fig. 2F Entropy `r = -0.64` (paper Fig. 3B `+0.30`), Fig. 3A `No-Mask (0.985) > Surrogate (0.975)` (paper Fig. 4C reversed), and Fig. 3B `Direct (0.998) > Indirect (0.985)` (paper Fig. 4D reversed).

# %%
eval_res = id24.evaluate_stroke_models(sc_base, gec_hc, cohort, omega, dan_idx, dmn_idx, g=0.75)
print(
    f"Mean r(sim, emp) — HC: {eval_res['r_hc'].mean():.3f} | "
    f"Non-Pred Specific: {eval_res['r_spec'].mean():.3f} | "
    f"Full Pred: {eval_res['r_full'].mean():.3f} | "
    f"G-DSC: {eval_res['r_gdsc'].mean():.3f} | "
    f"Surrogate: {eval_res['r_surr'].mean():.3f} | "
    f"No-Mask: {eval_res['r_nomask'].mean():.3f}"
)
print(
    f"Direct vs Indirect edge r (Full Pred): {eval_res['r_dir_full'].mean():.3f} vs {eval_res['r_ind_full'].mean():.3f}"
)
fig_23 = id24.plot_fig2_3_predictions(eval_res)
plt.show()

# %%
fig_4 = id24.plot_fig4_model_comparisons(eval_res)
plt.show()
