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
# # Reproducing Ito, Hearne & Cole (2020): Intrinsic Timescale Hierarchy Across Human Cortex
#
# **Citation**: Ito, T., Hearne, L. J., & Cole, M. W. (2020).
# *A cortical hierarchy of localized and distributed processes revealed via dissociation of task activations, connectivity changes, and intrinsic timescales*.
# **NeuroImage**, 221, 117141.
# DOI: [10.1016/j.neuroimage.2020.117141](https://doi.org/10.1016/j.neuroimage.2020.117141).
# License: **CC-BY 4.0**.
#
# ## Mathematical Formulation
# We model the 360-parcel Glasser cortex as a stochastic linear mean-field network (TVB `models.Linear`) coupled through the empirical Glasser-360 structural connectome (`SC_avg56`, normalized to unit spectral radius $\rho(W) = 1$):
#
# $$\dot{x}_i(t) = -\gamma_i x_i(t) + G \sum_{j=1}^{360} W_{ij} x_j(t) + \sigma \xi_i(t), \qquad \gamma_i = \gamma_0 \big(1 + \alpha \, z(\text{myelin}_i)\big).$$
#
# Its stationary covariance $C(0)$ and lagged autocovariance $C(\Delta t)$ satisfy the continuous-time Lyapunov equation (`tvb.analyzers.control.lyapunov_lagged_fc`):
#
# $$J C(0) + C(0) J^\top + Q = 0, \qquad C(\Delta t) = e^{\Delta t\,J} C(0), \qquad \tau_i = \int_0^{T_{\max}} \frac{C_{ii}(\Delta t)}{C_{ii}(0)} \, d(\Delta t).$$
#
# We fit only **3 scalar parameters** $(\gamma_0, G, \alpha)$ to the **discovery cohort** (`n = 176`, median parcel $\tau_i$ to guard against single-subject exponential-fit outliers) and evaluate strictly out-of-sample on the **replication cohort** (`n = 176`). We also validate the same myelin-graded hierarchy using TVB's biophysical `models.ReducedWongWang` linearized via `find_fixed_point`, `network_jacobian`, and `lyapunov_fc`.
#
# ## Paper vs. Demo Scope
# | Aspect | Ito, Hearne & Cole (2020) | This Demo |
# |---|---|---|
# | Parcellation | Glasser-360 cortical atlas (HCP) | Exact live Glasser-360 from `ColeLab/hierarchy2020` |
# | Empirical targets | Discovery + replication resting $\tau$ (`n = 176` each; Eq. 1 exponential-decay ACF fit, Sec. 2.6), myelin, Margulies grad | Exact live files (median across subjects avoids outlier `4.26e5` in replication); model $\tau_{\mathrm{pred}}$ uses integrated ACF rather than Eq. (1) exponential fit |
# | Spatial null test | BrainSMASH variogram-matching (`n = 1,000`, Spearman $r_s$, Sec. 2.9) | Single-anchor geodesic-binned permutation (`n = 500`, Pearson $r$) |
# | Structural connectome | Not bundled in `hierarchy2020` | Live CC-BY Glasser-360 `SC_avg56.mat` (`gpreti/GSP_StructuralDecouplingIndex`; note `r(tau_disc, SC_deg) = -0.478`) |
# | Grayordinate alignment | Glasser-360 parcel labels | Rank-order match of `Timescales_v1.csv` to `mean(tau_disc)` (`r = 0.9999`, `max |z_diff| = 0.16`) |
# | TVB model | Empirical task-vs-rest analysis | 3-param `Linear` Lyapunov fit + impulse-response analysis + `ReducedWongWang` linearized check (neural ms-scale vs empirical BOLD s-scale `τ_disc`) |

# %% [markdown]
# ## 1. Load Live Glasser-360 Empirical Data & Spatial Null Statistics
#
# We download the discovery and replication resting-state Murray timescales, T1w/T2w myelin, Margulies principal gradient, sensory-association mask, geodesic distance matrices, and parcel-aligned Glasser-360 structural connectome (`SC_avg56.mat`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import control
from tvb.simulator import models
from tvb.simulator.fit.linearized import find_fixed_point, lyapunov_fc, network_jacobian
from paper_reproductions import ito2020 as ito

data = ito.load_ito2020_data()
print(
    f"Source: {data['source']} | tau_disc: {data['tau_disc'].shape} "
    f"[{data['tau_disc'].min():.2f}, {data['tau_disc'].max():.2f}] s | "
    f"tau_repl: {data['tau_repl'].shape} "
    f"[{data['tau_repl'].min():.2f}, {data['tau_repl'].max():.2f}] s | "
    f"SC: {data['sc_norm'].shape}"
)
null_stats = ito.compute_spatial_null_stats(data, n_perm=500, seed=42)
print(
    f"Myelin r = {null_stats['r_myelin']:.3f} (geodesic p = {null_stats['p_myelin']:.4f}) | "
    f"Margulies G1 (transmodal +) r = {null_stats['r_margulies']:+.3f} (geodesic p = {null_stats['p_margulies']:.4f})"
)
fig_emp = ito.plot_empirical_hierarchy(data, null_stats)
plt.show()

# %% [markdown]
# ## 2. Fit 2-Parameter Homogeneous vs. 3-Parameter Myelin-Graded TVB `Linear` Model
#
# Using `scipy.optimize.minimize` on the discovery cohort (`tau_disc`), we compare a homogeneous connectome-only model ($\alpha = 0$) against a myelin-graded local-damping model ($\gamma_i = \gamma_0(1 + \alpha z(\text{myelin}_i))$). Because empirical `SC_deg` *anticorrelates* with `tau_disc` ($r = -0.478$; heavily myelinated sensory hubs have shorter timescales), a positive-coupling homogeneous network $-γI + GW$ drives $G \to 0$ so local myelin damping explains the hierarchy while inter-regional spreading stays tiny (`98–99.9%` local retention). We use a fine `0.25 s` lag grid out to `20 s` to accurately capture the exponential tail.

# %%
lags_s = np.linspace(0.0, 20.0, 81)
fit_hom = ito.fit_timescale_model(
    data["sc_norm"], data["myelin_z"], data["tau_disc"], data["tau_repl"], lags_s, allow_alpha=False
)
fit_het = ito.fit_timescale_model(
    data["sc_norm"], data["myelin_z"], data["tau_disc"], data["tau_repl"], lags_s, allow_alpha=True
)
print(
    f"Homogeneous  — gamma0={fit_hom['gamma0']:.3f}, G={fit_hom['g_val']:.3f} | "
    f"disc r={fit_hom['r_disc']:.3f}, repl r={fit_hom['r_repl']:.3f}, repl RMSE={fit_hom['rmse_repl']:.3f} s"
)
print(
    f"Myelin-graded — gamma0={fit_het['gamma0']:.3f}, G={fit_het['g_val']:.3f}, alpha={fit_het['alpha']:.3f} | "
    f"disc r={fit_het['r_disc']:.3f}, repl r={fit_het['r_repl']:.3f}, repl RMSE={fit_het['rmse_repl']:.3f} s"
)

# Direct verification via tvb.analyzers.control.lyapunov_lagged_fc (models.Linear uses gamma <= 0, dfun = gamma*x + c)
conn_g360 = ito.build_glasser360_connectivity(data["sc_norm"], data["centers"])
lin_model = models.Linear(gamma=-np.maximum(fit_het["gamma0"] * (1.0 + fit_het["alpha"] * data["myelin_z"]), 0.02))
j_check = np.diag(lin_model.gamma) + fit_het["g_val"] * conn_g360.weights
lags_chk = lags_s[::4]
cov0_chk, cov_lag_chk = control.lyapunov_lagged_fc(j_check, np.eye(360), tau=lags_chk)
acf_check = np.stack([np.diag(cov_lag_chk[k]) / np.diag(cov0_chk) for k in range(len(lags_chk))], axis=1)
tau_check = np.trapezoid(np.clip(acf_check, 0.0, 1.0), lags_chk, axis=1)
print(f"Max |tau_check (1 s grid) - fit_het['tau_pred'] (0.25 s grid)| = {np.max(np.abs(tau_check - fit_het['tau_pred'])):.2e} s")

fig_fit = ito.plot_model_fit_and_acf(data, fit_hom, fit_het, lags_chk, acf_check)
plt.show()

# %% [markdown]
# ## 3. Evoked Impulse Response vs. Resting Timescales & `ReducedWongWang` Check
#
# We evaluate the exact impulse response $e^{t J} e_k$ across all 360 parcels and compute the steady-state fraction of integrated response energy remaining local (`diag(-J⁻¹) / colsum(-J⁻¹)`). **Honest regime note:** at the fitted weak coupling (`G ≈ 0.002`), the linear model is almost purely local (`self_fraction ∈ [0.986, 0.999]`) and trends slightly *higher* in low-myelin association regions (`~0.995`) than high-myelin sensory hubs (`~0.993`) — opposite to Ito et al. (2020)'s sensory-localized vs. association-distributed hierarchy (exact means printed below). Finally, we explicitly instantiate TVB's biophysical `models.ReducedWongWang` with myelin-graded local recurrence `w_i` and linearize it around its fixed point (`find_fixed_point`, `network_jacobian`, `lyapunov_fc`).

# %%
t_grid = np.linspace(0.0, 10.0, 41)
evoked = ito.compute_evoked_impulse_metrics(fit_het["jacobian"], t_grid)
m_ord = np.argsort(data["myelin_z"])
sf = evoked["self_fraction"]
print(
    f"Linear self_fraction: [{sf.min():.3f}, {sf.max():.3f}] | "
    f"top-10 myelin (sensory)={sf[m_ord[-10:]].mean():.4f} vs "
    f"bottom-10 myelin (assoc)={sf[m_ord[:10]].mean():.4f}"
)

# Explicit TVB ReducedWongWang linearized validation (neural ms vs empirical BOLD s).
# Keep coupling_a=0.05 and w_i in the unsaturated branch of H(x) so low-myelin nodes retain longer timescales.
n_nodes = conn_g360.weights.shape[0]
w_vec = np.clip(0.60 - 0.10 * data["myelin_z"], 0.35, 1.05)
rww_model = models.ReducedWongWang(w=w_vec[:, None])
x_star, converged, max_df = ito.relax_rww_fixed_point(
    rww_model, conn_g360.weights, coupling_a=0.05, tol=1e-7, max_iter=6000
)
a0_rww, a_coup_rww = network_jacobian(rww_model, x_star, weights=conn_g360.weights, coupling_a=0.05)
j_rww = a0_rww + a_coup_rww
fc_rww = lyapunov_fc(j_rww, np.eye(n_nodes), obs_svar=0, n_nodes=n_nodes)
lags_ms = np.linspace(0.0, 8000.0, 81)
tau_rww_ms, _ = ito.fast_lyapunov_tau(j_rww, lags_ms)
rww_res = {
    "converged": bool(converged),
    "max_df": float(max_df),
    "max_re": float(np.max(np.real(np.linalg.eigvals(j_rww)))),
    "fc_rww": fc_rww,
    "tau_ms": tau_rww_ms,
}
print(
    f"RWW fixed point converged={rww_res['converged']} (max|dfun|={rww_res['max_df']:.2e}) | "
    f"x*=[{x_star.min():.3f}, {x_star.max():.3f}] | "
    f"max Re(eig)={rww_res['max_re']:.4e} | tau_rww range [{tau_rww_ms.min():.1f}, {tau_rww_ms.max():.1f}] ms (neural) | "
    f"r(tau_rww, myelin_z)={np.corrcoef(tau_rww_ms, data['myelin_z'])[0, 1]:+.3f} | "
    f"r(tau_rww, tau_disc)={np.corrcoef(tau_rww_ms, data['tau_disc'])[0, 1]:+.3f}"
)
fig_ev = ito.plot_evoked_vs_rest(data, t_grid, evoked, fit_het["tau_pred"], rww_res)
plt.show()
