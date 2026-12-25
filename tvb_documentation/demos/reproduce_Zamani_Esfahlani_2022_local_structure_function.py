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
# # Reproducing Zamani Esfahlani et al. (2022): Local Structure-Function Coupling vs. TVB Dynamics
#
# **Citation**: Zamani Esfahlani, F., Faskowitz, J., Slack, J., Mišić, B., & Betzel, R. F. (2022).
# *Local structure-function relationships in human brain networks across the lifespan*.
# **Nature Communications**, 13, 2053.
# DOI: [10.1038/s41467-022-29770-y](https://doi.org/10.1038/s41467-022-29770-y).
# License: **CC-BY 4.0**.
#
# ## Mathematical Formulation
# Rather than summarizing structure-function (SC-FC) coupling by a single whole-brain correlation, regional (node-wise) coupling measures the coefficient of determination $R_i^2$ between node $i$'s structural/communication profile and its empirical functional connectivity row $\mathrm{FC}_{i, -i}$.
#
# We benchmark 6 static graph communication predictors — **Euclidean distance**, **direct SC**, **weighted shortest path**, **communicability** ($e^{D^{-1/2} W D^{-1/2}}$), **search information**, and **SC cosine similarity** (plus their multi-predictor OLS combination) — against two generative TVB whole-brain models whose resolvent natively integrates all polysynaptic walks:
#
# 1. **TVB `Linear` Lyapunov model** (`tvb.analyzers.control.lyapunov_lagged_fc`):
#    $$J C + C J^\top + I = 0, \qquad J = -I + G \hat{W}.$$
# 2. **TVB `ReducedWongWangExcInh` with analytical Feedback Inhibition Control** (`tvb.analyzers.fcd.balance_fic_analytical`):
#    $$J_i \text{ chosen so } I_i^{(E)} \approx 0.3772\text{ nA} \quad (\forall i \in \{1,\dots,400\}),$$
#    linearized around its balanced steady state $(S_e^*, S_i^*)$ via `lyapunov_lagged_fc`.
#
# ## Paper vs. Demo Scope
# | Aspect | Zamani Esfahlani et al. (2022) | This Demo |
# |---|---|---|
# | Dataset | HCP group Schaefer-400 + individual lifespan cohorts | Live `brain-networks/local_scfc` `hcp_group_mtrx-400.mat` (`sc`, `fc`, `d`, `hemi`) |
# | Static predictors | Distance, SP, communicability, search info, cosine, MFPT, etc. | 6 core predictors (raw SC, finite-max unreachable SP) + 5-fold CV multi-predictor OLS |
# | Generative benchmark | Regression-based communication models | TVB `Linear` Lyapunov G-sweep + FIC-balanced `ReducedWongWangExcInh` (`Q = I_{2N}`, equal noise on `S_e`/`S_i`) |

# %% [markdown]
# ## 1. Load Live Schaefer-400 Empirical Connectomes (`sc`, `fc`, `d`)
#
# We load the single 2.61 MB `hcp_group_mtrx-400.mat` matrix from `brain-networks/local_scfc`, wrap it in a TVB `Connectivity`, and inspect regional direct SC-FC coupling heterogeneity.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import control, fcd
from tvb.simulator import models
from paper_reproductions import zamani_esfahlani2022 as ze

data = ze.load_zamani_esfahlani2022_data()
direct_rg, direct_r2 = ze.evaluate_scfc_coupling(data["sc"], data["fc"])
print(
    f"Source: {data['source']} | SC: {data['sc'].shape} | FC: {data['fc'].shape} | "
    f"Direct SC global r={direct_rg:.4f}, median local R²={np.median(direct_r2):.4f}"
)
fig_emp = ze.plot_empirical_matrices(data, direct_r2)
plt.show()

# %% [markdown]
# ## 2. Benchmark Static Graph Communication Predictors vs. Multi-Predictor OLS
#
# We compute 6 canonical graph communication matrices and evaluate both global upper-triangle correlation $r$ and regional node-wise $R_i^2$ (median and IQR across 400 parcels).

# %%
static_preds = ze.compute_static_predictors(data["sc"], data["d"])
names, global_rs, local_r2s = [], [], []
for key, mat in static_preds.items():
    rg, r2l = ze.evaluate_scfc_coupling(mat, data["fc"])
    names.append(key)
    global_rs.append(rg)
    local_r2s.append(r2l)
    print(f"  {key:16s}: global r={rg:.4f} | median local R²={np.median(r2l):.4f}")

ols_rg, ols_r2 = ze.evaluate_multipredictor_ols(static_preds, data["fc"])
names.append("Multi-pred OLS")
global_rs.append(ols_rg)
local_r2s.append(ols_r2)
print(f"  {'Multi-pred OLS (5-fold CV)':16s}: global r={ols_rg:.4f} | median local R²={np.median(ols_r2):.4f}")

# %% [markdown]
# ## 3. Generative TVB Benchmarks: `Linear` Lyapunov & FIC-Balanced `ReducedWongWangExcInh`
#
# First we sweep global coupling $G$ in TVB's analytical `Linear` Lyapunov model (`tvb.analyzers.control.lyapunov_lagged_fc`). Then we explicitly instantiate `models.ReducedWongWangExcInh` with analytical feedback inhibition control (`tvb.analyzers.fcd.balance_fic_analytical`) at $G = 0.8$, relax to its balanced steady state, and compute its exact linearized FC.

# %%
g_grid = np.array([0.20, 0.35, 0.50, 0.65, 0.80, 0.90])
lin_res = ze.sweep_linear_lyapunov_fc(data["sc"], data["fc"], g_grid)
print(
    f"TVB Linear Lyapunov (best G={lin_res['best_g']:.2f}): "
    f"global r={lin_res['best_r_glob']:.4f} | median local R²={np.median(lin_res['best_r2_loc']):.4f}"
)

# Explicit TVB ReducedWongWangExcInh + analytical FIC setup (spectral-radius normalized SC)
# Note: per-node parameters MUST be 2D (N, 1) when calling model.dfun directly so NumPy does
# not broadcast (N,) * (N, 1) -> (N, N) and silently copy node 0 across all regions.
n_sc = data["sc"].shape[0]
rho_sc = float(np.max(np.real(np.linalg.eigvals(data["sc"]))))
sc_w = data["sc"] / max(rho_sc, 1e-12)
g_rww = 0.8
j_i = fcd.balance_fic_analytical(sc_w, g_rww)
rww_model = models.ReducedWongWangExcInh(
    G=np.full((n_sc, 1), g_rww),
    J_i=j_i[:, None],
    lamda=np.zeros((n_sc, 1)),
)
se_star, si_star = ze._relax_rww_fixed_point(rww_model, sc_w)
a_rww = ze._rww_block_jacobian(rww_model, sc_w, se_star, si_star)
max_re_rww = float(np.max(np.real(np.linalg.eigvals(a_rww))))
# Equal isotropic noise covariance Q = I_{2N} (uniform scaling leaves correlation invariant;
# relative E/I noise variance sigma_e / sigma_i can alter E-I coupling strength).
cov_full, _ = control.lyapunov_lagged_fc(a_rww, np.eye(2 * n_sc), tau=0.0)
cov_ee = cov_full[:n_sc, :n_sc]
sd_ee = np.sqrt(np.maximum(np.diag(cov_ee), 1e-12))
fc_rww = cov_ee / np.outer(sd_ee, sd_ee)
rww_rg, rww_r2 = ze.evaluate_scfc_coupling(fc_rww, data["fc"])
rww_res = {"g_val": g_rww, "j_i": j_i, "fc_pred": fc_rww, "r_glob": rww_rg, "r2_loc": rww_r2}
print(
    f"TVB RWW-EI FIC (G={g_rww:.1f}, J_i in [{j_i.min():.2f}, {j_i.max():.2f}], "
    f"S_e in [{se_star.min():.3f}, {se_star.max():.3f}], max Re(eig)={max_re_rww:.2e}): "
    f"global r={rww_rg:.4f} | median local R²={np.median(rww_r2):.4f}"
)

names.extend(["TVB Linear", "TVB RWW-EI FIC"])
global_rs.extend([lin_res["best_r_glob"], rww_rg])
local_r2s.extend([lin_res["best_r2_loc"], rww_r2])

fig_bench = ze.plot_predictor_benchmark(names, global_rs, local_r2s)
plt.show()
fig_tvb = ze.plot_tvb_sweep_and_scatter(lin_res, direct_r2, rww_res, data["fc"])
plt.show()
