# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Delabays et al. (2025) — *Hypergraph Reconstruction from Dynamics* (`THIS`) in TVB
#
# **Paper reproduced**:
# > Delabays, R., De Pasquale, G., Dörfler, F., & Zhang, Y. (2025).
# > *Hypergraph reconstruction from dynamics.*
# > **Nature Communications**, 16:2691. DOI: [10.1038/s41467-025-57664-2](https://doi.org/10.1038/s41467-025-57664-2).
# > Preprint: [`arXiv:2402.00078v3`](https://arxiv.org/abs/2402.00078v3) (CC-BY 4.0).
#
# **Reference repository**: [`TaylorBasedHypergraphInference/THIS`](https://github.com/TaylorBasedHypergraphInference/THIS).
#
# ---
#
# ## Paper vs. TVB Native Reproduction
#
# | Component | Delabays et al. (2025) `THIS` | This TVB Reproduction |
# |---|---|---|
# | **Higher-order Kuramoto (Eq. 3)** | Custom Julia ODE integration | **7-variable `ExprVm` custom TVB `Model`** (`compare_cpp` parity verified) |
# | **Derivative estimation** | Analytical RHS / finite differences | **`tvb.simulator.fit.estimate_time_derivatives(..., method="spectral" \| "fd")`** |
# | **Sparse regression** | `mySINDy` in `this.jl` (Ridge + STLSQ) | Exact NumPy port (`my_sindy`) + greedy orthogonal **ARNI** baseline |
# | **Brain-motif network** | 109-subject EEG (7 scalp zones, Fig. 5–6) | **Synthetic 7-ROI HCP cortical motif** with 6 hub 2-simplices into Area 1 |
# | **Evaluation metrics** | ROC/AUC + Eq. (4) ratio $\rho_\ell$ | Order-resolved ROC/AUC (1- vs 2-simplex) + Eq. (4) $\rho_2, \rho_3$ vs $\lambda$ |
#
# > **Model & data note**: TVB's `Connectivity`/`Projection` graph is strictly pairwise ($W_{ij}$), so the exact 7-node higher-order Kuramoto hypergraph (Eq. 3) is compiled into a **7-state-variable `ExprVm` model**. For the macroscopic brain-motif section, we use a **synthetic 7-ROI HCP subnetwork** (`data/hcp_84_connectome.npz`) augmented with 6 prefrontal-hub triadic 2-simplices rather than the full 109-subject clinical EEG archive (`eeg-data/*.edf`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import delabays2025 as d25

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Figure 2 — Higher-Order Kuramoto: `THIS` vs. `ARNI` ROC Recovery
#
# We evaluate Eq. (3) on the 7-node hypergraph from Delabays et al. (2025) Figure 2
# (12 pairwise edges including `(1,5)` and `(2,3)`, and 2 shaded triadic 2-simplices `{3,5,6}`, `{4,5,6}`):
# $$\dot{\theta}_i = \omega_i + \sum_j a_{ij}^{(2)} \sin(\theta_j - \theta_i) + \sum_{j,k} a_{ijk}^{(3)} \sin(\theta_j + \theta_k - 2\theta_i).$$
# Averaging over **10 random expansion trials** per sample size $N_s \in \{15,\dots,150\}$ compares
# `THIS` (Taylor library + STLSQ `lam = 0.05`) against a **basis-mismatched `ARNI`** baseline
# (`sin(θ_j)`, `sin(θ_j) sin(θ_k)` centered at `0` rather than around `x0`).

# %%
res_fig2 = d25.run_fig2_roc_benchmark()
print(f"ExprVm C++ vs Python parity (2.0 s window): max|diff|={res_fig2['parity_err']:.2e}")
for n_s in res_fig2["sample_sizes"]:
    a_all = res_fig2["this"][n_s]["roc_all"][2]
    a_2 = res_fig2["this"][n_s]["roc_2"][2]
    a_3 = res_fig2["this"][n_s]["roc_3"][2]
    a_arni = res_fig2["arni"][n_s]["roc_all"][2]
    print(f"  N={n_s:3d} | THIS AUC all={a_all:.3f} (2-edge={a_2:.3f}, 3-edge={a_3:.3f}) | ARNI AUC={a_arni:.3f}")
fig_roc = d25.plot_fig2_roc(res_fig2)
plt.show()

# %% [markdown]
# ## 2. Brain-Motif Network: `spectral` vs. `fd` Derivatives & Eq. (4) Ratios
#
# Using `tvb.simulator.fit.estimate_time_derivatives(..., method="spectral", detrend=True, cutoff_freq=4.0)` and
# `method="fd"` on small-perturbation trajectories (`|δ| ≤ 0.25 rad`) around a co-rotating
# phase-locked equilibrium of our TVB `ExprVm` 7-ROI brain motif, we compute the interaction-order
# contribution ratios (Delabays et al., Eq. 4):
# $$\rho_\ell(t) = \frac{\sum_{i_1 \neq \dots \neq i_\ell} |\hat{a}_{i_1\dots i_\ell}^{(\ell)} x_{i_2}\dots x_{i_\ell}|}{\sum_{k=2}^{3}\sum_{i_1 \neq \dots \neq i_k} |\hat{a}_{i_1\dots i_k}^{(k)} x_{i_2}\dots x_{i_k}|}$$
# across SINDy sparsity thresholds $\lambda$ (analog of Fig. 5) and compare 2-simplex
# ROC recovery between `spectral` and finite-difference (`fd`) differentiation.

# %%
bm = d25.run_brain_motif_analysis()
print(
    f"Max |delta|={bm['max_delta']:.3f} rad | Derivative RMSE | "
    f"spectral={bm['err_spec']:.3e} vs fd={bm['err_fd']:.3e} | "
    f"2-simplex AUC spectral={bm['roc_spec']['roc_3'][2]:.3f}, fd={bm['roc_fd']['roc_3'][2]:.3f}"
)
print(
    f"Median triadic ratio rho_3 at lambda~0.10: {float(np.median(bm['rho3_samples'])):.3f} "
    f"(spectral) vs {float(bm['rho3_fd_med'][2]):.3f} (fd)"
)
fig_bm = d25.plot_brain_motif(bm)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# Left: Figure 2 from Delabays et al. (2025), *Nature Communications* 16:2691
# (arXiv: `2402.00078v3`, CC-BY 4.0; reproduced here for visual comparison only).
# Right: our TVB `ExprVm` + `THIS` vs. `ARNI` reproduction.

# %%
fig_cmp = d25.plot_paired_reference(res_fig2)
plt.show()
