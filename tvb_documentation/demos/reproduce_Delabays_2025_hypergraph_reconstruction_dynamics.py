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
# | **Higher-order Kuramoto (Eq. 3)** | Custom Julia ODE integration | **7-variable `models.ExprModel.from_equations`** (`mosaic` C++ vs. Python parity verified) |
# | **Derivative estimation** | Analytical RHS / finite differences | **`tvb.simulator.fit.estimate_time_derivatives(..., method="spectral" \| "fd")`** |
# | **Sparse regression** | `mySINDy` in `this.jl` (Ridge + STLSQ, `ρ=1.0`, tol `1e-6`) | Exact NumPy port (`my_sindy`, `ρ=1e-4/1e-3`, tol `1e-8` for low-amplitude data) |
# | **ARNI baseline** | Greedy orthogonal projection on same Taylor basis | **Fair matched centered Taylor-basis ARNI** (+ optional mismatched trig-basis ablation) |
# | **Sampling regime** | `x0 = 0`, `δ = 0.1`, `N ∈ {10..150}` | `x0 ~ U[-0.8, 0.8]`, `δ = 0.2`, `N ∈ {10, 15, 25, 40, 60, 100, 150}` |
# | **Brain-motif network** | 109-subject EEG (7 scalp zones, Fig. 5–6) | **Synthetic 7-ROI HCP cortical motif** with 6 directed hub 2-simplices into Area 1 |
# | **Evaluation metrics** | ROC/AUC + Eq. (4) ratio $\rho_\ell$ | Order-resolved ROC/AUC (1- vs 2-simplex) + Eq. (4) $\rho_2, \rho_3$ vs $\lambda$ |
#
# > **Model & methodology notes**:
# > - TVB's `Connectivity`/`Projection` graph is strictly pairwise ($W_{ij}$), so the exact 7-node higher-order Kuramoto hypergraph (Eq. 3) is compiled into a **7-state-variable `ExprModel.from_equations` model**.
# > - With degree-2 Taylor monomials (`max_deg = 2`), the triadic cross-term $-a_3 \sin(x_{0,j} + x_{0,k} - 2 x_{0,i})\,\delta x_j \delta x_k$ vanishes identically at $x_0 = 0$, so we expand around random operating points $x_0 \sim U[-0.8, 0.8]$ with $\delta = 0.2$.
# > - For the macroscopic brain-motif section, we use a **synthetic 7-ROI HCP subnetwork** (`data/hcp_84_connectome.npz`) with 6 directed triads strictly into **Area 1** (`a3[0, j, k] = 0.9`); undirected `max` scoring across `(i, j, k)` mixes 1 signal row with 2 null rows and Panel 3 uses unthresholded Ridge (`lam = 0.0, niter = 1`) for continuous ROC ranking.

# %% [markdown]
# ## 1. Hypergraph Topology & Brain-Motif Loading / Inspection
#
# We inspect both the exact 7-node hypergraph from Delabays et al. (2025) Figure 2 (12 pairwise edges and 2 triadic 2-simplices `{3,5,6}`, `{4,5,6}` in 1-indexed paper labels) and the 7-ROI HCP cortical brain motif augmented with 6 directed prefrontal-hub 2-simplices projecting into Area 1.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, models, monitors, mosaic
from paper_reproductions import delabays2025 as d25

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

hg_fig2 = d25.get_fig2_hypergraph()
hg_bm = d25.get_brain_motif_hypergraph()
print(
    f"Fig. 2 hypergraph: n={hg_fig2['n_nodes']} | "
    f"pairwise edges={len(hg_fig2['edges'])} | triads={len(hg_fig2['tris'])} ({[(a+1,b+1,c+1) for a,b,c in hg_fig2['tris']]})"
)
print(
    f"HCP brain motif:   n={hg_bm['n_nodes']} | "
    f"pairwise edges={len(hg_bm['edges'])} | directed triads into Area 1={len(hg_bm['tris'])}"
)

# %% [markdown]
# ## 2. TVB `ExprModel.from_equations` & `mosaic` Network Construction
#
# Because standard connectome projections are pairwise, we express Eq. (3) directly as a 7-variable TVB `ExprModel.from_equations` model, embed it in a single-node `mosaic.Subnetwork` with `HeunDeterministic` and `monitors.Raw`, and verify C++ vs. Python numerical parity before running benchmarks.

# %%
kuramoto_model = d25.make_higher_order_kuramoto_model(hg_fig2, k2=1.0, k3=1.0)
print(f"Built ExprModel class: {type(kuramoto_model).__name__} | state_vars={kuramoto_model.state_variables}")
ic_check = np.linspace(-0.08, 0.08, hg_fig2["n_nodes"])
_, _, parity_err = d25.simulate_hypergraph_exprvm(hg_fig2, ic_check, dt=0.02, sim_len=2.0)
print(f"ExprModel C++ vs Python parity (2.0 s window): max|diff|={parity_err:.2e}")

# %% [markdown]
# ## 3. Figure 2 — `THIS` vs. Fair Matched-Basis `ARNI` (+ Mismatched Ablation)
#
# We evaluate Eq. (3) across $N_s \in \{10, 15, 25, 40, 60, 100, 150\}$ (matching the Fig. 2 caption) averaging over **10 random expansion trials** per sample size. Crucially, to isolate **STLSQ vs. ARNI greedy orthogonal projection** cleanly (as in Delabays et al. 2025), **both** `THIS` and `ARNI` receive the **exact same centered Taylor library** $\Theta(\delta x)$. For transparency, we also plot the uncentered trigonometric basis as a separate dashed ablation curve.

# %%
res_fig2 = d25.run_fig2_roc_benchmark(hg=hg_fig2)
for n_s in res_fig2["sample_sizes"]:
    a_all = res_fig2["this"][n_s]["roc_all"][2]
    a_2 = res_fig2["this"][n_s]["roc_2"][2]
    a_3 = res_fig2["this"][n_s]["roc_3"][2]
    a_arni = res_fig2["arni"][n_s]["roc_all"][2]
    a_mis = res_fig2["arni_mismatch"][n_s]["roc_all"][2]
    print(
        f"  N={n_s:3d} | THIS all={a_all:.3f} (2-edge={a_2:.3f}, 3-edge={a_3:.3f}) | "
        f"ARNI matched={a_arni:.3f} | ARNI mismatched={a_mis:.3f}"
    )
fig_roc = d25.plot_fig2_roc(res_fig2)
plt.show()

# %% [markdown]
# ## 4. Brain-Motif Threshold Sweep, `spectral` vs. `fd` Derivatives & Eq. (4) Ratios
#
# Using `tvb.simulator.fit.estimate_time_derivatives(..., method="spectral", detrend=True, cutoff_freq=4.0)` and `method="fd"` on small-perturbation trajectories (`|δ| ≤ 0.25 rad`) around a co-rotating equilibrium, we sweep the STLSQ sparsity threshold $\lambda \in [0.02, 0.40]$ to compute the Eq. (4) order contribution ratios $\rho_2, \rho_3$, and evaluate 2-simplex ROC recovery using unthresholded Ridge (`lam = 0.0, niter = 1`) for continuous ranking.

# %%
bm = d25.run_brain_motif_analysis(hg=hg_bm)
idx_lam = int(np.argmin(np.abs(bm["thresholds"] - 0.10)))
print(
    f"Max |delta|={bm['max_delta']:.3f} rad | Derivative RMSE | "
    f"spectral={bm['err_spec']:.3e} vs fd={bm['err_fd']:.3e} | "
    f"2-simplex AUC (Ridge λ=0) spectral={bm['roc_spec']['roc_3'][2]:.3f}, fd={bm['roc_fd']['roc_3'][2]:.3f}"
)
print(
    f"Median triadic ratio rho_3 at lambda={bm['thresholds'][idx_lam]:.3f}: "
    f"{float(bm['rho3_med'][idx_lam]):.3f} (spectral) vs {float(bm['rho3_fd_med'][idx_lam]):.3f} (fd)"
)
fig_bm = d25.plot_brain_motif(bm)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figure
#
# Left: Figure 2 from Delabays et al. (2025), *Nature Communications* 16:2691
# (arXiv: `2402.00078v3`, CC-BY 4.0; reproduced here for visual comparison only).
# Right: our TVB `ExprModel` + `THIS` vs. fair matched-basis `ARNI` reproduction.

# %%
fig_cmp = d25.plot_paired_reference(res_fig2)
plt.show()
