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
# # Ziaeemehr et al. (2025) — *Virtual Brain Inference (VBI)* in Native TVB
#
# **Paper reproduced**:
# > Ziaeemehr, A., Woodman, M., Domide, L., Petkoski, S., Jirsa, V., & Hashemi, M. (2025).
# > *Virtual Brain Inference (VBI): A flexible and integrative toolkit for efficient probabilistic inference on whole-brain models.*
# > **eLife**, 14:RP106194. DOI: [10.7554/eLife.106194](https://doi.org/10.7554/eLife.106194).
#
# **Reference repository**: [`ins-amu/vbi`](https://github.com/ins-amu/vbi) (open-access, CC-BY 4.0).
#
# ---
#
# ## Paper vs. TVB Native Reproduction
#
# | Component | Ziaeemehr et al. (2025) `vbi` | This TVB Reproduction |
# |---|---|---|
# | **Whole-brain models** | MPR, RWW, Epileptor/VEP, JR, WC, SL | **`MontbrioPazoRoxin`**, **`ReducedWongWang`**, **`Epileptor2D`** (stock TVB C++/Vulkan IR) |
# | **Simulation backend** | C++ / CuPy / PyTorch / Numba | Native **`tvb.simulator.backend` Vulkan GPU (`device="vulkan:0"`)** vs CPU OpenMP |
# | **Feature taxonomy** | Spectral, temporal, connectivity, statistical, info-theoretic | **`tvb.inference.FeaturePipeline`** (`mean`, `std`, `max`, `fc_summary`) |
# | **Density estimators** | `sbi` PyTorch `MAF` / `NSF` | Pure-NumPy/C++ **`tvb.inference.NPE`** (`MAF` & `NSF`) |
# | **Calibration diagnostics** | Posterior shrinkage, z-score, SBC | **`evaluate_calibration`**, **`sbc_ranks`**, **`hpd_coverage`**, **`shrinkage_zscore`** |
# | **Connectome & data** | 84–90 ROI AAL/HCP cohort templates | Bundled **`data/hcp_84_connectome.npz`** (84 ROIs, derived from Hashemi et al.) |
#
# > **Connectome & proxy note**: For `MontbrioPazoRoxin`, we use max-weight-normalized HCP-84 weights (`weights / max(weights)`, `G ∈ [0.05, 3.0]`) so `coupling_scale` drives real network interactions (`Ks=-0.5, Kvf=0.0` is also set on `Epileptor2D` so diffusive coupling is active!). For the 84-ROI heterogeneous ridge plot (panel E of eLife Fig. 7), we group the 84 HCP regions into **12 anatomical blocks** (7 ROIs each) and train an amortized `NPE` on a clearly labeled **analytic steady-state proxy** anchored by a live 84-ROI Vulkan `MontbrioPazoRoxin` rollout. In contrast, all main `MPR`, `RWW`, and `Epileptor2D` inference banks run directly on **84-ROI hardware Vulkan simulations**.

# %%
import matplotlib.pyplot as plt
from paper_reproductions import ziaeemehr2025 as z25

plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
data = z25.load_hcp84_connectome()
dev_id, dev_name = z25.detect_vulkan_device()
print(f"Connectome: HCP-{data['n_nodes']} | Active GPU device: {dev_id} ({dev_name})")

# %% [markdown]
# ## 1. RTX 4090 Vulkan vs. CPU OpenMP Simulation-Bank Throughput
#
# We benchmark `sample_prior_predictive(..., device="vulkan:0")` against
# `device="cpu-openmp"` across all three whole-brain neural-mass models
# (`MontbrioPazoRoxin`, `ReducedWongWang`, `Epileptor2D`) on the 84-region HCP
# connectome with batch sizes $N_{\mathrm{sims}} \in \{128, 512, 2048\}$.

# %%
bench = z25.run_vulkan_benchmarks(data, batch_sizes=(128, 512, 2048))
for r in bench["rows"]:
    print(
        f"  {r['model']:12s} N={r['n_sims']:4d} | "
        f"vulkan={r['t_vk']:.3f}s ({r['sps_vk']:7.1f} sim/s) | "
        f"cpu={r['t_cpu']:.3f}s ({r['sps_cpu']:6.1f} sim/s) | "
        f"speedup={r['speedup']:.2f}x | valid={r['n_valid']}/{r['n_sims']}"
    )
fig_bench = z25.plot_vulkan_benchmarks(bench)
plt.show()

# %% [markdown]
# ## 2. Amortized `NPE` (`MAF` & `NSF`) and Calibration Diagnostics
#
# For each stock model we draw an 84-ROI Vulkan prior-predictive bank, fit
# `tvb.inference.NPE` once, and evaluate:
# - **Amortized inference speed** (milliseconds per observation after training),
# - **Posterior shrinkage** $s = 1 - \sigma^2_{\mathrm{post}}/\sigma^2_{\mathrm{prior}}$ and **z-score** $|(\bar{\theta} - \theta^*)/\sigma_{\mathrm{post}}|$,
# - **Simulation-Based Calibration (SBC)** rank uniformity and **90% HPD coverage**.

# %%
suite = z25.run_vbi_suite(data, n_train=3000, n_cal=600, epochs=45, ensemble_size=3)
metrics = z25.summarize_metrics(bench, suite)
for name in ("MPR", "MPR_NSF", "RWW", "Epileptor2D"):
    m = metrics[name]
    print(
        f"  {name:12s} | shrink={m['shrinkage']:.3f} (G={m['shrink_g']:.3f}) | |z|={m['abs_z']:.2f} | "
        f"HPD90={m['hpd90']:.2f} | min KS p={m['min_ks_p']:.2f} | "
        f"sim={m['t_sim']:.2f}s | train={m['t_train']:.2f}s | infer={m['t_infer_ms']:.1f} ms"
    )
fig_vbi = z25.plot_vbi_overview(suite)
plt.show()

# %% [markdown]
# ## 3. Whole-Brain `MontbrioPazoRoxin` Reconstruction (eLife Fig. 7 Analog)
#
# Following Ziaeemehr et al. (2025) Figure 7, we visualize observed vs.
# posterior-predictive activity (A–B), functional connectivity FC (C), dynamic
# functional connectivity FCD (D), heterogeneous group-level excitability $\eta_g$
# posteriors across the 84 HCP regions (E), global coupling $G$ posterior (F),
# and the joint shrinkage vs. z-score calibration plane (G).

# %%
het = z25.run_mpr_heterogeneous_demo(data, n_groups=12, n_train=1800)
print(
    f"Heterogeneous MPR (12 groups, 84 ROIs): mean shrinkage={het['shrinkage'].mean():.3f}, "
    f"mean |z|={abs(het['zscore']).mean():.2f}, Vulkan anchor FC shape={het['fc_vk'].shape}"
)
fig_mpr = z25.plot_mpr_elife7_repro(suite, het)
plt.show()

# %% [markdown]
# ## 4. Comparison with Original Manuscript Figure
#
# Left: published Figure 7 from Ziaeemehr et al. (2025), *eLife* 14:RP106194
# (DOI: `10.7554/eLife.106194`, CC-BY 4.0; reproduced here for visual comparison
# only). Right: our native TVB + RTX 4090 Vulkan + `tvb.inference` reproduction.

# %%
fig_cmp = z25.plot_paired_reference(suite, het)
plt.show()
