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
# # Reproducing Herzog et al. (2023) — Whole-Brain Entropy Increase under 5-HT2A Agonism
#
# **Citation**:
# > Herzog, R., Mediano, P. A. M., Rosas, F. E., Lodder, P., Carhart-Harris, R. L., Perl, Y. S., Tagliazucchi, E., & Cofre, R. (2023).
# > *A whole-brain model of the neural entropy increase elicited by psychedelic drugs.*
# > **Scientific Reports**, 13:6244. DOI: [10.1038/s41598-023-32649-7](https://doi.org/10.1038/s41598-023-32649-7).
#
# **Reference repository**: [`paulodder/dmf_entropy`](https://github.com/paulodder/dmf_entropy) (CC-BY 4.0 paper).
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper | This TVB Reproduction |
# |---|---|---|
# | **Neural mass model** | Dynamic Mean Field (Deco et al. 2013; `fastdmf` MEX) | Stock `models.DecoBalancedExcInh` (L'Hôpital-guarded) |
# | **Connectome & 5-HT2A map** | Empirical AAL-90 SC + PET 5-HT2A density (`SC_and_5ht2a_receptors.mat`) | Exact files from `paulodder/dmf_entropy` |
# | **Empirical BOLD reference** | 15-subject PCB & LSD fMRI (`fc_fcd_bold_sig_pcb_lsd.mat`) | Aligned from interleaved AAL-90 to Deco order (`sort_ids`); upper-triangle pooled 15-subject FCD |
# | **Feedback Inhibition Control** | Analytical $J_i = \alpha G s_n + 1$ ($\alpha = 1.5$) | Jointly updated during the sweep via `derived={"dmf.J_i": ...}` |
# | **5-HT2A gain modulation** | $G = 2.4$, $M_i = 1 + w_{\text{gain}} r_i$, $w_{\text{gain}} = 0.024$ (`fitting_dmf_to_rest_lsd.m:389-392`) | Exact Fig. 2/3 parameters on native `DecoBalancedExcInh.M_i` |
# | **Noise calibration** | $\sigma = 0.01$ additive noise amplitude (`dt = 1 ms`) | `noise.Additive(nsig=5e-5)` ($\sigma_{\text{eff}} = \sqrt{2 D \cdot \Delta t_{\text{ms}}} = 0.01$ per 1 ms step) |
# | **Hemodynamics & FCD** | Balloon–Windkessel (`TR = 2 s`, `30 TR` FCD window, `[0.01, 0.1]` Hz) | **`apply_balloon_windkessel(..., preset="stephan2007_3t")`** + **`compute_sw_fcd(..., window_size=30)`** + **`fcd_ks_distance`** |
# | **Entropy estimator** | Gamma differential entropy (MLE) | Exact Gamma differential entropy (moment-matched) |
# | **Parameter sweep** | MATLAB Bayesian optimization | **`20-pt × 120 s` Vulkan sweep with joint `derived={"dmf.J_i": ...}` vs. `cpu-openmp`** |
#
# > **Scale & pooling notes**: We average `4` distinct C++ `noise_seed`s × `300 s` per condition (sampled at `10 ms` after `20%` neural burn-in = `120 TRs`, then trimming `10 TRs` of Balloon-Windkessel HRF startup transient to leave `110 TRs` for `[0.01, 0.1]` Hz filtering and `30 TR` FCD windows matching the empirical pipeline) vs. 1000 × 510 s in the paper's cluster run. We pool only the upper triangle of each empirical FCD matrix (excluding diagonal `1.0`s), which is statistically cleaner than the MATLAB script's full flattened `this_fcd(:)`. Note also that TVB integrates in `ms` (`tau_e = 100 ms`), so `nsig = 5e-5` yields `sqrt(2 D dt_ms) = 0.01` per 1 ms step matching `fastdmf`; in seconds-unit Euler–Maruyama `0.01 * sqrt(0.001)` would be `31.6×` smaller.

# %% [markdown]
# ## 1. Connectome, 5-HT2A Receptor Map & AAL-90 Alignment Inspection
#
# `fc_fcd_bold_sig_pcb_lsd.mat` stores empirical FC in interleaved AAL-90 order (`L1, R1, ...`), whereas `sc90` and `receptors` use Deco hemispheric order (`L1..L45, R45..R1`). We inspect the shapes, confirm orthogonality between structural strength and 5-HT2A density (`corr ≈ 0.01`), and verify the exact lift in empirical SC–FC correlation after applying `sort_ids`.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import BALLOON_PRESETS
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra
from paper_reproductions import herzog2023 as h23

dataset = h23.load_herzog2023_dataset()
print(
    f"Source: {dataset['source']} | C={dataset['C'].shape} | "
    f"5-HT2A=[{dataset['receptors'].min():.2f}, {dataset['receptors'].max():.2f}] | "
    f"corr(strength, 5-HT2A)={dataset['rec_str_corr']:.3f}"
)
print(
    f"SC-FC alignment (sort_ids): PCB {dataset['sc_fc_unaligned_pcb']:.4f} -> {dataset['sc_fc_aligned_pcb']:.4f} | "
    f"LSD {dataset['sc_fc_unaligned_lsd']:.4f} -> {dataset['sc_fc_aligned_lsd']:.4f}"
)
print(
    f"Empirical fMRI: TR={dataset['tr_s']}s, band=[{dataset['flp']}, {dataset['fhi']}] Hz, "
    f"FCD={dataset['emp_fcd_pcb'].shape} | Balloon preset='{h23.BOLD_PRESET}' ({BALLOON_PRESETS[h23.BOLD_PRESET]['readout']})"
)

# %% [markdown]
# ## 2. TVB Model & Mosaic Network Construction
#
# We explicitly construct TVB's stock L'Hôpital-guarded `models.DecoBalancedExcInh` on the 90-node empirical connectome with analytical Feedback Inhibition Control $J_i(G) = 1.5 G s_i + 1$, `HeunStochastic(dt=1.0)` with `noise.Additive(nsig=5e-5)`, and instantaneous intra-subnetwork synaptic coupling (`S_e -> S_e`).

# %%
n_nodes = dataset["C"].shape[0]
j_i_init = h23.analytic_fic_ji(dataset["strength"], h23.G_OPT)
dmf_model = models.DecoBalancedExcInh(
    G=np.array([h23.G_OPT]),
    J_i=j_i_init,
    M_i=np.ones(n_nodes),
    lamda=np.array([0.0]),
    variables_of_interest=("S_e", "S_i"),
)
dmf_scheme = integrators.HeunStochastic(
    dt=1.0,
    noise=noise.Additive(nsig=np.array([h23.SIGMA_DIFFUSION_D, h23.SIGMA_DIFFUSION_D])),
)
dmf_sn = Subnetwork(name="dmf", nnodes=n_nodes, model=dmf_model, scheme=dmf_scheme)
dmf_sn.projections = [
    intra(
        dmf_sn, "S_e", "S_e",
        weights=dataset["C"],
        lengths=np.zeros_like(dataset["C"]),
        cv=1e6,
        coupling=MosaicLinear(a=1.0),
    )
]
dmf_net = NetworkSet(subnets=[dmf_sn]).configure()
print(f"Built TVB mosaic network: subnet={dmf_sn.name}, nodes={n_nodes}, G_init={h23.G_OPT}, J_i range=[{j_i_init.min():.2f}, {j_i_init.max():.2f}]")

# %% [markdown]
# ## 3. Joint `(G, J_i(G))` Vulkan Coupling Sweep (`20-pt × 120 s`)
#
# Crucially, updating `dmf.G` alone while leaving `dmf.J_i` frozen would push the circuit out of E/I balance for every `G != G_init`. Here we pass **`derived={"dmf.J_i": ...}`** to `backend.sweep(..., device="vulkan:0")` so simulated ODEs and post-hoc firing-rate reconstruction share the exact same `J_i(G)` at every grid point. Firing rates are converted to BOLD via `apply_balloon_windkessel(..., preset="stephan2007_3t")` before correlating with empirical PCB FC.

# %%
g_vals = np.linspace(0.4, 3.0, h23.SWEEP_N_G, dtype=np.float64)
sweep_res = h23.run_vulkan_coupling_sweep(dataset, net=dmf_net, g_vals=g_vals, duration_ms=h23.SWEEP_DURATION_MS)
print(
    f"{sweep_res['n_g']}-pt x {sweep_res['duration_s']:.0f}s joint (G, J_i) sweep | "
    f"device={sweep_res['device_used']} | "
    f"vulkan={sweep_res['t_vulkan']:.3f}s | cpu-openmp={sweep_res['t_cpu']:.3f}s | "
    f"max BOLD PCB FC r={sweep_res['fc_corr'].max():.3f}"
)

# %% [markdown]
# ## 4. Regional Differential Entropy & 5-HT2A vs. Shuffled Null (`G = 2.4, w_gain = 0.024`)
#
# Using Herzog et al. (2023) Fig. 2/3 parameters (`G = 2.4`, `w_gain = 0.024` from `fitting_dmf_to_rest_lsd.m:389-392`), we run `4` distinct C++ `noise_seed`s × `300 s` per condition (**Baseline**, **empirical 5-HT2A gain**, and **shuffled 5-HT2A null**). Each `240 s` post-burn-in segment (`120 TRs` at `TR = 2 s`, `110 TRs` after trimming `10 TRs` of Balloon HRF startup transient) spans multiple cycles of `flp = 0.01 Hz` and matches the empirical `30-TR` FCD window size (`compute_sw_fcd` + `fcd_ks_distance`).

# %%
exp_res = h23.run_5ht2a_entropy_experiment(
    dataset,
    g_opt=h23.G_OPT,
    w_gain=h23.W_GAIN,
    duration_ms=h23.EXP_DURATION_MS,
    seeds=h23.EXP_SEEDS,
)
print(
    f"Mean entropy: base={exp_res['ent_base'].mean():.3f} -> 5-HT2A={exp_res['ent_5ht'].mean():.3f} nats "
    f"(abs Δh={exp_res['delta_h_abs'].mean():.3f} nats, rel Δh={exp_res['delta_h'].mean()*100:.2f}%)"
)
print(
    f"Linear shift r={exp_res['r_linear']:.3f} | "
    f"Strength ρ={exp_res['r_strength']:.3f} (p={exp_res['p_strength']:.2e}) | "
    f"5-HT2A density ρ={exp_res['r_receptor']:.3f} (Pearson R²={exp_res['r_receptor_r2']:.4f}, Spearman p={exp_res['p_receptor']:.2e}) | "
    f"Shuf 5-HT2A ρ={exp_res['r_rec_shuf']:.3f}"
)
print(
    f"BOLD FC corr: PCB={exp_res['fc_corr_pcb']:.3f}, LSD={exp_res['fc_corr_lsd']:.3f} | "
    f"Pooled-15 FCD KS (30-TR window, {exp_res['fcd_shape']}): PCB={exp_res['fcd_ks_pcb']:.3f}, LSD={exp_res['fcd_ks_lsd']:.3f}"
)

fig = h23.plot_herzog2023_main(dataset, sweep_res, exp_res)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figure (All 45 Bilateral Regions)
#
# Original **Figure 2** of Herzog et al., *Scientific Reports* 13:6244 (2023) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired vertically with our TVB reproduction showing **all 45 bilateral AAL-90 regions** ordered lowest-to-highest $\Delta h$ so the highest-$\Delta h$ visual/posterior hubs (Cuneus, Precuneus, Calcarine) appear at the bottom as in Fig. 2A.

# %%
ref_path = pathlib.Path("figures/Herzog_2023_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Herzog_2023_ref_fig.jpg")
fig_cmp = h23.plot_herzog2023_paired_comparison(dataset, exp_res, ref_path)
plt.show()

# %% [markdown]
# ## 6. Takeaways
#
# - **Exact entropy scale & joint FIC balance**: Updating `dmf.J_i(G)` jointly via `sweep(..., derived=...)` keeps the AAL-90 circuit E/I-balanced across the entire coupling curve, eliminating the unphysical cliff seen with frozen `J_i`. At Herzog et al.'s Fig. 2/3 parameters (`G = 2.4, w_gain = 0.024`), baseline entropy and shift match the paper's `2.15 → 2.25 nats` (`+0.10 nats`) closely (exact values printed in Section 4 above).
# - **Reproducing the null whole-brain receptor result**: Because `corr(strength, 5-HT2A) ≈ 0.01`, the paper's headline finding at `G = 2.4, w_gain = 0.024` is that whole-brain **5-HT2A receptor density alone is a poor predictor of `Δh`** (`R² = 0.0053 ± 0.0014` in the paper; our low `R²` printed above reproduces that result), while **structural strength** strongly drives regional entropy gain.
# - **Matched BOLD/FCD windowing & honest timings**: Running `300 s` with `apply_balloon_windkessel(..., preset="stephan2007_3t")`, `compute_sw_fcd(..., window_size=30)`, and `fcd_ks_distance` aligns the simulation with the empirical `TR = 2 s`, `30-TR` FCD pipeline and substantially improves both BOLD FC correlation and FCD KS distance. For a small `20`-point sweep, Vulkan kernel launch and readback overhead can make wall time slower than `cpu-openmp`; GPU acceleration pays off on large Cartesian grids.
