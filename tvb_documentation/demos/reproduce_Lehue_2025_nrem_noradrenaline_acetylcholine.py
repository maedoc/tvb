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
# # Reproducing Lehue et al. (2025) — Noradrenaline & Acetylcholine Shape NREM Functional Connectivity
#
# **Citation**:
# > Lehue, F., Coronel-Oliveros, C., Medel, V., Liebe, T., Kaufmann, J., Orellana, S., Becerra, D., Tagliazucchi, E., & Orio, P. (2025).
# > *Noradrenaline and acetylcholine shape functional connectivity organization of NREM substages: An empirical and simulation study.*
# > **PLOS Computational Biology**, 21(10):e1012852. DOI: [10.1371/journal.pcbi.1012852](https://doi.org/10.1371/journal.pcbi.1012852).
#
# **Reference repository**: [`vandal-uv/NREMmodFC`](https://github.com/vandal-uv/NREMmodFC) (CC-BY 4.0 paper).
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper | This TVB Reproduction |
# |---|---|---|
# | **Neural mass model** | Wilson–Cowan with homeostatic inhibitory plasticity (`ρ_e = 0.18` in Eq. 3 / `whole_sweep_both_maps.py:72`; `tTrans1 = 1 s`, `tTrans2 = 400 s`, `tstop = 600 s`, `dt = 0.1 ms`) | **Exact 3-variable `WilsonCowanPlasticMap` via `models.ExprModel.from_equations`** (`c_ei = 3.75` acts `E→I`, plastic `a_ie` acts `I→E`, `a_i = 4.0`, `P = 0.4`, `ρ_e = 0.18`, demo-scaled staged `τ_ip = 50 → 1000 → 2000 ms` with `30 s + 20 s` pre-eq, `200 s` run, `dt = 0.2 ms`) |
# | **Connectome** | Hopf-optimized `SC_opti_25julio.txt` | Exact `SC_opti_25julio.txt` from `vandal-uv/NREMmodFC` |
# | **Empirical FC targets** | 15-subject mean FC for **W, N1, N2, N3** (`mean_mat_*_8dic24.txt`) | Exact files from `vandal-uv/NREMmodFC` |
# | **Neuromodulator maps & nulls** | PET `VAChT` (ACh), LC (NA), and **homotopically symmetric** nulls (`SHUFFLED_SYMM_DIST_*`) | Exact empirical + `SHUFFLED_SYMM_DIST_*` maps (matching L–R symmetry `r ≈ 0.99 / 0.92`) |
# | **Noise placement** | `D = 0.002` inside sigmoid `S(...)` | Exact `D = 0.002` inside `S(...)` via 4th white-noise state `eta` (`tau_eta = dt = 0.2 ms`, `nsig_eta = 500 D^2 / dt^2`) |
# | **Distance metric** | `euccorr = euclid / |r|` | Exact `euclid / max(|r|, 1e-3)` |
# | **Integration / modularity** | Hierarchical module analysis (`HMA`: `H_in`, `H_se`) | Proxy: mean positive FC & `networkx.community.greedy_modularity_communities` `Q` |
# | **2D parameter sweeps** | Independent SLURM sweeps (`homo`, `map`, `shuf`, `20×20 × 600 s`) | **Independent `6×6 × 100 s` `vulkan:0` sweeps (`grid=True`, `derived=`)** for `homo`, `map`, and `shuf` over expanded `ΔG ∈ [-0.08, +0.45], Δa_e ∈ [-0.25, +0.15]` |
# | **Hemodynamics & filter** | Balloon–Windkessel BOLD, `TR = 2.0 s`, 2nd-order Bessel `[0.01, 0.1]` Hz | **`apply_balloon_windkessel(..., preset="stephan2007_3t")`** + `TR = 2.0 s` + 2nd-order Bessel SOS (`sosfiltfilt`) `[0.01, 0.1]` Hz in **both** sweep & evaluation |
#
# > **Key methodological fix**: Rather than sweeping raw `E` on a static approximation and evaluating on mismatched BOLD, both the `vulkan:0` 2D sweeps and the multi-seed evaluations share the **exact same** `WilsonCowanPlasticMap` ODEs, `stephan2007_3t` BOLD HRF, `TR = 2.0 s`, and 2nd-order Bessel `[0.01, 0.1]` Hz filter.

# %% [markdown]
# ## 1. Connectome, NREM FC Targets & Homotopically Symmetric Maps Inspection
#
# We load `SC_opti_25julio.txt`, the empirical Wake/N1/N2/N3 FC matrices, and both empirical neuromodulator maps alongside their **homotopically symmetric** distance-preserving shuffled nulls (`SHUFFLED_SYMM_DIST_*`, matching `whole_sweep_both_maps.py:46, 50`). We print L–R hemispheric correlations to verify symmetry is preserved.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import BALLOON_PRESETS
from tvb.simulator import integrators, monitors, noise
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra
from paper_reproductions import lehue2025 as l25

dataset = l25.load_lehue2025_dataset()
print(
    f"Source: {dataset['source']} | SC={dataset['sc'].shape} | "
    f"VAChT=[{dataset['ach_map'].min():.2f}, {dataset['ach_map'].max():.2f}] | "
    f"LC=[{dataset['na_map'].min():.2f}, {dataset['na_map'].max():.2f}]"
)
lr = dataset["lr_corr"]
print(
    f"L-R symmetry check: LC={lr['na']:.3f} vs SYMM null={lr['na_shuf']:.3f} | "
    f"VAChT={lr['ach']:.3f} vs SYMM null={lr['ach_shuf']:.3f} | "
    f"Balloon preset='{l25.BOLD_PRESET}' ({BALLOON_PRESETS[l25.BOLD_PRESET]['readout']})"
)

# %% [markdown]
# ## 2. TVB `WilsonCowanPlasticMap` (`ExprModel.from_equations`) Network Construction
#
# Lehue et al. (2025) stabilize cortical nodes using online homeostatic inhibitory plasticity (`da_ie/dt = I*(E - rho_e)/tau_ip`), where plastic `a_ie` acts **I → E** and fixed `c_ei = 3.75` acts **E → I**. Expressing this directly with TVB's `models.ExprModel.from_equations` eliminates the `c_ei`/`c_ie` convention ambiguity and exposes per-node `g_node` and `a_e` directly to `vulkan:0` sweeps.

# %%
n_nodes = dataset["sc"].shape[0]
wcp_cls = l25.get_wilson_cowan_plastic_cls(dt_ms=l25.SWEEP_DT_MS)
wc_model = wcp_cls(a_e=np.full(n_nodes, l25.BASE_AE), g_node=np.full(n_nodes, l25.BASE_G))
wc_scheme = integrators.EulerStochastic(
    dt=l25.SWEEP_DT_MS,
    noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, l25._nsig_eta_for_dt(l25.SWEEP_DT_MS)])),
)
wc_sn = Subnetwork(name="wc", nnodes=n_nodes, model=wc_model, scheme=wc_scheme)
wc_sn.projections = [
    intra(
        wc_sn, "E", "E",
        weights=dataset["sc"],
        lengths=np.zeros_like(dataset["sc"]),
        cv=1e6,
        coupling=MosaicLinear(a=1.0),
    )
]
wc_net = NetworkSet(subnets=[wc_sn]).configure()
print(
    f"Built ExprModel '{wcp_cls.__name__}': state_vars={wc_model.state_variables} | "
    f"base (G, a_e)=({l25.BASE_G}, {l25.BASE_AE}) | P=0.4, a_i=4.0, rho_e={l25.RHO_E_TARGET}, staged tau_ip=50->1000->2000 ms, dt={l25.SWEEP_DT_MS} ms"
)

# %% [markdown]
# ## 3. Independent Per-Modality 2D Parameter Sweeps (`vulkan:0`)
#
# Mirroring `whole_sweep_both_maps.py`, we run three **independent** `6×6 × 100 s` Cartesian sweeps (`grid=True`, `device="vulkan:0"`) around the Wake baseline `(G_0, a_e0) = (0.16, 7.68)` over the expanded grid `ΔG ∈ [-0.08, +0.45], Δa_e ∈ [-0.25, +0.15]` using `derived={"wc.g_node": ..., "wc.a_e": ...}` for **homogeneous**, **empirical `VAChT+LC`**, and **symmetric shuffled null** maps. Every point is evaluated on Stephan 2007 3T BOLD FC (`TR = 2.0 s`, 2nd-order Bessel `[0.01, 0.1]` Hz) using `euccorr = euclid / max(|r|, 1e-3)`.

# %%
sweep_res = l25.run_vulkan_2d_sweeps(dataset, net=wc_net, grid_n=l25.SWEEP_GRID_N, duration_ms=l25.SWEEP_DURATION_MS)
print(
    f"{sweep_res['grid_shape'][0]}x{sweep_res['grid_shape'][1]} x {sweep_res['duration_s']:.0f}s BOLD sweeps | "
    f"device={sweep_res['device_used']} | timing={l25._timing_label(sweep_res['t_vulkan'], sweep_res['t_cpu'])}"
)
for mod, opt in (("homo", sweep_res["opt_homo"]), ("map", sweep_res["opt_map"]), ("shuf", sweep_res["opt_shuf"])):
    summary = " | ".join(f"{st}:({opt[st]['dg']:+.2f},{opt[st]['da']:+.2f}) r={opt[st]['corr']:.3f} d={opt[st]['dist']:.1f}" for st in l25.STAGES)
    print(f"  [{mod:4s}] {summary}")

# %% [markdown]
# ## 4. Multi-Seed Modality Comparison, Clipping Audit & Greedy Modularity
#
# Each modality is evaluated at its own independent 2D sweep optimum across `3` distinct `vulkan:0` `noise_seed`s × `100 s`, reusing the **exact same baseline pre-equilibrated IC (`ic_base`)** as Section 3 (`burn_frac = 0.25`) so optima are scored in the same dynamical basin with the same `stephan2007_3t` BOLD + Bessel SOS `[0.01, 0.1]` Hz pipeline. We explicitly report any boundary clipping counts on `g_node` and `a_e` alongside mean positive FC integration and `networkx` greedy modularity `Q` (proxies for paper `HMA` `H_in`/`H_se`).

# %%
mod_res = l25.run_modality_comparison(dataset, sweep_res, duration_ms=l25.MODALITY_DURATION_MS, seeds=l25.MODALITY_SEEDS)
for st in l25.STAGES:
    parts = [
        f"{m}: r={mod_res['modalities'][m][st]['corr']:.3f}±{mod_res['modalities'][m][st]['corr_sd']:.3f} "
        f"(d={mod_res['modalities'][m][st]['dist']:.1f}, clip={mod_res['modalities'][m][st]['n_clip_g']}/{mod_res['modalities'][m][st]['n_clip_ae']})"
        for m in ("homo", "map", "shuf")
    ]
    em = mod_res["emp_metrics"][st]
    print(f"  {st} [emp I={em['integ']:.3f}, Q={em['mod']:.3f}] | " + " | ".join(parts))

fig = l25.plot_lehue2025_main(dataset, sweep_res, mod_res)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figure
#
# Original **Figure 3** of Lehue et al., *PLOS Computational Biology* 21(10):e1012852 (2025) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired side-by-side with our TVB independent-sweep trajectory and multi-seed modality comparison via `compose_paired_figure`.

# %%
ref_path = pathlib.Path("figures/Lehue_2025_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Lehue_2025_ref_fig.jpg")
fig_cmp = l25.plot_lehue2025_paired_comparison(sweep_res, mod_res, ref_path)
plt.show()

# %% [markdown]
# ## 6. Takeaways
#
# - **Exact homeostatic plasticity & verified noise scaling**: `WilsonCowanPlasticMap` (`ExprModel.from_equations`, `rho_e = 0.18` matching Eq. 3 & `whole_sweep_both_maps.py:72`) matches upstream `netwWilsonCowanPlastic.py:56-57,80-81` (`sqdtD = D / sqrt(dt_s)` → `nsig_eta = 500 D^2 / dt_ms^2`). Both the `vulkan:0` 2D sweeps and the batched multi-seed evaluations share the same baseline pre-equilibrated IC (`ic_base`), `apply_balloon_windkessel(..., preset="stephan2007_3t")`, `TR = 2.0 s`, and 2nd-order Bessel SOS (`sosfiltfilt`) `[0.01, 0.1]` Hz filter.
# - **Expanded parameter range separates N3 off the hypersaturated corner — at a lower N3 FC fit**: Expanding `ΔG` from `[-0.10, +0.28]` to `[-0.08, +0.45]` (and `Δa_e` to `[-0.25, +0.15]`) lets **N3** leave the hypersynchronized corner (`integ ≈ 0.91`), but multi-seed **N3 `map` fit degrades** (`r: 0.376 → 0.172`, `euccorr: 96.9 → 161.1`, `clip = 1/0`) and matches `homo` (`r = 0.173`, `d = 242.2`) in Pearson `r` (while still improving `euccorr`). Meanwhile `shuf` hits the lower `g_node` clip bound on 5 nodes (`clip = 5/0`) for both `W` and `N1`. The paired comparison bar chart uses a **log y-axis** so `W`/`N2`/`N3` distances remain readable next to `N1 homo` (`d = 4791.6`).
# - **Log-scaled euccorr landscape & demo-scale scope**: Plotting Panel A with `matplotlib.colors.LogNorm` prevents isolated collapsed cells (`euccorr > 10,000`) from washing out the basin. Demo-scale compromises (`6×6 × 100 s`, `n_seeds = 3`, `tau_ip` `30+20 s`, `dt = 0.2 ms` vs. upstream `20×20 × 600 s`, `50` seeds, `1+400 s` trans, `dt = 0.1 ms`; mean positive FC & greedy `Q` vs. `HMA` `H_in`/`H_se`) are disclosed in the Scope table.
