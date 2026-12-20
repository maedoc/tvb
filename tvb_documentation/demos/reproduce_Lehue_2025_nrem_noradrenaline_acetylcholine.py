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
# | **Neural mass model** | Wilson–Cowan with homeostatic inhibitory plasticity | Stock `models.WilsonCowan` (`P = 0.1`, `a_i = 2.5`, `r_e = r_i = 0.5`, static FIC `c_ie = 2.5 + 0.3·s_i`) |
# | **Connectome** | Empirical AAL-90 SC (`structural_Deco_AAL.txt`) | Exact file from `vandal-uv/NREMmodFC` |
# | **Empirical FC targets** | 15-subject mean FC for **W, N1, N2, N3** (`mean_mat_*_8dic24.txt`) | Exact files from `vandal-uv/NREMmodFC` |
# | **Neuromodulator maps** | PET `VAChT` (ACh) & LC tractography (NA) + shuffled nulls | Both empirical `.npy` maps applied simultaneously (`ach_map` → regional coupling, `na_map` → regional `a_e`) |
# | **Distance metric** | `euccorr = euclid / |r|` | Exact `euclid / max(|r|, 1e-3)` |
# | **Modularity Q** | Community-detected graph modularity | `networkx.community.greedy_modularity_communities` |
# | **2D parameter sweep** | SLURM CPU array (`20×20 × 50 seeds × 600 s`) | **`12×12` Vulkan 2D sweep (`grid=True`, `30 s`/run) vs. `cpu-openmp`** |
# | **Hemodynamics** | Balloon–Windkessel BOLD | Native **`tvb.analyzers.apply_balloon_windkessel`** (DC-centered, `butter(..., fs=1/TR)`) |
#
# > **Scale & plasticity note**: Without an online homeostatic plasticity loop, we stabilize node firing rates with static strength-scaled inhibition (`c_ie = 2.5 + 0.3 · row_sum`), run a `12×12 = 144`-point GPU 2D `(G, a_e)` grid (`30 s` per run at `dt = 1 ms`), and evaluate the sweep-derived optima across `3` distinct C++ `noise_seed`s × `60 s` Balloon–Windkessel BOLD runs for all three modalities (`homo`, `map`, `shuf`). No stage shifts are hardcoded.

# %%
import pathlib
import matplotlib.pyplot as plt
from paper_reproductions import lehue2025 as l25

dataset = l25.load_lehue2025_dataset()
print(
    f"Source: {dataset['source']} | SC={dataset['sc'].shape} | "
    f"VAChT=[{dataset['ach_map'].min():.2f}, {dataset['ach_map'].max():.2f}] | "
    f"LC=[{dataset['na_map'].min():.2f}, {dataset['na_map'].max():.2f}]"
)

# %% [markdown]
# ## 1. Vulkan 2D `(ACh → G, NA → a_e)` Sweep (`12×12`, `30 s`/run)
#
# We execute a Cartesian 2D sweep (`12×12 = 144` whole-brain AAL-90 stochastic runs, `grid=True`, `30 s` each at `dt = 1 ms`) on `vulkan:0`, benchmark against `cpu-openmp`, verify `grid_shape` propagation directly, and extract the optimal `W → N1 → N2 → N3` operating points by minimizing `euccorr = euclid / max(|r|, 1e-3)`.

# %%
sweep_res = l25.run_vulkan_2d_sweep(dataset)
print(
    f"12x12 2D grid ({sweep_res['duration_s']:.0f}s/run) | "
    f"device={sweep_res['device_used']} | grid_shape={sweep_res['grid_shape']} | "
    f"vulkan={sweep_res['t_vulkan']:.3f}s | cpu-openmp={sweep_res['t_cpu']:.3f}s"
)
for st in l25.STAGES:
    o = sweep_res["opt_homo"][st]
    print(f"  {st}: opt G={o['g']:.2f}, a_e={o['ae']:.2f} | corr={o['corr']:.3f} | euccorr={o['dist']:.2f}")

# %% [markdown]
# ## 2. Modality Comparison (`homo` vs. Empirical `VAChT+LC` vs. `shuf`) & Greedy Modularity
#
# Taking `(ΔG, Δa_e)` directly from the 2D sweep optima relative to Wake (zero hardcoded stage shifts), we apply **both** `ach_map` (regional coupling gain) and `na_map` (regional sigmoid slope `a_e`), run `3` distinct C++ `noise_seed`s × `60 s` per `(modality, stage)`, pass DC-centered activity through `tvb.analyzers.apply_balloon_windkessel`, bandpass filter with explicit `fs = 1/TR`, and measure integration and `networkx` greedy modularity `Q`.

# %%
mod_res = l25.run_modality_comparison(dataset, sweep_res)
for st in l25.STAGES:
    parts = [
        f"{m}: r={mod_res['modalities'][m][st]['corr']:.3f}±{mod_res['modalities'][m][st]['corr_sd']:.3f} "
        f"(d={mod_res['modalities'][m][st]['dist']:.1f})"
        for m in ("homo", "map", "shuf")
    ]
    em = mod_res["emp_metrics"][st]
    print(f"  {st} [emp I={em['integ']:.3f}, Q={em['mod']:.3f}] | " + " | ".join(parts))

fig = l25.plot_lehue2025_main(dataset, sweep_res, mod_res)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# Original **Figure 3** of Lehue et al., *PLOS Computational Biology* 21(10):e1012852 (2025) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired side-by-side with our TVB sweep-derived trajectory and multi-seed modality comparison via `compose_paired_figure`.

# %%
ref_path = pathlib.Path("figures/Lehue_2025_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Lehue_2025_ref_fig.jpg")
fig_cmp = l25.plot_lehue2025_paired_comparison(sweep_res, mod_res, ref_path)
plt.show()

# %% [markdown]
# ## 4. Takeaways
#
# - **Sweep-derived dual neuromodulation**: Every stage shift `(ΔG, Δa_e)` is extracted directly from the `12×12` Vulkan sweep using `euccorr = euclid / max(|r|, 1e-3)` and applied to both empirical `VAChT` (ACh coupling) and `LC` (NA slope) maps across `3` seeded runs.
# - **Balanced BOLD FC & real community detection**: Replacing the hypersynchronized baseline with `P = 0.1`, static strength-scaled inhibition, and DC-centered Balloon–Windkessel integration produces modular BOLD FC (Panel D). On the empirical targets, `networkx` greedy modularity identifies **N1** as lowest `Q` (most integrated) and **N3** as highest `Q` (most segregated).
# - **`grid_shape` propagation**: `backend.sweep(..., grid=True)` propagates `grid_shape = (12, 12)` directly to `res_v.grid_view(...)` with no manual reshape workaround.
