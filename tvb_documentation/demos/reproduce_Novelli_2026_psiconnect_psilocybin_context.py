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
# # Reproducing Novelli et al. (2026): PsiConnect Context-Dependent Psilocybin Dynamics
#
# **Citation**: Novelli, L., Stoliker, D., Barta, T., Greaves, M. D., Chopra, S., Jackson, J.,
# Kwee, J., Pang, J. C., Williams, M. L., & Razi, A. (2026).
# *PsiConnect: Multimodal Neuroimaging of Context-Dependent Brain and Behaviour Dynamics under Psilocybin.*
# **Scientific Data**, 13, 1407.
# DOI: [10.1038/s41597-026-07312-1](https://doi.org/10.1038/s41597-026-07312-1).
#
# **Licensing Note**: The companion *Scientific Data* article carries a `CC-BY-NC-ND 4.0` license, while
# OpenNeuro dataset [`ds006110`](https://openneuro.org/datasets/ds006110) is **CC0**. No manuscript PDF
# figure is copied, embedded, or composed here. All empirical panels are computed directly from compact
# CC0 phenotype TSVs (`ASC-11`, `MEQ-30`, `EDI`, `INTENSITY`) and `sub-PC001` fMRIPrep confound traces across
# `meditation`, `music`, and `movie` contexts (`< 13 MB` total — no 66 MB BOLD or 90 MB EEG download).
#
# ## Mathematical Formulation
# We model whole-brain resting and task-context dynamics with TVB's excitatory–inhibitory reduced Wong–Wang
# model (`models.ReducedWongWangExcInh`) initialized at analytical feedback inhibition control
# (`balance_fic_analytical`). A 2D sweep varies **5-HT2A gain** $s_{\mathrm{5HT2A}}$ (weighted by a smooth
# transmodal hub proxy $h_i \in [0, 1]$) against **external sensory-context drive** $\Delta I_o$ (weighted
# toward posterior sensory cortex $p_i \in [0, 1]$, spanning `meditation → music → movie`):
#
# $$w_{p,i}(s) = 1.4 \cdot \big(1 + 0.20\,s_{\mathrm{5HT2A}}\,h_i\big), \qquad
#   I_{o,i}(\Delta I_o) = 0.382 + \Delta I_o\,p_i.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Novelli et al. (2026) | This Demo |
# |---|---|---|
# | Dataset | Full multimodal PsiConnect (fMRI + EEG + scales) | Compact CC0 TSVs (`ASC-11`/`EDI`/`MEQ-30` + `sub-PC001` confounds, `< 13 MB`) |
# | Contexts | Rest, meditation, music, movie (`ses-01` vs `ses-02`) | Empirical `meditation`/`music`/`movie` confounds + 2D sensory-drive axis |
# | 5-HT2A Map | External PET density map | Structural hub-degree transmodal proxy on TVB DK-68 |
# | Mechanistic Model | Empirical resource descriptor | TVB `ReducedWongWangExcInh` 2D `nb.sweep` (`Bold`, FCD KS, metastability, `LZc`) |

# %% [markdown]
# ## 1. Empirical Cohort Phenotypes & Context × Session Global-Signal `LZc` (`ds006110`)
#
# We fetch the compact CC0 phenotype tables (`n = 65` demographics, `ses-01` vs `ses-02` `ASC-11`, `EDI`)
# and `sub-PC001` fMRIPrep confound time series across `meditation`, `music`, and `movie` runs, highlighting
# how increasing external sensory drive moderates the acute psilocybin `ΔLZc` shift
# (note: median head motion `FD` rises `0.11 → 0.15 → 0.21` across contexts in `ses-02`, a confound for global-signal `LZc`).

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.fcd import balance_fic_analytical
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import novelli2026 as n26

emp = n26.load_novelli2026_data()
print(f"Source: {emp['source']} | Cohort rows: {emp['n_cohort']} | Mean EDI_TWO: {emp['edi_two_mean']:.2f}")
for ses in ("ses-01", "ses-02"):
    for task in ("meditation", "music", "movie"):
        st = emp["context_stats"][ses][task]
        print(
            f"  {ses} {task:10s} | n_TR={int(st['n_tr']):3d} | gs_std={st['gs_std']:5.2f} | "
            f"FD_med={st['fd_med']:.3f} | gs_LZc={st['gs_lzc']:.3f}"
        )

fig_emp = n26.plot_empirical_novelli2026(emp)
plt.show()

# %% [markdown]
# ## 2. Visible TVB `ReducedWongWangExcInh` 2D Sweep (`5-HT2A Gain × Sensory Context`)
#
# Using `connectivity_68.zip` (zero-diagonal, max-normalized), we build the 16-point Cartesian product of
# `s_5HT2A ∈ [0.0, 0.33, 0.67, 1.0]` and `ΔI_o ∈ [0.0, 0.02, 0.04, 0.06]` and run `nb.sweep` with
# `bold_period = 1000 ms`, `seed = 42`.

# %%
conn = Connectivity.from_file("connectivity_68.zip")
conn.configure()
w = conn.weights.copy()
np.fill_diagonal(w, 0.0)
w = w / np.maximum(float(w.max()), 1e-12)
lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths, 0.0)
n_nodes = conn.number_of_regions

# Lower coupling (g_cpl=1.2) keeps the network below global hypersynchrony for clearer dynamic range.
g_cpl = 1.2
ji_base = balance_fic_analytical(w, G=g_cpl)
h_5ht2a, sensory_w = n26.build_receptor_and_sensory_maps(w, conn.centres)

rww = models.ReducedWongWangExcInh(G=np.array([g_cpl]), J_i=ji_base)
ctx_sn = Subnetwork(
    name="ctx",
    model=rww,
    scheme=integrators.EulerStochastic(
        dt=1.0,
        noise=integrators.noise.Additive(nsig=np.array([5e-5, 5e-5]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=100.0)],
)
ctx_sn.projections = [intra(ctx_sn, "S_e", "S_e", weights=w, lengths=lengths, cv=4.0, coupling=Linear(a=1.0))]
nets = NetworkSet(subnets=[ctx_sn]).configure()

s_grid = np.linspace(0.0, 1.0, 4, dtype=np.float64)
ctx_grid = np.linspace(0.0, 0.06, 4, dtype=np.float64)
wp_list, io_list = [], []
for s_val in s_grid:
    for c_val in ctx_grid:
        wp_list.append(1.4 * (1.0 + 0.20 * s_val * h_5ht2a))
        io_list.append(0.382 + c_val * sensory_w)

sweep_res = nb.sweep(
    nets,
    simulation_length=200000.0,
    burn_in_ms=20000.0,
    monitor="bold",
    bold_period=1000.0,
    seed=42,
    device="cpu",
    **{"ctx.w_p": np.asarray(wp_list, dtype=np.float64), "ctx.I_o": np.asarray(io_list, dtype=np.float64)},
)
bold_all = np.asarray(sweep_res.bold["ctx"], dtype=np.float64)
print(f"nb.sweep elapsed: {sweep_res.elapsed_seconds:.2f} s | BOLD shape: {bold_all.shape}")

# %% [markdown]
# ## 3. FCD KS Distance, Proxy Metastability & `LZc` Interaction Maps
#
# We evaluate `fcd_ks_distance` (relative to baseline `s_5HT2A = 0, ΔI_o = 0`), TVB's
# `compute_proxy_metastability_metric`, mean regional `compute_lzc`, and mean `|FC|` across all 16 points
# (single-seed `seed=42` heatmaps reflect finite-sample variability and modest dynamic ranges).

# %%
metrics = n26.analyze_2d_context_sweep(bold_all, s_grid, ctx_grid, tr_s=1.0)
print(
    f"LZc range: [{metrics['lzc'].min():.3f}, {metrics['lzc'].max():.3f}] | "
    f"Metastability range: [{metrics['metastability'].min():.4f}, {metrics['metastability'].max():.4f}] | "
    f"FCD KS max: {metrics['fcd_ks'].max():.3f}"
)
print("LZc matrix (rows=s_5HT2A, cols=ΔI_o):\n", np.round(metrics["lzc"], 3))

fig_sim = n26.plot_2d_context_heatmaps(s_grid, ctx_grid, metrics)
plt.show()
