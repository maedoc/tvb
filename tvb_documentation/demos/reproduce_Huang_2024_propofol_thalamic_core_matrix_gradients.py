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
# # Reproducing Huang et al. (2024): Propofol Disrupts Thalamic Core–Matrix Functional Gradients
#
# **Citation**: Huang, Z., Mashour, G. A., & Hudetz, A. G. (2024).
# *Propofol disrupts the functional core-matrix architecture of the thalamus in humans.*
# **Nature Communications**, 15, 7496.
# DOI: [10.1038/s41467-024-51837-1](https://doi.org/10.1038/s41467-024-51837-1).
#
# **Licensing Note**: The companion *Nature Communications* article carries a `CC-BY-NC-ND 4.0` license.
# No manuscript PDF figure is copied, embedded, or composed in this demo. Every empirical panel is computed
# directly from the **CC0** OpenNeuro [`ds003171`](https://openneuro.org/datasets/ds003171) resting-state
# BOLD runs (`sub-02CB`: awake, light, deep; `TR = 2.0 s`) and the open `macshine/corematrix`
# `CALB1 − PVALB` thalamic gene-expression map (Muller et al., 2020, *NeuroImage*).
#
# ## Mathematical Formulation
# We model whole-brain cortical resting dynamics with TVB's excitatory–inhibitory reduced Wong–Wang model
# (`models.ReducedWongWangExcInh`) initialized at homeostatic E/I balance via analytical feedback inhibition control
# (`balance_fic_analytical`). To represent propofol's preferential disruption of diffusive **matrix**
# (calbindin-rich, transmodal-projecting) versus specific **core** (parvalbumin-rich, sensory-projecting)
# thalamocortical loops, we weight node-wise inhibitory gain `J_i` and recurrent excitation `w_p` by the
# empirical `CALB1 − PVALB` quantile profile $m_i \in [0, 1]$:
#
# $$J_i(d) = J_i^{\mathrm{FIC}} \cdot \big(1 + d\,(0.05 + 0.35\,m_i)\big), \qquad
#   w_{p,i}(d) = 1.4 \cdot \big(1 - 0.12\,d\,m_i\big).$$
#
# ## Paper vs. Demo Scope
# | Aspect | Huang et al. (2024) | This Demo |
# |---|---|---|
# | Cohort | Univ. of Michigan 3T Philips propofol fMRI (`n = 27` rest + `n = 27` music, `TR = 1.4 s`; replications: HCP `n = 1,009`, UCLA `n = 116`, Michigan `TR = 0.8 s`, `n = 26` / `ds006623`) | Public CC0 proxy cohort: Western Univ. OpenNeuro `ds003171`, single-subject `sub-02CB` (`TR = 2.0 s`, raw unpreprocessed `restawake`, `restlight`, `restdeep`; no motion/slice-timing/skull-strip; `restlight` exhibits global co-fluctuation with elevated `EV1=0.411`) |
# | Parcellation & Reader | Schaefer-400 + 467 overlapping thalamic core/matrix voxels | `tvb.io.read_nifti1` (`sform` with `qform` fallback) → ~502 aligned coarse 3D parcels (`mean > p60` intensity mask) |
# | Gradient & Core–Matrix Map | Diffusion map embedding (`90%` sparsity, cosine affinity, `α = 0.5`, `t = 0`, Procrustes to HCP-217; max–min `G1` range, `13.3%` drop) + thalamocortical `GCC` + `CALB1 − PVALB` (Muller et al., 2020) | Normalized diffusion map embedding (`90%` row sparsity, cosine affinity, `α = 0.5`, `t = 0`, `p95 − p5` span; no Procrustes/`GCC`) + all `1,787` unmasked nonzero `calb_minus_pvalb.nii` voxels quantile-mapped onto a deterministic anatomical DK-68 unimodal (Core) → transmodal (Matrix) hierarchy |
# | Mechanistic Model | Empirical gradient/CPB analysis | TVB `ReducedWongWangExcInh` (`w_max = 0.2`, `G = 3.0`, canonical Deco/FastDMF scaling) + heterogeneous `(J_i, w_p)` `nb.sweep` (`depth ∈ [0, 0.6]`) + `Bold` |

# %% [markdown]
# ## 1. Empirical FC Gradient Contraction (`ds003171`) & `CALB1 − PVALB` Map
#
# We download `sub-02CB`'s awake, light, and deep resting-state BOLD NIfTIs (`~36 MB` each, parsed with zero
# `nibabel` dependency via `tvb.io.read_nifti1`, using `sform` with `qform` fallback), apply linear detrending, global signal regression,
# and 0.01–0.1 Hz bandpass filtering across spatially aligned coarse parcels, and measure principal FC gradient
# (`G1`) contraction alongside the `CALB1 − PVALB` core–matrix expression distribution.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.fcd import balance_fic_analytical
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import huang2024 as h24

emp = h24.load_huang2024_data()
print(
    f"Source: {emp['source']} | TR = {emp['tr_s']} s | "
    f"Aligned coarse parcels: {emp['n_parcels']} | CPB voxels: {emp['cpb_voxels'].size}"
)
for st in emp["states"]:
    m = emp["state_metrics"][st]
    print(
        f"  {h24.STATE_LABELS[st]:6s} | EV1={m['ev1']:6.1f} ({m['ev1_frac']:.3f}) | "
        f"span={m['span_scaled']:.3f} | r(G1,awake)={m['r_g1_awake']:.3f} | "
        f"segregation={m['segregation']:.3f}"
    )

fig_emp = h24.plot_empirical_huang2024(emp)
plt.show()

# %% [markdown]
# ## 2. Visible TVB `ReducedWongWangExcInh` Heterogeneous Core–Matrix Sweep
#
# Using `connectivity_68.zip` (zero-diagonal, canonical Deco/FastDMF `w_max = 0.2` scaling), we solve `balance_fic_analytical` at `G = 3.0`
# (yielding realistic `mean J_i ≈ 1.40` rather than over-inhibiting at `w_max = 1.0`),
# map the empirical `CALB1 − PVALB` quantiles onto a deterministic anatomical unimodal → transmodal DK-68 hierarchy
# (`matrix_w ∈ [0, 1]`, with V1/A1/S1/M1 assigned to Core ≈ 0 and prefrontal/PCC/precuneus/IPL/MTG to Matrix ≈ 1),
# and sweep both `ctx.J_i` and `ctx.w_p` across 6 propofol disruption depths via `nb.sweep` (`dt = 2.0 ms`,
# `640 s` = `301` post-burn-in TRs at `bold_period = 2000 ms`, matching `ds003171`'s `TR = 2.0 s`, Fisher-z
# ensemble-averaged across `4` noise seeds to lower the matched-bandwidth white-noise `|FC|` floor to `~0.045`).

# %%
conn = Connectivity.from_file("connectivity_68.zip")
conn.configure()
w = conn.weights.copy()
np.fill_diagonal(w, 0.0)
w = 0.2 * w / np.maximum(float(w.max()), 1e-12)
lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths, 0.0)
n_nodes = conn.number_of_regions

g_cpl = 3.0
ji_base = balance_fic_analytical(w, G=g_cpl)
print(f"FIC balance at G={g_cpl:.1f} (w_max=0.2): mean J_i={ji_base.mean():.3f}, max J_i={ji_base.max():.3f}")
matrix_w = h24.compute_matrix_weights(w, emp["cpb_voxels"], region_labels=conn.region_labels)
core_names = [str(conn.region_labels[i]) for i in np.argsort(matrix_w)[:6]]
mat_names = [str(conn.region_labels[i]) for i in np.argsort(matrix_w)[-6:]]
print(f"Core (lowest matrix_w): {core_names}")
print(f"Matrix (highest matrix_w): {mat_names}")

rww = models.ReducedWongWangExcInh(G=np.array([g_cpl]), J_i=ji_base)
ctx_sn = Subnetwork(
    name="ctx",
    model=rww,
    scheme=integrators.EulerStochastic(
        dt=2.0,
        noise=integrators.noise.Additive(nsig=np.array([5e-5, 5e-5]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=100.0)],
)
ctx_sn.projections = [intra(ctx_sn, "S_e", "S_e", weights=w, lengths=lengths, cv=4.0, coupling=Linear(a=1.0))]
nets = NetworkSet(subnets=[ctx_sn]).configure()

# Stay within the stable pre-bifurcation regime (depth ∈ [0, 0.6]) to avoid global hypersynchrony rebound.
depth_grid = np.linspace(0.0, 0.6, 6, dtype=np.float64)
ji_sweep = np.array([ji_base * (1.0 + d * (0.05 + 0.35 * matrix_w)) for d in depth_grid], dtype=np.float64)
wp_sweep = np.array([1.4 * (1.0 - 0.12 * d * matrix_w) for d in depth_grid], dtype=np.float64)

seeds = (42, 43, 44, 45)
bold_runs = []
elapsed_tot = 0.0
for sd in seeds:
    sw_i = nb.sweep(
        nets,
        simulation_length=640000.0,
        burn_in_ms=40000.0,
        monitor="bold",
        bold_period=2000.0,
        seed=sd,
        device="cpu",
        **{"ctx.J_i": ji_sweep, "ctx.w_p": wp_sweep},
    )
    bold_runs.append(np.asarray(sw_i.bold["ctx"], dtype=np.float64))
    elapsed_tot += float(sw_i.elapsed_seconds)
print(f"nb.sweep elapsed ({len(seeds)} seeds): {elapsed_tot:.2f} s | BOLD shape: {bold_runs[0].shape}")

# %% [markdown]
# ## 3. Simulated Within-Pole `|FC|` & Gradient Collapse (Preprocessed BOLD)
#
# As matrix-weighted inhibitory gain rises and recurrent matrix coupling weakens within the stable regime
# (`depth ∈ [0, 0.6]`), simulated BOLD is linearly detrended, global-signal regressed, and `[0.01, 0.1] Hz`
# bandpass-filtered to match the empirical `ds003171` pipeline. We compute FC with `tvb.analyzers.fcd.compute_fc`,
# Fisher-z average across `4` noise seeds (`301` TRs each) **before** taking `|FC|`, and report excess `|FC|` above the
# matched-bandwidth Gaussian white-noise surrogate floor (`~0.045`). With canonical Deco/FastDMF scaling (`w_max = 0.2`,
# `G = 3.0`), selective matrix disruption lowers transmodal matrix `|FC|`, pole segregation, `r(G1, awake)`, and `r(FC, SC)`
# while preserving unimodal core `|FC|`, matching the manuscript's directional prediction (still a cortex-only proxy without explicit thalamic relays).

# %%
sim_res = h24.analyze_simulated_gradients_multiseed(bold_runs, matrix_w)
iu_sc = np.triu_indices(n_nodes, k=1)
print(f"Matched {sim_res['n_tr']}-TR × {sim_res['n_seeds']}-seed white-noise |FC| floor = {sim_res['noise_floor']:.4f}")
for i, d in enumerate(depth_grid):
    r_sc = float(np.corrcoef(np.asarray(sim_res["records"][i]["fc"])[iu_sc], w[iu_sc])[0, 1])
    print(
        f"  depth={d:.2f} | seg={sim_res['segregation'][i]:.3f} | "
        f"r(G1,awake)={sim_res['r_g1_awake'][i]:.3f} | r(FC,SC)={r_sc:.3f} | "
        f"core|FC|={sim_res['core_fc'][i]:.4f} (ex={sim_res['core_fc_excess'][i]:+.4f}) | "
        f"matrix|FC|={sim_res['matrix_fc'][i]:.4f} (ex={sim_res['matrix_fc_excess'][i]:+.4f})"
    )

fig_sim = h24.plot_tvb_core_matrix_sweep(depth_grid, sim_res)
plt.show()
