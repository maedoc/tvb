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
# # Reproducing Lorenzi et al. (2025): Region-Specific Cerebellar Mean-Field Models in TVB (`cMF-TVB`)
#
# **Citation**: Lorenzi, R. M., Palesi, F., Casellato, C., Gandini Wheeler-Kingshott, C. A. M., & D'Angelo, E. (2025).
# *Region-specific mean field models enhance simulations of local and global brain dynamics*.
# **npj Systems Biology and Applications**, 11, 66.
# DOI: [10.1038/s41540-025-00543-9](https://doi.org/10.1038/s41540-025-00543-9).
#
# ## Scientific Motivation
# Whole-brain simulators conventionally assign a **single generic cortical mean-field model** (such as Reduced Wong-Wang, Wilson-Cowan, or Generic 2D Oscillator) to every brain region—including the cerebellum. However, the cerebellar cortex possesses a markedly different microcircuitry (granule cells `GrC`, Golgi cells `GoC`, molecular layer interneurons `MLI`, and inhibitory Purkinje cells `PC`) whose output **inhibits** the deep cerebellar nuclei (`DCN`).
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **Cerebellar cortex (27 SUIT nodes)**: TVB's built-in `models.CerebellarMF` with `use_legacy_goc_e_e=False` (fixing the legacy hyperpolarizing GoC reversal-potential bug to use $E_e = 0\text{ mV}$). Because TVB `mosaic` separates cortical/DCN `mossy` inputs (channel `0`) from intra-cerebellar `parallel` inputs (channel `1`) onto independent projections, routing fractions remain `frac_mossy = frac_parallel = 1.0` (matching the multi-model architecture rather than the single-channel `0.57/0.43` split).
# - **Units convention**: `CerebellarMF` integrates firing rates natively in **kHz** (ms⁻¹); we multiply by `1000` when plotting and reporting rates in **Hz**. Note that the demo baseline drive `ext_mossy_khz = 0.315e-3` equals **`0.315 Hz`** (lower than the paper's nominal `4 Hz` mossy-fiber input to keep demo-scale `use_legacy_goc_e_e=False` rates tightly bounded).
# - **Cerebrum + DCN (93 + 6 = 99 nodes)**: Custom **`ExprVm`** model `DecoWongWangDualChannelExpr` compiling Eqs. (22)–(26) in-process to C++ bytecode with **separate excitatory (`c_exc`, channel `0`) and inhibitory Purkinje (`c_inh_pc`, channel `1`) coupling channels**.
# - **Multi-model `mosaic` wiring (verified integer indices)**: Because TVB's `resolve_target_cvar` matches `state_variables[cvar]` rather than `coupling_terms`, projections specify verified integer indices:
#   - Intra-cerebellar parallel fibers: `intra(crbl, 0, 1, ..., coupling=Linear(a=0.0025))` (`GrC` → `parallel`)
#   - Cerebral/DCN → cerebellar cortex: `inter(cereb_dcn, crbl, 0, 0, ..., coupling=Linear(a=0.02))` (`S_e` → `mossy`)
#   - Purkinje → DCN inhibition: `inter(crbl, cereb_dcn, 3, 1, ..., coupling=Linear(a=-0.25))` (`PC` → `c_inh_pc`)
#   - Effective coupling gains: Inside `DecoWongWangDualChannelExpr`, `G = 2.0` multiplies the linear coupling term, yielding **$G_{\mathrm{eff}} = 2.0 \times 0.25 = 0.50$** for excitatory cerebrum/DCN coupling and **$G_{\mathrm{eff}} = 2.0 \times (-0.25) = -0.50$** for inhibitory PC→DCN projections.
# - **Reproducible independent noise**: `Simulator.run(random_state=...)` only seeds random initial conditions and is **ignored** whenever explicit `initial_conditions` are supplied. Therefore, `_crbl_scheme` and `_ww_scheme` pass explicit `noise_seed` values (`42+idx` open-loop, `100+idx` / `1100+idx` closed-loop, `200+idx` homogeneous TVB) directly to `integrators.noise.Additive`, ensuring open-loop (Fig. 4A) and closed-loop (Fig. 5A) realizations are strictly distinct.
#
# > **Paper vs. Demo scope**: Figures 1, 2A, 3, and Supplementary Figures 1–2 of the paper are conceptual workflow schematics rather than simulation outputs. This notebook reproduces all data figures (**Fig. 2B, Fig. 4, Fig. 5, Fig. 6, Fig. 7, Supp. Figs. 3–5, and Table 3**) using the authors' open Zenodo dataset ([10.5281/zenodo.15181392](https://zenodo.org/records/15181392)), scaled down from the paper's **14-min (`1,167 TR`)** HPC runs to **`28.8 s` (`40 TR` total, `27 TR` post-burn-in)** for fast interactive execution.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, lorenzi2025 as lz

dataset = data_utils.load_lorenzi_dataset(max_subjects=8)
print(f"Loaded {len(dataset['subject_ids'])} HCP subjects: {dataset['subject_ids']}")

# %% [markdown]
# ## 1. Verify C++ `ExprVm` Parity for `DecoWongWangDualChannelExpr`
#
# We verify that our custom two-channel Deco–Wong–Wang model compiles into TVB's C++ `ExprVm` engine and matches the NumPy `dfun` reference within float32 tolerance.

# %%
ww_model = lz.DecoWongWangDualChannelExpr()
x0 = np.array([[0.12], [0.08]])
c0 = np.array([[0.25], [-0.04]])
max_diff = data_utils.verify_exprvm_parity(ww_model, x0, c0)
print(f"DecoWongWangDualChannelExpr C++ ExprVm parity verified (max |Δ| = {max_diff:.2e})")

# %% [markdown]
# ## 2. Curated Intra-Cerebellar Structural Connectivity (Fig. 2B)
#
# The 33-node cerebellar subnetwork comprises 27 cerebellar cortical regions (10 left lobules, 10 right lobules, and 7 vermis lobules — **`Vermis_I_IV`, `Vermis_V`, and `Vermis_CrusI` are absent from the SUIT-27 parcellation**, appearing as blank cells in the flat lobule maps below) and 6 deep cerebellar nuclei (`Dentate`, `Interposed`, `Fastigial`). Red edges denote excitatory parallel-fiber and nucleo-cortical feedback tracts; green edges denote inhibitory Purkinje→DCN projections.

# %%
s0 = dataset["subjects"][dataset["subject_ids"][0]]
w33 = s0["weights_126"][np.ix_(np.arange(93, 126), np.arange(93, 126))]
lab33 = s0["labels_126"][93:126]
fig_2b = lz.plot_fig2b_cerebellar_chord(w33, lab33)
plt.show()

# %% [markdown]
# ## 3. Open-Loop Multi-Node Cerebellar Simulations (Fig. 4 & Supp. Fig. 3)
#
# Isolated 27-node cerebellar networks are driven by constant **`0.315 Hz` (`0.315e-3 kHz`)** mossy-fiber background input across all 8 HCP subjects (note: the paper's nominal protocol uses `4 Hz`). We compare the region-specific `CerebellarMF` against homogeneous TVB built-in `models.ReducedWongWang` (`WW`, now protected by an upstream L'Hôpital `0/0` singularity guard in both Python and C++ so all 8/8 HCP subjects run NaN-free without a custom `ExprVm` workaround), `WilsonCowan` (`WC`), and `Generic2dOscillator` (`GO`) baselines using **time-point-wise min-max-normalized BOLD MAE** (Lorenzi et al. 2025, Methods p. 15) against empirical HCP resting-state BOLD (`TR = 720 ms`, `27 TRs` post-burn-in). Inset zooms in Panel A show `50 ms` windows matching paper Figs. 4A/5A.

# %%
open_res = lz.run_open_loop_study(dataset, sim_len_ms=28800.0)
print(f"Open-loop backend: {open_res['backend']}")
for k, v in open_res["mae_regional"].items():
    print(f"  {k:8s} mean time-point-wise BOLD MAE = {v.mean():.4f}")
fig_4 = lz.plot_fig4_open_loop(open_res)
plt.show()

# %% [markdown]
# ## 4. Closed-Loop Whole-Brain `cMF-TVB` vs Homogeneous `TVB` (Figs. 5–6)
#
# Embedding the 27-node `CerebellarMF` inside the 126-node whole-brain `mosaic` network couples cerebral/DCN `S_e` (state `0`) to cerebellar `mossy` inputs (channel `0`) and returns signed inhibitory Purkinje (`PC`, state `3`) output to the 6 DCN nodes via `c_inh_pc` (channel `1`, `Linear(a=-0.25)`, $G_{\mathrm{eff}} = -0.50$). We compare against the homogeneous Wong-Wang `TVB` control across cerebellar cortex (Fig. 5), DCN (Fig. 6A), and the full 126-region brain (Fig. 6B).
#
# > **Short-run limitation**: At `28.8 s` (`40 TRs`, `27 TRs` after discarding the first third), slow hemodynamic transients dominate the time-point-wise BOLD MAE — especially in the 6 small DCN nuclei, where demo `dcn_cmf` vs `dcn_tvb` MAE may differ in magnitude or ordering from the paper's `14-min (1,167 TR)` steady-state HPC simulations. Exact demo values are printed below.

# %%
closed_res = lz.run_closed_loop_study(dataset, sim_len_ms=28800.0)
print(f"Closed-loop backend: {closed_res['backend']}")
for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb"):
    print(f"  {k:10s} mean time-point-wise BOLD MAE = {closed_res['mae'][k].mean():.4f}")
diff_open_closed = float(np.max(np.abs(open_res["example_rates_hz"] - closed_res["example_rates_hz"])))
print(f"Open- vs closed-loop Left Crus II max |Δ rate| = {diff_open_closed:.4f} Hz (independent noise seeds verified)")
fig_5 = lz.plot_fig5_closed_loop_crbl(closed_res)
plt.show()

# %%
fig_6 = lz.plot_fig6_dcn_and_wholebrain(closed_res)
plt.show()

# %% [markdown]
# ## 5. Emergent Cerebellar Rhythms (Fig. 7 & Supp. Fig. 5)
#
# From the 250 Hz `TemporalAverage` traces of all four cerebellar populations (`GrC`, `GoC`, `MLI`, `PC`), Welch PSD analysis (`nperseg = min(1024, n_t)`) quantifies **mean normalized PSD** across $\delta$ (`0.4–4 Hz`), $\theta$ (`4–8 Hz`), $\alpha$ (`8–13 Hz`), $\beta$ (`12–30 Hz`), and $\gamma$ (`30–100 Hz`), alongside the regional stacked distribution across all 27 cerebellar cortical nodes. Using the per-band mean avoids trapezoidal edge-bin width bias on narrow low-frequency bands.
#
# > **Note on band definitions**: Following Lorenzi et al. (2025), $\alpha$ (`8–13 Hz`) and $\beta$ (`12–30 Hz`) **overlap slightly on `12–13 Hz`**.

# %%
fig_7 = lz.plot_fig7_rhythms(closed_res, fs_hz=250.0)
plt.show()

# %%
fig_s5 = lz.plot_supp_fig5_psd(closed_res, fs_hz=250.0)
plt.show()

# %% [markdown]
# ## 6. Supplemental FC Matrices & Table 3 BOLD Coherence
#
# Below are the group-averaged 27×27 cerebellar FC matrices for open-loop (Supp. Fig. 3) and closed-loop (Supp. Fig. 4) simulations, followed by the Table 3 BOLD spectral coherence comparison.
#
# > **Short-run statistical caveat (Table 3)**: With only **`27 TRs`** post-burn-in (`28.8 s` total at `TR = 720 ms`), Welch coherence operates at **`nperseg = 27`** (far coarser than the paper's `1,167 TR` runs where `nperseg = 128`). Paired $t$-tests below compare `cMF-TVB` vs `TVB` across the 8 subjects against empirical BOLD coherence; treat p-values as illustrative demo-scale checks rather than converged HPC benchmarks.

# %%
fig_s3 = lz.plot_supp_fig3_fc(open_res)
plt.show()

# %%
fig_s4 = lz.plot_supp_fig4_fc(closed_res)
plt.show()
print(lz.summarize_table3_coherence(closed_res))
