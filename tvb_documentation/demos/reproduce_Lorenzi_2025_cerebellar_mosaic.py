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
# ## Scientific Motivation & TVB `mosaic` Architecture
# Whole-brain simulators conventionally assign a **single generic cortical mean-field model** to every brain region, including the cerebellum. Here we embed TVB's built-in 4-population cerebellar cortex mean-field model (`models.CerebellarMF`: `GrC`, `GoC`, `MLI`, `PC`) inside a closed-loop 126-node `mosaic` network coupled to a custom two-channel Deco–Wong–Wang model (`DecoWongWangDualChannelExpr`, Eqs. 22–26):
# - **Units & baseline drive**: `CerebellarMF` integrates firing rates in **kHz** (ms⁻¹); plotted rates multiply by `1000` (Hz). Demo drive `ext_mossy_khz = 0.315e-3` equals **`0.315 Hz`** (lower than the paper's nominal `4 Hz` mossy-fiber input). Because `use_legacy_goc_e_e=False` removes legacy GoC hyperpolarization, resting `GrC` is low (`~0.045 Hz`) while `PC` sits elevated and nearly flat (`~85 Hz`).
# - **Effective coupling gains (including `J_N = 0.15`)**: Inside `DecoWongWangDualChannelExpr`, long-range coupling enters as `G · J_N · a · c` with `G = 2.0`, `J_N = 0.15`. Thus:
#   - Excitatory cerebrum/DCN (`a = +0.25`): `G · a = +0.50`, **`G · J_N · a = +0.075`**.
#   - Inhibitory `PC → DCN` (`a = -0.25`): `G · a = -0.50`, **`G · J_N · a = -0.075`**. Because `CerebellarMF` emits `PC` in **kHz** (`~0.085`), incoming DCN row-sum magnitudes span **`|G · J_N · c_inh_pc| ≈ 0.0004–0.0071`** (mean **`~0.0030`**, vs. single max edge `~0.0013`) — still very small compared to `W_e · I_o = 0.382`, a unit-scaling limitation disclosed directly here.
# - **Paper vs. Demo scope**: Scaled down from **14-min (`1,167 TR`)** HPC runs to **`57.6 s` (`80 TR` total, `54 TR` post-burn-in)** (expect **`~10 min` on CPU** for 8 subjects × `57.6 s`; `619 s` measured). Intra-cerebellar parallel-fiber coupling uses **`a = 10.0`** (`INTRA_CRBL_GAIN`) in kHz units (`10.0 × GrC ≈ 4.5e-4 kHz`, matching the `0.315e-3 kHz` mossy-fiber drive scale), and upper-triangle **FC correlation (`_fc_upper_corr`)** is promoted as the primary metric ahead of secondary stochastic time-point BOLD MAE.

# %% [markdown]
# ## 1. Load & Inspect the HCP Multi-Scale Dataset (Zenodo `15181392`)
#
# We inspect the number of subjects, structural connectivity shapes and weight ranges (`weights_126`, `weights_27`, `w_c2d`), and empirical resting-state BOLD duration (`TR = 720 ms`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import data_utils, lorenzi2025 as lz

dataset = data_utils.load_lorenzi_dataset(max_subjects=8)
s0 = dataset["subjects"][dataset["subject_ids"][0]]
w126 = s0["weights_126"]
w_c2d = w126[np.ix_(lz.CEREB_DCN_INDICES, lz.CRBL_CTX_INDICES)]
print(f"Loaded {len(dataset['subject_ids'])} HCP subjects: {dataset['subject_ids']}")
print(f"w126 shape={w126.shape}, max={w126.max():.4f} | w27 shape={s0['weights_27'].shape}, max={s0['weights_27'].max():.4f}")
print(f"w_c2d (PC→DCN) max={w_c2d.max():.5f} | emp_bold shape={s0['emp_bold'].shape} ({s0['emp_bold'].shape[0]*0.72/60:.1f} min @ TR=0.72 s)")

# %% [markdown]
# ## 2. Build & Verify `DecoWongWangDualChannelExpr` and Closed-Loop `cMF-TVB` `mosaic`
#
# We explicitly construct both subnetworks (`models.CerebellarMF` for the 27 SUIT cerebellar cortex nodes and `DecoWongWangDualChannelExpr` for the 99 cerebral + DCN nodes), wire verified integer `cvar` indices (`0="mossy"`, `1="parallel"` on `CerebellarMF`; `0="c_exc"`, `1="c_inh_pc"` on `DecoWongWangDualChannelExpr`), inspect `NetworkSet.summary()`, and verify C++ `ExprVm` parity.

# %%
ww_model = lz.DecoWongWangDualChannelExpr(G=np.array([2.0]))
x0 = np.array([[0.12], [0.08]])
c0 = np.array([[0.25], [-0.04]])
max_diff = data_utils.verify_exprvm_parity(ww_model, x0, c0)
print(f"DecoWongWangDualChannelExpr C++ ExprVm parity verified (max |Δ| = {max_diff:.2e})")

crbl_sn = Subnetwork(
    name="crbl_ctx",
    model=models.CerebellarMF(
        external_input_ex_ex=np.array([0.315e-3]),
        external_input_in_ex=np.array([0.315e-3]),
        use_legacy_goc_e_e=np.array([False]),
        variables_of_interest=("GrC", "GoC", "MLI", "PC"),
    ),
    scheme=lz._crbl_scheme(dt=0.1, seed=100),
    nnodes=len(lz.CRBL_CTX_INDICES),
    node_indices=lz.CRBL_CTX_INDICES,
    monitors=[monitors.TemporalAverage(period=4.0), monitors.Bold(period=720.0)],
)
cdcn_sn = Subnetwork(
    name="cereb_dcn",
    model=ww_model,
    scheme=lz._ww_scheme(dt=0.1, seed=1100),
    nnodes=len(lz.CEREB_DCN_INDICES),
    node_indices=lz.CEREB_DCN_INDICES,
    monitors=[monitors.TemporalAverage(period=4.0), monitors.Bold(period=720.0)],
)
crbl_sn.projections = [
    intra(crbl_sn, 0, 1, weights=s0["weights_27"], lengths=s0["lengths_27"], cv=3.0, coupling=Linear(a=lz.INTRA_CRBL_GAIN))
]
cdcn_sn.projections = [
    intra(cdcn_sn, 0, 0,
          weights=w126[np.ix_(lz.CEREB_DCN_INDICES, lz.CEREB_DCN_INDICES)],
          lengths=s0["lengths_126"][np.ix_(lz.CEREB_DCN_INDICES, lz.CEREB_DCN_INDICES)],
          cv=3.0, coupling=Linear(a=0.25))
]
cmf_example = NetworkSet(
    subnets=[crbl_sn, cdcn_sn],
    projections=[
        inter(cdcn_sn, crbl_sn, 0, 0,
              weights=w126[np.ix_(lz.CRBL_CTX_INDICES, lz.CEREB_DCN_INDICES)],
              lengths=s0["lengths_126"][np.ix_(lz.CRBL_CTX_INDICES, lz.CEREB_DCN_INDICES)],
              cv=3.0, coupling=Linear(a=0.02)),
        inter(crbl_sn, cdcn_sn, 3, 1,
              weights=w_c2d,
              lengths=s0["lengths_126"][np.ix_(lz.CEREB_DCN_INDICES, lz.CRBL_CTX_INDICES)],
              cv=3.0, coupling=Linear(a=-0.25)),
    ],
).configure()
print(cmf_example.summary())

# %% [markdown]
# ## 3. Curated Intra-Cerebellar Structural Connectivity (Fig. 2B)
#
# The 33-node cerebellar subnetwork comprises 27 cerebellar cortical regions (10 left, 10 right, and 7 vermis lobules — `Vermis_I_IV`, `Vermis_V`, and `Vermis_CrusI` are absent from SUIT-27) and 6 deep cerebellar nuclei (`Dentate`, `Interposed`, `Fastigial`).

# %%
w33 = w126[np.ix_(np.arange(93, 126), np.arange(93, 126))]
lab33 = s0["labels_126"][93:126]
fig_2b = lz.plot_fig2b_cerebellar_chord(w33, lab33)
plt.show()

# %% [markdown]
# ## 4. Open-Loop Multi-Node Cerebellar Benchmarks (Fig. 4)
#
# Isolated 27-node cerebellar networks are driven by constant **`0.315 Hz` (`0.315e-3 kHz`)** mossy-fiber background input across all 8 HCP subjects, comparing `CerebellarMF` against built-in `ReducedWongWang` (`WW`), `WilsonCowan` (`WC`), and `Generic2dOscillator` (`GO`).
#
# > **Short-run divergence (Fig. 4C):** Whereas the paper's `14-min`, `4 Hz` HPC runs show `CRBL MF < WW, WC, GO`, in this `57.6 s`, `0.315 Hz` run we report upper-triangle **FC correlation `r(sim, emp)`** as the primary metric alongside secondary per-region min-max BOLD MAE. Also note the depressed `GrC` and elevated flat `PC` firing rates printed below from `use_legacy_goc_e_e=False` at `0.315 Hz`.

# %%
open_res = lz.run_open_loop_study(dataset, sim_len_ms=57600.0)
print(f"Open-loop backend: {open_res['backend']}")
print("Open-loop sub-0 mean firing rates (Hz, vs. ~4 Hz paper drive):",
      {k: round(v, 3) for k, v in open_res["example_pop_means_hz"].items()})
for k, v in open_res["mae_regional"].items():
    print(f"  {k:8s} FC r(sim,emp) [primary] = {open_res['fc_corr'][k].mean():+.4f} | BOLD MAE [secondary] = {v.mean():.4f}")
fig_4 = lz.plot_fig4_open_loop(open_res)
plt.show()

# %% [markdown]
# ## 5. Closed-Loop Whole-Brain `cMF-TVB` vs. Homogeneous `TVB` (Figs. 5–6)
#
# We compare the 126-node closed-loop `cMF-TVB` network against the homogeneous Wong–Wang `TVB` control across cerebellar cortex (Fig. 5), DCN (Fig. 6A), and whole brain (Fig. 6B).
#
# > **Observed short-run caveat (Fig. 6A):** Unlike the paper's `14-min` steady-state HPC result, in this `57.6 s` (`54 TR` post-burn-in) run slow hemodynamic transients remain substantial and `PC → DCN` coupling in kHz units is small (`|G · J_N · c_inh_pc| ≈ 0.0004–0.0071`, mean `~0.0030` across DCN incoming row sums). We report upper-triangle FC correlation as primary metric alongside secondary BOLD MAE.

# %%
closed_res = lz.run_closed_loop_study(dataset, sim_len_ms=57600.0)
print(f"Closed-loop backend: {closed_res['backend']}")
print("Closed-loop mean cerebellar firing rates (Hz, all 8 subj):",
      {k: round(v, 3) for k, v in closed_res["pop_means_hz"].items()})
for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb"):
    print(f"  {k:10s} FC r(sim,emp) [primary] = {closed_res['fc_corr'][k].mean():+.4f} | BOLD MAE [secondary] = {closed_res['mae'][k].mean():.4f}")
diff_seeds = float(np.max(np.abs(open_res["example_rates_hz"] - closed_res["example_rates_hz"])))
print(f"Independent-seed difference check (open seed=42 vs. closed seed=100, Left Crus II max |Δ rate| = {diff_seeds:.4f} Hz)")
fig_5 = lz.plot_fig5_closed_loop_crbl(closed_res)
plt.show()

# %%
fig_6 = lz.plot_fig6_dcn_and_wholebrain(closed_res)
plt.show()

# %% [markdown]
# ## 6. Emergent Cerebellar Rhythms (Fig. 7 & Supp. Fig. 5)
#
# Welch PSDs are computed via `tvb.analyzers.spectral.compute_welch_psd` on the 250 Hz `TemporalAverage` traces of `GrC`, `GoC`, `MLI`, and `PC`. Band power uses `np.trapezoid` over disjoint bands: $\delta$ (`0.4–4`), $\theta$ (`4–8`), $\alpha$ (`8–13`), $\beta$ (`13–30`), and $\gamma$ (`30–100 Hz`).
#
# > **Short-run spectral divergence (Fig. 7A–C):** Whereas the paper reports **theta-predominant** peaks (`3, 6, 11, 20, 64 Hz`) and clear regional heterogeneity, in this `0.315 Hz` demo run **Fig. 7A is gamma-dominated across all 4 populations** (`GrC ~32`, `GoC ~24`, `MLI ~48`, `PC ~35` vs. beta `~4–11`), **Fig. 7B is an essentially flat noisy broadband spectrum (`0.45–0.55` across `0–100 Hz`)** (with Supp. Fig. 5 `GrC` PSD rising toward `100 Hz`), and **Fig. 7C shows mild regional variation (`~65–76%` gamma)** across all 27 cerebellar cortical regions.

# %%
fig_7 = lz.plot_fig7_rhythms(closed_res, fs_hz=250.0)
plt.show()

# %%
fig_s5 = lz.plot_supp_fig5_psd(closed_res, fs_hz=250.0)
plt.show()

# %% [markdown]
# ## 7. Supplemental FC Matrices & Non-Degenerate Table 3 BOLD Coherence
#
# > **Duration & Welch-window caveats:**
# > - **Supp. Figs. 3–4 (FC):** Empirical FC uses all **`1,200` TRs (`14.4 min`)**, whereas simulated FC uses **`54` TRs (`38.9 s`)** post-burn-in, reducing FC sampling noise relative to shorter runs though still short of `1,200` TRs.
# > - **Table 3 (BOLD coherence):** Setting `nperseg = len(ts)` (`54`) collapses Welch coherence to **identically `1.0000`** (a single segment!). Moreover, with a shared `nperseg = 18` (`noverlap = 9`), comparing `1,200` empirical TRs directly against `54` simulated TRs suffers severe finite-DOF magnitude-squared coherence (MSC) null bias (i.i.d. white noise yields mean MSC `~0.21–0.23` at `54` TRs vs. `~0.009` at `1,200` TRs). Here we average empirical coherence over matched non-overlapping **`54`-TR windows** (`22` windows from `1,200` TRs) using the **exact same shared `nperseg = max(4, min(128, sim_n_trs // 3))`** (`18`) so both empirical and simulated Table 3 matrices carry the same finite-DOF bias, while also reporting the full `1,200`-TR empirical mean for transparency. Treat p-values as illustrative demo-scale checks rather than converged `1,167 TR` HPC benchmarks.

# %%
fig_s3 = lz.plot_supp_fig3_fc(open_res)
plt.show()

# %%
fig_s4 = lz.plot_supp_fig4_fc(closed_res)
plt.show()
print(lz.summarize_table3_coherence(closed_res))
