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
# - **Units & baseline drive**: `CerebellarMF` integrates firing rates in **kHz** (ms⁻¹); plotted rates multiply by `1000` (Hz). We restore the manuscript's **`4.0 Hz`** mossy-fiber background drive (`ext_mossy_khz = 4.0e-3 kHz`, Results p. 3) with `use_legacy_goc_e_e=False`, which restores physiological GoC activity (`~1.53–1.57 Hz`, ~58× higher than the starved `0.315 Hz` drive), raises `GrC` (`~0.10 Hz`, still low end), increases `PC` variance (`std ~0.56 Hz` closed-loop), and flips the `Left/Right↔Vermis` cerebellar FC sign from negative (blue, `-0.189` at `0.315 Hz`) to positive (red, `+0.153` vs. empirical `+0.175`).
# - **Effective coupling gains (including `J_N = 0.15`)**: Inside `DecoWongWangDualChannelExpr`, long-range coupling enters as `G · J_N · a · c` with `G = 2.0`, `J_N = 0.15`:
#   - Excitatory cerebrum/DCN (`a = +0.25`): `G · a = +0.50`, **`G · J_N · a = +0.075`**.
#   - Inhibitory `PC → DCN` (`a = -2.5`, `lz.PC_DCN_GAIN`): `CerebellarMF` emits `PC` in **kHz** (`~0.085`), so the legacy `a = -0.25` gave median `|G · J_N · c_inh_pc| / (W_e · I_o) ≈ 0.0045` (weak modulation), while a naive `×10³` rescale would saturate the DCN (`18.5× W_e · I_o`). Using `a = -2.5` brings the median pathway ratio to **`0.0452`** (`min = 0.0103`, `max = 0.1851`, printed below) — no DCN saturation and richer DCN BOLD variance + FC correlation (`dcn_cmf = +0.1178` vs. `dcn_tvb = -0.1696`).
# - **Paper vs. Demo scope & runtime**: All 8 HCP subjects run for **`57.6 s` (`80 TR` total, `54 TR` post-burn-in)** at **`dt = 0.2 ms`** (verified against `dt = 0.1 ms`: `crbl_bold_corr = 0.9991`, `dcn_bold_corr = 0.9998`, `pop_rel_err = 0.0424`; we avoid `dt = 0.5 ms` where GoC shifts by 89%) using a GIL-free `ThreadPoolExecutor` (`max_workers = min(16, cpu_count)`) and vectorized `rFFT` Welch coherence (`max |Δ| ≈ 4e-14` vs. `scipy.signal.coherence`). Intra-cerebellar parallel-fiber coupling uses **`a = 10.0`** (`INTRA_CRBL_GAIN`). Paper Table 6 discards 36 s (`~50 TR`) on `14-min` (`1,167 TR`) runs; here `1/3` (`19.2 s = 26 TR`) is discarded to retain `54` post-burn-in TRs. Upper-triangle **FC correlation (`_fc_upper_corr`)** is the primary FC metric alongside **z-scored (demeaned) BOLD MAE** (immune to empirical scanner-unit DC offset `~1.06e4`) and secondary per-region min-max `[0, 1]` MAE.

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
l126 = s0["lengths_126"]
l_min = float(l126[l126 > 0].min())
d_min = l_min / 3.0
steps_exact = d_min / lz.DEFAULT_DT_MS
print(f"min SC length={l_min:.3f} mm -> min delay={d_min:.3f} ms = {steps_exact:.2f} steps at dt={lz.DEFAULT_DT_MS} ms (rounds to {int(round(steps_exact))})")
print(f"w_c2d (PC→DCN) max={w_c2d.max():.5f} | emp_bold shape={s0['emp_bold'].shape} ({s0['emp_bold'].shape[0]*0.72/60:.1f} min @ TR=0.72 s, mean={s0['emp_bold'].mean():.1f}, std={s0['emp_bold'].std():.1f})")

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
        external_input_ex_ex=np.array([lz.EXT_MOSSY_KHZ]),
        external_input_in_ex=np.array([lz.EXT_MOSSY_KHZ]),
        use_legacy_goc_e_e=np.array([False]),
        variables_of_interest=("GrC", "GoC", "MLI", "PC"),
    ),
    scheme=lz._crbl_scheme(dt=lz.DEFAULT_DT_MS, seed=100),
    nnodes=len(lz.CRBL_CTX_INDICES),
    node_indices=lz.CRBL_CTX_INDICES,
    monitors=[monitors.TemporalAverage(period=4.0), monitors.Bold(period=720.0)],
)
cdcn_sn = Subnetwork(
    name="cereb_dcn",
    model=ww_model,
    scheme=lz._ww_scheme(dt=lz.DEFAULT_DT_MS, seed=1100),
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
              cv=3.0, coupling=Linear(a=lz.PC_DCN_GAIN)),
    ],
).configure()
print(cmf_example.summary())

# %% [markdown]
# ## 3. Curated Intra-Cerebellar Structural Connectivity (Fig. 2B)
#
# The 33-node cerebellar subnetwork comprises 27 cerebellar cortical regions (10 left, 10 right, and 7 vermis lobules — `Vermis_I_IV`, `Vermis_V`, and `Vermis_CrusI` are absent from SUIT-27) and 6 deep cerebellar nuclei (`Dentate`, `Interposed`, `Fastigial`). TVB stores `weights_33[target_i, source_j]`, so **green** edges (`i ∈ DCN, j ∈ ctx`) depict inhibitory `PC → DCN` projections (`max = 0.205`) and **red** edges depict excitatory parallel-fiber (`max = 0.643`) and `DCN → ctx` (`max = 0.020`) projections.

# %%
w33 = w126[np.ix_(np.arange(93, 126), np.arange(93, 126))]
lab33 = s0["labels_126"][93:126]
fig_2b = lz.plot_fig2b_cerebellar_chord(w33, lab33)
plt.show()

# %% [markdown]
# ## 4. Open-Loop Multi-Node Cerebellar Benchmarks (Fig. 4)
#
# Isolated 27-node cerebellar networks are driven by constant **`4.0 Hz` (`4.0e-3 kHz`)** mossy-fiber background input across all 8 HCP subjects (`dt = 0.2 ms`, GIL-free `ThreadPoolExecutor`), comparing `CerebellarMF` against built-in `ReducedWongWang` (`WW`), `WilsonCowan` (`WC`), and `Generic2dOscillator` (`GO`).
#
# > **Metric & short-run note (Fig. 4B–C):** Because raw HCP `ROISignals` carry a scanner-unit DC offset (`mean ~1.06e4`) while TVB `Bold` is `O(1)`, we report **z-scored (demeaned, unit-std) BOLD MAE** (plotted with tight shared colorbar range across all 4 models so regional lobule contrast is visible) alongside secondary per-region min-max `[0, 1]` MAE and upper-triangle **FC correlation `r(sim, emp)`**. With `use_legacy_goc_e_e=False` at `4.0 Hz`, `GoC` rises to physiological `~1.6 Hz` while `GrC` (`~0.10 Hz`) remains at the low end of physiological granule-cell rates.

# %%
open_res = lz.run_open_loop_study(dataset, sim_len_ms=57600.0, dt=lz.DEFAULT_DT_MS, ext_mossy_khz=lz.EXT_MOSSY_KHZ)
print(f"Open-loop backend: {open_res['backend']} | dt={open_res['dt_ms']} ms | mossy={open_res['ext_mossy_khz']*1e3:.2f} Hz")
print("Open-loop sub-0 mean firing rates (Hz, 4.0 Hz paper drive):",
      {k: round(v, 3) for k, v in open_res["example_pop_means_hz"].items()})
for k in ("crbl_mf", "ww", "wc", "go"):
    print(f"  {k:8s} FC r(sim,emp) = {open_res['fc_corr'][k].mean():+.4f} | z-MAE = {open_res['mae_regional'][k].mean():.4f} | norm-MAE = {open_res['mae_norm'][k].mean():.4f}")
fig_4 = lz.plot_fig4_open_loop(open_res)
plt.show()

# %% [markdown]
# ## 5. Closed-Loop Whole-Brain `cMF-TVB` vs. Homogeneous `TVB` (Figs. 5–6)
#
# We compare the 126-node closed-loop `cMF-TVB` network against the homogeneous Wong–Wang `TVB` control across cerebellar cortex (Fig. 5), DCN (Fig. 6A), and whole brain (Fig. 6B).
#
# > **Observed short-run caveat (Figs. 5–6):** Unlike the paper's `14-min` steady-state HPC result, this `57.6 s` (`54 TR` post-burn-in) run retains finite-sample FC variance. Below we print the auditable `PC → DCN` inhibitory pathway ratio (`|G · J_N · c_inh_pc| / (W_e · I_o)`) across all 8 subjects at `a = -2.5`.

# %%
closed_res = lz.run_closed_loop_study(
    dataset, sim_len_ms=57600.0, dt=lz.DEFAULT_DT_MS,
    ext_mossy_khz=lz.EXT_MOSSY_KHZ, pc_dcn_gain=lz.PC_DCN_GAIN,
)
print(f"Closed-loop backend: {closed_res['backend']} | dt={closed_res['dt_ms']} ms | mossy={closed_res['ext_mossy_khz']*1e3:.2f} Hz | PC->DCN a={closed_res['pc_dcn_gain']}")
print("Closed-loop mean firing rates (Hz, all 8 subj):",
      {k: round(v, 3) for k, v in closed_res["pop_means_hz"].items()})
print("Closed-loop std firing rates  (Hz, all 8 subj):",
      {k: round(v, 3) for k, v in closed_res["pop_stds_hz"].items()})
pw = lz.pc_dcn_pathway_strength(dataset, closed_res["pop_means_hz"]["PC"] * 1e-3, pc_a=lz.PC_DCN_GAIN)
print(f"PC->DCN |G*J_N*c_inh|/(W_e*I_o) across 8 subj (W_e*I_o={pw['we_io']:.3f}): min={pw['min']:.4f}, median={pw['median']:.4f}, max={pw['max']:.4f}")
for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb"):
    print(f"  {k:10s} FC r(sim,emp) = {closed_res['fc_corr'][k].mean():+.4f} | z-MAE = {closed_res['mae'][k].mean():.4f} | norm-MAE = {closed_res['mae_norm'][k].mean():.4f}")
fig_5 = lz.plot_fig5_closed_loop_crbl(closed_res)
plt.show()

# %%
fig_6 = lz.plot_fig6_dcn_and_wholebrain(closed_res)
plt.show()

# %% [markdown]
# ## 6. Emergent Cerebellar Rhythms (Fig. 7 & Supp. Fig. 5)
#
# Welch PSDs are computed via `tvb.analyzers.spectral.compute_welch_psd` on the 250 Hz `TemporalAverage` traces of `GrC`, `GoC`, `MLI`, and `PC`. Following the manuscript, band weights use the frequency-normalized **`AUCnorm = AUC / n_freq_in_band`** over disjoint bands: $\delta$ (`0.4–4`), $\theta$ (`4–8`), $\alpha$ (`8–12`), $\beta$ (`12–30`), and $\gamma$ (`30–100 Hz`) — note the paper prints `[8, 13)` and `[12, 30)` with a 1 Hz overlap. Per-band predominant frequencies apply the paper's **`PSD ≥ 0.4`** reporting threshold against the manuscript benchmarks (`3, 6, 11, 20, 64 Hz`).
#
# > **Honest negative-result note (Fig. 7B):** For this `57.6 s` / `8`-subject / `4.0 Hz` demo run, the paper's five discrete narrow-band cerebellar rhythm peaks (`3 / 6 / 11 / 20 / 64 Hz`) are **not reproduced** as isolated spectral peaks; any frequencies annotated on Fig. 7B reflect per-band `argmax` values on a broadband / monotonically decaying `1/f`-like spectrum, and the gamma-band maximum falls below the paper's `PSD ≥ 0.4` reporting threshold.

# %%
fig7_m = lz.compute_fig7_metrics(closed_res, fs_hz=250.0)
print(f"Welch df = {fig7_m['df_hz']:.3f} Hz | n_freq per band: {fig7_m['n_freq_band']}")
print("AUCnorm shares (%) [delta / theta / alpha / beta / gamma]:")
for pi, pop in enumerate(("GrC", "GoC", "MLI", "PC")):
    vals = ", ".join(f"{fig7_m['pop_pct'][pi, bi]:4.1f}" for bi in range(5))
    print(f"  {pop:4s}: [{vals}] (sum={fig7_m['pop_pct'][pi].sum():.1f}%)")
print("Per-band argmax vs. paper peaks (PSD >= 0.4 reporting threshold):")
for bname, pk in fig7_m["band_peaks"].items():
    status = "reported" if pk["reported"] else "below PSD>=0.4, not reported"
    print(f"  {bname:6s}: {pk['hz']:5.2f} Hz (PSD={pk['psd']:.2f}, {status}) | paper={pk['paper_hz']:.0f} Hz")
fig_7 = lz.plot_fig7_rhythms(closed_res, fs_hz=250.0)
plt.show()

# %%
fig_s5 = lz.plot_supp_fig5_psd(closed_res, fs_hz=250.0)
plt.show()

# %% [markdown]
# ## 7. Supplemental FC Matrices & Non-Degenerate Table 3 BOLD Coherence
#
# > **FC stripe sign & Welch-window notes:**
# > - **Supp. Figs. 3–4 (FC):** Empirical FC uses all **`1,200` TRs (`14.4 min`)**, whereas simulated FC uses **`54` TRs (`38.9 s`)** post-burn-in. Restoring the paper's **`4.0 Hz`** mossy-fiber drive flips the `Left/Right ↔ Vermis` cerebellar FC stripes from **negative** (anti-correlated GoC lateral inhibition under starved `0.315 Hz` drive) to **positive**, matching the empirical sign (exact values printed below).
# > - **Table 3 (BOLD coherence):** Setting `nperseg = len(ts)` (`54`) collapses Welch coherence to **identically `1.0000`** (a single segment!). Moreover, with a shared `nperseg = 18` (`noverlap = 9`), comparing `1,200` empirical TRs directly against `54` simulated TRs suffers severe finite-DOF magnitude-squared coherence (MSC) null bias (i.i.d. white noise yields mean MSC `~0.21–0.23` at `54` TRs vs. `~0.009` at `1,200` TRs). Here we average empirical coherence over matched non-overlapping **`54`-TR windows** (`22` windows from `1,200` TRs) using vectorized `rFFT` Welch MSC with the **exact same shared `nperseg = max(4, min(128, sim_n_trs // 3))`** (`18`) so both empirical and simulated Table 3 matrices carry the same finite-DOF bias, while also reporting the full `1,200`-TR empirical mean for transparency. Treat p-values as illustrative demo-scale checks rather than converged `1,167 TR` HPC benchmarks.

# %%
fig_s3 = lz.plot_supp_fig3_fc(open_res)
plt.show()

# %%
fig_s4 = lz.plot_supp_fig4_fc(closed_res)
plt.show()
print("Supp. Fig. 4 cerebellar FC stripe diagnostics (27-region mean across 8 subjects):")
for name, st in closed_res["fc_stripes"].items():
    print(f"  {name:4s}: mean_off={st['mean_off']:+.4f}, frac<0={st['frac_neg']:.3f}, min/max=[{st['min']:+.3f}, {st['max']:+.3f}], hom_LR={st['hom_lr']:+.4f}, L/R-Vermis={st['lr_vermis']:+.4f}")
print(lz.summarize_table3_coherence(closed_res))
