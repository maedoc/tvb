# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Hofsähs et al. (2026) — TMS-Evoked Potentials & GABAergic Deficits in MDD
#
# **Citation**:
# > Hofsähs, T., Pille, M., Kern, L., Negi, A., Meier, J. M., & Ritter, P. (2026).
# > *The Virtual Brain links transcranial magnetic stimulation evoked potentials and inhibitory neurotransmitter changes in major depressive disorder.*
# > **Imaging Neuroscience**, 4, 2026. DOI: [10.1162/IMAG.a.1147](https://doi.org/10.1162/IMAG.a.1147).
#
# **Supporting references & open data**:
# - Reference code: [`virtual-twin/TMS_MDD`](https://github.com/virtual-twin/TMS_MDD)
# - Empirical 20-subject left-M1 TMS-EEG dataset: **Biabani et al. (2019)**, *Brain Stimulation* 12(6):1537–1552 ([DOI: 10.26180/5c0c8bf85eb24](https://doi.org/10.26180/5c0c8bf85eb24)).
# - Connectome optimization framework & Schaefer-200 HCP-400 connectome / 62-channel leadfield: **Momi, Wang, & Griffiths (2023)**, *eLife* 12:e83232 ([`GriffithsLab/PyTepFit`](https://github.com/GriffithsLab/PyTepFit), MIT license).
# - Cortical column dynamics: **Jansen & Rit (1995)**, *Biological Cybernetics* 73(4):357–366.
#
# > **Data transparency note**: Raw `TEPs.mat` (`bridges.monash.edu`) sits behind an AWS WAF challenge. We load the processed 20-subject, 62-channel, 120% RMT left-M1 TMS-EEG matrix (`only_high_trial.mat`, shape `(20, 62, 2000)` at `1 kHz`, pulse at sample `1000`) plus the HCP-400 Schaefer-200 SC, tract lengths, 62-channel EEG leadfield, and 5-parcel SimNIBS left-M1 weights from `GriffithsLab/PyTepFit`.
#
# ## Scientific Question: The GABA–TEP Paradox in Major Depressive Disorder
#
# In **major depressive disorder (MDD)**, cortical GABA is *reduced*, yet single-pulse TMS-evoked potential (TEP) **Global Mean Field Amplitude (GMFA)** is paradoxically *elevated* to **~130% of healthy controls**. Hofsähs et al. (2026) resolve this paradox in TVB using individualized whole-brain **Jansen–Rit** digital twins, sweeping two local inhibitory parameters from **$-50\%$ to $+50\%$ in $2\%$ steps**:
# - **Inhibitory decay rate $b$** (default `50 s⁻¹`, `[25, 75] s⁻¹`): alters E/I **timing** $\to$ **Quadratic** GMFA law.
# - **Inhibitory synapses $C_4$** (IIN $\to$ PC, default `33.75`, `[16.875, 50.625]`): alters feedback **strength** $\to$ negative **Exponential** plateau in the paper (`N=20`, stochastic repetitions).
#
# ### Key Implementation & Disclosure Notes
# - **Auxiliary state (`dv_psp/dt = y4 - y5`) & ms units**: TVB integrates in milliseconds (`a = 0.10 ms⁻¹ = 100 s⁻¹`, `b = 0.05 ms⁻¹ = 50 s⁻¹`), while plots display `s⁻¹`.
# - **Table S1 defaults**: `q_con = 0.068`, `g_cou = 0.095`, `speed = 2.5 m/s`, `stim_amp = 7.5`, `stim_tau = 10.0 ms`, `dt = 0.25 ms`.
# - **Stage-1 optimization scale & target alignment**: We run **`N = 8` subjects × `12` deterministic AdamW steps (`lr = 0.02`)** with `sim_len = 410 ms`, `onset = 160 ms`, `burn_in = 110 ms`, using **baseline-matched** `TrajectoryTarget(..., baseline_window=(0, 50))` and `GMFATarget(..., baseline_window=(0, 50), weight=0.5)` plus `FitParameter("ctx.intra.weights", initial=1.0, weight_mode="multiplicative")`. Hofsähs et al. (2026) ran `N = 20` subjects × `100` stochastic repetitions (`PCC = 0.633`).
# - **Stage-2 sweep design disclosure**: Stage-2 sweeps transform each subject's fitted raw sparse SC via `_renorm_log_sym(w_raw)` and substitute a fixed linear cohort grid (`q_con ∈ [0.056, 0.084]`, `g_cou ∈ [0.075, 0.120]`) rather than carrying over Stage-1 fitted `q_con` and `stim_scale`, keeping all subjects near the sub-Hopf excitable working point. Resting equilibrium inter-channel spread contributes directly to the un-subtracted GMFA AUC ratios (printed explicitly below).

# %% [markdown]
# ## 1. Data Loading & Empirical Cohort Inspection
#
# We load the Schaefer-200 structural connectome, tract lengths, 62-channel EEG leadfield, left-M1 TMS parcel weights, and the 20-subject empirical TMS-EEG dataset.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, hofsaehs2026 as h26

data = data_utils.load_hofsaehs2026_dataset()
print(
    f"Source: {data['source']} | SC={data['sc_norm'].shape} "
    f"(sparse nnz={(data['sc_sparse'] > 0).sum()}) | LF={data['leadfield'].shape} | "
    f"TEPs={data['teps'].shape} | L-M1 parcels={list(data['stim_indices'])}"
)
print(
    f"Cohort subset ({len(h26.COHORT_SUBJECT_INDICES)} subjects): "
    f"{[f'sub-{i+1:02d}' for i in h26.COHORT_SUBJECT_INDICES]}"
)

# %% [markdown]
# ## 2. Model, `mosaic` Subnetwork, Single-Pulse TMS & EEG Monitor Construction
#
# We instantiate `JansenRitTMSMDDExpr` (Eqs. 4–12 in `ms⁻¹`), verify C++ `ExprVm` vs Python numerical parity, and inspect an explicit `mosaic.Simulator` equipped with `mosaic.intra`, `mosaic.single_pulse_stim`, and `fit.make_eeg_monitor`.

# %%
import scipy.sparse as sp
from tvb.simulator import fit, integrators, models, mosaic, monitors

parity = h26.verify_custom_models_parity()
for name, err in parity.items():
    print(f"Custom ExprVm C++ vs Python parity — {name}: max|diff|={err:.2e}")

# Build an example single-subject mosaic simulator explicitly
sc_csr_demo = sp.csr_matrix(data["sc_sparse"])
sc_csr_demo.eliminate_zeros()
lf_stage1 = np.asarray(data["leadfield"], dtype=np.float64) * h26.STAGE1_EMPIRICAL_LF_GAIN
sim_demo = h26._build_mosaic_sim(
    sc_csr_demo,
    data["tract_lengths"],
    data["stim_weights"],
    leadfield=lf_stage1,
    q_con=h26.DEFAULT_Q_CON,
    g_cou=h26.DEFAULT_G_COU,
    sim_len=410.0,
    onset=160.0,
    stochastic=False,
    use_eeg_monitor=True,
)
print(
    f"Built mosaic.Simulator: backend={sim_demo.backend} | "
    f"dt={h26.DEFAULT_DT} ms | sim_len=410 ms | onset=160 ms | "
    f"stim=mosaic.single_pulse_stim | EEG shape={(lf_stage1.shape)}"
)

# %% [markdown]
# ## 3. Stage-1 SC Personalization via `FitProblem`, `GMFATarget` & `AdamWOptimizer`
#
# Below we explicitly construct the `FitProblem` for exemplar `sub-15` to show the exact parameterization:
# - `FitParameter("ctx.intra.weights", initial=ones, weight_mode="multiplicative", bijector=Softplus(0.0))` — computes `W0 * theta` (distinct from `log_scale` = `W0 * exp(delta)`).
# - `TrajectoryTarget(..., baseline_window=(0, 50))` + `GMFATarget(..., baseline_window=(0, 50), weight=0.5)` so target and simulation share identical `[-50, 0) ms` baseline subtraction.
# - `AdamWOptimizer(lr=0.02, max_grad_norm=5.0)` eliminates the step-2 overshoot seen at higher learning rates.
#
# We then run the 8-subject cohort optimization and visualize **Figure 1**.

# %%
prob_ex, emp_ex, sc_ex, lr_ex = h26.build_subject_fit_problem(data, sub_idx=14, lr=0.02)
print(
    f"Example FitProblem (sub-15): emp={emp_ex.shape}, sparse nnz={sc_ex.nnz}, "
    f"dim={prob_ex.dim}, targets=[TrajectoryTarget(bc), GMFATarget(bc, w=0.5)], lr={lr_ex}"
)

res1 = h26.run_fig1_workflow_and_optimization(data, n_steps=12, lr=0.02)
print(
    f"Cohort ({len(res1['subjects'])} subjects) optimized in {res1['elapsed_s']:.1f} s | "
    f"mean 62-ch PCC={res1['mean_pcc']:.3f} | mean GMFA PCC={res1['mean_gmfa_pcc']:.3f}"
)
print(
    f"Fitted params (mean across cohort): "
    f"q_con={np.mean([s['q_con_mean'] for s in res1['subjects']]):.4f} | "
    f"stim_scale={np.mean([s['stim_scale'] for s in res1['subjects']]):.3f}"
)
fig1 = h26.plot_fig1_workflow(res1, data)
plt.show()

# %% [markdown]
# ## 4. Figures 2, 3, 4 & Supplementary Mechanisms — Inhibitory Sweeps ($b$, $C_4$, $C_3$, 2D Grid)
#
# For every subject's re-normalized log-symmetrized optimized SC (`_renorm_log_sym`), we execute 51-point `backend.sweep(..., device="cpu-openmp")` runs across **`b ∈ [25, 75] s⁻¹`** and **`C_4 ∈ [16.875, 50.625]`** using the fixed linear cohort grid (`q_con ∈ [0.056, 0.084]`, `g_cou ∈ [0.075, 0.120]`, `onset = 600 ms`, `sim_len = 900 ms`).
#
# **Baseline-offset & paper-comparison disclosures**:
# - Per-channel baseline subtraction is intentionally omitted in Stage 2 so shifted equilibrium excitability is preserved; we print pre-stimulus GMFA mean and peak-to-peak drift (`t ∈ [-50, 0) ms`) below so readers can gauge how much steady-state inter-channel spread contributes to the AUC ratios.
# - **Fig. 4 comparison**: Hofsähs et al. (2026) Section 3 reports *quadratic* fits across all peaks/troughs except `C_4` in `P185` (*exponential*). Our `N = 8` single-seed cohort shows **all four `b` windows quadratic**, while **`C_4` flips** between early (`N45`, `P60`) and late (`N100`, `P185`) windows.
# - **Supp. Fig. S6 (`C_3`) & bifurcation spikes**: The paper reports a significant *quadratic* `C_3` fit; our single-subject (`sub-15`, 1 seed) demo often favors *exponential* or shows sharp spikes near `b ≈ 40 s⁻¹` and `C_3 ≈ 42.5–44.5`, reflecting finite-seed transitions across the Hopf/limit-cycle boundary.

# %%
res2 = h26.run_fig2_fig3_inhibitory_sweeps(res1, data)
rb, rc = res2["reg_b"], res2["reg_c4"]
ps = res2["prestim_stats"]
print(f"51-pt cohort sweeps completed in {res2['elapsed_s']:.1f} s")
print(
    f"  Stage-2 fixed grid: q_con=[{ps['q_grid'][0]:.3f}, {ps['q_grid'][-1]:.3f}], "
    f"g_cou=[{ps['g_grid'][0]:.3f}, {ps['g_grid'][-1]:.3f}] (replaces Stage-1 q_con/stim_scale)"
)
print(
    f"  Pre-stim GMFA mean [low, def, high] (µV): b={ps['b_mean_uv'].round(2)}, C4={ps['c4_mean_uv'].round(2)}"
)
print(
    f"  Pre-stim GMFA ptp drift [low, def, high] (µV): b={ps['b_drift_uv'].round(2)}, C4={ps['c4_drift_uv'].round(2)}"
)
print(
    f"  b  best fit: {rb['kind']:11s} |r|={rb['r']:.3f} {h26.describe_regression_shape(rb)}, "
    f"{h26._fmt_p_sci(rb['p'])} | rel GMFA [25,50,75]={res2['mean_b'][[0,25,50]].round(1)}"
)
print(
    f"  C4 best fit: {rc['kind']:11s} |r|={rc['r']:.3f} {h26.describe_regression_shape(rc)}, "
    f"{h26._fmt_p_sci(rc['p'])} | rel GMFA [16.9,33.8,50.6]={res2['mean_c4'][[0,25,50]].round(1)}"
)
fig2 = h26.plot_fig2_b_effect(res2)
plt.show()
fig3 = h26.plot_fig3_c4_effect(res2)
plt.show()

# %%
res4 = h26.extract_fig4_tep_peaks(res2)
print("Figure 4 peak-specific fits (N45, P60, N100, P185):")
for name, info in res4["peaks"].items():
    gb, gc = info["reg_b"], info["reg_c4"]
    print(
        f"  {name:4s}: b -> {gb['kind']:11s} (|r|={gb['r']:.2f}, {h26._fmt_p_sci(gb['p'])}, max={info['mean_b'].max():.1f}%) | "
        f"C4 -> {gc['kind']:11s} (|r|={gc['r']:.2f}, {h26._fmt_p_sci(gc['p'])}, max={info['mean_c4'].max():.1f}%)"
    )
fig4 = h26.plot_fig4_tep_peaks(res4)
plt.show()

# %%
res5 = h26.run_fig5_supplementary_mechanisms(res1, data)
r3 = res5["reg_c3"]
print(
    f"Supplementary (sub-15, 1 seed) — C3 best fit: {r3['kind']} |r|={r3['r']:.3f} "
    f"{h26.describe_regression_shape(r3)}, {h26._fmt_p_sci(r3['p'])} | "
    f"2D (b, C4) grid range: [{res5['rel_2d'].min():.1f}%, {res5['rel_2d'].max():.1f}%]"
)
fig5 = h26.plot_fig5_supplementary_mechanisms(res5)
plt.show()
