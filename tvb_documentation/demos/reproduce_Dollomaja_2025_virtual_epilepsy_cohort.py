# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # Reproducing Dollomaja et al. (2025) — Virtual Epilepsy Patient Cohort
#
# **Citation**:
# > Dollomaja, B., Wang, H. E., Guye, M., Makhalova, J., Bartolomei, F., & Jirsa, V. K. (2025).
# > *Virtual epilepsy patient cohort: Generation and evaluation.*
# > **PLOS Computational Biology**, 21(4), e1012911.
# > DOI: [10.1371/journal.pcbi.1012911](https://doi.org/10.1371/journal.pcbi.1012911) |
# > Code: [`BalanceKey/virtual_epilepsy_patient_cohort`](https://github.com/BalanceKey/virtual_epilepsy_patient_cohort) (CC-BY 4.0).
#
# ## Scientific Overview
# Presurgical evaluation for drug-resistant epilepsy lacks ground-truth knowledge of the true epileptogenic zone (EZ). Dollomaja et al. (2025) construct an open-access cohort of **30 personalized Virtual Epileptic Patient (VEP) digital twins** combining MRI/dMRI structural connectomes, clinician-informed EZ/PZ/HZ excitability maps, the **Epileptor** neural mass model (Jirsa et al., 2014), and individualized stereo-EEG (SEEG) leadfields.
#
# ### Key Equations (6D Epileptor & 2D Reduced Epileptor)
# $$\dot{x}_1 = y_1 - f_1(x_1, x_2) - z + I_{\mathrm{ext1}}, \quad \dot{y}_1 = c - d x_1^2 - y_1$$
# $$\dot{z} = r\bigl(4(x_1 - x_0) - z + K_s \textstyle\sum_j w_{ij}(x_{1,j}-x_{1,i})\bigr)$$
# $$\dot{x}_2 = -y_2 + x_2 - x_2^3 + I_{\mathrm{ext2}} + 0.002 g - 0.3(z - 3.5)$$
#
# ### Citations
# - Dollomaja, B., Wang, H. E., Guye, M., Makhalova, J., Bartolomei, F., & Jirsa, V. K. (2025). *Virtual epilepsy patient cohort: Generation and evaluation.* **PLOS Comput Biol** 21(4):e1012911.
# - Jirsa, V. K., Stacey, W. C., Quilichini, P. P., Ivanov, A. I., & Bernard, C. (2014). *On the nature of seizure dynamics.* **Brain** 137(8):2210–2230.
# - Proix, T., Bartolomei, F., Chauvel, P., Bernard, C., & Jirsa, V. K. (2014). *Permittivity coupling across brain regions determines seizure recruitment in partial epilepsy.* **J Neurosci** 34(45):15009–15021.
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Dollomaja et al. (2025) | This TVB Demo |
# |---|---|---|
# | Cohort & anatomy | 30 patient-specific MRI/dMRI VEP twins (EBRAINS) | Template 76-region TVB connectome (`connectivity_76.zip`) + 30 noisy EZ/PZ hypotheses |
# | Neural mass models | 6D Epileptor + 3D `EpileptorStim` | Stock `models.Epileptor` (single seizure cycle) + coupled `models.Epileptor2D` (`Ks=-0.4`, bidirectional EZ/PZ/HZ `mosaic`) |
# | SEEG forward model | Patient CT-localized bipolar SEEG leadfield | True adjacent bipolar subtraction (`gain[2k] - gain[2k+1]`) across 12 `SensorsInternal` pairs |
# | Parameter sweep | CPU batch runs | RTX 4090 Vulkan (`backend.sweep(..., device="vulkan:0", grid=True, monitor_period=10)`) |
# | Evaluation metric | Empirical-vs-simulated SEEG power, onset, duration | Noisy stochastic `Epileptor2D` (`N=30 × 3` seeds, overlapping PZ `x0`) top-4 EZ P/R/F1 vs. random null |

# %%
import matplotlib.pyplot as plt
from tvb.simulator.backend.cpp import CppBackend
from paper_reproductions import dollomaja2025 as d25

print("Available compute devices:", [d["id"] for d in CppBackend.info()["devices"]])
data = d25.load_template_vep_connectome()
patients = d25.build_patient_hypotheses(data)
print(
    f"Loaded template connectome: N={data['n_regions']} regions | "
    f"Patient 1 EZ={list(patients['pt_temporal']['ez'])}, PZ={list(patients['pt_temporal']['pz'])}"
)

# %% [markdown]
# ## 1. Spontaneous Seizure SEEG Simulation (6D `models.Epileptor`)
#
# We simulate a spontaneous seizure on Patient 1 (temporal-like EZ) using TVB's 6D `models.Epileptor`, project the regional LFP (`x2 - x1`) onto 12 synthetic SEEG contacts, and compute normalized log signal power per contact.

# %%
res_pt = d25.simulate_6d_spontaneous_seizure(data, patients["pt_temporal"], sim_len_ms=12000.0)
print(
    f"Simulated {res_pt['time_s'][-1]:.1f} s SEEG ({res_pt['seeg'].shape[1]} contacts) | "
    f"EZ power mean={res_pt['ch_power'][:3].mean():.3f}, "
    f"PZ={res_pt['ch_power'][3:7].mean():.3f}, HZ={res_pt['ch_power'][7:].mean():.3f}"
)

# %% [markdown]
# ## 2. RTX 4090 Vulkan Sweep (`mosaic` EZ/PZ/HZ `Epileptor2D`)
#
# Partitioning the 76-region connectome into **EZ**, **PZ**, and **HZ** `mosaic.Subnetwork`s lets us sweep scalar `ez.x0` and `pz.x0` directly across a 16×16 grid (`256` whole-brain simulations) on **`vulkan:0`**, benchmarked against `cpu-openmp` (after shader warm-up).

# %%
sweep_res = d25.run_vulkan_ez_pz_sweep(data, patients["pt_temporal"])
speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps): "
    f"device_used={sweep_res['device_used']} ({sweep_res['gpu_s']:.3f} s) vs "
    f"CPU OpenMP ({sweep_res['cpu_s']:.3f} s) -> {speedup:.1f}× speedup"
)
print(f"PZ recruitment range: [{sweep_res['pz_recruited'].min()*100:.1f}%, {sweep_res['pz_recruited'].max()*100:.1f}%]")

# %% [markdown]
# ## 3. Virtual Cohort Evaluation (N = 30 vs. Random EZ Surrogate Null)
#
# Across 30 virtual patients with overlapping subthreshold PZ excitability (`x0_EZ ∈ [-1.62, -1.35]`, `x0_PZ ∈ [-2.15, -1.68]`, identical initial conditions across EZ/PZ/HZ) and stochastic noise (`HeunStochastic`, `3` seeds/patient), we run coupled `Epileptor2D` (`Ks=-0.4`, bidirectional EZ/PZ/HZ `mosaic`), discard the initial `1000 ms` transient, score post-transient recruitment amplitude per region, and evaluate top-4 EZ localization precision, recall, and F1 against a random EZ surrogate null.

# %%
cohort_res = d25.run_virtual_cohort_evaluation(data, n_patients=30, n_seeds=3)
print(
    f"VEP Cohort (N={cohort_res['n_patients']} × {cohort_res['n_seeds']} seeds): "
    f"Precision={cohort_res['precision'].mean():.3f}±{cohort_res['precision'].std():.3f}, "
    f"Recall={cohort_res['recall'].mean():.3f}±{cohort_res['recall'].std():.3f}, "
    f"F1={cohort_res['f1'].mean():.3f}±{cohort_res['f1'].std():.3f} | "
    f"Surrogate F1={cohort_res['sur_f1'].mean():.3f} | "
    f"EZ/HZ env. ratio={cohort_res['ez_hz_ratio'].mean():.2f}×"
)
fig = d25.plot_main_figure(data, res_pt, sweep_res, cohort_res)
plt.show()

# %% [markdown]
# ## 4. Comparison with Original Manuscript Figure
#
# The reference figure on the left is the published **Figure 2** of Dollomaja et al. (2025), *PLOS Computational Biology* 21(4):e1012911 (open-access CC-BY 4.0; reproduced with attribution for comparison only), placed alongside our TVB reproduction on the right.

# %%
fig_comp = d25.plot_paired_comparison(repro_fig=fig)
plt.show()
