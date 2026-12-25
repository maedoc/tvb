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
# ### Key Equations (6D Epileptor)
# $$\dot{x}_1 = y_1 - f_1(x_1, x_2) - z + I_{\mathrm{ext1}}, \qquad \dot{y}_1 = c - d x_1^2 - y_1$$
# $$\dot{z} = r\bigl(4(x_1 - x_0) - z + K_s \textstyle\sum_j w_{ij}(x_{1,j}-x_{1,i})\bigr)$$
# $$\dot{x}_2 = -y_2 + x_2 - x_2^3 + I_{\mathrm{ext2}} + 0.002 g - 0.3(z - 3.5), \qquad \dot{y}_2 = \tfrac{1}{\tau_2}\bigl(-y_2 + f_2(x_2)\bigr), \qquad \dot{g} = -0.01(g - 0.1 x_1)$$
# where $f_1(x_1,x_2)$ and $f_2(x_2)$ are the standard Jirsa et al. (2014) piecewise polynomials (and `Epileptor2D` keeps the reduced slow–fast subsystem with $f_3(z)$). **Sign convention note**: TVB's `coupling.Difference` computes $x_j - x_i$, so negative $K_s$ (`-0.2` in 6D, `-0.4` in 2D) yields **excitatory** permittivity coupling (opposite sign to Eq. 3 in the paper).
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Dollomaja et al. (2025) | This TVB Demo |
# |---|---|---|
# | Cohort & anatomy | 30 patient-specific MRI/dMRI VEP twins (EBRAINS) | Template 76-region TVB connectome (`connectivity_76.zip`) + 30 synthetic EZ/PZ hypotheses |
# | Neural mass models | 6D Epileptor + 3D `EpileptorStim` | Stock `models.Epileptor` (`12 s` single seizure) + coupled `models.Epileptor2D` (`Ks=-0.4`, bidirectional EZ/PZ/HZ `mosaic`) |
# | SEEG forward model | Patient CT-localized bipolar SEEG leadfield | Radial bipolar pairs built via `monitors.iEEG.from_bipolar_contacts` across 12 pairs |
# | Parameter sweep | CPU batch runs | 2D `16×16` grid (`12000` steps = `6 s = 3 τ_z`) benchmarked on `vulkan:0` vs `cpu-openmp` |
# | Evaluation metric | Empirical-vs-simulated SEEG power, onset, duration | Forward-model **source-space** top-4 EZ separability (`P ≡ R ≡ F1` with oracle `k=4`) using mean clipped $(x_1+1.5)^+$ |

# %% [markdown]
# ## 1. Connectome & Virtual Patient Hypothesis Loading
#
# We load TVB's 76-region template connectome (`connectivity_76.zip`) and construct two exemplar patient hypotheses (temporal-like and parietal-like EZ) by selecting structurally strongest propagation-zone (PZ) neighbors.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator.backend.cpp import CppBackend
from paper_reproductions import dollomaja2025 as d25

print("Available compute devices:", [d["id"] for d in CppBackend.info()["devices"]])
data = d25.load_template_vep_connectome()
patients = d25.build_patient_hypotheses(data)
pt1 = patients["pt_temporal"]
print(
    f"Loaded template connectome: N={data['n_regions']} regions | "
    f"Patient 1 EZ={list(pt1['ez'])} ({[str(data['labels'][i]) for i in pt1['ez']]}), "
    f"PZ={list(pt1['pz'])}"
)

# %% [markdown]
# ## 2. Bipolar SEEG Monitor (`iEEG.from_bipolar_contacts`) & `mosaic` Subnetwork Construction
#
# We explicitly construct:
# 1. A 12-pair radial bipolar SEEG forward model using TVB's `monitors.iEEG.from_bipolar_contacts` (orienting pairs radially outward from brain centroid to avoid random dipole cancellation).
# 2. A 3-subnet (**EZ**, **PZ**, **HZ**) `mosaic.NetworkSet` running coupled `models.Epileptor2D` (`Ks = -0.4`, `coupling.Difference`) so scalar `ez.x0` and `pz.x0` can be swept directly.

# %%
hz_all = np.setdiff1d(np.arange(data["n_regions"]), np.union1d(pt1["ez"], pt1["pz"]))
hz_pick = hz_all[:: max(1, len(hz_all) // 5)][:5]
gain, ch_names, ch_groups, seeg_sensors, picks, ieeg_mon = d25.build_seeg_leadfield(
    data["centres"], pt1["ez"], pt1["pz"], hz_pick
)
print(
    f"Built bipolar SEEG monitor: {type(ieeg_mon).__name__} | "
    f"gain shape={gain.shape} | channels={ch_names[:4]}..."
)
net_demo, hz_demo = d25._build_epileptor2d_mosaic(
    data, pt1["ez"], pt1["pz"], x0_ez=-1.5, x0_pz=-1.9, k_couple=1.8
)
print(
    f"Built mosaic NetworkSet: subnets={[s.name for s in net_demo.subnets]} | "
    f"sizes={[s.nnodes for s in net_demo.subnets]} | n_inter_proj={len(net_demo.projections)}"
)

# %% [markdown]
# ## 3. Spontaneous 6D Seizure & 2D `(ez.x0, pz.x0)` Sweep (`6 s = 3 τ_z`)
#
# First we simulate a `12 s` spontaneous seizure on Patient 1 using the 6D `models.Epileptor` (shortened relative to `54–280 s` clinical recordings in Fig. 2) and detect ictal onset/offset via the **2–40 Hz Hilbert envelope** across EZ contacts (marking offset as censored if activity stays above threshold at the `12 s` horizon).
#
# Next we sweep `ez.x0 ∈ [-2.10, -1.20]` × `pz.x0 ∈ [-2.45, -1.75]` (`256` runs × `12000` steps = **`6000 ms`**, spanning **3 slow permittivity constants** `1/r = 2000 ms`) on `vulkan:0` vs `cpu-openmp`. **Compute disclosure**: for this compact `N = 76`, `256`-run `Epileptor2D` grid, GPU kernel launch/readback overhead can exceed compute time, so `cpu-openmp` may outperform `vulkan:0`; GPU acceleration pays off at larger `N` or longer/denser grids.

# %%
res_pt = d25.simulate_6d_spontaneous_seizure(data, pt1, sim_len_ms=12000.0)
print(
    f"Simulated {res_pt['time_s'][-1]:.1f} s SEEG ({res_pt['seeg'].shape[1]} contacts) | "
    f"EZ power mean={res_pt['ch_power'][:3].mean():.3f}, "
    f"PZ={res_pt['ch_power'][3:7].mean():.3f}, HZ={res_pt['ch_power'][7:].mean():.3f}"
)

sweep_res = d25.run_vulkan_ez_pz_sweep(data, pt1)
speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
lat_valid = sweep_res["latency_ms"][np.isfinite(sweep_res["latency_ms"])]
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps = 6 s): "
    f"device_used={sweep_res['device_used']} ({sweep_res['gpu_s']:.3f} s) vs "
    f"CPU OpenMP ({sweep_res['cpu_s']:.3f} s) -> {speedup:.2f}× speedup"
)
print(
    f"PZ recruitment: [{sweep_res['pz_recruited'].min()*100:.1f}%, {sweep_res['pz_recruited'].max()*100:.1f}%] | "
    f"PZ peak-to-peak amp: [{sweep_res['pz_peak_amp'].min():.2f}, {sweep_res['pz_peak_amp'].max():.2f}] | "
    f"median latency={np.median(lat_valid) if lat_valid.size else float('nan'):.0f} ms"
)

# %% [markdown]
# ## 4. Virtual Cohort Forward-Model Separability (`N = 30` vs. Random Null) & Comparison
#
# Across 30 virtual patients (`3` stochastic seeds each, identical initial conditions across EZ/PZ/HZ) with **non-overlapping but mostly supercritical PZ excitability** (`x0_EZ ∈ [-1.62, -1.35]`, `x0_PZ ∈ [-2.15, -1.68]` vs `Epileptor2D` critical threshold `x0_c ≈ -2.06`), we run coupled `Epileptor2D` (`Ks = -0.4`) and score mean clipped ictal excursion $(x_1 + 1.5)^+$ in source space after discarding the first `1000 ms`.
#
# **Methodological caveat**: Panel D measures *forward-model source-space top-`k` separability* with oracle `k = len(ez) = 4` (so `Precision ≡ Recall ≡ F1` mathematically), **not** empirical SEEG validation or inverse VEP localization. The paired figure below places CC-BY **Fig. 2** of Dollomaja et al. (2025) beside our reproduction (note slight bottom-edge clipping of Panel B's axis label is present in the source reference JPG).

# %%
cohort_res = d25.run_virtual_cohort_evaluation(data, n_patients=30, n_seeds=3)
print(
    f"VEP Cohort (N={cohort_res['n_patients']} × {cohort_res['n_seeds']} seeds): "
    f"P≡R≡F1={cohort_res['f1'].mean():.3f}±{cohort_res['f1'].std():.3f} | "
    f"Surrogate F1={cohort_res['sur_f1'].mean():.3f} (expected 4/76=0.053) | "
    f"EZ/HZ mean (x1+1.5)+ ratio={cohort_res['ez_hz_ratio'].mean():.2f}×"
)
fig = d25.plot_main_figure(data, res_pt, sweep_res, cohort_res)
plt.show()

fig_comp = d25.plot_paired_comparison(repro_fig=fig)
plt.show()
