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
# # Reproducing Ghassemkhani et al. (2025): AD vs. FTD EEG Slowing & Rostrocaudal Asymmetry
#
# **Citation**: Ghassemkhani, K., Saroka, K. S., & Dotta, B. T. (2025).
# *Evaluating EEG complexity and spectral signatures in Alzheimer's disease and frontotemporal dementia:
# evidence for rostrocaudal asymmetry.* **npj Aging**, 11(1), 50.
# DOI: [10.1038/s41514-025-00243-y](https://doi.org/10.1038/s41514-025-00243-y) (**CC-BY 4.0**).
#
# **Dataset**: OpenNeuro [`ds004504`](https://openneuro.org/datasets/ds004504) (**CC0**;
# Miltiadous et al., 2023, *Data* 8(6):95, `10.3390/data8060095`).
#
# ## Mechanistic Whole-Brain Model (`JansenRit` + 10–20 `monitors.EEG`)
# On the 68-region Desikan–Killiany connectome (`connectivity_68.zip`) aligned to the Brainstorm
# 19-channel 10–20 EEG montage, each node obeys TVB's stock `models.JansenRit` equations. Defining
# the normalized anterior–posterior coordinate $a_j \in [-1, +1]$ (posterior $= -1$, anterior $= +1$),
# we contrast spatially graded synaptic slowing:
#
# $$b_j = b_0 \big(1 - s\, w_j\big), \qquad B_j = B_0 \big(1 + 0.35\, s\, w_j\big),$$
#
# with posterior-weighted $w_j^{\mathrm{AD}} = \frac{1}{2}(1 - a_j)$ for **AD-like posterior slowing**
# versus anterior-weighted $w_j^{\mathrm{FTD}} = \frac{1}{2}(1 + a_j)$ for **FTD-like frontal slowing**.
#
# ## Paper vs. Demo Scope
# | Aspect | Ghassemkhani et al. (2025) | This Demo |
# |---|---|---|
# | Cohort | Full `ds004504` (`n=36` AD, `23` FTD, `29` HC) | Full `participants.tsv` summary + 3 compact `.set` exemplars (`sub-039` HC, `sub-003` AD, `sub-070` FTD; first 60 s) |
# | Spectral & complexity metrics | Relative bandpower, fractal dimension, LRTC/DFA | TVB `spectral.{compute_welch_psd, compute_peak_frequency, detrend_one_over_f, compute_bandpower}` + `complexity.compute_lzc` |
# | Mechanistic TVB extension | Empirical cohort analysis | Whole-brain `JansenRit` (DK-68) posterior-AD vs. frontal-FTD synaptic slowing via `nb.sweep` + `monitors.EEG.from_region_gain` |
# | Statistical scope | Group-level rostrocaudal dissociation | Single-subject exemplars illustrate individual variability; TVB demonstrates the causal double dissociation |

# %% [markdown]
# ## 1. Empirical Resting-State Eyes-Closed EEG (`ds004504`)
#
# We fetch `participants.tsv` and the preprocessed EEGLAB `.set` derivatives for one healthy control
# (`sub-039`, M, 70 yr, MMSE = 30), one AD patient (`sub-003`, M, 70 yr, MMSE = 14), and one FTD
# patient (`sub-070`, F, 67 yr, MMSE = 22), average-reference them, and quantify anterior vs.
# posterior spectral slowing, `1/f` exponent, and Lempel–Ziv complexity (`compute_lzc`).

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit

from paper_reproductions import ghassemkhani2025 as g25

ds = g25.load_ghassemkhani2025_dataset(max_seconds=60.0, seed=42)
emp_summary = g25.summarize_group_regions(ds["subjects"], peak_band=(4.0, 14.0))
print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"Cohort counts: {ds['group_counts']} (total={ds['n_participants']})"
)
for grp in ("HC", "AD", "FTD"):
    rec = ds["subjects"][grp]
    print(f"{grp:3s} {rec['sid']} (Age={rec['age']}, {rec['gender']}, MMSE={rec['mmse']}): shape={rec['data'].shape}, fs={rec['sfreq']} Hz")
    for reg in ("Ant", "Post"):
        m = emp_summary[grp][reg]
        bp = m["bandpower"]
        print(
            f"    {reg:4s}: peak={m['peak_f_hz']:.2f} Hz | 1/f χ={m['exponent']:.2f} | "
            f"LZC={m['lzc']:.3f} | δ={bp['delta']:.3f} θ={bp['theta']:.3f} α={bp['alpha']:.3f} β={bp['beta']:.3f}"
        )

fig_emp = g25.plot_empirical_ad_ftd(emp_summary, ds["group_counts"], is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Visible TVB `JansenRit` + 19-Channel 10–20 `monitors.EEG` Setup
#
# We explicitly configure TVB's `models.JansenRit` inside a `mosaic.Subnetwork` on the
# coordinate-aligned DK-68 connectome (`connectivity_68.zip`) and construct the average-referenced
# 10–20 leadfield via `monitors.EEG.from_region_gain`.

# %%
setup = g25.build_dk68_eeg_setup()
w_sc = setup["weights"]
lengths_mm = setup["lengths"]
ap_axis = setup["ap_axis"]
gain_19x68 = setup["gain"]
ch_1020 = setup["ch_names"]
n_nodes = w_sc.shape[0]

sensors_1020 = SensorsEEG(labels=np.array(ch_1020), locations=setup["sensor_locations"])
eeg_mon = monitors.EEG.from_region_gain(
    gain_19x68,
    sensors=sensors_1020,
    period=4.0,
    variables_of_interest=[0, 1],
)

b0, B0 = 0.062, 22.0
jr_model = models.JansenRit(
    A=np.full(n_nodes, 3.25),
    B=np.full(n_nodes, B0),
    a=np.full(n_nodes, 0.10),
    b=np.full(n_nodes, b0),
    mu=np.full(n_nodes, 0.22),
    variables_of_interest=("y1", "y2"),
)
nsig = np.zeros((6, n_nodes), dtype=np.float64)
nsig[4, :] = 0.030
cortex = Subnetwork(
    name="ctx",
    model=jr_model,
    scheme=integrators.EulerStochastic(
        dt=0.5,
        noise=integrators.noise.Additive(nsig=nsig, noise_seed=42),
    ),
    nnodes=n_nodes,
)
cortex.projections = [
    intra(
        cortex,
        source_cvar=["y1", "y2"],
        target_cvar="y1",
        weights=w_sc,
        lengths=lengths_mm,
        cv=10.0,
        coupling=SigmoidalJansenRit(a=0.45),
    )
]
nets = NetworkSet(subnets=[cortex]).configure()

# %% [markdown]
# ## 3. Posterior-AD vs. Frontal-FTD Synaptic Slowing Sweep (`nb.sweep`)
#
# We sweep slowing severity $s \in [0.00, 0.15, 0.30, 0.45, 0.60]$ for both posterior-biased AD
# and anterior-biased FTD gradients in a single vectorized `nb.sweep` call (`monitor_period_ms = 4.0`
# ⇒ `fs = 250 Hz`), projecting cortical pyramidal PSPs (`y1 - y2`) through `eeg_mon.gain.T`.

# %%
w_post = 0.5 * (1.0 - ap_axis)
w_ant = 0.5 * (1.0 + ap_axis)
severities = np.array([0.00, 0.15, 0.30, 0.45, 0.60], dtype=np.float64)

b_list, B_list = [], []
for sev in severities:
    b_list.append(b0 * (1.0 - sev * w_post))
    B_list.append(B0 * (1.0 + 0.35 * sev * w_post))
for sev in severities:
    b_list.append(b0 * (1.0 - sev * w_ant))
    B_list.append(B0 * (1.0 + 0.35 * sev * w_ant))

sw = nb.sweep(
    nets,
    simulation_length=12000.0,
    burn_in_ms=2000.0,
    monitor_period_ms=4.0,
    seed=42,
    device="cpu",
    **{"ctx.b": np.array(b_list), "ctx.B": np.array(B_list)},
)
src = np.asarray(sw.tavg["ctx"], dtype=np.float64)
eeg_all = (src[:, :, 0, :, 0] - src[:, :, 1, :, 0]) @ eeg_mon.gain.T  # (10, T, 19)
fs_sim = 250.0
print(f"nb.sweep elapsed: {sw.elapsed_seconds:.2f} s | simulated EEG shape: {eeg_all.shape}")

n_s = len(severities)
ad_post_pf = np.zeros(n_s)
ad_ant_pf = np.zeros(n_s)
ftd_post_pf = np.zeros(n_s)
ftd_ant_pf = np.zeros(n_s)
for i in range(n_s):
    ad_ant_pf[i] = g25.compute_region_metrics(eeg_all[i].T, fs_sim, ch_1020, g25.ANT_LABELS, peak_band=(3.0, 14.0))["peak_f_hz"]
    ad_post_pf[i] = g25.compute_region_metrics(eeg_all[i].T, fs_sim, ch_1020, g25.POST_LABELS, peak_band=(3.0, 14.0))["peak_f_hz"]
    ftd_ant_pf[i] = g25.compute_region_metrics(eeg_all[n_s + i].T, fs_sim, ch_1020, g25.ANT_LABELS, peak_band=(3.0, 14.0))["peak_f_hz"]
    ftd_post_pf[i] = g25.compute_region_metrics(eeg_all[n_s + i].T, fs_sim, ch_1020, g25.POST_LABELS, peak_band=(3.0, 14.0))["peak_f_hz"]

sim_records = {
    "HC": {"data": eeg_all[0].T, "sfreq": fs_sim, "ch_names": ch_1020},
    "AD_post": {"data": eeg_all[n_s - 1].T, "sfreq": fs_sim, "ch_names": ch_1020},
    "FTD_ant": {"data": eeg_all[2 * n_s - 1].T, "sfreq": fs_sim, "ch_names": ch_1020},
}
sim_summary = g25.summarize_group_regions(sim_records, peak_band=(3.0, 14.0))
for grp in ("HC", "AD_post", "FTD_ant"):
    ma, mp = sim_summary[grp]["Ant"], sim_summary[grp]["Post"]
    print(
        f"  {grp:7s} | Ant: pf={ma['peak_f_hz']:.2f} Hz, χ={ma['exponent']:.2f}, LZC={ma['lzc']:.3f} | "
        f"Post: pf={mp['peak_f_hz']:.2f} Hz, χ={mp['exponent']:.2f}, LZC={mp['lzc']:.3f}"
    )

fig_tvb = g25.plot_tvb_rostrocaudal_dissociation(
    sim_summary, severities, ad_post_pf, ad_ant_pf, ftd_post_pf, ftd_ant_pf
)
plt.show()
