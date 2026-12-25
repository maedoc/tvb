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
# versus anterior-weighted $w_j^{\mathrm{FTD}} = \frac{1}{2}(1 + a_j)$ for **FTD-like frontal slowing**
# (baseline `b0 = 0.062 ms^-1` vs. TVB default `0.05` so baseline sits cleanly in the alpha band under
# `SigmoidalJansenRit(a=0.45)`).
#
# *Relation to paper wording & mini-cohort disclosure:* Ghassemkhani et al. (2025) reported **rostral dominance in fractal
# dimension (FD) in AD**, **caudal dominance in FTD**, and **reduced LRTCs (particularly caudally)
# in both disorders**. Because synaptic slowing lowers signal complexity/FD, **posterior slowing in
# AD** naturally yields higher *rostral* FD (and vice versa for FTD). We compute both matched-window
# (`10 s` at `100 Hz`) LZC and **Higuchi Fractal Dimension (HFD)** alongside spectral slowing (`δ–γ`).
#
# > **Important empirical mini-cohort caveat:** Only `n = 3`/group subjects from `ds004504` are cached locally
# > (`9` files, ~250 MB). On this tiny 3-subject-per-group sample, **the empirical Ant-vs-Post LZC and HFD medians
# > REVERSE the paper's expected rostrocaudal asymmetry for both disorders** (exact values printed in Section 1:
# > AD shows `Ant < Post` for both LZC and HFD; FTD shows `Ant > Post` for both LZC and HFD, plus elevated FTD
# > `Ant` gamma/muscle-band variance and flattest `1/f χ`). The mechanistic TVB `JansenRit` model in Section 3
# > demonstrates the full-cohort theoretical double dissociation.
#
# ## Paper vs. Demo Scope
# | Aspect | Ghassemkhani et al. (2025) | This Demo |
# |---|---|---|
# | Cohort | Full `ds004504` (`n=36` AD, `23` FTD, `29` HC) | Full `participants.tsv` summary + **cached 3-subj/group mini-cohort** (HC: `sub-038,39,40`; AD: `sub-003,5,6`; FTD: `sub-067,69,70`; first 60 s) |
# | Spectral & complexity metrics | Relative bandpower (`δ–γ`, incl. `30–45 Hz`), HFD (`kmax=126` on 1 s @ 500 Hz dataset 1; `kmax=32` @ 128 Hz dataset 2), LRTC/DFA | TVB `spectral.*` (`δ–γ`, incl. `gamma 30–45 Hz` & slowing ratio `(δ+θ)/(α+β)`), matched `10 s` @ `100 Hz` `complexity.compute_lzc`, and **Higuchi FD (`k_max = 8`)** (LRTC/DFA omitted for 60 s window) |
# | Scalp montage | 19-ch 10–20 (`POST`: `T5, P3, Pz, P4, T6, O1, O2`) | Exact same 19-ch 10–20 (`ANT` 7 ch + `POST` 7 ch including `T5, T6`) |
# | Mechanistic TVB extension | Empirical cohort analysis | Whole-brain `JansenRit` (DK-68, `b0=0.062`) posterior-AD vs. frontal-FTD synaptic slowing via **4-seed** `nb.sweep` + `monitors.EEG.from_region_gain` |
# | Statistical scope | Group-level rostrocaudal dissociation | 3-subj/group medians ± IQRs (illustrative, NOT inferential; empirical Ant/Post ordering reverses paper claim) |

# %% [markdown]
# ## 1. Empirical Resting-State Eyes-Closed EEG Mini-Cohort (`ds004504`)
#
# We fetch `participants.tsv` and preprocessed EEGLAB `.set` derivatives for **3 age-matched subjects
# per group** (`HC`: `sub-038, 039, 040`; `AD`: `sub-003, 005, 006`; `FTD`: `sub-067, 069, 070`),
# average-reference them, and report medians & IQRs across anterior vs. posterior channels.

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
emp_cohort = g25.summarize_group_cohorts(ds["groups"], peak_band=(4.0, 14.0))
print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"Full cohort counts: {ds['group_counts']} (total={ds['n_participants']})"
)
for grp in ("HC", "AD", "FTD"):
    n_g = emp_cohort[grp]["n"]
    print(f"{grp:3s} (n={n_g} mini-cohort):")
    for reg in ("Ant", "Post"):
        m = emp_cohort[grp][reg]
        print(
            f"    {reg:4s}: med peak={m['peak_f_hz']:.2f} Hz | 1/f χ={m['exponent']:.2f} | "
            f"slow(δ+θ)={m['slow'][1]:.3f} | (δ+θ)/(α+β)={m['slowing_ratio'][1]:.2f} | "
            f"γ={m['gamma'][1]:.3f} | LZC(10s)={m['lzc'][1]:.3f} | HFD={m['hfd'][1]:.3f}"
        )

fig_emp = g25.plot_empirical_ad_ftd(emp_cohort, ds["group_counts"], is_synthetic=bool(ds["is_synthetic"]))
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
nsig[4, :] = 0.030  # Diffusion D = nsig; TVB noise amplitude g = sqrt(2 * nsig) ≈ 0.245.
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
# Using a small-sample `n=3`/group subset from OpenNeuro `ds004504` (high inter-subject variance;
# ASR + ICLabel preprocessed derivatives, which may still retain residual EMG/muscle power affecting
# empirical FTD > HC LZC/HFD ordering),
# we apply a 40 Hz zero-phase anti-aliasing low-pass before 100 Hz decimation and compute
# Higuchi FD via `tvb.analyzers.complexity.compute_higuchi_fd`.
# We sweep slowing severity $s \in [0.00, 0.15, 0.30, 0.45, 0.60]$ for both posterior-biased AD
# and anterior-biased FTD gradients across **4 independent stochastic seeds** in a single vectorized
# `nb.sweep` call (`9 × 4 = 36` runs, `monitor_period_ms = 4.0` ⇒ `fs = 250 Hz`), projecting cortical
# pyramidal PSPs (`y1 - y2`) through `eeg_mon.gain.T`.

# %%
w_post = 0.5 * (1.0 - ap_axis)
w_ant = 0.5 * (1.0 + ap_axis)
severities = np.array([0.00, 0.15, 0.30, 0.45, 0.60], dtype=np.float64)
n_seeds = 4

b_list = [np.full(n_nodes, b0, dtype=np.float64)]
B_list = [np.full(n_nodes, B0, dtype=np.float64)]
for sev in severities[1:]:
    b_list.append(b0 * (1.0 - sev * w_post))
    B_list.append(B0 * (1.0 + 0.35 * sev * w_post))
for sev in severities[1:]:
    b_list.append(b0 * (1.0 - sev * w_ant))
    B_list.append(B0 * (1.0 + 0.35 * sev * w_ant))

sw = nb.sweep(
    nets,
    simulation_length=12000.0,
    burn_in_ms=2000.0,
    monitor_period_ms=4.0,
    n_seeds=n_seeds,
    seed=42,
    device="cpu",
    **{"ctx.b": np.array(b_list), "ctx.B": np.array(B_list)},
)
src = np.asarray(sw.tavg["ctx"], dtype=np.float64)
eeg_all = (src[:, :, 0, :, 0] - src[:, :, 1, :, 0]) @ eeg_mon.gain.T  # (9*4, T, 19)
fs_sim = 250.0
print(f"nb.sweep elapsed: {sw.elapsed_seconds:.2f} s | simulated EEG shape: {eeg_all.shape} ({len(b_list)} conds × {n_seeds} seeds)")

n_s = len(severities)
ad_idx = [0, 1, 2, 3, 4]
ftd_idx = [0, 5, 6, 7, 8]
peak_band_sim = (2.5, 14.0)


def _cond_pf_stats(cond_i: int, labels) -> tuple[float, float]:
    vals = np.array([
        g25.compute_region_metrics(eeg_all[cond_i * n_seeds + k].T, fs_sim, ch_1020, labels, peak_band=peak_band_sim)["peak_f_hz"]
        for k in range(n_seeds)
    ], dtype=np.float64)
    return float(vals.mean()), float(vals.std(ddof=1) / np.sqrt(n_seeds))


ad_post_pf = np.zeros(n_s)
ad_ant_pf = np.zeros(n_s)
ftd_post_pf = np.zeros(n_s)
ftd_ant_pf = np.zeros(n_s)
ad_post_sem = np.zeros(n_s)
ad_ant_sem = np.zeros(n_s)
ftd_post_sem = np.zeros(n_s)
ftd_ant_sem = np.zeros(n_s)
for i in range(n_s):
    ad_ant_pf[i], ad_ant_sem[i] = _cond_pf_stats(ad_idx[i], g25.ANT_LABELS)
    ad_post_pf[i], ad_post_sem[i] = _cond_pf_stats(ad_idx[i], g25.POST_LABELS)
    ftd_ant_pf[i], ftd_ant_sem[i] = _cond_pf_stats(ftd_idx[i], g25.ANT_LABELS)
    ftd_post_pf[i], ftd_post_sem[i] = _cond_pf_stats(ftd_idx[i], g25.POST_LABELS)

# Representative seed-0 spectra & bars for top panels; 4-seed mean ± SEM for trajectory
sim_records = {
    "HC": {"data": eeg_all[0].T, "sfreq": fs_sim, "ch_names": ch_1020},
    "AD_post": {"data": eeg_all[ad_idx[-1] * n_seeds].T, "sfreq": fs_sim, "ch_names": ch_1020},
    "FTD_ant": {"data": eeg_all[ftd_idx[-1] * n_seeds].T, "sfreq": fs_sim, "ch_names": ch_1020},
}
sim_summary = g25.summarize_group_regions(sim_records, peak_band=peak_band_sim)
for grp in ("HC", "AD_post", "FTD_ant"):
    ma, mp = sim_summary[grp]["Ant"], sim_summary[grp]["Post"]
    print(
        f"  {grp:7s} (seed0) | Ant: pf={ma['peak_f_hz']:.2f} Hz, χ={ma['exponent']:.2f}, LZC={ma['lzc']:.3f} | "
        f"Post: pf={mp['peak_f_hz']:.2f} Hz, χ={mp['exponent']:.2f}, LZC={mp['lzc']:.3f}"
    )
print(
    f"4-seed mean PF @ s={severities[-1]:.2f}: "
    f"AD_post Ant={ad_ant_pf[-1]:.2f}±{ad_ant_sem[-1]:.2f} vs Post={ad_post_pf[-1]:.2f}±{ad_post_sem[-1]:.2f} Hz | "
    f"FTD_ant Ant={ftd_ant_pf[-1]:.2f}±{ftd_ant_sem[-1]:.2f} vs Post={ftd_post_pf[-1]:.2f}±{ftd_post_sem[-1]:.2f} Hz"
)

fig_tvb = g25.plot_tvb_rostrocaudal_dissociation(
    sim_summary,
    severities,
    ad_post_pf,
    ad_ant_pf,
    ftd_post_pf,
    ftd_ant_pf,
    ad_post_sem=ad_post_sem,
    ad_ant_sem=ad_ant_sem,
    ftd_post_sem=ftd_post_sem,
    ftd_ant_sem=ftd_ant_sem,
    n_seeds=n_seeds,
)
plt.show()
