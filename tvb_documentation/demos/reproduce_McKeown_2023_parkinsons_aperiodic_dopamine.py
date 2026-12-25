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
# # Reproducing McKeown et al. (2023/2024): Medication-Invariant Aperiodic EEG in Parkinson's Disease
#
# **Citation**: McKeown, D. J., Jones, M., Pihl, C., Finley, A. J., Kelley, N. J., Baumann, O.,
# Schinazi, V. R., Moustafa, A. A., Cavanagh, J. F., & Angus, D. J. (2023/2024).
# *Medication-invariant resting aperiodic and periodic neural activity in Parkinson's disease.*
# **Psychophysiology**, 61, e14478.
# DOI: [10.1111/psyp.14478](https://doi.org/10.1111/psyp.14478) (**CC-BY 4.0**).
#
# **Dataset**: OpenNeuro [`ds002778`](https://openneuro.org/datasets/ds002778) (**CC0**; UCSD
# resting-state BioSemi `.bdf` cohort: 15 PD with paired OFF/ON L-DOPA sessions + 16 HC).
#
# ## Chronic E/I Remodeling vs. Acute Dopaminergic Gain (`JansenRit` 2D Sweep)
# We map a 2D `(b, μ)` parameter space on the DK-68 connectome (`connectivity_68.zip`) with
# coordinate-aligned 19-channel 10–20 `monitors.EEG.from_region_gain` (using excitatory rate
# `a = 0.12 ms^-1` vs. TVB default `0.10` to keep the baseline peak near alpha/low-beta):
# - **Chronic inhibitory decay rate (`b`)**: $b \in [0.040, 0.088]\,\mathrm{ms}^{-1}$.
# - **Acute dopaminergic drive (`μ`)**: $\mu \in [0.12, 0.44]\,\mathrm{ms}^{-1}$ (kHz mean extrinsic firing rate).
#
# Crucially, **we compare raw relative beta (`rel_beta`) directly against aperiodic-detrended
# periodic beta (`periodic_log`, 13–30 Hz)** to test McKeown et al.'s central methodological
# finding: elevated `1/f` exponent/offset persists across medication, whereas **no reliable beta
# difference remains once the `1/f` background is removed**. The heatmaps also reveal *diagonal*
# `(b, μ)` co-variation rather than strict orthogonality: at `b = 0.040`, dominant frequency drops
# into delta/theta (`~3.5–5.8 Hz`) where beta is suppressed and `Δχ` is non-monotonic, whereas at
# healthy `b = 0.064`, `χ` flattens substantially with increasing `μ` (`Δχ ≈ -0.78` on `2–40 Hz`).
#
# ## Paper vs. Demo Scope
# | Aspect | McKeown et al. (2023/2024) | This Demo |
# |---|---|---|
# | Cohort | Two datasets (`ds002778` + `ds003490`; 81 raw pool, **N = 52 analyzed: 26 PD + 26 CTL**) | Full `ds002778` `participants.tsv` + **3-subj/group mini-cohort** (`3 HC`: `sub-hc1,2,4`; `3 paired PD OFF/ON`: `sub-pd3,5,9`; first 60 s) |
# | Preprocessing | ICA, notch, artifact rejection | Pure SciPy/NumPy 24-bit `.bdf` read (`neuro_io.read_bdf`) + 1–45 Hz bandpass + average reference |
# | Spectral metrics | `specparam` / `FOOOF` exponent, offset, periodic peaks | TVB `spectral.{compute_welch_psd, detrend_one_over_f, compute_bandpower}` (unified **`2–40 Hz`** fit range) — plotting **both raw `rel_beta` and detrended `periodic_beta`** |
# | Mechanistic TVB extension | Empirical case-control & ON/OFF stats | 2D `JansenRit` `(b, μ)` `nb.sweep` (`grid=True`, `a=0.12`) + `monitors.EEG.from_region_gain` |

# %% [markdown]
# ## 1. Empirical Resting-State PD OFF vs. ON vs. HC Mini-Cohort (`ds002778`)
#
# We load `participants.tsv` and 32-channel BioSemi `.bdf` recordings for **3 female HC subjects**
# (`sub-hc1, sub-hc2, sub-hc4`) and **3 paired female PD subjects** OFF and ON L-DOPA
# (`sub-pd3, sub-pd5, sub-pd9`), summarizing group medians & IQRs for `1/f χ`, raw `rel_beta`, and
# **aperiodic-detrended `periodic_beta`**.

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import spectral
from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit

from paper_reproductions import mckeown2023 as mk

ds = mk.load_mckeown2023_dataset(max_seconds=60.0, seed=42)
emp_sum = mk.summarize_pd_group_metrics(ds["groups"])
print(f"Synthetic fallback: {ds['is_synthetic']} | Full ds002778 pool: {ds['cohort_counts']}")
for label in ("HC", "PD_OFF", "PD_ON"):
    s = emp_sum[label]
    print(
        f"  {label:6s} (n={s['n']}): 1/f χ={s['exponent'][0]:.2f} [{s['exponent'][1]:.2f}, {s['exponent'][2]:.2f}] | "
        f"off={s['offset'][0]:.2f} | raw rel_β={s['rel_beta'][0]:.3f} | "
        f"periodic_β={s['periodic_beta'][0]:+.3f} [{s['periodic_beta'][1]:+.3f}, {s['periodic_beta'][2]:+.3f}]"
    )

fig_emp = mk.plot_empirical_pd(emp_sum, ds["cohort_counts"], is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Visible TVB `JansenRit` + 10–20 `monitors.EEG` 2D `(b, μ)` Sweep
#
# We explicitly assemble the 68-region DK `JansenRit` network and `monitors.EEG.from_region_gain`,
# then sweep a `5 × 5` grid of chronic inhibitory decay rate `b` and acute dopaminergic drive `μ`
# via `nb.sweep(..., grid=True, monitor_period_ms=4.0, seed=42)`.

# %%
setup = mk.build_dk68_eeg_setup()
w_sc = setup["weights"]
lengths_mm = setup["lengths"]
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

jr_model = models.JansenRit(
    A=np.full(n_nodes, 3.25),
    B=np.full(n_nodes, 22.0),
    a=np.full(n_nodes, 0.12),
    b=np.full(n_nodes, 0.064),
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

b_vals = np.array([0.040, 0.052, 0.064, 0.076, 0.088], dtype=np.float64)
mu_vals = np.array([0.12, 0.20, 0.28, 0.36, 0.44], dtype=np.float64)

sw = nb.sweep(
    nets,
    simulation_length=12000.0,
    burn_in_ms=2000.0,
    monitor_period_ms=4.0,
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.b": b_vals, "ctx.mu": mu_vals},
)
src = np.asarray(sw.tavg["ctx"], dtype=np.float64)
eeg_all = (src[:, :, 0, :, 0] - src[:, :, 1, :, 0]) @ eeg_mon.gain.T
fs_sim = 250.0
print(f"nb.sweep elapsed: {sw.elapsed_seconds:.2f} s | grid={sw.grid_shape} | EEG={eeg_all.shape}")

exp_grid = np.zeros((len(b_vals), len(mu_vals)), dtype=np.float64)
beta_grid = np.zeros_like(exp_grid)
per_beta_grid = np.zeros_like(exp_grid)
peak_f_grid = np.zeros_like(exp_grid)
for i in range(len(b_vals)):
    for j in range(len(mu_vals)):
        k = i * len(mu_vals) + j
        f, p = spectral.compute_welch_psd(eeg_all[k], fs=fs_sim, nperseg=1000, axis=0)
        pm = p.mean(axis=1)
        det_log, slope, _ = spectral.detrend_one_over_f(f, pm, fit_range=mk.FIT_RANGE)
        f_fit = f[(f >= mk.FIT_RANGE[0]) & (f <= mk.FIT_RANGE[1]) & (f > 0.0)]
        exp_grid[i, j] = float(-slope)
        beta_grid[i, j] = float(spectral.compute_bandpower(f, pm, {"beta": (13.0, 30.0)}, relative=True)["beta"])
        per_beta_grid[i, j] = float(np.mean(det_log[(f_fit >= 13.0) & (f_fit <= 30.0)]))
        peak_f_grid[i, j] = float(spectral.compute_peak_frequency(f, pm, band=(2.0, 30.0)))

print(
    f"Low-b slowed axis (b=0.040): 1/f χ {exp_grid[0, 0]:.2f} -> {exp_grid[0, -1]:.2f} "
    f"(signed Δχ={exp_grid[0, -1] - exp_grid[0, 0]:+.2f}, range={exp_grid[0].max() - exp_grid[0].min():.2f}) | "
    f"peak_f=[{peak_f_grid[0].min():.2f}, {peak_f_grid[0].max():.2f}] Hz (δ/θ)"
)
print(
    f"HC/intermediate axis (b=0.064): 1/f χ {exp_grid[2, 0]:.2f} -> {exp_grid[2, -1]:.2f} "
    f"(signed Δχ={exp_grid[2, -1] - exp_grid[2, 0]:+.2f}) | "
    f"raw rel_β=[{beta_grid[2].min():.3f}, {beta_grid[2].max():.3f}] | "
    f"periodic_β=[{per_beta_grid[2].min():+.3f}, {per_beta_grid[2].max():+.3f}]"
)
print(
    f"Across chronic b (at μ=0.20): 1/f χ {exp_grid[0, 1]:.2f} -> {exp_grid[-1, 1]:.2f} "
    f"(signed Δχ={exp_grid[-1, 1] - exp_grid[0, 1]:+.2f})"
)

fig_tvb = mk.plot_tvb_pd_dissociation(b_vals, mu_vals, exp_grid, beta_grid, per_beta_grid, peak_f_grid)
plt.show()
