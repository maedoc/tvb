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
# We test a mechanistic dissociation on the DK-68 connectome (`connectivity_68.zip`) with
# coordinate-aligned 19-channel 10–20 `monitors.EEG.from_region_gain`:
# - **Chronic disease axis (`b`)**: inhibitory synaptic decay rate $b \in [0.040, 0.088]\,\mathrm{ms}^{-1}$
#   (slow/structural E/I remodeling that robustly shifts the broadband `1/f` exponent $\chi$).
# - **Acute dopaminergic axis (`μ`)**: external cortical drive/gain $\mu \in [0.12, 0.44]\,\mathrm{mV}$
#   (fast L-DOPA-like gain modulation that alters narrowband beta power `13–30 Hz` strongly at
#   intermediate/healthy $b$; in the low-$b$ PD-like regime `b=0.040`, the steep `1/f` exponent $\chi$
#   remains comparatively stable ($\Delta\chi \approx 0.24$), whereas at healthy `b=0.064`, $\chi$
#   flattens substantially under increasing drive ($\Delta\chi \approx -0.62$)).
#
# ## Paper vs. Demo Scope
# | Aspect | McKeown et al. (2023/2024) | This Demo |
# |---|---|---|
# | Cohort | Two datasets (`ds002778` + `ds003490`, N=81) | Full `ds002778` `participants.tsv` + paired `sub-pd3` (OFF & ON, F 52 yr) & matched `sub-hc1` (F 54 yr), first 60 s |
# | Preprocessing | ICA, notch, artifact rejection | Pure SciPy/NumPy 24-bit `.bdf` read (`neuro_io.read_bdf`) + 1–45 Hz bandpass + average reference |
# | Spectral metrics | `specparam` / `FOOOF` exponent, offset, peaks | TVB `spectral.{compute_welch_psd, detrend_one_over_f, compute_bandpower}` |
# | Mechanistic TVB extension | Empirical case-control & ON/OFF stats | 2D `JansenRit` `(b, μ)` `nb.sweep` (`grid=True`) + `monitors.EEG.from_region_gain` |

# %% [markdown]
# ## 1. Empirical Resting-State PD OFF vs. ON vs. Matched HC (`ds002778`)
#
# We load `participants.tsv` and the 32-channel BioSemi `.bdf` recordings for `sub-hc1` (HC, F, 54 yr,
# MMSE = 30) and paired `sub-pd3` OFF/ON L-DOPA (PD, F, 52 yr, MMSE = 29, disease duration 9 yr).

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
emp_res = {}
print(f"Synthetic fallback: {ds['is_synthetic']} | Cohort counts: {ds['cohort_counts']}")
for label in ("HC", "PD_OFF", "PD_ON"):
    rec = ds["subjects"][label]
    res = mk.compute_pd_spectral_metrics(rec["data"], rec["sfreq"], rec["ch_names"])
    emp_res[label] = res
    print(
        f"  {label:6s} {rec['sid']} (Age={rec['age']}, {rec['gender']}, MMSE={rec['mmse']}): "
        f"shape={rec['data'].shape}, fs={rec['sfreq']} Hz | "
        f"1/f χ={res['exponent']:.2f}, off={res['offset']:.2f}, "
        f"rel_α={res['rel_alpha']:.3f}, rel_β={res['rel_beta']:.3f}"
    )

fig_emp = mk.plot_empirical_pd(emp_res, ds["cohort_counts"], is_synthetic=bool(ds["is_synthetic"]))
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
for i in range(len(b_vals)):
    for j in range(len(mu_vals)):
        k = i * len(mu_vals) + j
        f, p = spectral.compute_welch_psd(eeg_all[k], fs=fs_sim, nperseg=1000, axis=0)
        pm = p.mean(axis=1)
        _, slope, _ = spectral.detrend_one_over_f(f, pm, fit_range=(3.0, 45.0))
        exp_grid[i, j] = float(-slope)
        beta_grid[i, j] = float(spectral.compute_bandpower(f, pm, {"beta": (13.0, 30.0)}, relative=True)["beta"])

print(
    f"PD-like steep axis (b=0.040): 1/f χ range = [{exp_grid[0].min():.2f}, {exp_grid[0].max():.2f}] "
    f"(Δχ={exp_grid[0].max() - exp_grid[0].min():.2f}, relatively stable)"
)
print(
    f"HC/intermediate axis (b=0.064): 1/f χ shifts {exp_grid[2, 0]:.2f} -> {exp_grid[2, -1]:.2f} "
    f"(Δχ={exp_grid[2, -1] - exp_grid[2, 0]:+.2f}) | "
    f"rel_β range = [{beta_grid[2].min():.3f}, {beta_grid[2].max():.3f}] "
    f"(ratio={beta_grid[2].max() / max(beta_grid[2].min(), 1e-6):.2f}x)"
)
print(
    f"Across chronic b (at μ=0.20): 1/f χ shifts {exp_grid[0, 1]:.2f} -> {exp_grid[-1, 1]:.2f} "
    f"(Δχ={exp_grid[0, 1] - exp_grid[-1, 1]:.2f})"
)

fig_tvb = mk.plot_tvb_pd_dissociation(b_vals, mu_vals, exp_grid, beta_grid)
plt.show()
