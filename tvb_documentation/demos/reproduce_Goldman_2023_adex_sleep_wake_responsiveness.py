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
# # Reproducing Goldman et al. (2023): AdEx Sleep/Wake Dynamics & Perturbational Complexity
#
# **Paper**: Goldman, J. S., Kusch, L., Aquilue, D., Yalçınkaya, B. H., Depannemaecker, D., Ancourt, K.,
# Nghiem, T.-A. E., Jirsa, V., & Destexhe, A. (2023).
# *A comprehensive neural simulation of slow-wave sleep and highly responsive wakefulness dynamics.*
# **Frontiers in Computational Neuroscience**, 16:1058957.
# DOI: [10.3389/fncom.2022.1058957](https://doi.org/10.3389/fncom.2022.1058957) (CC-BY 4.0).
# **Companion Repository**: [tvb-adex-showcase3-git](https://gitlab.ebrains.eu/kancourt/tvb-adex-showcase3-git).
#
# ## Mean-Field AdEx Equations (`models.ZerlautAdaptationSecondOrder`)
# Each cortical region runs a 2nd-order AdEx mean-field model tracking firing rates $(\nu_e, \nu_i)$,
# rate covariances $(C_{ee}, C_{ei}, C_{ii})$, spike-frequency adaptation $(W_e, W_i)$, and Ornstein–Uhlenbeck noise:
#
# $$T\dot{\nu}_\mu = (\mathcal{F}_\mu - \nu_\mu) + \frac{1}{2}c_{\lambda\eta}\frac{\partial^2\mathcal{F}_\mu}{\partial\nu_\lambda\partial\nu_\eta}, \qquad
# \dot{W}_e = -\frac{W_e}{\tau_{w,e}} + \frac{a_e}{\tau_{w,e}}(\mu_V - E_{L,e}) + b_e \nu_e$$
#
# (with $a_e = 0$ here, matching Goldman et al., 2023). Tuning spike-triggered adaptation **$b_e = 0\;\text{pA}$** produces asynchronous-irregular (AI) wakefulness,
# while **$b_e = 60\;\text{pA}$** yields synchronized Up–Down slow-wave sleep (SWS).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Goldman et al. (2023) | This TVB Demo |
# |---|---|---|
# | Mean-field model | TVB-AdEx 2nd-order (EBRAINS showcase) | Native TVB C++ `models.ZerlautAdaptationSecondOrder` |
# | Connectome | 68-region human DTI | Bundled TVB `connectivity_76.zip` + 62-ch average-ref EEG leadfield |
# | Integrator / coupling | `dt = 0.1 ms`, Eq. 12 `S = 0.5, C_jj = 1` | `dt = 0.25 ms` (spont/evoked), `G = 0.040` (row-max norm, `diag = 0`, PFP-free with full-horizon IC) |
# | Spontaneous FC (Fig. 4) | Hemispheric blocks; `FC_II > FC_EE` (`t=-8.5, p=2.8e-17`) | **Not reproduced at `G = 0.040`**: near-zero uncorrelated FC (`FC_EE ≈ FC_II ≈ 0.00`, `PLI ≈ 0.06–0.07`) |
# | Perturbation | Square-wave firing-rate input (`0.01, 0.1, 1.0 Hz`, 50 ms) | `PulseTrain` ($\tau=8\;\text{ms}$) on `dE/dt`: `0.00015, 0.00025, 0.00035 kHz/ms` (`~1.2, 2.0, 2.8 Hz` integrated jump) at `rPMCDL` |
# | Ignition propagation (Fig. 7B–C) | Widespread Wake propagation vs. restricted SWS | **Local-only (`1/76` ROIs at `rPMCDL`) across all `b_e`**: Wake off-site `|ΔE| ≤ 0.044 Hz` stays below `4 * pre_stim_sd` (even up to `G = 0.15`, `|ΔE| ≤ 0.081 Hz`) |
# | Complexity (Fig. 7D–F) | Casali (2013) `PCI` peaks at intermediate `b_e = 40 pA` (`40` trials) | `tvb.analyzers.complexity.compute_pcist` (Comolatti et al., 2019; debiased null-SNR floor), `12` trials: **not reproduced** — single-trial medians are `0.00`, trial-avg `PCIst` (mid) rises `0.00, 0.00, 0.00, 2.42` (`b_e = 0, 20, 40, 60 pA`) |
# | Reference figure | Frontiers Fig. 7 (CC-BY 4.0) | Paired comparison with `Goldman_2023_ref_fig.jpg` |

# %% [markdown]
# ## 1. Connectome, 62-Channel EEG Leadfield & Stimulation Site Loading
#
# We load `connectivity_76.zip` together with TVB's bundled `projection_eeg_62_surface_16k.mat` leadfield aggregated onto the 76 cortical regions via `regionMapping_16k_76.txt`. Right dorsolateral premotor cortex (`rPMCDL`) serves as the true premotor stimulation site.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import complexity as tvb_comp
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import notebook as nb
from paper_reproductions import goldman2023 as g23

env = g23.load_connectome_and_eeg()
conn = env["conn"]
print(
    f"Loaded connectivity_76.zip ({conn.number_of_regions} regions) + "
    f"62-ch EEG leadfield {env['gain_reg'].shape} | rPMC stim ROI: {env['stim_label']} (#{env['stim_roi']})"
)

# %% [markdown]
# ## 2. Explicit TVB `ZerlautAdaptationSecondOrder`, Stimulus & Monitor Construction
#
# We explicitly construct the 2nd-order AdEx model (`E_L,e = -63 mV`, `E_L,i = -65 mV`, `τ_w,e = 500 ms`, `T = 20 ms`, `K_ext,e = 400`, `τ_OU = 5 ms`), the `PulseTrain` stimulus targeting `rPMCDL`, stochastic Heun integration (`dt = 0.25 ms`), and `TemporalAverage` monitoring.

# %%
adex_model = models.ZerlautAdaptationSecondOrder(
    E_L_e=np.array([-63.0]),
    E_L_i=np.array([-65.0]),
    a_e=np.array([0.0]),
    b_e=np.array([0.0]),
    a_i=np.array([0.0]),
    b_i=np.array([0.0]),
    tau_w_e=np.array([500.0]),
    tau_w_i=np.array([1.0]),
    T=np.array([20.0]),
    external_input_ex_ex=np.array([0.315e-3]),
    external_input_ex_in=np.array([0.0]),
    external_input_in_ex=np.array([0.315e-3]),
    external_input_in_in=np.array([0.0]),
    K_ext_e=np.array([400]),
    K_ext_i=np.array([0]),
    weight_noise=np.array([1e-4]),
    tau_OU=np.array([5.0]),
)
stim_w = np.zeros(conn.number_of_regions, dtype=np.float64)
stim_w[env["stim_roi"]] = 0.00025
pulse_stim = StimuliRegion(
    temporal=PulseTrain(parameters={"T": 5_000.0, "tau": 8.0, "onset": 1_000.0, "amp": 1.0}),
    connectivity=conn,
    weight=stim_w,
)
evoked_sim = simulator.Simulator(
    model=adex_model,
    connectivity=conn,
    coupling=coupling.Scaling(a=np.array([g23.DEFAULT_COUPLING_A])),
    integrator=integrators.HeunStochastic(
        dt=0.25, noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    ),
    stimulus=pulse_stim,
    monitors=(monitors.TemporalAverage(period=4.0),),
).configure()
print(
    f"Configured {type(adex_model).__name__} with G={g23.DEFAULT_COUPLING_A:.3f}, "
    f"rPMCDL pulse=0.00025 kHz/ms (tau=8 ms), dt={evoked_sim.integrator.dt} ms"
)

# %% [markdown]
# ## 3. Working-Point Sweep (`nb.sweep`) — Checking for Paroxysmal Fixed Points
#
# Without full-horizon IC fill, trajectories on `connectivity_76.zip` can escape into the ~193 Hz paroxysmal fixed point (PFP); even lower global coupling (e.g., `G = 0.010`) relies on proper history initialization to stay clean. A quick `nb.sweep(..., device="vulkan:0", features=("mean", "std", "max"))` with full-horizon IC verifies `0/4` PFP cells (`max(ν_e) < 150 Hz`) across `G ∈ [0.010, 0.120]` and `b_e ∈ {0, 20, 40, 60} pA`, and we retain `G = 0.040` as a conservative PFP-free working point.

# %%
wp = g23.run_working_point_sweep(env, device="vulkan:0")
print(f"Working-point sweep on {wp['device_used']} ({wp['elapsed_s']:.2f} s):")
for j, g_val in enumerate(wp["g_vals"]):
    n_pfp = int((wp["max_hz"][:, j] > g23.PFP_THRESHOLD_HZ).sum())
    print(
        f"  G={g_val:.3f} | mean={wp['mean_hz'][:, j].mean():5.2f} Hz | "
        f"max={wp['max_hz'][:, j].max():5.1f} Hz | PFP cells={n_pfp}/{len(wp['b_vals'])}"
    )

# %% [markdown]
# ## 4. Spontaneous Wakefulness ($b_e = 0$ pA) vs. Slow-Wave Sleep ($b_e = 60$ pA)
#
# We run 14 s simulations (2 s burn-in discarded) at `G = 0.040` and compute Welch PSD (`1–3 Hz` power ratio `P_60 / P_0`), E–E and I–I zero-lag Pearson FC, and Hilbert Phase-Lag Index (PLI). Note that evoked trials initialize `W_e ~ U(0, 20 pA)` for `b_e > 0` (`U(0, 0.5)` for `b_e = 0`) with a 600 ms burn-in relative to `τ_w,e = 500 ms` to desynchronize initial phases across trials.

# %%
spont = g23.run_spontaneous_wake_vs_sleep(env, coupling_a=g23.DEFAULT_COUPLING_A)
print(f"Slow-wave 1–3 Hz PSD power ratio (P_60 / P_0): {spont['sw_psd_ratio_60_vs_0']:.1f}×")
for be in spont["b_values"]:
    tr = spont["traces"][be]
    st = spont["fc_stats"][be]
    print(
        f"  b_e={be:4.0f} pA | E mean={tr['E'].mean():5.2f} Hz, max={tr['E'].max():4.1f} Hz | "
        f"FC_EE mean={st['fc_mean']:.3f} (SD={st['fc_sd']:.3f}) | FC_II mean={st['fc_ii_mean']:.3f} | PLI={st['pli_mean']:.3f}"
    )

fig1 = g23.plot_spontaneous_dynamics(spont)
plt.show()

# %% [markdown]
# ## 5. Cortical Perturbation (`PulseTrain`), Matched-Seed Ignition & Comolatti `PCIst`
#
# Using PFP-safe stimulation amplitudes (`0.00015, 0.00025, 0.00035 kHz/ms`, `~1.2, 2.0, 2.8 Hz` integrated jumps), we compute:
# - **Matched-seed ignition latency**: first crossing of `|E_evoked - E_unstim| > max(4 * pre_stim_sd, 0.05 Hz)` against an unstimulated simulation sharing the exact same noise seed (using each ROI's pre-stim baseline SD from `E_unstim`, preventing false triggers from spontaneous SWS Up–Down phase drift).
# - **Comolatti (2019) `PCIst`**: computed via `tvb.analyzers.complexity.compute_pcist` on both trial-averaged and single-trial average-referenced 62-channel EEG. Any trial exceeding `150 Hz` is counted and excluded from averaging.

# %%
pert = g23.run_perturbation_and_pcist(env, n_trials=12, coupling_a=g23.DEFAULT_COUPLING_A)
for be in pert["b_values"]:
    n_ign = int(np.isfinite(pert["ign_maps"][be]).sum())
    med_mid = float(np.median(pert["pci_results"]["mid"][be]))
    avg_mid = float(pert["pci_avg"]["mid"][be])
    pfp_m, tot_m = pert["pfp_counts"]["mid"][be]
    print(
        f"  b_e={be:4.0f} pA | ignited ROIs={n_ign:2d}/76 | "
        f"trial-avg PCIst (mid)={avg_mid:5.2f} | median={med_mid:5.2f} | PFP={pfp_m}/{tot_m}"
    )
for key in ("low", "mid", "high"):
    vals = [f"{pert['pci_avg'][key][b]:.2f}" for b in pert["b_values"]]
    pfps = [f"{pert['pfp_counts'][key][b][0]}/{pert['pfp_counts'][key][b][1]}" for b in pert["b_values"]]
    print(f"  Amp {key:4s} ({pert['amps'][key]:.5f}): trial-avg PCIst={vals} | PFPs={pfps}")

fig2 = g23.plot_evoked_and_pcist(env, pert)
plt.show()

# %% [markdown]
# ## 6. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 7 of Goldman et al. (2023) (Frontiers, CC-BY 4.0)
# directly above our TVB reproduction of evoked responses (with lower SD clipped at 0 Hz), cortical
# ignition propagation, and `PCIst` across adaptation values $b_e \in \{0, 20, 40, 60\}\;\text{pA}$.

# %%
_ref = pathlib.Path("figures/Goldman_2023_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Goldman_2023_ref_fig.jpg")
fig_cmp = g23.plot_paired_comparison(_ref, env, pert)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **PFP-free working point (`G = 0.040` with full-horizon IC)**: Broadcasting initial conditions across the full delay horizon (`history.n_time`, avoiding random `[0, 250 Hz]` buffer fill) and aggregating surface EEG gain via `.sum(axis=1)` yields `0` PFP escapes across all `b_e ∈ {0, 20, 40, 60} pA`.
# - **Single-parameter sleep–wake transition**: Increasing $b_e$ from `0` to `60 pA` shifts firing from steady AI wakefulness to Up–Down slow waves with the exact `1–3 Hz` PSD power ratio printed above.
# - **Evoked wave propagation & `PCIst` (limitations)**: Trial-averaged (`n = 12`) and single-trial median `PCIst` values and ignited ROI counts are printed above. Using baseline-normalized `max(4 * pre_stim_sd, 0.05 Hz)` thresholding eliminates the spurious SWS Up–Down phase-drift triggers seen at fixed `0.01 Hz`, leaving only local `rPMCDL` ignition (`1/76` ROIs across all `b_e`, unlike Fig. 7B–C's widespread Wake propagation). Note that at `G = 0.040` (row-max norm, `diag = 0`), spontaneous FC is also flat noise (`~0.00`, missing Fig. 4 hemispheric blocks and `FC_II > FC_EE`). Under the autocorrelation- and rank-debiased `compute_pcist` null-SNR floor, single-trial medians collapse to `0.00` across all `b_e` and amplitudes, while trial-averaged `PCIst` stays `0.00` at low amplitude (`0.00015 kHz/ms`) and steps up only in the high-adaptation SWS states (`mid`: `0.00, 0.00, 0.00, 2.42`; `high`: `0.00, 0.00, 2.38, 2.39`), failing to reproduce the paper's intermediate `b_e = 40 pA` peak.
