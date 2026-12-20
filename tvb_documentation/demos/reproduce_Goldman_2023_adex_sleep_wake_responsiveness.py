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
# \dot{W}_e = -\frac{W_e}{\tau_{w,e}} + b_e \nu_e$$
#
# Tuning spike-triggered adaptation **$b_e = 0\;\text{pA}$** produces asynchronous-irregular (AI) wakefulness,
# while **$b_e = 60\;\text{pA}$** yields synchronized Up–Down slow-wave sleep (SWS).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Goldman et al. (2023) | This TVB Demo |
# |---|---|---|
# | Mean-field model | TVB-AdEx 2nd-order (EBRAINS showcase) | Native TVB C++ `models.ZerlautAdaptationSecondOrder` |
# | Connectome | 68-region human DTI | Bundled TVB `connectivity_76.zip` + 62-ch average-ref EEG leadfield |
# | Perturbation | Right premotor cortex pulse | `PulseTrain` ($\tau=8\;\text{ms}$) + `StimuliRegion` at `rPMCDL` |
# | Complexity | $\text{PCI}^{\text{lz}}$ / $\text{PCI}^{\text{st}}$ (40 trials) | `compute_pcist_comolatti` (Comolatti et al., 2019), 8 trials at mid amp |
# | Reference figure | Frontiers Fig. 7 (CC-BY 4.0) | Paired comparison with `Goldman_2023_ref_fig.jpg` |

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import goldman2023 as g23

env = g23.load_connectome_and_eeg()
print(
    f"Loaded connectivity_76.zip ({env['conn'].number_of_regions} regions) + "
    f"62-ch EEG leadfield {env['gain_reg'].shape} | rPMC-proxy stim ROI: {env['stim_label']} (#{env['stim_roi']})"
)

# %% [markdown]
# ## 1. Spontaneous Wakefulness ($b_e = 0$ pA) vs. Slow-Wave Sleep ($b_e = 60$ pA)

# %%
spont = g23.run_spontaneous_wake_vs_sleep(env)
for be in spont["b_values"]:
    tr = spont["traces"][be]
    st = spont["fc_stats"][be]
    print(
        f"  b_e={be:4.0f} pA | E mean={tr['E'].mean():5.2f} Hz, std={tr['E'].std(axis=0).mean():4.2f} Hz | "
        f"mean FC={st['fc_mean']:.3f} | mean PLI={st['pli_mean']:.3f}"
    )

fig1 = g23.plot_spontaneous_dynamics(spont)
plt.show()

# %% [markdown]
# ## 2. Cortical Perturbation (`PulseTrain`), EEG Propagation & `PCIst` Collapse

# %%
pert = g23.run_perturbation_and_pcist(env, n_trials=8)
for be in pert["b_values"]:
    n_ign = int(np.isfinite(pert["ign_maps"][be]).sum())
    med_mid = float(np.median(pert["pci_results"]["mid"][be]))
    avg_mid = float(pert["pci_avg"]["mid"][be])
    print(f"  b_e={be:4.0f} pA | ignited ROIs={n_ign}/76 | median PCIst (mid)={med_mid:.2f} | trial-avg PCIst={avg_mid:.2f}")

fig2 = g23.plot_evoked_and_pcist(env, pert)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 7 of Goldman et al. (2023) (Frontiers, CC-BY 4.0)
# directly above our TVB reproduction of evoked responses, cortical ignition propagation, and `PCIst`
# across adaptation values $b_e \in \{0, 20, 40, 60\}\;\text{pA}$.

# %%
_ref = pathlib.Path("figures/Goldman_2023_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Goldman_2023_ref_fig.jpg")
fig_cmp = g23.plot_paired_comparison(_ref, env, pert)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Single-parameter sleep–wake transition**: Increasing spike-frequency adaptation $b_e$ from 0 to 60 pA
#   (at `G = 0.010`, 12 s spontaneous window) shifts `ZerlautAdaptationSecondOrder` from steady
#   asynchronous-irregular wakefulness (`mean = 4.82 Hz`, `~12 Hz` PSD peak) to rhythmic Up–Down slow waves
#   (`mean = 1.04 Hz`, ~200× increase in 1–3 Hz slow-wave PSD power), while zero-lag pairwise FC remains weak
#   (`mean ≈ 0`, `SD ≈ 0.05–0.06`) and PLI rises modestly (`0.061 → 0.073`).
# - **Comolatti `PCIst` collapse under `rPMCDL` perturbation**: Across 8 trials at `mid = 0.0006 kHz/ms`
#   (`PulseTrain`, `τ = 8 ms`, average-referenced 62-ch EEG leadfield), **trial-averaged** `PCIst` collapses ~10×
#   from Wake (`11.65` at `b_e = 0 pA`) to SWS (`1.13–1.27` at `b_e = 20–60 pA`), and similarly drops across all
#   three amplitudes (`0.0003`, `0.0006`, `0.0009 kHz/ms`). Note that raw `1.8 SD` ROI ignition counts stay
#   comparable (`47–59/76`) across states because SWS has a low baseline firing variance, and some SWS trials
#   jump into a bistable high-rate state at `rPMCDL`.
