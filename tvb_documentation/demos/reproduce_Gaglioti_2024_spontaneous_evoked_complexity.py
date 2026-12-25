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
# # Reproducing Gaglioti et al. (2024) — Spontaneous `LZc` vs. Evoked `PCI` Complexity
#
# **Citation**:
# > Gaglioti, G., Nieus, T. R., Massimini, M., & Sarasso, S. (2024).
# > *Investigating the impact of local manipulations on spontaneous and evoked brain complexity indices: A large-scale computational model.*
# > **Applied Sciences**, 14(2), 890.
# > DOI: [10.3390/app14020890](https://doi.org/10.3390/app14020890) |
# > Code: [`gianlucagag/TVB-LB_complexity`](https://github.com/gianlucagag/TVB-LB_complexity) (CC-BY 4.0).
#
# ## Scientific Overview
# Brain complexity metrics distinguish conscious from unconscious states, yet how **localized cortical silencing** differentially impacts **spontaneous Lempel–Ziv complexity (`LZc`)** versus **evoked perturbational complexity (`PCI`)** remains poorly understood. Using TVB's **`models.LarterBreakspear`** model on the 76-region **`connectivity_76.zip` (Dconn)** connectome with `HyperbolicTangent` coupling and `PulseTrain` local perturbations, Gaglioti et al. (2024) show that local silencing reduces perturbational complexity relative to spontaneous dynamics.
#
# ### Citations
# - Gaglioti, G., Nieus, T. R., Massimini, M., & Sarasso, S. (2024). *Investigating the impact of local manipulations on spontaneous and evoked brain complexity indices: A large-scale computational model.* **Applied Sciences** 14(2):890.
# - Casali, A. G., et al. (2013). *A theoretically based index of consciousness independent of sensory processing and behavior.* **Sci Transl Med** 5(198):198ra105.
# - Comolatti, R., et al. (2019). *A fast and general method to empirically estimate the complexity of brain responses to transcranial and intracranial stimulations.* **Brain Stimul** 12(5):1280–1289.
# - Larter, R., Speelman, B., & Worth, R. M. (1999). *A coupled ordinary differential equation lattice model for the simulation of epileptic seizures.* **Chaos** 9(3):795–804.
# - Breakspear, M., Terry, J. R., & Friston, K. J. (2003). *Modulation of excitatory synaptic coupling facilitates synchronization and complex dynamics in a biophysical model of neuronal dynamics.* **Network** 14(4):703–732.
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Gaglioti et al. (2024) | This TVB Demo |
# |---|---|---|
# | Connectomes | 76-node `Dconn` (excluding #37, #75) + 998-node `Hconn` | Exact 76-node `Dconn` (`connectivity_76.zip`), excluding #37 (`rCC`), #75 (`lCC`), and silenced patch |
# | Neural mass model | TVB `models.LarterBreakspear` (`LB_DconnParams`) | Exact same `LB_DconnParams` (0 diffs across 30 params) + `HyperbolicTangent` coupling |
# | Signal proxy | Spike-detected IFR (`V > -0.05`, 25 ms window) | Continuous excitatory sigmoid proxy `Q_V = 0.5*(1 + tanh((V - VT)/d_V))` |
# | Integrator / duration | `dt = 0.1 ms`, `period = 1.0 ms`, `nsig = 1e-7`, long traces | `dt = 0.2 ms`, `period = 2.0 ms`, `nsig = 1e-7`, `1200 ms` spont / `900 ms` evoked |
# | Local silencing | `ane = 0, ani = 0.6` on 3-node patches (Sec. 2.1.4, Table 2) | **Demo-scale proxy**: raises `gK` `2.5 → 3.8` on 4-node patches (`k = 3`, excluding isolated & overlapping stim nodes) |
# | Perturbation | `PulseTrain` (`tau = 5 ms, amp = 1.0`) on 12 cortical sites × 21 conditions, 10 subsamples | `PulseTrain` (`tau = 10 ms, amp = 8.0`) on 6 cortical sites × 7 conditions (`4` matched-seed trials) |
# | Parameter sweep | CPU simulations | RTX 4090 Vulkan 2D `(a, gK)` grid sweep (`144` runs, `device="vulkan:0"`) |
# | Complexity metrics | Multivariate LZW `LZc` (`cpr`, detrended) + Casali (2013) `PCI` (LZ76) | `tvb.analyzers.complexity.compute_lzc` (C++ LZ76) + shuffle-normalized `cpr` (region-fastest `order='C'`, no detrend) + Casali (2013) `PCI` (with `PCIst` diagnostic) |

# %% [markdown]
# ## 1. Connectome Loading & Isolated-Node Inspection
#
# First we load `connectivity_76.zip` (`Dconn`) and inspect its zero-degree corpus callosum nodes (`rCC` #37 and `lCC` #75). Matching the authors' `figures.ipynb`, both isolated nodes—and any locally silenced patch nodes—are excluded from all complexity metrics.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import complexity as tvb_comp
from tvb.datatypes import equations, patterns
from tvb.simulator import backend, coupling, integrators, models, monitors, noise, simulator
from paper_reproductions import gaglioti2024 as g24

data = g24.load_dconn_connectome()
conn = data["conn"]
print(
    f"Loaded Dconn: N={data['n_regions']} regions | isolated zero-degree nodes={data['isolated_nodes']} "
    f"({[data['labels'][i] for i in data['isolated_nodes']]})"
)
print(f"Stimulation sites (right hemisphere): {list(zip(data['stim_idx'], data['stim_names']))}")

# %% [markdown]
# ## 2. Explicit TVB `LarterBreakspear`, Coupling, Stimulus & Monitor Construction
#
# Below we explicitly assemble the exact `LB_DconnParams()` neural mass model, `HyperbolicTangent` coupling (`a=0.5`, `midpoint=VT=-0.1`, `sigma=d_V=0.65`), a localized `PulseTrain` stimulus targeting the first stimulation site (`rPFCPOL`; demo uses `tau=10.0 ms, amp=8.0` vs. the paper's `5 ms, amp=1.0` square pulse), stochastic Heun integration (`dt=0.2 ms`, `nsig=1e-7`), and a `TemporalAverage` monitor (`period=2.0 ms`).

# %%
lb_params = g24.lb_dconn_params()
lb_model = models.LarterBreakspear(**lb_params)
lb_coupling = coupling.HyperbolicTangent(
    a=np.array([0.5]), midpoint=np.array([-0.1]), sigma=np.array([0.65])
)
w_stim = np.zeros(data["n_regions"], dtype=np.float64)
w_stim[data["stim_idx"][0]] = 1.0
pulse_eqn = equations.PulseTrain(parameters={"onset": 400.0, "tau": 10.0, "T": 1e9, "amp": 8.0})
lb_stim = patterns.StimuliRegion(temporal=pulse_eqn, connectivity=conn, weight=w_stim)
lb_integrator = integrators.HeunStochastic(
    dt=0.2, noise=noise.Additive(nsig=np.array([1e-7, 0.0, 0.0]), noise_seed=42)
)
lb_monitor = monitors.TemporalAverage(period=2.0)

demo_sim = simulator.Simulator(
    model=lb_model,
    connectivity=conn,
    coupling=lb_coupling,
    integrator=lb_integrator,
    monitors=(lb_monitor,),
    stimulus=lb_stim,
).configure()
print(
    f"Configured LarterBreakspear simulator: gK={lb_params['gK'][0]}, "
    f"coupling={type(lb_coupling).__name__}(a=0.5, mid=-0.1, sigma=0.65), "
    f"dt={lb_integrator.dt} ms, monitor_period={lb_monitor.period} ms"
)

# %% [markdown]
# ## 3. RTX 4090 Vulkan 2D Grid Sweep — Coupling Gain $a$ vs. Local $g_K$
#
# Before running local silencing experiments, we map the model's working-point landscape across global `HyperbolicTangent` coupling `a ∈ [0.05, 0.85]` and potassium conductance `gK ∈ [1.6, 3.6]` (`12 × 12 = 144` runs × `1.6 s` at `dt = 0.2 ms`) using `backend.sweep(..., device="vulkan:0")` benchmarked against `cpu-openmp` (both warmed up once).

# %%
c_grid = np.linspace(0.05, 0.85, 12)
gk_grid = np.linspace(1.6, 3.6, 12)
sweep_res = g24.run_vulkan_lb_sweep(data, c_grid=c_grid, gk_grid=gk_grid, sim_len_ms=1600.0, dt=0.2, device="vulkan:0")
speedup = sweep_res["cpu_s"] / max(1e-6, sweep_res["gpu_s"])
print(
    f"Sweep ({sweep_res['n_runs']} runs × {sweep_res['nstep']} steps): "
    f"device_used={sweep_res['device_used']} ({sweep_res['gpu_s']:.3f} s) vs "
    f"CPU OpenMP ({sweep_res['cpu_s']:.3f} s) -> {speedup:.1f}× speedup"
)
print(
    f"Spontaneous LZc (C++ LZ76) range: [{sweep_res['lzc_map'].min():.3f}, {sweep_res['lzc_map'].max():.3f}] | "
    f"Mean Q_V range: [{sweep_res['mfr_map'].min():.3f}, {sweep_res['mfr_map'].max():.3f}]"
)

# %% [markdown]
# ## 4. Spontaneous `LZc` vs. Evoked Casali `PCI` (and Comolatti `PCIst` Diagnostic)
#
# As a demo-scale silencing proxy (in place of the paper's `ane=0, ani=0.6` on 3-node patches in Sec. 2.1.4 / Table 2), each local silencing condition raises `gK` from `2.5` to `3.8` across a target region and its `3` closest Euclidean neighbors (`k=3`, 4 nodes). Following Sec. 2.1.4, when a silenced patch would overlap the stimulated node, that node is replaced by the next closest non-isolated, non-stimulated neighbor. Using **matched seeds** (`seed = 100 + trial`, `4` trials per condition) and **excluding nodes #37, #75, and the silenced patch**, we evaluate:
# - **Spontaneous `LZc`**: exact C++ Kaspar–Schuster LZ76 (`tvb.analyzers.complexity.compute_lzc(..., binarize="hilbert")`) and the authors' shuffle-normalized multivariate LZW (`cpr`).
# - **Evoked Casali (2013) `PCI`**: 2D column-major LZ76 on the thresholded matched-seed causal difference `|Q_V(evoked) - Q_V(baseline)| > 0.015` (at lower `nsig = 1e-7` to separate evoked propagation from spontaneous noise).
# - **Comolatti (2019) `PCIst` diagnostic**: computed via `tvb.analyzers.complexity.compute_pcist` alongside retained SVD+SNR component count `n_comp`, illustrating why raw `PCIst` can invert on near-deterministic `LarterBreakspear` oscillations.

# %%
study = g24.run_local_manipulation_study(data, n_trials=4, gk_manip=3.8, k_patch=3, stim_amp=8.0)
print(
    f"Spontaneous LZc (LZ76): Control={study['lzc_vals'][0]:.3f}±{study['lzc_stds'][0]:.3f} | "
    f"Silenced mean={study['lzc_vals'][1:].mean():.3f}"
)
print(
    f"Spontaneous cpr (shuf-norm): Control={study['cpr_vals'][0]:.3f} | "
    f"Silenced mean={study['cpr_vals'][1:].mean():.3f}"
)
print(
    f"Evoked Casali PCI: Control={study['pci_mat'][:, 0].mean():.3f} (p1={study['p1_mat'][:, 0].mean():.3f}) | "
    f"Silenced mean={study['pci_mat'][:, 1:].mean():.3f} (p1={study['p1_mat'][:, 1:].mean():.3f})"
)
print(
    f"Diagnostic Comolatti PCIst: Control={study['pcist_mat'][:, 0].mean():.1f} "
    f"(n_comp={study['ncomp_mat'][:, 0].mean():.1f}) | "
    f"Silenced mean={study['pcist_mat'][:, 1:].mean():.1f} (n_comp={study['ncomp_mat'][:, 1:].mean():.1f})"
)

fig = g24.plot_main_figure(sweep_res, study)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figures
#
# The top row shows the authors' original `LZc` and `PCI` plots from [`gianlucagag/TVB-LB_complexity/figures.ipynb`](https://github.com/gianlucagag/TVB-LB_complexity) (Gaglioti et al., 2024, *Applied Sciences* 14(2):890, CC-BY 4.0) directly above our TVB `LarterBreakspear` + RTX 4090 Vulkan reproduction.

# %%
fig_comp = g24.plot_paired_comparison(repro_fig=fig)
plt.show()

# %% [markdown]
# ## 6. Key Takeaways
# - **Working-point sensitivity (`Panel A`)**: The baseline `Control` conductance `gK = 2.5` sits adjacent to a sharp dynamical transition around `gK ≈ 2.95`. Raising `gK` to `3.8` in a 4-node patch locally suppresses activity without driving the whole network quiescent.
# - **Evoked metric comparison (`PCI` vs. `PCIst`, inverted vs. Fig. 3)**: Even after excluding isolated nodes, sparing overlapping stimulated nodes during silencing (Sec. 2.1.4), and using `nsig = 1e-7`, `diff_thr = 0.015`, the primary continuous `Q_V`-proxy evoked Casali `PCI` **inverts** relative to Gaglioti et al. (2024) Fig. 3 (`PCI ∈ [0.25, 0.57]`, all 20 manipulations decrease `PCI`): here `Control = 0.854 (p1 = 0.572) < Silenced mean = 0.873 (p1 = 0.604)`, with `5/6` silenced conditions above `Control` (`~1.01–1.05×`; only `Sil rPMCM` falls below at `~0.97×`; `r = -0.06`). By contrast, spontaneous `LZc` decreases modestly (`0.841 → 0.833`), while the secondary diagnostic debiased Decision-3 `compute_pcist` drops from inflated pre-fix values (`336.7 → 322.1`) to near-floor levels (`Control = 2.1` vs. `Silenced mean = 2.2`, while the un-floored SVD+SNR helper reports `n_comp = 21.7 → 20.6`).
# - **Methodological disclosures**: This fast notebook uses the continuous sigmoid proxy `Q_V` (rather than spike-detected IFR), a `gK = 2.5 → 3.8` 4-node silencing proxy (rather than `ane = 0, ani = 0.6` on 3 nodes), `PulseTrain(tau = 10 ms, amp = 8.0)` (rather than `5 ms, amp = 1.0`), `dt = 0.2 ms`, `period = 2.0 ms`, `nsig = 1e-7`, `diff_thr = 0.015`, region-fastest `cpr` (`order="C"`, no `detrend`), and `4` matched-seed trials across `6` right-hemisphere sites, while faithfully excluding isolated nodes `#37` (`rCC`), `#75` (`lCC`), and silenced patch nodes from every complexity index.
