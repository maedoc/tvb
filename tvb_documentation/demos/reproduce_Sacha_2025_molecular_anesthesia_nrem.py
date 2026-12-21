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
# # Reproducing Sacha et al. (2025): Molecular Mechanisms of Anesthesia & NREM Sleep in TVB
#
# **Citation**: Sacha, M., Tesler, F., Cofre, R., & Destexhe, A. (2025).
# *A computational approach to evaluate how molecular mechanisms impact large-scale brain activity.*
# **Nature Computational Science**, 5(5):405–417.
# DOI: [10.1038/s43588-025-00796-8](https://doi.org/10.1038/s43588-025-00796-8) (CC-BY 4.0).
# **Data/Code Archive**: [Zenodo 15035287](https://doi.org/10.5281/zenodo.15035287) (CC-BY 4.0, 9.15 MB).
#
# ## Mathematical Formulation
# Each cortical node uses TVB's stock second-order conductance-based AdEx mean-field model
# (`models.ZerlautAdaptationSecondOrder`), tracking excitatory/inhibitory population firing rates
# $(E, I)$ (in kHz), second-order covariances $(C_{ee}, C_{ei}, C_{ii})$, spike-frequency adaptation
# $(W_e, W_i)$ (in pA), and an Ornstein–Uhlenbeck drive:
#
# $$T \frac{dE}{dt} = \mathcal{F}_e(E, I, C, W_e) - E, \qquad \tau_{w,e}\frac{dW_e}{dt} = -W_e + \tau_{w,e}\,b_e\,E,$$
#
# where three distinct **molecular parameters** push the network from asynchronous-irregular (AI)
# wakefulness into synchronized UP–DOWN slow-wave oscillations:
# - **NREM sleep (low ACh)**: elevated spike-frequency adaptation $b_e = 5 \to 120\text{ pA}$.
# - **Propofol (GABA$_A$ agonist)**: prolonged inhibitory synaptic decay $\tau_i = 5.0 \to 7.5\text{ ms}$ (with $b_e = 40\text{ pA}$, within `parameter_M_Berlin_new.py` background range).
# - **Ketamine (NMDA antagonist)**: shortened excitatory synaptic decay $\tau_e = 5.0 \to 3.75\text{ ms}$ (at $b_e = 5\text{ pA}$).
#
# **TVB Unit Conversions**: Rates are in kHz (`E * 1e3` gives Hz), time constants and `dt` are in ms,
# tract lengths are in mm with conduction velocity `cv = 4.0` m/s (= mm/ms), and `QL_20120814`
# structural weights are column-normalized ($W_{ij} / \sum_i W_{ij}$) matching `nuu_tools_simulation_human.py`.
#
# ## Paper vs. Demo Scope
# | Aspect | Sacha et al. (2025) | This Demo |
# |---|---|---|
# | Single-cell → mean-field fit | Brian2/NEST AdEx spiking networks | Pre-fitted `P_e`, `P_i` coefficients from `parameter_M_Berlin_new.py` |
# | Connectome | 68-region `QL_20120814` (Zenodo `15035287`) | Exact same 68-region `QL_20120814` connectome |
# | Molecular states | Wake, NREM ($b_e$), propofol ($\tau_i$), ketamine ($\tau_e$, 3.75 ms w/ adjusted drive) | Wake, NREM ($b_e=120$), propofol ($\tau_i=7.5, b_e=40$), ketamine ($\tau_e=3.75, b_e=5$) |
# | Phase diagrams | Fine 2D grids (`b_thresh_tau_i.npy`, `b_thresh_tau_e.npy`) | C++ `nb.sweep` grids overlaid with Zenodo precomputed $b_{\mathrm{crit}}$ curves |
# | Perturbational complexity | PCI (`pci_v2.py`, 40 trials, `StimuliRegion`) | Paired stim-minus-sham (matched OU noise stream) + `complexity.compute_pcist` & `compute_lzc` (2 seeds/state) |

# %% [markdown]
# ## 1. Load the Zenodo `QL_20120814` Connectome & Precomputed Bifurcation Curves
#
# We download the 9.15 MB CC-BY 4.0 Zenodo archive into the external cache and extract the
# 68-region Desikan–Killiany connectome plus the paper's precomputed `b_crit` threshold arrays.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import complexity, fcd, spectral
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import sacha2025 as s25

data = s25.load_sacha2025_data()
w_norm = data["weights"]
w_raw = data["weights_raw"]
lengths_mm = data["lengths_mm"]
precalc = data["precalc"]
n_nodes = w_norm.shape[0]
print(
    f"Connectome: {n_nodes} regions (synthetic={data['is_synthetic']}) | "
    f"raw max={w_raw.max():.1f} | norm col sum={w_norm.sum(axis=0).mean():.3f} | "
    f"max tract={lengths_mm.max():.1f} mm"
)
print(
    f"Zenodo b_crit curves: tau_i [{precalc['tau_i_vals'].min():.1f}, {precalc['tau_i_vals'].max():.1f}] ms "
    f"| tau_e [{precalc['tau_e_vals'].min():.1f}, {precalc['tau_e_vals'].max():.1f}] ms"
)

# %% [markdown]
# ## 2. Explicit `ZerlautAdaptationSecondOrder` Setup & Spontaneous State Dynamics (Fig. 3)
#
# We construct stock `models.ZerlautAdaptationSecondOrder` explicitly for the wakefulness
# reference state (`b_e=5 pA`, `tau_i=5 ms`, `tau_e=5 ms`) and compare it against NREM,
# propofol, and ketamine molecular regimes in C++ `mosaic`.

# %%
wake_model = models.ZerlautAdaptationSecondOrder(
    g_L=np.array([10.0]),
    E_L_e=np.array([-64.0]),
    E_L_i=np.array([-65.0]),
    C_m=np.array([200.0]),
    a_e=np.array([0.0]),
    a_i=np.array([0.0]),
    b_e=np.array([5.0]),
    b_i=np.array([0.0]),
    tau_w_e=np.array([500.0]),
    tau_w_i=np.array([1.0]),
    E_e=np.array([0.0]),
    E_i=np.array([-80.0]),
    Q_e=np.array([1.5]),
    Q_i=np.array([5.0]),
    tau_e=np.array([5.0]),
    tau_i=np.array([5.0]),
    N_tot=np.array([10000]),
    p_connect_e=np.array([0.05]),
    p_connect_i=np.array([0.05]),
    g=np.array([0.2]),
    T=np.array([20.0]),
    P_e=s25.P_E_DEFAULT.copy(),
    P_i=s25.P_I_DEFAULT.copy(),
    external_input_ex_ex=np.array([0.315e-3]),
    external_input_ex_in=np.array([0.0]),
    external_input_in_ex=np.array([0.315e-3]),
    external_input_in_in=np.array([0.0]),
    tau_OU=np.array([5.0]),
    weight_noise=np.array([1e-4]),
    K_ext_e=np.array([400]),
    K_ext_i=np.array([0]),
    variables_of_interest=("E",),
)
nsig_ou = np.zeros((8, n_nodes), dtype=np.float64)
nsig_ou[7, :] = 1.0
ctx_sn = Subnetwork(
    name="ctx",
    model=wake_model,
    scheme=integrators.EulerStochastic(
        dt=0.25, noise=integrators.noise.Additive(nsig=nsig_ou, noise_seed=42)
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=5.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "E", "E", weights=w_norm, lengths=lengths_mm, cv=4.0, coupling=Linear(a=np.array([0.3])))
]
sim_wake = Simulator(nets=NetworkSet(subnets=[ctx_sn]).configure(), simulation_length=6000.0, backend="cpp").configure()
sim_wake.run(initial_conditions=[s25.default_initial_conditions(n_nodes)])
t_w, y_w = sim_wake.local_results["ctx"][0]
e_wake_hz = np.asarray(y_w[t_w >= 1000.0, 0, :, 0], dtype=np.float64) * 1e3
print(f"Explicit wake run backend: {sim_wake.backend} | shape: {e_wake_hz.shape} | mean rate: {e_wake_hz.mean():.2f} Hz")

# Run all 4 molecular conditions with matched seed & duration (reuse explicit wake trace for reporting)
state_results = {}
for idx, name in enumerate(s25.STATE_ORDER):
    sr = s25.simulate_molecular_state(
        w_norm, w_raw, lengths_mm, s25.STATE_CONFIGS[name],
        sim_ms=6000.0, burn_in_ms=1000.0, dt_ms=0.25, monitor_period_ms=5.0, seed=42 + idx,
    )
    state_results[name] = sr
    print(
        f"  {name:9s} | mean={sr['mean_rate']:5.2f} Hz | CV={sr['slow_wave_cv']:4.2f} "
        f"| SC-FC r={sr['sc_fc_r']:+.3f} | LZC={sr['lzc_mean']:.3f}"
    )
print(
    f"  (max |explicit - helper| wake rate diff = "
    f"{float(np.max(np.abs(e_wake_hz - state_results['wake']['e_hz']))):.2e} Hz)"
)

fig_states = s25.plot_state_dynamics(state_results)
plt.show()

# %% [markdown]
# ## 3. AI → UP–DOWN Bifurcation Phase Diagrams (Fig. 4)
#
# We sweep adaptation strength $b_e$ against both GABA$_A$ decay $\tau_i$ (propofol axis)
# and excitatory decay $\tau_e$ (ketamine axis) using TVB's C++ `Simulator`, and
# overlay the paper's precomputed critical adaptation curves $b_{\mathrm{crit}}$ from Zenodo.

# %%
b_grid = np.linspace(0.0, 100.0, 6)
tau_i_grid = np.linspace(3.5, 7.5, 6)
tau_e_grid = np.linspace(3.6, 6.2, 6)

sweep_i = s25.run_bifurcation_sweep(
    w_norm, lengths_mm, b_grid, tau_i_grid, sweep_param="tau_i", sim_ms=2500.0, burn_in_ms=500.0, seed=42
)
sweep_e = s25.run_bifurcation_sweep(
    w_norm, lengths_mm, b_grid, tau_e_grid, sweep_param="tau_e", sim_ms=2500.0, burn_in_ms=500.0, seed=42
)
print(
    f"Sweep (b_e x tau_i): CV range [{sweep_i['slow_wave_cv'].min():.2f}, {sweep_i['slow_wave_cv'].max():.2f}] | "
    f"Sweep (b_e x tau_e): CV range [{sweep_e['slow_wave_cv'].min():.2f}, {sweep_e['slow_wave_cv'].max():.2f}]"
)
fig_bif = s25.plot_bifurcation_heatmaps(sweep_i, sweep_e, precalc)
plt.show()

# %% [markdown]
# ## 4. Structure–Function Coupling, PSD & Evoked PCI-st (Figs. 5–6)
#
# Finally, we deliver a focal excitatory pulse to four cortical nodes and measure the evoked
# whole-brain complexity with `tvb.analyzers.complexity.compute_pcist` across wake, NREM,
# propofol, and ketamine, alongside mean Welch PSDs (`spectral.compute_welch_psd`) and SC–FC coupling.

# %%
pci_results = s25.run_pci_protocol(w_norm, lengths_mm, stim_nodes=[2, 3, 36, 37], n_seeds=2, seed=42)
for name in s25.STATE_ORDER:
    pr = pci_results[name]
    print(
        f"  {name:9s} | base_RMS={pr['base_rms']:.4f} | resp_RMS={pr['resp_rms']:.4f} "
        f"| PCI-st={pr['pci_st']:6.2f} | evoked LZC={pr['evoked_lzc']:.3f}"
    )

fig_summary = s25.plot_sc_fc_and_pci(state_results, pci_results)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - Stock `models.ZerlautAdaptationSecondOrder` (with `a_e = a_i = 0.0 nS` matching Zenodo `parameter_M_Berlin_new.py`)
#   reproduces the central finding of Sacha et al. (2025) on `QL_20120814`: adaptation $b_e$, GABA$_A$ decay $\tau_i$,
#   and excitatory decay $\tau_e$ all drive the transition from steady AI wakefulness to slow-wave UP–DOWN dynamics.
#   (In `QL_20120814`, low-degree nodes `30` `middletemporal_L` and `64` `temporalpole_L` form faint dark raster bands.)
# - In the short `2.0 s` post-burn-in bifurcation sweeps, CV rises sharply near the precomputed $b_{\mathrm{crit}}$
#   boundary, but drops back down in the upper-right quadrant (`tau_i >= 6.8 ms, b_e >= 60 pA`) due to quiescent
#   DOWN-state trapping / cycle periods exceeding `2.0 s`.
# - Paired **stim-minus-sham** perturbation (matched OU noise stream) cleanly removes spontaneous slow-wave variance
#   from the pre-stimulus baseline. Note that in humans, anesthetic ketamine typically preserves *high* PCI (dissociated
#   dreaming) unlike propofol/NREM; in this minimal model, shortening `tau_e` alone still induces slow waves spontaneously
#   while preserving a larger paired evoked complexity than propofol, and a `+2 Hz` kick during NREM can phase-shift a
#   global UP wave relative to sham.
