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
# - **Propofol (GABA$_A$ agonist)**: prolonged inhibitory synaptic decay $\tau_i = 5.0 \to 7.0\text{ ms}$ (with $b_e = 30\text{ pA}$, matching paper Figs. 4b/5b/6a).
# - **Ketamine (NMDA antagonist)**: shortened excitatory synaptic decay $\tau_e = 5.0 \to 3.75\text{ ms}$ (with $b_e = 30\text{ pA}$, matching paper Figs. 4b/5b/6a).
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
# | Molecular states | Wake, NREM ($b_e=120$), propofol ($\tau_i=7.0, b_e=30$), ketamine ($\tau_e=3.75, b_e=30$) | Exact same parameters (Figs. 4b/5b/6a) |
# | Phase diagrams | Fine 2D grids (`b_thresh_tau_i.npy`, `b_thresh_tau_e.npy`) | C++ `nb.sweep` grids overlaid with Zenodo precomputed $b_{\mathrm{crit}}$ curves |
# | Perturbational complexity | PCI (`pci_v2.py`, 40 trials, `StimuliRegion`) | Trial-averaged evoked response (`n=24`, `amp=0.0015 kHz/ms`, `width=40 ms`, PFP- & truncation-checked, plus matched `amp=0` sham control) + null-calibrated `complexity.compute_pcist` & `compute_lzc` |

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
    scheme=integrators.HeunStochastic(
        dt=0.25, noise=integrators.noise.Additive(nsig=nsig_ou, noise_seed=42)
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=5.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "E", "E", weights=w_norm, lengths=lengths_mm, cv=4.0, coupling=Linear(a=np.array([0.3])))
]
sim_wake = Simulator(nets=NetworkSet(subnets=[ctx_sn]).configure(), simulation_length=7200.0, backend="cpp").configure()
sim_wake.run(initial_conditions=[s25.default_initial_conditions(n_nodes)])
t_w, y_w = sim_wake.local_results["ctx"][0]
e_wake_hz = np.asarray(y_w[t_w >= 2200.0, 0, :, 0], dtype=np.float64) * 1e3
print(f"Explicit wake run backend: {sim_wake.backend} | shape: {e_wake_hz.shape} | mean rate: {e_wake_hz.mean():.2f} Hz")

# Run all 4 molecular conditions (2.2 s burn-in clears the ~1.5 s W_e=100 pA startup silence)
state_results = {}
for idx, name in enumerate(s25.STATE_ORDER):
    sr = s25.simulate_molecular_state(
        w_norm, w_raw, lengths_mm, s25.STATE_CONFIGS[name],
        sim_ms=7200.0, burn_in_ms=2200.0, dt_ms=0.25, monitor_period_ms=5.0, seed=42 + idx,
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
    w_norm, lengths_mm, b_grid, tau_i_grid, sweep_param="tau_i", sim_ms=4200.0, burn_in_ms=2200.0, seed=42
)
sweep_e = s25.run_bifurcation_sweep(
    w_norm, lengths_mm, b_grid, tau_e_grid, sweep_param="tau_e", sim_ms=4200.0, burn_in_ms=2200.0, seed=42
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
# Finally, we deliver a continuous focal excitatory pulse (`mosaic.pulse_stim`, `amp=0.0015 kHz/ms`,
# `width=40 ms`, preserving the full 68-node delay ring buffer with randomized `W_e` IC and
# `pre_ms_k = 2400 + 36*(k%8)` ms staggered on exact multiples of `monitor_period_ms=4.0 ms` with
# `sim_len` padded by `+4.0 ms`) to four cortical nodes across `n=24` trials, alongside a matched
# zero-stimulus sham control (`stim_amp=0.0`). We measure evoked complexity with null-calibrated
# `tvb.analyzers.complexity.compute_pcist` (which collapses spontaneous/sham noise to `0.00`) and
# `compute_lzc`, together with mean Welch PSDs (`spectral.compute_welch_psd`) and SC–FC coupling.

# %%
pci_results = s25.run_pci_protocol(
    w_norm, lengths_mm, stim_nodes=[2, 3, 36, 37],
    stim_amp_khz_per_ms=0.0015, pulse_width_ms=40.0, n_seeds=24, seed=42,
)
sham_results = s25.run_pci_protocol(
    w_norm, lengths_mm, stim_nodes=[2, 3, 36, 37],
    stim_amp_khz_per_ms=0.0, pulse_width_ms=40.0, n_seeds=24, seed=42,
)
print("Evoked (amp=0.0015 kHz/ms, width=40 ms, n=24):")
for name in s25.STATE_ORDER:
    pr = pci_results[name]
    print(
        f"  {name:9s} | n={pr['n_valid']:2d} (pfp={pr['n_pfp']}, trunc={pr['n_trunc']}) | "
        f"base_RMS={pr['base_rms']:.3f} | resp_RMS={pr['resp_rms']:.3f} "
        f"| PCI-st={pr['pci_st']:6.2f} | evoked LZC={pr['evoked_lzc']:.3f}"
    )
print("Sham control (amp=0.0, n=24):")
for name in s25.STATE_ORDER:
    sr = sham_results[name]
    print(
        f"  {name:9s} | n={sr['n_valid']:2d} (pfp={sr['n_pfp']}, trunc={sr['n_trunc']}) | "
        f"base_RMS={sr['base_rms']:.3f} | resp_RMS={sr['resp_rms']:.3f} "
        f"| PCI-st={sr['pci_st']:6.2f} | evoked LZC={sr['evoked_lzc']:.3f}"
    )
assert sham_results["wake"]["pci_st"] < pci_results["wake"]["pci_st"], "Wake evoked PCI-st must exceed sham."
assert all(pci_results[k]["n_trunc"] == 0 and sham_results[k]["n_trunc"] == 0 for k in s25.STATE_ORDER)

fig_summary = s25.plot_sc_fc_and_pci(state_results, pci_results, sham_results=sham_results)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - Stock `models.ZerlautAdaptationSecondOrder` (with `a_e = a_i = 0.0 nS` matching Zenodo `parameter_M_Berlin_new.py`)
#   reproduces the central finding of Sacha et al. (2025) on `QL_20120814`: matching Figs. 4b/5b/6a (`b_e = 30 pA` for both
#   Propofol `τ_i = 7.0 ms` and Ketamine `τ_e = 3.75 ms`, `b_e = 120 pA` for NREM), all three molecular shifts drive steady AI
#   wakefulness (`CV = 0.01`, `LZC = 0.71`) into slow-wave UP–DOWN dynamics (`CV = 0.81–1.50`, `LZC = 0.15–0.34`).
#   (In `QL_20120814`, low-degree nodes `30` `middletemporal_L` and `64` `temporalpole_L` form faint dark raster bands.)
# - Using `burn_in_ms = 2200.0` (`sim_ms = 4200.0`, `2.0 s` post-burn-in window) in both bifurcation sweeps removes the
#   `W_e = 100 pA` startup-silence artifact (previously inflating `CV` to `3.26` at `τ_e = 3.6 ms, b_e = 0`). High-CV bands
#   at `τ_e = 3.6 ms, b_e ≥ 20` reflect near-silent DOWN-state trapping (`mean ≈ 0.01 Hz`) and `τ_i ≥ 6.8 ms` cycles exceeding `2.0 s`.
# - **Disclosed Fig. 5b / Fig. 6a demo-scale caveats**: Single-seed `5 s` raw firing-rate FC (no Balloon-Windkessel BOLD)
#   yields `SC–FC` ordering `ketamine (+0.587) > nrem (+0.524) > propofol (+0.374) > wake (+0.318)`, differing from paper
#   Fig. 5b BOLD FC (`Propofol & NREM >> Wake ~ Ketamine`). In the `n=24` `PCI-st` protocol (`amp=0.0015 kHz/ms`,
#   `width=40 ms`, `trunc=0` on all conditions, PFP counts separated from truncation), **null-calibrated `compute_pcist`
#   collapses the matched `amp=0.0` sham control to `0.00` in every state**. Under real stimulation, **Wake** shows a clear
#   evoked deflection above baseline (`resp_RMS = 0.190` vs `base_RMS = 0.094`, `2.0×`) yielding `PCI-st = 8.19` (`>> sham 0.00`),
#   while **Propofol** collapses to `2.05` and **NREM** (`pfp=1`) and **Ketamine** collapse to `0.00` (exact values printed above).
