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
# # Reproducing Toker et al. (2024): Criticality & Cross-Frequency Coupling in the 9-Population CBGT (`EIRS-BG`) Model
#
# **Citation**: Toker, D., Müller, E. J., Miyamoto, H., Riga, M. S., Lladó-Pelfort, L., Yamakawa, K.,
# Artigas, F., Shine, J. M., Hudson, A. E., Pouratian, N., & Monti, M. M. (2024).
# *Criticality supports cross-frequency cortical-thalamic information transfer during conscious states*.
# **eLife**, 13, e86547. DOI: [10.7554/eLife.86547](https://doi.org/10.7554/eLife.86547).
# **License**: Paper `CC0` (Public Domain); data/config archive Figshare [`24777081`](https://doi.org/10.6084/m9.figshare.24777081).
#
# ## Mathematical Formulation (9-Population `EIRS-BG`)
# The model couples 9 cortical, thalamic, and basal-ganglia populations —
# `Excitatory (e)`, `Inhibitory (i)`, `TRN (r)`, `Relay (s)`, `D1`, `D2`, `GPi`, `GPe`, and `STN` —
# via second-order dendritic filters and sigmoidal firing rates:
#
# $$Q_a(V_a) = \frac{Q_a^{\max}}{1 + \exp\!\bigl(-(V_a - \theta_a)/\sigma_a\bigr)}, \qquad
# \ddot{V}_c = \alpha_c \beta_c \bigl(\nu_c \phi_c(t - \tau_c) - V_c\bigr) - (\alpha_c + \beta_c)\dot{V}_c.$$
#
# Cortical excitatory projections propagate via damped wave equations $(\gamma_c^{-1}\partial_t + 1)^2 \phi_c = Q_e(t - \tau_c)$.
#
# ## Paper vs. Demo Scope
# | Aspect | Toker et al. (2024) | This Demo |
# |---|---|---|
# | Brain states & parameters | 3 `.conf` files (`wake`, `anesthesia`, `seizure`) | **Exact parsed `.conf` files** from Figshare `24777081` |
# | TVB model | `nftsim` C++ neural field (`Nodes=1`) | **20-ODE `EIRSBG` via `ExprModel.from_equations`** + `nb.sweep` + exact 31-dendrite delayed check |
# | Criticality metrics | LLE + modified 0–1 chaos test $K$-statistic | 0–1 chaos test $K$ (10 s window, 80 Hz downsampling; shorter than long `nftsim` runs) |
# | CFC information transfer | Signed/normalized transfer entropy (1–13 → 52–104 Hz) | Surrogate-corrected lagged MI (`bins=4` minus 30-shift null, nats; separate scale from Ref. Fig. 8) |
# | Reference benchmark | Published Fig. 8 sweeps (51 steps each) | Direct comparison against downloaded `figure_8_data.mat` |

# %% [markdown]
# ## 1. Load Real Figshare `24777081` Configs & Inspect 3 Brain States
#
# We download the three plain-text `.conf` parameter files (`wake`, `anesthesia`, `seizure`)
# and `figure_8_data.mat` from Figshare `24777081`, then simulate all three states with the
# exact 31-dendrite delayed `EIRS-BG` equations.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import spectral
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from paper_reproductions import data_utils, toker2024 as t24

ds = t24.load_toker2024_dataset(synthetic=False)
print(f"Data source: {ds['source']}")
print(f"Active connections (wake): {len(t24.active_connection_ids(ds['wake']))}")
print(f"figure_8_data keys: {sorted(ds['fig8'].keys())}")

state_sims = {}
for name in ("wake", "anesthesia", "seizure"):
    sim_res = t24.simulate_exact_eirs_delayed(ds[name], t_end_s=10.0, dt_s=0.0005, seed=42)
    state_sims[name] = sim_res
    ve = sim_res["v_pop"][sim_res["t_s"] >= 1.5, 0]
    vs = sim_res["v_pop"][sim_res["t_s"] >= 1.5, 3]
    m = t24.evaluate_state_metrics(ve, vs, float(sim_res["fs_hz"][0]), seed=42)
    print(
        f"  {name:10s}: std(V_e)={ve.std():.4f} | peak={m['peak_hz']:.1f} Hz "
        f"| K={m['k_stat']:.3f} | T→C ΔMI={m['t2c_cfc']:+.4f} | SpecEnt={m['spec_ent']:.3f}"
    )

fig_1 = t24.plot_state_waveforms_and_psd(state_sims)
plt.show()

# %% [markdown]
# *Note on `Anesthesia` waveform & noise convention*: In `simulate_exact_eirs_delayed`, external
# stimulus noise uses the `nftsim`-style per-step Gaussian convention (`s_mean + s_std * N(0,1)`).
# The deep hyperpolarizing excursions in `Anesthesia` (`std(V_e) ≈ 0.030`) reflect propofol-like
# down-states arising from the parsed `.conf` parameters (elevated `theta_e = 0.0545` and `nu2`).
#
# ## 2. TVB `ExprModel.from_equations` + C++ `nb.sweep` Over Cortical Threshold & Excitation
#
# Here we construct the 20-ODE `EIRSBG_Vms` mean-field model via `ExprModel.from_equations` (converting
# all 31 synaptic weights `nu` from `V·s` to `V·ms` via `×1000` to match `ms⁻¹` firing rates),
# verify C++ `ExprVm` vs. Python `dfun` parity, and sweep cortical threshold (`theta_e`) and
# mean stimulus rate (`stim_mean` in `ms⁻¹`, i.e., `0..25 Hz`) using `nb.sweep(..., grid=True)`.
# Because this deterministic, delay-free reduction collapses the 31 dendritic `(alpha, beta)` filters,
# axonal delays `tau`, and stochastic `s_std` drive, it maps the **steady-state excitability manifold**,
# while Sections 1 & 3 integrate the full 31-dendrite delayed stochastic system.

# %%
eirs_model = t24.build_eirs_bg_expr_model(ds["wake"])
x0_eirs = np.zeros((20, 1, 1), dtype=np.float64)
parity_err = data_utils.verify_exprvm_parity(eirs_model, x0_eirs, np.zeros((1, 1, 1)))
print(f"EIRSBG ExprVm parity (20 ODEs, C++ vs Python dfun): max|diff| = {parity_err:.2e}")

col_sn = Subnetwork(
    name="cbgt",
    model=eirs_model,
    scheme=integrators.HeunDeterministic(dt=0.25),
    nnodes=1,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
col_sn.projections = []
cbgt_nets = NetworkSet(subnets=[col_sn]).configure()

theta_grid = np.linspace(0.022, 0.055, 8)
stim_grid = np.linspace(0.0, 0.025, 6)
sw_cpp = nb.sweep(
    cbgt_nets,
    simulation_length=2000.0,
    burn_in_ms=1000.0,
    monitor="tavg",
    monitor_period_ms=2.0,
    grid=True,
    initial_states=[x0_eirs.astype(np.float32)],
    device="cpu",
    **{"cbgt.theta_e": theta_grid, "cbgt.stim_mean": stim_grid},
)
tr_cpp = np.asarray(sw_cpp.tavg["cbgt"], dtype=np.float64)
print(f"TVB C++ nb.sweep (48 runs) elapsed: {sw_cpp.elapsed:.2f} s | traces shape: {tr_cpp.shape}")
print(f"  V_e mean range across (theta_e, stim_mean): [{tr_cpp[:, :, 0].mean(axis=1).min():.5f}, {tr_cpp[:, :, 0].mean(axis=1).max():.5f}]")

# %% [markdown]
# ## 3. Wake → Anesthesia & Wake → Seizure Criticality vs. CFC (Fig. 8 Comparison)
#
# Next we linearly interpolate all 31 active connections and 9 population thresholds between
# `wake` → `anesthesia` and `wake` → `seizure`, computing the modified 0–1 chaos test $K$-statistic
# and bidirectional lagged cross-frequency MI (1–13 Hz → 52–104 Hz), plotted directly alongside
# Toker et al.'s published `figure_8_data.mat` reference curves.

# %%
fracs = np.linspace(0.0, 1.0, 11)
sw_anes = t24.sweep_state_transition(ds["wake"], ds["anesthesia"], fracs, t_end_s=10.0, seed=42)
sw_seiz = t24.sweep_state_transition(ds["wake"], ds["seizure"], fracs, t_end_s=10.0, seed=42)

print(
    f"Wake→Anesthesia: K {sw_anes['k_stat'][0]:.3f}→{sw_anes['k_stat'][-1]:.3f} | "
    f"T→C ΔMI {sw_anes['t2c_cfc'][0]:+.4f}→{sw_anes['t2c_cfc'][-1]:+.4f}"
)
print(
    f"Wake→Seizure   : K {sw_seiz['k_stat'][0]:.3f}→{sw_seiz['k_stat'][-1]:.3f} | "
    f"T→C ΔMI {sw_seiz['t2c_cfc'][0]:+.4f}→{sw_seiz['t2c_cfc'][-1]:+.4f}"
)
fig_2 = t24.plot_criticality_vs_cfc(sw_anes, sw_seiz, ds["fig8"])
plt.show()
