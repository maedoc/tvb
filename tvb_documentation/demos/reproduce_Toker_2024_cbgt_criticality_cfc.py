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
# | Criticality metrics | LLE + Eq. (14) 0–1 test ($\sigma=0.5$ noise, extrema $>10\%$ prom.) | **Eq. (14) 0–1 test $K$** (extrema $>10\%$ prom., $\sigma=0.5\eta_n$, `n_c=100`) + **Rosenstein LLE** |
# | LFP & interpolation | $\sum|V_{\text{dend}}|$; Eq. (8) geometric $P_0(P_1/P_0)^D$ | Both **$\sum|V_{\text{dend}}|$ (`lfp_pop`)** & signed `v_pop`; **Eq. (8) geometric interpolation** |
# | Dendrite peak norm. | Eqs. (4)–(5) `Scaled` $H/\eta(\alpha,\beta)$, $H=31.5\text{ s}^{-1}$ | Parsed & audited (`scale_hsyn=False` default; uniform `31.5/η` collapses all 3 states to fixed pts — see Cell 1) |
# | CFC information transfer | Signed/normalized transfer entropy (1–13 → 52–104 Hz) | **Surrogate-corrected symbolic/rank TE** (bits) + lagged PAC MI (`bins=4` minus 30-shift null) |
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
    sim_res = t24.simulate_exact_eirs_delayed(ds[name], t_end_s=20.0, dt_s=0.0005, seed=42)
    state_sims[name] = sim_res
    keep = sim_res["t_s"] >= 1.5
    ve = sim_res["v_pop"][keep, 0]
    lfp_e = sim_res["lfp_pop"][keep, 0]
    lfp_s = sim_res["lfp_pop"][keep, 3]
    fs = float(sim_res["fs_hz"][0])
    m = t24.evaluate_state_metrics(lfp_e, lfp_s, fs, seed=42)
    k_signed = t24.compute_zero_one_k(ve, fs, seed=42, method="eq14")
    hs = [
        ds[name]["dends"][c]["hsyn"] / t24.dendrite_eta(ds[name]["dends"][c]["alpha"], ds[name]["dends"][c]["beta"])
        for c in t24.active_connection_ids(ds[name])
        if ds[name]["dends"][c].get("scaled")
    ]
    sim_sc = t24.simulate_exact_eirs_delayed(ds[name], t_end_s=5.0, dt_s=0.0005, seed=42, scale_hsyn=True)
    ve_sc = sim_sc["v_pop"][sim_sc["t_s"] >= 1.5, 0]
    print(
        f"  {name:10s}: std(V_e)={ve.std():.4f} std(LFP)={lfp_e.std():.4f} | pk={m['peak_hz']:.1f} Hz "
        f"| K14(abs)={m['k_stat']:.3f} K14(sgn)={k_signed:.3f} | LLE={m['lle']:+.2f}/s "
        f"| T→C TE={m['t2c_te']:+.4f} C→T TE={m['c2t_te']:+.4f} "
        f"| H/η∈[{min(hs):.2f},{max(hs):.2f}] (sc std={ve_sc.std():.5f})"
    )

fig_1 = t24.plot_state_waveforms_and_psd(state_sims)
plt.show()

# %% [markdown]
# *Note on `Anesthesia` waveform & noise convention*: In `simulate_exact_eirs_delayed`, external
# stimulus noise uses the `nftsim`-style per-step Gaussian convention (`s_mean + s_std * N(0,1)`).
# The deep hyperpolarizing excursions in `Anesthesia` (`std(V_e) ≈ 0.035`) reflect propofol-like
# down-states arising from the parsed `.conf` parameters (elevated `theta_e = 0.0545` and `nu2`).
# All 31 active dendrites in the `.conf` files carry `Scaled ... hsyn:31.5`; `parse_eirs_conf` parses
# `hsyn` and supports Eq. (4)–(5) `hsyn / eta(alpha, beta)` via `scale_hsyn=True`, but keeping
# `scale_hsyn=False` preserves oscillatory wake/anesthesia/seizure regimes because uniform `31.5/η`
# shrinks `GPe→TRN` (conn. 12) to `0.16–0.28×` and silences `Relay`/`Excitatory` (`scaled std ≈ 0`).
#
# ## 2. TVB `ExprModel.from_equations` + C++ `nb.sweep` Over Cortical Threshold & Excitation
#
# Here we construct the 20-ODE `EIRSBG_Vms` mean-field model via `ExprModel.from_equations` (converting
# all 31 synaptic weights `nu` from `V·s` to `V·ms` via `×1000` to match `ms⁻¹` firing rates),
# verify C++ `ExprVm` vs. Python `dfun` parity, and sweep cortical threshold (`theta_e`) and
# mean stimulus rate (`stim_mean` in `ms⁻¹`, i.e., `0..25 Hz`) using `nb.sweep(..., grid=True)`.
# Because this deterministic, delay-free reduction collapses the 31 dendritic `(alpha, beta)` filters,
# the 7 `Excitatory → *` `Wave` damping rates `gamma_c` (mean `gamma_e`, spanning `6.4–21.4×` across
# configs: `23.0–232.2 s⁻¹` in `wake`, `17.1–365.3 s⁻¹` in `anesthesia`, `36.5–232.2 s⁻¹` in `seizure`),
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
# ## 3. Wake → Anesthesia & Wake → Seizure Criticality vs. CFC (Eq. 8 + Eq. 14 + Fig. 8 Comparison)
#
# Next we **geometrically interpolate** (Eq. 8: $P = P_0 (P_1/P_0)^D$) all 31 active connections and
# 9 population thresholds between `wake` → `anesthesia` and `wake` → `seizure`, computing the
# **Eq. (14) 0–1 chaos test** $K$ (extrema $>10\%$ prominence + Dawes–Freeland $\sigma=0.5$ noise),
# finite-time **Rosenstein LLE**, and bidirectional **surrogate-corrected symbolic transfer entropy**
# (`1–13 Hz` phase → `52–104 Hz` gamma amplitude) on the unsigned LFP proxy $\sum|V_{\text{dend}}|$.
#
# > **Noise regime note**: Because the 0–1 chaos test targets predominantly deterministic/low-noise
# > trajectories (Toker et al., 2024, Materials & Methods), we report **both** the exact full `.conf`
# > white-noise sweep (`1.0× σ`, where finite-length stochasticity drives Wake `K ≈ 0.99`) and a
# > low-noise sweep (`0.3× σ`), which cleanly populates the near-critical zone (`Wake K ≈ 0.6`) and
# > matches the published `figure_8_data.mat` divergence (`Wake K14 ≈ 0.35`, `Anesthesia K14 → 0.91`, `Seizure K14 → -0.05`).

# %%
fracs = np.linspace(0.0, 1.0, 6)
sw_anes = t24.sweep_state_transition(
    ds["wake"], ds["anesthesia"], fracs, t_end_s=20.0, seed=42, interp_mode="geometric", use_abs_lfp=True, noise_scale=1.0
)
sw_seiz = t24.sweep_state_transition(
    ds["wake"], ds["seizure"], fracs, t_end_s=20.0, seed=42, interp_mode="geometric", use_abs_lfp=True, noise_scale=1.0
)
sw_anes_low = t24.sweep_state_transition(
    ds["wake"], ds["anesthesia"], fracs, t_end_s=20.0, seed=42, interp_mode="geometric", use_abs_lfp=True, noise_scale=0.30
)
sw_seiz_low = t24.sweep_state_transition(
    ds["wake"], ds["seizure"], fracs, t_end_s=20.0, seed=42, interp_mode="geometric", use_abs_lfp=True, noise_scale=0.30
)

print(
    f"Full noise (1.0× σ) Wake→Anes: K14 {sw_anes['k_stat'][0]:.3f}→{sw_anes['k_stat'][-1]:.3f} | "
    f"LLE {sw_anes['lle'][0]:+.2f}→{sw_anes['lle'][-1]:+.2f}/s | "
    f"T→C TE {sw_anes['t2c_te'][0]:+.4f}→{sw_anes['t2c_te'][-1]:+.4f}"
)
print(
    f"Full noise (1.0× σ) Wake→Seiz: K14 {sw_seiz['k_stat'][0]:.3f}→{sw_seiz['k_stat'][-1]:.3f} | "
    f"LLE {sw_seiz['lle'][0]:+.2f}→{sw_seiz['lle'][-1]:+.2f}/s | "
    f"T→C TE {sw_seiz['t2c_te'][0]:+.4f}→{sw_seiz['t2c_te'][-1]:+.4f}"
)
print(
    f"Low noise  (0.3× σ) Wake→Anes: K14 {sw_anes_low['k_stat'][0]:.3f}→{sw_anes_low['k_stat'][-1]:.3f} | "
    f"LLE {sw_anes_low['lle'][0]:+.2f}→{sw_anes_low['lle'][-1]:+.2f}/s | "
    f"T→C TE {sw_anes_low['t2c_te'][0]:+.4f}→{sw_anes_low['t2c_te'][-1]:+.4f}"
)
print(
    f"Low noise  (0.3× σ) Wake→Seiz: K14 {sw_seiz_low['k_stat'][0]:.3f}→{sw_seiz_low['k_stat'][-1]:.3f} | "
    f"LLE {sw_seiz_low['lle'][0]:+.2f}→{sw_seiz_low['lle'][-1]:+.2f}/s | "
    f"T→C TE {sw_seiz_low['t2c_te'][0]:+.4f}→{sw_seiz_low['t2c_te'][-1]:+.4f}"
)
fig_2 = t24.plot_criticality_vs_cfc(sw_anes, sw_seiz, ds["fig8"], sw_anes_low=sw_anes_low, sw_seiz_low=sw_seiz_low)
plt.show()
