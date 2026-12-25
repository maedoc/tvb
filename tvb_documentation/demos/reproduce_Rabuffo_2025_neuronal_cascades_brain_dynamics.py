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
# # Reproducing Rabuffo et al. (2025/2026): Biophysically Inspired Ion-Exchange Mean-Field Model
#
# **Citation**: Rabuffo, G., Bandyopadhyay, A., Calabrese, C., Gudibanda, K., Depannemaecker, D., Takarabe, L. M.,
# Chatterjee, S., Saggio, M. L., Desroches, M., Ivanov, A., Linne, M.-L., Bernard, C., Petkoski, S., & Jirsa, V. (2026).
# *Biophysically inspired mean-field model of neuronal populations driven by ion-exchange mechanisms*.
# **eLife**, 104249 (`PMC13626649`, CC-BY 4.0). DOI: [10.7554/eLife.104249](https://doi.org/10.7554/eLife.104249).
#
# ## Mathematical Formulation
# ### 1. Single Hodgkin–Huxley-Type Neuron with Ion Exchange (Eqs. 1–4)
# Each neuron couples fast electrical variables $(V, n)$ to slow ionic concentrations $(\Delta[K^+]_{\mathrm{int}}, [K^+]_g)$ across three compartments (intracellular, extracellular, external bath):
#
# $$\dot{V} = -\frac{1}{C_m}\big(I_{\mathrm{Cl}} + I_{\mathrm{Na}} + I_K + I_{\mathrm{pump}}\big), \qquad \dot{n} = \frac{n_\infty(V) - n}{\tau_n},$$
# $$\Delta\dot{[K^+]}_{\mathrm{int}} = -\frac{\gamma}{\omega_i}\big(I_K - 2 I_{\mathrm{pump}}\big), \qquad \dot{[K^+]}_g = \varepsilon\big([K^+]_{\mathrm{bath}} - [K^+]_{\mathrm{ext}}\big).$$
#
# ### 2. 5D Mean-Field Neural Mass Approximation (Eqs. 38 & 40)
# Approximating the cubic voltage nullcline by two parabolas $(R_-, c_-)$ and $(R_+, c_+)$ meeting at $V^\star$ and applying the Lorentzian ansatz yields the 5D mesoscopic model:
#
# $$\dot{r} = \frac{R_- \Delta}{\pi} + 2 R_\pm (\bar{V} - c_\pm) r - J r^2,$$
# $$\dot{\bar{V}} = -\frac{1}{C_m}\big(I_{\mathrm{Cl}} + I_{\mathrm{Na}} + I_K + I_{\mathrm{pump}}\big) - R_\pm\left(\frac{\pi}{R_-}\right)^2 r^2 + J r(E_{\mathrm{syn}} - \bar{V}) + \bar{\eta} + G \sum_Q W_{PQ} r_Q (E_{\mathrm{syn}} - \bar{V}),$$
# with $\dot{n}, \Delta\dot{[K^+]}_{\mathrm{int}}, \dot{[K^+]}_g$ evaluated at $(\bar{V}, n)$ as population-level collective variables.
#
# ## Paper vs. Demo Scope
# | Aspect | Rabuffo et al. (eLife 104249) | This Demo |
# |---|---|---|
# | Biophysical params (Table 1) | Exact $C_m, \tau_n, g_{\mathrm{Na/K/Cl}}, \rho, \gamma, \omega_i, \varepsilon$ | Exact Table 1 values (units are physiological `mM`; eLife Table 1 prints `mmol/m³` as a typo) |
# | Parabola coeffs $(R_\pm, c_\pm, V^\star)$ | `elife-104249-supp1.docx` (not in cached XML) | Fit directly from Table 1 cubic nullcline; curvatures scaled $\times 0.1$ ($R_-=0.039, R_+=-0.088$) with explicit `r2_scale=0.1` canceling the $10\times$ $(\pi/R_-)^2$ inflation |
# | Single-neuron / MF durations | Multi-second / minutes | 400–800 ms (fast demo runtime, preserves spiking/bursting & slow $K^+$ drift) |
# | Excitability $\bar{\eta}$ | Per-figure `supp1.docx` | $\bar{\eta} = -100$ so $K_{\mathrm{bath}}=5.5$ mM is quiescent and $15.5$ mM bursts |
# | 6-node network (Fig. 6) | Random weights, node D pathological, $G=0$ vs $100$ | Symmetric 6-node SC, node D at $15.5$ mM, $G=0$ vs $G=1.0$ in TVB `mosaic` C++ (`dt=0.02 ms`, `ic_V=-60 mV`) |
# | Switching at $V^\star$ | Hard piecewise | Smooth `tanh((V - V_star)/1.5)` for clean C++ `ExprVm` compilation |

# %% [markdown]
# ## 1. Table 1 Parameters, Single-Neuron Dynamics & Piecewise Quadratic Fit (Fig. 2)
#
# We inspect Table 1 parameters, simulate Eq. (1) across four $[K^+]_{\mathrm{bath}}$ concentrations (`5.5, 11.5, 15.5, 22.0 mM`) starting from bath-matched extracellular potassium ($y_0 = [-65\text{ mV},\, 0.05,\, 0.0,\, K_{\mathrm{bath}} - 4.8]$, so $[K^+]_{\mathrm{ext}}(0) = K_{\mathrm{bath}}$), and fit the two opposite-curvature parabolas directly to the cubic voltage nullcline to locate the inflection threshold $V^\star$. Across the 350 ms window, higher $K_{\mathrm{bath}}$ drives faster, lower-amplitude oscillations that collapse into depolarization block at $22.0$ mM (note that eLife Table 1 prints `mmol/m³` for these physiological `mM` values).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import backend, integrators, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from tvb.analyzers.complexity import compute_lzc, compute_spectral_entropy
from tvb.analyzers.spectral import compute_peak_frequency, compute_welch_psd
from paper_reproductions import data_utils, rabuffo2025 as rb

print("Table 1 params (excerpt):", {k: rb.TABLE1_PARAMS[k] for k in ("C_m", "tau_n", "g_Na", "g_K", "g_Cl", "rho", "gamma", "eps")})
sn_res = rb.simulate_single_neuron_regimes(k_baths=(5.5, 11.5, 15.5, 22.0), t_end_ms=350.0)
for kb, d in sn_res.items():
    n_sp = int(np.sum((d["V"][:-1] < -20.0) & (d["V"][1:] >= -20.0)))
    print(f"  K_bath={kb:4.1f} mM -> spikes={n_sp:3d} | V=[{d['V'].min():6.1f}, {d['V'].max():5.1f}] mV | K_ext_end={d['K_ext'][-1]:.2f} mM")

pfit = rb.fit_cubic_nullcline_parabolas(n_val=0.1, dki_val=0.0, kg_val=0.0)
print(
    f"Nullcline parabola fit: V*={pfit['V_star']:.2f} mV | "
    f"c-={pfit['c_minus']:.2f}, R-={pfit['R_minus']:.4f} | c+={pfit['c_plus']:.2f}, R+={pfit['R_plus']:.4f}"
)
fig_2 = rb.plot_fig2_single_neuron_and_parabola(sn_res, pfit)
plt.show()

# %% [markdown]
# ## 2. TVB `ExprModel` Definition & `ExprVm` Bytecode Parity Check
#
# We construct `IonExchangeMFExpr` using `tvb.simulator.models.ExprModel.from_equations(...)` with exact Eqs. (2)–(4), (38), and (40), wire it into a single-node `mosaic.Subnetwork`, and verify numerical parity between Python `dfun` and compiled C++ `ExprVm` bytecode.

# %%
mf_model = rb.make_ion_exchange_mf_model(k_bath=15.5, eta_bar=-100.0, g_coupling=0.0)
test_sn = Subnetwork(
    name="node",
    model=mf_model,
    scheme=integrators.RungeKutta4thOrderDeterministic(dt=0.05),
    nnodes=1,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
test_net = NetworkSet(subnets=[test_sn]).configure()

x_test = np.array([[[0.08], [0.12]], [[-62.0], [-40.0]], [[0.08], [0.15]], [[-0.5], [0.2]], [[1.0], [8.0]]], dtype=np.float64)
c_test = np.array([[[0.05], [0.25]]], dtype=np.float64)
parity_err = data_utils.verify_exprvm_parity(mf_model, x_test, c_test)
print(f"IonExchangeMFExpr state_vars={mf_model.state_variables} | ExprVm parity max|Δ|={parity_err:.2e}")

# %% [markdown]
# ## 3. Single-Mass Regimes Across $[K^+]_{\mathrm{bath}}$ & 2D `backend.sweep` (Figs. 3 & 5)
#
# We compare mean-field traces at $K_{\mathrm{bath}} \in \{5.5, 9.5, 15.5, 22.0\}$ mM via TVB's C++ `mosaic.Simulator` (using `r2_scale=0.1` so the `-R_pm (π/R_-)^2 r^2` damping matches the unscaled Eq. (38) coefficients `25.3` / `57.0` rather than `10×`-inflated `253.2` / `569.8`; pathological `15.5 mM` bursts strongly while `22.0 mM` enters depolarization block near `-26 mV`, matching the single neuron Eq. (1) at `-30.5 mV`), compute Welch PSDs with `tvb.analyzers.spectral`, and execute a parallel 2D `backend.sweep` across $(K_{\mathrm{bath}}, \bar{\eta})$ with bath-matched initial $[K^+]_g(0) = \max(K_{\mathrm{bath}} - 4.8, 0)$. Along $\bar{\eta} = -100$ (used in Section 4), increasing $K_{\mathrm{bath}}$ transitions the population from quiescent ($\le 9$ mM) to spontaneous bursting (`15.5–19 mM`) before entering depolarization block at `22 mM`.

# %%
mf_traces = {}
for kb in (5.5, 9.5, 15.5, 22.0):
    m = rb.make_ion_exchange_mf_model(k_bath=kb, eta_bar=-100.0, g_coupling=0.0)
    sn = Subnetwork(
        name="m1", model=m,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=0.02),
        nnodes=1, monitors=[monitors.TemporalAverage(period=1.0)],
    )
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=600.0, backend="cpp").configure()
    ic1 = np.array([[[0.05]], [[-60.0]], [[0.05]], [[0.0]], [[max(kb - 4.8, 0.0)]]], dtype=np.float32)
    sim.run(initial_conditions=[ic1])
    t_ms, y = sim.local_results["m1"][0]
    v_tr = y[:, 1, 0, 0].astype(np.float64)
    freqs, psd = compute_welch_psd(v_tr[200:], fs=1000.0)
    f_pk = compute_peak_frequency(freqs, psd, band=(1.0, 200.0))
    mf_traces[kb] = {"t_ms": t_ms, "V": v_tr, "r": y[:, 0, 0, 0].astype(np.float64), "fs_hz": 1000.0}
    print(f"  MF K_bath={kb:4.1f} mM -> V_ptp={np.ptp(v_tr[200:]):5.1f} mV | peak_freq={f_pk:5.1f} Hz | backend={sim.backend}")

sw_res = rb.run_kbath_eta_sweep(
    k_vals=(4.5, 6.5, 9.0, 12.0, 15.5, 19.0),
    eta_vals=(-135.0, -120.0, -105.0, -100.0, -90.0, -75.0),
    n_steps=8000,
    dt=0.05,
)
print(f"2D sweep grid shape: {sw_res['ptp_V'].shape} | burst amplitude range: [{sw_res['ptp_V'].min():.1f}, {sw_res['ptp_V'].max():.1f}] mV")
fig_3 = rb.plot_fig3_mf_regimes_and_sweep(mf_traces, sw_res)
plt.show()

# %% [markdown]
# ## 4. Six-Node Network Propagation of Pathological Bursts (Fig. 6)
#
# Following Fig. 6 of Rabuffo et al., we wire six neural masses (**A–F**) with random symmetric weights (`build_six_node_weights`). Nodes **A, B, C, E, F** are set to healthy $[K^+]_{\mathrm{bath}} = 5.5$ mM while node **D** is set to pathological $[K^+]_{\mathrm{bath}} = 15.5$ mM. Increasing global conductance-based coupling from $G = 0$ to $G = 1.0$ enables bursts originating in node **D** to recruit otherwise healthy regions across the connectome. We quantify signal complexity using `tvb.analyzers.complexity.compute_lzc` and `compute_spectral_entropy`.

# %%
w6 = rb.build_six_node_weights(seed=7)
k_vec = np.array([5.5, 5.5, 5.5, 15.5, 5.5, 5.5], dtype=np.float64)

# Explicit mosaic construction check for G=1.0
ns_demo, ic_demo = rb.build_six_node_mosaic(w6, k_bath_vec=k_vec, g_coupling=1.0)
print(f"6-node NetworkSet subnets: {[s.name for s in ns_demo.subnets]} | K_bath={k_vec.tolist()}")

dec_res = rb.run_six_node_experiment(w6, g_coupling=0.0, sim_len_ms=700.0)
cpl_res = rb.run_six_node_experiment(w6, g_coupling=1.0, sim_len_ms=700.0)

print(f"G=0.0 -> V_ptp={np.round(dec_res['ptp_V'], 1)} | mean LZC (non-D)={np.mean(np.delete(dec_res['lzc'], 3)):.3f} | D LZC={dec_res['lzc'][3]:.3f}")
print(f"G=1.0 -> V_ptp={np.round(cpl_res['ptp_V'], 1)} | mean LZC (non-D)={np.mean(np.delete(cpl_res['lzc'], 3)):.3f} | D LZC={cpl_res['lzc'][3]:.3f}")
print(f"G=1.0 spectral entropy per node: {np.round(cpl_res['spec_ent'], 3)}")

fig_6 = rb.plot_fig6_network_propagation(w6, dec_res, cpl_res, g_coupled=1.0)
plt.show()
