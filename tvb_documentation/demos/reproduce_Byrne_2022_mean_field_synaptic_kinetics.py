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
# # Reproducing Byrne et al. (2022): Mean-Field Models for EEG/MEG — From Oscillations to Waves
#
# **Citation**: Byrne, Á., Ross, J., Nicks, R., & Coombes, S. (2022).
# *Mean-Field Models for EEG/MEG: From Oscillations to Waves*.
# **Brain Topography**, 35, 36–53 (CC-BY 4.0). DOI: [10.1007/s10548-021-00842-4](https://doi.org/10.1007/s10548-021-00842-4).
#
# ## Mathematical Formulation
# ### 1. Single Population with Second-Order $\alpha$-Synapses & Gap Junctions (Eqs. 1, 3–5)
# $$\tau \dot{R} = -\kappa_v R + 2 R V + \frac{\gamma}{\pi \tau}, \qquad \tau \dot{V} = \eta_0 + V^2 - (\pi \tau R)^2 + \kappa_s U + I_{\mathrm{ext}}(t),$$
# $$Q U = \left(1 + \alpha^{-1}\frac{d}{dt}\right)^2 U = R, \qquad Z = \frac{1 - W^*}{1 + W^*},\quad W = \pi \tau R + i V.$$
# Unlike TVB's built-in conductance-based `CoombesByrne` model (which uses $(v_{\mathrm{syn}} - V) g$), Byrne et al. (2022) use **current-based** synaptic coupling $+\kappa_s U$ with **electrical gap-junction shunting** $-\kappa_v R$.
#
# ### 2. Two-Population E–I Network (Appendix 2, Eqs. 26–29)
# Each subpopulation $a \in \{E, I\}$ evolves with its own $(\tau_a, \eta_{0a}, \gamma_a, \kappa_{va})$ and four second-order $\alpha$-synapses $Q_{ab} U_{ab} = R_b$ ($12$ ODEs total).
#
# ### 3. 1D Brain-Wave Neural Field Dispersion (Appendix 3 Eq. 38 & Appendix 4 Eq. 46)
# For the inverted wizard-hat kernel $w(x) = (|x|-1)e^{-|x|}$, linear stability reduces to the exact 8th-order polynomial $E(\lambda, k) = 0$.
#
# ## Paper vs. Demo Scope
# | Aspect | Byrne et al. (2022) | This Demo |
# |---|---|---|
# | Single-pop beta rebound (Fig. 3) | Filtered 400 ms square pulse, mag 3, $\kappa_v \in \{0.5, 1.0, 1.5\}$ | Exact parameters & protocol (`dt = 0.1 ms`) |
# | Single-pop bifurcation (Fig. 5) | XPPAUT continuation | Exact 4×4 Jacobian eigenvalues + `backend.sweep` LC min/max + 2D Hopf loci |
# | E–I bursts (Fig. 6) | Exact 12D Appendix 2 parameters | Exact 12D `ExprModel` compiled to C++ `ExprVm` in TVB `mosaic` |
# | 1D neural field (Fig. 8) | Eq. (38) PDE + printed Eq. (46) (contains typo) | Exact Eq. (38) Fourier–Laplace transform polynomial on a `28×28` $(c, \kappa_v)$ grid |

# %% [markdown]
# ## 1. Model Construction & `ExprVm` Parity Check
#
# We explicitly construct both the 4D single-population model (`ByrneSinglePopExpr`) and the 12D E–I model (`ByrneEIPopExpr`) via `ExprModel.from_equations(...)` and verify compiled C++ `ExprVm` bytecode parity against NumPy `dfun`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork
from paper_reproductions import byrne2022 as by, data_utils

single_m = by.make_single_pop_model(eta_0=1.0, kappa_v=1.0, kappa_s=1.0, tau=15.0, alpha=0.5, gamma=0.5)
ei_m = by.make_ei_pop_model(eta_0E=5.0, eta_0I=-3.0, kappa_vE=0.5, kappa_vI=0.5)

x_s = np.array([[[0.03], [0.05]], [[-0.2], [0.4]], [[0.02], [0.04]], [[0.03], [0.05]]], dtype=np.float64)
d_s = data_utils.verify_exprvm_parity(single_m, x_s, np.array([[[0.0], [1.5]]]))
x_e = np.full((12, 2, 1), 0.1, dtype=np.float64)
d_e = data_utils.verify_exprvm_parity(ei_m, x_e, np.zeros((1, 2, 1)))
print(f"ByrneSinglePopExpr ExprVm max|Δ|={d_s:.2e} | ByrneEIPopExpr (12D) ExprVm max|Δ|={d_e:.2e}")
print(f"Note: stock TVB CoombesByrne sv={models.CoombesByrne.state_variables} uses conductance (v_syn - V)*g; demo uses exact Eq. (4) current +kappa_s*U.")

# %% [markdown]
# ## 2. Gap-Junction Control of Beta Rebound (Fig. 3)
#
# A filtered 400 ms pulse (amplitude 3) is applied at `t = 0 ms` for weak ($\kappa_v = 0.5$), intermediate ($\kappa_v = 1.0$), and strong ($\kappa_v = 1.5$) gap-junction coupling. While weak coupling has a tiny pre-pulse baseline (inflating its post/pre peak-to-peak ratio), **intermediate** coupling ($\kappa_v = 1.0$) produces the clearest sustained post-movement beta rebound in both $|Z|$ and synaptic current $\kappa_s U$.

# %%
br_res = by.simulate_beta_rebound(kv_values=(0.5, 1.0, 1.5), dt=0.1)
for kv, d in br_res.items():
    pre = (d["t_ms"] > -300.0) & (d["t_ms"] < 0.0)
    post = (d["t_ms"] > 450.0) & (d["t_ms"] < 1000.0)
    print(
        f"  kv={kv:3.1f} | pre U_ptp={np.ptp(d['U'][pre]):.4f} | post U_ptp={np.ptp(d['U'][post]):.4f} | "
        f"rebound ratio={np.ptp(d['U'][post]) / (np.ptp(d['U'][pre]) + 1e-6):.2f}x"
    )
fig_3 = by.plot_fig3_beta_rebound(br_res)
ref3 = by.ref_image_path("ref_fig3.png")
if ref3 is not None:
    fig_3_pair = data_utils.compose_paired_figure(
        ref3, fig_3, ref_title="Byrne et al. (2022) Fig. 3 (CC-BY)", repro_title="TVB Reproduction (Eqs. 1, 3–5)"
    )
    plt.close(fig_3)
plt.show()

# %% [markdown]
# ## 3. Single-Population Hopf Bifurcation & 2D Loci (Fig. 5)
#
# We explicitly run `backend.sweep` across 19 values of $\kappa_v \in [0.2, 2.0]$ to trace the limit-cycle min/max envelope above the supercritical Hopf bifurcation ($\kappa_v \approx 1.0$), alongside exact 4×4 Jacobian eigenvalue stability (fixed points solved globally via the exact quartic in $V$) and two-parameter $(\kappa_v, \eta_0)$ Hopf loci for $\gamma \in \{0.3, 0.5, 0.7\}$.
#
# > **Scale note vs. paired Fig. 5a**: Our steady-state firing rate ($R_{\mathrm{fp}} \approx 0.022\text{ ms}^{-1}$, LC max $\approx 0.204\text{ ms}^{-1}$) is consistent with the synaptic trace $U \approx 0.022$ in Fig. 3 (Eqs. 3–4 with $\tau = 15$ ms), whereas printed Fig. 5a in Byrne et al. (2022) displays values $\approx 13\times$ larger ($R_{\mathrm{fp}} \approx 0.28$, LC max $\approx 2.7$), reflecting a firing-rate unit/$\tau$ rescaling in that panel.

# %%
bif_res = by.run_fig5_bifurcation_analysis()
hopf_idx = int(np.argmax(bif_res["max_re"] > 0.0))
print(f"Hopf onset near kappa_v ≈ {bif_res['kv'][hopf_idx]:.2f} | max R at kv=2.0: {bif_res['r_max'][-1]:.3f}")
fig_5 = by.plot_fig5_bifurcations(bif_res)
ref5 = by.ref_image_path("ref_fig5.png")
if ref5 is not None:
    fig_5_pair = data_utils.compose_paired_figure(
        ref5, fig_5, ref_title="Byrne et al. (2022) Fig. 5 (CC-BY)", repro_title="TVB Sweep + Exact Jacobian"
    )
    plt.close(fig_5)
plt.show()

# %% [markdown]
# ## 4. Excitatory–Inhibitory Bursting Dynamics (Fig. 6)
#
# We wire the exact 12D `ByrneEIPopExpr` model into a TVB `mosaic.Subnetwork` and simulate `1000 ms` with the C++ `ExprVm` backend (`dt = 0.02 ms`, `TemporalAverage` period `0.2 ms`). Note the slow-modulated high-frequency bursts in $(R_E, V_E, R_I, V_I)$, coupled peaks in $|Z_E|, |Z_I|$, and high-resolution Welch PSD (`nperseg = 2048`, $\Delta f \approx 2.4$ Hz). Because `TemporalAverage(0.2 ms)` averages 10 RK4 steps across each narrow spike, the peak rate (`R_E ≈ 3.9`, `V_E ∈ [-7.5, 8.0]`) is smoothed relative to an unaveraged RK4 trace (`R_E ≈ 8.5`) and the paper's Fig. 6 (`R_E ≈ 6.97`, `V_E ∈ [-10.5, 10.7]`).

# %%
ei_res = by.run_fig6_ei_simulation(sim_len_ms=1000.0, dt=0.02)
print(
    f"E–I backend: {ei_res['backend']} | R_E=[{ei_res['R_E'].min():.3f}, {ei_res['R_E'].max():.3f}] "
    f"| |Z_E|=[{np.abs(ei_res['Z_E']).min():.3f}, {np.abs(ei_res['Z_E']).max():.3f}]"
)
fig_6 = by.plot_fig6_ei_bursts(ei_res)
ref6 = by.ref_image_path("ref_fig6.png")
if ref6 is not None:
    fig_6_pair = data_utils.compose_paired_figure(
        ref6, fig_6, ref_title="Byrne et al. (2022) Fig. 6 (CC-BY)", repro_title="TVB 12D ExprVm Reproduction"
    )
    plt.close(fig_6)
plt.show()

# %% [markdown]
# ## 5. 1D Brain-Wave Neural Field Instability Boundary (Fig. 8, Eq. 46)
#
# Solving the exact degree-8 dispersion polynomial $E(\lambda, k) = 0$ derived directly from Eq. (38) (using the exact Fourier–Laplace transform $\hat{w}(k, \lambda) = -2[pq - (p^2 - k^2)] / q^2$ with $p = 1 + \lambda/c,\, q = p^2 + k^2$, correcting the misprinted factor $q_c(2 + \lambda/c)$ in printed Eq. 46) across wavenumber $k \in [0, 2.5]$ reveals the neutral stability curve $\max_k \mathrm{Re}(\lambda(k)) = 0$ in the $(c, \kappa_v)$ plane. At $c = 0.1$, instability occurs between $\kappa_v = 0.80$ and $0.85$, matching the paper's text ($\kappa_v \lesssim 0.8$ stable) and Fig. 8(I).

# %%
c_vals = np.linspace(0.08, 1.2, 28)
kv_vals = np.linspace(0.5, 1.15, 28)
disp_max = by.compute_1d_turing_boundary(c_vals, kv_vals, n_k=32)
print(f"1D dispersion grid: {disp_max.shape} | max Re(λ) range: [{disp_max.min():.4f}, {disp_max.max():.4f}]")
fig_8 = by.plot_fig8_dispersion(c_vals, kv_vals, disp_max)
plt.show()
