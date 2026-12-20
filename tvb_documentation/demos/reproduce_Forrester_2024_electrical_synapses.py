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
# # Reproducing Forrester et al. (2024): Next-Generation Neural Mass Modelling with Electrical Synapses
#
# **Citation**: Forrester, M., Petros, S., Cattell, O., Lai, Y. M., O'Dea, R. D., Sotiropoulos, S., & Coombes, S. (2024).
# *Whole brain functional connectivity: Insights from next generation neural mass modelling incorporating electrical synapses*.
# **PLOS Computational Biology**, 20(12), e1012647. DOI: [10.1371/journal.pcbi.1012647](https://doi.org/10.1371/journal.pcbi.1012647).
#
# ## Mathematical Formulation: Next-Gen QIF Mean-Field (MPR) with Gap Junctions
# Each cortical node contains an excitatory ($E$) and inhibitory ($I$) population of Quadratic Integrate-and-Fire (QIF) neurons with Lorentzian background currents ($\eta_p, \Delta_p$), reduced **exactly** via the Montbrió–Pazó–Roxin (MPR) ansatz to macroscopic firing rate $R_p$ ($\mathrm{s}^{-1}$) and mean membrane potential $V_p$:
#
# $$\tau_p \dot{R}_p = \frac{\Delta_p}{\pi\tau_p} + 2 R_p V_p - R_p \left(\sum_q g_{pq} + \sum_q \kappa_v^{pq}\right),$$
# $$\tau_p \dot{V}_p = \eta_p + V_p^2 - (\pi \tau_p R_p)^2 + \sum_q g_{pq}(v_{\mathrm{syn}}^{q} - V_p) + \sum_q \kappa_v^{pq}(V_q - V_p).$$
#
# - **Excitability asymmetry**: Excitatory populations sit in the **excitable** regime ($\eta_E = -2.5$), while inhibitory interneurons are **tonically firing** ($\eta_I = +3.0$), with $\Delta_E = \Delta_I = 0.5$, $\tau_E = 11\text{ ms}$, $\tau_I = 12\text{ ms}$.
# - **Gap-junction shunting & synchronization**: Electrical synapses enter *both* as a **shunting term** $-R_p(\kappa_v^{pp} + \kappa_v^{pq})$ in the $\dot{R}_p$ equation (suppressing firing-rate runaway) and as **diffusive voltage coupling** $\kappa_v^{pq}(V_q - V_p)$ in $\dot{V}_p$ (default $\kappa_v^{EE}=0.01$, $\kappa_v^{II}=0.025$).
# - **Second-order $\alpha$-synapses**: Each conductance $g_{pq}$ obeys $(1 + \alpha_{pq}^{-1}\frac{d}{dt})^2 g_{pq} = k_{pq} R_q$ (implemented as $(g_{pq}, s_{pq})$ pairs).
# - **Conformal Möbius map to Kuramoto synchrony**: The macroscopic complex order parameter is
#   $$Z_E = \frac{1 - W_E^*}{1 + W_E^*}, \qquad W_E = \pi \tau_E R_E + i V_E,$$
#   whose modulus $|Z_E|$ measures phase synchrony and whose argument $\arg Z_E$ yields an instantaneous phase directly without narrowband filtering.
# - **Hemodynamic scaling (`bw_eps = 0.01`)**: Firing rates $R_E$ drive a Balloon–Windkessel (BW) BOLD cascade with neural efficacy $\varepsilon_{\mathrm{BW}} = 0.01$ to keep vasodilatory flow excursions within the physiological regime during high-amplitude bursts.
#
# ## Exact Reduction to `18N` ODEs/DDEs in `ExprVm` + `mosaic`
# In the authors' `NFESOLVE` formulation, each edge $(i, j)$ carries its own 2-ODE delayed $\alpha$-synapse $(g_{ij}, s_{ij})$. Because $\alpha_{\mathrm{ext}} = 40\text{ s}^{-1}$ and $v_{\mathrm{syn}}^{\mathrm{ext}} = 10\text{ mV}$ are uniform across edges, the linear operator $Q = (1 + \alpha_{\mathrm{ext}}^{-1}\frac{d}{dt})^2$ commutes with summation—collapsing `10,064` DDEs to just **`18N` state variables** using TVB `mosaic`'s ring-buffered delayed `intra` projection (`cv = 12 m/s`) compiled in-process to C++ bytecode via `ExprVm`.
#
# Parameter sweeps use `backend.sweep(ns_base, nstep=400000, monitor_period=80, ...)` — note that `backend.sweep` takes **integration step count `nstep`** (not milliseconds!): `400,000` steps at `dt = 0.05 ms` equals `20 s`, and `monitor_period = 80` yields exact `4.0 ms` (`250 Hz`) temporal-averaged output.
#
# ## Functional Connectivity & Structure–Function Metrics
# - **Global Interaction Measure (GIM, Eq. 15)**: Imaginary-coherence-based FC suppressing zero-lag volume conduction: $\mathrm{GIM}_{ij}(f) = \mathrm{Im}(S_{ij})^2 / \big[S_{ii} S_{jj} (1 - \mathrm{Re}(S_{ij})^2 / (S_{ii} S_{jj}))\big]$.
# - **Phase-Locking Value (PLV, Eq. 16)**: $\mathrm{PLV}_{ij} = |\langle e^{i(\theta_i(t) - \theta_j(t))} \rangle_t|$.
# - **Shifted Pearson distance (Eq. 18)**: $d_P(A, B) = (1 - r(A, B)) + |\overline{A} - \overline{B}|$ over strictly upper-triangular entries (eigenmode proxy outer products are standardized to the target FC mean/std before evaluation).
# - **Weighted multiplex structure–function clustering ($C_{\mathrm{wsf}}$, Eq. 19)**: Node-averaged closure of functional links across pairs of structural neighbors $(j, k)$ with $j \neq k$:
#   $$C_{\mathrm{wsf}} = \frac{1}{N_{\mathrm{valid}}} \sum_i \frac{\big[W\,(F \odot (1 - W) \odot (1 - I))\,W^\top\big]_{ii}}{\big[W\,((1 - W) \odot (1 - I))\,W^\top\big]_{ii}}.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Forrester et al. (2024) | This Demo |
# |---|---|---|
# | Connectome | HCP 68-region DK (subject-averaged) | TVB bundled `connectivity_68.zip` (DK-68) |
# | Axonal speed | $v = 12\text{ m/s}$ (tuned) | $v = 12\text{ m/s}$ (read dynamically) |
# | Simulation length | Multi-minute (~300 s) | 30 s (Fig. 5–7), 25 s (Fig. 8), 20 s (Fig. 9 sweep), 16 s (Fig. 10 JR) |
# | BOLD dFC bandpass | 0.01–0.1 Hz | 0.05–0.35 Hz (adapted to 20 s post-burn-in window) |
# | Jacobian | Full 14D/node neural+synaptic | Exact 14D/node via Kronecker block-diag (`k_ext=0.2`) |
# | Empirical targets | HCP 8-band MEG MIM + BOLD FC | **Not bundled** in `NFESOLVE`; self-consistent simulated BOLD FC used in Fig. 4 |
#
# > **Data note**: The authors' `UoN-Math-Neuro/NFESOLVE` repository does not bundle empirical HCP 8-band MEG MIM or empirical BOLD FC matrices. We reproduce all structural, linear-stability, nonlinear, dynamic-FC, gap-junction-sweep, and `JansenRit` benchmark figures (**Figs. 2–10**).

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, forrester2024 as fr

dk68 = data_utils.load_dk68_connectome(speed_m_s=12.0)
print(
    "DK-68 shape:", dk68["weights"].shape,
    "| speed (m/s):", dk68["speed_m_s"],
    "| max delay (ms):", round(dk68["delays_s"].max() * 1000.0, 2),
)

# %% [markdown]
# ## 1. Verify C++ `ExprVm` Parity & Exact Fixed Point for `NextGenQIFGapExpr`
#
# At the near-Hopf working point ($k_{\mathrm{ext}} = 0.2$), `solve_homogeneous_fixed_point` converges to the exact low-rate steady state (residual $< 10^{-9}$). At $k_{\mathrm{ext}} = 0.5$, the system enters its high-amplitude nonlinear bursting regime. Below we verify that the compiled C++ `ExprVm` bytecode matches the NumPy reference `dfun` to float32 precision.

# %%
m = fr.NextGenQIFGapExpr(k_ext=np.array([0.2]))
fp = fr.solve_homogeneous_fixed_point(0.2)
x0 = np.zeros((18, 2, 1))
x0[0], x0[1], x0[2], x0[3] = fp[0], fp[1], fp[2], fp[3]
x0[4:6], x0[6:8], x0[8:10], x0[10:12], x0[12:14] = 0.5 * fp[0], 0.3 * fp[2], 0.7 * fp[0], 0.3 * fp[2], 0.2 * fp[0]
x0[15:18] = 1.0
diff = data_utils.verify_exprvm_parity(m, x0, np.full((1, 2), fp[0]))
print(f"k_ext=0.2 fixed point: R_e={fp[0]:.3f} s⁻¹, V_e={fp[1]:.3f}, R_i={fp[2]:.3f} s⁻¹, V_i={fp[3]:.3f}")
print(f"NextGenQIFGapExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# %% [markdown]
# ## 2. Connectome Overview (Fig. 2)
#
# Row-normalized structural connectivity weights, axonal delay matrix $T_{ij} = d_{ij} / v$ (using `dk68["speed_m_s"]`), and complex eigenvalue spectrum of the directed normalized DK-68 matrix.

# %%
fig_2 = fr.plot_fig2_connectome(dk68)
plt.show()

# %% [markdown]
# ## 3. Nonlinear Whole-Brain Simulation & Gap-Junction Dynamics (Figs. 5–7)
#
# We simulate 30 s (`dt = 0.05 ms`, `TemporalAverage` at `500 Hz`) with and without electrical synapses ($\kappa_v^{EE} = 0.01, \kappa_v^{II} = 0.025$ vs $0$).
# - **Fig. 5** plots raw bursting traces (`l_pericalcarine`, `l_supramarginal`, `r_fusiform`) plus a 3 s zoom and synthetic Balloon–Windkessel BOLD ($\Delta\%$).
# - **Fig. 6** compares three $\alpha$-band (8–15 Hz) FC estimators: Hilbert PLV($R_E$), conformal Kuramoto PLV($\arg Z_E$), and GIM.
# - **Fig. 7** compares dynamic multiplex clustering $C_{\mathrm{wsf}}(t)$ on a **shared color scale** and BOLD phase-coherence dFC recurrence after a 10 s burn-in, linear detrending, and bandpassing prior to the Hilbert transform.

# %%
gj_res = fr.run_gap_junction_comparison(dk68, sim_len_ms=30000.0)
print(f"QIF+Gap backend: {gj_res['with_gap']['backend']} | fs = {gj_res['fs']:.1f} Hz")
print(f"Mean C_wsf — no gap: {gj_res['wsf_no'].mean():.4f} | with gap: {gj_res['wsf_yes'].mean():.4f}")
fig_5 = fr.plot_fig5_timeseries(gj_res["with_gap"], dk68)
plt.show()

# %%
fig_6 = fr.plot_fig6_fc_methods(gj_res["with_gap"])
plt.show()

# %%
fig_7 = fr.plot_fig7_gap_junctions(gj_res)
plt.show()

# %% [markdown]
# ## 4. Structural vs Exact 14D/Node Network-Jacobian Eigenmode Analysis (Figs. 3–4)
#
# Using the Kronecker structure of $J_{\mathrm{net}} = I_N \otimes J_{\mathrm{loc}} + W \otimes C$, we evaluate the **exact 14-dimensional neural + synaptic Jacobian** (including $1/\tau_p$, inhibitory population, all five $\alpha$-synapses, and gap-junction shunting $-g_{ee} - g_{ei} - g_{\mathrm{ext}} - \kappa_v^{EE} - \kappa_v^{EI}$) at the exact near-Hopf steady state ($k_{\mathrm{ext}} = 0.2$) in milliseconds.
#
# In Fig. 3, the Perron–Frobenius constant mode ($\lambda = 1.00$) is cleaned of floating-point $10^{-16}$ noise and rendered on a symmetric diverging scale with anatomical `A/P/L/R` orientation markers. In Fig. 4, the simulated BOLD FC (after a 10 s burn-in) serves as a self-consistent target because empirical HCP BOLD FC is unavailable.

# %%
burn_bold = int(10.0 * gj_res["fs"])
b_post = gj_res["with_gap"]["bold"][burn_bold:]
b_std = np.std(b_post, axis=0)
with np.errstate(invalid="ignore", divide="ignore"):
    bold_fc = np.corrcoef(b_post.T)
bold_fc = np.nan_to_num(bold_fc, nan=0.0)
np.fill_diagonal(bold_fc, 0.0)
eig_res = fr.run_eigenmode_analysis(dk68, bold_fc, k_ext=0.2)
print(f"Max Re(eig) of 14D/node J_net (k_ext=0.2): {np.max(np.real(eig_res['j_evals'])):.3f} s⁻¹")
fig_3 = fr.plot_fig3_eigenmodes(dk68, eig_res)
plt.show()

# %%
fig_4 = fr.plot_fig4_stability(eig_res)
plt.show()

# %% [markdown]
# ## 5. Near-Hopf vs Nonlinear 8-Band MEG FC & Gap-Junction Sweep (Figs. 8–9)
#
# - **Fig. 8** compares GIM FC across all 8 MEG bands (each peak-normalized to `vmax = 1.0`) between the near-Hopf ($k_{\mathrm{ext}} = 0.2$) and nonlinear bursting ($k_{\mathrm{ext}} = 0.5$) regimes (25 s runs, 5 s burn-in).
# - **Fig. 9** runs a parallel C++ `backend.sweep` of `400,000` steps (`20 s` at `dt = 0.05 ms`, `monitor_period = 80` → `250 Hz` exact sampling) over three $(\kappa_v^{EE}, \kappa_v^{II})$ gap-junction pairs, displayed on a **shared `vmax`** scale.

# %%
hn_res = fr.run_hopf_vs_nonlinear_and_sweep(dk68)
print(f"Gap-junction sweep: {hn_res['sweep_dur_s']:g} s at effective fs = {hn_res['sweep_fs_hz']:.1f} Hz")
fig_8 = fr.plot_fig8_meg_bands(hn_res)
plt.show()

# %%
fig_9 = fr.plot_fig9_gap_sweep(hn_res)
plt.show()

# %% [markdown]
# ## 6. Benchmark Against TVB's Phenomenological `JansenRit` Model (Fig. 10)
#
# We run TVB's built-in `JansenRit` model on the identical 68-node delayed connectome (`16 s`, `HeunStochastic`, `dt = 0.5 ms`, `250 Hz` `TemporalAverage`) and compare GIM FC patterns against `NextGenQIFGapExpr` across $\delta$, $\alpha$, low-$\beta$, and mid-$\gamma$ bands (per-panel 98th-percentile color scaling noted in titles).

# %%
jr_res = fr.run_jansen_rit_comparison(dk68)
print(f"JansenRit backend: {jr_res['backend']}")
fig_10 = fr.plot_fig10_jr(jr_res, hn_res["gim_nl"])
plt.show()
