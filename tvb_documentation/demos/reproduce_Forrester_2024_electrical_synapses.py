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
# Each cortical node contains an excitatory ($E$) and inhibitory ($I$) population of Quadratic Integrate-and-Fire (QIF) neurons with Lorentzian background currents ($\eta_p, \Delta_p$), reduced **exactly** via the Montbrió–Pazó–Roxin (MPR) ansatz to macroscopic firing rate $R_p$ ($\mathrm{s}^{-1}$) and dimensionless mean membrane potential $V_p$:
#
# $$\tau_p \dot{R}_p = \frac{\Delta_p}{\pi\tau_p} + 2 R_p V_p - R_p \left(\sum_q g_{pq} + \sum_q \kappa_v^{pq}\right),$$
# $$\tau_p \dot{V}_p = \eta_p + V_p^2 - (\pi \tau_p R_p)^2 + \sum_q g_{pq}(v_{\mathrm{syn}}^{q} - V_p) + \sum_q \kappa_v^{pq}(V_q - V_p).$$
#
# - **Excitability asymmetry**: Excitatory populations sit in the **excitable** regime ($\eta_E = -2.5$), while inhibitory interneurons are **tonically firing** ($\eta_I = +3.0$), with $\Delta_E = \Delta_I = 0.5$, $\tau_E = 11\text{ ms}$, $\tau_I = 12\text{ ms}$.
# - **Gap-junction shunting & synchronization**: Electrical synapses enter *both* as a **shunting term** $-R_p(\kappa_v^{pp} + \kappa_v^{pq})$ in $\dot{R}_p$ and as **diffusive voltage coupling** $\kappa_v^{pq}(V_q - V_p)$ in $\dot{V}_p$ (default $\kappa_v^{EE}=0.01$, $\kappa_v^{II}=0.025$).
# - **Second-order $\alpha$-synapses**: Each conductance $g_{pq}$ obeys $(1 + \alpha_{pq}^{-1}\frac{d}{dt})^2 g_{pq} = k_{pq} R_q$ (implemented as $(g_{pq}, s_{pq})$ pairs).
# - **Conformal Möbius map to Kuramoto synchrony**: $Z_E = (1 - W_E^*)/(1 + W_E^*)$ with $W_E = \pi \tau_E R_E + i V_E$.
# - **Hemodynamic scaling (`bw_eps = 0.01`, `BALLOON_PRESETS["stephan2007_3t"]`)**: Firing rates $R_E$ drive a Balloon–Windkessel (BW) BOLD cascade with neural efficacy $\varepsilon_{\mathrm{BW}} = 0.01$ and Stephan et al. (2007) 3T readout preset (`k3 = 1 - ε = 0.5`).
#
# ## Exact Reduction to `18N` ODEs/DDEs in `ExprVm` + `mosaic`
# In `NFESOLVE`, each edge $(i, j)$ carries its own 2-ODE delayed $\alpha$-synapse $(g_{ij}, s_{ij})$. Because $\alpha_{\mathrm{ext}} = 40\text{ s}^{-1}$ and $v_{\mathrm{syn}}^{\mathrm{ext}} = 10$ (dimensionless) are uniform across edges, $Q = (1 + \alpha_{\mathrm{ext}}^{-1}\frac{d}{dt})^2$ commutes with summation—collapsing `10,064` DDEs to **`18N` state variables** using TVB `mosaic`'s ring-buffered delayed `intra` projection (`cv = 12 m/s`) compiled in-process to C++ bytecode via `ExprVm`.
#
# ## Functional Connectivity & Structure–Function Metrics
# - **Global Interaction Measure (GIM, Eq. 15)**: Computed via `tvb.analyzers.phase_synchrony.compute_gim_matrix` using **1.0 s Hanning-windowed epochs with 50% overlap** (matching Paper p. 9), averaging `GIM_ij(f)` across frequency bins in `[fmin, fmax]` **without** single-outlier `max` normalization.
# - **Phase-Locking Value (PLV, Eq. 16)**: $\mathrm{PLV}_{ij} = |\langle e^{i(\theta_i(t) - \theta_j(t))} \rangle_t|$.
# - **Shifted Pearson distance (Eq. 18)**: $d_P(A, B) = (1 - r(A, B)) + (\overline{A} - \overline{B})^2$ over strictly upper-triangular entries (eigenmode outer products are combined with OLS linear weights matching the paper's fitted-combination idea).
# - **Weighted multiplex structure–function clustering ($C_{\mathrm{wsf}}$, Eq. 19)**: Node-averaged closure following Paper Eq. (19) `w_ij^[1] w_jk^[2] w_ki^[1] (1 - w_jk^[1])` (`sc_n @ w_comp @ sc_n` with zeroed complement diagonal):
#   $$C_{\mathrm{wsf}} = \frac{1}{N_{\mathrm{valid}}} \sum_i \frac{\big[W\,(F \odot (1 - W) \odot (1 - I))\,W\big]_{ii}}{\big[W\,((1 - W) \odot (1 - I))\,W\big]_{ii}}.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Forrester et al. (2024) | This Demo |
# |---|---|---|
# | Connectome | HCP 68-region DK (subject-averaged) | TVB bundled `connectivity_68.zip` (DK-68) |
# | Axonal speed | $v = 12\text{ m/s}$ (tuned) | $v = 12\text{ m/s}$ (read dynamically) |
# | Simulation length | Multi-minute (~300 s) | 30 s (Fig. 5–7), 25 s (Fig. 8), 20 s (Fig. 9 sweep), 16 s (Fig. 10 JR) |
# | Fig. 7A sliding window | 10 s windows | 8.0 s windows (adapted for 30 s demo run) |
# | BOLD FC / dFC bandpass | 0.01–0.1 Hz | Detrended, 0.05–0.35 Hz (12 s burn-in) |
# | Jacobian (Fig. 4B) | Delayed 14D/node ($e^{-\lambda T_{ij}}$, non-shunted) | **Zero-delay ($T_{ij}=0$), shunted** 14D/node via Kronecker block-diag (`k_ext=0.2`, supercritical `max Re(μ) ≈ +11.47 s⁻¹`) |
# | Eigenmode accumulation (Fig. 4A) | `nonlinfit` coefficients | OLS linear-combination weights |
# | Empirical targets | HCP 8-band MEG MIM + BOLD FC | **Not bundled** in `NFESOLVE`; self-consistent detrended/bandpassed BOLD FC used in Fig. 4 |
# | Fig. 10 `JansenRit` | Ref. [35] parameters, empirical MEG FC | `mu=0.22`, classic `SigmoidalJansenRit(a=10.0)` on `y1-y2`, `nsig=1e-4` (16 s / 14 s post-burn-in vs 25 s / 20 s QIF; no empirical MEG FC) |

# %% [markdown]
# ## 1. Connectome Loading & Spectral Inspection (Fig. 2)
#
# We load the bundled 68-region Desikan–Killiany connectome at axonal speed `v = 12 m/s`. Because row-normalized `D⁻¹ S` is similar to symmetric `D^{-1/2} S D^{-1/2}`, all 68 eigenvalues are **strictly real** (`max |Im(λ)| = 0`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear, SigmoidalJansenRit
from tvb.analyzers.phase_synchrony import compute_gim_matrix, compute_plv
from paper_reproductions import data_utils, forrester2024 as fr

dk68 = data_utils.load_dk68_connectome(speed_m_s=12.0)
w_dk = dk68["weights"]
ev_dk = np.linalg.eigvals(w_dk)
print(
    f"DK-68 shape: {w_dk.shape} | range: [{w_dk.min():.4f}, {w_dk.max():.4f}] | "
    f"asymmetry max|W-W.T|: {np.max(np.abs(w_dk - w_dk.T)):.3f}"
)
print(
    f"speed (m/s): {dk68['speed_m_s']} | max delay (ms): {dk68['delays_s'].max() * 1000.0:.2f} | "
    f"max |Im(λ)|: {np.max(np.abs(np.imag(ev_dk))):.2e} (strictly real spectrum)"
)
fig_2 = fr.plot_fig2_connectome(dk68)
plt.show()

# %% [markdown]
# ## 2. Explicit Model, Subnetwork, Projection & `ExprVm` Parity Construction
#
# We explicitly instantiate `NextGenQIFGapExpr`, attach it to a 68-node `Subnetwork` with `RungeKutta4thOrderDeterministic(dt=0.05 ms)` and `TemporalAverage(period=2.0 ms)`, wire the delayed `intra` projection at `cv = 12 m/s`, wrap it in a `NetworkSet`, and verify C++ `ExprVm` bytecode parity against the NumPy `dfun` at the shunted homogeneous steady state (`k_ext = 0.2`).

# %%
qif_model = fr.NextGenQIFGapExpr(
    k_ext=np.array([0.2]),
    kv_ee=np.array([0.01]),
    kv_ii=np.array([0.025]),
    variables_of_interest=("R_e", "V_e", "bw_v", "bw_q"),
)
ctx_sn = Subnetwork(
    name="ctx",
    model=qif_model,
    scheme=integrators.RungeKutta4thOrderDeterministic(dt=0.05),
    nnodes=w_dk.shape[0],
    monitors=[monitors.TemporalAverage(period=2.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "R_e", "R_e", weights=w_dk, lengths=dk68["lengths_mm"], cv=dk68["speed_m_s"], coupling=Linear(a=1.0))
]
qif_net = NetworkSet(subnets=[ctx_sn]).configure()

fp = fr.solve_homogeneous_fixed_point(0.2)
x0 = np.zeros((18, 2, 1))
x0[0], x0[1], x0[2], x0[3] = fp[0], fp[1], fp[2], fp[3]
x0[4:6], x0[6:8], x0[8:10], x0[10:12], x0[12:14] = 0.5 * fp[0], 0.3 * fp[2], 0.7 * fp[0], 0.3 * fp[2], 0.2 * fp[0]
x0[15:18] = 1.0
diff = data_utils.verify_exprvm_parity(qif_model, x0, np.full((1, 2), fp[0]))
print(f"Shunted k_ext=0.2 fixed point: R_e={fp[0]:.3f} s⁻¹, V_e={fp[1]:.3f}, R_i={fp[2]:.3f} s⁻¹, V_i={fp[3]:.3f}")
print(f"NetworkSet subnets: {[s.name for s in qif_net.subnets]} | nvar={qif_model._nvar} | ExprVm max|Δ|={diff:.2e}")

# %% [markdown]
# ## 3. Nonlinear Whole-Brain Simulation & Gap-Junction Dynamics (Figs. 5–7)
#
# We simulate 30 s (`dt = 0.05 ms`, `TemporalAverage` at `500 Hz`) with and without electrical synapses ($\kappa_v^{EE} = 0.01, \kappa_v^{II} = 0.025$ vs $0$).
# - **Fig. 5** plots raw bursting traces (`l_pericalcarine`, `l_supramarginal`, `r_fusiform`), a 3 s zoom, and synthetic Balloon–Windkessel BOLD ($\Delta\%$; note high-amplitude `R_E` bursts drive BOLD to a near-flat plateau after ~8 s, so detrending + bandpassing is essential before FC/dFC).
# - **Fig. 6** compares three $\alpha$-band (8–15 Hz) FC estimators using `tvb.analyzers.phase_synchrony`: Hilbert PLV($R_E$), conformal Kuramoto PLV($\arg Z_E$), and **1.0 s 50%-overlap epoched GIM**. Because un-bandpassed $\arg(Z_E)$ stays pinned between brief downward spikes in this bursting regime, Kuramoto PLV saturates near `0.95–1.0` (a disclosed discrepancy vs. paper Fig. 6b).
# - **Fig. 7** compares dynamic multiplex clustering $C_{\mathrm{wsf}}(t)$ (`8.0 s` windows vs. paper `10 s`, exact Eq. 19 matrix ordering `W (...) W`) and BOLD phase-coherence dFC recurrence (`12 s` burn-in, detrended, bandpassed).

# %%
gj_res = fr.run_gap_junction_comparison(dk68, sim_len_ms=30000.0)
print(f"QIF+Gap backend: {gj_res['with_gap']['backend']} | fs = {gj_res['fs']:.1f} Hz")
print(f"Mean C_wsf — no gap: {gj_res['wsf_no'].mean():.4f} | with gap: {gj_res['wsf_yes'].mean():.4f}")
fig_5 = fr.plot_fig5_timeseries(gj_res["with_gap"], dk68)
plt.show()

# %%
# Explicit analyzer call demonstration on post-burn-in α-band activity
burn_5s = int(5.0 * gj_res["fs"])
r_post = gj_res["with_gap"]["R_e"][burn_5s:]
gim_alpha_check = compute_gim_matrix(r_post, fs=gj_res["fs"], fmin=8.0, fmax=15.0, epoch_s=1.0, overlap=0.5)
plv_alpha_check = compute_plv(r_post, fs=gj_res["fs"], band=(8.0, 15.0))
print(
    f"α-band analyzer check — GIM range: [{gim_alpha_check.min():.3f}, {gim_alpha_check.max():.3f}] "
    f"| Hilbert PLV off-diag mean: {plv_alpha_check[np.triu_indices(68, 1)].mean():.3f}"
)
fig_6 = fr.plot_fig6_fc_methods(gj_res["with_gap"])
plt.show()

# %%
fig_7 = fr.plot_fig7_gap_junctions(gj_res)
plt.show()

# %% [markdown]
# ## 4. Structural vs Zero-Delay 14D/Node Jacobian Eigenmode Analysis (Figs. 3–4)
#
# Using the Kronecker structure $J_{\mathrm{net}} = I_N \otimes J_{\mathrm{loc}} + W \otimes C$, we evaluate the **zero-delay ($T_{ij}=0$), shunted 14-dimensional neural + synaptic Jacobian** (omitting the $e^{-\lambda T_{ij}}$ factors of Paper Eqs. 25–27) at $k_{\mathrm{ext}} = 0.2$. Note that even at $k_{\mathrm{ext}} = 0.2$, this shunted zero-delay homogeneous fixed point is already **supercritical** ($\max \operatorname{Re}(\mu) \approx +11.47\ \mathrm{s}^{-1}$), not poised strictly at $\operatorname{Re}(\mu) = 0$.
#
# For Fig. 4A, the target BOLD FC is computed after a **12 s burn-in, linear detrending, and bandpassing** (`compute_bold_fc`), and eigenmode outer products are combined via **OLS linear-least-squares weights** (matching the paper's fitted-combination approach, using squared mean-offset penalty in Eq. 18).

# %%
bold_fc = fr.compute_bold_fc(gj_res["with_gap"]["bold"], fs_hz=gj_res["fs"], burn_in_s=12.0)
eig_res = fr.run_eigenmode_analysis(dk68, bold_fc, k_ext=0.2)
print(
    f"BOLD FC (detrended+bandpassed) std: {bold_fc[np.triu_indices(68, 1)].std():.3f} | "
    f"Max Re(eig) of zero-delay 14D/node J_net (k_ext=0.2): {np.max(np.real(eig_res['j_evals'])):.3f} s⁻¹"
)
fig_3 = fr.plot_fig3_eigenmodes(dk68, eig_res)
plt.show()

# %%
fig_4 = fr.plot_fig4_stability(eig_res)
plt.show()

# %% [markdown]
# ## 5. Weakly Coupled vs Nonlinear 8-Band MEG GIM FC & Gap-Junction Sweep (Figs. 8–9)
#
# - **Fig. 8** compares **epoch-averaged GIM FC** (`1.0 s` Hanning, 50% overlap, unnormalized `[0, 1]` scale with shared 98th-percentile `vmax`) across all 8 non-overlapping MEG bands (`Low γ` set to `35–50 Hz`) between $k_{\mathrm{ext}} = 0.2$ and $k_{\mathrm{ext}} = 0.5$ (25 s runs, 5 s burn-in).
# - **Fig. 9** explicitly invokes `backend.sweep(ns_base, 400000, ...)` (`20 s` at `dt = 0.05 ms`, `monitor_period = 80` → `250 Hz` exact output) across three $(\kappa_v^{EE}, \kappa_v^{II})$ gap-junction pairs.

# %%
sim_k02 = fr.run_qif_sim(dk68, sim_len_ms=25000.0, k_ext=0.2, kv_ee=0.01, kv_ii=0.025)
sim_k05 = fr.run_qif_sim(dk68, sim_len_ms=25000.0, k_ext=0.5, kv_ee=0.01, kv_ii=0.025)
fs_8 = 1.0 / float(np.median(np.diff(sim_k05["t_s"])))
burn_8 = int(5.0 * fs_8)
gim_hopf = [compute_gim_matrix(sim_k02["R_e"][burn_8:], fs=fs_8, fmin=lo, fmax=min(hi, 0.49 * fs_8)) for _, lo, hi in fr.MEG_BANDS]
gim_nl = [compute_gim_matrix(sim_k05["R_e"][burn_8:], fs=fs_8, fmin=lo, fmax=min(hi, 0.49 * fs_8)) for _, lo, hi in fr.MEG_BANDS]

ns_sw, ic_sw = fr.build_qif_mosaic(dk68, k_ext=0.5, kv_ee=0.01, kv_ii=0.025, dt=0.05, tavg_period=4.0)
sw = backend.sweep(
    ns_sw, 400000,
    params={"model.kv_ee": np.array([0.01, 0.03, 0.05]), "model.kv_ii": np.array([0.025, 0.075, 0.125])},
    grid=False, initial_states=[ic_sw], n_workers=3, monitor_period=80,
)
fs_sw = 1000.0 / float(np.median(np.diff(sw.times))) if (sw.times is not None and len(sw.times) > 1) else 250.0
stride = max(1, int(round(fs_sw / 250.0)))
fs_eff = fs_sw / stride
burn_sw = int(4.0 * fs_eff)
sweep_fcs = [compute_gim_matrix(sw.tavg["ctx"][k, ::stride, 0, :, 0][burn_sw:], fs=fs_eff, fmin=8.0, fmax=15.0) for k in range(3)]
hn_res = {"gim_hopf": gim_hopf, "gim_nl": gim_nl, "sweep_fcs": sweep_fcs, "sweep_dur_s": 20.0, "sweep_fs_hz": fs_eff}
print(f"Gap-junction sweep: {hn_res['sweep_dur_s']:g} s at effective fs = {fs_eff:.1f} Hz | 98th pct α-GIM: {[round(float(np.percentile(m, 98)), 3) for m in sweep_fcs]}")
fig_8 = fr.plot_fig8_meg_bands(hn_res)
plt.show()

# %%
fig_9 = fr.plot_fig9_gap_sweep(hn_res)
plt.show()

# %% [markdown]
# ## 6. Benchmark Against TVB's Phenomenological `JansenRit` Model (Fig. 10)
#
# We explicitly construct TVB's built-in `JansenRit` model (`mu=0.22`, classic `SigmoidalJansenRit(a=10.0)` coupling on `y1 - y2`, `nsig=1e-4` on `y3, y4`, illustrative demo parameters rather than verified Ref. [35] values) on the identical 68-node delayed connectome (`16 s` total / `14 s` post-burn-in, `HeunStochastic`, `dt = 0.5 ms`, `250 Hz` `TemporalAverage`) and compare epoch-averaged GIM FC patterns against `NextGenQIFGapExpr` (`25 s` / `20 s` post-burn-in) across $\delta$, $\alpha$, low-$\beta$, and mid-$\gamma$ bands (empirical MEG FC is not bundled).

# %%
nsig_jr = np.array([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.0])[:, None, None]
jr_sn = Subnetwork(
    name="jr",
    model=models.JansenRit(mu=np.array([0.22])),
    scheme=integrators.HeunStochastic(dt=0.5, noise=integrators.noise.Additive(nsig=nsig_jr, noise_seed=42)),
    nnodes=w_dk.shape[0],
    monitors=[monitors.TemporalAverage(period=4.0)],
)
jr_sn.projections = [
    intra(jr_sn, ["y1", "y2"], "y1", weights=w_dk, lengths=dk68["lengths_mm"], cv=dk68["speed_m_s"], coupling=SigmoidalJansenRit(a=10.0))
]
jr_sim = Simulator(nets=NetworkSet(subnets=[jr_sn]).configure(), simulation_length=16000.0, backend="cpp").configure()
ic_jr = np.zeros((6, w_dk.shape[0], 1), dtype=np.float32)
ic_jr[1, :, 0] = np.random.default_rng(42).uniform(0.0, 5.0, w_dk.shape[0])
jr_sim.run(initial_conditions=[ic_jr])
t_jr_ms, y_jr = jr_sim.local_results["jr"][0]
sig_jr = y_jr[:, 1, :, 0] - y_jr[:, 2, :, 0]
jr_fcs = [compute_gim_matrix(sig_jr[500:], fs=250.0, fmin=lo, fmax=min(hi, 122.5)) for _, lo, hi in fr.MEG_BANDS]
jr_res = {"t_s": t_jr_ms / 1000.0, "sig": sig_jr, "fcs": jr_fcs, "backend": jr_sim.backend}
print(f"JansenRit backend: {jr_res['backend']} | post-burn-in shape: {sig_jr[500:].shape}")
fig_10 = fr.plot_fig10_jr(jr_res, hn_res["gim_nl"])
plt.show()
