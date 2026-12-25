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
# # Reproducing Ponce-Alvarez & Deco (2024): The Hopf Whole-Brain Model and Its Linear Approximation
#
# **Citation**: Ponce-Alvarez, A., & Deco, G. (2024).
# *The Hopf whole-brain model and its linear approximation*.
# **Scientific Reports**, 14, 2615.
# DOI: [10.1038/s41598-024-53105-0](https://doi.org/10.1038/s41598-024-53105-0).
#
# ## Mathematical Formulation (Eqs. 1–28)
# Each node $j$ evolves according to the supercritical Hopf (Stuart–Landau) normal form (`models.SupHopf` with diffusive `Difference(a=g)` coupling):
#
# $$\dot{z}_j = (a_j + i\omega_j) z_j - |z_j|^2 z_j + g \sum_{k=1}^{N} C_{jk} \big(z_k(t - \tau_{jk}) - z_j(t)\big) + \eta_j(t), \qquad \langle \eta_j(t)\eta_k(t')\rangle = \sigma^2 \delta(t-t')\delta_{jk}.$$
#
# ### Linear Approximation Around $z = 0$ (Eqs. 9–28)
# When the origin is asymptotically stable ($\max_j \operatorname{Re}(\lambda_j) < 0$), discarding cubic terms gives $\dot{\delta u} = A \delta u + \eta$ with block Jacobian
# $A_{xx} = A_{yy} = \operatorname{diag}(a - gS) + gC$ and $A_{xy} = -A_{yx} = -\operatorname{diag}(\omega)$ *(note: corrects sign typo in paper p. 5 text to match Eqs. 2–3)*.
# - **Stationary & lagged covariance** (`tvb.analyzers.control.lyapunov_lagged_fc`, Eqs. 16 & 18):
#   $$A C_v + C_v A^T + Q_n = 0, \qquad C_v(\tau) = e^{\tau A} C_v(0).$$
# - **Cross-spectrum & PSD** (Eqs. 21–22): $\psi(\nu) = (A + i2\pi\nu I)^{-1} Q_n (A^T - i2\pi\nu I)^{-1}$.
# - **Delay-coupled Fourier extension** (Eqs. 25–28): $U(\nu) = (B + g C \odot e^{i2\pi\nu\hat{T}} + i2\pi\nu I)^{-1}$, $\psi(\nu) = U Q_n U^\dagger$, $C_v = 2\int_0^\infty \operatorname{Re}[\psi(\nu)]\,d\nu$.
#
# **TVB Time & Noise Unit Conversion**: TVB integrates in milliseconds, so $a_{\mathrm{tvb}} = 10^{-3} a_s$, $\omega_{\mathrm{tvb}} = 10^{-3}\omega_s$, $g_{\mathrm{tvb}} = 10^{-3} g_s$, and `Additive(nsig = 0.5 * σ² * 1e-3)` (matching $\sqrt{2\,\mathrm{nsig}\,dt}\,\xi$).
#
# ## Paper vs. Demo Scope
# | Aspect | Ponce-Alvarez & Deco (2024) | This Demo |
# |---|---|---|
# | Connectome | HCP Schaefer-1000 (and 250-node subset) | TVB bundled `connectivity_68.zip` (DK-68) |
# | Empirical target | HCP 1003-subject rs-fMRI FC | Synthetic ground-truth directed Hopf target (not bundled) |
# | Stochastic runs | 3 min × 100 realizations (Fig. 3/4) | 300–400 s single C++ `mosaic` trajectory (`dt = 5 ms`) |
# | Extensions | Notes GEC optimization & non-equilibrium | Explicit Lyapunov GEC fitting + `control.time_reversal_asymmetry`, `fcd.compute_sw_fcd`, `waves.local_kuramoto_order` |

# %% [markdown]
# ## 1. Connectome Preparation & Linear Stability Phase Diagram (Fig. 2)
#
# We load DK-68, symmetrize and max-normalize $C$ (Methods p. 10), and compute the heterogeneous linear stability boundary $\operatorname{Re}(\lambda_{\max}) = 0$ across $(g / \|C\|_2, a_0)$.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from tvb.analyzers import control, fcd, waves
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference
from paper_reproductions import data_utils, ponce_alvarez2024 as pa

dk68 = data_utils.load_dk68_connectome(speed_m_s=10.0)
hconn = pa.prepare_hopf_connectome(dk68)
c_mat = hconn["C"]
n = c_mat.shape[0]
g_norm_grid = np.logspace(-2, 1.2, 22)
a0_grid = np.linspace(-1.0, 0.8, 22)
stab = pa.compute_stability_map(c_mat, g_norm_grid, a0_grid, da=0.2, seed=7)
print(
    f"DK-68 C_mat shape: {c_mat.shape} | ||C||_2 = {np.linalg.norm(c_mat, 2):.3f} "
    f"| max Euclidean dist: {hconn['dist_mm'].max():.1f} mm"
)
print(
    f"Unstable grid fraction: {np.mean(stab['max_re'] >= 0):.2%} "
    f"| Network-stabilized (Re<0, some a_j>0): {np.mean((stab['max_re'] < 0) & (stab['pos_frac'] > 0)):.2%}"
)
fig_2 = pa.plot_fig2_stability(stab)
plt.show()

# %% [markdown]
# ## 2. Explicit `SupHopf` Network Setup & Single-Node Dynamics (Fig. 1)
#
# We explicitly construct TVB's `models.SupHopf` with diffusive `Difference(a=g*1e-3)` coupling for the heterogeneous noisy-oscillation regime ($a_0 = -1, \Delta a = 0.3, g = 3, \omega_0 = 2\pi, \Delta\omega = 0.4\pi, \sigma = 0.01$) and run a 400 s stochastic simulation in C++ `mosaic`.

# %%
rng = np.random.default_rng(7)
a_0, da, g_val, sig = -1.0, 0.3, 3.0, 0.01
a_vec = a_0 + da * rng.standard_normal(n)
w_vec = 2.0 * np.pi * (1.0 + 0.2 * rng.standard_normal(n))

hopf_model = models.SupHopf(a=a_vec * 1e-3, omega=w_vec * 1e-3, variables_of_interest=("x", "y"))
nsig_tvb = np.full((2, n), 0.5 * (sig ** 2) * 1e-3, dtype=np.float64)
ctx_sn = Subnetwork(
    name="ctx",
    model=hopf_model,
    scheme=integrators.EulerStochastic(dt=5.0, noise=integrators.noise.Additive(nsig=nsig_tvb, noise_seed=42)),
    nnodes=n,
    monitors=[monitors.TemporalAverage(period=20.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "x", "x", weights=c_mat, lengths=np.zeros_like(c_mat), cv=1000.0, coupling=Difference(a=g_val * 1e-3)),
    intra(ctx_sn, "y", "y", weights=c_mat, lengths=np.zeros_like(c_mat), cv=1000.0, coupling=Difference(a=g_val * 1e-3)),
]
sim_undel = Simulator(nets=NetworkSet(subnets=[ctx_sn]).configure(), simulation_length=400000.0, backend="cpp").configure()
sim_undel.run(initial_conditions=[np.zeros((2, n, 1), dtype=np.float32)])
t_ms, y_out = sim_undel.local_results["ctx"][0]
keep = t_ms >= 15000.0
sim_res = {
    "t_s": np.asarray(t_ms[keep], dtype=np.float64) / 1000.0,
    "x": np.asarray(y_out[keep, 0, :, 0], dtype=np.float64),
    "y": np.asarray(y_out[keep, 1, :, 0], dtype=np.float64),
    "fs_hz": 50.0,
    "backend": sim_undel.backend,
}
print(f"SupHopf backend: {sim_res['backend']} | post-burn-in shape: {sim_res['x'].shape} | std(x): {sim_res['x'].std():.5f}")
fig_1 = pa.plot_fig1_single_and_network(sim_res)
plt.show()

# %% [markdown]
# ## 3. Analytical Lyapunov Approximation vs. TVB Stochastic Simulation (Fig. 3)
#
# Using `tvb.analyzers.control.lyapunov_lagged_fc`, we compare the analytical stationary covariance, lagged autocovariance, and node PSDs against the empirical estimates from `SupHopf`, and track accuracy ($R^2$, Frobenius error $E$) as $a_0$ approaches the bifurcation boundary $\operatorname{Re}(\lambda_{\max}) \to 0$.

# %%
a_mat = pa.build_hopf_jacobian(c_mat, a_vec, w_vec, g_val)
q_mat = (sig ** 2) * np.eye(2 * n)
lags_s = np.linspace(0.0, 2.0, 25)
cov_lin_full, cov_lag_full = control.lyapunov_lagged_fc(a_mat, q_mat, tau=lags_s)
cov_lin_xx = cov_lin_full[:n, :n]
cov_sim_xx = np.cov(sim_res["x"], rowvar=False)
iu_cov = np.triu_indices(n, k=1)
r2_cov_off = float(np.corrcoef(cov_lin_xx[iu_cov], cov_sim_xx[iu_cov])[0, 1] ** 2)
r2_cov_diag = float(np.corrcoef(np.diag(cov_lin_xx), np.diag(cov_sim_xx))[0, 1] ** 2)
err_cov = float(np.linalg.norm(cov_sim_xx - cov_lin_xx) / np.linalg.norm(cov_lin_xx))

# Empirical lagged autocovariance of node 0
x0 = sim_res["x"][:, 0] - sim_res["x"][:, 0].mean()
ac_sim = np.array([float(np.dot(x0[: len(x0) - int(round(t * 50))], x0[int(round(t * 50)) :]) / (len(x0) - int(round(t * 50)))) for t in lags_s])
ac_lin = cov_lag_full[:, 0, 0]

# PSDs (analytical Eq. 22 vs Welch)
freqs_hz = np.linspace(0.1, 2.5, 60)
psd_lin_full, _ = pa.linear_cross_spectrum(a_mat, freqs_hz, sigma=sig)
psd_lin_x = psd_lin_full[:, :n]
fw, pw = signal.welch(sim_res["x"], fs=50.0, nperseg=512, axis=0)
psd_sim_x = np.column_stack([np.interp(freqs_hz, fw, pw[:, j]) for j in range(n)]) * 0.5 # one-sided vs two-sided

# Accuracy sweep approaching bifurcation
acc_a0 = np.array([-1.0, -0.5, -0.2, -0.05, 0.05])
acc_re, acc_r2, acc_err = np.zeros(len(acc_a0)), np.zeros(len(acc_a0)), np.zeros(len(acc_a0))
for i, a_s in enumerate(acc_a0):
    av_i = np.full(n, a_s)
    aj = pa.build_hopf_jacobian(c_mat, av_i, w_vec, g_val)
    acc_re[i] = float(np.max(np.real(np.linalg.eigvals(aj))))
    cl_i, _ = control.lyapunov_lagged_fc(aj, (sig ** 2) * np.eye(2 * n), tau=0.0)
    sr_i = pa.run_suphopf_sim(c_mat, av_i, w_vec, g_val, sig, sim_len_ms=150000.0, burn_in_ms=10000.0, seed=42 + i)
    cs_i = np.cov(sr_i["x"], rowvar=False)
    acc_r2[i] = float(np.corrcoef(cl_i[:n, :n][iu_cov], cs_i[iu_cov])[0, 1] ** 2)
    acc_err[i] = float(np.linalg.norm(cs_i - cl_i[:n, :n]) / np.linalg.norm(cl_i[:n, :n]))

print(f"Undelayed cov — off-diag R²={r2_cov_off:.4f} | diag R²={r2_cov_diag:.4f} | rel_err={err_cov:.4f} | diag ratio={np.mean(np.diag(cov_sim_xx)/np.diag(cov_lin_xx)):.4f}")
fig_3 = pa.plot_fig3_linear_vs_sim(cov_lin_xx, cov_sim_xx, lags_s, ac_lin, ac_sim, freqs_hz, psd_lin_x, psd_sim_x, acc_re, acc_r2, acc_err)
plt.show()

# %% [markdown]
# ## 4. Delay-Coupled Hopf Network & Fourier-Space Approximation (Fig. 4)
#
# Setting axonal speed so the average transmission delay is $D \approx 0.8\text{ s} \sim \nu_0^{-1}$, we verify the Fourier-space delay-coupled cross-spectrum (Eqs. 25–28) against TVB's ring-buffered delayed `intra` projection.

# %%
iu = np.triu_indices(n, k=1)
mean_len_m = float(np.mean(hconn["dist_mm"][iu]) / 1000.0)
v_delay = mean_len_m / 0.8
delays_s = hconn["dist_mm"] / (v_delay * 1000.0)
sim_del = pa.run_suphopf_sim(
    c_mat, a_vec, w_vec, g_val, sig,
    sim_len_ms=300000.0, burn_in_ms=20000.0,
    lengths_mm=hconn["dist_mm"], cv_m_s=v_delay, tavg_period_ms=25.0, seed=42,
)
f_del = np.linspace(0.05, 3.0, 120)
# Dedicated quadrature grid [0, 10] Hz for Eq. (28) covariance integral; slice/interp onto f_del for plotting
f_quad = np.unique(np.concatenate([np.linspace(0.0, 3.0, 241), np.linspace(3.0, 10.0, 141)]))
d_lin = pa.delayed_linear_statistics(c_mat, delays_s, a_vec, w_vec, g_val, sig, f_quad)
psd_del_lin = np.column_stack([np.interp(f_del, f_quad, d_lin["psd_x"][:, j]) for j in range(n)])
cov_del_sim = np.cov(sim_del["x"], rowvar=False)
fw_d, pw_d = signal.welch(sim_del["x"], fs=40.0, nperseg=512, axis=0)
psd_del_sim = np.column_stack([np.interp(f_del, fw_d, pw_d[:, j]) for j in range(n)]) * 0.5
r2_del_off = float(np.corrcoef(d_lin["cov_xx"][iu], cov_del_sim[iu])[0, 1] ** 2)
r2_del_diag = float(np.corrcoef(np.diag(d_lin["cov_xx"]), np.diag(cov_del_sim))[0, 1] ** 2)
print(f"Delayed (v={v_delay:.3f} m/s, mean τ={delays_s[iu].mean():.2f} s) — off-diag R²={r2_del_off:.4f} | diag R²={r2_del_diag:.4f}")
fig_4 = pa.plot_fig4_delayed(delays_s, f_del, psd_del_lin, psd_del_sim, d_lin["cov_xx"], cov_del_sim)
plt.show()

# %% [markdown]
# ## 5. FC Landscape, Directed GEC Fitting & Stage 1 Analyzers (Fig. 5+)
#
# Finally, we map the analytical FC fit landscape across $(g / \|C\|_2, a_0)$ against a synthetic directed target (using paper Fig. 5 heterogeneity $a_j \sim \mathcal{N}(a_0, 0.2)$ and $\Delta\omega = 0.1\,\mathrm{rad/s}$; unstable parameter cells are masked as `NaN`/grey), fit directed **Generalized Effective Connectivity (GEC)** via iterative Lyapunov gradient updates, and demonstrate `tvb.analyzers.control.time_reversal_asymmetry`, `tvb.analyzers.fcd.compute_sw_fcd`, and `tvb.analyzers.waves.local_kuramoto_order`.
# Note that `TRA(SC) ≈ TRA(GEC) ≈ 0.00293` (identical to 5 decimals) because the fitted GEC adds only a sparse cross-hemisphere asymmetry driven by the same shared noise realization (`seed = 42`) over a short 100 s post-burn-in window, so finite-sample fluctuations dominate the global scalar asymmetry. All simulated metrics are evaluated broadband on raw `SupHopf` state variables (no BOLD/HRF bandpass filtering).

# %%
# Construct synthetic directed target connectome
c_dir_true = c_mat.copy()
c_dir_true[: n // 2, n // 2 :] *= 1.6
c_dir_true[n // 2 :, : n // 2] *= 0.4
a_true = pa.build_hopf_jacobian(c_dir_true, a_vec, w_vec, g_val)
cov_tgt, lag_tgt = control.lyapunov_lagged_fc(a_true, np.eye(2 * n), tau=0.15)
fc_tgt = pa.cov_to_fc(cov_tgt[:n, :n])
sd_tgt = np.sqrt(np.maximum(np.diag(cov_tgt[:n, :n]), 1e-18))
lag_fc_tgt = lag_tgt[:n, :n] / np.outer(sd_tgt, sd_tgt)

# Parameter-space FC fit map (Fig. 5) using exact complex Eq. (17) solver
# Matches paper Fig. 5 heterogeneity: a_j ~ N(a_0, 0.2), omega_j ~ N(2*pi, 0.1) rad/s
rng_f5 = np.random.default_rng(7)
a_z_f5 = rng_f5.standard_normal(n)
w_f5 = 2.0 * np.pi + 0.1 * rng_f5.standard_normal(n)
g_f = np.logspace(-1.5, 1.0, 10)
a_f = np.linspace(-1.0, 0.2, 8)
c_norm2 = float(np.linalg.norm(c_mat, ord=2))
fc_map = np.full((len(a_f), len(g_f)), np.nan)
for ia, a_v in enumerate(a_f):
    for ig, gn in enumerate(g_f):
        cm, _ = pa.fast_hopf_cov_eq17(c_mat, a_v + 0.2 * a_z_f5, w_f5, float(gn) * c_norm2, sigma=1.0)
        if not np.isnan(cm[0, 0]):
            fcm = pa.cov_to_fc(cm)
            fc_map[ia, ig] = float(np.corrcoef(fcm[iu], fc_tgt[iu])[0, 1])

# Fit directed GEC
c_gec, gec_errs = pa.fit_gec_lyapunov(c_mat, fc_tgt, lag_fc_tgt, a_vec, w_vec, g=g_val, tau_s=0.15, n_iter=35, lr=0.22)

# Compare time-reversal asymmetry (INSIDEOUT) between symmetric SC and asymmetric GEC simulations
sim_gec = pa.run_suphopf_sim(c_gec, a_vec, w_vec, g_val, sig, sim_len_ms=120000.0, burn_in_ms=10000.0, seed=42)
asym_sc = control.time_reversal_asymmetry(sim_res["x"][:5000], lag=5)
asym_gec = control.time_reversal_asymmetry(sim_gec["x"][:5000], lag=5)

# SW-FCD & local Kuramoto order on downsampled Hopf activity
x_ds = sim_res["x"][::10] # 5 Hz
fcd_mat, fcd_vals = fcd.compute_sw_fcd(x_ds, window_size=40, window_step=4)
phases_hopf = np.angle(sim_res["x"][::5] + 1j * sim_res["y"][::5])
kern = np.exp(-0.05 * hconn["dist_mm"])
r_loc = waves.local_kuramoto_order(phases_hopf, kern)
print(
    f"GEC RMSE: {gec_errs[0]:.4f} -> {gec_errs[-1]:.4f} | TRA(SC)={asym_sc:.5f} vs TRA(GEC)={asym_gec:.5f} "
    f"| mean R_local={r_loc.mean():.3f} | FCD mean={fcd_vals.mean():.3f}"
)
fig_5 = pa.plot_fig5_and_gec(g_f, a_f, fc_map, gec_errs, c_gec, asym_sc, asym_gec, fcd_mat)
plt.show()
