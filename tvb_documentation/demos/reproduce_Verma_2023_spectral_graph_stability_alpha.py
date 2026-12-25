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
# # Reproducing Verma et al. (2023): Stability and Dynamics of the Spectral Graph Model
#
# **Citation**: Verma, P., Nagarajan, S., & Raj, A. (2023). *Stability and dynamics of a spectral
# graph model of brain oscillations.* **Network Neuroscience**, 7(1), 48–72.
# DOI: [10.1162/netn_a_00263](https://doi.org/10.1162/netn_a_00263) (CC-BY 4.0).
# **Code & Data**: [Raj-Lab-UCSF/spectrome-stability](https://github.com/Raj-Lab-UCSF/spectrome-stability) (MIT).
#
# ## Mathematical Formulation (`network_transfer.py`)
# Given a structural connectome $C$ and tract-length matrix $D$ (mm) with axonal conduction speed $v$ (m/s),
# the delayed complex graph Laplacian is
#
# $$\mathcal{L}(s) = I - \alpha\,\mathrm{diag}\!\left((d_r d_c)^{-1/2}\right)\left(C \odot e^{-sT}\right), \qquad T_{jk} = 10^{-3}\frac{D_{jk}}{v},$$
#
# with eigenvalues $\lambda_k(s)$. Coupling each eigenmode with the second-order excitatory impulse response
# $F_e(s) = (\tau_e s + 1)^{-2}$ yields the delayed characteristic quasi-polynomial:
#
# $$q_k(s) = s + \frac{1}{\tau_C} F_e(s)\,\lambda_k(s) = 0.$$
#
# Roots $s = \sigma + i\omega$ classify the brain into **damped** ($\sigma < 0$), **critical** ($\sigma = 0$),
# and **unstable** ($\sigma > 0$) regimes. For the default dominant connectome mode ($\mu_{\mathrm{dom}} \approx 0.99$),
# the first crossing at $\alpha \approx 1/\mu_{\mathrm{dom}} \approx 1.01$ is a **real-pole (DC / saddle-node) divergence**
# independent of $\tau_e$ and $v$, while delayed oscillatory eigenmodes remain damped near 6–10 Hz unless
# lower $\tau_C$ or stronger delay pushes a complex conjugate pair across $\mathrm{Re}(s)=0$ first.
#
# ## Paper vs. Demo Scope
# | Aspect | Verma et al. (2023) | This Demo |
# |---|---|---|
# | Structural connectome | HCP template `mean80_fibercount.csv` / `mean80_fiberlength.csv` | **Exact same CSV files** (cached from `spectrome-stability`) |
# | Stability analysis | Analytical eigenmode characteristic equation in `s`-plane | Multi-seed complex root solver over $(\alpha, \tau_e)$ and $(\alpha, v)$ |
# | TVB Jacobian check | Custom Python stability scripts | **TVB `LinearizedMoments.network_jacobian`** on exact 3rd-order `ExprModel` (`SgmEI`, 5 states) |
# | Time-domain verification | Numerical DDE integration | **TVB C++ `nb.sweep`** over $(\alpha, \tau_e)$ (exact 3rd-order SGM ODE) and coupled $(\tau_i, g_{ee})$ with axonal delays |
# | Dynamic tracking | Time-varying MEG parameter tracking | Synthetic $\alpha(t)$ crossing the **Hopf-critical alpha regime ($\mu_{\min}$)** and **DC real-pole ($\mu_{\mathrm{dom}}$)** boundary |

# %% [markdown]
# ## 1. Load HCP Template Connectome & Evaluate Emergent Alpha Resonance

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import verma2023 as v23

data = v23.load_verma2023_data(synthetic=False)
sc = np.asarray(data["sc"], dtype=np.float64)
dist_mm = np.asarray(data["dist_mm"], dtype=np.float64)
adj = v23.normalized_adjacency(sc)
mean_len_mm = float(np.mean(dist_mm[sc > 0]))
mean_delay_s = float(data["mean_delay_s"])

eig_adj = np.linalg.eigvals(adj)
mu_dom = float(np.max(eig_adj.real))
mu_min = float(np.min(eig_adj.real))
print(
    f"Loaded verma2023 (synthetic={data['is_synthetic']}): SC={sc.shape} | "
    f"mean length={mean_len_mm:.1f} mm | mean delay={mean_delay_s*1e3:.1f} ms | "
    f"mu_dom={mu_dom:.3f} | mu_min={mu_min:.3f}"
)

freqs_hz = np.linspace(1.0, 40.0, 50)
params = dict(v23.DEFAULT_PARAMS)
psd_macro = v23.sgm_spectrum(sc, dist_mm, freqs_hz, params, macro_only=True)
psd_full = v23.sgm_spectrum(sc, dist_mm, freqs_hz, params, macro_only=False)
print(
    f"Frobenius SGM spectrum — Macro-only peak={freqs_hz[int(np.argmax(psd_macro))]:.1f} Hz | "
    f"Full SGM peak={freqs_hz[int(np.argmax(psd_full))]:.1f} Hz"
)

# %% [markdown]
# ## 2. Eigenmode Delay-Characteristic Stability Bounds & TVB `LinearizedMoments.network_jacobian`
#
# We solve the delayed quasi-polynomial $q_k(s) = 0$ across $(\alpha, \tau_e)$ and $(\alpha, v)$, and compare
# directly against TVB's `LinearizedMoments.network_jacobian` applied to the **exact 3rd-order macroscopic SGM**
# `ExprModel` (`SgmEI`: 5 states `xe, ve, ae, xi, vi`, zero-delay limit) on the same 86-ROI normalized connectome.
# For the **dominant positive mode** ($\mu_{\mathrm{dom}} = 0.988$), the first crossing at $\alpha_c \approx 1/\mu_{\mathrm{dom}} \approx 1.01$
# is a **real-pole (DC) divergence**; meanwhile, the **anti-phase negative mode** ($\mu_{\min} = -0.793$) undergoes a
# **Hopf bifurcation in the alpha band (~9.5–10.2 Hz)** near $\alpha_H \approx 0.39$ at the exact same default parameters!

# %%
alpha_vals = np.linspace(0.2, 1.35, 14)
tau_e_vals = np.linspace(0.008, 0.032, 10)
speed_vals = np.linspace(2.0, 12.0, 10)

mu_probe = np.sort(np.concatenate([np.sort(eig_adj.real)[:1], np.sort(eig_adj.real)[-5:]]))
poles_by_alpha = {
    al: v23.solve_mode_poles(mu_probe, al, params["tau_e"], params["tauC"], mean_delay_s)
    for al in (0.35, 0.50, 0.85, 1.15)
}
max_re_te, freq_te = v23.compute_stability_grid(mu_dom, alpha_vals, tau_e_vals, params["tauC"], mean_delay_s)
max_re_spd, freq_spd = v23.compute_speed_stability_grid(
    mu_dom, alpha_vals, speed_vals, mean_len_mm, params["tau_e"], params["tauC"]
)
# Hopf-critical alpha regime check on the anti-phase negative eigenmode (mu_min)
p_hopf_lo = v23.solve_mode_poles(np.array([mu_min]), 0.35, params["tau_e"], params["tauC"], mean_delay_s)[0]
p_hopf_hi = v23.solve_mode_poles(np.array([mu_min]), 0.50, params["tau_e"], params["tauC"], mean_delay_s)[0]
print(
    f"Hopf-critical alpha regime (mu_min={mu_min:.3f}, tau_d={mean_delay_s*1e3:.1f} ms): "
    f"alpha=0.35 -> Re={p_hopf_lo.real:+.2f} s^-1 ({abs(p_hopf_lo.imag)/(2*np.pi):.1f} Hz) | "
    f"alpha=0.50 -> Re={p_hopf_hi.real:+.2f} s^-1 ({abs(p_hopf_hi.imag)/(2*np.pi):.1f} Hz)"
)
alpha_jac = np.linspace(0.2, 1.35, 6)
tau_e_jac = np.linspace(0.008, 0.032, 5)
jac_max_re = v23.tvb_jacobian_stability_map(
    adj, tau_e_jac, alpha_jac, tau_i_s=params["tau_i"], tau_c_s=params["tauC"]
)

print(
    f"Delayed SGM unstable frac (mu_dom, tau_e, alpha): {(max_re_te > 0).mean():.2%} | "
    f"median freq near boundary: {np.median(freq_te[np.abs(max_re_te) < 5.0]):.1f} Hz"
)
print(
    f"TVB 3rd-order network_jacobian unstable frac (zero-delay): {(jac_max_re > 0).mean():.2%} | "
    f"Re(lambda) range: [{jac_max_re.min():.1f}, {jac_max_re.max():.1f}] s^-1"
)

fig_stab = v23.plot_poles_and_phase(
    poles_by_alpha, alpha_vals, tau_e_vals, max_re_te, freq_te, speed_vals, max_re_spd, jac_max_re
)
plt.show()

# %% [markdown]
# ## 3. Visible TVB Model Setup & Delayed `nb.sweep` over $(\tau_e, \tau_i, \alpha, g_{ee})$
#
# We construct the exact **3rd-order macroscopic SGM ODE** (`SgmEI`, 5 states `xe, ve, ae, xi, vi`) on the 86-ROI connectome with axonal conduction delays (`cv = 5.0 m/s`) and `HeunDeterministic(dt = 0.25 ms)`.
# A spatially heterogeneous initial condition excites both the uniform mode ($\mu_{\mathrm{dom}}$) and the **anti-phase ~9.8 Hz Hopf alpha mode** ($\mu_{\min}$), so node-averaged Welch PSDs in `nb.sweep` directly match `sgm_spectrum`!
# In the companion `(tau_i, g_ee)` sensitivity sweep, we set **nonzero `g_ei = 0.05` and `g_ii = 0.05`** (ms⁻¹ units) so `tau_i` actively couples into excitatory dynamics and modulates stability.

# %%
# Exact 3rd-order macroscopic SGM ODE shared with tvb_jacobian_stability_map above
sgm_cls = v23.build_sgm_local_expr_model()
sgm_model = sgm_cls(
    tau_e=np.array([15.0]),
    tau_i=np.array([20.0]),
    tau_c=np.array([12.0]),
    g_ee=np.array([0.0]),
    g_ei=np.array([0.0]),
    g_ii=np.array([0.0]),
    alpha=np.array([0.50]),
    c_drive=np.array([0.0]),
)
sn = Subnetwork(
    name="ctx",
    model=sgm_model,
    scheme=integrators.HeunDeterministic(dt=0.25),
    nnodes=sc.shape[0],
)
sn.projections = [
    intra(sn, "xe", "xe", weights=adj, lengths=dist_mm, cv=params["speed"], coupling=Linear(a=1.0)),
]
nets = NetworkSet(subnets=[sn]).configure()

alpha_sw = np.linspace(0.25, 1.15, 5)
tau_e_sw = np.linspace(8.0, 20.0, 4)
rng_ic = np.random.default_rng(42)
ic_sgm = np.zeros((5, sc.shape[0], 1), dtype=np.float32)
ic_sgm[0, :, 0] = 0.05 * rng_ic.standard_normal(sc.shape[0])

sw_main = nb.sweep(
    nets,
    simulation_length=1200.0,
    burn_in_ms=0.0,
    monitor="tavg",
    monitor_period_ms=2.0,
    initial_states=[ic_sgm],
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.alpha": alpha_sw, "ctx.tau_e": tau_e_sw},
)
traces_main = np.asarray(sw_main.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
peak_f, growth = v23.compute_trace_metrics(traces_main, fs_hz=500.0)
growth_mat = growth.reshape(len(alpha_sw), len(tau_e_sw)).T
peak_mat = peak_f.reshape(len(alpha_sw), len(tau_e_sw)).T

# Companion coupled E/I sensitivity sweep over (tau_i, g_ee) with nonzero g_ei, g_ii
sgm_coupled = sgm_cls(
    tau_e=np.array([15.0]),
    tau_i=np.array([20.0]),
    tau_c=np.array([12.0]),
    g_ee=np.array([0.05]),
    g_ei=np.array([0.05]),
    g_ii=np.array([0.05]),
    alpha=np.array([0.50]),
    c_drive=np.array([0.0]),
)
sn_coupled = Subnetwork(
    name="ctx",
    model=sgm_coupled,
    scheme=integrators.HeunDeterministic(dt=0.25),
    nnodes=sc.shape[0],
)
sn_coupled.projections = [
    intra(sn_coupled, "xe", "xe", weights=adj, lengths=dist_mm, cv=params["speed"], coupling=Linear(a=1.0)),
]
nets_coupled = NetworkSet(subnets=[sn_coupled]).configure()

tau_i_sw = np.array([12.0, 20.0, 32.0])
g_ee_sw = np.array([0.02, 0.08, 0.15])
sw_local = nb.sweep(
    nets_coupled,
    simulation_length=1200.0,
    burn_in_ms=0.0,
    monitor="tavg",
    monitor_period_ms=2.0,
    initial_states=[ic_sgm],
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.tau_i": tau_i_sw, "ctx.g_ee": g_ee_sw},
)
tr_loc = np.asarray(sw_local.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
pk_loc, gr_loc = v23.compute_trace_metrics(tr_loc, fs_hz=500.0)
gr_loc_mat = gr_loc.reshape(len(tau_i_sw), len(g_ee_sw))
print(
    f"nb.sweep 3rd-order (alpha, tau_e): {traces_main.shape[0]} runs in {sw_main.elapsed:.2f} s | "
    f"median peak={np.median(peak_mat):.1f} Hz | growth range [{growth_mat.min():.2f}, {growth_mat.max():.2f}]"
)
print(
    f"nb.sweep coupled (tau_i, g_ee; g_ei=g_ii=0.05): {tr_loc.shape[0]} runs in {sw_local.elapsed:.2f} s | "
    f"median peak={np.median(pk_loc):.1f} Hz | growth range [{gr_loc.min():.2f}, {gr_loc.max():.2f}] | "
    f"tau_i effect @ g_ee=0.02: {np.round(gr_loc_mat[:, 0], 2).tolist()}"
)

# Synthetic time-varying alpha(t) tracking across the Hopf (alpha_H~0.39) & DC (alpha_c~1.01) regimes
t_ax = np.arange(0.0, 6.0, 0.002)
alpha_sched = 0.85 + 0.45 * np.sin(2.0 * np.pi * t_ax / 5.0)
t_dyn, x_dyn, a_dyn = v23.simulate_dynamic_tracking(
    mu_dom, params["tau_e"], params["tauC"], mean_delay_s, alpha_sched
)

fig_sw = v23.plot_spectrum_and_sweep(
    freqs_hz, psd_macro, psd_full, alpha_sw, tau_e_sw * 1e-3, growth_mat, peak_mat, t_dyn, x_dyn, a_dyn
)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - Solving the exact delayed characteristic quasi-polynomial $q_k(s) = 0$ on the real 86-ROI HCP connectome
#   predicts **emergent alpha-band (~9.8 Hz) oscillations** driven by long-range excitatory delays even when
#   local cortical oscillation terms are removed (`macro_only=True`).
# - Both the dominant positive mode ($\mu_{\mathrm{dom}} = 0.988$, **DC real-pole** crossing at $\alpha_c \approx 1.01$)
#   and the anti-phase negative mode ($\mu_{\min} = -0.793$, **Hopf-critical alpha** crossing near $\alpha_H \approx 0.39$,
#   ~9.5–10.2 Hz) are captured at the default parameters (`tau_e = 15 ms, tau_C = 12 ms, v = 5 m/s`).
# - Upgrading `SgmEI` to the **exact 3rd-order macroscopic SGM ODE** (`xe, ve, ae, xi, vi`) aligns TVB's C++
#   `nb.sweep` directly with the analytical `sgm_spectrum` (Frobenius power) and reproduces the **~9.8 Hz**
#   emergent alpha peak in the time domain (damped at $\alpha = 0.25$, Hopf-growing for $\alpha \ge 0.50$).
# - Setting nonzero inhibitory coupling (`g_ei = 0.05, g_ii = 0.05` ms⁻¹) in the companion `(tau_i, g_ee)`
#   sweep couples `tau_i` into excitatory dynamics, producing a monotonic shift in growth ratio across `tau_i = 12, 20, 32 ms`.
