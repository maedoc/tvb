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
# | TVB Jacobian check | Custom Python stability scripts | **TVB `LinearizedMoments.network_jacobian`** on `ExprModel` (`SgmEI`) |
# | Time-domain verification | Numerical DDE integration | **TVB C++ `nb.sweep`** over $(\alpha, \tau_e, \tau_i, g_{ee})$ with axonal delays |
# | Dynamic tracking | Time-varying MEG parameter tracking | Synthetic $\alpha(t)$ crossing the **real-pole (DC / saddle-node)** boundary |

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
print(
    f"Loaded verma2023 (synthetic={data['is_synthetic']}): SC={sc.shape} | "
    f"mean length={mean_len_mm:.1f} mm | mean delay={mean_delay_s*1e3:.1f} ms | "
    f"dominant Re(mu)={mu_dom:.3f}"
)

freqs_hz = np.linspace(1.0, 40.0, 50)
params = dict(v23.DEFAULT_PARAMS)
psd_macro = v23.sgm_spectrum(sc, dist_mm, freqs_hz, params, macro_only=True)
psd_full = v23.sgm_spectrum(sc, dist_mm, freqs_hz, params, macro_only=False)
print(
    f"Macro-only peak={freqs_hz[int(np.argmax(psd_macro))]:.1f} Hz | "
    f"Full SGM peak={freqs_hz[int(np.argmax(psd_full))]:.1f} Hz"
)

# %% [markdown]
# ## 2. Eigenmode Delay-Characteristic Stability Bounds & TVB `LinearizedMoments.network_jacobian`
#
# We solve the delayed quasi-polynomial $q_k(s) = 0$ across $(\alpha, \tau_e)$ and $(\alpha, v)$, and compare
# directly against TVB's `LinearizedMoments.network_jacobian` applied to a 4-state `ExprModel` (`SgmEI`)
# on the same 86-ROI normalized connectome.

# %%
alpha_vals = np.linspace(0.2, 1.35, 14)
tau_e_vals = np.linspace(0.008, 0.032, 10)
speed_vals = np.linspace(2.0, 12.0, 10)

mu_top = np.sort(eig_adj.real)[-6:]
poles_by_alpha = {
    al: v23.solve_mode_poles(mu_top, al, params["tau_e"], params["tauC"], mean_delay_s)
    for al in (0.40, 0.70, 0.95, 1.20)
}
max_re_te, freq_te = v23.compute_stability_grid(mu_dom, alpha_vals, tau_e_vals, params["tauC"], mean_delay_s)
max_re_spd, freq_spd = v23.compute_speed_stability_grid(
    mu_dom, alpha_vals, speed_vals, mean_len_mm, params["tau_e"], params["tauC"]
)
alpha_jac = np.linspace(0.2, 1.35, 6)
tau_e_jac = np.linspace(0.008, 0.032, 5)
jac_max_re = v23.tvb_jacobian_stability_map(adj, tau_e_jac, alpha_jac, tau_i_s=params["tau_i"])

print(
    f"Delayed SGM unstable frac (tau_e, alpha): {(max_re_te > 0).mean():.2%} | "
    f"median freq near boundary: {np.median(freq_te[np.abs(max_re_te) < 5.0]):.1f} Hz"
)
print(
    f"TVB network_jacobian unstable frac (zero-delay E/I): {(jac_max_re > 0).mean():.2%} | "
    f"Re(lambda) range: [{jac_max_re.min():.1f}, {jac_max_re.max():.1f}] s^-1"
)

fig_stab = v23.plot_poles_and_phase(
    poles_by_alpha, alpha_vals, tau_e_vals, max_re_te, freq_te, speed_vals, max_re_spd, jac_max_re
)
plt.show()

# %% [markdown]
# ## 3. Visible TVB Model Setup & Delayed `nb.sweep` over $(\tau_e, \tau_i, \alpha, g_{ee})$
#
# We construct a stock-compatible `ExprModel` (`SgmEI`) on the 86-ROI connectome with axonal conduction
# delays (`cv = 5.0 m/s`), sweep `(alpha, tau_e)` across the stability boundary, and also evaluate
# sensitivity across `(tau_i, g_ee)` using TVB's C++ `nb.sweep`.

# %%
# Unified E/I local parameters shared with tvb_jacobian_stability_map above
sgm_cls = v23.build_sgm_local_expr_model()
sgm_model = sgm_cls(
    tau_e=np.array([15.0]),
    tau_i=np.array([20.0]),
    g_ee=np.array([0.0]),
    g_ei=np.array([0.0]),
    g_ii=np.array([0.0]),
    alpha=np.array([0.50]),
    c_drive=np.array([0.0]),
)
sn = Subnetwork(
    name="ctx",
    model=sgm_model,
    scheme=integrators.EulerDeterministic(dt=0.5),
    nnodes=sc.shape[0],
)
sn.projections = [
    intra(sn, "xe", "xe", weights=adj, lengths=dist_mm, cv=params["speed"], coupling=Linear(a=1.0)),
]
nets = NetworkSet(subnets=[sn]).configure()

alpha_sw = np.linspace(0.25, 1.15, 5)
tau_e_sw = np.linspace(8.0, 20.0, 4)
ic_sgm = np.zeros((4, sc.shape[0], 1), dtype=np.float32)
ic_sgm[0, :, 0] = 0.05

sw_main = nb.sweep(
    nets,
    simulation_length=1600.0,
    burn_in_ms=0.0,
    monitor="tavg",
    monitor_period_ms=4.0,
    initial_states=[ic_sgm],
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.alpha": alpha_sw, "ctx.tau_e": tau_e_sw},
)
traces_main = np.asarray(sw_main.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
peak_f, growth = v23.compute_trace_metrics(traces_main, fs_hz=250.0)
growth_mat = growth.reshape(len(alpha_sw), len(tau_e_sw)).T
peak_mat = peak_f.reshape(len(alpha_sw), len(tau_e_sw)).T

# Companion sensitivity sweep over (tau_i, g_ee) at alpha = 0.50
sw_local = nb.sweep(
    nets,
    simulation_length=1500.0,
    burn_in_ms=0.0,
    monitor="tavg",
    monitor_period_ms=4.0,
    initial_states=[ic_sgm],
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.tau_i": np.array([12.0, 20.0, 32.0]), "ctx.g_ee": np.array([0.2, 0.45, 0.7])},
)
tr_loc = np.asarray(sw_local.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
pk_loc, gr_loc = v23.compute_trace_metrics(tr_loc, fs_hz=250.0)
print(
    f"nb.sweep (alpha, tau_e): {traces_main.shape[0]} runs in {sw_main.elapsed:.2f} s | "
    f"growth range [{growth_mat.min():.2f}, {growth_mat.max():.2f}]"
)
print(
    f"nb.sweep (tau_i, g_ee): {tr_loc.shape[0]} runs in {sw_local.elapsed:.2f} s | "
    f"median peak={np.median(pk_loc):.1f} Hz | growth range [{gr_loc.min():.2f}, {gr_loc.max():.2f}]"
)

# Synthetic time-varying alpha(t) tracking across the real-pole stability boundary (alpha_c ~= 1/mu_dom)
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
#   predicts **emergent alpha-band (~8–12 Hz) oscillations** driven by long-range excitatory delays even when
#   local cortical oscillation terms are removed (`macro_only=True`).
# - Both the analytical delayed quasi-polynomial and TVB's `LinearizedMoments.network_jacobian`
#   (summing local and coupling blocks `A0 + A_coupling`) cleanly separate damped (`Re < 0`) and unstable
#   (`Re > 0`) regimes as functions of $(\alpha, \tau_e)$.
# - At the default macroscopic parameters, the vertical boundary at $\alpha \approx 1/\mu_{\mathrm{dom}} \approx 1.01$
#   reflects a **real-pole (DC / saddle-node) instability**, while complex oscillatory eigenmodes stay damped
#   in the left-half plane; higher delay or lower $\tau_C$ shifts the oscillatory pair closer to criticality.
# - Time-domain C++ `nb.sweep` trajectories over $(\alpha, \tau_e)$ share the exact same macroscopic E/I
#   parameters (`g_ee = 0.0, g_ei = 0.0, g_ii = 0.0, tau_i = 20 ms`) as `tvb_jacobian_stability_map` over
#   1600 ms runs (`burn_in = 0 ms`, post-transient envelope growth ratio), cleanly separating damped
#   ($\alpha < \alpha_c \approx 1.01$, negative growth) from supercritical ($\alpha > \alpha_c$, positive growth)
#   regimes. (Note: in the companion `(tau_i, g_ee)` sensitivity sweep, `tau_i` decouples when `g_ei = 0.0`.)
