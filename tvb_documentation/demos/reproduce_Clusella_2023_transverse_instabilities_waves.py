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
# # Reproducing Clusella et al. (2023): Transverse Instabilities and Traveling Waves in Large-Scale Brain Networks
#
# **Citation**: Clusella, P., Deco, G., Kringelbach, M. L., Ruffini, G., & García-Ojalvo, J. (2023).
# *Complex spatiotemporal oscillations emerge from transverse instabilities in large-scale brain networks*.
# **PLOS Computational Biology**, 19(4), e1010781.
# DOI: [10.1371/journal.pcbi.1010781](https://doi.org/10.1371/journal.pcbi.1010781).
# **License**: Paper `CC-BY 4.0`. Reference repository (`pclus/transverse-instabilities`) is `GPL-3.0`;
# this demo is a **clean-room TVB implementation** using only published equations and the open 90-node `sc2017.dat` connectome.
#
# ## Mathematical Formulation
# 1. **Coupled Jansen–Rit NMMs (`models.JansenRit` + `SigmoidalJansenRit`)**:
#    $$\dot{y}_{0,i} = y_{3,i}, \quad \dot{y}_{3,i} = Aa\,S(y_{1,i}-y_{2,i}) - 2a y_{3,i} - a^2 y_{0,i},$$
#    $$\dot{y}_{1,i} = y_{4,i}, \quad \dot{y}_{4,i} = Aa\Big[p + C_2 S(C_1 y_{0,i}) + \varepsilon \sum_j W_{ij} S(y_{1,j}-y_{2,j})\Big] - 2a y_{4,i} - a^2 y_{1,i},$$
#    $$\dot{y}_{2,i} = y_{5,i}, \quad \dot{y}_{5,i} = Bb C_4 S(C_3 y_{0,i}) - 2b y_{5,i} - b^2 y_{2,i}.$$
# 2. **Next-Generation E-I PING NMM (`ExprModel.from_equations`, Eqs. 36–38 & Table 2, Fig. 7)**:
#    $$\tau \dot{r}_{e,j} = \frac{\Delta}{\pi\tau} + 2 r_{e,j} v_{e,j}, \qquad \tau \dot{v}_{e,j} = \eta_e - (\pi r_{e,j} \tau)^2 + v_{e,j}^2 + \tau\big(J_{ee} r_{e,j} - J_{ie} r_{i,j} + \varepsilon \sum_k \tilde{w}_{jk} r_{e,k}\big),$$
#    $$\tau \dot{r}_{i,j} = \frac{\Delta}{\pi\tau} + 2 r_{i,j} v_{i,j}, \qquad \tau \dot{v}_{i,j} = \eta_i - (\pi r_{i,j} \tau)^2 + v_{i,j}^2 + \tau\big(J_{ei} r_{e,j} - J_{ii} r_{i,j}\big),$$
#    with zero axonal delay, zero noise, and Table 2 parameters $\tau = 20\text{ ms}$, $\Delta = 1$, $\eta_e = 5$, $\eta_i = -5$, $J_{ee} = 5$, $J_{ei} = 12$, $J_{ii} = 0$, $J_{ie} = 18$.
#
# **TVB Unit Conversion (`1 s = 1000 ms`)**: For `JansenRit`, `a = 0.1`, `b = 0.05`, `nu_max = 0.0025`,
# `mu = p * 1e-3` ms⁻¹, `v0 = 6.0` mV, `cmax = 0.005` ms⁻¹, while coupling `ε` remains dimensionless.
# For the 4-ODE E-I PING NG-NMM, we integrate in exact dimensionless time $t' = t/\tau$ (`1 tau = 0.02 s`,
# scaled rates $\hat{r} = \tau r$ so $r\,[\text{Hz}] = \hat{r}/0.02$, coupling $\varepsilon$ unchanged)
# using deterministic zero-delay `RungeKutta4thOrderDeterministic(dt=0.0004)`.
#
# ## Paper vs. Demo Scope
# | Aspect | Clusella et al. (2023) | This Demo |
# |---|---|---|
# | Structural connectome | 90-node `data/sc2017.dat` (Deco et al., 2017) | **Exact cached `sc2017.dat`** (with synthetic fallback) |
# | MSF stability (Fig. 2) | C / GSL `floquet.c` + AUTO-07p | Clean-room Python RK4 variational Floquet MSF over row-normalized `W` |
# | Primary network (Figs. 3–5) | Custom C RK4 `JansenRit` | **Stock `models.JansenRit`** + `nb.sweep` over `ε` |
# | NG-NMM generalization (Fig. 7) | Deterministic zero-delay 4-ODE E-I PING QIF (Eq. 36, Table 2) | **Exact 4-ODE E-I PING `ExprModel`** (`RungeKutta4thOrderDeterministic`, zero delay, zero noise) + `nb.sweep` over `ε` |
# | Wave / sync metrics | Global order & Lyapunov exponents | `analyzers.phase_synchrony`, `analyzers.waves`, `analyzers.spectral` |

# %% [markdown]
# ## 1. Load `sc2017.dat`, Connectome Spectrum & Master Stability Function (Fig. 2)
#
# We cache `sc2017.dat`, inspect its row-normalized eigenvalue spectrum (so $\lambda_0 = 1$ supports the
# homogeneous synchronous state), and compute the largest Floquet exponent $\Lambda(\lambda)$ along
# the self-coupled `JansenRit` periodic orbit at $p = 230\text{ s}^{-1}, \varepsilon = 50$.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear, SigmoidalJansenRit
from paper_reproductions import clusella2023 as cl23

sc_data = cl23.load_sc2017_connectome(synthetic=False)
w_row = np.asarray(sc_data["weights_row"], dtype=np.float64)
n_nodes = w_row.shape[0]
print(
    f"Connectome source: {sc_data['source']} | shape: {w_row.shape} "
    f"| mean strength: {sc_data['mean_strength']:.3f} "
    f"| eigs Re range: [{sc_data['eigs_row'].real.min():.3f}, {sc_data['eigs_row'].real.max():.3f}]"
)

lam_grid = np.unique(np.append(np.linspace(-0.35, 1.05, 36), 1.0))
msf_res = cl23.compute_jr_msf_curve(p_hz=230.0, eps=50.0, lambdas=lam_grid, dt_s=0.0005, t_trans=5.0, t_eval=1.5)
lam1_idx = int(np.argmin(np.abs(lam_grid - 1.0)))
lam1_val = float(msf_res["msf"][lam1_idx])
assert abs(lam1_val) < 0.05, f"Goldstone check failed: Λ(1.0) = {lam1_val:.4f} s^-1"
ev_msf = np.interp(sc_data["eigs_row"].real[1:], lam_grid, msf_res["msf"])
n_unstable = int(np.sum(ev_msf > 0.0))
print(
    f"Monodromy period T_p={msf_res['period_s']:.5f} s ({1.0/msf_res['period_s']:.2f} Hz) | "
    f"Goldstone Λ(1.0)={lam1_val:+.4f} s^-1 | "
    f"MSF max={msf_res['msf'].max():.3f} s^-1 | transversely unstable non-sync modes: "
    f"{n_unstable} / {n_nodes - 1}"
)
fig_1 = cl23.plot_connectome_and_msf(sc_data, msf_res, eps=50.0, p_hz=230.0)
plt.show()

# %% [markdown]
# ## 2. Stock `models.JansenRit` Sweep: Transverse Instability & Traveling Waves (Figs. 3–5)
#
# We construct a 90-node network of stock `models.JansenRit` columns coupled with
# `SigmoidalJansenRit` across `sc2017.dat` (zero delay for exact MSF correspondence).
# Sweeping coupling strength $\varepsilon$ via TVB C++ `nb.sweep` transitions the network from
# weak-coupling desynchronization through complex spatiotemporal waves and multistable oscillations.

# %%
jr_model = models.JansenRit(
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.1]),
    b=np.array([0.05]),
    v0=np.array([6.0]),
    nu_max=np.array([0.0025]),
    r=np.array([0.56]),
    J=np.array([135.0]),
    a_1=np.array([1.0]),
    a_2=np.array([0.8]),
    a_3=np.array([0.25]),
    a_4=np.array([0.25]),
    mu=np.array([0.23]),
    variables_of_interest=("y0", "y1", "y2"),
)
jr_sn = Subnetwork(
    name="ctx",
    model=jr_model,
    scheme=integrators.HeunDeterministic(dt=0.5),
    nnodes=n_nodes,
)
jr_sn.projections = [
    intra(
        jr_sn,
        ("y1", "y2"),
        "y1",
        weights=w_row,
        lengths=np.zeros_like(w_row),
        cv=1000.0,
        scale=1.0,
        coupling=SigmoidalJansenRit(a=1.0, r=0.56, cmin=0.0, cmax=0.005, midpoint=6.0),
    )
]
jr_nets = NetworkSet(subnets=[jr_sn]).configure()

rng = np.random.default_rng(42)
# Sample random phases along the isolated limit cycle so eps=0 starts genuinely incoherent (R << 1).
orb_cyc = np.asarray(msf_res["orbit"], dtype=np.float64)
phase_idx = rng.integers(0, len(orb_cyc), size=n_nodes)
ic_jr = orb_cyc[phase_idx].T[:, :, None].astype(np.float32)

eps_vals = np.array([0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 80.0], dtype=np.float64)
jr_sweep = nb.sweep(
    jr_nets,
    simulation_length=4500.0,
    burn_in_ms=2000.0,
    monitor="tavg",
    monitor_period_ms=5.0,
    initial_states=[ic_jr],
    device="cpu",
    **{"ctx.intra.scale": eps_vals},
)
jr_traces = np.asarray(jr_sweep.tavg["ctx"], dtype=np.float64)
fs_jr = 1000.0 / float(np.median(np.diff(jr_sweep.times)))
jr_metrics = []
for idx in range(len(eps_vals)):
    psp = jr_traces[idx, :, 1, :, 0] - jr_traces[idx, :, 2, :, 0]
    m_jr = cl23.extract_wave_sync_metrics(psp, w_row, fs_hz=fs_jr, band=(5.0, 20.0))
    m_jr["psp_std"] = float(np.std(psp))
    jr_metrics.append(m_jr)

for ev, m in zip(eps_vals, jr_metrics):
    print(
        f"  eps={ev:5.1f} | R={m['synchrony']:.3f} | meta={m['metastability']:.3f} "
        f"| R_loc={m['local_order_mean']:.3f} | transv_std={m['transverse_std']:.2f} mV "
        f"| psp_std={m['psp_std']:.2f} mV | f_peak={m['peak_hz']:.1f} Hz | wave_coh={m['wave_coherence']:.3f}"
    )

best_meta_i = int(np.argmax([m["metastability"] for m in jr_metrics]))
t_jr_full = np.arange(jr_traces.shape[1]) / fs_jr
# Show a zoomed 1.0 s window so traveling-wave phase lags are clearly visible by eye.
n_zoom = min(int(round(1.0 * fs_jr)), jr_traces.shape[1])
t_jr = t_jr_full[-n_zoom:]
showcase = {
    rf"JR $\varepsilon={eps_vals[1]:.0f}$ (weak)": (jr_traces[1, -n_zoom:, 1, :, 0] - jr_traces[1, -n_zoom:, 2, :, 0]),
    rf"JR $\varepsilon={eps_vals[best_meta_i]:.0f}$ (max meta)": (
        jr_traces[best_meta_i, -n_zoom:, 1, :, 0] - jr_traces[best_meta_i, -n_zoom:, 2, :, 0]
    ),
}
print(
    f"JansenRit nb.sweep elapsed: {jr_sweep.elapsed:.2f} s "
    "(note: strong-coupling sync compresses psp_std back down at eps=80)"
)
fig_2 = cl23.plot_jr_spatiotemporal_sweep(eps_vals, jr_metrics, showcase, t_jr)
plt.show()

# %% [markdown]
# ## 3. Generalization to Next-Generation E-I PING NMM (Eqs. 36–38 & Table 2, Fig. 7)
#
# To verify that transverse instability-driven desynchronization generalizes beyond phenomenological
# sigmoid NMMs, we implement Clusella et al.'s exact deterministic, zero-delay 2-population (4-ODE)
# E-I PING QIF model (`PingNGNMMModel` via `ExprModel.from_equations`) with Table 2 parameters
# ($\eta_e = 5$, $\eta_i = -5$, $\Delta = 1$, $J_{ee}=5, J_{ei}=12, J_{ii}=0, J_{ie}=18$, $\tau = 20\text{ ms}$)
# and sweep $\varepsilon$ across the Fig. 7(c–d) transition ($\varepsilon = 30$ homogeneous ~43 Hz gamma
# vs. $\varepsilon = 40$ transverse instability and spatiotemporal chaos).

# %%
ping_model = cl23.PingNGNMMModel(
    tau=np.array([1.0]),
    Delta=np.array([1.0]),
    eta_e=np.array([5.0]),
    eta_i=np.array([-5.0]),
    J_ee=np.array([5.0]),
    J_ei=np.array([12.0]),
    J_ii=np.array([0.0]),
    J_ie=np.array([18.0]),
    variables_of_interest=("re", "ve", "ri", "vi"),
)
ping_sn = Subnetwork(
    name="ng",
    model=ping_model,
    scheme=integrators.RungeKutta4thOrderDeterministic(dt=0.0004),
    nnodes=n_nodes,
)
ping_sn.projections = [
    intra(
        ping_sn,
        "re",
        "re",
        weights=w_row,
        lengths=np.zeros_like(w_row),
        cv=1000.0,
        scale=1.0,
        coupling=Linear(a=1.0),
    )
]
ping_nets = NetworkSet(subnets=[ping_sn]).configure()

# Small heterogeneous perturbation around the homogeneous basin exposes transverse instability.
ic_ping = np.zeros((4, n_nodes, 1), dtype=np.float32)
ic_ping[0] = np.maximum(0.2 + 0.05 * rng.standard_normal((n_nodes, 1)), 0.05).astype(np.float32)
ic_ping[1] = (-1.0 + 0.1 * rng.standard_normal((n_nodes, 1))).astype(np.float32)
ic_ping[2] = np.maximum(0.2 + 0.05 * rng.standard_normal((n_nodes, 1)), 0.05).astype(np.float32)
ic_ping[3] = (-1.0 + 0.1 * rng.standard_normal((n_nodes, 1))).astype(np.float32)

# Dimensionless time t' = t / tau (1 tau = 0.02 s -> 60 tau = 1.2 s total, 30 tau = 0.6 s burn-in).
tau_s = 0.02
eps_ping = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
ping_sweep = nb.sweep(
    ping_nets,
    simulation_length=60.0,
    burn_in_ms=30.0,
    monitor="tavg",
    monitor_period_ms=0.05,
    initial_states=[ic_ping],
    device="cpu",
    **{"ng.intra.scale": eps_ping},
)
ping_traces = np.asarray(ping_sweep.tavg["ng"], dtype=np.float64)
fs_ping_hz = 1.0 / (float(np.median(np.diff(ping_sweep.times))) * tau_s)
ping_metrics = []
for i, ev in enumerate(eps_ping):
    re_hz = ping_traces[i, :, 0, :, 0] / tau_s
    m_p = cl23.extract_wave_sync_metrics(
        re_hz, w_row, fs_hz=fs_ping_hz, band=(20.0, 80.0), peak_band=(1.0, 80.0)
    )
    ping_metrics.append(m_p)
    print(
        f"  PING eps={ev:4.1f} | R={m_p['synchrony']:.3f} | meta={m_p['metastability']:.3f} "
        f"| transv_std={m_p['transverse_std']:.2f} Hz | f_peak={m_p['peak_hz']:.1f} Hz"
    )

sync_ping = np.array([m["synchrony"] for m in ping_metrics])
meta_ping = np.array([m["metastability"] for m in ping_metrics])
tstd_ping = np.array([m["transverse_std"] for m in ping_metrics])
plot_idx = int(np.argmin(np.abs(eps_ping - 40.0)))
raster_re_hz = ping_traces[plot_idx, :, 0, :, 0] / tau_s
t_ping_s = np.arange(raster_re_hz.shape[0]) / fs_ping_hz
assert np.all(np.isfinite(ping_traces)), "Expected finite E-I PING trajectories"
assert ping_metrics[plot_idx]["transverse_std"] > 10.0, "Expected transverse instability at eps=40"
print(
    f"E-I PING nb.sweep elapsed: {ping_sweep.elapsed:.2f} s | "
    f"eps=30 transv_std={ping_metrics[2]['transverse_std']:.2f} Hz (R={sync_ping[2]:.3f}) vs. "
    f"eps=40 transv_std={ping_metrics[plot_idx]['transverse_std']:.2f} Hz (R={sync_ping[plot_idx]:.3f}, meta={meta_ping[plot_idx]:.3f})"
)
fig_3 = cl23.plot_ping_ngnmm_generalization(
    eps_ping,
    sync_ping,
    meta_ping,
    raster_re_hz,
    t_ping_s,
    ping_metrics[plot_idx]["r_series"],
    eps_plot=float(eps_ping[plot_idx]),
    transv_std=tstd_ping,
)
plt.show()
