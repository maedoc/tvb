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
# 2. **Next-Generation NMM (`models.MontbrioPazoRoxin`, Fig. 7)**:
#    $$\tau \dot{r}_i = \frac{\Delta}{\pi\tau} + 2 r_i V_i, \qquad \tau \dot{V}_i = V_i^2 - \pi^2 \tau^2 r_i^2 + \eta + J\tau r_i + I_{\mathrm{ext}} + K\sum_j W_{ij} r_j.$$
#
# **TVB Unit Conversion (`1 s = 1000 ms`)**: For `JansenRit`, `a = 0.1`, `b = 0.05`, `nu_max = 0.0025`,
# `mu = p * 1e-3` ms⁻¹, `v0 = 6.0` mV, `cmax = 0.005` ms⁻¹, while coupling `ε` remains dimensionless.
# For `MontbrioPazoRoxin`, we use dimensionless time units directly in TVB (`tau = 1.0`, `dt = 0.01`).
#
# ## Paper vs. Demo Scope
# | Aspect | Clusella et al. (2023) | This Demo |
# |---|---|---|
# | Structural connectome | 90-node `data/sc2017.dat` (Deco et al., 2017) | **Exact cached `sc2017.dat`** (with synthetic fallback) |
# | MSF stability (Fig. 2) | C / GSL `floquet.c` + AUTO-07p | Clean-room Python RK4 variational Floquet MSF over row-normalized `W` |
# | Primary network (Figs. 3–5) | Custom C RK4 `JansenRit` | **Stock `models.JansenRit`** + `nb.sweep` over `ε` |
# | NG-NMM generalization (Fig. 7) | Coupled QIF mean-field | **Stock `models.MontbrioPazoRoxin`** + `nb.sweep` over `K` |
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
# ## 3. Generalization to Next-Generation NMM (`models.MontbrioPazoRoxin`, Fig. 7)
#
# To verify that transverse instability-driven desynchronization and waves generalize beyond
# phenomenological sigmoid NMMs, we repeat the 90-node `sc2017.dat` coupling sweep using the
# exact QIF / Ott–Antonsen mean-field model `models.MontbrioPazoRoxin`.

# %%
mpr_model = models.MontbrioPazoRoxin(
    tau=np.array([1.0]),
    Delta=np.array([1.0]),
    J=np.array([15.0]),
    eta=np.array([-5.0]),
    I=np.array([1.5]),
    cr=np.array([1.0]),
    cv=np.array([0.0]),
    variables_of_interest=("r", "V"),
)
mpr_lengths = np.full_like(w_row, 0.5)
np.fill_diagonal(mpr_lengths, 0.0)
mpr_sn = Subnetwork(
    name="ng",
    model=mpr_model,
    scheme=integrators.HeunStochastic(
        dt=0.01,
        noise=integrators.noise.Additive(nsig=np.array([0.0, 0.05]), noise_seed=42),
    ),
    nnodes=n_nodes,
)
mpr_sn.projections = [
    intra(
        mpr_sn,
        "r",
        "r",
        weights=w_row,
        lengths=mpr_lengths,
        cv=1.0,
        scale=1.0,
        coupling=Linear(a=1.0),
    )
]
mpr_nets = NetworkSet(subnets=[mpr_sn]).configure()

ic_mpr = np.zeros((2, n_nodes, 1), dtype=np.float32)
ic_mpr[0] = 0.3 + 0.4 * rng.random((n_nodes, 1)).astype(np.float32)
ic_mpr[1] = -1.5 + 1.5 * rng.standard_normal((n_nodes, 1)).astype(np.float32)

# Note: nb.sweep *_ms kwargs inherit dimensionless tau units from MontbrioPazoRoxin (tau=1.0).
k_vals = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.5, 4.0], dtype=np.float64)
mpr_sweep = nb.sweep(
    mpr_nets,
    simulation_length=160.0,
    burn_in_ms=40.0,
    monitor="tavg",
    monitor_period_ms=0.2,
    initial_states=[ic_mpr],
    device="cpu",
    **{"ng.intra.a": k_vals},
)
mpr_traces = np.asarray(mpr_sweep.tavg["ng"], dtype=np.float64)
fs_mpr = 1.0 / float(np.median(np.diff(mpr_sweep.times)))
# Trim 15 tau units on each edge after filtfilt/Hilbert to remove boundary ringing from R(t).
mpr_trim = int(round(15.0 * fs_mpr))
mpr_metrics = [
    cl23.extract_wave_sync_metrics(
        mpr_traces[i, :, 0, :, 0],
        w_row,
        fs_hz=fs_mpr,
        band=(0.05, 1.5),
        trim_samples=mpr_trim,
    )
    for i in range(len(k_vals))
]
sync_mpr = np.array([m["synchrony"] for m in mpr_metrics])
meta_mpr = np.array([m["metastability"] for m in mpr_metrics])
finite_mask = np.isfinite(meta_mpr)
coupled_mask = finite_mask & (k_vals > 0.0)
best_i = int(np.nanargmax(np.where(coupled_mask, meta_mpr, -1.0))) if np.any(coupled_mask) else 0
raster_trim = mpr_traces[best_i, mpr_trim:-mpr_trim, 0, :, 0]
r_best_std = float(np.std(raster_trim))
assert r_best_std > 1e-2, f"Expected dynamic MPR activity, got std={r_best_std:.3e}"
t_mpr = (np.arange(mpr_traces.shape[1]) / fs_mpr)[mpr_trim:-mpr_trim]
print(
    f"MPR nb.sweep elapsed: {mpr_sweep.elapsed:.2f} s | finite={int(finite_mask.sum())}/{len(k_vals)} "
    f"| R range [{sync_mpr.min():.3f}, {sync_mpr.max():.3f}] "
    f"| max metastability at K={k_vals[best_i]:.2f}: R={sync_mpr[best_i]:.3f}, meta={meta_mpr[best_i]:.3f}, std(r)={r_best_std:.3f}"
)
fig_3 = cl23.plot_mpr_generalization(
    k_vals, sync_mpr, meta_mpr, raster_trim, t_mpr, mpr_metrics[best_i]["r_series"]
)
plt.show()
