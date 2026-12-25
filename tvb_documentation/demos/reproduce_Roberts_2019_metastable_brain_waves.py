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
# # Reproducing Roberts et al. (2019): Metastable Brain Waves on the Human Connectome
#
# **Citation**: Roberts, J. A., Gollo, L. L., Abeysuriya, R. G., Roberts, G., Mitchell, P. B., Woolrich, M. W., & Breakspear, M. (2019).
# *Metastable brain waves*. **Nature Communications**, 10, 1056.
# DOI: [10.1038/s41467-019-08999-0](https://doi.org/10.1038/s41467-019-08999-0).
#
# ## Mathematical Formulation: Conductance-Based Neural Mass (`LarterBreakspear`, Eqs. 1–6)
# Each cortical region $j$ is described by excitatory pyramidal potential $V_j$, inhibitory interneuron potential $Z_j$, and open potassium channel fraction $W_j$:
#
# $$\dot{V}_j = -\left(g_{\mathrm{Ca}} + r_{\mathrm{NMDA}} a_{ee}\left[(1-c)Q_V(V_j) + c Q_j^{\mathrm{net}}\right]\right) m_{\mathrm{Ca}}(V_j)(V_j - V_{\mathrm{Ca}}) - g_{\mathrm{K}} W_j (V_j - V_{\mathrm{K}}) - g_{\mathrm{L}}(V_j - V_{\mathrm{L}})$$
# $$\quad\quad - \left(g_{\mathrm{Na}} m_{\mathrm{Na}}(V_j) + a_{ee}\left[(1-c)Q_V(V_j) + c Q_j^{\mathrm{net}}\right]\right)(V_j - V_{\mathrm{Na}}) - a_{ie} Z_j Q_Z(Z_j) + a_{ne} I_0,$$
# $$\dot{Z}_j = b \left(a_{ni} I_0 + a_{ei} V_j Q_V(V_j)\right), \qquad \dot{W}_j = \phi \left(m_{\mathrm{K}}(V_j) - W_j\right),$$
#
# with delayed network firing-rate coupling $Q_j^{\mathrm{net}}(t) = \sum_k C_{jk}\, Q_V(V_k(t - \tau)) / \sum_k C_{jk}$ and sigmoidal activation/firing functions
# $m_{\mathrm{ion}}(V) = \frac{1}{2}[1 + \tanh((V - T_{\mathrm{ion}})/\delta_{\mathrm{ion}})]$, $Q_V(V) = \frac{1}{2}Q_{V_{\max}}[1 + \tanh((V - V_T)/\delta_V)]$.
#
# In TVB `mosaic`, this exact nonlinear coupling is implemented via `HyperbolicTangent(a=0.5, b=1.0, midpoint=0.0, sigma=0.65)` on the delayed `intra` projection of `models.LarterBreakspear`.
#
# ## Spatiotemporal Wave & Metastability Metrics (`tvb.analyzers.waves`)
# - **Local & Global Kuramoto Order** (Eq. 7): $R_{\mathrm{local}} = \langle | \sum_{k \in L_m} e^{i\phi_k(t)} | / |L_m| \rangle_{m,t}$ (`waves.local_kuramoto_order`) and $R_{\mathrm{global}} = \langle | \frac{1}{N} \sum_j e^{i\phi_j(t)} | \rangle_t$.
# - **Amplitude Turbulence**: $\mathrm{std}(R_{\mathrm{local}})$ via `waves.amplitude_turbulence`.
# - **Optical-Flow Phase Velocity**: $\mathbf{v} = -(\partial\phi/\partial t)\nabla\phi / \|\nabla\phi\|^2$ estimated on 3D coordinates via `waves.detect_phase_waves`.
# - **Interhemispheric Cross-Correlation**: Sliding-window lagged cross-correlation $C(t, l)$ between left and right intrahemispheric order parameters $R_L(t)$ and $R_R(t)$, detecting metastable transitions at peaks of $1/\mathrm{Var}_l[C(t, l)]$.
#
# ## Paper vs. Demo Scope
# | Aspect | Roberts et al. (2019) | This Demo |
# |---|---|---|
# | Connectome | 513-node probabilistic tractography | TVB bundled `connectivity_96.zip` (96 nodes, exact 48/48 L/R split, non-degenerate centres) |
# | Model | Conductance-based BTF (2003) | TVB `models.LarterBreakspear` + exact `HyperbolicTangent` `Q_V` coupling |
# | Simulation length | 50 s deterministic | 30.0 s baseline (1.0 s burn-in), 15.0 s sweep runs, 3.0 s surrogate runs |
# | Wave velocity estimator | CNEM meshless gradient (3D) | kNN least-squares phase gradient via `tvb.analyzers.waves.detect_phase_waves` |
# | Empirical targets | 75-subject fMRI FC & MEG HMM dwell times | Not bundled; compares model against FFT phase-randomized & structural surrogates |
# | Spatial scale effect | 513 nodes → median speed ~26 m/s | 96 nodes (coarser spacing) → slower median speed (~2–3 m/s), lognormal tail preserved |
# | Dynamical regime at `c=0.6, τ=1 ms` | Coherent traveling waves; random network fully syncs (`R_local = R_global = 1`) | Weakly coherent regime (`dir coh ≈ 0.12`, `mean\|FC\| ≈ 0.065`, flat `R_local` randomization); coherent at `τ=6 ms` (`R_local ≈ 0.83`, `mean|FC| ≈ 0.27`) |

# %% [markdown]
# ## 1. Connectome Loading & Hemisphere Partition
#
# We load TVB's bundled `connectivity_96.zip`, symmetrize and row-normalize weights, and verify its exact 48/48 left–right hemisphere balance and non-degenerate 3D node spacing.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import waves
from tvb.simulator import backend, integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import HyperbolicTangent
from paper_reproductions import roberts2019 as rb

conn = rb.load_connectome_96(tau_ms=1.0, cv_m_s=10.0)
w_96 = conn["weights"]
centres = conn["centres"]
d_euclid = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
np.fill_diagonal(d_euclid, np.inf)
print(
    f"conn96 shape: {w_96.shape} | L/R split: {conn['left_mask'].sum()}/{conn['right_mask'].sum()} "
    f"| row sum range: [{w_96.sum(axis=1).min():.3f}, {w_96.sum(axis=1).max():.3f}]"
)
print(
    f"x-range (mm): [{centres[:, 0].min():.1f}, {centres[:, 0].max():.1f}] "
    f"| min NN dist: {d_euclid.min():.2f} mm | median NN dist: {np.median(d_euclid.min(axis=1)):.2f} mm"
)

# %% [markdown]
# ## 2. Explicit `LarterBreakspear` Model, `HyperbolicTangent` Coupling & `NetworkSet` Setup
#
# We explicitly construct `models.LarterBreakspear` with the paper's canonical strong coupling ($c = 0.6$) and short uniform delay ($\tau = 1\text{ ms}$, represented as `lengths = 10 mm` at `cv = 10 m/s`), attach `HyperbolicTangent(a=0.5, b=1.0, midpoint=0.0, sigma=0.65)` to implement $Q_V(V)$ exactly, and run a 30.0 s deterministic simulation (`HeunDeterministic`, `dt = 0.2 ms`, `TemporalAverage` at `1 kHz`). The longer 30 s baseline (29 s post-burn-in) provides enough metastable dwell samples for meaningful Figs. 3–4 distribution statistics, unlike a 6 s run (~35 samples).

# %%
lb_model = models.LarterBreakspear(
    C=np.array([0.6]), aee=np.array([0.4]), aei=np.array([2.0]), aie=np.array([2.0]),
    d_V=np.array([0.65]), d_Z=np.array([0.7]), Iext=np.array([0.3]), b=np.array([0.1]), phi=np.array([0.7]),
)
ctx_sn = Subnetwork(
    name="ctx",
    model=lb_model,
    scheme=integrators.HeunDeterministic(dt=0.2),
    nnodes=w_96.shape[0],
    monitors=[monitors.TemporalAverage(period=1.0)],
)
ctx_sn.projections = [
    intra(
        ctx_sn, "V", "V",
        weights=w_96, lengths=conn["uniform_lengths_mm"], cv=conn["cv_m_s"],
        coupling=HyperbolicTangent(a=0.5, b=1.0, midpoint=0.0, sigma=0.65),
    )
]
lb_net = NetworkSet(subnets=[ctx_sn]).configure()
ic_0 = rb.make_initial_state(w_96.shape[0], seed=42)
sim_base = Simulator(nets=lb_net, simulation_length=30000.0, backend="cpp").configure()
sim_base.run(initial_conditions=[ic_0])
t_ms_all, y_all = sim_base.local_results["ctx"][0]
keep = t_ms_all >= 1000.0
t_ms = t_ms_all[keep]
v_ts = np.asarray(y_all[keep, 0, :, 0], dtype=np.float64)
phases = rb.extract_hilbert_phases(v_ts)
print(
    f"Backend: {sim_base.backend} | post-burn-in V shape: {v_ts.shape} "
    f"| range: [{v_ts.min():.3f}, {v_ts.max():.3f}] | std: {v_ts.std():.3f}"
)

# %% [markdown]
# ## 3. Wave Snapshots, Propagation Speeds & Local Synchrony (Figs. 1–2)
#
# Using `tvb.analyzers.waves.detect_phase_waves`, `local_kuramoto_order`, and `amplitude_turbulence`, we quantify the emergent spatiotemporal wave patterns, propagation speeds, and cortical midline-to-lateral speed gradient.
#
# > **Demo-scale regime note**: At `c = 0.6, τ = 1 ms` on the coarser 96-node connectome (`conn96`), the deterministic baseline operates in a **weakly coherent / turbulent regime** (`R_local = 0.633`, `mean|FC| = 0.065`, `dir coh = 0.122`, `source/sink score = +0.016`) rather than the coherent sweeping wave fronts seen on Roberts et al.'s 513-node connectome, so single-frame snapshots appear fragmented. The `τ = 6 ms` contrast below (`R_local = 0.825`, `mean|FC| = 0.273`) shows the interpretable coherent wave fronts.

# %%
wave_res = waves.detect_phase_waves(phases, centres, dt_s=0.001)
sync_base = rb.compute_sync_metrics(phases, centres, radius_mm=25.0)
fc_base = np.corrcoef(v_ts.T)
iu_base = np.triu_indices(fc_base.shape[0], k=1)
print(
    f"R_local={sync_base['r_local']:.3f} | R_global={sync_base['r_global']:.3f} "
    f"| Turbulence={sync_base['turbulence']:.3f} | mean|FC|={np.mean(np.abs(fc_base[iu_base])):.3f}"
)
print(
    f"Wave speed median={wave_res['wave_speed'] / 1000.0:.2f} m/s "
    f"| dir coherence={wave_res['direction_coherence']:.3f} "
    f"| source/sink score={wave_res['source_sink_score']:+.3f}"
)
fig_1 = rb.plot_fig1_wave_snapshots(t_ms, v_ts, centres, start_idx=500, step=3)
plt.show()

# %%
fig_2 = rb.plot_fig2_wave_speeds(wave_res, centres)
plt.show()

# %% [markdown]
# ## 3b. Higher-Coherence Working Point `c = 0.6, τ = 6 ms` (Explicit Contrast)
#
# The paper's Fig. 1 coherent traveling-wave fronts emerge at longer delays. As an explicit contrast to the weakly coherent `τ = 1 ms` baseline above (not a replacement), we also run `c = 0.6, τ = 6 ms` (`lengths = 60 mm` at `cv = 10 m/s`) and report its synchrony / FC together with snapshots, so the coherent wave fronts are visible as in the paper.

# %%
out_tau6 = rb.run_lb_simulation(conn, c=0.6, tau_ms=6.0, sim_len_ms=10000.0, burn_in_ms=1000.0, seed=42)
sync_tau6 = rb.compute_sync_metrics(out_tau6["phases"], centres, radius_mm=25.0)
fc_tau6 = np.corrcoef(out_tau6["V"].T)
iu6 = np.triu_indices(fc_tau6.shape[0], k=1)
print(
    f"tau=6 ms contrast: R_local={sync_tau6['r_local']:.3f} | R_global={sync_tau6['r_global']:.3f} "
    f"| Turbulence={sync_tau6['turbulence']:.3f} | mean|FC|={np.mean(np.abs(fc_tau6[iu6])):.3f} "
    f"(vs tau=1 ms baseline: R_local={sync_base['r_local']:.3f}, mean|FC|={np.mean(np.abs(fc_base[iu_base])):.3f})"
)
fig_1b = rb.plot_fig1_wave_snapshots(out_tau6["t_ms"], out_tau6["V"], centres, start_idx=500, step=3, label="c=0.6, τ=6 ms")
plt.show()

# %% [markdown]
# ## 4. Metastable Transitions, Dwell Times & Flow Recurrence (Figs. 3–6)
#
# We evaluate the sliding-window interhemispheric cross-correlation $C(t, l)$ between left and right intrahemispheric order parameters (`100 ms` window, `90%` overlap), extract transition instants from peaks in $1/\mathrm{Var}_l[C(t, l)]$, and compare velocity-field recurrence against a per-node phase-randomized Fourier surrogate.
# Because this demo integrates 29 s post-burn-in, the detector captures a large sample of metastable transitions, so the dwell-time histogram and the exponential/lognormal upper-tail fits — now quantified with KS statistics and AIC, printed to stdout and annotated on the figure — are statistically meaningful. Likewise, in the weakly coherent `conn96` regime at `c = 0.6, τ = 1 ms`, the model-vs-surrogate velocity recurrence difference is quantified with a two-sample KS test.

# %%
cc_res = rb.compute_interhemispheric_cc(
    phases, conn["left_mask"], conn["right_mask"], fs_hz=1000.0, win_ms=100.0, step_ms=10.0, max_lag_ms=25.0
)
print(
    f"Detected {len(cc_res['trans_t_ms'])} metastable transitions "
    f"| median dwell={np.median(cc_res['dwell_ms']) if len(cc_res['dwell_ms']) else 0.0:.1f} ms "
    f"| mean dwell={np.mean(cc_res['dwell_ms']) if len(cc_res['dwell_ms']) else 0.0:.1f} ms"
)
fig_3_4 = rb.plot_fig3_4_transitions_dwell(cc_res)
plt.show()

# %%
fig_5_6 = rb.plot_fig5_6_recurrence_flow(v_ts, phases, centres, wave_res, snap_idx=500, seed=42)
plt.show()

# %% [markdown]
# ## 5. Coupling Strength × Delay Regime Sweep (Fig. 8)
#
# We sweep coupling $c \in \{0.1, 0.3, 0.6\}$ and uniform delay $\tau \in \{1, 3, 6\}\text{ ms}$ using `backend.sweep` across `c` for each delay, inspecting FC matrix structure alongside `R_local` and amplitude turbulence.
# Note that `c = 0.6, τ = 1 ms` yields weak overall FC (baseline `mean|FC| = 0.065`, sweep `R_local = 0.635`, visually near-blank), whereas longer delay (`c = 0.6, τ = 6 ms`) produces pronounced cluster correlations (sweep `R_local = 0.824`, contrast run `mean|FC| = 0.273`).

# %%
c_vals = [0.1, 0.3, 0.6]
tau_vals = [1.0, 3.0, 6.0]
n_nodes = w_96.shape[0]
fc_grid = np.zeros((len(c_vals), len(tau_vals), n_nodes, n_nodes), dtype=np.float64)
r_loc_grid = np.zeros((len(c_vals), len(tau_vals)), dtype=np.float64)
turb_grid = np.zeros((len(c_vals), len(tau_vals)), dtype=np.float64)
dmat = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
kern_25 = (dmat <= 25.0).astype(np.float64)

for it, tau in enumerate(tau_vals):
    ns_tau, _ = rb.build_lb_mosaic(conn, c=0.6, tau_ms=tau, dt=0.2, tavg_period=1.0)
    sw = backend.sweep(
        ns_tau, 15000, params={"model.C": np.array(c_vals)},
        grid=False, initial_states=[ic_0], n_workers=3, monitor_period=5,
    )
    for ic, c_v in enumerate(c_vals):
        v_sw = np.asarray(sw.tavg["ctx"][ic, 500:, 0, :, 0], dtype=np.float64)
        ph_sw = rb.extract_hilbert_phases(v_sw)
        fc_grid[ic, it] = np.corrcoef(v_sw.T)
        r_loc_grid[ic, it] = float(np.mean(waves.local_kuramoto_order(ph_sw, kern_25)))
        turb_grid[ic, it] = waves.amplitude_turbulence(ph_sw, kern_25, is_phase=True)
        print(f"  c={c_v:.1f}, tau={tau:.0f} ms -> R_local={r_loc_grid[ic, it]:.3f}, turb={turb_grid[ic, it]:.3f}")

fig_8 = rb.plot_fig8_param_sweep(c_vals, tau_vals, fc_grid, {"r_local": r_loc_grid, "turbulence": turb_grid})
plt.show()

# %% [markdown]
# ## 6. Spatial Embedding Ablation: Randomized & Exponential Surrogates (Fig. 10)
#
# Following Roberts et al. (2019) Fig. 10, we test whether waves require the spatial embedding of the human connectome by comparing (i) **progressive edge randomization** (0–100%) and (ii) **pure exponential weight–distance networks** with varying decay slope.
#
# > **Key takeaway vs. paper**: On `conn96` at `c = 0.6, τ = 1 ms`, progressive edge randomization stays **nearly flat** (`R_local: 0.635 → 0.605`, `R_global: 0.487 → 0.464`), whereas the paper's 513-node randomized network fully synchronizes (`R_local = R_global = 1`). In contrast, the pure exponential distance-rule sweep (right panel) cleanly transitions to global synchrony (`R_local → 1.000`, `R_global → 1.000`) as spatial decay flattens.

# %%
fracs = np.array([0.0, 0.15, 0.30, 0.60, 1.0])
rand_res = {"fracs": fracs, "r_local": np.zeros(len(fracs)), "r_global": np.zeros(len(fracs)), "turbulence": np.zeros(len(fracs))}
for i, frac in enumerate(fracs):
    w_r = rb.randomize_edges_symmetric(conn["weights_sym"], float(frac), seed=10 + i)
    out = rb.run_lb_simulation(conn, c=0.6, tau_ms=1.0, sim_len_ms=3000.0, burn_in_ms=500.0, weights_override=w_r, seed=42)
    sm = rb.compute_sync_metrics(out["phases"], centres, radius_mm=25.0)
    rand_res["r_local"][i], rand_res["r_global"][i], rand_res["turbulence"][i] = sm["r_local"], sm["r_global"], sm["turbulence"]

slopes = np.array([-0.04, -0.025, -0.015, -0.005, 0.0])
exp_res = {"slopes": slopes, "r_local": np.zeros(len(slopes)), "r_global": np.zeros(len(slopes)), "turbulence": np.zeros(len(slopes))}
for i, sl in enumerate(slopes):
    w_e = rb.make_exponential_network(conn["lengths_mm"], slope=float(sl))
    out = rb.run_lb_simulation(conn, c=0.6, tau_ms=1.0, sim_len_ms=3000.0, burn_in_ms=500.0, weights_override=w_e, seed=42)
    sm = rb.compute_sync_metrics(out["phases"], centres, radius_mm=25.0)
    exp_res["r_local"][i], exp_res["r_global"][i], exp_res["turbulence"][i] = sm["r_local"], sm["r_global"], sm["turbulence"]

print("Rand (p=0 -> 1) R_local:", np.round(rand_res["r_local"], 3), "| R_global:", np.round(rand_res["r_global"], 3))
print("Exp  (s=-.04 -> 0) R_local:", np.round(exp_res["r_local"], 3), "| R_global:", np.round(exp_res["r_global"], 3))
fig_10 = rb.plot_fig10_surrogates(rand_res, exp_res)
plt.show()
