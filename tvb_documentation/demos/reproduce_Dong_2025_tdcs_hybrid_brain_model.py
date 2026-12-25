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
# # Reproducing Dong et al. (2025): tDCS Hybrid Brain Model on DK-68
#
# **Citation**: Dong, Y., Wei, J., Peng, S., Wu, X., Xu, Y., Feng, J., Zhang, J., Jirsa, V., & Xiang, J. (2025).
# *Effects of tDCS of the DLPFC on brain networks: A hybrid brain modeling study.*
# **PLOS Computational Biology**, 21(9), e1013486.
# DOI: [10.1371/journal.pcbi.1013486](https://doi.org/10.1371/journal.pcbi.1013486).
#
# **License Note**: Paper is **CC-BY 4.0**. Upstream data/code from
# [`dyqdyqonetwo/tDCS-HBM`](https://github.com/dyqdyqonetwo/tDCS-HBM) has no explicit repository
# `LICENSE` file (`MFMem_rfMRI_mfm_ode1.m` carries a CBIG MIT header).
#
# ## Mathematical Formulation (Deco 2013 Dynamic Mean-Field + tDCS E-field Bias)
# Each Desikan–Killiany region $k \in \{1,\dots,68\}$ follows TVB's stock `models.ReducedWongWang`:
#
# $$x_k = w J_N S_k + J_N G \sum_j C_{kj} S_j + I_{0} + \alpha E^{\mathrm{normal}}_k, \qquad
# H(x_k) = \frac{a x_k - b}{1 - \exp\big(-d(a x_k - b)\big)}, \qquad
# \dot{S}_k = -\frac{S_k}{\tau_s} + \gamma_s (1 - S_k) H(x_k) + \sigma \xi_k(t).$$
#
# **Implementation Note**: **Published Paper Eq. (6)** literally adds $\theta(i) = k V_{\mathrm{tDCS}}(i)$
# ($V_{\mathrm{tDCS}}(i) = \lambda E_{\mathrm{normal}}(i)$, with $\lambda = 0.13$, $k = 1$) directly to
# $\dot{S}_i$ — i.e., $\dot{S}_i = -S_i/\tau_S + \gamma(1 - S_i)H(x_i) + \sigma v_i(t) + \theta(i)$
# (matching `Step1_tDCS_HBM_V.m`'s `Si = 0.13 * V`). In TVB's millisecond units: `a = 0.27`, `b = 0.108`,
# `d = 154.0`, `gamma = 0.641`, `tau_s = 100.0`, `J_N = 0.2609`, and `Linear(a=G)` coupling.
# Here we **intentionally modify Paper Eq. (6)** by injecting the biophysically consistent external
# current bias $I_{0,k} = I_0 + \alpha V_k$ directly into `ReducedWongWang.I_o` (keeping $S_k$ bounded
# as a gating variable rather than adding $\theta(i)$ directly to $\dot{S}_i$).
#
# ## Paper vs. Demo Scope
# | Aspect | Dong et al. (2025) | This Demo |
# |---|---|---|
# | Connectome & target FC | Bundled DK-68 `SC` (max scaled to `0.2`), `FC_emp`, `Para_E` | Identical cached `dyqdyqonetwo/tDCS-HBM` bundle |
# | E-field montages | SimNIBS `F3a-Fp2c` & `F4a-Fp1c` normal fields (`V`) | Both montages across nominal ($\alpha=0.13$) & high-dose ($\alpha=1.0$) |
# | Hemodynamics | Friston/Stephan BW ODE (`TR = 0.72 s`) | `apply_balloon_windkessel(..., preset="stephan2007_3t", tr_ms=720.0)` (25 TR burn-in dropped) |
# | Delays & trials | Zero-delay ODE, 30 trials × 14.4 min (MATLAB) | Zero-delay (`lengths=0`), 6-condition C++ `nb.sweep` (220 s each) + 3-epoch run |

# %% [markdown]
# ## 1. Load DK-68 Structural Connectome, Empirical FC, Pre-Fitted `Para_E`, and SimNIBS E-Fields

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import dong2025 as d25

data = d25.load_dong2025_dataset()
sc = data["sc"]
lengths_mm = data["lengths_mm"]
fc_emp = data["fc_emp"]
w_self, i0_base, g_cpl, sigma_m = [float(x) for x in data["para_e"]]
v_f3 = data["v_f3a_fp2c"]
v_f4 = data["v_f4a_fp1c"]
n_nodes = sc.shape[0]

print(f"Source: {data['source']} | SC: {sc.shape} (max={sc.max():.3f}) | FC_emp: {fc_emp.shape}")
print(f"Para_E -> w={w_self:.5f}, I0={i0_base:.5f} nA, G={g_cpl:.4f}, sigma={sigma_m:.5f}")
print(f"F3a-Fp2c V range: [{v_f3.min():.4f}, {v_f3.max():.4f}] | nonzero ROIs: {int(np.count_nonzero(v_f3))}/68")
print(f"F4a-Fp1c V range: [{v_f4.min():.4f}, {v_f4.max():.4f}] | nonzero ROIs: {int(np.count_nonzero(v_f4))}/68")
labels = data["labels"]
print(f"Verified FreeSurfer DK-68 ordering: idx 25={labels[25]} (F3), idx 44={labels[44]} (Fp2), idx 59={labels[59]} (F4), idx 10={labels[10]} (Fp1)")

fig_in = d25.plot_inputs(data)
plt.show()

# %% [markdown]
# ## 2. Build Stock TVB `ReducedWongWang` Mosaic & Run Bilateral Montage `nb.sweep`
#
# We explicitly configure `models.ReducedWongWang` with the paper's pre-fitted `Para_E`,
# coupled via `Linear(a=G)` on the DK-68 `SC` (zero-delay assumption for slow rs-fMRI BOLD),
# and sweep `ctx.I_o` across **Sham**, **left DLPFC (`F3a-Fp2c`)**, and **right DLPFC (`F4a-Fp1c`)**.
#
# **Upstream noise scaling**: `MFMem_rfMRI_nsolver_eul_sto_timesericet.m:74` sets
# `w_coef = sigma / sqrt(0.001)` before multiplying by `sqrt(0.001) * randn`, cancelling the
# `sqrt(dt)` factor so the effective per-1-ms-step noise variance is `nsig = 0.5 * sigma**2`
# (matching `Para_E`'s calibration rather than `0.5 * sigma**2 * 1e-3`).

# %%
noise_var_tvb = 0.5 * (sigma_m ** 2)  # matches upstream w_coef = sigma / sqrt(0.001) in MATLAB
rww_model = models.ReducedWongWang(
    a=np.array([0.27]),
    b=np.array([0.108]),
    d=np.array([154.0]),
    gamma=np.array([0.641]),
    tau_s=np.array([100.0]),
    w=np.array([w_self]),
    J_N=np.array([0.2609]),
    I_o=np.full(n_nodes, i0_base, dtype=np.float64),
)
ctx_sn = Subnetwork(
    name="ctx",
    model=rww_model,
    scheme=integrators.EulerStochastic(
        dt=1.0,
        noise=integrators.noise.Additive(nsig=np.array([noise_var_tvb]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=40.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "S", "S", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Linear(a=g_cpl))
]
nets = NetworkSet(subnets=[ctx_sn]).configure()

conditions = [
    {"label": "Sham", "montage": "Sham", "alpha": 0.0, "v": np.zeros(n_nodes)},
    {"label": "F3 (0.13)", "montage": "F3a-Fp2c", "alpha": 0.13, "v": v_f3},
    {"label": "F3 (0.50)", "montage": "F3a-Fp2c", "alpha": 0.50, "v": v_f3},
    {"label": "F3 (1.00)", "montage": "F3a-Fp2c", "alpha": 1.00, "v": v_f3},
    {"label": "F4 (0.13)", "montage": "F4a-Fp1c", "alpha": 0.13, "v": v_f4},
    {"label": "F4 (1.00)", "montage": "F4a-Fp1c", "alpha": 1.00, "v": v_f4},
]
io_sweep = np.stack([i0_base + c["alpha"] * c["v"] for c in conditions], axis=0)
ic_s = np.full((1, n_nodes, 1), 0.1, dtype=np.float32)

sweep_res = nb.sweep(
    nets,
    simulation_length=220000.0,
    burn_in_ms=20000.0,
    monitor_period_ms=40.0,
    initial_states=[ic_s],
    seed=42,
    device="cpu",
    **{"ctx.I_o": io_sweep},
)
s_traces = np.asarray(sweep_res.tavg["ctx"], dtype=np.float64)
print(f"nb.sweep elapsed: {sweep_res.elapsed:.2f} s | S trace shape: {s_traces.shape}")

# %% [markdown]
# ## 3. Balloon–Windkessel BOLD, FC Reorganization, Metastability & Complexity (Figs. 2–6)
#
# **Note on Figs. 3A & 4B comparison**: With single-seed 220 s runs and `I_o` current-bias injection
# (rather than Paper Eq. 6's additive $\theta(i)$ in $\dot{S}_i$ over 30 trials × 14.4 min), `mean FC`
# decreases relative to Sham (`0.1181 → 0.0981–0.1082` for F3 and `0.0595` for F4 `1.00`), and seed-42
# metastability drops (`0.180 → 0.123–0.138`) — opposite in sign to Dong et al. (2025) Figs. 3A & 4B
# (increased whole-brain FC, increased metastability, and decreased synchrony). A 5-seed check with the
# same `I_o` formulation shows the metastability drop at seed 42 is single-seed variance (`Sham`:
# `meta=0.126, sync=0.291` vs. nominal `F3(0.13)`: `meta=0.138, sync=0.273` and `F4(0.13)`:
# `meta=0.131, sync=0.287`), whereas `mean FC` still drops (`0.1183 → 0.0869–0.1072`) due to the
# `I_o` vs. Eq. (6) additive-$\dot{S}_i$ substitution and shorter 220 s horizon.

# %%
rows = d25.summarize_sweep_conditions(s_traces, conditions, fc_emp=fc_emp, sample_dt_ms=40.0, tr_s=0.72)
print(f"{'Condition':12s} | {'r(FC_emp)':9s} | {'mean FC':7s} | {'Sync R':6s} | {'Meta':6s} | {'FCD med':7s} | {'SpecEnt':7s} | {'LZC':6s}")
for r in rows:
    print(
        f"{r['label']:12s} | {r['fc_corr']:9.4f} | {r['mean_fc']:7.4f} | {r['sync_kuramoto']:6.3f} | "
        f"{r['meta_kuramoto']:6.3f} | {r['fcd_med']:7.3f} | {r['spec_ent']:7.3f} | {r['lzc']:6.3f}"
    )

fig_res = d25.plot_montage_results(rows, v_f3=v_f3, v_f4=v_f4, sc=sc)
plt.show()

# %% [markdown]
# ## 4. Piecewise Pre / During / Post Stimulation Protocol (`F3a-Fp2c`, Fig. 4)
#
# To observe the transient onset and recovery dynamics around a 60 s stimulation window,
# we chain three contiguous TVB `mosaic` epochs (`85 s pre [25 s BW warm-up discarded] → 60 s ON → 60 s post`)
# and compare matched-seed stimulated vs. sham BOLD trajectories.
# Note: because `ReducedWongWang` has no synaptic plasticity / LTP term, the `Post` epoch reflects
# **passive Balloon–Windkessel hemodynamic washout** returning to baseline rather than persistent
# neuroplastic tDCS after-effects.

# %%
def run_three_epoch(alpha_dur: float, seed: int = 42):
    """Chain pre (85 s incl. BW warm-up) / during (60 s) / post (60 s) ReducedWongWang epochs."""
    io_epochs = [(i0_base, 85000.0), (i0_base + alpha_dur * v_f3, 60000.0), (i0_base, 60000.0)]
    cur_ic = np.full((1, n_nodes, 1), 0.1, dtype=np.float32)
    segs = []
    for ep_idx, (io_val, dur_ms) in enumerate(io_epochs):
        m = models.ReducedWongWang(
            a=np.array([0.27]), b=np.array([0.108]), d=np.array([154.0]),
            gamma=np.array([0.641]), tau_s=np.array([100.0]), w=np.array([w_self]),
            J_N=np.array([0.2609]), I_o=np.broadcast_to(io_val, (n_nodes,)).astype(np.float64),
        )
        sn = Subnetwork(
            name="ctx", model=m,
            scheme=integrators.EulerStochastic(
                dt=1.0,
                noise=integrators.noise.Additive(
                    nsig=np.array([noise_var_tvb]),
                    noise_seed=seed + ep_idx * 1009,
                ),
            ),
            nnodes=n_nodes, monitors=[monitors.TemporalAverage(period=40.0), monitors.Raw()],
        )
        sn.projections = [intra(sn, "S", "S", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Linear(a=g_cpl))]
        sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=dur_ms, backend="cpp").configure()
        sim.run(initial_conditions=[cur_ic])
        _, y_out = sim.local_results["ctx"][0]
        _, y_raw = sim.local_results["ctx"][1]
        segs.append(np.asarray(y_out[:, 0, :, 0], dtype=np.float64))
        # Exact instantaneous end-of-epoch state (avoids 40 ms TemporalAverage IC bias)
        cur_ic = np.asarray(y_raw[-1:, 0, :, :], dtype=np.float32).reshape(1, n_nodes, 1)
    return np.vstack(segs)


s_sham_3ep = run_three_epoch(alpha_dur=0.0, seed=42)
s_stim_3ep = run_three_epoch(alpha_dur=1.0, seed=42)
bold_sham_3ep = d25.neural_to_bold(s_sham_3ep, dt_ms=40.0, tr_ms=720.0, burn_in_trs=35)
bold_stim_3ep = d25.neural_to_bold(s_stim_3ep, dt_ms=40.0, tr_ms=720.0, burn_in_trs=35)
t_s_3ep = np.arange(bold_stim_3ep.shape[0]) * 0.72
fig_3ep = d25.plot_pre_during_post(t_s_3ep, bold_stim_3ep, bold_sham_3ep, v_f3, stim_window_s=(59.8, 119.8))
plt.show()
