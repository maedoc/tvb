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
# # Reproducing Zamani Esfahlani et al. (2020): High-Amplitude Co-Fluctuation Events
#
# **Citation**: Zamani Esfahlani, F., Jo, Y., Faskowitz, J., Byrge, L., Kennedy, D. P.,
# Sporns, O., & Betzel, R. F. (2020).
# *High-amplitude cofluctuations in cortical activity drive functional connectivity.*
# **Proceedings of the National Academy of Sciences (PNAS)**, 117(45), 28393–28401.
# DOI: [10.1073/pnas.2005531117](https://doi.org/10.1073/pnas.2005531117).
#
# > **License Notice**: The published article is **CC-BY-NC-ND 4.0**. Accordingly,
# > **no manuscript PDF figure is copied, embedded, or composed** in this demo. All plots are
# > original visualizations of the open empirical time series from
# > [`brain-networks/edge-ts`](https://github.com/brain-networks/edge-ts) alongside TVB simulations.
#
# ## Mathematical Formulation (Edge Time Series & RSS Events)
# For z-scored parcel BOLD time series $z_i(t)$ ($i = 1, \dots, 200$; $T = 1200$, `TR = 0.72 s`),
# the **edge time series (ETS)** and instantaneous **root-sum-square (RSS)** co-fluctuation amplitude are:
#
# $$e_{ij}(t) = z_i(t)\, z_j(t), \qquad
# \mathrm{FC}_{ij} = \frac{1}{T}\sum_{t=1}^{T} e_{ij}(t), \qquad
# \mathrm{RSS}(t) = \sqrt{\sum_{i < j} e_{ij}(t)^2}.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Zamani Esfahlani et al. (2020) | This Demo |
# |---|---|---|
# | Empirical rs-fMRI | HCP 100 unrelated, 200 parcels (`edge-ts`) | Open `brain-networks/edge-ts` `data/ts.mat` `(1200, 200)` + `hcp200.mat` |
# | Null model | Circular-shift / phase-randomized surrogates | Independent-phase FFT surrogate + TVB `models.Linear` stationary null |
# | Generative TVB test | Empirical analysis paper | Modular 200-node 16-system SC driving `SupHopf` (critical, 1200 TRs) & `ReducedWongWang` + BOLD (~468 TRs) |
# | Dynamic FC metric | ETS carpet + top-`p%` FC reconstruction | Exact ETS/RSS + `tvb.analyzers.fcd.{compute_sw_fcd, fcd_ks_distance}` |

# %% [markdown]
# ## 1. Load Empirical `edge-ts` Data & Compute ETS / RSS Events

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference, Linear

from paper_reproductions import esfahlani2020 as es20

data = es20.load_esfahlani2020_dataset()
emp_ts = data["ts"]
labels = data["labels"]
n_t, n_nodes = emp_ts.shape
emp_rec = es20.compute_fc_reconstruction_curve(emp_ts)
print(f"Source: {data['source']} | ts shape: {emp_ts.shape} | systems: {len(data['net_names'])}")
print(
    f"Empirical RSS -> min={emp_rec['rss'].min():.1f}, median={np.median(emp_rec['rss']):.1f}, "
    f"max={emp_rec['rss'].max():.1f}, max/med={emp_rec['rss_peak_ratio']:.2f}x"
)
print(f"FC reconstruction -> top-5% r={emp_rec['r_top5']:.4f} | bottom-50% r={emp_rec['r_bot50']:.4f}")

fig_ets = es20.plot_empirical_ets_and_rss(data, emp_rec)
plt.show()

# %% [markdown]
# ## 2. Build 200-Node Modular SC & Compare Three TVB Generative Regimes + FFT Null
#
# To avoid leaking empirical FC into the connectome, we build a clean 16-system modular
# structural matrix (`sc_mod`) solely from the canonical `hcp200.mat` system assignments (`labels`).
# We simulate **1,200 TRs (`TR = 0.72 s`, `864 s`)** for `SupHopf` and `Linear`, and **`~468` post-burn-in TRs**
# (after dropping the initial 60 BOLD frames to remove Balloon startup transients) for `ReducedWongWang`:
# 1. **Near-critical `models.SupHopf`** (diffusive `Difference` coupling, `a = -0.02`, `f ≈ 0.04 Hz`).
# 2. **Biophysical `models.ReducedWongWang`** + `apply_balloon_windkessel(..., preset="stephan2007_3t", tr_ms=720.0)`.
# 3. **Stationary `models.Linear` (Ornstein–Uhlenbeck) null** on the exact same modular SC.
# 4. **Independent-phase FFT surrogate** preserving per-parcel power spectra.

# %%
sc_mod = es20.build_modular_sc_200(labels, intra_w=1.0, inter_w=0.06, seed=42)
tr_s = float(data["tr_s"])
rng = np.random.default_rng(42)

# (1) Near-critical SupHopf (in seconds, matching 1200 TRs at TR = 0.72 s)
f_hopf = 0.04 + 0.008 * rng.standard_normal(n_nodes)
sigma_h = 0.04
hopf_sn = Subnetwork(
    name="ctx",
    model=models.SupHopf(
        a=np.full(n_nodes, -0.02, dtype=np.float64),
        omega=2.0 * np.pi * f_hopf,
        variables_of_interest=("x", "y"),
    ),
    scheme=integrators.EulerStochastic(
        dt=0.06,
        noise=integrators.noise.Additive(nsig=np.full((2, n_nodes), 0.5 * sigma_h ** 2), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=tr_s)],
)
hopf_sn.projections = [
    intra(hopf_sn, "x", "x", weights=sc_mod, lengths=np.zeros_like(sc_mod), cv=1000.0, coupling=Difference(a=1.8)),
    intra(hopf_sn, "y", "y", weights=sc_mod, lengths=np.zeros_like(sc_mod), cv=1000.0, coupling=Difference(a=1.8)),
]
sw_hopf = nb.sweep(
    NetworkSet(subnets=[hopf_sn]).configure(),
    simulation_length=864.0 + 36.0,
    burn_in_ms=36.0,
    monitor_period_ms=tr_s,
    initial_states=[np.full((2, n_nodes, 1), 0.02, dtype=np.float32)],
    seed=42,
    device="cpu",
    **{"ctx.intra#0.a": np.array([1.8]), "ctx.intra#1.a": np.array([1.8])},
)
ts_hopf = np.asarray(sw_hopf.tavg["ctx"][0, :, 0, :, 0], dtype=np.float64)
print(f"SupHopf elapsed: {sw_hopf.elapsed:.2f} s | shape: {ts_hopf.shape}")

# (2) Near-critical ReducedWongWang + Balloon-Windkessel BOLD (in ms; stationary subcritical regime)
rww_sn = Subnetwork(
    name="ctx",
    model=models.ReducedWongWang(
        a=np.array([0.27]), b=np.array([0.108]), d=np.array([154.0]),
        gamma=np.array([0.641]), tau_s=np.array([100.0]), w=np.array([0.9]),
        J_N=np.array([0.2609]), I_o=np.array([0.30]),
    ),
    scheme=integrators.EulerStochastic(
        dt=2.0,
        noise=integrators.noise.Additive(nsig=np.array([1e-4]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=60.0)],
)
rww_sn.projections = [
    intra(rww_sn, "S", "S", weights=sc_mod, lengths=np.zeros_like(sc_mod), cv=1000.0, coupling=Linear(a=0.35)),
]
sw_rww = nb.sweep(
    NetworkSet(subnets=[rww_sn]).configure(),
    simulation_length=400000.0,
    burn_in_ms=20000.0,
    monitor_period_ms=60.0,
    initial_states=[np.full((1, n_nodes, 1), 0.1, dtype=np.float32)],
    seed=42,
    device="cpu",
    **{"ctx.intra.a": np.array([0.35])},
)
s_raw = np.asarray(sw_rww.tavg["ctx"], dtype=np.float64)
s_rww = s_raw[0, :, 0, :, 0] if s_raw.ndim == 5 else s_raw[0, :, :, 0]
_, bold_rww = apply_balloon_windkessel(s_rww, dt_ms=60.0, tr_ms=720.0, preset="stephan2007_3t")
bold_arr = np.asarray(bold_rww, dtype=np.float64)
ts_rww = (bold_arr[:, 0, :, 0] if bold_arr.ndim == 4 else bold_arr)[60:]
print(f"ReducedWongWang + BOLD elapsed: {sw_rww.elapsed:.2f} s | shape: {ts_rww.shape}")

# (3) Stationary Linear (OU) null on identical modular SC
lin_sn = Subnetwork(
    name="ctx",
    model=models.Linear(gamma=np.array([-0.25])),
    scheme=integrators.EulerStochastic(
        dt=0.06,
        noise=integrators.noise.Additive(nsig=np.array([0.05]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=tr_s)],
)
lin_sn.projections = [
    intra(lin_sn, "x", "x", weights=sc_mod, lengths=np.zeros_like(sc_mod), cv=1000.0, coupling=Linear(a=0.18)),
]
sw_lin = nb.sweep(
    NetworkSet(subnets=[lin_sn]).configure(),
    simulation_length=864.0 + 36.0,
    burn_in_ms=36.0,
    monitor_period_ms=tr_s,
    initial_states=[np.zeros((1, n_nodes, 1), dtype=np.float32)],
    seed=42,
    device="cpu",
    **{"ctx.intra.a": np.array([0.18])},
)
lin_raw = np.asarray(sw_lin.tavg["ctx"], dtype=np.float64)
ts_lin = (lin_raw[0, :, 0, :, 0] if lin_raw.ndim == 5 else lin_raw[0, :, :, 0])
print(f"Linear null elapsed: {sw_lin.elapsed:.2f} s | shape: {ts_lin.shape}")

# (4) Independent-phase FFT surrogate of empirical data
ts_fft = es20.phase_randomize_surrogate(emp_ts, seed=42)

# %% [markdown]
# ## 3. Quantitative Comparison: Top-5% FC Reconstruction, Heavy Tails & FCD KS

# %%
summary = es20.summarize_model_comparison(
    emp_ts,
    {
        "SupHopf (critical)": ts_hopf,
        "ReducedWongWang + BOLD": ts_rww,
        "Linear (stationary null)": ts_lin,
        "FFT Phase Surrogate": ts_fft,
    },
    labels=labels,
    window_size=40,
    window_step=10,
)
print(f"{'Condition':25s} | {'RSS max/med':11s} | {'p95/med':7s} | {'r(top5%)':8s} | {'r(bot50%)':9s} | {'FCD KS':6s}")
for name, info in summary.items():
    print(
        f"{name:25s} | {info['rss_peak_ratio']:11.2f} | {info['rss_p95_med']:7.2f} | "
        f"{info['r_top5']:8.4f} | {info['r_bot50']:9.4f} | {info['fcd_ks']:6.3f}"
    )

fig_rec = es20.plot_fc_reconstruction_grid(summary, labels)
plt.show()
fig_tail = es20.plot_rss_tails_and_fcd(summary)
plt.show()
