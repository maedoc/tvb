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
# # Reproducing Pajevic et al. (2023): Oligodendrocyte-Mediated Myelin Plasticity (OMP) & Neural Synchronization
#
# **Citation**: Pajevic, S., Plenz, D., Basser, P. J., & Fields, R. D. (2023).
# *Oligodendrocyte-mediated myelin plasticity and its role in neural synchronization*.
# **eLife**, 12, e81982. DOI: [10.7554/eLife.81982](https://doi.org/10.7554/eLife.81982).
# **License**: Paper `CC0` (Public Domain); reference code [`pajevic/OMPmodel`](https://github.com/pajevic/OMPmodel) `GPL-3.0`
# (clean-room Python/TVB implementation below from the published equations).
#
# ## Mathematical Formulation (OMP Plasticity)
# A single oligodendrocyte (OL) myelinating $N_{\text{ax}}$ axons tracks a slow global transient $G(t)$
# triggered by arriving spikes across all axons, a per-axon promoter $M_i(t)$, and conduction delays $\tau_i(t)$:
#
# $$\ddot{G} = -a_g b_g G - (a_g + b_g)\dot{G} + c_g \sum_{i,k}\delta(t - t_{i,k}), \qquad
# \dot{M}_i = -\lambda_A M_i + \lambda_M G(t)\sum_k\delta(t - t_{i,k}),$$
# $$\dot{\tau}_i = r\, f_d(\tau_i) - \lambda_A M_i\, f_m(\tau_i), \qquad
# \dot{r} = r\,\lambda_H(\bar{\tau}_{\text{nom}} - \langle\tau\rangle).$$
#
# > **TVB Architectural Note (Fixed-Delay Ring Buffer)**: Stock TVB `Simulator` compiles axonal
# > conduction delays into a fixed integer-step history ring buffer (`Connectivity.tract_lengths / speed / dt`)
# > at `configure()` time. To represent adaptive conduction-delay plasticity cleanly without modifying TVB
# > core, Section 2 uses an **epoch-based wrapper** that updates `Connectivity.tract_lengths = delays_ms * speed`
# > between TVB `Kuramoto` simulation epochs and tracks global phase synchrony via `analyzers.metric_kuramoto_index`.
#
# ## Paper vs. Demo Scope
# | Aspect | Pajevic et al. (2023) | This Demo |
# |---|---|---|
# | Plasticity equations | `omp1` passive OL-feedback ODEs | **Clean-room Python `omp1` implementation** matching `DefaultValues.txt` |
# | Delay convergence | Correlated bundle (Fig. 2, `nax=10, nol=5`) | 36 epochs × 10 s showing $\sigma_\tau$ collapse |
# | Selective sync | Mixed correlated/uncorrelated bundle (Fig. 3) | 5 correlated + 5 uncorrelated axons |
# | Robustness sweep | $\tau_g$ × jitter sweep (Fig. 4) | 4×4 $\tau_g \times \sigma_{\text{jit}}$ ratio heatmap |
# | Network synchrony | Spike-train arrival spread $\sigma_\tau$ | **TVB `Kuramoto`** + epoch-updated `Connectivity.tract_lengths` + `metric_kuramoto_index` |

# %% [markdown]
# ## 1. Correlated & Selective Synchronization (Figs. 2–3)
#
# We load the published default parameters from `pajevic/OMPmodel` (`DefaultValues.txt`), then simulate
# (a) 10 correlated axons myelinated by 5 chained OLs (`taug=30 ms`, `jitter=1 ms`), and
# (b) a mixed bundle of 5 correlated + 5 uncorrelated axons demonstrating selective delay alignment.

# %%
import matplotlib.pyplot as plt
import numpy as np
from paper_reproductions import pajevic2023 as p23

meta = p23.load_omp_defaults(synthetic=False)
print(f"Data source: {meta['source']} | defaults: taunom={meta['params']['taunom']} ms, taug={meta['params']['taug']} ms, nax={meta['params']['nax']}, nol={meta['params']['nol']}")

corr_res = p23.run_omp_experiment(n_epochs=36, epoch_s=10.0, taug=30.0, jitter=1.0, mixed=False, seed=42)
mixed_res = p23.run_omp_experiment(n_epochs=36, epoch_s=10.0, taug=30.0, jitter=1.0, mixed=True, seed=42)

print(
    f"Fig. 2 (correlated n=10): σ_τ {corr_res['spread_all'][0]:.2f} → {corr_res['spread_all'][-1]:.2f} ms "
    f"({100.0 * (1.0 - corr_res['spread_all'][-1] / corr_res['spread_all'][0]):.1f}% reduction)"
)
print(
    f"Fig. 3 (mixed 5+5)      : corr σ_τ {mixed_res['spread_corr'][0]:.2f} → {mixed_res['spread_corr'][-1]:.2f} ms "
    f"| uncorr σ_τ {mixed_res['spread_uncorr'][0]:.2f} → {mixed_res['spread_uncorr'][-1]:.2f} ms"
)
fig_1 = p23.plot_omp_sync_and_selective(corr_res, mixed_res)
plt.show()

# %% [markdown]
# ## 2. Parameter Robustness Sweep (Fig. 4) & TVB `Kuramoto` Epoch-Based Adaptive Delays
#
# We sweep the oligodendrocyte transient response constant $\tau_g \in [10, 20, 30, 50]\text{ ms}$
# and input jitter $\sigma_{\text{jit}} \in [1, 3, 5, 10]\text{ ms}$, then embed the evolving axonal
# delays $\tau_i(t)$ directly into a 10-node TVB `Kuramoto` network across plasticity epochs
# (updating `Connectivity.tract_lengths = delays_ms * speed` at each epoch boundary).

# %%
taug_vals = np.array([10.0, 20.0, 30.0, 50.0])
jitter_vals = np.array([1.0, 3.0, 5.0, 10.0])
sw_res = p23.sweep_omp_robustness(taug_vals, jitter_vals, seed=42)
print(f"Fig. 4 sweep: min ratio={sw_res['spread_ratio'].min():.2f}, max ratio={sw_res['spread_ratio'].max():.2f}")

tvb_res = p23.run_tvb_kuramoto_omp_epochs(corr_res["delays_ms"], sim_len_ms=1500.0, dt_ms=0.5, seed=42)
print(
    f"TVB Kuramoto adaptive delays: σ_τ {tvb_res['spread_ms'][0]:.2f} → {tvb_res['spread_ms'][-1]:.2f} ms "
    f"| mean R {tvb_res['kuramoto_r'][0]:.3f} → {tvb_res['kuramoto_r'][-1]:.3f}"
)
fig_2 = p23.plot_omp_sweep_and_tvb(sw_res, tvb_res)
plt.show()
