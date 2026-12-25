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
# > **OL Transient Kernel**: Paper Eqs. (7)–(8) and (19)–(20) define the OL transient as a
# > difference of two exponentials $G(t) = (2 q_a/\tau_G) e^{-t/\tau_G}(1 - e^{-t/\tau_G})$
# > ($a_g = 2/\tau_G, b_g = 1/\tau_G$, peak at $\tau_G \ln 2$, integral $q_a$). `_advance_omp_exact_state`
# > integrates this exact two-exponential kernel analytically using the decay rates returned by
# > `omp_release_coeffs(0.5 * tau_g, tau_g, q_a)`.
# >
# > **TVB Architectural Note (Fixed-Delay Ring Buffer)**: Stock TVB `Simulator` compiles axonal
# > conduction delays into a fixed integer-step history ring buffer (`Connectivity.tract_lengths / speed / dt`)
# > at `configure()` time. To represent adaptive conduction-delay plasticity cleanly without modifying TVB
# > core, Section 2 uses an **epoch-based wrapper** that updates `Connectivity.tract_lengths = delays_ms * speed`
# > between TVB `Kuramoto` simulation epochs and tracks global phase synchrony via `analyzers.metric_kuramoto_index`.
#
# ## Paper vs. Demo Scope
# | Aspect | Pajevic et al. (2023) | This Demo |
# |---|---|---|
# | Plasticity equations | `omp1` passive OL-feedback ODEs (two-exp kernel, Eqs. 7–8/19–20) | **Clean-room Python `omp1` implementation** matching `DefaultValues.txt` (exact two-exponential propagator via `omp_release_coeffs()`) |
# | Delay convergence | Correlated bundle (*eLife* Fig. 3, `nax=10, nol=5`) | 36 epochs × 10 s showing $\sigma_\tau$ collapse (`cf. Fig. 3`) |
# | Selective sync | Mixed correlated/uncorrelated bundle (*eLife* Fig. 4) | 5 correlated + 5 uncorrelated axons, mean ± SD over `n_seeds=5` (`cf. Fig. 4`) |
# | Robustness sweep | $\tau_g$ × jitter sweep (cf. *eLife* Fig. 3E) | Custom 4×4 $\tau_g \times \sigma_{\text{jit}}$ ratio heatmap |
# | Network synchrony | Spike-train arrival spread $\sigma_\tau$ | **TVB `Kuramoto`** + epoch-updated `Connectivity.tract_lengths` + `metric_kuramoto_index` |

# %% [markdown]
# ## 1. Correlated & Selective Synchronization (cf. *eLife* Figs. 3–4)
#
# We load the published default parameters from `pajevic/OMPmodel` (`DefaultValues.txt`), then simulate
# (a) 10 correlated axons myelinated by 5 chained OLs (`taug=30 ms`, `jitter=1 ms`), and
# (b) a mixed bundle of 5 correlated + 5 uncorrelated axons (averaged over `n_seeds=5`) demonstrating selective delay alignment.

# %%
import matplotlib.pyplot as plt
import numpy as np
from paper_reproductions import pajevic2023 as p23

meta = p23.load_omp_defaults(synthetic=False)
active_cfg = dict(p23.DEFAULT_PARAMS)
print(
    f"Reference DefaultValues.txt ({meta['source']}) sweep ranges: "
    f"taug={meta['sweep_ranges'].get('taug', [])}, "
    f"taus={meta['sweep_ranges'].get('taus', [])}, "
    f"lamm={meta['sweep_ranges'].get('lamm', [])}, "
    f"lama={meta['sweep_ranges'].get('lama', [])}, "
    f"lamh={meta['sweep_ranges'].get('lamh', [])}"
)
print(
    "Active run_omp_experiment params (passed via override): "
    f"taunom={active_cfg['taunom']} ms, taug={active_cfg['taug']} ms, taus={active_cfg['taus']} ms, "
    f"lamm={active_cfg['lamm']}, lama={active_cfg['lama']}, lamh={active_cfg['lamh']}, "
    f"nax={active_cfg['nax']}, nol={active_cfg['nol']}"
)

corr_res = p23.run_omp_experiment(
    n_epochs=36, epoch_s=10.0, taug=active_cfg["taug"], jitter=1.0, mixed=False, seed=42, override=active_cfg
)
mixed_res = p23.run_omp_mixed_ensemble(
    n_seeds=5, base_seed=42, n_epochs=36, epoch_s=10.0, taug=active_cfg["taug"], jitter=1.0, override=active_cfg
)

print(
    f"cf. Fig. 3 (correlated n=10): σ_τ {corr_res['spread_all'][0]:.2f} → {corr_res['spread_all'][-1]:.2f} ms "
    f"({100.0 * (1.0 - corr_res['spread_all'][-1] / corr_res['spread_all'][0]):.1f}% reduction; "
    f"mean delay {corr_res['delays_ms'][0].mean():.1f} → {corr_res['delays_ms'][-1].mean():.1f} ms, "
    "transient undershoot below taunom=50 ms gradually recovering under lamh homeostasis)"
)
print(
    f"cf. Fig. 4 (mixed 5+5, mean±SD over n=5 seeds): "
    f"corr σ_τ {mixed_res['spread_corr'][0]:.2f}±{mixed_res['spread_corr_std'][0]:.2f} → "
    f"{mixed_res['spread_corr'][-1]:.2f}±{mixed_res['spread_corr_std'][-1]:.2f} ms | "
    f"uncorr σ_τ {mixed_res['spread_uncorr'][0]:.2f}±{mixed_res['spread_uncorr_std'][0]:.2f} → "
    f"{mixed_res['spread_uncorr'][-1]:.2f}±{mixed_res['spread_uncorr_std'][-1]:.2f} ms"
)
fig_1 = p23.plot_omp_sync_and_selective(corr_res, mixed_res)
plt.show()

# %% [markdown]
# ## 2. Custom Robustness Sweep (cf. *eLife* Fig. 3E) & TVB `Kuramoto` Epoch-Based Adaptive Delays
#
# We sweep the oligodendrocyte transient response constant $\tau_g \in [10, 20, 30, 50]\text{ ms}$
# and input jitter $\sigma_{\text{jit}} \in [1, 3, 5, 10]\text{ ms}$, then embed the evolving axonal
# delays $\tau_i(t)$ directly into a 10-node TVB `Kuramoto` network across plasticity epochs
# (updating `Connectivity.tract_lengths = delays_ms * speed` at each epoch boundary).

# %%
from tvb.analyzers import metric_kuramoto_index
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, simulator

taug_vals = np.array([10.0, 20.0, 30.0, 50.0])
jitter_vals = np.array([1.0, 3.0, 5.0, 10.0])
sw_res = p23.sweep_omp_robustness(taug_vals, jitter_vals, seed=42)
print(f"Custom tau_g x jitter sweep (cf. Fig. 3E): min ratio={sw_res['spread_ratio'].min():.2f}, max ratio={sw_res['spread_ratio'].max():.2f}")

# Epoch-based TVB Kuramoto wrapper updating Connectivity.tract_lengths = delays * speed.
# Note: symmetrized pairwise delays 0.5*(τ_i + τ_j) scale delay std by 1/√2 relative to
# one-way source-axon arrival delays τ_j. We run BOTH arrival-delay (lag_phi) init and an
# unconfounded identical-seed random_init comparison so R_end reflects true delay alignment.
omp_delays = corr_res["delays_ms"]
epoch_indices = np.linspace(0, omp_delays.shape[0] - 1, 7, dtype=int)
tvb_res = p23.run_tvb_kuramoto_omp_epochs(
    omp_delays,
    epoch_indices=epoch_indices,
    sim_len_ms=2500.0,
    dt_ms=0.5,
    init_mode="lag_phi",
    symmetric_delays=True,
    seed=42,
)
tvb_rand = p23.run_tvb_kuramoto_omp_epochs(
    omp_delays,
    epoch_indices=np.array([epoch_indices[0], epoch_indices[-1]]),
    sim_len_ms=2500.0,
    dt_ms=0.5,
    init_mode="random",
    symmetric_delays=True,
    seed=42,
)
print(
    f"TVB Kuramoto (lag_phi init, 0.5*(τ_i+τ_j) [1/√2 std]): σ_τ {tvb_res['spread_ms'][0]:.2f} → {tvb_res['spread_ms'][-1]:.2f} ms "
    f"| R_init {tvb_res['kuramoto_r_init'][0]:.3f} → {tvb_res['kuramoto_r_init'][-1]:.3f} "
    f"| R_mean {tvb_res['kuramoto_r'][0]:.3f} → {tvb_res['kuramoto_r'][-1]:.3f} "
    f"| R_end {tvb_res['kuramoto_r_end'][0]:.3f} → {tvb_res['kuramoto_r_end'][-1]:.3f}"
)
print(
    f"Unconfounded identical-seed random_init check: "
    f"Epoch 0 (R_init={tvb_rand['kuramoto_r_init'][0]:.3f}, R_mean={tvb_rand['kuramoto_r'][0]:.3f}, R_end={tvb_rand['kuramoto_r_end'][0]:.3f}) "
    f"vs. Epoch {epoch_indices[-1]} (R_init={tvb_rand['kuramoto_r_init'][-1]:.3f}, R_mean={tvb_rand['kuramoto_r'][-1]:.3f}, R_end={tvb_rand['kuramoto_r_end'][-1]:.3f})"
)
fig_2 = p23.plot_omp_sweep_and_tvb(sw_res, tvb_res)
plt.show()
