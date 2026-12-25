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
# # Reproducing Gao et al. (2020): Cortical Hierarchy of iEEG Intrinsic Neuronal Timescales
#
# **Citation**: Gao, R., van den Brink, R. L., Pfeffer, T., & Voytek, B. (2020).
# *Neuronal timescales are functionally dynamic and shaped by cortical microarchitecture*.
# **eLife**, 9, e61277.
# DOI: [10.7554/eLife.61277](https://doi.org/10.7554/eLife.61277) | License: **CC-BY 4.0**.
#
# ## Empirical Data & Mathematical Formulation
# Human resting-state intracranial EEG power spectra from the **MNI Open iEEG Atlas** (1,722 finite `tau > 0` bipolar channels in `df_human.csv`; note the published eLife text reports 1,772 channels across 106 patients and 38 cortical regions; Frauscher et al., 2018) are parameterized with a Lorentzian aperiodic model:
#
# $$L(f) = b - \log_{10}\!\big(k + f^{\chi}\big), \qquad f_{\mathrm{knee}} \approx k^{1/\chi}, \qquad \tau = \frac{1}{2\pi f_{\mathrm{knee}}},$$
#
# where $f_{\mathrm{knee}} = k^{1/\chi}$ is exact for $\chi = 2$ and approximate otherwise.
#
# Across the cortical hierarchy, intrinsic neuronal timescales $\tau$ increase from unimodal sensory/motor cortex to transmodal association cortex, correlating **negatively** with `T1w/T2w` myelination proxy and **negatively** with Burt et al. gene-expression `gPC1` (where positive `gPC1` marks visual/sensory cortex such as `V1..V4` and negative `gPC1` marks limbic/association cortex). The paper reports Spearman rank correlations (`ρ = -0.47` for `T1w/T2w`, `ρ = -0.60` for `gPC1`); we report both Spearman `ρ` and Pearson `r` below.
#
# To model this gradient mechanistically in TVB, we simulate a 68-region cortical network (`ZerlautAdaptationSecondOrder`) whose local mean-field relaxation time constant $T_i$ varies linearly along a sensory-to-transmodal hierarchy proxy $h_i \in [0, 1]$:
#
# $$T_i = T_0 + \Delta T \, h_i.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Gao et al. (2020) | This Demo |
# |---|---|---|
# | Empirical iEEG | MNI Open iEEG Atlas (text: 1,772 channels) + Glasser-180 features | **Exact live CSV tables** (`df_human.csv`: 1,722 finite rows in s; `df_human_features.csv` in ms) from `rdgao/field-echos` |
# | Spectral & stats | Median Welch (1 s Hamming, 0.5 s overlap) + FOOOF peak removal; Spearman `ρ` (`-0.47`, `-0.60`) | Mean Welch PSD without FOOOF Gaussian peak removal; reports **both** Spearman `ρ` and Pearson `r` |
# | Microarchitecture | T1w/T2w, gene PC1, laminar thickness, receptor maps | Live empirical `T1T2` and `gPC1` correlations on Glasser-180 |
# | Forward signal | Bipolar clinical SEEG contacts | Parcel-level LFP proxy (`monitors.TemporalAverage`, 500 Hz) on DK-68 (no clinical montage bundled) |
# | Mechanistic model | Synaptic/NMDA/GABA timescale discussion | Explicit TVB `ZerlautAdaptationSecondOrder` + `ΔT` gradient sweep |

# %% [markdown]
# ## 1. Empirical MNI Open iEEG Atlas Topography & Microarchitecture (Figs. 2–3)
#
# We download and parse `df_human.csv` (1,722 finite `tau > 0` channels vs. 1,772 cited in the published eLife text; `tau` stored in **seconds**, converted to ms) and `df_human_features.csv` (180 Glasser parcels; `tau` stored in **ms**), caching locally in `cache_dir("gao2020")`. Note that empirical lobe-level medians are relatively flat (~13.4–16.9 ms) because the hierarchy varies mainly *within* lobes rather than between lobe averages, and OLS `p`-values below do not apply spatial-autocorrelation-preserving spin nulls (unlike Gao et al., 2020).

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from tvb.analyzers import spectral
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from paper_reproductions import data_utils, gao2020

dataset = gao2020.load_gao2020_dataset()
emp_human = dataset["human"]
emp_features = dataset["features"]

print(
    f"Synthetic fallback: {dataset['is_synthetic']} | "
    f"iEEG channels: {len(emp_human['tau_ms'])} | Glasser parcels: {len(emp_features['tau_ms'])}"
)
print(
    f"Empirical Glasser-180 tau range: {emp_features['tau_ms'].min():.1f}–{emp_features['tau_ms'].max():.1f} ms "
    f"(median {np.median(emp_features['tau_ms']):.1f} ms)"
)
print(
    f"T1w/T2w: r={pearsonr(emp_features['logtau'], emp_features['t1t2']).statistic:+.3f}, "
    f"rho={spearmanr(emp_features['logtau'], emp_features['t1t2']).statistic:+.3f} | "
    f"gPC1: r={pearsonr(emp_features['logtau'], emp_features['gpc1']).statistic:+.3f}, "
    f"rho={spearmanr(emp_features['logtau'], emp_features['gpc1']).statistic:+.3f}"
)

fig_2 = gao2020.plot_fig2_empirical_ieeg(emp_human)
plt.show()
fig_3 = gao2020.plot_fig3_microarchitecture(emp_features)
plt.show()

# %% [markdown]
# ## 2. Whole-Brain `ZerlautAdaptationSecondOrder` Model with Graded Timescales
#
# We load TVB's bundled DK-68 connectome, construct a normalized sensory-to-transmodal hierarchy proxy $h \in [0, 1]$, and explicitly instantiate `models.ZerlautAdaptationSecondOrder` with $T_i = 10 + 35\,h_i\text{ ms}$ (and $\tau_e = \tau_i = 5\text{ ms}$). We sample the population firing rate $E$ at 500 Hz via `monitors.TemporalAverage(period=2.0)` as a parcel-level LFP proxy and fit Lorentzian knees using `spectral.compute_welch_psd` and `spectral.detrend_one_over_f`.

# %%
dk68 = data_utils.load_dk68_connectome(speed_m_s=10.0)
h_proxy = gao2020.build_dk68_hierarchy_proxy(dk68["labels"], dk68["centres"])
n_nodes = len(h_proxy)

T_vec = 10.0 + 35.0 * h_proxy
z_model = models.ZerlautAdaptationSecondOrder(
    T=T_vec,
    tau_e=np.full(n_nodes, 5.0),
    tau_i=np.full(n_nodes, 5.0),
    variables_of_interest=("E",),
)
# Drive only ou_drift (index 7) with stochastic noise; never inject white noise into variances C_ee, C_ei, C_ii
NSIG_OU_ONLY = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-3], dtype=np.float64)

ctx_sn = Subnetwork(
    name="ctx",
    model=z_model,
    scheme=integrators.EulerStochastic(
        dt=0.5,
        noise=integrators.noise.Additive(nsig=NSIG_OU_ONLY, noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=2.0)],
)
ctx_sn.projections = [
    intra(
        ctx_sn,
        "E",
        "E",
        weights=dk68["weights"],
        lengths=dk68["lengths_mm"],
        cv=10.0,
        coupling=MosaicLinear(a=0.5),
    )
]
sim = Simulator(
    nets=NetworkSet(subnets=[ctx_sn]).configure(),
    simulation_length=12000.0,
    backend="cpp",
).configure()
sim.run(initial_conditions=[np.zeros((8, n_nodes, 1), dtype=np.float32)])
t_ms, y_out = sim.local_results["ctx"][0]
e_post = np.asarray(y_out[t_ms >= 2000.0, 0, :, 0], dtype=np.float64)

freqs, psd_sim = spectral.compute_welch_psd(e_post, fs=500.0, nperseg=512, axis=0)
_, slope_1f, _ = spectral.detrend_one_over_f(freqs, psd_sim, fit_range=(15.0, 80.0), axis=0)
fits_sim = gao2020.fit_population_knees(freqs, psd_sim, fmin=1.5, fmax=80.0)

r_hier = float(pearsonr(h_proxy, fits_sim["log_tau_ms"]).statistic)
rho_hier = float(spearmanr(h_proxy, fits_sim["log_tau_ms"]).statistic)
print(
    f"Simulated tau range: {fits_sim['tau_ms'].min():.1f}–{fits_sim['tau_ms'].max():.1f} ms | "
    f"median Lorentzian R²: {np.median(fits_sim['r2']):.3f} | "
    f"median exponent chi: {np.median(fits_sim['chi']):.2f} | "
    f"high-freq 1/f slope: {np.median(slope_1f):.2f}"
)
print(f"Hierarchy correlation: r={r_hier:+.3f}, Spearman rho={rho_hier:+.3f}")

# %% [markdown]
# ## 3. Homogeneous vs. Graded Time-Constant Sweep & Empirical Comparison
#
# We sweep the heterogeneity slope $\Delta T \in \{0, 10, 20, 30, 40\}\text{ ms}$ (keeping the mean around $\sim 10 + 0.5\Delta T\text{ ms}$) to verify that regional microarchitectural heterogeneity—rather than connectome degree alone—drives the broad unimodal-to-transmodal timescale span observed in the MNI Open iEEG Atlas (at $\Delta T = 0$, nonzero $r$ reflects single-seed finite-duration fluctuation).

# %%
sweep_slopes = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
sweep_r = np.zeros_like(sweep_slopes)
sweep_tau_min = np.zeros_like(sweep_slopes)
sweep_tau_max = np.zeros_like(sweep_slopes)

for i, dt_slope in enumerate(sweep_slopes):
    t_i = 10.0 + float(dt_slope) * h_proxy
    m_i = models.ZerlautAdaptationSecondOrder(
        T=t_i,
        tau_e=np.full(n_nodes, 5.0),
        tau_i=np.full(n_nodes, 5.0),
        variables_of_interest=("E",),
    )
    sn_i = Subnetwork(
        name="ctx",
        model=m_i,
        scheme=integrators.EulerStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(nsig=NSIG_OU_ONLY, noise_seed=42 + i),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=2.0)],
    )
    sn_i.projections = [
        intra(
            sn_i,
            "E",
            "E",
            weights=dk68["weights"],
            lengths=dk68["lengths_mm"],
            cv=10.0,
            coupling=MosaicLinear(a=0.5),
        )
    ]
    sim_i = Simulator(
        nets=NetworkSet(subnets=[sn_i]).configure(),
        simulation_length=10000.0,
        backend="cpp",
    ).configure()
    sim_i.run(initial_conditions=[np.zeros((8, n_nodes, 1), dtype=np.float32)])
    ti_ms, yi = sim_i.local_results["ctx"][0]
    ei = np.asarray(yi[ti_ms >= 2000.0, 0, :, 0], dtype=np.float64)
    fi, pi = spectral.compute_welch_psd(ei, fs=500.0, nperseg=512, axis=0)
    fit_i = gao2020.fit_population_knees(fi, pi, fmin=1.5, fmax=80.0)
    sweep_r[i] = float(pearsonr(h_proxy, fit_i["log_tau_ms"]).statistic)
    sweep_tau_min[i] = float(fit_i["tau_ms"].min())
    sweep_tau_max[i] = float(fit_i["tau_ms"].max())
    print(f"ΔT={dt_slope:4.1f} ms | r={sweep_r[i]:+.3f} | tau={sweep_tau_min[i]:4.1f}–{sweep_tau_max[i]:4.1f} ms")

fig_4 = gao2020.plot_tvb_vs_empirical(
    freqs,
    psd_sim,
    fits_sim,
    h_proxy,
    emp_features,
    sweep_slopes,
    sweep_r,
    sweep_tau_min,
    sweep_tau_max,
)
plt.show()
