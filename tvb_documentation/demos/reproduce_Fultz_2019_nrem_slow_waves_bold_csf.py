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
# # Reproducing Fultz et al. (2019): Coupled EEG Slow Waves, BOLD & CSF Inflow in Human Sleep
#
# **Citation**: Fultz, N. E., Bonmassar, G., Setsompop, K., Stickgold, R. A., Rosen, B. R.,
# Polimeni, J. R., & Lewis, L. D. (2019).
# *Coupled electrophysiological, hemodynamic, and cerebrospinal fluid oscillations in human sleep.*
# **Science**, 366(6465), 628–631.
# DOI: [10.1126/science.aax5440](https://doi.org/10.1126/science.aax5440).
#
# **Licensing Note**: The companion *Science* article is non-CC-BY (AAAS subscription) and Figshare article
# [`9992054`](https://doi.org/10.6084/m9.figshare.9992054.v1) lists an unspecified license. No manuscript
# PDF figure is copied, embedded, or composed here — all empirical panels are rendered directly from the
# publicly downloadable `sleepdata.mat` ROI time series (2.29 MB, 200 ms resolution).
#
# ## Mathematical Formulation
# We simulate whole-brain cortical population dynamics with TVB's second-order adaptive exponential mean-field
# model (`models.ZerlautAdaptationSecondOrder`) across a spike-frequency adaptation sweep (`b_e = 0 → 60 pA`,
# wake asynchronous → NREM slow-wave regime). Population firing rates are projected through TVB's 62-channel
# surface EEG leadfield to extract the 0.2–4 Hz delta envelope, transformed via `apply_balloon_windkessel`
# (`TR = 200 ms`) into global BOLD, and coupled to a thresholded negative-derivative CSF inflow proxy with
# causal venous outflow lag $\tau_{\mathrm{v}}$:
#
# $$\mathrm{CSF}(t) = \Big(\max\!\big(0, -\tfrac{d\,\mathrm{BOLD}}{dt}\big) * h_{\tau_{\mathrm{v}}}\Big)(t),
#   \qquad h_{\tau}(t) \propto \tfrac{t}{\tau}\,e^{-t/\tau}.$$
#
# ## Paper vs. Demo Scope
# | Aspect | Fultz et al. (2019) | This Demo |
# |---|---|---|
# | Empirical Data | Simultaneous fast fMRI + EEG + fourth-ventricle CSF | Figshare `9992054` `sleepdata.mat` (176 sleep, 45 wake epochs, 200 ms) |
# | Neural Model | Conceptual neurovascular–CSF coupling hypothesis | TVB `ZerlautAdaptationSecondOrder` on `connectivity_76.zip` (`b_e` sweep) |
# | EEG Delta | Scalp EEG 0.2–4 Hz Hilbert envelope | 62-ch surface leadfield → temporal demean + spatial CAR → 0.2–4 Hz Hilbert envelope |
# | Hemodynamics & CSF | Fast EPI BOLD + fourth-ventricle inflow | Global-mean proxy: `apply_balloon_windkessel(e_glob, preset="stephan2007_3t", tr_ms=200.0)` → lagged `max(0, −dBOLD/dt)` (shared global drive scale across `b_e`) |

# %% [markdown]
# ## 1. Empirical Coupled EEG–BOLD–CSF Oscillations (`sleepdata.mat`)
#
# We load Figshare `9992054` `sleepdata.mat` (`alldata` shape `(221, 450, 3)`, 90 s epochs at `dt = 0.2 s`),
# comparing sleep (`state = 1`) and wake (`state = 2`) slow-wave CSF power spectra (~0.02–0.08 Hz) and
# lagged `BOLD ↔ CSF` / `−dBOLD/dt ↔ CSF` cross-correlations.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import fultz2019 as f19

emp = f19.load_fultz2019_data()
emp_stats = f19.analyze_empirical_sleep_data(emp)
print(f"Source: {emp['source']} | alldata shape: {emp['alldata'].shape} | dt = {emp['dt_s']} s")
for state in ("sleep", "wake"):
    s = emp_stats[state]
    ibc = int(np.argmin(s["xcorr_bold_csf"]))
    idc = int(np.argmax(s["xcorr_neg_dbold_csf"]))
    print(
        f"  {state:5s} (n={s['n_epochs']:3d}) | CSF_std={s['csf_std']:5.2f} | "
        f"slow_BP(CSF)={s['csf_slow_bp']:6.2f} | min r(BOLD,CSF)={s['xcorr_bold_csf'][ibc]:.3f}@{s['lags_s'][ibc]:+.1f}s | "
        f"max r(-dBOLD/dt,CSF)={s['xcorr_neg_dbold_csf'][idc]:.3f}@{s['lags_s'][idc]:+.1f}s"
    )

fig_emp = f19.plot_empirical_fultz2019(emp_stats)
plt.show()

# %% [markdown]
# ## 2. Visible TVB `ZerlautAdaptationSecondOrder` Adaptation (`b_e`) Sweep
#
# On `connectivity_76.zip` (symmetrized, zero-diagonal, row-max normalized), we sweep spike-frequency
# adaptation `b_e ∈ [0, 20, 40, 60] pA` using `nb.sweep` (`dt = 0.5 ms`, `monitor='tavg'`,
# `monitor_period = 40` steps = 20 ms, `simulation_length = 100 s`, `burn_in_ms = 10 s`, `seed = 42`).

# %%
conn = Connectivity.from_file("connectivity_76.zip")
conn.weights = 0.5 * (conn.weights + conn.weights.T)
np.fill_diagonal(conn.weights, 0.0)
conn.weights /= float(conn.weights.sum(axis=1).max())
conn.configure()
w = conn.weights.copy()
lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths, 0.0)

model = models.ZerlautAdaptationSecondOrder(
    E_L_e=np.array([-63.0]),
    E_L_i=np.array([-65.0]),
    a_e=np.array([0.0]),
    b_e=np.array([0.0]),
    a_i=np.array([0.0]),
    b_i=np.array([0.0]),
    tau_w_e=np.array([500.0]),
    tau_w_i=np.array([1.0]),
    T=np.array([20.0]),
    external_input_ex_ex=np.array([0.315e-3]),
    external_input_ex_in=np.array([0.0]),
    external_input_in_ex=np.array([0.315e-3]),
    external_input_in_in=np.array([0.0]),
    K_ext_e=np.array([400]),
    K_ext_i=np.array([0]),
    weight_noise=np.array([1e-4]),
    tau_OU=np.array([5.0]),
)
ctx_sn = Subnetwork(
    name="ctx",
    model=model,
    scheme=integrators.EulerStochastic(
        dt=0.5,
        noise=integrators.noise.Additive(nsig=np.array([0.0] * 7 + [1.0]), noise_seed=42),
    ),
    nnodes=conn.number_of_regions,
    monitors=[monitors.TemporalAverage(period=20.0)],
)
ctx_sn.projections = [intra(ctx_sn, "E", "E", weights=w, lengths=lengths, cv=4.0, coupling=Linear(a=0.008))]
nets = NetworkSet(subnets=[ctx_sn]).configure()

b_grid = np.array([0.0, 20.0, 40.0, 60.0], dtype=np.float64)
sweep_res = nb.sweep(
    nets,
    simulation_length=100000.0,
    burn_in_ms=10000.0,
    monitor="tavg",
    monitor_period=40,
    seed=42,
    device="cpu",
    **{"ctx.b_e": b_grid},
)
tavg_all = np.asarray(sweep_res.tavg["ctx"], dtype=np.float64)
print(f"nb.sweep elapsed: {sweep_res.elapsed_seconds:.2f} s | tavg shape: {tavg_all.shape}")

# %% [markdown]
# ## 3. EEG Delta Envelope → Balloon–Windkessel BOLD → CSF Inflow Lag Comparison
#
# In this `100 s` `Zerlaut` sweep with shared global drive scale (simplified global-mean BW proxy) and `preset="stephan2007_3t"`,
# `E_std` peaks at `b_e = 20 pA` (`0.00027`, driving a 4.7× `BW BOLD std` peak at `0.00107` vs. `0.00023` at `b_e = 0 pA`),
# `min r(BOLD, CSF)` reaches `-0.61` to `-0.73` near `-1.2` to `-1.0 s` (closer to empirical `-2.2 s` than the legacy preset),
# and `max r(δ, BOLD)` ranges across `0.10–0.16` after temporal demeaning + spatial CAR. Note the lag convention: `lagged_corr(x, y)` evaluates
# `corr(x(t), y(t + lag))`, so a negative trough lag means CSF inflow leads the BOLD minimum.

# %%
gain_reg = f19.load_region_eeg_gain(conn.number_of_regions)
sim_out = f19.simulate_eeg_bold_csf_from_tavg(tavg_all, b_grid, gain_reg, dt_tavg_ms=20.0, tr_ms=200.0)
for row in sim_out["runs"]:
    ibc = int(np.argmin(row["xcorr_bold_csf"]))
    idb = int(np.argmax(row["xcorr_delta_bold"]))
    print(
        f"  b_e={row['b_e']:4.0f} pA | E_std={row['e_std']:.5f} | BOLD_std={row['bold_std']:.5f} | "
        f"min r(BOLD,CSF)={row['xcorr_bold_csf'][ibc]:.3f}@{row['lags_s'][ibc]:+.1f}s | "
        f"max r(δ,BOLD)={row['xcorr_delta_bold'][idb]:.3f}@{row['lags_s'][idb]:+.1f}s"
    )

fig_sim = f19.plot_tvb_fultz2019_comparison(emp_stats, sim_out)
plt.show()
