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
# # Reproducing Dunstan et al. (2023): Global Nonlinear Parameter Mapping & Degeneracy in Neural Mass Models
#
# **Citation**: Dunstan, D. M., Richardson, M. P., Abela, E., Akman, O. E., & Goodfellow, M. (2023).
# *Global nonlinear approach for mapping parameters of neural mass models.*
# **PLOS Computational Biology**, 19(3), e1010985.
# DOI: [10.1371/journal.pcbi.1010985](https://doi.org/10.1371/journal.pcbi.1010985) (CC-BY 4.0).
# **Data Repository**: [domdunstan/NerualMassModellingToolbox](https://github.com/domdunstan/NerualMassModellingToolbox) (MIT).
#
# ## Scientific Concept
# Fitting biophysically grounded cortical neural mass models (e.g., the 10-ODE Liley model in Dunstan et al.,
# which extends the Jansen–Rit family with synaptic reversal potentials) to resting-state EEG often
# suffers from **parameter degeneracy and sloppy directions**: distinct parameter vectors can generate
# nearly identical power spectra. Dunstan et al. (2023) demonstrate how **multi-objective optimization** across
# complementary spectral and waveform/network features exposes trade-offs hidden by single-objective scalar losses and
# separates healthy **Control** EEG from **Focal Epilepsy (FE)** EEG.
#
# ## Paper vs. Demo Scope
# | Aspect | Dunstan et al. (2023) | This Demo |
# |---|---|---|
# | Empirical EEG | `Control_EEG_data.mat` & `FE_EEG_data.mat` (`20 × 5120`, 256 Hz) | **Exact same `.mat` files** (< 1 MB each) |
# | Neural mass model | **10-ODE Liley NMM** (Table 1, 22 params, reversal potentials $h_e^{\mathrm{eq}}, h_i^{\mathrm{eq}}$, `dt = 0.0125 ms`) | **Stock 6-ODE `models.JansenRit` surrogate** (`y1 - y2` proxy; no Liley model in stock TVB) |
# | Optimization objectives | PSD + **weighted horizontal visibility graph (wHVG)** via **Jensen–Shannon divergence (JSD, Eq. 11)** | PSD shape (`1 - r`), peak-frequency error, and **spectral entropy + kurtosis** |
# | Single- vs. multi-objective | GA / NSGA-II (`gamultiobj`, MATLAB/MEX) | **TVB `FitProblem` + `PSDPearsonTarget`** & C++ **`nb.sweep` Pareto front** |
# | Identifiability & regimes | Recovered ensembles + `Eigenvalues.m` | **TVB native `NPE` posterior ridges** + `LinearizedMoments.network_jacobian` |

# %% [markdown]
# ## 1. Load Empirical Control & Focal Epilepsy EEG (`fs = 256 Hz`)

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.fit import FitParameter, FitProblem, PSDPearsonTarget
from tvb.simulator.mosaic import NetworkSet, Subnetwork

from paper_reproductions import dunstan2023 as d23

eeg_data = d23.load_dunstan2023_data(synthetic=False)
ctrl_eeg = np.asarray(eeg_data["control_eeg"], dtype=np.float64)
fe_eeg = np.asarray(eeg_data["fe_eeg"], dtype=np.float64)
fs_hz = float(eeg_data["fs_hz"])

ctrl_feat = d23.compute_eeg_features(ctrl_eeg, fs_hz)
fe_feat = d23.compute_eeg_features(fe_eeg, fs_hz)
print(
    f"Loaded dunstan2023 (synthetic={eeg_data['is_synthetic']}): "
    f"Control={ctrl_eeg.shape} (peak={ctrl_feat['peak_hz']:.1f} Hz, H={ctrl_feat['spec_entropy']:.3f}) | "
    f"FE={fe_eeg.shape} (peak={fe_feat['peak_hz']:.1f} Hz, H={fe_feat['spec_entropy']:.3f})"
)

# %% [markdown]
# ## 2. Visible Stock `models.JansenRit` Setup, `FitProblem` & Global Prior `nb.sweep`
#
# First we declare a differentiable single-objective **`FitProblem`** with **`PSDPearsonTarget`** against
# the empirical Control PSD to evaluate point-loss sensitivity. Then we run a fast C++ **`nb.sweep`** over
# **4096 prior draws** of `(A, B, a, b)` to compare single-objective best loss against the multi-objective
# Pareto frontier (`PSD shape`, `peak frequency`, `spectral entropy + kurtosis` — used here as a lightweight
# proxy in place of the paper's wHVG + JSD objective, Eq. 11).

# %%
jr_model = models.JansenRit(
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.10]),
    b=np.array([0.05]),
    v0=np.array([6.0]),
    mu=np.array([0.22]),
    variables_of_interest=("y0", "y1", "y2"),
)
sn = Subnetwork(
    name="ctx",
    model=jr_model,
    scheme=integrators.EulerStochastic(
        dt=0.5,
        noise=integrators.noise.Additive(
            nsig=np.array([[0.0], [0.0], [0.0], [0.0], [0.004], [0.0]]),
            noise_seed=42,
        ),
    ),
    nnodes=1,
)
nets = NetworkSet(subnets=[sn]).configure()

# Evaluate a differentiable TVB FitProblem + PSDPearsonTarget on Control PSD.
# Note: PSDPearsonTarget accepts a single integer voi, so this baseline tracks the
# excitatory PSP state (y1) alone, while the global nb.sweep and NPE below use y1 - y2.
# Interpolate empirical 256 Hz PSD onto the exact 250 Hz Welch grid (nperseg=512).
f_250 = np.fft.rfftfreq(512, d=1.0 / 250.0)
m_250 = (f_250 >= 2.0) & (f_250 <= 30.0)
ctrl_psd_250 = np.interp(f_250[m_250], ctrl_feat["freqs"], ctrl_feat["psd_norm"])
ctrl_psd_250 = ctrl_psd_250 / np.maximum(ctrl_psd_250.sum(), 1e-18)
target_psd_obj = PSDPearsonTarget(
    ctrl_psd_250,
    fs=250.0,
    lo=2.0,
    hi=30.0,
    nperseg=512,
    voi=1,
)
fit_prob = FitProblem(
    nets,
    targets=[target_psd_obj],
    params=[
        FitParameter("ctx.A", initial=3.25, bounds=(2.2, 5.0)),
        FitParameter("ctx.B", initial=22.0, bounds=(14.0, 32.0)),
        FitParameter("ctx.a", initial=0.10, bounds=(0.06, 0.14)),
        FitParameter("ctx.b", initial=0.05, bounds=(0.025, 0.075)),
    ],
    simulation_length=4000.0,
    burn_in=1000.0,
    seed=42,
)
z0 = np.array([3.25, 22.0, 0.10, 0.05], dtype=np.float64)
eval0 = fit_prob.evaluate(z0)
print(f"FitProblem (PSDPearsonTarget, voi=1 y1-only, 750>=512 samples) baseline loss={float(eval0.loss):.4f}")

# Global nonlinear exploration over 4096 prior draws via C++ nb.sweep
rng = np.random.default_rng(42)
n_draws = 4096
theta = rng.uniform(d23.PRIOR_LOW, d23.PRIOR_HIGH, size=(n_draws, 4))
ic_jr = np.zeros((6, 1, 1), dtype=np.float32)

sw = nb.sweep(
    nets,
    simulation_length=4000.0,
    burn_in_ms=1000.0,
    monitor="tavg",
    monitor_period_ms=4.0,
    initial_states=[ic_jr],
    seed=42,
    device="cpu",
    **{
        "ctx.A": theta[:, 0],
        "ctx.B": theta[:, 1],
        "ctx.a": theta[:, 2],
        "ctx.b": theta[:, 3],
    },
)
# EEG proxy = EPSP (y1) - IPSP (y2)
traces_all = np.asarray(sw.tavg["ctx"], dtype=np.float64)
eeg_sim = traces_all[:, :, 1, 0, 0] - traces_all[:, :, 2, 0, 0]

feats_sim, obj_ctrl, peaks_sim = d23.extract_batch_features(
    eeg_sim,
    250.0,
    target_freqs=np.asarray(ctrl_feat["freqs"]),
    target_psd_norm=np.asarray(ctrl_feat["psd_norm"]),
    target_peak=float(ctrl_feat["peak_hz"]),
    target_entropy=float(ctrl_feat["spec_entropy"]),
    target_kurt=float(ctrl_feat["kurtosis"]),
)
p_mask = d23.pareto_front_mask(obj_ctrl)
so_idx = int(np.argmin(obj_ctrl[:, 0]))
max_re_pareto = d23.classify_jr_stability(theta[p_mask])
print(
    f"nb.sweep: {n_draws} JR runs in {sw.elapsed:.2f} s | Pareto size={int(p_mask.sum())} | "
    f"SO best PSD loss={obj_ctrl[so_idx, 0]:.3f} (peak err={obj_ctrl[so_idx, 1]:.2f} Hz)"
)

best_sim_feat = d23.compute_eeg_features(eeg_sim[so_idx], 250.0, nperseg=512)
fig_par = d23.plot_eeg_and_pareto(ctrl_feat, fe_feat, obj_ctrl, p_mask, so_idx, max_re_pareto, best_sim_feat=best_sim_feat)
plt.show()

# %% [markdown]
# ## 3. Parameter Non-Identifiability & Degeneracy Ridges via TVB Native `NPE`
#
# Training TVB's native C++ **`tvb.inference.npe.NPE`** (regularized Neural Spline Flow, `NSF`, with
# `validation_fraction=0.15`, `weight_decay=1e-2`, `patience=6`, `n_epochs=35`) on the 4096 simulated
# `(theta, summary_features)` pairs reveals full 4D posteriors for **both** Control (`10.0 Hz`) and
# Focal Epilepsy (`8.5 Hz`) EEG, exposing posterior marginal spread and the strongest pairwise trade-off
# (reported directly from `corr_ctrl` and `corr_fe`, rather than assuming a steep ridge).

# %%
npe_res = d23.fit_npe_for_conditions(
    theta,
    feats_sim,
    np.asarray(ctrl_feat["feature_vec"]),
    np.asarray(fe_feat["feature_vec"]),
    estimator="NSF",
    n_epochs=35,
    validation_fraction=0.15,
    weight_decay=1e-2,
    patience=6,
    n_posterior=800,
    seed=42,
)
print(f"NPE ({npe_res['estimator']}) backend: {npe_res['backend']} | valid sims: {npe_res['n_valid']}/{n_draws}")
for i, name in enumerate(d23.PARAM_NAMES):
    mc, sd_c = float(npe_res["samp_ctrl"][:, i].mean()), float(npe_res["samp_ctrl"][:, i].std())
    mf, sd_f = float(npe_res["samp_fe"][:, i].mean()), float(npe_res["samp_fe"][:, i].std())
    cc, cf = float(npe_res["contraction_ctrl"][i]), float(npe_res["contraction_fe"][i])
    oc, of = float(npe_res["oob_ctrl"][i]), float(npe_res["oob_fe"][i])
    print(
        f"  {name}: Control={mc:.4f} ± {sd_c:.4f} (std/prior={cc:.2f}, oob={oc:.1%}) | "
        f"FE={mf:.4f} ± {sd_f:.4f} (std/prior={cf:.2f}, oob={of:.1%})"
    )
pi, pj = d23.strongest_corr_pair(npe_res["corr_ctrl"])
print(
    f"Posterior corr(A, a): Control={npe_res['corr_ctrl'][0, 2]:+.3f} | FE={npe_res['corr_fe'][0, 2]:+.3f} | "
    f"Strongest pair ({d23.PARAM_NAMES[pi]}, {d23.PARAM_NAMES[pj]}): "
    f"Control={npe_res['corr_ctrl'][pi, pj]:+.3f} | FE={npe_res['corr_fe'][pi, pj]:+.3f}"
)

fig_npe = d23.plot_npe_degeneracy(npe_res)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - Real `Control_EEG_data.mat` (`10.0 Hz` alpha peak) and `FE_EEG_data.mat` (`8.5 Hz` slowed alpha peak)
#   are contrasted using stock 6-ODE TVB `models.JansenRit` (`v0 = 6.0 mV`, `y1 - y2` EEG proxy) as a
#   simplified surrogate for Dunstan et al.'s 10-ODE Liley NMM (22 parameters), plus a single-state
#   `FitProblem` (`PSDPearsonTarget`, `voi = 1` excitatory PSP baseline).
# - Multi-objective Pareto screening separates distinct solutions trading off spectral shape (`1 - r`) against
#   peak-frequency accuracy and waveform statistics, with all Pareto points evaluated via multi-seed
#   `LinearizedMoments.find_fixed_point` + `network_jacobian` stability.
# - TVB native `NPE` posteriors honestly quantify marginal uncertainty and pairwise correlations (e.g., `(a, b)`
#   and `(A, a)` compensation) from compact PSD/summary statistics rather than over-claiming sharp ridges.
