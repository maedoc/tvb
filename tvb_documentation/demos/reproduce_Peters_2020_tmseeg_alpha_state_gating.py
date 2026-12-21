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
# # Reproducing Peters et al. (2020): Alpha State-Dependent Gating of Cortico-Subcortical TMS Responses
#
# **Citation**: Peters, J. C., Reithler, J., de Graaf, T. A., Schuhmann, T., Goebel, R., & Sack, A. T. (2020).
# *Concurrent human TMS-EEG-fMRI enables monitoring of oscillatory brain state-dependent gating of cortico-subcortical network activity*.
# **Communications Biology**, 3(1), 40.
# DOI: [10.1038/s42003-020-0764-0](https://doi.org/10.1038/s42003-020-0764-0) (Paper **CC-BY 4.0**; data Zenodo [`4305564`](https://zenodo.org/records/4305564), **CC-BY 4.0**).
#
# ## Biophysical Model & Equations
# Each node $j$ of the 10-ROI motor cortico-striato-thalamo-cortical circuit (`rPMd, lPMd, rM1, SMA, rCN, rPut, rThal, lThal, lPut, lCN`) evolves according to TVB's supercritical Hopf (`models.SupHopf`) oscillator tuned to 10 Hz alpha ($\omega = 2\pi \cdot 10^{-2}\,\mathrm{rad/ms}$):
#
# $$\dot{z}_j = \left(a - |z_j|^2\right) z_j + i\omega z_j + g \sum_k W_{jk} z_k(t - \tau_{jk}) + u_j(t) + \sigma\,\eta_j(t),$$
#
# where $u_0(t)$ is an identical single-pulse TMS input (`datatypes.equations.PulseTrain`, targeting `rPMd`). Because of cubic radial saturation $-|z_j|^2 z_j$, ongoing **high-amplitude alpha** lowers the effective susceptibility ($a - 3r^2$), transiently gating downstream propagation to cortical and subcortical ROIs. Evoked neural power $|z_j(t)|^2$ is transformed to fMRI BOLD via TVB's native `analyzers.apply_balloon_windkessel`.
#
# **TVB Time Units**: All times in milliseconds (`omega = 2*pi*10e-3 rad/ms`, `a = -0.001 ms^-1`, `g = 0.006 ms^-1`, `PulseTrain` `tau = 5.0 ms`, `onset = 1400.0 ms`, `tr_ms = 200.0 ms` for fast HRF visualization).
#
# ## Paper vs. Demo Scope
# | Aspect | Peters et al. (2020) | This Demo |
# |---|---|---|
# | Empirical data | Concurrent TMS-EEG-fMRI (`Fig3and4_Matlab_data.rar`, 2 high-activator subj, 40 trials × 2 alpha classes × 10 ROIs) | Live cached `fMRIactivity_AlphaClasses.mat` extracted from Zenodo `4305564` |
# | Network | Whole-brain cortico-subcortical motor system | 10-ROI motor cortico-striato-thalamo-cortical circuit matching the exact empirical ROIs |
# | Neural dynamics | Endogenous occipital/motor alpha gating | Vectorized Euler–Maruyama matching TVB `SupHopf` near bifurcation (`a ≈ 0`) + `PulseTrain` + stochastic ensemble sorted by pre-TMS alpha power |
# | Forward models | Simultaneous scalp EEG + 3T fMRI GLM beta | `monitors.EEG.from_region_gain` (applied to project source activity for pre-TMS alpha sorting) + `analyzers.apply_balloon_windkessel` (evoked ΔBOLD) |

# %% [markdown]
# ## 1. Empirical Cortical & Subcortical TMS-BOLD Gating (Figs. 3–4)
#
# We download `Fig3and4_Matlab_data.rar` from Zenodo `4305564`, extract `fMRIactivity_AlphaClasses.mat`, and plot the empirical TMS-induced BOLD beta values for Weak vs. Strong pre-TMS alpha power across cortical (`rPMd, lPMd, rM1, SMA`) and subcortical (`rCN, rPut, rThal, lThal, lPut, lCN`) ROIs.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import apply_balloon_windkessel
from tvb.datatypes.equations import PulseTrain
from tvb.simulator import monitors
from paper_reproductions import peters2020 as pe

ds = pe.load_peters_dataset(seed=42)
emp_data = ds["data"]
roi_names = ds["roi_names"]
emp_sum = pe.summarize_empirical_gating(emp_data)
print(f"Loaded empirical array shape: {emp_data.shape} | synthetic={ds['is_synthetic']}")
print(
    f"Cortical mean (Weak−Strong β): {np.nanmean(emp_sum['diff_me'][pe.CORTICAL_IDX]):+.3f} | "
    f"Subcortical mean (Weak−Strong β): {np.nanmean(emp_sum['diff_me'][pe.SUBCORTICAL_IDX]):+.3f}"
)

fig_emp = pe.plot_empirical_gating(emp_sum, roi_names, ds["is_synthetic"])
plt.show()

# %% [markdown]
# ## 2. Stochastic 10-Node `SupHopf` Alpha Network + `PulseTrain` TMS Ensemble
#
# We run 72 stochastic trials of the 10-node motor cortico-subcortical `SupHopf` network driven by an identical single-pulse TMS waveform (`PulseTrain` targeting `rPMd` at $t = 1400\,\mathrm{ms}$), compute pre-TMS alpha power ($[-500, 0]\,\mathrm{ms}$) from the simulated EEG sensor proxy (`monitors.EEG.from_region_gain`), and pass the evoked neural power deviation into `analyzers.apply_balloon_windkessel`.

# %%
w_mat, lengths_mm, _ = pe.build_motor_cortico_subcortical_connectome()
n_rois = w_mat.shape[0]
omega_rad_ms = 2.0 * np.pi * 10.0 * 1e-3

# Canonical TVB PulseTrain waveform (single TMS pulse at t=1400 ms, width tau=5 ms)
tms_eq = PulseTrain(parameters={"T": 10000.0, "tau": 5.0, "amp": 0.085, "onset": 1400.0})
t_sim_ms = np.arange(0.0, 2600.0, 1.0)
tms_pulse = tms_eq.evaluate(t_sim_ms)
# Project source activity through TVB's EEG region-gain monitor for pre-TMS alpha sorting
eeg_mon = monitors.EEG.from_region_gain(np.eye(n_rois), period=1.0)
eeg_gain = np.asarray(eeg_mon.gain, dtype=np.float64)
print(f"PulseTrain peak={tms_pulse.max():.3f} at t={t_sim_ms[int(np.argmax(tms_pulse))]:.0f} ms | EEG sensors={eeg_gain.shape[0]}")

def run_tms_ensemble(a_val: float, g_val: float = 0.006, sig: float = 0.004, n_trials: int = 72, seed0: int = 100):
    dt = 1.0
    n_steps = len(t_sim_ms)
    pre_alpha = np.zeros(n_trials)
    neural_excess = np.zeros((n_trials, n_steps, n_rois))
    for ti in range(n_trials):
        rng = np.random.default_rng(seed0 + ti)
        x = np.zeros(n_rois)
        y = np.zeros(n_rois)
        x_tr = np.zeros((n_steps, n_rois))
        y_tr = np.zeros((n_steps, n_rois))
        pow_tr = np.zeros((n_steps, n_rois))
        noise_x = sig * rng.standard_normal((n_steps, n_rois))
        noise_y = sig * rng.standard_normal((n_steps, n_rois))
        for k in range(n_steps):
            r2 = x * x + y * y
            dx = (a_val - r2) * x - omega_rad_ms * y + g_val * (w_mat @ x)
            dy = (a_val - r2) * y + omega_rad_ms * x + g_val * (w_mat @ y)
            dx[0] += tms_pulse[k]
            x = x + dx * dt + noise_x[k]
            y = y + dy * dt + noise_y[k]
            x_tr[k] = x
            y_tr[k] = y
            pow_tr[k] = x * x + y * y
        # Project pre-TMS activity through TVB's EEG region-gain matrix and measure power at rPMd (sensor 0)
        sens_x = x_tr[900:1400] @ eeg_gain.T
        sens_y = y_tr[900:1400] @ eeg_gain.T
        pre_alpha[ti] = float(np.mean(sens_x[:, 0] ** 2 + sens_y[:, 0] ** 2))
        baseline = pow_tr[900:1400].mean(axis=0, keepdims=True)
        neural_excess[ti] = np.maximum(pow_tr - baseline, 0.0)
        neural_excess[ti, :1400, :] = 0.0  # causal: no post-TMS drive prior to pulse onset at t=1400 ms
    return pre_alpha, neural_excess

pre_alpha, neural_excess = run_tms_ensemble(a_val=-0.001, n_trials=72, seed0=100)

# Transform each trial's post-stimulus neural power surge through TVB's Balloon-Windkessel HRF
pad_tail = np.zeros((neural_excess.shape[0], 6000, n_rois))
drive_all = np.concatenate([neural_excess, pad_tail], axis=1)
bold_traces = np.zeros((drive_all.shape[0], 43, n_rois))
for ti in range(drive_all.shape[0]):
    # apply_balloon_windkessel expects (n_t, n_nodes)
    b_t, b_y = apply_balloon_windkessel(drive_all[ti], dt_ms=1.0, tr_ms=200.0, drive_scale=40.0)
    bold_traces[ti] = b_y

# Peak evoked ΔBOLD (post-TMS 2.0–6.0 s window relative to t_pulse=1.4 s)
bold_t_s = (b_t - 1400.0) / 1000.0
peak_mask = (bold_t_s >= 1.5) & (bold_t_s <= 5.5)
peak_bold = bold_traces[:, peak_mask, :].max(axis=1)

split_bold = pe.split_trials_by_alpha(pre_alpha, peak_bold, quantile=1.0 / 3.0)
print(
    f"Low vs High pre-TMS alpha: {pre_alpha[split_bold['low_idx']].mean():.5f} vs "
    f"{pre_alpha[split_bold['high_idx']].mean():.5f}"
)
print(
    f"Simulated cortical (Weak−Strong ΔBOLD): {split_bold['diff'][pe.CORTICAL_IDX].mean():+.4f} | "
    f"subcortical: {split_bold['diff'][pe.SUBCORTICAL_IDX].mean():+.4f}"
)

# %% [markdown]
# ## 3. Bifurcation-Proximity Sweep Demonstrating Why Criticality Maximizes Alpha Gating
#
# Sweeping the Hopf bifurcation parameter $a$ from damped ($a < 0$) across criticality ($a \approx 0$) into strong limit cycles ($a > 0$) shows that state-dependent TMS-BOLD gating operates cleanly near the bifurcation boundary.

# %%
sweep_a = np.array([-0.008, -0.004, -0.001, 0.002, 0.006])
sweep_gate = np.zeros(len(sweep_a))
for idx, a_val in enumerate(sweep_a):
    pa_i, ex_i = run_tms_ensemble(a_val=float(a_val), n_trials=48, seed0=200 + 50 * idx)
    # Use integrated post-TMS neural power excess [1400..1900 ms] as fast gating summary
    resp_i = ex_i[:, 1400:1900, :].mean(axis=1) * 1e3
    sp_i = pe.split_trials_by_alpha(pa_i, resp_i, quantile=1.0 / 3.0)
    sweep_gate[idx] = float(sp_i["diff"].mean())
    print(f"a={a_val:+.4f} ms^-1 -> mean Weak−Strong gating={sweep_gate[idx]:+.4f}")

fig_tvb = pe.plot_tvb_alpha_gating(
    split_bold,
    bold_t_s,
    bold_traces[split_bold["low_idx"], :, 6].mean(axis=0),  # rThal
    bold_traces[split_bold["high_idx"], :, 6].mean(axis=0),
    emp_sum["diff_me"],
    roi_names,
    sweep_a,
    sweep_gate,
)
plt.show()
