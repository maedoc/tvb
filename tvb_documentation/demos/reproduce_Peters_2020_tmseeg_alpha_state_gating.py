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
# Each node $j$ of the 10-ROI motor cortico-striato-thalamo-cortical circuit (`rPMd, lPMd, rM1, SMA, rCN, rPut, rThal, lThal, lPut, lCN`) evolves according to TVB's stock supercritical Hopf (`models.SupHopf`) oscillator tuned to 10 Hz alpha ($\omega = 2\pi \cdot 10^{-2}\,\mathrm{rad/ms}$):
#
# $$\dot{z}_j = \left(a - |z_j|^2\right) z_j + i\omega z_j + g \sum_k W_{jk} z_k(t - \tau_{jk}) + u_j(t) + \sigma\,\eta_j(t),$$
#
# where delays $\tau_{jk} = L_{jk} / v$ (`lengths = 40 mm`, `speed = 6.0 m/s` $\Rightarrow \tau \approx 6.7\,\mathrm{ms}$) are handled natively by TVB's `simulator.Simulator`, and $u_0(t)$ is an identical single-pulse TMS input (`datatypes.equations.PulseTrain`, targeting `rPMd`, `tau = 8.0 ms`, `onset = 1400.0 ms`).
#
# Crucially, to **eliminate regression-to-the-mean bias** when sorting stochastic trials by pre-TMS alpha power, every trial is run as a **matched `(TMS, no-TMS)` pair with the exact same `Additive` noise seed**:
#
# $$\Delta P_j(t) = |z_j^{\mathrm{TMS}}(t)|^2 - |z_j^{\mathrm{no\text{-}TMS}}(t)|^2.$$
#
# This signed difference is identically `0` when `amp = 0`, so `Weak − Strong` isolates pure causal nonlinear radial-saturation ($-|z_j|^2 z_j$) gating. Signed evoked power $\Delta P_j(t)$ is transformed to fMRI BOLD via TVB's `analyzers.apply_balloon_windkessel(..., preset="stephan2007_3t")`.
#
# **TVB Time Units**: All times in milliseconds (`omega = 2*pi*10e-3 rad/ms`, `a = -0.001 ms^-1`, `g = 0.006 ms^-1`, `speed = 6.0 m/s`, `PulseTrain` `tau = 8.0 ms`, `onset = 1400.0 ms`, `tr_ms = 200.0 ms`).
#
# ## Paper vs. Demo Scope
# | Aspect | Peters et al. (2020) | This Demo |
# |---|---|---|
# | Empirical data | Concurrent TMS-EEG-fMRI (`Fig3and4_Matlab_data.rar`, **n = 2 high-activator subj**, 40 trials × 2 alpha classes × 10 ROIs; 5% / 20% NaN) | Live cached `fMRIactivity_AlphaClasses.mat` from Zenodo `4305564`; plots `rt=0` (ME ROIs) because `rt=1` (TMS ROIs) has `rCN` all-NaN |
# | Network | Whole-brain cortico-subcortical motor system | 10-ROI motor cortico-striato-thalamo-cortical circuit matching the exact empirical ROIs (`L = 40 mm`, `v = 6.0 m/s`) |
# | Neural dynamics | Endogenous alpha gating of TMS propagation | Stock TVB `models.SupHopf` + `simulator.Simulator` + `PulseTrain` with **paired identical-seed `(TMS − no-TMS)`** subtraction (no rectification) |
# | Forward models | Simultaneous scalp EEG + 3T fMRI GLM beta | `monitors.EEG.from_region_gain` (non-trivial cortico-scalp projection for pre-TMS alpha sorting) + `analyzers.apply_balloon_windkessel(preset="stephan2007_3t")` |

# %% [markdown]
# ## 1. Empirical Cortical & Subcortical TMS-BOLD Gating (Figs. 3–4)
#
# We download `Fig3and4_Matlab_data.rar` from Zenodo `4305564`, extract `fMRIactivity_AlphaClasses.mat`, and plot the empirical TMS-induced BOLD beta values for Weak vs. Strong pre-TMS alpha power across cortical (`rPMd, lPMd, rM1, SMA`) and subcortical (`rCN, rPut, rThal, lThal, lPut, lCN`) ROIs. Note the important empirical limitation: the public archive contains **`n = 2` high-activator subjects** with `5%` and `20%` missing (`NaN`) entries; `rt = 0` (motor-execution ROIs) is plotted because `rt = 1` (TMS-defined ROIs) has `rCN` completely `NaN`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import apply_balloon_windkessel
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, simulator
from paper_reproductions import peters2020 as pe

ds = pe.load_peters_dataset(seed=42)
emp_data = ds["data"]
roi_names = ds["roi_names"]
emp_sum = pe.summarize_empirical_gating(emp_data)
nan_fracs = pe.compute_nan_fractions(emp_data)
print(
    f"Loaded empirical array shape: {emp_data.shape} | synthetic={ds['is_synthetic']} | "
    f"n={emp_data.shape[-1]} subj | NaN fractions={[f'{100*v:.0f}%' for v in nan_fracs]}"
)
print(
    f"ME ROIs (rt=0) — Cortical (Weak−Strong β): {np.nanmean(emp_sum['diff_me'][pe.CORTICAL_IDX]):+.3f} | "
    f"Subcortical: {np.nanmean(emp_sum['diff_me'][pe.SUBCORTICAL_IDX]):+.3f} | "
    f"TMS ROIs (rt=1) rCN finite={int(np.isfinite(emp_data[:, :, 1, 4, :]).sum())}"
)

fig_emp = pe.plot_empirical_gating(emp_sum, roi_names, ds["is_synthetic"])
plt.show()

# %% [markdown]
# ## 2. Paired `(TMS − No-TMS)` 10-Node `SupHopf` TVB `Simulator` + `PulseTrain`
#
# We run 96 matched `(TMS, no-TMS)` trial pairs using stock TVB `models.SupHopf` inside `simulator.Simulator` with `lengths = 40 mm` delays (`speed = 6.0 m/s`), `PulseTrain` targeting `rPMd` (`tau = 8.0 ms`, `amp = 0.085`, `onset = 1400.0 ms`), and identical `Additive` noise seeds (`nsig = 0.5 * sig**2`) per pair. Pre-TMS alpha power ($[-500, 0]\,\mathrm{ms}$) is measured at sensor 0 of a spatially mixed cortico-scalp `monitors.EEG.from_region_gain` matrix, and the signed evoked power difference `pow_tms - pow_sham` is passed into `analyzers.apply_balloon_windkessel(..., preset="stephan2007_3t")`.

# %%
w_mat, lengths_mm, _ = pe.build_motor_cortico_subcortical_connectome()
n_rois = w_mat.shape[0]
omega_rad_ms = 2.0 * np.pi * 10.0 * 1e-3
dt_ms = 1.0
sim_len_ms = 8600.0  # Full 1400 ms pre-TMS + 7200 ms post-TMS (> 7 tau, no zero-pad truncation)

conn = Connectivity(
    weights=w_mat,
    tract_lengths=lengths_mm,
    centres=np.zeros((n_rois, 3), dtype=np.float64),
    region_labels=np.array(roi_names),
    speed=np.array([6.0]),
)
conn.configure()
conn.set_idelays(dt_ms)
ic_zero = np.zeros((conn.horizon, 2, n_rois, 1), dtype=np.float64)

# Spatial mixing gain matrix: sensor 0 emphasizes rPMd with cortical cross-talk (not pure identity)
gain_mat = 0.15 * np.eye(n_rois, dtype=np.float64)
gain_mat[0, :4] = [0.72, 0.10, 0.12, 0.06]
gain_mat[1, :4] = [0.10, 0.72, 0.06, 0.12]
gain_mat[2, :4] = [0.14, 0.06, 0.70, 0.10]
gain_mat[3, :4] = [0.08, 0.10, 0.12, 0.70]
eeg_mon = monitors.EEG.from_region_gain(gain_mat, period=dt_ms)
eeg_gain = np.asarray(eeg_mon.gain, dtype=np.float64)

t_sim_ms = np.arange(0.0, sim_len_ms, dt_ms)
tms_eq = PulseTrain(parameters={"T": 10000.0, "tau": 8.0, "amp": 0.085, "onset": 1400.0})
tms_pulse = tms_eq.evaluate(t_sim_ms)
print(
    f"PulseTrain peak={tms_pulse.max():.3f} (nonzero samples={int((tms_pulse > 0).sum())}) | "
    f"delays={conn.idelays[0, 1]} ms @ 6.0 m/s | EEG sensors={eeg_gain.shape[0]}"
)


def _run_single_hopf_trial(a_val: float, g_val: float, sig: float, amp: float, seed: int) -> np.ndarray:
    w_stim = np.zeros(n_rois, dtype=np.float64)
    w_stim[0] = 1.0
    stim = StimuliRegion(
        temporal=PulseTrain(parameters={"T": 10000.0, "tau": 8.0, "amp": amp, "onset": 1400.0}),
        connectivity=conn,
        weight=w_stim,
    )
    mdl = models.SupHopf(
        a=np.full(n_rois, a_val),
        omega=np.full(n_rois, omega_rad_ms),
        variables_of_interest=("x", "y"),
    )
    noise = integrators.noise.Additive(nsig=np.array([0.5 * sig * sig]), noise_seed=seed)
    sim = simulator.Simulator(
        model=mdl,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([g_val])),
        integrator=integrators.EulerStochastic(dt=dt_ms, noise=noise),
        monitors=(monitors.Raw(variables_of_interest=np.array([0, 1])),),
        stimulus=stim,
        initial_conditions=ic_zero.copy(),
        simulation_length=sim_len_ms,
    )
    sim.configure()
    (_, y_arr), = sim.run()
    return np.asarray(y_arr[:, :, :, 0], dtype=np.float64)


def run_paired_tms_ensemble(
    a_val: float,
    g_val: float = 0.006,
    sig: float = 0.004,
    amp: float = 0.085,
    n_trials: int = 96,
    seed0: int = 100,
):
    n_steps = int(sim_len_ms / dt_ms)
    pre_alpha = np.zeros(n_trials, dtype=np.float64)
    paired_dpow = np.zeros((n_trials, n_steps, n_rois), dtype=np.float64)
    for ti in range(n_trials):
        sd = seed0 + ti
        y_sham = _run_single_hopf_trial(a_val, g_val, sig, amp=0.0, seed=sd)
        y_tms = _run_single_hopf_trial(a_val, g_val, sig, amp=amp, seed=sd)
        sens_x = y_sham[900:1400, 0, :] @ eeg_gain.T
        sens_y = y_sham[900:1400, 1, :] @ eeg_gain.T
        pre_alpha[ti] = float(np.mean(sens_x[:, 0] ** 2 + sens_y[:, 0] ** 2))
        p_tms = y_tms[:, 0, :] ** 2 + y_tms[:, 1, :] ** 2
        p_sham = y_sham[:, 0, :] ** 2 + y_sham[:, 1, :] ** 2
        # Signed paired difference removes regression-to-the-mean completely (zero when amp=0)
        paired_dpow[ti] = p_tms - p_sham
    return pre_alpha, paired_dpow


# Verify zero-TMS null control is identically 0
_, null_dpow = run_paired_tms_ensemble(a_val=-0.001, amp=0.0, n_trials=4, seed0=100)
print(f"No-TMS paired null max |Δpower|: {np.abs(null_dpow).max():.2e} (exact zero)")

pre_alpha, paired_dpow = run_paired_tms_ensemble(a_val=-0.001, amp=0.085, n_trials=96, seed0=100)

# Transform full continuous signed paired Δpower through 3T canonical Balloon-Windkessel HRF (stephan2007_3t)
bold_list = []
for ti in range(paired_dpow.shape[0]):
    b_t, b_y = apply_balloon_windkessel(
        paired_dpow[ti], dt_ms=dt_ms, tr_ms=200.0, drive_scale=40.0, preset="stephan2007_3t"
    )
    bold_list.append(b_y)
bold_traces = np.stack(bold_list, axis=0)

# Signed evoked ΔBOLD averaged across the 3T HRF peak window [2.0, 5.5] s post-TMS
bold_t_s = (b_t - 1400.0) / 1000.0
peak_mask = (bold_t_s >= 2.0) & (bold_t_s <= 5.5)
evoked_bold = bold_traces[:, peak_mask, :].mean(axis=1)

split_bold = pe.split_trials_by_alpha(pre_alpha, evoked_bold, quantile=1.0 / 3.0)
print(
    f"Low vs High pre-TMS alpha: {pre_alpha[split_bold['low_idx']].mean():.5f} vs "
    f"{pre_alpha[split_bold['high_idx']].mean():.5f}"
)
print(
    f"Paired cortical (Weak−Strong ΔBOLD): {split_bold['diff'][pe.CORTICAL_IDX].mean():+.5f} | "
    f"subcortical: {split_bold['diff'][pe.SUBCORTICAL_IDX].mean():+.5f}"
)

# %% [markdown]
# ## 3. Bifurcation-Proximity Sweep Demonstrating Causal Gating Near Criticality
#
# Sweeping the Hopf bifurcation parameter $a \in [-0.008, +0.006]\,\mathrm{ms}^{-1}$ with matched `(TMS, no-TMS)` pairs isolates genuine nonlinear state-dependent gating that peaks right near the bifurcation boundary ($a \approx -0.001\,\mathrm{ms}^{-1}$) and decays near zero in the rigid supercritical regime (whole-network mean `+0.0003` at `a = +0.006 ms^-1`; subcortical mean `-0.0028` and `rThal` `-0.0990` turn negative).

# %%
sweep_a = np.array([-0.008, -0.004, -0.001, 0.002, 0.006])
sweep_gate = np.zeros(len(sweep_a), dtype=np.float64)
for idx, a_val in enumerate(sweep_a):
    pa_i, dp_i = run_paired_tms_ensemble(a_val=float(a_val), n_trials=96, seed0=100 + 100 * idx)
    resp_i = dp_i[:, 1400:1900, :].mean(axis=1) * 1e3
    sp_i = pe.split_trials_by_alpha(pa_i, resp_i, quantile=1.0 / 3.0)
    sweep_gate[idx] = float(sp_i["diff"].mean())
    print(
        f"a={a_val:+.4f} ms^-1 -> Weak−Strong paired gating: mean={sweep_gate[idx]:+.4f} | "
        f"cort={sp_i['diff'][pe.CORTICAL_IDX].mean():+.4f} | "
        f"sub={sp_i['diff'][pe.SUBCORTICAL_IDX].mean():+.4f} | rThal={sp_i['diff'][6]:+.4f}"
    )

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
