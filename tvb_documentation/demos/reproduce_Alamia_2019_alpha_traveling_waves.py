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
# # Reproducing Alamia & VanRullen (2019): Alpha Oscillations and Traveling Waves as Signatures of Predictive Coding
#
# **Citation**: Alamia, A., & VanRullen, R. (2019).
# *Alpha oscillations and traveling waves: Signatures of predictive coding?*
# **PLOS Biology**, 17(10), e3000487.
# DOI: [10.1371/journal.pbio.3000487](https://doi.org/10.1371/journal.pbio.3000487) (Paper **CC-BY 4.0**; data hosted openly on OSF [`nc4rg`](https://osf.io/nc4rg/)).
#
# ## Predictive-Coding Equations & 2D-FFT Direction Metric
# Each cortical level $i \in \{0,\dots,6\}$ (from occipital `Oz` to frontal `Fz`) evolves with state activity $y_i(t)$ and prediction-error state $e_i(t)$ via TVB's `ExprModel.from_equations`:
#
# $$\tau\,\dot{y}_i = -\gamma\, y_i + e_i + g_{\mathrm{bw}}\, y_{i+1}(t - d) + I_i(t),$$
# $$\tau\,\dot{e}_i = -\gamma\, e_i - k_{\mathrm{fb}}\, y_i + g_{\mathrm{fw}}\, y_{i-1}(t - d),$$
#
# with axonal delay $d = 12\,\mathrm{ms}$ (`lengths = 12 mm`, `cv = 1.0 m/s`), membrane time constant $\tau = 19\,\mathrm{ms}$, damping $\gamma = 0.40$, and feedback stiffness $k_{\mathrm{fb}} = 1.05$ yielding endogenous alpha-band resonance (~10 Hz).
#
# The 2D-FFT traveling-wave log-ratio (in dB) separates forward (occipital→frontal, $f>0, k<0$) from backward (frontal→occipital, $f>0, k>0$) spatiotemporal power:
#
# $$\mathrm{LR}(f) = 10 \log_{10}\!\left(\frac{\max_{k<0} P(k, f)}{\max_{k>0} P(k, f)}\right).$$
#
# ## Paper vs. Demo Scope
# | Aspect | Alamia & VanRullen (2019) | This Demo |
# |---|---|---|
# | Empirical data | Visual echoes (`echoesData.mat`, 20 subj), eyes-closed rest (1.1 GB), active input (1.95 GB) | Live cached `echoesData.mat` (8.9 MB) + `chanLocs.mat` (5.4 KB) |
# | Electrodes | 7 midline channels (`Oz, POz, Pz, CPz, Cz, FCz, Fz`) | Exact same 7 midline channels from `chanLocs.mat` |
# | Hierarchy model | 7-level predictive coding with delayed reciprocal coupling | TVB `ExprModel.from_equations` + directed `intra` forward/backward delayed projections + `monitors.EEG.from_region_gain` |
# | Wave metrics | 2D-FFT log-ratio + electrode-shuffle null | Same 2D-FFT log-ratio + `tvb.analyzers.waves.detect_phase_waves` + `spectral.compute_peak_frequency` |

# %% [markdown]
# ## 1. Empirical Human EEG Perceptual Echoes — Forward Alpha Traveling Waves (Figs. 2–3)
#
# We download `echoesData.mat` and `chanLocs.mat` from OSF, extract the 7 posterior-to-anterior midline electrodes (`Oz → Fz`), and compute the 2D-FFT FW/BW log-ratio compared against an electrode-shuffled null across all 20 participants.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, monitors
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import alamia2019 as al

ds = al.load_alamia_dataset(seed=42)
epochs = ds["midline_epochs"]
fs_emp = float(ds["fs_hz"])
emp_res = al.compute_empirical_traveling_waves(epochs, fs_emp, n_shuffles=40, seed=42)
print(
    f"Loaded echoes shape: {epochs.shape} | fs={fs_emp:.1f} Hz | synthetic={ds['is_synthetic']}"
)
print(
    f"Empirical alpha (8–12 Hz) FW/BW: mean={emp_res['alpha_lr'].mean():+.2f} dB "
    f"(SEM={emp_res['alpha_lr'].std() / np.sqrt(len(epochs)):.2f}) | "
    f"shuffled null={emp_res['shuf_alpha_lr'].mean():+.2f} dB | "
    f"positive={(emp_res['alpha_lr'] > 0).sum()}/{len(epochs)} subjects"
)

fig_emp = al.plot_empirical_echoes(emp_res, epochs, ds["times_s"], ds["midline_labels"], ds["is_synthetic"])
plt.show()

# %% [markdown]
# ## 2. TVB Hierarchical Predictive-Coding Chain (`ExprModel.from_equations` + `monitors.EEG`)
#
# We explicitly define the 7-level predictive-coding cortical chain using `ExprModel.from_equations`, wire directed ascending (`w_fw`) and descending (`w_bw`) delayed `intra` projections (12 ms inter-level axonal delay), and observe sensor-space signals through `monitors.EEG.from_region_gain` (Gaussian volume conduction along the `Oz → Fz` midline strip).

# %%
PredictiveCodingAlpha = ExprModel.from_equations(
    "PredictiveCodingAlpha",
    state_vars=["y", "e"],
    params={"tau": 19.0, "damp": 0.40, "k_fb": 1.05, "drive": 0.0},
    equations={
        "y": "(-damp * y + e + c_1 + drive) / tau",
        "e": "(-damp * e - k_fb * y + c_0) / tau",
    },
    cvar=[0, 1],
    voi=["y"],
)

n_levels = 7
w_fw = np.zeros((n_levels, n_levels), dtype=np.float64)
w_bw = np.zeros((n_levels, n_levels), dtype=np.float64)
lengths_mm = np.full((n_levels, n_levels), 12.0, dtype=np.float64)  # cv=1.0 mm/ms -> 12 ms delay
for i in range(n_levels):
    if i > 0:
        w_fw[i, i - 1] = 1.0  # occipital -> frontal
    if i < n_levels - 1:
        w_bw[i, i + 1] = 1.0  # frontal -> occipital

eeg_gain = al.build_midline_eeg_leadfield(n_levels=n_levels, sigma_levels=0.70)

def run_pc_chain(g_fw: float, g_bw: float, sim_ms: float = 6000.0, burn_ms: float = 1000.0, seed: int = 42):
    model = PredictiveCodingAlpha(
        tau=np.full(n_levels, 19.0),
        damp=np.full(n_levels, 0.40),
        k_fb=np.full(n_levels, 1.05),
        drive=np.zeros(n_levels),
    )
    sn = Subnetwork(
        name="pc_chain",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(nsig=np.array([[0.015], [0.005]]), noise_seed=seed),
        ),
        nnodes=n_levels,
    )
    sn.projections = [
        intra(sn, "y", "y", weights=w_fw, lengths=lengths_mm, cv=1.0, coupling=Linear(a=g_fw)),
        intra(sn, "y", "e", weights=w_bw, lengths=lengths_mm, cv=1.0, coupling=Linear(a=g_bw)),
    ]
    eeg_mon = monitors.EEG.from_region_gain(
        eeg_gain,
        period=5.0,
        variables_of_interest=[0],
    )
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        monitors=[eeg_mon],
        simulation_length=sim_ms,
        backend="cpp",
    ).configure()
    res = sim.run(initial_conditions=[np.zeros((2, n_levels, 1), dtype=np.float32)])
    t_ms, eeg_out = res[0]
    keep = t_ms >= burn_ms
    return np.asarray(t_ms[keep], dtype=np.float64) / 1000.0, np.asarray(eeg_out[keep, 0, :, 0], dtype=np.float64).T

t_s, rest_eeg = run_pc_chain(g_fw=0.18, g_bw=0.72, seed=42)
_, echo_eeg = run_pc_chain(g_fw=0.72, g_bw=0.18, seed=42)
fs_sim = 200.0

rest_lr = al.compute_windowed_2dfft_lr(rest_eeg, fs_sim)
echo_lr = al.compute_windowed_2dfft_lr(echo_eeg, fs_sim)
rest_pw = al.measure_phase_wave_direction(rest_eeg, fs_sim)
echo_pw = al.measure_phase_wave_direction(echo_eeg, fs_sim)

print(
    f"Rest (BW) — peak={rest_pw['peak_f_hz']:.2f} Hz | 2D-FFT alpha LR={rest_lr['alpha_lr_db']:+.2f} dB "
    f"| wave coh={rest_pw['det']['direction_coherence']:.2f} "
    f"| v_x={float(np.nanmean(rest_pw['det']['velocity'][..., 0])):+.2f}"
)
print(
    f"Echo (FW) — peak={echo_pw['peak_f_hz']:.2f} Hz | 2D-FFT alpha LR={echo_lr['alpha_lr_db']:+.2f} dB "
    f"| wave coh={echo_pw['det']['direction_coherence']:.2f} "
    f"| v_x={float(np.nanmean(echo_pw['det']['velocity'][..., 0])):+.2f}"
)

# %% [markdown]
# ## 3. Sweep Over Bottom-Up vs. Top-Down Gain Balance (Fig. 4)
#
# Sweeping the feedforward fraction $g_{\mathrm{fw}} / (g_{\mathrm{fw}} + g_{\mathrm{bw}})$ at fixed total coupling produces a smooth, monotonic reversal from **backward alpha waves (rest)** to **forward alpha waves (visual echoes)**.

# %%
fractions = np.linspace(0.15, 0.85, 7)
total_g = 0.90
sweep_alpha_lr = np.zeros(len(fractions))
for idx, frac in enumerate(fractions):
    g_fw_i = total_g * float(frac)
    g_bw_i = total_g * (1.0 - float(frac))
    _, eeg_i = run_pc_chain(g_fw=g_fw_i, g_bw=g_bw_i, sim_ms=5000.0, burn_ms=1000.0, seed=42 + idx)
    sweep_alpha_lr[idx] = al.compute_windowed_2dfft_lr(eeg_i, fs_sim)["alpha_lr_db"]
    print(f"frac_fw={frac:.2f} (g_fw={g_fw_i:.2f}, g_bw={g_bw_i:.2f}) -> alpha LR={sweep_alpha_lr[idx]:+.2f} dB")

fig_tvb = al.plot_tvb_wave_reversal(
    rest_eeg,
    echo_eeg,
    t_s,
    rest_lr,
    echo_lr,
    fractions,
    sweep_alpha_lr,
    float(emp_res["alpha_lr"].mean()),
    ds["midline_labels"],
)
plt.show()
