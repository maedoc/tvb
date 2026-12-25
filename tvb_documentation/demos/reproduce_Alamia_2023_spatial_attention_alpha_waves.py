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
# # Reproducing Alamia et al. (2023): Distinct Roles of Forward & Backward Alpha Waves in Spatial Attention
#
# **Citation**: Alamia, A., Terral, L., D'ambra, M. R., & VanRullen, R. (2023).
# *Distinct roles of forward and backward alpha-band waves in spatial visual attention.*
# **eLife**, 12, e85035.
# DOI: [10.7554/eLife.85035](https://doi.org/10.7554/eLife.85035)
# (Paper **CC-BY 4.0**; GitHub code `artipago/Travelling-waves-EEG-2.0` **CC0-1.0**; open data on OSF [`pn784`](https://osf.io/pn784/)).
#
# ## Bilateral 2-ODE Surrogate Equations
# > **Paper vs. Demo Model Note**: Rather than implementing the algebraic-residual predictive-coding DDE of Alamia & VanRullen (2019) Eqs. (1)–(2) ($\tau=20\,\mathrm{ms}, \tau_D=200\,\mathrm{ms}, \Delta T=12\,\mathrm{ms}, dt=1\,\mathrm{ms}$, external sensory/prior drive), this demo extends the same **simplified 2-ODE damped-oscillator surrogate** (`y, e`) to **two callosally coupled hemispheres** ($h \in \{L, R\}$, each with 7 levels $i = 0 \dots 6$ from occipital `Oz` to frontal `Fz`) via TVB's `ExprModel.from_equations`, with $\tau = 14\,\mathrm{ms}$, $\gamma = 0.40$, $k_{\mathrm{fb}} = 1.05$, $dt = 0.5\,\mathrm{ms}$, and additive noise (`nsig = [0.015, 0.005]`, giving `σ = sqrt(2*nsig) = [0.173, 0.100]`):
#
# $$\tau\,\dot{y}_{h,i} = -\gamma\, y_{h,i} + e_{h,i} + g_{\mathrm{bw},h}\, y_{h,i+1}(t - d) + g_{\mathrm{cal}}\, y_{\bar{h},i}(t - d_{\mathrm{cal}}) + I_{h,i}(t) + \sigma_y \xi_{y,h,i}(t),$$
# $$\tau\,\dot{e}_{h,i} = -\gamma\, e_{h,i} - k_{\mathrm{fb}}\, y_{h,i} + g_{\mathrm{fw},h}\, y_{h,i-1}(t - d) + \sigma_e \xi_{e,h,i}(t),$$
#
# where $I_{h,i}(t) = 0$ (no external sensory/prior drive), $\xi$ is unit Gaussian white noise with $\sigma = [0.173, 0.100]$, and lateralized spatial attention shifts each hemisphere's feedforward/feedback balance asymmetrically:
# - **Contralateral (attended) hemisphere**: elevated bottom-up gain $g_{\mathrm{fw},c} = g_0 (1 + \beta)$ and reduced top-down inhibition $g_{\mathrm{bw},c} = g_0 (1 - \beta)$ → **forward (`Oz → Fz`) alpha waves**.
# - **Ipsilateral (unattended) hemisphere**: elevated top-down feedback $g_{\mathrm{bw},i} = g_0 (1 + \beta)$ and suppressed ascending drive $g_{\mathrm{fw},i} = g_0 (1 - \beta)$ → **backward (`Fz → Oz`) alpha waves**.
#
# ## Paper vs. Demo Scope
# | Aspect | Alamia et al. (2023) | This Demo |
# |---|---|---|
# | Empirical wave data | `dataWavesAttention.mat` (`14×45×13×5×16`, 16 subj); Fig. 2 RM-ANOVA `DIRECTION × LATERALITY` (`BF_10 = 31.230, η² = 0.08`) on 500-ms post-stimulus windows | **Exact live OSF download** (16.0 MB) folded via `prepareWaves.m` logic: time-resolved `DIRECTION × LATERALITY` across all 13 bins (significant active bins 0–8) alongside the full-epoch pooled summary |
# | Behavioral data | `outputBehavioral.mat` (16 subj × 10 blocks) | **Exact live OSF download** (144 KB) reporting accuracy & block duration (`timeResponse` holds `GetSecs()` wall-clock timestamps, not RT) |
# | Bilateral model | Conceptual two-hemisphere predictive coding (from Alamia 2019 Eqs. 1–2) | Simplified 2-ODE damped-oscillator surrogate in two-hemisphere TVB `mosaic` (`left_hem` + `right_hem`, `intra` FW/BW + `inter` callosal delays; `tau=14 ms`, `damp=0.40`, `k_fb=1.05`, `g_base=0.35`, `g_cal=0.08`, `d=12 ms`, `d_cal=25 ms`, `dt=0.5 ms`, `nsig=[0.015, 0.005]`) + symmetric EEG leadfield projection (`TemporalAverage` on C++ backend) |
# | Wave analyzers | 2D-FFT FW/BW power vs. shuffled null `FW_ss/BW_ss` (500-ms window, 250-ms overlap) | Windowed 2D-FFT with **electrode-shuffled null `FW_ss/BW_ss`** (`win_s = 0.5 s`, 250-ms overlap, `n_shuffles = 20`) + calibrated `Oz–Fz` arc spacing from `chanLocs.mat` + `waves.information_cascade` at `20, 40, 80 ms` lags (`4, 8, 16` samples) + `spectral.compute_peak_frequency` |

# %% [markdown]
# ## 1. Empirical Lateralized Alpha-Band Traveling Waves & Behavior (Figs. 2–3)
#
# Following `prepareWaves.m` and `plotResBlock.m` from the CC0-1.0 repository, we fold Attend-Left and Attend-Right blocks so electrode lines `1–5` correspond to the **contralateral (attended)** hemisphere, `6` to the midline, and `7–11` to the **ipsilateral (unattended)** hemisphere.
#
# Showing the **time-resolved `DIRECTION × LATERALITY` interaction** (`(FW_contra − FW_ipsi) − (BW_contra − BW_ipsi)`) across all 13 post-stimulus bins reveals **why** pooling the full epoch attenuates the effect: late bins `9–12` reverse sign in BW, so while pooling all 13 bins yields a non-significant interaction (`p = 0.132`), the active post-stimulus window (**bins `0–8`**) shows a statistically significant interaction (**`p ≈ 0.030`**; bin 5 BW `p = 0.026`).

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, monitors
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import alamia2023 as a23

ds = a23.load_alamia2023_dataset(seed=42)
emp = a23.summarize_empirical_attention(ds)
acc_pct = 100.0 * np.nanmean(ds["behav_perf"]) / 60.0
dur_med = float(np.nanmedian(ds["behav_block_dur_s"]))
print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"fwdBLeft shape={ds['fwdBLeft'].shape} | "
    f"behavior: 600 trials/subj, mean acc={acc_pct:.1f}%, median block dur={dur_med:.0f} s "
    f"(trial RT unavailable: timeResponse stores GetSecs() timestamps)"
)
print(
    f"Empirical DIRECTION x LATERALITY (8–12 Hz): "
    f"active bins 0–8 = {emp['inter_act_mean']:+.4f} dB (t={emp['inter_act_t']:+.3f}, p={emp['inter_act_p']:.4f}) | "
    f"bin 5 BW t={emp['bin5_bw_t']:+.2f} (p={emp['bin5_bw_p']:.4f}) | "
    f"full epoch bins 0–12 = {emp['inter_all_mean']:+.4f} dB (t={emp['inter_all_t']:+.3f}, p={emp['inter_all_p']:.4f})"
)
print(
    f"Empirical pooled/centered alpha (8–12 Hz) [dB] (all 13 time bins, 5 blocks): "
    f"Contra FW={np.nanmean(emp['contra_fw']):+.4f} vs. Ipsi FW={np.nanmean(emp['ipsi_fw']):+.4f} "
    f"(paired t={emp['fw_ttest_t']:+.2f}, p={emp['fw_ttest_p']:.3f}) | "
    f"Contra BW={np.nanmean(emp['contra_bw']):+.4f} vs. Ipsi BW={np.nanmean(emp['ipsi_bw']):+.4f} "
    f"(paired t={emp['bw_ttest_t']:+.2f}, p={emp['bw_ttest_p']:.3f})"
)

fig_emp = a23.plot_empirical_attention(emp, ds["behav_perf"], is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Two-Hemisphere TVB `mosaic` Predictive-Coding Model (`TemporalAverage` + EEG Leadfield Projection)
#
# We explicitly construct two 7-level `Subnetwork` hemispheres (`left_hem` and `right_hem`) using `ExprModel.from_equations`, couple each hemisphere hierarchically with directed 12 ms delayed `intra` projections (`FW: Oz→Fz`, `BW: Fz→Oz`), connect homotopic cortical levels across the corpus callosum via `inter(..., lengths=25 mm)`, and project both strips from `monitors.TemporalAverage` through symmetric Gaussian EEG leadfields.

# %%
BilateralPC = ExprModel.from_equations(
    "BilateralPC",
    state_vars=["y", "e"],
    params={"tau": 14.0, "damp": 0.40, "k_fb": 1.05, "drive": 0.0},
    equations={
        "y": "(-damp * y + e + c_y + drive) / tau",
        "e": "(-damp * e - k_fb * y + c_e) / tau",
    },
    cvar=[0, 1],
    coupling_terms=("c_y", "c_e"),
    voi=["y"],
)

n_levels = 7
w_fw = np.zeros((n_levels, n_levels), dtype=np.float64)
w_bw = np.zeros((n_levels, n_levels), dtype=np.float64)
d_intra = np.full((n_levels, n_levels), 12.0, dtype=np.float64)  # cv=1.0 -> 12 ms
for i in range(n_levels):
    if i > 0:
        w_fw[i, i - 1] = 1.0
    if i < n_levels - 1:
        w_bw[i, i + 1] = 1.0

w_cal = np.eye(n_levels, dtype=np.float64)
d_cal = np.full((n_levels, n_levels), 25.0, dtype=np.float64)  # callosal delay
eeg_gain_hemi = a23.build_hemisphere_eeg_gain(n_levels=n_levels, sigma=0.70)


def _make_hemi(name: str, seed: int) -> Subnetwork:
    mdl = BilateralPC(
        tau=np.full(n_levels, 14.0),
        damp=np.full(n_levels, 0.40),
        k_fb=np.full(n_levels, 1.05),
        drive=np.zeros(n_levels),
    )
    return Subnetwork(
        name=name,
        model=mdl,
        scheme=integrators.EulerStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(nsig=np.array([[0.015], [0.005]]), noise_seed=seed),
        ),
        nnodes=n_levels,
    )


def run_bilateral_attention(
    cue_bias: float,
    g_base: float = 0.35,
    g_cal: float = 0.08,
    sim_ms: float = 5500.0,
    burn_ms: float = 1000.0,
    seed: int = 42,
):
    """Run two-hemisphere attention cue; ``cue_bias > 0`` = Attend Right (Left Hem contra)."""
    lh = _make_hemi("left_hem", seed=seed)
    rh = _make_hemi("right_hem", seed=seed + 101)
    b = float(np.clip(cue_bias, -0.70, 0.70))
    # Left hemisphere is contralateral when cue_bias > 0 (Attend Right)
    lh_fw, lh_bw = g_base * (1.0 + b), g_base * (1.0 - b)
    rh_fw, rh_bw = g_base * (1.0 - b), g_base * (1.0 + b)

    # coupling_terms=("c_y", "c_e"): slot 0 (target="y", c_y) enters dy/dt (backward w_bw),
    # and slot 1 (target="e", c_e) enters de/dt (forward w_fw), matching the equations above.
    lh.projections = [
        intra(lh, "y", "y", weights=w_bw, lengths=d_intra, cv=1.0, coupling=Linear(a=lh_bw)),
        intra(lh, "y", "e", weights=w_fw, lengths=d_intra, cv=1.0, coupling=Linear(a=lh_fw)),
    ]
    rh.projections = [
        intra(rh, "y", "y", weights=w_bw, lengths=d_intra, cv=1.0, coupling=Linear(a=rh_bw)),
        intra(rh, "y", "e", weights=w_fw, lengths=d_intra, cv=1.0, coupling=Linear(a=rh_fw)),
    ]
    callosal = [
        inter(lh, rh, "y", "y", weights=w_cal, lengths=d_cal, cv=1.0, coupling=Linear(a=g_cal)),
        inter(rh, lh, "y", "y", weights=w_cal, lengths=d_cal, cv=1.0, coupling=Linear(a=g_cal)),
    ]
    ns = NetworkSet(subnets=[lh, rh], projections=callosal).configure()
    tavg_mon = monitors.TemporalAverage(period=5.0, variables_of_interest=np.array([0], dtype=np.int64))
    sim = Simulator(nets=ns, monitors=[tavg_mon], simulation_length=sim_ms, backend="cpp").configure()
    init_ic = [np.zeros((2, n_levels, 1), dtype=np.float32), np.zeros((2, n_levels, 1), dtype=np.float32)]
    t_ms, src_out = sim.run(initial_conditions=init_ic)[0]
    keep = t_ms >= burn_ms
    src = np.asarray(src_out[keep, 0, :, 0], dtype=np.float64).T
    # Project each hemisphere's cortical strip through its symmetric EEG volume-conduction leadfield
    return np.asarray(t_ms[keep], dtype=np.float64) / 1000.0, eeg_gain_hemi @ src[:n_levels], eeg_gain_hemi @ src[n_levels:]


fs_sim = 200.0
spacing_mm = a23.get_midline_spacing_mm()
t_s, lh_eeg, rh_eeg = run_bilateral_attention(cue_bias=0.30, sim_ms=7000.0, burn_ms=1000.0, seed=42)
lh_res = a23.analyze_hemisphere_wave(lh_eeg, fs_hz=fs_sim, spacing_mm=spacing_mm, n_shuffles=20, shuffle_seed=11)
rh_res = a23.analyze_hemisphere_wave(rh_eeg, fs_hz=fs_sim, spacing_mm=spacing_mm, n_shuffles=20, shuffle_seed=12)
print(
    f"Calibrated Oz–Fz spacing={spacing_mm:.1f} mm | "
    f"cascade lags={lh_res['cascade_lags_ms'].astype(int).tolist()} ms"
)
print(
    f"Attend Right (cue_bias=+0.30) | "
    f"Left Hem (contra): peak={lh_res['peak_f_hz']:.2f} Hz, LR={lh_res['fft']['alpha_lr_db']:+.2f} dB "
    f"(FW/FW_ss={lh_res['fft']['alpha_fw_db']:+.2f}, BW/BW_ss={lh_res['fft']['alpha_bw_db']:+.2f}), "
    f"dphi={lh_res['dphi_rad']:+.3f} rad, coh={lh_res['direction_coherence']:.2f}, "
    f"v={lh_res['v_mm_s']:+.1f} mm/s, casc(20,40,80 ms)={np.round(lh_res['cascade'], 3).tolist()}"
)
print(
    f"Attend Right (cue_bias=+0.30) | "
    f"Right Hem (ipsi):  peak={rh_res['peak_f_hz']:.2f} Hz, LR={rh_res['fft']['alpha_lr_db']:+.2f} dB "
    f"(FW/FW_ss={rh_res['fft']['alpha_fw_db']:+.2f}, BW/BW_ss={rh_res['fft']['alpha_bw_db']:+.2f}), "
    f"dphi={rh_res['dphi_rad']:+.3f} rad, coh={rh_res['direction_coherence']:.2f}, "
    f"v={rh_res['v_mm_s']:+.1f} mm/s, casc(20,40,80 ms)={np.round(rh_res['cascade'], 3).tolist()}"
)

# %% [markdown]
# ## 3. Lateralized Spatial-Attention Cue Sweep (Attend Left ↔ Neutral ↔ Attend Right)
#
# Sweeping the spatial cue bias from **Attend Left (`-0.60`)** through **Neutral (`0.0`)** to **Attend Right (`+0.60`)** (averaged over **8 seeds** with `win_s = 0.5 s` and **electrode-shuffled null `FW_ss/BW_ss`** normalization) yields a tightly symmetric neutral baseline and a clean bilateral crossover: the hemisphere **contralateral** to the attended hemifield shifts toward forward (`Oz → Fz`) alpha waves, while the **ipsilateral** hemisphere shifts toward backward (`Fz → Oz`) alpha waves.

# %%
bias_vals = np.linspace(-0.60, 0.60, 7)
lh_sweep_lr = np.zeros(len(bias_vals), dtype=np.float64)
rh_sweep_lr = np.zeros(len(bias_vals), dtype=np.float64)
sweep_seeds = tuple(range(42, 50))
for idx, bias in enumerate(bias_vals):
    lh_vals, rh_vals = [], []
    for sd in sweep_seeds:
        _, l_i, r_i = run_bilateral_attention(cue_bias=float(bias), sim_ms=5500.0, burn_ms=1000.0, seed=sd + idx * 10)
        lh_vals.append(float(a23.compute_2dfft_fw_bw_db(l_i, fs_hz=fs_sim, win_s=0.5, n_shuffles=10, shuffle_seed=sd)["alpha_lr_db"]))
        rh_vals.append(float(a23.compute_2dfft_fw_bw_db(r_i, fs_hz=fs_sim, win_s=0.5, n_shuffles=10, shuffle_seed=sd + 100)["alpha_lr_db"]))
    lh_sweep_lr[idx] = float(np.mean(lh_vals))
    rh_sweep_lr[idx] = float(np.mean(rh_vals))
    print(f"cue_bias={bias:+.2f} -> Left Hem LR={lh_sweep_lr[idx]:+.2f} dB | Right Hem LR={rh_sweep_lr[idx]:+.2f} dB")

fig_tvb = a23.plot_tvb_bilateral_attention(
    t_s,
    lh_eeg,
    rh_eeg,
    lh_res,
    rh_res,
    bias_vals,
    lh_sweep_lr,
    rh_sweep_lr,
)
plt.show()
