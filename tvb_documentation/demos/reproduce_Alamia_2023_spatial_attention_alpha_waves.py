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
# ## Bilateral Predictive-Coding Network Equations
# Extending the single-midline predictive-coding hierarchy of Alamia & VanRullen (2019) to **two callosally coupled hemispheres** ($h \in \{L, R\}$, each with 7 levels $i = 0 \dots 6$ from occipital `Oz` to frontal `Fz`), every node evolves via TVB's `ExprModel.from_equations`:
#
# $$\tau\,\dot{y}_{h,i} = -\gamma\, y_{h,i} + e_{h,i} + g_{\mathrm{bw},h}\, y_{h,i+1}(t - d) + g_{\mathrm{cal}}\, y_{\bar{h},i}(t - d_{\mathrm{cal}}) + I_{h,i}(t),$$
# $$\tau\,\dot{e}_{h,i} = -\gamma\, e_{h,i} - k_{\mathrm{fb}}\, y_{h,i} + g_{\mathrm{fw},h}\, y_{h,i-1}(t - d),$$
#
# where lateralized spatial attention shifts each hemisphere's feedforward/feedback balance asymmetrically:
# - **Contralateral (attended) hemisphere**: elevated bottom-up gain $g_{\mathrm{fw},c} = g_0 (1 + \beta)$ and reduced top-down inhibition $g_{\mathrm{bw},c} = g_0 (1 - \beta)$ → **forward (`Oz → Fz`) alpha waves**.
# - **Ipsilateral (unattended) hemisphere**: elevated top-down feedback $g_{\mathrm{bw},i} = g_0 (1 + \beta)$ and suppressed ascending drive $g_{\mathrm{fw},i} = g_0 (1 - \beta)$ → **backward (`Fz → Oz`) alpha waves**.
#
# ## Paper vs. Demo Scope
# | Aspect | Alamia et al. (2023) | This Demo |
# |---|---|---|
# | Empirical wave data | `dataWavesAttention.mat` (`14×45×13×5×16`, 16 subj) | **Exact live OSF download** (16.0 MB) folded via `prepareWaves.m` logic |
# | Behavioral data | `outputBehavioral.mat` (16 subj × 10 blocks) | **Exact live OSF download** (144 KB) summarizing detection accuracy & RT |
# | Bilateral model | Conceptual two-hemisphere predictive coding | Explicit two-hemisphere TVB `mosaic` (`left_hem` + `right_hem`, `intra` FW/BW + `inter` callosal delays) + symmetric EEG leadfield projection (`TemporalAverage` on C++ backend) |
# | Wave analyzers | 2D-FFT FW/BW power vs. shuffled null (dB) | Windowed 2D-FFT log-ratio + `tvb.analyzers.waves.{detect_phase_waves, information_cascade}` + `spectral.compute_peak_frequency` |

# %% [markdown]
# ## 1. Empirical Lateralized Alpha-Band Traveling Waves & Behavior (Figs. 2–3)
#
# Following `prepareWaves.m` and `plotResBlock.m` from the CC0-1.0 repository, we fold Attend-Left and Attend-Right blocks so electrode lines `1–5` correspond to the **contralateral (attended)** hemisphere, `6` to the midline, and `7–11` to the **ipsilateral (unattended)** hemisphere, then center paired hemispheres to isolate the lateralized attention effect.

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
rt_med = float(np.nanmedian(ds["behav_rt_ms"]))
print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"fwdBLeft shape={ds['fwdBLeft'].shape} | "
    f"behavior mean acc={acc_pct:.1f}% | median RT={rt_med:.0f} ms"
)
print(
    f"Empirical centered alpha (8–12 Hz) [dB]: "
    f"Contra FW={np.nanmean(emp['contra_fw']):+.3f} vs. Ipsi FW={np.nanmean(emp['ipsi_fw']):+.3f} | "
    f"Contra BW={np.nanmean(emp['contra_bw']):+.3f} vs. Ipsi BW={np.nanmean(emp['ipsi_bw']):+.3f}"
)

fig_emp = a23.plot_empirical_attention(emp, ds["behav_perf"], is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Two-Hemisphere TVB `mosaic` Predictive-Coding Model (`intra` + `inter` + `monitors.EEG`)
#
# We explicitly construct two 7-level `Subnetwork` hemispheres (`left_hem` and `right_hem`) using `ExprModel.from_equations`, couple each hemisphere hierarchically with directed 12 ms delayed `intra` projections (`FW: Oz→Fz`, `BW: Fz→Oz`), connect homotopic cortical levels across the corpus callosum via `inter(..., lengths=25 mm)`, and project both strips through symmetric Gaussian EEG leadfields (`monitors.EEG.from_region_gain`).

# %%
BilateralPC = ExprModel.from_equations(
    "BilateralPC",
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
        tau=np.full(n_levels, 16.5),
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
    g_base: float = 0.45,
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

    lh.projections = [
        intra(lh, "y", "y", weights=w_fw, lengths=d_intra, cv=1.0, coupling=Linear(a=lh_fw)),
        intra(lh, "y", "e", weights=w_bw, lengths=d_intra, cv=1.0, coupling=Linear(a=lh_bw)),
    ]
    rh.projections = [
        intra(rh, "y", "y", weights=w_fw, lengths=d_intra, cv=1.0, coupling=Linear(a=rh_fw)),
        intra(rh, "y", "e", weights=w_bw, lengths=d_intra, cv=1.0, coupling=Linear(a=rh_bw)),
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
t_s, lh_eeg, rh_eeg = run_bilateral_attention(cue_bias=0.55, seed=42)
lh_res = a23.analyze_hemisphere_wave(lh_eeg, fs_hz=fs_sim)
rh_res = a23.analyze_hemisphere_wave(rh_eeg, fs_hz=fs_sim)
print(
    f"Attend Right (cue_bias=+0.55) | "
    f"Left Hem (contra): peak={lh_res['peak_f_hz']:.2f} Hz, LR={lh_res['fft']['alpha_lr_db']:+.2f} dB, "
    f"coh={lh_res['direction_coherence']:.2f}, v_x={lh_res['v_x']:+.2f}"
)
print(
    f"Attend Right (cue_bias=+0.55) | "
    f"Right Hem (ipsi):  peak={rh_res['peak_f_hz']:.2f} Hz, LR={rh_res['fft']['alpha_lr_db']:+.2f} dB, "
    f"coh={rh_res['direction_coherence']:.2f}, v_x={rh_res['v_x']:+.2f}"
)

# %% [markdown]
# ## 3. Lateralized Spatial-Attention Cue Sweep (Attend Left ↔ Neutral ↔ Attend Right)
#
# Sweeping the spatial cue bias from **Attend Left (`-0.60`)** through **Neutral (`0.0`)** to **Attend Right (`+0.60`)** yields a clean bilateral crossover: the hemisphere **contralateral** to the attended hemifield switches to forward (`Oz → Fz`) alpha waves, while the **ipsilateral** hemisphere flips to backward (`Fz → Oz`) alpha waves.

# %%
bias_vals = np.linspace(-0.60, 0.60, 7)
lh_sweep_lr = np.zeros(len(bias_vals), dtype=np.float64)
rh_sweep_lr = np.zeros(len(bias_vals), dtype=np.float64)
for idx, bias in enumerate(bias_vals):
    _, l_i, r_i = run_bilateral_attention(cue_bias=float(bias), sim_ms=4500.0, burn_ms=1000.0, seed=42 + idx)
    lh_sweep_lr[idx] = float(a23.compute_2dfft_fw_bw_db(l_i, fs_hz=fs_sim)["alpha_lr_db"])
    rh_sweep_lr[idx] = float(a23.compute_2dfft_fw_bw_db(r_i, fs_hz=fs_sim)["alpha_lr_db"])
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
