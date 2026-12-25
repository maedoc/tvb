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
# # Reproducing Xiang et al. (2024): Sleep Deprivation EEG Spectral Slowing with TVB Jansen–Rit Dynamics
#
# **Citation**: Xiang, C., Fan, X., Bai, D., Lv, K., & Lei, X. (2024).
# *A resting-state EEG dataset for sleep deprivation.*
# **Scientific Data**, 11, 427.
# DOI: [10.1038/s41597-024-03268-2](https://doi.org/10.1038/s41597-024-03268-2)
# (**CC-BY 4.0** paper; OpenNeuro [`ds004902`](https://openneuro.org/datasets/ds004902) **CC0** public domain).
#
# ## Mechanistic Hypothesis
# Accumulating sleep pressure during acute sleep deprivation (SD) enhances GABAergic/adenosinergic inhibitory tone and slows effective IPSP decay kinetics. In TVB's whole-brain `JansenRit` neural-mass model, reducing the inhibitory synaptic rate constant $b$ (equivalent to lengthening inhibitory time constant $\tau_i = 1/b$) shifts cortical resonance downward from the resting **alpha peak (~9–10 Hz)** toward **theta/delta slowing (5–8 Hz)**, attenuates relative alpha power, and steepens the aperiodic `1/f` falloff.
#
# ## Paper vs. Demo Scope
# | Aspect | Xiang et al. (2024) | This Demo |
# |---|---|---|
# | Cohort | 71 EO / 38 EC healthy adults, 61-ch EEG (NS vs. SD) | OpenNeuro `ds004902` `sub-01` paired EC sessions (`ses-1` NS vs. `ses-2` SD, first 60 s each) |
# | Preprocessing | Full EEGLAB artifact rejection & ICA | Common-average reference + 1–45 Hz zero-phase Butterworth bandpass (`neuro_io.read_eeglab_set`) |
# | TVB model | Dataset descriptor (no neural-mass model) | Whole-brain `JansenRit` on `connectivity_76.zip` + `monitors.EEG.from_region_gain` (61-ch spherical proxy) |
# | Biomarkers | Spectral power, vigilance, sleepiness | `tvb.analyzers.spectral` (`compute_welch_psd`, `compute_peak_frequency`, `compute_bandpower`, `detrend_one_over_f`) + `analyzers.complexity` (`compute_lzc`, `compute_spectral_entropy`) |

# %% [markdown]
# ## 1. Empirical Paired Resting-State EEG (`sub-01`: Normal Sleep vs. Sleep Deprivation)
#
# We fetch `sub-01` eyes-closed `ses-1` (Normal Sleep, NS) and `ses-2` (Sleep Deprivation, SD) `.set`/`.fdt` files directly from OpenNeuro S3 HTTPS using `neuro_io.fetch_openneuro_s3_file` and `neuro_io.read_eeglab_set(..., max_seconds=60.0)` (no `mne` required).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit
from paper_reproductions import xiang2024 as xi

pair = xi.load_xiang_pair(max_seconds=60.0, seed=42)
emp_ns = xi.compute_eeg_summary(pair["ns"]["data"], float(pair["ns"]["sfreq"]), fit_range=(3.0, 40.0))
emp_sd = xi.compute_eeg_summary(pair["sd"]["data"], float(pair["sd"]["sfreq"]), fit_range=(3.0, 40.0))

for name, rec, sm in (("NS (ses-1)", pair["ns"], emp_ns), ("SD (ses-2)", pair["sd"], emp_sd)):
    bp = sm["bandpower"]
    print(
        f"Empirical {name} shape={rec['data'].shape} fs={rec['sfreq']:.0f} Hz synthetic={rec['is_synthetic']} | "
        f"peak={sm['peak_hz']:.2f} Hz | 1/f={sm['one_over_f_exp']:.2f} | LZC={sm['lzc']:.3f} | "
        f"SpEnt={sm['spectral_entropy']:.3f} | d={bp['delta']:.2f} t={bp['theta']:.2f} "
        f"a={bp['alpha']:.2f} b={bp['beta']:.2f}"
    )

# %% [markdown]
# ## 2. Whole-Brain TVB `JansenRit` + 61-Channel `monitors.EEG` Sleep-Pressure Sweep
#
# We construct a 76-region `JansenRit` whole-brain network (`connectivity_76.zip`) using canonical
# `SigmoidalJansenRit` two-variable coupling (`source_cvar=["y1", "y2"]`, avoiding the deprecated single-variable
# legacy lowering), project the pyramidal postsynaptic potential proxy (`y1 - y2`) through a 61-channel upper-hemisphere
# spherical-proxy `monitors.EEG.from_region_gain` forward operator, and sweep the inhibitory decay rate `b` centered
# around canonical Jansen–Rit `0.050 ms⁻¹` (`0.060 → 0.040 ms⁻¹`).

# %%
conn = Connectivity.from_file("connectivity_76.zip")
conn.configure()
w_norm, lengths_mm = xi.prepare_tvb_connectome(conn)
n_reg = len(w_norm)
eeg_gain = xi.build_eeg_gain_matrix(conn.centres, n_sensors=61)


def run_jr_eeg(b_rate: float, sim_ms: float = 8000.0, burn_ms: float = 2000.0, seed: int = 42):
    """Simulate whole-brain JansenRit EEG projected to 61 sensors at inhibitory decay rate *b_rate*."""
    model = models.JansenRit(
        A=np.full(n_reg, 3.25),
        B=np.full(n_reg, 22.0),
        a=np.full(n_reg, 0.10),
        b=np.full(n_reg, b_rate),
        mu=np.full(n_reg, 0.22),
        v0=np.full(n_reg, 6.0),
        p_min=np.full(n_reg, 0.12),
        p_max=np.full(n_reg, 0.32),
    )
    sn = Subnetwork(
        name="cortex",
        model=model,
        scheme=integrators.HeunStochastic(
            dt=0.5,
            # Index 4 = y4 (derivative of excitatory PSP y1), equivalent to noisy external drive p(t).
            # Diffusion D = nsig; TVB noise amplitude g = sqrt(2 * nsig) ≈ 0.245.
            noise=integrators.noise.Additive(nsig=np.array([[0.0], [0.0], [0.0], [0.0], [0.03], [0.0]]), noise_seed=seed),
        ),
        nnodes=n_reg,
    )
    # Classic two-variable SigmoidalJansenRit coupling uses (y1 - y2) in kHz units (avoiding Legacy lowering).
    sn.projections = [intra(sn, ["y1", "y2"], "y1", weights=w_norm, lengths=lengths_mm, cv=4.0, coupling=SigmoidalJansenRit(a=30.0))]
    mon_eeg = monitors.EEG.from_region_gain(eeg_gain, period=4.0, variables_of_interest=[1, 2])
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        monitors=[mon_eeg],
        simulation_length=sim_ms,
        backend="cpp",
    ).configure()
    ic0 = np.zeros((6, n_reg, 1), dtype=np.float32)
    t_ms, y_out = sim.run(initial_conditions=[ic0])[0]
    fs_sim = 1000.0 / float(np.median(np.diff(t_ms)))
    keep = t_ms >= burn_ms
    eeg_ch_t = (y_out[keep, 0, :, 0] - y_out[keep, 1, :, 0]).astype(np.float64).T
    return eeg_ch_t, fs_sim


b_vals = np.array([0.060, 0.050, 0.045, 0.040], dtype=np.float64)
sweep_res = []
for idx, b_val in enumerate(b_vals):
    eeg_sim, fs_sim = run_jr_eeg(float(b_val), seed=42 + idx)
    sm = xi.compute_eeg_summary(eeg_sim, fs_sim, fit_range=(3.0, 40.0))
    sweep_res.append(sm)
    bp = sm["bandpower"]
    print(
        f"  TVB b={b_val:.3f} ms⁻¹: peak={sm['peak_hz']:.2f} Hz | 1/f={sm['one_over_f_exp']:.2f} | "
        f"LZC={sm['lzc']:.3f} | d={bp['delta']:.2f} t={bp['theta']:.2f} a={bp['alpha']:.2f} b={bp['beta']:.2f}"
    )

sim_ns, sim_sd = sweep_res[0], sweep_res[1]
fig = xi.plot_xiang_comparison(emp_ns, emp_sd, sim_ns, sim_sd, b_vals, sweep_res, is_synthetic=bool(pair["ns"]["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 3. Quantitative Interpretation & Caveats
# - With canonical two-variable `SigmoidalJansenRit(["y1", "y2"])` coupling (`a = 30.0`, `v0 = 6.0`) and an
#   upper-hemisphere 61-channel EEG montage, slowing inhibitory decay `b` across `0.060 → 0.050 → 0.045 → 0.040 ms⁻¹`
#   slows the spectral peak (`7.50 → 6.91 → 4.88 → 4.96 Hz`), monotonically suppresses relative alpha
#   (`0.42 → 0.28 → 0.16 → 0.12`), elevates relative theta (`0.31 → 0.51 → 0.59 → 0.62`), and steepens then plateaus the
#   matched `3–40 Hz` positive `1/f` exponent `χ = -slope` (`1.82 → 2.25 → 2.52 → 2.52`).
# - The simulated peak shift from `0.060 → 0.050 ms⁻¹` (`−0.59 Hz`) closely tracks single-subject `sub-01`'s empirical
#   shift (`9.25 → 8.81 Hz`, `−0.44 Hz`), while the baseline peak sits ~1.75 Hz lower than `sub-01` (one subject from
#   a 71-EO / 38-EC adult cohort).
# - In raw uncleaned single-subject `sub-01` SD EEG (no ICA muscle-artifact removal), elevated high-frequency beta/gamma
#   EMG power flattens the empirical `3–40 Hz` `1/f` exponent `χ = -slope` (`1.83 → 1.43`) and nudges LZC upward
#   (`0.773 → 0.804` at matched `100 Hz / 6 s`), whereas pure synaptic slowing steepens the simulated `1/f` exponent and reduces LZC (`0.804 → 0.597` at matched `100 Hz / 6 s` via `resample_poly`). Zero initial conditions (`ic0 = 0`) ensure bit-for-bit reproducibility across runs (omitting `initial_conditions` draws unseeded C++ history).
