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
# # Reproducing Bajwa et al. (2025): Propofol Sedation & Perturbational Complexity (`PCIst`)
#
# **Citation**: Bajwa, I. J., Nilsen, A. S., Skukies, R., Aamodt, A., Ernst, G., Storm, J. F.,
# & Juel, B. E. (2025). *A repeated awakening study exploring the capacity of complexity measures
# to capture dreaming during propofol sedation.* **Scientific Reports**, 15, 32746.
# DOI: [10.1038/s41598-025-12695-z](https://doi.org/10.1038/s41598-025-12695-z)
# (Paper **CC-BY 4.0**; OpenNeuro [`ds005620`](https://openneuro.org/datasets/ds005620) **CC0 1.0**).
#
# ## Biophysical Mechanism: GABA_A Prolongation Collapses `PCIst`
# Propofol potentiates GABA_A-mediated inhibition, lengthening the inhibitory postsynaptic potential
# decay time constant ($\tau_i = 1/b$) and increasing inhibitory synaptic gain ($B$) in the
# Jansen–Rit cortical column:
#
# $$\ddot{y}_2 = B\,b\,S(C_3 y_0) - 2b\,\dot{y}_2 - b^2 y_2.$$
#
# Lowering $b$ (50 → 20 s⁻¹, i.e., `0.050 → 0.020 ms⁻¹`) and elevating $B$ pushes the coupled
# whole-brain network from rich, spatially differentiated propagating TMS-evoked waves (high `PCIst`)
# toward stereotyped low-complexity slow waves (collapsed `PCIst`).
#
# ## Paper vs. Demo Scope
# | Aspect | Bajwa et al. (2025) | This Demo |
# |---|---|---|
# | Empirical TMS-EEG | 20 recruited (17 completed TMS-EEG, 52 QC'd TEPs), 62 passive EEG + 2 EOG @ 5 kHz, up to 300 pulses (median 300, range 73–300), [-250, +500] ms, 0.5–40 Hz FIR, resampled 1 kHz, [-2, +7] ms pulse interpolation, EOG linear regression + AutoReject + ICA (no SOUND or SSP-SIR) | **Paired awake/propofol HTTP-Range slices** from `ds005620` `sub-1016` (5.5 s each, **~14.1 MB total**, 3 TMS pulses/condition, bad-channel & artifact blanking; `participants.tsv` has 21 rows, 16 with `TMS=True`) |
# | Complexity metric | `PCIst` (Comolatti et al. 2019; Table 4: **53.6 ± 20.4** wake vs. **22.1 ± 5.0** sedation, `p < 0.001`) + `LZc` | Native **`tvb.analyzers.complexity.compute_pcist(..., null_correction=False)`** (with `null_correction=True` null-SNR floor shown for comparison) + **`compute_lzc`** |
# | Mechanistic model | Empirical finding (no whole-brain simulation) | TVB DK-68 **`JansenRit`** (`stvar=[4]` targeting `dy1/dt`) + **`PulseTrain`** + **`monitors.EEG.from_region_gain`** sweep over GABA_A decay rate `b` |
# | Caveat | Full-run cleaned averages show wake > propofol `PCIst` (53.6 vs. 22.1) | Rejecting 1/3 corrupted propofol epoch (`max|z|=173.3`, non-TMS transient) leaves only 3 awake (`ch=63`) and 2 propofol (`ch=60`) uncleaned single-pulse epochs using `resp_start_ms=25.0`. Without AutoReject/ICA and ~300-trial averaging, empirical `PCIst` does not cleanly separate wake vs. propofol (though empirical `LZc` drops from awake to propofol); the artifact-free TVB `JansenRit` model (`stvar=[4]`) reproduces the canonical monotonic `PCIst` and peak-GFP collapse under GABA_A prolongation |

# %% [markdown]
# ## 1. Fetch Paired Awake vs. Propofol TMS-EEG Slices (`ds005620`, `< 15 MB`)

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, simulator
from paper_reproductions import bajwa2025 as b25

ds = b25.load_bajwa2025_dataset(seed=42, synthetic=False)
emp_aw = b25.compute_tep_metrics(ds["awake_evoked"], ds["times_ms"], resp_start_ms=25.0)
emp_sd = b25.compute_tep_metrics(ds["propofol_evoked"], ds["times_ms"], resp_start_ms=25.0)

print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"Participants metadata: {ds['n_subjects_meta']} | "
    f"Downloaded: {ds['bytes_downloaded'] / 1e6:.2f} MB | "
    f"Pulses: {ds['n_pulses']}"
)
print(
    f"Empirical clean-epoch slice (no AutoReject/ICA; |z|>25 epochs rejected):\n"
    f"  awake    ch={emp_aw['evoked'].shape[0]}, PCIst(raw)={emp_aw['pcist']:.2f} "
    f"(null_corr={emp_aw['pcist_adj']:.2f}), LZc={emp_aw['lzc']:.3f}\n"
    f"  propofol ch={emp_sd['evoked'].shape[0]}, PCIst(raw)={emp_sd['pcist']:.2f} "
    f"(null_corr={emp_sd['pcist_adj']:.2f}), LZc={emp_sd['lzc']:.3f}"
)

# %% [markdown]
# ## 2. TVB Whole-Brain `JansenRit` + `PulseTrain` + `monitors.EEG.from_region_gain`
#
# We construct a 68-region Desikan–Killiany connectome (`connectivity_68.zip`), place a
# smooth 64-sensor upper-hemisphere EEG leadfield (`monitors.EEG.from_region_gain`), apply a
# focal single-pulse TMS `PulseTrain` (`amp = 0.8 kHz`, `tau = 3.0 ms`) to left motor cortex (`l_precentral`),
# **explicitly targeting `mdl.stvar = np.array([4])` (`y4 = dy1/dt`)** so the stimulus drives the excitatory
# pyramidal population rather than falling back to `JansenRit`'s default `cvar = [1, 2]` (which injects
# identically into `y1` and `y2`, canceling 13.7× of the `y1 - y2` EEG dipole). We sweep the Jansen–Rit
# GABA_A inhibitory rate `b` (`0.050 → 0.022 ms⁻¹`) and gain `B` (`22 → 35 mV`).
# Because `HeunDeterministic` yields identically zero pre-stimulus baseline in `eeg_stim - eeg_base`,
# we average across `n_seeds = 5` independent sensor-noise draws per state with distinct seeds per state
# and a single fixed measurement-noise floor `sigma = 0.005 * sd_awake` so `compute_pcist` evaluates SNR
# against a consistent baseline without factoring out the wake → propofol GFP suppression. We pass
# `null_correction=False` (unadjusted Comolatti 2019 `min_snr=1.1`) and report `null_correction=True` alongside `LZc`.

# %%
conn = Connectivity.from_file("connectivity_68.zip")
w_norm = conn.weights.copy()
np.fill_diagonal(w_norm, 0.0)
row_sums = w_norm.sum(axis=1, keepdims=True)
conn.weights = np.divide(w_norm, row_sums, out=np.zeros_like(w_norm), where=row_sums > 0)
conn.speed = np.array([3.9])
conn.configure()
dt = 0.5
conn.set_idelays(dt)

n_reg = conn.number_of_regions
ic_zero = np.zeros((conn.horizon, 6, n_reg, 1), dtype=np.float64)
labels = [str(l) for l in conn.region_labels]
stim_idx = next(i for i, l in enumerate(labels) if "l_precentral" in l.lower())
eeg_gain = b25.build_spherical_eeg_gain(conn.centres, n_sensors=64)

weight = np.zeros(n_reg, dtype=np.float64)
weight[stim_idx] = 1.0
stim_ms = 600.0
sim_len_ms = 1050.0


def _sim_jr_eeg(b_ms: float, B_mv: float, amp: float) -> tuple:
    # amp is in kHz (JansenRit external drive mu=0.12 kHz = 120 Hz; 0.8 kHz over tau=3 ms on y4=dy1/dt).
    eqn = PulseTrain(parameters={"T": 2000.0, "tau": 3.0, "amp": amp, "onset": stim_ms})
    stimulus = StimuliRegion(temporal=eqn, connectivity=conn, weight=weight)
    mdl = models.JansenRit(
        A=np.array([3.25]),
        B=np.array([B_mv]),
        a=np.array([0.10]),
        b=np.array([b_ms]),
        v0=np.array([6.0]),
        mu=np.array([0.12]),
        variables_of_interest=("y1", "y2"),
    )
    # Target excitatory synaptic drive (y4 = dy1/dt) instead of default stvar=None -> cvar=[1, 2],
    # which cancels the y1 - y2 EEG dipole.
    mdl.stvar = np.array([4])
    mon = monitors.EEG.from_region_gain(gain=eeg_gain, period=4.0, variables_of_interest=[0, 1])
    sim = simulator.Simulator(
        model=mdl,
        connectivity=conn,
        coupling=coupling.SigmoidalJansenRit(a=np.array([4.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon,),
        stimulus=stimulus,
        initial_conditions=ic_zero.copy(),
        simulation_length=sim_len_ms,
    )
    sim.configure()
    t0 = float(sim.current_step) * dt
    (t_arr, data_arr), = sim.run()
    # Subtract history-buffer start offset so stimulus onset aligns with stim_ms.
    return t_arr - t0, (data_arr[:, 0, :, 0] - data_arr[:, 1, :, 0]).T


def run_tms_state(
    b_ms: float,
    B_mv: float,
    noise_sigma: float | None = None,
    seed: int = 42,
    n_seeds: int = 5,
) -> tuple[dict, float]:
    """Run paired stimulated/baseline Jansen-Rit TMS trials and score seed-averaged PCIst."""
    t_arr, eeg_stim = _sim_jr_eeg(b_ms, B_mv, amp=0.8)
    _, eeg_base = _sim_jr_eeg(b_ms, B_mv, amp=0.0)
    evoked = eeg_stim - eeg_base
    if noise_sigma is None:
        sd_ref = max(float(np.std(evoked[:, t_arr >= stim_ms + 10.0])), 1e-9)
        noise_sigma = 0.005 * sd_ref
    pcists, pcists_adj, lzcs = [], [], []
    metrics = None
    for k in range(max(1, int(n_seeds))):
        rng = np.random.default_rng(seed + k)
        evoked_noisy = evoked + rng.normal(0.0, noise_sigma, size=evoked.shape)
        m_k = b25.compute_tep_metrics(evoked_noisy, t_arr, stim_ms=stim_ms, null_correction=False)
        pcists.append(float(m_k["pcist"]))
        pcists_adj.append(float(m_k["pcist_adj"]))
        lzcs.append(float(m_k["lzc"]))
        if metrics is None:
            metrics = m_k
    metrics["pcist"] = float(np.mean(pcists))
    metrics["pcist_std"] = float(np.std(pcists))
    metrics["pcist_adj"] = float(np.mean(pcists_adj))
    metrics["lzc"] = float(np.mean(lzcs))
    metrics["b_ms"] = b_ms
    metrics["B_mv"] = B_mv
    return metrics, noise_sigma


state_grid = [
    (0.050, 22.0),  # Awake baseline
    (0.042, 25.0),  # Light sedation
    (0.035, 28.0),  # Moderate sedation
    (0.028, 31.5),  # Deep sedation
    (0.022, 35.0),  # Propofol slow-wave state
]
sim_states = []
shared_sigma = None
for s_idx, (b_ms, B_mv) in enumerate(state_grid):
    st_metrics, shared_sigma = run_tms_state(b_ms, B_mv, noise_sigma=shared_sigma, seed=42 + 100 * s_idx, n_seeds=5)
    sim_states.append(st_metrics)
print(f"Shared deterministic-baseline noise floor sigma = {shared_sigma:.5f} a.u. (0.005 * awake evoked SD, 5 distinct seeds/state)")
for s in sim_states:
    print(
        f"b={s['b_ms']*1000:4.1f} s⁻¹ | B={s['B_mv']:4.1f} mV | "
        f"TVB PCIst(raw)={s['pcist']:.2f}±{s['pcist_std']:.2f} (null_corr={s['pcist_adj']:.2f}) | "
        f"LZc={s['lzc']:.3f} | peak GFP={s['gfp'].max():.3f}"
    )

# %% [markdown]
# ## 3. Empirical TEPs vs. TVB `PCIst` Collapse Across Sedation Depth

# %%
fig = b25.plot_bajwa2025_results(
    emp_aw, emp_sd, sim_states, is_synthetic=bool(ds["is_synthetic"])
)
plt.show()
