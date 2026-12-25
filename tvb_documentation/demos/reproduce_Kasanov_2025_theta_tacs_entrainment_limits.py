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
# # Reproducing Kasanov et al. (2025): Entrainment Limits of 6 Hz Theta tACS
#
# **Citation**: Kasanov, D., Dorogina, O., Mushtaq, F., & Pavlov, Y. G. (2025).
# *Theta Transcranial Alternating Current Stimulation Is Not Effective in Improving Working Memory Performance.*
# **Journal of Cognitive Neuroscience**, 37(3), 641–656.
# DOI: [10.1162/jocn_a_02269](https://doi.org/10.1162/jocn_a_02269)
# *(bioRxiv preprint [10.1101/2024.03.20.585954](https://doi.org/10.1101/2024.03.20.585954), CC-BY 4.0;
# journal publisher license unlisted — no manuscript figures are reproduced or embedded.)*
#
# **Open Data**:
# - OpenNeuro [`ds005034`](https://openneuro.org/datasets/ds005034) (**CC0 1.0**) — paired 129-ch EGI resting-state EEG (`sub-04`, `ses-sham` & `ses-verum`).
# - OSF [`v2qwc`](https://osf.io/v2qwc/) — Experiment 1 behavioral dataset (`Exp1_behData.csv`, *n* = 31).
#
# ## Biophysical Model & Equations
# Each node of a 6-node fronto-parietal dipolar circuit (3 frontal ~6 Hz theta hubs with `Fpz` weight $+1$,
# 3 posterior ~10 Hz alpha hubs with `CPz` weight $-1$) follows TVB's supercritical Hopf oscillator
# (`models.SupHopf`) driven by a 6 Hz periodic field (`datatypes.equations.Sinusoid`, with
# `frequency = 0.006` kHz = 6 Hz in TVB millisecond units):
#
# $$\dot{z}_j = \left(a_j^{\text{eff}} - |z_j|^2\right) z_j + i\omega_j z_j + \sum_k W_{jk} z_k + d_j A_{\text{tACS}} \sin(2\pi f_{\text{tACS}} t) + \sigma \eta_j(t),$$
#
# projected to 4 scalp EEG sensors via `monitors.EEG.from_region_gain`. A **phenomenological** slow
# fronto-parietal inhibitory adaptation state ($\tau = 4\,\mathrm{s}$) tracks excess frontal theta
# drive during stimulation, illustrating weak/transient theta aftereffects alongside sustained
# off-target posterior alpha suppression once stimulation ends (rather than emerging purely from
# `w_fp` coupling alone).
#
# ## Paper vs. Demo Scope
# | Aspect | Kasanov et al. (2025) | This Demo |
# |---|---|---|
# | Behavioral cohort | Exp 1 (*n* = 31), 3 tasks × 2 loads | Full OSF `v2qwc` `Exp1_behData.csv` (*n* = 31) paired verum − sham analysis |
# | EEG finding & caveat | No theta/alpha change at rest (`n = 25`: theta `p = .285`, alpha `p = .466`, CSD Laplacian + ICA + Fz/posterior ROIs); reduced **WM delay-period** alpha (`p = .002`) & beta (`p = .015`) | Illustrative paired `sub-04` resting EC EEG all-channel avg (`116/119` good ch, no CSD/ICA/ROI selection; note `ses-verum` lacks an `eyec` marker before `eyeo` at `152.2 s`) |
# | Mechanism | Empirical null rest + WM-delay alpha/beta suppression | Native TVB **`nb.sweep`** (`monitor="raw"`, `HeunDeterministic(dt = 0.5 ms)`, `simulation_length = 2500.0 ms`) confirming theoretical post-stimulus relaxation (`τ = 1/|a| ≈ 100–1000 ms`) limits aftereffects even when online PLV ≈ 0.99; matching Python Euler for Arnold tongue (A) & 6-node phenomenological `adapt` circuit (C–D) |

# %% [markdown]
# ## 1. Empirical Resting-State EEG & Behavioral Working-Memory Results
#
# We load the paired Experiment 1 behavioral dataset (`Exp1_behData.csv`) and illustrative paired
# `sub-04` sham vs. verum resting-state EEG (`ds005034`), compute Welch PSD and bandpower using TVB's
# native `compute_welch_psd` / `compute_bandpower`, and examine both the null working-memory effect
# and off-target alpha suppression. *Caveat:* Kasanov et al. (2025) reported **null resting EEG** (theta `p = .285`, alpha `p = .466`,
# `n = 25` with CSD Laplacian, ICA, and Fz/posterior ROIs) and significant suppression only during the **WM delay period**
# (alpha `p = .002`, beta `p = .015`); here `sub-04` averages all good channels without CSD/ICA/ROIs, and `ses-verum` lacks an explicit `eyec` event marker before `eyeo` at `152.2 s`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.spectral import compute_bandpower, compute_welch_psd
from tvb.datatypes.equations import Sinusoid
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import kasanov2025 as ka

beh = ka.load_kasanov2025_behavior(seed=42)
eeg_pair = ka.load_kasanov2025_rest_eeg(subject_id="sub-04", max_seconds=150.0, seed=42)
psd_sham = ka.preprocess_and_compute_psd(eeg_pair["sham"], float(eeg_pair["sfreq"]))
psd_verum = ka.preprocess_and_compute_psd(eeg_pair["verum"], float(eeg_pair["sfreq"]))

acc_mu, _ = ka.compute_beh_delta_summary(*beh["accuracy"])
th_pct = 100.0 * (psd_verum["bp_abs"]["theta"] / max(psd_sham["bp_abs"]["theta"], 1e-12) - 1.0)
al_pct = 100.0 * (psd_verum["bp_abs"]["alpha"] / max(psd_sham["bp_abs"]["alpha"], 1e-12) - 1.0)
print(
    f"Behavior source: {beh['source']} (n={beh['n_subjects']}) | "
    f"Mean Δaccuracy (verum−sham): {np.nanmean(acc_mu):+.2f}%"
)
print(
    f"EEG source: {eeg_pair['source']} | sham shape={eeg_pair['sham'].shape}, "
    f"verum shape={eeg_pair['verum'].shape} | good ch={psd_sham['n_good']}/{psd_verum['n_good']}"
)
print(
    f"Resting bandpower Δ (verum vs sham): theta = {th_pct:+.1f}% | alpha = {al_pct:+.1f}%"
)

fig_emp = ka.plot_empirical_kasanov(beh, psd_sham, psd_verum, str(eeg_pair["subject_id"]))
plt.show()

# %% [markdown]
# ## 2. 6 Hz `SupHopf` Arnold Tongue & Post-Stimulus Relaxation Limit (`nb.sweep`)
#
# First we evaluate a 2D Arnold-tongue grid `(f_tacs, A_tacs)` on a 6 Hz `SupHopf` oscillator
# ($\omega_0 = 2\pi \cdot 0.006\,\mathrm{rad/ms}$) using matching Python Euler integration. Notice
# that on resonance (6 Hz), **online entrainment already reaches `PLV ≈ 0.99` at `amp = 0.0005`**.
# Therefore, the critical biophysical limit is **offline persistence**, not failure of online
# phase-locking: we run TVB's native C++ **`nb.sweep`** across subcritical Hopf bifurcation values
# $a \in [-0.010, -0.001]\,\mathrm{ms}^{-1}$ starting from small linear radius $r_0 = 0.005$
# ($r_0^2 = 2.5\times 10^{-5} \ll |a|$) with `HeunDeterministic(dt = 0.5 ms)` over `2500.0 ms` and read `sw_relax.times` directly,
# confirming linear exponential relaxation $\tau = 1/|a| \approx 100\text{–}1000\,\mathrm{ms}$ once stimulation ends
# (avoiding the spurious Euler `dt = 1.0 ms` radial growth $0.5(\omega_0\,dt)^2 \approx +0.000711\,\mathrm{ms}^{-1}$).

# %%
freqs_hz = np.linspace(4.0, 8.0, 17)
amps = np.linspace(0.0, 0.0016, 15)
f_grid, a_grid = np.meshgrid(freqs_hz, amps)
w_drive = 2.0 * np.pi * f_grid * 1e-3
w0 = 2.0 * np.pi * 6.0 * 1e-3
a0 = 0.008
rng_at = np.random.default_rng(42)

x_at = np.full_like(a_grid, np.sqrt(a0))
y_at = np.zeros_like(a_grid)
plv_sum = np.zeros_like(a_grid, dtype=np.complex128)
t_at = np.arange(0.0, 6000.0, 1.0)
for step in range(len(t_at)):
    drive = a_grid * np.sin(w_drive * t_at[step]) if step >= 2000 else 0.0
    r2 = x_at * x_at + y_at * y_at
    dx = (a0 - r2) * x_at - w0 * y_at + drive
    dy = (a0 - r2) * y_at + w0 * x_at
    x_at = x_at + dx + 0.00025 * rng_at.standard_normal(x_at.shape)
    y_at = y_at + dy + 0.00025 * rng_at.standard_normal(x_at.shape)
    if step >= 2500:
        plv_sum += np.exp(1j * (np.arctan2(y_at, x_at) - w_drive * t_at[step]))
plv_map = np.abs(plv_sum) / (len(t_at) - 2500)

# Native TVB nb.sweep quantifying post-stimulation envelope decay across subcritical a
relax_a = np.array([-0.010, -0.007, -0.005, -0.003, -0.002, -0.001], dtype=np.float64)
hopf_m = models.SupHopf(
    a=np.array([-0.005]),
    omega=np.array([w0]),
    variables_of_interest=["x", "y"],
)
sn_theta = Subnetwork(
    name="theta",
    model=hopf_m,
    scheme=integrators.HeunDeterministic(dt=0.5),
    nnodes=1,
    monitors=[monitors.TemporalAverage(period=5.0)],
)
sn_theta.projections = [
    intra(sn_theta, "x", "x", weights=np.zeros((1, 1)), lengths=np.zeros((1, 1)), cv=4.0, coupling=Linear(a=0.0))
]
net_theta = NetworkSet(subnets=[sn_theta]).configure()
sw_relax = nb.sweep(
    net_theta,
    simulation_length=2500.0,
    burn_in_ms=0.0,
    monitor="raw",
    initial_states=[np.array([0.005, 0.0], dtype=np.float64).reshape(1, 2, 1, 1)],
    seed=42,
    device="cpu",
    **{"theta.a": relax_a},
)
tr_relax = np.asarray(sw_relax.raw["theta"], dtype=np.float64)
# Extract decay time constant tau (ms) directly from sw_relax.times (raw monitor outputs dt = 1.0 ms)
t_rel = np.asarray(sw_relax.times, dtype=np.float64)
dt_rel = float(t_rel[1] - t_rel[0]) if t_rel.size > 1 else 1.0
relax_tau_ms = np.zeros(len(relax_a))
for idx in range(len(relax_a)):
    env = np.hypot(tr_relax[idx, :, 0, 0, 0], tr_relax[idx, :, 1, 0, 0])
    below = np.where(env <= env[0] / np.e)[0]
    relax_tau_ms[idx] = float(t_rel[below[0]]) if below.size else float(t_rel[-1])

print(
    f"nb.sweep elapsed: {sw_relax.elapsed_seconds:.2f} s | raw dt={dt_rel:.1f} ms | "
    f"τ(a=-0.010)={relax_tau_ms[0]:.0f} ms → τ(a=-0.001)={relax_tau_ms[-1]:.0f} ms"
)
print(
    f"Arnold tongue PLV @ 6 Hz (amps[3]={amps[3]:.4f}): {plv_map[3, 8]:.3f} | "
    f"@ 5 Hz: {plv_map[3, 4]:.3f} | @ 6 Hz (weak=0.0005): {plv_map[int(np.argmin(np.abs(amps - 0.0005))), 8]:.3f}"
)

# %% [markdown]
# ## 3. Standalone Phenomenological Extension: Coupled Fronto-Parietal Cross-Band Adaptation (Panels C–D)
#
# As a standalone NumPy phenomenological extension (bypassing TVB's `Simulator` to include a slow
# cross-band adaptation state `adapt`, while evaluating TVB `Sinusoid` and `monitors.EEG.from_region_gain.gain`),
# we apply a dipolar `Fpz–CPz` 6 Hz `Sinusoid` drive across 3 stimulation strengths
# (`sham = 0.0`, `weak = 0.0005`, `strong = 0.0012`) to a 6-node fronto-parietal circuit
# (3 frontal theta hubs + 3 posterior alpha hubs). Post-stimulation EEG is average-referenced
# (matching `monitors.EEG.sample`, with `obsnoise=None`) over a `4000 ms` window and scored with
# `nperseg = 1000, noverlap = 500` (7 overlapping segments at `1 Hz` bin spacing).

# %%
n_nodes = 6
f_nodes = np.array([5.8, 6.0, 6.2, 9.7, 10.0, 10.3])
omega_n = 2.0 * np.pi * f_nodes * 1e-3
a_nodes = np.array([0.0028, 0.0028, 0.0028, 0.012, 0.012, 0.012])
dip = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
w_fp = np.array([
    [0.0, 0.4, 0.4, 0.0, 0.0, 0.0],
    [0.4, 0.0, 0.4, 0.0, 0.0, 0.0],
    [0.4, 0.4, 0.0, 0.0, 0.0, 0.0],
    [-0.15, -0.15, -0.15, 0.0, 0.4, 0.4],
    [-0.15, -0.15, -0.15, 0.4, 0.0, 0.4],
    [-0.15, -0.15, -0.15, 0.4, 0.4, 0.0],
]) * 0.005
leadfield = np.array([
    [0.8, 0.9, 0.8, 0.1, 0.1, 0.1],
    [0.5, 0.5, 0.5, 0.3, 0.3, 0.3],
    [0.1, 0.1, 0.1, 0.8, 0.9, 0.8],
    [0.4, 0.6, 0.4, 0.4, 0.6, 0.4],
])
eeg_mon = monitors.EEG.from_region_gain(leadfield, period=1.0)
t_sim = np.arange(0.0, 10000.0, 1.0)
stim_on, stim_off = 2000, 6000


def run_frontoparietal_condition(amp_tacs: float, n_trials: int = 8, seed0: int = 100):
    # Note: TVB Sinusoid frequency is in kHz (0.006 kHz == 6 Hz in ms time units)
    tacs_eq = Sinusoid(parameters={"amp": float(amp_tacs), "frequency": 0.006})
    drive_wave = tacs_eq.evaluate(t_sim)
    psds, bp_t, bp_a = [], [], []
    freqs_out = None
    for ti in range(n_trials):
        rr = np.random.default_rng(seed0 + ti)
        xn = np.sqrt(a_nodes) * np.cos(rr.uniform(0.0, 2.0 * np.pi, n_nodes))
        yn = np.sqrt(a_nodes) * np.sin(rr.uniform(0.0, 2.0 * np.pi, n_nodes))
        adapt = 0.0
        tr_x = np.zeros((len(t_sim), n_nodes))
        dt_fp = 1.0
        for k in range(len(t_sim)):
            r2 = xn * xn + yn * yn
            f_excess = max(float(np.mean(r2[:3])) - 0.0075, 0.0)
            adapt = adapt + dt_fp * (-adapt / 4000.0 + 0.08 * f_excess)
            a_eff = a_nodes.copy()
            a_eff[3:] = a_nodes[3:] - 0.0065 * np.tanh(1.2 * adapt)
            dx = (a_eff - r2) * xn - omega_n * yn + w_fp @ xn
            dy = (a_eff - r2) * yn + omega_n * xn + w_fp @ yn
            if stim_on <= k < stim_off:
                dx = dx + dip * drive_wave[k]
            xn = xn + dt_fp * dx + 0.0008 * rr.standard_normal(n_nodes)
            yn = yn + dt_fp * dy + 0.0008 * rr.standard_normal(n_nodes)
            tr_x[k] = xn
        eeg_post = tr_x[stim_off : stim_off + 4000] @ eeg_mon.gain.T
        eeg_post = eeg_post - eeg_post.mean(axis=1, keepdims=True)  # average ref matching monitors.EEG
        fr, psd_ch = compute_welch_psd(eeg_post, fs=1000.0, nperseg=1000, noverlap=500, axis=0)
        psd_m = psd_ch.mean(axis=1)
        bp = compute_bandpower(fr, psd_m, {"theta": (4.0, 8.0), "alpha": (8.0, 13.0)}, relative=False)
        freqs_out = fr
        psds.append(psd_m)
        bp_t.append(float(bp["theta"]))
        bp_a.append(float(bp["alpha"]))
    return freqs_out, np.mean(psds, axis=0), float(np.mean(bp_t)), float(np.mean(bp_a))


cond_labels = ["Sham\n(0.0)", "Weak\n(0.0005)", "Strong\n(0.0012)"]
cond_amps = [0.0, 0.0005, 0.0012]
sim_res = [run_frontoparietal_condition(a_v) for a_v in cond_amps]
t0_b, a0_b = sim_res[0][2], sim_res[0][3]
post_theta_pct = np.array([100.0 * (r[2] / t0_b - 1.0) for r in sim_res])
post_alpha_pct = np.array([100.0 * (r[3] / a0_b - 1.0) for r in sim_res])
for lbl, tp, ap in zip(["sham", "weak", "strong"], post_theta_pct, post_alpha_pct):
    print(f"TVB post-tACS {lbl:6s}: theta Δ = {tp:+.1f}% | alpha Δ = {ap:+.1f}%")

fig_tvb = ka.plot_tvb_tacs_limits(
    freqs_hz,
    amps,
    plv_map,
    0.0005,
    0.0012,
    relax_a,
    relax_tau_ms,
    cond_labels,
    post_theta_pct,
    post_alpha_pct,
    sim_res[0][0],
    sim_res[0][1],
    sim_res[1][1],
    sim_res[2][1],
)
plt.show()
