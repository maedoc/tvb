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
# # Reproducing van Blooijs et al. (2023): Developmental Maturation of Human Cortico-Cortical Conduction Speed
#
# **Citation**: van Blooijs, D., van den Boom, M. A., van der Aar, J. F., Huiskamp, G. M., Castegnaro, G.,
# Demuru, M., Zweiphenning, W. J. E. M., van Eijsden, P., Miller, K. J., Leijten, F. S. S., & Hermes, D. (2023).
# *Developmental trajectory of transmission speed in the human brain*.
# **Nature Neuroscience**, 26(4), 537–541.
# DOI: [10.1038/s41593-023-01272-0](https://doi.org/10.1038/s41593-023-01272-0) *(CC-BY 4.0)*.
#
# **Empirical Dataset**: OpenNeuro [`ds004080`](https://openneuro.org/datasets/ds004080) (**CC0 1.0**),
# precomputed derivative `derivatives/av_ccep/ccepData_V1.mat` (8.28 MB, 74 epilepsy surgery patients aged 4–51 years,
# clinical single-pulse electrical stimulation [SPES] CCEP N1 latencies).
#
# ## Mathematical & Biophysical Formulation
# Early cortico-cortical evoked potential (CCEP) N1 latency across an association pathway of tract length $L_{ij}$ (mm)
# reflects a fixed local synaptic integration delay $\tau_{\mathrm{syn}}$ plus axonal conduction delay:
#
# $$t_{N1}(i \to j) \approx \tau_{\mathrm{syn}} + \frac{L_{ij}}{v(\mathrm{age})}.$$
#
# In TVB's `JansenRit` cortical column model (`models.JansenRit`), the local postsynaptic potential difference
# $\mathrm{LFP}(t) = y_1(t) - y_2(t)$ generates an evoked biphasic N1/N2 waveform after a brief `PulseTrain` stimulus.
# Varying a single myelination parameter — `connectivity.speed` $v \in [1.5, 16.0]\ \mathrm{m/s}$ — reproduces the
# developmental halving of long-range N1 latency while keeping tract lengths and local synaptic dynamics fixed.
#
# **TVB Unit Conversion**: Time is in ms, tract lengths are in mm, and `speed` is in m/s ($\equiv$ mm/ms).
#
# ## Paper vs. Demo Scope
# | Aspect | van Blooijs et al. (2023) | This Demo |
# |---|---|---|
# | Cohort | 74 UMCU RESPect ECoG patients (4–51 yr) | All 74 subjects from `ds004080` `ccepData_V1.mat` (40,092 N1 pairs) |
# | Distance metric | Subject-specific DWI tract lengths (mm) | Illustrative fixed $L_{\mathrm{eff}} = 60\ \mathrm{mm}$, $\tau_{\mathrm{syn}} = 10\ \mathrm{ms}$ proxy (clipped at 5 ms floor → 12 m/s) for empirical speed proxy; TVB mapping aligns model $\tau_{\mathrm{syn}}$ to `10 ms` over `1.5–16.0 m/s` |
# | Model | Linear/quadratic latency-vs-distance fits | TVB `JansenRit` + `PulseTrain` + `TemporalAverage` LFP (`y1 - y2`) + `extract_ccep_n1_latency(..., polarity="neg")` |
# | Speed range | ~1.5–3 m/s (childhood) to ~3–6 m/s (adult) | Sweep `connectivity.speed` across 1.5–16.0 m/s |

# %% [markdown]
# ## 1. Empirical CCEP N1 Latency Maturation (`ds004080`)
#
# We fetch `ccepData_V1.mat` and `participants.tsv` from OpenNeuro S3 (cached under `data_utils.cache_dir("van_blooijs2023")`),
# extract all valid early N1 latencies (`9–100 ms`), and fit quadratic developmental trajectories.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import extract_ccep_n1_latency
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, simulator

from paper_reproductions import van_blooijs2023 as vb

emp = vb.load_ccep_maturation_data()
ages = np.asarray(emp["ages"], dtype=np.float64)
med_n1 = np.asarray(emp["median_n1_ms"], dtype=np.float64)
coeffs, x_grid, y_fit = vb.fit_quadratic_trajectory(ages, med_n1)
bins = vb.compute_age_bins(ages, med_n1)
speed_est = vb.estimate_effective_speed(med_n1, tract_mm=60.0, tau_syn_ms=10.0)
_, _, speed_fit = vb.fit_quadratic_trajectory(ages, speed_est, x_grid=x_grid)

r_age_lat = float(np.corrcoef(ages, med_n1)[0, 1])
print(f"Source: {emp['source']} | Subjects: {ages.size} | Total N1 pairs: {emp['total_n1_pairs']:,}")
print(f"corr(age, median N1 latency) = {r_age_lat:+.3f}")
for lbl, med, ns in zip(bins["labels"], bins["median"], bins["n_subj"]):
    print(f"  Age {lbl:5s} yr (n={ns:2d}): median N1 = {med:.2f} ms")

fig_emp = vb.plot_empirical_maturation(emp, bins, x_grid, y_fit, speed_est, speed_fit)
plt.show()

# %% [markdown]
# ## 2. Visible TVB `JansenRit` + `PulseTrain` Setup & Conduction Speed Sweep
#
# We construct a delayed 68-region cortical connectome (`connectivity_68.zip`, zero-diagonal row-normalized)
# with TVB's `JansenRit` mass model tuned to subcritical cortical PSP rates (`a = 0.15`, `b = 0.08 ms⁻¹`, `A = 3.25`, `B = 22.0`)
# yielding a damped biphasic N1/N2 waveform. A single 2 ms `PulseTrain` impulse is
# delivered to node 0 (`r_lateralorbitofrontal`), and we sweep `connectivity.speed` from `1.5` to `16.0 m/s`,
# extracting negative N1 trough latencies using `tvb.analyzers.extract_ccep_n1_latency(..., polarity="neg")`.

# %%
conn = Connectivity.from_file("connectivity_68.zip")
conn.configure()
w = conn.weights.copy()
np.fill_diagonal(w, 0.0)
conn.weights = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths, 0.0)
conn.tract_lengths = lengths

stim_idx = 0
stim_weights = np.zeros(conn.number_of_regions, dtype=np.float64)
stim_weights[stim_idx] = 1.0
eqn_t = PulseTrain(parameters={"T": 2000.0, "tau": 2.0, "amp": 1.5, "onset": 600.0})
stim = StimuliRegion(temporal=eqn_t, connectivity=conn, weight=stim_weights)

speeds = np.array([1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0], dtype=np.float64)
sim_med_n1 = np.zeros(speeds.size, dtype=np.float64)
sim_q25 = np.zeros(speeds.size, dtype=np.float64)
sim_q75 = np.zeros(speeds.size, dtype=np.float64)
waveforms = {}
# Pick a genuinely connected distant responder so Panel A displays a crisp N1/N2 waveform.
connected = np.flatnonzero((lengths[stim_idx] > 25.0) & (conn.weights[:, stim_idx] > 0.01))
probe_node = int(connected[np.argmax(lengths[stim_idx, connected])])
assert probe_node != stim_idx and lengths[stim_idx, probe_node] > 0.0
probe_label = str(conn.region_labels[probe_node])
probe_len_mm = float(lengths[stim_idx, probe_node])
print(f"Waveform probe node: {probe_node} ({probe_label}), tract length = {probe_len_mm:.1f} mm, w = {conn.weights[probe_node, stim_idx]:.4f}")
dist_lat_by_speed = {}

for i, spd in enumerate(speeds):
    conn.speed = np.array([spd])
    conn.configure()
    # Subcritical balanced Jansen-Rit (A*a=0.4875, B*b=1.76) yielding a damped biphasic N1/N2 CCEP.
    jr = models.JansenRit(
        mu=np.array([0.22]),
        a=np.array([0.15]),
        b=np.array([0.08]),
        A=np.array([3.25]),
        B=np.array([22.0]),
    )
    sim = simulator.Simulator(
        model=jr,
        connectivity=conn,
        coupling=coupling.SigmoidalJansenRit(a=np.array([10.0])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.TemporalAverage(period=1.0),),
        stimulus=stim,
        simulation_length=800.0,
    ).configure()
    (t_ms, data), = sim.run()
    lfp = data[:, 1, :, 0] - data[:, 2, :, 0]
    res = extract_ccep_n1_latency(
        t_ms,
        lfp,
        stim_ms=600.0,
        baseline_window_ms=(-100.0, -5.0),
        n1_window_ms=(9.0, 100.0),
        min_zscore=5.0,
        polarity="neg",
    )
    lat = res["latency_ms"]
    # Keep direct structurally connected targets (length > 0 mm) so indirect 2-hop relays do not appear at x = 0 mm.
    valid = np.isfinite(lat) & (np.arange(conn.number_of_regions) != stim_idx)
    direct = valid & (lengths[stim_idx] > 0.0)
    sim_med_n1[i] = float(np.nanmedian(lat[valid]))
    sim_q25[i] = float(np.nanpercentile(lat[valid], 25))
    sim_q75[i] = float(np.nanpercentile(lat[valid], 75))
    dist_lat_by_speed[float(spd)] = (lengths[stim_idx, direct], lat[direct])
    if spd in (1.5, 2.5, 4.0, 6.0, 10.0):
        base_m = (t_ms >= 500.0) & (t_ms <= 595.0)
        waveforms[float(spd)] = (t_ms - 600.0, lfp[:, probe_node] - lfp[base_m, probe_node].mean())
    r_dl = float(np.corrcoef(lengths[stim_idx, direct], lat[direct])[0, 1]) if int(direct.sum()) >= 3 else float("nan")
    print(f"speed={spd:.1f} m/s | n_resp={int(valid.sum()):2d} (direct={int(direct.sum()):2d}) | med_N1={sim_med_n1[i]:.2f} ms | r(dist,lat)={r_dl:.3f}")

# %% [markdown]
# ## 3. Empirical–Model Comparison & Effective Myelination Trajectory
#
# Mapping each subject's empirical median N1 latency onto the simulated `JansenRit` speed–latency curve
# yields a compact effective axonal velocity trajectory across ages 4–51 years, demonstrating how a single
# myelination parameter (`connectivity.speed`) accounts for the developmental halving of long-range CCEP delay.

# %%
d_slow, l_slow = dist_lat_by_speed[float(speeds[0])]
d_fast, l_fast = dist_lat_by_speed[float(speeds[-1])]
fig_cmp = vb.plot_tvb_ccep_comparison(
    speeds,
    sim_med_n1,
    sim_q25,
    sim_q75,
    waveforms,
    (d_slow, l_slow, d_fast, l_fast),
    ages,
    med_n1,
    probe_title=f"{probe_label} ({probe_len_mm:.1f} mm)",
)
plt.show()
