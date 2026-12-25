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
# # Reproducing Lemaréchal et al. (2022): F-TRACT Axonal Conduction Delays in TVB
#
# **Citation**: Lemaréchal, J.-D., Jedynak, M., Trebaul, L., et al. (F-TRACT Consortium, 2022).
# *A brain atlas of axonal and synaptic delays based on modelling of cortico-cortical evoked potentials.*
# **Brain**, 145(5), 1653–1667.
# DOI: [10.1093/brain/awab362](https://doi.org/10.1093/brain/awab362)
#
# > **License Notice**: The *Brain* manuscript carries a **CC-BY-NC 4.0** license; **no manuscript
# > figures are copied, embedded, or reproduced here**. All empirical data come exclusively from
# > the **CC-BY 4.0** Zenodo dataset [`7015415`](https://zenodo.org/records/7015415) (`f-tract_v2112.zip`).
#
# ## Homogeneous Velocity vs. Empirical F-TRACT Delays
# Standard whole-brain connectome models assign conduction delays via a single uniform velocity:
# $\tau_{ij}^{\mathrm{homo}} = L_{ij} / v_0$ (paper headline median $v_0 \approx 3.9\ \mathrm{m/s}$;
# this DK-68 Lausanne2008-33 subset has empirical adult median `v_ref = 4.1 m/s`, which we use for
# the benchmark simulation).
# F-TRACT directly measures heterogeneous inter-parcel axonal conduction delays $\tau_{ij}^{\mathrm{F\text{-}TRACT}}$
# across human SEEG single-pulse stimulations, which we inject into TVB by setting effective
# `tract_lengths` $L_{ij}^{\mathrm{eff}} = \tau_{ij}^{\mathrm{F\text{-}TRACT}} \cdot v_{\mathrm{ref}}$
# for the **43.7%** (`1,990 / 4,556`) of directed off-diagonal DK-68 pairs with valid empirical delays in `(0.5, 80.0)` ms (the
# remaining **56.3%** retain the baseline homogeneous DK-68 lengths).
#
# ## Paper vs. Demo Scope
# | Aspect | Lemaréchal et al. (2022) | This Demo |
# |---|---|---|
# | Delay atlas | Full multi-parcellation archive (`f-tract_v2112.zip`, 915 MB); main delay map on `Lausanne2008-60` (130 parcels) | **HTTP-Range extraction** of 7 `Lausanne2008-33` CSV matrices (`118.5 KB` compressed / `389.5 KB` extracted CSVs); `43.7%` off-diagonal pair coverage (`56.3%` homogeneous backfill) |
# | Age stratification | `<15 y` vs. `≥15 y` whole-brain delay distributions | Both `ages_0_15` and `ages_15_100` delay & velocity matrices compared (`<20 m/s` shown in histogram) |
# | Forward model | DCM-style single-edge CCEP fitting | Whole-brain TVB DK-68 **`JansenRit`** + **`PulseTrain`** + **`monitors.iEEG`** + `extract_ccep_n1_latency` (evaluated only on pairs with finite empirical F-TRACT peak latencies) |

# %% [markdown]
# ## 1. Fetch Compact F-TRACT `Lausanne2008-33` Matrices (`~119 KB` compressed / `~390 KB` CSVs via HTTP Range)

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import extract_ccep_n1_latency
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, simulator
from paper_reproductions import lemarechal2022 as l22

ds = l22.load_lemarechal2022_dataset(seed=42, synthetic=False)
stats = l22.summarize_ftract_atlas(ds)
print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"Downloaded: {ds['bytes_downloaded'] / 1e3:.1f} KB extracted CSVs (~118.5 KB compressed, from 915 MB ZIP) | "
    f"Valid DK-68 pairs: {int(stats['n_valid_pairs'])} ({stats['coverage_pct']:.1f}% coverage; {100.0 - stats['coverage_pct']:.1f}% homogeneous backfill)"
)
print(
    f"Adult (≥15 y): median delay={stats['adult_median_delay_ms']:.2f} ms "
    f"(frac >20 ms = {100*stats['adult_frac_gt20ms']:.1f}%), "
    f"median velocity={stats['adult_median_velocity_ms']:.2f} m/s, "
    f"insula median delay={stats['insula_median_delay_ms']:.2f} ms | "
    f"Child (<15 y): median delay={stats['child_median_delay_ms']:.2f} ms"
)

# %% [markdown]
# ## 2. Competing TVB Delay Models: Constant `v = 4.1 m/s` vs. Empirical F-TRACT Delays
#
# We simulate single-pulse CCEP propagation in TVB **`JansenRit`** across 4 representative
# left-hemisphere seed hubs (`l_insula`, `l_precentral`, `l_rostralmiddlefrontal`,
# `l_middletemporal`), recording cortical responses with **`monitors.iEEG.from_region_gain`**
# and extracting negative N1 trough latencies with **`tvb.analyzers.extract_ccep_n1_latency`**
# (`polarity="neg"`). Matching identical deterministic zero initial conditions across paired
# stimulated/baseline runs eliminates pre-stimulus relaxation artifacts. *Synaptic kernel caveat:*
# rather than default `JansenRit` (`a=0.10, b=0.05 ms^-1`, which creates a double negative trough
# with 45/75 ms oscillatory banding), this simulation uses a **damped working point**
# (`a=0.15, b=0.08 ms^-1`, `mu=0.22`) for a cleaner biphasic N1 latency, leaving a **~15–20 ms
# RMS mean positive offset** (`sqrt(21.54^2 - 15.38^2) ≈ 15.1 ms` F-TRACT; `sqrt(26.79^2 - 17.34^2)
# ≈ 20.4 ms` Homo) relative to empirical F-TRACT peak latencies (XML reports median peak `37.0 ms`
# minus axonal delay `10.2 ms` ≈ `26.8 ms` residual; Table 1 joint medians `35.0 − 9.5 = 25.5 ms`).
# We therefore report **mean-centered RMSE (`cRMSE`) and Pearson `r`** alongside raw RMSE to isolate
# the delay-matrix improvement.

# %%
v_ref = 4.1
dt = 0.5
base_conn = Connectivity.from_file("connectivity_68.zip")
base_conn.configure()
w_norm = base_conn.weights.copy()
np.fill_diagonal(w_norm, 0.0)
row_sums = w_norm.sum(axis=1, keepdims=True)
w_norm = np.divide(w_norm, row_sums, out=np.zeros_like(w_norm), where=row_sums > 0)
dk_labels = [str(l) for l in base_conn.region_labels]
n_reg = base_conn.number_of_regions
het_lengths = l22.build_heterogeneous_tract_lengths(base_conn.tract_lengths, ds["adult_delay_ms"], speed_ref=v_ref)

seed_names = ("l_insula", "l_precentral", "l_rostralmiddlefrontal", "l_middletemporal")
seed_indices = [next(i for i, l in enumerate(dk_labels) if nm in l.lower()) for nm in seed_names]
stim_ms = 300.0
sim_len_ms = 450.0
ieeg_gain = np.eye(n_reg, dtype=np.float64)


def _sim_ccep(lengths_mm: np.ndarray, seed_idx: int, amp: float) -> tuple:
    conn = Connectivity(
        weights=w_norm.copy(),
        tract_lengths=np.array(lengths_mm, copy=True),
        centres=np.array(base_conn.centres, copy=True),
        region_labels=np.array(base_conn.region_labels, copy=True),
        speed=np.array([v_ref]),
    )
    conn.configure()
    conn.set_idelays(dt)
    ic_zero = np.zeros((conn.horizon, 6, n_reg, 1), dtype=np.float64)
    w = np.zeros(n_reg, dtype=np.float64)
    w[seed_idx] = 1.0
    stimulus = StimuliRegion(
        temporal=PulseTrain(parameters={"T": 1000.0, "tau": 2.5, "amp": amp, "onset": stim_ms}),
        connectivity=conn,
        weight=w,
    )
    # Subcritical damped Jansen-Rit working point for crisp biphasic N1 latency (no 45/75 ms oscillatory banding).
    mdl = models.JansenRit(
        A=np.array([3.25]),
        B=np.array([22.0]),
        a=np.array([0.15]),
        b=np.array([0.08]),
        v0=np.array([6.0]),
        mu=np.array([0.22]),
        variables_of_interest=("y1", "y2"),
    )
    mon = monitors.iEEG.from_region_gain(gain=ieeg_gain, period=1.0, variables_of_interest=[0, 1])
    sim = simulator.Simulator(
        model=mdl,
        connectivity=conn,
        coupling=coupling.SigmoidalJansenRit(a=np.array([10.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon,),
        stimulus=stimulus,
        initial_conditions=ic_zero,
        simulation_length=sim_len_ms,
    )
    sim.configure()
    t0 = float(sim.current_step) * dt
    (t_arr, data_arr), = sim.run()
    return t_arr - t0, data_arr[:, 0, :, 0] - data_arr[:, 1, :, 0]


def run_ccep_latencies(lengths_mm: np.ndarray, seed_idx: int) -> np.ndarray:
    """Pulse one cortical hub (baseline-subtracted) and return simulated N1 latencies."""
    t_arr, y_stim = _sim_ccep(lengths_mm, seed_idx, amp=2.5)
    _, y_base = _sim_ccep(lengths_mm, seed_idx, amp=0.0)
    evoked = y_stim - y_base
    rng = np.random.default_rng(42)
    floor = max(float(np.std(evoked)) * 1e-4, 1e-9)
    res = extract_ccep_n1_latency(
        t_arr,
        evoked + floor * rng.standard_normal(evoked.shape),
        stim_ms=stim_ms,
        baseline_window_ms=(-80.0, -5.0),
        n1_window_ms=(9.0, 95.0),
        min_zscore=3.0,
        polarity="neg",
    )
    return res["latency_ms"]


lat_homo_list, lat_het_list, emp_list = [], [], []
for si in seed_indices:
    lat_homo_list.append(run_ccep_latencies(base_conn.tract_lengths, si))
    lat_het_list.append(run_ccep_latencies(het_lengths, si))
    emp_list.append(np.asarray(ds["adult_peak_ms"][si], dtype=np.float64))

lat_homo = np.concatenate(lat_homo_list)
lat_het = np.concatenate(lat_het_list)
emp_peak = np.concatenate(emp_list)
ok = np.isfinite(emp_peak) & np.isfinite(lat_homo) & np.isfinite(lat_het)
if np.any(ok):
    rmse_h = float(np.sqrt(np.mean((lat_homo[ok] - emp_peak[ok]) ** 2)))
    rmse_f = float(np.sqrt(np.mean((lat_het[ok] - emp_peak[ok]) ** 2)))
    crmse_h = float(np.sqrt(np.mean(((lat_homo[ok] - np.mean(lat_homo[ok] - emp_peak[ok])) - emp_peak[ok]) ** 2)))
    crmse_f = float(np.sqrt(np.mean(((lat_het[ok] - np.mean(lat_het[ok] - emp_peak[ok])) - emp_peak[ok]) ** 2)))
    r_h = float(np.corrcoef(emp_peak[ok], lat_homo[ok])[0, 1])
    r_f = float(np.corrcoef(emp_peak[ok], lat_het[ok])[0, 1])
    print(
        f"Matched N1 pairs={int(ok.sum())} (finite empirical F-TRACT peaks only) | "
        f"Homo (v=4.1): raw={rmse_h:.2f} ms, cRMSE={crmse_h:.2f} ms, r={r_h:+.3f} | "
        f"F-TRACT: raw={rmse_f:.2f} ms, cRMSE={crmse_f:.2f} ms, r={r_f:+.3f}"
    )
else:
    print("No overlapping responder pairs passed N1 z-threshold.")

# %% [markdown]
# ## 3. Atlas Distributions & Simulated N1 Latency Benchmark

# %%
fig = l22.plot_lemarechal2022_results(
    ds, stats, lat_homo, lat_het, emp_peak, is_synthetic=bool(ds["is_synthetic"])
)
plt.show()
