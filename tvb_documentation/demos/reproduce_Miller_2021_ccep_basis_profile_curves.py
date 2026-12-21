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
# # Reproducing Miller et al. (2021): CCEP Basis Profile Curves (BPCs)
#
# **Citation**: Miller, K. J., Müller, K.-R., & Hermes, D. (2021). *Basis profile curve
# identification to understand electrical stimulation effects in human brain networks.*
# **PLOS Computational Biology**, 17(9), e1008710.
# DOI: [10.1371/journal.pcbi.1008710](https://doi.org/10.1371/journal.pcbi.1008710)
# (Paper **CC-BY 4.0**; OpenNeuro [`ds003708`](https://openneuro.org/datasets/ds003708) **CC0 1.0**).
#
# ## Convergent Stimulation & Basis Profile Curves
# Holding a single intracranial recording site $j$ fixed while stimulating distributed cortical
# sites $i = 1 \dots M$ yields a convergent response matrix $V \in \mathbb{R}^{M \times T}$.
# Its low-rank SVD decomposition,
#
# $$V \approx \sum_{k=1}^{K} \sigma_k\, u_k\, v_k^\top,$$
#
# isolates canonical temporal waveform motifs (**Basis Profile Curves**, $v_k(t)$) whose shapes
# reflect distinct network routes (direct monosynaptic vs. delayed polysynaptic/echo pathways)
# converging onto the same local microcircuit.
#
# ## Paper vs. Demo Scope
# | Aspect | Miller et al. (2021) | This Demo |
# |---|---|---|
# | Empirical CCEP | `ds003708` `sub-01` full run (2.90 GB, 41 stim pairs × ~10 pulses) | **12 distinct stimulation sites** fetched via targeted HTTP-Range windows (**8.31 MB total**, 349× smaller) + `_electrodes.tsv` (6.8 KB) & `_events.tsv` (48 KB) |
# | BPC extraction | Iterative NMF-like BPC clustering (no sklearn needed) | Sign-aligned **SVD Basis Profile Curves** (`np.linalg.svd`) |
# | Mechanistic model | Conceptual pathway decomposition | TVB DK-68 **`JansenRit`** + sequential **`PulseTrain`** from MNI-mapped source nodes → single target **`monitors.iEEG.from_region_gain`** sensor |

# %% [markdown]
# ## 1. Fetch Multi-Site Convergent CCEP Windows (`ds003708`, `< 10 MB`)

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import PulseTrain
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator import coupling, integrators, models, monitors, simulator
from paper_reproductions import miller2021 as m21

ds = m21.load_miller2021_dataset(seed=42, synthetic=False)
emp_bpc = m21.compute_svd_bpcs(ds["ccep_matrix"], ds["times_ms"], n_components=3)

print(
    f"Synthetic fallback: {ds['is_synthetic']} | "
    f"Downloaded: {ds['bytes_downloaded'] / 1e6:.2f} MB (from 2.90 GB) | "
    f"Convergent matrix: {ds['ccep_matrix'].shape} → target {ds['target_name']}"
)
print(
    f"Empirical SVD variance explained (top 3 BPCs): "
    f"{np.round(100.0 * emp_bpc['var_explained'], 1)}% "
    f"(sum={100.0 * emp_bpc['var_explained'].sum():.1f}%)"
)

# %% [markdown]
# ## 2. TVB Convergent Multi-Source `PulseTrain` → Target `iEEG` Simulation
#
# We map each stimulated bipolar pair and the recording target (`LAD2`) from MNI152 space onto
# the nearest parcel of TVB's `connectivity_68.zip` (`DK-68`), then stimulate each source node
# sequentially while recording exclusively at the single target node through
# **`monitors.iEEG.from_region_gain`**.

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
src_nodes = m21.map_mni_to_dk68(ds["stim_mni"], conn.centres)
tgt_node = int(m21.map_mni_to_dk68(ds["target_mni"], conn.centres)[0])
unique_srcs = sorted({int(i) for i in src_nodes})
print(f"Target {ds['target_name']} → DK-68 node {tgt_node} ({labels[tgt_node]})")
print(f"Mapped {len(ds['stim_sites'])} stim pairs → {len(unique_srcs)} unique DK-68 sources")

gain_tgt = np.zeros((1, n_reg), dtype=np.float64)
gain_tgt[0, tgt_node] = 1.0
stim_ms = 300.0
sim_len_ms = 660.0


def _sim_tgt_trace(src_idx: int, amp: float) -> tuple:
    w = np.zeros(n_reg, dtype=np.float64)
    w[src_idx] = 1.0
    stimulus = StimuliRegion(
        temporal=PulseTrain(parameters={"T": 1000.0, "tau": 2.5, "amp": amp, "onset": stim_ms}),
        connectivity=conn,
        weight=w,
    )
    mdl = models.JansenRit(
        A=np.array([3.25]),
        B=np.array([22.0]),
        a=np.array([0.10]),
        b=np.array([0.05]),
        v0=np.array([6.0]),
        mu=np.array([0.22]),
        variables_of_interest=("y1", "y2"),
    )
    mon = monitors.iEEG.from_region_gain(gain=gain_tgt, period=2.0, variables_of_interest=[0, 1])
    sim = simulator.Simulator(
        model=mdl,
        connectivity=conn,
        coupling=coupling.SigmoidalJansenRit(a=np.array([15.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(mon,),
        stimulus=stimulus,
        initial_conditions=ic_zero.copy(),
        simulation_length=sim_len_ms,
    )
    sim.configure()
    t0 = float(sim.current_step) * dt
    (t_arr, data_arr), = sim.run()
    return (t_arr - t0) - stim_ms, data_arr[:, 0, 0, 0] - data_arr[:, 1, 0, 0]


def simulate_convergent_pulse(src_idx: int, base_trace: np.ndarray) -> tuple:
    """Stimulate one source DK-68 region and return baseline-subtracted iEEG response."""
    t_rel, tr = _sim_tgt_trace(src_idx, amp=2.5)
    return t_rel, tr - base_trace


# Augment with distributed left-hemisphere hubs to span 1-hop vs. 2-hop relay paths
sim_sources = list(unique_srcs)
for extra in ("l_precentral", "l_superiorfrontal", "l_lateraloccipital", "l_insula", "l_precuneus"):
    ei = next(i for i, l in enumerate(labels) if extra in l.lower())
    if ei not in sim_sources:
        sim_sources.append(ei)

sim_t_ms, base_trace = _sim_tgt_trace(sim_sources[0], amp=0.0)
sim_traces = []
for si in sim_sources:
    sim_t_ms, ev = simulate_convergent_pulse(si, base_trace)
    norm_s = max(float(np.std(ev[sim_t_ms >= 15.0])), 1e-9)
    sim_traces.append(ev / norm_s)

sim_mat = np.stack(sim_traces, axis=0)
sim_bpc = m21.compute_svd_bpcs(sim_mat, sim_t_ms, resp_window_ms=(15.0, 350.0), n_components=3)
print(
    f"Simulated convergent matrix: {sim_mat.shape} | "
    f"TVB SVD variance explained (top 3 BPCs): "
    f"{np.round(100.0 * sim_bpc['var_explained'], 1)}% "
    f"(sum={100.0 * sim_bpc['var_explained'].sum():.1f}%)"
)

# %% [markdown]
# ## 3. Empirical vs. TVB Basis Profile Curves

# %%
fig = m21.plot_miller2021_results(
    ds["ccep_matrix"],
    ds["times_ms"],
    emp_bpc,
    sim_bpc,
    ds["stim_sites"],
    ds["target_name"],
    is_synthetic=bool(ds["is_synthetic"]),
)
plt.show()
