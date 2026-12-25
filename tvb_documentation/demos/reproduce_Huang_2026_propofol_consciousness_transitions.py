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
# # Reproducing Huang et al. (2026): Propofol Consciousness Transitions & Dynamic Fluidity
#
# **Citation**: Huang, Z., Tarnal, V., Fotiadis, P., Vlisides, P. E., Janke, E. L., Puglia, M., McKinney, A. M.,
# Jang, H., Dai, R., Picton, P., Mashour, G. A., & Hudetz, A. G. (2026).
# *An open fMRI resource for studying human brain function and covert consciousness under anesthesia.*
# **Scientific Data**, 13, 127.
# DOI: [10.1038/s41597-025-06442-2](https://doi.org/10.1038/s41597-025-06442-2).
#
# **Licensing Note**: The companion *Scientific Data* paper carries a `CC-BY-NC-ND 4.0` license, whereas the
# OpenNeuro dataset [`ds006623`](https://openneuro.org/datasets/ds006623) is **CC0**. No manuscript figures are
# copied or embedded here — every empirical panel is plotted directly from the CC0 XCP-D Schaefer-156 derivatives
# (`sub-02`, `TR = 0.8 s`) and propofol effect-site concentration (`ESC.1D`) traces.
#
# ## Mathematical Formulation
# We model whole-brain resting dynamics with the excitatory–inhibitory reduced Wong–Wang mean-field model
# (`models.ReducedWongWangExcInh`) initialized at homeostatic E/I balance via analytical feedback inhibition control
# (`tvb.analyzers.fcd.balance_fic_analytical`):
#
# $$J_i^{\mathrm{propofol}}(\mathrm{ESC}) = J_i^{\mathrm{FIC}} \cdot \big(1 + k_{\mathrm{inh}} \cdot \mathrm{ESC}\big).$$
#
# Potentiating GABA$_A$ inhibition via `J_i` pushes the coupled cortical network away from its metastable
# wake working point, reorganizing static functional connectivity (`compute_fc`), shifting sliding-window
# functional connectivity dynamics (`compute_sw_fcd`), and altering FCD fluidity (`compute_fluidity`) and
# Kolmogorov–Smirnov divergence (`fcd_ks_distance`).
#
# ## Paper vs. Demo Scope
# | Aspect | Huang et al. (2026) | This Demo |
# |---|---|---|
# | Cohort | 26 healthy volunteers under propofol | Representative `sub-02` (`ds006623`, CC0) + cohort `LOR_ROR_Timing.csv` |
# | Parcellation | Multi-atlas XCP-D (Schaefer-156/256, etc.) | Empirical Schaefer-155 (1 `n/a` limbic parcel dropped); TVB DK-68 |
# | Repetition Time | 0.8 s (`pixdim[4]` verified in NIfTI header) | `TR = 0.8 s` (`monitors.Bold` / `bold_period = 800.0 ms`) |
# | Mechanistic Model | Empirical resource descriptor (Technical Validation: no-GSR GLM `>0.008 Hz` & ISD on 456 ROIs) | GSR FCD/fluidity analysis + single-seed TVB `ReducedWongWangExcInh` + `balance_fic_analytical` + `nb.sweep` over `J_i(ESC)` (illustrative extension) |

# %% [markdown]
# ## 1. Empirical Propofol Trajectory, FC, FCD & Fluidity (`ds006623`)
#
# We load `sub-02`'s XCP-D denoised Schaefer-156 time series (GSR + bandpass) for `rest1` (wake),
# `task2` (mental-imagery run `task-imagery`, induction split at `LOR`), `task3` (`task-imagery`, deep pre-`ROR` vs. post-`ROR` washout), and `rest2` (recovery),
# alongside `LOR_ROR_Timing.csv` and `sub-02_allrun_ESC.1D`.
# Both empirical and simulated SW-FCD use matched `window_size = 30` TRs (`24 s` at `TR = 0.8 s`, `window_step = 5` TRs = `4 s`).
# To avoid finite-sample `mean|FC|` / fluidity inflation from comparing `Deep` (`200` TRs) against longer runs (`770–1597` TRs),
# empirical `mean|FC|`, `FCD_med`, and `fluidity` are averaged across overlapping `200`-TR sliding windows (step `50` TRs).

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.complexity import compute_fluidity
from tvb.analyzers.fcd import balance_fic_analytical, compute_fc, compute_sw_fcd, fcd_ks_distance
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import huang2026 as h26

emp = h26.load_huang2026_data()
states = h26.summarize_empirical_states(emp, window_size=30, window_step=5)
esc_runs = emp["esc_runs"]
lor_esc = float(esc_runs["task2"][int(emp["lor_tr_task2"])])
ror_esc = float(esc_runs["task3"][int(emp["ror_tr_task3"] or 673)])
print(f"Source: {emp['source']} | TR = {emp['tr_s']} s | Dropped NaN parcels: {emp['dropped_parcels']}")
print(f"sub-02 hysteresis: LOR at TR={emp['lor_tr_task2']} (ESC={lor_esc:.2f} μg/mL) vs ROR at TR={emp['ror_tr_task3']} (ESC={ror_esc:.2f} μg/mL)")
for st in states:
    print(
        f"  {st['label']:18s} | ESC={st['esc_mean']:.2f} | T={st['n_tr']:4d} (w={st['n_match_windows']:2d}×{st['match_trs']}) | "
        f"mean|FC|={st['mean_abs_fc']:.3f} | FCD_med={st['fcd_med']:.3f} | fluidity={st['fluidity']:.4f}"
    )

fig_emp = h26.plot_empirical_propofol(emp, states)
plt.show()

# %% [markdown]
# ## 2. Visible TVB `ReducedWongWangExcInh` + FIC Propofol `ESC` Sweep
#
# Using `connectivity_68.zip` (zero-diagonal, max-normalized), we solve analytical feedback inhibition control
# (`balance_fic_analytical`) at global coupling `G = 0.8` and sweep `ctx.J_i` across 7 empirical propofol
# effect-site concentrations spanning `0.0 → 2.86 μg/mL` (`k_inh = 0.25`) via `nb.sweep` (`bold_period = 800.0 ms`, `nsig = 1e-4`, `seed = 42`).

# %%
conn = Connectivity.from_file("connectivity_68.zip")
conn.configure()
w = conn.weights.copy()
np.fill_diagonal(w, 0.0)
w = w / np.maximum(float(w.max()), 1e-12)
lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths, 0.0)
n_nodes = conn.number_of_regions

g_cpl = 0.8
ji_base = balance_fic_analytical(w, G=g_cpl)
rww = models.ReducedWongWangExcInh(G=np.array([g_cpl]), J_i=ji_base)
ctx_sn = Subnetwork(
    name="ctx",
    model=rww,
    scheme=integrators.EulerStochastic(
        dt=1.0,
        noise=integrators.noise.Additive(nsig=np.array([1e-4, 1e-4]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=100.0)],
)
ctx_sn.projections = [intra(ctx_sn, "S_e", "S_e", weights=w, lengths=lengths, cv=4.0, coupling=Linear(a=1.0))]
nets = NetworkSet(subnets=[ctx_sn]).configure()

esc_grid = np.array([0.0, 0.45, 0.95, 1.43, 1.90, 2.35, 2.86], dtype=np.float64)
k_inh = 0.25
ji_sweep = np.array([ji_base * (1.0 + k_inh * esc) for esc in esc_grid], dtype=np.float64)
sweep_res = nb.sweep(
    nets,
    simulation_length=200000.0,
    burn_in_ms=20000.0,
    monitor="bold",
    bold_period=800.0,
    seed=42,
    device="cpu",
    **{"ctx.J_i": ji_sweep},
)
bold_all = np.asarray(sweep_res.bold["ctx"], dtype=np.float64)
print(f"nb.sweep elapsed: {sweep_res.elapsed_seconds:.2f} s | BOLD shape: {bold_all.shape}")

# %% [markdown]
# ## 3. Simulated FC, FCD Fluidity & KS Divergence (Matched XCP-D Preprocessing)
#
# Simulated BOLD time series are linearly detrended, global-signal regressed, and bandpass-filtered (`[0.008, 0.1] Hz`, 2nd-order Butterworth,
# matching `xcp_d_with_GSR_bandpass_output`) prior to computing `FC`, `SW-FCD`, and `FCD fluidity` across matched `24 s`
# (`30`-TR) windows. Note that Huang et al. (2026) validate `ds006623` via **no-GSR** GLM (`>0.008 Hz`) and ISD (`456` ROIs),
# whereas this demo evaluates GSR FCD/fluidity (including `task-imagery` runs `task2`/`task3`, not pure rest). In the empirical single-subject trace (`sub-02`), `Deep (task3 steady)` is trimmed to the steady
# high-sedation window (`task3[:200]`, mean `ESC ≈ 2.42 μg/mL`, excluding the descending washout ramp `200..673`),
# and all other empirical states are window-matched to `200` TRs to eliminate finite-sample `mean|FC|` / fluidity bias.
# Matching XCP-D global-signal regression compresses both empirical and single-seed simulated FCD fluidity into a narrow range,
# while simulated `FCD_med` sits well below empirical values (exact values printed below).

# %%
iu = np.triu_indices(n_nodes, k=1)
mean_abs_fc = np.zeros(esc_grid.size, dtype=np.float64)
fcd_med = np.zeros(esc_grid.size, dtype=np.float64)
fluidity = np.zeros(esc_grid.size, dtype=np.float64)
fcd_ks = np.zeros(esc_grid.size, dtype=np.float64)
fc_wake, fc_deep, fcd_wake = None, None, None

for i, esc in enumerate(esc_grid):
    ts = h26.preprocess_bold_ts(bold_all[i, :, 0, :, 0], tr_s=h26.BOLD_TR_S)
    fc_i = compute_fc(ts)
    _, fcd_v = compute_sw_fcd(ts, window_size=30, window_step=5)
    if i == 0:
        fc_wake, fcd_wake = fc_i, fcd_v
    if i == esc_grid.size - 1:
        fc_deep = fc_i
    mean_abs_fc[i] = float(np.mean(np.abs(fc_i[iu])))
    fcd_med[i] = float(np.median(fcd_v))
    fluidity[i] = float(compute_fluidity(fcd_v))
    fcd_ks[i] = float(fcd_ks_distance(fcd_wake, fcd_v))
    print(
        f"  ESC={esc:.2f} μg/mL | mean|FC|={mean_abs_fc[i]:.3f} | "
        f"FCD_med={fcd_med[i]:.3f} | fluidity={fluidity[i]:.4f} | KS={fcd_ks[i]:.3f}"
    )

sim_metrics = {"mean_abs_fc": mean_abs_fc, "fcd_med": fcd_med, "fluidity": fluidity, "fcd_ks": fcd_ks}
fig_sim = h26.plot_tvb_propofol_sweep(esc_grid, sim_metrics, fc_wake, fc_deep, lor_esc, ror_esc)
plt.show()
