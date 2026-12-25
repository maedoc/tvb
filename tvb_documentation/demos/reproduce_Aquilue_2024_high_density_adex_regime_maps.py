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
# # Reproducing Aquilué-Llorens, Goldman & Destexhe (2024): High-Density AdEx State Maps
#
# **Paper**: Aquilué-Llorens, D., Goldman, J. S., & Destexhe, A. (2024).
# *High-Density Exploration of Activity States in a Multi-Area Brain Model.*
# **Neuroinformatics**, 22(1), 75–87.
# DOI: [10.1007/s12021-023-09647-1](https://doi.org/10.1007/s12021-023-09647-1) (CC-BY 4.0).
# **Companion Repository**: [davidaquilue/TVBAdEx_ParSweep](https://github.com/davidaquilue/TVBAdEx_ParSweep).
#
# ## Governing Equations & Key Parameters (`models.ZerlautAdaptationSecondOrder`)
# Each region tracks excitatory/inhibitory firing rates $(\nu_e, \nu_i)$, rate covariances $(C_{ee}, C_{ei}, C_{ii})$,
# spike-frequency adaptation $(W_e, W_i)$, and Ornstein–Uhlenbeck noise:
#
# $$T\dot{\nu}_\mu = (\mathcal{F}_\mu - \nu_\mu) + \frac{1}{2}c_{\lambda\eta}\frac{\partial^2\mathcal{F}_\mu}{\partial\nu_\lambda\partial\nu_\eta}, \qquad
# \dot{W}_e = -\frac{W_e}{\tau_{w,e}} + b_e \nu_e$$
#
# Fixed baseline parameters: $E_{L,e} = -63\;\text{mV}$, $E_{L,i} = -65\;\text{mV}$, $T = 20\;\text{ms}$,
# $\tau_{w,e} = 500\;\text{ms}$, $K_{\text{ext},e} = 400$, $\tau_{\text{OU}} = 5\;\text{ms}$.
# In the $(\nu_{\text{ext}}, b_e)$ slice, `external_input_ex_ex` and `external_input_in_ex` are swept **together**
# via TVB's coupled sweep-axis API (`params={("model.external_input_ex_ex", "model.external_input_in_ex"): nu_vals, ...}`).
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Aquilué-Llorens et al. (2024) | This TVB Demo |
# |---|---|---|
# | Compute backend | JUSUF HPC cluster (MPI + Python) | **Single RTX 4090 via TVB Vulkan (`device="vulkan:0"`)** |
# | Model | TVB-AdEx 2nd-order (`Zerlaut`) | Native `models.ZerlautAdaptationSecondOrder` |
# | Baseline / duration | `E_L = -64 mV`, `dt = 0.1 ms`, `sim_len = 5.0 s`, `burn_in = 2.0 s` | `E_L,e = -63 / E_L,i = -65 mV`, grid `dt = 0.5 ms` (`sim_len = 2.5 s`, `burn_in = 0.5 s`); traces `dt = 0.2 ms` |
# | Swept grids | 5D hypercube (`S, b_e, T, E_L,e, E_L,i`) | Two **32×32 = 1,024-point** 2D slices: `(b_e, G)` at `ν_ext = 0.55 Hz`, `G ∈ [0, 0.80]` and coupled `(ν_ext, b_e)` |
# | PFP detection | `max(ν_e) > 175 Hz` across any node/time | Exact same `max(ν_e) >= 175 Hz` online feature (`features=("mean", "std", "max")`) |
# | Colorbar scale | `Mean SD ν_e ∈ [0, 4] Hz` (Fig. 3) | Matched `vmin = 0, vmax = 4.0 Hz` |
# | Reference figure | Neuroinformatics Fig. 3 (CC-BY 4.0) | Paired comparison with `Aquilue_2024_ref_fig.jpg` (axes differ from Fig. 3) |

# %% [markdown]
# ## 1. Connectome Loading & Inspection
#
# We load TVB's 68-region human connectome (`connectivity_68.zip`), symmetrize and zero the diagonal, and normalize weights by the maximum row sum (matching our `ZerlautAdaptationSecondOrder` coupling scale `G ∈ [0, 0.80]`).

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import notebook as nb
from paper_reproductions import aquilue2024 as a24

conn = Connectivity.from_file("connectivity_68.zip")
conn.weights = 0.5 * (conn.weights + conn.weights.T)
np.fill_diagonal(conn.weights, 0.0)
conn.weights /= float(conn.weights.sum(axis=1).max())
conn.speed = np.array([4.0])
conn.configure()
print(
    f"Loaded connectivity_68.zip: N={conn.number_of_regions} regions | "
    f"row-sum range=[{conn.weights.sum(axis=1).min():.3f}, {conn.weights.sum(axis=1).max():.3f}] | "
    f"speed={conn.speed[0]} m/s"
)

# %% [markdown]
# ## 2. Explicit TVB `ZerlautAdaptationSecondOrder` Simulator Construction
#
# We explicitly configure the 2nd-order AdEx mean-field model (`E_L,e = -63 mV`, `E_L,i = -65 mV`, `T = 20 ms`, `τ_w,e = 500 ms`, `K_ext,e = 400`, `τ_OU = 5 ms`) with `HeunStochastic` integration (`dt = 0.5 ms`, additive noise only on the OU state variable index 7) and a `TemporalAverage` monitor (`period = 5.0 ms`).

# %%
zm = models.ZerlautAdaptationSecondOrder(
    E_L_e=np.array([-63.0]),
    E_L_i=np.array([-65.0]),
    a_e=np.array([0.0]),
    b_e=np.array([0.0]),
    a_i=np.array([0.0]),
    b_i=np.array([0.0]),
    tau_w_e=np.array([500.0]),
    tau_w_i=np.array([1.0]),
    T=np.array([20.0]),
    external_input_ex_ex=np.array([0.315e-3]),
    external_input_ex_in=np.array([0.0]),
    external_input_in_ex=np.array([0.315e-3]),
    external_input_in_in=np.array([0.0]),
    K_ext_e=np.array([400]),
    K_ext_i=np.array([0]),
    weight_noise=np.array([1e-4]),
    tau_OU=np.array([5.0]),
)
nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
base_sim = simulator.Simulator(
    model=zm,
    connectivity=conn,
    coupling=coupling.Scaling(a=np.array([0.004])),
    integrator=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=nsig)),
    monitors=(monitors.TemporalAverage(period=5.0),),
).configure()
x0 = np.zeros((8, conn.number_of_regions, 1), dtype=np.float32)
print(
    f"Configured {type(zm).__name__}: dt={base_sim.integrator.dt} ms, "
    f"E_L_e={zm.E_L_e[0]} mV, E_L_i={zm.E_L_i[0]} mV, x0.shape={x0.shape}"
)

# %% [markdown]
# ## 3. High-Density RTX 4090 Vulkan Regime-Map Sweeps (`nb.sweep`)
#
# Both `32 × 32 = 1,024`-point grids are executed via `nb.sweep(..., grid=True, device="vulkan:0", features=("mean", "std", "max"), retain_traces=False)`. Including the online `"max"` feature implements Aquilué-Llorens et al. (2024)'s exact paroxysmal fixed-point criterion (`max(ν_e) >= 175 Hz` across any node and time bin). Both sweeps share a warmed-up GPU context so their wall times reflect steady-state throughput.

# %%
grids = a24.run_high_density_vulkan_grids(
    sim=base_sim, x0=x0, n_axis=32, sim_len_ms=2_500.0, burn_in_ms=500.0, device="vulkan:0"
)
for key, label in [("bg", "(b_e, G)"), ("nb", "(ν_ext, b_e)")]:
    info = grids[key]
    counts = {a24.REGIME_NAMES[i]: int((info["regime"] == i).sum()) for i in range(4)}
    print(
        f"Grid {label}: {grids['n_points_each']} pts on {grids['device_used']} in {info['elapsed_s']:.2f} s "
        f"({grids['n_points_each'] / info['elapsed_s']:.1f} pts/s) | "
        f"max ν_e range=[{info['max'].min():.1f}, {info['max'].max():.1f}] Hz | regimes={counts}"
    )

# %% [markdown]
# ## 4. Representative Regime Traces & Fair Median Vulkan vs. `cpu-openmp` Benchmark
#
# We simulate four representative trajectories at finer temporal resolution (`dt = 0.2 ms`, `3.0 s` with `0.6 s` burn-in) and run a fair **3-repeat median** benchmark (`500 ms` per run, warmed up identically on both `vulkan:0` and `cpu-openmp`) across `N = 16, 64, 256, 1024` grid points.

# %%
traces = a24.run_representative_traces()
for name, tr in traces.items():
    print(
        f"  Trace {name:20s}: E mean={tr['E'].mean():5.2f} Hz, std={tr['E'].std(axis=0).mean():4.2f} Hz, "
        f"max={tr['E'].max():5.1f} Hz | PFP nodes={tr['n_pfp_nodes']}/68"
    )

bench = a24.run_vulkan_vs_cpu_benchmark(n_repeats=3, slen_ms=500.0)
for n, vk, cp, sp in zip(bench["sizes"], bench["vk_s"], bench["cpu_s"], bench["speedup"]):
    print(
        f"  N={n:4d} pts | Vulkan={vk:5.2f} s ({n/vk:6.1f} pts/s) | "
        f"cpu-openmp={cp:5.2f} s ({n/cp:5.1f} pts/s) | speedup={sp:.2f}×"
    )

fig1 = a24.plot_high_density_maps(grids, traces, bench)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 3 of Aquilué-Llorens, Goldman & Destexhe (2024)
# (Neuroinformatics, CC-BY 4.0) directly above our high-density RTX 4090 Vulkan `(b_e, G)` and
# coupled $(\nu_{\text{ext}}, b_e)$ state maps using the matched `[0, 4] Hz` `Mean SD ν_e` colorbar scale.
# Note that the published Fig. 3 plots different slice axes (`S` and `b_e` across `T`, `E_L,e`, `E_L,i`), so the comparison is qualitative across regime structure.

# %%
_ref = pathlib.Path("figures/Aquilue_2024_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Aquilue_2024_ref_fig.jpg")
fig_cmp = a24.plot_paired_comparison(_ref, grids)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Single-GPU high-density exploration**: `nb.sweep(..., grid=True, device="vulkan:0", features=("mean", "std", "max"))` evaluates **2,048** coupled 68-region `ZerlautAdaptationSecondOrder` simulations (`2.5 s` each, `dt = 0.5 ms`, `burn_in = 0.5 s`) on one RTX 4090 with exact online PFP detection (`max(ν_e) >= 175 Hz`).
# - **Resolved regime structure & PFP accuracy**: Calibrating the `AI (Wake)` vs. `Up-Down (SWS)` boundary (`cv >= 1.2` for `mean >= 0.6 Hz`) and matching Fig. 3's `[0, 4] Hz` colorbar scale cleanly separates low-drive sparse bursting, asynchronous wakefulness, and synchronized slow waves; the `Locked / High (PFP)` trace (`b_e = 0, G = 0.600, ν = 0.55 Hz`) plots the top-8 nodes by peak `ν_e` and explicitly reports how many nodes lock at `>= 175 Hz`.
# - **Fair median Vulkan vs. `cpu-openmp` scaling**: Using 3-repeat medians at `500 ms` with identical `warmup=True` and explicit `device="cpu-openmp"` eliminates dispatch jitter and yields clean, monotonic throughput scaling plotted on a log y-axis with speedup annotations above each bar pair.
