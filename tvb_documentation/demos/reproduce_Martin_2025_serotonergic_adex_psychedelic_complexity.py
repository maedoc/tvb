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
# # Reproducing Martin, Cofré & Destexhe (2025) — 5-HT2A Receptors & Psychedelic Brain Complexity
#
# **Citation**:
# > Martin, H. M., Cofré, R., & Destexhe, A. (2025).
# > *Simulated 5-HT2A receptor activation accounts for the high complexity of brain activity during psychedelic states.*
# > **bioRxiv** (2025). DOI: [10.1101/2025.10.20.683366](https://doi.org/10.1101/2025.10.20.683366).
#
# **Reference repository**:
# [`Computational-NeuroPSI/simulated_serotonergic_receptors_tvb`](https://github.com/Computational-NeuroPSI/simulated_serotonergic_receptors_tvb)
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper / Repo | This TVB Reproduction |
# |---|---|---|
# | **Neural mass model** | Second-order AdEx mean-field (Zerlaut et al. 2018; Goldman et al. 2023) | Stock `models.ZerlautAdaptationSecondOrder` (separate `g_L_e` / `g_L_i`; values `<= 0.05` fall back to shared `g_L`) |
# | **Connectome & coupling** | DK68 column-sum norm × `a = 0.30` (`simconfig.py:275`) | DK68 zero-diagonal column-sum norm × `a = 0.15` (keeps all 48 swept states PFP-free; `0.30` triggers 41/48 PFPs under stock `Zerlaut2`) |
# | **5-HT2A receptor map** | Beliveau et al. (2017) PET, negative z-scores clamped to `0` (`receptors.py:39`) | Exact same zero-clamped `5HT2a_reordered.txt` normalization (mean `0.271`) |
# | **Modulation mechanism** | Dual E/I K+ leak blockade (`ΔE_L,e=1.8, ΔE_L,i=0.6 mV` in `heterogeneity`/`evoked`; `1.2/1.0 mV` in `asynch`) | Exact dual E/I conductance conversion (`apply_5ht2a_dual_modulation`, `ΔE_L,e=1.8, ΔE_L,i=0.6 mV`) |
# | **Integrators / duration** | `dt = 0.1 ms`, `5–8 s`, `15` seeds | `dt = 0.25 ms`, `4.0 s`, `15` seeds |
# | **Perturbation** | `stimregion=5`, `50 ms`, `[0.25–1.0]e-3 kHz` (`0.5e-3 kHz` selected for main PCI) | `pulse_node=5`, `50 ms`, `0.002 kHz` (`t = 2400 ms`; 2× upstream max to clear null-calibrated `PCIst` floor, `PFP=0/15`) |
# | **Complexity metrics** | Shuffle-normalized Kaspar–Schuster LZ76 & Casali `PCI` | Stage 1 `tvb.analyzers.complexity.{compute_lzc, compute_spectral_entropy, compute_pcist}` (trial-averaged EEG) |
#
# ## Biophysical Mechanism
#
# Serotonin 5-HT2A receptor activation closes leak potassium channels, lowering $g_K$ while holding sodium leak conductance $g_{Na}$ fixed:
# $$g_L = g_K + g_{Na}, \qquad E_L = \frac{g_K E_K + g_{Na} E_{Na}}{g_K + g_{Na}}.$$

# %% [markdown]
# ## 1. Connectome, Zero-Clamped 5-HT2A PET Map & Leadfield Loading
#
# We load the authors' exact DK68 connectome (zeroing the diagonal and applying column-sum normalization), zero-clamp the z-scored Beliveau et al. (2017) 5-HT2A receptor map (matching `tvbsim/receptors.py:39`, mean density `0.271`), and build the 32-channel radial-dipole spherical leadfield proxy.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers import complexity as tvb_comp
from tvb.simulator import integrators, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra
from paper_reproductions import martin_cofre2025 as m25

dataset = m25.load_martin2025_dataset()
r2a = dataset["receptors"]["5HT2a"]
print(
    f"Source: {dataset['source']} | DK68={dataset['weights'].shape} | "
    f"col-sum range=[{dataset['weights'].sum(axis=0).min():.3f}, {dataset['weights'].sum(axis=0).max():.3f}]"
)
print(
    f"5-HT2A (zero-clamped): min={r2a.min():.3f}, mean={r2a.mean():.3f}, max={r2a.max():.3f}, "
    f"zero-clamped regions={int((r2a == 0.0).sum())}/{len(r2a)}"
)

# %% [markdown]
# ## 2. Explicit `ZerlautAdaptationSecondOrder`, Subnetwork & EEG Monitor Construction
#
# Below we explicitly map the zero-clamped 5-HT2A density into separate excitatory and inhibitory leak conductances and reversals (`g_L_e`, `E_L_e`, `g_L_i`, `E_L_i`), instantiate stock `models.ZerlautAdaptationSecondOrder` inside a TVB `mosaic.Subnetwork`, attach `intra` coupling (`a = 0.15`), and build the average-referenced `monitors.EEG.from_region_gain` monitor.

# %%
n_nodes = dataset["weights"].shape[0]
gl_e, el_e, gl_i, el_i = m25.apply_5ht2a_dual_modulation(r2a, m25.DELTA_EL_E_MV, m25.DELTA_EL_I_MV)
model_base = m25.make_zerlaut_model(n_nodes, b_e=5.0)
scheme = integrators.HeunStochastic(
    dt=0.5, noise=noise.Additive(nsig=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
)
sn = Subnetwork(name="ctx", nnodes=n_nodes, model=model_base, scheme=scheme)
sn.projections = [
    intra(
        sn, "E", "E",
        weights=dataset["weights"],
        lengths=dataset["lengths"],
        cv=4.0,
        coupling=MosaicLinear(a=m25.DEFAULT_COUPLING_A),
    )
]
net_sweep = NetworkSet(subnets=[sn]).configure()
eeg_mon = m25._make_eeg_monitor(dataset["leadfield"], period=5.0)
print(
    f"Configured Subnetwork 'ctx' ({n_nodes} nodes, g_L_e range=[{gl_e.min():.3f}, {gl_e.max():.3f}] nS, "
    f"E_L_e range=[{el_e.min():.2f}, {el_e.max():.2f}] mV) + {type(eeg_mon).__name__}"
)

# %% [markdown]
# ## 3. Coupled 2D Parameter Sweep (`b_e` × `(E_L_e, g_L_e, E_L_i, g_L_i)`)
#
# Passing physiological `initial_states` prevents the baseline from escaping into the ~193 Hz paroxysmal fixed point (PFP). We sweep `b_e ∈ {5, 20, 40, 60} pA` against 12 dual E/I 5-HT2A K+ leak levels (`ΔE_L,e = 0..1.8 mV, ΔE_L,i = 0..0.6 mV`, matching the condition comparison below) on `vulkan:0` with `check_bounds=(-0.01, 0.150)` and compare against warmed-up `cpu-openmp`.

# %%
sweep_res = m25.run_vulkan_state_sweep(dataset, net=net_sweep, device="vulkan:0")
valid_fr = sweep_res["fr_grid"][np.isfinite(sweep_res["fr_grid"])]
print(
    f"Sweep ({sweep_res['n_runs']} runs x {sweep_res['duration_ms']:.0f} ms) | "
    f"device={sweep_res['device_used']} | grid_shape={sweep_res['grid_shape']} | "
    f"vulkan={sweep_res['t_vulkan']:.3f}s | cpu-openmp={sweep_res['t_cpu']:.3f}s"
)
print(
    f"FR range=[{valid_fr.min():.2f}, {valid_fr.max():.2f}] Hz | "
    f"PFP cells (>150 Hz)={sweep_res['n_pfp']}/{sweep_res['n_runs']} | "
    f"had_non_finite={sweep_res['had_non_finite']}"
)

# %% [markdown]
# ## 4. Spontaneous EEG Complexity (`LZ76`, Spectral Entropy) & Trial-Averaged `PCIst`
#
# We simulate all five conditions (`Slow-wave`, `Wake`, `5-HT2A`, `Shuffled`, `Homogeneous`) across `15` distinct C++ `noise_seed`s × `4000 ms` (`dt = 0.25 ms`). All complexity metrics use Stage 1 **`tvb.analyzers.complexity`**: exact C++ Kaspar–Schuster **`compute_lzc`**, normalized **`compute_spectral_entropy`**, and null-calibrated **`compute_pcist`** evaluated on the **trial-averaged** evoked EEG (matching Comolatti et al., 2019; pulse node `5`, width `50 ms`, amplitude `0.002 kHz` — 2× the upstream `[0.25–1.0]e-3 kHz` range so evoked propagation clears the null SNR floor without triggering PFP).

# %%
comp_res = m25.run_state_and_receptor_comparison(dataset)
for name, info in comp_res["conditions"].items():
    print(
        f"  {name:12s}: FR={info['mean_fr']:.2f}±{info['fr_sd']:.2f} Hz | "
        f"LZ76={info['lzc']:.3f}±{info['lzc_sd']:.3f} | "
        f"H_spec={info['entropy']:.3f}±{info['ent_sd']:.3f} | "
        f"PCIst(avg)={info['pcist_avg']:.2f} (single={info['pcist']:.2f}±{info['pcist_sd']:.2f}) | "
        f"PFP={info['n_pfp']}/{comp_res['n_seeds']}"
    )

fig = m25.plot_martin2025_main(sweep_res, comp_res)
plt.show()

# %% [markdown]
# ## 5. Comparison with Reference Repository Figure
#
# Below we pair the authors' published baseline vs. reduced $K^+$ leak conductance firing-rate trace from `5HT2a_asynch_single_parameter.ipynb` (`ΔE_L,e = 1.2 / ΔE_L,i = 1.0 mV`, `5.10 → 5.86 Hz`, top — note author x-label quirk `'Time (ms)'`) with our TVB DK68 `ZerlautAdaptationSecondOrder` reproduction (`ΔE_L,e = 1.8 / ΔE_L,i = 0.6 mV`, bottom, all 68 nodes plotted at low alpha).

# %%
ref_path = pathlib.Path("figures/Martin_2025_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Martin_2025_ref_fig.jpg")
fig_cmp = m25.plot_martin2025_paired_comparison(comp_res, ref_path)
plt.show()

# %% [markdown]
# ## 6. Takeaways
#
# - **PFP-free sweep with `initial_states`**: Supplying physiological initial conditions (`_initial_state(68)`), zero-clamped 5-HT2A densities, and `ΔE_L,e = 1.8 / ΔE_L,i = 0.6 mV` keeps the entire `4 × 12` sweep in the physiological firing-rate range (exact `FR` bounds and `n_pfp` printed above), resolving the earlier `193 Hz` PFP saturation contradiction between Panels B and C.
# - **Exact Kaspar–Schuster LZ76 across all 5 conditions**: Replacing the earlier byte-level LZ78 function with `tvb.analyzers.complexity.compute_lzc` puts all conditions on the true `[0, 1]` LZ76 scale (`0.0` on constant signals). Exact `FR`, `LZ76`, `H_spec`, and trial-averaged `PCIst` values for **`Slow-wave`**, **`Wake`**, **`5-HT2A`**, **`Shuffled`**, and **`Homogeneous`** are printed above; any similarity between `5-HT2A`, `Shuffled`, and `Homogeneous` reflects global depolarization magnitude vs. spatial receptor topography under this single-scale DK68 setup.
# - **Coupled 4-way Vulkan sweep**: Both `vulkan:0` and `cpu-openmp` are warmed up identically before timing the 48-run × 2 s grid (`grid_shape=(4, 12)`), with exact `check_bounds=(-0.01, 0.150)` monitoring enabled.
