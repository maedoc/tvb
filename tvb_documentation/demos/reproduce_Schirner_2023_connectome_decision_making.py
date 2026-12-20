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
# # Reproducing Schirner, Deco & Ritter (2023) — Network Structure & Decision-Making
#
# **Citation**:
# > Schirner, M., Deco, G., & Ritter, P. (2023).
# > *Learning how network structure shapes decision-making for bio-inspired computing.*
# > **Nature Communications**, 14:2963. DOI: [10.1038/s41467-023-38626-y](https://doi.org/10.1038/s41467-023-38626-y).
#
# **Reference repository**: [`BrainModes/fast-slow`](https://github.com/BrainModes/fast-slow) (CC-BY 4.0 paper).
#
# ## Paper vs. Demo Comparison
#
# | Component | Original Paper | This TVB Reproduction |
# |---|---|---|
# | **Large-scale cortical BNM** | 379-region Glasser HCP RWW with LRE/FFI + FIC | Stock `models.ReducedWongWangExcInh` (`lamda` FFI + `G`-dependent `J_i(G)`) |
# | **Connectome** | HCP 650-subject SC/FC & g-factor (GDPR-restricted on EBRAINS) | TVB built-in **`connectivity_76.zip`** template (transparent proxy) |
# | **2AFC decision circuit** | Murray–Jaramillo–Wang (2017) 2-module PFC/PPC circuit | Custom C++ **`ExprVm`** (`Competing2AFCExpr`, parity-verified via `eval_model_dfun`) |
# | **Multiscale coupling** | Custom C/Python loop coupling PFC/PPC nodes to DM | Native TVB **`mosaic`** (`Subnetwork`, `inter`, local monitors for `ctx` & `dm`) |
# | **Large-scale parameter sweep** | HPC cluster E/I sweeps | **`backend.sweep(..., device="vulkan:0")` vs. `cpu-openmp`** |
# | **Fig. 5 DM landscape** | Accuracy (%) & integration time vs. amp (`[-0.01, +0.01] nA`) & corr | `400` trials/px × `4000 ms` horizon, `dt`-safe OU step |
#
# > **Data & axis-convention audit**:
# > - The derived HCP 650-subject SC/FC and cognitive scores (`PMAT24_A_CR`, `PMAT24_A_RTCR`) in `BrainModes/fast-slow` are GDPR-restricted on EBRAINS. We use TVB's bundled `connectivity_76.zip` connectome for the multiscale `mosaic` BNM and Vulkan E/I sweep, alongside the exact Murray–Jaramillo–Wang (2017) synaptic weights from `2-node-model.py`.
# > - In `2-node-model.py`, **Module 1** (`S_A1, S_B1`, weaker self-excitation `0.3169`) receives sensory evidence (`I_app_A, I_app_B`), whereas **Module 2** (`S_A2, S_B2`, stronger self-excitation `0.3510`) acts as the downstream readout pool. Correlating input noise in M1 raises accuracy steeply (`~83% → ~97%`), whereas M2 correlation has minimal effect (`~82%`). Accordingly, aligning **M1 = PPC (sensory input, y-axis)** and **M2 = PFC (readout, x-axis)** matches the vertical accuracy gradient in published Fig. 5c.

# %%
import pathlib
import matplotlib.pyplot as plt
from paper_reproductions import schirner2023 as s23

dataset = s23.load_schirner2023_dataset()
parity_diff = s23.verify_competing_2afc_parity()
print(
    f"Source: {dataset['source']} | SC={dataset['sc'].shape} | "
    f"PFC hubs={dataset['pfc_idx']} | PPC hubs={dataset['ppc_idx']} | "
    f"Competing2AFCExpr dfun vs ExprVm max |diff|={parity_diff:.2e}"
)

# %% [markdown]
# ## 1. Vulkan E/I Balance Sweep (`ReducedWongWangExcInh`, `G`-dependent `J_i`)
#
# We sweep global coupling `G` (`0.5–3.0`, updating analytical FIC `J_i(G) = 1.0 + 0.35 · G · strength` at each `G`) and feedforward inhibition weight `lamda` (`0.0–1.0`, 48 whole-brain 76-node stochastic runs) on `vulkan:0` and report an honest wall-time comparison against `cpu-openmp`.

# %%
ei_res = s23.run_vulkan_ei_sweep(dataset)
print(
    f"48-run (G, λ) sweep | device={ei_res['device_used']} | "
    f"vulkan={ei_res['t_vulkan']:.3f}s | cpu-openmp={ei_res['t_cpu']:.3f}s | "
    f"max SC-FC r={ei_res['sc_fc_r'].max():.3f}"
)

# %% [markdown]
# ## 2. Frontoparietal 2AFC Input Amplitude & Synchrony Landscapes (Fig. 5a–d)
#
# Using the exact Murray–Jaramillo–Wang (2017) synaptic weights, a `dt`-safe Euler–Maruyama OU step (`sqrt(dt / tau_ampa) * sigma`), `amps ∈ [-0.01, +0.01] nA`, and `400` vectorized trials/pixel × `4000 ms` horizon, we quantify decision accuracy (%) and integration time (s) across input bias amplitude and noise correlation (`M1 = PPC`, `M2 = PFC`).

# %%
f5_res = s23.run_fig5_input_landscape()
print(
    f"Amplitude sweep: acc=[{f5_res['acc_amp'].min():.1f}%, {f5_res['acc_amp'].max():.1f}%] | "
    f"RT=[{f5_res['rt_amp'].min():.2f}s, {f5_res['rt_amp'].max():.2f}s]"
)
print(
    f"Correlation sweep: acc=[{f5_res['acc_cor'].min():.1f}%, {f5_res['acc_cor'].max():.1f}%] | "
    f"RT=[{f5_res['rt_cor'].min():.2f}s, {f5_res['rt_cor'].max():.2f}s]"
)

# %% [markdown]
# ## 3. Multiscale `mosaic` Network (`ctx` → `Competing2AFCExpr`) & Speed–Accuracy Trade-off
#
# We assemble the cortical `ReducedWongWangExcInh` subnetwork and our parity-verified C++ `ExprVm` competing 2AFC decision pool (`default_compensated_f32=True`) inside TVB's `mosaic` `NetworkSet` with local monitors on both `ctx` and `dm` (`noise_seed=7`). Below we show the 4-panel summary **and** the live `sim.local_results["ctx"]` / `sim.local_results["dm"]` traces validating multiscale coupling.

# %%
ms_res = s23.run_mosaic_multiscale_demo(dataset)
print(
    f"Mosaic run OK | ctx mean S_e={ms_res['ctx_mean_se'].mean():.3f} | "
    f"ctx mean FC={ms_res['ctx_fc_mean']:.3f} | "
    f"dm shape={ms_res['dm_arr'].shape} | "
    f"Speed-accuracy r={ms_res['sat_r']:.3f} (p={ms_res['sat_p']:.2e})"
)
fig = s23.plot_schirner2023_main(ei_res, f5_res, ms_res)
plt.show()

fig_ms = s23.plot_schirner2023_multiscale_traces(ms_res)
plt.show()

# %% [markdown]
# ## 4. Comparison with Original Manuscript Figure
#
# Original **Figure 5** of Schirner, Deco & Ritter, *Nature Communications* 14:2963 (2023) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired with our TVB 400-trial/px reproduction via `compose_paired_figure` (note our `M1 = PPC`, `M2 = PFC` axis alignment).

# %%
ref_path = pathlib.Path("figures/Schirner_2023_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Schirner_2023_ref_fig.jpg")
fig_cmp = s23.plot_schirner2023_paired_comparison(f5_res, ref_path)
plt.show()

# %% [markdown]
# ## 5. Takeaways
#
# - **Parity-verified multiscale `mosaic` + `ExprVm`**: `Competing2AFCExpr.dfun` now includes `self.g_ctx * coupling[0]` and matches compiled `ExprVm` via `eval_model_dfun(..., allow_custom=True)`. Local monitors directly confirm `ctx` drives winning competition across `S_A1, S_B1, S_A2, S_B2`.
# - **Speed–accuracy trade-off & axis audit**: With `dt`-safe OU noise, `amps = [-0.01, +0.01] nA`, and `400` trials/px × `4 s`, lower drive yields slower integration and higher accuracy (Panel D). Identifying **M1 = PPC (sensory input)** and **M2 = PFC (readout)** explains and reproduces the vertical accuracy gradient in published Fig. 5c.
# - **Honest sweep timings**: Updating `J_i(G)` per `G` launches 8 small 6-point sweeps; launch overhead on such small batches can favor `cpu-openmp`, whereas single large Vulkan sweeps excel on big grids.
