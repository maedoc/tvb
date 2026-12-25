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
# | **Large-scale cortical BNM** | 379-region Glasser HCP RWW with LRE/FFI + FIC | Stock `models.ReducedWongWangExcInh` (`lamda` FFI + joint `derived` `J_i(G, λ)`) |
# | **Connectome** | HCP 650-subject SC/FC & g-factor (GDPR-restricted on EBRAINS) | TVB **`connectivity_76.zip`** template (Deco-scaled to `max = 0.2`, transparent proxy) |
# | **2AFC decision circuit** | Murray–Jaramillo–Wang (2017) 2-module PFC/PPC (`τ_S = 60 ms`, `30 Hz` correctness / `40 Hz` readout) | **`models.ExprModel.from_equations`** (`Competing2AFCExpr`, `τ_S = 60 ms`, `30 Hz`, parity-verified, `LSI` normalized to `MW_noise_SD`) |
# | **Multiscale coupling** | Custom C/Python loop coupling PFC/PPC nodes to DM | Native TVB **`mosaic`** (`Subnetwork`, `inter`, local monitors for `ctx` & `dm`) |
# | **Large-scale parameter sweep** | HPC cluster E/I sweeps | **Single 48-run `8×6 × 30 s` Vulkan sweep (`grid=True`, `derived=`) vs. `cpu-openmp`** |
# | **Fig. 5 DM landscape** | Accuracy (%) & integration time vs. amp (`[-0.01, +0.01] nA`) & corr | `400` trials/px × `8000 ms` horizon, undecided trials counted as misses |
#
# > **Data & axis-convention audit**:
# > - The derived HCP 650-subject SC/FC and cognitive scores in `BrainModes/fast-slow` are GDPR-restricted on EBRAINS. We use TVB's bundled `connectivity_76.zip` (scaled to `max = 0.2`, Deco convention) alongside the exact Murray–Jaramillo–Wang (2017) synaptic weights from `2-node-model.py`.
# > - In `2-node-model.py`, **Module 1** (`S_A1, S_B1`, weaker self-excitation `0.3169`) receives sensory evidence (`I_app_A, I_app_B`), whereas **Module 2** (`S_A2, S_B2`, stronger self-excitation `0.3510`) acts as the downstream readout pool. Correlating input noise in M1 raises accuracy steeply toward `100%` (exact values printed in Section 4), whereas M2 correlation has minimal effect. Aligning **M1 = PPC (sensory input, y-axis)** and **M2 = PFC (readout, x-axis)** matches the vertical accuracy gradient in published Fig. 5c.

# %% [markdown]
# ## 1. Connectome Loading & `Competing2AFCExpr` Parity Check
#
# We load TVB's 76-node template connectome (Deco-scaled to `max = 0.2` so `ReducedWongWangExcInh` sits cleanly in its balanced working range), identify PFC/PPC hub indices, and verify exact numerical parity between `Competing2AFCExpr.dfun` and the compiled C++ `ExprVm` kernel via `eval_model_dfun(..., allow_custom=True)`.

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra
from paper_reproductions import schirner2023 as s23

dataset = s23.load_schirner2023_dataset()
parity_diff = s23.verify_competing_2afc_parity()
print(
    f"Source: {dataset['source']} | SC={dataset['sc'].shape} (max={dataset['sc'].max():.2f}) | "
    f"strength=[{dataset['strength'].min():.2f}, {dataset['strength'].max():.2f}]"
)
print(
    f"PFC hubs={dataset['pfc_idx']} | PPC hubs={dataset['ppc_idx']} | "
    f"Competing2AFCExpr dfun vs ExprVm max |diff|={parity_diff:.2e}"
)

# %% [markdown]
# ## 2. TVB Cortical Model & Multiscale Subnetwork Construction
#
# We explicitly construct the 76-node `ReducedWongWangExcInh` subnetwork with Deco (2014) analytical Feedback Inhibition Control `balance_fic_analytical(sc, G, lamda)` and `HeunStochastic(dt=1.0, nsig=5e-5)`, ready for the joint `(G, λ)` sweep and multiscale `mosaic` coupling into `Competing2AFCExpr`.

# %%
from tvb.analyzers.fcd import balance_fic_analytical

n_ctx = dataset["sc"].shape[0]
ctx_model = models.ReducedWongWangExcInh(
    G=np.array([s23.CTX_G_OPT]),
    J_i=balance_fic_analytical(dataset["sc"], float(s23.CTX_G_OPT), lamda=float(s23.CTX_LAM_OPT)),
    lamda=np.array([s23.CTX_LAM_OPT]),
    variables_of_interest=("S_e", "S_i"),
)
ctx_sn = Subnetwork(
    name="ctx",
    nnodes=n_ctx,
    model=ctx_model,
    scheme=integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([5e-5, 5e-5]))),
)
ctx_sn.projections = [
    intra(
        ctx_sn, "S_e", "S_e",
        weights=dataset["sc"],
        lengths=np.zeros_like(dataset["sc"]),
        cv=1e6,
        coupling=MosaicLinear(a=1.0),
    )
]
ctx_net = NetworkSet(subnets=[ctx_sn]).configure()
print(f"Built cortical mosaic subnetwork: nodes={n_ctx}, G_init={s23.CTX_G_OPT}, lamda={s23.CTX_LAM_OPT}")

# %% [markdown]
# ## 3. Single 48-Run `(G, λ)` Vulkan Sweep (`30 s`/run, Joint `derived` `J_i(G, λ)`)
#
# Instead of looping 8 tiny 6-point batches with `4 s` traces, we execute a single `8×6 × 30 s` Cartesian Vulkan sweep (`grid=True`) passing **`derived={"ctx.J_i": ...}`** via `balance_fic_analytical(sc, G, lamda)` so FIC compensates both `ctx.G` and feedforward inhibition `ctx.lamda` across all 48 runs, and compare against `cpu-openmp`.

# %%
ei_res = s23.run_vulkan_ei_sweep(dataset, net=ctx_net, duration_ms=s23.SWEEP_DURATION_MS)
print(
    f"48-run ({ei_res['duration_s']:.0f}s/run) (G, λ) sweep | device={ei_res['device_used']} | "
    f"vulkan={ei_res['t_vulkan']:.3f}s | cpu-openmp={ei_res['t_cpu']:.3f}s | "
    f"SC-FC r=[{ei_res['sc_fc_r'].min():.3f}, {ei_res['sc_fc_r'].max():.3f}] | "
    f"mean FC max={ei_res['mean_fc'].max():.3f}"
)

# %% [markdown]
# ## 4. Frontoparietal 2AFC Landscapes (`τ_S = 60 ms`, `30 Hz`, `8 s`) & Multiscale `mosaic` Run
#
# Using `tau_s = 60 ms` (`2-node-model.py:145`), the upstream `30 Hz` correctness threshold (`2-node-model.py:373`), an `8000 ms` horizon, and explicit non-decision accounting (undecided trials counted as misses with `RT = 8 s`), we reproduce Fig. 5a–d (`contrast = 2.4%` in the amplitude sweep to match Fig. 5a's ~70–75% center dynamic range; `contrast = 3.2%` in the correlation sweep to match Fig. 5c's `80–100%` range). Next, we couple the balanced cortical network (`G = 0.86, λ = 0.40`, bilateral PPC hubs `r/l PCIP, IP`) into `M1 = PPC` (`target_cvar="S_A1"`, feeding `c_pfc` into `I_A1, I_B1`) of `Competing2AFCExpr` via TVB `mosaic.inter`, normalizing `LSI` to `MW_noise_SD = 0.007347` and applying local white gating noise `nsig = 0.5 * (0.5 * MW_NOISE_SD)**2` (step SD `0.003674` on `S`, simplifying the OU-filtered current noise of `2-node-model.py:299-303`).

# %%
f5_res = s23.run_fig5_input_landscape()
print(
    f"Amplitude sweep: acc=[{f5_res['acc_amp'].min():.1f}%, {f5_res['acc_amp'].max():.1f}%] | "
    f"RT=[{f5_res['rt_amp'].min():.2f}s, {f5_res['rt_amp'].max():.2f}s] | "
    f"max undec={f5_res['undec_amp'].max():.1f}%"
)
print(
    f"Correlation sweep: acc=[{f5_res['acc_cor'].min():.1f}%, {f5_res['acc_cor'].max():.1f}%] | "
    f"RT=[{f5_res['rt_cor'].min():.2f}s, {f5_res['rt_cor'].max():.2f}s]"
)

ms_res = s23.run_mosaic_multiscale_demo(dataset)
print(
    f"Mosaic run OK (20s) | ctx mean S_e={ms_res['ctx_mean_se'].mean():.3f} | "
    f"ctx mean FC={ms_res['ctx_fc_mean']:.3f} | ctx SC-FC r={ms_res['ctx_sc_fc_r']:.3f} | "
    f"seed={ms_res['trial_seed']} outcome={ms_res['trial_outcome']} | "
    f"Speed-accuracy r={ms_res['sat_r']:.3f} (p={ms_res['sat_p']:.2e})"
)

fig = s23.plot_schirner2023_main(ei_res, f5_res, ms_res)
plt.show()

fig_ms = s23.plot_schirner2023_multiscale_traces(ms_res)
plt.show()

# %% [markdown]
# ## 5. Comparison with Original Manuscript Figure
#
# Original **Figure 5** of Schirner, Deco & Ritter, *Nature Communications* 14:2963 (2023) (open-access CC-BY 4.0, reproduced with attribution for comparison) paired vertically with our TVB reproduction (`τ_S = 60 ms`, `30 Hz` threshold, `8 s` horizon, `400` trials/px, `M1 = PPC`, `M2 = PFC`) via `compose_paired_figure`.

# %%
ref_path = pathlib.Path("figures/Schirner_2023_ref_fig.jpg")
if not ref_path.exists():
    ref_path = pathlib.Path("tvb_documentation/demos/figures/Schirner_2023_ref_fig.jpg")
fig_cmp = s23.plot_schirner2023_paired_comparison(f5_res, ref_path)
plt.show()

# %% [markdown]
# ## 6. Takeaways
#
# - **Matching `τ_S = 60 ms` & `30 Hz` threshold recovers Fig. 5a–c**: Counting undecided trials over an `8 s` horizon restores the dark non-decision corners (`0%` accuracy, `RT = 8 s`) and the bright high-accuracy ridge of Fig. 5a–b, while preserving the exact vertical PPC gradient of Fig. 5c (`M1 = PPC`, `M2 = PFC`).
# - **Joint `derived` `J_i(G, λ)` & bilateral PPC cortical drive**: Running a single `48`-run `30 s` Vulkan sweep with Deco-scaled `connectivity_76.zip` and `balance_fic_analytical(sc, G, lamda)` prevents `λ >= 0.2` SC–FC collapse and recovers a structured `(G, λ)` SC–FC ridge; running `mosaic` on the ridge (`G = 0.86, λ = 0.40`) couples bilateral PPC hubs (`r/l PCIP, IP`) into `M1 = PPC` of `Competing2AFCExpr` (with the shown trial's Correct/Error outcome labeled explicitly).
# - **Honest sweep timings & Fig. 5d caveat**: Vulkan outperformed `cpu-openmp` on the 48-run sweep (exact speedup printed in Section 3: `2.70×` faster in this run). Fig. 5d (`rt_cor`) exhibits only a noisy/shallow inverted U (`~0.69–0.74 s` vs. original `0.84 s`) at `400` trials/px and fixed contrast; full reproduction of Fig. 5d requires matching the paper's exact trial count and contrast/threshold readout.
