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
# # Reproducing Mindlin et al. (2026): Homeostatic Inhibitory Plasticity in a Generative Biophysical Model (`HDMF`)
#
# **Citation**: Mindlin, I., Coronel-Oliveros, C., Llabrés, M., Sitt, J. D., Cofré, R., Luppi, A., Andrillon, T., Sanz Perl, Y., & Herzog, R. (2026).
# *The impact of homeostatic inhibitory plasticity in a generative biophysical model*.
# **Network Neuroscience**. DOI: [10.1162/NETN.a.611](https://doi.org/10.1162/NETN.a.611).
#
# ## Scientific Motivation
# Standard Dynamic Mean-Field (`DMF`) models stabilize firing rates using a **static** heuristic Feedback Inhibition Control (`FIC`) weight $J_i = \alpha G \sum_j C_{ij} + 1$, which breaks down under strong global coupling ($G \gtrsim 2.5$) or neuromodulatory gain increases. Adding a local **homeostatic inhibitory plasticity rule** with decay,
# $$\frac{dJ_i}{dt} = -\frac{J_i}{\tau_{\text{decay}}} + \text{LR}\, r_i^{(I)}\!\left(r_i^{(E)} - \rho\right) \times 10^{-6},$$
# preserves target excitation $\rho = 3.44\text{ Hz}$ across coupling and neuromodulation regimes, unlocks emergent **slow-wave activity (SWA)** and **chimeric-like coexistence**, and improves resting-state fMRI functional connectivity dynamics (`FCD`).
#
# > **Unit, Convention & Timescale Notes**:
# > - **The $10^{-6}$ factor in $dJ_i/dt$**: Firing rates $r_i^{(E)}, r_i^{(I)}$ are in Hz ($\text{s}^{-1}$); converting to $\text{ms}^{-1}$ and matching `dyn_fic_DMF.cpp` introduces $10^{-6}$.
# > - **Balloon–Windkessel convention (`BALLOON_PRESETS["stephan2007_3t"]`)**: Mindlin et al. (2026) Eq. (5) contains a typographical `+ 3` term and cites **Stephan et al. (2007)** ($\kappa = 0.65\text{ s}^{-1}, \gamma = 0.41\text{ s}^{-1}$). Following `tvb.analyzers.fmri_balloon.BALLOON_PRESETS["stephan2007_3t"]` (and matching `chen2026.py`), we use the **multiplicative rate form**: $ds_i/dt = 10^{-3}[0.5\, z_i - 0.65\, s_i - 0.41\,(f_i - 1)]$, rather than TVB's legacy `tvb_legacy_bw` divisive form ($1/0.65, 1/0.41$).
# > - **Integration timestep `dt` & fMRI `TR` disclosures**: Paper Methods use `dt = 0.1 ms` everywhere and HCP Schaefer-100 `TR = 0.72 s` (`win = 84 TR ≈ 60 s`). By batching Figs. 1C/2D/3/4/5/S1/S2/S4 on CPU `backend.sweep` (`n_workers ≤ 16`) and the large calibration grids (`784` / `300` runs) plus Fig. 6 on `vulkan:0` (with automatic CPU fallback), runtime drops by **>2.3×** from `~341 s` serial (measured ~`147 s` under heavy multi-agent CPU load; ~`100–120 s` unloaded), using `dt = 0.4 ms` (Fig. 1C, 2D, 5A–B, S8), `0.5 ms` (Fig. 2A–B, 3, 4A–F, 5C–D, S1–S4, S6), and `1.0 ms` (Fig. 6 fMRI on AAL-90 at **`TR = 2.0 s`, `150 s` aligned grid & seeds, `win = 30 TR = 60 s`** matching the paper's `60 s` FCD window).
# > - **Timescale caveat ($\tau_j \approx 78\text{ s}$ at `LR = 3.5`)**: At default `LR = 3.5`, the fitted power-law gives $\tau_j \approx 78\text{ s}$. Our demo uses `8–40 s` windows (plus `150 s` for fMRI grids and seeds), so for **Fig. 2D** and **Supp. Fig. S4** we use faster-calibrated **`LR = 35` ($\tau_j \approx 9.3\text{ s}$)** matching the `12–16 s` demo window so homeostatic control acts visibly within the window.
#
# > **Data note**: We use the authors' public `fastHDMF-code` AAL-90 healthy connectome, Cimbi-36 5-HT2A receptor PET map, and empirical healthy-average FC/FCD matrices. The restricted HCP-99 Schaefer-100 cohort (Fig. 6) and private LSD fMRI dataset (Supp. Fig. S5) are not publicly distributed; Supp. Fig. S6 calibration uses TVB's bundled `connectivity_68.zip`.

# %% [markdown]
# ## 1. Data Loading, Connectome Inspection & C++ `ExprVm` Parity
#
# We load the AAL-90 structural connectivity (`sc`), Cimbi-36 5-HT2A receptor density map (`receptor_5ht2a`), empirical FC (`emp_fc`), and FCD distribution (`emp_fcd_vec`), then inspect our `HomeostaticDMFExpr` model with `BALLOON_PRESETS["stephan2007_3t"]` and verify C++ `ExprVm` parity.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.analyzers import fcd as fcd_analyzer
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS
from tvb.simulator import backend, integrators, monitors
from tvb.simulator.mosaic import Linear, NetworkSet, Simulator, Subnetwork, intra
from paper_reproductions import data_utils, mindlin2026 as md

data = data_utils.load_mindlin_dataset()
sc = data["sc"]
print(
    f"AAL-90 SC: {sc.shape} (nnz={np.count_nonzero(sc)}) | "
    f"5-HT2A range: [{data['receptor_5ht2a'].min():.2f}, {data['receptor_5ht2a'].max():.2f}] | "
    f"emp FC: {data['emp_fc'].shape} | emp FCD samples: {len(data['emp_fcd_vec'])}"
)
print("Stephan (2007) 3T BW preset:", {k: BALLOON_PRESETS["stephan2007_3t"][k] for k in ("kappa", "gamma", "tau_o", "alpha")})

m = md.HomeostaticDMFExpr()
x0 = np.array([[0.08], [0.06], [1.4], [0.0], [0.0], [1.0], [1.0], [1.0]])
diff = data_utils.verify_exprvm_parity(m, x0, np.zeros((1, 1)))
print(f"HomeostaticDMFExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# %% [markdown]
# ## 2. Explicit `mosaic` Network & `backend.sweep` Setup
#
# We explicitly construct the 90-node `HomeostaticDMFExpr` `Subnetwork` with `intra(sn, "S_e", "S_e", weights=sc, coupling=Linear(a=1.0))` and `TemporalAverage` monitor before launching the `backend.sweep(..., grid=True, device="cpu")` calibration and experimental conditions.

# %%
ns_preview = md.build_hdmf_mosaic(sc, g_val=2.55, lr=3.5, dt=0.2, tavg_period=20.0)
print(
    f"HDMF mosaic configured: {ns_preview.subnets[0].nnodes} nodes | "
    f"integrator={type(ns_preview.subnets[0].scheme).__name__}(dt={ns_preview.subnets[0].scheme.dt}) | "
    f"bw_kappa={float(ns_preview.subnets[0].model.bw_kappa[0]):.2f}, "
    f"bw_gamma={float(ns_preview.subnets[0].model.bw_gamma[0]):.2f}"
)

# %% [markdown]
# ## 3. Homeostatic Calibration & Dynamic vs. Static FIC (Figs. 1C & 2A–D)
#
# Using `backend.sweep(..., grid=True, device="cpu")` (`8 s` horizon), we map firing-rate mismatch across `(LR, τ_decay)` averaged over $G$, fitting the power-law ridge on interior minima and overlaying the paper's reference slope (`-0.924`, dashed black line) for direct comparison. In **Fig. 2D**, we use `LR = 35` ($\tau_j \approx 9.3\text{ s}$) matching the `12 s` demo window (with a zoomed `[-65, +65]%` inset) so `HDMF`, `Mixed`, and exploding `DMF` are visually distinct.

# %%
res_12 = md.run_fig1_and_fig2(data)
print(f"Backend: {res_12['fig1']['backend']} | Fig. 2D LR={res_12['lr_fig2d']} (tau_j ~ {md.tau_decay_from_lr(res_12['lr_fig2d'])/1000:.1f} s)")
fig_1c = md.plot_fig1c(res_12["fig1"])
plt.show()

fig_2 = md.plot_fig2(res_12)
plt.show()

# %% [markdown]
# ## 4. Stability Under 5-HT2A Neuromodulation (Fig. 3B–C & Supp. Fig. S3)
#
# Increasing global neuromodulatory gain along the Cimbi-36 5-HT2A PET density map drives static DMF into runaway excitation (~60 Hz), whereas HDMF keeps rates tightly bounded near $\rho = 3.44\text{ Hz}$ (marked inside the zoomed inset).

# %%
res_3 = md.run_fig3_neuromod(data)
fig_3 = md.plot_fig3_neuromod(res_3)
plt.show()

fig_s3 = md.plot_supp_fig3_neuromod(res_3)
plt.show()

# %% [markdown]
# ## 5. Emergence of Whole-Brain Slow Waves (Fig. 4A–F)
#
# At high global coupling ($G = 3.55$), tuning `LR` shifts dynamics from **infra-slow bursts (`~0.1–0.2 Hz` at `LR = 3.0`)** through **slow oscillations (`~0.5 Hz` at `LR = 40.0`)** to irregular asynchronous activity (`LR = 1500.0`).

# %%
res_4 = md.run_fig4_slow_waves(data)
fig_4 = md.plot_fig4(res_4)
plt.show()

# %% [markdown]
# ## 6. Heterogeneous Plasticity & Chimeric-Like States (Fig. 5A–D)
#
# Assigning distinct `LR` values to cortical subsets (`STR`, `S-CORE`, or `RANDOM`) produces coexisting slow-wave and asynchronous subnetworks quantified by the Regime Type Index (`RTI ∈ [-1, 1]`). With `8–10 s` windows, peak-frequency estimates are noisier than minutes-long recordings, so RTI should be read qualitatively.

# %%
res_5 = md.run_fig5_heterogeneity(data)
fig_5 = md.plot_fig5(res_5)
plt.show()

# %% [markdown]
# ## 7. Resting-State fMRI FC & Pooled FCD Fit (Fig. 6A–F & Supp. Fig. S7)
#
# We compare Static DMF and HDMF against the empirical healthy-average AAL-90 FC matrix and FCD distribution using `tvb.analyzers.fcd.compute_fc` and `compute_sw_fcd`.
# - **Aligned `150 s` window past the `0.01 Hz` floor**: Both the `(G, LR)`/`(G, α)` parameter grids (Panel B / Supp. Fig. S7) and all 10 paired seeds (Panels C–D / F) now simulate **`150 s`** (`75 TRs` at `TR = 2.0 s`; `65 TRs = 130 s` post-burn-in, clearing one full cycle of the `0.01 Hz` bandpass floor) using a paper-scale **`60 s` FCD window (`win = 30 TRs`)**. Both grids and seeds are batched via `backend.sweep(..., device="vulkan:0")` (CPU fallback if unavailable).
# - **True pooled FCD**: Panel `6F` now concatenates FCD values across **all 10 seeds** for both DMF and HDMF (rather than plotting a single seed).

# %%
res_6 = md.run_fig6_fmri_fit(data)
print(f"Mean FC r (DMF={res_6['seed_fc_d'].mean():.3f}, HDMF={res_6['seed_fc_h'].mean():.3f})")
print(f"Mean FCD KS across 10 seeds (DMF={res_6['seed_ks_d'].mean():.3f}, HDMF={res_6['seed_ks_h'].mean():.3f})")
fig_6 = md.plot_fig6_fmri(res_6)
plt.show()

fig_6f = md.plot_fig6f_fcd_hist(res_6)
plt.show()

fig_s7 = md.plot_supp_fig7_grids(res_6)
plt.show()

# %% [markdown]
# ## 8. Supplemental Experiments (Supp. Figs. S1, S2, S4, S6, S8)
#
# - **S1 & S8 (oscillatory tracking & decay-balance lag)**: For **S1**, we run `LR = 35` over `20 s` with `with_decay = True`; at this high learning rate with active decay, `ρ = 1.50 Hz` tracks near target with oscillations, while higher targets (`ρ = 5.00, 6.88 Hz`) exhibit **oscillatory mean-rate tracking and decay-balance lag** below target (rather than monotonic relaxation). For **S8** (heterogeneous targets `ρ_i`), setting `with_decay = True` at `LR = 35` (`τ_j ≈ 9.3 s`) locks in a steady-state decay-balance offset `r_e - ρ_i = J / (τ_j · LR · r_i · 10⁻⁶) ≈ +0.92 Hz` (at `J = 1.5, r_i = 5 Hz`) — not Jensen bias. Disabling decay (`with_decay = False`, `20 s`, `G = 2.0`, `σ = 0.003`) eliminates that offset so achieved rates closely track `ρ_i`.
# - **S4 (independent per-node OU dynamic gain)**: Both **HDMF (`LR = 35`)** and **Static DMF** run over `16 s` with the same seeded **90 independent per-node OU neuromodulatory gain processes** ($w_{\text{gain,mean}} = 0.25$, $\tau_{wg} = 1\text{ s}$, $\sigma_{wg} = 0.004$, theoretical stationary per-node std $\approx 0.089$), staying inside $(0, 1)$. Because each region evolves its own independent OU noise draw rather than sharing one global scalar trajectory, the **90-node mean** curve plotted in Panel S4 averages down by $\sim 1/\sqrt{90}$ (shown with the shaded per-node ±1 SD band and printed below).

# %%
supp = md.run_supplemental_experiments(data)
wg_s4 = supp["s4"]["wgain_dyn"]
print(
    f"Supp. Fig. S4 OU w_gain — per-node std={wg_s4.std():.4f} "
    f"[{wg_s4.min():.3f}, {wg_s4.max():.3f}] vs. 90-node mean std={wg_s4.mean(axis=1).std():.4f} "
    f"[{wg_s4.mean(axis=1).min():.3f}, {wg_s4.mean(axis=1).max():.3f}]"
)
fig_supp = md.plot_supplemental_figs(supp)
plt.show()
