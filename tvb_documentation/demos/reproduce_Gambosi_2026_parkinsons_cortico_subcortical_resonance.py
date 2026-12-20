# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Pure-TVB Reproduction of Gambosi et al. (2026): Cortico–Subcortical Resonance in Parkinson's Disease
#
# This notebook reproduces the **main results** of **Gambosi et al. (2026)** using **only native `tvb_library` APIs** — custom C++ `ExprVm` mean-field models orchestrated inside a single `tvb.simulator.mosaic.NetworkSet` — with **zero NEST or `tvb-multiscale` dependency**.
#
# ## Background & Pure-TVB Reformulation
#
# In the original paper, Gambosi et al. (2026) embedded spiking NEST networks of the **Basal Ganglia** (striatal FS/D1/D2 MSNs, GPe-TA/TI, STN, SNr) and **Cerebellum** (GrC, GoC, MLI, PC, DCN, IO) inside a 212-ROI **Allen Mouse Brain** corticothalamic TVB model (`WilsonCowanThalamoCortical`, based on Griffiths et al., 2020). Note that the paper studies two pathological configurations: `mode = 0` (basal ganglia dopamine depletion **plus** 50% Purkinje-cell degeneration) and **`mode = 1` (basal-ganglia-only dopamine depletion, reproduced here)** so we can isolate how focal BG dopamine loss propagates to an intact cerebellum and cortex.
#
# Here we construct an analogous **4-subnetwork pure-TVB `mosaic`** compiled to C++:
#
# | `mosaic` Subnetwork | Regions / Nodes | Pure-TVB `ExprVm` Model | Role |
# |---|---|---|---|
# | `cortex` | 124 non-thalamic Allen ROIs | `GriffithsCorticalWCExpr` | Whole-brain cortical & subcortical Wilson–Cowan nodes (`M1`, `S1`, `Pons`, …) with fast low-pass synaptic gating `rE` (`τ = 1.5 ms`) |
# | `thalamus` | 88 ROIs (`86` specific + `2` nonspecific) | `GriffithsThalamicWCExpr` | Relay (`S`) / reticular (`R`) nodes with `5 ms` delayed intrathalamic `mosaic.intra` projections |
# | `basal_ganglia` | 2 hemispheres (R/L) | `BasalGangliaDopamineMFExpr` | 7-population mean-field BG (`FS`, `M1`/D1, `M2`/D2, `GA`, `GI`, `ST`, `SN`) + `STN–GPe` delay filters (`u_st`, `u_gi`); **sole site of dopamine depletion** |
# | `cerebellum` | 2 hemispheres (R/L) | `CerebellarMicrozoneMFExpr` | 6-population microzone (`GrC`, `GoC`, `MLI`, `PC`, `DCN`, `IO`) driven by `Pons` mossy fibers and projecting `DCN → M1-Thal` |
#
# ### Coupling Equations & Resonance Frequency Note
# All long-range projections use TVB's `Linear(a=...)` coupling (`c_j = a · Σ_k W_{jk} · x_k(t − d_{jk})`), with cortical/thalamic connectome blocks row-normalized so nodes remain in their physiological `[-1, 1]` basin:
# - **Cortex ↔ Thalamus**: `rE → c_cx` (`a = 1.0`, `w_es = w_er = 0.45`) and `rS → c_th` (`a = 1.0`, `w_se = 1.65`, `w_si = 0.25` for cortical ROIs only).
# - **Intrathalamic loop**: identity-weighted `5 ms` delayed `mosaic.intra` links (`rR → c_r_tt`, `rS → c_s_tt`).
# - **BG & Cerebellum**: bilateral motor/somatosensory `rE → c_cx_str, c_cx_stn` (`a = 1.0`), inhibitory `SN → c_sub_net` (`a = −g_snr = −1.85`), excitatory `Pons/M1/M2 rE → c_mf` (`a = 1.0`), and excitatory `DCN → c_sub_net` (`a = +g_dcn = +0.45`).
#
# > **Key methodological notes:**
# > 1. Replacing spiking NEST populations with matched `ExprVm` mean-field dynamics runs a full `2.5 s`, 212-ROI multiscale trial in **~0.5 s** on CPU and enables exact C++ vs. Python parity verification (`~1e-7`).
# > 2. Within the closed 4-subnetwork loop (`4–8 ms` inter-subnetwork conduction delays + WC constants `τ_e ≈ 11.1 ms`, `τ_s = 9 ms`, `τ_r = 11 ms`), the emergent resonant fundamental peaks at **`~12 Hz`** (alpha/low-beta border) with a strong second harmonic at **`~24 Hz`** inside the `10–30 Hz` beta band — slightly lower than the `~19–21 Hz` peak of the spiking NEST model.
#
# ## Main Results Reproduced
# 1. **Focal subcortical dopamine depletion** (`dopa_depl` confined solely to `basal_ganglia`) drives **widespread beta hypersynchrony (`10–30 Hz`)** across `STN`, `Basal Ganglia`, `Thalamus`, `Motor Cortex`, `Somatosensory Cortex`, and `Cerebellum`, plus multi-band (delta/theta/gamma) shifts.
# 2. **Progressive severity scaling**: `Δ% Beta` and `STN–M1` beta phase-locking value (PLV) rise monotonically across `dopa_depl ∈ {0.0, 0.1, 0.2, 0.4, 0.8}`.
# 3. **Virtual structural loop ablations** (`mosaic.inter` disconnections) prove that **closed-loop cortico–subcortical resonance** — not local cortical or cerebellar rhythmogenesis — amplifies distributed Parkinsonian beta pathology: severing `SNr → Thalamus` preserves strong local subcortical `STN` beta while collapsing cortical, thalamic, and cerebellar beta back to baseline; severing all `Cortex → BG/CB` projections (`bg_conn = 0`) collapses `STN–M1` PLV and whole-brain beta amplification.
#
# ## References
# - **Gambosi, B., Perdikis, D., Meier, J., Geminiani, A., Antonietti, A., Mazzoni, A., Ferrigno, G., Ritter, P., & Pedrocchi, A. (2026).** *Dopamine Depletion Drives Whole-Brain Oscillatory Disruptions via Cortico–Subcortical Resonance: A Multiscale Model of Parkinson's Disease in Mice.* bioRxiv `10.64898/2026.05.15.725133v2`.
# - **Griffiths, J. D., McIntosh, A. R., & Lefebvre, J. (2020).** *A Connectome-Based, Corticothalamic Model of State- and Stimulation-Dependent Modulation of Rhythmic Neural Activity and Connectivity.* Front. Comput. Neurosci. 14:113.
# - **Lindahl, M., & Hellgren Kotaleski, J. (2016).** *Untangling basal ganglia network dynamics and function: Role of dopamine depletion and inhibition investigated in a spiking network model.* eNeuro 3(6).
# - **Oh, S. W., et al. (2014).** *A mesoscale connectome of the mouse brain.* Nature 508, 207–214 (Allen Mouse Brain Connectivity Atlas).

# %%
import matplotlib.pyplot as plt
from paper_reproductions import gambosi2026 as g26

# Run 6 stochastic trials x 5 DA levels + virtual loop ablations (~35 s in C++)
study = g26.run_gambosi2026_study(n_trials=6, sim_length_ms=2500.0, transient_ms=500.0)
summary = g26.summarize_metrics(study)

print("Connectome source:", study["conn"]["source"], "| ROIs:", len(study["conn"]["region_labels"]))
print("C++ vs. Python ExprVm parity:", {k: f"{v:.2e}" for k, v in summary["parity"].items()})
print("PD (0.8) vs. Physio (0.0) % Beta change:", {k: f"{v:+.1f}%" for k, v in summary["beta_pct_change_pd_vs_physio"].items()})
print("STN-M1 Beta PLV:", {k: round(v, 3) for k, v in summary["stn_m1_beta_plv"].items()})

# %% [markdown]
# ## Figure 1 — Allen Mouse 212-ROI Connectome & Pure-TVB `mosaic` Architecture
#
# Panel **(a)** shows the **post-pruning** log-transformed, 99th-percentile-normalized **Allen Mouse Brain Connectivity Atlas** matrix (`212` bilateral ROIs, `Right 0–105` and `Left 106–211`), preprocessed identically to Gambosi et al.'s `tvb_script.py` with `thal_crtx_fix = "wd"`: weak inter-areal and non-corticothalamic blocks are pruned (zeroed dark purple bands) while preserving exact reciprocal corticothalamic and homotypic projections. Panel **(b)** aggregates all 212 regions into 28 bilateral macro-areas matching the paper's chord layout. Panel **(c)** summarizes the 4-subnetwork pure-TVB `mosaic` wiring, and **(d)** compares stochastic `Physio (0.0)` vs. `PD (0.8)` traces across motor cortex, thalamus, basal ganglia, and deep cerebellar nuclei (each pair normalized by `2.1 × max(σ_PD, σ_Physio)` so amplitude growth is visible on a shared vertical scale).

# %%
fig1 = g26.plot_fig1_mouse_connectome_and_mosaic_circuit(study)
plt.show()

# %% [markdown]
# ## Figure 2 — Main Result 1: Brain-Wide Beta Hypersynchrony & Multi-Band Dysregulation
#
# Following Gambosi et al.'s `analyse.py` pipeline (implemented in pure NumPy/SciPy), each ROI time series post-`500 ms` transient undergoes **Morlet continuous wavelet transform (CWT)** PSD estimation (`0.5–60 Hz`, matching `analyse.py:46` Delta `0.5–4.0 Hz`) normalized by `1/f` (`cwt_psd_morlet`, Parseval power divided by frequency `f` to counterbalance wavelet bandwidth growth `σ_f = f / w₀` with `w₀ = 10`). A two-pass robust **fixed-aperiodic `1/f` fit** then isolates the unclipped relative spectrum `log₁₀(PSD / aperiodic)`, and periodic band powers integrate `10^(log_p − ap_log)` (matching `analyse.py:251`, keeping all bands strictly positive without zero-clipping scallops). Across `n = 6` **independent-seed** stochastic trials per condition, **global Benjamini–Hochberg FDR-corrected** Mann–Whitney U tests across all `24` group×band comparisons (`*` to `****`; minimum achievable two-sided `p_min = 2 / C(12, 6) = 0.0022`) quantify multi-band dysregulation across the 6 macro-areas.

# %%
fig2 = g26.plot_fig2_multiband_dysregulation(study)
plt.show()

# %% [markdown]
# ## Figure 3 — Main Result 2: Dopamine-Depletion Severity Scaling & Subcortical–Cortical Phase-Locking
#
# Increasing focal dopamine depletion solely inside `basal_ganglia` (`0.0 → 0.1 → 0.2 → 0.4 → 0.8`, plotted on a **numeric x-axis**) disinhibits the indirect `D2 → GPe-TI → STN` pathway, driving monotonic growth in **`Δ% Beta` power** (symmetric log scale resolving early subcritical amplification at `0.1–0.4` and supercritical ignition at `0.8`, global BH-FDR across all 24 comparisons), **`Δ Beta PLV`** across the 8-node cortico–subcortical circuit **(g)**, and consistent **STN-referenced beta phase lags ± circular SEM** **(h)** propagating through `GPe-TI`, `SNr`, `M1-Thal`, `Motor Cortex`, `Pons`, and `Cerebellum`.

# %%
fig3 = g26.plot_fig3_severity_progression_and_resonance(study)
plt.show()

# %% [markdown]
# ## Figure 4 — Main Result 3: Virtual Loop Ablations Isolate Closed-Loop Resonance
#
# We compare intact Parkinsonian dynamics (`dopa = 0.8`) against three virtual structural disconnections implemented directly via `mosaic.inter`:
# 1. **All Cortical→BG/CB Ablated (`bg_conn = 0`)**: severs **all** `Cortex → Striatum/STN` and `Cortex/Pons → Cerebellum` projections (note: unlike the reference repository's `base.py:348`, which retains the hyperdirect `Cortex → STN` input, here the hyperdirect input is also cut so cortical→subcortical drive is completely removed). Panels **(a–c)** show that beta amplification collapses across `Motor Cortex`, `Thalamus`, and `Cerebellum` (and **Cerebellum drops below `1×`** precisely because its `M1/M2/Pons → mossy fiber` excitatory drive is severed), while `STN–M1` PLV drops sharply **(e)**.
# 2. **`SNr → Thalamus` Ablated**: traps strong local beta rhythmogenesis inside **`STN`**, while `Thalamus`, `Motor Cortex`, and `Cerebellum` beta collapse right back to the `1×` physiological baseline **(d)** — directly confirming that **closed-loop cortico–subcortical resonance**, rather than autonomous cortical or cerebellar pacemaking, drives whole-brain Parkinsonian beta pathology.
# 3. **`DCN → Thalamus` Ablated**: tests the modulatory contribution of the cerebello–thalamo–cortical return pathway.

# %%
fig4 = g26.plot_fig4_virtual_loop_ablations(study)
plt.show()
