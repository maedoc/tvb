# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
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
# # Geminiani et al. (2026) — *The Cerebellar Engine* (Pure-TVB Extension of Lorenzi et al., 2025)
#
# **Paper reproduced**:
# > Geminiani, A., Meier, J. M., Perdikis, D., Ouertani, S., Casellato, C., Ritter, P., & D'Angelo, E. U. (2026).
# > *The Cerebellar Engine: Multiscale Digital Brain Co-simulations Reveal How Cerebellar Spiking Architecture Shapes Cortical Coherence.*
# > bioRxiv `10.64898/2026.04.02.715849v3`.
#
# **Reference empirical & connectome data**:
# > Popa, D., Spolidoro, M., Proville, R. D., Guyon, N., Belliveau, L., & Léna, C. (2013).
# > *Functional role of the cerebellum in gamma-band synchronization of the sensory and motor cortices.*
# > *Journal of Neuroscience*, 33(15), 6552–6556.
# >
# > Oh, S. W. et al. (2014). *A mesoscale connectome of the mouse brain.* *Nature*, 508, 207–214.
#
# ---
#
# ## How This Demo Extends Lorenzi et al. (2025)
#
# In [`reproduce_Lorenzi_2025_cerebellar_mosaic.ipynb`](reproduce_Lorenzi_2025_cerebellar_mosaic.ipynb), we embedded TVB's built-in 4-population cerebellar cortex mean-field model (`models.CerebellarMF`: **GrC, GoC, MLI, PC**) inside a closed-loop `mosaic` network with signed inhibitory `PC -| DCN` coupling to reproduce **slow resting-state BOLD functional connectivity** (`TR = 720 ms`), treating each deep cerebellar nucleus as a single lumped rate unit.
#
# Here we extend that exact `CerebellarMF + mosaic` architecture to **fast millisecond sensorimotor dynamics (`5–60 Hz`)** during rhythmic mouse whisking (`~7.5 Hz` theta + `25–60 Hz` gamma), using:
#
# 1. **Real 214-ROI Allen Mouse + Whiskers connectome & Popa et al. (2013) LFP targets** loaded from `virtual-twin/tvb-multiscale-rising-net` (`data_utils.load_geminiani2026_dataset()`).
# 2. **Multi-channel pure-TVB Olivocerebellar Engine** (zero NEST dependency):
#    - `K = 8` parallel **`models.CerebellarMF`** microzones per hemisphere (`16` total) with independent OU noise and microzone heterogeneity (`use_legacy_goc_e_e=False`, `add_noise_mli_pc=True`).
#    - `K = 8` parallel **`CerebellarNucleiChannelExpr`** (`ExprVm` C++ custom model) channels per hemisphere receiving both **direct excitatory mossy-fiber projections (`MF -> CN`, `MOStoCN`)** and **signed inhibitory Purkinje projections (`PC -| CN`, `PCtoCN`)**, projecting convergently to contralateral `M1-Thal` and `S1-Thal`.
#    - Specific thalamocortical loops (`SensorimotorThalamicWCExpr`) and cortical/subcortical nodes (`SensorimotorCorticalWCExpr`) with peripheral `~7.5 Hz` whisking theta and `~38 Hz` gamma drive entering exclusively via `Whiskers`, `Trigeminal`, and `Medulla`.
# 3. **Firing-rate-normalized *in silico* microcircuit lesions** matching `rising_net/scripts/bash_utils.py`:
#    - `Control`, `CerebOFF` (muscimol equivalent), `TVB-only` (no explicit cerebellar microcircuit), `PCtoCN` (`PKJtoDCN`), `MOStoCN` (`MOStoDCN`), `MLItoPC` (`INHtoPKJ`), `GLOtoGRC`, and `GLOtoGOL`.
#
# > **Methodological & transparency notes (demo reformulation vs. NEST paper)**:
# > - **Mean-field substitution**: Replaces the spiking NEST cerebellar scaffold with `K = 8` parallel `models.CerebellarMF` microzones per hemisphere coupled to `CerebellarNucleiChannelExpr` (`ExprVm` C++). Because `CerebellarMF` outputs rates in **kHz** while `CN` reports **Hz**, the inhibitory gain `w_pc_cn = 22.0` absorbs the `kHz → Hz`/synaptic-conductance unit scaling.
# > - **Synaptic kinetics**: The NEST reference uses `tau_inh = 0.7 ms < tau_exc = 1.0 ms`; here `tau_pc = 8.5 ms` acts as a slower mean-field GABA filter tuned to preserve parallel-channel synchrony contrasts.
# > - **Peripheral drive**: Embedded Stuart–Landau theta (`~7.5 Hz`) and damped gamma (`29–43 Hz`) oscillators inside `SensorimotorCorticalWCExpr` substitute for the paper's external Poisson whisking spike trains.
# > - **Lesion scope**: Rate-normalized lesions follow `rising_net/scripts/bash_utils.py`, except **`MLItoMLI` is omitted** here (only `Control`, `CerebOFF`, `TVB-only`, `PCtoCN`, `MOStoCN`, `MLItoPC`, `GLOtoGRC`, and `GLOtoGOL` are run).
# > - **Metric alignment**: Both `MOS–CN` CSD/PLV and `M1–S1` gamma coherence use the exact same **`25–47 Hz`** Popa et al. (2013) band (`GAMMA_POPA_BAND`). The `TE · (1 − r)` bar in Fig. 3D is an **ad-hoc demo efficiency metric** illustrating redundancy penalties and is not from the original paper.
# > - **Cortical PSD limitation**: With fast Wilson–Cowan time constants (`tau_e = 6.5 ms, tau_i = 5.5 ms`), the simulated `M1`/`S1` spectrum is **gamma-dominated** (inverted slope) relative to Popa et al. (2013)'s empirical `1/f` theta-peaked LFP spectrum.

# %%
import matplotlib.pyplot as plt

from paper_reproductions import geminiani2026 as g

dataset = g.load_geminiani2026_dataset()
popa = dataset["popa2013"]
fe = popa["freqs_coh"]
print(f"Loaded dataset: {dataset['source']} ({len(dataset['region_labels'])} ROIs)")
print("Popa (2013) empirical M1-S1 coherence:")
print(f"  Control  theta (6-12 Hz)={g._band_mean(fe, popa['coh_control'], g.THETA_BAND):.3f}, "
      f"gamma (25-47 Hz)={g._band_mean(fe, popa['coh_control'], g.GAMMA_POPA_BAND):.3f}")
print(f"  Muscimol theta (6-12 Hz)={g._band_mean(fe, popa['coh_muscimol'], g.THETA_BAND):.3f}, "
      f"gamma (25-47 Hz)={g._band_mean(fe, popa['coh_muscimol'], g.GAMMA_POPA_BAND):.3f}")

# %% [markdown]
# ## 1. Run the 8-Condition Multiscale Study (with C++ `ExprVm` Parity & Rate Normalization)
#
# To balance finite-sample Welch coherence variance against demo runtime (`< 90 s`), we run `sim_ms = 8192 ms` (`discard_ms = 1024 ms`, yielding `7168 ms` analyzed per seed at `1 kHz` with `nperseg = 512` Welch windows) across `n_seeds = 2` seeds (`12` points in Fig. 4D; increasing to `n_seeds >= 4` is recommended for HPC statistical power). Before each microcircuit lesion run, `CN` baseline current `I_base` is automatically calibrated so mean `CN` firing rate matches `Control`.

# %%
results = g.run_cerebellar_engine_study(
    dataset=dataset,
    n_seeds=2,
    sim_ms=8192.0,
    discard_ms=1024.0,
    calibrate_rates=True,
)
print("ExprVm C++ vs Python parity max |diff|:")
for name, err in results["parity"].items():
    print(f"  {name}: {err:.2e}")
print("\nCalibrated CN I_base:", {k: round(v, 3) for k, v in results["calibrated_ibase"].items()})
print("\n" + g.summarize_results(results))

# %% [markdown]
# ## 2. Figure 1 — Multiscale Architecture & Empirical Cortical PSDs (Popa et al., 2013)
#
# Peripheral whisking enters via `Whiskers -> Trigeminal/Medulla` and splits into two parallel pathways: (i) the direct lemniscal relay (`S1-Thal -> S1`) and (ii) the cerebellar engine (`MF -> CerebellarMF + CN -> {M1-Thal, S1-Thal}`). Comparing simulated `M1` and `S1` Welch PSDs and normalized band powers against **Popa et al. (2013)** reveals an important **model limitation**: because the cortical Wilson–Cowan nodes use fast membrane constants (`tau_e = 6.5 ms, tau_i = 5.5 ms`), the simulated PSD is **gamma-dominated** (inverted slope) rather than reproducing the empirical `1/f` theta-peaked spectrum.

# %%
fig1 = g.plot_fig1_architecture_and_psd(results)
plt.show()

# %% [markdown]
# ## 3. Figure 2 — Cerebellar Modulation of Cortical `M1–S1` Coherence
#
# Silencing the cerebellar nuclei output to thalamus (`CerebOFF`, analogous to pharmacological **muscimol** inactivation in Popa et al., 2013) modestly reduces simulated `M1–S1` theta (`6–12 Hz`) and gamma (`25–47 Hz`) coherence relative to `Control`, qualitatively mirroring the empirical `Control > Muscimol` sign while remaining smaller in amplitude than the *in vivo* effect. The `TVB-only` baseline without the explicit multi-channel cerebellar engine overlaps the `CerebOFF` floor.

# %%
fig2 = g.plot_fig2_cortical_coherence_popa2013(results)
plt.show()

# %% [markdown]
# ## 4. Figure 3 — Main Result 1: Purkinje Inhibition (`PC -| CN`) Reduces Parallel `CN` Synchrony
#
# Under **firing-rate-normalized** lesions, severing Purkinje cell inhibition onto the Cerebellar Nuclei (`PCtoCN`) leaves mean `CN` firing rate matched to `Control`, yet **increases synchronization across the `K = 8` parallel `CN` channels**: both the variance-based Synchronization Index (`SI`) and mean pairwise channel correlation rise noticeably above `Control`. (Note that baseline `Control` channels remain moderately correlated because they share common mossy-fiber input.) Panel D shows both raw `MF → CN` Transfer Entropy (`TE`) and an **ad-hoc demo metric** `TE · (1 − r)` illustrating how higher channel redundancy penalizes parallel information diversity.

# %%
fig3 = g.plot_fig3_pc_decorrelation_and_efficiency(results)
plt.show()

# %% [markdown]
# ## 5. Figure 4 — Main Result 2: Direct `MF -> CN` (`MOStoCN`) Drives Fast Cortical Coherence
#
# Whereas `PCtoCN` raises parallel `CN` synchrony while preserving `MF -> CN` transmission, severing the direct mossy-fiber-to-nuclei pathway (`MOStoCN`) **collapses `MOS–CN` gamma (`25–47 Hz`) Cross-Spectral Density (`|P_xy|`)** and shifts downstream cortical `M1–S1` coherence toward `CerebOFF`/muscimol levels. Across all lesion conditions and `n_seeds = 2` trials (`12` samples; use `n_seeds >= 4` on HPC for tighter inference), panel D reports the exact Pearson correlation (`r, p`) between `MOS–CN` gamma CSD and cortical `M1–S1` gamma coherence in the matched `25–47 Hz` band.

# %%
fig4 = g.plot_fig4_mos_to_cn_drives_cortical_coherence(results)
plt.show()

# %% [markdown]
# ## Summary & Further Reading
#
# | Result | Mechanism in Geminiani et al. (2026) | Pure-TVB `CerebellarMF` + `ExprVm` Reproduction |
# |---|---|---|
# | **Multiscale baseline** | 214-ROI Mouse + Whiskers loop matched to Popa et al. (2013) | `SensorimotorCorticalWCExpr` + `SensorimotorThalamicWCExpr` + `K=8` `CerebellarMF` + `CN` (gamma-dominated PSD disclosed) |
# | **Cerebellar coherence gain** | `Control > Muscimol` (`CerebOFF`) in theta & gamma `M1–S1` coherence | `Control` modestly exceeds `CerebOFF` & `TVB-only` in both bands |
# | **Main Result 1 (`PC -| CN`)** | Rate-normalized `PCtoCN` lesion increases `CN` synchrony & cuts efficiency | `PCtoCN` raises `CN` `SI` & pairwise `r` above `Control`, reducing ad-hoc `TE · (1 − r)` |
# | **Main Result 2 (`MF -> CN`)** | Rate-normalized `MOStoCN` lesion collapses `MF–CN` gamma & `M1–S1` coherence | `MOStoCN` selectively collapses `|P_xy|` gamma CSD (`25–47 Hz`); panel D shows empirical `(r, p)` |
#
# ### References
# - Geminiani, A. et al. (2026). *The Cerebellar Engine: Multiscale Digital Brain Co-simulations Reveal How Cerebellar Spiking Architecture Shapes Cortical Coherence.* bioRxiv `10.64898/2026.04.02.715849v3`.
# - Lorenzi, R. M. et al. (2025). *Region-specific mean field models enhance simulations of local and global brain dynamics.* *npj Systems Biology and Applications*, 11, 66. `10.1038/s41540-025-00543-9`.
# - Lorenzi, R. M. et al. (2023). *Dirichlet-Escalon Fractal Network model of cerebellar cortex.* *Nature Communications*, 14, 6826.
# - Popa, D. et al. (2013). *Functional role of the cerebellum in gamma-band synchronization of the sensory and motor cortices.* *J. Neurosci.*, 33(15), 6552–6556.
# - Griffiths, J. D. et al. (2020). *Whole-brain modelling: past, present, and future.* *Progress in Neurobiology*.
# - Oh, S. W. et al. (2014). *A mesoscale connectome of the mouse brain.* *Nature*, 508, 207–214.
