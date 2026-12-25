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
# > Popa, D., et al. (2013). *J. Neurosci.*, 33(15), 6552–6556.
# > Oh, S. W., et al. (2014). *Nature*, 508, 207–214.
#
# ## How This Demo Extends Lorenzi et al. (2025)
# We extend the closed-loop `CerebellarMF + mosaic` architecture from slow resting-state BOLD FC to **fast millisecond sensorimotor dynamics (`5–47 Hz`)** during rhythmic mouse whisking (`~7.5 Hz` theta + `25–47 Hz` gamma), using `K = 8` parallel `models.CerebellarMF` microzones per hemisphere coupled to `K = 8` parallel `CerebellarNucleiChannelExpr` (`ExprVm` C++) channels receiving both direct excitatory **`MF → CN`** (`MOStoCN`) and signed inhibitory **`PC ⊣ CN`** (`PCtoCN`) projections.
#
# > **Methodological & transparency notes (demo reformulation vs. NEST paper)**:
# > - **Mean-field substitution & units**: Replaces spiking NEST scaffold with `K = 8` parallel `models.CerebellarMF` microzones per hemisphere (`kHz`) coupled to `CerebellarNucleiChannelExpr` (`Hz`); `w_pc_cn = 22.0` absorbs the `kHz → Hz`/synaptic-conductance unit scaling.
# > - **Synaptic kinetics**: NEST uses `tau_inh = 0.7 ms < tau_exc = 1.0 ms`; here `tau_pc = 8.5 ms` acts as a slower mean-field GABA filter tuned to preserve parallel-channel synchrony contrasts (`tau_mf = 1.2 ms`).
# > - **Peripheral drive**: Embedded Stuart–Landau theta (`~7.5 Hz`) and damped gamma (`29–43 Hz`) oscillators inside `SensorimotorCorticalWCExpr` substitute for external Poisson whisking spike trains.
# > - **Lesion scope & `MLItoPC` / OU noise**: `MLItoMLI` is omitted. `MLItoPC` sets `q_mli_pc: 1.244 → 1e-6` with **stock `e_l_pc_shift = 0.0` and `alpha_pc = 5.0`** (manual `alpha_pc = 2.85` override removed). `weight_noise = 0.020` (5× model default `0.004`) is retained intentionally as a mean-field surrogate for independent microzone variability so `PC ⊣ CN` decorrelates parallel `CN` channels (lowering `weight_noise` to `0.004` with `25×` smaller `nsig_crbl` collapses `Control` vs. `PCtoCN` `SI` to `0.925` vs. `0.925`).
# > - **Matched frequency band**: Both `MOS–CN` CSD/PLV, pathway coherence matrix (Fig. 2D), and `M1–S1` gamma coherence use the exact same **`25–47 Hz`** Popa et al. (2013) band (`GAMMA_POPA_BAND`; note Paper Fig. R2B uses `25–60 Hz`). The `TE · (1 − r)` bar in Fig. 3D is an **ad-hoc demo efficiency metric** (not from the paper).
# > - **Laterality simplification**: `_build_mf_to_crbl_weights` routes `Trigeminal`/`Medulla`/`PonsMotor` contralaterally to cerebellum (vs. paper Sec. 4.1.5 ipsilateral `SpV → PrV → AN → CN` and contralateral `CN → Thal`).
# > - **Cortical PSD limitation**: Fast Wilson–Cowan time constants (`tau_e = 6.5 ms, tau_i = 5.5 ms`) yield a **gamma-dominated** simulated `M1`/`S1` spectrum (inverted slope vs. empirical `1/f` theta-peaked LFP), and `CerebOFF` shifts relative `M1` Gamma power substantially down (`0.61 → 0.47` vs. Popa 2013 `0.04 → 0.05`).

# %% [markdown]
# ## 1. Load & Inspect the 214-ROI Allen Mouse + Whiskers Connectome & Popa (2013) Targets
#
# We load the dataset from `virtual-twin/tvb-multiscale-rising-net` and inspect shapes, weight ranges, and empirical `M1–S1` coherence targets.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import geminiani2026 as g

dataset = g.load_geminiani2026_dataset()
popa = dataset["popa2013"]
fe = popa["freqs_coh"]
w_all = dataset["weights"]
print(f"Loaded dataset: {dataset['source']} ({len(dataset['region_labels'])} ROIs)")
print(f"weights shape={w_all.shape}, range=[{w_all.min():.4f}, {w_all.max():.4f}] | "
      f"tract_lengths max={dataset['tract_lengths'].max():.2f} mm")
print("Popa (2013) empirical M1-S1 coherence:")
print(f"  Control  theta (6-12 Hz)={g._band_mean(fe, popa['coh_control'], g.THETA_BAND):.3f}, "
      f"gamma (25-47 Hz)={g._band_mean(fe, popa['coh_control'], g.GAMMA_POPA_BAND):.3f}")
print(f"  Muscimol theta (6-12 Hz)={g._band_mean(fe, popa['coh_muscimol'], g.THETA_BAND):.3f}, "
      f"gamma (25-47 Hz)={g._band_mean(fe, popa['coh_muscimol'], g.GAMMA_POPA_BAND):.3f}")

# %% [markdown]
# ## 2. Build & Verify the 4-Subnetwork Olivocerebellar `mosaic` Circuit
#
# We explicitly construct the `Control` 4-subnetwork `mosaic` (`SensorimotorCorticalWCExpr`, `SensorimotorThalamicWCExpr`, `models.CerebellarMF` with `K = 8 × 2 = 16` parallel microzones, and `CerebellarNucleiChannelExpr`), inspect `NetworkSet.summary()`, and verify deterministic C++ vs. Python `ExprVm` parity.

# %%
example_ns, example_ics, example_part = g.build_cerebellar_engine_mosaic(
    dataset, condition="Control", k_channels=g.K_CHANNELS, dt=0.1, seed=1
)
print(example_ns.summary())
print(f"Subnetwork node counts: "
      + ", ".join(f"{sn.name}={sn.nnodes}" for sn in example_ns.subnets))
print(f"Motor/sensory indices (hemi 0=R, 1=L): M1={example_part['m1']}, S1={example_part['s1']}, "
      f"Trigeminal={example_part['trigeminal']}, Medulla={example_part['medulla']}")

parity = g.verify_exprvm_parity()
print("ExprVm C++ vs Python parity max |diff| (deterministic 5 ms):")
for name, err in parity.items():
    print(f"  {name}: {err:.2e}")

# %% [markdown]
# ## 3. Calibrate `CN` Baseline Current (`I_base`) for Rate-Normalized Microcircuit Lesions
#
# First we run a quick `Control` probe to obtain the target `CN` firing rate, then run an **8-step bisection** (`sim_ms = 1500 ms`, `discard = 500 ms`) for each of the five microcircuit lesions (`PCtoCN`, `MOStoCN`, `MLItoPC`, `GLOtoGRC`, `GLOtoGOL`) so mean `CN` firing rate matches `Control`.

# %%
from tvb.simulator.mosaic import Simulator
sim_ctrl_probe = Simulator(nets=example_ns, backend="cpp", simulation_length=1500.0)
sim_ctrl_probe.run(initial_conditions=example_ics)
sn_cn_probe = {s.name: s for s in example_ns.subnets}["cereb_nuclei"]
target_cn_hz = float(np.mean(np.asarray(sn_cn_probe.monitors[0].samples)[500:, 3, :, 0]))
print(f"Control probe target CN firing rate: {target_cn_hz:.2f} Hz")

cal_ibase = g.calibrate_lesion_ibases(dataset, target_hz=target_cn_hz, sim_ms=1500.0, discard=500, max_steps=8)
print("Calibrated CN I_base (8-step bisection):", {k: round(v, 4) for k, v in cal_ibase.items()})

# %% [markdown]
# ## 4. Run the Full 8-Condition Multiscale Study
#
# Using the calibrated `I_base` values above, we run `sim_ms = 8192 ms` (`discard_ms = 1024 ms`, `7168 ms` analyzed at `1 kHz`, `nperseg = 512` Welch coherence) across `n_seeds = 2` seeds (`12` points in Fig. 4D). Note that **`MF → CN` CSD, PLV (via `tvb.analyzers.phase_synchrony.compute_plv`), and TE use the exact physically wired contralateral presynaptic drive** matching `_build_mf_to_crbl_weights`: Left `CN` (`cn_all[:, k:]`) driven by Right (`hemi = 0`) `0.40·Trigeminal + 0.40·Medulla + 0.20·PonsMotor`.

# %%
results = g.run_cerebellar_engine_study(
    dataset=dataset,
    n_seeds=2,
    sim_ms=8192.0,
    discard_ms=1024.0,
    calibrate_rates=False,
    calibrated_ibase=cal_ibase,
)
print(g.summarize_results(results))
print("\nM1 relative band powers (sim vs. empirical Popa 2013):")
print("  Control :", {k: round(v, 3) for k, v in results["conditions"]["Control"]["bands_m1"].items()})
print("  CerebOFF:", {k: round(v, 3) for k, v in results["conditions"]["CerebOFF"]["bands_m1"].items()})

# %% [markdown]
# ## 5. Figure 1 — Multiscale Architecture & Empirical Cortical PSDs (Popa et al., 2013)
#
# Peripheral whisking enters via `Whiskers → Trigeminal/Medulla` and splits into the lemniscal relay (`S1-Thal → S1`) and the cerebellar engine (`MF → CerebellarMF + CN → {M1-Thal, S1-Thal}`). Panel **(d)** highlights the disclosed cortical PSD limitation: fast Wilson–Cowan nodes yield a **gamma-dominated** spectrum (`0.61`) and `CerebOFF` drops relative Gamma power sharply (`0.61 → 0.47`) while raising Delta/Theta/Beta, unlike empirical Popa (2013) where Gamma stays near `0.04–0.05`.

# %%
fig1 = g.plot_fig1_architecture_and_psd(results)
plt.show()

# %% [markdown]
# ## 6. Figure 2 — Cerebellar Modulation of Cortical `M1–S1` Coherence
#
# Silencing cerebellar nuclei output to thalamus (`CerebOFF`, analogous to **muscimol** inactivation in Popa et al., 2013) reduces simulated `M1–S1` theta (`6–12 Hz`) and gamma (`25–47 Hz`) coherence relative to `Control`. `TVB-only` (dotted black overlay) runs the exact same cortico-thalamic subnetwork with `w_cn_thal = 0`, so `TVB-only − CerebOFF = 0` identically by construction. `CerebellarNucleiChannelExpr.r_cn` (in `Hz`) is scaled by `Linear(a=1e-3)` to `kHz` before entering `SensorimotorThalamicWCExpr`, and `w_cn_thal = 15.0` (`0.015` in raw `Hz` units) keeps `M1-/S1-Thal` strictly unsaturated (`rS ≈ 0.45`, `< 1%` above `0.99`, vs. `0.986` / `80%` saturated at old `0.062`). Both pathway matrices **(c, d)** share `vmax = 1.0` and matched bands (`6–12 Hz` theta, `25–47 Hz` gamma) and pair ipsilateral `Whiskers → Trigeminal → Medulla` with the physically wired contralateral `cCN`.

# %%
fig2 = g.plot_fig2_cortical_coherence_popa2013(results)
plt.show()

# %% [markdown]
# ## 7. Figure 3 — Main Result 1: Purkinje Inhibition (`PC ⊣ CN`) Reduces Parallel `CN` Synchrony
#
# Under firing-rate-normalized lesions, severing `PC ⊣ CN` (`PCtoCN`) increases synchronization across the `K = 8` parallel `CN` channels (both `SI` and pairwise `r` jump sharply above `Control`). Note three important details visible in the summary table above:
# - **Raw `TE` vs. `TE_eff`**: raw `MF → CN` Transfer Entropy *rises* under `PCtoCN` (`~0.30 → 0.41 bits`) because uninhibited `CN` tracks common mossy-fiber drive more linearly; the redundancy-penalized ad-hoc metric `TE · (1 − r)` falls (`~0.10 → 0.04 bits`).
# - **`PCtoCN` `CSD_g` / `PLV_g` direction vs. paper Figs. R6 & R7A**: whereas the spiking paper reports that `PCtoCN` *decreases* `MOS–CN` gamma CSD magnitude and `CNe–MOS` gamma PLV, in this rate-normalized mean-field demo `PCtoCN` *increases* both (`CSD_g`: `0.1414 → 0.1484`, `PLV_g`: `0.669 → 0.739`) for the same reason raw `TE` rises (uninhibited `CN` tracks common MF drive more linearly).
# - **`GLOtoGRC` / `GLOtoGOL` modest effect**: with `ext_grc = 0.030 kHz`, `w_mf_crbl = 0.035` (`rE` MF drive `~0.008 kHz`), and `weight_noise = 0.020` (required for inter-channel `PC` decorrelation in the mean-field surrogate), severing mossy input to GrC or GoC produces small changes in `PC Hz`, `SI`, `r_CN`, and `TE_eff`.

# %%
fig3 = g.plot_fig3_pc_decorrelation_and_efficiency(results)
plt.show()

# %% [markdown]
# ## 8. Figure 4 — Main Result 2: Direct `MF → CN` (`MOStoCN`) Drives Fast Cortical Coherence
#
# Severing the direct mossy-fiber-to-nuclei pathway (`MOStoCN`) collapses **all three** physically wired `MF → CN` transmission metrics: gamma CSD (`|P_xy|`), gamma `PLV` (via `tvb.analyzers.phase_synchrony.compute_plv`), and `TE` (both raw and `TE · (1 − r)`). Note that in Panel **(c)**, `MOStoCN` drops **theta** coherence `0.178 → 0.044` (`-75%`, remaining slightly **above** `CerebOFF = 0.036`) and **gamma** coherence `0.143 → 0.051` (`-64%`, also slightly **above** `CerebOFF = 0.038`), and `CerebOFF` theta exhibits a wide standard deviation at `n_seeds = 2`. Panel **(d)** reports Pearson `r`, Spearman `ρ`, and leave-`MOStoCN`-out sensitivity across lesions; note that the pooled linear trend is strongly influenced by `MOStoCN` outlier leverage, so larger `n_seeds ≥ 4` is recommended on HPC.

# %%
fig4 = g.plot_fig4_mos_to_cn_drives_cortical_coherence(results)
plt.show()

# %% [markdown]
# ## Summary & Further Reading
#
# | Result | Mechanism in Geminiani et al. (2026) | Pure-TVB `CerebellarMF` + `ExprVm` Reproduction |
# |---|---|---|
# | **Multiscale baseline** | 214-ROI Mouse + Whiskers loop matched to Popa et al. (2013) | `SensorimotorCorticalWCExpr` + `SensorimotorThalamicWCExpr` + `K=8` `CerebellarMF` + `CN` (gamma-dominated PSD & `CerebOFF` shift disclosed) |
# | **Cerebellar coherence gain** | `Control > Muscimol` (`CerebOFF`) in theta & gamma `M1–S1` coherence | `Control` modestly exceeds `CerebOFF` & `TVB-only` (`= CerebOFF`) in both bands |
# | **Main Result 1 (`PC ⊣ CN`)** | Rate-normalized `PCtoCN` lesion increases `CN` synchrony & cuts efficiency | `PCtoCN` raises `CN` `SI` & `r` above `Control`; raw `TE` rises while ad-hoc `TE · (1 − r)` falls |
# | **Main Result 2 (`MF → CN`)** | Rate-normalized `MOStoCN` lesion collapses `MF–CN` gamma & `M1–S1` coherence | Using the exact contralateral wired `MF` drive, `MOStoCN` collapses `CSD_g`, `PLV_g`, and `TE`; panel D reports `(r, p, n=12)` noting binary clustering |
#
# ### References
# - Geminiani, A. et al. (2026). bioRxiv `10.64898/2026.04.02.715849v3`.
# - Lorenzi, R. M. et al. (2025). *npj Syst. Biol. Appl.*, 11, 66.
# - Popa, D. et al. (2013). *J. Neurosci.*, 33(15), 6552–6556.
# - Oh, S. W. et al. (2014). *Nature*, 508, 207–214.
