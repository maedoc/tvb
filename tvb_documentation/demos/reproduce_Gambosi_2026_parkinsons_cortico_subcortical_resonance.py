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
# In the original paper, Gambosi et al. (2026) embedded spiking NEST networks of the **Basal Ganglia** (striatal FS/D1/D2 MSNs, GPe-TA/TI, STN, SNr) and **Cerebellum** (GrC, GoC, MLI, PC, DCN, IO) inside a 212-ROI **Allen Mouse Brain** corticothalamic TVB model (`WilsonCowanThalamoCortical`, based on Griffiths et al., 2020). The paper studies three pathological configurations: `mode = 0` (basal ganglia dopamine depletion **plus** 50% Purkinje-cell degeneration), **`mode = 1` (basal-ganglia-only dopamine depletion, reproduced here)**, and `mode = 2` (cerebellum-only degeneration, **omitted here** alongside `mode = 0`).
#
# | `mosaic` Subnetwork | Regions / Nodes | Pure-TVB `ExprVm` Model | Role |
# |---|---|---|---|
# | `cortex` | 124 non-thalamic Allen ROIs | `GriffithsCorticalWCExpr` | Whole-brain cortical & subcortical Wilson–Cowan nodes (`M1`, `S1`, `Pons`, …) with fast low-pass synaptic gating `rE` (`τ = 1.5 ms`) |
# | `thalamus` | 88 ROIs (`86` specific + `2` nonspecific) | `GriffithsThalamicWCExpr` | Relay (`S`) / reticular (`R`) nodes with `5 ms` delayed intrathalamic `mosaic.intra` projections |
# | `basal_ganglia` | 2 hemispheres (R/L) | `BasalGangliaDopamineMFExpr` | 7-population mean-field BG (`FS`, `M1`/D1, `M2`/D2, `GA`, `GI`, `ST`, `SN`) + `STN–GPe` delay filters (`u_st`, `u_gi`); **sole site of dopamine depletion** |
# | `cerebellum` | 2 hemispheres (R/L) | `CerebellarMicrozoneMFExpr` | 6-population microzone (`GrC`, `GoC`, `MLI`, `PC`, `DCN`, `IO`) driven by `Pons` mossy fibers and projecting `DCN → M1-Thal` |
#
# ### Parameter & Delay Mapping vs. Author `WilsonCowanThalamoCortical`
#
# Because we replace the spiking NEST BG/CB scaffold with deterministic/low-noise mean-field `ExprVm` subnetworks, the corticothalamic Wilson–Cowan parameters and axonal delays are retuned from Gambosi et al.'s `wc_thalamocortical_cereb.py` / `base.py` defaults to place the 4-subnetwork closed loop in a beta-resonant regime:
#
# | Parameter | Author code (`base.py` / `wc_thalamocortical_cereb.py`) | Pure-TVB demo (`gambosi2026.py`) | Reason for retuning |
# |---|---|---|---|
# | `tau_s`, `tau_r` | `10 / 0.25 = 40.0 ms` | **`9.0 ms`, `11.0 ms`** (~4× faster) | Supports fast `~12 Hz` resonance with mean-field BG/CB loop |
# | `beta` | `20.0` | **`5.5`** | Smooths mean-field sigmoid gain |
# | `w_ie` | `-3.0` | **`-2.4`** | Balances E–I stability |
# | `w_rs`, `w_sr` | `-2.0`, `2.0` | **`-0.85`, `1.35`** | Prevents intrathalamic saturation |
# | `w_es`, `w_er` | `0.6`, `0.6` | **`0.45`, `0.45`** | Matched to row-normalized connectome blocks |
# | `I_e`, `I_s`, `I_r` | `-0.35`, `0.085`, `-0.8` | **`-0.05`, `0.45`, `-0.55`** | Keeps nodes in physiological `[-1, 1]` basin |
# | `G` / weights | `G = 6.0` (norm by `126`) | **`G = 0.40`** (row-normalized blocks) | Prevents coupling runaway across dense mouse SC |
# | `nsig` | `1e-4` | **`6e-4 – 1e-3`** | Scaled to softer `beta = 5.5` slope to enter a noisy beta-burst regime rather than a saturated limit cycle |
# | Long-range delays | `v = 2.5 m/s` (mean `6.4 ± 2.9 ms`), `tau_ct = 20.0 ms` clamp | `v = 3.0 mm/ms` (cached HDF5 nonzero median `0.10 ms`, max `35.92 ms`; most nonzero tracts `0.30 mm`), **`8.0 ms` cap** (`tl = min(tl, speed * 8.0)`) | Directly sets the emergent `~12 Hz` closed-loop resonance |
# | Gamma band | `30–60 Hz` in authors' `analyse.py:49` (`EEG_BANDS['Gamma'] = (30, 60)`); manuscript prose cites `30–100 Hz` | **`30–60 Hz`** (exact match to `analyse.py:49` & `0.5–60 Hz` periodic PSD fit range) | Matches reference code (upstream paper/code discrepancy noted) |
# | Non-beta bands (Figs. 4–5) | PD decreases subcortical Delta/Theta & BG/Thal/Pons Gamma; cortical Delta/Theta unchanged | Pure-TVB harmonic structure shifts Delta/Theta/Gamma across subnetworks alongside strong Beta amplification | Driven by retuned mean-field `~12 Hz` fundamental & harmonics |
#
# > **Emergent spectrum caveat:** Within this fast-thalamic, `8 ms`-delay-capped closed loop with moderate additive noise (`nsig = 6e-4 – 1e-3`), PD (`dopa = 0.8`) generates a strong **`~12 Hz`** alpha/low-beta resonance with secondary harmonic content (rather than the `~19–21 Hz` peak of the spiking NEST model), yielding robust multi-fold beta amplification without saturating `STN–M1` PLV at 1.0.
#
# ## References
# - **Gambosi, B., et al. (2026).** *Dopamine Depletion Drives Whole-Brain Oscillatory Disruptions via Cortico–Subcortical Resonance: A Multiscale Model of Parkinson's Disease in Mice.* bioRxiv `10.64898/2026.05.15.725133v2`.
# - **Griffiths, J. D., McIntosh, A. R., & Lefebvre, J. (2020).** *Front. Comput. Neurosci.* 14:113.
# - **Lindahl, M., & Hellgren Kotaleski, J. (2016).** *eNeuro* 3(6).
# - **Oh, S. W., et al. (2014).** *Nature* 508, 207–214 (Allen Mouse Brain Connectivity Atlas).

# %% [markdown]
# ## 1. Load & Inspect the 212-ROI Allen Mouse Connectome
#
# We load the preprocessed bilateral Allen Mouse Brain Connectivity Atlas (`thal_crtx_fix = "wd"`) and inspect matrix shapes, weight ranges, and raw vs. `8 ms`-capped axonal conduction delays at `speed = 3.0 mm/ms`.

# %%
import time
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, monitors
from tvb.simulator.mosaic import NetworkSet, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import gambosi2026 as g26

conn = g26.load_gambosi2026_mouse_connectome()
w = conn["weights"]
tl = conn["tract_lengths"]
speed = float(conn["speed"])
nz_tl = tl[tl > 0]
print(f"Connectome source : {conn['source']}")
print(f"ROIs              : {len(conn['region_labels'])} | weights shape={w.shape}, range=[{w.min():.4f}, {w.max():.4f}]")
print(f"Tract lengths (mm): nonzero min={nz_tl.min():.2f}, median={np.median(nz_tl):.2f}, max={nz_tl.max():.2f}")
print(f"Delays @ {speed:.1f} mm/ms : median={np.median(nz_tl)/speed:.2f} ms, max={nz_tl.max()/speed:.2f} ms (demo caps at 8.0 ms)")
print(f"Key ROI groups    : " + ", ".join(f"{k}={len(conn['group_ids_bilateral'][k])}" for k in g26.KEY_GROUPS))

# %% [markdown]
# ## 2. Build & Verify the 4-Subnetwork Pure-TVB `mosaic` Circuit
#
# We explicitly instantiate all four `ExprVm` models (`GriffithsCorticalWCExpr`, `GriffithsThalamicWCExpr`, `BasalGangliaDopamineMFExpr`, `CerebellarMicrozoneMFExpr`), wrap them in `Subnetwork` objects with `integrators.EulerStochastic` and `monitors.TemporalAverage`, connect them via `intra`/`inter` projections with `Linear` coupling inside a `NetworkSet`, inspect `ns.summary()`, and verify deterministic single-channel (`cvar[0]`) C++ vs. Python `ExprVm` parity (5 ms).

# %%
part = g26._partition_indices(conn)
cx_idx, th_idx = part["cx"], part["th"]
tl_cap = np.minimum(tl, speed * 8.0)

cx_model = g26._cortical_params(conn, cx_idx, G=0.40)
th_model = g26.GriffithsThalamicWCExpr()
bg_model = g26.BasalGangliaDopamineMFExpr(dopa_depl=np.array([0.8]))
cb_model = g26.CerebellarMicrozoneMFExpr()

cx_sn = Subnetwork(
    name="cortex", model=cx_model, nnodes=len(cx_idx), node_indices=cx_idx,
    scheme=g26._make_noise_scheme(0.1, np.array([1.0e-3, 1.0e-3, 0.0]), 11),
    monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0, 1]))],
)
th_sn = Subnetwork(
    name="thalamus", model=th_model, nnodes=len(th_idx), node_indices=th_idx,
    scheme=g26._make_noise_scheme(0.1, np.array([6.0e-4, 6.0e-4, 0.0, 0.0]), 12),
    monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.array([0, 1]))],
)
bg_sn = Subnetwork(
    name="basal_ganglia", model=bg_model, nnodes=2,
    scheme=g26._make_noise_scheme(0.1, np.array([1.0e-3] * 7 + [0.0, 0.0]), 13),
    monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.arange(7))],
)
cb_sn = Subnetwork(
    name="cerebellum", model=cb_model, nnodes=2,
    scheme=g26._make_noise_scheme(0.1, np.array([6.0e-4] * 6), 14),
    monitors=[monitors.TemporalAverage(period=1.0, variables_of_interest=np.arange(6))],
)

w_cc = w[np.ix_(cx_idx, cx_idx)].copy()
w_cc /= np.maximum(w_cc.sum(axis=1, keepdims=True), 1.0)
cx_sn.projections = [intra(cx_sn, "rE", 0, weights=w_cc, lengths=tl_cap[np.ix_(cx_idx, cx_idx)], cv=speed, coupling=Linear(a=1.0))]
w_tt = np.eye(len(th_idx), dtype=np.float64)
l_tt = np.full((len(th_idx), len(th_idx)), speed * 5.0, dtype=np.float64)
th_sn.projections = [
    intra(th_sn, "rR", 1, weights=w_tt, lengths=l_tt, cv=speed, coupling=Linear(a=1.0)),
    intra(th_sn, "rS", 2, weights=w_tt, lengths=l_tt, cv=speed, coupling=Linear(a=1.0)),
]
w_ct = w[np.ix_(th_idx, cx_idx)].copy()
w_ct /= np.maximum(w_ct.sum(axis=1, keepdims=True), 1.0)
w_tc = w[np.ix_(cx_idx, th_idx)].copy()
w_tc /= np.maximum(w_tc.sum(axis=1, keepdims=True), 1.0)
sub_w = g26._build_inter_bg_cb_weights(conn, cx_idx, th_idx, True, True, True)
example_ns = NetworkSet(
    subnets=[cx_sn, th_sn, bg_sn, cb_sn],
    projections=[
        inter(cx_sn, th_sn, "rE", 0, weights=w_ct, lengths=tl_cap[np.ix_(th_idx, cx_idx)], cv=speed, coupling=Linear(a=1.0)),
        inter(th_sn, cx_sn, "rS", 1, weights=w_tc, lengths=tl_cap[np.ix_(cx_idx, th_idx)], cv=speed, coupling=Linear(a=1.0)),
        inter(cx_sn, bg_sn, "rE", 0, weights=sub_w["cx_bg"][0], lengths=sub_w["cx_bg"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(cx_sn, bg_sn, "rE", 1, weights=sub_w["cx_bg"][0], lengths=sub_w["cx_bg"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(bg_sn, th_sn, "SN", 3, weights=sub_w["bg_th"][0], lengths=sub_w["bg_th"][1], cv=speed, coupling=Linear(a=-1.85)),
        inter(cx_sn, cb_sn, "rE", 0, weights=sub_w["cx_cb"][0], lengths=sub_w["cx_cb"][1], cv=speed, coupling=Linear(a=1.0)),
        inter(cb_sn, th_sn, "DCN", 3, weights=sub_w["cb_th"][0], lengths=sub_w["cb_th"][1], cv=speed, coupling=Linear(a=0.45)),
    ],
).configure()
print(example_ns.summary())

parity = g26.verify_exprvm_parity()
print("Deterministic single-channel (cvar[0]) ExprVm C++ vs. Python parity (5 ms):",
      {k: f"{v:.2e}" for k, v in parity.items()})

# %% [markdown]
# ## 3. Baseline Working-Point Check (`dopa = 0.0` vs. `0.8`)
#
# Before launching the full 9-trial × 5-DA-level sweep and virtual loop ablations, we run a quick single-trial diagnostic contrasting physiological (`dopa_depl = 0.0`) and Parkinsonian (`dopa_depl = 0.8`) states and inspect `STN–M1` beta PLV computed via `tvb.analyzers.phase_synchrony.compute_plv`.

# %%
t0_probe = time.perf_counter()
probe_0 = g26._simulate_single_trial(conn, 0.0, True, True, True, 2000.0, 500.0, seed=101)
probe_8 = g26._simulate_single_trial(conn, 0.8, True, True, True, 2000.0, 500.0, seed=102)
c0_probe = g26.compute_beta_connectivity(probe_0["circuit"], fs=1000.0)
c8_probe = g26.compute_beta_connectivity(probe_8["circuit"], fs=1000.0)
print(f"Quick probe ({time.perf_counter() - t0_probe:.2f} s for 2 trials):")
print(f"  Physio (0.0) STN-M1 Beta PLV = {c0_probe['plv'][0, 4]:.3f}, STN std = {probe_0['circuit'][:, 0].std():.4f}")
print(f"  PD     (0.8) STN-M1 Beta PLV = {c8_probe['plv'][0, 4]:.3f}, STN std = {probe_8['circuit'][:, 0].std():.4f}")

# %% [markdown]
# ## 4. Full Dopamine-Depletion Sweep & Virtual Loop Ablations
#
# We now run `n_trials = 9` independent-seed stochastic trials (`2500 ms`, `500 ms` transient discarded) across `dopa_depl ∈ {0.0, 0.1, 0.2, 0.4, 0.8}` plus the virtual structural loop ablations (`All Cortical→BG/CB`, `SNr→Thal`, `DCN→Thal`). All unique `(condition, trial)` runs are dispatched in parallel across a POSIX `fork` worker pool (skipping the redundant parity re-check already run in Section 2).

# %%
t0_study = time.perf_counter()
study = g26.run_gambosi2026_study(conn=conn, n_trials=9, sim_length_ms=2500.0, transient_ms=500.0)
elapsed_s = time.perf_counter() - t0_study
summary = g26.summarize_metrics(study)

_unique_conds = {
    id(c): c
    for c in (
        list(study["intact"].values())
        + list(study["ablations"].values())
        + [study["disconn_physio"], study["disconn_pd"]]
    )
}
total_trials = sum(len(c["trials"]) for c in _unique_conds.values())
print(f"Full study wall time: {elapsed_s:.2f} s ({total_trials} trials × 2.5 s in C++ ExprVm)")
print("PD (0.8) vs. Physio (0.0) % Beta change:",
      {k: f"{v:+.1f}%" for k, v in summary["beta_pct_change_pd_vs_physio"].items()})
print("STN-M1 Beta PLV:", {k: round(v, 3) for k, v in summary["stn_m1_beta_plv"].items()})

# %% [markdown]
# ## Figure 1 — Allen Mouse 212-ROI Connectome & Pure-TVB `mosaic` Architecture
#
# Panel **(a)** shows the post-pruning log-transformed, 99th-percentile-normalized **Allen Mouse Brain Connectivity Atlas** matrix (`212` bilateral ROIs). Panel **(b)** aggregates all 212 regions into 28 bilateral macro-areas. Panel **(c)** summarizes the 4-subnetwork pure-TVB `mosaic` wiring (with flat-bar inhibitory arrow `SNr⊣Thal`), and **(d)** compares stochastic `Physio (0.0)` vs. `PD (0.8)` traces across motor cortex, thalamus, basal ganglia, and deep cerebellar nuclei (simulated with the `8 ms` long-range delay cap noted above).

# %%
fig1 = g26.plot_fig1_mouse_connectome_and_mosaic_circuit(study)
plt.show()

# %% [markdown]
# ## Figure 2 — Main Result 1: Brain-Wide Beta Hypersynchrony & Multi-Band Dysregulation
#
# **Adapted from Gambosi et al.'s `analyse.py`** (differences disclosed: `fmin = 0.5` vs. `1.0 Hz`, `n_freqs = 120` vs. `240`, FFT Gaussian-envelope Morlet PSD approximation, pure-NumPy 2-pass linear `1/f` fit with non-positive slope constraint replacing `FOOOF`, `n = 9` trials matching paper, `2.5 s` vs. `3.5 s`, and **no 3σ outlier removal**). Global Benjamini–Hochberg FDR-corrected Mann–Whitney U tests across all `24` group×band comparisons (`p_min = 2 / C(18, 9) = 0.000041`, so all `*/**/***/****` thresholds are attainable).
#
# > **Spectral structure note:** Because the retuned mean-field closed loop resonates strongly near **`~12 Hz`**, PD (`0.8`) periodic PSDs exhibit a pronounced fundamental at **`~12 Hz`** with secondary harmonic content inside the beta/gamma range (higher noise `nsig = 6e-4 – 1e-3` avoids a razor-sharp limit-cycle comb). Gamma is evaluated over **`30–60 Hz`**, matching the authors' reference `analyse.py:49` (`EEG_BANDS['Gamma'] = (30, 60)`, while manuscript prose cites `30–100 Hz`).

# %%
fig2 = g26.plot_fig2_multiband_dysregulation(study)
plt.show()

# %% [markdown]
# ## Figure 3 — Main Result 2: Dopamine-Depletion Severity Scaling & Subcortical–Cortical Phase-Locking
#
# Increasing focal dopamine depletion solely inside `basal_ganglia` (`0.0 → 0.1 → 0.2 → 0.4 → 0.8`) drives a strong increase in **`Δ% Beta` power** across all 6 macro-areas (symmetric log scale: **linear below `10%`, log at `≥10%`** with explicit ticks), **`Δ Beta PLV`** across the 8-node cortico–subcortical circuit **(g)** (sequential `YlOrRd` scale with numeric cell annotations since all off-diagonal shifts are non-negative), and consistent **STN-referenced beta phase lags ± circular SEM** **(h)**.

# %%
fig3 = g26.plot_fig3_severity_progression_and_resonance(study)
plt.show()

# %% [markdown]
# ## Figure 4 — Main Result 3: Virtual Loop Ablations Isolate Closed-Loop Resonance
#
# We compare intact Parkinsonian dynamics (`dopa = 0.8`) against three virtual structural disconnections via `mosaic.inter`:
# 1. **All Cortical→BG/CB Ablated (`bg_conn = 0`)**: severs **all** `Cortex → Striatum/STN` and `Cortex/Pons → Cerebellum` projections (note: unlike the reference repository's `base.py:348`, which retains the hyperdirect `Cortex → STN` input, here the hyperdirect input is also cut). Beta amplification collapses across `Motor Cortex`, `Thalamus`, and `Cerebellum` (dropping below `1×` in `Cerebellum` because mossy-fiber drive is severed), and `STN–M1` PLV collapses **(e)**.
# 2. **`SNr → Thalamus` Ablated**: retains **`~3.1×` residual local `STN` beta (down from `~4.9×` when intact)**, while `Thalamus`, `Motor Cortex`, and `Cerebellum` collapse to `~1×` baseline — showing that **closed-loop cortico–subcortical resonance** amplifies both cortical and subcortical beta.
# 3. **`DCN → Thalamus` Ablated**: tests the modulatory contribution of the cerebello–thalamo–cortical return pathway.

# %%
fig4 = g26.plot_fig4_virtual_loop_ablations(study)
plt.show()
