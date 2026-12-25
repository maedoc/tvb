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
# # Reproducing de Palma Aristides et al. (2026): Emergence of Multifrequency Activity in a Laminar Neural Mass Model
#
# **Citation**: de Palma Aristides, R., Clusella, P., Sanchez-Todo, R., Ruffini, G., & García-Ojalvo, J. (2026).
# *Emergence of multifrequency activity in a laminar neural mass model*.
# **PLOS Computational Biology**, 22(4), e1014022.
# DOI: [10.1371/journal.pcbi.1014022](https://doi.org/10.1371/journal.pcbi.1014022).
# **License**: Paper `CC-BY 4.0`; reference code [`dsb-lab/LaNMM`](https://github.com/dsb-lab/LaNMM) `CC0-1.0`.
#
# ## Mathematical Formulation (10-ODE LaNMM)
# The Laminar Neural Mass Model (LaNMM) couples a slow alpha/theta/delta-generating Jansen–Rit-like circuit
# ($P_1$, $SS$, $SST$) with a fast gamma-generating PING-like circuit ($P_2$, $PV$) driven by external inputs $(p_1, p_4)$:
#
# $$\dot{s}_k = z_k, \qquad \dot{z}_k = a_k A_k S_k(v_k) - 2 a_k z_k - a_k^2 s_k, \qquad S_k(v) = \frac{2 r_0}{1 + e^{\rho (v_k^0 - v)}}, \quad k = 0,\dots,4.$$
#
# The pyramidal membrane potentials read $v_{P_1} = C_0 s_1 + C_1 s_2 + C_{10} s_3$ and
# $v_{P_2} = C_5 s_3 + C_6 s_4 + C_{11} s_0$.
#
# **TVB Unit Conversion (`1 s = 1000 ms`)**: Rate constants scale by `1e-3`
# (`a_AMPA = 0.1`, `a_GABAs = 0.05`, `a_GABAf = 0.22`, `r0 = 0.0025`, `p1_tvb = p1 * 1e-3`, `p4_tvb = p4 * 1e-3` ms⁻¹),
# while synaptic gains (`A_AMPA = 3.25`, `A_GABAs = -22.0`, `A_GABAf = -30.0` mV) and thresholds (`va = 6.0`, `vb = 1.0` mV) remain unchanged.
#
# ## Paper vs. Demo Scope
# | Aspect | de Palma Aristides et al. (2026) | This Demo |
# |---|---|---|
# | Equations & constants | 10-ODE Table 1 / `dsb-lab/LaNMM/main/lanmm.py` (`C_7 = C_{PV->P2} = 550` healthy baseline; `C_7 = 300` in Fig. 10b early-AD; `C_2 = 33.7`) | **Exact 10-ODE `ExprModel.from_equations`**, verified vs. `solve_ivp`, using healthy baseline **`C6 = 550.0`** (with `C6 = 300.0` early-AD / upstream `lanmm.py` comparison printed); keeps upstream `C1 = 33.75` vs. Table 1 `33.7` (`0.15%`) |
# | Baseline dynamics | Fig. 4 (`p1 = 200`, `p4 = 90` Hz; `f_P2 ≈ 40 Hz`) | Single-column C++ `mosaic` run + SciPy parity check + Welch PSD & PAC |
# | Parameter space | AUTO-07p + Lyapunov sweep (Fig. 5, 2D map Fig. 7, time series Fig. 8; `p4 > 250 Hz`, Fig. 8 `p4 = 307 Hz`) | High-resolution 48×48 TVB C++ `nb.sweep(..., grid=True)` (2,304 runs) over `p1 ∈ [60, 320]`, `p4 ∈ [20, 340]` Hz with low-amplitude peak masking |
# | CFC quantification | Separate `δ(2–4), θ(4–8), α(8–13)` vs. `γ(30–100 Hz)` MI | `analyzers.spectral` + broadband Tort KL MI (`1–14` vs. `30–80 Hz`) regime map **plus** separate `δ/θ/α` vs. `γ (30–100 Hz)` MI maps (Sec. 3.2) |
# | Cortical extension | Single laminar column (cortical motif) | Optional DK-68 coupled `LaNMM` network (`connectivity_68.zip`) |

# %% [markdown]
# ## 1. Explicit `ExprModel.from_equations` Setup & Single-Column Validation (Fig. 4)
#
# We construct the 10-state-variable `LaNMM` directly with `ExprModel.from_equations`,
# verify C++ `ExprVm` vs. Python `dfun` parity, and simulate the baseline multifrequency regime
# `(p1 = 200 Hz, p4 = 90 Hz)` alongside the exact `scipy.integrate.solve_ivp` reference.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import phase_synchrony, spectral
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import aristides2026 as a26, data_utils

p_sec = a26.LANMM_PARAMS_SEC
lanmm_model = a26.build_lanmm_expr_model(p1_hz=200.0, p4_hz=90.0, ext_scale=0.0)
x0_check = np.zeros((10, 1, 1), dtype=np.float64)
x0_check[:5, 0, 0] = 0.05
parity_err = data_utils.verify_exprvm_parity(lanmm_model, x0_check, np.zeros((1, 1, 1)))
print(f"LaNMM ExprVm parity (1-step C++ vs Python dfun): max|diff| = {parity_err:.2e}")

col_sn = Subnetwork(
    name="col",
    model=lanmm_model,
    scheme=integrators.HeunDeterministic(dt=0.25),
    nnodes=1,
    monitors=[monitors.TemporalAverage(period=1.0)],
)
col_sn.projections = []
sim_col = Simulator(
    nets=NetworkSet(subnets=[col_sn]).configure(),
    simulation_length=8000.0,
    backend="cpp",
).configure()
u0 = np.array([0.05, 0.02, 0.01, 0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
sim_col.run(initial_conditions=[u0.reshape(10, 1, 1).astype(np.float32)])
t_ms, y_col = sim_col.local_results["col"][0]
keep = t_ms >= 2000.0
t_s = np.asarray(t_ms[keep], dtype=np.float64) / 1000.0
s_tvb = np.asarray(y_col[keep, :5, 0, 0], dtype=np.float64)
vp1_tvb, vp2_tvb = a26.compute_pyramidal_potentials(s_tvb)

ref = a26.solve_reference_scipy(p1_hz=200.0, p4_hz=90.0, u0=u0, t_end_s=8.0, fs_hz=1000.0)
f_ref, psd_p1 = spectral.compute_welch_psd(vp1_tvb - vp1_tvb.mean(), 1000.0, nperseg=2048)
_, psd_p2 = spectral.compute_welch_psd(vp2_tvb - vp2_tvb.mean(), 1000.0, nperseg=2048)
fp1_base = float(spectral.compute_peak_frequency(f_ref, psd_p1, band=(1.0, 25.0)))
fp2_base = float(spectral.compute_peak_frequency(f_ref, psd_p2, band=(20.0, 85.0)))
pac_base = a26.compute_pac_modulation_index(vp1_tvb, vp2_tvb, fs_hz=1000.0)
pac_bands = a26.compute_band_pac_mi(vp1_tvb, vp2_tvb, fs_hz=1000.0)
surr_mean, surr_max = a26.compute_pac_surrogate_threshold(vp1_tvb, vp2_tvb, fs_hz=1000.0, n_surr=50, seed=42)
print(
    f"Baseline C6=550 (healthy Table 1 / Fig. 4; p1=200, p4=90 Hz): f_P1 = {fp1_base:.2f} Hz | f_P2 = {fp2_base:.2f} Hz "
    f"(ratio={fp2_base / max(fp1_base, 1e-6):.2f}x) | "
    f"PAC MI (1–14 vs. 30–80 Hz) = {pac_base[0]:.4f} (50-shift null: mean={surr_mean:.4f}, max={surr_max:.4f})"
)
print(
    f"Sec. 3.2 band-specific MI vs. γ(30–100 Hz): "
    f"δ(2–4)={pac_bands['delta']:.4f} | θ(4–8)={pac_bands['theta']:.4f} | α(8–13)={pac_bands['alpha']:.4f}"
)
# Also print early-AD / upstream lanmm.py comparison (Paper Fig. 10b: C_PV->P2 = 300)
ref_ad = a26.solve_reference_scipy(p1_hz=200.0, p4_hz=90.0, u0=u0, t_end_s=8.0, fs_hz=1000.0, c6_override=300.0)
sl_ad = ref_ad["t_s"] >= 2.0
f_ad, psd1_ad = spectral.compute_welch_psd(ref_ad["v_p1"][sl_ad] - ref_ad["v_p1"][sl_ad].mean(), 1000.0, nperseg=2048)
_, psd2_ad = spectral.compute_welch_psd(ref_ad["v_p2"][sl_ad] - ref_ad["v_p2"][sl_ad].mean(), 1000.0, nperseg=2048)
fp1_ad = float(spectral.compute_peak_frequency(f_ad, psd1_ad, band=(1.0, 25.0)))
fp2_ad = float(spectral.compute_peak_frequency(f_ad, psd2_ad, band=(20.0, 85.0)))
print(f"Comparison C6=300 (Fig. 10b early-AD / upstream lanmm.py): f_P1 = {fp1_ad:.2f} Hz | f_P2 = {fp2_ad:.2f} Hz (ratio={fp2_ad / max(fp1_ad, 1e-6):.2f}x)")
fig_1 = a26.plot_single_column_multifrequency(t_s, vp1_tvb, vp2_tvb, ref, 1000.0, pac_base)
plt.show()

# %% [markdown]
# ## 2. 2D `(p1, p4)` Parameter Sweep & Cross-Frequency Regime Map (Figs. 5, 7; Fig. 8 time series)
#
# We run a **48×48** `nb.sweep(..., grid=True)` (2,304 runs) directly in the compiled C++ kernel across external drives
# $p_1 \in [60, 320]\text{ Hz}$ and $p_4 \in [20, 340]\text{ Hz}$ (covering Paper Fig. 7–8's $\varphi_{e2} > 250\text{ Hz}$ domain, e.g. $307\text{ Hz}$ in Fig. 8), measuring $f_{P_2}$ in the gamma band
# `(30, 90) Hz` (to avoid slow $P_1$ feedthrough harmonics near `20–25 Hz`), masking low-amplitude fixed-point
# pixels (`SD < 0.25 mV`, shown in gray) to eliminate spurious peak-frequency outliers, and classifying delta–gamma,
# theta–gamma, and alpha–gamma coupling regimes where broadband Tort KL Modulation Index (`1–14 Hz` vs. `30–80 Hz`) exceeds the
# 30-shift circular surrogate maximum. We also compute the paper Sec. 3.2 separate `δ(2–4)`, `θ(4–8)`, and `α(8–13)` vs. `γ(30–100 Hz)` MI maps.

# %%
p1_vals = np.linspace(60.0, 320.0, 48)
p4_vals = np.linspace(20.0, 340.0, 48)
sw_sn = Subnetwork(
    name="col",
    model=a26.build_lanmm_expr_model(p1_hz=200.0, p4_hz=90.0, ext_scale=0.0),
    scheme=integrators.HeunDeterministic(dt=0.25),
    nnodes=1,
)
sw_sn.projections = []
sw_nets = NetworkSet(subnets=[sw_sn]).configure()
sw_res = nb.sweep(
    sw_nets,
    simulation_length=8000.0,
    burn_in_ms=4000.0,
    monitor="tavg",
    monitor_period_ms=2.0,
    grid=True,
    initial_states=[u0.reshape(10, 1, 1).astype(np.float32)],
    device="cpu",
    **{"col.p1": p1_vals * 1e-3, "col.p4": p4_vals * 1e-3},
)
traces = np.asarray(sw_res.tavg["col"], dtype=np.float64)
fs_sw = 1000.0 / float(np.median(np.diff(sw_res.times)))
summary = a26.summarize_sweep_grid(traces, p1_vals, p4_vals, fs_hz=fs_sw)
counts = {lab: int(np.sum(summary["regime"] == idx)) for idx, lab in enumerate(a26.REGIME_LABELS)}
print(f"nb.sweep ({len(p1_vals) * len(p4_vals)} runs) elapsed: {sw_res.elapsed:.2f} s | traces shape: {traces.shape} | fs={fs_sw:.1f} Hz")
print(f"CFC regime counts: {counts} | max PAC MI (broadband) = {summary['pac_mi'].max():.4f}")
print(
    f"Sec. 3.2 max band MI vs. γ(30–100 Hz): "
    f"δ={summary['mi_delta'].max():.4f} | θ={summary['mi_theta'].max():.4f} | α={summary['mi_alpha'].max():.4f}"
)
fig_2 = a26.plot_parameter_space_maps(summary)
plt.show()
fig_2b = a26.plot_band_pac_maps(summary)
plt.show()

# %% [markdown]
# ## 3. Whole-Brain DK-68 Cortical Extension: Alpha–Gamma Asymmetry
#
# Finally, we embed 68 coupled `LaNMM` laminar columns onto TVB's bundled `connectivity_68.zip`
# (weak heterogeneous long-range excitation via `s0 -> p1`, effective PSP-to-rate gain
# `(A_AMPA / a_AMPA) * 0.12 = 3.9`; note `C7 = 1.0` in `LANMM_PARAMS_SEC` is unity and implicit in `in3`).
# Regions color-coded by `v_P2 >= 30 Hz` (gamma-locked) vs. `< 30 Hz` (beta-locked).

# %%
dk68 = data_utils.load_dk68_connectome(speed_m_s=10.0)
n_ctx = dk68["weights"].shape[0]
rng = np.random.default_rng(42)
p1_vec = (190.0 + 35.0 * rng.standard_normal(n_ctx)) * 1e-3
p4_vec = (90.0 + 18.0 * rng.standard_normal(n_ctx)) * 1e-3
ctx_model = a26.build_lanmm_expr_model(p1_hz=190.0, p4_hz=90.0, ext_scale=1.0)
ctx_model.p1 = p1_vec
ctx_model.p4 = p4_vec
ctx_sn = Subnetwork(
    name="ctx",
    model=ctx_model,
    scheme=integrators.HeunDeterministic(dt=0.5),
    nnodes=n_ctx,
    monitors=[monitors.TemporalAverage(period=2.0)],
)
ctx_sn.projections = [
    intra(
        ctx_sn,
        "s0",
        "s0",
        weights=dk68["weights"],
        lengths=dk68["lengths_mm"],
        cv=10.0,
        coupling=Linear(a=0.12),
    )
]
sim_ctx = Simulator(
    nets=NetworkSet(subnets=[ctx_sn]).configure(),
    simulation_length=6000.0,
    backend="cpp",
).configure()
ic_ctx = np.tile(u0[:, None, None], (1, n_ctx, 1)).astype(np.float32)
ic_ctx[:5] += (0.01 * rng.standard_normal((5, n_ctx, 1))).astype(np.float32)
sim_ctx.run(initial_conditions=[ic_ctx])
t_c_ms, y_ctx = sim_ctx.local_results["ctx"][0]
keep_c = t_c_ms >= 2000.0
t_c_s = np.asarray(t_c_ms[keep_c], dtype=np.float64) / 1000.0
s_ctx = np.asarray(y_ctx[keep_c, :5, :, 0], dtype=np.float64)
vp1_ctx, vp2_ctx = a26.compute_pyramidal_potentials(np.swapaxes(s_ctx, 1, 2))

freqs_c, psd1_c = spectral.compute_welch_psd(vp1_ctx - vp1_ctx.mean(axis=0), 500.0, nperseg=1024, axis=0)
_, psd2_c = spectral.compute_welch_psd(vp2_ctx - vp2_ctx.mean(axis=0), 500.0, nperseg=1024, axis=0)
pk1_nodes = spectral.compute_peak_frequency(freqs_c, psd1_c, band=(2.0, 20.0), axis=0)
pk2_nodes = spectral.compute_peak_frequency(freqs_c, psd2_c, band=(20.0, 75.0), axis=0)
r_alpha, syn_a, meta_a = phase_synchrony.compute_kuramoto_order(vp1_ctx, fs=500.0, band=(7.0, 14.0), axis=0)
r_gamma, syn_g, meta_g = phase_synchrony.compute_kuramoto_order(vp2_ctx, fs=500.0, band=(28.0, 60.0), axis=0)
print(
    f"DK-68 LaNMM: median f_P1={np.median(pk1_nodes):.2f} Hz (R={syn_a:.3f}, meta={meta_a:.3f}) "
    f"| median f_P2={np.median(pk2_nodes):.2f} Hz (R={syn_g:.3f}, meta={meta_g:.3f})"
)
fig_3 = a26.plot_coupled_column_asymmetry(
    freqs_c, psd1_c.mean(axis=1), psd2_c.mean(axis=1), r_alpha, r_gamma, t_c_s, pk1_nodes, pk2_nodes
)
plt.show()
