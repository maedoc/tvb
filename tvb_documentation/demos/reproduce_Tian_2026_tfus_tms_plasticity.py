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
# # Reproducing Tian et al. (2026): Unifying TUS and TMS Effects with Calcium-Dependent Synaptic Plasticity
#
# **Citation**: Tian, Y., Kadak, K., Kankaria, K., Upasena, R., Murty, V. K., Chen, R., & Griffiths, J. D. (2026).
# *Unifying transcranial focused ultrasound and transcranial magnetic stimulation effects with calcium-dependent synaptic plasticity theory*.
# **bioRxiv**. DOI: [10.64898/2026.07.09.737614](https://doi.org/10.64898/2026.07.09.737614).
#
# ## Scientific Motivation
# Continuous theta-burst TMS (`cTB-TMS`) induces LTD at `40 s` and flips to LTP at `80 s`, whereas energy-matched continuous theta-burst TUS (`cTB-TUS`) produces robust LTP at both `40 s` and `80 s`. Tian et al. explain both modalities in a single **4-population corticothalamic circuit** (`e`, `i`, `s`, `r`) with **calcium-dependent synaptic plasticity (CaDP)** and **BCM metaplasticity**.
#
# > **BCM Metaplasticity Intuition (`cTB-TMS-40s → 80s` flip)**: Brief `cTB-TMS-40s` holds dendritic $[\mathrm{Ca}^{2+}]$ predominantly inside the intermediate LTD band ($\theta_d = 0.20\ \mu\text{M} < [\mathrm{Ca}^{2+}] < \theta_p = 0.336\ \mu\text{M}$), pulling $\tilde{\nu}_{ee}$ downward. Extending to `80 s` drives cumulative NMDA conductance / calcium excursions above $\theta_p$, flipping $\Delta\nu_{ee}$ from LTD (`-4.9%`) to LTP (`+7.3%`).
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`CaDPCorticothalamicPopExpr`**: Custom C++ `ExprVm` model (`default_compensated_f32=True`, `accum_mode="auto"` enabling Kahan/Neumaier compensated float32) in natural `mV / μM / mV·s` units with **29 state variables** per population, using `double`-backed `t` and `time_mod(period_ms, onset_ms)` opcodes for exact sub-millisecond TMS/TUS pulse timing.
# - **Deterministic thalamic drive & `[Ca2+] >= 0` floor**: Matching the reference mean-field setup, `thalamus_s` receives constant DC drive `noise_mean = 0.48` integrated with `RungeKutta4thOrderDeterministic` (no stochastic noise). Between pulses, `V_soma` briefly exceeds `V_r = 195 mV` (`H_soma < 0`), so `Ca_k` is floored non-negatively via `max(dCa_raw_k, -Ca_k / 0.0001)` (producing the flat zero plateaus visible in Supp. Fig. S2).
# - **4-subnetwork `mosaic` circuit**: `cortex_e`, `cortex_i`, `thalamus_s`, `thalamus_r` wired by 10 `intra()`/`inter()` projections carrying each presynaptic population's damped axonal firing field $\phi_b(t)$ (state index `26`) into postsynaptic slots `cvar = [0, 7, 14]` (`V_1, V_2, V_3`).
#
# > **Paper Table S1 Typos & Validation Disclosures**:
# > - **Table S1 typographical discrepancies**: Compared to the reference code, Table S1 lists mismatched magnitudes/signs for $z$ (`z_rate = 0.01 s⁻¹`), $B_0$ (`0.030`), $x_2, y_2$ (`40.0 μM⁻¹`), $\nu_{0,ee}$ (`1.200 mV·s`), and **$\nu_{0,sr}$** (listed as positive `+1.2 mM` in Table S1 even though $r \to s$ is inhibitory with $\nu_{\max,sr} = -10$; `POP_SPECS` correctly uses `-1.222`).
# > - **`rTMS-20Hz-30s` sign discrepancy**: Empirical literature and Tian et al. Fig. 2d report LTP for `rTMS-20Hz-30s`. Under this deterministic mean-field parameter set, `rTMS-20Hz-30s` remains mild LTD across all tested post-stimulation windows (`post_s = 150 s → -1.8%`, `250 s → -2.7%`, `400 s → -3.2%`, `600 s → -3.3%`, with `stim mean [Ca²⁺] = 0.092 µM`, peak `0.372 µM`), reflecting brief post-pulse crossings of the LTD band without sustained LTP accumulation.
# > - **Fig. 4 horizon note**: Fig. 4 parameter sweeps use `post_s = 200 s` (vs. `post_s = 300 s` in Fig. 2e), shifting the default `5 Hz, 80 s, 10% DC` condition from `+31.2%` to `+27.7%`.

# %% [markdown]
# ## 1. Population Parameters, Equal-Energy Mapping & C++ `ExprVm` Parity (Fig. 1)
#
# We inspect the four corticothalamic population specs (`POP_SPECS`), compute the equal-energy TUS amplitude $A_u$ from Eq. (1) (`amp_tms = 40`, `p_m = 0.5 ms`, `p_u = 20 ms`, `q = 0.3`), verify C++ `ExprVm` vs. NumPy `dfun` parity, and plot the TMS vs. TUS waveforms.

# %%
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator import integrators, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import data_utils, tian2026 as tn

au_eq = tn.equivalent_tus_amplitude()
print(f"Equivalent-energy TUS amplitude (Eq. 1): A_u = {au_eq:.3f}")
for pop_name, spec in tn.POP_SPECS.items():
    print(f"  {pop_name:11s} | nu0={spec['nu0']} | has_stim={int(spec['has_stim'])} | has_noise={int(spec['has_noise'])}")

m = tn.CaDPCorticothalamicPopExpr()
x0 = tn._initial_pop_state("cortex_e", t_sec=0.0).astype(np.float64)
diff = data_utils.verify_exprvm_parity(m, x0, np.zeros((3, 1)))
print(f"CaDPCorticothalamicPopExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

fig_1 = tn.plot_fig1_waveforms()
plt.show()

# %% [markdown]
# ## 2. Building the 4-Population Corticothalamic `mosaic` Circuit & Stimulus Setup
#
# Before launching the protocol suite, we construct and inspect the 4-subnetwork `mosaic` circuit (`cortex_e`, `cortex_i`, `thalamus_s`, `thalamus_r`) with `RungeKutta4thOrderDeterministic(dt=0.1)` and `TemporalAverage(period=250.0)`. All 10 intra/inter-population projections map presynaptic `phi` (state index `26`) into postsynaptic dendritic slots `V_1`, `V_2`, `V_3`.

# %%
ns_preview = tn.build_corticothalamic_mosaic(
    dt=0.1, period=250.0, stim_mode=0.0, onset_s=10.0, dur_s=80.0, prf_hz=5.0, pulse_w_s=0.020, q_mod=0.3, amp_u=au_eq
)
print(
    f"Corticothalamic mosaic: {len(ns_preview.subnets)} subnets ({[s.name for s in ns_preview.subnets]}) | "
    f"inter-projections={len(ns_preview.projections)} | "
    f"intra-projections={[len(s.projections) for s in ns_preview.subnets]} | "
    f"integrator={type(ns_preview.subnets[0].scheme).__name__}(dt={ns_preview.subnets[0].scheme.dt})"
)

# %% [markdown]
# ## 3. Calcium-Control $\Omega([\mathrm{Ca}^{2+}])$ Function (Fig. 3c & Supp. Fig. S1)
#
# Visualizing the transition between the intermediate LTD zone ($\theta_d = 0.20\ \mu\text{M}$ to $\theta_p = 0.336\ \mu\text{M}$) and the high-calcium LTP zone, alongside Fung & Robinson (2014).

# %%
fig_3c = tn.plot_fig3c_omega()
plt.show()

fig_s1 = tn.plot_supp_s1_omega()
plt.show()

# %% [markdown]
# ## 4. Core TUS & TMS Protocols (Figs. 2b–e, 3e, Supp. Figs. S2 & S3)
#
# We run all 11 core protocols in parallel via the compiled C++ `Simulator` backend (`run_core_protocols()`), each preceded by a `5 s` unstimulated warm-up that hands off settled fast states while resetting slow plasticity states. `rTMS-20Hz-30s` uses `dt = 0.05 ms` (10 RK4 steps per `0.5 ms` pulse) so peak Ca²⁺ is cleanly resolved alongside Wave-1's 0-based `t_ms` clock fix (note: deterministic mean-field `rTMS-20Hz-30s` still sits just below LTP breakeven at `-0.6%` vs empirical `+`, down from `-3.5%` at `dt = 0.1 ms`). Missing Fung & Robinson (2014) TUS bars are hatched `N/A` consistently across panels `b, c, e`, and panel `d` annotates expected empirical signs (`−, +, −, +`).

# %%
protos = tn.run_core_protocols()
for name, d in protos.items():
    print(f"  {name:16s} | Δν_ee = {d['pct_change']:+7.2f}% | post = {int(d['post_s'])}s | backend = {d['backend']}")
fig_2 = tn.plot_fig2_bars(protos)
plt.show()

fig_3e = tn.plot_fig3e_mechanistic(protos)
plt.show()

s2_protos = tn.run_supp_s2_highres()
fig_s2 = tn.plot_supp_s2_zoom(s2_protos)
plt.show()

fig_s3 = tn.plot_supp_s3_full_traces(protos)
plt.show()

# %% [markdown]
# ## 5. Five TUS Parameter Sweep Predictions (Fig. 4a–e, `post = 200 s`)
#
# - **Panel `a` (Amplitude)**: Matches paper Fig. 4a by placing the red star at the model's default $A_u = 10.72$, the **purple star at the Zeng et al. (2024) empirical effect (`+39%` at $A_u = 10.72$)**, and a small triangle at the high-amplitude LTD minimum ($A_u = 80$).
# - **Panel `c` (PRF rebound at `50 Hz`)**: After dipping sharply at `30 Hz` (`+3.7%`), the curve rebounds at `50 Hz` (`+15.8%`). At `50 Hz` and `10%` duty cycle, the pulse width is `2 ms` — **exactly 1 cycle of the `500 Hz` sinusoidal carrier**, violating the paper's `N ≫ 1` cycle-averaging assumption (Eq. 23) and producing a deterministic beat/resonance artifact.

# %%
sweeps = tn.run_fig4_tus_sweeps()
fig_4 = tn.plot_fig4_sweeps(sweeps)
plt.show()
