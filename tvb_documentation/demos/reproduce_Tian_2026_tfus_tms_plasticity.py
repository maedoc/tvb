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
# > **BCM Metaplasticity Intuition (`cTB-TMS-40s → 80s` flip)**: Brief `cTB-TMS-40s` holds dendritic $[\mathrm{Ca}^{2+}]$ predominantly inside the intermediate LTD band ($\theta_d = 0.20\ \mu\text{M} < [\mathrm{Ca}^{2+}] < \theta_p = 0.336\ \mu\text{M}$), pulling $\tilde{\nu}_{ee}$ downward. Extending to `80 s` drives cumulative NMDA conductance / calcium excursions above $\theta_p$, flipping $\Delta\nu_{ee}$ from LTD (`-5.19%`) to LTP (`+8.55%`).
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`CaDPCorticothalamicPopExpr`**: Custom C++ `ExprVm` model (`default_compensated_f32=True`, `accum_mode="auto"` enabling Kahan/Neumaier compensated float32) in natural `mV / μM / mV·s` units with **29 state variables** per population, using `double`-backed `t` and `time_mod(period_ms, onset_ms)` opcodes for exact sub-millisecond TMS/TUS pulse timing.
# - **Deterministic thalamic drive & `[Ca2+] >= 0` floor**: Matching the reference mean-field setup, `thalamus_s` receives constant DC drive `noise_mean = 0.48` integrated with `RungeKutta4thOrderDeterministic` (no stochastic noise). Between pulses, `V_soma` briefly exceeds `V_r = 195 mV` (`H_soma < 0`), so `Ca_k` is floored non-negatively via `max(dCa_raw_k, -Ca_k / 0.0001)` (producing the flat zero plateaus visible in Supp. Fig. S2).
# - **4-subnetwork `mosaic` circuit**: `cortex_e`, `cortex_i`, `thalamus_s`, `thalamus_r` wired by 10 `intra()`/`inter()` projections carrying each presynaptic population's damped axonal firing field $\phi_b(t)$ (state index `26`) into postsynaptic slots `cvar = [0, 7, 14]` (`V_1, V_2, V_3`).
#
# > **Paper Table S1 Typos & Validation Disclosures**:
# > - **Table S1 typographical discrepancies**: Compared to the reference code, Table S1 lists mismatched magnitudes/signs for $z$ (`z_rate = 0.01 s⁻¹`), $B_0$ (`0.030`), $x_2, y_2$ (`40.0 μM⁻¹`), $\nu_{0,ee}$ (`1.200 mV·s`), and **$\nu_{0,sr}$** (listed as positive `+1.2 mM` in Table S1 even though $r \to s$ is inhibitory with $\nu_{\max,sr} = -10$; `POP_SPECS` correctly uses `-1.222`).
# > - **`rTMS-20Hz-30s` sign discrepancy**: Empirical literature and Tian et al. Fig. 2d report LTP for `rTMS-20Hz-30s`. Under this deterministic mean-field parameter set (with 0-based `t_ms` clock fix, `dt = 0.05 ms`, and exact `sim.snapshot()["states"]` 3-phase handoff), `rTMS-20Hz-30s` remains mild LTD at `post_s = 250 s` (`-2.73%`), sitting just below LTP breakeven.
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
# We run all 11 core protocols in parallel via the compiled C++ `Simulator` backend (`run_suite_parallel()`, single LPT-scheduled fork pool), each preceded by a `5 s` unstimulated warm-up that hands off settled fast states while resetting slow plasticity states. Using exact 29-state `sim.snapshot()["states"]` split-phase handoff (replacing smoothed `TemporalAverage` midpoints), unstimulated pre-/post-stimulation intervals integrate at `dt = 1.0 ms`, while stimulation plus a `2 s` cooldown tail run at full resolution. `rTMS-20Hz-30s` uses `dt = 0.05 ms` (10 RK4 steps per `0.5 ms` pulse) so peak Ca²⁺ is cleanly resolved alongside Wave-1's 0-based `t_ms` clock fix (note: deterministic mean-field `rTMS-20Hz-30s` still sits just below LTP breakeven at `-2.73%` vs empirical `+`), and `30Hz-TUS` uses commensurate `dt = 1/30 ms` (`1000` steps/period, `100` steps/pulse, `60` steps/`500 Hz` carrier cycle) to eliminate discrete-step aliasing. In panel `e`, the paper's Fig. 2e model-prediction bar is **30 Hz** (the 2, 5, and 10 Hz bars are empirical from Zeng et al. 2024; the caption states "The 30 Hz result is a model prediction, as no corresponding experimental data are available"), so this demo's `30Hz-TUS` (`+7.55%`, no empirical data) directly matches that prediction bar; our Fig. 4c separately evaluates `20 Hz` at `+23.9%`. Note also that the 10 Hz TUS quantitative dip is under-reproduced: the model gives `+30.07%` vs. the empirical `+21%` (Zeng 2024), i.e. the model's 10 Hz response is only weakly reduced relative to 5 Hz (`+31.24%`), whereas the paper reports a clearer PRF-dependent weakening away from 5 Hz; the 2 Hz dip (`+6.16%` vs. empirical `+18%`) is strongly reproduced. Missing Fung & Robinson (2014) TUS bars are hatched `N/A` consistently across panels `b, c, e`, and panel `d` annotates expected empirical signs (`−, +, −, +`).

# %%
protos, s2_protos, sweeps = tn.run_suite_parallel()
for name, d in protos.items():
    print(f"  {name:16s} | Δν_ee = {d['pct_change']:+7.2f}% | post = {int(d['post_s'])}s | backend = {d['backend']}")
fig_2 = tn.plot_fig2_bars(protos)
plt.show()

fig_3e = tn.plot_fig3e_mechanistic(protos)
plt.show()

fig_s2 = tn.plot_supp_s2_zoom(s2_protos)
plt.show()

fig_s3 = tn.plot_supp_s3_full_traces(protos)
plt.show()

# %% [markdown]
# ## 5. Five TUS Parameter Sweep Predictions (Fig. 4a–e, `post = 200 s`)
#
# - **Panel `a` (Amplitude)**: Matches paper Fig. 4a by placing the red star at the model's default $A_u = 10.72$, the **purple star at the Zeng et al. (2024) empirical effect (`+39%` at $A_u = 10.72$)**, and a small triangle at the high-amplitude LTD minimum ($A_u = 80$), displayed on a **log-scale x-axis** so the low-amplitude LTP peak is clearly resolved.
# - **Panel `c` (PRF dip at `30 Hz` & rebound at `50 Hz`)**: Using commensurate `dt = 1/30 ms` for `PRF = 30 Hz` (eliminating `dt = 0.1 ms` step aliasing, where `t_prf/dt = 333.33`) yields a strong dip (`+5.33%` at `1/30 ms`, vs. `+4.22%` at `1/15 ms` and `+4.25%` aliased at `0.1 ms`; neighbors `20 Hz = +23.86%`, `50 Hz = +20.34%`). This confirms the `30 Hz` dip is a genuine deterministic carrier-beating effect (`pw = 3.333 ms = 5/3` cycles of the `500 Hz` carrier, shifting phase by `2π/3` across consecutive pulses). At `50 Hz` and `10%` duty cycle, `pw = 2 ms` is exactly 1 cycle of the `500 Hz` carrier, violating the paper's `N ≫ 1` cycle-averaging assumption (Eq. 23).
# - **Sparser Fig. 4c/d sweep grids vs. paper**: Panel `c` omits `15, 25, 35, 40, 45 Hz` (so the paper's `25/45 Hz` double-dip structure is not resolved), and panel `d` omits `1%` and `30%` DC and drops to `~-0.2%` (`-0.22%`) at `2% DC`. In panel `e` (8 s fixed ON-energy), the significant duty-cycle regression is attributed to **paper Fig. 4e**, which is fitted starting from `5%` duty cycle and reports `p = 2.5e-4 < 0.001`; accordingly, the dashed fit in our panel `e` is restricted to `DC ≥ 5%` (the `2%` point is excluded, 8 of 9 points fitted), matching the paper. The paper's Fig. 4d reports no linear fit.

# %%
fig_4 = tn.plot_fig4_sweeps(sweeps)
plt.show()
