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
# > **BCM Metaplasticity Intuition (`cTB-TMS-40s → 80s` flip)**: Brief `cTB-TMS-40s` holds dendritic $[\mathrm{Ca}^{2+}]$ predominantly inside the intermediate LTD band ($\theta_d = 0.20\ \mu\text{M} < [\mathrm{Ca}^{2+}] < \theta_p = 0.336\ \mu\text{M}$), pulling the target weight $\tilde{\nu}_{ee}$ downward. Extending the same protocol to `80 s` allows the sliding BCM threshold / NMDA conductance $g_{\text{NMDA}}$ and intracellular calcium accumulation to cross into the high-calcium LTP regime ($[\mathrm{Ca}^{2+}] > \theta_p$), flipping $\Delta\nu_{ee}$ from LTD (`-4.9%`) to LTP (`+7.3%`).
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`CaDPCorticothalamicPopExpr`**: Custom C++ `ExprVm` model (`default_compensated_f32=True`, `accum_mode="auto"` activating Kahan/Neumaier compensated float32) in natural `mV / μM / mV·s` units with **29 state variables** per population: 3 dendritic channels × 7 variables (`V_k, W_k, dnutil_k, dnu_k, vnu_k, gNMDA_k, Ca_k`), stimulation/noise filter pairs (`Vx, Wx, Vw, Ww`), glutamate (`glu`), damped axonal firing field (`phi, dphi`), and local clock (`t_sec`, retained for NumPy `dfun` parity while C++ pulse timing uses exact `double`-backed `t` and `time_mod(period_ms, onset_ms)` opcodes).
# - **4-subnetwork `mosaic` circuit**: `cortex_e`, `cortex_i`, `thalamus_s`, `thalamus_r` wired by 10 `intra()`/`inter()` projections carrying each presynaptic population's damped axonal firing field $\phi_b(t)$ (state index `26`) into the postsynaptic dendritic voltage slots `cvar = [0, 7, 14]` (`V_1, V_2, V_3`).
# - **Warm-up handoff**: `run_protocol` runs a 5 s unstimulated warm-up and carries the settled fast variables (`V_k, W_k, Vx, Wx, Vw, Ww, glu, phi, dphi`) forward while resetting slow plasticity states (`dnutil, dnu, vnu, gNMDA, Ca, t_sec`) to baseline.
#
# > **Paper Table S1 Typos & Phase 1 `float32` Precision Upgrade**:
# > - **Table S1 typographical discrepancies**: Compared to the authors' reference simulation code (Fung & Robinson 2014 / Tian et al. 2026), Table S1 lists mismatched parameter magnitudes/signs for the plasticity filter rate $z$ (`z_rate = 0.01 s⁻¹`), glutamate sigmoid slope $B_0$ (`0.030`), plasticity sigmoid steepness $x_2, y_2$ (`40.0 μM⁻¹`), and baseline excitatory weight $\nu_{0,ee}$ (`1.200 mV·s`). We use the dynamically consistent code values matching Fig. 2–4.
# > - **Eliminated `float32` timing & stalling artifacts**: With TVB's Phase 1 backend upgrades—(1) `double`-backed `t` and `time_mod(period_ms, onset_ms)` opcodes inside `ExprVm` (operating in milliseconds where `pulse_w_ms = 0.5 ms` is exact in IEEE-754 float32), and (2) `accum_mode="auto"` enabling Kahan/Neumaier compensated float32 via `default_compensated_f32 = True`—both previous artifacts are resolved at `dt = 0.1 ms`: pulse-edge rounding errors drop from 40–68% of pulses to `0 / 3,000` across `cTB-TMS-80s`, `iTB-TMS-200s`, `rTMS-1Hz-600s`, and `rTMS-20Hz-30s` (flipping `rTMS-1Hz-600s` from `+1.13%` to `-0.82%`, matching physiological LTD), and slow-variable increments to `dnu_1` / `dnutil_1` integrate smoothly past `t = 500–590 s` with no piecewise-linear kinks or flat plateaus (verified smooth turnover in `cTB-TMS-80s`: `d(ν_ee)/dt` crosses smoothly through `+4.88e-7 s⁻¹` at `t = 500–510 s` to `-4.09e-5 s⁻¹` at `t = 575–585 s`). Note that in this model parameter set, `rTMS-20Hz-30s` also yields mild LTD (`-3.75%`) due to the brief post-pulse crossing of the LTD calcium band.

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, tian2026 as tn

m = tn.CaDPCorticothalamicPopExpr()
x0 = tn._initial_pop_state("cortex_e", t_sec=0.0).astype(np.float64)
diff = data_utils.verify_exprvm_parity(m, x0, np.zeros((3, 1)))
print(f"CaDPCorticothalamicPopExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# %% [markdown]
# ## 1. Stimulus Waveforms & Equal-Energy Mapping (Fig. 1)

# %%
fig_1 = tn.plot_fig1_waveforms()
plt.show()

# %% [markdown]
# ## 2. Calcium-Control $\Omega([\mathrm{Ca}^{2+}])$ Function (Fig. 3c & Supp. Fig. S1)

# %%
fig_3c = tn.plot_fig3c_omega()
plt.show()

# %%
fig_s1 = tn.plot_supp_s1_omega()
plt.show()

# %% [markdown]
# ## 3. Core TUS & TMS Protocols (Figs. 2b–e, 3e, Supp. Figs. S2 & S3)

# %%
protos = tn.run_core_protocols()
for name, d in protos.items():
    print(f"  {name:16s} | Δν_ee = {d['pct_change']:+7.2f}% | post = {int(d['post_s'])}s | backend = {d['backend']}")
fig_2 = tn.plot_fig2_bars(protos)
plt.show()

# %%
fig_3e = tn.plot_fig3e_mechanistic(protos)
plt.show()

# %%
s2_protos = tn.run_supp_s2_highres()
fig_s2 = tn.plot_supp_s2_zoom(s2_protos)
plt.show()

# %%
fig_s3 = tn.plot_supp_s3_full_traces(protos)
plt.show()

# %% [markdown]
# ## 4. Five TUS Parameter Sweep Predictions (Fig. 4a–e)

# %%
sweeps = tn.run_fig4_tus_sweeps()
fig_4 = tn.plot_fig4_sweeps(sweeps)
plt.show()
