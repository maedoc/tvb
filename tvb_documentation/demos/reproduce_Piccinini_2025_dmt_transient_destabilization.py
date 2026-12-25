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
# # Reproducing Piccinini et al. (2025): DMT Transient Destabilization of Whole-Brain Dynamics
#
# **Citation**: Piccinini, J. I., Sanz Perl, Y., Pallavicini, C., Deco, G., Kringelbach, M., Nutt, D.,
# Carhart-Harris, R., Timmermann, C., & Tagliazucchi, E. (2025).
# *Transient destabilization of whole brain dynamics induced by N,N-Dimethyltryptamine (DMT).*
# **Communications Biology**, 8, 409.
# DOI: [10.1038/s42003-025-07576-0](https://doi.org/10.1038/s42003-025-07576-0).
#
# **License Note**: Paper is **CC-BY 4.0**. Upstream data/code from
# [`juanpiccinini/DMT-whole-brain`](https://github.com/juanpiccinini/DMT-whole-brain) has no explicit
# repository `LICENSE` file.
#
# ## Mathematical Formulation
# Each AAL-90 region evolves under the diffusive supercritical Hopf (Stuart–Landau) model with a
# **time-varying pharmacokinetic bifurcation parameter** $a_i(t)$:
#
# $$\dot{z}_i = \big(a_i(t) + i\omega_i - |z_i|^2\big) z_i + G \sum_{j=1}^{90} C_{ij} (z_j - z_i) + F_i(t) + \sigma \xi_i(t),$$
# $$a_i(t) = a_0 - \Delta a \, r_i^{\mathrm{5\text{-}HT}_{2A}} \, \mathrm{pk}(t), \qquad
# \mathrm{pk}(t) = \frac{t_{\mathrm{rel}}}{\beta}\exp\!\left(1 - \frac{t_{\mathrm{rel}}}{\beta}\right), \quad t_{\mathrm{rel}} = \max(t - t_{\mathrm{onset}}, 0).$$
#
# **Unit Conversion**: TVB integrates in milliseconds, so $a$, $\omega$, $G$, $|z|^2$, and $F(t)$ are
# scaled by $10^{-3}$ and `Additive(nsig = 0.5 * σ² * 1e-3)`. An internal clock state variable
# `tau_s` (`dtau_s = 0.001`) tracks simulation time in seconds for crisp `float32` precision inside
# both Python and compiled C++ `ExprVm` bytecode.
#
# ## Paper vs. Demo Scope
# | Aspect | Piccinini et al. (2025) | This Demo |
# |---|---|---|
# | Connectome & empirical targets | AAL-90 `SC`, `FC/FCD_DMT/PCB`, 3 PET 5-HT2A maps | Identical cached `DMT-whole-brain` bundle |
# | Static fit (Fig. 2) | Fine `(G, a)` sweep, `0.01–0.08 Hz` bandpass | Compact `3 × 4` `SupHopf` C++ `nb.sweep` (integrated directly in seconds, `600 s` post-burn-in, `0.01–0.08 Hz` bandpass) + `fcd_ks_distance` |
# | PK destabilization (Figs. 3–5) | `t_final = 1800 s`, `t_onset = 600 s`, uniform `a(t)`, `a_0 = +0.07` (`Δa = 0.0223` DMT / `0.0068` PCB), `F_ext = 0.01`, 15–25 runs | `DmtHopfPK` (`ExprModel.from_equations`), **supercritical `a_0 = +0.07`**, **exact upstream `Δa = 0.0223` (DMT) / `0.0068` (PCB)**, 5-HT2A PET-weighted `a_i(t)`, `180 s` burn-in, `t_onset = 360 s`, on-resonance `f_stim = 0.04 Hz`, `F_ext = 0.01`, 6-seed batched `nb.sweep` (`1580 s`), **envelope reactivity** `RMS(Δr)/RMS(r₀)` |
# | Susceptibility CSV | `df_susceptibility_delta_peak.csv` (`F_ext = 0.01` slice per `analysis_perturbations.py`) | Parsed with stdlib `csv` filtered to `F_ext == 0.01` (no pandas) and compared to simulated $\Delta\chi_{\max}$ |

# %% [markdown]
# ## 1. Load AAL-90 SC, Empirical DMT/PCB Observables & Three 5-HT2A PET Maps

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference

from paper_reproductions import data_utils, piccinini2025 as p25

data = p25.load_piccinini2025_dataset()
sc = data["sc"]
omega = data["omega_rad_s"]
pet_bel = data["pet_beliveau"]
n_nodes = sc.shape[0]
print(
    f"Source: {data['source']} | SC: {sc.shape} (max={sc.max():.3f}) | "
    f"omega: [{omega.min():.3f}, {omega.max():.3f}] rad/s"
)
print(
    f"Empirical sync/meta — DMT: ({data['sync_dmt']:.3f}, {data['meta_dmt']:.3f}) "
    f"| PCB: ({data['sync_pcb']:.3f}, {data['meta_pcb']:.3f})"
)

# %% [markdown]
# ## 2. Static `SupHopf` Calibration Sweep Across `(G, a)` (Fig. 2)
#
# We explicitly construct TVB's stock `models.SupHopf` with diffusive `Difference(a=g)` coupling
# **integrated directly in seconds** (`dt = 0.05 s`, `nsig = 0.5 * σ²`, `simulation_length = 660 s`
# with `60 s` burn-in) so the unscaled cubic term $-|z|^2 z$ matches upstream `template_sim.py`
# units exactly (scaling `a`, `omega`, `G` by `1e-3` without scaling `-|z|^2` would crush the
# limit-cycle radius by $\sqrt{1000}$). We score `600 s` traces after a 2nd-order Butterworth
# **`0.01–0.08 Hz` bandpass filter** (matching upstream `filter_band=(0.01, 0.08)`).

# %%
g_grid = np.array([0.25, 0.50, 0.75], dtype=np.float64)
a_grid = np.array([-0.15, -0.05, 0.02, 0.07], dtype=np.float64)
g_pairs, a_pairs = np.meshgrid(g_grid, a_grid, indexing="ij")
g_flat = g_pairs.ravel()
a_flat = a_pairs.ravel()

sigma = 0.05
nsig_s = np.full((2, n_nodes), 0.5 * (sigma ** 2), dtype=np.float64)
hopf_static = models.SupHopf(
    a=np.full(n_nodes, 0.07, dtype=np.float64),
    omega=omega,
    variables_of_interest=("x", "y"),
)
ctx_static = Subnetwork(
    name="ctx",
    model=hopf_static,
    scheme=integrators.EulerStochastic(
        dt=0.05,
        noise=integrators.noise.Additive(nsig=nsig_s, noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=2.0)],
)
ctx_static.projections = [
    intra(ctx_static, "x", "x", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5)),
    intra(ctx_static, "y", "y", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5)),
]
nets_static = NetworkSet(subnets=[ctx_static]).configure()
a_sweep = np.array([np.full(n_nodes, a_v) for a_v in a_flat], dtype=np.float64)

sw_static = nb.sweep(
    nets_static,
    simulation_length=660.0,
    burn_in_ms=60.0,
    monitor_period_ms=2.0,
    initial_states=[np.full((2, n_nodes, 1), 0.05, dtype=np.float32)],
    seed=42,
    device="cpu",
    **{
        "ctx.a": a_sweep,
        "ctx.intra#0.a": g_flat,
        "ctx.intra#1.a": g_flat,
    },
)
scores = p25.score_static_sweep(
    sw_static.tavg["ctx"], g_grid, a_grid, data["fc_dmt"], data["fcd_dmt_vec"],
    tr_s=2.0, band=(0.01, 0.08),
)
best_i, best_j = np.unravel_index(np.nanargmax(scores["fc_r"]), scores["fc_r"].shape)
print(
    f"Static SupHopf sweep ({sw_static.elapsed:.2f} s) | "
    f"Best FC r={scores['fc_r'][best_i, best_j]:.3f} at G={g_grid[best_i]:.2f}, a={a_grid[best_j]:.2f} | "
    f"min FCD KS={np.nanmin(scores['fcd_ks']):.3f}"
)
fig_cal = p25.plot_static_calibration(g_grid, a_grid, scores, data)
plt.show()

# %% [markdown]
# ## 3. Time-Varying Pharmacokinetic Hopf (`DmtHopfPK`) & Reactivity Analysis (Figs. 3–5)
#
# We construct `DmtHopfPK` via `models.ExprModel.from_equations`, verify Python vs. C++ `ExprVm`
# numerical parity, and run **6-seed batched** (`nb.sweep`) matched unperturbed vs. weakly forced
# (`f_amp = 0.01`, on-resonance `f_stim = 0.04 Hz` inside $\omega / 2\pi \in [0.033, 0.051]\text{ Hz}$)
# trajectories in the **exact upstream supercritical Hopf regime (`a_0 = +0.07`)**:
# - **DMT**: $\Delta a = 0.0223, \beta = 284\text{ s}$ (upstream `kinetic(159, 1, 284)` peak: $+0.07 \to +0.048$)
# - **Placebo**: $\Delta a = 0.0068, \beta = 588\text{ s}$ (upstream `kinetic(65.6, 1, 588)` peak: $+0.07 \to +0.063$)
#
# > **Why envelope reactivity $\chi_{\mathrm{env,rel}}(t) = \mathrm{RMS}(r_{\mathrm{pert}} - r_{\mathrm{base}}) / \mathrm{RMS}(r_{\mathrm{base}})$?**
# > On a supercritical limit cycle ($a_0 = +0.07$), raw waveform differences $x_{\mathrm{pert}} - x_{\mathrm{base}}$
# > are contaminated by neutral phase drift (`O(1)` phase slips on some seeds even at $\Delta a = 0$).
# > Measuring the **instantaneous oscillation envelope** $r(t) = \sqrt{x(t)^2 + y(t)^2}$ removes neutral
# > phase-slip noise while preserving the paper's exact destabilization direction: as DMT drives
# > $a_i(t)$ from `+0.07` *toward* the Hopf bifurcation `0`, envelope reactivity rises sharply above
# > both the no-drug null ($\Delta a = 0$) and Placebo, with positive $\Delta\chi_{\mathrm{env,rel},\max}$
# > across all 90 regions positively correlated with 5-HT2A PET density.
# > Note that the bundled upstream `df_susceptibility_delta_peak.csv` (Panel 4, `+0.56` to `+1.26`) reports a
# > nonzero value even at `F_ext = 0.0`, reflecting a different upstream susceptibility definition/unmatched seeds.

# %%
# Verify Python dfun vs C++ ExprVm parity
r_5ht2a = np.asarray(pet_bel, dtype=np.float64)
a_0_pk = 0.07  # Exact upstream supercritical working point (+0.07 -> +0.048 for DMT)
da_dmt, beta_dmt = 0.0223, 284.0
da_pcb, beta_pcb = 0.0068, 588.0
m_check = p25.build_dmt_hopf_pk_model(omega, r_5ht2a, a_0=a_0_pk, delta_a=da_dmt, beta_s=beta_dmt, t_onset_s=360.0, f_amp=0.01, f_stim_hz=0.04)
x0_chk = np.vstack([np.full((1, n_nodes), 0.1), np.full((1, n_nodes), -0.05), np.full((1, n_nodes), 400.0)])[:, :, None]
diff_vm = data_utils.verify_exprvm_parity(m_check, x0_chk, np.zeros((2, n_nodes, 1)), rtol=1e-4, atol=1e-5)
print(f"DmtHopfPK ExprVm parity max |diff| = {diff_vm:.3e}")


def run_pk_batch(delta_a: float, beta_s: float, f_amp: float, seeds, sim_len_ms: float = 1580000.0, t_onset_s: float = 360.0, f_stim_hz: float = 0.04):
    """Run a batched multi-seed pharmacokinetic Hopf sweep in TVB C++ mosaic returning ``(t_s, x, y)``."""
    mdl = p25.build_dmt_hopf_pk_model(
        omega, r_5ht2a, a_0=a_0_pk, delta_a=delta_a, beta_s=beta_s, t_onset_s=t_onset_s, f_amp=f_amp, f_stim_hz=f_stim_hz,
    )
    sn = Subnetwork(
        name="ctx",
        model=mdl,
        scheme=integrators.EulerStochastic(
            dt=50.0,
            noise=integrators.noise.Additive(nsig=np.array([0.5 * (sigma ** 2) * 1e-3, 0.5 * (sigma ** 2) * 1e-3, 0.0]), noise_seed=42),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=2000.0)],
    )
    sn.projections = [
        intra(sn, "x", "x", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
        intra(sn, "y", "y", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    ic = np.zeros((3, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = 0.05
    ic[1, :, 0] = -0.05
    res = nb.sweep(
        ns, simulation_length=sim_len_ms, monitor_period_ms=2000.0,
        initial_states=[ic], seeds=list(seeds), device="cpu", n_workers=8,
    )
    xy = np.asarray(res.tavg["ctx"][:, :, 0:2, :, 0], dtype=np.float64)
    t_s = np.arange(xy.shape[1], dtype=np.float64) * 2.0
    return t_s, np.hypot(xy[:, :, 0, :], xy[:, :, 1, :])


t_onset_s, burn_in_s, win_s, f_stim_hz = 360.0, 180.0, 120.0, 0.04
seeds_pk = tuple(range(42, 48))
t_s, r_dmt_0 = run_pk_batch(da_dmt, beta_dmt, f_amp=0.0, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, r_dmt_f = run_pk_batch(da_dmt, beta_dmt, f_amp=0.01, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, r_pcb_0 = run_pk_batch(da_pcb, beta_pcb, f_amp=0.0, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, r_pcb_f = run_pk_batch(da_pcb, beta_pcb, f_amp=0.01, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, r_null_0 = run_pk_batch(0.0, beta_dmt, f_amp=0.0, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, r_null_f = run_pk_batch(0.0, beta_dmt, f_amp=0.01, seeds=seeds_pk, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)

keep = t_s >= burn_in_s
chis_dmt, chis_pcb, chis_null = [], [], []
t_win = np.array([])
for i in range(len(seeds_pk)):
    t_win, cd_i = p25.compute_windowed_susceptibility(r_dmt_f[i, keep], r_dmt_0[i, keep], t_s[keep], win_s=win_s, normalize_by_baseline=True)
    _, cp_i = p25.compute_windowed_susceptibility(r_pcb_f[i, keep], r_pcb_0[i, keep], t_s[keep], win_s=win_s, normalize_by_baseline=True)
    _, cn_i = p25.compute_windowed_susceptibility(r_null_f[i, keep], r_null_0[i, keep], t_s[keep], win_s=win_s, normalize_by_baseline=True)
    chis_dmt.append(cd_i)
    chis_pcb.append(cp_i)
    chis_null.append(cn_i)

chi_dmt = np.mean(chis_dmt, axis=0)
chi_pcb = np.mean(chis_pcb, axis=0)
chi_null = np.mean(chis_null, axis=0)
# Restrict bolus_mask to full 120 s windows strictly post-onset (no pre-bolus overlap).
bolus_start_s = t_onset_s + 0.5 * win_s
bolus_end_s = t_onset_s + 720.0
bolus_mask = (t_win >= bolus_start_s) & (t_win <= bolus_end_s)
delta_peak = np.max((chi_dmt - chi_pcb)[bolus_mask], axis=0)
pet_corrs = p25.correlate_with_pet_maps(delta_peak, data)

r_mean = float(np.mean(r_5ht2a))
a_dmt_traj = a_0_pk - da_dmt * r_mean * p25.pk_bolus_envelope(t_s, t_onset_s, beta_dmt)
a_pcb_traj = a_0_pk - da_pcb * r_mean * p25.pk_bolus_envelope(t_s, t_onset_s, beta_pcb)
print(
    f"Null-drug baseline (Δa=0, f={f_stim_hz:.2f} Hz, 6 seeds): χ_env,rel mean range "
    f"[{chi_null.mean(axis=1).min():.4f}, {chi_null.mean(axis=1).max():.4f}]"
)
print(
    f"Bolus peak mean χ_env,rel (6 seeds, a₀={a_0_pk:+.2f}, F_ext=0.01, [{bolus_start_s:.0f}, {bolus_end_s:.0f}] s) — "
    f"DMT: {chi_dmt[bolus_mask].mean(axis=1).max():.4f} | PCB: {chi_pcb[bolus_mask].mean(axis=1).max():.4f} | "
    f"Δχ_env,rel,max range: [{delta_peak.min():+.4f}, {delta_peak.max():+.4f}]"
)
for lbl, (r_val, p_val) in pet_corrs.items():
    print(f"  Δχ_env,rel,max vs. {lbl:20s}: r = {r_val:+.3f} (p = {p_val:.2e})")

fig_pk = p25.plot_transient_destabilization(
    t_s, a_dmt_traj, a_pcb_traj, t_win, chi_dmt, chi_pcb, delta_peak, pet_corrs, data,
    bolus_start_s=bolus_start_s, bolus_end_s=bolus_end_s, f_stim_hz=f_stim_hz,
    a_0=a_0_pk, chi_null=chi_null, n_seeds=len(seeds_pk),
)
plt.show()
