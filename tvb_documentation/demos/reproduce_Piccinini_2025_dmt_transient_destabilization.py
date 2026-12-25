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
# | Static fit (Fig. 2) | Fine `(G, a)` sweep | Compact `3 × 4` `SupHopf` C++ `nb.sweep` + `fcd_ks_distance` |
# | PK destabilization (Figs. 3–5) | `t_final = 1800 s`, `t_onset = 600 s`, uniform `a(t)`, `a_0 = +0.07`, `F_ext = 0.01`, 15–25 runs | `DmtHopfPK` (`ExprModel.from_equations`), **5-HT2A PET-weighted `a_i(t)`**, subcritical **`a_0 = -0.02`** (disclosed divergence vs. `+0.07`), `180 s` burn-in, `t_onset = 360 s`, off-resonance `f_stim = 0.10 Hz`, `F_ext = 0.01`, 4-seed average (`1580 s`), pure post-onset bolus `[420, 1080] s` (`[t_onset + win/2, t_onset + 720]`) |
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
# We explicitly construct TVB's stock `models.SupHopf` with diffusive `Difference(a=g*1e-3)` coupling
# and evaluate FC correlation and `fcd_ks_distance` across a `3 × 4` `(G, a)` grid using `nb.sweep`.
# Because this fast demo scores raw `SupHopf` `x` over `280 s` (without Balloon–Windkessel BOLD
# convolution or narrowband envelope filtering), baseline FC `r` stays low and FCD KS spans a narrow range.

# %%
g_grid = np.array([0.25, 0.50, 0.75], dtype=np.float64)
a_grid = np.array([-0.15, -0.05, 0.02, 0.07], dtype=np.float64)
g_pairs, a_pairs = np.meshgrid(g_grid, a_grid, indexing="ij")
g_flat = g_pairs.ravel()
a_flat = a_pairs.ravel()

sigma = 0.05
nsig_tvb = np.full((2, n_nodes), 0.5 * (sigma ** 2) * 1e-3, dtype=np.float64)
hopf_static = models.SupHopf(
    a=np.full(n_nodes, 0.07 * 1e-3, dtype=np.float64),
    omega=omega * 1e-3,
    variables_of_interest=("x", "y"),
)
ctx_static = Subnetwork(
    name="ctx",
    model=hopf_static,
    scheme=integrators.EulerStochastic(
        dt=50.0,
        noise=integrators.noise.Additive(nsig=nsig_tvb, noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=2000.0)],
)
ctx_static.projections = [
    intra(ctx_static, "x", "x", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
    intra(ctx_static, "y", "y", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
]
nets_static = NetworkSet(subnets=[ctx_static]).configure()
a_sweep = np.array([np.full(n_nodes, a_v * 1e-3) for a_v in a_flat], dtype=np.float64)

sw_static = nb.sweep(
    nets_static,
    simulation_length=320000.0,
    burn_in_ms=40000.0,
    monitor_period_ms=2000.0,
    initial_states=[np.full((2, n_nodes, 1), 0.05, dtype=np.float32)],
    seed=42,
    device="cpu",
    **{
        "ctx.a": a_sweep,
        "ctx.intra#0.a": g_flat * 1e-3,
        "ctx.intra#1.a": g_flat * 1e-3,
    },
)
scores = p25.score_static_sweep(sw_static.tavg["ctx"], g_grid, a_grid, data["fc_dmt"], data["fcd_dmt_vec"])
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
# numerical parity, and run **4-seed averaged** matched unperturbed vs. weakly forced (`f_amp = 0.01`, matching
# upstream `analysis_perturbations.py`) trajectories for **DMT** ($\Delta a = 0.022, \beta = 284\text{ s}$) and
# **Placebo** ($\Delta a = 0.007, \beta = 588\text{ s}$) using **5-HT2A PET-weighted** bifurcation shifts
# $a_i(t) = -0.02 - \Delta a \cdot r_i^{\mathrm{5\text{-}HT}_{2A}} \cdot \mathrm{pk}(t)$.
#
# > **Subcritical working point, off-resonance forcing, burn-in & normalization note**: Driving upstream
# > supercritical $a_0 = +0.07$ oscillators triggers `O(1.5–2.0)` stochastic phase-slips even at $\Delta a = 0$
# > (at `f_stim = 0.04 Hz` on-resonance and on some seeds even at `0.10 Hz`). Shifting to subcritical
# > **`a_0 = -0.02`** (disclosed divergence from upstream `+0.07`) with `180 s` burn-in (`t_onset = 360 s`,
# > `sim_len = 1580 s`), off-resonance `f_stim = 0.10 Hz`, and full post-onset windows `[420, 1080] s` keeps
# > the $\Delta a = 0$ null flat across seeds while yielding **strictly positive $\Delta\chi_{\mathrm{rel},\max}$**
# > aligned with 5-HT2A PET maps. **Important mechanistic divergence**: at subcritical $a_0 = -0.02$,
# > subtracting $\Delta a \cdot r_i^{\mathrm{5\text{-}HT}_{2A}} \cdot \mathrm{pk}(t)$ drives $a_i(t)$ from `-0.02`
# > down to `-0.036` — **away** from the $a = 0$ Hopf bifurcation (deeper subcritical damping, opposite to
# > Piccinini et al. Fig. 3 where $a_0 = +0.07$ drops *toward* `0`). Under off-resonance `0.10 Hz` forcing
# > (detuning $\sim 0.35\;\mathrm{rad/s} \gg |a|$), $\mathrm{RMS}(x_{\mathrm{pert}} - x_{\mathrm{base}})$ varies
# > weakly while baseline noise amplitude $\mathrm{RMS}(x_{\mathrm{base}}) \propto 1/\sqrt{|a|}$ shrinks, so the
# > positive $\Delta\chi_{\mathrm{rel},\max}$ (`r = +0.801` vs. Beliveau 5-HT2A) reflects **denominator-driven
# > relative-reactivity / SNR rise under deeper damping**, not an approach to bifurcation criticality.
# > (Under supercritical $a_0 = +0.07, f = 0.10\,\mathrm{Hz}$, unnormalized $\Delta\chi_{\max}$ was mechanically
# > negative across all 90 regions, `r = -0.961` with Beliveau 5-HT2A, from $\sqrt{a}$ radius shrinkage.)
# > Note also that the bundled upstream `df_susceptibility_delta_peak.csv` (Panel 4, `+0.56` to `+1.26`) reports a
# > nonzero value even at `F_ext = 0.0`, reflecting a different upstream susceptibility definition/unmatched seeds.

# %%
# Verify Python dfun vs C++ ExprVm parity
r_5ht2a = np.asarray(pet_bel, dtype=np.float64)
a_0_pk = -0.02  # Subcritical working point avoids stochastic phase-slips seen at supercritical a_0 = +0.07.
m_check = p25.build_dmt_hopf_pk_model(omega, r_5ht2a, a_0=a_0_pk, delta_a=0.022, beta_s=284.0, t_onset_s=360.0, f_amp=0.01, f_stim_hz=0.10)
x0_chk = np.vstack([np.full((1, n_nodes), 0.1), np.full((1, n_nodes), -0.05), np.full((1, n_nodes), 400.0)])[:, :, None]
diff_vm = data_utils.verify_exprvm_parity(m_check, x0_chk, np.zeros((2, n_nodes, 1)), rtol=1e-4, atol=1e-5)
print(f"DmtHopfPK ExprVm parity max |diff| = {diff_vm:.3e}")


def run_pk_sim(delta_a: float, beta_s: float, f_amp: float, seed: int = 42, sim_len_ms: float = 1580000.0, t_onset_s: float = 360.0, f_stim_hz: float = 0.10):
    """Run one time-varying pharmacokinetic Hopf simulation in TVB C++ mosaic (5-HT2A weighted a_i(t))."""
    mdl = p25.build_dmt_hopf_pk_model(
        omega, r_5ht2a, a_0=a_0_pk, delta_a=delta_a, beta_s=beta_s, t_onset_s=t_onset_s, f_amp=f_amp, f_stim_hz=f_stim_hz,
    )
    sn = Subnetwork(
        name="ctx",
        model=mdl,
        scheme=integrators.EulerStochastic(
            dt=50.0,
            noise=integrators.noise.Additive(nsig=np.array([0.5 * (sigma ** 2) * 1e-3, 0.5 * (sigma ** 2) * 1e-3, 0.0]), noise_seed=seed),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=2000.0)],
    )
    sn.projections = [
        intra(sn, "x", "x", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
        intra(sn, "y", "y", weights=sc, lengths=np.zeros_like(sc), cv=1000.0, coupling=Difference(a=0.5 * 1e-3)),
    ]
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=sim_len_ms, backend="cpp").configure()
    rng = np.random.default_rng(seed)
    ic = np.zeros((3, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = rng.uniform(-0.08, 0.08, n_nodes)
    ic[1, :, 0] = rng.uniform(-0.08, 0.08, n_nodes)
    sim.run(initial_conditions=[ic])
    t_ms, y_out = sim.local_results["ctx"][0]
    return np.asarray(t_ms, dtype=np.float64) * 1e-3, np.asarray(y_out[:, 0, :, 0], dtype=np.float64)


t_onset_s, burn_in_s, win_s, f_stim_hz = 360.0, 180.0, 120.0, 0.10
seeds_pk = (42, 43, 44, 45)
chis_dmt, chis_pcb = [], []
t_s, t_win = np.array([]), np.array([])
for sd in seeds_pk:
    t_s, x_dmt_0 = run_pk_sim(delta_a=0.022, beta_s=284.0, f_amp=0.0, seed=sd, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
    _, x_dmt_f = run_pk_sim(delta_a=0.022, beta_s=284.0, f_amp=0.01, seed=sd, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
    _, x_pcb_0 = run_pk_sim(delta_a=0.007, beta_s=588.0, f_amp=0.0, seed=sd, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
    _, x_pcb_f = run_pk_sim(delta_a=0.007, beta_s=588.0, f_amp=0.01, seed=sd, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
    keep = t_s >= burn_in_s
    t_win, cd_i = p25.compute_windowed_susceptibility(x_dmt_f[keep], x_dmt_0[keep], t_s[keep], win_s=win_s, normalize_by_baseline=True)
    _, cp_i = p25.compute_windowed_susceptibility(x_pcb_f[keep], x_pcb_0[keep], t_s[keep], win_s=win_s, normalize_by_baseline=True)
    chis_dmt.append(cd_i)
    chis_pcb.append(cp_i)

# Zero-drug null control (seed=42) confirms off-resonance forcing produces no pre/post bolus artifact.
_, x_null_0 = run_pk_sim(delta_a=0.0, beta_s=284.0, f_amp=0.0, seed=42, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
_, x_null_f = run_pk_sim(delta_a=0.0, beta_s=284.0, f_amp=0.01, seed=42, t_onset_s=t_onset_s, f_stim_hz=f_stim_hz)
keep_n = t_s >= burn_in_s
_, chi_null = p25.compute_windowed_susceptibility(x_null_f[keep_n], x_null_0[keep_n], t_s[keep_n], win_s=win_s, normalize_by_baseline=True)

chi_dmt = np.mean(chis_dmt, axis=0)
chi_pcb = np.mean(chis_pcb, axis=0)
# Restrict bolus_mask to full 120 s windows strictly post-onset (no pre-bolus overlap).
bolus_start_s = t_onset_s + 0.5 * win_s
bolus_end_s = t_onset_s + 720.0
bolus_mask = (t_win >= bolus_start_s) & (t_win <= bolus_end_s)
delta_peak = np.max((chi_dmt - chi_pcb)[bolus_mask], axis=0)
pet_corrs = p25.correlate_with_pet_maps(delta_peak, data)

r_mean = float(np.mean(r_5ht2a))
a_dmt_traj = a_0_pk - 0.022 * r_mean * p25.pk_bolus_envelope(t_s, t_onset_s, 284.0)
a_pcb_traj = a_0_pk - 0.007 * r_mean * p25.pk_bolus_envelope(t_s, t_onset_s, 588.0)
print(
    f"Null-drug control (Δa=0, f={f_stim_hz:.2f} Hz, post-burn-in): χ_rel mean range "
    f"[{chi_null.mean(axis=1).min():.4f}, {chi_null.mean(axis=1).max():.4f}]"
)
print(
    f"Bolus peak mean χ_rel (4 seeds, F_ext=0.01, [{bolus_start_s:.0f}, {bolus_end_s:.0f}] s) — "
    f"DMT: {chi_dmt[bolus_mask].mean(axis=1).max():.4f} | PCB: {chi_pcb[bolus_mask].mean(axis=1).max():.4f} | "
    f"Δχ_rel,max range: [{delta_peak.min():+.4f}, {delta_peak.max():+.4f}]"
)
for lbl, (r_val, p_val) in pet_corrs.items():
    print(f"  Δχ_rel,max vs. {lbl:20s}: r = {r_val:+.3f} (p = {p_val:.2e})")

fig_pk = p25.plot_transient_destabilization(
    t_s, a_dmt_traj, a_pcb_traj, t_win, chi_dmt, chi_pcb, delta_peak, pet_corrs, data,
    bolus_start_s=bolus_start_s, bolus_end_s=bolus_end_s, f_stim_hz=f_stim_hz,
)
plt.show()
