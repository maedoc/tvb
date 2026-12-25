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
# # Reproducing Páscoa dos Santos et al. (2023): E–I Homeostasis & Criticality in Lesioned Cortical Networks
#
# **Citation**: Páscoa dos Santos, F., Vohryzek, J., Verschure, P. F. M. J., Graham, L. J., & Cagnan, H. (2023).
# *Multiscale effects of excitatory-inhibitory homeostasis in lesioned cortical networks: A computational study*.
# **PLOS Computational Biology**, 19(7), e1011279. DOI: [10.1371/journal.pcbi.1011279](https://doi.org/10.1371/journal.pcbi.1011279).
#
# ## Mathematical Formulation: Wilson–Cowan with Local Inhibitory Scaling (Eqs. 1–3, Table 1)
# Each cortical node $i$ consists of coupled excitatory ($r_i^E$) and inhibitory ($r_i^I$) populations poised near a gamma-band Hopf bifurcation ($\tau_E = 2.5\text{ ms}, \tau_I = 5\text{ ms}, c_{EE}=3.5, c_{IE}=3.75, P=0.31, \mu=1.0, \sigma=0.25$):
#
# $$\tau_E \dot{r}_i^E(t) = -r_i^E(t) + F\!\left[c_{EE} r_i^E(t) - c_{EI,i}(t) r_i^I(t) + C \sum_j W_{ij} r_j^E(t - \tau_{ij}) + P + \xi_i(t)\right],$$
# $$\tau_I \dot{r}_i^I(t) = -r_i^I(t) + F\!\left[c_{IE} r_i^E(t) + \xi_i(t)\right], \qquad F(x) = \frac{1}{1 + e^{-(x - \mu)/\sigma}}.$$
#
# Local inhibitory synaptic scaling adapts $c_{EI,i}$ to maintain each region's excitatory rate at target $\rho$:
#
# $$\tau_{\mathrm{homeo}}\, \dot{c}_{EI,i}(t) = r_i^I(t)\,(r_i^E(t) - \rho).$$
#
# ## Stroke Recovery Protocol (Fig. 1A,ii) & Metrics (Eqs. 5–10)
# - **T0 (Pre-lesion)**: Equilibrate $c_{EI,i}$ with homeostasis ON, then freeze and record baseline dynamics + BOLD (`friston2003_15t`, `TR=720 ms`).
# - **T1 (Acute)**: Sever all incoming/outgoing tracts of a cortical region (`r_superiorfrontal`, `l_precentral`, or `l_parahippocampal`) with $c_{EI,i}$ frozen at T0 values.
# - **T2 (Chronic)**: Re-enable homeostasis until $c_{EI,i}$ converges to a new steady state, then freeze and record chronic activity.
# - **Criticality ($\kappa$, Eq. 6)**: $\kappa = 1 + \frac{1}{m}\sum_{n=1}^{m}(F_{\mathrm{NA}}(\beta_n) - F_{\mathrm{PL}}(\beta_n))$ comparing avalanche sizes ($|z| > 2.3$) against a truncated power-law ($\alpha = -1.5$).
# - **Clinical biomarkers (Fig. 6)**: Middle temporal $\Delta c_{EI}$ (epilepsy), postcentral $\Delta c_{EI}$ (chronic pain), and motor-cortex asymmetry $(c_{EI,R}^{T2}/c_{EI,L}^{T2})/(c_{EI,R}^{T0}/c_{EI,L}^{T0}) - 1$ (Eq. 10, depression).
#
# ## Paper vs. Demo Scope
# | Aspect | Páscoa dos Santos et al. (2023) | This Demo |
# |---|---|---|
# | Connectome | 78-region cortical AAL (mean delay 4 ms) | Bundled TVB `connectivity_68.zip` (DK-68, scaled to mean strength 1.0, mean delay 4 ms) |
# | $\tau_{\mathrm{homeo}}$ & Noise | 2500 ms (500 min eq. + 30 min rec.); $\xi_i(t)$ **inside** $F[\cdots]$ (Eq. 1) | 40 ms deterministic eq. (10 s T0, 20 s T2; same fixed point per Sec. 2.3 / S2 Fig) + 16 s stochastic rec. (TVB `Additive` `nsig=0.005`, `σ²=0.01`, applied **outside** $F(\cdot)$ on $r_E, r_I$) |
# | Parameter grid (Fig. 2) | $25 \times 26 \times 16$ | $3 \times 3$ `(C, rho)` grid via `nb.sweep` |
# | BOLD FC & graph metrics | 30 min bandpass BOLD, full SW (`C/C_rand / (L/L_rand)`) | 16 s detrended + GSR BOLD FC (removes common hemodynamic ramp), clustering-ratio SW proxy (`C/C_rand`) |
# | Lesion cohort | All 78 single-node lesions | 3 representative paper lesions (`r_superiorfrontal`, `l_precentral`, `l_parahippocampal`) |

# %% [markdown]
# ## 1. Connectome Preparation & Example Lesion Targets
#
# We load the bundled DK-68 connectome, preserve its raw heavy-tailed degree distribution (rescaled to mean node strength `1.0`), derive the conduction velocity giving a `4 ms` mean axonal delay, and inspect the 3 example lesion targets matching Paper Fig. 3A & 5A.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import backend as nb
from paper_reproductions import data_utils, pascoa2023 as ps

dk68 = data_utils.load_dk68_connectome(speed_m_s=15.0)
w_sc, speed_4ms = ps.prepare_heterogeneous_sc(dk68)
labels = [str(l) for l in dk68["labels"]]
centres = dk68["centres"]
modules = ps.define_dk68_modules(labels)
strength = w_sc.sum(axis=1)
print(
    f"DK-68 SC shape: {w_sc.shape} | mean strength: {strength.mean():.2f} "
    f"(range [{strength.min():.2f}, {strength.max():.2f}]) | 4 ms speed: {speed_4ms:.1f} m/s"
)
for name in ps.EXAMPLE_LESIONS:
    idx = labels.index(name)
    print(f"  Lesion target {name:>18s} (idx={idx:2d}): node strength = {strength[idx]:.3f}")

# %% [markdown]
# ## 2. Declarative `WilsonCowanHomeoExpr` Setup & `ExprVm` Parity Check
#
# We verify single-step C++ `ExprVm` parity of `WilsonCowanHomeoExpr` against its synthesized NumPy `dfun`, and inspect the analytical steady-state inhibitory weights `c_EI*` at the paper working point (`C = 4.07`, `ρ = 0.20`).

# %%
wc_model = ps.WilsonCowanHomeoExpr(C=np.array([4.07]), rho=np.array([0.20]))
c_ei_init = ps.analytic_cei_init(w_sc, C=4.07, rho=0.20)
ic_parity = ps.make_wc_ic(w_sc[:2, :2], C=4.07, rho=0.20, c_ei=c_ei_init[:2])
diff = data_utils.verify_exprvm_parity(wc_model, ic_parity, np.zeros((1, 2, 1)))
print(
    f"WilsonCowanHomeoExpr nvar={wc_model._nvar} | ExprVm max|Δ|={diff:.2e} | "
    f"analytic c_EI* range: [{c_ei_init.min():.2f}, {c_ei_init.max():.2f}]"
)

# %% [markdown]
# ## 3. `(C, ρ)` Working-Point Sweep via `backend.sweep` (Fig. 2)
#
# We run a `3 × 3` grid sweep over global coupling `C ∈ {1.5, 4.07, 7.0}` and target excitatory rate `ρ ∈ {0.10, 0.20, 0.30}` using `tvb.simulator.backend.sweep(..., grid=True)` and evaluate Kuramoto synchrony, metastability (`tvb.analyzers.phase_synchrony.compute_kuramoto_order`), and avalanche criticality `κ` (Eq. 6).

# %%
c_vals = np.array([1.5, 4.07, 7.0])
rho_vals = np.array([0.10, 0.20, 0.30])
ns_sw = ps.build_wc_homeo_mosaic(
    w_sc, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
    tau_homeo=250.0, adapt_on=1.0, dt=0.2, noise_std=0.1, tavg_period=4.0, seed=11,
)
sw_res = nb.sweep(
    ns_sw, 25000,
    params={"model.C": c_vals, "model.rho": rho_vals},
    grid=True, initial_states=[ps.make_wc_ic(w_sc, 4.07, 0.20, c_ei_init)],
    n_workers=3, monitor_period=20,
)
# Reshape sweep outputs over (C, rho) — sweep iterates outer=C, inner=rho
sync_g = np.zeros((len(rho_vals), len(c_vals)))
meta_g = np.zeros_like(sync_g)
kappa_g = np.zeros_like(sync_g)
tavg_sw = sw_res.tavg["ctx"]
for k in range(len(c_vals) * len(rho_vals)):
    ci, ri = k // len(rho_vals), k % len(rho_vals)
    r_e_seg = tavg_sw[k, 250:, 0, :, 0]
    met = ps.compute_dynamics_metrics(r_e_seg, fs_hz=250.0)
    sync_g[ri, ci], meta_g[ri, ci], kappa_g[ri, ci] = met["synchrony"], met["metastability"], met["kappa"]

# Equilibrate baseline T0 state at paper working point C=4.07, rho=0.20 (deterministic homeostasis)
t0_eq = ps.simulate_stage(
    w_sc, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
    c_ei_init=c_ei_init, adapt_on=1.0, sim_len_ms=10000.0, tau_homeo=40.0,
    noise_std=0.0, tavg_period=10.0, seed=42,
)
c_ei_t0 = t0_eq["cEI"][-100:].mean(axis=0)
t0_rec = ps.simulate_stage(
    w_sc, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
    c_ei_init=c_ei_t0, adapt_on=0.0, sim_len_ms=16000.0, noise_std=0.1, tavg_period=4.0, seed=101,
)
dt_rec_ms = float(np.median(np.diff(t0_rec["t_ms"])))
_, fc_t0, fcd_t0 = ps.compute_bold_and_fc(t0_rec["rE"], dt_rec_ms)
dyn_t0 = ps.compute_dynamics_metrics(t0_rec["rE"][250:], fs_hz=1000.0 / dt_rec_ms)
dyn_t0["fcd_u"] = fcd_t0
gm_t0 = ps.compute_graph_metrics(fc_t0, modules, density=0.25)
iu = np.triu_indices(68, k=1)
fc_sc_t0 = float(np.corrcoef(fc_t0[iu], w_sc[iu])[0, 1])
print(
    f"T0 working point: sync={dyn_t0['synchrony']:.3f}, meta={dyn_t0['metastability']:.3f}, "
    f"κ={dyn_t0['kappa']:.3f}, Q={gm_t0['modularity']:.3f}, r(FC,SC)={fc_sc_t0:.3f}"
)
fig_2 = ps.plot_fig2_sweep(c_vals, rho_vals, sync_g, meta_g, kappa_g, fc_t0)
plt.show()

# %% [markdown]
# ## 4. Three-Stage Stroke Protocol: Pre-Lesion (T0), Acute (T1), Chronic (T2) (Figs. 3–6)
#
# For each of the 3 example lesions (`r_superiorfrontal`, `l_precentral`, `l_parahippocampal`), we zero all incoming/outgoing tracts of the node, measure **T1 (acute)** with frozen `c_EI(T0)`, re-enable E–I homeostasis (`20 s` deterministic eq. at `tau_homeo = 40 ms`) to adapt `c_EI(T2)`, and measure **T2 (chronic)** FC, graph metrics, criticality, and side-effect biomarkers.
#
# > **Demo-scale caveats**: Because `T0`/`T2` equilibration runs deterministically (`noise_std = 0`) while `T1`/`T2` recordings are short `16 s` (~22 TR) stochastic windows (and the completely severed lesion node keeps adapting toward `rE = 0`), finite-sample detrended+GSR BOLD `‖ΔFC‖` need not improve monotonically from `T1` to `T2` across all 3 lesions (unlike the paper's 30-min recordings). In Fig. 5A, exponential decay fits are bounded to cortical scale `b ≤ 0.15 mm⁻¹` and omitted when `R² < 0.20`.

# %%
lesion_results = []
for name in ps.EXAMPLE_LESIONS:
    idx = labels.index(name)
    w_les = ps.apply_node_lesion(w_sc, idx)
    t1_rec = ps.simulate_stage(
        w_les, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
        c_ei_init=c_ei_t0, adapt_on=0.0, sim_len_ms=16000.0, noise_std=0.1, tavg_period=4.0, seed=101,
    )
    t2_eq = ps.simulate_stage(
        w_les, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
        c_ei_init=c_ei_t0, adapt_on=1.0, sim_len_ms=20000.0, tau_homeo=40.0,
        noise_std=0.0, tavg_period=10.0, seed=202,
    )
    c_ei_t2 = t2_eq["cEI"][-100:].mean(axis=0)
    t2_rec = ps.simulate_stage(
        w_les, dk68["lengths_mm"], C=4.07, rho=0.20, speed_m_s=speed_4ms,
        c_ei_init=c_ei_t2, adapt_on=0.0, sim_len_ms=16000.0, noise_std=0.1, tavg_period=4.0, seed=101,
    )
    _, fc_t1, fcd_t1 = ps.compute_bold_and_fc(t1_rec["rE"], dt_rec_ms)
    _, fc_t2, fcd_t2 = ps.compute_bold_and_fc(t2_rec["rE"], dt_rec_ms)
    dist_t1 = float(np.linalg.norm(fc_t1 - fc_t0, ord="fro"))
    dist_t2 = float(np.linalg.norm(fc_t2 - fc_t0, ord="fro"))
    dyn_t1 = ps.compute_dynamics_metrics(t1_rec["rE"][250:], fs_hz=1000.0 / dt_rec_ms)
    dyn_t2 = ps.compute_dynamics_metrics(t2_rec["rE"][250:], fs_hz=1000.0 / dt_rec_ms)
    delta_pct = 100.0 * (c_ei_t2 - c_ei_t0) / np.maximum(c_ei_t0, 1e-6)
    gm_t1 = ps.compute_graph_metrics(fc_t1, modules, density=0.25, drop_idx=idx)
    gm_t2 = ps.compute_graph_metrics(fc_t2, modules, density=0.25, drop_idx=idx)
    print(
        f"  {name:>18s}: FC dist T1={dist_t1:.2f} → T2={dist_t2:.2f} | "
        f"Q T1={gm_t1['modularity']:.3f} → T2={gm_t2['modularity']:.3f} | "
        f"κ T1={dyn_t1['kappa']:.3f} → T2={dyn_t2['kappa']:.3f} | "
        f"mean Δc_EI={delta_pct[np.arange(68) != idx].mean():+.2f}%"
    )
    lesion_results.append({
        "name": name, "idx": idx, "fc_t1": fc_t1, "fc_t2": fc_t2,
        "fcd_t1": fcd_t1, "fcd_t2": fcd_t2, "dist_t1": dist_t1, "dist_t2": dist_t2,
        "dyn_t1": dyn_t1, "dyn_t2": dyn_t2, "c_ei_t0": c_ei_t0, "c_ei_t2": c_ei_t2,
        "delta_cei_pct": delta_pct,
    })

fig_3 = ps.plot_fig3_lesion_recovery(lesion_results, fc_t0, w_sc)
plt.show()

# %%
fig_4 = ps.plot_fig4_dynamics(dyn_t0, lesion_results)
plt.show()

# %%
fig_56 = ps.plot_fig5_6_excitability(lesion_results, centres, w_sc, labels)
plt.show()
