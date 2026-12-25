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
# # Reproducing Luppi et al. (2022): Distinct but Convergent Paths to Unconsciousness
#
# **Citation**: Luppi, A. I., Mediano, P. A. M., Rosas, F. E., Allanson, J., Pickard, J. D., Williams, G. B.,
# Craig, M. M., Finoia, P., Peattie, A. R. D., Coppola, P., Owen, A. M., Naci, L., Menon, D. K., Bor, D., & Stamatakis, E. A. (2022).
# *Whole-brain modelling identifies distinct but convergent paths to unconsciousness in anaesthesia and disorders of consciousness*.
# **Communications Biology**, 5:384. DOI: [10.1038/s42003-022-03330-y](https://doi.org/10.1038/s42003-022-03330-y).
#
# > **Note on cached source**: The cached open-access CC-BY 4.0 PDF (`luppi2022/paper.pdf`) is Luppi et al. (2022, *Communications Biology* 5:384), so this demo faithfully reproduces *its* Dynamic Mean Field (DMF) equations, PET-informed GABA-A gain modulation, and Connectome Replacement Analysis.
#
# ## Mathematical Formulation (Paper Eqs. 1–7, Table 3)
# Each of the 68 cortical regions is a reciprocally coupled excitatory (NMDA) and inhibitory (GABA-A) neural mass with Feedback Inhibition Control ($J_n^{\mathrm{FIC}}$) and regional GABA-A inhibitory gain modulation ($g_n^{\mathrm{NM}}$):
#
# $$I_n^{(E)} = W_E I_0 + w_+ J_{\mathrm{NMDA}} S_n^{(E)} + G J_{\mathrm{NMDA}} \sum_p C_{np} S_p^{(E)} - J_n^{\mathrm{FIC}} S_n^{(I)},$$
# $$I_n^{(I)} = W_I I_0 + J_{\mathrm{NMDA}} S_n^{(E)} - S_n^{(I)},$$
# $$r_n^{(E)} = \frac{g_E (I_n^{(E)} - I_{\mathrm{thr}}^{(E)})}{1 - \exp\!\left(-d_E g_E (I_n^{(E)} - I_{\mathrm{thr}}^{(E)})\right)}, \qquad r_n^{(I)} = \frac{g_n^{\mathrm{NM}} g_I (I_n^{(I)} - I_{\mathrm{thr}}^{(I)})}{1 - \exp\!\left(-d_I g_n^{\mathrm{NM}} g_I (I_n^{(I)} - I_{\mathrm{thr}}^{(I)})\right)},$$
# $$g_n^{\mathrm{NM}} = 1 + s_I d_n^{\mathrm{GABA}},$$
# $$\frac{dS_n^{(E)}}{dt} = -\frac{S_n^{(E)}}{\tau_{\mathrm{NMDA}}} + (1 - S_n^{(E)})\gamma r_n^{(E)} + \sigma \nu_n(t), \qquad \frac{dS_n^{(I)}}{dt} = -\frac{S_n^{(I)}}{\tau_{\mathrm{GABA}_A}} + r_n^{(I)} + \sigma \nu_n(t).$$
#
# Exact Table 3 parameters: $I_0 = 0.382\text{ nA}$, $W_E = 1.0$, $W_I = 0.7$, $w_+ = 1.4$, $J_{\mathrm{NMDA}} = 0.15\text{ nA}$, $I_{\mathrm{thr}}^{(E)} = 0.403\text{ nA}$, $I_{\mathrm{thr}}^{(I)} = 0.288\text{ nA}$, $g_E = 310\text{ nC}^{-1}$, $g_I = 615\text{ nC}^{-1}$, $d_E = 0.16\text{ s}$, $d_I = 0.087\text{ s}$, $\gamma = 0.641\text{ s}^{-1}$ (i.e. `0.000641 ms⁻¹`), $\sigma = 0.01\text{ nA}$, $\tau_{\mathrm{NMDA}} = 100\text{ ms}$, $\tau_{\mathrm{GABA}_A} = 10\text{ ms}$.
#
# ## Paper vs. Demo Scope
# | Aspect | Luppi et al. (2022) | This Demo |
# |---|---|---|
# | Connectome | Group-consensus DK-68 (Cambridge DWI) | TVB bundled `connectivity_68.zip` (symmetrized, max-scaled to 0.2) |
# | GABA-A receptor map | `[11C]flumazenil` PET BZR atlas (NRU) | **Not bundled**; smooth cortical proxy gradient in `[0, 1]` + autocorrelation-matched scrambled & uniform nulls |
# | Empirical fMRI targets | Ontario propofol (`n=16`, 250 TRs) & Cambridge DOC (`n=21`, 155 TRs) | **Not bundled**; synthetic held-out-seed targets (awake `s_I=0.02`, propofol `s_I=0.52`, virtual DOC connectome) for in-silico recovery & cross-generalization |
# | Simulation length / ensemble | ~5–8 min/run, `n=100` runs/condition | `180 s` (`90` TRs at `TR=2 s`, `dt=2 ms`), `n=10` eval seeds (`n=5` target, `n=2` sweep) via `nb.sweep(..., device="cpu")` |
# | Hemodynamics & FCD | Balloon–Windkessel, 0.008–0.09 Hz, 30-TR windows | `apply_balloon_windkessel(..., preset="stephan2007_3t")`, 0.01–0.09 Hz, 12-TR windows (`step=2`) |

# %% [markdown]
# ## 1. Connectome, Proxy GABA-A Maps & Analytical FIC (Fig. 1)
#
# We load TVB's bundled 68-region Desikan–Killiany connectome, generate the proxy cortical GABA-A map alongside its rank-matched spatially autocorrelated scrambled and uniform null maps, and compute analytical Feedback Inhibition Control ($J_n^{\mathrm{FIC}}$) via `tvb.analyzers.fcd.balance_fic_analytical`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models import DecoBalancedExcInh
from tvb.analyzers.fcd import balance_fic_analytical, fcd_ks_distance
from paper_reproductions import data_utils, luppi2022 as lp

sc = lp.load_healthy_dk68()
w_healthy = sc["weights"]
gaba_maps = lp.make_gaba_proxy_maps(sc, seed=2022)
j_fic_init = np.clip(balance_fic_analytical(w_healthy, G=1.8), 0.1, 10.0)
print(
    f"DK-68 SC shape={w_healthy.shape} | max={w_healthy.max():.3f} | "
    f"J_FIC range=[{j_fic_init.min():.2f}, {j_fic_init.max():.2f}] | "
    f"GABA proxy mean={gaba_maps['true'].mean():.3f}"
)
fig_1 = lp.plot_fig1_inputs(sc, gaba_maps, j_fic_init)
plt.show()

# %% [markdown]
# ## 2. Declarative `LuppiDMFModel` Setup & Parity Check
#
# We explicitly instantiate `LuppiDMFModel` (`ExprModel.from_equations`), verify C++ `ExprVm` single-step parity against its NumPy `dfun`, and verify agreement at $s_I = 0$ with TVB's built-in `models.DecoBalancedExcInh`.

# %%
dmf_expr = lp.LuppiDMFModel(
    G=np.array([1.8]),
    s_I=np.array([0.0]),
    d_gaba=gaba_maps["true"].reshape(-1, 1),
    J_i=j_fic_init.reshape(-1, 1),
    variables_of_interest=("S_e", "S_i"),
)
x_chk = np.full((2, 68, 1), 0.16, dtype=np.float64)
c_chk = np.full((1, 68, 1), 0.16, dtype=np.float64)
diff_exprvm = data_utils.verify_exprvm_parity(dmf_expr, x_chk, c_chk)

dmf_builtin = DecoBalancedExcInh(
    G=np.array([1.8]), J_i=j_fic_init.reshape(-1, 1), M_i=np.array([1.0]),
    a_e=np.array([310.0]), b_e=np.array([310.0 * 0.403]),
    a_i=np.array([615.0]), b_i=np.array([615.0 * 0.288]),
)
diff_builtin = float(np.max(np.abs(dmf_expr.dfun(x_chk, c_chk) - dmf_builtin.dfun(x_chk, c_chk))))
print(f"ExprVm parity max|Δ|={diff_exprvm:.2e} | vs built-in DecoBalancedExcInh (s_I=0) max|Δ|={diff_builtin:.2e}")

# %% [markdown]
# ## 3. Synthetic Reference Targets & Global Coupling Calibration (Supp Fig. 1)
#
# Because empirical Ontario/Cambridge fMRI scans are not bundled, we synthesize held-out-seed target FCD distributions for **Awake** ($G=1.8, s_I=0.02$), **Propofol-like** ($G=1.8, s_I=0.52$ with `true` GABA-A map), and **DOC-like** (virtual DOC connectome, $s_I=0.02$). We then calibrate $G$ via `nb.sweep` against the held-out Awake target using `fcd_ks_distance`.

# %%
g_true = 1.8
w_doc = lp.make_virtual_doc_connectome(w_healthy, frac_rewire=0.65, atten=0.85, seed=21)
w_rand = lp.make_weight_preserving_random(w_healthy, seed=11)
w_latt = lp.make_weight_preserving_lattice(w_healthy)
j_fic_true = lp.compute_fic_for_weights(w_healthy, g_true)

dt_l, n_steps_l, m_per_l = 2.0, 90000, 10  # 180 s (90 TRs) at dt=2 ms, sampled every 20 ms
_, fcd_awake_t = lp.run_fcd_ensemble(w_healthy, g_true, 0.02, gaba_maps["true"], j_fic_true, seeds=[501, 502, 503, 504, 505], n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
_, fcd_prop_t = lp.run_fcd_ensemble(w_healthy, g_true, 0.52, gaba_maps["true"], j_fic_true, seeds=[601, 602, 603, 604, 605], n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
_, fcd_doc_t = lp.run_fcd_ensemble(w_doc, g_true, 0.02, gaba_maps["true"], j_fic_true, seeds=[701, 702, 703, 704, 705], n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
ref_awake = np.concatenate(fcd_awake_t)
ref_prop = np.concatenate(fcd_prop_t)
ref_doc = np.concatenate(fcd_doc_t)

# Explicit G calibration sweep
g_vals = np.array([0.8, 1.3, 1.8, 2.3, 2.8])
ks_g = []
for gv in g_vals:
    jg = lp.compute_fic_for_weights(w_healthy, float(gv))
    _, fvecs = lp.run_fcd_ensemble(w_healthy, float(gv), 0.02, gaba_maps["true"], jg, seeds=[11, 12], n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
    ks_g.append(float(np.mean([fcd_ks_distance(v, ref_awake) for v in fvecs])))
ks_g = np.array(ks_g)
g_opt = float(g_vals[int(np.argmin(ks_g))])
j_fic_opt = lp.compute_fic_for_weights(w_healthy, g_opt)
print(f"G calibration KS vs Awake: {dict(zip(np.round(g_vals, 2), np.round(ks_g, 3)))} -> G*={g_opt:.2f}")

# %% [markdown]
# ## 4. GABA-A Inhibitory Gain Modulation & Map Specificity (Figs. 2–3)
#
# At the calibrated $G^*$, we sweep $s_I \in [0.0, 1.0]$ against the Propofol-like target FCD, then run `10`-seed ensembles comparing `s_I_awake = 0.02` vs. optimal `s_I_prop` (Fig. 2b) and **True vs. Scrambled vs. Uniform** GABA-A maps (Fig. 3). Because this demo uses short 90-TR synthetic ensembles (`n=10` seeds) with smooth cortical A–P proxy maps rather than empirical `[11C]flumazenil` PET, expect sampling noise between the fitted `s_I*` and the synthetic truth (`0.52`), and note that these smooth proxy maps do **not** separate `True` from `Scrambled`/`Uniform` nulls (their median KS distances can remain close or inverted).

# %%
si_vals = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
net_si = lp.build_luppi_net(w_healthy, g=g_opt, s_i=0.0, d_gaba=gaba_maps["true"], j_fic=j_fic_opt, dt=dt_l)
sw_si = nb.sweep(
    net_si, n_steps_l, params={"ctx.s_I": si_vals}, seeds=[21, 22], grid=True,
    initial_states=[lp.make_dmf_ic()], monitor_period=m_per_l, device="cpu",
)
se_si = np.asarray(sw_si.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
si_si = np.asarray(sw_si.tavg["ctx"][:, :, 1, :, 0], dtype=np.float64)
_, vecs_si = lp.se_batch_to_bold_fcd(se_si, si_si, w_healthy, g_opt, j_fic_opt, dt_sample_ms=dt_l * m_per_l, win_tr=12, step_tr=2)
ks_si_prop = np.array([
    float(np.mean([fcd_ks_distance(vecs_si[2 * k + s], ref_prop) for s in range(2)]))
    for k in range(len(si_vals))
])
si_opt = float(si_vals[int(np.argmin(ks_si_prop))])
print(f"s_I sweep KS vs Propofol: {dict(zip(np.round(si_vals, 2), np.round(ks_si_prop, 3)))} -> s_I*={si_opt:.2f}")

eval_seeds = list(range(101, 111))  # 10-seed ensemble
_, v_aw = lp.run_fcd_ensemble(w_healthy, g_opt, 0.02, gaba_maps["true"], j_fic_opt, seeds=eval_seeds, n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
_, v_pr = lp.run_fcd_ensemble(w_healthy, g_opt, si_opt, gaba_maps["true"], j_fic_opt, seeds=eval_seeds, n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
_, v_sc = lp.run_fcd_ensemble(w_healthy, g_opt, si_opt, gaba_maps["scrambled"], j_fic_opt, seeds=eval_seeds, n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
_, v_un = lp.run_fcd_ensemble(w_healthy, g_opt, si_opt, gaba_maps["uniform"], j_fic_opt, seeds=eval_seeds, n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)

ks_aw_pr = (np.array([fcd_ks_distance(v, ref_prop) for v in v_aw]), np.array([fcd_ks_distance(v, ref_prop) for v in v_pr]))
ks_maps = {
    "true": ks_aw_pr[1],
    "scrambled": np.array([fcd_ks_distance(v, ref_prop) for v in v_sc]),
    "uniform": np.array([fcd_ks_distance(v, ref_prop) for v in v_un]),
}
print(
    f"Median KS to Propofol — Awake s_I={np.median(ks_aw_pr[0]):.3f} | "
    f"True s_I*={np.median(ks_maps['true']):.3f} | Scrambled={np.median(ks_maps['scrambled']):.3f} | "
    f"Uniform={np.median(ks_maps['uniform']):.3f}"
)
fig_23 = lp.plot_figs23_gaba_modulation(g_vals, ks_g, si_vals, ks_si_prop, ks_aw_pr, ks_maps)
plt.show()

# %% [markdown]
# ## 5. Connectome Replacement Analysis & Jacobian Eigenspectra (Figs. 4, 6 & S6)
#
# Keeping the healthy calibrated parameters ($G^*, J_n^{\mathrm{FIC}}, s_I = 0$) fixed, we replace the healthy connectome with (i) the **Virtual DOC** connectome, (ii) a **weight-preserving random** connectome, and (iii) a **weight-preserving regular lattice**, evaluating $\Delta\mathrm{KS} = \mathrm{KS}_{\mathrm{unconscious}} - \mathrm{KS}_{\mathrm{awake}}$ against both DOC-like (Fig. 4) and Propofol-like (Fig. 6) targets. Negative $\Delta\mathrm{KS}$ means the perturbed connectome is more compatible with unconscious dynamics than conscious dynamics. For Supp Fig. 6, each connectome's $2N\times 2N$ DMF Jacobian is linearized around its own solved deterministic fixed point $(S_e^*, S_i^*)$ (damped Euler `dt_step=0.25` + `hybr` root polish), and the slow (excitatory) eigenvalue branch is compared against the healthy spectrum.
#
# > **Proxy limitation (Fig. 6)**: With the corrected bilaterally symmetric A–P proxy GABA-A map (`centres[:, 0]`) and a 10-seed × 90-TR synthetic ensemble, **Fig. 4** cleanly recovers `Virtual DOC` below `Healthy`, `Random`, and `Lattice` ($\Delta\mathrm{KS} \approx -0.125$ vs. $+0.028$ / $-0.042$ / $+0.040$), whereas **Fig. 6** cross-generalization to the synthetic Propofol target stays positive across all four connectomes ($\Delta\mathrm{KS} \approx +0.14\text{ to }+0.16$), reflecting the proxy target/PET map gap relative to empirical Ontario/Cambridge cohorts.

# %%
conn_dict = {"healthy": w_healthy, "doc": w_doc, "random": w_rand, "lattice": w_latt}
delta_doc, delta_prop, evals_map = {}, {}, {}
for name, wc in conn_dict.items():
    _, vc = lp.run_fcd_ensemble(wc, g_opt, 0.0, gaba_maps["true"], j_fic_opt, seeds=eval_seeds, n_steps=n_steps_l, dt=dt_l, m_period=m_per_l, win_tr=12, step_tr=2)
    delta_doc[name] = np.array([fcd_ks_distance(v, ref_doc) - fcd_ks_distance(v, ref_awake) for v in vc])
    delta_prop[name] = np.array([fcd_ks_distance(v, ref_prop) - fcd_ks_distance(v, ref_awake) for v in vc])
    evals_map[name] = lp.compute_dmf_jacobian_evals(wc, g_opt, j_fic_opt)
    print(
        f"{name:8s}: median ΔKS(DOC)={np.median(delta_doc[name]):+.3f} | "
        f"median ΔKS(Prop)={np.median(delta_prop[name]):+.3f}"
    )

fig_46 = lp.plot_figs46_connectome_replacement(delta_doc, delta_prop, evals_map)
plt.show()
