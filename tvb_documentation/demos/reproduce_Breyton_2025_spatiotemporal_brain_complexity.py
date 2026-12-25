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
# # Reproducing Breyton et al. (2025): Spatiotemporal Brain Complexity & Fluidity
#
# **Citation**: Breyton, M., Fousek, J., Rabuffo, G., Sorrentino, P., Kusch, L., Massimini, M., Petkoski, S., & Jirsa, V. (2025).
# *Spatiotemporal brain complexity quantifies consciousness outside of perturbation paradigms*.
# **eLife**, 14:e98920 (PMC12549018). DOI: [10.7554/eLife.98920](https://doi.org/10.7554/eLife.98920).
#
# ## Mathematical Formulation (Paper Eqs. 1–4)
# Each node represents a population of Quadratic Integrate-and-Fire (QIF) neurons in the thermodynamic limit (Montbrió, Pazó & Roxin, 2015), with mean firing rate $r_n(t)$ and mean membrane potential $V_n(t)$:
#
# $$\dot{r}_n = \frac{\Delta}{\pi} + 2 r_n V_n,$$
# $$\dot{V}_n = V_n^2 + \bar{\eta} + J r_n + I_n(t) - (\pi r_n)^2,$$
# $$I_n(t) = G \sum_{m \neq n} W_{nm} r_m(t - \tau_{nm}) + I_{\mathrm{stim}}(t),$$
#
# with exact paper parameters $\bar{\eta} = -5.0$, $\Delta = 1.0$, $J = 15.0$, $\tau = 1.0$.
#
# ## Spatiotemporal Complexity & Fluidity Metrics (Paper Eqs. 5–15)
# - **Coactivation cascades (AUC)**: Mean of $|z(\langle r_i(t) \rangle)|$ (spatial mean across regions, then z-scored and rectified), matching Breyton et al. (2025) Fig. 3 caption.
# - **Fluidity**: $\mathrm{Var}[\mathrm{UpperTri}(\mathrm{dFC} - B)]$ where $B_{ij} = 1$ removes overlapping sliding windows (cross-checked against `tvb.analyzers.complexity.compute_fluidity`, which defaults to `exclude_overlap=True`).
# - **Global Activation Potential (GAP)**: $\mathrm{GAP} = \max_t \left|\frac{d\,\mathrm{RSS}(t)}{dt}\right|$ with $\mathrm{RSS}(t) = \sqrt{\sum_i z_i(t)^2}$, computed on z-scored **membrane potential $V_i(t)$** (matching Breyton et al., 2025).
# - **Lempel–Ziv complexity ($\mathrm{LZ}_L$)**: Normalized Kaspar–Schuster LZ76 complexity on firing rates binarized at $r > 0.7$ via `tvb.analyzers.complexity.compute_lzc(..., binarize="mean")`.
# - **Functional repertoire**: Count of unique binarized network activation patterns across time.
# - **Synthetic PCI ($\mathrm{sPCI}$)**: Ratio $\mathrm{LZ}_{\mathrm{stim}} / \mathrm{LZ}_{\mathrm{baseline}}$ using identical noise seeds with vs. without a single-pulse stimulus.
#
# ## Paper vs. Demo Scope
# | Aspect | Breyton et al. (2025) | This Demo |
# |---|---|---|
# | Connectome | HCP 84-region DK (cortical + subcortical) | TVB bundled `connectivity_68.zip` (symmetrized, row-sum scaled to `24.0` so the downstate→upstate transition aligns with $G \approx 0.56$ at true $\sigma = 0.036$) |
# | Node model | Montbrió–Pazó–Roxin ($\bar{\eta}=-5, \Delta=1, J=15$, $\sigma \in [0.022, 0.056]$) | `ExprModel.from_equations` matching Eqs. (2)–(4) with stability bounds (`r ∈ [0, 6]`, `V ∈ [-15, 15]`) and TVB `noise.Additive(nsig = 0.5 * σ²)` on `(r, V)` (disclosed: `paper.xml` does not specify `V`-only vs. `(r, V)` noise) |
# | Parameter sweep | Dense $(G, \sigma)$ grid, 140 trials/node for sPCI | 8×5 $(G, \sigma)$ grid via `nb.sweep(..., device="cpu")` + 7-point `sPCI` slice (5 seeds) |
# | Empirical validation | 15 subjects TMS-EEG + resting EEG (Sarasso et al., 2015) | **Not bundled**; synthetic multi-seed drug-like regime comparison illustrates Figs. 4–5 linear separability |

# %% [markdown]
# ## 1. Connectome Loading & Inspection
#
# We load TVB's bundled 68-region Desikan–Killiany connectome, symmetrize it, and scale each row sum to `24.0` so that the global coupling axis $G \in [0.27, 0.69]$ maps onto the downstate → cascade-fluid → upstate transition reported in the paper (`G ≈ 0.56`) at the true paper noise amplitude ($\sigma = 0.036$).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models import MontbrioPazoRoxin
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra
from tvb.analyzers.complexity import compute_fluidity, compute_lzc
from paper_reproductions import breyton2025 as br, data_utils

sc = br.load_symmetric_dk68(speed_m_s=4.0, row_scale=24.0)
w = sc["weights"]
print(
    f"DK-68 symmetric SC: shape={w.shape} | row_sum range=[{w.sum(axis=1).min():.2f}, {w.sum(axis=1).max():.2f}] | "
    f"max delay={sc['delays_s'].max() * 1000.0:.1f} ms"
)

# %% [markdown]
# ## 2. Declarative `ExprModel`, `Subnetwork` & Built-in `MontbrioPazoRoxin` Parity
#
# We explicitly construct `BreytonMPRModel` (`ExprModel.from_equations`), verify C++ `ExprVm` single-step parity against its NumPy `dfun`, and verify exact mathematical equivalence with TVB's built-in `models.MontbrioPazoRoxin` at identical parameters ($\bar{\eta}=-5, \Delta=1, J=15$).

# %%
mpr_expr = br.BreytonMPRModel(
    Delta=np.array([1.0]), eta=np.array([-5.0]), J=np.array([15.0]), tau=np.array([1.0]), I_ext=np.array([0.0])
)
mpr_builtin = MontbrioPazoRoxin(
    Delta=np.array([1.0]), eta=np.array([-5.0]), J=np.array([15.0]), tau=np.array([1.0]), I=np.array([0.0]), cr=np.array([1.0]), cv=np.array([0.0])
)
x_test = np.array([[[0.25], [0.9]], [[-1.5], [-0.4]]], dtype=np.float64)
c_test = np.array([[[0.3], [0.8]]], dtype=np.float64)
c_builtin = np.array([[[0.3], [0.8]], [[0.3], [0.8]]], dtype=np.float64)
diff_builtin = float(np.max(np.abs(mpr_expr.dfun(x_test, c_test) - mpr_builtin.dfun(x_test, c_builtin))))
diff_exprvm = data_utils.verify_exprvm_parity(mpr_expr, x_test, c_test)

sigma_base = 0.036  # paper Fig. 2b working-point noise std
nsig_base = 0.5 * (sigma_base ** 2)  # TVB Additive uses g(x) = sqrt(2 * nsig) = sigma
ctx_sn = Subnetwork(
    name="ctx",
    model=mpr_expr,
    scheme=integrators.HeunStochastic(
        dt=0.005, noise=integrators.noise.Additive(nsig=np.array([nsig_base, nsig_base])[:, None, None], noise_seed=42)
    ),
    nnodes=w.shape[0],
)
ctx_sn.projections = [intra(ctx_sn, "r", "r", weights=w, lengths=sc["lengths_mm"], cv=sc["speed_m_s"], coupling=Linear(a=0.56))]
net_base = NetworkSet(subnets=[ctx_sn]).configure()
print(f"Parity — ExprModel vs built-in MPR: max|Δ|={diff_builtin:.2e} | ExprVm C++ vs NumPy: max|Δ|={diff_exprvm:.2e}")
print(f"Noise check: target sigma={sigma_base:.3f} -> nsig=0.5*sigma^2={nsig_base:.6f} -> sqrt(2*nsig)={np.sqrt(2.0*nsig_base):.3f}")
print(f"NetworkSet subnets: {[s.name for s in net_base.subnets]} | sweep params: {list(nb.available_sweep_params(net_base))[:6]}")

# %% [markdown]
# ## 3. Parameter Sweep Across $(G, \sigma)$ via `nb.sweep` (Figs. 2–3)
#
# Because TVB's `noise.Additive` applies `g(x) = sqrt(2 * nsig)` and `ctx.noise_scale` multiplies `g(x) * sqrt(dt)` linearly, we initialize `nsig = 0.5 * 0.036² = 6.48e-4` on both `(r, V)` so the Wiener increment std is exactly $\sigma = 0.036$ at `noise_scale = 1.0`. Sweeping an `8 × 5` grid of global coupling $G \in [0.27, 0.69]$ and true noise std $\sigma \in [0.016, 0.056]$ (spanning paper Fig. 2–3 values `0.022, 0.036, 0.056`; `42,000` steps at `dt = 0.005`, `monitor_period = 30`, discarding the first `450` samples = `67.5` model units) reproduces the downstate → cascade-fluid (`G ≈ 0.51–0.57`) → saturated upstate (`G ≥ 0.63`) transition.
#
# > **Demo-scale metric caveats**:
# > - **Cascades AUC**: Averaging spatially across nodes *before* z-scoring and rectifying (`|z(mean_i(r_i(t)))|`) suppresses incoherent noise and restores sensitivity to synchronized coactivation excursions relative to per-node `mean(|z_i|)`.
# > - **Fluidity (`Var(dFC)`)**: `compute_regime_metrics` delegates directly to TVB's `tvb.analyzers.complexity.compute_fluidity` (which defaults to `exclude_overlap=True`). On a single seed, `Fluidity` can fluctuate near the transition `G = 0.51–0.69`; averaging the `(G, σ)` grid over **3 seeds** stabilizes the transition maps in Figs. 3B–F.
# > - **Noise placement**: `paper.xml` does not specify whether additive white noise enters `V` only or both `(r, V)`; applying equal `σ` to `(r, V)` enables spontaneous down→up excursions near `G = 0.52–0.57` at the paper's `σ = 0.036`.

# %%
g_vals = np.linspace(0.27, 0.69, 8)
sig_vals = np.linspace(0.016, 0.056, 5)
noise_scales = sig_vals / sigma_base
ic0 = br.make_downstate_ic(w.shape[0])
n_steps, m_period, burn_in = 42000, 30, 450
dt = 0.005

grid_seeds = (42, 43, 44)
keys = ("cascades_auc", "gap", "lzc", "repertoire", "fluidity_var", "fluidity_tvb")
grids = {k: np.zeros((len(sig_vals), len(g_vals)), dtype=np.float64) for k in keys}
for sd in grid_seeds:
    sw_s = nb.sweep(
        net_base,
        n_steps,
        params={"ctx.intra.a": g_vals, "ctx.noise_scale": noise_scales},
        grid=True,
        initial_states=[ic0],
        monitor_period=m_period,
        seed=sd,
        n_workers=4,
        device="cpu",
    )
    if sd == grid_seeds[0]:
        traces = np.asarray(sw_s.tavg["ctx"][:, burn_in:, 0, :, 0], dtype=np.float64)
        v_traces = np.asarray(sw_s.tavg["ctx"][:, burn_in:, 1, :, 0], dtype=np.float64)
        t_arr = (np.arange(traces.shape[1], dtype=np.float64) + burn_in) * (dt * m_period)
    r_sd = np.asarray(sw_s.tavg["ctx"][:, burn_in:, 0, :, 0], dtype=np.float64)
    v_sd = np.asarray(sw_s.tavg["ctx"][:, burn_in:, 1, :, 0], dtype=np.float64)
    for idx in range(len(g_vals) * len(sig_vals)):
        gi = idx // len(sig_vals)
        si = idx % len(sig_vals)
        m = br.compute_regime_metrics(r_sd[idx], v_tn=v_sd[idx], dt_sample=dt * m_period)
        for k in keys:
            grids[k][si, gi] += m[k] / len(grid_seeds)

mid_s = 2  # sigma = 0.036 (nsig = 6.48e-4)
print(f"Grid finite: {bool(np.all(np.isfinite(traces)))} | shape: {traces.shape}")
print(f"At σ={sig_vals[mid_s]:.3f} (nsig={0.5*sig_vals[mid_s]**2:.2e}) — G vals: {np.round(g_vals, 2)}")
print(f"  Cascades AUC:   {np.round(grids['cascades_auc'][mid_s], 3)}")
print(f"  GAP (on V):     {np.round(grids['gap'][mid_s], 2)}")
print(f"  Fluidity (Var): {np.round(grids['fluidity_var'][mid_s], 4)}")
print(f"  LZC (r>0.7):    {np.round(grids['lzc'][mid_s], 3)}")
print(f"  Repertoire:     {grids['repertoire'][mid_s].astype(int)}")

# Cross-check built-in TVB analyzers on the working-point trace (G = 0.57, sigma = 0.036)
wp_gi = 5
wp_idx = wp_gi * len(sig_vals) + mid_s
r_wp = traces[wp_idx]
print(
    f"Working point (G={g_vals[wp_gi]:.2f}, σ={sig_vals[mid_s]:.3f}) — "
    f"TVB compute_fluidity={compute_fluidity(r_wp, window_size=30, window_step=10):.4f}, "
    f"TVB compute_lzc={compute_lzc((r_wp > 0.7).astype(float).ravel(), binarize='mean'):.3f}"
)

# Plot Fig. 2: weak, fluid working point, and strong coupling
regime_list = [
    (f"Weak (G={g_vals[0]:.2f})", traces[0 * len(sig_vals) + mid_s]),
    (f"Working point (G={g_vals[wp_gi]:.2f})", traces[wp_gi * len(sig_vals) + mid_s]),
    (f"Strong (G={g_vals[7]:.2f})", traces[7 * len(sig_vals) + mid_s]),
]
fig_2 = br.plot_fig2_regimes(t_arr, regime_list)
plt.show()

# %% [markdown]
# ## 4. Perturbational Complexity (`sPCI`) Across Regimes (Fig. 2–supp 1 & Fig. 3)
#
# We apply a brief single-pulse current (`mosaic.single_pulse_stim`) to cortical region 10 (`V` variable) and compare post-stimulus Lempel–Ziv complexity against an identical-seed unstimulated baseline (`sPCI = LZ_stim / LZ_baseline`).
#
# > **Consistent sPCI formula**: At weak coupling (`G = 0.27–0.48`) and saturated upstate (`G = 0.65`), baseline activity is nearly constant (`LZ_base < 0.05`), so the ratio `LZ_stim / LZ_base` is undefined/inflated. `compute_spci_ratio` delivers the pulse **after burn-in (`stim_onset = 80.0`, `resp_window = 40.0`, `sim_len = 140.0`)** and masks points with `LZ_base < 0.05` as `NaN` (plotted with hollow markers). Each point runs **5 matched seeds** (`42–46`); when only a subset survives `LZ_base >= 0.05`, `LZ_base`, `LZ_stim`, and `sPCI` are all averaged over that **same valid seed subset** and `n_valid/n_seeds` is reported explicitly (with all-seed averages shown separately when they differ).

# %%
g_spci = np.array([0.27, 0.48, 0.54, 0.56, 0.58, 0.60, 0.65])
spci_out = [
    br.compute_spci_ratio_multiseed(
        sc, g=float(gv), seeds=(42, 43, 44, 45, 46), nsig_r=nsig_base, nsig_v=nsig_base, stim_node=10, stim_amp=2.5
    )
    for gv in g_spci
]
spci_vals = np.array([r["spci"] for r in spci_out], dtype=np.float64)
for gv, res in zip(g_spci, spci_out):
    nv, ns = res["n_valid"], res["n_seeds"]
    if res["spci_guarded"]:
        guard = f" [MASKED n_valid={nv}/{ns}; all-seed LZ_base={res['lz_base_all']:.3f}, add={res['spci_additive']:.3f}]"
    else:
        sub_note = f" (all-seed LZ_base={res['lz_base_all']:.3f})" if nv < ns else ""
        guard = f" [n_valid={nv}/{ns}, ratio-of-valid-means={res['spci_raw']:.3f}{sub_note}]"
    sp_str = f"{res['spci']:.3f}" if np.isfinite(res["spci"]) else "NaN"
    print(f"G={gv:.2f}: LZ_base={res['lz_base']:.3f} | LZ_stim={res['lz_stim']:.3f} | sPCI={sp_str} (±{res['spci_sem']:.3f}){guard}")

fig_2s1 = br.plot_fig2s1_perturbation([
    (f"Weak (G={g_spci[0]:.2f})", spci_out[0]),
    (f"Working pt (G={g_spci[2]:.2f})", spci_out[2]),
    (f"Strong (G={g_spci[-1]:.2f})", spci_out[-1]),
])
plt.show()

# %%
fig_3 = br.plot_fig3_parameter_space(g_vals, sig_vals, grids, (g_spci, spci_vals))
plt.show()

# %% [markdown]
# ## 5. Synthetic Drug-Like State Comparison & Linear Separability (Figs. 4–5 Analog)
#
# Empirical TMS-EEG / resting-EEG recordings from Sarasso et al. (2015) are not bundled in this repository. To illustrate the paper's core prediction (Figs. 4–5), we simulate 4 seeds per synthetic state (Wake-like fluid working point, Ketamine-like elevated noise, Propofol-like and Xenon-like subcritical coupling) and report 1D linear classification accuracies for *Conscious vs. Unconscious* and *Wake vs. Anesthesia*.

# %%
state_res = br.run_synthetic_state_classification(sc, dt=0.005, n_steps=36000, burn_in_samples=450, monitor_period=30, n_seeds=4)
y_con = np.array([r["conscious"] for r in state_res["rows"]], dtype=bool)
y_ane = np.array([r["anesthetized"] for r in state_res["rows"]], dtype=bool)
for k in ("fluidity_var", "repertoire", "lzc", "gap", "lzc_z", "repertoire_z"):
    vals = np.array([r[k] for r in state_res["rows"]], dtype=np.float64)
    a_c, _ = br.best_1d_linear_accuracy(vals, y_con)
    a_a, _ = br.best_1d_linear_accuracy(vals, y_ane)
    print(f"{k:12s}: conscious-acc={a_c*100:5.1f}% | wake/anesth-acc={a_a*100:5.1f}%")
fig_45 = br.plot_figs45_synthetic_states(state_res)
plt.show()
