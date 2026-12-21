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
# - **Coactivation cascades (AUC)**: Mean absolute value across nodes of the per-region z-scored firing rate, averaged across time.
# - **Fluidity**: $\mathrm{Var}[\mathrm{UpperTri}(\mathrm{dFC} - B)]$ where $B_{ij} = 1$ removes overlapping sliding windows (cross-checked against `tvb.analyzers.complexity.compute_fluidity`).
# - **Global Activation Potential (GAP)**: $\mathrm{GAP} = \max_t \left|\frac{d\,\mathrm{RSS}(t)}{dt}\right|$ with $\mathrm{RSS}(t) = \sqrt{\sum_i z_i(t)^2}$, computed on z-scored **membrane potential $V_i(t)$** (matching Breyton et al., 2025).
# - **Lempel–Ziv complexity ($\mathrm{LZ}_L$)**: Normalized Kaspar–Schuster LZ76 complexity on firing rates binarized at $r > 0.7$ via `tvb.analyzers.complexity.compute_lzc(..., binarize="mean")`.
# - **Functional repertoire**: Count of unique binarized network activation patterns across time.
# - **Synthetic PCI ($\mathrm{sPCI}$)**: Ratio $\mathrm{LZ}_{\mathrm{stim}} / \mathrm{LZ}_{\mathrm{baseline}}$ using identical noise seeds with vs. without a single-pulse stimulus.
#
# ## Paper vs. Demo Scope
# | Aspect | Breyton et al. (2025) | This Demo |
# |---|---|---|
# | Connectome | HCP 84-region DK (cortical + subcortical) | TVB bundled `connectivity_68.zip` (symmetrized, row-sum scaled to 10 so $G$ spans $[0.2, 0.75]$) |
# | Node model | Montbrió–Pazó–Roxin ($\bar{\eta}=-5, \Delta=1, J=15$) | `ExprModel.from_equations` matching Eqs. (2)–(4) with stability bounds (`r ∈ [0, 6]`, `V ∈ [-15, 15]`) |
# | Parameter sweep | Dense $(G, \sigma)$ grid, 140 trials/node for sPCI | 8×5 $(G, \sigma)$ grid via `nb.sweep(..., device="cpu")` + 5-point `sPCI` slice |
# | Empirical validation | 15 subjects TMS-EEG + resting EEG (Sarasso et al., 2015) | **Not bundled**; synthetic multi-seed drug-like regime comparison illustrates Figs. 4–5 linear separability |

# %% [markdown]
# ## 1. Connectome Loading & Inspection
#
# We load TVB's bundled 68-region Desikan–Killiany connectome, symmetrize it, and scale each row sum to `10.0` so that the global coupling axis $G \in [0.20, 0.75]$ maps directly onto the downstate → cascade-fluid → upstate transition reported in the paper (`G ≈ 0.56`).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.models import MontbrioPazoRoxin
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra
from tvb.analyzers.complexity import compute_fluidity, compute_lzc
from paper_reproductions import breyton2025 as br, data_utils

sc = br.load_symmetric_dk68(speed_m_s=4.0, row_scale=10.0)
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

ctx_sn = Subnetwork(
    name="ctx",
    model=mpr_expr,
    scheme=integrators.HeunStochastic(
        dt=0.005, noise=integrators.noise.Additive(nsig=np.array([0.015, 0.10])[:, None, None], noise_seed=42)
    ),
    nnodes=w.shape[0],
)
ctx_sn.projections = [intra(ctx_sn, "r", "r", weights=w, lengths=sc["lengths_mm"], cv=sc["speed_m_s"], coupling=Linear(a=0.54))]
net_base = NetworkSet(subnets=[ctx_sn]).configure()
print(f"Parity — ExprModel vs built-in MPR: max|Δ|={diff_builtin:.2e} | ExprVm C++ vs NumPy: max|Δ|={diff_exprvm:.2e}")
print(f"NetworkSet subnets: {[s.name for s in net_base.subnets]} | sweep params: {list(nb.available_sweep_params(net_base))[:6]}")

# %% [markdown]
# ## 3. Parameter Sweep Across $(G, \sigma_V)$ via `nb.sweep` (Figs. 2–3)
#
# We sweep an `8 × 5` grid of global coupling $G \in [0.20, 0.72]$ and membrane-potential noise $\sigma_V \in [0.04, 0.16]$ (`30,000` steps at `dt = 0.005`, `monitor_period = 30`, discarding the first `100` samples as transient). We evaluate all spontaneous metrics from the paper (with `GAP` computed on membrane potential `V`) and inspect characteristic regimes matching **Fig. 2**.
#
# > **Demo-scale metric caveats**:
# > - **Cascades AUC (`≈ 0.80`)**: Because each region is z-scored independently before taking $\langle |z_i(t)| \rangle$, stationary Gaussian noise yields $\mathbb{E}[|Z|] = \sqrt{2/\pi} \approx 0.798$. This compresses Panel B into a narrow band (`~[0.73, 0.84]`) where weak noise-dominated coupling (`G = 0.20`) can score slightly above strong coupling (`G = 0.72`).
# > - **Fluidity (`Var(dFC)`)**: Non-overlapping `Fluidity` is nearly flat (`~0.0004–0.0007`) across this compact `(G, σ_V)` grid, whereas TVB's `compute_fluidity` reports a larger value (`~0.013`) because it includes overlapping window pairs (`k = 1` vs non-overlapping `k = offset`).
# > - **Sustained oscillations**: In this short single-seed run, both `G = 0.50` and `G = 0.72` lock rapidly into sustained high-rate oscillations rather than lingering in intermittent cascades.

# %%
g_vals = np.linspace(0.20, 0.72, 8)
noise_scales = np.array([0.4, 0.7, 1.0, 1.3, 1.6])
sig_vals = 0.10 * noise_scales
ic0 = br.make_downstate_ic(w.shape[0])
n_steps, m_period = 30000, 30
dt = 0.005

sw = nb.sweep(
    net_base,
    n_steps,
    params={"ctx.intra.a": g_vals, "ctx.noise_scale": noise_scales},
    grid=True,
    initial_states=[ic0],
    monitor_period=m_period,
    device="cpu",
)
# sw.tavg["ctx"] has shape (len(g_vals) * len(sig_vals), T, 2, N, 1) with voi = ("r", "V")
traces = np.asarray(sw.tavg["ctx"][:, 100:, 0, :, 0], dtype=np.float64)
v_traces = np.asarray(sw.tavg["ctx"][:, 100:, 1, :, 0], dtype=np.float64)
t_arr = np.arange(traces.shape[1], dtype=np.float64) * (dt * m_period)

keys = ("cascades_auc", "gap", "lzc", "repertoire", "fluidity_var", "fluidity_tvb")
grids = {k: np.zeros((len(sig_vals), len(g_vals)), dtype=np.float64) for k in keys}
for idx in range(len(g_vals) * len(sig_vals)):
    gi = idx // len(sig_vals)
    si = idx % len(sig_vals)
    m = br.compute_regime_metrics(traces[idx], v_tn=v_traces[idx], dt_sample=dt * m_period)
    for k in keys:
        grids[k][si, gi] = m[k]

mid_s = 2  # nsig_v = 0.10
print(f"Grid finite: {bool(np.all(np.isfinite(traces)))} | shape: {traces.shape}")
print(f"At σ_V={sig_vals[mid_s]:.2f} — G vals: {np.round(g_vals, 2)}")
print(f"  Cascades AUC:   {np.round(grids['cascades_auc'][mid_s], 3)}")
print(f"  GAP (on V):     {np.round(grids['gap'][mid_s], 2)}")
print(f"  Fluidity (Var): {np.round(grids['fluidity_var'][mid_s], 4)}")
print(f"  LZC (r>0.7):    {np.round(grids['lzc'][mid_s], 3)}")
print(f"  Repertoire:     {grids['repertoire'][mid_s].astype(int)}")

# Cross-check built-in TVB analyzers on the working-point trace
wp_idx = 4 * len(sig_vals) + mid_s
r_wp = traces[wp_idx]
print(
    f"Working point (G={g_vals[4]:.2f}, σ={sig_vals[mid_s]:.2f}) — "
    f"TVB compute_fluidity={compute_fluidity(r_wp, window_size=30, window_step=10):.4f}, "
    f"TVB compute_lzc={compute_lzc((r_wp > 0.7).astype(float).ravel(), binarize='mean'):.3f}"
)

# Plot Fig. 2: weak, fluid working point, and strong coupling
regime_list = [
    (f"Weak (G={g_vals[0]:.2f})", traces[0 * len(sig_vals) + mid_s]),
    (f"Working point (G={g_vals[4]:.2f})", traces[4 * len(sig_vals) + mid_s]),
    (f"Strong (G={g_vals[7]:.2f})", traces[7 * len(sig_vals) + mid_s]),
]
fig_2 = br.plot_fig2_regimes(t_arr, regime_list)
plt.show()

# %% [markdown]
# ## 4. Perturbational Complexity (`sPCI`) Across Regimes (Fig. 2–supp 1 & Fig. 3)
#
# We apply a brief single-pulse current (`mosaic.single_pulse_stim`) to cortical region 10 (`V` variable) and compare post-stimulus Lempel–Ziv complexity against an identical-seed unstimulated baseline (`sPCI = LZ_stim / LZ_baseline`).
#
# > **Small-denominator guard note**: At weak coupling (`G = 0.20`), baseline activity is nearly silent (`LZ_base ≈ 0.03`), so the raw ratio `LZ_stim / LZ_base` inflates artificially (`~1.78`). When `LZ_base < 0.05`, `compute_spci_ratio` reports the bounded offset `1 + (LZ_stim - LZ_base)` while printing the raw ratio for transparency. Across the active range (`G = 0.35–0.72`), this single-seed demo yields a nearly flat `sPCI ≈ 1.00–1.06` rather than the paper's multi-trial (140 trials/node) inverted-U peak.

# %%
g_spci = np.array([0.20, 0.35, 0.50, 0.58, 0.72])
spci_out = [
    br.compute_spci_ratio(sc, g=float(gv), nsig_r=0.015, nsig_v=0.10, stim_node=10, stim_amp=2.5)
    for gv in g_spci
]
spci_vals = np.array([r["spci"] for r in spci_out], dtype=np.float64)
for gv, res in zip(g_spci, spci_out):
    guard = f" [low-baseline guard; raw={res['spci_raw']:.3f}]" if res["spci_guarded"] else ""
    print(f"G={gv:.2f}: LZ_base={res['lz_base']:.3f} | LZ_stim={res['lz_stim']:.3f} | sPCI={res['spci']:.3f}{guard}")

fig_2s1 = br.plot_fig2s1_perturbation([
    (f"Weak (G={g_spci[0]:.2f})", spci_out[0]),
    (f"Working pt (G={g_spci[2]:.2f})", spci_out[2]),
    (f"Strong (G={g_spci[4]:.2f})", spci_out[4]),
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
state_res = br.run_synthetic_state_classification(sc, dt=0.005, n_steps=24000, monitor_period=30, n_seeds=4)
y_con = np.array([r["conscious"] for r in state_res["rows"]], dtype=bool)
y_ane = np.array([r["anesthetized"] for r in state_res["rows"]], dtype=bool)
for k in ("fluidity_var", "repertoire", "lzc", "gap"):
    vals = np.array([r[k] for r in state_res["rows"]], dtype=np.float64)
    a_c, _ = br.best_1d_linear_accuracy(vals, y_con)
    a_a, _ = br.best_1d_linear_accuracy(vals, y_ane)
    print(f"{k:12s}: conscious-acc={a_c*100:5.1f}% | wake/anesth-acc={a_a*100:5.1f}%")
fig_45 = br.plot_figs45_synthetic_states(state_res)
plt.show()
