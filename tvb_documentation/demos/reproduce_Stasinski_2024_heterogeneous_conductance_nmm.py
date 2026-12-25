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
# # Reproducing Stasinski et al. (2024): Homeodynamic Feedback Inhibition Control in Whole-Brain Simulations
#
# **Citation**: Stasinski, J., Taher, H., Meier, J. M., Schirner, M., Perdikis, D., Ritter, P., Graham, L. J., & Kaiser, M. (2024).
# *Homeodynamic feedback inhibition control in whole-brain simulations*.
# **PLOS Computational Biology**, 20(11), e1012595. DOI: [10.1371/journal.pcbi.1012595](https://doi.org/10.1371/journal.pcbi.1012595).
#
# ## Mathematical Formulation: Jansen–Rit with Dynamic FIC (Eqs. 1–6, Table 1)
# Each cortical node $i$ contains pyramidal projection cells ($y_0$), excitatory interneurons ($y_1$), and inhibitory interneurons ($y_2$) augmented by a **heterogeneous adaptive inhibitory scaling** $w_{\mathrm{FIC},i}(t)$:
#
# $$\dot{y}_{0,i} = y_{3,i}, \quad \dot{y}_{3,i} = A a\, S[y_{1,i} - w_{\mathrm{FIC},i}\, y_{2,i}] - 2a y_{3,i} - a^2 y_{0,i},$$
# $$\dot{y}_{1,i} = y_{4,i}, \quad \dot{y}_{4,i} = A a\,[c_2 S(c_1 y_{0,i}) + I_{\mathrm{ext},i}(t)] - 2a y_{4,i} - a^2 y_{1,i},$$
# $$\dot{y}_{2,i} = y_{5,i}, \quad \dot{y}_{5,i} = B b\, c_4 S[c_3 y_{0,i}] - 2b y_{5,i} - b^2 y_{2,i},$$
# $$S(v) = \frac{2\nu_{\max}}{1 + \exp(r(v_0 - v))}, \quad I_{\mathrm{ext},i}(t) = \mu + G \sum_j C_{ij}\, S[y_{1,j}(t-\theta_{ij}) - w_{\mathrm{FIC},j} y_{2,j}(t-\theta_{ij})].$$
#
# During the deterministic **tuning phase**, two slow activity detectors ($y_{0d,i}, y_{2d,i}$) drive homeodynamic inhibitory plasticity (Vogels–Sprekeler rule, Eqs. 4A–4C):
#
# $$\tau_d \dot{y}_{0d,i} = y_{0,i} - y_{0d,i}, \qquad \tau_d \dot{y}_{2d,i} = y_{2,i} - y_{2d,i}, \qquad \dot{w}_{\mathrm{FIC},i} = \eta\, y_{2d,i}\,(y_{0d,i} - y_0^{\mathrm{target}}).$$
#
# Once converged, $w_{\mathrm{FIC},i}$ is frozen to $p_{\mathrm{FIC},i}$ for stochastic post-FIC simulations (Eqs. 5A–5B) and compared against no-FIC ($p_{\mathrm{FIC},i}=1$) using static FC, sliding-window FCD, Multimodal Factor $\mathrm{MMF} = (d_1 R_{\mathrm{FC}} + d_2 (1 - \mathrm{KSD}_{\mathrm{FCD}})) / (d_1 + d_2)$ (Eq. 6), Welch PSD, and Poincaré recurrence maps ($c = 6\text{ mV}$).
#
# ## Paper vs. Demo Scope
# | Aspect | Stasinski et al. (2024) | This Demo |
# |---|---|---|
# | Connectome | HCP 84-region DK (68 ctx + 16 subctx), $v=5\text{ m/s}$ | Bundled TVB `connectivity_68.zip` (DK-68), $v=5\text{ m/s}$ |
# | Long-range coupling | Delayed $S[y_{1,j} - w_{\mathrm{FIC},j} y_{2,j}]$ | Classic 2-cvar `SigmoidalJansenRit(a=1.0, cmin=0.0, cmax=0.005, midpoint=6.0, r=0.56)` on `("y1", "y2f")` with 2 ms low-pass state `y2f ≈ wFIC * y2` (matching Eq. 3) |
# | Table 1 $\nu_{\max}$ | Printed `0.0025 s⁻¹` (unit typo for `ms⁻¹`) | `0.0025 ms⁻¹` ($= 2.5\text{ s}^{-1}$, consistent with $a=0.1\text{ ms}^{-1}$) |
# | Small-net sweep (Fig. 5) | 250 s deterministic per $(\tau_d, \eta, G)$, `×` at `err ≤ 1%` | 12 s deterministic `nb.sweep` grid over $3 \times 3$ $(\tau_d, \eta)$, `×` at `err ≤ 5%` |
# | Whole-brain tuning & noise (Eq. 5B) | Deterministic tune + post-FIC `σ = 1e-7` | Noisy tune (`nsig=5e-7`, `σ=1e-3`) + post-FIC/no-FIC `nsig=1e-6` (`σ=1.41e-3`, `~14,000×` paper) — **inverts Figs. 8B & 15 directions** (see Sections 5–6) |
# | Whole-brain runs & BOLD input | 4 min tune + 3 min PSP + 30 min BOLD from `PSP = y1 - wFIC*y2` | 20 s tune + 30 s stochastic post-FIC/no-FIC (`stephan2007_3t` BOLD, `TR=720 ms`) fed non-negative pyramidal output `y0` (not `PSP`) |
# | Empirical HCP target | HCP Young Adult FC & FCD | Not bundled; FCD/MMF demonstrated self-consistently across post-FIC vs no-FIC |

# %% [markdown]
# ## 1. Connectome Loading & Structural In-Degree Inspection
#
# We load the bundled 68-region Desikan–Killiany connectome at axonal speed `v = 5 m/s` (matching Paper Table 1) and inspect its weight range, delays, and node in-degrees (which determine each node's uncoupled external-current shift $d_i R(t)$ in Eq. 9).

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers.fcd import compute_fc, compute_sw_fcd
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.simulator import backend as nb
from tvb.simulator.mosaic import Simulator
from paper_reproductions import data_utils, stasinski2024 as st

dk68 = data_utils.load_dk68_connectome(speed_m_s=5.0)
w_raw = np.array(dk68["weights_raw"], dtype=np.float64, copy=True)
np.fill_diagonal(w_raw, 0.0)
w_dk = w_raw / max(float(np.mean(w_raw.sum(axis=1))), 1e-12)
indeg_dk = w_dk.sum(axis=1)
print(
    f"DK-68 shape: {w_dk.shape} | speed: {dk68['speed_m_s']} m/s | "
    f"max delay: {dk68['delays_s'].max() * 1000.0:.1f} ms | "
    f"in-degree range: [{indeg_dk.min():.3f}, {indeg_dk.max():.3f}]"
)

# %% [markdown]
# ## 2. Declarative `ExprModel` Setup & `ExprVm` Parity Check
#
# We inspect the declarative `JansenRitDFICExpr` class built via `ExprModel.from_equations(...)` with `coupling[0]`, verify C++ `ExprVm` single-step parity against its synthesized NumPy `dfun`, and compute the single-node fixed-point bifurcation landscape (Figs. 2–3), revealing the attractor gap `y0 ∈ [0.02, 0.095]` mV.

# %%
jr_model = st.JansenRitDFICExpr(mu=np.array([0.09]), G=np.array([10.0]), y0_target=np.array([0.01]))
ic_parity = st.build_jr_dfic_ic(2, y0_init=0.01, w_init=1.0, seed=0)
diff = data_utils.verify_exprvm_parity(jr_model, ic_parity, np.zeros((1, 2, 1)))
print(f"JansenRitDFICExpr nvar={jr_model._nvar} | params={len(jr_model.parameter_names)} | ExprVm max|Δ|={diff:.2e}")

i_grid = np.linspace(-0.05, 0.40, 46)
w_grid = np.linspace(0.5, 2.5, 21)
bif = st.compute_bifurcation_landscape(i_grid, w_grid)
print(f"Found {bif['fp_y0_s'].size} stable and {bif['fp_y0_u'].size} unstable fixed points across I_ext ∈ [-0.05, 0.40]")
fig_bif = st.plot_fig2_3_bifurcation(bif)
plt.show()

# %% [markdown]
# ## 3. Single-Node Homeodynamic dFIC Trajectories (Fig. 4)
#
# We simulate an isolated Jansen–Rit node (`G = 0`) across three representative `(I_ext, y0_target)` cases comparing active dFIC (`η = 0.005`, `τ_d = 400 ms`) against frozen no-FIC (`η = 0`).

# %%
cases = st.run_single_node_dfic_cases(sim_len_ms=12000.0)
for c in cases:
    print(
        f"{c['title']}: target={c['y0_target']:.3f} | "
        f"dFIC final y0d={c['y0d_on'][-1]:.4f}, wFIC={c['w_on'][-1]:.3f} | "
        f"no-FIC final y0d={c['y0d_off'][-1]:.4f}"
    )
fig_4 = st.plot_fig4_single_node(cases)
plt.show()

# %% [markdown]
# ## 4. Small-Network `(τ_d, η)` Convergence Sweep via `backend.sweep` (Figs. 5–6)
#
# On a 4-node directed test network (`G = 10`, `y0_target = 0.103`), we execute a `3 × 3` grid sweep over `(τ_d, η)` using `tvb.simulator.backend.sweep(..., grid=True)` and inspect how converged inhibitory weights `p_FIC,i` scale monotonically with node in-degree.

# %%
small = st.make_small_network_4(seed=42)
tau_vals = np.array([100.0, 400.0, 1000.0])
eta_vals = np.array([0.001, 0.005, 0.01])
ns_small = st.build_dfic_mosaic(
    small["weights"], small["lengths_mm"], mu=0.14, G=10.0, y0_target=0.103, adapt_on=1.0, dt=1.0, tavg_period=10.0
)
ic_small = st.build_jr_dfic_ic(4, y0_init=0.115, w_init=1.0, seed=42)
sw_small = nb.sweep(
    ns_small, 12000,
    params={"model.tau_d": tau_vals, "model.eta": eta_vals},
    grid=True, initial_states=[ic_small], n_workers=3, monitor_period=10,
)
y0_tail = sw_small.tavg["ctx"][:, -200:, 0, :, 0].mean(axis=(1, 2))
err_pct = 100.0 * np.abs(y0_tail - 0.103) / 0.103
err_grid = err_pct.reshape(len(tau_vals), len(eta_vals))
pfic_by_g = {}
for g_val in (1.0, 10.0, 25.0):
    ns_g = st.build_dfic_mosaic(
        small["weights"], small["lengths_mm"], mu=0.14, G=g_val, y0_target=0.103, eta=0.005, tau_d=400.0, dt=1.0, tavg_period=10.0
    )
    sim_g = Simulator(nets=ns_g, simulation_length=12000.0, backend="cpp").configure()
    sim_g.run(initial_conditions=[ic_small])
    _, yg = sim_g.local_results["ctx"][0]
    pfic_by_g[g_val] = yg[-200:, 4, :, 0].mean(axis=0)
print(f"Small-network sweep err% range: [{err_grid.min():.2f}%, {err_grid.max():.2f}%]")
fig_56 = st.plot_fig5_6_small_net(tau_vals, eta_vals, err_grid, small["weights"].sum(axis=1), pfic_by_g)
plt.show()

# %% [markdown]
# ## 5. Whole-Brain DK-68 Tuning & Stochastic Post-FIC vs No-FIC (Figs. 7–8)
#
# We tune `w_FIC,i` across the 68-node DK connectome in the presence of weak stochastic noise (`nsig = 5×10⁻⁷`, so nodes explore the limit-cycle regime while adapting; `G = 11`, `y0_target = 0.01`, `μ = 0.09`, `τ_d = 400 ms`, `η = 0.005`), freeze the converged `p_FIC,i` weights, and run paired 30 s stochastic simulations (`HeunStochastic`, `nsig = 10⁻⁶`, i.e. noise amplitude $\sqrt{2\cdot 10^{-6}} \approx 1.41\times 10^{-3}$, `dt = 1 ms`) for **post-FIC** vs **no-FIC** (`p_FIC,i = 1`). We then inspect node-averaged Welch power spectra via `tvb.analyzers.spectral.compute_welch_psd`.
#
# > **Key diagnostic & qualitative-inversion caveat (vs. Stasinski et al., 2024)**: On the bundled DK-68 connectome at `μ = 0.09, G = 11, y0_target = 0.01`, exact deterministic tuning (`nsig = 0`) followed by paper Eq. (5B) noise (`σ = 10⁻⁷`, `nsig = 0.5 × 10⁻¹⁴`) leaves both post-FIC and no-FIC locked at the low fixed point (`p_FIC ∈ [1.004, 1.096]`, `1.00` regime visited, `PSP SD = 0.0004` vs. `0.094 mV`). This demo therefore uses weak tuning noise (`nsig = 5×10⁻⁷`, `σ = 10⁻³`) and larger simulation noise (`nsig = 10⁻⁶`, `σ = 1.41×10⁻³`, **~14,000×** paper Eq. 5B `10⁻⁷`) so nodes visit the limit-cycle regime and learn heterogeneous `p_FIC,i` weights (`[1.607, 2.049]`, mean `1.821`). Consequently, `post-FIC` suppresses `mean y0` toward `0.01` (`0.0149` vs. `no-FIC = 0.0542`) — **inverting** the Fig. 8B PSD ratio relative to the paper (`post-FIC` θ/α PSD is **~8× lower** than `no-FIC`, rather than higher) and inverting Fig. 15 regime switching (Section 6).

# %%
target_wb = 0.01
g_wb = 11.0
ic_wb = st.build_jr_dfic_ic(68, y0_init=0.008, w_init=1.0, seed=123)
ns_tune = st.build_dfic_mosaic(
    w_dk, dk68["lengths_mm"], mu=0.09, G=g_wb, y0_target=target_wb,
    eta=0.005, tau_d=400.0, adapt_on=1.0, dt=1.0, nsig=5e-7, tavg_period=10.0, seed=7,
)
sim_tune = Simulator(nets=ns_tune, simulation_length=20000.0, backend="cpp").configure()
sim_tune.run(initial_conditions=[ic_wb])
_, y_tune = sim_tune.local_results["ctx"][0]
pfic_wb = y_tune[-300:, 4, :, 0].mean(axis=0)
print(f"DK-68 converged p_FIC: min={pfic_wb.min():.3f}, mean={pfic_wb.mean():.3f}, max={pfic_wb.max():.3f}")

# Freeze p_FIC_i for stochastic post-FIC vs uniform p_FIC=1 for no-FIC
ic_post = ic_wb.copy()
ic_post[8, :, 0] = pfic_wb.astype(np.float32)
ic_post[9, :, 0] = (pfic_wb * ic_wb[2, :, 0]).astype(np.float32)
ns_post = st.build_dfic_mosaic(
    w_dk, dk68["lengths_mm"], mu=0.09, G=g_wb, y0_target=target_wb,
    adapt_on=0.0, dt=1.0, nsig=1e-6, tavg_period=4.0, seed=7,
)
sim_post = Simulator(nets=ns_post, simulation_length=30000.0, backend="cpp").configure()
sim_post.run(initial_conditions=[ic_post])
t_wb_ms, y_post = sim_post.local_results["ctx"][0]

ns_nofic = st.build_dfic_mosaic(
    w_dk, dk68["lengths_mm"], mu=0.09, G=g_wb, y0_target=target_wb,
    adapt_on=0.0, dt=1.0, nsig=1e-6, tavg_period=4.0, seed=7,
)
sim_nofic = Simulator(nets=ns_nofic, simulation_length=30000.0, backend="cpp").configure()
sim_nofic.run(initial_conditions=[ic_wb])
_, y_nofic = sim_nofic.local_results["ctx"][0]

psp_on = y_post[:, 1, :, 0] - pfic_wb[None, :] * y_post[:, 2, :, 0]
psp_off = y_nofic[:, 1, :, 0] - y_nofic[:, 2, :, 0]
fs_wb = 1000.0 / float(np.median(np.diff(t_wb_ms)))
print(
    f"Post-FIC mean y0={y_post[500:, 0, :, 0].mean():.4f} (target {target_wb}) | "
    f"no-FIC mean y0={y_nofic[500:, 0, :, 0].mean():.4f} | fs={fs_wb:.1f} Hz"
)
fig_78 = st.plot_fig8_psd_and_pfic(
    psp_on[500:], psp_off[500:], fs_wb, indeg_dk, pfic_wb,
    y_post[:, 0, :, 0], y_nofic[:, 0, :, 0], t_wb_ms / 1000.0, target_wb,
)
plt.show()

# %% [markdown]
# ## 6. BOLD FC/FCD, Multimodal Factor & Poincaré Regime Switching (Figs. 12 & 15)
#
# We transform simulated neural activity into synthetic BOLD via `apply_balloon_windkessel(..., preset="stephan2007_3t", tr_ms=720.0)` — passing non-negative excitatory pyramidal output `y0` (rather than signed `PSP = y1 - wFIC*y2` as in paper Methods) because TVB's Balloon-Windkessel input expects non-negative drive — apply global-signal regression (across-node mean subtraction at each TR) so the short 30 s BOLD FC spans negative and positive correlations symmetrically rather than saturating uniformly positive, compute static FC (`compute_fc`), sliding-window FCD (`compute_sw_fcd`), and Multimodal Factor (Eq. 6), then classify Poincaré map peaks `(PSP_k, PSP_{k+1})` around `c = 6 mV` by how many of the three quadrants (low-low FP, high-high fast LC, alternating slow LC) each node visits (`>= 7.5%` of peaks).
#
# > **Fig. 15 direction caveat**: Under the demo's elevated noise (`σ = 1.41×10⁻³` vs. paper Eq. 5B `10⁻⁷`) and noisy tuning, `post-FIC` is confined primarily to the low-PSP FP (`96% / 4% / 0%`, mean `1.04` regimes) whereas `no-FIC` (`p_FIC = 1`) visits all three quadrants (`0% / 1% / 99%`, mean `2.99` regimes). This is the **opposite** direction from paper Fig. 15, where dFIC *increases* multi-regime switching relative to the best-fitting no-FIC baseline on HCP-84 over 3 min / 30 min runs.

# %%
dt_tavg_ms = float(np.median(np.diff(t_wb_ms)))
# Pass non-negative excitatory pyramidal output y0 (not |PSP|) to Balloon-Windkessel
_, bold_on = apply_balloon_windkessel(y_post[:, 0, :, 0], dt_ms=dt_tavg_ms, tr_ms=720.0, preset="stephan2007_3t")
_, bold_off = apply_balloon_windkessel(y_nofic[:, 0, :, 0], dt_ms=dt_tavg_ms, tr_ms=720.0, preset="stephan2007_3t")
bold_on_gsr = bold_on[5:] - bold_on[5:].mean(axis=1, keepdims=True)
bold_off_gsr = bold_off[5:] - bold_off[5:].mean(axis=1, keepdims=True)
fc_on, fc_off = compute_fc(bold_on_gsr), compute_fc(bold_off_gsr)
fcd_on, _ = compute_sw_fcd(bold_on_gsr, window_size=12, window_step=1, tr_s=0.72)
fcd_off, _ = compute_sw_fcd(bold_off_gsr, window_size=12, window_step=1, tr_s=0.72)
mmf_res = st.compute_mmf_score(bold_on_gsr, bold_off_gsr, tr_s=0.72, win_samples=12, window_step=1)

pairs_on = st.extract_poincare_peaks(psp_on[500:], window_pts=15)
pairs_off = st.extract_poincare_peaks(psp_off[500:], window_pts=15)
counts_on = st.classify_poincare_regimes(pairs_on, thresh_mv=6.0)
counts_off = st.classify_poincare_regimes(pairs_off, thresh_mv=6.0)
print(
    f"BOLD shapes: {bold_on.shape} | post-FIC vs no-FIC r_FC={mmf_res['r_fc']:.3f}, KSD={mmf_res['ksd']:.3f}, MMF={mmf_res['mmf']:.3f}"
)
print(
    f"Mean regimes visited/node — no-FIC: {counts_off.mean():.2f} | post-FIC: {counts_on.mean():.2f}"
)
fig_1215 = st.plot_fig12_15_fc_poincare(
    fc_on, fc_off, fcd_on, fcd_off, pairs_on, pairs_off, counts_on, counts_off, indeg_dk,
)
plt.show()
