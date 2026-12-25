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
# # Reproducing Coronel-Oliveros et al. (2021): Cholinergic Neuromodulation of Inhibitory Interneurons
#
# **Citation**: Coronel-Oliveros, C., Cofré, R., & Orio, P. (2021).
# *Cholinergic neuromodulation of inhibitory interneurons facilitates functional integration in whole-brain models*.
# **PLOS Computational Biology**, 17(3):e1008737. DOI: [10.1371/journal.pcbi.1008737](https://doi.org/10.1371/journal.pcbi.1008737).
#
# ## Mathematical Formulation (Paper Eqs. 1–9)
# Each cortical column obeys a modified 8-ODE Jansen–Rit model with:
# - **Excitatory gain $\alpha$** (cholinergic long-range pyramidal-to-pyramidal gain),
# - **Inhibitory gain $\beta$** (cholinergic inhibitory-to-excitatory interneuron feedback $-C\beta x_2$),
# - **Filter gain $r_0$** (noradrenergic slope of the pyramidal sigmoid $S(\nu, r_0)$),
# - **Slow apical dendritic EPSP** $(x_3, y_3)$ with inverse time constant $\bar{a} = 0.5 a$.
#
# $$\dot{x}_{0,i} = y_{0,i}, \quad \dot{y}_{0,i} = Aa\,S(C_2 x_{1,i} - C_4 x_{2,i} + C\alpha z_i,\, r_0) - 2a y_{0,i} - a^2 x_{0,i},$$
# $$\dot{x}_{1,i} = y_{1,i}, \quad \dot{y}_{1,i} = Aa\,[p_i(t) + S(C_1 x_{0,i} - C\beta x_{2,i},\, r_1)] - 2a y_{1,i} - a^2 x_{1,i},$$
# $$\dot{x}_{2,i} = y_{2,i}, \quad \dot{y}_{2,i} = Bb\,S(C_3 x_{0,i},\, r_2) - 2b y_{2,i} - b^2 x_{2,i},$$
# $$\dot{x}_{3,i} = y_{3,i}, \quad \dot{y}_{3,i} = A\bar{a}\,S(C_2 x_{1,i} - C_4 x_{2,i} + C\alpha z_i,\, r_0) - 2\bar{a} y_{3,i} - \bar{a}^2 x_{3,i},$$
#
# with $z_i(t) = \sum_{j \neq i} \tilde{M}_{ij} x_{3,j}(t)$, $S(\nu, r) = \zeta_{\max}/(1 + e^{r(\theta - \nu)})$, $\nu_i(t) = C_2 x_{1,i} - C_4 x_{2,i} + C\alpha z_i$, and Balloon–Windkessel BOLD driven by $\zeta_i(t) = S(\nu_i, r_0)$.
#
# Exact parameters: $\zeta_{\max}=5\text{ s}^{-1}$, $\theta=6\text{ mV}$, $r_0=r_1=r_2=0.56\text{ mV}^{-1}$ (default), $a=100\text{ s}^{-1}$, $\bar{a}=50\text{ s}^{-1}$, $b=50\text{ s}^{-1}$, $A=3.25\text{ mV}$, $B=22\text{ mV}$, $C=135$, $C_1=C$, $C_2=0.8C$, $C_3=0.25C$, $C_4=0.25C$, $p(t)\sim\mathcal{N}(\mu=2, \sigma=2)\text{ s}^{-1}$.
#
# ## Paper vs. Demo Scope
# | Aspect | Coronel-Oliveros et al. (2021) | This Demo |
# |---|---|---|
# | Connectome | AAL-90 (undirected, row-normalized Eq. 4) | TVB bundled `connectivity_68.zip` (symmetrized, row-normalized Eq. 4) |
# | Simulation length | 660 s (60 s burn-in), 6 seeds/point | 50 s (10 s burn-in), 1 seed/point (`dt = 1 ms`) via `nb.sweep(..., device="cpu")` |
# | Input noise scaling | `p(t) ~ N(2, 2)` in `Neuromod2020` (`dt = 1 ms`) | `p_sigma = 2.0`, continuous `d_y1 = 0.5 * (0.001 * A * a * p_sigma)^2` (exact match at `dt = 1 ms`, `√dt` scaling) |
# | Parameter grids | Dense $(\alpha,\beta)$ and $(\alpha,r_0)$ grids | `6×6` $(\alpha,\beta)$ grid + `6×6` $(\alpha,r_0)$ grids at $\beta=0$ and $\beta=0.4$ |
# | BOLD & sFC thresholding | BW Eq. (8)–(9) (`E0=0.4, k1=2.77, k2=0.2, k3=0.5`), 0.01–0.1 Hz Bessel, 500 FT surrogates + FDR | `apply_balloon_windkessel(..., preset="stephan2007_3t", E0=0.4)` (paper `k1=2.7726/k2=0.2/k3=0.5`), 0.02–0.10 Hz Bessel, positive-weighted sFC (`BOLD std < 1e-4` flatlines masked); the 0.01 Hz lower edge + FT-surrogate/FDR thresholding need the paper's 660 s sims, out of demo budget |
# | EEG SNR | Eq. (11), excluding 2nd–5th harmonics | `compute_eeg_sync_and_snr` excludes 2nd–5th harmonics (±1 Hz around `k·f_pk`, `k=2..5`) from the noise band |
# | Graph & FCD metrics | BCT Louvain (200 runs), 100 s Clarkson FCD | Greedy modularity $Q_w$, Dijkstra $E_w$, 12 s Clarkson FCD (`step=2 s`) |

# %% [markdown]
# ## 1. Connectome Loading & `CoronelJRModel` Parity Verification (Fig. 1)
#
# We load the symmetrized, row-normalized 68-region Desikan–Killiany connectome (matching Paper Eq. 4), explicitly construct `CoronelJRModel` (`ExprModel.from_equations`), attach it to a `Subnetwork` with `EulerStochastic` (`dt = 1.0 ms`, `p_sigma = 2.0` mapped to TVB's `nsig = 0.5 * (0.001 * A * a * p_sigma)^2` convention), and verify C++ `ExprVm` single-step parity against NumPy `dfun`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator.backend.cpp import notebook as nb
from paper_reproductions import coronel_oliveros2021 as co, data_utils

sc = co.load_normalized_dk68()
w = sc["weights"]
jr_model = co.CoronelJRModel(alpha=np.array([0.5]), beta=np.array([0.25]), r0=np.array([0.56]))
x_chk = co.make_jr_ic(w.shape[0], seed=42).astype(np.float64)
c_chk = np.full((1, w.shape[0], 1), 0.05, dtype=np.float64)
diff_exprvm = data_utils.verify_exprvm_parity(jr_model, x_chk, c_chk)

net_base = co.build_coronel_net(w, alpha=0.5, beta=0.25, r0=0.56, dt=1.0, seed=42)
print(f"DK-68 row-normalized SC: shape={w.shape} | row sums={w.sum(axis=1).min():.2f}..{w.sum(axis=1).max():.2f}")
print(f"CoronelJRModel nvar={jr_model._nvar} | ExprVm C++ vs NumPy max|Δ|={diff_exprvm:.2e}")
print(f"Sweep params sample: {list(nb.available_sweep_params(net_base))[:8]}")

# %% [markdown]
# ## 2. Cholinergic $(\alpha, \beta)$ Parameter Space (Figs. 2–3)
#
# Fixing noradrenergic filter gain at its default $r_0 = 0.56\text{ mV}^{-1}$, we sweep a `6 × 6` grid of excitatory gain $\alpha \in [0, 1]$ and inhibitory gain $\beta \in [0, 0.5]$ using `nb.sweep(..., device="cpu")`. We then compute weighted global efficiency $E_w$ (integration) and modularity $Q_w$ (segregation) on the positive BOLD sFC matrices. Across saturated/over-excited regimes (where `v_pyr` pins on the upper sigmoid plateau and post-burn-in BOLD collapses to `std < 1e-4` a.u.), `compute_pos_sfc` and `compute_clarkson_fcd` zero out those flatline nodes so shared Balloon–Windkessel cold-start transients cannot inflate `E_w` to `1.0` or inject spurious `var(FCD)` spikes—restoring `E_w = 0, Q_w = 0` at runaway excitation (Figs. 2B, 3F, 4A, and 7A).

# %%
alpha_vals = np.linspace(0.0, 1.0, 6)
beta_vals = np.linspace(0.0, 0.5, 6)
ic0 = co.make_jr_ic(w.shape[0], seed=42)
n_steps, m_period = 50000, 10  # 50 s at dt=1 ms, sampled every 10 ms (100 Hz EEG)

sw_ab = nb.sweep(
    net_base,
    n_steps,
    params={"ctx.alpha": alpha_vals, "ctx.beta": beta_vals},
    grid=True,
    initial_states=[ic0],
    monitor_period=m_period,
    device="cpu",
)
tavg_ab = np.asarray(sw_ab.tavg["ctx"], dtype=np.float64)
alphas_ab = np.repeat(alpha_vals, len(beta_vals))
r0s_ab = np.full(len(alphas_ab), 0.56)
res_ab = co.analyze_sweep_batch(tavg_ab, w, alphas_ab, r0s_ab, dt_sample_ms=float(m_period), tr_ms=1000.0, win_s=12, step_s=2)
# Note grid=True orders outer=alpha, inner=beta => reshape (len(alpha), len(beta)).T -> (beta, alpha)
eff_ab = res_ab["eff"].reshape(len(alpha_vals), len(beta_vals)).T
mod_ab = res_ab["mod"].reshape(len(alpha_vals), len(beta_vals)).T
print(f"(α, β) sweep finite: {bool(np.all(np.isfinite(tavg_ab)))} | E_w range=[{eff_ab.min():.3f}, {eff_ab.max():.3f}] | Q_w range=[{mod_ab.min():.3f}, {mod_ab.max():.3f}]")
fig_2 = co.plot_fig2_alpha_beta(alpha_vals, beta_vals, eff_ab, mod_ab)
plt.show()

# %%
# Fig. 3: Extract representative diagonal (α, β) tuples from the sweep
diag_samples = []
for k in range(len(alpha_vals)):
    idx = k * len(beta_vals) + k
    _, b_k = co.extract_eeg_and_bold(
        tavg_ab[idx, :, 0, :, 0], tavg_ab[idx, :, 1, :, 0], tavg_ab[idx, :, 2, :, 0],
        w, alpha=float(alpha_vals[k]), r0=0.56, dt_sample_ms=float(m_period), tr_ms=1000.0,
    )
    sfc_k = co.compute_pos_sfc(b_k, fs_hz=1.0)
    diag_samples.append((f"α={alpha_vals[k]:.2f}, β={beta_vals[k]:.2f}", b_k, sfc_k))
fig_3 = co.plot_fig3_regimes_sfc(diag_samples)
plt.show()

# %% [markdown]
# ## 3. Interaction with Noradrenergic Filter Gain $(\alpha, r_0)$: $\beta = 0$ vs. $\beta = 0.4$ (Figs. 4–5)
#
# To test whether local inhibitory gain $\beta$ enables noradrenaline-mediated integration (Figs. 4–5), we sweep `6 × 6` grids of $(\alpha, r_0) \in [0, 1] \times [0.15, 1.0]$ at $\beta = 0.0$ (no inhibitory-to-excitatory feedback) and $\beta = 0.4$ (cholinergic inhibitory gain active), extracting both BOLD graph metrics ($E_w, Q_w$) and fast EEG-timescale metrics (Kuramoto order $\bar{R}$ and Welch PSD SNR).

# %%
r0_vals = np.linspace(0.15, 1.0, 6)
net_b0 = co.build_coronel_net(w, alpha=0.5, beta=0.0, r0=0.56, dt=1.0, seed=42)
net_b04 = co.build_coronel_net(w, alpha=0.5, beta=0.4, r0=0.56, dt=1.0, seed=42)

sw_b0 = nb.sweep(
    net_b0, n_steps, params={"ctx.alpha": alpha_vals, "ctx.r0": r0_vals},
    grid=True, initial_states=[ic0], monitor_period=m_period, device="cpu",
)
sw_b04 = nb.sweep(
    net_b04, n_steps, params={"ctx.alpha": alpha_vals, "ctx.r0": r0_vals},
    grid=True, initial_states=[ic0], monitor_period=m_period, device="cpu",
)
alphas_ar = np.repeat(alpha_vals, len(r0_vals))
r0s_ar = np.tile(r0_vals, len(alpha_vals))
res_b0_raw = co.analyze_sweep_batch(np.asarray(sw_b0.tavg["ctx"], dtype=np.float64), w, alphas_ar, r0s_ar, dt_sample_ms=float(m_period), win_s=12, step_s=2)
res_b04_raw = co.analyze_sweep_batch(np.asarray(sw_b04.tavg["ctx"], dtype=np.float64), w, alphas_ar, r0s_ar, dt_sample_ms=float(m_period), win_s=12, step_s=2)

# Transpose from (alpha, r0) -> (r0, alpha) for imshow(origin="lower")
res_b0 = {k: v.reshape(len(alpha_vals), len(r0_vals)).T.ravel() for k, v in res_b0_raw.items()}
res_b04 = {k: v.reshape(len(alpha_vals), len(r0_vals)).T.ravel() for k, v in res_b04_raw.items()}
print(
    f"Max E_w — β=0.0: {res_b0['eff'].max():.3f} | β=0.4: {res_b04['eff'].max():.3f} | "
    f"Max Kuramoto R̄ — β=0.0: {res_b0['r_sync'].max():.3f} | β=0.4: {res_b04['r_sync'].max():.3f}"
)
fig_45 = co.plot_figs45_alpha_r0(alpha_vals, r0_vals, res_b0, res_b04)
plt.show()

# %% [markdown]
# ## 4. Functional Connectivity Dynamics via Clarkson Angular Distance (Figs. 6–7)
#
# Finally, we inspect representative Clarkson-distance FCD matrices (Eq. 16) at $\beta = 0.4, r_0 = 1.0\text{ mV}^{-1}$ across low, intermediate (critical), and high $\alpha$, alongside the $(\alpha, r_0)$ maps of multistability `var(FCD)` and typical FCD speed `d_typ`.

# %%
tavg_b04 = np.asarray(sw_b04.tavg["ctx"], dtype=np.float64)
example_fcds = []
for ai in (0, 3, 5):  # low / intermediate (critical) / high alpha across the 6-point grid
    idx = ai * len(r0_vals) + (len(r0_vals) - 1)
    _, bold_ex = co.extract_eeg_and_bold(
        tavg_b04[idx, :, 0, :, 0], tavg_b04[idx, :, 1, :, 0], tavg_b04[idx, :, 2, :, 0],
        w, alpha=float(alpha_vals[ai]), r0=float(r0_vals[-1]), dt_sample_ms=float(m_period), tr_ms=1000.0,
    )
    fcd_ex, var_ex, dtyp_ex = co.compute_clarkson_fcd(bold_ex, win_s=12, step_s=2)
    example_fcds.append((f"α={alpha_vals[ai]:.2f}, r₀={r0_vals[-1]:.2f}", fcd_ex))
    print(f"FCD (α={alpha_vals[ai]:.2f}, r₀={r0_vals[-1]:.2f}): var={var_ex:.4f}, d_typ={dtyp_ex:.3f}")

fig_67 = co.plot_figs67_fcd(alpha_vals, r0_vals, res_b04, example_fcds)
plt.show()
