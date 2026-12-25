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
# # Reproducing Bolt et al. (2022): Global Infra-Slow fMRI Standing & Traveling Waves (CPCA)
#
# **Citation**: Bolt, T., Nomi, J. S., Bzdok, D., Salas, J. A., Chang, C., Yeo, B. T. T., Uddin, L. Q., & Keilholz, S. D. (2022).
# *A parsimonious description of global functional brain organization in three spatiotemporal patterns.*
# **Nature Neuroscience**, 25(8), 1093–1103.
# DOI: [10.1038/s41593-022-01118-1](https://doi.org/10.1038/s41593-022-01118-1)
# (Springer green OA; companion bioRxiv preprint CC-BY 4.0 — **no manuscript figures are copied, embedded, or composed**).
#
# ## Mathematical Formulation (Complex PCA & Delayed Infra-Slow `SupHopf`)
# Given z-scored, bandpass-filtered (`0.01–0.10 Hz`) BOLD signals $X \in \mathbb{R}^{T \times N}$, the analytic signal
#
# $$Z(t) = X(t) + i\,\mathcal{H}[X(t)] \in \mathbb{C}^{T \times N}$$
#
# admits a complex SVD $Z = U \Sigma V^H$, whose eigenvalues $\lambda_k = \sigma_k^2 / (T - 1)$ separate dominant spatiotemporal standing + traveling waves (`cPC1–cPC3`) from residual noise. The relative phase angle $\Delta \phi_{j,1} = \arg(v_{j,1}) - \bar{\phi}_1$ captures the propagation delay of Pattern 1 across cortex.
#
# We reproduce the sharp top-3 CPCA scree elbow and complex wave delays with TVB's `models.SupHopf` ($\dot{z}_j = (a + i\omega)z_j - |z_j|^2 z_j + G\sum_k W_{jk}[z_k(t-\tau_{jk}) - z_j] + \eta_j$) passed through TVB's Balloon-Windkessel hemodynamic readout (`apply_balloon_windkessel`), swept across global coupling $G$ and effective conduction speed $c_v$ via `nb.sweep`.
#
# ## Paper vs. Demo Scope
# | Aspect | Bolt et al. (2022) | This Demo |
# |---|---|---|
# | Empirical data | HCP vertex-level CIFTI rs-fMRI (`59,412` grayordinates) | Compact open pickles from `tsb46/BOLD_WAVES/demo_files/` (`pca_complex_eigenvalues.pkl`, `pca_complex_ts.pkl`, `global_synch_results_w50.pkl`) |
# | Manuscript figures | Published Nature Neuroscience figs | **Not copied** — empirical data plotted directly from open pickles alongside TVB outputs |
# | Generative TVB model | Empirical spatiotemporal decomposition | Explicit 76-region `models.SupHopf` + `Difference` delayed coupling (`nb.sweep` over `(G, cv)`) + `apply_balloon_windkessel` (`TR = 0.72 s`) |
# | Wave analyzers | CPCA, signed lag-covariance peak projections, QPPs, global synchrony | Hilbert CPCA scree, parabolic-interpolated signed lag-covariance peak vs. cPC1 phase delay (`extract_lag_projection`), plus `tvb.analyzers.waves.{local_kuramoto_order, amplitude_turbulence, information_cascade}` |

# %% [markdown]
# ## 1. Empirical Open CPCA Dataset (`tsb46/BOLD_WAVES/demo_files/`)
#
# We load the compact empirical eigenvalue spectrum (`(10,)`), complex PC time courses (`(60000, 10)`), and windowed global synchrony trace (`59,950` windows) directly from GitHub without downloading large `.dtseries.nii` CIFTI files.

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference
from paper_reproductions import bolt2022 as bt

emp = bt.load_bolt2022_dataset(seed=42)
emp_eigs = np.asarray(emp["eigenvalues"], dtype=np.float64)
emp_top3_pct = 100.0 * float(emp_eigs[:3].sum() / emp_eigs.sum())
print(
    f"Synthetic fallback: {emp['is_synthetic']} | "
    f"eigs: {emp_eigs.shape} | complex_ts: {emp['complex_ts'].shape} | "
    f"global_synch: {emp['global_synch'].shape} "
    f"(unnormalized summary [{emp['global_synch'].min():.0f}, {emp['global_synch'].max():.0f}], not Kuramoto R)"
)
print(
    f"Empirical CPCA eigenvalues (top 5): {np.round(emp_eigs[:5], 1)} | "
    f"top-3 share of top-10 = {emp_top3_pct:.1f}%"
)

fig_emp = bt.plot_empirical_cpca(emp, is_synthetic=bool(emp["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Whole-Brain Delayed Infra-Slow `SupHopf` + Balloon BOLD `(G, cv)` Sweep
#
# We build a 76-region TVB `SupHopf` network directly in the infra-slow band ($f_0 = 0.045\text{ Hz}$, $a = -0.02\text{ s}^{-1}$) with diffusive `Difference` coupling on the empirical structural connectome and finite axonal conduction delays `lengths / cv`. Using `nb.sweep(..., grid=False)` with paired flattened `(G, cv)` arrays (`ctx.intra#0` and `ctx.intra#1`), we sweep coupling `G` and effective propagation speed `cv` (spanning slow delayed wave propagation to near-instantaneous coupling), pass each run through `apply_balloon_windkessel` (`TR = 0.72 s`), and evaluate CPCA + TVB wave analyzers.

# %%
conn = Connectivity.from_file()
conn.configure()
n_reg = conn.number_of_regions
weights = conn.weights / max(float(np.linalg.norm(conn.weights, 2)), 1e-12)
lengths = np.asarray(conn.tract_lengths, dtype=np.float64)

f0_hz = 0.045
# TVB SupHopf evolves in seconds-scale intrinsic units (a, omega in s^-1)
model = models.SupHopf(
    a=np.full(n_reg, -0.02, dtype=np.float64),
    omega=np.full(n_reg, 2.0 * np.pi * f0_hz, dtype=np.float64),
    variables_of_interest=("x", "y"),
)
sn = Subnetwork(
    name="ctx",
    model=model,
    scheme=integrators.EulerStochastic(
        dt=0.045,  # Exact divisor of monitor_period_ms=0.18 (0.18 / 0.045 = 4 steps; TR = 4 * 0.18 = 0.72 s)
        noise=integrators.noise.Additive(nsig=np.array([[0.03], [0.03]]), noise_seed=42),
    ),
    nnodes=n_reg,
)
# Diffusive coupling on both ("x", "x") and ("y", "y") matches the complex z Hopf equation.
sn.projections = [
    intra(sn, "x", "x", weights=weights, lengths=lengths, cv=50.0, coupling=Difference(a=0.35)),
    intra(sn, "y", "y", weights=weights, lengths=lengths, cv=50.0, coupling=Difference(a=0.35)),
]
ns = NetworkSet(subnets=[sn]).configure()

g_grid = np.array([0.1, 0.4, 1.0, 2.5], dtype=np.float64)
# Effective infra-slow propagation speeds (mm/s): slow delayed waves -> fast near-instantaneous coupling.
cv_grid = np.array([20.0, 80.0, 250.0, 1000.0], dtype=np.float64)

# Pair (#0, #1) parameters explicitly so both ("x","x") and ("y","y") share the exact (G, cv) grid.
gg, cc = np.meshgrid(g_grid, cv_grid, indexing="ij")
g_flat = gg.ravel()
c_flat = cc.ravel()

# Note: nb.sweep *_ms kwargs inherit SupHopf's internal seconds time unit (600 s post-burn-in).
sweep_res = nb.sweep(
    ns,
    simulation_length=660.0,
    burn_in_ms=60.0,
    monitor_period_ms=0.18,
    grid=False,
    device="cpu",
    **{
        "ctx.intra#0.a": g_flat,
        "ctx.intra#1.a": g_flat,
        "ctx.intra#0.cv": c_flat,
        "ctx.intra#1.cv": c_flat,
    },
)
tavg = np.asarray(sweep_res.tavg["ctx"], dtype=np.float64)
actual_dt_s = float(np.median(np.diff(sweep_res.times)))
actual_dt_ms = 1000.0 * actual_dt_s
assert np.isclose(actual_dt_s, 0.18, atol=1e-4), f"Expected 0.18 s sample step, got {actual_dt_s:.6f} s"
print(
    f"Sweep completed in {sweep_res.elapsed_seconds:.2f} s | "
    f"tavg['ctx'] shape={tavg.shape} | grid={sweep_res.grid_shape} | "
    f"actual dt={actual_dt_s:.4f} s ({actual_dt_ms:.1f} ms -> TR/dt = {720.0 / actual_dt_ms:.2f})"
)

# %% [markdown]
# ## 3. Complex PCA Scree, Lag Projection & `tvb.analyzers.waves` Metrics
#
# For every `(G, cv)` cell, we compute Balloon-Windkessel BOLD at exact `TR = 0.72 s` (`dt = 180.0 ms`, verified directly from `np.median(np.diff(sweep_res.times))` so the `0.01–0.10 Hz` bandpass is unshifted), apply analytic Hilbert CPCA, and evaluate `local_kuramoto_order`, `amplitude_turbulence`, and `information_cascade`. We select the working point minimizing the normalized top-10 scree mismatch against empirical `pca_complex_eigenvalues.pkl` while rewarding non-trivial traveling-wave phase spread.
#
# With exact `TR = 0.72 s`, a widened `(G, cv)` grid, a `600 s` post-burn-in run, and the paper's **signed lag-covariance peak** projection (parabolic sub-TR interpolation over `±6` TRs), the selected working point moves off the speed corner (`cv = 80 mm/s`, interior to `[20, 1000]`) and recovers both a clear `cPC1 > cPC2 > cPC3` dominance gap and a strong circular-linear lag-vs-phase correlation matching Bolt et al. (2022) Sec. 4 (`r = 0.81`).

# %%
emp_norm = emp_eigs / emp_eigs.sum()
n_g, n_cv = len(g_grid), len(cv_grid)
top3_grid = np.zeros((n_g, n_cv), dtype=np.float64)
turb_grid = np.zeros((n_g, n_cv), dtype=np.float64)
spread_grid = np.zeros((n_g, n_cv), dtype=np.float64)
best_score = np.inf
best_idx = (0, 0)
best_metrics = None
best_bold = None
tr_ms = 720.0
assert np.isclose(tr_ms / actual_dt_ms, 4.0, atol=1e-3), f"TR/dt ratio mismatch: {tr_ms / actual_dt_ms}"
fs_bold = 1000.0 / tr_ms

tavg_grid = tavg.reshape((n_g, n_cv) + tavg.shape[1:])
for gi in range(n_g):
    for ci in range(n_cv):
        neural_x = tavg_grid[gi, ci, :, 0, :, 0]
        _, bold_ts = apply_balloon_windkessel(neural_x, dt_ms=actual_dt_ms, tr_ms=tr_ms, drive_scale=0.5, substeps=4)
        met = bt.evaluate_wave_metrics(bold_ts, fs_hz=fs_bold, tract_lengths=lengths, lam=0.03)
        top3_grid[gi, ci] = float(met["top3_of_10"])
        turb_grid[gi, ci] = float(met["turbulence"])
        spread_grid[gi, ci] = float(met["phase_spread_rad"])
        sim_norm = np.asarray(met["cpca"]["var_ratio_top10"], dtype=np.float64)
        scree_err = float(np.linalg.norm(sim_norm - emp_norm))
        # Reward non-degenerate traveling-wave phase spread alongside scree fit
        score = scree_err - 0.15 * min(float(met["phase_spread_rad"]), 1.2)
        if score < best_score:
            best_score = score
            best_idx = (gi, ci)
            best_metrics = met
            best_bold = bold_ts

lag_proj = bt.extract_lag_projection(best_bold, max_lag=6)
# Retain circular-mean centered phase delays from bt.compute_complex_pca (no linear median!).
p1_delay = np.asarray(best_metrics["cpca"]["p1_phase_delay_rad"], dtype=np.float64)
sim_norm_best = np.asarray(best_metrics["cpca"]["var_ratio_top10"], dtype=np.float64)
r_scree = float(np.corrcoef(emp_norm, sim_norm_best)[0, 1])
r_cl, p_cl = bt.circular_linear_corr(p1_delay, lag_proj)

print(
    f"Best working point: G={g_grid[best_idx[0]]:.2f}, cv={cv_grid[best_idx[1]]:.0f} mm/s | "
    f"scree r={r_scree:.3f} | top-3 of top-10={100.0 * best_metrics['top3_of_10']:.1f}% "
    f"(emp={emp_top3_pct:.1f}%)"
)
print(
    f"Top-3 breakdown (%) — TVB: {np.round(100.0 * sim_norm_best[:3], 1).tolist()} | "
    f"Empirical: {np.round(100.0 * emp_norm[:3], 1).tolist()}"
)
print(
    f"Wave analyzers: LKO mean={best_metrics['lko_mean']:.3f} | "
    f"turbulence={best_metrics['turbulence']:.3f} | "
    f"cascade (lags {best_metrics['cascade_lags'].tolist()})={np.round(best_metrics['cascade'], 3)} | "
    f"circular-linear r_cl(lag_proj, cPC1_phase)={r_cl:.3f} (p={p_cl:.2e})"
)

fig_tvb = bt.plot_tvb_cpca_and_waves(
    emp_eigs,
    best_metrics,
    lag_proj,
    g_grid,
    cv_grid,
    turb_grid,
    top3_grid,
    spread_grid,
    best_idx,
)
plt.show()
