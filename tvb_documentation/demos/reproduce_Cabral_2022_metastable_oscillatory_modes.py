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
# # Reproducing Cabral et al. (2022): Metastable Oscillatory Modes in the Brain Spacetime Connectome
#
# **Citation**: Cabral, J., Castaldo, F., Vohryzek, J., Litvak, V., Bick, C., Lambiotte, R., Friston, K.,
# Kringelbach, M. L., & Deco, G. (2022). *Metastable oscillatory modes emerge from synchronization in the
# brain spacetime connectome*. **Communications Physics**, 5(1), 184.
# DOI: [10.1038/s42005-022-00950-y](https://doi.org/10.1038/s42005-022-00950-y).
# **License**: Paper `CC-BY 4.0`. Data & reference scripts from
# [`fcast7/Hopf_Delay_Toolbox`](https://github.com/fcast7/Hopf_Delay_Toolbox) (no SPDX license file declared; credited verbatim).
#
# ## Mathematical Formulation (`hopf_delays_simu.m`)
# Each of the 90 AAL areas is a **locally damped 40 Hz gamma oscillator** (supercritical Hopf normal form
# below bifurcation, $a = -5\text{ s}^{-1}$, $\omega = 2\pi \cdot 40\text{ rad/s}$) coupled through the
# empirical human spacetime connectome with distance-proportional axonal conduction delays $\tau_{np}$:
#
# $$\dot{z}_n = (a + i\omega) z_n - |z_n|^2 z_n + K \sum_{p=1}^{N} C_{np} \big(z_p(t - \tau_{np}) - z_n(t)\big) + \sigma \eta_n(t).$$
#
# **TVB Unit Conversion (`1 s = 1000 ms`)**:
# - `a_tvb = -5e-3` ms⁻¹, `omega_tvb = 2π · 40e-3` rad/ms
# - Diffusive coupling `Difference(a=K * 1e-3)` on both `("x", "x")` and `("y", "y")` — matches `hopf_delays_simu.m` verbatim and stabilizes large `K` (unlike non-diffusive `Linear`, which lacks the `-K Σ C_np z_n` damping term and diverges for `K > |a| / λ_max`).
# - Mean delay `MD` (ms) maps directly to axonal speed `cv = mean(D_mm[C > 0]) / MD` (mm/ms = m/s).
# - Additive noise `nsig = 0.5 * sig² * 1e-3` matches `sqrt(dt) * sig * N(0,1)`.
#
# ## Paper vs. Demo Scope
# | Aspect | Cabral et al. (2022) | This Demo |
# |---|---|---|
# | Connectome & MEG PSD | `SC_90aal_32HCP.mat` + 89-subj planar MEG PSD | **Exact cached files** from `Hopf_Delay_Toolbox` |
# | Local node model | Damped 40 Hz Stuart–Landau (`a = -5`) | **Stock `models.SupHopf`** + delayed `Difference` coupling |
# | Parameter grid | 28×21 `(K, MD)` (`50 s` runs on cluster) | Fast 7×7 `(K, MD)` C++ `nb.sweep` aligned to `Model_Spectral_Features.mat` axes/colorbars (`log10 K ∈ [-0.5, 1.35]` vs. ref `[-1.0, 1.7]`; `MD=0` zeros `tract_lengths`; `HeunStochastic(dt=0.25)` matches exact damping `0.997502` vs. `0.997503`, avoiding explicit Euler's spurious limit cycle) |
# | Metrics | Global peak freq, synchrony, metastability, MEG PSD fit | `spectral.compute_welch_psd`, narrowband `peak ± 1 Hz` Hilbert Kuramoto Sync/Meta, normalized `metric_proxy_metastability` |

# %% [markdown]
# ## 1. Load Empirical 90-ROI AAL Connectome, 89-Subject MEG PSD & Reference Maps
#
# We download and cache `Hopf_Delay_Toolbox-main.zip` (~4.9 MB, with synthetic fallback if offline),
# normalizing `C` so the mean off-diagonal weight is `1.0` exactly as in `hopf_delays_simu.m`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference
from paper_reproductions import cabral2022 as cb22

data = cb22.load_cabral2022_dataset(synthetic=False)
c_mat = np.asarray(data["sc"], dtype=np.float64)
dist_mm = np.asarray(data["dist_mm"], dtype=np.float64)
n_roi = c_mat.shape[0]
mean_len_mm = float(data["mean_len_mm"])
print(
    f"Source: {data['source']} | SC: {c_mat.shape} | mean tract len (C>0): {mean_len_mm:.1f} mm "
    f"| MEG PSD: {data['meg_subj_psd'].shape} | Ref features: {data['ref_sync'].shape}"
)

# %% [markdown]
# ## 2. Stock `models.SupHopf` + Delayed Coupling Sweep over `(K, MD)` (Figs. 2–3)
#
# We construct a damped 40 Hz `SupHopf` network (`a = -5 s⁻¹`, `f = 40 Hz`, `σ = 0.01`) and sweep
# `log10(K) ∈ [-0.5, 1.35]` across mean delays `MD ∈ {0, 3, 6, 9, 12, 16, 20}` ms using TVB's C++
# `nb.sweep` (sweeping `K` in parallel at each `MD`). We evaluate peak frequency, Kuramoto synchrony,
# and proxy metastability against the published `Model_Spectral_Features.mat`.

# %%
exp_k_grid = np.linspace(-0.5, 1.35, 7)
k_vals = 10.0 ** exp_k_grid
md_grid = np.array([0.0, 3.0, 6.0, 9.0, 12.0, 16.0, 20.0])
sig_s = 0.01
nsig_tvb = np.array([0.5 * (sig_s ** 2) * 1e-3], dtype=np.float64)
fs_hz = 250.0

tvb_peak = np.zeros((len(k_vals), len(md_grid)), dtype=np.float64)
tvb_sync = np.zeros_like(tvb_peak)
tvb_meta = np.zeros_like(tvb_peak)
tvb_pmeta = np.zeros_like(tvb_peak)
psd_grid = {}
rng = np.random.default_rng(42)
ic_hopf = (0.005 * rng.standard_normal((2, n_roi, 1))).astype(np.float32)

total_elapsed = 0.0
for j, md_ms in enumerate(md_grid):
    use_len = dist_mm if md_ms > 0.0 else np.zeros_like(dist_mm)
    cv_val = (mean_len_mm / md_ms) if md_ms > 0.0 else 1000.0
    hopf = models.SupHopf(
        a=np.array([-5.0e-3]),
        omega=np.array([2.0 * np.pi * 40.0e-3]),
        variables_of_interest=("x", "y"),
    )
    sn = Subnetwork(
        name="ctx",
        model=hopf,
        scheme=integrators.HeunStochastic(
            dt=0.25,
            noise=integrators.noise.Additive(nsig=nsig_tvb, noise_seed=42),
        ),
        nnodes=n_roi,
    )
    sn.projections = [
        intra(sn, "x", "x", weights=c_mat, lengths=use_len, cv=cv_val, coupling=Difference(a=1.0e-3)),
        intra(sn, "y", "y", weights=c_mat, lengths=use_len, cv=cv_val, coupling=Difference(a=1.0e-3)),
    ]
    nets = NetworkSet(subnets=[sn]).configure()
    sw = nb.sweep(
        nets,
        simulation_length=8000.0,
        burn_in_ms=2000.0,
        monitor="tavg",
        monitor_period_ms=4.0,
        initial_states=[ic_hopf],
        seed=42,
        device="cpu",
        **{"ctx.intra#0.a": k_vals * 1e-3, "ctx.intra#1.a": k_vals * 1e-3},
    )
    total_elapsed += float(sw.elapsed)
    tr = np.asarray(sw.tavg["ctx"], dtype=np.float64)
    fs_sw = 1000.0 / float(np.median(np.diff(sw.times)))
    for i in range(len(k_vals)):
        m = cb22.compute_mom_metrics(tr[i, :, 0, :, 0], tr[i, :, 1, :, 0], fs_hz=fs_sw)
        tvb_peak[i, j] = float(m["peak_global"])
        tvb_sync[i, j] = float(m["kuramoto_sync"])
        tvb_meta[i, j] = float(m["kuramoto_meta"])
        tvb_pmeta[i, j] = float(m["proxy_meta"])
        psd_grid[(i, j)] = (m["freqs"], m["psd_global"])

print(
    f"Sweep (49 delayed runs, HeunStochastic dt=0.25) total elapsed: {total_elapsed:.2f} s "
    f"| peak freq range: [{tvb_peak.min():.1f}, {tvb_peak.max():.1f}] Hz "
    f"| max Kuramoto meta: {tvb_meta.max():.3f} | max normalized proxy meta: {tvb_pmeta.max():.4f}"
)
fig_1 = cb22.plot_parameter_space_comparison(exp_k_grid, md_grid, tvb_peak, tvb_sync, tvb_meta, data)
plt.show()

# %% [markdown]
# ## 3. Empirical 89-Subject MEG PSD Fit & Transient MOM Bursts (Fig. 4)
#
# We select the `(K*, MD*)` point maximizing correlation with the 89-subject mean MEG planar PSD
# across `[3, 45] Hz`, evaluate per-subject fit correlations, and run a longer simulation at `(K*, MD*)`
# to visualize transient alpha/beta/gamma **metastable oscillatory mode (MOM)** bursts.

# %%
best_r = -2.0
best_pair = (0, 0)
for i in range(len(k_vals)):
    for j in range(len(md_grid)):
        f_s, p_s = psd_grid[(i, j)]
        r_val, _ = cb22.compute_meg_psd_fit(f_s, p_s, data["meg_freqs_hz"], data["meg_mean_psd"])
        if r_val > best_r:
            best_r = r_val
            best_pair = (i, j)

bi, bj = best_pair
best_k = float(k_vals[bi])
best_md = float(md_grid[bj])

# Longer 24 s run (22 s post-burn-in) at (K*, MD*) for clean Welch PSD fit and MOM burst switching
use_len_b = dist_mm if best_md > 0.0 else np.zeros_like(dist_mm)
cv_b = (mean_len_mm / best_md) if best_md > 0.0 else 1000.0
sn_b = Subnetwork(
    name="ctx",
    model=models.SupHopf(
        a=np.array([-5.0e-3]),
        omega=np.array([2.0 * np.pi * 40.0e-3]),
        variables_of_interest=("x", "y"),
    ),
    scheme=integrators.HeunStochastic(
        dt=0.25,
        noise=integrators.noise.Additive(nsig=nsig_tvb, noise_seed=42),
    ),
    nnodes=n_roi,
    monitors=[monitors.TemporalAverage(period=4.0)],
)
sn_b.projections = [
    intra(sn_b, "x", "x", weights=c_mat, lengths=use_len_b, cv=cv_b, coupling=Difference(a=best_k * 1e-3)),
    intra(sn_b, "y", "y", weights=c_mat, lengths=use_len_b, cv=cv_b, coupling=Difference(a=best_k * 1e-3)),
]
sim_b = Simulator(nets=NetworkSet(subnets=[sn_b]).configure(), simulation_length=24000.0, backend="cpp").configure()
sim_b.run(initial_conditions=[ic_hopf])
t_b_ms, y_b = sim_b.local_results["ctx"][0]
keep_b = t_b_ms >= 2000.0
t_b_s = np.asarray(t_b_ms[keep_b], dtype=np.float64) / 1000.0
x_b = np.asarray(y_b[keep_b, 0, :, 0], dtype=np.float64)
y_b_imag = np.asarray(y_b[keep_b, 1, :, 0], dtype=np.float64)
m_best = cb22.compute_mom_metrics(x_b, y_b_imag, fs_hz=250.0)
f_best, p_best = m_best["freqs"], m_best["psd_global"]
best_r, sed_best = cb22.compute_meg_psd_fit(f_best, p_best, data["meg_freqs_hz"], data["meg_mean_psd"])
r_subj = np.array(
    [
        cb22.compute_meg_psd_fit(f_best, p_best, data["meg_freqs_hz"], row)[0]
        for row in data["meg_subj_psd"]
    ]
)
print(
    f"Best MEG PSD fit (22 s post-burn-in): K*={best_k:.2f}, MD*={best_md:.0f} ms | "
    f"r_mean={best_r:.3f}, median r_subj={np.median(r_subj):.3f}, SED={sed_best:.4f}"
)
fig_2 = cb22.plot_meg_psd_fit(f_best, p_best, data, best_k, best_md, best_r, r_subj)
plt.show()

bands = {
    "Theta (4-8 Hz)": (4.0, 8.0),
    "Alpha (8-13 Hz)": (8.0, 13.0),
    "Beta (13-30 Hz)": (13.0, 30.0),
    "Gamma (30-45 Hz)": (30.0, 45.0),
}
envs = cb22.extract_band_mom_envelope(x_b, fs_hz=250.0, bands=bands)
print(
    "MOM envelope CV: "
    + " | ".join(f"{k.split()[0]}={np.std(v)/max(np.mean(v), 1e-12):.2f}" for k, v in envs.items())
)
fig_3 = cb22.plot_mom_transient_bursts(t_b_s, x_b, fs_hz=250.0, envelopes=envs)
plt.show()
