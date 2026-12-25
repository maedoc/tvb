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
# # Reproducing Martínez-Molina et al. (2024): Whole-Brain Turbulence & TBI Recovery
#
# **Citation**: Martínez-Molina, N., Escrichs, A., Sanz-Perl, Y., Sihvonen, A. J., Särkämö, T.,
# Kringelbach, M. L., & Deco, G. (2024).
# *The evolution of whole-brain turbulent dynamics during recovery from traumatic brain injury.*
# **Network Neuroscience**, 8(1), 158–177.
# DOI: [10.1162/netn_a_00346](https://doi.org/10.1162/netn_a_00346) (**CC-BY 4.0**).
#
# **Open Data & Code (Compact Raw Files Only)**:
# - Compact Schaefer-400 longitudinal rs-fMRI (`12 HC`, `12 TBI × 3 timepoints`) from
#   [`noechan/TBI_ON_turbu_Hopf`](https://github.com/noechan/TBI_ON_turbu_Hopf) (CC-BY-NC 4.0;
#   we fetch only ~21 MB of raw `.mat` files, **not** the 263 MB archive).
# - OpenNeuro `ds000220` cohort metadata ([`ds000220`](https://openneuro.org/datasets/ds000220), **CC0**).
# - Schaefer-400 Euclidean distance & group SC template (`hcp_group_mtrx-400.mat`) from
#   [`brain-networks/local_scfc`](https://github.com/brain-networks/local_scfc) (**CC-BY 4.0**).
#
# ## Mathematical Formulation (EDR-Coupled Hopf Model & Amplitude Turbulence)
# Each node follows TVB's stock `models.SupHopf` in seconds ($a = -0.02$, $\omega_i = 2\pi f_i$,
# $\sigma = 0.015$ in this demo [paper $\nu = 0.01$], `TR = 2.0 s`), diffusively coupled via an **Exponential Distance Rule (EDR)**
# plus long-range structural exceptions (`long_range_quantile = 0.92`, i.e. top 8% SC), max-normalized to `0.2`:
#
# $$C_{ij} = \max\!\big(e^{-\lambda d_{ij}},\, C^{\mathrm{long}}_{ij}\big), \qquad
# R_\lambda(t, i) = \left|\frac{\sum_j e^{-\lambda d_{ij}} e^{i \phi_j(t)}}{\sum_j e^{-\lambda d_{ij}}}\right|, \qquad
# D = \mathrm{std}_{t, i}\!\big(R_\lambda(t, i)\big).$$
#
# ## Paper vs. Demo Scope
# | Aspect | Martínez-Molina et al. (2024) | This Demo |
# |---|---|---|
# | Empirical rs-fMRI | Schaefer-1000 (`ds000220`, 3, 6, 12 mo TBI + HC) | Schaefer-400 empirical `.mat` (`12 HC`, `12 TBI × 3 tp`; `participants.tsv` lists 14 TBI) |
# | Structural distance/SC | Aligned Schaefer-1000 `SchaeferCOG` + `SClongrange` | CC-BY 4.0 `hcp_group_mtrx-400.mat` (intentional `RuntimeWarning` safeguard flags ordering mismatch vs. OpenNeuro `.mat`!) |
# | Turbulence metrics | Cross-scale vortex/cascade toolbox | Built-in TVB `amplitude_turbulence` & `cross_scale_information_cascade` (matched in Fig. 1B & 2A), plus `R_λ` autocorr. |
# | `SupHopf` `nb.sweep` | 1000-node HPC sweep (`G ∈ [0, 3]`) | Self-consistent `hcp_group_mtrx-400` (`N=100` sub-grid), 16-point × 3-seed `G` sweep + sustained hub-forcing recruitment |

# %% [markdown]
# ## 1. Load Empirical Longitudinal TBI fMRI, OpenNeuro Metadata & Schaefer-400 Distances

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference

from paper_reproductions import martinez_molina2024 as mm24

data = mm24.load_martinez_molina2024_dataset()
part = data["participants"]
al = data["alignment"]
print(f"Source: {data['source']}")
print(
    f"ds000220 '{data['dataset_name']}': n_TBI={part['n_tbi']} (12 anonymous rows in .mat), "
    f"n_HC={part['n_hc']} | mean months (all 14): TP1={part['mean_mo_tp1']:.1f}, "
    f"TP2={part['mean_mo_tp2']:.1f}, TP3={part['mean_mo_tp3']:.1f}"
)
print(
    f"Schaefer-400 alignment check: aligned={al['is_aligned']} | "
    f"homotopic FC openneuro={al['emp_homo']:.3f} (global={al['emp_global']:.3f}) vs "
    f"hcp400={al['ref_homo']:.3f} (global={al['ref_global']:.3f}) | "
    f"r(FC_emp, FC_hcp)={al['r_fc_grp_ref']:.3f}"
)
for gname, subs in data["groups"].items():
    print(f"  {gname:8s}: {len(subs)} subjects, shape={subs[0].shape}")

# %% [markdown]
# ## 2. Empirical Amplitude Turbulence & Cross-Scale Cascade (Exploratory)
#
# > **Important parcellation caveat**: As the diagnostic above confirms, the within-hemisphere
# > parcel ordering of `tseries_openneuro_*_sch400.mat` does **not** match `hcp_group_mtrx-400.mat`
# > (`homotopic FC = 0.023` vs. `0.306`, `r = 0.168`). We therefore treat distance-kernel empirical
# > metrics as **exploratory**, while the `SupHopf` model in Sections 3–4 uses the internally aligned
# > `hcp_group_mtrx-400.mat` distances and SC.
# >
# > Note that we use TVB's built-in `analyzers.waves.cross_scale_information_cascade(..., zero_diagonal=True)`
# > for the Deco & Kringelbach (2020) cross-scale correlation $\mathrm{corr}(R_{\lambda_k}(t), R_{\lambda_{k+1}}(t+\Delta t))$
# > in **both** Figure 1B and Figure 2A, alongside same-scale `information_cascade` temporal autocorrelation ($\lambda = 0.09$).

# %%
from scipy import stats

emp = mm24.compute_empirical_turbulence(data, lambdas=(0.27, 0.21, 0.15, 0.09, 0.06, 0.03), lam_ref=0.09)
ref_idx = 3  # lambda = 0.09 mm^-1
print(f"{'Group':9s} | {'Turb (lam=0.09)':15s} | {'Cross-Scale':11s} | {'R_lam Autocorr':14s} | {'Peak freq (Hz)':14s}")
for gname in ("HC", "TBI_3mo", "TBI_6mo", "TBI_12mo"):
    info = emp["groups"][gname]
    t_mu = info["turb_mat"][:, ref_idx].mean()
    c_mu = info["cascade"].mean()
    a_mu = info["autocorr"].mean()
    f_mu = info["f_diff"].mean()
    print(f"{gname:9s} | {t_mu:15.4f} | {c_mu:11.4f} | {a_mu:14.4f} | {f_mu:14.4f}")

_, p_hc_t1 = stats.ttest_ind(emp["groups"]["HC"]["turb_mat"][:, ref_idx], emp["groups"]["TBI_3mo"]["turb_mat"][:, ref_idx])
_, p_t1_t2 = stats.ttest_rel(emp["groups"]["TBI_3mo"]["turb_mat"][:, ref_idx], emp["groups"]["TBI_6mo"]["turb_mat"][:, ref_idx])
_, p_t2_t3 = stats.ttest_rel(emp["groups"]["TBI_6mo"]["turb_mat"][:, ref_idx], emp["groups"]["TBI_12mo"]["turb_mat"][:, ref_idx])
print(f"Turbulence t-tests (lam=0.09): HC vs 3mo p={p_hc_t1:.4f} | 3mo vs 6mo p={p_t1_t2:.4f} | 6mo vs 12mo p={p_t2_t3:.4f}")

fig_emp = mm24.plot_empirical_turbulence(emp)
plt.show()

# %% [markdown]
# ## 3. TVB `SupHopf` EDR+SC Global Coupling `nb.sweep` & Recovery Working Points
#
# For fast laptop execution, we subsample every 4th parcel (`N = 100` stratified across Schaefer-400),
# construct the EDR + long-range structural exception connectome (`C_max = 0.2`), and sweep
# `G ∈ [0.02, 1.60]` (16 points × 3 stochastic seeds) using TVB's stock `models.SupHopf` in C++ `nb.sweep`.
# Working points are fitted against the **aligned** `hcp_group_mtrx-400` FC-distance curve and empirical
# amplitude turbulence (avoiding fitting against the misaligned OpenNeuro FC-distance curves).

# %%
idx_sub = np.arange(0, 400, 4)
dist_sub = data["dist_mm"][np.ix_(idx_sub, idx_sub)]
sc_sub = data["sc_emp"][np.ix_(idx_sub, idx_sub)]
fc_ref_sub = data["fc_ref"][np.ix_(idx_sub, idx_sub)]
f_diff_sub = emp["groups"]["HC"]["f_diff"][idx_sub]
c_edr = mm24.build_edr_connectome(dist_sub, sc_sub, lam=0.18, long_range_quantile=0.92)
n_sub = len(idx_sub)

sigma = 0.015
nsig = np.full((2, n_sub), 0.5 * (sigma ** 2), dtype=np.float64)
hopf_model = models.SupHopf(
    a=np.full(n_sub, -0.02, dtype=np.float64),
    omega=2.0 * np.pi * f_diff_sub,
    variables_of_interest=("x", "y"),
)
ctx_sn = Subnetwork(
    name="ctx",
    model=hopf_model,
    scheme=integrators.EulerStochastic(
        dt=0.1,
        noise=integrators.noise.Additive(nsig=nsig, noise_seed=42),
    ),
    nnodes=n_sub,
    monitors=[monitors.TemporalAverage(period=2.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "x", "x", weights=c_edr, lengths=np.zeros_like(c_edr), cv=1000.0, coupling=Difference(a=1.0)),
    intra(ctx_sn, "y", "y", weights=c_edr, lengths=np.zeros_like(c_edr), cv=1000.0, coupling=Difference(a=1.0)),
]
nets = NetworkSet(subnets=[ctx_sn]).configure()

g_grid = np.linspace(0.02, 1.60, 16, dtype=np.float64)
n_seeds_g = 3
ic_zero = np.full((2, n_sub, 1), 0.02, dtype=np.float32)
sw_g = nb.sweep(
    nets,
    simulation_length=328.0,
    burn_in_ms=40.0,
    monitor_period_ms=2.0,
    initial_states=[ic_zero],
    n_seeds=n_seeds_g,
    seed=42,
    device="cpu",
    **{
        "ctx.intra#0.a": g_grid,
        "ctx.intra#1.a": g_grid,
    },
)
traces_g = np.asarray(sw_g.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
sw_scores = mm24.score_hopf_g_sweep(
    traces_g,
    g_grid,
    dist_sub,
    emp["groups"],
    fc_ref_sub=fc_ref_sub,
    lambdas=emp["lambdas"],
    lam_ref=0.09,
    tr_s=2.0,
    n_seeds=n_seeds_g,
)
print(f"SupHopf G-sweep elapsed: {sw_g.elapsed:.2f} s | traces shape: {traces_g.shape} ({len(g_grid)} G × {n_seeds_g} seeds)")
bi_ref, bg_ref = sw_scores["best_ref"]
print(f"  Aligned HCP-400 FC-distance best G={bg_ref:.2f} (RMSE={sw_scores['ref_rmse'][bi_ref]:.4f})")
for gname in ("HC", "TBI_3mo", "TBI_6mo", "TBI_12mo"):
    bi, bg = sw_scores["best_g"][gname]
    print(f"  Best G for {gname:8s}: G={bg:.2f} (sim turb={sw_scores['turb'][bi]:.4f}, cross-scale={sw_scores['cascade'][bi]:.4f})")

# %% [markdown]
# ## 4. Sustained Hub-Forcing Network Recruitment Across Coupling Regimes
#
# Rather than an unforced `t = 0` impulse (whose residual norm decays faster at higher `G` via Laplacian
# dissipation), we apply **sustained hub excitability forcing** (`a_hub: -0.02 → +0.04` on the top-10 EDR
# hubs, mimicking continuous stimulation toward the supercritical regime) and measure the **non-hub
# recruitment ratio** `||Δx_nonhub(t)|| / ||Δx_hub(t)||` across coupling regimes spanning acute TBI
# through HC and strong coupling.

# %%
g_hc_fit = sw_scores["best_g"]["HC"][1]
g_conds = np.array([0.05, 0.15, round(g_hc_fit, 2), 0.80, 1.40], dtype=np.float64)
g_conds = np.unique(g_conds)
cond_labels = [f"G={g:.2f}" + (" (HC fit)" if abs(g - g_hc_fit) < 0.01 else "") for g in g_conds]

hubs = np.argsort(c_edr.sum(axis=1))[-10:]
a_pert = np.full(n_sub, -0.02, dtype=np.float64)
a_pert[hubs] = 0.04
delta_a = 0.06

sw_base = nb.sweep(
    nets, simulation_length=160.0, burn_in_ms=40.0, monitor_period_ms=2.0,
    seed=42, device="cpu",
    **{"ctx.intra#0.a": g_conds, "ctx.intra#1.a": g_conds},
)
sw_pert = nb.sweep(
    nets, simulation_length=160.0, burn_in_ms=40.0, monitor_period_ms=2.0,
    seed=42, device="cpu",
    **{
        "ctx.intra#0.a": g_conds,
        "ctx.intra#1.a": g_conds,
        "ctx.a": np.repeat(a_pert[None, :], len(g_conds), axis=0),
    },
)
reactivity = mm24.compute_perturbation_reactivity(
    np.asarray(sw_base.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64),
    np.asarray(sw_pert.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64),
    eps=delta_a,
    labels=cond_labels,
    hub_indices=hubs,
)
for lbl in cond_labels:
    r = reactivity[lbl]
    print(
        f"  {lbl:16s} | hub RMS={r['hub_rms']:.4f} | non-hub RMS={r['nonhub_rms']:.4f} | "
        f"recruited ratio={r['mean_spread_ratio']:.3f} (peak={r['peak_spread_ratio']:.3f})"
    )

fig_sim = mm24.plot_hopf_sweep_and_reactivity(sw_scores, emp, reactivity, dt_out_s=2.0)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Parcel ordering check caught a real mismatch**: OpenNeuro `tseries_openneuro_*_sch400.mat` and
#   `brain-networks/local_scfc` `hcp_group_mtrx-400.mat` share LH/RH halves but differ in within-hemisphere
#   Schaefer-400 ordering (`homotopic FC = 0.023` vs `0.306`, `r = 0.168`). Fitting `SupHopf` `G` against
#   the **aligned** `hcp_group_mtrx-400` FC-distance curve and empirical turbulence cleanly separates the
#   HC working point (`G = 0.34`, also minimizing HCP-400 FC-distance RMSE at `0.0800`) from lower-turbulence TBI states (`G = 0.02`).
# - **Built-in TVB cross-scale cascade**: Both empirical (Fig. 1B) and simulated (Fig. 2A) panels now call
#   TVB's native `analyzers.waves.cross_scale_information_cascade(..., zero_diagonal=True)`, ensuring strict
#   metric parity.
# - **Sustained hub-forcing recruitment**: Under continuous supercritical hub drive (`a_hub: -0.02 → +0.04`),
#   the non-hub recruitment ratio `||Δx_nonhub|| / ||Δx_hub||` rises monotonically with coupling $G$,
#   matching the higher network-wide information-transfer regime of healthy controls relative to acute TBI.
