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
# $\sigma = 0.01$, `TR = 2.0 s`), diffusively coupled via an **Exponential Distance Rule (EDR)**
# plus long-range structural exceptions, max-normalized to `0.2`:
#
# $$C_{ij} = \max\!\big(e^{-\lambda d_{ij}},\, C^{\mathrm{long}}_{ij}\big), \qquad
# R_\lambda(t, i) = \left|\frac{\sum_j e^{-\lambda d_{ij}} e^{i \phi_j(t)}}{\sum_j e^{-\lambda d_{ij}}}\right|, \qquad
# D = \mathrm{std}_{t, i}\!\big(R_\lambda(t, i)\big).$$
#
# ## Paper vs. Demo Scope
# | Aspect | Martínez-Molina et al. (2024) | This Demo |
# |---|---|---|
# | Empirical rs-fMRI | Schaefer-1000 (`ds000220`, 3, 6, 12 mo TBI + HC) | Full Schaefer-400 empirical `.mat` (`12 HC`, `12 TBI × 3 tp`) |
# | Structural distance/SC | Schaefer-1000 `SchaeferCOG` + `SClongrange` | CC-BY 4.0 Schaefer-400 `hcp_group_mtrx-400.mat` |
# | Turbulence metrics | Custom MATLAB vortex/cascade toolbox | TVB `analyzers.waves.{local_kuramoto_order, amplitude_turbulence, information_cascade}` |
# | `SupHopf` `nb.sweep` | 1000-node HPC sweep (`G ∈ [0, 3]`) | Stratified `N=100` cortical sub-parcellation, 8-point `G` sweep + perturbation reactivity |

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
print(f"Source: {data['source']}")
print(
    f"ds000220 '{data['dataset_name']}': n_TBI={part['n_tbi']}, n_HC={part['n_hc']} | "
    f"mean months post-injury: TP1={part['mean_mo_tp1']:.1f}, TP2={part['mean_mo_tp2']:.1f}, TP3={part['mean_mo_tp3']:.1f}"
)
for gname, subs in data["groups"].items():
    print(f"  {gname:8s}: {len(subs)} subjects, shape={subs[0].shape}")

# %% [markdown]
# ## 2. Empirical Amplitude Turbulence & Longitudinal Recovery (`analyzers.waves`)
#
# We bandpass-filter (`0.008–0.08 Hz`), extract Hilbert phases, and run TVB's
# `amplitude_turbulence`, `local_kuramoto_order`, and `information_cascade` across all 400 parcels.

# %%
emp = mm24.compute_empirical_turbulence(data, lambdas=(0.27, 0.21, 0.15, 0.09, 0.06, 0.03))
ref_idx = 3  # lambda = 0.09 mm^-1
print(f"{'Group':9s} | {'Turb (lam=0.09)':15s} | {'Info Cascade':12s} | {'Peak freq (Hz)':14s}")
for gname in ("HC", "TBI_3mo", "TBI_6mo", "TBI_12mo"):
    info = emp["groups"][gname]
    t_mu = info["turb_mat"][:, ref_idx].mean()
    c_mu = info["cascade"].mean()
    f_mu = info["f_diff"].mean()
    print(f"{gname:9s} | {t_mu:15.4f} | {c_mu:12.4f} | {f_mu:14.4f}")

fig_emp = mm24.plot_empirical_turbulence(emp)
plt.show()

# %% [markdown]
# ## 3. TVB `SupHopf` EDR+SC Global Coupling `nb.sweep` & Recovery Working Points
#
# For fast laptop execution, we subsample every 4th parcel (`N = 100` stratified across Schaefer-400),
# construct the EDR + long-range structural exception connectome (`C_max = 0.2`), and sweep
# `G ∈ [0.2, 2.6]` using TVB's stock `models.SupHopf` in C++ `nb.sweep`.

# %%
idx_sub = np.arange(0, 400, 4)
dist_sub = data["dist_mm"][np.ix_(idx_sub, idx_sub)]
sc_sub = data["sc_emp"][np.ix_(idx_sub, idx_sub)]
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

g_grid = np.linspace(0.2, 2.6, 8, dtype=np.float64)
ic_zero = np.full((2, n_sub, 1), 0.02, dtype=np.float32)
sw_g = nb.sweep(
    nets,
    simulation_length=328.0,
    burn_in_ms=40.0,
    monitor_period_ms=2.0,
    initial_states=[ic_zero],
    seed=42,
    device="cpu",
    **{
        "ctx.intra#0.a": g_grid,
        "ctx.intra#1.a": g_grid,
    },
)
traces_g = np.asarray(sw_g.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
sw_scores = mm24.score_hopf_g_sweep(traces_g, g_grid, dist_sub, emp["groups"], lam_ref=0.09, tr_s=2.0)
print(f"SupHopf G-sweep elapsed: {sw_g.elapsed:.2f} s | traces shape: {traces_g.shape}")
for gname in ("HC", "TBI_3mo", "TBI_6mo", "TBI_12mo"):
    bi, bg = sw_scores["best_g"][gname]
    print(f"  Best G for {gname:8s}: G={bg:.2f} (sim turb={sw_scores['turb'][bi]:.4f}, cascade={sw_scores['cascade'][bi]:.4f})")

# %% [markdown]
# ## 4. In Silico Perturbation Reactivity Across Recovery Coupling Regimes
#
# To mimic the paper's simulated perturbation / reactivity test (Fig. 5), we compare
# matched-seed perturbed vs. unperturbed `SupHopf` trajectories across representative coupling
# regimes spanning acute TBI (low effective `G`) through subacute/chronic recovery to HC.
# Note: for an unforced impulse under diffusive `Difference` coupling, larger `G` increases
# Laplacian dissipation out of the stimulated hubs, lowering the residual norm faster.

# %%
g_conds = np.array([
    max(0.2, sw_scores["best_g"]["TBI_3mo"][1]),
    sw_scores["best_g"]["TBI_6mo"][1],
    sw_scores["best_g"]["TBI_12mo"][1],
    sw_scores["best_g"]["HC"][1],
], dtype=np.float64)
# Ensure distinct visual spread if empirical curves pick adjacent/identical grid points
if len(np.unique(g_conds)) < 3:
    print(
        f"Note: fitted working points {np.round(g_conds, 2).tolist()} had <3 unique G values; "
        "substituting illustrative reactivity grid [0.40, 0.90, 1.40, 2.20]."
    )
    g_conds = np.array([0.4, 0.9, 1.4, 2.2], dtype=np.float64)
    cond_labels = [f"G={g:.1f} (illus.)" for g in g_conds]
else:
    cond_labels = ["TBI_3mo", "TBI_6mo", "TBI_12mo", "HC"]

eps = 0.05
ic_base = np.zeros((2, n_sub, 1), dtype=np.float32)
ic_pert = ic_base.copy()
hubs = np.argsort(c_edr.sum(axis=1))[-10:]
ic_pert[0, hubs, 0] = eps

sw_base = nb.sweep(
    nets, simulation_length=60.0, burn_in_ms=0.0, monitor_period_ms=2.0,
    initial_states=[ic_base], seed=42, device="cpu",
    **{"ctx.intra#0.a": g_conds, "ctx.intra#1.a": g_conds},
)
sw_pert = nb.sweep(
    nets, simulation_length=60.0, burn_in_ms=0.0, monitor_period_ms=2.0,
    initial_states=[ic_pert], seed=42, device="cpu",
    **{"ctx.intra#0.a": g_conds, "ctx.intra#1.a": g_conds},
)
reactivity = mm24.compute_perturbation_reactivity(
    np.asarray(sw_base.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64),
    np.asarray(sw_pert.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64),
    eps=eps,
    labels=cond_labels,
)
for lbl, g_val in zip(cond_labels, g_conds):
    print(
        f"  {lbl:8s} (G={g_val:.2f}) | mean reactivity={reactivity[lbl]['mean_reactivity']:.3f} | "
        f"peak={reactivity[lbl]['peak_reactivity']:.3f}"
    )

fig_sim = mm24.plot_hopf_sweep_and_reactivity(sw_scores, emp, reactivity, dt_out_s=2.0)
plt.show()
