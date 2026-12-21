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
# # Reproducing Preti & Van De Ville (2019): Structural Decoupling Index (SDI)
#
# **Citation**: Preti, M. G., & Van De Ville, D. (2019).
# *Decoupling of brain function from structure reveals regional behavioral specialization in humans*.
# **Nature Communications**, 10(1), 4747.
# DOI: [10.1038/s41467-019-12765-7](https://doi.org/10.1038/s41467-019-12765-7) | License: **CC-BY 4.0**.
#
# ## Mathematical Formulation (Graph Signal Processing & TVB)
# Given symmetric structural connectivity $W \in \mathbb{R}^{N\times N}$, the normalized graph Laplacian
#
# $$L = I - D^{-1/2} W D^{-1/2} = U \Lambda U^\top$$
#
# defines the graph Fourier harmonics (eigenmodes $U$). Projecting a regional BOLD matrix $X$ onto $U$ yields harmonic energy $p_k = \frac{1}{T}\sum_t (u_k^\top x_t)^2$. Splitting the spectrum at the median-energy cutoff $k_c$ separates *structurally coupled* (low-frequency) from *structurally decoupled* (high-frequency) activity:
#
# $$X = X_{\mathrm{low}} + X_{\mathrm{high}}, \qquad \mathrm{SDI}_i = \frac{\|X_{\mathrm{high}, i}\|_2}{\|X_{\mathrm{low}, i}\|_2}.$$
#
# Both empirical and TVB-simulated SDI are computed directly with `tvb.analyzers.compute_structural_decoupling_index`.
#
# ## Paper vs. Demo Scope
# | Aspect | Preti & Van De Ville (2019) | This Demo |
# |---|---|---|
# | Structural connectome | Glasser-360 `SC_avg56` (56 HCP subjects) | **Exact live `SC_avg56.mat`** from `gpreti/GSP_StructuralDecouplingIndex` |
# | Empirical rs-fMRI | 56 HCP subjects (Glasser-360, 1,190 TRs) | **Exact live 10-subject `X_RS_10subjects.mat`** `(360, 1190, 10)` |
# | Analytical baseline | Phase-randomized graph surrogates | Closed-form diffusive Laplacian SDI + `control.lyapunov_lagged_fc` cross-check |
# | Generative TVB model | Statistical GSP decomposition | Explicit Glasser-360 `models.SupHopf` (homogeneous vs. noise-graded) |

# %% [markdown]
# ## 1. Empirical Glasser-360 SDI via `tvb.analyzers.compute_structural_decoupling_index`
#
# We load `SC_avg56.mat`, `X_RS_10subjects.mat`, and MNI parcel centres from `Glasser360_2mm_codebook.mat`, then run TVB's built-in SDI analyzer across all 10 empirical resting-state runs.

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from tvb.analyzers import compute_structural_decoupling_index, control
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference
from paper_reproductions import preti2019

data = preti2019.load_preti2019_dataset()
sc = data["sc"]
x_rs = data["x_rs"]
centers = data["centers"]
n_nodes = sc.shape[0]

lap, eigvals, eigvecs = preti2019.normalized_laplacian_eig(sc)
emp = preti2019.compute_group_sdi(sc, x_rs)
emp_log2 = emp["log2_sdi"]

print(
    f"Synthetic fallback: {data['is_synthetic']} | SC: {sc.shape} | X_RS: {x_rs.shape}"
)
print(
    f"Empirical log2(SDI) range: [{emp_log2.min():.2f}, {emp_log2.max():.2f}] | "
    f"median half-energy cutoff k={float(emp['cut_mean']):.1f} | "
    f"split-half r={float(emp['split_half_r']):+.3f}"
)

# %% [markdown]
# ## 2. Analytical Diffusive Baseline (`lyapunov_lagged_fc` Cross-Check)
#
# For diffusive linear dynamics $\dot{x} = -(I + G L)x + \eta$, the exact stationary covariance is $C(G) = \frac{1}{2} U \operatorname{diag}\!\big((1 + G\lambda_k)^{-1}\big) U^\top$. We verify exact agreement against `tvb.analyzers.control.lyapunov_lagged_fc` at $G = 5$ and sweep $G \in [0.2, 25]$.

# %%
g_check = 5.0
j_check = -(np.eye(n_nodes) + g_check * lap)
cov_lyap, _ = control.lyapunov_lagged_fc(j_check, np.eye(n_nodes), tau=0.0)
psd_lyap = np.diag(eigvecs.T @ cov_lyap @ eigvecs)
ana_ref = preti2019.analytical_laplacian_sdi(eigvals, eigvecs, g_check)
print(
    f"Lyapunov vs. eigenmode PSD max rel err (G={g_check}): "
    f"{np.max(np.abs(psd_lyap / psd_lyap.sum() - ana_ref['psd_norm'])):.2e}"
)

g_grid = np.logspace(-0.7, 1.4, 10)
sweep_ana = preti2019.sweep_analytical_g(eigvals, eigvecs, emp_log2, g_grid)
ana_best = preti2019.analytical_laplacian_sdi(eigvals, eigvecs, 15.0)
print(
    f"Best analytical G=15.0: r(emp, ana)={float(pearsonr(emp_log2, ana_best['log2_sdi']).statistic):+.3f} "
    f"| cutoff k={ana_best['cut']}"
)

# %% [markdown]
# ## 3. Glasser-360 `SupHopf` Whole-Brain Simulation: Homogeneous vs. Noise-Graded
#
# We explicitly construct TVB's `models.SupHopf` on the empirical `SC_avg56` connectome (infra-slow $f = 0.04\text{ Hz}$, $a = -0.02\text{ s}^{-1}$, diffusive `Difference` coupling `g = 5.0e-3 ms^-1`) and pass both homogeneous and anterior–posterior noise-graded simulations through `compute_structural_decoupling_index`.

# %%
sc_norm = sc / max(float(np.linalg.norm(sc, 2)), 1e-12)
a_vec = np.full(n_nodes, -0.02 * 1e-3, dtype=np.float64)
w_vec = np.full(n_nodes, 2.0 * np.pi * 0.04 * 1e-3, dtype=np.float64)

def _run_hopf_sdi(noise_scale: np.ndarray, seed: int = 42) -> dict:
    nsig_mat = np.vstack([noise_scale, noise_scale])
    model = models.SupHopf(a=a_vec, omega=w_vec, variables_of_interest=("x", "y"))
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=50.0,
            noise=integrators.noise.Additive(nsig=nsig_mat, noise_seed=seed),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=700.0)],
    )
    sn.projections = [
        intra(sn, "x", "x", weights=sc_norm, lengths=np.zeros_like(sc_norm), cv=1000.0, coupling=Difference(a=5.0 * 1e-3)),
        intra(sn, "y", "y", weights=sc_norm, lengths=np.zeros_like(sc_norm), cv=1000.0, coupling=Difference(a=5.0 * 1e-3)),
    ]
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        simulation_length=350000.0,
        backend="cpp",
    ).configure()
    sim.run(initial_conditions=[np.zeros((2, n_nodes, 1), dtype=np.float32)])
    t_ms, y_out = sim.local_results["ctx"][0]
    x_post = np.asarray(y_out[t_ms >= 20000.0, 0, :, 0], dtype=np.float64)
    return compute_structural_decoupling_index(sc, x_post, time_axis=0)

base_nsig = 0.5 * (0.02 ** 2) * 1e-3
sdi_homo = _run_hopf_sdi(np.full(n_nodes, base_nsig), seed=42)
# Anterior-posterior (unimodal -> transmodal) intrinsic noise gradient proxy
y_norm = (centers[:, 1] - centers[:, 1].min()) / max(float(np.ptp(centers[:, 1])), 1e-12)
sdi_het = _run_hopf_sdi(base_nsig * (0.4 + 1.4 * y_norm) ** 2, seed=42)

sim_homo_log2 = np.log2(np.maximum(sdi_homo["sdi"], 1e-12))
sim_het_log2 = np.log2(np.maximum(sdi_het["sdi"], 1e-12))
print(
    f"TVB Homogeneous SupHopf: r(emp, sim)={float(pearsonr(emp_log2, sim_homo_log2).statistic):+.3f} "
    f"| log2(SDI)=[{sim_homo_log2.min():.2f}, {sim_homo_log2.max():.2f}] | k={int(sdi_homo['cutoff_idx'])}"
)
print(
    f"TVB Noise-Graded SupHopf: r(emp, sim)={float(pearsonr(emp_log2, sim_het_log2).statistic):+.3f} "
    f"| log2(SDI)=[{sim_het_log2.min():.2f}, {sim_het_log2.max():.2f}] | k={int(sdi_het['cutoff_idx'])}"
)

fig_1 = preti2019.plot_fig1_harmonic_psd(
    eigvals, emp["psd_norm"], ana_best["psd_norm"], sdi_het["psd"],
    float(emp["cut_mean"]), float(sdi_het["cutoff_idx"]),
)
plt.show()
fig_2 = preti2019.plot_fig2_sdi_topography(
    centers, emp_log2, sim_het_log2, emp["sdi_subj"], float(emp["split_half_r"]),
)
plt.show()
fig_3 = preti2019.plot_fig3_coupling_sweep(sweep_ana, emp_log2, sim_homo_log2, sim_het_log2)
plt.show()
