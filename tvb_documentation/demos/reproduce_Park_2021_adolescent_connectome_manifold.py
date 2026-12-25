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
# # Reproducing Park et al. (2021): Adolescent Structural Connectome Manifold Expansion
#
# **Citation**: Park, B.-y., Bethlehem, R. A. I., Paquola, C., Larivière, S., Rodríguez-Cruces, R.,
# Vos de Wael, R., Neuroscience in Psychiatry Network (NSPN) Consortium, Bullmore, E. T., & Bernhardt, B. C. (2021).
# *An expanding manifold in transmodal regions characterizes adolescent reconfiguration of structural connectome organization.*
# **eLife**, 10, e64694.
# DOI: [10.7554/eLife.64694](https://doi.org/10.7554/eLife.64694) *(Paper **CC-BY 4.0**; data [`MICA-MNI/micaopen`](https://github.com/MICA-MNI/micaopen/tree/master/manifold_features))*.
#
# ## Mathematical Formulation
# 1. **Normalized-angle diffusion-map embedding**: Given the symmetric Schaefer-200 structural connectome $W$,
#    we form the normalized-angle affinity $A_{ij} = 1 - \arccos(\hat{w}_i \cdot \hat{w}_j) / \pi$, apply
#    symmetric anisotropic normalization ($\alpha = 0.5$), and embed parcels into the top non-trivial
#    eigenvectors scaled by $\lambda_k^{0.5}$ (note: demo sets `t_diff = 0.5`, whereas Park et al. Methods specify `t = 0`,
#    i.e., BrainSpace multi-scale $\lambda_k/(1-\lambda_k)$; because $\lambda_{1\dots 5} \in [0.016, 0.026]$, both yield
#    nearly identical alignment, $G_1$ $r = 0.400$ vs. $0.434$, and preserve $r(\mathrm{SC\_deg}, \mathrm{ecc}) \approx +0.42$).
# 2. **Manifold eccentricity (`ManEccen.m`)**: For each parcel $i$ across the first $K = 3$ gradients,
#    $$e_i = \left\| \mathbf{g}_i - \frac{1}{N} \sum_{j=1}^{N} \mathbf{g}_j \right\|_2.$$
# 3. **Whole-brain TVB dynamics**: On the exact 200-parcel connectome we simulate
#    `models.ReducedWongWangExcInh` balanced with `tvb.analyzers.fcd.balance_fic_analytical` and BOLD monitoring,
#    paired with a 9-stage analytical `tvb.analyzers.control.lyapunov_lagged_fc` sweep as long-range transmodal
#    connections and hierarchical recurrent excitation $w_p(i)$ mature across adolescence.
#
# ## Paper vs. Demo Scope
# | Aspect | Park et al. (2021) | This Demo |
# |---|---|---|
# | Cohort / SC | Longitudinal NSPN (ages 14–25 baseline / 15–26 follow-up, `n = 208`, controlled-access) + group scaffold | Open `MICA-MNI/micaopen` `data.mat` (40.8 KB): `SC_group (200×200)`, `SC_sctx (200×14)`, `gm_ind (200×5)` |
# | Manifold geometry | BrainSpace diffusion-map gradients (`α = 0.5, t = 0`), `ManEccen.m`, `WeightedMan.m`, `WiringDist.m` | Exact NumPy/SciPy ports (`t_diff = 0.5` disclosed vs. `t = 0`; `WeightedMan` collapses 3 axes via `.mean()`) verified via Procrustes alignment against `gm_ind` |
# | Adolescent trajectory | Individual longitudinal age regression | Controlled maturation perturbation of long-range high-eccentricity edges conserving total SC |
# | TVB extension | Structural connectome analysis | 200-node `ReducedWongWangExcInh` + `balance_fic_analytical` + `Bold` (`nb.sweep`, 20 s burn-in trimmed) + scalar leaky Lyapunov sweep (`build_linear_leaky_jacobian`; note `SC_group` degree correlates `+0.416` with `ecc_dm0`, inverting SC–FC hierarchy vs. empirical NSPN) |

# %% [markdown]
# ## 1. Empirical Schaefer-200 Structural Connectome & Manifold Geometry
#
# We download and cache `manifold_features/data.mat`, compute the normalized-angle diffusion-map
# embedding (`t_diff = 0.5`, disclosed vs. Methods `t = 0`), align it orthogonally to `gm_ind`, and evaluate `ManEccen` and `WeightedMan` (collapsing the 3 weighted axes via `.mean()`) across
# the 14 subcortical structures in `SC_sctx`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers.control import lyapunov_lagged_fc
from tvb.analyzers.fcd import balance_fic_analytical, compute_fc
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import park2021 as pk

data = pk.load_park2021_data(seed=42)
sc_emp = np.asarray(data["sc"], dtype=np.float64)
sc_sctx = np.asarray(data["sc_sctx"], dtype=np.float64)
gm_ind = np.asarray(data["gm_ind"], dtype=np.float64)

# Apply matching row-wise top-10% thresholding (BrainSpace sparsity=0.90) before normalized-angle affinity.
sc_sp90 = pk.threshold_sc_sparsity(sc_emp, sparsity=0.90)
dm_emb, dm_lam = pk.compute_diffusion_map(sc_sp90, n_components=5, alpha=0.5, t_diff=0.5)
dm_aligned = pk.procrustes_align(dm_emb, gm_ind)
ecc_emp = pk.compute_manifold_eccentricity(gm_ind, n_comp=3)
ecc_dm0 = pk.compute_manifold_eccentricity(dm_emb, n_comp=3)
wd_mat = pk.compute_wiring_distance(gm_ind, n_comp=3)
w_sctx = pk.compute_subcortical_weighted_manifold(sc_sctx, gm_ind, n_comp=3)

align_r = [float(np.corrcoef(dm_aligned[:, k], gm_ind[:, k])[0, 1]) for k in range(5)]
print(
    f"Source: {data['source']} | SC: {sc_emp.shape} | SC_sctx: {sc_sctx.shape} | gm_ind: {gm_ind.shape}"
)
print(f"Procrustes DM vs gm_ind r (G1..G5): {[round(v, 3) for v in align_r]}")
# Note: SC_sctx in data.mat is identically L/R symmetric, has negative entries (min -1.10), and zero Acc columns.
print(
    f"Empirical eccentricity range: [{ecc_emp.min():.4f}, {ecc_emp.max():.4f}] | "
    f"r(ecc_dm0, ecc_emp)={float(np.corrcoef(ecc_dm0, ecc_emp)[0, 1]):+.3f} | "
    f"r(SC_deg, ecc_dm0)={float(np.corrcoef(sc_emp.sum(axis=1), ecc_dm0)[0, 1]):+.3f} | "
    f"WeightedMan finite: {int(np.sum(np.isfinite(w_sctx)))}/14"
)

fig_emp = pk.plot_empirical_manifold(data, dm_aligned, dm_lam, ecc_emp, w_sctx)
plt.show()

# %% [markdown]
# ## 2. Adolescent Maturation Perturbation & Structural Manifold Expansion
#
# To model adolescent long-range transmodal myelination/rewiring anchored to the open group
# connectome, we conserve total SC weight while selectively strengthening long-range edges
# linking high-eccentricity (transmodal) regions across stages $s \in [0, 1]$.

# %%
sc_mature = pk.build_maturation_sc(sc_emp, ecc_dm0, wd_mat, stage=1.0, strength=0.9)
sc_mature_sp90 = pk.threshold_sc_sparsity(sc_mature, sparsity=0.90)
dm_mat, _ = pk.compute_diffusion_map(sc_mature_sp90, n_components=5, alpha=0.5, t_diff=0.5)
ecc_dm1 = pk.compute_manifold_eccentricity(dm_mat, gm_ref=dm_emb, n_comp=3)
delta_ecc_struct = ecc_dm1 - ecc_dm0
lo_s, hi_s = pk.compute_quartile_means(delta_ecc_struct, ecc_dm0)
r_exp = float(np.corrcoef(ecc_dm0, delta_ecc_struct)[0, 1])
print(
    f"Structural manifold expansion: corr(Δecc, ecc0) = {r_exp:+.3f} | "
    f"Δecc mean low-ecc = {lo_s:+.5f}, high-ecc = {hi_s:+.5f}"
)

# %% [markdown]
# ## 3. TVB 200-Node `ReducedWongWangExcInh` BOLD Sweep & Analytical SC–FC Divergence
#
# We configure a 200-node TVB `ReducedWongWangExcInh` network on `SC_group` with feedback
# inhibition control (`balance_fic_analytical`) and sweep 4 developmental stages of mild hierarchical
# recurrent excitation $w_p(i)$ via `nb.sweep` with BOLD output (`burn_in_ms = 20000.0` trimmed cleanly
# by `notebook.py`, leaving `162` post-burn-in TRs at `0.8 s`). In parallel, we evaluate a 9-stage
# scalar leaky Lyapunov curve (`build_linear_leaky_jacobian`). **Important caveat**: in the open
# `SC_group` scaffold, degree correlates positively with eccentricity (`r = +0.416`), so both models
# exhibit higher SC–FC coupling in high-eccentricity than low-eccentricity regions (inverted relative
# to canonical human unimodal-high / transmodal-low decoupling in Park et al., 2021).

# %%
n_nodes = sc_emp.shape[0]
w_base = sc_emp / max(float(sc_emp.sum(axis=1).mean()), 1e-12)
lengths = np.full((n_nodes, n_nodes), 50.0, dtype=np.float64)
np.fill_diagonal(lengths, 0.0)
trans_norm = (ecc_dm0 - float(ecc_dm0.min())) / max(float(np.ptp(ecc_dm0)), 1e-12)
trans_z = pk.zscore_1d(ecc_dm0)

g_cpl = 1.2
ji_base = balance_fic_analytical(w_base, G=g_cpl)
stages_bold = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float64)
wp_sweep = np.array(
    [np.clip(1.40 + 0.12 * s * trans_z, 1.20, 1.60) for s in stages_bold],
    dtype=np.float64,
)
# Rebalance analytical FIC J_i per stage to match each heterogeneous w_p profile
ji_sweep = np.array(
    [pk.rebalance_fic_for_wp(w_base, g_cpl, wp_sweep[idx]) for idx in range(len(stages_bold))],
    dtype=np.float64,
)

rww = models.ReducedWongWangExcInh(G=np.array([g_cpl]), J_i=ji_base)
ctx_sn = Subnetwork(
    name="ctx",
    model=rww,
    scheme=integrators.EulerStochastic(
        dt=1.0,
        noise=integrators.noise.Additive(nsig=np.array([5e-4, 5e-4]), noise_seed=42),
    ),
    nnodes=n_nodes,
    monitors=[monitors.TemporalAverage(period=100.0)],
)
ctx_sn.projections = [
    intra(ctx_sn, "S_e", "S_e", weights=w_base, lengths=lengths, cv=4.0, coupling=Linear(a=1.0))
]
nets = NetworkSet(subnets=[ctx_sn]).configure()

sweep_res = nb.sweep(
    nets,
    simulation_length=150000.0,
    burn_in_ms=20000.0,
    monitor="bold",
    bold_period=800.0,
    grid=False,
    seed=42,
    device="cpu",
    **{"ctx.w_p": wp_sweep, "ctx.J_i": ji_sweep},
)
bold_all = np.asarray(sweep_res.bold["ctx"], dtype=np.float64)

func_ecc_lo = np.zeros(len(stages_bold))
func_ecc_hi = np.zeros(len(stages_bold))
scfc_bold_lo = np.zeros(len(stages_bold))
scfc_bold_hi = np.zeros(len(stages_bold))
fc_list = []
fc_gm0 = None
for idx in range(len(stages_bold)):
    fc_i = compute_fc(bold_all[idx, :, 0, :, 0])
    fc_list.append(fc_i)
    fc_pos = np.maximum(fc_i.copy(), 0.0)
    np.fill_diagonal(fc_pos, 0.0)
    # Keep top 20% edges per row (BrainSpace sparsity=0.80 convention for dense FC)
    row_thr = np.quantile(fc_pos, 0.80, axis=1, keepdims=True)
    fc_sp = np.where(fc_pos >= row_thr, fc_pos, 0.0)
    f_gm_i, _ = pk.compute_diffusion_map(fc_sp, n_components=5, alpha=0.5, t_diff=0.5)
    if fc_gm0 is None:
        fc_gm0 = f_gm_i
    f_ecc_i = pk.compute_manifold_eccentricity(f_gm_i, gm_ref=fc_gm0, n_comp=3)
    func_ecc_lo[idx], func_ecc_hi[idx] = pk.compute_quartile_means(f_ecc_i, ecc_dm0)
    scfc_i = pk.compute_node_sc_fc_coupling(sc_emp, fc_i)
    scfc_bold_lo[idx], scfc_bold_hi[idx] = pk.compute_quartile_means(scfc_i, ecc_dm0)

# 9-stage analytical Lyapunov FC sweep jointly maturing SC and local transmodal gain
stages_lyap = np.linspace(0.0, 1.0, 9)
scfc_lyap_lo = np.zeros(len(stages_lyap))
scfc_lyap_hi = np.zeros(len(stages_lyap))
q_eye = np.eye(n_nodes, dtype=np.float64)
for idx, st in enumerate(stages_lyap):
    sc_st = pk.build_maturation_sc(sc_emp, ecc_dm0, wd_mat, stage=float(st), strength=0.9)
    jac_st = pk.build_linear_leaky_jacobian(sc_st, g_cpl=0.82, trans_axis=trans_norm, stage=float(st))
    cov_st, _ = lyapunov_lagged_fc(jac_st, q_eye, tau=0.0)
    sd_st = np.sqrt(np.maximum(np.diag(cov_st), 1e-12))
    fc_st = cov_st / np.outer(sd_st, sd_st)
    scfc_st = pk.compute_node_sc_fc_coupling(sc_st, fc_st)
    scfc_lyap_lo[idx], scfc_lyap_hi[idx] = pk.compute_quartile_means(scfc_st, ecc_dm0)

g1_order = np.argsort(gm_ind[:, 0])
fc_diff_ord = (fc_list[-1] - fc_list[0])[np.ix_(g1_order, g1_order)]
print(
    f"nb.sweep elapsed: {sweep_res.elapsed_seconds:.2f} s | BOLD shape: {bold_all.shape}"
)
print(
    f"BOLD func ecc (0→1): low={func_ecc_lo[0]:.4f}→{func_ecc_lo[-1]:.4f}, "
    f"high={func_ecc_hi[0]:.4f}→{func_ecc_hi[-1]:.4f}"
)
print(
    f"Lyapunov SC–FC (0→1): low={scfc_lyap_lo[0]:.3f}→{scfc_lyap_lo[-1]:.3f}, "
    f"high={scfc_lyap_hi[0]:.3f}→{scfc_lyap_hi[-1]:.3f}"
)

fig_tvb = pk.plot_adolescent_expansion_and_tvb(
    ecc_dm0,
    delta_ecc_struct,
    stages_bold,
    func_ecc_lo,
    func_ecc_hi,
    stages_lyap,
    scfc_lyap_lo,
    scfc_lyap_hi,
    scfc_bold_lo,
    scfc_bold_hi,
    fc_diff_ord,
)
plt.show()
