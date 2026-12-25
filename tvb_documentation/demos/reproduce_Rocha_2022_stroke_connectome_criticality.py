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
# # Reproducing Rocha et al. (2022): Recovery of Criticality in Personalized Stroke Connectomes
#
# **Citation**: Rocha, R. P., Koçillari, L., Suweis, S., De Filippo De Grazia, M., Thiebaut de Schotten, M.,
# Zorzi, M., & Corbetta, M. (2022). *Recovery of neural dynamics criticality in personalized whole-brain models
# of stroke.* **Nature Communications**, 13(1), 3683.
# DOI: [10.1038/s41467-022-30892-6](https://doi.org/10.1038/s41467-022-30892-6) (CC-BY 4.0).
# **Data**: Zenodo [`10.5281/zenodo.6459955`](https://zenodo.org/records/6459955) /
# [CorbettaLab/Rodrigo2022NatComm](https://github.com/CorbettaLab/Rodrigo2022NatComm).
#
# ## Two-Model Strategy (Discrete Reference + Continuous TVB Mean-Field)
# **Important modeling distinction**: The paper's original `DYN.f90` is a **discrete-time 3-state stochastic
# cellular automaton** (Greenberg–Hastings: quiescent `0`, excited `1`, refractory `-1`) swept across 31
# activation thresholds $T \in [0, 0.198]$ with spontaneous firing $p_{\mathrm{spont}} = 0.005$ and recovery
# $p_{\mathrm{rec}} = 0.360$.
#
# 1. We faithfully replicate the exact **vectorized Greenberg–Hastings automaton** on the 319-ROI connectome,
#    individual control/stroke SC matrices, and compare directly to the bundled `Source_Data.zip` (`Fig2–Fig3`).
# 2. Alongside it, we construct a continuous TVB **`models.ReducedWongWang`** whole-brain network and run
#    C++ **`nb.sweep`** across global coupling $G$ on representative control and **paired longitudinal**
#    stroke connectomes (`pat_3` = 3 mo, `pat_1` = 1 yr per `Source_Data/README.txt`). Because the
#    published SC matrices are row-stochastic (`rowsum = 1.0000`), a homogeneous mean-field model
#    would be algebraically lesion-invariant unless rescaled by each subject's preserved binary degree
#    relative to controls — we apply that scaling explicitly below.
#
# ## Paper vs. Demo Scope
# | Aspect | Rocha et al. (2022) | This Demo |
# |---|---|---|
# | Structural connectomes | `con_mat.txt` (319-ROI) + `controls.zip` / `patients.zip` | **Exact same Zenodo 6459955 files** (paired `pat_3`/`pat_1` IDs) |
# | Timepoint coding | `pat3` = 3 mo (`t1`, n=54), `pat1` = 1 yr (`t2`, n=59) | Verified verbatim from `Source_Data/README.txt` |
# | Reference automaton | Fortran `DYN.f90` (31 $T$, 10 trials × 2000 steps) | Multi-trial NumPy port (4×800 template / 2×400 cohort) |
# | Validation benchmark | Published `Source_Data.zip` (`Fig2–Fig3`) | Overlaid directly against simulated $S_1, S_2$ curves |
# | Continuous TVB model | None (discrete automaton only) | **Degree-scaled `models.ReducedWongWang`** `nb.sweep` |

# %% [markdown]
# ## 1. Load 319-ROI Connectomes, Stroke Cohorts & Published `Source_Data`

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import rocha2022 as r22

data = r22.load_rocha2022_data(max_per_group=6, synthetic=False)
con_mat = np.asarray(data["con_mat"], dtype=np.float64)
ctrl_list = data["controls_t1"]
pat_3mo_list = data["patients_3mo"]
pat_12mo_list = data["patients_12mo"]
paired_ids = data["paired_patient_ids"]
print(
    f"Loaded rocha2022 (synthetic={data['is_synthetic']}): "
    f"template={con_mat.shape} | loaded SCs: ctrl_t1(con_3)={len(ctrl_list)}, "
    f"paired patients(pat_3 & pat_1)={len(paired_ids)} IDs={paired_ids}"
)

# %% [markdown]
# ## 2. Multi-Trial Greenberg–Hastings Criticality Sweep (`DYN.f90`)
#
# We evaluate the exact 31-threshold sweep on the 319-ROI template connectome (4 trials × 800 steps),
# then average across Control (`con_3`, `t1`) and **paired longitudinal** Stroke 3-month (`pat_3`, `t1`)
# vs. Stroke 1-year (`pat_1`, `t2`) connectomes, plotting our simulation side-by-side with `Source_Data.zip`.

# %%
gh_tpl = r22.run_gh_sweep(con_mat, r22.DYN_T_VALS, n_steps=800, burn_in=200, n_trials=4, seed=42)
t_sub = r22.DYN_T_VALS[::2]
ctrl_coh = r22.summarize_cohort_gh(ctrl_list, t_sub, n_steps=400, burn_in=120, n_trials=2, seed=42)
pat_3mo_coh = r22.summarize_cohort_gh(pat_3mo_list, t_sub, n_steps=400, burn_in=120, n_trials=2, seed=142)
pat_12mo_coh = r22.summarize_cohort_gh(pat_12mo_list, t_sub, n_steps=400, burn_in=120, n_trials=2, seed=242)

print(
    f"Template GH T_c = {gh_tpl['tc']:.4f} | max S1 = {gh_tpl['S1'].max():.1f} | "
    f"max S2 = {gh_tpl['S2'].max():.2f}"
)
print(
    f"Cohort T_c from argmax(S2_mean): Controls={ctrl_coh['tc_s2_mean']:.4f} | "
    f"Stroke 3mo(pat_3)={pat_3mo_coh['tc_s2_mean']:.4f} | "
    f"Stroke 1yr(pat_1)={pat_12mo_coh['tc_s2_mean']:.4f}"
)
print(
    f"Cohort per-subject mean T_c (T=0 boundary hits): "
    f"Controls={ctrl_coh['tc_vals'].mean():.4f} (n0={ctrl_coh['n_tc_zero']}, interior={ctrl_coh['tc_interior_mean']:.4f}) | "
    f"Stroke 3mo={pat_3mo_coh['tc_vals'].mean():.4f} (n0={pat_3mo_coh['n_tc_zero']}, interior={pat_3mo_coh['tc_interior_mean']:.4f}) | "
    f"Stroke 1yr={pat_12mo_coh['tc_vals'].mean():.4f} (n0={pat_12mo_coh['n_tc_zero']}, interior={pat_12mo_coh['tc_interior_mean']:.4f})"
)
print(
    f"Published Source_Data T_c: Controls={data['ref_t'][int(np.argmax(data['ref_ctrl_s2']))]:.4f} | "
    f"Stroke 3mo={data['ref_t'][int(np.argmax(data['ref_pat_3mo_s2']))]:.4f} | "
    f"Stroke 1yr={data['ref_t'][int(np.argmax(data['ref_pat_1yr_s2']))]:.4f}"
)

# Re-tag template sweep cleanly for plotting
gh_tpl_plot = {**gh_tpl, "t_vals": r22.DYN_T_VALS}
fig_gh = r22.plot_gh_criticality(
    gh_tpl_plot,
    {**ctrl_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, ctrl_coh["S2_mean"])},
    {**pat_3mo_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, pat_3mo_coh["S2_mean"])},
    {**pat_12mo_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, pat_12mo_coh["S2_mean"])},
    data,
)
plt.show()

# %% [markdown]
# ## 3. Continuous TVB Counterpart: Degree-Scaled `models.ReducedWongWang` `nb.sweep`
#
# Raw `controls.zip` / `patients.zip` matrices are **row-stochastic (`rowsum = 1.0000`)**.
# In a homogeneous `ReducedWongWang` network with linear coupling, the total recurrent input
# $\sum_j C_{kj} S_j$ collapses to $\langle S \rangle$ for every node regardless of lesion severity,
# making $\langle S \rangle(G)$ algebraically lesion-invariant!
# To reflect preserved structural drive in a **paired longitudinal patient** (`#060` when present,
# else first paired ID), we rescale each matrix by its relative mean binary degree vs. controls
# (`mean_deg / ctrl_mean_deg`) before running C++ **`nb.sweep`**, and symmetrize SC when computing
# undirected SC–FC Pearson `r`.

# %%
g_vals = np.linspace(0.0, 0.70, 15)
ctrl_ref_deg = float(np.mean([(m > 0.0).sum(axis=1).mean() for m in ctrl_list]))
pick_idx = paired_ids.index("060") if "060" in paired_ids else 0
pick_id = paired_ids[pick_idx]
ctrl_sc_scaled, ctrl_kratio = r22.scale_sc_by_preserved_degree(ctrl_list[0], ctrl_ref_deg)
p3_sc_scaled, p3_kratio = r22.scale_sc_by_preserved_degree(pat_3mo_list[pick_idx], ctrl_ref_deg)
p1_sc_scaled, p1_kratio = r22.scale_sc_by_preserved_degree(pat_12mo_list[pick_idx], ctrl_ref_deg)
print(
    f"Relative degree scaling (vs ctrl mean deg={ctrl_ref_deg:.2f}): "
    f"ctrl={ctrl_kratio:.3f} | pat #{pick_id} 3mo={p3_kratio:.3f} -> 1yr={p1_kratio:.3f}"
)


def run_rww_for_sc(sc_mat: np.ndarray) -> dict:
    """Build a stock ReducedWongWang network on sc_mat and sweep global coupling G."""
    rww = models.ReducedWongWang(
        w=np.array([0.9]),
        I_o=np.array([0.30]),
        J_N=np.array([0.2609]),
        tau_s=np.array([100.0]),
        gamma=np.array([0.641]),
    )
    sn = Subnetwork(
        name="ctx",
        model=rww,
        scheme=integrators.EulerStochastic(
            dt=2.0,
            noise=integrators.noise.Additive(nsig=np.array([1e-3]), noise_seed=42),
        ),
        nnodes=sc_mat.shape[0],
    )
    sn.projections = [
        intra(sn, "S", "S", weights=sc_mat, lengths=np.zeros_like(sc_mat), cv=1000.0, coupling=Linear(a=1.0)),
    ]
    nets = NetworkSet(subnets=[sn]).configure()
    ic_s = np.full((1, sc_mat.shape[0], 1), 0.12, dtype=np.float32)
    sw = nb.sweep(
        nets,
        simulation_length=35000.0,
        burn_in_ms=5000.0,
        monitor="tavg",
        monitor_period_ms=10.0,
        initial_states=[ic_s],
        seed=42,
        device="cpu",
        **{"ctx.intra.a": g_vals},
    )
    tr = np.asarray(sw.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)
    susc, mean_s, sc_fc = r22.compute_rww_susceptibility(tr, sc_mat)
    return {"susc": susc, "mean_s": mean_s, "sc_fc": sc_fc, "elapsed": float(sw.elapsed)}


rww_ctrl = run_rww_for_sc(ctrl_sc_scaled)
rww_pat_3mo = run_rww_for_sc(p3_sc_scaled)
rww_pat_12mo = run_rww_for_sc(p1_sc_scaled)
print(
    f"RWW nb.sweep elapsed: {rww_ctrl['elapsed'] + rww_pat_3mo['elapsed'] + rww_pat_12mo['elapsed']:.2f} s | "
    f"peak susc G: ctrl={g_vals[int(np.argmax(rww_ctrl['susc']))]:.2f}, "
    f"pat_3mo={g_vals[int(np.argmax(rww_pat_3mo['susc']))]:.2f}, "
    f"pat_1yr={g_vals[int(np.argmax(rww_pat_12mo['susc']))]:.2f}"
)

fig_rww = r22.plot_tvb_rww_comparison(g_vals, rww_ctrl, rww_pat_3mo, rww_pat_12mo, paired_id=pick_id)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - Timepoint verification against `Source_Data/README.txt` confirms **`pat_3` = 3 months (`t1`, `n=54`)**
#   and **`pat_1` = 1 year (`t2`, `n=59`)**; selecting **paired longitudinal patients** (from the 34 IDs
#   present at both timepoints) removes inter-subject lesion confounding.
# - The multi-trial Greenberg–Hastings automaton (`4 × 800` template, `2 × 400` cohort; adapted from `DYN.f90` with uniform
#   `{-1, 0, +1}` init and strict `input_sum > thr`) reproduces the sharp `S1` drop and `S2` susceptibility peak of
#   `Source_Data.zip`. Reporting `T_c` from **`argmax(S2_mean)`** captures the cohort peak shift from `3 mo` toward controls
#   by `1 yr` (exact values printed above), whereas naive per-subject mean `T_c` is pulled down by `T_c = 0.0` boundary hits on
#   disconnected stroke SCs (`n0` counts and interior-only means also printed above).
# - Raw Rocha et al. (2022) SCs are **row-stochastic (`rowsum = 1.0000`)**, which renders homogeneous
#   `ReducedWongWang` `<S>` algebraically lesion-invariant; rescaling by relative preserved binary degree
#   restores lesion-sensitive critical coupling shifts (`3 mo` requires higher `G` than `1 yr` and controls)
#   while symmetrized SC–FC correlations properly match undirected Pearson FC.
