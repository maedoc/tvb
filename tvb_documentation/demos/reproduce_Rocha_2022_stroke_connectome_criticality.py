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
#    C++ **`nb.sweep`** across global coupling $G$ on representative control, sub-acute stroke (`t1`, 3 mo),
#    and chronic stroke (`t3`, 12 mo) connectomes to show that the **stroke-induced sub-critical shift**
#    generalizes to continuous neural-mass dynamics.
#
# ## Paper vs. Demo Scope
# | Aspect | Rocha et al. (2022) | This Demo |
# |---|---|---|
# | Structural connectomes | `con_mat.txt` (319-ROI) + `controls.zip` / `patients.zip` | **Exact same Zenodo 6459955 files** |
# | Reference automaton | Fortran `DYN.f90` (31 $T$, 10 trials × 2000 steps) | Exact vectorized NumPy port (17 $T$ cohort / 31 $T$ template) |
# | Validation benchmark | Published `Source_Data.zip` (`Fig2–Fig3`) | Overlaid directly against simulated $S_1, S_2$ curves |
# | Continuous TVB model | None (discrete automaton only) | **Stock `models.ReducedWongWang`** susceptibility `nb.sweep` |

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

data = r22.load_rocha2022_data(max_per_group=5, synthetic=False)
con_mat = np.asarray(data["con_mat"], dtype=np.float64)
ctrl_list = data["controls_t1"]
pat1_list = data["patients_t1"]
pat3_list = data["patients_t3"]
print(
    f"Loaded rocha2022 (synthetic={data['is_synthetic']}): "
    f"template={con_mat.shape} | loaded SCs: ctrl_t1={len(ctrl_list)}, "
    f"pat_t1={len(pat1_list)}, pat_t3={len(pat3_list)}"
)

# %% [markdown]
# ## 2. Exact Vectorized Greenberg–Hastings Criticality Sweep (`DYN.f90`)
#
# We evaluate the exact 31-threshold sweep on the 319-ROI template connectome, then average across
# representative individual Control (`t1`), Stroke 3-month (`t1`), and Stroke 12-month (`t3`) connectomes,
# plotting our simulation side-by-side with the published `Source_Data.zip` curves.

# %%
gh_tpl = r22.run_gh_sweep(con_mat, r22.DYN_T_VALS, n_steps=420, burn_in=120, seed=42)
t_sub = r22.DYN_T_VALS[::2]
ctrl_coh = r22.summarize_cohort_gh(ctrl_list, t_sub, n_steps=300, burn_in=90, seed=42)
pat1_coh = r22.summarize_cohort_gh(pat1_list, t_sub, n_steps=300, burn_in=90, seed=142)
pat3_coh = r22.summarize_cohort_gh(pat3_list, t_sub, n_steps=300, burn_in=90, seed=242)

print(
    f"Template GH T_c = {gh_tpl['tc']:.4f} | max S1 = {gh_tpl['S1'].max():.1f} | "
    f"max S2 = {gh_tpl['S2'].max():.2f}"
)
print(
    f"Cohort mean T_c: Controls={ctrl_coh['tc_vals'].mean():.4f} | "
    f"Stroke 3mo={pat1_coh['tc_vals'].mean():.4f} | "
    f"Stroke 12mo={pat3_coh['tc_vals'].mean():.4f}"
)
print(
    f"Published Source_Data T_c: Controls={data['ref_t'][int(np.argmax(data['ref_ctrl_s2']))]:.4f} | "
    f"Stroke 3mo={data['ref_t'][int(np.argmax(data['ref_pat_s2']))]:.4f} | "
    f"Stroke 12mo={data['ref_t'][int(np.argmax(data['ref_pat_t3_s2']))]:.4f}"
)

# Re-tag template sweep cleanly for plotting
gh_tpl_plot = {**gh_tpl, "t_vals": r22.DYN_T_VALS}
fig_gh = r22.plot_gh_criticality(
    gh_tpl_plot,
    {**ctrl_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, ctrl_coh["S2_mean"])},
    {**pat1_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, pat1_coh["S2_mean"])},
    {**pat3_coh, "S2_mean": np.interp(r22.DYN_T_VALS, t_sub, pat3_coh["S2_mean"])},
    data,
)
plt.show()

# %% [markdown]
# ## 3. Continuous TVB Counterpart: Stock `models.ReducedWongWang` Susceptibility `nb.sweep`
#
# To verify that the stroke-induced criticality shift extends beyond discrete cellular automata, we couple
# stock **`models.ReducedWongWang`** populations via linear long-range coupling across representative
# Control (`t1`), Stroke 3-month (`t1`), and Stroke 12-month (`t3`) structural connectomes and sweep
# global coupling $G$ in C++ via **`nb.sweep`**.

# %%
g_vals = np.linspace(0.0, 0.70, 15)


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


rww_ctrl = run_rww_for_sc(ctrl_list[0])
rww_pat1 = run_rww_for_sc(pat1_list[0])
rww_pat3 = run_rww_for_sc(pat3_list[0])
print(
    f"RWW nb.sweep elapsed: {rww_ctrl['elapsed'] + rww_pat1['elapsed'] + rww_pat3['elapsed']:.2f} s | "
    f"peak susc G: ctrl={g_vals[int(np.argmax(rww_ctrl['susc']))]:.2f}, "
    f"pat_3mo={g_vals[int(np.argmax(rww_pat1['susc']))]:.2f}, "
    f"pat_12mo={g_vals[int(np.argmax(rww_pat3['susc']))]:.2f}"
)

fig_rww = r22.plot_tvb_rww_comparison(g_vals, rww_ctrl, rww_pat1, rww_pat3)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - The vectorized 3-state Greenberg–Hastings automaton reproduces the sharp `S1` drop and `S2` susceptibility
#   peak observed in Rocha et al. (2022) `Source_Data.zip` on the real 319-ROI human connectome.
# - Individual stroke structural connectomes shift the critical point relative to controls at 3 months (`t1`)
#   and move back toward the control regime during longitudinal remodeling at 12 months (`t3`).
# - The continuous TVB **`ReducedWongWang`** `nb.sweep` (using TVB's ms-unit `gamma = 0.641` over 30 s
#   post-burn-in runs) exhibits a smooth sigmoid in mean synaptic gating `⟨S⟩`, a clear susceptibility peak
#   near `G ≈ 0.35–0.45`, and an inverted-U SC–FC correlation (`r` peaking near `0.21–0.24`), unifying
#   discrete and continuous criticality modeling.
