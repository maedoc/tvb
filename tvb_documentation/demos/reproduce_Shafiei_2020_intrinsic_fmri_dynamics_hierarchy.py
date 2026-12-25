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
# # Reproducing Shafiei et al. (2020): Topographic Gradients of Intrinsic fMRI Dynamics
#
# **Citation**: Shafiei, G., Markello, R. D., Vos de Wael, R., Bernhardt, B. C., Fulcher, B. D., & Mišić, B. (2020).
# *Topographic gradients of intrinsic dynamics across neocortex*.
# **eLife**, 9, e62116.
# DOI: [10.7554/eLife.62116](https://doi.org/10.7554/eLife.62116) | License: **CC-BY 4.0**.
#
# ## Empirical Findings & TVB Modeling Hypothesis
# Extracting 6,441 `hctsa` time-series features from HCP resting-state BOLD across 400 Schaefer parcels reveals two distinct spatial gradients (Shafiei et al., 2020, Figs. 3–4): **PC1 (~63.6% variance)** is a **ventromedial–dorsolateral autocorrelation gradient** linked to gene expression PC1 ($r_s = 0.57$, $p_{\mathrm{spin}} = 0.03$) and *not* significantly correlated with cortical myelination under spin tests, whereas **PC2 (~11.4% variance)** is the **unimodal-to-transmodal dynamic-range gradient** linked to `T1w/T2w` myelination ($r_s = -0.57$, $p_{\mathrm{spin}} = 0.0001$), functional gradient 1 ($r_s = 0.77$), and cortical thickness ($r_s = 0.43$).
#
# We test how much of this intrinsic-timescale gradient arises from **connectome topology alone** versus **myelin-graded local recurrent coupling** using:
# 1. **Analytical linearized leaky network** via `tvb.analyzers.control.lyapunov_lagged_fc`:
#    $$J = -\operatorname{diag}(\alpha_0 + \beta\,z_{\mathrm{myelin}}) + G W, \qquad J C_0 + C_0 J^\top + I = 0, \qquad C(\tau) = e^{\tau J} C_0.$$
# 2. **Biophysical `ReducedWongWang` simulation** on Schaefer-400 using `tvb.simulator.backend.cpp.notebook.sweep` (`nb.sweep`) comparing homogeneous ($w_i = 0.60$) vs. myelin-graded ($w_i = 0.60 - 0.12\,z_{\mathrm{myelin}, i}$) local recurrence, followed by `tvb.analyzers.fmri_balloon.apply_balloon_windkessel` (`TR = 720 ms`).
#
# ## Paper vs. Demo Scope
# | Aspect | Shafiei et al. (2020) | This Demo |
# |---|---|---|
# | Parcellation & empirical data | HCP Schaefer-400 SC, FC, dist, myelin, TSN, 6,441 `hctsa` features | **Exact live Schaefer-400 bundle** from `gshafiei/shafiei_hctsa_manuscript` |
# | Feature decomposition | PCA of 6,441 `hctsa` features (PC1/PC2) + spin nulls | Exact SVD PCA + Yeo/Schaefer 8-system grouping + `TSN` vs `SC`/`FC` |
# | Generative TVB model | Empirical analysis & statistical mapping | Analytical `lyapunov_lagged_fc` + 400-node `ReducedWongWang` `nb.sweep` + Balloon-Windkessel |

# %% [markdown]
# ## 1. Empirical Schaefer-400 `hctsa` Gradients & TSN (Figs. 1–4)
#
# We load the complete matched Schaefer-400 empirical dataset (SC, FC, distance, myelin, TSN, 6,441 `hctsa` features, and 17-network order info) and run SVD PCA on the z-scored feature matrix.

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from tvb.analyzers import control, fcd, fmri_balloon
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear as MosaicLinear
from paper_reproductions import shafiei2020

data = shafiei2020.load_shafiei2020_dataset()
sc = data["sc"]
fc = data["fc"]
dist = data["dist"]
myelin = data["myel"]
tsn = data["tsn"]
systems = data["systems"]
n_nodes = sc.shape[0]
iu = np.triu_indices(n_nodes, k=1)

pca = shafiei2020.compute_feature_pca(data["feat"], myelin)
sc_str = sc.sum(axis=1)
fc_str = fc.sum(axis=1)

print(
    f"Synthetic fallback: {data['is_synthetic']} | SC: {sc.shape} | feat: {data['feat'].shape}"
)
print(
    f"PC1 VE={pca['var_exp'][0]*100:.1f}% | PC2 VE={pca['var_exp'][1]*100:.1f}% | "
    f"r(PC1, myelin)={pearsonr(pca['pc1'], myelin).statistic:+.3f} (r_s={spearmanr(pca['pc1'], myelin).statistic:+.3f}, n.s. under spin) | "
    f"r_s(PC2, myelin)={spearmanr(pca['pc2'], myelin).statistic:+.3f} | "
    f"r(PC1, FC_str)={pearsonr(pca['pc1'], fc_str).statistic:+.3f} | "
    f"r(PC1, SC_str)={pearsonr(pca['pc1'], sc_str).statistic:+.3f}"
)
mz_raw = (myelin - myelin.mean()) / max(float(myelin.std()), 1e-12)
keep_m = mz_raw >= -2.5
print(
    f"Empirical r(log1p SC, FC)={pearsonr(np.log1p(sc[iu]), fc[iu]).statistic:+.3f} | "
    f"r(PC1, myelin) excl. {int((~keep_m).sum())} low-myelin outliers={pearsonr(pca['pc1'][keep_m], myelin[keep_m]).statistic:+.3f}"
)

fig_1 = shafiei2020.plot_fig1_empirical_gradients(pca, myelin, sc_str, fc_str, systems)
plt.show()
fig_2 = shafiei2020.plot_fig2_tsn_vs_sc_fc(sc, fc, tsn)
plt.show()

# %% [markdown]
# ## 2. Analytical Linearized Baseline (`control.lyapunov_lagged_fc`)
#
# Before launching stochastic neural-mass simulations, we evaluate the exact stationary FC and lag-1 autocorrelation (`τ = 0.72 s`, matching HCP TR) under homogeneous ($\beta = 0$) vs. myelin-graded ($\beta = 0.20$) local decay rates on the spectral-normalized Schaefer-400 connectome. We winsorize `mz` to `[-2.5, 2.5]` to guard against 7–8 extreme low-myelin dropout parcels (`T1w/T2w` down to `0.51`).

# %%
sc_spec = sc / max(float(np.linalg.norm(sc, 2)), 1e-12)
mz = np.clip(mz_raw, -2.5, 2.5)

def _eval_analytical(beta: float, g_val: float = 0.38):
    alpha_vec = np.clip(1.0 + beta * mz, 0.45, 2.0)
    j_mat = -np.diag(alpha_vec) + g_val * sc_spec
    cov, lag1 = control.lyapunov_lagged_fc(j_mat, np.eye(n_nodes), tau=0.72)
    ac1 = np.diag(lag1) / np.maximum(np.diag(cov), 1e-12)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    fc_ana = cov / np.outer(sd, sd)
    r_fc = float(pearsonr(fc_ana[iu], fc[iu]).statistic)
    return ac1, r_fc

ana_homo_ac1, r_fc_ana_homo = _eval_analytical(beta=0.0)
ana_grad_ac1, r_fc_ana_grad = _eval_analytical(beta=0.20)
print(
    f"Analytical Homo (β=0.00): r_FC={r_fc_ana_homo:+.3f} | "
    f"AC1=[{ana_homo_ac1.min():.2f}, {ana_homo_ac1.max():.2f}] | "
    f"r(AC1, myelin)={pearsonr(ana_homo_ac1, myelin).statistic:+.3f}"
)
print(
    f"Analytical Graded (β=0.20): r_FC={r_fc_ana_grad:+.3f} | "
    f"AC1=[{ana_grad_ac1.min():.2f}, {ana_grad_ac1.max():.2f}] | "
    f"r(AC1, myelin)={pearsonr(ana_grad_ac1, myelin).statistic:+.3f}"
)

# %% [markdown]
# ## 3. Biophysical 400-Node `ReducedWongWang` `nb.sweep` & Balloon-Windkessel BOLD
#
# We use a smooth subcritical working point (`nsig = 1e-4` at `dt = 5.0 ms`, `std/step ≈ 0.032` — avoiding both the discontinuous `nsig = 1e-5` bistable jump and boundary clamping on `S ∈ [0, 1]`) and sweep a refined global-coupling grid $G \in \{0.80, 0.90, 1.00, 1.05, 1.10, 1.15\}$ comparing homogeneous ($w_i = 0.60$) vs. myelin-graded ($w_i = 0.60 - 0.12\,z_{\mathrm{myelin}, i}$) local recurrence, selecting each arm's own optimal non-saturated coupling (`best_homo_idx`, `best_grad_idx`). Both neural `S` and `fmri_balloon.apply_balloon_windkessel(..., preset="tvb_legacy_bw")` `BOLD` autocorrelations are evaluated at the **matched lag `τ ≈ 0.72 s`** (lag 7 at `Δt = 0.10 s` for `S`, lag 1 at `TR = 0.72 s` for `BOLD`).

# %%
g_vals = np.array([0.80, 0.90, 1.00, 1.05, 1.10, 1.15])

def _sweep_rww(beta: float, seed: int = 42):
    w_vec = np.clip(0.60 - beta * mz, 0.35, 0.85)
    rww = models.ReducedWongWang(
        w=w_vec,
        J_N=np.array([0.2609]),
        I_o=np.array([0.30]),
        tau_s=np.array([100.0]),
        gamma=np.array([0.641]),
        variables_of_interest=("S",),
    )
    sn = Subnetwork(
        name="ctx",
        model=rww,
        scheme=integrators.EulerStochastic(
            dt=5.0,
            noise=integrators.noise.Additive(nsig=np.array([1e-4]), noise_seed=seed),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=100.0)],
    )
    sn.projections = [
        intra(
            sn, "S", "S",
            weights=sc_spec,
            lengths=np.zeros_like(sc_spec),
            cv=1000.0,
            coupling=MosaicLinear(a=0.15),
        )
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    sw = nb.sweep(
        ns,
        nstep=36000,
        monitor="tavg",
        monitor_period=20,
        burn_in_steps=4000,
        seed=seed,
        retain_traces=True,
        device="cpu",
        **{"ctx.intra.a": g_vals},
    )
    r_fcs = np.zeros(len(g_vals), dtype=np.float64)
    ac_list = []
    sat_fracs = np.zeros(len(g_vals), dtype=np.float64)
    for k in range(len(g_vals)):
        s_ts = np.asarray(sw.tavg["ctx"][k, :, 0, :, 0], dtype=np.float64)
        ac_k = shafiei2020.compute_lag_ac(s_ts, lag=7)
        ac_list.append(ac_k)
        sat_fracs[k] = float(np.mean(ac_k > 0.95))
        fc_s = fcd.compute_fc(s_ts)
        r_fcs[k] = float(pearsonr(fc_s[iu], fc[iu]).statistic)
    # Dynamically select the highest r(FC_sim, FC_emp) coupling among non-saturated regimes
    non_sat = np.flatnonzero(sat_fracs < 0.25)
    candidates = non_sat if non_sat.size > 0 else np.arange(len(g_vals))
    best_idx = int(candidates[np.argmax(r_fcs[candidates])])
    s_ref = np.asarray(sw.tavg["ctx"][best_idx, :, 0, :, 0], dtype=np.float64)
    return ac_list, r_fcs, s_ref, best_idx

ac_homo_list, r_fc_homo, s_homo_ref, best_homo_idx = _sweep_rww(beta=0.0, seed=42)
ac_grad_list, r_fc_grad, s_grad_ref, best_grad_idx = _sweep_rww(beta=0.12, seed=42)

# Pass synaptic gating S through Balloon-Windkessel HRF (tvb_legacy_bw preset) at HCP TR = 720 ms
_, bold_grad = fmri_balloon.apply_balloon_windkessel(
    s_grad_ref, dt_ms=100.0, tr_ms=720.0, preset="tvb_legacy_bw", resample=True
)
ac1_bold_grad = shafiei2020.compute_lag_ac(np.asarray(bold_grad[20:], dtype=np.float64), lag=1)

print(
    f"RWW Homo (best G={g_vals[best_homo_idx]:.2f}): S_mean={s_homo_ref.mean():.3f} | "
    f"r_FC={r_fc_homo[best_homo_idx]:+.3f} | "
    f"r(AC_0.7s, -myelin)={pearsonr(ac_homo_list[best_homo_idx], -myelin).statistic:+.3f}"
)
print(
    f"RWW Graded (best G={g_vals[best_grad_idx]:.2f}): S_mean={s_grad_ref.mean():.3f} | "
    f"r_FC={r_fc_grad[best_grad_idx]:+.3f} | "
    f"r(AC_S_0.7s, -myelin)={pearsonr(ac_grad_list[best_grad_idx], -myelin).statistic:+.3f} | "
    f"r(AC_BOLD_0.72s, -myelin)={pearsonr(ac1_bold_grad, -myelin).statistic:+.3f} | "
    f"BOLD AC1=[{ac1_bold_grad.min():.2f}, {ac1_bold_grad.max():.2f}]"
)

fig_3 = shafiei2020.plot_fig3_tvb_vs_empirical(
    myelin, pca["pc1"],
    ana_homo_ac1, ana_grad_ac1,
    ac_homo_list[best_homo_idx], ac_grad_list[best_grad_idx],
    g_vals, r_fc_grad, r_fc_ana_grad,
    rww_grad_bold_ac1=ac1_bold_grad,
    selected_g=float(g_vals[best_grad_idx]),
    selected_g_homo=float(g_vals[best_homo_idx]),
)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **PC1 vs. PC2 distinction**: In Shafiei et al. (2020), PC1 (`63.6%`) tracks the ventromedial–dorsolateral autocorrelation axis (correlated with gene expression PC1; raw `r = -0.375` vs. myelin drops to `-0.287` excluding 8 low-myelin dropout parcels and is n.s. under spatial spin nulls), whereas **PC2 (`11.4%`)** captures the unimodal–transmodal dynamic-range axis strongly tied to `T1w/T2w` myelin (`r_s = -0.567`, matching published `-0.57`).
# - **BOLD-level washout in short subcritical RWW**: While the analytical myelin-graded linear model recovers a strong lag-1 autocorrelation gradient (`r(AC1, +myelin) = -0.974`, i.e., `r(AC1, -myelin) = +0.974` in Panel d; `r_FC = +0.211`; homogeneous `r_FC = +0.242` vs. empirical `+0.237`), Balloon-Windkessel hemodynamic filtering combined with the short subcritical `ReducedWongWang` run washes out the myelin-graded autocorrelation difference at the BOLD level (`r(AC_BOLD_0.72s, -myelin) = -0.005`) and lowers `r_FC` to `+0.107` (homogeneous `+0.111`).
