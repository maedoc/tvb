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
# # Reproducing Berjaga-Buisan et al. (2026): Non-Equilibrium Thermodynamics of Consciousness
#
# **Citation**: Berjaga-Buisan, T., Monti, J. M., Cortada, M., Colombo, M. A., Geli, S. M.,
# Gaglioti, G., Sarasso, S., Kringelbach, M. L., Corbetta, M., Sanchez-Vives, M. V.,
# Massimini, M., Sanz Perl, Y., & Deco, G. (2026).
# *Thermodynamics of consciousness: Non-equilibrium brain dynamics track conscious states.*
# **Cell Reports**, 45(8), 117782.
# DOI: [10.1016/j.celrep.2026.117782](https://doi.org/10.1016/j.celrep.2026.117782) (**CC-BY 4.0**).
#
# **Open Code & Companion Data**:
# - Code repository: [`tomasberjagabuisan/Thermo-Consciousness`](https://github.com/tomasberjagabuisan/Thermo-Consciousness) (**MIT**).
# - Companion Zenodo dataset (`neuro_WakeSleep.zip`, `source_data.zip`, `dk62_labels_YEO7.csv`):
#   [10.5281/zenodo.24835553](https://doi.org/10.5281/zenodo.24835553) (**CC-BY 4.0**).
#
# ## Mathematical Formulation (Companion SupHopf Langevin vs. Published OU Analysis)
# > **Important paper-vs-companion-dataset distinction**: The published *Cell Reports* (2026) manuscript
# > (`STAR Methods Eqs. 1–5, 10–11`; Zenodo `20719663`) formulates a **multivariate Ornstein–Uhlenbeck (OU) process**
# > ($\dot{x} = -B x + \eta$) and **normalized integral FDT violation** $I(t, t') = C(t, t) - C(t, t') - T\chi(t, t')$
# > on mouse isoflurane LFP (`N = 8`), human anesthesia (`N = 15`: xenon/propofol/ketamine), and human DoC (`N = 17` non-anoxic, `N = 9` post-anoxic).
# > This demo uses the **companion Zenodo `24835553` DK-62 Wake vs. N3 sleep `SupHopf` release** (absent from the published XML)
# > and analyzes its linearized Hopf / Langevin dynamics and **differential** $V_{\mathrm{FDT}}(\tau)$ below.
#
# Near a stable focus ($a_i < 0$), TVB's stock `models.SupHopf` with diffusive coupling $C^{\mathrm{eff}}$
# yields a $2N \times 2N$ linear Langevin system $\dot{z} = J z + \sigma \xi(t)$ with stationary covariance
# $\Sigma$ solving the continuous Lyapunov equation $J \Sigma + \Sigma J^{\top} + Q = 0$ ($Q = 2D = \mathrm{diag}(\sigma^2)$)
# via `tvb.analyzers.control.lyapunov_lagged_fc`:
#
# $$Q_{\mathrm{flux}} = \frac{1}{2}(J\Sigma - \Sigma J^{\top}), \qquad
# \Phi = -\mathrm{Tr}\!\left(D^{-1} J Q_{\mathrm{flux}}\right) \ge 0, \qquad
# V_{\mathrm{FDT}}(\tau) = R(\tau) - \left(-\dot{C}(\tau) D^{-1}\right) = e^{J\tau} Q_{\mathrm{flux}} D^{-1}.$$
#
# When detailed balance holds (e.g., symmetrized $C_{\mathrm{eff}}$ with degenerate frequencies),
# $Q_{\mathrm{flux}} \to 0$, entropy production $\Phi \to 0$, and the fluctuation–dissipation theorem
# violation $V_{\mathrm{FDT}}(\tau) \to 0$.
#
# ## Paper vs. Demo Scope
# | Aspect | *Cell Reports* (2026) Published Paper | This Demo (Companion Zenodo `24835553`) |
# |---|---|---|
# | Cohort & states | Mouse LFP isoflurane (`N=8`), human anesthesia (`N=15`), human DoC (`N=17+9`); Zenodo `20719663` | Companion Zenodo `24835553` DK-62 Wake vs. N3 sleep (`n=15` paired; not in published XML) |
# | Model & FDT form | Multivariate OU ($\dot{x}=-Bx+\eta$, Eqs. 1–5) + normalized integral $I(t,t')$ (Eqs. 10–11) | Companion `SupHopf` fits + linearized differential $V_{\mathrm{FDT}}(\tau)$ via TVB `control.lyapunov_lagged_fc` + symmetrized null |
# | Perturbation FDT | Empirical / OU response framework | Matched-seed TVB `SupHopf` `nb.sweep` Green's function + `time_reversal_asymmetry` (5 seeds) |
# | Equilibrium check | Symmetric / equilibrium OU control | Stock TVB `models.Linear` (`gamma=0.15`) analytical check (vs. `gamma=0.02` in cohort OU EPR matching `a=-0.02`) |

# %% [markdown]
# ## 1. Load DK-62 Wake vs. N3 Sleep Effective Connectivity & Companion Metrics

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference

from paper_reproductions import berjaga_buisan2026 as bb26

data = bb26.load_berjaga_buisan2026_dataset()
print(f"Source: {data['source']}")
print(
    f"Subjects: {data['n_subjects']} | DK regions: {data['n_nodes']} | "
    f"Thermo-Consciousness zip entries: {data['gh_entries']}"
)
c_wake_mean = data["ceff_W"].mean(axis=0)
c_n3_mean = data["ceff_N3"].mean(axis=0)
fig_gec = bb26.plot_gec_decomposition(c_wake_mean, c_n3_mean)
plt.show()

# %% [markdown]
# ## 2. Exact Analytical Thermodynamics via `control.lyapunov_lagged_fc`
#
# We evaluate the steady-state entropy production rate $\Phi$, irreciprocity ratio,
# and FDT violation curve $V_{\mathrm{FDT}}(\tau)$ across all 15 Wake vs. N3 subjects,
# comparing against both a **symmetrized $C_{\mathrm{eff}}$ null** and published Zenodo `iV-FDT` metrics.
#
# **Important statistical & mechanistic note**: Heterogeneous intrinsic frequencies ($\omega_i \ne \omega_j$)
# break detailed balance *even when $C_{\mathrm{eff}}$ is symmetrized*. At `n = 15`, directed `C_eff` metrics
# (`epr_ou`, `epr_asym_excess`) trend `Wake > N3` but are **not statistically significant** (paired Wilcoxon
# `p > 0.25`). Likewise, published `I_var_skew_RMS` is `< 1%` of `I_var_tot_RMS` (`p = 0.639`, n.s.), so the
# published `I_var_tot_RMS` `Wake > N3` difference (`p = 0.0084`) is dominated (~99%) by symmetric
# `I_var_sym_RMS` rather than directed `C_eff` skew asymmetry.

# %%
thermo = bb26.analyze_cohort_thermo(data)
pub = data["global_metrics"]
d_epr, p_epr = bb26.summarize_paired_stats(thermo["W"]["epr"], thermo["N3"]["epr"])
d_epr_ou, p_epr_ou = bb26.summarize_paired_stats(thermo["W"]["epr_ou"], thermo["N3"]["epr_ou"])
d_exc, p_exc = bb26.summarize_paired_stats(thermo["W"]["epr_asym_excess"], thermo["N3"]["epr_asym_excess"])
d_iv_an, p_iv_an = bb26.summarize_paired_stats(thermo["W"]["iv_fdt"], thermo["N3"]["iv_fdt"])
d_iv, p_iv = bb26.summarize_paired_stats(pub["W"]["I_var_tot_RMS"], pub["N3"]["I_var_tot_RMS"])
d_skew, p_skew = bb26.summarize_paired_stats(pub["W"]["I_var_skew_RMS"], pub["N3"]["I_var_skew_RMS"])
d_sym, p_sym = bb26.summarize_paired_stats(pub["W"]["I_var_sym_RMS"], pub["N3"]["I_var_sym_RMS"])
d_asym, p_asym = bb26.summarize_paired_stats(thermo["W"]["ceff_asym"], thermo["N3"]["ceff_asym"])

print(f"Wake vs N3 C_eff asymmetry : W={thermo['W']['ceff_asym'].mean():.4f} | N3={thermo['N3']['ceff_asym'].mean():.4f} | p={p_asym:.4f}")
print(f"Wake vs N3 OU EPR (C_eff)  : W={thermo['W']['epr_ou'].mean():.4f} | N3={thermo['N3']['epr_ou'].mean():.4f} | diff={d_epr_ou:+.4f} | p={p_epr_ou:.4f} (n.s.)")
print(f"Wake vs N3 Hopf EPR (+ω)   : W={thermo['W']['epr'].mean():.4f} | N3={thermo['N3']['epr'].mean():.4f} | SymNull(W)={thermo['W']['epr_sym_null'].mean():.4f} | p={p_epr:.4f}")
print(f"Hopf excess (EPR−SymNull)  : W={thermo['W']['epr_asym_excess'].mean():.4f} | N3={thermo['N3']['epr_asym_excess'].mean():.4f} | diff={d_exc:+.4f} | p={p_exc:.4f} (n.s.)")
print(f"Wake vs N3 Analytical iV   : W={thermo['W']['iv_fdt'].mean():.4f} | N3={thermo['N3']['iv_fdt'].mean():.4f} | diff={d_iv_an:+.4f} | p={p_iv_an:.4f}")
print(f"Published I_var_tot_RMS    : W={pub['W']['I_var_tot_RMS'].mean():.4f} | N3={pub['N3']['I_var_tot_RMS'].mean():.4f} | diff={d_iv:+.4f} | p={p_iv:.4f}")
print(f"  -> I_var_skew_RMS (<1%)  : W={pub['W']['I_var_skew_RMS'].mean():.5f} | N3={pub['N3']['I_var_skew_RMS'].mean():.5f} | diff={d_skew:+.5f} | p={p_skew:.4f} (n.s.)")
print(f"  -> I_var_sym_RMS (~99%)  : W={pub['W']['I_var_sym_RMS'].mean():.4f} | N3={pub['N3']['I_var_sym_RMS'].mean():.4f} | diff={d_sym:+.4f} | p={p_sym:.4f}")

# Cross-check with TVB Linear (Ornstein-Uhlenbeck) model Jacobian (no rotational frequency terms).
# Note: gamma=0.15 matches the standalone models.Linear check below (whereas analyze_cohort_thermo
# uses gamma=0.02 to match SupHopf damping a=-0.02).
n_nodes = int(data["n_nodes"])
jac_ou_w = bb26.build_ou_jacobian(c_wake_mean, gamma=0.15)
jac_ou_sym = bb26.build_ou_jacobian(0.5 * (c_wake_mean + c_wake_mean.T), gamma=0.15)
sig_ou = np.full(n_nodes, 0.05, dtype=np.float64)
ou_w = bb26.compute_langevin_thermo(jac_ou_w, sig_ou, (0.0, 1.0, 2.0, 4.0))
ou_sym = bb26.compute_langevin_thermo(jac_ou_sym, sig_ou, (0.0, 1.0, 2.0, 4.0))
print(f"TVB Linear OU check        : Wake EPR={ou_w['epr']:.6f} | SymNull EPR={ou_sym['epr']:.2e} (exact detailed balance!)")

fig_th = bb26.plot_wake_vs_n3_thermodynamics(thermo, pub, p_ou=p_epr_ou)
plt.show()

# %% [markdown]
# ## 3. TVB `SupHopf` Time-Domain Verification & Virtual Perturbation FDT
#
# We explicitly configure TVB's stock `models.SupHopf` in **seconds** (`a = -0.02`, `omega = 2π f_diff`,
# diffusive `Difference(a=1.0)` coupling) for group-mean **Wake**, **N3 Sleep**, and **Symmetrized Null**
# connectomes. Using matched random seeds inside C++ `nb.sweep`, we measure both:
# 1. Spontaneous arrow-of-time via `tvb.analyzers.control.time_reversal_asymmetry`.
# 2. The linear-response Green's function $R_{ii}(\tau) = (x^{\mathrm{pert}}_i(\tau) - x^{\mathrm{base}}_i(\tau)) / \varepsilon$.

# %%
def build_suphopf_net(c_eff: np.ndarray, freq_hz: np.ndarray, sigma: float = 0.05, seed: int = 42) -> NetworkSet:
    """Build a DK-62 TVB SupHopf mosaic in seconds from companion Zenodo 24835553 (Wake/N3; distinct from Cell Reports 2026 OU analysis)."""
    n_reg = c_eff.shape[0]
    w_mat = np.array(c_eff, dtype=np.float64)
    np.fill_diagonal(w_mat, 0.0)
    nsig = np.full((2, n_reg), 0.5 * (sigma ** 2), dtype=np.float64)
    model = models.SupHopf(
        a=np.full(n_reg, -0.02, dtype=np.float64),
        omega=2.0 * np.pi * freq_hz,
        variables_of_interest=("x", "y"),
    )
    ctx = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=0.05,
            noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed),
        ),
        nnodes=n_reg,
        monitors=[monitors.TemporalAverage(period=0.5)],
    )
    ctx.projections = [
        intra(ctx, "x", "x", weights=w_mat, lengths=np.zeros_like(w_mat), cv=1000.0, coupling=Difference(a=1.0)),
        intra(ctx, "y", "y", weights=w_mat, lengths=np.zeros_like(w_mat), cv=1000.0, coupling=Difference(a=1.0)),
    ]
    return NetworkSet(subnets=[ctx]).configure()


# Choose highest-strength hub region for the virtual pulse perturbation
stim_idx = int(np.argmax(c_wake_mean.sum(axis=1)))
eps = 0.05
f_wake_mean = data["freq_W"].mean(axis=0)
f_n3_mean = data["freq_N3"].mean(axis=0)
c_sym_null = 0.5 * (c_wake_mean + c_wake_mean.T)

cond_specs = [
    ("Wake", c_wake_mean, f_wake_mean),
    ("N3 Sleep", c_n3_mean, f_n3_mean),
    ("Sym. C_eff (het. ω)", c_sym_null, f_wake_mean),
]

ic_base = np.zeros((2, n_nodes, 1), dtype=np.float32)
ic_pert = ic_base.copy()
ic_pert[0, stim_idx, 0] = eps

seeds_spont = [42, 43, 44, 45, 46]
spont_traces = []
resp_curves = {}
fdt_eq_wake = None
for lbl, c_mat, f_vec in cond_specs:
    net = build_suphopf_net(c_mat, f_vec, sigma=0.05, seed=42)
    sw_spont = nb.sweep(
        net,
        simulation_length=320.0,
        burn_in_ms=20.0,
        monitor_period_ms=0.5,
        initial_states=[ic_base],
        seeds=seeds_spont,
        device="cpu",
    )
    sp_arr = np.asarray(sw_spont.tavg["ctx"][:, :, 0, :, 0], dtype=np.float64)  # (n_seeds, T, N)
    spont_traces.append(sp_arr)

    sw_b = nb.sweep(
        net,
        simulation_length=25.0,
        burn_in_ms=0.0,
        monitor_period_ms=0.05,
        initial_states=[ic_base],
        seeds=[42],
        device="cpu",
    )
    sw_p = nb.sweep(
        net,
        simulation_length=25.0,
        burn_in_ms=0.0,
        monitor_period_ms=0.05,
        initial_states=[ic_pert],
        seeds=[42],
        device="cpu",
    )
    tb_post = np.asarray(sw_b.tavg["ctx"][0, :, 0, :, 0], dtype=np.float64)
    tp_post = np.asarray(sw_p.tavg["ctx"][0, :, 0, :, 0], dtype=np.float64)
    # TemporalAverage(period=0.05) emits its first sample at t=0.05 s; prepend exact tau=0 initial state
    tb = np.vstack([ic_base[0, :, 0][None, :], tb_post])
    tp = np.vstack([ic_pert[0, :, 0][None, :], tp_post])
    t_resp = np.concatenate([[0.0], np.asarray(sw_p.times, dtype=np.float64)])
    r_self, fdt_eq = bb26.compute_simulated_fdt_response(
        tb, tp, eps=eps, stim_idx=stim_idx, sigma=0.05,
        dt_s=0.05, spont_trace=sp_arr, spont_dt_s=0.5, t_resp=t_resp,
    )
    resp_curves[lbl] = r_self
    if lbl == "Wake":
        fdt_eq_wake = fdt_eq

# Verify stock models.Linear also runs cleanly with exact zero-frequency equilibrium dynamics
lin_model = models.Linear(gamma=np.array([-0.15]))
print(f"Stock TVB Linear model check: state_variables={lin_model.state_variables}, gamma={lin_model.gamma}")

tra_stats = bb26.analyze_simulated_trajectories(
    np.stack(spont_traces, axis=0),
    [s[0] for s in cond_specs],
    lag=2,
)
for lbl, st in tra_stats.items():
    print(f"{lbl:20s} | TRA (5-seed)={st['tra']:.6f}±{st['tra_sem']:.6f} | std(x)={st['std']:.4f}")

fig_pert = bb26.plot_perturbation_and_tra(t_resp, resp_curves, tra_stats, fdt_eq_curve=fdt_eq_wake)
plt.show()
