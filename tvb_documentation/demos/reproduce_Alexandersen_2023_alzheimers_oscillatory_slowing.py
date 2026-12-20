# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Alexandersen et al. (2023) — Oscillatory Slowing & Hyperactivity in Alzheimer's Disease
#
# **Citation**:
# > Alexandersen, C. G., de Haan, W., Bick, C., & Goriely, A. (2023).
# > *A multi-scale model explains oscillatory slowing and neuronal hyperactivity in Alzheimer's disease.*
# > **Journal of the Royal Society Interface**, 20(198), 20220607.
# > DOI: [10.1098/rsif.2022.0607](https://doi.org/10.1098/rsif.2022.0607) |
# > Code & Data: [`gretarsson/alzheimers`](https://github.com/gretarsson/alzheimers) (CC-BY 4.0).
#
# ## Scientific Overview
# Using the real **Budapest 83-node structural connectome** coupled to a heterodimer spreading model of toxic amyloid-$\beta$ ($\tilde{u}$) and tau ($\tilde{v}$), Alexandersen et al. (2023) explain two seemingly paradoxical macroscopic EEG/MEG biomarkers of Alzheimer's disease:
# 1. **Early-stage neuronal hyperactivity** (rising alpha power), driven by $A\beta$-mediated elevation of excitatory strength $a(t)$.
# 2. **Late-stage hypoactivity and oscillatory slowing** (collapsing power and peak frequency drop), driven by tau-mediated suppression of $a(t)$ and progressive loss of inhibitory balance $b(t)$.
#
# ### Key Equations (`AlexandersenHopfExpr`, `default_compensated_f32=True`)
# $$\dot{x}_k = d\,x_k - \omega_{\mathrm{eff},k} \frac{a_k}{b_k} y_k - x_k\!\left(\frac{x_k^2}{a_k^2} + \frac{y_k^2}{b_k^2}\right) + h\tanh(c_{\mathrm{aff},k})$$
# $$\dot{y}_k = d\,y_k + \omega_{\mathrm{eff},k} \frac{b_k}{a_k} x_k - y_k\!\left(\frac{x_k^2}{a_k^2} + \frac{y_k^2}{b_k^2}\right)$$
# where we explicitly apply the phenomenological inhibitory-damage frequency slowing proxy $\omega_{\mathrm{eff},k} = \omega_{\mathrm{base},k}\,(0.86 + 0.14\,b_k)$ (because at small delay `cv=8 mm/ms` the unscaled asymmetric Hopf normal form alone barely shifts peak frequency; see table below).
#
# ### Paper vs. Demo Comparison Table
# | Aspect | Alexandersen et al. (2023) | This TVB Demo |
# |---|---|---|
# | Connectome & lobes | Budapest 83-node SC, fiber lengths (mm), 7 lobes | Exact same files cached from `gretarsson/alzheimers/data/` (native mm, `cv=8.0 mm/ms = 8 m/s`) |
# | Spreading ODE | Heterodimer $A\beta+\tau$ + edge axonopathy | Exact heterodimer $A\beta+\tau$ ODE (`solve_ivp` RK45, bilateral EC & Mattson I seeds) |
# | Neural mass engine | `jitcdde` Hopf normal form (10 trials × 11 s) | Custom C++ `ExprVm` `AlexandersenHopfExpr` (`4` trials × `10 s` post-burn, `1 s` burn-in, explicit $\omega_{\mathrm{eff}}(b_k)$ slowing) |
# | Spectral metric | Alpha band peak frequency & power | Welch `8–12 Hz` band with 3-point parabolic peak interpolation (`mean ± SD`) |
# | Bifurcation check | Local Hopf E/I stability | `tvb.simulator.bifurcation.continue_equilibria` on `models.SupHopf` across `a ∈ [-0.5, 0.5]` |

# %%
import matplotlib.pyplot as plt
from paper_reproductions import alexandersen2023 as a23

data = a23.load_budapest_connectome()
print(
    f"Loaded Budapest connectome: N={data['n_regions']} regions | "
    f"max W={data['weights'].max():.2f} | length range=[{data['lengths'][data['lengths']>0].min():.1f}, {data['lengths'].max():.1f}] mm"
)
err = a23.verify_exprvm_parity()
print(f"AlexandersenHopfExpr C++ ExprVm vs NumPy parity: max|Δ| = {err:.2e}")
bif = a23.compute_hopf_bifurcation_diagram()
print(
    f"SupHopf equilibrium continuation: {bif['n_eq']} pts, "
    f"stable={(bif['stable']).sum()}/{bif['n_eq']}, "
    f"n_unstable={bif['n_unstable'].tolist()}"
)

# %% [markdown]
# ## 1. Heterodimer $A\beta$ & Tau Spreading Across the Budapest Connectome
#
# Toxic tau is seeded bilaterally in the entorhinal cortex (nodes `26, 67`) and toxic $A\beta$ in the 12 Mattson Stage I cortical regions. We integrate the heterodimer spreading and damage ODE over $t_{\mathrm{spread}} \in [0, 35]$.

# %%
spread = a23.simulate_heterodimer_spreading(data, n_stamps=11)
print(
    f"t_spread=[0, 35] | toxic Aβ mean: {spread['up'][0].mean():.3f} -> {spread['up'][-1].mean():.3f} | "
    f"toxic τ mean: {spread['vp'][0].mean():.3f} -> {spread['vp'][-1].mean():.3f}"
)
print(
    f"E semiaxis a(t): start={spread['a'][0].mean():.3f}, peak={spread['a'].mean(axis=1).max():.3f}, end={spread['a'][-1].mean():.3f} | "
    f"I semiaxis b(t): start={spread['b'][0].mean():.3f}, end={spread['b'][-1].mean():.3f}"
)

# %% [markdown]
# ## 2. Multi-Scale Neural Progression (`ExprVm` + Welch Spectral Slowing & Power)
#
# At each of the 11 disease progression timestamps, we configure `AlexandersenHopfExpr` with the evolved $(a_k, b_k)$, explicit inhibitory-damage slowing $\omega_{\mathrm{eff}}(b_k)$, and tau-weakened connectome weights, run `4` trials × `11 s` (`1 s` burn-in, `10 s` analysis) in TVB `mosaic` via `backend.sweep(..., device="auto")` with `cv = 8.0 mm/ms`, and extract lobe-averaged `8–12 Hz` parabolic-interpolated peak frequency and absolute power.

# %%
prog = a23.simulate_neural_progression(data, spread, n_trials=4)
print(
    f"Backend={prog['backend']} (device={prog['device_used']}, {prog['n_trials']} trials/stage) | "
    f"Mean peak freq: {prog['mean_pf'][0]:.2f}±{prog['std_pf'][0]:.2f} Hz -> "
    f"{prog['mean_pf'][-1]:.2f}±{prog['std_pf'][-1]:.2f} Hz | "
    f"Mean power: start={prog['mean_pow'][0]:.3f}, peak={prog['mean_pow'].max():.3f}, end={prog['mean_pow'][-1]:.3f}"
)
fig = a23.plot_main_figure(spread, prog)
plt.show()

# %% [markdown]
# ## 3. Comparison with Original Manuscript Figures
#
# The top row displays the authors' original vector plots (`oscillatory_frequency.pdf` and `oscillatory_power.pdf` from [`gretarsson/alzheimers`](https://github.com/gretarsson/alzheimers), Alexandersen et al., 2023, *J R Soc Interface* 20(198):20220607, CC-BY 4.0) directly above our TVB `ExprVm` reproduction.

# %%
fig_comp = a23.plot_paired_comparison(repro_fig=fig)
plt.show()
