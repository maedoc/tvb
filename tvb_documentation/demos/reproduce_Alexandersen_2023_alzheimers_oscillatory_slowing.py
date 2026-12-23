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
# Using the real **Budapest 83-node structural connectome** coupled to a heterodimer spreading model of toxic amyloid-$\beta$ ($\tilde{u}$) and tau ($\tilde{v}$), Alexandersen et al. (2023) explain two paradoxical macroscopic EEG/MEG biomarkers of Alzheimer's disease **without hardcoding frequency drift**:
# 1. **Early-stage neuronal hyperactivity** (rising alpha power), driven by $A\beta$-mediated elevation of excitatory semiaxis $a(t)$.
# 2. **Late-stage hypoactivity and emergent oscillatory slowing** (collapsing power and peak frequency drop after a subtle early rise), arising naturally from **delay-coupled asymmetric Hopf dynamics** at realistic conduction speed (`cv = 1.3 m/s`).
#
# ### Key Equations (`AlexandersenHopfExpr`, `default_compensated_f32=True`, TVB ms⁻¹ units)
# $$\dot{x}_k = d\,x_k - \omega_k \frac{a_k}{b_k} y_k - c_s\,x_k\!\left(\frac{x_k^2}{a_k^2} + \frac{y_k^2}{b_k^2}\right) + h\tanh(c_{\mathrm{aff},k})$$
# $$\dot{y}_k = d\,y_k + \omega_k \frac{b_k}{a_k} x_k - c_s\,y_k\!\left(\frac{x_k^2}{a_k^2} + \frac{y_k^2}{b_k^2}\right)$$
# with exact author parameters (`alzheimer_simulation.py`): `d = -10⁻⁵ ms⁻¹` (`-0.01 s⁻¹`), `c_s = 10⁻³ ms⁻¹` (`1.0 s⁻¹`), `h = 5×10⁻³ ms⁻¹` (`5.0 s⁻¹`), `cv = 1.3 mm/ms` (`130 cm/s`), raw `W`, `γ = 0.0` (no edge axonopathy), and per-trial natural frequencies `ω_k / 2π ~ N(10, 1) Hz`.
#
# ### Author Script vs. This TVB Demo
# | Parameter / Aspect | Author `alzheimer_simulation.py` | This TVB Demo |
# |---|---|---|
# | `decay` (`d`) | `-0.01 s⁻¹` (weakly subcritical) | `-1.0e-5 ms⁻¹` (`-0.01 s⁻¹`) — **exact match** |
# | `time_scale` (`c_s`) | `1.0 s⁻¹` | `1.0e-3 ms⁻¹` (`1.0 s⁻¹`) — **exact match** |
# | `h_gain` (`h`) | `5.0 s⁻¹` | `5.0e-3 ms⁻¹` (`5.0 s⁻¹`) — **exact match** |
# | Conduction speed (`cv`) | `130 cm/s` (`LengthFibers33.csv` ÷ 10) | `1.3 mm/ms` (native mm) — **exact match** |
# | Coupling matrix & `γ` | Raw `W`, `γ = 0.0` | Raw `W`, no edge decay — **exact match** |
# | Natural frequencies `ω` | `N(10, 1) Hz` drawn **per trial** | `N(10, 1) Hz` drawn **per trial** — **exact match** |
# | Trials / Integrator | `10` trials × `11 s` (`jitcdde`, adaptive) | `4` trials × `11 s` (`1 s` burn-in, C++ `ExprVm` `HeunDeterministic`, `dt = 1 ms`) |
# | Bifurcation check | Local Hopf stability | `tvb.simulator.bifurcation.continue_equilibria` on stock `models.SupHopf` |

# %% [markdown]
# ## 1. Budapest 83-Node Connectome & Lobe Loading
#
# We load the exact Budapest 83-node coupling matrix, fiber tract lengths (native mm, median `~38 mm`, max `~173 mm`), and 7-lobe region assignments cached from `gretarsson/alzheimers`.

# %%
import matplotlib.pyplot as plt
from paper_reproductions import alexandersen2023 as a23

data = a23.load_budapest_connectome()
pos_len = data["lengths"][data["lengths"] > 0]
print(
    f"Loaded Budapest connectome: N={data['n_regions']} regions | "
    f"max W={data['weights'].max():.2f} | length range=[{pos_len.min():.1f}, {pos_len.max():.1f}] mm "
    f"(at cv=1.3 mm/ms -> max delay={pos_len.max()/1.3:.1f} ms)"
)

# %% [markdown]
# ## 2. Custom `ExprVm` Model Construction, Parity & Bifurcation Check
#
# We instantiate `AlexandersenHopfExpr` (`default_compensated_f32=True`), verify its C++ `ExprVm` derivative matches the NumPy reference `dfun`, and run a quick equilibrium continuation on stock `models.SupHopf` across `a ∈ [-0.5, 0.5]` using `tvb.simulator.bifurcation`.

# %%
err = a23.verify_exprvm_parity()
print(f"AlexandersenHopfExpr C++ ExprVm vs NumPy parity: max|Δ| = {err:.2e}")

bif = a23.compute_hopf_bifurcation_diagram()
print(
    f"SupHopf equilibrium continuation: {bif['n_eq']} pts, "
    f"stable={int(bif['stable'].sum())}/{bif['n_eq']}, "
    f"n_special={bif['n_special']}, n_unstable={bif['n_unstable'].tolist()}"
)

# %% [markdown]
# ## 3. Heterodimer $A\beta$ & Tau Spreading ODE
#
# Toxic tau is seeded bilaterally in the entorhinal cortex (nodes `26, 67`) and toxic $A\beta$ in the 12 Mattson Stage I cortical regions. Integrating the exact heterodimer spreading and damage ODE over $t_{\mathrm{spread}} \in [0, 35]$ yields biphasic excitatory semiaxis $a(t)$ (early rise then collapse) and monotonically declining inhibitory semiaxis $b(t)$.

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
# ## 4. Multi-Scale Neural Progression (`mosaic` + `ExprVm` + `tvb.analyzers.spectral`) & Comparison
#
# At each of the 11 disease progression timestamps, we run `4` trials × `11 s` (`1 s` burn-in, `10 s` analysis) with **exact author parameters** (`cv = 1.3 mm/ms`, raw `W`, `decay = -1e-5 ms⁻¹`, `time_scale = 1e-3 ms⁻¹`, `h_gain = 5e-3 ms⁻¹`, and per-trial `ω_k / 2π ~ N(10, 1) Hz`) via `backend.sweep(..., device="auto")`. Spectral peak frequency and alpha bandpower (`8–12 Hz`) are extracted with `tvb.analyzers.spectral.compute_welch_psd`, `compute_peak_frequency(..., interpolate="parabolic")`, and `compute_bandpower`.
#
# Panel C uses the same **`8.0–11.0 Hz`** vertical scale as the authors' original figure directly above in the paired comparison so the early subtle rise and late oscillatory slowing slope can be compared 1-to-1.

# %%
prog = a23.simulate_neural_progression(data, spread, n_trials=4)
print(
    f"Backend={prog['backend']} (device={prog['device_used']}, {prog['n_trials']} trials/stage) | "
    f"Mean peak freq: {prog['mean_pf'][0]:.2f}±{prog['std_pf'][0]:.2f} Hz -> "
    f"peak {prog['mean_pf'].max():.2f} Hz -> {prog['mean_pf'][-1]:.2f}±{prog['std_pf'][-1]:.2f} Hz | "
    f"Mean power: start={prog['mean_pow'][0]:.3f}, peak={prog['mean_pow'].max():.3f}, end={prog['mean_pow'][-1]:.3f}"
)
fig = a23.plot_main_figure(spread, prog)
plt.show()

fig_comp = a23.plot_paired_comparison(repro_fig=fig)
plt.show()

# %% [markdown]
# ## Key Takeaways & Caveats
# - **Emergent slowing without hardcoded drift**: With exact author parameters (`cv = 1.3 mm/ms`, `d = -10⁻⁵ ms⁻¹`, `c_s = 10⁻³ ms⁻¹`, `h = 5×10⁻³ ms⁻¹`, raw `W`, `γ = 0`), deterministic `HeunDeterministic` integration (matching upstream noise-free `jitcdde`), and per-trial `ω_k / 2π ~ N(10, 1) Hz`, peak alpha frequency shows the subtle early rise and monotonic late slowing (`9.42 ± 0.10 Hz → 9.78 Hz → 8.51 ± 0.16 Hz`) with no spurious noise-driven rebound, while alpha power transitions from transient hyperactivity (`0.245 → 0.366`) to late hypoactivity (`0.0007`).
# - **Numerical & backend parity**: `AlexandersenHopfExpr` compiles cleanly to `ExprVm` matching the NumPy reference derivative, and `tvb.simulator.bifurcation.continue_equilibria` verifies the stock `SupHopf` transition.
# - **Demo-scale note**: This notebook runs `4` trials × `11 s` (`1 s` burn-in, `dt = 1 ms`) via `backend.sweep(..., device="auto")` (which dispatches to `cpp-vulkan` when a Vulkan GPU is present) rather than `10` adaptive `jitcdde` trials.
