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
# # Reproducing West et al. (2022): Closed-Loop Phase-Locked Stimulation in a 6-Population Parkinsonian CBGT `mosaic` Model
#
# **Citation**: West, T. O., Magill, P. J., Sharott, A., Litvak, V., Farmer, S. F., & Cagnan, H. (2022).
# *Stimulating at the right time to recover network states in a model of the cortico-basal ganglia-thalamic circuit*.
# **PLOS Computational Biology**, 18(3), e1009887. DOI: [10.1371/journal.pcbi.1009887](https://doi.org/10.1371/journal.pcbi.1009887).
# **License**: Paper `CC-BY 4.0`; code archive Zenodo [`5971846`](https://doi.org/10.5281/zenodo.5971846) (`MIT`).
#
# ## Mathematical Formulation (6-Structure CBGT Circuit)
# Each subcortical nucleus (`STR`, `GPE`, `STN`, `GPI`, `THAL`) follows a 2nd-order neural mass ODE
# and motor cortex (`MMC`) follows the 4-layer (`mp, sp, ii, dp`) 8-state circuit with shifted sigmoid firing rates:
#
# $$\ddot{v}_i = \frac{1}{\tau_i}\!\left(\sum_{j} A_{ij}\, S_j\bigl(v_j(t - d_{ij})\bigr) - G_i^{\text{self}} S_i(v_i) - 2\dot{v}_i - \frac{v_i}{\tau_i}\right), \qquad S_j(v) = \frac{1}{1 + e^{-R_j v}} - \frac{1}{2}.$$
#
# All coupling weights $A_{ij}$, axonal delays $d_{ij}$ (1.7–15.4 ms), time constants $\tau_i$, and sigmoid
# slopes $R_j$ are loaded directly from the published ABC posterior `SimModelData_M10.mat` (converted to ms).
#
# ## Paper vs. Demo Scope
# | Aspect | West et al. (2022) | This Demo |
# |---|---|---|
# | Circuit & parameters | `SimModelData_M10.mat` (6 regions, 10 tracts) | **Exact posterior loaded from Zenodo `5971846`** |
# | Simulator | Custom MATLAB `spm_fx_compile_120319.m` | **TVB `mosaic`** (`6 Subnetwork`s + delayed `inter()` + `Sigmoidal`) |
# | Pathway sweep | Hyperdirect × pallidosubthalamic (Figs. 2–3) | 5×5 `MMC→STN` × `GPe→STN` beta-power map |
# | Closed-loop stim | `BAA_sim_phaseLockedStim.m` (Figs. 4–5) | 8-phase closed-loop loop (matched ms→s noise scaling, 5 ms updates) |
# | Spectral metrics | NPD & cross-spectra (6–68 Hz) | `analyzers.spectral` + `analyzers.node_coherence` |

# %% [markdown]
# ## 1. Load Zenodo `5971846` Posterior & Run the 6-Structure TVB `mosaic` Baseline (Fig. 1)
#
# We construct six heterogeneous `Subnetwork`s (`MMC`, `STR`, `GPE`, `STN`, `GPI`, `THAL`) using
# `ExprModel.from_equations`, wire all 10 directed delayed `inter()` projections using
# `mosaic.coupling.Sigmoidal`, verify C++ `ExprVm` parity, and compute baseline PSD and `MMC–STN` coherence.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, monitors, noise
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter
from tvb.simulator.mosaic.coupling import Sigmoidal
from paper_reproductions import data_utils, west2022 as w22

params = w22.load_west2022_params(synthetic=False)
print(f"Data source: {params['source']} | regions: {w22.REGION_NAMES}")
print(f"Active tracts: {int(np.sum(np.abs(params['a_ms']) > 1e-4))} | max delay: {params['d_ms'].max():.2f} ms")

mmc_check = w22.build_mmc_expr_model(params)
parity_mmc = data_utils.verify_exprvm_parity(mmc_check, np.zeros((8, 1, 1)), np.zeros((1, 1, 1)))
print(f"MMC ExprVm parity (8 ODEs): max|diff| = {parity_mmc:.2e}")

# Explicitly construct the 6 heterogeneous CBGT Subnetworks and 10 delayed inter() projections
a_ms = np.asarray(params["a_ms"], dtype=np.float64)
d_ms = np.asarray(params["d_ms"], dtype=np.float64)
rz_ext = np.asarray(params["rz_ext"], dtype=np.float64)
c_gain = np.asarray(params["c_gain"], dtype=np.float64)
cv_m_s = 10.0
subnets = {}
for idx, name in enumerate(w22.REGION_NAMES):
    if idx == 0:
        mdl = w22.build_mmc_expr_model(params, stim_amp=0.0)
        ns = 0.03 * c_gain[idx] * 50.0
        nsig = np.array([0.0, ns, 0.0, 0.0, 0.0, 0.0, 0.0, ns])
    else:
        g_arr = params["g_ms"][idx]
        r_arr = params["rz_int"][idx]
        mdl = w22.build_bg_pop_expr_model(
            name,
            float(params["t_ms"][idx][0]),
            float(g_arr[0]) if len(g_arr) else 0.0,
            float(r_arr[0]) if len(r_arr) else 0.67,
        )
        nsig = np.array([0.0, 0.03 * c_gain[idx] * 50.0])
    subnets[name] = Subnetwork(
        name=name,
        model=mdl,
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=nsig, random_stream=np.random.RandomState(42 + idx))
        ),
        nnodes=1,
        node_indices=np.array([idx]),
        monitors=[monitors.TemporalAverage(period=1.0)],
    )

projections = [
    inter(
        subnets[src_name],
        subnets[dst_name],
        source_cvar="v_sp" if src_i == 0 else "v",
        target_cvar="v_sp" if dst_i == 0 else "v",
        weights=np.array([[1.0]], dtype=np.float64),
        lengths=float(d_ms[dst_i, src_i] * cv_m_s),
        cv=cv_m_s,
        scale=float(a_ms[dst_i, src_i]),
        coupling=Sigmoidal(cmin=-0.5, cmax=0.5, midpoint=0.0, a=float(rz_ext[src_i]), sigma=1.0),
    )
    for dst_i, dst_name in enumerate(w22.REGION_NAMES)
    for src_i, src_name in enumerate(w22.REGION_NAMES)
    if abs(float(a_ms[dst_i, src_i])) >= 1e-4 and d_ms[dst_i, src_i] > 0.0
]
nets = NetworkSet(subnets=list(subnets.values()), projections=projections).configure()
sim = Simulator(nets=nets, simulation_length=8000.0, backend="cpp").configure()
sim.run(initial_conditions=list(nets.zero_states()))

t_ms, traces = w22.extract_mosaic_traces(sim)
base_sum = w22.compute_cbgt_spectral_summary(traces, fs_hz=1000.0, burn_samples=1000)
print(
    f"Mosaic CBGT baseline (8 s): STN peak = {base_sum['stn_peak_hz']:.2f} Hz | "
    f"STN beta power = {base_sum['stn_beta_pow']:.3e} | MMC–STN beta coherence = {base_sum['beta_coh']:.3f}"
)
fig_1 = w22.plot_baseline_cbgt_spectra(t_ms, traces, base_sum)
plt.show()

# %% [markdown]
# ## 2. Pathway Modulation Sweep (Figs. 2–3) & Closed-Loop Phase-Locked Stimulation (Figs. 4–5)
#
# For per-step closed-loop phase feedback we use `_simulate_cbgt_euler_with_stim`, matching the
# TVB `mosaic` `HeunStochastic` noise variance (`1000 * sqrt(2 * nsig * dt_ms)`) exactly in seconds
# units (and verifying baseline STN beta-power parity directly against Cell 1).
# We sweep the **hyperdirect (`MMC → STN`)** and **pallidosubthalamic (`GPe → STN`)** coupling scales
# around the fitted Parkinsonian operating point, then run closed-loop cortical (`MMC`) stimulation
# phase-locked to ongoing beta-band (14–26 Hz) activity sensed in `STN` across 8 target phases $\phi^*$
# (wrapped cleanly to `360°`) using a **causal** 2nd-order IIR biquad bandpass resonator (`14–26 Hz`)
# with instantaneous derivative phase estimation and perturbative `stim_amp = 0.20` (avoiding the
# nonlinear overdrive seen at `stim_amp = 1.0` where all phases amplify).

# %%
euler_base = w22._simulate_cbgt_euler_with_stim(params, t_end_s=4.0, target_phase=None, seed=42)
euler_sum = w22.compute_cbgt_spectral_summary(euler_base, fs_hz=1000.0, burn_samples=1000)
print(
    f"Baseline parity (mosaic vs Euler): STN peak {base_sum['stn_peak_hz']:.2f} vs {euler_sum['stn_peak_hz']:.2f} Hz | "
    f"STN beta power {base_sum['stn_beta_pow']:.3e} vs {euler_sum['stn_beta_pow']:.3e} "
    f"(ratio={euler_sum['stn_beta_pow'] / max(base_sum['stn_beta_pow'], 1e-18):.2f}x)"
)

hd_vals = np.linspace(0.5, 1.5, 5)
ps_vals = np.linspace(0.6, 1.4, 5)
pw_res = w22.run_pathway_modulation_sweep(params, hd_vals, ps_vals, seed=42)
print(
    f"HD×PS sweep: beta power ratio (max/min) = "
    f"{pw_res['beta_pow'].max() / (pw_res['beta_pow'].min() + 1e-18):.2f}x"
)

pl_res = w22.run_phase_locked_stim_sweep(params, n_phases=8, stim_amp=0.20, seed=42)
pct_delta = (pl_res["rel_beta"] - 1.0) * 100.0
best_i = int(np.argmin(pct_delta))
worst_i = int(np.argmax(pct_delta))
print(
    f"Phase-locked stim (8 phases): best suppression = {pct_delta[best_i]:+.1f}% at "
    f"{np.rad2deg(pl_res['phases'][best_i]):.0f}° | max amplification = {pct_delta[worst_i]:+.1f}% at "
    f"{np.rad2deg(pl_res['phases'][worst_i]):.0f}°"
)
fig_2 = w22.plot_pathway_and_stim_results(pw_res, pl_res)
plt.show()
