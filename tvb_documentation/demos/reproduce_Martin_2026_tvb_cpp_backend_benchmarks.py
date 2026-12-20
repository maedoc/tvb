# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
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
# # Martín et al. (2026) — *TVB C++*: Comparison & Main-Results Reproduction in Native `tvb_library`
#
# **Paper reproduced**:
# > Martín, I., Zamora-López, G., Fousek, J., Schirner, M., Ritter, P., Jirsa, V., Deco, G., & Patow, G. (2026).
# > *TVB C++: A Fast and Flexible Back-End for The Virtual Brain.*
# > **Advanced Science**, 13, e06440. DOI: [10.1002/advs.202406440](https://doi.org/10.1002/advs.202406440).
#
# **Reference repository**: [`neich/tvb-root-cpp`](https://github.com/neich/tvb-root-cpp) (including Hagmann `Human_66.npz`).
#
# ---
#
# ## Architectural & Functional Comparison: Standalone `TVB C++` vs. Native `tvb_library`
#
# Just as our [Pille et al. (2026) `TVB-Optim`](reproduce_Pille_2026_differentiable_whole_brain_fit.ipynb) demo benchmarked JAX-based differentiation against native `tvb_library`, here we compare **standalone `TVB C++` (`neich/tvb-root-cpp`)** against **`tvb_library`'s built-in C++17 / Unified v2 IR backend** (`tvb.simulator.backend.cpp`).
#
# | Capability | Standalone `TVB C++` (`neich/tvb-root-cpp`) | Native `tvb_library` (`backend="cpp"` / `mosaic`) |
# |---|---|---|
# | **Execution core** | Eigen 3.9 (paper cites "v3.9") C++ library + pybind11 (`tvbcpp`) | Unified v2 IR (`IrRunner`/`SweepRunner`) + nanobind (`_cpp`) + runtime SSE4.2/AVX2 SIMD |
# | **Built-in models** | 5 C++ models (`ReducedWongWangExcInh`, `Zerlaut` 1st/2nd, `Montbrio`, `Naskar`) | **30 built-in C++ IR models** via AST codegen (`dfungen.py`) |
# | **Custom user models** | Subclass `tvb::Model` in C++ and recompile | Python `models.Model` (`state_variable_dfuns`) compiled in-process to C++ **`ExprVm`** bytecode |
# | **Integrators & delays** | Euler det./stoch. & Heun; dense / no-delay history | Full TVB integrator suite, multi-`dt` `mosaic` clocks, cvar-only source-space delay rings, Philox RNG |
# | **BOLD monitors** | Post-hoc HRF convolution & Stephan 2007/2008 Balloon-Windkessel | In-loop C++ `monitors.Bold` (HRF) **and** `monitors.BalloonWindkessel` (per-region RK4) |
# | **Observables & FIC** | `FC`, `swFCD`, `phFCD`, `KS` distance, `balance_fic` | Added here for full parity in **`tvb.analyzers.fcd`** (tested via `pytest`) |
# | **Parallel sweeps** | CPU threadpool (vs. external CUDA `RateML` in Fig. 8) | Native **`backend.sweep(..., device="cpu-openmp" \| "vulkan")`** |
# | **Differentiation / Inference** | Forward simulation & grid sweeps only | Reverse-mode C++ adjoint BPTT (`tvb.simulator.fit`) & Stan/SBI posteriors |
#
# > **Data note**: Hagmann `Human_66.npz` is loaded directly from `neich/tvb-root-cpp` (`load_martin2026_dataset()`). The 379-region connectome **`SC379`** used for scaling and parity tests is a deterministic synthetic subdivision/proxy matching the paper's Glasser+subcortical ROI count (`N = 379`) rather than the private HCP MMP1.0 matrix. For **Figure 10** (Deco et al., 2018 Placebo/LSD), because the clinical LSD fMRI dataset and empirical PET map are not bundled (*"The original authors graciously provided the datasets"*, p. 16), we construct a self-consistent reference proxy at $(G^* = 1.8, s^* = 0.20)$ on `Human_66.npz` with a **synthetic cortical `5-HT2A` receptor proxy map** to faithfully demonstrate the full two-stage fitting & FCD KS workflow.

# %%
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, martin2026 as m26

data = data_utils.load_martin2026_dataset()
print(
    f"Human_66 source: {data['source_66']} | "
    f"shapes: SC66={data['sc_66'].shape}, SC68={data['sc_68'].shape}, SC379={data['sc_379'].shape}"
)
parity = m26.verify_custom_models_parity()
for name, err in parity.items():
    print(f"Custom ExprVm C++ vs Python parity — {name}: max|diff|={err:.2e}")

# %% [markdown]
# ## 1. Figures 4 & 5 — Deterministic & Stochastic Parity + BOLD (HRF & Balloon-Windkessel)
#
# With identical initial conditions, native `tvb_library` C++ (`scientific_profile="classic_compat"`) matches `TVB-Python` closely across the 379-ROI `ReducedWongWang` network (`max|py-cpp| ≈ 3e-5`, arising from the C++ engine's internal `float32` state/monitor buffer), the 68-ROI HRF `monitors.Bold` monitor, and the stochastic BEI (`nsig = 1e-5`, matching `tvb-root-cpp`'s $\sigma = \sqrt{2\,\text{nsig}} \approx 4.47\times10^{-3}$ convention so fluctuations and BOLD steady-state distributions are clearly visible). Panel D showcases the native C++ `monitors.BalloonWindkessel` kernel via `mosaic` with `drive_scale = 0.5` (scaling $\Delta S/S$ amplitude relative to the unscaled HRF convolution in Panel C).
#
# > **Numerical note**: Under `EulerStochastic`, built-in `models.ReducedWongWangExcInh` can produce `NaN`s on the C++ backend because its codegen expression lacks a L'Hôpital guard at `x_e = 0`; our `ExprVm` model `ReceptorModulatedBEIExpr(s_gain=0.0)` adds `where(abs(x) < 1e-5, 1/d, ...)` and achieves exact finite Python/C++ parity.

# %%
res_fig1 = m26.run_fig1_parity_and_bold(data)
print(
    f"379-ROI RWW max|py-cpp|={res_fig1['err_379']:.2e} | "
    f"68-ROI BOLD HRF max|py-cpp|={res_fig1['err_bold']:.2e}"
)
fig1 = m26.plot_fig1_parity_and_bold(res_fig1)
plt.show()

# %% [markdown]
# ## 2. Tables 1–3 & Figure 8 — Speedups, $\mathcal{O}(N^2)$ Scaling & CPU-OpenMP vs. Vulkan GPU Sweeps
#
# We benchmark native `tvb_library` C++ (with runtime SIMD dispatch and per-case warmup) against `TVB-Python` on the workload families reported in Martín et al. (2026) Tables 1–3, verify quadratic $\mathcal{O}(N^2)$ node-count scaling (Section 6), and compare parallel sweep throughput on `cpu-openmp` vs. native `vulkan` GPU (`backend.sweep`, mirroring the CPU/GPU crossover in Fig. 8).
#
# > **Benchmark comparability caveat**: To keep notebook runtime under 90 s on a single CPU/GPU workstation, these runs use **shorter simulation durations** (`2–30 s`), **deterministic** Euler integration, and local hardware rather than the exact durations, stochastic configurations, and cluster CPU/GPU hardware used in Martín et al. (2026) Tables 1–3.

# %%
import shutil, subprocess
res_fig2 = m26.run_fig2_benchmarks_and_scaling(data)
_vul_dev = "not exposed (vulkaninfo absent)"
if shutil.which("vulkaninfo"):
    _vi = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True)
    _names = [ln.split("=", 1)[-1].strip() for ln in _vi.stdout.splitlines() if "deviceName" in ln]
    if _names:
        _vul_dev = ", ".join(_names)
print(
    f"Active SIMD ISA: {res_fig2['isa']} | Vulkan GPU available: {res_fig2['sweeps']['has_vulkan']} "
    f"| Device: {_vul_dev}"
)
for r in res_fig2["rows"]:
    lbl = r["label"].replace("\n", " ")
    print(f"  {lbl:28s}: py={r['t_py']:.3f}s  cpp={r['t_cpp']:.3f}s  speedup={r['speedup']:.1f}× (paper: {r['paper_speedup']:.1f}×)")
fig2 = m26.plot_fig2_benchmarks_and_scaling(res_fig2)
plt.show()

# %% [markdown]
# ## 3. Figure 6 — Mean-Field AdEx (`Zerlaut` / di Volo et al., 2019)
#
# We reproduce the 379-ROI whole-brain `ZerlautAdaptationFirstOrder` Python vs. C++ check (**Fig. 6a**; note firing rates are in **`kHz`**, where `1 kHz = 1000 Hz`, and over this 3 s demo window with `b_e = 5 pA, tau_w_e = 500 ms` the deterministic trace stays tonic near `0.193 kHz` rather than showing the slow 10 s adaptation drop of the paper), the stationary excitatory/inhibitory firing rates of `ZerlautAdaptationSecondOrder` across spike-frequency adaptation $b_e \in [0, 150]\text{ pA}$ (**Fig. 6b**, exact parameters from `projects/paper_tvbcpp/zerlaut_figure.cpp`), and the predicted Gaussian rate distributions at $b_e = 60\text{ pA}$ (**Fig. 6c**).

# %%
res_fig3 = m26.run_fig3_zerlaut_adex(data)
print(f"379-ROI Zerlaut-1 max|py-cpp|={res_fig3['err_z']:.2e}")
fig3 = m26.plot_fig3_zerlaut_adex(res_fig3)
plt.show()

# %% [markdown]
# ## 4. Figure 7 — Montbrió–Pazó Firing Rate Equations with Electrical Synapses (Eqs. 9–10)
#
# Using our custom `ExprVm` model `MontbrioElectricalFREExpr` (matching `src/tvb-cpp/simulator/models/montbrio.{h,cpp}` verbatim), we reproduce the single-population spike-asymmetry regimes $a \in \{1/4, 1, 4\}$ (**Fig. 7a**, Eq. 9 limit; comparable y-axes `0–250 / 0–250 / 0–500 Hz`) and the 68-ROI whole-brain coupled dynamics across $G \in \{0, 1, 3, 5\}$ (**Fig. 7b–c**, Eq. 10, with per-trace `[min, max] Hz` labels).
#
# > **Implementation note**: Both our `ExprVm` model and `neich/tvb-root-cpp` (`montbrio.h:64`) couple the firing rate `r_e` across regions rather than the synaptic gating variable `S_ee` written in Paper Eq. (10).

# %%
res_fig4 = m26.run_fig4_montbrio_fre(data)
for a_val in (0.25, 1.0, 4.0):
    _, r = res_fig4["single"][a_val]
    print(f"Single-node FRE a={a_val:4.2f}: peak rate={r.max():.1f} Hz")
fig4 = m26.plot_fig4_montbrio_fre(res_fig4)
plt.show()

# %% [markdown]
# ## 5. Figures 9 & 10 — Feedback Inhibition Control (Deco et al., 2014) & LSD `5-HT2A` Gain Modulation (Deco et al., 2018)
#
# Using our new `tvb.analyzers.fcd` module (`balance_fic_analytical`, `compute_fc`, `compute_ph_fcd`, `fcd_ks_distance`) and `ReceptorModulatedBEIExpr` (Eqs. 4–5) on the Hagmann `Human_66.npz` connectome:
# - **Panel A (Fig. 9)**: Analytical FIC clamps maximum excitatory firing rate near `~3 Hz` up to high coupling $G$, preventing the `E–E` runaway explosion.
# - **Panels B–D (Fig. 10)**: Two-stage Placebo fitting ($G^*$) followed by `5-HT2A` excitatory gain modulation ($s^*$) recovers the working point and separates simulated Placebo vs. LSD phase-FCD distributions.

# %%
res_fig5 = m26.run_fig5_fic_and_lsd_5ht2a(data)
i_best_g = int(res_fig5["fcd_fit"].argmin())
i_best_s = int(res_fig5["ks_vs_lsd"].argmin())
print(
    f"FIC max rate at G=5.5: E-E={res_fig5['ee_rates'][-1]:.1f} Hz vs FIC={res_fig5['fic_rates'][-1]:.1f} Hz | "
    f"Recovered G*={res_fig5['g_fit'][i_best_g]:.2f} (target {res_fig5['g_true']:.2f}) | "
    f"Recovered LSD s*={res_fig5['s_grid'][i_best_s]:.2f} (target {res_fig5['s_true']:.2f})"
)
fig5 = m26.plot_fig5_fic_and_lsd_5ht2a(res_fig5)
plt.show()

# %% [markdown]
# ## References
# - Martín, I., Zamora-López, G., Fousek, J., Schirner, M., Ritter, P., Jirsa, V., Deco, G., & Patow, G. (2026). *TVB C++: A Fast and Flexible Back-End for The Virtual Brain.* *Advanced Science*, 13, e06440. DOI: [10.1002/advs.202406440](https://doi.org/10.1002/advs.202406440).
# - Deco, G. et al. (2014). *How local excitation–inhibition ratio impacts the whole brain dynamics.* *J. Neurosci.*, 34(23), 7886–7898. DOI: [10.1523/JNEUROSCI.5068-13.2014](https://doi.org/10.1523/JNEUROSCI.5068-13.2014).
# - Deco, G. et al. (2018). *Whole-brain multimodal neuroimaging model using serotonin receptor maps explains non-linear functional effects of LSD.* *Current Biology*, 28(19), 3065–3074. DOI: [10.1016/j.cub.2018.07.083](https://doi.org/10.1016/j.cub.2018.07.083).
# - di Volo, M., Romagnoni, A., Capone, C., & Destexhe, A. (2019). *Biologically realistic mean-field models of conductance-based networks of spiking neurons with adaptation.* *Neural Computation*, 31(4), 653–680. DOI: [10.1162/neco_a_01173](https://doi.org/10.1162/neco_a_01173).
# - Zerlaut, Y. et al. (2018). *Modeling mesoscopic cortical dynamics using a mean-field model of conductance-based networks of adaptive exponential integrate-and-fire neurons.* *J. Comput. Neurosci.*, 44, 45–61. DOI: [10.1007/s10827-017-0668-2](https://doi.org/10.1007/s10827-017-0668-2).
# - Montbrió, E. & Pazó, D. (2020). *Exact mean-field theory explains the dual role of electrical synapses in collective synchronization.* *Phys. Rev. Lett.*, 125, 248101. DOI: [10.1103/PhysRevLett.125.248101](https://doi.org/10.1103/PhysRevLett.125.248101).
# - Stephan, K. E. et al. (2007). *Comparing hemodynamic models with DCM.* *NeuroImage*, 38(3), 387–401. DOI: [10.1016/j.neuroimage.2007.07.040](https://doi.org/10.1016/j.neuroimage.2007.07.040).
# - Stephan, K. E. et al. (2008). *Nonlinear dynamic causal models for fMRI.* *NeuroImage*, 42(2), 649–662. DOI: [10.1016/j.neuroimage.2008.04.262](https://doi.org/10.1016/j.neuroimage.2008.04.262).
