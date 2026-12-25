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
# | Capability | Standalone `TVB C++` (`neich/tvb-root-cpp`) | Native `tvb_library` (`backend="cpp"` / `mosaic`) |
# |---|---|---|
# | **Execution core** | Eigen 3.9 (paper cites "v3.9") C++ library + pybind11 (`tvbcpp`) | Unified v2 IR (`IrRunner`/`SweepRunner`) + nanobind (`_cpp`) + runtime SSE4.2/AVX2 SIMD |
# | **Built-in models** | 5 C++ models (`ReducedWongWangExcInh`, `Zerlaut` 1st/2nd, `Montbrio`, `Naskar`) | **30 built-in C++ IR models** via AST codegen (`dfungen.py`) |
# | **Custom user models** | Subclass `tvb::Model` in C++ and recompile | Python `models.Model` (`state_variable_dfuns`) compiled in-process to C++ **`ExprVm`** bytecode |
# | **Integrators & delays** | Euler det./stoch. & Heun; dense / no-delay history | Full TVB integrator suite, multi-`dt` `mosaic` clocks, cvar-only source-space delay rings, Philox RNG |
# | **BOLD monitors** | Post-hoc HRF convolution & Stephan 2007/2008 Balloon-Windkessel | In-loop C++ `monitors.Bold` (HRF) **and** `monitors.BalloonWindkessel` (per-region RK4) |
# | **Observables & FIC** | `FC`, `swFCD`, `phFCD`, `KS` distance, `balance_fic` | Native **`tvb.analyzers.fcd`** |
# | **Parallel sweeps** | CPU threadpool (vs. external CUDA `RateML` in Fig. 8) | Native **`backend.sweep(..., device="cpu-openmp" \| "vulkan")`** |
#
# > **Data note**: Hagmann `Human_66.npz` is loaded directly from `neich/tvb-root-cpp` (`load_martin2026_dataset()`). `SC379` is a deterministic synthetic subdivision matching the paper's Glasser+subcortical ROI count (`N = 379`). For **Figure 10** (Deco et al., 2018 Placebo/LSD), empirical LSD fMRI and PET maps are not bundled, so we construct a self-consistent reference proxy at $(G^* = 1.8, s^* = 0.20)$ on `Human_66.npz` with a synthetic cortical `5-HT2A` receptor map.

# %% [markdown]
# ## 1. Dataset Loading & Connectome Inspection
#
# We load and inspect `Human_66.npz`, TVB's `SC68` (68 ROIs), the synthetic `SC379` benchmark matrix, and the cortical `5-HT2A` receptor proxy map.

# %%
import glob, json, shutil, subprocess
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers.fcd import balance_fic_analytical, compute_fc, compute_ph_fcd, fcd_ks_distance
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import Linear as MosaicLinear, NetworkSet, Subnetwork, intra
from paper_reproductions import data_utils, martin2026 as m26

data = data_utils.load_martin2026_dataset()
print(f"Human_66 source: {data['source_66']}")
for key in ("sc_66", "sc_68", "sc_379", "receptor_5ht2a_66"):
    arr = data[key]
    print(f"  {key:18s}: shape={arr.shape}, range=[{arr.min():.4f}, {arr.max():.4f}]")

# %% [markdown]
# ## 2. Explicit Custom `ExprVm` Model, `Subnetwork` & C++ Parity Construction
#
# We explicitly construct both custom `ExprVm` models (`MontbrioElectricalFREExpr` and `ReceptorModulatedBEIExpr`), inspect a `Subnetwork` wired with `intra` + `monitors.BalloonWindkessel`, and verify in-process C++ bytecode parity against Python.

# %%
bei_model = m26.ReceptorModulatedBEIExpr(G=np.array([1.1]), s_gain=np.array([0.2]), receptor=np.array([0.6]))
fre_model = m26.MontbrioElectricalFREExpr(a_e=np.array([0.25]))
bw_sn = Subnetwork(
    name="rww_bw",
    model=models.ReducedWongWang(),
    scheme=integrators.EulerDeterministic(dt=0.5),
    nnodes=data["n_68"],
    monitors=[monitors.BalloonWindkessel(period=2000.0, variables_of_interest=np.array([0]), drive_baseline=0.0, drive_scale=0.5)],
)
bw_sn.projections = [intra(bw_sn, "S", "S", weights=data["sc_68"], lengths=np.zeros((data["n_68"], data["n_68"])), cv=1e6, coupling=MosaicLinear(a=1.8))]
bw_net = NetworkSet(subnets=[bw_sn]).configure()

parity = m26.verify_custom_models_parity()
for name, err in parity.items():
    print(f"Custom ExprVm C++ vs Python parity — {name}: max|diff|={err:.2e}")
print(f"Configured NetworkSet subnets: {[s.name for s in bw_net.subnets]} | monitors: {[type(r.monitor).__name__ for r in bw_sn.monitors]}")

# %% [markdown]
# ## 3. Figures 4 & 5 — Deterministic & Stochastic Parity + BOLD (HRF & Balloon-Windkessel)
#
# With identical initial conditions, native `tvb_library` C++ (`scientific_profile="classic_compat"`) matches `TVB-Python` closely across 379-ROI `ReducedWongWang`, 68-ROI HRF `monitors.Bold` (**raw un-demeaned HRF output**), and stochastic BEI. Panel D times our native C++ `monitors.BalloonWindkessel` kernel (reference: Paper **Table 4** reports 68-ROI Balloon–Windkessel timing `FAST_TVB 10.89 s` vs. `TVB C++ 4.26 s`, `2.6×`).
#
# > **Noise amplitude discrepancy vs. Paper Fig. 5 caption**: Paper Fig. 5's caption prints `σ = 1e-5`, whereas `tvb-root-cpp` passes `nsig = 1e-5` which under TVB's `Additive` convention yields $\sigma = \sqrt{2\,\text{nsig}} \approx 4.47\times 10^{-3}$ — **`447×` larger** than `σ = 1e-5`! We match `tvb-root-cpp`'s `nsig = 1e-5` so fluctuations are visibly comparable.
#
# > **Horizon note (Paper Fig. 5)**: the paper uses a **10 s** direct TVB-vs-C++ BEI run and a **200 s** BOLD run; this demo uses **30 s** for both the HRF BOLD / stochastic BEI parity runs (and **60 s** for the C++ Balloon-Windkessel timing in panel D; **5 s** for 379-ROI RWW parity).

# %%
res_fig1 = m26.run_fig1_parity_and_bold(data)
print(
    f"379-ROI RWW max|py-cpp|={res_fig1['err_379']:.2e} | "
    f"68-ROI BOLD HRF max|py-cpp|={res_fig1['err_bold']:.2e} | "
    f"68-ROI C++ BalloonWindkessel (60 s): {res_fig1['t_bw_cpp']:.3f}s (Paper Table 4 ref: FAST_TVB 10.89s vs TVB C++ 4.26s = 2.6×)"
)
fig1 = m26.plot_fig1_parity_and_bold(res_fig1)
plt.show()

# %% [markdown]
# ## 4. Tables 1–3 & Figure 8 — Speedups, Node-Count Scaling & CPU-OpenMP vs. Vulkan GPU Sweeps
#
# We benchmark native `tvb_library` C++ against `TVB-Python` on Tables 1–3 workload families, fit empirical log-log scaling slopes vs. the $\mathcal{O}(N^2)$ reference (note: at `2 s, dt = 0.2 ms`, per-step dispatch vs. memory-bandwidth overhead shifts the empirical slopes away from ideal quadratic; exact slopes are printed dynamically below), and sweep `cpu-openmp` vs. `vulkan` (`backend.sweep`).
#
# > **Benchmark comparability caveat**: Shorter demo horizons (**0.8–10 s** benchmarks; **60 s** C++ Balloon-Windkessel timing) versus the paper's **10 s** (Tables 1/2), **2 min** BOLD (Fig. 4), and **200 s** (Fig. 5) horizons, plus local hardware, produce total sweep wall times ~`20,000×` shorter than Paper Fig. 8's `~11.5 min` dispatch regime.

# %%
res_fig2 = m26.run_fig2_benchmarks_and_scaling(data)
_vul_dev = "not exposed (vulkaninfo absent)"
if shutil.which("vulkaninfo"):
    _vi = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True)
    _names = [ln.split("=", 1)[-1].strip() for ln in _vi.stdout.splitlines() if "deviceName" in ln]
    if _names:
        _vul_dev = ", ".join(_names)
else:
    _icds = []
    for _p in sorted(glob.glob("/usr/share/vulkan/icd.d/*.json")):
        try:
            with open(_p, encoding="utf-8") as _fh:
                _icds.append(json.load(_fh).get("ICD", {}).get("library_path", _p))
        except (OSError, json.JSONDecodeError):
            pass
    if _icds:
        _vul_dev = "ICD(s): " + ", ".join(_icds)
print(
    f"Active SIMD ISA: {res_fig2['isa']} | Vulkan GPU available: {res_fig2['sweeps']['has_vulkan']} | Device: {_vul_dev}"
)
for r in res_fig2["rows"]:
    lbl = r["label"].replace("\n", " ")
    print(f"  {lbl:28s}: py={r['t_py']:.3f}s  cpp={r['t_cpp']:.3f}s  speedup={r['speedup']:.1f}× (paper: {r['paper_speedup']:.1f}×)")
_sz_log = np.log10(np.asarray(res_fig2["sizes"], dtype=np.float64))
_slope_py = float(np.polyfit(_sz_log, np.log10(np.asarray(res_fig2["n_py"], dtype=np.float64)), 1)[0])
_slope_cpp = float(np.polyfit(_sz_log, np.log10(np.asarray(res_fig2["n_cpp"], dtype=np.float64)), 1)[0])
print(f"Empirical log-log scaling slopes: TVB-Python={_slope_py:.2f} | TVB C++ ({res_fig2['isa']})={_slope_cpp:.2f} | Ideal O(N²)=2.00")
fig2 = m26.plot_fig2_benchmarks_and_scaling(res_fig2)
plt.show()

# %% [markdown]
# ## 5. Figure 6 — Mean-Field AdEx (`Zerlaut` / di Volo et al., 2019)
#
# We reproduce the 379-ROI `ZerlautAdaptationFirstOrder` Python vs. C++ check (**Fig. 6a**; note that `~0.195 kHz` = `~195 Hz` sits on the **non-physiological upper saturation branch** over this 3 s tonic window, in contrast to the physiological `1–12 Hz` stationary rates in Panels C–D below), `ZerlautAdaptationSecondOrder` rates vs. $b_e \in [0, 150]\text{ pA}$ (**Fig. 6b**), and Gaussian rate distributions at $b_e = 60\text{ pA}$ (**Fig. 6c**).

# %%
res_fig3 = m26.run_fig3_zerlaut_adex(data)
print(f"379-ROI Zerlaut-1 max|py-cpp|={res_fig3['err_z']:.2e} | max E rate={res_fig3['z_whole']['cpp'][1].max():.3f} kHz (upper branch)")
fig3 = m26.plot_fig3_zerlaut_adex(res_fig3)
plt.show()

# %% [markdown]
# ## 6. Figure 7 — Montbrió–Pazó Firing Rate Equations with Electrical Synapses (Eqs. 9–10)
#
# Using `MontbrioElectricalFREExpr` (matching `src/tvb-cpp/simulator/models/montbrio.{h,cpp}`), we reproduce single-population spike-asymmetry regimes $a \in \{1/4, 1, 4\}$ (**Fig. 7a**, `J_ee = 0.5`) and 68-ROI whole-brain coupled dynamics across $G \in \{0, 1, 3, 5\}$ (**Fig. 7b–c**, `J_ee = 0.8`; paper Fig. 7 caption writes *"70 ROI"* Desikan parcellation, while this demo uses `SC68` with 68 ROIs).
#
# > **Implementation note**: Both our `ExprVm` model and `neich/tvb-root-cpp` (`montbrio.h:64`) couple firing rate `r_e` rather than synaptic gating `S_ee` (Paper Eq. 10).

# %%
res_fig4 = m26.run_fig4_montbrio_fre(data)
for a_val in (0.25, 1.0, 4.0):
    _, r = res_fig4["single"][a_val]
    print(f"Single-node FRE a={a_val:4.2f}: peak rate={r.max():.1f} Hz")
fig4 = m26.plot_fig4_montbrio_fre(res_fig4)
plt.show()

# %% [markdown]
# ## 7. Figures 9 & 10 — Feedback Inhibition Control (Deco et al., 2014) & LSD `5-HT2A` Gain Modulation (Deco et al., 2018)
#
# Using `tvb.analyzers.fcd` (`balance_fic_analytical`, `compute_fc`, `compute_ph_fcd`, `fcd_ks_distance`) and `ReceptorModulatedBEIExpr` on `Human_66.npz`:
# - **Panel A (Fig. 9)**: Analytical FIC clamps maximum excitatory firing rate near `~3 Hz` up to high coupling $G$, preventing `E–E` runaway.
# - **Panels B–D (Fig. 10)**: Two-stage Placebo fitting ($G^*$) and LSD `5-HT2A` gain sweep ($s^*$), executed in parallel via `backend.sweep` (preferring hardware Vulkan GPU with `cpu-openmp` fallback) across `96 s` BOLD windows. **Both** Panel B (`G*`, `seeds 300–304`) and Panel C (`s*`, `seeds 400–404`) pool **`n_pool = 5` realizations per parameter value** against pooled `101–105` Placebo and `202–206` LSD references. Note that the non-monotonic bump near `G = 2.12` in Panel B persists even at `n_pool = 10` (a real phase-FCD re-entry effect of analytical FIC on `Human_66.npz`). Panel D shows `n = 10` virtual participants per condition.
#
# > **Fig. 10 proxy disclosure**: Panels B–D are a **synthetic self-consistent proxy** at $(G^* = 1.8,\; s^* = 0.20,\; n = 10)$ — the recovered $(G^*, s^*) \approx (2.50, 0.15)$ (with $G^* = 2.50$ sitting at the upper edge of the coupling sweep) are proxy-relative. The paper's **Fig. 10 caption reports the empirical optimum at $\approx (G, s) = (0.2, 0.045)$ with $n = 15$ participants**; those empirical LSD fMRI/PET optimum coordinates are not reproduced here because the empirical maps are not bundled.

# %%
j_check = balance_fic_analytical(data["sc_66"], 1.8)
print(f"Analytical FIC J_i at G=1.8: shape={j_check.shape}, range=[{j_check.min():.3f}, {j_check.max():.3f}]")
res_fig5 = m26.run_fig5_fic_and_lsd_5ht2a(data)
i_best_g = int(res_fig5["fcd_fit"].argmin())
i_best_s = int(res_fig5["ks_vs_lsd"].argmin())
print(
    f"FIC max rate at G=5.5: E-E={res_fig5['ee_rates'][-1]:.1f} Hz vs FIC={res_fig5['fic_rates'][-1]:.1f} Hz | "
    f"Recovered G*={res_fig5['g_fit'][i_best_g]:.2f} (target {res_fig5['g_true']:.2f}) | "
    f"Recovered LSD s*={res_fig5['s_grid'][i_best_s]:.2f} (target {res_fig5['s_true']:.2f}; "
    f"5-seed pooled 96 s FCD offset vs ref seeds 202–206)"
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
