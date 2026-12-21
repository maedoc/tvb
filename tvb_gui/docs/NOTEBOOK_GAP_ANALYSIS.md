# TVB Studio Jupyter Notebook Gap Analysis (`maedoc/repros`)

Audit of all ~95 demo and paper-reproduction notebooks under `tvb_documentation/demos/` on `maedoc/repros` against the shared C++17 workbench core (`tvb_gui_core`) and all 5 UI surfaces (Desktop GUI, TUI, iOS, Android, Web SPA) + `tvb-mcp`.

## Summary of Existing Coverage
Already covered end-to-end across all surfaces via `SessionDAG` + `WorkbenchSession`:
- Data loading & synthetic kits (`data.create_synthetic_kit`, `data.import_file`, `conn.synthetic`, `conn.lesion`).
- Neural mass regime configuration & naming (`model.configure`, `mosaic.configure`, `mosaic.add_subnetwork`, `mosaic.add_projection`).
- 1D/2D continuation & bifurcation diagrams (`dyn.phase_plane_2d`, `dyn.continue_1d`, `dyn.continue_codim2`).
- SIMD / Metal / Vulkan parameter sweeps (`param.space`, `explore.run_sweep`).
- Single- & multi-rate mosaic simulations + stimuli (`sim.run_mosaic`).
- Adjoint point optimization (`fit.run_adjoint`).
- Amortized Simulation-Based Inference (`sbi.sample_bank`, `sbi.train_cde`, `sbi.calibrate`, `sbi.infer`).
- Core signal/network analyzers (`FC`, `FCD`, `CrossCorrelation`, `Fourier/Welch`, `Coherence`, `Wavelet`, `PCA`, `GraphMetrics`, `MSE`).

---

## Prioritized Gap Groups

### P0 — Bayesian Posterior Inference Beyond Point Adjoint & SBI
**Blocked notebooks (~14):**
- `fit_laplace_posterior_and_comparison.ipynb`
- `fit_pathfinder_nuts_76_connectome.ipynb`
- `fit_pathfinder_nuts_neural_field_patch.ipynb`
- `fit_hopf_fcd_sbi_vs_laplace.ipynb`
- `fit_effective_connectivity_horseshoe.ipynb`
- `fit_sweep_warmstart_multistart.ipynb`
- `fit_resting_state_fc_fcd.ipynb`
- `fit_multimodal_mosaic_bold_eeg.ipynb`
- `fit_sbi_global_to_local_refinement.ipynb`
- `reproduce_Pille_2026_differentiable_whole_brain_fit.ipynb`
- `reproduce_Idesis_2024_stroke_generative_effective_connectivity.ipynb`
- `reproduce_Ziaeemehr_2025_virtual_brain_inference_vbi.ipynb`

**Gap:** Only point-estimate adjoint optimization (`fit.run_adjoint`) and amortized SBI (`sbi.*`) exist. The C++17 SDK provides `CppFitPosterior`, `run_laplace`, `run_pathfinder`, `run_nuts`, and strong-Wolfe `run_lbfgs` with split-Rhat, bulk/tail ESS, Pareto-k, E-BFMI, and log-evidence diagnostics.

**Solution:**
- Tool: `fit.bayesian_posterior` (`method`: `Laplace` | `Pathfinder` | `NUTS` | `MultiStartLBFGS`)
- Workflow: `workflow.bayesian_posterior_fit`
- Outputs: persisted `PosteriorResultData`, diagnostic summary (`log_evidence`, `pareto_k`, `rhat`, `ess_bulk`, `ess_tail`, `n_divergent`, `ebfmi`), marginal forest plot, 2D joint posterior scatter, and predictive fit trace.

---

### P1-A — Custom Symbolic Neural Mass Models (`ExprVm`), Limit-Cycle iPRC & Poincaré Maps
**Blocked notebooks (~10):**
- `custom_model_robinson_eeg_spectra.ipynb`
- `model_generation_using_dsl.ipynb`
- `theta_neuron_models.ipynb`
- `bifurcation_wilson_cowan_prc.ipynb`
- `bifurcation_larter_breakspear_poincare.ipynb`
- `bifurcation_jansen_rit_grimbert_faugeras.ipynb`
- `bifurcation_epileptor2d_codim2_sweep.ipynb`
- `reproduce_Byrne_2022_mean_field_synaptic_kinetics.ipynb`
- `reproduce_Taher_2020_exact_neural_mass_working_memory.ipynb`

**Gap:** Users cannot define custom ODE neural mass models at runtime in the UI, compute Malkin adjoint infinitesimal Phase Response Curves (`Z(phi)`), inspect Poincaré return maps, or slice >2D models at non-zero fixed state coordinates.

**Solution:**
- Tool: `model.custom_expr` (backed by `tvb::models::CustomExprModelSpec` / `ExprProgram`, registered live into `ModelRegistry::instance()` and the dynamic model catalog so custom models work in `dyn.*`, `mosaic.*`, `sim.run_mosaic`, and `explore.run_sweep`).
- Tool: `dyn.prc_and_poincare` (backed by `tvb::ir::bifurcation::compute_adjoint_prc`, emitting `Z(phi)` iPRC curves, single-period waveform, and Poincaré return map).
- Enhancement: `slice_values` override string (e.g. `"z=0.1, w=0.0"`) on `dyn.phase_plane_2d` for >2D models.

---

### P1-B — Regional Spatial Heterogeneity Maps & Axonal Conduction Velocity / Delays
**Blocked notebooks (~16):**
- `fit_classic_evoked_and_heterogeneity.ipynb`
- `fit_conduction_velocity_and_delays.ipynb`
- `reproduce_Kong_2021_sensory_motor_hierarchy_dmf.ipynb`
- `reproduce_Patow_2023_alzheimers_abeta_tau.ipynb`
- `reproduce_Herzog_2023_psychedelic_dmf_entropy.ipynb`
- `reproduce_Martin_2025_serotonergic_adex_psychedelic_complexity.ipynb`
- `reproduce_Coronel_Oliveros_2021_cholinergic_whole_brain.ipynb`
- `reproduce_Chen_2026_opposing_ec_fc_gradients.ipynb`
- `reproduce_Stasinski_2024_heterogeneous_conductance_nmm.ipynb`
- `reproduce_Forrester_2024_electrical_synapses.ipynb`
- `reproduce_Alexandersen_2023_alzheimers_oscillatory_slowing.ipynb`

**Gap:** Regional heterogeneity (modulating parameters across regions by structural degree/strength, A-P / I-S spatial gradient, or custom receptor map) and explicit axonal conduction speed / delay toggles were not exposed as composable session cells.

**Solution:**
- Expose `conduction_speed` (mm/ms) & `enable_delays` on `mosaic.configure` / `mosaic.add_projection` and verify `conduction_speed` appears in `available_sweep_params()`.
- Tool: `mosaic.apply_heterogeneity` (`StructuralStrength`, `AnteriorPosteriorY`, `InferiorSuperiorZ`, `LeftRightAsymmetry`, `CorticalHierarchyProxy`, `CustomCSV`).
- Workflow: `workflow.heterogeneous_hierarchy_sim`.

---

### P2 — Surface Geodesic Local Coupling (`tvb::gdist`) & Metastability / Evoked Complexity
**Blocked notebooks (~12):**
- `reproduce_Jirsa_2009_neural_field_delays.ipynb`
- `reproduce_Pang_2023_geometric_brain_eigenmodes.ipynb`
- `exploring_a_surface_mesh.ipynb`
- `reproduce_Breyton_2025_spatiotemporal_brain_complexity.ipynb`
- `reproduce_Gaglioti_2024_spontaneous_evoked_complexity.ipynb`
- `reproduce_Hofsaehs_2026_tms_tep_gaba_mdd.ipynb`
- `reproduce_Momi_2023_tms_evoked_propagation_connectome.ipynb`
- `reproduce_Roberts_2019_metastable_brain_waves.ipynb`
- `reproduce_Ponce_Alvarez_2024_hopf_whole_brain_tutorial.ipynb`
- `reproduce_Luppi_2022_synergistic_workspace_consciousness.ipynb`

**Gap:** No UI/workbench tool exposes exact cortical surface geodesic distances / local neural-field coupling kernels (`tvb::gdist`) or Kuramoto synchrony/metastability (`R(t)`, `std(R)`, PLV) and evoked complexity (`PCIst`, `LZc`).

**Solution:**
- Tool: `surface.geodesic_coupling` (exact MMP geodesic distances via `<tvb/gdist/tvb_gdist.hpp>` + Mexican-hat / Gaussian / Exponential kernel curves & histogram).
- Extend `native_analyzers` and `analyze.run` with:
  - `KuramotoMetastability` (FFT-Hilbert analytic phase -> `R(t)`, mean `R`, metastability `std(R)`, pairwise PLV matrix)
  - `EvokedComplexity` (baseline-thresholded spatiotemporal Lempel-Ziv complexity `LZc` + SVD state-transition `PCIst`).
