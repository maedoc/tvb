#include "workbench_session.hpp"

#include "../app/job_manager.hpp"
#include "../core/model_catalog_data.hpp"
#include "dyn_tools.hpp"
#include "fit_tools.hpp"
#include "studio_tools.hpp"

#include <chrono>

namespace tvb::workbench {

using Clock = std::chrono::steady_clock;

WorkbenchSession::WorkbenchSession() {
  register_builtin_tools();
  register_builtin_workflows();
}

void WorkbenchSession::bind_project(tvb_gui::dao::ProjectDao* dao,
                                    int64_t project_id,
                                    tvb_gui::app::JobManager* jobs) {
  std::lock_guard<std::mutex> lk(ctx_mtx_);
  ctx_.dao = dao;
  ctx_.project_id = project_id;
  ctx_.jobs = jobs;
}

WorkbenchContext WorkbenchSession::context() const {
  std::lock_guard<std::mutex> lk(ctx_mtx_);
  return ctx_;
}

void WorkbenchSession::register_builtin_tools() {
  // Data & Project tools
  register_tool(spec_data_list(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_data_list(c, p);
                });
  register_tool(spec_data_create_kit(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_data_create_kit(c, p);
                });
  register_tool(spec_data_import_file(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_data_import_file(c, p);
                });
  register_tool(spec_data_lesion_connectivity(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_data_lesion_connectivity(c, p);
                });
  register_tool(spec_data_generate_cohort(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_data_generate_cohort(c, p, cancel);
                });
  register_tool(spec_data_download_starter_pack(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_data_download_starter_pack(c, p, cancel);
                });
  register_tool(spec_data_load_tvb_dataset(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_data_load_tvb_dataset(c, p, cancel);
                });

  // Granular Anatomy tools
  register_tool(spec_conn_synthetic(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_conn_synthetic(c, p);
                });
  register_tool(spec_conn_slice(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_conn_slice(c, p);
                });
  register_tool(spec_surface_synthetic(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_surface_synthetic(c, p);
                });
  register_tool(spec_surface_geodesic_coupling(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_surface_geodesic_coupling(c, p);
                });
  register_tool(spec_model_configure(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_model_configure(c, p);
                });
  register_tool(spec_model_custom_expr(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_model_custom_expr(c, p);
                });

  // Dynamical Systems & AUTO-2000 Bifurcation tools
  register_tool(spec_phase_plane_2d(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_phase_plane_2d(c, p);
                });
  register_tool(spec_continue_1d(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_continue_1d(c, p);
                });
  register_tool(spec_continue_codim2(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_continue_codim2(c, p);
                });
  register_tool(spec_prc_and_poincare(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_prc_and_poincare(c, p);
                });

  // Incremental Immutable Mosaic Assembly tools
  register_tool(spec_mosaic_add_subnetwork(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_add_subnetwork(c, p);
                });
  register_tool(spec_mosaic_add_projection(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_add_projection(c, p);
                });
  register_tool(spec_mosaic_add_stimulus(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_add_stimulus(c, p);
                });
  register_tool(spec_mosaic_add_monitor(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_add_monitor(c, p);
                });
  register_tool(spec_mosaic_apply_heterogeneity(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_apply_heterogeneity(c, p);
                });

  // Parameter Space & Feature Pipeline Spec tools
  register_tool(spec_param_space(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_param_space(c, p);
                });
  register_tool(spec_feature_pipeline(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_feature_pipeline(c, p);
                });

  // Simulation & Parameter Sweep tools
  register_tool(spec_mosaic_configure(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_mosaic_configure(c, p);
                });
  register_tool(spec_sim_run_mosaic(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sim_run_mosaic(c, p, cancel);
                });
  register_tool(spec_explore_run_sweep(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_explore_run_sweep(c, p, cancel);
                });

  // Reverse-Mode Adjoint Fitting tools
  register_tool(spec_fit_adjoint(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_fit_adjoint(c, p, cancel);
                });
  register_tool(spec_fit_score_sweep(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_fit_score_sweep(c, p);
                });
  register_tool(spec_fit_bayesian_posterior(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_fit_bayesian_posterior(c, p, cancel);
                });

  // Simulation-Based Inference (SBI / CDE) tools
  register_tool(spec_sbi_sample_bank(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sbi_sample_bank(c, p, cancel);
                });
  register_tool(spec_sbi_train_posterior(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sbi_train_posterior(c, p, cancel);
                });
  register_tool(spec_sbi_calibrate_posterior(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sbi_calibrate_posterior(c, p, cancel);
                });
  register_tool(spec_sbi_infer_observation(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sbi_infer_observation(c, p, cancel);
                });
  register_tool(spec_sbi_batch_cohort_infer(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_sbi_batch_cohort_infer(c, p, cancel);
                });

  // Unified Native Signal & Graph Analyzer, Cohort, 3D Brain & Diff tools
  register_tool(spec_analyze_run(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_analyze_run(c, p);
                });
  register_tool(spec_analyze_batch_cohort(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>* cancel) {
                  return run_analyze_batch_cohort(c, p, cancel);
                });
  register_tool(spec_viz_brain(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_viz_brain(c, p);
                });
  register_tool(spec_compare_diff(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_compare_diff(c, p);
                });
  register_tool(spec_ts_inspect(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_ts_inspect(c, p);
                });
  register_tool(spec_compare_overlay(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_compare_overlay(c, p);
                });
  register_tool(spec_surface_eigenmodes(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_surface_eigenmodes(c, p);
                });
  register_tool(spec_fit_sparse_ec(),
                [](const WorkbenchContext& c, const nlohmann::json& p, const std::atomic<bool>*) {
                  return run_fit_sparse_ec(c, p);
                });
}

void WorkbenchSession::register_builtin_workflows() {
  // 1. Montbrio-Pazo-Roxin (PRX 2015) full bifurcation map
  {
    WorkflowSpec wf;
    wf.id = "workflow.mpr_bifurcation_map";
    wf.title = "Montbrio-Pazo-Roxin Bifurcation Map";
    wf.category = "dynamics";
    wf.description =
        "Reproduces PRX 2015 Fig. 1: exact equilibria & separatrix at (eta=-5, J=15), "
        "1D S-curve continuation in eta, and 2D fold/cusp diagram in (eta, J).";
    const nlohmann::json base_p = {{"tau", 1.0}, {"I", 0.0}, {"Delta", 1.0}, {"J", 15.0}, {"eta", -5.0}};
    wf.steps = {
        {"dyn.phase_plane_2d", "Phase Portrait & Separatrix",
         {{"model", "MontbrioPazoRoxin"}, {"inherit_mosaic", false}, {"params", base_p},
          {"x_min", 0.0}, {"x_max", 3.5}, {"y_min", -3.0}, {"y_max", 2.0},
          {"show_separatrices", true}}},
        {"dyn.continue_1d", "1D Continuation in eta",
         {{"model", "MontbrioPazoRoxin"}, {"inherit_mosaic", false}, {"params", base_p},
          {"param_name", "eta"}, {"p_min", -10.0}, {"p_max", 2.0},
          {"state_var", 0}, {"continue_lc", false}}},
        {"dyn.continue_codim2", "2D Fold & Cusp Map (eta, J)",
         {{"model", "MontbrioPazoRoxin"}, {"inherit_mosaic", false}, {"params", base_p},
          {"param1", "eta"}, {"param2", "J"},
          {"p1_min", -10.0}, {"p1_max", 2.0}, {"p2_min", 0.0}, {"p2_max", 22.0},
          {"seed_type", "LP"}}},
    };
    register_workflow(std::move(wf));
  }

  // 2. Supercritical Hopf portrait + limit-cycle continuation
  {
    WorkflowSpec wf;
    wf.id = "workflow.hopf_portrait_and_lc";
    wf.title = "SupHopf Portrait & Limit-Cycle Continuation";
    wf.category = "dynamics";
    wf.description =
        "Traces SupHopf phase portrait and continues equilibrium + supercritical "
        "Hopf limit-cycle amplitude envelope across bifurcation parameter a.";
    wf.steps = {
        {"dyn.phase_plane_2d", "Oscillatory Phase Portrait (a=0.25)",
         {{"model", "SupHopf"}, {"params", {{"a", 0.25}, {"omega", 1.0}}},
          {"x_min", -1.2}, {"x_max", 1.2}, {"y_min", -1.2}, {"y_max", 1.2},
          {"orbit_seeds", nlohmann::json::array({{0.1, 0.0}, {0.9, 0.0}})}}},
        {"dyn.continue_1d", "1D Equilibrium + Limit-Cycle Branch",
         {{"model", "SupHopf"}, {"params", {{"a", -0.2}, {"omega", 1.0}}},
          {"param_name", "a"}, {"p_min", -0.8}, {"p_max", 0.8},
          {"state_var", 0}, {"continue_lc", true}}},
    };
    register_workflow(std::move(wf));
  }

  // 3. Coarse SIMD sweep warm-start -> reverse-mode adjoint gradient refinement
  {
    WorkflowSpec wf;
    wf.id = "workflow.sweep_to_adjoint_fit";
    wf.title = "Sweep Warm-Start -> Adjoint Fit";
    wf.category = "fit";
    wf.description =
        "Scans parameter space via SIMD sweep, ranks basins under the exact "
        "FitTarget objective, and refines the best candidate via reverse-mode adjoints.";
    wf.steps = {
        {"fit.score_sweep", "Coarse SIMD Sweep Scoring",
         {{"model", "Generic2dOscillator"}, {"param_path", "model.I"},
          {"p_min", -1.0}, {"p_max", 1.0}, {"n_grid", 12}, {"true_val", 0.35}}},
        {"fit.run_adjoint", "Reverse-Mode Adjoint Refinement",
         {{"model", "Generic2dOscillator"}, {"target_kind", "trajectory"},
          {"n_iters", 25}, {"lr", 0.15},
          {"fit_params", nlohmann::json::array({{{"path", "model.I"}, {"init", 0.0}, {"lo", -1.5}, {"hi", 1.5}}})},
          {"true_params", {{"model.I", 0.35}}}}},
    };
    register_workflow(std::move(wf));
  }

  // 4. End-to-end Project Workflow: Simulate Mosaic -> FC -> Fourier PSD -> MSE
  {
    WorkflowSpec wf;
    wf.id = "workflow.simulate_and_analyze";
    wf.title = "Simulate Mosaic -> FC + PSD + MSE";
    wf.category = "simulate";
    wf.description =
        "Runs the active project's Mosaic network and computes Pearson FC, "
        "Welch Fourier PSD, and Costa Multiscale Entropy in one pipeline.";
    wf.steps = {
        {"sim.run_mosaic", "Run Mosaic Simulation", {{"length_ms", 200.0}}},
        {"analyze.run", "Compute Pearson FC", {{"kind", "fc"}}},
        {"analyze.run", "Compute Fourier PSD", {{"kind", "fourier"}}},
        {"analyze.run", "Compute Multiscale Entropy", {{"kind", "mse"}, {"mse_scales", 6}}},
    };
    register_workflow(std::move(wf));
  }

  // 5. Full 4-stage Amortized SBI Pipeline on active project
  {
    WorkflowSpec wf;
    wf.id = "workflow.full_sbi_pipeline";
    wf.title = "Full 4-Stage SBI Pipeline (Sample -> Train -> Calibrate -> Infer)";
    wf.category = "sbi";
    wf.description =
        "Generates a Monte Carlo simulation bank, trains an NSF conditional density "
        "estimator, verifies SBC/HPD calibration, and samples a posterior.";
    wf.steps = {
        {"sbi.sample_bank", "Sample Prior-Predictive Bank", {{"n_sims", 48}, {"length_ms", 60.0}, {"burn_in_ms", 10.0}}},
        {"sbi.train_posterior", "Train NSF Posterior", {{"estimator", "NSF"}, {"n_epochs", 15}}},
        {"sbi.calibrate_posterior", "Calibrate Posterior (SBC/HPD)", {{"n_cal", 10}}},
        {"sbi.infer_observation", "Infer Observation Posterior", {{"n_samples", 300}}},
    };
    register_workflow(std::move(wf));
  }

  // 6. Kit -> Simulate -> Adjoint Fit Recovery inside ProjectDAO
  {
    WorkflowSpec wf;
    wf.id = "workflow.project_sim_and_fit";
    wf.title = "Project Simulate -> Adjoint Parameter Fit";
    wf.category = "fit";
    wf.description =
        "Simulates the active project's MosaicConfig to produce a reference TimeSeries, "
        "then runs DAO-backed reverse-mode adjoint fitting and stores the fitted MosaicConfig.";
    wf.steps = {
        {"sim.run_mosaic", "Simulate Reference TimeSeries", {{"length_ms", 80.0}}},
        {"fit.run_adjoint", "DAO-Backed Adjoint Fit",
         {{"target_kind", "trajectory"}, {"param_path", "coupling_scale"},
          {"n_iters", 20}, {"lr", 0.12}, {"save_fitted_mosaic", true}}},
    };
    register_workflow(std::move(wf));
  }

  // 7. Showcase Granular Workflow: From-Scratch Corticothalamic Sweep
  {
    WorkflowSpec wf;
    wf.id = "workflow.corticothalamic_sweep";
    wf.title = "From-Scratch Corticothalamic Sweep";
    wf.category = "mosaic";
    wf.description =
        "Assemble a 16-region heterogeneous Cortex (MontbrioPazoRoxin) + Thalamus "
        "(Generic2dOscillator) Mosaic from scratch, locate MPR bifurcations in eta, "
        "seed a 2D ParameterSpace (eta x inter0.a), attach a FeaturePipeline, and run a SIMD sweep.";
    wf.steps = {
        {"conn.synthetic", "Synthetic Connectivity (16)",
         {{"n_regions", 16}, {"density", 0.30}, {"speed", 4.0}}},
        {"mosaic.add_subnetwork", "Cortex Subnetwork (MPR 0:12)",
         {{"name", "cortex"}, {"model", "MontbrioPazoRoxin"},
          {"node_start", 0}, {"node_end", 12}, {"dt", 0.5},
          {"intra_a", 0.15}, {"noise_nsig", 0.001}, {"length_ms", 60.0}}},
        {"mosaic.add_subnetwork", "Thalamus Subnetwork (G2D 12:16)",
         {{"name", "thalamus"}, {"model", "Generic2dOscillator"},
          {"node_start", 12}, {"node_end", 16}, {"dt", 0.5},
          {"intra_a", 0.10}, {"noise_nsig", 0.001}, {"length_ms", 60.0}}},
        {"mosaic.add_projection", "Cortex -> Thalamus Projection",
         {{"name", "c2t"}, {"src_subnet", 0}, {"tgt_subnet", 1},
          {"coupling_a", 0.05}, {"scale", 1.0}}},
        {"dyn.continue_1d", "1D Bifurcation Continuation (MPR eta)",
         {{"subnet_idx", 0}, {"param_name", "eta"}, {"p_min", -10.0}, {"p_max", 2.0},
          {"continue_lc", false}}},
        {"param.space", "Parameter Space (eta x inter0.a)",
         {{"seed_from_dyn", true}, {"axis0_key", ""}, {"axis0_steps", 3},
          {"axis1_key", "inter0.a"}, {"axis1_lo", 0.0}, {"axis1_hi", 0.5}, {"axis1_steps", 3}}},
        {"feature.pipeline", "Feature Pipeline",
         {{"burn_in_ms", 10.0}, {"feat_mean", true}, {"feat_std", true},
          {"feat_rms", true}, {"feat_avg_power", true}, {"display_metric", "rms"}}},
        {"explore.run_sweep", "Run 2D Corticothalamic Sweep",
         {{"length_ms", 60.0}}},
    };
    register_workflow(std::move(wf));
  }

  // 8. Bayesian Posterior Inference (Laplace / Pathfinder / NUTS)
  {
    WorkflowSpec wf;
    wf.id = "workflow.bayesian_posterior_fit";
    wf.title = "Bayesian Posterior Fit (Laplace -> Pathfinder)";
    wf.category = "fit";
    wf.description =
        "Infer model parameters with full uncertainty quantification using TVB's pure-C++17 "
        "Stan-derived Laplace approximation and multi-path Pathfinder variational inference.";
    wf.steps = {
        {"fit.bayesian_posterior", "Laplace Posterior Approximation",
         {{"model", "Generic2dOscillator"}, {"method", "Laplace"},
          {"target_kind", "trajectory"}, {"param0_key", "model.a"},
          {"param1_key", "coupling_scale"}, {"prior_sigma", 1.5},
          {"n_draws", 80}, {"max_iters", 30}, {"seed", 42}}},
        {"fit.bayesian_posterior", "Pathfinder Variational Posterior",
         {{"model", "Generic2dOscillator"}, {"method", "Pathfinder"},
          {"target_kind", "trajectory"}, {"param0_key", "model.a"},
          {"param1_key", "coupling_scale"}, {"prior_sigma", 1.5},
          {"n_draws", 80}, {"n_chains", 3}, {"max_iters", 30}, {"seed", 43}}},
    };
    register_workflow(std::move(wf));
  }

  // 9. Heterogeneous Cortical Hierarchy Simulation + Synchrony & Complexity
  {
    WorkflowSpec wf;
    wf.id = "workflow.heterogeneous_hierarchy_sim";
    wf.title = "Heterogeneous Hierarchy Sim -> Kuramoto + Complexity";
    wf.category = "mosaic";
    wf.description =
        "Build a synthetic connectome, configure axonal conduction speed & delays, apply a "
        "cortical hierarchy parameter gradient, simulate, and quantify Kuramoto metastability "
        "and LZc/PCIst spatiotemporal complexity.";
    wf.steps = {
        {"conn.synthetic", "Synthetic Connectivity (16)",
         {{"n_regions", 16}, {"density", 0.35}, {"speed", 4.0}}},
        {"mosaic.configure", "Configure Delayed Network",
         {{"model", "Generic2dOscillator"}, {"coupling", 0.12}, {"noise", 0.002},
          {"conduction_speed", 4.0}, {"enable_delays", true}, {"length_ms", 160.0}}},
        {"mosaic.apply_heterogeneity", "Apply Hierarchy Gradient (model.I)",
         {{"subnet_idx", 0}, {"param_name", "I"}, {"gradient_source", "CorticalHierarchyProxy"},
          {"use_model_default_base", true}, {"gradient_scale", 0.25}}},
        {"sim.run_mosaic", "Run Heterogeneous Simulation",
         {{"length_ms", 160.0}}},
        {"analyze.run", "Kuramoto Synchrony & Metastability",
         {{"kind", "kuramoto"}}},
        {"analyze.run", "Evoked Complexity (LZc / PCIst)",
         {{"kind", "complexity"}}},
    };
    register_workflow(std::move(wf));
  }

  // 10. Wave 3: Multimodal Stimulation + BOLD & Auto-Leadfield EEG Pipeline
  {
    WorkflowSpec wf;
    wf.id = "workflow.multimodal_stim_bold_eeg";
    wf.title = "Stimulus -> Multimodal BOLD + EEG Pipeline";
    wf.category = "mosaic";
    wf.description =
        "Build a synthetic connectome, configure a DoubleGaussian evoked stimulus, attach "
        "auto-synthesized EEG leadfield + Balloon-Windkessel BOLD monitors, simulate, and "
        "inspect the resulting waveforms.";
    wf.steps = {
        {"conn.synthetic", "Synthetic Connectivity (12)",
         {{"n_regions", 12}, {"density", 0.35}, {"speed", 4.0}}},
        {"mosaic.configure", "Configure Network (200ms)",
         {{"model", "Generic2dOscillator"}, {"coupling", 0.14}, {"noise", 0.002},
          {"length_ms", 200.0}}},
        {"mosaic.add_stimulus", "Add DoubleGaussian Stimulus",
         {{"subnet_idx", 0}, {"kind", "DoubleGaussian"}, {"amp", 0.8},
          {"onset", 50.0}, {"sigma_ms", 12.0}, {"amp2", 0.3}, {"target_nodes", "0,1,2"}}},
        {"mosaic.add_monitor", "Add Auto-Leadfield EEG Monitor",
         {{"kind", "EEG"}, {"period", 10.0}, {"auto_leadfield", true}, {"n_sensors", 12}}},
        {"mosaic.add_monitor", "Add Balloon-Windkessel BOLD Monitor",
         {{"kind", "BalloonWindkessel"}, {"period", 20.0}, {"bw_drive_scale", 0.8}}},
        {"sim.run_mosaic", "Run Multimodal Simulation",
         {{"length_ms", 200.0}}},
        {"ts.inspect", "Inspect Evoked TimeSeries",
         {{"view_mode", "Stacked"}, {"max_channels", 8}, {"zscore", true}}},
    };
    register_workflow(std::move(wf));
  }
}

void WorkbenchSession::register_tool(ToolSpec spec, ToolFn fn) {
  const auto it = tool_index_.find(spec.id);
  if (it != tool_index_.end()) {
    tool_specs_[it->second] = std::move(spec);
    tool_fns_[it->second] = std::move(fn);
    return;
  }
  const size_t idx = tool_specs_.size();
  tool_index_[spec.id] = idx;
  tool_specs_.push_back(std::move(spec));
  tool_fns_.push_back(std::move(fn));
}

void WorkbenchSession::register_workflow(WorkflowSpec spec) {
  const auto it = workflow_index_.find(spec.id);
  if (it != workflow_index_.end()) {
    workflow_specs_[it->second] = std::move(spec);
    return;
  }
  const size_t idx = workflow_specs_.size();
  workflow_index_[spec.id] = idx;
  workflow_specs_.push_back(std::move(spec));
}

std::vector<ToolSpec> WorkbenchSession::list_tools(const std::string& category_filter) const {
  const auto dyn_models = tvb_gui::all_model_catalog_names();
  std::vector<ToolSpec> out;
  for (auto s : tool_specs_) {
    if (!category_filter.empty() && category_filter != "all" && s.category != category_filter) {
      continue;
    }
    for (auto& p : s.params) {
      if (p.kind == ParamKind::Enum && p.name == "model") {
        for (const auto& mn : dyn_models) {
          if (std::find(p.enum_choices.begin(), p.enum_choices.end(), mn) == p.enum_choices.end()) {
            p.enum_choices.push_back(mn);
          }
        }
      }
    }
    out.push_back(std::move(s));
  }
  return out;
}

std::vector<WorkflowSpec> WorkbenchSession::list_workflows(const std::string& category_filter) const {
  if (category_filter.empty() || category_filter == "all") return workflow_specs_;
  std::vector<WorkflowSpec> out;
  for (const auto& w : workflow_specs_) {
    if (w.category == category_filter) out.push_back(w);
  }
  return out;
}

const ToolSpec* WorkbenchSession::find_tool(const std::string& tool_id) const {
  const auto it = tool_index_.find(tool_id);
  return (it == tool_index_.end()) ? nullptr : &tool_specs_[it->second];
}

const WorkflowSpec* WorkbenchSession::find_workflow(const std::string& workflow_id) const {
  const auto it = workflow_index_.find(workflow_id);
  return (it == workflow_index_.end()) ? nullptr : &workflow_specs_[it->second];
}

ToolResult WorkbenchSession::invoke_tool(const std::string& tool_id,
                                         const nlohmann::json& params,
                                         const std::atomic<bool>* cancel_flag) const {
  const auto it = tool_index_.find(tool_id);
  if (it == tool_index_.end()) {
    ToolResult err;
    err.ok = false;
    err.tool_id = tool_id;
    err.error = "Unknown workbench tool '" + tool_id + "'";
    return err;
  }
  const WorkbenchContext c = context();
  return tool_fns_[it->second](c, params.is_object() ? params : nlohmann::json::object(), cancel_flag);
}

WorkflowResult WorkbenchSession::run_workflow(const std::string& workflow_id,
                                              const nlohmann::json& overrides,
                                              const std::atomic<bool>* cancel_flag) const {
  const auto t0 = Clock::now();
  WorkflowResult wr;
  wr.workflow_id = workflow_id;
  const WorkflowSpec* wf = find_workflow(workflow_id);
  if (!wf) {
    wr.ok = false;
    wr.error = "Unknown workbench workflow '" + workflow_id + "'";
    return wr;
  }

  // Carry forward newly created GIDs / best sweep values cleanly across steps
  nlohmann::json carry = nlohmann::json::object();

  for (size_t i = 0; i < wf->steps.size(); ++i) {
    if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
      wr.ok = false;
      wr.error = "Workflow cancelled";
      break;
    }
    const auto& step = wf->steps[i];
    nlohmann::json p = step.default_params;
    if (overrides.is_object()) {
      const std::string idx_key = std::to_string(i);
      if (overrides.contains(idx_key) && overrides[idx_key].is_object()) {
        p.update(overrides[idx_key]);
      } else if (overrides.contains(step.tool_id) && overrides[step.tool_id].is_object()) {
        p.update(overrides[step.tool_id]);
      }
    }

    // Automatic inter-step GID, JSON spec artifact, & warm-start handoff
    auto pass_if_empty = [&](const char* dst_key, const char* carry_key) {
      if (carry.contains(carry_key) && carry[carry_key].is_string() &&
          (!p.contains(dst_key) || !p[dst_key].is_string() || p[dst_key].get<std::string>().empty())) {
        p[dst_key] = carry[carry_key];
      }
    };
    auto pass_obj_if_unset = [&](const char* dst_key, const char* carry_key) {
      if (carry.contains(carry_key) && carry[carry_key].is_object() &&
          (!p.contains(dst_key) || !p[dst_key].is_object())) {
        p[dst_key] = carry[carry_key];
      }
    };
    if (step.tool_id == "conn.slice" || step.tool_id == "surface.synthetic") {
      pass_if_empty("conn_gid", "conn_gid");
    } else if (step.tool_id == "mosaic.add_subnetwork") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
      pass_if_empty("conn_gid", "conn_gid");
      pass_obj_if_unset("dyn_range", "dynamics_range");
    } else if (step.tool_id == "mosaic.add_projection" || step.tool_id == "mosaic.add_stimulus" ||
               step.tool_id == "mosaic.add_monitor") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
    } else if (step.tool_id == "dyn.phase_plane_2d" || step.tool_id == "dyn.continue_1d" ||
               step.tool_id == "dyn.continue_codim2") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
    } else if (step.tool_id == "param.space") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
      pass_obj_if_unset("dyn_range", "dynamics_range");
    } else if (step.tool_id == "sim.run_mosaic") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
      pass_if_empty("conn_gid", "conn_gid");
    } else if (step.tool_id == "explore.run_sweep" || step.tool_id == "sbi.sample_bank") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
      pass_if_empty("conn_gid", "conn_gid");
      pass_obj_if_unset("param_space", "parameter_space");
      pass_obj_if_unset("feature_pipeline", "feature_pipeline");
    } else if (step.tool_id == "analyze.run") {
      pass_if_empty("ts_gid", "ts_gid");
      pass_if_empty("conn_gid", "conn_gid");
    } else if (step.tool_id == "sbi.train_posterior") {
      pass_if_empty("bank_gid", "bank_gid");
    } else if (step.tool_id == "sbi.calibrate_posterior" || step.tool_id == "sbi.infer_observation") {
      pass_if_empty("posterior_gid", "posterior_gid");
      pass_if_empty("bank_gid", "bank_gid");
    } else if (step.tool_id == "fit.run_adjoint") {
      pass_if_empty("mosaic_gid", "mosaic_gid");
      pass_if_empty("target_ts_gid", "ts_gid");
      pass_obj_if_unset("param_space", "parameter_space");
      pass_obj_if_unset("warm_start", "fit_warm_start");
      if (carry.contains("best_value") && carry.contains("param_path") &&
          p.contains("fit_params") && p["fit_params"].is_array()) {
        const std::string bpath = carry["param_path"].get<std::string>();
        const double bval = carry["best_value"].get<double>();
        for (auto& fp : p["fit_params"]) {
          if (fp.value("path", std::string()) == bpath) fp["init"] = bval;
        }
      }
    }

    ToolResult sr = invoke_tool(step.tool_id, p, cancel_flag);
    for (const auto& sc : sr.scenes) wr.scenes.push_back(sc);
    for (size_t gi = 0; gi < sr.created_gids.size(); ++gi) {
      wr.created_gids.push_back(sr.created_gids[gi]);
      wr.created_types.push_back(gi < sr.created_types.size() ? sr.created_types[gi] : std::string("Unknown"));
    }

    if (sr.payload.is_object()) {
      for (auto it = sr.payload.begin(); it != sr.payload.end(); ++it) {
        carry[it.key()] = it.value();
      }
    }

    const bool step_ok = sr.ok;
    const std::string step_err = sr.error;
    wr.step_results.push_back(std::move(sr));
    if (!step_ok) {
      wr.ok = false;
      wr.error = "Step '" + step.label + "' failed: " + step_err;
      wr.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return wr;
    }
  }

  wr.ok = true;
  wr.summary = wf->title + ": completed " + std::to_string(wr.step_results.size()) + " step(s)";
  wr.payload = std::move(carry);
  wr.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return wr;
}

bool WorkbenchSession::enqueue_tool(const std::string& tool_id, const nlohmann::json& params) {
  const ToolSpec* spec = find_tool(tool_id);
  if (!spec) return false;
  const WorkbenchContext c = context();
  if (!c.jobs) {
    ToolResult r = invoke_tool(tool_id, params);
    std::lock_guard<std::mutex> lk(completed_mtx_);
    completed_tools_.push_back(std::move(r));
    return true;
  }

  const std::string title = spec->title;
  return c.jobs->launch_generic_task(
      tvb_gui::app::JobKind::Analyzer, title,
      [this, tool_id, params, title, proj_id = c.project_id](const std::atomic<bool>& cancel) {
        ToolResult r = this->invoke_tool(tool_id, params, &cancel);
        tvb_gui::app::JobCompletionEvent ev;
        ev.kind = tvb_gui::app::JobKind::Analyzer;
        ev.project_id = proj_id;
        ev.title = title;
        ev.success = r.ok;
        ev.cancelled = cancel.load(std::memory_order_relaxed);
        ev.message = r.ok ? r.summary : r.error;
        ev.created_gids = r.created_gids;
        ev.created_types = r.created_types;
        {
          std::lock_guard<std::mutex> lk(completed_mtx_);
          completed_tools_.push_back(std::move(r));
        }
        return ev;
      },
      1.0, title, c.project_id);
}

bool WorkbenchSession::enqueue_workflow(const std::string& workflow_id, const nlohmann::json& overrides) {
  const WorkflowSpec* wf = find_workflow(workflow_id);
  if (!wf) return false;
  const WorkbenchContext c = context();
  if (!c.jobs) {
    WorkflowResult wr = run_workflow(workflow_id, overrides);
    std::lock_guard<std::mutex> lk(completed_mtx_);
    completed_workflows_.push_back(std::move(wr));
    return true;
  }

  const std::string title = wf->title;
  return c.jobs->launch_generic_task(
      tvb_gui::app::JobKind::Analyzer, title,
      [this, workflow_id, overrides, title, proj_id = c.project_id](const std::atomic<bool>& cancel) {
        WorkflowResult wr = this->run_workflow(workflow_id, overrides, &cancel);
        tvb_gui::app::JobCompletionEvent ev;
        ev.kind = tvb_gui::app::JobKind::Analyzer;
        ev.project_id = proj_id;
        ev.title = title;
        ev.success = wr.ok;
        ev.cancelled = cancel.load(std::memory_order_relaxed);
        ev.message = wr.ok ? wr.summary : wr.error;
        ev.created_gids = wr.created_gids;
        ev.created_types = wr.created_types;
        {
          std::lock_guard<std::mutex> lk(completed_mtx_);
          completed_workflows_.push_back(std::move(wr));
        }
        return ev;
      },
      static_cast<double>(std::max<size_t>(1u, wf->steps.size())), title, c.project_id);
}

std::vector<ToolResult> WorkbenchSession::poll_completed_tools() {
  std::lock_guard<std::mutex> lk(completed_mtx_);
  std::vector<ToolResult> out;
  out.swap(completed_tools_);
  return out;
}

std::vector<WorkflowResult> WorkbenchSession::poll_completed_workflows() {
  std::lock_guard<std::mutex> lk(completed_mtx_);
  std::vector<WorkflowResult> out;
  out.swap(completed_workflows_);
  return out;
}

std::string WorkbenchSession::list_tools_json(const std::string& category_filter) const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& s : list_tools(category_filter)) arr.push_back(to_json(s));
  return arr.dump();
}

std::string WorkbenchSession::list_workflows_json(const std::string& category_filter) const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& w : list_workflows(category_filter)) arr.push_back(to_json(w));
  return arr.dump();
}

std::string WorkbenchSession::invoke_tool_json(const std::string& tool_id,
                                               const std::string& params_json,
                                               const std::atomic<bool>* cancel_flag) const {
  try {
    nlohmann::json p = params_json.empty() ? nlohmann::json::object()
                                           : nlohmann::json::parse(params_json);
    return to_json(invoke_tool(tool_id, p, cancel_flag)).dump();
  } catch (const std::exception& e) {
    ToolResult err;
    err.ok = false;
    err.tool_id = tool_id;
    err.error = std::string("JSON parse error: ") + e.what();
    return to_json(err).dump();
  }
}

std::string WorkbenchSession::run_workflow_json(const std::string& workflow_id,
                                                const std::string& overrides_json,
                                                const std::atomic<bool>* cancel_flag) const {
  try {
    nlohmann::json p = overrides_json.empty() ? nlohmann::json::object()
                                              : nlohmann::json::parse(overrides_json);
    return to_json(run_workflow(workflow_id, p, cancel_flag)).dump();
  } catch (const std::exception& e) {
    WorkflowResult err;
    err.ok = false;
    err.workflow_id = workflow_id;
    err.error = std::string("JSON parse error: ") + e.what();
    return to_json(err).dump();
  }
}

WorkbenchSession& default_workbench() {
  static WorkbenchSession instance;
  return instance;
}

}  // namespace tvb::workbench
