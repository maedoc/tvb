#pragma once
// Unified Workbench Tools for Data/Project, Simulation, Parameter Sweeps,
// SBI (Sample/Train/Calibrate/Infer), and all 9 Native Analyzers — bound to
// ProjectDAO + JobManager and emitting frontend-agnostic Plot2DScene outputs.

#include "workbench_types.hpp"

#include <atomic>

namespace tvb::workbench {

// Data & Project tools
ToolSpec spec_data_list();
ToolSpec spec_data_create_kit();
ToolSpec spec_data_import_file();
ToolSpec spec_data_lesion_connectivity();
ToolSpec spec_data_generate_cohort();
ToolSpec spec_data_download_starter_pack();
ToolSpec spec_data_load_tvb_dataset();

ToolResult run_data_list(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_create_kit(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_import_file(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_lesion_connectivity(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_generate_cohort(const WorkbenchContext& ctx, const nlohmann::json& params,
                                    const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_data_download_starter_pack(const WorkbenchContext& ctx, const nlohmann::json& params,
                                          const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_data_load_tvb_dataset(const WorkbenchContext& ctx, const nlohmann::json& params,
                                     const std::atomic<bool>* cancel_flag = nullptr);

// Granular Anatomy & Neural Mass Regime tools
ToolSpec spec_conn_synthetic();
ToolSpec spec_conn_slice();
ToolSpec spec_surface_synthetic();
ToolSpec spec_surface_geodesic_coupling();
ToolSpec spec_model_configure();

ToolResult run_conn_synthetic(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_conn_slice(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_surface_synthetic(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_surface_geodesic_coupling(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_model_configure(const WorkbenchContext& ctx, const nlohmann::json& params);

// Incremental Immutable Mosaic Assembly tools
ToolSpec spec_mosaic_add_subnetwork();
ToolSpec spec_mosaic_add_projection();
ToolSpec spec_mosaic_add_stimulus();
ToolSpec spec_mosaic_add_monitor();
ToolSpec spec_mosaic_apply_heterogeneity();

ToolResult run_mosaic_add_subnetwork(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_mosaic_add_projection(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_mosaic_add_stimulus(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_mosaic_add_monitor(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_mosaic_apply_heterogeneity(const WorkbenchContext& ctx, const nlohmann::json& params);

// Parameter Space & Feature Pipeline Spec tools
ToolSpec spec_param_space();
ToolSpec spec_feature_pipeline();

ToolResult run_param_space(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_feature_pipeline(const WorkbenchContext& ctx, const nlohmann::json& params);

// Simulation & Exploration tools
ToolSpec spec_mosaic_configure();
ToolSpec spec_sim_run_mosaic();
ToolSpec spec_explore_run_sweep();

ToolResult run_mosaic_configure(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_sim_run_mosaic(const WorkbenchContext& ctx, const nlohmann::json& params,
                              const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_explore_run_sweep(const WorkbenchContext& ctx, const nlohmann::json& params,
                                 const std::atomic<bool>* cancel_flag = nullptr);

// Simulation-Based Inference tools
ToolSpec spec_sbi_sample_bank();
ToolSpec spec_sbi_train_posterior();
ToolSpec spec_sbi_calibrate_posterior();
ToolSpec spec_sbi_infer_observation();
ToolSpec spec_sbi_batch_cohort_infer();

ToolResult run_sbi_sample_bank(const WorkbenchContext& ctx, const nlohmann::json& params,
                               const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_train_posterior(const WorkbenchContext& ctx, const nlohmann::json& params,
                                   const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_calibrate_posterior(const WorkbenchContext& ctx, const nlohmann::json& params,
                                       const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_infer_observation(const WorkbenchContext& ctx, const nlohmann::json& params,
                                     const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_batch_cohort_infer(const WorkbenchContext& ctx, const nlohmann::json& params,
                                      const std::atomic<bool>* cancel_flag = nullptr);

// Unified Native Analyzer & Comparison & Visualization tools
ToolSpec spec_analyze_run();
ToolSpec spec_analyze_batch_cohort();
ToolSpec spec_viz_brain();
ToolSpec spec_compare_diff();
ToolSpec spec_ts_inspect();
ToolSpec spec_compare_overlay();

ToolResult run_analyze_run(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_analyze_batch_cohort(const WorkbenchContext& ctx, const nlohmann::json& params,
                                    const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_viz_brain(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_compare_diff(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_ts_inspect(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_compare_overlay(const WorkbenchContext& ctx, const nlohmann::json& params);

// Wave 3 (P2-P3): Geometric Eigenmodes & Sparse Effective Connectivity
ToolSpec spec_surface_eigenmodes();
ToolSpec spec_fit_sparse_ec();
ToolResult run_surface_eigenmodes(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_fit_sparse_ec(const WorkbenchContext& ctx, const nlohmann::json& params);

}  // namespace tvb::workbench
