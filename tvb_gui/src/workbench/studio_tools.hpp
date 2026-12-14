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

ToolResult run_data_list(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_create_kit(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_import_file(const WorkbenchContext& ctx, const nlohmann::json& params);
ToolResult run_data_lesion_connectivity(const WorkbenchContext& ctx, const nlohmann::json& params);

// Simulation & Exploration tools
ToolSpec spec_sim_run_mosaic();
ToolSpec spec_explore_run_sweep();

ToolResult run_sim_run_mosaic(const WorkbenchContext& ctx, const nlohmann::json& params,
                              const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_explore_run_sweep(const WorkbenchContext& ctx, const nlohmann::json& params,
                                 const std::atomic<bool>* cancel_flag = nullptr);

// Simulation-Based Inference tools
ToolSpec spec_sbi_sample_bank();
ToolSpec spec_sbi_train_posterior();
ToolSpec spec_sbi_calibrate_posterior();
ToolSpec spec_sbi_infer_observation();

ToolResult run_sbi_sample_bank(const WorkbenchContext& ctx, const nlohmann::json& params,
                               const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_train_posterior(const WorkbenchContext& ctx, const nlohmann::json& params,
                                   const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_calibrate_posterior(const WorkbenchContext& ctx, const nlohmann::json& params,
                                       const std::atomic<bool>* cancel_flag = nullptr);
ToolResult run_sbi_infer_observation(const WorkbenchContext& ctx, const nlohmann::json& params,
                                     const std::atomic<bool>* cancel_flag = nullptr);

// Unified Native Analyzer tool (FC, FCD, XCorr, Fourier PSD, Coherence, Wavelet, PCA, MSE, Graph)
ToolSpec spec_analyze_run();
ToolResult run_analyze_run(const WorkbenchContext& ctx, const nlohmann::json& params);

}  // namespace tvb::workbench
