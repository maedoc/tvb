// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#include "../core/datatypes.hpp"
#include "../dao/project_dao.hpp"
#include "../io/data_downloader.hpp"

namespace tvb_gui {
namespace app {

enum class JobKind {
  Idle,
  SingleSimulation,
  ParameterSweep,
  MonteCarloBank,
  CdeTraining,
  Calibration,
  Inference,
  Analyzer,
  Download,
  CohortBatch,
};

struct SweepJobSpec {
  MosaicConfigData mosaic;
  ConnectivityData conn;
  std::optional<SurfaceData> surf;
  std::optional<RegionMappingData> rm;
  std::optional<ProjectionMatrixData> proj;
  std::optional<SensorsData> sensors;
  std::vector<PseSweepAxis> axes;
  std::vector<SweepTargetInfo> axis_targets;
  std::vector<std::string> inputs;
  int simd_width = 0;  // 0 = auto (ISA/grid-aware)
  int n_threads = 0;   // 0 = auto (hardware_concurrency / P-core aware)
};

struct MonteCarloJobSpec {
  MosaicConfigData mosaic;
  ConnectivityData conn;
  std::optional<SurfaceData> surf;
  std::optional<RegionMappingData> rm;
  std::optional<ProjectionMatrixData> proj;
  std::optional<SensorsData> sensors;
  tvb::infer::ProductPrior prior;
  std::vector<tvb::infer::McOverrideTarget> targets;
  std::vector<std::string> param_names;
  std::vector<std::string> feature_names;
  double burn_in_ms = 200.0;
  int64_t n_sims = 256;
  uint64_t master_seed = 42u;
  uint64_t noise_seed = 1337u;
  int monitor_idx = 0;
  std::string bank_title = "SimulationBank";
  std::string prior_spec_json = "{}";
  std::string feature_config_json = "{}";
  std::vector<std::string> inputs;
  int simd_width = 0;  // 0 = auto
  int n_threads = 0;   // 0 = auto
};

struct TrainPosteriorJobSpec {
  SimulationBankData bank;
  tvb::cde::CdeKind cde_kind = tvb::cde::CdeKind::NSF;
  tvb::infer::EstimatorParams est_params;
  tvb::cde::TrainConfig train_cfg;
  std::string estimator_name = "NSF";
  std::string title = "AmortizedPosterior";
  std::vector<std::string> inputs;
};

struct CalibrationJobSpec {
  AmortizedPosteriorData posterior;
  SimulationBankData heldout_or_bank;
  int64_t n_cal = 64;
  int64_t n_post_samples = 250;
  uint64_t seed = 99u;
  std::vector<std::string> inputs;
};

struct InferenceJobSpec {
  AmortizedPosteriorData posterior;
  std::vector<double> x_obs;
  std::vector<double> ground_truth_theta;  // optional synthetic verification
  std::string simulator_gid;
  int64_t n_samples = 1000;
  uint64_t seed = 123u;
  std::string title = "PosteriorResult";
  std::vector<std::string> inputs;
};

struct LivePreviewSnapshot {
  std::vector<float> trace_samples;  // decimated [T_prev x C_prev]
  int n_time = 0;
  int n_chan = 0;
  double dt_ms = 1.0;
  int64_t sim_valid = 0;
  int64_t sim_attempted = 0;
  std::vector<std::string> labels;
};

struct JobCompletionEvent {
  bool success = false;
  bool cancelled = false;
  JobKind kind = JobKind::Idle;
  std::string title;
  std::string message;
  std::vector<std::string> created_gids;
  std::vector<std::string> created_types;
};

class JobManager {
 public:
  JobManager() = default;
  ~JobManager();

  JobManager(const JobManager&) = delete;
  JobManager& operator=(const JobManager&) = delete;

  bool is_busy() const { return running_.load(); }
  JobKind active_kind() const { return active_kind_.load(); }
  double progress_01() const { return progress_01_.load(); }
  std::string status_text() const;
  double elapsed_seconds() const;
  void request_cancel();
  void wait();

  LivePreviewSnapshot live_snapshot() const;
  std::vector<JobCompletionEvent> poll_completed();

  bool launch_single_simulation(dao::ProjectDao& dao, int64_t project_id,
                                const MosaicConfigData& mosaic,
                                const ConnectivityData& conn,
                                const SurfaceData* surf = nullptr,
                                const RegionMappingData* rm = nullptr,
                                const ProjectionMatrixData* proj = nullptr,
                                const SensorsData* sensors = nullptr,
                                const std::vector<std::string>& inputs = {});

  bool launch_parameter_sweep(dao::ProjectDao& dao, int64_t project_id,
                              SweepJobSpec spec);

  bool launch_monte_carlo_bank(dao::ProjectDao& dao, int64_t project_id,
                               MonteCarloJobSpec spec);

  bool launch_cde_training(dao::ProjectDao& dao, int64_t project_id,
                           TrainPosteriorJobSpec spec);

  bool launch_calibration(dao::ProjectDao& dao, int64_t project_id,
                          CalibrationJobSpec spec);

  bool launch_inference(dao::ProjectDao& dao, int64_t project_id,
                        InferenceJobSpec spec);

  bool launch_download_starter_pack(dao::ProjectDao& dao, int64_t project_id);

  bool launch_download_item(dao::ProjectDao& dao, int64_t project_id,
                            const io::CatalogDataset& item);

  bool launch_synthetic_cohort_generation(dao::ProjectDao& dao, int64_t project_id,
                                          int n_subjects, const std::string& cohort_tag,
                                          double sim_length_ms = 80.0);

  bool launch_cohort_directory_import(dao::ProjectDao& dao, int64_t project_id,
                                      const std::string& dir_path,
                                      const std::string& cohort_tag);

  bool launch_cohort_analyzer(dao::ProjectDao& dao, int64_t project_id,
                              const std::vector<std::string>& ts_gids,
                              int analyzer_idx, int fcd_win = 20, int fcd_step = 4,
                              int max_lag = 20);

  bool launch_cohort_inference(dao::ProjectDao& dao, int64_t project_id,
                               const AmortizedPosteriorData& posterior,
                               const std::vector<std::string>& ts_gids,
                               int64_t n_samples = 400, double burn_in_ms = 20.0,
                               const ConnectivityData* fallback_conn = nullptr);

  bool launch_generic_task(JobKind kind, const std::string& label,
                           std::function<JobCompletionEvent(const std::atomic<bool>&)> task);

 private:
  std::atomic<bool> running_{false};
  std::atomic<bool> cancel_requested_{false};
  std::atomic<double> progress_01_{0.0};
  std::atomic<JobKind> active_kind_{JobKind::Idle};
  std::chrono::steady_clock::time_point started_at_;

  mutable std::mutex state_mutex_;
  std::string status_text_ = "IDLE";
  LivePreviewSnapshot snapshot_;
  std::vector<JobCompletionEvent> completed_;
  std::thread worker_;

  void join_previous();
  void set_status(const std::string& s, double prog);
  void push_completed(JobCompletionEvent ev);
};

// P0#2: SBI prior round-trip + analytical prior-std helpers.
//
// serialize/deserialize a ProductPrior via a versioned JSON representation so the
// true Stage-1 prior (Normal / TruncatedNormal / LogNormal / Gamma / BoxUniform)
// survives bank persistence instead of being silently replaced by a fabricated
// BoxUniform built from observed theta support.
std::string serialize_product_prior_json(const tvb::infer::ProductPrior& prior);
std::optional<tvb::infer::ProductPrior> deserialize_product_prior_json(
    const std::string& json_str, int expected_dim);
// Exact standard deviation of a 1-D prior per PriorKind (BoxUniform:
// (high-low)/sqrt(12); Normal: sigma; Gamma: sqrt(alpha)/beta; LogNormal:
// sqrt((exp(s^2)-1)exp(2mu+s^2)); TruncatedNormal: truncated-normal variance).
double analytical_prior_std(const tvb::infer::PriorSpec1D& sp);

}  // namespace app
}  // namespace tvb_gui
