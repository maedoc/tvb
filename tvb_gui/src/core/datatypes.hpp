// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model_catalog_data.hpp"
#include "neotraits.hpp"
#include <tvb/sim/tvb_compiled_network.hpp>
#include <tvb/core/tvb_enums.hpp>
#include <tvb/sbi/tvb_infer.hpp>
#include <tvb/sim/tvb_ir_specs.hpp>
#include <tvb/sbi/tvb_mc_sampler.hpp>
#include <tvb/sim/tvb_monitor_plan.hpp>

namespace tvb_gui {

// ---------------------------------------------------------------------------
// 1. Structural & Anatomical Datatypes
// ---------------------------------------------------------------------------

struct ConnectivityData : public HasTraits {
  int64_t number_of_regions = 0;
  int64_t number_of_connections = 0;
  bool undirected = false;
  double speed = 3.0;
  std::string parent_connectivity;

  std::vector<double> weights;        // [N * N] row-major
  std::vector<double> tract_lengths;  // [N * N] row-major
  std::vector<double> centres;        // [N * 3]
  std::vector<double> orientations;   // [N * 3]
  std::vector<double> areas;          // [N]
  std::vector<uint8_t> cortical;      // [N]
  std::vector<uint8_t> hemispheres;   // [N] (0 = LH, 1 = RH)
  std::vector<std::string> region_labels;
  std::string saved_selection_json = "[]";

  std::string type_name() const override { return "Connectivity"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.connectivity_h5.ConnectivityH5";
  }
  std::string db_index_class() const override { return "ConnectivityIndex"; }

  void configure();
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;

  std::vector<double> node_in_strengths() const;
  std::vector<double> node_out_strengths() const;
  std::vector<double> tril_weights() const;

  static ConnectivityData make_synthetic_test(int n_regions = 8, double scale = 0.25);
};

struct SurfaceData : public HasTraits {
  std::string surface_type = "Cortical Surface";
  bool zero_based_triangles = true;
  bool bi_hemispheric = false;
  bool valid_for_simulations = true;
  double edge_min_length = 0.0;
  double edge_mean_length = 0.0;
  double edge_max_length = 0.0;

  int64_t number_of_vertices = 0;
  int64_t number_of_triangles = 0;
  int64_t number_of_edges = 0;

  std::vector<double> vertices;          // [V * 3]
  std::vector<int64_t> triangles;        // [T * 3]
  std::vector<double> vertex_normals;    // [V * 3]
  std::vector<double> triangle_normals;  // [T * 3]
  std::vector<uint8_t> hemisphere_mask;  // [V]

  std::string type_name() const override { return "Surface"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.surface_h5.SurfaceH5";
  }
  std::string db_index_class() const override { return "SurfaceIndex"; }

  void configure();
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;

  static SurfaceData make_synthetic_sphere(int n_lat = 10, int n_lon = 16,
                                           double radius = 65.0);
};

struct RegionMappingData : public HasTraits {
  std::vector<int64_t> array_data;  // [V] -> [0, N_regions)
  Uuid connectivity_gid = Uuid::null();
  Uuid surface_gid = Uuid::null();

  std::string type_name() const override { return "RegionMapping"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.region_mapping_h5.RegionMappingH5";
  }
  std::string db_index_class() const override { return "RegionMappingIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct SensorsData : public HasTraits {
  std::string sensors_type = "EEG";  // "EEG", "MEG", "INTERNAL"
  bool has_orientation = false;
  int64_t number_of_sensors = 0;
  std::vector<std::string> labels;
  std::vector<double> locations;     // [S * 3]
  std::vector<double> orientations;  // [S * 3]
  std::vector<uint8_t> usable;       // [S]

  std::string type_name() const override {
    if (sensors_type == "MEG") return "SensorsMEG";
    if (sensors_type == "INTERNAL") return "SensorsInternal";
    return "SensorsEEG";
  }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.sensors_h5.SensorsH5";
  }
  std::string db_index_class() const override { return "SensorsIndex"; }

  void configure();
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct ProjectionMatrixData : public HasTraits {
  std::string projection_type = "projEEG";  // "projEEG", "projMEG", "projSEEG"
  int64_t n_sensors = 0;
  int64_t n_sources = 0;
  std::vector<double> projection_data;  // [n_sensors * n_sources] row-major
  Uuid sources_gid = Uuid::null();
  Uuid sensors_gid = Uuid::null();
  std::string conductances_json =
      "{\"air\": 0.0, \"skin\": 1.0, \"skull\": 0.01, \"brain\": 1.0}";

  std::string type_name() const override {
    if (projection_type == "projMEG") return "ProjectionSurfaceMEG";
    if (projection_type == "projSEEG") return "ProjectionSurfaceSEEG";
    return "ProjectionSurfaceEEG";
  }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.projections_h5.ProjectionMatrixH5";
  }
  std::string db_index_class() const override { return "ProjectionMatrixIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct VolumeMriData : public HasTraits {
  std::array<double, 3> origin{0.0, 0.0, 0.0};
  std::array<double, 3> voxel_size{2.0, 2.0, 2.0};
  std::string voxel_unit = "mm";
  std::string weighting = "T1";
  int64_t dim_x = 0;
  int64_t dim_y = 0;
  int64_t dim_z = 0;
  int64_t dim_t = 1;
  std::vector<float> voxels;  // [X*Y*Z*T]

  std::string type_name() const override { return "StructuralMRI"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.structural_h5.StructuralMRIH5";
  }
  std::string db_index_class() const override { return "StructuralMRIIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct TractsData : public HasTraits {
  std::vector<float> vertices;          // [N_pts * 3]
  std::vector<uint64_t> tract_start_idx;
  std::vector<int16_t> tract_region;

  std::string type_name() const override { return "Tracts"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.tracts_h5.TractsH5";
  }
  std::string db_index_class() const override { return "TractsIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

// ---------------------------------------------------------------------------
// 2. TimeSeries Datatypes
// ---------------------------------------------------------------------------

struct TimeSeriesData : public HasTraits {
  std::string time_series_type = "TimeSeriesRegion";
  std::array<int64_t, 4> shape{0, 1, 1, 1};  // [Time, StateVar, Space, Mode]
  std::vector<float> data;
  std::vector<double> time;
  double start_time = 0.0;
  double sample_period = 1.0;
  std::string sample_period_unit = "ms";
  std::vector<std::string> labels_ordering{"Time", "State Variable", "Region", "Mode"};
  std::string labels_dimensions_json = "{}";
  std::vector<std::string> space_labels;
  std::vector<std::string> svar_labels;

  Uuid connectivity_gid = Uuid::null();
  Uuid region_mapping_gid = Uuid::null();
  Uuid region_mapping_volume_gid = Uuid::null();
  Uuid surface_gid = Uuid::null();
  Uuid sensors_gid = Uuid::null();

  std::string type_name() const override { return time_series_type; }
  std::string h5_written_by() const override;
  std::string db_index_class() const override;

  void configure();
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

// ---------------------------------------------------------------------------
// 3. Mosaic Network & Multi-Rate Configuration
// ---------------------------------------------------------------------------

struct SubnetworkConfig {
  std::string name = "Subnetwork A";
  std::vector<int32_t> node_indices;
  bool is_surface = false;

  std::string model_name = "Generic2dOscillator";
  std::map<std::string, double> model_params;  // overrides on top of ModelCatalogEntry defaults
  std::map<std::string, std::vector<double>> regional_model_params;  // optional per-node overrides (length == node_indices.size())
  tvb::ir::IntegratorKind integrator = tvb::ir::IntegratorKind::Heun;
  double dt = 0.5;
  double noise_nsig = 0.0;
  double ntau = 0.0;

  tvb::ir::CouplingKind intra_coupling_kind = tvb::ir::CouplingKind::Linear;
  double intra_a = 0.15;
  double intra_b = 0.0;
  double intra_scale = 1.0;

  bool stim_enabled = false;
  tvb::ir::EquationKind stim_eq_kind = tvb::ir::EquationKind::PulseTrain;
  double stim_amp = 0.0;
  double stim_onset = 100.0;
  double stim_duration = 20.0;
  double stim_period = 200.0;
  double stim_freq = 0.01;
  double stim_sigma = 15.0;      // Gaussian / DoubleGaussian width (ms) or Alpha rise rate
  double stim_amp2 = 0.3;        // DoubleGaussian surround amplitude or Alpha decay rate
  std::vector<int32_t> stim_local_nodes;  // empty => all nodes in subnetwork

  void apply_model_defaults(const std::string& new_model);
};

struct InterProjectionConfig {
  std::string name = "inter_0";
  int src_subnet = 0;
  int tgt_subnet = 0;
  int src_cvar = -1;  // -1 = auto from model catalog cvar_indices[0]
  int tgt_cvar = 0;
  tvb::ir::CouplingKind coupling_kind = tvb::ir::CouplingKind::Linear;
  double coupling_a = 0.15;
  double coupling_b = 0.0;
  double scale = 1.0;
};

struct MonitorConfig {
  tvb::ir::MonitorKind kind = tvb::ir::MonitorKind::TemporalAverage;
  double period = 10.0;
  std::vector<int> voi_indices;  // empty => all VOIs
  Uuid projection_gid = Uuid::null();
  Uuid sensors_gid = Uuid::null();
  bool is_local = false;
  int subnet_idx = 0;
  double bw_drive_baseline = 0.0;
  double bw_drive_scale = 0.5;
};

struct LoweredMosaicIR {
  tvb::ir::NetworkSpec net;
  std::vector<tvb::ir::MonitorSpec> mons;
  std::vector<std::string> subnet_names;
  std::vector<std::string> monitor_labels;
  double master_dt = 0.5;
  int total_steps = 2000;
  // P1#3: retain the validated compiled artifacts so callers reuse them instead
  // of re-running compile_network()/plan_monitors() on every simulation/sweep/SBI.
  std::shared_ptr<const tvb::ir::CompiledNetwork> compiled_net;
  std::shared_ptr<const tvb::ir::MonitorPlan> monitor_plan;
};

struct SweepTargetInfo {
  std::string key;
  std::string description;
  double default_val = 0.0;
  Range domain{};
  tvb::ir::OverrideTarget target = tvb::ir::OverrideTarget::SubnetParam;
  int target_idx = 0;
  int param_idx = -1;
  int node_idx = -1;
  int stim_idx = 0;
};

struct MosaicConfigData : public HasTraits {
  Uuid connectivity_gid = Uuid::null();
  Uuid surface_gid = Uuid::null();
  Uuid region_mapping_gid = Uuid::null();
  double conduction_speed = 4.0;
  bool enable_delays = true;
  double simulation_length_ms = 1000.0;
  tvb::ir::RngKind rng_kind = tvb::ir::RngKind::Philox4x32;
  uint64_t seed = 42u;
  tvb::ir::CouplingStageMode coupling_schedule =
      tvb::ir::CouplingStageMode::OncePerStep;

  std::vector<SubnetworkConfig> subnets;
  std::vector<InterProjectionConfig> inter_projections;
  std::vector<MonitorConfig> monitors;

  std::string type_name() const override { return "MosaicNetwork"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.mosaic_network_h5.MosaicNetworkH5";
  }
  std::string db_index_class() const override { return "MosaicNetworkIndex"; }

  static MosaicConfigData make_default_for_connectivity(
      const ConnectivityData& conn,
      const std::string& model_name = "Generic2dOscillator");

  bool validate_partition(int64_t n_regions, std::string* err = nullptr) const;
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;

  std::vector<SweepTargetInfo> available_sweep_params() const;

  std::optional<LoweredMosaicIR> lower_to_ir(
      const ConnectivityData& conn,
      const SurfaceData* surf = nullptr,
      const RegionMappingData* rm = nullptr,
      const ProjectionMatrixData* proj = nullptr,
      const SensorsData* sensors = nullptr,
      std::string* err = nullptr) const;

  std::string to_json_spec() const;
  static MosaicConfigData from_json_spec(const std::string& json_str);
};

// ---------------------------------------------------------------------------
// 4. SBI / CDE Scientific Datatypes (compatible with tvb/datatypes/inference.py)
// ---------------------------------------------------------------------------

struct SimulationBankData : public HasTraits {
  std::vector<float> theta;       // [n_kept * D]
  std::vector<float> features;    // [n_kept * F]
  std::vector<uint8_t> valid_mask;
  int64_t n_sims = 0;
  int64_t n_valid = 0;
  int64_t param_dim = 0;
  int64_t feature_dim = 0;
  uint64_t seed = 42u;
  std::vector<std::string> param_names;
  std::vector<std::string> feature_names;
  std::string prior_spec_json = "{}";
  std::string feature_config_json = "{}";
  std::string simulator_gid;

  std::string type_name() const override { return "SimulationBank"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.inference_h5.SimulationBankH5";
  }
  std::string db_index_class() const override { return "SimulationBankIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct AmortizedPosteriorData : public HasTraits {
  std::vector<uint8_t> tvbn_blob;
  std::vector<double> loss_history;
  std::vector<double> val_loss_history;
  std::string estimator_kind = "NSF";
  int64_t ensemble_size = 1;
  std::string backend_kind = "cpp";
  int64_t param_dim = 0;
  int64_t feature_dim = 0;
  std::vector<std::string> param_names;
  std::vector<std::string> feature_names;
  std::string prior_spec_json = "{}";
  std::string feature_config_json = "{}";
  std::string training_metadata_json = "{}";

  // Hydrated C++ posterior runtime object (restorable via NpePosterior::from_bytes).
  std::optional<tvb::infer::NpePosterior> runtime_posterior;

  std::string type_name() const override { return "AmortizedPosterior"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.inference_h5.AmortizedPosteriorH5";
  }
  std::string db_index_class() const override { return "AmortizedPosteriorIndex"; }

  bool ensure_hydrated(std::string* err = nullptr);
  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct PosteriorCalibrationData : public HasTraits {
  std::vector<int64_t> sbc_ranks;       // [n_cal * D]
  std::vector<double> coverage_levels;  // [L]
  std::vector<double> central_coverage; // [L * D]
  std::vector<double> hpd_coverage;     // [L]
  std::vector<double> shrinkage;        // [n_cal * D]
  std::vector<double> zscore;           // [n_cal * D]
  std::vector<double> ks_pvalues;       // [D]
  std::vector<std::string> param_names;
  int64_t n_calibration = 0;
  int64_t n_posterior_samples = 0;
  int64_t param_dim = 0;
  double min_ks_pvalue = 0.0;

  std::string type_name() const override { return "PosteriorCalibrationReport"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.inference_h5.PosteriorCalibrationReportH5";
  }
  std::string db_index_class() const override {
    return "PosteriorCalibrationReportIndex";
  }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct PosteriorResultData : public HasTraits {
  std::vector<double> samples;            // [n_samples * D]
  std::vector<double> log_prob;           // [n_samples]
  std::vector<double> map_estimate;       // [D]
  std::vector<double> posterior_mean;     // [D]
  std::vector<double> posterior_std;      // [D]
  std::vector<double> posterior_q05;      // [D]
  std::vector<double> posterior_q50;      // [D]
  std::vector<double> posterior_q95;      // [D]
  std::vector<double> active_eigenvalues; // [D]
  std::vector<double> active_eigenvectors;// [D * D]
  std::vector<double> x_obs;              // [F]
  std::vector<double> ground_truth_theta; // optional [D] synthetic test ref
  std::vector<std::string> param_names;
  std::string simulator_gid;
  int64_t n_samples = 0;
  int64_t param_dim = 0;

  std::string type_name() const override { return "PosteriorResult"; }
  std::string h5_written_by() const override {
    return "tvb.adapters.datatypes.h5.inference_h5.PosteriorResultH5";
  }
  std::string db_index_class() const override { return "PosteriorResultIndex"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

// ---------------------------------------------------------------------------
// 5. Matrix / Spectral / Graph Analysis & PSE Datatypes
// ---------------------------------------------------------------------------

struct MatrixAnalysisData : public HasTraits {
  std::string analysis_kind = "CorrelationCoefficients";
  std::vector<int64_t> shape;
  std::vector<double> array_data;
  std::vector<double> imag_data;   // optional (for Fourier/Coherence complex parts)
  std::vector<double> frequencies; // spectral/wavelet axis
  std::vector<double> time_axis;   // lag or wavelet time axis
  double segment_length = 0.0;
  double sample_period = 1.0;
  double freq_step = 0.0;
  double max_freq = 0.0;
  std::string windowing_function = "hanning";
  std::vector<std::string> labels;
  Uuid source_gid = Uuid::null();
  Uuid connectivity_gid = Uuid::null();

  std::string type_name() const override { return analysis_kind; }
  std::string h5_written_by() const override;
  std::string db_index_class() const override;

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

struct PseSweepAxis {
  std::string name;
  std::vector<double> values;
};

struct PseSweepGroupData : public HasTraits {
  std::vector<PseSweepAxis> axes;
  bool is_grid = true;
  std::vector<std::string> metric_names;
  std::vector<double> metric_values;  // [n_points * n_metrics] row-major
  std::vector<uint8_t> valid_mask;
  Uuid mosaic_gid = Uuid::null();
  int64_t n_points = 0;

  std::string type_name() const override { return "DataTypeGroup"; }
  std::string h5_written_by() const override {
    return "tvb.core.entities.file.simulator.datatype_measure_h5.DatatypeMeasureH5";
  }
  std::string db_index_class() const override { return "DataTypeGroup"; }

  bool validate(std::string* err = nullptr) const override;
  std::vector<TraitAttr> traits_schema() override;
};

}  // namespace tvb_gui
