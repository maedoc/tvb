// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../core/datatypes.hpp"

namespace tvb_gui {
namespace dao {

struct H5HeaderInfo {
  bool valid = false;
  int data_version = 0;
  Uuid gid = Uuid::null();
  std::string type_name;
  std::string written_by;
  std::string title;
  std::string subject;
  std::string state;
  std::string create_date;
  std::string parent_burst;
  std::string shape_summary;
  bool visible = true;
  bool invalid = false;
  bool is_nan = false;
};

H5HeaderInfo inspect_h5_header(const std::string& path, std::string* err = nullptr);

// Typed read/write helpers (all mutex-guarded inside h5_io.cpp).
bool write_connectivity_h5(const std::string& path, const ConnectivityData& dt, std::string* err = nullptr);
std::optional<ConnectivityData> read_connectivity_h5(const std::string& path, std::string* err = nullptr);

bool write_surface_h5(const std::string& path, const SurfaceData& dt, std::string* err = nullptr);
std::optional<SurfaceData> read_surface_h5(const std::string& path, std::string* err = nullptr);

bool write_region_mapping_h5(const std::string& path, const RegionMappingData& dt, std::string* err = nullptr);
std::optional<RegionMappingData> read_region_mapping_h5(const std::string& path, std::string* err = nullptr);

bool write_sensors_h5(const std::string& path, const SensorsData& dt, std::string* err = nullptr);
std::optional<SensorsData> read_sensors_h5(const std::string& path, std::string* err = nullptr);

bool write_projection_matrix_h5(const std::string& path, const ProjectionMatrixData& dt, std::string* err = nullptr);
std::optional<ProjectionMatrixData> read_projection_matrix_h5(const std::string& path, std::string* err = nullptr);

bool write_volume_mri_h5(const std::string& path, const VolumeMriData& dt, std::string* err = nullptr);
std::optional<VolumeMriData> read_volume_mri_h5(const std::string& path, std::string* err = nullptr);

bool write_tracts_h5(const std::string& path, const TractsData& dt, std::string* err = nullptr);
std::optional<TractsData> read_tracts_h5(const std::string& path, std::string* err = nullptr);

bool write_time_series_h5(const std::string& path, const TimeSeriesData& dt, std::string* err = nullptr);
std::optional<TimeSeriesData> read_time_series_h5(const std::string& path, std::string* err = nullptr);

// Fast hyperslab reader: loads [t_start, t_start + t_count) slice without reading entire array.
std::optional<TimeSeriesData> read_time_series_hyperslab_h5(
    const std::string& path, int64_t t_start, int64_t t_count, std::string* err = nullptr);

bool write_mosaic_network_h5(const std::string& path, const MosaicConfigData& dt,
                               const ConnectivityData* conn = nullptr,
                               std::string* err = nullptr);
std::optional<MosaicConfigData> read_mosaic_network_h5(const std::string& path, std::string* err = nullptr);

bool write_simulation_bank_h5(const std::string& path, const SimulationBankData& dt, std::string* err = nullptr);
std::optional<SimulationBankData> read_simulation_bank_h5(const std::string& path, std::string* err = nullptr);

bool write_amortized_posterior_h5(const std::string& path, const AmortizedPosteriorData& dt, std::string* err = nullptr);
std::optional<AmortizedPosteriorData> read_amortized_posterior_h5(const std::string& path, std::string* err = nullptr);

bool write_posterior_calibration_h5(const std::string& path, const PosteriorCalibrationData& dt, std::string* err = nullptr);
std::optional<PosteriorCalibrationData> read_posterior_calibration_h5(const std::string& path, std::string* err = nullptr);

bool write_posterior_result_h5(const std::string& path, const PosteriorResultData& dt, std::string* err = nullptr);
std::optional<PosteriorResultData> read_posterior_result_h5(const std::string& path, std::string* err = nullptr);

bool write_matrix_analysis_h5(const std::string& path, const MatrixAnalysisData& dt, std::string* err = nullptr);
std::optional<MatrixAnalysisData> read_matrix_analysis_h5(const std::string& path, std::string* err = nullptr);

bool write_pse_group_h5(const std::string& path, const PseSweepGroupData& dt, std::string* err = nullptr);
std::optional<PseSweepGroupData> read_pse_group_h5(const std::string& path, std::string* err = nullptr);

}  // namespace dao
}  // namespace tvb_gui
