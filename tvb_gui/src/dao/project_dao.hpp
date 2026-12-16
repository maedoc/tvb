// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "../core/datatypes.hpp"

struct sqlite3;

namespace tvb_gui {
namespace dao {

struct ProjectRecord {
  int64_t id = 0;
  std::string name;
  std::string description;
  std::string gid;
  std::string last_updated;
};

struct DataTypeRecord {
  int64_t id = 0;
  std::string gid;
  std::string type;
  std::string module;
  std::string subject;
  std::string state;
  std::string create_date;
  std::string title;
  std::string h5_path;
  std::string shape_summary;
  int64_t fk_from_operation = 0;
  int64_t disk_size = 0;
  bool visible = true;
  bool invalid = false;
  bool is_nan = false;
  std::array<std::string, 5> user_tags{};
  int64_t owner_project_id = 0;
  bool is_linked = false;
};

struct ProjectSummary {
  ProjectRecord project;
  int64_t datatype_count = 0;
  int64_t subject_count = 0;
  int64_t disk_bytes = 0;
};

struct ProvenanceEdge {
  int64_t op_id = 0;
  std::string op_name;
  std::string input_gid;
  std::string output_gid;
  std::string role;
};

struct SessionRecord {
  std::string id;
  int64_t project_id = 0;
  std::string title;
  std::string active_branch = "main";
  std::string json_blob;
  std::string updated_at;
};

class ProjectDao {
 public:
  explicit ProjectDao(std::string storage_root);
  ~ProjectDao();

  ProjectDao(const ProjectDao&) = delete;
  ProjectDao& operator=(const ProjectDao&) = delete;

  bool open(std::string* err = nullptr);
  void close();

  const std::string& storage_root() const { return storage_root_; }
  std::string project_folder(const std::string& project_name) const;
  std::string db_path() const;

  // Project management
  ProjectRecord ensure_default_project();
  std::optional<ProjectRecord> create_project(const std::string& name,
                                              const std::string& description = "",
                                              std::string* err = nullptr);
  std::vector<ProjectRecord> list_projects();
  std::vector<ProjectSummary> list_project_summaries();
  std::optional<ProjectRecord> get_project(int64_t project_id);
  bool delete_project(int64_t project_id, std::string* err = nullptr);

  // Operations & Provenance
  int64_t register_operation(int64_t project_id,
                             const std::string& algorithm_name,
                             const std::string& status = "4-FINISHED",
                             const std::vector<std::string>& input_gids = {},
                             const std::string& params_json = "{}");

  // Store datatypes (writes .h5 + inserts SQLite rows + provenance links)
  bool store_connectivity(int64_t project_id, const ConnectivityData& dt,
                          int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                          std::string* err = nullptr);
  bool store_surface(int64_t project_id, const SurfaceData& dt,
                     int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                     std::string* err = nullptr);
  bool store_region_mapping(int64_t project_id, const RegionMappingData& dt,
                            int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                            std::string* err = nullptr);
  bool store_sensors(int64_t project_id, const SensorsData& dt,
                     int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                     std::string* err = nullptr);
  bool store_projection(int64_t project_id, const ProjectionMatrixData& dt,
                        int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                        std::string* err = nullptr);
  bool store_volume(int64_t project_id, const VolumeMriData& dt,
                    int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                    std::string* err = nullptr);
  bool store_tracts(int64_t project_id, const TractsData& dt,
                    int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                    std::string* err = nullptr);
  bool store_timeseries(int64_t project_id, const TimeSeriesData& dt,
                        int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                        std::string* err = nullptr);
  bool store_mosaic(int64_t project_id, const MosaicConfigData& dt,
                    const ConnectivityData* conn = nullptr,
                    int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                    std::string* err = nullptr);
  bool store_simulation_bank(int64_t project_id, const SimulationBankData& dt,
                             int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                             std::string* err = nullptr);
  bool store_posterior(int64_t project_id, const AmortizedPosteriorData& dt,
                       int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                       std::string* err = nullptr);
  bool store_calibration(int64_t project_id, const PosteriorCalibrationData& dt,
                         int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                         std::string* err = nullptr);
  bool store_posterior_result(int64_t project_id, const PosteriorResultData& dt,
                              int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                              std::string* err = nullptr);
  bool store_matrix_analysis(int64_t project_id, const MatrixAnalysisData& dt,
                             int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                             std::string* err = nullptr);
  bool store_pse_group(int64_t project_id, const PseSweepGroupData& dt,
                       int64_t op_id = 0, const std::vector<std::string>& inputs = {},
                       std::string* err = nullptr);
  // Store/load lightweight named JSON artifacts (e.g. reusable DynamicalRegime presets across sessions)
  bool store_json_artifact(int64_t project_id,
                           const std::string& type_name,
                           const std::string& title,
                           const std::string& shape_summary,
                           const std::string& json_text,
                           std::string* out_gid = nullptr,
                           bool upsert_by_title = true,
                           int64_t op_id = 0,
                           const std::vector<std::string>& inputs = {},
                           std::string* err = nullptr);
  std::optional<std::string> load_json_artifact(const std::string& gid,
                                                std::string* err = nullptr);

  // Load typed datatypes by GID
  std::optional<DataTypeRecord> find_record(const std::string& gid);
  std::optional<ConnectivityData> load_connectivity(const std::string& gid, std::string* err = nullptr);
  std::optional<SurfaceData> load_surface(const std::string& gid, std::string* err = nullptr);
  std::optional<RegionMappingData> load_region_mapping(const std::string& gid, std::string* err = nullptr);
  std::optional<SensorsData> load_sensors(const std::string& gid, std::string* err = nullptr);
  std::optional<ProjectionMatrixData> load_projection(const std::string& gid, std::string* err = nullptr);
  std::optional<VolumeMriData> load_volume(const std::string& gid, std::string* err = nullptr);
  std::optional<TractsData> load_tracts(const std::string& gid, std::string* err = nullptr);
  std::optional<TimeSeriesData> load_timeseries(const std::string& gid, std::string* err = nullptr);
  std::optional<MosaicConfigData> load_mosaic(const std::string& gid, std::string* err = nullptr);
  std::optional<SimulationBankData> load_simulation_bank(const std::string& gid, std::string* err = nullptr);
  std::optional<AmortizedPosteriorData> load_posterior(const std::string& gid, std::string* err = nullptr);
  std::optional<PosteriorCalibrationData> load_calibration(const std::string& gid, std::string* err = nullptr);
  std::optional<PosteriorResultData> load_posterior_result(const std::string& gid, std::string* err = nullptr);
  std::optional<MatrixAnalysisData> load_matrix_analysis(const std::string& gid, std::string* err = nullptr);
  std::optional<PseSweepGroupData> load_pse_group(const std::string& gid, std::string* err = nullptr);

  // Catalog queries, folder sync, & removal
  std::vector<DataTypeRecord> list_datatypes(int64_t project_id,
                                             const std::string& type_filter = "");
  std::vector<ProvenanceEdge> get_provenance_edges(int64_t project_id);
  bool update_datatype_metadata(const std::string& gid,
                                const std::string& title,
                                const std::string& subject,
                                const std::string& state,
                                const std::array<std::string, 5>& user_tags,
                                std::string* err = nullptr);
  bool tag_datatype_origin_session(const std::string& gid, const std::string& session_id);
  std::string origin_session_for_datatype(const std::string& gid);
  static std::string extract_origin_session_id(const DataTypeRecord& rec);
  bool link_datatype_to_project(const std::string& gid, int64_t target_project_id,
                                std::string* err = nullptr);
  bool delete_datatype(int64_t project_id, const std::string& gid, std::string* err = nullptr);
  int scan_and_sync_project_folder(int64_t project_id, std::string* err = nullptr);
  uint64_t total_tracked_disk_bytes();

  // Reactive SessionDAG persistence
  bool save_session_json(const std::string& session_id,
                         int64_t project_id,
                         const std::string& title,
                         const std::string& active_branch,
                         const std::string& json_blob,
                         std::string* err = nullptr);
  std::optional<SessionRecord> load_session_json(const std::string& session_id_or_prefix);
  std::optional<SessionRecord> load_latest_session(int64_t project_id = 0);
  std::vector<SessionRecord> list_sessions(int64_t project_id = 0);
  bool delete_session(const std::string& session_id, std::string* err = nullptr);

 private:
  std::string storage_root_;
  sqlite3* db_ = nullptr;
  std::mutex db_mutex_;
  int64_t default_user_id_ = 1;
  int64_t default_algo_id_ = 1;

  bool exec_sql(const char* sql, std::string* err = nullptr);
  void close_locked();
  void write_project_xml(const ProjectRecord& proj);
  std::string make_datatype_h5_path(int64_t project_id, int64_t op_id,
                                    const HasTraits& dt);
  bool insert_datatype_common_locked(int64_t project_id, const HasTraits& dt,
                                     const std::string& h5_path,
                                     const std::string& shape_summary,
                                     int64_t op_id,
                                     const std::vector<std::string>& inputs,
                                     int64_t* out_dt_id,
                                     std::string* err);
  bool insert_datatype_common(int64_t project_id, const HasTraits& dt,
                              const std::string& h5_path,
                              const std::string& shape_summary,
                              int64_t op_id,
                              const std::vector<std::string>& inputs,
                              int64_t* out_dt_id,
                              std::string* err);
};

}  // namespace dao
}  // namespace tvb_gui
