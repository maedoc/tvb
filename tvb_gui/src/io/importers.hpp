// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <string>
#include <vector>

#include "../dao/project_dao.hpp"

namespace tvb_gui {
namespace io {

struct ImportResult {
  bool ok = false;
  std::string detected_kind;
  std::vector<std::string> imported_gids;
  std::vector<std::string> imported_types;
  std::string message;
};

// Auto-detect format (.h5, .zip [Connectivity/Surface/TVB-Project], .npz,
// .csv/.tsv/.txt, .npy, .obj, .nii, .nii.gz) and persist imported datatypes into `dao`.
ImportResult import_file_auto(dao::ProjectDao& dao, int64_t project_id,
                              const std::string& path);

// Explicit format helpers (also usable directly by DataDownloader & tests).
ImportResult import_npz(dao::ProjectDao& dao, int64_t project_id,
                        const std::string& npz_path);
ImportResult import_connectivity_zip(dao::ProjectDao& dao, int64_t project_id,
                                     const std::string& zip_path);
ImportResult import_surface_zip(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& zip_path);
ImportResult import_region_mapping_txt(dao::ProjectDao& dao, int64_t project_id,
                                       const std::string& txt_path,
                                       Uuid conn_gid = Uuid::null(),
                                       Uuid surf_gid = Uuid::null());
ImportResult import_sensors_txt(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& txt_path,
                                const std::string& modality = "");
ImportResult import_projection_npy(dao::ProjectDao& dao, int64_t project_id,
                                   const std::string& npy_path,
                                   const std::string& proj_type = "projEEG",
                                   Uuid sources_gid = Uuid::null(),
                                   Uuid sensors_gid = Uuid::null());
ImportResult import_obj_surface(dao::ProjectDao& dao, int64_t project_id,
                                const std::string& obj_path);
ImportResult import_nifti_volume(dao::ProjectDao& dao, int64_t project_id,
                                 const std::string& nii_path);

struct CohortCandidateFile {
  std::string path;
  std::string inferred_subject;
  uint64_t bytes = 0;
};

// Load a flat 1D numeric vector from a .npy, .csv, .tsv, or .txt file (finite values only).
bool load_numeric_vector_file(const std::string& path,
                              std::vector<double>& out_vals,
                              std::string* err = nullptr);

// Recursively scans a cohort/BIDS directory for supported neuroimaging files and
// infers subject IDs (e.g. `sub-01` from folder/filename tokens).
std::vector<CohortCandidateFile> scan_cohort_directory(
    const std::string& root_dir,
    const std::string& fallback_subject = "CohortSubject");

}  // namespace io
}  // namespace tvb_gui
