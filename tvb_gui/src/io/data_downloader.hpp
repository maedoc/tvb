// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../dao/project_dao.hpp"

namespace tvb_gui {
namespace io {

enum class DatasetCategory {
  Connectivity,
  Surface,
  RegionMapping,
  Sensors,
  Projection,
  Archive,
};

struct CatalogDataset {
  std::string id;
  std::string name;
  std::string description;
  std::string filename;
  std::string url;
  DatasetCategory category = DatasetCategory::Connectivity;
  int64_t approx_bytes = 0;
  bool in_starter_pack = false;
  bool cached = false;
};

struct DownloadResult {
  bool ok = false;
  std::string local_path;
  int64_t bytes = 0;
  std::string error;
};

// Optional platform HTTP backend hook (used on iOS via NSURLSession where
// libcurl and fork/exec are unavailable in the App Sandbox).
using CustomHttpDownloader = std::function<bool(
    const std::string& url,
    const std::string& dest_part_path,
    int64_t& out_bytes,
    const std::atomic<bool>* cancel_flag,
    const std::function<void(int64_t, int64_t)>& progress_cb,
    std::string& out_err)>;

void set_custom_http_downloader(CustomHttpDownloader fn);

const std::vector<CatalogDataset>& builtin_tvb_data_catalog();

std::vector<CatalogDataset> list_catalog_with_cache_status(const std::string& storage_root);

DownloadResult download_url_to_file(const std::string& url,
                                    const std::string& dest_path,
                                    const std::atomic<bool>* cancel_flag = nullptr,
                                    const std::function<void(int64_t, int64_t)>& progress_cb = nullptr);

// Downloads dataset to <storage_root>/cache/downloads/<filename> and imports into project.
bool download_and_import_dataset(dao::ProjectDao& dao, int64_t project_id,
                                 const CatalogDataset& item,
                                 std::vector<std::string>* out_gids = nullptr,
                                 const std::atomic<bool>* cancel_flag = nullptr,
                                 std::string* err = nullptr);

// 1-Click Starter Pack: downloads connectivity_76, cortex_16384, regionMapping_16k_76,
// eeg_brainstorm_65, and projection_eeg_65_surface_16k, imports them all, and auto-links
// RegionMapping & ProjectionSurfaceEEG references.
bool download_and_import_starter_pack(dao::ProjectDao& dao, int64_t project_id,
                                      std::vector<std::string>* out_gids = nullptr,
                                      const std::atomic<bool>* cancel_flag = nullptr,
                                      const std::function<void(const std::string&, double)>& step_cb = nullptr,
                                      std::string* err = nullptr);

}  // namespace io
}  // namespace tvb_gui
