// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "data_downloader.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "importers.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <winhttp.h>
#else
#include <dlfcn.h>
#endif

namespace tvb_gui {
namespace io {

namespace fs = std::filesystem;

const std::vector<CatalogDataset>& builtin_tvb_data_catalog() {
  static const std::string kRaw =
      "https://raw.githubusercontent.com/the-virtual-brain/tvb-data/master/tvb_data/";
  static const std::vector<CatalogDataset> kCatalog = {
      {"conn_76", "TVB Connectivity 76",
       "Standard 76-region human structural connectome (starter pack)",
       "connectivity_76.zip", kRaw + "connectivity/connectivity_76.zip",
       DatasetCategory::Connectivity, 260000, true, false},
      {"surf_16k", "Cortex Surface 16384",
       "Cortical mesh with 16,384 vertices & 32,760 triangles (starter pack)",
       "cortex_16384.zip", kRaw + "surfaceData/cortex_16384.zip",
       DatasetCategory::Surface, 1250000, true, false},
      {"rm_16k_76", "Region Mapping 16k -> 76",
       "Vertex-to-region parcellation linking cortex_16384 to connectivity_76 (starter pack)",
       "regionMapping_16k_76.txt", kRaw + "regionMapping/regionMapping_16k_76.txt",
       DatasetCategory::RegionMapping, 65000, true, false},
      {"eeg_65", "EEG Brainstorm 65",
       "65-channel scalp EEG montage in standard Brainstorm coordinates (starter pack)",
       "eeg_brainstorm_65.txt", kRaw + "sensors/eeg_brainstorm_65.txt",
       DatasetCategory::Sensors, 4500, true, false},
      {"proj_eeg_65_16k", "EEG Leadfield 65 x 16k",
       "Forward BEM projection matrix from cortex_16384 to eeg_brainstorm_65 (starter pack)",
       "projection_eeg_65_surface_16k.npy", kRaw + "projectionMatrix/projection_eeg_65_surface_16k.npy",
       DatasetCategory::Projection, 8550000, true, false},
      {"conn_66", "Hagmann Connectivity 66",
       "66-region cortical connectome (Hagmann et al.)",
       "connectivity_66.zip", kRaw + "connectivity/connectivity_66.zip",
       DatasetCategory::Connectivity, 220000, false, false},
      {"conn_96", "TVB Connectivity 96",
       "96-region structural connectome",
       "connectivity_96.zip", kRaw + "connectivity/connectivity_96.zip",
       DatasetCategory::Connectivity, 350000, false, false},
      {"conn_192", "TVB Connectivity 192",
       "High-resolution 192-region connectome",
       "connectivity_192.zip", kRaw + "connectivity/connectivity_192.zip",
       DatasetCategory::Connectivity, 1200000, false, false},
      {"meg_151", "MEG CTF 151 Sensors",
       "151-channel CTF MEG sensor locations & orientations",
       "meg_151.txt", kRaw + "sensors/meg_151.txt",
       DatasetCategory::Sensors, 12000, false, false},
      {"seeg_588", "sEEG Depth Electrodes 588",
       "Stereotactic intracranial sEEG electrode montage (588 contacts)",
       "seeg_588.txt", kRaw + "sensors/seeg_588.txt",
       DatasetCategory::Sensors, 28000, false, false},
      {"mouse_allen_2mm", "Allen Mouse Connectome H5",
       "Allen Brain Atlas mouse structural connectivity HDF5",
       "allen_2mm_Connectivity.h5", kRaw + "mouse/allen_2mm/Connectivity.h5",
       DatasetCategory::Connectivity, 1800000, false, false},
      {"zenodo_tvb_data", "Full tvb-data Archive (Zenodo)",
       "Complete Zenodo tvb-data bundle (~350 MB, manual download/import)",
       "tvb_data_zenodo.zip", "https://zenodo.org/record/14992335/files/tvb_data.zip?download=1",
       DatasetCategory::Archive, 360000000, false, false},
  };
  return kCatalog;
}

std::vector<CatalogDataset> list_catalog_with_cache_status(const std::string& storage_root) {
  auto items = builtin_tvb_data_catalog();
  const fs::path cache_dir = fs::path(storage_root) / "cache" / "downloads";
  std::error_code ec;
  for (auto& item : items) {
    const fs::path p = cache_dir / item.filename;
    item.cached = fs::exists(p, ec) && fs::file_size(p, ec) > 0;
  }
  return items;
}

#if !defined(_WIN32)
namespace {

struct CurlWriteCtx {
  std::ofstream* ofs = nullptr;
  int64_t bytes = 0;
  const std::atomic<bool>* cancel = nullptr;
};

size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
  auto* ctx = static_cast<CurlWriteCtx*>(userdata);
  if (ctx->cancel && ctx->cancel->load()) return 0;
  const size_t n = size * nmemb;
  ctx->ofs->write(ptr, static_cast<std::streamsize>(n));
  ctx->bytes += static_cast<int64_t>(n);
  return ctx->ofs->good() ? n : 0;
}

int curl_xfer_cb(void* clientp, int64_t dltotal, int64_t dlnow, int64_t, int64_t) {
  struct XferCtx {
    const std::atomic<bool>* cancel = nullptr;
    const std::function<void(int64_t, int64_t)>* cb = nullptr;
  };
  auto* xc = static_cast<XferCtx*>(clientp);
  if (xc->cb && *xc->cb) (*xc->cb)(dlnow, dltotal);
  return (xc->cancel && xc->cancel->load()) ? 1 : 0;
}

bool try_dlopen_curl(const std::string& url, const std::string& part_path,
                     int64_t& out_bytes,
                     const std::atomic<bool>* cancel_flag,
                     const std::function<void(int64_t, int64_t)>& progress_cb,
                     std::string& out_err) {
#if defined(__APPLE__)
  void* lib = dlopen("libcurl.dylib", RTLD_LAZY);
#else
  void* lib = dlopen("libcurl.so.4", RTLD_LAZY);
  if (!lib) lib = dlopen("libcurl.so", RTLD_LAZY);
#endif
  if (!lib) return false;

  using init_fn = void* (*)();
  using setopt_fn = int (*)(void*, int, ...);
  using perform_fn = int (*)(void*);
  using cleanup_fn = void (*)(void*);
  using strerror_fn = const char* (*)(int);

  auto p_init = reinterpret_cast<init_fn>(dlsym(lib, "curl_easy_init"));
  auto p_setopt = reinterpret_cast<setopt_fn>(dlsym(lib, "curl_easy_setopt"));
  auto p_perform = reinterpret_cast<perform_fn>(dlsym(lib, "curl_easy_perform"));
  auto p_cleanup = reinterpret_cast<cleanup_fn>(dlsym(lib, "curl_easy_cleanup"));
  auto p_strerror = reinterpret_cast<strerror_fn>(dlsym(lib, "curl_easy_strerror"));
  if (!p_init || !p_setopt || !p_perform || !p_cleanup) {
    dlclose(lib);
    return false;
  }

  void* curl = p_init();
  if (!curl) {
    dlclose(lib);
    return false;
  }

  std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    p_cleanup(curl);
    dlclose(lib);
    out_err = "Cannot create destination file.";
    return true;
  }

  CurlWriteCtx wctx{&ofs, 0, cancel_flag};
  struct XferCtx {
    const std::atomic<bool>* cancel = nullptr;
    const std::function<void(int64_t, int64_t)>* cb = nullptr;
  } xctx{cancel_flag, &progress_cb};

  // Standard libcurl CURLOPT constants (stable across libcurl ABI since 7.x)
  constexpr int kCurlOptUrl = 10002;
  constexpr int kCurlOptWriteData = 10001;
  constexpr int kCurlOptWriteFunction = 20011;
  constexpr int kCurlOptXferInfoFn = 20219;
  constexpr int kCurlOptXferInfoData = 10057;
  constexpr int kCurlOptFollowLocation = 52;
  constexpr int kCurlOptFailOnError = 45;
  constexpr int kCurlOptNoProgress = 43;
  constexpr int kCurlOptConnectTimeout = 78;
  constexpr int kCurlOptUserAgent = 10018;

  p_setopt(curl, kCurlOptUrl, url.c_str());
  p_setopt(curl, kCurlOptUserAgent, "tvb-studio/1.0");
  p_setopt(curl, kCurlOptWriteFunction, reinterpret_cast<const void*>(&curl_write_cb));
  p_setopt(curl, kCurlOptWriteData, &wctx);
  p_setopt(curl, kCurlOptXferInfoFn, reinterpret_cast<const void*>(&curl_xfer_cb));
  p_setopt(curl, kCurlOptXferInfoData, &xctx);
  p_setopt(curl, kCurlOptFollowLocation, 1L);
  p_setopt(curl, kCurlOptFailOnError, 1L);
  p_setopt(curl, kCurlOptNoProgress, 0L);
  p_setopt(curl, kCurlOptConnectTimeout, 15L);

  const int rc = p_perform(curl);
  ofs.close();
  p_cleanup(curl);
  dlclose(lib);

  if (rc != 0) {
    out_err = p_strerror ? std::string(p_strerror(rc)) : ("libcurl error " + std::to_string(rc));
    return true;
  }
  out_bytes = wctx.bytes;
  return true;
}

}  // namespace
#endif

DownloadResult download_url_to_file(const std::string& url,
                                    const std::string& dest_path,
                                    const std::atomic<bool>* cancel_flag,
                                    const std::function<void(int64_t, int64_t)>& progress_cb) {
  DownloadResult res;
  std::error_code ec;
  fs::create_directories(fs::path(dest_path).parent_path(), ec);
  const std::string part_path = dest_path + ".part";
  fs::remove(part_path, ec);

  if (cancel_flag && cancel_flag->load()) {
    res.error = "Download cancelled.";
    return res;
  }

#if defined(_WIN32)
  // Minimal WinHTTP HTTPS download implementation for Windows single binary
  URL_COMPONENTS uc{};
  uc.dwStructSize = sizeof(uc);
  std::wstring wurl(url.begin(), url.end());
  wchar_t host[256]{}, path[2048]{};
  uc.lpszHostName = host;
  uc.dwHostNameLength = 256;
  uc.lpszUrlPath = path;
  uc.dwUrlPathLength = 2048;
  if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc)) {
    res.error = "Invalid URL.";
    return res;
  }
  HINTERNET hSession = WinHttpOpen(L"tvb-studio/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, nullptr, nullptr, 0);
  HINTERNET hConnect = hSession ? WinHttpConnect(hSession, host, uc.nPort, 0) : nullptr;
  DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
  HINTERNET hReq = hConnect ? WinHttpOpenRequest(hConnect, L"GET", path, nullptr, nullptr, nullptr, flags) : nullptr;
  bool ok = hReq && WinHttpSendRequest(hReq, nullptr, 0, nullptr, 0, 0, 0) && WinHttpReceiveResponse(hReq, nullptr);
  if (ok) {
    DWORD status = 0, sz = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, nullptr, &status, &sz, nullptr);
    ok = (status >= 200 && status < 300);
  }
  if (ok) {
    std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
    char buf[16384];
    DWORD read = 0;
    while (WinHttpReadData(hReq, buf, sizeof(buf), &read) && read > 0) {
      if (cancel_flag && cancel_flag->load()) { ok = false; break; }
      ofs.write(buf, read);
      res.bytes += read;
      if (progress_cb) progress_cb(res.bytes, 0);
    }
  }
  if (hReq) WinHttpCloseHandle(hReq);
  if (hConnect) WinHttpCloseHandle(hConnect);
  if (hSession) WinHttpCloseHandle(hSession);
  if (!ok) {
    fs::remove(part_path, ec);
    res.error = "WinHTTP request failed.";
    return res;
  }
#else
  std::string curl_err;
  bool tried_dlopen = try_dlopen_curl(url, part_path, res.bytes, cancel_flag, progress_cb, curl_err);
  if (!tried_dlopen) {
    // Clean POSIX fallback using system curl binary if libcurl.so.4 is absent
    std::string cmd = "curl -fSLsS --connect-timeout 15 -o \"" + part_path + "\" \"" + url + "\" 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
      res.error = "No libcurl.so.4 or curl binary available for HTTP download.";
      return res;
    }
    char buf[256];
    std::string msg;
    while (std::fgets(buf, sizeof(buf), pipe)) msg += buf;
    const int rc = pclose(pipe);
    if (rc != 0) {
      fs::remove(part_path, ec);
      res.error = msg.empty() ? ("curl failed with code " + std::to_string(rc)) : msg;
      return res;
    }
    res.bytes = fs::exists(part_path, ec) ? static_cast<int64_t>(fs::file_size(part_path, ec)) : 0;
    if (progress_cb) progress_cb(res.bytes, res.bytes);
  } else if (!curl_err.empty()) {
    fs::remove(part_path, ec);
    res.error = curl_err;
    return res;
  }
#endif

  if (res.bytes <= 0 || !fs::exists(part_path, ec)) {
    fs::remove(part_path, ec);
    res.error = "Downloaded empty payload.";
    return res;
  }
  fs::rename(part_path, dest_path, ec);
  if (ec) {
    res.error = "Failed moving downloaded file to cache.";
    return res;
  }
  res.ok = true;
  res.local_path = dest_path;
  return res;
}

bool download_and_import_dataset(dao::ProjectDao& dao, int64_t project_id,
                                 const CatalogDataset& item,
                                 std::vector<std::string>* out_gids,
                                 const std::atomic<bool>* cancel_flag,
                                 std::string* err) {
  const fs::path dest = fs::path(dao.storage_root()) / "cache" / "downloads" / item.filename;
  std::error_code ec;
  if (!fs::exists(dest, ec) || fs::file_size(dest, ec) == 0) {
    auto dl = download_url_to_file(item.url, dest.string(), cancel_flag);
    if (!dl.ok) {
      if (err) *err = dl.error;
      return false;
    }
  }
  auto ir = import_file_auto(dao, project_id, dest.string());
  if (!ir.ok) {
    if (err) *err = ir.message;
    return false;
  }
  if (out_gids) {
    out_gids->insert(out_gids->end(), ir.imported_gids.begin(), ir.imported_gids.end());
  }
  return true;
}

bool download_and_import_starter_pack(
    dao::ProjectDao& dao, int64_t project_id,
    std::vector<std::string>* out_gids,
    const std::atomic<bool>* cancel_flag,
    const std::function<void(const std::string&, double)>& step_cb,
    std::string* err) {
  std::vector<CatalogDataset> pack;
  for (const auto& item : builtin_tvb_data_catalog()) {
    if (item.in_starter_pack) pack.push_back(item);
  }
  if (pack.empty()) return false;

  std::string conn_gid_s, surf_gid_s, eeg_gid_s;
  const fs::path cache_dir = fs::path(dao.storage_root()) / "cache" / "downloads";

  auto ensure_cached = [&](const CatalogDataset& item, int idx) -> std::string {
    if (step_cb) {
      step_cb("Downloading " + item.name,
              static_cast<double>(idx) / static_cast<double>(pack.size() + 1));
    }
    const fs::path dest = cache_dir / item.filename;
    std::error_code ec;
    if (!fs::exists(dest, ec) || fs::file_size(dest, ec) == 0) {
      auto dl = download_url_to_file(item.url, dest.string(), cancel_flag);
      if (!dl.ok) {
        if (err) *err = item.name + ": " + dl.error;
        return "";
      }
    }
    return dest.string();
  };

  std::vector<std::string> local_paths(pack.size());
  for (size_t i = 0; i < pack.size(); ++i) {
    local_paths[i] = ensure_cached(pack[i], static_cast<int>(i));
    if (local_paths[i].empty()) return false;
  }

  if (step_cb) step_cb("Importing & linking Starter Pack...", 0.85);

  // Import in dependency order so GID references link automatically!
  auto r_conn = import_connectivity_zip(dao, project_id, local_paths[0]);
  if (!r_conn.ok) { if (err) *err = r_conn.message; return false; }
  conn_gid_s = r_conn.imported_gids[0];

  auto r_surf = import_surface_zip(dao, project_id, local_paths[1]);
  if (!r_surf.ok) { if (err) *err = r_surf.message; return false; }
  surf_gid_s = r_surf.imported_gids[0];

  auto r_rm = import_region_mapping_txt(dao, project_id, local_paths[2],
                                        Uuid::from_string(conn_gid_s),
                                        Uuid::from_string(surf_gid_s));
  if (!r_rm.ok) { if (err) *err = r_rm.message; return false; }

  auto r_eeg = import_sensors_txt(dao, project_id, local_paths[3], "EEG");
  if (!r_eeg.ok) { if (err) *err = r_eeg.message; return false; }
  eeg_gid_s = r_eeg.imported_gids[0];

  auto r_proj = import_projection_npy(dao, project_id, local_paths[4], "projEEG",
                                      Uuid::from_string(surf_gid_s),
                                      Uuid::from_string(eeg_gid_s));
  if (!r_proj.ok) { if (err) *err = r_proj.message; return false; }

  if (out_gids) {
    *out_gids = {conn_gid_s, surf_gid_s, r_rm.imported_gids[0], eeg_gid_s, r_proj.imported_gids[0]};
  }
  if (step_cb) step_cb("Starter Pack ready.", 1.0);
  return true;
}

}  // namespace io
}  // namespace tvb_gui
