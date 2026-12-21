// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "data_downloader.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

#include "importers.hpp"

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if (defined(__APPLE__) && defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE) || defined(__ANDROID__) || defined(__EMSCRIPTEN__)
#define TVB_MOBILE_SANDBOX 1
#else
#define TVB_MOBILE_SANDBOX 0
#endif

#if defined(_WIN32)
#include <windows.h>
#include <winhttp.h>
#elif !TVB_MOBILE_SANDBOX
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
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

namespace {

uint64_t safe_file_size(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec) || ec) return 0;
  const auto sz = fs::file_size(p, ec);
  return ec ? 0 : static_cast<uint64_t>(sz);
}

bool is_safe_https_url(const std::string& url) {
  if (url.size() <= 8 || url.rfind("https://", 0) != 0) return false;
  for (unsigned char c : url) {
    if (c <= 0x1Fu || c == 0x7Fu || std::isspace(c)) return false;
  }
  return true;
}

bool is_safe_filename(const std::string& fn) {
  if (fn.empty() || fn == "." || fn == "..") return false;
  if (fn.find("..") != std::string::npos) return false;
  for (unsigned char c : fn) {
    if (c == '/' || c == '\\' || c <= 0x1Fu || c == 0x7Fu) return false;
  }
  return true;
}

std::mutex g_custom_http_mtx;
CustomHttpDownloader g_custom_http_fn;

bool invoke_custom_http_downloader(
    const std::string& url, const std::string& part_path, int64_t& out_bytes,
    const std::atomic<bool>* cancel_flag,
    const std::function<void(int64_t, int64_t)>& progress_cb,
    std::string& out_err, bool& out_handled) {
  CustomHttpDownloader fn;
  {
    std::lock_guard<std::mutex> lk(g_custom_http_mtx);
    fn = g_custom_http_fn;
  }
  if (!fn) {
    out_handled = false;
    return false;
  }
  out_handled = true;
  return fn(url, part_path, out_bytes, cancel_flag, progress_cb, out_err);
}

#if !defined(_WIN32) && !TVB_MOBILE_SANDBOX

struct CurlWriteCtx {
  std::ofstream* ofs = nullptr;
  int64_t bytes = 0;
  const std::atomic<bool>* cancel = nullptr;
};

struct CurlXferCtx {
  const std::atomic<bool>* cancel = nullptr;
  const std::function<void(int64_t, int64_t)>* cb = nullptr;
};

size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
  auto* ctx = static_cast<CurlWriteCtx*>(userdata);
  if (ctx->cancel && ctx->cancel->load()) return 0;
  const size_t n = size * nmemb;
  ctx->ofs->write(ptr, static_cast<std::streamsize>(n));
  if (!ctx->ofs->good()) return 0;
  ctx->bytes += static_cast<int64_t>(n);
  return n;
}

int curl_xfer_cb(void* clientp, int64_t dltotal, int64_t dlnow, int64_t, int64_t) {
  auto* xc = static_cast<CurlXferCtx*>(clientp);
  if (xc->cb && *xc->cb) (*xc->cb)(dlnow, dltotal);
  return (xc->cancel && xc->cancel->load()) ? 1 : 0;
}

struct LibCurlApi {
  using global_init_fn = int (*)(long);
  using init_fn = void* (*)();
  using setopt_fn = int (*)(void*, int, ...);
  using perform_fn = int (*)(void*);
  using cleanup_fn = void (*)(void*);
  using strerror_fn = const char* (*)(int);

  void* lib = nullptr;  // Intentionally kept loaded for process lifetime (never dlclose per call).
  init_fn easy_init = nullptr;
  setopt_fn easy_setopt = nullptr;
  perform_fn easy_perform = nullptr;
  cleanup_fn easy_cleanup = nullptr;
  strerror_fn easy_strerror = nullptr;
  bool ready = false;
};

const LibCurlApi& get_libcurl_api() {
  static LibCurlApi api;
  static std::once_flag once;
  std::call_once(once, []() {
#if defined(__APPLE__)
    void* lib = dlopen("libcurl.dylib", RTLD_LAZY);
#else
    void* lib = dlopen("libcurl.so.4", RTLD_LAZY);
    if (!lib) lib = dlopen("libcurl.so", RTLD_LAZY);
#endif
    if (!lib) return;

    auto p_global_init =
        reinterpret_cast<LibCurlApi::global_init_fn>(dlsym(lib, "curl_global_init"));
    auto p_init = reinterpret_cast<LibCurlApi::init_fn>(dlsym(lib, "curl_easy_init"));
    auto p_setopt = reinterpret_cast<LibCurlApi::setopt_fn>(dlsym(lib, "curl_easy_setopt"));
    auto p_perform = reinterpret_cast<LibCurlApi::perform_fn>(dlsym(lib, "curl_easy_perform"));
    auto p_cleanup = reinterpret_cast<LibCurlApi::cleanup_fn>(dlsym(lib, "curl_easy_cleanup"));
    auto p_strerror = reinterpret_cast<LibCurlApi::strerror_fn>(dlsym(lib, "curl_easy_strerror"));
    if (!p_init || !p_setopt || !p_perform || !p_cleanup) {
      dlclose(lib);
      return;
    }
    constexpr long kCurlGlobalDefault = 3L;  // CURL_GLOBAL_SSL | CURL_GLOBAL_WIN32
    if (p_global_init && p_global_init(kCurlGlobalDefault) != 0) {
      dlclose(lib);
      return;
    }
    api.lib = lib;
    api.easy_init = p_init;
    api.easy_setopt = p_setopt;
    api.easy_perform = p_perform;
    api.easy_cleanup = p_cleanup;
    api.easy_strerror = p_strerror;
    api.ready = true;
  });
  return api;
}

bool try_dlopen_curl(const std::string& url, const std::string& part_path,
                     int64_t& out_bytes,
                     const std::atomic<bool>* cancel_flag,
                     const std::function<void(int64_t, int64_t)>& progress_cb,
                     std::string& out_err) {
  const auto& api = get_libcurl_api();
  if (!api.ready) return false;

  void* curl = api.easy_init();
  if (!curl) return false;

  std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    api.easy_cleanup(curl);
    out_err = "Cannot create destination file.";
    return true;
  }

  CurlWriteCtx wctx{&ofs, 0, cancel_flag};
  CurlXferCtx xctx{cancel_flag, &progress_cb};

  // Standard libcurl CURLOPT constants (stable across libcurl ABI since 7.x)
  constexpr int kCurlOptTimeout = 13;
  constexpr int kCurlOptLowSpeedLimit = 19;
  constexpr int kCurlOptLowSpeedTime = 20;
  constexpr int kCurlOptNoProgress = 43;
  constexpr int kCurlOptFailOnError = 45;
  constexpr int kCurlOptFollowLocation = 52;
  constexpr int kCurlOptMaxRedirs = 68;
  constexpr int kCurlOptConnectTimeout = 78;
  constexpr int kCurlOptProtocols = 181;
  constexpr int kCurlOptRedirProtocols = 182;
  constexpr int kCurlOptWriteData = 10001;
  constexpr int kCurlOptUrl = 10002;
  constexpr int kCurlOptUserAgent = 10018;
  constexpr int kCurlOptXferInfoData = 10057;
  constexpr int kCurlOptProtocolsStr = 10318;
  constexpr int kCurlOptRedirProtocolsStr = 10319;
  constexpr int kCurlOptWriteFunction = 20011;
  constexpr int kCurlOptXferInfoFn = 20219;
  constexpr long kCurlProtoHttps = 2L;  // CURLPROTO_HTTPS (1 << 1)

  api.easy_setopt(curl, kCurlOptUrl, url.c_str());
  api.easy_setopt(curl, kCurlOptUserAgent, "tvb-studio/1.0");
  api.easy_setopt(curl, kCurlOptWriteFunction, reinterpret_cast<const void*>(&curl_write_cb));
  api.easy_setopt(curl, kCurlOptWriteData, &wctx);
  api.easy_setopt(curl, kCurlOptXferInfoFn, reinterpret_cast<const void*>(&curl_xfer_cb));
  api.easy_setopt(curl, kCurlOptXferInfoData, &xctx);
  api.easy_setopt(curl, kCurlOptFollowLocation, 1L);
  api.easy_setopt(curl, kCurlOptMaxRedirs, 5L);
  api.easy_setopt(curl, kCurlOptFailOnError, 1L);
  api.easy_setopt(curl, kCurlOptNoProgress, 0L);
  api.easy_setopt(curl, kCurlOptConnectTimeout, 15L);
  api.easy_setopt(curl, kCurlOptTimeout, 300L);
  api.easy_setopt(curl, kCurlOptLowSpeedLimit, 1024L);
  api.easy_setopt(curl, kCurlOptLowSpeedTime, 30L);
  if (api.easy_setopt(curl, kCurlOptProtocolsStr, "https") != 0) {
    api.easy_setopt(curl, kCurlOptProtocols, kCurlProtoHttps);
  }
  if (api.easy_setopt(curl, kCurlOptRedirProtocolsStr, "https") != 0) {
    api.easy_setopt(curl, kCurlOptRedirProtocols, kCurlProtoHttps);
  }

  const int rc = api.easy_perform(curl);
  ofs.flush();
  const bool write_ok = ofs.good();
  ofs.close();
  api.easy_cleanup(curl);

  if (rc != 0) {
    if (cancel_flag && cancel_flag->load()) {
      out_err = "Download cancelled.";
    } else {
      out_err = api.easy_strerror ? std::string(api.easy_strerror(rc))
                                  : ("libcurl error " + std::to_string(rc));
    }
    return true;
  }
  if (!write_ok) {
    out_err = "Failed writing downloaded file.";
    return true;
  }
  out_bytes = wctx.bytes;
  return true;
}

bool run_curl_cli_fork(const std::string& url,
                       const std::string& part_path,
                       const std::atomic<bool>* cancel_flag,
                       std::string& out_err) {
  int err_pipe[2] = {-1, -1};
  if (pipe(err_pipe) != 0) {
    out_err = "Failed creating pipe for curl fallback.";
    return false;
  }

  const pid_t pid = fork();
  if (pid < 0) {
    close(err_pipe[0]);
    close(err_pipe[1]);
    out_err = "Failed to fork curl process.";
    return false;
  }

  if (pid == 0) {
    close(err_pipe[0]);
    (void)dup2(err_pipe[1], STDERR_FILENO);
    close(err_pipe[1]);
    const int devnull = open("/dev/null", O_RDWR);
    if (devnull >= 0) {
      (void)dup2(devnull, STDIN_FILENO);
      (void)dup2(devnull, STDOUT_FILENO);
      if (devnull > STDERR_FILENO) close(devnull);
    }

    std::vector<char*> argv = {
        const_cast<char*>("curl"),
        const_cast<char*>("-fSLsS"),
        const_cast<char*>("--connect-timeout"),
        const_cast<char*>("15"),
        const_cast<char*>("--max-time"),
        const_cast<char*>("300"),
        const_cast<char*>("--proto"),
        const_cast<char*>("=https"),
        const_cast<char*>("--proto-redir"),
        const_cast<char*>("=https"),
        const_cast<char*>("--max-redirs"),
        const_cast<char*>("5"),
        const_cast<char*>("-o"),
        const_cast<char*>(part_path.c_str()),
        const_cast<char*>("--"),
        const_cast<char*>(url.c_str()),
        nullptr,
    };
    execvp("curl", argv.data());
    _exit(127);
  }

  close(err_pipe[1]);
  const int fl = fcntl(err_pipe[0], F_GETFL, 0);
  if (fl >= 0) fcntl(err_pipe[0], F_SETFL, fl | O_NONBLOCK);

  std::string stderr_msg;
  constexpr size_t kMaxErrBytes = 4096;
  auto drain_pipe = [&]() {
    char buf[256];
    for (;;) {
      const ssize_t n = read(err_pipe[0], buf, sizeof(buf));
      if (n > 0) {
        if (stderr_msg.size() < kMaxErrBytes) {
          const size_t take = std::min(static_cast<size_t>(n), kMaxErrBytes - stderr_msg.size());
          stderr_msg.append(buf, take);
        }
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        break;
      }
    }
  };

  int status = 0;
  bool exited = false;
  bool cancelled = false;
  while (!exited) {
    if (cancel_flag && cancel_flag->load()) {
      cancelled = true;
      kill(pid, SIGTERM);
      for (int tries = 0; tries < 25; ++tries) {
        const pid_t r = waitpid(pid, &status, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) {
          exited = true;
          break;
        }
        struct pollfd dummy{};
        poll(&dummy, 0, 20);
      }
      if (!exited) {
        kill(pid, SIGKILL);
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        exited = true;
      }
      break;
    }

    struct pollfd pfd{};
    pfd.fd = err_pipe[0];
    pfd.events = POLLIN;
    const int pr = poll(&pfd, 1, 50);
    if (pr > 0) drain_pipe();

    const pid_t w = waitpid(pid, &status, WNOHANG);
    if (w == pid) {
      exited = true;
    } else if (w < 0 && errno != EINTR) {
      exited = true;
    }
  }

  drain_pipe();
  close(err_pipe[0]);

  if (cancelled) {
    out_err = "Download cancelled.";
    return false;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code == 127 && stderr_msg.empty()) {
      out_err = "No libcurl.so.4 or curl binary available for HTTPS download.";
    } else {
      out_err = stderr_msg.empty() ? ("curl failed with code " + std::to_string(code)) : stderr_msg;
    }
    return false;
  }
  return true;
}

#endif

}  // namespace

void set_custom_http_downloader(CustomHttpDownloader fn) {
  std::lock_guard<std::mutex> lk(g_custom_http_mtx);
  g_custom_http_fn = std::move(fn);
}

std::vector<CatalogDataset> list_catalog_with_cache_status(const std::string& storage_root) {
  auto items = builtin_tvb_data_catalog();
  const fs::path cache_dir = fs::path(storage_root) / "cache" / "downloads";
  for (auto& item : items) {
    if (!is_safe_filename(item.filename)) {
      item.cached = false;
      continue;
    }
    const fs::path p = cache_dir / item.filename;
    item.cached = safe_file_size(p) > 0;
  }
  return items;
}

DownloadResult download_url_to_file(const std::string& url,
                                    const std::string& dest_path,
                                    const std::atomic<bool>* cancel_flag,
                                    const std::function<void(int64_t, int64_t)>& progress_cb) {
  DownloadResult res;
  if (!is_safe_https_url(url)) {
    res.error = "Invalid or non-HTTPS download URL.";
    return res;
  }

  std::error_code ec;
  fs::create_directories(fs::path(dest_path).parent_path(), ec);
  const std::string part_path =
      dest_path + "." + tvb_gui::Uuid::generate().str().substr(0, 8) + ".part";
  fs::remove(part_path, ec);

  if (cancel_flag && cancel_flag->load()) {
    res.error = "Download cancelled.";
    return res;
  }

  bool handled_by_custom = false;
  std::string custom_err;
  const bool custom_ok = invoke_custom_http_downloader(
      url, part_path, res.bytes, cancel_flag, progress_cb, custom_err, handled_by_custom);
  if (handled_by_custom) {
    if (!custom_ok) {
      fs::remove(part_path, ec);
      res.error = custom_err.empty()
          ? ((cancel_flag && cancel_flag->load()) ? "Download cancelled." : "HTTPS download failed.")
          : custom_err;
      return res;
    }
  } else {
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
  if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc) || uc.nScheme != INTERNET_SCHEME_HTTPS) {
    res.error = "Invalid HTTPS URL.";
    return res;
  }
  HINTERNET hSession = WinHttpOpen(L"tvb-studio/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, nullptr, nullptr, 0);
  if (hSession) {
    WinHttpSetTimeouts(hSession, 15000, 15000, 30000, 30000);
  }
  HINTERNET hConnect = hSession ? WinHttpConnect(hSession, host, uc.nPort, 0) : nullptr;
  HINTERNET hReq = hConnect
      ? WinHttpOpenRequest(hConnect, L"GET", path, nullptr, nullptr, nullptr, WINHTTP_FLAG_SECURE)
      : nullptr;
  bool ok = hReq && WinHttpSendRequest(hReq, nullptr, 0, nullptr, 0, 0, 0) && WinHttpReceiveResponse(hReq, nullptr);
  if (ok) {
    DWORD status = 0, sz = sizeof(status);
    ok = WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                             nullptr, &status, &sz, nullptr) &&
         (status >= 200 && status < 300);
  }
  if (ok) {
    std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      ok = false;
    } else {
      char buf[16384];
      for (;;) {
        if (cancel_flag && cancel_flag->load()) {
          ok = false;
          break;
        }
        DWORD read = 0;
        if (!WinHttpReadData(hReq, buf, sizeof(buf), &read)) {
          ok = false;
          break;
        }
        if (read == 0) break;
        ofs.write(buf, static_cast<std::streamsize>(read));
        if (!ofs.good()) {
          ok = false;
          break;
        }
        res.bytes += static_cast<int64_t>(read);
        if (progress_cb) progress_cb(res.bytes, 0);
      }
      ofs.flush();
      if (!ofs.is_open() || !ofs.good()) ok = false;
    }
  }
  if (hReq) WinHttpCloseHandle(hReq);
  if (hConnect) WinHttpCloseHandle(hConnect);
  if (hSession) WinHttpCloseHandle(hSession);
  if (!ok) {
    fs::remove(part_path, ec);
    res.error = (cancel_flag && cancel_flag->load()) ? "Download cancelled." : "WinHTTP request failed.";
    return res;
  }
#elif TVB_MOBILE_SANDBOX
  fs::remove(part_path, ec);
#if defined(__ANDROID__)
  res.error = "No native Android HTTP downloader registered.";
#elif defined(__EMSCRIPTEN__)
  res.error = "No Emscripten fetch downloader registered.";
#else
  res.error = "No native iOS URLSession downloader registered.";
#endif
  return res;
#else
  std::string curl_err;
  const bool tried_dlopen = try_dlopen_curl(url, part_path, res.bytes, cancel_flag, progress_cb, curl_err);
  if (!tried_dlopen) {
    if (!run_curl_cli_fork(url, part_path, cancel_flag, curl_err)) {
      fs::remove(part_path, ec);
      res.error = curl_err;
      return res;
    }
    res.bytes = static_cast<int64_t>(safe_file_size(part_path));
    if (progress_cb) progress_cb(res.bytes, res.bytes);
  } else if (!curl_err.empty()) {
    fs::remove(part_path, ec);
    res.error = curl_err;
    return res;
  }
#endif
  }

  if (res.bytes <= 0 || safe_file_size(part_path) == 0) {
    fs::remove(part_path, ec);
    res.error = "Downloaded empty payload.";
    return res;
  }
  fs::rename(part_path, dest_path, ec);
  if (ec) {
    fs::remove(part_path, ec);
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
  if (!is_safe_filename(item.filename)) {
    if (err) *err = "Unsafe dataset filename: " + item.filename;
    return false;
  }
  const fs::path dest = fs::path(dao.storage_root()) / "cache" / "downloads" / item.filename;
  if (safe_file_size(dest) == 0) {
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
    if (!is_safe_filename(item.filename)) {
      if (err) *err = "Unsafe dataset filename: " + item.filename;
      return "";
    }
    if (step_cb) {
      step_cb("Downloading " + item.name,
              static_cast<double>(idx) / static_cast<double>(pack.size() + 1));
    }
    const fs::path dest = cache_dir / item.filename;
    if (safe_file_size(dest) == 0) {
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
