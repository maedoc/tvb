// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Android JNI Bridge.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "app/job_manager.hpp"
#include "core/datatypes.hpp"
#include "core/model_catalog_data.hpp"
#include "core/resource_monitor.hpp"
#include "dao/project_dao.hpp"
#include "io/data_downloader.hpp"
#include "io/importers.hpp"
#include "viz/brain_mesh_builder.hpp"
#include "workbench/session_dag.hpp"
#include "workbench/workbench_session.hpp"

#define TVB_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "TVBStudioJNI", __VA_ARGS__)
#define TVB_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "TVBStudioJNI", __VA_ARGS__)

namespace {

using json = nlohmann::json;

// Standard UTF-8 <-> UTF-16 JNI string conversions (avoids ART aborting on 4-byte
// supplementary Unicode characters when passed to Modified-UTF-8 NewStringUTF, and
// replaces unpaired UTF-16 surrogates with U+FFFD instead of emitting invalid CESU-8).
std::string jstring_to_utf8(JNIEnv* env, jstring jstr) {
  if (!jstr) return {};
  const jsize len = env->GetStringLength(jstr);
  if (len <= 0) return {};
  const jchar* chars = env->GetStringChars(jstr, nullptr);
  if (!chars) return {};

  std::string out;
  out.reserve(static_cast<size_t>(len));
  for (jsize i = 0; i < len; ++i) {
    uint32_t cp = chars[i];
    if (cp >= 0xD800u && cp <= 0xDBFFu) {
      if (i + 1 < len && chars[i + 1] >= 0xDC00u && chars[i + 1] <= 0xDFFFu) {
        cp = 0x10000u + (((cp - 0xD800u) << 10) | (static_cast<uint32_t>(chars[i + 1]) - 0xDC00u));
        ++i;
      } else {
        cp = 0xFFFDu;
      }
    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
      cp = 0xFFFDu;
    }

    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }
  env->ReleaseStringChars(jstr, chars);
  return out;
}

jstring utf8_to_jstring(JNIEnv* env, const std::string& s) {
  if (s.empty()) {
    const jchar empty = 0;
    return env->NewString(&empty, 0);
  }
  std::vector<jchar> u16;
  u16.reserve(s.size());
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    uint32_t cp = 0xFFFDu;
    const uint8_t b0 = p[i];
    if (b0 < 0x80u) {
      cp = b0;
      i += 1;
    } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n && (p[i + 1] & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      i += 2;
    } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n &&
               (p[i + 1] & 0xC0u) == 0x80u && (p[i + 2] & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
      i += 3;
    } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n &&
               (p[i + 1] & 0xC0u) == 0x80u && (p[i + 2] & 0xC0u) == 0x80u &&
               (p[i + 3] & 0xC0u) == 0x80u) {
      cp = ((b0 & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) |
           ((p[i + 2] & 0x3Fu) << 6) | (p[i + 3] & 0x3Fu);
      i += 4;
    } else {
      i += 1;
    }
    if (cp <= 0xFFFFu) {
      u16.push_back(static_cast<jchar>(cp));
    } else if (cp <= 0x10FFFFu) {
      cp -= 0x10000u;
      u16.push_back(static_cast<jchar>(0xD800u | (cp >> 10)));
      u16.push_back(static_cast<jchar>(0xDC00u | (cp & 0x3FFu)));
    } else {
      u16.push_back(static_cast<jchar>(0xFFFDu));
    }
  }
  return env->NewString(u16.data(), static_cast<jsize>(u16.size()));
}

std::string json_dump_safe(const json& j) {
  return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string normalize_type_name(const std::string& raw) {
  static const std::string kSuffix = "Index";
  if (raw.size() > kSuffix.size() &&
      raw.compare(raw.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
    return raw.substr(0, raw.size() - kSuffix.size());
  }
  return raw;
}

std::string category_name(tvb_gui::io::DatasetCategory c) {
  switch (c) {
    case tvb_gui::io::DatasetCategory::Connectivity: return "Connectivity";
    case tvb_gui::io::DatasetCategory::Surface: return "Surface";
    case tvb_gui::io::DatasetCategory::RegionMapping: return "Region Mapping";
    case tvb_gui::io::DatasetCategory::Sensors: return "Sensors";
    case tvb_gui::io::DatasetCategory::Projection: return "Projection";
    case tvb_gui::io::DatasetCategory::Archive: return "Archive";
  }
  return "Dataset";
}

const tvb_gui::ModelCatalogEntry* find_catalog_model(const std::string& name) {
  for (const auto& entry : tvb_gui::builtin_model_catalog()) {
    if (entry.name == name) return &entry;
  }
  return nullptr;
}

// Initialized once in JNI_OnLoad; read-only thereafter (thread-safe).
JavaVM* g_jvm = nullptr;
jclass g_http_cls = nullptr;
jmethodID g_http_download_mid = nullptr;
jclass g_brain_payload_cls = nullptr;
jmethodID g_brain_payload_ctor = nullptr;

using ProgressFn = std::function<void(int64_t, int64_t)>;

void register_android_http_downloader_once() {
  static std::once_flag once;
  std::call_once(once, []() {
    tvb_gui::io::set_custom_http_downloader(
        [](const std::string& url,
           const std::string& dest_part_path,
           int64_t& out_bytes,
           const std::atomic<bool>* cancel_flag,
           const ProgressFn& progress_cb,
           std::string& out_err) -> bool {
          if (!g_jvm || !g_http_cls || !g_http_download_mid) {
            out_err = "Android HTTP downloader not initialized.";
            return false;
          }
          JNIEnv* jenv = nullptr;
          bool attached = false;
          const jint env_rc = g_jvm->GetEnv(reinterpret_cast<void**>(&jenv), JNI_VERSION_1_6);
          if (env_rc == JNI_EDETACHED) {
            if (g_jvm->AttachCurrentThread(&jenv, nullptr) != JNI_OK) {
              out_err = "Failed to attach JNI thread for HTTP download.";
              return false;
            }
            attached = true;
          } else if (env_rc != JNI_OK) {
            out_err = "Failed to acquire JNIEnv for HTTP download.";
            return false;
          }

          bool ok = false;
          jstring jurl = utf8_to_jstring(jenv, url);
          jstring jdest = (!jenv->ExceptionCheck() && jurl) ? utf8_to_jstring(jenv, dest_part_path) : nullptr;
          if (!jurl || !jdest || jenv->ExceptionCheck()) {
            jenv->ExceptionClear();
            if (jurl) jenv->DeleteLocalRef(jurl);
            if (jdest) jenv->DeleteLocalRef(jdest);
            out_err = "OOM allocating download parameters.";
          } else {
            const jlong cancel_ptr = reinterpret_cast<jlong>(cancel_flag);
            const jlong progress_ptr = progress_cb ? reinterpret_cast<jlong>(&progress_cb) : 0L;
            auto jres = reinterpret_cast<jstring>(jenv->CallStaticObjectMethod(
                g_http_cls, g_http_download_mid, jurl, jdest, cancel_ptr, progress_ptr));
            jenv->DeleteLocalRef(jurl);
            jenv->DeleteLocalRef(jdest);

            if (jenv->ExceptionCheck()) {
              jenv->ExceptionClear();
              out_err = "Unexpected Java exception during HTTPS download.";
            } else if (jres) {
              const std::string res_str = jstring_to_utf8(jenv, jres);
              jenv->DeleteLocalRef(jres);
              try {
                const json j = json::parse(res_str);
                ok = j.value("ok", false);
                out_bytes = j.value("bytes", int64_t{0});
                if (!ok) {
                  out_err = j.value("error", std::string("HTTPS download failed."));
                } else if (progress_cb) {
                  progress_cb(out_bytes, out_bytes);
                }
              } catch (...) {
                out_err = "Malformed download result JSON.";
              }
            } else {
              out_err = "Empty download callback response.";
            }
          }

          if (attached) {
            g_jvm->DetachCurrentThread();
          }
          return ok;
        });
  });
}

struct BrainMeshSlot {
  uint64_t last_used_tick = 0;
  std::optional<tvb_gui::SurfaceData> surface;
  std::optional<tvb_gui::RegionMappingData> rm;
  std::optional<tvb_gui::ConnectivityData> conn;
  std::optional<tvb_gui::SensorsData> sensors;
  std::optional<tvb_gui::TractsData> tracts;
  std::optional<tvb_gui::TimeSeriesData> ts;
  std::optional<tvb_gui::MosaicConfigData> mosaic;
  tvb_gui::viz::BrainMeshOptions opt{};
  tvb_gui::viz::BrainMeshOutput out{};
};

struct CoreContext {
  static constexpr size_t kMaxMeshSlots = 6;

  std::string storage_root;
  int64_t default_project_id = 1;
  std::atomic<int64_t> active_project_id{1};

  std::unique_ptr<tvb_gui::dao::ProjectDao> dao;
  std::unique_ptr<tvb_gui::app::JobManager> jobs;
  std::unique_ptr<tvb_gui::core::ResourceMonitor> res_mon;
  std::unique_ptr<tvb::workbench::WorkbenchSession> workbench;
  std::unique_ptr<tvb::workbench::SessionDAG> session;

  std::recursive_mutex session_mtx;
  std::mutex res_mon_mtx;
  std::mutex mesh_mtx;
  uint64_t mesh_lru_clock = 0;
  std::unordered_map<std::string, BrainMeshSlot> mesh_slots;

  ~CoreContext() {
    try {
      if (jobs) {
        jobs->cancel_all();
        jobs->wait();
      }
      if (dao) {
        dao->close();
      }
    } catch (...) {
    }
  }

  BrainMeshSlot& get_or_create_mesh_slot_locked(const std::string& cell_key) {
    const std::string key = cell_key.empty() ? "_default" : cell_key;
    auto it = mesh_slots.find(key);
    if (it != mesh_slots.end()) {
      it->second.last_used_tick = ++mesh_lru_clock;
      return it->second;
    }
    if (mesh_slots.size() >= kMaxMeshSlots) {
      auto oldest = mesh_slots.begin();
      for (auto cur = mesh_slots.begin(); cur != mesh_slots.end(); ++cur) {
        if (cur->second.last_used_tick < oldest->second.last_used_tick) {
          oldest = cur;
        }
      }
      mesh_slots.erase(oldest);
    }
    auto& slot = mesh_slots[key];
    slot.last_used_tick = ++mesh_lru_clock;
    return slot;
  }

  void evict_cell_mesh(const std::string& cell_id) {
    if (cell_id.empty()) return;
    std::lock_guard<std::mutex> lk(mesh_mtx);
    mesh_slots.erase(cell_id);
  }

  void clear_all_meshes() {
    std::lock_guard<std::mutex> lk(mesh_mtx);
    mesh_slots.clear();
  }

  void evict_cached_gid(const std::string& gid) {
    if (gid.empty()) return;
    std::lock_guard<std::mutex> lk(mesh_mtx);
    for (auto& kv : mesh_slots) {
      auto& s = kv.second;
      if (s.surface && s.surface->gid.str() == gid) s.surface.reset();
      if (s.rm && s.rm->gid.str() == gid) s.rm.reset();
      if (s.conn && s.conn->gid.str() == gid) s.conn.reset();
      if (s.sensors && s.sensors->gid.str() == gid) s.sensors.reset();
      if (s.tracts && s.tracts->gid.str() == gid) s.tracts.reset();
      if (s.ts && s.ts->gid.str() == gid) s.ts.reset();
      if (s.mosaic && s.mosaic->gid.str() == gid) s.mosaic.reset();
    }
  }

  std::string snapshot_json_locked() const {
    if (!session) return "{}";
    json j = session->to_json();
    json active_ids = json::array();
    for (const auto* c : session->active_branch_cells()) {
      active_ids.push_back(c->id);
    }
    j["active_branch_cell_ids"] = std::move(active_ids);
    j["stale_count"] = session->stale_count();
    j["running_or_queued_count"] = session->running_or_queued_count();
    return json_dump_safe(j);
  }
};

// Thread-safe handle table backed by std::shared_ptr<CoreContext> so concurrent
// Dispatchers.IO JNI calls can never dereference a destroyed CoreContext.
std::mutex g_ctx_mtx;
std::unordered_map<jlong, std::shared_ptr<CoreContext>> g_ctx_table;
std::atomic<jlong> g_next_handle{1};

jlong register_ctx(std::shared_ptr<CoreContext> ctx) {
  const jlong id = g_next_handle.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(g_ctx_mtx);
  g_ctx_table.emplace(id, std::move(ctx));
  return id;
}

std::shared_ptr<CoreContext> acquire_ctx(jlong handle) {
  if (handle <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(g_ctx_mtx);
  auto it = g_ctx_table.find(handle);
  return (it != g_ctx_table.end()) ? it->second : nullptr;
}

std::shared_ptr<CoreContext> detach_ctx(jlong handle) {
  if (handle <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(g_ctx_mtx);
  auto it = g_ctx_table.find(handle);
  if (it == g_ctx_table.end()) return nullptr;
  auto ctx = std::move(it->second);
  g_ctx_table.erase(it);
  return ctx;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  g_jvm = vm;
  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || !env) {
    return JNI_ERR;
  }

  jclass http_local = env->FindClass("org/thevirtualbrain/studio/bridge/NativeHttpDownloader");
  if (http_local && !env->ExceptionCheck()) {
    jmethodID mid = env->GetStaticMethodID(
        http_local, "downloadToFile", "(Ljava/lang/String;Ljava/lang/String;JJ)Ljava/lang/String;");
    if (mid && !env->ExceptionCheck()) {
      g_http_cls = reinterpret_cast<jclass>(env->NewGlobalRef(http_local));
      g_http_download_mid = mid;
    } else {
      env->ExceptionClear();
      TVB_LOGE("JNI_OnLoad: missing NativeHttpDownloader.downloadToFile");
    }
    env->DeleteLocalRef(http_local);
  } else {
    env->ExceptionClear();
    TVB_LOGE("JNI_OnLoad: missing NativeHttpDownloader class");
  }

  jclass payload_local = env->FindClass("org/thevirtualbrain/studio/bridge/BrainMeshNativePayload");
  if (payload_local && !env->ExceptionCheck()) {
    jmethodID ctor = env->GetMethodID(payload_local, "<init>", "([F[I[FFFFFDIIILjava/lang/String;)V");
    if (ctor && !env->ExceptionCheck()) {
      g_brain_payload_cls = reinterpret_cast<jclass>(env->NewGlobalRef(payload_local));
      g_brain_payload_ctor = ctor;
    } else {
      env->ExceptionClear();
      TVB_LOGE("JNI_OnLoad: missing BrainMeshNativePayload ctor");
    }
    env->DeleteLocalRef(payload_local);
  } else {
    env->ExceptionClear();
    TVB_LOGE("JNI_OnLoad: missing BrainMeshNativePayload class");
  }

  register_android_http_downloader_once();
  return JNI_VERSION_1_6;
}

#define JNI_FN(ret, name) \
  extern "C" JNIEXPORT ret JNICALL Java_org_thevirtualbrain_studio_bridge_TvbNativeBridge_##name

#define TVB_JNI_TRY try {
#define TVB_JNI_CATCH(fallback) \
  } catch (const std::exception& ex) { \
    TVB_LOGE("%s C++ exception: %s", __func__, ex.what()); \
    return (fallback); \
  } catch (...) { \
    TVB_LOGE("%s unknown C++ exception", __func__); \
    return (fallback); \
  }
#define TVB_JNI_CATCH_VOID \
  } catch (const std::exception& ex) { \
    TVB_LOGE("%s C++ exception: %s", __func__, ex.what()); \
  } catch (...) { \
    TVB_LOGE("%s unknown C++ exception", __func__); \
  }

// Private callbacks invoked by Kotlin NativeHttpDownloader loop.
extern "C" JNIEXPORT jboolean JNICALL
Java_org_thevirtualbrain_studio_bridge_NativeHttpDownloader_nativeIsCancelled(
    JNIEnv*, jclass, jlong cancel_ptr) {
  if (cancel_ptr == 0) return JNI_FALSE;
  const auto* flag = reinterpret_cast<const std::atomic<bool>*>(cancel_ptr);
  return flag->load(std::memory_order_relaxed) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_org_thevirtualbrain_studio_bridge_NativeHttpDownloader_nativeReportProgress(
    JNIEnv*, jclass, jlong progress_ptr, jlong downloaded, jlong total) {
  if (progress_ptr == 0) return;
  try {
    const auto* fn = reinterpret_cast<const ProgressFn*>(progress_ptr);
    if (fn && *fn) {
      (*fn)(static_cast<int64_t>(downloaded), static_cast<int64_t>(total));
    }
  } catch (...) {
  }
}

// MARK: - Lifecycle & Project Binding

JNI_FN(jlong, nativeInit)(JNIEnv* env, jclass, jstring jstorage_root) {
  TVB_JNI_TRY
  register_android_http_downloader_once();
  auto ctx = std::make_shared<CoreContext>();
  ctx->storage_root = jstring_to_utf8(env, jstorage_root);
  ctx->dao = std::make_unique<tvb_gui::dao::ProjectDao>(ctx->storage_root);
  std::string err;
  if (!ctx->dao->open(&err)) {
    TVB_LOGE("ProjectDao::open failed: %s", err.c_str());
    return 0;
  }
  const auto def_proj = ctx->dao->ensure_default_project();
  ctx->default_project_id = def_proj.id;
  ctx->active_project_id.store(def_proj.id, std::memory_order_relaxed);
  ctx->jobs = std::make_unique<tvb_gui::app::JobManager>();
  ctx->res_mon = std::make_unique<tvb_gui::core::ResourceMonitor>();
  ctx->workbench = std::make_unique<tvb::workbench::WorkbenchSession>();
  ctx->workbench->bind_project(ctx->dao.get(), def_proj.id, ctx->jobs.get());
  ctx->session = std::make_unique<tvb::workbench::SessionDAG>();
  ctx->session->bind(ctx->workbench.get(), ctx->dao.get(), def_proj.id, ctx->jobs.get());
  TVB_LOGI("Initialized TVB core at %s (default project %lld)",
           ctx->storage_root.c_str(), static_cast<long long>(def_proj.id));
  return register_ctx(std::move(ctx));
  TVB_JNI_CATCH(0)
}

JNI_FN(void, nativeDestroy)(JNIEnv*, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = detach_ctx(handle);
  if (!ctx) return;
  if (ctx->jobs) {
    ctx->jobs->cancel_all();
  }
  // Drop final shared_ptr off the calling thread so Main-thread onCleared() never ANRs
  // while waiting for an in-flight worker/HTTP job to cancel and exit.
  std::thread([c = std::move(ctx)]() mutable { c.reset(); }).detach();
  TVB_JNI_CATCH_VOID
}

JNI_FN(jlong, nativeDefaultProjectId)(JNIEnv*, jclass, jlong handle) {
  auto ctx = acquire_ctx(handle);
  return ctx ? static_cast<jlong>(ctx->default_project_id) : 1;
}

JNI_FN(void, nativeBindProject)(JNIEnv*, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const int64_t pid = static_cast<int64_t>(project_id);
  ctx->active_project_id.store(pid, std::memory_order_relaxed);
  ctx->clear_all_meshes();
  if (ctx->workbench) {
    ctx->workbench->bind_project(ctx->dao.get(), pid, ctx->jobs.get());
  }
  if (ctx->session) {
    ctx->session->bind(ctx->workbench.get(), ctx->dao.get(), pid, ctx->jobs.get());
  }
  TVB_JNI_CATCH_VOID
}

// MARK: - Reactive SessionDAG Engine

JNI_FN(jstring, nativeWorkbenchToolsJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return utf8_to_jstring(env, ctx->workbench ? ctx->workbench->list_tools_json("") : "[]");
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeWorkbenchWorkflowsJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return utf8_to_jstring(env, ctx->workbench ? ctx->workbench->list_workflows_json("") : "[]");
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeSessionNew)(JNIEnv* env, jclass, jlong handle, jstring jtitle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "{}");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string t = jstring_to_utf8(env, jtitle);
  ctx->session->new_session(t.empty() ? "Untitled Session" : t);
  ctx->clear_all_meshes();
  ctx->session->save_to_dao(nullptr);
  return utf8_to_jstring(env, ctx->snapshot_json_locked());
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

JNI_FN(jstring, nativeSessionLoadLatest)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "{}");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  std::string err;
  if (!ctx->session->load_latest_from_dao(&err)) {
    ctx->session->new_session("Untitled Session");
    ctx->session->save_to_dao(nullptr);
  }
  return utf8_to_jstring(env, ctx->snapshot_json_locked());
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

JNI_FN(jstring, nativeSessionLoadById)(JNIEnv* env, jclass, jlong handle, jstring jid) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "{}");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  std::string err;
  if (!ctx->session->load_from_dao(jstring_to_utf8(env, jid), &err)) {
    TVB_LOGE("load_from_dao failed: %s", err.c_str());
  } else {
    ctx->clear_all_meshes();
  }
  return utf8_to_jstring(env, ctx->snapshot_json_locked());
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

JNI_FN(jstring, nativeSessionListJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  const int64_t pid = ctx->active_project_id.load(std::memory_order_relaxed);
  for (const auto& r : ctx->dao->list_sessions(pid)) {
    arr.push_back({
        {"id", r.id},
        {"project_id", r.project_id},
        {"title", r.title},
        {"active_branch", r.active_branch},
        {"updated_at", r.updated_at},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeSessionSnapshotJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx) return utf8_to_jstring(env, "{}");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return utf8_to_jstring(env, ctx->snapshot_json_locked());
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

JNI_FN(jstring, nativeSessionAddCell)(
    JNIEnv* env, jclass, jlong handle, jstring jtool_id, jstring jparams_json,
    jstring jafter_id, jboolean jauto_run) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  json overrides = json::object();
  const std::string pstr = jstring_to_utf8(env, jparams_json);
  if (!pstr.empty()) {
    try {
      auto parsed = json::parse(pstr);
      if (parsed.is_object()) overrides = std::move(parsed);
    } catch (...) {
    }
  }
  const std::string cid = ctx->session->add_cell(
      jstring_to_utf8(env, jtool_id), overrides, jstring_to_utf8(env, jafter_id),
      jauto_run == JNI_TRUE);
  return utf8_to_jstring(env, cid);
  TVB_JNI_CATCH(utf8_to_jstring(env, ""))
}

JNI_FN(jstring, nativeSessionAddWorkflow)(
    JNIEnv* env, jclass, jlong handle, jstring jwf_id, jstring jafter_id, jboolean jauto_run) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const auto ids = ctx->session->add_workflow(
      jstring_to_utf8(env, jwf_id), jstring_to_utf8(env, jafter_id), jauto_run == JNI_TRUE);
  return utf8_to_jstring(env, json_dump_safe(json(ids)));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jboolean, nativeSessionRemoveCell)(JNIEnv* env, jclass, jlong handle, jstring jcell_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string cid = jstring_to_utf8(env, jcell_id);
  const bool ok = ctx->session->remove_cell(cid);
  if (ok) ctx->evict_cell_mesh(cid);
  return ok ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(void, nativeSessionSetCellParam)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jstring jparam_name, jstring jval_json) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string vstr = jstring_to_utf8(env, jval_json);
  json val;
  try {
    val = json::parse(vstr);
  } catch (...) {
    val = vstr;
  }
  ctx->session->set_cell_param(
      jstring_to_utf8(env, jcell_id), jstring_to_utf8(env, jparam_name), val);
  TVB_JNI_CATCH_VOID
}

JNI_FN(jboolean, nativeSessionSetCellParams)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jstring jparams_json) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string cid = jstring_to_utf8(env, jcell_id);
  if (!ctx->session->find_cell(cid)) return JNI_FALSE;
  const std::string pstr = jstring_to_utf8(env, jparams_json);
  if (pstr.empty()) return JNI_FALSE;
  json patch = json::parse(pstr);
  if (!patch.is_object()) return JNI_FALSE;
  ctx->session->set_cell_params(cid, patch);
  return JNI_TRUE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(void, nativeSessionSetCellBinding)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jstring jport, jstring jtarget) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  ctx->session->set_cell_binding(
      jstring_to_utf8(env, jcell_id), jstring_to_utf8(env, jport), jstring_to_utf8(env, jtarget));
  TVB_JNI_CATCH_VOID
}

JNI_FN(jstring, nativeSessionCompatibleSourcesJson)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jstring jport) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const auto srcs = ctx->session->compatible_sources_for_port(
      jstring_to_utf8(env, jcell_id), jstring_to_utf8(env, jport));
  return utf8_to_jstring(env, json_dump_safe(json(srcs)));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jboolean, nativeSessionRunCell)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jboolean jcascade) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->run_cell(jstring_to_utf8(env, jcell_id), jcascade == JNI_TRUE, false)
             ? JNI_TRUE
             : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jint, nativeSessionRunStale)(JNIEnv*, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return 0;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return static_cast<jint>(ctx->session->run_stale_cells(false));
  TVB_JNI_CATCH(0)
}

JNI_FN(jboolean, nativeSessionRunAllBlocking)(JNIEnv*, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->run_all_blocking() ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jboolean, nativeSessionPollAsync)(JNIEnv*, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->poll_async_completions() ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jstring, nativeSessionForkBranch)(
    JNIEnv* env, jclass, jlong handle, jstring jafter_id, jstring jname) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return utf8_to_jstring(env, ctx->session->fork_branch(
      jstring_to_utf8(env, jafter_id), jstring_to_utf8(env, jname)));
  TVB_JNI_CATCH(utf8_to_jstring(env, ""))
}

JNI_FN(jboolean, nativeSessionSwitchBranch)(JNIEnv* env, jclass, jlong handle, jstring jbranch_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->switch_branch(jstring_to_utf8(env, jbranch_id)) ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(void, nativeSessionSetAutoRerunPolicy)(
    JNIEnv*, jclass, jlong handle, jdouble threshold_ms, jboolean enabled, jboolean always_all) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  auto& pol = ctx->session->policy_mut();
  pol.threshold_ms = threshold_ms;
  pol.enabled = (enabled == JNI_TRUE);
  pol.always_rerun_all = (always_all == JNI_TRUE);
  ctx->session->save_to_dao(nullptr);
  TVB_JNI_CATCH_VOID
}

JNI_FN(jstring, nativeSessionSuggestNextJson)(
    JNIEnv* env, jclass, jlong handle, jstring janchor, jstring jquery) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const auto items = ctx->session->suggest_next(
      jstring_to_utf8(env, janchor), jstring_to_utf8(env, jquery));
  json arr = json::array();
  for (const auto& it : items) {
    arr.push_back({
        {"is_workflow", it.is_workflow},
        {"id", it.id},
        {"title", it.title},
        {"category", it.category},
        {"description", it.description},
        {"match_score", it.match_score},
        {"type_compatible", it.type_compatible},
        {"matched_input_hint", it.matched_input_hint},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jboolean, nativeSessionSave)(JNIEnv*, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->save_to_dao(nullptr) ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

// MARK: - Granular Workbench Helpers

JNI_FN(void, nativeSetSessionTitle)(JNIEnv* env, jclass, jlong handle, jstring jtitle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string t = jstring_to_utf8(env, jtitle);
  if (t.empty()) return;
  ctx->session->set_title(t);
  ctx->session->save_to_dao(nullptr);
  TVB_JNI_CATCH_VOID
}

JNI_FN(jboolean, nativeRenameBranch)(
    JNIEnv* env, jclass, jlong handle, jstring jbranch_id, jstring jnew_name) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) return JNI_FALSE;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const std::string bid = jstring_to_utf8(env, jbranch_id);
  const std::string nm = jstring_to_utf8(env, jnew_name);
  if (bid.empty() || nm.empty()) return JNI_FALSE;
  const bool ok = ctx->session->rename_branch(bid, nm);
  if (ok) ctx->session->save_to_dao(nullptr);
  return ok ? JNI_TRUE : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jstring, nativeConnectivityRegionsJsonForCell)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session || !ctx->dao) return utf8_to_jstring(env, "[]");
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const auto* cell = ctx->session->find_cell(jstring_to_utf8(env, jcell_id));
  if (!cell) return utf8_to_jstring(env, "[]");

  auto resolve_binding_gid = [&](const std::string& port, const std::string& filter) -> std::string {
    auto it = cell->input_bindings.find(port);
    if (it == cell->input_bindings.end() || it->second.empty()) return {};
    const std::string& tgt = it->second;
    if (tgt.rfind("gid:", 0) == 0) return tgt.substr(4);
    if (tgt.rfind("cell:", 0) == 0) {
      if (const auto* src = ctx->session->find_cell(tgt.substr(5))) {
        for (size_t i = 0; i < src->output_gids.size(); ++i) {
          const std::string ty = (i < src->output_types.size()) ? src->output_types[i] : "";
          if (tvb::workbench::datatype_matches_filter(ty, filter)) return src->output_gids[i];
        }
        if (!src->output_gids.empty()) return src->output_gids.front();
      }
    }
    return {};
  };

  std::string conn_gid = resolve_binding_gid("conn_gid", "Connectivity");
  std::string base_mos_gid = resolve_binding_gid("mosaic_gid", "MosaicNetwork");

  std::optional<tvb_gui::MosaicConfigData> base_mos;
  if (!base_mos_gid.empty()) base_mos = ctx->dao->load_mosaic(base_mos_gid);
  if (conn_gid.empty() && base_mos && !base_mos->connectivity_gid.is_null()) {
    conn_gid = base_mos->connectivity_gid.str();
  }
  if (conn_gid.empty()) {
    const auto recs = ctx->dao->list_datatypes(ctx->active_project_id.load(std::memory_order_relaxed), "");
    for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
      if (tvb::workbench::datatype_matches_filter(it->type, "Connectivity")) {
        conn_gid = it->gid;
        break;
      }
    }
  }
  auto conn_opt = conn_gid.empty() ? std::nullopt : ctx->dao->load_connectivity(conn_gid);
  if (!conn_opt || conn_opt->number_of_regions <= 0) return utf8_to_jstring(env, "[]");

  std::optional<tvb_gui::MosaicConfigData> own_mos;
  if (!cell->output_gids.empty()) own_mos = ctx->dao->load_mosaic(cell->output_gids.front());

  std::string req_name;
  if (cell->params.is_object()) {
    auto nit = cell->params.find("name");
    if (nit != cell->params.end() && nit->is_string()) req_name = nit->get<std::string>();
  }
  std::string own_subnet_name = req_name;
  std::set<int32_t> cur_selected;
  if (own_mos && !own_mos->subnets.empty()) {
    const tvb_gui::SubnetworkConfig* found = nullptr;
    if (!req_name.empty()) {
      for (const auto& sn : own_mos->subnets) {
        if (sn.name == req_name) {
          found = &sn;
          break;
        }
      }
    }
    if (!found) found = &own_mos->subnets.back();
    own_subnet_name = found->name;
    for (int32_t ni : found->node_indices) cur_selected.insert(ni);
  }

  std::unordered_map<int32_t, std::string> owners;
  if (base_mos) {
    for (size_t si = 0; si < base_mos->subnets.size(); ++si) {
      const auto& sn = base_mos->subnets[si];
      if (!own_subnet_name.empty() && sn.name == own_subnet_name) continue;
      const std::string tag = "s" + std::to_string(si) + ":" + sn.name;
      for (int32_t ni : sn.node_indices) owners[ni] = tag;
    }
  }

  const int N = static_cast<int>(conn_opt->number_of_regions);
  json arr = json::array();
  for (int i = 0; i < N; ++i) {
    const std::string lbl = (static_cast<size_t>(i) < conn_opt->region_labels.size() &&
                             !conn_opt->region_labels[static_cast<size_t>(i)].empty())
                                ? conn_opt->region_labels[static_cast<size_t>(i)]
                                : ("R" + std::to_string(i));
    std::string hemi;
    if (static_cast<size_t>(i) < conn_opt->hemispheres.size()) {
      hemi = conn_opt->hemispheres[static_cast<size_t>(i)] ? "R" : "L";
    } else if (!lbl.empty()) {
      const char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(lbl[0])));
      if (c0 == 'l') hemi = "L";
      else if (c0 == 'r') hemi = "R";
    }
    const bool cortical = (static_cast<size_t>(i) < conn_opt->cortical.size())
                              ? (conn_opt->cortical[static_cast<size_t>(i)] != 0)
                              : true;
    auto oit = owners.find(i);
    arr.push_back({
        {"idx", i},
        {"label", lbl},
        {"hemi", hemi},
        {"cortical", cortical},
        {"owner", oit != owners.end() ? oit->second : ""},
        {"selected", cur_selected.count(i) > 0},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeModelCatalogParamsJson)(JNIEnv* env, jclass, jstring jmodel_name) {
  TVB_JNI_TRY
  const auto* cat = find_catalog_model(jstring_to_utf8(env, jmodel_name));
  if (!cat) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  for (const auto& p : cat->params) {
    arr.push_back({
        {"name", p.name},
        {"label", p.label},
        {"default_val", p.default_val},
        {"lo", p.lo},
        {"hi", p.hi},
        {"step", p.step},
        {"doc", p.doc},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeProjectLibraryJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  const int64_t pid = ctx->active_project_id.load(std::memory_order_relaxed);
  json arr = json::array();
  for (const auto& r : ctx->dao->list_datatypes(pid, "")) {
    arr.push_back({
        {"gid", r.gid},
        {"type", normalize_type_name(r.type)},
        {"raw_type", r.type},
        {"title", r.title},
        {"shape_summary", r.shape_summary},
        {"disk_size", r.disk_size},
        {"origin_session_id", tvb_gui::dao::ProjectDao::extract_origin_session_id(r)},
        {"create_date", r.create_date},
        {"subject", r.subject},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jboolean, nativeRenameDatatypeGid)(
    JNIEnv* env, jclass, jlong handle, jstring jgid, jstring jnew_title) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return JNI_FALSE;
  const std::string g = jstring_to_utf8(env, jgid);
  const std::string t = jstring_to_utf8(env, jnew_title);
  if (g.empty() || t.empty()) return JNI_FALSE;
  auto rec = ctx->dao->find_record(g);
  if (!rec) return JNI_FALSE;
  std::string err;
  return ctx->dao->update_datatype_metadata(g, t, rec->subject, rec->state, rec->user_tags, &err)
             ? JNI_TRUE
             : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jboolean, nativeDeleteDatatypeGid)(JNIEnv* env, jclass, jlong handle, jstring jgid) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return JNI_FALSE;
  const std::string g = jstring_to_utf8(env, jgid);
  std::string err;
  const int64_t pid = ctx->active_project_id.load(std::memory_order_relaxed);
  if (!ctx->dao->delete_datatype(pid, g, &err)) return JNI_FALSE;
  ctx->evict_cached_gid(g);
  return JNI_TRUE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jstring, nativeImportFileIntoCell)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jstring jpath) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->session) {
    return utf8_to_jstring(env, json_dump_safe({{"ok", false}, {"error", "Session unavailable."}}));
  }
  const std::string cid = jstring_to_utf8(env, jcell_id);
  const std::string path = jstring_to_utf8(env, jpath);
  if (cid.empty() || path.empty()) {
    return utf8_to_jstring(env, json_dump_safe({{"ok", false}, {"error", "Cell ID and path required."}}));
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) {
    return utf8_to_jstring(env, json_dump_safe({{"ok", false}, {"error", "File does not exist."}}));
  }
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (!ctx->session->find_cell(cid)) {
    return utf8_to_jstring(env, json_dump_safe({{"ok", false}, {"error", "Target cell not found."}}));
  }
  ctx->session->set_cell_param(cid, "path", path);
  const auto* cell = ctx->session->find_cell(cid);
  if (!cell) {
    return utf8_to_jstring(env, json_dump_safe({{"ok", false}, {"error", "Cell was removed."}}));
  }
  if (cell->state == tvb::workbench::CellState::Error) {
    return utf8_to_jstring(env, json_dump_safe({
        {"ok", false},
        {"error", cell->error.empty() ? "Import failed." : cell->error},
    }));
  }
  if (cell->state != tvb::workbench::CellState::Clean &&
      cell->state != tvb::workbench::CellState::Running &&
      cell->state != tvb::workbench::CellState::Queued) {
    const bool ran = ctx->session->run_cell(cid, true, false);
    cell = ctx->session->find_cell(cid);
    if (!ran || (cell && cell->state == tvb::workbench::CellState::Error)) {
      return utf8_to_jstring(env, json_dump_safe({
          {"ok", false},
          {"error", (cell && !cell->error.empty()) ? cell->error : "Failed running import cell."},
      }));
    }
  }
  return utf8_to_jstring(env, json_dump_safe({{"ok", true}}));
  TVB_JNI_CATCH(utf8_to_jstring(env, R"({"ok":false,"error":"Unexpected C++ error."})"))
}

// MARK: - Projects, Datatypes, Catalog & Connectivity Tools

JNI_FN(jstring, nativeListProjectsJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  for (const auto& s : ctx->dao->list_project_summaries()) {
    arr.push_back({
        {"project_id", s.project.id},
        {"name", s.project.name},
        {"description", s.project.description},
        {"gid", s.project.gid},
        {"last_updated", s.project.last_updated},
        {"datatype_count", s.datatype_count},
        {"disk_bytes", s.disk_bytes},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeCreateProjectJson)(
    JNIEnv* env, jclass, jlong handle, jstring jname, jstring jdesc) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) {
    return utf8_to_jstring(env, R"({"ok":false,"error":"DAO unavailable."})");
  }
  std::string err;
  auto created = ctx->dao->create_project(
      jstring_to_utf8(env, jname), jstring_to_utf8(env, jdesc), &err);
  if (!created) {
    return utf8_to_jstring(env, json_dump_safe({
        {"ok", false},
        {"error", err.empty() ? "Could not create project." : err},
    }));
  }
  return utf8_to_jstring(env, json_dump_safe({
      {"ok", true},
      {"project_id", created->id},
      {"name", created->name},
      {"description", created->description},
      {"gid", created->gid},
  }));
  TVB_JNI_CATCH(utf8_to_jstring(env, R"({"ok":false,"error":"Unexpected C++ error."})"))
}

JNI_FN(jstring, nativeDeleteProjectJson)(JNIEnv* env, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !ctx->jobs) {
    return utf8_to_jstring(env, R"({"ok":false,"error":"DAO unavailable."})");
  }
  const int64_t pid = static_cast<int64_t>(project_id);
  ctx->jobs->cancel_jobs_for_project(pid);
  auto busy = [&]() -> bool {
    const auto snap = ctx->jobs->queue_snapshot();
    if (snap.has_active && snap.active_project_id == pid) return true;
    for (const auto& q : snap.queued) {
      if (q.project_id == pid) return true;
    }
    return false;
  };
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (busy() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  if (busy()) {
    return utf8_to_jstring(env, json_dump_safe({
        {"ok", false},
        {"error", "Project has an active job still cancelling. Try again shortly."},
    }));
  }
  std::string err;
  if (!ctx->dao->delete_project(pid, &err)) {
    return utf8_to_jstring(env, json_dump_safe({
        {"ok", false},
        {"error", err.empty() ? "Could not delete project." : err},
    }));
  }
  ctx->clear_all_meshes();
  return utf8_to_jstring(env, R"({"ok":true})");
  TVB_JNI_CATCH(utf8_to_jstring(env, R"({"ok":false,"error":"Unexpected C++ error."})"))
}

JNI_FN(jstring, nativeListDatatypesJson)(
    JNIEnv* env, jclass, jlong handle, jlong project_id, jstring jfilter) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  for (const auto& r : ctx->dao->list_datatypes(
           static_cast<int64_t>(project_id), jstring_to_utf8(env, jfilter))) {
    arr.push_back({
        {"datatype_id", r.id},
        {"gid", r.gid},
        {"type_name", normalize_type_name(r.type)},
        {"title", r.title},
        {"subject", r.subject},
        {"state", r.state},
        {"create_date", r.create_date},
        {"shape_summary", r.shape_summary},
        {"h5_path", r.h5_path},
        {"disk_size", r.disk_size},
        {"is_linked", r.is_linked},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeProvenanceEdgesJson)(JNIEnv* env, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  for (const auto& e : ctx->dao->get_provenance_edges(static_cast<int64_t>(project_id))) {
    arr.push_back({
        {"op_id", e.op_id},
        {"op_name", e.op_name},
        {"input_gid", e.input_gid},
        {"output_gid", e.output_gid},
        {"role", e.role},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeImportFileJson)(
    JNIEnv* env, jclass, jlong handle, jstring jpath, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) {
    return utf8_to_jstring(env, R"({"ok":false,"message":"DAO unavailable."})");
  }
  // ProjectDao uses its own internal db_mutex_; no need to block session_mtx.
  auto res = tvb_gui::io::import_file_auto(
      *ctx->dao, static_cast<int64_t>(project_id), jstring_to_utf8(env, jpath));
  return utf8_to_jstring(env, json_dump_safe({
      {"ok", res.ok},
      {"detected_kind", res.detected_kind},
      {"imported_gids", res.imported_gids},
      {"imported_types", res.imported_types},
      {"message", res.message},
  }));
  TVB_JNI_CATCH(utf8_to_jstring(env, R"({"ok":false,"message":"Import failed."})"))
}

JNI_FN(jboolean, nativeCreateOfflineTestKit)(JNIEnv*, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !ctx->jobs) return JNI_FALSE;
  const int64_t pid = static_cast<int64_t>(project_id);
  std::string err;
  const int64_t op_id = ctx->dao->register_operation(pid, "OfflineTestKit", "4-FINISHED");

  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(16, 0.25);
  conn.title = "Synthetic Connectome (16 regions)";
  conn.subject = "DemoSubject";
  if (!ctx->dao->store_connectivity(pid, conn, op_id, {}, &err)) return JNI_FALSE;

  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(16, 28, 65.0);
  surf.title = "Synthetic Cortical Sphere";
  surf.subject = "DemoSubject";
  if (!ctx->dao->store_surface(pid, surf, op_id, {}, &err)) return JNI_FALSE;

  tvb_gui::RegionMappingData rm;
  rm.title = "Synthetic Region Mapping (16 regions)";
  rm.subject = "DemoSubject";
  rm.connectivity_gid = conn.gid;
  rm.surface_gid = surf.gid;
  rm.array_data.resize(static_cast<size_t>(surf.number_of_vertices), 0);
  for (int64_t vi = 0; vi < surf.number_of_vertices; ++vi) {
    const double vx = surf.vertices[static_cast<size_t>(vi * 3 + 0)];
    const double vy = surf.vertices[static_cast<size_t>(vi * 3 + 1)];
    const double vz = surf.vertices[static_cast<size_t>(vi * 3 + 2)];
    int best = 0;
    double best_d2 = std::numeric_limits<double>::max();
    for (int64_t r = 0; r < conn.number_of_regions; ++r) {
      const double dx = vx - conn.centres[static_cast<size_t>(r * 3 + 0)];
      const double dy = vy - conn.centres[static_cast<size_t>(r * 3 + 1)];
      const double dz = vz - conn.centres[static_cast<size_t>(r * 3 + 2)];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) {
        best_d2 = d2;
        best = static_cast<int>(r);
      }
    }
    rm.array_data[static_cast<size_t>(vi)] = best;
  }
  if (!ctx->dao->store_region_mapping(pid, rm, op_id, {conn.gid.str(), surf.gid.str()}, &err)) {
    return JNI_FALSE;
  }

  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn, "Generic2dOscillator");
  mosaic.title = "Demo Generic2dOscillator Mosaic";
  mosaic.subject = "DemoSubject";
  mosaic.surface_gid = surf.gid;
  mosaic.region_mapping_gid = rm.gid;
  mosaic.simulation_length_ms = 500.0;
  if (!mosaic.subnets.empty()) {
    mosaic.subnets[0].noise_nsig = 0.002;
    mosaic.subnets[0].integrator = tvb::ir::IntegratorKind::HeunStochastic;
  }
  if (!ctx->dao->store_mosaic(pid, mosaic, &conn, op_id, {conn.gid.str()}, &err)) {
    return JNI_FALSE;
  }
  ctx->jobs->launch_single_simulation(*ctx->dao, pid, mosaic, conn, &surf, &rm, nullptr, nullptr,
                                      {mosaic.gid.str(), conn.gid.str()});
  return JNI_TRUE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jstring, nativeRegionLabelsJson)(JNIEnv* env, jclass, jlong handle, jstring jconn_gid) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  auto c = ctx->dao->load_connectivity(jstring_to_utf8(env, jconn_gid));
  if (!c) return utf8_to_jstring(env, "[]");
  const int64_t N = std::max<int64_t>(0, c->number_of_regions);
  json arr = json::array();
  for (int64_t i = 0; i < N; ++i) {
    if (static_cast<size_t>(i) < c->region_labels.size() &&
        !c->region_labels[static_cast<size_t>(i)].empty()) {
      arr.push_back(c->region_labels[static_cast<size_t>(i)]);
    } else {
      arr.push_back("R" + std::to_string(i));
    }
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jstring, nativeCloneModifiedConnectivity)(
    JNIEnv* env, jclass, jlong handle, jstring jconn_gid, jlong project_id, jstring jnew_title,
    jint norm_mode, jdouble weight_scale, jdouble tract_scale, jintArray jlesioned) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "");
  const std::string src_gid = jstring_to_utf8(env, jconn_gid);
  auto loaded = ctx->dao->load_connectivity(src_gid);
  if (!loaded) return utf8_to_jstring(env, "");

  tvb_gui::ConnectivityData c = std::move(*loaded);
  c.gid = tvb_gui::Uuid::generate();
  c.title = jstring_to_utf8(env, jnew_title);
  const size_t N = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));

  if (jlesioned && c.weights.size() >= N * N) {
    const jsize n_les = env->GetArrayLength(jlesioned);
    if (n_les > 0) {
      jint* elems = env->GetIntArrayElements(jlesioned, nullptr);
      if (elems) {
        for (jsize k = 0; k < n_les; ++k) {
          const int32_t r = elems[k];
          if (r < 0 || static_cast<size_t>(r) >= N) continue;
          const size_t ur = static_cast<size_t>(r);
          for (size_t j = 0; j < N; ++j) {
            c.weights[ur * N + j] = 0.0;
            c.weights[j * N + ur] = 0.0;
          }
        }
        env->ReleaseIntArrayElements(jlesioned, elems, JNI_ABORT);
      }
    }
  }

  if (norm_mode == 1 && !c.weights.empty()) {
    double mx = 0.0;
    for (double w : c.weights) mx = std::max(mx, std::fabs(w));
    if (mx > 1e-12) {
      for (double& w : c.weights) w /= mx;
    }
  } else if (norm_mode == 2 && c.weights.size() >= N * N) {
    for (size_t i = 0; i < N; ++i) {
      double rs = 0.0;
      for (size_t j = 0; j < N; ++j) rs += std::fabs(c.weights[i * N + j]);
      if (rs > 1e-12) {
        for (size_t j = 0; j < N; ++j) c.weights[i * N + j] /= rs;
      }
    }
  }

  if (std::isfinite(weight_scale) && weight_scale >= 0.0 && std::fabs(weight_scale - 1.0) > 1e-6) {
    for (double& w : c.weights) w *= weight_scale;
  }
  if (std::isfinite(tract_scale) && tract_scale > 0.0 && std::fabs(tract_scale - 1.0) > 1e-6) {
    for (double& tl : c.tract_lengths) tl *= tract_scale;
  }

  c.configure();
  const int64_t pid = static_cast<int64_t>(project_id);
  const int64_t op_id = ctx->dao->register_operation(pid, "EditConnectivity", "4-FINISHED", {src_gid});
  std::string err;
  if (!ctx->dao->store_connectivity(pid, c, op_id, {src_gid}, &err)) {
    return utf8_to_jstring(env, "");
  }
  return utf8_to_jstring(env, c.gid.str());
  TVB_JNI_CATCH(utf8_to_jstring(env, ""))
}

JNI_FN(jstring, nativeCreateSyntheticConnectivity)(
    JNIEnv* env, jclass, jlong handle, jlong project_id, jstring jtitle, jint n_regions,
    jdouble weight_scale) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "");
  const int n = std::clamp<int>(n_regions, 4, 128);
  auto c = tvb_gui::ConnectivityData::make_synthetic_test(n, std::clamp(weight_scale, 0.01, 2.0));
  c.title = jstring_to_utf8(env, jtitle);
  if (c.title.empty()) c.title = "Synthetic Connectome (" + std::to_string(n) + " regions)";
  const int64_t pid = static_cast<int64_t>(project_id);
  const int64_t op_id = ctx->dao->register_operation(pid, "SyntheticConnectivity", "4-FINISHED");
  std::string err;
  if (!ctx->dao->store_connectivity(pid, c, op_id, {}, &err)) {
    return utf8_to_jstring(env, "");
  }
  return utf8_to_jstring(env, c.gid.str());
  TVB_JNI_CATCH(utf8_to_jstring(env, ""))
}

JNI_FN(jstring, nativeListCatalogJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao) return utf8_to_jstring(env, "[]");
  json arr = json::array();
  for (const auto& it : tvb_gui::io::list_catalog_with_cache_status(ctx->dao->storage_root())) {
    arr.push_back({
        {"item_id", it.id},
        {"name", it.name},
        {"description", it.description},
        {"filename", it.filename},
        {"category", category_name(it.category)},
        {"approx_bytes", it.approx_bytes},
        {"in_starter_pack", it.in_starter_pack},
        {"cached", it.cached},
    });
  }
  return utf8_to_jstring(env, json_dump_safe(arr));
  TVB_JNI_CATCH(utf8_to_jstring(env, "[]"))
}

JNI_FN(jboolean, nativeLaunchStarterPackDownload)(JNIEnv*, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !ctx->jobs) return JNI_FALSE;
  return ctx->jobs->launch_download_starter_pack(*ctx->dao, static_cast<int64_t>(project_id))
             ? JNI_TRUE
             : JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jboolean, nativeLaunchCatalogDownload)(
    JNIEnv* env, jclass, jlong handle, jstring jitem_id, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !ctx->jobs) return JNI_FALSE;
  const std::string target = jstring_to_utf8(env, jitem_id);
  for (const auto& it : tvb_gui::io::builtin_tvb_data_catalog()) {
    if (it.id == target) {
      return ctx->jobs->launch_download_item(*ctx->dao, static_cast<int64_t>(project_id), it)
                 ? JNI_TRUE
                 : JNI_FALSE;
    }
  }
  return JNI_FALSE;
  TVB_JNI_CATCH(JNI_FALSE)
}

// MARK: - Queue Control & Telemetry

JNI_FN(jstring, nativeQueueSnapshotJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->jobs) return utf8_to_jstring(env, "{}");
  const auto snap = ctx->jobs->queue_snapshot();
  json queued = json::array();
  for (const auto& q : snap.queued) {
    queued.push_back({
        {"job_id", q.id},
        {"project_id", q.project_id},
        {"badge", tvb_gui::app::job_kind_badge(q.kind)},
        {"title", q.title},
        {"est_duration_s", q.est_duration_s},
    });
  }
  json hist = json::array();
  for (const auto& h : snap.recent_history) {
    hist.push_back({
        {"job_id", h.id},
        {"badge", tvb_gui::app::job_kind_badge(h.kind)},
        {"title", h.title},
        {"message", h.message},
        {"success", h.success},
        {"cancelled", h.cancelled},
        {"duration_s", h.duration_seconds},
    });
  }
  json j = {
      {"has_active", snap.has_active},
      {"active_id", snap.active_id},
      {"active_badge", tvb_gui::app::job_kind_badge(snap.active_kind)},
      {"active_title", snap.active_title},
      {"active_status", snap.active_status},
      {"active_progress_01", snap.active_progress_01},
      {"active_elapsed_s", snap.active_elapsed_s},
      {"active_eta_s", snap.active_eta_s},
      {"total_eta_s", snap.total_eta_s},
      {"total_eta_partial", snap.total_eta_partial},
      {"session_completed_count", snap.session_completed_count},
      {"session_failed_count", snap.session_failed_count},
      {"queued", std::move(queued)},
      {"recent_history", std::move(hist)},
  };
  return utf8_to_jstring(env, json_dump_safe(j));
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

JNI_FN(jstring, nativePollEventsAndNoticesJson)(JNIEnv* env, jclass, jlong handle) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->jobs) return utf8_to_jstring(env, R"({"events":[],"notices":[]})");
  json evs = json::array();
  for (const auto& e : ctx->jobs->poll_completed()) {
    evs.push_back({
        {"job_id", e.job_id},
        {"project_id", e.project_id},
        {"success", e.success},
        {"cancelled", e.cancelled},
        {"title", e.title},
        {"message", e.message},
        {"created_gids", e.created_gids},
        {"created_types", e.created_types},
    });
  }
  json nts = json::array();
  for (const auto& n : ctx->jobs->poll_notices()) {
    nts.push_back({
        {"severity", static_cast<int32_t>(n.severity)},
        {"title", n.title},
        {"body", n.body},
        {"worthy", n.desktop_worthy},
    });
  }
  return utf8_to_jstring(env, json_dump_safe({{"events", std::move(evs)}, {"notices", std::move(nts)}}));
  TVB_JNI_CATCH(utf8_to_jstring(env, R"({"events":[],"notices":[]})"))
}

JNI_FN(jstring, nativeResourceSnapshotJson)(JNIEnv* env, jclass, jlong handle, jlong project_id) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !ctx->res_mon) return utf8_to_jstring(env, "{}");
  uint64_t proj_bytes = 0;
  for (const auto& s : ctx->dao->list_project_summaries()) {
    if (s.project.id == static_cast<int64_t>(project_id)) {
      proj_bytes = static_cast<uint64_t>(std::max<int64_t>(0, s.disk_bytes));
      break;
    }
  }
  const uint64_t total_disk = ctx->dao->total_tracked_disk_bytes();
  const std::string root = ctx->dao->storage_root();

  std::lock_guard<std::mutex> rlk(ctx->res_mon_mtx);
  ctx->res_mon->tick(0, proj_bytes, total_disk, root);
  const auto& s = ctx->res_mon->snapshot();
  const uint64_t avail = (s.sys_ram_total_bytes > s.sys_ram_used_bytes)
                             ? (s.sys_ram_total_bytes - s.sys_ram_used_bytes)
                             : 0ULL;
  json j = {
      {"proc_cpu_pct", s.proc_cpu_pct},
      {"logical_cores", s.logical_cores},
      {"proc_rss_bytes", s.proc_rss_bytes},
      {"available_memory_bytes", avail},
      {"total_memory_bytes", s.sys_ram_total_bytes},
      {"active_project_disk_bytes", s.active_project_disk_bytes},
      {"total_tvb_disk_bytes", s.total_tvb_disk_bytes},
      {"volume_free_bytes", s.volume_free_bytes},
  };
  return utf8_to_jstring(env, json_dump_safe(j));
  TVB_JNI_CATCH(utf8_to_jstring(env, "{}"))
}

// cmd: 0=cancelActive, 1=cancelQueued, 2=moveQueued, 3=clearQueued, 4=cancelAll, 5=clearHistory
JNI_FN(jboolean, nativeQueueAction)(
    JNIEnv*, jclass, jlong handle, jint cmd, jlong job_id, jint delta) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->jobs) return JNI_FALSE;
  switch (cmd) {
    case 0: ctx->jobs->request_cancel(); return JNI_TRUE;
    case 1: return ctx->jobs->cancel_queued_job(static_cast<uint64_t>(job_id)) ? JNI_TRUE : JNI_FALSE;
    case 2: return ctx->jobs->move_queued_job(static_cast<uint64_t>(job_id), delta) ? JNI_TRUE : JNI_FALSE;
    case 3: ctx->jobs->clear_queued(); return JNI_TRUE;
    case 4: ctx->jobs->cancel_all(); return JNI_TRUE;
    case 5: ctx->jobs->clear_history(); return JNI_TRUE;
    default: return JNI_FALSE;
  }
  TVB_JNI_CATCH(JNI_FALSE)
}

// MARK: - 3D Brain Mesh Binary Fast-Path (Per-Cell LRU Cache, OpenGL ES 3.0)

JNI_FN(jobject, nativeBuildBrainMesh)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id,
    jstring jsurf_gid, jstring jrm_gid, jstring jconn_gid, jstring jsens_gid,
    jstring jtracts_gid, jstring jts_gid, jstring jmosaic_json,
    jint mode, jboolean split_hemi, jboolean show_edges, jboolean show_borders,
    jfloat edge_thresh, jint time_idx, jint state_var_idx, jint selected_region) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !ctx->dao || !g_brain_payload_cls || !g_brain_payload_ctor) return nullptr;

  const std::string cell_key = jstring_to_utf8(env, jcell_id);
  const std::string surf_gid = jstring_to_utf8(env, jsurf_gid);
  const std::string rm_gid = jstring_to_utf8(env, jrm_gid);
  const std::string conn_gid = jstring_to_utf8(env, jconn_gid);
  const std::string sens_gid = jstring_to_utf8(env, jsens_gid);
  const std::string tracts_gid = jstring_to_utf8(env, jtracts_gid);
  const std::string ts_gid = jstring_to_utf8(env, jts_gid);
  const std::string mjson = jstring_to_utf8(env, jmosaic_json);

  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto& slot = ctx->get_or_create_mesh_slot_locked(cell_key);

  auto load_or_clear = [&](const std::string& gid, auto& cache, auto loader) {
    if (gid.empty()) {
      cache.reset();
    } else if (!cache || cache->gid.str() != gid) {
      cache = loader(gid);
    }
  };

  load_or_clear(surf_gid, slot.surface, [&](const std::string& g) { return ctx->dao->load_surface(g); });
  load_or_clear(rm_gid, slot.rm, [&](const std::string& g) { return ctx->dao->load_region_mapping(g); });
  load_or_clear(conn_gid, slot.conn, [&](const std::string& g) { return ctx->dao->load_connectivity(g); });
  load_or_clear(sens_gid, slot.sensors, [&](const std::string& g) { return ctx->dao->load_sensors(g); });
  load_or_clear(tracts_gid, slot.tracts, [&](const std::string& g) { return ctx->dao->load_tracts(g); });
  load_or_clear(ts_gid, slot.ts, [&](const std::string& g) { return ctx->dao->load_timeseries(g); });

  if (!mjson.empty()) {
    try {
      slot.mosaic = tvb_gui::MosaicConfigData::from_json_spec(mjson);
    } catch (...) {
      slot.mosaic.reset();
    }
  } else {
    slot.mosaic.reset();
  }

  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  scene.sensors = slot.sensors ? &(*slot.sensors) : nullptr;
  scene.tracts = slot.tracts ? &(*slot.tracts) : nullptr;
  scene.timeseries = slot.ts ? &(*slot.ts) : nullptr;
  scene.mosaic = slot.mosaic ? &(*slot.mosaic) : nullptr;

  slot.opt.mode = static_cast<tvb_gui::viz::BrainMeshMode>(std::clamp<int>(mode, 0, 3));
  slot.opt.split_hemispheres = (split_hemi == JNI_TRUE);
  slot.opt.show_edges = (show_edges == JNI_TRUE);
  slot.opt.show_region_borders = (show_borders == JNI_TRUE);
  slot.opt.edge_threshold_norm = edge_thresh;
  slot.opt.scrub_time_idx = time_idx;
  slot.opt.state_var_idx = state_var_idx;
  slot.opt.selected_region = selected_region;

  tvb_gui::viz::build_brain_mesh(scene, slot.opt, slot.out);

  const auto& tv = slot.out.tri_vertices;
  const auto& ti = slot.out.tri_indices;
  const auto& lv = slot.out.line_vertices;

  jfloatArray jtv = env->NewFloatArray(static_cast<jsize>(tv.size()));
  if (!jtv || env->ExceptionCheck()) {
    env->ExceptionClear();
    return nullptr;
  }
  if (!tv.empty()) {
    env->SetFloatArrayRegion(jtv, 0, static_cast<jsize>(tv.size()), tv.data());
  }

  jintArray jti = env->NewIntArray(static_cast<jsize>(ti.size()));
  if (!jti || env->ExceptionCheck()) {
    env->ExceptionClear();
    env->DeleteLocalRef(jtv);
    return nullptr;
  }
  if (!ti.empty()) {
    env->SetIntArrayRegion(jti, 0, static_cast<jsize>(ti.size()),
                           reinterpret_cast<const jint*>(ti.data()));
  }

  jfloatArray jlv = env->NewFloatArray(static_cast<jsize>(lv.size()));
  if (!jlv || env->ExceptionCheck()) {
    env->ExceptionClear();
    env->DeleteLocalRef(jtv);
    env->DeleteLocalRef(jti);
    return nullptr;
  }
  if (!lv.empty()) {
    env->SetFloatArrayRegion(jlv, 0, static_cast<jsize>(lv.size()), lv.data());
  }

  json labels = json::array();
  if (slot.conn) {
    for (const auto& l : slot.conn->region_labels) labels.push_back(l);
  }
  jstring jlabels = utf8_to_jstring(env, json_dump_safe(labels));
  if (!jlabels || env->ExceptionCheck()) {
    env->ExceptionClear();
    env->DeleteLocalRef(jtv);
    env->DeleteLocalRef(jti);
    env->DeleteLocalRef(jlv);
    return nullptr;
  }

  const jint n_time = slot.ts ? static_cast<jint>(slot.ts->shape[0]) : 0;
  const jint n_svars = slot.ts ? static_cast<jint>(std::max<int64_t>(1, slot.ts->shape[1])) : 1;
  const jdouble sp_ms = slot.ts ? slot.ts->sample_period : 1.0;

  jobject obj = env->NewObject(
      g_brain_payload_cls, g_brain_payload_ctor, jtv, jti, jlv,
      slot.out.center[0], slot.out.center[1], slot.out.center[2],
      slot.out.bounding_radius, sp_ms,
      n_time, n_svars, static_cast<jint>(tv.size() / 9), jlabels);

  env->DeleteLocalRef(jtv);
  env->DeleteLocalRef(jti);
  env->DeleteLocalRef(jlv);
  env->DeleteLocalRef(jlabels);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return nullptr;
  }
  return obj;
  TVB_JNI_CATCH(nullptr)
}

JNI_FN(jboolean, nativeUpdateBrainMeshColors)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id, jint time_idx, jint state_var_idx,
    jint selected_region, jfloatArray jout_vertices) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx || !jout_vertices) return JNI_FALSE;
  const std::string cell_key = jstring_to_utf8(env, jcell_id);
  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto it = ctx->mesh_slots.find(cell_key.empty() ? "_default" : cell_key);
  if (it == ctx->mesh_slots.end()) return JNI_FALSE;
  auto& slot = it->second;
  slot.last_used_tick = ++ctx->mesh_lru_clock;

  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  scene.sensors = slot.sensors ? &(*slot.sensors) : nullptr;
  scene.tracts = slot.tracts ? &(*slot.tracts) : nullptr;
  scene.timeseries = slot.ts ? &(*slot.ts) : nullptr;
  scene.mosaic = slot.mosaic ? &(*slot.mosaic) : nullptr;

  slot.opt.scrub_time_idx = time_idx;
  slot.opt.state_var_idx = state_var_idx;
  slot.opt.selected_region = selected_region;

  if (!tvb_gui::viz::update_brain_mesh_colors(scene, slot.opt, slot.out)) {
    return JNI_FALSE;
  }
  const auto& tv = slot.out.tri_vertices;
  if (static_cast<size_t>(env->GetArrayLength(jout_vertices)) != tv.size()) {
    return JNI_FALSE;
  }
  if (!tv.empty()) {
    env->SetFloatArrayRegion(jout_vertices, 0, static_cast<jsize>(tv.size()), tv.data());
  }
  return JNI_TRUE;
  TVB_JNI_CATCH(JNI_FALSE)
}

JNI_FN(jint, nativePickBrainRegion)(
    JNIEnv* env, jclass, jlong handle, jstring jcell_id,
    jfloat ox, jfloat oy, jfloat oz, jfloat dx, jfloat dy, jfloat dz) {
  TVB_JNI_TRY
  auto ctx = acquire_ctx(handle);
  if (!ctx) return -1;
  const std::string cell_key = jstring_to_utf8(env, jcell_id);
  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto it = ctx->mesh_slots.find(cell_key.empty() ? "_default" : cell_key);
  if (it == ctx->mesh_slots.end()) return -1;
  auto& slot = it->second;
  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  return static_cast<jint>(tvb_gui::viz::pick_brain_region_from_ray(
      scene, slot.opt, {ox, oy, oz}, {dx, dy, dz}));
  TVB_JNI_CATCH(-1)
}
