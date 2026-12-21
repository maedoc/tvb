// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Emscripten Embind WASM Bridge.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <emscripten.h>
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <algorithm>
#include <atomic>
#include <cctype>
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
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <miniz.h>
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

namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

EM_JS(int, tvb_wasm_sync_fetch, (const char* url_c, const char* dest_c, char* err_buf, int err_cap), {
  try {
    if (typeof XMLHttpRequest === 'undefined') {
      stringToUTF8('XMLHttpRequest unavailable in this environment (must run in a Web Worker).',
                   err_buf, err_cap);
      return -1;
    }
    var url = UTF8ToString(url_c);
    var dest = UTF8ToString(dest_c);
    var xhr = new XMLHttpRequest();
    xhr.open('GET', url, false);
    xhr.responseType = 'arraybuffer';
    xhr.send(null);
    if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
      stringToUTF8('HTTP ' + xhr.status + ' while fetching ' + url, err_buf, err_cap);
      return -1;
    }
    var bytes = new Uint8Array(xhr.response);
    var stream = null;
    try {
      stream = FS.open(dest, 'w+');
      FS.write(stream, bytes, 0, bytes.length, 0);
    } finally {
      if (stream !== null) {
        try {
          FS.close(stream);
        } catch (closeErr) {
        }
      }
    }
    return bytes.length;
  } catch (e) {
    stringToUTF8(String(e && e.message ? e.message : e), err_buf, err_cap);
    return -1;
  }
});

EM_JS(void, tvb_wasm_emit_progress, (const char* status_c, double progress01), {
  if (typeof globalThis.__tvbOnJobProgress === 'function') {
    try {
      globalThis.__tvbOnJobProgress(UTF8ToString(status_c), progress01);
    } catch (e) {
    }
  }
});

void register_wasm_http_downloader_once() {
  static std::once_flag once;
  std::call_once(once, []() {
    tvb_gui::io::set_custom_http_downloader(
        [](const std::string& url,
           const std::string& dest_part_path,
           int64_t& out_bytes,
           const std::atomic<bool>* cancel_flag,
           const std::function<void(int64_t, int64_t)>& progress_cb,
           std::string& out_err) -> bool {
          if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            out_err = "Download cancelled.";
            return false;
          }
          std::error_code ec;
          fs::create_directories(fs::path(dest_part_path).parent_path(), ec);
          char err_buf[512]{};
          const int nbytes =
              tvb_wasm_sync_fetch(url.c_str(), dest_part_path.c_str(), err_buf, sizeof(err_buf));
          if (nbytes < 0) {
            out_err = err_buf[0] ? std::string(err_buf) : "WASM XHR download failed.";
            return false;
          }
          out_bytes = static_cast<int64_t>(nbytes);
          if (progress_cb) {
            progress_cb(out_bytes, out_bytes);
          }
          return true;
        });
  });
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
  return tvb_gui::find_model_catalog_entry(name);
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
  std::string scalar_map_gid;
  std::string overlay_mode;
  int scalar_row = 0;
  std::vector<float> scalar_slice;
  std::string scalar_label;
  tvb_gui::viz::BrainMeshOptions opt{};
  tvb_gui::viz::BrainMeshOutput out{};
};

struct CoreContext {
  static constexpr size_t kMaxMeshSlots = 6;

  std::string storage_root;
  int64_t default_project_id = 1;
  int64_t active_project_id = 1;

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
        jobs->set_progress_hook(nullptr);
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
      if (s.scalar_map_gid == gid) {
        s.scalar_map_gid.clear();
        s.scalar_slice.clear();
        s.scalar_label.clear();
      }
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

std::string normalize_storage_root(const std::string& raw) {
  if (raw.empty()) return "/tvb_storage";
  std::string norm = fs::path(raw).lexically_normal().string();
  while (norm.size() > 1 && (norm.back() == '/' || norm.back() == '\\')) {
    norm.pop_back();
  }
  return norm;
}

std::mutex g_ctx_mtx;
std::unordered_map<int64_t, std::shared_ptr<CoreContext>> g_ctx_table;
std::atomic<int64_t> g_next_handle{1};

std::shared_ptr<CoreContext> acquire_ctx(double handle_d) {
  const int64_t handle = static_cast<int64_t>(handle_d);
  if (handle <= 0) return nullptr;
  std::lock_guard<std::mutex> lk(g_ctx_mtx);
  auto it = g_ctx_table.find(handle);
  return (it != g_ctx_table.end()) ? it->second : nullptr;
}

emscripten::val make_js_float32_array(const std::vector<float>& vec) {
  emscripten::val ctor = emscripten::val::global("Float32Array");
  if (vec.empty()) return ctor.new_(0);
  return ctor.new_(emscripten::typed_memory_view(vec.size(), vec.data()));
}

emscripten::val make_js_uint32_array(const std::vector<uint32_t>& vec) {
  emscripten::val ctor = emscripten::val::global("Uint32Array");
  if (vec.empty()) return ctor.new_(0);
  return ctor.new_(emscripten::typed_memory_view(vec.size(), vec.data()));
}

emscripten::val make_js_uint8_array(const uint8_t* ptr, size_t len) {
  emscripten::val ctor = emscripten::val::global("Uint8Array");
  if (!ptr || len == 0) return ctor.new_(0);
  return ctor.new_(emscripten::typed_memory_view(len, ptr));
}

// MARK: - Bridge Functions

double wasm_init(const std::string& storage_root_raw) {
  register_wasm_http_downloader_once();
  const std::string root = normalize_storage_root(storage_root_raw);
  std::error_code ec;
  fs::create_directories(root, ec);

  auto ctx = std::make_shared<CoreContext>();
  ctx->storage_root = root;
  ctx->dao = std::make_unique<tvb_gui::dao::ProjectDao>(ctx->storage_root);
  std::string err;
  if (!ctx->dao->open(&err)) {
    return 0.0;
  }
  const auto def_proj = ctx->dao->ensure_default_project();
  ctx->default_project_id = def_proj.id;
  ctx->active_project_id = def_proj.id;

  ctx->jobs = std::make_unique<tvb_gui::app::JobManager>();
  ctx->jobs->set_progress_hook([](const std::string& status, double prog) {
    tvb_wasm_emit_progress(status.c_str(), prog);
  });
  ctx->res_mon = std::make_unique<tvb_gui::core::ResourceMonitor>();
  ctx->workbench = std::make_unique<tvb::workbench::WorkbenchSession>();
  ctx->workbench->bind_project(ctx->dao.get(), def_proj.id, ctx->jobs.get());
  ctx->session = std::make_unique<tvb::workbench::SessionDAG>();
  ctx->session->bind(ctx->workbench.get(), ctx->dao.get(), def_proj.id, ctx->jobs.get());

  const int64_t id = g_next_handle.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(g_ctx_mtx);
  g_ctx_table.emplace(id, std::move(ctx));
  return static_cast<double>(id);
}

void wasm_destroy(double handle_d) {
  const int64_t handle = static_cast<int64_t>(handle_d);
  if (handle <= 0) return;
  std::shared_ptr<CoreContext> ctx;
  {
    std::lock_guard<std::mutex> lk(g_ctx_mtx);
    auto it = g_ctx_table.find(handle);
    if (it != g_ctx_table.end()) {
      ctx = std::move(it->second);
      g_ctx_table.erase(it);
    }
  }
  ctx.reset();
}

double wasm_default_project_id(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  return ctx ? static_cast<double>(ctx->default_project_id) : 1.0;
}

void wasm_bind_project(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (ctx->jobs) ctx->jobs->cancel_all();
  const int64_t pid = static_cast<int64_t>(project_id_d);
  ctx->active_project_id = pid;
  ctx->clear_all_meshes();
  if (ctx->workbench) ctx->workbench->bind_project(ctx->dao.get(), pid, ctx->jobs.get());
  if (ctx->session) ctx->session->bind(ctx->workbench.get(), ctx->dao.get(), pid, ctx->jobs.get());
}

std::string wasm_workbench_tools_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->workbench ? ctx->workbench->list_tools_json("") : "[]";
}

std::string wasm_workbench_workflows_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->workbench ? ctx->workbench->list_workflows_json("") : "[]";
}

std::string wasm_session_new(double handle_d, const std::string& title) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "{}";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (ctx->jobs) ctx->jobs->cancel_all();
  ctx->session->new_session(title.empty() ? "Untitled Session" : title);
  ctx->clear_all_meshes();
  ctx->session->save_to_dao(nullptr);
  return ctx->snapshot_json_locked();
}

std::string wasm_session_load_latest(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "{}";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (ctx->jobs) ctx->jobs->cancel_all();
  std::string err;
  if (!ctx->session->load_latest_from_dao(&err)) {
    ctx->session->new_session("Untitled Session");
    ctx->session->save_to_dao(nullptr);
  }
  ctx->clear_all_meshes();
  return ctx->snapshot_json_locked();
}

std::string wasm_session_load_by_id(double handle_d, const std::string& id) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "{}";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (ctx->jobs) ctx->jobs->cancel_all();
  std::string err;
  if (ctx->session->load_from_dao(id, &err)) {
    ctx->clear_all_meshes();
  }
  return ctx->snapshot_json_locked();
}

std::string wasm_session_list_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
  json arr = json::array();
  for (const auto& r : ctx->dao->list_sessions(ctx->active_project_id)) {
    arr.push_back({
        {"id", r.id},
        {"project_id", r.project_id},
        {"title", r.title},
        {"active_branch", r.active_branch},
        {"updated_at", r.updated_at},
    });
  }
  return json_dump_safe(arr);
}

std::string wasm_session_snapshot_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return "{}";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->snapshot_json_locked();
}

std::string wasm_session_add_cell(double handle_d,
                                  const std::string& tool_id,
                                  const std::string& params_json,
                                  const std::string& after_id,
                                  bool auto_run) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  json overrides = json::object();
  if (!params_json.empty()) {
    try {
      auto parsed = json::parse(params_json);
      if (parsed.is_object()) overrides = std::move(parsed);
    } catch (...) {
    }
  }
  return ctx->session->add_cell(tool_id, overrides, after_id, auto_run);
}

std::string wasm_session_add_workflow(double handle_d,
                                      const std::string& wf_id,
                                      const std::string& after_id,
                                      bool auto_run) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return json_dump_safe(json(ctx->session->add_workflow(wf_id, after_id, auto_run)));
}

bool wasm_session_remove_cell(double handle_d, const std::string& cell_id) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const bool ok = ctx->session->remove_cell(cell_id);
  if (ok) ctx->evict_cell_mesh(cell_id);
  return ok;
}

void wasm_session_set_cell_param(double handle_d,
                                 const std::string& cell_id,
                                 const std::string& param_name,
                                 const std::string& val_json) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  json val;
  try {
    val = json::parse(val_json);
  } catch (...) {
    val = val_json;
  }
  ctx->session->set_cell_param(cell_id, param_name, val);
}

bool wasm_session_set_cell_params(double handle_d,
                                  const std::string& cell_id,
                                  const std::string& params_json) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (!ctx->session->find_cell(cell_id) || params_json.empty()) return false;
  try {
    json patch = json::parse(params_json);
    if (!patch.is_object()) return false;
    ctx->session->set_cell_params(cell_id, patch);
    return true;
  } catch (...) {
    return false;
  }
}

void wasm_session_set_cell_binding(double handle_d,
                                   const std::string& cell_id,
                                   const std::string& port,
                                   const std::string& target) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  ctx->session->set_cell_binding(cell_id, port, target);
}

std::string wasm_session_compatible_sources_json(double handle_d,
                                                 const std::string& cell_id,
                                                 const std::string& port) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return json_dump_safe(json(ctx->session->compatible_sources_for_port(cell_id, port)));
}

bool wasm_session_run_cell(double handle_d,
                           const std::string& cell_id,
                           bool cascade_or_force,
                           bool blocking) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->run_cell(cell_id, cascade_or_force, blocking);
}

int wasm_session_run_stale(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return 0;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return static_cast<int>(ctx->session->run_stale_cells(false));
}

bool wasm_session_run_all_blocking(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->run_all_blocking();
}

bool wasm_session_poll_async(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->poll_async_completions();
}

std::string wasm_session_fork_branch(double handle_d,
                                     const std::string& after_id,
                                     const std::string& name) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->fork_branch(after_id, name);
}

bool wasm_session_switch_branch(double handle_d, const std::string& branch_id) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->switch_branch(branch_id);
}

void wasm_session_set_auto_rerun_policy(double handle_d,
                                        bool enabled,
                                        double threshold_ms,
                                        bool always_all) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  auto& pol = ctx->session->policy_mut();
  pol.threshold_ms = threshold_ms;
  pol.enabled = enabled;
  pol.always_rerun_all = always_all;
  ctx->session->save_to_dao(nullptr);
}

std::string wasm_session_suggest_next_json(double handle_d,
                                           const std::string& anchor_id,
                                           const std::string& query) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  json arr = json::array();
  for (const auto& it : ctx->session->suggest_next(anchor_id, query)) {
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
  return json_dump_safe(arr);
}

bool wasm_session_save(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return ctx->session->save_to_dao(nullptr);
}

void wasm_set_session_title(double handle_d, const std::string& title) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session || title.empty()) return;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  ctx->session->set_title(title);
  ctx->session->save_to_dao(nullptr);
}

bool wasm_rename_branch(double handle_d, const std::string& branch_id, const std::string& new_name) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session || branch_id.empty() || new_name.empty()) return false;
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  const bool ok = ctx->session->rename_branch(branch_id, new_name);
  if (ok) ctx->session->save_to_dao(nullptr);
  return ok;
}

std::string wasm_connectivity_regions_json_for_cell(double handle_d, const std::string& cell_id) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  return json_dump_safe(ctx->session->connectivity_regions_for_cell(cell_id));
}

std::string wasm_session_available_sweep_params_json(double handle_d, const std::string& cell_id) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) return "[]";
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);

  auto append_from_json_arr = [](const json& arr, json& out) {
    for (const auto& item : arr) {
      if (!item.is_object()) continue;
      const std::string key = item.value("key", "");
      if (key.empty()) continue;
      const double def_val = item.value("default", item.value("default_val", 0.0));
      const double lo = item.value("lo", item.value("min", def_val - 1.0));
      const double hi = item.value("hi", item.value("max", def_val + 1.0));
      out.push_back({
          {"key", key},
          {"label", item.value("label", key)},
          {"category", item.value("category", "model")},
          {"description", item.value("description", "")},
          {"default_val", def_val},
          {"lo", lo},
          {"hi", hi},
      });
    }
  };

  json out = json::array();
  const auto* cell = ctx->session->find_cell(cell_id);
  if (cell && cell->payload.is_object() && cell->payload.contains("available_params") &&
      cell->payload["available_params"].is_array() && !cell->payload["available_params"].empty()) {
    append_from_json_arr(cell->payload["available_params"], out);
    return json_dump_safe(out);
  }

  std::string mos_gid;
  if (cell) {
    auto bit = cell->input_bindings.find("mosaic_gid");
    if (bit != cell->input_bindings.end()) {
      const std::string& tgt = bit->second;
      if (tgt.rfind("cell:", 0) == 0) {
        if (const auto* src = ctx->session->find_cell(tgt.substr(5))) {
          if (src->payload.is_object() && src->payload.contains("available_params") &&
              src->payload["available_params"].is_array() && !src->payload["available_params"].empty()) {
            append_from_json_arr(src->payload["available_params"], out);
            return json_dump_safe(out);
          }
          if (!src->output_gids.empty()) mos_gid = src->output_gids.front();
        }
      } else if (tgt.rfind("gid:", 0) == 0) {
        mos_gid = tgt.substr(4);
      }
    }
  }

  if (mos_gid.empty() && ctx->dao) {
    auto recs = ctx->dao->list_datatypes(ctx->active_project_id, "");
    for (auto it = recs.rbegin(); it != recs.rend(); ++it) {
      if (tvb::workbench::datatype_matches_filter(it->type, "MosaicNetwork") ||
          tvb::workbench::datatype_matches_filter(it->type, "MosaicConfig")) {
        mos_gid = it->gid;
        break;
      }
    }
  }

  if (!mos_gid.empty() && ctx->dao) {
    if (auto mos = ctx->dao->load_mosaic(mos_gid)) {
      for (const auto& sp : mos->available_sweep_params()) {
        std::string cat = "model";
        if (sp.key.rfind("coupling", 0) == 0 || sp.key.rfind("proj", 0) == 0 || sp.key == "conduction_speed") {
          cat = "coupling";
        } else if (sp.key.rfind("noise", 0) == 0) {
          cat = "noise";
        }
        out.push_back({
            {"key", sp.key},
            {"label", sp.key},
            {"category", cat},
            {"description", sp.description},
            {"default_val", sp.default_val},
            {"lo", sp.domain.lo},
            {"hi", sp.domain.hi},
        });
      }
    }
  }
  return json_dump_safe(out);
}

std::string wasm_default_tool_for_datatype_json(const std::string& type_name) {
  const auto spawn = tvb::workbench::SessionDAG::default_tool_for_datatype(type_name);
  if (!spawn) return "";
  return json_dump_safe({
      {"tool_id", spawn->tool_id},
      {"port_name", spawn->port_name},
  });
}

std::string wasm_model_catalog_params_json(const std::string& model_name) {
  const auto* cat = find_catalog_model(model_name);
  if (!cat) return "[]";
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
  return json_dump_safe(arr);
}

std::string wasm_project_library_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
  json arr = json::array();
  for (const auto& r : ctx->dao->list_datatypes(ctx->active_project_id, "")) {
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
  return json_dump_safe(arr);
}

bool wasm_rename_datatype_gid(double handle_d, const std::string& gid, const std::string& new_title) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || gid.empty() || new_title.empty()) return false;
  auto rec = ctx->dao->find_record(gid);
  if (!rec) return false;
  std::string err;
  return ctx->dao->update_datatype_metadata(gid, new_title, rec->subject, rec->state, rec->user_tags, &err);
}

bool wasm_delete_datatype_gid(double handle_d, const std::string& gid) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || gid.empty()) return false;
  std::string err;
  if (!ctx->dao->delete_datatype(ctx->active_project_id, gid, &err)) return false;
  ctx->evict_cached_gid(gid);
  return true;
}

std::string wasm_import_file_into_cell(double handle_d,
                                       const std::string& cell_id,
                                       const std::string& path) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->session) {
    return json_dump_safe({{"ok", false}, {"error", "Session unavailable."}});
  }
  if (cell_id.empty() || path.empty()) {
    return json_dump_safe({{"ok", false}, {"error", "Cell ID and path required."}});
  }
  std::error_code ec;
  if (!fs::is_regular_file(path, ec) || ec) {
    return json_dump_safe({{"ok", false}, {"error", "File does not exist."}});
  }
  std::lock_guard<std::recursive_mutex> lk(ctx->session_mtx);
  if (!ctx->session->find_cell(cell_id)) {
    return json_dump_safe({{"ok", false}, {"error", "Target cell not found."}});
  }
  ctx->session->set_cell_param(cell_id, "path", path);
  const auto* cell = ctx->session->find_cell(cell_id);
  if (!cell) {
    return json_dump_safe({{"ok", false}, {"error", "Cell was removed."}});
  }
  if (cell->state == tvb::workbench::CellState::Error) {
    return json_dump_safe({
        {"ok", false},
        {"error", cell->error.empty() ? "Import failed." : cell->error},
    });
  }
  if (cell->state != tvb::workbench::CellState::Clean &&
      cell->state != tvb::workbench::CellState::Running &&
      cell->state != tvb::workbench::CellState::Queued) {
    const bool ran = ctx->session->run_cell(cell_id, true, false);
    cell = ctx->session->find_cell(cell_id);
    if (!ran || (cell && cell->state == tvb::workbench::CellState::Error)) {
      return json_dump_safe({
          {"ok", false},
          {"error", (cell && !cell->error.empty()) ? cell->error : "Failed running import cell."},
      });
    }
  }
  return json_dump_safe({{"ok", true}});
}

std::string wasm_list_projects_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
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
  return json_dump_safe(arr);
}

std::string wasm_create_project_json(double handle_d,
                                     const std::string& name,
                                     const std::string& desc) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return R"({"ok":false,"error":"DAO unavailable."})";
  std::string err;
  auto created = ctx->dao->create_project(name, desc, &err);
  if (!created) {
    return json_dump_safe({{"ok", false}, {"error", err.empty() ? "Could not create project." : err}});
  }
  return json_dump_safe({
      {"ok", true},
      {"project_id", created->id},
      {"name", created->name},
      {"description", created->description},
      {"gid", created->gid},
  });
}

std::string wasm_delete_project_json(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || !ctx->jobs) return R"({"ok":false,"error":"DAO unavailable."})";
  const int64_t pid = static_cast<int64_t>(project_id_d);
  if (pid == ctx->active_project_id) {
    return R"({"ok":false,"error":"Cannot delete the active project; switch projects first."})";
  }
  ctx->jobs->cancel_jobs_for_project(pid);
  std::string err;
  if (!ctx->dao->delete_project(pid, &err)) {
    return json_dump_safe({{"ok", false}, {"error", err.empty() ? "Could not delete project." : err}});
  }
  ctx->clear_all_meshes();
  return R"({"ok":true})";
}

std::string wasm_list_datatypes_json(double handle_d,
                                       double project_id_d,
                                       const std::string& filter) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
  json arr = json::array();
  for (const auto& r : ctx->dao->list_datatypes(static_cast<int64_t>(project_id_d), filter)) {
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
  return json_dump_safe(arr);
}

std::string wasm_provenance_edges_json(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
  json arr = json::array();
  for (const auto& e : ctx->dao->get_provenance_edges(static_cast<int64_t>(project_id_d))) {
    arr.push_back({
        {"op_id", e.op_id},
        {"op_name", e.op_name},
        {"input_gid", e.input_gid},
        {"output_gid", e.output_gid},
        {"role", e.role},
    });
  }
  return json_dump_safe(arr);
}

std::string wasm_import_file_json(double handle_d, double project_id_d, const std::string& path) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return R"({"ok":false,"message":"DAO unavailable."})";
  auto res = tvb_gui::io::import_file_auto(*ctx->dao, static_cast<int64_t>(project_id_d), path);
  return json_dump_safe({
      {"ok", res.ok},
      {"detected_kind", res.detected_kind},
      {"imported_gids", res.imported_gids},
      {"imported_types", res.imported_types},
      {"message", res.message},
  });
}

bool wasm_create_offline_test_kit(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || !ctx->jobs) return false;
  const int64_t pid = static_cast<int64_t>(project_id_d);
  std::string err;
  const int64_t op_id = ctx->dao->register_operation(pid, "OfflineTestKit", "4-FINISHED");

  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(16, 0.25);
  conn.title = "Synthetic Connectome (16 regions)";
  conn.subject = "DemoSubject";
  if (!ctx->dao->store_connectivity(pid, conn, op_id, {}, &err)) return false;

  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(16, 28, 65.0);
  surf.title = "Synthetic Cortical Sphere";
  surf.subject = "DemoSubject";
  if (!ctx->dao->store_surface(pid, surf, op_id, {}, &err)) return false;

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
    return false;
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
  if (!ctx->dao->store_mosaic(pid, mosaic, &conn, op_id, {conn.gid.str()}, &err)) return false;
  ctx->jobs->launch_single_simulation(*ctx->dao, pid, mosaic, conn, &surf, &rm, nullptr, nullptr,
                                      {mosaic.gid.str(), conn.gid.str()});
  return true;
}

std::string wasm_region_labels_json(double handle_d, const std::string& conn_gid) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
  auto c = ctx->dao->load_connectivity(conn_gid);
  if (!c) return "[]";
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
  return json_dump_safe(arr);
}

std::string wasm_clone_modified_connectivity(double handle_d,
                                             const std::string& src_gid,
                                             double project_id_d,
                                             const std::string& new_title,
                                             int norm_mode,
                                             double weight_scale,
                                             double tract_scale,
                                             const std::string& lesioned_json) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "";
  auto loaded = ctx->dao->load_connectivity(src_gid);
  if (!loaded) return "";

  tvb_gui::ConnectivityData c = std::move(*loaded);
  c.gid = tvb_gui::Uuid::generate();
  c.title = new_title;
  const size_t N = static_cast<size_t>(std::max<int64_t>(0, c.number_of_regions));

  if (!lesioned_json.empty() && c.weights.size() >= N * N) {
    try {
      auto arr = json::parse(lesioned_json);
      if (arr.is_array()) {
        for (const auto& item : arr) {
          if (!item.is_number_integer()) continue;
          const int32_t r = item.get<int32_t>();
          if (r < 0 || static_cast<size_t>(r) >= N) continue;
          const size_t ur = static_cast<size_t>(r);
          for (size_t j = 0; j < N; ++j) {
            c.weights[ur * N + j] = 0.0;
            c.weights[j * N + ur] = 0.0;
          }
        }
      }
    } catch (...) {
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
  const int64_t pid = static_cast<int64_t>(project_id_d);
  const int64_t op_id = ctx->dao->register_operation(pid, "EditConnectivity", "4-FINISHED", {src_gid});
  std::string err;
  if (!ctx->dao->store_connectivity(pid, c, op_id, {src_gid}, &err)) return "";
  return c.gid.str();
}

std::string wasm_create_synthetic_connectivity(double handle_d,
                                               double project_id_d,
                                               const std::string& title,
                                               int n_regions,
                                               double weight_scale) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "";
  const int n = std::clamp<int>(n_regions, 4, 128);
  auto c = tvb_gui::ConnectivityData::make_synthetic_test(n, std::clamp(weight_scale, 0.01, 2.0));
  c.title = title.empty() ? ("Synthetic Connectome (" + std::to_string(n) + " regions)") : title;
  const int64_t pid = static_cast<int64_t>(project_id_d);
  const int64_t op_id = ctx->dao->register_operation(pid, "SyntheticConnectivity", "4-FINISHED");
  std::string err;
  if (!ctx->dao->store_connectivity(pid, c, op_id, {}, &err)) return "";
  return c.gid.str();
}

std::string wasm_list_catalog_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return "[]";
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
  return json_dump_safe(arr);
}

bool wasm_launch_starter_pack_download(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || !ctx->jobs) return false;
  return ctx->jobs->launch_download_starter_pack(*ctx->dao, static_cast<int64_t>(project_id_d));
}

bool wasm_launch_catalog_download(double handle_d, const std::string& item_id, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || !ctx->jobs) return false;
  for (const auto& it : tvb_gui::io::builtin_tvb_data_catalog()) {
    if (it.id == item_id) {
      return ctx->jobs->launch_download_item(*ctx->dao, static_cast<int64_t>(project_id_d), it);
    }
  }
  return false;
}

std::string wasm_queue_snapshot_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->jobs) return "{}";
  const auto snap = ctx->jobs->queue_snapshot();
  json queued = json::array();
  for (const auto& q : snap.queued) {
    queued.push_back({
        {"job_id", static_cast<double>(q.id)},
        {"project_id", q.project_id},
        {"badge", tvb_gui::app::job_kind_badge(q.kind)},
        {"title", q.title},
        {"est_duration_s", q.est_duration_s},
    });
  }
  json hist = json::array();
  for (const auto& h : snap.recent_history) {
    hist.push_back({
        {"job_id", static_cast<double>(h.id)},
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
      {"active_id", static_cast<double>(snap.active_id)},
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
  return json_dump_safe(j);
}

std::string wasm_poll_events_and_notices_json(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->jobs) return R"({"events":[],"notices":[]})";
  json evs = json::array();
  for (const auto& e : ctx->jobs->poll_completed()) {
    evs.push_back({
        {"job_id", static_cast<double>(e.job_id)},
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
  return json_dump_safe({{"events", std::move(evs)}, {"notices", std::move(nts)}});
}

std::string wasm_resource_snapshot_json(double handle_d, double project_id_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || !ctx->res_mon) return "{}";
  const int64_t pid = static_cast<int64_t>(project_id_d);
  uint64_t proj_bytes = 0;
  for (const auto& s : ctx->dao->list_project_summaries()) {
    if (s.project.id == pid) {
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
  return json_dump_safe(j);
}

bool wasm_queue_action(double handle_d, int cmd, double job_id_d, int delta) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->jobs) return false;
  const uint64_t job_id = static_cast<uint64_t>(std::max(0.0, job_id_d));
  switch (cmd) {
    case 0: ctx->jobs->request_cancel(); return true;
    case 1: return ctx->jobs->cancel_queued_job(job_id);
    case 2: return ctx->jobs->move_queued_job(job_id, delta);
    case 3: ctx->jobs->clear_queued(); return true;
    case 4: ctx->jobs->cancel_all(); return true;
    case 5: ctx->jobs->clear_history(); return true;
    default: return false;
  }
}

bool wasm_pump_one_job(double handle_d) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->jobs) return false;
  return ctx->jobs->pump_one_sync();
}

emscripten::val wasm_build_brain_mesh(double handle_d,
                                      const std::string& cell_id,
                                      const std::string& surf_gid,
                                      const std::string& rm_gid,
                                      const std::string& conn_gid,
                                      const std::string& sens_gid,
                                      const std::string& tracts_gid,
                                      const std::string& ts_gid,
                                      const std::string& mosaic_json,
                                      int mode,
                                      bool split_hemi,
                                      bool show_edges,
                                      bool show_borders,
                                      float edge_thresh,
                                      int time_idx,
                                      int state_var_idx,
                                      int selected_region,
                                      const std::string& scalar_map_gid,
                                      const std::string& overlay_mode,
                                      int scalar_row) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) return emscripten::val::null();

  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto& slot = ctx->get_or_create_mesh_slot_locked(cell_id);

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

  if (!mosaic_json.empty()) {
    if (mosaic_json.front() == '{') {
      try {
        slot.mosaic = tvb_gui::MosaicConfigData::from_json_spec(mosaic_json);
      } catch (...) {
        slot.mosaic.reset();
      }
    } else {
      slot.mosaic = ctx->dao->load_mosaic(mosaic_json);
    }
  } else {
    slot.mosaic.reset();
  }

  const bool want_scalar =
      (overlay_mode == "ScalarMap" || overlay_mode == "Auto") && !scalar_map_gid.empty();
  const int safe_scalar_row = std::max(0, scalar_row);
  if (!want_scalar) {
    slot.scalar_map_gid.clear();
    slot.scalar_slice.clear();
    slot.scalar_label.clear();
  } else if (slot.scalar_map_gid != scalar_map_gid || slot.scalar_row != safe_scalar_row ||
             slot.scalar_slice.empty()) {
    slot.scalar_map_gid = scalar_map_gid;
    slot.scalar_row = safe_scalar_row;
    slot.scalar_slice.clear();
    slot.scalar_label.clear();
    if (auto sm = ctx->dao->load_matrix_analysis(scalar_map_gid); sm && !sm->array_data.empty()) {
      int rows = 1;
      int cols = static_cast<int>(sm->array_data.size());
      if (sm->shape.size() >= 2 && sm->shape[0] > 0 && sm->shape[1] > 0) {
        rows = static_cast<int>(sm->shape[0]);
        cols = static_cast<int>(sm->shape[1]);
      }
      const int rr = std::clamp(safe_scalar_row, 0, std::max(0, rows - 1));
      slot.scalar_slice.resize(static_cast<size_t>(cols));
      for (int c = 0; c < cols; ++c) {
        const size_t idx = static_cast<size_t>(rr * cols + c);
        slot.scalar_slice[static_cast<size_t>(c)] =
            (idx < sm->array_data.size()) ? static_cast<float>(sm->array_data[idx]) : 0.0f;
      }
      slot.scalar_label =
          (static_cast<size_t>(rr) < sm->labels.size() && !sm->labels[static_cast<size_t>(rr)].empty())
              ? sm->labels[static_cast<size_t>(rr)]
              : sm->analysis_kind;
    }
  }
  slot.overlay_mode = overlay_mode;
  slot.scalar_row = safe_scalar_row;

  const bool suppress_ts = (overlay_mode == "Parcellation" || overlay_mode == "ScalarMap");

  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  scene.sensors = slot.sensors ? &(*slot.sensors) : nullptr;
  scene.tracts = slot.tracts ? &(*slot.tracts) : nullptr;
  scene.timeseries = (!suppress_ts && slot.ts) ? &(*slot.ts) : nullptr;
  scene.mosaic = slot.mosaic ? &(*slot.mosaic) : nullptr;
  scene.scalar_overlay = (!slot.scalar_slice.empty()) ? &slot.scalar_slice : nullptr;

  slot.opt.mode = static_cast<tvb_gui::viz::BrainMeshMode>(std::clamp<int>(mode, 0, 3));
  slot.opt.split_hemispheres = split_hemi;
  slot.opt.show_edges = show_edges;
  slot.opt.show_region_borders = show_borders;
  slot.opt.edge_threshold_norm = edge_thresh;
  slot.opt.scrub_time_idx = time_idx;
  slot.opt.state_var_idx = state_var_idx;
  slot.opt.selected_region = selected_region;

  tvb_gui::viz::build_brain_mesh(scene, slot.opt, slot.out);

  emscripten::val labels = emscripten::val::array();
  if (slot.conn) {
    for (size_t i = 0; i < slot.conn->region_labels.size(); ++i) {
      labels.set(i, slot.conn->region_labels[i]);
    }
  }

  emscripten::val center = emscripten::val::array();
  center.set(0, slot.out.center[0]);
  center.set(1, slot.out.center[1]);
  center.set(2, slot.out.center[2]);

  emscripten::val res = emscripten::val::object();
  res.set("triVertices", make_js_float32_array(slot.out.tri_vertices));
  res.set("triIndices", make_js_uint32_array(slot.out.tri_indices));
  res.set("lineVertices", make_js_float32_array(slot.out.line_vertices));
  res.set("center", center);
  res.set("boundingRadius", slot.out.bounding_radius);
  res.set("tsMin", slot.out.ts_min);
  res.set("tsMax", slot.out.ts_max);
  res.set("samplePeriodMs", scene.timeseries ? scene.timeseries->sample_period : 1.0);
  res.set("nTime", scene.timeseries ? static_cast<int>(scene.timeseries->shape[0]) : 0);
  res.set("nStateVars", scene.timeseries ? static_cast<int>(std::max<int64_t>(1, scene.timeseries->shape[1])) : 1);
  res.set("nVertices", static_cast<int>(slot.out.tri_vertices.size() / 9));
  res.set("regionLabels", labels);
  res.set("scalarLabel", slot.scalar_label);
  return res;
}

emscripten::val wasm_update_brain_mesh_colors(double handle_d,
                                              const std::string& cell_id,
                                              int time_idx,
                                              int state_var_idx,
                                              int selected_region) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return emscripten::val::null();
  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto it = ctx->mesh_slots.find(cell_id.empty() ? "_default" : cell_id);
  if (it == ctx->mesh_slots.end()) return emscripten::val::null();
  auto& slot = it->second;
  slot.last_used_tick = ++ctx->mesh_lru_clock;

  const bool suppress_ts =
      (slot.overlay_mode == "Parcellation" || slot.overlay_mode == "ScalarMap");

  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  scene.sensors = slot.sensors ? &(*slot.sensors) : nullptr;
  scene.tracts = slot.tracts ? &(*slot.tracts) : nullptr;
  scene.timeseries = (!suppress_ts && slot.ts) ? &(*slot.ts) : nullptr;
  scene.mosaic = slot.mosaic ? &(*slot.mosaic) : nullptr;
  scene.scalar_overlay = (!slot.scalar_slice.empty()) ? &slot.scalar_slice : nullptr;

  slot.opt.scrub_time_idx = time_idx;
  slot.opt.state_var_idx = state_var_idx;
  slot.opt.selected_region = selected_region;

  if (!tvb_gui::viz::update_brain_mesh_colors(scene, slot.opt, slot.out)) {
    return emscripten::val::null();
  }
  return make_js_float32_array(slot.out.tri_vertices);
}

int wasm_pick_brain_region(double handle_d,
                           const std::string& cell_id,
                           float ox,
                           float oy,
                           float oz,
                           float dx,
                           float dy,
                           float dz) {
  auto ctx = acquire_ctx(handle_d);
  if (!ctx) return -1;
  std::lock_guard<std::mutex> lk(ctx->mesh_mtx);
  auto it = ctx->mesh_slots.find(cell_id.empty() ? "_default" : cell_id);
  if (it == ctx->mesh_slots.end()) return -1;
  auto& slot = it->second;
  tvb_gui::viz::BrainMeshScene scene;
  scene.surface = slot.surface ? &(*slot.surface) : nullptr;
  scene.region_mapping = slot.rm ? &(*slot.rm) : nullptr;
  scene.connectivity = slot.conn ? &(*slot.conn) : nullptr;
  return tvb_gui::viz::pick_brain_region_from_ray(scene, slot.opt, {ox, oy, oz}, {dx, dy, dz});
}

emscripten::val wasm_export_datatype_file(double handle_d, const std::string& gid) {
  emscripten::val res = emscripten::val::object();
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao || gid.empty()) {
    res.set("ok", false);
    res.set("error", "DAO unavailable or empty GID.");
    return res;
  }
  auto rec = ctx->dao->find_record(gid);
  if (!rec) {
    res.set("ok", false);
    res.set("error", "Datatype GID not found.");
    return res;
  }
  if (rec->h5_path.empty()) {
    res.set("ok", false);
    res.set("error", "Datatype has no backing file on disk.");
    return res;
  }
  fs::path p(rec->h5_path);
  if (p.is_relative()) {
    p = fs::path(ctx->dao->storage_root()) / p;
  }
  std::FILE* fp = std::fopen(p.string().c_str(), "rb");
  if (!fp) {
    res.set("ok", false);
    res.set("error", "Could not open file: " + p.string());
    return res;
  }
  if (std::fseek(fp, 0, SEEK_END) != 0) {
    std::fclose(fp);
    res.set("ok", false);
    res.set("error", "Could not seek file: " + p.string());
    return res;
  }
  const long sz = std::ftell(fp);
  if (sz < 0) {
    std::fclose(fp);
    res.set("ok", false);
    res.set("error", "Could not stat file size: " + p.string());
    return res;
  }
  std::fseek(fp, 0, SEEK_SET);
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  if (!bytes.empty()) {
    const size_t rd = std::fread(bytes.data(), 1, bytes.size(), fp);
    bytes.resize(rd);
  }
  std::fclose(fp);

  res.set("ok", true);
  res.set("filename", p.filename().string());
  res.set("bytes", make_js_uint8_array(bytes.data(), bytes.size()));
  res.set("error", "");
  return res;
}

emscripten::val wasm_export_project_zip(double handle_d, double project_id_d) {
  emscripten::val res = emscripten::val::object();
  auto ctx = acquire_ctx(handle_d);
  if (!ctx || !ctx->dao) {
    res.set("ok", false);
    res.set("error", "DAO unavailable.");
    return res;
  }
  const int64_t pid = static_cast<int64_t>(project_id_d);
  auto proj = ctx->dao->get_project(pid);
  if (!proj) {
    res.set("ok", false);
    res.set("error", "Project not found.");
    return res;
  }

  mz_zip_archive zip{};
  if (!mz_zip_writer_init_heap(&zip, 0, 1 << 16)) {
    res.set("ok", false);
    res.set("error", "Failed initializing ZIP writer.");
    return res;
  }

  auto fail_zip = [&](const std::string& msg) {
    mz_zip_writer_end(&zip);
    res.set("ok", false);
    res.set("error", msg);
    return res;
  };

  const fs::path root(ctx->dao->storage_root());
  const fs::path db_file(ctx->dao->db_path());
  if (fs::is_regular_file(db_file)) {
    if (!mz_zip_writer_add_file(&zip, db_file.filename().string().c_str(),
                                db_file.string().c_str(), nullptr, 0, MZ_DEFAULT_COMPRESSION)) {
      return fail_zip("Failed adding database file to ZIP archive.");
    }
  }

  std::unordered_set<std::string> seen_names;
  for (const auto& r : ctx->dao->list_datatypes(pid, "")) {
    if (r.h5_path.empty()) continue;
    fs::path p(r.h5_path);
    if (p.is_relative()) p = root / p;
    std::error_code ec;
    if (!fs::is_regular_file(p, ec) || ec) continue;
    std::string arc_name = "datatypes/" + p.filename().string();
    if (!seen_names.insert(arc_name).second) continue;
    if (!mz_zip_writer_add_file(&zip, arc_name.c_str(), p.string().c_str(), nullptr, 0,
                                MZ_DEFAULT_COMPRESSION)) {
      return fail_zip("Failed adding datatype file to ZIP archive: " + arc_name);
    }
  }

  const json manifest = {
      {"project_id", proj->id},
      {"name", proj->name},
      {"description", proj->description},
      {"gid", proj->gid},
      {"sessions", json::parse(wasm_session_list_json(handle_d), nullptr, false)},
  };
  const std::string manifest_str = manifest.dump(2);
  if (!mz_zip_writer_add_mem(&zip, "project_manifest.json", manifest_str.data(),
                             manifest_str.size(), MZ_DEFAULT_COMPRESSION)) {
    return fail_zip("Failed adding project manifest to ZIP archive.");
  }

  void* heap_buf = nullptr;
  size_t heap_size = 0;
  if (!mz_zip_writer_finalize_heap_archive(&zip, &heap_buf, &heap_size)) {
    return fail_zip("Failed finalizing ZIP archive.");
  }

  emscripten::val out_bytes =
      make_js_uint8_array(static_cast<const uint8_t*>(heap_buf), heap_size);
  mz_free(heap_buf);
  mz_zip_writer_end(&zip);

  std::string safe_name = proj->name.empty() ? "tvb_project" : proj->name;
  for (char& ch : safe_name) {
    if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_') ch = '_';
  }

  res.set("ok", true);
  res.set("filename", safe_name + ".zip");
  res.set("bytes", out_bytes);
  res.set("error", "");
  return res;
}

}  // namespace

EMSCRIPTEN_BINDINGS(tvb_studio_wasm) {
  emscripten::function("init", &wasm_init);
  emscripten::function("destroy", &wasm_destroy);
  emscripten::function("defaultProjectId", &wasm_default_project_id);
  emscripten::function("bindProject", &wasm_bind_project);

  emscripten::function("workbenchToolsJson", &wasm_workbench_tools_json);
  emscripten::function("workbenchWorkflowsJson", &wasm_workbench_workflows_json);
  emscripten::function("sessionNew", &wasm_session_new);
  emscripten::function("sessionLoadLatest", &wasm_session_load_latest);
  emscripten::function("sessionLoadById", &wasm_session_load_by_id);
  emscripten::function("sessionListJson", &wasm_session_list_json);
  emscripten::function("sessionSnapshotJson", &wasm_session_snapshot_json);
  emscripten::function("sessionAddCell", &wasm_session_add_cell);
  emscripten::function("sessionAddWorkflow", &wasm_session_add_workflow);
  emscripten::function("sessionRemoveCell", &wasm_session_remove_cell);
  emscripten::function("sessionSetCellParam", &wasm_session_set_cell_param);
  emscripten::function("sessionSetCellParams", &wasm_session_set_cell_params);
  emscripten::function("sessionSetCellBinding", &wasm_session_set_cell_binding);
  emscripten::function("sessionCompatibleSourcesJson", &wasm_session_compatible_sources_json);
  emscripten::function("sessionRunCell", &wasm_session_run_cell);
  emscripten::function("sessionRunStale", &wasm_session_run_stale);
  emscripten::function("sessionRunAllBlocking", &wasm_session_run_all_blocking);
  emscripten::function("sessionPollAsync", &wasm_session_poll_async);
  emscripten::function("sessionForkBranch", &wasm_session_fork_branch);
  emscripten::function("sessionSwitchBranch", &wasm_session_switch_branch);
  emscripten::function("sessionSetAutoRerunPolicy", &wasm_session_set_auto_rerun_policy);
  emscripten::function("sessionSuggestNextJson", &wasm_session_suggest_next_json);
  emscripten::function("sessionSave", &wasm_session_save);
  emscripten::function("setSessionTitle", &wasm_set_session_title);
  emscripten::function("renameBranch", &wasm_rename_branch);

  emscripten::function("connectivityRegionsJsonForCell", &wasm_connectivity_regions_json_for_cell);
  emscripten::function("sessionAvailableSweepParamsJson", &wasm_session_available_sweep_params_json);
  emscripten::function("defaultToolForDatatypeJson", &wasm_default_tool_for_datatype_json);
  emscripten::function("modelCatalogParamsJson", &wasm_model_catalog_params_json);
  emscripten::function("projectLibraryJson", &wasm_project_library_json);
  emscripten::function("renameDatatypeGid", &wasm_rename_datatype_gid);
  emscripten::function("deleteDatatypeGid", &wasm_delete_datatype_gid);
  emscripten::function("importFileIntoCell", &wasm_import_file_into_cell);

  emscripten::function("listProjectsJson", &wasm_list_projects_json);
  emscripten::function("createProjectJson", &wasm_create_project_json);
  emscripten::function("deleteProjectJson", &wasm_delete_project_json);
  emscripten::function("listDatatypesJson", &wasm_list_datatypes_json);
  emscripten::function("provenanceEdgesJson", &wasm_provenance_edges_json);
  emscripten::function("importFileJson", &wasm_import_file_json);
  emscripten::function("createOfflineTestKit", &wasm_create_offline_test_kit);
  emscripten::function("regionLabelsJson", &wasm_region_labels_json);
  emscripten::function("cloneModifiedConnectivity", &wasm_clone_modified_connectivity);
  emscripten::function("createSyntheticConnectivity", &wasm_create_synthetic_connectivity);
  emscripten::function("listCatalogJson", &wasm_list_catalog_json);
  emscripten::function("launchStarterPackDownload", &wasm_launch_starter_pack_download);
  emscripten::function("launchCatalogDownload", &wasm_launch_catalog_download);

  emscripten::function("queueSnapshotJson", &wasm_queue_snapshot_json);
  emscripten::function("pollEventsAndNoticesJson", &wasm_poll_events_and_notices_json);
  emscripten::function("resourceSnapshotJson", &wasm_resource_snapshot_json);
  emscripten::function("queueAction", &wasm_queue_action);
  emscripten::function("pumpOneJob", &wasm_pump_one_job);

  emscripten::function("buildBrainMesh", &wasm_build_brain_mesh);
  emscripten::function("updateBrainMeshColors", &wasm_update_brain_mesh_colors);
  emscripten::function("pickBrainRegion", &wasm_pick_brain_region);
  emscripten::function("exportDatatypeFile", &wasm_export_datatype_file);
  emscripten::function("exportProjectZip", &wasm_export_project_zip);
}
