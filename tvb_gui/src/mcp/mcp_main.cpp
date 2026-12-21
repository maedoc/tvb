// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-mcp") — Native C++17 MCP Server with Live GUI/TUI Copilot.
// Speaks MCP JSON-RPC 2.0 over stdio (supports newline-delimited and Content-Length framing).
// Auto-attaches to a running tvb-studio (GUI) or tvb-tui (TUI) via <storage_root>/copilot.json,
// or falls back seamlessly to an in-process headless SessionDAG persisted to SQLite/HDF5.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "../app/job_manager.hpp"
#include "../copilot/copilot_server.hpp"
#include "../core/datatypes.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"
#include "../workbench/session_dag.hpp"
#include "../workbench/workbench_session.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

std::string default_storage_dir() {
  if (const char* home = std::getenv("HOME")) {
    if (*home != '\0') return (fs::path(home) / ".tvb-studio").string();
  }
  if (const char* userprofile = std::getenv("USERPROFILE")) {
    if (*userprofile != '\0') return (fs::path(userprofile) / ".tvb-studio").string();
  }
  return (fs::current_path() / "tvb_studio_data").string();
}

// ---------------------------------------------------------------------------
// Headless Fallback Engine (used when neither tvb-studio nor tvb-tui is live)
// ---------------------------------------------------------------------------

struct HeadlessBackend {
  std::string storage_root;
  std::unique_ptr<tvb_gui::dao::ProjectDao> dao;
  tvb_gui::dao::ProjectRecord active_project;
  tvb_gui::app::JobManager jobs;
  tvb::workbench::WorkbenchSession wb;
  tvb::workbench::SessionDAG session;
  bool initialized = false;

  bool ensure_open(std::string* err = nullptr) {
    if (initialized) return true;
    std::error_code ec;
    fs::create_directories(storage_root, ec);
    dao = std::make_unique<tvb_gui::dao::ProjectDao>(storage_root);
    if (!dao->open(err)) {
      dao.reset();
      return false;
    }
    active_project = dao->ensure_default_project();
    wb.bind_project(dao.get(), active_project.id, &jobs);
    session.bind(&wb, dao.get(), active_project.id, &jobs);
    if (!session.load_latest_from_dao(nullptr)) {
      session.new_session("MCP Headless Session");
    }
    initialized = true;
    return true;
  }

  void shutdown() {
    if (!initialized) return;
    session.save_to_dao(nullptr);
    jobs.cancel_all();
    jobs.wait();
    if (dao) dao->close();
    dao.reset();
    initialized = false;
  }

  json build_session_json(const std::string& anchor_cell_id = "",
                          const std::string& suggest_query = "") {
    session.poll_async_completions();
    json j = session.to_json();
    j["stale_count"] = session.stale_count();
    j["running_or_queued_count"] = session.running_or_queued_count();
    json active_ids = json::array();
    for (const auto* c : session.active_branch_cells()) active_ids.push_back(c->id);
    j["active_branch_cell_ids"] = std::move(active_ids);
    const std::string anchor = !anchor_cell_id.empty()
                                   ? anchor_cell_id
                                   : (!j["active_branch_cell_ids"].empty()
                                          ? j["active_branch_cell_ids"].back().get<std::string>()
                                          : "");
    json sugg = json::array();
    for (const auto& s : session.suggest_next(anchor, suggest_query)) {
      sugg.push_back({
          {"is_workflow", s.is_workflow},
          {"id", s.id},
          {"title", s.title},
          {"category", s.category},
          {"type_compatible", s.type_compatible},
          {"matched_input_hint", s.matched_input_hint},
      });
    }
    j["suggestions"] = std::move(sugg);
    return j;
  }

  json handle_rpc(const std::string& method, const json& params) {
    std::string err;
    if (!ensure_open(&err)) {
      return {{"ok", false}, {"error", "Failed opening storage: " + err}};
    }
    session.poll_async_completions();

    if (method == "copilot.ui_status" || method == "copilot.ping") {
      const auto qs = jobs.queue_snapshot();
      return {
          {"ok", true},
          {"result",
           {
               {"surface", "headless"},
               {"storage_root", storage_root},
               {"project_id", active_project.id},
               {"project_name", active_project.name},
               {"session_id", session.session_id()},
               {"session_title", session.title()},
               {"active_branch_id", session.active_branch_id()},
               {"stale_count", session.stale_count()},
               {"running_jobs", session.running_or_queued_count()},
               {"queue",
                {
                    {"has_active", qs.has_active},
                    {"active_title", qs.active_title},
                    {"active_status", qs.active_status},
                    {"active_progress_01", qs.active_progress_01},
                    {"queued_count", qs.queued.size()},
                }},
           }},
      };
    }

    if (method == "copilot.list_tools") {
      const std::string cat = params.value("category", std::string{});
      const std::string q = params.value("query", std::string{});
      auto lower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
      };
      const std::string ql = lower(q);
      json out = json::array();
      for (const auto& t : wb.list_tools(cat)) {
        if (!ql.empty()) {
          if (lower(t.id).find(ql) == std::string::npos &&
              lower(t.title).find(ql) == std::string::npos &&
              lower(t.description).find(ql) == std::string::npos) {
            continue;
          }
        }
        out.push_back(tvb::workbench::to_json(t));
      }
      return {{"ok", true}, {"result", out}};
    }

    if (method == "copilot.list_workflows") {
      const std::string cat = params.value("category", std::string{});
      json out = json::array();
      for (const auto& w : wb.list_workflows(cat)) {
        out.push_back(tvb::workbench::to_json(w));
      }
      return {{"ok", true}, {"result", out}};
    }

    if (method == "copilot.model_catalog") {
      const std::string model_name = params.value("model", std::string{});
      json out = json::array();
      for (const auto& m : tvb_gui::all_model_catalog_entries()) {
        if (!model_name.empty() && m.name != model_name) continue;
        json ps = json::array();
        for (const auto& p : m.params) {
          ps.push_back({
              {"name", p.name},
              {"label", p.label},
              {"default_val", p.default_val},
              {"lo", p.lo},
              {"hi", p.hi},
              {"doc", p.doc},
          });
        }
        out.push_back({{"name", m.name}, {"n_svar", m.svar_names.size()}, {"params", std::move(ps)}});
      }
      return {{"ok", true}, {"result", out}};
    }

    if (method == "copilot.get_session") {
      return {
          {"ok", true},
          {"result", build_session_json(params.value("anchor_cell_id", std::string{}),
                                        params.value("suggest_query", std::string{}))},
      };
    }

    if (method == "copilot.list_sessions") {
      json out = json::array();
      for (const auto& s : dao->list_sessions(active_project.id)) {
        out.push_back({
            {"id", s.id},
            {"title", s.title},
            {"active_branch", s.active_branch},
            {"updated_at", s.updated_at},
        });
      }
      return {{"ok", true}, {"result", out}};
    }

    if (method == "copilot.new_session") {
      session.new_session(params.value("title", std::string("Untitled Session")));
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", build_session_json()}};
    }

    if (method == "copilot.load_session") {
      const std::string id = params.value("session_id", std::string{});
      std::string lerr;
      const bool ok = id.empty() ? session.load_latest_from_dao(&lerr)
                                 : session.load_from_dao(id, &lerr);
      if (!ok) return {{"ok", false}, {"error", lerr.empty() ? "Session not found." : lerr}};
      return {{"ok", true}, {"result", build_session_json()}};
    }

    if (method == "copilot.save_session") {
      std::string serr;
      const bool ok = session.save_to_dao(&serr);
      return ok ? json{{"ok", true}, {"result", {{"session_id", session.session_id()}}}}
                : json{{"ok", false}, {"error", serr}};
    }

    if (method == "copilot.list_datatypes") {
      const std::string type_filter = params.value("type_filter", std::string{});
      json out = json::array();
      for (const auto& r : dao->list_datatypes(active_project.id, type_filter)) {
        out.push_back({
            {"gid", r.gid},
            {"type", r.type},
            {"title", r.title},
            {"shape_summary", r.shape_summary},
            {"disk_size", r.disk_size},
            {"subject", r.subject},
        });
      }
      return {{"ok", true}, {"result", out}};
    }

    if (method == "copilot.inspect_datatype") {
      const std::string gid = params.value("gid", std::string{});
      for (const auto& r : dao->list_datatypes(active_project.id, "")) {
        if (r.gid == gid) {
          json edges = json::array();
          for (const auto& e : dao->get_provenance_edges(active_project.id)) {
            if (e.input_gid == gid || e.output_gid == gid) {
              edges.push_back({{"op", e.op_name}, {"in", e.input_gid}, {"out", e.output_gid}});
            }
          }
          return {
              {"ok", true},
              {"result",
               {
                   {"gid", r.gid},
                   {"type", r.type},
                   {"title", r.title},
                   {"shape_summary", r.shape_summary},
                   {"h5_path", r.h5_path},
                   {"disk_size", r.disk_size},
                   {"subject", r.subject},
                   {"provenance", std::move(edges)},
               }},
          };
        }
      }
      return {{"ok", false}, {"error", "Datatype not found: " + gid}};
    }

    if (method == "copilot.add_cell") {
      const std::string tool_id = params.value("tool_id", std::string{});
      if (!wb.find_tool(tool_id)) {
        return {{"ok", false}, {"error", "Unknown tool_id: " + tool_id}};
      }
      const json p = params.contains("params") && params["params"].is_object()
                         ? params["params"]
                         : json::object();
      const std::string after = params.value("after_cell_id", std::string{});
      const bool auto_run = params.value("auto_run", true);
      const std::string cid = session.add_cell(tool_id, p, after, auto_run);
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", {{"cell_id", cid}, {"session", build_session_json(cid)}}}};
    }

    if (method == "copilot.add_workflow") {
      const std::string wf_id = params.value("workflow_id", std::string{});
      if (!wb.find_workflow(wf_id)) {
        return {{"ok", false}, {"error", "Unknown workflow_id: " + wf_id}};
      }
      const std::string after = params.value("after_cell_id", std::string{});
      const bool auto_run = params.value("auto_run", true);
      const auto cids = session.add_workflow(wf_id, after, auto_run);
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", {{"cell_ids", cids}, {"session", build_session_json()}}}};
    }

    if (method == "copilot.set_cell_params") {
      const std::string cid = params.value("cell_id", std::string{});
      if (!session.find_cell(cid)) return {{"ok", false}, {"error", "Cell not found: " + cid}};
      const json patch = params.contains("params") && params["params"].is_object()
                             ? params["params"]
                             : json::object();
      session.set_cell_params(cid, patch);
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", build_session_json(cid)}};
    }

    if (method == "copilot.set_cell_binding") {
      const std::string cid = params.value("cell_id", std::string{});
      const std::string port = params.value("port_name", std::string{});
      const std::string tgt = params.value("target", std::string{});
      if (!session.find_cell(cid)) return {{"ok", false}, {"error", "Cell not found: " + cid}};
      session.set_cell_binding(cid, port, tgt);
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", build_session_json(cid)}};
    }

    if (method == "copilot.remove_cell") {
      const std::string cid = params.value("cell_id", std::string{});
      const bool ok = session.remove_cell(cid);
      session.save_to_dao(nullptr);
      return ok ? json{{"ok", true}, {"result", build_session_json()}}
                : json{{"ok", false}, {"error", "Cell not found: " + cid}};
    }

    if (method == "copilot.run_cell") {
      const std::string cid = params.value("cell_id", std::string{});
      const bool cascade = params.value("cascade_downstream", true);
      if (!session.find_cell(cid)) return {{"ok", false}, {"error", "Cell not found: " + cid}};
      const bool ok = session.run_cell(cid, cascade, /*force_sync=*/params.value("wait", true));
      session.save_to_dao(nullptr);
      return {{"ok", ok}, {"result", build_session_json(cid)}};
    }

    if (method == "copilot.run_stale") {
      const size_t n = session.run_stale_cells(/*force_sync=*/params.value("wait", true));
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", {{"ran", n}, {"session", build_session_json()}}}};
    }

    if (method == "copilot.fork_branch") {
      const std::string after = params.value("after_cell_id", std::string{});
      const std::string name = params.value("name", std::string{});
      const std::string bid = session.fork_branch(after, name);
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", {{"branch_id", bid}, {"session", build_session_json()}}}};
    }

    if (method == "copilot.switch_branch") {
      const std::string bid = params.value("branch_id", std::string{});
      const bool ok = session.switch_branch(bid);
      session.save_to_dao(nullptr);
      return ok ? json{{"ok", true}, {"result", build_session_json()}}
                : json{{"ok", false}, {"error", "Branch not found: " + bid}};
    }

    if (method == "copilot.set_policy") {
      auto& pol = session.policy_mut();
      if (params.contains("enabled")) {
        if (!params["enabled"].is_boolean()) return {{"ok", false}, {"error", "enabled must be a boolean"}};
        pol.enabled = params["enabled"].get<bool>();
      }
      if (params.contains("threshold_ms")) {
        if (!params["threshold_ms"].is_number()) return {{"ok", false}, {"error", "threshold_ms must be a number"}};
        pol.threshold_ms = params["threshold_ms"].get<double>();
      }
      if (params.contains("always_rerun_all")) {
        if (!params["always_rerun_all"].is_boolean()) return {{"ok", false}, {"error", "always_rerun_all must be a boolean"}};
        pol.always_rerun_all = params["always_rerun_all"].get<bool>();
      }
      session.save_to_dao(nullptr);
      return {{"ok", true}, {"result", build_session_json()}};
    }

    if (method == "copilot.ui_focus" || method == "copilot.ui_capture_snapshot") {
      return {
          {"ok", false},
          {"error", "No live tvb-studio or tvb-tui UI is running for storage '" + storage_root + "'."},
      };
    }

    return {{"ok", false}, {"error", "Unknown copilot method: " + method}};
  }
};

// ---------------------------------------------------------------------------
// Router: Auto-attach to live GUI/TUI, or execute on HeadlessBackend
// ---------------------------------------------------------------------------

struct McpRouter {
  std::string storage_root;
  bool headless_only = false;
  HeadlessBackend headless;

  explicit McpRouter(std::string root, bool hl) : storage_root(std::move(root)), headless_only(hl) {
    headless.storage_root = storage_root;
  }

  ~McpRouter() { headless.shutdown(); }

  std::optional<tvb_gui::copilot::CopilotDiscoveryInfo> try_live() const {
    if (headless_only) return std::nullopt;
    return tvb_gui::copilot::CopilotClient::probe_live(storage_root, 750);
  }

  json invoke(const std::string& method, const json& params, std::string* out_surface = nullptr) {
    if (auto live = try_live()) {
      if (out_surface) *out_surface = live->surface;
      std::string err;
      auto resp = tvb_gui::copilot::CopilotClient::call(*live, method, params, 30000, &err);
      if (resp && resp->is_object()) {
        return *resp;
      }
      return {{"ok", false}, {"error", "Live copilot IPC failed: " + err}};
    }
    if (out_surface) *out_surface = "headless";
    return headless.handle_rpc(method, params);
  }

  void wait_until_idle(int timeout_ms) {
    auto live = try_live();
    if (!live) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(500, timeout_ms));
      while ((headless.jobs.is_busy() || headless.session.running_or_queued_count() > 0u) &&
             std::chrono::steady_clock::now() < deadline) {
        headless.jobs.wait();
        headless.session.poll_async_completions();
      }
      headless.session.poll_async_completions();
      headless.session.save_to_dao(nullptr);
      return;
    }
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(500, timeout_ms));
    while (std::chrono::steady_clock::now() < deadline) {
      std::string err;
      auto resp = tvb_gui::copilot::CopilotClient::call(*live, "copilot.ui_status", json::object(), 5000, &err);
      if (!resp || !resp->value("ok", false)) break;
      const auto& r = (*resp)["result"];
      const int running = r.value("running_jobs", 0);
      if (running <= 0) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
  }
};

// ---------------------------------------------------------------------------
// MCP Tool Definitions
// ---------------------------------------------------------------------------

json build_tools_list() {
  return json::array({
      {
          {"name", "tvb_ui_status"},
          {"description", "Check whether a live tvb-studio GUI or tvb-tui is attached for copilot control, or whether tvb-mcp is running in headless storage mode. Returns project, session, branch, focused cell, stale count, and active queue jobs."},
          {"inputSchema", {{"type", "object"}, {"properties", json::object()}}},
      },
      {
          {"name", "tvb_catalog_list"},
          {"description", "List available TVB workbench tools, multi-step workflows, or neural mass model parameters with optional category/fuzzy filter."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"kind", {{"type", "string"}, {"enum", json::array({"all", "tools", "workflows", "models"})}, {"default", "all"}}},
                  {"category", {{"type", "string"}}},
                  {"query", {{"type", "string"}}},
                  {"model", {{"type", "string"}, {"description", "Optional model name filter when kind=models"}}},
              }},
          }},
      },
      {
          {"name", "tvb_session_get"},
          {"description", "Read the active SessionDAG state: cells, parameters, bindings, summaries, errors, output GIDs, plot scene metadata, logs, and type-aware next-step suggestions."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"anchor_cell_id", {{"type", "string"}}},
                  {"suggest_query", {{"type", "string"}}},
              }},
          }},
      },
      {
          {"name", "tvb_session_manage"},
          {"description", "Manage sessions, branches, and auto-rerun reactivity policy."},
          {"inputSchema", {
              {"type", "object"},
              {"required", json::array({"action"})},
              {"properties", {
                  {"action", {{"type", "string"}, {"enum", json::array({"list", "new", "load", "save", "fork_branch", "switch_branch", "set_policy"})}}},
                  {"title", {{"type", "string"}}},
                  {"session_id", {{"type", "string"}}},
                  {"after_cell_id", {{"type", "string"}}},
                  {"branch_id", {{"type", "string"}}},
                  {"name", {{"type", "string"}}},
                  {"enabled", {{"type", "boolean"}}},
                  {"threshold_ms", {{"type", "number"}}},
                  {"always_rerun_all", {{"type", "boolean"}}},
              }},
          }},
      },
      {
          {"name", "tvb_cell_add"},
          {"description", "Add a composable TVB tool cell to the active session (and live-focus it in the GUI/TUI if attached)."},
          {"inputSchema", {
              {"type", "object"},
              {"required", json::array({"tool_id"})},
              {"properties", {
                  {"tool_id", {{"type", "string"}}},
                  {"params", {{"type", "object"}}},
                  {"after_cell_id", {{"type", "string"}}},
                  {"auto_run", {{"type", "boolean"}, {"default", true}}},
                  {"wait", {{"type", "boolean"}, {"default", true}}},
                  {"focus", {{"type", "boolean"}, {"default", true}}},
                  {"timeout_ms", {{"type", "integer"}, {"default", 30000}}},
              }},
          }},
      },
      {
          {"name", "tvb_workflow_add"},
          {"description", "Instantiate a multi-step TVB workflow template into the active session."},
          {"inputSchema", {
              {"type", "object"},
              {"required", json::array({"workflow_id"})},
              {"properties", {
                  {"workflow_id", {{"type", "string"}}},
                  {"after_cell_id", {{"type", "string"}}},
                  {"auto_run", {{"type", "boolean"}, {"default", true}}},
                  {"wait", {{"type", "boolean"}, {"default", true}}},
                  {"timeout_ms", {{"type", "integer"}, {"default", 30000}}},
              }},
          }},
      },
      {
          {"name", "tvb_cell_update"},
          {"description", "Patch cell parameters, change an input port binding, select active plot scene, or delete a cell."},
          {"inputSchema", {
              {"type", "object"},
              {"required", json::array({"cell_id"})},
              {"properties", {
                  {"cell_id", {{"type", "string"}}},
                  {"params", {{"type", "object"}}},
                  {"binding_port", {{"type", "string"}}},
                  {"binding_target", {{"type", "string"}}},
                  {"active_scene_idx", {{"type", "integer"}}},
                  {"remove", {{"type", "boolean"}, {"default", false}}},
              }},
          }},
      },
      {
          {"name", "tvb_session_run"},
          {"description", "Execute a specific cell (with optional downstream cascade) or all stale cells. In live GUI/TUI mode, jobs run asynchronously so the UI stays responsive while MCP optionally waits for completion."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"cell_id", {{"type", "string"}, {"description", "Cell ID to run; omit to run all stale cells."}}},
                  {"cascade_downstream", {{"type", "boolean"}, {"default", true}}},
                  {"wait", {{"type", "boolean"}, {"default", true}}},
                  {"timeout_ms", {{"type", "integer"}, {"default", 30000}}},
              }},
          }},
      },
      {
          {"name", "tvb_project_datatypes"},
          {"description", "List persisted datatypes in the active project or inspect metadata and provenance for a specific GID."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"gid", {{"type", "string"}, {"description", "Optional GID to inspect in detail."}}},
                  {"type_filter", {{"type", "string"}}},
              }},
          }},
      },
      {
          {"name", "tvb_ui_control"},
          {"description", "Live-copilot UI navigation for attached tvb-studio GUI or tvb-tui (focus cell, switch workspace, toggle sidebars/queue, change scene, or gracefully quit)."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"focus_cell_id", {{"type", "string"}}},
                  {"workspace", {{"type", "string"}, {"description", "GUI workspace: session|data|mosaic|sweep|sbi|analyze|viz"}}},
                  {"show_left_sidebar", {{"type", "boolean"}}},
                  {"show_right_sidebar", {{"type", "boolean"}}},
                  {"show_queue", {{"type", "boolean"}}},
                  {"active_scene_idx", {{"type", "integer"}}},
                  {"quit", {{"type", "boolean"}, {"default", false}}},
              }},
          }},
      },
      {
          {"name", "tvb_ui_snapshot"},
          {"description", "Capture a visual snapshot of the live attached UI: PNG screenshot from tvb-studio GUI (returned as MCP image + file path) or rendered Unicode/ANSI frame from tvb-tui."},
          {"inputSchema", {
              {"type", "object"},
              {"properties", {
                  {"cols", {{"type", "integer"}, {"default", 140}}},
                  {"rows", {{"type", "integer"}, {"default", 42}}},
                  {"output_path", {{"type", "string"}}},
              }},
          }},
      },
  });
}

json make_text_result(const json& payload, bool is_error = false) {
  return {
      {"content", json::array({{{"type", "text"}, {"text", payload.dump(2)}}})},
      {"isError", is_error},
  };
}

json dispatch_tool_call(McpRouter& router, const std::string& name, const json& args) {
  if (name == "tvb_ui_status") {
    auto resp = router.invoke("copilot.ui_status", json::object());
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_catalog_list") {
    const std::string kind = args.value("kind", std::string("all"));
    json combined = json::object();
    bool ok = true;
    if (kind == "all" || kind == "tools") {
      auto r = router.invoke("copilot.list_tools", args);
      ok = ok && r.value("ok", false);
      combined["tools"] = r.value("result", json::array());
    }
    if (kind == "all" || kind == "workflows") {
      auto r = router.invoke("copilot.list_workflows", args);
      ok = ok && r.value("ok", false);
      combined["workflows"] = r.value("result", json::array());
    }
    if (kind == "models") {
      auto r = router.invoke("copilot.model_catalog", args);
      ok = ok && r.value("ok", false);
      combined["models"] = r.value("result", json::array());
    }
    return make_text_result({{"ok", ok}, {"catalog", std::move(combined)}}, !ok);
  }

  if (name == "tvb_session_get") {
    auto resp = router.invoke("copilot.get_session", args);
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_session_manage") {
    const std::string action = args.value("action", std::string{});
    std::string method;
    if (action == "list") method = "copilot.list_sessions";
    else if (action == "new") method = "copilot.new_session";
    else if (action == "load") method = "copilot.load_session";
    else if (action == "save") method = "copilot.save_session";
    else if (action == "fork_branch") method = "copilot.fork_branch";
    else if (action == "switch_branch") method = "copilot.switch_branch";
    else if (action == "set_policy") method = "copilot.set_policy";
    else return make_text_result({{"ok", false}, {"error", "Invalid action: " + action}}, true);
    auto resp = router.invoke(method, args);
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_cell_add") {
    const bool wait = args.value("wait", true);
    const int timeout_ms = args.value("timeout_ms", 30000);
    auto resp = router.invoke("copilot.add_cell", args);
    if (resp.value("ok", false) && wait && args.value("auto_run", true)) {
      router.wait_until_idle(timeout_ms);
      auto refreshed = router.invoke("copilot.get_session", json::object());
      if (refreshed.value("ok", false)) resp["result"]["session"] = refreshed["result"];
    }
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_workflow_add") {
    const bool wait = args.value("wait", true);
    const int timeout_ms = args.value("timeout_ms", 30000);
    auto resp = router.invoke("copilot.add_workflow", args);
    if (resp.value("ok", false) && wait && args.value("auto_run", true)) {
      router.wait_until_idle(timeout_ms);
      auto refreshed = router.invoke("copilot.get_session", json::object());
      if (refreshed.value("ok", false)) resp["result"]["session"] = refreshed["result"];
    }
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_cell_update") {
    const std::string cid = args.value("cell_id", std::string{});
    if (args.value("remove", false)) {
      auto resp = router.invoke("copilot.remove_cell", {{"cell_id", cid}});
      return make_text_result(resp, !resp.value("ok", false));
    }
    json last = {{"ok", true}};
    if (args.contains("params") && args["params"].is_object()) {
      last = router.invoke("copilot.set_cell_params", {{"cell_id", cid}, {"params", args["params"]}});
      if (!last.value("ok", false)) return make_text_result(last, true);
    }
    if (args.contains("binding_port") && args["binding_port"].is_string()) {
      last = router.invoke("copilot.set_cell_binding", {
          {"cell_id", cid},
          {"port_name", args["binding_port"]},
          {"target", args.value("binding_target", std::string{})},
      });
      if (!last.value("ok", false)) return make_text_result(last, true);
    }
    if (args.contains("active_scene_idx")) {
      last = router.invoke("copilot.ui_focus", {
          {"focus_cell_id", cid},
          {"active_scene_idx", args["active_scene_idx"]},
      });
    }
    return make_text_result(last, !last.value("ok", false));
  }

  if (name == "tvb_session_run") {
    const bool wait = args.value("wait", true);
    const int timeout_ms = args.value("timeout_ms", 30000);
    const std::string cid = args.value("cell_id", std::string{});
    json resp = cid.empty() ? router.invoke("copilot.run_stale", args)
                            : router.invoke("copilot.run_cell", args);
    if (resp.value("ok", false) && wait) {
      router.wait_until_idle(timeout_ms);
      auto refreshed = router.invoke("copilot.get_session", json::object());
      if (refreshed.value("ok", false)) resp["result"] = refreshed["result"];
    }
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_project_datatypes") {
    const std::string gid = args.value("gid", std::string{});
    auto resp = gid.empty() ? router.invoke("copilot.list_datatypes", args)
                            : router.invoke("copilot.inspect_datatype", args);
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_ui_control") {
    auto resp = router.invoke("copilot.ui_focus", args);
    return make_text_result(resp, !resp.value("ok", false));
  }

  if (name == "tvb_ui_snapshot") {
    auto resp = router.invoke("copilot.ui_capture_snapshot", args);
    if (!resp.value("ok", false)) {
      return make_text_result(resp, true);
    }
    const auto& r = resp["result"];
    json content = json::array();
    if (r.contains("base64_png") && r["base64_png"].is_string()) {
      content.push_back({
          {"type", "image"},
          {"data", r["base64_png"]},
          {"mimeType", "image/png"},
      });
      json meta = {
          {"surface", r.value("surface", "gui")},
          {"path", r.value("path", "")},
          {"width", r.value("width", 0)},
          {"height", r.value("height", 0)},
      };
      content.push_back({{"type", "text"}, {"text", meta.dump(2)}});
    } else if (r.contains("text") && r["text"].is_string()) {
      content.push_back({{"type", "text"}, {"text", r["text"]}});
    } else {
      content.push_back({{"type", "text"}, {"text", resp.dump(2)}});
    }
    return {{"content", std::move(content)}, {"isError", false}};
  }

  return make_text_result({{"ok", false}, {"error", "Unknown MCP tool: " + name}}, true);
}

// ---------------------------------------------------------------------------
// Stdio JSON-RPC Framing (auto-detects newline JSON vs Content-Length headers)
// ---------------------------------------------------------------------------

bool read_mcp_message(std::istream& in, std::string& out_body, bool& out_content_length_mode) {
  out_body.clear();
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line.rfind("Content-Length:", 0) == 0 || line.rfind("content-length:", 0) == 0) {
      out_content_length_mode = true;
      std::string len_str = line.substr(line.find(':') + 1);
      while (!len_str.empty() && (len_str.front() == ' ' || len_str.front() == '\t')) len_str.erase(len_str.begin());
      while (!len_str.empty() && (len_str.back() == ' ' || len_str.back() == '\t')) len_str.pop_back();
      size_t content_len = 0;
      const auto [ptr, ec] = std::from_chars(len_str.data(), len_str.data() + len_str.size(), content_len);
      while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) break;
      }
      constexpr size_t kMaxMcpPayload = 32u * 1024u * 1024u;
      if (ec != std::errc() || ptr != len_str.data() + len_str.size() || content_len > kMaxMcpPayload) {
        out_body.clear();
        return false;
      }
      out_body.resize(content_len);
      in.read(out_body.data(), static_cast<std::streamsize>(content_len));
      return in.gcount() == static_cast<std::streamsize>(content_len);
    }
    out_content_length_mode = false;
    out_body = line;
    return true;
  }
  return false;
}

void write_mcp_message(std::ostream& out, const json& msg, bool content_length_mode) {
  const std::string body = msg.dump(-1, ' ', false, json::error_handler_t::replace);
  if (content_length_mode) {
    out << "Content-Length: " << body.size() << "\r\n\r\n" << body;
  } else {
    out << body << "\n";
  }
  out.flush();
}

int run_self_test() {
  const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path tmp_dir =
      fs::temp_directory_path() / ("tvb_mcp_selftest_" + std::to_string(ticks));
  std::error_code ec;
  fs::create_directories(tmp_dir, ec);

  McpRouter router(tmp_dir.string(), /*headless_only=*/true);
  auto st = dispatch_tool_call(router, "tvb_ui_status", json::object());
  if (st.value("isError", true)) {
    std::cerr << "[MCP SELF-TEST] ui_status failed\n";
    return 1;
  }
  auto add = dispatch_tool_call(router, "tvb_cell_add", {
      {"tool_id", "dyn.phase_plane_2d"},
      {"params", {{"model", "MontbrioPazoRoxin"}}},
      {"auto_run", true},
      {"wait", true},
  });
  if (add.value("isError", true)) {
    std::cerr << "[MCP SELF-TEST] cell_add failed: " << add.dump() << "\n";
    return 1;
  }
  router.headless.shutdown();
  fs::remove_all(tmp_dir, ec);
  std::cout << "[MCP SELF-TEST] PASSED.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string storage_root = default_storage_dir();
  bool headless_only = false;
  bool self_test = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--storage" && i + 1 < argc) {
      storage_root = argv[++i];
    } else if (arg == "--headless-only") {
      headless_only = true;
    } else if (arg == "--self-test") {
      self_test = true;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "tvb-mcp — TVB Studio Model Context Protocol (MCP) Server\n"
                << "Usage: tvb-mcp [--storage <dir>] [--headless-only] [--self-test]\n";
      return 0;
    }
  }

  if (self_test) return run_self_test();

  McpRouter router(storage_root, headless_only);
  std::string raw_msg;
  bool cl_mode = false;

  while (read_mcp_message(std::cin, raw_msg, cl_mode)) {
    json req;
    try {
      req = json::parse(raw_msg);
    } catch (const std::exception& e) {
      write_mcp_message(std::cout, {
          {"jsonrpc", "2.0"},
          {"id", nullptr},
          {"error", {{"code", -32700}, {"message", std::string("Parse error: ") + e.what()}}},
      }, cl_mode);
      continue;
    }

    const bool has_id = req.contains("id") && !req["id"].is_null();
    const json id = has_id ? req["id"] : json(nullptr);
    const std::string method = req.value("method", std::string{});
    const json params =
        req.contains("params") && req["params"].is_object() ? req["params"] : json::object();

    if (method == "notifications/initialized" || !has_id) {
      continue;
    }

    json result;
    json error;
    if (method == "initialize") {
      const std::string client_proto = params.value("protocolVersion", std::string("2024-11-05"));
      result = {
          {"protocolVersion", client_proto == "2025-03-26" ? "2025-03-26" : "2024-11-05"},
          {"capabilities", {{"tools", json::object()}, {"resources", json::object()}}},
          {"serverInfo", {{"name", "tvb-mcp"}, {"version", "1.0.0"}}},
      };
    } else if (method == "ping") {
      result = json::object();
    } else if (method == "tools/list") {
      result = {{"tools", build_tools_list()}};
    } else if (method == "tools/call") {
      try {
        const std::string tool_name = params.value("name", std::string{});
        const json tool_args =
            params.contains("arguments") && params["arguments"].is_object()
                ? params["arguments"]
                : json::object();
        result = dispatch_tool_call(router, tool_name, tool_args);
      } catch (const std::exception& e) {
        error = {{"code", -32603}, {"message", e.what()}};
      }
    } else if (method == "resources/list") {
      result = {
          {"resources", json::array({
              {{"uri", "tvb://session/current"}, {"name", "Current SessionDAG"}, {"mimeType", "application/json"}},
              {{"uri", "tvb://catalog/tools"}, {"name", "Workbench Tools Catalog"}, {"mimeType", "application/json"}},
              {{"uri", "tvb://catalog/workflows"}, {"name", "Workbench Workflows Catalog"}, {"mimeType", "application/json"}},
              {{"uri", "tvb://project/datatypes"}, {"name", "Project Datatypes"}, {"mimeType", "application/json"}},
          })},
      };
    } else if (method == "resources/read") {
      try {
        const std::string uri = params.value("uri", std::string{});
        json data;
        if (uri == "tvb://session/current") data = router.invoke("copilot.get_session", json::object());
        else if (uri == "tvb://catalog/tools") data = router.invoke("copilot.list_tools", json::object());
        else if (uri == "tvb://catalog/workflows") data = router.invoke("copilot.list_workflows", json::object());
        else if (uri == "tvb://project/datatypes") data = router.invoke("copilot.list_datatypes", json::object());
        else error = {{"code", -32002}, {"message", "Resource not found: " + uri}};
        if (error.is_null()) {
          result = {{"contents", json::array({{{"uri", uri}, {"mimeType", "application/json"}, {"text", data.dump(2)}}})}};
        }
      } catch (const std::exception& e) {
        error = {{"code", -32603}, {"message", e.what()}};
      }
    } else {
      error = {{"code", -32601}, {"message", "Method not found: " + method}};
    }

    if (!error.is_null()) {
      write_mcp_message(std::cout, {{"jsonrpc", "2.0"}, {"id", id}, {"error", error}}, cl_mode);
    } else {
      write_mcp_message(std::cout, {{"jsonrpc", "2.0"}, {"id", id}, {"result", result}}, cl_mode);
    }
  }
  return 0;
}
