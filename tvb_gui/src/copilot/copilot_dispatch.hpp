// -*- coding: utf-8 -*-
// Shared main-thread Copilot RPC dispatcher used by both StudioApp (GUI) and TuiApp (TUI).
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <algorithm>
#include <cctype>
#include <functional>
#include <optional>
#include <string>

#include <nlohmann/json.hpp>

#include "../app/job_manager.hpp"
#include "../core/model_catalog_data.hpp"
#include "../dao/project_dao.hpp"
#include "../workbench/session_dag.hpp"
#include "../workbench/workbench_session.hpp"
#include "copilot_server.hpp"

namespace tvb_gui {
namespace copilot {

struct SurfaceCopilotHooks {
  std::string surface;       // "gui" | "tui"
  std::string storage_root;
  int64_t project_id = 0;
  std::string project_name;

  tvb_gui::dao::ProjectDao* dao = nullptr;
  tvb_gui::app::JobManager* jobs = nullptr;
  tvb::workbench::WorkbenchSession* wb = nullptr;
  tvb::workbench::SessionDAG* session = nullptr;

  std::function<std::string()> get_focused_cell_id;
  std::function<std::string()> get_active_workspace;
  std::function<void()> on_project_dirty;
  std::function<void(const std::string& msg)> on_toast;
  std::function<void(const nlohmann::json& params)> on_ui_focus;
  std::function<std::optional<nlohmann::json>(const nlohmann::json& params,
                                              const std::shared_ptr<DeferredReply>& deferred)> on_capture_snapshot;
};

inline nlohmann::json build_copilot_session_json(tvb::workbench::SessionDAG& session,
                                                 const std::string& anchor_cell_id = "",
                                                 const std::string& suggest_query = "") {
  using json = nlohmann::json;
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

inline std::optional<nlohmann::json> dispatch_copilot_rpc(
    const SurfaceCopilotHooks& h,
    const std::string& method,
    const nlohmann::json& params,
    const std::shared_ptr<DeferredReply>& deferred) {
  using json = nlohmann::json;
  if (!h.session || !h.wb || !h.dao) {
    return json{{"ok", false}, {"error", "Workbench not initialized."}};
  }

  auto& session = *h.session;
  auto& wb = *h.wb;
  auto& dao = *h.dao;

  if (method == "copilot.ui_status" || method == "copilot.ping") {
    const int64_t running =
        static_cast<int64_t>(session.running_or_queued_count()) +
        (h.jobs && h.jobs->is_busy() ? 1 : 0);
    json queue_j = json::object();
    if (h.jobs) {
      const auto qs = h.jobs->queue_snapshot();
      queue_j = {
          {"has_active", qs.has_active},
          {"active_title", qs.active_title},
          {"active_status", qs.active_status},
          {"active_progress_01", qs.active_progress_01},
          {"queued_count", qs.queued.size()},
      };
    }
    return json{
        {"ok", true},
        {"result",
         {
             {"surface", h.surface},
             {"storage_root", h.storage_root},
             {"project_id", h.project_id},
             {"project_name", h.project_name},
             {"session_id", session.session_id()},
             {"session_title", session.title()},
             {"active_branch_id", session.active_branch_id()},
             {"focused_cell_id", h.get_focused_cell_id ? h.get_focused_cell_id() : ""},
             {"active_workspace", h.get_active_workspace ? h.get_active_workspace() : ""},
             {"stale_count", session.stale_count()},
             {"running_jobs", running},
             {"queue", std::move(queue_j)},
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
      if (!ql.empty() &&
          lower(t.id).find(ql) == std::string::npos &&
          lower(t.title).find(ql) == std::string::npos &&
          lower(t.description).find(ql) == std::string::npos) {
        continue;
      }
      out.push_back(tvb::workbench::to_json(t));
    }
    return json{{"ok", true}, {"result", std::move(out)}};
  }

  if (method == "copilot.list_workflows") {
    const std::string cat = params.value("category", std::string{});
    json out = json::array();
    for (const auto& w : wb.list_workflows(cat)) out.push_back(tvb::workbench::to_json(w));
    return json{{"ok", true}, {"result", std::move(out)}};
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
    return json{{"ok", true}, {"result", std::move(out)}};
  }

  if (method == "copilot.get_session") {
    return json{
        {"ok", true},
        {"result", build_copilot_session_json(
                       session,
                       params.value("anchor_cell_id", std::string{}),
                       params.value("suggest_query", std::string{}))},
    };
  }

  if (method == "copilot.list_sessions") {
    json out = json::array();
    for (const auto& s : dao.list_sessions(h.project_id)) {
      out.push_back({
          {"id", s.id},
          {"title", s.title},
          {"active_branch", s.active_branch},
          {"updated_at", s.updated_at},
      });
    }
    return json{{"ok", true}, {"result", std::move(out)}};
  }

  if (method == "copilot.new_session") {
    session.new_session(params.value("title", std::string("Untitled Session")));
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: new session " + session.title());
    return json{{"ok", true}, {"result", build_copilot_session_json(session)}};
  }

  if (method == "copilot.load_session") {
    const std::string id = params.value("session_id", std::string{});
    std::string lerr;
    const bool ok = id.empty() ? session.load_latest_from_dao(&lerr)
                               : session.load_from_dao(id, &lerr);
    if (!ok) return json{{"ok", false}, {"error", lerr.empty() ? "Session not found." : lerr}};
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: loaded session " + session.session_id());
    return json{{"ok", true}, {"result", build_copilot_session_json(session)}};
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
    for (const auto& r : dao.list_datatypes(h.project_id, type_filter)) {
      out.push_back({
          {"gid", r.gid},
          {"type", r.type},
          {"title", r.title},
          {"shape_summary", r.shape_summary},
          {"disk_size", r.disk_size},
          {"subject", r.subject},
      });
    }
    return json{{"ok", true}, {"result", std::move(out)}};
  }

  if (method == "copilot.inspect_datatype") {
    const std::string gid = params.value("gid", std::string{});
    for (const auto& r : dao.list_datatypes(h.project_id, "")) {
      if (r.gid == gid) {
        json edges = json::array();
        for (const auto& e : dao.get_provenance_edges(h.project_id)) {
          if (e.input_gid == gid || e.output_gid == gid) {
            edges.push_back({{"op", e.op_name}, {"in", e.input_gid}, {"out", e.output_gid}});
          }
        }
        return json{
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
    return json{{"ok", false}, {"error", "Datatype not found: " + gid}};
  }

  if (method == "copilot.add_cell") {
    const std::string tool_id = params.value("tool_id", std::string{});
    if (!wb.find_tool(tool_id)) {
      return json{{"ok", false}, {"error", "Unknown tool_id: " + tool_id}};
    }
    const json p = params.contains("params") && params["params"].is_object()
                       ? params["params"]
                       : json::object();
    const std::string after = params.value("after_cell_id", std::string{});
    const bool auto_run = params.value("auto_run", true);
    const std::string cid = session.add_cell(tool_id, p, after, auto_run);
    if (params.value("focus", true) && h.on_ui_focus) {
      h.on_ui_focus({{"focus_cell_id", cid}, {"workspace", "session"}});
    }
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: added " + tool_id + " (" + cid + ")");
    return json{{"ok", true}, {"result", {{"cell_id", cid}, {"session", build_copilot_session_json(session, cid)}}}};
  }

  if (method == "copilot.add_workflow") {
    const std::string wf_id = params.value("workflow_id", std::string{});
    if (!wb.find_workflow(wf_id)) {
      return json{{"ok", false}, {"error", "Unknown workflow_id: " + wf_id}};
    }
    const std::string after = params.value("after_cell_id", std::string{});
    const bool auto_run = params.value("auto_run", true);
    const auto cids = session.add_workflow(wf_id, after, auto_run);
    if (!cids.empty() && h.on_ui_focus) {
      h.on_ui_focus({{"focus_cell_id", cids.back()}, {"workspace", "session"}});
    }
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: added workflow " + wf_id);
    return json{{"ok", true}, {"result", {{"cell_ids", cids}, {"session", build_copilot_session_json(session)}}}};
  }

  if (method == "copilot.set_cell_params") {
    const std::string cid = params.value("cell_id", std::string{});
    if (!session.find_cell(cid)) return json{{"ok", false}, {"error", "Cell not found: " + cid}};
    const json patch = params.contains("params") && params["params"].is_object()
                           ? params["params"]
                           : json::object();
    session.set_cell_params(cid, patch);
    if (h.on_ui_focus) h.on_ui_focus({{"focus_cell_id", cid}});
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: updated " + cid);
    return json{{"ok", true}, {"result", build_copilot_session_json(session, cid)}};
  }

  if (method == "copilot.set_cell_binding") {
    const std::string cid = params.value("cell_id", std::string{});
    if (!session.find_cell(cid)) return json{{"ok", false}, {"error", "Cell not found: " + cid}};
    session.set_cell_binding(cid,
                             params.value("port_name", std::string{}),
                             params.value("target", std::string{}));
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    return json{{"ok", true}, {"result", build_copilot_session_json(session, cid)}};
  }

  if (method == "copilot.remove_cell") {
    const std::string cid = params.value("cell_id", std::string{});
    const bool ok = session.remove_cell(cid);
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    return ok ? json{{"ok", true}, {"result", build_copilot_session_json(session)}}
              : json{{"ok", false}, {"error", "Cell not found: " + cid}};
  }

  if (method == "copilot.run_cell") {
    const std::string cid = params.value("cell_id", std::string{});
    const bool cascade = params.value("cascade_downstream", true);
    if (!session.find_cell(cid)) return json{{"ok", false}, {"error", "Cell not found: " + cid}};
    // Launch asynchronously on live UIs so the render loop stays responsive.
    const bool ok = session.run_cell(cid, cascade, /*force_sync=*/false);
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: running " + cid);
    return json{{"ok", ok}, {"result", build_copilot_session_json(session, cid)}};
  }

  if (method == "copilot.run_stale") {
    const size_t n = session.run_stale_cells(/*force_sync=*/false);
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: running " + std::to_string(n) + " stale cell(s)");
    return json{{"ok", true}, {"result", {{"ran", n}, {"session", build_copilot_session_json(session)}}}};
  }

  if (method == "copilot.fork_branch") {
    const std::string bid = session.fork_branch(params.value("after_cell_id", std::string{}),
                                                params.value("name", std::string{}));
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    if (h.on_toast) h.on_toast("Copilot: forked branch " + bid);
    return json{{"ok", true}, {"result", {{"branch_id", bid}, {"session", build_copilot_session_json(session)}}}};
  }

  if (method == "copilot.switch_branch") {
    const bool ok = session.switch_branch(params.value("branch_id", std::string{}));
    session.save_to_dao(nullptr);
    if (h.on_project_dirty) h.on_project_dirty();
    return ok ? json{{"ok", true}, {"result", build_copilot_session_json(session)}}
              : json{{"ok", false}, {"error", "Branch not found."}};
  }

  if (method == "copilot.set_policy") {
    auto& pol = session.policy_mut();
    if (params.contains("enabled")) {
      if (!params["enabled"].is_boolean()) return json{{"ok", false}, {"error", "enabled must be a boolean"}};
      pol.enabled = params["enabled"].get<bool>();
    }
    if (params.contains("threshold_ms")) {
      if (!params["threshold_ms"].is_number()) return json{{"ok", false}, {"error", "threshold_ms must be a number"}};
      pol.threshold_ms = params["threshold_ms"].get<double>();
    }
    if (params.contains("always_rerun_all")) {
      if (!params["always_rerun_all"].is_boolean()) return json{{"ok", false}, {"error", "always_rerun_all must be a boolean"}};
      pol.always_rerun_all = params["always_rerun_all"].get<bool>();
    }
    session.save_to_dao(nullptr);
    return json{{"ok", true}, {"result", build_copilot_session_json(session)}};
  }

  if (method == "copilot.ui_focus") {
    if (h.on_ui_focus) h.on_ui_focus(params);
    return json{
        {"ok", true},
        {"result",
         {
             {"focused_cell_id", h.get_focused_cell_id ? h.get_focused_cell_id() : ""},
             {"active_workspace", h.get_active_workspace ? h.get_active_workspace() : ""},
         }},
    };
  }

  if (method == "copilot.ui_capture_snapshot") {
    if (h.on_capture_snapshot) {
      return h.on_capture_snapshot(params, deferred);
    }
    return json{{"ok", false}, {"error", "Snapshot capture not supported on this surface."}};
  }

  return json{{"ok", false}, {"error", "Unknown copilot method: " + method}};
}

}  // namespace copilot
}  // namespace tvb_gui
