// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio") — Reactive Session-Stream Workspace.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "session_workspace.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/model_catalog_data.hpp"
#include "../ui/theme.hpp"
#include "../viz/gl_viewport.hpp"
#include "../viz/plots_2d.hpp"

namespace tvb_gui {
namespace workspaces {

namespace {

using json = nlohmann::json;
namespace wb = tvb::workbench;

struct SessionUiLocalState {
  char composer_buf[256]{};
  int composer_sel = 0;
  bool composer_popup_open = false;

  bool show_export_modal = false;
  char export_path_buf[512]{};
  bool show_about_modal = false;

  float last_win_w = -1.0f;

  // Track last synced viz.brain params per cell so interactive GL camera orbit
  // isn't overwritten every frame, while slider/combo edits apply immediately.
  std::unordered_map<std::string, std::string> brain_param_sig;
};

SessionUiLocalState& ui_state() {
  static SessionUiLocalState st;
  return st;
}

std::string short_badge(const std::string& t) {
  if (t.find("Connectivity") != std::string::npos) return "CONN";
  if (t.find("Surface") != std::string::npos) return "SURF";
  if (t.find("RegionMapping") != std::string::npos) return "RMAP";
  if (t.find("Sensors") != std::string::npos) return "SENS";
  if (t.find("Projection") != std::string::npos) return "PROJ";
  if (t.find("TimeSeries") != std::string::npos) return "TS";
  if (t.find("Mosaic") != std::string::npos) return "MOSA";
  if (t.find("SimulationBank") != std::string::npos) return "BANK";
  if (t.find("AmortizedPosterior") != std::string::npos) return "POST";
  if (t.find("Calibration") != std::string::npos) return "CALB";
  if (t.find("PosteriorResult") != std::string::npos) return "RES";
  if (t.find("DataTypeGroup") != std::string::npos || t.find("PseSweep") != std::string::npos) {
    return "PSE";
  }
  if (t.find("Tracts") != std::string::npos) return "TRCT";
  if (t.find("StructuralMRI") != std::string::npos || t.find("Volume") != std::string::npos) {
    return "MRI";
  }
  return "ANLZ";
}

std::string short_param_label(const std::string& name) {
  if (name == "show_separatrices") return "sep";
  if (name == "continue_lc") return "lc";
  if (name == "split_hemispheres") return "split";
  if (name == "save_fitted_mosaic") return "save";
  if (name == "yaw_deg") return "yaw";
  if (name == "pitch_deg") return "pitch";
  if (name == "length_ms" || name == "sim_length_ms") return "len_ms";
  if (name == "burn_in_ms") return "burn";
  if (name == "n_regions") return "regs";
  if (name == "n_subjects") return "subjs";
  if (name == "n_samples") return "draws";
  if (name == "lesion_node") return "lesion";
  if (name == "coupling_scale") return "G";
  if (name == "target_kind") return "target";
  if (name == "connectivity_gid" || name == "conn_gid") return "conn";
  if (name == "surface_gid" || name == "surf_gid") return "surf";
  if (name == "timeseries_gid" || name == "ts_gid") return "ts";
  if (name == "mosaic_gid") return "mosaic";
  if (name == "target_ts_gid") return "obs_ts";
  if (name == "analysis_a_gid") return "A";
  if (name == "analysis_b_gid") return "B";
  if (name == "posterior_gid") return "post";
  if (name == "bank_gid") return "bank";
  return name;
}

std::string format_elapsed_ms(double ms) {
  char buf[32];
  if (ms < 1000.0) {
    std::snprintf(buf, sizeof(buf), "%.0fms", std::max(0.0, ms));
  } else {
    std::snprintf(buf, sizeof(buf), "%.2fs", ms / 1000.0);
  }
  return buf;
}

const ModelCatalogEntry* find_model_entry(const std::string& model_name) {
  for (const auto& entry : builtin_model_catalog()) {
    if (entry.name == model_name) return &entry;
  }
  return nullptr;
}

const ModelParamMeta* find_model_param_meta(const std::string& model_name,
                                            const std::string& param_name) {
  if (const auto* entry = find_model_entry(model_name)) {
    for (const auto& pm : entry->params) {
      if (pm.name == param_name) return &pm;
    }
  }
  return nullptr;
}

void ensure_valid_focus(app::AppContext& ctx) {
  const auto cells = ctx.session.active_branch_cells();
  if (cells.empty()) {
    ctx.focused_cell_id.clear();
    return;
  }
  for (const auto* c : cells) {
    if (c->id == ctx.focused_cell_id) return;
  }
  ctx.focused_cell_id = cells.back()->id;
}

std::string active_branch_name(const wb::SessionDAG& dag) {
  for (const auto& b : dag.branches()) {
    if (b.id == dag.active_branch_id()) return b.name;
  }
  return dag.active_branch_id();
}

std::string format_binding_target(const app::AppContext& ctx,
                                  const std::string& target,
                                  const std::string& datatype_filter = "") {
  if (target.empty()) return "auto";
  if (target.rfind("cell:", 0) == 0) {
    const std::string cid = target.substr(5);
    if (const auto* c = ctx.session.find_cell(cid)) {
      std::string type_hint;
      for (const auto& t : c->output_types) {
        if (datatype_filter.empty() || wb::datatype_matches_filter(t, datatype_filter)) {
          type_hint = short_badge(t);
          break;
        }
      }
      if (type_hint.empty() && !c->output_types.empty()) {
        type_hint = short_badge(c->output_types.front());
      }
      if (!type_hint.empty()) {
        return "#" + std::to_string(c->seq_num) + " " + type_hint;
      }
      return "#" + std::to_string(c->seq_num) + " " + c->tool_id;
    }
    return cid;
  }
  if (target.rfind("gid:", 0) == 0) {
    const std::string gid = target.substr(4);
    for (const auto& r : ctx.project_records) {
      if (r.gid == gid) {
        return "[" + short_badge(r.type) + "] " + r.title;
      }
    }
    return gid.size() > 8 ? gid.substr(0, 8) : gid;
  }
  return target;
}

std::string format_binding_option_full(const app::AppContext& ctx,
                                       const std::string& target,
                                       const std::string& datatype_filter) {
  if (target.empty()) return "(auto-resolve latest compatible)";
  if (target.rfind("cell:", 0) == 0) {
    const std::string cid = target.substr(5);
    if (const auto* c = ctx.session.find_cell(cid)) {
      return "#" + std::to_string(c->seq_num) + " " + c->tool_id + "  [" +
             format_binding_target(ctx, target, datatype_filter) + "]";
    }
  }
  if (target.rfind("gid:", 0) == 0) {
    const std::string gid = target.substr(4);
    for (const auto& r : ctx.project_records) {
      if (r.gid == gid) {
        return "[" + short_badge(r.type) + "] " + r.title +
               (r.shape_summary.empty() ? "" : (" (" + r.shape_summary + ")"));
      }
    }
  }
  return target;
}

void insert_suggested_item(app::AppContext& ctx, const wb::SuggestedItem& item) {
  if (item.is_workflow) {
    const auto ids = ctx.session.add_workflow(item.id, ctx.focused_cell_id, /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.back();
      ctx.scroll_to_cell_id = ids.back();
      ctx.refresh_project_state();
      ctx.toast("Expanded workflow " + item.id + " (" + std::to_string(ids.size()) + " cells)");
    }
  } else {
    const std::string cid =
        ctx.session.add_cell(item.id, json::object(), ctx.focused_cell_id, /*auto_run=*/true);
    if (!cid.empty()) {
      if (const auto* added = ctx.session.find_cell(cid)) {
        if (added->state == wb::CellState::Pending) {
          ctx.session.run_cell(cid, /*cascade_downstream=*/false, /*force_sync=*/false);
        }
      }
      ctx.focused_cell_id = cid;
      ctx.scroll_to_cell_id = cid;
      ctx.refresh_project_state();
      ctx.toast("Added " + cid + ": " + item.id);
    }
  }
}

void launch_starter_card(app::AppContext& ctx, int idx) {
  if (idx == 0) {
    const auto ids = ctx.session.add_workflow("workflow.mpr_bifurcation_map", "", /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.front();
      ctx.scroll_to_cell_id = ids.front();
    }
    ctx.toast("Launched MPR Bifurcation Map (3 reactive cells)");
  } else if (idx == 1) {
    const std::string c1 = ctx.session.add_cell("data.create_synthetic_kit", json::object(), "", true);
    const std::string c2 = ctx.session.add_cell("viz.brain", json::object(), c1, true);
    ctx.focused_cell_id = c2.empty() ? c1 : c2;
    ctx.scroll_to_cell_id = ctx.focused_cell_id;
    ctx.toast("Created Synthetic Brain Kit + Live 3D Brain");
  } else if (idx == 2) {
    bool has_mosaic = false;
    for (const auto& r : ctx.project_records) {
      if (wb::datatype_matches_filter(r.type, "MosaicConfig")) {
        has_mosaic = true;
        break;
      }
    }
    std::string prev;
    if (!has_mosaic) {
      prev = ctx.session.add_cell("data.create_synthetic_kit", json::object(), "", true);
    }
    const auto ids = ctx.session.add_workflow("workflow.simulate_and_analyze", prev, /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.front();
      ctx.scroll_to_cell_id = ids.front();
    } else if (!prev.empty()) {
      ctx.focused_cell_id = prev;
      ctx.scroll_to_cell_id = prev;
    }
    ctx.toast("Expanded Simulate & Analyze pipeline — run queued steps or click Run Stale");
  }
  ctx.refresh_project_state();
}

void fork_after_cell(app::AppContext& ctx, const std::string& after_id) {
  const std::string bid = ctx.session.fork_branch(after_id);
  ensure_valid_focus(ctx);
  ctx.toast("Forked branch '" + active_branch_name(ctx.session) + "'" +
            (after_id.empty() ? "" : (" after " + after_id)));
}

void accept_binding_drag_drop(app::AppContext& ctx,
                              const std::string& cell_id,
                              const std::string& port_name,
                              const std::string& datatype_filter) {
  if (!ImGui::BeginDragDropTarget()) return;
  if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload("TVB_GID")) {
    const std::string dropped(static_cast<const char*>(payload->Data));
    auto rec = ctx.dao ? ctx.dao->find_record(dropped) : std::nullopt;
    if (rec && wb::datatype_matches_filter(rec->type, datatype_filter)) {
      ctx.session.set_cell_binding(cell_id, port_name, "gid:" + dropped);
      ctx.refresh_project_state();
      ctx.toast("Bound " + port_name + " <- [" + short_badge(rec->type) + "] " + rec->title);
    } else {
      ctx.toast("Incompatible datatype for port '" + port_name + "' (expects " +
                (datatype_filter.empty() ? "any" : datatype_filter) + ")");
    }
  }
  ImGui::EndDragDropTarget();
}

// ---------------------------------------------------------------------------
// 1. Top Menu Bar
// ---------------------------------------------------------------------------

void render_menu_bar(app::AppContext& ctx, const SessionWorkspaceCallbacks& cbs) {
  auto& st = ui_state();
  if (!ImGui::BeginMainMenuBar()) return;

  if (ImGui::BeginMenu("File")) {
    if (ImGui::MenuItem("New Session")) {
      ctx.session.save_to_dao();
      ctx.session.new_session("TVB Desktop Session");
      ctx.focused_cell_id.clear();
      ctx.refresh_project_state();
      ctx.toast("Started new session #" + ctx.session.session_id());
    }
    if (ImGui::MenuItem("Resume Session...")) {
      ctx.refresh_project_state();
      ctx.show_sessions_popup = true;
    }
    if (ImGui::MenuItem("Export JSON...")) {
      std::filesystem::path def_path =
          ctx.dao ? (std::filesystem::path(ctx.dao->storage_root()) /
                     ("session_" + ctx.session.session_id() + ".json"))
                  : std::filesystem::path("session_" + ctx.session.session_id() + ".json");
      std::snprintf(st.export_path_buf, sizeof(st.export_path_buf), "%s", def_path.string().c_str());
      st.show_export_modal = true;
    }
    ImGui::Separator();
    if (ImGui::BeginMenu("Project")) {
      std::optional<dao::ProjectRecord> pending_proj;
      for (const auto& p : ctx.projects) {
        const bool is_cur = (p.id == ctx.active_project.id);
        if (ImGui::MenuItem(p.name.c_str(), nullptr, is_cur) && !is_cur) {
          pending_proj = p;
        }
      }
      ImGui::Separator();
      if (ImGui::MenuItem("Scan & Sync Folder (.h5)") && ctx.dao) {
        const int n = ctx.dao->scan_and_sync_project_folder(ctx.active_project.id);
        ctx.refresh_project_state();
        ctx.toast("Synced " + std::to_string(n) + " H5 file(s).");
      }
      if (ImGui::MenuItem("Download TVB Starter Pack") && ctx.dao) {
        ctx.jobs.launch_download_starter_pack(*ctx.dao, ctx.active_project.id);
      }
      ImGui::EndMenu();
      if (pending_proj) {
        ctx.switch_project(*pending_proj);
      }
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Quit", "Cmd/Ctrl+Q")) {
      if (cbs.on_request_quit) cbs.on_request_quit();
    }
    ImGui::EndMenu();
  }

  if (ImGui::BeginMenu("Session")) {
    if (ImGui::MenuItem("Add Tool / Workflow", "Cmd/Ctrl+K")) {
      ctx.focus_composer_requested = true;
    }
    if (ImGui::MenuItem("Fork Branch")) {
      fork_after_cell(ctx, ctx.focused_cell_id);
    }
    const bool has_focus = !ctx.focused_cell_id.empty();
    if (ImGui::MenuItem("Run Focused Cell", "Cmd/Ctrl+Enter", false, has_focus)) {
      ctx.session.run_cell(ctx.focused_cell_id, /*cascade_downstream=*/true, /*force_sync=*/false);
      ctx.refresh_project_state();
    }
    const size_t n_stale = ctx.session.stale_count();
    const std::string stale_lbl =
        "Run All Stale (" + std::to_string(n_stale) + ")";
    if (ImGui::MenuItem(stale_lbl.c_str(), "Cmd/Ctrl+Shift+Enter", false, n_stale > 0)) {
      ctx.session.run_stale_cells(false);
      ctx.refresh_project_state();
    }
    ImGui::Separator();
    if (ImGui::MenuItem("Save Session Now")) {
      std::string serr;
      if (ctx.session.save_to_dao(&serr)) {
        ctx.refresh_project_state();
        ctx.toast("Saved session #" + ctx.session.session_id());
      } else {
        ctx.toast("Save failed: " + serr);
      }
    }
    ImGui::EndMenu();
  }

  if (ImGui::BeginMenu("View")) {
    ImGui::MenuItem("Left Sidebar", "Cmd/Ctrl+B", &ctx.show_left_sidebar);
    ImGui::MenuItem("Right Inspector", "Cmd/Ctrl+Shift+B", &ctx.show_right_sidebar);
    ImGui::Separator();
    ImGui::MenuItem("Work Queue & ETA", "F9", &ctx.show_queue_panel);
    ImGui::MenuItem("System Telemetry", "F7", &ctx.show_telemetry_panel);
    bool crt = ui::crt_overlay_enabled();
    if (ImGui::MenuItem("CRT Scanlines & Bezel", "Cmd/Ctrl+Shift+T", &crt)) {
      ui::set_crt_overlay_enabled(crt);
    }
    ImGui::Separator();
    if (ImGui::BeginMenu("Theme")) {
      const auto cur = ui::active_theme();
      if (ImGui::MenuItem("Phosphor CRT", nullptr, cur == ui::ThemePreset::PhosphorCrt)) {
        ui::apply_theme(ui::ThemePreset::PhosphorCrt);
      }
      if (ImGui::MenuItem("Amber Terminal", nullptr, cur == ui::ThemePreset::AmberTerminal)) {
        ui::apply_theme(ui::ThemePreset::AmberTerminal);
      }
      if (ImGui::MenuItem("Synthwave", nullptr, cur == ui::ThemePreset::Synthwave)) {
        ui::apply_theme(ui::ThemePreset::Synthwave);
      }
      if (ImGui::MenuItem("Borland TUI", nullptr, cur == ui::ThemePreset::BorlandTui)) {
        ui::apply_theme(ui::ThemePreset::BorlandTui);
      }
      ImGui::EndMenu();
    }
    ImGui::EndMenu();
  }

  if (ImGui::BeginMenu("Help")) {
    if (ImGui::MenuItem("Keyboard Shortcuts", "?")) {
      if (cbs.on_toggle_help) cbs.on_toggle_help();
    }
    if (ImGui::MenuItem("About TVB-Studio")) {
      st.show_about_modal = true;
    }
    ImGui::EndMenu();
  }

  // Right side of menu bar: subtle project name & FPS readout
  const auto& pal = ui::active_palette();
  char rinfo[96];
  std::snprintf(rinfo, sizeof(rinfo), "Project: %s  |  %.0f FPS",
                ctx.active_project.name.c_str(), ImGui::GetIO().Framerate);
  const float rw = ImGui::CalcTextSize(rinfo).x + 14.0f;
  const float avail = ImGui::GetWindowWidth();
  if (avail > rw + 260.0f) {
    ImGui::SetCursorPosX(avail - rw);
    ImGui::TextColored(pal.text_dim, "%s", rinfo);
  }

  ImGui::EndMainMenuBar();
}

// ---------------------------------------------------------------------------
// 2. Session Toolbar (directly below Menu Bar)
// ---------------------------------------------------------------------------

void render_session_toolbar(app::AppContext& ctx, float top_y, float toolbar_h) {
  const auto& pal = ui::active_palette();
  ImGuiViewport* vp = ImGui::GetMainViewport();

  ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, top_y));
  ImGui::SetNextWindowSize(ImVec2(vp->Size.x, toolbar_h));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0f, 4.0f));

  if (ImGui::Begin("##session_toolbar", nullptr,
                   ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                       ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar |
                       ImGuiWindowFlags_NoScrollWithMouse)) {
    // 1. Session short-hash pill -> opens Saved Sessions switcher
    {
      const std::string sid_lbl = "#" + ctx.session.session_id();
      ImGui::PushStyleColor(ImGuiCol_Button,
                            ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.20f));
      ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      if (ImGui::Button(sid_lbl.c_str())) {
        ctx.refresh_project_state();
        ctx.show_sessions_popup = true;
      }
      ImGui::PopStyleColor(2);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Session #%s (%s) — click to switch or resume saved sessions",
                          ctx.session.session_id().c_str(), ctx.session.title().c_str());
      }
    }

    ImGui::SameLine();

    // 2. Branch selector dropdown + "+ Fork"
    {
      const std::string br_label = "\xE2\x91\x82 " + active_branch_name(ctx.session);
      ImGui::SetNextItemWidth(128.0f);
      if (ImGui::BeginCombo("##branch_combo", br_label.c_str())) {
        for (const auto& b : ctx.session.branches()) {
          const bool sel = (b.id == ctx.session.active_branch_id());
          const std::string item = "\xE2\x91\x82 " + b.name + "##" + b.id;
          if (ImGui::Selectable(item.c_str(), sel) && !sel) {
            ctx.session.switch_branch(b.id);
            ensure_valid_focus(ctx);
            ctx.toast("Switched branch: " + b.name);
          }
        }
        ImGui::EndCombo();
      }
      ImGui::SameLine();
      if (ImGui::Button("+ Fork")) {
        fork_after_cell(ctx, ctx.focused_cell_id);
      }
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Fork a new branch after the focused cell");
      }
    }

    ImGui::SameLine();

    // 3. Auto-Rerun Threshold selector (<0.5s, <1.0s, <2.0s, <5.0s, OFF)
    {
      auto& pol = ctx.session.policy_mut();
      const char* thresh_lbl = "Auto <1.0s";
      if (!pol.enabled) thresh_lbl = "Auto OFF";
      else if (std::fabs(pol.threshold_ms - 500.0) < 1.0) thresh_lbl = "Auto <0.5s";
      else if (std::fabs(pol.threshold_ms - 1000.0) < 1.0) thresh_lbl = "Auto <1.0s";
      else if (std::fabs(pol.threshold_ms - 2000.0) < 1.0) thresh_lbl = "Auto <2.0s";
      else if (std::fabs(pol.threshold_ms - 5000.0) < 1.0) thresh_lbl = "Auto <5.0s";

      ImGui::SetNextItemWidth(104.0f);
      if (ImGui::BeginCombo("##auto_thresh", thresh_lbl)) {
        struct Opt { const char* label; bool enabled; double ms; };
        const Opt opts[5] = {
            {"<0.5s", true, 500.0},
            {"<1.0s (default)", true, 1000.0},
            {"<2.0s", true, 2000.0},
            {"<5.0s", true, 5000.0},
            {"OFF (manual)", false, 1000.0},
        };
        for (const auto& o : opts) {
          const bool sel = (!o.enabled && !pol.enabled) ||
                           (o.enabled && pol.enabled && std::fabs(pol.threshold_ms - o.ms) < 1.0);
          if (ImGui::Selectable(o.label, sel)) {
            pol.enabled = o.enabled;
            pol.threshold_ms = o.ms;
            if (!o.enabled) pol.always_rerun_all = false;
            ctx.session.save_to_dao();
            ctx.toast(o.enabled ? ("Auto-rerun threshold: " + std::string(o.label))
                                : "Auto-rerun disabled (manual run)");
          }
        }
        ImGui::EndCombo();
      }
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Cells whose last run was faster than this threshold re-run reactively on edit");
      }
    }

    ImGui::SameLine();

    // 4. Visually prominent ALWAYS RERUN toggle button
    {
      auto& pol = ctx.session.policy_mut();
      const bool on = pol.always_rerun_all;
      if (on) {
        ImGui::PushStyleColor(ImGuiCol_Button, pal.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              ImVec4(std::min(1.0f, pal.accent.x * 1.12f),
                                     std::min(1.0f, pal.accent.y * 1.12f),
                                     std::min(1.0f, pal.accent.z * 1.12f), 1.0f));
        ImGui::PushStyleColor(ImGuiCol_Text, pal.bg_dark);
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      } else {
        ImGui::PushStyleColor(ImGuiCol_Button,
                              ImVec4(pal.bg_child.x, pal.bg_child.y, pal.bg_child.z, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
        ImGui::PushStyleColor(ImGuiCol_Text, pal.text);
        ImGui::PushStyleColor(ImGuiCol_Border, pal.border);
      }
      if (ImGui::Button(on ? "ALWAYS RERUN: ON" : "ALWAYS RERUN")) {
        pol.always_rerun_all = !pol.always_rerun_all;
        if (pol.always_rerun_all) pol.enabled = true;
        ctx.session.save_to_dao();
        ctx.toast(pol.always_rerun_all
                      ? "ALWAYS RERUN: ON — all downstream cells auto-rerun"
                      : "ALWAYS RERUN: OFF — threshold policy active");
      }
      ImGui::PopStyleColor(4);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Force automatic downstream re-execution regardless of latency threshold");
      }
    }

    // 5. Amber Run Stale (N) button whenever stale_count() > 0
    const size_t n_stale = ctx.session.stale_count();
    if (n_stale > 0) {
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button,
                            ImVec4(pal.warn.x, pal.warn.y, pal.warn.z, 0.88f));
      ImGui::PushStyleColor(ImGuiCol_ButtonHovered, pal.warn);
      ImGui::PushStyleColor(ImGuiCol_Text, pal.bg_dark);
      const std::string lbl = "\xE2\x96\xB6 Run Stale (" + std::to_string(n_stale) + ")";
      if (ImGui::Button(lbl.c_str())) {
        const size_t ran = ctx.session.run_stale_cells(false);
        ctx.refresh_project_state();
        ctx.toast("Running " + std::to_string(ran) + " stale cell(s)");
      }
      ImGui::PopStyleColor(3);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Execute all stale cells in dependency order (Cmd/Ctrl+Shift+Enter)");
      }
    }

    // 6. Right-aligned Live Queue Status & ETA Pill + Sidebar toggles
    {
      const auto qsnap = ctx.jobs.queue_snapshot();
      const size_t n_pend = std::max(
          (qsnap.has_active ? 1u : 0u) + qsnap.queued.size(),
          ctx.session.running_or_queued_count());

      std::string q_lbl;
      if (n_pend > 0) {
        q_lbl = "Q:" + std::to_string(n_pend);
        if (qsnap.has_active) {
          q_lbl += " " + std::to_string(static_cast<int>(std::llround(qsnap.active_progress_01 * 100.0))) + "%";
        }
        if (qsnap.total_eta_s >= 0.0) {
          q_lbl += " ~" + app::format_duration_short(qsnap.total_eta_s);
          if (qsnap.total_eta_partial) q_lbl += "+";
        }
      } else {
        q_lbl = "\xE2\x97\x8F IDLE";
      }

      const float right_w = ImGui::CalcTextSize(q_lbl.c_str()).x + 92.0f;
      const float target_x = ImGui::GetWindowWidth() - right_w - 8.0f;
      if (target_x > ImGui::GetCursorPosX() + 8.0f) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(target_x);
      } else {
        ImGui::SameLine();
      }

      const ImVec4 qcol = (n_pend > 0) ? pal.secondary : pal.accent;
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(qcol.x, qcol.y, qcol.z, n_pend > 0 ? 0.30f : 0.14f));
      ImGui::PushStyleColor(ImGuiCol_Border, qcol);
      if (ImGui::Button(q_lbl.c_str())) {
        ctx.show_queue_panel = !ctx.show_queue_panel;
      }
      ImGui::PopStyleColor(2);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Open Work Queue & ETA panel (F9 / Cmd+J)");
      }

      ImGui::SameLine();
      if (ctx.show_left_sidebar) {
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      }
      if (ImGui::Button("L##tog_l")) ctx.show_left_sidebar = !ctx.show_left_sidebar;
      if (ctx.show_left_sidebar) ImGui::PopStyleColor();
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle Left Sidebar (Cmd/Ctrl+B)");

      ImGui::SameLine();
      if (ctx.show_right_sidebar) {
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      }
      if (ImGui::Button("R##tog_r")) ctx.show_right_sidebar = !ctx.show_right_sidebar;
      if (ctx.show_right_sidebar) ImGui::PopStyleColor();
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle Right Inspector (Cmd/Ctrl+Shift+B)");
    }
  }
  ImGui::End();
  ImGui::PopStyleVar(2);
}

// ---------------------------------------------------------------------------
// 3. Left Collapsible Sidebar
// ---------------------------------------------------------------------------

void render_left_sidebar(app::AppContext& ctx, float width, float height) {
  const auto& pal = ui::active_palette();
  ImGui::BeginChild("##left_sidebar", ImVec2(width, height), ImGuiChildFlags_Borders,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

  const float sticky_h = 212.0f;
  const float top_h = std::max(80.0f, ImGui::GetContentRegionAvail().y - sticky_h);

  // Top scrollable zone: Branches, Session Outline, Project Data
  ImGui::BeginChild("##left_scroll", ImVec2(-1.0f, top_h), ImGuiChildFlags_None);

  // A. BRANCHES
  ImGui::TextColored(pal.secondary, "BRANCHES");
  ImGui::SameLine(std::max(100.0f, ImGui::GetContentRegionAvail().x - 36.0f));
  if (ImGui::SmallButton("+Fork##lfork")) {
    fork_after_cell(ctx, ctx.focused_cell_id);
  }
  for (const auto& b : ctx.session.branches()) {
    const bool act = (b.id == ctx.session.active_branch_id());
    const std::string lbl = (act ? "\xE2\x96\xB8 \xE2\x91\x82 " : "  \xE2\x91\x82 ") + b.name + "##br_" + b.id;
    if (act) ImGui::PushStyleColor(ImGuiCol_Text, pal.accent);
    if (ImGui::Selectable(lbl.c_str(), act) && !act) {
      ctx.session.switch_branch(b.id);
      ensure_valid_focus(ctx);
      ctx.toast("Switched branch: " + b.name);
    }
    if (act) ImGui::PopStyleColor();
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  // B. SESSION OUTLINE (N)
  const auto cells = ctx.session.active_branch_cells();
  ImGui::TextColored(pal.secondary, "SESSION OUTLINE (%zu)", cells.size());
  if (cells.empty()) {
    ImGui::TextDisabled("  (empty stream)");
  } else {
    for (const auto* c : cells) {
      const bool foc = (c->id == ctx.focused_cell_id);
      const char* dot = "\xE2\x97\x8B";
      ImVec4 dcol = pal.text_dim;
      switch (c->state) {
        case wb::CellState::Clean: dot = "\xE2\x97\x8F"; dcol = pal.accent; break;
        case wb::CellState::Stale: dot = "\xE2\x97\x8C"; dcol = pal.warn; break;
        case wb::CellState::Queued:
        case wb::CellState::Running: dot = "\xE2\x96\xB6"; dcol = pal.secondary; break;
        case wb::CellState::Error: dot = "\xE2\x9C\x96"; dcol = pal.danger; break;
        case wb::CellState::Pending:
        default: break;
      }
      ImGui::TextColored(dcol, "%s", dot);
      ImGui::SameLine();
      const std::string lbl = "#" + std::to_string(c->seq_num) + " " + c->tool_id + "##out_" + c->id;
      if (ImGui::Selectable(lbl.c_str(), foc)) {
        ctx.focused_cell_id = c->id;
        ctx.scroll_to_cell_id = c->id;
      }
    }
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  // C. PROJECT DATA (N) with DragDrop "TVB_GID"
  ImGui::TextColored(pal.secondary, "PROJECT DATA (%zu)", ctx.project_records.size());
  ImGui::SameLine(std::max(130.0f, ImGui::GetContentRegionAvail().x - 36.0f));
  if (ImGui::SmallButton("Sync") && ctx.dao) {
    ctx.dao->scan_and_sync_project_folder(ctx.active_project.id);
    ctx.refresh_project_state();
  }
  if (ctx.project_records.empty()) {
    ImGui::TextDisabled("  (no datatypes yet)");
  } else {
    for (size_t i = ctx.project_records.size(); i > 0; --i) {
      const auto& r = ctx.project_records[i - 1];
      const std::string bdg = short_badge(r.type);
      const bool sel = (r.gid == ctx.selected_gid);
      const std::string row_lbl = "[" + bdg + "] " + r.title + "##dt_" + r.gid;
      if (ImGui::Selectable(row_lbl.c_str(), sel)) {
        ctx.select_and_load_gid(r.gid);
      }
      if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_None)) {
        ImGui::SetDragDropPayload("TVB_GID", r.gid.c_str(), r.gid.size() + 1);
        ImGui::TextColored(pal.accent, "DRAG: [%s] %s", bdg.c_str(), r.title.c_str());
        ImGui::EndDragDropSource();
      }
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("[%s] %s\n%s\nDrag onto a cell input chip to bind",
                          r.type.c_str(), r.title.c_str(), r.shape_summary.c_str());
      }
    }
  }

  ImGui::EndChild();

  // Sticky Bottom Panel 1: WORK QUEUE
  ImGui::Separator();
  {
    const auto q = ctx.jobs.queue_snapshot();
    ImGui::TextColored(pal.secondary, "WORK QUEUE");
    ImGui::SameLine(std::max(100.0f, ImGui::GetContentRegionAvail().x - 74.0f));
    if (ImGui::SmallButton("Open Queue")) {
      ctx.show_queue_panel = !ctx.show_queue_panel;
    }
    if (q.has_active) {
      ImGui::TextColored(pal.accent, "%s", q.active_title.c_str());
      char pct[24];
      std::snprintf(pct, sizeof(pct), "%d%%",
                    static_cast<int>(std::llround(q.active_progress_01 * 100.0)));
      ui::draw_stepped_progress_bar(q.active_progress_01, ImVec2(-1.0f, 15.0f), pct);
    } else {
      ImGui::TextDisabled("Status: IDLE");
    }
    std::string qmeta = "Queued: " + std::to_string(q.queued.size()) +
                        "  Done: " + std::to_string(q.session_completed_count);
    if (q.total_eta_s >= 0.0) {
      qmeta += "  ~" + app::format_duration_short(q.total_eta_s);
    }
    ImGui::TextColored(pal.text_dim, "%s", qmeta.c_str());
  }

  // Sticky Bottom Panel 2: RESOURCE MONITOR + ImPlot CPU sparkline
  ImGui::Separator();
  {
    const auto& s = ctx.resource_monitor.snapshot();
    ImGui::TextColored(pal.secondary, "RESOURCE MONITOR");
    ImGui::SameLine(std::max(120.0f, ImGui::GetContentRegionAvail().x - 36.0f));
    if (ImGui::SmallButton("Sys")) {
      ctx.show_telemetry_panel = !ctx.show_telemetry_panel;
    }
    ImGui::TextColored(pal.accent, "CPU %4.1f%% (%dc)  RAM %s",
                       s.sys_cpu_pct, s.logical_cores,
                       core::format_bytes(s.proc_rss_bytes).c_str());
    ImGui::TextColored(pal.text_dim, "Disk: %s (Free %s)",
                       core::format_bytes(s.total_tvb_disk_bytes).c_str(),
                       core::format_bytes(s.volume_free_bytes).c_str());

    const auto& cpu_h = ctx.resource_monitor.sys_cpu_history();
    const auto& pcpu_h = ctx.resource_monitor.proc_cpu_history();
    const float spark_h = std::max(38.0f, ImGui::GetContentRegionAvail().y - 2.0f);
    if (ImPlot::BeginPlot("##left_cpu_spark", ImVec2(-1.0f, spark_h),
                          ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs)) {
      ImPlot::SetupAxes(nullptr, nullptr,
                        ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit,
                        ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_Lock);
      ImPlot::SetupAxisLimits(ImAxis_Y1, 0.0, 100.0, ImPlotCond_Always);
      if (!cpu_h.empty()) {
        ImPlot::PlotLine("Host", cpu_h.data(), static_cast<int>(cpu_h.size()), 1.0, 0.0,
                         ImPlotSpec(ImPlotProp_LineColor, pal.secondary,
                                    ImPlotProp_FillColor, pal.secondary,
                                    ImPlotProp_FillAlpha, 0.18f,
                                    ImPlotProp_Flags, ImPlotLineFlags_Shaded));
      }
      if (!pcpu_h.empty()) {
        ImPlot::PlotLine("Proc", pcpu_h.data(), static_cast<int>(pcpu_h.size()), 1.0, 0.0,
                         ImPlotSpec(ImPlotProp_LineColor, pal.accent, ImPlotProp_LineWeight, 1.5f));
      }
      ImPlot::EndPlot();
    }
  }

  ImGui::EndChild();
}

// ---------------------------------------------------------------------------
// 4. Cell Visualization Helpers (3D OpenGL Brain + ImPlot 2D Scenes)
// ---------------------------------------------------------------------------

void render_viz_brain_in_cell(app::AppContext& ctx, const wb::SessionCell& cell) {
  auto get_str = [&](const char* k) -> std::string {
    if (cell.payload.is_object() && cell.payload.contains(k) && cell.payload[k].is_string()) {
      return cell.payload[k].get<std::string>();
    }
    return {};
  };

  const std::string conn_gid = get_str("conn_gid");
  const std::string surf_gid = get_str("surf_gid");
  const std::string rm_gid = get_str("rm_gid");
  const std::string sensors_gid = get_str("sensors_gid");
  const std::string tracts_gid = get_str("tracts_gid");
  const std::string ts_gid = get_str("ts_gid");

  if (ctx.dao) {
    if (!conn_gid.empty() && (!ctx.active_conn || ctx.active_conn->gid.str() != conn_gid)) {
      if (auto dt = ctx.dao->load_connectivity(conn_gid)) ctx.active_conn = std::move(*dt);
    }
    if (!surf_gid.empty() && (!ctx.active_surf || ctx.active_surf->gid.str() != surf_gid)) {
      if (auto dt = ctx.dao->load_surface(surf_gid)) ctx.active_surf = std::move(*dt);
    }
    if (!rm_gid.empty() && (!ctx.active_rm || ctx.active_rm->gid.str() != rm_gid)) {
      if (auto dt = ctx.dao->load_region_mapping(rm_gid)) ctx.active_rm = std::move(*dt);
    }
    if (!sensors_gid.empty() && (!ctx.active_sensors || ctx.active_sensors->gid.str() != sensors_gid)) {
      if (auto dt = ctx.dao->load_sensors(sensors_gid)) ctx.active_sensors = std::move(*dt);
    }
    if (!tracts_gid.empty() && (!ctx.active_tracts || ctx.active_tracts->gid.str() != tracts_gid)) {
      if (auto dt = ctx.dao->load_tracts(tracts_gid)) ctx.active_tracts = std::move(*dt);
    }
    if (!ts_gid.empty() && (!ctx.active_ts || ctx.active_ts->gid.str() != ts_gid)) {
      if (auto dt = ctx.dao->load_timeseries(ts_gid)) ctx.active_ts = std::move(*dt);
    }
  }

  viz::BrainSceneInput bsc;
  if (!conn_gid.empty() && ctx.active_conn && ctx.active_conn->gid.str() == conn_gid) {
    bsc.connectivity = &(*ctx.active_conn);
  } else if (conn_gid.empty() && ctx.active_conn) {
    bsc.connectivity = &(*ctx.active_conn);
  }
  if (!surf_gid.empty() && ctx.active_surf && ctx.active_surf->gid.str() == surf_gid) {
    bsc.surface = &(*ctx.active_surf);
  } else if (surf_gid.empty() && ctx.active_surf) {
    bsc.surface = &(*ctx.active_surf);
  }
  if (!rm_gid.empty() && ctx.active_rm && ctx.active_rm->gid.str() == rm_gid) {
    bsc.region_mapping = &(*ctx.active_rm);
  } else if (rm_gid.empty() && ctx.active_rm) {
    bsc.region_mapping = &(*ctx.active_rm);
  }
  if (!sensors_gid.empty() && ctx.active_sensors && ctx.active_sensors->gid.str() == sensors_gid) {
    bsc.sensors = &(*ctx.active_sensors);
  } else if (sensors_gid.empty() && ctx.active_sensors) {
    bsc.sensors = &(*ctx.active_sensors);
  }
  if (!tracts_gid.empty() && ctx.active_tracts && ctx.active_tracts->gid.str() == tracts_gid) {
    bsc.tracts = &(*ctx.active_tracts);
  } else if (tracts_gid.empty() && ctx.active_tracts) {
    bsc.tracts = &(*ctx.active_tracts);
  }
  if (!ts_gid.empty() && ctx.active_ts && ctx.active_ts->gid.str() == ts_gid) {
    bsc.timeseries = &(*ctx.active_ts);
  } else if (ts_gid.empty() && ctx.active_ts) {
    bsc.timeseries = &(*ctx.active_ts);
  }

  if (!bsc.connectivity && !bsc.surface && !bsc.sensors && !bsc.tracts) {
    ImGui::TextDisabled("No brain assets bound yet — add data.create_synthetic_kit and run this cell.");
    return;
  }

  // Sync mode/yaw/pitch/split from cell.params whenever those params change
  const std::string mode_s =
      cell.params.is_object() ? cell.params.value("mode", std::string("surface")) : "surface";
  const float yaw = static_cast<float>(
      cell.params.is_object() ? cell.params.value("yaw_deg", -40.0) : -40.0);
  const float pitch = static_cast<float>(
      cell.params.is_object() ? cell.params.value("pitch_deg", 22.0) : 22.0);
  const bool split =
      cell.params.is_object() ? cell.params.value("split_hemispheres", false) : false;

  char sig[128];
  std::snprintf(sig, sizeof(sig), "%s|%.2f|%.2f|%d", mode_s.c_str(), yaw, pitch, split ? 1 : 0);
  auto& st = ui_state();
  if (st.brain_param_sig[cell.id] != sig) {
    if (mode_s == "connectome") ctx.gl_viewport.mode = viz::BrainVizMode::Connectome3D;
    else if (mode_s == "sensors") ctx.gl_viewport.mode = viz::BrainVizMode::Sensors3D;
    else if (mode_s == "tracts") ctx.gl_viewport.mode = viz::BrainVizMode::Tracts3D;
    else ctx.gl_viewport.mode = viz::BrainVizMode::SurfaceActivity;
    ctx.gl_viewport.yaw_deg = yaw;
    ctx.gl_viewport.pitch_deg = pitch;
    ctx.gl_viewport.split_hemispheres = split;
    st.brain_param_sig[cell.id] = sig;
  }

  // Render interactive 3D OpenGL Brain Viewport (~340px height)
  const std::string vp_id = "gl_brain_" + cell.id;
  ctx.gl_viewport.render(vp_id.c_str(), bsc, ImVec2(-1.0f, 340.0f));

  // Optional compact animation scrubber when TimeSeries is bound
  if (bsc.timeseries && bsc.timeseries->shape[0] > 1) {
    if (ImGui::SmallButton(ctx.gl_viewport.playing ? "Pause" : "Play")) {
      ctx.gl_viewport.playing = !ctx.gl_viewport.playing;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(200.0f);
    ImGui::SliderInt("Time##ts_scrub", &ctx.gl_viewport.scrub_time_idx, 0,
                     static_cast<int>(bsc.timeseries->shape[0] - 1));
  }
}

// ---------------------------------------------------------------------------
// 5. Center Cell Stream Card
// ---------------------------------------------------------------------------

void render_cell_card(app::AppContext& ctx, const wb::SessionCell& cell, bool is_focused,
                      std::string* out_delete_id) {
  const auto& pal = ui::active_palette();
  const wb::ToolSpec* spec = ctx.workbench.find_tool(cell.tool_id);

  if (ctx.scroll_to_cell_id == cell.id) {
    ImGui::SetScrollHereY(0.15f);
    ctx.scroll_to_cell_id.clear();
  }

  ImGui::PushID(cell.id.c_str());
  ImGui::PushStyleColor(ImGuiCol_Border, is_focused ? pal.accent : pal.border);
  ImGui::PushStyleColor(ImGuiCol_ChildBg,
                        is_focused ? pal.bg_panel : pal.bg_child);
  ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, is_focused ? 2.0f : 1.0f);

  const std::string card_id = "##cell_card_" + cell.id;
  if (ImGui::BeginChild(card_id.c_str(), ImVec2(-1.0f, 0.0f),
                        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
                        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
        ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
      ctx.focused_cell_id = cell.id;
    }

    // 1. Header row: #seq tool_id, status badge, Run / Fork / Fold / Delete
    {
      ImGui::TextColored(is_focused ? pal.accent : pal.text, "#%d %s",
                         cell.seq_num, cell.tool_id.c_str());
      ImGui::SameLine(0.0f, 10.0f);

      std::string st_lbl;
      ImVec4 st_col = pal.text_dim;
      switch (cell.state) {
        case wb::CellState::Clean:
          st_lbl = "CLEAN " + format_elapsed_ms(cell.last_elapsed_ms);
          st_col = pal.accent;
          break;
        case wb::CellState::Stale:
          st_lbl = "STALE";
          st_col = pal.warn;
          break;
        case wb::CellState::Queued:
          st_lbl = "QUEUED";
          st_col = pal.secondary;
          break;
        case wb::CellState::Running:
          st_lbl = "RUNNING";
          st_col = pal.secondary;
          break;
        case wb::CellState::Error:
          st_lbl = "ERROR";
          st_col = pal.danger;
          break;
        case wb::CellState::Pending:
        default:
          st_lbl = "PENDING";
          st_col = pal.text_dim;
          break;
      }
      ui::draw_led_badge(st_lbl.c_str(), st_col,
                         cell.state != wb::CellState::Pending);

      const float btns_w = 212.0f;
      const float right_x = ImGui::GetWindowContentRegionMax().x - btns_w;
      if (right_x > ImGui::GetCursorPosX() + 6.0f) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(right_x);
      } else {
        ImGui::SameLine();
      }

      if (ImGui::SmallButton("Run")) {
        ctx.focused_cell_id = cell.id;
        ctx.session.run_cell(cell.id, /*cascade_downstream=*/true, /*force_sync=*/false);
        ctx.refresh_project_state();
      }
      ImGui::SameLine();
      if (ImGui::SmallButton("Fork")) {
        ctx.focused_cell_id = cell.id;
        fork_after_cell(ctx, cell.id);
      }
      ImGui::SameLine();
      if (ImGui::SmallButton(cell.collapsed ? "Expand" : "Fold")) {
        if (auto* cm = ctx.session.find_cell_mut(cell.id)) {
          cm->collapsed = !cm->collapsed;
          ctx.session.save_to_dao();
        }
      }
      ImGui::SameLine();
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.25f));
      if (ImGui::SmallButton("Del")) {
        if (out_delete_id) *out_delete_id = cell.id;
      }
      ImGui::PopStyleColor();
    }

    // 2. Inline Smart Parameter Chips & Input Binding Chips
    if (spec) {
      const float max_x = ImGui::GetWindowContentRegionMax().x;
      int chips_drawn = 0;
      const int kMaxInlineChips = 6;
      auto place_chip = [&](float est_w) {
        if (chips_drawn > 0) {
          const float next_x = ImGui::GetCursorPosX() + est_w;
          if (next_x < max_x) {
            ImGui::SameLine(0.0f, 8.0f);
          }
        }
      };

      // 2a. DatatypeRef binding chips
      for (const auto& p : spec->params) {
        if (chips_drawn >= kMaxInlineChips) break;
        if (p.kind != wb::ParamKind::DatatypeRef) continue;
        std::string bound;
        if (auto it = cell.input_bindings.find(p.name); it != cell.input_bindings.end()) {
          bound = it->second;
        }
        const std::string lbl =
            short_param_label(p.name) + " <- " +
            format_binding_target(ctx, bound, p.datatype_filter);
        const float btn_w = std::clamp(ImGui::CalcTextSize(lbl.c_str()).x + 18.0f, 95.0f, 220.0f);
        place_chip(btn_w);
        ImGui::PushID(p.name.c_str());
        ImGui::PushStyleColor(ImGuiCol_Button,
                              ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z,
                                     bound.empty() ? 0.12f : 0.25f));
        const std::string popup_id = "bind_pop_" + p.name;
        if (ImGui::Button((lbl + "##b").c_str(), ImVec2(btn_w, 0.0f))) {
          ctx.focused_cell_id = cell.id;
          ImGui::OpenPopup(popup_id.c_str());
        }
        ImGui::PopStyleColor();
        accept_binding_drag_drop(ctx, cell.id, p.name, p.datatype_filter);
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("%s (%s)\nClick to choose source or drag a datatype from Project Data",
                            p.label.c_str(), p.datatype_filter.c_str());
        }
        if (ImGui::BeginPopup(popup_id.c_str())) {
          const auto sources = ctx.session.compatible_sources_for_port(cell.id, p.name);
          if (ImGui::Selectable("(auto-resolve latest)", bound.empty())) {
            ctx.session.set_cell_binding(cell.id, p.name, "");
            ctx.refresh_project_state();
          }
          for (const auto& src : sources) {
            const std::string opt_lbl = format_binding_option_full(ctx, src, p.datatype_filter);
            if (ImGui::Selectable((opt_lbl + "##" + src).c_str(), src == bound)) {
              ctx.session.set_cell_binding(cell.id, p.name, src);
              ctx.refresh_project_state();
            }
          }
          if (sources.empty()) {
            ImGui::TextDisabled("No compatible sources yet");
          }
          ImGui::EndPopup();
        }
        ImGui::PopID();
        ++chips_drawn;
      }

      // 2b. Nested dyn.* model params (up to 2 primary sliders inline)
      if (cell.params.is_object() && cell.params.contains("params") &&
          cell.params["params"].is_object()) {
        const std::string model_name = cell.params.value("model", std::string("MontbrioPazoRoxin"));
        const auto& pobj = cell.params["params"];
        static const std::vector<std::string> kPriority = {"eta", "J", "a", "I", "omega", "Delta", "tau"};
        std::vector<std::string> ordered;
        for (const auto& pk : kPriority) {
          if (pobj.contains(pk) && pobj[pk].is_number()) ordered.push_back(pk);
        }
        for (auto it = pobj.begin(); it != pobj.end(); ++it) {
          if (!it.value().is_number()) continue;
          if (std::find(ordered.begin(), ordered.end(), it.key()) == ordered.end()) {
            ordered.push_back(it.key());
          }
        }
        int added_nested = 0;
        for (const auto& k : ordered) {
          if (added_nested >= 2 || chips_drawn >= kMaxInlineChips) break;
          float val = static_cast<float>(pobj[k].get<double>());
          float lo = val - 10.0f;
          float hi = val + 10.0f;
          if (const auto* meta = find_model_param_meta(model_name, k)) {
            if (meta->hi > meta->lo) {
              lo = static_cast<float>(std::min(meta->lo, static_cast<double>(val)));
              hi = static_cast<float>(std::max(meta->hi, static_cast<double>(val)));
            }
          }
          place_chip(150.0f);
          ImGui::PushID(("dyn_" + k).c_str());
          ImGui::SetNextItemWidth(135.0f);
          const std::string fmt = k + ": %.3g";
          if (ImGui::SliderFloat("##s", &val, lo, hi, fmt.c_str())) {
            ctx.focused_cell_id = cell.id;
            json updated = pobj;
            updated[k] = static_cast<double>(val);
            ctx.session.set_cell_param(cell.id, "params", updated);
            ctx.refresh_project_state();
          }
          ImGui::PopID();
          ++added_nested;
          ++chips_drawn;
        }
      }

      // 2c. ToolSpec Float / Int / Enum / Bool inline controls
      for (const auto& p : spec->params) {
        if (chips_drawn >= kMaxInlineChips) break;
        if (p.kind == wb::ParamKind::Float && p.has_range && p.max_val > p.min_val) {
          float v = static_cast<float>(
              (cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_number())
                  ? cell.params[p.name].get<double>()
                  : (p.default_value.is_number() ? p.default_value.get<double>() : p.min_val));
          place_chip(150.0f);
          ImGui::PushID(p.name.c_str());
          ImGui::SetNextItemWidth(135.0f);
          const std::string fmt = short_param_label(p.name) + ": %.3g";
          if (ImGui::SliderFloat("##f", &v, static_cast<float>(p.min_val),
                                 static_cast<float>(p.max_val), fmt.c_str())) {
            ctx.focused_cell_id = cell.id;
            ctx.session.set_cell_param(cell.id, p.name, static_cast<double>(v));
            ctx.refresh_project_state();
          }
          ImGui::PopID();
          ++chips_drawn;
        } else if (p.kind == wb::ParamKind::Int && p.has_range && p.max_val > p.min_val) {
          int v = static_cast<int>(
              (cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_number())
                  ? cell.params[p.name].get<int64_t>()
                  : (p.default_value.is_number() ? p.default_value.get<int64_t>()
                                                 : static_cast<int64_t>(p.min_val)));
          place_chip(145.0f);
          ImGui::PushID(p.name.c_str());
          ImGui::SetNextItemWidth(130.0f);
          const std::string fmt = short_param_label(p.name) + ": %d";
          if (ImGui::SliderInt("##i", &v, static_cast<int>(p.min_val),
                               static_cast<int>(p.max_val), fmt.c_str())) {
            ctx.focused_cell_id = cell.id;
            ctx.session.set_cell_param(cell.id, p.name, v);
            ctx.refresh_project_state();
          }
          ImGui::PopID();
          ++chips_drawn;
        } else if (p.kind == wb::ParamKind::Enum && !p.enum_choices.empty()) {
          const std::string cur =
              (cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_string())
                  ? cell.params[p.name].get<std::string>()
                  : (p.default_value.is_string() ? p.default_value.get<std::string>()
                                                 : p.enum_choices.front());
          place_chip(140.0f);
          ImGui::PushID(p.name.c_str());
          ImGui::SetNextItemWidth(128.0f);
          const std::string preview = short_param_label(p.name) + ": " + (cur.empty() ? "all" : cur);
          if (ImGui::BeginCombo("##e", preview.c_str())) {
            for (const auto& ch : p.enum_choices) {
              const std::string clbl = ch.empty() ? "(all)" : ch;
              if (ImGui::Selectable((clbl + "##" + ch).c_str(), ch == cur)) {
                ctx.focused_cell_id = cell.id;
                ctx.session.set_cell_param(cell.id, p.name, ch);
                ctx.refresh_project_state();
              }
            }
            ImGui::EndCombo();
          }
          ImGui::PopID();
          ++chips_drawn;
        } else if (p.kind == wb::ParamKind::Bool) {
          bool bv = (cell.params.is_object() && cell.params.contains(p.name) &&
                     cell.params[p.name].is_boolean())
                        ? cell.params[p.name].get<bool>()
                        : (p.default_value.is_boolean() ? p.default_value.get<bool>() : false);
          place_chip(90.0f);
          ImGui::PushID(p.name.c_str());
          if (ImGui::Checkbox(short_param_label(p.name).c_str(), &bv)) {
            ctx.focused_cell_id = cell.id;
            ctx.session.set_cell_param(cell.id, p.name, bv);
            ctx.refresh_project_state();
          }
          ImGui::PopID();
          ++chips_drawn;
        }
      }
    }

    // 3. Cell Visualization (hidden when collapsed)
    if (!cell.collapsed) {
      ImGui::Spacing();
      if (cell.tool_id == "viz.brain") {
        render_viz_brain_in_cell(ctx, cell);
      } else if (!cell.scenes.empty()) {
        int sidx = std::clamp(cell.active_scene_idx, 0, static_cast<int>(cell.scenes.size()) - 1);
        if (cell.scenes.size() > 1u) {
          for (int i = 0; i < static_cast<int>(cell.scenes.size()); ++i) {
            if (i > 0) ImGui::SameLine();
            const bool act = (i == sidx);
            if (act) {
              ImGui::PushStyleColor(ImGuiCol_Button,
                                    ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
              ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
            }
            const std::string tlbl = "[" + std::to_string(i + 1) + "] " +
                                     (cell.scenes[static_cast<size_t>(i)].title.empty()
                                          ? ("Scene " + std::to_string(i + 1))
                                          : cell.scenes[static_cast<size_t>(i)].title) +
                                     "##sc_" + std::to_string(i);
            if (ImGui::SmallButton(tlbl.c_str())) {
              sidx = i;
              if (auto* cm = ctx.session.find_cell_mut(cell.id)) {
                cm->active_scene_idx = i;
              }
            }
            if (act) ImGui::PopStyleColor(2);
          }
        }
        const auto& sc = cell.scenes[static_cast<size_t>(sidx)];
        const float plot_h = is_focused ? 280.0f : 210.0f;
        const std::string pid = "plot_" + cell.id + "_" + std::to_string(sidx);
        viz::render_plot2d_scene(pid.c_str(), sc, plot_h);

        // Compact marker summary strip
        if (!sc.markers.empty()) {
          std::string msum = "Markers: ";
          const size_t nshow = std::min<size_t>(sc.markers.size(), 6u);
          for (size_t i = 0; i < nshow; ++i) {
            const auto& m = sc.markers[i];
            if (i > 0) msum += "  \xC2\xB7  ";
            char mb[96];
            std::snprintf(mb, sizeof(mb), "%s (%.3g, %.3g)",
                          m.label.empty() ? "pt" : m.label.c_str(), m.x, m.y);
            msum += mb;
          }
          if (sc.markers.size() > nshow) {
            msum += "  (+" + std::to_string(sc.markers.size() - nshow) + " more)";
          }
          ImGui::TextColored(pal.text_dim, "%s", msum.c_str());
        }
      } else {
        if (!cell.summary.empty()) {
          ImGui::TextWrapped("%s", cell.summary.c_str());
        } else if (cell.state == wb::CellState::Pending) {
          ImGui::TextDisabled("Pending — click Run to execute this cell.");
        } else if (cell.state == wb::CellState::Queued || cell.state == wb::CellState::Running) {
          ImGui::TextColored(pal.secondary, "Running in background Work Queue...");
        }
        if (!cell.output_gids.empty()) {
          for (size_t i = 0; i < cell.output_gids.size(); ++i) {
            if (i > 0) ImGui::SameLine();
            const std::string t = (i < cell.output_types.size()) ? cell.output_types[i] : "DataType";
            const std::string blbl = "[" + short_badge(t) + "] " +
                                     cell.output_gids[i].substr(0, std::min<size_t>(8u, cell.output_gids[i].size())) +
                                     "##og_" + std::to_string(i);
            if (ImGui::SmallButton(blbl.c_str())) {
              ctx.select_and_load_gid(cell.output_gids[i]);
            }
            if (ImGui::BeginDragDropSource()) {
              ImGui::SetDragDropPayload("TVB_GID", cell.output_gids[i].c_str(),
                                        cell.output_gids[i].size() + 1);
              ImGui::TextColored(pal.accent, "DRAG: [%s]", short_badge(t).c_str());
              ImGui::EndDragDropSource();
            }
          }
        }
      }

      // Red error text when CellState::Error
      if (cell.state == wb::CellState::Error && !cell.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, pal.danger);
        ImGui::TextWrapped("ERROR: %s", cell.error.c_str());
        ImGui::PopStyleColor();
      }
    }
  }
  ImGui::EndChild();
  ImGui::PopStyleVar();
  ImGui::PopStyleColor(2);
  ImGui::PopID();
  ImGui::Spacing();
}

// ---------------------------------------------------------------------------
// 6. Center Main Stage: Stream + Docked Bottom Fuzzy Composer
// ---------------------------------------------------------------------------

void render_center_stage(app::AppContext& ctx, float width, float height) {
  const auto& pal = ui::active_palette();
  auto& st = ui_state();

  ImGui::BeginChild("##center_stage", ImVec2(width, height), ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

  const std::string query(st.composer_buf);
  const bool show_suggestions = st.composer_popup_open || !query.empty();
  const auto suggs = show_suggestions
                         ? ctx.session.suggest_next(ctx.focused_cell_id, query)
                         : std::vector<wb::SuggestedItem>{};
  const int n_sugg_rows = show_suggestions ? std::min<int>(static_cast<int>(suggs.size()), 7) : 0;
  const float sugg_box_h = show_suggestions
                               ? (n_sugg_rows > 0 ? (24.0f * static_cast<float>(n_sugg_rows) + 12.0f) : 34.0f)
                               : 0.0f;
  const float composer_base_h = 74.0f;
  const float stream_h = std::max(120.0f, ImGui::GetContentRegionAvail().y - composer_base_h - sugg_box_h - 4.0f);

  // Scrollable Cell Stream
  ImGui::BeginChild("##cell_stream", ImVec2(-1.0f, stream_h), ImGuiChildFlags_None);
  const auto cells = ctx.session.active_branch_cells();

  if (cells.empty()) {
    // Welcoming Quick-Start panel with 3 clickable starter cards
    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::TextColored(pal.accent, "TVB-STUDIO // REACTIVE SCIENTIFIC SESSION STREAM");
    ImGui::TextColored(pal.text_dim,
                       "Start from a curated workflow below, or type any tool/workflow in the composer (Cmd/Ctrl+K).");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    struct StarterCard {
      const char* badge;
      const char* title;
      const char* subtitle;
      const char* detail;
    };
    const StarterCard cards[3] = {
        {"[1] DYNAMICS", "MPR Bifurcation Map", "workflow.mpr_bifurcation_map",
         "Phase plane, 1D continuation (LP/HB/LC) & 2D codim-2 cusp map for Montbrio-Pazo-Roxin."},
        {"[2] 3D BRAIN", "Synthetic Brain Kit + 3D Brain", "data.create_synthetic_kit + viz.brain",
         "Create an 8-region connectome, cortical surface, sensors & live OpenGL 3D Brain viewport."},
        {"[3] PIPELINE", "Simulate & Analyze", "workflow.simulate_and_analyze",
         "Run a whole-brain Mosaic simulation and compute Pearson FC + FCD matrices end-to-end."},
    };

    const float avail_w = ImGui::GetContentRegionAvail().x;
    const bool side_by_side = (avail_w >= 620.0f);
    const float card_w = side_by_side ? ((avail_w - 16.0f) / 3.0f) : avail_w;

    for (int i = 0; i < 3; ++i) {
      if (side_by_side && i > 0) ImGui::SameLine(0.0f, 8.0f);
      ImGui::PushID(i);
      ImGui::PushStyleColor(ImGuiCol_ChildBg, pal.bg_panel);
      ImGui::PushStyleColor(ImGuiCol_Border, pal.border);
      if (ImGui::BeginChild("##starter_card", ImVec2(card_w, 152.0f), ImGuiChildFlags_Borders)) {
        ImGui::TextColored(pal.secondary, "%s", cards[i].badge);
        ImGui::TextColored(pal.accent, "%s", cards[i].title);
        ImGui::TextColored(pal.text_dim, "%s", cards[i].subtitle);
        ImGui::Spacing();
        ImGui::TextWrapped("%s", cards[i].detail);
        ImGui::SetCursorPosY(118.0f);
        ImGui::PushStyleColor(ImGuiCol_Button,
                              ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.24f));
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
        if (ImGui::Button("Launch Starter##go", ImVec2(-1.0f, 24.0f))) {
          launch_starter_card(ctx, i);
        }
        ImGui::PopStyleColor(2);
      }
      ImGui::EndChild();
      ImGui::PopStyleColor(2);
      ImGui::PopID();
    }
  } else {
    std::string pending_delete_id;
    for (const auto* c : cells) {
      render_cell_card(ctx, *c, c->id == ctx.focused_cell_id, &pending_delete_id);
    }
    if (!pending_delete_id.empty()) {
      if (ctx.session.remove_cell(pending_delete_id)) {
        ensure_valid_focus(ctx);
        ctx.toast("Deleted cell " + pending_delete_id);
      } else {
        ctx.toast("Cannot delete " + pending_delete_id + " (shared by parent branch prefix)");
      }
    }
  }
  ImGui::EndChild();

  // Docked Bottom Fuzzy Tool & Workflow Composer
  ImGui::Separator();

  // Optional floating/inline suggestion list directly above input row
  if (show_suggestions) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, pal.bg_panel);
    ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    if (ImGui::BeginChild("##composer_sugg", ImVec2(-1.0f, sugg_box_h), ImGuiChildFlags_Borders)) {
      if (suggs.empty()) {
        ImGui::TextDisabled("No matching tools or workflows.");
      } else {
        st.composer_sel = std::clamp(st.composer_sel, 0, static_cast<int>(suggs.size()) - 1);
        for (int i = 0; i < n_sugg_rows; ++i) {
          const auto& item = suggs[static_cast<size_t>(i)];
          const bool sel = (i == st.composer_sel);
          ImGui::PushID(i);
          if (ImGui::Selectable("##srow", sel, ImGuiSelectableFlags_None, ImVec2(0.0f, 20.0f))) {
            insert_suggested_item(ctx, item);
            st.composer_buf[0] = '\0';
            st.composer_popup_open = false;
            st.composer_sel = 0;
          }
          ImGui::SameLine(4.0f);
          ImGui::TextColored(item.is_workflow ? pal.secondary : pal.accent,
                             item.is_workflow ? "[FLOW]" : "[TOOL]");
          ImGui::SameLine();
          ImGui::TextColored(pal.text, "%s", item.id.c_str());
          ImGui::SameLine();
          ImGui::TextColored(pal.text_dim, "— %s", item.title.c_str());
          if (item.type_compatible) {
            const std::string aw = "\xE2\x9C\x93 auto-wires" +
                                   (item.matched_input_hint.empty()
                                        ? ""
                                        : (" (" + item.matched_input_hint + ")"));
            const float aw_w = ImGui::CalcTextSize(aw.c_str()).x + 8.0f;
            const float rx = ImGui::GetWindowContentRegionMax().x - aw_w;
            if (rx > ImGui::GetCursorPosX() + 8.0f) {
              ImGui::SameLine();
              ImGui::SetCursorPosX(rx);
              ImGui::TextColored(pal.accent, "%s", aw.c_str());
            }
          }
          ImGui::PopID();
        }
      }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor(2);
  }

  // Row 1: "Next:" clickable typed suggestion chips
  {
    ImGui::TextColored(pal.text_dim, "Next:");
    const auto quick = ctx.session.suggest_next(ctx.focused_cell_id, "");
    const size_t max_chips = std::min<size_t>(quick.size(), 5u);
    const float max_x = ImGui::GetWindowContentRegionMax().x;
    for (size_t i = 0; i < max_chips; ++i) {
      const auto& item = quick[i];
      const std::string clbl =
          (item.is_workflow ? "+[F] " : "+ ") + item.id + "##qchip_" + std::to_string(i);
      const float cw = ImGui::CalcTextSize(clbl.c_str()).x + 14.0f;
      if (ImGui::GetCursorPosX() + cw > max_x && i > 0) break;
      ImGui::SameLine(0.0f, 5.0f);
      const ImVec4 ccol = item.type_compatible ? pal.accent : pal.secondary;
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(ccol.x, ccol.y, ccol.z, 0.18f));
      if (ImGui::SmallButton(clbl.c_str())) {
        insert_suggested_item(ctx, item);
      }
      ImGui::PopStyleColor();
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("%s\n%s", item.title.c_str(), item.description.c_str());
      }
    }
  }

  // Row 2: Full-width fuzzy search InputTextWithHint
  {
    if (ctx.focus_composer_requested) {
      ImGui::SetKeyboardFocusHere();
      st.composer_popup_open = true;
      ctx.focus_composer_requested = false;
    }
    ImGui::SetNextItemWidth(-68.0f);
    const bool enter_pressed = ImGui::InputTextWithHint(
        "##fuzzy_composer",
        "+ Add tool or workflow (Cmd/Ctrl+K)...",
        st.composer_buf, sizeof(st.composer_buf),
        ImGuiInputTextFlags_EnterReturnsTrue);

    const bool input_active = ImGui::IsItemActive();
    if (input_active) {
      st.composer_popup_open = true;
      if (ImGui::IsKeyPressed(ImGuiKey_DownArrow) && !suggs.empty()) {
        st.composer_sel = (st.composer_sel + 1) % std::min<int>(static_cast<int>(suggs.size()), 7);
      } else if (ImGui::IsKeyPressed(ImGuiKey_UpArrow) && !suggs.empty()) {
        const int cap = std::min<int>(static_cast<int>(suggs.size()), 7);
        st.composer_sel = (st.composer_sel - 1 + cap) % cap;
      } else if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        st.composer_buf[0] = '\0';
        st.composer_popup_open = false;
        st.composer_sel = 0;
      }
    }

    ImGui::SameLine();
    const bool add_clicked = ImGui::Button("Add##cmp_add", ImVec2(60.0f, 0.0f));
    if ((enter_pressed || add_clicked) && !suggs.empty()) {
      const int pick = std::clamp(st.composer_sel, 0, static_cast<int>(suggs.size()) - 1);
      insert_suggested_item(ctx, suggs[static_cast<size_t>(pick)]);
      st.composer_buf[0] = '\0';
      st.composer_popup_open = false;
      st.composer_sel = 0;
    }
  }

  ImGui::EndChild();
}

// ---------------------------------------------------------------------------
// 7. Right Collapsible Sidebar — Dedicated Cell Inspector + Sticky Logs
// ---------------------------------------------------------------------------

void render_right_inspector(app::AppContext& ctx, float width, float height) {
  const auto& pal = ui::active_palette();
  ImGui::BeginChild("##right_sidebar", ImVec2(width, height), ImGuiChildFlags_Borders,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

  const wb::SessionCell* cell = ctx.session.find_cell(ctx.focused_cell_id);
  if (!cell) {
    ImGui::TextColored(pal.secondary, "CELL INSPECTOR");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::TextDisabled("Select or add a cell in the stream to inspect its documentation, "
                        "input bindings, full parameters, outputs, and execution logs.");
    ImGui::EndChild();
    return;
  }

  const wb::ToolSpec* spec = ctx.workbench.find_tool(cell->tool_id);
  const float logs_h = 152.0f;
  const float top_h = std::max(120.0f, ImGui::GetContentRegionAvail().y - logs_h - 6.0f);

  // Top scrollable inspector body
  ImGui::BeginChild("##insp_scroll", ImVec2(-1.0f, top_h), ImGuiChildFlags_None);

  // Header
  ImGui::TextColored(pal.accent, "#%d %s", cell->seq_num,
                     (spec ? spec->title : cell->title).c_str());
  const std::string mode_badge =
      spec ? ("[" + spec->category + " \xC2\xB7 " +
              (spec->exec_mode == wb::ToolExecMode::Interactive ? "Interactive" : "Queued") + "]")
           : "[tool]";
  ImGui::TextColored(pal.secondary, "%s  %s", cell->tool_id.c_str(), mode_badge.c_str());

  // Branch & timing vs auto-rerun policy
  const auto& pol = ctx.session.policy();
  std::string policy_desc;
  if (pol.always_rerun_all) {
    policy_desc = "ALWAYS RERUN";
  } else if (!pol.enabled) {
    policy_desc = "Auto OFF (manual)";
  } else {
    const bool will_auto = ctx.session.should_auto_rerun(*cell);
    policy_desc = std::string(will_auto ? "auto-reruns (<" : "manual/stale (>") +
                  format_elapsed_ms(pol.threshold_ms) + ")";
  }
  ImGui::TextColored(pal.text_dim, "Branch: %s  |  Last: %s (%s)",
                     active_branch_name(ctx.session).c_str(),
                     cell->has_run_once ? format_elapsed_ms(cell->last_elapsed_ms).c_str() : "--",
                     policy_desc.c_str());

  // DOCS
  if (spec && !spec->description.empty()) {
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextColored(pal.secondary, "DOCS");
    ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
    ImGui::TextWrapped("%s", spec->description.c_str());
    ImGui::PopStyleColor();
  }

  // INPUT BINDINGS
  if (spec) {
    bool has_refs = false;
    for (const auto& p : spec->params) {
      if (p.kind == wb::ParamKind::DatatypeRef) { has_refs = true; break; }
    }
    if (has_refs) {
      ImGui::Spacing();
      ImGui::Separator();
      ImGui::TextColored(pal.secondary, "INPUT BINDINGS");
      for (const auto& p : spec->params) {
        if (p.kind != wb::ParamKind::DatatypeRef) continue;
        std::string bound;
        if (auto it = cell->input_bindings.find(p.name); it != cell->input_bindings.end()) {
          bound = it->second;
        }
        ImGui::PushID(("ib_" + p.name).c_str());
        ImGui::Text("%s (%s)", p.label.c_str(),
                    p.datatype_filter.empty() ? "Any" : p.datatype_filter.c_str());
        ImGui::SetNextItemWidth(-1.0f);
        const std::string preview = format_binding_option_full(ctx, bound, p.datatype_filter);
        if (ImGui::BeginCombo("##bind_cb", preview.c_str())) {
          const auto sources = ctx.session.compatible_sources_for_port(cell->id, p.name);
          if (ImGui::Selectable("(auto-resolve latest compatible)", bound.empty())) {
            ctx.session.set_cell_binding(cell->id, p.name, "");
            ctx.refresh_project_state();
          }
          for (const auto& src : sources) {
            const std::string ol = format_binding_option_full(ctx, src, p.datatype_filter);
            if (ImGui::Selectable((ol + "##" + src).c_str(), src == bound)) {
              ctx.session.set_cell_binding(cell->id, p.name, src);
              ctx.refresh_project_state();
            }
          }
          ImGui::EndCombo();
        }
        accept_binding_drag_drop(ctx, cell->id, p.name, p.datatype_filter);
        if (!p.description.empty()) {
          ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
          ImGui::TextWrapped("%s", p.description.c_str());
          ImGui::PopStyleColor();
        }
        ImGui::PopID();
      }
    }
  }

  // PARAMETERS (full-width sliders/combos/checkboxes + ranges + docstrings)
  if (spec) {
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextColored(pal.secondary, "PARAMETERS");

    // 1. Nested model params for dynamics tools (e.g. dyn.phase_plane_2d, dyn.bifurcation_1d/2d)
    if (cell->params.is_object() && cell->params.contains("params") &&
        cell->params["params"].is_object()) {
      const std::string model_name = cell->params.value("model", std::string("MontbrioPazoRoxin"));
      const auto& pobj = cell->params["params"];
      ImGui::TextColored(pal.accent, "Model Parameters (%s)", model_name.c_str());
      const ModelCatalogEntry* entry = find_model_entry(model_name);
      std::vector<std::string> keys;
      if (entry) {
        for (const auto& pm : entry->params) {
          if (pobj.contains(pm.name) && pobj[pm.name].is_number()) {
            keys.push_back(pm.name);
          }
        }
      }
      for (auto it = pobj.begin(); it != pobj.end(); ++it) {
        if (!it.value().is_number()) continue;
        if (std::find(keys.begin(), keys.end(), it.key()) == keys.end()) {
          keys.push_back(it.key());
        }
      }
      for (const auto& k : keys) {
        const ModelParamMeta* meta = find_model_param_meta(model_name, k);
        float val = static_cast<float>(pobj[k].get<double>());
        float lo = val - 10.0f;
        float hi = val + 10.0f;
        if (meta && meta->hi > meta->lo) {
          lo = static_cast<float>(std::min(meta->lo, static_cast<double>(val)));
          hi = static_cast<float>(std::max(meta->hi, static_cast<double>(val)));
        }
        ImGui::PushID(("mp_" + k).c_str());
        ImGui::Text("%s  [%.3g .. %.3g]", k.c_str(), lo, hi);
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::SliderFloat("##mv", &val, lo, hi, "%.4g")) {
          json updated = pobj;
          updated[k] = static_cast<double>(val);
          ctx.session.set_cell_param(cell->id, "params", updated);
          ctx.refresh_project_state();
        }
        if (meta && !meta->doc.empty()) {
          ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
          ImGui::TextWrapped("%s", meta->doc.c_str());
          ImGui::PopStyleColor();
        }
        ImGui::PopID();
      }
      ImGui::Spacing();
    }

    // 2. All ToolSpec non-DatatypeRef parameters
    for (const auto& p : spec->params) {
      if (p.kind == wb::ParamKind::DatatypeRef) continue;
      ImGui::PushID(("tp_" + p.name).c_str());

      if (p.kind == wb::ParamKind::Float) {
        float v = static_cast<float>(
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_number())
                ? cell->params[p.name].get<double>()
                : (p.default_value.is_number() ? p.default_value.get<double>() : p.min_val));
        if (p.has_range && p.max_val > p.min_val) {
          ImGui::Text("%s  [%.3g .. %.3g]", p.label.c_str(), p.min_val, p.max_val);
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::SliderFloat("##fv", &v, static_cast<float>(p.min_val),
                                 static_cast<float>(p.max_val), "%.4g")) {
            ctx.session.set_cell_param(cell->id, p.name, static_cast<double>(v));
            ctx.refresh_project_state();
          }
        } else {
          ImGui::Text("%s", p.label.c_str());
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::InputFloat("##fi", &v, 0.0f, 0.0f, "%.4g")) {
            ctx.session.set_cell_param(cell->id, p.name, static_cast<double>(v));
            ctx.refresh_project_state();
          }
        }
      } else if (p.kind == wb::ParamKind::Int) {
        int v = static_cast<int>(
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_number())
                ? cell->params[p.name].get<int64_t>()
                : (p.default_value.is_number() ? p.default_value.get<int64_t>()
                                               : static_cast<int64_t>(p.min_val)));
        if (p.has_range && p.max_val > p.min_val) {
          ImGui::Text("%s  [%d .. %d]", p.label.c_str(),
                      static_cast<int>(p.min_val), static_cast<int>(p.max_val));
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::SliderInt("##iv", &v, static_cast<int>(p.min_val),
                               static_cast<int>(p.max_val))) {
            ctx.session.set_cell_param(cell->id, p.name, v);
            ctx.refresh_project_state();
          }
        } else {
          ImGui::Text("%s", p.label.c_str());
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::InputInt("##ii", &v)) {
            ctx.session.set_cell_param(cell->id, p.name, v);
            ctx.refresh_project_state();
          }
        }
      } else if (p.kind == wb::ParamKind::Bool) {
        bool bv = (cell->params.is_object() && cell->params.contains(p.name) &&
                   cell->params[p.name].is_boolean())
                      ? cell->params[p.name].get<bool>()
                      : (p.default_value.is_boolean() ? p.default_value.get<bool>() : false);
        if (ImGui::Checkbox(p.label.c_str(), &bv)) {
          ctx.session.set_cell_param(cell->id, p.name, bv);
          ctx.refresh_project_state();
        }
      } else if (p.kind == wb::ParamKind::Enum && !p.enum_choices.empty()) {
        const std::string cur =
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_string())
                ? cell->params[p.name].get<std::string>()
                : (p.default_value.is_string() ? p.default_value.get<std::string>()
                                               : p.enum_choices.front());
        ImGui::Text("%s", p.label.c_str());
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##ec", cur.empty() ? "(all)" : cur.c_str())) {
          for (const auto& ch : p.enum_choices) {
            const std::string clbl = ch.empty() ? "(all)" : ch;
            if (ImGui::Selectable((clbl + "##" + ch).c_str(), ch == cur)) {
              ctx.session.set_cell_param(cell->id, p.name, ch);
              ctx.refresh_project_state();
            }
          }
          ImGui::EndCombo();
        }
      } else if (p.kind == wb::ParamKind::String || p.kind == wb::ParamKind::ModelParam) {
        const std::string cur =
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_string())
                ? cell->params[p.name].get<std::string>()
                : (p.default_value.is_string() ? p.default_value.get<std::string>() : "");
        ImGui::Text("%s", p.label.c_str());
        // If ModelParam and we know the model, provide a nice combo of its parameter names
        const ModelCatalogEntry* mentry =
            (p.kind == wb::ParamKind::ModelParam && cell->params.is_object())
                ? find_model_entry(cell->params.value("model", std::string()))
                : nullptr;
        if (mentry && !mentry->params.empty()) {
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::BeginCombo("##mpc", cur.c_str())) {
            for (const auto& pm : mentry->params) {
              if (ImGui::Selectable(pm.name.c_str(), pm.name == cur)) {
                ctx.session.set_cell_param(cell->id, p.name, pm.name);
                ctx.refresh_project_state();
              }
            }
            ImGui::EndCombo();
          }
        } else {
          char sbuf[256];
          std::snprintf(sbuf, sizeof(sbuf), "%s", cur.c_str());
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::InputText("##si", sbuf, sizeof(sbuf), ImGuiInputTextFlags_EnterReturnsTrue)) {
            ctx.session.set_cell_param(cell->id, p.name, std::string(sbuf));
            ctx.refresh_project_state();
          }
        }
      }

      if (!p.description.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
        ImGui::TextWrapped("%s", p.description.c_str());
        ImGui::PopStyleColor();
      }
      ImGui::Spacing();
      ImGui::PopID();
    }
  }

  // OUTPUTS & SCENES
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::TextColored(pal.secondary, "OUTPUTS & SCENES");
  if (!cell->summary.empty()) {
    ImGui::TextWrapped("%s", cell->summary.c_str());
  }
  if (!cell->output_gids.empty()) {
    for (size_t i = 0; i < cell->output_gids.size(); ++i) {
      const std::string t = (i < cell->output_types.size()) ? cell->output_types[i] : "DataType";
      const std::string lbl = "[" + short_badge(t) + "] " + cell->output_gids[i];
      if (ImGui::Selectable((lbl + "##outg_" + std::to_string(i)).c_str(),
                            cell->output_gids[i] == ctx.selected_gid)) {
        ctx.select_and_load_gid(cell->output_gids[i]);
      }
      if (ImGui::BeginDragDropSource()) {
        ImGui::SetDragDropPayload("TVB_GID", cell->output_gids[i].c_str(),
                                  cell->output_gids[i].size() + 1);
        ImGui::TextColored(pal.accent, "DRAG: [%s]", short_badge(t).c_str());
        ImGui::EndDragDropSource();
      }
    }
  }
  if (!cell->scenes.empty()) {
    const int sidx = std::clamp(cell->active_scene_idx, 0, static_cast<int>(cell->scenes.size()) - 1);
    const auto& sc = cell->scenes[static_cast<size_t>(sidx)];
    if (!sc.markers.empty()) {
      ImGui::Spacing();
      ImGui::TextColored(pal.accent, "Scene Markers (%zu):", sc.markers.size());
      for (size_t i = 0; i < sc.markers.size(); ++i) {
        const auto& m = sc.markers[i];
        ImGui::TextColored(pal.secondary, "  %s (%.4g, %.4g)",
                           m.label.empty() ? "pt" : m.label.c_str(), m.x, m.y);
        if (!m.detail.empty()) {
          ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
          ImGui::TextWrapped("    %s", m.detail.c_str());
          ImGui::PopStyleColor();
        }
      }
    }
  }

  ImGui::EndChild();

  // Sticky Bottom EXECUTION LOGS (N) (~150px)
  ImGui::Separator();
  ImGui::TextColored(pal.secondary, "EXECUTION LOGS (%zu)", cell->logs.size());
  ImGui::BeginChild("##insp_logs", ImVec2(-1.0f, 0.0f), ImGuiChildFlags_Borders);
  if (cell->logs.empty()) {
    ImGui::TextDisabled("(no execution logs yet)");
  } else {
    for (const auto& line : cell->logs) {
      ImVec4 lcol = pal.text_dim;
      if (line.find("ERROR") != std::string::npos || line.find("FAIL") != std::string::npos) {
        lcol = pal.danger;
      } else if (line.find("STALE") != std::string::npos ||
                 line.find("CANCEL") != std::string::npos ||
                 line.find("WARN") != std::string::npos) {
        lcol = pal.warn;
      } else if (line.find("CLEAN") != std::string::npos ||
                 line.find("DONE") != std::string::npos ||
                 line.find("OK") != std::string::npos) {
        lcol = pal.accent;
      } else if (line.find("RUN") != std::string::npos ||
                 line.find("QUEUED") != std::string::npos) {
        lcol = pal.secondary;
      }
      ImGui::PushStyleColor(ImGuiCol_Text, lcol);
      ImGui::TextWrapped("%s", line.c_str());
      ImGui::PopStyleColor();
    }
  }
  ImGui::EndChild();

  ImGui::EndChild();
}

// ---------------------------------------------------------------------------
// 8. Saved Sessions Switcher Modal & Export JSON Modal
// ---------------------------------------------------------------------------

void render_sessions_modal(app::AppContext& ctx) {
  const char* pop_id = "Saved Sessions##sessions_switcher";
  if (ctx.show_sessions_popup && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!ctx.show_sessions_popup) return;

  const auto& pal = ui::active_palette();
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(
      ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f),
      ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
  ImGui::SetNextWindowSize(ImVec2(640.0f, 380.0f), ImGuiCond_FirstUseEver);

  if (ImGui::BeginPopupModal(pop_id, &ctx.show_sessions_popup)) {
    ImGui::TextColored(pal.accent, "Active: #%s  (%s)",
                       ctx.session.session_id().c_str(), ctx.session.title().c_str());
    ImGui::SameLine(std::max(360.0f, ImGui::GetContentRegionAvail().x - 105.0f));
    if (ImGui::Button("+ New Session")) {
      ctx.session.save_to_dao();
      ctx.session.new_session("TVB Desktop Session");
      ctx.focused_cell_id.clear();
      ctx.refresh_project_state();
      ctx.show_sessions_popup = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::Separator();

    std::string resume_id;
    std::string delete_id;
    if (ImGui::BeginChild("##sess_tbl_wrap", ImVec2(-1.0f, -34.0f), ImGuiChildFlags_Borders)) {
      if (ctx.saved_sessions.empty()) {
        ImGui::TextDisabled("No saved sessions in this project yet.");
      } else if (ImGui::BeginTable("##sess_tbl", 5,
                                   ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Hash", ImGuiTableColumnFlags_WidthFixed, 76.0f);
        ImGui::TableSetupColumn("Title", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Branch", ImGuiTableColumnFlags_WidthFixed, 92.0f);
        ImGui::TableSetupColumn("Updated", ImGuiTableColumnFlags_WidthFixed, 138.0f);
        ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 108.0f);
        ImGui::TableHeadersRow();

        for (const auto& s : ctx.saved_sessions) {
          ImGui::TableNextRow();
          ImGui::PushID(s.id.c_str());
          const bool is_cur = (s.id == ctx.session.session_id());
          ImGui::TableSetColumnIndex(0);
          ImGui::TextColored(is_cur ? pal.accent : pal.secondary, "#%s", s.id.c_str());
          ImGui::TableSetColumnIndex(1);
          ImGui::TextUnformatted(s.title.c_str());
          ImGui::TableSetColumnIndex(2);
          ImGui::TextColored(pal.text_dim, "%s", s.active_branch.c_str());
          ImGui::TableSetColumnIndex(3);
          const std::string ts = s.updated_at.size() > 19 ? s.updated_at.substr(0, 19) : s.updated_at;
          ImGui::TextColored(pal.text_dim, "%s", ts.c_str());
          ImGui::TableSetColumnIndex(4);
          if (ImGui::SmallButton(is_cur ? "Reload" : "Resume")) {
            resume_id = s.id;
          }
          ImGui::SameLine();
          if (!is_cur) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.30f));
            if (ImGui::SmallButton("Del")) delete_id = s.id;
            ImGui::PopStyleColor();
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }
    }
    ImGui::EndChild();

    if (!resume_id.empty()) {
      ctx.session.save_to_dao();
      std::string err;
      if (ctx.session.load_from_dao(resume_id, &err)) {
        ctx.focused_cell_id.clear();
        ensure_valid_focus(ctx);
        ctx.refresh_project_state();
        ctx.toast("Resumed session #" + ctx.session.session_id());
        ctx.show_sessions_popup = false;
        ImGui::CloseCurrentPopup();
      } else {
        ctx.toast("Resume failed: " + err);
      }
    } else if (!delete_id.empty() && ctx.dao) {
      ctx.dao->delete_session(delete_id);
      ctx.refresh_project_state();
    }

    if (ImGui::Button("Close", ImVec2(90.0f, 0.0f))) {
      ctx.show_sessions_popup = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_export_and_about_modals(app::AppContext& ctx) {
  auto& st = ui_state();
  const auto& pal = ui::active_palette();

  const char* exp_id = "Export Session JSON##exp_modal";
  if (st.show_export_modal && !ImGui::IsPopupOpen(exp_id)) {
    ImGui::OpenPopup(exp_id);
  }
  if (st.show_export_modal && ImGui::BeginPopupModal(exp_id, &st.show_export_modal,
                                                     ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Export session #%s to JSON file:", ctx.session.session_id().c_str());
    ImGui::SetNextItemWidth(440.0f);
    ImGui::InputText("##exp_path", st.export_path_buf, sizeof(st.export_path_buf));
    ImGui::Spacing();
    if (ImGui::Button("Export", ImVec2(110.0f, 0.0f))) {
      std::string err;
      if (ctx.session.save_to_file(st.export_path_buf, &err)) {
        ctx.toast("Exported session JSON to " + std::string(st.export_path_buf));
        st.show_export_modal = false;
        ImGui::CloseCurrentPopup();
      } else {
        ctx.toast("Export failed: " + err);
      }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_export_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }

  const char* abt_id = "About TVB-Studio##about_modal";
  if (st.show_about_modal && !ImGui::IsPopupOpen(abt_id)) {
    ImGui::OpenPopup(abt_id);
  }
  if (st.show_about_modal && ImGui::BeginPopupModal(abt_id, &st.show_about_modal,
                                                    ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::TextColored(pal.accent, "TVB-STUDIO // Native Virtual Brain Workbench");
    ImGui::TextWrapped("Reactive SessionDAG scientific workbench powered by C++20, "
                       "Dear ImGui, ImPlot, OpenGL 3D Brain, AUTO-2000 bifurcation continuation, "
                       "SIMD sweeps, and amortized SBI/CDE inference.");
    ImGui::Spacing();
    if (ImGui::Button("Close", ImVec2(90.0f, 0.0f))) {
      st.show_about_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

}  // namespace

void render_session_workspace(app::AppContext& ctx, const SessionWorkspaceCallbacks& cbs) {
  auto& st = ui_state();
  ensure_valid_focus(ctx);

  ImGuiViewport* vp = ImGui::GetMainViewport();
  const float win_w = vp->Size.x;

  // Responsive sidebar auto-collapse on breakpoint crossings (<920px left, <1180px right)
  if (st.last_win_w < 0.0f) {
    if (win_w < 920.0f) ctx.show_left_sidebar = false;
    if (win_w < 1180.0f) ctx.show_right_sidebar = false;
  } else {
    if (st.last_win_w >= 920.0f && win_w < 920.0f) ctx.show_left_sidebar = false;
    else if (st.last_win_w < 920.0f && win_w >= 920.0f) ctx.show_left_sidebar = true;

    if (st.last_win_w >= 1180.0f && win_w < 1180.0f) ctx.show_right_sidebar = false;
    else if (st.last_win_w < 1180.0f && win_w >= 1180.0f) ctx.show_right_sidebar = true;
  }
  st.last_win_w = win_w;

  // 1. Top Menu Bar
  render_menu_bar(ctx, cbs);
  const float menu_h = ImGui::GetFrameHeight();

  // 2. Session Toolbar directly below menu bar
  const float toolbar_h = 36.0f;
  render_session_toolbar(ctx, vp->Pos.y + menu_h, toolbar_h);

  // 3. Main 3-Column Reactive Session Body
  const float body_y = vp->Pos.y + menu_h + toolbar_h;
  const float body_h = std::max(140.0f, vp->Size.y - menu_h - toolbar_h);
  ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, body_y));
  ImGui::SetNextWindowSize(ImVec2(vp->Size.x, body_h));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(6.0f, 6.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0f, 6.0f));

  if (ImGui::Begin("##session_workspace_root", nullptr,
                   ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                       ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoDocking |
                       ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
    const float avail_w = ImGui::GetContentRegionAvail().x;
    const float avail_h = ImGui::GetContentRegionAvail().y;

    float left_w = ctx.show_left_sidebar ? std::clamp(260.0f, 220.0f, avail_w * 0.28f) : 0.0f;
    float right_w = ctx.show_right_sidebar ? std::clamp(win_w * 0.31f, 340.0f, 500.0f) : 0.0f;
    const float gap_w = (ctx.show_left_sidebar ? 6.0f : 0.0f) + (ctx.show_right_sidebar ? 6.0f : 0.0f);
    if (avail_w - left_w - right_w - gap_w < 300.0f) {
      const float excess = 300.0f - (avail_w - left_w - right_w - gap_w);
      if (right_w > 0.0f) {
        const float cut = std::min(excess, std::max(0.0f, right_w - 220.0f));
        right_w -= cut;
      }
      const float rem = 300.0f - (avail_w - left_w - right_w - gap_w);
      if (rem > 0.0f && left_w > 0.0f) {
        left_w = std::max(180.0f, left_w - rem);
      }
    }
    const float center_w = std::max(240.0f, avail_w - left_w - right_w - gap_w);

    if (ctx.show_left_sidebar) {
      render_left_sidebar(ctx, left_w, avail_h);
      ImGui::SameLine();
    }

    render_center_stage(ctx, center_w, avail_h);

    if (ctx.show_right_sidebar) {
      ImGui::SameLine();
      render_right_inspector(ctx, right_w, avail_h);
    }
  }
  ImGui::End();
  ImGui::PopStyleVar(2);

  // 4. Modals
  render_sessions_modal(ctx);
  render_export_and_about_modals(ctx);
}

}  // namespace workspaces
}  // namespace tvb_gui
