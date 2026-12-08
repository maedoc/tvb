// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "studio_app.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

#include "../analyzers/native_analyzers.hpp"
#include "../io/importers.hpp"
#include "../ui/theme.hpp"
#include "../ui/trait_inspector.hpp"
#include "../workspaces/workspaces.hpp"

namespace tvb_gui {
namespace app {

namespace {

bool type_allowed(const std::string& rec_type,
                  const std::vector<std::string>& allowed) {
  if (allowed.empty()) return true;
  for (const auto& a : allowed) {
    if (rec_type.find(a) != std::string::npos || a == rec_type) return true;
  }
  return false;
}

std::string short_type_badge(const std::string& db_type) {
  if (db_type.find("Connectivity") != std::string::npos) return "CONN";
  if (db_type.find("Surface") != std::string::npos) return "SURF";
  if (db_type.find("RegionMapping") != std::string::npos) return "RMAP";
  if (db_type.find("Sensors") != std::string::npos) return "SENS";
  if (db_type.find("Projection") != std::string::npos) return "PROJ";
  if (db_type.find("TimeSeries") != std::string::npos) return "TS  ";
  if (db_type.find("MosaicNetwork") != std::string::npos) return "MOSA";
  if (db_type.find("SimulationBank") != std::string::npos) return "BANK";
  if (db_type.find("AmortizedPosterior") != std::string::npos) return "POST";
  if (db_type.find("Calibration") != std::string::npos) return "CALB";
  if (db_type.find("PosteriorResult") != std::string::npos) return "RES ";
  if (db_type.find("DataTypeGroup") != std::string::npos) return "PSE ";
  if (db_type.find("StructuralMRI") != std::string::npos) return "MRI ";
  return "ANLZ";
}

}  // namespace

void AppContext::toast(const std::string& msg) {
  last_toast = msg;
  log_lines.push_back(msg);
  if (log_lines.size() > 64) log_lines.erase(log_lines.begin());
}

void AppContext::refresh_project_state() {
  if (!dao) return;
  projects = dao->list_projects();
  project_records = dao->list_datatypes(active_project.id);
  provenance_edges = dao->get_provenance_edges(active_project.id);
  catalog_items = io::list_catalog_with_cache_status(dao->storage_root());
  if (!project_records.empty() && selected_tree_idx < 0) {
    selected_tree_idx = 0;
  }
  if (selected_tree_idx >= static_cast<int>(project_records.size())) {
    selected_tree_idx = static_cast<int>(project_records.size()) - 1;
  }
}

void AppContext::select_and_load_gid(const std::string& gid) {
  if (!dao || gid.empty()) return;
  selected_gid = gid;
  auto rec = dao->find_record(gid);
  if (!rec) return;

  const std::string& t = rec->type;
  if (t.find("Connectivity") != std::string::npos) {
    if (auto dt = dao->load_connectivity(gid)) active_conn = *dt;
  } else if (t.find("Surface") != std::string::npos) {
    if (auto dt = dao->load_surface(gid)) active_surf = *dt;
  } else if (t.find("RegionMapping") != std::string::npos) {
    if (auto dt = dao->load_region_mapping(gid)) active_rm = *dt;
  } else if (t.find("Sensors") != std::string::npos) {
    if (auto dt = dao->load_sensors(gid)) active_sensors = *dt;
  } else if (t.find("Projection") != std::string::npos) {
    if (auto dt = dao->load_projection(gid)) active_proj = *dt;
  } else if (t.find("StructuralMRI") != std::string::npos) {
    if (auto dt = dao->load_volume(gid)) active_vol = *dt;
  } else if (t.find("Tracts") != std::string::npos) {
    if (auto dt = dao->load_tracts(gid)) active_tracts = *dt;
  } else if (t.find("TimeSeries") != std::string::npos) {
    if (auto dt = dao->load_timeseries(gid)) {
      active_ts = *dt;
      ts_plot.brush_initialized = false;
    }
  } else if (t.find("MosaicNetwork") != std::string::npos) {
    if (auto dt = dao->load_mosaic(gid)) {
      editing_mosaic = *dt;
      sweep_ui.mosaic_gid = gid;
      sbi_ui.mosaic_gid = gid;
    }
  } else if (t.find("SimulationBank") != std::string::npos) {
    if (auto dt = dao->load_simulation_bank(gid)) {
      active_bank = *dt;
      sbi_ui.bank_gid = gid;
      sbi_ui.cal_bank_gid = gid;
    }
  } else if (t.find("AmortizedPosterior") != std::string::npos) {
    if (auto dt = dao->load_posterior(gid)) {
      active_posterior = *dt;
      sbi_ui.post_gid = gid;
    }
  } else if (t.find("Calibration") != std::string::npos) {
    if (auto dt = dao->load_calibration(gid)) active_calibration = *dt;
  } else if (t.find("PosteriorResult") != std::string::npos) {
    if (auto dt = dao->load_posterior_result(gid)) active_posterior_result = *dt;
  } else if (t.find("DataTypeGroup") != std::string::npos) {
    if (auto dt = dao->load_pse_group(gid)) {
      active_pse = *dt;
      sweep_ui.active_pse_gid = gid;
    }
  } else {
    if (auto dt = dao->load_matrix_analysis(gid)) active_analysis = *dt;
  }
}

void AppContext::generate_synthetic_test_kit() {
  if (!dao) return;
  auto conn = ConnectivityData::make_synthetic_test(8, 0.25);
  auto surf = SurfaceData::make_synthetic_sphere(10, 16, 65.0);

  RegionMappingData rm;
  rm.title = "SyntheticRegionMapping";
  rm.connectivity_gid = conn.gid;
  rm.surface_gid = surf.gid;
  rm.array_data.resize(static_cast<size_t>(surf.number_of_vertices), 0);
  for (int64_t v = 0; v < surf.number_of_vertices; ++v) {
    double best_d2 = 1e30;
    int64_t best_r = 0;
    const double vx = surf.vertices[static_cast<size_t>(v * 3 + 0)];
    const double vy = surf.vertices[static_cast<size_t>(v * 3 + 1)];
    const double vz = surf.vertices[static_cast<size_t>(v * 3 + 2)];
    for (int64_t r = 0; r < conn.number_of_regions; ++r) {
      const double dx = vx - conn.centres[static_cast<size_t>(r * 3 + 0)];
      const double dy = vy - conn.centres[static_cast<size_t>(r * 3 + 1)];
      const double dz = vz - conn.centres[static_cast<size_t>(r * 3 + 2)];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) { best_d2 = d2; best_r = r; }
    }
    rm.array_data[static_cast<size_t>(v)] = best_r;
  }

  SensorsData sens;
  sens.title = "SyntheticEEG_16";
  sens.sensors_type = "EEG";
  for (int k = 0; k < 16; ++k) {
    const double th = (2.0 * 3.1415926535 * k) / 16.0;
    const double ph = (k % 2 == 0) ? 0.85 : 0.45;
    sens.locations.push_back(72.0 * std::sin(ph) * std::cos(th));
    sens.locations.push_back(72.0 * std::sin(ph) * std::sin(th));
    sens.locations.push_back(72.0 * std::cos(ph) + 10.0);
  }
  sens.configure();

  ProjectionMatrixData pm;
  pm.title = "SyntheticProjEEG_16xV";
  pm.projection_type = "projEEG";
  pm.n_sensors = sens.number_of_sensors;
  pm.n_sources = surf.number_of_vertices;
  pm.sources_gid = surf.gid;
  pm.sensors_gid = sens.gid;
  pm.projection_data.resize(static_cast<size_t>(pm.n_sensors * pm.n_sources));
  for (int64_t s = 0; s < pm.n_sensors; ++s) {
    for (int64_t v = 0; v < pm.n_sources; ++v) {
      const double dx = sens.locations[static_cast<size_t>(s * 3 + 0)] - surf.vertices[static_cast<size_t>(v * 3 + 0)];
      const double dy = sens.locations[static_cast<size_t>(s * 3 + 1)] - surf.vertices[static_cast<size_t>(v * 3 + 1)];
      const double dz = sens.locations[static_cast<size_t>(s * 3 + 2)] - surf.vertices[static_cast<size_t>(v * 3 + 2)];
      pm.projection_data[static_cast<size_t>(s * pm.n_sources + v)] =
          1.0 / (100.0 + dx * dx + dy * dy + dz * dz);
    }
  }

  auto mosaic = MosaicConfigData::make_default_for_connectivity(conn, "Generic2dOscillator");

  const int64_t op_id = dao->register_operation(active_project.id, "SyntheticTestKit");
  dao->store_connectivity(active_project.id, conn, op_id);
  dao->store_surface(active_project.id, surf, op_id);
  dao->store_region_mapping(active_project.id, rm, op_id, {conn.gid.str(), surf.gid.str()});
  dao->store_sensors(active_project.id, sens, op_id);
  dao->store_projection(active_project.id, pm, op_id, {surf.gid.str(), sens.gid.str()});
  dao->store_mosaic(active_project.id, mosaic, &conn, op_id, {conn.gid.str()});

  active_conn = conn;
  active_surf = surf;
  active_rm = rm;
  active_sensors = sens;
  active_proj = pm;
  editing_mosaic = mosaic;
  sweep_ui.mosaic_gid = mosaic.gid.str();
  sbi_ui.mosaic_gid = mosaic.gid.str();

  refresh_project_state();
  toast("Generated Synthetic 8-Region Brain Kit + Default Mosaic.");
}

void AppContext::pin_to_sweep(const SweepTargetInfo& st) {
  for (const auto& ex : sweep_ui.pinned_targets) {
    if (ex.key == st.key) return;
  }
  sweep_ui.pinned_targets.push_back(st);
  double lo = st.domain.has_domain ? st.domain.lo : st.default_val * 0.5;
  double hi = st.domain.has_domain ? st.domain.hi : st.default_val * 1.5;
  if (hi <= lo) { lo = st.default_val - 0.5; hi = st.default_val + 0.5; }
  sweep_ui.axis_ranges.push_back({lo, hi, 6.0});
  toast("Pinned [" + st.key + "] to PSE Sweep [F3]");
}

void AppContext::pin_to_prior(const SweepTargetInfo& st) {
  for (const auto& ex : sbi_ui.prior_pins) {
    if (ex.target.key == st.key) return;
  }
  PriorPinItem pin;
  pin.target = st;
  pin.kind_idx = 0;  // BoxUniform
  pin.p0 = st.domain.has_domain ? st.domain.lo : st.default_val * 0.5;
  pin.p1 = st.domain.has_domain ? st.domain.hi : st.default_val * 1.5;
  if (pin.p1 <= pin.p0) { pin.p0 = st.default_val - 0.5; pin.p1 = st.default_val + 0.5; }
  pin.p2 = pin.p0;
  pin.p3 = pin.p1;
  sbi_ui.prior_pins.push_back(std::move(pin));
  toast("Pinned [" + st.key + "] to SBI Prior [F4]");
}

bool AppContext::accept_gid_slot(const char* slot_label,
                                 const std::vector<std::string>& allowed_types,
                                 std::string& inout_gid) {
  bool changed = false;
  std::string cur_desc = "(DROP GID OR PRESS [p])";
  if (!inout_gid.empty()) {
    for (const auto& r : project_records) {
      if (r.gid == inout_gid) {
        cur_desc = r.title + " [" + short_type_badge(r.type) + "] " + r.shape_summary;
        break;
      }
    }
  }

  const auto& pal = ui::active_palette();
  ImGui::PushID(slot_label);
  ImGui::TextColored(pal.text_dim, "%s:", slot_label);
  ImGui::SameLine();
  const std::string btn_lbl = cur_desc + "##slot";
  const bool clicked = ImGui::Button(btn_lbl.c_str(), ImVec2(-36.0f, 0.0f));
  if (clicked && !yanked_gid.empty() && type_allowed(yanked_type, allowed_types)) {
    inout_gid = yanked_gid;
    changed = true;
    select_and_load_gid(inout_gid);
  }
  if (ImGui::BeginDragDropTarget()) {
    if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload("TVB_GID")) {
      const std::string dropped(static_cast<const char*>(payload->Data));
      auto rec = dao ? dao->find_record(dropped) : std::nullopt;
      if (rec && type_allowed(rec->type, allowed_types)) {
        inout_gid = dropped;
        changed = true;
        select_and_load_gid(inout_gid);
      } else {
        toast("Rejected drop: incompatible datatype for " + std::string(slot_label));
      }
    }
    ImGui::EndDragDropTarget();
  }
  if (paste_yanked_this_frame && ImGui::IsItemHovered() &&
      !yanked_gid.empty() && type_allowed(yanked_type, allowed_types)) {
    inout_gid = yanked_gid;
    changed = true;
    select_and_load_gid(inout_gid);
  }
  ImGui::SameLine();
  if (ImGui::SmallButton("CLR")) {
    inout_gid.clear();
    changed = true;
  }
  ImGui::PopID();
  return changed;
}

// ---------------------------------------------------------------------------
// StudioApp
// ---------------------------------------------------------------------------

bool StudioApp::init(const std::string& storage_root, std::string* err) {
  ctx_.dao = std::make_unique<dao::ProjectDao>(storage_root);
  if (!ctx_.dao->open(err)) return false;
  ctx_.active_project = ctx_.dao->ensure_default_project();
  ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
  ctx_.refresh_project_state();
  std::fill(std::begin(dock_built_), std::end(dock_built_), false);
  return true;
}

void StudioApp::shutdown() {
  ctx_.jobs.request_cancel();
  ctx_.jobs.wait();
  ctx_.gl_viewport.shutdown();
  if (ctx_.dao) ctx_.dao->close();
}

void StudioApp::set_workspace(ui::WorkspaceId ws) {
  ctx_.active_workspace = ws;
  ctx_.request_layout_rebuild = true;
}

void StudioApp::handle_dropped_file(const std::string& path) {
  if (!ctx_.dao) return;
  auto res = io::import_file_auto(*ctx_.dao, ctx_.active_project.id, path);
  ctx_.toast(res.message);
  ctx_.refresh_project_state();
  if (res.ok && !res.imported_gids.empty()) {
    ctx_.select_and_load_gid(res.imported_gids.front());
  }
}

void StudioApp::trigger_active_workspace_run() {
  switch (ctx_.active_workspace) {
    case ui::WorkspaceId::Mosaic:
      workspaces::run_mosaic_workspace_primary(ctx_);
      break;
    case ui::WorkspaceId::Sweep:
      workspaces::run_sweep_workspace_primary(ctx_);
      break;
    case ui::WorkspaceId::Sbi:
      workspaces::run_sbi_workspace_primary(ctx_);
      break;
    default:
      break;
  }
}

std::vector<ui::PaletteCommand> StudioApp::build_palette_commands() {
  return {
      {"Nav", "Go to Data & Downloads Workspace", "F1", [this]() { set_workspace(ui::WorkspaceId::Data); }},
      {"Nav", "Go to Mosaic Simulator Workspace", "F2", [this]() { set_workspace(ui::WorkspaceId::Mosaic); }},
      {"Nav", "Go to Parameter Sweep Workspace", "F3", [this]() { set_workspace(ui::WorkspaceId::Sweep); }},
      {"Nav", "Go to SBI / CDE Inference Cockpit", "F4", [this]() { set_workspace(ui::WorkspaceId::Sbi); }},
      {"Nav", "Go to Analyzers Workspace", "Shift+F5", [this]() { set_workspace(ui::WorkspaceId::Analyze); }},
      {"Nav", "Go to 2D/3D Visualization Studio", "F6", [this]() { set_workspace(ui::WorkspaceId::Viz); }},
      {"Data", "Download & Import TVB Starter Pack", "", [this]() {
         ctx_.jobs.launch_download_starter_pack(*ctx_.dao, ctx_.active_project.id);
       }},
      {"Data", "Generate Synthetic 8-Node Brain Kit", "", [this]() { ctx_.generate_synthetic_test_kit(); }},
      {"Data", "Scan & Sync Project Folder (.h5)", "", [this]() {
         int n = ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
         ctx_.refresh_project_state();
         ctx_.toast("Synced " + std::to_string(n) + " H5 file(s).");
       }},
      {"Exec", "Run Active Workspace Simulation / Job", "F5", [this]() { trigger_active_workspace_run(); }},
      {"Exec", "Cancel Active Background Job", "Esc", [this]() { ctx_.jobs.request_cancel(); }},
      {"UI", "Cycle Retro Theme (CRT / Amber / Synthwave)", "Ctrl+T", []() { ui::cycle_theme(); }},
      {"UI", "Reset Current Workspace Dock Layout", "", [this]() { ctx_.request_layout_rebuild = true; }},
      {"Help", "Show Keyboard Shortcuts Matrix", "?", [this]() { show_help_modal_ = true; }},
  };
}

void StudioApp::build_workspace_dock_layout(ui::WorkspaceId ws, unsigned int dockspace_id) {
  const ImVec2 sz = ImGui::GetMainViewport()->WorkSize;
  ImGui::DockBuilderRemoveNode(dockspace_id);
  ImGui::DockBuilderAddNode(dockspace_id, ImGuiDockNodeFlags_DockSpace);
  ImGui::DockBuilderSetNodeSize(dockspace_id, sz);

  ImGuiID left_id = 0, main_id = 0;
  ImGui::DockBuilderSplitNode(dockspace_id, ImGuiDir_Left, 0.24f, &left_id, &main_id);

  ImGuiID tree_id = 0, insp_id = 0;
  ImGui::DockBuilderSplitNode(left_id, ImGuiDir_Down, 0.42f, &insp_id, &tree_id);

  ImGui::DockBuilderDockWindow("PROJECT DATA TREE", tree_id);
  ImGui::DockBuilderDockWindow("NEOTRAITS INSPECTOR", insp_id);
  ImGui::DockBuilderDockWindow("DATA & DOWNLOADS [F1]", main_id);
  ImGui::DockBuilderDockWindow("MOSAIC BUILDER & SIMULATOR [F2]", main_id);
  ImGui::DockBuilderDockWindow("PARAMETER SPACE EXPLORATION [F3]", main_id);
  ImGui::DockBuilderDockWindow("SBI / CDE INFERENCE COCKPIT [F4]", main_id);
  ImGui::DockBuilderDockWindow("NATIVE ANALYZERS [Analyze]", main_id);
  ImGui::DockBuilderDockWindow("3D & 2D VISUALIZATION STUDIO [F6]", main_id);
  ImGui::DockBuilderFinish(dockspace_id);
  dock_built_[static_cast<int>(ws)] = true;
}

void StudioApp::render_top_hud() {
  const auto& pal = ui::active_palette();
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->WorkPos);
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, 38.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 5.0f));
  ImGui::Begin("##top_hud", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar);

  ImGui::TextColored(pal.accent, "TVB-STUDIO");
  ImGui::SameLine();

  ImGui::SetNextItemWidth(140.0f);
  if (ImGui::BeginCombo("##proj_sel", ctx_.active_project.name.c_str())) {
    for (const auto& p : ctx_.projects) {
      if (ImGui::Selectable(p.name.c_str(), p.id == ctx_.active_project.id)) {
        ctx_.active_project = p;
        ctx_.dao->scan_and_sync_project_folder(p.id);
        ctx_.refresh_project_state();
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();

  const char* ws_labels[6] = {
      "F1:DATA", "F2:MOSAIC", "F3:SWEEP", "F4:SBI/CDE", "ANALYZE", "F6:VIZ"};
  for (int i = 0; i < 6; ++i) {
    if (i > 0) ImGui::SameLine();
    const bool active = (static_cast<int>(ctx_.active_workspace) == i);
    if (active) {
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.35f));
      ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    }
    if (ImGui::Button(ws_labels[i])) set_workspace(static_cast<ui::WorkspaceId>(i));
    if (active) ImGui::PopStyleColor(2);
  }

  ImGui::SameLine();
  if (ImGui::SmallButton("GET DATA")) {
    ctx_.jobs.launch_download_starter_pack(*ctx_.dao, ctx_.active_project.id);
  }
  ImGui::SameLine();
  if (ImGui::SmallButton(pal.name)) ui::cycle_theme();
  ImGui::SameLine();
  if (ImGui::SmallButton("?")) show_help_modal_ = !show_help_modal_;
  ImGui::SameLine();

  if (ctx_.jobs.is_busy()) {
    ImGui::SetNextItemWidth(160.0f);
    const std::string ov = ctx_.jobs.status_text();
    ui::draw_stepped_progress_bar(ctx_.jobs.progress_01(), ImVec2(170.0f, 20.0f), ov.c_str());
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.35f));
    if (ImGui::SmallButton("ESC:STOP")) ctx_.jobs.request_cancel();
    ImGui::PopStyleColor();
  } else {
    ui::draw_led_badge("IDLE", pal.accent, true);
  }

  ImGui::End();
  ImGui::PopStyleVar();
}

void StudioApp::render_left_project_tree() {
  const auto& pal = ui::active_palette();
  if (ImGui::Begin("PROJECT DATA TREE")) {
    ImGui::SetNextItemWidth(-70.0f);
    ImGui::InputTextWithHint("##tree_flt", "Filter GID/Type/Title...", tree_filter_buf_, sizeof(tree_filter_buf_));
    ImGui::SameLine();
    if (ImGui::SmallButton("SYNC")) {
      ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
      ctx_.refresh_project_state();
    }

    const std::string flt(tree_filter_buf_);
    ImGui::BeginChild("##dt_list", ImVec2(0, 0), ImGuiChildFlags_Borders);
    for (int i = 0; i < static_cast<int>(ctx_.project_records.size()); ++i) {
      const auto& rec = ctx_.project_records[static_cast<size_t>(i)];
      const std::string badge = short_type_badge(rec.type);
      const std::string line = "[" + badge + "] " + rec.title + " " + rec.shape_summary;
      if (!flt.empty()) {
        std::string hay = line + " " + rec.gid;
        auto it = std::search(hay.begin(), hay.end(), flt.begin(), flt.end(), [](char a, char b) {
          return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        });
        if (it == hay.end()) continue;
      }

      const bool sel = (rec.gid == ctx_.selected_gid);
      const bool yanked = (rec.gid == ctx_.yanked_gid);
      if (yanked) ImGui::PushStyleColor(ImGuiCol_Text, pal.secondary);
      if (ImGui::Selectable((line + "##" + rec.gid).c_str(), sel)) {
        ctx_.selected_tree_idx = i;
        ctx_.select_and_load_gid(rec.gid);
      }
      if (yanked) ImGui::PopStyleColor();

      if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_None)) {
        ImGui::SetDragDropPayload("TVB_GID", rec.gid.c_str(), rec.gid.size() + 1);
        ImGui::TextColored(pal.accent, "DRAG: %s", line.c_str());
        ImGui::EndDragDropSource();
      }
      if (ImGui::BeginPopupContextItem()) {
        if (ImGui::MenuItem("Yank [y]")) {
          ctx_.yanked_gid = rec.gid;
          ctx_.yanked_type = rec.type;
          ctx_.yanked_title = rec.title;
        }
        if (ImGui::MenuItem("Open in VIZ [F6]")) {
          ctx_.select_and_load_gid(rec.gid);
          set_workspace(ui::WorkspaceId::Viz);
        }
        if (rec.type.find("Connectivity") != std::string::npos &&
            ImGui::MenuItem("Create Default Mosaic [F2]")) {
          ctx_.select_and_load_gid(rec.gid);
          if (ctx_.active_conn) {
            ctx_.editing_mosaic = MosaicConfigData::make_default_for_connectivity(*ctx_.active_conn);
            set_workspace(ui::WorkspaceId::Mosaic);
          }
        }
        if (ImGui::MenuItem("Delete Datatype")) {
          ctx_.dao->delete_datatype(ctx_.active_project.id, rec.gid);
          ctx_.refresh_project_state();
          ImGui::EndPopup();
          break;
        }
        ImGui::EndPopup();
      }
    }
    ImGui::EndChild();
  }
  ImGui::End();

  if (ImGui::Begin("NEOTRAITS INSPECTOR")) {
    ui::TraitInspectorCallbacks tcbs;
    tcbs.on_pin_sweep = [this](const TraitAttr& t) {
      SweepTargetInfo st;
      st.key = "conn." + t.name;
      st.description = t.label;
      st.domain = t.domain;
      st.default_val = t.get_num ? t.get_num() : 0.0;
      ctx_.pin_to_sweep(st);
    };
    tcbs.on_pin_prior = [this](const TraitAttr& t) {
      SweepTargetInfo st;
      st.key = "conn." + t.name;
      st.description = t.label;
      st.domain = t.domain;
      st.default_val = t.get_num ? t.get_num() : 0.0;
      ctx_.pin_to_prior(st);
    };

    HasTraits* cur_obj = nullptr;
    if (auto rec = ctx_.dao->find_record(ctx_.selected_gid)) {
      if (rec->type.find("Connectivity") != std::string::npos && ctx_.active_conn) cur_obj = &(*ctx_.active_conn);
      else if (rec->type.find("Surface") != std::string::npos && ctx_.active_surf) cur_obj = &(*ctx_.active_surf);
      else if (rec->type.find("RegionMapping") != std::string::npos && ctx_.active_rm) cur_obj = &(*ctx_.active_rm);
      else if (rec->type.find("Sensors") != std::string::npos && ctx_.active_sensors) cur_obj = &(*ctx_.active_sensors);
      else if (rec->type.find("Projection") != std::string::npos && ctx_.active_proj) cur_obj = &(*ctx_.active_proj);
      else if (rec->type.find("TimeSeries") != std::string::npos && ctx_.active_ts) cur_obj = &(*ctx_.active_ts);
      else if (rec->type.find("MosaicNetwork") != std::string::npos && ctx_.editing_mosaic) cur_obj = &(*ctx_.editing_mosaic);
      else if (rec->type.find("SimulationBank") != std::string::npos && ctx_.active_bank) cur_obj = &(*ctx_.active_bank);
      else if (rec->type.find("AmortizedPosterior") != std::string::npos && ctx_.active_posterior) cur_obj = &(*ctx_.active_posterior);
      else if (rec->type.find("Calibration") != std::string::npos && ctx_.active_calibration) cur_obj = &(*ctx_.active_calibration);
      else if (rec->type.find("PosteriorResult") != std::string::npos && ctx_.active_posterior_result) cur_obj = &(*ctx_.active_posterior_result);
      else if (rec->type.find("DataTypeGroup") != std::string::npos && ctx_.active_pse) cur_obj = &(*ctx_.active_pse);
      else if (ctx_.active_analysis) cur_obj = &(*ctx_.active_analysis);
    }

    if (cur_obj) {
      ui::draw_section_banner("TRAITS", cur_obj->type_name().c_str());
      ui::render_trait_inspector(*cur_obj, tcbs);
    } else {
      ImGui::TextDisabled("Select any datatype in the Project Data Tree.");
    }
  }
  ImGui::End();
}

void StudioApp::render_bottom_status_bar() {
  const auto& pal = ui::active_palette();
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - 26.0f));
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, 26.0f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 3.0f));
  ImGui::Begin("##bot_bar", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoScrollbar);

  const std::string yank_str = ctx_.yanked_gid.empty()
      ? "NONE" : (ctx_.yanked_title + " (" + ctx_.yanked_gid.substr(0, 8) + ")");
  ImGui::TextColored(pal.secondary, "YANK[y/p]: %s", yank_str.c_str());
  ImGui::SameLine(0.0f, 20.0f);
  ImGui::TextColored(pal.accent, "%s", ctx_.last_toast.c_str());
  ImGui::SameLine(vp->WorkSize.x - 290.0f);
  ImGui::TextColored(pal.text_dim, "Ctrl+K/: Cmd  |  F5 Run  |  ? Keys  |  %.0f FPS",
                     ImGui::GetIO().Framerate);
  ImGui::End();
  ImGui::PopStyleVar();
}

void StudioApp::render_frame() {
  // Poll completed background jobs
  auto done = ctx_.jobs.poll_completed();
  for (const auto& ev : done) {
    ctx_.toast(ev.message);
    ctx_.refresh_project_state();
    if (ev.success && !ev.created_gids.empty()) {
      ctx_.select_and_load_gid(ev.created_gids.back());
    }
  }

  // Global keyboard shortcuts
  const bool modal_open = cmd_palette_.is_open() || show_help_modal_;
  const auto kev = ui::poll_global_shortcuts(modal_open);
  ctx_.paste_yanked_this_frame = kev.paste_yanked;

  if (kev.cancel_or_close) {
    if (cmd_palette_.is_open()) cmd_palette_.close();
    else if (show_help_modal_) show_help_modal_ = false;
    else if (ctx_.jobs.is_busy()) ctx_.jobs.request_cancel();
  }
  if (kev.toggle_command_palette) {
    if (cmd_palette_.is_open()) cmd_palette_.close();
    else cmd_palette_.open();
  }
  if (kev.toggle_help_overlay) show_help_modal_ = !show_help_modal_;
  if (kev.switch_workspace) set_workspace(kev.target_workspace);
  if (kev.cycle_theme) ui::cycle_theme();
  if (kev.run_active_job) trigger_active_workspace_run();

  if (kev.tree_move_delta != 0 && !ctx_.project_records.empty()) {
    const int n = static_cast<int>(ctx_.project_records.size());
    ctx_.selected_tree_idx = std::clamp(ctx_.selected_tree_idx + kev.tree_move_delta, 0, n - 1);
    ctx_.select_and_load_gid(ctx_.project_records[static_cast<size_t>(ctx_.selected_tree_idx)].gid);
  }
  if (kev.yank_selected && !ctx_.selected_gid.empty()) {
    if (auto rec = ctx_.dao->find_record(ctx_.selected_gid)) {
      ctx_.yanked_gid = rec->gid;
      ctx_.yanked_type = rec->type;
      ctx_.yanked_title = rec->title;
      ctx_.toast("Yanked [" + rec->title + "] for [p] paste-drop.");
    }
  }
  if (kev.inspect_selected && !ctx_.selected_gid.empty()) {
    ctx_.select_and_load_gid(ctx_.selected_gid);
    set_workspace(ui::WorkspaceId::Viz);
  }

  render_top_hud();

  // Central DockSpace bounded between top HUD (38px) and bottom tracker bar (26px)
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + 38.0f));
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, std::max(100.0f, vp->WorkSize.y - 64.0f)));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
  ImGui::Begin("##main_dockhost", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoDocking);
  ImGui::PopStyleVar();

  dock_id_ = ImGui::GetID("TvbStudioDockSpace");
  ImGui::DockSpace(dock_id_, ImVec2(0, 0), ImGuiDockNodeFlags_None);
  if (ctx_.request_layout_rebuild || !dock_built_[static_cast<int>(ctx_.active_workspace)]) {
    build_workspace_dock_layout(ctx_.active_workspace, dock_id_);
    ctx_.request_layout_rebuild = false;
  }
  ImGui::End();

  render_left_project_tree();

  switch (ctx_.active_workspace) {
    case ui::WorkspaceId::Data: workspaces::render_data_workspace(ctx_); break;
    case ui::WorkspaceId::Mosaic: workspaces::render_mosaic_workspace(ctx_); break;
    case ui::WorkspaceId::Sweep: workspaces::render_sweep_workspace(ctx_); break;
    case ui::WorkspaceId::Sbi: workspaces::render_sbi_workspace(ctx_); break;
    case ui::WorkspaceId::Analyze: workspaces::render_analyze_workspace(ctx_); break;
    case ui::WorkspaceId::Viz: workspaces::render_viz_workspace(ctx_); break;
  }

  render_bottom_status_bar();

  cmd_palette_.render(build_palette_commands());
  ui::render_shortcut_help_modal(&show_help_modal_);
}

}  // namespace app
}  // namespace tvb_gui
