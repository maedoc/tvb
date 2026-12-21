// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "studio_app.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <SDL_opengl.h>
#include <miniz.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>

#include "../analyzers/native_analyzers.hpp"
#include "../copilot/copilot_dispatch.hpp"
#include "../io/importers.hpp"
#include "../ui/queue_panel.hpp"
#include "../ui/telemetry_hud.hpp"
#include "../ui/theme.hpp"
#include "../ui/trait_inspector.hpp"
#include "../workspaces/session_workspace.hpp"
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

void AppContext::push_toast_banner(NoticeSeverity sev, const std::string& title,
                                   const std::string& body, double lifetime_s) {
  ToastBanner b;
  b.id = next_toast_id++;
  b.severity = sev;
  b.title = title;
  b.body = body;
  b.created_at = std::chrono::steady_clock::now();
  b.lifetime_s = lifetime_s;
  toast_banners.push_back(std::move(b));
  if (toast_banners.size() > 16) toast_banners.erase(toast_banners.begin());
  toast(title + ": " + body);
}

void AppContext::refresh_project_state() {
  if (!dao) return;
  workbench.bind_project(dao.get(), active_project.id, &jobs);
  session.bind(&workbench, dao.get(), active_project.id, &jobs);
  projects = dao->list_projects();
  project_summaries = dao->list_project_summaries();
  project_records = dao->list_datatypes(active_project.id);
  saved_sessions = dao->list_sessions(active_project.id);
  provenance_edges = dao->get_provenance_edges(active_project.id);
  cached_total_tvb_bytes = dao->total_tracked_disk_bytes();
  catalog_items = io::list_catalog_with_cache_status(dao->storage_root());
  std::unordered_set<std::string> valid_gids;
  for (const auto& r : project_records) valid_gids.insert(r.gid);
  for (auto it = marked_gids.begin(); it != marked_gids.end();) {
    if (valid_gids.find(*it) == valid_gids.end()) it = marked_gids.erase(it);
    else ++it;
  }
  if (!project_records.empty() && selected_tree_idx < 0) {
    selected_tree_idx = 0;
  }
  if (selected_tree_idx >= static_cast<int>(project_records.size())) {
    selected_tree_idx = static_cast<int>(project_records.size()) - 1;
  }
}

void AppContext::switch_project(const dao::ProjectRecord& proj) {
  if (dao && !session.session_id().empty()) {
    session.save_to_dao();
  }
  active_project = proj;
  selected_gid.clear();
  selected_tree_idx = -1;
  focused_cell_id.clear();
  scroll_to_cell_id.clear();
  yanked_gid.clear();
  yanked_type.clear();
  yanked_title.clear();
  active_subject.clear();
  marked_gids.clear();

  active_conn.reset();
  active_surf.reset();
  active_rm.reset();
  active_sensors.reset();
  active_proj.reset();
  active_vol.reset();
  active_tracts.reset();
  active_ts.reset();
  overlay_ts_b.reset();
  overlay_ts_c.reset();
  editing_mosaic.reset();
  active_bank.reset();
  active_posterior.reset();
  active_calibration.reset();
  active_posterior_result.reset();
  active_analysis.reset();
  active_pse.reset();
  forest_cache.clear();

  active_subnet_idx = 0;
  sweep_ui.mosaic_gid.clear();
  sweep_ui.pinned_targets.clear();
  sweep_ui.axis_ranges.clear();
  sweep_ui.active_pse_gid.clear();

  sbi_ui.mosaic_gid.clear();
  sbi_ui.prior_pins.clear();
  sbi_ui.bank_gid.clear();
  sbi_ui.post_gid.clear();
  sbi_ui.cal_bank_gid.clear();
  sbi_ui.obs_ts_gid.clear();
  sbi_ui.obs_x.clear();
  sbi_ui.ground_truth_theta.clear();

  ts_plot.brush_initialized = false;
  nifti_plot.initialized = false;

  if (dao) {
    dao->scan_and_sync_project_folder(active_project.id);
  }
  refresh_project_state();
  session.bind(&workbench, dao.get(), active_project.id, &jobs);
  std::string lerr;
  if (!session.load_latest_from_dao(&lerr)) {
    session.new_session("TVB Desktop Session");
  }
  const auto cells = session.active_branch_cells();
  if (!cells.empty()) focused_cell_id = cells.back()->id;
  if (dao) saved_sessions = dao->list_sessions(active_project.id);
  toast("Switched project: " + active_project.name);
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
    if (auto dt = dao->load_volume(gid)) {
      active_vol = *dt;
      nifti_plot.initialized = false;
    }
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
  if (st.target == tvb::ir::OverrideTarget::SubnetParam && st.param_idx < 0) {
    toast("Parameter [" + st.key + "] cannot be swept directly.");
    return;
  }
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
  if (st.target == tvb::ir::OverrideTarget::SubnetParam && st.param_idx < 0) {
    toast("Parameter [" + st.key + "] cannot be pinned as an SBI prior.");
    return;
  }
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

uint64_t AppContext::estimate_loaded_cache_bytes() const {
  uint64_t b = 0;
  if (active_conn) {
    b += active_conn->weights.size() * sizeof(double);
    b += active_conn->tract_lengths.size() * sizeof(double);
    b += active_conn->centres.size() * sizeof(double);
  }
  if (active_surf) {
    b += active_surf->vertices.size() * sizeof(double);
    b += active_surf->triangles.size() * sizeof(int64_t);
  }
  if (active_rm) b += active_rm->array_data.size() * sizeof(int64_t);
  if (active_proj) b += active_proj->projection_data.size() * sizeof(double);
  if (active_vol) b += active_vol->voxels.size() * sizeof(float);
  if (active_tracts) {
    b += active_tracts->vertices.size() * sizeof(float);
    b += active_tracts->tract_start_idx.size() * sizeof(uint64_t);
  }
  if (active_ts) b += active_ts->data.size() * sizeof(float);
  if (overlay_ts_b) b += overlay_ts_b->data.size() * sizeof(float);
  if (overlay_ts_c) b += overlay_ts_c->data.size() * sizeof(float);
  if (active_bank) {
    b += active_bank->theta.size() * sizeof(float);
    b += active_bank->features.size() * sizeof(float);
  }
  if (active_posterior) b += active_posterior->tvbn_blob.size();
  if (active_posterior_result) b += active_posterior_result->samples.size() * sizeof(double);
  if (active_analysis) b += active_analysis->array_data.size() * sizeof(double);
  if (active_pse) b += active_pse->metric_values.size() * sizeof(double);
  for (const auto& kv : forest_cache) {
    b += kv.second.samples.size() * sizeof(double);
    b += kv.second.log_prob.size() * sizeof(double);
  }
  return b;
}

uint64_t AppContext::purge_inactive_ram_cache() {
  const uint64_t before = estimate_loaded_cache_bytes();
  auto reset_if = [&](auto& opt) {
    if (opt && opt->gid.str() != selected_gid) opt.reset();
  };
  reset_if(active_conn);
  reset_if(active_surf);
  reset_if(active_rm);
  reset_if(active_sensors);
  reset_if(active_proj);
  reset_if(active_vol);
  reset_if(active_tracts);
  reset_if(active_ts);
  overlay_ts_b.reset();
  overlay_ts_c.reset();
  reset_if(active_bank);
  reset_if(active_calibration);
  reset_if(active_posterior_result);
  reset_if(active_analysis);
  reset_if(active_pse);
  forest_cache.clear();
  if (active_posterior && active_posterior->gid.str() != selected_gid &&
      active_posterior->gid.str() != sbi_ui.post_gid) {
    active_posterior.reset();
  }
  const uint64_t after = estimate_loaded_cache_bytes();
  const uint64_t freed = (before > after) ? (before - after) : 0ULL;
  toast("Purged inactive RAM cache (" + core::format_bytes(freed) + " freed).");
  return freed;
}

std::vector<std::string> AppContext::resolve_cohort_timeseries_gids() const {
  std::vector<std::string> out;
  for (const auto& r : project_records) {
    if (r.type.find("TimeSeries") != std::string::npos &&
        marked_gids.find(r.gid) != marked_gids.end()) {
      out.push_back(r.gid);
    }
  }
  if (!out.empty()) return out;

  if (!active_subject.empty()) {
    for (const auto& r : project_records) {
      if (r.type.find("TimeSeries") != std::string::npos && r.subject == active_subject) {
        out.push_back(r.gid);
      }
    }
    if (!out.empty()) return out;
  }

  for (const auto& r : project_records) {
    if (r.type.find("TimeSeries") != std::string::npos) out.push_back(r.gid);
  }
  return out;
}

void AppContext::focus_subject(const std::string& subj) {
  active_subject = subj;
  if (subj.empty()) {
    toast("Cleared active cohort subject focus.");
    return;
  }
  std::string conn_g, mosaic_g, ts_g, post_g;
  for (const auto& r : project_records) {
    if (r.subject != subj) continue;
    if (r.type.find("Connectivity") != std::string::npos) conn_g = r.gid;
    else if (r.type.find("MosaicNetwork") != std::string::npos) mosaic_g = r.gid;
    else if (r.type.find("TimeSeries") != std::string::npos) ts_g = r.gid;
    else if (r.type.find("PosteriorResult") != std::string::npos) post_g = r.gid;
  }
  if (!conn_g.empty()) select_and_load_gid(conn_g);
  if (!mosaic_g.empty()) select_and_load_gid(mosaic_g);
  if (!ts_g.empty()) select_and_load_gid(ts_g);
  if (!post_g.empty()) select_and_load_gid(post_g);
  toast("Focused subject: " + subj);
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

bool StudioApp::init(const StudioInitOptions& opts, std::string* err) {
  ctx_.dao = std::make_unique<dao::ProjectDao>(opts.storage_root);
  if (!ctx_.dao->open(err)) return false;
  ctx_.active_project = ctx_.dao->ensure_default_project();
  ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
  ctx_.workbench.bind_project(ctx_.dao.get(), ctx_.active_project.id, &ctx_.jobs);
  ctx_.session.bind(&ctx_.workbench, ctx_.dao.get(), ctx_.active_project.id, &ctx_.jobs);
  ctx_.focused_cell_id.clear();
  ctx_.scroll_to_cell_id.clear();
  ctx_.show_sessions_popup = false;
  ctx_.focus_composer_requested = false;

  if (!opts.initial_file.empty()) {
    if (!ctx_.session.load_from_file(opts.initial_file, err)) return false;
    ctx_.toast("Loaded session file: " + opts.initial_file);
  } else if (!opts.continue_hash.empty()) {
    if (!ctx_.session.load_from_dao(opts.continue_hash, err)) return false;
    ctx_.toast("Resumed session #" + ctx_.session.session_id());
  } else if (opts.continue_latest) {
    std::string lerr;
    if (ctx_.session.load_latest_from_dao(&lerr)) {
      ctx_.toast("Resumed latest session #" + ctx_.session.session_id());
    } else {
      ctx_.session.new_session(opts.session_title);
      ctx_.toast("Started fresh session #" + ctx_.session.session_id());
    }
  } else {
    ctx_.session.new_session(opts.session_title);
  }

  if (!opts.initial_workflow.empty()) {
    if (ctx_.workbench.find_workflow(opts.initial_workflow)) {
      const auto ids = ctx_.session.add_workflow(opts.initial_workflow, "", /*auto_run=*/true);
      if (!ids.empty()) ctx_.focused_cell_id = ids.back();
      ctx_.toast("Expanded workflow: " + opts.initial_workflow);
    } else if (ctx_.workbench.find_tool(opts.initial_workflow)) {
      const auto id = ctx_.session.add_cell(opts.initial_workflow, nlohmann::json::object(), "", /*auto_run=*/true);
      if (!id.empty()) ctx_.focused_cell_id = id;
      ctx_.toast("Added tool: " + opts.initial_workflow);
    }
  }

  ctx_.refresh_project_state();
  if (ctx_.focused_cell_id.empty()) {
    const auto cells = ctx_.session.active_branch_cells();
    if (!cells.empty()) ctx_.focused_cell_id = cells.back()->id;
  }
  if (ctx_.interactive_gui) {
    std::string cerr;
    copilot_.start(opts.storage_root, "gui", ctx_.session.session_id(), 0, nullptr, &cerr);
  }
  std::fill(std::begin(dock_built_), std::end(dock_built_), false);
  return true;
}

bool StudioApp::init(const std::string& storage_root, std::string* err) {
  StudioInitOptions opts;
  opts.storage_root = storage_root;
  return init(opts, err);
}

bool StudioApp::save_session(std::string* err) const {
  if (!ctx_.dao) return false;
  return ctx_.session.save_to_dao(err);
}

bool StudioApp::has_active_work() const {
  return ctx_.jobs.is_busy() || ctx_.session.running_or_queued_count() > 0u;
}

void StudioApp::shutdown() {
  if (pending_snapshot_ && pending_snapshot_->deferred) {
    pending_snapshot_->deferred->send({{"ok", false}, {"error", "App shutting down."}});
    pending_snapshot_.reset();
  }
  copilot_.stop();
  ctx_.jobs.cancel_all();
  ctx_.jobs.wait();
  ctx_.session.poll_async_completions();
  ctx_.session.save_to_dao();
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
      {"HUD", "Toggle Interactive Training Missions", "F8", [this]() { ctx_.tutorial.open = !ctx_.tutorial.open; }},
      {"HUD", "Toggle System Telemetry HUD (CPU/RAM/Disk)", "F7", [this]() { ctx_.show_telemetry_panel = !ctx_.show_telemetry_panel; }},
      {"HUD", "Toggle CRT Scanlines & Corner Reticle", "Ctrl+Shift+T", []() { ui::toggle_crt_overlay(); }},
      {"HUD", "Cycle Project Tree Grouping (Flat/Subj/Type/Tag)", "Ctrl+G", [this]() {
         ctx_.tree_group_mode = static_cast<AppContext::TreeGroupMode>((static_cast<int>(ctx_.tree_group_mode) + 1) % 4);
       }},
      {"Data", "Download & Import TVB Starter Pack", "", [this]() {
         ctx_.jobs.launch_download_starter_pack(*ctx_.dao, ctx_.active_project.id);
       }},
      {"Data", "Generate Synthetic 8-Node Brain Kit", "", [this]() { ctx_.generate_synthetic_test_kit(); }},
      {"Cohort", "Generate 4-Subject Synthetic Cohort", "", [this]() {
         ctx_.jobs.launch_synthetic_cohort_generation(*ctx_.dao, ctx_.active_project.id, 4, "");
       }},
      {"Cohort", "Open Projects & Cohort Matrix Tab", "", [this]() {
         ctx_.data_subtab = 1;
         set_workspace(ui::WorkspaceId::Data);
       }},
      {"Sys", "Purge Inactive In-RAM Datatype Cache", "", [this]() { ctx_.purge_inactive_ram_cache(); }},
      {"Data", "Scan & Sync Project Folder (.h5)", "", [this]() {
         int n = ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
         ctx_.refresh_project_state();
         ctx_.toast("Synced " + std::to_string(n) + " H5 file(s).");
       }},
      {"Exec", "Run Active Workspace Simulation / Job", "F5", [this]() { trigger_active_workspace_run(); }},
      {"Exec", "Open Work Queue & ETA Panel", "F9", [this]() { ctx_.show_queue_panel = !ctx_.show_queue_panel; }},
      {"Exec", "Cancel Active Background Job", "Esc", [this]() { ctx_.jobs.request_cancel(); }},
      {"Exec", "Stop All Active & Queued Jobs", "", [this]() { ctx_.jobs.cancel_all(); }},
      {"UI", "Cycle Retro Theme (CRT / Amber / Synthwave / Borland)", "Ctrl+T", []() { ui::cycle_theme(); }},
      {"UI", "Reset Current Workspace Dock Layout", "", [this]() { ctx_.request_layout_rebuild = true; }},
      {"Help", "Show Keyboard Shortcuts Matrix", "?", [this]() { show_help_modal_ = !show_help_modal_; }},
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
  std::optional<dao::ProjectRecord> pending_switch_proj;
  if (ImGui::BeginCombo("##proj_sel", ctx_.active_project.name.c_str())) {
    for (const auto& p : ctx_.projects) {
      if (ImGui::Selectable(p.name.c_str(), p.id == ctx_.active_project.id)) {
        if (p.id != ctx_.active_project.id) {
          pending_switch_proj = p;
        }
      }
    }
    ImGui::EndCombo();
  }
  if (pending_switch_proj) {
    ctx_.switch_project(*pending_switch_proj);
  }
  ImGui::SameLine();

  const std::optional<ui::WorkspaceId> tut_target = ui::tutorial_target_workspace(ctx_);
  const char* ws_labels[6] = {
      "F1:DATA", "F2:MOSAIC", "F3:SWEEP", "F4:SBI/CDE", "ANALYZE", "F6:VIZ"};
  for (int i = 0; i < 6; ++i) {
    if (i > 0) ImGui::SameLine();
    const bool active = (static_cast<int>(ctx_.active_workspace) == i);
    const bool tut_hl = tut_target.has_value() && static_cast<int>(*tut_target) == i;
    if (active) {
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.35f));
      ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    } else if (tut_hl) {
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.22f));
      ImGui::PushStyleColor(ImGuiCol_Border, pal.secondary);
    }
    if (ImGui::Button(ws_labels[i])) set_workspace(static_cast<ui::WorkspaceId>(i));
    if (active || tut_hl) ImGui::PopStyleColor(2);
  }

  if (!ctx_.active_subject.empty()) {
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.25f));
    const std::string sb = "SUBJ:" + ctx_.active_subject + " [x]";
    if (ImGui::SmallButton(sb.c_str())) ctx_.active_subject.clear();
    ImGui::PopStyleColor();
  }

  ImGui::SameLine();
  if (ImGui::SmallButton("GET DATA")) {
    ctx_.jobs.launch_download_starter_pack(*ctx_.dao, ctx_.active_project.id);
  }
  ImGui::SameLine();
  if (ctx_.tutorial.open) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.35f));
  if (ImGui::SmallButton("MISSIONS")) ctx_.tutorial.open = !ctx_.tutorial.open;
  if (ctx_.tutorial.open) ImGui::PopStyleColor();

  if (copilot_.is_running() && copilot_.client_recently_active(15.0)) {
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.35f));
    ImGui::SmallButton("COPILOT");
    ImGui::PopStyleColor();
  }

  ImGui::SameLine();
  if (ctx_.show_telemetry_panel) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.32f));
  if (ImGui::SmallButton("SYS")) ctx_.show_telemetry_panel = !ctx_.show_telemetry_panel;
  if (ctx_.show_telemetry_panel) ImGui::PopStyleColor();

  ImGui::SameLine();
  {
    const auto qsnap = ctx_.jobs.queue_snapshot();
    const size_t n_pend = (qsnap.has_active ? 1u : 0u) + qsnap.queued.size();
    std::string qbtn = "Q:" + std::to_string(n_pend);
    if (n_pend > 0 && qsnap.total_eta_s >= 0.0) {
      qbtn += " ~" + format_duration_short(qsnap.total_eta_s);
      if (qsnap.total_eta_partial) qbtn += "+";
    }
    const bool hl = ctx_.show_queue_panel || n_pend > 0;
    if (hl) {
      const ImVec4 c = (n_pend > 0) ? pal.secondary : pal.accent;
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(c.x, c.y, c.z, 0.32f));
    }
    if (ImGui::SmallButton(qbtn.c_str())) ctx_.show_queue_panel = !ctx_.show_queue_panel;
    if (hl) ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Toggle Work Queue & ETA panel [F9 / Ctrl+J]");
    }
  }

  ImGui::SameLine();
  if (ui::crt_overlay_enabled()) ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
  if (ImGui::SmallButton("CRT")) ui::toggle_crt_overlay();
  if (ui::crt_overlay_enabled()) ImGui::PopStyleColor();

  ImGui::SameLine();
  if (ImGui::SmallButton(pal.name)) ui::cycle_theme();
  ImGui::SameLine();
  if (ImGui::SmallButton("?")) show_help_modal_ = !show_help_modal_;
  ImGui::SameLine();

  if (ctx_.jobs.is_busy()) {
    const std::string ov = ctx_.jobs.status_text();
    ui::draw_stepped_progress_bar(ctx_.jobs.progress_01(), ImVec2(150.0f, 20.0f), ov.c_str());
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.35f));
    if (ImGui::SmallButton("STOP")) ctx_.jobs.request_cancel();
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
    ImGui::SetNextItemWidth(-60.0f);
    ImGui::InputTextWithHint("##tree_flt", "Filter Subj/GID/Type/Title...", tree_filter_buf_, sizeof(tree_filter_buf_));
    ImGui::SameLine();
    if (ImGui::SmallButton("SYNC")) {
      ctx_.dao->scan_and_sync_project_folder(ctx_.active_project.id);
      ctx_.refresh_project_state();
    }

    const char* g_labels[4] = {"FLAT", "SUBJ", "TYPE", "TAG"};
    for (int g = 0; g < 4; ++g) {
      if (g > 0) ImGui::SameLine();
      const bool act = (static_cast<int>(ctx_.tree_group_mode) == g);
      if (act) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
      if (ImGui::SmallButton(g_labels[g])) {
        ctx_.tree_group_mode = static_cast<AppContext::TreeGroupMode>(g);
      }
      if (act) ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    ImGui::TextColored(ctx_.marked_gids.empty() ? pal.text_dim : pal.secondary,
                       "MK:%zu", ctx_.marked_gids.size());

    const std::string flt(tree_filter_buf_);
    std::vector<int> filtered_indices;
    filtered_indices.reserve(ctx_.project_records.size());
    for (int i = 0; i < static_cast<int>(ctx_.project_records.size()); ++i) {
      const auto& rec = ctx_.project_records[static_cast<size_t>(i)];
      if (!flt.empty()) {
        const std::string hay =
            short_type_badge(rec.type) + " " + rec.title + " " + rec.subject + " " +
            rec.user_tags[0] + " " + rec.shape_summary + " " + rec.gid;
        auto it = std::search(hay.begin(), hay.end(), flt.begin(), flt.end(), [](char a, char b) {
          return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
        });
        if (it == hay.end()) continue;
      }
      filtered_indices.push_back(i);
    }

    ImGui::SameLine();
    if (ImGui::SmallButton("ALL")) {
      for (int idx : filtered_indices) {
        ctx_.marked_gids.insert(ctx_.project_records[static_cast<size_t>(idx)].gid);
      }
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("CLR")) ctx_.marked_gids.clear();

    bool tree_deleted = false;
    bool pending_tree_refresh = false;
    std::string pending_delete_gid;
    auto render_tree_row = [&](int i) {
      const auto& rec = ctx_.project_records[static_cast<size_t>(i)];
      const std::string badge = short_type_badge(rec.type);
      const bool sel = (rec.gid == ctx_.selected_gid);
      const bool yanked = (rec.gid == ctx_.yanked_gid);
      const bool marked = (ctx_.marked_gids.find(rec.gid) != ctx_.marked_gids.end());

      std::string prefix;
      if (marked) prefix += "* ";
      if (rec.is_linked) prefix += "[LNK] ";
      if (!rec.subject.empty() && rec.subject != "John Doe" &&
          ctx_.tree_group_mode != AppContext::TreeGroupMode::BySubject) {
        prefix += "{" + rec.subject + "} ";
      }
      const std::string line = prefix + "[" + badge + "] " + rec.title + " " + rec.shape_summary;

      if (yanked || marked) ImGui::PushStyleColor(ImGuiCol_Text, yanked ? pal.accent : pal.secondary);
      if (ImGui::Selectable((line + "##" + rec.gid).c_str(), sel)) {
        ctx_.selected_tree_idx = i;
        ctx_.select_and_load_gid(rec.gid);
      }
      if (yanked || marked) ImGui::PopStyleColor();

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
        if (ImGui::MenuItem(marked ? "Unmark Cohort [m]" : "Mark Cohort [m]")) {
          if (marked) ctx_.marked_gids.erase(rec.gid);
          else ctx_.marked_gids.insert(rec.gid);
        }
        if (!rec.subject.empty() && rec.subject != "John Doe" &&
            ImGui::MenuItem("Focus Subject")) {
          ctx_.focus_subject(rec.subject);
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
            ctx_.editing_mosaic->subject = ctx_.active_conn->subject;
            ctx_.editing_mosaic->user_tags = ctx_.active_conn->user_tags;
            set_workspace(ui::WorkspaceId::Mosaic);
          }
        }
        if (ctx_.projects.size() > 1 && ImGui::BeginMenu("Link to Project")) {
          int64_t link_proj_id = -1;
          std::string link_proj_name;
          for (const auto& pr : ctx_.projects) {
            if (pr.id == ctx_.active_project.id) continue;
            if (ImGui::MenuItem(pr.name.c_str())) {
              link_proj_id = pr.id;
              link_proj_name = pr.name;
            }
          }
          ImGui::EndMenu();
          if (link_proj_id >= 0) {
            const std::string rec_gid = rec.gid;
            const std::string rec_title = rec.title;
            std::string err;
            if (ctx_.dao->link_datatype_to_project(rec_gid, link_proj_id, &err)) {
              pending_tree_refresh = true;
              ctx_.toast("Linked [" + rec_title + "] -> " + link_proj_name);
            } else {
              ctx_.toast("Link failed: " + err);
            }
          }
        }
        if (ImGui::MenuItem(rec.is_linked ? "Unlink from Project" : "Delete Datatype")) {
          pending_delete_gid = rec.gid;
          tree_deleted = true;
          ImGui::EndPopup();
          return;
        }
        ImGui::EndPopup();
      }
    };

    ImGui::BeginChild("##dt_list", ImVec2(0, 0), ImGuiChildFlags_Borders);
    if (ctx_.tree_group_mode == AppContext::TreeGroupMode::Flat) {
      ImGuiListClipper clipper;
      clipper.Begin(static_cast<int>(filtered_indices.size()));
      while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
          if (tree_deleted) break;
          render_tree_row(filtered_indices[static_cast<size_t>(row)]);
        }
      }
    } else {
      struct GroupBucket {
        std::vector<int> indices;
        int64_t bytes = 0;
      };
      std::map<std::string, GroupBucket> groups;
      for (int idx : filtered_indices) {
        const auto& rec = ctx_.project_records[static_cast<size_t>(idx)];
        std::string gkey;
        if (ctx_.tree_group_mode == AppContext::TreeGroupMode::BySubject) {
          gkey = rec.subject.empty() ? "John Doe" : rec.subject;
        } else if (ctx_.tree_group_mode == AppContext::TreeGroupMode::ByType) {
          gkey = short_type_badge(rec.type) + " // " + rec.type;
        } else {
          gkey = rec.user_tags[0].empty() ? "(UNTAGGED)" : rec.user_tags[0];
        }
        auto& bk = groups[gkey];
        bk.indices.push_back(idx);
        bk.bytes += std::max<int64_t>(0, rec.disk_size);
      }

      for (const auto& [gkey, bk] : groups) {
        if (tree_deleted) break;
        ImGui::PushID(gkey.c_str());
        char hdr[160];
        std::snprintf(hdr, sizeof(hdr), "%s (%zu, %s)", gkey.c_str(), bk.indices.size(),
                      core::format_bytes(static_cast<uint64_t>(bk.bytes)).c_str());
        const ImGuiTreeNodeFlags tflags =
            ImGuiTreeNodeFlags_AllowOverlap | ImGuiTreeNodeFlags_DefaultOpen;
        const bool open = ImGui::TreeNodeEx(hdr, tflags);
        ImGui::SameLine();
        if (ImGui::SmallButton("MK")) {
          for (int idx : bk.indices) {
            ctx_.marked_gids.insert(ctx_.project_records[static_cast<size_t>(idx)].gid);
          }
        }
        if (ctx_.tree_group_mode == AppContext::TreeGroupMode::BySubject) {
          ImGui::SameLine();
          if (ImGui::SmallButton("FOC")) ctx_.focus_subject(gkey);
        }
        if (open) {
          for (int idx : bk.indices) {
            if (tree_deleted) break;
            render_tree_row(idx);
          }
          ImGui::TreePop();
        }
        ImGui::PopID();
      }
    }
    ImGui::EndChild();
    if (!pending_delete_gid.empty()) {
      ctx_.dao->delete_datatype(ctx_.active_project.id, pending_delete_gid);
      if (ctx_.selected_gid == pending_delete_gid) ctx_.selected_gid.clear();
      pending_tree_refresh = true;
    }
    if (pending_tree_refresh) {
      ctx_.refresh_project_state();
    }
  }
  ImGui::End();

  if (ImGui::Begin("NEOTRAITS INSPECTOR")) {
    ui::TraitInspectorCallbacks tcbs;
    auto resolve_trait_target = [&](const TraitAttr& t) -> std::optional<SweepTargetInfo> {
      if (!t.sweepable) return std::nullopt;
      if (ctx_.editing_mosaic) {
        const auto avail = ctx_.editing_mosaic->available_sweep_params();
        for (const auto& st : avail) {
          if (st.key == t.name || st.description == t.label) return st;
        }
      }
      return std::nullopt;
    };
    tcbs.on_pin_sweep = [&](const TraitAttr& t) {
      if (auto st = resolve_trait_target(t)) {
        ctx_.pin_to_sweep(*st);
      } else {
        ctx_.toast("Trait [" + t.name + "] is not directly sweepable by the SIMD runner (pin Mosaic parameters in F2:MOSAIC).");
      }
    };
    tcbs.on_pin_prior = [&](const TraitAttr& t) {
      if (auto st = resolve_trait_target(t)) {
        ctx_.pin_to_prior(*st);
      } else {
        ctx_.toast("Trait [" + t.name + "] is not directly sweepable as an SBI prior (pin Mosaic parameters in F2:MOSAIC).");
      }
    };

    HasTraits* cur_obj = nullptr;
    auto rec_opt = ctx_.dao->find_record(ctx_.selected_gid);
    if (rec_opt) {
      const auto& rec = *rec_opt;
      if (rec.type.find("Connectivity") != std::string::npos && ctx_.active_conn) cur_obj = &(*ctx_.active_conn);
      else if (rec.type.find("Surface") != std::string::npos && ctx_.active_surf) cur_obj = &(*ctx_.active_surf);
      else if (rec.type.find("RegionMapping") != std::string::npos && ctx_.active_rm) cur_obj = &(*ctx_.active_rm);
      else if (rec.type.find("Sensors") != std::string::npos && ctx_.active_sensors) cur_obj = &(*ctx_.active_sensors);
      else if (rec.type.find("Projection") != std::string::npos && ctx_.active_proj) cur_obj = &(*ctx_.active_proj);
      else if (rec.type.find("StructuralMRI") != std::string::npos && ctx_.active_vol) cur_obj = &(*ctx_.active_vol);
      else if (rec.type.find("Tracts") != std::string::npos && ctx_.active_tracts) cur_obj = &(*ctx_.active_tracts);
      else if (rec.type.find("TimeSeries") != std::string::npos && ctx_.active_ts) cur_obj = &(*ctx_.active_ts);
      else if (rec.type.find("MosaicNetwork") != std::string::npos && ctx_.editing_mosaic) cur_obj = &(*ctx_.editing_mosaic);
      else if (rec.type.find("SimulationBank") != std::string::npos && ctx_.active_bank) cur_obj = &(*ctx_.active_bank);
      else if (rec.type.find("AmortizedPosterior") != std::string::npos && ctx_.active_posterior) cur_obj = &(*ctx_.active_posterior);
      else if (rec.type.find("Calibration") != std::string::npos && ctx_.active_calibration) cur_obj = &(*ctx_.active_calibration);
      else if (rec.type.find("PosteriorResult") != std::string::npos && ctx_.active_posterior_result) cur_obj = &(*ctx_.active_posterior_result);
      else if (rec.type.find("DataTypeGroup") != std::string::npos && ctx_.active_pse) cur_obj = &(*ctx_.active_pse);
      else if (ctx_.active_analysis) cur_obj = &(*ctx_.active_analysis);

      static std::string last_meta_gid;
      static std::string last_meta_subj;
      static std::string last_meta_tag;
      static std::string last_meta_state;
      static char meta_subj[128]{};
      static char meta_tag[64]{};
      static char meta_state[64]{};
      if (last_meta_gid != rec.gid || last_meta_subj != rec.subject ||
          last_meta_tag != rec.user_tags[0] || last_meta_state != rec.state) {
        std::snprintf(meta_subj, sizeof(meta_subj), "%s", rec.subject.c_str());
        std::snprintf(meta_tag, sizeof(meta_tag), "%s", rec.user_tags[0].c_str());
        std::snprintf(meta_state, sizeof(meta_state), "%s", rec.state.c_str());
        last_meta_gid = rec.gid;
        last_meta_subj = rec.subject;
        last_meta_tag = rec.user_tags[0];
        last_meta_state = rec.state;
      }

      ui::draw_section_banner("META", "Subject & Cohort Tags");
      ImGui::SetNextItemWidth(105.0f); ImGui::InputTextWithHint("Subj", "sub-01", meta_subj, sizeof(meta_subj));
      ImGui::SameLine();
      ImGui::SetNextItemWidth(75.0f); ImGui::InputTextWithHint("Tag", "CTRL", meta_tag, sizeof(meta_tag));
      ImGui::SetNextItemWidth(105.0f); ImGui::InputTextWithHint("State", "RAW_DATA", meta_state, sizeof(meta_state));
      ImGui::SameLine();
      if (ImGui::SmallButton("SAVE META")) {
        auto tags = rec.user_tags;
        tags[0] = meta_tag;
        const std::string title_val = cur_obj ? cur_obj->title : rec.title;
        if (ctx_.dao->update_datatype_metadata(rec.gid, title_val, meta_subj, meta_state, tags)) {
          if (cur_obj) {
            cur_obj->subject = meta_subj;
            cur_obj->state = meta_state;
            cur_obj->user_tags = tags;
          }
          ctx_.refresh_project_state();
          ctx_.toast("Updated metadata for " + rec.title);
        }
      }
      ImGui::Separator();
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
  ImGui::SameLine(0.0f, 16.0f);
  ImGui::TextColored(pal.accent, "%s", ctx_.last_toast.c_str());
  ImGui::SameLine(std::max(440.0f, vp->WorkSize.x - 535.0f));
  ui::render_status_bar_telemetry_strip(ctx_.resource_monitor, &ctx_.show_telemetry_panel);
  ImGui::SameLine();
  ImGui::TextColored(pal.text_dim, " | %.0f FPS | F7 Sys | F8 Miss | F9 Q | ?",
                     ImGui::GetIO().Framerate);
  ImGui::End();
  ImGui::PopStyleVar();
}

void StudioApp::request_quit() {
  if (has_active_work()) {
    show_quit_modal_ = true;
  } else {
    should_quit_ = true;
  }
}

void StudioApp::capture_pending_gl_snapshot(int fb_w, int fb_h, bool from_fbo) {
  if (!pending_snapshot_ || !pending_snapshot_->deferred) return;
  auto snap = std::move(*pending_snapshot_);
  pending_snapshot_.reset();
  if (fb_w <= 0 || fb_h <= 0) {
    snap.deferred->send({{"ok", false}, {"error", "Invalid framebuffer dimensions."}});
    return;
  }
  const size_t row_bytes = static_cast<size_t>(fb_w) * 4u;
  std::vector<uint8_t> raw(row_bytes * static_cast<size_t>(fb_h));
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadBuffer(from_fbo ? GL_COLOR_ATTACHMENT0 : GL_BACK);
  glReadPixels(0, 0, fb_w, fb_h, GL_RGBA, GL_UNSIGNED_BYTE, raw.data());
  // Flip vertically from OpenGL bottom-left to PNG top-left
  std::vector<uint8_t> flipped(raw.size());
  for (int y = 0; y < fb_h; ++y) {
    std::memcpy(flipped.data() + static_cast<size_t>(y) * row_bytes,
                raw.data() + static_cast<size_t>(fb_h - 1 - y) * row_bytes,
                row_bytes);
  }
  size_t png_len = 0;
  void* png_buf = tdefl_write_image_to_png_file_in_memory_ex(
      flipped.data(), fb_w, fb_h, 4, &png_len, MZ_DEFAULT_LEVEL, MZ_FALSE);
  if (!png_buf || png_len == 0) {
    if (png_buf) mz_free(png_buf);
    snap.deferred->send({{"ok", false}, {"error", "PNG encoding failed."}});
    return;
  }
  std::string out_path = snap.output_path;
  if (out_path.empty() && ctx_.dao) {
    std::error_code ec;
    const auto dir = std::filesystem::path(ctx_.dao->storage_root()) / "snapshots";
    std::filesystem::create_directories(dir, ec);
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    out_path = (dir / ("gui_" + std::to_string(ts) + ".png")).string();
  }
  if (!out_path.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      mz_free(png_buf);
      snap.deferred->send({{"ok", false}, {"error", "Failed to open snapshot output path: " + out_path}});
      return;
    }
    ofs.write(reinterpret_cast<const char*>(png_buf), static_cast<std::streamsize>(png_len));
    ofs.flush();
    if (!ofs.good()) {
      mz_free(png_buf);
      snap.deferred->send({{"ok", false}, {"error", "Failed to write snapshot output path: " + out_path}});
      return;
    }
  }
  const std::string b64 =
      copilot::base64_encode(static_cast<const uint8_t*>(png_buf), png_len);
  mz_free(png_buf);
  snap.deferred->send({
      {"ok", true},
      {"result",
       {
           {"surface", "gui"},
           {"path", out_path},
           {"width", fb_w},
           {"height", fb_h},
           {"base64_png", b64},
       }},
  });
}

void StudioApp::render_frame() {
  // Drain live MCP copilot RPCs safely on the GUI main thread.
  if (!ctx_.focused_cell_id.empty() && !ctx_.session.find_cell(ctx_.focused_cell_id)) {
    const auto cells = ctx_.session.active_branch_cells();
    ctx_.focused_cell_id = cells.empty() ? std::string() : cells.back()->id;
  }
  if (copilot_.is_running()) {
    copilot_.update_session_id(ctx_.session.session_id());
    copilot::SurfaceCopilotHooks hooks;
    hooks.surface = "gui";
    hooks.storage_root = ctx_.dao ? ctx_.dao->storage_root() : "";
    hooks.project_id = ctx_.active_project.id;
    hooks.project_name = ctx_.active_project.name;
    hooks.dao = ctx_.dao.get();
    hooks.jobs = &ctx_.jobs;
    hooks.wb = &ctx_.workbench;
    hooks.session = &ctx_.session;
    hooks.get_focused_cell_id = [this]() { return ctx_.focused_cell_id; };
    hooks.get_active_workspace = [this]() -> std::string {
      (void)this;
      return "session";
    };
    hooks.on_project_dirty = [this]() { ctx_.refresh_project_state(); };
    hooks.on_toast = [this](const std::string& m) { ctx_.toast(m); };
    hooks.on_ui_focus = [this](const nlohmann::json& p) {
      if (p.contains("focus_cell_id") && p["focus_cell_id"].is_string()) {
        const std::string cid = p["focus_cell_id"].get<std::string>();
        if (!cid.empty()) {
          ctx_.focused_cell_id = cid;
          ctx_.scroll_to_cell_id = cid;
          if (p.contains("active_scene_idx") && p["active_scene_idx"].is_number_integer()) {
            if (auto* cell = ctx_.session.find_cell_mut(cid)) {
              const int max_idx = std::max(0, static_cast<int>(cell->scenes.size()) - 1);
              cell->active_scene_idx = std::clamp(p["active_scene_idx"].get<int>(), 0, max_idx);
            }
          }
        }
      }
      if (p.contains("workspace") && p["workspace"].is_string()) {
        std::string ws = p["workspace"].get<std::string>();
        std::transform(ws.begin(), ws.end(), ws.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ws == "session" || ws == "viz") set_workspace(ui::WorkspaceId::Viz);
        else if (ws == "data") set_workspace(ui::WorkspaceId::Data);
        else if (ws == "mosaic") set_workspace(ui::WorkspaceId::Mosaic);
        else if (ws == "sweep") set_workspace(ui::WorkspaceId::Sweep);
        else if (ws == "sbi") set_workspace(ui::WorkspaceId::Sbi);
        else if (ws == "analyze") set_workspace(ui::WorkspaceId::Analyze);
      }
      if (p.contains("show_left_sidebar") && p["show_left_sidebar"].is_boolean()) {
        ctx_.show_left_sidebar = p["show_left_sidebar"].get<bool>();
      }
      if (p.contains("show_right_sidebar") && p["show_right_sidebar"].is_boolean()) {
        ctx_.show_right_sidebar = p["show_right_sidebar"].get<bool>();
      }
      if (p.contains("show_queue") && p["show_queue"].is_boolean()) {
        ctx_.show_queue_panel = p["show_queue"].get<bool>();
      }
      if (p.value("quit", false)) {
        should_quit_ = true;
      }
    };
    hooks.on_capture_snapshot =
        [this](const nlohmann::json& p,
               const std::shared_ptr<copilot::DeferredReply>& def) -> std::optional<nlohmann::json> {
      if (pending_snapshot_ && pending_snapshot_->deferred) {
        pending_snapshot_->deferred->send({{"ok", false}, {"error", "Superseded by newer snapshot."}});
      }
      pending_snapshot_ = PendingSnapshot{def, p.value("output_path", std::string{})};
      return std::nullopt;
    };
    copilot_.drain_on_main_thread(
        [&hooks](const std::string& m, const nlohmann::json& p,
                 const std::shared_ptr<copilot::DeferredReply>& def) {
          return copilot::dispatch_copilot_rpc(hooks, m, p, def);
        });
  }

  // Poll queue progress notices -> floating toast stack + optional OS desktop alerts
  const auto notices = ctx_.jobs.poll_notices();
  for (const auto& n : notices) {
    ctx_.push_toast_banner(n.severity, n.title, n.body);
    if (n.desktop_worthy && ctx_.interactive_gui && ctx_.desktop_notifications_enabled) {
      ui::send_desktop_notification(n.title, n.body);
    }
  }

  // Poll SessionDAG async completions + JobManager completed jobs -> refresh when dirty
  bool project_dirty = false;
  if (ctx_.session.poll_async_completions()) {
    project_dirty = true;
  }

  auto done = ctx_.jobs.poll_completed();
  std::string auto_select_gid;
  if (!done.empty()) {
    for (const auto& ev : done) {
      if (notices.empty() && !ev.message.empty()) {
        ctx_.toast(ev.message);
      }
      if (ev.success && !ev.created_gids.empty() &&
          (ev.project_id == 0 || ev.project_id == ctx_.active_project.id)) {
        auto_select_gid = ev.created_gids.back();
      }
    }
    project_dirty = true;
  }
  if (project_dirty) {
    ctx_.refresh_project_state();
    if (!auto_select_gid.empty()) {
      ctx_.select_and_load_gid(auto_select_gid);
    }
  }

  uint64_t active_proj_disk = 0;
  for (const auto& r : ctx_.project_records) {
    if (!r.is_linked && r.disk_size > 0) active_proj_disk += static_cast<uint64_t>(r.disk_size);
  }
  ctx_.resource_monitor.tick(ctx_.estimate_loaded_cache_bytes(),
                             active_proj_disk,
                             ctx_.cached_total_tvb_bytes,
                             ctx_.dao ? ctx_.dao->storage_root() : "");

  // Global Desktop Keyboard Shortcuts (Cmd/Ctrl aware)
  ImGuiIO& io = ImGui::GetIO();
  const bool mod = io.KeyCtrl || io.KeySuper;
  const bool ws_modal_open = workspaces::any_workspace_modal_open();
  const bool modal_open =
      show_help_modal_ || show_quit_modal_ || ctx_.show_sessions_popup || ws_modal_open;

  if (ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
    if (show_quit_modal_) show_quit_modal_ = false;
    else if (ws_modal_open) workspaces::close_top_workspace_modal();
    else if (ctx_.show_sessions_popup) ctx_.show_sessions_popup = false;
    else if (show_help_modal_) show_help_modal_ = false;
    else if (has_active_work()) ctx_.jobs.request_cancel();
  }

  if (!show_quit_modal_) {
    if (mod && ImGui::IsKeyPressed(ImGuiKey_Q, false)) {
      request_quit();
    } else if (mod && ImGui::IsKeyPressed(ImGuiKey_K, false)) {
      ctx_.focus_composer_requested = true;
    } else if (mod && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_B, false)) {
      ctx_.show_right_sidebar = !ctx_.show_right_sidebar;
    } else if (mod && ImGui::IsKeyPressed(ImGuiKey_B, false)) {
      ctx_.show_left_sidebar = !ctx_.show_left_sidebar;
    } else if (mod && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_Enter, false)) {
      const size_t n = ctx_.session.run_stale_cells(false);
      ctx_.refresh_project_state();
      if (n > 0) ctx_.toast("Running " + std::to_string(n) + " stale cell(s)");
    } else if (mod && ImGui::IsKeyPressed(ImGuiKey_Enter, false)) {
      if (!ctx_.focused_cell_id.empty()) {
        ctx_.session.run_cell(ctx_.focused_cell_id, /*cascade_downstream=*/true, /*force_sync=*/false);
        ctx_.refresh_project_state();
      }
    } else if (mod && io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_T, false)) {
      ui::toggle_crt_overlay();
    } else if (mod && ImGui::IsKeyPressed(ImGuiKey_T, false)) {
      ui::cycle_theme();
    } else if ((mod && ImGui::IsKeyPressed(ImGuiKey_I, false)) ||
               ImGui::IsKeyPressed(ImGuiKey_F7, false)) {
      ctx_.show_telemetry_panel = !ctx_.show_telemetry_panel;
    } else if ((mod && ImGui::IsKeyPressed(ImGuiKey_J, false)) ||
               ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
      ctx_.show_queue_panel = !ctx_.show_queue_panel;
    } else if (!modal_open && !io.WantTextInput) {
      for (int i = 0; i < io.InputQueueCharacters.Size; ++i) {
        if (io.InputQueueCharacters[i] == '?') {
          show_help_modal_ = !show_help_modal_;
          break;
        }
      }
    }
  }

  // Render full-viewport Reactive Session-Stream Desktop Workspace
  workspaces::SessionWorkspaceCallbacks cbs;
  cbs.on_request_quit = [this]() { request_quit(); };
  cbs.on_toggle_help = [this]() { show_help_modal_ = !show_help_modal_; };
  workspaces::render_session_workspace(ctx_, cbs);

  // Floating desktop utility windows, toasts & modals
  ui::render_telemetry_window(ctx_, &ctx_.show_telemetry_panel);
  ui::render_queue_window(ctx_, &ctx_.show_queue_panel);
  ui::render_toast_notifications(ctx_);
  ui::render_shortcut_help_modal(&show_help_modal_);
  ui::render_quit_confirm_modal(ctx_, &show_quit_modal_, &should_quit_);
  ui::draw_crt_bezel_overlay();
}

}  // namespace app
}  // namespace tvb_gui
