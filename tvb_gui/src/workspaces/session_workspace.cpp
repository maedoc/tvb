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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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
namespace fs = std::filesystem;

struct ParamPickerEntry {
  std::string key;
  std::string description;
  double default_val = 0.0;
  double lo = 0.0;
  double hi = 1.0;
  bool is_none = false;
};

struct NodePickerRegion {
  int32_t idx = 0;
  std::string label;
  int hemi = -1;     // 0=Left, 1=Right, -1=Unknown
  int cortical = 1;  // 1=Cortical, 0=Subcortical
  std::string owner; // e.g. "s0:cortex" if owned by another subnet
  bool selected = false;
};

struct ModelParamEditRow {
  std::string name;
  std::string label;
  std::string doc;
  double default_val = 0.0;
  double value = 0.0;
  double lo = -10.0;
  double hi = 10.0;
  double step = 0.01;
};

struct FilePickerEntry {
  std::string name;
  std::string full_path;
  std::string ext_badge;
  uint64_t size_bytes = 0;
  bool is_dir = false;
  bool is_parent = false;
};

struct AvailParamsCacheEntry {
  size_t records_count = 0;
  std::vector<ParamPickerEntry> entries;
};

struct SuggestCache {
  std::string session_id;
  std::string branch_id;
  std::string focused_cell_id;
  size_t cells_count = 0;
  size_t records_count = 0;
  std::string state_sig;
  std::string query;
  bool valid = false;
  std::vector<wb::SuggestedItem> items;
};

struct SessionUiLocalState {
  char composer_buf[256]{};
  int composer_sel = 0;
  bool composer_popup_open = false;

  bool show_export_modal = false;
  char export_path_buf[4096]{};
  bool show_about_modal = false;

  // Per-cell inline text edit buffers (keyed by cell_id + ":" + scope + ":" + param_name)
  std::unordered_map<std::string, std::string> inline_text_bufs;

  // Live slider preview values during active drag on disk-writing tools
  // (keyed by cell_id + ":" + scope + ":" + param_name)
  std::unordered_map<std::string, double> slider_drag_preview;

  // Cached sweepable parameters per Mosaic GID (avoids 60 FPS DAO/HDF5 reads)
  std::unordered_map<std::string, AvailParamsCacheEntry> avail_params_cache;

  // Negative cache for missing/corrupt GIDs in viz.brain (avoids 60 FPS SQLite/HDF5 hammering)
  std::unordered_set<std::string> failed_viz_gids;

  // Cached suggest_next() results for composer dropdown & quick chips
  SuggestCache suggest_query_cache;
  SuggestCache suggest_quick_cache;

  // Session/project switch tracking for automatic UI state reset
  std::string last_session_id;
  int64_t last_project_id = -1;
  size_t last_project_records_count = 0;

  // Fuzzy Parameter Picker Modal (for param.space axis0_key / axis1_key)
  bool show_param_picker = false;
  std::string param_picker_cell_id;
  std::string param_picker_param_name;
  char param_picker_query[128]{};
  std::vector<ParamPickerEntry> param_picker_entries;
  bool param_picker_focus_search = false;

  // Multi-Select Region/Node Assigner Modal (for mosaic.add_subnetwork)
  bool show_node_picker = false;
  std::string node_picker_cell_id;
  char node_picker_query[128]{};
  std::vector<NodePickerRegion> node_picker_regions;
  bool node_picker_focus_search = false;

  // Full Model Parameter Editor Modal (for model.configure, dyn.*, mosaic.add_subnetwork)
  bool show_model_params = false;
  std::string model_params_cell_id;
  std::string model_params_model_name;
  std::string model_params_dict_key;
  char model_params_filter[128]{};
  std::vector<ModelParamEditRow> model_params_rows;

  // Directory & File Browser Modal (for data.import_file)
  bool show_file_picker = false;
  std::string file_picker_cell_id;
  std::string file_picker_dir;
  char file_picker_query[128]{};
  char file_picker_path_buf[4096]{};
  std::vector<FilePickerEntry> file_picker_entries;

  // Cross-Session Project Library Modal
  bool show_library_modal = false;
  char library_query[128]{};
  int library_type_tab = 0;  // 0=All, 1=REGM, 2=CONN, 3=MOSA, 4=TS, 5=PSE, 6=POST
  std::string library_rename_gid;
  char library_rename_buf[256]{};
  std::string library_confirm_del_gid;

  // Saved Sessions Modal 2-click delete confirmation
  std::string session_confirm_del_id;

  // Rename Session & Rename Branch Modals
  bool show_rename_session_modal = false;
  char rename_session_buf[160]{};
  bool rename_session_focus = false;

  bool show_rename_branch_modal = false;
  std::string rename_branch_id;
  char rename_branch_buf[128]{};
  bool rename_branch_focus = false;

  float last_win_w = -1.0f;

  // Track last synced viz.brain params per cell so interactive GL camera orbit
  // isn't overwritten every frame, while slider/combo edits apply immediately.
  std::unordered_map<std::string, std::string> brain_param_sig;
};

SessionUiLocalState& ui_state() {
  static SessionUiLocalState st;
  return st;
}

void reset_session_ui_state(SessionUiLocalState& st) {
  st.composer_buf[0] = '\0';
  st.composer_sel = 0;
  st.composer_popup_open = false;

  st.inline_text_bufs.clear();
  st.slider_drag_preview.clear();
  st.brain_param_sig.clear();
  st.failed_viz_gids.clear();
  st.avail_params_cache.clear();
  st.suggest_query_cache.valid = false;
  st.suggest_query_cache.items.clear();
  st.suggest_quick_cache.valid = false;
  st.suggest_quick_cache.items.clear();

  st.show_param_picker = false;
  st.param_picker_cell_id.clear();
  st.param_picker_param_name.clear();
  st.param_picker_entries.clear();

  st.show_node_picker = false;
  st.node_picker_cell_id.clear();
  st.node_picker_regions.clear();

  st.show_model_params = false;
  st.model_params_cell_id.clear();
  st.model_params_model_name.clear();
  st.model_params_rows.clear();

  st.show_file_picker = false;
  st.file_picker_cell_id.clear();

  st.show_rename_session_modal = false;
  st.show_rename_branch_modal = false;
  st.rename_branch_id.clear();

  st.library_rename_gid.clear();
  st.library_confirm_del_gid.clear();
  st.session_confirm_del_id.clear();
}

void prune_ui_state_for_cell(SessionUiLocalState& st, const std::string& cell_id) {
  if (cell_id.empty()) return;
  const std::string prefix = cell_id + ":";
  for (auto it = st.inline_text_bufs.begin(); it != st.inline_text_bufs.end();) {
    if (it->first.rfind(prefix, 0) == 0) it = st.inline_text_bufs.erase(it);
    else ++it;
  }
  for (auto it = st.slider_drag_preview.begin(); it != st.slider_drag_preview.end();) {
    if (it->first.rfind(prefix, 0) == 0) it = st.slider_drag_preview.erase(it);
    else ++it;
  }
  st.brain_param_sig.erase(cell_id);
  if (st.param_picker_cell_id == cell_id) {
    st.show_param_picker = false;
    st.param_picker_cell_id.clear();
  }
  if (st.node_picker_cell_id == cell_id) {
    st.show_node_picker = false;
    st.node_picker_cell_id.clear();
  }
  if (st.model_params_cell_id == cell_id) {
    st.show_model_params = false;
    st.model_params_cell_id.clear();
  }
  if (st.file_picker_cell_id == cell_id) {
    st.show_file_picker = false;
    st.file_picker_cell_id.clear();
  }
}

bool is_disk_writing_tool(const std::string& tool_id) {
  return tool_id == "model.configure" || tool_id.rfind("mosaic.", 0) == 0;
}

const std::vector<wb::SuggestedItem>& get_cached_suggestions(
    const app::AppContext& ctx, SuggestCache& cache, const std::string& query) {
  const auto cells = ctx.session.active_branch_cells();
  const size_t n_cells = cells.size();
  std::string state_sig;
  if (const auto* fc = ctx.session.find_cell(ctx.focused_cell_id)) {
    state_sig = std::to_string(static_cast<int>(fc->state)) + ":" +
                std::to_string(fc->output_gids.size());
  }
  if (!cells.empty()) {
    state_sig += "|" + cells.back()->id + ":" +
                 std::to_string(static_cast<int>(cells.back()->state)) + ":" +
                 std::to_string(cells.back()->output_gids.size());
  }
  if (cache.valid &&
      cache.session_id == ctx.session.session_id() &&
      cache.branch_id == ctx.session.active_branch_id() &&
      cache.focused_cell_id == ctx.focused_cell_id &&
      cache.cells_count == n_cells &&
      cache.records_count == ctx.project_records.size() &&
      cache.state_sig == state_sig &&
      cache.query == query) {
    return cache.items;
  }
  cache.session_id = ctx.session.session_id();
  cache.branch_id = ctx.session.active_branch_id();
  cache.focused_cell_id = ctx.focused_cell_id;
  cache.cells_count = n_cells;
  cache.records_count = ctx.project_records.size();
  cache.state_sig = state_sig;
  cache.query = query;
  cache.items = ctx.session.suggest_next(ctx.focused_cell_id, query);
  cache.valid = true;
  return cache.items;
}

// ---------------------------------------------------------------------------
// Formatting, Badges & Fuzzy Matching Helpers
// ---------------------------------------------------------------------------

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
  if (t.find("ParameterSpace") != std::string::npos) return "PSPC";
  if (t.find("FeaturePipeline") != std::string::npos) return "FEAT";
  if (t.find("DynamicalRegime") != std::string::npos) return "REGM";
  if (t.find("DynamicsRange") != std::string::npos) return "DYN";
  return "ANLZ";
}

std::string category_stage_badge(const std::string& cat, bool is_workflow) {
  if (is_workflow) return "[FLOW]";
  if (cat == "data" || cat == "anatomy") return "[ANAT]";
  if (cat == "dynamics") return "[DYN]";
  if (cat == "mosaic") return "[MOSA]";
  if (cat == "space") return "[SPAC]";
  if (cat == "simulation" || cat == "simulate") return "[SIM]";
  if (cat == "explore") return "[EXPL]";
  if (cat == "fit") return "[FIT]";
  if (cat == "sbi") return "[SBI]";
  if (cat == "analyze") return "[ANLZ]";
  if (cat == "viz") return "[VIZ]";
  return "[TOOL]";
}

ImVec4 stage_badge_color(const std::string& cat, bool is_workflow, const ui::RetroPalette& pal) {
  if (is_workflow) return pal.secondary;
  if (cat == "dynamics" || cat == "mosaic" || cat == "space") return pal.accent;
  if (cat == "explore" || cat == "fit" || cat == "sbi") return pal.warn;
  return pal.secondary;
}

std::string short_param_label(const std::string& name) {
  if (name == "show_separatrices") return "sep";
  if (name == "continue_lc") return "lc";
  if (name == "split_hemispheres") return "split";
  if (name == "save_fitted_mosaic") return "save";
  if (name == "yaw_deg") return "yaw";
  if (name == "pitch_deg") return "pitch";
  if (name == "length_ms" || name == "sim_length_ms") return "len_ms";
  if (name == "preview_ms") return "ms";
  if (name == "burn_in_ms") return "burn";
  if (name == "n_regions") return "regs";
  if (name == "n_subjects") return "subjs";
  if (name == "n_samples") return "draws";
  if (name == "lesion_node") return "lesion";
  if (name == "coupling_scale") return "G";
  if (name == "coupling_a") return "a";
  if (name == "intra_a") return "intra_a";
  if (name == "noise_nsig") return "nsig";
  if (name == "target_kind") return "target";
  if (name == "connectivity_gid" || name == "conn_gid") return "conn";
  if (name == "surface_gid" || name == "surf_gid") return "surf";
  if (name == "timeseries_gid" || name == "ts_gid") return "ts";
  if (name == "mosaic_gid") return "mosaic";
  if (name == "dyn_range") return "regime";
  if (name == "apply_dyn") return "use_dyn";
  if (name == "seed_from_dyn") return "seed_dyn";
  if (name == "axis0_key") return "axis0";
  if (name == "axis1_key") return "axis1";
  if (name == "axis0_dist") return "dist0";
  if (name == "axis1_dist") return "dist1";
  if (name == "axis0_lo") return "lo0";
  if (name == "axis0_hi") return "hi0";
  if (name == "axis0_steps") return "steps0";
  if (name == "axis1_lo") return "lo1";
  if (name == "axis1_hi") return "hi1";
  if (name == "axis1_steps") return "steps1";
  if (name == "src_subnet") return "src";
  if (name == "tgt_subnet") return "tgt";
  if (name == "bidirectional") return "bidir";
  if (name == "target_ts_gid") return "obs_ts";
  if (name == "analysis_a_gid") return "A";
  if (name == "analysis_b_gid") return "B";
  if (name == "posterior_gid") return "post";
  if (name == "bank_gid") return "bank";
  if (name == "param_name") return "param";
  if (name == "p_min") return "min";
  if (name == "p_max") return "max";
  if (name == "param1") return "p1";
  if (name == "param2") return "p2";
  if (name == "p1_min") return "p1_min";
  if (name == "p1_max") return "p1_max";
  if (name == "p2_min") return "p2_min";
  if (name == "p2_max") return "p2_max";
  if (name == "inherit_mosaic") return "inherit";
  if (name == "seed_type") return "seed";
  return name;
}

std::string trunc_str(const std::string& s, size_t max_len) {
  if (s.size() <= max_len) return s;
  if (max_len <= 1) return s.substr(0, max_len);
  return s.substr(0, max_len - 1) + "...";
}

int fuzzy_score_str(const std::string& query, const std::string& haystack) {
  if (query.empty()) return 100;
  std::string q, h;
  q.reserve(query.size());
  h.reserve(haystack.size());
  for (unsigned char c : query) q.push_back(static_cast<char>(std::tolower(c)));
  for (unsigned char c : haystack) h.push_back(static_cast<char>(std::tolower(c)));

  if (h.rfind(q, 0) == 0) return 400 - static_cast<int>(h.size());
  const size_t pos = h.find(q);
  if (pos != std::string::npos) return 280 - static_cast<int>(pos) * 2;

  size_t qi = 0;
  int gap = 0;
  size_t prev = 0;
  for (size_t hi = 0; hi < h.size() && qi < q.size(); ++hi) {
    if (h[hi] == q[qi]) {
      if (qi > 0) gap += static_cast<int>(hi - prev - 1);
      prev = hi;
      ++qi;
    }
  }
  if (qi < q.size()) return -1;
  return std::max(1, 140 - gap * 2);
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

std::string format_node_indices_compact(const std::vector<int32_t>& sorted_idx) {
  if (sorted_idx.empty()) return "";
  std::string out;
  size_t i = 0;
  while (i < sorted_idx.size()) {
    size_t j = i;
    while (j + 1 < sorted_idx.size() && sorted_idx[j + 1] == sorted_idx[j] + 1) ++j;
    if (!out.empty()) out += ",";
    if (j > i) {
      out += std::to_string(sorted_idx[i]) + ":" + std::to_string(sorted_idx[j] + 1);
    } else {
      out += std::to_string(sorted_idx[i]);
    }
    i = j + 1;
  }
  return out;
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
        const std::string orig = dao::ProjectDao::extract_origin_session_id(r);
        return "[" + short_badge(r.type) + "] " + r.title +
               (r.shape_summary.empty() ? "" : (" (" + r.shape_summary + ")")) +
               (orig.empty() ? "" : (" #" + orig));
      }
    }
  }
  return target;
}

// ---------------------------------------------------------------------------
// Granular Workbench Data Discovery & Picker Launchers
// ---------------------------------------------------------------------------

std::vector<ParamPickerEntry> discover_available_params_for_cell(
    const app::AppContext& ctx, const wb::SessionCell& cell, bool include_none) {
  std::vector<ParamPickerEntry> out;
  if (include_none) {
    ParamPickerEntry none_e;
    none_e.key = "none";
    none_e.description = "(none - 1D Parameter Space)";
    none_e.is_none = true;
    out.push_back(std::move(none_e));
  }

  auto parse_arr = [&](const json& arr) {
    if (!arr.is_array()) return;
    for (const auto& item : arr) {
      if (!item.is_object()) continue;
      const std::string k = item.value("key", std::string());
      if (k.empty()) continue;
      ParamPickerEntry e;
      e.key = k;
      e.description = item.value("description", std::string());
      e.default_val = item.value("default_val", 0.0);
      e.lo = item.value("lo", 0.0);
      e.hi = item.value("hi", 1.0);
      out.push_back(std::move(e));
    }
  };

  // 1. Direct cell payload["available_params"]
  if (cell.payload.is_object() && cell.payload.contains("available_params") &&
      cell.payload["available_params"].is_array() && !cell.payload["available_params"].empty()) {
    parse_arr(cell.payload["available_params"]);
    return out;
  }

  // 2. Bound upstream mosaic cell's payload["available_params"] or DAO load
  std::string mos_gid;
  auto bit = cell.input_bindings.find("mosaic_gid");
  if (bit != cell.input_bindings.end()) {
    const std::string& tgt = bit->second;
    if (tgt.rfind("cell:", 0) == 0) {
      if (const auto* src = ctx.session.find_cell(tgt.substr(5))) {
        if (src->payload.is_object() && src->payload.contains("available_params") &&
            src->payload["available_params"].is_array() && !src->payload["available_params"].empty()) {
          parse_arr(src->payload["available_params"]);
          return out;
        }
        if (!src->output_gids.empty()) mos_gid = src->output_gids.front();
      }
    } else if (tgt.rfind("gid:", 0) == 0) {
      mos_gid = tgt.substr(4);
    }
  }

  // 3. Fallback: latest MosaicNetwork in DAO
  if (mos_gid.empty()) {
    for (auto it = ctx.project_records.rbegin(); it != ctx.project_records.rend(); ++it) {
      if (wb::datatype_matches_filter(it->type, "MosaicNetwork")) {
        mos_gid = it->gid;
        break;
      }
    }
  }
  if (!mos_gid.empty() && ctx.dao) {
    auto& st = ui_state();
    auto cit = st.avail_params_cache.find(mos_gid);
    if (cit != st.avail_params_cache.end() &&
        cit->second.records_count == ctx.project_records.size()) {
      out.insert(out.end(), cit->second.entries.begin(), cit->second.entries.end());
    } else {
      std::vector<ParamPickerEntry> loaded;
      if (auto mos = ctx.dao->load_mosaic(mos_gid)) {
        for (const auto& sp : mos->available_sweep_params()) {
          ParamPickerEntry e;
          e.key = sp.key;
          e.description = sp.description;
          e.default_val = sp.default_val;
          e.lo = sp.domain.lo;
          e.hi = sp.domain.hi;
          loaded.push_back(std::move(e));
        }
      }
      if (st.avail_params_cache.size() > 64u) st.avail_params_cache.clear();
      st.avail_params_cache[mos_gid] = AvailParamsCacheEntry{ctx.project_records.size(), loaded};
      out.insert(out.end(), loaded.begin(), loaded.end());
    }
  }
  return out;
}

std::string resolve_display_param_key(const wb::SessionCell& cell,
                                      const std::string& param_name) {
  if (cell.params.is_object() && cell.params.contains(param_name) &&
      cell.params[param_name].is_string()) {
    const std::string raw = cell.params[param_name].get<std::string>();
    if (raw == "none" || raw == "NONE" || raw == "-") return "none";
    if (!raw.empty()) {
      if (cell.state == wb::CellState::Clean) {
        const size_t ax_idx = (param_name == "axis1_key") ? 1u : 0u;
        if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
            cell.payload["parameter_space"].is_object() &&
            cell.payload["parameter_space"].contains("axes") &&
            cell.payload["parameter_space"]["axes"].is_array() &&
            cell.payload["parameter_space"]["axes"].size() > ax_idx) {
          const std::string rk = cell.payload["parameter_space"]["axes"][ax_idx].value("key", raw);
          if (!rk.empty()) return rk;
        }
      }
      return raw;
    }
  }
  const size_t ax_idx = (param_name == "axis1_key") ? 1u : 0u;
  if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
      cell.payload["parameter_space"].is_object() &&
      cell.payload["parameter_space"].contains("axes") &&
      cell.payload["parameter_space"]["axes"].is_array()) {
    const auto& axes = cell.payload["parameter_space"]["axes"];
    if (axes.size() > ax_idx) {
      return axes[ax_idx].value("key", std::string("auto"));
    }
    if (ax_idx == 1u) return "none";
  }
  return "auto";
}

std::pair<double, double> resolve_param_space_axis_domain(const app::AppContext& ctx,
                                                          const wb::SessionCell& cell,
                                                          int axis_idx) {
  const std::string resolved_key =
      resolve_display_param_key(cell, axis_idx == 0 ? "axis0_key" : "axis1_key");
  double dlo = -10.0, dhi = 10.0;
  bool found = false;
  for (const auto& ep : discover_available_params_for_cell(ctx, cell, false)) {
    if (ep.key == resolved_key && ep.hi > ep.lo) {
      dlo = ep.lo;
      dhi = ep.hi;
      found = true;
      break;
    }
  }
  if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
      cell.payload["parameter_space"].is_object() &&
      cell.payload["parameter_space"].contains("axes") &&
      cell.payload["parameter_space"]["axes"].is_array() &&
      cell.payload["parameter_space"]["axes"].size() > static_cast<size_t>(axis_idx)) {
    const auto& ax = cell.payload["parameter_space"]["axes"][static_cast<size_t>(axis_idx)];
    const double alo = ax.value("lo", dlo);
    const double ahi = ax.value("hi", dhi);
    if (!found) {
      const double span = std::max(0.5, ahi - alo);
      dlo = alo - 0.5 * span;
      dhi = ahi + 0.5 * span;
    } else {
      dlo = std::min(dlo, alo);
      dhi = std::max(dhi, ahi);
    }
  }
  if (dhi <= dlo) dhi = dlo + 1.0;
  return {dlo, dhi};
}

std::pair<double, double> read_param_space_axis_bounds(const app::AppContext& ctx,
                                                       const wb::SessionCell& cell,
                                                       int axis_idx) {
  const std::string k_lo = (axis_idx == 1) ? "axis1_lo" : "axis0_lo";
  const std::string k_hi = (axis_idx == 1) ? "axis1_hi" : "axis0_hi";
  const double raw_lo = cell.params.is_object() ? cell.params.value(k_lo, 0.0) : 0.0;
  const double raw_hi = cell.params.is_object() ? cell.params.value(k_hi, 0.0) : 0.0;
  if (raw_hi > raw_lo) return {raw_lo, raw_hi};

  const size_t ax_idx = static_cast<size_t>(axis_idx);
  if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
      cell.payload["parameter_space"].is_object() &&
      cell.payload["parameter_space"].contains("axes") &&
      cell.payload["parameter_space"]["axes"].is_array() &&
      cell.payload["parameter_space"]["axes"].size() > ax_idx) {
    const auto& ax = cell.payload["parameter_space"]["axes"][ax_idx];
    const double alo = ax.value("lo", 0.0);
    const double ahi = ax.value("hi", 1.0);
    if (ahi > alo) return {alo, ahi};
  }
  return resolve_param_space_axis_domain(ctx, cell, axis_idx);
}

void open_param_picker(app::AppContext& ctx, const std::string& cell_id,
                       const std::string& param_name) {
  const auto* cell = ctx.session.find_cell(cell_id);
  if (!cell) return;
  const bool include_none = (param_name == "axis1_key");
  auto entries = discover_available_params_for_cell(ctx, *cell, include_none);
  if (entries.empty()) {
    ctx.toast("No sweepable Mosaic parameters found yet — add a Mosaic subnetwork first");
    return;
  }
  auto& st = ui_state();
  st.show_param_picker = true;
  st.param_picker_cell_id = cell_id;
  st.param_picker_param_name = param_name;
  st.param_picker_query[0] = '\0';
  st.param_picker_entries = std::move(entries);
  st.param_picker_focus_search = true;
}

std::string resolve_display_node_summary(const wb::SessionCell& cell) {
  if (cell.payload.is_object() && cell.payload.contains("mosaic_summary") &&
      cell.payload["mosaic_summary"].is_object() &&
      cell.payload["mosaic_summary"].contains("subnets") &&
      cell.payload["mosaic_summary"]["subnets"].is_array()) {
    const auto& subs = cell.payload["mosaic_summary"]["subnets"];
    const std::string req_name =
        cell.params.is_object() ? cell.params.value("name", std::string()) : "";
    const json* target_sn = nullptr;
    if (!req_name.empty()) {
      for (const auto& sn : subs) {
        if (sn.value("name", std::string()) == req_name) {
          target_sn = &sn;
          break;
        }
      }
    }
    if (!target_sn && !subs.empty()) target_sn = &subs.back();
    if (target_sn) {
      const size_t n_nodes = target_sn->value("n_nodes", size_t(0));
      const std::string spec = target_sn->value("node_spec", std::string());
      if (!spec.empty()) return std::to_string(n_nodes) + "n (" + trunc_str(spec, 14) + ")";
      return std::to_string(n_nodes) + "n";
    }
  }
  if (cell.params.is_object() && cell.params.contains("nodes") &&
      cell.params["nodes"].is_string() && !cell.params["nodes"].get<std::string>().empty()) {
    return trunc_str(cell.params["nodes"].get<std::string>(), 16);
  }
  return "pick...";
}

int infer_hemisphere_from_label(const std::string& raw_label) {
  if (raw_label.empty()) return -1;
  std::string low;
  low.reserve(raw_label.size());
  for (unsigned char c : raw_label) low.push_back(static_cast<char>(std::tolower(c)));

  // Explicit hemisphere markers (FreeSurfer, Schaefer, Glasser, AAL, HCP)
  auto starts_with = [&](const char* pfx) { return low.rfind(pfx, 0) == 0; };
  auto ends_with = [&](const char* sfx) {
    const size_t n = std::strlen(sfx);
    return low.size() >= n && low.compare(low.size() - n, n, sfx) == 0;
  };

  if (low.find("ctx-lh") != std::string::npos || low.find("_lh_") != std::string::npos ||
      low.find("-lh-") != std::string::npos || low.find("left") != std::string::npos ||
      starts_with("lh_") || starts_with("lh-") || starts_with("lh.") || low == "lh" ||
      starts_with("l_") || starts_with("l-") || starts_with("l.") ||
      ends_with("_l") || ends_with("-l") || ends_with(".l") ||
      ends_with("_lh") || ends_with("-lh")) {
    return 0;
  }
  if (low.find("ctx-rh") != std::string::npos || low.find("_rh_") != std::string::npos ||
      low.find("-rh-") != std::string::npos || low.find("right") != std::string::npos ||
      starts_with("rh_") || starts_with("rh-") || starts_with("rh.") || low == "rh" ||
      starts_with("r_") || starts_with("r-") || starts_with("r.") ||
      ends_with("_r") || ends_with("-r") || ends_with(".r") ||
      ends_with("_rh") || ends_with("-rh")) {
    return 1;
  }
  // TVB 76-region style ("lPFC", "rPFC", "lA1", "rV1"): lowercase 'l'/'r' + uppercase letter
  if (raw_label.size() >= 2 &&
      std::isupper(static_cast<unsigned char>(raw_label[1]))) {
    if (raw_label[0] == 'l') return 0;
    if (raw_label[0] == 'r') return 1;
  }
  return -1;
}

std::set<int32_t> parse_node_expr_preview(
    const std::string& expr_raw,
    const std::vector<NodePickerRegion>& regions) {
  std::set<int32_t> picked;
  const int N = static_cast<int>(regions.size());
  if (expr_raw.empty() || N <= 0) return picked;

  auto trim_s = [](std::string s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
  };
  auto lower_s = [](std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
  };
  auto parse_int = [](const std::string& s, int& out_v) -> bool {
    if (s.empty()) return false;
    char* endp = nullptr;
    long v = std::strtol(s.c_str(), &endp, 10);
    if (endp == s.c_str() || *endp != '\0') return false;
    out_v = static_cast<int>(v);
    return true;
  };

  auto process_tok = [&](const std::string& raw_tok) {
    const std::string tok = trim_s(raw_tok);
    if (tok.empty()) return;
    const std::string low = lower_s(tok);
    if (low == "all" || low == "*") {
      for (int i = 0; i < N; ++i) picked.insert(i);
      return;
    }
    if (low == "unassigned" || low == "remaining" || low == "free" || low == "rest") {
      for (const auto& r : regions) {
        if (r.owner.empty()) picked.insert(r.idx);
      }
      return;
    }
    if (low == "left" || low == "lh" || low == "hemi:left") {
      for (const auto& r : regions) {
        if (r.hemi == 0) picked.insert(r.idx);
      }
      return;
    }
    if (low == "right" || low == "rh" || low == "hemi:right") {
      for (const auto& r : regions) {
        if (r.hemi == 1) picked.insert(r.idx);
      }
      return;
    }
    if (low == "cortical" || low == "cortex" || low == "cort") {
      for (const auto& r : regions) {
        if (r.cortical != 0) picked.insert(r.idx);
      }
      return;
    }
    if (low == "subcortical" || low == "subcort") {
      for (const auto& r : regions) {
        if (r.cortical == 0) picked.insert(r.idx);
      }
      return;
    }
    if (low.rfind("label:", 0) == 0 || low.rfind("name:", 0) == 0) {
      const size_t col = tok.find(':');
      const std::string q = lower_s(trim_s(tok.substr(col + 1)));
      if (q.empty()) return;
      for (const auto& r : regions) {
        if (lower_s(r.label).find(q) != std::string::npos) picked.insert(r.idx);
      }
      return;
    }
    const size_t colon = tok.find(':');
    if (colon != std::string::npos) {
      const std::string a_s = trim_s(tok.substr(0, colon));
      const std::string b_s = trim_s(tok.substr(colon + 1));
      int a = 0;
      int b = N;
      if (!a_s.empty() && !parse_int(a_s, a)) return;
      if (!b_s.empty() && !parse_int(b_s, b)) return;
      if (a < 0) a += N;
      if (b < 0) b += N;
      a = std::clamp(a, 0, N);
      b = std::clamp(b, 0, N);
      for (int i = a; i < b; ++i) picked.insert(i);
      return;
    }
    const size_t dash = tok.find('-');
    if (dash != std::string::npos && dash > 0) {
      int a = 0, b = 0;
      if (parse_int(trim_s(tok.substr(0, dash)), a) &&
          parse_int(trim_s(tok.substr(dash + 1)), b)) {
        a = std::clamp(a, 0, N - 1);
        b = std::clamp(b, 0, N - 1);
        for (int i = a; i <= b; ++i) picked.insert(i);
        return;
      }
    }
    int idx = -1;
    if (parse_int(tok, idx) && idx >= 0 && idx < N) {
      picked.insert(idx);
    }
  };

  size_t start = 0;
  for (size_t i = 0; i <= expr_raw.size(); ++i) {
    if (i == expr_raw.size() || expr_raw[i] == ',' || expr_raw[i] == ';') {
      process_tok(expr_raw.substr(start, i - start));
      start = i + 1;
    }
  }
  return picked;
}

void open_node_picker(app::AppContext& ctx, const std::string& cell_id) {
  const auto* cell = ctx.session.find_cell(cell_id);
  if (!cell || !ctx.dao) return;

  auto resolve_binding_gid = [&](const std::string& port, const std::string& filter) -> std::string {
    auto it = cell->input_bindings.find(port);
    if (it == cell->input_bindings.end() || it->second.empty()) return {};
    const std::string& tgt = it->second;
    if (tgt.rfind("gid:", 0) == 0) return tgt.substr(4);
    if (tgt.rfind("cell:", 0) == 0) {
      if (const auto* src = ctx.session.find_cell(tgt.substr(5))) {
        for (size_t i = 0; i < src->output_gids.size(); ++i) {
          const std::string ty = (i < src->output_types.size()) ? src->output_types[i] : "";
          if (wb::datatype_matches_filter(ty, filter)) return src->output_gids[i];
        }
        if (!src->output_gids.empty()) return src->output_gids.front();
      }
    }
    return {};
  };

  std::string conn_gid = resolve_binding_gid("conn_gid", "Connectivity");
  const std::string base_mos_gid = resolve_binding_gid("mosaic_gid", "MosaicNetwork");

  std::optional<MosaicConfigData> base_mos;
  if (!base_mos_gid.empty()) base_mos = ctx.dao->load_mosaic(base_mos_gid);
  if (conn_gid.empty() && base_mos && !base_mos->connectivity_gid.is_null()) {
    conn_gid = base_mos->connectivity_gid.str();
  }
  if (conn_gid.empty()) {
    for (auto it = ctx.project_records.rbegin(); it != ctx.project_records.rend(); ++it) {
      if (wb::datatype_matches_filter(it->type, "Connectivity")) {
        conn_gid = it->gid;
        break;
      }
    }
  }
  auto conn_opt = conn_gid.empty() ? std::nullopt : ctx.dao->load_connectivity(conn_gid);
  if (!conn_opt || conn_opt->number_of_regions <= 0) {
    ctx.toast("No Connectivity bound yet — load TVB 76, import a file, or add conn.synthetic first");
    return;
  }

  std::optional<MosaicConfigData> own_mos;
  if (!cell->output_gids.empty()) own_mos = ctx.dao->load_mosaic(cell->output_gids.front());

  const std::string req_name =
      cell->params.is_object() ? cell->params.value("name", std::string()) : "";
  std::string own_subnet_name = req_name;
  std::set<int32_t> cur_selected;
  if (own_mos && !own_mos->subnets.empty()) {
    const SubnetworkConfig* found = nullptr;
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
  const MosaicConfigData* owner_mos =
      base_mos ? &(*base_mos) : (own_mos ? &(*own_mos) : nullptr);
  if (owner_mos) {
    for (size_t si = 0; si < owner_mos->subnets.size(); ++si) {
      const auto& sn = owner_mos->subnets[si];
      if (!own_subnet_name.empty() && sn.name == own_subnet_name) continue;
      const std::string tag = "s" + std::to_string(si) + ":" + sn.name;
      for (int32_t ni : sn.node_indices) owners[ni] = tag;
    }
  }

  auto& st = ui_state();
  const int N = static_cast<int>(conn_opt->number_of_regions);
  st.node_picker_regions.clear();
  st.node_picker_regions.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    NodePickerRegion r;
    r.idx = i;
    const std::string real_label =
        (static_cast<size_t>(i) < conn_opt->region_labels.size())
            ? conn_opt->region_labels[static_cast<size_t>(i)]
            : std::string();
    r.label = !real_label.empty() ? real_label : ("R" + std::to_string(i));
    if (static_cast<size_t>(i) < conn_opt->hemispheres.size()) {
      r.hemi = conn_opt->hemispheres[static_cast<size_t>(i)] ? 1 : 0;
    } else {
      const int inferred = infer_hemisphere_from_label(real_label);
      r.hemi = (inferred >= 0) ? inferred : ((i < N / 2) ? 0 : 1);
    }
    r.cortical = (static_cast<size_t>(i) < conn_opt->cortical.size())
                     ? (conn_opt->cortical[static_cast<size_t>(i)] != 0 ? 1 : 0)
                     : 1;
    if (auto oit = owners.find(i); oit != owners.end()) r.owner = oit->second;
    r.selected = false;
    st.node_picker_regions.push_back(std::move(r));
  }

  // If cell hasn't produced own_mos yet (Pending) or was edited while Stale,
  // pre-populate selection from cell->params["nodes"] when non-empty.
  const std::string nodes_param =
      (cell->params.is_object() && cell->params.contains("nodes") &&
       cell->params["nodes"].is_string())
          ? cell->params["nodes"].get<std::string>()
          : std::string();
  if ((!own_mos || cell->state != wb::CellState::Clean) && !nodes_param.empty()) {
    auto parsed = parse_node_expr_preview(nodes_param, st.node_picker_regions);
    if (!parsed.empty()) cur_selected = std::move(parsed);
  }
  for (auto& r : st.node_picker_regions) {
    r.selected = (cur_selected.count(r.idx) > 0);
  }

  st.show_node_picker = true;
  st.node_picker_cell_id = cell_id;
  st.node_picker_query[0] = '\0';
  st.node_picker_focus_search = true;
}

std::string resolve_payload_model_name(const wb::SessionCell& cell) {
  if (!cell.payload.is_object()) return {};
  if (cell.payload.contains("model") && cell.payload["model"].is_string() &&
      !cell.payload["model"].get<std::string>().empty()) {
    return cell.payload["model"].get<std::string>();
  }
  if (cell.payload.contains("dynamics_range") && cell.payload["dynamics_range"].is_object()) {
    const std::string dm = cell.payload["dynamics_range"].value("model", std::string());
    if (!dm.empty()) return dm;
  }
  if (cell.payload.contains("mosaic_summary") && cell.payload["mosaic_summary"].is_object() &&
      cell.payload["mosaic_summary"].contains("subnets") &&
      cell.payload["mosaic_summary"]["subnets"].is_array()) {
    const auto& subs = cell.payload["mosaic_summary"]["subnets"];
    const std::string req_name =
        cell.params.is_object() ? cell.params.value("name", std::string()) : "";
    for (const auto& sn : subs) {
      if (!req_name.empty() && sn.value("name", std::string()) == req_name) {
        const std::string m = sn.value("model", std::string());
        if (!m.empty()) return m;
      }
    }
    if (!subs.empty()) {
      const std::string m = subs.back().value("model", std::string());
      if (!m.empty()) return m;
    }
  }
  return {};
}

std::string resolve_active_model_name(const wb::SessionCell& cell) {
  const std::string param_model =
      (cell.params.is_object() && cell.params.contains("model") &&
       cell.params["model"].is_string())
          ? cell.params["model"].get<std::string>()
          : std::string();

  bool overridden = false;
  if (cell.tool_id == "model.configure") {
    const std::string preset =
        cell.params.is_object() ? cell.params.value("preset", std::string("custom")) : "custom";
    if (!preset.empty() && preset != "custom") {
      if (cell.state != wb::CellState::Clean) {
        if (preset == "MPR_Bistable" || preset == "MPR_Oscillatory") return "MontbrioPazoRoxin";
        if (preset == "SupHopf_Critical") return "SupHopf";
        if (preset == "G2D_Alpha") return "Generic2dOscillator";
        if (preset == "Epileptor_Seizure") return "Epileptor";
        if (preset == "JansenRit_Alpha") return "JansenRit";
        if (preset == "WilsonCowan_Gamma") return "WilsonCowan";
      }
      overridden = true;
    }
  } else if (cell.tool_id == "mosaic.add_subnetwork") {
    const bool apply_dyn = cell.params.is_object() ? cell.params.value("apply_dyn", true) : true;
    auto dit = cell.input_bindings.find("dyn_range");
    if (apply_dyn && dit != cell.input_bindings.end() && !dit->second.empty()) {
      overridden = true;
    }
  } else if (cell.tool_id.rfind("dyn.", 0) == 0) {
    const bool inherit =
        cell.params.is_object() ? cell.params.value("inherit_mosaic", true) : true;
    auto dit = cell.input_bindings.find("dyn_range");
    auto mit = cell.input_bindings.find("mosaic_gid");
    const bool has_bound = (dit != cell.input_bindings.end() && !dit->second.empty()) ||
                           (mit != cell.input_bindings.end() && !mit->second.empty());
    if (inherit && has_bound) overridden = true;
  }

  if (cell.state == wb::CellState::Clean || param_model.empty() || overridden) {
    const std::string pm = resolve_payload_model_name(cell);
    if (!pm.empty()) return pm;
  }
  if (!param_model.empty()) return param_model;
  return (cell.tool_id == "mosaic.add_subnetwork") ? "Generic2dOscillator" : "MontbrioPazoRoxin";
}

void open_model_params_editor(app::AppContext& ctx, const std::string& cell_id) {
  const auto* cell = ctx.session.find_cell(cell_id);
  if (!cell) return;
  const std::string mname = resolve_active_model_name(*cell);
  const ModelCatalogEntry* cat = find_model_entry(mname);
  if (!cat || cat->params.empty()) {
    ctx.toast("No editable parameters found for model '" + mname + "'");
    return;
  }

  std::unordered_map<std::string, double> cur_vals;
  for (const auto& mp : cat->params) cur_vals[mp.name] = mp.default_val;

  auto merge_json_dict = [&](const json& obj) {
    if (!obj.is_object()) return;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
      if (it.value().is_number()) cur_vals[it.key()] = it.value().get<double>();
    }
  };
  const std::string payload_m = resolve_payload_model_name(*cell);
  if (cell->payload.is_object() &&
      (cell->state == wb::CellState::Clean || payload_m == mname)) {
    if (cell->payload.contains("dynamics_range") && cell->payload["dynamics_range"].is_object() &&
        cell->payload["dynamics_range"].contains("params")) {
      merge_json_dict(cell->payload["dynamics_range"]["params"]);
    }
    if (cell->payload.contains("params")) merge_json_dict(cell->payload["params"]);
    if (cell->payload.contains("mosaic_summary") && cell->payload["mosaic_summary"].is_object() &&
        cell->payload["mosaic_summary"].contains("subnets") &&
        cell->payload["mosaic_summary"]["subnets"].is_array() &&
        !cell->payload["mosaic_summary"]["subnets"].empty()) {
      const auto& subs = cell->payload["mosaic_summary"]["subnets"];
      const std::string req_name =
          cell->params.is_object() ? cell->params.value("name", std::string()) : "";
      const json* target_sn = nullptr;
      if (!req_name.empty()) {
        for (const auto& sn : subs) {
          if (sn.value("name", std::string()) == req_name) {
            target_sn = &sn;
            break;
          }
        }
      }
      if (!target_sn) target_sn = &subs.back();
      if (target_sn->contains("model_params")) merge_json_dict((*target_sn)["model_params"]);
    }
  }
  const std::string dict_key =
      (cell->tool_id == "mosaic.add_subnetwork") ? "model_params" : "params";
  if (cell->params.is_object() && cell->params.contains(dict_key)) {
    merge_json_dict(cell->params[dict_key]);
  }

  auto& st = ui_state();
  st.model_params_rows.clear();
  for (const auto& mp : cat->params) {
    ModelParamEditRow row;
    row.name = mp.name;
    row.label = mp.label;
    row.doc = mp.doc;
    row.default_val = mp.default_val;
    row.value = cur_vals.count(mp.name) ? cur_vals[mp.name] : mp.default_val;
    row.lo = (mp.hi > mp.lo) ? std::min(mp.lo, row.value) : (row.value - 10.0);
    row.hi = (mp.hi > mp.lo) ? std::max(mp.hi, row.value) : (row.value + 10.0);
    row.step = (mp.step > 0.0) ? mp.step : 0.01;
    st.model_params_rows.push_back(std::move(row));
  }

  st.show_model_params = true;
  st.model_params_cell_id = cell_id;
  st.model_params_model_name = mname;
  st.model_params_dict_key = dict_key;
  st.model_params_filter[0] = '\0';
}

void refresh_file_picker_entries() {
  auto& st = ui_state();
  st.file_picker_entries.clear();
  std::error_code ec;
  fs::path dir(st.file_picker_dir);
  if (!fs::is_directory(dir, ec)) return;

  if (dir.has_parent_path() && dir.parent_path() != dir) {
    FilePickerEntry up;
    up.name = "..";
    up.full_path = dir.parent_path().string();
    up.ext_badge = "UP";
    up.is_dir = true;
    up.is_parent = true;
    st.file_picker_entries.push_back(std::move(up));
  }

  auto ext_badge_for = [](const fs::path& p) -> std::string {
    std::string fn = p.filename().string();
    for (char& c : fn) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (fn.size() > 7 && fn.substr(fn.size() - 7) == ".nii.gz") return "NII";
    std::string ext = p.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (ext == ".npz") return "NPZ";
    if (ext == ".zip") return "ZIP";
    if (ext == ".h5") return "H5";
    if (ext == ".csv" || ext == ".tsv") return "CSV";
    if (ext == ".txt") return "TXT";
    if (ext == ".npy") return "NPY";
    if (ext == ".obj") return "OBJ";
    if (ext == ".nii") return "NII";
    return "";
  };

  std::vector<FilePickerEntry> dirs;
  std::vector<FilePickerEntry> files;
  fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec);
  fs::directory_iterator end;
  for (; !ec && it != end; it.increment(ec)) {
    const auto& entry = *it;
    const std::string name = entry.path().filename().string();
    if (name.empty() || name[0] == '.') continue;
    std::error_code e2;
    if (entry.is_directory(e2) && !e2) {
      FilePickerEntry fe;
      fe.name = name + "/";
      fe.full_path = entry.path().string();
      fe.ext_badge = "DIR";
      fe.is_dir = true;
      dirs.push_back(std::move(fe));
    } else {
      e2.clear();
      if (entry.is_regular_file(e2) && !e2) {
        const std::string bdg = ext_badge_for(entry.path());
        if (bdg.empty()) continue;
        FilePickerEntry fe;
        fe.name = name;
        fe.full_path = entry.path().string();
        fe.ext_badge = bdg;
        std::error_code e_sz;
        const auto sz = entry.file_size(e_sz);
        fe.size_bytes = e_sz ? 0u : static_cast<uint64_t>(sz);
        fe.is_dir = false;
        files.push_back(std::move(fe));
      }
    }
  }
  auto by_name = [](const FilePickerEntry& a, const FilePickerEntry& b) { return a.name < b.name; };
  std::sort(dirs.begin(), dirs.end(), by_name);
  std::sort(files.begin(), files.end(), by_name);
  for (auto& f : files) st.file_picker_entries.push_back(std::move(f));
  for (auto& d : dirs) st.file_picker_entries.push_back(std::move(d));
}

void open_file_picker(app::AppContext& ctx, const std::string& cell_id,
                      const std::string& start_dir = "") {
  const auto* cell = ctx.session.find_cell(cell_id);
  if (!cell) return;
  auto& st = ui_state();
  st.show_file_picker = true;
  st.file_picker_cell_id = cell_id;
  st.file_picker_query[0] = '\0';

  std::error_code ec;
  fs::path dir;
  std::string cur_path;
  if (cell->params.is_object() && cell->params.contains("path") &&
      cell->params["path"].is_string()) {
    cur_path = cell->params["path"].get<std::string>();
  }
  std::snprintf(st.file_picker_path_buf, sizeof(st.file_picker_path_buf), "%s", cur_path.c_str());

  if (!start_dir.empty() && fs::is_directory(start_dir, ec)) {
    dir = fs::path(start_dir);
  } else if (!cur_path.empty()) {
    fs::path prev(cur_path);
    if (fs::is_directory(prev, ec)) dir = prev;
    else if (prev.has_parent_path() && fs::is_directory(prev.parent_path(), ec)) {
      dir = prev.parent_path();
    }
  }
  if (dir.empty()) {
    if (!st.file_picker_dir.empty() && fs::is_directory(st.file_picker_dir, ec)) {
      dir = fs::path(st.file_picker_dir);
    } else {
      dir = fs::current_path(ec);
    }
  }
  st.file_picker_dir = dir.string();
  refresh_file_picker_entries();
}

void submit_file_picker_path(app::AppContext& ctx, const std::string& raw_path) {
  auto& st = ui_state();
  std::string path = raw_path;
  if (path.size() >= 2 && path[0] == '~' && (path[1] == '/' || path[1] == '\\')) {
    if (const char* home = std::getenv("HOME")) {
      path = std::string(home) + path.substr(1);
    }
  }
  std::error_code ec;
  if (fs::is_directory(path, ec)) {
    std::string canon = fs::canonical(path, ec).string();
    st.file_picker_dir = canon.empty() ? path : canon;
    st.file_picker_query[0] = '\0';
    refresh_file_picker_entries();
    return;
  }
  if (!fs::exists(path, ec) && !st.file_picker_dir.empty()) {
    fs::path rel = fs::path(st.file_picker_dir) / path;
    if (fs::is_directory(rel, ec)) {
      st.file_picker_dir = rel.string();
      st.file_picker_query[0] = '\0';
      refresh_file_picker_entries();
      return;
    }
    if (fs::exists(rel, ec)) path = rel.string();
  }

  const std::string cid = st.file_picker_cell_id;
  st.show_file_picker = false;
  if (!cid.empty() && !path.empty() && ctx.session.find_cell(cid) != nullptr) {
    ctx.session.set_cell_param(cid, "path", path);
    if (const auto* c = ctx.session.find_cell(cid)) {
      if (c->state != wb::CellState::Clean) {
        ctx.session.run_cell(cid, /*cascade_downstream=*/true, /*force_sync=*/false);
      }
    }
    ctx.refresh_project_state();
    ctx.toast("Importing: " + fs::path(path).filename().string());
  }
}

void open_rename_session_modal(const app::AppContext& ctx) {
  auto& st = ui_state();
  std::snprintf(st.rename_session_buf, sizeof(st.rename_session_buf), "%s",
                ctx.session.title().c_str());
  st.show_rename_session_modal = true;
  st.rename_session_focus = true;
}

void open_rename_branch_modal(const app::AppContext& ctx, const std::string& branch_id = "") {
  auto& st = ui_state();
  const std::string target_id = branch_id.empty() ? ctx.session.active_branch_id() : branch_id;
  std::string cur_name = target_id;
  for (const auto& b : ctx.session.branches()) {
    if (b.id == target_id) {
      cur_name = b.name;
      break;
    }
  }
  st.rename_branch_id = target_id;
  std::snprintf(st.rename_branch_buf, sizeof(st.rename_branch_buf), "%s", cur_name.c_str());
  st.show_rename_branch_modal = true;
  st.rename_branch_focus = true;
}

void open_library_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  ctx.refresh_project_state();
  st.show_library_modal = true;
  st.library_rename_gid.clear();
  st.library_confirm_del_gid.clear();
}

// ---------------------------------------------------------------------------
// Stream Mutations: Append-to-Tail, Two-Zone Welcome, Branching, DragDrop
// ---------------------------------------------------------------------------

void insert_suggested_item(app::AppContext& ctx, const wb::SuggestedItem& item) {
  // Always append to the tail of the active branch (after_cell_id = "")
  // so incremental pipes never splice into an earlier focused cell.
  if (item.is_workflow) {
    const auto ids = ctx.session.add_workflow(item.id, "", /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.back();
      ctx.scroll_to_cell_id = ids.back();
      ctx.refresh_project_state();
      ctx.toast("Expanded workflow " + item.id + " (" + std::to_string(ids.size()) + " cells)");
    }
  } else {
    const bool is_import = (item.id == "data.import_file");
    const std::string cid =
        ctx.session.add_cell(item.id, json::object(), "", /*auto_run=*/!is_import);
    if (!cid.empty()) {
      if (!is_import) {
        if (const auto* added = ctx.session.find_cell(cid)) {
          if (added->state == wb::CellState::Pending) {
            ctx.session.run_cell(cid, /*cascade_downstream=*/false, /*force_sync=*/false);
          }
        }
      }
      ctx.focused_cell_id = cid;
      ctx.scroll_to_cell_id = cid;
      ctx.refresh_project_state();
      if (is_import) {
        open_file_picker(ctx, cid);
      } else {
        ctx.toast("Added " + cid + ": " + item.id);
      }
    }
  }
}

void launch_atomic_brick(app::AppContext& ctx, int brick_idx) {
  if (brick_idx == 0) {
    // Load TVB 76-region human connectome
    const std::string c1 = ctx.session.add_cell(
        "data.load_tvb_dataset", {{"dataset", "conn_76"}}, "", /*auto_run=*/false);
    if (!c1.empty()) {
      ctx.focused_cell_id = c1;
      ctx.scroll_to_cell_id = c1;
      ctx.session.run_cell(c1, /*cascade_downstream=*/false, /*force_sync=*/false);
    }
    ctx.refresh_project_state();
    ctx.toast("Loading TVB Default 76-Region Connectome...");
  } else if (brick_idx == 1) {
    // Import Local File (.npz/.zip/.h5/...)
    const std::string c1 =
        ctx.session.add_cell("data.import_file", json::object(), "", /*auto_run=*/false);
    if (!c1.empty()) {
      ctx.focused_cell_id = c1;
      ctx.scroll_to_cell_id = c1;
      ctx.refresh_project_state();
      open_file_picker(ctx, c1);
    }
  } else if (brick_idx == 2) {
    // Configure Neural Mass Regime
    const std::string c1 =
        ctx.session.add_cell("model.configure", json::object(), "", /*auto_run=*/true);
    if (!c1.empty()) {
      ctx.focused_cell_id = c1;
      ctx.scroll_to_cell_id = c1;
    }
    ctx.refresh_project_state();
    ctx.toast("Created Neural Mass Regime — pick a preset or click [Params...]");
  } else if (brick_idx == 3) {
    // New Synthetic Connectome
    const std::string c1 =
        ctx.session.add_cell("conn.synthetic", json::object(), "", /*auto_run=*/true);
    if (!c1.empty()) {
      ctx.focused_cell_id = c1;
      ctx.scroll_to_cell_id = c1;
    }
    ctx.refresh_project_state();
    ctx.toast("Created Synthetic Connectome — add mosaic.add_subnetwork next");
  }
}

void launch_template_workflow(app::AppContext& ctx, int wf_idx) {
  if (wf_idx == 0) {
    const auto ids =
        ctx.session.add_workflow("workflow.corticothalamic_sweep", "", /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.back();
      ctx.scroll_to_cell_id = ids.back();
    }
    ctx.toast("Expanded Corticothalamic Sweep — run queued sweep or click Run Stale");
  } else if (wf_idx == 1) {
    const auto ids =
        ctx.session.add_workflow("workflow.mpr_bifurcation_map", "", /*auto_run=*/true);
    if (!ids.empty()) {
      ctx.focused_cell_id = ids.front();
      ctx.scroll_to_cell_id = ids.front();
    }
    ctx.toast("Launched MPR Bifurcation Map (3 reactive cells)");
  } else if (wf_idx == 2) {
    const std::string c1 =
        ctx.session.add_cell("data.create_synthetic_kit", json::object(), "", true);
    const std::string c2 = ctx.session.add_cell("viz.brain", json::object(), "", true);
    ctx.focused_cell_id = c2.empty() ? c1 : c2;
    ctx.scroll_to_cell_id = ctx.focused_cell_id;
    ctx.toast("Created Synthetic Brain Kit + Live 3D Brain");
  }
  ctx.refresh_project_state();
}

void fork_after_cell(app::AppContext& ctx, const std::string& after_id) {
  ctx.session.fork_branch(after_id);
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
    if (payload->Data != nullptr && payload->DataSize > 0) {
      const char* raw = static_cast<const char*>(payload->Data);
      const size_t max_len = static_cast<size_t>(payload->DataSize);
      const std::string dropped(raw, ::strnlen(raw, max_len));
      auto rec = (!dropped.empty() && ctx.dao) ? ctx.dao->find_record(dropped) : std::nullopt;
      if (rec && wb::datatype_matches_filter(rec->type, datatype_filter)) {
        ctx.session.set_cell_binding(cell_id, port_name, "gid:" + dropped);
        ctx.refresh_project_state();
        ctx.toast("Bound " + port_name + " <- [" + short_badge(rec->type) + "] " + rec->title);
      } else {
        ctx.toast("Incompatible datatype for port '" + port_name + "' (expects " +
                  (datatype_filter.empty() ? "any" : datatype_filter) + ")");
      }
    }
  }
  ImGui::EndDragDropTarget();
}

void set_model_param_cleanly(app::AppContext& ctx, const wb::SessionCell& cell,
                             const std::string& chosen_model) {
  const std::string cid = cell.id;
  json patch = {{"model", chosen_model}};
  bool disabled_dyn_toast = false;

  if (cell.tool_id == "model.configure") {
    patch["preset"] = "custom";
    patch["params"] = json::object();
  } else if (cell.tool_id.rfind("dyn.", 0) == 0) {
    patch["params"] = json::object();
    patch["inherit_mosaic"] = false;
    patch["dyn_range"] = "";
    if (const auto* entry = find_model_entry(chosen_model); entry && !entry->params.empty()) {
      auto pick_default_params = [&]() -> std::vector<const ModelParamMeta*> {
        static const char* kPref[] = {"eta", "a", "I", "Iext", "P", "x0", "J", "b", "omega", "Delta", "tau"};
        std::vector<const ModelParamMeta*> chosen;
        for (const char* name : kPref) {
          for (const auto& pm : entry->params) {
            if (pm.name == name) {
              chosen.push_back(&pm);
              break;
            }
          }
          if (chosen.size() >= 2u) break;
        }
        for (const auto& pm : entry->params) {
          if (chosen.size() >= 2u) break;
          bool dup = false;
          for (const auto* ex : chosen) {
            if (ex->name == pm.name) { dup = true; break; }
          }
          if (!dup) chosen.push_back(&pm);
        }
        return chosen;
      };
      const auto defaults = pick_default_params();
      if (cell.tool_id == "dyn.continue_1d" && !defaults.empty()) {
        const auto* p0 = defaults[0];
        patch["param_name"] = p0->name;
        patch["p_min"] = (p0->hi > p0->lo) ? p0->lo : (p0->default_val - 2.0);
        patch["p_max"] = (p0->hi > p0->lo) ? p0->hi : (p0->default_val + 2.0);
      } else if (cell.tool_id == "dyn.continue_codim2" && !defaults.empty()) {
        const auto* p0 = defaults[0];
        const auto* p1 = (defaults.size() > 1u) ? defaults[1] : defaults[0];
        patch["param1"] = p0->name;
        patch["param2"] = p1->name;
        patch["p1_min"] = (p0->hi > p0->lo) ? p0->lo : (p0->default_val - 2.0);
        patch["p1_max"] = (p0->hi > p0->lo) ? p0->hi : (p0->default_val + 2.0);
        patch["p2_min"] = (p1->hi > p1->lo) ? p1->lo : (p1->default_val - 2.0);
        patch["p2_max"] = (p1->hi > p1->lo) ? p1->hi : (p1->default_val + 2.0);
      }
    }
  } else if (cell.tool_id == "mosaic.add_subnetwork") {
    patch["model_params"] = json::object();
    const bool apply_dyn = cell.params.is_object() ? cell.params.value("apply_dyn", true) : true;
    auto dit = cell.input_bindings.find("dyn_range");
    if (apply_dyn && dit != cell.input_bindings.end() && !dit->second.empty()) {
      std::string bound_model;
      const std::string& tgt = dit->second;
      if (tgt.rfind("cell:", 0) == 0) {
        if (const auto* src = ctx.session.find_cell(tgt.substr(5))) {
          bound_model = resolve_active_model_name(*src);
        }
      } else {
        bound_model = resolve_active_model_name(cell);
      }
      if (bound_model.empty() || bound_model != chosen_model) {
        patch["apply_dyn"] = false;
        disabled_dyn_toast = true;
      }
    }
  }

  ctx.session.set_cell_params(cid, patch);
  ctx.refresh_project_state();
  if (disabled_dyn_toast) {
    ctx.toast("Disabled use_dyn so model '" + chosen_model + "' overrides bound regime");
  }
}

// Inline text input widget with persistent local buffer per (cell, scope, param)
bool render_inline_text_param(app::AppContext& ctx, const wb::SessionCell& cell,
                              const std::string& param_name, const char* hint,
                              float width, const char* scope = "card",
                              bool auto_run_on_commit = false) {
  auto& st = ui_state();
  const std::string buf_key =
      cell.id + ":" + std::string(scope ? scope : "card") + ":" + param_name;
  const std::string cur_val =
      (cell.params.is_object() && cell.params.contains(param_name) &&
       cell.params[param_name].is_string())
          ? cell.params[param_name].get<std::string>()
          : std::string();

  auto [it, inserted] = st.inline_text_bufs.emplace(buf_key, cur_val);
  std::string& stored = it->second;
  char buf[4096];
  std::snprintf(buf, sizeof(buf), "%s", stored.c_str());

  ImGui::PushID(("itxt_" + param_name).c_str());
  ImGui::SetNextItemWidth(width);
  const bool enter = ImGui::InputTextWithHint(
      "##txt", hint, buf, sizeof(buf), ImGuiInputTextFlags_EnterReturnsTrue);
  const bool active = ImGui::IsItemActive();
  const bool edited = ImGui::IsItemEdited();
  const bool deact_after = ImGui::IsItemDeactivatedAfterEdit();

  if (edited || active) {
    stored = buf;
  } else if (!deact_after && !enter) {
    stored = cur_val;
  }

  bool committed = false;
  if (enter || deact_after) {
    ctx.focused_cell_id = cell.id;
    const std::string new_val(buf);
    stored = new_val;
    if (new_val != cur_val || (enter && auto_run_on_commit && !new_val.empty())) {
      if (cell.tool_id == "param.space" && param_name == "axis0_key") {
        ctx.session.set_cell_params(
            cell.id, json{{"axis0_key", new_val}, {"axis0_lo", 0.0}, {"axis0_hi", 0.0}});
      } else if (cell.tool_id == "param.space" && param_name == "axis1_key") {
        ctx.session.set_cell_params(
            cell.id, json{{"axis1_key", new_val}, {"axis1_lo", 0.0}, {"axis1_hi", 0.0}});
      } else {
        ctx.session.set_cell_param(cell.id, param_name, new_val);
      }
      if (auto_run_on_commit && !new_val.empty()) {
        if (const auto* c = ctx.session.find_cell(cell.id)) {
          if (c->state != wb::CellState::Clean) {
            ctx.session.run_cell(cell.id, /*cascade_downstream=*/true, /*force_sync=*/false);
          }
        }
      }
      ctx.refresh_project_state();
      committed = true;
    }
  }
  ImGui::PopID();
  return committed;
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
    if (ImGui::MenuItem("Project Library...")) {
      open_library_modal(ctx);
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
        ImGui::PushID(static_cast<int>(p.id));
        if (ImGui::MenuItem(p.name.c_str(), nullptr, is_cur) && !is_cur) {
          pending_proj = p;
        }
        ImGui::PopID();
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
    if (ImGui::MenuItem("Rename Session...")) {
      open_rename_session_modal(ctx);
    }
    if (ImGui::MenuItem("Rename Active Branch...")) {
      open_rename_branch_modal(ctx);
    }
    if (ImGui::MenuItem("Fork Branch")) {
      fork_after_cell(ctx, ctx.focused_cell_id);
    }
    if (ImGui::MenuItem("Project Library...")) {
      open_library_modal(ctx);
    }
    ImGui::Separator();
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
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(5.0f, 4.0f));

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

    // 1b. Editable Session Title button -> Rename Session modal
    ImGui::SameLine();
    {
      const std::string title_lbl = trunc_str(ctx.session.title(), 22) + "##ren_sess_btn";
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.bg_child.x, pal.bg_child.y, pal.bg_child.z, 0.85f));
      if (ImGui::Button(title_lbl.c_str())) {
        open_rename_session_modal(ctx);
      }
      ImGui::PopStyleColor();
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Session Title: %s\nClick to rename session", ctx.session.title().c_str());
      }
    }

    ImGui::SameLine();

    // 2. Branch selector dropdown + Rename + "+ Fork"
    {
      const std::string br_label = "\xE2\x91\x82 " + active_branch_name(ctx.session);
      ImGui::SetNextItemWidth(116.0f);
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
        ImGui::Separator();
        if (ImGui::Selectable("Rename Active Branch...##br_ren_item")) {
          open_rename_branch_modal(ctx);
        }
        ImGui::EndCombo();
      }
      ImGui::SameLine();
      if (ImGui::Button("Ren##br_ren")) {
        open_rename_branch_modal(ctx);
      }
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Rename branch '%s'", active_branch_name(ctx.session).c_str());
      }
      ImGui::SameLine();
      if (ImGui::Button("+Fork")) {
        fork_after_cell(ctx, ctx.focused_cell_id);
      }
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Fork a new branch after the focused cell");
      }
    }

    ImGui::SameLine();

    // 2b. Cross-Session Project Library button
    {
      const std::string lib_lbl =
          "Library (" + std::to_string(ctx.project_records.size()) + ")##top_lib";
      ImGui::PushStyleColor(ImGuiCol_Button,
                            ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.20f));
      ImGui::PushStyleColor(ImGuiCol_Border, pal.secondary);
      if (ImGui::Button(lib_lbl.c_str())) {
        open_library_modal(ctx);
      }
      ImGui::PopStyleColor(2);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Open Cross-Session Project Library (bind, spawn cell, rename, jump, delete)");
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

      ImGui::SetNextItemWidth(96.0f);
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
      if (ImGui::Button(on ? "ALWAYS RERUN: ON##always_rerun" : "ALWAYS RERUN##always_rerun")) {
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
      const std::string lbl = "\xE2\x96\xB6 Run Stale (" + std::to_string(n_stale) + ")##run_stale";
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
      if (ImGui::Button((q_lbl + "##queue_pill").c_str())) {
        ctx.show_queue_panel = !ctx.show_queue_panel;
      }
      ImGui::PopStyleColor(2);
      if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Open Work Queue & ETA panel (F9 / Cmd+J)");
      }

      ImGui::SameLine();
      const bool left_on = ctx.show_left_sidebar;
      if (left_on) {
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      }
      if (ImGui::Button("L##tog_l")) ctx.show_left_sidebar = !ctx.show_left_sidebar;
      if (left_on) ImGui::PopStyleColor();
      if (ImGui::IsItemHovered()) ImGui::SetTooltip("Toggle Left Sidebar (Cmd/Ctrl+B)");

      ImGui::SameLine();
      const bool right_on = ctx.show_right_sidebar;
      if (right_on) {
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      }
      if (ImGui::Button("R##tog_r")) ctx.show_right_sidebar = !ctx.show_right_sidebar;
      if (right_on) ImGui::PopStyleColor();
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
    if (ImGui::BeginPopupContextItem(("br_ctx_" + b.id).c_str())) {
      if (ImGui::MenuItem("Rename Branch...")) {
        open_rename_branch_modal(ctx, b.id);
      }
      ImGui::EndPopup();
    }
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

  // C. PROJECT DATA (N) — clickable header opens Cross-Session Project Library + DragDrop "TVB_GID"
  {
    const std::string hdr_lbl =
        "PROJECT DATA (" + std::to_string(ctx.project_records.size()) + ")##pdata_hdr";
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0, 0, 0, 0));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                          ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.22f));
    ImGui::PushStyleColor(ImGuiCol_Text, pal.secondary);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(2.0f, 1.0f));
    if (ImGui::SmallButton(hdr_lbl.c_str())) {
      open_library_modal(ctx);
    }
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(3);
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Click to open Cross-Session Project Library");
    }
  }
  ImGui::SameLine(std::max(140.0f, ImGui::GetContentRegionAvail().x - 36.0f));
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
        const std::string orig = dao::ProjectDao::extract_origin_session_id(r);
        ImGui::SetTooltip("[%s] %s\n%s%s\nDrag onto a cell input chip to bind",
                          r.type.c_str(), r.title.c_str(), r.shape_summary.c_str(),
                          orig.empty() ? "" : ("\nOrigin session: #" + orig).c_str());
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
// 4. Cell Visualization Helpers (3D OpenGL Brain + Mosaic Banner)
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

  auto& st = ui_state();
  if (ctx.dao) {
    auto try_load = [&](const std::string& gid, auto& target_opt, auto loader) {
      if (gid.empty()) return;
      if (target_opt && target_opt->gid.str() == gid) return;
      if (st.failed_viz_gids.count(gid)) return;
      if (auto dt = loader(gid)) {
        target_opt = std::move(*dt);
      } else {
        st.failed_viz_gids.insert(gid);
      }
    };
    try_load(conn_gid, ctx.active_conn,
             [&](const std::string& g) { return ctx.dao->load_connectivity(g); });
    try_load(surf_gid, ctx.active_surf,
             [&](const std::string& g) { return ctx.dao->load_surface(g); });
    try_load(rm_gid, ctx.active_rm,
             [&](const std::string& g) { return ctx.dao->load_region_mapping(g); });
    try_load(sensors_gid, ctx.active_sensors,
             [&](const std::string& g) { return ctx.dao->load_sensors(g); });
    try_load(tracts_gid, ctx.active_tracts,
             [&](const std::string& g) { return ctx.dao->load_tracts(g); });
    try_load(ts_gid, ctx.active_ts,
             [&](const std::string& g) { return ctx.dao->load_timeseries(g); });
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

  const std::string vp_id = "gl_brain_" + cell.id;
  ctx.gl_viewport.render(vp_id.c_str(), bsc, ImVec2(-1.0f, 340.0f));

  if (bsc.timeseries && bsc.timeseries->shape[0] > 1) {
    if (ImGui::SmallButton(ctx.gl_viewport.playing ? "Pause##play_toggle" : "Play##play_toggle")) {
      ctx.gl_viewport.playing = !ctx.gl_viewport.playing;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(200.0f);
    ImGui::SliderInt("Time##ts_scrub", &ctx.gl_viewport.scrub_time_idx, 0,
                     static_cast<int>(bsc.timeseries->shape[0] - 1));
  }
}

void render_mosaic_pipeline_banner(const wb::SessionCell& cell, const char* id_prefix = "card") {
  if (!cell.payload.is_object() || !cell.payload.contains("mosaic_summary") ||
      !cell.payload["mosaic_summary"].is_object()) {
    return;
  }
  const auto& pal = ui::active_palette();
  const auto& ms = cell.payload["mosaic_summary"];
  const size_t n_sub = ms.value("n_subnets", size_t(0));
  const size_t n_proj = ms.value("n_projections", size_t(0));
  const int64_t cov = ms.value("covered_nodes", int64_t(0));
  const int64_t tot = ms.value("n_regions", cov);
  const int64_t unass = ms.value("unassigned_nodes", int64_t(0));
  const bool ovlp = ms.value("has_overlap", false);

  std::string pipe = "Mosaic: ";
  if (ms.contains("subnets") && ms["subnets"].is_array()) {
    for (size_t si = 0; si < ms["subnets"].size(); ++si) {
      const auto& sn = ms["subnets"][si];
      if (si > 0) pipe += " + ";
      pipe += "s" + std::to_string(si) + ":" + sn.value("name", std::string()) +
              "(" + std::to_string(sn.value("n_nodes", 0)) + "n)";
    }
  }
  pipe += "  \xC2\xB7  " + std::to_string(n_proj) + (n_proj == 1u ? " proj" : " projs");
  if (ms.contains("inter_projections") && ms["inter_projections"].is_array() &&
      !ms["inter_projections"].empty()) {
    pipe += " (";
    for (size_t pi = 0; pi < ms["inter_projections"].size() && pi < 4u; ++pi) {
      const auto& ip = ms["inter_projections"][pi];
      if (pi > 0) pipe += ",";
      pipe += std::to_string(ip.value("src_subnet", 0)) + "\xE2\x86\x92" +
              std::to_string(ip.value("tgt_subnet", 0));
    }
    if (ms["inter_projections"].size() > 4u) pipe += ",...";
    pipe += ")";
  }
  pipe += "  \xC2\xB7  " + std::to_string(cov) + "/" + std::to_string(tot) + " nodes";

  const ImVec4 border_col =
      (cell.state == wb::CellState::Error)
          ? pal.danger
          : ((ovlp || unass > 0 || cell.state == wb::CellState::Stale) ? pal.warn : pal.border);
  ImGui::PushStyleColor(ImGuiCol_ChildBg,
                        ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.08f));
  ImGui::PushStyleColor(ImGuiCol_Border, border_col);
  if (ImGui::BeginChild((std::string("##mosa_banner_") + id_prefix + "_" + cell.id).c_str(),
                        ImVec2(-1.0f, 0.0f),
                        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
                        ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
    if (cell.state != wb::CellState::Clean) {
      const char* sbadge = (cell.state == wb::CellState::Error)
                               ? "(error)"
                               : ((cell.state == wb::CellState::Stale) ? "(stale)" : "(pending)");
      const ImVec4 scol = (cell.state == wb::CellState::Error) ? pal.danger : pal.warn;
      ImGui::TextColored(scol, "%s", sbadge);
      ImGui::SameLine(0.0f, 6.0f);
    }
    ImGui::PushStyleColor(ImGuiCol_Text, pal.secondary);
    ImGui::TextWrapped("%s", pipe.c_str());
    ImGui::PopStyleColor();
    if (ovlp) {
      ImGui::PushStyleColor(ImGuiCol_Text, pal.warn);
      if (cell.tool_id == "mosaic.add_subnetwork") {
        if (std::string(id_prefix) == "insp") {
          ImGui::TextWrapped(
              "WARNING: Overlapping nodes across subnets — click [Assign Regions...] -> [Free]");
        } else {
          ImGui::TextWrapped(
              "WARNING: Overlapping nodes across subnets — click [Nodes] -> [Free]");
        }
      } else {
        ImGui::TextWrapped(
            "WARNING: Overlapping nodes across subnets — adjust region assignments on the upstream mosaic.add_subnetwork cell");
      }
      ImGui::PopStyleColor();
    } else if (unass > 0) {
      ImGui::PushStyleColor(ImGuiCol_Text, pal.warn);
      ImGui::TextWrapped(
          "WARNING: %lld/%lld nodes unassigned — add [+mosaic.add_subnetwork] (auto-claims free nodes)",
          static_cast<long long>(unass), static_cast<long long>(tot));
      ImGui::PopStyleColor();
    } else if (n_sub >= 2u && n_proj == 0u && cell.tool_id != "sim.run_mosaic") {
      ImGui::PushStyleColor(ImGuiCol_Text, pal.text_dim);
      ImGui::TextWrapped(
          "INFO: %zu subnets uncoupled — add [+mosaic.add_projection] to connect them",
          n_sub);
      ImGui::PopStyleColor();
    }
  }
  ImGui::EndChild();
  ImGui::PopStyleColor(2);
}

// ---------------------------------------------------------------------------
// 5. Center Cell Stream Card & Granular Inline Controls
// ---------------------------------------------------------------------------

void render_binding_chip(app::AppContext& ctx, const wb::SessionCell& cell,
                         const wb::ToolParamSpec& p, const std::function<void(float)>& place_chip) {
  const auto& pal = ui::active_palette();
  std::string bound;
  if (auto it = cell.input_bindings.find(p.name); it != cell.input_bindings.end()) {
    bound = it->second;
  }
  const std::string lbl =
      short_param_label(p.name) + " <- " +
      format_binding_target(ctx, bound, p.datatype_filter);
  const float btn_w = std::clamp(ImGui::CalcTextSize(lbl.c_str()).x + 18.0f, 92.0f, 220.0f);
  place_chip(btn_w);
  ImGui::PushID(("bc_" + p.name).c_str());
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
}

const wb::ToolParamSpec* find_param_spec(const wb::ToolSpec& spec, const std::string& name) {
  for (const auto& p : spec.params) {
    if (p.name == name) return &p;
  }
  return nullptr;
}

void render_enum_chip(app::AppContext& ctx, const wb::SessionCell& cell,
                      const wb::ToolParamSpec& p, const std::function<void(float)>& place_chip,
                      float width = 136.0f) {
  if (p.enum_choices.empty()) return;
  const bool use_resolved_model =
      (p.name == "model" &&
       (cell.tool_id == "model.configure" || cell.tool_id == "mosaic.add_subnetwork" ||
        cell.tool_id.rfind("dyn.", 0) == 0));
  const std::string cur =
      use_resolved_model
          ? resolve_active_model_name(cell)
          : ((cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_string())
                 ? cell.params[p.name].get<std::string>()
                 : (p.default_value.is_string() ? p.default_value.get<std::string>()
                                                : p.enum_choices.front()));
  place_chip(width + 10.0f);
  ImGui::PushID(("ec_" + p.name).c_str());
  ImGui::SetNextItemWidth(width);
  const std::string preview = short_param_label(p.name) + ": " + (cur.empty() ? "all" : cur);
  if (ImGui::BeginCombo("##e", preview.c_str())) {
    for (const auto& ch : p.enum_choices) {
      const std::string clbl = ch.empty() ? "(all)" : ch;
      if (ImGui::Selectable((clbl + "##" + ch).c_str(), ch == cur)) {
        ctx.focused_cell_id = cell.id;
        if (p.name == "model") {
          set_model_param_cleanly(ctx, cell, ch);
        } else if (cell.tool_id == "model.configure" && p.name == "preset") {
          ctx.session.set_cell_params(
              cell.id, json{{"preset", ch}, {"label", ""}, {"params", json::object()}});
          ctx.refresh_project_state();
        } else {
          ctx.session.set_cell_param(cell.id, p.name, ch);
          ctx.refresh_project_state();
        }
      }
    }
    ImGui::EndCombo();
  }
  if (ImGui::IsItemHovered() && !p.description.empty()) {
    ImGui::SetTooltip("%s: %s", p.label.c_str(), p.description.c_str());
  }
  ImGui::PopID();
}

void render_float_chip(app::AppContext& ctx, const wb::SessionCell& cell,
                       const wb::ToolParamSpec& p, const std::function<void(float)>& place_chip,
                       float width = 128.0f) {
  if (!p.has_range || p.max_val <= p.min_val) return;
  const float param_v = static_cast<float>(
      (cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_number())
          ? cell.params[p.name].get<double>()
          : (p.default_value.is_number() ? p.default_value.get<double>() : p.min_val));
  const bool defer_commit = is_disk_writing_tool(cell.tool_id);
  auto& st = ui_state();
  const std::string drag_key = cell.id + ":card:" + p.name;
  float v = param_v;
  if (defer_commit) {
    if (auto dit = st.slider_drag_preview.find(drag_key); dit != st.slider_drag_preview.end()) {
      v = static_cast<float>(dit->second);
    }
  }
  const float lo = std::min(static_cast<float>(p.min_val), v);
  const float hi = std::max(static_cast<float>(p.max_val), v);
  place_chip(width + 10.0f);
  ImGui::PushID(("fc_" + p.name).c_str());
  ImGui::SetNextItemWidth(width);
  const std::string fmt = short_param_label(p.name) + ": %.3g";
  const bool changed = ImGui::SliderFloat("##f", &v, lo, hi, fmt.c_str());
  if (defer_commit) {
    if (changed) {
      ctx.focused_cell_id = cell.id;
      st.slider_drag_preview[drag_key] = static_cast<double>(v);
    }
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      const double commit_v = st.slider_drag_preview.count(drag_key)
                                  ? st.slider_drag_preview[drag_key]
                                  : static_cast<double>(v);
      st.slider_drag_preview.erase(drag_key);
      ctx.focused_cell_id = cell.id;
      ctx.session.set_cell_param(cell.id, p.name, commit_v);
      ctx.refresh_project_state();
    } else if (!ImGui::IsItemActive()) {
      st.slider_drag_preview.erase(drag_key);
    }
  } else if (changed) {
    ctx.focused_cell_id = cell.id;
    ctx.session.set_cell_param(cell.id, p.name, static_cast<double>(v));
    ctx.refresh_project_state();
  }
  ImGui::PopID();
}

void render_int_chip(app::AppContext& ctx, const wb::SessionCell& cell,
                     const wb::ToolParamSpec& p, const std::function<void(float)>& place_chip,
                     float width = 116.0f) {
  if (!p.has_range || p.max_val <= p.min_val) return;
  const int param_v = static_cast<int>(
      (cell.params.is_object() && cell.params.contains(p.name) && cell.params[p.name].is_number())
          ? cell.params[p.name].get<int64_t>()
          : (p.default_value.is_number() ? p.default_value.get<int64_t>()
                                         : static_cast<int64_t>(p.min_val)));
  const bool defer_commit = is_disk_writing_tool(cell.tool_id);
  auto& st = ui_state();
  const std::string drag_key = cell.id + ":card:" + p.name;
  int v = param_v;
  if (defer_commit) {
    if (auto dit = st.slider_drag_preview.find(drag_key); dit != st.slider_drag_preview.end()) {
      v = static_cast<int>(std::llround(dit->second));
    }
  }
  place_chip(width + 10.0f);
  ImGui::PushID(("ic_" + p.name).c_str());
  ImGui::SetNextItemWidth(width);
  const std::string fmt = short_param_label(p.name) + ": %d";
  const bool changed = ImGui::SliderInt("##i", &v, static_cast<int>(p.min_val),
                                        static_cast<int>(p.max_val), fmt.c_str());
  if (defer_commit) {
    if (changed) {
      ctx.focused_cell_id = cell.id;
      st.slider_drag_preview[drag_key] = static_cast<double>(v);
    }
    if (ImGui::IsItemDeactivatedAfterEdit()) {
      const int commit_v = st.slider_drag_preview.count(drag_key)
                               ? static_cast<int>(std::llround(st.slider_drag_preview[drag_key]))
                               : v;
      st.slider_drag_preview.erase(drag_key);
      ctx.focused_cell_id = cell.id;
      ctx.session.set_cell_param(cell.id, p.name, commit_v);
      ctx.refresh_project_state();
    } else if (!ImGui::IsItemActive()) {
      st.slider_drag_preview.erase(drag_key);
    }
  } else if (changed) {
    ctx.focused_cell_id = cell.id;
    ctx.session.set_cell_param(cell.id, p.name, v);
    ctx.refresh_project_state();
  }
  ImGui::PopID();
}

void render_bool_chip(app::AppContext& ctx, const wb::SessionCell& cell,
                      const wb::ToolParamSpec& p, const std::function<void(float)>& place_chip) {
  bool bv = (cell.params.is_object() && cell.params.contains(p.name) &&
             cell.params[p.name].is_boolean())
                ? cell.params[p.name].get<bool>()
                : (p.default_value.is_boolean() ? p.default_value.get<bool>() : false);
  const std::string lbl = short_param_label(p.name);
  place_chip(ImGui::CalcTextSize(lbl.c_str()).x + 34.0f);
  ImGui::PushID(("blc_" + p.name).c_str());
  if (ImGui::Checkbox(lbl.c_str(), &bv)) {
    ctx.focused_cell_id = cell.id;
    ctx.session.set_cell_param(cell.id, p.name, bv);
    ctx.refresh_project_state();
  }
  if (ImGui::IsItemHovered() && !p.description.empty()) {
    ImGui::SetTooltip("%s", p.description.c_str());
  }
  ImGui::PopID();
}

void render_param_space_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell,
                                        const wb::ToolSpec& spec) {
  const auto& pal = ui::active_palette();
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  bool first_in_row = true;
  auto place = [&](float est_w) {
    if (!first_in_row) {
      if (ImGui::GetCursorPosX() + est_w < max_x) ImGui::SameLine(0.0f, 6.0f);
    }
    first_in_row = false;
  };
  auto new_row = [&]() { first_in_row = true; };

  // Row 1: mosaic binding, dyn_range binding, seed_from_dyn checkbox
  if (const auto* pm = find_param_spec(spec, "mosaic_gid")) render_binding_chip(ctx, cell, *pm, place);
  if (const auto* pd = find_param_spec(spec, "dyn_range")) render_binding_chip(ctx, cell, *pd, place);
  if (const auto* ps = find_param_spec(spec, "seed_from_dyn")) render_bool_chip(ctx, cell, *ps, place);

  // Helper to render one axis row: [axisN: key] [distN] [stepsN] [loN] [hiN]
  auto render_axis_row = [&](int axis_idx) {
    new_row();
    const std::string k_key = (axis_idx == 0) ? "axis0_key" : "axis1_key";
    const std::string k_dist = (axis_idx == 0) ? "axis0_dist" : "axis1_dist";
    const std::string k_steps = (axis_idx == 0) ? "axis0_steps" : "axis1_steps";
    const std::string k_lo = (axis_idx == 0) ? "axis0_lo" : "axis1_lo";
    const std::string k_hi = (axis_idx == 0) ? "axis0_hi" : "axis1_hi";

    const std::string key_disp = resolve_display_param_key(cell, k_key);
    const std::string btn_lbl =
        (axis_idx == 0 ? "axis0: " : "axis1: ") + trunc_str(key_disp, 22) + "##pk_" + k_key;
    const float bw = std::clamp(ImGui::CalcTextSize(btn_lbl.c_str()).x + 14.0f, 118.0f, 220.0f);
    place(bw);
    ImGui::PushStyleColor(ImGuiCol_Button,
                          ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
    ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    if (ImGui::Button(btn_lbl.c_str(), ImVec2(bw, 0.0f))) {
      ctx.focused_cell_id = cell.id;
      open_param_picker(ctx, cell.id, k_key);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Click to open Fuzzy Parameter Name Picker (%s)",
                        axis_idx == 1 ? "or choose '(none - 1D)'" : "sweepable Mosaic parameters");
    }

    if (axis_idx == 1 && key_disp == "none") return;

    if (const auto* pd = find_param_spec(spec, k_dist)) render_enum_chip(ctx, cell, *pd, place, 108.0f);
    if (const auto* pst = find_param_spec(spec, k_steps)) render_int_chip(ctx, cell, *pst, place, 92.0f);

    const auto [dom_lo, dom_hi] = resolve_param_space_axis_domain(ctx, cell, axis_idx);
    auto [cur_lo, cur_hi] = read_param_space_axis_bounds(ctx, cell, axis_idx);
    const float slo = static_cast<float>(std::min(dom_lo, cur_lo));
    const float shi = static_cast<float>(std::max(dom_hi, cur_hi));
    const double eps = std::max(1e-4, (shi - slo) * 0.01);

    float flo = static_cast<float>(cur_lo);
    place(106.0f);
    ImGui::PushID((k_lo + "_s").c_str());
    ImGui::SetNextItemWidth(98.0f);
    if (ImGui::SliderFloat("##lo", &flo, slo, shi,
                           axis_idx == 0 ? "lo0: %.3g" : "lo1: %.3g")) {
      ctx.focused_cell_id = cell.id;
      const double nlo = std::min(static_cast<double>(flo), cur_hi - eps);
      ctx.session.set_cell_params(cell.id, json{{k_lo, nlo}, {k_hi, cur_hi}});
      ctx.refresh_project_state();
    }
    ImGui::PopID();

    float fhi = static_cast<float>(cur_hi);
    place(106.0f);
    ImGui::PushID((k_hi + "_s").c_str());
    ImGui::SetNextItemWidth(98.0f);
    if (ImGui::SliderFloat("##hi", &fhi, slo, shi,
                           axis_idx == 0 ? "hi0: %.3g" : "hi1: %.3g")) {
      ctx.focused_cell_id = cell.id;
      const double nhi = std::max(static_cast<double>(fhi), cur_lo + eps);
      ctx.session.set_cell_params(cell.id, json{{k_lo, cur_lo}, {k_hi, nhi}});
      ctx.refresh_project_state();
    }
    ImGui::PopID();
  };

  render_axis_row(0);
  render_axis_row(1);
}

void render_mosaic_subnetwork_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell,
                                              const wb::ToolSpec& spec) {
  const auto& pal = ui::active_palette();
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  bool first_in_row = true;
  auto place = [&](float est_w) {
    if (!first_in_row) {
      if (ImGui::GetCursorPosX() + est_w < max_x) ImGui::SameLine(0.0f, 6.0f);
    }
    first_in_row = false;
  };

  // Row 1: Inline subnetwork name InputText, [Nodes: ...], model combo, [Params...]
  place(130.0f);
  render_inline_text_param(ctx, cell, "name", "name (auto)", 122.0f);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Subnetwork name (e.g. cortex, thalamus)");

  {
    const std::string nsum = "Nodes: " + resolve_display_node_summary(cell) + "##np_btn";
    const float bw = std::clamp(ImGui::CalcTextSize(nsum.c_str()).x + 14.0f, 115.0f, 210.0f);
    place(bw);
    ImGui::PushStyleColor(ImGuiCol_Button,
                          ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
    ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    if (ImGui::Button(nsum.c_str(), ImVec2(bw, 0.0f))) {
      ctx.focused_cell_id = cell.id;
      open_node_picker(ctx, cell.id);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Click to open Multi-Select Region/Node Assigner");
    }
  }

  if (const auto* pm = find_param_spec(spec, "model")) {
    render_enum_chip(ctx, cell, *pm, place, 162.0f);
  }

  {
    place(86.0f);
    ImGui::PushStyleColor(ImGuiCol_Button,
                          ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.22f));
    if (ImGui::Button("Params...##mp_sub")) {
      ctx.focused_cell_id = cell.id;
      open_model_params_editor(ctx, cell.id);
    }
    ImGui::PopStyleColor();
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Open Full Model Parameter Editor for %s",
                        resolve_active_model_name(cell).c_str());
    }
  }

  // Row 2: bindings + apply_dyn + intra_a + noise_nsig
  first_in_row = true;
  if (const auto* pr = find_param_spec(spec, "dyn_range")) render_binding_chip(ctx, cell, *pr, place);
  if (const auto* pa = find_param_spec(spec, "apply_dyn")) render_bool_chip(ctx, cell, *pa, place);
  if (const auto* pc = find_param_spec(spec, "conn_gid")) render_binding_chip(ctx, cell, *pc, place);
  if (const auto* pmo = find_param_spec(spec, "mosaic_gid")) render_binding_chip(ctx, cell, *pmo, place);
  if (const auto* pi = find_param_spec(spec, "intra_a")) render_float_chip(ctx, cell, *pi, place, 118.0f);
  if (const auto* pn = find_param_spec(spec, "noise_nsig")) render_float_chip(ctx, cell, *pn, place, 110.0f);
}

void render_mosaic_projection_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell,
                                              const wb::ToolSpec& spec) {
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  bool first_in_row = true;
  auto place = [&](float est_w) {
    if (!first_in_row) {
      if (ImGui::GetCursorPosX() + est_w < max_x) ImGui::SameLine(0.0f, 6.0f);
    }
    first_in_row = false;
  };

  place(130.0f);
  render_inline_text_param(ctx, cell, "name", "proj name (auto)", 126.0f);
  if (const auto* pm = find_param_spec(spec, "mosaic_gid")) render_binding_chip(ctx, cell, *pm, place);
  if (const auto* ps = find_param_spec(spec, "src_subnet")) render_int_chip(ctx, cell, *ps, place, 88.0f);
  if (const auto* pt = find_param_spec(spec, "tgt_subnet")) render_int_chip(ctx, cell, *pt, place, 88.0f);
  if (const auto* pb = find_param_spec(spec, "bidirectional")) render_bool_chip(ctx, cell, *pb, place);
  if (const auto* pa = find_param_spec(spec, "coupling_a")) render_float_chip(ctx, cell, *pa, place, 110.0f);
  if (const auto* psc = find_param_spec(spec, "scale")) render_float_chip(ctx, cell, *psc, place, 104.0f);
}

void render_model_configure_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell,
                                            const wb::ToolSpec& spec) {
  const auto& pal = ui::active_palette();
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  bool first_in_row = true;
  auto place = [&](float est_w) {
    if (!first_in_row) {
      if (ImGui::GetCursorPosX() + est_w < max_x) ImGui::SameLine(0.0f, 6.0f);
    }
    first_in_row = false;
  };

  place(136.0f);
  render_inline_text_param(ctx, cell, "label", "regime label", 130.0f);
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Human name for this reusable DynamicalRegime");

  if (const auto* pp = find_param_spec(spec, "preset")) render_enum_chip(ctx, cell, *pp, place, 152.0f);
  if (const auto* pm = find_param_spec(spec, "model")) render_enum_chip(ctx, cell, *pm, place, 162.0f);

  place(86.0f);
  ImGui::PushStyleColor(ImGuiCol_Button,
                        ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
  ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
  if (ImGui::Button("Params...##mp_cfg")) {
    ctx.focused_cell_id = cell.id;
    open_model_params_editor(ctx, cell.id);
  }
  ImGui::PopStyleColor(2);
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Edit all parameters of %s", resolve_active_model_name(cell).c_str());
  }

  first_in_row = true;
  if (const auto* pr = find_param_spec(spec, "dyn_range")) render_binding_chip(ctx, cell, *pr, place);
  if (const auto* pdt = find_param_spec(spec, "dt")) render_float_chip(ctx, cell, *pdt, place, 108.0f);
  if (const auto* pms = find_param_spec(spec, "preview_ms")) render_float_chip(ctx, cell, *pms, place, 118.0f);
  if (const auto* pn = find_param_spec(spec, "noise_nsig")) render_float_chip(ctx, cell, *pn, place, 110.0f);
}

void render_import_file_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell) {
  const auto& pal = ui::active_palette();
  const float avail = ImGui::GetContentRegionAvail().x;
  const float input_w = std::max(160.0f, avail - 166.0f);
  const bool committed = render_inline_text_param(
      ctx, cell, "path",
      "/path/to/file (.npz, .zip, .h5, .csv, .npy, .obj, .nii)...",
      input_w, "card", /*auto_run_on_commit=*/true);
  ImGui::SameLine(0.0f, 6.0f);
  ImGui::PushStyleColor(ImGuiCol_Button,
                        ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
  ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
  if (ImGui::Button("Browse...##imp_brw", ImVec2(82.0f, 0.0f))) {
    ctx.focused_cell_id = cell.id;
    open_file_picker(ctx, cell.id);
  }
  ImGui::PopStyleColor(2);
  if (ImGui::IsItemHovered()) {
    ImGui::SetTooltip("Browse local directories for .npz, .zip, .h5, .csv, .npy, .obj, .nii files");
  }
  ImGui::SameLine(0.0f, 6.0f);
  if (ImGui::Button("Import##imp_go", ImVec2(66.0f, 0.0f))) {
    ctx.focused_cell_id = cell.id;
    if (!committed) {
      ctx.session.run_cell(cell.id, /*cascade_downstream=*/true, /*force_sync=*/false);
      ctx.refresh_project_state();
    }
  }
}

void render_dyn_inline_controls(app::AppContext& ctx, const wb::SessionCell& cell,
                                const wb::ToolSpec& spec) {
  const auto& pal = ui::active_palette();
  const float max_x = ImGui::GetWindowContentRegionMax().x;
  bool first_in_row = true;
  auto place = [&](float est_w) {
    if (!first_in_row) {
      if (ImGui::GetCursorPosX() + est_w < max_x) ImGui::SameLine(0.0f, 6.0f);
    }
    first_in_row = false;
  };
  auto new_row = [&]() { first_in_row = true; };

  const std::string active_model = resolve_active_model_name(cell);
  const ModelCatalogEntry* mentry = find_model_entry(active_model);

  auto render_model_param_combo = [&](const std::string& pname, const char* min_key,
                                      const char* max_key, float w) {
    const auto* ps = find_param_spec(spec, pname);
    if (!ps) return;
    const std::string cur =
        (cell.params.is_object() && cell.params.contains(pname) && cell.params[pname].is_string())
            ? cell.params[pname].get<std::string>()
            : (ps->default_value.is_string() ? ps->default_value.get<std::string>() : "");
    place(w + 8.0f);
    ImGui::PushID(("dmp_" + pname).c_str());
    ImGui::SetNextItemWidth(w);
    const std::string preview = short_param_label(pname) + ": " + (cur.empty() ? "?" : cur);
    if (ImGui::BeginCombo("##mp", preview.c_str())) {
      if (mentry && !mentry->params.empty()) {
        for (const auto& pm : mentry->params) {
          if (ImGui::Selectable(pm.name.c_str(), pm.name == cur)) {
            ctx.focused_cell_id = cell.id;
            json patch = {{pname, pm.name}};
            const double lo = (pm.hi > pm.lo) ? pm.lo : (pm.default_val - 2.0);
            const double hi = (pm.hi > pm.lo) ? pm.hi : (pm.default_val + 2.0);
            if (min_key && max_key) {
              patch[min_key] = lo;
              patch[max_key] = hi;
            }
            ctx.session.set_cell_params(cell.id, patch);
            ctx.refresh_project_state();
          }
        }
      } else {
        ImGui::TextDisabled("No catalog params for %s", active_model.c_str());
      }
      ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered() && !ps->description.empty()) {
      ImGui::SetTooltip("%s: %s", ps->label.c_str(), ps->description.c_str());
    }
    ImGui::PopID();
  };

  // Row 1: dyn_range binding, model combo, Params... button, and primary continuation selectors
  if (const auto* pr = find_param_spec(spec, "dyn_range")) render_binding_chip(ctx, cell, *pr, place);
  if (const auto* pm = find_param_spec(spec, "model")) render_enum_chip(ctx, cell, *pm, place, 158.0f);

  if (cell.tool_id == "dyn.phase_plane_2d") {
    place(130.0f);
    render_inline_text_param(ctx, cell, "label", "save regime label", 124.0f, "card");
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Optional label to save & reuse this dynamical regime across sessions");
    }
  } else if (cell.tool_id == "dyn.continue_1d") {
    render_model_param_combo("param_name", "p_min", "p_max", 112.0f);
  } else if (cell.tool_id == "dyn.continue_codim2") {
    render_model_param_combo("param1", "p1_min", "p1_max", 96.0f);
    render_model_param_combo("param2", "p2_min", "p2_max", 96.0f);
  }

  {
    place(86.0f);
    ImGui::PushStyleColor(ImGuiCol_Button,
                          ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
    ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    if (ImGui::Button("Params...##mp_dyn")) {
      ctx.focused_cell_id = cell.id;
      open_model_params_editor(ctx, cell.id);
    }
    ImGui::PopStyleColor(2);
    if (ImGui::IsItemHovered()) {
      ImGui::SetTooltip("Edit all parameters of %s", active_model.c_str());
    }
  }

  // Row 2: Primary continuation bounds / tool-specific controls + quick nested model sliders
  new_row();
  if (cell.tool_id == "dyn.continue_1d") {
    if (const auto* pmin = find_param_spec(spec, "p_min")) render_float_chip(ctx, cell, *pmin, place, 108.0f);
    if (const auto* pmax = find_param_spec(spec, "p_max")) render_float_chip(ctx, cell, *pmax, place, 108.0f);
    if (const auto* plc = find_param_spec(spec, "continue_lc")) render_bool_chip(ctx, cell, *plc, place);
    if (const auto* pinh = find_param_spec(spec, "inherit_mosaic")) render_bool_chip(ctx, cell, *pinh, place);
  } else if (cell.tool_id == "dyn.continue_codim2") {
    if (const auto* p1a = find_param_spec(spec, "p1_min")) render_float_chip(ctx, cell, *p1a, place, 100.0f);
    if (const auto* p1b = find_param_spec(spec, "p1_max")) render_float_chip(ctx, cell, *p1b, place, 100.0f);
    if (const auto* p2a = find_param_spec(spec, "p2_min")) render_float_chip(ctx, cell, *p2a, place, 100.0f);
    if (const auto* p2b = find_param_spec(spec, "p2_max")) render_float_chip(ctx, cell, *p2b, place, 100.0f);
    if (const auto* ps = find_param_spec(spec, "seed_type")) render_enum_chip(ctx, cell, *ps, place, 98.0f);
    if (const auto* pinh = find_param_spec(spec, "inherit_mosaic")) render_bool_chip(ctx, cell, *pinh, place);
  } else {
    if (const auto* psep = find_param_spec(spec, "show_separatrices")) render_bool_chip(ctx, cell, *psep, place);
    if (const auto* pgn = find_param_spec(spec, "grid_n")) render_int_chip(ctx, cell, *pgn, place, 102.0f);
    if (const auto* pinh = find_param_spec(spec, "inherit_mosaic")) render_bool_chip(ctx, cell, *pinh, place);
  }

  // Up to 2 primary nested model param sliders (skip active continuation parameter(s))
  if (cell.params.is_object() && cell.params.contains("params") &&
      cell.params["params"].is_object()) {
    const auto& pobj = cell.params["params"];
    const std::string skip1 =
        (cell.tool_id == "dyn.continue_1d")
            ? cell.params.value("param_name", std::string())
            : ((cell.tool_id == "dyn.continue_codim2") ? cell.params.value("param1", std::string()) : "");
    const std::string skip2 =
        (cell.tool_id == "dyn.continue_codim2") ? cell.params.value("param2", std::string()) : "";
    static const std::vector<std::string> kPriority = {"eta", "J", "a", "I", "omega", "Delta", "tau"};
    std::vector<std::string> ordered;
    for (const auto& pk : kPriority) {
      if (pk == skip1 || pk == skip2) continue;
      if (pobj.contains(pk) && pobj[pk].is_number()) ordered.push_back(pk);
    }
    for (auto it = pobj.begin(); it != pobj.end(); ++it) {
      if (!it.value().is_number()) continue;
      if (it.key() == skip1 || it.key() == skip2) continue;
      if (std::find(ordered.begin(), ordered.end(), it.key()) == ordered.end()) {
        ordered.push_back(it.key());
      }
    }
    int added_nested = 0;
    for (const auto& k : ordered) {
      if (added_nested >= 2) break;
      float val = static_cast<float>(pobj[k].get<double>());
      float lo = val - 10.0f;
      float hi = val + 10.0f;
      if (const auto* meta = find_model_param_meta(active_model, k)) {
        if (meta->hi > meta->lo) {
          lo = static_cast<float>(std::min(meta->lo, static_cast<double>(val)));
          hi = static_cast<float>(std::max(meta->hi, static_cast<double>(val)));
        }
      }
      place(136.0f);
      ImGui::PushID(("dyn_" + k).c_str());
      ImGui::SetNextItemWidth(124.0f);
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
    }
  }
}

void render_cell_card(app::AppContext& ctx, const wb::SessionCell& cell, bool is_focused,
                      std::string* out_delete_id, std::string* out_fork_id) {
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

    // 1. Header row: #seq [STAGE] tool_id, status badge, [BIF-SEEDED] badge, Run / Fork / Fold / Delete
    {
      const std::string cat = spec ? spec->category : "";
      const std::string stage = category_stage_badge(cat, false);
      ImGui::TextColored(is_focused ? pal.accent : pal.text, "#%d", cell.seq_num);
      ImGui::SameLine(0.0f, 5.0f);
      ImGui::TextColored(stage_badge_color(cat, false, pal), "%s", stage.c_str());
      ImGui::SameLine(0.0f, 5.0f);
      ImGui::TextColored(is_focused ? pal.accent : pal.text, "%s", cell.tool_id.c_str());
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

      // [BIF-SEEDED] badge on param.space when seeded from DynamicsRange
      if (cell.tool_id == "param.space" && cell.payload.is_object() &&
          cell.payload.contains("parameter_space") &&
          cell.payload["parameter_space"].is_object()) {
        const bool bif_seeded = cell.payload["parameter_space"].value("seeded_from_dyn", false);
        ImGui::SameLine(0.0f, 8.0f);
        if (bif_seeded) {
          ImGui::TextColored(pal.warn, "[BIF-SEEDED]");
          if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Axis bounds auto-seeded from upstream DynamicsRange bifurcation points");
          }
        } else {
          ImGui::TextColored(pal.text_dim, "[MANUAL]");
        }
      }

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
        if (out_fork_id) *out_fork_id = cell.id;
      }
      ImGui::SameLine();
      if (ImGui::SmallButton(cell.collapsed ? "Expand##fold_toggle" : "Fold##fold_toggle")) {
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

    // 2. Inline Granular Pickers & Smart Parameter Chips
    if (spec) {
      if (cell.tool_id == "param.space") {
        render_param_space_inline_controls(ctx, cell, *spec);
      } else if (cell.tool_id == "mosaic.add_subnetwork") {
        render_mosaic_subnetwork_inline_controls(ctx, cell, *spec);
      } else if (cell.tool_id == "mosaic.add_projection") {
        render_mosaic_projection_inline_controls(ctx, cell, *spec);
      } else if (cell.tool_id == "model.configure") {
        render_model_configure_inline_controls(ctx, cell, *spec);
      } else if (cell.tool_id == "data.import_file") {
        render_import_file_inline_controls(ctx, cell);
      } else if (cell.tool_id.rfind("dyn.", 0) == 0) {
        render_dyn_inline_controls(ctx, cell, *spec);
      } else {
        const float max_x = ImGui::GetWindowContentRegionMax().x;
        int chips_drawn = 0;
        const int kMaxInlineChips = 7;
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
          render_binding_chip(ctx, cell, p, place_chip);
          ++chips_drawn;
        }

        // 2b. ToolSpec Float / Int / Enum / Bool inline controls
        for (const auto& p : spec->params) {
          if (chips_drawn >= kMaxInlineChips) break;
          if (p.kind == wb::ParamKind::Float && p.has_range && p.max_val > p.min_val) {
            render_float_chip(ctx, cell, p, place_chip, 130.0f);
            ++chips_drawn;
          } else if (p.kind == wb::ParamKind::Int && p.has_range && p.max_val > p.min_val) {
            render_int_chip(ctx, cell, p, place_chip, 124.0f);
            ++chips_drawn;
          } else if (p.kind == wb::ParamKind::Enum && !p.enum_choices.empty()) {
            render_enum_chip(ctx, cell, p, place_chip, 134.0f);
            ++chips_drawn;
          } else if (p.kind == wb::ParamKind::Bool) {
            render_bool_chip(ctx, cell, p, place_chip);
            ++chips_drawn;
          }
        }
      }
    }

    // 3. Cell Visualization & Live Accumulated Mosaic Pipeline Banner (hidden when collapsed)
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

      // Live Accumulated Mosaic Pipeline Banner (mosaic.add_* & sim.run_mosaic)
      render_mosaic_pipeline_banner(cell, "card");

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
// 6. Center Main Stage: Two-Zone Empty Welcome + Stream + Docked Composer
// ---------------------------------------------------------------------------

void render_two_zone_welcome(app::AppContext& ctx) {
  const auto& pal = ui::active_palette();
  ImGui::Spacing();
  ImGui::TextColored(pal.accent, "TVB-STUDIO // GRANULAR REACTIVE SCIENTIFIC WORKBENCH");
  ImGui::TextColored(pal.text_dim,
                     "Compose any experiment from atomic bricks below, expand a template workflow, "
                     "or type any tool/workflow in the composer (Cmd/Ctrl+K).");
  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  const float avail_w = ImGui::GetContentRegionAvail().x;

  // ZONE 1: Start from Scratch (Atomic Bricks)
  ImGui::TextColored(pal.secondary, "START FROM SCRATCH (ATOMIC BRICKS)");
  ImGui::Spacing();
  {
    struct BrickCard {
      const char* stage;
      const char* title;
      const char* tool_id;
      const char* detail;
      const char* btn;
    };
    const BrickCard bricks[4] = {
        {"[ANAT]", "Load TVB 76", "data.load_tvb_dataset",
         "Download (cached locally) & import TVB's standard 76-region human connectome.",
         "Load TVB 76"},
        {"[ANAT]", "Import Local File", "data.import_file (.npz/.zip/.h5)",
         "Browse or paste a local .npz, .zip, .h5, .csv, .npy, .obj, or .nii file.",
         "Import Local File"},
        {"[DYN]", "Configure Neural Mass Regime", "model.configure",
         "Pick a literature preset or tune a named, reusable dynamical regime with 1-node preview.",
         "Configure Regime"},
        {"[ANAT]", "New Synthetic Connectome", "conn.synthetic",
         "Generate an offline synthetic connectome ready for incremental Mosaic assembly.",
         "New Connectome"},
    };

    const int cols = (avail_w >= 760.0f) ? 4 : ((avail_w >= 440.0f) ? 2 : 1);
    const float card_w = (cols > 1) ? ((avail_w - 8.0f * (cols - 1)) / static_cast<float>(cols)) : avail_w;

    for (int i = 0; i < 4; ++i) {
      if (i % cols != 0) ImGui::SameLine(0.0f, 8.0f);
      ImGui::PushID(100 + i);
      ImGui::PushStyleColor(ImGuiCol_ChildBg, pal.bg_panel);
      ImGui::PushStyleColor(ImGuiCol_Border, pal.border);
      if (ImGui::BeginChild("##brick_card", ImVec2(card_w, 142.0f), ImGuiChildFlags_Borders)) {
        ImGui::TextColored(pal.accent, "%s", bricks[i].stage);
        ImGui::SameLine(0.0f, 5.0f);
        ImGui::TextColored(pal.text, "%s", bricks[i].title);
        ImGui::TextColored(pal.text_dim, "%s", bricks[i].tool_id);
        ImGui::Spacing();
        ImGui::TextWrapped("%s", bricks[i].detail);
        ImGui::SetCursorPosY(108.0f);
        ImGui::PushStyleColor(ImGuiCol_Button,
                              ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.24f));
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
        if (ImGui::Button(bricks[i].btn, ImVec2(-1.0f, 24.0f))) {
          launch_atomic_brick(ctx, i);
        }
        ImGui::PopStyleColor(2);
      }
      ImGui::EndChild();
      ImGui::PopStyleColor(2);
      ImGui::PopID();
    }
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  // ZONE 2: Or Expand a Template Workflow
  ImGui::TextColored(pal.secondary, "OR EXPAND A TEMPLATE WORKFLOW");
  ImGui::Spacing();
  {
    struct WorkflowCard {
      const char* stage;
      const char* title;
      const char* subtitle;
      const char* detail;
      const char* btn;
    };
    const WorkflowCard wfs[3] = {
        {"[FLOW]", "Corticothalamic Sweep", "workflow.corticothalamic_sweep",
         "Granular 8-cell pipeline: connectome, cortex + thalamus subnetworks, projection, param space & sweep.",
         "Corticothalamic Sweep"},
        {"[FLOW]", "MPR Bifurcation Map", "workflow.mpr_bifurcation_map",
         "Phase plane, 1D continuation (LP/HB/LC) & 2D codim-2 cusp map for Montbrio-Pazo-Roxin.",
         "MPR Bifurcation Map"},
        {"[VIZ]", "Synthetic Brain Kit + 3D/2D", "data.create_synthetic_kit + viz.brain",
         "Create a synthetic connectome, cortical surface, sensors & live OpenGL 3D Brain viewport.",
         "Synthetic Brain Kit + 3D/2D"},
    };

    const bool side_by_side = (avail_w >= 620.0f);
    const float card_w = side_by_side ? ((avail_w - 16.0f) / 3.0f) : avail_w;

    for (int i = 0; i < 3; ++i) {
      if (side_by_side && i > 0) ImGui::SameLine(0.0f, 8.0f);
      ImGui::PushID(200 + i);
      ImGui::PushStyleColor(ImGuiCol_ChildBg, pal.bg_panel);
      ImGui::PushStyleColor(ImGuiCol_Border, pal.border);
      if (ImGui::BeginChild("##wf_card", ImVec2(card_w, 146.0f), ImGuiChildFlags_Borders)) {
        ImGui::TextColored(pal.secondary, "%s", wfs[i].stage);
        ImGui::SameLine(0.0f, 5.0f);
        ImGui::TextColored(pal.accent, "%s", wfs[i].title);
        ImGui::TextColored(pal.text_dim, "%s", wfs[i].subtitle);
        ImGui::Spacing();
        ImGui::TextWrapped("%s", wfs[i].detail);
        ImGui::SetCursorPosY(112.0f);
        ImGui::PushStyleColor(ImGuiCol_Button,
                              ImVec4(pal.secondary.x, pal.secondary.y, pal.secondary.z, 0.24f));
        ImGui::PushStyleColor(ImGuiCol_Border, pal.secondary);
        if (ImGui::Button(wfs[i].btn, ImVec2(-1.0f, 24.0f))) {
          launch_template_workflow(ctx, i);
        }
        ImGui::PopStyleColor(2);
      }
      ImGui::EndChild();
      ImGui::PopStyleColor(2);
      ImGui::PopID();
    }
  }
}

void render_center_stage(app::AppContext& ctx, float width, float height) {
  const auto& pal = ui::active_palette();
  auto& st = ui_state();

  ImGui::BeginChild("##center_stage", ImVec2(width, height), ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

  const std::string query(st.composer_buf);
  const bool show_suggestions = st.composer_popup_open;
  static const std::vector<wb::SuggestedItem> kEmptySuggs;
  const auto& suggs =
      (show_suggestions || !query.empty())
          ? get_cached_suggestions(ctx, st.suggest_query_cache, query)
          : kEmptySuggs;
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
    render_two_zone_welcome(ctx);
  } else {
    std::string pending_delete_id;
    std::string pending_fork_id;
    for (const auto* c : cells) {
      render_cell_card(ctx, *c, c->id == ctx.focused_cell_id, &pending_delete_id, &pending_fork_id);
    }
    if (!pending_fork_id.empty()) {
      fork_after_cell(ctx, pending_fork_id);
    }
    if (!pending_delete_id.empty()) {
      if (ctx.session.remove_cell(pending_delete_id)) {
        prune_ui_state_for_cell(st, pending_delete_id);
        ensure_valid_focus(ctx);
        ctx.toast("Deleted cell " + pending_delete_id);
      } else {
        ctx.toast("Cannot delete " + pending_delete_id + " (shared by parent branch prefix)");
      }
    }
  }
  ImGui::EndChild();

  // Docked Bottom Fuzzy Tool & Workflow Composer (appends to tail)
  ImGui::Separator();

  bool sugg_hovered = false;
  if (show_suggestions) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, pal.bg_panel);
    ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
    if (ImGui::BeginChild("##composer_sugg", ImVec2(-1.0f, sugg_box_h), ImGuiChildFlags_Borders)) {
      sugg_hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_RootAndChildWindows |
                                            ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
      if (suggs.empty()) {
        ImGui::TextDisabled("No matching tools or workflows.");
      } else {
        st.composer_sel = std::clamp(st.composer_sel, 0, static_cast<int>(suggs.size()) - 1);
        for (int i = 0; i < n_sugg_rows; ++i) {
          const auto& item = suggs[static_cast<size_t>(i)];
          const bool sel = (i == st.composer_sel);
          const std::string tag = category_stage_badge(item.category, item.is_workflow);
          ImGui::PushID(i);
          if (ImGui::Selectable("##srow", sel, ImGuiSelectableFlags_None, ImVec2(0.0f, 20.0f))) {
            insert_suggested_item(ctx, item);
            st.composer_buf[0] = '\0';
            st.composer_popup_open = false;
            st.composer_sel = 0;
          }
          ImGui::SameLine(4.0f);
          ImGui::TextColored(stage_badge_color(item.category, item.is_workflow, pal), "%s", tag.c_str());
          ImGui::SameLine();
          ImGui::TextColored(pal.text, "%s", item.id.c_str());
          ImGui::SameLine();
          ImGui::TextColored(pal.text_dim, "- %s", item.title.c_str());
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

  // Row 1: "Next:" clickable typed suggestion chips with stage badges
  {
    ImGui::TextColored(pal.text_dim, "Next:");
    const auto& quick = get_cached_suggestions(ctx, st.suggest_quick_cache, "");
    const size_t max_chips = std::min<size_t>(quick.size(), 5u);
    const float max_x = ImGui::GetWindowContentRegionMax().x;
    for (size_t i = 0; i < max_chips; ++i) {
      const auto& item = quick[i];
      const std::string tag = category_stage_badge(item.category, item.is_workflow);
      const std::string clbl = "+" + tag + " " + item.id + "##qchip_" + std::to_string(i);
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
        ImGui::SetTooltip("%s %s\n%s", tag.c_str(), item.title.c_str(), item.description.c_str());
      }
    }
  }

  // Row 2: Full-width fuzzy search InputTextWithHint
  {
    const bool focus_just_requested = ctx.focus_composer_requested;
    if (focus_just_requested) {
      ImGui::SetKeyboardFocusHere();
      st.composer_popup_open = true;
      ctx.focus_composer_requested = false;
    }
    ImGui::SetNextItemWidth(-68.0f);
    const bool enter_pressed = ImGui::InputTextWithHint(
        "##fuzzy_composer",
        "+ Append tool or workflow to stream (Cmd/Ctrl+K)...",
        st.composer_buf, sizeof(st.composer_buf),
        ImGuiInputTextFlags_EnterReturnsTrue);

    const bool input_active = ImGui::IsItemActive();
    const bool input_hovered = ImGui::IsItemHovered();
    if (input_active || ImGui::IsItemEdited()) {
      st.composer_popup_open = true;
    }
    if (input_active) {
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
    const bool add_hovered = ImGui::IsItemHovered();
    if ((enter_pressed || add_clicked) && !suggs.empty()) {
      const int pick = std::clamp(st.composer_sel, 0, static_cast<int>(suggs.size()) - 1);
      insert_suggested_item(ctx, suggs[static_cast<size_t>(pick)]);
      st.composer_buf[0] = '\0';
      st.composer_popup_open = false;
      st.composer_sel = 0;
    }

    if (st.composer_popup_open && !focus_just_requested && !input_active &&
        !sugg_hovered && !input_hovered && !add_hovered &&
        (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
         ImGui::IsMouseClicked(ImGuiMouseButton_Right))) {
      st.composer_popup_open = false;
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

  ImGui::PushID(cell->id.c_str());
  const wb::ToolSpec* spec = ctx.workbench.find_tool(cell->tool_id);
  const float logs_h = 152.0f;
  const float top_h = std::max(120.0f, ImGui::GetContentRegionAvail().y - logs_h - 6.0f);

  ImGui::BeginChild("##insp_scroll", ImVec2(-1.0f, top_h), ImGuiChildFlags_None);

  // Header
  const std::string stage = category_stage_badge(spec ? spec->category : "", false);
  ImGui::TextColored(pal.accent, "#%d %s %s", cell->seq_num, stage.c_str(),
                     (spec ? spec->title : cell->title).c_str());
  const std::string mode_badge =
      spec ? ("[" + spec->category + " \xC2\xB7 " +
              (spec->exec_mode == wb::ToolExecMode::Interactive ? "Interactive" : "Queued") + "]")
           : "[tool]";
  ImGui::TextColored(pal.secondary, "%s  %s", cell->tool_id.c_str(), mode_badge.c_str());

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

  // Quick Granular Editor Launchers in Inspector
  const bool has_model_params_popup =
      (cell->tool_id == "model.configure" || cell->tool_id == "mosaic.add_subnetwork" ||
       cell->tool_id.rfind("dyn.", 0) == 0);
  if (has_model_params_popup || cell->tool_id == "mosaic.add_subnetwork" ||
      cell->tool_id == "data.import_file" || cell->tool_id == "param.space") {
    ImGui::Spacing();
    if (has_model_params_popup) {
      ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.22f));
      if (ImGui::SmallButton("Open Full Model Parameters...")) {
        open_model_params_editor(ctx, cell->id);
      }
      ImGui::PopStyleColor();
    }
    if (cell->tool_id == "mosaic.add_subnetwork") {
      ImGui::SameLine();
      if (ImGui::SmallButton("Assign Regions...")) {
        open_node_picker(ctx, cell->id);
      }
    }
    if (cell->tool_id == "data.import_file") {
      if (ImGui::SmallButton("Browse Local Files...")) {
        open_file_picker(ctx, cell->id);
      }
    }
    if (cell->tool_id == "param.space") {
      if (ImGui::SmallButton("Pick Axis 0...")) open_param_picker(ctx, cell->id, "axis0_key");
      ImGui::SameLine();
      if (ImGui::SmallButton("Pick Axis 1...")) open_param_picker(ctx, cell->id, "axis1_key");
    }
  }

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

  // PARAMETERS
  if (spec) {
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextColored(pal.secondary, "PARAMETERS");

    // 1. Nested model params for dynamics / model.configure / mosaic.add_subnetwork
    const std::string dict_key =
        (cell->tool_id == "mosaic.add_subnetwork") ? "model_params" : "params";
    if (cell->params.is_object() && cell->params.contains(dict_key) &&
        cell->params[dict_key].is_object() && !cell->params[dict_key].empty()) {
      const std::string model_name = resolve_active_model_name(*cell);
      const auto& pobj = cell->params[dict_key];
      ImGui::TextColored(pal.accent, "Active Model Overrides (%s)", model_name.c_str());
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
      const bool defer_commit = is_disk_writing_tool(cell->tool_id);
      auto& st = ui_state();
      for (const auto& k : keys) {
        const ModelParamMeta* meta = find_model_param_meta(model_name, k);
        const std::string drag_key = cell->id + ":insp_mp:" + k;
        float val = static_cast<float>(pobj[k].get<double>());
        if (defer_commit) {
          if (auto dit = st.slider_drag_preview.find(drag_key);
              dit != st.slider_drag_preview.end()) {
            val = static_cast<float>(dit->second);
          }
        }
        float lo = val - 10.0f;
        float hi = val + 10.0f;
        if (meta && meta->hi > meta->lo) {
          lo = static_cast<float>(std::min(meta->lo, static_cast<double>(val)));
          hi = static_cast<float>(std::max(meta->hi, static_cast<double>(val)));
        }
        ImGui::PushID(("mp_" + k).c_str());
        ImGui::Text("%s  [%.3g .. %.3g]", k.c_str(), lo, hi);
        ImGui::SetNextItemWidth(-1.0f);
        const bool changed = ImGui::SliderFloat("##mv", &val, lo, hi, "%.4g");
        if (defer_commit) {
          if (changed) st.slider_drag_preview[drag_key] = static_cast<double>(val);
          if (ImGui::IsItemDeactivatedAfterEdit()) {
            const double commit_v = st.slider_drag_preview.count(drag_key)
                                        ? st.slider_drag_preview[drag_key]
                                        : static_cast<double>(val);
            st.slider_drag_preview.erase(drag_key);
            json updated = pobj;
            updated[k] = commit_v;
            ctx.session.set_cell_param(cell->id, dict_key, updated);
            ctx.refresh_project_state();
          } else if (!ImGui::IsItemActive()) {
            st.slider_drag_preview.erase(drag_key);
          }
        } else if (changed) {
          json updated = pobj;
          updated[k] = static_cast<double>(val);
          ctx.session.set_cell_param(cell->id, dict_key, updated);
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
    const bool defer_sliders = is_disk_writing_tool(cell->tool_id);
    auto& st = ui_state();
    for (const auto& p : spec->params) {
      if (p.kind == wb::ParamKind::DatatypeRef) continue;
      ImGui::PushID(("tp_" + p.name).c_str());

      if (p.kind == wb::ParamKind::Float) {
        const float param_v = static_cast<float>(
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_number())
                ? cell->params[p.name].get<double>()
                : (p.default_value.is_number() ? p.default_value.get<double>() : p.min_val));
        if (p.has_range && p.max_val > p.min_val) {
          const std::string drag_key = cell->id + ":insp:" + p.name;
          float v = param_v;
          if (defer_sliders) {
            if (auto dit = st.slider_drag_preview.find(drag_key);
                dit != st.slider_drag_preview.end()) {
              v = static_cast<float>(dit->second);
            }
          }
          const float lo = std::min(static_cast<float>(p.min_val), v);
          const float hi = std::max(static_cast<float>(p.max_val), v);
          ImGui::Text("%s  [%.3g .. %.3g]", p.label.c_str(), p.min_val, p.max_val);
          ImGui::SetNextItemWidth(-1.0f);
          const bool changed = ImGui::SliderFloat("##fv", &v, lo, hi, "%.4g");
          if (defer_sliders) {
            if (changed) st.slider_drag_preview[drag_key] = static_cast<double>(v);
            if (ImGui::IsItemDeactivatedAfterEdit()) {
              const double commit_v = st.slider_drag_preview.count(drag_key)
                                          ? st.slider_drag_preview[drag_key]
                                          : static_cast<double>(v);
              st.slider_drag_preview.erase(drag_key);
              ctx.session.set_cell_param(cell->id, p.name, commit_v);
              ctx.refresh_project_state();
            } else if (!ImGui::IsItemActive()) {
              st.slider_drag_preview.erase(drag_key);
            }
          } else if (changed) {
            ctx.session.set_cell_param(cell->id, p.name, static_cast<double>(v));
            ctx.refresh_project_state();
          }
        } else {
          float v = param_v;
          ImGui::Text("%s", p.label.c_str());
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::InputFloat("##fi", &v, 0.0f, 0.0f, "%.4g")) {
            ctx.session.set_cell_param(cell->id, p.name, static_cast<double>(v));
            ctx.refresh_project_state();
          }
        }
      } else if (p.kind == wb::ParamKind::Int) {
        const int param_v = static_cast<int>(
            (cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_number())
                ? cell->params[p.name].get<int64_t>()
                : (p.default_value.is_number() ? p.default_value.get<int64_t>()
                                               : static_cast<int64_t>(p.min_val)));
        if (p.has_range && p.max_val > p.min_val) {
          const std::string drag_key = cell->id + ":insp:" + p.name;
          int v = param_v;
          if (defer_sliders) {
            if (auto dit = st.slider_drag_preview.find(drag_key);
                dit != st.slider_drag_preview.end()) {
              v = static_cast<int>(std::llround(dit->second));
            }
          }
          ImGui::Text("%s  [%d .. %d]", p.label.c_str(),
                      static_cast<int>(p.min_val), static_cast<int>(p.max_val));
          ImGui::SetNextItemWidth(-1.0f);
          const bool changed = ImGui::SliderInt("##iv", &v, static_cast<int>(p.min_val),
                                                static_cast<int>(p.max_val));
          if (defer_sliders) {
            if (changed) st.slider_drag_preview[drag_key] = static_cast<double>(v);
            if (ImGui::IsItemDeactivatedAfterEdit()) {
              const int commit_v = st.slider_drag_preview.count(drag_key)
                                       ? static_cast<int>(std::llround(st.slider_drag_preview[drag_key]))
                                       : v;
              st.slider_drag_preview.erase(drag_key);
              ctx.session.set_cell_param(cell->id, p.name, commit_v);
              ctx.refresh_project_state();
            } else if (!ImGui::IsItemActive()) {
              st.slider_drag_preview.erase(drag_key);
            }
          } else if (changed) {
            ctx.session.set_cell_param(cell->id, p.name, v);
            ctx.refresh_project_state();
          }
        } else {
          int v = param_v;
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
        const bool use_resolved_model =
            (p.name == "model" &&
             (cell->tool_id == "model.configure" || cell->tool_id == "mosaic.add_subnetwork" ||
              cell->tool_id.rfind("dyn.", 0) == 0));
        const std::string cur =
            use_resolved_model
                ? resolve_active_model_name(*cell)
                : ((cell->params.is_object() && cell->params.contains(p.name) && cell->params[p.name].is_string())
                       ? cell->params[p.name].get<std::string>()
                       : (p.default_value.is_string() ? p.default_value.get<std::string>()
                                                      : p.enum_choices.front()));
        ImGui::Text("%s", p.label.c_str());
        ImGui::SetNextItemWidth(-1.0f);
        if (ImGui::BeginCombo("##ec", cur.empty() ? "(all)" : cur.c_str())) {
          for (const auto& ch : p.enum_choices) {
            const std::string clbl = ch.empty() ? "(all)" : ch;
            if (ImGui::Selectable((clbl + "##" + ch).c_str(), ch == cur)) {
              if (p.name == "model") {
                set_model_param_cleanly(ctx, *cell, ch);
              } else if (cell->tool_id == "model.configure" && p.name == "preset") {
                ctx.session.set_cell_params(
                    cell->id, json{{"preset", ch}, {"label", ""}, {"params", json::object()}});
                ctx.refresh_project_state();
              } else {
                ctx.session.set_cell_param(cell->id, p.name, ch);
                ctx.refresh_project_state();
              }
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
        const ModelCatalogEntry* mentry =
            (p.kind == wb::ParamKind::ModelParam && cell->params.is_object())
                ? find_model_entry(resolve_active_model_name(*cell))
                : nullptr;
        if (mentry && !mentry->params.empty()) {
          ImGui::SetNextItemWidth(-1.0f);
          if (ImGui::BeginCombo("##mpc", cur.c_str())) {
            for (const auto& pm : mentry->params) {
              if (ImGui::Selectable(pm.name.c_str(), pm.name == cur)) {
                json patch = {{p.name, pm.name}};
                const double lo = (pm.hi > pm.lo) ? pm.lo : (pm.default_val - 2.0);
                const double hi = (pm.hi > pm.lo) ? pm.hi : (pm.default_val + 2.0);
                if (cell->tool_id == "dyn.continue_1d" && p.name == "param_name") {
                  patch["p_min"] = lo;
                  patch["p_max"] = hi;
                } else if (cell->tool_id == "dyn.continue_codim2" && p.name == "param1") {
                  patch["p1_min"] = lo;
                  patch["p1_max"] = hi;
                } else if (cell->tool_id == "dyn.continue_codim2" && p.name == "param2") {
                  patch["p2_min"] = lo;
                  patch["p2_max"] = hi;
                }
                ctx.session.set_cell_params(cell->id, patch);
                ctx.refresh_project_state();
              }
            }
            ImGui::EndCombo();
          }
        } else {
          render_inline_text_param(ctx, *cell, p.name, p.label.c_str(), -1.0f, "insp",
                                   cell->tool_id == "data.import_file" && p.name == "path");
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
  render_mosaic_pipeline_banner(*cell, "insp");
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

  // Sticky Bottom EXECUTION LOGS (N)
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

  ImGui::PopID();
  ImGui::EndChild();
}

// ---------------------------------------------------------------------------
// 8. Granular Workbench Popups & Modals
// ---------------------------------------------------------------------------

void center_next_modal(float w, float h) {
  ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(
      ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f),
      ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
  ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_FirstUseEver);
}

void render_param_picker_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Fuzzy Parameter Picker##param_picker_modal";
  if (st.show_param_picker && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!st.show_param_picker && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(700.0f, 440.0f);

  if (ImGui::BeginPopupModal(pop_id, &st.show_param_picker)) {
    ImGui::TextColored(pal.accent, "Pick Parameter for %s (%s)",
                       short_param_label(st.param_picker_param_name).c_str(),
                       st.param_picker_cell_id.c_str());
    ImGui::TextColored(pal.text_dim,
                       "Selecting a parameter resets lo/hi to 0.0 so param.space auto-adopts its domain or DynamicsRange.");

    if (st.param_picker_focus_search) {
      ImGui::SetKeyboardFocusHere();
      st.param_picker_focus_search = false;
    }
    ImGui::SetNextItemWidth(-1.0f);
    const bool enter = ImGui::InputTextWithHint(
        "##pp_search", "Filter by parameter key or description...",
        st.param_picker_query, sizeof(st.param_picker_query),
        ImGuiInputTextFlags_EnterReturnsTrue);

    const std::string q(st.param_picker_query);
    std::vector<const ParamPickerEntry*> filtered;
    if (q.empty()) {
      for (const auto& e : st.param_picker_entries) filtered.push_back(&e);
    } else {
      std::vector<std::pair<int, const ParamPickerEntry*>> scored;
      for (const auto& e : st.param_picker_entries) {
        const int s1 = fuzzy_score_str(q, e.key);
        const int s2 = fuzzy_score_str(q, e.description);
        const int best = std::max(s1 >= 0 ? s1 + 60 : -1, s2);
        if (best >= 0) scored.emplace_back(best, &e);
      }
      std::stable_sort(scored.begin(), scored.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      for (const auto& kv : scored) filtered.push_back(kv.second);
    }

    const ParamPickerEntry* picked = nullptr;
    if (enter && !filtered.empty()) picked = filtered.front();

    ImGui::TextColored(pal.text_dim, "Showing %zu / %zu parameters",
                       filtered.size(), st.param_picker_entries.size());

    if (ImGui::BeginTable("##pp_tbl", 4,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(-1.0f, -34.0f))) {
      ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 175.0f);
      ImGui::TableSetupColumn("Description", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Domain [lo..hi]", ImGuiTableColumnFlags_WidthFixed, 130.0f);
      ImGui::TableSetupColumn("Default", ImGuiTableColumnFlags_WidthFixed, 78.0f);
      ImGui::TableHeadersRow();

      for (size_t i = 0; i < filtered.size(); ++i) {
        const auto* e = filtered[i];
        ImGui::TableNextRow();
        ImGui::PushID(static_cast<int>(i));
        ImGui::TableSetColumnIndex(0);
        if (ImGui::Selectable(e->key.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
          picked = e;
        }
        ImGui::TableSetColumnIndex(1);
        ImGui::TextColored(e->is_none ? pal.warn : pal.text, "%s", e->description.c_str());
        ImGui::TableSetColumnIndex(2);
        if (e->is_none) {
          ImGui::TextDisabled("-");
        } else {
          ImGui::TextColored(pal.secondary, "[%.4g .. %.4g]", e->lo, e->hi);
        }
        ImGui::TableSetColumnIndex(3);
        if (e->is_none) {
          ImGui::TextDisabled("-");
        } else {
          ImGui::Text("%.4g", e->default_val);
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    if (picked) {
      const std::string cid = st.param_picker_cell_id;
      const std::string pname = st.param_picker_param_name;
      if (ctx.session.find_cell(cid)) {
        json patch = {{pname, picked->key}};
        if (pname == "axis0_key") {
          patch["axis0_lo"] = 0.0;
          patch["axis0_hi"] = 0.0;
        } else if (pname == "axis1_key") {
          patch["axis1_lo"] = 0.0;
          patch["axis1_hi"] = 0.0;
        }
        ctx.session.set_cell_params(cid, patch);
        ctx.refresh_project_state();
        ctx.toast(short_param_label(pname) + " = " + picked->key +
                  (picked->is_none ? " (1D space)" : ""));
      }
      st.show_param_picker = false;
      ImGui::CloseCurrentPopup();
    }

    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_param_picker = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_node_picker_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Assign Subnetwork Regions##node_picker_modal";
  if (st.show_node_picker && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!st.show_node_picker && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(660.0f, 500.0f);

  if (ImGui::BeginPopupModal(pop_id, &st.show_node_picker)) {
    if (st.node_picker_focus_search) {
      ImGui::SetKeyboardFocusHere();
      st.node_picker_focus_search = false;
    }
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint(
        "##np_search", "Filter regions (index, label, left/right, cortical/subcortical, free, owner)...",
        st.node_picker_query, sizeof(st.node_picker_query));

    // Compute filtered indices
    const std::string q(st.node_picker_query);
    std::vector<int> vis;
    for (int i = 0; i < static_cast<int>(st.node_picker_regions.size()); ++i) {
      if (q.empty()) {
        vis.push_back(i);
        continue;
      }
      const auto& r = st.node_picker_regions[static_cast<size_t>(i)];
      std::string hay = std::to_string(r.idx) + " " + r.label + " " +
                        (r.hemi == 0 ? "left lh" : (r.hemi == 1 ? "right rh" : "")) + " " +
                        (r.cortical ? "cortical cort" : "subcortical subc") + " " +
                        (r.owner.empty() ? "free unassigned" : r.owner);
      if (fuzzy_score_str(q, hay) >= 0) vis.push_back(i);
    }

    // 1-click preset buttons
    if (ImGui::SmallButton("All")) {
      for (auto& r : st.node_picker_regions) r.selected = true;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("None")) {
      for (auto& r : st.node_picker_regions) r.selected = false;
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Free")) {
      for (auto& r : st.node_picker_regions) r.selected = r.owner.empty();
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Left")) {
      for (auto& r : st.node_picker_regions) r.selected = (r.hemi == 0);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Right")) {
      for (auto& r : st.node_picker_regions) r.selected = (r.hemi == 1);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Cortical")) {
      for (auto& r : st.node_picker_regions) r.selected = (r.cortical != 0);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("Subcortical")) {
      for (auto& r : st.node_picker_regions) r.selected = (r.cortical == 0);
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("+Shown")) {
      for (int idx : vis) st.node_picker_regions[static_cast<size_t>(idx)].selected = true;
    }

    // Live selected count + compact range preview
    std::vector<int32_t> picked;
    for (const auto& r : st.node_picker_regions) {
      if (r.selected) picked.push_back(r.idx);
    }
    const std::string compact = format_node_indices_compact(picked);
    ImGui::TextColored(pal.accent, "Selected: %zu / %zu  (Shown: %zu)   Spec: %s",
                       picked.size(), st.node_picker_regions.size(), vis.size(),
                       compact.empty() ? "(none)" : trunc_str(compact, 48).c_str());

    if (ImGui::BeginTable("##np_tbl", 4,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(-1.0f, -36.0f))) {
      ImGui::TableSetupColumn("Sel", ImGuiTableColumnFlags_WidthFixed, 34.0f);
      ImGui::TableSetupColumn("Region", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Anatomy", ImGuiTableColumnFlags_WidthFixed, 92.0f);
      ImGui::TableSetupColumn("Owner", ImGuiTableColumnFlags_WidthFixed, 130.0f);
      ImGui::TableHeadersRow();

      for (int idx : vis) {
        auto& r = st.node_picker_regions[static_cast<size_t>(idx)];
        ImGui::TableNextRow();
        ImGui::PushID(r.idx);
        ImGui::TableSetColumnIndex(0);
        ImGui::Checkbox("##chk", &r.selected);

        ImGui::TableSetColumnIndex(1);
        char rbuf[160];
        const char* htag = (r.hemi == 0) ? "L" : ((r.hemi == 1) ? "R" : "?");
        const char* ctag = r.cortical ? "Cort" : "SubC";
        std::snprintf(rbuf, sizeof(rbuf), "#%02d %s [%s\xC2\xB7%s]",
                      r.idx, r.label.c_str(), htag, ctag);
        if (ImGui::Selectable(rbuf, r.selected, ImGuiSelectableFlags_NoAutoClosePopups)) {
          r.selected = !r.selected;
        }

        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(r.cortical ? pal.secondary : pal.accent,
                           "%s \xC2\xB7 %s", htag, ctag);

        ImGui::TableSetColumnIndex(3);
        if (!r.owner.empty()) {
          ImGui::TextColored(pal.warn, "(%s)", r.owner.c_str());
        } else {
          ImGui::TextDisabled("free");
        }
        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    ImGui::BeginDisabled(picked.empty());
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.30f));
    if (ImGui::Button("Apply", ImVec2(110.0f, 0.0f))) {
      if (ctx.session.find_cell(st.node_picker_cell_id)) {
        ctx.session.set_cell_param(st.node_picker_cell_id, "nodes", compact);
        ctx.refresh_project_state();
        ctx.toast("Assigned " + std::to_string(picked.size()) + " node(s) [" +
                  trunc_str(compact, 28) + "]");
      }
      st.show_node_picker = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::PopStyleColor();
    ImGui::EndDisabled();

    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_node_picker = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_model_params_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Model Parameters##model_params_modal";
  if (st.show_model_params && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!st.show_model_params && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(740.0f, 480.0f);

  if (ImGui::BeginPopupModal(pop_id, &st.show_model_params)) {
    ImGui::TextColored(pal.accent, "Neural Mass Parameters: %s (%zu params)",
                       st.model_params_model_name.c_str(), st.model_params_rows.size());
    ImGui::SameLine(std::max(380.0f, ImGui::GetContentRegionAvail().x - 148.0f));
    if (ImGui::SmallButton("Reset All Defaults")) {
      for (auto& r : st.model_params_rows) {
        r.value = r.default_val;
      }
      if (const auto* cell = ctx.session.find_cell(st.model_params_cell_id)) {
        json patch = {{st.model_params_dict_key, json::object()}};
        if (cell->tool_id == "model.configure") {
          patch["preset"] = "custom";
          patch["model"] = st.model_params_model_name;
        }
        ctx.session.set_cell_params(st.model_params_cell_id, patch);
        ctx.refresh_project_state();
        ctx.toast("Reset all " + st.model_params_model_name + " parameters to catalog defaults");
      }
    }

    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint("##mp_filt", "Filter parameters by name or docstring...",
                             st.model_params_filter, sizeof(st.model_params_filter));
    const std::string filt(st.model_params_filter);

    const wb::SessionCell* target_cell = ctx.session.find_cell(st.model_params_cell_id);
    const bool defer_slider_commit =
        target_cell ? is_disk_writing_tool(target_cell->tool_id) : false;

    auto commit_row = [&](ModelParamEditRow& r, double new_val) {
      if (!std::isfinite(new_val)) return;
      r.value = new_val;
      if (new_val < r.lo) r.lo = new_val;
      if (new_val > r.hi) r.hi = new_val;
      const auto* cell = ctx.session.find_cell(st.model_params_cell_id);
      if (!cell) return;
      json pobj = (cell->params.is_object() && cell->params.contains(st.model_params_dict_key) &&
                   cell->params[st.model_params_dict_key].is_object())
                      ? cell->params[st.model_params_dict_key]
                      : json::object();
      pobj[r.name] = new_val;
      ctx.session.set_cell_param(st.model_params_cell_id, st.model_params_dict_key, pobj);
      ctx.refresh_project_state();
    };

    if (ImGui::BeginTable("##mp_tbl", 4,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(-1.0f, -34.0f))) {
      ImGui::TableSetupColumn("Parameter", ImGuiTableColumnFlags_WidthFixed, 140.0f);
      ImGui::TableSetupColumn("Slider", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Exact Value", ImGuiTableColumnFlags_WidthFixed, 128.0f);
      ImGui::TableSetupColumn("Reset", ImGuiTableColumnFlags_WidthFixed, 56.0f);
      ImGui::TableHeadersRow();

      for (size_t i = 0; i < st.model_params_rows.size(); ++i) {
        auto& r = st.model_params_rows[i];
        if (!filt.empty() && fuzzy_score_str(filt, r.name + " " + r.doc) < 0) continue;

        const bool modified = std::fabs(r.value - r.default_val) > 1e-9;
        ImGui::TableNextRow();
        ImGui::PushID(static_cast<int>(i));

        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(modified ? pal.accent : pal.text, "%s%s",
                           r.name.c_str(), modified ? " *" : "");
        if (ImGui::IsItemHovered()) {
          ImGui::SetTooltip("%s\nDefault: %.6g   Domain: [%.4g .. %.4g]",
                            r.doc.empty() ? r.name.c_str() : r.doc.c_str(),
                            r.default_val, r.lo, r.hi);
        }

        ImGui::TableSetColumnIndex(1);
        float fv = static_cast<float>(r.value);
        ImGui::SetNextItemWidth(-1.0f);
        const bool sl_changed = ImGui::SliderFloat("##sl", &fv, static_cast<float>(r.lo),
                                                   static_cast<float>(r.hi), "%.4g");
        if (defer_slider_commit) {
          if (sl_changed && std::isfinite(fv)) {
            r.value = static_cast<double>(fv);
          }
          if (ImGui::IsItemDeactivatedAfterEdit()) {
            commit_row(r, r.value);
          }
        } else if (sl_changed) {
          commit_row(r, static_cast<double>(fv));
        }
        if (ImGui::IsItemHovered() && !r.doc.empty()) {
          ImGui::SetTooltip("%s", r.doc.c_str());
        }

        ImGui::TableSetColumnIndex(2);
        double dv = r.value;
        ImGui::SetNextItemWidth(-1.0f);
        const bool enter = ImGui::InputDouble("##in", &dv, 0.0, 0.0, "%.6g",
                                              ImGuiInputTextFlags_EnterReturnsTrue);
        if (enter || ImGui::IsItemDeactivatedAfterEdit()) {
          commit_row(r, dv);
        }

        ImGui::TableSetColumnIndex(3);
        if (ImGui::SmallButton("Reset")) {
          commit_row(r, r.default_val);
        }

        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    if (ImGui::Button("Done", ImVec2(90.0f, 0.0f))) {
      st.show_model_params = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_file_picker_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Import Local File##file_picker_modal";
  if (st.show_file_picker && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!st.show_file_picker && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(700.0f, 460.0f);

  if (ImGui::BeginPopupModal(pop_id, &st.show_file_picker)) {
    ImGui::TextColored(pal.secondary, "Dir: %s", trunc_str(st.file_picker_dir, 78).c_str());

    if (ImGui::SmallButton("Home")) {
      if (const char* home = std::getenv("HOME")) {
        st.file_picker_dir = home;
        refresh_file_picker_entries();
      }
    }
    ImGui::SameLine();
    if (ImGui::SmallButton("CWD")) {
      std::error_code ec;
      st.file_picker_dir = fs::current_path(ec).string();
      refresh_file_picker_entries();
    }
    if (ctx.dao) {
      ImGui::SameLine();
      if (ImGui::SmallButton("Storage")) {
        st.file_picker_dir = ctx.dao->storage_root();
        refresh_file_picker_entries();
      }
    }

    // Direct path entry
    ImGui::SetNextItemWidth(-96.0f);
    const bool path_enter = ImGui::InputTextWithHint(
        "##fp_path", "Paste file or directory path (.npz, .zip, .h5, .csv, .npy, .obj, .nii)...",
        st.file_picker_path_buf, sizeof(st.file_picker_path_buf),
        ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    const bool go_btn = ImGui::Button("Open/Import", ImVec2(88.0f, 0.0f));
    if ((path_enter || go_btn) && st.file_picker_path_buf[0] != '\0') {
      submit_file_picker_path(ctx, st.file_picker_path_buf);
      if (!st.show_file_picker) {
        ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
        return;
      }
    }

    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint("##fp_filter", "Filter current directory...",
                             st.file_picker_query, sizeof(st.file_picker_query));
    const std::string q(st.file_picker_query);

    std::string nav_dir;
    std::string pick_file;
    if (ImGui::BeginTable("##fp_tbl", 3,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(-1.0f, -34.0f))) {
      ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 54.0f);
      ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Size", ImGuiTableColumnFlags_WidthFixed, 86.0f);
      ImGui::TableHeadersRow();

      for (size_t i = 0; i < st.file_picker_entries.size(); ++i) {
        const auto& e = st.file_picker_entries[i];
        if (!q.empty() && !e.is_parent && fuzzy_score_str(q, e.name + " " + e.ext_badge) < 0) {
          continue;
        }
        ImGui::TableNextRow();
        ImGui::PushID(static_cast<int>(i));
        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(e.is_dir ? pal.secondary : pal.accent, "[%s]", e.ext_badge.c_str());
        ImGui::TableSetColumnIndex(1);
        if (ImGui::Selectable(e.name.c_str(), false, ImGuiSelectableFlags_SpanAllColumns)) {
          if (e.is_dir) nav_dir = e.full_path;
          else pick_file = e.full_path;
        }
        ImGui::TableSetColumnIndex(2);
        if (e.is_dir) ImGui::TextDisabled("-");
        else ImGui::TextUnformatted(core::format_bytes(e.size_bytes).c_str());
        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    if (!nav_dir.empty()) {
      st.file_picker_dir = nav_dir;
      st.file_picker_query[0] = '\0';
      refresh_file_picker_entries();
    } else if (!pick_file.empty()) {
      submit_file_picker_path(ctx, pick_file);
      if (!st.show_file_picker) ImGui::CloseCurrentPopup();
    }

    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_file_picker = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

bool library_record_matches_tab(const dao::DataTypeRecord& r, int tab) {
  switch (tab) {
    case 0: return true;  // All
    case 1: return r.type.find("DynamicalRegime") != std::string::npos ||
                   r.type.find("DynamicsRange") != std::string::npos;  // REGM
    case 2: return r.type.find("Connectivity") != std::string::npos;   // CONN
    case 3: return r.type.find("Mosaic") != std::string::npos;         // MOSA
    case 4: return r.type.find("TimeSeries") != std::string::npos;     // TS
    case 5: return r.type.find("DataTypeGroup") != std::string::npos ||
                   r.type.find("PseSweep") != std::string::npos;       // PSE
    case 6: return r.type.find("AmortizedPosterior") != std::string::npos ||
                   r.type.find("PosteriorResult") != std::string::npos ||
                   r.type.find("SimulationBank") != std::string::npos ||
                   r.type.find("Calibration") != std::string::npos;    // POST
    default: return true;
  }
}

bool bind_record_to_focused_cell(app::AppContext& ctx, const dao::DataTypeRecord& rec) {
  const auto* cell = ctx.session.find_cell(ctx.focused_cell_id);
  if (!cell) {
    ctx.toast("No focused cell to bind — focus a cell or use '+New Cell'");
    return false;
  }
  const auto* spec = ctx.workbench.find_tool(cell->tool_id);
  if (!spec) return false;
  for (const auto& p : spec->params) {
    if (p.kind == wb::ParamKind::DatatypeRef &&
        wb::datatype_matches_filter(rec.type, p.datatype_filter)) {
      ctx.session.set_cell_binding(cell->id, p.name, "gid:" + rec.gid);
      ctx.refresh_project_state();
      ctx.toast("Bound #" + std::to_string(cell->seq_num) + " " + p.name + " <- [" +
                short_badge(rec.type) + "] " + rec.title);
      return true;
    }
  }
  ctx.toast("Focused cell '" + cell->tool_id + "' has no input port accepting " + rec.type);
  return false;
}

bool spawn_new_cell_for_record(app::AppContext& ctx, const dao::DataTypeRecord& rec) {
  std::string tool_id;
  std::string port_name;

  if (wb::datatype_matches_filter(rec.type, "DynamicalRegime")) {
    tool_id = "dyn.phase_plane_2d";
    port_name = "dyn_range";
  } else if (wb::datatype_matches_filter(rec.type, "Connectivity")) {
    tool_id = "mosaic.add_subnetwork";
    port_name = "conn_gid";
  } else if (wb::datatype_matches_filter(rec.type, "MosaicNetwork")) {
    tool_id = "sim.run_mosaic";
    port_name = "mosaic_gid";
  } else if (wb::datatype_matches_filter(rec.type, "TimeSeries")) {
    tool_id = "analyze.run";
    port_name = "ts_gid";
  } else if (wb::datatype_matches_filter(rec.type, "Surface")) {
    tool_id = "viz.brain";
    port_name = "surface_gid";
  } else if (wb::datatype_matches_filter(rec.type, "SimulationBank")) {
    tool_id = "sbi.train_posterior";
    port_name = "bank_gid";
  } else if (wb::datatype_matches_filter(rec.type, "AmortizedPosterior")) {
    tool_id = "sbi.infer_observation";
    port_name = "posterior_gid";
  } else if (wb::datatype_matches_filter(rec.type, "MatrixAnalysis")) {
    tool_id = "compare.diff";
    port_name = "analysis_a_gid";
  } else {
    for (const auto& t : ctx.workbench.list_tools()) {
      for (const auto& p : t.params) {
        if (p.kind == wb::ParamKind::DatatypeRef &&
            wb::datatype_matches_filter(rec.type, p.datatype_filter)) {
          tool_id = t.id;
          port_name = p.name;
          break;
        }
      }
      if (!tool_id.empty()) break;
    }
  }

  if (tool_id.empty()) {
    ctx.select_and_load_gid(rec.gid);
    ctx.toast("Loaded [" + short_badge(rec.type) + "] " + rec.title);
    return false;
  }

  const std::string cid = ctx.session.add_cell(tool_id, json::object(), "", /*auto_run=*/false);
  if (cid.empty()) return false;
  ctx.session.set_cell_binding(cid, port_name, "gid:" + rec.gid);
  ctx.session.run_cell(cid, /*cascade_downstream=*/false, /*force_sync=*/false);
  ctx.focused_cell_id = cid;
  ctx.scroll_to_cell_id = cid;
  ctx.refresh_project_state();
  ctx.toast("Added " + tool_id + " bound to [" + short_badge(rec.type) + "] " + rec.title);
  return true;
}

void render_project_library_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Project Library##project_library_modal";
  if (st.show_library_modal && !ImGui::IsPopupOpen(pop_id)) {
    ImGui::OpenPopup(pop_id);
  }
  if (!st.show_library_modal && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(880.0f, 520.0f);

  if (ImGui::BeginPopupModal(pop_id, &st.show_library_modal)) {
    ImGui::TextColored(pal.accent, "Cross-Session Project Library — %s (%zu items)",
                       ctx.active_project.name.c_str(), ctx.project_records.size());
    ImGui::SetNextItemWidth(-1.0f);
    ImGui::InputTextWithHint("##lib_search",
                             "Search by title, type, shape, origin session (#hash), or GID...",
                             st.library_query, sizeof(st.library_query));

    // Type filter tabs: All, REGM, CONN, MOSA, TS, PSE, POST
    static const char* kTabLabels[7] = {"All", "REGM", "CONN", "MOSA", "TS", "PSE", "POST"};
    for (int t = 0; t < 7; ++t) {
      if (t > 0) ImGui::SameLine(0.0f, 4.0f);
      int cnt = 0;
      for (const auto& r : ctx.project_records) {
        if (library_record_matches_tab(r, t)) ++cnt;
      }
      const bool act = (st.library_type_tab == t);
      if (act) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.accent.x, pal.accent.y, pal.accent.z, 0.32f));
        ImGui::PushStyleColor(ImGuiCol_Border, pal.accent);
      }
      const std::string tlbl = std::string(kTabLabels[t]) + " (" + std::to_string(cnt) + ")##lt_" + std::to_string(t);
      if (ImGui::SmallButton(tlbl.c_str())) {
        st.library_type_tab = t;
      }
      if (act) ImGui::PopStyleColor(2);
    }

    ImGui::Spacing();
    const std::string q(st.library_query);
    std::string pending_jump_sess;
    std::string pending_delete_gid;
    std::optional<dao::DataTypeRecord> pending_bind_rec;
    std::optional<dao::DataTypeRecord> pending_new_cell_rec;
    std::optional<std::pair<dao::DataTypeRecord, std::string>> pending_rename;

    if (ImGui::BeginTable("##lib_tbl", 5,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp,
                          ImVec2(-1.0f, -36.0f))) {
      ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed, 56.0f);
      ImGui::TableSetupColumn("Title", ImGuiTableColumnFlags_WidthStretch);
      ImGui::TableSetupColumn("Shape", ImGuiTableColumnFlags_WidthFixed, 145.0f);
      ImGui::TableSetupColumn("Origin", ImGuiTableColumnFlags_WidthFixed, 76.0f);
      ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 290.0f);
      ImGui::TableHeadersRow();

      for (size_t i = ctx.project_records.size(); i > 0; --i) {
        const auto& r = ctx.project_records[i - 1];
        if (!library_record_matches_tab(r, st.library_type_tab)) continue;
        const std::string orig = dao::ProjectDao::extract_origin_session_id(r);
        if (!q.empty()) {
          const std::string hay =
              r.title + " " + r.type + " " + short_badge(r.type) + " " +
              r.shape_summary + " #" + orig + " " + r.gid;
          if (fuzzy_score_str(q, hay) < 0) continue;
        }

        ImGui::TableNextRow();
        ImGui::PushID(r.gid.c_str());

        ImGui::TableSetColumnIndex(0);
        ImGui::TextColored(pal.accent, "[%s]", short_badge(r.type).c_str());

        ImGui::TableSetColumnIndex(1);
        if (st.library_rename_gid == r.gid) {
          ImGui::SetNextItemWidth(-108.0f);
          const bool enter = ImGui::InputText("##ren_in", st.library_rename_buf,
                                              sizeof(st.library_rename_buf),
                                              ImGuiInputTextFlags_EnterReturnsTrue);
          ImGui::SameLine();
          if (enter || ImGui::SmallButton("Save")) {
            if (st.library_rename_buf[0] != '\0') {
              pending_rename = std::make_pair(r, std::string(st.library_rename_buf));
            }
            st.library_rename_gid.clear();
          }
          ImGui::SameLine();
          if (ImGui::SmallButton("X")) {
            st.library_rename_gid.clear();
          }
        } else {
          ImGui::TextUnformatted(r.title.c_str());
        }

        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(pal.text_dim, "%s", r.shape_summary.c_str());

        ImGui::TableSetColumnIndex(3);
        if (!orig.empty()) {
          ImGui::TextColored(pal.secondary, "#%s", orig.c_str());
        } else {
          ImGui::TextDisabled("-");
        }

        ImGui::TableSetColumnIndex(4);
        if (ImGui::SmallButton("Bind")) pending_bind_rec = r;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Bind to Focused Cell");

        ImGui::SameLine(0.0f, 4.0f);
        if (ImGui::SmallButton("+New Cell")) pending_new_cell_rec = r;
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Append a new cell using this datatype");

        ImGui::SameLine(0.0f, 4.0f);
        if (ImGui::SmallButton("Rename")) {
          st.library_rename_gid = r.gid;
          std::snprintf(st.library_rename_buf, sizeof(st.library_rename_buf), "%s", r.title.c_str());
        }

        ImGui::SameLine(0.0f, 4.0f);
        ImGui::BeginDisabled(orig.empty());
        if (ImGui::SmallButton("Jump")) pending_jump_sess = orig;
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
          if (orig.empty()) {
            ImGui::SetTooltip("No origin session recorded");
          } else {
            ImGui::SetTooltip("Jump to Origin Session #%s", orig.c_str());
          }
        }

        ImGui::SameLine(0.0f, 4.0f);
        if (st.library_confirm_del_gid == r.gid) {
          ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.70f));
          if (ImGui::SmallButton("Confirm?")) {
            pending_delete_gid = r.gid;
            st.library_confirm_del_gid.clear();
          }
          ImGui::PopStyleColor();
        } else {
          ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.25f));
          if (ImGui::SmallButton("Delete")) {
            st.library_confirm_del_gid = r.gid;
          }
          ImGui::PopStyleColor();
        }

        ImGui::PopID();
      }
      ImGui::EndTable();
    }

    if (pending_bind_rec) {
      if (bind_record_to_focused_cell(ctx, *pending_bind_rec)) {
        st.show_library_modal = false;
        ImGui::CloseCurrentPopup();
      }
    } else if (pending_new_cell_rec) {
      spawn_new_cell_for_record(ctx, *pending_new_cell_rec);
      st.show_library_modal = false;
      ImGui::CloseCurrentPopup();
    } else if (pending_rename && ctx.dao) {
      const auto& rec = pending_rename->first;
      const std::string& nt = pending_rename->second;
      if (ctx.dao->update_datatype_metadata(rec.gid, nt, rec.subject, rec.state, rec.user_tags)) {
        ctx.refresh_project_state();
        ctx.toast("Renamed datatype -> " + nt);
      }
    } else if (!pending_jump_sess.empty()) {
      ctx.session.save_to_dao();
      std::string err;
      if (ctx.session.load_from_dao(pending_jump_sess, &err)) {
        ctx.focused_cell_id.clear();
        ensure_valid_focus(ctx);
        ctx.refresh_project_state();
        ctx.toast("Jumped to origin session #" + ctx.session.session_id());
        st.show_library_modal = false;
        ImGui::CloseCurrentPopup();
      } else {
        ctx.toast("Jump failed: " + err);
      }
    } else if (!pending_delete_gid.empty() && ctx.dao) {
      if (ctx.dao->delete_datatype(ctx.active_project.id, pending_delete_gid)) {
        if (ctx.selected_gid == pending_delete_gid) ctx.selected_gid.clear();
        if (st.library_rename_gid == pending_delete_gid) st.library_rename_gid.clear();
        if (st.library_confirm_del_gid == pending_delete_gid) st.library_confirm_del_gid.clear();
        ctx.refresh_project_state();
        ctx.toast("Deleted datatype " + pending_delete_gid.substr(0, std::min<size_t>(8u, pending_delete_gid.size())));
      }
    }

    if (ImGui::Button("Sync Folder") && ctx.dao) {
      const int n = ctx.dao->scan_and_sync_project_folder(ctx.active_project.id);
      ctx.refresh_project_state();
      ctx.toast("Synced " + std::to_string(n) + " file(s).");
    }
    ImGui::SameLine();
    if (ImGui::Button("Close", ImVec2(90.0f, 0.0f))) {
      st.show_library_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_rename_modals(app::AppContext& ctx) {
  auto& st = ui_state();

  const char* rs_id = "Rename Session##rename_session_modal";
  if (st.show_rename_session_modal && !ImGui::IsPopupOpen(rs_id)) {
    ImGui::OpenPopup(rs_id);
  }
  if ((st.show_rename_session_modal || ImGui::IsPopupOpen(rs_id)) &&
      ImGui::BeginPopupModal(rs_id, &st.show_rename_session_modal,
                             ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Session #%s title:", ctx.session.session_id().c_str());
    if (st.rename_session_focus) {
      ImGui::SetKeyboardFocusHere();
      st.rename_session_focus = false;
    }
    ImGui::SetNextItemWidth(340.0f);
    const bool enter = ImGui::InputText("##rs_in", st.rename_session_buf,
                                        sizeof(st.rename_session_buf),
                                        ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::Spacing();
    if (enter || ImGui::Button("Save", ImVec2(100.0f, 0.0f))) {
      ctx.session.set_title(st.rename_session_buf);
      ctx.refresh_project_state();
      ctx.toast("Renamed session -> " + ctx.session.title());
      st.show_rename_session_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_rename_session_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }

  const char* rb_id = "Rename Branch##rename_branch_modal";
  if (st.show_rename_branch_modal && !ImGui::IsPopupOpen(rb_id)) {
    ImGui::OpenPopup(rb_id);
  }
  if ((st.show_rename_branch_modal || ImGui::IsPopupOpen(rb_id)) &&
      ImGui::BeginPopupModal(rb_id, &st.show_rename_branch_modal,
                             ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::Text("Branch '%s' new name:", st.rename_branch_id.c_str());
    if (st.rename_branch_focus) {
      ImGui::SetKeyboardFocusHere();
      st.rename_branch_focus = false;
    }
    ImGui::SetNextItemWidth(300.0f);
    const bool enter = ImGui::InputText("##rb_in", st.rename_branch_buf,
                                        sizeof(st.rename_branch_buf),
                                        ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::Spacing();
    if (enter || ImGui::Button("Save", ImVec2(100.0f, 0.0f))) {
      if (st.rename_branch_buf[0] != '\0' &&
          ctx.session.rename_branch(st.rename_branch_id, st.rename_branch_buf)) {
        ctx.refresh_project_state();
        ctx.toast("Renamed branch -> " + std::string(st.rename_branch_buf));
      }
      st.show_rename_branch_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(90.0f, 0.0f))) {
      st.show_rename_branch_modal = false;
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
}

void render_sessions_modal(app::AppContext& ctx) {
  auto& st = ui_state();
  const char* pop_id = "Saved Sessions##sessions_switcher";
  if (ctx.show_sessions_popup && !ImGui::IsPopupOpen(pop_id)) {
    st.session_confirm_del_id.clear();
    ImGui::OpenPopup(pop_id);
  }
  if (!ctx.show_sessions_popup && !ImGui::IsPopupOpen(pop_id)) return;

  const auto& pal = ui::active_palette();
  center_next_modal(640.0f, 380.0f);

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
        ImGui::TableSetupColumn("Actions", ImGuiTableColumnFlags_WidthFixed, 128.0f);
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
          if (ImGui::SmallButton(is_cur ? "Reload##res_btn" : "Resume##res_btn")) {
            resume_id = s.id;
          }
          ImGui::SameLine();
          if (!is_cur) {
            if (st.session_confirm_del_id == s.id) {
              ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.72f));
              if (ImGui::SmallButton("Confirm?##del_btn")) {
                delete_id = s.id;
                st.session_confirm_del_id.clear();
              }
              ImGui::PopStyleColor();
            } else {
              ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(pal.danger.x, pal.danger.y, pal.danger.z, 0.30f));
              if (ImGui::SmallButton("Del##del_btn")) {
                st.session_confirm_del_id = s.id;
              }
              ImGui::PopStyleColor();
            }
          }
          ImGui::PopID();
        }
        ImGui::EndTable();
      }
    }
    ImGui::EndChild();

    if (!resume_id.empty()) {
      const bool reloading_cur = (resume_id == ctx.session.session_id());
      if (!reloading_cur) {
        ctx.session.save_to_dao();
      }
      std::string err;
      if (ctx.session.load_from_dao(resume_id, &err)) {
        ctx.focused_cell_id.clear();
        ensure_valid_focus(ctx);
        ctx.refresh_project_state();
        ctx.toast(std::string(reloading_cur ? "Reloaded session #" : "Resumed session #") +
                  ctx.session.session_id());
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
      st.session_confirm_del_id.clear();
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
  if ((st.show_export_modal || ImGui::IsPopupOpen(exp_id)) &&
      ImGui::BeginPopupModal(exp_id, &st.show_export_modal,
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
  if ((st.show_about_modal || ImGui::IsPopupOpen(abt_id)) &&
      ImGui::BeginPopupModal(abt_id, &st.show_about_modal,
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

bool any_workspace_modal_open() {
  const auto& st = ui_state();
  return st.show_param_picker || st.show_node_picker || st.show_model_params ||
         st.show_file_picker || st.show_library_modal ||
         st.show_rename_session_modal || st.show_rename_branch_modal ||
         st.show_export_modal || st.show_about_modal;
}

void close_top_workspace_modal() {
  auto& st = ui_state();
  if (st.show_param_picker) { st.show_param_picker = false; return; }
  if (st.show_node_picker) { st.show_node_picker = false; return; }
  if (st.show_model_params) { st.show_model_params = false; return; }
  if (st.show_file_picker) { st.show_file_picker = false; return; }
  if (st.show_rename_branch_modal) { st.show_rename_branch_modal = false; return; }
  if (st.show_rename_session_modal) { st.show_rename_session_modal = false; return; }
  if (st.show_export_modal) { st.show_export_modal = false; return; }
  if (st.show_about_modal) { st.show_about_modal = false; return; }
  if (st.show_library_modal) { st.show_library_modal = false; return; }
}

void render_session_workspace(app::AppContext& ctx, const SessionWorkspaceCallbacks& cbs) {
  auto& st = ui_state();

  // Reset per-session UI state & caches whenever session or project switches
  const std::string cur_sid = ctx.session.session_id();
  const int64_t cur_pid = ctx.active_project.id;
  if (st.last_project_id != cur_pid || st.last_session_id != cur_sid) {
    if (st.last_project_id != -1 || !st.last_session_id.empty()) {
      reset_session_ui_state(st);
    }
    st.last_project_id = cur_pid;
    st.last_session_id = cur_sid;
  }
  if (st.last_project_records_count != ctx.project_records.size()) {
    st.failed_viz_gids.clear();
    st.last_project_records_count = ctx.project_records.size();
  }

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

    const float max_left = std::max(180.0f, std::min(260.0f, avail_w * 0.28f));
    float left_w = ctx.show_left_sidebar ? std::clamp(avail_w * 0.24f, 180.0f, max_left) : 0.0f;
    const float min_right = std::min(340.0f, std::max(200.0f, avail_w * 0.31f));
    const float max_right = std::max(min_right, std::min(500.0f, avail_w * 0.42f));
    float right_w = ctx.show_right_sidebar ? std::clamp(win_w * 0.31f, min_right, max_right) : 0.0f;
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

  // 4. Granular Pickers, Cross-Session Library, Rename, Sessions & Utility Modals
  render_param_picker_modal(ctx);
  render_node_picker_modal(ctx);
  render_model_params_modal(ctx);
  render_file_picker_modal(ctx);
  render_project_library_modal(ctx);
  render_rename_modals(ctx);
  render_sessions_modal(ctx);
  render_export_and_about_modals(ctx);
}

}  // namespace workspaces
}  // namespace tvb_gui
