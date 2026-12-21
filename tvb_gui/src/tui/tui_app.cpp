// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") — Reactive Session-Stream Workbench.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "tui_app.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>

#include <ftxui/component/component.hpp>
#include <ftxui/component/loop.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/canvas.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>
#include <ftxui/screen/terminal.hpp>
#include <nlohmann/json.hpp>

#include "../copilot/copilot_dispatch.hpp"
#include "../workbench/dyn_tools.hpp"
#include "../core/model_catalog_data.hpp"
#include "unicode_plots.hpp"

namespace tvb_gui {
namespace tui {

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace ftxui;

namespace {

inline Color fg_c(Rgb c) { return Color::RGB(c.r, c.g, c.b); }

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
  if (cat == "simulation") return "[SIM]";
  if (cat == "explore") return "[EXPL]";
  if (cat == "fit") return "[FIT]";
  if (cat == "sbi") return "[SBI]";
  if (cat == "analyze") return "[ANLZ]";
  if (cat == "viz") return "[VIZ]";
  return "[TOOL]";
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

std::string trim_ws(const std::string& s) {
  size_t b = 0;
  while (b < s.size() &&
         (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
    --e;
  }
  return s.substr(b, e - b);
}

std::string active_branch_tail_id(const tvb::workbench::SessionDAG& session) {
  const auto active_cells = session.active_branch_cells();
  return active_cells.empty() ? std::string() : active_cells.back()->id;
}

void utf8_pop_back(std::string& s) {
  if (s.empty()) return;
  while (!s.empty() && (static_cast<unsigned char>(s.back()) & 0xC0u) == 0x80u) {
    s.pop_back();
  }
  if (!s.empty()) s.pop_back();
}

size_t utf8_codepoint_count(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0u) != 0x80u) ++n;
  }
  return n;
}

bool append_printable_utf8(std::string& dst, const std::string& ch, size_t max_codepoints = 0) {
  if (ch.empty()) return false;
  if (ch.size() == 1u) {
    const unsigned char b = static_cast<unsigned char>(ch[0]);
    if (b < 0x20u || b == 0x7Fu) return false;
  } else {
    const unsigned char lead = static_cast<unsigned char>(ch[0]);
    if (lead < 0xC2u || lead > 0xF4u) return false;
    for (size_t i = 1; i < ch.size(); ++i) {
      if ((static_cast<unsigned char>(ch[i]) & 0xC0u) != 0x80u) return false;
    }
  }
  if (max_codepoints > 0 && utf8_codepoint_count(dst) >= max_codepoints) return false;
  dst += ch;
  return true;
}

std::string utf8_trunc(const std::string& s, size_t max_chars) {
  if (max_chars == 0) return {};
  size_t count = 0;
  size_t cut_byte = 0;
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    size_t clen = 1;
    if ((b & 0x80u) == 0x00u) clen = 1;
    else if ((b & 0xE0u) == 0xC0u) clen = 2;
    else if ((b & 0xF0u) == 0xE0u) clen = 3;
    else if ((b & 0xF8u) == 0xF0u) clen = 4;
    if (i + clen > s.size()) clen = s.size() - i;
    ++count;
    if (count == max_chars - 1) cut_byte = i + clen;
    if (count > max_chars) {
      if (max_chars == 1) return s.substr(0, clen);
      return s.substr(0, cut_byte) + "\xE2\x80\xA6";  // …
    }
    i += clen;
  }
  return s;
}

std::string trunc_str(const std::string& s, size_t max_len) {
  return utf8_trunc(s, max_len);
}

std::string expand_tilde(const std::string& raw) {
  if (raw == "~" ||
      (raw.size() >= 2 && raw[0] == '~' && (raw[1] == '/' || raw[1] == '\\'))) {
    if (const char* home = std::getenv("HOME")) {
      return std::string(home) + raw.substr(1);
    }
  }
  return raw;
}

fs::path normalize_dir_path(const fs::path& p) {
  std::error_code ec;
  fs::path abs = fs::absolute(p, ec);
  if (ec) abs = p;
  abs = abs.lexically_normal();
  if (abs.has_relative_path() && abs.filename().empty()) {
    abs = abs.parent_path();
  }
  return abs;
}

std::string format_compact_num(double v, bool is_int) {
  if (!std::isfinite(v)) return "0";
  char buf[32];
  if (is_int) {
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(std::llround(v)));
    return buf;
  }
  const double av = std::fabs(v);
  if (av >= 100.0) {
    std::snprintf(buf, sizeof(buf), "%.0f", v);
  } else if (av >= 10.0) {
    std::snprintf(buf, sizeof(buf), "%.1f", v);
  } else if (av >= 1.0 || av == 0.0) {
    std::snprintf(buf, sizeof(buf), "%.2f", v);
  } else {
    std::snprintf(buf, sizeof(buf), "%.3g", v);
  }
  std::string out = buf;
  if (out == "-0" || out == "-0.0" || out == "-0.00") out = "0";
  return out;
}

std::string stepped_bar_str(double frac01, int segs = 12) {
  const double f = std::clamp(frac01, 0.0, 1.0);
  const int lit = static_cast<int>(std::round(f * segs));
  std::string out = "[";
  for (int i = 0; i < segs; ++i) out += (i < lit) ? "\xE2\x96\x88" : "\xE2\x96\x91";
  out += "]";
  return out;
}

std::string short_param_label(const std::string& name) {
  if (name == "show_separatrices") return "sep";
  if (name == "continue_lc") return "lc";
  if (name == "split_hemispheres") return "split";
  if (name == "save_fitted_mosaic") return "save";
  if (name == "yaw_deg") return "yaw";
  if (name == "pitch_deg") return "pitch";
  if (name == "length_ms") return "len_ms";
  if (name == "sim_length_ms") return "len_ms";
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
  if (name == "dyn_range") return "regime";
  if (name == "preview_ms") return "ms";
  if (name == "param_space") return "space";
  if (name == "feature_pipeline") return "feats";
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
  if (name == "display_metric") return "metric";
  if (name == "apply_dyn") return "use_dyn";
  if (name == "inherit_mosaic") return "inherit";
  if (name == "subnet_idx") return "subnet";
  if (name == "src_subnet") return "src";
  if (name == "tgt_subnet") return "tgt";
  if (name == "bidirectional") return "bidir";
  if (name == "coupling_a") return "a";
  if (name == "node_start") return "n0";
  if (name == "node_end") return "n1";
  if (name == "noise_nsig") return "nsig";
  if (name == "feat_mean") return "mean";
  if (name == "feat_std") return "std";
  if (name == "feat_rms") return "rms";
  if (name == "feat_avg_power") return "pwr";
  if (name == "feat_fc_summary") return "fc";
  if (name == "feat_fcd_summary") return "fcd";
  if (name == "feat_kuramoto") return "kura";
  if (name.size() > 10) return name.substr(0, 10);
  return name;
}

std::string build_slider_track(double val, double lo, double hi) {
  const double span = (hi > lo) ? (hi - lo) : 1.0;
  const double t01 = std::clamp((val - lo) / span, 0.0, 1.0);
  const int thumb = std::clamp(static_cast<int>(std::lround(t01 * 6.0)), 0, 6);
  std::string track = "\xE2\x97\x84";  // ◄
  for (int i = 0; i < 7; ++i) {
    track += (i == thumb) ? "\xE2\x97\x8F" : "\xE2\x94\x81";  // ● or ━
  }
  track += "\xE2\x96\xBA";  // ►
  return track;
}

const ModelParamMeta* find_model_param_meta(const std::string& model_name,
                                            const std::string& param_name) {
  if (const auto* entry = find_model_catalog_entry(model_name)) {
    for (const auto& pm : entry->params) {
      if (pm.name == param_name) return &pm;
    }
  }
  return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lifecycle & Persistence
// ---------------------------------------------------------------------------

bool TuiApp::init(const TuiInitOptions& opts, std::string* err) {
  dao_ = std::make_unique<dao::ProjectDao>(opts.storage_root);
  if (!dao_->open(err)) return false;

  active_project_ = dao_->ensure_default_project();
  dao_->scan_and_sync_project_folder(active_project_.id);
  workbench_.bind_project(dao_.get(), active_project_.id, &jobs_);
  session_.bind(&workbench_, dao_.get(), active_project_.id, &jobs_);

  brain_cache_.clear();
  sweep_params_cache_.clear();
  focused_cell_id_.clear();
  focused_chip_idx_ = -1;
  composer_focused_ = false;
  composer_query_.clear();
  composer_sel_ = 0;
  close_all_modals();

  bool loaded = false;
  if (!opts.initial_file.empty()) {
    std::string ferr;
    if (!session_.load_from_file(opts.initial_file, &ferr)) {
      if (err) *err = ferr;
      return false;
    }
    loaded = true;
    toast("Loaded session file: " + opts.initial_file);
  } else if (!opts.continue_hash.empty()) {
    std::string lerr;
    if (!session_.load_from_dao(opts.continue_hash, &lerr)) {
      if (err) *err = lerr;
      return false;
    }
    loaded = true;
    toast("Resumed session #" + session_.session_id() + " (branch: " +
          session_.active_branch_id() + ")");
  } else if (opts.continue_latest) {
    std::string lerr;
    if (session_.load_latest_from_dao(&lerr)) {
      loaded = true;
      toast("Resumed latest session #" + session_.session_id() + " (branch: " +
            session_.active_branch_id() + ")");
    } else {
      session_.new_session(opts.session_title);
      toast("No prior session found — started fresh #" + session_.session_id());
    }
  } else {
    session_.new_session(opts.session_title);
  }

  if (!opts.initial_workflow.empty()) {
    if (workbench_.find_workflow(opts.initial_workflow)) {
      auto ids = session_.add_workflow(opts.initial_workflow, "", /*auto_run=*/true);
      if (!ids.empty()) focused_cell_id_ = ids.back();
      toast("Expanded workflow: " + opts.initial_workflow);
    } else if (workbench_.find_tool(opts.initial_workflow)) {
      auto id = session_.add_cell(opts.initial_workflow, json::object(), "", /*auto_run=*/true);
      if (!id.empty()) focused_cell_id_ = id;
      toast("Added tool: " + opts.initial_workflow);
    }
  }

  (void)loaded;
  refresh_project_state();
  ensure_valid_focus();
  resource_monitor_.force_sample(0ULL, 0ULL, cached_total_tvb_bytes_, dao_->storage_root());
  last_telemetry_redraw_ = std::chrono::steady_clock::now();
  return true;
}

bool TuiApp::init(const std::string& storage_root, GfxMode /*gfx_mode*/, std::string* err) {
  TuiInitOptions opts;
  opts.storage_root = storage_root;
  return init(opts, err);
}

bool TuiApp::save_session(std::string* err) const {
  if (!dao_) return false;
  return session_.save_to_dao(err);
}

void TuiApp::shutdown() {
  jobs_.cancel_all();
  jobs_.wait();
  session_.poll_async_completions();
  save_session(nullptr);
  brain_cache_.clear();
  sweep_params_cache_.clear();
  if (dao_) dao_->close();
}

void TuiApp::toast(const std::string& msg) { last_toast_ = msg; }

void TuiApp::cycle_theme() {
  theme_ = static_cast<TuiTheme>((static_cast<int>(theme_) + 1) % 4);
  toast(std::string("Theme: ") + get_tui_palette(theme_).name);
}

bool TuiApp::effective_show_left(int cols) const {
  return left_sidebar_override.value_or(cols >= 96);
}

bool TuiApp::effective_show_right(int cols) const {
  return right_sidebar_override.value_or(cols >= 126);
}

void TuiApp::clear_hit_state() {
  hit_targets_.clear();
  hit_boxes_.clear();
  dragging_slider_ = false;
}

TuiApp::ActiveModal TuiApp::active_modal() const {
  if (show_quit_confirm) return ActiveModal::QuitConfirm;
  if (show_text_input_) return ActiveModal::TextInput;
  if (show_model_params_) return ActiveModal::ModelParams;
  if (show_file_picker_) return ActiveModal::FilePicker;
  if (show_node_picker_) return ActiveModal::NodePicker;
  if (show_param_picker_) return ActiveModal::ParamPicker;
  if (show_library_) return ActiveModal::Library;
  if (show_queue) return ActiveModal::Queue;
  if (show_help) return ActiveModal::Help;
  if (show_sessions) return ActiveModal::Sessions;
  return ActiveModal::None;
}

int TuiApp::modal_width(int desired) const {
  return std::min(desired, std::max(36, last_render_cols_ - 2));
}

int TuiApp::modal_max_vis(int cap) const {
  return std::min(cap, std::clamp(last_render_rows_ - 11, 4, 12));
}

void TuiApp::close_all_modals() {
  show_quit_confirm = false;
  show_queue = false;
  show_help = false;
  show_sessions = false;
  show_param_picker_ = false;
  show_file_picker_ = false;
  show_node_picker_ = false;
  show_text_input_ = false;
  show_model_params_ = false;
  show_library_ = false;
  library_confirm_delete_gid_.clear();
  clear_hit_state();
}

void TuiApp::refresh_project_state() {
  if (!dao_) return;
  sweep_params_cache_.clear();
  workbench_.bind_project(dao_.get(), active_project_.id, &jobs_);
  session_.bind(&workbench_, dao_.get(), active_project_.id, &jobs_);
  project_records_ = dao_->list_datatypes(active_project_.id);
  saved_sessions_ = dao_->list_sessions(active_project_.id);
  cached_total_tvb_bytes_ = dao_->total_tracked_disk_bytes();
}

bool TuiApp::poll_jobs_and_telemetry() {
  bool dirty = false;

  if (copilot_.is_running()) {
    copilot_.update_session_id(session_.session_id());
    copilot::SurfaceCopilotHooks hooks;
    hooks.surface = "tui";
    hooks.storage_root = dao_ ? dao_->storage_root() : "";
    hooks.project_id = active_project_.id;
    hooks.project_name = active_project_.name;
    hooks.dao = dao_.get();
    hooks.jobs = &jobs_;
    hooks.wb = &workbench_;
    hooks.session = &session_;
    hooks.get_focused_cell_id = [this]() { return focused_cell_id_; };
    hooks.get_active_workspace = []() { return std::string("session"); };
    hooks.on_project_dirty = [this]() { refresh_project_state(); };
    hooks.on_toast = [this](const std::string& m) { toast(m); };
    hooks.on_ui_focus = [this](const nlohmann::json& p) {
      if (p.contains("focus_cell_id") && p["focus_cell_id"].is_string()) {
        const std::string cid = p["focus_cell_id"].get<std::string>();
        if (!cid.empty()) {
          focus_cell(cid);
          if (p.contains("active_scene_idx") && p["active_scene_idx"].is_number_integer()) {
            if (auto* cell = session_.find_cell_mut(cid)) {
              const int max_idx = std::max(0, static_cast<int>(cell->scenes.size()) - 1);
              cell->active_scene_idx = std::clamp(p["active_scene_idx"].get<int>(), 0, max_idx);
            }
          }
        }
      }
      if (p.contains("show_left_sidebar") && p["show_left_sidebar"].is_boolean()) {
        left_sidebar_override = p["show_left_sidebar"].get<bool>();
      }
      if (p.contains("show_right_sidebar") && p["show_right_sidebar"].is_boolean()) {
        right_sidebar_override = p["show_right_sidebar"].get<bool>();
      }
      if (p.contains("show_queue") && p["show_queue"].is_boolean()) {
        show_queue = p["show_queue"].get<bool>();
      }
      if (p.value("quit", false)) {
        copilot_quit_requested_ = true;
      }
    };
    hooks.on_capture_snapshot =
        [this](const nlohmann::json& p,
               const std::shared_ptr<copilot::DeferredReply>&) -> std::optional<nlohmann::json> {
      const int c = std::clamp(p.value("cols", 140), 40, 320);
      const int r = std::clamp(p.value("rows", 42), 16, 120);
      const std::string ansi = render_offscreen_ansi(c, r, false);
      const std::string plain = copilot::strip_ansi_escapes(ansi);
      const std::string out_path = p.value("output_path", std::string{});
      if (!out_path.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(out_path).parent_path(), ec);
        std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
          return nlohmann::json{{"ok", false}, {"error", "Failed to open snapshot output path: " + out_path}};
        }
        ofs << plain;
        ofs.flush();
        if (!ofs.good()) {
          return nlohmann::json{{"ok", false}, {"error", "Failed to write snapshot output path: " + out_path}};
        }
      }
      return nlohmann::json{
          {"ok", true},
          {"result",
           {
               {"surface", "tui"},
               {"cols", c},
               {"rows", r},
               {"path", out_path},
               {"text", plain},
           }},
      };
    };
    if (copilot_.drain_on_main_thread(
            [&hooks](const std::string& m, const nlohmann::json& p,
                     const std::shared_ptr<copilot::DeferredReply>& def) {
              return copilot::dispatch_copilot_rpc(hooks, m, p, def);
            }) > 0u) {
      dirty = true;
    }
  }

  if (session_.poll_async_completions()) {
    refresh_project_state();
    dirty = true;
  }

  const auto completed = jobs_.poll_completed();
  if (!completed.empty()) {
    refresh_project_state();
    const auto& last = completed.back();
    if (last.cancelled) {
      toast("Cancelled: " + last.title);
    } else if (last.success) {
      toast("Finished: " + last.title);
    } else {
      toast("Failed: " + last.title + " — " + last.message);
    }
    dirty = true;
  }

  const auto notices = jobs_.poll_notices();
  if (!notices.empty()) {
    const auto& n = notices.back();
    if (!n.body.empty()) toast(n.title + ": " + n.body);
    else if (!n.title.empty()) toast(n.title);
    dirty = true;
  }

  const bool busy_now = jobs_.is_busy() || session_.running_or_queued_count() > 0u;
  if (busy_now != last_polled_busy_) {
    last_polled_busy_ = busy_now;
    dirty = true;
  }

  const auto now = std::chrono::steady_clock::now();
  if (dao_) {
    resource_monitor_.tick(0ULL, 0ULL, cached_total_tvb_bytes_, dao_->storage_root());
  }
  if (now - last_telemetry_redraw_ >= std::chrono::milliseconds(1000)) {
    last_telemetry_redraw_ = now;
    dirty = true;
  }

  ensure_valid_focus();
  return dirty;
}

// ---------------------------------------------------------------------------
// Focus, Chips & Cell Parameter Editing
// ---------------------------------------------------------------------------

void TuiApp::ensure_valid_focus() {
  const auto cells = session_.active_branch_cells();
  if (cells.empty()) {
    focused_cell_id_.clear();
    focused_chip_idx_ = -1;
    return;
  }
  for (const auto* c : cells) {
    if (c->id == focused_cell_id_) return;
  }
  focused_cell_id_ = cells.back()->id;
  focused_chip_idx_ = -1;
}

void TuiApp::focus_cell(const std::string& cell_id) {
  if (session_.find_cell(cell_id)) {
    focused_cell_id_ = cell_id;
    focused_chip_idx_ = -1;
    manual_scroll_active_ = false;
  }
}

void TuiApp::step_cell_focus(int delta) {
  const auto cells = session_.active_branch_cells();
  if (cells.empty()) return;
  int cur = -1;
  for (int i = 0; i < static_cast<int>(cells.size()); ++i) {
    if (cells[static_cast<size_t>(i)]->id == focused_cell_id_) {
      cur = i;
      break;
    }
  }
  if (cur < 0) cur = 0;
  const int next = std::clamp(cur + delta, 0, static_cast<int>(cells.size()) - 1);
  focused_cell_id_ = cells[static_cast<size_t>(next)]->id;
  focused_chip_idx_ = -1;
  manual_scroll_active_ = false;
}

std::vector<TuiApp::CellChip> TuiApp::chips_for_cell(
    const tvb::workbench::SessionCell& cell) const {
  std::vector<CellChip> chips;
  const auto* spec = workbench_.find_tool(cell.tool_id);
  if (!spec) return chips;

  // Dedicated ergonomic layout for param.space (up to 9 chips across 3 compact rows):
  // Row 1: [axis0: <key> 🔍] [dist0: Uniform ▾] [seed_dyn: ON/OFF]
  // Row 2: [axis1: <key> 🔍] [dist1: Uniform ▾] [steps0: ◄━●━━━► 4]
  // Row 3: [lo0: ◄━●━━━► ...] [hi0: ◄━●━━━► ...] [steps1: ◄━●━━━► 4]
  if (cell.tool_id == "param.space") {
    auto axis_domain = [&](int axis_idx) -> std::pair<double, double> {
      const std::string resolved_key = resolve_display_param_key(
          cell, axis_idx == 0 ? "axis0_key" : "axis1_key");
      double dlo = -10.0, dhi = 10.0;
      bool found = false;
      for (const auto& ep : discover_available_params_for_cell(cell, false, /*allow_dao=*/false)) {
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
    };

    const auto [dom0_lo, dom0_hi] = axis_domain(0);
    const std::vector<std::string> dist_choices = {"Uniform", "LogNormal", "Normal"};

    chips.push_back(CellChip{ChipKind::ParamPicker, "axis0_key", "axis0"});
    chips.push_back(CellChip{ChipKind::Enum, "axis0_dist", "dist0", false, {}, false, 0.0, 1.0, dist_choices});
    chips.push_back(CellChip{ChipKind::Bool, "seed_from_dyn", "seed_dyn"});

    chips.push_back(CellChip{ChipKind::ParamPicker, "axis1_key", "axis1"});
    chips.push_back(CellChip{ChipKind::Enum, "axis1_dist", "dist1", false, {}, false, 0.0, 1.0, dist_choices});
    chips.push_back(CellChip{ChipKind::Slider, "axis0_steps", "steps0", false, {}, true, 2.0, 32.0});

    chips.push_back(CellChip{ChipKind::Slider, "axis0_lo", "lo0", false, {}, false, dom0_lo, dom0_hi});
    chips.push_back(CellChip{ChipKind::Slider, "axis0_hi", "hi0", false, {}, false, dom0_lo, dom0_hi});
    chips.push_back(CellChip{ChipKind::Slider, "axis1_steps", "steps1", false, {}, true, 2.0, 32.0});
    return chips;
  }

  // Dedicated file browser chip for data.import_file
  if (cell.tool_id == "data.import_file") {
    chips.push_back(CellChip{ChipKind::FilePicker, "path", "file"});
    return chips;
  }

  // Dedicated ergonomic chip layout for model.configure (Named Reusable Neural Mass Regime)
  // Row 1: [preset: ... ▾] [label: ... ✎] [model: ... ▾]
  // Row 2: [params: Np ⌕] [from←auto] [dt: ...]
  if (cell.tool_id == "model.configure") {
    for (const auto& p : spec->params) {
      if (p.name == "preset" && !p.enum_choices.empty()) {
        chips.push_back(CellChip{ChipKind::Enum, "preset", "preset", false, {}, false, 0.0, 1.0, p.enum_choices});
        break;
      }
    }
    chips.push_back(CellChip{ChipKind::TextInput, "label", "label"});
    for (const auto& p : spec->params) {
      if (p.name == "model" && !p.enum_choices.empty()) {
        chips.push_back(CellChip{ChipKind::Enum, "model", "model", false, {}, false, 0.0, 1.0, p.enum_choices});
        break;
      }
    }
    chips.push_back(CellChip{ChipKind::ModelParams, "params", "params"});
    chips.push_back(CellChip{ChipKind::Binding, "dyn_range", "from", false, {}, false, 0.0, 1.0, {}, "DynamicsRange"});
    chips.push_back(CellChip{ChipKind::Slider, "dt", "dt", false, {}, false, 0.01, 5.0});
    return chips;
  }

  // Dedicated ergonomic chip layout for mosaic.add_subnetwork (up to 9 chips across 3 rows):
  // Row 1: [name: cortex ✎] [nodes: 38n (0:38) ⌕] [model: MontbrioPazoRoxin ▾]
  // Row 2: [regime←#1 MPR_Bist…] [use_dyn: ON] [params: 5p ⌕]
  // Row 3: [conn←#2 CONN] [mosaic←auto] [intra_a: ...]
  if (cell.tool_id == "mosaic.add_subnetwork") {
    chips.push_back(CellChip{ChipKind::TextInput, "name", "name"});
    chips.push_back(CellChip{ChipKind::NodePicker, "nodes", "nodes"});
    for (const auto& p : spec->params) {
      if (p.name == "model" && !p.enum_choices.empty()) {
        chips.push_back(CellChip{ChipKind::Enum, "model", "model", false, {}, false, 0.0, 1.0, p.enum_choices});
        break;
      }
    }
    chips.push_back(CellChip{ChipKind::Binding, "dyn_range", "regime", false, {}, false, 0.0, 1.0, {}, "DynamicsRange"});
    chips.push_back(CellChip{ChipKind::Bool, "apply_dyn", "use_dyn"});
    chips.push_back(CellChip{ChipKind::ModelParams, "model_params", "params"});
    chips.push_back(CellChip{ChipKind::Binding, "conn_gid", "conn", false, {}, false, 0.0, 1.0, {}, "Connectivity"});
    chips.push_back(CellChip{ChipKind::Binding, "mosaic_gid", "mosaic", false, {}, false, 0.0, 1.0, {}, "MosaicNetwork"});
    chips.push_back(CellChip{ChipKind::Slider, "intra_a", "intra_a", false, {}, false, 0.0, 5.0});
    return chips;
  }

  // Dedicated ergonomic chip layout for mosaic.add_projection:
  // Row 1: [mosaic←#3 MOSA] [src: ...] [tgt: ...]
  // Dedicated 9-chip layout for viz.brain so bindings, modes, and camera sliders
  // stay accessible without being truncated by the generic 6-chip cap.
  if (cell.tool_id == "viz.brain") {
    const std::string ov_mode =
        cell.params.is_object() ? cell.params.value("overlay_mode", std::string("Auto")) : "Auto";
    chips.push_back(CellChip{ChipKind::Binding, "surface_gid", "surf", false, {}, false, 0.0, 1.0, {}, "Surface"});
    chips.push_back(CellChip{ChipKind::Binding, "timeseries_gid", "ts", false, {}, false, 0.0, 1.0, {}, "TimeSeries"});
    chips.push_back(CellChip{ChipKind::Binding, "scalar_map_gid", "scalar", false, {}, false, 0.0, 1.0, {}, "MatrixAnalysis"});
    chips.push_back(CellChip{ChipKind::Enum, "mode", "mode", false, {}, false, 0.0, 1.0, {"surface", "connectome", "sensors", "tracts"}});
    chips.push_back(CellChip{ChipKind::Enum, "overlay_mode", "overlay", false, {}, false, 0.0, 1.0, {"Auto", "Activity", "ScalarMap", "Parcellation"}});
    chips.push_back(CellChip{ChipKind::Bool, "split_hemispheres", "split"});
    chips.push_back(CellChip{ChipKind::Slider, "yaw_deg", "yaw", false, {}, false, -180.0, 180.0});
    chips.push_back(CellChip{ChipKind::Slider, "pitch_deg", "pitch", false, {}, false, -85.0, 85.0});
    if (ov_mode == "Auto" || ov_mode == "ScalarMap") {
      chips.push_back(CellChip{ChipKind::Slider, "scalar_row", "row", false, {}, true, 0.0, 32.0});
    }
    return chips;
  }

  // Row 2: [bidir: ON/OFF] [a: ...] [scale: ...]
  if (cell.tool_id == "mosaic.add_projection") {
    chips.push_back(CellChip{ChipKind::Binding, "mosaic_gid", "mosaic", false, {}, false, 0.0, 1.0, {}, "MosaicNetwork"});
    chips.push_back(CellChip{ChipKind::Slider, "src_subnet", "src", false, {}, true, 0.0, 16.0});
    chips.push_back(CellChip{ChipKind::Slider, "tgt_subnet", "tgt", false, {}, true, 0.0, 16.0});
    chips.push_back(CellChip{ChipKind::Bool, "bidirectional", "bidir"});
    chips.push_back(CellChip{ChipKind::Slider, "coupling_a", "a", false, {}, false, 0.0, 5.0});
    chips.push_back(CellChip{ChipKind::Slider, "scale", "scale", false, {}, false, 0.0, 5.0});
    return chips;
  }

  const bool is_dyn_tool = (cell.tool_id.rfind("dyn.", 0) == 0);

  auto append_bindings = [&]() {
    for (const auto& p : spec->params) {
      if (p.kind == tvb::workbench::ParamKind::DatatypeRef) {
        CellChip ch;
        ch.kind = ChipKind::Binding;
        ch.param_name = p.name;
        ch.display_name = short_param_label(p.name);
        ch.datatype_filter = p.datatype_filter;
        chips.push_back(std::move(ch));
      }
    }
  };

  // 1. Input DatatypeRef bindings first (except on dyn.* tools where live model sliders come first)
  if (!is_dyn_tool) append_bindings();

  // 2. For dynamics cells carrying nested model "params" (e.g. eta, J, a, omega),
  //    expose up to 2 primary model parameters as live slider chips!
  if (cell.params.is_object() && cell.params.contains("params") &&
      cell.params["params"].is_object()) {
    const std::string model_name = cell.params.value("model", std::string("MontbrioPazoRoxin"));
    const auto& pobj = cell.params["params"];
    static const std::vector<std::string> kPriority = {"eta", "J", "a", "I", "omega", "Delta", "tau"};
    std::vector<std::string> ordered_keys;
    for (const auto& pk : kPriority) {
      if (pobj.contains(pk) && pobj[pk].is_number()) ordered_keys.push_back(pk);
    }
    for (auto it = pobj.begin(); it != pobj.end(); ++it) {
      if (!it.value().is_number()) continue;
      if (std::find(ordered_keys.begin(), ordered_keys.end(), it.key()) == ordered_keys.end()) {
        ordered_keys.push_back(it.key());
      }
    }
    int added_nested = 0;
    for (const auto& k : ordered_keys) {
      if (added_nested >= 2) break;
      const double cur_v = pobj[k].get<double>();
      double lo = cur_v - 10.0;
      double hi = cur_v + 10.0;
      if (const auto* meta = find_model_param_meta(model_name, k)) {
        if (meta->hi > meta->lo) {
          lo = std::min(meta->lo, cur_v);
          hi = std::max(meta->hi, cur_v);
        }
      }
      CellChip ch;
      ch.kind = ChipKind::Slider;
      ch.param_name = "params." + k;
      ch.display_name = k;
      ch.is_nested_model_param = true;
      ch.nested_key = k;
      ch.is_int = false;
      ch.min_val = lo;
      ch.max_val = hi;
      chips.push_back(std::move(ch));
      ++added_nested;
    }
  }
  if (is_dyn_tool) {
    // Keep nested sliders (eta, J) as chips 0 and 1, then expose [model ▾], [params ⌕],
    // [label ✎] (on phase_plane_2d), and [regime←...] / [mosaic←...] bindings!
    for (const auto& p : spec->params) {
      if (p.name == "model" && !p.enum_choices.empty()) {
        chips.push_back(CellChip{ChipKind::Enum, "model", "model", false, {}, false, 0.0, 1.0, p.enum_choices});
        break;
      }
    }
    chips.push_back(CellChip{ChipKind::ModelParams, "params", "params"});
    if (cell.tool_id == "dyn.phase_plane_2d") {
      chips.push_back(CellChip{ChipKind::TextInput, "label", "label"});
    }
    append_bindings();
  }

  // 3. ToolSpec interactive controls (Sliders, Enums, Bools)
  for (const auto& p : spec->params) {
    if (is_dyn_tool && p.name == "model") continue;
    if (!tvb::workbench::is_param_visible(p, cell.params, spec)) continue;
    if ((p.kind == tvb::workbench::ParamKind::Float ||
         p.kind == tvb::workbench::ParamKind::Int) &&
        p.has_range && p.max_val > p.min_val) {
      CellChip ch;
      ch.kind = ChipKind::Slider;
      ch.param_name = p.name;
      ch.display_name = short_param_label(p.name);
      ch.is_int = (p.kind == tvb::workbench::ParamKind::Int);
      ch.min_val = p.min_val;
      ch.max_val = p.max_val;
      chips.push_back(std::move(ch));
    } else if (p.kind == tvb::workbench::ParamKind::Enum && !p.enum_choices.empty()) {
      CellChip ch;
      ch.kind = ChipKind::Enum;
      ch.param_name = p.name;
      ch.display_name = short_param_label(p.name);
      ch.enum_choices = p.enum_choices;
      if (p.name == "model") {
        for (const auto& mn : tvb_gui::all_model_catalog_names()) {
          if (std::find(ch.enum_choices.begin(), ch.enum_choices.end(), mn) == ch.enum_choices.end()) {
            ch.enum_choices.push_back(mn);
          }
        }
      }
      chips.push_back(std::move(ch));
    } else if (p.kind == tvb::workbench::ParamKind::ModelParam) {
      std::string active_model;
      const bool inh = cell.params.is_object() && cell.params.value("inherit_mosaic", true);
      if (inh && cell.payload.is_object() && cell.payload.contains("model") &&
          cell.payload["model"].is_string()) {
        active_model = cell.payload["model"].get<std::string>();
      }
      if (active_model.empty() && cell.params.is_object() && cell.params.contains("model") &&
          cell.params["model"].is_string()) {
        active_model = cell.params["model"].get<std::string>();
      }
      if (active_model.empty()) active_model = "MontbrioPazoRoxin";
      std::vector<std::string> param_choices;
      if (const auto* entry = tvb_gui::find_model_catalog_entry(active_model)) {
        for (const auto& mp : entry->params) param_choices.push_back(mp.name);
      }
      if (!param_choices.empty()) {
        CellChip ch;
        ch.kind = ChipKind::Enum;
        ch.param_name = p.name;
        ch.display_name = short_param_label(p.name);
        ch.enum_choices = std::move(param_choices);
        chips.push_back(std::move(ch));
      }
    } else if (p.kind == tvb::workbench::ParamKind::String) {
      if ((cell.tool_id.rfind("fit.", 0) == 0) &&
          (p.name == "param0_key" || p.name == "param1_key" || p.name == "param_path")) {
        chips.push_back(CellChip{ChipKind::ParamPicker, p.name, short_param_label(p.name)});
      } else {
        chips.push_back(CellChip{ChipKind::TextInput, p.name, short_param_label(p.name)});
      }
    } else if (p.kind == tvb::workbench::ParamKind::Bool) {
      CellChip ch;
      ch.kind = ChipKind::Bool;
      ch.param_name = p.name;
      ch.display_name = short_param_label(p.name);
      chips.push_back(std::move(ch));
    }
  }

  // Show up to 6 primary chips cleanly inside the cell card (Right Inspector shows ALL)
  if (chips.size() > 6u) {
    chips.resize(6u);
  }
  return chips;
}

double TuiApp::read_slider_value(const tvb::workbench::SessionCell& cell,
                                 const CellChip& chip) const {
  if (chip.is_nested_model_param) {
    if (cell.params.is_object() && cell.params.contains("params") &&
        cell.params["params"].is_object() &&
        cell.params["params"].contains(chip.nested_key) &&
        cell.params["params"][chip.nested_key].is_number()) {
      return cell.params["params"][chip.nested_key].get<double>();
    }
    return 0.5 * (chip.min_val + chip.max_val);
  }
  // For param.space auto-bounds (axis0_lo == 0 && axis0_hi == 0), display the resolved axis bound!
  if (cell.tool_id == "param.space" &&
      (chip.param_name == "axis0_lo" || chip.param_name == "axis0_hi" ||
       chip.param_name == "axis1_lo" || chip.param_name == "axis1_hi")) {
    const bool is_ax1 = (chip.param_name == "axis1_lo" || chip.param_name == "axis1_hi");
    const bool is_hi = (chip.param_name == "axis0_hi" || chip.param_name == "axis1_hi");
    const std::string k_lo = is_ax1 ? "axis1_lo" : "axis0_lo";
    const std::string k_hi = is_ax1 ? "axis1_hi" : "axis0_hi";
    const double raw_lo = cell.params.is_object() ? cell.params.value(k_lo, 0.0) : 0.0;
    const double raw_hi = cell.params.is_object() ? cell.params.value(k_hi, 0.0) : 0.0;
    if (raw_hi > raw_lo) {
      return is_hi ? raw_hi : raw_lo;
    }
    const size_t ax_idx = is_ax1 ? 1u : 0u;
    if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
        cell.payload["parameter_space"].is_object() &&
        cell.payload["parameter_space"].contains("axes") &&
        cell.payload["parameter_space"]["axes"].is_array() &&
        cell.payload["parameter_space"]["axes"].size() > ax_idx) {
      const auto& ax = cell.payload["parameter_space"]["axes"][ax_idx];
      return is_hi ? ax.value("hi", chip.max_val) : ax.value("lo", chip.min_val);
    }
    return is_hi ? chip.max_val : chip.min_val;
  }
  if (cell.params.is_object() && cell.params.contains(chip.param_name) &&
      cell.params[chip.param_name].is_number()) {
    return cell.params[chip.param_name].get<double>();
  }
  return chip.min_val;
}

void TuiApp::write_slider_value(const std::string& cell_id, const CellChip& chip, double raw_val) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  double clamped = std::clamp(raw_val, chip.min_val, chip.max_val);
  if (chip.is_int) {
    const int64_t iv = static_cast<int64_t>(std::llround(clamped));
    const double cur = read_slider_value(*cell, chip);
    if (std::fabs(static_cast<double>(iv) - cur) <= 1e-12) return;
    session_.set_cell_param(cell_id, chip.param_name, iv);
    refresh_project_state();
    return;
  }
  // Round float cleanly to avoid floating noise
  const double span = chip.max_val - chip.min_val;
  const double prec = (span <= 2.0) ? 1000.0 : (span <= 50.0 ? 100.0 : 10.0);
  clamped = std::round(clamped * prec) / prec;
  clamped = std::clamp(clamped, chip.min_val, chip.max_val);

  // Materialize companion auto-bound on param.space so scrubbing lo/hi immediately takes effect
  if (cell->tool_id == "param.space" &&
      (chip.param_name == "axis0_lo" || chip.param_name == "axis0_hi" ||
       chip.param_name == "axis1_lo" || chip.param_name == "axis1_hi")) {
    const bool is_ax1 = (chip.param_name == "axis1_lo" || chip.param_name == "axis1_hi");
    const bool is_hi = (chip.param_name == "axis0_hi" || chip.param_name == "axis1_hi");
    const std::string k_lo = is_ax1 ? "axis1_lo" : "axis0_lo";
    const std::string k_hi = is_ax1 ? "axis1_hi" : "axis0_hi";
    CellChip lo_chip = chip;
    lo_chip.param_name = k_lo;
    CellChip hi_chip = chip;
    hi_chip.param_name = k_hi;
    const double orig_lo = read_slider_value(*cell, lo_chip);
    const double orig_hi = read_slider_value(*cell, hi_chip);
    double cur_lo = orig_lo;
    double cur_hi = orig_hi;
    const double eps = std::max(1e-3, span * 0.02);
    if (is_hi) {
      cur_hi = std::max(clamped, cur_lo + eps);
    } else {
      cur_lo = std::min(clamped, cur_hi - eps);
    }
    const double raw_lo = cell->params.is_object() ? cell->params.value(k_lo, 0.0) : 0.0;
    const double raw_hi = cell->params.is_object() ? cell->params.value(k_hi, 0.0) : 0.0;
    const bool already_materialized = (raw_hi > raw_lo);
    if (already_materialized && std::fabs(cur_lo - orig_lo) <= 1e-12 &&
        std::fabs(cur_hi - orig_hi) <= 1e-12) {
      return;
    }
    json patch = json::object();
    patch[k_lo] = cur_lo;
    patch[k_hi] = cur_hi;
    session_.set_cell_params(cell_id, patch);
    refresh_project_state();
    return;
  }

  const double cur = read_slider_value(*cell, chip);
  if (std::fabs(clamped - cur) <= 1e-12) return;

  if (chip.is_nested_model_param) {
    json pobj = (cell->params.is_object() && cell->params.contains("params") &&
                 cell->params["params"].is_object())
                    ? cell->params["params"]
                    : json::object();
    pobj[chip.nested_key] = clamped;
    session_.set_cell_param(cell_id, "params", pobj);
  } else {
    session_.set_cell_param(cell_id, chip.param_name, clamped);
  }
  refresh_project_state();
}

void TuiApp::nudge_slider_chip(const std::string& cell_id, const CellChip& chip, int dir) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell || dir == 0) return;
  const double cur = read_slider_value(*cell, chip);
  const double span = std::max(1e-9, chip.max_val - chip.min_val);
  double step = span * 0.05;
  if (chip.is_int) {
    step = std::max(1.0, std::round(step));
  }
  write_slider_value(cell_id, chip, cur + (dir > 0 ? step : -step));
}

void TuiApp::cycle_binding_chip(const std::string& cell_id, const CellChip& chip, int dir) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  auto sources = session_.compatible_sources_for_port(cell_id, chip.param_name);
  if (sources.empty()) {
    toast("No compatible sources for " + chip.param_name);
    return;
  }
  // Include empty ("auto") as an option at the end so users can reset to auto
  sources.push_back("");
  std::string cur;
  auto it = cell->input_bindings.find(chip.param_name);
  if (it != cell->input_bindings.end()) cur = it->second;

  int idx = -1;
  for (int i = 0; i < static_cast<int>(sources.size()); ++i) {
    if (sources[static_cast<size_t>(i)] == cur) {
      idx = i;
      break;
    }
  }
  const int n = static_cast<int>(sources.size());
  const int next = (idx < 0) ? 0 : ((idx + dir + n) % n);
  session_.set_cell_binding(cell_id, chip.param_name, sources[static_cast<size_t>(next)]);
  refresh_project_state();
  toast(chip.display_name + " <- " + format_binding_label(sources[static_cast<size_t>(next)]));
}

void TuiApp::cycle_enum_chip(const std::string& cell_id, const CellChip& chip, int dir) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell || chip.enum_choices.empty()) return;
  std::string cur =
      (cell->params.is_object() && cell->params.contains(chip.param_name) &&
       cell->params[chip.param_name].is_string())
          ? cell->params[chip.param_name].get<std::string>()
          : chip.enum_choices.front();
  if (chip.param_name == "model" &&
      (cell->tool_id == "model.configure" || cell->tool_id.rfind("dyn.", 0) == 0)) {
    const std::string active_m = resolve_active_model_name(*cell);
    if (!active_m.empty()) cur = active_m;
  }
  int idx = 0;
  for (int i = 0; i < static_cast<int>(chip.enum_choices.size()); ++i) {
    if (chip.enum_choices[static_cast<size_t>(i)] == cur) {
      idx = i;
      break;
    }
  }
  const int n = static_cast<int>(chip.enum_choices.size());
  const int next = (idx + dir + n) % n;
  const std::string chosen = chip.enum_choices[static_cast<size_t>(next)];

  json patch = json::object();
  patch[chip.param_name] = chosen;

  // Auto-sync continuation bounds when cycling a ModelParam chip
  if (const auto* spec = workbench_.find_tool(cell->tool_id)) {
    for (const auto& sp : spec->params) {
      if (sp.name == chip.param_name && sp.kind == tvb::workbench::ParamKind::ModelParam) {
        const std::string active_model =
            cell->params.is_object() ? cell->params.value("model", std::string("MontbrioPazoRoxin"))
                                     : std::string("MontbrioPazoRoxin");
        if (const auto* meta = find_model_param_meta(active_model, chosen); meta && meta->hi > meta->lo) {
          if (sp.name == "param_name" && cell->tool_id == "dyn.continue_1d") {
            patch["p_min"] = meta->lo;
            patch["p_max"] = meta->hi;
          } else if (sp.name == "param1" && cell->tool_id == "dyn.continue_codim2") {
            patch["p1_min"] = meta->lo;
            patch["p1_max"] = meta->hi;
          } else if (sp.name == "param2" && cell->tool_id == "dyn.continue_codim2") {
            patch["p2_min"] = meta->lo;
            patch["p2_max"] = meta->hi;
          }
        }
        break;
      }
    }
  }

  if (chip.param_name == "preset" && cell->tool_id == "model.configure") {
    if (chosen != "custom") {
      // Clear label and params atomically so the preset cleanly adopts its curated label/model/params
      patch["label"] = "";
      patch["params"] = json::object();
    }
  } else if (chip.param_name == "preset" && cell->tool_id == "model.custom_expr") {
    const json preset_patch = tvb::workbench::custom_expr_preset_params(chosen);
    if (preset_patch.is_object() && !preset_patch.empty()) {
      for (auto it = preset_patch.begin(); it != preset_patch.end(); ++it) {
        patch[it.key()] = it.value();
      }
    }
  } else if (chip.param_name == "model") {
    // When switching neural mass model, clear stale parameter overrides and detaching inherited regimes
    if (cell->tool_id == "model.configure") {
      patch["preset"] = "custom";
      patch["params"] = json::object();
      patch["dyn_range"] = "";
    } else if (cell->tool_id.rfind("dyn.", 0) == 0) {
      patch["params"] = json::object();
      patch["dyn_range"] = "";
      patch["inherit_mosaic"] = false;
      if (const auto* entry = tvb_gui::find_model_catalog_entry(chosen);
          entry && !entry->params.empty()) {
        if (cell->tool_id == "dyn.continue_1d") {
          patch["param_name"] = entry->params[0].name;
          patch["p_min"] = entry->params[0].lo;
          patch["p_max"] = entry->params[0].hi;
        } else if (cell->tool_id == "dyn.continue_codim2") {
          patch["param1"] = entry->params[0].name;
          patch["p1_min"] = entry->params[0].lo;
          patch["p1_max"] = entry->params[0].hi;
          if (entry->params.size() > 1) {
            patch["param2"] = entry->params[1].name;
            patch["p2_min"] = entry->params[1].lo;
            patch["p2_max"] = entry->params[1].hi;
          }
        }
      }
    } else if (cell->tool_id == "mosaic.add_subnetwork") {
      patch["model_params"] = json::object();
    } else if (cell->tool_id.rfind("fit.", 0) == 0) {
      if (const auto* entry = tvb_gui::find_model_catalog_entry(chosen);
          entry && !entry->params.empty()) {
        auto has_param = [&](const std::string& p) {
          for (const auto& pm : entry->params) {
            if (pm.name == p) return true;
          }
          return false;
        };
        const std::string first_p = entry->params[0].name;
        for (const char* k : {"param0_key", "param_path"}) {
          if (cell->params.is_object() && cell->params.contains(k) && cell->params[k].is_string()) {
            const std::string cur = cell->params[k].get<std::string>();
            if (cur.rfind("model.", 0) == 0 && !has_param(cur.substr(6))) {
              patch[k] = "model." + first_p;
            }
          }
        }
        if (cell->params.is_object() && cell->params.contains("param1_key") &&
            cell->params["param1_key"].is_string()) {
          const std::string cur = cell->params["param1_key"].get<std::string>();
          if (cur.rfind("model.", 0) == 0 && !has_param(cur.substr(6))) {
            patch["param1_key"] =
                (entry->params.size() > 1) ? ("model." + entry->params[1].name) : "coupling_scale";
          }
        }
      }
    }
  }
  session_.set_cell_params(cell_id, patch);
  refresh_project_state();
}

void TuiApp::toggle_bool_chip(const std::string& cell_id, const CellChip& chip) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  const bool cur = (cell->params.is_object() && cell->params.contains(chip.param_name) &&
                    cell->params[chip.param_name].is_boolean())
                       ? cell->params[chip.param_name].get<bool>()
                       : false;
  session_.set_cell_param(cell_id, chip.param_name, !cur);
  refresh_project_state();
}

std::vector<TuiApp::ParamPickerEntry> TuiApp::discover_available_params_for_cell(
    const tvb::workbench::SessionCell& cell, bool include_none, bool allow_dao) const {
  std::vector<ParamPickerEntry> out;
  if (include_none) {
    ParamPickerEntry none_e;
    none_e.key = "none";
    none_e.description = "(none — 1D Parameter Space)";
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

  // 2. Bound upstream mosaic cell's payload["available_params"] or cached/DAO load
  std::string mos_gid;
  auto bit = cell.input_bindings.find("mosaic_gid");
  if (bit != cell.input_bindings.end()) {
    const std::string& tgt = bit->second;
    if (tgt.rfind("cell:", 0) == 0) {
      if (const auto* src = session_.find_cell(tgt.substr(5))) {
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

  // 3. Fallback: latest MosaicNetwork in project_records_
  if (mos_gid.empty()) {
    for (auto it = project_records_.rbegin(); it != project_records_.rend(); ++it) {
      if (tvb::workbench::datatype_matches_filter(it->type, "MosaicNetwork")) {
        mos_gid = it->gid;
        break;
      }
    }
  }
  if (!mos_gid.empty()) {
    auto cit = sweep_params_cache_.find(mos_gid);
    if (cit != sweep_params_cache_.end()) {
      for (const auto& e : cit->second) out.push_back(e);
      return out;
    }
    if (allow_dao && dao_) {
      std::vector<ParamPickerEntry> discovered;
      if (auto mos = dao_->load_mosaic(mos_gid)) {
        for (const auto& st : mos->available_sweep_params()) {
          ParamPickerEntry e;
          e.key = st.key;
          e.description = st.description;
          e.default_val = st.default_val;
          e.lo = st.domain.lo;
          e.hi = st.domain.hi;
          discovered.push_back(std::move(e));
        }
      }
      if (sweep_params_cache_.size() > 16u) sweep_params_cache_.clear();
      sweep_params_cache_[mos_gid] = discovered;
      for (const auto& e : discovered) out.push_back(e);
    }
  }
  return out;
}

std::string TuiApp::resolve_display_param_key(const tvb::workbench::SessionCell& cell,
                                              const std::string& param_name) const {
  if (cell.params.is_object() && cell.params.contains(param_name) &&
      cell.params[param_name].is_string()) {
    const std::string raw = cell.params[param_name].get<std::string>();
    if (raw == "none" || raw == "NONE" || raw == "-") return "none";
    if (!raw.empty()) {
      // If payload resolved a canonical key for this axis, show it
      const size_t ax_idx = (param_name == "axis1_key") ? 1u : 0u;
      if (cell.payload.is_object() && cell.payload.contains("parameter_space") &&
          cell.payload["parameter_space"].is_object() &&
          cell.payload["parameter_space"].contains("axes") &&
          cell.payload["parameter_space"]["axes"].is_array() &&
          cell.payload["parameter_space"]["axes"].size() > ax_idx) {
        const std::string rk =
            cell.payload["parameter_space"]["axes"][ax_idx].value("key", raw);
        if (!rk.empty()) return rk;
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

void TuiApp::open_param_picker(const std::string& cell_id, const std::string& param_name) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  const bool include_none = (param_name == "axis1_key");
  auto entries = discover_available_params_for_cell(*cell, include_none);
  if (entries.empty()) {
    toast("No sweepable Mosaic parameters found yet — add a Mosaic subnetwork first");
    return;
  }
  close_all_modals();
  composer_focused_ = false;
  show_param_picker_ = true;
  param_picker_cell_id_ = cell_id;
  param_picker_param_name_ = param_name;
  param_picker_query_.clear();
  param_picker_entries_ = std::move(entries);
  param_picker_sel_ = 0;

  // Pre-select the currently active key
  const std::string cur = resolve_display_param_key(*cell, param_name);
  for (int i = 0; i < static_cast<int>(param_picker_entries_.size()); ++i) {
    if (param_picker_entries_[static_cast<size_t>(i)].key == cur) {
      param_picker_sel_ = i;
      break;
    }
  }
  toast("Fuzzy Parameter Picker (" + std::to_string(param_picker_entries_.size()) +
        " params) — type to filter, Enter to pick");
}

std::vector<TuiApp::ParamPickerEntry> TuiApp::filtered_param_picker_entries() const {
  if (param_picker_query_.empty()) return param_picker_entries_;
  std::vector<std::pair<int, ParamPickerEntry>> scored;
  for (const auto& e : param_picker_entries_) {
    const int s1 = fuzzy_score_str(param_picker_query_, e.key);
    const int s2 = fuzzy_score_str(param_picker_query_, e.description);
    const int best = std::max(s1 >= 0 ? s1 + 60 : -1, s2);
    if (best >= 0) scored.emplace_back(best, e);
  }
  std::stable_sort(scored.begin(), scored.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<ParamPickerEntry> out;
  out.reserve(scored.size());
  for (auto& kv : scored) out.push_back(std::move(kv.second));
  return out;
}

void TuiApp::apply_param_picker_selection(const ParamPickerEntry& entry) {
  if (param_picker_cell_id_.empty() || param_picker_param_name_.empty()) {
    show_param_picker_ = false;
    clear_hit_state();
    return;
  }
  const std::string cid = param_picker_cell_id_;
  const std::string pname = param_picker_param_name_;
  show_param_picker_ = false;
  param_picker_query_.clear();
  clear_hit_state();

  // Reset lo/hi to 0.0 and apply axis key atomically so param.space auto-adopts the new
  // parameter's physiological domain or DynamicsRange bifurcation bounds in a single rerun!
  json patch = json::object();
  if (pname == "axis0_key") {
    patch["axis0_lo"] = 0.0;
    patch["axis0_hi"] = 0.0;
  } else if (pname == "axis1_key") {
    patch["axis1_lo"] = 0.0;
    patch["axis1_hi"] = 0.0;
  }
  patch[pname] = entry.key;
  session_.set_cell_params(cid, patch);
  refresh_project_state();
  toast(short_param_label(pname) + " = " + entry.key +
        (entry.is_none ? " (1D space)" : (" [" + format_compact_num(entry.lo, false) + ".." +
                                          format_compact_num(entry.hi, false) + "]")));
}

void TuiApp::open_file_picker(const std::string& cell_id, const std::string& start_dir) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  close_all_modals();
  composer_focused_ = false;
  show_file_picker_ = true;
  file_picker_cell_id_ = cell_id;
  file_picker_query_.clear();
  file_picker_sel_ = 0;

  std::error_code ec;
  fs::path dir;
  if (!start_dir.empty() && fs::is_directory(start_dir, ec)) {
    dir = fs::path(start_dir);
  } else if (cell->params.is_object() && cell->params.contains("path") &&
             cell->params["path"].is_string() && !cell->params["path"].get<std::string>().empty()) {
    fs::path prev(cell->params["path"].get<std::string>());
    if (fs::is_directory(prev, ec)) dir = prev;
    else if (prev.has_parent_path() && fs::is_directory(prev.parent_path(), ec)) dir = prev.parent_path();
  }
  if (dir.empty()) {
    if (!file_picker_dir_.empty() && fs::is_directory(file_picker_dir_, ec)) {
      dir = fs::path(file_picker_dir_);
    } else {
      dir = fs::current_path(ec);
    }
  }
  file_picker_dir_ = normalize_dir_path(dir).string();
  refresh_file_picker_entries();
  toast("File Browser — browse dirs or type/paste path (.npz/.zip/.h5/.csv), Enter to import");
}

void TuiApp::refresh_file_picker_entries() {
  file_picker_entries_.clear();
  std::error_code ec;
  fs::path dir = normalize_dir_path(fs::path(file_picker_dir_));
  file_picker_dir_ = dir.string();
  if (!fs::is_directory(dir, ec) || ec) {
    toast("Directory unavailable: " + file_picker_dir_);
    return;
  }

  if (dir.has_parent_path() && dir.parent_path() != dir) {
    FilePickerEntry up;
    up.name = "..";
    up.full_path = normalize_dir_path(dir.parent_path()).string();
    up.ext_badge = "UP";
    up.is_dir = true;
    up.is_parent = true;
    file_picker_entries_.push_back(std::move(up));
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
  std::error_code it_ec;
  const auto opts = fs::directory_options::skip_permission_denied;
  auto it = fs::directory_iterator(dir, opts, it_ec);
  if (it_ec) {
    toast("Cannot read directory: " + it_ec.message());
  } else {
    for (const fs::directory_iterator end_it; !it_ec && it != end_it; it.increment(it_ec)) {
      const auto& entry = *it;
      const std::string name = entry.path().filename().string();
      if (name.empty() || name[0] == '.') continue;
      std::error_code e2;
      if (entry.is_directory(e2) && !e2) {
        FilePickerEntry fe;
        fe.name = name + "/";
        fe.full_path = normalize_dir_path(entry.path()).string();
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
          std::error_code e3;
          const auto sz = entry.file_size(e3);
          fe.size_bytes = e3 ? 0u : static_cast<uint64_t>(sz);
          fe.is_dir = false;
          files.push_back(std::move(fe));
        }
      }
    }
    if (it_ec) {
      toast("Directory read error: " + it_ec.message());
    }
  }
  auto by_name = [](const FilePickerEntry& a, const FilePickerEntry& b) { return a.name < b.name; };
  std::sort(dirs.begin(), dirs.end(), by_name);
  std::sort(files.begin(), files.end(), by_name);
  for (auto& f : files) file_picker_entries_.push_back(std::move(f));
  for (auto& d : dirs) file_picker_entries_.push_back(std::move(d));
  file_picker_sel_ = 0;
}

std::vector<TuiApp::FilePickerEntry> TuiApp::filtered_file_picker_entries() const {
  if (file_picker_query_.empty()) return file_picker_entries_;
  std::vector<std::pair<int, FilePickerEntry>> scored;
  for (const auto& e : file_picker_entries_) {
    const int s = fuzzy_score_str(file_picker_query_, e.name + " " + e.ext_badge);
    if (s >= 0) scored.emplace_back(s, e);
  }
  std::stable_sort(scored.begin(), scored.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<FilePickerEntry> out;
  out.reserve(scored.size());
  for (auto& kv : scored) out.push_back(std::move(kv.second));
  return out;
}

void TuiApp::activate_file_picker_entry(const FilePickerEntry& entry) {
  if (entry.is_dir) {
    file_picker_dir_ = normalize_dir_path(fs::path(entry.full_path)).string();
    file_picker_query_.clear();
    refresh_file_picker_entries();
    return;
  }
  submit_file_picker_path(entry.full_path);
}

void TuiApp::submit_file_picker_path(const std::string& raw_path) {
  const std::string expanded = expand_tilde(trim_ws(raw_path));
  if (expanded.empty()) {
    toast("Path cannot be empty");
    return;
  }
  fs::path candidate(expanded);
  if (!candidate.is_absolute()) {
    candidate = fs::path(file_picker_dir_) / candidate;
  }
  std::error_code ec;
  if (fs::is_directory(candidate, ec) && !ec) {
    file_picker_dir_ = normalize_dir_path(candidate).string();
    file_picker_query_.clear();
    refresh_file_picker_entries();
    return;
  }
  ec.clear();
  if (!fs::exists(candidate, ec) || ec) {
    toast("Path not found: " + raw_path);
    return;
  }
  const std::string path = candidate.lexically_normal().string();
  const std::string cid = file_picker_cell_id_;
  show_file_picker_ = false;
  file_picker_query_.clear();
  clear_hit_state();
  if (!cid.empty()) {
    session_.set_cell_param(cid, "path", path);
    if (const auto* c = session_.find_cell(cid)) {
      if (c->state != tvb::workbench::CellState::Clean) {
        session_.run_cell(cid, /*cascade_downstream=*/true, /*force_sync=*/false);
      }
    }
    refresh_project_state();
    toast("Importing: " + fs::path(path).filename().string());
  }
}

std::string TuiApp::resolve_display_node_summary(const tvb::workbench::SessionCell& cell) const {
  if (cell.payload.is_object() && cell.payload.contains("mosaic_summary") &&
      cell.payload["mosaic_summary"].is_object() &&
      cell.payload["mosaic_summary"].contains("subnets") &&
      cell.payload["mosaic_summary"]["subnets"].is_array()) {
    const auto& subs = cell.payload["mosaic_summary"]["subnets"];
    const std::string req_name = cell.params.is_object() ? cell.params.value("name", std::string()) : "";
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
      if (!spec.empty()) return std::to_string(n_nodes) + "n (" + trunc_str(spec, 11) + ")";
      return std::to_string(n_nodes) + "n";
    }
  }
  if (cell.params.is_object() && cell.params.contains("nodes") &&
      cell.params["nodes"].is_string() && !cell.params["nodes"].get<std::string>().empty()) {
    return trunc_str(cell.params["nodes"].get<std::string>(), 14);
  }
  return "pick";
}

void TuiApp::open_node_picker(const std::string& cell_id) {
  if (!session_.find_cell(cell_id) || !dao_) return;

  const nlohmann::json regions_json = session_.connectivity_regions_for_cell(cell_id);
  if (!regions_json.is_array() || regions_json.empty()) {
    toast("Bind a Connectivity first (or run conn.synthetic) before picking nodes");
    return;
  }

  node_picker_regions_.clear();
  node_picker_regions_.reserve(regions_json.size());
  for (const auto& rj : regions_json) {
    if (!rj.is_object()) continue;
    NodePickerRegion r;
    r.idx = rj.value("idx", 0);
    r.label = rj.value("label", std::string("R" + std::to_string(r.idx)));
    const std::string h = rj.value("hemi", std::string());
    if (h == "L" || h == "l") r.hemi = 0;
    else if (h == "R" || h == "r") r.hemi = 1;
    else r.hemi = -1;
    r.cortical = rj.value("cortical", true) ? 1 : 0;
    r.owner = rj.value("owner", std::string());
    r.selected = rj.value("selected", false);
    node_picker_regions_.push_back(std::move(r));
  }

  const int n_regions = static_cast<int>(node_picker_regions_.size());
  close_all_modals();
  composer_focused_ = false;
  show_node_picker_ = true;
  node_picker_cell_id_ = cell_id;
  node_picker_query_.clear();
  node_picker_sel_ = 0;
  toast("Node Assigner (" + std::to_string(n_regions) + " regions) — Space:toggle, presets/filter, Enter:apply");
}

std::vector<int> TuiApp::filtered_node_picker_indices() const {
  std::vector<int> out;
  for (int i = 0; i < static_cast<int>(node_picker_regions_.size()); ++i) {
    if (node_picker_query_.empty()) {
      out.push_back(i);
      continue;
    }
    const auto& r = node_picker_regions_[static_cast<size_t>(i)];
    std::string hay = std::to_string(r.idx) + " " + r.label + " " +
                      (r.hemi == 0 ? "left lh" : (r.hemi == 1 ? "right rh" : "")) + " " +
                      (r.cortical ? "cortical cort" : "subcortical subc") + " " +
                      (r.owner.empty() ? "free unassigned" : r.owner);
    if (fuzzy_score_str(node_picker_query_, hay) >= 0) {
      out.push_back(i);
    }
  }
  return out;
}

void TuiApp::apply_node_picker_preset(int preset_id) {
  const auto vis = filtered_node_picker_indices();
  switch (preset_id) {
    case 0:  // All
      for (auto& r : node_picker_regions_) r.selected = true;
      break;
    case 1:  // None
      for (auto& r : node_picker_regions_) r.selected = false;
      break;
    case 2:  // Free (unassigned by other subnets)
      for (auto& r : node_picker_regions_) r.selected = r.owner.empty();
      break;
    case 3:  // Left hemi
      for (auto& r : node_picker_regions_) r.selected = (r.hemi == 0);
      break;
    case 4:  // Right hemi
      for (auto& r : node_picker_regions_) r.selected = (r.hemi == 1);
      break;
    case 5:  // Cortical
      for (auto& r : node_picker_regions_) r.selected = (r.cortical != 0);
      break;
    case 6:  // Subcortical
      for (auto& r : node_picker_regions_) r.selected = (r.cortical == 0);
      break;
    case 7:  // +Shown (add all filtered matches)
      for (int idx : vis) node_picker_regions_[static_cast<size_t>(idx)].selected = true;
      break;
    case 8:  // Apply
      apply_node_picker_selection();
      return;
    default:
      break;
  }
}

void TuiApp::apply_node_picker_selection() {
  std::vector<int32_t> picked;
  for (const auto& r : node_picker_regions_) {
    if (r.selected) picked.push_back(r.idx);
  }
  if (picked.empty()) {
    toast("Select at least 1 region before applying (Space to toggle, or click [Free]/[All])");
    return;
  }
  // Format compact range expression e.g. "0:12,38:44"
  std::string spec;
  size_t i = 0;
  while (i < picked.size()) {
    size_t j = i;
    while (j + 1 < picked.size() && picked[j + 1] == picked[j] + 1) ++j;
    if (!spec.empty()) spec += ",";
    if (j > i) spec += std::to_string(picked[i]) + ":" + std::to_string(picked[j] + 1);
    else spec += std::to_string(picked[i]);
    i = j + 1;
  }

  const std::string cid = node_picker_cell_id_;
  show_node_picker_ = false;
  node_picker_query_.clear();
  clear_hit_state();
  if (!cid.empty()) {
    session_.set_cell_param(cid, "nodes", spec);
    refresh_project_state();
    toast("Assigned " + std::to_string(picked.size()) + " node(s) [" + trunc_str(spec, 28) + "]");
  }
}

void TuiApp::open_text_input(const std::string& cell_id, const std::string& param_name,
                             const std::string& title) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  close_all_modals();
  composer_focused_ = false;
  show_text_input_ = true;
  text_input_mode_ = TextInputMode::CellParam;
  text_input_cell_id_ = cell_id;
  text_input_param_name_ = param_name;
  text_input_asset_gid_.clear();
  text_input_title_ = title;
  text_input_buf_.clear();
  if (cell->params.is_object() && cell->params.contains(param_name) &&
      cell->params[param_name].is_string()) {
    text_input_buf_ = cell->params[param_name].get<std::string>();
  }
  if (text_input_buf_.empty() && cell->payload.is_object() &&
      cell->payload.contains(param_name) && cell->payload[param_name].is_string()) {
    text_input_buf_ = cell->payload[param_name].get<std::string>();
  }
  text_input_replace_on_type_ = !text_input_buf_.empty();
  toast("Editing " + param_name + " — type name, Enter to save, Esc to cancel");
}

void TuiApp::open_session_rename() {
  close_all_modals();
  composer_focused_ = false;
  show_text_input_ = true;
  text_input_mode_ = TextInputMode::SessionTitle;
  text_input_cell_id_.clear();
  text_input_param_name_.clear();
  text_input_asset_gid_.clear();
  text_input_title_ = "SESSION TITLE";
  text_input_buf_ = session_.title();
  text_input_replace_on_type_ = !text_input_buf_.empty();
  toast("Renaming session #" + session_.session_id() + " — type title, Enter to save, Esc to cancel");
}

void TuiApp::open_branch_rename() {
  close_all_modals();
  composer_focused_ = false;
  show_text_input_ = true;
  text_input_mode_ = TextInputMode::BranchName;
  text_input_cell_id_.clear();
  text_input_param_name_.clear();
  text_input_asset_gid_.clear();
  text_input_title_ = "BRANCH NAME";
  text_input_buf_ = session_.active_branch_id();
  for (const auto& b : session_.branches()) {
    if (b.id == session_.active_branch_id()) {
      text_input_buf_ = b.name;
      break;
    }
  }
  text_input_replace_on_type_ = !text_input_buf_.empty();
  toast("Renaming active branch — type name, Enter to save, Esc to cancel");
}

void TuiApp::open_asset_rename(const dao::DataTypeRecord& rec) {
  // Keep show_library_ open underneath so saving/cancelling returns seamlessly to Project Library
  clear_hit_state();
  library_confirm_delete_gid_.clear();
  composer_focused_ = false;
  show_text_input_ = true;
  text_input_mode_ = TextInputMode::AssetTitle;
  text_input_cell_id_.clear();
  text_input_param_name_.clear();
  text_input_asset_gid_ = rec.gid;
  text_input_title_ = "ASSET TITLE";
  text_input_buf_ = rec.title;
  text_input_replace_on_type_ = !text_input_buf_.empty();
  toast("Renaming asset [" + short_badge(rec.type) + "] — type new title, Enter to save, Esc to cancel");
}

void TuiApp::commit_text_input() {
  const auto mode = text_input_mode_;
  const std::string cid = text_input_cell_id_;
  const std::string pname = text_input_param_name_;
  const std::string agid = text_input_asset_gid_;
  const std::string val = trim_ws(text_input_buf_);
  show_text_input_ = false;
  text_input_buf_.clear();
  text_input_replace_on_type_ = false;
  clear_hit_state();

  switch (mode) {
    case TextInputMode::CellParam:
      if (!cid.empty() && !pname.empty()) {
        session_.set_cell_param(cid, pname, val);
        refresh_project_state();
        toast(pname + " = '" + (val.empty() ? "(auto)" : val) + "'");
      }
      break;
    case TextInputMode::SessionTitle:
      if (val.empty()) {
        toast("Name cannot be empty");
        break;
      }
      session_.set_title(val);
      refresh_project_state();
      toast("Session renamed to '" + session_.title() + "'");
      break;
    case TextInputMode::BranchName:
      if (val.empty()) {
        toast("Name cannot be empty");
        break;
      }
      if (session_.rename_branch(session_.active_branch_id(), val)) {
        refresh_project_state();
        toast("Branch renamed to '" + val + "'");
      }
      break;
    case TextInputMode::AssetTitle:
      if (val.empty()) {
        toast("Name cannot be empty");
        break;
      }
      if (dao_ && !agid.empty()) {
        if (auto rec = dao_->find_record(agid)) {
          std::string err;
          if (dao_->update_datatype_metadata(rec->gid, val, rec->subject, rec->state,
                                             rec->user_tags, &err)) {
            refresh_project_state();
            toast("Renamed asset to '" + val + "'");
          } else {
            toast("Rename failed: " + err);
          }
        }
      }
      break;
  }
}

void TuiApp::open_library(const std::string& preselect_gid) {
  refresh_project_state();
  close_all_modals();
  composer_focused_ = false;
  show_library_ = true;
  library_tab_ = 0;
  library_query_.clear();
  library_sel_ = 0;

  if (!preselect_gid.empty()) {
    const auto recs = filtered_library_records();
    for (int i = 0; i < static_cast<int>(recs.size()); ++i) {
      if (recs[static_cast<size_t>(i)].gid == preselect_gid) {
        library_sel_ = i;
        break;
      }
    }
  }
  toast("Project Library (" + std::to_string(project_records_.size()) +
        " assets) — Enter/^B:Bind, ^N:New Cell, ^R:Rename, ^G:Jump, ^X:Delete");
}

std::vector<dao::DataTypeRecord> TuiApp::filtered_library_records() const {
  auto matches_tab = [&](const dao::DataTypeRecord& r) -> bool {
    const std::string b = short_badge(r.type);
    switch (library_tab_) {
      case 0: return true;  // ALL
      case 1: return b == "REGM" || tvb::workbench::datatype_matches_filter(r.type, "DynamicalRegime");
      case 2: return b == "CONN" || tvb::workbench::datatype_matches_filter(r.type, "Connectivity");
      case 3: return b == "MOSA" || tvb::workbench::datatype_matches_filter(r.type, "MosaicNetwork");
      case 4: return b == "TS" || tvb::workbench::datatype_matches_filter(r.type, "TimeSeries");
      case 5: return b == "PSE" || tvb::workbench::datatype_matches_filter(r.type, "PseSweepGroup");
      case 6: return b == "POST" || b == "RES" || b == "CALB" ||
                     r.type.find("Posterior") != std::string::npos;
      default: return true;
    }
  };

  std::vector<dao::DataTypeRecord> tab_recs;
  tab_recs.reserve(project_records_.size());
  for (auto it = project_records_.rbegin(); it != project_records_.rend(); ++it) {
    if (matches_tab(*it)) tab_recs.push_back(*it);
  }
  if (library_query_.empty()) return tab_recs;

  std::vector<std::pair<int, dao::DataTypeRecord>> scored;
  scored.reserve(tab_recs.size());
  for (auto& r : tab_recs) {
    const std::string orig = dao::ProjectDao::extract_origin_session_id(r);
    const int s_title = fuzzy_score_str(library_query_, r.title);
    const std::string hay = short_badge(r.type) + " " + r.type + " " + r.title + " " +
                            r.shape_summary + " #" + orig + " " + r.gid;
    const int s_all = fuzzy_score_str(library_query_, hay);
    const int best = std::max(s_title >= 0 ? s_title + 60 : -1, s_all);
    if (best >= 0) scored.emplace_back(best, std::move(r));
  }
  std::stable_sort(scored.begin(), scored.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<dao::DataTypeRecord> out;
  out.reserve(scored.size());
  for (auto& kv : scored) out.push_back(std::move(kv.second));
  return out;
}

void TuiApp::library_bind_selected() {
  library_confirm_delete_gid_.clear();
  const auto recs = filtered_library_records();
  if (recs.empty()) {
    toast("No matching asset selected");
    return;
  }
  const int idx = std::clamp(library_sel_, 0, static_cast<int>(recs.size()) - 1);
  const auto& rec = recs[static_cast<size_t>(idx)];

  ensure_valid_focus();
  const auto* cell = session_.find_cell(focused_cell_id_);
  const auto* spec = cell ? workbench_.find_tool(cell->tool_id) : nullptr;
  if (!cell || !spec) {
    toast("No focused cell to bind to — use [+New ^N] to start a cell with '" + rec.title + "'");
    return;
  }

  std::string chosen_port;
  // 1. Prefer the currently focused matching Binding chip if one is active
  const auto chips = chips_for_cell(*cell);
  if (focused_chip_idx_ >= 0 && focused_chip_idx_ < static_cast<int>(chips.size())) {
    const auto& ch = chips[static_cast<size_t>(focused_chip_idx_)];
    if (ch.kind == ChipKind::Binding &&
        tvb::workbench::datatype_matches_filter(rec.type, ch.datatype_filter)) {
      chosen_port = ch.param_name;
    }
  }
  // 2. Otherwise prefer the first UNBOUND matching DatatypeRef port, falling back to first matching port
  if (chosen_port.empty()) {
    std::string first_match;
    for (const auto& p : spec->params) {
      if (p.kind == tvb::workbench::ParamKind::DatatypeRef &&
          tvb::workbench::datatype_matches_filter(rec.type, p.datatype_filter)) {
        if (first_match.empty()) first_match = p.name;
        auto bit = cell->input_bindings.find(p.name);
        if (bit == cell->input_bindings.end() || bit->second.empty()) {
          chosen_port = p.name;
          break;
        }
      }
    }
    if (chosen_port.empty()) chosen_port = first_match;
  }

  if (!chosen_port.empty()) {
    session_.set_cell_binding(cell->id, chosen_port, "gid:" + rec.gid);
    show_library_ = false;
    library_query_.clear();
    clear_hit_state();
    refresh_project_state();
    toast("Bound " + cell->id + "." + chosen_port + " <- " + rec.title);
    return;
  }
  toast(cell->tool_id + " has no port accepting [" + short_badge(rec.type) + "] — try [+New ^N]");
}

void TuiApp::library_new_cell_from_selected() {
  library_confirm_delete_gid_.clear();
  const auto recs = filtered_library_records();
  if (recs.empty()) {
    toast("No matching asset selected");
    return;
  }
  const int idx = std::clamp(library_sel_, 0, static_cast<int>(recs.size()) - 1);
  const auto& rec = recs[static_cast<size_t>(idx)];

  const auto spawn = tvb::workbench::SessionDAG::default_tool_for_datatype(rec.type);
  if (!spawn) {
    toast("No default new-cell workflow for [" + short_badge(rec.type) + "] — use [Bind ^B]");
    return;
  }

  if (!workbench_.find_tool(spawn->tool_id)) {
    toast("Tool not available: " + spawn->tool_id);
    return;
  }

  const std::string cid = session_.add_cell(spawn->tool_id, json::object(), "", /*auto_run=*/false);
  if (!cid.empty()) {
    session_.set_cell_binding(cid, spawn->port_name, "gid:" + rec.gid);
    session_.run_cell(cid, /*cascade_downstream=*/false, /*force_sync=*/false);
    focus_cell(cid);
    show_library_ = false;
    library_query_.clear();
    clear_hit_state();
    refresh_project_state();
    toast("Added " + cid + ": " + spawn->tool_id + " <- " + rec.title);
  }
}

void TuiApp::library_rename_selected() {
  library_confirm_delete_gid_.clear();
  const auto recs = filtered_library_records();
  if (recs.empty()) {
    toast("No asset selected to rename");
    return;
  }
  const int idx = std::clamp(library_sel_, 0, static_cast<int>(recs.size()) - 1);
  open_asset_rename(recs[static_cast<size_t>(idx)]);
}

void TuiApp::library_jump_selected() {
  library_confirm_delete_gid_.clear();
  const auto recs = filtered_library_records();
  if (recs.empty()) {
    toast("No asset selected");
    return;
  }
  const int idx = std::clamp(library_sel_, 0, static_cast<int>(recs.size()) - 1);
  const auto& rec = recs[static_cast<size_t>(idx)];
  std::string origin = dao::ProjectDao::extract_origin_session_id(rec);
  if (origin.empty() && dao_) {
    origin = dao_->origin_session_for_datatype(rec.gid);
  }
  if (origin.empty()) {
    toast("No origin session recorded for '" + rec.title + "'");
    return;
  }
  if (origin == session_.session_id()) {
    show_library_ = false;
    library_query_.clear();
    clear_hit_state();
    toast("Already in origin session #" + origin);
    return;
  }
  switch_to_session(origin);
}

void TuiApp::library_delete_selected() {
  const auto recs = filtered_library_records();
  if (recs.empty() || !dao_) {
    library_confirm_delete_gid_.clear();
    toast("No asset selected to delete");
    return;
  }
  const int idx = std::clamp(library_sel_, 0, static_cast<int>(recs.size()) - 1);
  const auto rec = recs[static_cast<size_t>(idx)];
  if (library_confirm_delete_gid_ != rec.gid) {
    library_confirm_delete_gid_ = rec.gid;
    toast("Press Ctrl+X or click [Confirm Del?] again to delete '" + rec.title + "'");
    return;
  }
  library_confirm_delete_gid_.clear();
  std::string err;
  if (dao_->delete_datatype(active_project_.id, rec.gid, &err)) {
    brain_cache_.clear();
    refresh_project_state();
    const int n_after = static_cast<int>(filtered_library_records().size());
    library_sel_ = (n_after > 0) ? std::clamp(library_sel_, 0, n_after - 1) : 0;
    toast("Deleted asset: " + rec.title);
  } else {
    toast("Delete failed: " + err);
  }
}

std::string TuiApp::resolve_active_model_name(const tvb::workbench::SessionCell& cell) const {
  const std::string param_model =
      (cell.params.is_object() && cell.params.contains("model") && cell.params["model"].is_string())
          ? cell.params["model"].get<std::string>()
          : std::string();
  const bool preset_active =
      (cell.tool_id == "model.configure" && cell.params.is_object() &&
       cell.params.contains("preset") && cell.params["preset"].is_string() &&
       !cell.params["preset"].get<std::string>().empty() &&
       cell.params["preset"].get<std::string>() != "custom");
  const bool prefer_payload =
      (cell.state == tvb::workbench::CellState::Clean) || param_model.empty() || preset_active;

  if (prefer_payload && cell.payload.is_object()) {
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
      const std::string req_name = cell.params.is_object() ? cell.params.value("name", std::string()) : "";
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
  }
  if (!param_model.empty()) {
    return param_model;
  }
  return "MontbrioPazoRoxin";
}

void TuiApp::open_model_params_editor(const std::string& cell_id) {
  const auto* cell = session_.find_cell(cell_id);
  if (!cell) return;
  const std::string mname = resolve_active_model_name(*cell);
  const ModelCatalogEntry* cat = find_model_catalog_entry(mname);
  if (!cat || cat->params.empty()) {
    toast("No editable parameters found for model '" + mname + "'");
    return;
  }

  // Gather active parameter values (payload resolved values <- explicit cell param dict)
  std::unordered_map<std::string, double> cur_vals;
  for (const auto& mp : cat->params) cur_vals[mp.name] = mp.default_val;

  auto merge_json_dict = [&](const json& obj) {
    if (!obj.is_object()) return;
    for (auto it = obj.begin(); it != obj.end(); ++it) {
      if (it.value().is_number()) cur_vals[it.key()] = it.value().get<double>();
    }
  };
  if (cell->payload.is_object()) {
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
      const std::string req_name = cell->params.is_object() ? cell->params.value("name", std::string()) : "";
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
  const std::string dict_key = (cell->tool_id == "mosaic.add_subnetwork") ? "model_params" : "params";
  if (cell->params.is_object() && cell->params.contains(dict_key)) {
    merge_json_dict(cell->params[dict_key]);
  }

  model_params_rows_.clear();
  for (const auto& mp : cat->params) {
    ModelParamEditRow row;
    row.name = mp.name;
    row.doc = mp.doc;
    row.default_val = mp.default_val;
    row.value = cur_vals.count(mp.name) ? cur_vals[mp.name] : mp.default_val;
    row.lo = (mp.hi > mp.lo) ? std::min(mp.lo, row.value) : (row.value - 10.0);
    row.hi = (mp.hi > mp.lo) ? std::max(mp.hi, row.value) : (row.value + 10.0);
    model_params_rows_.push_back(std::move(row));
  }

  close_all_modals();
  composer_focused_ = false;
  show_model_params_ = true;
  model_params_cell_id_ = cell_id;
  model_params_model_name_ = mname;
  model_params_dict_key_ = dict_key;
  model_params_sel_ = 0;
  model_params_num_buf_.clear();
  toast("Model Parameters (" + mname + ") — h/l:scrub, type exact number+Enter, r:reset, Esc:done");
}

bool TuiApp::commit_model_param_row(int row_idx, double new_val) {
  if (row_idx < 0 || row_idx >= static_cast<int>(model_params_rows_.size())) return false;
  if (!std::isfinite(new_val)) return false;
  const auto* cell = session_.find_cell(model_params_cell_id_);
  if (!cell) return false;

  auto& r = model_params_rows_[static_cast<size_t>(row_idx)];
  r.value = new_val;
  if (new_val < r.lo) r.lo = new_val;
  if (new_val > r.hi) r.hi = new_val;

  json pobj = (cell->params.is_object() && cell->params.contains(model_params_dict_key_) &&
               cell->params[model_params_dict_key_].is_object())
                  ? cell->params[model_params_dict_key_]
                  : json::object();
  pobj[r.name] = new_val;
  session_.set_cell_param(model_params_cell_id_, model_params_dict_key_, pobj);
  refresh_project_state();
  return true;
}

void TuiApp::activate_chip(const std::string& cell_id, const CellChip& chip, int dir) {
  switch (chip.kind) {
    case ChipKind::Binding:
      cycle_binding_chip(cell_id, chip, dir);
      break;
    case ChipKind::Slider:
      nudge_slider_chip(cell_id, chip, dir);
      break;
    case ChipKind::Enum:
      cycle_enum_chip(cell_id, chip, dir);
      break;
    case ChipKind::Bool:
      toggle_bool_chip(cell_id, chip);
      break;
    case ChipKind::ParamPicker:
      open_param_picker(cell_id, chip.param_name);
      break;
    case ChipKind::FilePicker:
      open_file_picker(cell_id);
      break;
    case ChipKind::NodePicker:
      open_node_picker(cell_id);
      break;
    case ChipKind::TextInput:
      open_text_input(cell_id, chip.param_name, chip.display_name);
      break;
    case ChipKind::ModelParams:
      open_model_params_editor(cell_id);
      break;
  }
}

void TuiApp::scrub_slider_at_x(const HitTarget& target, const ftxui::Box& box, int mx) {
  const int span = std::max(1, box.x_max - box.x_min);
  const double t01 = std::clamp(static_cast<double>(mx - box.x_min) / static_cast<double>(span),
                                0.0, 1.0);
  const double val = target.min_val + t01 * (target.max_val - target.min_val);

  CellChip chip;
  chip.kind = ChipKind::Slider;
  chip.param_name = target.param_name;
  chip.is_nested_model_param = target.is_nested_model_param;
  chip.nested_key = target.nested_key;
  chip.is_int = target.is_int;
  chip.min_val = target.min_val;
  chip.max_val = target.max_val;
  write_slider_value(target.target_id, chip, val);
}

// ---------------------------------------------------------------------------
// Actions (Policy, Branches, Composer, Starter Cards, Sessions)
// ---------------------------------------------------------------------------

void TuiApp::cycle_auto_threshold() {
  auto& p = session_.policy_mut();
  if (!p.enabled) {
    p.enabled = true;
    p.threshold_ms = 1000.0;
    toast("Auto-rerun: < 1.0s");
  } else if (std::fabs(p.threshold_ms - 1000.0) < 1.0) {
    p.threshold_ms = 2000.0;
    toast("Auto-rerun: < 2.0s");
  } else if (std::fabs(p.threshold_ms - 2000.0) < 1.0) {
    p.threshold_ms = 5000.0;
    toast("Auto-rerun: < 5.0s");
  } else if (std::fabs(p.threshold_ms - 5000.0) < 1.0) {
    p.threshold_ms = 500.0;
    toast("Auto-rerun: < 0.5s");
  } else {
    p.enabled = false;
    p.always_rerun_all = false;
    toast("Auto-rerun: OFF (manual [R] to run stale)");
  }
  save_session(nullptr);
}

void TuiApp::toggle_always_rerun() {
  auto& p = session_.policy_mut();
  p.always_rerun_all = !p.always_rerun_all;
  if (p.always_rerun_all) {
    p.enabled = true;
    toast("ALWAYS RERUN: ON (all downstream cells rerun automatically)");
  } else {
    toast("ALWAYS RERUN: OFF (threshold < " +
          format_compact_num(p.threshold_ms / 1000.0, false) + "s)");
  }
  save_session(nullptr);
}

void TuiApp::cycle_active_branch() {
  const auto& brs = session_.branches();
  if (brs.size() <= 1u) {
    toast("Only 1 branch (" + session_.active_branch_id() + ") — press [f] to fork");
    return;
  }
  size_t idx = 0;
  for (size_t i = 0; i < brs.size(); ++i) {
    if (brs[i].id == session_.active_branch_id()) {
      idx = i;
      break;
    }
  }
  const auto& next = brs[(idx + 1u) % brs.size()];
  dragging_slider_ = false;
  session_.switch_branch(next.id);
  ensure_valid_focus();
  toast("Switched to branch: " + next.name);
}

void TuiApp::fork_after_cell(const std::string& after_id) {
  const std::string bid = session_.fork_branch(after_id);
  ensure_valid_focus();
  std::string bname = bid;
  for (const auto& b : session_.branches()) {
    if (b.id == bid) {
      bname = b.name;
      break;
    }
  }
  toast("Forked branch '" + bname + "'" +
        (after_id.empty() ? "" : (" after " + after_id)));
}

void TuiApp::delete_focused_or_cell(const std::string& cell_id) {
  if (cell_id.empty()) return;
  dragging_slider_ = false;
  if (session_.remove_cell(cell_id)) {
    ensure_valid_focus();
    toast("Deleted cell " + cell_id);
  } else {
    toast("Cannot delete " + cell_id + " (owned by shared parent branch prefix)");
  }
}

void TuiApp::insert_suggested_item(const tvb::workbench::SuggestedItem& item) {
  // Always append to the tail of the active branch so incremental pipes
  // (conn -> +subnet -> +subnet -> +projection -> sim) never break if an earlier cell was focused.
  if (item.is_workflow) {
    const auto ids = session_.add_workflow(item.id, "", /*auto_run=*/true);
    if (!ids.empty()) {
      focused_cell_id_ = ids.back();
      focused_chip_idx_ = -1;
      manual_scroll_active_ = false;
      refresh_project_state();
      toast("Expanded workflow " + item.id + " (" + std::to_string(ids.size()) + " cells)");
    }
  } else {
    const bool is_import = (item.id == "data.import_file");
    const std::string cid = session_.add_cell(item.id, json::object(), "",
                                              /*auto_run=*/!is_import);
    if (!cid.empty()) {
      // Explicitly added cells run immediately (queued in background for heavy tools,
      // while future parameter edits obey the <threshold_ms auto-rerun policy).
      if (!is_import) {
        if (const auto* added = session_.find_cell(cid)) {
          if (added->state == tvb::workbench::CellState::Pending) {
            session_.run_cell(cid, /*cascade_downstream=*/false);
          }
        }
      }
      focused_cell_id_ = cid;
      focused_chip_idx_ = -1;
      manual_scroll_active_ = false;
      refresh_project_state();
      if (is_import) {
        open_file_picker(cid);
      } else {
        toast("Added " + cid + ": " + item.id);
      }
    }
  }
}

void TuiApp::launch_starter_card(int idx) {
  // Zone 1: Atomic From-Scratch Bricks (0..2)
  if (idx == 0) {
    const std::string c1 = session_.add_cell(
        "data.load_tvb_dataset", {{"dataset", "conn_76"}}, "", /*auto_run=*/false);
    if (!c1.empty()) {
      focused_cell_id_ = c1;
      session_.run_cell(c1, /*cascade_downstream=*/false);
    }
    toast("Loading TVB Default 76-Region Connectome (cached locally after first download)...");
  } else if (idx == 1) {
    const std::string c1 = session_.add_cell("data.import_file", json::object(), "", /*auto_run=*/false);
    if (!c1.empty()) {
      focused_cell_id_ = c1;
      focused_chip_idx_ = -1;
      manual_scroll_active_ = false;
      refresh_project_state();
      open_file_picker(c1);
      return;
    }
  } else if (idx == 2) {
    const std::string c1 = session_.add_cell("conn.synthetic", json::object(), "", /*auto_run=*/true);
    if (!c1.empty()) focused_cell_id_ = c1;
    toast("Created Synthetic Connectome — click Next: [+mosaic.add_subnetwork] or press [a]");
  // Zone 2: Template Workflows (3..5)
  } else if (idx == 3) {
    auto ids = session_.add_workflow("workflow.corticothalamic_sweep", "", /*auto_run=*/true);
    if (!ids.empty()) focused_cell_id_ = ids.back();
    toast("Expanded Corticothalamic Sweep (8 granular cells) — press [R] to run queued sweep");
  } else if (idx == 4) {
    auto ids = session_.add_workflow("workflow.mpr_bifurcation_map", "", /*auto_run=*/true);
    if (!ids.empty()) focused_cell_id_ = ids.front();
    toast("Launched MPR Bifurcation Map (3 reactive cells)");
  } else if (idx == 5) {
    const std::string c1 = session_.add_cell("data.create_synthetic_kit", json::object(), "", true);
    const std::string c2 = session_.add_cell("viz.brain", json::object(), c1, true);
    focused_cell_id_ = c2.empty() ? c1 : c2;
    toast("Created Synthetic Brain Kit + Live 2D Braille Brain");
  }
  focused_chip_idx_ = -1;
  manual_scroll_active_ = false;
  refresh_project_state();
}

void TuiApp::switch_to_session(const std::string& session_id) {
  save_session(nullptr);
  std::string err;
  if (session_.load_from_dao(session_id, &err)) {
    brain_cache_.clear();
    sweep_params_cache_.clear();
    focused_cell_id_.clear();
    focused_chip_idx_ = -1;
    manual_scroll_active_ = false;
    library_query_.clear();
    close_all_modals();
    refresh_project_state();
    ensure_valid_focus();
    toast("Loaded session #" + session_.session_id());
  } else {
    toast("Load failed: " + err);
  }
}

// ---------------------------------------------------------------------------
// Mouse Hit-Testing & Event Dispatch
// ---------------------------------------------------------------------------

Element TuiApp::make_hit(Element el, HitTarget target) {
  hit_boxes_.emplace_back();
  target.box = &hit_boxes_.back();
  ftxui::Box* box_ptr = target.box;
  hit_targets_.push_back(std::move(target));
  return std::move(el) | reflect(*box_ptr);
}

const HitTarget* TuiApp::find_hit_at(int x, int y, bool modal_only) const {
  const HitTarget* best = nullptr;
  int best_area = 1e9;
  for (const auto& h : hit_targets_) {
    if (!h.box || h.box->IsEmpty()) continue;
    if (modal_only && h.priority < 30) continue;
    if (!modal_only && h.priority >= 30) continue;
    if (!modal_only && h.in_stream && !stream_viewport_box_.IsEmpty() &&
        !stream_viewport_box_.Contain(x, y)) {
      continue;
    }
    if (!h.box->Contain(x, y)) continue;
    const int area = (h.box->x_max - h.box->x_min + 1) * (h.box->y_max - h.box->y_min + 1);
    if (!best || h.priority > best->priority ||
        (h.priority == best->priority && area <= best_area)) {
      best = &h;
      best_area = area;
    }
  }
  return best;
}

void TuiApp::dispatch_hit(const HitTarget& hit, std::function<void()> on_quit) {
  (void)on_quit;
  switch (hit.kind) {
    case HitKind::None:
      break;
    case HitKind::ToggleLeftSidebar:
      left_sidebar_override = !effective_show_left(last_render_cols_);
      break;
    case HitKind::ToggleRightSidebar:
      right_sidebar_override = !effective_show_right(last_render_cols_);
      break;
    case HitKind::CycleBranch:
      cycle_active_branch();
      break;
    case HitKind::ForkBranch:
      fork_after_cell(focused_cell_id_);
      break;
    case HitKind::CycleAutoThreshold:
      cycle_auto_threshold();
      break;
    case HitKind::ToggleAlwaysRerun:
      toggle_always_rerun();
      break;
    case HitKind::RunStaleAll: {
      const size_t n = session_.run_stale_cells();
      refresh_project_state();
      toast("Running " + std::to_string(n) + " stale cell(s)");
      break;
    }
    case HitKind::OpenQueue: {
      const bool was_open = show_queue;
      close_all_modals();
      show_queue = !was_open;
      break;
    }
    case HitKind::OpenSessions: {
      refresh_project_state();
      const bool was_open = show_sessions;
      close_all_modals();
      show_sessions = !was_open;
      session_sel_ = 0;
      break;
    }
    case HitKind::OpenLibrary:
      open_library(hit.target_id);
      break;
    case HitKind::RenameSession:
      open_session_rename();
      break;
    case HitKind::OpenHelp: {
      const bool was_open = show_help;
      close_all_modals();
      show_help = !was_open;
      break;
    }
    case HitKind::CycleTheme:
      cycle_theme();
      break;
    case HitKind::SelectBranch:
      dragging_slider_ = false;
      if (session_.switch_branch(hit.target_id)) {
        ensure_valid_focus();
        toast("Switched branch: " + hit.target_id);
      }
      break;
    case HitKind::SelectCell:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        composer_focused_ = false;
      }
      break;
    case HitKind::RunCell:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        session_.run_cell(hit.target_id, /*cascade_downstream=*/true, /*force_sync=*/false);
        refresh_project_state();
        toast("Running " + hit.target_id);
      }
      break;
    case HitKind::ForkAfterCell:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        fork_after_cell(hit.target_id);
      }
      break;
    case HitKind::ToggleCollapseCell:
      if (auto* c = session_.find_cell_mut(hit.target_id)) {
        c->collapsed = !c->collapsed;
        save_session(nullptr);
      }
      break;
    case HitKind::DeleteCell:
      delete_focused_or_cell(hit.target_id);
      break;
    case HitKind::PrevScene:
      if (auto* c = session_.find_cell_mut(hit.target_id)) {
        if (!c->scenes.empty()) {
          const int n = static_cast<int>(c->scenes.size());
          c->active_scene_idx = (c->active_scene_idx - 1 + n) % n;
        }
      }
      break;
    case HitKind::NextScene:
      if (auto* c = session_.find_cell_mut(hit.target_id)) {
        if (!c->scenes.empty()) {
          const int n = static_cast<int>(c->scenes.size());
          c->active_scene_idx = (c->active_scene_idx + 1) % n;
        }
      }
      break;
    case HitKind::ParamBinding: {
      if (const auto* c = session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        const auto chips = chips_for_cell(*c);
        bool found = false;
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            cycle_binding_chip(hit.target_id, chips[static_cast<size_t>(i)], +1);
            found = true;
            break;
          }
        }
        if (!found) {
          if (const auto* spec = workbench_.find_tool(c->tool_id)) {
            for (const auto& p : spec->params) {
              if (p.name == hit.param_name &&
                  p.kind == tvb::workbench::ParamKind::DatatypeRef) {
                CellChip fallback;
                fallback.kind = ChipKind::Binding;
                fallback.param_name = p.name;
                fallback.display_name = short_param_label(p.name);
                fallback.datatype_filter = p.datatype_filter;
                cycle_binding_chip(hit.target_id, fallback, +1);
                break;
              }
            }
          }
        }
      }
      break;
    }
    case HitKind::ParamSlider:
      if (const auto* c = session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        const auto chips = chips_for_cell(*c);
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            break;
          }
        }
      }
      break;
    case HitKind::ParamEnum: {
      if (const auto* c = session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        const auto chips = chips_for_cell(*c);
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            cycle_enum_chip(hit.target_id, chips[static_cast<size_t>(i)], +1);
            break;
          }
        }
      }
      break;
    }
    case HitKind::ParamBool: {
      if (const auto* c = session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        const auto chips = chips_for_cell(*c);
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            toggle_bool_chip(hit.target_id, chips[static_cast<size_t>(i)]);
            break;
          }
        }
      }
      break;
    }
    case HitKind::ParamPicker: {
      if (const auto* c = session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        const auto chips = chips_for_cell(*c);
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            break;
          }
        }
        open_param_picker(hit.target_id, hit.param_name);
      }
      break;
    }
    case HitKind::ParamPickerPick: {
      const auto filtered = filtered_param_picker_entries();
      if (hit.index >= 0 && hit.index < static_cast<int>(filtered.size())) {
        apply_param_picker_selection(filtered[static_cast<size_t>(hit.index)]);
      }
      break;
    }
    case HitKind::FilePicker:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        focused_chip_idx_ = hit.index;
        open_file_picker(hit.target_id);
      }
      break;
    case HitKind::FilePickerPick: {
      const auto filtered = filtered_file_picker_entries();
      if (hit.index >= 0 && hit.index < static_cast<int>(filtered.size())) {
        activate_file_picker_entry(filtered[static_cast<size_t>(hit.index)]);
      }
      break;
    }
    case HitKind::NodePicker:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        focused_chip_idx_ = hit.index;
        open_node_picker(hit.target_id);
      }
      break;
    case HitKind::NodePickerToggle:
      if (hit.index >= 0 && hit.index < static_cast<int>(node_picker_regions_.size())) {
        node_picker_regions_[static_cast<size_t>(hit.index)].selected =
            !node_picker_regions_[static_cast<size_t>(hit.index)].selected;
      }
      break;
    case HitKind::NodePickerPreset:
      apply_node_picker_preset(hit.index);
      break;
    case HitKind::TextInput:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        focused_chip_idx_ = hit.index;
        open_text_input(hit.target_id, hit.param_name, short_param_label(hit.param_name));
      }
      break;
    case HitKind::ModelParams:
      if (session_.find_cell(hit.target_id)) {
        focus_cell(hit.target_id);
        focused_chip_idx_ = hit.index;
        open_model_params_editor(hit.target_id);
      }
      break;
    case HitKind::ModelParamRow:
      if (hit.index >= 0 && hit.index < static_cast<int>(model_params_rows_.size())) {
        model_params_sel_ = hit.index;
        model_params_num_buf_.clear();
      }
      break;
    case HitKind::ComposerFocus:
      if (!composer_focused_) {
        composer_focused_ = true;
        composer_sel_ = 0;
      }
      break;
    case HitKind::ComposerPick: {
      const std::string tail_anchor = active_branch_tail_id(session_);
      const auto suggs = session_.suggest_next(tail_anchor, composer_query_);
      if (hit.index >= 0 && hit.index < static_cast<int>(suggs.size())) {
        insert_suggested_item(suggs[static_cast<size_t>(hit.index)]);
      }
      composer_focused_ = false;
      composer_query_.clear();
      composer_sel_ = 0;
      break;
    }
    case HitKind::QuickChipAdd: {
      tvb::workbench::SuggestedItem item;
      item.is_workflow = hit.is_workflow;
      item.id = hit.target_id;
      insert_suggested_item(item);
      break;
    }
    case HitKind::StarterCard:
      launch_starter_card(hit.index);
      break;
    case HitKind::SessionPick:
      switch_to_session(hit.target_id);
      break;
    case HitKind::LibraryTab:
      library_tab_ = std::clamp(hit.index, 0, 6);
      library_sel_ = 0;
      library_confirm_delete_gid_.clear();
      break;
    case HitKind::LibraryRow:
      library_sel_ = std::max(0, hit.index);
      library_confirm_delete_gid_.clear();
      break;
    case HitKind::LibraryAction:
      switch (hit.index) {
        case 0: library_bind_selected(); break;
        case 1: library_new_cell_from_selected(); break;
        case 2: library_rename_selected(); break;
        case 3: library_jump_selected(); break;
        case 4: library_delete_selected(); break;
        default: break;
      }
      break;
  }
}

bool TuiApp::handle_mouse_event(const ftxui::Event& ev, std::function<void()> on_quit) {
  ftxui::Event ev_copy = ev;
  auto m = ev_copy.mouse();
  const ActiveModal am = active_modal();
  const bool modal_open = (am != ActiveModal::None);

  if (m.motion == Mouse::Released) {
    if (dragging_slider_) {
      dragging_slider_ = false;
      return true;
    }
    return false;
  }

  if (m.motion == Mouse::Moved) {
    if (dragging_slider_ && !modal_open) {
      scrub_slider_at_x(dragging_target_, dragging_box_, m.x);
      return true;
    }
    return false;
  }

  if (m.button == Mouse::WheelUp || m.button == Mouse::WheelDown) {
    if (modal_open) {
      const int step = (m.button == Mouse::WheelUp) ? -1 : +1;
      auto step_sel = [&](int& sel, int n) {
        if (n <= 0) {
          sel = 0;
          return;
        }
        sel = std::clamp(std::clamp(sel, 0, n - 1) + step, 0, n - 1);
      };
      switch (am) {
        case ActiveModal::Queue:
          step_sel(queue_sel_, static_cast<int>(jobs_.queue_snapshot().queued.size()));
          break;
        case ActiveModal::Sessions:
          step_sel(session_sel_, static_cast<int>(saved_sessions_.size()));
          break;
        case ActiveModal::ParamPicker:
          step_sel(param_picker_sel_, static_cast<int>(filtered_param_picker_entries().size()));
          break;
        case ActiveModal::FilePicker:
          step_sel(file_picker_sel_, static_cast<int>(filtered_file_picker_entries().size()));
          break;
        case ActiveModal::NodePicker:
          step_sel(node_picker_sel_, static_cast<int>(filtered_node_picker_indices().size()));
          break;
        case ActiveModal::Library:
          step_sel(library_sel_, static_cast<int>(filtered_library_records().size()));
          library_confirm_delete_gid_.clear();
          break;
        case ActiveModal::ModelParams:
          step_sel(model_params_sel_, static_cast<int>(model_params_rows_.size()));
          model_params_num_buf_.clear();
          break;
        case ActiveModal::QuitConfirm:
        case ActiveModal::TextInput:
        case ActiveModal::Help:
        case ActiveModal::None:
          break;
      }
      return true;
    }
    if (composer_focused_) {
      const std::string tail_anchor = active_branch_tail_id(session_);
      const auto suggs = session_.suggest_next(tail_anchor, composer_query_);
      const int n_all = static_cast<int>(suggs.size());
      if (n_all > 0) {
        const int step = (m.button == Mouse::WheelUp) ? -1 : +1;
        composer_sel_ = std::clamp(std::clamp(composer_sel_, 0, n_all - 1) + step, 0, n_all - 1);
      } else {
        composer_sel_ = 0;
      }
      return true;
    }
    const int dir = (m.button == Mouse::WheelUp) ? +1 : -1;
    if (const HitTarget* hit = find_hit_at(m.x, m.y, false)) {
      if (hit->kind == HitKind::ParamSlider) {
        CellChip chip;
        chip.kind = ChipKind::Slider;
        chip.param_name = hit->param_name;
        chip.is_nested_model_param = hit->is_nested_model_param;
        chip.nested_key = hit->nested_key;
        chip.is_int = hit->is_int;
        chip.min_val = hit->min_val;
        chip.max_val = hit->max_val;
        nudge_slider_chip(hit->target_id, chip, dir);
        return true;
      }
    }
    // Otherwise scroll cell stream smoothly
    manual_scroll_active_ = true;
    manual_scroll_rel_ = std::clamp(manual_scroll_rel_ + (m.button == Mouse::WheelUp ? -0.15f : 0.15f),
                                    0.0f, 1.0f);
    return true;
  }

  if (m.button == Mouse::Left && m.motion == Mouse::Pressed) {
    const HitTarget* hit = find_hit_at(m.x, m.y, modal_open);
    if (!hit) {
      if (composer_focused_ && !modal_open) {
        composer_focused_ = false;
        return true;
      }
      return false;
    }
    if (hit->kind == HitKind::ParamSlider && hit->box) {
      dragging_slider_ = true;
      dragging_target_ = *hit;
      dragging_box_ = *hit->box;
      dispatch_hit(*hit, on_quit);
      scrub_slider_at_x(dragging_target_, dragging_box_, m.x);
      return true;
    }
    dispatch_hit(*hit, on_quit);
    return true;
  }

  return false;
}

bool TuiApp::handle_event(const ftxui::Event& ev, std::function<void()> on_quit) {
  if (ev.is_mouse()) {
    return handle_mouse_event(ev, std::move(on_quit));
  }

  // 1. Unified modal isolation matching build_ui() / render_bottom_bar() precedence
  switch (active_modal()) {
    case ActiveModal::QuitConfirm: {
      if (ev == Event::Character('y') || ev == Event::Character('Y') || ev == Event::Return) {
        jobs_.cancel_all();
        save_session(nullptr);
        show_quit_confirm = false;
        clear_hit_state();
        if (on_quit) on_quit();
        return true;
      }
      if (ev == Event::Character('n') || ev == Event::Character('N') || ev == Event::Escape) {
        show_quit_confirm = false;
        clear_hit_state();
        toast("Quit cancelled — jobs still running");
        return true;
      }
      return true;
    }

    case ActiveModal::TextInput: {
      if (ev == Event::Escape) {
        show_text_input_ = false;
        text_input_buf_.clear();
        text_input_replace_on_type_ = false;
        clear_hit_state();
        return true;
      }
      if (ev == Event::Return) {
        commit_text_input();
        return true;
      }
      if (ev == Event::ArrowLeft || ev == Event::ArrowRight ||
          ev == Event::End || ev == Event::Home) {
        text_input_replace_on_type_ = false;
        return true;
      }
      if (ev == Event::Backspace) {
        text_input_replace_on_type_ = false;
        utf8_pop_back(text_input_buf_);
        return true;
      }
      if (ev == Event::CtrlU) {
        text_input_buf_.clear();
        text_input_replace_on_type_ = false;
        return true;
      }
      if (ev.is_character()) {
        const std::string& ch = ev.character();
        std::string probe;
        if (append_printable_utf8(probe, ch, 1)) {
          if (text_input_replace_on_type_) {
            text_input_buf_.clear();
            text_input_replace_on_type_ = false;
          }
          append_printable_utf8(text_input_buf_, ch, 48);
          return true;
        }
      }
      return true;
    }

    case ActiveModal::ModelParams: {
      const int n_rows = static_cast<int>(model_params_rows_.size());
      if (ev == Event::Escape) {
        show_model_params_ = false;
        model_params_num_buf_.clear();
        clear_hit_state();
        return true;
      }
      if ((ev == Event::ArrowUp || ev == Event::Character('k')) && n_rows > 0) {
        const int cur_sel = std::clamp(model_params_sel_, 0, n_rows - 1);
        model_params_sel_ = (cur_sel - 1 + n_rows) % n_rows;
        model_params_num_buf_.clear();
        return true;
      }
      if ((ev == Event::ArrowDown || ev == Event::Character('j') || ev == Event::Tab) && n_rows > 0) {
        const int cur_sel = std::clamp(model_params_sel_, 0, n_rows - 1);
        model_params_sel_ = (cur_sel + 1) % n_rows;
        model_params_num_buf_.clear();
        return true;
      }
      if (n_rows > 0) {
        const int idx = std::clamp(model_params_sel_, 0, n_rows - 1);
        auto& r = model_params_rows_[static_cast<size_t>(idx)];
        const double raw_span = r.hi - r.lo;
        const double span = (std::isfinite(raw_span) && raw_span > 0.0) ? std::max(1e-6, raw_span) : 1.0;
        const double step = span * 0.05;
        const double prec = (span <= 2.0) ? 1000.0 : (span <= 50.0 ? 100.0 : 10.0);
        const bool expect_exp_sign = !model_params_num_buf_.empty() &&
                                     (model_params_num_buf_.back() == 'e' ||
                                      model_params_num_buf_.back() == 'E');

        if (ev == Event::Character('+') && expect_exp_sign) {
          if (model_params_num_buf_.size() < 24u) {
            model_params_num_buf_ += '+';
          }
          return true;
        }
        if (ev == Event::ArrowLeft || ev == Event::Character('h')) {
          model_params_num_buf_.clear();
          const double nv = std::round((r.value - step) * prec) / prec;
          if (std::isfinite(nv)) commit_model_param_row(idx, nv);
          return true;
        }
        if (ev == Event::ArrowRight || ev == Event::Character('l') ||
            ev == Event::Character('+') || ev == Event::Character('=')) {
          model_params_num_buf_.clear();
          const double nv = std::round((r.value + step) * prec) / prec;
          if (std::isfinite(nv)) commit_model_param_row(idx, nv);
          return true;
        }
        if (ev == Event::Character('r')) {
          model_params_num_buf_.clear();
          if (commit_model_param_row(idx, r.default_val)) {
            toast("Reset " + r.name + " = " + format_compact_num(r.default_val, false));
          }
          return true;
        }
        if (ev == Event::Backspace) {
          if (!model_params_num_buf_.empty()) model_params_num_buf_.pop_back();
          return true;
        }
        if (ev == Event::Return) {
          if (!model_params_num_buf_.empty()) {
            bool ok = false;
            double parsed = 0.0;
            try {
              size_t pos = 0;
              parsed = std::stod(model_params_num_buf_, &pos);
              ok = (pos == model_params_num_buf_.size() && std::isfinite(parsed));
            } catch (...) {
              ok = false;
            }
            if (ok && commit_model_param_row(idx, parsed)) {
              toast(r.name + " = " + format_compact_num(parsed, false));
            } else {
              toast("Invalid number: " + model_params_num_buf_);
            }
            model_params_num_buf_.clear();
          } else {
            show_model_params_ = false;
            clear_hit_state();
          }
          return true;
        }
        if (ev.is_character()) {
          const std::string& ch = ev.character();
          if (ch.size() == 1u && model_params_num_buf_.size() < 24u) {
            const char c = ch[0];
            if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == 'e' || c == 'E' ||
                (c == '+' && expect_exp_sign)) {
              model_params_num_buf_ += c;
              return true;
            }
          }
        }
      }
      return true;
    }

    case ActiveModal::FilePicker: {
      const auto filtered = filtered_file_picker_entries();
      const int n_all = static_cast<int>(filtered.size());
      if (ev == Event::Escape) {
        show_file_picker_ = false;
        file_picker_query_.clear();
        clear_hit_state();
        return true;
      }
      if (ev == Event::ArrowUp && n_all > 0) {
        const int cur_sel = std::clamp(file_picker_sel_, 0, n_all - 1);
        file_picker_sel_ = (cur_sel - 1 + n_all) % n_all;
        return true;
      }
      if ((ev == Event::ArrowDown || ev == Event::Tab) && n_all > 0) {
        const int cur_sel = std::clamp(file_picker_sel_, 0, n_all - 1);
        file_picker_sel_ = (cur_sel + 1) % n_all;
        return true;
      }
      if (ev == Event::Backspace) {
        if (!file_picker_query_.empty()) {
          utf8_pop_back(file_picker_query_);
          file_picker_sel_ = 0;
        } else {
          fs::path cur = normalize_dir_path(fs::path(file_picker_dir_));
          if (cur.has_parent_path() && cur.parent_path() != cur) {
            file_picker_dir_ = normalize_dir_path(cur.parent_path()).string();
            refresh_file_picker_entries();
          }
        }
        return true;
      }
      if (ev == Event::Return) {
        if (!file_picker_query_.empty()) {
          const std::string q = trim_ws(file_picker_query_);
          const std::string expanded = expand_tilde(q);
          const bool is_explicit_path =
              q == "~" || q.rfind("~/", 0) == 0 || q.rfind("~\\", 0) == 0 ||
              (!q.empty() && q[0] == '/') || q.rfind("./", 0) == 0 ||
              q.rfind("../", 0) == 0 || q.find('/') != std::string::npos;
          std::error_code ec;
          const bool exists_in_picker_dir =
              !is_explicit_path && !expanded.empty() &&
              fs::exists(fs::path(file_picker_dir_) / expanded, ec) && !ec;
          if (is_explicit_path || exists_in_picker_dir) {
            submit_file_picker_path(q);
            return true;
          }
        }
        if (n_all > 0) {
          const int pick = std::clamp(file_picker_sel_, 0, n_all - 1);
          activate_file_picker_entry(filtered[static_cast<size_t>(pick)]);
        } else if (!file_picker_query_.empty()) {
          toast("Path not found: " + file_picker_query_);
        }
        return true;
      }
      if (ev.is_character()) {
        if (append_printable_utf8(file_picker_query_, ev.character(), 256)) {
          file_picker_sel_ = 0;
          return true;
        }
      }
      return true;
    }

    case ActiveModal::NodePicker: {
      const auto vis = filtered_node_picker_indices();
      const int n_vis = static_cast<int>(vis.size());
      if (ev == Event::Escape) {
        show_node_picker_ = false;
        node_picker_query_.clear();
        clear_hit_state();
        return true;
      }
      if (ev == Event::ArrowUp && n_vis > 0) {
        const int cur_sel = std::clamp(node_picker_sel_, 0, n_vis - 1);
        node_picker_sel_ = (cur_sel - 1 + n_vis) % n_vis;
        return true;
      }
      if ((ev == Event::ArrowDown || ev == Event::Tab) && n_vis > 0) {
        const int cur_sel = std::clamp(node_picker_sel_, 0, n_vis - 1);
        node_picker_sel_ = (cur_sel + 1) % n_vis;
        return true;
      }
      if (ev == Event::Character(' ')) {
        if (n_vis > 0) {
          const int idx = vis[static_cast<size_t>(std::clamp(node_picker_sel_, 0, n_vis - 1))];
          node_picker_regions_[static_cast<size_t>(idx)].selected =
              !node_picker_regions_[static_cast<size_t>(idx)].selected;
        }
        return true;
      }
      if (ev == Event::Return) {
        apply_node_picker_selection();
        return true;
      }
      if (ev == Event::Backspace) {
        utf8_pop_back(node_picker_query_);
        node_picker_sel_ = 0;
        return true;
      }
      // Ctrl shortcuts for fast keyboard presets without colliding with region label search
      if (ev == Event::CtrlA) { apply_node_picker_preset(7); return true; }  // Ctrl+A: +Shown
      if (ev == Event::CtrlN) { apply_node_picker_preset(1); return true; }  // Ctrl+N: None
      if (ev == Event::CtrlU) { apply_node_picker_preset(2); return true; }  // Ctrl+U: Free/Unassigned
      if (ev == Event::CtrlL) { apply_node_picker_preset(3); return true; }  // Ctrl+L: Left hemi
      if (ev == Event::CtrlR) { apply_node_picker_preset(4); return true; }  // Ctrl+R: Right hemi
      if (ev == Event::CtrlK) { apply_node_picker_preset(5); return true; }  // Ctrl+K: Cortical
      if (ev == Event::CtrlS) { apply_node_picker_preset(6); return true; }  // Ctrl+S: Subcortical
      if (ev.is_character()) {
        if (append_printable_utf8(node_picker_query_, ev.character(), 64)) {
          node_picker_sel_ = 0;
          return true;
        }
      }
      return true;
    }

    case ActiveModal::ParamPicker: {
      const auto filtered = filtered_param_picker_entries();
      const int n_all = static_cast<int>(filtered.size());
      if (ev == Event::Escape) {
        show_param_picker_ = false;
        param_picker_query_.clear();
        clear_hit_state();
        return true;
      }
      if (ev == Event::ArrowUp && n_all > 0) {
        const int cur_sel = std::clamp(param_picker_sel_, 0, n_all - 1);
        param_picker_sel_ = (cur_sel - 1 + n_all) % n_all;
        return true;
      }
      if ((ev == Event::ArrowDown || ev == Event::Tab) && n_all > 0) {
        const int cur_sel = std::clamp(param_picker_sel_, 0, n_all - 1);
        param_picker_sel_ = (cur_sel + 1) % n_all;
        return true;
      }
      if (ev == Event::Backspace) {
        utf8_pop_back(param_picker_query_);
        param_picker_sel_ = 0;
        return true;
      }
      if (ev == Event::Return) {
        if (n_all > 0) {
          const int pick = std::clamp(param_picker_sel_, 0, n_all - 1);
          apply_param_picker_selection(filtered[static_cast<size_t>(pick)]);
        } else {
          show_param_picker_ = false;
          param_picker_query_.clear();
          clear_hit_state();
        }
        return true;
      }
      if (ev.is_character()) {
        if (append_printable_utf8(param_picker_query_, ev.character(), 64)) {
          param_picker_sel_ = 0;
          return true;
        }
      }
      return true;
    }

    case ActiveModal::Library: {
      const auto recs = filtered_library_records();
      const int n_all = static_cast<int>(recs.size());
      if (ev == Event::Escape) {
        show_library_ = false;
        library_query_.clear();
        library_confirm_delete_gid_.clear();
        clear_hit_state();
        return true;
      }
      if (ev == Event::ArrowUp && n_all > 0) {
        const int cur_sel = std::clamp(library_sel_, 0, n_all - 1);
        library_sel_ = (cur_sel - 1 + n_all) % n_all;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::ArrowDown && n_all > 0) {
        const int cur_sel = std::clamp(library_sel_, 0, n_all - 1);
        library_sel_ = (cur_sel + 1) % n_all;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::Tab || ev == Event::ArrowRight) {
        library_tab_ = (library_tab_ + 1) % 7;
        library_sel_ = 0;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::TabReverse || ev == Event::ArrowLeft) {
        library_tab_ = (library_tab_ + 6) % 7;
        library_sel_ = 0;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::Backspace) {
        utf8_pop_back(library_query_);
        library_sel_ = 0;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::CtrlU) {
        library_query_.clear();
        library_sel_ = 0;
        library_confirm_delete_gid_.clear();
        return true;
      }
      if (ev == Event::CtrlB || ev == Event::Return) {
        library_bind_selected();
        return true;
      }
      if (ev == Event::CtrlN) {
        library_new_cell_from_selected();
        return true;
      }
      if (ev == Event::CtrlR) {
        library_rename_selected();
        return true;
      }
      if (ev == Event::CtrlG || ev == Event::AltJ) {
        library_jump_selected();
        return true;
      }
      if (ev == Event::CtrlX) {
        library_delete_selected();
        return true;
      }
      if (ev.is_character()) {
        if (append_printable_utf8(library_query_, ev.character(), 64)) {
          library_sel_ = 0;
          library_confirm_delete_gid_.clear();
          return true;
        }
      }
      return true;
    }

    case ActiveModal::Queue: {
      const auto q = jobs_.queue_snapshot();
      const int qn = static_cast<int>(q.queued.size());
      if (ev == Event::Character('Q') || ev == Event::F9 || ev == Event::Escape) {
        show_queue = false;
        clear_hit_state();
        return true;
      }
      if ((ev == Event::Character('j') || ev == Event::ArrowDown) && qn > 0) {
        const int cur_sel = std::clamp(queue_sel_, 0, qn - 1);
        queue_sel_ = std::min(qn - 1, cur_sel + 1);
        return true;
      }
      if ((ev == Event::Character('k') || ev == Event::ArrowUp) && qn > 0) {
        const int cur_sel = std::clamp(queue_sel_, 0, qn - 1);
        queue_sel_ = std::max(0, cur_sel - 1);
        return true;
      }
      if (ev == Event::Character('[') && qn > 1) {
        const int idx = std::clamp(queue_sel_, 0, qn - 1);
        if (jobs_.move_queued_job(q.queued[static_cast<size_t>(idx)].id, -1)) {
          queue_sel_ = std::max(0, idx - 1);
        }
        return true;
      }
      if (ev == Event::Character(']') && qn > 1) {
        const int idx = std::clamp(queue_sel_, 0, qn - 1);
        if (jobs_.move_queued_job(q.queued[static_cast<size_t>(idx)].id, +1)) {
          queue_sel_ = std::min(qn - 1, idx + 1);
        }
        return true;
      }
      if (ev == Event::Character('x')) {
        if (qn > 0) {
          const int idx = std::clamp(queue_sel_, 0, qn - 1);
          jobs_.cancel_queued_job(q.queued[static_cast<size_t>(idx)].id);
        } else if (q.has_active) {
          jobs_.request_cancel();
        }
        return true;
      }
      if (ev == Event::Character('C')) {
        jobs_.clear_queued();
        return true;
      }
      if (ev == Event::Character('X')) {
        jobs_.cancel_all();
        return true;
      }
      if (ev == Event::Character('H')) {
        jobs_.clear_history();
        return true;
      }
      return true;
    }

    case ActiveModal::Help: {
      if (ev == Event::Character('?') || ev == Event::Escape || ev == Event::Character('q')) {
        show_help = false;
        clear_hit_state();
      }
      return true;
    }

    case ActiveModal::Sessions: {
      const int sn = static_cast<int>(saved_sessions_.size());
      if (ev == Event::Escape || ev == Event::Character('S')) {
        show_sessions = false;
        clear_hit_state();
        return true;
      }
      if ((ev == Event::Character('j') || ev == Event::ArrowDown) && sn > 0) {
        const int cur_sel = std::clamp(session_sel_, 0, sn - 1);
        session_sel_ = std::min(sn - 1, cur_sel + 1);
        return true;
      }
      if ((ev == Event::Character('k') || ev == Event::ArrowUp) && sn > 0) {
        const int cur_sel = std::clamp(session_sel_, 0, sn - 1);
        session_sel_ = std::max(0, cur_sel - 1);
        return true;
      }
      if (ev == Event::Return && sn > 0) {
        const int idx = std::clamp(session_sel_, 0, sn - 1);
        switch_to_session(saved_sessions_[static_cast<size_t>(idx)].id);
        return true;
      }
      return true;
    }

    case ActiveModal::None:
      break;
  }

  // 2. Composer Insert Mode
  if (composer_focused_) {
    const std::string tail_anchor = active_branch_tail_id(session_);
    const auto suggs = session_.suggest_next(tail_anchor, composer_query_);
    const int n_all = static_cast<int>(suggs.size());
    if (ev == Event::Escape) {
      composer_focused_ = false;
      composer_query_.clear();
      composer_sel_ = 0;
      return true;
    }
    if (ev == Event::CtrlU) {
      composer_query_.clear();
      composer_sel_ = 0;
      return true;
    }
    if ((ev == Event::ArrowUp || ev == Event::TabReverse) && n_all > 0) {
      const int cur_sel = std::clamp(composer_sel_, 0, n_all - 1);
      composer_sel_ = (cur_sel - 1 + n_all) % n_all;
      return true;
    }
    if ((ev == Event::ArrowDown || ev == Event::Tab) && n_all > 0) {
      const int cur_sel = std::clamp(composer_sel_, 0, n_all - 1);
      composer_sel_ = (cur_sel + 1) % n_all;
      return true;
    }
    if (ev == Event::Backspace) {
      utf8_pop_back(composer_query_);
      composer_sel_ = 0;
      return true;
    }
    if (ev == Event::Return) {
      if (n_all > 0) {
        const int pick = std::clamp(composer_sel_, 0, n_all - 1);
        insert_suggested_item(suggs[static_cast<size_t>(pick)]);
      }
      composer_focused_ = false;
      composer_query_.clear();
      composer_sel_ = 0;
      return true;
    }
    if (ev.is_character()) {
      if (append_printable_utf8(composer_query_, ev.character(), 64)) {
        composer_sel_ = 0;
        return true;
      }
    }
    return true;
  }

  // 3. Normal Mode (Vim-like, ZERO Fn keys required)
  if (ev == Event::Character('q')) {
    if (jobs_.is_busy() || session_.running_or_queued_count() > 0u) {
      close_all_modals();
      show_quit_confirm = true;
      return true;
    }
    save_session(nullptr);
    if (on_quit) on_quit();
    return true;
  }
  if (ev == Event::Character('Q') || ev == Event::F9) {
    close_all_modals();
    show_queue = true;
    return true;
  }
  if (ev == Event::Character('?')) {
    close_all_modals();
    show_help = true;
    return true;
  }
  if (ev == Event::Character('S')) {
    refresh_project_state();
    close_all_modals();
    show_sessions = true;
    session_sel_ = 0;
    return true;
  }
  if (ev == Event::Character('P')) {
    open_library();
    return true;
  }
  if (ev == Event::Character('N')) {
    open_session_rename();
    return true;
  }
  if (ev == Event::Character('B')) {
    open_branch_rename();
    return true;
  }
  if (ev == Event::Character('T')) {
    cycle_theme();
    return true;
  }
  if (ev == Event::Character('[')) {
    left_sidebar_override = !effective_show_left(last_render_cols_);
    return true;
  }
  if (ev == Event::Character(']')) {
    right_sidebar_override = !effective_show_right(last_render_cols_);
    return true;
  }
  if (ev == Event::Character('A')) {
    cycle_auto_threshold();
    return true;
  }
  if (ev == Event::Character('!') || ev == Event::Character('W')) {
    toggle_always_rerun();
    return true;
  }
  if (ev == Event::Character('a') || ev == Event::Character('i') ||
      ev == Event::Character('/') || ev == Event::Character(':')) {
    composer_focused_ = true;
    composer_query_.clear();
    composer_sel_ = 0;
    return true;
  }
  if (ev == Event::Character('R')) {
    const size_t n = session_.run_stale_cells();
    refresh_project_state();
    toast(n > 0 ? ("Running " + std::to_string(n) + " stale cell(s)") : "All cells are clean");
    return true;
  }
  if (ev == Event::Character('f')) {
    fork_after_cell(focused_cell_id_);
    return true;
  }
  if (ev == Event::Character('b')) {
    cycle_active_branch();
    return true;
  }
  if (ev == Event::Character('j') || ev == Event::ArrowDown) {
    step_cell_focus(+1);
    return true;
  }
  if (ev == Event::Character('k') || ev == Event::ArrowUp) {
    step_cell_focus(-1);
    return true;
  }

  // Empty-state quick-start cards [1]..[6] (1-3 atomic bricks, 4-6 template workflows)
  if (session_.active_branch_cells().empty()) {
    if (ev == Event::Character('1')) { launch_starter_card(0); return true; }
    if (ev == Event::Character('2')) { launch_starter_card(1); return true; }
    if (ev == Event::Character('3')) { launch_starter_card(2); return true; }
    if (ev == Event::Character('4')) { launch_starter_card(3); return true; }
    if (ev == Event::Character('5')) { launch_starter_card(4); return true; }
    if (ev == Event::Character('6')) { launch_starter_card(5); return true; }
  }

  // Cell-focused operations
  ensure_valid_focus();
  const auto* focused = session_.find_cell(focused_cell_id_);
  if (focused) {
    const auto chips = chips_for_cell(*focused);
    const int n_chips = static_cast<int>(chips.size());

    if (ev == Event::Tab) {
      if (n_chips > 0) {
        focused_chip_idx_ = (focused_chip_idx_ + 1) % n_chips;
      }
      return true;
    }
    if (ev == Event::TabReverse) {
      if (n_chips > 0) {
        focused_chip_idx_ = (focused_chip_idx_ <= 0) ? (n_chips - 1) : (focused_chip_idx_ - 1);
      }
      return true;
    }

    const bool has_chip = (focused_chip_idx_ >= 0 && focused_chip_idx_ < n_chips);

    if (ev == Event::Character('h') || ev == Event::ArrowLeft || ev == Event::Character('-')) {
      if (has_chip) {
        activate_chip(focused_cell_id_, chips[static_cast<size_t>(focused_chip_idx_)], -1);
      } else if (auto* cm = session_.find_cell_mut(focused_cell_id_)) {
        if (!cm->scenes.empty()) {
          const int ns = static_cast<int>(cm->scenes.size());
          cm->active_scene_idx = (cm->active_scene_idx - 1 + ns) % ns;
        }
      }
      return true;
    }
    if (ev == Event::Character('l') || ev == Event::ArrowRight ||
        ev == Event::Character('+') || ev == Event::Character('=')) {
      if (has_chip) {
        activate_chip(focused_cell_id_, chips[static_cast<size_t>(focused_chip_idx_)], +1);
      } else if (auto* cm = session_.find_cell_mut(focused_cell_id_)) {
        if (!cm->scenes.empty()) {
          const int ns = static_cast<int>(cm->scenes.size());
          cm->active_scene_idx = (cm->active_scene_idx + 1) % ns;
        }
      }
      return true;
    }
    if (ev == Event::Character('<') || ev == Event::Character(',')) {
      if (auto* cm = session_.find_cell_mut(focused_cell_id_)) {
        if (!cm->scenes.empty()) {
          const int ns = static_cast<int>(cm->scenes.size());
          cm->active_scene_idx = (cm->active_scene_idx - 1 + ns) % ns;
        }
      }
      return true;
    }
    if (ev == Event::Character('>') || ev == Event::Character('.')) {
      if (auto* cm = session_.find_cell_mut(focused_cell_id_)) {
        if (!cm->scenes.empty()) {
          const int ns = static_cast<int>(cm->scenes.size());
          cm->active_scene_idx = (cm->active_scene_idx + 1) % ns;
        }
      }
      return true;
    }
    if (ev == Event::Character(' ')) {
      if (has_chip) {
        activate_chip(focused_cell_id_, chips[static_cast<size_t>(focused_chip_idx_)], +1);
      } else {
        session_.run_cell(focused_cell_id_, true, false);
        refresh_project_state();
      }
      return true;
    }
    if (ev == Event::Return) {
      if (has_chip && chips[static_cast<size_t>(focused_chip_idx_)].kind != ChipKind::Slider) {
        activate_chip(focused_cell_id_, chips[static_cast<size_t>(focused_chip_idx_)], +1);
      } else {
        session_.run_cell(focused_cell_id_, true, false);
        refresh_project_state();
        toast("Running " + focused_cell_id_);
      }
      return true;
    }
    if (ev == Event::Character('r')) {
      session_.run_cell(focused_cell_id_, true, false);
      refresh_project_state();
      toast("Running " + focused_cell_id_);
      return true;
    }
    if (ev == Event::Character('z')) {
      if (auto* cm = session_.find_cell_mut(focused_cell_id_)) {
        cm->collapsed = !cm->collapsed;
        save_session(nullptr);
      }
      return true;
    }
    if (ev == Event::Character('d') || ev == Event::Character('x')) {
      delete_focused_or_cell(focused_cell_id_);
      return true;
    }
  }

  if (ev == Event::Escape) {
    if (jobs_.is_busy()) {
      jobs_.request_cancel();
      toast("Cancellation requested for active job");
    } else if (focused_chip_idx_ >= 0) {
      focused_chip_idx_ = -1;
    }
    return true;
  }

  return false;
}

// ---------------------------------------------------------------------------
// Formatting Helpers
// ---------------------------------------------------------------------------

std::string TuiApp::format_binding_label(const std::string& target,
                                         const std::string& datatype_filter) const {
  if (target.empty()) return "auto";
  if (target.rfind("cell:", 0) == 0) {
    const std::string cid = target.substr(5);
    if (const auto* src = session_.find_cell(cid)) {
      if (src->payload.is_object() && src->payload.contains("label") &&
          src->payload["label"].is_string() && !src->payload["label"].get<std::string>().empty()) {
        return "#" + std::to_string(src->seq_num) + " " +
               trunc_str(src->payload["label"].get<std::string>(), 12);
      }
      std::string ty;
      if (!datatype_filter.empty()) {
        for (const auto& ot : src->output_types) {
          if (tvb::workbench::datatype_matches_filter(ot, datatype_filter)) {
            ty = short_badge(ot);
            break;
          }
        }
      }
      if (ty.empty()) {
        ty = src->output_types.empty() ? src->tool_id : short_badge(src->output_types.front());
      }
      return "#" + std::to_string(src->seq_num) + " " + trunc_str(ty, 8);
    }
    return cid;
  }
  if (target.rfind("gid:", 0) == 0) {
    const std::string g = target.substr(4);
    for (const auto& r : project_records_) {
      if (r.gid == g) {
        return trunc_str(r.title.empty() ? short_badge(r.type) : r.title, 14);
      }
    }
    return g.substr(0, std::min<size_t>(8, g.size()));
  }
  return trunc_str(target, 10);
}

std::string TuiApp::format_elapsed_short(double ms) const {
  char buf[32];
  if (ms >= 1000.0) {
    std::snprintf(buf, sizeof(buf), "%.1fs", ms / 1000.0);
  } else {
    std::snprintf(buf, sizeof(buf), "%.0fms", ms);
  }
  return buf;
}

// ---------------------------------------------------------------------------
// UI Rendering: Top Bar, Sidebars, Cell Stream, Composer, Modals
// ---------------------------------------------------------------------------

Element TuiApp::render_top_bar(const TuiPalette& pal, int cols) {
  const bool show_l = effective_show_left(cols);
  const bool show_r = effective_show_right(cols);
  const auto& pol = session_.policy();
  const size_t n_stale = session_.stale_count();

  std::string branch_name = session_.active_branch_id();
  for (const auto& b : session_.branches()) {
    if (b.id == session_.active_branch_id()) {
      branch_name = b.name;
      break;
    }
  }

  // Brand + clickable session hash + optional title (cols >= 120) + [✎] rename button
  Element brand = text(" TVB ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
  Element sess_pill = make_hit(
      text(" #" + session_.session_id() + " ") | color(fg_c(pal.secondary)),
      HitTarget{HitKind::OpenSessions, {}, {}, 0, 10, false});
  Element btn_rename_sess = make_hit(
      text("[\xE2\x9C\x8E]") | color(fg_c(pal.text_dim)),
      HitTarget{HitKind::RenameSession, {}, {}, 0, 10, false});

  // Left sidebar toggle [L]
  Element btn_l = make_hit(
      text("[L]") | (show_l ? (bold | color(fg_c(pal.accent))) : color(fg_c(pal.text_dim))),
      HitTarget{HitKind::ToggleLeftSidebar, {}, {}, 0, 10, false});

  // Branch switcher + Fork
  Element btn_branch = make_hit(
      text("[\xE2\x91\x82 " + trunc_str(branch_name, 10) + " \xE2\x96\xBE]") |
          color(fg_c(pal.secondary)),
      HitTarget{HitKind::CycleBranch, {}, {}, 0, 10, false});
  Element btn_fork = make_hit(
      text("[+Fork]") | color(fg_c(pal.text)),
      HitTarget{HitKind::ForkBranch, {}, {}, 0, 10, false});

  // Auto-rerun threshold pill
  std::string auto_lbl = pol.enabled
      ? ("[Auto <" + format_compact_num(pol.threshold_ms / 1000.0, false) + "s]")
      : "[Auto:OFF]";
  Element btn_auto = make_hit(
      text(auto_lbl) |
          (pol.enabled ? color(fg_c(pal.accent)) : color(fg_c(pal.text_dim))),
      HitTarget{HitKind::CycleAutoThreshold, {}, {}, 0, 10, false});

  // Always-rerun toggle pill (visually unmistakable)
  Element btn_always = make_hit(
      pol.always_rerun_all
          ? (text(" ALWAYS RERUN ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn)))
          : (text("[Always:OFF]") | color(fg_c(pal.text_dim))),
      HitTarget{HitKind::ToggleAlwaysRerun, {}, {}, 0, 10, false});

  Elements left_items = {brand, sess_pill};
  if (copilot_.is_running() && copilot_.client_recently_active(15.0)) {
    left_items.push_back(
        text(" COPILOT ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary)));
    left_items.push_back(text(" "));
  }
  if (cols >= 120 && !session_.title().empty()) {
    left_items.push_back(text(trunc_str(session_.title(), 16) + " ") | color(fg_c(pal.text)));
  }
  left_items.push_back(btn_rename_sess);
  left_items.push_back(text(" "));
  left_items.push_back(btn_l);
  left_items.push_back(text(" "));
  left_items.push_back(btn_branch);
  left_items.push_back(text(" "));
  left_items.push_back(btn_fork);
  left_items.push_back(text(" "));
  left_items.push_back(btn_auto);
  left_items.push_back(text(" "));
  left_items.push_back(btn_always);

  if (n_stale > 0u) {
    Element btn_stale = make_hit(
        text(" \xE2\x96\xB6 Run Stale (" + std::to_string(n_stale) + ") ") |
            bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn)),
        HitTarget{HitKind::RunStaleAll, {}, {}, 0, 10, false});
    left_items.push_back(text(" "));
    left_items.push_back(btn_stale);
  }

  // Right side: Queue status + [R]
  const size_t q_pending = std::max(jobs_.total_pending_count(), session_.running_or_queued_count());
  Element queue_pill;
  if (jobs_.is_busy() || q_pending > 0u) {
    const std::string qtxt = stepped_bar_str(jobs_.progress_01(), 8) + " [Q:" +
                             std::to_string(q_pending) + "]";
    queue_pill = make_hit(text(" " + qtxt + " ") | bold | color(fg_c(pal.secondary)),
                          HitTarget{HitKind::OpenQueue, {}, {}, 0, 10, false});
  } else {
    queue_pill = make_hit(text(" \xE2\x97\x8F IDLE ") | color(fg_c(pal.accent)),
                          HitTarget{HitKind::OpenQueue, {}, {}, 0, 10, false});
  }

  Element btn_r = make_hit(
      text("[R]") | (show_r ? (bold | color(fg_c(pal.accent))) : color(fg_c(pal.text_dim))),
      HitTarget{HitKind::ToggleRightSidebar, {}, {}, 0, 10, false});

  left_items.push_back(filler());
  left_items.push_back(queue_pill);
  left_items.push_back(text(" "));
  left_items.push_back(btn_r);

  return hbox(std::move(left_items)) | bgcolor(fg_c(pal.bg_panel));
}

Element TuiApp::render_left_sidebar(const TuiPalette& pal) {
  Elements top_rows;

  // 1. BRANCHES
  top_rows.push_back(text("BRANCHES") | bold | color(fg_c(pal.secondary)));
  for (const auto& b : session_.branches()) {
    const bool act = (b.id == session_.active_branch_id());
    std::string line = (act ? "\xE2\x96\xB8 \xE2\x91\x82 " : "  \xE2\x91\x82 ") +
                       trunc_str(b.name, 17);
    Element el = text(line);
    if (act) el = el | bold | color(fg_c(pal.accent));
    else el = el | color(fg_c(pal.text_dim));
    top_rows.push_back(make_hit(std::move(el), HitTarget{HitKind::SelectBranch, b.id, {}, 0, 10, false}));
  }

  top_rows.push_back(separator() | color(fg_c(pal.border)));

  // 2. SESSION OUTLINE
  const auto cells = session_.active_branch_cells();
  top_rows.push_back(text("SESSION OUTLINE (" + std::to_string(cells.size()) + ")") |
                     bold | color(fg_c(pal.secondary)));
  if (cells.empty()) {
    top_rows.push_back(text("  (empty stream)") | color(fg_c(pal.text_dim)));
  } else {
    for (const auto* c : cells) {
      const bool foc = (c->id == focused_cell_id_);
      std::string icon = "\xE2\x97\x8B";  // ○ Pending
      Rgb icol = pal.text_dim;
      switch (c->state) {
        case tvb::workbench::CellState::Clean:
          icon = "\xE2\x97\x8F";  // ●
          icol = pal.accent;
          break;
        case tvb::workbench::CellState::Stale:
          icon = "\xE2\x97\x8C";  // ◌
          icol = pal.warn;
          break;
        case tvb::workbench::CellState::Queued:
        case tvb::workbench::CellState::Running:
          icon = "\xE2\x96\xB6";  // ▶
          icol = pal.secondary;
          break;
        case tvb::workbench::CellState::Error:
          icon = "\xE2\x9C\x96";  // ✖
          icol = pal.danger;
          break;
        case tvb::workbench::CellState::Pending:
        default:
          break;
      }
      std::string lbl = "#" + std::to_string(c->seq_num) + " " + trunc_str(c->tool_id, 16);
      Element row = hbox({
          text(lbl) | flex_shrink,
          filler(),
          text(" " + icon) | color(fg_c(icol)),
      });
      if (foc) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else row = row | color(fg_c(pal.text));
      top_rows.push_back(make_hit(std::move(row), HitTarget{HitKind::SelectCell, c->id, {}, 0, 10, false}));
    }
  }

  top_rows.push_back(separator() | color(fg_c(pal.border)));

  // 3. PROJECT DATA (N) — clickable header & items open Project Library modal [P]
  top_rows.push_back(make_hit(
      hbox({
          text("PROJECT DATA (" + std::to_string(project_records_.size()) + ")") |
              bold | color(fg_c(pal.secondary)),
          filler(),
          text("[P]") | bold | color(fg_c(pal.accent)),
      }),
      HitTarget{HitKind::OpenLibrary, {}, {}, 0, 10, false}));
  if (project_records_.empty()) {
    top_rows.push_back(text("  (no datatypes)") | color(fg_c(pal.text_dim)));
  } else {
    const size_t max_show = std::min<size_t>(project_records_.size(), 10u);
    for (size_t i = 0; i < max_show; ++i) {
      const auto& r = project_records_[project_records_.size() - 1u - i];
      const std::string bdg = "[" + short_badge(r.type) + "] ";
      top_rows.push_back(make_hit(
          hbox({
              text(bdg) | color(fg_c(pal.secondary)),
              text(trunc_str(r.title, 15)) | color(fg_c(pal.text)),
          }),
          HitTarget{HitKind::OpenLibrary, r.gid, {}, static_cast<int>(i), 10, false}));
    }
  }

  // STICKY BOTTOM: WORK QUEUE + RESOURCE MONITOR (TELEMETRY)
  Elements bottom_sticky;
  const auto q = jobs_.queue_snapshot();
  bottom_sticky.push_back(hbox({
      text("WORK QUEUE") | bold | color(fg_c(pal.secondary)),
      filler(),
      make_hit(text("[Q]") | bold | color(fg_c(pal.accent)),
               HitTarget{HitKind::OpenQueue, {}, {}, 0, 10, false}),
  }));
  if (q.has_active) {
    bottom_sticky.push_back(text(trunc_str(q.active_title, 23)) | bold | color(fg_c(pal.accent)));
    bottom_sticky.push_back(
        text(stepped_bar_str(q.active_progress_01, 12) + " " +
             std::to_string(static_cast<int>(std::round(q.active_progress_01 * 100.0))) + "%") |
        color(fg_c(pal.text)));
  } else {
    bottom_sticky.push_back(text("Status: IDLE") | color(fg_c(pal.text_dim)));
  }
  bottom_sticky.push_back(text("Q:" + std::to_string(q.queued.size()) +
                               "  Done:" + std::to_string(q.session_completed_count) +
                               (q.total_eta_s >= 0.0
                                    ? (" ETA " + app::format_duration_short(q.total_eta_s))
                                    : "")) |
                          color(fg_c(pal.text_dim)));

  bottom_sticky.push_back(separator() | color(fg_c(pal.border)));

  const auto& s = resource_monitor_.snapshot();
  bottom_sticky.push_back(text("RESOURCE MONITOR") | bold | color(fg_c(pal.secondary)));
  char tbuf[64];
  std::snprintf(tbuf, sizeof(tbuf), "CPU %4.1f%% (%dc)", s.sys_cpu_pct, s.logical_cores);
  bottom_sticky.push_back(text(tbuf) | color(fg_c(pal.accent)));
  bottom_sticky.push_back(text("RAM " + core::format_bytes(s.proc_rss_bytes) +
                               " | " + core::format_bytes(s.total_tvb_disk_bytes)) |
                          color(fg_c(pal.text_dim)));

  const auto& cpu_h = resource_monitor_.sys_cpu_history();
  auto spark = canvas(44, 10, [cpu_h, pal](Canvas& c) {
    if (cpu_h.size() < 2u) return;
    const size_t n = cpu_h.size();
    for (size_t i = 1; i < n; ++i) {
      const int x0 = static_cast<int>(((i - 1) * 43) / (n - 1));
      const int x1 = static_cast<int>((i * 43) / (n - 1));
      const int y0 = 9 - static_cast<int>(std::clamp(cpu_h[i - 1] / 100.0f, 0.0f, 1.0f) * 8.0f);
      const int y1 = 9 - static_cast<int>(std::clamp(cpu_h[i] / 100.0f, 0.0f, 1.0f) * 8.0f);
      c.DrawPointLine(x0, y0, x1, y1, fg_c(pal.accent));
    }
  });
  bottom_sticky.push_back(std::move(spark));

  return vbox({
             vbox(std::move(top_rows)) | vscroll_indicator | yframe | flex,
             separator() | color(fg_c(pal.border)),
             vbox(std::move(bottom_sticky)),
         }) |
         borderStyled(LIGHT, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)) |
         size(WIDTH, EQUAL, 26);
}

Element TuiApp::render_viz_brain_cell(const tvb::workbench::SessionCell& cell,
                                      const TuiPalette& pal, int plot_rows) const {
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
  const std::string scalar_map_gid = get_str("scalar_map_gid");
  const std::string overlay_mode =
      cell.params.is_object() ? cell.params.value("overlay_mode", std::string("Auto")) : "Auto";
  const int scalar_row =
      cell.params.is_object() ? std::max(0, cell.params.value("scalar_row", 0)) : 0;

  auto load_cached = [&](auto& cache_map, const std::string& gid, auto loader) -> const auto* {
    if (gid.empty() || !dao_) return static_cast<decltype(&(*cache_map.begin()->second))>(nullptr);
    if (cache_map.size() > 8u) cache_map.clear();
    auto it = cache_map.find(gid);
    if (it == cache_map.end()) {
      it = cache_map.emplace(gid, loader(gid)).first;
    }
    return it->second.has_value() ? &(*it->second) : nullptr;
  };

  SoftBrainScene sc;
  sc.conn = load_cached(brain_cache_.conn, conn_gid, [&](const std::string& g) { return dao_->load_connectivity(g); });
  sc.surf = load_cached(brain_cache_.surf, surf_gid, [&](const std::string& g) { return dao_->load_surface(g); });
  sc.rm = load_cached(brain_cache_.rm, rm_gid, [&](const std::string& g) { return dao_->load_region_mapping(g); });
  sc.sensors = load_cached(brain_cache_.sensors, sensors_gid, [&](const std::string& g) { return dao_->load_sensors(g); });
  sc.tracts = load_cached(brain_cache_.tracts, tracts_gid, [&](const std::string& g) { return dao_->load_tracts(g); });
  if (overlay_mode != "Parcellation" && overlay_mode != "ScalarMap") {
    sc.ts = load_cached(brain_cache_.ts, ts_gid, [&](const std::string& g) { return dao_->load_timeseries(g); });
  }
  if (overlay_mode != "Parcellation" && dao_ && !scalar_map_gid.empty() &&
      (overlay_mode == "ScalarMap" || overlay_mode == "Auto")) {
    const std::string rkey = scalar_map_gid + ":" + std::to_string(scalar_row);
    auto rit = brain_cache_.scalar_rows.find(rkey);
    if (rit == brain_cache_.scalar_rows.end()) {
      if (const auto* sm = load_cached(brain_cache_.scalar, scalar_map_gid,
                                       [&](const std::string& g) { return dao_->load_matrix_analysis(g); });
          sm && !sm->array_data.empty()) {
        int rows = 1, cols = static_cast<int>(sm->array_data.size());
        if (sm->shape.size() >= 2 && sm->shape[0] > 0 && sm->shape[1] > 0) {
          rows = static_cast<int>(sm->shape[0]);
          cols = static_cast<int>(sm->shape[1]);
        }
        const int rr = std::clamp(scalar_row, 0, rows - 1);
        std::vector<float> vals(static_cast<size_t>(cols), 0.0f);
        for (int c = 0; c < cols; ++c) {
          const size_t si = static_cast<size_t>(rr * cols + c);
          vals[static_cast<size_t>(c)] = (si < sm->array_data.size()) ? static_cast<float>(sm->array_data[si]) : 0.0f;
        }
        const std::string lbl = (static_cast<size_t>(rr) < sm->labels.size() && !sm->labels[static_cast<size_t>(rr)].empty())
                                    ? sm->labels[static_cast<size_t>(rr)]
                                    : sm->analysis_kind;
        if (brain_cache_.scalar_rows.size() > 16u) brain_cache_.scalar_rows.clear();
        rit = brain_cache_.scalar_rows.emplace(rkey, std::make_pair(std::move(vals), lbl)).first;
      }
    }
    if (rit != brain_cache_.scalar_rows.end() && !rit->second.first.empty()) {
      sc.scalar_overlay = &rit->second.first;
      sc.scalar_label = rit->second.second;
    }
  }

  if (!sc.conn && !sc.surf && !sc.sensors && !sc.tracts) {
    return make_plot_placeholder_element(
        "3D BRAIN VIEWPORT",
        "No brain assets bound yet — add data.create_synthetic_kit and run this cell.",
        pal, 28, std::max(8, plot_rows - 2));
  }

  SoftBrainCamera cam;
  const std::string mode = cell.params.is_object() ? cell.params.value("mode", std::string("surface")) : "surface";
  if (mode == "connectome") cam.mode = 1;
  else if (mode == "sensors") cam.mode = 2;
  else if (mode == "tracts") cam.mode = 3;
  else cam.mode = 0;

  cam.yaw_deg = static_cast<float>(cell.params.is_object() ? cell.params.value("yaw_deg", -40.0) : -40.0);
  cam.pitch_deg = static_cast<float>(cell.params.is_object() ? cell.params.value("pitch_deg", 22.0) : 22.0);
  cam.split_hemispheres = cell.params.is_object() ? cell.params.value("split_hemispheres", false) : false;

  return make_brain_2d_projection_element(sc, cam, pal, 28, plot_rows) |
         size(HEIGHT, EQUAL, plot_rows);
}

Element TuiApp::render_cell_card(const tvb::workbench::SessionCell& cell,
                                 bool is_focused, const TuiPalette& pal,
                                 int avail_rows) {
  // 1. Header Row
  std::string status_txt;
  Rgb status_col = pal.text_dim;
  switch (cell.state) {
    case tvb::workbench::CellState::Clean:
      status_txt = "\xE2\x97\x8F CLEAN " + format_elapsed_short(cell.last_elapsed_ms);
      status_col = pal.accent;
      break;
    case tvb::workbench::CellState::Stale:
      status_txt = "\xE2\x97\x8C STALE";
      status_col = pal.warn;
      break;
    case tvb::workbench::CellState::Queued:
      status_txt = "\xE2\x97\xB7 QUEUED";
      status_col = pal.secondary;
      break;
    case tvb::workbench::CellState::Running:
      status_txt = "\xE2\x96\xB6 RUN";
      status_col = pal.secondary;
      break;
    case tvb::workbench::CellState::Error:
      status_txt = "\xE2\x9C\x96 ERR";
      status_col = pal.danger;
      break;
    case tvb::workbench::CellState::Pending:
    default:
      status_txt = "\xE2\x97\x8B PENDING";
      status_col = pal.text_dim;
      break;
  }

  Element btn_run = make_hit(
      text("[\xE2\x96\xB6Run]") | color(fg_c(pal.accent)),
      HitTarget{HitKind::RunCell, cell.id, {}, 0, 10, true});
  Element btn_fork = make_hit(
      text("[\xE2\x91\x82" "Fork]") | color(fg_c(pal.secondary)),
      HitTarget{HitKind::ForkAfterCell, cell.id, {}, 0, 10, true});
  Element btn_fold = make_hit(
      text(cell.collapsed ? "[\xE2\x96\xB8]" : "[\xE2\x96\xBE]") | color(fg_c(pal.text_dim)),
      HitTarget{HitKind::ToggleCollapseCell, cell.id, {}, 0, 10, true});
  Element btn_del = make_hit(
      text("[\xC3\x97]") | color(fg_c(pal.danger)),
      HitTarget{HitKind::DeleteCell, cell.id, {}, 0, 10, true});

  Element header = hbox({
      text("#" + std::to_string(cell.seq_num) + " " + cell.tool_id) |
          bold | color(fg_c(is_focused ? pal.accent : pal.text)),
      text("  " + status_txt) | bold | color(fg_c(status_col)),
      filler(),
      btn_run, text(" "), btn_fork, text(" "), btn_fold, text(" "), btn_del,
  });

  Elements card_rows;
  card_rows.push_back(std::move(header));

  // 2. Smart Parameter & Input Binding Chips (wrapped 3 per row onto 1-3 lines)
  const auto chips = chips_for_cell(cell);
  if (!chips.empty()) {
    Elements row1, row2, row3;
    for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
      const auto& ch = chips[static_cast<size_t>(i)];
      const bool chip_foc = is_focused && (i == focused_chip_idx_);
      Element chip_el;

      if (ch.kind == ChipKind::Binding) {
        std::string bound;
        auto it = cell.input_bindings.find(ch.param_name);
        if (it != cell.input_bindings.end()) bound = it->second;
        const std::string lbl = "[" + ch.display_name + "\xE2\x86\x90" +
                                format_binding_label(bound, ch.datatype_filter) + "]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | color(fg_c(bound.empty() ? pal.text_dim : pal.secondary));
        HitTarget ht{HitKind::ParamBinding, cell.id, ch.param_name, i, 10, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::ParamPicker) {
        const std::string resolved = resolve_display_param_key(cell, ch.param_name);
        const std::string lbl = "[" + ch.display_name + ": " + trunc_str(resolved, 16) +
                                " \xE2\x8C\x95]";  // ⌕ search icon
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | bold | color(fg_c(resolved == "none" ? pal.text_dim : pal.warn));
        HitTarget ht{HitKind::ParamPicker, cell.id, ch.param_name, i, 11, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::FilePicker) {
        const std::string cur_p =
            (cell.params.is_object() && cell.params.contains("path") && cell.params["path"].is_string())
                ? cell.params["path"].get<std::string>()
                : "";
        const std::string fname = cur_p.empty() ? "browse .npz/.zip/.h5..." : fs::path(cur_p).filename().string();
        const std::string lbl = "[file: " + trunc_str(fname, 28) + " \xE2\x8C\x95]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | bold | color(fg_c(cur_p.empty() ? pal.warn : pal.accent));
        HitTarget ht{HitKind::FilePicker, cell.id, ch.param_name, i, 11, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::NodePicker) {
        const std::string nsum = resolve_display_node_summary(cell);
        const std::string lbl = "[nodes: " + nsum + " \xE2\x8C\x95]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | bold | color(fg_c(pal.warn));
        HitTarget ht{HitKind::NodePicker, cell.id, ch.param_name, i, 11, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::TextInput) {
        std::string cur_s;
        if (cell.params.is_object() && cell.params.contains(ch.param_name) &&
            cell.params[ch.param_name].is_string()) {
          cur_s = cell.params[ch.param_name].get<std::string>();
        }
        if (cur_s.empty() && cell.payload.is_object() && cell.payload.contains(ch.param_name) &&
            cell.payload[ch.param_name].is_string()) {
          cur_s = cell.payload[ch.param_name].get<std::string>();
        }
        const std::string shown = cur_s.empty() ? "auto" : trunc_str(cur_s, 14);
        const std::string lbl = "[" + ch.display_name + ": " + shown + " \xE2\x9C\x8E]";  // ✎
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | color(fg_c(cur_s.empty() ? pal.text_dim : pal.accent));
        HitTarget ht{HitKind::TextInput, cell.id, ch.param_name, i, 11, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::ModelParams) {
        const std::string mname = resolve_active_model_name(cell);
        const auto* cat = find_model_catalog_entry(mname);
        const size_t np = cat ? cat->params.size() : 0u;
        const std::string lbl = "[params: " + std::to_string(np) + "p \xE2\x8C\x95]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | bold | color(fg_c(pal.secondary));
        HitTarget ht{HitKind::ModelParams, cell.id, ch.param_name, i, 11, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::Slider) {
        const double val = read_slider_value(cell, ch);
        const std::string lbl = "[" + ch.display_name + ": " +
                                build_slider_track(val, ch.min_val, ch.max_val) + " " +
                                format_compact_num(val, ch.is_int) + "]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | color(fg_c(pal.text));
        HitTarget ht;
        ht.kind = HitKind::ParamSlider;
        ht.target_id = cell.id;
        ht.param_name = ch.param_name;
        ht.index = i;
        ht.priority = 12;
        ht.in_stream = true;
        ht.is_nested_model_param = ch.is_nested_model_param;
        ht.nested_key = ch.nested_key;
        ht.is_int = ch.is_int;
        ht.min_val = ch.min_val;
        ht.max_val = ch.max_val;
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else if (ch.kind == ChipKind::Enum) {
        std::string cur =
            (cell.params.is_object() && cell.params.contains(ch.param_name) &&
             cell.params[ch.param_name].is_string())
                ? cell.params[ch.param_name].get<std::string>()
                : (ch.enum_choices.empty() ? "" : ch.enum_choices.front());
        if (ch.param_name == "model" &&
            (cell.tool_id == "model.configure" || cell.tool_id.rfind("dyn.", 0) == 0)) {
          const std::string active_m = resolve_active_model_name(cell);
          if (!active_m.empty()) cur = active_m;
        }
        const std::string lbl = "[" + ch.display_name + ": " +
                                (cur.empty() ? "all" : cur) + " \xE2\x96\xBE]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | color(fg_c(pal.secondary));
        HitTarget ht{HitKind::ParamEnum, cell.id, ch.param_name, i, 10, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      } else {
        const bool cur = (cell.params.is_object() && cell.params.contains(ch.param_name) &&
                          cell.params[ch.param_name].is_boolean())
                             ? cell.params[ch.param_name].get<bool>()
                             : false;
        const std::string lbl = "[" + ch.display_name + ": " + (cur ? "ON" : "OFF") + "]";
        chip_el = text(lbl);
        if (chip_foc) chip_el = chip_el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else chip_el = chip_el | color(fg_c(cur ? pal.accent : pal.text_dim));
        HitTarget ht{HitKind::ParamBool, cell.id, ch.param_name, i, 10, true};
        chip_el = make_hit(std::move(chip_el), std::move(ht));
      }

      if (i < 3) {
        if (!row1.empty()) row1.push_back(text(" "));
        row1.push_back(std::move(chip_el));
      } else if (i < 6) {
        if (!row2.empty()) row2.push_back(text(" "));
        row2.push_back(std::move(chip_el));
      } else {
        if (!row3.empty()) row3.push_back(text(" "));
        row3.push_back(std::move(chip_el));
      }
    }
    if (!row1.empty()) card_rows.push_back(hbox(std::move(row1)));
    if (!row2.empty()) card_rows.push_back(hbox(std::move(row2)));
    if (!row3.empty()) card_rows.push_back(hbox(std::move(row3)));
  }

  // 3. Output Visualization (hidden when collapsed)
  if (!cell.collapsed) {
    if (cell.state == tvb::workbench::CellState::Error && !cell.error.empty()) {
      card_rows.push_back(text(" \xE2\x9C\x96 ERROR: " + cell.error) |
                          bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.danger)));
    }

    const int plot_rows = is_focused ? std::clamp(avail_rows - 12, 10, 16)
                                     : std::clamp(avail_rows - 16, 8, 10);

    if (cell.tool_id == "viz.brain") {
      card_rows.push_back(render_viz_brain_cell(cell, pal, plot_rows));
    } else if (!cell.scenes.empty()) {
      const int idx = std::clamp(cell.active_scene_idx, 0, static_cast<int>(cell.scenes.size()) - 1);
      const auto& sc = cell.scenes[static_cast<size_t>(idx)];
      if (!sc.badges.empty()) {
        Elements bgs;
        for (size_t bi = 0; bi < sc.badges.size(); ++bi) {
          if (bi > 0) bgs.push_back(text("  ") | color(fg_c(pal.text_dim)));
          const uint32_t rgba = sc.badges[bi].color_rgba;
          const Rgb bcol = (rgba != 0u)
                               ? Rgb{static_cast<uint8_t>((rgba >> 24) & 0xFFu),
                                     static_cast<uint8_t>((rgba >> 16) & 0xFFu),
                                     static_cast<uint8_t>((rgba >> 8) & 0xFFu)}
                               : pal.accent;
          bgs.push_back(text("[" + sc.badges[bi].label + ": " + sc.badges[bi].value + "]") |
                        color(fg_c(bcol)));
        }
        card_rows.push_back(hbox(std::move(bgs)));
      }
      card_rows.push_back(
          make_plot2d_scene_element(sc, pal, 28, plot_rows) | size(HEIGHT, EQUAL, plot_rows));

      if (cell.scenes.size() > 1u) {
        Element btn_prev = make_hit(
            text("[\xE2\x97\x80]") | color(fg_c(pal.secondary)),
            HitTarget{HitKind::PrevScene, cell.id, {}, 0, 10, true});
        Element btn_next = make_hit(
            text("[\xE2\x96\xB6]") | color(fg_c(pal.secondary)),
            HitTarget{HitKind::NextScene, cell.id, {}, 0, 10, true});
        const std::string tab_txt = !sc.tab_label.empty() ? sc.tab_label : sc.title;
        card_rows.push_back(hbox({
            btn_prev,
            text(" " + std::to_string(idx + 1) + "/" + std::to_string(cell.scenes.size()) +
                 "  " + tab_txt + " ") | color(fg_c(pal.text_dim)),
            btn_next,
        }));
      }

      if (!sc.markers.empty()) {
        size_t shown = 0u;
        for (const auto& mk : sc.markers) {
          if (mk.label.empty() && mk.detail.empty()) continue;
          std::string mline = " \xE2\x97\x86 " + (mk.label.empty() ? mk.detail : mk.label);
          if (!mk.label.empty() && !mk.detail.empty()) mline += ": " + mk.detail;
          card_rows.push_back(text(mline) | color(fg_c(pal.secondary)));
          if (++shown >= 3u) break;
        }
      }
    } else {
      const std::string msg = !cell.summary.empty()
          ? cell.summary
          : "Pending — press [r] or click [▶Run] to execute.";
      card_rows.push_back(text(" " + msg) | color(fg_c(cell.summary.empty() ? pal.text_dim : pal.text)));

      if (!cell.output_types.empty()) {
        Elements badges;
        badges.push_back(text(" Outputs: ") | color(fg_c(pal.text_dim)));
        const size_t nb = std::min<size_t>(cell.output_types.size(), 6u);
        for (size_t bi = 0; bi < nb; ++bi) {
          badges.push_back(text("[" + short_badge(cell.output_types[bi]) + "] ") |
                           bold | color(fg_c(pal.accent)));
        }
        card_rows.push_back(hbox(std::move(badges)));
      }
    }

    // Live Accumulated Mosaic Pipeline Banner (shows full chained state + coverage/coupling hints)
    if (cell.payload.is_object() && cell.payload.contains("mosaic_summary") &&
        cell.payload["mosaic_summary"].is_object()) {
      const auto& ms = cell.payload["mosaic_summary"];
      const size_t n_sub = ms.value("n_subnets", size_t(0));
      const size_t n_proj = ms.value("n_projections", size_t(0));
      const int64_t cov = ms.value("covered_nodes", int64_t(0));
      const int64_t tot = ms.value("n_regions", cov);
      const int64_t unass = ms.value("unassigned_nodes", int64_t(0));
      const bool ovlp = ms.value("has_overlap", false);

      std::string pipe = " Mosaic: ";
      if (ms.contains("subnets") && ms["subnets"].is_array()) {
        for (size_t si = 0; si < ms["subnets"].size(); ++si) {
          const auto& sn = ms["subnets"][si];
          if (si > 0) pipe += " + ";
          pipe += "s" + std::to_string(si) + ":" + sn.value("name", std::string()) +
                  "(" + std::to_string(sn.value("n_nodes", 0)) + "n)";
        }
      }
      pipe += " \xC2\xB7 " + std::to_string(n_proj) + " proj";
      if (n_proj != 1u) pipe += "s";
      if (ms.contains("inter_projections") && ms["inter_projections"].is_array() && !ms["inter_projections"].empty()) {
        pipe += " (";
        for (size_t pi = 0; pi < ms["inter_projections"].size() && pi < 4u; ++pi) {
          const auto& ip = ms["inter_projections"][pi];
          if (pi > 0) pipe += ",";
          pipe += std::to_string(ip.value("src_subnet", 0)) + "\xE2\x86\x92" +
                  std::to_string(ip.value("tgt_subnet", 0));
        }
        if (ms["inter_projections"].size() > 4u) pipe += ",\xE2\x80\xA6";
        pipe += ")";
      }
      pipe += " \xC2\xB7 " + std::to_string(cov) + "/" + std::to_string(tot) + " nodes";
      card_rows.push_back(text(pipe) | color(fg_c(pal.secondary)));

      if (ovlp) {
        card_rows.push_back(text(" \xE2\x9A\xA0 Overlapping nodes across subnets — click [nodes \xE2\x8C\x95] -> [Free]") |
                            bold | color(fg_c(pal.warn)));
      } else if (unass > 0) {
        card_rows.push_back(text(" \xE2\x9A\xA0 " + std::to_string(unass) + "/" + std::to_string(tot) +
                                 " nodes unassigned — add [+mosaic.add_subnetwork] (auto-claims free nodes)") |
                            bold | color(fg_c(pal.warn)));
      } else if (n_sub >= 2u && n_proj == 0u && cell.tool_id != "sim.run_mosaic") {
        card_rows.push_back(text(" \xE2\x84\xB9 " + std::to_string(n_sub) +
                                 " subnets uncoupled — add [+mosaic.add_projection] to connect them") |
                            color(fg_c(pal.text_dim)));
      }
    }
  }

  Element card = vbox(std::move(card_rows)) |
                 borderStyled(is_focused ? ROUNDED : LIGHT,
                              fg_c(is_focused ? pal.accent : pal.border)) |
                 bgcolor(fg_c(is_focused ? pal.bg_panel : pal.bg_dark));

  if (is_focused && !manual_scroll_active_) {
    card = std::move(card) | focus;
  }
  return make_hit(std::move(card), HitTarget{HitKind::SelectCell, cell.id, {}, 0, 1, true});
}

Element TuiApp::render_empty_welcome(const TuiPalette& pal) {
  const int right_w = effective_show_right(last_render_cols_)
                          ? std::clamp((last_render_cols_ * 31) / 100, 38, 54)
                          : 0;
  const int left_w = effective_show_left(last_render_cols_) ? 26 : 0;
  const int center_w = last_render_cols_ - left_w - right_w;
  const bool horizontal_cards = (center_w >= 86);

  auto make_starter = [&](int idx, const std::string& num, const std::string& title,
                          const std::string& desc, Rgb title_col) {
    Element box_el;
    if (horizontal_cards) {
      box_el = vbox({
                   text(num + " " + title) | bold | color(fg_c(title_col)),
                   paragraph(desc) | color(fg_c(pal.text_dim)),
               }) |
               borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)) | flex;
    } else {
      box_el = hbox({
                   text(" " + num + " " + title) | bold | color(fg_c(title_col)),
                   text("  \xE2\x80\x94  " + desc) | color(fg_c(pal.text_dim)) | flex_shrink,
                   filler(),
               }) |
               borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel));
    }
    return make_hit(std::move(box_el), HitTarget{HitKind::StarterCard, {}, {}, idx, 10, false});
  };

  Element zone1_el;
  Element zone2_el;
  if (horizontal_cards) {
    zone1_el = hbox({
        make_starter(0, "[1]", "Load TVB 76",
                     "Default 76-region human connectome (tvb-data, cached)", pal.accent),
        text(" "),
        make_starter(1, "[2]", "Import Local File",
                     "Browse or type path to .npz / .zip / .h5 / .csv / .nii", pal.accent),
        text(" "),
        make_starter(2, "[3]", "New Connectome",
                     "Offline synthetic 16-region connectome -> add subnetworks", pal.accent),
    });
    zone2_el = hbox({
        make_starter(3, "[4]", "Corticothalamic Sweep",
                     "8-cell granular Mosaic (MPR+G2D) -> 1D bif -> ParamSpace -> Sweep", pal.warn),
        text(" "),
        make_starter(4, "[5]", "MPR Bifurcation Map",
                     "Phase portrait + 1D S-curve + 2D Fold/Cusp (PRX 2015)", pal.warn),
        text(" "),
        make_starter(5, "[6]", "Synthetic Brain Kit",
                     "16-region brain kit + live 2D Braille brain projection", pal.warn),
    });
  } else {
    zone1_el = vbox({
        make_starter(0, "[1]", "Load TVB 76",
                     "Default 76-region human connectome (cached locally)", pal.accent),
        make_starter(1, "[2]", "Import Local File",
                     "Browse .npz / .zip / .h5 / .csv / .npy files", pal.accent),
        make_starter(2, "[3]", "New Connectome",
                     "Offline synthetic connectome -> add subnetworks", pal.accent),
    });
    zone2_el = vbox({
        make_starter(3, "[4]", "Corticothalamic Sweep",
                     "MPR+G2D Mosaic -> Bifurcation -> Sweep", pal.warn),
        make_starter(4, "[5]", "MPR Bifurcation Map",
                     "Phase portrait + 1D S-curve + 2D Fold/Cusp", pal.warn),
        make_starter(5, "[6]", "Synthetic Brain Kit",
                     "16-region brain kit + live 2D Braille projection", pal.warn),
    });
  }

  const std::string intro =
      "Build interactive neuroscience pipelines cell-by-cell from atomic bricks "
      "(connectome -> subnetworks -> projections -> bifurcations -> param.space -> sweep/SBI). "
      "Fast cells (<1s) re-run live as you scrub chips; press [a] or [/] to search " +
      std::to_string(workbench_.list_tools().size()) + " tools & " +
      std::to_string(workbench_.list_workflows().size()) + " workflows.";

  return vbox({
      filler(),
      vbox({
          text(" THE VIRTUAL BRAIN — REACTIVE SESSION WORKBENCH ") | bold |
              color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent)) | hcenter,
          text(""),
          paragraph(intro) | color(fg_c(pal.text)) | hcenter,
          text(""),
          text("START FROM SCRATCH — ATOMIC BRICKS (click or press 1 / 2 / 3):") | bold |
              color(fg_c(pal.accent)) | hcenter,
          std::move(zone1_el),
          text(""),
          text("OR EXPAND A TEMPLATE WORKFLOW (click or press 4 / 5 / 6):") | bold |
              color(fg_c(pal.secondary)) | hcenter,
          std::move(zone2_el),
      }) | borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_dark)),
      filler(),
  }) | flex;
}

Element TuiApp::render_composer_dock(const TuiPalette& pal) {
  Elements dock;
  const std::string tail_anchor = active_branch_tail_id(session_);

  if (composer_focused_) {
    const auto suggs = session_.suggest_next(tail_anchor, composer_query_);
    const int n_all = static_cast<int>(suggs.size());
    composer_sel_ = (n_all > 0) ? std::clamp(composer_sel_, 0, n_all - 1) : 0;

    constexpr int kMaxVis = 8;
    int start = 0;
    if (composer_sel_ >= kMaxVis) start = composer_sel_ - kMaxVis + 1;
    const int end = std::min(n_all, start + kMaxVis);

    Elements drop_rows;
    if (n_all == 0) {
      drop_rows.push_back(text("  (no matching tools or workflows)") | color(fg_c(pal.text_dim)));
    } else {
      for (int i = start; i < end; ++i) {
        const auto& s = suggs[static_cast<size_t>(i)];
        const bool sel = (i == composer_sel_);
        const std::string tag = category_stage_badge(s.category, s.is_workflow);
        const Rgb tag_col = s.is_workflow
                                ? pal.warn
                                : (s.category == "mosaic" || s.category == "space" ? pal.accent
                                                                                   : pal.secondary);
        Elements parts = {
            text(tag + " ") | bold | color(fg_c(sel ? pal.bg_dark : tag_col)),
            text(s.id) | bold,
            text(" — " + trunc_str(s.title, 24)) | color(fg_c(sel ? pal.bg_dark : pal.text_dim)) | flex_shrink,
            filler(),
        };
        if (s.type_compatible && !s.matched_input_hint.empty()) {
          parts.push_back(text(" \xE2\x9C\x93 " + trunc_str(s.matched_input_hint, 22)) |
                          color(fg_c(sel ? pal.bg_dark : pal.accent)) | flex_shrink);
        }
        Element row = hbox(std::move(parts));
        if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else row = row | color(fg_c(pal.text));
        drop_rows.push_back(make_hit(std::move(row), HitTarget{HitKind::ComposerPick, s.id, {}, i, 25, false}));
      }
    }

    dock.push_back(vbox(std::move(drop_rows)) | borderStyled(ROUNDED, fg_c(pal.accent)) |
                   bgcolor(fg_c(pal.bg_panel)));

    const std::string range_hint =
        (n_all > kMaxVis)
            ? (" (" + std::to_string(start + 1) + "-" + std::to_string(end) + " of " +
               std::to_string(n_all) + ") ")
            : std::string(" ");
    Element input_line = make_hit(
        hbox({
            text(" > ") | bold | color(fg_c(pal.accent)),
            text(composer_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
            filler(),
            text(range_hint + "[Enter:Insert \xE2\x86\x91\xE2\x86\x93:Select Esc:Cancel] ") |
                color(fg_c(pal.text_dim)),
        }) | borderStyled(ROUNDED, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_panel)),
        HitTarget{HitKind::ComposerFocus, {}, {}, 0, 25, false});
    dock.push_back(std::move(input_line));
  } else {
    // 1-line typed next-step quick-chips
    const auto suggs = session_.suggest_next(tail_anchor, "");
    Elements qchips;
    qchips.push_back(text(" Next: ") | color(fg_c(pal.text_dim)));
    const size_t nq = std::min<size_t>(3u, suggs.size());
    for (size_t i = 0; i < nq; ++i) {
      const auto& s = suggs[i];
      HitTarget ht;
      ht.kind = HitKind::QuickChipAdd;
      ht.target_id = s.id;
      ht.is_workflow = s.is_workflow;
      ht.priority = 10;
      ht.in_stream = false;
      Element chip = text("[+" + s.id + "]") |
                     color(fg_c(s.type_compatible ? pal.accent : pal.secondary));
      qchips.push_back(make_hit(std::move(chip), std::move(ht)));
      qchips.push_back(text(" "));
    }
    dock.push_back(hbox(std::move(qchips)) | bgcolor(fg_c(pal.bg_panel)));

    Element input_prompt = make_hit(
        hbox({
            text(" + Add tool or workflow (press [a] or [/] or click)...") |
                color(fg_c(pal.text_dim)),
            filler(),
        }) | borderStyled(LIGHT, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)),
        HitTarget{HitKind::ComposerFocus, {}, {}, 0, 10, false});
    dock.push_back(std::move(input_prompt));
  }

  return vbox(std::move(dock));
}

Element TuiApp::render_center_stage(const TuiPalette& pal, int rows) {
  const auto cells = session_.active_branch_cells();
  Element stream;

  if (cells.empty()) {
    stream = render_empty_welcome(pal);
  } else {
    Elements cards;
    for (const auto* c : cells) {
      const bool is_foc = (c->id == focused_cell_id_);
      cards.push_back(render_cell_card(*c, is_foc, pal, rows));
    }
    Element inner = vbox(std::move(cards));
    if (manual_scroll_active_) {
      inner = std::move(inner) | focusPositionRelative(0.0f, manual_scroll_rel_);
    }
    stream = std::move(inner) | vscroll_indicator | yframe | flex | reflect(stream_viewport_box_);
  }

  return vbox({
      std::move(stream),
      render_composer_dock(pal),
  }) | flex;
}

Element TuiApp::render_right_sidebar(const TuiPalette& pal) {
  const int right_w = std::clamp((last_render_cols_ * 31) / 100, 38, 54);
  Elements top_rows;

  // 1. HEADER & TOOL DOCS
  if (const auto* cell = session_.find_cell(focused_cell_id_)) {
    const auto* spec = workbench_.find_tool(cell->tool_id);
    const std::string mode_tag =
        spec ? (spec->category + " \xC2\xB7 " +
                (spec->exec_mode == tvb::workbench::ToolExecMode::Interactive ? "Interactive" : "Queued"))
             : "tool";
    top_rows.push_back(hbox({
        text("CELL INSPECTOR") | bold | color(fg_c(pal.secondary)),
        filler(),
        text("[" + mode_tag + "]") | color(fg_c(pal.text_dim)),
    }));
    top_rows.push_back(text("#" + std::to_string(cell->seq_num) + " " + cell->title) |
                       bold | color(fg_c(pal.accent)));
    top_rows.push_back(hbox({
        text(cell->tool_id) | color(fg_c(pal.text)),
        filler(),
        text("\xE2\x91\x82 " + cell->branch_id) | color(fg_c(pal.text_dim)),
    }));

    // Execution state & auto-rerun policy
    const auto& pol = session_.policy();
    std::string policy_line;
    if (!pol.enabled) {
      policy_line = format_elapsed_short(cell->last_elapsed_ms) + " | Auto OFF";
    } else if (pol.always_rerun_all) {
      policy_line = format_elapsed_short(cell->last_elapsed_ms) + " | ALWAYS RERUN";
    } else {
      const bool fast = session_.should_auto_rerun(*cell);
      policy_line = format_elapsed_short(cell->last_elapsed_ms) +
                    (fast ? " < " : " >= ") +
                    format_compact_num(pol.threshold_ms / 1000.0, false) + "s" +
                    (fast ? " (auto)" : " (manual)");
    }
    top_rows.push_back(text("State: " + std::string(tvb::workbench::cell_state_name(cell->state)) +
                            "  |  " + policy_line) |
                       color(fg_c(pal.secondary)));
    if (!cell->error.empty()) {
      top_rows.push_back(paragraph("ERROR: " + cell->error) | bold | color(fg_c(pal.danger)));
    }

    // 1b. HIGH-SIGNAL STRUCTURED SPEC SUMMARY (ParameterSpace / MosaicTopology / DynamicsRange)
    // Placed right at top of Right Inspector so users see resolved axes/topology immediately!
    if (cell->payload.is_object()) {
      if (cell->payload.contains("parameter_space") && cell->payload["parameter_space"].is_object()) {
        const auto& ps = cell->payload["parameter_space"];
        top_rows.push_back(separator() | color(fg_c(pal.border)));
        top_rows.push_back(hbox({
            text("PARAMETER SPACE") | bold | color(fg_c(pal.secondary)),
            filler(),
            text(ps.value("seeded_from_dyn", false) ? "[BIF-SEEDED]" : "[MANUAL]") |
                bold | color(fg_c(ps.value("seeded_from_dyn", false) ? pal.warn : pal.text_dim)),
        }));
        if (ps.contains("axes") && ps["axes"].is_array()) {
          int ai = 0;
          for (const auto& ax : ps["axes"]) {
            const std::string k = ax.value("key", std::string());
            const std::string d = ax.value("dist", std::string("Uniform"));
            const double lo = ax.value("lo", 0.0);
            const double hi = ax.value("hi", 0.0);
            const int st = ax.value("steps", 4);
            top_rows.push_back(text(" Axis " + std::to_string(ai++) + ": " + k) |
                               bold | color(fg_c(pal.accent)));
            top_rows.push_back(text("   " + d + " [" + format_compact_num(lo, false) + ".." +
                                    format_compact_num(hi, false) + "] (" + std::to_string(st) + " steps)") |
                               color(fg_c(pal.text)));
          }
        }
        if (cell->payload.contains("available_params") && cell->payload["available_params"].is_array()) {
          top_rows.push_back(text(" " + std::to_string(cell->payload["available_params"].size()) +
                                  " sweepable params (click axis0/axis1 \xE2\x8C\x95 to search)") |
                             color(fg_c(pal.text_dim)));
        }
      }
      if (cell->payload.contains("mosaic_summary") && cell->payload["mosaic_summary"].is_object()) {
        const auto& ms = cell->payload["mosaic_summary"];
        top_rows.push_back(separator() | color(fg_c(pal.border)));
        top_rows.push_back(text("MOSAIC TOPOLOGY") | bold | color(fg_c(pal.secondary)));
        if (ms.contains("subnets") && ms["subnets"].is_array()) {
          for (const auto& sn : ms["subnets"]) {
            const std::string nspec = sn.value("node_spec", std::string());
            top_rows.push_back(text(" s" + std::to_string(sn.value("idx", 0)) + " " +
                                    sn.value("name", std::string()) + ": " +
                                    trunc_str(sn.value("model", std::string()), 16) + " (" +
                                    std::to_string(sn.value("n_nodes", 0)) + "n)") |
                               color(fg_c(pal.accent)));
            if (!nspec.empty()) {
              top_rows.push_back(text("   nodes: [" + trunc_str(nspec, 28) + "]") |
                                 color(fg_c(pal.text_dim)));
            }
          }
        }
        const size_t n_proj = ms.value("n_projections",
                                       ms.contains("inter_projections") && ms["inter_projections"].is_array()
                                           ? ms["inter_projections"].size()
                                           : 0u);
        const size_t n_mon = ms.value("n_monitors",
                                      ms.contains("monitors") && ms["monitors"].is_array()
                                          ? ms["monitors"].size()
                                          : 0u);
        const size_t n_av = cell->payload.contains("available_params") &&
                                    cell->payload["available_params"].is_array()
                                ? cell->payload["available_params"].size()
                                : 0u;
        const int64_t cov = ms.value("covered_nodes", int64_t(0));
        const int64_t tot = ms.value("n_regions", cov);
        if (ms.contains("inter_projections") && ms["inter_projections"].is_array() &&
            !ms["inter_projections"].empty()) {
          for (const auto& ip : ms["inter_projections"]) {
            top_rows.push_back(text(" p" + std::to_string(ip.value("idx", 0)) + " " +
                                    trunc_str(ip.value("name", std::string()), 16) + ": s" +
                                    std::to_string(ip.value("src_subnet", 0)) + "\xE2\x86\x92s" +
                                    std::to_string(ip.value("tgt_subnet", 0)) + " (a=" +
                                    format_compact_num(ip.value("coupling_a", 0.0), false) + ")") |
                               color(fg_c(pal.secondary)));
          }
        }
        top_rows.push_back(text(" Nodes:" + std::to_string(cov) + "/" + std::to_string(tot) +
                                " | Projs:" + std::to_string(n_proj) +
                                " | Mons:" + std::to_string(n_mon) +
                                " | P:" + std::to_string(n_av)) |
                           color(fg_c(pal.text_dim)));
      }
      if (cell->payload.contains("dynamics_range") && cell->payload["dynamics_range"].is_object()) {
        const auto& dr = cell->payload["dynamics_range"];
        top_rows.push_back(separator() | color(fg_c(pal.border)));
        top_rows.push_back(text("DYNAMICS RANGE SEED") | bold | color(fg_c(pal.secondary)));
        const std::string dk = dr.value("kind", std::string());
        if (dk == "range_1d") {
          top_rows.push_back(text(" " + dr.value("param_name", std::string()) + " -> [" +
                                  format_compact_num(dr.value("suggested_lo", 0.0), false) + ".." +
                                  format_compact_num(dr.value("suggested_hi", 0.0), false) + "]") |
                             bold | color(fg_c(pal.warn)));
        } else if (dk == "range_2d") {
          top_rows.push_back(text(" " + dr.value("param1", std::string()) + " x " +
                                  dr.value("param2", std::string())) |
                             bold | color(fg_c(pal.warn)));
        } else {
          const std::string rlbl = dr.value("label", std::string());
          top_rows.push_back(text(" " + (rlbl.empty() ? "Regime" : rlbl) + " (" +
                                  dr.value("model", std::string()) + ")") |
                             bold | color(fg_c(pal.accent)));
          if (dr.contains("regime_gid") && dr["regime_gid"].is_string() &&
              !dr["regime_gid"].get<std::string>().empty()) {
            top_rows.push_back(text("   Saved in Project Data (reusable across sessions)") |
                               color(fg_c(pal.warn)));
          }
          if (dr.contains("params") && dr["params"].is_object()) {
            std::string psum = "   ";
            int shown = 0;
            for (auto it = dr["params"].begin(); it != dr["params"].end() && shown < 6; ++it) {
              if (!it.value().is_number()) continue;
              if (shown++ > 0) psum += ", ";
              psum += it.key() + "=" + format_compact_num(it.value().get<double>(), false);
            }
            top_rows.push_back(paragraph(psum) | color(fg_c(pal.text_dim)));
          }
        }
      }
    }

    // Documentation block
    if (spec && !spec->description.empty()) {
      top_rows.push_back(separator() | color(fg_c(pal.border)));
      top_rows.push_back(text("DOCS") | bold | color(fg_c(pal.secondary)));
      top_rows.push_back(paragraph(spec->description) | color(fg_c(pal.text_dim)));
    }

    // 2. INPUT BINDINGS (with datatype filter & click-to-cycle)
    if (!cell->input_bindings.empty()) {
      top_rows.push_back(separator() | color(fg_c(pal.border)));
      top_rows.push_back(text("INPUT BINDINGS") | bold | color(fg_c(pal.secondary)));
      for (const auto& [port, tgt] : cell->input_bindings) {
        std::string filter;
        std::string pdesc;
        if (spec) {
          for (const auto& p : spec->params) {
            if (p.name == port) {
              filter = p.datatype_filter;
              pdesc = p.description;
              break;
            }
          }
        }
        Element bind_row = make_hit(
            hbox({
                text(" " + port + " ") | bold | color(fg_c(pal.text)),
                text("\xE2\x86\x90 " + format_binding_label(tgt, filter)) | color(fg_c(pal.secondary)),
                filler(),
                text(filter.empty() ? "" : ("(" + filter + ")")) | color(fg_c(pal.text_dim)),
            }),
            HitTarget{HitKind::ParamBinding, cell->id, port, 0, 10, false});
        top_rows.push_back(std::move(bind_row));
        if (!pdesc.empty()) {
          top_rows.push_back(paragraph("   " + pdesc) | color(fg_c(pal.text_dim)));
        }
      }
    }

    // 3. PARAMETERS & PER-PARAM DOCS
    top_rows.push_back(separator() | color(fg_c(pal.border)));
    top_rows.push_back(text("PARAMETERS") | bold | color(fg_c(pal.secondary)));
    bool any_param = false;
    if (spec) {
      for (const auto& p : spec->params) {
        if (p.kind == tvb::workbench::ParamKind::DatatypeRef) continue;
        any_param = true;
        std::string val_str = "(default)";
        if (cell->params.is_object() && cell->params.contains(p.name)) {
          const auto& v = cell->params[p.name];
          if (v.is_object()) {
            val_str = "{...}";
          } else if (v.is_string()) {
            val_str = v.get<std::string>();
          } else {
            val_str = v.dump();
          }
        } else if (!p.default_value.is_null()) {
          val_str = p.default_value.is_string() ? p.default_value.get<std::string>()
                                                : p.default_value.dump();
        }
        std::string range_str;
        if (p.has_range) {
          const bool is_i = (p.kind == tvb::workbench::ParamKind::Int);
          range_str = " [" + format_compact_num(p.min_val, is_i) + ".." +
                      format_compact_num(p.max_val, is_i) + "]";
        } else if (!p.enum_choices.empty()) {
          range_str = " (enum:" + std::to_string(p.enum_choices.size()) + ")";
        }
        top_rows.push_back(hbox({
            text(" " + p.name + " = ") | bold | color(fg_c(pal.text)),
            text(trunc_str(val_str, 18)) | color(fg_c(pal.accent)),
            text(range_str) | color(fg_c(pal.text_dim)),
        }));
        if (!p.description.empty()) {
          top_rows.push_back(paragraph("   " + p.description) | color(fg_c(pal.text_dim)));
        }
      }
    }
    // Nested model params (e.g., dyn.phase_plane_2d / continue_1d / continue_codim2)
    if (cell->params.is_object() && cell->params.contains("params") &&
        cell->params["params"].is_object() && !cell->params["params"].empty()) {
      any_param = true;
      const std::string model_name = cell->params.value("model", std::string(""));
      top_rows.push_back(text(" Model params (" + (model_name.empty() ? "node" : model_name) + "):") |
                         bold | color(fg_c(pal.text)));
      for (auto pit = cell->params["params"].begin(); pit != cell->params["params"].end(); ++pit) {
        std::string rtxt;
        std::string doc_txt;
        if (const auto* mp = find_model_param_meta(model_name, pit.key())) {
          if (mp->hi > mp->lo) {
            rtxt = " [" + format_compact_num(mp->lo, false) + ".." +
                   format_compact_num(mp->hi, false) + "]";
          }
          doc_txt = mp->doc;
        }
        top_rows.push_back(hbox({
            text("   " + pit.key() + " = ") | color(fg_c(pal.text)),
            text(trunc_str(pit.value().dump(), 14)) | color(fg_c(pal.accent)),
            text(rtxt) | color(fg_c(pal.text_dim)),
        }));
        if (!doc_txt.empty()) {
          top_rows.push_back(paragraph("     " + doc_txt) | color(fg_c(pal.text_dim)));
        }
      }
    }
    if (!any_param) {
      top_rows.push_back(text("  (no editable parameters)") | color(fg_c(pal.text_dim)));
    }

    // 4. OUTPUTS & SCENES
    if (!cell->output_gids.empty() || !cell->output_types.empty() || !cell->scenes.empty()) {
      top_rows.push_back(separator() | color(fg_c(pal.border)));
      top_rows.push_back(text("OUTPUTS (" + std::to_string(std::max(cell->output_gids.size(), cell->output_types.size())) +
                              " data, " + std::to_string(cell->scenes.size()) + " plot)") |
                         bold | color(fg_c(pal.secondary)));
      if (!cell->output_gids.empty()) {
        const size_t no = std::min<size_t>(cell->output_gids.size(), 6u);
        for (size_t i = 0; i < no; ++i) {
          const std::string ty = (i < cell->output_types.size()) ? short_badge(cell->output_types[i]) : "DT";
          std::string title_hint = cell->output_gids[i].substr(0, std::min<size_t>(8, cell->output_gids[i].size()));
          for (const auto& rec : project_records_) {
            if (rec.gid == cell->output_gids[i] && !rec.title.empty()) {
              title_hint = trunc_str(rec.title, 24) + " (" + title_hint + ")";
              break;
            }
          }
          top_rows.push_back(hbox({
              text(" [" + ty + "] ") | color(fg_c(pal.accent)),
              text(title_hint) | color(fg_c(pal.text)),
          }));
        }
      } else if (!cell->output_types.empty()) {
        for (const auto& ot : cell->output_types) {
          top_rows.push_back(hbox({
              text(" [" + short_badge(ot) + "] ") | color(fg_c(pal.accent)),
              text(ot + " (spec)") | color(fg_c(pal.text)),
          }));
        }
      }
      if (!cell->scenes.empty()) {
        const int si = std::clamp(cell->active_scene_idx, 0, static_cast<int>(cell->scenes.size()) - 1);
        const auto& sc = cell->scenes[static_cast<size_t>(si)];
        top_rows.push_back(text(" Plot: " + trunc_str(sc.title, right_w - 10)) | color(fg_c(pal.text)));
        for (size_t m = 0; m < std::min<size_t>(sc.markers.size(), 4u); ++m) {
          top_rows.push_back(paragraph("  * " + sc.markers[m].label + ": " + sc.markers[m].detail) |
                             color(fg_c(pal.text_dim)));
        }
      }
    }

    // 5. CELL EXECUTION LOGS (sticky/dedicated bottom panel of right inspector)
    Elements log_rows;
    log_rows.push_back(text("EXECUTION LOGS (" + std::to_string(cell->logs.size()) + ")") |
                       bold | color(fg_c(pal.secondary)));
    if (cell->logs.empty()) {
      log_rows.push_back(text("  (no runs recorded yet — press [r])") | color(fg_c(pal.text_dim)));
    } else {
      const size_t n_logs = cell->logs.size();
      const size_t start = (n_logs > 8u) ? (n_logs - 8u) : 0u;
      for (size_t i = start; i < n_logs; ++i) {
        const auto& ln = cell->logs[i];
        Rgb lc = pal.text_dim;
        if (ln.find("ERROR") != std::string::npos) lc = pal.danger;
        else if (ln.find("STALE") != std::string::npos || ln.find("CANCEL") != std::string::npos) lc = pal.warn;
        else if (ln.find("OK (") != std::string::npos) lc = pal.accent;
        else if (ln.find("Queued") != std::string::npos || ln.find("Run ") != std::string::npos) lc = pal.secondary;
        log_rows.push_back(paragraph(ln) | color(fg_c(lc)));
      }
    }

    return vbox({
               vbox(std::move(top_rows)) | vscroll_indicator | yframe | flex,
               separator() | color(fg_c(pal.border)),
               vbox(std::move(log_rows)) | size(HEIGHT, LESS_THAN, 12),
           }) |
           borderStyled(LIGHT, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)) |
           size(WIDTH, EQUAL, right_w);
  }

  // Empty state when no cell is selected yet
  top_rows.push_back(text("CELL INSPECTOR") | bold | color(fg_c(pal.secondary)));
  top_rows.push_back(separator() | color(fg_c(pal.border)));
  top_rows.push_back(paragraph("Select a cell in the session stream (or add one with [a] / [/]) to inspect its full documentation, parameter ranges, input bindings, outputs, and execution logs.") |
                     color(fg_c(pal.text_dim)));
  return vbox(std::move(top_rows)) |
         borderStyled(LIGHT, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)) |
         size(WIDTH, EQUAL, right_w);
}

Element TuiApp::render_bottom_bar(const TuiPalette& pal) {
  Element mode_pill;
  switch (active_modal()) {
    case ActiveModal::QuitConfirm:
      mode_pill = text(" QUIT ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.danger));
      break;
    case ActiveModal::TextInput:
      mode_pill = text(" RENAME ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::ModelParams:
      mode_pill = text(" PARAMS ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn));
      break;
    case ActiveModal::FilePicker:
      mode_pill = text(" FILE ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::NodePicker:
      mode_pill = text(" NODES ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn));
      break;
    case ActiveModal::ParamPicker:
      mode_pill = text(" PICKER ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::Library:
      mode_pill = text(" LIB ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::Queue:
      mode_pill = text(" QUEUE ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::Help:
      mode_pill = text(" HELP ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::Sessions:
      mode_pill = text(" SESSIONS ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
      break;
    case ActiveModal::None:
      mode_pill = composer_focused_
                      ? (text(" INSERT ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn)))
                      : (text(" NORMAL ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent)));
      break;
  }

  return hbox({
      std::move(mode_pill),
      text(" " + last_toast_ + " ") | color(fg_c(pal.text)) | flex_shrink,
      filler(),
      text(" j/k:Cell Tab/hl:Chip a:Add P:Lib f:Fork R:RunStale Q:Queue ?Help q:Quit ") |
          color(fg_c(pal.text_dim)),
  }) | bgcolor(fg_c(pal.bg_panel));
}

// ---------------------------------------------------------------------------
// Modals (QuitConfirm, Queue, Help, Sessions)
// ---------------------------------------------------------------------------

Element TuiApp::render_queue_modal(const TuiPalette& pal) {
  const auto q = jobs_.queue_snapshot();
  const int qn = static_cast<int>(q.queued.size());
  queue_sel_ = (qn > 0) ? std::clamp(queue_sel_, 0, qn - 1) : 0;

  Elements rows;
  std::string hdr = "DONE:" + std::to_string(q.session_completed_count) +
                    "  FAIL:" + std::to_string(q.session_failed_count) +
                    "  QUEUED:" + std::to_string(q.queued.size());
  if (q.total_eta_s >= 0.0) {
    hdr += "  ETA:" + app::format_duration_short(q.total_eta_s);
  }
  rows.push_back(text(hdr) | bold | color(fg_c(pal.secondary)));
  rows.push_back(separator());

  if (q.has_active) {
    rows.push_back(text("ACTIVE: [" + std::string(app::job_kind_badge(q.active_kind)) + "] #" +
                        std::to_string(q.active_id) + " " + q.active_title) |
                   bold | color(fg_c(pal.accent)));
    rows.push_back(text("  " + stepped_bar_str(q.active_progress_01, 22) + " " +
                        std::to_string(static_cast<int>(std::round(q.active_progress_01 * 100.0))) + "%") |
                   color(fg_c(pal.text)));
  } else {
    rows.push_back(text("ACTIVE: IDLE — run any queued cell with [r] or [R].") |
                   color(fg_c(pal.text_dim)));
  }

  rows.push_back(separator());
  rows.push_back(text("QUEUED FIFO (" + std::to_string(q.queued.size()) + "):") |
                 bold | color(fg_c(pal.secondary)));
  if (q.queued.empty()) {
    rows.push_back(text("  (queue empty)") | color(fg_c(pal.text_dim)));
  } else {
    const int max_vis = modal_max_vis(8);
    int start = 0;
    if (queue_sel_ >= max_vis) start = queue_sel_ - max_vis + 1;
    const int end = std::min(qn, start + max_vis);
    for (int i = start; i < end; ++i) {
      const auto& item = q.queued[static_cast<size_t>(i)];
      std::string line = "  #" + std::to_string(item.id) + " [" +
                         app::job_kind_badge(item.kind) + "] " + item.title;
      Element el = text(line);
      if (i == queue_sel_) el = el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else el = el | color(fg_c(pal.text));
      rows.push_back(std::move(el));
    }
  }

  rows.push_back(separator());
  rows.push_back(text("[j/k]Sel  [[/]]Move  [x]Cancel  [C]ClrQ  [X]CancelAll  [H]ClrHist  [Q/Esc]Close") |
                 color(fg_c(pal.secondary)));

  return window(text(" WORK QUEUE & LIVE ETA [Q] ") | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(82));
}

Element TuiApp::render_quit_confirm_modal(const TuiPalette& pal) {
  const auto q = jobs_.queue_snapshot();
  Elements rows;
  rows.push_back(text("BACKGROUND JOBS ARE STILL RUNNING OR QUEUED!") |
                 bold | color(fg_c(pal.danger)));
  rows.push_back(separator());
  if (q.has_active) {
    rows.push_back(text("Active: " + q.active_title) | color(fg_c(pal.text)));
  }
  rows.push_back(text("Pending queued jobs: " + std::to_string(q.queued.size()) +
                      "  |  Active session cells: " +
                      std::to_string(session_.running_or_queued_count())) |
                 color(fg_c(pal.secondary)));
  rows.push_back(separator());
  rows.push_back(text("[y / Enter] Cancel All Jobs & Quit   |   [n / Esc] Keep Running") |
                 bold | color(fg_c(pal.warn)));

  return window(text(" CONFIRM QUIT — WORK IN PROGRESS ") | bold | color(fg_c(pal.danger)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(72));
}

Element TuiApp::render_help_modal(const TuiPalette& pal) {
  return window(
             text(" TVB-TUI KEYBOARD & MOUSE REFERENCE [?] ") | bold | color(fg_c(pal.accent)),
             vbox({
                 text("NAVIGATION & CELLS (ZERO Fn KEYS REQUIRED)") | bold | color(fg_c(pal.secondary)),
                 text("  j / k or Up / Down : Focus next / previous cell in stream"),
                 text("  Tab / Shift+Tab    : Cycle parameter & input binding chips inside cell"),
                 text("  h / l or +/-       : Scrub slider / cycle enum / cycle binding / switch scene"),
                 text("  < / >              : Switch multi-scene plots inside focused cell"),
                 text("  r / Enter / R      : Run focused cell / Run ALL stale cells"),
                 text("  a / i / / / :      : Open bottom Fuzzy Tool & Workflow Composer"),
                 text("  f / b / B / z / d  : Fork / Cycle branch / B:Rename Branch / Fold / Delete"),
                 text("  [ / ] / A / !      : Toggle Left/Right sidebars / Auto threshold / ALWAYS RERUN"),
                 text("  P / N / S / Q      : P:Project Library / N:Rename Session / Sessions / Queue"),
                 text("  T / ? / q          : Cycle Theme / Help / Quit"),
                 separator(),
                 text("MOUSE CONTROLS") | bold | color(fg_c(pal.secondary)),
                 text("  Click pills/buttons: Toggle sidebars, branch, auto-rerun, Run Stale, cell actions"),
                 text("  Drag slider chips  : Smoothly scrub parameters (live re-run or STALE)"),
                 text("  Scroll wheel       : Nudge hovered slider chip or scroll cell stream"),
                 separator(),
                 text("Press [?] or [Esc] to close.") | color(fg_c(pal.accent)),
             })) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(86));
}

Element TuiApp::render_sessions_modal(const TuiPalette& pal) {
  Elements rows;
  const int sn = static_cast<int>(saved_sessions_.size());
  session_sel_ = (sn > 0) ? std::clamp(session_sel_, 0, sn - 1) : 0;

  if (saved_sessions_.empty()) {
    rows.push_back(text("  (no saved sessions yet)") | color(fg_c(pal.text_dim)));
  } else {
    const int max_vis = modal_max_vis(12);
    int start = 0;
    if (session_sel_ >= max_vis) start = session_sel_ - max_vis + 1;
    const int end = std::min(sn, start + max_vis);
    for (int i = start; i < end; ++i) {
      const auto& s = saved_sessions_[static_cast<size_t>(i)];
      const bool sel = (i == session_sel_);
      const bool cur = (s.id == session_.session_id());
      std::string line = std::string(cur ? "* " : "  ") + "#" + s.id + "  [" +
                         trunc_str(s.active_branch, 10) + "]  " +
                         trunc_str(s.title, 26) + "  " + trunc_str(s.updated_at, 19);
      Element el = text(line);
      if (sel) el = el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else el = el | color(fg_c(cur ? pal.accent : pal.text));
      rows.push_back(make_hit(std::move(el), HitTarget{HitKind::SessionPick, s.id, {}, i, 30, false}));
    }
  }
  rows.push_back(separator());
  rows.push_back(text("[j/k] Select  |  [Enter / Click] Resume Session  |  [S / Esc] Close") |
                 color(fg_c(pal.secondary)));

  return window(text(" SAVED SESSIONS [S] ") | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(80));
}

Element TuiApp::render_param_picker_modal(const TuiPalette& pal) {
  const auto filtered = filtered_param_picker_entries();
  const int n_all = static_cast<int>(filtered.size());
  param_picker_sel_ = (n_all > 0) ? std::clamp(param_picker_sel_, 0, n_all - 1) : 0;

  const int max_vis = modal_max_vis(12);
  int start = 0;
  if (param_picker_sel_ >= max_vis) start = param_picker_sel_ - max_vis + 1;
  const int end = std::min(n_all, start + max_vis);

  Elements rows;
  rows.push_back(hbox({
      text(" > ") | bold | color(fg_c(pal.accent)),
      text(param_picker_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
      filler(),
      text(std::to_string(filtered.size()) + "/" + std::to_string(param_picker_entries_.size()) + " params ") |
          color(fg_c(pal.text_dim)),
  }) | borderStyled(LIGHT, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_dark)));

  if (n_all == 0) {
    rows.push_back(text("  (no matching parameters — try 'eta', 'intra', 'proj', 'nsig')") |
                   color(fg_c(pal.text_dim)));
  } else {
    for (int i = start; i < end; ++i) {
      const auto& e = filtered[static_cast<size_t>(i)];
      const bool sel = (i == param_picker_sel_);
      std::string range_txt = e.is_none
          ? "1D"
          : ("[" + format_compact_num(e.lo, false) + ".." + format_compact_num(e.hi, false) +
             "] def=" + format_compact_num(e.default_val, false));
      Element row = hbox({
          text(sel ? " \xE2\x96\xB8 " : "   "),
          text(trunc_str(e.key, 24)) | bold,
          text("  " + trunc_str(e.description, 26)) |
              color(fg_c(sel ? pal.bg_dark : pal.text_dim)),
          filler(),
          text(" " + range_txt + " ") | color(fg_c(sel ? pal.bg_dark : pal.secondary)),
      });
      if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else row = row | color(fg_c(e.is_none ? pal.warn : pal.text));
      rows.push_back(make_hit(std::move(row), HitTarget{HitKind::ParamPickerPick, e.key, {}, i, 35, false}));
    }
  }
  rows.push_back(separator());
  rows.push_back(text("Type to filter  |  [\xE2\x86\x91/\xE2\x86\x93/Tab] Move  |  [Enter/Click] Pick  |  [Esc] Close") |
                 color(fg_c(pal.secondary)));

  const std::string title = " FUZZY PARAMETER PICKER — " +
                            short_param_label(param_picker_param_name_) + " ";
  return window(text(title) | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(80));
}

Element TuiApp::render_file_picker_modal(const TuiPalette& pal) {
  const auto filtered = filtered_file_picker_entries();
  const int n_all = static_cast<int>(filtered.size());
  file_picker_sel_ = (n_all > 0) ? std::clamp(file_picker_sel_, 0, n_all - 1) : 0;

  const int mw = modal_width(82);
  const int max_vis = modal_max_vis(12);
  int start = 0;
  if (file_picker_sel_ >= max_vis) start = file_picker_sel_ - max_vis + 1;
  const int end = std::min(n_all, start + max_vis);

  Elements rows;
  rows.push_back(text(" Dir: " + trunc_str(file_picker_dir_, static_cast<size_t>(std::max(16, mw - 10)))) |
                 color(fg_c(pal.secondary)));
  rows.push_back(hbox({
      text(" > ") | bold | color(fg_c(pal.accent)),
      text(file_picker_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
      filler(),
      text(std::to_string(n_all) + " item(s) ") | color(fg_c(pal.text_dim)),
  }) | borderStyled(LIGHT, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_dark)));

  if (n_all == 0) {
    rows.push_back(text("  (no matching files — type a full path like ~/data/conn.npz + Enter)") |
                   color(fg_c(pal.text_dim)));
  } else {
    for (int i = start; i < end; ++i) {
      const auto& e = filtered[static_cast<size_t>(i)];
      const bool sel = (i == file_picker_sel_);
      std::string meta = e.is_dir ? (e.is_parent ? "parent" : "dir")
                                  : core::format_bytes(e.size_bytes);
      Element row = hbox({
          text(sel ? " \xE2\x96\xB8 " : "   "),
          text("[" + e.ext_badge + "] ") | bold |
              color(fg_c(sel ? pal.bg_dark : (e.is_dir ? pal.secondary : pal.accent))),
          text(trunc_str(e.name, 52)) | bold,
          filler(),
          text(" " + meta + " ") | color(fg_c(sel ? pal.bg_dark : pal.text_dim)),
      });
      if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else row = row | color(fg_c(e.is_dir ? pal.secondary : pal.text));
      rows.push_back(make_hit(std::move(row), HitTarget{HitKind::FilePickerPick, e.full_path, {}, i, 35, false}));
    }
  }
  rows.push_back(separator());
  rows.push_back(text("Type filter or /path  |  [\xE2\x86\x91/\xE2\x86\x93] Move  |  [Enter/Click] Open  |  [Esc] Cancel") |
                 color(fg_c(pal.secondary)));

  return window(text(" IMPORT FILE (.npz / .zip / .h5 / .csv / .npy / .obj / .nii) ") |
                    bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, mw);
}

Element TuiApp::render_node_picker_modal(const TuiPalette& pal) {
  const auto vis = filtered_node_picker_indices();
  const int n_vis = static_cast<int>(vis.size());
  node_picker_sel_ = (n_vis > 0) ? std::clamp(node_picker_sel_, 0, n_vis - 1) : 0;

  int n_selected = 0;
  for (const auto& r : node_picker_regions_) {
    if (r.selected) ++n_selected;
  }

  auto make_preset = [&](int id, const std::string& label, Rgb col) {
    return make_hit(text(label) | bold | color(fg_c(col)),
                    HitTarget{HitKind::NodePickerPreset, {}, {}, id, 35, false});
  };

  Elements rows;
  // Clickable preset bar
  rows.push_back(hbox({
      text(" "),
      make_preset(0, "[All]", pal.accent), text(" "),
      make_preset(1, "[None]", pal.text_dim), text(" "),
      make_preset(2, "[Free]", pal.warn), text(" "),
      make_preset(3, "[Left]", pal.secondary), text(" "),
      make_preset(4, "[Right]", pal.secondary), text(" "),
      make_preset(5, "[Cort]", pal.accent), text(" "),
      make_preset(6, "[Subc]", pal.warn), text(" "),
      make_preset(7, "[+Shown]", pal.accent),
      filler(),
      make_preset(8, " [Apply " + std::to_string(n_selected) + "] ", pal.accent),
      text(" "),
  }));

  rows.push_back(hbox({
      text(" > ") | bold | color(fg_c(pal.accent)),
      text(node_picker_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
      filler(),
      text("Showing " + std::to_string(n_vis) + "/" +
           std::to_string(node_picker_regions_.size()) + "  Selected: " +
           std::to_string(n_selected) + " ") |
          color(fg_c(pal.text_dim)),
  }) | borderStyled(LIGHT, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_dark)));

  const int max_show = modal_max_vis(12);
  int start = 0;
  if (node_picker_sel_ >= max_show) start = node_picker_sel_ - max_show + 1;
  const int end = std::min(n_vis, start + max_show);

  if (n_vis == 0) {
    rows.push_back(text("  (no matching regions — try 'left', 'right', 'subc', 'free', or a label)") |
                   color(fg_c(pal.text_dim)));
  } else {
    for (int vi = start; vi < end; ++vi) {
      const int idx = vis[static_cast<size_t>(vi)];
      const auto& r = node_picker_regions_[static_cast<size_t>(idx)];
      const bool cur = (vi == node_picker_sel_);
      char ibuf[16];
      std::snprintf(ibuf, sizeof(ibuf), "#%02d", r.idx);
      const std::string tag = "[" + std::string(r.hemi == 0 ? "L" : (r.hemi == 1 ? "R" : "?")) +
                              " \xC2\xB7 " + (r.cortical ? "Cort" : "Subc") + "]";
      const std::string own = r.owner.empty() ? "(free)" : ("(" + r.owner + ")");
      Element row = hbox({
          text(cur ? " \xE2\x96\xB8 " : "   "),
          text(r.selected ? "[x] " : "[ ] ") | bold |
              color(fg_c(cur ? pal.bg_dark : (r.selected ? pal.accent : pal.text_dim))),
          text(std::string(ibuf) + " ") | color(fg_c(cur ? pal.bg_dark : pal.text_dim)),
          text(trunc_str(r.label, 24)) | bold,
          filler(),
          text(tag + " ") | color(fg_c(cur ? pal.bg_dark : pal.secondary)),
          text(trunc_str(own, 16) + " ") |
              color(fg_c(cur ? pal.bg_dark : (r.owner.empty() ? pal.accent : pal.warn))),
      });
      if (cur) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else row = row | color(fg_c(r.selected ? pal.text : pal.text_dim));
      rows.push_back(make_hit(std::move(row), HitTarget{HitKind::NodePickerToggle, {}, {}, idx, 35, false}));
    }
  }
  rows.push_back(separator());
  rows.push_back(text("[Space/Click] Toggle | Ctrl+A:+Shown U:Free L/R:Hemi | [Enter] Apply | [Esc] Cancel") |
                 color(fg_c(pal.secondary)));

  const std::string title = " ASSIGN SUBNETWORK NODES (" + std::to_string(n_selected) + "/" +
                            std::to_string(node_picker_regions_.size()) + " selected) ";
  return window(text(title) | bold | color(fg_c(pal.warn)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(86));
}

Element TuiApp::render_text_input_modal(const TuiPalette& pal) {
  std::string hint;
  switch (text_input_mode_) {
    case TextInputMode::SessionTitle:
      hint = " Enter a descriptive title for session #" + session_.session_id() + ":";
      break;
    case TextInputMode::BranchName: {
      std::string bname = session_.active_branch_id();
      for (const auto& b : session_.branches()) {
        if (b.id == session_.active_branch_id()) {
          bname = b.name;
          break;
        }
      }
      hint = " Enter a new name for active branch '" + bname + "':";
      break;
    }
    case TextInputMode::AssetTitle:
      hint = " Enter a new title for this Project Data asset:";
      break;
    case TextInputMode::CellParam:
    default:
      hint = " Enter a human-readable label (e.g. MPR_Bistable, left_cortex):";
      break;
  }
  Element buf_el;
  if (text_input_replace_on_type_ && !text_input_buf_.empty()) {
    buf_el = hbox({
        text(text_input_buf_) | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary)),
        text("\xE2\x96\x88") | bold | color(fg_c(pal.accent)),
    });
  } else {
    buf_el = text(text_input_buf_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text));
  }
  Elements rows;
  rows.push_back(text(hint) | color(fg_c(pal.text_dim)));
  rows.push_back(hbox({
      text(" > ") | bold | color(fg_c(pal.accent)),
      std::move(buf_el),
      filler(),
  }) | borderStyled(LIGHT, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_dark)));
  rows.push_back(text(" [Enter] Save  |  [Ctrl+U] Clear  |  [Esc] Cancel") |
                 color(fg_c(pal.secondary)));
  return window(text(" EDIT " + text_input_title_ + " ") | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(66));
}

Element TuiApp::render_library_modal(const TuiPalette& pal) {
  static constexpr const char* kTabs[7] = {"ALL", "REGM", "CONN", "MOSA", "TS", "PSE", "POST"};
  const auto recs = filtered_library_records();
  const int n_all = static_cast<int>(recs.size());
  library_sel_ = (n_all > 0) ? std::clamp(library_sel_, 0, n_all - 1) : 0;

  Elements tab_els;
  tab_els.push_back(text(" "));
  for (int t = 0; t < 7; ++t) {
    const bool act = (t == library_tab_);
    Element tb = text("[" + std::string(kTabs[t]) + "]");
    if (act) tb = tb | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    else tb = tb | color(fg_c(pal.text_dim));
    tab_els.push_back(make_hit(std::move(tb), HitTarget{HitKind::LibraryTab, {}, {}, t, 35, false}));
    tab_els.push_back(text(" "));
  }
  tab_els.push_back(filler());
  tab_els.push_back(text(std::to_string(n_all) + "/" + std::to_string(project_records_.size()) + " ") |
                    color(fg_c(pal.text_dim)));

  Elements rows;
  rows.push_back(hbox(std::move(tab_els)));

  rows.push_back(hbox({
      text(" > ") | bold | color(fg_c(pal.accent)),
      text(library_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
      filler(),
      text(" fuzzy search ") | color(fg_c(pal.text_dim)),
  }) | borderStyled(LIGHT, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_dark)));

  const int max_vis = modal_max_vis(12);
  int start = 0;
  if (library_sel_ >= max_vis) start = library_sel_ - max_vis + 1;
  const int end = std::min(n_all, start + max_vis);

  std::string selected_origin;
  std::string selected_gid;
  if (n_all == 0) {
    rows.push_back(text("  (no matching assets in Project Library)") | color(fg_c(pal.text_dim)));
  } else {
    for (int i = start; i < end; ++i) {
      const auto& r = recs[static_cast<size_t>(i)];
      const bool sel = (i == library_sel_);
      const std::string orig = dao::ProjectDao::extract_origin_session_id(r);
      if (sel) {
        selected_origin = orig;
        selected_gid = r.gid;
      }
      const std::string bdg = "[" + short_badge(r.type) + "] ";
      const std::string orig_txt = orig.empty() ? "—" : ("#" + orig);
      Element row = hbox({
          text(sel ? " \xE2\x96\xB8 " : "   "),
          text(bdg) | bold | color(fg_c(sel ? pal.bg_dark : pal.secondary)),
          text(trunc_str(r.title.empty() ? r.type : r.title, 26)) | bold,
          text(r.shape_summary.empty() ? "" : ("  " + trunc_str(r.shape_summary, 22))) |
              color(fg_c(sel ? pal.bg_dark : pal.text_dim)),
          filler(),
          text(" " + orig_txt + " ") |
              color(fg_c(sel ? pal.bg_dark : (orig.empty() ? pal.text_dim : pal.warn))),
      });
      if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else row = row | color(fg_c(pal.text));
      rows.push_back(make_hit(std::move(row), HitTarget{HitKind::LibraryRow, r.gid, {}, i, 35, false}));
    }
  }

  rows.push_back(separator());
  auto make_act = [&](int idx, const std::string& label, Rgb col) {
    return make_hit(text(label) | bold | color(fg_c(col)),
                    HitTarget{HitKind::LibraryAction, {}, {}, idx, 35, false});
  };
  const bool confirm_del = !selected_gid.empty() && (selected_gid == library_confirm_delete_gid_);
  Element del_btn = confirm_del
      ? make_hit(text("[Confirm Del?]") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.danger)),
                 HitTarget{HitKind::LibraryAction, {}, {}, 4, 35, false})
      : make_act(4, "[Del ^X]", pal.danger);
  rows.push_back(hbox({
      text(" "),
      make_act(0, "[Bind ^B/\xE2\x86\xB5]", pal.accent), text("  "),
      make_act(1, "[+New ^N]", pal.accent), text("  "),
      make_act(2, "[Rename ^R]", pal.secondary), text("  "),
      make_act(3, "[Jump ^G]", selected_origin.empty() ? pal.text_dim : pal.warn), text("  "),
      std::move(del_btn),
      filler(),
  }));
  rows.push_back(text(" Type to filter | [Tab/\xE2\x86\x90\xE2\x86\x92] Filter | [\xE2\x86\x91\xE2\x86\x93] Select | [Esc] Close") |
                 color(fg_c(pal.text_dim)));

  const std::string title = " PROJECT LIBRARY [P] (" + std::to_string(project_records_.size()) +
                            " assets) ";
  return window(text(title) | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(88));
}

Element TuiApp::render_model_params_modal(const TuiPalette& pal) {
  const int n_rows = static_cast<int>(model_params_rows_.size());
  model_params_sel_ = (n_rows > 0) ? std::clamp(model_params_sel_, 0, n_rows - 1) : 0;

  const int max_vis = modal_max_vis(12);
  int start = 0;
  if (model_params_sel_ >= max_vis) start = model_params_sel_ - max_vis + 1;
  const int end = std::min(n_rows, start + max_vis);

  Elements rows;
  for (int i = start; i < end; ++i) {
    const auto& r = model_params_rows_[static_cast<size_t>(i)];
    const bool sel = (i == model_params_sel_);
    const std::string val_str = (sel && !model_params_num_buf_.empty())
                                    ? (model_params_num_buf_ + "\xE2\x96\x88")
                                    : format_compact_num(r.value, false);
    const std::string range_str = "[" + format_compact_num(r.lo, false) + ".." +
                                  format_compact_num(r.hi, false) + "]";
    Element row = hbox({
        text(sel ? " \xE2\x96\xB8 " : "   "),
        text(trunc_str(r.name, 14)) | bold | size(WIDTH, EQUAL, 15),
        text(build_slider_track(r.value, r.lo, r.hi) + " "),
        text(val_str) | bold | size(WIDTH, EQUAL, 10),
        filler(),
        text(range_str + " ") | color(fg_c(sel ? pal.bg_dark : pal.text_dim)),
    });
    if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    else row = row | color(fg_c(pal.text));
    rows.push_back(make_hit(std::move(row), HitTarget{HitKind::ModelParamRow, {}, r.name, i, 35, false}));
  }

  rows.push_back(separator());
  if (n_rows > 0) {
    const auto& cur = model_params_rows_[static_cast<size_t>(model_params_sel_)];
    rows.push_back(paragraph(" " + cur.name + " (def=" + format_compact_num(cur.default_val, false) +
                             "): " + (cur.doc.empty() ? "Model parameter" : cur.doc)) |
                   color(fg_c(pal.text_dim)));
  }
  rows.push_back(text(" [j/k/\xE2\x86\x91\xE2\x86\x93] Select | [h/l/\xE2\x86\x90\xE2\x86\x92] Scrub | Type num+Enter | [r] Reset | [Esc] Done") |
                 color(fg_c(pal.secondary)));

  const std::string title = " MODEL PARAMETERS — " + model_params_model_name_ +
                            " (" + std::to_string(n_rows) + " params) ";
  return window(text(title) | bold | color(fg_c(pal.warn)),
                vbox(std::move(rows))) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, modal_width(82));
}

// ---------------------------------------------------------------------------
// Root Build, Offscreen Render, and Interactive Loop
// ---------------------------------------------------------------------------

Element TuiApp::build_ui(int cols, int rows) {
  last_render_cols_ = std::max(40, cols);
  last_render_rows_ = std::max(16, rows);
  hit_boxes_.clear();
  hit_targets_.clear();
  stream_viewport_box_ = ftxui::Box{};
  ensure_valid_focus();

  const auto pal = get_tui_palette(theme_);
  const bool show_l = effective_show_left(last_render_cols_);
  const bool show_r = effective_show_right(last_render_cols_);

  Elements body_panes;
  if (show_l) body_panes.push_back(render_left_sidebar(pal));
  body_panes.push_back(render_center_stage(pal, last_render_rows_));
  if (show_r) body_panes.push_back(render_right_sidebar(pal));

  Element base = vbox({
      render_top_bar(pal, last_render_cols_),
      hbox(std::move(body_panes)) | flex,
      render_bottom_bar(pal),
  }) | bgcolor(fg_c(pal.bg_dark)) | color(fg_c(pal.text));

  switch (active_modal()) {
    case ActiveModal::QuitConfirm:
      return dbox({std::move(base), render_quit_confirm_modal(pal) | clear_under | center});
    case ActiveModal::TextInput:
      return dbox({std::move(base), render_text_input_modal(pal) | clear_under | center});
    case ActiveModal::ModelParams:
      return dbox({std::move(base), render_model_params_modal(pal) | clear_under | center});
    case ActiveModal::FilePicker:
      return dbox({std::move(base), render_file_picker_modal(pal) | clear_under | center});
    case ActiveModal::NodePicker:
      return dbox({std::move(base), render_node_picker_modal(pal) | clear_under | center});
    case ActiveModal::ParamPicker:
      return dbox({std::move(base), render_param_picker_modal(pal) | clear_under | center});
    case ActiveModal::Library:
      return dbox({std::move(base), render_library_modal(pal) | clear_under | center});
    case ActiveModal::Queue:
      return dbox({std::move(base), render_queue_modal(pal) | clear_under | center});
    case ActiveModal::Help:
      return dbox({std::move(base), render_help_modal(pal) | clear_under | center});
    case ActiveModal::Sessions:
      return dbox({std::move(base), render_sessions_modal(pal) | clear_under | center});
    case ActiveModal::None:
      return base;
  }
  return base;
}

std::string TuiApp::render_offscreen_ansi(int cols, int rows, bool /*emit_kitty*/) {
  const int w = std::max(40, cols);
  const int h = std::max(16, rows);
  auto screen = Screen::Create(Dimension::Fixed(w), Dimension::Fixed(h));
  Element doc = build_ui(w, h);
  Render(screen, doc);
  return screen.ToString();
}

int TuiApp::run_interactive() {
  auto screen = ScreenInteractive::Fullscreen();
  bool quit_requested = false;

  auto root = Renderer([&]() {
    const auto dim = Terminal::Size();
    return build_ui(std::max(40, dim.dimx), std::max(16, dim.dimy));
  });

  auto app = CatchEvent(root, [&](Event ev) {
    return handle_event(ev, [&]() {
      quit_requested = true;
      screen.ExitLoopClosure()();
    });
  });

  {
    copilot_quit_requested_ = false;
    if (dao_) {
      std::string cerr;
      copilot_.start(dao_->storage_root(), "tui", session_.session_id(), 0,
                     [&screen]() { screen.PostEvent(Event::Custom); }, &cerr);
    }
    ftxui::Loop loop(&screen, app);
    bool was_busy = false;
    while (!quit_requested && !copilot_quit_requested_ && !loop.HasQuitted()) {
      const bool dirty = poll_jobs_and_telemetry();
      if (copilot_quit_requested_) {
        quit_requested = true;
        break;
      }
      const bool now_busy = jobs_.is_busy() || session_.running_or_queued_count() > 0u;
      if (dirty || now_busy || was_busy) {
        screen.PostEvent(Event::Custom);
      }
      was_busy = now_busy;
      loop.RunOnce();
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    copilot_.stop();
  }
  save_session(nullptr);
  return 0;
}

}  // namespace tui
}  // namespace tvb_gui
