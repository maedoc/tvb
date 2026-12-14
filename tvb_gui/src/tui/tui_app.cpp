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
#include <filesystem>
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
  return "ANLZ";
}

std::string trunc_str(const std::string& s, size_t max_len) {
  if (s.size() <= max_len) return s;
  if (max_len <= 1) return s.substr(0, max_len);
  return s.substr(0, max_len - 1) + "\xE2\x80\xA6";  // …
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
  for (const auto& entry : builtin_model_catalog()) {
    if (entry.name == model_name) {
      for (const auto& pm : entry.params) {
        if (pm.name == param_name) return &pm;
      }
      break;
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

void TuiApp::close_all_modals() {
  show_quit_confirm = false;
  show_queue = false;
  show_help = false;
  show_sessions = false;
}

void TuiApp::refresh_project_state() {
  if (!dao_) return;
  workbench_.bind_project(dao_.get(), active_project_.id, &jobs_);
  session_.bind(&workbench_, dao_.get(), active_project_.id, &jobs_);
  project_records_ = dao_->list_datatypes(active_project_.id);
  saved_sessions_ = dao_->list_sessions(active_project_.id);
  cached_total_tvb_bytes_ = dao_->total_tracked_disk_bytes();
}

bool TuiApp::poll_jobs_and_telemetry() {
  bool dirty = false;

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

  // 1. Input DatatypeRef bindings first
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

  // 3. ToolSpec interactive controls (Sliders, Enums, Bools)
  for (const auto& p : spec->params) {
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
      chips.push_back(std::move(ch));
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
    session_.set_cell_param(cell_id, chip.param_name, iv);
    refresh_project_state();
    return;
  }
  // Round float cleanly to avoid floating noise
  const double span = chip.max_val - chip.min_val;
  const double prec = (span <= 2.0) ? 1000.0 : (span <= 50.0 ? 100.0 : 10.0);
  clamped = std::round(clamped * prec) / prec;
  clamped = std::clamp(clamped, chip.min_val, chip.max_val);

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
  const std::string cur =
      (cell->params.is_object() && cell->params.contains(chip.param_name) &&
       cell->params[chip.param_name].is_string())
          ? cell->params[chip.param_name].get<std::string>()
          : chip.enum_choices.front();
  int idx = 0;
  for (int i = 0; i < static_cast<int>(chip.enum_choices.size()); ++i) {
    if (chip.enum_choices[static_cast<size_t>(i)] == cur) {
      idx = i;
      break;
    }
  }
  const int n = static_cast<int>(chip.enum_choices.size());
  const int next = (idx + dir + n) % n;
  session_.set_cell_param(cell_id, chip.param_name, chip.enum_choices[static_cast<size_t>(next)]);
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
  if (session_.remove_cell(cell_id)) {
    ensure_valid_focus();
    toast("Deleted cell " + cell_id);
  } else {
    toast("Cannot delete " + cell_id + " (owned by shared parent branch prefix)");
  }
}

void TuiApp::insert_suggested_item(const tvb::workbench::SuggestedItem& item) {
  if (item.is_workflow) {
    const auto ids = session_.add_workflow(item.id, focused_cell_id_, /*auto_run=*/true);
    if (!ids.empty()) {
      focused_cell_id_ = ids.back();
      focused_chip_idx_ = -1;
      manual_scroll_active_ = false;
      refresh_project_state();
      toast("Expanded workflow " + item.id + " (" + std::to_string(ids.size()) + " cells)");
    }
  } else {
    const std::string cid = session_.add_cell(item.id, json::object(), focused_cell_id_, /*auto_run=*/true);
    if (!cid.empty()) {
      // Explicitly added cells run immediately (queued in background for heavy tools,
      // while future parameter edits obey the <threshold_ms auto-rerun policy).
      if (const auto* added = session_.find_cell(cid)) {
        if (added->state == tvb::workbench::CellState::Pending) {
          session_.run_cell(cid, /*cascade_downstream=*/false);
        }
      }
      focused_cell_id_ = cid;
      focused_chip_idx_ = -1;
      manual_scroll_active_ = false;
      refresh_project_state();
      toast("Added " + cid + ": " + item.id);
    }
  }
}

void TuiApp::launch_starter_card(int idx) {
  if (idx == 0) {
    auto ids = session_.add_workflow("workflow.mpr_bifurcation_map", "", /*auto_run=*/true);
    if (!ids.empty()) focused_cell_id_ = ids.front();
    toast("Launched MPR Bifurcation Map (3 reactive cells)");
  } else if (idx == 1) {
    const std::string c1 = session_.add_cell("data.create_synthetic_kit", json::object(), "", true);
    const std::string c2 = session_.add_cell("viz.brain", json::object(), c1, true);
    focused_cell_id_ = c2.empty() ? c1 : c2;
    toast("Created Synthetic Brain Kit + Live 2D Braille Brain");
  } else if (idx == 2) {
    bool has_mosaic = false;
    for (const auto& r : project_records_) {
      if (tvb::workbench::datatype_matches_filter(r.type, "MosaicConfig")) {
        has_mosaic = true;
        break;
      }
    }
    std::string prev;
    if (!has_mosaic) {
      prev = session_.add_cell("data.create_synthetic_kit", json::object(), "", true);
    }
    auto ids = session_.add_workflow("workflow.simulate_and_analyze", prev, /*auto_run=*/true);
    if (!ids.empty()) focused_cell_id_ = ids.front();
    else if (!prev.empty()) focused_cell_id_ = prev;
    toast("Expanded Simulate & Analyze pipeline — press [R] or click [▶Run] for queued steps");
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
    focused_cell_id_.clear();
    focused_chip_idx_ = -1;
    manual_scroll_active_ = false;
    show_sessions = false;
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
    case HitKind::OpenQueue:
      show_queue = !show_queue;
      break;
    case HitKind::OpenSessions:
      refresh_project_state();
      show_sessions = !show_sessions;
      session_sel_ = 0;
      break;
    case HitKind::OpenHelp:
      show_help = !show_help;
      break;
    case HitKind::CycleTheme:
      cycle_theme();
      break;
    case HitKind::SelectBranch:
      if (session_.switch_branch(hit.target_id)) {
        ensure_valid_focus();
        toast("Switched branch: " + hit.target_id);
      }
      break;
    case HitKind::SelectCell:
      focus_cell(hit.target_id);
      composer_focused_ = false;
      break;
    case HitKind::RunCell:
      focus_cell(hit.target_id);
      session_.run_cell(hit.target_id, /*cascade_downstream=*/true, /*force_sync=*/false);
      refresh_project_state();
      toast("Running " + hit.target_id);
      break;
    case HitKind::ForkAfterCell:
      focus_cell(hit.target_id);
      fork_after_cell(hit.target_id);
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
      focus_cell(hit.target_id);
      if (const auto* c = session_.find_cell(hit.target_id)) {
        const auto chips = chips_for_cell(*c);
        for (int i = 0; i < static_cast<int>(chips.size()); ++i) {
          if (chips[static_cast<size_t>(i)].param_name == hit.param_name) {
            focused_chip_idx_ = i;
            cycle_binding_chip(hit.target_id, chips[static_cast<size_t>(i)], +1);
            break;
          }
        }
      }
      break;
    }
    case HitKind::ParamSlider:
      focus_cell(hit.target_id);
      if (const auto* c = session_.find_cell(hit.target_id)) {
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
      focus_cell(hit.target_id);
      if (const auto* c = session_.find_cell(hit.target_id)) {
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
      focus_cell(hit.target_id);
      if (const auto* c = session_.find_cell(hit.target_id)) {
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
    case HitKind::ComposerFocus:
      composer_focused_ = true;
      composer_sel_ = 0;
      break;
    case HitKind::ComposerPick: {
      const auto suggs = session_.suggest_next(focused_cell_id_, composer_query_);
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
  }
}

bool TuiApp::handle_mouse_event(const ftxui::Event& ev, std::function<void()> on_quit) {
  ftxui::Event ev_copy = ev;
  auto m = ev_copy.mouse();
  const bool modal_open = show_quit_confirm || show_queue || show_help || show_sessions;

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
    if (modal_open) return true;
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

  // 1. Modal isolation (Priority: QuitConfirm > Queue > Help > Sessions)
  if (show_quit_confirm) {
    if (ev == Event::Character('y') || ev == Event::Character('Y') || ev == Event::Return) {
      jobs_.cancel_all();
      save_session(nullptr);
      show_quit_confirm = false;
      if (on_quit) on_quit();
      return true;
    }
    if (ev == Event::Character('n') || ev == Event::Character('N') || ev == Event::Escape) {
      show_quit_confirm = false;
      toast("Quit cancelled — jobs still running");
      return true;
    }
    return true;
  }

  if (show_queue) {
    const auto q = jobs_.queue_snapshot();
    const int qn = static_cast<int>(q.queued.size());
    if (ev == Event::Character('Q') || ev == Event::F9 || ev == Event::Escape) {
      show_queue = false;
      return true;
    }
    if ((ev == Event::Character('j') || ev == Event::ArrowDown) && qn > 0) {
      queue_sel_ = std::min(qn - 1, queue_sel_ + 1);
      return true;
    }
    if ((ev == Event::Character('k') || ev == Event::ArrowUp) && qn > 0) {
      queue_sel_ = std::max(0, queue_sel_ - 1);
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

  if (show_help) {
    if (ev == Event::Character('?') || ev == Event::Escape || ev == Event::Character('q')) {
      show_help = false;
    }
    return true;
  }

  if (show_sessions) {
    const int sn = static_cast<int>(saved_sessions_.size());
    if (ev == Event::Escape || ev == Event::Character('S')) {
      show_sessions = false;
      return true;
    }
    if ((ev == Event::Character('j') || ev == Event::ArrowDown) && sn > 0) {
      session_sel_ = std::min(sn - 1, session_sel_ + 1);
      return true;
    }
    if ((ev == Event::Character('k') || ev == Event::ArrowUp) && sn > 0) {
      session_sel_ = std::max(0, session_sel_ - 1);
      return true;
    }
    if (ev == Event::Return && sn > 0) {
      const int idx = std::clamp(session_sel_, 0, sn - 1);
      switch_to_session(saved_sessions_[static_cast<size_t>(idx)].id);
      return true;
    }
    return true;
  }

  // 2. Composer Insert Mode
  if (composer_focused_) {
    const auto suggs = session_.suggest_next(focused_cell_id_, composer_query_);
    const int n_vis = std::min<int>(6, static_cast<int>(suggs.size()));
    if (ev == Event::Escape) {
      composer_focused_ = false;
      composer_query_.clear();
      composer_sel_ = 0;
      return true;
    }
    if (ev == Event::ArrowUp && n_vis > 0) {
      composer_sel_ = (composer_sel_ - 1 + n_vis) % n_vis;
      return true;
    }
    if ((ev == Event::ArrowDown || ev == Event::Tab) && n_vis > 0) {
      composer_sel_ = (composer_sel_ + 1) % n_vis;
      return true;
    }
    if (ev == Event::Backspace) {
      if (!composer_query_.empty()) composer_query_.pop_back();
      composer_sel_ = 0;
      return true;
    }
    if (ev == Event::Return) {
      if (n_vis > 0) {
        const int pick = std::clamp(composer_sel_, 0, n_vis - 1);
        insert_suggested_item(suggs[static_cast<size_t>(pick)]);
      }
      composer_focused_ = false;
      composer_query_.clear();
      composer_sel_ = 0;
      return true;
    }
    if (ev.is_character()) {
      const std::string& ch = ev.character();
      if (ch.size() == 1u && static_cast<unsigned char>(ch[0]) >= 32u) {
        composer_query_ += ch;
        composer_sel_ = 0;
        return true;
      }
    }
    return true;
  }

  // 3. Normal Mode (Vim-like, ZERO Fn keys required)
  if (ev == Event::Character('q')) {
    if (jobs_.is_busy() || session_.running_or_queued_count() > 0u) {
      show_quit_confirm = true;
      return true;
    }
    save_session(nullptr);
    if (on_quit) on_quit();
    return true;
  }
  if (ev == Event::Character('Q') || ev == Event::F9) {
    show_queue = !show_queue;
    return true;
  }
  if (ev == Event::Character('?')) {
    show_help = !show_help;
    return true;
  }
  if (ev == Event::Character('S')) {
    refresh_project_state();
    show_sessions = !show_sessions;
    session_sel_ = 0;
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

  // Empty-state quick-start cards [1]/[2]/[3]
  if (session_.active_branch_cells().empty()) {
    if (ev == Event::Character('1')) { launch_starter_card(0); return true; }
    if (ev == Event::Character('2')) { launch_starter_card(1); return true; }
    if (ev == Event::Character('3')) { launch_starter_card(2); return true; }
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
        return trunc_str(r.title.empty() ? short_badge(r.type) : r.title, 10);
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

  // Brand + clickable session hash
  Element brand = text(" TVB ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
  Element sess_pill = make_hit(
      text(" #" + session_.session_id() + " ") | color(fg_c(pal.secondary)),
      HitTarget{HitKind::OpenSessions, {}, {}, 0, 10, false});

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

  Elements left_items = {
      brand, sess_pill, btn_l, text(" "), btn_branch, text(" "), btn_fork,
      text(" "), btn_auto, text(" "), btn_always,
  };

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

  // 3. PROJECT DATA (N)
  top_rows.push_back(text("PROJECT DATA (" + std::to_string(project_records_.size()) + ")") |
                     bold | color(fg_c(pal.secondary)));
  if (project_records_.empty()) {
    top_rows.push_back(text("  (no datatypes)") | color(fg_c(pal.text_dim)));
  } else {
    const size_t max_show = std::min<size_t>(project_records_.size(), 10u);
    for (size_t i = 0; i < max_show; ++i) {
      const auto& r = project_records_[project_records_.size() - 1u - i];
      const std::string bdg = "[" + short_badge(r.type) + "] ";
      top_rows.push_back(hbox({
          text(bdg) | color(fg_c(pal.secondary)),
          text(trunc_str(r.title, 15)) | color(fg_c(pal.text)),
      }));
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
  sc.ts = load_cached(brain_cache_.ts, ts_gid, [&](const std::string& g) { return dao_->load_timeseries(g); });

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

  // 2. Smart Parameter & Input Binding Chips (up to 6 primary chips wrapped onto 1-2 lines)
  const auto chips = chips_for_cell(cell);
  if (!chips.empty()) {
    Elements row1, row2;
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
        const std::string cur =
            (cell.params.is_object() && cell.params.contains(ch.param_name) &&
             cell.params[ch.param_name].is_string())
                ? cell.params[ch.param_name].get<std::string>()
                : (ch.enum_choices.empty() ? "" : ch.enum_choices.front());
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
      } else {
        if (!row2.empty()) row2.push_back(text(" "));
        row2.push_back(std::move(chip_el));
      }
    }
    if (!row1.empty()) card_rows.push_back(hbox(std::move(row1)));
    if (!row2.empty()) card_rows.push_back(hbox(std::move(row2)));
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
      card_rows.push_back(
          make_plot2d_scene_element(sc, pal, 28, plot_rows) | size(HEIGHT, EQUAL, plot_rows));

      if (cell.scenes.size() > 1u) {
        Element btn_prev = make_hit(
            text("[\xE2\x97\x80]") | color(fg_c(pal.secondary)),
            HitTarget{HitKind::PrevScene, cell.id, {}, 0, 10, true});
        Element btn_next = make_hit(
            text("[\xE2\x96\xB6]") | color(fg_c(pal.secondary)),
            HitTarget{HitKind::NextScene, cell.id, {}, 0, 10, true});
        card_rows.push_back(hbox({
            btn_prev,
            text(" Scene " + std::to_string(idx + 1) + "/" + std::to_string(cell.scenes.size()) +
                 "  " + sc.title + " ") | color(fg_c(pal.text_dim)),
            btn_next,
        }));
      }

      if (!sc.markers.empty()) {
        const size_t nm = std::min<size_t>(sc.markers.size(), 3u);
        for (size_t mi = 0; mi < nm; ++mi) {
          const auto& mk = sc.markers[mi];
          std::string mline = " \xE2\x97\x86 " + mk.label;
          if (!mk.detail.empty()) mline += ": " + mk.detail;
          card_rows.push_back(text(mline) | color(fg_c(pal.secondary)));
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
                          const std::string& desc) {
    Element box_el;
    if (horizontal_cards) {
      box_el = vbox({
                   text(num + " " + title) | bold | color(fg_c(pal.accent)),
                   paragraph(desc) | color(fg_c(pal.text_dim)),
               }) |
               borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel)) | flex;
    } else {
      box_el = hbox({
                   text(" " + num + " " + title) | bold | color(fg_c(pal.accent)),
                   text("  \xE2\x80\x94  " + desc) | color(fg_c(pal.text_dim)) | flex_shrink,
                   filler(),
               }) |
               borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_panel));
    }
    return make_hit(std::move(box_el), HitTarget{HitKind::StarterCard, {}, {}, idx, 10, false});
  };

  Element cards_el;
  if (horizontal_cards) {
    cards_el = hbox({
        make_starter(0, "[1]", "MPR Bifurcation Map",
                     "Phase portrait + 1D S-curve + 2D Fold/Cusp"),
        text(" "),
        make_starter(1, "[2]", "Synthetic Brain Kit",
                     "16-region brain kit + live Braille 2D projection"),
        text(" "),
        make_starter(2, "[3]", "Simulate & Analyze",
                     "Mosaic simulation -> FC + Fourier PSD + MSE"),
    });
  } else {
    cards_el = vbox({
        make_starter(0, "[1]", "MPR Bifurcation Map",
                     "Phase portrait + 1D S-curve + 2D Fold/Cusp"),
        make_starter(1, "[2]", "Synthetic Brain Kit",
                     "16-region brain kit + live Braille 2D projection"),
        make_starter(2, "[3]", "Simulate & Analyze",
                     "Mosaic simulation -> FC + Fourier PSD + MSE"),
    });
  }

  return vbox({
      filler(),
      vbox({
          text(" THE VIRTUAL BRAIN — REACTIVE SESSION WORKBENCH ") | bold |
              color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent)) | hcenter,
          text(""),
          paragraph("Build interactive neuroscience pipelines cell-by-cell. Fast cells (<1s) "
                    "re-run live as you scrub parameter chips; heavier jobs mark STALE until "
                    "you press [R] or toggle [ALWAYS RERUN]. Press [f] to fork branches and "
                    "[a] or [/] to search 23 tools & 6 workflows.") |
              color(fg_c(pal.text)) | hcenter,
          text(""),
          text("QUICK-START TEMPLATES (click or press 1 / 2 / 3):") | bold |
              color(fg_c(pal.secondary)) | hcenter,
          std::move(cards_el),
      }) | borderStyled(ROUNDED, fg_c(pal.border)) | bgcolor(fg_c(pal.bg_dark)),
      filler(),
  }) | flex;
}

Element TuiApp::render_composer_dock(const TuiPalette& pal) {
  Elements dock;

  if (composer_focused_) {
    const auto suggs = session_.suggest_next(focused_cell_id_, composer_query_);
    const int n_vis = std::min<int>(6, static_cast<int>(suggs.size()));
    composer_sel_ = (n_vis > 0) ? std::clamp(composer_sel_, 0, n_vis - 1) : 0;

    Elements drop_rows;
    if (n_vis == 0) {
      drop_rows.push_back(text("  (no matching tools or workflows)") | color(fg_c(pal.text_dim)));
    } else {
      for (int i = 0; i < n_vis; ++i) {
        const auto& s = suggs[static_cast<size_t>(i)];
        const bool sel = (i == composer_sel_);
        const std::string tag = s.is_workflow ? "[FLOW]" : "[TOOL]";
        Elements parts = {
            text(tag + " ") | bold | color(fg_c(s.is_workflow ? pal.warn : pal.secondary)),
            text(s.id) | bold,
            text(" — " + trunc_str(s.title, 28)) | color(fg_c(sel ? pal.bg_dark : pal.text_dim)),
            filler(),
        };
        if (s.type_compatible && !s.matched_input_hint.empty()) {
          parts.push_back(text(" \xE2\x9C\x93 " + s.matched_input_hint) |
                          color(fg_c(sel ? pal.bg_dark : pal.accent)));
        }
        Element row = hbox(std::move(parts));
        if (sel) row = row | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
        else row = row | color(fg_c(pal.text));
        drop_rows.push_back(make_hit(std::move(row), HitTarget{HitKind::ComposerPick, s.id, {}, i, 25, false}));
      }
    }

    dock.push_back(vbox(std::move(drop_rows)) | borderStyled(ROUNDED, fg_c(pal.accent)) |
                   bgcolor(fg_c(pal.bg_panel)));

    Element input_line = hbox({
        text(" > ") | bold | color(fg_c(pal.accent)),
        text(composer_query_ + "\xE2\x96\x88") | bold | color(fg_c(pal.text)),
        filler(),
        text(" [Enter:Insert \xE2\x86\x91\xE2\x86\x93:Select Esc:Cancel] ") |
            color(fg_c(pal.text_dim)),
    }) | borderStyled(ROUNDED, fg_c(pal.accent)) | bgcolor(fg_c(pal.bg_panel));
    dock.push_back(std::move(input_line));
  } else {
    // 1-line typed next-step quick-chips
    const auto suggs = session_.suggest_next(focused_cell_id_, "");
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
    if (!cell->output_gids.empty() || !cell->scenes.empty()) {
      top_rows.push_back(separator() | color(fg_c(pal.border)));
      top_rows.push_back(text("OUTPUTS (" + std::to_string(cell->output_gids.size()) +
                              " data, " + std::to_string(cell->scenes.size()) + " plot)") |
                         bold | color(fg_c(pal.secondary)));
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
  Element mode_pill = composer_focused_
      ? (text(" INSERT ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.warn)))
      : (text(" NORMAL ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent)));

  return hbox({
      std::move(mode_pill),
      text(" " + last_toast_ + " ") | color(fg_c(pal.text)) | flex_shrink,
      filler(),
      text(" j/k:Cell Tab/hl:Chip a:Add f:Fork R:RunStale A:Auto Q:Queue ?Help q:Quit ") |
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
    for (int i = 0; i < std::min(qn, 8); ++i) {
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
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 82);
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
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 72);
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
                 text("  f / b / z / d      : Fork branch / Cycle branch / Fold cell / Delete cell"),
                 text("  [ / ] / A / !      : Toggle Left/Right sidebars / Auto threshold / ALWAYS RERUN"),
                 text("  Q / S / T / ? / q  : Work Queue / Sessions / Theme / Help / Quit"),
                 separator(),
                 text("MOUSE CONTROLS") | bold | color(fg_c(pal.secondary)),
                 text("  Click pills/buttons: Toggle sidebars, branch, auto-rerun, Run Stale, cell actions"),
                 text("  Drag slider chips  : Smoothly scrub parameters (live re-run or STALE)"),
                 text("  Scroll wheel       : Nudge hovered slider chip or scroll cell stream"),
                 separator(),
                 text("Press [?] or [Esc] to close.") | color(fg_c(pal.accent)),
             })) |
         bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 86);
}

Element TuiApp::render_sessions_modal(const TuiPalette& pal) {
  Elements rows;
  const int sn = static_cast<int>(saved_sessions_.size());
  session_sel_ = (sn > 0) ? std::clamp(session_sel_, 0, sn - 1) : 0;

  if (saved_sessions_.empty()) {
    rows.push_back(text("  (no saved sessions yet)") | color(fg_c(pal.text_dim)));
  } else {
    const int n_vis = std::min(sn, 12);
    for (int i = 0; i < n_vis; ++i) {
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
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 80);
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

  if (show_quit_confirm) return dbox({std::move(base), render_quit_confirm_modal(pal) | clear_under | center});
  if (show_queue) return dbox({std::move(base), render_queue_modal(pal) | clear_under | center});
  if (show_help) return dbox({std::move(base), render_help_modal(pal) | clear_under | center});
  if (show_sessions) return dbox({std::move(base), render_sessions_modal(pal) | clear_under | center});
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
    ftxui::Loop loop(&screen, app);
    bool was_busy = false;
    while (!quit_requested && !loop.HasQuitted()) {
      const bool dirty = poll_jobs_and_telemetry();
      const bool now_busy = jobs_.is_busy() || session_.running_or_queued_count() > 0u;
      if (dirty || now_busy || was_busy) {
        screen.PostEvent(Event::Custom);
      }
      was_busy = now_busy;
      loop.RunOnce();
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
  }
  save_session(nullptr);
  return 0;
}

}  // namespace tui
}  // namespace tvb_gui
