// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui") — Reactive Session-Stream Workbench.
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/box.hpp>

#include "../app/job_manager.hpp"
#include "../copilot/copilot_server.hpp"
#include "../core/datatypes.hpp"
#include "../core/resource_monitor.hpp"
#include "../dao/project_dao.hpp"
#include "../workbench/session_dag.hpp"
#include "../workbench/workbench_session.hpp"
#include "soft_renderer.hpp"
#include "term_gfx.hpp"

namespace tvb_gui {
namespace tui {

struct TuiInitOptions {
  std::string storage_root;
  bool continue_latest = false;
  std::string continue_hash;
  std::string initial_file;
  std::string initial_workflow;
  std::string session_title = "TVB Session";
};

enum class HitKind {
  None = 0,
  ToggleLeftSidebar,
  ToggleRightSidebar,
  CycleBranch,
  ForkBranch,
  CycleAutoThreshold,
  ToggleAlwaysRerun,
  RunStaleAll,
  OpenQueue,
  OpenSessions,
  OpenLibrary,         // target_id = optional preselected asset gid
  RenameSession,
  OpenHelp,
  CycleTheme,
  SelectBranch,        // target_id = branch_id
  SelectCell,          // target_id = cell_id
  RunCell,             // target_id = cell_id
  ForkAfterCell,       // target_id = cell_id
  ToggleCollapseCell,  // target_id = cell_id
  DeleteCell,          // target_id = cell_id
  PrevScene,           // target_id = cell_id
  NextScene,           // target_id = cell_id
  ParamBinding,        // target_id = cell_id, param_name = port name
  ParamSlider,         // target_id = cell_id, param_name = key (or "params.<k>")
  ParamEnum,           // target_id = cell_id, param_name = key
  ParamBool,           // target_id = cell_id, param_name = key
  ParamPicker,         // target_id = cell_id, param_name = key (opens fuzzy param picker)
  ParamPickerPick,     // index = filtered entry idx inside fuzzy param picker modal
  FilePicker,          // target_id = cell_id, param_name = "path" (opens file browser modal)
  FilePickerPick,      // index = visible entry idx inside file browser modal
  NodePicker,          // target_id = cell_id, param_name = "nodes" (opens region picker modal)
  NodePickerToggle,    // index = global region idx to toggle inside node picker modal
  NodePickerPreset,    // index = preset action (0=All,1=None,2=Free,3=Left,4=Right,5=Cort,6=Subc,7=+Shown,8=Apply)
  TextInput,           // target_id = cell_id, param_name = "label"/"name"/"title"
  ModelParams,         // target_id = cell_id (opens full Model Parameter Editor modal)
  ModelParamRow,       // index = param row index inside Model Parameter Editor modal
  ComposerFocus,
  ComposerPick,        // index = suggestion idx
  QuickChipAdd,        // target_id = tool/workflow id, is_workflow = bool
  StarterCard,         // index = 0..5 (0..2 atomic bricks, 3..5 template workflows)
  SessionPick,         // target_id = session_id
  LibraryTab,          // index = 0..6 (ALL, REGM, CONN, MOSA, TS, PSE, POST)
  LibraryRow,          // target_id = asset gid, index = filtered row idx
  LibraryAction,       // index = 0:Bind, 1:NewCell, 2:Rename, 3:Jump, 4:Delete
};

struct HitTarget {
  HitKind kind = HitKind::None;
  std::string target_id;
  std::string param_name;
  int index = 0;
  int priority = 10;
  bool in_stream = false;
  bool is_workflow = false;
  bool is_nested_model_param = false;
  std::string nested_key;
  bool is_int = false;
  double min_val = 0.0;
  double max_val = 1.0;
  ftxui::Box* box = nullptr;  // pointer-stable into hit_boxes_ deque
};

class TuiApp {
 public:
  bool init(const TuiInitOptions& opts, std::string* err = nullptr);
  bool init(const std::string& storage_root, GfxMode gfx_mode = GfxMode::Auto,
            std::string* err = nullptr);
  void shutdown();

  int run_interactive();
  bool save_session(std::string* err = nullptr) const;

  // Headless FTXUI render pass into a fixed-size Screen (for tests & --self-test).
  std::string render_offscreen_ansi(int cols = 140, int rows = 42, bool emit_kitty = false);
  ftxui::Element build_ui(int cols = 140, int rows = 42);
  bool handle_event(const ftxui::Event& ev, std::function<void()> on_quit = nullptr);

  // Polls SessionDAG async completions, JobManager notices/completions, and telemetry.
  // Returns true if UI-visible state changed and the interactive loop should redraw.
  bool poll_jobs_and_telemetry();
  void refresh_project_state();
  void toast(const std::string& msg);

  // Theme & layout controls
  void set_theme(TuiTheme t) { theme_ = t; }
  void cycle_theme();
  TuiTheme theme() const { return theme_; }
  GfxMode gfx_mode() const { return GfxMode::UnicodePlots; }

  bool effective_show_left(int cols) const;
  bool effective_show_right(int cols) const;

  // Navigation & composer accessors
  void focus_cell(const std::string& cell_id);
  const std::string& focused_cell_id() const { return focused_cell_id_; }
  int focused_chip_idx() const { return focused_chip_idx_; }
  bool composer_focused() const { return composer_focused_; }
  const std::string& composer_query() const { return composer_query_; }
  bool param_picker_open() const { return show_param_picker_; }
  const std::string& param_picker_query() const { return param_picker_query_; }
  bool file_picker_open() const { return show_file_picker_; }
  const std::string& file_picker_dir() const { return file_picker_dir_; }
  bool node_picker_open() const { return show_node_picker_; }
  const std::string& node_picker_query() const { return node_picker_query_; }
  bool text_input_open() const { return show_text_input_; }
  bool model_params_open() const { return show_model_params_; }
  bool library_open() const { return show_library_; }
  const std::string& last_toast() const { return last_toast_; }

  // Mouse hit-test geometry from the latest render pass (for interactive clicks & unit tests)
  const std::vector<HitTarget>& last_hit_targets() const { return hit_targets_; }

  // Public modal & sidebar state flags
  bool show_queue = false;
  bool show_quit_confirm = false;
  bool show_help = false;
  bool show_sessions = false;
  std::optional<bool> left_sidebar_override;
  std::optional<bool> right_sidebar_override;

  // Engine accessors
  dao::ProjectDao& dao() { return *dao_; }
  app::JobManager& jobs() { return jobs_; }
  core::ResourceMonitor& monitor() { return resource_monitor_; }
  tvb::workbench::WorkbenchSession& workbench() { return workbench_; }
  tvb::workbench::SessionDAG& session() { return session_; }
  const tvb::workbench::SessionDAG& session() const { return session_; }
  const std::vector<dao::DataTypeRecord>& records() const { return project_records_; }
  const dao::ProjectRecord& active_project() const { return active_project_; }

 private:
  enum class ChipKind {
    Binding = 0,
    Slider = 1,
    Enum = 2,
    Bool = 3,
    ParamPicker = 4,
    FilePicker = 5,
    NodePicker = 6,
    TextInput = 7,
    ModelParams = 8,
  };

  struct ModelParamEditRow {
    std::string name;
    std::string doc;
    double value = 0.0;
    double default_val = 0.0;
    double lo = -10.0;
    double hi = 10.0;
  };

  struct ParamPickerEntry {
    std::string key;
    std::string description;
    double default_val = 0.0;
    double lo = 0.0;
    double hi = 1.0;
    bool is_none = false;
  };

  struct FilePickerEntry {
    std::string name;
    std::string full_path;
    std::string ext_badge;
    uint64_t size_bytes = 0;
    bool is_dir = false;
    bool is_parent = false;
  };

  struct NodePickerRegion {
    int32_t idx = 0;
    std::string label;
    int hemi = -1;       // 0=L, 1=R, -1=unknown
    int cortical = 1;    // 1=cort, 0=subcort
    std::string owner;   // other subnetwork name if already assigned
    bool selected = false;
  };

  struct CellChip {
    ChipKind kind = ChipKind::Slider;
    std::string param_name;
    std::string display_name;
    bool is_nested_model_param = false;
    std::string nested_key;
    bool is_int = false;
    double min_val = 0.0;
    double max_val = 1.0;
    std::vector<std::string> enum_choices;
    std::string datatype_filter;
  };

  struct BrainAssetCache {
    std::unordered_map<std::string, std::optional<ConnectivityData>> conn;
    std::unordered_map<std::string, std::optional<SurfaceData>> surf;
    std::unordered_map<std::string, std::optional<RegionMappingData>> rm;
    std::unordered_map<std::string, std::optional<SensorsData>> sensors;
    std::unordered_map<std::string, std::optional<TractsData>> tracts;
    std::unordered_map<std::string, std::optional<TimeSeriesData>> ts;
    std::unordered_map<std::string, std::optional<MatrixAnalysisData>> scalar;
    std::unordered_map<std::string, std::pair<std::vector<float>, std::string>> scalar_rows;

    void clear() {
      conn.clear();
      surf.clear();
      rm.clear();
      sensors.clear();
      tracts.clear();
      ts.clear();
      scalar.clear();
      scalar_rows.clear();
    }
  };

  std::unique_ptr<dao::ProjectDao> dao_;
  app::JobManager jobs_;
  core::ResourceMonitor resource_monitor_;
  tvb::workbench::WorkbenchSession workbench_;
  tvb::workbench::SessionDAG session_;

  TuiTheme theme_ = TuiTheme::PhosphorCrt;
  dao::ProjectRecord active_project_;
  std::vector<dao::DataTypeRecord> project_records_;
  std::vector<dao::SessionRecord> saved_sessions_;
  uint64_t cached_total_tvb_bytes_ = 0;

  // Reactive stream navigation & editing state
  std::string focused_cell_id_;
  int focused_chip_idx_ = -1;
  bool composer_focused_ = false;
  std::string composer_query_;
  int composer_sel_ = 0;
  int queue_sel_ = 0;
  int session_sel_ = 0;

  // Interactive fuzzy parameter picker modal (for param.space axis0_key / axis1_key)
  bool show_param_picker_ = false;
  std::string param_picker_cell_id_;
  std::string param_picker_param_name_;
  std::string param_picker_query_;
  int param_picker_sel_ = 0;
  std::vector<ParamPickerEntry> param_picker_entries_;

  // Interactive file browser / path picker modal (for data.import_file)
  bool show_file_picker_ = false;
  std::string file_picker_cell_id_;
  std::string file_picker_dir_;
  std::string file_picker_query_;
  int file_picker_sel_ = 0;
  std::vector<FilePickerEntry> file_picker_entries_;

  // Interactive multi-select region/node picker modal (for mosaic.add_subnetwork)
  bool show_node_picker_ = false;
  std::string node_picker_cell_id_;
  std::string node_picker_query_;
  int node_picker_sel_ = 0;
  std::vector<NodePickerRegion> node_picker_regions_;

  enum class TextInputMode {
    CellParam = 0,
    SessionTitle = 1,
    BranchName = 2,
    AssetTitle = 3,
  };

  enum class ActiveModal {
    None = 0,
    QuitConfirm,
    TextInput,
    ModelParams,
    FilePicker,
    NodePicker,
    ParamPicker,
    Library,
    Queue,
    Help,
    Sessions,
  };

  // Inline label/name text input modal (cell param, session title, branch name, or asset title)
  bool show_text_input_ = false;
  TextInputMode text_input_mode_ = TextInputMode::CellParam;
  std::string text_input_cell_id_;
  std::string text_input_param_name_;
  std::string text_input_asset_gid_;
  std::string text_input_title_;
  std::string text_input_buf_;
  bool text_input_replace_on_type_ = false;

  // Interactive Project Library / Asset Picker modal ([P] or clicking PROJECT DATA)
  bool show_library_ = false;
  int library_tab_ = 0;  // 0=ALL, 1=REGM, 2=CONN, 3=MOSA, 4=TS, 5=PSE, 6=POST
  std::string library_query_;
  int library_sel_ = 0;
  std::string library_confirm_delete_gid_;

  // Full neural mass Model Parameter Editor modal (for model.configure, dyn.*, mosaic.add_subnetwork)
  bool show_model_params_ = false;
  std::string model_params_cell_id_;
  std::string model_params_model_name_;
  std::string model_params_dict_key_ = "params";  // "params" or "model_params"
  int model_params_sel_ = 0;
  std::string model_params_num_buf_;
  std::vector<ModelParamEditRow> model_params_rows_;

  // Scroll & responsive layout tracking
  int last_render_cols_ = 140;
  int last_render_rows_ = 42;
  bool manual_scroll_active_ = false;
  float manual_scroll_rel_ = 1.0f;
  ftxui::Box stream_viewport_box_;

  // Mouse hit-testing & live slider drag state
  std::deque<ftxui::Box> hit_boxes_;
  std::vector<HitTarget> hit_targets_;
  bool dragging_slider_ = false;
  HitTarget dragging_target_;
  ftxui::Box dragging_box_;

  // Lightweight GID caches (avoids SQLite/HDF5 reads per frame)
  mutable BrainAssetCache brain_cache_;
  copilot::CopilotServer copilot_;
  bool copilot_quit_requested_ = false;
  mutable std::unordered_map<std::string, std::vector<ParamPickerEntry>> sweep_params_cache_;

  // Telemetry & polling state
  std::chrono::steady_clock::time_point last_telemetry_redraw_{};
  bool last_polled_busy_ = false;
  std::string last_toast_ =
      "READY — Press [a] or [/] to add tools/workflows, click chips to scrub, [?] for help";

  // Hit-test & modal helpers
  void clear_hit_state();
  ActiveModal active_modal() const;
  int modal_width(int desired) const;
  int modal_max_vis(int cap = 12) const;
  ftxui::Element make_hit(ftxui::Element el, HitTarget target);
  const HitTarget* find_hit_at(int x, int y, bool modal_only) const;

  // Chip & parameter manipulation helpers
  std::vector<CellChip> chips_for_cell(const tvb::workbench::SessionCell& cell) const;
  double read_slider_value(const tvb::workbench::SessionCell& cell, const CellChip& chip) const;
  void write_slider_value(const std::string& cell_id, const CellChip& chip, double raw_val);
  void nudge_slider_chip(const std::string& cell_id, const CellChip& chip, int dir);
  void cycle_binding_chip(const std::string& cell_id, const CellChip& chip, int dir = 1);
  void cycle_enum_chip(const std::string& cell_id, const CellChip& chip, int dir = 1);
  void toggle_bool_chip(const std::string& cell_id, const CellChip& chip);
  void open_param_picker(const std::string& cell_id, const std::string& param_name);
  void apply_param_picker_selection(const ParamPickerEntry& entry);
  std::vector<ParamPickerEntry> discover_available_params_for_cell(
      const tvb::workbench::SessionCell& cell, bool include_none, bool allow_dao = true) const;
  std::vector<ParamPickerEntry> filtered_param_picker_entries() const;
  std::string resolve_display_param_key(const tvb::workbench::SessionCell& cell,
                                        const std::string& param_name) const;
  void open_file_picker(const std::string& cell_id, const std::string& start_dir = "");
  void refresh_file_picker_entries();
  std::vector<FilePickerEntry> filtered_file_picker_entries() const;
  void activate_file_picker_entry(const FilePickerEntry& entry);
  void submit_file_picker_path(const std::string& raw_path);
  void open_node_picker(const std::string& cell_id);
  std::vector<int> filtered_node_picker_indices() const;
  void apply_node_picker_preset(int preset_id);
  void apply_node_picker_selection();
  std::string resolve_display_node_summary(const tvb::workbench::SessionCell& cell) const;
  void open_text_input(const std::string& cell_id, const std::string& param_name,
                       const std::string& title);
  void open_session_rename();
  void open_branch_rename();
  void open_asset_rename(const dao::DataTypeRecord& rec);
  void commit_text_input();
  void open_library(const std::string& preselect_gid = "");
  std::vector<dao::DataTypeRecord> filtered_library_records() const;
  void library_bind_selected();
  void library_new_cell_from_selected();
  void library_rename_selected();
  void library_jump_selected();
  void library_delete_selected();
  std::string resolve_active_model_name(const tvb::workbench::SessionCell& cell) const;
  void open_model_params_editor(const std::string& cell_id);
  bool commit_model_param_row(int row_idx, double new_val);
  void activate_chip(const std::string& cell_id, const CellChip& chip, int dir = 1);
  void scrub_slider_at_x(const HitTarget& target, const ftxui::Box& box, int mx);

  // Actions
  void close_all_modals();
  void ensure_valid_focus();
  void step_cell_focus(int delta);
  void cycle_auto_threshold();
  void toggle_always_rerun();
  void cycle_active_branch();
  void fork_after_cell(const std::string& after_id);
  void delete_focused_or_cell(const std::string& cell_id);
  void insert_suggested_item(const tvb::workbench::SuggestedItem& item);
  void launch_starter_card(int idx);
  void switch_to_session(const std::string& session_id);
  void dispatch_hit(const HitTarget& hit, std::function<void()> on_quit);
  bool handle_mouse_event(const ftxui::Event& ev, std::function<void()> on_quit);

  // Rendering helpers
  std::string format_binding_label(const std::string& target,
                                   const std::string& datatype_filter = "") const;
  std::string format_elapsed_short(double ms) const;
  ftxui::Element render_top_bar(const TuiPalette& pal, int cols);
  ftxui::Element render_left_sidebar(const TuiPalette& pal);
  ftxui::Element render_cell_card(const tvb::workbench::SessionCell& cell,
                                  bool is_focused, const TuiPalette& pal,
                                  int avail_rows);
  ftxui::Element render_viz_brain_cell(const tvb::workbench::SessionCell& cell,
                                       const TuiPalette& pal, int plot_rows) const;
  ftxui::Element render_empty_welcome(const TuiPalette& pal);
  ftxui::Element render_composer_dock(const TuiPalette& pal);
  ftxui::Element render_center_stage(const TuiPalette& pal, int rows);
  ftxui::Element render_right_sidebar(const TuiPalette& pal);
  ftxui::Element render_bottom_bar(const TuiPalette& pal);
  ftxui::Element render_queue_modal(const TuiPalette& pal);
  ftxui::Element render_quit_confirm_modal(const TuiPalette& pal);
  ftxui::Element render_help_modal(const TuiPalette& pal);
  ftxui::Element render_sessions_modal(const TuiPalette& pal);
  ftxui::Element render_param_picker_modal(const TuiPalette& pal);
  ftxui::Element render_file_picker_modal(const TuiPalette& pal);
  ftxui::Element render_node_picker_modal(const TuiPalette& pal);
  ftxui::Element render_text_input_modal(const TuiPalette& pal);
  ftxui::Element render_model_params_modal(const TuiPalette& pal);
  ftxui::Element render_library_modal(const TuiPalette& pal);
};

}  // namespace tui
}  // namespace tvb_gui
