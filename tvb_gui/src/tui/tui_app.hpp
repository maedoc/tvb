// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>

#include "../app/job_manager.hpp"
#include "../core/datatypes.hpp"
#include "../core/resource_monitor.hpp"
#include "../dao/project_dao.hpp"
#include "../workbench/workbench_session.hpp"
#include "../io/data_downloader.hpp"
#include "soft_renderer.hpp"
#include "term_gfx.hpp"

namespace tvb_gui {
namespace tui {

struct TuiTutorialState {
  bool open = false;
  int mission_idx = 0;
  int step_idx = 0;
  std::array<uint32_t, 4> completed_masks{};
  int xp = 0;
};

class TuiApp {
 public:
  enum class TreeGroupMode { Flat = 0, BySubject = 1, ByType = 2, ByTag = 3 };

  bool init(const std::string& storage_root, GfxMode gfx_mode = GfxMode::Auto,
            std::string* err = nullptr);
  void shutdown();

  int run_interactive();

  // Headless FTXUI render pass into a fixed-size Screen (for unit tests & --self-test).
  std::string render_offscreen_ansi(int cols = 140, int rows = 42, bool emit_kitty = false);
  ftxui::Element build_ui(bool emit_kitty_stdout = true);
  bool handle_event(const ftxui::Event& ev, std::function<void()> on_quit = nullptr);

  // Core operations
  // Returns true if any UI-visible state changed (job completion/progress, notices,
  // telemetry refresh, or playback tick) and the interactive loop should redraw.
  bool poll_jobs_and_telemetry();
  void refresh_project_state();
  void select_and_load_gid(const std::string& gid);
  void generate_synthetic_test_kit();
  void focus_subject(const std::string& subj);
  uint64_t estimate_loaded_cache_bytes() const;
  uint64_t purge_inactive_ram_cache();
  std::vector<std::string> resolve_cohort_timeseries_gids() const;
  std::vector<int> visible_tree_order() const;
  void toast(const std::string& msg);

  // State controls
  void set_workspace(int ws);
  int active_workspace() const { return active_ws_; }
  void set_theme(TuiTheme t) { theme_ = t; }
  void cycle_theme();
  void set_gfx_mode(GfxMode m);
  void cycle_gfx_mode();
  GfxMode gfx_mode() const { return gfx_mode_; }
  const TuiTutorialState& tutorial() const { return tutorial_; }
  TuiTutorialState& tutorial_mut() { return tutorial_; }

  bool show_telemetry = false;
  bool show_queue = false;
  bool show_quit_confirm = false;
  bool show_help = false;
  bool show_palette = false;
  int data_subtab = 0;       // 0=Catalog&Import, 1=Projects&CohortMatrix, 2=ProvenanceDAG
  int sbi_stage = 0;         // 0..3
  bool sbi_forest_view = false;
  int viz_layout = 0;        // 0=Split 3D+2D, 1=Full 3D, 2=Full 2D

  dao::ProjectDao& dao() { return *dao_; }
  app::JobManager& jobs() { return jobs_; }
  core::ResourceMonitor& monitor() { return resource_monitor_; }
  const std::vector<dao::DataTypeRecord>& records() const { return project_records_; }
  const dao::ProjectRecord& active_project() const { return active_project_; }

 private:
  std::unique_ptr<dao::ProjectDao> dao_;
  app::JobManager jobs_;
  core::ResourceMonitor resource_monitor_;
  TermGfxPresenter gfx_;

  TuiTheme theme_ = TuiTheme::PhosphorCrt;
  GfxMode gfx_mode_ = GfxMode::UnicodePlots;
  int active_ws_ = 0;  // 0=Data, 1=Mosaic, 2=Sweep, 3=Sbi, 4=Analyze, 5=Viz
  TreeGroupMode tree_group_mode_ = TreeGroupMode::Flat;

  std::vector<dao::ProjectRecord> projects_;
  std::vector<dao::ProjectSummary> project_summaries_;
  dao::ProjectRecord active_project_;
  std::vector<dao::DataTypeRecord> project_records_;
  std::vector<dao::ProvenanceEdge> provenance_edges_;
  std::vector<io::CatalogDataset> catalog_items_;
  uint64_t cached_total_tvb_bytes_ = 0;

  std::string selected_gid_;
  int selected_tree_idx_ = 0;
  std::string yanked_gid_;
  std::string yanked_type_;
  std::string yanked_title_;
  std::unordered_set<std::string> marked_gids_;
  std::string active_subject_;

  // Loaded active datatypes
  std::optional<ConnectivityData> active_conn_;
  std::optional<SurfaceData> active_surf_;
  std::optional<RegionMappingData> active_rm_;
  std::optional<SensorsData> active_sensors_;
  std::optional<ProjectionMatrixData> active_proj_;
  std::optional<VolumeMriData> active_vol_;
  std::optional<TractsData> active_tracts_;
  std::optional<TimeSeriesData> active_ts_;
  std::optional<MosaicConfigData> editing_mosaic_;
  std::optional<SimulationBankData> active_bank_;
  std::optional<AmortizedPosteriorData> active_posterior_;
  std::optional<PosteriorCalibrationData> active_calibration_;
  std::optional<PosteriorResultData> active_posterior_result_;
  std::optional<MatrixAnalysisData> active_analysis_;
  std::optional<PseSweepGroupData> active_pse_;

  // Workspace parameters
  int sweep_metric_idx_ = 4;  // rms
  int sweep_steps_ = 4;
  int sbi_est_idx_ = 2;       // NSF
  int64_t sbi_n_sims_ = 64;
  int sbi_epochs_ = 20;
  int sbi_forest_dim_ = 0;
  int analyzer_idx_ = 0;
  int analysis_slice_idx_ = 0;
  int ts_ch_offset_ = 0;

  // Thin Workbench view state (bound to dao_ + active_project_ + jobs_)
  tvb::workbench::WorkbenchSession workbench_;
  bool wb_view_active_ = false;
  int wb_workflow_idx_ = 0;
  int wb_scene_idx_ = 0;
  tvb::workbench::WorkflowResult wb_last_result_;

  SoftBrainCamera brain_cam_;
  std::chrono::steady_clock::time_point last_anim_tick_{};
  std::chrono::steady_clock::time_point last_telemetry_redraw_{};
  bool last_polled_busy_ = false;
  RgbCanvas primary_canvas_;
  RgbCanvas secondary_canvas_;
  std::unordered_map<std::string, PosteriorResultData> forest_cache_;

  TuiTutorialState tutorial_;
  std::string last_toast_ = "READY — PRESS [F8] FOR MISSIONS, [:] FOR COMMANDS, [?] FOR KEYS";
  std::string confirm_delete_gid_;

  // Text prompt modes (filter / import / palette)
  enum class PromptMode { None = 0, TreeFilter, ImportPath, CommandPalette };
  PromptMode prompt_mode_ = PromptMode::None;
  std::string prompt_buf_;
  std::string tree_filter_;
  int palette_sel_ = 0;
  int queue_sel_ = 0;

  // Helpers
  void close_all_modals(bool clear_prompt = true);
  const dao::DataTypeRecord* find_cached_record(const std::string& gid) const;
  std::string tree_group_key(const dao::DataTypeRecord& r) const;
  void sync_selected_tree_idx();
  void tick_tutorial();
  int tutorial_target_ws() const;
  void run_tutorial_auto_step();
  void trigger_primary_run();
  void trigger_batch_action();
  void run_single_sim();
  void run_sweep();
  void run_sbi_stage();
  void run_single_analyzer();
  void open_workbench_bifurcation();
  void run_selected_workbench_workflow(int wf_idx);
  void execute_palette_command(int idx);

  struct PaletteEntry {
    std::string group;
    std::string title;
    std::string hint;
    std::function<void()> fn;
  };
  std::vector<PaletteEntry> filtered_palette_entries();

  ftxui::Element render_top_hud(const TuiPalette& pal);
  ftxui::Element render_left_dock(const TuiPalette& pal);
  ftxui::Element render_workspace_data(const TuiPalette& pal);
  ftxui::Element render_workspace_mosaic(const TuiPalette& pal, bool emit_kitty);
  ftxui::Element render_workspace_sweep(const TuiPalette& pal, bool emit_kitty);
  ftxui::Element render_workspace_sbi(const TuiPalette& pal, bool emit_kitty);
  ftxui::Element render_workspace_analyze(const TuiPalette& pal, bool emit_kitty);
  ftxui::Element render_workspace_viz(const TuiPalette& pal, bool emit_kitty);
  ftxui::Element render_telemetry_modal(const TuiPalette& pal);
  ftxui::Element render_queue_modal(const TuiPalette& pal);
  ftxui::Element render_quit_confirm_modal(const TuiPalette& pal);
  ftxui::Element render_tutorial_modal(const TuiPalette& pal);
  ftxui::Element render_palette_modal(const TuiPalette& pal);
  ftxui::Element render_help_modal(const TuiPalette& pal);
  ftxui::Element render_bottom_bar(const TuiPalette& pal);
};

}  // namespace tui
}  // namespace tvb_gui
