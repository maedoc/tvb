// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../core/datatypes.hpp"
#include "../core/resource_monitor.hpp"
#include "../copilot/copilot_server.hpp"
#include "../dao/project_dao.hpp"
#include "../io/data_downloader.hpp"
#include "../ui/command_palette.hpp"
#include "../ui/keymap.hpp"
#include "../ui/tutorial.hpp"
#include "../viz/gl_viewport.hpp"
#include "../viz/plots_2d.hpp"
#include "../workbench/session_dag.hpp"
#include "../workbench/workbench_session.hpp"
#include "job_manager.hpp"

namespace tvb_gui {
namespace app {

struct SweepUiState {
  std::string mosaic_gid;
  std::vector<SweepTargetInfo> pinned_targets;
  std::vector<std::array<double, 3>> axis_ranges;  // [lo, hi, n_steps]
  int simd_width = 0;  // 0 = auto (ISA-aware)
  int n_threads = 0;   // 0 = auto
  int metric_x = 0;
  int metric_y = 1;
  int metric_color = 4;  // rms
  int metric_size = 1;   // std
  std::string active_pse_gid;
};

struct PriorPinItem {
  SweepTargetInfo target;
  int kind_idx = 0;  // 0=BoxUniform, 1=Normal, 2=TruncatedNormal, 3=LogNormal, 4=Gamma
  double p0 = 0.0;
  double p1 = 1.0;
  double p2 = 0.0;
  double p3 = 1.0;
};

struct SbiUiState {
  // Stage 1: Prior + Summary Features + MC SimulationBank
  std::string mosaic_gid;
  std::vector<PriorPinItem> prior_pins;
  int64_t n_sims = 128;
  uint64_t mc_seed = 42u;
  double burn_in_ms = 100.0;
  bool feat_mean = true;
  bool feat_std = true;
  bool feat_rms = true;
  bool feat_kurtosis = false;
  bool feat_avg_power = true;
  bool feat_fc_summary = false;
  bool feat_fcd_summary = false;
  bool feat_kuramoto = false;

  // Stage 2: CDE Training
  std::string bank_gid;
  int est_kind_idx = 2;  // 0=MDN, 1=MAF, 2=NSF, 3=AttnMAF
  int hidden_w = 32;
  int n_blocks = 3;
  int n_bins = 8;
  int ensemble_size = 1;
  int n_epochs = 40;
  float lr = 1e-3f;

  // Stage 3: Calibration
  std::string post_gid;
  std::string cal_bank_gid;
  int n_cal = 24;
  int n_post_samples = 150;

  // Stage 4: Inference
  std::string obs_ts_gid;
  std::vector<double> obs_x;
  std::vector<double> ground_truth_theta;
  int inf_samples = 600;
  int subtab = 0;  // 0=Prior&MC, 1=TrainCDE, 2=Calibrate, 3=Infer&Subspace
};

struct ToastBanner {
  uint64_t id = 0;
  NoticeSeverity severity = NoticeSeverity::Info;
  std::string title;
  std::string body;
  std::chrono::steady_clock::time_point created_at;
  double lifetime_s = 5.5;
};

struct AppContext {
  std::unique_ptr<dao::ProjectDao> dao;
  std::vector<dao::ProjectRecord> projects;
  dao::ProjectRecord active_project;
  std::vector<dao::DataTypeRecord> project_records;
  std::vector<dao::ProvenanceEdge> provenance_edges;
  std::vector<io::CatalogDataset> catalog_items;

  JobManager jobs;
  tvb::workbench::WorkbenchSession workbench;
  tvb::workbench::SessionDAG session;
  std::string focused_cell_id;
  std::string scroll_to_cell_id;
  std::vector<dao::SessionRecord> saved_sessions;
  bool show_left_sidebar = true;
  bool show_right_sidebar = true;
  bool show_sessions_popup = false;
  bool focus_composer_requested = false;

  ui::WorkspaceId active_workspace = ui::WorkspaceId::Data;
  bool request_layout_rebuild = true;
  bool paste_yanked_this_frame = false;

  std::string selected_gid;
  int selected_tree_idx = -1;
  std::string yanked_gid;
  std::string yanked_type;
  std::string yanked_title;

  std::optional<ConnectivityData> active_conn;
  std::optional<SurfaceData> active_surf;
  std::optional<RegionMappingData> active_rm;
  std::optional<SensorsData> active_sensors;
  std::optional<ProjectionMatrixData> active_proj;
  std::optional<VolumeMriData> active_vol;
  std::optional<TractsData> active_tracts;
  std::optional<TimeSeriesData> active_ts;
  std::optional<TimeSeriesData> overlay_ts_b;
  std::optional<TimeSeriesData> overlay_ts_c;
  std::optional<MosaicConfigData> editing_mosaic;
  std::optional<SimulationBankData> active_bank;
  std::optional<AmortizedPosteriorData> active_posterior;
  std::optional<PosteriorCalibrationData> active_calibration;
  std::optional<PosteriorResultData> active_posterior_result;
  std::optional<MatrixAnalysisData> active_analysis;
  std::optional<PseSweepGroupData> active_pse;
  std::unordered_map<std::string, PosteriorResultData> forest_cache;

  int active_subnet_idx = 0;
  SweepUiState sweep_ui;
  SbiUiState sbi_ui;

  enum class TreeGroupMode { Flat = 0, BySubject = 1, ByType = 2, ByTag = 3 };
  TreeGroupMode tree_group_mode = TreeGroupMode::Flat;
  int data_subtab = 0;
  std::unordered_set<std::string> marked_gids;
  std::string active_subject;
  std::vector<dao::ProjectSummary> project_summaries;
  core::ResourceMonitor resource_monitor;
  uint64_t cached_total_tvb_bytes = 0;
  bool show_telemetry_panel = false;
  bool show_queue_panel = false;
  bool desktop_notifications_enabled = true;
  bool interactive_gui = false;
  uint64_t next_toast_id = 1;
  std::vector<ToastBanner> toast_banners;
  ui::TutorialState tutorial;

  viz::GlViewport gl_viewport;
  viz::TimeSeriesPlotState ts_plot;
  viz::ConnectivityPlotState conn_plot;
  viz::PhasePlaneState phase_plane;
  viz::NiftiSliceState nifti_plot;

  std::string last_toast = "READY";
  std::vector<std::string> log_lines;

  void toast(const std::string& msg);
  void push_toast_banner(NoticeSeverity sev, const std::string& title,
                         const std::string& body, double lifetime_s = 5.5);
  void refresh_project_state();
  void switch_project(const dao::ProjectRecord& proj);
  void select_and_load_gid(const std::string& gid);
  void generate_synthetic_test_kit();
  void pin_to_sweep(const SweepTargetInfo& st);
  void pin_to_prior(const SweepTargetInfo& st);
  uint64_t estimate_loaded_cache_bytes() const;
  uint64_t purge_inactive_ram_cache();
  std::vector<std::string> resolve_cohort_timeseries_gids() const;
  void focus_subject(const std::string& subj);

  // Unified drop target accepting BOTH mouse DragDrop ("TVB_GID") & keyboard [p] yank-paste.
  bool accept_gid_slot(const char* slot_label,
                       const std::vector<std::string>& allowed_types,
                       std::string& inout_gid);
};

struct StudioInitOptions {
  std::string storage_root;
  bool continue_latest = false;
  std::string continue_hash;
  std::string initial_file;
  std::string initial_workflow;
  std::string session_title = "TVB Desktop Session";
};

class StudioApp {
 public:
  bool init(const StudioInitOptions& opts, std::string* err = nullptr);
  bool init(const std::string& storage_root, std::string* err = nullptr);
  void shutdown();

  AppContext& context() { return ctx_; }
  const AppContext& context() const { return ctx_; }
  bool save_session(std::string* err = nullptr) const;
  bool has_active_work() const;
  void handle_dropped_file(const std::string& path);
  void render_frame();

  void set_interactive_gui(bool enabled) { ctx_.interactive_gui = enabled; }
  void request_quit();
  bool should_quit() const { return should_quit_; }
  bool is_quit_modal_open() const { return show_quit_modal_; }

  // Called right after ImGui_ImplOpenGL3_RenderDrawData and before SDL_GL_SwapWindow
  // so tvb-mcp can capture exact rendered OpenGL screenshots safely.
  void capture_pending_gl_snapshot(int fb_w, int fb_h, bool from_fbo = false);

  // Triggered by main loop / headless self-test to switch programmatically.
  void set_workspace(ui::WorkspaceId ws);

 private:
  struct PendingSnapshot {
    std::shared_ptr<copilot::DeferredReply> deferred;
    std::string output_path;
  };
  AppContext ctx_;
  copilot::CopilotServer copilot_;
  std::optional<PendingSnapshot> pending_snapshot_;
  ui::CommandPalette cmd_palette_;
  bool show_help_modal_ = false;
  bool show_quit_modal_ = false;
  bool should_quit_ = false;
  char tree_filter_buf_[64]{};
  unsigned int dock_id_ = 0;
  bool dock_built_[6]{};

  void render_top_hud();
  void render_left_project_tree();
  void render_bottom_status_bar();
  void build_workspace_dock_layout(ui::WorkspaceId ws, unsigned int dockspace_id);
  std::vector<ui::PaletteCommand> build_palette_commands();
  void trigger_active_workspace_run();
};

}  // namespace app
}  // namespace tvb_gui
