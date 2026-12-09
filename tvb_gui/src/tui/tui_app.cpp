// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-TUI ("tvb-tui").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "tui_app.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <thread>

#include <ftxui/component/component.hpp>
#include <ftxui/component/screen_interactive.hpp>
#include <ftxui/dom/canvas.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/color.hpp>
#include <ftxui/screen/screen.hpp>
#include <nlohmann/json.hpp>

#include "../analyzers/native_analyzers.hpp"
#include "../io/importers.hpp"
#include "tvb_features.hpp"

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
  if (t.find("TimeSeries") != std::string::npos) return "TS  ";
  if (t.find("MosaicNetwork") != std::string::npos) return "MOSA";
  if (t.find("SimulationBank") != std::string::npos) return "BANK";
  if (t.find("AmortizedPosterior") != std::string::npos) return "POST";
  if (t.find("Calibration") != std::string::npos) return "CALB";
  if (t.find("PosteriorResult") != std::string::npos) return "RES ";
  if (t.find("DataTypeGroup") != std::string::npos) return "PSE ";
  if (t.find("StructuralMRI") != std::string::npos) return "MRI ";
  return "ANLZ";
}

std::string stepped_bar_str(double frac01, int segs = 16) {
  const double f = std::clamp(frac01, 0.0, 1.0);
  const int lit = static_cast<int>(std::round(f * segs));
  std::string out = "[";
  for (int i = 0; i < segs; ++i) out += (i < lit) ? "\xE2\x96\x88" : "\xE2\x96\x91";
  out += "]";
  return out;
}

bool contains_icase(const std::string& hay, const std::string& needle) {
  if (needle.empty()) return true;
  auto it = std::search(hay.begin(), hay.end(), needle.begin(), needle.end(), [](char a, char b) {
    return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
  });
  return it != hay.end();
}

const char* pilot_rank(int xp) {
  if (xp >= 1200) return "VIRTUAL BRAIN ACE";
  if (xp >= 700) return "ARCHITECT";
  if (xp >= 300) return "OPERATOR";
  return "CADET";
}

struct MissionStepDef {
  const char* title;
  const char* objective;
  const char* hint;
  int target_ws;  // -1 = any
};

struct MissionDef {
  const char* code;
  const char* title;
  int n_steps;
  const MissionStepDef* steps;
};

constexpr MissionStepDef kM1[4] = {
    {"Acquire Brain Kit", "Load or generate a Connectome + Surface in F1:DATA.", "Press [K] for offline Brain Kit or [D] for Starter Pack", 0},
    {"Inspect Mosaic Subnets", "Switch to F2:MOSAIC and cycle model [M] or coupling [+/-].", "Press [F2] (or Shift+2)", 1},
    {"Launch Brain Simulation", "Simulate Mosaic into a TimeSeriesRegion dataset.", "Press [r] in F2:MOSAIC", 1},
    {"3D Brain & Osc Studio", "Inspect 3D Surface/Connectome & traces in F6:VIZ.", "Press [F6], orbit [WASD], mode [v], animate [Space]", 5},
};
constexpr MissionStepDef kM2[3] = {
    {"Yank a Datatype GID", "Select Mosaic/Connectivity in tree and yank its GID.", "Navigate [j/k] and press [y]", -1},
    {"Open Sweep Workspace", "Open F3:SWEEP and inspect pre-flight RAM/Disk budget.", "Press [F3] (or Shift+3)", 2},
    {"Run SIMD Grid Sweep", "Launch multi-lane SweepRunner & view Isocline Heatmap.", "Press [r] in F3:SWEEP", 2},
};
constexpr MissionStepDef kM3[4] = {
    {"Monte Carlo Prior Bank", "Run Stage 1 MC Bank in F4:SBI/CDE.", "Press [F4], Stage [1], press [r]", 3},
    {"Train Neural Posterior", "Fit NSF/MDN/MAF AmortizedPosterior in Stage 2.", "Press [2], cycle estimator [e], press [r]", 3},
    {"SBC Coverage Calibration", "Verify calibration coverage & KS p-values in Stage 3.", "Press [3], press [r]", 3},
    {"Corner Plot & Subspace", "Sample posterior and view D x D Corner Pair-Plot.", "Press [4], press [r]", 3},
};
constexpr MissionStepDef kM4[4] = {
    {"Generate Multi-Subj Cohort", "Create >= 3 subjects in F1:DATA Cohort Matrix.", "Press [C] to generate 4-subject synthetic cohort", 0},
    {"Group Tree & Mark Cohort", "Group BY SUBJECT [g] and mark items [m].", "Press [g] -> SUBJ and [m] to mark datasets", -1},
    {"Batch Cohort FC + Mean", "Run Batch Analyzer in F5:ANALYZE to produce COHORT_MEAN.", "Press [F5] and press [b] for Batch Cohort FC", 4},
    {"Cohort SBI Forest Plot", "Batch-infer >= 2 subjects in F4 Stage 4 & view Forest Plot.", "Press [F4], Stage [4], press [b] then [v]", 3},
};

constexpr MissionDef kMissions[4] = {
    {"M01", "FIRST CONTACT — BRAIN & MOSAIC", 4, kM1},
    {"M02", "TRACKER PARAMETER SWEEP (PSE)", 3, kM2},
    {"M03", "AMORTIZED SBI / CDE COCKPIT", 4, kM3},
    {"M04", "COHORT & MULTI-SUBJECT SCALE", 4, kM4},
};

int count_bits(uint32_t mask, int n) {
  int c = 0;
  for (int i = 0; i < n; ++i) c += ((mask & (1u << i)) != 0u) ? 1 : 0;
  return c;
}

}  // namespace

void TuiApp::toast(const std::string& msg) {
  last_toast_ = msg;
}

bool TuiApp::init(const std::string& storage_root, GfxMode gfx_mode, std::string* err) {
  dao_ = std::make_unique<dao::ProjectDao>(storage_root);
  if (!dao_->open(err)) return false;
  active_project_ = dao_->ensure_default_project();
  dao_->scan_and_sync_project_folder(active_project_.id);
  gfx_mode_ = (gfx_mode == GfxMode::Auto) ? detect_best_gfx_mode() : gfx_mode;
  refresh_project_state();
  resource_monitor_.force_sample(estimate_loaded_cache_bytes(), 0ULL,
                                 cached_total_tvb_bytes_, dao_->storage_root());
  return true;
}

void TuiApp::shutdown() {
  jobs_.cancel_all();
  jobs_.wait();
  gfx_.clear_all_kitty_images(true);
  if (dao_) dao_->close();
}

void TuiApp::set_workspace(int ws) {
  active_ws_ = std::clamp(ws, 0, 5);
}

void TuiApp::cycle_theme() {
  theme_ = static_cast<TuiTheme>((static_cast<int>(theme_) + 1) % 4);
  toast(std::string("Theme: ") + get_tui_palette(theme_).name);
}

void TuiApp::set_gfx_mode(GfxMode m) {
  const GfxMode eff = (m == GfxMode::Auto) ? detect_best_gfx_mode() : m;
  if (gfx_mode_ != eff) {
    gfx_.clear_all_kitty_images(false);
    gfx_mode_ = eff;
  }
}

void TuiApp::cycle_gfx_mode() {
  static constexpr GfxMode kCycle[4] = {
      GfxMode::KittyUnicode, GfxMode::HalfBlock, GfxMode::Braille, GfxMode::KittyDirect};
  int cur = 0;
  for (int i = 0; i < 4; ++i) {
    if (kCycle[i] == gfx_mode_) { cur = i; break; }
  }
  gfx_.clear_all_kitty_images(true);
  gfx_mode_ = kCycle[(cur + 1) % 4];
  toast(std::string("Graphics backend: ") + gfx_mode_name(gfx_mode_));
}

void TuiApp::refresh_project_state() {
  if (!dao_) return;
  projects_ = dao_->list_projects();
  project_summaries_ = dao_->list_project_summaries();
  project_records_ = dao_->list_datatypes(active_project_.id);
  provenance_edges_ = dao_->get_provenance_edges(active_project_.id);
  cached_total_tvb_bytes_ = dao_->total_tracked_disk_bytes();
  catalog_items_ = io::list_catalog_with_cache_status(dao_->storage_root());

  std::unordered_set<std::string> valid;
  for (const auto& r : project_records_) valid.insert(r.gid);
  for (auto it = marked_gids_.begin(); it != marked_gids_.end();) {
    if (valid.find(*it) == valid.end()) it = marked_gids_.erase(it);
    else ++it;
  }
  if (project_records_.empty()) {
    selected_tree_idx_ = 0;
    selected_gid_.clear();
  } else {
    selected_tree_idx_ = std::clamp(selected_tree_idx_, 0, static_cast<int>(project_records_.size()) - 1);
    if (selected_gid_.empty() || valid.find(selected_gid_) == valid.end()) {
      select_and_load_gid(project_records_[static_cast<size_t>(selected_tree_idx_)].gid);
    }
  }
}

void TuiApp::select_and_load_gid(const std::string& gid) {
  if (!dao_ || gid.empty()) return;
  selected_gid_ = gid;
  auto rec = dao_->find_record(gid);
  if (!rec) return;

  const std::string& t = rec->type;
  if (t.find("Connectivity") != std::string::npos) {
    if (auto dt = dao_->load_connectivity(gid)) active_conn_ = *dt;
  } else if (t.find("Surface") != std::string::npos) {
    if (auto dt = dao_->load_surface(gid)) active_surf_ = *dt;
  } else if (t.find("RegionMapping") != std::string::npos) {
    if (auto dt = dao_->load_region_mapping(gid)) active_rm_ = *dt;
  } else if (t.find("Sensors") != std::string::npos) {
    if (auto dt = dao_->load_sensors(gid)) active_sensors_ = *dt;
  } else if (t.find("Projection") != std::string::npos) {
    if (auto dt = dao_->load_projection(gid)) active_proj_ = *dt;
  } else if (t.find("StructuralMRI") != std::string::npos) {
    if (auto dt = dao_->load_volume(gid)) active_vol_ = *dt;
  } else if (t.find("Tracts") != std::string::npos) {
    if (auto dt = dao_->load_tracts(gid)) active_tracts_ = *dt;
  } else if (t.find("TimeSeries") != std::string::npos) {
    if (auto dt = dao_->load_timeseries(gid)) active_ts_ = *dt;
  } else if (t.find("MosaicNetwork") != std::string::npos) {
    if (auto dt = dao_->load_mosaic(gid)) editing_mosaic_ = *dt;
  } else if (t.find("SimulationBank") != std::string::npos) {
    if (auto dt = dao_->load_simulation_bank(gid)) active_bank_ = *dt;
  } else if (t.find("AmortizedPosterior") != std::string::npos) {
    if (auto dt = dao_->load_posterior(gid)) active_posterior_ = *dt;
  } else if (t.find("Calibration") != std::string::npos) {
    if (auto dt = dao_->load_calibration(gid)) active_calibration_ = *dt;
  } else if (t.find("PosteriorResult") != std::string::npos) {
    if (auto dt = dao_->load_posterior_result(gid)) active_posterior_result_ = *dt;
  } else if (t.find("DataTypeGroup") != std::string::npos) {
    if (auto dt = dao_->load_pse_group(gid)) active_pse_ = *dt;
  } else {
    if (auto dt = dao_->load_matrix_analysis(gid)) active_analysis_ = *dt;
  }
}

void TuiApp::generate_synthetic_test_kit() {
  if (!dao_) return;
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

  auto mosaic = MosaicConfigData::make_default_for_connectivity(conn, "Generic2dOscillator");
  mosaic.simulation_length_ms = 80.0;

  const int64_t op_id = dao_->register_operation(active_project_.id, "SyntheticTestKit");
  dao_->store_connectivity(active_project_.id, conn, op_id);
  dao_->store_surface(active_project_.id, surf, op_id);
  dao_->store_region_mapping(active_project_.id, rm, op_id, {conn.gid.str(), surf.gid.str()});
  dao_->store_sensors(active_project_.id, sens, op_id);
  dao_->store_mosaic(active_project_.id, mosaic, &conn, op_id, {conn.gid.str()});

  active_conn_ = conn;
  active_surf_ = surf;
  active_rm_ = rm;
  active_sensors_ = sens;
  editing_mosaic_ = mosaic;
  refresh_project_state();
  toast("Generated Synthetic 8-Region Brain Kit + Default Mosaic.");
}

void TuiApp::focus_subject(const std::string& subj) {
  active_subject_ = subj;
  if (subj.empty()) {
    toast("Cleared subject focus.");
    return;
  }
  for (const auto& r : project_records_) {
    if (r.subject != subj) continue;
    if (r.type.find("Connectivity") != std::string::npos ||
        r.type.find("MosaicNetwork") != std::string::npos ||
        r.type.find("TimeSeries") != std::string::npos ||
        r.type.find("PosteriorResult") != std::string::npos) {
      select_and_load_gid(r.gid);
    }
  }
  toast("Focused subject: " + subj);
}

uint64_t TuiApp::estimate_loaded_cache_bytes() const {
  uint64_t b = 0;
  if (active_conn_) b += (active_conn_->weights.size() + active_conn_->tract_lengths.size()) * sizeof(double);
  if (active_surf_) b += active_surf_->vertices.size() * sizeof(double) + active_surf_->triangles.size() * sizeof(int64_t);
  if (active_rm_) b += active_rm_->array_data.size() * sizeof(int64_t);
  if (active_proj_) b += active_proj_->projection_data.size() * sizeof(double);
  if (active_vol_) b += active_vol_->voxels.size() * sizeof(float);
  if (active_ts_) b += active_ts_->data.size() * sizeof(float);
  if (active_bank_) b += (active_bank_->theta.size() + active_bank_->features.size()) * sizeof(float);
  if (active_posterior_) b += active_posterior_->tvbn_blob.size();
  if (active_posterior_result_) b += active_posterior_result_->samples.size() * sizeof(double);
  if (active_analysis_) b += active_analysis_->array_data.size() * sizeof(double);
  if (active_pse_) b += active_pse_->metric_values.size() * sizeof(double);
  return b;
}

uint64_t TuiApp::purge_inactive_ram_cache() {
  const uint64_t before = estimate_loaded_cache_bytes();
  auto clr = [&](auto& opt) { if (opt && opt->gid.str() != selected_gid_) opt.reset(); };
  clr(active_conn_); clr(active_surf_); clr(active_rm_); clr(active_sensors_);
  clr(active_proj_); clr(active_vol_); clr(active_tracts_); clr(active_ts_);
  clr(active_bank_); clr(active_calibration_); clr(active_posterior_result_);
  clr(active_analysis_); clr(active_pse_);
  forest_cache_.clear();
  const uint64_t after = estimate_loaded_cache_bytes();
  const uint64_t freed = (before > after) ? (before - after) : 0ULL;
  toast("Purged inactive RAM cache (" + core::format_bytes(freed) + " freed).");
  return freed;
}

std::vector<std::string> TuiApp::resolve_cohort_timeseries_gids() const {
  std::vector<std::string> out;
  for (const auto& r : project_records_) {
    if (r.type.find("TimeSeries") != std::string::npos &&
        marked_gids_.find(r.gid) != marked_gids_.end()) {
      out.push_back(r.gid);
    }
  }
  if (!out.empty()) return out;
  if (!active_subject_.empty()) {
    for (const auto& r : project_records_) {
      if (r.type.find("TimeSeries") != std::string::npos && r.subject == active_subject_) {
        out.push_back(r.gid);
      }
    }
    if (!out.empty()) return out;
  }
  for (const auto& r : project_records_) {
    if (r.type.find("TimeSeries") != std::string::npos) out.push_back(r.gid);
  }
  return out;
}

void TuiApp::poll_jobs_and_telemetry() {
  auto done = jobs_.poll_completed();
  for (const auto& ev : done) {
    toast(ev.message);
    refresh_project_state();
    if (ev.success && !ev.created_gids.empty()) {
      select_and_load_gid(ev.created_gids.back());
    }
  }
  auto notices = jobs_.poll_notices();
  for (const auto& n : notices) {
    if (!n.body.empty()) {
      toast(n.title + ": " + n.body);
    } else if (!n.title.empty()) {
      toast(n.title);
    }
  }
  if (show_quit_confirm && !jobs_.is_busy()) {
    show_quit_confirm = false;
  }
  uint64_t proj_disk = 0;
  for (const auto& r : project_records_) {
    if (!r.is_linked && r.disk_size > 0) proj_disk += static_cast<uint64_t>(r.disk_size);
  }
  resource_monitor_.tick(estimate_loaded_cache_bytes(), proj_disk,
                         cached_total_tvb_bytes_, dao_ ? dao_->storage_root() : "");
  if (brain_cam_.playing && active_ts_ && active_ts_->shape[0] > 1) {
    brain_cam_.scrub_time_idx = (brain_cam_.scrub_time_idx + 1) % static_cast<int>(active_ts_->shape[0]);
  }
  tick_tutorial();
}

void TuiApp::tick_tutorial() {
  tutorial_.mission_idx = std::clamp(tutorial_.mission_idx, 0, 3);
  const auto& mis = kMissions[tutorial_.mission_idx];
  tutorial_.step_idx = std::clamp(tutorial_.step_idx, 0, mis.n_steps - 1);

  auto check = [&](int m, int s) -> bool {
    if (m == 0) {
      if (s == 0) return active_conn_.has_value();
      if (s == 1) return active_ws_ == 1 && editing_mosaic_.has_value();
      if (s == 2) return active_ts_.has_value();
      if (s == 3) return active_ws_ == 5 && active_ts_.has_value();
    } else if (m == 1) {
      if (s == 0) return !yanked_gid_.empty();
      if (s == 1) return active_ws_ == 2;
      if (s == 2) return active_pse_.has_value();
    } else if (m == 2) {
      if (s == 0) return active_bank_.has_value();
      if (s == 1) return active_posterior_.has_value();
      if (s == 2) return active_calibration_.has_value();
      if (s == 3) return active_posterior_result_.has_value();
    } else if (m == 3) {
      if (s == 0) {
        std::set<std::string> subjs;
        for (const auto& r : project_records_) {
          if (!r.subject.empty() && r.subject != "John Doe") subjs.insert(r.subject);
        }
        return subjs.size() >= 3u;
      }
      if (s == 1) return tree_group_mode_ == TreeGroupMode::BySubject || !marked_gids_.empty();
      if (s == 2) {
        for (const auto& r : project_records_) {
          if (r.subject == "COHORT_MEAN" || r.title.find("CohortMean_") != std::string::npos) return true;
        }
        return false;
      }
      if (s == 3) {
        std::set<std::string> psub;
        for (const auto& r : project_records_) {
          if (r.type.find("PosteriorResult") != std::string::npos) psub.insert(r.subject);
        }
        return psub.size() >= 2u;
      }
    }
    return false;
  };

  bool adv = false;
  for (int m = 0; m < 4; ++m) {
    for (int s = 0; s < kMissions[m].n_steps; ++s) {
      const uint32_t bit = 1u << s;
      if ((tutorial_.completed_masks[static_cast<size_t>(m)] & bit) == 0u && check(m, s)) {
        tutorial_.completed_masks[static_cast<size_t>(m)] |= bit;
        tutorial_.xp += 100;
        if (m == tutorial_.mission_idx && s == tutorial_.step_idx) adv = true;
        if (tutorial_.open) {
          toast(std::string("MISSION COMPLETE [+100 XP]: ") + kMissions[m].steps[s].title);
        }
      }
    }
  }
  if (adv && tutorial_.step_idx + 1 < mis.n_steps) ++tutorial_.step_idx;
}

int TuiApp::tutorial_target_ws() const {
  if (!tutorial_.open) return -1;
  const int m = std::clamp(tutorial_.mission_idx, 0, 3);
  const int s = std::clamp(tutorial_.step_idx, 0, kMissions[m].n_steps - 1);
  if ((tutorial_.completed_masks[static_cast<size_t>(m)] & (1u << s)) != 0u) return -1;
  return kMissions[m].steps[s].target_ws;
}

void TuiApp::run_tutorial_auto_step() {
  if (jobs_.is_busy()) {
    toast("Wait for active job to complete.");
    return;
  }
  const int m = std::clamp(tutorial_.mission_idx, 0, 3);
  const int s = std::clamp(tutorial_.step_idx, 0, kMissions[m].n_steps - 1);
  if (m == 0) {
    if (s == 0) { set_workspace(0); generate_synthetic_test_kit(); }
    else if (s == 1) { if (!active_conn_) generate_synthetic_test_kit(); set_workspace(1); }
    else if (s == 2) { if (!active_conn_) generate_synthetic_test_kit(); set_workspace(1); run_single_sim(); }
    else if (s == 3) { set_workspace(5); }
  } else if (m == 1) {
    if (s == 0) {
      if (project_records_.empty()) generate_synthetic_test_kit();
      if (!project_records_.empty()) {
        const auto& r = project_records_.back();
        yanked_gid_ = r.gid; yanked_type_ = r.type; yanked_title_ = r.title;
        toast("Auto-yanked: " + r.title);
      }
    } else if (s == 1) { set_workspace(2); }
    else if (s == 2) { if (!active_conn_) generate_synthetic_test_kit(); set_workspace(2); run_sweep(); }
  } else if (m == 2) {
    if (!active_conn_) generate_synthetic_test_kit();
    set_workspace(3);
    sbi_stage = s;
    run_sbi_stage();
  } else if (m == 3) {
    if (s == 0) {
      set_workspace(0); data_subtab = 1;
      jobs_.launch_synthetic_cohort_generation(*dao_, active_project_.id, 4, "");
    } else if (s == 1) {
      tree_group_mode_ = TreeGroupMode::BySubject;
      for (const auto& r : project_records_) {
        if (r.type.find("TimeSeries") != std::string::npos) marked_gids_.insert(r.gid);
      }
      toast("Grouped BY SUBJECT and marked cohort TimeSeries.");
    } else if (s == 2) {
      set_workspace(4);
      trigger_batch_action();
    } else if (s == 3) {
      set_workspace(3); sbi_stage = 3;
      trigger_batch_action();
    }
  }
}

void TuiApp::run_single_sim() {
  if (!active_conn_ || !editing_mosaic_) {
    toast("Need Connectivity + Mosaic (press K for Synthetic Brain Kit).");
    return;
  }
  jobs_.launch_single_simulation(
      *dao_, active_project_.id, *editing_mosaic_, *active_conn_,
      active_surf_ ? &(*active_surf_) : nullptr,
      active_rm_ ? &(*active_rm_) : nullptr,
      active_proj_ ? &(*active_proj_) : nullptr,
      active_sensors_ ? &(*active_sensors_) : nullptr,
      {editing_mosaic_->gid.str(), active_conn_->gid.str()});
}

void TuiApp::run_sweep() {
  if (!active_conn_ || !editing_mosaic_) {
    toast("Need Connectivity + Mosaic for SIMD Sweep.");
    return;
  }
  const auto avail = editing_mosaic_->available_sweep_params();
  if (avail.size() < 3) return;
  app::SweepJobSpec sw;
  sw.mosaic = *editing_mosaic_;
  sw.conn = *active_conn_;
  sw.axis_targets = {avail[0], avail[2]};
  const int n = std::clamp(sweep_steps_, 2, 16);
  PseSweepAxis ax0{avail[0].key, {}}, ax1{avail[2].key, {}};
  for (int i = 0; i < n; ++i) {
    ax0.values.push_back(0.05 + 0.20 * static_cast<double>(i) / static_cast<double>(n - 1));
    ax1.values.push_back(0.0005 + 0.008 * static_cast<double>(i) / static_cast<double>(n - 1));
  }
  sw.axes = {ax0, ax1};
  sw.inputs = {sw.mosaic.gid.str(), sw.conn.gid.str()};
  jobs_.launch_parameter_sweep(*dao_, active_project_.id, std::move(sw));
}

void TuiApp::run_sbi_stage() {
  if (sbi_stage == 0) {
    if (!active_conn_ || !editing_mosaic_) { toast("Need Mosaic + Connectivity."); return; }
    const auto avail = editing_mosaic_->available_sweep_params();
    if (avail.size() < 3) return;
    app::MonteCarloJobSpec mc;
    mc.mosaic = *editing_mosaic_;
    mc.conn = *active_conn_;
    mc.prior.dims = {
        tvb::infer::PriorSpec1D::box_uniform(0.04, 0.25, avail[0].key),
        tvb::infer::PriorSpec1D::box_uniform(0.0005, 0.01, avail[2].key),
    };
    mc.targets = {
        {avail[0].target, avail[0].target_idx, avail[0].param_idx, avail[0].node_idx, avail[0].stim_idx},
        {avail[2].target, avail[2].target_idx, avail[2].param_idx, avail[2].node_idx, avail[2].stim_idx},
    };
    mc.param_names = {avail[0].key, avail[2].key};
    mc.feature_names = {"mean", "std", "rms", "average_power"};
    mc.prior_spec_json = app::serialize_product_prior_json(mc.prior);
    mc.burn_in_ms = 10.0;
    mc.n_sims = std::max<int64_t>(24, sbi_n_sims_);
    mc.inputs = {mc.mosaic.gid.str(), mc.conn.gid.str()};
    jobs_.launch_monte_carlo_bank(*dao_, active_project_.id, std::move(mc));
  } else if (sbi_stage == 1) {
    if (!active_bank_) { toast("Run Stage 1 MC Bank first."); return; }
    const tvb::cde::CdeKind kinds[4] = {
        tvb::cde::CdeKind::MDN, tvb::cde::CdeKind::MAF,
        tvb::cde::CdeKind::NSF, tvb::cde::CdeKind::AttnMAF};
    const char* knames[4] = {"MDN", "MAF", "NSF", "AttnMAF"};
    const int ki = std::clamp(sbi_est_idx_, 0, 3);
    app::TrainPosteriorJobSpec tp;
    tp.bank = *active_bank_;
    tp.cde_kind = kinds[ki];
    tp.estimator_name = knames[ki];
    tp.est_params.hidden_dims = {24, 24};
    tp.est_params.n_blocks = 2;
    tp.est_params.ensemble_size = 1;
    if (tp.cde_kind == tvb::cde::CdeKind::AttnMAF) {
      tp.est_params.seq_len = 1;
      tp.est_params.token_dim = static_cast<int>(tp.bank.feature_dim);
    }
    tp.train_cfg.hidden_dims = {24, 24};
    tp.train_cfg.n_epochs = std::max(8, sbi_epochs_);
    tp.train_cfg.batch_size = 16;
    tp.inputs = {tp.bank.gid.str()};
    jobs_.launch_cde_training(*dao_, active_project_.id, std::move(tp));
  } else if (sbi_stage == 2) {
    if (!active_posterior_ || !active_bank_) { toast("Need Posterior + Bank."); return; }
    app::CalibrationJobSpec cal;
    cal.posterior = *active_posterior_;
    cal.heldout_or_bank = *active_bank_;
    cal.n_cal = 12;
    cal.n_post_samples = 100;
    cal.inputs = {cal.posterior.gid.str(), cal.heldout_or_bank.gid.str()};
    jobs_.launch_calibration(*dao_, active_project_.id, std::move(cal));
  } else {
    if (!active_posterior_ || !active_posterior_->ensure_hydrated()) {
      toast("Train or select an AmortizedPosterior first.");
      return;
    }
    app::InferenceJobSpec inf;
    inf.posterior = *active_posterior_;
    const int F = active_posterior_->runtime_posterior->feature_dim();
    if (active_bank_ && active_bank_->n_valid > 0 && active_bank_->feature_dim == F) {
      const int row = static_cast<int>(active_bank_->n_valid - 1);
      const int D = static_cast<int>(active_bank_->param_dim);
      inf.x_obs.resize(static_cast<size_t>(F));
      inf.ground_truth_theta.resize(static_cast<size_t>(D));
      for (int f = 0; f < F; ++f) inf.x_obs[static_cast<size_t>(f)] = active_bank_->features[static_cast<size_t>(row * F + f)];
      for (int d = 0; d < D; ++d) inf.ground_truth_theta[static_cast<size_t>(d)] = active_bank_->theta[static_cast<size_t>(row * D + d)];
    } else {
      toast("Need compatible SimulationBank or Cohort TimeSeries [b].");
      return;
    }
    inf.n_samples = 300;
    inf.inputs = {inf.posterior.gid.str()};
    jobs_.launch_inference(*dao_, active_project_.id, std::move(inf));
  }
}

void TuiApp::run_single_analyzer() {
  if (analyzer_idx_ == 7) {
    if (!active_conn_) { toast("Select a Connectivity first."); return; }
    auto res = analyzers::compute_graph_metrics(*active_conn_);
    res.subject = active_conn_->subject;
    res.user_tags = active_conn_->user_tags;
    dao_->store_matrix_analysis(active_project_.id, res, 0, {active_conn_->gid.str()});
    active_analysis_ = std::move(res);
    refresh_project_state();
    toast("Computed BCT Graph Metrics.");
    return;
  }
  if (!active_ts_) { toast("Select or simulate a TimeSeries first."); return; }
  MatrixAnalysisData res;
  switch (analyzer_idx_) {
    case 1: res = analyzers::compute_fcd(*active_ts_, 20, 4); break;
    case 2: res = analyzers::compute_cross_correlation(*active_ts_, 15); break;
    case 3: res = analyzers::compute_fourier_spectrum(*active_ts_); break;
    case 4: res = analyzers::compute_coherence_spectrum(*active_ts_); break;
    case 5: res = analyzers::compute_wavelet_scalogram(*active_ts_); break;
    case 6: res = analyzers::compute_pca(*active_ts_); break;
    case 0:
    default: res = analyzers::compute_pearson_fc(*active_ts_); break;
  }
  res.subject = active_ts_->subject;
  res.user_tags = active_ts_->user_tags;
  dao_->store_matrix_analysis(active_project_.id, res, 0, {active_ts_->gid.str()});
  active_analysis_ = std::move(res);
  refresh_project_state();
  toast("Saved analysis: " + active_analysis_->title);
}

void TuiApp::trigger_primary_run() {
  switch (active_ws_) {
    case 0: generate_synthetic_test_kit(); break;
    case 1: run_single_sim(); break;
    case 2: run_sweep(); break;
    case 3: run_sbi_stage(); break;
    case 4: run_single_analyzer(); break;
    case 5: brain_cam_.playing = !brain_cam_.playing; break;
  }
}

void TuiApp::trigger_batch_action() {
  const auto ts_gids = resolve_cohort_timeseries_gids();
  if (active_ws_ == 4) {
    if (ts_gids.empty()) { toast("No TimeSeries for cohort analyzer."); return; }
    jobs_.launch_cohort_analyzer(*dao_, active_project_.id, ts_gids, std::min(6, analyzer_idx_));
  } else if (active_ws_ == 3) {
    if (!active_posterior_) {
      for (const auto& r : project_records_) {
        if (r.type.find("AmortizedPosterior") != std::string::npos) { select_and_load_gid(r.gid); break; }
      }
    }
    if (!active_posterior_) { toast("Train an AmortizedPosterior in Stages 1-2 first."); return; }
    if (ts_gids.empty()) { toast("No TimeSeries for cohort SBI."); return; }
    jobs_.launch_cohort_inference(*dao_, active_project_.id, *active_posterior_, ts_gids,
                                  300, 10.0, active_conn_ ? &(*active_conn_) : nullptr);
  }
}

std::vector<TuiApp::PaletteEntry> TuiApp::filtered_palette_entries() {
  std::vector<PaletteEntry> all = {
      {"Nav", "Go to Data & Cohort Matrix", "F1", [this]() { set_workspace(0); }},
      {"Nav", "Go to Mosaic Simulator", "F2", [this]() { set_workspace(1); }},
      {"Nav", "Go to Parameter Sweep (PSE)", "F3", [this]() { set_workspace(2); }},
      {"Nav", "Go to SBI / CDE Cockpit", "F4", [this]() { set_workspace(3); }},
      {"Nav", "Go to Native Analyzers", "F5", [this]() { set_workspace(4); }},
      {"Nav", "Go to 3D & 2D Viz Studio", "F6", [this]() { set_workspace(5); }},
      {"HUD", "Toggle System Telemetry (CPU/RAM/Disk)", "F7", [this]() { show_telemetry = !show_telemetry; }},
      {"HUD", "Toggle Interactive Training Missions", "F8", [this]() { tutorial_.open = !tutorial_.open; }},
      {"HUD", "Toggle Background Work Queue & Live ETA", "F9", [this]() { show_queue = !show_queue; }},
      {"GFX", "Cycle Graphics Mode (Kitty/HalfBlock/Braille)", "G", [this]() { cycle_gfx_mode(); }},
      {"UI", "Cycle Retro Theme (CRT/Amber/Synthwave/Borland)", "T", [this]() { cycle_theme(); }},
      {"Data", "Generate Synthetic 8-Node Brain Kit", "K", [this]() { generate_synthetic_test_kit(); }},
      {"Cohort", "Generate 4-Subject Synthetic Cohort", "C", [this]() { jobs_.launch_synthetic_cohort_generation(*dao_, active_project_.id, 4, ""); }},
      {"Data", "Download & Link TVB Starter Pack", "D", [this]() { jobs_.launch_download_starter_pack(*dao_, active_project_.id); }},
      {"Cohort", "Cycle Tree Grouping (Flat/Subj/Type/Tag)", "g", [this]() { tree_group_mode_ = static_cast<TreeGroupMode>((static_cast<int>(tree_group_mode_) + 1) % 4); }},
      {"Sys", "Purge Inactive In-RAM Datatype Cache", "P", [this]() { purge_inactive_ram_cache(); }},
      {"Exec", "Run Active Workspace Job", "r", [this]() { trigger_primary_run(); }},
      {"Exec", "Cancel Active Background Job (Queue Continues)", "Esc", [this]() { jobs_.request_cancel(); }},
      {"Exec", "Cancel All Active & Queued Jobs", "F9->X", [this]() { jobs_.cancel_all(); }},
      {"Help", "Show Keyboard Shortcuts Matrix", "?", [this]() { show_help = !show_help; }},
  };
  std::vector<PaletteEntry> out;
  for (auto& e : all) {
    if (contains_icase(e.group + " " + e.title + " " + e.hint, prompt_buf_)) out.push_back(std::move(e));
  }
  return out;
}

void TuiApp::execute_palette_command(int idx) {
  auto items = filtered_palette_entries();
  if (idx >= 0 && idx < static_cast<int>(items.size()) && items[static_cast<size_t>(idx)].fn) {
    show_palette = false;
    prompt_mode_ = PromptMode::None;
    prompt_buf_.clear();
    items[static_cast<size_t>(idx)].fn();
  }
}

bool TuiApp::handle_event(const Event& ev, std::function<void()> on_quit) {
  if (ev == Event::Custom) {
    poll_jobs_and_telemetry();
    return true;
  }

  // Active text prompt (Command Palette / Tree Filter / Import Path)
  if (prompt_mode_ != PromptMode::None) {
    if (ev == Event::Escape) {
      prompt_mode_ = PromptMode::None;
      show_palette = false;
      prompt_buf_.clear();
      return true;
    }
    if (ev == Event::Backspace) {
      if (!prompt_buf_.empty()) prompt_buf_.pop_back();
      if (prompt_mode_ == PromptMode::TreeFilter) tree_filter_ = prompt_buf_;
      return true;
    }
    if (ev == Event::ArrowDown && prompt_mode_ == PromptMode::CommandPalette) {
      ++palette_sel_;
      return true;
    }
    if (ev == Event::ArrowUp && prompt_mode_ == PromptMode::CommandPalette) {
      palette_sel_ = std::max(0, palette_sel_ - 1);
      return true;
    }
    if (ev == Event::Return) {
      if (prompt_mode_ == PromptMode::CommandPalette) {
        execute_palette_command(palette_sel_);
      } else if (prompt_mode_ == PromptMode::TreeFilter) {
        tree_filter_ = prompt_buf_;
        prompt_mode_ = PromptMode::None;
      } else if (prompt_mode_ == PromptMode::ImportPath) {
        const std::string p = prompt_buf_;
        prompt_mode_ = PromptMode::None;
        prompt_buf_.clear();
        std::error_code ec;
        if (!p.empty() && fs::is_directory(p, ec)) {
          jobs_.launch_cohort_directory_import(*dao_, active_project_.id, p, "IMPORT");
        } else if (!p.empty()) {
          auto res = io::import_file_auto(*dao_, active_project_.id, p);
          toast(res.message);
          refresh_project_state();
          if (res.ok && !res.imported_gids.empty()) select_and_load_gid(res.imported_gids.front());
        }
      }
      return true;
    }
    if (ev.is_character()) {
      prompt_buf_ += ev.character();
      if (prompt_mode_ == PromptMode::TreeFilter) tree_filter_ = prompt_buf_;
      if (prompt_mode_ == PromptMode::CommandPalette) palette_sel_ = 0;
      return true;
    }
    return true;
  }

  // Quit confirmation modal intercepts all keys when open
  if (show_quit_confirm) {
    if (ev == Event::Character('y') || ev == Event::Character('Y') || ev == Event::Return) {
      show_quit_confirm = false;
      jobs_.cancel_all();
      if (on_quit) on_quit();
      return true;
    }
    if (ev == Event::Escape || ev == Event::Character('n') || ev == Event::Character('N')) {
      show_quit_confirm = false;
      toast("Quit cancelled — background work queue continues.");
      return true;
    }
    return true;
  }

  // Global keys
  if (ev == Event::Escape) {
    if (show_help) { show_help = false; return true; }
    if (show_queue) { show_queue = false; return true; }
    if (show_telemetry) { show_telemetry = false; return true; }
    if (tutorial_.open) { tutorial_.open = false; return true; }
    if (jobs_.is_running()) { jobs_.request_cancel(); toast("Cancelling active job (queued jobs continue)..."); return true; }
    return true;
  }
  if (ev == Event::Character('q') || (ev == Event::Character('Q') && active_ws_ != 5)) {
    if (jobs_.is_busy()) {
      show_quit_confirm = true;
      return true;
    }
    if (on_quit) on_quit();
    return true;
  }
  if (ev == Event::F1 || ev == Event::Character('!')) { set_workspace(0); return true; }
  if (ev == Event::F2 || ev == Event::Character('@')) { set_workspace(1); return true; }
  if (ev == Event::F3 || ev == Event::Character('#')) { set_workspace(2); return true; }
  if (ev == Event::F4 || ev == Event::Character('$')) { set_workspace(3); return true; }
  if (ev == Event::F5 || ev == Event::Character('%')) { set_workspace(4); return true; }
  if (ev == Event::F6 || ev == Event::Character('^')) { set_workspace(5); return true; }
  if (ev == Event::F7) { show_telemetry = !show_telemetry; return true; }
  if (ev == Event::F8) { tutorial_.open = !tutorial_.open; return true; }
  if (ev == Event::F9) { show_queue = !show_queue; return true; }

  // Work Queue modal navigation [F9] (intercepts before global single-letter keys like C/j/k)
  if (show_queue) {
    const auto qsnap = jobs_.queue_snapshot();
    const int qn = static_cast<int>(qsnap.queued.size());
    if (qn > 0) queue_sel_ = std::clamp(queue_sel_, 0, qn - 1);
    else queue_sel_ = 0;

    if (ev == Event::Character('j') || ev == Event::ArrowDown) {
      if (qn > 0) queue_sel_ = std::clamp(queue_sel_ + 1, 0, qn - 1);
      return true;
    }
    if (ev == Event::Character('k') || ev == Event::ArrowUp) {
      if (qn > 0) queue_sel_ = std::clamp(queue_sel_ - 1, 0, qn - 1);
      return true;
    }
    if (ev == Event::Character('[') && qn > 1) {
      const uint64_t jid = qsnap.queued[static_cast<size_t>(queue_sel_)].id;
      if (jobs_.move_queued_job(jid, -1)) queue_sel_ = std::max(0, queue_sel_ - 1);
      return true;
    }
    if (ev == Event::Character(']') && qn > 1) {
      const uint64_t jid = qsnap.queued[static_cast<size_t>(queue_sel_)].id;
      if (jobs_.move_queued_job(jid, +1)) queue_sel_ = std::min(qn - 1, queue_sel_ + 1);
      return true;
    }
    if (ev == Event::Character('x') && qn > 0) {
      const uint64_t jid = qsnap.queued[static_cast<size_t>(queue_sel_)].id;
      jobs_.cancel_queued_job(jid);
      return true;
    }
    if (ev == Event::Character('C')) {
      const size_t n_clr = jobs_.clear_queued();
      toast("Cleared " + std::to_string(n_clr) + " queued job(s).");
      return true;
    }
    if (ev == Event::Character('X')) {
      jobs_.cancel_all();
      toast("Cancelled active job and cleared queue.");
      return true;
    }
    if (ev == Event::Character('H')) {
      jobs_.clear_history();
      toast("Cleared completed job history.");
      return true;
    }
  }

  if (ev == Event::Character(':')) {
    show_palette = true;
    prompt_mode_ = PromptMode::CommandPalette;
    prompt_buf_.clear();
    palette_sel_ = 0;
    return true;
  }
  if (ev == Event::Character('/')) {
    prompt_mode_ = PromptMode::TreeFilter;
    prompt_buf_ = tree_filter_;
    return true;
  }
  if (ev == Event::Character('?')) { show_help = !show_help; return true; }
  if (ev == Event::Character('T')) { cycle_theme(); return true; }
  if (ev == Event::Character('G')) { cycle_gfx_mode(); return true; }
  if (ev == Event::Character('g')) {
    tree_group_mode_ = static_cast<TreeGroupMode>((static_cast<int>(tree_group_mode_) + 1) % 4);
    return true;
  }
  if (ev == Event::Character('K')) { generate_synthetic_test_kit(); return true; }
  if (ev == Event::Character('C')) {
    jobs_.launch_synthetic_cohort_generation(*dao_, active_project_.id, 4, "");
    return true;
  }
  if (ev == Event::Character('D')) {
    jobs_.launch_download_starter_pack(*dao_, active_project_.id);
    return true;
  }
  if (ev == Event::Character('i')) {
    prompt_mode_ = PromptMode::ImportPath;
    prompt_buf_.clear();
    return true;
  }
  if (ev == Event::Character('P') && show_telemetry) {
    purge_inactive_ram_cache();
    return true;
  }

  // Tutorial modal navigation
  if (tutorial_.open) {
    if (ev == Event::Character('[')) {
      tutorial_.step_idx = std::max(0, tutorial_.step_idx - 1);
      return true;
    }
    if (ev == Event::Character(']')) {
      const int n = kMissions[tutorial_.mission_idx].n_steps;
      if (tutorial_.step_idx + 1 < n) ++tutorial_.step_idx;
      else if (tutorial_.mission_idx + 1 < 4) { ++tutorial_.mission_idx; tutorial_.step_idx = 0; }
      return true;
    }
    if (ev == Event::Character('a') || ev == Event::Return) {
      run_tutorial_auto_step();
      return true;
    }
  }

  // Project Data Tree navigation
  if (ev == Event::Character('j') || ev == Event::ArrowDown) {
    if (!project_records_.empty()) {
      selected_tree_idx_ = std::clamp(selected_tree_idx_ + 1, 0, static_cast<int>(project_records_.size()) - 1);
      select_and_load_gid(project_records_[static_cast<size_t>(selected_tree_idx_)].gid);
    }
    return true;
  }
  if (ev == Event::Character('k') || ev == Event::ArrowUp) {
    if (!project_records_.empty()) {
      selected_tree_idx_ = std::clamp(selected_tree_idx_ - 1, 0, static_cast<int>(project_records_.size()) - 1);
      select_and_load_gid(project_records_[static_cast<size_t>(selected_tree_idx_)].gid);
    }
    return true;
  }
  if (ev == Event::Character('y') && !selected_gid_.empty()) {
    if (auto rec = dao_->find_record(selected_gid_)) {
      yanked_gid_ = rec->gid; yanked_type_ = rec->type; yanked_title_ = rec->title;
      toast("Yanked [" + rec->title + "] for [p] paste-drop.");
    }
    return true;
  }
  if (ev == Event::Character('p') && !yanked_gid_.empty()) {
    select_and_load_gid(yanked_gid_);
    toast("Pasted-dropped [" + yanked_title_ + "] into workspace.");
    return true;
  }
  if (ev == Event::Character('m') && !selected_gid_.empty()) {
    if (marked_gids_.count(selected_gid_)) marked_gids_.erase(selected_gid_);
    else marked_gids_.insert(selected_gid_);
    return true;
  }
  if (ev == Event::Character('x') && !selected_gid_.empty()) {
    dao_->delete_datatype(active_project_.id, selected_gid_);
    refresh_project_state();
    toast("Removed/unlinked datatype.");
    return true;
  }
  if (ev == Event::Character('r')) { trigger_primary_run(); return true; }
  if (ev == Event::Character('b')) { trigger_batch_action(); return true; }

  // Workspace-specific controls
  if (active_ws_ == 0) {
    if (ev == Event::Tab) { data_subtab = (data_subtab + 1) % 3; return true; }
    if (ev == Event::Character('1')) { data_subtab = 0; return true; }
    if (ev == Event::Character('2')) { data_subtab = 1; return true; }
    if (ev == Event::Character('3')) { data_subtab = 2; return true; }
    if (ev == Event::Character('N')) {
      const std::string nm = "Study_" + std::to_string(projects_.size() + 1);
      if (auto pr = dao_->create_project(nm, "TVB TUI Cohort Study")) {
        active_project_ = *pr;
        active_subject_.clear();
        refresh_project_state();
        toast("Created project: " + pr->name);
      }
      return true;
    }
    if (ev == Event::Character('S') && projects_.size() > 1) {
      size_t cur = 0;
      for (size_t i = 0; i < projects_.size(); ++i) if (projects_[i].id == active_project_.id) cur = i;
      active_project_ = projects_[(cur + 1) % projects_.size()];
      active_subject_.clear();
      dao_->scan_and_sync_project_folder(active_project_.id);
      refresh_project_state();
      toast("Switched project: " + active_project_.name);
      return true;
    }
    if (ev == Event::Character('L') && projects_.size() > 1 && !marked_gids_.empty()) {
      size_t cur = 0;
      for (size_t i = 0; i < projects_.size(); ++i) if (projects_[i].id == active_project_.id) cur = i;
      const auto& dst = projects_[(cur + 1) % projects_.size()];
      int cnt = 0;
      for (const auto& g : marked_gids_) if (dao_->link_datatype_to_project(g, dst.id)) ++cnt;
      refresh_project_state();
      toast("Linked " + std::to_string(cnt) + " marked item(s) -> " + dst.name);
      return true;
    }
    if (ev == Event::Character('f') && !selected_gid_.empty()) {
      if (auto rec = dao_->find_record(selected_gid_)) focus_subject(rec->subject);
      return true;
    }
  } else if (active_ws_ == 1 && editing_mosaic_ && !editing_mosaic_->subnets.empty()) {
    auto& sn = editing_mosaic_->subnets[0];
    if (ev == Event::Character('M')) {
      const auto& cat = builtin_model_catalog();
      size_t cur = 0;
      for (size_t i = 0; i < cat.size(); ++i) if (cat[i].name == sn.model_name) cur = i;
      sn.apply_model_defaults(cat[(cur + 1) % cat.size()].name);
      toast("Model: " + sn.model_name);
      return true;
    }
    if (ev == Event::Character('+') || ev == Event::Character('=')) { sn.intra_a = std::min(5.0, sn.intra_a + 0.02); return true; }
    if (ev == Event::Character('-')) { sn.intra_a = std::max(0.0, sn.intra_a - 0.02); return true; }
    if (ev == Event::Character('n')) { sn.noise_nsig = std::min(0.5, sn.noise_nsig + 0.001); return true; }
    if (ev == Event::Character('l')) {
      static constexpr double kLens[3] = {80.0, 200.0, 500.0};
      int idx = 0;
      if (editing_mosaic_->simulation_length_ms < 150.0) idx = 1;
      else if (editing_mosaic_->simulation_length_ms < 350.0) idx = 2;
      editing_mosaic_->simulation_length_ms = kLens[idx];
      return true;
    }
  } else if (active_ws_ == 2) {
    if (ev == Event::Character('c')) { sweep_metric_idx_ = (sweep_metric_idx_ + 1) % 6; return true; }
    if (ev == Event::Character('+')) { sweep_steps_ = std::min(12, sweep_steps_ + 1); return true; }
    if (ev == Event::Character('-')) { sweep_steps_ = std::max(2, sweep_steps_ - 1); return true; }
  } else if (active_ws_ == 3) {
    if (ev == Event::Character('1')) { sbi_stage = 0; return true; }
    if (ev == Event::Character('2')) { sbi_stage = 1; return true; }
    if (ev == Event::Character('3')) { sbi_stage = 2; return true; }
    if (ev == Event::Character('4')) { sbi_stage = 3; return true; }
    if (ev == Event::Character('e')) { sbi_est_idx_ = (sbi_est_idx_ + 1) % 4; return true; }
    if (ev == Event::Character('v')) { sbi_forest_view = !sbi_forest_view; return true; }
    if (ev == Event::Character('d')) { ++sbi_forest_dim_; return true; }
  } else if (active_ws_ == 4) {
    if (ev == Event::Character('a') || ev == Event::Tab) { analyzer_idx_ = (analyzer_idx_ + 1) % 8; return true; }
  } else if (active_ws_ == 5) {
    if (ev == Event::Character('v')) { brain_cam_.mode = (brain_cam_.mode + 1) % 4; return true; }
    if (ev == Event::Character('a')) { brain_cam_.yaw_deg -= 10.0f; return true; }
    if (ev == Event::Character('d')) { brain_cam_.yaw_deg += 10.0f; return true; }
    if (ev == Event::Character('w')) { brain_cam_.pitch_deg = std::clamp(brain_cam_.pitch_deg + 8.0f, -85.0f, 85.0f); return true; }
    if (ev == Event::Character('s')) { brain_cam_.pitch_deg = std::clamp(brain_cam_.pitch_deg - 8.0f, -85.0f, 85.0f); return true; }
    if (ev == Event::Character('Q')) { brain_cam_.distance = std::clamp(brain_cam_.distance - 18.0f, 45.0f, 600.0f); return true; }
    if (ev == Event::Character('E')) { brain_cam_.distance = std::clamp(brain_cam_.distance + 18.0f, 45.0f, 600.0f); return true; }
    if (ev == Event::Character('1')) { brain_cam_.yaw_deg = 0.0f; brain_cam_.pitch_deg = 0.0f; return true; }
    if (ev == Event::Character('2')) { brain_cam_.yaw_deg = 90.0f; brain_cam_.pitch_deg = 0.0f; return true; }
    if (ev == Event::Character('3')) { brain_cam_.yaw_deg = 0.0f; brain_cam_.pitch_deg = 84.0f; return true; }
    if (ev == Event::Character('4')) { brain_cam_.yaw_deg = -40.0f; brain_cam_.pitch_deg = 22.0f; return true; }
    if (ev == Event::Character('h')) { brain_cam_.split_hemispheres = !brain_cam_.split_hemispheres; return true; }
    if (ev == Event::Character('W')) { brain_cam_.wireframe = !brain_cam_.wireframe; return true; }
    if (ev == Event::Character(' ')) { brain_cam_.playing = !brain_cam_.playing; return true; }
    if (ev == Event::Tab) { viz_layout = (viz_layout + 1) % 3; return true; }
  }

  return false;
}

Element TuiApp::render_top_hud(const TuiPalette& pal) {
  Elements row;
  row.push_back(text(" TVB-TUI ") | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent)));
  row.push_back(text(" [" + active_project_.name + "] ") | color(fg_c(pal.secondary)));

  const char* ws_names[6] = {"F1:DATA", "F2:MOSAIC", "F3:SWEEP", "F4:SBI/CDE", "F5:ANALYZE", "F6:VIZ"};
  const int tut_ws = tutorial_target_ws();
  for (int i = 0; i < 6; ++i) {
    Element tab = text(std::string(" ") + ws_names[i] + " ");
    if (i == active_ws_) {
      tab = tab | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    } else if (i == tut_ws) {
      tab = tab | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.secondary));
    } else {
      tab = tab | color(fg_c(pal.text_dim));
    }
    row.push_back(tab);
  }

  if (!active_subject_.empty()) {
    row.push_back(text(" SUBJ:" + active_subject_ + " ") | bold | color(fg_c(pal.secondary)));
  }

  row.push_back(filler());
  row.push_back(text(std::string(" [G:") + gfx_mode_name(gfx_mode_) + "] ") | color(fg_c(pal.accent)));
  row.push_back(text(std::string("[T:") + pal.name + "] ") | color(fg_c(pal.text_dim)));

  if (jobs_.is_busy()) {
    const auto qsnap = jobs_.queue_snapshot();
    std::string qstr = stepped_bar_str(qsnap.active_progress_01, 8) + " ";
    if (!qsnap.queued.empty()) {
      qstr += "[+" + std::to_string(qsnap.queued.size()) + "Q] ";
    }
    if (qsnap.total_eta_s >= 0.0) {
      qstr += "ETA " + app::format_duration_short(qsnap.total_eta_s) +
              (qsnap.total_eta_partial ? "+ " : " ");
    } else if (qsnap.active_eta_s >= 0.0) {
      qstr += "ETA " + app::format_duration_short(qsnap.active_eta_s) + " ";
    }
    qstr += qsnap.active_status + " ";
    row.push_back(text(qstr) | color(fg_c(pal.secondary)));
  } else {
    row.push_back(text(" \xE2\x97\x8F IDLE ") | color(fg_c(pal.accent)));
  }
  return hbox(std::move(row)) | bgcolor(fg_c(pal.bg_panel));
}

Element TuiApp::render_left_dock(const TuiPalette& pal) {
  const char* gnames[4] = {"FLAT", "SUBJ", "TYPE", "TAG"};
  Elements tree_rows;
  tree_rows.push_back(hbox({
      text("GROUP[g]:") | color(fg_c(pal.text_dim)),
      text(gnames[static_cast<int>(tree_group_mode_)]) | bold | color(fg_c(pal.accent)),
      filler(),
      text("MK:" + std::to_string(marked_gids_.size())) | color(fg_c(pal.secondary)),
  }));
  if (!tree_filter_.empty() || prompt_mode_ == PromptMode::TreeFilter) {
    tree_rows.push_back(text("FLT[/]: " + (prompt_mode_ == PromptMode::TreeFilter ? prompt_buf_ + "_" : tree_filter_)) |
                        color(fg_c(pal.warn)));
  }

  std::vector<int> vis;
  for (int i = 0; i < static_cast<int>(project_records_.size()); ++i) {
    const auto& r = project_records_[static_cast<size_t>(i)];
    const std::string hay = short_badge(r.type) + " " + r.title + " " + r.subject + " " + r.user_tags[0] + " " + r.gid;
    if (contains_icase(hay, tree_filter_)) vis.push_back(i);
  }

  auto fmt_item = [&](int idx) -> Element {
    const auto& r = project_records_[static_cast<size_t>(idx)];
    const bool sel = (r.gid == selected_gid_);
    const bool mk = (marked_gids_.count(r.gid) > 0);
    const bool yk = (r.gid == yanked_gid_);
    std::string line;
    line += mk ? "* " : "  ";
    if (r.is_linked) line += "[L]";
    line += "[" + short_badge(r.type) + "] " + r.title;
    if (!r.subject.empty() && r.subject != "John Doe" && tree_group_mode_ != TreeGroupMode::BySubject) {
      line += " {" + r.subject + "}";
    }
    Element el = text(line);
    if (sel) el = el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    else if (yk || mk) el = el | color(fg_c(pal.secondary));
    else el = el | color(fg_c(pal.text));
    return el;
  };

  if (vis.empty()) {
    tree_rows.push_back(text("  (Empty — press [K] Brain Kit or [C] Cohort)") | color(fg_c(pal.text_dim)));
  } else if (tree_group_mode_ == TreeGroupMode::Flat) {
    const int win = 18;
    const int start = std::clamp(selected_tree_idx_ - win / 2, 0, std::max(0, static_cast<int>(vis.size()) - win));
    const int end = std::min(static_cast<int>(vis.size()), start + win);
    for (int k = start; k < end; ++k) tree_rows.push_back(fmt_item(vis[static_cast<size_t>(k)]));
  } else {
    std::map<std::string, std::vector<int>> groups;
    for (int idx : vis) {
      const auto& r = project_records_[static_cast<size_t>(idx)];
      std::string key;
      if (tree_group_mode_ == TreeGroupMode::BySubject) key = r.subject.empty() ? "John Doe" : r.subject;
      else if (tree_group_mode_ == TreeGroupMode::ByType) key = short_badge(r.type);
      else key = r.user_tags[0].empty() ? "(UNTAGGED)" : r.user_tags[0];
      groups[key].push_back(idx);
    }
    int shown = 0;
    for (const auto& [k, idxs] : groups) {
      if (shown++ > 20) break;
      tree_rows.push_back(text("\xE2\x96\xBE " + k + " (" + std::to_string(idxs.size()) + ")") |
                          bold | color(fg_c(pal.secondary)));
      for (int idx : idxs) {
        if (shown++ > 22) break;
        tree_rows.push_back(fmt_item(idx));
      }
    }
  }

  // Bottom Neotraits / Metadata pane
  Elements meta_rows;
  if (auto rec = dao_->find_record(selected_gid_)) {
    meta_rows.push_back(text("Type:  " + rec->type) | color(fg_c(pal.accent)));
    meta_rows.push_back(text("Title: " + rec->title) | color(fg_c(pal.text)));
    meta_rows.push_back(text("Subj:  " + rec->subject + "  Tag:" + rec->user_tags[0]) | color(fg_c(pal.secondary)));
    meta_rows.push_back(text("Shape: " + rec->shape_summary + " (" +
                             core::format_bytes(static_cast<uint64_t>(std::max<int64_t>(0, rec->disk_size))) + ")") |
                        color(fg_c(pal.text_dim)));
    meta_rows.push_back(text("GID:   " + rec->gid.substr(0, 18) + "...") | color(fg_c(pal.text_dim)));
    meta_rows.push_back(text("[y]Yank [m]Mark [x]Del [f]FocusSubj") | color(fg_c(pal.text_dim)));
  } else {
    meta_rows.push_back(text("Select a datatype with [j/k].") | color(fg_c(pal.text_dim)));
  }

  return vbox({
      window(text(" PROJECT DATA TREE ") | color(fg_c(pal.accent)),
             vbox(std::move(tree_rows)) | yframe) | flex,
      window(text(" NEOTRAITS & META ") | color(fg_c(pal.secondary)),
             vbox(std::move(meta_rows))) | size(HEIGHT, EQUAL, 9),
  }) | size(WIDTH, EQUAL, 36);
}

Element TuiApp::render_workspace_data(const TuiPalette& pal) {
  const char* stabs[3] = {"[1] CATALOG & IMPORT", "[2] PROJECTS & COHORT MATRIX", "[3] PROVENANCE DAG"};
  Elements hdr;
  for (int i = 0; i < 3; ++i) {
    Element b = text(std::string(" ") + stabs[i] + " ");
    if (i == data_subtab) b = b | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    else b = b | color(fg_c(pal.text_dim));
    hdr.push_back(b);
  }

  Elements body;
  body.push_back(hbox(std::move(hdr)));
  body.push_back(separator());

  if (prompt_mode_ == PromptMode::ImportPath) {
    body.push_back(text("IMPORT FILE OR BIDS FOLDER > " + prompt_buf_ + "_") | bold | color(fg_c(pal.warn)));
  }

  if (data_subtab == 0) {
    body.push_back(text("QUICK ACTIONS: [K] Synthetic Brain Kit | [C] 4-Subj Cohort | [D] Starter Pack (~10MB) | [i] Import File/BIDS Dir") |
                   color(fg_c(pal.secondary)));
    body.push_back(separator());
    body.push_back(text("ON-DEMAND tvb-data CATALOG (Zero Embedded Bloat):") | bold | color(fg_c(pal.accent)));
    for (size_t i = 0; i < std::min<size_t>(12, catalog_items_.size()); ++i) {
      const auto& it = catalog_items_[i];
      char row[160];
      std::snprintf(row, sizeof(row), "  %-26s  %6.2f MB  [%s]  %s",
                    it.name.substr(0, 26).c_str(),
                    static_cast<double>(it.approx_bytes) / (1024.0 * 1024.0),
                    it.cached ? "CACHED" : "REMOTE",
                    it.description.substr(0, 48).c_str());
      body.push_back(text(row) | color(fg_c(it.in_starter_pack ? pal.accent : pal.text)));
    }
  } else if (data_subtab == 1) {
    body.push_back(text("MULTI-PROJECT REGISTRY ([N] New Project | [S] Switch Project | [L] Link Marked -> Next Project):") |
                   bold | color(fg_c(pal.accent)));
    for (const auto& ps : project_summaries_) {
      char row[140];
      std::snprintf(row, sizeof(row), "  %-20s | Subj:%3lld | Items:%4lld | Disk:%10s %s",
                    ps.project.name.substr(0, 20).c_str(),
                    static_cast<long long>(ps.subject_count),
                    static_cast<long long>(ps.datatype_count),
                    core::format_bytes(static_cast<uint64_t>(std::max<int64_t>(0, ps.disk_bytes))).c_str(),
                    (ps.project.id == active_project_.id) ? "[ACTIVE]" : "");
      body.push_back(text(row) | color(fg_c(ps.project.id == active_project_.id ? pal.accent : pal.text)));
    }
    body.push_back(separator());
    body.push_back(text("SUBJECT x MODALITY COHORT MATRIX ([C] Generate 4-Subj Cohort | [f] Focus Subject):") |
                   bold | color(fg_c(pal.secondary)));
    body.push_back(text("  SUBJECT         TAG     CONN SURF MOSA   TS ANLZ  SBI     DISK") | color(fg_c(pal.text_dim)));

    struct SRow { std::string tag; int c=0, s=0, m=0, t=0, a=0, p=0; uint64_t b=0; };
    std::map<std::string, SRow> mat;
    for (const auto& r : project_records_) {
      const std::string sub = r.subject.empty() ? "John Doe" : r.subject;
      auto& sr = mat[sub];
      if (sr.tag.empty()) sr.tag = r.user_tags[0];
      sr.b += static_cast<uint64_t>(std::max<int64_t>(0, r.disk_size));
      if (r.type.find("Connectivity") != std::string::npos) ++sr.c;
      else if (r.type.find("Surface") != std::string::npos) ++sr.s;
      else if (r.type.find("Mosaic") != std::string::npos) ++sr.m;
      else if (r.type.find("TimeSeries") != std::string::npos) ++sr.t;
      else if (r.type.find("PosteriorResult") != std::string::npos) ++sr.p;
      else ++sr.a;
    }
    for (const auto& [sub, sr] : mat) {
      char row[140];
      std::snprintf(row, sizeof(row), "  %-14s  %-6s  %4d %4d %4d %4d %4d %4d %8s",
                    sub.substr(0, 14).c_str(), sr.tag.substr(0, 6).c_str(),
                    sr.c, sr.s, sr.m, sr.t, sr.a, sr.p, core::format_bytes(sr.b).c_str());
      body.push_back(text(row) | color(fg_c(sub == active_subject_ ? pal.secondary : pal.text)));
    }
  } else {
    body.push_back(text("PROVENANCE LINEAGE DAG (" + std::to_string(provenance_edges_.size()) + " edges):") |
                   bold | color(fg_c(pal.accent)));
    std::unordered_map<std::string, std::string> labels;
    for (const auto& r : project_records_) labels[r.gid] = "[" + short_badge(r.type) + "] " + r.title;
    if (provenance_edges_.empty()) {
      body.push_back(text("  No derived provenance edges yet.") | color(fg_c(pal.text_dim)));
    } else {
      for (size_t i = 0; i < std::min<size_t>(22, provenance_edges_.size()); ++i) {
        const auto& e = provenance_edges_[i];
        const std::string a = labels.count(e.input_gid) ? labels[e.input_gid] : e.input_gid.substr(0, 8);
        const std::string b = labels.count(e.output_gid) ? labels[e.output_gid] : e.output_gid.substr(0, 8);
        body.push_back(text("  " + a + "  \xE2\x94\x80\xE2\x94\x80[" + e.op_name + "]\xE2\x94\x80\xE2\x96\xB6  " + b) |
                       color(fg_c(pal.text)));
      }
    }
  }

  return window(text(" F1: DATA, DOWNLOADS & COHORT MATRIX ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_workspace_mosaic(const TuiPalette& pal, bool emit_kitty) {
  Elements body;
  if (!editing_mosaic_) {
    body.push_back(text("No MosaicNetwork loaded. Press [K] for Synthetic Brain Kit or select a Mosaic.") |
                   color(fg_c(pal.text_dim)));
  } else {
    const auto& m = *editing_mosaic_;
    const auto& sn = m.subnets[0];
    char line1[160], line2[160];
    std::snprintf(line1, sizeof(line1),
                  "MODEL[M]: %-22s | COUPLING[+/-]: %.3f | NOISE[n]: %.4f | LEN[l]: %.0f ms",
                  sn.model_name.c_str(), sn.intra_a, sn.noise_nsig, m.simulation_length_ms);
    std::snprintf(line2, sizeof(line2),
                  "SUBNETS: %zu | NODES: %zu | MONITORS: %zu | PRESS [r] TO RUN SIMULATION",
                  m.subnets.size(), sn.node_indices.size(), m.monitors.size());
    body.push_back(text(line1) | bold | color(fg_c(pal.accent)));
    body.push_back(text(line2) | color(fg_c(pal.secondary)));
    body.push_back(separator());

    primary_canvas_.resize(520, 260);
    const auto live = jobs_.live_snapshot();
    if (jobs_.is_busy() && live.n_time > 1) {
      render_live_oscilloscope(primary_canvas_, live, pal);
    } else if (active_ts_) {
      render_timeseries_plot(primary_canvas_, *active_ts_, ts_ch_offset_, 8, -1, pal);
    } else {
      primary_canvas_.clear(pal.bg_child);
      primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
      primary_canvas_.draw_text_5x7(16, 120, "PRESS [R] TO LAUNCH C++17 BRAIN-IR SIMULATION", pal.accent);
    }
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 14, gfx_mode_, emit_kitty) | flex);
  }
  return window(text(" F2: MOSAIC BUILDER & SIMULATOR ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_workspace_sweep(const TuiPalette& pal, bool emit_kitty) {
  Elements body;
  const int64_t pts = static_cast<int64_t>(sweep_steps_) * static_cast<int64_t>(sweep_steps_);
  const int64_t nreg = active_conn_ ? active_conn_->number_of_regions : 8;
  const double len_ms = editing_mosaic_ ? editing_mosaic_->simulation_length_ms : 80.0;
  const auto est = core::estimate_workload(nreg, len_ms, 10.0, pts, resource_monitor_.snapshot());

  char hdr[180];
  std::snprintf(hdr, sizeof(hdr),
                "SIMD GRID[+/-]: %dx%d (%lld pts) | EST RAM: %s | EST DISK: %s | [r] RUN | [c] METRIC",
                sweep_steps_, sweep_steps_, static_cast<long long>(pts),
                core::format_bytes(est.est_working_ram_bytes).c_str(),
                core::format_bytes(est.est_output_disk_bytes).c_str());
  body.push_back(text(hdr) | bold | color(fg_c(pal.secondary)));
  body.push_back(separator());

  primary_canvas_.resize(480, 280);
  if (active_pse_ && active_pse_->axes.size() >= 2 && !active_pse_->metric_names.empty()) {
    const auto& pse = *active_pse_;
    const size_t M = pse.metric_names.size();
    const int mi = std::clamp(sweep_metric_idx_, 0, static_cast<int>(M - 1));
    const int nx = static_cast<int>(pse.axes[0].values.size());
    const int ny = static_cast<int>(pse.axes[1].values.size());
    std::vector<double> grid(static_cast<size_t>(nx * ny), 0.0);
    for (int p = 0; p < std::min<int>(nx * ny, static_cast<int>(pse.n_points)); ++p) {
      grid[static_cast<size_t>((ny - 1 - (p % ny)) * nx + (p / ny))] =
          pse.metric_values[static_cast<size_t>(p * M + mi)];
    }
    render_heatmap_plot(primary_canvas_, grid.data(), ny, nx,
                        "PSE ISOCLINE // " + pse.metric_names[static_cast<size_t>(mi)],
                        ColorMap::Plasma, pal);
  } else {
    primary_canvas_.clear(pal.bg_child);
    primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
    primary_canvas_.draw_text_5x7(16, 130, "PRESS [R] TO LAUNCH 2D SIMD PARAMETER SWEEP", pal.accent);
  }
  body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 14, gfx_mode_, emit_kitty) | flex);
  return window(text(" F3: PARAMETER SPACE EXPLORATION ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_workspace_sbi(const TuiPalette& pal, bool emit_kitty) {
  const char* stgs[4] = {"[1] PRIOR & MC", "[2] TRAIN CDE", "[3] SBC CALIB", "[4] INFER & COHORT"};
  Elements tabs;
  for (int i = 0; i < 4; ++i) {
    Element b = text(std::string(" ") + stgs[i] + " ");
    if (i == sbi_stage) b = b | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    else b = b | color(fg_c(pal.text_dim));
    tabs.push_back(b);
  }

  Elements body;
  body.push_back(hbox(std::move(tabs)));
  body.push_back(separator());

  primary_canvas_.resize(500, 280);
  if (sbi_stage == 0) {
    const auto est = core::estimate_workload(active_conn_ ? active_conn_->number_of_regions : 8,
                                             80.0, 10.0, sbi_n_sims_, resource_monitor_.snapshot());
    char l[160];
    std::snprintf(l, sizeof(l), "MC BANK: n_sims=%lld | Est RAM:%s | Est Disk:%s | Press [r] to RUN",
                  static_cast<long long>(sbi_n_sims_),
                  core::format_bytes(est.est_working_ram_bytes).c_str(),
                  core::format_bytes(est.est_output_disk_bytes).c_str());
    body.push_back(text(l) | color(fg_c(pal.secondary)));
    if (active_bank_) {
      body.push_back(text("Active Bank: " + active_bank_->title + " (" + std::to_string(active_bank_->n_valid) +
                          " valid, D=" + std::to_string(active_bank_->param_dim) +
                          ", F=" + std::to_string(active_bank_->feature_dim) + ")") | color(fg_c(pal.accent)));
    }
    primary_canvas_.clear(pal.bg_child);
    primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
    primary_canvas_.draw_text_5x7(16, 130, active_bank_ ? "SIMULATION BANK READY -> PRESS [2] TO TRAIN CDE"
                                                        : "PRESS [R] TO GENERATE MONTE CARLO BANK", pal.accent);
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 12, gfx_mode_, emit_kitty) | flex);
  } else if (sbi_stage == 1) {
    const char* ests[4] = {"MDN", "MAF", "NSF", "AttnMAF"};
    body.push_back(text(std::string("ESTIMATOR[e]: ") + ests[sbi_est_idx_ % 4] +
                        " | EPOCHS: " + std::to_string(sbi_epochs_) + " | Press [r] to TRAIN") |
                   color(fg_c(pal.secondary)));
    if (active_posterior_ && !active_posterior_->loss_history.empty()) {
      std::vector<std::vector<double>> ys = {active_posterior_->loss_history};
      std::vector<std::string> lbls = {"TRAIN NLL"};
      if (!active_posterior_->val_loss_history.empty()) {
        ys.push_back(active_posterior_->val_loss_history);
        lbls.push_back("VAL NLL");
      }
      render_line_curves_plot(primary_canvas_, "CDE TRAINING LOSS // " + active_posterior_->estimator_kind,
                              lbls, {}, ys, pal, false);
    } else {
      primary_canvas_.clear(pal.bg_child);
      primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
      primary_canvas_.draw_text_5x7(16, 130, "PRESS [R] TO TRAIN AMORTIZED POSTERIOR", pal.accent);
    }
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 12, gfx_mode_, emit_kitty) | flex);
  } else if (sbi_stage == 2) {
    body.push_back(text("SBC & HPD COVERAGE CALIBRATION | Press [r] to RUN CALIBRATION") | color(fg_c(pal.secondary)));
    if (active_calibration_ && !active_calibration_->coverage_levels.empty()) {
      const auto& cal = *active_calibration_;
      std::vector<std::vector<double>> xs = {cal.coverage_levels};
      std::vector<std::vector<double>> ys = {cal.hpd_coverage};
      std::vector<std::string> lbls = {"HPD COV"};
      render_line_curves_plot(primary_canvas_, "EMPIRICAL COVERAGE (MIN KS P=" +
                              std::to_string(cal.min_ks_pvalue).substr(0, 5) + ")",
                              lbls, xs, ys, pal, true);
    } else {
      primary_canvas_.clear(pal.bg_child);
      primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
      primary_canvas_.draw_text_5x7(16, 130, "PRESS [R] TO RUN SBC & HPD CALIBRATION", pal.accent);
    }
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 12, gfx_mode_, emit_kitty) | flex);
  } else {
    const auto cts = resolve_cohort_timeseries_gids();
    body.push_back(text("[r] Single Infer | [b] Batch Infer Cohort (" + std::to_string(cts.size()) +
                        " TS) | [v] Toggle Corner/Forest | [d] Dim") | color(fg_c(pal.secondary)));
    std::vector<dao::DataTypeRecord> pr_recs;
    for (const auto& r : project_records_) {
      if (r.type.find("PosteriorResult") != std::string::npos) pr_recs.push_back(r);
    }
    if (sbi_forest_view && pr_recs.size() >= 2) {
      std::vector<CohortForestItem> items;
      std::string pname = "theta_0";
      for (const auto& rec : pr_recs) {
        auto it = forest_cache_.find(rec.gid);
        if (it == forest_cache_.end()) {
          if (auto loaded = dao_->load_posterior_result(rec.gid)) {
            it = forest_cache_.emplace(rec.gid, std::move(*loaded)).first;
          }
        }
        if (it != forest_cache_.end() && it->second.param_dim > 0) {
          const int d = sbi_forest_dim_ % static_cast<int>(it->second.param_dim);
          if (d < static_cast<int>(it->second.param_names.size())) pname = it->second.param_names[static_cast<size_t>(d)];
          items.push_back({
              (!rec.subject.empty() && rec.subject != "John Doe") ? rec.subject : rec.title,
              rec.user_tags[0],
              it->second.posterior_mean[static_cast<size_t>(d)],
              it->second.posterior_q05[static_cast<size_t>(d)],
              it->second.posterior_q95[static_cast<size_t>(d)],
              it->second.map_estimate[static_cast<size_t>(d)],
          });
        }
      }
      render_cohort_forest_plot(primary_canvas_, pname, items, pal);
    } else if (active_posterior_result_) {
      render_sbi_corner_plot(primary_canvas_, *active_posterior_result_, pal);
    } else {
      primary_canvas_.clear(pal.bg_child);
      primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
      primary_canvas_.draw_text_5x7(16, 130, "PRESS [R] FOR SINGLE INFER OR [B] FOR COHORT SBI", pal.accent);
    }
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 12, gfx_mode_, emit_kitty) | flex);
  }

  return window(text(" F4: SBI / CDE AMORTIZED INFERENCE ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_workspace_analyze(const TuiPalette& pal, bool emit_kitty) {
  const char* anames[8] = {"Pearson FC", "FCD", "Cross-Corr", "Welch PSD",
                           "Coherence", "Morlet Wavelet", "PCA", "BCT Graph"};
  const auto cts = resolve_cohort_timeseries_gids();
  Elements body;
  body.push_back(text(std::string("ANALYZER[a]: ") + anames[analyzer_idx_ % 8] +
                      " | [r] Run Single | [b] Batch Cohort (" + std::to_string(cts.size()) +
                      " TS) + COHORT_MEAN") | bold | color(fg_c(pal.secondary)));
  body.push_back(separator());

  primary_canvas_.resize(480, 280);
  if (active_analysis_ && !active_analysis_->array_data.empty()) {
    const auto& an = *active_analysis_;
    if (an.analysis_kind == "FourierSpectrum" && !an.frequencies.empty() && an.shape.size() >= 2) {
      const int nf = static_cast<int>(an.shape[1]);
      std::vector<double> mean_psd(static_cast<size_t>(nf), 0.0);
      const int ch = std::max(1, static_cast<int>(an.shape[0]));
      for (int c = 0; c < ch; ++c) {
        for (int f = 0; f < nf; ++f) mean_psd[static_cast<size_t>(f)] += an.array_data[static_cast<size_t>(c * nf + f)] / ch;
      }
      render_line_curves_plot(primary_canvas_, "WELCH PSD // " + an.title,
                              {"MEAN PSD"}, {an.frequencies}, {mean_psd}, pal, false);
    } else if (an.shape.size() >= 2) {
      const int r = static_cast<int>(an.shape[an.shape.size() - 2]);
      const int c = static_cast<int>(an.shape[an.shape.size() - 1]);
      render_heatmap_plot(primary_canvas_, an.array_data.data(), r, c,
                          an.analysis_kind + " // " + an.title, ColorMap::Diverging, pal);
    }
  } else {
    primary_canvas_.clear(pal.bg_child);
    primary_canvas_.draw_rect(0, 0, primary_canvas_.width, primary_canvas_.height, pal.border);
    primary_canvas_.draw_text_5x7(16, 130, "PRESS [R] FOR SINGLE ANALYZER OR [B] FOR COHORT BATCH", pal.accent);
  }
  body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 14, gfx_mode_, emit_kitty) | flex);
  return window(text(" F5: NATIVE C++17 ANALYZERS ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_workspace_viz(const TuiPalette& pal, bool emit_kitty) {
  const char* modes[4] = {"SURFACE", "CONNECTOME", "SENSORS", "TRACTS"};
  Elements body;
  body.push_back(text(std::string("3D[v]: ") + modes[brain_cam_.mode % 4] +
                      " | Orbit:[WASD] Zoom:[Q/E] Presets:[1-4] Hemi:[h] Wire:[W] Play:[Space] Split:[Tab]") |
                 color(fg_c(pal.secondary)));
  body.push_back(separator());

  SoftBrainScene sc;
  if (active_conn_) sc.conn = &(*active_conn_);
  if (active_surf_) sc.surf = &(*active_surf_);
  if (active_rm_) sc.rm = &(*active_rm_);
  if (active_sensors_) sc.sensors = &(*active_sensors_);
  if (active_tracts_) sc.tracts = &(*active_tracts_);
  if (active_ts_) sc.ts = &(*active_ts_);

  primary_canvas_.resize(480, 300);
  render_brain_3d(primary_canvas_, sc, brain_cam_, pal);

  if (viz_layout == 1) {
    body.push_back(gfx_.make_canvas_element(0, primary_canvas_, 40, 14, gfx_mode_, emit_kitty) | flex);
  } else {
    secondary_canvas_.resize(480, 260);
    if (active_ts_) {
      render_timeseries_plot(secondary_canvas_, *active_ts_, ts_ch_offset_, 8, brain_cam_.scrub_time_idx, pal);
    } else if (active_conn_) {
      render_heatmap_plot(secondary_canvas_, active_conn_->weights.data(),
                          static_cast<int>(active_conn_->number_of_regions),
                          static_cast<int>(active_conn_->number_of_regions),
                          "CONNECTIVITY WEIGHTS", ColorMap::Phosphor, pal);
    } else {
      secondary_canvas_.clear(pal.bg_child);
      secondary_canvas_.draw_rect(0, 0, secondary_canvas_.width, secondary_canvas_.height, pal.border);
      secondary_canvas_.draw_text_5x7(16, 120, "NO 2D TIMESERIES OR CONNECTIVITY", pal.text_dim);
    }

    if (viz_layout == 2) {
      body.push_back(gfx_.make_canvas_element(1, secondary_canvas_, 40, 14, gfx_mode_, emit_kitty) | flex);
    } else {
      body.push_back(hbox({
          gfx_.make_canvas_element(0, primary_canvas_, 24, 12, gfx_mode_, emit_kitty) | flex,
          separator(),
          gfx_.make_canvas_element(1, secondary_canvas_, 24, 12, gfx_mode_, emit_kitty) | flex,
      }) | flex);
    }
  }

  return window(text(" F6: 3D BRAIN & 2D OSCILLOSCOPE STUDIO ") | color(fg_c(pal.accent)),
                vbox(std::move(body))) | flex;
}

Element TuiApp::render_telemetry_modal(const TuiPalette& pal) {
  const auto& s = resource_monitor_.snapshot();
  const double ram_frac = (s.sys_ram_total_bytes > 0)
      ? static_cast<double>(s.sys_ram_used_bytes) / static_cast<double>(s.sys_ram_total_bytes) : 0.0;
  const uint64_t vused = (s.volume_total_bytes > s.volume_free_bytes) ? (s.volume_total_bytes - s.volume_free_bytes) : 0ULL;
  const double vol_frac = (s.volume_total_bytes > 0)
      ? static_cast<double>(vused) / static_cast<double>(s.volume_total_bytes) : 0.0;

  // FTXUI native Unicode Braille sparkline for 60s CPU history!
  const auto& cpu_h = resource_monitor_.sys_cpu_history();
  auto spark = canvas(80, 16, [&](Canvas& c) {
    if (cpu_h.size() < 2) return;
    const size_t n = cpu_h.size();
    for (size_t i = 1; i < n; ++i) {
      const int x0 = static_cast<int>(((i - 1) * 79) / (n - 1));
      const int x1 = static_cast<int>((i * 79) / (n - 1));
      const int y0 = 15 - static_cast<int>(std::clamp(cpu_h[i - 1] / 100.0f, 0.0f, 1.0f) * 14.0f);
      const int y1 = 15 - static_cast<int>(std::clamp(cpu_h[i] / 100.0f, 0.0f, 1.0f) * 14.0f);
      c.DrawPointLine(x0, y0, x1, y1, fg_c(pal.accent));
    }
  });

  char l_cpu[96], l_pcpu[96], l_rss[96], l_ram[96], l_disk[96];
  std::snprintf(l_cpu, sizeof(l_cpu), "HOST CPU   %s %5.1f%% (%d cores)",
                stepped_bar_str(s.sys_cpu_pct / 100.0).c_str(), s.sys_cpu_pct, s.logical_cores);
  std::snprintf(l_pcpu, sizeof(l_pcpu), "STUDIO CPU %s %5.1f%% (%.2f cores)",
                stepped_bar_str(s.proc_cpu_pct / 100.0).c_str(), s.proc_cpu_pct, s.proc_cores_used);
  std::snprintf(l_rss, sizeof(l_rss), "STUDIO RSS %s %s (Cache: %s)",
                stepped_bar_str(s.sys_ram_total_bytes ? double(s.proc_rss_bytes) / double(s.sys_ram_total_bytes) : 0.0).c_str(),
                core::format_bytes(s.proc_rss_bytes).c_str(), core::format_bytes(s.app_cache_bytes).c_str());
  std::snprintf(l_ram, sizeof(l_ram), "HOST RAM   %s %s / %s",
                stepped_bar_str(ram_frac).c_str(),
                core::format_bytes(s.sys_ram_used_bytes).c_str(), core::format_bytes(s.sys_ram_total_bytes).c_str());
  std::snprintf(l_disk, sizeof(l_disk), "DISK VOL   %s %s free (TVB+DB: %s)",
                stepped_bar_str(vol_frac).c_str(),
                core::format_bytes(s.volume_free_bytes).c_str(), core::format_bytes(s.total_tvb_disk_bytes).c_str());

  return window(text(" SYSTEM TELEMETRY [F7] ") | bold | color(fg_c(pal.accent)),
                vbox({
                    text(l_cpu) | color(fg_c(pal.accent)),
                    text(l_pcpu) | color(fg_c(pal.secondary)),
                    text(l_rss) | color(fg_c(pal.text)),
                    text(l_ram) | color(fg_c(pal.text)),
                    text(l_disk) | color(fg_c(pal.text)),
                    separator(),
                    text("60s CPU Sparkline (Unicode Braille):") | color(fg_c(pal.text_dim)),
                    spark,
                    separator(),
                    text("[P] Purge Inactive RAM Cache  |  [F7/Esc] Close") | color(fg_c(pal.secondary)),
                })) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 76);
}

Element TuiApp::render_queue_modal(const TuiPalette& pal) {
  const auto q = jobs_.queue_snapshot();
  const int qn = static_cast<int>(q.queued.size());
  if (qn > 0) queue_sel_ = std::clamp(queue_sel_, 0, qn - 1);
  else queue_sel_ = 0;

  Elements rows;
  std::string hdr = "DONE:" + std::to_string(q.session_completed_count) +
                    "  FAIL:" + std::to_string(q.session_failed_count) +
                    "  QUEUED:" + std::to_string(q.queued.size());
  if (q.total_eta_s >= 0.0) {
    hdr += "  TOTAL ETA:" + app::format_duration_short(q.total_eta_s) +
           (q.total_eta_partial ? "+" : "");
  }
  rows.push_back(text(hdr) | bold | color(fg_c(pal.secondary)));
  rows.push_back(separator());

  if (q.has_active) {
    std::string act = std::string("[") + app::job_kind_badge(q.active_kind) + "] #" +
                      std::to_string(q.active_id) + " " + q.active_title;
    rows.push_back(text("ACTIVE: " + act) | bold | color(fg_c(pal.accent)));
    std::string prog = "  " + stepped_bar_str(q.active_progress_01, 24) + " " +
                       std::to_string(static_cast<int>(std::round(q.active_progress_01 * 100.0))) +
                       "%  ELAPSED:" + app::format_duration_short(q.active_elapsed_s) +
                       "  ETA:" + (q.active_eta_s >= 0.0 ? app::format_duration_short(q.active_eta_s) : "--");
    rows.push_back(text(prog) | color(fg_c(pal.text)));
    rows.push_back(text("  STATUS: " + q.active_status) | color(fg_c(pal.text_dim)));
  } else {
    rows.push_back(text("ACTIVE: IDLE — press [r] in any workspace to enqueue work.") | color(fg_c(pal.text_dim)));
  }

  rows.push_back(separator());
  rows.push_back(text("QUEUED FIFO (" + std::to_string(q.queued.size()) + "):") | bold | color(fg_c(pal.secondary)));
  if (q.queued.empty()) {
    rows.push_back(text("  (queue empty)") | color(fg_c(pal.text_dim)));
  } else {
    for (int i = 0; i < std::min(qn, 8); ++i) {
      const auto& item = q.queued[static_cast<size_t>(i)];
      std::string line = "  #" + std::to_string(item.id) + " [" + app::job_kind_badge(item.kind) + "] " +
                         item.title + "  EST:" +
                         (item.est_duration_s >= 0.0 ? app::format_duration_short(item.est_duration_s) : "?");
      Element el = text(line);
      if (i == queue_sel_) el = el | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
      else el = el | color(fg_c(pal.text));
      rows.push_back(el);
    }
  }

  rows.push_back(separator());
  rows.push_back(text("RECENT HISTORY (" + std::to_string(q.recent_history.size()) + "):") | bold | color(fg_c(pal.text_dim)));
  if (q.recent_history.empty()) {
    rows.push_back(text("  (none yet)") | color(fg_c(pal.text_dim)));
  } else {
    const int n_hist = static_cast<int>(q.recent_history.size());
    for (int i = std::max(0, n_hist - 5); i < n_hist; ++i) {
      const auto& h = q.recent_history[static_cast<size_t>(i)];
      const char* tag = h.cancelled ? "CANC" : (h.success ? " OK " : "FAIL");
      std::string line = std::string("  [") + tag + "] [" + app::job_kind_badge(h.kind) + "] " +
                         h.title + " (" + app::format_duration_short(h.duration_seconds) + ")";
      rows.push_back(text(line) | color(fg_c(h.success ? pal.accent : (h.cancelled ? pal.warn : pal.danger))));
    }
  }

  rows.push_back(separator());
  rows.push_back(text("[j/k] Select  [[/]] Move  [x] Cancel Selected  [C] Clear Q  [X] Cancel All  [H] Clear Hist  [F9/Esc] Close") |
                 color(fg_c(pal.secondary)));
  return window(text(" WORK QUEUE & LIVE ETA [F9] ") | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 92);
}

Element TuiApp::render_quit_confirm_modal(const TuiPalette& pal) {
  const auto q = jobs_.queue_snapshot();
  Elements rows;
  rows.push_back(text("BACKGROUND JOBS ARE STILL RUNNING OR QUEUED!") | bold | color(fg_c(pal.danger)));
  rows.push_back(separator());
  if (q.has_active) {
    rows.push_back(text("Active: [" + std::string(app::job_kind_badge(q.active_kind)) + "] " + q.active_title) |
                   color(fg_c(pal.text)));
  }
  rows.push_back(text("Pending queued jobs: " + std::to_string(q.queued.size()) +
                      (q.total_eta_s >= 0.0
                           ? "  |  Est. remaining: " + app::format_duration_short(q.total_eta_s)
                           : "")) | color(fg_c(pal.secondary)));
  rows.push_back(separator());
  rows.push_back(text("[y / Enter] Cancel All Jobs & Quit   |   [n / Esc] Keep Running") |
                 bold | color(fg_c(pal.warn)));
  return window(text(" CONFIRM QUIT — WORK IN PROGRESS ") | bold | color(fg_c(pal.danger)),
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 74);
}

Element TuiApp::render_tutorial_modal(const TuiPalette& pal) {
  const int m = std::clamp(tutorial_.mission_idx, 0, 3);
  const auto& mis = kMissions[m];
  const int s = std::clamp(tutorial_.step_idx, 0, mis.n_steps - 1);
  const int done = count_bits(tutorial_.completed_masks[static_cast<size_t>(m)], mis.n_steps);

  Elements rows;
  rows.push_back(hbox({
      text(std::string(mis.code) + " // " + mis.title) | bold | color(fg_c(pal.accent)),
      filler(),
      text(std::string("RANK: ") + pilot_rank(tutorial_.xp) + " (" + std::to_string(tutorial_.xp) + " XP)") |
          bold | color(fg_c(pal.secondary)),
  }));
  rows.push_back(text("PROGRESS " + stepped_bar_str(static_cast<double>(done) / mis.n_steps, 20) +
                      " " + std::to_string(done) + "/" + std::to_string(mis.n_steps)) | color(fg_c(pal.accent)));
  rows.push_back(separator());
  for (int i = 0; i < mis.n_steps; ++i) {
    const bool ok = (tutorial_.completed_masks[static_cast<size_t>(m)] & (1u << i)) != 0u;
    const std::string tag = ok ? "[OK] " : (i == s ? "[>>] " : "[  ] ");
    Element line = text(tag + mis.steps[i].title);
    if (i == s) line = line | bold | color(fg_c(pal.secondary));
    else if (ok) line = line | color(fg_c(pal.accent));
    else line = line | color(fg_c(pal.text_dim));
    rows.push_back(line);
  }
  rows.push_back(separator());
  rows.push_back(text("OBJECTIVE: " + std::string(mis.steps[s].objective)) | color(fg_c(pal.text)));
  rows.push_back(text("HOTKEY:    " + std::string(mis.steps[s].hint)) | bold | color(fg_c(pal.secondary)));
  rows.push_back(separator());
  rows.push_back(text("[ [ / ] ] Prev/Next Step  |  [a / Enter] AUTO-DO STEP  |  [F8/Esc] Close") |
                 color(fg_c(pal.accent)));

  return window(text(" TRAINING MISSIONS [F8] ") | bold | color(fg_c(pal.secondary)),
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 78);
}

Element TuiApp::render_palette_modal(const TuiPalette& pal) {
  auto items = filtered_palette_entries();
  palette_sel_ = items.empty() ? 0 : std::clamp(palette_sel_, 0, static_cast<int>(items.size()) - 1);
  Elements rows;
  rows.push_back(text(": " + prompt_buf_ + "_") | bold | color(fg_c(pal.accent)));
  rows.push_back(separator());
  for (size_t i = 0; i < std::min<size_t>(12, items.size()); ++i) {
    const bool sel = (static_cast<int>(i) == palette_sel_);
    Element r = hbox({
        text("[" + items[i].group + "] ") | color(fg_c(pal.secondary)),
        text(items[i].title),
        filler(),
        text(items[i].hint) | color(fg_c(pal.text_dim)),
    });
    if (sel) r = r | bold | color(fg_c(pal.bg_dark)) | bgcolor(fg_c(pal.accent));
    rows.push_back(r);
  }
  return window(text(" COMMAND PALETTE [:] ") | bold | color(fg_c(pal.accent)),
                vbox(std::move(rows))) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 74);
}

Element TuiApp::render_help_modal(const TuiPalette& pal) {
  return window(text(" TVB-TUI KEYBOARD MATRIX [?] ") | bold | color(fg_c(pal.accent)),
                vbox({
                    text("F1..F6 / Shift+1..6 : Switch Workspace (DATA/MOSAIC/SWEEP/SBI/ANALYZE/VIZ)"),
                    text("F7 / F8 / F9        : System Telemetry / Training Missions / Work Queue & Live ETA"),
                    text(":  /  /  /  i       : Command Palette / Filter Tree / Import File or BIDS Folder"),
                    text("j / k / y / p / m   : Navigate Tree / Yank GID / Paste-Drop / Mark Cohort"),
                    text("g / G / T           : Cycle Tree Group / Cycle Gfx (Kitty/Half/Braille) / Cycle Theme"),
                    text("K / C / D           : Brain Kit (offline) / 4-Subj Cohort / Download Starter Pack"),
                    text("r / b / Esc         : Run Primary Job / Batch Cohort Action / Cancel or Close"),
                    text("F6 Viz Controls     : [WASD] Orbit  [Q/E] Zoom  [1-4] Presets  [v] Mode  [h] Hemi  [W] Wire"),
                    separator(),
                    text("Press [?] or [Esc] to close.") | color(fg_c(pal.secondary)),
                })) | bgcolor(fg_c(pal.bg_panel)) | size(WIDTH, EQUAL, 86);
}

Element TuiApp::render_bottom_bar(const TuiPalette& pal) {
  const auto& s = resource_monitor_.snapshot();
  char tel[96];
  std::snprintf(tel, sizeof(tel), "CPU %3.0f%% | RAM %s | DISK %s (%s FREE)",
                s.sys_cpu_pct, core::format_bytes(s.proc_rss_bytes).c_str(),
                core::format_bytes(s.total_tvb_disk_bytes).c_str(),
                core::format_bytes(s.volume_free_bytes).c_str());

  const std::string yk = yanked_gid_.empty() ? "NONE" : yanked_title_;
  const size_t qpending = jobs_.total_pending_count();
  const std::string qbadge = qpending > 0 ? (" [Q:" + std::to_string(qpending) + "]") : "";
  return hbox({
      text(" YANK:" + yk.substr(0, 16) + " ") | color(fg_c(pal.secondary)),
      text("| " + last_toast_ + " ") | color(fg_c(pal.accent)),
      filler(),
      text(tel) | color(fg_c(pal.text)),
      text(qbadge) | bold | color(fg_c(pal.secondary)),
      text(" | :Cmd F7:Sys F8:Miss F9:Q ?Keys q:Quit ") | color(fg_c(pal.text_dim)),
  }) | bgcolor(fg_c(pal.bg_panel));
}

Element TuiApp::build_ui(bool emit_kitty_stdout) {
  const auto pal = get_tui_palette(theme_);
  const bool modal_open =
      show_quit_confirm || show_palette || show_queue || show_telemetry || tutorial_.open || show_help;
  const bool allow_kitty = emit_kitty_stdout && !modal_open;

  Element ws_pane;
  switch (active_ws_) {
    case 0: ws_pane = render_workspace_data(pal); break;
    case 1: ws_pane = render_workspace_mosaic(pal, allow_kitty); break;
    case 2: ws_pane = render_workspace_sweep(pal, allow_kitty); break;
    case 3: ws_pane = render_workspace_sbi(pal, allow_kitty); break;
    case 4: ws_pane = render_workspace_analyze(pal, allow_kitty); break;
    case 5:
    default: ws_pane = render_workspace_viz(pal, allow_kitty); break;
  }

  Element base = vbox({
      render_top_hud(pal),
      hbox({render_left_dock(pal), ws_pane}) | flex,
      render_bottom_bar(pal),
  }) | bgcolor(fg_c(pal.bg_dark)) | color(fg_c(pal.text));

  if (show_quit_confirm) return dbox({base, render_quit_confirm_modal(pal) | clear_under | center});
  if (show_palette) return dbox({base, render_palette_modal(pal) | clear_under | center});
  if (show_queue) return dbox({base, render_queue_modal(pal) | clear_under | center});
  if (show_telemetry) return dbox({base, render_telemetry_modal(pal) | clear_under | center});
  if (tutorial_.open) return dbox({base, render_tutorial_modal(pal) | clear_under | center});
  if (show_help) return dbox({base, render_help_modal(pal) | clear_under | center});
  return base;
}

std::string TuiApp::render_offscreen_ansi(int cols, int rows, bool emit_kitty) {
  auto screen = Screen::Create(Dimension::Fixed(std::max(40, cols)),
                               Dimension::Fixed(std::max(16, rows)));
  Element doc = build_ui(emit_kitty);
  Render(screen, doc);
  return screen.ToString();
}

int TuiApp::run_interactive() {
  auto screen = ScreenInteractive::Fullscreen();
  std::atomic<bool> alive{true};
  std::thread ticker([&]() {
    while (alive.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (!alive.load()) break;
      screen.PostEvent(Event::Custom);
    }
  });

  auto root = Renderer([&]() {
    poll_jobs_and_telemetry();
    return build_ui(true);
  });

  auto app = CatchEvent(root, [&](Event ev) {
    return handle_event(ev, [&]() { screen.ExitLoopClosure()(); });
  });

  screen.Loop(app);
  alive.store(false);
  if (ticker.joinable()) ticker.join();
  gfx_.clear_all_kitty_images(true);
  return 0;
}

}  // namespace tui
}  // namespace tvb_gui
