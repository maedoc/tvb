// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace tvb_gui {
namespace core {

struct ResourceSnapshot {
  double sys_cpu_pct = 0.0;       // 0..100% total host CPU
  double proc_cpu_pct = 0.0;      // 0..100% of host capacity used by tvb-studio
  double proc_cores_used = 0.0;   // e.g. 3.6 active cores during SIMD sweep
  int logical_cores = 1;

  uint64_t proc_rss_bytes = 0;    // tvb-studio physical RSS
  uint64_t app_cache_bytes = 0;   // active loaded datatypes in AppContext
  uint64_t sys_ram_used_bytes = 0;
  uint64_t sys_ram_total_bytes = 0;

  uint64_t active_project_disk_bytes = 0;
  uint64_t total_tvb_disk_bytes = 0;       // all tracked datatypes + SQLite DB/WAL
  uint64_t download_cache_disk_bytes = 0;  // storage_root/cache/downloads
  uint64_t volume_free_bytes = 0;
  uint64_t volume_total_bytes = 0;
};

struct WorkloadEstimate {
  int64_t n_runs = 1;
  int64_t emitted_frames_per_run = 0;
  uint64_t est_working_ram_bytes = 0;
  uint64_t est_output_disk_bytes = 0;
  bool disk_warning = false;
  bool ram_warning = false;
};

class ResourceMonitor {
 public:
  ResourceMonitor();

  void tick(uint64_t app_cache_bytes, uint64_t active_proj_bytes,
            uint64_t total_tvb_bytes, const std::string& storage_root);

  void force_sample(uint64_t app_cache_bytes, uint64_t active_proj_bytes,
                    uint64_t total_tvb_bytes, const std::string& storage_root);

  const ResourceSnapshot& snapshot() const { return snap_; }
  const std::vector<float>& sys_cpu_history() const { return sys_cpu_hist_; }
  const std::vector<float>& proc_cpu_history() const { return proc_cpu_hist_; }
  const std::vector<float>& proc_rss_mb_history() const { return proc_rss_mb_hist_; }
  const std::vector<float>& sys_ram_pct_history() const { return sys_ram_pct_hist_; }

 private:
  static constexpr size_t kMaxHistory = 120;

  ResourceSnapshot snap_;
  std::vector<float> sys_cpu_hist_;
  std::vector<float> proc_cpu_hist_;
  std::vector<float> proc_rss_mb_hist_;
  std::vector<float> sys_ram_pct_hist_;

  bool cpu_baseline_ok_ = false;
  bool disk_baseline_ok_ = false;
  std::chrono::steady_clock::time_point last_cpu_tp_;
  std::chrono::steady_clock::time_point last_disk_tp_;
  uint64_t prev_sys_busy_ = 0;
  uint64_t prev_sys_total_ = 0;
  double prev_proc_cpu_sec_ = 0.0;

  void sample_cpu_and_ram();
  void sample_disk(const std::string& storage_root);
  void push_history();
};

std::string format_bytes(uint64_t bytes);

WorkloadEstimate estimate_workload(int64_t n_regions, double sim_ms,
                                   double monitor_period_ms, int64_t n_runs,
                                   const ResourceSnapshot& snap);

}  // namespace core
}  // namespace tvb_gui
