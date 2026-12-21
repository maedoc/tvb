// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "resource_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/processor_info.h>
#include <mach/task_info.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#elif defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__EMSCRIPTEN__)
#include <emscripten/heap.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace tvb_gui {
namespace core {

namespace fs = std::filesystem;

namespace {

bool read_sys_cpu_ticks(uint64_t& out_busy, uint64_t& out_total) {
#if defined(__APPLE__) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
  host_cpu_load_info_data_t cpuinfo{};
  mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
  if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO,
                      reinterpret_cast<host_info_t>(&cpuinfo), &count) != KERN_SUCCESS) {
    return false;
  }
  const uint64_t user = static_cast<uint64_t>(cpuinfo.cpu_ticks[CPU_STATE_USER]);
  const uint64_t sys = static_cast<uint64_t>(cpuinfo.cpu_ticks[CPU_STATE_SYSTEM]);
  const uint64_t nice = static_cast<uint64_t>(cpuinfo.cpu_ticks[CPU_STATE_NICE]);
  const uint64_t idle = static_cast<uint64_t>(cpuinfo.cpu_ticks[CPU_STATE_IDLE]);
  out_busy = user + sys + nice;
  out_total = out_busy + idle;
  return true;
#elif defined(__linux__)
  std::ifstream ifs("/proc/stat");
  std::string line;
  if (!std::getline(ifs, line)) return false;
  std::istringstream iss(line);
  std::string tag;
  uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
  iss >> tag >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal;
  if (tag != "cpu") return false;
  out_busy = user + nice + sys + irq + softirq + steal;
  out_total = out_busy + idle + iowait;
  return true;
#elif defined(_WIN32)
  FILETIME idle_ft{}, kernel_ft{}, user_ft{};
  if (!GetSystemTimes(&idle_ft, &kernel_ft, &user_ft)) return false;
  auto to_u64 = [](const FILETIME& ft) -> uint64_t {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
  };
  const uint64_t idle = to_u64(idle_ft);
  const uint64_t kernel = to_u64(kernel_ft);
  const uint64_t user = to_u64(user_ft);
  out_total = kernel + user;
  out_busy = (out_total > idle) ? (out_total - idle) : 0;
  return true;
#else
  out_busy = 0;
  out_total = 0;
  return false;
#endif
}

double read_process_cpu_seconds() {
#if defined(_WIN32)
  FILETIME create_ft{}, exit_ft{}, kernel_ft{}, user_ft{};
  if (!GetProcessTimes(GetCurrentProcess(), &create_ft, &exit_ft, &kernel_ft, &user_ft)) {
    return 0.0;
  }
  auto to_u64 = [](const FILETIME& ft) -> uint64_t {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) | ft.dwLowDateTime;
  };
  return static_cast<double>(to_u64(kernel_ft) + to_u64(user_ft)) * 1e-7;
#elif defined(__EMSCRIPTEN__)
  return 0.0;
#else
  struct rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
  const double u = static_cast<double>(ru.ru_utime.tv_sec) +
                   static_cast<double>(ru.ru_utime.tv_usec) * 1e-6;
  const double s = static_cast<double>(ru.ru_stime.tv_sec) +
                   static_cast<double>(ru.ru_stime.tv_usec) * 1e-6;
  return u + s;
#endif
}

void read_ram_usage(uint64_t& out_proc_rss, uint64_t& out_sys_used, uint64_t& out_sys_total) {
  out_proc_rss = 0;
  out_sys_used = 0;
  out_sys_total = 0;
#if defined(__APPLE__)
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
  task_vm_info_data_t vminfo{};
  mach_msg_type_number_t vcount_task = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vminfo), &vcount_task) == KERN_SUCCESS) {
    out_proc_rss = static_cast<uint64_t>(vminfo.phys_footprint);
  }
  const uint64_t avail_mem = static_cast<uint64_t>(os_proc_available_memory());
  uint64_t memsize = 0;
  size_t len = sizeof(memsize);
  if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
    out_sys_total = memsize;
  } else {
    out_sys_total = out_proc_rss + avail_mem;
  }
  if (avail_mem > 0) {
    out_sys_used = (out_sys_total > avail_mem) ? (out_sys_total - avail_mem) : out_proc_rss;
  } else {
    // On iOS Simulator, os_proc_available_memory() returns 0; estimate from VM stats.
    vm_size_t page_sz = 4096;
    host_page_size(mach_host_self(), &page_sz);
    vm_statistics64_data_t vmstat{};
    mach_msg_type_number_t vcount = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vmstat), &vcount) == KERN_SUCCESS) {
      const uint64_t used_pages = static_cast<uint64_t>(vmstat.active_count) +
                                  static_cast<uint64_t>(vmstat.wire_count) +
                                  static_cast<uint64_t>(vmstat.compressor_page_count);
      out_sys_used = used_pages * static_cast<uint64_t>(page_sz);
    } else {
      out_sys_used = out_proc_rss;
    }
  }
#else
  mach_task_basic_info_data_t tinfo{};
  mach_msg_type_number_t tcount = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&tinfo), &tcount) == KERN_SUCCESS) {
    out_proc_rss = static_cast<uint64_t>(tinfo.resident_size);
  }
  uint64_t memsize = 0;
  size_t len = sizeof(memsize);
  if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
    out_sys_total = memsize;
  }
  vm_size_t page_sz = 4096;
  host_page_size(mach_host_self(), &page_sz);
  vm_statistics64_data_t vmstat{};
  mach_msg_type_number_t vcount = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                        reinterpret_cast<host_info64_t>(&vmstat), &vcount) == KERN_SUCCESS) {
    const uint64_t used_pages = static_cast<uint64_t>(vmstat.active_count) +
                                static_cast<uint64_t>(vmstat.wire_count) +
                                static_cast<uint64_t>(vmstat.compressor_page_count);
    out_sys_used = used_pages * static_cast<uint64_t>(page_sz);
  }
#endif
#elif defined(__linux__)
  {
    std::ifstream ifs("/proc/self/statm");
    uint64_t size_pages = 0, rss_pages = 0;
    if (ifs >> size_pages >> rss_pages) {
      const long ps = sysconf(_SC_PAGESIZE);
      if (ps > 0) out_proc_rss = rss_pages * static_cast<uint64_t>(ps);
    }
  }
  {
    std::ifstream ifs("/proc/meminfo");
    std::string key, unit;
    uint64_t val = 0;
    uint64_t total_kb = 0, avail_kb = 0;
    bool have_avail = false;
    while (ifs >> key >> val) {
      std::getline(ifs, unit);
      if (key == "MemTotal:") total_kb = val;
      else if (key == "MemAvailable:") {
        avail_kb = val;
        have_avail = true;
      }
      if (total_kb > 0 && have_avail) break;
    }
    out_sys_total = total_kb * 1024ULL;
    if (have_avail && total_kb >= avail_kb) {
      out_sys_used = (total_kb - avail_kb) * 1024ULL;
    }
  }
#elif defined(__EMSCRIPTEN__)
  const size_t heap_sz = emscripten_get_heap_size();
  out_proc_rss = static_cast<uint64_t>(heap_sz);
  out_sys_used = static_cast<uint64_t>(heap_sz);
  out_sys_total = 2ULL * 1024ULL * 1024ULL * 1024ULL;
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    out_proc_rss = static_cast<uint64_t>(pmc.WorkingSetSize);
  }
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    out_sys_total = static_cast<uint64_t>(ms.ullTotalPhys);
    const uint64_t avail = static_cast<uint64_t>(ms.ullAvailPhys);
    out_sys_used = (out_sys_total > avail) ? (out_sys_total - avail) : 0;
  }
#endif
}

template <typename T>
void push_ring(std::vector<T>& vec, T v, size_t max_len) {
  vec.push_back(v);
  if (vec.size() > max_len) {
    vec.erase(vec.begin(), vec.begin() + static_cast<ptrdiff_t>(vec.size() - max_len));
  }
}

uint64_t safe_file_size(const fs::path& p) {
  std::error_code ec;
  if (!fs::exists(p, ec) || ec) return 0;
  const auto sz = fs::file_size(p, ec);
  return ec ? 0 : static_cast<uint64_t>(sz);
}

uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a * b;
}

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a + b;
}

}  // namespace

ResourceMonitor::ResourceMonitor() {
  snap_.logical_cores = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
}

void ResourceMonitor::sample_cpu_and_ram() {
  const auto now = std::chrono::steady_clock::now();
  uint64_t busy = 0, total = 0;
  const bool have_sys_cpu = read_sys_cpu_ticks(busy, total);
  const double proc_cpu_sec = read_process_cpu_seconds();

  if (cpu_baseline_ok_) {
    const double dt = std::chrono::duration<double>(now - last_cpu_tp_).count();
    if (have_sys_cpu && total > prev_sys_total_ && busy >= prev_sys_busy_) {
      const double db = static_cast<double>(busy - prev_sys_busy_);
      const double dtotal = static_cast<double>(total - prev_sys_total_);
      snap_.sys_cpu_pct = std::clamp(100.0 * db / dtotal, 0.0, 100.0);
    }
    if (dt > 1e-3 && proc_cpu_sec >= prev_proc_cpu_sec_) {
      const double dproc = proc_cpu_sec - prev_proc_cpu_sec_;
      snap_.proc_cores_used = std::clamp(dproc / dt, 0.0, static_cast<double>(snap_.logical_cores));
      snap_.proc_cpu_pct = std::clamp(
          100.0 * snap_.proc_cores_used / static_cast<double>(std::max(1, snap_.logical_cores)),
          0.0, 100.0);
    }
  }

  if (have_sys_cpu) {
    prev_sys_busy_ = busy;
    prev_sys_total_ = total;
  }
  prev_proc_cpu_sec_ = proc_cpu_sec;
  last_cpu_tp_ = now;
  cpu_baseline_ok_ = true;

  read_ram_usage(snap_.proc_rss_bytes, snap_.sys_ram_used_bytes, snap_.sys_ram_total_bytes);
}

void ResourceMonitor::sample_disk(const std::string& storage_root) {
  last_disk_tp_ = std::chrono::steady_clock::now();
  disk_baseline_ok_ = true;
  if (storage_root.empty()) return;

  std::error_code ec;
  const fs::path root(storage_root);
  if (fs::exists(root, ec)) {
    const auto sp = fs::space(root, ec);
    if (!ec) {
      snap_.volume_free_bytes = static_cast<uint64_t>(sp.available);
      snap_.volume_total_bytes = static_cast<uint64_t>(sp.capacity);
    }
  }

  uint64_t dl_bytes = 0;
  const fs::path dl_dir = root / "cache" / "downloads";
  if (fs::exists(dl_dir, ec) && !ec && fs::is_directory(dl_dir, ec) && !ec) {
    for (auto it = fs::directory_iterator(dl_dir, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec)) {
      std::error_code entry_ec;
      if (it->is_regular_file(entry_ec) && !entry_ec) {
        dl_bytes = sat_add_u64(dl_bytes, safe_file_size(it->path()));
      }
    }
  }
  snap_.download_cache_disk_bytes = dl_bytes;
}

void ResourceMonitor::push_history() {
  push_ring(sys_cpu_hist_, static_cast<float>(snap_.sys_cpu_pct), kMaxHistory);
  push_ring(proc_cpu_hist_, static_cast<float>(snap_.proc_cpu_pct), kMaxHistory);
  push_ring(proc_rss_mb_hist_,
            static_cast<float>(static_cast<double>(snap_.proc_rss_bytes) / (1024.0 * 1024.0)),
            kMaxHistory);
  const float ram_pct = (snap_.sys_ram_total_bytes > 0)
      ? static_cast<float>(100.0 * static_cast<double>(snap_.sys_ram_used_bytes) /
                           static_cast<double>(snap_.sys_ram_total_bytes))
      : 0.0f;
  push_ring(sys_ram_pct_hist_, ram_pct, kMaxHistory);
}

void ResourceMonitor::tick(uint64_t app_cache_bytes, uint64_t active_proj_bytes,
                           uint64_t total_tvb_bytes, const std::string& storage_root) {
  snap_.app_cache_bytes = app_cache_bytes;
  snap_.active_project_disk_bytes = active_proj_bytes;
  snap_.total_tvb_disk_bytes = total_tvb_bytes;

  const auto now = std::chrono::steady_clock::now();
  const double dt_cpu = std::chrono::duration<double>(now - last_cpu_tp_).count();
  const double dt_disk = std::chrono::duration<double>(now - last_disk_tp_).count();

  if (!cpu_baseline_ok_ || dt_cpu >= 0.5) {
    sample_cpu_and_ram();
    push_history();
  }
  if (!disk_baseline_ok_ || dt_disk >= 3.0) {
    sample_disk(storage_root);
  }
}

void ResourceMonitor::force_sample(uint64_t app_cache_bytes, uint64_t active_proj_bytes,
                                   uint64_t total_tvb_bytes, const std::string& storage_root) {
  snap_.app_cache_bytes = app_cache_bytes;
  snap_.active_project_disk_bytes = active_proj_bytes;
  snap_.total_tvb_disk_bytes = total_tvb_bytes;
  sample_cpu_and_ram();
  sample_disk(storage_root);
  push_history();
}

std::string format_bytes(uint64_t bytes) {
  char buf[48];
  const double d = static_cast<double>(bytes);
  if (bytes < 1024ULL) {
    std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
  } else if (bytes < 1024ULL * 1024ULL) {
    std::snprintf(buf, sizeof(buf), "%.1f KB", d / 1024.0);
  } else if (bytes < 1024ULL * 1024ULL * 1024ULL) {
    std::snprintf(buf, sizeof(buf), "%.1f MB", d / (1024.0 * 1024.0));
  } else {
    std::snprintf(buf, sizeof(buf), "%.2f GB", d / (1024.0 * 1024.0 * 1024.0));
  }
  return std::string(buf);
}

WorkloadEstimate estimate_workload(int64_t n_regions, double sim_ms,
                                   double monitor_period_ms, int64_t n_runs,
                                   const ResourceSnapshot& snap) {
  WorkloadEstimate est;
  est.n_runs = std::max<int64_t>(1, n_runs);
  const double safe_period =
      (std::isfinite(monitor_period_ms) && monitor_period_ms > 0.05) ? monitor_period_ms : 0.05;
  const double safe_sim = (std::isfinite(sim_ms) && sim_ms > 1.0) ? sim_ms : 1.0;
  const double frames_d = std::ceil(safe_sim / safe_period);
  constexpr double kMaxFramesD = 1e15;
  if (!std::isfinite(frames_d) || frames_d >= kMaxFramesD) {
    est.emitted_frames_per_run = static_cast<int64_t>(kMaxFramesD);
  } else {
    est.emitted_frames_per_run = std::max<int64_t>(1, static_cast<int64_t>(frames_d));
  }
  const uint64_t reg = static_cast<uint64_t>(std::max<int64_t>(1, n_regions));
  const uint64_t per_run_trace = sat_mul_u64(
      sat_mul_u64(static_cast<uint64_t>(est.emitted_frames_per_run), reg),
      static_cast<uint64_t>(sizeof(float)));
  // Sweeps / MC retain reduced metrics in memory (~128 bytes/run) + active worker trace buffers.
  const uint64_t workers = static_cast<uint64_t>(std::max(1, snap.logical_cores));
  est.est_working_ram_bytes = sat_add_u64(
      sat_mul_u64(workers, per_run_trace),
      sat_mul_u64(static_cast<uint64_t>(est.n_runs), 256ULL));
  // Saved H5 output (~summary bank or group metadata + compressed overhead)
  est.est_output_disk_bytes =
      (est.n_runs == 1)
          ? std::max<uint64_t>(8192ULL, sat_add_u64(per_run_trace / 2ULL, 4096ULL))
          : sat_add_u64(8192ULL, sat_mul_u64(static_cast<uint64_t>(est.n_runs), 192ULL));

  if (snap.volume_free_bytes > 0 && est.est_output_disk_bytes > snap.volume_free_bytes / 2ULL) {
    est.disk_warning = true;
  }
  if (snap.sys_ram_total_bytes > 0) {
    const uint64_t avail_ram = (snap.sys_ram_total_bytes > snap.sys_ram_used_bytes)
        ? (snap.sys_ram_total_bytes - snap.sys_ram_used_bytes)
        : 0ULL;
    if (est.est_working_ram_bytes > avail_ram / 2ULL) {
      est.ram_warning = true;
    }
  }
  return est;
}

}  // namespace core
}  // namespace tvb_gui
