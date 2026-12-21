// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "job_manager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "../analyzers/native_analyzers.hpp"
#include "../io/importers.hpp"
#include <tvb/sbi/tvb_infer.hpp>
#include <tvb/sbi/tvb_mc_sampler.hpp>
#include <tvb/sim/tvb_runner.hpp>
#include <tvb/sim/tvb_sweep.hpp>
#include <tvb/sim/tvb_features.hpp>

namespace tvb_gui {
namespace app {

// P0#2 helper: versioned JSON (de)serialization of a ProductPrior so the true
// Stage-1 prior (Normal / TruncatedNormal / LogNormal / Gamma / BoxUniform) survives
// bank persistence instead of being replaced by a fabricated BoxUniform.
std::string serialize_product_prior_json(const tvb::infer::ProductPrior& prior) {
  nlohmann::json j;
  j["version"] = 1;
  j["dim"] = prior.dim();
  j["dims"] = nlohmann::json::array();
  for (const auto& sp : prior.dims) {
    nlohmann::json d;
    d["kind"] = static_cast<int>(sp.kind);
    d["param_a"] = sp.param_a;
    d["param_b"] = sp.param_b;
    d["low"] = sp.low;
    d["high"] = sp.high;
    d["transform_kind"] = static_cast<int>(sp.transform_kind);
    d["name"] = sp.name;
    j["dims"].push_back(std::move(d));
  }
  return j.dump();
}

std::optional<tvb::infer::ProductPrior> deserialize_product_prior_json(
    const std::string& json_str, int expected_dim) {
  if (json_str.empty() || json_str == "{}") return std::nullopt;
  nlohmann::json j;
  try {
    j = nlohmann::json::parse(json_str);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (!j.contains("dims") || !j["dims"].is_array()) return std::nullopt;
  const auto& arr = j["dims"];
  if (expected_dim >= 0 && static_cast<int>(arr.size()) != expected_dim) {
    return std::nullopt;
  }
  using K = tvb::infer::PriorKind;
  using TK = tvb::infer::ParamTransformKind;
  using SPD = tvb::infer::PriorSpec1D;
  tvb::infer::ProductPrior prior;
  prior.dims.clear();
  try {
    for (const auto& d : arr) {
      const K kind = static_cast<K>(d.at("kind").get<int>());
      const double pa = d.contains("param_a") ? d["param_a"].get<double>() : 0.0;
      const double pb = d.contains("param_b") ? d["param_b"].get<double>() : 1.0;
      const double lo = d.contains("low") ? d["low"].get<double>() : 0.0;
      const double hi = d.contains("high") ? d["high"].get<double>() : 1.0;
      const TK tk = static_cast<TK>(d.at("transform_kind").get<int>());
      const std::string nm =
          d.contains("name") ? d["name"].get<std::string>() : "";
      switch (kind) {
        case K::BoxUniform:
          prior.dims.push_back(SPD::box_uniform(lo, hi, nm, tk));
          break;
        case K::Normal:
          prior.dims.push_back(SPD::normal(pa, pb, nm, tk));
          break;
        case K::TruncatedNormal:
          prior.dims.push_back(SPD::truncated_normal(pa, pb, lo, hi, nm, tk));
          break;
        case K::LogNormal:
          prior.dims.push_back(SPD::log_normal(pa, pb, nm, tk));
          break;
        case K::Gamma:
          prior.dims.push_back(SPD::gamma(pa, pb, nm, tk));
          break;
        default:
          return std::nullopt;
      }
    }
    prior.validate();
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (expected_dim >= 0 && prior.dim() != expected_dim) return std::nullopt;
  return prior;
}

// Exact standard deviation of a 1-D prior per PriorKind, used by calibration to
// replace the (incorrect) BoxUniform-only (high-low)/sqrt(12) approximation for
// every dimension. TruncatedNormal uses the truncated-normal variance formula.
double analytical_prior_std(const tvb::infer::PriorSpec1D& sp) {
  using K = tvb::infer::PriorKind;
  double raw = 1.0;
  switch (sp.kind) {
    case K::Normal:
      raw = sp.param_b;  // sigma
      break;
    case K::Gamma:
      raw = std::sqrt(std::max(0.0, sp.param_a)) / std::max(1e-12, sp.param_b);
      break;
    case K::LogNormal: {
      const double s = sp.param_b;  // log-sigma
      const double m = sp.param_a;  // log-mean
      const double var =
          (std::exp(s * s) - 1.0) * std::exp(2.0 * m + s * s);
      raw = std::sqrt(std::max(0.0, var));
      break;
    }
    case K::BoxUniform:
      raw = (sp.high - sp.low) / std::sqrt(12.0);
      break;
    case K::TruncatedNormal: {
      const double s = std::max(1e-12, sp.param_b);  // sigma
      const double m = sp.param_a;                   // mu
      const double alpha = (sp.low - m) / s;
      const double beta = (sp.high - m) / s;
      const double PI = std::acos(-1.0);
      const double sq2 = std::sqrt(2.0);
      const double inv_sq2pi = 1.0 / std::sqrt(2.0 * PI);
      const double phi_a = std::exp(-0.5 * alpha * alpha) * inv_sq2pi;
      const double phi_b = std::exp(-0.5 * beta * beta) * inv_sq2pi;
      // Phi(x) = 0.5 * erfc(-x / sqrt(2))
      const double cdf_a = 0.5 * std::erfc(-alpha / sq2);
      const double cdf_b = 0.5 * std::erfc(-beta / sq2);
      const double Z = cdf_b - cdf_a;
      if (Z < 1e-8) {
        // P0#2: degenerate far-tail truncation — the full (un-truncated) Normal
        // sigma grossly over-estimates variance for a narrow far interval, so
        // fall back to the interval std (high-low)/sqrt(12) instead.
        raw = (sp.high - sp.low) / std::sqrt(12.0);
        break;
      }
      {
        const double mean_off = (phi_a - phi_b) / Z;
        const double var = s * s * (1.0 + (alpha * phi_a - beta * phi_b) / Z -
                           mean_off * mean_off);
        raw = std::sqrt(std::max(0.0, var));
      }
      break;
    }
    default:
      raw = 1.0;
      break;
  }
  return std::max(1e-4, raw);
}

namespace {

struct JobCancelled : public std::runtime_error {
  JobCancelled() : std::runtime_error("Job cancelled by user") {}
};

// 1-sample Kolmogorov-Smirnov p-value for rank uniformity against U[0, 1].
double ks_uniform_pvalue(const std::vector<double>& sorted_u) {
  const size_t n = sorted_u.size();
  if (n == 0) return 1.0;
  double d_max = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d_plus = static_cast<double>(i + 1) / static_cast<double>(n) - sorted_u[i];
    const double d_minus = sorted_u[i] - static_cast<double>(i) / static_cast<double>(n);
    d_max = std::max(d_max, std::max(d_plus, d_minus));
  }
  const double sn = std::sqrt(static_cast<double>(n));
  const double z = (sn + 0.12 + 0.11 / sn) * d_max;
  if (z <= 0.0) return 1.0;
  double sum = 0.0;
  for (int k = 1; k <= 64; ++k) {
    const double term = 2.0 * ((k % 2 == 1) ? 1.0 : -1.0) * std::exp(-2.0 * k * k * z * z);
    sum += term;
    if (std::fabs(term) < 1e-12) break;
  }
  return std::clamp(sum, 0.0, 1.0);
}

std::string monitor_ts_type(tvb::ir::MonitorKind k) {
  using MK = tvb::ir::MonitorKind;
  switch (k) {
    case MK::EEG: return "TimeSeriesEEG";
    case MK::MEG: return "TimeSeriesMEG";
    case MK::iEEG: return "TimeSeriesSEEG";
    default: return "TimeSeriesRegion";
  }
}

double quantile_sorted(const std::vector<double>& s, double q) {
  if (s.empty()) return 0.0;
  const double pos = q * static_cast<double>(s.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, s.size() - 1);
  const double frac = pos - static_cast<double>(lo);
  return s[lo] * (1.0 - frac) + s[hi] * frac;
}

int make_eta_bucket(JobKind kind, int subkind = 0) {
  return static_cast<int>(kind) * 16 + std::clamp(subkind, 0, 15);
}

void upgrade_stochastic_integrator_if_noisy(SubnetworkConfig& sn) {
  if (sn.noise_nsig <= 0.0) return;
  if (sn.integrator == tvb::ir::IntegratorKind::Euler)
    sn.integrator = tvb::ir::IntegratorKind::EulerStochastic;
  else if (sn.integrator == tvb::ir::IntegratorKind::Heun)
    sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
  else if (sn.integrator == tvb::ir::IntegratorKind::Identity)
    sn.integrator = tvb::ir::IntegratorKind::IdentityStochastic;
}

}  // namespace

std::vector<double> extract_ts_summary_features(
    const TimeSeriesData& ts,
    const std::vector<std::string>& feature_names,
    double burn_in_ms,
    const ConnectivityData* conn,
    std::string* err,
    tvb::SpatialReduction spatial_reduction,
    int n_bins,
    int psd_order) {
  if (ts.shape[0] < 2 || ts.data.empty()) {
    if (err) *err = "TimeSeries has fewer than 2 time samples.";
    return {};
  }
  const int T = static_cast<int>(ts.shape[0]);
  const int V = std::max(1, static_cast<int>(ts.shape[1]));
  const int S = std::max(1, static_cast<int>(ts.shape[2]));
  const int M = std::max(1, static_cast<int>(ts.shape[3]));
  const std::vector<std::string> eff_names = feature_names.empty()
      ? std::vector<std::string>{"mean", "std", "rms", "average_power"}
      : feature_names;

  std::vector<double> transposed(static_cast<size_t>(V) * static_cast<size_t>(S) *
                                     static_cast<size_t>(M) * static_cast<size_t>(T),
                                 0.0);
  for (int t = 0; t < T; ++t) {
    for (int v = 0; v < V; ++v) {
      for (int s = 0; s < S; ++s) {
        for (int m = 0; m < M; ++m) {
          const size_t src_i = static_cast<size_t>(((t * V + v) * S + s) * M + m);
          const size_t dst_i = static_cast<size_t>(((v * S + s) * M + m) * T + t);
          if (src_i < ts.data.size()) {
            transposed[dst_i] = static_cast<double>(ts.data[src_i]);
          }
        }
      }
    }
  }

  tvb::FeatureParams fp;
  const double dt_ms = std::max(1e-6, ts.sample_period);
  fp.fs = 1000.0 / dt_ms;
  fp.burn_in_ms = std::min(std::max(0.0, burn_in_ms), 0.5 * static_cast<double>(T) * dt_ms);
  fp.spatial_reduction = spatial_reduction;
  fp.bins = (n_bins > 0) ? n_bins : 20;
  fp.order = (psd_order >= 0) ? psd_order : 4;
  if (conn && !conn->weights.empty()) {
    fp.sc_tril = conn->tril_weights();
  }

  try {
    auto batch = tvb::compute_batch_features_nd(transposed.data(), V, S, M, T, eff_names, fp);
    std::vector<double> x_obs;
    for (const auto& b : batch) {
      x_obs.insert(x_obs.end(), b.data.begin(), b.data.end());
    }
    return x_obs;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return {};
  }
}

const char* job_kind_badge(JobKind k) {
  switch (k) {
    case JobKind::SingleSimulation: return "SIM";
    case JobKind::ParameterSweep: return "PSE";
    case JobKind::MonteCarloBank: return "MC ";
    case JobKind::CdeTraining: return "CDE";
    case JobKind::Calibration: return "CAL";
    case JobKind::Inference: return "INF";
    case JobKind::Analyzer: return "ANL";
    case JobKind::Download: return "DLD";
    case JobKind::CohortBatch: return "COH";
    default: return "JOB";
  }
}

std::string format_duration_short(double seconds) {
  if (!std::isfinite(seconds) || seconds < 0.0) return "estimating...";
  if (seconds < 1.0) return "<1s";
  const int64_t total = static_cast<int64_t>(std::llround(seconds));
  const int64_t h = total / 3600;
  const int64_t m = (total % 3600) / 60;
  const int64_t s = total % 60;
  char buf[48];
  if (h > 0) {
    std::snprintf(buf, sizeof(buf), "%lldh %02lldm", static_cast<long long>(h),
                  static_cast<long long>(m));
  } else if (m > 0) {
    std::snprintf(buf, sizeof(buf), "%lldm %02llds", static_cast<long long>(m),
                  static_cast<long long>(s));
  } else {
    std::snprintf(buf, sizeof(buf), "%llds", static_cast<long long>(s));
  }
  return std::string(buf);
}

JobManager::~JobManager() {
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    shutting_down_ = true;
    queue_.clear();
    queued_count_.store(0);
    cancel_requested_.store(true);
  }
  queue_cv_.notify_all();
  if (dispatcher_.joinable()) dispatcher_.join();
}

void JobManager::wait() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  while (pump_one_sync()) {}
#else
  std::unique_lock<std::mutex> lk(state_mutex_);
  idle_cv_.wait(lk, [this]() { return !active_running_ && queue_.empty(); });
#endif
}

void JobManager::set_progress_hook(ProgressHook hook) {
  std::lock_guard<std::mutex> lk(state_mutex_);
  progress_hook_ = std::move(hook);
}

void JobManager::request_cancel() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  if (active_running_) {
    cancel_requested_.store(true);
    return;
  }
  if (!queue_.empty()) {
    const auto q = std::move(queue_.front());
    queue_.pop_front();
    queued_count_.store(queue_.size());
    CompletedJobRecord rec;
    rec.id = q.id;
    rec.kind = q.kind;
    rec.title = q.title;
    rec.message = "Removed from queue before start.";
    rec.success = false;
    rec.cancelled = true;
    rec.duration_seconds = 0.0;
    history_.push_back(std::move(rec));
    if (history_.size() > 32) history_.erase(history_.begin());
    push_notice_locked(NoticeSeverity::Warning, "Removed from queue",
                       "Cancelled queued job #" + std::to_string(q.id) + ": " + q.title,
                       false);
    if (queue_.empty()) idle_cv_.notify_all();
  }
}

bool JobManager::cancel_queued_job(uint64_t job_id) {
  std::lock_guard<std::mutex> lk(state_mutex_);
  for (auto it = queue_.begin(); it != queue_.end(); ++it) {
    if (it->id == job_id) {
      const std::string title = it->title;
      const JobKind kind = it->kind;
      queue_.erase(it);
      queued_count_.store(queue_.size());
      CompletedJobRecord rec;
      rec.id = job_id;
      rec.kind = kind;
      rec.title = title;
      rec.message = "Removed from queue before start.";
      rec.success = false;
      rec.cancelled = true;
      rec.duration_seconds = 0.0;
      history_.push_back(std::move(rec));
      if (history_.size() > 32) history_.erase(history_.begin());
      push_notice_locked(NoticeSeverity::Warning, "Removed from queue",
                         "Cancelled queued job #" + std::to_string(job_id) + ": " + title,
                         false);
      if (!active_running_ && queue_.empty()) idle_cv_.notify_all();
      return true;
    }
  }
  return false;
}

bool JobManager::move_queued_job(uint64_t job_id, int delta) {
  if (delta == 0) return false;
  std::lock_guard<std::mutex> lk(state_mutex_);
  for (size_t i = 0; i < queue_.size(); ++i) {
    if (queue_[i].id == job_id) {
      const int64_t target = static_cast<int64_t>(i) + static_cast<int64_t>(delta);
      if (target < 0 || target >= static_cast<int64_t>(queue_.size())) return false;
      std::swap(queue_[i], queue_[static_cast<size_t>(target)]);
      return true;
    }
  }
  return false;
}

size_t JobManager::clear_queued() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  const size_t n = queue_.size();
  if (n == 0) return 0;
  for (const auto& q : queue_) {
    CompletedJobRecord rec;
    rec.id = q.id;
    rec.kind = q.kind;
    rec.title = q.title;
    rec.message = "Cleared from queue.";
    rec.success = false;
    rec.cancelled = true;
    history_.push_back(std::move(rec));
  }
  while (history_.size() > 32) history_.erase(history_.begin());
  queue_.clear();
  queued_count_.store(0);
  push_notice_locked(NoticeSeverity::Warning, "Queue cleared",
                     "Removed " + std::to_string(n) + " queued job(s).", false);
  if (!active_running_) idle_cv_.notify_all();
  return n;
}

void JobManager::cancel_all() {
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    const size_t n = queue_.size();
    for (const auto& q : queue_) {
      CompletedJobRecord rec;
      rec.id = q.id;
      rec.kind = q.kind;
      rec.title = q.title;
      rec.message = "Cleared from queue.";
      rec.success = false;
      rec.cancelled = true;
      rec.duration_seconds = 0.0;
      history_.push_back(std::move(rec));
    }
    while (history_.size() > 32) history_.erase(history_.begin());
    queue_.clear();
    queued_count_.store(0);
    if (active_running_) {
      cancel_requested_.store(true);
    }
    if (n > 0 || active_running_) {
      push_notice_locked(NoticeSeverity::Warning, "Stopping all jobs",
                         "Cancelled active job and cleared " + std::to_string(n) + " queued job(s).",
                         false);
    }
    if (!active_running_) idle_cv_.notify_all();
  }
  queue_cv_.notify_all();
}

bool JobManager::has_jobs_for_project(int64_t project_id) const {
  if (project_id <= 0) return false;
  std::lock_guard<std::mutex> lk(state_mutex_);
  if (active_running_ && active_project_id_ == project_id) return true;
  for (const auto& q : queue_) {
    if (q.project_id == project_id) return true;
  }
  return false;
}

size_t JobManager::cancel_jobs_for_project(int64_t project_id) {
  if (project_id <= 0) return 0;
  size_t cancelled = 0;
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    for (auto it = queue_.begin(); it != queue_.end();) {
      if (it->project_id == project_id) {
        CompletedJobRecord rec;
        rec.id = it->id;
        rec.kind = it->kind;
        rec.title = it->title;
        rec.message = "Cancelled for project operation.";
        rec.success = false;
        rec.cancelled = true;
        rec.duration_seconds = 0.0;
        history_.push_back(std::move(rec));
        it = queue_.erase(it);
        ++cancelled;
      } else {
        ++it;
      }
    }
    while (history_.size() > 32) history_.erase(history_.begin());
    queued_count_.store(queue_.size());
    if (active_running_ && active_project_id_ == project_id) {
      cancel_requested_.store(true);
      ++cancelled;
    }
    if (cancelled > 0) {
      push_notice_locked(NoticeSeverity::Warning, "Project Jobs Cancelled",
                         "Cancelled " + std::to_string(cancelled) + " job(s) for project #" +
                             std::to_string(project_id) + ".",
                         false);
    }
    if (!active_running_ && queue_.empty()) idle_cv_.notify_all();
  }
  if (cancelled > 0) queue_cv_.notify_all();
  return cancelled;
}

void JobManager::clear_history() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  history_.clear();
}

std::string JobManager::status_text() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return status_text_;
}

double JobManager::elapsed_seconds() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  if (!active_running_) return 0.0;
  const auto dt = std::chrono::steady_clock::now() - started_at_;
  return std::chrono::duration<double>(dt).count();
}

double JobManager::compute_active_eta_locked(double elapsed_s) const {
  if (!active_running_) return -1.0;
  const double prog = progress_01_.load();
  const bool prog_advancing =
      active_progress_updates_ >= 2 && prog > active_initial_progress_ + 0.02;
  if (prog_advancing && prog >= 0.015 && prog < 1.0 && elapsed_s >= 0.15) {
    return std::max(0.0, elapsed_s * (1.0 - prog) / prog);
  }
  auto it = ema_sec_per_unit_.find(active_eta_bucket_);
  if (it != ema_sec_per_unit_.end() && it->second > 0.0 && active_work_units_ > 0.0) {
    return std::max(0.0, active_work_units_ * it->second - elapsed_s);
  }
  return -1.0;
}

double JobManager::estimate_job_duration_locked(int eta_bucket, double work_units,
                                                double active_elapsed_s) const {
  const double wu = std::max(1.0, work_units);
  if (active_running_ && active_eta_bucket_ == eta_bucket && active_work_units_ > 0.0) {
    const double prog = progress_01_.load();
    const bool prog_advancing =
        active_progress_updates_ >= 2 && prog > active_initial_progress_ + 0.02;
    if (prog_advancing && prog >= 0.02 && active_elapsed_s >= 0.15) {
      const double live_rate = active_elapsed_s / (prog * active_work_units_);
      auto it = ema_sec_per_unit_.find(eta_bucket);
      const double rate = (it != ema_sec_per_unit_.end() && it->second > 0.0)
          ? (0.65 * live_rate + 0.35 * it->second)
          : live_rate;
      return std::max(0.05, wu * rate);
    }
  }
  auto it = ema_sec_per_unit_.find(eta_bucket);
  if (it != ema_sec_per_unit_.end() && it->second > 0.0) {
    return std::max(0.05, wu * it->second);
  }
  return -1.0;
}

double JobManager::active_eta_seconds() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  if (!active_running_) return -1.0;
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count();
  return compute_active_eta_locked(elapsed_s);
}

double JobManager::total_queue_eta_seconds() const {
  return queue_snapshot().total_eta_s;
}

QueueSnapshot JobManager::queue_snapshot() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  QueueSnapshot snap;
  snap.has_active = active_running_;
  snap.active_id = active_id_;
  snap.active_project_id = active_project_id_;
  snap.active_kind = active_kind_val_;
  snap.active_title = active_title_;
  snap.active_status = status_text_;
  snap.active_progress_01 = progress_01_.load();
  double elapsed_s = 0.0;
  if (active_running_) {
    elapsed_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - started_at_)
                    .count();
  }
  snap.active_elapsed_s = elapsed_s;
  snap.active_eta_s = compute_active_eta_locked(elapsed_s);

  double sum_eta = 0.0;
  bool any_known = false;
  bool any_unknown = false;
  if (active_running_) {
    if (snap.active_eta_s >= 0.0) {
      sum_eta += snap.active_eta_s;
      any_known = true;
    } else {
      any_unknown = true;
    }
  }

  snap.queued.reserve(queue_.size());
  for (const auto& q : queue_) {
    QueuedJobInfo qi;
    qi.id = q.id;
    qi.project_id = q.project_id;
    qi.kind = q.kind;
    qi.title = q.title;
    qi.est_duration_s = estimate_job_duration_locked(q.eta_bucket, q.work_units, elapsed_s);
    if (qi.est_duration_s >= 0.0) {
      sum_eta += qi.est_duration_s;
      any_known = true;
    } else {
      any_unknown = true;
    }
    snap.queued.push_back(std::move(qi));
  }

  snap.total_eta_s = any_known ? sum_eta : -1.0;
  snap.total_eta_partial = any_known && any_unknown;
  snap.recent_history = history_;
  snap.session_completed_count = session_completed_count_;
  snap.session_failed_count = session_failed_count_;
  return snap;
}

void JobManager::set_status(const std::string& s, double prog) {
  const double clamped = std::clamp(prog, 0.0, 1.0);
  progress_01_.store(clamped);
  ProgressHook hook_copy;
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    status_text_ = s;
    if (active_running_) {
      if (active_progress_updates_ == 0) {
        active_initial_progress_ = clamped;
      }
      ++active_progress_updates_;
    }
    hook_copy = progress_hook_;
  }
  if (hook_copy) {
    hook_copy(s, clamped);
  }
}

void JobManager::push_completed_locked(JobCompletionEvent ev) {
  completed_.push_back(std::move(ev));
}

void JobManager::push_notice_locked(NoticeSeverity sev, const std::string& title,
                                    const std::string& body, bool desktop_worthy) {
  QueueNotice n;
  n.severity = sev;
  n.title = title;
  n.body = body;
  n.desktop_worthy = desktop_worthy;
  notices_.push_back(std::move(n));
  if (notices_.size() > 32) notices_.erase(notices_.begin());
}

LivePreviewSnapshot JobManager::live_snapshot() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return snapshot_;
}

std::vector<JobCompletionEvent> JobManager::poll_completed() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  auto out = std::move(completed_);
  completed_.clear();
  return out;
}

std::vector<QueueNotice> JobManager::poll_notices() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  auto out = std::move(notices_);
  notices_.clear();
  return out;
}

void JobManager::ensure_dispatcher_locked() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  // Single-threaded WASM builds pump queued tasks synchronously via pump_one_sync().
  dispatcher_started_ = true;
#else
  if (!dispatcher_started_) {
    dispatcher_started_ = true;
    dispatcher_ = std::thread([this]() { dispatcher_loop(); });
  }
#endif
}

void JobManager::begin_active_task_locked(const QueuedTask& cur, size_t remaining_after_pop) {
  active_running_ = true;
  active_id_ = cur.id;
  active_project_id_ = cur.project_id;
  active_kind_val_ = cur.kind;
  active_eta_bucket_ = cur.eta_bucket;
  active_title_ = cur.title;
  active_work_units_ = std::max(1.0, cur.work_units);
  active_progress_updates_ = 0;
  active_initial_progress_ = 0.0;
  started_at_ = std::chrono::steady_clock::now();
  status_text_ = cur.initial_status;
  snapshot_ = LivePreviewSnapshot{};

  cancel_requested_.store(false);
  progress_01_.store(0.0);
  active_kind_.store(cur.kind);
  // Set running_ BEFORE decrementing queued_count_ so is_busy() never flickers false.
  running_.store(true);
  queued_count_.store(remaining_after_pop);

  if (cur.was_queued) {
    std::string body = "Starting #" + std::to_string(cur.id) + ": " + cur.title;
    if (remaining_after_pop > 0) {
      body += " (" + std::to_string(remaining_after_pop) + " left in queue)";
    }
    push_notice_locked(NoticeSeverity::Info, "Next queued job started", body, false);
  }
}

void JobManager::execute_task(QueuedTask cur) {
  ProgressHook hook_copy;
  std::string init_status;
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    hook_copy = progress_hook_;
    init_status = status_text_;
  }
  if (hook_copy) {
    hook_copy(init_status, 0.0);
  }

  JobCompletionEvent ev;
  ev.kind = cur.kind;
  ev.title = cur.title;
  try {
    ev = cur.task(cancel_requested_);
    if (ev.title.empty()) ev.title = cur.title;
  } catch (const JobCancelled&) {
    ev.success = false;
    ev.cancelled = true;
    ev.title = cur.title;
    ev.message = "Job cancelled by user.";
  } catch (const std::exception& e) {
    ev.success = false;
    ev.title = cur.title;
    ev.message = e.what();
  } catch (...) {
    ev.success = false;
    ev.title = cur.title;
    ev.message = "Unknown internal error during job execution.";
  }

  const double elapsed_s = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started_at_)
                               .count();

  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    ev.job_id = cur.id;
    ev.project_id = cur.project_id;
    ev.duration_seconds = elapsed_s;
    ev.remaining_in_queue = queue_.size();

    if (ev.success && elapsed_s >= 0.02 && cur.work_units > 0.0) {
      const double rate = elapsed_s / cur.work_units;
      auto it = ema_sec_per_unit_.find(cur.eta_bucket);
      if (it == ema_sec_per_unit_.end()) {
        ema_sec_per_unit_[cur.eta_bucket] = rate;
      } else {
        it->second = 0.45 * rate + 0.55 * it->second;
      }
    }

    if (ev.success) ++session_completed_count_;
    else if (!ev.cancelled) ++session_failed_count_;

    CompletedJobRecord rec;
    rec.id = cur.id;
    rec.kind = cur.kind;
    rec.title = cur.title;
    rec.message = ev.message;
    rec.success = ev.success;
    rec.cancelled = ev.cancelled;
    rec.duration_seconds = elapsed_s;
    history_.push_back(std::move(rec));
    if (history_.size() > 32) history_.erase(history_.begin());

    active_running_ = false;
    active_id_ = 0;
    active_project_id_ = 0;
    active_kind_val_ = JobKind::Idle;
    active_eta_bucket_ = 0;
    active_progress_updates_ = 0;
    active_initial_progress_ = 0.0;
    active_title_.clear();
    running_.store(false);
    active_kind_.store(JobKind::Idle);
    progress_01_.store(ev.success ? 1.0 : 0.0);
    status_text_ = queue_.empty()
        ? (ev.success ? "READY" : (ev.cancelled ? "CANCELLED" : "ERROR"))
        : "STARTING NEXT JOB...";

    double rem_eta = 0.0;
    bool has_rem_eta = false;
    for (const auto& q : queue_) {
      const double est = estimate_job_duration_locked(q.eta_bucket, q.work_units, 0.0);
      if (est >= 0.0) {
        rem_eta += est;
        has_rem_eta = true;
      }
    }

    if (ev.success) {
      if (queue_.empty()) {
        const std::string body =
            cur.title + " finished in " + format_duration_short(elapsed_s) +
            (cur.was_queued ? " — all queued work complete!" : ".");
        push_notice_locked(NoticeSeverity::Success,
                           cur.was_queued ? "Work Queue Complete" : "Job Complete",
                           body, true);
      } else {
        std::string body = cur.title + " done (" + format_duration_short(elapsed_s) + ") — " +
                           std::to_string(queue_.size()) + " remaining";
        if (has_rem_eta) body += ", ETA ~" + format_duration_short(rem_eta);
        push_notice_locked(NoticeSeverity::Success, "Queue Progress", body, true);
      }
    } else if (ev.cancelled) {
      push_notice_locked(NoticeSeverity::Warning, "Job Cancelled",
                         cur.title + " stopped (" + std::to_string(queue_.size()) + " queued).",
                         false);
    } else {
      push_notice_locked(NoticeSeverity::Error, "Job Failed",
                         cur.title + ": " + ev.message, true);
    }

    push_completed_locked(std::move(ev));
    if (queue_.empty()) {
      idle_cv_.notify_all();
    }
  }
}

bool JobManager::pump_one_sync() {
  QueuedTask cur;
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    if (shutting_down_ || active_running_ || queue_.empty()) {
      return false;
    }
    cur = std::move(queue_.front());
    queue_.pop_front();
    begin_active_task_locked(cur, queue_.size());
  }
  execute_task(std::move(cur));
  return true;
}

void JobManager::dispatcher_loop() {
  while (true) {
    QueuedTask cur;
    {
      std::unique_lock<std::mutex> lk(state_mutex_);
      queue_cv_.wait(lk, [this]() { return shutting_down_ || !queue_.empty(); });
      if (shutting_down_) break;

      cur = std::move(queue_.front());
      queue_.pop_front();
      begin_active_task_locked(cur, queue_.size());
    }
    execute_task(std::move(cur));
  }
}

bool JobManager::enqueue_task(
    JobKind kind, const std::string& title, const std::string& initial_status,
    double work_units,
    std::function<JobCompletionEvent(const std::atomic<bool>&)> task,
    int64_t project_id, int eta_subkind) {
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    if (shutting_down_) return false;
    ensure_dispatcher_locked();

    const bool will_queue = active_running_ || !queue_.empty();
    const int eta_bucket = make_eta_bucket(kind, eta_subkind);
    QueuedTask qt;
    qt.id = next_job_id_++;
    qt.project_id = project_id;
    qt.kind = kind;
    qt.eta_bucket = eta_bucket;
    qt.title = title.empty() ? initial_status : title;
    qt.initial_status = initial_status;
    qt.work_units = std::max(1.0, work_units);
    qt.was_queued = will_queue;
    qt.task = std::move(task);

    queue_.push_back(std::move(qt));
    queued_count_.store(queue_.size());

    if (will_queue) {
      const size_t pos = queue_.size();
      const double elapsed_s = active_running_
          ? std::chrono::duration<double>(std::chrono::steady_clock::now() - started_at_).count()
          : 0.0;
      const double est = estimate_job_duration_locked(eta_bucket, work_units, elapsed_s);
      std::string body = "Queued #" + std::to_string(pos) + ": " +
                         (title.empty() ? initial_status : title);
      if (est >= 0.0) body += " (est. " + format_duration_short(est) + ")";
      push_notice_locked(NoticeSeverity::Info, "Added to Work Queue", body, false);
    }
  }
  queue_cv_.notify_one();
  return true;
}

bool JobManager::launch_generic_task(
    JobKind kind, const std::string& label,
    std::function<JobCompletionEvent(const std::atomic<bool>&)> task,
    double work_units, const std::string& display_title,
    int64_t project_id) {
  return enqueue_task(kind, display_title.empty() ? label : display_title,
                      label, work_units, std::move(task), project_id);
}

bool JobManager::launch_single_simulation(
    dao::ProjectDao& dao, int64_t project_id,
    const MosaicConfigData& mosaic,
    const ConnectivityData& conn,
    const SurfaceData* surf,
    const RegionMappingData* rm,
    const ProjectionMatrixData* proj,
    const SensorsData* sensors,
    const std::vector<std::string>& inputs) {
  MosaicConfigData m_copy = mosaic;
  ConnectivityData c_copy = conn;
  std::optional<SurfaceData> s_copy = surf ? std::optional<SurfaceData>(*surf) : std::nullopt;
  std::optional<RegionMappingData> rm_copy = rm ? std::optional<RegionMappingData>(*rm) : std::nullopt;
  std::optional<ProjectionMatrixData> p_copy = proj ? std::optional<ProjectionMatrixData>(*proj) : std::nullopt;
  std::optional<SensorsData> sens_copy = sensors ? std::optional<SensorsData>(*sensors) : std::nullopt;

  double min_dt = 1.0;
  if (!m_copy.subnets.empty()) {
    min_dt = m_copy.subnets[0].dt;
    for (const auto& sn : m_copy.subnets) min_dt = std::min(min_dt, sn.dt);
  }
  const double sim_units =
      std::max(1.0, (m_copy.simulation_length_ms / std::max(1e-3, min_dt)) *
                        static_cast<double>(std::max<int64_t>(1, c_copy.number_of_regions)));
  const std::string sim_title =
      "Sim: " + m_copy.title + " (" + std::to_string(static_cast<int>(std::llround(m_copy.simulation_length_ms))) + "ms)";

  return enqueue_task(
      JobKind::SingleSimulation, sim_title, "Compiling Mosaic IR...", sim_units,
      [this, &dao, project_id, m_copy, c_copy, s_copy, rm_copy, p_copy, sens_copy, inputs](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::SingleSimulation;
        ev.title = "Single Simulation";

        for (auto& sn : m_copy.subnets) {
          upgrade_stochastic_integrator_if_noisy(sn);
        }

        std::string err;
        auto lowered = m_copy.lower_to_ir(
            c_copy,
            s_copy ? &(*s_copy) : nullptr,
            rm_copy ? &(*rm_copy) : nullptr,
            p_copy ? &(*p_copy) : nullptr,
            sens_copy ? &(*sens_copy) : nullptr,
            &err);
        if (!lowered) throw std::runtime_error(err);

        auto net = lowered->compiled_net;
        auto plan = lowered->monitor_plan;
        tvb::ir::IrRunner runner(net, plan);

        const int total_steps = lowered->total_steps;
        // P2#7: proportional chunk size (not a hard 50-step cap) so a long
        // simulation does ~20-40 progress/oscilloscope updates instead of
        // hundreds of advance()/drain() round-trips.
        const int chunk = std::clamp(total_steps / 40, 100, 1000);

        std::vector<std::vector<float>> buffers(lowered->mons.size());
        std::vector<int64_t> emitted_steps(lowered->mons.size(), 0);
        // P2#7: reserve each monitor accumulator for its maximum possible
        // emission count to avoid repeated reallocation across the drain loop.
        for (size_t mi = 0; mi < lowered->mons.size(); ++mi) {
          const auto& cm = plan->monitors[mi];
          // P2#7: cast operands to int64_t before multiplying so the element
          // count can't overflow 32-bit int on large grids (e.g. a 76-region
          // Raw monitor) before widening to the reserve() size_t. int64_t is
          // used (not long) because long is still 32-bit on Windows MSVC LLP64
          // (build_windows.bat) — int64_t is guaranteed 64-bit everywhere.
          const int64_t istep_l = std::max(int64_t{1}, static_cast<int64_t>(cm.istep));
          const int64_t n_voi_l = std::max(int64_t{1}, static_cast<int64_t>(cm.n_voi));
          const int64_t n_space_l = std::max(int64_t{1}, static_cast<int64_t>(cm.n_space));
          const int64_t n_modes_l = std::max(int64_t{1}, static_cast<int64_t>(cm.n_out_modes));
          const int64_t est = (static_cast<int64_t>(total_steps) / istep_l + 2) *
                              n_voi_l * n_space_l * n_modes_l;
          buffers[mi].reserve(static_cast<size_t>(std::max(int64_t{1}, est)));
        }
        // P2#7: throttle live oscilloscope snapshot writes to ~33ms.
        auto last_snap_ts = std::chrono::steady_clock::now();

        for (int step = 0; step < total_steps; step += chunk) {
          if (cancel.load()) throw JobCancelled();
          const int cur = std::min(chunk, total_steps - step);
          runner.advance(cur);
          auto drained = runner.drain();
          for (size_t mi = 0; mi < drained.size(); ++mi) {
            buffers[mi].insert(buffers[mi].end(), drained[mi].data.begin(), drained[mi].data.end());
            emitted_steps[mi] += drained[mi].n_emit;
          }
          // P2#7: update live oscilloscope snapshot only when something drained,
          // throttled to ~33ms (and always on the final chunk so we never
          // miss the last frame).
          const auto now_ts = std::chrono::steady_clock::now();
          const bool is_final = (step + cur >= total_steps);
          if (!drained.empty() && drained[0].n_emit > 0 &&
              (is_final ||
               std::chrono::duration<double>(now_ts - last_snap_ts).count() >= 0.033)) {
            const auto& cm = plan->monitors[0];
            const int n_chan = std::min(16, cm.n_space);
            const int stride = cm.n_voi * cm.n_space * cm.n_out_modes;
            const int avail_t = static_cast<int>(emitted_steps[0]);
            const int keep_t = std::min(avail_t, 400);
            const int t0 = avail_t - keep_t;
            std::lock_guard<std::mutex> lk(state_mutex_);
            snapshot_.n_time = keep_t;
            snapshot_.n_chan = n_chan;
            snapshot_.dt_ms = cm.period;
            snapshot_.trace_samples.resize(static_cast<size_t>(keep_t * n_chan));
            for (int ti = 0; ti < keep_t; ++ti) {
              for (int ch = 0; ch < n_chan; ++ch) {
                const size_t idx = static_cast<size_t>((t0 + ti) * stride + ch * cm.n_out_modes);
                snapshot_.trace_samples[static_cast<size_t>(ti * n_chan + ch)] =
                    (idx < buffers[0].size()) ? buffers[0][idx] : 0.0f;
              }
            }
            last_snap_ts = now_ts;
          }
          set_status("Simulating " + std::to_string(step + cur) + "/" + std::to_string(total_steps),
                     static_cast<double>(step + cur) / static_cast<double>(total_steps));
        }

        if (cancel.load()) throw JobCancelled();
        runner.finalize_partial_tails();
        auto tails = runner.drain();
        for (size_t mi = 0; mi < tails.size(); ++mi) {
          buffers[mi].insert(buffers[mi].end(), tails[mi].data.begin(), tails[mi].data.end());
          emitted_steps[mi] += tails[mi].n_emit;
        }

        const int64_t op_id = dao.register_operation(project_id, "MosaicSimulation", "4-FINISHED", inputs);
        std::vector<std::string> all_inputs = inputs;
        if (!c_copy.gid.is_null() && all_inputs.empty()) all_inputs.push_back(c_copy.gid.str());
        const std::string src_subj = (!m_copy.subject.empty() && m_copy.subject != "John Doe")
            ? m_copy.subject : c_copy.subject;
        const auto& src_tags = !m_copy.user_tags[0].empty() ? m_copy.user_tags : c_copy.user_tags;

        std::string last_store_err;
        for (size_t mi = 0; mi < plan->monitors.size(); ++mi) {
          const auto& cm = plan->monitors[mi];
          TimeSeriesData ts;
          ts.time_series_type = monitor_ts_type(m_copy.monitors[mi].kind);
          ts.title = m_copy.title + " - " + lowered->monitor_labels[mi];
          ts.subject = src_subj;
          ts.user_tags = src_tags;
          ts.shape = std::array<int64_t, 4>{
              std::max<int64_t>(1, emitted_steps[mi]), cm.n_voi, cm.n_space, cm.n_out_modes};
          ts.sample_period = cm.period;
          ts.connectivity_gid = c_copy.gid;
          if (ts.time_series_type == "TimeSeriesRegion" &&
              c_copy.region_labels.size() == static_cast<size_t>(cm.n_space)) {
            ts.space_labels = c_copy.region_labels;
          } else if (sens_copy && sens_copy->labels.size() == static_cast<size_t>(cm.n_space)) {
            ts.space_labels = sens_copy->labels;
            ts.sensors_gid = sens_copy->gid;
          }
          if (buffers[mi].empty()) {
            ts.data.assign(static_cast<size_t>(cm.n_voi * cm.n_space * cm.n_out_modes), 0.0f);
          } else {
            ts.data = std::move(buffers[mi]);
          }
          ts.configure();
          std::string herr;
          if (dao.store_timeseries(project_id, ts, op_id, all_inputs, &herr)) {
            ev.created_gids.push_back(ts.gid.str());
            ev.created_types.push_back(ts.type_name());
          } else if (!herr.empty()) {
            last_store_err = herr;
          }
        }
        ev.success = !ev.created_gids.empty();
        if (ev.success) {
          ev.message = "Completed " + std::to_string(total_steps) + " steps (" +
                       std::to_string(ev.created_gids.size()) + " TimeSeries saved).";
          if (!last_store_err.empty()) {
            ev.message += " Warning: " + last_store_err;
          }
        } else {
          ev.message = last_store_err.empty()
                           ? "Simulation produced no storable TimeSeries."
                           : ("Failed saving TimeSeries: " + last_store_err);
        }
        return ev;
      },
      project_id);
}

bool JobManager::launch_parameter_sweep(dao::ProjectDao& dao, int64_t project_id,
                                        SweepJobSpec spec) {
  int64_t est_pts = 1;
  std::string dims_str;
  for (size_t i = 0; i < spec.axes.size(); ++i) {
    est_pts *= std::max<int64_t>(1, static_cast<int64_t>(spec.axes[i].values.size()));
    if (i > 0) dims_str += "x";
    dims_str += std::to_string(spec.axes[i].values.size());
  }
  double min_dt = 1.0;
  if (!spec.mosaic.subnets.empty()) {
    min_dt = spec.mosaic.subnets[0].dt;
    for (const auto& sn : spec.mosaic.subnets) min_dt = std::min(min_dt, sn.dt);
  }
  const double sweep_units =
      std::max(1.0, static_cast<double>(est_pts) *
                        (spec.mosaic.simulation_length_ms / std::max(1e-3, min_dt)) *
                        static_cast<double>(std::max<int64_t>(1, spec.conn.number_of_regions)));
  const std::string title =
      "Sweep " + (dims_str.empty() ? std::to_string(est_pts) : dims_str) + " (" +
      std::to_string(est_pts) + " pts) — " + spec.mosaic.title;

  return enqueue_task(
      JobKind::ParameterSweep, title, "Compiling Sweep IR...", sweep_units,
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::ParameterSweep;
        ev.title = "Parameter Space Exploration";
        if (spec.axes.empty() || spec.axes.size() != spec.axis_targets.size()) {
          throw std::runtime_error("Sweep requires >=1 matched axis and target.");
        }

        for (auto& sn : spec.mosaic.subnets) {
          upgrade_stochastic_integrator_if_noisy(sn);
        }
        for (const auto& tgt : spec.axis_targets) {
          if (tgt.target == tvb::ir::OverrideTarget::SubnetNsig ||
              tgt.target == tvb::ir::OverrideTarget::SubnetNoiseScale) {
            if (tgt.target_idx >= 0 &&
                tgt.target_idx < static_cast<int>(spec.mosaic.subnets.size())) {
              auto& sn = spec.mosaic.subnets[static_cast<size_t>(tgt.target_idx)];
              if (sn.integrator == tvb::ir::IntegratorKind::Euler)
                sn.integrator = tvb::ir::IntegratorKind::EulerStochastic;
              else if (sn.integrator == tvb::ir::IntegratorKind::Heun)
                sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
              else if (sn.integrator == tvb::ir::IntegratorKind::Identity)
                sn.integrator = tvb::ir::IntegratorKind::IdentityStochastic;
            }
          }
        }

        std::string err;
        auto lowered = spec.mosaic.lower_to_ir(
            spec.conn,
            spec.surf ? &(*spec.surf) : nullptr,
            spec.rm ? &(*spec.rm) : nullptr,
            spec.proj ? &(*spec.proj) : nullptr,
            spec.sensors ? &(*spec.sensors) : nullptr,
            &err);
        if (!lowered) throw std::runtime_error(err);

        int64_t n_points = 1;
        for (const auto& ax : spec.axes) {
          if (ax.values.empty()) throw std::runtime_error("Empty sweep axis values.");
          n_points *= static_cast<int64_t>(ax.values.size());
        }
        if (n_points > 4096) throw std::runtime_error("Sweep grid exceeds 4096-point safety cap.");

        auto net = lowered->compiled_net;
        auto plan = lowered->monitor_plan;

        const auto recommend_width = [](int pts, int threads) -> int {
          const int hw = (threads > 0)
                             ? threads
                             : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
          if (pts <= hw) return 1;
          if (pts >= hw * 16) return 16;
          if (pts >= hw * 8) return 8;
          return 4;
        };

        const int eff_width =
            (spec.simd_width == 1 || spec.simd_width == 4 ||
             spec.simd_width == 8 || spec.simd_width == 16)
                ? spec.simd_width
                : recommend_width(static_cast<int>(n_points), spec.n_threads);

        tvb::ir::SweepConfig cfg;
        cfg.n_sweep = static_cast<int>(n_points);
        cfg.width = eff_width;
        cfg.n_threads = spec.n_threads;
        cfg.n_steps = lowered->total_steps;
        cfg.retain_traces = false;
        cfg.feature_monitor_indices = {0};
        cfg.feature_monitor_idx = 0;
        cfg.feature_names = {"mean", "std", "min", "max", "rms", "average_power"};
        cfg.feature_params.fs = 1000.0 / std::max(1e-6, plan->monitors[0].period);
        // P1#6: leave spatial_reduction == None here. The reduction in
        // reduce_obs_row_spatial collapses the RAW spatial observations to a
        // spatial-mean series (and NaNs if any region is non-finite), which
        // would change EVERY metric except "mean" — e.g. "std" would become
        // the temporal-std of the spatial-mean series, not the mean-of-region
        // stds the host-side averaging loop below currently produces. Since no
        // test numerically validates PSE metric values, a naive switch would be
        // a silent behavioral change; keep the safe per-region stats + host
        // averaging path for PSE.

        const size_t n_axes = spec.axes.size();
        cfg.overrides.resize(n_axes);
        for (size_t a = 0; a < n_axes; ++a) {
          cfg.overrides[a].target = spec.axis_targets[a].target;
          cfg.overrides[a].index = spec.axis_targets[a].target_idx;
          cfg.overrides[a].param_idx = spec.axis_targets[a].param_idx;
          cfg.overrides[a].node_idx = spec.axis_targets[a].node_idx;
          cfg.overrides[a].stim_idx = spec.axis_targets[a].stim_idx;
          cfg.overrides[a].values.resize(static_cast<size_t>(n_points));
        }

        // Cartesian expansion
        for (int64_t p = 0; p < n_points; ++p) {
          int64_t rem = p;
          for (int a = static_cast<int>(n_axes) - 1; a >= 0; --a) {
            const size_t sz = spec.axes[static_cast<size_t>(a)].values.size();
            const size_t idx = static_cast<size_t>(rem % static_cast<int64_t>(sz));
            rem /= static_cast<int64_t>(sz);
            cfg.overrides[static_cast<size_t>(a)].values[static_cast<size_t>(p)] =
                static_cast<float>(spec.axes[static_cast<size_t>(a)].values[idx]);
          }
        }

        tvb::ir::SweepRunner runner(net, plan, std::move(cfg));
        if (!spec.checkpoint_path.empty()) {
          std::error_code ec;
          if (std::filesystem::exists(spec.checkpoint_path, ec)) {
            std::ifstream ifs(spec.checkpoint_path, std::ios::binary | std::ios::ate);
            if (ifs) {
              const auto sz = ifs.tellg();
              if (sz > 0) {
                std::vector<uint8_t> buf(static_cast<size_t>(sz));
                ifs.seekg(0, std::ios::beg);
                if (ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
                  try {
                    const auto ckpt = tvb::ir::SweepCheckpoint::from_bytes(buf.data(), buf.size());
                    runner.restore(ckpt);
                  } catch (...) {
                    // Incompatible or stale checkpoint — start fresh cleanly.
                  }
                }
              }
            }
          }
        }
        const int total_groups = std::max(1, static_cast<int>((n_points + eff_width - 1) / eff_width));
        auto check_cb = [&]() {
          if (cancel.load()) throw JobCancelled();
        };
        auto progress_cb = [&](int done_groups, int tot_groups) {
          const int denom = std::max(1, tot_groups);
          set_status("Sweeping group " + std::to_string(done_groups) + "/" + std::to_string(denom),
                     static_cast<double>(done_groups) / static_cast<double>(denom));
        };
        set_status("Sweeping 0/" + std::to_string(total_groups) + " groups (W=" +
                       std::to_string(eff_width) + ")...",
                   0.0);
        tvb::ir::SweepResult res;
        try {
          int done_groups = 0;
          while (runner.run_groups(1, check_cb) > 0) {
            ++done_groups;
            const int denom = std::max(1, total_groups);
            set_status("Sweeping group " + std::to_string(done_groups) + "/" + std::to_string(denom),
                       std::min(1.0, static_cast<double>(done_groups) / static_cast<double>(denom)));
          }
          res = runner.result();
        } catch (const JobCancelled&) {
          if (!spec.checkpoint_path.empty()) {
            try {
              const auto bytes = runner.snapshot().to_bytes();
              const std::string tmp_path = spec.checkpoint_path + ".tmp";
              std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
              if (ofs) {
                ofs.write(reinterpret_cast<const char*>(bytes.data()),
                          static_cast<std::streamsize>(bytes.size()));
                ofs.close();
                std::error_code ec;
                std::filesystem::rename(tmp_path, spec.checkpoint_path, ec);
              }
            } catch (...) {
              // Best-effort checkpoint save on cancel/backgrounding.
            }
          }
          throw;
        }
        if (!spec.checkpoint_path.empty()) {
          std::error_code ec;
          std::filesystem::remove(spec.checkpoint_path, ec);
        }

        PseSweepGroupData pse;
        pse.title = "PSE (" + spec.mosaic.title + ")";
        pse.subject = (!spec.mosaic.subject.empty() && spec.mosaic.subject != "John Doe")
            ? spec.mosaic.subject : spec.conn.subject;
        pse.user_tags = !spec.mosaic.user_tags[0].empty() ? spec.mosaic.user_tags : spec.conn.user_tags;
        pse.mosaic_gid = spec.mosaic.gid;
        pse.axes = spec.axes;
        pse.n_points = n_points;
        pse.is_grid = true;
        pse.metric_names = {"mean", "std", "min", "max", "rms", "average_power"};
        const size_t n_metrics = pse.metric_names.size();
        pse.metric_values.assign(static_cast<size_t>(n_points) * n_metrics, 0.0);
        pse.valid_mask.assign(static_cast<size_t>(n_points), 1);

        if (!res.monitor_features.empty()) {
          const auto& mf = res.monitor_features[0];
          for (size_t m = 0; m < std::min(n_metrics, mf.size()); ++m) {
            const auto& fo = mf[m];
            const size_t row_elems = (fo.n_sweep > 0) ? (fo.data.size() / static_cast<size_t>(fo.n_sweep)) : 0;
            for (int64_t p = 0; p < n_points; ++p) {
              double sum = 0.0;
              size_t cnt = 0;
              const size_t base = static_cast<size_t>(p) * row_elems;
              for (size_t k = 0; k < row_elems; ++k) {
                const double v = fo.data[base + k];
                if (std::isfinite(v)) { sum += v; ++cnt; }
              }
              pse.metric_values[static_cast<size_t>(p) * n_metrics + m] =
                  (cnt > 0) ? sum / static_cast<double>(cnt) : 0.0;
            }
          }
        }
        if (res.had_non_finite.size() == static_cast<size_t>(n_points)) {
          for (int64_t p = 0; p < n_points; ++p) {
            pse.valid_mask[static_cast<size_t>(p)] = res.had_non_finite[static_cast<size_t>(p)] ? 0u : 1u;
          }
        }

        const int64_t op_id = dao.register_operation(project_id, "ParameterSpaceExploration", "4-FINISHED", spec.inputs);
        if (!dao.store_pse_group(project_id, pse, op_id, spec.inputs, &err)) {
          throw std::runtime_error(err);
        }
        ev.success = true;
        ev.created_gids.push_back(pse.gid.str());
        ev.created_types.push_back("DataTypeGroup");
        ev.message = "Completed " + std::to_string(n_points) + "-point SIMD sweep.";
        return ev;
      },
      project_id);
}

bool JobManager::launch_monte_carlo_bank(dao::ProjectDao& dao, int64_t project_id,
                                         MonteCarloJobSpec spec) {
  spec.n_sims = std::max<int64_t>(8, spec.n_sims);
  double min_dt = 1.0;
  if (!spec.mosaic.subnets.empty()) {
    min_dt = spec.mosaic.subnets[0].dt;
    for (const auto& sn : spec.mosaic.subnets) min_dt = std::min(min_dt, sn.dt);
  }
  const double mc_units =
      std::max(1.0, static_cast<double>(std::max<int64_t>(1, spec.n_sims)) *
                        (spec.mosaic.simulation_length_ms / std::max(1e-3, min_dt)) *
                        static_cast<double>(std::max<int64_t>(1, spec.conn.number_of_regions)));
  const std::string title =
      "MC Bank (" + std::to_string(spec.n_sims) + " sims) — " + spec.mosaic.title;

  return enqueue_task(
      JobKind::MonteCarloBank, title, "Building Monte Carlo Bank...", mc_units,
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::MonteCarloBank;
        ev.title = "SBI Monte Carlo Bank";

        for (auto& sn : spec.mosaic.subnets) {
          upgrade_stochastic_integrator_if_noisy(sn);
        }
        for (const auto& tgt : spec.targets) {
          if (tgt.target == tvb::ir::OverrideTarget::SubnetNsig ||
              tgt.target == tvb::ir::OverrideTarget::SubnetNoiseScale) {
            if (tgt.target_idx >= 0 &&
                tgt.target_idx < static_cast<int>(spec.mosaic.subnets.size())) {
              auto& sn = spec.mosaic.subnets[static_cast<size_t>(tgt.target_idx)];
              if (sn.integrator == tvb::ir::IntegratorKind::Euler)
                sn.integrator = tvb::ir::IntegratorKind::EulerStochastic;
              else if (sn.integrator == tvb::ir::IntegratorKind::Heun)
                sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
              else if (sn.integrator == tvb::ir::IntegratorKind::Identity)
                sn.integrator = tvb::ir::IntegratorKind::IdentityStochastic;
            }
          }
        }

        std::string err;
        auto lowered = spec.mosaic.lower_to_ir(
            spec.conn,
            spec.surf ? &(*spec.surf) : nullptr,
            spec.rm ? &(*spec.rm) : nullptr,
            spec.proj ? &(*spec.proj) : nullptr,
            spec.sensors ? &(*spec.sensors) : nullptr,
            &err);
        if (!lowered) throw std::runtime_error(err);

        auto net = lowered->compiled_net;
        auto plan = lowered->monitor_plan;

        tvb::infer::McFeatureSpec fspec;
        fspec.monitor_idx = std::clamp(spec.monitor_idx, 0, static_cast<int>(plan->monitors.size()) - 1);
        fspec.feature_names = spec.feature_names.empty()
            ? std::vector<std::string>{"mean", "std", "rms", "average_power"}
            : spec.feature_names;
        fspec.feature_params.fs = 1000.0 / std::max(1e-6, plan->monitors[static_cast<size_t>(fspec.monitor_idx)].period);
        fspec.feature_params.burn_in_ms = std::min(spec.burn_in_ms, 0.5 * spec.mosaic.simulation_length_ms);
        fspec.feature_params.spatial_reduction = tvb::SpatialReduction::MeanStd;
        if (!spec.conn.weights.empty()) fspec.feature_params.sc_tril = spec.conn.tril_weights();

        const int eff_width =
            (spec.simd_width == 1 || spec.simd_width == 4 ||
             spec.simd_width == 8 || spec.simd_width == 16)
                ? spec.simd_width
                : [](int pts, int threads) -> int {
                    const int hw = (threads > 0)
                                       ? threads
                                       : std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
                    if (pts <= hw) return 1;
                    if (pts >= hw * 16) return 16;
                    if (pts >= hw * 8) return 8;
                    return 4;
                  }(static_cast<int>(std::min<int64_t>(spec.n_sims, 1000000)),
                    spec.n_threads);

        tvb::infer::MonteCarloConfig mccfg;
        mccfg.n_sims = spec.n_sims;
        mccfg.chunk_size = 0;  // auto: max(4 * eff_threads * width, 128) for work-stealing
        mccfg.width = eff_width;
        mccfg.n_threads = spec.n_threads;
        mccfg.n_steps = lowered->total_steps;
        mccfg.master_seed = spec.master_seed;
        mccfg.noise_seed = spec.noise_seed;
        mccfg.discard_invalid = true;

        auto check_cb = [&]() {
          if (cancel.load()) throw JobCancelled();
        };

        std::atomic<int64_t> done_sims{0};
        std::atomic<int64_t> valid_sims{0};
        auto chunk_cb = [&](int64_t, const float*, const float*, const uint8_t* valid,
                            int64_t n_rows, int64_t) {
          if (cancel.load()) throw JobCancelled();
          done_sims.fetch_add(n_rows);
          int64_t v_chunk = 0;
          for (int64_t i = 0; i < n_rows; ++i) v_chunk += (valid[i] != 0) ? 1 : 0;
          const int64_t tot_v = valid_sims.fetch_add(v_chunk) + v_chunk;
          const int64_t tot_d = done_sims.load();
          {
            std::lock_guard<std::mutex> lk(state_mutex_);
            snapshot_.sim_attempted = tot_d;
            snapshot_.sim_valid = tot_v;
          }
          set_status("MC sims " + std::to_string(tot_d) + "/" + std::to_string(spec.n_sims) +
                         " (valid " + std::to_string(tot_v) + ")",
                     static_cast<double>(tot_d) / static_cast<double>(spec.n_sims));
        };

        auto res = tvb::infer::MonteCarloSweepRunner::run_with_dim(
            net, plan, spec.prior, spec.targets, {fspec}, mccfg, chunk_cb);

        SimulationBankData bank;
        bank.title = spec.bank_title;
        bank.subject = (!spec.mosaic.subject.empty() && spec.mosaic.subject != "John Doe")
            ? spec.mosaic.subject : spec.conn.subject;
        bank.user_tags = !spec.mosaic.user_tags[0].empty() ? spec.mosaic.user_tags : spec.conn.user_tags;
        bank.theta = std::move(res.theta);
        bank.features = std::move(res.features);
        bank.valid_mask = std::move(res.valid_mask);
        bank.n_sims = res.n_attempted;
        bank.n_valid = res.n_valid;
        bank.param_dim = res.param_dim;
        bank.feature_dim = res.feature_dim;
        bank.seed = spec.master_seed;
        bank.param_names = spec.param_names;
        bank.feature_names = res.feature_names;
        // P0#2: persist the true Stage-1 prior (spec.prior) into the bank so a
        // later load retains real prior support instead of a bare "{}".
        bank.prior_spec_json = (spec.prior_spec_json.empty() || spec.prior_spec_json == "{}")
            ? serialize_product_prior_json(spec.prior)
            : spec.prior_spec_json;
        if (spec.feature_config_json.empty() || spec.feature_config_json == "{}") {
          bank.feature_config_json = nlohmann::json({
              {"feature_names", fspec.feature_names},
              {"burn_in_ms", fspec.feature_params.burn_in_ms},
              {"spatial_reduction", "MeanStd"},
          }).dump();
        } else {
          bank.feature_config_json = spec.feature_config_json;
        }
        bank.simulator_gid = spec.mosaic.gid.str();

        const int64_t op_id = dao.register_operation(project_id, "MonteCarloBank", "4-FINISHED", spec.inputs);
        if (!dao.store_simulation_bank(project_id, bank, op_id, spec.inputs, &err)) {
          throw std::runtime_error(err);
        }
        ev.success = true;
        ev.created_gids.push_back(bank.gid.str());
        ev.created_types.push_back("SimulationBank");
        ev.message = "Generated SimulationBank (" + std::to_string(bank.n_valid) + "/" +
                     std::to_string(bank.n_sims) + " valid, F=" + std::to_string(bank.feature_dim) + ").";
        return ev;
      },
      project_id);
}

bool JobManager::launch_cde_training(dao::ProjectDao& dao, int64_t project_id,
                                     TrainPosteriorJobSpec spec) {
  const int cde_subkind = std::clamp(static_cast<int>(spec.cde_kind), 0, 15);
  const double cde_units = std::max(
      1.0, static_cast<double>(std::max(1, spec.train_cfg.n_epochs)) *
               static_cast<double>(std::max<int64_t>(1, spec.bank.n_valid)) *
               static_cast<double>(std::max(1, spec.est_params.ensemble_size)));
  const std::string title =
      "Train " + spec.estimator_name + " (" + std::to_string(spec.train_cfg.n_epochs) + " ep)";
  return enqueue_task(
      JobKind::CdeTraining, title, "Training " + spec.estimator_name + " Posterior...", cde_units,
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CdeTraining;
        ev.title = "Train Amortized Posterior";
        if (cancel.load()) throw JobCancelled();
        if (spec.bank.n_valid <= 4) {
          throw std::runtime_error("SimulationBank needs at least 5 valid simulations.");
        }

        // P0#2: load the true Stage-1 prior from the bank's serialized spec; only
        // fall back to a BoxUniform from observed theta for legacy banks missing prior_spec_json.
        tvb::infer::ProductPrior prior;
        const int D = static_cast<int>(spec.bank.param_dim);
        bool prior_loaded = false;
        if (!spec.bank.prior_spec_json.empty() && spec.bank.prior_spec_json != "{}") {
          if (auto restored = deserialize_product_prior_json(spec.bank.prior_spec_json, D);
              restored.has_value() && restored->dim() == D) {
            prior = std::move(*restored);
            prior.validate();
            prior_loaded = true;
          }
        }
        if (!prior_loaded)
        for (int d = 0; d < D; ++d) {
          double lo = 1e30, hi = -1e30;
          for (int64_t i = 0; i < spec.bank.n_valid; ++i) {
            const double v = spec.bank.theta[static_cast<size_t>(i * D + d)];
            lo = std::min(lo, v);
            hi = std::max(hi, v);
          }
          const double span = std::max(1e-3, hi - lo);
          const double pad = 0.02 * span;
          const std::string pname = (d < static_cast<int>(spec.bank.param_names.size()))
              ? spec.bank.param_names[static_cast<size_t>(d)]
              : ("theta_" + std::to_string(d));
          prior.dims.push_back(tvb::infer::PriorSpec1D::box_uniform(lo - pad, hi + pad, pname));
        }

        tvb::infer::NpePosterior post;
        set_status("Fitting " + spec.estimator_name + " x" +
                       std::to_string(spec.est_params.ensemble_size) + "...", 0.35);
        post.fit(prior, spec.bank.theta.data(), spec.bank.features.data(),
                 spec.bank.n_valid, static_cast<int>(spec.bank.feature_dim),
                 spec.cde_kind, spec.est_params, spec.train_cfg);

        if (cancel.load()) throw JobCancelled();

        AmortizedPosteriorData ap;
        ap.title = spec.title;
        ap.subject = spec.bank.subject;
        ap.user_tags = spec.bank.user_tags;
        ap.tvbn_blob = post.to_bytes();
        const auto lh = post.loss_histories();
        const auto vlh = post.val_loss_histories();
        if (!lh.empty()) ap.loss_history = lh[0];
        if (!vlh.empty()) ap.val_loss_history = vlh[0];
        ap.estimator_kind = spec.estimator_name;
        ap.ensemble_size = post.ensemble_size();
        ap.backend_kind = "cpp";
        ap.param_dim = post.param_dim();
        ap.feature_dim = post.feature_dim();
        ap.param_names = spec.bank.param_names;
        ap.feature_names = spec.bank.feature_names;
        ap.prior_spec_json = spec.bank.prior_spec_json;
        ap.feature_config_json = spec.bank.feature_config_json;
        ap.runtime_posterior = std::move(post);

        const int64_t op_id = dao.register_operation(project_id, "TrainCDE", "4-FINISHED", spec.inputs);
        std::string err;
        if (!dao.store_posterior(project_id, ap, op_id, spec.inputs, &err)) {
          throw std::runtime_error(err);
        }
        ev.success = true;
        ev.created_gids.push_back(ap.gid.str());
        ev.created_types.push_back("AmortizedPosterior");
        ev.message = "Trained " + ap.estimator_kind + " posterior (" +
                     std::to_string(ap.tvbn_blob.size() / 1024) + " KB TVBN).";
        return ev;
      },
      project_id, cde_subkind);
}

bool JobManager::launch_calibration(dao::ProjectDao& dao, int64_t project_id,
                                    CalibrationJobSpec spec) {
  spec.n_cal = std::max<int64_t>(1, spec.n_cal);
  spec.n_post_samples = std::max<int64_t>(10, spec.n_post_samples);
  const double cal_units = std::max(
      1.0, static_cast<double>(std::max<int64_t>(1, spec.n_cal)) *
               static_cast<double>(std::max<int64_t>(1, spec.n_post_samples)));
  const std::string title =
      "Calibrate (" + std::to_string(spec.n_cal) + " trials) — " + spec.posterior.title;
  return enqueue_task(
      JobKind::Calibration, title, "Running SBC & HPD Calibration...", cal_units,
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::Calibration;
        ev.title = "Posterior Calibration";

        std::string err;
        if (!spec.posterior.ensure_hydrated(&err)) throw std::runtime_error(err);
        const auto& post = *spec.posterior.runtime_posterior;
        const int D = post.param_dim();
        const int F = post.feature_dim();

        const int64_t n_cal = std::min<int64_t>(spec.n_cal, spec.heldout_or_bank.n_valid);
        if (n_cal < 4) throw std::runtime_error("Need at least 4 trials in bank for calibration.");

        // Use trailing rows of SimulationBank as held-out calibration trials
        const int64_t offset = spec.heldout_or_bank.n_valid - n_cal;
        std::vector<double> th_true(static_cast<size_t>(n_cal * D));
        std::vector<double> x_cal(static_cast<size_t>(n_cal * F));
        for (int64_t i = 0; i < n_cal; ++i) {
          for (int d = 0; d < D; ++d) {
            th_true[static_cast<size_t>(i * D + d)] =
                spec.heldout_or_bank.theta[static_cast<size_t>((offset + i) * D + d)];
          }
          for (int f = 0; f < F; ++f) {
            x_cal[static_cast<size_t>(i * F + f)] =
                spec.heldout_or_bank.features[static_cast<size_t>((offset + i) * F + f)];
          }
        }

        if (cancel.load()) throw JobCancelled();
        set_status("Computing SBC ranks (" + std::to_string(n_cal) + " trials)...", 0.25);
        auto ranks = tvb::infer::sbc_ranks_parallel(
            post, th_true.data(), x_cal.data(), n_cal, spec.n_post_samples, spec.seed);

        const std::vector<double> levels = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95};
        auto c_cov = tvb::infer::central_coverage_from_ranks(
            ranks.data(), n_cal, D, spec.n_post_samples, levels.data(), static_cast<int>(levels.size()));

        if (cancel.load()) throw JobCancelled();
        set_status("Computing joint HPD coverage...", 0.55);
        auto hpd_cov = tvb::infer::hpd_coverage_parallel(
            post, th_true.data(), x_cal.data(), n_cal, levels.data(),
            static_cast<int>(levels.size()), spec.n_post_samples, spec.seed + 17u);

        // Draw posterior samples per trial for shrinkage & z-score.
        // P1#5: sample all trials in parallel (mirroring sbc_ranks_parallel /
        // hpd_coverage_parallel, same per-trial seed) so we don't pay for a
        // redundant 3rd serial sampling pass. On cancel, workers skip remaining
        // trials; job thread re-checks right after.
        set_status("Computing shrinkage & z-score...", 0.80);
        std::vector<double> samples_all(static_cast<size_t>(n_cal * spec.n_post_samples * D));
        tvb::infer::infer_detail::parallel_for_index(n_cal, 0, [&](int64_t i) {
          if (cancel.load()) return;
          post.sample(x_cal.data() + i * F, 1, spec.n_post_samples,
                      spec.seed + 1000u + i,
                      samples_all.data() + i * spec.n_post_samples * D);
        });
        if (cancel.load()) throw JobCancelled();
        std::vector<double> prior_std(static_cast<size_t>(D), 1.0);
        for (int d = 0; d < D; ++d) {
          const auto& sp = post.prior().dims[static_cast<size_t>(d)];
          // P0#2: exact std per PriorKind (not just BoxUniform (high-low)/sqrt(12)).
          prior_std[static_cast<size_t>(d)] = std::max(1e-4, analytical_prior_std(sp));
        }
        std::vector<double> shrink, zscore;
        tvb::infer::shrinkage_zscore(samples_all.data(), th_true.data(), prior_std.data(),
                                     n_cal, spec.n_post_samples, D, shrink, zscore);

        // Per-parameter KS uniformity p-value
        std::vector<double> ks_pvals(static_cast<size_t>(D), 1.0);
        for (int d = 0; d < D; ++d) {
          std::vector<double> u(static_cast<size_t>(n_cal));
          for (int64_t i = 0; i < n_cal; ++i) {
            u[static_cast<size_t>(i)] = (static_cast<double>(ranks[static_cast<size_t>(i * D + d)]) + 0.5) /
                                        static_cast<double>(spec.n_post_samples + 1);
          }
          std::sort(u.begin(), u.end());
          ks_pvals[static_cast<size_t>(d)] = ks_uniform_pvalue(u);
        }

        PosteriorCalibrationData rep;
        rep.title = "Calibration (" + spec.posterior.title + ")";
        rep.subject = spec.posterior.subject;
        rep.user_tags = spec.posterior.user_tags;
        rep.sbc_ranks = std::move(ranks);
        rep.coverage_levels = levels;
        rep.central_coverage = std::move(c_cov);
        rep.hpd_coverage = std::move(hpd_cov);
        rep.shrinkage = std::move(shrink);
        rep.zscore = std::move(zscore);
        rep.ks_pvalues = std::move(ks_pvals);
        rep.param_names = spec.posterior.param_names;
        rep.n_calibration = n_cal;
        rep.n_posterior_samples = spec.n_post_samples;
        rep.param_dim = D;
        rep.min_ks_pvalue = rep.ks_pvalues.empty() ? 1.0
            : *std::min_element(rep.ks_pvalues.begin(), rep.ks_pvalues.end());

        const int64_t op_id = dao.register_operation(project_id, "CalibratePosterior", "4-FINISHED", spec.inputs);
        if (!dao.store_calibration(project_id, rep, op_id, spec.inputs, &err)) {
          throw std::runtime_error(err);
        }
        ev.success = true;
        ev.created_gids.push_back(rep.gid.str());
        ev.created_types.push_back("PosteriorCalibrationReport");
        ev.message = "Calibration done (" + std::to_string(n_cal) + " trials, min KS p=" +
                     std::to_string(rep.min_ks_pvalue) + ").";
        return ev;
      },
      project_id);
}

bool JobManager::launch_inference(dao::ProjectDao& dao, int64_t project_id,
                                  InferenceJobSpec spec) {
  spec.n_samples = std::max<int64_t>(10, spec.n_samples);
  const double inf_units = std::max(1.0, static_cast<double>(spec.n_samples));
  const std::string title =
      "Infer (" + std::to_string(spec.n_samples) + " samples) — " + spec.posterior.title;
  return enqueue_task(
      JobKind::Inference, title, "Sampling Amortized Posterior...", inf_units,
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::Inference;
        ev.title = "Amortized Inference";

        std::string err;
        if (!spec.posterior.ensure_hydrated(&err)) throw std::runtime_error(err);
        const auto& post = *spec.posterior.runtime_posterior;
        const int D = post.param_dim();
        const int F = post.feature_dim();
        if (static_cast<int>(spec.x_obs.size()) != F) {
          throw std::runtime_error("x_obs feature dimension mismatch (expected " +
                                   std::to_string(F) + ").");
        }
        for (double xv : spec.x_obs) {
          if (!std::isfinite(xv)) {
            throw std::runtime_error("Observed summary features contain NaN/Inf.");
          }
        }

        const int64_t N = std::max<int64_t>(50, spec.n_samples);
        std::vector<double> samples(static_cast<size_t>(N * D));
        std::vector<double> logp(static_cast<size_t>(N));

        set_status("Drawing " + std::to_string(N) + " posterior samples...", 0.35);
        post.sample(spec.x_obs.data(), 1, N, spec.seed, samples.data());
        post.log_prob(samples.data(), spec.x_obs.data(), N, true, logp.data());
        if (cancel.load()) throw JobCancelled();

        size_t best_idx = 0;
        for (size_t i = 1; i < logp.size(); ++i) {
          if (std::isfinite(logp[i]) && (!std::isfinite(logp[best_idx]) || logp[i] > logp[best_idx])) {
            best_idx = i;
          }
        }

        PosteriorResultData res;
        res.title = spec.title;
        res.subject = spec.posterior.subject;
        res.user_tags = spec.posterior.user_tags;
        for (const auto& ig : spec.inputs) {
          if (ig == spec.posterior.gid.str()) continue;
          if (auto irec = dao.find_record(ig)) {
            res.subject = irec->subject;
            res.user_tags = irec->user_tags;
            break;
          }
        }
        res.simulator_gid = spec.simulator_gid;
        res.n_samples = N;
        res.param_dim = D;
        res.param_names = spec.posterior.param_names;
        res.x_obs = spec.x_obs;
        res.ground_truth_theta = spec.ground_truth_theta;
        res.map_estimate.resize(static_cast<size_t>(D));
        res.posterior_mean.resize(static_cast<size_t>(D));
        res.posterior_std.resize(static_cast<size_t>(D));
        res.posterior_q05.resize(static_cast<size_t>(D));
        res.posterior_q50.resize(static_cast<size_t>(D));
        res.posterior_q95.resize(static_cast<size_t>(D));

        std::vector<double> col(static_cast<size_t>(N));
        for (int d = 0; d < D; ++d) {
          res.map_estimate[static_cast<size_t>(d)] = samples[best_idx * static_cast<size_t>(D) + d];
          double s = 0.0;
          for (int64_t i = 0; i < N; ++i) {
            const double v = samples[static_cast<size_t>(i * D + d)];
            col[static_cast<size_t>(i)] = v;
            s += v;
          }
          const double mu = s / static_cast<double>(N);
          res.posterior_mean[static_cast<size_t>(d)] = mu;
          double var = 0.0;
          for (double v : col) var += (v - mu) * (v - mu);
          res.posterior_std[static_cast<size_t>(d)] = std::sqrt(var / static_cast<double>(N));
          std::sort(col.begin(), col.end());
          res.posterior_q05[static_cast<size_t>(d)] = quantile_sorted(col, 0.05);
          res.posterior_q50[static_cast<size_t>(d)] = quantile_sorted(col, 0.50);
          res.posterior_q95[static_cast<size_t>(d)] = quantile_sorted(col, 0.95);
        }

        set_status("Computing active subspace eigendecomposition...", 0.75);
        std::vector<double> H_mat;
        post.active_subspace_matrix(spec.x_obs.data(), samples.data(),
                                    std::min<int64_t>(N, 256), H_mat,
                                    res.active_eigenvalues, res.active_eigenvectors);
        res.samples = std::move(samples);
        res.log_prob = std::move(logp);

        const int64_t op_id = dao.register_operation(project_id, "AmortizedInference", "4-FINISHED", spec.inputs);
        if (!dao.store_posterior_result(project_id, res, op_id, spec.inputs, &err)) {
          throw std::runtime_error(err);
        }
        ev.success = true;
        ev.created_gids.push_back(res.gid.str());
        ev.created_types.push_back("PosteriorResult");
        ev.message = "Inferred " + std::to_string(N) + " posterior samples & active subspace.";
        return ev;
      },
      project_id);
}

bool JobManager::launch_download_starter_pack(dao::ProjectDao& dao, int64_t project_id) {
  return enqueue_task(
      JobKind::Download, "Download TVB Starter Pack", "Downloading TVB Starter Pack...", 5.0,
      [this, &dao, project_id](const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::Download;
        ev.title = "Download Starter Pack";
        std::vector<std::string> gids;
        std::string err;
        auto cb = [this](const std::string& msg, double frac) {
          set_status(msg, frac);
        };
        if (!io::download_and_import_starter_pack(dao, project_id, &gids, &cancel, cb, &err)) {
          ev.cancelled = cancel.load();
          ev.message = err.empty() ? "Download failed" : err;
          return ev;
        }
        ev.success = true;
        ev.created_gids = std::move(gids);
        ev.created_types = {"Connectivity", "Surface", "RegionMapping", "SensorsEEG", "ProjectionSurfaceEEG"};
        ev.message = "Starter Pack downloaded & linked cleanly.";
        return ev;
      },
      project_id);
}

bool JobManager::launch_download_item(dao::ProjectDao& dao, int64_t project_id,
                                      const io::CatalogDataset& item) {
  return enqueue_task(
      JobKind::Download, "Download " + item.name, "Downloading " + item.name + "...", 1.0,
      [&dao, project_id, item](const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::Download;
        ev.title = "Download " + item.name;
        std::vector<std::string> gids;
        std::string err;
        if (!io::download_and_import_dataset(dao, project_id, item, &gids, &cancel, &err)) {
          ev.cancelled = cancel.load();
          ev.message = err.empty() ? "Download failed" : err;
          return ev;
        }
        ev.success = true;
        ev.created_gids = std::move(gids);
        ev.message = "Downloaded & imported " + item.name;
        return ev;
      },
      project_id);
}

bool JobManager::launch_synthetic_cohort_generation(dao::ProjectDao& dao, int64_t project_id,
                                                    int n_subjects, const std::string& cohort_tag,
                                                    double sim_length_ms) {
  const int count = std::clamp(n_subjects, 1, 64);
  const double len_ms = std::max(40.0, sim_length_ms);
  const std::string title = "Cohort Gen (" + std::to_string(count) + " subj)";
  return enqueue_task(
      JobKind::CohortBatch, title, "Generating Synthetic Cohort...",
      static_cast<double>(count) * len_ms,
      [this, &dao, project_id, count, cohort_tag, len_ms](
          const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CohortBatch;
        ev.title = "Synthetic Cohort";

        for (int i = 0; i < count; ++i) {
          if (cancel.load()) throw JobCancelled();
          char sub_buf[32];
          std::snprintf(sub_buf, sizeof(sub_buf), "sub-%02d", i + 1);
          const std::string subj(sub_buf);
          const std::string tag = cohort_tag.empty() ? ((i % 2 == 0) ? "CTRL" : "CASE") : cohort_tag;

          auto conn = ConnectivityData::make_synthetic_test(8, 0.20 + 0.018 * static_cast<double>(i));
          const double wscale = 0.85 + 0.05 * static_cast<double>(i);
          for (double& w : conn.weights) w *= wscale;
          conn.title = subj + "_Conn8";
          conn.subject = subj;
          conn.user_tags[0] = tag;

          auto mosaic = MosaicConfigData::make_default_for_connectivity(conn, "Generic2dOscillator");
          mosaic.title = subj + "_Mosaic";
          mosaic.subject = subj;
          mosaic.user_tags[0] = tag;
          mosaic.simulation_length_ms = len_ms;
          const double g_val = 0.06 + 0.025 * static_cast<double>(i);
          if (!mosaic.subnets.empty()) mosaic.subnets[0].intra_a = g_val;
          char gbuf[32];
          std::snprintf(gbuf, sizeof(gbuf), "G=%.3f", g_val);
          conn.user_tags[1] = gbuf;
          mosaic.user_tags[1] = gbuf;

          std::string err;
          auto lowered = mosaic.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
          if (!lowered) throw std::runtime_error(err);
          auto net = lowered->compiled_net;
          auto plan = lowered->monitor_plan;
          tvb::ir::IrRunner runner(net, plan);
          auto outs = runner.run(lowered->total_steps);
          runner.finalize_partial_tails();
          auto tails = runner.drain();
          for (size_t mi = 0; mi < std::min(outs.size(), tails.size()); ++mi) {
            outs[mi].data.insert(outs[mi].data.end(), tails[mi].data.begin(), tails[mi].data.end());
            outs[mi].n_emit += tails[mi].n_emit;
          }
          if (cancel.load()) throw JobCancelled();

          const int64_t op_id = dao.register_operation(project_id, "CohortSyntheticGen", "4-FINISHED", {});
          if (!dao.store_connectivity(project_id, conn, op_id, {}, &err)) throw std::runtime_error(err);
          if (!dao.store_mosaic(project_id, mosaic, &conn, op_id, {conn.gid.str()}, &err)) {
            throw std::runtime_error(err);
          }

          ev.created_gids.push_back(conn.gid.str());
          ev.created_types.push_back("Connectivity");
          ev.created_gids.push_back(mosaic.gid.str());
          ev.created_types.push_back("MosaicNetwork");

          if (!plan->monitors.empty()) {
            const auto& cm = plan->monitors[0];
            TimeSeriesData ts;
            ts.time_series_type = "TimeSeriesRegion";
            ts.title = subj + "_TimeSeries";
            ts.subject = subj;
            ts.user_tags = mosaic.user_tags;
            const int64_t n_emit = (!outs.empty()) ? outs[0].n_emit : 0;
            ts.shape = {std::max<int64_t>(1, n_emit), cm.n_voi, cm.n_space, cm.n_out_modes};
            ts.sample_period = cm.period;
            ts.connectivity_gid = conn.gid;
            ts.space_labels = conn.region_labels;
            if (!outs.empty() && !outs[0].data.empty()) ts.data = std::move(outs[0].data);
            else ts.data.assign(static_cast<size_t>(cm.n_voi * cm.n_space * cm.n_out_modes), 0.0f);
            ts.configure();
            if (!dao.store_timeseries(project_id, ts, op_id, {mosaic.gid.str(), conn.gid.str()}, &err)) {
              throw std::runtime_error(err);
            }
            ev.created_gids.push_back(ts.gid.str());
            ev.created_types.push_back("TimeSeriesRegion");
          }

          set_status("Cohort subject " + std::to_string(i + 1) + "/" + std::to_string(count),
                     static_cast<double>(i + 1) / static_cast<double>(count));
        }

        ev.success = true;
        ev.message = "Generated " + std::to_string(count) + "-subject cohort (" +
                     std::to_string(ev.created_gids.size()) + " datatypes).";
        return ev;
      },
      project_id, 1);
}

bool JobManager::launch_cohort_directory_import(dao::ProjectDao& dao, int64_t project_id,
                                                const std::string& dir_path,
                                                const std::string& cohort_tag) {
  return enqueue_task(
      JobKind::CohortBatch, "Cohort Dir Import", "Scanning Cohort Directory...", 10.0,
      [this, &dao, project_id, dir_path, cohort_tag](
          const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CohortBatch;
        ev.title = "Cohort Directory Import";

        const auto cands = io::scan_cohort_directory(dir_path);
        if (cands.empty()) {
          throw std::runtime_error("No importable neuroimaging files found in " + dir_path);
        }

        int n_files_ok = 0;
        for (size_t k = 0; k < cands.size(); ++k) {
          if (cancel.load()) throw JobCancelled();
          const auto& c = cands[k];
          auto res = io::import_file_auto(dao, project_id, c.path);
          if (res.ok) {
            ++n_files_ok;
            for (const auto& gid : res.imported_gids) {
              if (auto rec = dao.find_record(gid)) {
                const std::string final_subj =
                    (!rec->subject.empty() && rec->subject != "John Doe")
                        ? rec->subject : c.inferred_subject;
                auto tags = rec->user_tags;
                if (!cohort_tag.empty()) tags[0] = cohort_tag;
                dao.update_datatype_metadata(gid, rec->title, final_subj, rec->state, tags);
              }
              ev.created_gids.push_back(gid);
            }
            ev.created_types.insert(ev.created_types.end(),
                                    res.imported_types.begin(), res.imported_types.end());
          }
          set_status("Importing cohort " + std::to_string(k + 1) + "/" + std::to_string(cands.size()),
                     static_cast<double>(k + 1) / static_cast<double>(cands.size()));
        }

        if (n_files_ok == 0) {
          throw std::runtime_error("Failed importing scanned cohort files from " + dir_path);
        }
        ev.success = true;
        ev.message = "Imported " + std::to_string(n_files_ok) + "/" +
                     std::to_string(cands.size()) + " cohort files.";
        return ev;
      },
      project_id, 2);
}

bool JobManager::launch_cohort_analyzer(dao::ProjectDao& dao, int64_t project_id,
                                        const std::vector<std::string>& ts_gids,
                                        int analyzer_idx, int fcd_win, int fcd_step, int max_lag) {
  std::vector<std::string> unique_gids;
  std::set<std::string> seen;
  for (const auto& g : ts_gids) {
    if (!g.empty() && seen.insert(g).second) unique_gids.push_back(g);
  }
  const std::string title =
      "Cohort Analyzer (" + std::to_string(unique_gids.size()) + " TS)";
  return enqueue_task(
      JobKind::CohortBatch, title, "Running Cohort Batch Analyzer...",
      std::max(1.0, static_cast<double>(unique_gids.size())),
      [this, &dao, project_id, unique_gids, analyzer_idx, fcd_win, fcd_step, max_lag](
          const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CohortBatch;
        ev.title = "Cohort Batch Analyzer";
        if (unique_gids.empty()) throw std::runtime_error("No TimeSeries selected for cohort analysis.");

        std::vector<double> mean_acc;
        std::vector<int64_t> mean_shape;
        MatrixAnalysisData mean_tmpl;
        std::vector<std::string> mean_inputs;
        int mean_count = 0;
        std::string last_store_err;

        for (size_t i = 0; i < unique_gids.size(); ++i) {
          if (cancel.load()) throw JobCancelled();
          const std::string& gid = unique_gids[i];
          auto rec = dao.find_record(gid);
          auto ts = dao.load_timeseries(gid);
          if (!rec || !ts) continue;

          MatrixAnalysisData res;
          switch (analyzer_idx) {
            case 1: res = analyzers::compute_fcd(*ts, std::max(2, fcd_win), std::max(1, fcd_step)); break;
            case 2: res = analyzers::compute_cross_correlation(*ts, std::max(1, max_lag)); break;
            case 3: res = analyzers::compute_fourier_spectrum(*ts); break;
            case 4: res = analyzers::compute_coherence_spectrum(*ts); break;
            case 5: res = analyzers::compute_wavelet_scalogram(*ts); break;
            case 6: res = analyzers::compute_pca(*ts); break;
            case 0:
            default: res = analyzers::compute_pearson_fc(*ts); break;
          }
          res.subject = rec->subject;
          res.user_tags = rec->user_tags;
          if (!rec->subject.empty() && rec->subject != "John Doe") {
            res.title = rec->subject + " - " + res.analysis_kind;
          }

          std::string err;
          const int64_t op_id = dao.register_operation(project_id, res.analysis_kind, "4-FINISHED", {gid});
          if (dao.store_matrix_analysis(project_id, res, op_id, {gid}, &err)) {
            ev.created_gids.push_back(res.gid.str());
            ev.created_types.push_back(res.type_name());
            if (mean_count == 0) {
              mean_shape = res.shape;
              mean_acc = res.array_data;
              mean_tmpl = res;
              mean_inputs.push_back(res.gid.str());
              mean_count = 1;
            } else if (res.shape == mean_shape && res.array_data.size() == mean_acc.size()) {
              for (size_t k = 0; k < mean_acc.size(); ++k) mean_acc[k] += res.array_data[k];
              mean_inputs.push_back(res.gid.str());
              ++mean_count;
            }
          } else if (!err.empty()) {
            last_store_err = err;
          }
          set_status("Analyzed " + std::to_string(i + 1) + "/" + std::to_string(unique_gids.size()),
                     static_cast<double>(i + 1) / static_cast<double>(unique_gids.size()));
        }

        if (mean_count >= 2 && !mean_acc.empty()) {
          for (double& v : mean_acc) v /= static_cast<double>(mean_count);
          MatrixAnalysisData grp;
          grp.analysis_kind = mean_tmpl.analysis_kind;
          grp.title = "CohortMean_" + mean_tmpl.analysis_kind + "_N" + std::to_string(mean_count);
          grp.subject = "COHORT_MEAN";
          grp.user_tags[0] = "COHORT_MEAN";
          grp.shape = std::move(mean_shape);
          grp.array_data = std::move(mean_acc);
          grp.labels = mean_tmpl.labels;
          grp.frequencies = mean_tmpl.frequencies;
          grp.time_axis = mean_tmpl.time_axis;
          grp.connectivity_gid = mean_tmpl.connectivity_gid;
          std::string err;
          const int64_t mop = dao.register_operation(project_id, "CohortMean", "4-FINISHED", mean_inputs);
          if (dao.store_matrix_analysis(project_id, grp, mop, mean_inputs, &err)) {
            ev.created_gids.push_back(grp.gid.str());
            ev.created_types.push_back(grp.type_name());
          } else if (!err.empty()) {
            last_store_err = err;
          }
        }

        if (ev.created_gids.empty()) {
          throw std::runtime_error(last_store_err.empty()
                                       ? "Cohort analyzer produced no valid results."
                                       : ("Cohort analyzer failed: " + last_store_err));
        }
        ev.success = true;
        ev.message = "Analyzed " + std::to_string(mean_count) + " cohort TimeSeries" +
                     (mean_count >= 2 ? " + stored COHORT_MEAN." : ".");
        if (!last_store_err.empty()) {
          ev.message += " Warning: " + last_store_err;
        }
        return ev;
      },
      project_id, 3);
}

bool JobManager::launch_cohort_inference(dao::ProjectDao& dao, int64_t project_id,
                                         const AmortizedPosteriorData& posterior,
                                         const std::vector<std::string>& ts_gids,
                                         int64_t n_samples, double burn_in_ms,
                                         const ConnectivityData* fallback_conn) {
  AmortizedPosteriorData p_copy = posterior;
  std::optional<ConnectivityData> fconn_copy =
      fallback_conn ? std::optional<ConnectivityData>(*fallback_conn) : std::nullopt;
  std::vector<std::string> unique_gids;
  std::set<std::string> seen;
  for (const auto& g : ts_gids) {
    if (!g.empty() && seen.insert(g).second) unique_gids.push_back(g);
  }
  const std::string title =
      "Cohort SBI (" + std::to_string(unique_gids.size()) + " subj)";
  return enqueue_task(
      JobKind::CohortBatch, title, "Running Cohort Amortized SBI...",
      std::max(1.0, static_cast<double>(unique_gids.size()) *
                        static_cast<double>(std::max<int64_t>(50, n_samples))),
      [this, &dao, project_id, p_copy = std::move(p_copy), fconn_copy, unique_gids, n_samples, burn_in_ms](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CohortBatch;
        ev.title = "Cohort SBI Inference";
        if (unique_gids.empty()) throw std::runtime_error("No TimeSeries available for cohort SBI.");

        std::string err;
        if (!p_copy.ensure_hydrated(&err)) throw std::runtime_error(err);
        const auto& post = *p_copy.runtime_posterior;
        const int D = post.param_dim();
        const int F = post.feature_dim();

        std::vector<std::string> fnames = p_copy.feature_names.empty()
            ? std::vector<std::string>{"mean", "std", "rms", "average_power"}
            : p_copy.feature_names;
        double burn = burn_in_ms;
        if (!p_copy.feature_config_json.empty()) {
          nlohmann::json fj = nlohmann::json::parse(p_copy.feature_config_json, nullptr, false);
          if (fj.is_object()) {
            if (fj.contains("feature_names") && fj["feature_names"].is_array() && !fj["feature_names"].empty()) {
              fnames = fj["feature_names"].get<std::vector<std::string>>();
            }
            burn = fj.value("burn_in_ms", burn);
          }
        }

        const int64_t N = std::max<int64_t>(50, n_samples);
        std::string last_store_err;
        for (size_t si = 0; si < unique_gids.size(); ++si) {
          if (cancel.load()) throw JobCancelled();
          const std::string& ts_gid = unique_gids[si];
          auto rec = dao.find_record(ts_gid);
          auto ts = dao.load_timeseries(ts_gid);
          if (!rec || !ts || ts->shape[0] < 2) continue;

          std::optional<ConnectivityData> subj_c;
          const ConnectivityData* conn_ptr = nullptr;
          if (!ts->connectivity_gid.is_null()) {
            subj_c = dao.load_connectivity(ts->connectivity_gid.str());
            if (subj_c) conn_ptr = &(*subj_c);
          } else if (fconn_copy && !fconn_copy->weights.empty()) {
            conn_ptr = &(*fconn_copy);
          }

          std::string ferr;
          std::vector<double> x_obs =
              extract_ts_summary_features(*ts, fnames, burn, conn_ptr, &ferr);
          if (!ferr.empty()) last_store_err = ferr;
          if (static_cast<int>(x_obs.size()) != F) continue;
          for (double& xv : x_obs) {
            if (!std::isfinite(xv)) xv = 0.0;
          }

          std::vector<double> samples(static_cast<size_t>(N * D));
          std::vector<double> logp(static_cast<size_t>(N));
          post.sample(x_obs.data(), 1, N, 123u + static_cast<uint64_t>(si), samples.data());
          post.log_prob(samples.data(), x_obs.data(), N, true, logp.data());

          size_t best_idx = 0;
          for (size_t k = 1; k < logp.size(); ++k) {
            if (std::isfinite(logp[k]) && (!std::isfinite(logp[best_idx]) || logp[k] > logp[best_idx])) {
              best_idx = k;
            }
          }

          PosteriorResultData res;
          res.title = (!rec->subject.empty() && rec->subject != "John Doe")
              ? (rec->subject + " - SBI Posterior")
              : (ts->title + " - SBI Posterior");
          res.subject = rec->subject;
          res.user_tags = rec->user_tags;
          res.simulator_gid = ts_gid;
          res.n_samples = N;
          res.param_dim = D;
          res.param_names = p_copy.param_names;
          res.x_obs = std::move(x_obs);
          res.map_estimate.resize(static_cast<size_t>(D));
          res.posterior_mean.resize(static_cast<size_t>(D));
          res.posterior_std.resize(static_cast<size_t>(D));
          res.posterior_q05.resize(static_cast<size_t>(D));
          res.posterior_q50.resize(static_cast<size_t>(D));
          res.posterior_q95.resize(static_cast<size_t>(D));

          std::vector<double> col(static_cast<size_t>(N));
          for (int d = 0; d < D; ++d) {
            res.map_estimate[static_cast<size_t>(d)] = samples[best_idx * static_cast<size_t>(D) + d];
            double s = 0.0;
            for (int64_t k = 0; k < N; ++k) {
              const double v = samples[static_cast<size_t>(k * D + d)];
              col[static_cast<size_t>(k)] = v;
              s += v;
            }
            const double mu = s / static_cast<double>(N);
            res.posterior_mean[static_cast<size_t>(d)] = mu;
            double var = 0.0;
            for (double v : col) var += (v - mu) * (v - mu);
            res.posterior_std[static_cast<size_t>(d)] = std::sqrt(var / static_cast<double>(N));
            std::sort(col.begin(), col.end());
            res.posterior_q05[static_cast<size_t>(d)] = quantile_sorted(col, 0.05);
            res.posterior_q50[static_cast<size_t>(d)] = quantile_sorted(col, 0.50);
            res.posterior_q95[static_cast<size_t>(d)] = quantile_sorted(col, 0.95);
          }

          std::vector<double> H_mat;
          post.active_subspace_matrix(res.x_obs.data(), samples.data(),
                                      std::min<int64_t>(N, 256), H_mat,
                                      res.active_eigenvalues, res.active_eigenvectors);
          res.samples = std::move(samples);
          res.log_prob = std::move(logp);

          const std::vector<std::string> ins = {p_copy.gid.str(), ts_gid};
          const int64_t op_id = dao.register_operation(project_id, "CohortAmortizedInfer", "4-FINISHED", ins);
          std::string serr;
          if (dao.store_posterior_result(project_id, res, op_id, ins, &serr)) {
            ev.created_gids.push_back(res.gid.str());
            ev.created_types.push_back("PosteriorResult");
          } else if (!serr.empty()) {
            last_store_err = serr;
          }
          set_status("Cohort SBI " + std::to_string(si + 1) + "/" + std::to_string(unique_gids.size()),
                     static_cast<double>(si + 1) / static_cast<double>(unique_gids.size()));
        }

        if (ev.created_gids.empty()) {
          throw std::runtime_error(
              last_store_err.empty()
                  ? "Cohort SBI produced no matching PosteriorResults (check feature dims)."
                  : ("Cohort SBI failed: " + last_store_err));
        }
        ev.success = true;
        ev.message = "Completed amortized SBI for " + std::to_string(ev.created_gids.size()) + " cohort subjects.";
        if (!last_store_err.empty()) {
          ev.message += " Warning: " + last_store_err;
        }
        return ev;
      },
      project_id, 4);
}

}  // namespace app
}  // namespace tvb_gui
