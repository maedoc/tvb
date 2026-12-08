// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "job_manager.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "src/tvb_infer.hpp"
#include "src/tvb_mc_sampler.hpp"
#include "src/tvb_runner.hpp"
#include "src/tvb_sweep.hpp"

namespace tvb_gui {
namespace app {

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

}  // namespace

JobManager::~JobManager() {
  request_cancel();
  wait();
}

void JobManager::join_previous() {
  if (worker_.joinable()) worker_.join();
}

void JobManager::wait() {
  join_previous();
}

void JobManager::request_cancel() {
  cancel_requested_.store(true);
}

std::string JobManager::status_text() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return status_text_;
}

double JobManager::elapsed_seconds() const {
  if (!running_.load()) return 0.0;
  const auto dt = std::chrono::steady_clock::now() - started_at_;
  return std::chrono::duration<double>(dt).count();
}

void JobManager::set_status(const std::string& s, double prog) {
  progress_01_.store(std::clamp(prog, 0.0, 1.0));
  std::lock_guard<std::mutex> lk(state_mutex_);
  status_text_ = s;
}

void JobManager::push_completed(JobCompletionEvent ev) {
  std::lock_guard<std::mutex> lk(state_mutex_);
  completed_.push_back(std::move(ev));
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

bool JobManager::launch_generic_task(
    JobKind kind, const std::string& label,
    std::function<JobCompletionEvent(const std::atomic<bool>&)> task) {
  if (running_.load()) return false;
  join_previous();
  cancel_requested_.store(false);
  active_kind_.store(kind);
  running_.store(true);
  started_at_ = std::chrono::steady_clock::now();
  set_status(label, 0.0);
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    snapshot_ = LivePreviewSnapshot{};
  }

  worker_ = std::thread([this, kind, task = std::move(task)]() {
    JobCompletionEvent ev;
    ev.kind = kind;
    try {
      ev = task(cancel_requested_);
    } catch (const JobCancelled&) {
      ev.success = false;
      ev.cancelled = true;
      ev.message = "Job cancelled by user.";
    } catch (const std::exception& e) {
      ev.success = false;
      ev.message = e.what();
    }
    running_.store(false);
    active_kind_.store(JobKind::Idle);
    set_status(ev.success ? "READY" : (ev.cancelled ? "CANCELLED" : "ERROR"),
               ev.success ? 1.0 : 0.0);
    push_completed(std::move(ev));
  });
  return true;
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

  return launch_generic_task(
      JobKind::SingleSimulation, "Compiling Mosaic IR...",
      [this, &dao, project_id, m_copy, c_copy, s_copy, rm_copy, p_copy, sens_copy, inputs](
          const std::atomic<bool>& cancel) -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::SingleSimulation;
        ev.title = "Single Simulation";

        std::string err;
        auto lowered = m_copy.lower_to_ir(
            c_copy,
            s_copy ? &(*s_copy) : nullptr,
            rm_copy ? &(*rm_copy) : nullptr,
            p_copy ? &(*p_copy) : nullptr,
            sens_copy ? &(*sens_copy) : nullptr,
            &err);
        if (!lowered) throw std::runtime_error(err);

        auto net = tvb::ir::compile_network(lowered->net);
        auto plan = tvb::ir::plan_monitors(net, lowered->mons);
        tvb::ir::IrRunner runner(net, plan);

        const int total_steps = lowered->total_steps;
        const int chunk = std::max(1, std::min(50, total_steps / 20 + 1));

        std::vector<std::vector<float>> buffers(lowered->mons.size());
        std::vector<int64_t> emitted_steps(lowered->mons.size(), 0);

        for (int step = 0; step < total_steps; step += chunk) {
          if (cancel.load()) throw JobCancelled();
          const int cur = std::min(chunk, total_steps - step);
          runner.advance(cur);
          auto drained = runner.drain();
          for (size_t mi = 0; mi < drained.size(); ++mi) {
            buffers[mi].insert(buffers[mi].end(), drained[mi].data.begin(), drained[mi].data.end());
            emitted_steps[mi] += drained[mi].n_emit;
          }
          // Update live oscilloscope snapshot from monitor 0
          if (!drained.empty() && !buffers[0].empty()) {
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

        for (size_t mi = 0; mi < plan->monitors.size(); ++mi) {
          const auto& cm = plan->monitors[mi];
          TimeSeriesData ts;
          ts.time_series_type = monitor_ts_type(m_copy.monitors[mi].kind);
          ts.title = m_copy.title + " - " + lowered->monitor_labels[mi];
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
          }
        }
        ev.success = !ev.created_gids.empty();
        ev.message = "Completed " + std::to_string(total_steps) + " steps (" +
                     std::to_string(ev.created_gids.size()) + " TimeSeries saved).";
        return ev;
      });
}

bool JobManager::launch_parameter_sweep(dao::ProjectDao& dao, int64_t project_id,
                                        SweepJobSpec spec) {
  return launch_generic_task(
      JobKind::ParameterSweep, "Compiling Sweep IR...",
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::ParameterSweep;
        ev.title = "Parameter Space Exploration";
        if (spec.axes.empty() || spec.axes.size() != spec.axis_targets.size()) {
          throw std::runtime_error("Sweep requires >=1 matched axis and target.");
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

        auto net = tvb::ir::compile_network(lowered->net);
        auto plan = tvb::ir::plan_monitors(net, lowered->mons);

        tvb::ir::SweepConfig cfg;
        cfg.n_sweep = static_cast<int>(n_points);
        cfg.width = spec.simd_width;
        cfg.n_threads = spec.n_threads;
        cfg.n_steps = lowered->total_steps;
        cfg.retain_traces = false;
        cfg.feature_monitor_indices = {0};
        cfg.feature_monitor_idx = 0;
        cfg.feature_names = {"mean", "std", "min", "max", "rms", "average_power"};
        cfg.feature_params.fs = 1000.0 / std::max(1e-6, plan->monitors[0].period);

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
        const int total_groups = std::max(1, static_cast<int>((n_points + spec.simd_width - 1) / spec.simd_width));
        int done_groups = 0;
        auto check_cb = [&]() {
          if (cancel.load()) throw JobCancelled();
        };
        while (!runner.is_done()) {
          if (cancel.load()) throw JobCancelled();
          done_groups += runner.run_groups(1, check_cb);
          set_status("Sweeping group " + std::to_string(done_groups) + "/" + std::to_string(total_groups),
                     static_cast<double>(done_groups) / static_cast<double>(total_groups));
        }
        const auto res = runner.result();

        PseSweepGroupData pse;
        pse.title = "PSE (" + spec.mosaic.title + ")";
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
      });
}

bool JobManager::launch_monte_carlo_bank(dao::ProjectDao& dao, int64_t project_id,
                                         MonteCarloJobSpec spec) {
  return launch_generic_task(
      JobKind::MonteCarloBank, "Building Monte Carlo Bank...",
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::MonteCarloBank;
        ev.title = "SBI Monte Carlo Bank";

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

        auto net = tvb::ir::compile_network(lowered->net);
        auto plan = tvb::ir::plan_monitors(net, lowered->mons);

        tvb::infer::McFeatureSpec fspec;
        fspec.monitor_idx = std::clamp(spec.monitor_idx, 0, static_cast<int>(plan->monitors.size()) - 1);
        fspec.feature_names = spec.feature_names.empty()
            ? std::vector<std::string>{"mean", "std", "rms", "average_power"}
            : spec.feature_names;
        fspec.feature_params.fs = 1000.0 / std::max(1e-6, plan->monitors[static_cast<size_t>(fspec.monitor_idx)].period);
        fspec.feature_params.burn_in_ms = std::min(spec.burn_in_ms, 0.5 * spec.mosaic.simulation_length_ms);
        fspec.feature_params.spatial_reduction = tvb::SpatialReduction::MeanStd;
        if (!spec.conn.weights.empty()) fspec.feature_params.sc_tril = spec.conn.tril_weights();

        tvb::infer::MonteCarloConfig mccfg;
        mccfg.n_sims = spec.n_sims;
        mccfg.chunk_size = std::min<int64_t>(64, std::max<int64_t>(16, spec.n_sims / 4));
        mccfg.n_steps = lowered->total_steps;
        mccfg.master_seed = spec.master_seed;
        mccfg.noise_seed = spec.noise_seed;
        mccfg.discard_invalid = true;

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
        bank.prior_spec_json = spec.prior_spec_json;
        bank.feature_config_json = spec.feature_config_json;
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
      });
}

bool JobManager::launch_cde_training(dao::ProjectDao& dao, int64_t project_id,
                                     TrainPosteriorJobSpec spec) {
  return launch_generic_task(
      JobKind::CdeTraining, "Training " + spec.estimator_name + " Posterior...",
      [this, &dao, project_id, spec = std::move(spec)](
          const std::atomic<bool>& cancel) mutable -> JobCompletionEvent {
        JobCompletionEvent ev;
        ev.kind = JobKind::CdeTraining;
        ev.title = "Train Amortized Posterior";
        if (cancel.load()) throw JobCancelled();
        if (spec.bank.n_valid <= 4) {
          throw std::runtime_error("SimulationBank needs at least 5 valid simulations.");
        }

        // Reconstruct ProductPrior bounded safely around observed bank support + 1% margin
        tvb::infer::ProductPrior prior;
        const int D = static_cast<int>(spec.bank.param_dim);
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
      });
}

bool JobManager::launch_calibration(dao::ProjectDao& dao, int64_t project_id,
                                    CalibrationJobSpec spec) {
  return launch_generic_task(
      JobKind::Calibration, "Running SBC & HPD Calibration...",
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

        // Draw posterior samples per trial for shrinkage & z-score
        set_status("Computing shrinkage & z-score...", 0.80);
        std::vector<double> samples_all(static_cast<size_t>(n_cal * spec.n_post_samples * D));
        for (int64_t i = 0; i < n_cal; ++i) {
          post.sample(x_cal.data() + i * F, 1, spec.n_post_samples, spec.seed + 1000u + i,
                      samples_all.data() + i * spec.n_post_samples * D);
        }
        std::vector<double> prior_std(static_cast<size_t>(D), 1.0);
        for (int d = 0; d < D; ++d) {
          const auto& sp = post.prior().dims[static_cast<size_t>(d)];
          prior_std[static_cast<size_t>(d)] = std::max(1e-4, (sp.high - sp.low) / std::sqrt(12.0));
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
      });
}

bool JobManager::launch_inference(dao::ProjectDao& dao, int64_t project_id,
                                  InferenceJobSpec spec) {
  return launch_generic_task(
      JobKind::Inference, "Sampling Amortized Posterior...",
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
      });
}

bool JobManager::launch_download_starter_pack(dao::ProjectDao& dao, int64_t project_id) {
  return launch_generic_task(
      JobKind::Download, "Downloading TVB Starter Pack...",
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
      });
}

bool JobManager::launch_download_item(dao::ProjectDao& dao, int64_t project_id,
                                      const io::CatalogDataset& item) {
  return launch_generic_task(
      JobKind::Download, "Downloading " + item.name + "...",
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
      });
}

}  // namespace app
}  // namespace tvb_gui
