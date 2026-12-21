// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <miniz.h>

#include "../src/analyzers/native_analyzers.hpp"
#include "../src/app/job_manager.hpp"
#include "../src/core/datatypes.hpp"
#include "../src/core/resource_monitor.hpp"
#include "../src/dao/h5_io.hpp"
#include "../src/dao/project_dao.hpp"
#include "../src/io/data_downloader.hpp"
#include "../src/io/importers.hpp"
#include "../src/viz/brain_mesh_builder.hpp"
#include "../src/viz/plots_2d.hpp"
#include "../src/workbench/session_dag.hpp"
#include "../src/workbench/workbench_session.hpp"
#include <tvb/sbi/tvb_infer.hpp>
#include <tvb/sbi/tvb_mc_sampler.hpp>
#include <tvb/models/tvb_model_registry.hpp>
#include <tvb/sim/tvb_runner.hpp>
#include <tvb/sim/tvb_sweep.hpp>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

struct TestEntry {
  const char* name;
  void (*fn)();
};

std::vector<TestEntry>& test_registry() {
  static std::vector<TestEntry> r;
  return r;
}

struct TestRegistrar {
  TestRegistrar(const char* n, void (*fn)()) { test_registry().push_back({n, fn}); }
};

#define TVB_TEST(name)                                   \
  static void test_##name();                             \
  static TestRegistrar reg_##name(#name, &test_##name);  \
  static void test_##name()

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #cond    \
                << "\n";                                                       \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
  do {                                                                         \
    const double va = static_cast<double>(a);                                  \
    const double vb = static_cast<double>(b);                                  \
    if (!(std::isfinite(va) && std::isfinite(vb) && std::fabs(va - vb) <= tol)) { \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " << #a       \
                << " (" << va << ") != " << #b << " (" << vb << ")\n";         \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

std::vector<fs::path>& temp_dirs_to_cleanup() {
  static std::vector<fs::path> dirs;
  return dirs;
}

fs::path fresh_temp_dir(const std::string& tag) {
  const std::string uniq = tvb_gui::Uuid::generate().str().substr(0, 8);
  fs::path p = fs::temp_directory_path() / ("tvb_gui_test_" + tag + "_" + uniq);
  std::error_code ec;
  fs::remove_all(p, ec);
  fs::create_directories(p, ec);
  temp_dirs_to_cleanup().push_back(p);
  return p;
}

TVB_TEST(uuid_and_model_catalog) {
  auto u1 = tvb_gui::Uuid::generate();
  auto u2 = tvb_gui::Uuid::generate();
  CHECK(!u1.is_null());
  CHECK(u1 != u2);

  const std::string urn = u1.to_urn();
  CHECK(urn.rfind("urn:uuid:", 0) == 0);
  auto parsed = tvb_gui::Uuid::parse(urn);
  CHECK(parsed.has_value());
  CHECK(*parsed == u1);
  CHECK(tvb_gui::Uuid::from_string(u1.str()) == u1);

  const auto& cat = tvb_gui::builtin_model_catalog();
  CHECK(cat.size() == 30u);
  const auto& reg = tvb::ir::ModelRegistry::instance();
  for (const auto& entry : cat) {
    const auto* info = reg.find_by_name(entry.name);
    CHECK(info != nullptr);
    if (info) {
      CHECK(static_cast<int>(entry.svar_names.size()) == info->n_svar);
      CHECK(static_cast<int>(entry.params.size()) == info->n_parm);
    }
  }
}

TVB_TEST(mosaic_multirate_ir_and_sim) {
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
  CHECK(conn.validate());

  tvb_gui::MosaicConfigData mosaic;
  mosaic.connectivity_gid = conn.gid;
  mosaic.conduction_speed = 4.0;
  mosaic.simulation_length_ms = 50.0;

  tvb_gui::SubnetworkConfig sn0;
  sn0.name = "Cortex_Fast";
  sn0.node_indices = {0, 1, 2};
  sn0.dt = 0.25;
  sn0.integrator = tvb::ir::IntegratorKind::HeunStochastic;
  sn0.noise_nsig = 0.002;
  sn0.apply_model_defaults("Generic2dOscillator");

  tvb_gui::SubnetworkConfig sn1;
  sn1.name = "Thalamus_JR";
  sn1.node_indices = {3, 4, 5};
  sn1.dt = 0.5;
  sn1.integrator = tvb::ir::IntegratorKind::Heun;
  sn1.apply_model_defaults("JansenRit");
  sn1.intra_coupling_kind = tvb::ir::CouplingKind::SigmoidalJansenRit;
  sn1.intra_a = 0.5;

  mosaic.subnets = {sn0, sn1};

  tvb_gui::InterProjectionConfig ip;
  ip.name = "cortico_thalamic";
  ip.src_subnet = 0;
  ip.tgt_subnet = 1;
  ip.src_cvar = 0;
  ip.tgt_cvar = 0;
  ip.coupling_kind = tvb::ir::CouplingKind::Linear;
  ip.coupling_a = 0.12;
  mosaic.inter_projections = {ip};

  tvb_gui::MonitorConfig m_tavg;
  m_tavg.kind = tvb::ir::MonitorKind::TemporalAverage;
  m_tavg.period = 2.0;
  m_tavg.voi_indices = {0};

  tvb_gui::MonitorConfig m_bw;
  m_bw.kind = tvb::ir::MonitorKind::BalloonWindkessel;
  m_bw.period = 10.0;
  m_bw.voi_indices = {0};
  mosaic.monitors = {m_tavg, m_bw};

  std::string err;
  auto lowered = mosaic.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
  CHECK(lowered.has_value());
  if (!lowered) {
    std::cerr << "lower_to_ir failed: " << err << "\n";
    return;
  }

  auto net = tvb::ir::compile_network(lowered->net);
  auto plan = tvb::ir::plan_monitors(net, lowered->mons);
  tvb::ir::IrRunner runner(net, plan);
  auto outs = runner.run(lowered->total_steps);
  CHECK(outs.size() == 2u);
  CHECK(outs[0].n_emit > 0);
  CHECK(outs[1].n_emit > 0);
  for (float v : outs[0].data) CHECK(std::isfinite(v));

  const std::string spec_json = mosaic.to_json_spec();
  auto restored = tvb_gui::MosaicConfigData::from_json_spec(spec_json);
  CHECK(restored.subnets.size() == 2u);
  CHECK(restored.inter_projections.size() == 1u);
  CHECK(restored.monitors.size() == 2u);
  CHECK(!mosaic.available_sweep_params().empty());
}

// P0#1 regression: lower_to_ir() must populate SubnetSpec::node_indices so that
// global monitors gather outputs in connectivity order 0..N-1 (plan_monitors'
// strict permutation), NOT in subnet-concatenation order. Without the fix, a
// 2-subnet Mosaic with interleaved regions ({0,2,4}/{1,3,5}) scrambles every
// Global TimeSeries channel, ProjectionMatrix / EEG gain column, and the
// BalloonWindkessel drive relative to ConnectivityData::region_labels.
TVB_TEST(mosaic_global_monitor_node_indices_connectivity_order) {
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
  CHECK(conn.validate());

  tvb_gui::MosaicConfigData mosaic;
  mosaic.connectivity_gid = conn.gid;
  mosaic.conduction_speed = 4.0;
  mosaic.simulation_length_ms = 80.0;
  mosaic.seed = 7u;

  // Two interleaved subnetworks on the shared 6-region connectivity.
  tvb_gui::SubnetworkConfig sn0;
  sn0.name = "EvenRegions";
  sn0.node_indices = {0, 2, 4};  // local j -> global {0,2,4}
  sn0.dt = 0.5;
  sn0.integrator = tvb::ir::IntegratorKind::Heun;  // deterministic
  sn0.noise_nsig = 0.0;
  sn0.apply_model_defaults("Generic2dOscillator");
  // Drive local node 1 of subnet 0 -> global region 2 only.
  sn0.stim_enabled = true;
  sn0.stim_local_nodes = {1};
  sn0.stim_amp = 3.0;
  sn0.stim_onset = 2.0;
  sn0.stim_duration = 60.0;
  sn0.stim_period = 10.0;

  tvb_gui::SubnetworkConfig sn1;
  sn1.name = "OddRegions";
  sn1.node_indices = {1, 3, 5};  // local j -> global {1,3,5}
  sn1.dt = 0.5;
  sn1.integrator = tvb::ir::IntegratorKind::Heun;  // deterministic
  sn1.noise_nsig = 0.0;
  sn1.apply_model_defaults("Generic2dOscillator");

  mosaic.subnets = {sn0, sn1};

  // Single-VOI Global Raw monitor that observes all 6 global nodes.
  tvb_gui::MonitorConfig m_raw;
  m_raw.kind = tvb::ir::MonitorKind::Raw;
  m_raw.voi_indices = {0};
  mosaic.monitors = {m_raw};

  std::string err;
  auto lowered =
      mosaic.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
  CHECK(lowered.has_value());
  if (!lowered) {
    std::cerr << "lower_to_ir failed: " << err << "\n";
    return;
  }

  // (1) The lowering must carry node_indices through to the IR NetworkSpec.
  CHECK(lowered->net.subnets.size() == 2u);
  {
    std::vector<int32_t> want0{0, 2, 4};
    std::vector<int32_t> want1{1, 3, 5};
    CHECK(lowered->net.subnets[0].node_indices == want0);
    CHECK(lowered->net.subnets[1].node_indices == want1);
  }

  // (2) The Global monitor gather map must be the connectivity-order permutation:
  //     local j of subnet s -> global node_indices[s][j]. In particular the
    //     subnet-0 local-1 entry -> global 2 (not 1) and subnet-1 local-0 ->
    //     global 1 (not 3). Pre-fix concatenation would swap these.
  auto net = tvb::ir::compile_network(lowered->net);
  auto plan = tvb::ir::plan_monitors(net, lowered->mons);
  bool found_global_raw = false;
  for (const auto& cm : plan->monitors) {
    if (cm.scope == tvb::ir::MonitorScope::Global &&
        cm.kind == tvb::ir::MonitorKind::Raw) {
      found_global_raw = true;
      CHECK(cm.use_gather_map);
      CHECK(cm.gather_map.size() == 6u);
      std::vector<uint8_t> seen(6, 0);
      for (const auto& ge : cm.gather_map) {
        if (ge.global_node >= 0 && ge.global_node < 6) {
          seen[static_cast<size_t>(ge.global_node)] = 1;
        }
      }
      bool bijection = true;
      for (uint8_t f : seen)
        if (f == 0) bijection = false;
      CHECK(bijection);
      // Subnet-major ordering: index = s*3 + j.
      CHECK(cm.gather_map[0].global_node == 0);
      CHECK(cm.gather_map[1].global_node == 2);  // not 1
      CHECK(cm.gather_map[2].global_node == 4);
      CHECK(cm.gather_map[3].global_node == 1);  // not 3
      CHECK(cm.gather_map[4].global_node == 3);
      CHECK(cm.gather_map[5].global_node == 5);
    }
  }
  CHECK(found_global_raw);

  // (3) Simulation-level: a pulse-train stimulus onto global region 2 (subnet-0
  //     local node 1) must appear on TimeSeries channel 2, not channel 1.
  tvb::ir::IrRunner runner(net, plan);
  auto outs = runner.run(lowered->total_steps);
  CHECK(outs.size() == 1u);
  if (outs.size() == 1u) {
    std::vector<double> ch(6, 0.0);
    bool all_finite = true;
    for (float v : outs[0].data) {
      if (!std::isfinite(v)) all_finite = false;
    }
    for (const auto& dr : outs) {
      for (size_t k = 0; k < dr.data.size(); ++k) {
        const int g = static_cast<int>(k % 6u);
        const double a = std::fabs(static_cast<double>(dr.data[k]));
        if (a > ch[static_cast<size_t>(g)]) ch[static_cast<size_t>(g)] = a;
      }
    }
    CHECK(all_finite);
    // Driven global region 2 must dominate its neighbour. Pre-fix (subnet
    // concatenation) the stimulus would land on channel 1 instead of 2, so
    // ch[2] > ch[1] is the exact simulation-level guard for node_indices.
    CHECK(ch[2] > ch[1]);
  }
}

// P0#2 regression: launch_cde_training must reconstruct the true Stage-1
// ProductPrior from the bank's serialized prior_spec_json (never a fabricated
// BoxUniform from observed theta), and launch_calibration must use per-kind
// analytical std. Covers serialize/deserialize/analytical_std across all 5
// kinds plus the full MonteCarloBank -> CdeTraining path for the Normal and
// Gamma kinds the pre-fix code silently replaced with a uniform box.
TVB_TEST(sbi_prior_round_trip_analytical_std_and_kind_preservation) {
  using K = tvb::infer::PriorKind;
  using SPD = tvb::infer::PriorSpec1D;
  const double PI = std::acos(-1.0);

  // (1) Standalone round-trip across all 5 kinds + analytical std.
  {
    tvb::infer::ProductPrior p5;
    p5.dims = {
        SPD::box_uniform(0.05, 0.25, "box_g"),
        SPD::normal(0.15, 0.02, "norm_g"),
        SPD::truncated_normal(0.0, 1.0, -2.0, 2.0, "tnc_g"),
        SPD::log_normal(0.3, 0.5, "log_g"),
        SPD::gamma(5.0, 1000.0, "gam_g"),
    };
    const std::string j5 = tvb_gui::app::serialize_product_prior_json(p5);
    auto rt5 = tvb_gui::app::deserialize_product_prior_json(j5, 5);
    CHECK(rt5.has_value() && rt5->dim() == 5);
    if (rt5.has_value() && rt5->dim() == 5) {
      const auto& rp = *rt5;
      CHECK(rp.dims[0].kind == K::BoxUniform);
      CHECK_NEAR(rp.dims[0].low, 0.05, 1e-12);
      CHECK_NEAR(rp.dims[0].high, 0.25, 1e-12);
      CHECK(rp.dims[1].kind == K::Normal);
      CHECK_NEAR(rp.dims[1].param_a, 0.15, 1e-12);
      CHECK_NEAR(rp.dims[1].param_b, 0.02, 1e-12);
      CHECK(rp.dims[2].kind == K::TruncatedNormal);
      CHECK_NEAR(rp.dims[2].low, -2.0, 1e-12);
      CHECK_NEAR(rp.dims[2].high, 2.0, 1e-12);
      CHECK(rp.dims[3].kind == K::LogNormal);
      CHECK_NEAR(rp.dims[3].param_a, 0.3, 1e-12);
      CHECK_NEAR(rp.dims[3].param_b, 0.5, 1e-12);
      CHECK(rp.dims[4].kind == K::Gamma);
      CHECK_NEAR(rp.dims[4].param_a, 5.0, 1e-12);
      CHECK_NEAR(rp.dims[4].param_b, 1000.0, 1e-9);

      // Analytical prior std per kind (matches the closed-form formula).
      CHECK_NEAR(tvb_gui::app::analytical_prior_std(rp.dims[0]),
                 (0.25 - 0.05) / std::sqrt(12.0), 1e-12);  // BoxUniform
      CHECK_NEAR(tvb_gui::app::analytical_prior_std(rp.dims[1]),
                 0.02, 1e-12);                            // Normal sigma
      CHECK_NEAR(tvb_gui::app::analytical_prior_std(rp.dims[4]),
                 std::sqrt(5.0) / 1000.0, 1e-12);         // Gamma sqrt(a)/b
      {
        const double s = 0.5, m = 0.3;
        const double var =
            (std::exp(s * s) - 1.0) * std::exp(2.0 * m + s * s);
        CHECK_NEAR(tvb_gui::app::analytical_prior_std(rp.dims[3]),
                   std::sqrt(var), 1e-12);                 // LogNormal
      }
      {
        const double mu = 0.0, sigma = 1.0;
        const double alpha = (-2.0 - mu) / sigma;          // -2
        const double beta = (2.0 - mu) / sigma;            // +2
        const double sq2 = std::sqrt(2.0);
        const double sqpi = std::sqrt(2.0 * PI);
        const double phi_a = std::exp(-0.5 * alpha * alpha) / sqpi;
        const double phi_b = std::exp(-0.5 * beta * beta) / sqpi;
        const double cA = 0.5 * std::erfc(-alpha / sq2);   // Phi(alpha)
        const double cB = 0.5 * std::erfc(-beta / sq2);    // Phi(beta)
        const double Z = cB - cA;
        const double mo = (phi_a - phi_b) / Z;
        const double var =
            sigma * sigma * (1.0 + (alpha * phi_a - beta * phi_b) / Z - mo * mo);
        CHECK_NEAR(tvb_gui::app::analytical_prior_std(rp.dims[2]),
                   std::sqrt(var), 1e-9);                  // TruncatedNormal
      }
    }
    // Wrong dim / empty / malformed -> nullopt (legacy-bank safe fallback).
    CHECK(!tvb_gui::app::deserialize_product_prior_json(j5, 3).has_value());
    CHECK(!tvb_gui::app::deserialize_product_prior_json("{}", 5).has_value());
    CHECK(!tvb_gui::app::deserialize_product_prior_json("", 5).has_value());
    CHECK(!tvb_gui::app::deserialize_product_prior_json("{bad", 5).has_value());
  }

  // (2) Full pipeline: launch_monte_carlo_bank -> load -> launch_cde_training
  //     must preserve the true Normal/Gamma prior (not a fabricated Box).
  const fs::path tmp = fresh_temp_dir("sbi_prior_rt");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
  CHECK(dao.store_connectivity(proj.id, conn));
  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
  mosaic.simulation_length_ms = 40.0;
  CHECK(dao.store_mosaic(proj.id, mosaic, &conn));

  tvb_gui::app::JobManager jm;
  const auto avail = mosaic.available_sweep_params();
  CHECK(avail.size() >= 4u);

  tvb_gui::app::MonteCarloJobSpec mc;
  mc.mosaic = mosaic;
  mc.conn = conn;
  mc.prior.dims = {
      tvb::infer::PriorSpec1D::normal(0.15, 0.02, avail[0].key),
      tvb::infer::PriorSpec1D::gamma(5.0, 1000.0, avail[2].key),
  };
  mc.targets = {
      {avail[0].target, avail[0].target_idx, avail[0].param_idx,
       avail[0].node_idx, avail[0].stim_idx},
      {avail[2].target, avail[2].target_idx, avail[2].param_idx,
       avail[2].node_idx, avail[2].stim_idx},
  };
  mc.param_names = {avail[0].key, avail[2].key};
  mc.feature_names = {"mean", "std", "rms"};
  mc.burn_in_ms = 10.0;
  mc.n_sims = 32;
  mc.master_seed = 42u;
  mc.noise_seed = 1377u;
  CHECK(jm.launch_monte_carlo_bank(dao, proj.id, std::move(mc)));
  jm.wait();
  auto ev_mc = jm.poll_completed();
  CHECK(ev_mc.size() == 1u && ev_mc[0].success);
  if (ev_mc.size() != 1u || !ev_mc[0].success || ev_mc[0].created_gids.empty()) {
    if (!ev_mc.empty())
      std::cerr << "  ev_mc err: " << ev_mc[0].message << "\n";
    return;
  }
  auto bank = dao.load_simulation_bank(ev_mc[0].created_gids[0]);
  CHECK(bank.has_value() && bank->n_valid >= 5);
  if (!bank.has_value() || bank->n_valid < 5)
    return;

  // Bank's persisted prior_spec_json must round-trip to Normal + Gamma.
  auto rt_bank =
      tvb_gui::app::deserialize_product_prior_json(bank->prior_spec_json, 2);
  CHECK(rt_bank.has_value() && rt_bank->dim() == 2);
  if (rt_bank.has_value() && rt_bank->dim() == 2) {
    CHECK((*rt_bank).dims[0].kind == K::Normal);
    CHECK_NEAR((*rt_bank).dims[0].param_b, 0.02, 1e-9);
    CHECK((*rt_bank).dims[1].kind == K::Gamma);
    CHECK_NEAR((*rt_bank).dims[1].param_b, 1000.0, 1e-6);
  }

  // Training must reconstruct the true prior (Normal/Gamma), not a Box.
  tvb_gui::app::TrainPosteriorJobSpec tp;
  tp.bank = *bank;
  tp.est_params.hidden_dims = {8, 8};
  tp.est_params.n_blocks = 2;
  tp.train_cfg.hidden_dims = {8, 8};
  tp.train_cfg.n_epochs = 6;
  tp.train_cfg.batch_size = 8;
  CHECK(jm.launch_cde_training(dao, proj.id, std::move(tp)));
  jm.wait();
  auto ev_tp = jm.poll_completed();
  CHECK(ev_tp.size() == 1u && ev_tp[0].success);
  if (ev_tp.size() != 1u || !ev_tp[0].success || ev_tp[0].created_gids.empty()) {
    if (!ev_tp.empty())
      std::cerr << "  ev_tp err: " << ev_tp[0].message << "\n";
    return;
  }
  auto post = dao.load_posterior(ev_tp[0].created_gids[0]);
  CHECK(post.has_value() && post->runtime_posterior.has_value());
  if (post.has_value() && post->runtime_posterior.has_value()) {
    auto& apd = *post;
    auto& npe = *apd.runtime_posterior;
    CHECK(npe.param_dim() == 2);
    // The Normal/Gamma prior must survive the bank -> training -> persistence
    // path (pre-fix it was silently replaced by a BoxUniform).
    CHECK(npe.prior().dims[0].kind == K::Normal);
    CHECK_NEAR(npe.prior().dims[0].param_b, 0.02, 1e-9);
    CHECK(npe.prior().dims[1].kind == K::Gamma);
    CHECK_NEAR(npe.prior().dims[1].param_a, 5.0, 1e-9);
    CHECK_NEAR(npe.prior().dims[1].param_b, 1000.0, 1e-6);
    // Calibration path uses the analytical std per kind (not (high-low)/sqrt12).
    CHECK_NEAR(tvb_gui::app::analytical_prior_std(npe.prior().dims[0]),
               0.02, 1e-9);
    CHECK_NEAR(tvb_gui::app::analytical_prior_std(npe.prior().dims[1]),
               std::sqrt(5.0) / 1000.0, 1e-9);
  }
}

// P1#3 regression: lower_to_ir must retain a valid compiled_network + monitor_plan
// so callers skip a redundant compile_network()/plan_monitors() round-trip. The
// retained artifacts must behave bit-for-bit identically to a fresh recompile.
TVB_TEST(lowered_ir_reuses_compiled_network_and_plan) {
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
  CHECK(conn.validate());

  tvb_gui::MosaicConfigData mosaic;
  mosaic.connectivity_gid = conn.gid;
  mosaic.conduction_speed = 4.0;
  mosaic.simulation_length_ms = 30.0;
  mosaic.seed = 11u;

  tvb_gui::SubnetworkConfig sn0;
  sn0.name = "SN_A";
  sn0.node_indices = {0, 1, 2};
  sn0.dt = 0.5;
  sn0.integrator = tvb::ir::IntegratorKind::Heun;  // deterministic
  sn0.noise_nsig = 0.0;
  sn0.apply_model_defaults("Generic2dOscillator");

  tvb_gui::SubnetworkConfig sn1;
  sn1.name = "SN_B";
  sn1.node_indices = {3, 4, 5};
  sn1.dt = 0.5;
  sn1.integrator = tvb::ir::IntegratorKind::Heun;
  sn1.noise_nsig = 0.0;
  sn1.apply_model_defaults("JansenRit");

  mosaic.subnets = {sn0, sn1};

  tvb_gui::MonitorConfig m_tavg;
  m_tavg.kind = tvb::ir::MonitorKind::TemporalAverage;
  m_tavg.period = 2.0;
  m_tavg.voi_indices = {0};
  mosaic.monitors = {m_tavg};

  std::string err;
  auto lowered =
      mosaic.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
  CHECK(lowered.has_value());
  if (!lowered) {
    std::cerr << "lower_to_ir failed: " << err << "\n";
    return;
  }

  // The retained artifacts are non-null and structurally valid.
  CHECK(lowered->compiled_net != nullptr);
  CHECK(lowered->monitor_plan != nullptr);
  if (!lowered->compiled_net || !lowered->monitor_plan)
    return;
  CHECK(lowered->compiled_net->subnets.size() == 2u);
  CHECK(lowered->monitor_plan->monitors.size() == 1u);

  // Reusing the retained artifacts must equal a fresh recompile (bit-identical,
  // deterministic Heun, same master seed) -> no functional regression.
  auto net_fresh = tvb::ir::compile_network(lowered->net);
  auto plan_fresh = tvb::ir::plan_monitors(net_fresh, lowered->mons);

  tvb::ir::IrRunner r_reuse(lowered->compiled_net, lowered->monitor_plan);
  auto outs_reuse = r_reuse.run(lowered->total_steps);
  tvb::ir::IrRunner r_fresh(net_fresh, plan_fresh);
  auto outs_fresh = r_fresh.run(lowered->total_steps);

  CHECK(outs_reuse.size() == outs_fresh.size());
  bool all_finite = true;
  for (const auto& o : outs_reuse)
    for (float v : o.data)
      if (!std::isfinite(v)) all_finite = false;
  CHECK(all_finite);

  bool identical = outs_reuse.size() == outs_fresh.size();
  if (identical) {
    for (size_t i = 0; i < outs_reuse.size() && identical; ++i) {
      if (outs_reuse[i].n_emit != outs_fresh[i].n_emit ||
          outs_reuse[i].data != outs_fresh[i].data) {
        identical = false;
      }
    }
  }
  CHECK(identical);
}

// P1#4 regression: the PhasePlaneState dfun-cache validity must react to every
// key-field change (model/svar/grid/tonic/params/extra-vars/view-window) so the
// G×G dfun dispatch is skipped on a static frame and invalidated on any edit.
TVB_TEST(phase_plane_dfun_cache_lifecycle) {
  tvb_gui::viz::PhasePlaneState st;

  // Fresh: cache_valid == false -> invalid (no allocation ever ran).
  CHECK(!st.dfun_cache_valid(784));  // 28*28

  // Populate a valid cached state mirroring a completed render frame.
  st.cache_model_name = st.model_name;
  st.cache_svar_x = st.svar_x;
  st.cache_svar_y = st.svar_y;
  st.cache_grid_res = st.grid_res;
  st.cache_tonic = st.tonic_coupling;
  st.cache_x_min = st.x_min;
  st.cache_x_max = st.x_max;
  st.cache_y_min = st.y_min;
  st.cache_y_max = st.y_max;
  st.cache_params = st.param_values;
  st.cache_extra = st.extra_svars;
  st.cached_fx.assign(784, 0.0);
  st.cached_fy.assign(784, 0.0);
  st.cache_valid = true;
  CHECK(st.dfun_cache_valid(784));
  CHECK(!st.dfun_cache_valid(100));  // n_grid mismatch -> invalid

  // Any key-field mutation must invalidate; restoring re-validates.
  st.cache_svar_x = 5;
  CHECK(!st.dfun_cache_valid(784));
  st.cache_svar_x = st.svar_x;
  st.cache_svar_y = 5;
  CHECK(!st.dfun_cache_valid(784));
  st.cache_svar_y = st.svar_y;
  st.cache_grid_res = 40;
  CHECK(!st.dfun_cache_valid(784));
  st.cache_grid_res = st.grid_res;
  st.cache_x_min = st.x_min + 1.0;
  CHECK(!st.dfun_cache_valid(784));
  st.cache_x_min = st.x_min;
  st.cache_tonic = st.tonic_coupling + 0.3f;
  CHECK(!st.dfun_cache_valid(784));
  st.cache_tonic = st.tonic_coupling;

  // Param invalidation (make param_values non-empty so mutation is observable).
  st.param_values.assign(4, 0.25f);
  st.cache_params = st.param_values;
  st.param_values[0] += 1.0f;
  CHECK(!st.dfun_cache_valid(784));
  st.param_values[0] -= 1.0f;
  CHECK(st.dfun_cache_valid(784));

  // Explicit invalidation.
  st.invalidate_dfun_cache();
  CHECK(!st.dfun_cache_valid(784));
}

TVB_TEST(h5_roundtrips_and_overflow_json) {
  const fs::path tmp = fresh_temp_dir("h5");

  // 1. Connectivity + OverflowSafeJson (>48KB test)
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(8, 0.25);
  conn.saved_selection_json = std::string(60000, 'x');  // > 48KB forces _attr_json dataset
  const std::string conn_h5 = (tmp / "conn.h5").string();
  CHECK(tvb_gui::dao::write_connectivity_h5(conn_h5, conn));
  auto hdr = tvb_gui::dao::inspect_h5_header(conn_h5);
  CHECK(hdr.valid);
  CHECK(hdr.type_name == "Connectivity");
  CHECK(hdr.gid == conn.gid);
  auto conn2 = tvb_gui::dao::read_connectivity_h5(conn_h5);
  CHECK(conn2.has_value());
  CHECK(conn2->number_of_regions == 8);
  CHECK(conn2->saved_selection_json.size() == 60000u);
  CHECK(conn2->region_labels[0] == conn.region_labels[0]);

  // 2. Surface
  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(6, 10, 60.0);
  const std::string surf_h5 = (tmp / "surf.h5").string();
  CHECK(tvb_gui::dao::write_surface_h5(surf_h5, surf));
  auto surf2 = tvb_gui::dao::read_surface_h5(surf_h5);
  CHECK(surf2.has_value());
  CHECK(surf2->number_of_vertices == surf.number_of_vertices);
  CHECK(surf2->number_of_triangles == surf.number_of_triangles);

  // 3. TimeSeries + hyperslab
  tvb_gui::TimeSeriesData ts;
  ts.shape = {20, 1, 4, 1};
  ts.sample_period = 2.0;
  ts.data.resize(20 * 4);
  for (int t = 0; t < 20; ++t) {
    for (int s = 0; s < 4; ++s) ts.data[t * 4 + s] = static_cast<float>(t * 10 + s);
  }
  ts.configure();
  const std::string ts_h5 = (tmp / "ts.h5").string();
  CHECK(tvb_gui::dao::write_time_series_h5(ts_h5, ts));
  auto ts_full = tvb_gui::dao::read_time_series_h5(ts_h5);
  CHECK(ts_full.has_value() && ts_full->shape[0] == 20);
  auto ts_slice = tvb_gui::dao::read_time_series_hyperslab_h5(ts_h5, 5, 6);
  CHECK(ts_slice.has_value());
  CHECK(ts_slice->shape[0] == 6);
  CHECK_NEAR(ts_slice->data[0], 50.0f, 1e-5);
  CHECK_NEAR(ts_slice->start_time, 10.0, 1e-6);

  // 4. SBI AmortizedPosterior with real C++ NSF NpePosterior::fit() & tvbn_blob
  tvb::infer::ProductPrior prior;
  prior.dims.push_back(tvb::infer::PriorSpec1D::box_uniform(0.0, 1.0));
  prior.dims.push_back(tvb::infer::PriorSpec1D::box_uniform(-1.0, 1.0));

  const int N = 48, D = 2, F = 2;
  std::vector<float> th(N * D), feat(N * F);
  for (int i = 0; i < N; ++i) {
    const float u0 = 0.05f + 0.9f * (static_cast<float>(i % 7) / 6.0f);
    const float u1 = -0.8f + 1.6f * (static_cast<float>(i / 7) / 6.0f);
    th[i * 2 + 0] = u0;
    th[i * 2 + 1] = u1;
    feat[i * 2 + 0] = 2.0f * u0 + 0.3f * u1;
    feat[i * 2 + 1] = -u1 + 0.2f * u0;
  }
  tvb::infer::EstimatorParams ep;
  ep.hidden_dims = {16, 16};
  ep.n_blocks = 2;
  ep.ensemble_size = 1;
  tvb::cde::TrainConfig tc;
  tc.n_epochs = 8;
  tc.batch_size = 16;
  tc.seed = 7u;

  tvb::infer::NpePosterior post;
  post.fit(prior, th.data(), feat.data(), N, F, tvb::cde::CdeKind::NSF, ep, tc);

  tvb_gui::AmortizedPosteriorData ap;
  ap.tvbn_blob = post.to_bytes();
  ap.loss_history = post.loss_histories()[0];
  ap.val_loss_history = post.val_loss_histories()[0];
  ap.estimator_kind = "NSF";
  ap.ensemble_size = 1;
  ap.param_names = {"p0", "p1"};
  ap.feature_names = {"f0", "f1"};
  const std::string ap_h5 = (tmp / "posterior.h5").string();
  CHECK(tvb_gui::dao::write_amortized_posterior_h5(ap_h5, ap));

  auto ap2 = tvb_gui::dao::read_amortized_posterior_h5(ap_h5);
  CHECK(ap2.has_value());
  CHECK(ap2->runtime_posterior.has_value());
  CHECK(ap2->runtime_posterior->param_dim() == 2);
  CHECK(ap2->runtime_posterior->feature_dim() == 2);
}

TVB_TEST(project_dao_crud_provenance_and_folder_sync) {
  const fs::path tmp = fresh_temp_dir("dao");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());

  auto proj = dao.ensure_default_project();
  CHECK(proj.id > 0);

  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.25);
  CHECK(dao.store_connectivity(proj.id, conn));

  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
  const int64_t op_id = dao.register_operation(proj.id, "CreateMosaic", "4-FINISHED", {conn.gid.str()});
  CHECK(dao.store_mosaic(proj.id, mosaic, &conn, op_id, {conn.gid.str()}));

  auto items = dao.list_datatypes(proj.id);
  CHECK(items.size() == 2u);
  auto edges = dao.get_provenance_edges(proj.id);
  CHECK(edges.size() == 1u);
  CHECK(edges[0].input_gid == conn.gid.str());
  CHECK(edges[0].output_gid == mosaic.gid.str());

  // Drop orphan .h5 directly into project folder and sync
  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(5, 8, 50.0);
  const fs::path orphan = fs::path(dao.project_folder(proj.name)) / "orphan_surface.h5";
  CHECK(tvb_gui::dao::write_surface_h5(orphan.string(), surf));
  CHECK(dao.scan_and_sync_project_folder(proj.id) == 1);
  CHECK(dao.list_datatypes(proj.id).size() == 3u);

  auto loaded_mosaic = dao.load_mosaic(mosaic.gid.str());
  CHECK(loaded_mosaic.has_value());
  CHECK(loaded_mosaic->subnets.size() == 1u);
  CHECK(dao.delete_datatype(proj.id, mosaic.gid.str()));
  CHECK(dao.list_datatypes(proj.id).size() == 2u);
}

TVB_TEST(importers_zip_csv_obj_npy_nifti_and_downloader) {
  const fs::path tmp = fresh_temp_dir("io");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  // 1. CSV square matrix -> Connectivity
  {
    const fs::path csv = tmp / "w.csv";
    FILE* f = std::fopen(csv.c_str(), "w");
    std::fprintf(f, "0.0, 0.4, 0.1\n0.4, 0.0, 0.3\n0.1, 0.3, 0.0\n");
    std::fclose(f);
    auto r = tvb_gui::io::import_file_auto(dao, proj.id, csv.string());
    CHECK(r.ok);
    CHECK(r.imported_types.size() == 1u && r.imported_types[0] == "Connectivity");
  }

  // 2. Wavefront OBJ -> Surface
  {
    const fs::path obj = tmp / "tet.obj";
    FILE* f = std::fopen(obj.c_str(), "w");
    std::fprintf(f, "v 0 0 0\nv 10 0 0\nv 0 10 0\nv 0 0 10\nf 1 2 3\nf 1 2 4\nf 2 3 4\n");
    std::fclose(f);
    auto r = tvb_gui::io::import_file_auto(dao, proj.id, obj.string());
    CHECK(r.ok);
    CHECK(r.imported_types[0] == "Surface");
  }

  // 3. NumPy .npy v1.0 <f8 -> ProjectionMatrix
  {
    const fs::path npy = tmp / "proj.npy";
    std::string dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 4), }";
    while ((10 + dict.size() + 1) % 64 != 0) dict.push_back(' ');
    dict.push_back('\n');
    const uint16_t hlen = static_cast<uint16_t>(dict.size());
    FILE* f = std::fopen(npy.c_str(), "wb");
    std::fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    std::fwrite(&hlen, 2, 1, f);
    std::fwrite(dict.data(), 1, dict.size(), f);
    double vals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    std::fwrite(vals, sizeof(double), 8, f);
    std::fclose(f);
    auto r = tvb_gui::io::import_file_auto(dao, proj.id, npy.string());
    CHECK(r.ok);
    auto pm = dao.load_projection(r.imported_gids[0]);
    CHECK(pm.has_value() && pm->n_sensors == 2 && pm->n_sources == 4);
    CHECK_NEAR(pm->projection_data[7], 8.0, 1e-9);
  }

  // 4. Minimal NIfTI-1 (.nii) 4x4x4 float32
  {
    const fs::path nii = tmp / "vol.nii";
    std::vector<uint8_t> hdr(352, 0);
    int32_t sizeof_hdr = 348;
    std::memcpy(hdr.data(), &sizeof_hdr, 4);
    int16_t dims[8] = {3, 4, 4, 4, 1, 1, 1, 1};
    std::memcpy(hdr.data() + 40, dims, sizeof(dims));
    int16_t dtype = 16;  // float32
    std::memcpy(hdr.data() + 70, &dtype, 2);
    float pixdim[8] = {1, 2, 2, 2, 1, 1, 1, 1};
    std::memcpy(hdr.data() + 76, pixdim, sizeof(pixdim));
    float vox_off = 352.0f;
    std::memcpy(hdr.data() + 108, &vox_off, 4);
    std::vector<float> vox(64, 1.5f);
    FILE* f = std::fopen(nii.c_str(), "wb");
    CHECK(f != nullptr);
    if (f) {
      std::fwrite(hdr.data(), 1, hdr.size(), f);
      std::fwrite(vox.data(), sizeof(float), vox.size(), f);
      std::fclose(f);
    }
    auto r = tvb_gui::io::import_file_auto(dao, proj.id, nii.string());
    CHECK(r.ok);
    auto v = dao.load_volume(r.imported_gids[0]);
    CHECK(v.has_value() && v->dim_x == 4 && v->voxels.size() == 64u);
    CHECK_NEAR(v->voxels[0], 1.5f, 1e-5);
  }

  // 5. Catalog + live download check (skips gracefully if offline)
  const auto& catalog = tvb_gui::io::builtin_tvb_data_catalog();
  CHECK(catalog.size() >= 10u);
  const fs::path dl_dest = tmp / "eeg_brainstorm_65.txt";
  auto dl = tvb_gui::io::download_url_to_file(catalog[3].url, dl_dest.string());
  if (dl.ok) {
    CHECK(dl.bytes > 500);
    auto sr = tvb_gui::io::import_sensors_txt(dao, proj.id, dl_dest.string(), "EEG");
    CHECK(sr.ok);
    auto sens = dao.load_sensors(sr.imported_gids[0]);
    CHECK(sens.has_value() && sens->number_of_sensors == 65);
  } else {
    std::cout << "  (offline/skipping live HTTP check: " << dl.error << ")\n";
  }
}

TVB_TEST(native_analyzers_and_end_to_end_sbi) {
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.25);
  auto gmetrics = tvb_gui::analyzers::compute_graph_metrics(conn);
  CHECK(gmetrics.shape == std::vector<int64_t>({5, 6}));
  CHECK(gmetrics.frequencies.size() == 3u && gmetrics.frequencies[2] > 0.0);

  // Synthetic 6-channel oscillatory TimeSeries [300, 1, 6, 1], dt=2ms (fs=500Hz)
  tvb_gui::TimeSeriesData ts;
  ts.shape = {300, 1, 6, 1};
  ts.sample_period = 2.0;
  ts.data.resize(300 * 6);
  for (int t = 0; t < 300; ++t) {
    const double sec = t * 0.002;
    for (int c = 0; c < 6; ++c) {
      ts.data[t * 6 + c] = static_cast<float>(
          std::sin(2.0 * 3.1415926535 * (10.0 + 0.5 * c) * sec) +
          0.2 * std::cos(2.0 * 3.1415926535 * 22.0 * sec + 0.3 * c));
    }
  }
  ts.configure();

  auto fc = tvb_gui::analyzers::compute_pearson_fc(ts);
  CHECK(fc.shape == std::vector<int64_t>({6, 6}));
  CHECK_NEAR(fc.array_data[0], 1.0, 1e-6);

  auto fcd = tvb_gui::analyzers::compute_fcd(ts, 40, 10);
  CHECK(fcd.shape.size() == 2u && fcd.shape[0] > 4);

  // Regression test: 60s simulation (T=12,000 @ 5ms, C=16) with small default window/step
  // must stay bounded (<=300x300), fast, and numerically valid instead of O(W^2) OOM.
  {
    tvb_gui::TimeSeriesData ts60;
    ts60.shape = {12000, 1, 16, 1};
    ts60.sample_period = 5.0;
    ts60.data.resize(12000u * 16u);
    for (int t = 0; t < 12000; ++t) {
      for (int c = 0; c < 16; ++c) {
        ts60.data[static_cast<size_t>(t * 16 + c)] =
            static_cast<float>(std::sin(0.01 * t + 0.3 * c) + 0.25 * std::cos(0.03 * t - 0.1 * c));
      }
    }
    auto fcd60 = tvb_gui::analyzers::compute_fcd(ts60, 20, 4);
    CHECK(fcd60.shape.size() == 2u);
    CHECK(fcd60.shape[0] >= 100 && fcd60.shape[0] <= 300);
    CHECK(fcd60.shape[0] == fcd60.shape[1]);
    CHECK(fcd60.array_data.size() == static_cast<size_t>(fcd60.shape[0] * fcd60.shape[1]));
    CHECK_NEAR(fcd60.array_data[0], 1.0, 1e-6);
    for (double v : fcd60.array_data) {
      CHECK(std::isfinite(v) && v >= -1.0001 && v <= 1.0001);
    }
  }

  auto xcorr = tvb_gui::analyzers::compute_cross_correlation(ts, 8);
  CHECK(xcorr.shape == std::vector<int64_t>({17, 6, 6}));

  auto psd = tvb_gui::analyzers::compute_fourier_spectrum(ts);
  CHECK(psd.shape[0] == 6 && !psd.frequencies.empty());

  auto coh = tvb_gui::analyzers::compute_coherence_spectrum(ts, 64);
  CHECK(coh.shape == std::vector<int64_t>({33, 6, 6}));

  auto wav = tvb_gui::analyzers::compute_wavelet_scalogram(ts, 4.0, 40.0, 12, 6.0, 64);
  CHECK(wav.shape == std::vector<int64_t>({12, 64, 6}));

  auto pca = tvb_gui::analyzers::compute_pca(ts);
  CHECK(pca.frequencies.size() == 6u && pca.time_axis.size() == 6u);
  CHECK_NEAR(pca.time_axis[0] + pca.time_axis[1] + pca.time_axis[2] +
             pca.time_axis[3] + pca.time_axis[4] + pca.time_axis[5], 1.0, 1e-5);
}

TVB_TEST(job_manager_sweep_and_full_sbi_pipeline) {
  const fs::path tmp = fresh_temp_dir("jobs");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
  CHECK(dao.store_connectivity(proj.id, conn));
  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
  mosaic.simulation_length_ms = 40.0;
  CHECK(dao.store_mosaic(proj.id, mosaic, &conn));

  tvb_gui::app::JobManager jm;
  const auto avail = mosaic.available_sweep_params();

  // 1. SIMD Sweep
  tvb_gui::app::SweepJobSpec sw;
  sw.mosaic = mosaic;
  sw.conn = conn;
  sw.axis_targets = {avail[0], avail[2]};
  sw.axes = {{avail[0].key, {0.1, 0.2}}, {avail[2].key, {0.0, 0.005}}};
  CHECK(jm.launch_parameter_sweep(dao, proj.id, std::move(sw)));
  jm.wait();
  auto ev1 = jm.poll_completed();
  CHECK(ev1.size() == 1u && ev1[0].success);
  if (ev1.size() != 1u || !ev1[0].success) {
    if (!ev1.empty()) std::cerr << "  ev1 err: " << ev1[0].message << "\n";
    return;
  }

  // 2. SBI MC Bank -> Train NSF -> Calibrate -> Infer
  tvb_gui::app::MonteCarloJobSpec mc;
  mc.mosaic = mosaic;
  mc.conn = conn;
  mc.prior.dims = {
      tvb::infer::PriorSpec1D::box_uniform(0.05, 0.25, avail[0].key),
      tvb::infer::PriorSpec1D::box_uniform(0.0005, 0.01, avail[2].key),
  };
  mc.targets = {
      {avail[0].target, avail[0].target_idx, avail[0].param_idx, avail[0].node_idx, avail[0].stim_idx},
      {avail[2].target, avail[2].target_idx, avail[2].param_idx, avail[2].node_idx, avail[2].stim_idx},
  };
  mc.param_names = {avail[0].key, avail[2].key};
  mc.feature_names = {"mean", "std", "rms"};
  mc.n_sims = 36;
  CHECK(jm.launch_monte_carlo_bank(dao, proj.id, std::move(mc)));
  jm.wait();
  auto ev2 = jm.poll_completed();
  CHECK(ev2.size() == 1u && ev2[0].success);
  if (ev2.size() != 1u || !ev2[0].success || ev2[0].created_gids.empty()) {
    if (!ev2.empty()) std::cerr << "  ev2 err: " << ev2[0].message << "\n";
    return;
  }
  auto bank = dao.load_simulation_bank(ev2[0].created_gids[0]);
  CHECK(bank.has_value() && bank->n_valid == 36);

  tvb_gui::app::TrainPosteriorJobSpec tp;
  tp.bank = *bank;
  tp.est_params.hidden_dims = {16, 16};
  tp.est_params.n_blocks = 2;
  tp.train_cfg.hidden_dims = {16, 16};
  tp.train_cfg.n_epochs = 10;
  tp.train_cfg.batch_size = 16;
  CHECK(jm.launch_cde_training(dao, proj.id, std::move(tp)));
  jm.wait();
  auto ev3 = jm.poll_completed();
  CHECK(ev3.size() == 1u && ev3[0].success);
  if (ev3.size() != 1u || !ev3[0].success) return;
  auto post = dao.load_posterior(ev3[0].created_gids[0]);
  CHECK(post.has_value() && post->runtime_posterior.has_value());

  tvb_gui::app::CalibrationJobSpec cal;
  cal.posterior = *post;
  cal.heldout_or_bank = *bank;
  cal.n_cal = 10;
  cal.n_post_samples = 80;
  CHECK(jm.launch_calibration(dao, proj.id, std::move(cal)));
  jm.wait();
  auto ev4 = jm.poll_completed();
  CHECK(ev4.size() == 1u && ev4[0].success);
  if (ev4.size() != 1u || !ev4[0].success) return;
  auto rep = dao.load_calibration(ev4[0].created_gids[0]);
  CHECK(rep.has_value() && rep->n_calibration == 10);

  tvb_gui::app::InferenceJobSpec inf;
  inf.posterior = *post;
  inf.x_obs.assign(bank->features.begin(), bank->features.begin() + bank->feature_dim);
  inf.n_samples = 150;
  CHECK(jm.launch_inference(dao, proj.id, std::move(inf)));
  jm.wait();
  auto ev5 = jm.poll_completed();
  CHECK(ev5.size() == 1u && ev5[0].success);
  if (ev5.size() != 1u || !ev5[0].success) return;
  auto pr = dao.load_posterior_result(ev5[0].created_gids[0]);
  CHECK(pr.has_value() && pr->n_samples == 150 && pr->active_eigenvalues.size() == 2u);
}

TVB_TEST(resource_monitor_sampling_and_estimates) {
  const fs::path tmp = fresh_temp_dir("resmon");
  tvb_gui::core::ResourceMonitor mon;
  mon.force_sample(4096ULL * 1024ULL, 1024ULL * 1024ULL, 2048ULL * 1024ULL, tmp.string());
  mon.force_sample(4096ULL * 1024ULL, 1024ULL * 1024ULL, 2048ULL * 1024ULL, tmp.string());

  const auto& s = mon.snapshot();
  CHECK(s.logical_cores >= 1);
  CHECK(s.proc_rss_bytes > 0ULL);
  CHECK(s.sys_ram_total_bytes > 0ULL);
  CHECK(s.volume_total_bytes > 0ULL);
  CHECK(s.volume_free_bytes > 0ULL);
  CHECK(mon.sys_cpu_history().size() == 2u);
  CHECK(mon.proc_rss_mb_history().size() == 2u);
  CHECK(tvb_gui::core::format_bytes(1536ULL * 1024ULL).find("MB") != std::string::npos);

  const auto est = tvb_gui::core::estimate_workload(76, 1000.0, 10.0, 256, s);
  CHECK(est.n_runs == 256);
  CHECK(est.emitted_frames_per_run == 100);
  CHECK(est.est_working_ram_bytes > 0ULL);
  CHECK(est.est_output_disk_bytes > 8192ULL);
}

TVB_TEST(project_dao_cohort_metadata_links_and_summaries) {
  const fs::path tmp = fresh_temp_dir("dao_cohort");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());

  auto p1 = dao.ensure_default_project();
  auto p2 = dao.create_project("Cohort_B", "Secondary Project");
  CHECK(p2.has_value());

  auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(5, 8, 50.0);
  surf.title = "SharedTemplate";
  CHECK(dao.store_surface(p1.id, surf));

  std::array<std::string, 5> tags{"CASE", "W01", "", "", ""};
  CHECK(dao.update_datatype_metadata(surf.gid.str(), "SharedRenamed", "sub-07", "INTERMEDIATE", tags));
  auto rec1 = dao.find_record(surf.gid.str());
  CHECK(rec1.has_value() && rec1->subject == "sub-07" && rec1->user_tags[0] == "CASE" &&
        rec1->title == "SharedRenamed");

  CHECK(dao.link_datatype_to_project(surf.gid.str(), p2->id));
  auto p2_items = dao.list_datatypes(p2->id);
  CHECK(p2_items.size() == 1u && p2_items[0].gid == surf.gid.str() && p2_items[0].is_linked);

  const auto sums = dao.list_project_summaries();
  CHECK(sums.size() == 2u);
  CHECK(sums[1].datatype_count == 1 && sums[1].subject_count == 1 && sums[1].disk_bytes == 0);

  // Deleting linked item in p2 only removes the link; owner p1 keeps its .h5 file cleanly.
  CHECK(dao.delete_datatype(p2->id, surf.gid.str()));
  CHECK(dao.list_datatypes(p2->id).empty());
  CHECK(dao.list_datatypes(p1.id).size() == 1u);
  CHECK(dao.load_surface(surf.gid.str()).has_value());
  CHECK(dao.total_tracked_disk_bytes() > 0ULL);
}

TVB_TEST(cohort_batch_generation_import_analyze_and_sbi) {
  const fs::path tmp = fresh_temp_dir("cohort_batch");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  tvb_gui::app::JobManager jm;

  // 1. Scan & import a BIDS-like directory with sub-01/ and sub-02_ts.csv
  const fs::path bids = tmp / "bids_in";
  fs::create_directories(bids / "sub-01");
  {
    FILE* f = std::fopen((bids / "sub-01" / "weights.csv").c_str(), "w");
    std::fprintf(f, "0.0,0.4,0.2\n0.4,0.0,0.3\n0.2,0.3,0.0\n");
    std::fclose(f);
    FILE* f2 = std::fopen((bids / "sub-02_ts.csv").c_str(), "w");
    std::fprintf(f2, "0.1,0.2,0.3\n0.2,0.3,0.4\n0.3,0.4,0.5\n0.4,0.5,0.6\n");
    std::fclose(f2);
  }
  const auto scanned = tvb_gui::io::scan_cohort_directory(bids.string());
  CHECK(scanned.size() == 2u);
  CHECK(scanned[0].inferred_subject == "sub-01" && scanned[1].inferred_subject == "sub-02");

  CHECK(jm.launch_cohort_directory_import(dao, proj.id, bids.string(), "BIDS"));
  jm.wait();
  auto ev_imp = jm.poll_completed();
  CHECK(ev_imp.size() == 1u && ev_imp[0].success && ev_imp[0].created_gids.size() == 2u);

  // 2. Generate 4-subject synthetic cohort in a fresh project
  auto p_coh = dao.create_project("Cohort_SBI", "Cohort Batch Pipeline");
  CHECK(p_coh.has_value());
  CHECK(jm.launch_synthetic_cohort_generation(dao, p_coh->id, 4, "STUDY", 80.0));
  jm.wait();
  auto ev_gen = jm.poll_completed();
  CHECK(ev_gen.size() == 1u && ev_gen[0].success);

  std::vector<std::string> ts_gids;
  std::string first_conn_gid, first_mosaic_gid;
  for (const auto& r : dao.list_datatypes(p_coh->id)) {
    if (r.type.find("TimeSeries") != std::string::npos) ts_gids.push_back(r.gid);
    if (r.type.find("Connectivity") != std::string::npos && first_conn_gid.empty()) first_conn_gid = r.gid;
    if (r.type.find("MosaicNetwork") != std::string::npos && first_mosaic_gid.empty()) first_mosaic_gid = r.gid;
  }
  CHECK(ts_gids.size() == 4u);

  // 3. Batch Cohort Analyzer -> 4 individual FC + 1 COHORT_MEAN
  CHECK(jm.launch_cohort_analyzer(dao, p_coh->id, ts_gids, 0));
  jm.wait();
  auto ev_an = jm.poll_completed();
  CHECK(ev_an.size() == 1u && ev_an[0].success && ev_an[0].created_gids.size() == 5u);
  auto mean_rec = dao.find_record(ev_an[0].created_gids.back());
  CHECK(mean_rec.has_value() && mean_rec->subject == "COHORT_MEAN");

  // 4. Train an AmortizedPosterior matching cohort 8-node TimeSeries features and batch-infer all 4 subjects
  auto c0 = dao.load_connectivity(first_conn_gid);
  auto m0 = dao.load_mosaic(first_mosaic_gid);
  CHECK(c0.has_value() && m0.has_value());
  const auto avail = m0->available_sweep_params();

  tvb_gui::app::MonteCarloJobSpec mc;
  mc.mosaic = *m0;
  mc.conn = *c0;
  mc.prior.dims = {
      tvb::infer::PriorSpec1D::box_uniform(0.04, 0.25, avail[0].key),
      tvb::infer::PriorSpec1D::box_uniform(0.0005, 0.01, avail[2].key),
  };
  mc.targets = {
      {avail[0].target, avail[0].target_idx, avail[0].param_idx, avail[0].node_idx, avail[0].stim_idx},
      {avail[2].target, avail[2].target_idx, avail[2].param_idx, avail[2].node_idx, avail[2].stim_idx},
  };
  mc.param_names = {avail[0].key, avail[2].key};
  mc.feature_names = {"mean", "std", "rms"};
  mc.burn_in_ms = 10.0;
  mc.n_sims = 32;
  CHECK(jm.launch_monte_carlo_bank(dao, p_coh->id, std::move(mc)));
  jm.wait();
  auto ev_mc = jm.poll_completed();
  CHECK(ev_mc.size() == 1u && ev_mc[0].success);
  auto bank = dao.load_simulation_bank(ev_mc[0].created_gids[0]);
  CHECK(bank.has_value());

  tvb_gui::app::TrainPosteriorJobSpec tp;
  tp.bank = *bank;
  tp.est_params.hidden_dims = {16, 16};
  tp.est_params.n_blocks = 2;
  tp.train_cfg.hidden_dims = {16, 16};
  tp.train_cfg.n_epochs = 8;
  tp.train_cfg.batch_size = 16;
  CHECK(jm.launch_cde_training(dao, p_coh->id, std::move(tp)));
  jm.wait();
  auto ev_tp = jm.poll_completed();
  CHECK(ev_tp.size() == 1u && ev_tp[0].success);
  auto post = dao.load_posterior(ev_tp[0].created_gids[0]);
  CHECK(post.has_value());

  CHECK(jm.launch_cohort_inference(dao, p_coh->id, *post, ts_gids, 100, 10.0, &(*c0)));
  jm.wait();
  auto ev_inf = jm.poll_completed();
  CHECK(ev_inf.size() == 1u && ev_inf[0].success && ev_inf[0].created_gids.size() == 4u);
  if (ev_inf.size() != 1u || !ev_inf[0].success || ev_inf[0].created_gids.size() < 4u) {
    if (!ev_inf.empty()) std::cerr << "  ev_inf err: " << ev_inf[0].message << "\n";
    return;
  }
  auto r0 = dao.find_record(ev_inf[0].created_gids[0]);
  auto r3 = dao.find_record(ev_inf[0].created_gids[3]);
  CHECK(r0.has_value() && r0->subject == "sub-01");
  CHECK(r3.has_value() && r3->subject == "sub-04");
}

TVB_TEST(sweep_parallel_progress_and_determinism) {
  auto conn = tvb_gui::ConnectivityData::make_synthetic_test(8, 0.2);
  auto mosaic = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
  mosaic.simulation_length_ms = 60.0;
  std::string err;
  auto lowered = mosaic.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
  CHECK(lowered.has_value());
  if (!lowered) return;

  auto net = tvb::ir::compile_network(lowered->net);
  auto plan = tvb::ir::plan_monitors(net, lowered->mons);
  const auto avail = mosaic.available_sweep_params();
  CHECK(!avail.empty());

  const int n_pts = 48;

  auto make_cfg = [&](int w, int thr) {
    tvb::ir::SweepConfig cfg;
    cfg.n_sweep = n_pts;
    cfg.width = w;
    cfg.n_threads = thr;
    cfg.n_steps = lowered->total_steps;
    cfg.retain_traces = false;
    cfg.feature_monitor_indices = {0};
    cfg.feature_monitor_idx = 0;
    cfg.feature_names = {"mean", "rms"};
    cfg.feature_params.fs = 1000.0 / std::max(1e-6, plan->monitors[0].period);
    cfg.overrides.resize(1);
    cfg.overrides[0].target = avail[0].target;
    cfg.overrides[0].index = avail[0].target_idx;
    cfg.overrides[0].param_idx = avail[0].param_idx;
    cfg.overrides[0].node_idx = avail[0].node_idx;
    cfg.overrides[0].stim_idx = avail[0].stim_idx;
    cfg.overrides[0].values.resize(n_pts);
    for (int i = 0; i < n_pts; ++i) {
      cfg.overrides[0].values[i] = 0.05f + 0.005f * static_cast<float>(i);
    }
    return cfg;
  };

  // Single-threaded reference (W=4, n_threads=1)
  tvb::ir::SweepRunner r_seq(net, plan, make_cfg(4, 1));
  const auto res_seq = r_seq.run();

  // Multi-threaded via run_groups(1) progress loop (W=4, n_threads=0 auto)
  tvb::ir::SweepRunner r_par(net, plan, make_cfg(4, 0));
  const int expected_groups = (n_pts + 4 - 1) / 4;
  int done_groups = 0;
  while (r_par.run_groups(1) > 0) {
    ++done_groups;
  }
  const auto res_par = r_par.result();
  CHECK(done_groups == expected_groups);
  CHECK(r_par.is_done());
  CHECK(res_par.n_completed == n_pts);

  // Bit-for-bit match between 1-thread and auto-multi-thread
  CHECK(res_seq.monitor_features[0][0].data.size() == res_par.monitor_features[0][0].data.size());
  for (size_t i = 0; i < res_seq.monitor_features[0][0].data.size(); ++i) {
    CHECK_NEAR(res_seq.monitor_features[0][0].data[i],
               res_par.monitor_features[0][0].data[i], 1e-12);
  }

  // Cross-width match (W=8 vs W=4)
  tvb::ir::SweepRunner r_w8(net, plan, make_cfg(8, 0));
  const auto res_w8 = r_w8.run();
  CHECK(res_w8.n_completed == n_pts);
  for (size_t i = 0; i < res_seq.monitor_features[0][0].data.size(); ++i) {
    CHECK_NEAR(res_seq.monitor_features[0][0].data[i],
               res_w8.monitor_features[0][0].data[i], 1e-6);
  }
}

TVB_TEST(job_manager_fifo_queue_reorder_cancel_eta_and_notices) {
  CHECK(tvb_gui::app::format_duration_short(-1.0) == "estimating...");
  CHECK(tvb_gui::app::format_duration_short(0.4) == "<1s");
  CHECK(tvb_gui::app::format_duration_short(12.0) == "12s");
  CHECK(tvb_gui::app::format_duration_short(125.0) == "2m 05s");
  CHECK(tvb_gui::app::format_duration_short(3720.0) == "1h 02m");

  tvb_gui::app::JobManager jm;
  std::mutex order_mtx;
  std::vector<int> executed;
  std::atomic<bool> gate{false};

  // Job 1 blocks on `gate` so we can queue Jobs 2, 3, 4 deterministically behind it.
  CHECK(jm.launch_generic_task(
      tvb_gui::app::JobKind::ParameterSweep, "Running job 1",
      [&](const std::atomic<bool>& cancel) {
        while (!gate.load() && !cancel.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        std::lock_guard<std::mutex> lk(order_mtx);
        executed.push_back(1);
        tvb_gui::app::JobCompletionEvent ev;
        ev.success = true;
        ev.kind = tvb_gui::app::JobKind::ParameterSweep;
        ev.title = "Job 1";
        ev.message = "Done 1";
        return ev;
      },
      100.0, "Job 1"));

  // Wait briefly until Job 1 is popped as active.
  for (int t = 0; t < 100 && !jm.is_running(); ++t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(jm.is_running());

  // Enqueue Jobs 2, 3, 4 while Job 1 is active
  for (int id : {2, 3, 4}) {
    CHECK(jm.launch_generic_task(
        tvb_gui::app::JobKind::ParameterSweep, "Running job " + std::to_string(id),
        [&, id](const std::atomic<bool>&) {
          std::this_thread::sleep_for(std::chrono::milliseconds(25));
          std::lock_guard<std::mutex> lk(order_mtx);
          executed.push_back(id);
          tvb_gui::app::JobCompletionEvent ev;
          ev.success = true;
          ev.kind = tvb_gui::app::JobKind::ParameterSweep;
          ev.title = "Job " + std::to_string(id);
          ev.message = "Done " + std::to_string(id);
          return ev;
        },
        static_cast<double>(id * 100), "Job " + std::to_string(id)));
  }

  auto snap = jm.queue_snapshot();
  CHECK(snap.has_active && snap.queued.size() == 3u);
  CHECK(jm.total_pending_count() == 4u);

  // Move Job 4 up ahead of Job 3, and cancel Job 2 from queue -> expected run order: 1, 4, 3
  const uint64_t j2_id = snap.queued[0].id;
  const uint64_t j4_id = snap.queued[2].id;
  CHECK(jm.move_queued_job(j4_id, -1));
  CHECK(jm.cancel_queued_job(j2_id));
  auto snap2 = jm.queue_snapshot();
  CHECK(snap2.queued.size() == 2u);
  CHECK(snap2.queued[0].title == "Job 4");
  CHECK(snap2.queued[1].title == "Job 3");

  // Release gate and wait for entire queue to drain
  gate.store(true);
  jm.wait();

  CHECK(!jm.is_busy());
  CHECK(executed == std::vector<int>({1, 4, 3}));
  auto done = jm.poll_completed();
  CHECK(done.size() == 3u);
  auto notices = jm.poll_notices();
  CHECK(!notices.empty());

  // Now EMA rate for ParameterSweep is calibrated -> queuing a new sweep yields positive ETA
  gate.store(false);
  CHECK(jm.launch_generic_task(
      tvb_gui::app::JobKind::ParameterSweep, "Running calibrated job",
      [&](const std::atomic<bool>& cancel) {
        while (!gate.load() && !cancel.load()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        tvb_gui::app::JobCompletionEvent ev;
        ev.success = !cancel.load();
        ev.cancelled = cancel.load();
        ev.kind = tvb_gui::app::JobKind::ParameterSweep;
        ev.title = "Calibrated";
        return ev;
      },
      200.0, "Calibrated"));
  CHECK(jm.launch_generic_task(
      tvb_gui::app::JobKind::ParameterSweep, "Queued ETA job",
      [](const std::atomic<bool>&) {
        tvb_gui::app::JobCompletionEvent ev;
        ev.success = true;
        ev.kind = tvb_gui::app::JobKind::ParameterSweep;
        return ev;
      },
      400.0, "Queued ETA"));
  for (int t = 0; t < 100 && !jm.is_running(); ++t) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  auto snap3 = jm.queue_snapshot();
  CHECK(snap3.queued.size() == 1u);
  CHECK(snap3.queued[0].est_duration_s > 0.0);
  CHECK(snap3.total_eta_s > 0.0);

  // cancel_all clears queued job and cancels active job cleanly
  jm.cancel_all();
  jm.wait();
  CHECK(!jm.is_busy());
  CHECK(jm.queued_count() == 0u);
}

TVB_TEST(hardening_security_bounds_analyzers_and_project_jobs) {
  const fs::path tmp = fresh_temp_dir("hardening");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  // 1. B1 & B2: Downloader rejects non-HTTPS & shell-injection URLs cleanly without crashing
  {
    const fs::path out = tmp / "bad.bin";
    auto r1 = tvb_gui::io::download_url_to_file("http://example.com/a", out.string());
    CHECK(!r1.ok);
    auto r2 = tvb_gui::io::download_url_to_file("https://example.com/a$(id)\";echo hi", out.string());
    CHECK(!r2.ok);
    tvb_gui::io::CatalogDataset bad_item;
    bad_item.id = "bad";
    bad_item.filename = "../escape.zip";
    bad_item.url = "https://example.com/escape.zip";
    std::string derr;
    bool r3 = tvb_gui::io::download_and_import_dataset(dao, proj.id, bad_item, nullptr, nullptr, &derr);
    CHECK(!r3);
  }

  // 2. B4: H5 writer rejects under-sized vectors and does not leave a corrupt .h5 behind
  {
    tvb_gui::ConnectivityData bad_conn;
    bad_conn.number_of_regions = 4;
    bad_conn.weights = {1.0, 2.0};  // under-sized (expected 16)
    bad_conn.tract_lengths.assign(16, 10.0);
    bad_conn.region_labels = {"a", "b", "c", "d"};
    bad_conn.centres.assign(12, 0.0);
    const fs::path bad_h5 = tmp / "bad_conn.h5";
    std::string herr;
    CHECK(!tvb_gui::dao::write_connectivity_h5(bad_h5.string(), bad_conn, &herr));
    CHECK(!fs::exists(bad_h5));
  }

  // 3. B5 & I3: Importers reject invalid NIfTI sizeof_hdr, jagged CSV, bad sensor header without throwing; accept negative OBJ indices
  {
    const fs::path bad_nii = tmp / "bad_hdr.nii";
    std::vector<uint8_t> zeros(352 + 64 * 4, 0);
    if (FILE* f = std::fopen(bad_nii.c_str(), "wb")) {
      std::fwrite(zeros.data(), 1, zeros.size(), f);
      std::fclose(f);
    }
    CHECK(!tvb_gui::io::import_file_auto(dao, proj.id, bad_nii.string()).ok);

    const fs::path jag_csv = tmp / "jagged.csv";
    if (FILE* f = std::fopen(jag_csv.c_str(), "wb")) {
      std::fputs("1,2,3\n4,5\n", f);
      std::fclose(f);
    }
    CHECK(!tvb_gui::io::import_file_auto(dao, proj.id, jag_csv.string()).ok);

    const fs::path sens_hdr = tmp / "sens_hdr.txt";
    if (FILE* f = std::fopen(sens_hdr.c_str(), "wb")) {
      std::fputs("label x y z\nE1 1.0 2.0 3.0\nE2 4.0 5.0 6.0\n", f);
      std::fclose(f);
    }
    auto sr = tvb_gui::io::import_sensors_txt(dao, proj.id, sens_hdr.string(), "EEG");
    CHECK(sr.ok);

    const fs::path neg_obj = tmp / "neg_idx.obj";
    if (FILE* f = std::fopen(neg_obj.c_str(), "wb")) {
      std::fputs("v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n", f);
      std::fclose(f);
    }
    auto or_res = tvb_gui::io::import_obj_surface(dao, proj.id, neg_obj.string());
    CHECK(or_res.ok);
    auto surf = dao.load_surface(or_res.imported_gids[0]);
    CHECK(surf.has_value() && surf->number_of_triangles == 1);
    CHECK(surf->triangles[0] == 0 && surf->triangles[1] == 1 && surf->triangles[2] == 2);
  }

  // 4. I5: BOLD slow-TR wavelet frequency ordering, sample_period_unit=="s", T<8 coherence, NaN safety
  {
    tvb_gui::TimeSeriesData bold;
    bold.title = "BOLD_TR2s";
    bold.shape = {32, 1, 4, 1};
    bold.sample_period = 2.0;
    bold.sample_period_unit = "s";
    bold.data.resize(32 * 4, 0.0);
    for (int t = 0; t < 32; ++t) {
      for (int c = 0; c < 4; ++c) {
        bold.data[t * 4 + c] = std::sin(0.3 * t + c);
      }
    }
    bold.data[0] = std::numeric_limits<double>::quiet_NaN();
    auto wav = tvb_gui::analyzers::compute_wavelet_scalogram(bold, 0.25, 40.0, 8, 0.0);
    CHECK(wav.frequencies.size() == 8u);
    CHECK(wav.frequencies.front() < wav.frequencies.back());
    CHECK(wav.frequencies.back() <= 0.25);

    auto fft = tvb_gui::analyzers::compute_fourier_spectrum(bold);
    CHECK(!fft.frequencies.empty());
    CHECK(fft.frequencies.back() <= 0.26);  // Nyquist for TR=2s is 0.25 Hz, NOT 250 Hz!

    tvb_gui::TimeSeriesData tiny;
    tiny.shape = {4, 1, 2, 1};
    tiny.sample_period = 1.0;
    tiny.data = {1, 2, 3, 4, 2, 3, 4, 5};
    auto coh = tvb_gui::analyzers::compute_coherence_spectrum(tiny);
    CHECK(!coh.array_data.empty());
  }

  // 5. B6: Local monitor RegionMapping remapping in lower_to_ir
  {
    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.2);
    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(4, 6, 50.0);
    tvb_gui::RegionMappingData rm;
    rm.array_data.assign(static_cast<size_t>(surf.number_of_vertices), 0);
    for (size_t v = 0; v < rm.array_data.size(); ++v) {
      rm.array_data[v] = static_cast<int32_t>(v % 6u);
    }
    tvb_gui::ProjectionMatrixData proj_m;
    proj_m.n_sensors = 2;
    proj_m.n_sources = surf.number_of_vertices;
    proj_m.projection_data.assign(static_cast<size_t>(proj_m.n_sensors * proj_m.n_sources), 1.0);

    tvb_gui::MosaicConfigData mos = tvb_gui::MosaicConfigData::make_default_for_connectivity(conn);
    mos.subnets.resize(2);
    mos.subnets[1] = mos.subnets[0];
    mos.subnets[0].name = "S0";
    mos.subnets[0].node_indices = {0, 1, 2};
    mos.subnets[1].name = "S1";
    mos.subnets[1].node_indices = {3, 4, 5};
    mos.monitors.clear();
    tvb_gui::MonitorConfig mcfg;
    mcfg.kind = tvb::ir::MonitorKind::EEG;
    mcfg.is_local = true;
    mcfg.subnet_idx = 1;  // global regions 3,4,5 -> local cols 0,1,2
    mcfg.period = 2.0;
    mos.monitors.push_back(mcfg);
    std::string lerr;
    auto lowered = mos.lower_to_ir(conn, &surf, &rm, &proj_m, nullptr, &lerr);
    CHECK(lowered.has_value());
    if (lowered) {
      CHECK(lowered->mons.size() == 1u);
      CHECK(lowered->mons[0].gain.size() == 2u * 3u);
      double sum = 0.0;
      for (double g : lowered->mons[0].gain) sum += g;
      CHECK(sum > 0.0);
    }
  }

  // 6. Blocking #4 & I1: Project-tagged job tracking + XML escaping + folder collision guard
  {
    auto p2 = dao.create_project("Study <A> & B", "desc <tag>");
    CHECK(p2.has_value());
    auto p3 = dao.create_project("Study_<A>_&_B", "colliding sanitized name");
    CHECK(!p3.has_value());

    tvb_gui::app::JobManager jm;
    std::atomic<bool> gate{false};
    jm.launch_generic_task(
        tvb_gui::app::JobKind::SingleSimulation, "ProjJob",
        [&](const std::atomic<bool>& c) {
          while (!gate.load() && !c.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
          tvb_gui::app::JobCompletionEvent ev;
          ev.kind = tvb_gui::app::JobKind::SingleSimulation;
          ev.success = !c.load();
          ev.cancelled = c.load();
          return ev;
        },
        1.0, "ProjJob", p2->id);
    for (int i = 0; i < 60 && !jm.has_jobs_for_project(p2->id); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(jm.has_jobs_for_project(p2->id));
    CHECK(!jm.has_jobs_for_project(proj.id));
    jm.cancel_jobs_for_project(p2->id);
    gate.store(true);
    jm.wait();
    CHECK(!jm.has_jobs_for_project(p2->id));
  }
}

TVB_TEST(workbench_dynamics_mpr_and_suphopf) {
  auto& wb = tvb::workbench::default_workbench();
  CHECK(wb.list_tools().size() >= 5u);
  CHECK(wb.list_workflows().size() >= 3u);

  // 1. Montbrio-Pazo-Roxin PRX 2015 full workflow: phase portrait -> 1D S-curve -> 2D Fold/Cusp
  auto mpr = wb.run_workflow("workflow.mpr_bifurcation_map");
  if (!mpr.ok) std::cerr << "  mpr workflow err: " << mpr.error << "\n";
  CHECK(mpr.ok);
  CHECK(mpr.step_results.size() == 3u);
  CHECK(mpr.scenes.size() == 3u);

  // Step 0: Phase portrait at (eta=-5, J=15) must recover all 3 equilibria + nullclines + separatrices
  const auto& pp = mpr.step_results[0];
  CHECK(pp.payload["n_equilibria"].get<int>() == 3);
  CHECK(!pp.scenes[0].arrows.empty());
  CHECK(pp.scenes[0].polylines.size() >= 4u);  // nullclines + saddle separatrices
  bool saw_saddle = false, saw_stable = false;
  for (const auto& eq : pp.payload["equilibria"]) {
    if (eq["stability"] == "saddle") saw_saddle = true;
    if (eq["stable"].get<bool>()) saw_stable = true;
  }
  CHECK(saw_saddle && saw_stable);

  // Step 1: 1D continuation in eta must find 2 LP folds
  const auto& c1 = mpr.step_results[1];
  CHECK(c1.payload["n_lp"].get<int>() >= 2);
  CHECK(!c1.scenes[0].polylines.empty());

  // Step 2: 2D codim-2 fold curve in (eta, J) must find Cusp (CP)
  const auto& c2 = mpr.step_results[2];
  CHECK(c2.payload["n_points"].get<int>() > 20);
  bool saw_cp = false;
  for (const auto& sp : c2.payload["codim2_points"]) {
    if (sp["type"] == "CP") saw_cp = true;
  }
  CHECK(saw_cp);

  // 2. SupHopf portrait + supercritical Hopf limit-cycle continuation
  auto hopf = wb.run_workflow("workflow.hopf_portrait_and_lc");
  if (!hopf.ok) std::cerr << "  hopf workflow err: " << hopf.error << "\n";
  CHECK(hopf.ok);
  CHECK(hopf.step_results.size() == 2u);
  const auto& h1d = hopf.step_results[1];
  CHECK(h1d.payload["n_hb"].get<int>() >= 1);
  CHECK(h1d.payload["n_lc_branches"].get<int>() >= 1);
  bool saw_super_hb = false;
  for (const auto& sp : h1d.payload["special_points"]) {
    if (sp["type"] == "HB" && sp.contains("l1") && sp["l1"].get<double>() < 0.0) {
      saw_super_hb = true;
      CHECK_NEAR(sp["par1"].get<double>(), 0.0, 1e-2);
    }
  }
  CHECK(saw_super_hb);

  // 3. JSON string bridge (used by iOS Swift/ObjC++ surface)
  const std::string tools_json = wb.list_tools_json("dynamics");
  CHECK(tools_json.find("dyn.continue_1d") != std::string::npos);
  const std::string res_json = wb.invoke_tool_json("dyn.phase_plane_2d", R"({"model":"SupHopf","params":{"a":0.2}})");
  auto parsed = nlohmann::json::parse(res_json);
  CHECK(parsed["ok"].get<bool>());
  CHECK(!parsed["scenes"].empty());
}

TVB_TEST(workbench_fit_adjoint_and_sweep_bridge) {
  auto& wb = tvb::workbench::default_workbench();

  // 1. Composed workflow: coarse SIMD sweep -> score_targets_on_sweep -> reverse-mode adjoint polish
  auto wf = wb.run_workflow("workflow.sweep_to_adjoint_fit");
  if (!wf.ok) {
    std::cerr << "  fit workflow err: " << wf.error << "\n";
    CHECK(wf.ok);
    return;
  }
  CHECK(wf.ok);
  CHECK(wf.step_results.size() == 2u);
  const auto& sw = wf.step_results[0];
  const auto& fit = wf.step_results[1];
  CHECK(sw.ok && fit.ok);
  const double init_loss = fit.payload["initial_loss"].get<double>();
  const double final_loss = fit.payload["final_loss"].get<double>();
  CHECK(final_loss < init_loss);
  const double fitted_I = fit.payload["fitted_params"]["model.I"].get<double>();
  CHECK_NEAR(fitted_I, 0.35, 0.12);

  // 2. Differentiable feature target (var) + coupling_scale recovery
  auto feat_fit = wb.invoke_tool("fit.run_adjoint", {
      {"model", "Generic2dOscillator"},
      {"target_kind", "var"},
      {"n_nodes", 4},
      {"n_steps", 80},
      {"n_iters", 20},
      {"lr", 0.15},
      {"fit_params", nlohmann::json::array({{{"path", "coupling_scale"}, {"init", 0.6}, {"lo", 0.1}, {"hi", 2.0}}})},
      {"true_params", {{"coupling_scale", 1.2}}},
  });
  if (!feat_fit.ok) std::cerr << "  feat_fit err: " << feat_fit.error << "\n";
  CHECK(feat_fit.ok);
  CHECK(feat_fit.payload["final_loss"].get<double>() < feat_fit.payload["initial_loss"].get<double>());
}

TVB_TEST(workbench_full_project_tools_and_workflows) {
  const fs::path tmp = fresh_temp_dir("wb_proj");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);
  CHECK(wb.list_tools().size() >= 23u);
  CHECK(wb.list_workflows().size() >= 6u);

  // 1. Data tools: synthetic kit -> list -> lesion
  auto kit = wb.invoke_tool("data.create_synthetic_kit", {{"n_regions", 6}, {"sim_length_ms", 60.0}});
  if (!kit.ok) std::cerr << "  kit err: " << kit.error << "\n";
  CHECK(kit.ok && kit.created_gids.size() == 4u && !kit.scenes.empty() && kit.scenes[0].has_heatmap);

  auto lst = wb.invoke_tool("data.list_datatypes");
  CHECK(lst.ok && lst.payload["count"].get<int>() == 4);

  auto les = wb.invoke_tool("data.lesion_connectivity", {{"lesion_node", 0}, {"normalize", "tract"}});
  CHECK(les.ok && les.created_gids.size() == 1u);

  // 2. Composed Simulate + Analyze workflow (Sim -> FC + Fourier PSD + MSE)
  auto sa = wb.run_workflow("workflow.simulate_and_analyze",
                            {{"0", {{"length_ms", 80.0}}}});
  if (!sa.ok) std::cerr << "  sim_and_analyze err: " << sa.error << "\n";
  CHECK(sa.ok && sa.step_results.size() == 4u && sa.scenes.size() == 4u);
  CHECK(sa.scenes[1].has_heatmap);  // FC heatmap
  CHECK(!sa.scenes[2].polylines.empty());  // Fourier PSD curve
  CHECK(!sa.scenes[3].polylines.empty());  // MSE curve

  // 3. Remaining analyzers (FCD, PCA, Graph) via unified analyze.run
  for (const char* k : {"fcd", "pca", "graph"}) {
    auto ar = wb.invoke_tool("analyze.run", {{"kind", k}});
    if (!ar.ok) std::cerr << "  analyze " << k << " err: " << ar.error << "\n";
    CHECK(ar.ok && !ar.scenes.empty());
  }

  // 4. SIMD Parameter Sweep via explore.run_sweep
  auto sw = wb.invoke_tool("explore.run_sweep", {{"n_steps", 2}, {"length_ms", 40.0}});
  if (!sw.ok) std::cerr << "  sweep err: " << sw.error << "\n";
  CHECK(sw.ok && !sw.scenes.empty() && sw.scenes[0].has_heatmap);

  // 5. Full 4-stage SBI pipeline workflow (Sample -> Train -> Calibrate -> Infer)
  auto sbi = wb.run_workflow("workflow.full_sbi_pipeline",
                             {{"0", {{"n_sims", 36}, {"length_ms", 40.0}}},
                              {"1", {{"n_epochs", 10}}},
                              {"2", {{"n_cal", 8}}},
                              {"3", {{"n_samples", 100}}}});
  if (!sbi.ok) std::cerr << "  sbi workflow err: " << sbi.error << "\n";
  CHECK(sbi.ok && sbi.step_results.size() == 4u && sbi.created_gids.size() == 4u);

  // 6. ProjectDAO-backed Simulate -> Adjoint Fit workflow (saves _fitted MosaicConfig!)
  auto pfit = wb.run_workflow("workflow.project_sim_and_fit",
                              {{"0", {{"length_ms", 50.0}}},
                               {"1", {{"n_iters", 10}, {"max_steps", 60}}}});
  if (!pfit.ok) std::cerr << "  project_sim_and_fit err: " << pfit.error << "\n";
  CHECK(pfit.ok && pfit.step_results.size() == 2u);
  CHECK(pfit.step_results[1].created_types.size() == 1u &&
        pfit.step_results[1].created_types[0] == "MosaicConfig");

  // 7. Asynchronous FIFO JobManager queue dispatch + poll_completed_tools
  CHECK(wb.enqueue_tool("analyze.run", {{"kind", "fc"}}));
  jm.wait();
  auto done_tools = wb.poll_completed_tools();
  CHECK(done_tools.size() == 1u && done_tools[0].ok && !done_tools[0].scenes.empty());
}

TVB_TEST(session_dag_and_parity_tools) {
  const fs::path tmp = fresh_temp_dir("session_dag");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  // 1. All 23 tools registered with valid param ranges & enum choices
  const auto all_tools = wb.list_tools();
  CHECK(all_tools.size() >= 23u);
  for (const auto& t : all_tools) {
    for (const auto& p : t.params) {
      if (p.kind == tvb::workbench::ParamKind::Float ||
          p.kind == tvb::workbench::ParamKind::Int) {
        CHECK(p.has_range);
        CHECK(p.max_val >= p.min_val);
      } else if (p.kind == tvb::workbench::ParamKind::Enum) {
        CHECK(!p.enum_choices.empty());
      }
    }
  }

  // 2. Plot2DScene JSON deserialization safety & round-trip
  {
    auto bad_sc = tvb::workbench::plot_scene_from_json(nlohmann::json{
        {"id", nullptr},
        {"x_min", "bad"},
        {"has_heatmap", true},
        {"heatmap", {{"rows", -2}, {"cols", 3}, {"values", nlohmann::json::array({1.0, nullptr, "x"})}}},
        {"polylines", nlohmann::json::array({{{"xs", {1.0, 2.0}}, {"ys", {3.0}}}})},
    });
    CHECK(!bad_sc.has_heatmap);
    CHECK(std::isfinite(bad_sc.x_min) && bad_sc.x_max > bad_sc.x_min);
    CHECK(bad_sc.polylines.size() == 1u && bad_sc.polylines[0].xs.size() == 1u);
  }

  // 3. SessionDAG auto-wiring: kit -> mosaic.configure -> sim.run_mosaic -> analyze.run
  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, nullptr);  // sync mode first for deterministic reactivity checks
  dag.new_session("Reactive Study");
  CHECK(dag.session_id().size() == 8u);
  CHECK(dag.active_branch_id() == "main");

  const std::string c_kit = dag.add_cell("data.create_synthetic_kit",
                                         {{"n_regions", 6}, {"sim_length_ms", 60.0}});
  const std::string c_mos = dag.add_cell("mosaic.configure",
                                         {{"model", "Generic2dOscillator"},
                                          {"coupling", 0.18},
                                          {"noise", 0.001},
                                          {"length_ms", 60.0}});
  const std::string c_sim = dag.add_cell("sim.run_mosaic", {{"length_ms", 60.0}});
  const std::string c_fc = dag.add_cell("analyze.run", {{"kind", "fc"}});

  {
    const auto* mos_cell = dag.find_cell(c_mos);
    const auto* sim_cell = dag.find_cell(c_sim);
    const auto* fc_cell = dag.find_cell(c_fc);
    CHECK(mos_cell && mos_cell->state == tvb::workbench::CellState::Clean);
    CHECK(mos_cell->input_bindings.count("mosaic_gid") &&
          mos_cell->input_bindings.at("mosaic_gid") == "cell:" + c_kit);
    CHECK(sim_cell && sim_cell->input_bindings.count("mosaic_gid") &&
          sim_cell->input_bindings.at("mosaic_gid") == "cell:" + c_mos);
    CHECK(sim_cell && sim_cell->input_bindings.count("conn_gid") &&
          sim_cell->input_bindings.at("conn_gid") == "cell:" + c_kit);
    CHECK(fc_cell && fc_cell->input_bindings.count("ts_gid") &&
          fc_cell->input_bindings.at("ts_gid") == "cell:" + c_sim);
  }

  CHECK(dag.run_all_blocking());
  CHECK(dag.find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_fc)->state == tvb::workbench::CellState::Clean);
  CHECK(!dag.find_cell(c_fc)->scenes.empty() && dag.find_cell(c_fc)->scenes[0].has_heatmap);
  const std::string fc1_gid = dag.find_cell(c_fc)->output_gids.front();

  // 4. Reactivity: fast cell (<1000ms) auto-reruns; simulated slow cell (>1000ms) goes Stale;
  //    always_rerun_all=true forces slow cell to auto-rerun.
  {
    const std::string prev_mos_gid = dag.find_cell(c_mos)->output_gids.front();
    dag.set_cell_param(c_mos, "coupling", 0.28);
    CHECK(dag.find_cell(c_mos)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_mos)->output_gids.front() != prev_mos_gid);
    CHECK(dag.find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_fc)->state == tvb::workbench::CellState::Clean);

    // Simulate slow execution on c_sim
    dag.find_cell_mut(c_sim)->last_elapsed_ms = 2500.0;
    dag.set_cell_param(c_sim, "length_ms", 70.0);
    CHECK(dag.find_cell(c_sim)->state == tvb::workbench::CellState::Stale);
    CHECK(dag.find_cell(c_fc)->state == tvb::workbench::CellState::Stale);
    CHECK(dag.stale_count() >= 2u);

    // Setting always_rerun_all=true causes slow cell to auto-rerun
    dag.policy_mut().always_rerun_all = true;
    dag.set_cell_param(c_sim, "length_ms", 65.0);
    CHECK(dag.find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_fc)->state == tvb::workbench::CellState::Clean);
    dag.policy_mut().always_rerun_all = false;
  }

  // 5. Branching: fork after kit, lesion connectivity -> sim -> FC -> compare.diff vs branch 1 FC
  const std::string b2 = dag.fork_branch(c_kit, "Lesioned");
  CHECK(dag.active_branch_id() == b2);
  CHECK(dag.branches().size() == 2u);
  CHECK(dag.active_branch_cells().size() == 1u && dag.active_branch_cells()[0]->id == c_kit);

  const std::string c_les = dag.add_cell("data.lesion_connectivity",
                                         {{"lesion_node", 0}, {"scale", 0.5}});
  const std::string c_sim2 = dag.add_cell("sim.run_mosaic", {{"length_ms", 60.0}});
  const std::string c_fc2 = dag.add_cell("analyze.run", {{"kind", "fc"}});
  CHECK(dag.find_cell(c_sim2)->input_bindings.at("conn_gid") == "cell:" + c_les);
  CHECK(dag.find_cell(c_sim2)->input_bindings.at("mosaic_gid") == "cell:" + c_kit);
  CHECK(dag.run_all_blocking());
  CHECK(dag.find_cell(c_fc2)->state == tvb::workbench::CellState::Clean);

  const std::string c_diff = dag.add_cell(
      "compare.diff",
      {{"analysis_a_gid", "cell:" + c_fc},
       {"analysis_b_gid", "cell:" + c_fc2},
       {"label", "Lesion vs Baseline FC"}});
  const auto* diff_cell = dag.find_cell(c_diff);
  CHECK(diff_cell && diff_cell->state == tvb::workbench::CellState::Clean);
  CHECK(!diff_cell->scenes.empty() && diff_cell->scenes[0].has_heatmap &&
        diff_cell->scenes[0].heatmap.diverging);
  CHECK(diff_cell->payload.contains("pearson_r") && diff_cell->payload.contains("l2_norm"));
  CHECK(diff_cell->payload["analysis_a_gid"].get<std::string>() !=
        diff_cell->payload["analysis_b_gid"].get<std::string>());
  const size_t diff_heatmap_vals = diff_cell->scenes[0].heatmap.values.size();
  CHECK(!fc1_gid.empty());

  // Also test viz.brain cell resolves project assets cleanly
  const std::string c_viz = dag.add_cell("viz.brain", {{"mode", "surface"}, {"yaw_deg", -30.0}});
  const auto* viz_cell = dag.find_cell(c_viz);
  CHECK(viz_cell && viz_cell->state == tvb::workbench::CellState::Clean);
  CHECK(!viz_cell->payload["conn_gid"].get<std::string>().empty());
  CHECK(!viz_cell->payload["surf_gid"].get<std::string>().empty());
  CHECK(!viz_cell->payload["ts_gid"].get<std::string>().empty());

  // 6. Fuzzy suggest_next ranks analyze.run / fit.run_adjoint / viz.brain as type_compatible after sim.run_mosaic
  {
    const auto suggs = dag.suggest_next(c_sim2, "");
    bool compat_analyze = false, compat_fit = false, compat_viz = false;
    for (const auto& it : suggs) {
      if (it.id == "analyze.run" && it.type_compatible) compat_analyze = true;
      if (it.id == "fit.run_adjoint" && it.type_compatible) compat_fit = true;
      if (it.id == "viz.brain" && it.type_compatible) compat_viz = true;
    }
    CHECK(compat_analyze && compat_fit && compat_viz);
    CHECK(!suggs.empty() && suggs.front().type_compatible);

    const auto fuzzy = dag.suggest_next(c_sim2, "anlz");
    bool saw_analyze = false;
    for (const auto& it : fuzzy) {
      if (it.id == "analyze.run") saw_analyze = true;
    }
    CHECK(saw_analyze);
  }

  // 7. Persistence: save_to_dao -> prefix load_from_dao + load_latest_from_dao + file round-trip
  {
    std::string serr;
    CHECK(dag.save_to_dao(&serr));
    const std::string prefix4 = dag.session_id().substr(0, 4);

    tvb::workbench::SessionDAG dag_prefix;
    dag_prefix.bind(&wb, &dao, proj.id);
    CHECK(dag_prefix.load_from_dao(prefix4, &serr));
    CHECK(dag_prefix.session_id() == dag.session_id());
    CHECK(dag_prefix.title() == "Reactive Study");
    CHECK(dag_prefix.branches().size() == 2u);
    CHECK(dag_prefix.active_branch_id() == b2);
    CHECK(dag_prefix.active_branch_cells().size() == dag.active_branch_cells().size());
    const auto* restored_diff = dag_prefix.find_cell(c_diff);
    CHECK(restored_diff && !restored_diff->scenes.empty() &&
          restored_diff->scenes[0].has_heatmap && restored_diff->scenes[0].heatmap.diverging);
    CHECK(restored_diff->scenes[0].heatmap.values.size() == diff_heatmap_vals);

    tvb::workbench::SessionDAG dag_latest;
    dag_latest.bind(&wb, &dao, proj.id);
    CHECK(dag_latest.load_latest_from_dao(&serr));
    CHECK(dag_latest.session_id() == dag.session_id());
    CHECK(dag_latest.switch_branch("main"));
    CHECK(dag_latest.active_branch_cells().size() == 4u);

    const fs::path spath = tmp / "session_roundtrip.json";
    CHECK(dag.save_to_file(spath.string(), &serr));
    tvb::workbench::SessionDAG dag_file;
    dag_file.bind(&wb, &dao, proj.id);
    CHECK(dag_file.load_from_file(spath.string(), &serr));
    CHECK(dag_file.session_id() == dag.session_id());
    CHECK(dag_file.active_branch_cells().size() == dag.active_branch_cells().size());

    CHECK(!dao.list_sessions(proj.id).empty());
    CHECK(dao.delete_session(dag.session_id(), &serr));
    CHECK(dao.list_sessions(proj.id).empty());
  }

  // 8. Async JobManager execution + poll_async_completions
  {
    dag.bind(&wb, &dao, proj.id, &jm);
    CHECK(dag.run_cell(c_sim2, /*cascade_downstream=*/true, /*force_sync=*/false));
    CHECK(dag.running_or_queued_count() >= 1u);
    jm.wait();
    CHECK(dag.poll_async_completions());
    CHECK(dag.find_cell(c_sim2)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_fc2)->state == tvb::workbench::CellState::Clean);
  }

  // 9. Cohort parity tools: data.generate_cohort -> analyze.batch_cohort -> sbi.batch_cohort_infer
  {
    auto p2 = dao.create_project("Cohort_Parity_Test");
    CHECK(p2.has_value());
    wb.bind_project(&dao, p2->id, &jm);

    auto coh = wb.invoke_tool("data.generate_cohort",
                              {{"n_subjects", 2}, {"tag", "STUDY"}, {"length_ms", 40.0}});
    if (!coh.ok) std::cerr << "  generate_cohort err: " << coh.error << "\n";
    CHECK(coh.ok && coh.created_gids.size() == 6u);

    auto bfc = wb.invoke_tool("analyze.batch_cohort", {{"kind", "fc"}});
    if (!bfc.ok) std::cerr << "  batch_cohort err: " << bfc.error << "\n";
    CHECK(bfc.ok && !bfc.scenes.empty() && bfc.scenes[0].has_heatmap);
    CHECK(bfc.payload.contains("cohort_mean_gid") &&
          !bfc.payload["cohort_mean_gid"].get<std::string>().empty());

    // Train a quick posterior on the cohort mosaic and run sbi.batch_cohort_infer
    auto bank = wb.invoke_tool("sbi.sample_bank", {{"n_sims", 24}, {"length_ms", 40.0}, {"burn_in_ms", 5.0}});
    CHECK(bank.ok);
    auto post = wb.invoke_tool("sbi.train_posterior", {{"estimator", "MDN"}, {"n_epochs", 8}});
    CHECK(post.ok);
    auto cinf = wb.invoke_tool("sbi.batch_cohort_infer", {{"n_samples", 60}, {"param_dim", 0}});
    if (!cinf.ok) std::cerr << "  sbi.batch_cohort_infer err: " << cinf.error << "\n";
    CHECK(cinf.ok && cinf.created_gids.size() == 2u);
    CHECK(!cinf.scenes.empty() && !cinf.scenes[0].polylines.empty() &&
          !cinf.scenes[0].markers.empty());
  }
}

TVB_TEST(granular_from_scratch_pipeline) {
  const fs::path tmp = fresh_temp_dir("granular_wb");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  // 1. Verify exact registered tool count (43) and workflow count (10) + valid param specs
  const auto all_tools = wb.list_tools();
  const auto all_wfs = wb.list_workflows();
  CHECK(all_tools.size() == 43u);
  CHECK(all_wfs.size() == 10u);
  for (const auto& t : all_tools) {
    for (const auto& p : t.params) {
      if (p.kind == tvb::workbench::ParamKind::Float ||
          p.kind == tvb::workbench::ParamKind::Int) {
        CHECK(p.has_range);
        CHECK(p.max_val >= p.min_val);
      } else if (p.kind == tvb::workbench::ParamKind::Enum) {
        CHECK(!p.enum_choices.empty());
      }
    }
  }

  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, nullptr);
  dag.new_session("Granular Corticothalamic Study");

  // 2. Empty session suggest_next promotes atomic entry bricks + showcase workflows
  {
    const auto entry = dag.suggest_next("", "");
    CHECK(!entry.empty());
    CHECK(entry[0].id == "data.load_tvb_dataset");
    bool saw_conn = false, saw_imp = false, saw_ct_wf = false, saw_mpr_wf = false, saw_pp = false;
    for (size_t i = 0; i < std::min<size_t>(8u, entry.size()); ++i) {
      if (entry[i].id == "conn.synthetic") saw_conn = true;
      if (entry[i].id == "data.import_file") saw_imp = true;
      if (entry[i].id == "workflow.corticothalamic_sweep") saw_ct_wf = true;
      if (entry[i].id == "workflow.mpr_bifurcation_map") saw_mpr_wf = true;
      if (entry[i].id == "dyn.phase_plane_2d") saw_pp = true;
    }
    CHECK(saw_conn && saw_imp && saw_ct_wf && saw_mpr_wf && saw_pp);
  }

  // 3. Full from-scratch pipeline through SessionDAG:
  //    conn.synthetic(12) -> conn.slice(0..8) -> surface.synthetic
  //    -> mosaic.add_subnetwork(cortex 0:6, MPR) -> mosaic.add_subnetwork(thalamus 6:8, G2D)
  //    -> mosaic.add_projection(0->1) -> mosaic.add_stimulus -> mosaic.add_monitor(TemporalAverage)
  //    -> dyn.continue_1d (auto-wired to Mosaic, inherits MPR!)
  //    -> param.space (auto-wired to Mosaic + dyn.continue_1d, LogNormal on axis1)
  //    -> feature.pipeline
  //    -> explore.run_sweep (auto-wired to Mosaic + ParameterSpace + FeaturePipeline)
  //    -> sbi.sample_bank (auto-wired to same ParameterSpace + FeaturePipeline)
  const std::string c_conn = dag.add_cell("conn.synthetic", {{"n_regions", 12}, {"density", 0.30}, {"speed", 4.0}});
  CHECK(dag.find_cell(c_conn)->state == tvb::workbench::CellState::Clean);
  CHECK(!dag.find_cell(c_conn)->scenes.empty() && dag.find_cell(c_conn)->scenes[0].has_heatmap);

  const std::string c_slice = dag.add_cell("conn.slice", {{"start_idx", 0}, {"end_idx", 8}, {"zero_diagonal", true}});
  CHECK(dag.find_cell(c_slice)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_slice)->input_bindings.at("conn_gid") == "cell:" + c_conn);
  CHECK(dag.find_cell(c_slice)->payload["n_regions"].get<int>() == 8);

  const std::string c_surf = dag.add_cell("surface.synthetic", {{"lat_steps", 8}, {"lon_steps", 12}});
  CHECK(dag.find_cell(c_surf)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_surf)->output_types.size() == 2u);
  CHECK(dag.find_cell(c_surf)->output_types[0] == "Surface");
  CHECK(dag.find_cell(c_surf)->output_types[1] == "RegionMapping");

  const std::string c_sub1 = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "cortex"}, {"model", "MontbrioPazoRoxin"},
       {"node_start", 0}, {"node_end", 6}, {"dt", 0.5},
       {"intra_a", 0.15}, {"noise_nsig", 0.001}, {"length_ms", 50.0}});
  CHECK(dag.find_cell(c_sub1)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_sub1)->input_bindings.at("conn_gid") == "cell:" + c_slice);
  CHECK(dag.find_cell(c_sub1)->payload["mosaic_summary"]["n_subnets"].get<int>() == 1);

  const std::string c_sub2 = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "thalamus"}, {"model", "Generic2dOscillator"},
       {"node_start", 6}, {"node_end", 8}, {"dt", 0.5},
       {"intra_a", 0.10}, {"noise_nsig", 0.001}, {"length_ms", 50.0}});
  CHECK(dag.find_cell(c_sub2)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_sub2)->input_bindings.at("mosaic_gid") == "cell:" + c_sub1);
  CHECK(dag.find_cell(c_sub2)->payload["mosaic_summary"]["n_subnets"].get<int>() == 2);

  const std::string c_proj = dag.add_cell(
      "mosaic.add_projection",
      {{"name", "c2t"}, {"src_subnet", 0}, {"tgt_subnet", 1}, {"coupling_a", 0.05}, {"scale", 1.0}});
  CHECK(dag.find_cell(c_proj)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_proj)->input_bindings.at("mosaic_gid") == "cell:" + c_sub2);
  CHECK(dag.find_cell(c_proj)->payload["mosaic_summary"]["n_projections"].get<int>() == 1);

  const std::string c_stim = dag.add_cell(
      "mosaic.add_stimulus",
      {{"subnet_idx", 0}, {"kind", "PulseTrain"}, {"amp", 0.2}, {"onset", 10.0},
       {"duration", 10.0}, {"period", 50.0}, {"target_node", 0}});
  CHECK(dag.find_cell(c_stim)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_stim)->payload["mosaic_summary"]["subnets"][0]["stim_enabled"].get<bool>());

  const std::string c_mon = dag.add_cell(
      "mosaic.add_monitor",
      {{"kind", "TemporalAverage"}, {"period", 5.0}, {"replace_existing", true}});
  CHECK(dag.find_cell(c_mon)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_mon)->payload["mosaic_summary"]["n_monitors"].get<int>() == 1);

  // dyn.continue_1d auto-wired to Mosaic, inherits MontbrioPazoRoxin from subnet 0
  const std::string c_dyn = dag.add_cell(
      "dyn.continue_1d",
      {{"subnet_idx", 0}, {"param_name", "eta"}, {"p_min", -10.0}, {"p_max", 2.0}, {"continue_lc", false}});
  {
    const auto* dyn_cell = dag.find_cell(c_dyn);
    CHECK(dyn_cell && dyn_cell->state == tvb::workbench::CellState::Clean);
    CHECK(dyn_cell->input_bindings.at("mosaic_gid") == "cell:" + c_mon);
    CHECK(dyn_cell->payload["model"].get<std::string>() == "MontbrioPazoRoxin");
    CHECK(dyn_cell->payload["inherited_from_mosaic"].get<bool>());
    CHECK(dyn_cell->output_types.size() == 1u && dyn_cell->output_types[0] == "DynamicsRange");
    CHECK(dyn_cell->payload.contains("dynamics_range"));
    const auto& dr = dyn_cell->payload["dynamics_range"];
    CHECK(dr["kind"].get<std::string>() == "range_1d");
    CHECK(dr["param_name"].get<std::string>() == "eta");
    CHECK(dr["bifurcation_points"].is_array() && dr["bifurcation_points"].size() >= 2u);
    CHECK(dr["suggested_lo"].get<double>() >= -10.0 && dr["suggested_hi"].get<double>() <= 2.0);
    CHECK(dr["suggested_hi"].get<double>() > dr["suggested_lo"].get<double>());
  }

  // param.space auto-wired to Mosaic + dyn.continue_1d, with LogNormal dist on axis1
  const std::string c_ps = dag.add_cell(
      "param.space",
      {{"seed_from_dyn", true}, {"axis0_key", ""}, {"axis0_steps", 2},
       {"axis1_key", "inter0.a"}, {"axis1_dist", "LogNormal"},
       {"axis1_lo", 0.02}, {"axis1_hi", 0.30}, {"axis1_steps", 2}});
  {
    const auto* ps_cell = dag.find_cell(c_ps);
    CHECK(ps_cell && ps_cell->state == tvb::workbench::CellState::Clean);
    CHECK(ps_cell->input_bindings.at("mosaic_gid") == "cell:" + c_mon);
    CHECK(ps_cell->input_bindings.at("dyn_range") == "cell:" + c_dyn);
    CHECK(ps_cell->output_types.size() == 1u && ps_cell->output_types[0] == "ParameterSpace");
    CHECK(ps_cell->payload.contains("available_params") && ps_cell->payload["available_params"].size() >= 10u);
    const auto& ps = ps_cell->payload["parameter_space"];
    CHECK(ps["seeded_from_dyn"].get<bool>());
    CHECK(ps["axes"].size() == 2u);
    CHECK(ps["axes"][0]["key"].get<std::string>() == "s0.param.eta");
    CHECK(ps["axes"][1]["key"].get<std::string>() == "proj0.coupling.a");
    CHECK(ps["axes"][1]["dist"].get<std::string>() == "LogNormal");
    CHECK(ps["total_grid_points"].get<int>() == 4);
    CHECK(!ps_cell->scenes.empty() && !ps_cell->scenes[0].markers.empty());
  }

  // feature.pipeline
  const std::string c_fp = dag.add_cell(
      "feature.pipeline",
      {{"burn_in_ms", 10.0}, {"feat_mean", true}, {"feat_std", true},
       {"feat_rms", true}, {"feat_avg_power", false}, {"display_metric", "rms"}});
  {
    const auto* fp_cell = dag.find_cell(c_fp);
    CHECK(fp_cell && fp_cell->state == tvb::workbench::CellState::Clean);
    CHECK(fp_cell->output_types.size() == 1u && fp_cell->output_types[0] == "FeaturePipeline");
    CHECK(fp_cell->payload["feature_pipeline"]["display_metric"].get<std::string>() == "rms");
    CHECK(fp_cell->payload["feature_pipeline"]["features"].size() == 3u);
  }

  // explore.run_sweep auto-wired to Mosaic + Connectivity + ParameterSpace + FeaturePipeline
  const std::string c_sw = dag.add_cell("explore.run_sweep", {{"length_ms", 40.0}});
  {
    const auto* sw_cell = dag.find_cell(c_sw);
    CHECK(sw_cell);
    CHECK(sw_cell->input_bindings.at("mosaic_gid") == "cell:" + c_mon);
    CHECK(sw_cell->input_bindings.at("conn_gid") == "cell:" + c_slice);
    CHECK(sw_cell->input_bindings.at("param_space") == "cell:" + c_ps);
    CHECK(sw_cell->input_bindings.at("feature_pipeline") == "cell:" + c_fp);
    // compatible_sources_for_port includes JSON spec artifact cells!
    const auto ps_srcs = dag.compatible_sources_for_port(c_sw, "param_space");
    CHECK(std::find(ps_srcs.begin(), ps_srcs.end(), "cell:" + c_ps) != ps_srcs.end());
    const auto fp_srcs = dag.compatible_sources_for_port(c_sw, "feature_pipeline");
    CHECK(std::find(fp_srcs.begin(), fp_srcs.end(), "cell:" + c_fp) != fp_srcs.end());
  }

  // sbi.sample_bank auto-wired to same Mosaic + ParameterSpace (with LogNormal!) + FeaturePipeline
  const std::string c_sbi = dag.add_cell("sbi.sample_bank", {{"n_sims", 20}, {"length_ms", 40.0}});
  {
    const auto* sbi_cell = dag.find_cell(c_sbi);
    CHECK(sbi_cell);
    CHECK(sbi_cell->input_bindings.at("mosaic_gid") == "cell:" + c_mon);
    CHECK(sbi_cell->input_bindings.at("param_space") == "cell:" + c_ps);
    CHECK(sbi_cell->input_bindings.at("feature_pipeline") == "cell:" + c_fp);
  }

  CHECK(dag.run_all_blocking());
  {
    const auto* sw_cell = dag.find_cell(c_sw);
    if (!sw_cell->error.empty()) std::cerr << "  granular sweep err: " << sw_cell->error << "\n";
    CHECK(sw_cell->state == tvb::workbench::CellState::Clean);
    CHECK(!sw_cell->scenes.empty() && sw_cell->scenes[0].has_heatmap);
    CHECK(sw_cell->payload["axis0"].get<std::string>() == "s0.param.eta");
    CHECK(sw_cell->payload["axis1"].get<std::string>() == "proj0.coupling.a");
    CHECK(sw_cell->payload["display_metric"].get<std::string>() == "rms");

    const auto* sbi_cell = dag.find_cell(c_sbi);
    if (!sbi_cell->error.empty()) std::cerr << "  granular sbi err: " << sbi_cell->error << "\n";
    CHECK(sbi_cell->state == tvb::workbench::CellState::Clean);
    CHECK(!sbi_cell->output_gids.empty());
    CHECK(sbi_cell->payload["param_names"].size() == 2u);
    CHECK(sbi_cell->payload["param_names"][0].get<std::string>() == "s0.param.eta");
    CHECK(sbi_cell->payload["param_names"][1].get<std::string>() == "proj0.coupling.a");
    CHECK(sbi_cell->payload["prior_dists"][1].get<std::string>() == "LogNormal");
    CHECK(sbi_cell->payload["feature_names"].size() == 3u);
    auto bank = dao.load_simulation_bank(sbi_cell->output_gids[0]);
    CHECK(bank.has_value() && bank->n_valid > 0 && bank->param_dim == 2);
    auto restored_prior = tvb_gui::app::deserialize_product_prior_json(bank->prior_spec_json, 2);
    CHECK(restored_prior.has_value() && restored_prior->dims.size() == 2u);
    CHECK(restored_prior->dims[0].kind == tvb::infer::PriorKind::BoxUniform);
    CHECK(restored_prior->dims[1].kind == tvb::infer::PriorKind::LogNormal);
  }

  // 3B. Verify 1D ParameterSpace -> 1D curve sweep AND suggest_next boosts across artifact types
  {
    const auto s_conn = dag.suggest_next(c_slice, "");
    CHECK(!s_conn.empty() && s_conn[0].id == "mosaic.add_subnetwork");
    const auto s_dyn = dag.suggest_next(c_dyn, "");
    CHECK(!s_dyn.empty() && s_dyn[0].id == "param.space");
    const auto s_ps = dag.suggest_next(c_ps, "");
    CHECK(!s_ps.empty() && s_ps[0].type_compatible);
    bool ps_has_fp = false, ps_has_sw = false, ps_has_sbi = false;
    for (size_t i = 0; i < std::min<size_t>(4u, s_ps.size()); ++i) {
      if (s_ps[i].id == "feature.pipeline") ps_has_fp = true;
      if (s_ps[i].id == "explore.run_sweep") ps_has_sw = true;
      if (s_ps[i].id == "sbi.sample_bank") ps_has_sbi = true;
    }
    CHECK(ps_has_fp && ps_has_sw && ps_has_sbi);

    // 1D sweep test via param.space with axis1_key="none"
    auto ps1d = wb.invoke_tool("param.space",
                               {{"mosaic_gid", dag.find_cell(c_mon)->output_gids[0]},
                                {"axis0_key", "s0.intra.a"}, {"axis0_lo", 0.05}, {"axis0_hi", 0.25},
                                {"axis0_steps", 3}, {"axis1_key", "none"}});
    CHECK(ps1d.ok && ps1d.payload["parameter_space"]["axes"].size() == 1u);
    auto sw1d = wb.invoke_tool("explore.run_sweep",
                               {{"mosaic_gid", dag.find_cell(c_mon)->output_gids[0]},
                                {"conn_gid", dag.find_cell(c_slice)->output_gids[0]},
                                {"param_space", ps1d.payload["parameter_space"]},
                                {"length_ms", 40.0}});
    if (!sw1d.ok) std::cerr << "  1d sweep err: " << sw1d.error << "\n";
    CHECK(sw1d.ok && !sw1d.scenes.empty() && !sw1d.scenes[0].has_heatmap &&
          !sw1d.scenes[0].polylines.empty());
  }

  // 4. Reactivity through JSON spec artifacts: editing dyn.continue_1d cascades into param.space
  //    (auto-reruns fast) and marks slow explore.run_sweep / sbi.sample_bank STALE!
  {
    dag.find_cell_mut(c_sw)->last_elapsed_ms = 2500.0;
    dag.find_cell_mut(c_sbi)->last_elapsed_ms = 2500.0;
    dag.set_cell_param(c_dyn, "p_min", -8.5);
    CHECK(dag.find_cell(c_dyn)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_ps)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_sw)->state == tvb::workbench::CellState::Stale);
    CHECK(dag.find_cell(c_sbi)->state == tvb::workbench::CellState::Stale);
  }

  // 5. Persistence round-trip preserves ParameterSpace, FeaturePipeline, and DynamicsRange bindings
  {
    std::string serr;
    CHECK(dag.save_to_dao(&serr));
    tvb::workbench::SessionDAG restored;
    restored.bind(&wb, &dao, proj.id, nullptr);
    CHECK(restored.load_from_dao(dag.session_id(), &serr));
    const auto* r_ps = restored.find_cell(c_ps);
    const auto* r_sw = restored.find_cell(c_sw);
    CHECK(r_ps && r_ps->input_bindings.at("dyn_range") == "cell:" + c_dyn);
    CHECK(r_ps->payload.contains("parameter_space"));
    CHECK(r_sw && r_sw->input_bindings.at("param_space") == "cell:" + c_ps);
    CHECK(r_sw && r_sw->input_bindings.at("feature_pipeline") == "cell:" + c_fp);
    // Re-running stale sweep after reload resolves ParameterSpace & FeaturePipeline cleanly
    CHECK(restored.run_cell(c_sw, /*cascade_downstream=*/false, /*force_sync=*/true));
    CHECK(restored.find_cell(c_sw)->state == tvb::workbench::CellState::Clean);
  }

  // 6. Showcase granular workflow `workflow.corticothalamic_sweep` runs cleanly end-to-end
  {
    auto p_wf = dao.create_project("Corticothalamic_WF_Test");
    CHECK(p_wf.has_value());
    wb.bind_project(&dao, p_wf->id, &jm);

    auto wr = wb.run_workflow("workflow.corticothalamic_sweep",
                              {{"5", {{"axis0_steps", 2}, {"axis1_steps", 2}}},
                               {"7", {{"length_ms", 40.0}}}});
    if (!wr.ok) std::cerr << "  corticothalamic_sweep err: " << wr.error << "\n";
    CHECK(wr.ok);
    CHECK(wr.step_results.size() == 8u);
    CHECK(!wr.step_results.back().scenes.empty() && wr.step_results.back().scenes[0].has_heatmap);

    // Also test via SessionDAG::add_workflow
    tvb::workbench::SessionDAG wf_dag;
    wf_dag.bind(&wb, &dao, p_wf->id, nullptr);
    wf_dag.new_session("WF DAG");
    const auto ids = wf_dag.add_workflow("workflow.corticothalamic_sweep", "", /*auto_run=*/false);
    CHECK(ids.size() == 8u);
    wf_dag.set_cell_param(ids[5], "axis0_steps", 2);
    wf_dag.set_cell_param(ids[5], "axis1_steps", 2);
    wf_dag.set_cell_param(ids[7], "length_ms", 40.0);
    CHECK(wf_dag.run_all_blocking());
    CHECK(wf_dag.find_cell(ids[7])->state == tvb::workbench::CellState::Clean);
    CHECK(!wf_dag.find_cell(ids[7])->scenes.empty() && wf_dag.find_cell(ids[7])->scenes[0].has_heatmap);
  }
}

TVB_TEST(npz_import_tvb_catalog_and_node_selectors) {
  const fs::path tmp = fresh_temp_dir("npz_nodes");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  auto make_npy = [](const std::string& descr, const std::string& shape_str,
                     const void* data, size_t nbytes) -> std::vector<uint8_t> {
    std::string hdr = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    while ((10u + hdr.size() + 1u) % 64u != 0u) hdr.push_back(' ');
    hdr.push_back('\n');
    std::vector<uint8_t> out;
    out.insert(out.end(), {uint8_t(0x93), 'N', 'U', 'M', 'P', 'Y', 1, 0});
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    out.push_back(static_cast<uint8_t>(hl & 0xFFu));
    out.push_back(static_cast<uint8_t>((hl >> 8) & 0xFFu));
    out.insert(out.end(), hdr.begin(), hdr.end());
    const uint8_t* p = static_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + nbytes);
    return out;
  };

  // 1. Write a real 8-region Connectivity .npz (weights, tract_lengths, region_labels <U8, cortical, hemispheres)
  const fs::path conn_npz = tmp / "my_connectome.npz";
  {
    const int N = 8;
    std::vector<double> w(N * N, 0.0), tl(N * N, 12.0);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        if (i != j) w[i * N + j] = 0.1 * ((i + j) % 3 + 1);
      }
    }
    const std::vector<std::string> labels = {
        "lPFC1", "lA1", "lV1", "lTHAL", "rPFC1", "rA1", "rV1", "rTHAL"};
    std::vector<uint32_t> u4(N * 8, 0u);
    for (int i = 0; i < N; ++i) {
      for (size_t c = 0; c < labels[i].size() && c < 8u; ++c) {
        u4[i * 8 + c] = static_cast<uint32_t>(static_cast<unsigned char>(labels[i][c]));
      }
    }
    const std::vector<int32_t> cort = {1, 1, 1, 0, 1, 1, 1, 0};
    const std::vector<int32_t> hemi = {0, 0, 0, 0, 1, 1, 1, 1};
    const double speed_val = 6.5;

    auto npy_w = make_npy("<f8", "(8, 8)", w.data(), w.size() * sizeof(double));
    auto npy_tl = make_npy("<f8", "(8, 8)", tl.data(), tl.size() * sizeof(double));
    auto npy_lbl = make_npy("<U8", "(8,)", u4.data(), u4.size() * sizeof(uint32_t));
    auto npy_cort = make_npy("<i4", "(8,)", cort.data(), cort.size() * sizeof(int32_t));
    auto npy_hemi = make_npy("<i4", "(8,)", hemi.data(), hemi.size() * sizeof(int32_t));
    auto npy_sp = make_npy("<f8", "()", &speed_val, sizeof(double));

    mz_zip_archive zip{};
    CHECK(mz_zip_writer_init_file(&zip, conn_npz.string().c_str(), 0) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "weights.npy", npy_w.data(), npy_w.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "tract_lengths.npy", npy_tl.data(), npy_tl.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "region_labels.npy", npy_lbl.data(), npy_lbl.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "cortical.npy", npy_cort.data(), npy_cort.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "hemispheres.npy", npy_hemi.data(), npy_hemi.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "speed.npy", npy_sp.data(), npy_sp.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_finalize_archive(&zip) != 0);
    mz_zip_writer_end(&zip);
  }

  // 2. Write a TimeSeries .npz (data float32 [24 x 8], sample_period=2.0)
  const fs::path ts_npz = tmp / "my_bold.npz";
  {
    std::vector<float> sig(24 * 8, 0.25f);
    const double tr = 2.0;
    auto npy_d = make_npy("<f4", "(24, 8)", sig.data(), sig.size() * sizeof(float));
    auto npy_tr = make_npy("<f8", "()", &tr, sizeof(double));
    mz_zip_archive zip{};
    CHECK(mz_zip_writer_init_file(&zip, ts_npz.string().c_str(), 0) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "data.npy", npy_d.data(), npy_d.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_add_mem(&zip, "sample_period.npy", npy_tr.data(), npy_tr.size(), MZ_DEFAULT_COMPRESSION) != 0);
    CHECK(mz_zip_writer_finalize_archive(&zip) != 0);
    mz_zip_writer_end(&zip);
  }

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, nullptr);
  CHECK(wb.list_tools().size() >= 33u);
  CHECK(wb.find_tool("data.load_tvb_dataset") != nullptr);

  // Import Connectivity .npz via data.import_file tool -> emits Connectivity + heatmap scene!
  auto r_conn = wb.invoke_tool("data.import_file", {{"path", conn_npz.string()}});
  if (!r_conn.ok) std::cerr << "  npz conn err: " << r_conn.error << "\n";
  CHECK(r_conn.ok);
  CHECK(r_conn.created_gids.size() == 1u);
  CHECK(r_conn.created_types[0] == "Connectivity");
  CHECK(!r_conn.scenes.empty() && r_conn.scenes[0].has_heatmap);

  auto loaded_conn = dao.load_connectivity(r_conn.created_gids[0]);
  CHECK(loaded_conn.has_value());
  CHECK(loaded_conn->number_of_regions == 8);
  CHECK(loaded_conn->region_labels.size() == 8u && loaded_conn->region_labels[0] == "lPFC1");
  CHECK(loaded_conn->region_labels[7] == "rTHAL");
  CHECK(loaded_conn->cortical[3] == 0 && loaded_conn->cortical[7] == 0);
  CHECK(loaded_conn->hemispheres[0] == 0 && loaded_conn->hemispheres[4] == 1);
  CHECK(std::fabs(loaded_conn->speed - 6.5) < 1e-6);

  // Import TimeSeries .npz via data.import_file tool -> emits TimeSeries + preview scene!
  auto r_ts = wb.invoke_tool("data.import_file", {{"path", ts_npz.string()}});
  CHECK(r_ts.ok);
  CHECK(r_ts.created_gids.size() == 1u);
  CHECK(!r_ts.scenes.empty());

  // 3. Test rich `nodes` selectors in mosaic.add_subnetwork (subcortical -> unassigned, label:PFC, left/right, explicit slices)
  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, nullptr);
  dag.new_session("Node Selector Test");

  const std::string c_imp = dag.add_cell("data.import_file", {{"path", conn_npz.string()}}, "", true);
  CHECK(dag.find_cell(c_imp)->state == tvb::workbench::CellState::Clean);

  // Subnet 0: subcortical nodes -> {3, 7}
  const std::string c_sub = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "thalamus"}, {"model", "Generic2dOscillator"}, {"nodes", "subcortical"}},
      c_imp, true);
  CHECK(dag.find_cell(c_sub)->state == tvb::workbench::CellState::Clean);
  auto mos1 = dao.load_mosaic(dag.find_cell(c_sub)->output_gids[0]);
  CHECK(mos1.has_value() && mos1->subnets.size() == 1u);
  CHECK(mos1->subnets[0].node_indices == (std::vector<int32_t>{3, 7}));

  // Subnet 1: unassigned nodes -> {0, 1, 2, 4, 5, 6} (all cortical!)
  const std::string c_cort = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "cortex"}, {"model", "MontbrioPazoRoxin"}, {"nodes", "unassigned"}},
      c_sub, true);
  CHECK(dag.find_cell(c_cort)->state == tvb::workbench::CellState::Clean);
  auto mos2 = dao.load_mosaic(dag.find_cell(c_cort)->output_gids[0]);
  CHECK(mos2.has_value() && mos2->subnets.size() == 2u);
  CHECK(mos2->subnets[1].node_indices == (std::vector<int32_t>{0, 1, 2, 4, 5, 6}));

  // Subnet 2: label:PFC + explicit index -> {0, 4, 1} sorted -> {0, 1, 4}
  const std::string c_pfc = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "pfc"}, {"model", "SupHopf"}, {"nodes", "label:PFC,1"}},
      c_cort, true);
  CHECK(dag.find_cell(c_pfc)->state == tvb::workbench::CellState::Clean);
  auto mos3 = dao.load_mosaic(dag.find_cell(c_pfc)->output_gids[0]);
  CHECK(mos3.has_value() && mos3->subnets.size() == 3u);
  CHECK(mos3->subnets[2].node_indices == (std::vector<int32_t>{0, 1, 4}));

  // Subnet 3: left hemisphere -> {0, 1, 2, 3}
  const std::string c_lh = dag.add_cell(
      "mosaic.add_subnetwork",
      {{"name", "left_hemi"}, {"model", "Generic2dOscillator"}, {"nodes", "left"}},
      c_imp, true);
  CHECK(dag.find_cell(c_lh)->state == tvb::workbench::CellState::Clean);
  auto mos4 = dao.load_mosaic(dag.find_cell(c_lh)->output_gids[0]);
  CHECK(mos4.has_value() && mos4->subnets.back().node_indices == (std::vector<int32_t>{0, 1, 2, 3}));

  // 4. End-to-end bi-hemispheric Left + auto-Right + 2 un-named projections + sim.run_mosaic!
  {
    tvb::workbench::SessionDAG lr_dag;
    lr_dag.bind(&wb, &dao, proj.id, nullptr);
    lr_dag.new_session("Left-Right Coupled Mosaic");

    const std::string c1 = lr_dag.add_cell("data.import_file", {{"path", conn_npz.string()}}, "", true);
    const std::string c2 = lr_dag.add_cell("mosaic.add_subnetwork", {{"nodes", "left"}}, c1, true);
    CHECK(lr_dag.find_cell(c2)->state == tvb::workbench::CellState::Clean);
    CHECK(lr_dag.find_cell(c2)->payload["mosaic_summary"]["unassigned_nodes"].get<int64_t>() == 4);
    // With unassigned nodes remaining, suggest_next puts mosaic.add_subnetwork #1!
    const auto s_after_c2 = lr_dag.suggest_next(c2, "");
    CHECK(!s_after_c2.empty() && s_after_c2[0].id == "mosaic.add_subnetwork");

    // Adding a 2nd default mosaic.add_subnetwork automatically claims remaining 4 Right nodes!
    const std::string c3 = lr_dag.add_cell("mosaic.add_subnetwork", {}, c2, true);
    CHECK(lr_dag.find_cell(c3)->state == tvb::workbench::CellState::Clean);
    CHECK(lr_dag.find_cell(c3)->payload["mosaic_summary"]["n_subnets"].get<size_t>() == 2u);
    CHECK(lr_dag.find_cell(c3)->payload["mosaic_summary"]["unassigned_nodes"].get<int64_t>() == 0);
    // With 2 uncoupled subnets, suggest_next puts mosaic.add_projection #1!
    const auto s_after_c3 = lr_dag.suggest_next(c3, "");
    CHECK(!s_after_c3.empty() && s_after_c3[0].id == "mosaic.add_projection");

    // Adding TWO projections with default empty name keeps BOTH (0->1 and 1->0) instead of overwriting!
    const std::string c4 = lr_dag.add_cell(
        "mosaic.add_projection", {{"src_subnet", 0}, {"tgt_subnet", 1}, {"coupling_a", 0.08}}, c3, true);
    const std::string c5 = lr_dag.add_cell(
        "mosaic.add_projection", {{"src_subnet", 1}, {"tgt_subnet", 0}, {"coupling_a", 0.04}}, c4, true);
    CHECK(lr_dag.find_cell(c4)->state == tvb::workbench::CellState::Clean);
    CHECK(lr_dag.find_cell(c5)->state == tvb::workbench::CellState::Clean);
    CHECK(lr_dag.find_cell(c5)->payload["mosaic_summary"]["n_projections"].get<size_t>() == 2u);

    // Also test single-cell bidirectional projection
    const std::string c4b = lr_dag.add_cell(
        "mosaic.add_projection",
        {{"src_subnet", 0}, {"tgt_subnet", 1}, {"bidirectional", true}, {"coupling_a", 0.06}},
        c3, true);
    CHECK(lr_dag.find_cell(c4b)->state == tvb::workbench::CellState::Clean);
    CHECK(lr_dag.find_cell(c4b)->payload["mosaic_summary"]["n_projections"].get<size_t>() == 2u);

    // Run sim.run_mosaic -> simulates BOTH subnetworks & plots traces from BOTH s0: and s1:!
    const std::string c6 = lr_dag.add_cell("sim.run_mosaic", {{"length_ms", 40.0}}, c5, false);
    CHECK(lr_dag.run_cell(c6, false, /*force_sync=*/true));
    const auto* sim_c = lr_dag.find_cell(c6);
    CHECK(sim_c && sim_c->state == tvb::workbench::CellState::Clean);
    CHECK(sim_c->summary.find("2 subnet(s)") != std::string::npos);
    CHECK(sim_c->summary.find("2 proj(s)") != std::string::npos);
    CHECK(!sim_c->scenes.empty());
    bool saw_s0 = false, saw_s1 = false;
    for (const auto& pl : sim_c->scenes[0].polylines) {
      if (pl.label.rfind("s0:", 0) == 0) saw_s0 = true;
      if (pl.label.rfind("s1:", 0) == 0) saw_s1 = true;
    }
    CHECK(saw_s0 && saw_s1);
  }
}

TVB_TEST(named_dynamical_regimes_and_cross_session_reuse) {
  const fs::path tmp = fresh_temp_dir("named_regimes");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, nullptr);

  // Session 1: dedicated dynamical regime exploration & curation
  std::string mpr_gid, g2d_gid;
  {
    tvb::workbench::SessionDAG s1;
    s1.bind(&wb, &dao, proj.id, nullptr);
    s1.new_session("Regime Library");

    const std::string c_mpr = s1.add_cell(
        "model.configure",
        {{"label", "MPR_Bistable"}, {"model", "MontbrioPazoRoxin"},
         {"params", {{"eta", -4.6}, {"J", 15.0}}}, {"preview_ms", 80.0}},
        "", true);
    const auto* mpr_cell = s1.find_cell(c_mpr);
    CHECK(mpr_cell && mpr_cell->state == tvb::workbench::CellState::Clean);
    CHECK(!mpr_cell->scenes.empty());
    CHECK(!mpr_cell->output_gids.empty());
    mpr_gid = mpr_cell->output_gids[0];

    // Updating MPR_Bistable upserts in place (same GID, no duplicate clutter!)
    s1.set_cell_param(c_mpr, "params", nlohmann::json({{"eta", -4.8}, {"J", 15.0}}));
    CHECK(s1.find_cell(c_mpr)->output_gids[0] == mpr_gid);

    // Also save a named regime directly from dyn.phase_plane_2d
    const std::string c_g2d = s1.add_cell(
        "dyn.phase_plane_2d",
        {{"label", "G2D_Osc"}, {"model", "Generic2dOscillator"},
         {"params", {{"a", 0.2}, {"tau", 1.5}}}},
        "", true);
    const auto* g2d_cell = s1.find_cell(c_g2d);
    CHECK(g2d_cell && g2d_cell->state == tvb::workbench::CellState::Clean);
    CHECK(!g2d_cell->output_gids.empty());
    g2d_gid = g2d_cell->output_gids[0];
    CHECK(g2d_gid != mpr_gid);
    CHECK(s1.save_to_dao());
  }

  // Session 2: brand new session reuses Session 1's named regimes across two subnetworks!
  {
    tvb::workbench::SessionDAG s2;
    s2.bind(&wb, &dao, proj.id, nullptr);
    s2.new_session("Whole-Brain Mosaic Study");

    const std::string c_conn = s2.add_cell("conn.synthetic", {{"n_regions", 12}}, "", true);
    const std::string c_sub0 = s2.add_cell("mosaic.add_subnetwork", {{"nodes", "0:8"}}, c_conn, true);

    // Cross-session DAO regimes MUST appear in compatible_sources_for_port("dyn_range")!
    const auto srcs = s2.compatible_sources_for_port(c_sub0, "dyn_range");
    bool found_mpr = false, found_g2d = false;
    for (const auto& t : srcs) {
      if (t == "gid:" + mpr_gid) found_mpr = true;
      if (t == "gid:" + g2d_gid) found_g2d = true;
    }
    CHECK(found_mpr && found_g2d);

    // Bind MPR_Bistable from Session 1 -> subnetwork 0 inherits label, model, and eta=-4.8!
    s2.set_cell_binding(c_sub0, "dyn_range", "gid:" + mpr_gid);
    CHECK(s2.find_cell(c_sub0)->state == tvb::workbench::CellState::Clean);
    auto mos0 = dao.load_mosaic(s2.find_cell(c_sub0)->output_gids[0]);
    CHECK(mos0.has_value() && mos0->subnets.size() == 1u);
    CHECK(mos0->subnets[0].name == "MPR_Bistable");
    CHECK(mos0->subnets[0].model_name == "MontbrioPazoRoxin");
    CHECK(std::fabs(mos0->subnets[0].model_params.at("eta") - (-4.8)) < 1e-6);

    // Add subnetwork 1 (auto-claims free 8:12), bind G2D_Osc from Session 1!
    const std::string c_sub1 = s2.add_cell("mosaic.add_subnetwork", {}, c_sub0, true);
    s2.set_cell_binding(c_sub1, "dyn_range", "gid:" + g2d_gid);
    CHECK(s2.find_cell(c_sub1)->state == tvb::workbench::CellState::Clean);
    auto mos1 = dao.load_mosaic(s2.find_cell(c_sub1)->output_gids[0]);
    CHECK(mos1.has_value() && mos1->subnets.size() == 2u);
    CHECK(mos1->subnets[1].name == "G2D_Osc");
    CHECK(mos1->subnets[1].model_name == "Generic2dOscillator");
    CHECK(std::fabs(mos1->subnets[1].model_params.at("a") - 0.2) < 1e-6);

    // Couple bidirectionally and simulate!
    const std::string c_proj = s2.add_cell(
        "mosaic.add_projection", {{"src_subnet", 0}, {"tgt_subnet", 1}, {"bidirectional", true}},
        c_sub1, true);
    const std::string c_sim = s2.add_cell("sim.run_mosaic", {{"length_ms", 40.0}}, c_proj, false);
    CHECK(s2.run_cell(c_sim, false, /*force_sync=*/true));
    CHECK(s2.find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
    CHECK(s2.find_cell(c_sim)->summary.find("MPR_Bistable(8n)+G2D_Osc(4n)") != std::string::npos);

    // Verify origin-session provenance & session/branch rename!
    CHECK(!dao.origin_session_for_datatype(mpr_gid).empty());
    CHECK(dao.origin_session_for_datatype(mpr_gid) != s2.session_id());
    s2.set_title("Renamed Whole-Brain Study");
    CHECK(s2.title() == "Renamed Whole-Brain Study");
    CHECK(s2.rename_branch("main", "baseline"));
    CHECK(s2.branches()[0].name == "baseline");

    // Verify curated literature preset (SupHopf_Critical) + bidirectional dyn.phase_plane_2d <- [REGM]!
    const std::string c_preset = s2.add_cell("model.configure", {{"preset", "SupHopf_Critical"}}, "", true);
    const auto* pr_c = s2.find_cell(c_preset);
    CHECK(pr_c && pr_c->state == tvb::workbench::CellState::Clean);
    CHECK(pr_c->payload["model"] == "SupHopf");
    CHECK(pr_c->payload["label"] == "SupHopf_Critical");
    CHECK(!pr_c->output_gids.empty());
    const std::string c_pp = s2.add_cell("dyn.phase_plane_2d", {}, c_preset, true);
    CHECK(s2.find_cell(c_pp)->state == tvb::workbench::CellState::Clean);
    CHECK(s2.find_cell(c_pp)->payload["model"] == "SupHopf");
  }
}

TVB_TEST(core_review_importers_hardening) {
  const fs::path tmp = fresh_temp_dir("importers_hardening");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  auto make_npy_raw = [](const std::string& hdr_body, const void* data, size_t nbytes) -> std::vector<uint8_t> {
    std::string hdr = hdr_body;
    while ((10u + hdr.size() + 1u) % 64u != 0u) hdr.push_back(' ');
    hdr.push_back('\n');
    std::vector<uint8_t> out;
    out.insert(out.end(), {uint8_t(0x93), 'N', 'U', 'M', 'P', 'Y', 1, 0});
    const uint16_t hl = static_cast<uint16_t>(hdr.size());
    out.push_back(static_cast<uint8_t>(hl & 0xFFu));
    out.push_back(static_cast<uint8_t>((hl >> 8) & 0xFFu));
    out.insert(out.end(), hdr.begin(), hdr.end());
    const auto* p = static_cast<const uint8_t*>(data);
    if (p && nbytes > 0) out.insert(out.end(), p, p + nbytes);
    return out;
  };
  auto make_npy = [&](const std::string& descr, const std::string& shape_str,
                      const void* data, size_t nbytes, bool fortran = false) {
    return make_npy_raw(
        "{'descr': '" + descr + "', 'fortran_order': " + (fortran ? "True" : "False") +
            ", 'shape': " + shape_str + ", }",
        data, nbytes);
  };
  auto write_bytes = [](const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
  };
  auto write_npz = [](const fs::path& p,
                      const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries) {
    mz_zip_archive zip{};
    CHECK(mz_zip_writer_init_file(&zip, p.string().c_str(), 0) != 0);
    for (const auto& [name, buf] : entries) {
      CHECK(mz_zip_writer_add_mem(&zip, name.c_str(), buf.data(), buf.size(), MZ_DEFAULT_COMPRESSION) != 0);
    }
    CHECK(mz_zip_writer_finalize_archive(&zip) != 0);
    mz_zip_writer_end(&zip);
  };

  // 1. Malicious UCS-4 integer overflow (<U4611686018427387905) and negative width (<U-1)
  {
    const uint64_t dummy = 0;
    const fs::path p_ovf = tmp / "ucs4_overflow.npz";
    write_npz(p_ovf, {{"region_labels.npy", make_npy("<U4611686018427387905", "(1,)", &dummy, 8)}});
    CHECK(!tvb_gui::io::import_npz(dao, proj.id, p_ovf.string()).ok);

    const fs::path p_neg = tmp / "ucs4_neg.npz";
    write_npz(p_neg, {{"region_labels.npy", make_npy("<U-1", "(1,)", &dummy, 8)}});
    CHECK(!tvb_gui::io::import_npz(dao, proj.id, p_neg.string()).ok);
  }

  // 2. Malformed shapes: unclosed "(8" and non-numeric "(8, foo)"
  {
    std::vector<double> d(64, 1.0);
    const fs::path p_unclosed = tmp / "bad_shape1.npy";
    write_bytes(p_unclosed, make_npy_raw("{'descr': '<f8', 'fortran_order': False, 'shape': (8, }",
                                         d.data(), d.size() * sizeof(double)));
    CHECK(!tvb_gui::io::import_projection_npy(dao, proj.id, p_unclosed.string()).ok);

    const fs::path p_garbage = tmp / "bad_shape2.npy";
    write_bytes(p_garbage, make_npy_raw("{'descr': '<f8', 'fortran_order': False, 'shape': (8, foo), }",
                                        d.data(), d.size() * sizeof(double)));
    CHECK(!tvb_gui::io::import_projection_npy(dao, proj.id, p_garbage.string()).ok);
  }

  // 3. Big-endian >U8 with ASCII + 2/3/4-byte UTF-8 codepoints
  {
    const int N = 2;
    std::vector<double> w = {0.0, 0.5, 0.5, 0.0};
    auto to_be32 = [](uint32_t v) -> uint32_t {
      return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
             ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
    };
    std::vector<uint32_t> u4_be(N * 8, 0u);
    // Label 0: "A" + U+03B1 (alpha, 2-byte) + U+2014 (em-dash, 3-byte)
    u4_be[0] = to_be32('A');
    u4_be[1] = to_be32(0x03B1u);
    u4_be[2] = to_be32(0x2014u);
    // Label 1: "B" + U+1F9E0 (brain emoji, 4-byte)
    u4_be[8] = to_be32('B');
    u4_be[9] = to_be32(0x1F9E0u);

    const fs::path p_be = tmp / "be_ucs4.npz";
    write_npz(p_be, {
        {"weights.npy", make_npy("<f8", "(2, 2)", w.data(), w.size() * sizeof(double))},
        {"region_labels.npy", make_npy(">U8", "(2,)", u4_be.data(), u4_be.size() * sizeof(uint32_t))},
    });
    auto r = tvb_gui::io::import_npz(dao, proj.id, p_be.string());
    CHECK(r.ok && r.imported_gids.size() == 1u);
    if (r.ok) {
      auto c = dao.load_connectivity(r.imported_gids[0]);
      CHECK(c.has_value() && c->region_labels.size() == 2u);
      CHECK(c->region_labels[0] == std::string("A\xCE\xB1\xE2\x80\x94"));
      CHECK(c->region_labels[1] == std::string("B\xF0\x9F\xA7\xA0"));
    }
  }

  // 4. 3D Fortran-order array rejected instead of silently scrambled
  {
    std::vector<double> d(8, 1.0);
    const fs::path p_f3d = tmp / "fortran3d.npz";
    write_npz(p_f3d, {{"data.npy", make_npy("<f8", "(2, 2, 2)", d.data(), d.size() * sizeof(double), true)}});
    CHECK(!tvb_gui::io::import_npz(dao, proj.id, p_f3d.string()).ok);
  }

  // 5. NaN projection .npy and NaN TimeSeries .npz rejected
  {
    std::vector<double> bad_proj = {1.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0};
    const fs::path p_nan_proj = tmp / "nan_proj.npy";
    write_bytes(p_nan_proj, make_npy("<f8", "(2, 2)", bad_proj.data(), bad_proj.size() * sizeof(double)));
    CHECK(!tvb_gui::io::import_projection_npy(dao, proj.id, p_nan_proj.string()).ok);

    std::vector<float> bad_ts = {0.1f, std::numeric_limits<float>::quiet_NaN(), 0.3f, 0.4f};
    const fs::path p_nan_ts = tmp / "nan_ts.npz";
    write_npz(p_nan_ts, {{"data.npy", make_npy("<f4", "(2, 2)", bad_ts.data(), bad_ts.size() * sizeof(float))}});
    CHECK(!tvb_gui::io::import_npz(dao, proj.id, p_nan_ts.string()).ok);
  }

  // 6. Transposed centres (3, N) rejected in Connectivity NPZ
  {
    const int N = 4;
    std::vector<double> w(N * N, 0.25);
    std::vector<double> centres_transposed(3 * N, 1.0);
    const fs::path p_tr = tmp / "transposed_centres.npz";
    write_npz(p_tr, {
        {"weights.npy", make_npy("<f8", "(4, 4)", w.data(), w.size() * sizeof(double))},
        {"centres.npy", make_npy("<f8", "(3, 4)", centres_transposed.data(), centres_transposed.size() * sizeof(double))},
    });
    auto r = tvb_gui::io::import_npz(dao, proj.id, p_tr.string());
    CHECK(!r.ok);
  }
}

TVB_TEST(core_review_project_dao_fixes) {
  const fs::path tmp = fresh_temp_dir("dao_fixes");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto p1 = dao.ensure_default_project();
  auto p2 = dao.create_project("Project_Two");
  CHECK(p2.has_value());

  // 1. Path-traversal type_name rejected cleanly
  {
    std::string err;
    CHECK(!dao.store_json_artifact(p1.id, "../../evil", "T", "", "{}", nullptr, true, 0, {}, &err));
    CHECK(!dao.store_json_artifact(p1.id, "bad/type", "T", "", "{}", nullptr, true, 0, {}, &err));
    CHECK(!dao.store_json_artifact(p1.id, "bad\\type", "T", "", "{}", nullptr, true, 0, {}, &err));
  }

  // 2. store_json_artifact upsert preserves user_tag_5 (origin session), subject, state
  std::string reg_gid;
  {
    std::string err;
    CHECK(dao.store_json_artifact(p1.id, "DynamicalRegime", "SharedRegime", "[SupHopf]",
                                  R"({"label":"SharedRegime","model":"SupHopf"})",
                                  &reg_gid, true, 0, {}, &err));
    CHECK(!reg_gid.empty());
    CHECK(dao.tag_datatype_origin_session(reg_gid, "abcd1234"));
    CHECK(dao.origin_session_for_datatype(reg_gid) == "abcd1234");
    auto rec0 = dao.find_record(reg_gid);
    CHECK(rec0.has_value());
    std::array<std::string, 5> tags = {"tag1", "", "", "", rec0->user_tags[4]};
    CHECK(dao.update_datatype_metadata(reg_gid, "SharedRegime", "SubjA", "FINAL", tags, &err));

    // Upsert by title -> same GID, preserves origin session, subject, state, user_tag_1!
    std::string reg_gid2;
    CHECK(dao.store_json_artifact(p1.id, "DynamicalRegime", "SharedRegime", "[SupHopf]",
                                  R"({"label":"SharedRegime","model":"SupHopf","v":2})",
                                  &reg_gid2, true, 0, {}, &err));
    CHECK(reg_gid2 == reg_gid);
    auto rec1 = dao.find_record(reg_gid);
    CHECK(rec1.has_value());
    CHECK(rec1->subject == "SubjA");
    CHECK(rec1->state == "FINAL");
    CHECK(rec1->user_tags[0] == "tag1");
    CHECK(dao.origin_session_for_datatype(reg_gid) == "abcd1234");
  }

  // 3. Cross-project linked isolation: upsert in p2 MUST NOT overwrite p1's linked record
  {
    std::string err;
    CHECK(dao.link_datatype_to_project(reg_gid, p2->id, &err));
    std::string p2_gid;
    CHECK(dao.store_json_artifact(p2->id, "DynamicalRegime", "SharedRegime", "[SupHopf]",
                                  R"({"label":"SharedRegime","model":"MontbrioPazoRoxin"})",
                                  &p2_gid, true, 0, {}, &err));
    CHECK(!p2_gid.empty() && p2_gid != reg_gid);
    auto p1_txt = dao.load_json_artifact(reg_gid);
    CHECK(p1_txt.has_value() && p1_txt->find("SupHopf") != std::string::npos);
  }

  // 4. update_datatype_metadata: returns false on unknown GID, and syncs DynamicalRegime JSON label
  {
    std::string err;
    std::array<std::string, 5> empty_tags{};
    CHECK(!dao.update_datatype_metadata("00000000-0000-0000-0000-000000000000",
                                        "Nope", "S", "RAW_DATA", empty_tags, &err));

    auto rec = dao.find_record(reg_gid);
    CHECK(rec.has_value());
    CHECK(dao.update_datatype_metadata(reg_gid, "RenamedRegime", rec->subject, rec->state, rec->user_tags, &err));
    auto txt = dao.load_json_artifact(reg_gid);
    CHECK(txt.has_value());
    auto j = nlohmann::json::parse(*txt);
    CHECK(j["label"].get<std::string>() == "RenamedRegime");
  }

  // 5. list_datatypes LIKE wildcard escaping
  {
    const auto pct = dao.list_datatypes(p1.id, "%");
    CHECK(pct.empty());
    const auto und = dao.list_datatypes(p1.id, "Dynamical_egime");
    CHECK(und.empty());
  }

  // 6. delete_project deletes associated sessions
  {
    std::string err;
    CHECK(dao.save_session_json("sess_p2", p2->id, "P2 Session", "main", "{}", &err));
    CHECK(dao.list_sessions(p2->id).size() == 1u);
    CHECK(dao.delete_project(p2->id, &err));
    CHECK(dao.list_sessions(p2->id).empty());
    CHECK(!dao.load_session_json("sess_p2").has_value());
  }

  // 7. Relative storage_root_: load_json_artifact & delete_datatype
  {
    struct CwdGuard {
      fs::path prev;
      ~CwdGuard() {
        std::error_code ec;
        fs::current_path(prev, ec);
      }
    } guard{fs::current_path()};

    std::error_code ec;
    fs::current_path(tmp, ec);
    CHECK(!ec);
    tvb_gui::dao::ProjectDao rdao("rel_storage");
    CHECK(rdao.open());
    auto rp = rdao.ensure_default_project();
    std::string gid, err;
    CHECK(rdao.store_json_artifact(rp.id, "DynamicalRegime", "RelReg", "[SupHopf]",
                                   R"({"label":"RelReg","model":"SupHopf"})",
                                   &gid, true, 0, {}, &err));
    auto loaded = rdao.load_json_artifact(gid, &err);
    CHECK(loaded.has_value() && loaded->find("RelReg") != std::string::npos);
    auto rrec = rdao.find_record(gid);
    CHECK(rrec.has_value() && fs::exists(rrec->h5_path, ec));
    const std::string saved_file = rrec->h5_path;
    CHECK(rdao.delete_datatype(rp.id, gid, &err));
    CHECK(!fs::exists(saved_file, ec));
  }
}

TVB_TEST(core_review_session_dag_fixes) {
  const fs::path tmp = fresh_temp_dir("dag_fixes");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, nullptr);

  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, nullptr);
  dag.new_session("DAG Hardening");

  // 1. set_cell_params batch API applies multiple params atomically in one rerun
  const std::string c_conn = dag.add_cell("conn.synthetic", {{"n_regions", 6}}, "", true);
  CHECK(dag.find_cell(c_conn)->state == tvb::workbench::CellState::Clean);
  const std::string prev_gid = dag.find_cell(c_conn)->output_gids[0];
  dag.set_cell_params(c_conn, {{"n_regions", 10}, {"speed", 7.5}});
  {
    const auto* cc = dag.find_cell(c_conn);
    CHECK(cc && cc->state == tvb::workbench::CellState::Clean);
    CHECK(cc->output_gids[0] != prev_gid);
    CHECK(cc->payload["n_regions"].get<int>() == 10);
    CHECK_NEAR(cc->payload["speed"].get<double>(), 7.5, 1e-6);
  }

  // 2. Cycle rejection (self-bind and 2-node cycle) + unbind clears params
  const std::string c_sl = dag.add_cell("conn.slice", {{"start_idx", 0}, {"end_idx", 6}}, c_conn, true);
  CHECK(dag.find_cell(c_sl)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_sl)->input_bindings.at("conn_gid") == "cell:" + c_conn);

  // Self-binding rejected
  dag.set_cell_binding(c_sl, "conn_gid", "cell:" + c_sl);
  CHECK(dag.find_cell(c_sl)->input_bindings.at("conn_gid") == "cell:" + c_conn);

  // 2-node cycle rejected (c_conn -> c_sl; binding c_conn to c_sl must be rejected)
  dag.set_cell_binding(c_conn, "conn_gid", "cell:" + c_sl);
  CHECK(!dag.find_cell(c_conn)->input_bindings.count("conn_gid"));

  // Unbind clears both input_bindings AND params
  dag.set_cell_param(c_sl, "conn_gid", "cell:" + c_conn);
  CHECK(dag.find_cell(c_sl)->params.contains("conn_gid"));
  dag.set_cell_binding(c_sl, "conn_gid", "");
  CHECK(!dag.find_cell(c_sl)->input_bindings.count("conn_gid"));
  CHECK(!dag.find_cell(c_sl)->params.contains("conn_gid"));
  // Re-bind for branch tests
  dag.set_cell_binding(c_sl, "conn_gid", "cell:" + c_conn);
  CHECK(dag.find_cell(c_sl)->state == tvb::workbench::CellState::Clean);

  // 3. Cross-branch staleness & remove_cell re-anchoring forked branch
  const std::string b2 = dag.fork_branch(c_sl, "SideBranch");
  const std::string c_sub = dag.add_cell("mosaic.add_subnetwork", {{"nodes", "all"}}, c_sl, true);
  CHECK(dag.find_cell(c_sub)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_sub)->input_bindings.at("conn_gid") == "cell:" + c_sl);

  // Switch back to main and edit c_conn -> c_sub on SideBranch must become Stale!
  CHECK(dag.switch_branch("main"));
  dag.set_cell_param(c_conn, "speed", 8.0);
  CHECK(dag.find_cell(c_sub)->state == tvb::workbench::CellState::Stale);

  // Remove c_sl on main -> SideBranch re-anchored to c_conn, and c_sub's binding to c_sl cleared
  CHECK(dag.remove_cell(c_sl));
  CHECK(!dag.find_cell(c_sub)->input_bindings.count("conn_gid"));
  {
    const auto b2_cells = dag.branch_cells(b2);
    CHECK(b2_cells.size() == 2u);
    CHECK(b2_cells[0]->id == c_conn);
    CHECK(b2_cells[1]->id == c_sub);
  }

  // 4. Stale upstream blocks downstream auto-rerun
  {
    const std::string c_a = dag.add_cell("conn.synthetic", {{"n_regions", 6}}, "", true);
    const std::string c_b = dag.add_cell("conn.slice", {{"start_idx", 0}, {"end_idx", 4}}, c_a, true);
    CHECK(dag.find_cell(c_b)->state == tvb::workbench::CellState::Clean);
    dag.find_cell_mut(c_a)->state = tvb::workbench::CellState::Stale;
    dag.set_cell_param(c_b, "end_idx", 3);
    // c_b MUST remain Stale because its upstream c_a is Stale!
    CHECK(dag.find_cell(c_b)->state == tvb::workbench::CellState::Stale);
  }

  // 5. Deleted DynamicalRegime GID errors instead of silent fallback
  {
    const std::string c_reg = dag.add_cell("model.configure", {{"preset", "SupHopf_Critical"}}, "", true);
    CHECK(dag.find_cell(c_reg)->state == tvb::workbench::CellState::Clean);
    CHECK(dag.find_cell(c_reg)->output_gids.size() == 1u);
    CHECK(dag.find_cell(c_reg)->output_types.size() == 1u);
    CHECK(dag.find_cell(c_reg)->output_types[0] == "DynamicalRegime");
    const std::string reg_gid = dag.find_cell(c_reg)->output_gids[0];

    const std::string c_m = dag.add_cell("mosaic.add_subnetwork", {{"nodes", "all"}}, c_conn, true);
    dag.set_cell_binding(c_m, "dyn_range", "gid:" + reg_gid);
    CHECK(dag.find_cell(c_m)->state == tvb::workbench::CellState::Clean);

    // Delete the DynamicalRegime from DAO and re-run c_m -> MUST error!
    CHECK(dao.delete_datatype(proj.id, reg_gid));
    CHECK(!dag.run_cell(c_m, false, true));
    CHECK(dag.find_cell(c_m)->state == tvb::workbench::CellState::Error);
    CHECK(dag.find_cell(c_m)->error.find("not found") != std::string::npos);
  }
}

TVB_TEST(core_review_tools_and_datatypes_fixes) {
  const fs::path tmp = fresh_temp_dir("tools_fixes");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, nullptr);

  // 1. Every spec_data_load_tvb_dataset choice resolves in builtin_tvb_data_catalog (or starter_pack)
  {
    const auto* spec = wb.find_tool("data.load_tvb_dataset");
    CHECK(spec != nullptr && !spec->params.empty());
    const auto& cat = tvb_gui::io::builtin_tvb_data_catalog();
    bool saw_surf16k = false;
    for (const auto& choice : spec->params[0].enum_choices) {
      CHECK(choice != "cortex_16384");
      if (choice == "surf_16k") saw_surf16k = true;
      if (choice == "starter_pack") continue;
      bool found = false;
      for (const auto& item : cat) {
        if (item.id == choice) {
          found = true;
          break;
        }
      }
      CHECK(found);
    }
    CHECK(saw_surf16k);
  }

  // 2. SupHopf_Critical preset preserves dt=0.5, nsig=0.005 -> dyn.continue_1d & dyn.continue_codim2
  //    succeed via dyn_range -> mosaic.add_subnetwork inherits dt & nsig
  {
    tvb::workbench::SessionDAG dag;
    dag.bind(&wb, &dao, proj.id, nullptr);
    dag.new_session("SupHopf Inheritance");

    const std::string c_reg = dag.add_cell("model.configure", {{"preset", "SupHopf_Critical"}}, "", true);
    const auto* rc = dag.find_cell(c_reg);
    CHECK(rc && rc->state == tvb::workbench::CellState::Clean);
    CHECK(rc->payload["model"] == "SupHopf");
    CHECK_NEAR(rc->payload["dynamics_range"]["dt"].get<double>(), 0.5, 1e-9);
    CHECK_NEAR(rc->payload["dynamics_range"]["noise_nsig"].get<double>(), 0.005, 1e-9);
    CHECK(rc->output_gids.size() == 1u && rc->output_types.size() == 1u &&
          rc->output_types[0] == "DynamicalRegime");

    const std::string c_c1 = dag.add_cell("dyn.continue_1d", {{"continue_lc", false}}, c_reg, true);
    const auto* c1 = dag.find_cell(c_c1);
    if (c1 && !c1->error.empty()) std::cerr << "  SupHopf c1 err: " << c1->error << "\n";
    CHECK(c1 && c1->state == tvb::workbench::CellState::Clean);
    CHECK(c1->payload["model"] == "SupHopf");
    CHECK(c1->payload["param_name"] == "a");
    CHECK(c1->payload["n_hb"].get<int>() >= 1);

    const std::string c_c2 = dag.add_cell("dyn.continue_codim2", {}, c_reg, true);
    const auto* c2 = dag.find_cell(c_c2);
    if (c2 && !c2->error.empty()) std::cerr << "  SupHopf c2 err: " << c2->error << "\n";
    CHECK(c2 && c2->state == tvb::workbench::CellState::Clean);
    CHECK(c2->payload["model"] == "SupHopf");
    CHECK(c2->payload["param1"] == "a");
    CHECK(c2->payload["param2"] == "omega");

    const std::string c_conn = dag.add_cell("conn.synthetic", {{"n_regions", 6}}, c_reg, true);
    const std::string c_sub = dag.add_cell("mosaic.add_subnetwork", {{"nodes", "all"}}, c_conn, true);
    const auto* sc = dag.find_cell(c_sub);
    CHECK(sc && sc->state == tvb::workbench::CellState::Clean);
    auto mos = dao.load_mosaic(sc->output_gids[0]);
    CHECK(mos.has_value() && mos->subnets.size() == 1u);
    CHECK(mos->subnets[0].model_name == "SupHopf");
    CHECK_NEAR(mos->subnets[0].dt, 0.5, 1e-9);
    CHECK_NEAR(mos->subnets[0].noise_nsig, 0.005, 1e-9);
  }

  // 3. ReducedSetFitzHughNagumo 1-node model.configure preview succeeds (derived_data + n_modes)
  {
    auto r = wb.invoke_tool("model.configure",
                            {{"model", "ReducedSetFitzHughNagumo"},
                             {"label", "RSFHN_Preview"},
                             {"dt", 0.2},
                             {"preview_ms", 60.0}});
    CHECK(r.ok);
    CHECK(!r.scenes.empty() && !r.scenes[0].polylines.empty());
    CHECK(r.created_gids.size() == 1u && r.created_types.size() == 1u &&
          r.created_types[0] == "DynamicalRegime");
  }

  // 4. parse_node_selector_expr malformed inputs rejected cleanly; inclusive "0-3" works
  {
    auto c = wb.invoke_tool("conn.synthetic", {{"n_regions", 8}});
    CHECK(c.ok);
    const std::string cgid = c.payload["conn_gid"].get<std::string>();

    for (const char* bad : {"-", "foo:bar", "0:10:2", "999999999999"}) {
      auto r = wb.invoke_tool("mosaic.add_subnetwork",
                              {{"conn_gid", cgid}, {"nodes", bad}});
      CHECK(!r.ok && !r.error.empty());
    }
    auto r_inc = wb.invoke_tool("mosaic.add_subnetwork",
                                {{"conn_gid", cgid}, {"nodes", "0-3"}});
    CHECK(r_inc.ok);
    auto m_inc = dao.load_mosaic(r_inc.payload["mosaic_gid"].get<std::string>());
    CHECK(m_inc.has_value() && m_inc->subnets[0].node_indices == (std::vector<int32_t>{0, 1, 2, 3}));

    // Unknown stimulus kind rejected
    auto r_bad_stim = wb.invoke_tool("mosaic.add_stimulus",
                                     {{"mosaic_gid", r_inc.payload["mosaic_gid"]},
                                      {"kind", "InvalidWaveform"}});
    CHECK(!r_bad_stim.ok);
  }

  // 5. param.space rejects duplicate axes and swaps inverted explicit bounds
  {
    auto c = wb.invoke_tool("conn.synthetic", {{"n_regions", 6}});
    auto m = wb.invoke_tool("mosaic.add_subnetwork",
                            {{"conn_gid", c.payload["conn_gid"]}, {"nodes", "all"}});
    CHECK(m.ok);
    const std::string mgid = m.payload["mosaic_gid"].get<std::string>();

    auto dup = wb.invoke_tool("param.space",
                              {{"mosaic_gid", mgid},
                               {"axis0_key", "s0.intra.a"},
                               {"axis1_key", "s0.intra.a"}});
    CHECK(!dup.ok);

    auto inv = wb.invoke_tool("param.space",
                              {{"mosaic_gid", mgid},
                               {"axis0_key", "s0.intra.a"},
                               {"axis0_lo", 0.8},
                               {"axis0_hi", 0.2},
                               {"axis1_key", "none"}});
    CHECK(inv.ok);
    CHECK_NEAR(inv.payload["parameter_space"]["axes"][0]["lo"].get<double>(), 0.2, 1e-9);
    CHECK_NEAR(inv.payload["parameter_space"]["axes"][0]["hi"].get<double>(), 0.8, 1e-9);
  }

  // 6. JansenRit src_cvar = -1 auto-couples from y1 (index 1), not y0 (index 0)
  {
    auto c = wb.invoke_tool("conn.synthetic", {{"n_regions", 6}});
    const std::string cgid = c.payload["conn_gid"].get<std::string>();
    auto m0 = wb.invoke_tool("mosaic.add_subnetwork",
                             {{"conn_gid", cgid}, {"name", "jr"}, {"model", "JansenRit"}, {"nodes", "0:3"}});
    auto m1 = wb.invoke_tool("mosaic.add_subnetwork",
                             {{"mosaic_gid", m0.payload["mosaic_gid"]},
                              {"name", "g2d"},
                              {"model", "Generic2dOscillator"},
                              {"nodes", "3:6"}});
    auto mp = wb.invoke_tool("mosaic.add_projection",
                             {{"mosaic_gid", m1.payload["mosaic_gid"]},
                              {"src_subnet", 0},
                              {"tgt_subnet", 1},
                              {"coupling_a", 0.1}});
    CHECK(mp.ok);
    auto mos = dao.load_mosaic(mp.payload["mosaic_gid"].get<std::string>());
    auto conn = dao.load_connectivity(cgid);
    CHECK(mos.has_value() && conn.has_value());
    CHECK(mos->inter_projections.size() == 1u);
    CHECK(mos->inter_projections[0].src_cvar == -1);
    std::string lerr;
    auto lowered = mos->lower_to_ir(*conn, nullptr, nullptr, nullptr, nullptr, &lerr);
    CHECK(lowered.has_value());
    if (lowered) {
      // Projections: 0 = intra(jr), 1 = intra(g2d), 2 = inter(jr -> g2d)
      CHECK(lowered->net.projections.size() == 3u);
      CHECK(!lowered->net.projections[2].channels.empty());
      CHECK(lowered->net.projections[2].channels[0].src_cvars == (std::vector<int>{1}));
    }
  }
}

TVB_TEST(manual_workflows_and_fuzzy_composer) {
  const fs::path tmp = fresh_temp_dir("manual_wf_fuzzy");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;

  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, &jm);
  dag.new_session("Manual Workflow Verification");

  auto contains_in_top = [](const std::vector<tvb::workbench::SuggestedItem>& items,
                            const std::string& id, size_t max_k) -> bool {
    for (size_t i = 0; i < items.size() && i < max_k; ++i) {
      if (items[i].id == id && items[i].match_score > 0) return true;
    }
    return false;
  };

  // 1. Multi-token, order-independent, trailing-space, and domain-synonym fuzzy search
  CHECK(contains_in_top(dag.suggest_next("", "sbi 2"), "sbi.train_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "stage2"), "sbi.train_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "stage 2 "), "sbi.train_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "posterior "), "sbi.train_posterior", 5));
  CHECK(contains_in_top(dag.suggest_next("", "sbi nsf"), "sbi.train_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "cde train"), "sbi.train_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "sbi 3"), "sbi.calibrate_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "stage 3"), "sbi.calibrate_posterior", 3));
  CHECK(contains_in_top(dag.suggest_next("", "sbi 4"), "sbi.infer_observation", 3));
  CHECK(contains_in_top(dag.suggest_next("", "stage 4"), "sbi.infer_observation", 3));
  CHECK(contains_in_top(dag.suggest_next("", "bold monitor"), "mosaic.add_monitor", 3));
  CHECK(contains_in_top(dag.suggest_next("", "warmstart fit"), "fit.score_sweep", 3));
  CHECK(contains_in_top(dag.suggest_next("", "fcd analyze"), "analyze.run", 3));

  // 2. Core UI consolidation helpers: default_tool_for_datatype + connectivity_regions_for_cell
  {
    auto d_reg = tvb::workbench::SessionDAG::default_tool_for_datatype("DynamicalRegime");
    CHECK(d_reg.has_value() && d_reg->tool_id == "dyn.phase_plane_2d" &&
          d_reg->port_name == "dyn_range");
    auto d_bank = tvb::workbench::SessionDAG::default_tool_for_datatype("SimulationBank");
    CHECK(d_bank.has_value() && d_bank->tool_id == "sbi.train_posterior" &&
          d_bank->port_name == "bank_gid");
    auto d_post = tvb::workbench::SessionDAG::default_tool_for_datatype("AmortizedPosterior");
    CHECK(d_post.has_value() && d_post->tool_id == "sbi.infer_observation" &&
          d_post->port_name == "posterior_gid");
    auto d_conn = tvb::workbench::SessionDAG::default_tool_for_datatype("Connectivity");
    CHECK(d_conn.has_value() && d_conn->tool_id == "mosaic.add_subnetwork" &&
          d_conn->port_name == "conn_gid");
    CHECK(!tvb::workbench::SessionDAG::default_tool_for_datatype("PosteriorCalibrationReport").has_value());
  }

  auto pump_dag = [&]() {
    for (int iter = 0; iter < 12; ++iter) {
      jm.wait();
      const bool had_more = (dag.running_or_queued_count() > 0u);
      dag.poll_async_completions();
      if (!had_more && dag.running_or_queued_count() == 0u) break;
    }
    jm.wait();
    dag.poll_async_completions();
  };

  // Build 6-region Connectivity ("R0".."R5") and verify L/R hemisphere split & sibling ownership
  {
    auto custom_conn = tvb_gui::ConnectivityData::make_synthetic_test(6, 0.25);
    custom_conn.region_labels = {"R0", "R1", "R2", "R3", "R4", "R5"};
    const int64_t op = dao.register_operation(proj.id, "SyntheticR0", "4-FINISHED");
    std::string cerr;
    CHECK(dao.store_connectivity(proj.id, custom_conn, op, {}, &cerr));

    const std::string c_sub_a = dag.add_cell(
        "mosaic.add_subnetwork",
        {{"conn_gid", "gid:" + custom_conn.gid.str()},
         {"nodes", "0:3"},
         {"name", "left_half"},
         {"length_ms", 40.0}},
        "", true);
    const std::string c_sub_b = dag.add_cell(
        "mosaic.add_subnetwork",
        {{"conn_gid", "gid:" + custom_conn.gid.str()},
         {"nodes", "3:6"},
         {"name", "right_half"},
         {"length_ms", 40.0}},
        c_sub_a, false);
    CHECK(!c_sub_a.empty() && !c_sub_b.empty());
    const auto reg_json = dag.connectivity_regions_for_cell(c_sub_b);
    CHECK(reg_json.is_array() && reg_json.size() == 6u);
    if (reg_json.size() == 6u) {
      CHECK(reg_json[0]["label"] == "R0");
      CHECK(reg_json[0]["hemi"] == "L");
      CHECK(reg_json[2]["hemi"] == "L");
      CHECK(reg_json[3]["hemi"] == "R");
      CHECK(reg_json[5]["hemi"] == "R");
      CHECK(reg_json[0]["owner"] == "s0:left_half");
      CHECK(reg_json[0]["selected"] == false);
      CHECK(reg_json[3]["selected"] == true);
    }
  }

  // Fresh session so the intentionally Pending c_sub_b above is not auto-wired downstream
  dag.new_session("Manual SBI & Fit Workflows");

  // 3. Manual 4-stage SBI pipeline including queued in-flight Stage 1 -> Stage 2 chaining + simulated obs_ts_gid
  const std::string c_conn = dag.add_cell("conn.synthetic", {{"n_regions", 4}}, "", true);
  const std::string c_mos = dag.add_cell(
      "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 40.0}}, c_conn, true);
  const std::string c_ps = dag.add_cell(
      "param.space", {{"axis0_key", "s0.intra.a"}, {"axis1_key", "none"}}, c_mos, true);
  CHECK(dag.find_cell(c_ps) && dag.find_cell(c_ps)->state == tvb::workbench::CellState::Clean);

  const std::string c_bank = dag.add_cell(
      "sbi.sample_bank", {{"n_sims", 16}, {"burn_in_ms", 5.0}}, c_ps, false);
  CHECK(!c_bank.empty());
  // Start Stage 1 async, add Stage 2 while Stage 1 is in flight and press Run on Stage 2 -> auto_run_when_ready
  CHECK(dag.run_cell(c_bank, false, false));
  const std::string c_train = dag.add_cell(
      "sbi.train_posterior", {{"estimator", "MDN"}, {"n_epochs", 5}}, c_bank, false);
  CHECK(!c_train.empty());
  CHECK(dag.find_cell(c_train)->input_bindings.count("bank_gid") > 0u &&
        dag.find_cell(c_train)->input_bindings.at("bank_gid") == "cell:" + c_bank);
  CHECK(dag.run_cell(c_train, false, false));
  CHECK(dag.find_cell(c_train)->auto_run_when_ready ||
        dag.find_cell(c_train)->state == tvb::workbench::CellState::Queued ||
        dag.find_cell(c_train)->state == tvb::workbench::CellState::Running ||
        dag.find_cell(c_train)->state == tvb::workbench::CellState::Clean);
  pump_dag();
  CHECK(dag.find_cell(c_bank)->state == tvb::workbench::CellState::Clean);
  CHECK(dag.find_cell(c_train)->state == tvb::workbench::CellState::Clean);

  // Post-bank suggestions must prioritize Stage 2 over Stage 3/4
  const auto post_bank_sugg = dag.suggest_next(c_bank, "");
  CHECK(!post_bank_sugg.empty() && post_bank_sugg[0].id == "sbi.train_posterior");

  // Stage 3: calibrate
  const std::string c_cal = dag.add_cell(
      "sbi.calibrate_posterior", {{"n_cal", 8}}, c_train, false);
  CHECK(dag.run_cell(c_cal, false, false));
  pump_dag();
  CHECK(dag.find_cell(c_cal)->state == tvb::workbench::CellState::Clean);
  const auto post_cal_sugg = dag.suggest_next(c_cal, "");
  CHECK(!post_cal_sugg.empty() && post_cal_sugg[0].id == "sbi.infer_observation");

  // Stage 4a: infer on held-out SimulationBank row
  const std::string c_inf_row = dag.add_cell(
      "sbi.infer_observation", {{"obs_row", 1}, {"n_samples", 64}}, c_cal, false);
  CHECK(dag.run_cell(c_inf_row, false, false));
  pump_dag();
  CHECK(dag.find_cell(c_inf_row)->state == tvb::workbench::CellState::Clean);
  CHECK(!dag.find_cell(c_inf_row)->scenes.empty());

  // Stage 4b: run sim.run_mosaic and infer directly from simulated TimeSeries via auto-wired obs_ts_gid
  const std::string c_sim = dag.add_cell("sim.run_mosaic", {{"length_ms", 40.0}}, c_mos, false);
  CHECK(dag.run_cell(c_sim, false, false));
  pump_dag();
  CHECK(dag.find_cell(c_sim)->state == tvb::workbench::CellState::Clean);
  const std::string c_inf_ts = dag.add_cell(
      "sbi.infer_observation", {{"n_samples", 64}}, c_sim, false);
  CHECK(dag.find_cell(c_inf_ts)->input_bindings.count("obs_ts_gid") > 0u &&
        dag.find_cell(c_inf_ts)->input_bindings.at("obs_ts_gid") == "cell:" + c_sim);
  CHECK(dag.run_cell(c_inf_ts, false, false));
  pump_dag();
  CHECK(dag.find_cell(c_inf_ts)->state == tvb::workbench::CellState::Clean);

  // 4. Manual fit.score_sweep -> fit.run_adjoint warm-start + non-'I' model auto-param
  {
    const std::string c_sw = dag.add_cell(
        "fit.score_sweep", {{"n_grid", 4}, {"param_path", "coupling_scale"}}, c_sim, false);
    CHECK(dag.run_cell(c_sw, false, false));
    pump_dag();
    const auto* sw_cell = dag.find_cell(c_sw);
    CHECK(sw_cell != nullptr && sw_cell->state == tvb::workbench::CellState::Clean);
    if (sw_cell) {
      CHECK(std::find(sw_cell->output_types.begin(), sw_cell->output_types.end(), "FitWarmStart") !=
            sw_cell->output_types.end());
      CHECK(sw_cell->payload.contains("fit_warm_start"));
    }
    const std::string c_fit = dag.add_cell(
        "fit.run_adjoint", {{"n_iters", 5}, {"save_fitted_mosaic", false}}, c_sw, false);
    CHECK(dag.find_cell(c_fit)->input_bindings.count("warm_start") > 0u &&
          dag.find_cell(c_fit)->input_bindings.at("warm_start") == "cell:" + c_sw);
    CHECK(dag.run_cell(c_fit, false, false));
    pump_dag();
    CHECK(dag.find_cell(c_fit)->state == tvb::workbench::CellState::Clean);

    auto r_hopf = wb.invoke_tool("fit.score_sweep",
                                 {{"model", "SupHopf"}, {"n_grid", 4}});
    CHECK(r_hopf.ok);
  }

  // 5. Multimodal BalloonWindkessel BOLD + EEG monitors produce a 2D scene per output monitor
  {
    const std::string c_eeg = dag.add_cell(
        "mosaic.add_monitor", {{"kind", "EEG"}, {"period", 5.0}}, c_mos, true);
    const std::string c_bold = dag.add_cell(
        "mosaic.add_monitor", {{"kind", "BalloonWindkessel"}, {"period", 5.0}}, c_eeg, true);
    const std::string c_multi_sim = dag.add_cell(
        "sim.run_mosaic", {{"length_ms", 40.0}}, c_bold, false);
    CHECK(dag.run_cell(c_multi_sim, false, false));
    pump_dag();
    const auto* ms = dag.find_cell(c_multi_sim);
    CHECK(ms != nullptr && ms->state == tvb::workbench::CellState::Clean);
    if (ms) {
      CHECK(ms->output_gids.size() >= 2u);
      CHECK(ms->scenes.size() >= 2u);
    }
  }

  // 6. Counterfactual lesion branch -> compare.diff & Cohort pipeline -> sbi.batch_cohort_infer
  {
    const std::string c_fc_base = dag.add_cell("analyze.run", {{"kind", "fc"}}, c_sim, true);
    const auto* fc_base_cell = dag.find_cell(c_fc_base);
    CHECK(fc_base_cell != nullptr && fc_base_cell->state == tvb::workbench::CellState::Clean);
    const std::string fc_base_gid =
        (fc_base_cell && !fc_base_cell->output_gids.empty()) ? fc_base_cell->output_gids[0] : std::string();

    const std::string br_lesion = dag.fork_branch(c_conn, "LesionBranch");
    CHECK(!br_lesion.empty());
    const std::string c_les = dag.add_cell(
        "data.lesion_connectivity", {{"lesion_node", 0}}, c_conn, true);
    const std::string c_lmos = dag.add_cell(
        "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 40.0}}, c_les, true);
    const std::string c_lsim = dag.add_cell("sim.run_mosaic", {{"length_ms", 40.0}}, c_lmos, false);
    CHECK(dag.run_cell(c_lsim, false, false));
    pump_dag();
    const std::string c_fc_les = dag.add_cell("analyze.run", {{"kind", "fc"}}, c_lsim, true);
    const auto* fc_les_cell = dag.find_cell(c_fc_les);
    CHECK(fc_les_cell != nullptr && fc_les_cell->state == tvb::workbench::CellState::Clean);
    const std::string fc_les_gid =
        (fc_les_cell && !fc_les_cell->output_gids.empty()) ? fc_les_cell->output_gids[0] : std::string();
    if (!fc_base_gid.empty() && !fc_les_gid.empty()) {
      const std::string c_diff = dag.add_cell(
          "compare.diff",
          {{"analysis_a_gid", "gid:" + fc_base_gid},
           {"analysis_b_gid", "gid:" + fc_les_gid}},
          c_fc_les, true);
      CHECK(dag.find_cell(c_diff)->state == tvb::workbench::CellState::Clean);
    }

    const std::string c_coh = dag.add_cell(
        "data.generate_cohort", {{"n_subjects", 2}, {"length_ms", 30.0}}, "", false);
    CHECK(dag.run_cell(c_coh, false, false));
    pump_dag();
    const std::string c_bcoh = dag.add_cell("analyze.batch_cohort", {{"kind", "fc"}}, c_coh, false);
    CHECK(dag.run_cell(c_bcoh, false, false));
    pump_dag();
    const auto* train_cell = dag.find_cell(c_train);
    const std::string train_post_gid =
        (train_cell && !train_cell->output_gids.empty()) ? train_cell->output_gids[0] : std::string();
    CHECK(!train_post_gid.empty());
    if (!train_post_gid.empty()) {
      const std::string c_scoh = dag.add_cell(
          "sbi.batch_cohort_infer",
          {{"posterior_gid", "gid:" + train_post_gid}, {"n_samples", 50}},
          c_bcoh, false);
      CHECK(dag.run_cell(c_scoh, false, false));
      pump_dag();
      CHECK(dag.find_cell(c_bcoh)->state == tvb::workbench::CellState::Clean);
      CHECK(dag.find_cell(c_scoh)->state == tvb::workbench::CellState::Clean);
    }
  }
}

TVB_TEST(code_review_workflow_regressions) {
  const fs::path tmp = fresh_temp_dir("review_wf_reg");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, &jm);
  dag.new_session("Review Regression Suite");

  auto pump_dag = [&]() {
    for (int iter = 0; iter < 12; ++iter) {
      jm.wait();
      const bool had_more = (dag.running_or_queued_count() > 0u);
      dag.poll_async_completions();
      if (!had_more && dag.running_or_queued_count() == 0u) break;
    }
    jm.wait();
    dag.poll_async_completions();
  };

  // 1. FitWarmStart model inheritance (MontbrioPazoRoxin) + Stale FitWarmStart output recognition
  {
    const std::string c_sw = dag.add_cell(
        "fit.score_sweep", {{"model", "MontbrioPazoRoxin"}, {"n_grid", 4}}, "", false);
    CHECK(dag.run_cell(c_sw, false, false));
    pump_dag();
    const auto* sw_cell = dag.find_cell(c_sw);
    CHECK(sw_cell != nullptr && sw_cell->state == tvb::workbench::CellState::Clean);
    CHECK(sw_cell && sw_cell->payload.contains("fit_warm_start"));
    CHECK(sw_cell && sw_cell->payload["fit_warm_start"].value("model", std::string()) == "MontbrioPazoRoxin");

    const std::string c_fit = dag.add_cell(
        "fit.run_adjoint", {{"n_iters", 5}, {"save_fitted_mosaic", false}}, c_sw, false);
    CHECK(dag.find_cell(c_fit)->input_bindings.count("warm_start") > 0u);
    CHECK(dag.run_cell(c_fit, false, false));
    pump_dag();
    const auto* fit_cell = dag.find_cell(c_fit);
    if (fit_cell && !fit_cell->error.empty()) {
      std::cerr << "  MPR FitWarmStart err: " << fit_cell->error << "\n";
    }
    CHECK(fit_cell != nullptr && fit_cell->state == tvb::workbench::CellState::Clean);

    // Marking c_sw Stale must still keep FitWarmStart recognized as available output for compatibility/run
    dag.find_cell_mut(c_sw)->state = tvb::workbench::CellState::Stale;
    const auto compat = dag.compatible_sources_for_port(c_fit, "warm_start");
    CHECK(std::find(compat.begin(), compat.end(), "cell:" + c_sw) != compat.end());
  }

  // 2. fit.run_adjoint(param_path="cv", save_fitted_mosaic=true) persists conduction_speed
  {
    const std::string c_c = dag.add_cell("conn.synthetic", {{"n_regions", 4}, {"speed", 4.0}}, "", true);
    const std::string c_m = dag.add_cell(
        "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 20.0}}, c_c, true);
    const std::string c_m2 = dag.add_cell(
        "mosaic.add_monitor", {{"kind", "TemporalAverage"}, {"period", 2.0}}, c_m, true);
    const std::string c_fit_cv = dag.add_cell(
        "fit.run_adjoint",
        {{"param_path", "cv"}, {"n_iters", 5}, {"save_fitted_mosaic", true}},
        c_m2, false);
    CHECK(dag.run_cell(c_fit_cv, false, false));
    pump_dag();
    const auto* fc = dag.find_cell(c_fit_cv);
    if (fc && !fc->error.empty()) std::cerr << "  fit cv err: " << fc->error << "\n";
    CHECK(fc != nullptr && fc->state == tvb::workbench::CellState::Clean);
    if (fc && !fc->output_gids.empty()) {
      auto saved = dao.load_mosaic(fc->output_gids[0]);
      CHECK(saved.has_value());
      if (saved && fc->payload.contains("best_thetas") && !fc->payload["best_thetas"].empty()) {
        const double best_cv = fc->payload["best_thetas"][0].get<double>();
        CHECK_NEAR(saved->conduction_speed, best_cv, 1e-4);
      }
    }
  }

  // 3. connectivity_regions_for_cell ignores ConnectivityMeasure + supports Pending keyword selectors
  {
    dag.new_session("Conn Fallback & Pending Keywords");
    const std::string c_c6 = dag.add_cell("conn.synthetic", {{"n_regions", 6}}, "", true);
    const std::string c_m6 = dag.add_cell(
        "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 30.0}}, c_c6, true);
    const std::string c_s6 = dag.add_cell("sim.run_mosaic", {{"length_ms", 30.0}}, c_m6, false);
    CHECK(dag.run_cell(c_s6, false, false));
    pump_dag();
    const std::string c_a6 = dag.add_cell("analyze.run", {{"kind", "fc"}}, c_s6, true);
    CHECK(dag.find_cell(c_a6)->state == tvb::workbench::CellState::Clean);

    // After 1 MatrixAnalysis, analyze.run ranks ahead of compare.diff
    const auto after_one_mat = dag.suggest_next(c_a6, "");
    int idx_analyze = -1, idx_diff = -1;
    for (int i = 0; i < static_cast<int>(after_one_mat.size()); ++i) {
      if (after_one_mat[static_cast<size_t>(i)].id == "analyze.run" && idx_analyze < 0) idx_analyze = i;
      if (after_one_mat[static_cast<size_t>(i)].id == "compare.diff" && idx_diff < 0) idx_diff = i;
    }
    CHECK(idx_analyze >= 0 && (idx_diff < 0 || idx_analyze < idx_diff));

    // Pending mosaic.add_subnetwork with no direct conn_gid binding + "left" keyword still resolves Connectivity!
    const std::string c_pending_left = dag.add_cell(
        "mosaic.add_subnetwork", {{"nodes", "left"}}, c_a6, false);
    const auto regs = dag.connectivity_regions_for_cell(c_pending_left);
    CHECK(regs.is_array() && regs.size() == 6u);
    if (regs.size() == 6u) {
      CHECK(regs[0]["selected"] == true);
      CHECK(regs[2]["selected"] == true);
      CHECK(regs[3]["selected"] == false);
    }
  }

  // 4. Incompatible ProjectionMatrix in DAO does not break EEG sim.run_mosaic (uses identity fallback)
  {
    dag.new_session("EEG MismatchedProj Test");
    const std::string c_ec = dag.add_cell("conn.synthetic", {{"n_regions", 6}}, "", true);
    const std::string c_em = dag.add_cell(
        "mosaic.add_subnetwork", {{"nodes", "all"}, {"length_ms", 30.0}}, c_ec, true);

    tvb_gui::ProjectionMatrixData bad_proj;
    bad_proj.title = "MismatchedProj";
    bad_proj.n_sensors = 10;
    bad_proj.n_sources = 100;
    bad_proj.projection_data.assign(1000, 0.1);
    const int64_t op = dao.register_operation(proj.id, "BadProj", "4-FINISHED");
    std::string perr;
    CHECK(dao.store_projection(proj.id, bad_proj, op, {}, &perr));

    const std::string c_eeg_mos = dag.add_cell(
        "mosaic.add_monitor",
        {{"mosaic_gid", "cell:" + c_em}, {"kind", "EEG"}, {"period", 5.0}},
        c_em, true);
    const std::string c_eeg_sim = dag.add_cell("sim.run_mosaic", {{"length_ms", 30.0}}, c_eeg_mos, false);
    CHECK(dag.run_cell(c_eeg_sim, false, false));
    pump_dag();
    CHECK(dag.find_cell(c_eeg_sim)->state == tvb::workbench::CellState::Clean);
  }

  // 5. Punctuation-only suggest_next query + Multi-upstream partial-Pending fail-fast
  {
    const auto punct = dag.suggest_next("", "---");
    CHECK(punct.empty());

    const std::string c_up1 = dag.add_cell("analyze.batch_cohort", {{"kind", "fc"}}, "", false);
    const std::string c_up2 = dag.add_cell("analyze.batch_cohort", {{"kind", "psd"}}, "", false);
    CHECK(dag.run_cell(c_up1, false, false));  // in-flight Queued/Running
    // c_up2 remains Pending with NO outputs!
    const std::string c_diff_mix = dag.add_cell(
        "compare.diff",
        {{"analysis_a_gid", "cell:" + c_up1}, {"analysis_b_gid", "cell:" + c_up2}},
        c_up2, false);
    CHECK(!dag.run_cell(c_diff_mix, false, false));
    CHECK(!dag.find_cell(c_diff_mix)->auto_run_when_ready);
    pump_dag();
  }
}

TVB_TEST(notebook_gap_p0_p2_tools) {
  const fs::path tmp = fresh_temp_dir("notebook_gap_p0_p2");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  // Verify all 5 new tools and 2 new workflows are registered
  CHECK(wb.find_tool("fit.bayesian_posterior") != nullptr);
  CHECK(wb.find_tool("model.custom_expr") != nullptr);
  CHECK(wb.find_tool("dyn.prc_and_poincare") != nullptr);
  CHECK(wb.find_tool("mosaic.apply_heterogeneity") != nullptr);
  CHECK(wb.find_tool("surface.geodesic_coupling") != nullptr);
  CHECK(wb.find_workflow("workflow.bayesian_posterior_fit") != nullptr);
  CHECK(wb.find_workflow("workflow.heterogeneous_hierarchy_sim") != nullptr);

  // 1. P0: fit.bayesian_posterior (Laplace & Pathfinder)
  {
    auto r_lap = wb.invoke_tool("fit.bayesian_posterior", {
        {"model", "Generic2dOscillator"},
        {"method", "Laplace"},
        {"target_kind", "trajectory"},
        {"param0_key", "model.a"},
        {"param1_key", "coupling_scale"},
        {"prior_sigma", 1.5},
        {"n_draws", 40},
        {"max_iters", 20},
        {"n_nodes", 4},
        {"n_steps", 40},
        {"seed", 42},
    });
    if (!r_lap.ok) std::cerr << "  Laplace err: " << r_lap.error << "\n";
    CHECK(r_lap.ok);
    CHECK(!r_lap.scenes.empty());
    CHECK(!r_lap.summary.empty());

    auto r_pf = wb.invoke_tool("fit.bayesian_posterior", {
        {"model", "Generic2dOscillator"},
        {"method", "Pathfinder"},
        {"target_kind", "trajectory"},
        {"param0_key", "model.a"},
        {"param1_key", "coupling_scale"},
        {"prior_sigma", 1.5},
        {"n_draws", 40},
        {"n_chains", 2},
        {"max_iters", 20},
        {"n_nodes", 4},
        {"n_steps", 40},
        {"seed", 43},
    });
    if (!r_pf.ok) std::cerr << "  Pathfinder err: " << r_pf.error << "\n";
    CHECK(r_pf.ok);
    CHECK(!r_pf.scenes.empty());
  }

  // 2. P1: model.custom_expr + dyn.phase_plane_2d with slice_values
  {
    auto r_expr = wb.invoke_tool("model.custom_expr", {
        {"model_name", "TestCustomFHN"},
        {"state_vars", "V, W"},
        {"parameters", "a=0.7, b=0.8, tau=12.5, I_ext=0.5"},
        {"equations", "dV = V - (V*V*V)/3.0 - W + I_ext + c_0; dW = (V + a - b*W) / tau"},
    });
    if (!r_expr.ok) std::cerr << "  custom_expr err: " << r_expr.error << "\n";
    CHECK(r_expr.ok);
    CHECK(!r_expr.scenes.empty());

    auto r_pp = wb.invoke_tool("dyn.phase_plane_2d", {
        {"model", "TestCustomFHN"},
        {"inherit_mosaic", false},
        {"x_min", -2.5}, {"x_max", 2.5},
        {"y_min", -2.0}, {"y_max", 2.0},
        {"slice_values", {{"V", 0.0}, {"W", 0.0}}},
    });
    if (!r_pp.ok) std::cerr << "  custom_expr phase_plane err: " << r_pp.error << "\n";
    CHECK(r_pp.ok);
    CHECK(!r_pp.scenes.empty());
  }

  // 3. P1: dyn.prc_and_poincare on oscillatory SupHopf
  {
    auto r_prc = wb.invoke_tool("dyn.prc_and_poincare", {
        {"model", "SupHopf"},
        {"params", {{"a", 0.25}, {"omega", 1.0}}},
        {"warmup_ms", 40.0},
        {"n_phase", 64},
    });
    if (!r_prc.ok) std::cerr << "  prc err: " << r_prc.error << "\n";
    CHECK(r_prc.ok);
    CHECK(!r_prc.scenes.empty());
  }

  // 4. P1/P2: conn -> mosaic.configure (speed/delays) -> mosaic.apply_heterogeneity -> sim.run_mosaic -> kuramoto/complexity
  {
    auto r_conn = wb.invoke_tool("conn.synthetic", {{"n_regions", 8}, {"density", 0.4}, {"speed", 4.0}});
    CHECK(r_conn.ok);
    const std::string conn_gid = r_conn.payload.value("conn_gid", std::string());
    CHECK(!conn_gid.empty());

    auto r_m_nodelay = wb.invoke_tool("mosaic.configure", {
        {"conn_gid", conn_gid},
        {"model", "Generic2dOscillator"},
        {"coupling", 0.12},
        {"noise", 0.002},
        {"conduction_speed", 3.5},
        {"enable_delays", false},
        {"length_ms", 80.0},
    });
    CHECK(r_m_nodelay.ok);
    const std::string m0_gid = r_m_nodelay.payload.value("mosaic_gid", std::string());
    auto m0 = dao.load_mosaic(m0_gid);
    CHECK(m0.has_value());
    if (m0) {
      CHECK_NEAR(m0->conduction_speed, 3.5, 1e-6);
      CHECK(!m0->enable_delays);
    }

    auto r_m_delay = wb.invoke_tool("mosaic.configure", {
        {"mosaic_gid", m0_gid},
        {"model", "Generic2dOscillator"},
        {"conduction_speed", 3.5},
        {"enable_delays", true},
        {"length_ms", 80.0},
    });
    CHECK(r_m_delay.ok);
    const std::string m1_gid = r_m_delay.payload.value("mosaic_gid", std::string());

    auto r_het = wb.invoke_tool("mosaic.apply_heterogeneity", {
        {"mosaic_gid", m1_gid},
        {"subnet_idx", 0},
        {"param_name", "I"},
        {"gradient_source", "CorticalHierarchyProxy"},
        {"use_model_default_base", true},
        {"gradient_scale", 0.2},
    });
    if (!r_het.ok) std::cerr << "  heterogeneity err: " << r_het.error << "\n";
    CHECK(r_het.ok);
    CHECK(!r_het.scenes.empty());
    const std::string m2_gid = r_het.payload.value("mosaic_gid", std::string());
    auto m2 = dao.load_mosaic(m2_gid);
    CHECK(m2.has_value());
    if (m2 && !m2->subnets.empty()) {
      const auto it = m2->subnets[0].regional_model_params.find("I");
      CHECK(it != m2->subnets[0].regional_model_params.end());
      if (it != m2->subnets[0].regional_model_params.end()) {
        CHECK(it->second.size() == 8u);
      }
    }

    auto r_sim = wb.invoke_tool("sim.run_mosaic", {{"mosaic_gid", m2_gid}, {"length_ms", 80.0}});
    if (!r_sim.ok) std::cerr << "  het sim err: " << r_sim.error << "\n";
    CHECK(r_sim.ok);
    const std::string ts_gid = r_sim.payload.value("ts_gid", std::string());
    CHECK(!ts_gid.empty());

    auto r_kur = wb.invoke_tool("analyze.run", {{"kind", "kuramoto"}, {"ts_gid", ts_gid}});
    if (!r_kur.ok) std::cerr << "  kuramoto err: " << r_kur.error << "\n";
    CHECK(r_kur.ok);
    CHECK(!r_kur.scenes.empty());
    CHECK(!r_kur.created_gids.empty());

    auto r_cplx = wb.invoke_tool("analyze.run", {{"kind", "complexity"}, {"ts_gid", ts_gid}});
    if (!r_cplx.ok) std::cerr << "  complexity err: " << r_cplx.error << "\n";
    CHECK(r_cplx.ok);
    CHECK(!r_cplx.scenes.empty());
    CHECK(!r_cplx.created_gids.empty());
  }

  // 5. P2: surface.geodesic_coupling (synthetic sphere fallback)
  {
    auto r_gd = wb.invoke_tool("surface.geodesic_coupling", {
        {"max_distance_mm", 50.0},
        {"kernel_kind", "MexicanHat"},
    });
    if (!r_gd.ok) std::cerr << "  geodesic err: " << r_gd.error << "\n";
    CHECK(r_gd.ok);
    CHECK(r_gd.scenes.size() >= 2u);
    CHECK(r_gd.payload.value("n_reached", size_t{0}) > 0u);
  }
}

TVB_TEST(ux_wave1_visibility_presets_and_workflows) {
  const fs::path tmp = fresh_temp_dir("ux_wave1");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  // 1. Conditional parameter visibility (is_param_visible)
  {
    const auto* an_spec = wb.find_tool("analyze.run");
    CHECK(an_spec != nullptr);
    auto find_p = [](const tvb::workbench::ToolSpec* s, const std::string& n) -> const tvb::workbench::ToolParamSpec* {
      for (const auto& p : s->params) {
        if (p.name == n) return &p;
      }
      return nullptr;
    };
    const auto* fcd_w = find_p(an_spec, "fcd_window");
    const auto* z_thr = find_p(an_spec, "z_thresh");
    const auto* ts_ref = find_p(an_spec, "ts_gid");
    const auto* cn_ref = find_p(an_spec, "conn_gid");
    CHECK(fcd_w && z_thr && ts_ref && cn_ref);
    CHECK(!tvb::workbench::is_param_visible(*fcd_w, {{"kind", "kuramoto"}}, an_spec));
    CHECK(tvb::workbench::is_param_visible(*fcd_w, {{"kind", "fcd"}}, an_spec));
    CHECK(tvb::workbench::is_param_visible(*z_thr, {{"kind", "complexity"}}, an_spec));
    CHECK(!tvb::workbench::is_param_visible(*z_thr, {{"kind", "fc"}}, an_spec));
    CHECK(!tvb::workbench::is_param_visible(*ts_ref, {{"kind", "graph"}}, an_spec));
    CHECK(tvb::workbench::is_param_visible(*cn_ref, {{"kind", "graph"}}, an_spec));

    const auto* bayes_spec = wb.find_tool("fit.bayesian_posterior");
    const auto* n_ch = find_p(bayes_spec, "n_chains");
    CHECK(n_ch != nullptr);
    CHECK(!tvb::workbench::is_param_visible(*n_ch, {{"method", "Laplace"}}, bayes_spec));
    CHECK(tvb::workbench::is_param_visible(*n_ch, {{"method", "NUTS"}}, bayes_spec));
    CHECK(tvb::workbench::is_param_visible(*n_ch, {{"method", "Pathfinder"}}, bayes_spec));

    const auto* geo_spec = wb.find_tool("surface.geodesic_coupling");
    const auto* s_inh = find_p(geo_spec, "sigma_inh_mm");
    CHECK(s_inh != nullptr);
    CHECK(tvb::workbench::is_param_visible(*s_inh, {{"kernel_kind", "MexicanHat"}}, geo_spec));
    CHECK(!tvb::workbench::is_param_visible(*s_inh, {{"kernel_kind", "Gaussian"}}, geo_spec));
  }

  // 2. Dynamic model.custom_expr preset + WorkbenchSession::list_tools() live enum propagation
  {
    auto r_rob = wb.invoke_tool("model.custom_expr", {
        {"preset", "RobinsonCorticothalamic"},
        {"model_name", ""},
        {"state_vars", ""},
        {"parameters", ""},
        {"equations", ""},
    });
    if (!r_rob.ok) std::cerr << "  Robinson preset err: " << r_rob.error << "\n";
    CHECK(r_rob.ok);
    CHECK(!r_rob.scenes.empty() && !r_rob.scenes[0].badges.empty());
    CHECK(r_rob.scenes[0].tab_label == "Trajectory");

    bool found_in_pp = false;
    for (const auto& t : wb.list_tools()) {
      if (t.id == "dyn.phase_plane_2d") {
        for (const auto& p : t.params) {
          if (p.name == "model") {
            found_in_pp = (std::find(p.enum_choices.begin(), p.enum_choices.end(), "CustomRobinson") !=
                           p.enum_choices.end());
          }
        }
      }
    }
    CHECK(found_in_pp);
  }

  // 3. fit.bayesian_posterior Laplace & RegularizedHorseshoe priors + PlotBadge diagnostics
  {
    for (const char* pf : {"Laplace", "RegularizedHorseshoe"}) {
      auto r_b = wb.invoke_tool("fit.bayesian_posterior", {
          {"model", "Generic2dOscillator"},
          {"method", "Laplace"},
          {"prior_family", pf},
          {"n_draws", 32},
          {"max_iters", 15},
          {"n_nodes", 4},
          {"n_steps", 32},
          {"seed", 42},
      });
      if (!r_b.ok) std::cerr << "  Bayes " << pf << " err: " << r_b.error << "\n";
      CHECK(r_b.ok);
      CHECK(!r_b.scenes.empty());
      CHECK(r_b.scenes[0].tab_label == "90% CI Forest");
      CHECK(!r_b.scenes[0].badges.empty());
    }
  }

  // 4. mosaic.apply_heterogeneity CustomFile (.csv) loading
  {
    const fs::path csv_path = tmp / "het_map.csv";
    {
      std::ofstream ofs(csv_path);
      ofs << "-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0\n";
    }
    auto r_c = wb.invoke_tool("conn.synthetic", {{"n_regions", 8}});
    CHECK(r_c.ok);
    auto r_m = wb.invoke_tool("mosaic.configure", {
        {"conn_gid", r_c.payload.value("conn_gid", std::string())},
        {"model", "Generic2dOscillator"},
    });
    CHECK(r_m.ok);
    auto r_cf = wb.invoke_tool("mosaic.apply_heterogeneity", {
        {"mosaic_gid", r_m.payload.value("mosaic_gid", std::string())},
        {"param_name", "I"},
        {"gradient_source", "CustomFile"},
        {"map_file", csv_path.string()},
    });
    if (!r_cf.ok) std::cerr << "  CustomFile het err: " << r_cf.error << "\n";
    CHECK(r_cf.ok);
    CHECK(!r_cf.scenes.empty() && r_cf.scenes[0].tab_label == "Regional Profile");
  }

  // 5. SessionDAG::add_workflow(auto_run=true) auto-chains Interactive -> Queued -> downstream Clean!
  {
    tvb::workbench::SessionDAG dag;
    dag.bind(&wb, &dao, proj.id, &jm);
    dag.new_session("Auto-Chain Workflow Test");
    const auto ids = dag.add_workflow("workflow.heterogeneous_hierarchy_sim", "", /*auto_run=*/true);
    CHECK(ids.size() == 6u);
    for (int iter = 0; iter < 16; ++iter) {
      jm.wait();
      dag.poll_async_completions();
      if (dag.running_or_queued_count() == 0u) break;
    }
    jm.wait();
    dag.poll_async_completions();
    for (const auto& cid : ids) {
      const auto* c = dag.find_cell(cid);
      if (!c || c->state != tvb::workbench::CellState::Clean) {
        std::cerr << "  cell " << cid << " (" << (c ? c->tool_id : "null")
                  << ") state=" << (c ? static_cast<int>(c->state) : -1)
                  << " auto=" << (c ? c->auto_run_when_ready : false)
                  << " err=" << (c ? c->error : "") << "\n";
      }
      CHECK(c != nullptr && c->state == tvb::workbench::CellState::Clean);
    }
  }
}

TVB_TEST(ux_wave2_ts_inspect_compare_overlay_and_orbits) {
  const fs::path tmp = fresh_temp_dir("ux_wave2");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  // 1. Pipe-union datatype_matches_filter
  CHECK(tvb::workbench::datatype_matches_filter("PosteriorResult", "PosteriorResult|MatrixAnalysis|TimeSeries"));
  CHECK(tvb::workbench::datatype_matches_filter("CorrelationCoefficients", "PosteriorResult|MatrixAnalysis|TimeSeries"));
  CHECK(tvb::workbench::datatype_matches_filter("TimeSeriesRegion", "PosteriorResult|MatrixAnalysis|TimeSeries"));
  CHECK(!tvb::workbench::datatype_matches_filter("Connectivity", "PosteriorResult|MatrixAnalysis|TimeSeries"));

  // 2. dyn.phase_plane_2d orbit_seeds markers & badge
  {
    auto r_pp = wb.invoke_tool("dyn.phase_plane_2d", {
        {"model", "Generic2dOscillator"},
        {"orbit_seeds", nlohmann::json::array({{0.5, -0.2}, {-1.0, 0.4}})},
    });
    if (!r_pp.ok) std::cerr << "  pp orbit err: " << r_pp.error << "\n";
    CHECK(r_pp.ok);
    CHECK(!r_pp.scenes.empty());
    bool has_s1 = false, has_s2 = false, has_badge = false;
    for (const auto& m : r_pp.scenes[0].markers) {
      if (m.label == "S1") has_s1 = true;
      if (m.label == "S2") has_s2 = true;
    }
    for (const auto& b : r_pp.scenes[0].badges) {
      if (b.label == "Orbits" && b.value == "2") has_badge = true;
    }
    CHECK(has_s1 && has_s2 && has_badge);
  }

  // 3. Build 2 synthetic simulations + 2 Fourier analyses for ts.inspect & compare.overlay
  auto r_kit = wb.invoke_tool("data.create_synthetic_kit", {});
  CHECK(r_kit.ok);
  auto r_sim1 = wb.invoke_tool("sim.run_mosaic", {{"length_ms", 100.0}});
  CHECK(r_sim1.ok && !r_sim1.created_gids.empty());
  const std::string ts1_gid = r_sim1.created_gids[0];
  auto r_m2 = wb.invoke_tool("mosaic.configure", {{"model", "Generic2dOscillator"}, {"coupling", 0.28}, {"length_ms", 100.0}});
  CHECK(r_m2.ok);
  auto r_sim2 = wb.invoke_tool("sim.run_mosaic", {{"mosaic_gid", r_m2.payload.value("mosaic_gid", std::string())}, {"length_ms", 100.0}});
  CHECK(r_sim2.ok && !r_sim2.created_gids.empty());
  const std::string ts2_gid = r_sim2.created_gids[0];

  // ts.inspect in all 3 view modes
  for (const char* vm : {"Stacked", "Overlaid", "CarpetHeatmap"}) {
    auto r_ti = wb.invoke_tool("ts.inspect", {
        {"ts_gid", ts2_gid},
        {"view_mode", vm},
        {"region_filter", "0,1,2,3"},
        {"zscore", true},
    });
    if (!r_ti.ok) std::cerr << "  ts.inspect " << vm << " err: " << r_ti.error << "\n";
    CHECK(r_ti.ok);
    CHECK(r_ti.scenes.size() == 2u);
    CHECK(!r_ti.scenes[0].badges.empty());
    CHECK(r_ti.scenes[1].tab_label == "Regional RMS");
  }

  // compare.overlay TimeSeries
  {
    auto r_ct = wb.invoke_tool("compare.overlay", {
        {"mode", "TimeSeries"},
        {"item_a_gid", ts1_gid},
        {"item_b_gid", ts2_gid},
        {"spatial_mean", true},
        {"normalize", false},
    });
    if (!r_ct.ok) std::cerr << "  cmp TS err: " << r_ct.error << "\n";
    CHECK(r_ct.ok && !r_ct.scenes.empty());
    CHECK(r_ct.payload.value("family", std::string()) == "TimeSeries");
    bool has_r = false;
    for (const auto& b : r_ct.scenes[0].badges) if (b.label == "Pearson r") has_r = true;
    CHECK(has_r);
  }

  // compare.overlay Spectra (Fourier PSDs)
  auto r_f1 = wb.invoke_tool("analyze.run", {{"kind", "fourier"}, {"ts_gid", ts1_gid}});
  auto r_f2 = wb.invoke_tool("analyze.run", {{"kind", "fourier"}, {"ts_gid", ts2_gid}});
  CHECK(r_f1.ok && !r_f1.created_gids.empty() && r_f2.ok && !r_f2.created_gids.empty());
  {
    auto r_cs = wb.invoke_tool("compare.overlay", {
        {"mode", "Spectra"},
        {"item_a_gid", r_f1.created_gids[0]},
        {"item_b_gid", r_f2.created_gids[0]},
    });
    if (!r_cs.ok) std::cerr << "  cmp Spectra err: " << r_cs.error << "\n";
    CHECK(r_cs.ok && !r_cs.scenes.empty());
    CHECK(r_cs.payload.value("family", std::string()) == "Spectra");
    bool has_r = false;
    for (const auto& b : r_cs.scenes[0].badges) if (b.label == "Pearson r") has_r = true;
    CHECK(has_r);
  }

  // compare.overlay Posteriors (Laplace vs Pathfinder)
  auto r_b1 = wb.invoke_tool("fit.bayesian_posterior", {
      {"model", "Generic2dOscillator"}, {"method", "Laplace"}, {"n_draws", 40},
      {"max_iters", 15}, {"n_nodes", 4}, {"n_steps", 32}, {"seed", 11},
  });
  auto r_b2 = wb.invoke_tool("fit.bayesian_posterior", {
      {"model", "Generic2dOscillator"}, {"method", "Pathfinder"}, {"n_draws", 40},
      {"max_iters", 15}, {"n_nodes", 4}, {"n_steps", 32}, {"seed", 22},
  });
  CHECK(r_b1.ok && !r_b1.created_gids.empty() && r_b2.ok && !r_b2.created_gids.empty());
  {
    auto r_cp = wb.invoke_tool("compare.overlay", {
        {"mode", "Posteriors"},
        {"item_a_gid", r_b1.created_gids[0]},
        {"item_b_gid", r_b2.created_gids[0]},
    });
    if (!r_cp.ok) std::cerr << "  cmp Post err: " << r_cp.error << "\n";
    CHECK(r_cp.ok && r_cp.scenes.size() == 2u);
    CHECK(r_cp.scenes[0].tab_label == "90% CI Forest");
    CHECK(r_cp.scenes[1].tab_label == "Marginal KDE");
    bool has_w1 = false;
    for (const auto& b : r_cp.scenes[1].badges) if (b.label == "W1") has_w1 = true;
    CHECK(has_w1);
  }
}

TVB_TEST(ux_wave3_brain_overlays_stim_monitors_eigenmodes_and_ec) {
  const fs::path tmp = fresh_temp_dir("ux_wave3");
  tvb_gui::dao::ProjectDao dao(tmp.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();
  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);

  auto r_kit = wb.invoke_tool("data.create_synthetic_kit", {});
  CHECK(r_kit.ok);

  // 1. surface.geodesic_coupling persists SurfaceScalarMap MatrixAnalysis GID
  auto r_gd = wb.invoke_tool("surface.geodesic_coupling", {{"max_distance_mm", 55.0}, {"kernel_kind", "MexicanHat"}});
  CHECK(r_gd.ok);
  const std::string gd_map_gid = r_gd.payload.value("scalar_map_gid", std::string());
  CHECK(!gd_map_gid.empty());
  CHECK(dao.load_matrix_analysis(gd_map_gid).has_value());

  // 2. surface.eigenmodes on Surface and Connectome
  auto r_es = wb.invoke_tool("surface.eigenmodes", {{"source", "Surface"}, {"n_modes", 5}, {"active_mode", 2}});
  if (!r_es.ok) std::cerr << "  eigenmodes surf err: " << r_es.error << "\n";
  CHECK(r_es.ok && r_es.scenes.size() == 2u);
  const std::string eig_gid = r_es.payload.value("scalar_map_gid", std::string());
  CHECK(!eig_gid.empty());

  auto r_ec_m = wb.invoke_tool("surface.eigenmodes", {{"source", "Connectome"}, {"n_modes", 4}, {"active_mode", 1}});
  if (!r_ec_m.ok) std::cerr << "  eigenmodes conn err: " << r_ec_m.error << "\n";
  CHECK(r_ec_m.ok && r_ec_m.scenes.size() == 2u);

  // 3. viz.brain binds scalar_map_gid cleanly
  auto r_vb = wb.invoke_tool("viz.brain", {{"overlay_mode", "ScalarMap"}, {"scalar_map_gid", eig_gid}, {"scalar_row", 1}});
  CHECK(r_vb.ok);
  CHECK(r_vb.payload.value("scalar_map_gid", std::string()) == eig_gid);
  CHECK(r_vb.payload.value("overlay_mode", std::string()) == "ScalarMap");

  // 4. mosaic.add_stimulus across Gaussian, DoubleGaussian, Alpha, Cosine + preview scenes
  auto r_base_m = wb.invoke_tool("mosaic.configure", {{"model", "Generic2dOscillator"}, {"length_ms", 120.0}});
  CHECK(r_base_m.ok);
  std::string mos_gid = r_base_m.payload.value("mosaic_gid", std::string());
  for (const char* sk : {"Gaussian", "DoubleGaussian", "Alpha", "Cosine"}) {
    auto r_st = wb.invoke_tool("mosaic.add_stimulus", {
        {"mosaic_gid", mos_gid}, {"subnet_idx", 0}, {"kind", sk}, {"amp", 0.7},
        {"onset", 40.0}, {"sigma_ms", 12.0}, {"amp2", 0.3}, {"freq_hz", 15.0},
        {"target_nodes", "0,1"},
    });
    if (!r_st.ok) std::cerr << "  stim " << sk << " err: " << r_st.error << "\n";
    CHECK(r_st.ok && r_st.scenes.size() == 2u);
    CHECK(r_st.scenes[0].tab_label == "Waveform u(t)");
    CHECK(r_st.scenes[1].tab_label == "Spatial Weights");
    mos_gid = r_st.payload.value("mosaic_gid", mos_gid);
  }

  // 5. mosaic.add_monitor (EEG/MEG/iEEG auto-leadfield + Bold HRF + BalloonWindkessel)
  for (const char* mk : {"EEG", "MEG", "iEEG"}) {
    auto r_mn = wb.invoke_tool("mosaic.add_monitor", {
        {"mosaic_gid", mos_gid}, {"kind", mk}, {"period", 10.0}, {"auto_leadfield", true}, {"n_sensors", 8},
    });
    if (!r_mn.ok) std::cerr << "  mon " << mk << " err: " << r_mn.error << "\n";
    CHECK(r_mn.ok && !r_mn.scenes.empty() && r_mn.scenes[0].tab_label == "Leadfield Gain");
    CHECK(!r_mn.payload.value("projection_gid", std::string()).empty());
  }
  auto r_bold = wb.invoke_tool("mosaic.add_monitor", {{"mosaic_gid", mos_gid}, {"kind", "Bold"}, {"period", 20.0}});
  CHECK(r_bold.ok && !r_bold.scenes.empty() && r_bold.scenes[0].tab_label == "HRF Kernel");

  // 6. fit.sparse_ec recovers target FC & stores ConnectivityData
  auto r_sp = wb.invoke_tool("fit.sparse_ec", {{"l1_lambda", 0.01}, {"apply_homeostasis", true}, {"max_iters", 80}});
  if (!r_sp.ok) std::cerr << "  sparse_ec err: " << r_sp.error << "\n";
  CHECK(r_sp.ok && r_sp.scenes.size() == 2u);
  CHECK(r_sp.payload.value("pearson_r", 0.0) > 0.75);
  CHECK(!r_sp.created_gids.empty() && dao.load_connectivity(r_sp.created_gids[0]).has_value());

  // 7. workflow.multimodal_stim_bold_eeg auto-chains end-to-end
  {
    tvb::workbench::SessionDAG dag;
    dag.bind(&wb, &dao, proj.id, &jm);
    dag.new_session("Multimodal Wave3 Test");
    const auto ids = dag.add_workflow("workflow.multimodal_stim_bold_eeg", "", /*auto_run=*/true);
    CHECK(ids.size() == 7u);
    for (int iter = 0; iter < 16; ++iter) {
      jm.wait();
      dag.poll_async_completions();
      if (dag.running_or_queued_count() == 0u) break;
    }
    jm.wait();
    dag.poll_async_completions();
    for (const auto& cid : ids) {
      const auto* c = dag.find_cell(cid);
      if (!c || c->state != tvb::workbench::CellState::Clean) {
        std::cerr << "  wf3 cell " << cid << " (" << (c ? c->tool_id : "null")
                  << ") err=" << (c ? c->error : "") << "\n";
      }
      CHECK(c != nullptr && c->state == tvb::workbench::CellState::Clean);
    }
  }
}

TVB_TEST(code_review_and_parity_regressions) {
  const fs::path root = fresh_temp_dir("cr_parity_");
  tvb_gui::dao::ProjectDao dao(root.string());
  CHECK(dao.open());
  auto proj = dao.ensure_default_project();

  tvb_gui::app::JobManager jm;
  tvb::workbench::WorkbenchSession wb;
  wb.bind_project(&dao, proj.id, &jm);
  tvb::workbench::SessionDAG dag;
  dag.bind(&wb, &dao, proj.id, &jm);
  dag.new_session("CR Parity Session");

  // 1. fit.sparse_ec on 76-region connectome (>48 cap) + auto-wiring rejects GeometricEigenmodes
  {
    auto r_conn76 = wb.invoke_tool("conn.synthetic", {{"n_regions", 76}});
    CHECK(r_conn76.ok);
    const std::string c76_gid = r_conn76.payload["conn_gid"].get<std::string>();
    auto c76 = dao.load_connectivity(c76_gid);
    CHECK(c76.has_value() && c76->number_of_regions == 76);

    tvb_gui::MatrixAnalysisData fc76;
    fc76.gid = tvb_gui::Uuid::generate();
    fc76.analysis_kind = "CorrelationCoefficients";
    fc76.title = "FC76";
    fc76.shape = {76, 76};
    fc76.array_data.assign(76 * 76, 0.0);
    for (int i = 0; i < 76; ++i) {
      for (int j = 0; j < 76; ++j) {
        fc76.array_data[static_cast<size_t>(i * 76 + j)] = (i == j) ? 1.0 : (0.25 * std::cos(0.1 * (i - j)));
      }
    }
    const int64_t op_fc = dao.register_operation(proj.id, "TestFC76", "4-FINISHED", {c76_gid});
    CHECK(dao.store_matrix_analysis(proj.id, fc76, op_fc, {c76_gid}));

    auto r_ec76 = wb.invoke_tool("fit.sparse_ec",
                                 {{"conn_gid", c76_gid},
                                  {"target_fc_gid", fc76.gid.str()},
                                  {"tau_ms", 20.0},
                                  {"apply_homeostasis", false},
                                  {"max_iters", 20}});
    CHECK(r_ec76.ok);
    CHECK(r_ec76.payload["n_regions"].get<int>() == 76);
    CHECK(r_ec76.payload["fc_source"].get<std::string>().rfind("TargetFC:", 0) == 0);
    auto ec_conn = dao.load_connectivity(r_ec76.payload["ec_conn_gid"].get<std::string>());
    CHECK(ec_conn.has_value() && ec_conn->number_of_regions == 76);
    std::string cerr;
    CHECK(ec_conn.has_value() && ec_conn->validate(&cerr));

    // Explicit mismatched target_fc_gid must fail fast instead of falling back silently
    auto r_eig = wb.invoke_tool("surface.eigenmodes", {{"source", "Surface"}, {"n_modes", 4}});
    CHECK(r_eig.ok && !r_eig.created_gids.empty());
    CHECK(r_eig.created_types[0] == "GeometricEigenmodes");
    auto r_bad_ec = wb.invoke_tool("fit.sparse_ec",
                                   {{"conn_gid", c76_gid}, {"target_fc_gid", r_eig.created_gids[0]}});
    CHECK(!r_bad_ec.ok);

    // Auto-wiring surface.eigenmodes -> fit.sparse_ec must NOT bind target_fc_gid to GeometricEigenmodes
    const fs::path root2 = fresh_temp_dir("cr_autowire_");
    tvb_gui::dao::ProjectDao dao2(root2.string());
    CHECK(dao2.open());
    auto proj2 = dao2.ensure_default_project();
    tvb::workbench::WorkbenchSession wb2;
    wb2.bind_project(&dao2, proj2.id, &jm);
    tvb::workbench::SessionDAG dag2;
    dag2.bind(&wb2, &dao2, proj2.id, &jm);
    dag2.new_session("AutoWire Test");
    const std::string c_eig = dag2.add_cell("surface.eigenmodes", {{"source", "Surface"}, {"n_modes", 4}}, "", true);
    const std::string c_ec = dag2.add_cell("fit.sparse_ec", {{"max_iters", 10}}, c_eig, false);
    const auto* ec_cell = dag2.find_cell(c_ec);
    CHECK(ec_cell != nullptr);
    if (ec_cell) {
      auto it = ec_cell->input_bindings.find("target_fc_gid");
      if (it != ec_cell->input_bindings.end() && !it->second.empty()) {
        std::cerr << "  unexpected target_fc_gid binding: " << it->second << "\n";
      }
      CHECK(it == ec_cell->input_bindings.end() || it->second.empty());
    }
  }

  // 2. MonitorKind::Bold HRF kernel is time-reversed & causal (peak ~3-8s, not ~15s)
  {
    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(4, 0.0);
    tvb_gui::MosaicConfigData mos;
    mos.gid = tvb_gui::Uuid::generate();
    mos.connectivity_gid = conn.gid;
    mos.simulation_length_ms = 10000.0;
    tvb_gui::SubnetworkConfig sn;
    sn.name = "s0";
    sn.model_name = "Generic2dOscillator";
    sn.node_indices = {0, 1, 2, 3};
    sn.dt = 1.0;
    sn.stim_enabled = true;
    sn.stim_eq_kind = tvb::ir::EquationKind::Gaussian;
    sn.stim_amp = 5.0;
    sn.stim_onset = 100.0;
    sn.stim_sigma = 40.0;
    mos.subnets.push_back(sn);
    tvb_gui::MonitorConfig mc;
    mc.kind = tvb::ir::MonitorKind::Bold;
    mc.period = 250.0;
    mc.is_local = true;
    mc.subnet_idx = 0;
    mc.voi_indices = {0};
    mos.monitors.push_back(mc);

    std::string lerr;
    auto lowered = mos.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &lerr);
    CHECK(lowered.has_value());
    if (lowered) {
      // Verify time-reversal: lag-1 weight (back of kernel) >> far-tail weight (index 1)
      CHECK(!lowered->mons.empty());
      const auto& hk = lowered->mons[0].hrf_kernel;
      CHECK(hk.size() > 100u);
      if (hk.size() > 100u) {
        // Peak of canonical MixtureOfGammas HRF (~5s) sits near (S - 5s/dt) in reversed array
        auto max_it = std::max_element(hk.begin(), hk.end());
        const size_t peak_idx = static_cast<size_t>(std::distance(hk.begin(), max_it));
        CHECK(peak_idx > hk.size() / 2u);
      }
    }
  }

  // 3. Alpha stimulus amplitude scaling
  {
    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(4, 0.0);
    auto make_alpha_max = [&](double amp) {
      tvb_gui::MosaicConfigData mos;
      mos.connectivity_gid = conn.gid;
      mos.simulation_length_ms = 120.0;
      tvb_gui::SubnetworkConfig sn;
      sn.name = "s0";
      sn.model_name = "Generic2dOscillator";
      sn.node_indices = {0, 1, 2, 3};
      sn.dt = 1.0;
      sn.stim_enabled = true;
      sn.stim_eq_kind = tvb::ir::EquationKind::Alpha;
      sn.stim_amp = amp;
      sn.stim_onset = 10.0;
      sn.stim_sigma = 10.0;
      sn.stim_amp2 = 0.2;
      mos.subnets.push_back(sn);
      std::string err;
      auto lowered = mos.lower_to_ir(conn, nullptr, nullptr, nullptr, nullptr, &err);
      CHECK(lowered.has_value());
      float mx = 0.0f;
      if (lowered && !lowered->net.subnets.empty() && !lowered->net.subnets[0].stimuli.empty()) {
        for (float w : lowered->net.subnets[0].stimuli[0].spatial_weights) mx = std::max(mx, std::fabs(w));
      }
      return mx;
    };
    const float w_lo = make_alpha_max(0.2);
    const float w_hi = make_alpha_max(2.0);
    CHECK(std::fabs(w_hi - 10.0f * w_lo) < 1e-4f);
  }

  // 4. Bi-hemispheric 2-component + isolated vertex surface.eigenmodes
  {
    tvb_gui::SurfaceData s1 = tvb_gui::SurfaceData::make_synthetic_sphere(6, 8, 25.0);
    tvb_gui::SurfaceData s2 = tvb_gui::SurfaceData::make_synthetic_sphere(6, 8, 25.0);
    const int64_t off_v = static_cast<int64_t>(s1.vertices.size() / 3);
    for (size_t i = 0; i < s2.vertices.size(); i += 3) {
      s1.vertices.push_back(s2.vertices[i + 0] + 90.0);
      s1.vertices.push_back(s2.vertices[i + 1]);
      s1.vertices.push_back(s2.vertices[i + 2]);
    }
    for (int64_t tri : s2.triangles) s1.triangles.push_back(tri + off_v);
    // Add an isolated degree-0 vertex
    s1.vertices.push_back(200.0); s1.vertices.push_back(0.0); s1.vertices.push_back(0.0);
    s1.configure();
    s1.gid = tvb_gui::Uuid::generate();
    s1.title = "BiHemiPlusIso";
    const int64_t op_s = dao.register_operation(proj.id, "BiHemiSurf", "4-FINISHED", {});
    CHECK(dao.store_surface(proj.id, s1, op_s, {}));

    auto r_bi = wb.invoke_tool("surface.eigenmodes",
                               {{"source", "Surface"}, {"surface_gid", s1.gid.str()}, {"n_modes", 4}});
    CHECK(r_bi.ok);
    if (r_bi.ok && !r_bi.created_gids.empty()) {
      auto mat = dao.load_matrix_analysis(r_bi.created_gids[0]);
      CHECK(mat.has_value() && !mat->frequencies.empty());
      if (mat && !mat->frequencies.empty()) {
        CHECK(mat->frequencies[0] > 1e-3);
      }
    }
  }

  // 5. BrainMeshBuilder static ScalarMap + Connectome3D + NaN safety (no segfault!)
  {
    auto conn = tvb_gui::ConnectivityData::make_synthetic_test(8, 0.25);
    auto surf = tvb_gui::SurfaceData::make_synthetic_sphere(6, 8, 50.0);
    std::vector<float> node_sc(8, 0.5f);
    node_sc[2] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> vert_sc(static_cast<size_t>(surf.number_of_vertices), 0.2f);
    vert_sc[0] = std::numeric_limits<float>::quiet_NaN();

    tvb_gui::viz::BrainMeshScene sc;
    sc.connectivity = &conn;
    sc.surface = &surf;
    sc.scalar_overlay = &node_sc;
    tvb_gui::viz::BrainMeshOptions opt;
    opt.mode = tvb_gui::viz::BrainMeshMode::Connectome3D;
    tvb_gui::viz::BrainMeshOutput out;
    tvb_gui::viz::build_brain_mesh(sc, opt, out);
    CHECK(tvb_gui::viz::update_brain_mesh_colors(sc, opt, out));
    for (float v : out.tri_vertices) CHECK(std::isfinite(v));

    sc.scalar_overlay = &vert_sc;
    opt.mode = tvb_gui::viz::BrainMeshMode::SurfaceActivity;
    tvb_gui::viz::build_brain_mesh(sc, opt, out);
    CHECK(tvb_gui::viz::update_brain_mesh_colors(sc, opt, out));
    for (float v : out.tri_vertices) CHECK(std::isfinite(v));
  }

  // 6. runtime_model_catalog_storage deque pointer stability
  {
    const tvb_gui::ModelCatalogEntry* first_ptr = nullptr;
    for (int i = 0; i < 20; ++i) {
      tvb_gui::ModelCatalogEntry e;
      e.name = "CRTestCustom_" + std::to_string(i);
      const auto* p = tvb_gui::upsert_runtime_model_catalog_entry(std::move(e));
      if (i == 0) first_ptr = p;
    }
    CHECK(first_ptr != nullptr && first_ptr->name == "CRTestCustom_0");
  }
}

}  // namespace

int main() {
  for (const auto& t : test_registry()) {
    std::cout << "[RUN ] " << t.name << "\n";
    t.fn();
  }
  for (const auto& d : temp_dirs_to_cleanup()) {
    std::error_code ec;
    fs::remove_all(d, ec);
  }
  if (g_failures > 0) {
    std::cerr << g_failures << " check(s) failed.\n";
    return 1;
  }
  std::cout << "All " << test_registry().size() << " test(s) passed.\n";
  return 0;
}
