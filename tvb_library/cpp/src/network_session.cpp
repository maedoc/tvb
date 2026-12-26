// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

/// @file network_session.cpp
/// @brief Implementation of @ref tvb::ir::ParamBindingTable and @ref tvb::ir::NetworkSession
///        for interactive compilation, live parameter patching, execution, and sweeps.

#include "tvb/sim/network_session.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "tvb/core/thread_pool.hpp"
#include "sim_projection_helpers.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_runner.hpp"
#include "tvb/sim/tvb_sweep.hpp"

namespace tvb::ir {

namespace {

std::vector<std::pair<int, std::string>> named_coupling_params(
    CouplingKind kind) {
  switch (kind) {
    case CouplingKind::None:
      return {};
    case CouplingKind::Linear:
      return {{0, "a"}, {1, "b"}};
    case CouplingKind::Scaling:
      return {{0, "a"}};
    case CouplingKind::Sigmoidal:
      return {{0, "a"},
              {1, "sigma"},
              {2, "midpoint"},
              {3, "cmin"},
              {4, "cmax"}};
    case CouplingKind::Difference:
      return {{0, "a"}};
    case CouplingKind::Kuramoto:
      return {{0, "a"}, {1, "inv_N"}};
    case CouplingKind::HyperbolicTangent:
      return {{0, "a"}, {1, "midpoint"}, {2, "sigma"}, {3, "b"}};
    case CouplingKind::SigmoidalJansenRit:
      return {{0, "a"},    {1, "e0"},   {2, "r"},       {3, "v0"},
              {4, "cmin"}, {5, "cmax"}, {6, "midpoint"}};
    case CouplingKind::SigmoidalJansenRitLegacy:
      return {{0, "a"}, {1, "e0"}, {2, "r"}, {3, "v0"}};
    case CouplingKind::PreSigmoidal:
    case CouplingKind::PreSigmoidalMosaicDynamic:
    case CouplingKind::PreSigmoidalClassicDynamic:
      return {{0, "H"}, {1, "Q"}, {2, "G"},
              {3, "P"}, {4, "theta"}, {5, "globalT"}};
  }
  return {};
}

const ModelInfo *lookup_model_info(const SubnetSpec &sn) {
  const auto &reg = ModelRegistry::instance();
  if (sn.model_id >= 0) {
    if (const ModelInfo *mi = reg.find_by_id(sn.model_id)) {
      return mi;
    }
  }
  if (!sn.model_name.empty()) {
    return reg.find_by_name(sn.model_name);
  }
  return nullptr;
}

}  // namespace

// ---------------------------------------------------------------------------
// ParamBindingTable
// ---------------------------------------------------------------------------

ParamBindingTable::ParamBindingTable(const NetworkSpec &spec) {
  for (size_t s = 0; s < spec.subnets.size(); ++s) {
    const SubnetSpec &sn = spec.subnets[s];
    const std::string prefix =
        sn.name.empty() ? ("subnet_" + std::to_string(s)) : sn.name;
    const ModelInfo *mi = lookup_model_info(sn);

    if (mi != nullptr) {
      for (size_t p = 0; p < mi->parm_names.size(); ++p) {
        const std::string &pname = mi->parm_names[p];
        register_path(
            prefix + "." + pname,
            ParamSlotRef{ParamSlotRef::Kind::SubnetParam,
                         static_cast<int>(s), static_cast<int>(p), pname});
      }
    } else if (sn.neural_ode.has_value()) {
      const int np = sn.neural_ode->n_parm;
      for (int p = 0; p < np; ++p) {
        const std::string pname =
            (static_cast<size_t>(p) < sn.neural_ode->parm_names.size())
                ? sn.neural_ode->parm_names[static_cast<size_t>(p)]
                : ("p" + std::to_string(p));
        register_path(prefix + "." + pname,
                      ParamSlotRef{ParamSlotRef::Kind::SubnetParam,
                                   static_cast<int>(s), p, pname});
      }
    } else if (sn.custom_kernel != nullptr) {
      const int np = sn.custom_kernel->n_parm;
      for (int p = 0; p < np; ++p) {
        const std::string pname = "p" + std::to_string(p);
        register_path(prefix + "." + pname,
                      ParamSlotRef{ParamSlotRef::Kind::SubnetParam,
                                   static_cast<int>(s), p, pname});
      }
    }
  }

  for (size_t pi = 0; pi < spec.projections.size(); ++pi) {
    const ProjectionSpec &pr = spec.projections[pi];
    const std::string prefix =
        pr.name.empty() ? ("proj_" + std::to_string(pi)) : pr.name;

    register_path(prefix + ".scale",
                  ParamSlotRef{ParamSlotRef::Kind::ProjectionScale,
                               static_cast<int>(pi), 0, "scale"});
    register_path(prefix + ".cv",
                  ParamSlotRef{ParamSlotRef::Kind::ProjectionCv,
                               static_cast<int>(pi), 0, "cv"});

    const size_t n_cp = pr.coupling_params.size();
    for (size_t k = 0; k < n_cp; ++k) {
      const std::string idx_name = "cparam[" + std::to_string(k) + "]";
      register_path(prefix + "." + idx_name,
                    ParamSlotRef{ParamSlotRef::Kind::CouplingParam,
                                 static_cast<int>(pi), static_cast<int>(k),
                                 idx_name});
    }
    for (const auto &kv : named_coupling_params(pr.coupling_kind)) {
      if (kv.first >= 0 && static_cast<size_t>(kv.first) < n_cp) {
        register_path(prefix + "." + kv.second,
                      ParamSlotRef{ParamSlotRef::Kind::CouplingParam,
                                   static_cast<int>(pi), kv.first, kv.second});
      }
    }
  }
}

/// @brief Register a symbolic parameter path and its underlying @ref ParamSlotRef.
void ParamBindingTable::register_path(const std::string &path,
                                      ParamSlotRef ref) {
  auto it = map_.find(path);
  if (it != map_.end()) {
    if (it->second.kind != ref.kind ||
        it->second.owner_idx != ref.owner_idx ||
        it->second.param_idx != ref.param_idx) {
      ambiguous_.insert(path);
    }
    return;
  }
  map_.emplace(path, std::move(ref));
  paths_.push_back(path);
}

/// @brief Return true if @p path is registered in the binding table.
bool ParamBindingTable::contains(const std::string &path) const {
  return ambiguous_.find(path) == ambiguous_.end() &&
         map_.find(path) != map_.end();
}

/// @brief Look up @p path, returning `std::nullopt` when absent.
std::optional<ParamSlotRef> ParamBindingTable::find(
    const std::string &path) const {
  if (ambiguous_.find(path) != ambiguous_.end()) {
    return std::nullopt;
  }
  auto it = map_.find(path);
  if (it == map_.end()) {
    return std::nullopt;
  }
  return it->second;
}

/// @brief Resolve @p path to its @ref ParamSlotRef or throw if unregistered.
const ParamSlotRef &ParamBindingTable::resolve(const std::string &path) const {
  if (ambiguous_.find(path) != ambiguous_.end()) {
    throw std::invalid_argument(
        "ParamBindingTable: ambiguous parameter path '" + path + "'");
  }
  auto it = map_.find(path);
  if (it == map_.end()) {
    throw std::out_of_range(
        "ParamBindingTable: unknown parameter path '" + path + "'");
  }
  return it->second;
}

// ---------------------------------------------------------------------------
// NetworkSession
// ---------------------------------------------------------------------------

NetworkSession::NetworkSession(NetworkSpec network,
                               std::vector<MonitorSpec> monitors,
                               tvb::ExecutionContext ctx)
    : spec_(std::move(network)),
      monitor_specs_(std::move(monitors)),
      ctx_(std::move(ctx)) {
  full_compile();
  revision_ = 1u;
}

NetworkSession::NetworkSession(const MosaicBuilder &builder,
                               tvb::ExecutionContext ctx)
    : NetworkSession(builder.network_spec(), builder.monitor_specs(),
                     std::move(ctx)) {}

NetworkSession::~NetworkSession() = default;

NetworkSession::NetworkSession(NetworkSession &&other) noexcept
    : spec_(std::move(other.spec_)),
      monitor_specs_(std::move(other.monitor_specs_)),
      ctx_(std::move(other.ctx_)),
      binding_table_(std::move(other.binding_table_)),
      compiled_work_(std::move(other.compiled_work_)),
      plan_(std::move(other.plan_)),
      spec_to_compiled_proj_(std::move(other.spec_to_compiled_proj_)),
      runner_(std::move(other.runner_)),
      adj_cache_(std::move(other.adj_cache_)),
      adj_realloc_fn_(other.adj_realloc_fn_),
      dirty_(other.dirty_),
      revision_(other.revision_),
      compile_count_(other.compile_count_) {
  other.adj_cache_.reset();
  other.adj_realloc_fn_ = nullptr;
  other.dirty_ = SessionDirtyState::TopologyDirty;
  other.revision_ = 0u;
  other.compile_count_ = 0u;
}

NetworkSession &NetworkSession::operator=(NetworkSession &&other) noexcept {
  if (this != &other) {
    spec_ = std::move(other.spec_);
    monitor_specs_ = std::move(other.monitor_specs_);
    ctx_ = std::move(other.ctx_);
    binding_table_ = std::move(other.binding_table_);
    compiled_work_ = std::move(other.compiled_work_);
    plan_ = std::move(other.plan_);
    spec_to_compiled_proj_ = std::move(other.spec_to_compiled_proj_);
    runner_ = std::move(other.runner_);
    adj_cache_ = std::move(other.adj_cache_);
    adj_realloc_fn_ = other.adj_realloc_fn_;
    dirty_ = other.dirty_;
    revision_ = other.revision_;
    compile_count_ = other.compile_count_;

    other.adj_cache_.reset();
    other.adj_realloc_fn_ = nullptr;
    other.dirty_ = SessionDirtyState::TopologyDirty;
    other.revision_ = 0u;
    other.compile_count_ = 0u;
  }
  return *this;
}

/// @brief Escalate session dirty state monotonically to at least @p next_state.
void NetworkSession::escalate_dirty(SessionDirtyState next_state) noexcept {
  if (static_cast<int32_t>(next_state) > static_cast<int32_t>(dirty_)) {
    dirty_ = next_state;
  }
}

/// @brief Rebuild mapping from specification projection indices to compiled projection indices.
void NetworkSession::rebuild_spec_to_compiled_proj_map() {
  spec_to_compiled_proj_.assign(spec_.projections.size(), -1);
  int c_idx = 0;
  const int n_sn = static_cast<int>(spec_.subnets.size());
  for (int s = 0; s < n_sn; ++s) {
    for (size_t i = 0; i < spec_.projections.size(); ++i) {
      const ProjectionSpec &p = spec_.projections[i];
      if (p.src_subnet == p.tgt_subnet && p.src_subnet == s) {
        spec_to_compiled_proj_[i] = c_idx++;
      }
    }
  }
  for (size_t i = 0; i < spec_.projections.size(); ++i) {
    const ProjectionSpec &p = spec_.projections[i];
    if (p.src_subnet != p.tgt_subnet) {
      spec_to_compiled_proj_[i] = c_idx++;
    }
  }
}

/// @brief Perform full network and monitor recompilation and refresh live runtime state.
void NetworkSession::full_compile() {
  std::shared_ptr<const CompiledNetwork> c = compile_network(spec_);
  auto work = std::make_shared<CompiledNetwork>(*c);
  std::shared_ptr<const MonitorPlan> p = plan_monitors(work, monitor_specs_);
  ParamBindingTable table(spec_);

  compiled_work_ = std::move(work);
  plan_ = std::move(p);
  binding_table_ = std::move(table);
  rebuild_spec_to_compiled_proj_map();

  runner_ = std::make_unique<IrRunner>(compiled_work_, plan_);
  adj_cache_.reset();
  adj_realloc_fn_ = nullptr;

  dirty_ = SessionDirtyState::Clean;
  ++compile_count_;
}

/// @brief Set a scalar parameter identified by @p path and mark the appropriate dirty state.
void NetworkSession::set_param(const std::string &path, float value) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument(
        "NetworkSession::set_param: value must be finite");
  }
  const ParamSlotRef &slot = binding_table_.resolve(path);
  switch (slot.kind) {
    case ParamSlotRef::Kind::SubnetParam: {
      SubnetSpec &sn = spec_.subnets[static_cast<size_t>(slot.owner_idx)];
      const int n_parm =
          compiled_work_->subnets[static_cast<size_t>(slot.owner_idx)].n_parm;
      if (slot.param_idx < 0 || slot.param_idx >= n_parm) {
        throw std::out_of_range(
            "NetworkSession::set_param: param_idx out of range");
      }
      if (sn.params.size() == static_cast<size_t>(n_parm)) {
        sn.params[static_cast<size_t>(slot.param_idx)] = value;
      } else if (sn.params.size() ==
                 static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(n_parm)) {
        for (int n = 0; n < sn.n_nodes; ++n) {
          sn.params[static_cast<size_t>(n) * static_cast<size_t>(n_parm) +
                    static_cast<size_t>(slot.param_idx)] = value;
        }
      } else {
        throw std::logic_error(
            "NetworkSession::set_param: unexpected SubnetSpec::params size");
      }
      if (sn.model_name == "Hopfield" && slot.param_name == "dynamic") {
        escalate_dirty(SessionDirtyState::TopologyDirty);
      } else {
        escalate_dirty(SessionDirtyState::ValueOnlyDirty);
      }
      break;
    }

    case ParamSlotRef::Kind::CouplingParam: {
      ProjectionSpec &pr =
          spec_.projections[static_cast<size_t>(slot.owner_idx)];
      if (slot.param_idx < 0 ||
          static_cast<size_t>(slot.param_idx) >= pr.coupling_params.size()) {
        throw std::out_of_range(
            "NetworkSession::set_param: coupling param_idx out of range");
      }
      pr.coupling_params[static_cast<size_t>(slot.param_idx)] = value;
      escalate_dirty(SessionDirtyState::ValueOnlyDirty);
      break;
    }

    case ParamSlotRef::Kind::ProjectionScale: {
      ProjectionSpec &pr =
          spec_.projections[static_cast<size_t>(slot.owner_idx)];
      pr.scale = value;
      escalate_dirty(SessionDirtyState::ValueOnlyDirty);
      break;
    }

    case ParamSlotRef::Kind::ProjectionCv: {
      if (value < 0.0f) {
        throw std::invalid_argument(
            "NetworkSession::set_param: projection cv must be >= 0");
      }
      ProjectionSpec &pr =
          spec_.projections[static_cast<size_t>(slot.owner_idx)];
      const CompiledSubnet &src_sn =
          compiled_work_->subnets[static_cast<size_t>(pr.src_subnet)];
      const uint32_t h_cap = src_sn.H_cap;
      SessionDirtyState next_dirty = SessionDirtyState::ValueOnlyDirty;

      if (!pr.lengths.empty()) {
        const float cv_eff =
            (pr.cv_min > 0.0f)
                ? ((value > 0.0f) ? std::min(value, pr.cv_min) : pr.cv_min)
                : value;
        if (pr.delay_interp != DelayInterp::Nearest || pr.cv_min > 0.0f) {
          float max_len = 0.0f;
          for (float lv : pr.lengths) {
            if (lv > max_len) max_len = lv;
          }
          if (max_len > 0.0f && cv_eff <= 0.0f) {
            throw std::invalid_argument(
                "NetworkSession::set_param: non-zero lengths with cv_min/DelayInterp require cv > 0");
          }
          if (cv_eff > 0.0f && src_sn.dt > 0.0) {
            const int margin =
                (pr.delay_interp == DelayInterp::CubicHermite)
                    ? 2
                    : ((pr.delay_interp == DelayInterp::Linear) ? 1 : 0);
            const double tau_max =
                static_cast<double>(max_len) /
                (static_cast<double>(cv_eff) * src_sn.dt);
            if (!std::isfinite(tau_max) || tau_max < 0.0 ||
                tau_max >= static_cast<double>(kMaxHorizon - margin)) {
              throw std::invalid_argument(
                  "NetworkSession::set_param: computed delay exceeds kMaxHorizon");
            }
            const int64_t d_req =
                static_cast<int64_t>(std::ceil(tau_max)) + margin;
            if (d_req >= static_cast<int64_t>(kMaxHorizon)) {
              throw std::invalid_argument(
                  "NetworkSession::set_param: computed delay exceeds kMaxHorizon");
            }
            if (d_req + 2 >= static_cast<int64_t>(h_cap)) {
              next_dirty = SessionDirtyState::DelayDirty;
            }
          }
        }

        if (pr.delay_interp == DelayInterp::Nearest) {
          std::vector<int32_t> next_idelays(pr.lengths.size(), 0);
          int32_t max_d = 0;
          if (value > 0.0f && src_sn.dt > 0.0) {
            for (size_t nz = 0; nz < pr.lengths.size(); ++nz) {
              const uint32_t d = proj_detail::round_delay_steps_nearest(
                  static_cast<double>(pr.lengths[nz]),
                  static_cast<double>(value), src_sn.dt, kMaxHorizon - 1u, 1u);
              next_idelays[nz] = static_cast<int32_t>(d);
              if (static_cast<int32_t>(d) > max_d) {
                max_d = static_cast<int32_t>(d);
              }
            }
          }
          if (static_cast<int64_t>(max_d) + 2 >= static_cast<int64_t>(h_cap)) {
            next_dirty = SessionDirtyState::DelayDirty;
          }
          pr.idelays = std::move(next_idelays);
        }
      }

      pr.cv = value;
      escalate_dirty(next_dirty);
      break;
    }
  }
  ++revision_;
}

/// @brief Set a vector-valued parameter identified by @p path.
void NetworkSession::set_param_vec(const std::string &path,
                                   tvb::Span<const float> values) {
  if (values.empty()) {
    throw std::invalid_argument(
        "NetworkSession::set_param_vec: values must be non-empty");
  }
  if (values.data() == nullptr) {
    throw std::invalid_argument(
        "NetworkSession::set_param_vec: values data must not be null");
  }
  for (float v : values) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument(
          "NetworkSession::set_param_vec: values must be finite");
    }
  }
  const ParamSlotRef &slot = binding_table_.resolve(path);
  if (slot.kind != ParamSlotRef::Kind::SubnetParam) {
    if (values.size() != 1u) {
      throw std::invalid_argument(
          "NetworkSession::set_param_vec: non-subnet parameter requires length 1");
    }
    set_param(path, values[0]);
    return;
  }

  if (values.size() == 1u) {
    set_param(path, values[0]);
    return;
  }

  SubnetSpec &sn = spec_.subnets[static_cast<size_t>(slot.owner_idx)];
  const int n_parm =
      compiled_work_->subnets[static_cast<size_t>(slot.owner_idx)].n_parm;
  if (values.size() != static_cast<size_t>(sn.n_nodes)) {
    throw std::invalid_argument(
        "NetworkSession::set_param_vec: values length must be 1 or n_nodes");
  }
  if (sn.params.size() == static_cast<size_t>(n_parm)) {
    std::vector<float> expanded(
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(n_parm));
    for (int n = 0; n < sn.n_nodes; ++n) {
      std::copy(sn.params.begin(), sn.params.end(),
                expanded.begin() +
                    static_cast<ptrdiff_t>(static_cast<size_t>(n) *
                                           static_cast<size_t>(n_parm)));
    }
    sn.params = std::move(expanded);
  } else if (sn.params.size() !=
             static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(n_parm)) {
    throw std::logic_error(
        "NetworkSession::set_param_vec: unexpected SubnetSpec::params size");
  }

  for (int n = 0; n < sn.n_nodes; ++n) {
    sn.params[static_cast<size_t>(n) * static_cast<size_t>(n_parm) +
              static_cast<size_t>(slot.param_idx)] =
        values[static_cast<size_t>(n)];
  }

  if (sn.model_name == "Hopfield" && slot.param_name == "dynamic") {
    escalate_dirty(SessionDirtyState::TopologyDirty);
  } else {
    escalate_dirty(SessionDirtyState::ValueOnlyDirty);
  }
  ++revision_;
}

/// @brief Retrieve the current values for parameter @p path.
std::vector<float> NetworkSession::get_param(const std::string &path) const {
  if (compiled_work_ == nullptr) {
    throw std::logic_error(
        "NetworkSession::get_param: session has no compiled network");
  }
  const ParamSlotRef &slot = binding_table_.resolve(path);
  switch (slot.kind) {
    case ParamSlotRef::Kind::SubnetParam: {
      const SubnetSpec &sn = spec_.subnets[static_cast<size_t>(slot.owner_idx)];
      const int n_parm =
          compiled_work_->subnets[static_cast<size_t>(slot.owner_idx)].n_parm;
      if (sn.params.size() == static_cast<size_t>(n_parm)) {
        return {sn.params[static_cast<size_t>(slot.param_idx)]};
      }
      std::vector<float> out(static_cast<size_t>(sn.n_nodes));
      for (int n = 0; n < sn.n_nodes; ++n) {
        out[static_cast<size_t>(n)] =
            sn.params[static_cast<size_t>(n) * static_cast<size_t>(n_parm) +
                      static_cast<size_t>(slot.param_idx)];
      }
      return out;
    }

    case ParamSlotRef::Kind::CouplingParam: {
      const ProjectionSpec &pr =
          spec_.projections[static_cast<size_t>(slot.owner_idx)];
      return {pr.coupling_params[static_cast<size_t>(slot.param_idx)]};
    }

    case ParamSlotRef::Kind::ProjectionScale:
      return {spec_.projections[static_cast<size_t>(slot.owner_idx)].scale};

    case ParamSlotRef::Kind::ProjectionCv:
      return {spec_.projections[static_cast<size_t>(slot.owner_idx)].cv};
  }
  return {};
}

/// @brief Replace CSR/dense weights of projection @p proj_idx and schedule live update.
void NetworkSession::update_projection_weights(
    int proj_idx, tvb::Span<const float> weights) {
  if (proj_idx < 0 ||
      static_cast<size_t>(proj_idx) >= spec_.projections.size()) {
    throw std::out_of_range(
        "NetworkSession::update_projection_weights: proj_idx out of range");
  }
  if (!weights.empty() && weights.data() == nullptr) {
    throw std::invalid_argument(
        "NetworkSession::update_projection_weights: weights data must not be null");
  }
  for (float w : weights) {
    if (!std::isfinite(w)) {
      throw std::invalid_argument(
          "NetworkSession::update_projection_weights: weights must be finite");
    }
  }
  ProjectionSpec &pr = spec_.projections[static_cast<size_t>(proj_idx)];
  if (weights.size() != pr.weights.size()) {
    throw std::invalid_argument(
        "NetworkSession::update_projection_weights: weights size mismatch with ProjectionSpec (use structural update for different nnz)");
  }
  const int c_idx = spec_to_compiled_proj_[static_cast<size_t>(proj_idx)];
  const bool same_nnz =
      (c_idx >= 0 && compiled_work_ &&
       static_cast<size_t>(c_idx) < compiled_work_->projections.size() &&
       weights.size() ==
           compiled_work_->projections[static_cast<size_t>(c_idx)]
               .weights.size());
  pr.weights.assign(weights.begin(), weights.end());
  escalate_dirty(same_nnz ? SessionDirtyState::ValueOnlyDirty
                          : SessionDirtyState::TopologyDirty);
  ++revision_;
}

/// @brief Apply pending parameter patches directly to the live @ref IrRunner without full recompile.
void NetworkSession::patch_live_runner_params() {
  if (compiled_work_ == nullptr || runner_ == nullptr) {
    throw std::logic_error(
        "NetworkSession::patch_live_runner_params: session has no compiled network or runner");
  }
  struct StagedSubnetPatch {
    size_t idx = 0;
    std::vector<float> params;
    std::vector<float> derived_data;
    int derived_size = 0;
  };
  std::vector<StagedSubnetPatch> staged_subnets;
  staged_subnets.reserve(spec_.subnets.size());
  for (size_t s = 0; s < spec_.subnets.size(); ++s) {
    const SubnetSpec &in = spec_.subnets[s];
    const CompiledSubnet &out = compiled_work_->subnets[s];
    if (out.n_parm == 0) continue;
    CompiledSubnet tmp;
    tmp.model_name = out.model_name;
    tmp.model_id = out.model_id;
    tmp.n_parm = out.n_parm;
    tmp.n_nodes = out.n_nodes;
    tmp.n_modes = out.n_modes;
    tmp.derived_kind = out.derived_kind;
    tmp.codim3_arc_kind = out.codim3_arc_kind;
    tmp.derived_size = out.derived_size;
    tmp.derived_data = out.derived_data;
    tmp.params.resize(out.params.size());
    if (in.params.size() == static_cast<size_t>(out.n_parm)) {
      for (int n = 0; n < out.n_nodes; ++n) {
        std::copy(in.params.begin(), in.params.end(),
                  tmp.params.begin() +
                      static_cast<ptrdiff_t>(static_cast<size_t>(n) *
                                             static_cast<size_t>(out.n_parm)));
      }
    } else if (in.params.size() == out.params.size()) {
      tmp.params = in.params;
    } else {
      tmp.params = out.params;
    }
    recompute_compiled_subnet_derived(in, tmp);
    staged_subnets.push_back(StagedSubnetPatch{
        s, std::move(tmp.params), std::move(tmp.derived_data),
        tmp.derived_size});
  }

  for (StagedSubnetPatch &patch : staged_subnets) {
    CompiledSubnet &out = compiled_work_->subnets[patch.idx];
    out.params = std::move(patch.params);
    out.derived_data = std::move(patch.derived_data);
    out.derived_size = patch.derived_size;
  }

  for (size_t pi = 0; pi < spec_.projections.size(); ++pi) {
    const ProjectionSpec &pin = spec_.projections[pi];
    const int c_idx = spec_to_compiled_proj_[pi];
    if (c_idx < 0 ||
        static_cast<size_t>(c_idx) >= compiled_work_->projections.size()) {
      continue;
    }
    CompiledProjection &pout =
        compiled_work_->projections[static_cast<size_t>(c_idx)];
    pout.scale = pin.scale;
    pout.cv = pin.cv;
    const size_t cfp_len = std::max<size_t>(pin.coupling_params.size(), 8u);
    pout.coupling_params.assign(cfp_len, 0.0f);
    std::copy(pin.coupling_params.begin(), pin.coupling_params.end(),
              pout.coupling_params.begin());
    pout.n_coupling_params_spec = pin.coupling_params.size();
    if (pin.coupling_kind == CouplingKind::Kuramoto &&
        pin.coupling_params.size() == 1u) {
      pout.coupling_params[1] =
          1.0f / static_cast<float>(std::max<size_t>(1u, pin.channels.size()));
    }
    if (pin.weights.size() == pout.weights.size()) {
      pout.weights = pin.weights;
    }
    if (pin.idelays.size() == pout.idelays.size()) {
      pout.idelays = pin.idelays;
      pout.refresh_uniform_delay();
    }
  }
  // Recompute per-subnet max_idelay / horizon after any live ProjectionCv updates.
  for (CompiledSubnet &sn : compiled_work_->subnets) {
    sn.max_idelay = 0;
  }
  for (const CompiledProjection &cp : compiled_work_->projections) {
    if (cp.src_subnet < 0 ||
        static_cast<size_t>(cp.src_subnet) >= compiled_work_->subnets.size()) {
      continue;
    }
    CompiledSubnet &src_sn =
        compiled_work_->subnets[static_cast<size_t>(cp.src_subnet)];
    int32_t proj_max = 0;
    for (int32_t d : cp.idelays) {
      if (d > proj_max) proj_max = d;
    }
    if (cp.delay_interp != DelayInterp::Nearest && !cp.lengths.empty() &&
        cp.cv > 0.0f && src_sn.dt > 0.0) {
      float max_len = 0.0f;
      for (float lv : cp.lengths) {
        if (lv > max_len) max_len = lv;
      }
      const float cv_eff =
          (cp.cv_min > 0.0f) ? std::min(cp.cv, cp.cv_min) : cp.cv;
      const double tau_max =
          static_cast<double>(max_len) /
          (static_cast<double>(cv_eff) * src_sn.dt);
      const int margin = (cp.delay_interp == DelayInterp::CubicHermite)
                             ? 2
                             : ((cp.delay_interp == DelayInterp::Linear) ? 1 : 0);
      if (!std::isfinite(tau_max) || tau_max < 0.0 ||
          tau_max >= static_cast<double>(kMaxHorizon - margin)) {
        throw std::invalid_argument(
            "NetworkSession::patch_live_runner_params: computed delay exceeds kMaxHorizon");
      }
      const int32_t d_req = static_cast<int32_t>(std::ceil(tau_max)) + margin;
      if (d_req >= kMaxHorizon) {
        throw std::invalid_argument(
            "NetworkSession::patch_live_runner_params: computed delay exceeds kMaxHorizon");
      }
      if (d_req > proj_max) {
        proj_max = d_req;
      }
    }
    src_sn.max_idelay = std::max(src_sn.max_idelay, proj_max);
  }
  for (CompiledSubnet &sn : compiled_work_->subnets) {
    sn.horizon = std::max(1, std::max(sn.max_idelay + 1, sn.min_horizon));
  }
  adj_cache_.reset();
  adj_realloc_fn_ = nullptr;
}

/// @brief Compile or patch the session so the runtime matches the current spec.
void NetworkSession::ensure_compiled() {
  if (dirty_ == SessionDirtyState::Clean) {
    return;
  }
  if (dirty_ == SessionDirtyState::ValueOnlyDirty) {
    patch_live_runner_params();
    dirty_ = SessionDirtyState::Clean;
    return;
  }
  full_compile();
}

/// @brief Set initial state buffer for subnetwork @p subnet_idx.
void NetworkSession::set_initial_state(int subnet_idx,
                                       tvb::Span<const float> x0) {
  ensure_compiled();
  runner_->set_initial_state(subnet_idx, x0.data(), x0.size());
}

/// @brief Live-patch seed, NumPy MT19937 state, and/or colored OU `init_eta` without recompiling.
void NetworkSession::set_subnet_noise_state(int subnet_idx,
                                            uint64_t seed,
                                            const tvb::NumPyMT19937State *mt_state,
                                            tvb::Span<const double> init_eta) {
  ensure_compiled();
  if (subnet_idx < 0 ||
      static_cast<size_t>(subnet_idx) >= spec_.subnets.size() ||
      static_cast<size_t>(subnet_idx) >= compiled_work_->subnets.size()) {
    throw std::out_of_range(
        "NetworkSession::set_subnet_noise_state: subnet_idx out of range");
  }
  if (mt_state != nullptr && !detail::is_valid_mt_state(*mt_state)) {
    throw std::invalid_argument(
        "NetworkSession::set_subnet_noise_state: invalid NumPyMT19937State");
  }
  const size_t s = static_cast<size_t>(subnet_idx);
  SubnetSpec &ssn = spec_.subnets[s];
  CompiledSubnet &csn = compiled_work_->subnets[s];
  const size_t int_state_sz = static_cast<size_t>(csn.n_int_svar) *
                              static_cast<size_t>(csn.n_nodes) *
                              static_cast<size_t>(csn.n_modes);
  if (!init_eta.empty()) {
    if (csn.noise.ntau <= 0.0) {
      throw std::invalid_argument(
          "NetworkSession::set_subnet_noise_state: init_eta requires colored noise (ntau > 0)");
    }
    if (init_eta.size() != int_state_sz) {
      throw std::invalid_argument(
          "NetworkSession::set_subnet_noise_state: init_eta size mismatch");
    }
    if (init_eta.data() == nullptr) {
      throw std::invalid_argument(
          "NetworkSession::set_subnet_noise_state: init_eta data must not be null");
    }
    for (double e : init_eta) {
      if (!std::isfinite(e)) {
        throw std::invalid_argument(
            "NetworkSession::set_subnet_noise_state: init_eta entries must be finite");
      }
    }
  }
  ssn.noise.seed = seed;
  csn.noise.seed = seed;
  if (mt_state != nullptr) {
    ssn.noise.has_mt_state = true;
    ssn.noise.mt_state = *mt_state;
    csn.noise.has_mt_state = true;
    csn.noise.mt_state = *mt_state;
  } else {
    ssn.noise.has_mt_state = false;
    ssn.noise.mt_state = tvb::NumPyMT19937State{};
    csn.noise.has_mt_state = false;
    csn.noise.mt_state = tvb::NumPyMT19937State{};
  }
  if (!init_eta.empty()) {
    ssn.noise.init_eta.assign(init_eta.begin(), init_eta.end());
    csn.noise.init_eta.assign(init_eta.begin(), init_eta.end());
  } else {
    ssn.noise.init_eta.clear();
    csn.noise.init_eta.clear();
  }
  runner_->refresh_subnet_noise(subnet_idx);
  adj_cache_.reset();
  adj_realloc_fn_ = nullptr;
  ++revision_;
}

/// @brief Reset the live @ref IrRunner to `t = 0`.
void NetworkSession::reset() {
  ensure_compiled();
  runner_->reset();
}

/// @brief Advance the session by @p n_steps master integration steps and drain monitor outputs.
std::vector<DrainOutput> NetworkSession::run(int n_steps) {
  ctx_.throw_if_cancelled("NetworkSession::run: cancelled by ExecutionContext");
  ensure_compiled();
  if (ctx_.cancel_flag == nullptr && !ctx_.progress_callback) {
    return runner_->run(n_steps);
  }
  const int done = runner_->advance(
      n_steps, [&](int step, int total, uint64_t) -> bool {
        if (ctx_.progress_callback) {
          ctx_.progress_callback(static_cast<uint64_t>(step),
                                 static_cast<uint64_t>(total));
        }
        return !ctx_.is_cancelled();
      });
  ctx_.throw_if_cancelled("NetworkSession::run: cancelled by ExecutionContext");
  if (done > 0 && done == n_steps) {
    runner_->finalize_partial_tails();
  }
  return runner_->drain();
}

/// @brief Capture a serializable @ref IrCheckpoint snapshot of the live session.
IrCheckpoint NetworkSession::snapshot() const {
  if (runner_ == nullptr || compiled_work_ == nullptr) {
    throw std::logic_error(
        "NetworkSession::snapshot: session has no compiled network or runner");
  }
  if (dirty_ != SessionDirtyState::Clean) {
    throw std::logic_error(
        "NetworkSession::snapshot: uncompiled parameter/structural edits pending; call ensure_compiled() first");
  }
  return runner_->snapshot();
}

/// @brief Restore live session state from @p ckpt.
void NetworkSession::restore(const IrCheckpoint &ckpt) {
  ensure_compiled();
  runner_->restore(ckpt);
}

/// @brief Execute a parameter sweep over the compiled session network and monitors.
SweepResult NetworkSession::sweep(const SweepConfig &cfg) {
  ensure_compiled();
  SweepConfig eff_cfg = cfg;
  if (eff_cfg.n_threads == 0 && ctx_.n_threads > 0) {
    eff_cfg.n_threads = ctx_.n_threads;
  }
  if (eff_cfg.thread_pool == nullptr && ctx_.thread_pool != nullptr) {
    eff_cfg.thread_pool = ctx_.thread_pool.get();
  }
  if (!eff_cfg.device_explicit && eff_cfg.device.empty() &&
      !ctx_.preferred_gpu_device.empty()) {
    eff_cfg.device = ctx_.preferred_gpu_device;
  }
  SweepRunner sr(compiled_work_, plan_, std::move(eff_cfg), ctx_.gpu_context);
  SweepResult res;
  if (ctx_.cancel_flag != nullptr) {
    res = sr.run([this]() {
      ctx_.throw_if_cancelled(
          "NetworkSession::sweep: cancelled by ExecutionContext");
    });
  } else {
    res = sr.run();
  }
  if (sr.should_warn_gpu_available()) {
    ctx_.emit_diagnostic(
        DiagnosticLevel::Warning, "gpu.sweep.cpu_default",
        "Parameter sweep executed on CPU while hardware GPU '" +
            sr.available_gpu_name() + "' is available");
  }
  return res;
}

/// @brief Advance multiple independent @ref NetworkSession instances concurrently on @ref tvb::core::ThreadPool.
std::vector<std::vector<DrainOutput>> run_sessions_batch(
    tvb::Span<NetworkSession *const> sessions,
    tvb::Span<const int> n_steps,
    int n_threads) {
  if (sessions.size() != n_steps.size()) {
    throw std::invalid_argument(
        "run_sessions_batch: sessions and n_steps length mismatch");
  }
  const size_t n = sessions.size();
  std::vector<std::vector<DrainOutput>> results(n);
  if (n == 0u) return results;

  std::unordered_set<const NetworkSession *> seen;
  seen.reserve(n);
  for (size_t i = 0u; i < n; ++i) {
    if (sessions[i] == nullptr) {
      throw std::invalid_argument("run_sessions_batch: null NetworkSession");
    }
    if (n_steps[i] < 0) {
      throw std::invalid_argument("run_sessions_batch: n_steps must be >= 0");
    }
    if (!seen.insert(sessions[i]).second) {
      throw std::invalid_argument(
          "run_sessions_batch: duplicate NetworkSession instance in batch");
    }
  }
  // Pre-compile sequentially so any shared registry/diagnostics run safely.
  for (size_t i = 0u; i < n; ++i) {
    sessions[i]->ensure_compiled();
  }
  const int pool_threads = tvb::core::ThreadPool::global_default().num_threads();
  const int eff_threads = static_cast<int>(std::min<size_t>(
      n, static_cast<size_t>(std::max(1, n_threads > 0 ? n_threads : pool_threads))));
  if (eff_threads > 1 && n > 1u) {
    tvb::core::ThreadPool::global_default().parallel_for(
        static_cast<int64_t>(n), eff_threads,
        [&](int64_t idx) {
          const size_t i = static_cast<size_t>(idx);
          results[i] = sessions[i]->run(n_steps[i]);
        });
  } else {
    for (size_t i = 0u; i < n; ++i) {
      results[i] = sessions[i]->run(n_steps[i]);
    }
  }
  return results;
}

/// @brief Advance multiple independent @ref IrRunner instances concurrently on @ref tvb::core::ThreadPool.
std::vector<std::vector<DrainOutput>> run_ir_runners_batch(
    tvb::Span<IrRunner *const> runners,
    tvb::Span<const int> n_steps,
    int n_threads) {
  if (runners.size() != n_steps.size()) {
    throw std::invalid_argument(
        "run_ir_runners_batch: runners and n_steps length mismatch");
  }
  const size_t n = runners.size();
  std::vector<std::vector<DrainOutput>> results(n);
  if (n == 0u) return results;

  std::unordered_set<const IrRunner *> seen;
  seen.reserve(n);
  for (size_t i = 0u; i < n; ++i) {
    if (runners[i] == nullptr) {
      throw std::invalid_argument("run_ir_runners_batch: null IrRunner");
    }
    if (n_steps[i] < 0) {
      throw std::invalid_argument("run_ir_runners_batch: n_steps must be >= 0");
    }
    if (!seen.insert(runners[i]).second) {
      throw std::invalid_argument(
          "run_ir_runners_batch: duplicate IrRunner instance in batch");
    }
  }
  const int pool_threads = tvb::core::ThreadPool::global_default().num_threads();
  const int eff_threads = static_cast<int>(std::min<size_t>(
      n, static_cast<size_t>(std::max(1, n_threads > 0 ? n_threads : pool_threads))));
  if (eff_threads > 1 && n > 1u) {
    tvb::core::ThreadPool::global_default().parallel_for(
        static_cast<int64_t>(n), eff_threads,
        [&](int64_t idx) {
          const size_t i = static_cast<size_t>(idx);
          results[i] = runners[i]->run(n_steps[i]);
        });
  } else {
    for (size_t i = 0u; i < n; ++i) {
      results[i] = runners[i]->run(n_steps[i]);
    }
  }
  return results;
}

}  // namespace tvb::ir
