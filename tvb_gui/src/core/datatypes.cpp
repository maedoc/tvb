// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "datatypes.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_set>

#include <nlohmann/json.hpp>

#include <tvb/sim/tvb_compiled_network.hpp>
#include <tvb/models/tvb_equations.hpp>
#include <tvb/models/tvb_model_configure.hpp>
#include <tvb/models/tvb_model_registry.hpp>
#include <tvb/sim/tvb_monitor_plan.hpp>

namespace tvb_gui {

namespace {

using json = nlohmann::json;

inline bool is_finite_vec(const std::vector<double>& v) {
  return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

inline bool is_finite_vec(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  out = a * b;
  return true;
}

bool parse_bool_strict(const std::string& s) {
  return s == "true" || s == "True" || s == "1" || s == "yes";
}

double parse_double_safe(const std::string& s, double fallback = 0.0) {
  try {
    return std::stod(s);
  } catch (...) {
    return fallback;
  }
}

std::vector<TraitAttr> common_header_traits(HasTraits& self) {
  std::vector<TraitAttr> traits;
  {
    TraitAttr t;
    t.name = "title";
    t.label = "Display Title";
    t.doc = "Human-readable name for this datatype in the Project Data Tree.";
    t.type = AttrType::String;
    t.get_str = [&self]() { return self.title; };
    t.set_str = [&self](const std::string& v) { self.title = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "subject";
    t.label = "Subject";
    t.doc = "Subject identifier stored in TVB metadata and HDF5.";
    t.type = AttrType::String;
    t.get_str = [&self]() { return self.subject; };
    t.set_str = [&self](const std::string& v) { self.subject = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "state";
    t.label = "Data State";
    t.doc = "Processing state tag (RAW_DATA, INTERMEDIATE, FINAL).";
    t.type = AttrType::Enum;
    t.choices = {"RAW_DATA", "INTERMEDIATE", "FINAL"};
    t.get_str = [&self]() { return self.state; };
    t.set_str = [&self](const std::string& v) { self.state = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "gid";
    t.label = "GID";
    t.doc = "Immutable RFC4122 UUID.";
    t.type = AttrType::String;
    t.is_final = true;
    t.get_str = [&self]() { return self.gid.str(); };
    traits.push_back(std::move(t));
  }
  return traits;
}

std::string integrator_to_string(tvb::ir::IntegratorKind k) {
  using IK = tvb::ir::IntegratorKind;
  switch (k) {
    case IK::Euler: return "Euler";
    case IK::EulerStochastic: return "EulerStochastic";
    case IK::Heun: return "Heun";
    case IK::HeunStochastic: return "HeunStochastic";
    case IK::RK4: return "RK4";
    case IK::Identity: return "Identity";
    case IK::IdentityStochastic: return "IdentityStochastic";
  }
  return "Heun";
}

tvb::ir::IntegratorKind string_to_integrator(const std::string& s) {
  using IK = tvb::ir::IntegratorKind;
  if (s == "Euler") return IK::Euler;
  if (s == "EulerStochastic") return IK::EulerStochastic;
  if (s == "HeunStochastic") return IK::HeunStochastic;
  if (s == "RK4") return IK::RK4;
  if (s == "Identity") return IK::Identity;
  if (s == "IdentityStochastic") return IK::IdentityStochastic;
  return IK::Heun;
}

std::string coupling_to_string(tvb::ir::CouplingKind k) {
  using CK = tvb::ir::CouplingKind;
  switch (k) {
    case CK::None: return "None";
    case CK::Linear: return "Linear";
    case CK::Scaling: return "Scaling";
    case CK::Sigmoidal: return "Sigmoidal";
    case CK::Difference: return "Difference";
    case CK::Kuramoto: return "Kuramoto";
    case CK::HyperbolicTangent: return "HyperbolicTangent";
    case CK::SigmoidalJansenRit: return "SigmoidalJansenRit";
    case CK::PreSigmoidal: return "PreSigmoidal";
    case CK::SigmoidalJansenRitLegacy: return "SigmoidalJansenRitLegacy";
    case CK::PreSigmoidalMosaicDynamic: return "PreSigmoidalMosaicDynamic";
    case CK::PreSigmoidalClassicDynamic: return "PreSigmoidalClassicDynamic";
  }
  return "Linear";
}

tvb::ir::CouplingKind string_to_coupling(const std::string& s) {
  using CK = tvb::ir::CouplingKind;
  if (s == "None") return CK::None;
  if (s == "Scaling") return CK::Scaling;
  if (s == "Sigmoidal") return CK::Sigmoidal;
  if (s == "Difference") return CK::Difference;
  if (s == "Kuramoto") return CK::Kuramoto;
  if (s == "HyperbolicTangent") return CK::HyperbolicTangent;
  if (s == "SigmoidalJansenRit") return CK::SigmoidalJansenRit;
  if (s == "PreSigmoidal") return CK::PreSigmoidal;
  if (s == "SigmoidalJansenRitLegacy") return CK::SigmoidalJansenRitLegacy;
  if (s == "PreSigmoidalMosaicDynamic") return CK::PreSigmoidalMosaicDynamic;
  if (s == "PreSigmoidalClassicDynamic") return CK::PreSigmoidalClassicDynamic;
  return CK::Linear;
}

std::string monitor_to_string(tvb::ir::MonitorKind k) {
  using MK = tvb::ir::MonitorKind;
  switch (k) {
    case MK::Raw: return "Raw";
    case MK::SubSample: return "SubSample";
    case MK::TemporalAverage: return "TemporalAverage";
    case MK::GlobalAverage: return "GlobalAverage";
    case MK::SpatialAverage: return "SpatialAverage";
    case MK::AfferentCoupling: return "AfferentCoupling";
    case MK::AfferentCouplingTemporalAverage: return "AfferentCouplingTemporalAverage";
    case MK::Projection: return "Projection";
    case MK::EEG: return "EEG";
    case MK::MEG: return "MEG";
    case MK::iEEG: return "iEEG";
    case MK::Bold: return "Bold";
    case MK::BoldRegionROI: return "BoldRegionROI";
    case MK::BalloonWindkessel: return "BalloonWindkessel";
  }
  return "TemporalAverage";
}

tvb::ir::MonitorKind string_to_monitor(const std::string& s) {
  using MK = tvb::ir::MonitorKind;
  if (s == "Raw") return MK::Raw;
  if (s == "SubSample") return MK::SubSample;
  if (s == "GlobalAverage") return MK::GlobalAverage;
  if (s == "SpatialAverage") return MK::SpatialAverage;
  if (s == "AfferentCoupling") return MK::AfferentCoupling;
  if (s == "AfferentCouplingTemporalAverage") return MK::AfferentCouplingTemporalAverage;
  if (s == "Projection") return MK::Projection;
  if (s == "EEG") return MK::EEG;
  if (s == "MEG") return MK::MEG;
  if (s == "iEEG") return MK::iEEG;
  if (s == "Bold") return MK::Bold;
  if (s == "BoldRegionROI") return MK::BoldRegionROI;
  if (s == "BalloonWindkessel") return MK::BalloonWindkessel;
  return MK::TemporalAverage;
}

std::string eq_to_string(tvb::ir::EquationKind k) {
  using EK = tvb::ir::EquationKind;
  switch (k) {
    case EK::Sinusoid: return "Sinusoid";
    case EK::Cosine: return "Cosine";
    case EK::Gaussian: return "Gaussian";
    case EK::DoubleGaussian: return "DoubleGaussian";
    case EK::Alpha: return "Alpha";
    case EK::PulseTrain: return "PulseTrain";
    default: return "PulseTrain";
  }
}

tvb::ir::EquationKind string_to_eq(const std::string& s) {
  using EK = tvb::ir::EquationKind;
  if (s == "Sinusoid") return EK::Sinusoid;
  if (s == "Cosine") return EK::Cosine;
  if (s == "Gaussian") return EK::Gaussian;
  if (s == "DoubleGaussian") return EK::DoubleGaussian;
  if (s == "Alpha") return EK::Alpha;
  return EK::PulseTrain;
}

std::vector<float> default_coupling_params(tvb::ir::CouplingKind kind,
                                           double a,
                                           double b) {
  using CK = tvb::ir::CouplingKind;
  const float fa = static_cast<float>(a);
  const float fb = static_cast<float>(b);
  switch (kind) {
    case CK::None:
      return {};
    case CK::Linear:
      return {fa, fb};
    case CK::Scaling:
    case CK::Difference:
    case CK::Kuramoto:
      return {fa};
    case CK::Sigmoidal:
    case CK::HyperbolicTangent:
      return {fa, fb, 0.0f, 1.0f};
    case CK::SigmoidalJansenRit:
    case CK::SigmoidalJansenRitLegacy:
      return {fa, 0.0025f, 0.56f, 6.0f, 0.0f, 0.005f, 6.0f};
    case CK::PreSigmoidal:
    case CK::PreSigmoidalMosaicDynamic:
    case CK::PreSigmoidalClassicDynamic:
      return {fa, 0.0f, 1.0f, 0.0025f, 6.0f, 1.0f};
  }
  return {fa, fb};
}

bool is_multiple_of(double num, double denom, double tol = 1e-6) {
  if (!std::isfinite(num) || !std::isfinite(denom) || denom <= 0.0 || num <= 0.0) return false;
  const double ratio = num / denom;
  if (!std::isfinite(ratio)) return false;
  const double rounded = std::round(ratio);
  return rounded >= 1.0 && std::fabs(ratio - rounded) <= tol;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Structural & Anatomical Datatypes
// ---------------------------------------------------------------------------

void ConnectivityData::configure() {
  if (number_of_regions <= 0 && !weights.empty()) {
    number_of_regions =
        static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(weights.size()))));
  }
  if (number_of_regions <= 0 && !region_labels.empty()) {
    number_of_regions = static_cast<int64_t>(region_labels.size());
  }
  const size_t n = static_cast<size_t>(std::max<int64_t>(0, number_of_regions));
  size_t n2 = 0, n3 = 0;
  if (!checked_mul_size(n, n, n2) || !checked_mul_size(n, 3, n3)) return;

  if (weights.size() != n2) weights.resize(n2, 0.0);
  if (tract_lengths.size() != n2) tract_lengths.resize(n2, 10.0);
  if (centres.size() != n3) centres.resize(n3, 0.0);
  if (orientations.size() != n3) orientations.resize(n3, 0.0);
  if (areas.size() != n) areas.resize(n, 1.0);
  if (cortical.size() != n) cortical.resize(n, 1);
  if (hemispheres.size() != n) {
    hemispheres.resize(n, 0);
    for (size_t i = n / 2; i < n; ++i) hemispheres[i] = 1;
  }
  if (region_labels.size() != n) {
    const size_t old_sz = region_labels.size();
    region_labels.resize(n);
    for (size_t i = old_sz; i < n; ++i) {
      region_labels[i] = "Region_" + std::to_string(i);
    }
  }

  int64_t nnz = 0;
  bool sym = true;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      const double w = weights[i * n + j];
      if (std::fabs(w) > 0.0) ++nnz;
      if (j > i && std::fabs(w - weights[j * n + i]) > 1e-9) {
        sym = false;
      }
    }
  }
  number_of_connections = nnz;
  undirected = sym;
  if (!std::isfinite(speed) || speed <= 0.0) speed = 3.0;
  if (title.empty()) {
    title = "Connectivity (" + std::to_string(n) + " regions)";
  }
}

bool ConnectivityData::validate(std::string* err) const {
  if (number_of_regions <= 0) {
    if (err) *err = "Connectivity must have at least 1 region.";
    return false;
  }
  const size_t n = static_cast<size_t>(number_of_regions);
  size_t n2 = 0;
  if (!checked_mul_size(n, n, n2) || weights.size() != n2 || tract_lengths.size() != n2) {
    if (err) *err = "Connectivity weights/tract_lengths must match N*N.";
    return false;
  }
  if (!is_finite_vec(weights) || !is_finite_vec(tract_lengths) ||
      !is_finite_vec(centres) || !is_finite_vec(orientations) || !is_finite_vec(areas)) {
    if (err) *err = "Connectivity matrices contain non-finite values.";
    return false;
  }
  for (double d : tract_lengths) {
    if (d < 0.0) {
      if (err) *err = "Tract lengths must be non-negative.";
      return false;
    }
  }
  if (!std::isfinite(speed) || speed <= 0.0) {
    if (err) *err = "Conduction speed must be finite and > 0.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> ConnectivityData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "speed";
    t.label = "Conduction Speed (mm/ms)";
    t.doc = "Default axonal conduction velocity used to compute delays.";
    t.type = AttrType::Float;
    t.sweepable = true;
    t.domain = Range{0.1, 100.0, 0.5, true};
    t.get_num = [this]() { return speed; };
    t.set_num = [this](double v) { speed = std::max(0.05, v); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "undirected";
    t.label = "Symmetric Weights";
    t.type = AttrType::Bool;
    t.get_bool = [this]() { return undirected; };
    t.set_bool = [this](bool v) { undirected = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "number_of_regions";
    t.label = "Regions";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(number_of_regions); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "number_of_connections";
    t.label = "Non-zero Edges";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(number_of_connections); };
    traits.push_back(std::move(t));
  }
  return traits;
}

std::vector<double> ConnectivityData::node_in_strengths() const {
  const size_t n = static_cast<size_t>(std::max<int64_t>(0, number_of_regions));
  std::vector<double> out(n, 0.0);
  if (weights.size() != n * n) return out;
  for (size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (size_t j = 0; j < n; ++j) s += weights[i * n + j];
    out[i] = s;
  }
  return out;
}

std::vector<double> ConnectivityData::node_out_strengths() const {
  const size_t n = static_cast<size_t>(std::max<int64_t>(0, number_of_regions));
  std::vector<double> out(n, 0.0);
  if (weights.size() != n * n) return out;
  for (size_t j = 0; j < n; ++j) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += weights[i * n + j];
    out[j] = s;
  }
  return out;
}

std::vector<double> ConnectivityData::tril_weights() const {
  const size_t n = static_cast<size_t>(std::max<int64_t>(0, number_of_regions));
  std::vector<double> out;
  if (weights.size() != n * n) return out;
  out.reserve((n * (n - 1)) / 2);
  for (size_t i = 1; i < n; ++i) {
    for (size_t j = 0; j < i; ++j) {
      out.push_back(weights[i * n + j]);
    }
  }
  return out;
}

ConnectivityData ConnectivityData::make_synthetic_test(int n_regions, double scale) {
  ConnectivityData c;
  c.number_of_regions = std::max(2, n_regions);
  const size_t n = static_cast<size_t>(c.number_of_regions);
  c.weights.assign(n * n, 0.0);
  c.tract_lengths.assign(n * n, 0.0);
  c.centres.assign(n * 3, 0.0);
  c.orientations.assign(n * 3, 0.0);
  c.areas.assign(n, 120.0);
  c.cortical.assign(n, 1);
  c.hemispheres.assign(n, 0);
  c.region_labels.resize(n);

  const double pi = 3.14159265358979323846;
  const size_t half = n / 2;
  for (size_t i = 0; i < n; ++i) {
    const bool rh = i >= half;
    c.hemispheres[i] = rh ? 1 : 0;
    const size_t local = rh ? (i - half) : i;
    const size_t count = std::max<size_t>(1, rh ? (n - half) : half);
    const double frac = (static_cast<double>(local) + 0.5) / static_cast<double>(count);
    const double phi = (frac - 0.5) * pi * 0.85;
    const double theta = (rh ? 0.35 : -0.35) * pi + 0.35 * std::sin(frac * 3.0 * pi);
    const double r = 60.0;
    const double x = (rh ? 28.0 : -28.0) + 32.0 * std::cos(phi) * std::cos(theta * 0.5);
    const double y = 68.0 * std::sin(phi);
    const double z = 50.0 * std::cos(phi) * std::sin(static_cast<double>(local) * 1.1) * 0.6;
    c.centres[i * 3 + 0] = x;
    c.centres[i * 3 + 1] = y;
    c.centres[i * 3 + 2] = z;
    const double norm = std::sqrt(x * x + y * y + z * z) + 1e-9;
    c.orientations[i * 3 + 0] = x / norm;
    c.orientations[i * 3 + 1] = y / norm;
    c.orientations[i * 3 + 2] = z / norm;
    (void)r;
    c.region_labels[i] = (rh ? "rR" : "lR") + std::to_string(local + 1);
  }

  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const double dx = c.centres[i * 3 + 0] - c.centres[j * 3 + 0];
      const double dy = c.centres[i * 3 + 1] - c.centres[j * 3 + 1];
      const double dz = c.centres[i * 3 + 2] - c.centres[j * 3 + 2];
      const double dist = std::max(8.0, std::sqrt(dx * dx + dy * dy + dz * dz));
      c.tract_lengths[i * n + j] = dist;
      c.tract_lengths[j * n + i] = dist;

      // Nearest neighbors + homologous interhemispheric + sparse long-range
      double w = 0.0;
      const size_t ring_d = (j - i) < (n - (j - i)) ? (j - i) : (n - (j - i));
      if (ring_d <= 2) {
        w = scale * (ring_d == 1 ? 1.0 : 0.45);
      } else if ((i + half) % n == j) {
        w = scale * 0.65;
      } else if (((i * 7 + j * 13) % 5) == 0) {
        w = scale * 0.18;
      }
      c.weights[i * n + j] = w;
      c.weights[j * n + i] = w;
    }
  }
  c.speed = 4.0;
  c.title = "SyntheticConnectivity_" + std::to_string(n);
  c.configure();
  return c;
}

// ---------------------------------------------------------------------------
// SurfaceData
// ---------------------------------------------------------------------------

void SurfaceData::configure() {
  number_of_vertices = static_cast<int64_t>(vertices.size() / 3);
  number_of_triangles = static_cast<int64_t>(triangles.size() / 3);
  const size_t nv = static_cast<size_t>(number_of_vertices);
  const size_t nt = static_cast<size_t>(number_of_triangles);

  if (nv == 0 || nt == 0) return;

  triangle_normals.assign(nt * 3, 0.0);
  vertex_normals.assign(nv * 3, 0.0);

  double min_e = 1e30;
  double max_e = 0.0;
  double sum_e = 0.0;
  int64_t edge_samples = 0;

  std::set<std::pair<int64_t, int64_t>> unique_edges;
  for (size_t t = 0; t < nt; ++t) {
    const int64_t a = triangles[t * 3 + 0];
    const int64_t b = triangles[t * 3 + 1];
    const int64_t c = triangles[t * 3 + 2];
    if (a < 0 || b < 0 || c < 0 || a >= number_of_vertices ||
        b >= number_of_vertices || c >= number_of_vertices) {
      continue;
    }
    const double* pa = &vertices[static_cast<size_t>(a) * 3];
    const double* pb = &vertices[static_cast<size_t>(b) * 3];
    const double* pc = &vertices[static_cast<size_t>(c) * 3];

    const double u[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    const double v[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
    const double cr[3] = {
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    };
    const double clen = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
    if (clen > 1e-12) {
      triangle_normals[t * 3 + 0] = cr[0] / clen;
      triangle_normals[t * 3 + 1] = cr[1] / clen;
      triangle_normals[t * 3 + 2] = cr[2] / clen;
      for (int k = 0; k < 3; ++k) {
        const size_t vi = static_cast<size_t>(triangles[t * 3 + k]);
        vertex_normals[vi * 3 + 0] += cr[0];
        vertex_normals[vi * 3 + 1] += cr[1];
        vertex_normals[vi * 3 + 2] += cr[2];
      }
    }

    const int64_t pairs[3][2] = {{a, b}, {b, c}, {c, a}};
    for (int e = 0; e < 3; ++e) {
      const int64_t i0 = std::min(pairs[e][0], pairs[e][1]);
      const int64_t i1 = std::max(pairs[e][0], pairs[e][1]);
      if (unique_edges.emplace(i0, i1).second) {
        const double* p0 = &vertices[static_cast<size_t>(i0) * 3];
        const double* p1 = &vertices[static_cast<size_t>(i1) * 3];
        const double len = std::sqrt((p1[0] - p0[0]) * (p1[0] - p0[0]) +
                                     (p1[1] - p0[1]) * (p1[1] - p0[1]) +
                                     (p1[2] - p0[2]) * (p1[2] - p0[2]));
        min_e = std::min(min_e, len);
        max_e = std::max(max_e, len);
        sum_e += len;
        ++edge_samples;
      }
    }
  }

  for (size_t i = 0; i < nv; ++i) {
    double* n = &vertex_normals[i * 3];
    const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (l > 1e-12) {
      n[0] /= l;
      n[1] /= l;
      n[2] /= l;
    } else {
      n[2] = 1.0;
    }
  }

  number_of_edges = static_cast<int64_t>(unique_edges.size());
  if (edge_samples > 0) {
    edge_min_length = min_e;
    edge_max_length = max_e;
    edge_mean_length = sum_e / static_cast<double>(edge_samples);
  }
  if (hemisphere_mask.size() != nv) {
    hemisphere_mask.resize(nv, 0);
    bool has_neg = false, has_pos = false;
    for (size_t i = 0; i < nv; ++i) {
      const bool rh = vertices[i * 3 + 0] >= 0.0;
      hemisphere_mask[i] = rh ? 1 : 0;
      if (rh) has_pos = true;
      else has_neg = true;
    }
    bi_hemispheric = has_neg && has_pos;
  }
  if (title.empty()) {
    title = surface_type + " (" + std::to_string(nv) + " verts)";
  }
}

bool SurfaceData::validate(std::string* err) const {
  if (vertices.empty() || vertices.size() % 3 != 0) {
    if (err) *err = "Surface vertices must be non-empty Nx3.";
    return false;
  }
  if (!is_finite_vec(vertices) || !is_finite_vec(vertex_normals) || !is_finite_vec(triangle_normals)) {
    if (err) *err = "Surface vertices/normals contain non-finite values.";
    return false;
  }
  if (triangles.empty() || triangles.size() % 3 != 0) {
    if (err) *err = "Surface triangles must be non-empty Tx3.";
    return false;
  }
  const int64_t nv = static_cast<int64_t>(vertices.size() / 3);
  for (int64_t idx : triangles) {
    if (idx < 0 || idx >= nv) {
      if (err) *err = "Surface triangle vertex index out of bounds.";
      return false;
    }
  }
  return true;
}

std::vector<TraitAttr> SurfaceData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "surface_type";
    t.label = "Surface Type";
    t.type = AttrType::Enum;
    t.choices = {"Cortical Surface", "Skin Air", "Outer Skull", "Inner Skull", "EEG Cap"};
    t.get_str = [this]() { return surface_type; };
    t.set_str = [this](const std::string& v) { surface_type = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "number_of_vertices";
    t.label = "Vertices";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(number_of_vertices); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "number_of_triangles";
    t.label = "Triangles";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(number_of_triangles); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "edge_mean_length";
    t.label = "Mean Edge Length";
    t.type = AttrType::Float;
    t.is_final = true;
    t.get_num = [this]() { return edge_mean_length; };
    traits.push_back(std::move(t));
  }
  return traits;
}

SurfaceData SurfaceData::make_synthetic_sphere(int n_lat, int n_lon, double radius) {
  n_lat = std::max(4, n_lat);
  n_lon = std::max(6, n_lon);
  SurfaceData s;
  s.surface_type = "Cortical Surface";
  const double pi = 3.14159265358979323846;

  // North pole vertex 0, interior rings 1..(n_lat-1), south pole last vertex
  s.vertices.push_back(0.0);
  s.vertices.push_back(0.0);
  s.vertices.push_back(radius);
  for (int i = 1; i < n_lat; ++i) {
    const double phi = pi * static_cast<double>(i) / static_cast<double>(n_lat);
    for (int j = 0; j < n_lon; ++j) {
      const double theta = 2.0 * pi * static_cast<double>(j) / static_cast<double>(n_lon);
      s.vertices.push_back(radius * std::sin(phi) * std::cos(theta));
      s.vertices.push_back(radius * std::sin(phi) * std::sin(theta));
      s.vertices.push_back(radius * std::cos(phi));
    }
  }
  const int64_t south = static_cast<int64_t>(s.vertices.size() / 3);
  s.vertices.push_back(0.0);
  s.vertices.push_back(0.0);
  s.vertices.push_back(-radius);

  // Top cap
  for (int j = 0; j < n_lon; ++j) {
    const int64_t a = 1 + j;
    const int64_t b = 1 + (j + 1) % n_lon;
    s.triangles.push_back(0);
    s.triangles.push_back(a);
    s.triangles.push_back(b);
  }
  // Middle bands
  for (int i = 0; i < n_lat - 2; ++i) {
    const int64_t r0 = 1 + i * n_lon;
    const int64_t r1 = 1 + (i + 1) * n_lon;
    for (int j = 0; j < n_lon; ++j) {
      const int jn = (j + 1) % n_lon;
      const int64_t v00 = r0 + j;
      const int64_t v01 = r0 + jn;
      const int64_t v10 = r1 + j;
      const int64_t v11 = r1 + jn;
      s.triangles.push_back(v00);
      s.triangles.push_back(v10);
      s.triangles.push_back(v01);
      s.triangles.push_back(v01);
      s.triangles.push_back(v10);
      s.triangles.push_back(v11);
    }
  }
  // Bottom cap
  const int64_t last_ring = 1 + (n_lat - 2) * n_lon;
  for (int j = 0; j < n_lon; ++j) {
    const int64_t a = last_ring + j;
    const int64_t b = last_ring + (j + 1) % n_lon;
    s.triangles.push_back(a);
    s.triangles.push_back(south);
    s.triangles.push_back(b);
  }
  s.title = "SyntheticSphere";
  s.configure();
  return s;
}

// ---------------------------------------------------------------------------
// RegionMapping, Sensors, Projection, MRI, Tracts, TimeSeries
// ---------------------------------------------------------------------------

bool RegionMappingData::validate(std::string* err) const {
  if (array_data.empty()) {
    if (err) *err = "RegionMapping array_data is empty.";
    return false;
  }
  for (int64_t v : array_data) {
    if (v < 0) {
      if (err) *err = "RegionMapping contains negative region index.";
      return false;
    }
  }
  return true;
}

std::vector<TraitAttr> RegionMappingData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "length";
    t.label = "Vertex Count";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(array_data.size()); };
    traits.push_back(std::move(t));
  }
  return traits;
}

void SensorsData::configure() {
  number_of_sensors = static_cast<int64_t>(locations.size() / 3);
  const size_t ns = static_cast<size_t>(std::max<int64_t>(0, number_of_sensors));
  if (labels.size() != ns) {
    const size_t old_sz = labels.size();
    labels.resize(ns);
    const std::string pfx = (sensors_type == "MEG") ? "MEG" :
                            (sensors_type == "INTERNAL") ? "SEEG" : "EEG";
    for (size_t i = old_sz; i < ns; ++i) {
      labels[i] = pfx + std::to_string(i + 1);
    }
  }
  if (usable.size() != ns) usable.assign(ns, 1);
  if (has_orientation && orientations.size() != ns * 3) {
    orientations.resize(ns * 3, 0.0);
  }
  if (title.empty()) {
    title = type_name() + " (" + std::to_string(ns) + ")";
  }
}

bool SensorsData::validate(std::string* err) const {
  size_t expected = 0;
  if (number_of_sensors <= 0 ||
      !checked_mul_size(static_cast<size_t>(number_of_sensors), 3, expected) ||
      locations.size() != expected) {
    if (err) *err = "Sensors locations must be non-empty Sx3.";
    return false;
  }
  if (!is_finite_vec(locations) || !is_finite_vec(orientations)) {
    if (err) *err = "Sensors locations/orientations contain non-finite coordinates.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> SensorsData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "sensors_type";
    t.label = "Modality";
    t.type = AttrType::Enum;
    t.choices = {"EEG", "MEG", "INTERNAL"};
    t.get_str = [this]() { return sensors_type; };
    t.set_str = [this](const std::string& v) { sensors_type = v; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "number_of_sensors";
    t.label = "Sensors";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(number_of_sensors); };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool ProjectionMatrixData::validate(std::string* err) const {
  size_t expected = 0;
  if (n_sensors <= 0 || n_sources <= 0 ||
      !checked_mul_size(static_cast<size_t>(n_sensors), static_cast<size_t>(n_sources), expected) ||
      projection_data.size() != expected) {
    if (err) *err = "ProjectionMatrix shape mismatch.";
    return false;
  }
  if (!is_finite_vec(projection_data)) {
    if (err) *err = "ProjectionMatrix contains non-finite values.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> ProjectionMatrixData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_sensors";
    t.label = "Sensors";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_sensors); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "n_sources";
    t.label = "Sources";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_sources); };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool VolumeMriData::validate(std::string* err) const {
  if (dim_x <= 0 || dim_y <= 0 || dim_z <= 0 || dim_t <= 0) {
    if (err) *err = "Volume dimensions must be positive.";
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(origin[static_cast<size_t>(i)]) ||
        !std::isfinite(voxel_size[static_cast<size_t>(i)]) ||
        voxel_size[static_cast<size_t>(i)] <= 0.0) {
      if (err) *err = "Volume origin/voxel_size must be finite and positive.";
      return false;
    }
  }
  size_t total = 1;
  if (!checked_mul_size(total, static_cast<size_t>(dim_x), total) ||
      !checked_mul_size(total, static_cast<size_t>(dim_y), total) ||
      !checked_mul_size(total, static_cast<size_t>(dim_z), total) ||
      !checked_mul_size(total, static_cast<size_t>(dim_t), total) ||
      voxels.size() != total) {
    if (err) *err = "Volume voxel count does not match dimensions.";
    return false;
  }
  if (!is_finite_vec(voxels)) {
    if (err) *err = "Volume voxels contain non-finite values.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> VolumeMriData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "weighting";
    t.label = "MRI Weighting";
    t.type = AttrType::String;
    t.get_str = [this]() { return weighting; };
    t.set_str = [this](const std::string& v) { weighting = v; };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool TractsData::validate(std::string* err) const {
  if (vertices.empty() || vertices.size() % 3 != 0 || tract_start_idx.empty()) {
    if (err) *err = "Tracts must have Nx3 vertices and non-empty tract_start_idx.";
    return false;
  }
  if (!is_finite_vec(vertices)) {
    if (err) *err = "Tracts vertices contain non-finite coordinates.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> TractsData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_tracts";
    t.label = "Fiber Tracts";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() {
      return tract_start_idx.size() > 0 ? static_cast<double>(tract_start_idx.size() - 1)
                                        : 0.0;
    };
    traits.push_back(std::move(t));
  }
  return traits;
}

std::string TimeSeriesData::h5_written_by() const {
  if (time_series_type == "TimeSeriesRegion")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesRegionH5";
  if (time_series_type == "TimeSeriesEEG")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesEEGH5";
  if (time_series_type == "TimeSeriesMEG")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesMEGH5";
  if (time_series_type == "TimeSeriesSEEG")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesSEEGH5";
  if (time_series_type == "TimeSeriesSurface")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesSurfaceH5";
  if (time_series_type == "TimeSeriesVolume")
    return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesVolumeH5";
  return "tvb.adapters.datatypes.h5.time_series_h5.TimeSeriesH5";
}

std::string TimeSeriesData::db_index_class() const {
  if (time_series_type == "TimeSeriesRegion") return "TimeSeriesRegionIndex";
  if (time_series_type == "TimeSeriesEEG") return "TimeSeriesEEGIndex";
  if (time_series_type == "TimeSeriesMEG") return "TimeSeriesMEGIndex";
  if (time_series_type == "TimeSeriesSEEG") return "TimeSeriesSEEGIndex";
  if (time_series_type == "TimeSeriesSurface") return "TimeSeriesSurfaceIndex";
  if (time_series_type == "TimeSeriesVolume") return "TimeSeriesVolumeIndex";
  return "TimeSeriesIndex";
}

void TimeSeriesData::configure() {
  for (int i = 1; i < 4; ++i) {
    if (shape[i] <= 0) shape[i] = 1;
  }
  if (shape[0] <= 0 && !data.empty()) {
    size_t denom = 1;
    if (checked_mul_size(denom, static_cast<size_t>(shape[1]), denom) &&
        checked_mul_size(denom, static_cast<size_t>(shape[2]), denom) &&
        checked_mul_size(denom, static_cast<size_t>(shape[3]), denom) &&
        denom > 0) {
      shape[0] = static_cast<int64_t>(data.size() / denom);
    }
  }
  if (!std::isfinite(sample_period) || sample_period <= 0.0) sample_period = 1.0;
  if (!std::isfinite(start_time)) start_time = 0.0;
  if (time.size() != static_cast<size_t>(std::max<int64_t>(0, shape[0]))) {
    time.resize(static_cast<size_t>(std::max<int64_t>(0, shape[0])));
    for (int64_t t = 0; t < shape[0]; ++t) {
      time[static_cast<size_t>(t)] = start_time + static_cast<double>(t) * sample_period;
    }
  }
  if (labels_ordering.size() != 4) {
    if (time_series_type == "TimeSeriesEEG" || time_series_type == "TimeSeriesMEG" ||
        time_series_type == "TimeSeriesSEEG") {
      labels_ordering = {"Time", "1", "Sensor", "1"};
    } else if (time_series_type == "TimeSeriesSurface") {
      labels_ordering = {"Time", "State Variable", "Vertex", "Mode"};
    } else {
      labels_ordering = {"Time", "State Variable", "Region", "Mode"};
    }
  }
  if (title.empty()) {
    title = time_series_type + " [" + std::to_string(shape[0]) + "x" +
            std::to_string(shape[1]) + "x" + std::to_string(shape[2]) + "]";
  }
}

bool TimeSeriesData::validate(std::string* err) const {
  if (shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0) {
    if (err) *err = "TimeSeries shape dimensions must be positive.";
    return false;
  }
  size_t expected = 1;
  if (!checked_mul_size(expected, static_cast<size_t>(shape[0]), expected) ||
      !checked_mul_size(expected, static_cast<size_t>(shape[1]), expected) ||
      !checked_mul_size(expected, static_cast<size_t>(shape[2]), expected) ||
      !checked_mul_size(expected, static_cast<size_t>(shape[3]), expected) ||
      data.size() != expected) {
    if (err) *err = "TimeSeries data size does not match 4D shape.";
    return false;
  }
  if (!std::isfinite(sample_period) || sample_period <= 0.0 || !std::isfinite(start_time)) {
    if (err) *err = "TimeSeries sample_period/start_time must be finite and positive.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> TimeSeriesData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "sample_period";
    t.label = "Sample Period (ms)";
    t.type = AttrType::Float;
    t.is_final = true;
    t.get_num = [this]() { return sample_period; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "n_samples";
    t.label = "Time Samples";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(shape[0]); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "n_channels";
    t.label = "Spatial Channels";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(shape[2]); };
    traits.push_back(std::move(t));
  }
  return traits;
}

// ---------------------------------------------------------------------------
// 3. Mosaic Network & Multi-Rate Configuration
// ---------------------------------------------------------------------------

void SubnetworkConfig::apply_model_defaults(const std::string& new_model) {
  const auto* cat = find_model_catalog_entry(new_model);
  if (!cat) {
    model_name = new_model;
    return;
  }
  model_name = cat->name;
  model_params.clear();
  for (const auto& p : cat->params) {
    model_params[p.name] = p.default_val;
  }
}

MosaicConfigData MosaicConfigData::make_default_for_connectivity(
    const ConnectivityData& conn, const std::string& model_name) {
  MosaicConfigData m;
  m.connectivity_gid = conn.gid;
  m.conduction_speed = std::isfinite(conn.speed) ? std::max(0.1, conn.speed) : 4.0;
  m.simulation_length_ms = 1000.0;
  m.title = "Mosaic (" + model_name + ")";

  SubnetworkConfig sn;
  sn.name = "Subnetwork_0";
  sn.dt = 0.5;
  sn.integrator = tvb::ir::IntegratorKind::HeunStochastic;
  sn.noise_nsig = 0.001;
  sn.apply_model_defaults(model_name);
  sn.node_indices.resize(static_cast<size_t>(std::max<int64_t>(0, conn.number_of_regions)));
  std::iota(sn.node_indices.begin(), sn.node_indices.end(), 0);
  m.subnets.push_back(std::move(sn));

  MonitorConfig mon;
  mon.kind = tvb::ir::MonitorKind::TemporalAverage;
  mon.period = 5.0;
  mon.voi_indices = {0};
  m.monitors.push_back(std::move(mon));
  return m;
}

bool MosaicConfigData::validate_partition(int64_t n_regions, std::string* err) const {
  if (n_regions <= 0) {
    if (err) *err = "Connectivity has zero regions.";
    return false;
  }
  if (subnets.empty()) {
    if (err) *err = "Mosaic must contain at least one subnetwork.";
    return false;
  }
  std::vector<int> seen(static_cast<size_t>(n_regions), 0);
  for (size_t s = 0; s < subnets.size(); ++s) {
    if (subnets[s].node_indices.empty()) {
      if (err) {
        *err = "Subnetwork '" + subnets[s].name + "' has no assigned nodes.";
      }
      return false;
    }
    for (int32_t idx : subnets[s].node_indices) {
      if (idx < 0 || idx >= n_regions) {
        if (err) *err = "Subnetwork node index out of Connectivity range.";
        return false;
      }
      if (seen[static_cast<size_t>(idx)] != 0) {
        if (err) {
          *err = "Node " + std::to_string(idx) + " assigned to multiple subnetworks.";
        }
        return false;
      }
      seen[static_cast<size_t>(idx)] = 1;
    }
  }
  for (int64_t i = 0; i < n_regions; ++i) {
    if (seen[static_cast<size_t>(i)] == 0) {
      if (err) *err = "Region " + std::to_string(i) + " is unassigned to any subnetwork.";
      return false;
    }
  }
  return true;
}

bool MosaicConfigData::validate(std::string* err) const {
  if (subnets.empty()) {
    if (err) *err = "Mosaic has no subnetworks.";
    return false;
  }
  if (!std::isfinite(conduction_speed) || conduction_speed <= 0.0) {
    if (err) *err = "Conduction speed must be finite and > 0.";
    return false;
  }
  if (!std::isfinite(simulation_length_ms) || simulation_length_ms <= 0.0) {
    if (err) *err = "Simulation length must be finite and > 0 ms.";
    return false;
  }
  double master_dt = 1e9;
  const auto& reg = tvb::ir::ModelRegistry::instance();
  for (const auto& sn : subnets) {
    if (!std::isfinite(sn.dt) || sn.dt <= 0.0) {
      if (err) *err = "Subnetwork dt must be finite and > 0.";
      return false;
    }
    if (!std::isfinite(sn.noise_nsig) || sn.noise_nsig < 0.0 ||
        !std::isfinite(sn.ntau) || sn.ntau < 0.0 ||
        !std::isfinite(sn.intra_a) || !std::isfinite(sn.intra_b) || !std::isfinite(sn.intra_scale)) {
      if (err) *err = "Subnetwork noise/coupling parameters must be finite.";
      return false;
    }
    for (const auto& [k, v] : sn.model_params) {
      if (!std::isfinite(v)) {
        if (err) *err = "Subnetwork model parameter '" + k + "' is non-finite.";
        return false;
      }
    }
    if (!find_model_catalog_entry(sn.model_name)) {
      if (err) *err = "Unknown neural mass model: " + sn.model_name;
      return false;
    }
    const auto* info = reg.find_by_name(sn.model_name);
    if (!info || info->n_cvar <= 0) {
      if (err) *err = "Neural mass model '" + sn.model_name + "' has no coupling variables (n_cvar <= 0).";
      return false;
    }
    master_dt = std::min(master_dt, sn.dt);
  }
  for (const auto& sn : subnets) {
    if (!is_multiple_of(sn.dt, master_dt)) {
      if (err) *err = "Subnetwork dt (" + std::to_string(sn.dt) +
                      ") must be an integer multiple of master dt (" +
                      std::to_string(master_dt) + ").";
      return false;
    }
  }
  for (const auto& proj : inter_projections) {
    if (proj.src_subnet < 0 || proj.src_subnet >= static_cast<int>(subnets.size()) ||
        proj.tgt_subnet < 0 || proj.tgt_subnet >= static_cast<int>(subnets.size())) {
      if (err) *err = "Inter-projection references invalid subnetwork index.";
      return false;
    }
    if (!std::isfinite(proj.coupling_a) || !std::isfinite(proj.coupling_b) || !std::isfinite(proj.scale)) {
      if (err) *err = "Inter-projection coupling parameters must be finite.";
      return false;
    }
  }
  for (const auto& m : monitors) {
    if (!std::isfinite(m.period) || m.period <= 0.0 ||
        !std::isfinite(m.bw_drive_baseline) || !std::isfinite(m.bw_drive_scale)) {
      if (err) *err = "Monitor parameters must be finite and period > 0.";
      return false;
    }
    if (m.is_local && (m.subnet_idx < 0 || m.subnet_idx >= static_cast<int>(subnets.size()))) {
      if (err) *err = "Local monitor references invalid subnetwork index.";
      return false;
    }
    const double base_dt = m.is_local
        ? subnets[static_cast<size_t>(m.subnet_idx)].dt
        : master_dt;
    if (m.kind != tvb::ir::MonitorKind::Raw && !is_multiple_of(m.period, base_dt)) {
      if (err) *err = "Monitor period (" + std::to_string(m.period) +
                      ") must be an integer multiple of clock dt (" +
                      std::to_string(base_dt) + ").";
      return false;
    }
    if (m.kind == tvb::ir::MonitorKind::BalloonWindkessel) {
      if (!is_multiple_of(10.0, base_dt)) {
        if (err) *err = "BalloonWindkessel requires clock dt to divide 10.0 ms.";
        return false;
      }
      if (!is_multiple_of(m.period, 10.0)) {
        if (err) *err = "BalloonWindkessel period must be an integer multiple of 10.0 ms.";
        return false;
      }
      if (m.voi_indices.size() > 1) {
        if (err) *err = "BalloonWindkessel supports at most 1 VOI.";
        return false;
      }
    }
  }
  return true;
}

std::vector<TraitAttr> MosaicConfigData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "conduction_speed";
    t.label = "Conduction Speed (mm/ms)";
    t.type = AttrType::Float;
    t.domain = Range{0.1, 100.0, 0.5, true};
    t.get_num = [this]() { return conduction_speed; };
    t.set_num = [this](double v) { conduction_speed = std::max(0.05, v); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "simulation_length_ms";
    t.label = "Simulation Length (ms)";
    t.type = AttrType::Float;
    t.domain = Range{10.0, 600000.0, 100.0, true};
    t.get_num = [this]() { return simulation_length_ms; };
    t.set_num = [this](double v) { simulation_length_ms = std::max(1.0, v); };
    traits.push_back(std::move(t));
  }
  return traits;
}

std::vector<SweepTargetInfo> MosaicConfigData::available_sweep_params() const {
  std::vector<SweepTargetInfo> out;
  const auto& reg = tvb::ir::ModelRegistry::instance();

  for (size_t s = 0; s < subnets.size(); ++s) {
    const auto& sn = subnets[s];
    const auto* cat = find_model_catalog_entry(sn.model_name);
    const auto* info = reg.find_by_name(sn.model_name);
    const int si = static_cast<int>(s);

    // Intra coupling params
    {
      SweepTargetInfo st;
      st.key = "s" + std::to_string(si) + ".intra.a";
      st.description = sn.name + " Intra Coupling a (G)";
      st.default_val = sn.intra_a;
      st.domain = Range{0.0, 2.0, 0.02, true};
      st.target = tvb::ir::OverrideTarget::CouplingParam;
      st.target_idx = si;
      st.param_idx = 0;
      out.push_back(std::move(st));
    }
    {
      SweepTargetInfo st;
      st.key = "s" + std::to_string(si) + ".intra.scale";
      st.description = sn.name + " Intra Coupling Scale";
      st.default_val = sn.intra_scale;
      st.domain = Range{0.0, 5.0, 0.1, true};
      st.target = tvb::ir::OverrideTarget::CouplingScale;
      st.target_idx = si;
      st.param_idx = 0;
      out.push_back(std::move(st));
    }
    {
      SweepTargetInfo st;
      st.key = "s" + std::to_string(si) + ".noise.nsig";
      st.description = sn.name + " Noise Amplitude (nsig)";
      st.default_val = sn.noise_nsig;
      st.domain = Range{0.0, 0.2, 0.002, true};
      st.target = tvb::ir::OverrideTarget::SubnetNsig;
      st.target_idx = si;
      st.param_idx = 0;
      out.push_back(std::move(st));
    }
    if (sn.stim_enabled) {
      SweepTargetInfo st;
      st.key = "s" + std::to_string(si) + ".stim.scale";
      st.description = sn.name + " Stimulus Scale";
      st.default_val = 1.0;
      st.domain = Range{0.0, 10.0, 0.25, true};
      st.target = tvb::ir::OverrideTarget::StimScale;
      st.target_idx = si;
      st.param_idx = 0;
      st.stim_idx = 0;
      out.push_back(std::move(st));
    }
    if (cat && info) {
      for (int p = 0; p < static_cast<int>(info->parm_names.size()); ++p) {
        const std::string& pname = info->parm_names[static_cast<size_t>(p)];
        double defv = 0.0;
        Range rng{0.0, 1.0, 0.01, true};
        for (const auto& mp : cat->params) {
          if (mp.name == pname) {
            defv = mp.default_val;
            rng = Range{mp.lo, mp.hi, mp.step, true};
            break;
          }
        }
        auto it = sn.model_params.find(pname);
        if (it != sn.model_params.end()) defv = it->second;

        SweepTargetInfo st;
        st.key = "s" + std::to_string(si) + ".param." + pname;
        st.description = sn.name + " " + pname;
        st.default_val = defv;
        st.domain = rng;
        st.target = tvb::ir::OverrideTarget::SubnetParam;
        st.target_idx = si;
        st.param_idx = p;
        out.push_back(std::move(st));
      }
    }
  }

  const int n_intra = static_cast<int>(subnets.size());
  for (size_t e = 0; e < inter_projections.size(); ++e) {
    const int pi = n_intra + static_cast<int>(e);
    const auto& ip = inter_projections[e];
    {
      SweepTargetInfo st;
      st.key = "proj" + std::to_string(e) + ".coupling.a";
      st.description = ip.name + " Coupling a";
      st.default_val = ip.coupling_a;
      st.domain = Range{0.0, 2.0, 0.02, true};
      st.target = tvb::ir::OverrideTarget::CouplingParam;
      st.target_idx = pi;
      st.param_idx = 0;
      out.push_back(std::move(st));
    }
    {
      SweepTargetInfo st;
      st.key = "proj" + std::to_string(e) + ".coupling.scale";
      st.description = ip.name + " Scale";
      st.default_val = ip.scale;
      st.domain = Range{0.0, 5.0, 0.1, true};
      st.target = tvb::ir::OverrideTarget::CouplingScale;
      st.target_idx = pi;
      st.param_idx = 0;
      out.push_back(std::move(st));
    }
  }
  return out;
}

std::optional<LoweredMosaicIR> MosaicConfigData::lower_to_ir(
    const ConnectivityData& conn,
    const SurfaceData* /*surf*/,
    const RegionMappingData* rm,
    const ProjectionMatrixData* proj,
    const SensorsData* sensors,
    std::string* err) const {
  if (!conn.validate(err)) return std::nullopt;
  if (proj && !proj->validate(err)) return std::nullopt;
  if (!validate(err)) return std::nullopt;
  if (!validate_partition(conn.number_of_regions, err)) return std::nullopt;

  const size_t n_regions = static_cast<size_t>(conn.number_of_regions);
  const auto& reg = tvb::ir::ModelRegistry::instance();
  LoweredMosaicIR lowered;
  lowered.net.coupling_schedule = coupling_schedule;

  double min_dt = 1e9;
  for (size_t s = 0; s < subnets.size(); ++s) {
    min_dt = std::min(min_dt, subnets[s].dt);
  }
  lowered.master_dt = min_dt;
  lowered.total_steps = std::max(1, static_cast<int>(std::llround(simulation_length_ms / min_dt)));

  for (size_t s = 0; s < subnets.size(); ++s) {
    const auto& cfg = subnets[s];
    const auto* info = reg.find_by_name(cfg.model_name);
    const auto* cat = find_model_catalog_entry(cfg.model_name);
    if (!info || !cat) {
      if (err) *err = "Model not registered in IR: " + cfg.model_name;
      return std::nullopt;
    }

    tvb::ir::SubnetSpec sn;
    sn.name = sanitize_identifier(cfg.name, static_cast<int>(s));
    sn.model_name = cfg.model_name;
    sn.n_nodes = static_cast<int>(cfg.node_indices.size());
    sn.n_modes = info->n_modes;
    sn.dt = cfg.dt;
    sn.integrator = cfg.integrator;
    // Carry the local->global region mapping so global monitors gather
    // outputs in connectivity order (plan_monitors strict permutation check).
    sn.node_indices = cfg.node_indices;

    if (cfg.noise_nsig > 0.0 ||
        cfg.integrator == tvb::ir::IntegratorKind::EulerStochastic ||
        cfg.integrator == tvb::ir::IntegratorKind::HeunStochastic ||
        cfg.integrator == tvb::ir::IntegratorKind::IdentityStochastic) {
      sn.noise.kind = tvb::ir::NoiseKind::Additive;
      sn.noise.rng_kind = rng_kind;
      sn.noise.seed = seed + static_cast<uint64_t>(s * 101u);
      sn.noise.ntau = cfg.ntau;
      sn.noise.nsig = {static_cast<float>(cfg.noise_nsig)};
    }

    // Support uniform (n_parm) or heterogeneous per-node (n_nodes * n_parm) parameters.
    const bool has_regional = !cfg.regional_model_params.empty() && sn.n_nodes > 0;
    const size_t n_parm = info->parm_names.size();
    sn.params.resize(has_regional ? static_cast<size_t>(sn.n_nodes) * n_parm : n_parm, 0.0f);
    for (size_t p = 0; p < n_parm; ++p) {
      const std::string& pname = info->parm_names[p];
      double val = 0.0;
      for (const auto& mp : cat->params) {
        if (mp.name == pname) {
          val = mp.default_val;
          break;
        }
      }
      auto it = cfg.model_params.find(pname);
      if (it != cfg.model_params.end()) val = it->second;
      if (!has_regional) {
        sn.params[p] = static_cast<float>(val);
      } else {
        auto rit = cfg.regional_model_params.find(pname);
        const bool use_vec =
            (rit != cfg.regional_model_params.end() &&
             rit->second.size() == static_cast<size_t>(sn.n_nodes));
        for (int n = 0; n < sn.n_nodes; ++n) {
          const double nv = use_vec ? rit->second[static_cast<size_t>(n)] : val;
          sn.params[static_cast<size_t>(n) * n_parm + p] = static_cast<float>(nv);
        }
      }
    }

    if (info->derived_size > 0 &&
        static_cast<int>(cat->default_derived.size()) == info->derived_size) {
      sn.derived_data = cat->default_derived;
    }
    // Recompute pure-C++ derived tables for ReducedSet* and EpileptorCodim3* models.
    if (info->derived_kind != tvb::ir::DerivedKind::None) {
      std::vector<float> recomputed;
      if (tvb::models::compute_reduced_set_derived(
              info->id, sn.n_modes, sn.params.data(), sn.params.size(),
              tvb::models::kDefaultReducedSetNu, tvb::models::kDefaultReducedSetNv,
              /*corrected_d_p=*/true, recomputed) &&
          static_cast<int>(recomputed.size()) == info->derived_size) {
        sn.derived_data = std::move(recomputed);
      }
    }
    if (info->name == "EpileptorCodim3" || info->name == "EpileptorCodim3SlowMod") {
      tvb::models::configure_codim3_arc_params(
          info->name, info->id, sn.params.data(), sn.params.size());
    }

    if (cfg.stim_enabled) {
      tvb::ir::StimSpec st;
      st.target = tvb::ir::StimTarget::CouplingSlot;
      st.target_indices = {0};
      st.spatial_weights.assign(static_cast<size_t>(sn.n_nodes), 0.0f);
      if (cfg.stim_local_nodes.empty()) {
        std::fill(st.spatial_weights.begin(), st.spatial_weights.end(), 1.0f);
      } else {
        for (int32_t ln : cfg.stim_local_nodes) {
          if (ln >= 0 && ln < sn.n_nodes) {
            st.spatial_weights[static_cast<size_t>(ln)] = 1.0f;
          }
        }
      }
      st.use_analytic_temporal = true;
      st.temporal_eq.kind = cfg.stim_eq_kind;
      st.temporal_eq.params.fill(0.0);
      if (cfg.stim_eq_kind == tvb::ir::EquationKind::PulseTrain) {
        st.temporal_eq.params[0] = std::max(1.0, cfg.stim_period);
        st.temporal_eq.params[1] = std::max(0.1, cfg.stim_duration);
        st.temporal_eq.params[2] = cfg.stim_amp;
        st.temporal_eq.params[3] = cfg.stim_onset;
      } else if (cfg.stim_eq_kind == tvb::ir::EquationKind::Gaussian) {
        st.temporal_eq.params[0] = cfg.stim_amp;
        st.temporal_eq.params[1] = std::max(0.5, cfg.stim_sigma);
        st.temporal_eq.params[2] = cfg.stim_onset;
        st.temporal_eq.params[3] = 0.0;
      } else if (cfg.stim_eq_kind == tvb::ir::EquationKind::DoubleGaussian) {
        st.temporal_eq.params[0] = cfg.stim_amp;
        st.temporal_eq.params[1] = std::max(0.5, cfg.stim_sigma);
        st.temporal_eq.params[2] = cfg.stim_onset;
        st.temporal_eq.params[3] = cfg.stim_amp2;
        st.temporal_eq.params[4] = std::max(1.0, 2.2 * cfg.stim_sigma);
        st.temporal_eq.params[5] = cfg.stim_onset;
      } else if (cfg.stim_eq_kind == tvb::ir::EquationKind::Alpha) {
        const double alpha_r = std::clamp(1.0 / std::max(0.5, cfg.stim_sigma), 1e-3, 5.0);
        double beta_r = std::clamp(cfg.stim_amp2 > 0.0 ? cfg.stim_amp2 : 0.2, 1e-3, 10.0);
        if (std::abs(beta_r - alpha_r) < 1e-3) beta_r = alpha_r + 0.05;
        st.temporal_eq.params[0] = cfg.stim_onset;
        st.temporal_eq.params[1] = alpha_r;
        st.temporal_eq.params[2] = beta_r;
        for (float& w : st.spatial_weights) {
          w *= static_cast<float>(cfg.stim_amp);
        }
      } else {
        st.temporal_eq.params[0] = cfg.stim_amp;
        st.temporal_eq.params[1] = cfg.stim_freq;
      }
      st.stim_dt = cfg.dt;
      st.stim_t0 = 0.0;
      sn.stimuli.push_back(std::move(st));
    }

    lowered.subnet_names.push_back(cfg.name);
    lowered.net.subnets.push_back(std::move(sn));
  }

  // Ensure uniform VOI count across subnetworks when any Global monitor is attached
  // to a heterogeneous multi-model Mosaic network.
  bool has_global_mon = false;
  for (const auto& mc : monitors) {
    if (!mc.is_local) {
      has_global_mon = true;
      break;
    }
  }
  if (has_global_mon && lowered.net.subnets.size() > 1) {
    int first_n_svar = -1;
    bool heterogeneous = false;
    for (const auto& cfg : subnets) {
      const auto* info = reg.find_by_name(cfg.model_name);
      const int ns = info ? info->n_svar : 1;
      if (first_n_svar < 0) first_n_svar = ns;
      else if (ns != first_n_svar) heterogeneous = true;
    }
    if (heterogeneous) {
      for (size_t s = 0; s < subnets.size(); ++s) {
        const auto& cfg = subnets[s];
        const auto* cat = find_model_catalog_entry(cfg.model_name);
        if (cfg.model_name == "JansenRit" || cfg.model_name == "ZetterbergJansen") {
          lowered.net.subnets[s].voi_specs = {
              tvb::ir::VoiTerm{tvb::ir::VoiOp::Diff, 1, 2}};
        } else {
          const int c0 = (cat && !cat->cvar_indices.empty()) ? cat->cvar_indices[0] : 0;
          lowered.net.subnets[s].voi_specs = {
              tvb::ir::VoiTerm{tvb::ir::VoiOp::Select, c0, 0}};
        }
      }
    }
  }

  auto build_csr_projection = [&](int src_sub, int tgt_sub,
                                  int src_cvar, int tgt_cvar,
                                  tvb::ir::CouplingKind ckind,
                                  double ca, double cb, double cscale) {
    const auto* src_info = reg.find_by_name(subnets[static_cast<size_t>(src_sub)].model_name);
    const auto* tgt_info = reg.find_by_name(subnets[static_cast<size_t>(tgt_sub)].model_name);
    if (!src_info || !tgt_info || tgt_info->n_cvar <= 0) return;

    const auto& src_nodes = subnets[static_cast<size_t>(src_sub)].node_indices;
    const auto& tgt_nodes = subnets[static_cast<size_t>(tgt_sub)].node_indices;
    const double src_dt = subnets[static_cast<size_t>(src_sub)].dt;

    tvb::ir::ProjectionSpec p;
    p.src_subnet = src_sub;
    p.tgt_subnet = tgt_sub;
    p.cv = static_cast<float>(std::max(1e-3, conduction_speed));
    p.coupling_kind = ckind;
    p.coupling_params = default_coupling_params(ckind, ca, cb);

    std::vector<int> src_cvars;
    if (ckind == tvb::ir::CouplingKind::SigmoidalJansenRit ||
        ckind == tvb::ir::CouplingKind::SigmoidalJansenRitLegacy) {
      const auto* cat = find_model_catalog_entry(subnets[static_cast<size_t>(src_sub)].model_name);
      if (cat && !cat->cvar_indices.empty()) src_cvars = cat->cvar_indices;
    }
    if (src_cvars.empty()) {
      const auto* cat = find_model_catalog_entry(subnets[static_cast<size_t>(src_sub)].model_name);
      const int fallback_cv = (cat && !cat->cvar_indices.empty()) ? cat->cvar_indices[0] : 0;
      src_cvars = {src_cvar >= 0 && src_cvar < src_info->n_svar ? src_cvar : fallback_cv};
    }
    const int clamped_tgt_cvar = std::clamp(tgt_cvar, 0, tgt_info->n_cvar - 1);
    p.channels = {tvb::ir::ChannelSpec{src_cvars, clamped_tgt_cvar, static_cast<float>(cscale), 0}};

    p.indptr.resize(tgt_nodes.size() + 1, 0);
    for (size_t lr_tgt = 0; lr_tgt < tgt_nodes.size(); ++lr_tgt) {
      const size_t g_tgt = static_cast<size_t>(tgt_nodes[lr_tgt]);
      for (size_t lr_src = 0; lr_src < src_nodes.size(); ++lr_src) {
        const size_t g_src = static_cast<size_t>(src_nodes[lr_src]);
        const double w = conn.weights[g_tgt * n_regions + g_src];
        if (std::fabs(w) <= 0.0) continue;
        const double dist = conn.tract_lengths[g_tgt * n_regions + g_src];
        int idelay = 0;
        if (enable_delays && conduction_speed > 0.0) {
          const double raw_delay = (dist / conduction_speed) / src_dt;
          const double clamped_delay = std::isfinite(raw_delay)
                                           ? std::clamp(raw_delay, 0.0, 1000000.0)
                                           : 0.0;
          idelay = static_cast<int>(std::llround(clamped_delay));
        }
        p.indices.push_back(static_cast<int32_t>(lr_src));
        p.weights.push_back(static_cast<float>(w));
        p.lengths.push_back(static_cast<float>(std::max(0.0, dist)));
        p.idelays.push_back(idelay);
      }
      p.indptr[lr_tgt + 1] = static_cast<int32_t>(p.indices.size());
    }
    lowered.net.projections.push_back(std::move(p));
  };

  // Intra-subnet projections (1 per subnetwork, matching sweep target index 0..S-1)
  for (size_t s = 0; s < subnets.size(); ++s) {
    const auto& sn = subnets[s];
    build_csr_projection(static_cast<int>(s), static_cast<int>(s), -1, 0,
                         sn.intra_coupling_kind, sn.intra_a, sn.intra_b, sn.intra_scale);
  }
  // Inter-subnet projections
  for (const auto& ip : inter_projections) {
    build_csr_projection(ip.src_subnet, ip.tgt_subnet, ip.src_cvar, ip.tgt_cvar,
                         ip.coupling_kind, ip.coupling_a, ip.coupling_b, ip.scale);
  }

  try {
    // P1#3: retain the validated compiled artifacts so callers reuse them.
    lowered.compiled_net = tvb::ir::compile_network(lowered.net);
    lowered.mons.reserve(monitors.size());
    for (size_t i = 0; i < monitors.size(); ++i) {
      const auto& mc = monitors[i];
      tvb::ir::MonitorSpec ms;
      ms.kind = mc.kind;
      ms.period = mc.period;
      ms.scope = mc.is_local ? tvb::ir::MonitorScope::Local : tvb::ir::MonitorScope::Global;
      ms.subnet_idx = mc.is_local
          ? std::clamp(mc.subnet_idx, 0, static_cast<int>(subnets.size()) - 1)
          : 0;
      ms.voi_indices = mc.voi_indices;
      if (mc.kind == tvb::ir::MonitorKind::BalloonWindkessel) {
        if (ms.voi_indices.empty()) ms.voi_indices = {0};
        ms.bw_drive_baseline = mc.bw_drive_baseline;
        ms.bw_drive_scale = mc.bw_drive_scale;
      }
      if (mc.kind == tvb::ir::MonitorKind::Bold && ms.hrf_kernel.empty()) {
        if (ms.voi_indices.empty()) ms.voi_indices = {0};
        const double obs_dt = mc.is_local
            ? std::max(1e-6, subnets[static_cast<size_t>(ms.subnet_idx)].dt)
            : std::max(1e-6, lowered.master_dt);
        const int ii = std::max(1, static_cast<int>(std::llround(4.0 / obs_dt)));
        const double dt_hrf_s = (static_cast<double>(ii) * obs_dt) * 1e-3;
        const double hrf_len_s = 20.0;
        const int n_hrf = std::max(1, static_cast<int>(std::llround(hrf_len_s / dt_hrf_s)));
        tvb::ir::EquationSpec hrf_eq;
        hrf_eq.kind = tvb::ir::EquationKind::MixtureOfGammas;
        hrf_eq.params = {6.0, 13.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0};
        ms.hrf_kernel.resize(static_cast<size_t>(n_hrf), 0.0);
        double pos_sum = 0.0;
        for (int k = 0; k < n_hrf; ++k) {
          const double t_sec = static_cast<double>(k) * dt_hrf_s;
          const double v = tvb::ir::eval_equation(hrf_eq, t_sec);
          ms.hrf_kernel[static_cast<size_t>(k)] = std::isfinite(v) ? v : 0.0;
          if (ms.hrf_kernel[static_cast<size_t>(k)] > 0.0) pos_sum += ms.hrf_kernel[static_cast<size_t>(k)];
        }
        if (pos_sum > 1e-12) {
          for (double& v : ms.hrf_kernel) v /= pos_sum;
        }
        // HrfBoldMon::record expects time-reversed circular convolution kernel G[::-1].
        std::reverse(ms.hrf_kernel.begin(), ms.hrf_kernel.end());
        ms.interim_istep = ii;
      }
      if (mc.kind == tvb::ir::MonitorKind::EEG ||
          mc.kind == tvb::ir::MonitorKind::MEG ||
          mc.kind == tvb::ir::MonitorKind::iEEG ||
          mc.kind == tvb::ir::MonitorKind::Projection) {
        const size_t expected_cols = mc.is_local
            ? subnets[static_cast<size_t>(ms.subnet_idx)].node_indices.size()
            : n_regions;
        if (proj && proj->n_sensors > 0 && proj->n_sources > 0) {
          ms.n_sensors = static_cast<int>(proj->n_sensors);
          ms.gain.assign(static_cast<size_t>(proj->n_sensors) * expected_cols, 0.0f);
          if (static_cast<size_t>(proj->n_sources) == expected_cols) {
            for (size_t k = 0; k < proj->projection_data.size(); ++k) {
              ms.gain[k] = static_cast<float>(proj->projection_data[k]);
            }
          } else if (mc.is_local && static_cast<size_t>(proj->n_sources) == n_regions) {
            // Slice global regional leadfield columns belonging to this local subnetwork
            const auto& local_nodes = subnets[static_cast<size_t>(ms.subnet_idx)].node_indices;
            for (size_t s_row = 0; s_row < static_cast<size_t>(proj->n_sensors); ++s_row) {
              for (size_t col = 0; col < local_nodes.size(); ++col) {
                const int32_t g = local_nodes[col];
                if (g >= 0 && static_cast<size_t>(g) < n_regions) {
                  ms.gain[s_row * expected_cols + col] = static_cast<float>(
                      proj->projection_data[s_row * n_regions + static_cast<size_t>(g)]);
                }
              }
            }
          } else if (rm && static_cast<size_t>(proj->n_sources) == rm->array_data.size()) {
            // Map global region index r -> monitor column index (local subnet index when mc.is_local)
            std::vector<int64_t> global_to_col(n_regions, -1);
            if (mc.is_local) {
              const auto& local_nodes = subnets[static_cast<size_t>(ms.subnet_idx)].node_indices;
              for (size_t local_idx = 0; local_idx < local_nodes.size(); ++local_idx) {
                const int32_t g = local_nodes[local_idx];
                if (g >= 0 && static_cast<size_t>(g) < n_regions) {
                  global_to_col[static_cast<size_t>(g)] = static_cast<int64_t>(local_idx);
                }
              }
            } else {
              for (size_t g = 0; g < n_regions; ++g) {
                global_to_col[g] = static_cast<int64_t>(g);
              }
            }
            // Pool surface vertices to cortical regions via RegionMapping
            for (size_t s_row = 0; s_row < static_cast<size_t>(proj->n_sensors); ++s_row) {
              for (size_t v = 0; v < rm->array_data.size(); ++v) {
                const int64_t r = rm->array_data[v];
                if (r >= 0 && static_cast<size_t>(r) < n_regions) {
                  const int64_t col = global_to_col[static_cast<size_t>(r)];
                  if (col >= 0 && static_cast<size_t>(col) < expected_cols) {
                    ms.gain[s_row * expected_cols + static_cast<size_t>(col)] +=
                        static_cast<float>(
                            proj->projection_data[s_row * static_cast<size_t>(proj->n_sources) + v]);
                  }
                }
              }
            }
          } else {
            if (err) *err = "ProjectionMatrix source dimension mismatches region/vertex count.";
            return std::nullopt;
          }
          if (sensors && sensors->number_of_sensors == proj->n_sensors &&
              !sensors->usable.empty()) {
            ms.usable_sensors = sensors->usable;
          }
        } else {
          // Identity fallback projection if none linked
          ms.n_sensors = static_cast<int>(expected_cols);
          ms.gain.assign(expected_cols * expected_cols, 0.0f);
          for (size_t k = 0; k < expected_cols; ++k) ms.gain[k * expected_cols + k] = 1.0f;
        }
      }
      lowered.monitor_labels.push_back(monitor_to_string(mc.kind));
      lowered.mons.push_back(std::move(ms));
    }
    lowered.monitor_plan =
        tvb::ir::plan_monitors(lowered.compiled_net, lowered.mons);
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return std::nullopt;
  }
  return lowered;
}

std::string MosaicConfigData::to_json_spec() const {
  json j;
  j["title"] = title;
  j["gid"] = gid.str();
  j["connectivity_gid"] = connectivity_gid.str();
  j["surface_gid"] = surface_gid.str();
  j["region_mapping_gid"] = region_mapping_gid.str();
  j["conduction_speed"] = conduction_speed;
  j["enable_delays"] = enable_delays;
  j["simulation_length_ms"] = simulation_length_ms;
  j["seed"] = seed;
  j["rng_kind"] = (rng_kind == tvb::ir::RngKind::NumPyMT19937) ? "MT19937" : "Philox4x32";
  j["coupling_schedule"] =
      (coupling_schedule == tvb::ir::CouplingStageMode::PerStage) ? "PerStage" : "OncePerStep";

  j["subnets"] = json::array();
  for (const auto& sn : subnets) {
    json js;
    js["name"] = sn.name;
    js["node_indices"] = sn.node_indices;
    js["is_surface"] = sn.is_surface;
    js["model_name"] = sn.model_name;
    js["model_params"] = sn.model_params;
    if (!sn.regional_model_params.empty()) {
      js["regional_model_params"] = sn.regional_model_params;
    }
    js["integrator"] = integrator_to_string(sn.integrator);
    js["dt"] = sn.dt;
    js["noise_nsig"] = sn.noise_nsig;
    js["ntau"] = sn.ntau;
    js["intra_coupling_kind"] = coupling_to_string(sn.intra_coupling_kind);
    js["intra_a"] = sn.intra_a;
    js["intra_b"] = sn.intra_b;
    js["intra_scale"] = sn.intra_scale;
    js["stim_enabled"] = sn.stim_enabled;
    js["stim_eq_kind"] = eq_to_string(sn.stim_eq_kind);
    js["stim_amp"] = sn.stim_amp;
    js["stim_onset"] = sn.stim_onset;
    js["stim_duration"] = sn.stim_duration;
    js["stim_period"] = sn.stim_period;
    js["stim_freq"] = sn.stim_freq;
    js["stim_sigma"] = sn.stim_sigma;
    js["stim_amp2"] = sn.stim_amp2;
    js["stim_local_nodes"] = sn.stim_local_nodes;
    j["subnets"].push_back(std::move(js));
  }

  j["inter_projections"] = json::array();
  for (const auto& ip : inter_projections) {
    json jp;
    jp["name"] = ip.name;
    jp["src_subnet"] = ip.src_subnet;
    jp["tgt_subnet"] = ip.tgt_subnet;
    jp["src_cvar"] = ip.src_cvar;
    jp["tgt_cvar"] = ip.tgt_cvar;
    jp["coupling_kind"] = coupling_to_string(ip.coupling_kind);
    jp["coupling_a"] = ip.coupling_a;
    jp["coupling_b"] = ip.coupling_b;
    jp["scale"] = ip.scale;
    j["inter_projections"].push_back(std::move(jp));
  }

  j["monitors"] = json::array();
  for (const auto& m : monitors) {
    json jm;
    jm["kind"] = monitor_to_string(m.kind);
    jm["period"] = m.period;
    jm["voi_indices"] = m.voi_indices;
    jm["projection_gid"] = m.projection_gid.str();
    jm["sensors_gid"] = m.sensors_gid.str();
    jm["is_local"] = m.is_local;
    jm["subnet_idx"] = m.subnet_idx;
    jm["bw_drive_baseline"] = m.bw_drive_baseline;
    jm["bw_drive_scale"] = m.bw_drive_scale;
    j["monitors"].push_back(std::move(jm));
  }
  return j.dump(2);
}

MosaicConfigData MosaicConfigData::from_json_spec(const std::string& json_str) {
  MosaicConfigData m;
  json j = json::parse(json_str, nullptr, false);
  if (j.is_discarded() || !j.is_object()) return m;

  try {
    if (j.contains("title") && j["title"].is_string()) m.title = j["title"].get<std::string>();
    if (j.contains("gid") && j["gid"].is_string())
      m.gid = Uuid::from_string(j["gid"].get<std::string>());
    if (j.contains("connectivity_gid") && j["connectivity_gid"].is_string())
      m.connectivity_gid = Uuid::from_string(j["connectivity_gid"].get<std::string>());
    if (j.contains("surface_gid") && j["surface_gid"].is_string())
      m.surface_gid = Uuid::from_string(j["surface_gid"].get<std::string>());
    if (j.contains("region_mapping_gid") && j["region_mapping_gid"].is_string())
      m.region_mapping_gid = Uuid::from_string(j["region_mapping_gid"].get<std::string>());
    if (j.contains("conduction_speed") && j["conduction_speed"].is_number())
      m.conduction_speed = j["conduction_speed"].get<double>();
    if (j.contains("enable_delays") && j["enable_delays"].is_boolean())
      m.enable_delays = j["enable_delays"].get<bool>();
    if (j.contains("simulation_length_ms") && j["simulation_length_ms"].is_number())
      m.simulation_length_ms = j["simulation_length_ms"].get<double>();
    if (j.contains("seed") && j["seed"].is_number_unsigned())
      m.seed = j["seed"].get<uint64_t>();
    if (j.contains("rng_kind") && j["rng_kind"].is_string() && j["rng_kind"].get<std::string>() == "MT19937")
      m.rng_kind = tvb::ir::RngKind::NumPyMT19937;
    if (j.contains("coupling_schedule") && j["coupling_schedule"].is_string() &&
        j["coupling_schedule"].get<std::string>() == "PerStage")
      m.coupling_schedule = tvb::ir::CouplingStageMode::PerStage;

    if (j.contains("subnets") && j["subnets"].is_array()) {
      for (const auto& js : j["subnets"]) {
        if (!js.is_object()) continue;
        SubnetworkConfig sn;
        sn.name = js.value("name", "Subnetwork");
        if (js.contains("node_indices") && js["node_indices"].is_array())
          sn.node_indices = js["node_indices"].get<std::vector<int32_t>>();
        sn.is_surface = js.value("is_surface", false);
        sn.model_name = js.value("model_name", "Generic2dOscillator");
        if (js.contains("model_params") && js["model_params"].is_object()) {
          for (auto it = js["model_params"].begin(); it != js["model_params"].end(); ++it) {
            if (it.value().is_number()) sn.model_params[it.key()] = it.value().get<double>();
          }
        }
        if (js.contains("regional_model_params") && js["regional_model_params"].is_object()) {
          for (auto it = js["regional_model_params"].begin(); it != js["regional_model_params"].end(); ++it) {
            if (it.value().is_array()) {
              sn.regional_model_params[it.key()] = it.value().get<std::vector<double>>();
            }
          }
        }
        sn.integrator = string_to_integrator(js.value("integrator", "Heun"));
        sn.dt = js.value("dt", 0.5);
        sn.noise_nsig = js.value("noise_nsig", 0.0);
        sn.ntau = js.value("ntau", 0.0);
        sn.intra_coupling_kind = string_to_coupling(js.value("intra_coupling_kind", "Linear"));
        sn.intra_a = js.value("intra_a", 0.15);
        sn.intra_b = js.value("intra_b", 0.0);
        sn.intra_scale = js.value("intra_scale", 1.0);
        sn.stim_enabled = js.value("stim_enabled", false);
        sn.stim_eq_kind = string_to_eq(js.value("stim_eq_kind", "PulseTrain"));
        sn.stim_amp = js.value("stim_amp", 0.0);
        sn.stim_onset = js.value("stim_onset", 100.0);
        sn.stim_duration = js.value("stim_duration", 20.0);
        sn.stim_period = js.value("stim_period", 200.0);
        sn.stim_freq = js.value("stim_freq", 0.01);
        sn.stim_sigma = js.value("stim_sigma", 15.0);
        sn.stim_amp2 = js.value("stim_amp2", 0.3);
        if (js.contains("stim_local_nodes") && js["stim_local_nodes"].is_array())
          sn.stim_local_nodes = js["stim_local_nodes"].get<std::vector<int32_t>>();
        m.subnets.push_back(std::move(sn));
      }
    }

    if (j.contains("inter_projections") && j["inter_projections"].is_array()) {
      for (const auto& jp : j["inter_projections"]) {
        if (!jp.is_object()) continue;
        InterProjectionConfig ip;
        ip.name = jp.value("name", "inter");
        ip.src_subnet = jp.value("src_subnet", 0);
        ip.tgt_subnet = jp.value("tgt_subnet", 0);
        ip.src_cvar = jp.value("src_cvar", -1);
        ip.tgt_cvar = jp.value("tgt_cvar", 0);
        ip.coupling_kind = string_to_coupling(jp.value("coupling_kind", "Linear"));
        ip.coupling_a = jp.value("coupling_a", 0.15);
        ip.coupling_b = jp.value("coupling_b", 0.0);
        ip.scale = jp.value("scale", 1.0);
        m.inter_projections.push_back(std::move(ip));
      }
    }

    if (j.contains("monitors") && j["monitors"].is_array()) {
      for (const auto& jm : j["monitors"]) {
        if (!jm.is_object()) continue;
        MonitorConfig mc;
        mc.kind = string_to_monitor(jm.value("kind", "TemporalAverage"));
        mc.period = jm.value("period", 10.0);
        if (jm.contains("voi_indices") && jm["voi_indices"].is_array())
          mc.voi_indices = jm["voi_indices"].get<std::vector<int>>();
        if (jm.contains("projection_gid") && jm["projection_gid"].is_string())
          mc.projection_gid = Uuid::from_string(jm["projection_gid"].get<std::string>());
        if (jm.contains("sensors_gid") && jm["sensors_gid"].is_string())
          mc.sensors_gid = Uuid::from_string(jm["sensors_gid"].get<std::string>());
        mc.is_local = jm.value("is_local", false);
        mc.subnet_idx = jm.value("subnet_idx", 0);
        mc.bw_drive_baseline = jm.value("bw_drive_baseline", 0.0);
        mc.bw_drive_scale = jm.value("bw_drive_scale", 0.5);
        m.monitors.push_back(std::move(mc));
      }
    }
  } catch (const json::exception&) {
  }
  return m;
}

// ---------------------------------------------------------------------------
// 4. SBI / CDE Scientific Datatypes
// ---------------------------------------------------------------------------

bool SimulationBankData::validate(std::string* err) const {
  if (n_valid < 0 || param_dim <= 0 || feature_dim <= 0) {
    if (err) *err = "SimulationBank dimensions must be positive.";
    return false;
  }
  size_t expected_theta = 0, expected_feat = 0;
  if (!checked_mul_size(static_cast<size_t>(n_valid), static_cast<size_t>(param_dim), expected_theta) ||
      !checked_mul_size(static_cast<size_t>(n_valid), static_cast<size_t>(feature_dim), expected_feat) ||
      theta.size() != expected_theta || features.size() != expected_feat) {
    if (err) *err = "SimulationBank theta/features size mismatch.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> SimulationBankData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_valid";
    t.label = "Valid Simulations";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_valid); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "param_dim";
    t.label = "Param Dim (D)";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(param_dim); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "feature_dim";
    t.label = "Feature Dim (F)";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(feature_dim); };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool AmortizedPosteriorData::ensure_hydrated(std::string* err) {
  if (runtime_posterior.has_value()) return true;
  if (tvbn_blob.empty()) {
    if (err) *err = "AmortizedPosterior has empty tvbn_blob.";
    return false;
  }
  try {
    runtime_posterior =
        tvb::infer::NpePosterior::from_bytes(tvbn_blob.data(), tvbn_blob.size());
    param_dim = runtime_posterior->param_dim();
    feature_dim = runtime_posterior->feature_dim();
    return true;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return false;
  }
}

bool AmortizedPosteriorData::validate(std::string* err) const {
  if (tvbn_blob.empty() && !runtime_posterior.has_value()) {
    if (err) *err = "AmortizedPosterior has neither tvbn_blob nor hydrated model.";
    return false;
  }
  if (!tvbn_blob.empty() &&
      (tvbn_blob.size() < 4 || std::memcmp(tvbn_blob.data(), "TVBN", 4) != 0)) {
    if (err) *err = "AmortizedPosterior tvbn_blob invalid magic header (expected TVBN).";
    return false;
  }
  return true;
}

std::vector<TraitAttr> AmortizedPosteriorData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "estimator_kind";
    t.label = "Density Estimator";
    t.type = AttrType::String;
    t.is_final = true;
    t.get_str = [this]() { return estimator_kind; };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "ensemble_size";
    t.label = "Ensemble Size";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(ensemble_size); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "blob_bytes";
    t.label = "Model Blob Bytes";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(tvbn_blob.size()); };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool PosteriorCalibrationData::validate(std::string* err) const {
  if (n_calibration <= 0 || param_dim <= 0) {
    if (err) *err = "PosteriorCalibrationReport dimensions must be positive.";
    return false;
  }
  size_t expected = 0;
  if (!checked_mul_size(static_cast<size_t>(n_calibration), static_cast<size_t>(param_dim), expected) ||
      sbc_ranks.size() != expected) {
    if (err) *err = "SBC ranks size mismatch.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> PosteriorCalibrationData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_calibration";
    t.label = "Calibration Trials";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_calibration); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "min_ks_pvalue";
    t.label = "Min SBC KS p-value";
    t.type = AttrType::Float;
    t.is_final = true;
    t.get_num = [this]() { return min_ks_pvalue; };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool PosteriorResultData::validate(std::string* err) const {
  if (n_samples <= 0 || param_dim <= 0) {
    if (err) *err = "PosteriorResult dimensions must be positive.";
    return false;
  }
  size_t expected = 0;
  if (!checked_mul_size(static_cast<size_t>(n_samples), static_cast<size_t>(param_dim), expected) ||
      samples.size() != expected) {
    if (err) *err = "PosteriorResult samples size mismatch.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> PosteriorResultData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_samples";
    t.label = "Posterior Samples";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_samples); };
    traits.push_back(std::move(t));
  }
  {
    TraitAttr t;
    t.name = "param_dim";
    t.label = "Parameter Dim";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(param_dim); };
    traits.push_back(std::move(t));
  }
  return traits;
}

// ---------------------------------------------------------------------------
// 5. Matrix / Spectral / Graph Analysis & PSE Datatypes
// ---------------------------------------------------------------------------

std::string MatrixAnalysisData::h5_written_by() const {
  if (analysis_kind == "FourierSpectrum")
    return "tvb.adapters.datatypes.h5.spectral_h5.FourierSpectrumH5";
  if (analysis_kind == "WaveletCoefficients")
    return "tvb.adapters.datatypes.h5.spectral_h5.WaveletCoefficientsH5";
  if (analysis_kind == "CoherenceSpectrum")
    return "tvb.adapters.datatypes.h5.spectral_h5.CoherenceSpectrumH5";
  if (analysis_kind == "CrossCorrelation")
    return "tvb.adapters.datatypes.h5.temporal_correlations_h5.CrossCorrelationH5";
  if (analysis_kind == "PrincipalComponents")
    return "tvb.adapters.datatypes.h5.mode_decompositions_h5.PrincipalComponentsH5";
  if (analysis_kind == "FcdMatrix")
    return "tvb.adapters.datatypes.h5.fcd_h5.FcdH5";
  if (analysis_kind == "ConnectivityMeasure")
    return "tvb.adapters.datatypes.h5.graph_h5.ConnectivityMeasureH5";
  return "tvb.adapters.datatypes.h5.graph_h5.CorrelationCoefficientsH5";
}

std::string MatrixAnalysisData::db_index_class() const {
  if (analysis_kind == "FourierSpectrum") return "FourierSpectrumIndex";
  if (analysis_kind == "WaveletCoefficients") return "WaveletCoefficientsIndex";
  if (analysis_kind == "CoherenceSpectrum") return "CoherenceSpectrumIndex";
  if (analysis_kind == "CrossCorrelation") return "CrossCorrelationIndex";
  if (analysis_kind == "PrincipalComponents") return "PrincipalComponentsIndex";
  if (analysis_kind == "FcdMatrix") return "FcdIndex";
  if (analysis_kind == "ConnectivityMeasure") return "ConnectivityMeasureIndex";
  if (analysis_kind == "MultiscaleEntropy") return "MultiscaleEntropyIndex";
  if (analysis_kind == "KuramotoMetastability") return "KuramotoMetastabilityIndex";
  if (analysis_kind == "EvokedComplexity") return "EvokedComplexityIndex";
  if (analysis_kind == "SurfaceScalarMap") return "SurfaceScalarMapIndex";
  if (analysis_kind == "RegionalScalarMap") return "RegionalScalarMapIndex";
  if (analysis_kind == "GeometricEigenmodes") return "GeometricEigenmodesIndex";
  return "CorrelationCoefficientsIndex";
}

bool MatrixAnalysisData::validate(std::string* err) const {
  if (shape.empty() || array_data.empty()) {
    if (err) *err = "MatrixAnalysis data or shape is empty.";
    return false;
  }
  size_t expected = 1;
  for (int64_t d : shape) {
    if (d <= 0) {
      if (err) *err = "MatrixAnalysis shape dimensions must be positive.";
      return false;
    }
    if (!checked_mul_size(expected, static_cast<size_t>(d), expected)) {
      if (err) *err = "MatrixAnalysis shape product overflow.";
      return false;
    }
  }
  if (array_data.size() != expected) {
    if (err) *err = "MatrixAnalysis data length does not match shape product.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> MatrixAnalysisData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "analysis_kind";
    t.label = "Analysis Kind";
    t.type = AttrType::String;
    t.is_final = true;
    t.get_str = [this]() { return analysis_kind; };
    traits.push_back(std::move(t));
  }
  return traits;
}

bool PseSweepGroupData::validate(std::string* err) const {
  if (axes.empty() || n_points <= 0 || metric_names.empty()) {
    if (err) *err = "PSE SweepGroup requires non-empty axes, points, and metrics.";
    return false;
  }
  size_t expected = 0;
  if (!checked_mul_size(static_cast<size_t>(n_points), metric_names.size(), expected) ||
      metric_values.size() != expected) {
    if (err) *err = "PSE metric_values size mismatch.";
    return false;
  }
  return true;
}

std::vector<TraitAttr> PseSweepGroupData::traits_schema() {
  auto traits = common_header_traits(*this);
  {
    TraitAttr t;
    t.name = "n_points";
    t.label = "Sweep Points";
    t.type = AttrType::Int;
    t.is_final = true;
    t.get_num = [this]() { return static_cast<double>(n_points); };
    traits.push_back(std::move(t));
  }
  return traits;
}

}  // namespace tvb_gui
