// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//

// Nanobind bindings for TVB C++ FeatureRegistry, FeatureParams,
// OnlineFeatureAccum, compute_features(_v2), and batched FeaturePipeline
// extraction.

/// @file nb_features.cpp
/// @brief Nanobind bindings for online and batch TVB time-series, spectral, and connectivity features.

#include "nb_binding_common.hpp"

#include "../tvb_features.hpp"
#include "tvb/core/parallel_for.hpp"
#include "tvb/sim/tvb_balloon_windkessel.hpp"
#include "tvb_enums.hpp"
#include "tvb_feature_registry.hpp"
#include "tvb_ir_specs.hpp"

namespace tvb {

namespace {

namespace nb = nanobind;
// ---- Feature extraction bindings (tvb_features.hpp) ------------------------

template <typename T>
nb::dict compute_features_impl(
    nb::ndarray<nb::numpy, const T, nb::ndim<2>, nb::c_contig> ts,
    const std::vector<std::string> &names, double fs, int bins, int order,
    nb::object lo, nb::object hi) {
  const size_t n_series_sz = ts.shape(0);
  const size_t n_time_sz = ts.shape(1);
  if (n_series_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_time_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_features: input dimension exceeds INT_MAX");
  }
  const int n_series = static_cast<int>(n_series_sz);
  const int n_time = static_cast<int>(n_time_sz);
  FeatureParams p;
  p.fs = fs;
  p.bins = bins;
  p.order = order;
  if (!lo.is_none() && !hi.is_none()) {
    p.has_band = true;
    p.lo = nb::cast<double>(lo);
    p.hi = nb::cast<double>(hi);
  }
  const T *ptr = ts.data();
  std::vector<BatchFeatureOutput> res;
  {
    nb::gil_scoped_release nogil;
    res = compute_batch_features<T>(ptr, n_series, n_time, names, p);
  }

  auto move_checked = [](std::vector<double> &&src,
                         const std::vector<size_t> &shape,
                         const std::string &feat_name,
                         const char *field_name) {
    size_t expected_elems = 1u;
    for (size_t s : shape) {
      expected_elems =
          checked_mul_size(expected_elems, s, "compute_features");
    }
    if (src.size() != expected_elems) {
      throw std::runtime_error(
          "compute_features: output buffer size mismatch for '" + feat_name +
          "' (" + field_name + ": got " + std::to_string(src.size()) +
          ", expected " + std::to_string(expected_elems) + ")");
    }
    return make_owned_ndarray<double>(std::move(src), shape);
  };

  nb::dict out;
  for (auto &bo : res) {
    const int n_sp_out = (bo.n_space_out >= 0) ? bo.n_space_out : n_series;
    if (n_sp_out < 0 || bo.n_freq < 0 || bo.n_components < 0 ||
        bo.n_tokens < 0 || bo.d_tok < 0) {
      throw std::runtime_error(
          "compute_features: negative output dimension for '" + bo.name + "'");
    }
    if (bo.name == "psd_raw") {
      auto freqs_arr = move_checked(
          std::move(bo.freqs), {static_cast<size_t>(bo.n_freq)},
          bo.name, "freqs");
      auto psd_arr = move_checked(
          std::move(bo.data),
          {static_cast<size_t>(n_sp_out), static_cast<size_t>(bo.n_freq)},
          bo.name, "data");
      out[nb::str(bo.name.c_str())] =
          nb::make_tuple(std::move(freqs_arr), std::move(psd_arr));
    } else if (bo.is_stft_tokens) {
      auto freqs_arr = move_checked(
          std::move(bo.freqs), {static_cast<size_t>(bo.n_freq)},
          bo.name, "freqs");
      auto tok_arr = move_checked(
          std::move(bo.data),
          {static_cast<size_t>(bo.n_tokens), static_cast<size_t>(bo.d_tok)},
          bo.name, "data");
      out[nb::str(bo.name.c_str())] =
          nb::make_tuple(std::move(freqs_arr), std::move(tok_arr));
    } else if (bo.is_multi_component || bo.n_components > 1 ||
               bo.name == "moments" || bo.name == "spectrum_stats" ||
               bo.name == "spectrum_moments") {
      auto arr = move_checked(
          std::move(bo.data),
          {static_cast<size_t>(bo.n_components), static_cast<size_t>(n_sp_out)},
          bo.name, "data");
      out[nb::str(bo.name.c_str())] = std::move(arr);
    } else {
      auto arr = move_checked(
          std::move(bo.data), {static_cast<size_t>(n_sp_out)},
          bo.name, "data");
      out[nb::str(bo.name.c_str())] = std::move(arr);
    }
  }
  return out;
}

template <typename T>
nb::dict compute_features_v2_impl(
    nb::ndarray<nb::numpy, const T, nb::ndim<4>, nb::c_contig> ts,
    const std::vector<std::string> &names, nb::object params_obj,
    nb::object times_ms_obj) {
  const size_t n_outer_sz = ts.shape(0);
  const size_t n_space_sz = ts.shape(1);
  const size_t n_modes_sz = ts.shape(2);
  const size_t n_time_sz = ts.shape(3);
  if (n_outer_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_space_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_modes_sz > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      n_time_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_features_v2: input dimension exceeds INT_MAX");
  }
  const int n_outer = static_cast<int>(n_outer_sz);
  const int n_space = static_cast<int>(n_space_sz);
  const int n_modes = static_cast<int>(n_modes_sz);
  const int n_time = static_cast<int>(n_time_sz);

  std::vector<double> times_vec;
  if (!times_ms_obj.is_none()) {
    nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig> t_arr;
    if (nb::try_cast(times_ms_obj, t_arr, /*convert=*/false)) {
      times_vec.assign(t_arr.data(), t_arr.data() + t_arr.size());
    } else {
      nb::object c_arr = ir::nb_detail::as_contig_real_fp_array(
          times_ms_obj, "float64", "compute_features_v2");
      nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig> ca;
      if (!nb::try_cast(c_arr, ca, /*convert=*/false)) {
        throw std::invalid_argument(
            "compute_features_v2: times_ms must be a 1D real numeric array");
      }
      times_vec.assign(ca.data(), ca.data() + ca.size());
    }
    if (times_vec.size() != n_time_sz) {
      throw std::invalid_argument(
          "compute_features_v2: times_ms length must match time axis");
    }
  }

  FeatureParams params;
  const bool params_omitted = params_obj.is_none();
  if (!params_omitted) {
    params = nb::cast<FeatureParams>(params_obj);
  }
  if ((params_omitted || !params.fs_explicit) && times_vec.size() >= 2u) {
    params.fs = ::tvb::detail::infer_fs_hz_from_times_ms_vec(
        times_vec.data(), times_vec.size(), params.fs);
  }

  const T *ptr = ts.data();
  const double *tptr = times_vec.empty() ? nullptr : times_vec.data();
  std::vector<BatchFeatureOutput> res;
  {
    nb::gil_scoped_release nogil;
    res = compute_batch_features_nd<T>(ptr, n_outer, n_space, n_modes, n_time,
                                       names, params, tptr);
  }

  auto move_checked = [](std::vector<double> &&src,
                         const std::vector<size_t> &shape,
                         const std::string &feat_name,
                         const char *field_name) {
    size_t expected_elems = 1u;
    for (size_t s : shape) {
      expected_elems =
          checked_mul_size(expected_elems, s, "compute_features_v2");
    }
    if (src.size() != expected_elems) {
      throw std::runtime_error(
          "compute_features_v2: output buffer size mismatch for '" + feat_name +
          "' (" + field_name + ": got " + std::to_string(src.size()) +
          ", expected " + std::to_string(expected_elems) + ")");
    }
    return make_owned_ndarray<double>(std::move(src), shape);
  };

  nb::dict out;
  for (auto &bo : res) {
    const int n_sp_out = (bo.n_space_out >= 0) ? bo.n_space_out : n_space;
    if (n_sp_out < 0 || bo.n_freq < 0 || bo.n_components < 0 ||
        bo.n_tokens < 0 || bo.d_tok < 0 || bo.n_windows < 0) {
      throw std::runtime_error(
          "compute_features_v2: negative output dimension for '" + bo.name +
          "'");
    }
    std::vector<size_t> shape;
    if (bo.has_windows) shape.push_back(static_cast<size_t>(bo.n_windows));

    if (bo.name == "psd_raw") {
      auto freqs_arr = move_checked(
          std::move(bo.freqs), {static_cast<size_t>(bo.n_freq)},
          bo.name, "freqs");
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      shape.push_back(static_cast<size_t>(bo.n_freq));
      auto psd_arr = move_checked(std::move(bo.data), shape, bo.name, "data");
      out[nb::str(bo.name.c_str())] =
          nb::make_tuple(std::move(freqs_arr), std::move(psd_arr));
    } else if (bo.is_stft_tokens) {
      auto freqs_arr = move_checked(
          std::move(bo.freqs), {static_cast<size_t>(bo.n_freq)},
          bo.name, "freqs");
      shape.push_back(static_cast<size_t>(bo.n_tokens));
      shape.push_back(static_cast<size_t>(bo.d_tok));
      auto tok_arr = move_checked(std::move(bo.data), shape, bo.name, "data");
      out[nb::str(bo.name.c_str())] =
          nb::make_tuple(std::move(freqs_arr), std::move(tok_arr));
    } else if (bo.is_multi_component || bo.n_components > 1 ||
               bo.name == "moments" || bo.name == "spectrum_moments") {
      shape.push_back(static_cast<size_t>(bo.n_components));
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      auto arr = move_checked(std::move(bo.data), shape, bo.name, "data");
      out[nb::str(bo.name.c_str())] = std::move(arr);
    } else {
      shape.push_back(n_outer_sz);
      shape.push_back(static_cast<size_t>(n_sp_out));
      shape.push_back(n_modes_sz);
      auto arr = move_checked(std::move(bo.data), shape, bo.name, "data");
      out[nb::str(bo.name.c_str())] = std::move(arr);
    }
  }
  return out;
}

struct py_online_feature_accum {
  int width = 8;
  std::unique_ptr<OnlineFeatureAccum<1>> a1;
  std::unique_ptr<OnlineFeatureAccum<4>> a4;
  std::unique_ptr<OnlineFeatureAccum<8>> a8;
  std::unique_ptr<OnlineFeatureAccum<16>> a16;

  explicit py_online_feature_accum(int width_ = 8) : width(width_) {
    switch (width_) {
      case 1:  a1  = std::make_unique<OnlineFeatureAccum<1>>();  break;
      case 4:  a4  = std::make_unique<OnlineFeatureAccum<4>>();  break;
      case 8:  a8  = std::make_unique<OnlineFeatureAccum<8>>();  break;
      case 16: a16 = std::make_unique<OnlineFeatureAccum<16>>(); break;
      default:
        throw std::invalid_argument(
            "OnlineFeatureAccum width must be one of {1, 4, 8, 16}");
    }
  }

  template <typename F> void dispatch(F &&f) {
    switch (width) {
      case 1:  f(*a1);  break;
      case 4:  f(*a4);  break;
      case 8:  f(*a8);  break;
      case 16: f(*a16); break;
    }
  }

  template <typename F> void dispatch(F &&f) const {
    switch (width) {
      case 1:  f(*a1);  break;
      case 4:  f(*a4);  break;
      case 8:  f(*a8);  break;
      case 16: f(*a16); break;
    }
  }

  void reset(int n_voi, int n_node, double dt_sample = 1.0) {
    dispatch([&](auto &a) { a.reset(n_voi, n_node, dt_sample); });
  }

  template <typename T>
  void update_typed(nb::ndarray<nb::numpy, const T, nb::c_contig> obs_row) {
    dispatch([&](auto &a) {
      const size_t expected = a.num_series();
      if (obs_row.size() != expected)
        throw std::invalid_argument("OnlineFeatureAccum::update: size mismatch");
      a.update(obs_row.data());
    });
  }

  nb::dict finalize(const std::vector<std::string> &names,
                    int order = 4) const {
    nb::dict out;
    dispatch([&](const auto &a) {
      constexpr int W = std::remove_reference_t<decltype(a)>::WIDTH;
      for (const auto &name : names) {
        const int n_comp = OnlineFeatureAccum<W>::feature_components(name, order);
        std::vector<size_t> shape;
        if (name == "moments" || name == "temporal_moments") {
          shape = {(size_t)n_comp, (size_t)a.n_voi, (size_t)a.n_node, (size_t)W};
        } else {
          shape = {(size_t)a.n_voi, (size_t)a.n_node, (size_t)W};
        }
        auto arr = make_owned_array<double>(shape);
        a.finalize_into(name, arr.data(), order);
        out[nb::str(name.c_str())] = arr;
      }
    });
    return out;
  }
};


// ---- Fast Kaspar-Schuster (1987) LZ76 & Balloon-Windkessel helpers ---------

/// @brief Compute normalized Kaspar-Schuster Lempel-Ziv (LZ76) complexity of a 1D binary sequence.
inline double ks_lz76_norm_1d(const uint8_t *s, size_t n) noexcept {
  if (n < 2u) return 0.0;
  size_t c_val = 1u;
  size_t i = 0u;
  size_t k = 1u;
  size_t l_idx = 1u;
  size_t k_max = 1u;
  while (l_idx + k <= n) {
    if (s[i + k - 1u] == s[l_idx + k - 1u]) {
      ++k;
      if (k > k_max) k_max = k;
      continue;
    }
    ++i;
    if (i == l_idx) {
      ++c_val;
      l_idx += k_max;
      i = 0u;
      k = 1u;
      k_max = 1u;
    } else {
      k = 1u;
    }
  }
  const double nd = static_cast<double>(n);
  return static_cast<double>(c_val) * std::log2(nd) / nd;
}

template <typename T>
void bw_eval_batch_clamped_euler(
    const T *x_ptr, size_t n_t, size_t n_nodes, double dt_s, int n_sub,
    double kappa, double gamma, double inv_tau_o, double inv_alpha, double rho,
    double log_unex, double v0, double k1, double k2, double k3,
    double drive_baseline, double drive_scale, size_t step, size_t n_out,
    double *out_ptr) {
  const double h = dt_s / static_cast<double>(n_sub);
  const double inv_tau_s = kappa;
  const double inv_tau_f = gamma;
  std::vector<double> s_buf(n_nodes, 0.0);
  std::vector<double> f_buf(n_nodes, 1.0);
  std::vector<double> v_buf(n_nodes, 1.0);
  std::vector<double> q_buf(n_nodes, 1.0);
  std::vector<uint8_t> valid_buf(n_nodes, 1u);
  double *__restrict s_arr = s_buf.data();
  double *__restrict f_arr = f_buf.data();
  double *__restrict v_arr = v_buf.data();
  double *__restrict q_arr = q_buf.data();
  uint8_t *__restrict valid_arr = valid_buf.data();
  size_t out_t = 0u;
  for (size_t t = 0u; t < n_t; ++t) {
    const T *__restrict x_row = x_ptr + t * n_nodes;
    for (size_t j = 0u; j < n_nodes; ++j) {
      if (!valid_arr[j]) continue;
      const double u =
          drive_scale * (static_cast<double>(x_row[j]) - drive_baseline);
      if (!std::isfinite(u)) {
        valid_arr[j] = 0u;
        continue;
      }
      double s = s_arr[j];
      double f = f_arr[j];
      double v = v_arr[j];
      double q = q_arr[j];
      bool valid = true;
      for (int sub = 0; sub < n_sub; ++sub) {
        const double v_pow = std::exp(inv_alpha * std::log(v));
        const double ds = u - inv_tau_s * s - inv_tau_f * (f - 1.0);
        const double df = s;
        const double dv = inv_tau_o * (f - v_pow);
        const double out_o2 = f * (-std::expm1(log_unex / f)) / rho;
        const double dq = inv_tau_o * (out_o2 - v_pow * (q / v));
        s += h * ds;
        f += h * df;
        v += h * dv;
        q += h * dq;
        if (!std::isfinite(s) || !std::isfinite(f) ||
            !std::isfinite(v) || !std::isfinite(q)) {
          valid = false;
          break;
        }
        if (f < 1e-3) f = 1e-3;
        else if (f > 50.0) f = 50.0;
        if (v < 1e-3) v = 1e-3;
        else if (v > 50.0) v = 50.0;
        if (q < 0.0) q = 0.0;
        else if (q > 50.0) q = 50.0;
      }
      valid_arr[j] = valid ? 1u : 0u;
      s_arr[j] = s;
      f_arr[j] = f;
      v_arr[j] = v;
      q_arr[j] = q;
    }
    if ((t % step) == 0u && out_t < n_out) {
      double *__restrict out_row = out_ptr + out_t * n_nodes;
      for (size_t j = 0u; j < n_nodes; ++j) {
        const double v = v_arr[j];
        const double q = q_arr[j];
        out_row[j] =
            valid_arr[j]
                ? v0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v))
                : std::numeric_limits<double>::quiet_NaN();
      }
      ++out_t;
    }
  }
}

template <typename T>
void bw_eval_batch_rk4(
    const T *x_ptr, size_t n_t, size_t n_nodes, double dt_s, int n_sub,
    const ::tvb::balloon_windkessel::Parameters &p, double k1, double k2,
    double k3, double drive_baseline, double drive_scale, size_t step,
    size_t n_out, double *out_ptr) {
  namespace bw = ::tvb::balloon_windkessel;
  const double h = dt_s / static_cast<double>(n_sub);
  const double inv_alpha = 1.0 / p.grubb_exponent;
  const double log_unex = std::log1p(-p.resting_extraction);
  std::vector<double> s_buf(n_nodes, 0.0);
  std::vector<double> f_buf(n_nodes, 1.0);
  std::vector<double> v_buf(n_nodes, 1.0);
  std::vector<double> q_buf(n_nodes, 1.0);
  std::vector<uint8_t> valid_buf(n_nodes, 1u);
  double *__restrict s_arr = s_buf.data();
  double *__restrict f_arr = f_buf.data();
  double *__restrict v_arr = v_buf.data();
  double *__restrict q_arr = q_buf.data();
  uint8_t *__restrict valid_arr = valid_buf.data();
  size_t out_t = 0u;
  for (size_t t = 0u; t < n_t; ++t) {
    const T *__restrict x_row = x_ptr + t * n_nodes;
    for (size_t j = 0u; j < n_nodes; ++j) {
      if (!valid_arr[j]) continue;
      bw::State x{s_arr[j], f_arr[j], v_arr[j], q_arr[j]};
      const double u =
          drive_scale * (static_cast<double>(x_row[j]) - drive_baseline);
      bool valid = true;
      for (int sub = 0; sub < n_sub; ++sub) {
        if (!bw::detail::valid_state(x)) {
          valid = false;
          break;
        }
        const auto a = bw::detail::derivative(x, p, u, inv_alpha, log_unex);
        const auto at_b = bw::detail::shift(x, 0.5 * h, a);
        if (!bw::detail::valid_state(at_b)) { valid = false; break; }
        const auto b = bw::detail::derivative(at_b, p, u, inv_alpha, log_unex);
        const auto at_c = bw::detail::shift(x, 0.5 * h, b);
        if (!bw::detail::valid_state(at_c)) { valid = false; break; }
        const auto c = bw::detail::derivative(at_c, p, u, inv_alpha, log_unex);
        const auto at_d = bw::detail::shift(x, h, c);
        if (!bw::detail::valid_state(at_d)) { valid = false; break; }
        const auto d = bw::detail::derivative(at_d, p, u, inv_alpha, log_unex);
        x = bw::detail::shift(x, h / 6.0, bw::detail::rk4_slopes(a, b, c, d));
      }
      valid_arr[j] = (valid && bw::detail::valid_state(x)) ? 1u : 0u;
      s_arr[j] = x.signal;
      f_arr[j] = x.inflow;
      v_arr[j] = x.volume;
      q_arr[j] = x.deoxy;
    }
    if ((t % step) == 0u && out_t < n_out) {
      double *__restrict out_row = out_ptr + out_t * n_nodes;
      for (size_t j = 0u; j < n_nodes; ++j) {
        out_row[j] =
            valid_arr[j]
                ? p.resting_blood_volume *
                      (k1 * (1.0 - q_arr[j]) +
                       k2 * (1.0 - q_arr[j] / v_arr[j]) +
                       k3 * (1.0 - v_arr[j]))
                : std::numeric_limits<double>::quiet_NaN();
      }
      ++out_t;
    }
  }
}

nb::tuple apply_balloon_windkessel_batch_impl(
    nb::object neural_obj, double dt_ms, nb::object tr_ms_obj, double kappa,
    double gamma, double tau, double alpha, double rho, double v0, double k1,
    double k2, double k3, double epsilon, double drive_baseline,
    double drive_scale, int substeps, const std::string &scheme,
    nb::object preset_obj, nb::object readout_obj) {
  namespace bw = ::tvb::balloon_windkessel;
  if (!(dt_ms > 0.0) || !std::isfinite(dt_ms)) {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: dt_ms must be finite and > 0");
  }
  const bool use_rk4 = (scheme == "rk4");
  const bool use_euler = (scheme == "clamped_euler");
  if (!use_rk4 && !use_euler) {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: scheme must be 'clamped_euler' or 'rk4'");
  }
  bw::Readout readout_kind = bw::Readout::Stephan2007;
  bool override_readout_coeffs = false;
  double nu0 = 40.3;
  double r0 = 25.0;
  double te_s = 0.04;
  if (!preset_obj.is_none()) {
    const std::string preset_name = nb::cast<std::string>(preset_obj);
    bw::Parameters pr{};
    if (preset_name == "tvb_legacy_bw") {
      pr = bw::kPresetTvbLegacyBw;
    } else if (preset_name == "stephan2007_3t") {
      pr = bw::kPresetStephan2007_3T;
    } else if (preset_name == "friston2003_15t") {
      pr = bw::kPresetFriston2003_15T;
    } else {
      throw std::invalid_argument(
          "apply_balloon_windkessel_batch: unknown preset '" + preset_name +
          "' (expected 'tvb_legacy_bw', 'stephan2007_3t', or 'friston2003_15t')");
    }
    kappa = 1.0 / pr.signal_decay_s;
    gamma = 1.0 / pr.flow_feedback_s2;
    tau = pr.transit_time_s;
    alpha = pr.grubb_exponent;
    rho = pr.resting_extraction;
    epsilon = pr.intravascular_ratio;
    nu0 = pr.frequency_offset_hz;
    r0 = pr.relaxation_rate_per_s;
    te_s = pr.echo_time_s;
    v0 = pr.resting_blood_volume;
    readout_kind = pr.readout;
    override_readout_coeffs = true;
  }
  if (!readout_obj.is_none()) {
    const std::string rname = nb::cast<std::string>(readout_obj);
    if (rname == "stephan2007") {
      readout_kind = bw::Readout::Stephan2007;
    } else if (rname == "obata2004") {
      readout_kind = bw::Readout::Obata2004;
    } else {
      throw std::invalid_argument(
          "apply_balloon_windkessel_batch: unknown readout '" + rname +
          "' (expected 'stephan2007' or 'obata2004')");
    }
    override_readout_coeffs = true;
  }
  if (override_readout_coeffs) {
    if (readout_kind == bw::Readout::Obata2004) {
      k1 = 7.0 * rho;
      k2 = 2.0;
      k3 = 2.0 * rho - 0.2;
    } else {
      const double e_te = rho * te_s;
      k1 = 4.3 * nu0 * e_te;
      k2 = epsilon * r0 * e_te;
      k3 = 1.0 - epsilon;
    }
  }
  if (!(tau > 0.0) || !std::isfinite(tau) || !(alpha > 0.0 && alpha <= 1.0) ||
      !std::isfinite(alpha) || !(rho > 0.0 && rho < 1.0) ||
      !(v0 > 0.0 && v0 < 1.0) || !(kappa > 0.0) || !std::isfinite(kappa) ||
      !(gamma > 0.0) || !std::isfinite(gamma) || !std::isfinite(k1) ||
      !std::isfinite(k2) || !std::isfinite(k3) || !std::isfinite(epsilon) ||
      !std::isfinite(drive_baseline) || !std::isfinite(drive_scale)) {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: invalid Balloon-Windkessel parameter");
  }

  if (nb::isinstance<nb::bool_>(neural_obj) ||
      nb::isinstance<nb::str>(neural_obj) ||
      nb::isinstance<nb::bytes>(neural_obj) ||
      nb::isinstance<nb::bytearray>(neural_obj)) {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: neural must be a real numeric array");
  }
  auto np = nb::module_::import_("numpy");
  nb::object raw_obj = np.attr("asarray")(neural_obj);
  const std::string kind =
      nb::cast<std::string>(raw_obj.attr("dtype").attr("kind"));
  if (kind != "i" && kind != "u" && kind != "f") {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: neural must have real numeric dtype");
  }
  const int ndim = nb::cast<int>(raw_obj.attr("ndim"));
  if (ndim != 2 && ndim != 3) {
    throw std::invalid_argument(
        "apply_balloon_windkessel_batch: neural must be 2D (T, N) or 3D (B, T, N)");
  }
  const std::string dt_str =
      nb::cast<std::string>(raw_obj.attr("dtype").attr("name"));
  const bool is_f32 = (dt_str == "float32");
  const char *target_dt = is_f32 ? "float32" : "float64";
  nb::object arr_obj =
      np.attr("ascontiguousarray")(raw_obj, nb::arg("dtype") = target_dt);

  size_t n_batch = 1u;
  size_t n_t = 0u;
  size_t n_nodes = 0u;
  nb::tuple shape = nb::cast<nb::tuple>(arr_obj.attr("shape"));
  if (ndim == 2) {
    n_t = nb::cast<size_t>(shape[0]);
    n_nodes = nb::cast<size_t>(shape[1]);
  } else {
    n_batch = nb::cast<size_t>(shape[0]);
    n_t = nb::cast<size_t>(shape[1]);
    n_nodes = nb::cast<size_t>(shape[2]);
  }

  const double dt_s = dt_ms * 1e-3;
  const int req_sub = std::max(1, substeps);
  constexpr int kMaxSubsteps = 100000;
  int n_sub = req_sub;
  if (dt_s / static_cast<double>(req_sub) > 0.01) {
    const double needed = std::ceil(dt_s / 0.005);
    if (!std::isfinite(needed) || needed > static_cast<double>(kMaxSubsteps)) {
      throw std::invalid_argument(
          "apply_balloon_windkessel_batch: dt_ms requires excessive substeps");
    }
    n_sub = std::max(req_sub, static_cast<int>(needed));
  }

  size_t step = 1u;
  if (!tr_ms_obj.is_none()) {
    const double tr_ms = nb::cast<double>(tr_ms_obj);
    if (!std::isfinite(tr_ms) || !(tr_ms > 0.0)) {
      throw std::invalid_argument(
          "apply_balloon_windkessel_batch: tr_ms must be finite and > 0");
    }
    if (tr_ms > dt_ms) {
      const double ratio = tr_ms / dt_ms;
      if (!std::isfinite(ratio) || ratio > static_cast<double>(INT64_MAX / 2)) {
        throw std::invalid_argument(
            "apply_balloon_windkessel_batch: tr_ms / dt_ms overflows integer stride");
      }
      step = static_cast<size_t>(std::max<int64_t>(1, static_cast<int64_t>(std::llround(ratio))));
    }
  }
  const size_t n_out = (n_t == 0u) ? 0u : ((n_t - 1u) / step + 1u);

  std::vector<double> times_vec(n_out);
  for (size_t i = 0u; i < n_out; ++i) {
    times_vec[i] = static_cast<double>(i * step) * dt_ms;
  }
  std::vector<double> bold_vec(
      checked_mul_size(checked_mul_size(n_batch, n_out, "bw"), n_nodes, "bw"));

  const double inv_alpha = 1.0 / alpha;
  const double inv_tau_o = 1.0 / tau;
  const double log_unex = std::log1p(-rho);
  bw::Parameters p{};
  p.signal_decay_s = 1.0 / kappa;
  p.flow_feedback_s2 = 1.0 / gamma;
  p.transit_time_s = tau;
  p.grubb_exponent = alpha;
  p.resting_extraction = rho;
  p.intravascular_ratio = epsilon;
  p.frequency_offset_hz = nu0;
  p.relaxation_rate_per_s = r0;
  p.echo_time_s = te_s;
  p.resting_blood_volume = v0;
  p.readout = readout_kind;

  auto run_typed = [&](const auto *base_ptr) {
    nb::gil_scoped_release nogil;
    const size_t in_batch_stride = n_t * n_nodes;
    const size_t out_batch_stride = n_out * n_nodes;
    ::tvb::core::parallel_for_index(
        static_cast<int64_t>(n_batch), /*n_threads=*/0, [&](int64_t bi) {
          const size_t b = static_cast<size_t>(bi);
          const auto *xb = base_ptr + b * in_batch_stride;
          double *ob = bold_vec.data() + b * out_batch_stride;
          if (use_euler) {
            bw_eval_batch_clamped_euler(
                xb, n_t, n_nodes, dt_s, n_sub, kappa, gamma, inv_tau_o,
                inv_alpha, rho, log_unex, v0, k1, k2, k3, drive_baseline,
                drive_scale, step, n_out, ob);
          } else {
            bw_eval_batch_rk4(xb, n_t, n_nodes, dt_s, n_sub, p, k1, k2, k3,
                              drive_baseline, drive_scale, step, n_out, ob);
          }
        });
  };

  if (is_f32) {
    auto nd_f32 = nb::cast<nb::ndarray<nb::numpy, const float, nb::c_contig>>(arr_obj);
    run_typed(nd_f32.data());
  } else {
    auto nd_f64 = nb::cast<nb::ndarray<nb::numpy, const double, nb::c_contig>>(arr_obj);
    run_typed(nd_f64.data());
  }

  auto times_arr = make_owned_ndarray<double>(std::move(times_vec), {n_out});
  std::vector<size_t> bold_shape =
      (ndim == 2) ? std::vector<size_t>{n_out, n_nodes}
                  : std::vector<size_t>{n_batch, n_out, n_nodes};
  auto bold_arr = make_owned_ndarray<double>(std::move(bold_vec), bold_shape);
  return nb::make_tuple(std::move(times_arr), std::move(bold_arr));
}

}  // namespace

}  // namespace tvb

namespace tvb::ir {

namespace nb = nanobind;

/// @brief Register feature extraction and metadata registry bindings on @p parent and @p m_ir.
void bind_features(nanobind::module_ &parent, nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;

  parent.def("compute_features", &::tvb::compute_features_impl<float>,
             nb::arg("ts"), nb::arg("names"), nb::arg("fs") = 1.0,
             nb::arg("bins") = 20, nb::arg("order") = 4,
             nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none());
  parent.def("compute_features", &::tvb::compute_features_impl<double>,
             nb::arg("ts"), nb::arg("names"), nb::arg("fs") = 1.0,
             nb::arg("bins") = 20, nb::arg("order") = 4,
             nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none());

  nb::class_<::tvb::py_online_feature_accum>(parent, "OnlineFeatureAccum")
      .def(nb::init<int>(), nb::arg("width") = 8)
      .def("reset", &::tvb::py_online_feature_accum::reset,
           nb::arg("n_voi"), nb::arg("n_node"), nb::arg("dt_sample") = 1.0)
      .def("update", &::tvb::py_online_feature_accum::update_typed<float>,
           nb::arg("obs_row"))
      .def("update", &::tvb::py_online_feature_accum::update_typed<double>,
           nb::arg("obs_row"))
      .def("finalize", &::tvb::py_online_feature_accum::finalize,
           nb::arg("names"), nb::arg("order") = 4);
  // -------------------------------------------------------------------------

  nb::enum_<FeatureTier>(m, "FeatureTier")
      .value("Tier1Scalar", FeatureTier::Tier1Scalar)
      .value("Tier1Moments", FeatureTier::Tier1Moments)
      .value("Tier1Peak", FeatureTier::Tier1Peak)
      .value("Tier1Fc", FeatureTier::Tier1Fc)
      .value("Tier2Order", FeatureTier::Tier2Order)
      .value("Tier2Welch", FeatureTier::Tier2Welch)
      .value("Tier2Coherence", FeatureTier::Tier2Coherence)
      .value("Tier2Sbi", FeatureTier::Tier2Sbi)
      .value("FitOnly", FeatureTier::FitOnly);

  nb::class_<FeatureSpec>(m, "FeatureSpec")
      .def_ro("canonical_name", &FeatureSpec::canonical_name)
      .def_prop_ro("name",
                   [](const FeatureSpec &s) { return s.canonical_name; })
      .def_ro("aliases", &FeatureSpec::aliases)
      .def_ro("tier", &FeatureSpec::tier)
      .def_ro("min_space", &FeatureSpec::min_space)
      .def_ro("requires_fs", &FeatureSpec::requires_fs)
      .def_ro("scales_with_fs", &FeatureSpec::scales_with_fs)
      .def_ro("is_welch", &FeatureSpec::is_welch)
      .def_ro("is_coherence", &FeatureSpec::is_coherence)
      .def_ro("is_pair_feature", &FeatureSpec::is_pair_feature)
      .def_ro("is_multi_component", &FeatureSpec::is_multi_component)
      .def_ro("fixed_n_components", &FeatureSpec::fixed_n_components)
      .def_ro("supports_online", &FeatureSpec::supports_online)
      .def_ro("supports_pipeline", &FeatureSpec::supports_pipeline)
      .def_ro("supports_fit_target", &FeatureSpec::supports_fit_target)
      .def_ro("is_differentiable", &FeatureSpec::is_differentiable)
      .def_prop_ro("differentiable_alternative",
                   [](const FeatureSpec &s) -> std::optional<std::string> {
                     if (s.differentiable_alternative.empty()) {
                       return std::nullopt;
                     }
                     return s.differentiable_alternative;
                   });

  nb::class_<tvb::detail::FeatureLayout>(m, "FeatureLayout")
      .def_ro("n_components", &tvb::detail::FeatureLayout::n_components)
      .def_ro("n_freq", &tvb::detail::FeatureLayout::n_freq)
      .def_ro("n_space_out", &tvb::detail::FeatureLayout::n_space_out)
      .def_ro("n_tokens", &tvb::detail::FeatureLayout::n_tokens)
      .def_ro("d_tok", &tvb::detail::FeatureLayout::d_tok)
      .def_ro("is_multi_component",
              &tvb::detail::FeatureLayout::is_multi_component)
      .def_ro("is_psd_raw", &tvb::detail::FeatureLayout::is_psd_raw)
      .def_ro("is_stft_tokens", &tvb::detail::FeatureLayout::is_stft_tokens)
      .def_ro("is_pair_feature", &tvb::detail::FeatureLayout::is_pair_feature)
      .def_ro("per_win", &tvb::detail::FeatureLayout::per_win);

  m.def("list_features", []() { return FeatureRegistry::instance().list_features(); });
  m.def(
      "get_feature_spec",
      [](const std::string &name) -> std::optional<FeatureSpec> {
        const FeatureSpec *sp = FeatureRegistry::instance().find(name);
        if (sp == nullptr) return std::nullopt;
        return *sp;
      },
      nb::arg("name"));
  m.def(
      "canonicalize_feature_name",
      [](const std::string &name) {
        return FeatureRegistry::instance().canonicalize(name);
      },
      nb::arg("name"));
  m.def("feature_aliases", []() {
    nb::dict out;
    for (const auto &kv : FeatureRegistry::instance().aliases_map()) {
      out[nb::str(kv.first.c_str())] = nb::str(kv.second.c_str());
    }
    return out;
  });
  m.def(
      "resolve_welch_window",
      [](int n_samples, int nperseg, int noverlap) {
        return tvb::detail::resolve_welch_window(n_samples, nperseg, noverlap);
      },
      nb::arg("n_samples"), nb::arg("nperseg") = kDefaultWelchNperseg,
      nb::arg("noverlap") = kDefaultWelchNoverlap);
  m.def(
      "resolve_feature_layout",
      [](const std::string &name, int order, int n_sp_eff, size_t n_pairs_eff,
         size_t ns_eff, size_t ng, int max_welch_nfreq, int max_welch_nsel,
         int stft_n_f_tok, int max_stft_tokens, int d_tok) {
        if (order < 0 || order >= std::numeric_limits<int>::max() ||
            n_sp_eff < 0 || max_welch_nfreq < 0 ||
            max_welch_nsel < 0 || stft_n_f_tok < 0 || max_stft_tokens < 0 ||
            d_tok < 0) {
          throw std::invalid_argument(
              "resolve_feature_layout: integer dimensions must be >= 0 and "
              "order < INT_MAX");
        }
        return tvb::detail::resolve_feature_layout(
            name, order, n_sp_eff, n_pairs_eff, ns_eff, ng, max_welch_nfreq,
            max_welch_nsel, stft_n_f_tok, max_stft_tokens, d_tok);
      },
      nb::arg("name"), nb::arg("order") = 4, nb::arg("n_sp_eff") = 1,
      nb::arg("n_pairs_eff") = size_t{0}, nb::arg("ns_eff") = size_t{1},
      nb::arg("ng") = size_t{1}, nb::arg("max_welch_nfreq") = 0,
      nb::arg("max_welch_nsel") = 0, nb::arg("stft_n_f_tok") = 0,
      nb::arg("max_stft_tokens") = 0, nb::arg("d_tok") = 0);

  nb::enum_<tvb::SpatialReduction>(m, "SpatialReduction")
      .value("None", tvb::SpatialReduction::None)
      .value("Mean", tvb::SpatialReduction::Mean)
      .value("MeanStd", tvb::SpatialReduction::MeanStd)
      .value("RoiSubset", tvb::SpatialReduction::RoiSubset);

  auto parse_windows_ms =
      [](nb::handle h) -> std::vector<std::pair<double, double>> {
    std::vector<std::pair<double, double>> out;
    if (h.is_none()) return out;
    if (is_0d_ndarray(h) || !is_non_string_sequence(h)) {
      throw std::invalid_argument("windows_ms must be a sequence of (start, end)");
    }
    nb::sequence seq = nb::borrow<nb::sequence>(h);
    out.reserve(nb::len(seq));
    for (nb::handle item : seq) {
      if (is_0d_ndarray(item) || !is_non_string_sequence(item) ||
          nb::len(item) != 2) {
        throw std::invalid_argument(
            "each window in windows_ms must be a 2-element (start, end) pair");
      }
      nb::sequence pair = nb::borrow<nb::sequence>(item);
      out.emplace_back(parse_window_endpoint(pair[0]),
                       parse_window_endpoint(pair[1]));
    }
    return out;
  };

  auto parse_feature_params_fs = [](nb::handle fs_h) -> double {
    if (nb::isinstance<nb::bool_>(fs_h) || nb::isinstance<nb::str>(fs_h) ||
        nb::isinstance<nb::bytes>(fs_h) ||
        nb::isinstance<nb::bytearray>(fs_h) ||
        PyComplex_Check(fs_h.ptr())) {
      throw nb::type_error("FeatureParams: fs must be a real number");
    }
    double fs_val = 0.0;
    if (!nb::try_cast<double>(fs_h, fs_val)) {
      fs_val = nb::cast<double>(nb::builtins()["float"](fs_h));
    }
    return fs_val;
  };

  nb::class_<tvb::FeatureParams>(m, "FeatureParams")
      .def(
          "__init__",
          [parse_windows_ms, parse_feature_params_fs](
              tvb::FeatureParams *self, nb::object fs, int bins, int order,
              bool has_band, double lo, double hi, double burn_in_ms,
              nb::object windows_ms, double peak_threshold,
              double peak_min_distance_ms, nb::object sc_tril,
              int fcd_win_samples, int fcd_step_samples, int stft_win_samples,
              int stft_hop_samples, double stft_f_max_hz,
              double fc_shrinkage, int welch_nperseg, int welch_noverlap,
              bool welch_log, double soft_peak_temp,
              nb::object spatial_reduction, nb::object roi_indices,
              nb::object fs_explicit) {
            tvb::FeatureParams tmp;
            if (!fs.is_none()) {
              tmp.fs = parse_feature_params_fs(fs);
              tmp.fs_explicit = true;
            }
            if (!fs_explicit.is_none()) {
              tmp.fs_explicit =
                  nb_detail::py_to_bool_safe(fs_explicit, "fs_explicit");
            }
            tmp.bins = bins;
            tmp.order = order;
            tmp.has_band = has_band;
            tmp.lo = lo;
            tmp.hi = hi;
            tmp.burn_in_ms = burn_in_ms;
            tmp.windows_ms = parse_windows_ms(windows_ms);
            tmp.peak_threshold = peak_threshold;
            tmp.peak_min_distance_ms = peak_min_distance_ms;
            if (!sc_tril.is_none()) tmp.sc_tril = to_double_vec(sc_tril);
            tmp.fcd_win_samples = fcd_win_samples;
            tmp.fcd_step_samples = fcd_step_samples;
            tmp.stft_win_samples = stft_win_samples;
            tmp.stft_hop_samples = stft_hop_samples;
            tmp.stft_f_max_hz = stft_f_max_hz;
            tmp.fc_shrinkage = fc_shrinkage;
            tmp.welch_nperseg = welch_nperseg;
            tmp.welch_noverlap = welch_noverlap;
            tmp.welch_log = welch_log;
            tmp.soft_peak_temp = soft_peak_temp;
            tmp.spatial_reduction =
                nb_detail::parse_spatial_reduction<tvb::SpatialReduction>(
                    spatial_reduction);
            if (!roi_indices.is_none()) {
              tmp.roi_indices = to_integer_vec<int32_t>(roi_indices);
            }
            tvb::validate_feature_params(tmp);
            new (self) tvb::FeatureParams(std::move(tmp));
          },
          nb::arg("fs") = nb::none(), nb::arg("bins") = 20, nb::arg("order") = 4,
          nb::arg("has_band") = false, nb::arg("lo") = 0.0, nb::arg("hi") = 0.0,
          nb::arg("burn_in_ms") = 0.0, nb::arg("windows_ms") = nb::none(),
          nb::arg("peak_threshold") = 0.0,
          nb::arg("peak_min_distance_ms") = 10.0, nb::arg("sc_tril") = nb::none(),
          nb::arg("fcd_win_samples") = 10, nb::arg("fcd_step_samples") = 2,
          nb::arg("stft_win_samples") = 64, nb::arg("stft_hop_samples") = 32,
          nb::arg("stft_f_max_hz") = 60.0,
          nb::arg("fc_shrinkage") = 0.05,
          nb::arg("welch_nperseg") = 256,
          nb::arg("welch_noverlap") = -1,
          nb::arg("welch_log") = false,
          nb::arg("soft_peak_temp") = 1.0,
          nb::arg("spatial_reduction") = nb::none(),
          nb::arg("roi_indices") = nb::none(),
          nb::arg("fs_explicit") = nb::none())
      .def_prop_rw(
          "fs",
          [](const tvb::FeatureParams &p) { return p.fs; },
          [parse_feature_params_fs](tvb::FeatureParams &p, nb::handle v) {
            p.fs = parse_feature_params_fs(v);
            p.fs_explicit = true;
          })
      .def_rw("fs_explicit", &tvb::FeatureParams::fs_explicit)
      .def_rw("bins", &tvb::FeatureParams::bins)
      .def_rw("order", &tvb::FeatureParams::order)
      .def_rw("has_band", &tvb::FeatureParams::has_band)
      .def_rw("lo", &tvb::FeatureParams::lo)
      .def_rw("hi", &tvb::FeatureParams::hi)
      .def_rw("burn_in_ms", &tvb::FeatureParams::burn_in_ms)
      .def_prop_rw(
          "windows_ms",
          [](const tvb::FeatureParams &p) {
            nb::list lst;
            for (const auto &w : p.windows_ms) {
              lst.append(nb::make_tuple(w.first, w.second));
            }
            return lst;
          },
          [parse_windows_ms](tvb::FeatureParams &p, nb::handle v) {
            p.windows_ms = parse_windows_ms(v);
          })
      .def_rw("peak_threshold", &tvb::FeatureParams::peak_threshold)
      .def_rw("peak_min_distance_ms",
              &tvb::FeatureParams::peak_min_distance_ms)
      .def_prop_rw(
          "sc_tril", [](const tvb::FeatureParams &p) { return p.sc_tril; },
          [](tvb::FeatureParams &p, nb::handle v) {
            p.sc_tril = v.is_none() ? std::vector<double>{} : to_double_vec(v);
          })
      .def_rw("fcd_win_samples", &tvb::FeatureParams::fcd_win_samples)
      .def_rw("fcd_step_samples", &tvb::FeatureParams::fcd_step_samples)
      .def_rw("stft_win_samples", &tvb::FeatureParams::stft_win_samples)
      .def_rw("stft_hop_samples", &tvb::FeatureParams::stft_hop_samples)
      .def_rw("stft_f_max_hz", &tvb::FeatureParams::stft_f_max_hz)
      .def_rw("fc_shrinkage", &tvb::FeatureParams::fc_shrinkage)
      .def_rw("welch_nperseg", &tvb::FeatureParams::welch_nperseg)
      .def_rw("welch_noverlap", &tvb::FeatureParams::welch_noverlap)
      .def_rw("welch_log", &tvb::FeatureParams::welch_log)
      .def_rw("soft_peak_temp", &tvb::FeatureParams::soft_peak_temp)
      .def_prop_rw(
          "spatial_reduction",
          [](const tvb::FeatureParams &p) { return p.spatial_reduction; },
          [](tvb::FeatureParams &p, nb::handle v) {
            p.spatial_reduction =
                nb_detail::parse_spatial_reduction<tvb::SpatialReduction>(v);
          })
      .def_prop_rw(
          "roi_indices",
          [](const tvb::FeatureParams &p) { return p.roi_indices; },
          [](tvb::FeatureParams &p, nb::handle v) {
            p.roi_indices =
                v.is_none() ? std::vector<int32_t>{} : to_integer_vec<int32_t>(v);
          })
      .def_static(
          "from_options",
          [parse_windows_ms](
              nb::object options, nb::object features) -> tvb::FeatureParams {
            bool needs_fs = false;
            std::vector<std::string> feat_strs;
            bool all_strs = true;
            if (!features.is_none()) {
              if (nb::isinstance<nb::str>(features)) {
                feat_strs.push_back(nb::cast<std::string>(features));
              } else {
                for (nb::handle item : features) {
                  if (nb::isinstance<nb::str>(item)) {
                    feat_strs.push_back(nb::cast<std::string>(item));
                  } else {
                    all_strs = false;
                  }
                }
              }
              for (const std::string &fn : feat_strs) {
                const FeatureSpec *sp = FeatureRegistry::instance().find(fn);
                if (sp != nullptr && sp->requires_fs) {
                  needs_fs = true;
                  break;
                }
                const std::string canon =
                    FeatureRegistry::instance().canonicalize(fn);
                const FeatureSpec *sp_c =
                    FeatureRegistry::instance().find(canon);
                if (sp_c != nullptr && sp_c->requires_fs) {
                  needs_fs = true;
                  break;
                }
              }
            }

            if (options.is_none()) {
              tvb::FeatureParams tmp;
              tvb::validate_feature_params(tmp);
              return tmp;
            }
            if (nb::isinstance<tvb::FeatureParams>(options)) {
              tvb::FeatureParams tmp = nb::cast<tvb::FeatureParams>(options);
              if (needs_fs && (!std::isfinite(tmp.fs) || tmp.fs <= 0.0)) {
                throw std::invalid_argument(
                    "fs must be finite and > 0 for spectral/coherence features");
              }
              tvb::validate_feature_params(tmp);
              return tmp;
            }

            auto is_mapping_obj = [](nb::handle h) -> bool {
              if (nb::isinstance<nb::dict>(h)) return true;
              nb::object mapping_cls =
                  nb::module_::import_("collections.abc").attr("Mapping");
              const int r = PyObject_IsInstance(h.ptr(), mapping_cls.ptr());
              if (r < 0) throw nb::python_error();
              return r != 0;
            };
            if (!is_mapping_obj(options)) {
              throw nb::type_error(
                  "options must be a mapping, FeatureParams, or None");
            }

            auto get_opt = [&](const char *key) -> nb::object {
              nb::object py_key = nb::str(key);
              if (nb::isinstance<nb::dict>(options)) {
                nb::dict d = nb::borrow<nb::dict>(options);
                return d.get(py_key, nb::none());
              }
              return options.attr("get")(py_key, nb::none());
            };

            auto py_to_double = [](nb::handle h) -> double {
              if (nb::isinstance<nb::bool_>(h) || nb::isinstance<nb::str>(h) ||
                  nb::isinstance<nb::bytes>(h) ||
                  nb::isinstance<nb::bytearray>(h) ||
                  PyComplex_Check(h.ptr())) {
                throw std::invalid_argument(
                    "FeatureParams.from_options: expected real number, not "
                    "bool/str/bytes/complex");
              }
              if (PyObject *raw_dt = PyObject_GetAttrString(h.ptr(), "dtype")) {
                nb::object dt_obj = nb::steal<nb::object>(raw_dt);
                if (PyObject *raw_kind =
                        PyObject_GetAttrString(dt_obj.ptr(), "kind")) {
                  nb::object kind_obj = nb::steal<nb::object>(raw_kind);
                  std::string kind;
                  if (!nb::try_cast<std::string>(kind_obj, kind) ||
                      (kind != "i" && kind != "u" && kind != "f")) {
                    throw std::invalid_argument(
                        "FeatureParams.from_options: expected real numeric "
                        "scalar");
                  }
                } else {
                  PyErr_Clear();
                }
                if (PyObject *raw_ndim =
                        PyObject_GetAttrString(h.ptr(), "ndim")) {
                  nb::object ndim_obj = nb::steal<nb::object>(raw_ndim);
                  int nd = 0;
                  if (nb::try_cast<int>(ndim_obj, nd) && nd != 0) {
                    throw std::invalid_argument(
                        "FeatureParams.from_options: expected scalar number, "
                        "not array");
                  }
                } else {
                  PyErr_Clear();
                }
              } else {
                PyErr_Clear();
              }
              double v = 0.0;
              if (nb::try_cast<double>(h, v)) {
                return v;
              }
              nb::object float_fn = nb::builtins()["float"];
              return nb::cast<double>(float_fn(h));
            };

            auto py_to_int = [](nb::handle h) -> int {
              if (nb::isinstance<nb::bool_>(h) || nb::isinstance<nb::str>(h) ||
                  nb::isinstance<nb::bytes>(h) ||
                  nb::isinstance<nb::bytearray>(h) ||
                  PyComplex_Check(h.ptr())) {
                throw std::invalid_argument(
                    "FeatureParams.from_options: expected integer, not "
                    "bool/str/bytes/complex");
              }
              if (PyObject *raw_dt = PyObject_GetAttrString(h.ptr(), "dtype")) {
                nb::object dt_obj = nb::steal<nb::object>(raw_dt);
                if (PyObject *raw_kind =
                        PyObject_GetAttrString(dt_obj.ptr(), "kind")) {
                  nb::object kind_obj = nb::steal<nb::object>(raw_kind);
                  std::string kind;
                  if (!nb::try_cast<std::string>(kind_obj, kind) ||
                      (kind != "i" && kind != "u")) {
                    throw std::invalid_argument(
                        "FeatureParams.from_options: expected integer scalar");
                  }
                } else {
                  PyErr_Clear();
                }
                if (PyObject *raw_ndim =
                        PyObject_GetAttrString(h.ptr(), "ndim")) {
                  nb::object ndim_obj = nb::steal<nb::object>(raw_ndim);
                  int nd = 0;
                  if (nb::try_cast<int>(ndim_obj, nd) && nd != 0) {
                    throw std::invalid_argument(
                        "FeatureParams.from_options: expected scalar integer, "
                        "not array");
                  }
                } else {
                  PyErr_Clear();
                }
              } else {
                PyErr_Clear();
              }
              if (!PyIndex_Check(h.ptr())) {
                throw std::invalid_argument(
                    "FeatureParams.from_options: expected integer, got "
                    "non-integer");
              }
              PyObject *idx_obj = PyNumber_Index(h.ptr());
              if (idx_obj == nullptr) {
                throw nb::python_error();
              }
              nb::object idx = nb::steal<nb::object>(idx_obj);
              int64_t v = 0;
              if (!nb::try_cast<int64_t>(idx, v) ||
                  v < std::numeric_limits<int>::min() ||
                  v > std::numeric_limits<int>::max()) {
                throw std::out_of_range(
                    "FeatureParams.from_options: integer value out of range");
              }
              return static_cast<int>(v);
            };

            auto py_to_bool = [](nb::handle h) -> bool {
              if (nb::isinstance<nb::bool_>(h)) {
                return nb::cast<bool>(h);
              }
              if (PyObject *raw_dt = PyObject_GetAttrString(h.ptr(), "dtype")) {
                nb::object dt_obj = nb::steal<nb::object>(raw_dt);
                if (PyObject *raw_kind =
                        PyObject_GetAttrString(dt_obj.ptr(), "kind")) {
                  nb::object kind_obj = nb::steal<nb::object>(raw_kind);
                  std::string kind;
                  int nd = 0;
                  bool has_nd = false;
                  if (PyObject *raw_ndim =
                          PyObject_GetAttrString(h.ptr(), "ndim")) {
                    nb::object ndim_obj = nb::steal<nb::object>(raw_ndim);
                    has_nd = nb::try_cast<int>(ndim_obj, nd);
                  } else {
                    PyErr_Clear();
                  }
                  if (nb::try_cast<std::string>(kind_obj, kind) &&
                      kind == "b" && (!has_nd || nd == 0)) {
                    const int r = PyObject_IsTrue(h.ptr());
                    if (r < 0) throw nb::python_error();
                    return r != 0;
                  }
                } else {
                  PyErr_Clear();
                }
              } else {
                PyErr_Clear();
              }
              throw std::invalid_argument(
                  "FeatureParams.from_options: expected bool value");
            };

            auto numeric_equal = [](double a, double b) -> bool {
              if (std::isfinite(a) && std::isfinite(b)) {
                return std::abs(a - b) <= 1e-12;
              }
              return a == b;
            };

            auto resolve_pair_double = [&](const char *canon_key,
                                           const char *alias_key,
                                           double default_val) -> double {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const double c_val = py_to_double(c_raw);
                const double a_val = py_to_double(a_raw);
                if (!numeric_equal(c_val, a_val)) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_double(c_raw);
              if (has_a) return py_to_double(a_raw);
              return default_val;
            };

            auto resolve_pair_int = [&](const char *canon_key,
                                        const char *alias_key,
                                        int default_val) -> int {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const int c_val = py_to_int(c_raw);
                const int a_val = py_to_int(a_raw);
                if (c_val != a_val) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_int(c_raw);
              if (has_a) return py_to_int(a_raw);
              return default_val;
            };

            auto resolve_pair_bool = [&](const char *canon_key,
                                         const char *alias_key,
                                         bool default_val) -> bool {
              nb::object c_raw = get_opt(canon_key);
              nb::object a_raw = get_opt(alias_key);
              const bool has_c = !c_raw.is_none();
              const bool has_a = !a_raw.is_none();
              if (has_c && has_a) {
                const bool c_val = py_to_bool(c_raw);
                const bool a_val = py_to_bool(a_raw);
                if (c_val != a_val) {
                  throw std::invalid_argument(
                      std::string("Conflicting feature options: ") + canon_key +
                      " vs " + alias_key);
                }
                return c_val;
              }
              if (has_c) return py_to_bool(c_raw);
              if (has_a) return py_to_bool(a_raw);
              return default_val;
            };

            tvb::FeatureParams tmp;

            // band=(lo, hi) -> lo, hi
            bool has_lo = false;
            double lo_val = 0.0;
            bool has_hi = false;
            double hi_val = 0.0;
            nb::object lo_raw = get_opt("lo");
            if (!lo_raw.is_none()) {
              lo_val = py_to_double(lo_raw);
              has_lo = true;
            }
            nb::object hi_raw = get_opt("hi");
            if (!hi_raw.is_none()) {
              hi_val = py_to_double(hi_raw);
              has_hi = true;
            }
            nb::object band_raw = get_opt("band");
            if (!band_raw.is_none()) {
              if (nb::isinstance<nb::str>(band_raw) ||
                  nb::isinstance<nb::bytes>(band_raw) ||
                  nb::isinstance<nb::bytearray>(band_raw)) {
                throw std::invalid_argument(
                    "band option must be a 2-tuple (lo, hi)");
              }
              PyObject *raw_it = PyObject_GetIter(band_raw.ptr());
              if (raw_it == nullptr) {
                if (PyErr_ExceptionMatches(PyExc_TypeError)) {
                  PyErr_Clear();
                  throw std::invalid_argument(
                      "band option must be a 2-tuple (lo, hi)");
                }
                throw nb::python_error();
              }
              nb::iterator it = nb::steal<nb::iterator>(raw_it);
              std::vector<nb::object> band_seq;
              while (it != nb::iterator::sentinel()) {
                band_seq.push_back(nb::borrow<nb::object>(*it));
                ++it;
                if (band_seq.size() > 2u) break;
              }
              if (band_seq.size() != 2u) {
                throw std::invalid_argument(
                    "band option must be a 2-tuple (lo, hi)");
              }
              const double b_lo = py_to_double(band_seq[0]);
              const double b_hi = py_to_double(band_seq[1]);
              if (has_lo) {
                if (!numeric_equal(lo_val, b_lo)) {
                  throw std::invalid_argument(
                      "Conflicting feature options: band[0] vs lo");
                }
              } else {
                lo_val = b_lo;
                has_lo = true;
              }
              if (has_hi) {
                if (!numeric_equal(hi_val, b_hi)) {
                  throw std::invalid_argument(
                      "Conflicting feature options: band[1] vs hi");
                }
              } else {
                hi_val = b_hi;
                has_hi = true;
              }
            }
            nb::object has_band_raw = get_opt("has_band");
            if (!has_band_raw.is_none()) {
              const bool hb = py_to_bool(has_band_raw);
              if (hb && !(has_lo && has_hi)) {
                throw std::invalid_argument(
                    "FeatureParams.from_options: has_band=True requires both "
                    "lo and hi bounds");
              }
              tmp.has_band = hb;
            } else {
              tmp.has_band = (has_lo && has_hi);
            }
            tmp.lo = has_lo ? lo_val : 0.0;
            tmp.hi = has_hi ? hi_val : 0.0;

            // Paired aliases
            tmp.fc_shrinkage = resolve_pair_double(
                "fc_shrinkage", "shrinkage", kDefaultFcShrinkage);
            tmp.welch_nperseg = resolve_pair_int(
                "welch_nperseg", "nperseg", kDefaultWelchNperseg);
            tmp.welch_noverlap = resolve_pair_int(
                "welch_noverlap", "noverlap", kDefaultWelchNoverlap);
            tmp.welch_log = resolve_pair_bool(
                "welch_log", "log_psd", kDefaultWelchLog);

            bool is_surrogates = false;
            nb::object feat_opt = get_opt("feature");
            if (!feat_opt.is_none() && nb::isinstance<nb::str>(feat_opt) &&
                nb::cast<std::string>(feat_opt) == "surrogates") {
              is_surrogates = true;
            }
            if (!is_surrogates && all_strs && feat_strs.size() == 1u &&
                feat_strs[0] == "surrogates") {
              is_surrogates = true;
            }
            if (is_surrogates) {
              nb::object spt_raw = get_opt("soft_peak_temp");
              tmp.soft_peak_temp = spt_raw.is_none()
                                       ? kDefaultSoftPeakTemp
                                       : py_to_double(spt_raw);
            } else {
              tmp.soft_peak_temp = resolve_pair_double(
                  "soft_peak_temp", "temp", kDefaultSoftPeakTemp);
            }

            tmp.fcd_win_samples = resolve_pair_int(
                "fcd_win_samples", "window_len", kDefaultFcdWinSamples);
            tmp.fcd_step_samples = resolve_pair_int(
                "fcd_step_samples", "window_step", kDefaultFcdStepSamples);

            // Remaining scalar / vector / enum fields
            nb::object fs_raw = get_opt("fs");
            if (!fs_raw.is_none()) {
              if (is_mapping_obj(fs_raw)) {
                double sole_fs = 1.0;
                size_t count = 0u;
                nb::object items = fs_raw.attr("items")();
                for (nb::handle kv : items) {
                  nb::sequence pair = nb::borrow<nb::sequence>(kv);
                  const double fval = py_to_double(pair[1]);
                  if (needs_fs && (!std::isfinite(fval) || fval <= 0.0)) {
                    throw std::invalid_argument(
                        "fs must be finite and > 0 for spectral/coherence "
                        "features");
                  }
                  if (count == 0u) sole_fs = fval;
                  ++count;
                }
                if (count != 1u) {
                  throw std::invalid_argument(
                      "FeatureParams.from_options: fs mapping must contain "
                      "exactly one entry (resolve per-monitor fs before "
                      "constructing FeatureParams)");
                }
                tmp.fs = sole_fs;
                tmp.fs_explicit = true;
              } else {
                const double fs_val = py_to_double(fs_raw);
                if (needs_fs && (!std::isfinite(fs_val) || fs_val <= 0.0)) {
                  throw std::invalid_argument(
                      "fs must be finite and > 0 for spectral/coherence "
                      "features");
                }
                tmp.fs = fs_val;
                tmp.fs_explicit = true;
              }
            }

            nb::object bins_raw = get_opt("bins");
            if (!bins_raw.is_none()) tmp.bins = py_to_int(bins_raw);

            nb::object order_raw = get_opt("order");
            if (!order_raw.is_none()) tmp.order = py_to_int(order_raw);

            nb::object burn_raw = get_opt("burn_in_ms");
            if (!burn_raw.is_none()) tmp.burn_in_ms = py_to_double(burn_raw);

            nb::object win_raw = get_opt("windows_ms");
            if (!win_raw.is_none()) tmp.windows_ms = parse_windows_ms(win_raw);

            nb::object pt_raw = get_opt("peak_threshold");
            if (!pt_raw.is_none()) tmp.peak_threshold = py_to_double(pt_raw);

            nb::object pmd_raw = get_opt("peak_min_distance_ms");
            if (!pmd_raw.is_none()) {
              tmp.peak_min_distance_ms = py_to_double(pmd_raw);
            }

            nb::object sc_raw = get_opt("sc_tril");
            if (!sc_raw.is_none()) tmp.sc_tril = to_double_vec(sc_raw);

            nb::object sw_raw = get_opt("stft_win_samples");
            if (!sw_raw.is_none()) tmp.stft_win_samples = py_to_int(sw_raw);

            nb::object sh_raw = get_opt("stft_hop_samples");
            if (!sh_raw.is_none()) tmp.stft_hop_samples = py_to_int(sh_raw);

            nb::object sfm_raw = get_opt("stft_f_max_hz");
            if (!sfm_raw.is_none()) tmp.stft_f_max_hz = py_to_double(sfm_raw);

            tmp.spatial_reduction =
                nb_detail::parse_spatial_reduction<tvb::SpatialReduction>(
                    get_opt("spatial_reduction"));

            nb::object roi_raw = get_opt("roi_indices");
            if (!roi_raw.is_none()) {
              tmp.roi_indices = to_integer_vec<int32_t>(roi_raw);
            }

            tvb::validate_feature_params(tmp);
            return tmp;
          },
          nb::arg("options") = nb::none(), nb::arg("features") = nb::none());


  // -------------------------------------------------------------------------
  // Tier 2c: Batched FeaturePipeline extraction (_cpp.ir)
  // -------------------------------------------------------------------------
  m.def(
      "extract_pipeline_batch",
      [](nb::handle entries_h, int64_t n_sims, bool has_nan_fill,
         float nan_fill_value, int n_threads) -> nb::dict {
        if (n_sims < 0) {
          throw std::invalid_argument(
              "extract_pipeline_batch: n_sims must be >= 0");
        }
        const size_t n_sims_u = checked_int_cast<size_t>(n_sims);
        if (n_threads < 0) {
          throw std::invalid_argument(
              "extract_pipeline_batch: n_threads must be >= 0");
        }
        if (entries_h.is_none() || !is_non_string_sequence(entries_h)) {
          throw std::invalid_argument(
              "extract_pipeline_batch: entries must be a sequence of dicts");
        }

        nb::sequence seq = nb::borrow<nb::sequence>(entries_h);
        const size_t n_entries = nb::len(seq);
        std::vector<ContigFpView> data_views;
        data_views.reserve(n_entries);
        std::vector<ContigF64View> time_views;
        time_views.reserve(n_entries);
        std::vector<tvb::PipelineBatchEntry> entries;
        entries.reserve(n_entries);

        for (nb::handle item : seq) {
          if (!nb::isinstance<nb::dict>(item)) {
            throw std::invalid_argument(
                "extract_pipeline_batch: each entry must be a dict");
          }
          nb::dict d = nb::borrow<nb::dict>(item);
          auto get_key = [&d](const char *k) -> nb::object {
            return d.get(nb::str(k), nb::none());
          };

          nb::object data_obj = get_key("data");
          if (data_obj.is_none()) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry missing non-None 'data'");
          }
          ContigFpView dv = extract_contig_fp_view(
              data_obj, "extract_pipeline_batch entry['data']");
          if (dv.shape.size() != 5u) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry['data'] must be 5D (n_sims, "
                "n_time, n_voi, n_space, n_modes)");
          }
          if (dv.shape[0] != n_sims_u) {
            throw std::invalid_argument(
                "extract_pipeline_batch: entry n_sims mismatch");
          }
          for (size_t ax = 1u; ax < 5u; ++ax) {
            if (dv.shape[ax] >
                static_cast<size_t>(std::numeric_limits<int>::max())) {
              throw std::overflow_error(
                  "extract_pipeline_batch: entry dimension exceeds INT_MAX");
            }
          }

          tvb::PipelineBatchEntry e;
          e.n_sims = n_sims;
          e.n_time = static_cast<int>(dv.shape[1]);
          e.n_voi = static_cast<int>(dv.shape[2]);
          e.n_space = static_cast<int>(dv.shape[3]);
          e.n_modes = static_cast<int>(dv.shape[4]);
          if (dv.total_elems > 0u) {
            if (dv.is_f32) {
              e.data_f32 = dv.f32;
            } else {
              e.data_f64 = dv.f64;
            }
            data_views.push_back(std::move(dv));
          }

          nb::object voi_obj = get_key("voi_indices");
          if (!voi_obj.is_none()) {
            e.voi_indices = to_i32_vec(voi_obj);
          }

          nb::object cof_obj = get_key("check_only_finiteness");
          if (!cof_obj.is_none()) {
            e.check_only_finiteness =
                py_to_bool_safe(cof_obj, "check_only_finiteness");
          }

          nb::object fn_obj = get_key("feature_names");
          if (!fn_obj.is_none()) {
            e.feature_names = to_str_vec(fn_obj);
          }

          nb::object fp_obj = get_key("feature_params");
          if (!fp_obj.is_none()) {
            e.params = nb::cast<tvb::FeatureParams>(fp_obj);
          }

          nb::object ts_obj = get_key("times_shared");
          if (!ts_obj.is_none()) {
            e.times_shared = py_to_bool_safe(ts_obj, "times_shared");
          }

          nb::object tm_obj = get_key("times_ms");
          if (!tm_obj.is_none()) {
            ContigF64View tv = extract_contig_f64_view(
                tm_obj, "extract_pipeline_batch entry['times_ms']");
            if (e.times_shared) {
              if (tv.shape.size() != 1u ||
                  tv.shape[0] != static_cast<size_t>(e.n_time)) {
                throw std::invalid_argument(
                    "extract_pipeline_batch: times_ms must be 1D (n_time,) "
                    "when times_shared=True");
              }
            } else {
              if (tv.shape.size() != 2u || tv.shape[0] != n_sims_u ||
                  tv.shape[1] != static_cast<size_t>(e.n_time)) {
                throw std::invalid_argument(
                    "extract_pipeline_batch: times_ms must be 2D (n_sims, "
                    "n_time) when times_shared=False");
              }
            }
            if (tv.total_elems > 0u) {
              e.times_ms = tv.ptr;
              if ((fp_obj.is_none() || !e.params.fs_explicit) &&
                  e.times_shared && tv.total_elems >= 2u) {
                e.params.fs = ::tvb::detail::infer_fs_hz_from_times_ms_vec(
                    tv.ptr, tv.total_elems, e.params.fs);
              }
              time_views.push_back(std::move(tv));
            }
          }

          entries.push_back(std::move(e));
        }

        tvb::PipelineBatchResult res;
        {
          nb::gil_scoped_release nogil;
          res = tvb::extract_pipeline_batch(entries, n_sims, has_nan_fill,
                                            nan_fill_value, n_threads);
        }

        const size_t out_n_sims_u = checked_int_cast<size_t>(res.n_sims);
        const size_t fdim_u = checked_int_cast<size_t>(res.feature_dim);
        const std::vector<size_t> feat_shape = {out_n_sims_u, fdim_u};
        const size_t expected_feat =
            tvb::checked_mul_size(out_n_sims_u, fdim_u,
                                  "extract_pipeline_batch");
        if (res.features.size() != expected_feat) {
          throw std::runtime_error(
              "extract_pipeline_batch: features size mismatch (" +
              std::to_string(res.features.size()) + " vs " +
              std::to_string(expected_feat) + ")");
        }
        auto feat_arr =
            make_owned_ndarray<float>(std::move(res.features), feat_shape);

        if (res.sim_finite.size() != out_n_sims_u) {
          throw std::runtime_error(
              "extract_pipeline_batch: sim_finite size mismatch (" +
              std::to_string(res.sim_finite.size()) + " vs " +
              std::to_string(out_n_sims_u) + ")");
        }
        auto fin_arr = make_owned_array<bool>({out_n_sims_u});
        bool *fin_dst = fin_arr.data();
        for (size_t i = 0u; i < res.sim_finite.size(); ++i) {
          fin_dst[i] = (res.sim_finite[i] != 0u);
        }

        nb::dict out;
        out["features"] = nb::cast(feat_arr, nb::rv_policy::move);
        out["sim_finite"] = nb::cast(fin_arr, nb::rv_policy::move);
        out["entry_offsets"] = nb::cast(res.entry_offsets);
        out["entry_dims"] = nb::cast(res.entry_dims);
        out["entry_feature_widths"] = nb::cast(res.entry_feature_widths);
        out["feature_names"] = nb::cast(res.feature_names);
        out["stft_token_shape"] =
            res.has_stft_token_shape
                ? nb::object(nb::make_tuple(res.stft_token_shape.first,
                                            res.stft_token_shape.second))
                : nb::none();
        return out;
      },
      nb::arg("entries"), nb::arg("n_sims"), nb::arg("has_nan_fill") = false,
      nb::arg("nan_fill_value") = 0.0f, nb::arg("n_threads") = 0);


  // Registered after `tvb::FeatureParams` is in nanobind's type registry so the
  // default argument converts cleanly.
  parent.def("compute_features_v2", &::tvb::compute_features_v2_impl<float>,
             nb::arg("ts"), nb::arg("names"), nb::arg("params") = nb::none(),
             nb::arg("times_ms") = nb::none());
  parent.def("compute_features_v2", &::tvb::compute_features_v2_impl<double>,
             nb::arg("ts"), nb::arg("names"), nb::arg("params") = nb::none(),
             nb::arg("times_ms") = nb::none());

  parent.def(
      "kaspar_schuster_lz76",
      [](nb::object arr_obj) -> nb::object {
        if (nb::isinstance<nb::bool_>(arr_obj) ||
            nb::isinstance<nb::str>(arr_obj) ||
            nb::isinstance<nb::bytes>(arr_obj) ||
            nb::isinstance<nb::bytearray>(arr_obj)) {
          throw std::invalid_argument(
              "kaspar_schuster_lz76: expected 1D or 2D uint8/bool/integer array");
        }
        auto np = nb::module_::import_("numpy");
        nb::object raw = np.attr("asarray")(arr_obj);
        nb::object dt_obj = raw.attr("dtype");
        const std::string kind = nb::cast<std::string>(dt_obj.attr("kind"));
        if (kind != "u" && kind != "i" && kind != "b") {
          throw std::invalid_argument(
              "kaspar_schuster_lz76: expected uint8/bool/integer array, got " +
              nb::cast<std::string>(dt_obj.attr("name")));
        }
        const int ndim = nb::cast<int>(raw.attr("ndim"));
        if (ndim != 1 && ndim != 2) {
          throw std::invalid_argument(
              "kaspar_schuster_lz76: expected 1D uint8 or 2D (T, C) uint8 array");
        }
        const size_t size = nb::cast<size_t>(raw.attr("size"));
        const size_t itemsize = nb::cast<size_t>(dt_obj.attr("itemsize"));
        if (size > 0u && (kind == "i" || (kind == "u" && itemsize > 1u))) {
          if (kind == "i") {
            const int64_t mn =
                nb::cast<int64_t>(raw.attr("min")().attr("item")());
            const int64_t mx =
                nb::cast<int64_t>(raw.attr("max")().attr("item")());
            if (mn < 0 || mx > 255) {
              throw std::invalid_argument(
                  "kaspar_schuster_lz76: integer values must lie in [0, 255]");
            }
          } else {
            const uint64_t mx =
                nb::cast<uint64_t>(raw.attr("max")().attr("item")());
            if (mx > 255u) {
              throw std::invalid_argument(
                  "kaspar_schuster_lz76: integer values must lie in [0, 255]");
            }
          }
        }
        nb::object c_obj =
            np.attr("ascontiguousarray")(raw, nb::arg("dtype") = "uint8");
        if (ndim == 1) {
          auto a1 = nb::cast<
              nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>, nb::c_contig>>(
              c_obj);
          double val = 0.0;
          {
            nb::gil_scoped_release nogil;
            val = ::tvb::ks_lz76_norm_1d(a1.data(), a1.shape(0));
          }
          return nb::cast(val);
        }
        if (ndim == 2) {
          auto a2 = nb::cast<
              nb::ndarray<nb::numpy, const uint8_t, nb::ndim<2>, nb::c_contig>>(
              c_obj);
          const size_t n_t = a2.shape(0);
          const size_t n_c = a2.shape(1);
          std::vector<double> out(n_c, 0.0);
          {
            nb::gil_scoped_release nogil;
            const uint8_t *src = a2.data();
            if (n_c == 1u) {
              out[0] = ::tvb::ks_lz76_norm_1d(src, n_t);
            } else {
              ::tvb::core::parallel_for_index(
                  static_cast<int64_t>(n_c), 0,
                  [&](int64_t ci) {
                    const size_t c = static_cast<size_t>(ci);
                    std::vector<uint8_t> col(n_t);
                    for (size_t t = 0u; t < n_t; ++t) {
                      col[t] = src[t * n_c + c];
                    }
                    out[c] = ::tvb::ks_lz76_norm_1d(col.data(), n_t);
                  });
            }
          }
          return nb::cast(make_owned_ndarray<double>(std::move(out), {n_c}),
                          nb::rv_policy::move);
        }
        throw std::invalid_argument(
            "kaspar_schuster_lz76: expected 1D uint8 or 2D (T, C) uint8 array");
      },
      nb::arg("arr"));

  parent.def(
      "apply_balloon_windkessel_batch",
      &::tvb::apply_balloon_windkessel_batch_impl,
      nb::arg("neural"), nb::arg("dt_ms"), nb::arg("tr_ms") = nb::none(),
      nb::arg("kappa") = 1.0 / 0.65, nb::arg("gamma") = 1.0 / 0.41,
      nb::arg("tau") = 0.98, nb::arg("alpha") = 0.32, nb::arg("rho") = 0.4,
      nb::arg("v0") = 0.04, nb::arg("k1") = 4.3 * 40.3 * 0.4 * 0.04,
      nb::arg("k2") = 1.0 * 25.0 * 0.4 * 0.04, nb::arg("k3") = 0.0,
      nb::arg("epsilon") = 1.0, nb::arg("drive_baseline") = 0.0,
      nb::arg("drive_scale") = 1.0, nb::arg("substeps") = 1,
      nb::arg("scheme") = "clamped_euler", nb::arg("preset") = nb::none(),
      nb::arg("readout") = nb::none());

}

}  // namespace tvb::ir
