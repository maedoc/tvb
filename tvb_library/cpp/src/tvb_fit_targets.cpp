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

/// @file tvb_fit_targets.cpp
/// @brief Differentiable fitting loss targets and exact reverse-mode cotangent pullbacks.

#include "tvb/fit/tvb_fit_targets.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvb::fit::feat {

LossKind parse_loss_kind(const std::string &name) {
  std::string low;
  low.reserve(name.size());
  for (unsigned char ch : name) {
    low.push_back(static_cast<char>(std::tolower(ch)));
  }
  if (low == "mse") return LossKind::Mse;
  if (low == "l1") return LossKind::L1;
  if (low == "huber") return LossKind::Huber;
  if (low == "zscore_mse") return LossKind::ZscoreMse;
  if (low == "pearson") return LossKind::Pearson;
  if (low == "cosine") return LossKind::Cosine;
  if (low == "envelope_phase") return LossKind::EnvelopePhase;
  if (low == "rmse") return LossKind::Rmse;
  throw std::invalid_argument("Unsupported loss kind '" + name + "'");
}

namespace detail {

size_t checked_shape_size(const std::vector<size_t> &shape, const char *ctx) {
  if (shape.empty()) return 1u;
  size_t total = 1u;
  for (size_t d : shape) {
    if (d != 0u && total > std::numeric_limits<size_t>::max() / d) {
      throw std::overflow_error(std::string(ctx) + ": shape size overflow");
    }
    total *= d;
  }
  return total;
}

std::vector<size_t> resolve_explicit_shape(const std::vector<double> &buf,
                                           const std::vector<size_t> &shape,
                                           const char *ctx) {
  if (shape.empty()) {
    return {buf.size()};
  }
  const size_t expected = checked_shape_size(shape, ctx);
  if (buf.size() != expected) {
    throw std::invalid_argument(std::string(ctx) + ": buffer size (" +
                                std::to_string(buf.size()) +
                                ") does not match shape product (" +
                                std::to_string(expected) + ")");
  }
  return shape;
}

void check_all_finite(const std::vector<double> &vals, const std::string &msg) {
  for (double v : vals) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument(msg);
    }
  }
}

void reject_if_non_differentiable_feature(const std::string &fn) {
  if (fn == "zero_crossing") {
    throw std::invalid_argument(
        "FeatureTarget('zero_crossing') is piecewise constant and non-differentiable; "
        "use FeatureTarget('surrogates') (smooth zero-crossing surrogate) instead.");
  }
  if (fn == "peak_freq") {
    throw std::invalid_argument(
        "FeatureTarget('peak_freq') uses discrete argmax; "
        "use FeatureTarget('soft_peak_freq') instead.");
  }
  if (fn == "n_peaks") {
    throw std::invalid_argument(
        "FeatureTarget('n_peaks') uses discrete threshold peak counting; "
        "use FeatureTarget('soft_peak_freq') or FeatureTarget('surrogates') instead.");
  }
  if (fn == "first_peak_time") {
    throw std::invalid_argument(
        "FeatureTarget('first_peak_time') uses discrete peak indexing; "
        "use FeatureTarget('temporal_centroid') or FeatureTarget('soft_peak_freq') instead.");
  }
  if (fn == "mean_ibi") {
    throw std::invalid_argument(
        "FeatureTarget('mean_ibi') uses discrete peak detection; "
        "use FeatureTarget('soft_peak_freq') instead.");
  }
  if (fn == "stft_tokens") {
    throw std::invalid_argument(
        "FeatureTarget('stft_tokens') produces high-dimensional spectrogram tokens; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_coherence') instead.");
  }
  if (fn == "spectrum_stats") {
    throw std::invalid_argument(
        "FeatureTarget('spectrum_stats') includes discrete argmax peak frequency; "
        "use FeatureTarget('spectral_centroid') or FeatureTarget('soft_peak_freq') instead.");
  }
  if (fn == "spectrum_auc") {
    throw std::invalid_argument(
        "FeatureTarget('spectrum_auc') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') with lo/hi band options instead.");
  }
  if (fn == "spectrum_moments") {
    throw std::invalid_argument(
        "FeatureTarget('spectrum_moments') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_centroid') instead.");
  }
  if (fn == "min" || fn == "calc_min" || fn == "max" || fn == "calc_max") {
    throw std::invalid_argument(
        "FeatureTarget('" + fn +
        "') is pointwise non-smooth; use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead.");
  }
  if (fn == "median" || fn == "calc_median") {
    throw std::invalid_argument(
        "FeatureTarget('" + fn +
        "') is an order statistic; use FeatureTarget('mean') or FeatureTarget('temporal_moments') instead.");
  }
  if (fn == "interq_range") {
    throw std::invalid_argument(
        "FeatureTarget('interq_range') is a quantile difference; "
        "use FeatureTarget('iqr'), FeatureTarget('std'), or FeatureTarget('var') instead.");
  }
  if (fn == "entropy" || fn == "calc_entropy") {
    throw std::invalid_argument(
        "FeatureTarget('" + fn +
        "') uses discontinuous histogram binning; use FeatureTarget('temporal_moments') or FeatureTarget('welch_psd') instead.");
  }
  if (fn == "burstiness") {
    throw std::invalid_argument(
        "FeatureTarget('burstiness') is event-threshold based; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead.");
  }
  if (fn == "skew" || fn == "fcd" || fn == "mean_abs_dev") {
    return;
  }
  const tvb::ir::FeatureSpec *sp = tvb::ir::FeatureRegistry::instance().find(fn);
  if (sp == nullptr) {
    throw std::invalid_argument("Unsupported FeatureTarget feature '" + fn + "'");
  }
  if (!sp->supports_fit_target || !sp->is_differentiable) {
    const std::string alt = sp->differentiable_alternative.empty()
                                ? ""
                                : (" Use '" + sp->differentiable_alternative + "' instead.");
    throw std::invalid_argument("Feature '" + fn +
                                "' is not differentiable in FeatureTarget." + alt);
  }
}

namespace {

bool is_spatial_feature(const std::string &fn) {
  return fn == "fc" || fn == "fc_tril" || fn == "fc_corrcoef_tril" ||
         fn == "fc_fisher_z" || fn == "fc_eigenspectrum" ||
         fn == "fc_summary" || fn == "fc_sc_corr" || fn == "fcd" ||
         fn == "fcd_wasserstein" || fn == "fcd_summary" ||
         fn == "coherence" || fn == "spectral_coherence" ||
         fn == "band_coherence" || fn == "kuramoto" ||
         fn == "kuramoto_sync";
}

double infer_fs_hz_from_times_ms(const double *times, size_t n_times,
                                 double default_fs = 1000.0) {
  if (times == nullptr || n_times < 2u) {
    return default_fs;
  }
  std::vector<double> dts;
  dts.reserve(n_times - 1u);
  for (size_t i = 0u; i + 1u < n_times; ++i) {
    const double d = times[i + 1u] - times[i];
    if (std::isfinite(d) && d > 0.0) {
      dts.push_back(d);
    }
  }
  if (dts.empty()) {
    return default_fs;
  }
  std::sort(dts.begin(), dts.end());
  const size_t n = dts.size();
  const double med_dt =
      ((n % 2u) == 1u) ? dts[n / 2u] : 0.5 * (dts[n / 2u - 1u] + dts[n / 2u]);
  if (std::isfinite(med_dt) && med_dt > 0.0) {
    return 1000.0 / med_dt;
  }
  return default_fs;
}

double resolve_effective_fs(const FeatureOptions &opt, const double *times,
                            size_t n_times) {
  if (opt.fs.has_value()) {
    const double fs = *opt.fs;
    if (!std::isfinite(fs) || fs <= 0.0) {
      throw std::invalid_argument(
          "FeatureOptions.fs must be positive and finite");
    }
    return fs;
  }
  if (opt.dt.has_value()) {
    const double dt = *opt.dt;
    if (!std::isfinite(dt) || dt < 0.0) {
      throw std::invalid_argument("FeatureOptions.dt must be finite and >= 0");
    }
    return 1000.0 / std::max(dt, 1e-12);
  }
  return infer_fs_hz_from_times_ms(times, n_times, 1000.0);
}

std::vector<double> align_target_shape(const std::vector<double> &target,
                                       const std::vector<size_t> &target_shape,
                                       const std::vector<size_t> &ref_shape,
                                       const std::string &name) {
  const std::vector<size_t> tgt_sh =
      resolve_explicit_shape(target, target_shape, name.c_str());
  check_all_finite(target, name + ": target contains non-finite values");
  if (tgt_sh == ref_shape) {
    return target;
  }
  const size_t ref_size = checked_shape_size(ref_shape, name.c_str());
  if (ref_shape.size() == 1u &&
      (tgt_sh.size() == 2u || tgt_sh.size() == 3u) &&
      target.size() == ref_size) {
    return target;
  }
  std::vector<size_t> tgt_ns;
  tgt_ns.reserve(tgt_sh.size());
  for (size_t d : tgt_sh) {
    if (d != 1u) tgt_ns.push_back(d);
  }
  std::vector<size_t> ref_ns;
  ref_ns.reserve(ref_shape.size());
  for (size_t d : ref_shape) {
    if (d != 1u) ref_ns.push_back(d);
  }
  if (tgt_ns != ref_ns) {
    throw std::invalid_argument(name + " shape mismatch");
  }
  if (tgt_sh.size() >= 2u && ref_shape.size() >= 2u && tgt_sh[0] > 1u &&
      ref_shape[0] > 1u && tgt_sh[0] != ref_shape[0]) {
    throw std::invalid_argument(name + " leading-axis mismatch");
  }
  return target;
}

std::vector<double> broadcast_weights(const std::vector<double> &weights,
                                      const std::vector<size_t> &weights_shape,
                                      const std::vector<size_t> &ref_shape,
                                      const std::string &name) {
  const std::vector<size_t> w_sh =
      resolve_explicit_shape(weights, weights_shape, name.c_str());
  check_all_finite(weights, name + ": weights contain non-finite values");
  if (w_sh == ref_shape) {
    return weights;
  }
  if (w_sh.size() <= ref_shape.size()) {
    const size_t ndim = ref_shape.size();
    const size_t pad = ndim - w_sh.size();
    bool compat = true;
    std::vector<size_t> w_pad(ndim, 1u);
    for (size_t i = 0u; i < w_sh.size(); ++i) {
      w_pad[pad + i] = w_sh[i];
    }
    for (size_t i = 0u; i < ndim; ++i) {
      if (w_pad[i] != ref_shape[i] && w_pad[i] != 1u) {
        compat = false;
        break;
      }
    }
    if (compat) {
      const size_t out_sz = checked_shape_size(ref_shape, name.c_str());
      std::vector<double> out(out_sz);
      if (out_sz == 0u) return out;
      std::vector<size_t> w_strides(ndim, 0u);
      size_t stride = 1u;
      for (size_t idx = ndim; idx-- > 0u;) {
        w_strides[idx] = (w_pad[idx] == 1u) ? 0u : stride;
        stride *= w_pad[idx];
      }
      for (size_t linear = 0u; linear < out_sz; ++linear) {
        size_t rem = linear;
        size_t w_off = 0u;
        for (size_t idx = ndim; idx-- > 0u;) {
          const size_t dim = ref_shape[idx];
          const size_t coord = rem % dim;
          rem /= dim;
          w_off += coord * w_strides[idx];
        }
        out[linear] = weights[w_off];
      }
      return out;
    }
  }
  return align_target_shape(weights, weights_shape, ref_shape, name);
}

LossVjpResult combine_feature_loss(
    const std::vector<double> &feat, const std::vector<size_t> &feat_shape,
    const std::vector<double> &target, const std::vector<size_t> &target_shape,
    LossKind loss, double delta, double eps, const std::vector<double> &weights,
    const std::vector<size_t> &weights_shape) {
  std::vector<double> t;
  const std::vector<size_t> eff_tgt_sh =
      resolve_explicit_shape(target, target_shape, "FeatureTarget");
  // Support 1D/column spectral template broadcasting for per-ROI mean Pearson (e.g., Cauchy PSD template).
  if (loss == LossKind::Pearson && feat_shape.size() == 2u &&
      feat_shape[1] > 1u &&
      ((eff_tgt_sh.size() == 1u && eff_tgt_sh[0] == feat_shape[0]) ||
       (eff_tgt_sh.size() == 2u && eff_tgt_sh[0] == feat_shape[0] &&
        eff_tgt_sh[1] == 1u))) {
    check_all_finite(target, "FeatureTarget: target contains non-finite values");
    const size_t F = feat_shape[0];
    const size_t C = feat_shape[1];
    t.resize(F * C);
    for (size_t k = 0u; k < F; ++k) {
      const double tv = target[k];
      for (size_t c = 0u; c < C; ++c) t[k * C + c] = tv;
    }
  } else {
    t = align_target_shape(target, target_shape, feat_shape, "FeatureTarget");
  }
  size_t T_loss = feat_shape[0];
  size_t C_loss = 1u;
  if (feat_shape.size() > 1u) {
    for (size_t i = 1u; i < feat_shape.size(); ++i) {
      C_loss *= feat_shape[i];
    }
  }

  if (weights.empty() && !weights_shape.empty()) {
    (void)resolve_explicit_shape(weights, weights_shape,
                                 "FeatureTarget weights");
    throw std::invalid_argument(
        "FeatureTarget weights: empty weights with non-empty shape");
  }

  if (loss != LossKind::Mse && loss != LossKind::Rmse &&
      (!weights.empty() || !weights_shape.empty())) {
    throw std::invalid_argument(
        "FeatureTarget weights are only supported with loss='mse' or loss='rmse'");
  }
  switch (loss) {
    case LossKind::Mse:
    case LossKind::Rmse: {
      std::vector<double> w_aligned;
      const double *w_ptr = nullptr;
      if (!weights.empty() || !weights_shape.empty()) {
        w_aligned = broadcast_weights(weights, weights_shape, feat_shape,
                                      "FeatureTarget weights");
        if (loss == LossKind::Rmse) {
          for (double wv : w_aligned) {
            if (!std::isfinite(wv) || wv < 0.0) {
              throw std::invalid_argument(
                  "FeatureTarget loss='rmse' requires finite non-negative weights");
            }
          }
        }
        w_ptr = w_aligned.data();
      }
      LossVjpResult r =
          loss_mse_vjp(feat.data(), t.data(), T_loss, C_loss, w_ptr);
      if (loss == LossKind::Rmse) {
        const double rmse = std::sqrt(std::max(r.loss, 0.0) + 1e-16);
        const double sc = 0.5 / rmse;
        r.loss = rmse;
        for (double &g : r.grad) g *= sc;
      }
      return r;
    }
    case LossKind::L1:
      return loss_l1_vjp(feat.data(), t.data(), T_loss, C_loss, eps);
    case LossKind::Huber:
      return loss_huber_vjp(feat.data(), t.data(), T_loss, C_loss, delta);
    case LossKind::Cosine:
      return loss_cosine_distance_vjp(feat.data(), t.data(), T_loss, C_loss,
                                      eps);
    case LossKind::Pearson:
      return loss_pearson_corr_vjp(feat.data(), t.data(), T_loss, C_loss, eps);
    case LossKind::ZscoreMse:
      return loss_zscore_mse_vjp(feat.data(), t.data(), T_loss, C_loss, eps);
    case LossKind::EnvelopePhase:
      throw std::invalid_argument(
          "Unsupported FeatureTarget loss 'envelope_phase'");
  }
  throw std::invalid_argument("Unsupported FeatureTarget loss kind");
}

struct LinearQuantileSubgrad {
  double val = 0.0;
  size_t i_lo = 0u;
  double w_lo = 1.0;
  size_t i_hi = 0u;
  double w_hi = 0.0;
};

LinearQuantileSubgrad linear_quantile_from_sorted_order(
    const double *col, const std::vector<size_t> &order, double q) {
  const size_t n = order.size();
  if (col == nullptr || n == 0u || !(q >= 0.0 && q <= 1.0)) {
    throw std::invalid_argument("linear_quantile_and_weights: invalid input");
  }
  const double pos = q * static_cast<double>(n - 1u);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(n - 1u, lo + 1u);
  const double frac = pos - static_cast<double>(lo);
  const size_t i_lo = order[lo];
  const size_t i_hi = order[hi];
  if (hi == lo) {
    return {col[i_lo], i_lo, 1.0, i_hi, 0.0};
  }
  const double val = (1.0 - frac) * col[i_lo] + frac * col[i_hi];
  return {val, i_lo, 1.0 - frac, i_hi, frac};
}

LinearQuantileSubgrad linear_quantile_and_weights(const double *col, size_t n,
                                                  double q) {
  if (col == nullptr || n == 0u || !(q >= 0.0 && q <= 1.0)) {
    throw std::invalid_argument("linear_quantile_and_weights: invalid input");
  }
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return nan_safe_less(col[a], col[b]);
  });
  return linear_quantile_from_sorted_order(col, order, q);
}

std::vector<size_t> select_spectral_bins(const std::vector<double> &freqs,
                                         const FeatureOptions &opt,
                                         bool welch_rules) {
  const size_t n_freqs = freqs.size();
  if (n_freqs == 0u) {
    throw std::invalid_argument("Spectral frequency grid is empty");
  }
  if (opt.lo.has_value() && !std::isfinite(*opt.lo)) {
    throw std::invalid_argument(
        "Spectral frequency bound 'lo' must be finite");
  }
  if (opt.hi.has_value() && !std::isfinite(*opt.hi)) {
    throw std::invalid_argument(
        "Spectral frequency bound 'hi' must be finite");
  }
  if (opt.lo.has_value() && opt.hi.has_value() && *opt.lo > *opt.hi) {
    throw std::invalid_argument("Spectral frequency bounds require lo <= hi");
  }

  if (opt.freq_mask_indices.has_value()) {
    const auto &idxs = *opt.freq_mask_indices;
    if (idxs.empty()) {
      throw std::invalid_argument(
          "Spectral frequency index selection matched 0 bins.");
    }
    std::vector<size_t> sel;
    sel.reserve(idxs.size());
    for (int64_t idx : idxs) {
      if (idx < 0 || idx >= static_cast<int64_t>(n_freqs)) {
        throw std::invalid_argument("Spectral freq_mask index out of range");
      }
      sel.push_back(static_cast<size_t>(idx));
    }
    return sel;
  }

  if (opt.freq_mask_bool.has_value()) {
    const auto &mask = *opt.freq_mask_bool;
    if (mask.size() != n_freqs) {
      throw std::invalid_argument(
          "Spectral bool freq_mask length does not match frequency bins");
    }
    const bool apply_welch_band =
        welch_rules && (opt.lo.has_value() || opt.hi.has_value());
    std::vector<size_t> sel;
    for (size_t k = 0u; k < n_freqs; ++k) {
      if (mask[k] == 0u) continue;
      if (apply_welch_band) {
        if (opt.lo.has_value() && freqs[k] < *opt.lo - 1e-12) continue;
        if (opt.hi.has_value() && freqs[k] > *opt.hi + 1e-12) continue;
      }
      sel.push_back(k);
    }
    if (sel.empty()) {
      throw std::invalid_argument(
          "Spectral frequency selection matched 0 bins.");
    }
    return sel;
  }

  if (opt.lo.has_value() || opt.hi.has_value()) {
    const double tol = welch_rules ? 1e-12 : 0.0;
    std::vector<size_t> sel;
    for (size_t k = 0u; k < n_freqs; ++k) {
      if (opt.lo.has_value() && freqs[k] < *opt.lo - tol) continue;
      if (opt.hi.has_value() && freqs[k] > *opt.hi + tol) continue;
      sel.push_back(k);
    }
    if (sel.empty()) {
      throw std::invalid_argument("Frequency band matched 0 bins.");
    }
    return sel;
  }

  std::vector<size_t> all(n_freqs);
  std::iota(all.begin(), all.end(), size_t{0});
  return all;
}

std::string to_lower_ascii(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

const double *checked_grad_ptr(const std::string &feature,
                               const double *grad_feat, size_t grad_feat_len,
                               size_t expected_len) {
  if (grad_feat == nullptr) return nullptr;
  if (grad_feat_len != 0u && grad_feat_len != expected_len) {
    throw std::invalid_argument(
        "compute_feature_vjp_2d: grad_feat length mismatch for '" + feature +
        "'");
  }
  return grad_feat;
}

FeatureVjp2dResult periodogram_psd_vjp_2d(
    const double *y, size_t T, size_t C, const double *grad_feat,
    size_t grad_feat_len, const FeatureOptions &opt, const char *taper_default,
    const std::string &feature_name) {
  const double fs = resolve_effective_fs(opt, nullptr, 0u);
  const double fs_eff = std::max(fs, 1e-12);
  const double eps = opt.eps.value_or(1e-12);
  if (!(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("periodogram_psd: eps must be finite > 0");
  }
  if (opt.log_psd && !(opt.log_eps > 0.0 && std::isfinite(opt.log_eps))) {
    throw std::invalid_argument("periodogram_psd: log_eps must be finite > 0");
  }
  const std::string taper_s =
      to_lower_ascii(opt.taper.value_or(taper_default));
  if (taper_s != "hann" && taper_s != "rect") {
    throw std::invalid_argument("periodogram_psd: unknown taper '" + taper_s +
                                "' (expected 'hann' or 'rect')");
  }

  std::vector<double> win(T, 1.0);
  if (taper_s == "hann" && T > 1u) {
    constexpr double kPi = 3.1415926535897932384626433832795;
    const double inv_T_win = 1.0 / static_cast<double>(T);
    for (size_t n = 0u; n < T; ++n) {
      win[n] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) *
                                     inv_T_win));
    }
  }
  double win_sq_sum = 0.0;
  for (double w : win) win_sq_sum += w * w;
  const double w_norm = std::max(win_sq_sum * fs_eff, 1e-24);

  const size_t n_freqs = T / 2u + 1u;
  std::vector<double> freqs_all(n_freqs);
  for (size_t k = 0u; k < n_freqs; ++k) {
    freqs_all[k] = static_cast<double>(k) * fs_eff / static_cast<double>(T);
  }
  const std::vector<size_t> sel_bins =
      select_spectral_bins(freqs_all, opt, /*welch_rules=*/false);
  const size_t F_sel = sel_bins.size();
  const size_t expected_len =
      tvb::detail::checked_mul(F_sel, C, "periodogram_psd: feature size");
  const double *gf =
      checked_grad_ptr(feature_name, grad_feat, grad_feat_len, expected_len);

  const double inv_T = 1.0 / static_cast<double>(T);
  std::vector<double> yw(T);
  std::vector<std::complex<double>> all_spec(C * n_freqs);
  std::vector<double> P_full(n_freqs * C, 0.0);
  std::vector<std::complex<double>> spec;

  for (size_t c = 0u; c < C; ++c) {
    double mean_c = 0.0;
    if (opt.detrend_mean) {
      for (size_t t = 0u; t < T; ++t) mean_c += y[t * C + c];
      mean_c *= inv_T;
    }
    for (size_t t = 0u; t < T; ++t) {
      yw[t] = (y[t * C + c] - mean_c) * win[t];
    }
    rfft_forward(yw.data(), T, spec);
    for (size_t k = 0u; k < n_freqs; ++k) {
      all_spec[c * n_freqs + k] = spec[k];
      const double one_sided =
          (k == 0u || (k + 1u == n_freqs && (T % 2u) == 0u)) ? 1.0 : 2.0;
      const double re = spec[k].real();
      const double im = spec[k].imag();
      P_full[k * C + c] = one_sided * (re * re + im * im) / w_norm;
    }
  }

  std::vector<double> P_band(F_sel * C);
  for (size_t k = 0u; k < F_sel; ++k) {
    const size_t src_k = sel_bins[k];
    for (size_t c = 0u; c < C; ++c) {
      P_band[k * C + c] = P_full[src_k * C + c];
    }
  }

  std::vector<double> tot(C, 0.0);
  std::vector<double> P_out(F_sel * C);
  if (opt.normalize) {
    for (size_t c = 0u; c < C; ++c) {
      double s = 0.0;
      for (size_t k = 0u; k < F_sel; ++k) s += P_band[k * C + c];
      tot[c] = s + eps;
      const double inv_tot = 1.0 / tot[c];
      for (size_t k = 0u; k < F_sel; ++k) {
        P_out[k * C + c] = P_band[k * C + c] * inv_tot;
      }
    }
  } else {
    P_out = P_band;
  }

  FeatureVjp2dResult res;
  res.feat_shape = {F_sel, C};
  res.features.resize(F_sel * C);
  if (opt.log_psd) {
    for (size_t i = 0u; i < F_sel * C; ++i) {
      res.features[i] = std::log(P_out[i] + opt.log_eps);
    }
  } else {
    res.features = P_out;
  }
  res.grad_input.assign(T * C, 0.0);
  if (gf == nullptr) return res;

  std::vector<double> gp_out(F_sel * C);
  if (opt.log_psd) {
    for (size_t i = 0u; i < F_sel * C; ++i) {
      gp_out[i] = gf[i] / (P_out[i] + opt.log_eps);
    }
  } else {
    std::copy_n(gf, F_sel * C, gp_out.begin());
  }

  std::vector<double> gp_band(F_sel * C);
  if (opt.normalize) {
    for (size_t c = 0u; c < C; ++c) {
      double dot_c = 0.0;
      for (size_t k = 0u; k < F_sel; ++k) {
        dot_c += gp_out[k * C + c] * P_out[k * C + c];
      }
      const double inv_tot = 1.0 / tot[c];
      for (size_t k = 0u; k < F_sel; ++k) {
        gp_band[k * C + c] = (gp_out[k * C + c] - dot_c) * inv_tot;
      }
    }
  } else {
    gp_band = std::move(gp_out);
  }

  std::vector<double> gp_full(n_freqs * C, 0.0);
  for (size_t k = 0u; k < F_sel; ++k) {
    const size_t dst_k = sel_bins[k];
    for (size_t c = 0u; c < C; ++c) {
      gp_full[dst_k * C + c] += gp_band[k * C + c];
    }
  }

  std::vector<std::complex<double>> gspec(n_freqs);
  std::vector<double> gyw(T), gyd(T);
  const double two_over_wn = 2.0 / w_norm;
  for (size_t c = 0u; c < C; ++c) {
    for (size_t k = 0u; k < n_freqs; ++k) {
      const double one_sided =
          (k == 0u || (k + 1u == n_freqs && (T % 2u) == 0u)) ? 1.0 : 2.0;
      gspec[k] = (gp_full[k * C + c] * one_sided * two_over_wn) *
                 all_spec[c * n_freqs + k];
    }
    std::fill(gyw.begin(), gyw.end(), 0.0);
    rfft_backward(gspec.data(), T, gyw.data());
    double mean_g = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      gyd[t] = gyw[t] * win[t];
      mean_g += gyd[t];
    }
    if (opt.detrend_mean) {
      mean_g *= inv_T;
      for (size_t t = 0u; t < T; ++t) gyd[t] -= mean_g;
    }
    for (size_t t = 0u; t < T; ++t) res.grad_input[t * C + c] = gyd[t];
  }
  return res;
}

FeatureVjp2dResult vjp_mean_2d(const double *y, size_t T, size_t C,
                               const double *gf) {
  const double inv_T = 1.0 / static_cast<double>(T);
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) res.features[c] += y[t * C + c];
  }
  for (size_t c = 0u; c < C; ++c) res.features[c] *= inv_T;
  if (gf != nullptr) {
    for (size_t t = 0u; t < T; ++t) {
      for (size_t c = 0u; c < C; ++c) res.grad_input[t * C + c] = gf[c] * inv_T;
    }
  }
  return res;
}

FeatureVjp2dResult vjp_var_2d(const double *y, size_t T, size_t C,
                              const double *gf) {
  const double inv_T = 1.0 / static_cast<double>(T);
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  std::vector<double> mu(C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) mu[c] += y[t * C + c];
  }
  for (size_t c = 0u; c < C; ++c) mu[c] *= inv_T;
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double d = y[t * C + c] - mu[c];
      res.features[c] += d * d;
    }
  }
  for (size_t c = 0u; c < C; ++c) res.features[c] *= inv_T;
  if (gf != nullptr) {
    for (size_t t = 0u; t < T; ++t) {
      for (size_t c = 0u; c < C; ++c) {
        res.grad_input[t * C + c] =
            2.0 * inv_T * gf[c] * (y[t * C + c] - mu[c]);
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_temporal_moment_variant_2d(
    const std::string &feature, const double *y, size_t T, size_t C,
    const double *grad_feat, size_t grad_feat_len, const FeatureOptions &opt) {
  const double eps = opt.eps.value_or(1e-6);
  if (feature == "temporal_moments") {
    const double *gf = checked_grad_ptr(feature, grad_feat, grad_feat_len, 5u * C);
    FeatureVjpResult r = temporal_moments_vjp(y, T, C, gf, eps);
    return {std::move(r.features), {size_t{5}, C}, std::move(r.grad_input)};
  }
  size_t row = 1u;
  if (feature == "skewness" || feature == "skew") {
    row = 2u;
  } else if (feature == "kurtosis") {
    row = 3u;
  } else if (feature == "log_power") {
    row = 4u;
  }
  const double *gf = checked_grad_ptr(feature, grad_feat, grad_feat_len, C);
  std::vector<double> g5;
  if (gf != nullptr) {
    g5.assign(5u * C, 0.0);
    std::copy_n(gf, C, g5.begin() + static_cast<ptrdiff_t>(row * C));
  }
  FeatureVjpResult r =
      temporal_moments_vjp(y, T, C, gf ? g5.data() : nullptr, eps);
  FeatureVjp2dResult out;
  out.feat_shape = {C};
  out.features.assign(
      r.features.begin() + static_cast<ptrdiff_t>(row * C),
      r.features.begin() + static_cast<ptrdiff_t>((row + 1u) * C));
  if (feature == "kurtosis" && !opt.fisher) {
    for (double &v : out.features) v += 3.0;
  }
  out.grad_input = std::move(r.grad_input);
  return out;
}

FeatureVjp2dResult vjp_rms_2d(const double *y, size_t T, size_t C,
                              const double *gf, const FeatureOptions &opt) {
  const double inv_T = 1.0 / static_cast<double>(T);
  const double eps = opt.eps.value_or(1e-6);
  const double eps2 = eps * eps;
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double v = y[t * C + c];
      res.features[c] += v * v;
    }
  }
  for (size_t c = 0u; c < C; ++c) {
    res.features[c] = std::sqrt(res.features[c] * inv_T + eps2);
  }
  if (gf != nullptr) {
    for (size_t t = 0u; t < T; ++t) {
      for (size_t c = 0u; c < C; ++c) {
        res.grad_input[t * C + c] =
            gf[c] * y[t * C + c] / (static_cast<double>(T) * res.features[c]);
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_power_energy_2d(bool is_avg, const double *y, size_t T,
                                       size_t C, const double *gf) {
  const double inv_T = 1.0 / static_cast<double>(T);
  const double scale = is_avg ? inv_T : 1.0;
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double v = y[t * C + c];
      res.features[c] += v * v;
    }
  }
  if (is_avg) {
    for (size_t c = 0u; c < C; ++c) res.features[c] *= inv_T;
  }
  if (gf != nullptr) {
    for (size_t t = 0u; t < T; ++t) {
      for (size_t c = 0u; c < C; ++c) {
        res.grad_input[t * C + c] = 2.0 * scale * gf[c] * y[t * C + c];
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_auc_trapz_2d(const double *y, size_t T, size_t C,
                                    const double *gf,
                                    const FeatureOptions &opt) {
  const double fs = resolve_effective_fs(opt, nullptr, 0u);
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  if (T < 2u) {
    return res;
  }
  const double dx = 1.0 / std::max(fs, 1e-12);
  for (size_t t = 0u; t < T; ++t) {
    const double wt = (t == 0u || t + 1u == T) ? (0.5 * dx) : dx;
    for (size_t c = 0u; c < C; ++c) {
      res.features[c] += wt * y[t * C + c];
    }
  }
  if (gf != nullptr) {
    for (size_t t = 0u; t < T; ++t) {
      const double wt = (t == 0u || t + 1u == T) ? (0.5 * dx) : dx;
      for (size_t c = 0u; c < C; ++c) {
        res.grad_input[t * C + c] = wt * gf[c];
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_temporal_centroid_2d(const double *y, size_t T, size_t C,
                                            const double *gf,
                                            const FeatureOptions &opt) {
  const double eps = opt.eps.value_or(1e-12);
  const double eps2 = eps * eps;
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  std::vector<double> num(C, 0.0), den(C, 0.0);
  std::vector<double> abs_y(T * C);
  for (size_t t = 0u; t < T; ++t) {
    const double td = static_cast<double>(t);
    for (size_t c = 0u; c < C; ++c) {
      const double v = y[t * C + c];
      const double av = std::sqrt(v * v + eps2);
      abs_y[t * C + c] = av;
      den[c] += av;
      num[c] += td * v;
    }
  }
  for (size_t c = 0u; c < C; ++c) {
    if (!std::isfinite(den[c]) || !std::isfinite(num[c])) {
      res.features[c] = std::numeric_limits<double>::quiet_NaN();
    } else if (!(den[c] > eps)) {
      res.features[c] = 0.0;
    } else {
      res.features[c] = num[c] / den[c];
    }
  }
  if (gf != nullptr) {
    for (size_t c = 0u; c < C; ++c) {
      if (!std::isfinite(den[c]) || !std::isfinite(num[c])) {
        for (size_t t = 0u; t < T; ++t) {
          res.grad_input[t * C + c] = std::numeric_limits<double>::quiet_NaN();
        }
        continue;
      }
      if (!(den[c] > eps)) continue;
      const double g_over_den = gf[c] / den[c];
      const double feat_c = res.features[c];
      for (size_t t = 0u; t < T; ++t) {
        const double v = y[t * C + c];
        const double av = abs_y[t * C + c];
        res.grad_input[t * C + c] =
            g_over_den * (static_cast<double>(t) - feat_c * (v / av));
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_moments_2d(const double *y, size_t T, size_t C,
                                  const double *grad_feat, size_t grad_feat_len,
                                  const FeatureOptions &opt) {
  if (opt.order < 0 || opt.order > 4) {
    throw std::invalid_argument(
        "FeatureTarget('moments') order must be in [0, 4]");
  }
  const double inv_T = 1.0 / static_cast<double>(T);
  const size_t R = static_cast<size_t>(opt.order + 1);
  FeatureVjp2dResult res;
  res.feat_shape = {R, C};
  res.features.assign(R * C, 0.0);
  res.grad_input.assign(T * C, 0.0);

  std::vector<double> mu(C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) mu[c] += y[t * C + c];
  }
  for (size_t c = 0u; c < C; ++c) {
    mu[c] *= inv_T;
    res.features[c] = 1.0;
  }
  std::vector<double> diff(T * C);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double d = y[t * C + c] - mu[c];
      diff[t * C + c] = d;
      double dp = d;
      for (int k = 1; k <= opt.order; ++k) {
        res.features[static_cast<size_t>(k) * C + c] += dp;
        dp *= d;
      }
    }
  }
  for (int k = 1; k <= opt.order; ++k) {
    for (size_t c = 0u; c < C; ++c) {
      res.features[static_cast<size_t>(k) * C + c] *= inv_T;
    }
  }
  if (const double *gf =
          checked_grad_ptr("moments", grad_feat, grad_feat_len, R * C)) {
    if (opt.order >= 2) {
      std::vector<double> g_d(T);
      for (size_t c = 0u; c < C; ++c) {
        double sum_gd = 0.0;
        for (size_t t = 0u; t < T; ++t) {
          const double d = diff[t * C + c];
          double acc = 0.0;
          double dp = d;
          for (int k = 2; k <= opt.order; ++k) {
            acc += gf[static_cast<size_t>(k) * C + c] *
                   (static_cast<double>(k) * inv_T) * dp;
            dp *= d;
          }
          g_d[t] = acc;
          sum_gd += acc;
        }
        const double mean_gd = sum_gd * inv_T;
        for (size_t t = 0u; t < T; ++t) {
          res.grad_input[t * C + c] = g_d[t] - mean_gd;
        }
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_mad_2d(const double *y, size_t T, size_t C,
                              const double *gf, const FeatureOptions &opt) {
  const double inv_T = 1.0 / static_cast<double>(T);
  const double eps = opt.eps.value_or(1e-12);
  const double eps2 = eps * eps;
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);

  std::vector<double> mu(C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) mu[c] += y[t * C + c];
  }
  for (size_t c = 0u; c < C; ++c) mu[c] *= inv_T;

  std::vector<double> diff(T * C), abs_d(T * C);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double d = y[t * C + c] - mu[c];
      const double ad = std::sqrt(d * d + eps2);
      diff[t * C + c] = d;
      abs_d[t * C + c] = ad;
      res.features[c] += ad;
    }
  }
  for (size_t c = 0u; c < C; ++c) res.features[c] *= inv_T;

  if (gf != nullptr) {
    std::vector<double> g_d(T);
    for (size_t c = 0u; c < C; ++c) {
      const double scale = gf[c] * inv_T;
      double sum_gd = 0.0;
      for (size_t t = 0u; t < T; ++t) {
        const double gd = scale * (diff[t * C + c] / abs_d[t * C + c]);
        g_d[t] = gd;
        sum_gd += gd;
      }
      const double mean_gd = sum_gd * inv_T;
      for (size_t t = 0u; t < T; ++t) {
        res.grad_input[t * C + c] = g_d[t] - mean_gd;
      }
    }
  }
  return res;
}

FeatureVjp2dResult vjp_iqr_2d(const double *y, size_t T, size_t C,
                              const double *gf) {
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  std::vector<double> col(T);
  std::vector<size_t> order(T);
  for (size_t c = 0u; c < C; ++c) {
    for (size_t t = 0u; t < T; ++t) col[t] = y[t * C + c];
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return nan_safe_less(col[a], col[b]);
    });
    const auto q75 =
        linear_quantile_from_sorted_order(col.data(), order, 0.75);
    const auto q25 =
        linear_quantile_from_sorted_order(col.data(), order, 0.25);
    res.features[c] = q75.val - q25.val;
    if (gf != nullptr) {
      const double gc = gf[c];
      res.grad_input[q75.i_lo * C + c] += gc * q75.w_lo;
      res.grad_input[q75.i_hi * C + c] += gc * q75.w_hi;
      res.grad_input[q25.i_lo * C + c] -= gc * q25.w_lo;
      res.grad_input[q25.i_hi * C + c] -= gc * q25.w_hi;
    }
  }
  return res;
}

FeatureVjp2dResult vjp_median_abs_dev_2d(const double *y, size_t T, size_t C,
                                         const double *gf) {
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  std::vector<double> col(T), diff(T), adiff(T);
  auto sgn = [](double x) -> double {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
  };
  for (size_t c = 0u; c < C; ++c) {
    for (size_t t = 0u; t < T; ++t) col[t] = y[t * C + c];
    const auto med = linear_quantile_and_weights(col.data(), T, 0.5);
    for (size_t t = 0u; t < T; ++t) {
      diff[t] = col[t] - med.val;
      adiff[t] = std::abs(diff[t]);
    }
    const auto mad = linear_quantile_and_weights(adiff.data(), T, 0.5);
    res.features[c] = mad.val;
    if (gf != nullptr) {
      const double gc = gf[c];
      const double sl_g = gc * mad.w_lo * sgn(diff[mad.i_lo]);
      const double sh_g = gc * mad.w_hi * sgn(diff[mad.i_hi]);
      res.grad_input[mad.i_lo * C + c] += sl_g;
      res.grad_input[mad.i_hi * C + c] += sh_g;
      const double g_med = -(sl_g + sh_g);
      res.grad_input[med.i_lo * C + c] += g_med * med.w_lo;
      res.grad_input[med.i_hi * C + c] += g_med * med.w_hi;
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// Single-pass forward caches & backward pullbacks (FIT-4)
// ---------------------------------------------------------------------------

struct WelchPsdCache {
  size_t T = 0u;
  size_t C = 0u;
  size_t nperseg = 0u;
  size_t nfft = 0u;
  size_t step = 0u;
  size_t n_seg = 0u;
  size_t n_freqs = 0u;
  bool detrend_mean = true;
  double base_norm = 0.0;
  std::vector<double> win;
  std::vector<double> freqs;
  std::vector<double> psd;
  std::vector<std::complex<double>> all_spec;  // (C, n_seg, n_freqs)
};

WelchPsdCache welch_psd_forward_cache(const double *y, size_t T, size_t C,
                                      size_t nperseg, size_t noverlap,
                                      double fs, bool detrend_mean = true,
                                      size_t req_nfft = 0u) {
  if (T == 0u || C == 0u || nperseg == 0u || nperseg > T ||
      noverlap >= nperseg || !(fs > 0.0 && std::isfinite(fs))) {
    throw std::invalid_argument("welch_psd_vjp: invalid window/step/fs");
  }
  WelchPsdCache cache;
  cache.T = T;
  cache.C = C;
  cache.nperseg = nperseg;
  const size_t eff_nfft = (req_nfft > nperseg) ? req_nfft : nperseg;
  cache.nfft = eff_nfft;
  cache.step = nperseg - noverlap;
  cache.n_seg = (T - nperseg) / cache.step + 1u;
  cache.n_freqs = eff_nfft / 2u + 1u;
  cache.detrend_mean = detrend_mean;

  cache.win.resize(nperseg);
  constexpr double kPi = 3.1415926535897932384626433832795;
  double win_sq_sum = 0.0;
  for (size_t n = 0u; n < nperseg; ++n) {
    cache.win[n] = (nperseg > 1u)
                       ? (0.5 * (1.0 - std::cos(2.0 * kPi *
                                                static_cast<double>(n) /
                                                static_cast<double>(nperseg))))
                       : 1.0;
    win_sq_sum += cache.win[n] * cache.win[n];
  }
  cache.base_norm =
      1.0 / (fs * win_sq_sum * static_cast<double>(cache.n_seg));
  cache.freqs.resize(cache.n_freqs);
  for (size_t f = 0u; f < cache.n_freqs; ++f) {
    cache.freqs[f] =
        static_cast<double>(f) * fs / static_cast<double>(eff_nfft);
  }
  cache.psd.assign(cache.n_freqs * C, 0.0);
  cache.all_spec.resize(C * cache.n_seg * cache.n_freqs);

  std::vector<double> seg(eff_nfft, 0.0);
  std::vector<std::complex<double>> spec;
  for (size_t c = 0u; c < C; ++c) {
    for (size_t s = 0u; s < cache.n_seg; ++s) {
      const size_t t0 = s * cache.step;
      double seg_mean = 0.0;
      if (cache.detrend_mean) {
        for (size_t n = 0u; n < nperseg; ++n) seg_mean += y[(t0 + n) * C + c];
        seg_mean /= static_cast<double>(nperseg);
      }
      for (size_t n = 0u; n < nperseg; ++n) {
        seg[n] = (y[(t0 + n) * C + c] - seg_mean) * cache.win[n];
      }
      for (size_t n = nperseg; n < eff_nfft; ++n) seg[n] = 0.0;
      tvb::fit::feat::detail::rfft_forward(seg.data(), eff_nfft, spec);
      std::complex<double> *dst =
          cache.all_spec.data() + (c * cache.n_seg + s) * cache.n_freqs;
      for (size_t f = 0u; f < cache.n_freqs; ++f) {
        dst[f] = spec[f];
        const double one_sided =
            (f == 0u || (f + 1u == cache.n_freqs && (eff_nfft % 2u) == 0u))
                ? 1.0
                : 2.0;
        const double mag2 =
            spec[f].real() * spec[f].real() + spec[f].imag() * spec[f].imag();
        cache.psd[f * C + c] += one_sided * cache.base_norm * mag2;
      }
    }
  }
  return cache;
}

std::vector<double> welch_psd_backward(const WelchPsdCache &cache,
                                       const double *grad_psd) {
  std::vector<double> grad_input(cache.T * cache.C, 0.0);
  if (grad_psd == nullptr) return grad_input;
  const size_t eff_nfft = (cache.nfft > cache.nperseg) ? cache.nfft : cache.nperseg;
  std::vector<double> seg_grad(eff_nfft);
  std::vector<std::complex<double>> gspec(cache.n_freqs);
  for (size_t c = 0u; c < cache.C; ++c) {
    for (size_t s = 0u; s < cache.n_seg; ++s) {
      const size_t t0 = s * cache.step;
      const std::complex<double> *spec =
          cache.all_spec.data() + (c * cache.n_seg + s) * cache.n_freqs;
      for (size_t f = 0u; f < cache.n_freqs; ++f) {
        const double one_sided =
            (f == 0u || (f + 1u == cache.n_freqs && (eff_nfft % 2u) == 0u))
                ? 1.0
                : 2.0;
        const double w =
            grad_psd[f * cache.C + c] * one_sided * cache.base_norm * 2.0;
        gspec[f] = w * spec[f];
      }
      std::fill(seg_grad.begin(), seg_grad.end(), 0.0);
      tvb::fit::feat::detail::rfft_backward(gspec.data(), eff_nfft,
                                            seg_grad.data());
      double g_mean = 0.0;
      if (cache.detrend_mean) {
        for (size_t n = 0u; n < cache.nperseg; ++n) {
          g_mean += seg_grad[n] * cache.win[n];
        }
        g_mean /= static_cast<double>(cache.nperseg);
      }
      for (size_t n = 0u; n < cache.nperseg; ++n) {
        grad_input[(t0 + n) * cache.C + c] +=
            seg_grad[n] * cache.win[n] - g_mean;
      }
    }
  }
  return grad_input;
}

struct CoherenceCache {
  size_t T = 0u;
  size_t C = 0u;
  size_t nperseg = 0u;
  size_t nfft = 0u;
  size_t step = 0u;
  size_t n_seg = 0u;
  size_t n_freqs = 0u;
  size_t n_pairs = 0u;
  bool detrend_mean = true;
  double eps = 1e-12;
  std::vector<double> win;
  std::vector<double> freqs;
  std::vector<double> coherence;
  std::vector<std::complex<double>> all_spec;  // (n_seg, C, F)
  std::vector<double> pxx;                     // (C, F)
  std::vector<std::complex<double>> pxy;       // (M, F)
};

CoherenceCache spectral_coherence_forward_cache(const double *y, size_t T,
                                                size_t C, size_t nperseg,
                                                size_t noverlap, double fs,
                                                double eps,
                                                bool detrend_mean = true,
                                                size_t req_nfft = 0u) {
  if (T == 0u || C < 2u || nperseg == 0u || nperseg > T ||
      noverlap >= nperseg || !(fs > 0.0 && std::isfinite(fs)) ||
      !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("spectral_coherence_vjp: invalid arguments");
  }
  CoherenceCache cache;
  cache.T = T;
  cache.C = C;
  cache.nperseg = nperseg;
  const size_t eff_nfft = (req_nfft > nperseg) ? req_nfft : nperseg;
  cache.nfft = eff_nfft;
  cache.step = nperseg - noverlap;
  cache.n_seg = (T - nperseg) / cache.step + 1u;
  cache.n_freqs = eff_nfft / 2u + 1u;
  cache.n_pairs = tvb::fit::feat::detail::checked_pair_count(
      C, "spectral_coherence_vjp");
  cache.detrend_mean = detrend_mean;
  cache.eps = eps;

  cache.win.resize(nperseg);
  constexpr double kPi = 3.1415926535897932384626433832795;
  for (size_t n = 0u; n < nperseg; ++n) {
    cache.win[n] = (nperseg > 1u)
                       ? (0.5 * (1.0 - std::cos(2.0 * kPi *
                                                static_cast<double>(n) /
                                                static_cast<double>(nperseg))))
                       : 1.0;
  }
  const size_t F = cache.n_freqs;
  const size_t M = cache.n_pairs;
  cache.freqs.resize(F);
  for (size_t f = 0u; f < F; ++f) {
    cache.freqs[f] =
        static_cast<double>(f) * fs / static_cast<double>(eff_nfft);
  }
  cache.coherence.assign(F * M, 0.0);
  cache.all_spec.resize(cache.n_seg * C * F);
  cache.pxx.assign(C * F, 0.0);
  std::vector<double> seg(eff_nfft, 0.0);
  std::vector<std::complex<double>> spec;
  for (size_t s = 0u; s < cache.n_seg; ++s) {
    const size_t t0 = s * cache.step;
    for (size_t c = 0u; c < C; ++c) {
      double seg_mean = 0.0;
      if (cache.detrend_mean) {
        for (size_t n = 0u; n < nperseg; ++n) seg_mean += y[(t0 + n) * C + c];
        seg_mean /= static_cast<double>(nperseg);
      }
      for (size_t n = 0u; n < nperseg; ++n) {
        seg[n] = (y[(t0 + n) * C + c] - seg_mean) * cache.win[n];
      }
      for (size_t n = nperseg; n < eff_nfft; ++n) seg[n] = 0.0;
      tvb::fit::feat::detail::rfft_forward(seg.data(), eff_nfft, spec);
      for (size_t f = 0u; f < F; ++f) {
        cache.all_spec[(s * C + c) * F + f] = spec[f];
        cache.pxx[c * F + f] +=
            spec[f].real() * spec[f].real() + spec[f].imag() * spec[f].imag();
      }
    }
  }
  cache.pxy.assign(M * F, {0.0, 0.0});
  for (size_t s = 0u; s < cache.n_seg; ++s) {
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        for (size_t f = 0u; f < F; ++f) {
          const auto &Xi = cache.all_spec[(s * C + i) * F + f];
          const auto &Xj = cache.all_spec[(s * C + j) * F + f];
          cache.pxy[p * F + f] += Xi * std::conj(Xj);
        }
        ++p;
      }
    }
  }
  const double eps2 = eps * eps;
  for (size_t f = 0u; f < F; ++f) {
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        const auto &cxy = cache.pxy[p * F + f];
        const double num = cxy.real() * cxy.real() + cxy.imag() * cxy.imag();
        const double denom =
            (cache.pxx[i * F + f] + eps2) * (cache.pxx[j * F + f] + eps2);
        cache.coherence[f * M + p] = num / denom;
        ++p;
      }
    }
  }
  return cache;
}

std::vector<double> spectral_coherence_backward(const CoherenceCache &cache,
                                                const double *grad_coh) {
  std::vector<double> grad_input(cache.T * cache.C, 0.0);
  if (grad_coh == nullptr) return grad_input;
  const size_t C = cache.C;
  const size_t F = cache.n_freqs;
  const size_t M = cache.n_pairs;
  const double eps2 = cache.eps * cache.eps;
  std::vector<double> g_pxx(C * F, 0.0);
  std::vector<std::complex<double>> g_pxy(M * F, {0.0, 0.0});
  for (size_t f = 0u; f < F; ++f) {
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        const double g = grad_coh[f * M + p];
        const double pi_reg = cache.pxx[i * F + f] + eps2;
        const double pj_reg = cache.pxx[j * F + f] + eps2;
        const double denom = pi_reg * pj_reg;
        g_pxy[p * F + f] = (2.0 * g / denom) * cache.pxy[p * F + f];
        const double gd = -g * cache.coherence[f * M + p] / denom;
        g_pxx[i * F + f] += gd * pj_reg;
        g_pxx[j * F + f] += gd * pi_reg;
        ++p;
      }
    }
  }
  std::vector<std::complex<double>> g_spec(C * F);
  const size_t eff_nfft = (cache.nfft > cache.nperseg) ? cache.nfft : cache.nperseg;
  std::vector<double> seg_grad(eff_nfft);
  for (size_t s = 0u; s < cache.n_seg; ++s) {
    const size_t t0 = s * cache.step;
    for (size_t c = 0u; c < C; ++c) {
      for (size_t f = 0u; f < F; ++f) {
        g_spec[c * F + f] =
            (2.0 * g_pxx[c * F + f]) * cache.all_spec[(s * C + c) * F + f];
      }
    }
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        for (size_t f = 0u; f < F; ++f) {
          const auto &Xi = cache.all_spec[(s * C + i) * F + f];
          const auto &Xj = cache.all_spec[(s * C + j) * F + f];
          const auto &gp = g_pxy[p * F + f];
          g_spec[i * F + f] += gp * Xj;
          g_spec[j * F + f] += std::conj(gp) * Xi;
        }
        ++p;
      }
    }
    for (size_t c = 0u; c < C; ++c) {
      std::fill(seg_grad.begin(), seg_grad.end(), 0.0);
      tvb::fit::feat::detail::rfft_backward(g_spec.data() + c * F,
                                            eff_nfft, seg_grad.data());
      double g_mean = 0.0;
      if (cache.detrend_mean) {
        for (size_t n = 0u; n < cache.nperseg; ++n) {
          g_mean += seg_grad[n] * cache.win[n];
        }
        g_mean /= static_cast<double>(cache.nperseg);
      }
      for (size_t n = 0u; n < cache.nperseg; ++n) {
        grad_input[(t0 + n) * C + c] += seg_grad[n] * cache.win[n] - g_mean;
      }
    }
  }
  return grad_input;
}

struct FcCorrcoefCache {
  const double *y = nullptr;
  size_t T = 0u;
  size_t C = 0u;
  bool fisher_z = false;
  double shrinkage = 0.0;
  double eps = 1e-6;
  std::vector<double> r_tril;
  std::vector<double> mean;
  std::vector<double> inv_sn;
  std::vector<double> features;
};

FcCorrcoefCache fc_corrcoef_tril_forward_cache(const double *y, size_t T,
                                               size_t C, bool fisher_z,
                                               double shrinkage, double eps) {
  if (T < 2u || C < 2u || !std::isfinite(shrinkage) || shrinkage < 0.0 ||
      shrinkage >= 1.0 || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("fc_corrcoef_tril_vjp: invalid arguments");
  }
  FcCorrcoefCache cache;
  cache.y = y;
  cache.T = T;
  cache.C = C;
  cache.fisher_z = fisher_z;
  cache.shrinkage = shrinkage;
  cache.eps = eps;
  tvb::fit::feat::detail::pearson_tril(y, T, C, eps, cache.r_tril, cache.mean,
                                       cache.inv_sn);
  const size_t M = cache.r_tril.size();
  cache.features.resize(M);
  const double scale = 1.0 - shrinkage;
  for (size_t k = 0u; k < M; ++k) {
    const double raw_rs = scale * cache.r_tril[k];
    cache.features[k] =
        fisher_z ? std::atanh(std::clamp(raw_rs, -0.999999, 0.999999)) : raw_rs;
  }
  return cache;
}

std::vector<double> fc_corrcoef_tril_backward(const FcCorrcoefCache &cache,
                                              const double *grad_fc) {
  std::vector<double> grad_input(cache.T * cache.C, 0.0);
  if (grad_fc == nullptr) return grad_input;
  const size_t M = cache.r_tril.size();
  const double scale = 1.0 - cache.shrinkage;
  std::vector<double> grad_r(M, 0.0);
  for (size_t k = 0u; k < M; ++k) {
    if (cache.fisher_z) {
      const double raw_rs = scale * cache.r_tril[k];
      const double rs = std::clamp(raw_rs, -0.999999, 0.999999);
      grad_r[k] = (std::abs(raw_rs) < 0.999999)
                      ? (grad_fc[k] * scale / (1.0 - rs * rs))
                      : 0.0;
    } else {
      grad_r[k] = grad_fc[k] * scale;
    }
  }
  tvb::fit::feat::detail::pearson_tril_vjp(
      cache.y, cache.T, cache.C, cache.eps, cache.mean, cache.inv_sn,
      cache.r_tril, grad_r.data(), grad_input.data());
  return grad_input;
}

FeatureVjp2dResult vjp_psd_raw_2d(
    const WelchPsdCache &fwd, const FeatureOptions &opt,
    const double *grad_feat, size_t grad_feat_len) {
  const size_t T = fwd.T, C = fwd.C;
  FeatureOptions raw_opt = opt;
  raw_opt.lo.reset();
  raw_opt.hi.reset();
  raw_opt.log_psd = false;
  const std::vector<size_t> sel_bins =
      select_spectral_bins(fwd.freqs, raw_opt, /*welch_rules=*/true);
  const size_t F_sel = sel_bins.size();
  FeatureVjp2dResult res;
  res.feat_shape = {F_sel, C};
  res.features.resize(F_sel * C);
  for (size_t k = 0u; k < F_sel; ++k) {
    std::copy_n(fwd.psd.data() + sel_bins[k] * C, C,
                res.features.data() + k * C);
  }
  if (const double *gf =
          checked_grad_ptr("psd_raw", grad_feat, grad_feat_len, F_sel * C)) {
    std::vector<double> g_full(fwd.n_freqs * C, 0.0);
    for (size_t k = 0u; k < F_sel; ++k) {
      for (size_t c = 0u; c < C; ++c) {
        g_full[sel_bins[k] * C + c] += gf[k * C + c];
      }
    }
    res.grad_input = welch_psd_backward(fwd, g_full.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_welch_psd_2d(
    const WelchPsdCache &fwd, const std::vector<size_t> &sel_bins,
    const FeatureOptions &opt, const double *grad_feat, size_t grad_feat_len) {
  const size_t T = fwd.T, C = fwd.C;
  if (opt.log_psd && !(opt.log_eps > 0.0 && std::isfinite(opt.log_eps))) {
    throw std::invalid_argument("welch_psd: log_eps must be finite > 0");
  }
  const size_t F_sel = sel_bins.size();
  FeatureVjp2dResult res;
  res.feat_shape = {F_sel, C};
  res.features.resize(F_sel * C);
  std::vector<double> psd_sel(F_sel * C);
  for (size_t k = 0u; k < F_sel; ++k) {
    const size_t sk = sel_bins[k];
    for (size_t c = 0u; c < C; ++c) {
      const double p = fwd.psd[sk * C + c];
      psd_sel[k * C + c] = p;
      res.features[k * C + c] = opt.log_psd ? std::log(p + opt.log_eps) : p;
    }
  }
  if (const double *gf =
          checked_grad_ptr("welch_psd", grad_feat, grad_feat_len, F_sel * C)) {
    std::vector<double> g_full(fwd.n_freqs * C, 0.0);
    for (size_t k = 0u; k < F_sel; ++k) {
      const size_t dk = sel_bins[k];
      for (size_t c = 0u; c < C; ++c) {
        const double g = gf[k * C + c];
        g_full[dk * C + c] +=
            opt.log_psd ? (g / (psd_sel[k * C + c] + opt.log_eps)) : g;
      }
    }
    res.grad_input = welch_psd_backward(fwd, g_full.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_spectral_centroid_2d(
    const WelchPsdCache &fwd, const std::vector<size_t> &sel_bins,
    const FeatureOptions &opt, const double *grad_feat, size_t grad_feat_len) {
  const size_t T = fwd.T, C = fwd.C;
  const double eps = opt.eps.value_or(1e-12);
  const size_t F_sel = sel_bins.size();
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  std::vector<double> den(C, eps);
  for (size_t k = 0u; k < F_sel; ++k) {
    const size_t sk = sel_bins[k];
    const double fk = fwd.freqs[sk];
    for (size_t c = 0u; c < C; ++c) {
      const double p = fwd.psd[sk * C + c];
      den[c] += p;
      res.features[c] += fk * p;
    }
  }
  for (size_t c = 0u; c < C; ++c) res.features[c] /= den[c];
  if (const double *gf =
          checked_grad_ptr("spectral_centroid", grad_feat, grad_feat_len, C)) {
    std::vector<double> g_full(fwd.n_freqs * C, 0.0);
    for (size_t k = 0u; k < F_sel; ++k) {
      const size_t dk = sel_bins[k];
      const double fk = fwd.freqs[dk];
      for (size_t c = 0u; c < C; ++c) {
        g_full[dk * C + c] += gf[c] * (fk - res.features[c]) / den[c];
      }
    }
    res.grad_input = welch_psd_backward(fwd, g_full.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_soft_peak_freq_2d(
    const WelchPsdCache &fwd, const std::vector<size_t> &sel_bins,
    const FeatureOptions &opt, const double *grad_feat, size_t grad_feat_len) {
  const size_t T = fwd.T, C = fwd.C;
  const double temp = opt.soft_peak_temp;
  if (!(std::isfinite(temp) && temp > 0.0)) {
    throw std::invalid_argument(
        "soft_peak_freq: finite soft_peak_temp > 0 required");
  }
  const size_t F_sel = sel_bins.size();
  FeatureVjp2dResult res;
  res.feat_shape = {C};
  res.features.assign(C, 0.0);
  const double *gf =
      checked_grad_ptr("soft_peak_freq", grad_feat, grad_feat_len, C);
  std::vector<double> g_full(fwd.n_freqs * C, 0.0);
  for (size_t c = 0u; c < C; ++c) {
    double max_p = fwd.psd[sel_bins[0] * C + c];
    for (size_t k = 1u; k < F_sel; ++k) {
      max_p = std::max(max_p, fwd.psd[sel_bins[k] * C + c]);
    }
    const double log_floor =
        std::max(max_p * 1e-12, std::numeric_limits<double>::min());
    const double log_max = std::log(std::max(max_p, 0.0) + log_floor);
    double denom = 0.0;
    double fp = 0.0;
    for (size_t k = 0u; k < F_sel; ++k) {
      const size_t sk = sel_bins[k];
      const double pk = std::max(fwd.psd[sk * C + c], 0.0);
      const double w = std::exp((std::log(pk + log_floor) - log_max) / temp);
      denom += w;
      fp += w * fwd.freqs[sk];
    }
    fp /= denom;
    res.features[c] = fp;
    if (gf != nullptr) {
      const double g_over_temp = gf[c] / temp;
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t dk = sel_bins[k];
        const double raw_p = fwd.psd[dk * C + c];
        if (raw_p < 0.0) continue;
        const double p_eff = raw_p + log_floor;
        const double prob = std::exp((std::log(p_eff) - log_max) / temp) / denom;
        g_full[dk * C + c] +=
            g_over_temp * (prob / p_eff) * (fwd.freqs[dk] - fp);
      }
    }
  }
  if (gf != nullptr) {
    res.grad_input = welch_psd_backward(fwd, g_full.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_welch_family_2d(
    const std::string &feature, const double *y, size_t T, size_t C,
    const double *grad_feat, size_t grad_feat_len, const FeatureOptions &opt) {
  const double fs = resolve_effective_fs(opt, nullptr, 0u);
  const int T_clamped = static_cast<int>(
      std::min<size_t>(T, static_cast<size_t>(std::numeric_limits<int>::max())));
  const auto [eff_np_i, eff_nov_i] =
      tvb::ir::resolve_welch_window(T_clamped, opt.nperseg, opt.noverlap);
  const size_t eff_np = static_cast<size_t>(eff_np_i);
  const size_t eff_nov = static_cast<size_t>(eff_nov_i);
  const size_t req_nfft = (opt.nfft > 0) ? static_cast<size_t>(opt.nfft) : 0u;
  const WelchPsdCache fwd =
      welch_psd_forward_cache(y, T, C, eff_np, eff_nov, fs, opt.detrend_mean,
                              req_nfft);

  if (feature == "psd_raw") {
    return vjp_psd_raw_2d(fwd, opt, grad_feat, grad_feat_len);
  }
  const std::vector<size_t> sel_bins =
      select_spectral_bins(fwd.freqs, opt, /*welch_rules=*/true);
  if (feature == "welch_psd") {
    return vjp_welch_psd_2d(fwd, sel_bins, opt, grad_feat, grad_feat_len);
  }
  if (feature == "spectral_centroid") {
    return vjp_spectral_centroid_2d(fwd, sel_bins, opt, grad_feat,
                                    grad_feat_len);
  }
  return vjp_soft_peak_freq_2d(fwd, sel_bins, opt, grad_feat, grad_feat_len);
}

FeatureVjp2dResult vjp_coherence_2d(
    const std::string &feature, const double *y, size_t T, size_t C,
    const double *grad_feat, size_t grad_feat_len, const FeatureOptions &opt) {
  const double fs = resolve_effective_fs(opt, nullptr, 0u);
  const double eps = opt.eps.value_or(1e-12);
  const int T_clamped = static_cast<int>(
      std::min<size_t>(T, static_cast<size_t>(std::numeric_limits<int>::max())));
  const auto [eff_np_i, eff_nov_i] =
      tvb::ir::resolve_welch_window(T_clamped, opt.nperseg, opt.noverlap);
  const size_t eff_np = static_cast<size_t>(eff_np_i);
  const size_t eff_nov = static_cast<size_t>(eff_nov_i);
  const size_t req_nfft = (opt.nfft > 0) ? static_cast<size_t>(opt.nfft) : 0u;

  const CoherenceCache fwd =
      spectral_coherence_forward_cache(y, T, C, eff_np, eff_nov, fs, eps,
                                       opt.detrend_mean, req_nfft);
  const std::vector<size_t> sel_bins =
      select_spectral_bins(fwd.freqs, opt, /*welch_rules=*/true);
  const size_t F_sel = sel_bins.size();
  const size_t M = fwd.n_pairs;

  if (feature == "band_coherence") {
    FeatureVjp2dResult res;
    res.feat_shape = {M};
    res.features.assign(M, 0.0);
    const double inv_F = 1.0 / static_cast<double>(F_sel);
    for (size_t k = 0u; k < F_sel; ++k) {
      const size_t sk = sel_bins[k];
      for (size_t p = 0u; p < M; ++p) res.features[p] += fwd.coherence[sk * M + p];
    }
    for (size_t p = 0u; p < M; ++p) res.features[p] *= inv_F;
    if (const double *gf =
            checked_grad_ptr(feature, grad_feat, grad_feat_len, M)) {
      std::vector<double> g_full(fwd.n_freqs * M, 0.0);
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t dk = sel_bins[k];
        for (size_t p = 0u; p < M; ++p) g_full[dk * M + p] += gf[p] * inv_F;
      }
      res.grad_input = spectral_coherence_backward(fwd, g_full.data());
    } else {
      res.grad_input.assign(T * C, 0.0);
    }
    return res;
  }

  FeatureVjp2dResult res;
  res.feat_shape = {F_sel, M};
  res.features.resize(F_sel * M);
  for (size_t k = 0u; k < F_sel; ++k) {
    std::copy_n(fwd.coherence.data() + sel_bins[k] * M, M,
                res.features.data() + k * M);
  }
  if (const double *gf =
          checked_grad_ptr(feature, grad_feat, grad_feat_len, F_sel * M)) {
    std::vector<double> g_full(fwd.n_freqs * M, 0.0);
    for (size_t k = 0u; k < F_sel; ++k) {
      const size_t dk = sel_bins[k];
      for (size_t p = 0u; p < M; ++p) g_full[dk * M + p] += gf[k * M + p];
    }
    res.grad_input = spectral_coherence_backward(fwd, g_full.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_fc_2d(const std::string &feature, const double *y,
                             size_t T, size_t C, const double *grad_feat,
                             size_t grad_feat_len, const FeatureOptions &opt) {
  const bool fz = opt.fisher_z.value_or(feature == "fc_fisher_z");
  const double sh = opt.fc_shrinkage.value_or(
      fz ? tvb::ir::kDefaultFcShrinkage : 0.0);
  const double eps = opt.eps.value_or(1e-6);
  const bool as_matrix = opt.fc_matrix.value_or(false);
  const size_t M = tvb::fit::feat::detail::checked_pair_count(C, "vjp_fc_2d");

  if (!as_matrix) {
    const double *gf = checked_grad_ptr(feature, grad_feat, grad_feat_len, M);
    FeatureVjpResult r = fc_corrcoef_tril_vjp(y, T, C, gf, fz, sh, eps);
    return {std::move(r.features), {M}, std::move(r.grad_input)};
  }

  const FcCorrcoefCache r_fwd =
      fc_corrcoef_tril_forward_cache(y, T, C, fz, sh, eps);
  FeatureVjp2dResult res;
  res.feat_shape = {C, C};
  res.features.assign(C * C, 0.0);
  for (size_t i = 0u; i < C; ++i) res.features[i * C + i] = 1.0;
  size_t idx = 0u;
  for (size_t i = 1u; i < C; ++i) {
    for (size_t j = 0u; j < i; ++j) {
      const double v = r_fwd.features[idx++];
      res.features[i * C + j] = v;
      res.features[j * C + i] = v;
    }
  }
  if (const double *gm =
          checked_grad_ptr(feature, grad_feat, grad_feat_len, C * C)) {
    std::vector<double> g_tril(M);
    idx = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        g_tril[idx++] = gm[i * C + j] + gm[j * C + i];
      }
    }
    res.grad_input = fc_corrcoef_tril_backward(r_fwd, g_tril.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_fc_sc_corr_2d(const double *y, size_t T, size_t C,
                                     const double *grad_feat,
                                     size_t grad_feat_len,
                                     const FeatureOptions &opt) {
  const double eps = opt.eps.value_or(1e-6);
  if (C < 3u) {
    throw std::invalid_argument(
        "fc_sc_corr requires >= 3 spatial channels (n_pairs >= 2)");
  }
  const FcCorrcoefCache r_tril =
      fc_corrcoef_tril_forward_cache(y, T, C, false, 0.0, eps);
  const size_t M = r_tril.features.size();
  if (opt.sc_tril.size() != M || M < 2u) {
    throw std::invalid_argument(
        "fc_sc_corr sc_tril size must match n_pairs >= 2");
  }
  check_all_finite(opt.sc_tril,
                   "fc_sc_corr: sc_tril contains non-finite values");
  const double inv_M = 1.0 / static_cast<double>(M);
  double mr = 0.0, ms = 0.0;
  for (size_t k = 0u; k < M; ++k) {
    mr += r_tril.features[k];
    ms += opt.sc_tril[k];
  }
  mr *= inv_M;
  ms *= inv_M;

  std::vector<double> dr(M), ds(M);
  double sr2 = 0.0, ss2 = 0.0, dot = 0.0;
  for (size_t k = 0u; k < M; ++k) {
    dr[k] = r_tril.features[k] - mr;
    ds[k] = opt.sc_tril[k] - ms;
    sr2 += dr[k] * dr[k];
    ss2 += ds[k] * ds[k];
    dot += dr[k] * ds[k];
  }
  const double nr = std::sqrt(sr2 + eps * eps);
  const double ns = std::sqrt(ss2);
  if (!(ns > 0.0 && std::isfinite(ns))) {
    throw std::invalid_argument(
        "FeatureTarget('fc_sc_corr') requires non-constant sc_tril.");
  }
  const double corr = dot / (nr * ns);
  FeatureVjp2dResult res;
  res.feat_shape = {1u};
  res.features = {corr};
  if (const double *gf =
          checked_grad_ptr("fc_sc_corr", grad_feat, grad_feat_len, 1u)) {
    const double gc = gf[0];
    std::vector<double> g_dr(M);
    double mean_gdr = 0.0;
    const double inv_nr_ns = 1.0 / (nr * ns);
    const double corr_inv_nr2 = corr / (nr * nr);
    for (size_t k = 0u; k < M; ++k) {
      g_dr[k] = gc * (ds[k] * inv_nr_ns - dr[k] * corr_inv_nr2);
      mean_gdr += g_dr[k];
    }
    mean_gdr *= inv_M;
    for (size_t k = 0u; k < M; ++k) g_dr[k] -= mean_gdr;
    res.grad_input = fc_corrcoef_tril_backward(r_tril, g_dr.data());
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_fc_summary_2d(const double *y, size_t T, size_t C,
                                     const double *grad_feat,
                                     size_t grad_feat_len,
                                     const FeatureOptions &opt) {
  if (C < 2u) {
    throw std::invalid_argument(
        "FeatureTarget('fc_summary') requires >= 2 spatial channels.");
  }
  const double eps = opt.eps.value_or(1e-6);
  const FcCorrcoefCache r_tril =
      fc_corrcoef_tril_forward_cache(y, T, C, false, 0.0, eps);
  const size_t M = r_tril.features.size();
  const FeatureVjpResult m5 =
      temporal_moments_vjp(r_tril.features.data(), M, 1u, nullptr, eps);
  double mean_r = 0.0;
  for (double v : r_tril.features) mean_r += v;
  mean_r /= static_cast<double>(M);
  double m2_fc = 0.0;
  for (double v : r_tril.features) {
    const double d = v - mean_r;
    m2_fc += d * d;
  }
  m2_fc /= static_cast<double>(M);
  const bool degen = (M < 2u) || (m2_fc <= 1e-30);
  const double std_v = (M < 2u) ? 0.0 : m5.features[1];
  const double skew_v = degen ? 0.0 : m5.features[2];
  const double kurt_v = degen ? 0.0 : m5.features[3];
  const FeatureVjpResult ev = fc_eigenspectrum_vjp(y, T, C, nullptr, eps);
  const double lam_norm = ev.features[C - 1u] / static_cast<double>(C);

  FeatureVjp2dResult res;
  res.feat_shape = {5u};
  res.features = {m5.features[0], std_v, skew_v, kurt_v, lam_norm};
  if (const double *gf =
          checked_grad_ptr("fc_summary", grad_feat, grad_feat_len, 5u)) {
    std::array<double, 5> gm{gf[0], (M < 2u) ? 0.0 : gf[1],
                             degen ? 0.0 : gf[2], degen ? 0.0 : gf[3], 0.0};
    const FeatureVjpResult gr =
        temporal_moments_vjp(r_tril.features.data(), M, 1u, gm.data(), eps);
    const std::vector<double> gy_fc =
        fc_corrcoef_tril_backward(r_tril, gr.grad_input.data());
    std::vector<double> ge(C, 0.0);
    ge[C - 1u] = gf[4] / static_cast<double>(C);
    const FeatureVjpResult gy_eig =
        fc_eigenspectrum_vjp(y, T, C, ge.data(), eps);
    res.grad_input.resize(T * C);
    for (size_t i = 0u; i < T * C; ++i) {
      res.grad_input[i] = gy_fc[i] + gy_eig.grad_input[i];
    }
  } else {
    res.grad_input.assign(T * C, 0.0);
  }
  return res;
}

FeatureVjp2dResult vjp_fcd_summary_2d(const double *y, size_t T, size_t C,
                                      const double *grad_feat,
                                      size_t grad_feat_len,
                                      const FeatureOptions &opt) {
  const int win_len_i =
      opt.fcd_win_samples.value_or(tvb::ir::kDefaultFcdWinSamples);
  const int win_step_i =
      opt.fcd_step_samples.value_or(std::max(1, win_len_i / 2));
  if (win_len_i < 2 || win_step_i < 1) {
    throw std::invalid_argument(
        "FeatureTarget('fcd_summary') requires fcd_win_samples >= 2 and fcd_step_samples >= 1");
  }
  const size_t win_len = static_cast<size_t>(win_len_i);
  const size_t win_step = static_cast<size_t>(win_step_i);
  const double eps = opt.eps.value_or(1e-6);

  const FcdForwardCache cache =
      fcd_compute_forward(y, T, C, win_len, win_step, eps, "fcd_summary");
  const size_t N_fcd = cache.N_fcd;
  const double inv_N = 1.0 / static_cast<double>(N_fcd);
  double mean_f = 0.0;
  for (double v : cache.fcd_vals) mean_f += v;
  mean_f *= inv_N;
  std::vector<double> df(N_fcd);
  double var_f = 0.0;
  for (size_t i = 0u; i < N_fcd; ++i) {
    df[i] = cache.fcd_vals[i] - mean_f;
    var_f += df[i] * df[i];
  }
  const double std_f = std::sqrt(var_f * inv_N + eps * eps);
  std::vector<size_t> fcd_order(N_fcd);
  std::iota(fcd_order.begin(), fcd_order.end(), size_t{0});
  std::stable_sort(fcd_order.begin(), fcd_order.end(),
                   [&](size_t a, size_t b) {
                     return nan_safe_less(cache.fcd_vals[a], cache.fcd_vals[b]);
                   });
  const auto q25 =
      linear_quantile_from_sorted_order(cache.fcd_vals.data(), fcd_order, 0.25);
  const auto q50 =
      linear_quantile_from_sorted_order(cache.fcd_vals.data(), fcd_order, 0.50);
  const auto q75 =
      linear_quantile_from_sorted_order(cache.fcd_vals.data(), fcd_order, 0.75);

  FeatureVjp2dResult res;
  res.feat_shape = {5u};
  res.features = {mean_f, std_f, q25.val, q50.val, q75.val};
  res.grad_input.assign(T * C, 0.0);
  if (const double *gf =
          checked_grad_ptr("fcd_summary", grad_feat, grad_feat_len, 5u)) {
    std::vector<double> g_fcd(N_fcd);
    const double g0 = gf[0] * inv_N;
    const double g1 = gf[1] * inv_N / std_f;
    for (size_t i = 0u; i < N_fcd; ++i) g_fcd[i] = g0 + g1 * df[i];
    g_fcd[q25.i_lo] += gf[2] * q25.w_lo;
    g_fcd[q25.i_hi] += gf[2] * q25.w_hi;
    g_fcd[q50.i_lo] += gf[3] * q50.w_lo;
    g_fcd[q50.i_hi] += gf[3] * q50.w_hi;
    g_fcd[q75.i_lo] += gf[4] * q75.w_lo;
    g_fcd[q75.i_hi] += gf[4] * q75.w_hi;
    fcd_compute_backward(y, C, win_len, win_step, eps, cache, g_fcd.data(),
                         res.grad_input.data());
  }
  return res;
}

FeatureVjp2dResult vjp_fcd_wasserstein_2d(const double *y, size_t T, size_t C,
                                          const double *grad_feat,
                                          size_t grad_feat_len,
                                          const FeatureOptions &opt) {
  const int win_len_i =
      opt.fcd_win_samples.value_or(tvb::ir::kDefaultFcdWinSamples);
  const int win_step_i =
      opt.fcd_step_samples.value_or(std::max(1, win_len_i / 2));
  if (win_len_i < 2 || win_step_i < 1) {
    throw std::invalid_argument(
        "FeatureTarget('fcd_wasserstein') requires window_len >= 2 and window_step >= 1");
  }
  const size_t win_len = static_cast<size_t>(win_len_i);
  const size_t win_step = static_cast<size_t>(win_step_i);
  const double eps = opt.eps.value_or(1e-6);

  const FcdForwardCache cache =
      fcd_compute_forward(y, T, C, win_len, win_step, eps, "fcd_wasserstein");
  const size_t N_fcd = cache.N_fcd;
  std::vector<size_t> order_pred(N_fcd);
  std::iota(order_pred.begin(), order_pred.end(), size_t{0});
  std::stable_sort(order_pred.begin(), order_pred.end(),
                   [&](size_t a, size_t b) {
                     return nan_safe_less(cache.fcd_vals[a], cache.fcd_vals[b]);
                   });

  FeatureVjp2dResult res;
  res.feat_shape = {N_fcd};
  res.features.resize(N_fcd);
  for (size_t k = 0u; k < N_fcd; ++k) {
    res.features[k] = cache.fcd_vals[order_pred[k]];
  }
  res.grad_input.assign(T * C, 0.0);
  if (const double *gf = checked_grad_ptr("fcd_wasserstein", grad_feat,
                                          grad_feat_len, N_fcd)) {
    std::vector<double> g_fcd(N_fcd, 0.0);
    for (size_t k = 0u; k < N_fcd; ++k) g_fcd[order_pred[k]] += gf[k];
    fcd_compute_backward(y, C, win_len, win_step, eps, cache, g_fcd.data(),
                         res.grad_input.data());
  }
  return res;
}

template <typename DataT>
struct Sliced2dPayload {
  std::vector<double> y_2d;
  size_t T_sel = 0u;
  size_t C_eff = 0u;
  bool is_4d = false;
  size_t T_raw = 0u;
  size_t V_raw = 1u;
  size_t S_raw = 1u;
  size_t M_raw = 1u;
  std::vector<size_t> t_idx;
  std::vector<size_t> v_idx;
  std::vector<double> voi_weights;
  std::vector<size_t> m_idx;
  size_t V_eff = 1u;
  size_t S_eff = 1u;
  size_t M_eff = 1u;
  SpatialReduction sr = SpatialReduction::None;
  std::vector<size_t> roi_idx;
  std::vector<double> mean_std_diff;
  std::vector<double> mean_std_std;
  FeatureOptions eff_opt;
};

template <typename DataT>
Sliced2dPayload<DataT> slice_input_to_2d(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const DataT *data, const std::vector<size_t> &data_shape) {
  if (data_shape.size() != 4u && data_shape.size() != 2u) {
    throw std::invalid_argument(
        "FeatureTarget('" + spec.feature +
        "') expects 4D (T, V, S, M) or 2D (T, C) data");
  }
  const size_t T_raw = data_shape[0];
  if (T_raw == 0u) {
    throw std::invalid_argument(
        "FeatureTarget('" + spec.feature +
        "') received 0 post-burn samples; reduce burn_in or increase simulation_length.");
  }
  (void)checked_shape_size(data_shape, "FeatureTarget data_shape");
  if (data == nullptr) {
    throw std::invalid_argument(
        "FeatureTarget('" + spec.feature +
        "') requires non-null data pointer");
  }

  Sliced2dPayload<DataT> out;
  out.eff_opt = spec.options;
  if (!out.eff_opt.fs.has_value()) {
    out.eff_opt.fs = resolve_effective_fs(spec.options, times, n_times);
  }
  if (!out.eff_opt.fc_matrix.has_value() && spec.feature == "fc" &&
      spec.target_shape.size() == 2u) {
    out.eff_opt.fc_matrix = true;
  }

  out.T_raw = T_raw;
  out.is_4d = (data_shape.size() == 4u);
  if (out.is_4d) {
    out.V_raw = data_shape[1];
    out.S_raw = data_shape[2];
    out.M_raw = data_shape[3];
    if (out.V_raw == 0u || out.S_raw == 0u || out.M_raw == 0u) {
      throw std::invalid_argument(
          "FeatureTarget: zero-sized spatial/VOI/mode axis");
    }
  } else {
    out.V_raw = 1u;
    out.S_raw = data_shape[1];
    out.M_raw = 1u;
    if (out.S_raw == 0u) {
      throw std::invalid_argument("FeatureTarget: zero-sized channel axis");
    }
  }

  if (out.eff_opt.t_start.has_value() || out.eff_opt.t_stop.has_value()) {
    if (out.eff_opt.t_start.has_value() &&
        !std::isfinite(*out.eff_opt.t_start)) {
      throw std::invalid_argument("FeatureTarget t_start must be finite");
    }
    if (out.eff_opt.t_stop.has_value() &&
        !std::isfinite(*out.eff_opt.t_stop)) {
      throw std::invalid_argument("FeatureTarget t_stop must be finite");
    }
    std::vector<double> synthetic_t;
    const double *t_ptr = times;
    if (t_ptr == nullptr) {
      const double fs_val = *out.eff_opt.fs;
      if (!std::isfinite(fs_val) || fs_val <= 0.0) {
        throw std::invalid_argument(
            "FeatureTarget requires positive finite fs to slice window without times");
      }
      const double step_ms = 1000.0 / fs_val;
      synthetic_t.resize(T_raw);
      for (size_t i = 0u; i < T_raw; ++i) {
        synthetic_t[i] = static_cast<double>(i) * step_ms;
      }
      t_ptr = synthetic_t.data();
    } else if (n_times != T_raw) {
      throw std::invalid_argument(
          "FeatureTarget times length does not match data time axis");
    }
    out.t_idx.reserve(T_raw);
    for (size_t i = 0u; i < T_raw; ++i) {
      const double tv = t_ptr[i];
      if (!std::isfinite(tv)) {
        throw std::invalid_argument(
            "FeatureTarget times contains non-finite value during windowing");
      }
      if (out.eff_opt.t_start.has_value() && tv < *out.eff_opt.t_start) continue;
      if (out.eff_opt.t_stop.has_value() && tv >= *out.eff_opt.t_stop) continue;
      out.t_idx.push_back(i);
    }
    if (out.t_idx.empty()) {
      throw std::invalid_argument(
          "FeatureTarget('" + spec.feature + "') window selected 0 samples.");
    }
  } else {
    out.t_idx.resize(T_raw);
    std::iota(out.t_idx.begin(), out.t_idx.end(), size_t{0});
  }
  out.T_sel = out.t_idx.size();

  if (out.is_4d) {
    if (!spec.voi_indices.empty()) {
      out.v_idx.reserve(spec.voi_indices.size());
      for (int64_t v : spec.voi_indices) {
        if (v < 0 || v >= static_cast<int64_t>(out.V_raw)) {
          throw std::invalid_argument("FeatureTarget voi index out of range");
        }
        out.v_idx.push_back(static_cast<size_t>(v));
      }
    } else {
      out.v_idx.resize(out.V_raw);
      std::iota(out.v_idx.begin(), out.v_idx.end(), size_t{0});
    }
    if (spec.mode.has_value()) {
      if (*spec.mode < 0 || *spec.mode >= static_cast<int64_t>(out.M_raw)) {
        throw std::invalid_argument("FeatureTarget mode index out of range");
      }
      out.m_idx = {static_cast<size_t>(*spec.mode)};
    } else {
      out.m_idx.resize(out.M_raw);
      std::iota(out.m_idx.begin(), out.m_idx.end(), size_t{0});
    }
    out.V_eff = out.v_idx.size();
    if (!spec.voi_weights.empty()) {
      if (spec.voi_indices.empty() ||
          spec.voi_weights.size() != out.v_idx.size()) {
        throw std::invalid_argument(
            "FeatureTarget voi_weights length must match voi_indices length");
      }
      for (double vw : spec.voi_weights) {
        if (!std::isfinite(vw)) {
          throw std::invalid_argument(
              "FeatureTarget voi_weights entries must be finite");
        }
      }
      out.voi_weights = spec.voi_weights;
      out.V_eff = 1u;
    }
    out.M_eff = out.m_idx.size();
    if (is_spatial_feature(spec.feature) &&
        (out.V_eff > 1u || out.M_eff > 1u)) {
      throw std::invalid_argument(
          "FeatureTarget('" + spec.feature +
          "') requires single VOI and single mode");
    }
  } else {
    if (!spec.voi_weights.empty()) {
      throw std::invalid_argument(
          "FeatureTarget voi_weights requires 4D (T, V, S, M) data");
    }
    out.v_idx = {0u};
    out.m_idx = {0u};
    out.V_eff = 1u;
    out.M_eff = 1u;
  }

  out.sr = out.eff_opt.spatial_reduction;
  const size_t S_raw = out.S_raw;
  if (out.sr == SpatialReduction::RoiSubset) {
    if (out.eff_opt.roi_indices.empty()) {
      throw std::invalid_argument(
          "roi_indices must be non-empty when spatial_reduction='roi_subset'.");
    }
    out.roi_idx.reserve(out.eff_opt.roi_indices.size());
    for (int64_t r : out.eff_opt.roi_indices) {
      if (r < 0 || r >= static_cast<int64_t>(S_raw)) {
        throw std::invalid_argument("FeatureTarget roi_indices out of range");
      }
      out.roi_idx.push_back(static_cast<size_t>(r));
    }
    out.S_eff = out.roi_idx.size();
  } else if (out.sr == SpatialReduction::Mean) {
    out.S_eff = 1u;
  } else if (out.sr == SpatialReduction::MeanStd) {
    out.S_eff = 2u;
  } else if (out.sr == SpatialReduction::None) {
    out.S_eff = S_raw;
  } else {
    throw std::invalid_argument("Unsupported SpatialReduction enum value");
  }

  out.C_eff = tvb::detail::checked_mul(
      tvb::detail::checked_mul(out.V_eff, out.S_eff, "FeatureTarget C_eff"),
      out.M_eff, "FeatureTarget C_eff");
  out.y_2d.resize(tvb::detail::checked_mul(out.T_sel, out.C_eff,
                                           "FeatureTarget y_2d"));

  const size_t stride_m = 1u;
  const size_t stride_s = out.M_raw;
  const size_t stride_v = S_raw * out.M_raw;
  const size_t stride_t = out.V_raw * stride_v;

  auto read_src = [&](size_t ti, size_t vi, size_t si, size_t mi) -> double {
    if (out.is_4d) {
      return static_cast<double>(
          data[ti * stride_t + vi * stride_v + si * stride_s + mi * stride_m]);
    }
    return static_cast<double>(data[ti * S_raw + si]);
  };
  auto read_v = [&](size_t ti, size_t v_pos, size_t si, size_t mi) -> double {
    if (!out.voi_weights.empty()) {
      double acc = 0.0;
      for (size_t k = 0u; k < out.voi_weights.size(); ++k) {
        const double wk = out.voi_weights[k];
        if (wk != 0.0) {
          acc += wk * read_src(ti, out.v_idx[k], si, mi);
        }
      }
      return acc;
    }
    return read_src(ti, out.v_idx[v_pos], si, mi);
  };

  if (out.sr == SpatialReduction::None) {
    for (size_t t = 0u; t < out.T_sel; ++t) {
      const size_t ti = out.t_idx[t];
      for (size_t v = 0u; v < out.V_eff; ++v) {
        for (size_t s = 0u; s < S_raw; ++s) {
          for (size_t m = 0u; m < out.M_eff; ++m) {
            const size_t c = (v * out.S_eff + s) * out.M_eff + m;
            out.y_2d[t * out.C_eff + c] = read_v(ti, v, s, out.m_idx[m]);
          }
        }
      }
    }
  } else if (out.sr == SpatialReduction::RoiSubset) {
    for (size_t t = 0u; t < out.T_sel; ++t) {
      const size_t ti = out.t_idx[t];
      for (size_t v = 0u; v < out.V_eff; ++v) {
        for (size_t ri = 0u; ri < out.S_eff; ++ri) {
          const size_t si = out.roi_idx[ri];
          for (size_t m = 0u; m < out.M_eff; ++m) {
            const size_t c = (v * out.S_eff + ri) * out.M_eff + m;
            out.y_2d[t * out.C_eff + c] = read_v(ti, v, si, out.m_idx[m]);
          }
        }
      }
    }
  } else if (out.sr == SpatialReduction::Mean) {
    const double inv_S = 1.0 / static_cast<double>(S_raw);
    for (size_t t = 0u; t < out.T_sel; ++t) {
      const size_t ti = out.t_idx[t];
      for (size_t v = 0u; v < out.V_eff; ++v) {
        for (size_t m = 0u; m < out.M_eff; ++m) {
          const size_t mi = out.m_idx[m];
          double acc = 0.0;
          for (size_t s = 0u; s < S_raw; ++s) acc += read_v(ti, v, s, mi);
          const size_t c = v * out.M_eff + m;
          out.y_2d[t * out.C_eff + c] = acc * inv_S;
        }
      }
    }
  } else {
    const double inv_S = 1.0 / static_cast<double>(S_raw);
    const size_t tvm_sz = tvb::detail::checked_mul(
        tvb::detail::checked_mul(out.T_sel, out.V_eff, "FeatureTarget MeanStd"),
        out.M_eff, "FeatureTarget MeanStd");
    const size_t sub_sz =
        tvb::detail::checked_mul(tvm_sz, S_raw, "FeatureTarget MeanStd");
    out.mean_std_diff.resize(sub_sz);
    out.mean_std_std.resize(tvm_sz);
    for (size_t t = 0u; t < out.T_sel; ++t) {
      const size_t ti = out.t_idx[t];
      for (size_t v = 0u; v < out.V_eff; ++v) {
        for (size_t m = 0u; m < out.M_eff; ++m) {
          const size_t mi = out.m_idx[m];
          double mu = 0.0;
          for (size_t s = 0u; s < S_raw; ++s) mu += read_v(ti, v, s, mi);
          mu *= inv_S;
          double var = 0.0;
          const size_t base_tvm = (t * out.V_eff + v) * out.M_eff + m;
          for (size_t s = 0u; s < S_raw; ++s) {
            const double d = read_v(ti, v, s, mi) - mu;
            const size_t sub_i =
                ((t * out.V_eff + v) * S_raw + s) * out.M_eff + m;
            out.mean_std_diff[sub_i] = d;
            var += d * d;
          }
          const double sd = std::sqrt(var * inv_S + 1e-12);
          out.mean_std_std[base_tvm] = sd;
          const size_t c_mu = (v * 2u + 0u) * out.M_eff + m;
          const size_t c_sd = (v * 2u + 1u) * out.M_eff + m;
          out.y_2d[t * out.C_eff + c_mu] = mu;
          out.y_2d[t * out.C_eff + c_sd] = sd;
        }
      }
    }
  }
  return out;
}

template <typename DataT>
void embed_cotan_2d_to_raw(const Sliced2dPayload<DataT> &meta,
                           const std::vector<double> &gy, double weight,
                           float *cot_out) {
  if (cot_out == nullptr) return;
  if (meta.is_4d) {
    (void)checked_shape_size({meta.T_raw, meta.V_raw, meta.S_raw, meta.M_raw},
                             "embed_cotan_2d_to_raw");
  } else {
    (void)checked_shape_size({meta.T_raw, meta.S_raw},
                             "embed_cotan_2d_to_raw");
  }
  const size_t S_raw = meta.S_raw;
  const size_t stride_s = meta.M_raw;
  const size_t stride_v = S_raw * meta.M_raw;
  const size_t stride_t = meta.V_raw * stride_v;

  auto add_dst = [&](size_t ti, size_t vi, size_t si, size_t mi, double val) {
    const float fval = static_cast<float>(val);
    if (meta.is_4d) {
      cot_out[ti * stride_t + vi * stride_v + si * stride_s + mi] += fval;
    } else {
      cot_out[ti * S_raw + si] += fval;
    }
  };
  auto add_v = [&](size_t ti, size_t v_pos, size_t si, size_t mi, double val) {
    if (!meta.voi_weights.empty()) {
      for (size_t k = 0u; k < meta.voi_weights.size(); ++k) {
        const double wk = meta.voi_weights[k];
        if (wk != 0.0) {
          add_dst(ti, meta.v_idx[k], si, mi, val * wk);
        }
      }
      return;
    }
    add_dst(ti, meta.v_idx[v_pos], si, mi, val);
  };

  if (meta.sr == SpatialReduction::None) {
    for (size_t t = 0u; t < meta.T_sel; ++t) {
      const size_t ti = meta.t_idx[t];
      for (size_t v = 0u; v < meta.V_eff; ++v) {
        for (size_t s = 0u; s < S_raw; ++s) {
          for (size_t m = 0u; m < meta.M_eff; ++m) {
            const size_t c = (v * meta.S_eff + s) * meta.M_eff + m;
            add_v(ti, v, s, meta.m_idx[m], weight * gy[t * meta.C_eff + c]);
          }
        }
      }
    }
  } else if (meta.sr == SpatialReduction::RoiSubset) {
    const size_t sub_sz = tvb::detail::checked_mul(
        tvb::detail::checked_mul(
            tvb::detail::checked_mul(meta.T_sel, meta.V_eff,
                                     "embed_cotan_2d_to_raw"),
            S_raw, "embed_cotan_2d_to_raw"),
        meta.M_eff, "embed_cotan_2d_to_raw");
    std::vector<double> g_sub(sub_sz, 0.0);
    for (size_t t = 0u; t < meta.T_sel; ++t) {
      for (size_t v = 0u; v < meta.V_eff; ++v) {
        for (size_t ri = 0u; ri < meta.S_eff; ++ri) {
          const size_t si = meta.roi_idx[ri];
          for (size_t m = 0u; m < meta.M_eff; ++m) {
            const size_t c = (v * meta.S_eff + ri) * meta.M_eff + m;
            const size_t sub_i =
                ((t * meta.V_eff + v) * S_raw + si) * meta.M_eff + m;
            g_sub[sub_i] += weight * gy[t * meta.C_eff + c];
          }
        }
      }
    }
    for (size_t t = 0u; t < meta.T_sel; ++t) {
      const size_t ti = meta.t_idx[t];
      for (size_t v = 0u; v < meta.V_eff; ++v) {
        for (size_t s = 0u; s < S_raw; ++s) {
          for (size_t m = 0u; m < meta.M_eff; ++m) {
            const size_t sub_i =
                ((t * meta.V_eff + v) * S_raw + s) * meta.M_eff + m;
            add_v(ti, v, s, meta.m_idx[m], g_sub[sub_i]);
          }
        }
      }
    }
  } else if (meta.sr == SpatialReduction::Mean) {
    const double inv_S = 1.0 / static_cast<double>(S_raw);
    for (size_t t = 0u; t < meta.T_sel; ++t) {
      const size_t ti = meta.t_idx[t];
      for (size_t v = 0u; v < meta.V_eff; ++v) {
        for (size_t m = 0u; m < meta.M_eff; ++m) {
          const size_t c = v * meta.M_eff + m;
          const double g_val = weight * gy[t * meta.C_eff + c] * inv_S;
          const size_t mi = meta.m_idx[m];
          for (size_t s = 0u; s < S_raw; ++s) {
            add_v(ti, v, s, mi, g_val);
          }
        }
      }
    }
  } else {
    const double inv_S = 1.0 / static_cast<double>(S_raw);
    for (size_t t = 0u; t < meta.T_sel; ++t) {
      const size_t ti = meta.t_idx[t];
      for (size_t v = 0u; v < meta.V_eff; ++v) {
        for (size_t m = 0u; m < meta.M_eff; ++m) {
          const size_t mi = meta.m_idx[m];
          const size_t c_mu = (v * 2u + 0u) * meta.M_eff + m;
          const size_t c_sd = (v * 2u + 1u) * meta.M_eff + m;
          const double g_mu = weight * gy[t * meta.C_eff + c_mu] * inv_S;
          const size_t base_tvm = (t * meta.V_eff + v) * meta.M_eff + m;
          const double g_sd = weight * gy[t * meta.C_eff + c_sd] * inv_S /
                              meta.mean_std_std[base_tvm];
          for (size_t s = 0u; s < S_raw; ++s) {
            const size_t sub_i =
                ((t * meta.V_eff + v) * S_raw + s) * meta.M_eff + m;
            add_v(ti, v, s, mi, g_mu + g_sd * meta.mean_std_diff[sub_i]);
          }
        }
      }
    }
  }
}

template <typename DataT>
FeatureExtractResult extract_feature_target_impl(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const DataT *data, const std::vector<size_t> &data_shape) {
  reject_if_non_differentiable_feature(spec.feature);
  const auto sliced = slice_input_to_2d(spec, times, n_times, data, data_shape);
  const FeatureVjp2dResult r = compute_feature_vjp_2d(
      spec.feature, sliced.y_2d.data(), sliced.T_sel, sliced.C_eff, nullptr,
      size_t{0}, sliced.eff_opt);
  return {std::move(r.features), std::move(r.feat_shape)};
}

struct CachedFeatureEval2d {
  std::vector<double> features;
  std::vector<size_t> feat_shape;
  std::function<std::vector<double>(const double *gf, size_t gf_len)> pullback;
};

bool try_cached_feature_eval_2d(const std::string &feature, const double *y,
                                size_t T, size_t C, const FeatureOptions &opt,
                                bool need_grad, CachedFeatureEval2d &out) {
  // Single-pass forward + cached pullback eliminating 2x-4x redundant forward recomputes.
  if (feature == "welch_psd" || feature == "psd_raw" ||
      feature == "spectral_centroid" || feature == "soft_peak_freq") {
    const double fs = resolve_effective_fs(opt, nullptr, 0u);
    const int T_clamped = static_cast<int>(std::min<size_t>(
        T, static_cast<size_t>(std::numeric_limits<int>::max())));
    const auto [eff_np_i, eff_nov_i] =
        tvb::ir::resolve_welch_window(T_clamped, opt.nperseg, opt.noverlap);
    const size_t eff_np = static_cast<size_t>(eff_np_i);
    const size_t eff_nov = static_cast<size_t>(eff_nov_i);
    const size_t req_nfft = (opt.nfft > 0) ? static_cast<size_t>(opt.nfft) : 0u;
    auto fwd = std::make_shared<WelchPsdCache>(
        welch_psd_forward_cache(y, T, C, eff_np, eff_nov, fs,
                                opt.detrend_mean, req_nfft));

    if (feature == "psd_raw") {
      FeatureOptions raw_opt = opt;
      raw_opt.lo.reset();
      raw_opt.hi.reset();
      raw_opt.log_psd = false;
      auto sel_bins = std::make_shared<std::vector<size_t>>(
          select_spectral_bins(fwd->freqs, raw_opt, /*welch_rules=*/true));
      const size_t F_sel = sel_bins->size();
      out.feat_shape = {F_sel, C};
      out.features.resize(F_sel * C);
      for (size_t k = 0u; k < F_sel; ++k) {
        std::copy_n(fwd->psd.data() + (*sel_bins)[k] * C, C,
                    out.features.data() + k * C);
      }
      if (need_grad) {
        out.pullback = [T, C, fwd, sel_bins](const double *gf, size_t gf_len) {
          const double *g =
              checked_grad_ptr("psd_raw", gf, gf_len, sel_bins->size() * C);
          if (g == nullptr) return std::vector<double>(T * C, 0.0);
          std::vector<double> g_full(fwd->n_freqs * C, 0.0);
          for (size_t k = 0u; k < sel_bins->size(); ++k) {
            const size_t dk = (*sel_bins)[k];
            for (size_t c = 0u; c < C; ++c) g_full[dk * C + c] += g[k * C + c];
          }
          return welch_psd_backward(*fwd, g_full.data());
        };
      }
      return true;
    }

    auto sel_bins = std::make_shared<std::vector<size_t>>(
        select_spectral_bins(fwd->freqs, opt, /*welch_rules=*/true));
    const size_t F_sel = sel_bins->size();
    if (feature == "welch_psd") {
      if (opt.log_psd && !(opt.log_eps > 0.0 && std::isfinite(opt.log_eps))) {
        throw std::invalid_argument("welch_psd: log_eps must be finite > 0");
      }
      const bool log_psd = opt.log_psd;
      const double log_eps = opt.log_eps;
      out.feat_shape = {F_sel, C};
      out.features.resize(F_sel * C);
      auto psd_sel = log_psd ? std::make_shared<std::vector<double>>(F_sel * C)
                             : std::shared_ptr<std::vector<double>>();
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t sk = (*sel_bins)[k];
        for (size_t c = 0u; c < C; ++c) {
          const double p = fwd->psd[sk * C + c];
          if (log_psd) (*psd_sel)[k * C + c] = p;
          out.features[k * C + c] = log_psd ? std::log(p + log_eps) : p;
        }
      }
      if (need_grad) {
        out.pullback = [T, C, fwd, sel_bins, log_psd, log_eps,
                        psd_sel](const double *gf, size_t gf_len) {
          const double *g =
              checked_grad_ptr("welch_psd", gf, gf_len, sel_bins->size() * C);
          if (g == nullptr) return std::vector<double>(T * C, 0.0);
          std::vector<double> g_full(fwd->n_freqs * C, 0.0);
          for (size_t k = 0u; k < sel_bins->size(); ++k) {
            const size_t dk = (*sel_bins)[k];
            for (size_t c = 0u; c < C; ++c) {
              const double gv = g[k * C + c];
              g_full[dk * C + c] +=
                  log_psd ? (gv / ((*psd_sel)[k * C + c] + log_eps)) : gv;
            }
          }
          return welch_psd_backward(*fwd, g_full.data());
        };
      }
      return true;
    }

    if (feature == "spectral_centroid") {
      const double eps = opt.eps.value_or(1e-12);
      out.feat_shape = {C};
      out.features.assign(C, 0.0);
      auto den = std::make_shared<std::vector<double>>(C, eps);
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t sk = (*sel_bins)[k];
        const double fk = fwd->freqs[sk];
        for (size_t c = 0u; c < C; ++c) {
          const double p = fwd->psd[sk * C + c];
          (*den)[c] += p;
          out.features[c] += fk * p;
        }
      }
      for (size_t c = 0u; c < C; ++c) out.features[c] /= (*den)[c];
      if (need_grad) {
        auto feats_copy = out.features;
        out.pullback = [T, C, fwd, sel_bins, den, feats_copy](
                           const double *gf, size_t gf_len) {
          const double *g =
              checked_grad_ptr("spectral_centroid", gf, gf_len, C);
          if (g == nullptr) return std::vector<double>(T * C, 0.0);
          std::vector<double> g_full(fwd->n_freqs * C, 0.0);
          for (size_t k = 0u; k < sel_bins->size(); ++k) {
            const size_t dk = (*sel_bins)[k];
            const double fk = fwd->freqs[dk];
            for (size_t c = 0u; c < C; ++c) {
              g_full[dk * C + c] += g[c] * (fk - feats_copy[c]) / (*den)[c];
            }
          }
          return welch_psd_backward(*fwd, g_full.data());
        };
      }
      return true;
    }

    // soft_peak_freq
    const double temp = opt.soft_peak_temp;
    if (!(std::isfinite(temp) && temp > 0.0)) {
      throw std::invalid_argument(
          "soft_peak_freq: finite soft_peak_temp > 0 required");
    }
    out.feat_shape = {C};
    out.features.assign(C, 0.0);
    auto log_floors = std::make_shared<std::vector<double>>(C, 0.0);
    auto log_maxs = std::make_shared<std::vector<double>>(C, 0.0);
    auto denoms = std::make_shared<std::vector<double>>(C, 0.0);
    for (size_t c = 0u; c < C; ++c) {
      double max_p = fwd->psd[(*sel_bins)[0] * C + c];
      for (size_t k = 1u; k < F_sel; ++k) {
        max_p = std::max(max_p, fwd->psd[(*sel_bins)[k] * C + c]);
      }
      const double log_floor =
          std::max(max_p * 1e-12, std::numeric_limits<double>::min());
      const double log_max = std::log(std::max(max_p, 0.0) + log_floor);
      double denom = 0.0, fp = 0.0;
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t sk = (*sel_bins)[k];
        const double pk = std::max(fwd->psd[sk * C + c], 0.0);
        const double w = std::exp((std::log(pk + log_floor) - log_max) / temp);
        denom += w;
        fp += w * fwd->freqs[sk];
      }
      (*log_floors)[c] = log_floor;
      (*log_maxs)[c] = log_max;
      (*denoms)[c] = denom;
      out.features[c] = fp / denom;
    }
    if (need_grad) {
      auto feats_copy = out.features;
      out.pullback = [T, C, fwd, sel_bins, temp, log_floors, log_maxs, denoms,
                      feats_copy](const double *gf, size_t gf_len) {
        const double *g = checked_grad_ptr("soft_peak_freq", gf, gf_len, C);
        if (g == nullptr) return std::vector<double>(T * C, 0.0);
        std::vector<double> g_full(fwd->n_freqs * C, 0.0);
        for (size_t c = 0u; c < C; ++c) {
          const double g_over_temp = g[c] / temp;
          const double log_floor = (*log_floors)[c];
          const double log_max = (*log_maxs)[c];
          for (size_t k = 0u; k < sel_bins->size(); ++k) {
            const size_t dk = (*sel_bins)[k];
            const double raw_p = fwd->psd[dk * C + c];
            if (raw_p < 0.0) continue;
            const double p_eff = raw_p + log_floor;
            const double prob =
                std::exp((std::log(p_eff) - log_max) / temp) / (*denoms)[c];
            g_full[dk * C + c] +=
                g_over_temp * (prob / p_eff) * (fwd->freqs[dk] - feats_copy[c]);
          }
        }
        return welch_psd_backward(*fwd, g_full.data());
      };
    }
    return true;
  }

  if (feature == "band_coherence" || feature == "spectral_coherence") {
    const double fs = resolve_effective_fs(opt, nullptr, 0u);
    const double eps = opt.eps.value_or(1e-12);
    const int T_clamped = static_cast<int>(std::min<size_t>(
        T, static_cast<size_t>(std::numeric_limits<int>::max())));
    const auto [eff_np_i, eff_nov_i] =
        tvb::ir::resolve_welch_window(T_clamped, opt.nperseg, opt.noverlap);
    const size_t eff_np = static_cast<size_t>(eff_np_i);
    const size_t eff_nov = static_cast<size_t>(eff_nov_i);
    const size_t req_nfft = (opt.nfft > 0) ? static_cast<size_t>(opt.nfft) : 0u;
    auto fwd = std::make_shared<CoherenceCache>(
        spectral_coherence_forward_cache(y, T, C, eff_np, eff_nov, fs, eps,
                                         opt.detrend_mean, req_nfft));
    auto sel_bins = std::make_shared<std::vector<size_t>>(
        select_spectral_bins(fwd->freqs, opt, /*welch_rules=*/true));
    const size_t F_sel = sel_bins->size();
    const size_t M = fwd->n_pairs;
    if (feature == "band_coherence") {
      out.feat_shape = {M};
      out.features.assign(M, 0.0);
      const double inv_F = 1.0 / static_cast<double>(F_sel);
      for (size_t k = 0u; k < F_sel; ++k) {
        const size_t sk = (*sel_bins)[k];
        for (size_t p = 0u; p < M; ++p)
          out.features[p] += fwd->coherence[sk * M + p];
      }
      for (size_t p = 0u; p < M; ++p) out.features[p] *= inv_F;
      if (need_grad) {
        out.pullback = [T, C, fwd, M, inv_F, sel_bins](const double *gf,
                                                       size_t gf_len) {
          const double *g =
              checked_grad_ptr("band_coherence", gf, gf_len, M);
          if (g == nullptr) return std::vector<double>(T * C, 0.0);
          std::vector<double> g_full(fwd->n_freqs * M, 0.0);
          for (size_t k = 0u; k < sel_bins->size(); ++k) {
            const size_t dk = (*sel_bins)[k];
            for (size_t p = 0u; p < M; ++p) g_full[dk * M + p] += g[p] * inv_F;
          }
          return spectral_coherence_backward(*fwd, g_full.data());
        };
      }
      return true;
    }
    out.feat_shape = {F_sel, M};
    out.features.resize(F_sel * M);
    for (size_t k = 0u; k < F_sel; ++k) {
      std::copy_n(fwd->coherence.data() + (*sel_bins)[k] * M, M,
                  out.features.data() + k * M);
    }
    if (need_grad) {
      out.pullback = [T, C, fwd, M, sel_bins](const double *gf, size_t gf_len) {
        const double *g = checked_grad_ptr("spectral_coherence", gf, gf_len,
                                           sel_bins->size() * M);
        if (g == nullptr) return std::vector<double>(T * C, 0.0);
        std::vector<double> g_full(fwd->n_freqs * M, 0.0);
        for (size_t k = 0u; k < sel_bins->size(); ++k) {
          const size_t dk = (*sel_bins)[k];
          for (size_t p = 0u; p < M; ++p) g_full[dk * M + p] += g[k * M + p];
        }
        return spectral_coherence_backward(*fwd, g_full.data());
      };
    }
    return true;
  }

  if (feature == "fc_sc_corr") {
    const double eps = opt.eps.value_or(1e-6);
    if (C < 3u) {
      throw std::invalid_argument(
          "fc_sc_corr requires >= 3 spatial channels (n_pairs >= 2)");
    }
    auto fc_cache = std::make_shared<FcCorrcoefCache>(
        fc_corrcoef_tril_forward_cache(y, T, C, false, 0.0, eps));
    const size_t M = fc_cache->features.size();
    if (opt.sc_tril.size() != M || M < 2u) {
      throw std::invalid_argument(
          "fc_sc_corr sc_tril size must match n_pairs >= 2");
    }
    check_all_finite(opt.sc_tril,
                     "fc_sc_corr: sc_tril contains non-finite values");
    const double inv_M = 1.0 / static_cast<double>(M);
    double mr = 0.0, ms = 0.0;
    for (size_t k = 0u; k < M; ++k) {
      mr += fc_cache->features[k];
      ms += opt.sc_tril[k];
    }
    mr *= inv_M;
    ms *= inv_M;
    auto dr = std::make_shared<std::vector<double>>(M);
    auto ds = std::make_shared<std::vector<double>>(M);
    double sr2 = 0.0, ss2 = 0.0, dot = 0.0;
    for (size_t k = 0u; k < M; ++k) {
      (*dr)[k] = fc_cache->features[k] - mr;
      (*ds)[k] = opt.sc_tril[k] - ms;
      sr2 += (*dr)[k] * (*dr)[k];
      ss2 += (*ds)[k] * (*ds)[k];
      dot += (*dr)[k] * (*ds)[k];
    }
    const double nr = std::sqrt(sr2 + eps * eps);
    const double ns = std::sqrt(ss2);
    if (!(ns > 0.0 && std::isfinite(ns))) {
      throw std::invalid_argument(
          "FeatureTarget('fc_sc_corr') requires non-constant sc_tril.");
    }
    const double corr = dot / (nr * ns);
    out.feat_shape = {1u};
    out.features = {corr};
    if (need_grad) {
      out.pullback = [T, C, M, inv_M, nr, ns, corr, dr, ds, fc_cache](
                         const double *gf, size_t gf_len) {
        const double *g = checked_grad_ptr("fc_sc_corr", gf, gf_len, 1u);
        if (g == nullptr) return std::vector<double>(T * C, 0.0);
        const double gc = g[0];
        std::vector<double> g_dr(M);
        double mean_gdr = 0.0;
        const double inv_nr_ns = 1.0 / (nr * ns);
        const double corr_inv_nr2 = corr / (nr * nr);
        for (size_t k = 0u; k < M; ++k) {
          g_dr[k] = gc * ((*ds)[k] * inv_nr_ns - (*dr)[k] * corr_inv_nr2);
          mean_gdr += g_dr[k];
        }
        mean_gdr *= inv_M;
        for (size_t k = 0u; k < M; ++k) g_dr[k] -= mean_gdr;
        return fc_corrcoef_tril_backward(*fc_cache, g_dr.data());
      };
    }
    return true;
  }

  if (feature == "fc_summary") {
    if (C < 2u) {
      throw std::invalid_argument(
          "FeatureTarget('fc_summary') requires >= 2 spatial channels.");
    }
    const double eps = opt.eps.value_or(1e-6);
    auto fc_cache = std::make_shared<FcCorrcoefCache>(
        fc_corrcoef_tril_forward_cache(y, T, C, false, 0.0, eps));
    const size_t M = fc_cache->features.size();
    const FeatureVjpResult m5 =
        temporal_moments_vjp(fc_cache->features.data(), M, 1u, nullptr, eps);
    double mean_r = 0.0;
    for (double v : fc_cache->features) mean_r += v;
    mean_r /= static_cast<double>(M);
    double m2_fc = 0.0;
    for (double v : fc_cache->features) {
      const double d = v - mean_r;
      m2_fc += d * d;
    }
    m2_fc /= static_cast<double>(M);
    const bool degen = (M < 2u) || (m2_fc <= 1e-30);
    const double std_v = (M < 2u) ? 0.0 : m5.features[1];
    const double skew_v = degen ? 0.0 : m5.features[2];
    const double kurt_v = degen ? 0.0 : m5.features[3];
    const FeatureVjpResult ev = fc_eigenspectrum_vjp(y, T, C, nullptr, eps);
    const double lam_norm = ev.features[C - 1u] / static_cast<double>(C);
    out.feat_shape = {5u};
    out.features = {m5.features[0], std_v, skew_v, kurt_v, lam_norm};
    if (need_grad) {
      out.pullback = [y, T, C, M, eps, degen, fc_cache](const double *gf,
                                                         size_t gf_len) {
        const double *g = checked_grad_ptr("fc_summary", gf, gf_len, 5u);
        if (g == nullptr) return std::vector<double>(T * C, 0.0);
        std::array<double, 5> gm{g[0], (M < 2u) ? 0.0 : g[1],
                                 degen ? 0.0 : g[2], degen ? 0.0 : g[3], 0.0};
        const FeatureVjpResult gr = temporal_moments_vjp(
            fc_cache->features.data(), M, 1u, gm.data(), eps);
        const std::vector<double> gy_fc =
            fc_corrcoef_tril_backward(*fc_cache, gr.grad_input.data());
        std::vector<double> ge(C, 0.0);
        ge[C - 1u] = g[4] / static_cast<double>(C);
        const FeatureVjpResult gy_eig =
            fc_eigenspectrum_vjp(y, T, C, ge.data(), eps);
        std::vector<double> grad_in(T * C);
        for (size_t i = 0u; i < T * C; ++i) {
          grad_in[i] = gy_fc[i] + gy_eig.grad_input[i];
        }
        return grad_in;
      };
    }
    return true;
  }

  if (feature == "fcd_summary") {
    const int win_len_i =
        opt.fcd_win_samples.value_or(tvb::ir::kDefaultFcdWinSamples);
    const int win_step_i =
        opt.fcd_step_samples.value_or(std::max(1, win_len_i / 2));
    if (win_len_i < 2 || win_step_i < 1) {
      throw std::invalid_argument(
          "FeatureTarget('fcd_summary') requires fcd_win_samples >= 2 and fcd_step_samples >= 1");
    }
    const size_t win_len = static_cast<size_t>(win_len_i);
    const size_t win_step = static_cast<size_t>(win_step_i);
    const double eps = opt.eps.value_or(1e-6);
    auto cache = std::make_shared<FcdForwardCache>(
        fcd_compute_forward(y, T, C, win_len, win_step, eps, "fcd_summary"));
    const size_t N_fcd = cache->N_fcd;
    const double inv_N = 1.0 / static_cast<double>(N_fcd);
    double mean_f = 0.0;
    for (double v : cache->fcd_vals) mean_f += v;
    mean_f *= inv_N;
    auto df = std::make_shared<std::vector<double>>(N_fcd);
    double var_f = 0.0;
    for (size_t i = 0u; i < N_fcd; ++i) {
      (*df)[i] = cache->fcd_vals[i] - mean_f;
      var_f += (*df)[i] * (*df)[i];
    }
    const double std_f = std::sqrt(var_f * inv_N + eps * eps);
    std::vector<size_t> fcd_order(N_fcd);
    std::iota(fcd_order.begin(), fcd_order.end(), size_t{0});
    std::stable_sort(fcd_order.begin(), fcd_order.end(),
                     [&](size_t a, size_t b) {
                       return nan_safe_less(cache->fcd_vals[a],
                                            cache->fcd_vals[b]);
                     });
    const auto q25 = linear_quantile_from_sorted_order(cache->fcd_vals.data(),
                                                       fcd_order, 0.25);
    const auto q50 = linear_quantile_from_sorted_order(cache->fcd_vals.data(),
                                                       fcd_order, 0.50);
    const auto q75 = linear_quantile_from_sorted_order(cache->fcd_vals.data(),
                                                       fcd_order, 0.75);
    out.feat_shape = {5u};
    out.features = {mean_f, std_f, q25.val, q50.val, q75.val};
    if (need_grad) {
      out.pullback = [y, T, C, win_len, win_step, eps, N_fcd, inv_N, std_f,
                      cache, df, q25, q50,
                      q75](const double *gf, size_t gf_len) {
        const double *g = checked_grad_ptr("fcd_summary", gf, gf_len, 5u);
        std::vector<double> grad_in(T * C, 0.0);
        if (g == nullptr) return grad_in;
        std::vector<double> g_fcd(N_fcd);
        const double g0 = g[0] * inv_N;
        const double g1 = g[1] * inv_N / std_f;
        for (size_t i = 0u; i < N_fcd; ++i) g_fcd[i] = g0 + g1 * (*df)[i];
        g_fcd[q25.i_lo] += g[2] * q25.w_lo;
        g_fcd[q25.i_hi] += g[2] * q25.w_hi;
        g_fcd[q50.i_lo] += g[3] * q50.w_lo;
        g_fcd[q50.i_hi] += g[3] * q50.w_hi;
        g_fcd[q75.i_lo] += g[4] * q75.w_lo;
        g_fcd[q75.i_hi] += g[4] * q75.w_hi;
        fcd_compute_backward(y, C, win_len, win_step, eps, *cache, g_fcd.data(),
                             grad_in.data());
        return grad_in;
      };
    }
    return true;
  }

  return false;
}

template <typename DataT>
double eval_feature_target_impl(const FeatureTargetSpec &spec,
                                const double *times, size_t n_times,
                                const DataT *data,
                                const std::vector<size_t> &data_shape,
                                float *cot_out) {
  reject_if_non_differentiable_feature(spec.feature);
  if (spec.loss == LossKind::EnvelopePhase) {
    throw std::invalid_argument(
        "Unsupported FeatureTarget loss 'envelope_phase'");
  }
  if (!std::isfinite(spec.weight)) {
    throw std::invalid_argument("FeatureTarget.weight must be finite");
  }
  const std::vector<size_t> tgt_sh = resolve_explicit_shape(
      spec.target_value, spec.target_shape, "FeatureTarget.target_value");
  check_all_finite(spec.target_value,
                   "FeatureTarget.target_value contains non-finite values");

  if (spec.feature == "fcd" || spec.feature == "fcd_wasserstein") {
    if (spec.loss != LossKind::Mse) {
      throw std::invalid_argument(
          "FeatureTarget('" + spec.feature +
          "') uses built-in 1D Wasserstein loss and only supports default loss='mse' (configure fcd_p_order=1 or 2)");
    }
    if (!spec.options.loss_weights.empty() ||
        !spec.options.loss_weights_shape.empty()) {
      throw std::invalid_argument(
          "FeatureTarget('" + spec.feature +
          "') does not support loss_weights");
    }
  }

  const auto sliced = slice_input_to_2d(spec, times, n_times, data, data_shape);

  if (spec.feature == "fcd" || spec.feature == "fcd_wasserstein") {
    const int win_len_i =
        sliced.eff_opt.fcd_win_samples.value_or(tvb::ir::kDefaultFcdWinSamples);
    const int win_step_i = sliced.eff_opt.fcd_step_samples.value_or(
        std::max(1, win_len_i / 2));
    if (win_len_i < 2 || win_step_i < 1) {
      throw std::invalid_argument(
          "FeatureTarget('fcd_wasserstein') requires window_len >= 2 and window_step >= 1");
    }
    const double eps = sliced.eff_opt.eps.value_or(1e-6);
    const LossVjpResult lres = fcd_wasserstein_loss_vjp(
        sliced.y_2d.data(), sliced.T_sel, sliced.C_eff,
        static_cast<size_t>(win_len_i), static_cast<size_t>(win_step_i),
        spec.target_value.data(), spec.target_value.size(),
        sliced.eff_opt.fcd_p_order, eps);
    const double loss_w = spec.weight * lres.loss;
    if (cot_out != nullptr) {
      embed_cotan_2d_to_raw(sliced, lres.grad, spec.weight, cot_out);
    }
    return loss_w;
  }

  const double l_eps =
      sliced.eff_opt.loss_eps.value_or(sliced.eff_opt.eps.value_or(1e-6));
  if (sliced.eff_opt.eps.has_value() &&
      !(*sliced.eff_opt.eps > 0.0 && std::isfinite(*sliced.eff_opt.eps))) {
    throw std::invalid_argument(
        "compute_feature_vjp_2d: eps must be finite > 0");
  }
  reject_if_non_differentiable_feature(spec.feature);

  CachedFeatureEval2d cached;
  if (try_cached_feature_eval_2d(spec.feature, sliced.y_2d.data(), sliced.T_sel,
                                 sliced.C_eff, sliced.eff_opt,
                                 cot_out != nullptr, cached)) {
    const LossVjpResult lres = combine_feature_loss(
        cached.features, cached.feat_shape, spec.target_value, tgt_sh,
        spec.loss, sliced.eff_opt.loss_delta, l_eps,
        sliced.eff_opt.loss_weights, sliced.eff_opt.loss_weights_shape);
    const double loss_w = spec.weight * lres.loss;
    if (cot_out != nullptr && cached.pullback) {
      const std::vector<double> grad_in =
          cached.pullback(lres.grad.data(), lres.grad.size());
      embed_cotan_2d_to_raw(sliced, grad_in, spec.weight, cot_out);
    }
    return loss_w;
  }

  const FeatureVjp2dResult fwd = compute_feature_vjp_2d(
      spec.feature, sliced.y_2d.data(), sliced.T_sel, sliced.C_eff, nullptr,
      size_t{0}, sliced.eff_opt);

  const LossVjpResult lres = combine_feature_loss(
      fwd.features, fwd.feat_shape, spec.target_value, tgt_sh, spec.loss,
      sliced.eff_opt.loss_delta, l_eps, sliced.eff_opt.loss_weights,
      sliced.eff_opt.loss_weights_shape);
  const double loss_w = spec.weight * lres.loss;
  if (cot_out != nullptr) {
    const FeatureVjp2dResult bwd = compute_feature_vjp_2d(
        spec.feature, sliced.y_2d.data(), sliced.T_sel, sliced.C_eff,
        lres.grad.data(), lres.grad.size(), sliced.eff_opt);
    embed_cotan_2d_to_raw(sliced, bwd.grad_input, spec.weight, cot_out);
  }
  return loss_w;
}

template <typename DataT>
double eval_trajectory_target_impl(const TrajectoryTargetSpec &spec,
                                   const DataT *data,
                                   const std::vector<size_t> &data_shape,
                                   float *cot_out) {
  if (data_shape.empty()) {
    throw std::invalid_argument(
        "TrajectoryTarget requires non-empty monitor data");
  }
  const size_t T_raw = data_shape[0];
  if (T_raw == 0u) {
    throw std::invalid_argument(
        "TrajectoryTarget received 0 post-burn samples; reduce burn_in or increase simulation_length.");
  }
  (void)checked_shape_size(data_shape, "TrajectoryTarget");
  if (data == nullptr) {
    throw std::invalid_argument(
        "TrajectoryTarget requires non-empty monitor data");
  }
  if (!std::isfinite(spec.weight)) {
    throw std::invalid_argument("TrajectoryTarget.weight must be finite");
  }
  const std::vector<size_t> tgt_sh = resolve_explicit_shape(
      spec.target_data, spec.target_shape, "TrajectoryTarget.target_data");
  check_all_finite(spec.target_data,
                   "TrajectoryTarget.target_data contains non-finite values");

  if (spec.loss != LossKind::Mse && spec.loss != LossKind::Rmse &&
      (!spec.weights.empty() || !spec.weights_shape.empty())) {
    throw std::invalid_argument(
        "TrajectoryTarget weights are only supported with loss='mse' or loss='rmse'");
  }

  const bool slice_4d =
      (spec.voi.has_value() || spec.mode.has_value()) &&
      data_shape.size() == 4u;

  std::vector<double> y_flat;
  std::vector<double> tgt_flat;
  std::vector<double> w_flat;
  const double *w_ptr = nullptr;
  size_t C_eff = 1u;
  size_t V_raw = 1u, S_raw = 1u, M_raw = 1u;
  size_t v_sel = 0u, m_sel = 0u;
  size_t V_s = 1u, M_s = 1u;

  if (slice_4d) {
    V_raw = data_shape[1];
    S_raw = data_shape[2];
    M_raw = data_shape[3];
    if (V_raw == 0u || S_raw == 0u || M_raw == 0u) {
      throw std::invalid_argument("TrajectoryTarget: zero-sized 4D axis");
    }
    if (spec.voi.has_value()) {
      if (*spec.voi < 0 || *spec.voi >= static_cast<int64_t>(V_raw)) {
        throw std::invalid_argument("TrajectoryTarget.voi out of range");
      }
      v_sel = static_cast<size_t>(*spec.voi);
      V_s = 1u;
    } else {
      V_s = V_raw;
    }
    if (spec.mode.has_value()) {
      if (*spec.mode < 0 || *spec.mode >= static_cast<int64_t>(M_raw)) {
        throw std::invalid_argument("TrajectoryTarget.mode out of range");
      }
      m_sel = static_cast<size_t>(*spec.mode);
      M_s = 1u;
    } else {
      M_s = M_raw;
    }

    std::vector<size_t> slice_shape{T_raw};
    if (!spec.voi.has_value()) slice_shape.push_back(V_raw);
    slice_shape.push_back(S_raw);
    if (!spec.mode.has_value()) slice_shape.push_back(M_raw);

    C_eff = tvb::detail::checked_mul(
        tvb::detail::checked_mul(V_s, S_raw, "TrajectoryTarget C_eff"), M_s,
        "TrajectoryTarget C_eff");
    y_flat.resize(tvb::detail::checked_mul(T_raw, C_eff, "TrajectoryTarget"));
    for (size_t t = 0u; t < T_raw; ++t) {
      for (size_t v = 0u; v < V_s; ++v) {
        const size_t vi = spec.voi.has_value() ? v_sel : v;
        for (size_t s = 0u; s < S_raw; ++s) {
          for (size_t m = 0u; m < M_s; ++m) {
            const size_t mi = spec.mode.has_value() ? m_sel : m;
            const size_t src_i = ((t * V_raw + vi) * S_raw + s) * M_raw + mi;
            const size_t dst_i = ((t * V_s + v) * S_raw + s) * M_s + m;
            y_flat[dst_i] = static_cast<double>(data[src_i]);
          }
        }
      }
    }

    tgt_flat = align_target_shape(spec.target_data, tgt_sh, slice_shape,
                                  "TrajectoryTarget");
    if (!spec.weights.empty() || !spec.weights_shape.empty()) {
      const std::vector<size_t> w_sh = resolve_explicit_shape(
          spec.weights, spec.weights_shape, "TrajectoryTarget.weights");
      check_all_finite(
          spec.weights,
          "TrajectoryTarget weights: weights contain non-finite values");
      if (w_sh.size() == 4u && (w_sh[1] == V_raw || w_sh[1] == 1u) &&
          (w_sh[3] == M_raw || w_sh[3] == 1u)) {
        const size_t w_V_out = spec.voi.has_value() ? 1u : w_sh[1];
        const size_t w_M_out = spec.mode.has_value() ? 1u : w_sh[3];
        std::vector<size_t> w_sl_sh{w_sh[0]};
        if (!spec.voi.has_value()) w_sl_sh.push_back(w_sh[1]);
        w_sl_sh.push_back(w_sh[2]);
        if (!spec.mode.has_value()) w_sl_sh.push_back(w_sh[3]);
        const size_t w_sl_sz =
            checked_shape_size(w_sl_sh, "TrajectoryTarget.weights");
        std::vector<double> w_sl(w_sl_sz);
        for (size_t wt = 0u; wt < w_sh[0]; ++wt) {
          for (size_t wv = 0u; wv < w_V_out; ++wv) {
            const size_t wvi =
                spec.voi.has_value() ? ((w_sh[1] == 1u) ? 0u : v_sel) : wv;
            for (size_t ws = 0u; ws < w_sh[2]; ++ws) {
              for (size_t wm = 0u; wm < w_M_out; ++wm) {
                const size_t wmi = spec.mode.has_value()
                                       ? ((w_sh[3] == 1u) ? 0u : m_sel)
                                       : wm;
                const size_t s_i =
                    ((wt * w_sh[1] + wvi) * w_sh[2] + ws) * w_sh[3] + wmi;
                const size_t d_i =
                    ((wt * w_V_out + wv) * w_sh[2] + ws) * w_M_out + wm;
                w_sl[d_i] = spec.weights[s_i];
              }
            }
          }
        }
        w_flat = broadcast_weights(w_sl, w_sl_sh, slice_shape,
                                   "TrajectoryTarget weights");
      } else {
        w_flat = broadcast_weights(spec.weights, w_sh, slice_shape,
                                   "TrajectoryTarget weights");
      }
      w_ptr = w_flat.data();
    }
  } else {
    const size_t n_tot = checked_shape_size(data_shape, "TrajectoryTarget");
    if (n_tot == 0u) {
      throw std::invalid_argument("TrajectoryTarget: empty data shape");
    }
    C_eff = n_tot / T_raw;
    y_flat.resize(n_tot);
    for (size_t i = 0u; i < n_tot; ++i) {
      y_flat[i] = static_cast<double>(data[i]);
    }
    tgt_flat = align_target_shape(spec.target_data, tgt_sh, data_shape,
                                  "TrajectoryTarget");
    if (!spec.weights.empty() || !spec.weights_shape.empty()) {
      const std::vector<size_t> w_sh = resolve_explicit_shape(
          spec.weights, spec.weights_shape, "TrajectoryTarget.weights");
      w_flat = broadcast_weights(spec.weights, w_sh, data_shape,
                                 "TrajectoryTarget weights");
      w_ptr = w_flat.data();
    }
  }

  if (spec.baseline_window.has_value()) {
    const int64_t b0 = spec.baseline_window->first;
    const int64_t b1 = spec.baseline_window->second;
    if (b0 < 0 || b0 >= b1 || b1 > static_cast<int64_t>(T_raw)) {
      throw std::invalid_argument(
          "TrajectoryTarget.baseline_window out of bounds for T");
    }
    const double inv_blen = 1.0 / static_cast<double>(b1 - b0);
    for (size_t c = 0u; c < C_eff; ++c) {
      double sum = 0.0;
      for (int64_t t = b0; t < b1; ++t) {
        sum += y_flat[static_cast<size_t>(t) * C_eff + c];
      }
      const double mean = sum * inv_blen;
      for (size_t t = 0u; t < T_raw; ++t) {
        y_flat[t * C_eff + c] -= mean;
      }
    }
  }

  LossVjpResult lres;
  switch (spec.loss) {
    case LossKind::Mse:
    case LossKind::Rmse:
      if (spec.loss == LossKind::Rmse && w_ptr != nullptr) {
        const size_t n_elem = T_raw * C_eff;
        for (size_t i = 0u; i < n_elem; ++i) {
          if (!std::isfinite(w_ptr[i]) || w_ptr[i] < 0.0) {
            throw std::invalid_argument(
                "TrajectoryTarget loss='rmse' requires finite non-negative weights");
          }
        }
      }
      lres = loss_mse_vjp(y_flat.data(), tgt_flat.data(), T_raw, C_eff, w_ptr);
      if (spec.loss == LossKind::Rmse) {
        const double rmse = std::sqrt(std::max(lres.loss, 0.0) + 1e-16);
        const double sc = 0.5 / rmse;
        lres.loss = rmse;
        for (double &g : lres.grad) g *= sc;
      }
      break;
    case LossKind::L1:
      lres = loss_l1_vjp(y_flat.data(), tgt_flat.data(), T_raw, C_eff, spec.eps);
      break;
    case LossKind::Huber:
      lres = loss_huber_vjp(y_flat.data(), tgt_flat.data(), T_raw, C_eff,
                            spec.delta);
      break;
    case LossKind::ZscoreMse:
      lres = loss_zscore_mse_vjp(y_flat.data(), tgt_flat.data(), T_raw, C_eff,
                                 spec.eps);
      break;
    case LossKind::Pearson:
      lres = loss_pearson_corr_vjp(y_flat.data(), tgt_flat.data(), T_raw, C_eff,
                                   spec.eps);
      break;
    case LossKind::Cosine:
      lres = loss_cosine_distance_vjp(y_flat.data(), tgt_flat.data(), T_raw,
                                      C_eff, spec.eps);
      break;
    case LossKind::EnvelopePhase:
      lres = loss_envelope_phase_vjp(y_flat.data(), tgt_flat.data(), T_raw,
                                     C_eff, spec.w_env, spec.w_phase, spec.eps);
      break;
  }

  if (cot_out != nullptr && spec.baseline_window.has_value()) {
    const int64_t b0 = spec.baseline_window->first;
    const int64_t b1 = spec.baseline_window->second;
    const double inv_blen = 1.0 / static_cast<double>(b1 - b0);
    for (size_t c = 0u; c < C_eff; ++c) {
      double g_sum = 0.0;
      for (size_t t = 0u; t < T_raw; ++t) {
        g_sum += lres.grad[t * C_eff + c];
      }
      const double g_mean = g_sum * inv_blen;
      for (int64_t t = b0; t < b1; ++t) {
        lres.grad[static_cast<size_t>(t) * C_eff + c] -= g_mean;
      }
    }
  }

  const double loss_w = spec.weight * lres.loss;
  if (cot_out != nullptr) {
    if (slice_4d) {
      for (size_t t = 0u; t < T_raw; ++t) {
        for (size_t v = 0u; v < V_s; ++v) {
          const size_t vi = spec.voi.has_value() ? v_sel : v;
          for (size_t s = 0u; s < S_raw; ++s) {
            for (size_t m = 0u; m < M_s; ++m) {
              const size_t mi = spec.mode.has_value() ? m_sel : m;
              const size_t src_i = ((t * V_s + v) * S_raw + s) * M_s + m;
              const size_t dst_i = ((t * V_raw + vi) * S_raw + s) * M_raw + mi;
              cot_out[dst_i] +=
                  static_cast<float>(spec.weight * lres.grad[src_i]);
            }
          }
        }
      }
    } else {
      for (size_t i = 0u; i < lres.grad.size(); ++i) {
        cot_out[i] += static_cast<float>(spec.weight * lres.grad[i]);
      }
    }
  }
  return loss_w;
}

}  // namespace
}  // namespace detail

FeatureVjp2dResult compute_feature_vjp_2d(const std::string &feature,
                                          const double *y, size_t T, size_t C,
                                          const double *grad_feat,
                                          size_t grad_feat_len,
                                          const FeatureOptions &opt) {
  if (y == nullptr || T == 0u || C == 0u) {
    throw std::invalid_argument(
        "compute_feature_vjp_2d: non-empty input (T >= 1, C >= 1) required");
  }
  if (opt.eps.has_value() && !(*opt.eps > 0.0 && std::isfinite(*opt.eps))) {
    throw std::invalid_argument(
        "compute_feature_vjp_2d: eps must be finite > 0");
  }
  detail::reject_if_non_differentiable_feature(feature);

  if (feature == "mean" || feature == "auc") {
    return detail::vjp_mean_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C));
  }
  if (feature == "var") {
    return detail::vjp_var_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C));
  }
  if (feature == "std" || feature == "skewness" || feature == "skew" ||
      feature == "kurtosis" || feature == "log_power" ||
      feature == "temporal_moments") {
    return detail::vjp_temporal_moment_variant_2d(
        feature, y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "rms") {
    return detail::vjp_rms_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C),
        opt);
  }
  if (feature == "average_power" || feature == "abs_energy") {
    return detail::vjp_power_energy_2d(
        feature == "average_power", y, T, C,
        detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C));
  }
  if (feature == "auc_trapz") {
    return detail::vjp_auc_trapz_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C),
        opt);
  }
  if (feature == "centroid" || feature == "temporal_centroid") {
    return detail::vjp_temporal_centroid_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C),
        opt);
  }
  if (feature == "moments") {
    return detail::vjp_moments_2d(y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "mad" || feature == "mean_abs_dev") {
    return detail::vjp_mad_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C),
        opt);
  }
  if (feature == "iqr") {
    return detail::vjp_iqr_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C));
  }
  if (feature == "median_abs_dev") {
    return detail::vjp_median_abs_dev_2d(
        y, T, C, detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C));
  }
  if (feature == "surrogates") {
    const double eps = opt.eps.value_or(1e-6);
    const double *gf =
        detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, 4u * C);
    FeatureVjpResult r = smooth_surrogates_vjp(
        y, T, C, gf, opt.surrogates_temp, opt.huber_delta, eps);
    return {std::move(r.features), {size_t{4}, C}, std::move(r.grad_input)};
  }
  if (feature == "welch_psd" || feature == "psd_raw" ||
      feature == "spectral_centroid" || feature == "soft_peak_freq") {
    return detail::vjp_welch_family_2d(feature, y, T, C, grad_feat,
                                       grad_feat_len, opt);
  }
  if (feature == "psd" || feature == "periodogram_psd") {
    return detail::periodogram_psd_vjp_2d(
        y, T, C, grad_feat, grad_feat_len, opt,
        (feature == "psd") ? "hann" : "rect", feature);
  }
  if (feature == "spectral_coherence" || feature == "coherence" ||
      feature == "band_coherence") {
    return detail::vjp_coherence_2d(feature, y, T, C, grad_feat, grad_feat_len,
                                    opt);
  }
  if (feature == "fc" || feature == "fc_tril" ||
      feature == "fc_corrcoef_tril" || feature == "fc_fisher_z") {
    return detail::vjp_fc_2d(feature, y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "fc_eigenspectrum") {
    const double eps = opt.eps.value_or(1e-6);
    const double *gf =
        detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, C);
    FeatureVjpResult r = fc_eigenspectrum_vjp(y, T, C, gf, eps);
    return {std::move(r.features), {C}, std::move(r.grad_input)};
  }
  if (feature == "fc_sc_corr") {
    return detail::vjp_fc_sc_corr_2d(y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "fc_summary") {
    return detail::vjp_fc_summary_2d(y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "fcd_summary") {
    return detail::vjp_fcd_summary_2d(y, T, C, grad_feat, grad_feat_len, opt);
  }
  if (feature == "fcd" || feature == "fcd_wasserstein") {
    return detail::vjp_fcd_wasserstein_2d(y, T, C, grad_feat, grad_feat_len,
                                          opt);
  }
  if (feature == "kuramoto" || feature == "kuramoto_sync") {
    const double eps = opt.eps.value_or(1e-6);
    const double *gf =
        detail::checked_grad_ptr(feature, grad_feat, grad_feat_len, 2u);
    FeatureVjpResult r =
        kuramoto_sync_vjp(y, T, C, gf ? gf[0] : 0.0, gf ? gf[1] : 0.0, eps);
    return {std::move(r.features), {2u}, std::move(r.grad_input)};
  }
  throw std::invalid_argument("Unsupported FeatureTarget feature '" + feature +
                              "'");
}

FeatureVjp2dResult compute_feature_vjp_2d(const std::string &feature,
                                          const double *y, size_t T, size_t C,
                                          const double *grad_feat,
                                          const FeatureOptions &opt) {
  return compute_feature_vjp_2d(feature, y, T, C, grad_feat, size_t{0}, opt);
}

FeatureExtractResult extract_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const float *data, const std::vector<size_t> &data_shape) {
  return detail::extract_feature_target_impl(spec, times, n_times, data,
                                             data_shape);
}

FeatureExtractResult extract_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const double *data, const std::vector<size_t> &data_shape) {
  return detail::extract_feature_target_impl(spec, times, n_times, data,
                                             data_shape);
}

double eval_feature_target(const FeatureTargetSpec &spec, const double *times,
                           size_t n_times, const float *data,
                           const std::vector<size_t> &data_shape,
                           float *cot_out) {
  return detail::eval_feature_target_impl(spec, times, n_times, data,
                                          data_shape, cot_out);
}

double eval_feature_target(const FeatureTargetSpec &spec, const double *times,
                           size_t n_times, const double *data,
                           const std::vector<size_t> &data_shape,
                           float *cot_out) {
  return detail::eval_feature_target_impl(spec, times, n_times, data,
                                          data_shape, cot_out);
}

double eval_trajectory_target(const TrajectoryTargetSpec &spec,
                              const float *data,
                              const std::vector<size_t> &data_shape,
                              float *cot_out) {
  return detail::eval_trajectory_target_impl(spec, data, data_shape, cot_out);
}

double eval_trajectory_target(const TrajectoryTargetSpec &spec,
                              const double *data,
                              const std::vector<size_t> &data_shape,
                              float *cot_out) {
  return detail::eval_trajectory_target_impl(spec, data, data_shape, cot_out);
}

}  // namespace tvb::fit::feat
