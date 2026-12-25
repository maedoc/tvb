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

/// @file tvb_features.cpp
/// @brief Implementation of TVB C++ time-series, spectral (Welch/STFT/coherence),
///        connectivity (FC/FCD/Kuramoto), and batched pipeline feature extraction.

#include "tvb/core/tvb_linalg.hpp"
#include "tvb/sim/tvb_features.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvb {

namespace detail {

FeatureLayout resolve_feature_layout(
    const std::string &name, int order, int n_sp_eff, size_t n_pairs_eff,
    size_t ns_eff, size_t ng, int max_welch_nfreq, int max_welch_nsel,
    int stft_n_f_tok, int max_stft_tokens, int d_tok) {
  const std::string canon =
      tvb::ir::FeatureRegistry::instance().canonicalize(name);
  if (find_online_feature_spec(canon) == nullptr) {
    throw std::invalid_argument(
        "resolve_feature_layout: unknown or non-pipeline feature '" + name +
        "'");
  }
  if (n_sp_eff < 0 || max_welch_nfreq < 0 || max_welch_nsel < 0 ||
      stft_n_f_tok < 0 || max_stft_tokens < 0 || d_tok < 0) {
    throw std::invalid_argument(
        "resolve_feature_layout: integer dimensions must be >= 0");
  }
  if (order < 0 || order >= std::numeric_limits<int>::max() ||
      (canon == "moments" && order > 4) ||
      (canon == "spectrum_moments" && order > 64)) {
    throw std::invalid_argument(
        "resolve_feature_layout: order out of valid range");
  }
  FeatureLayout fl;
  fl.is_multi_component = is_multi_component_feature(canon);
  fl.is_psd_raw = (canon == "psd_raw");
  fl.is_stft_tokens = (canon == "stft_tokens");
  if (canon == "moments") {
    fl.n_components = order + 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(fl.n_components), ns_eff,
                             "resolve_feature_layout: moments per_win");
  } else if (canon == "temporal_moments") {
    fl.n_components = 5;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(size_t{5u}, ns_eff,
                             "resolve_feature_layout: temporal_moments per_win");
  } else if (canon == "spectrum_stats") {
    fl.n_components = 3;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(size_t{3u}, ns_eff,
                             "resolve_feature_layout: spectrum_stats per_win");
  } else if (canon == "spectrum_moments") {
    fl.n_components = order + 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(fl.n_components), ns_eff,
                             "resolve_feature_layout: spectrum_moments per_win");
  } else if (canon == "psd_raw") {
    fl.n_components = 1;
    fl.n_freq = max_welch_nfreq;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(ns_eff, static_cast<size_t>(max_welch_nfreq),
                             "resolve_feature_layout: psd_raw per_win");
  } else if (canon == "welch_psd") {
    fl.n_components = max_welch_nsel;
    fl.n_freq = max_welch_nsel;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(max_welch_nsel), ns_eff,
                             "resolve_feature_layout: welch_psd per_win");
  } else if (canon == "spectral_coherence") {
    if (n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "resolve_feature_layout: n_pairs_eff exceeds INT_MAX");
    }
    fl.n_components = max_welch_nsel;
    fl.n_freq = max_welch_nsel;
    fl.n_space_out = static_cast<int>(n_pairs_eff);
    fl.is_pair_feature = true;
    fl.per_win = checked_mul(
        static_cast<size_t>(max_welch_nsel),
        checked_mul(ng, n_pairs_eff,
                    "resolve_feature_layout: spectral_coherence ng*pairs"),
        "resolve_feature_layout: spectral_coherence per_win");
  } else if (canon == "fc_tril" || canon == "fc_fisher_z" ||
             canon == "band_coherence") {
    if (n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "resolve_feature_layout: n_pairs_eff exceeds INT_MAX");
    }
    fl.n_components = 1;
    fl.n_space_out = static_cast<int>(n_pairs_eff);
    fl.is_pair_feature = true;
    fl.per_win = checked_mul(ng, n_pairs_eff,
                             "resolve_feature_layout: pair feat per_win");
  } else if (canon == "fc_eigenspectrum") {
    fl.n_components = 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = ns_eff;
  } else if (canon == "fc_summary" || canon == "fcd_summary") {
    fl.n_components = 5;
    fl.n_space_out = 1;
    fl.per_win = checked_mul(size_t{5u}, ng,
                             "resolve_feature_layout: fc/fcd_summary per_win");
  } else if (canon == "kuramoto_sync") {
    fl.n_components = 2;
    fl.n_space_out = 1;
    fl.per_win = checked_mul(size_t{2u}, ng,
                             "resolve_feature_layout: kuramoto_sync per_win");
  } else if (canon == "fc_sc_corr") {
    fl.n_components = 1;
    fl.n_space_out = 1;
    fl.per_win = ng;
  } else if (canon == "stft_tokens") {
    fl.n_components = 1;
    fl.n_freq = stft_n_f_tok;
    fl.n_space_out = n_sp_eff;
    fl.n_tokens = max_stft_tokens;
    fl.d_tok = d_tok;
    fl.per_win = checked_mul(static_cast<size_t>(max_stft_tokens),
                             static_cast<size_t>(d_tok),
                             "resolve_feature_layout: stft_tokens per_win");
  } else {
    fl.n_components = 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = ns_eff;
  }
  return fl;
}

}  // namespace detail

/// @brief Compute effective spatial channel count after applying @ref FeatureParams::spatial_reduction.
int effective_spatial_count(const FeatureParams &params, int n_space) {
  if (n_space < 0) return 0;
  switch (params.spatial_reduction) {
    case SpatialReduction::None:
      return n_space;
    case SpatialReduction::Mean:
      return (n_space > 0) ? 1 : 0;
    case SpatialReduction::MeanStd:
      return (n_space > 0) ? 2 : 0;
    case SpatialReduction::RoiSubset:
      return static_cast<int>(params.roi_indices.size());
  }
  return n_space;
}

/// @brief Validate feature extraction parameters and optional ROI index bounds.
void validate_feature_params(const FeatureParams &params, int n_space) {
  if (!std::isfinite(params.burn_in_ms) || params.burn_in_ms < 0.0) {
    throw std::invalid_argument(
        "FeatureParams: burn_in_ms must be finite and >= 0");
  }
  for (size_t wi = 0; wi < params.windows_ms.size(); ++wi) {
    const double w0 = params.windows_ms[wi].first;
    const double w1 = params.windows_ms[wi].second;
    if (!std::isfinite(w0) || w0 < 0.0 || std::isnan(w1) || !(w0 < w1)) {
      throw std::invalid_argument(
          "FeatureParams: each window [start, end) must satisfy 0 <= start < end");
    }
  }
  if (!std::isfinite(params.peak_threshold)) {
    throw std::invalid_argument("FeatureParams: peak_threshold must be finite");
  }
  if (!std::isfinite(params.peak_min_distance_ms) ||
      params.peak_min_distance_ms < 0.0) {
    throw std::invalid_argument(
        "FeatureParams: peak_min_distance_ms must be finite and >= 0");
  }
  for (double sc_v : params.sc_tril) {
    if (!std::isfinite(sc_v)) {
      throw std::invalid_argument("FeatureParams: sc_tril values must be finite");
    }
  }
  if (params.fcd_win_samples < 2) {
    throw std::invalid_argument("FeatureParams: fcd_win_samples must be >= 2");
  }
  if (params.fcd_step_samples < 1) {
    throw std::invalid_argument("FeatureParams: fcd_step_samples must be >= 1");
  }
  if (params.stft_win_samples < 2) {
    throw std::invalid_argument("FeatureParams: stft_win_samples must be >= 2");
  }
  if (params.stft_hop_samples < 1) {
    throw std::invalid_argument("FeatureParams: stft_hop_samples must be >= 1");
  }
  if (!std::isfinite(params.stft_f_max_hz) || params.stft_f_max_hz <= 0.0) {
    throw std::invalid_argument(
        "FeatureParams: stft_f_max_hz must be finite and > 0");
  }
  if (!std::isfinite(params.fc_shrinkage) || params.fc_shrinkage < 0.0 ||
      params.fc_shrinkage >= 1.0) {
    throw std::invalid_argument(
        "FeatureParams: fc_shrinkage must be finite and in [0, 1)");
  }
  if (params.welch_nperseg < 1) {
    throw std::invalid_argument("FeatureParams: welch_nperseg must be >= 1");
  }
  if (params.welch_noverlap < -1 ||
      params.welch_noverlap >= params.welch_nperseg) {
    throw std::invalid_argument(
        "FeatureParams: welch_noverlap must be -1 or in [0, welch_nperseg)");
  }
  if (!std::isfinite(params.soft_peak_temp) || params.soft_peak_temp <= 0.0) {
    throw std::invalid_argument(
        "FeatureParams: soft_peak_temp must be finite and > 0");
  }
  if (params.has_band) {
    if (!std::isfinite(params.lo) || !std::isfinite(params.hi)) {
      throw std::invalid_argument(
          "FeatureParams: band lo/hi must be finite when has_band is true");
    }
    if (params.lo > params.hi) {
      throw std::invalid_argument(
          "FeatureParams: band lo must be <= hi when has_band is true");
    }
  }
  const int sr_raw = static_cast<int>(params.spatial_reduction);
  if (sr_raw < 0 || sr_raw > 3) {
    throw std::invalid_argument("FeatureParams: invalid SpatialReduction");
  }
  if (params.spatial_reduction == SpatialReduction::RoiSubset) {
    if (params.roi_indices.empty()) {
      throw std::invalid_argument(
          "FeatureParams: roi_indices must be non-empty for RoiSubset");
    }
    if (n_space >= 0) {
      for (int32_t idx : params.roi_indices) {
        if (idx < 0 || idx >= n_space) {
          throw std::out_of_range(
              "FeatureParams: roi_indices entry out of [0, n_space) range");
        }
      }
    }
  }
}

namespace detail {

void jacobi_diagonalize_symmetric(double *A, int N, int max_sweeps) {
  if (N <= 1) return;
  const size_t n_sz = static_cast<size_t>(N);
  double diag_scale = 0.0;
  for (size_t i = 0; i < n_sz; ++i) {
    diag_scale = std::max(diag_scale, std::fabs(A[i * n_sz + i]));
  }
  const double tol = 1e-12 * std::max(1.0, diag_scale);
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (size_t p = 0; p + 1u < n_sz; ++p) {
      for (size_t q = p + 1u; q < n_sz; ++q) {
        const double apq = A[p * n_sz + q];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq <= tol) continue;
        const double app = A[p * n_sz + p];
        const double aqq = A[q * n_sz + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double s_tau = s / (1.0 + c);
        A[p * n_sz + p] = app - t * apq;
        A[q * n_sz + q] = aqq + t * apq;
        A[p * n_sz + q] = 0.0;
        A[q * n_sz + p] = 0.0;
        for (size_t r = 0; r < n_sz; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * n_sz + p];
          const double arq = A[r * n_sz + q];
          const double nrp = arp - s * (arq + s_tau * arp);
          const double nrq = arq + s * (arp - s_tau * arq);
          A[r * n_sz + p] = nrp;
          A[p * n_sz + r] = nrp;
          A[r * n_sz + q] = nrq;
          A[q * n_sz + r] = nrq;
        }
      }
    }
    if (max_off <= tol) break;
  }
}

double max_symmetric_eigenvalue_jacobi(double *A, int N) {
  if (N <= 0) return quiet_nan();
  if (N == 1) return A[0];
  jacobi_diagonalize_symmetric(A, N, 64);
  const size_t n_sz = static_cast<size_t>(N);
  double lam_max = A[0];
  for (size_t i = 1; i < n_sz; ++i) {
    if (A[i * n_sz + i] > lam_max) lam_max = A[i * n_sz + i];
  }
  return lam_max;
}

double max_symmetric_eigenvalue(const double *A_in, int N) {
  if (N <= 0) return quiet_nan();
  if (N == 1) return A_in[0];
  const size_t n_sz = static_cast<size_t>(N);
  if (N <= 96) {
    std::vector<double> A(A_in, A_in + n_sz * n_sz);
    return max_symmetric_eigenvalue_jacobi(A.data(), N);
  }
  const int m = std::min(N, 64);
  std::vector<double> Q(static_cast<size_t>(m) * n_sz, 0.0);
  std::vector<double> w(n_sz, 0.0);
  std::vector<double> alpha(static_cast<size_t>(m), 0.0);
  std::vector<double> beta(static_cast<size_t>(m), 0.0);

  double norm0 = 0.0;
  for (int i = 0; i < N; ++i) {
    const double v = 1.0 + 0.1 * std::cos(1.7320508075688772 * i);
    Q[static_cast<size_t>(i)] = v;
    norm0 += v * v;
  }
  norm0 = std::sqrt(norm0);
  for (int i = 0; i < N; ++i) Q[static_cast<size_t>(i)] /= norm0;

  int m_eff = m;
  for (int k = 0; k < m; ++k) {
    const double *qk = Q.data() + static_cast<size_t>(k) * n_sz;
    for (int i = 0; i < N; ++i) {
      const double *row = A_in + static_cast<size_t>(i) * n_sz;
      double acc = 0.0;
      for (int j = 0; j < N; ++j) acc += row[j] * qk[j];
      w[static_cast<size_t>(i)] = acc;
    }
    double a = 0.0;
    for (int i = 0; i < N; ++i) a += qk[i] * w[static_cast<size_t>(i)];
    alpha[static_cast<size_t>(k)] = a;

    for (int j = 0; j <= k; ++j) {
      const double *qj = Q.data() + static_cast<size_t>(j) * n_sz;
      double dot = 0.0;
      for (int i = 0; i < N; ++i) dot += qj[i] * w[static_cast<size_t>(i)];
      for (int i = 0; i < N; ++i) w[static_cast<size_t>(i)] -= dot * qj[i];
    }
    double b = 0.0;
    for (int i = 0; i < N; ++i) {
      b += w[static_cast<size_t>(i)] * w[static_cast<size_t>(i)];
    }
    b = std::sqrt(b);
    if (k + 1 == m || !(b > 1e-13)) {
      m_eff = k + 1;
      break;
    }
    beta[static_cast<size_t>(k)] = b;
    double *qnext = Q.data() + static_cast<size_t>(k + 1) * n_sz;
    const double inv_b = 1.0 / b;
    for (int i = 0; i < N; ++i) qnext[i] = w[static_cast<size_t>(i)] * inv_b;
  }

  std::vector<double> T(static_cast<size_t>(m_eff) * static_cast<size_t>(m_eff),
                        0.0);
  for (int k = 0; k < m_eff; ++k) {
    T[static_cast<size_t>(k) * static_cast<size_t>(m_eff) +
      static_cast<size_t>(k)] = alpha[static_cast<size_t>(k)];
    if (k + 1 < m_eff) {
      const double bk = beta[static_cast<size_t>(k)];
      T[static_cast<size_t>(k) * static_cast<size_t>(m_eff) +
        static_cast<size_t>(k + 1)] = bk;
      T[static_cast<size_t>(k + 1) * static_cast<size_t>(m_eff) +
        static_cast<size_t>(k)] = bk;
    }
  }
  return max_symmetric_eigenvalue_jacobi(T.data(), m_eff);
}

void compute_fc_tril_from_cov(int N, uint64_t n, const double *M2,
                              const double *C_tril, uint8_t nf,
                              double *out_tril) {
  if (N < 2) return;
  const size_t n_pairs = pair_count_tril(N);
  const double nan_v = quiet_nan();
  if (n < 2u || nf != 0u) {
    std::fill(out_tril, out_tril + n_pairs, nan_v);
    return;
  }
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    const double m2_i = M2[i];
    const double sd_i =
        (m2_i > 0.0 && std::isfinite(m2_i)) ? std::sqrt(m2_i) : 0.0;
    for (int j = 0; j < i; ++j, ++p) {
      const double m2_j = M2[j];
      const double sd_j =
          (m2_j > 0.0 && std::isfinite(m2_j)) ? std::sqrt(m2_j) : 0.0;
      const double denom = sd_i * sd_j;
      if (!(sd_i > 0.0 && sd_j > 0.0 && std::isfinite(denom))) {
        out_tril[p] = nan_v;
      } else {
        double r = C_tril[p] / denom;
        if (!std::isfinite(r)) {
          out_tril[p] = nan_v;
        } else {
          if (r > 1.0) r = 1.0;
          if (r < -1.0) r = -1.0;
          out_tril[p] = r;
        }
      }
    }
  }
}

void fc_tril_to_fisher_z(const double *fc_tril, size_t n_pairs, double *out_z,
                         double shrinkage) {
  const double nan_v = quiet_nan();
  constexpr double kClip = 0.999999;
  const double scale = 1.0 - shrinkage;
  for (size_t p = 0; p < n_pairs; ++p) {
    const double r = fc_tril[p];
    if (!std::isfinite(r)) {
      out_z[p] = nan_v;
    } else {
      const double raw = scale * r;
      const double rc = (raw > kClip) ? kClip : ((raw < -kClip) ? -kClip : raw);
      out_z[p] = std::atanh(rc);
    }
  }
}

void fc_tril_to_eigenspectrum(int N, const double *fc_tril, double *out_evals) {
  const double nan_v = quiet_nan();
  if (N <= 0) return;
  for (int i = 0; i < N; ++i) out_evals[i] = nan_v;
  if (N < 2) return;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p])) return;
  }
  std::vector<double> R(static_cast<size_t>(N) * static_cast<size_t>(N), 1.0);
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    for (int j = 0; j < i; ++j, ++p) {
      const double rij = fc_tril[p];
      R[static_cast<size_t>(i) * static_cast<size_t>(N) +
        static_cast<size_t>(j)] = rij;
      R[static_cast<size_t>(j) * static_cast<size_t>(N) +
        static_cast<size_t>(i)] = rij;
    }
  }
  jacobi_diagonalize_symmetric(R.data(), N, 100);
  for (int i = 0; i < N; ++i) {
    out_evals[i] = R[static_cast<size_t>(i) * static_cast<size_t>(N) +
                     static_cast<size_t>(i)];
  }
  std::sort(out_evals, out_evals + N);
}

void fc_tril_to_summary(int N, const double *fc_tril, double *out_summary_5) {
  const double nan_v = quiet_nan();
  for (int c = 0; c < 5; ++c) out_summary_5[c] = nan_v;
  if (N < 2) return;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p])) return;
  }
  double mean = 0.0;
  for (size_t p = 0; p < M; ++p) mean += fc_tril[p];
  mean /= static_cast<double>(M);

  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (size_t p = 0; p < M; ++p) {
    const double d = fc_tril[p] - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  const double inv_m = 1.0 / static_cast<double>(M);
  m2 *= inv_m;
  m3 *= inv_m;
  m4 *= inv_m;

  const double floor_m2 = std::max(1e-30, 1e-26 * mean * mean);
  double std_v = 0.0;
  double skew = 0.0;
  double kurt = 0.0;
  if (m2 > floor_m2) {
    std_v = std::sqrt(m2);
    if (M >= 2u) {
      skew = m3 / (m2 * std_v);
      kurt = m4 / (m2 * m2) - 3.0;
    }
  }

  std::vector<double> R(static_cast<size_t>(N) * static_cast<size_t>(N), 1.0);
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    for (int j = 0; j < i; ++j, ++p) {
      const double rij = fc_tril[p];
      R[static_cast<size_t>(i) * static_cast<size_t>(N) +
        static_cast<size_t>(j)] = rij;
      R[static_cast<size_t>(j) * static_cast<size_t>(N) +
        static_cast<size_t>(i)] = rij;
    }
  }
  const double lam_max = max_symmetric_eigenvalue(R.data(), N);

  out_summary_5[0] = mean;
  out_summary_5[1] = std_v;
  out_summary_5[2] = skew;
  out_summary_5[3] = kurt;
  out_summary_5[4] = lam_max / static_cast<double>(N);
}

double fc_tril_sc_corr(int N, const double *fc_tril,
                       const std::vector<double> &sc_tril) {
  const double nan_v = quiet_nan();
  if (N < 2) return nan_v;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  if (M < 2u || sc_tril.empty() || sc_tril.size() != M) return nan_v;

  double mu_f = 0.0, mu_s = 0.0;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p]) || !std::isfinite(sc_tril[p])) return nan_v;
    mu_f += fc_tril[p];
    mu_s += sc_tril[p];
  }
  const double inv_m = 1.0 / static_cast<double>(M);
  mu_f *= inv_m;
  mu_s *= inv_m;

  double num = 0.0, ss_f = 0.0, ss_s = 0.0;
  for (size_t p = 0; p < M; ++p) {
    const double df = fc_tril[p] - mu_f;
    const double ds = sc_tril[p] - mu_s;
    num += df * ds;
    ss_f += df * df;
    ss_s += ds * ds;
  }
  const double floor_f = static_cast<double>(M) * (1e-26 * mu_f * mu_f);
  const double floor_s = static_cast<double>(M) * (1e-26 * mu_s * mu_s);
  if (!(ss_f > floor_f && ss_s > floor_s && std::isfinite(ss_f) &&
        std::isfinite(ss_s))) {
    return nan_v;
  }
  const double denom = std::sqrt(ss_f) * std::sqrt(ss_s);
  if (!(denom > 0.0 && std::isfinite(denom))) return nan_v;
  double r = num / denom;
  if (!std::isfinite(r)) return nan_v;
  if (r > 1.0) r = 1.0;
  if (r < -1.0) r = -1.0;
  return r;
}

namespace {

void compute_row_mad(const double *work, int n_time, double nan_v,
                     double &mad_out) {
  double sum = 0.0;
  for (int t = 0; t < n_time; ++t) sum += work[t];
  double mu = sum / static_cast<double>(n_time);
  if (!std::isfinite(mu)) {
    const double inv_n = 1.0 / static_cast<double>(n_time);
    mu = 0.0;
    for (int t = 0; t < n_time; ++t) mu += work[t] * inv_n;
  }
  if (!std::isfinite(mu)) return;
  double abs_sum = 0.0;
  for (int t = 0; t < n_time; ++t) abs_sum += std::fabs(work[t] - mu);
  double mad_val = abs_sum / static_cast<double>(n_time);
  if (!std::isfinite(mad_val)) {
    const double inv_n = 1.0 / static_cast<double>(n_time);
    mad_val = 0.0;
    for (int t = 0; t < n_time; ++t) {
      const double d = std::fabs(work[t] - mu);
      if (!std::isfinite(d)) {
        mad_val = nan_v;
        break;
      }
      mad_val += d * inv_n;
    }
  }
  mad_out = std::isfinite(mad_val) ? mad_val : nan_v;
}

void compute_row_entropy(const double *work, int n_time, int bins, double nan_v,
                         std::vector<int> &hist, double &entropy_out) {
  double lo = work[0];
  double hi = work[0];
  for (int t = 1; t < n_time; ++t) {
    if (work[t] < lo) lo = work[t];
    if (work[t] > hi) hi = work[t];
  }
  double rng = hi - lo;
  double scale = 1.0;
  double lo_eff = lo;
  if (!std::isfinite(rng)) {
    scale = 0.5;
    lo_eff = 0.5 * lo;
    rng = 0.5 * hi - lo_eff;
  }
  if (!std::isfinite(rng) || rng < 0.0) return;
  if (rng == 0.0) rng = 1.0;
  std::fill(hist.begin(), hist.end(), 0);
  const double d_bins = static_cast<double>(bins);
  for (int t = 0; t < n_time; ++t) {
    const double pos = (scale * work[t] - lo_eff) / rng * d_bins;
    if (!std::isfinite(pos)) return;
    int b = 0;
    if (pos <= 0.0) {
      b = 0;
    } else if (pos >= d_bins) {
      b = bins - 1;
    } else {
      b = static_cast<int>(pos);
      if (b < 0) b = 0;
      if (b >= bins) b = bins - 1;
    }
    hist[static_cast<size_t>(b)] += 1;
  }
  double H = 0.0;
  const double d_n = static_cast<double>(n_time);
  for (int b = 0; b < bins; ++b) {
    const int c = hist[static_cast<size_t>(b)];
    if (c > 0) {
      const double p = static_cast<double>(c) / d_n;
      H -= p * std::log(p);
    }
  }
  if (std::isfinite(H)) {
    entropy_out = (H > 0.0) ? H : 0.0;
  } else {
    entropy_out = nan_v;
  }
}

void compute_row_sorted_stats(std::vector<double> &work,
                              std::vector<double> &dev, int n_time,
                              uint32_t mask, double nan_v,
                              OrderStatsResult &res, size_t s) {
  std::sort(work.begin(), work.end());
  const double med = sorted_median(work.data(), n_time);
  if (mask & ORDER_MEDIAN) {
    res.median[s] = std::isfinite(med) ? med : nan_v;
  }
  if (mask & ORDER_IQR) {
    const double q75 = sorted_percentile_linear(work.data(), n_time, 75.0);
    const double q25 = sorted_percentile_linear(work.data(), n_time, 25.0);
    const double iqr_v = q75 - q25;
    res.iqr[s] = std::isfinite(iqr_v) ? iqr_v : nan_v;
  }
  if ((mask & ORDER_MEDIAN_ABS_DEV) && std::isfinite(med)) {
    for (int t = 0; t < n_time; ++t) {
      const double d = std::fabs(work[static_cast<size_t>(t)] - med);
      if (!std::isfinite(d)) return;
      dev[static_cast<size_t>(t)] = d;
    }
    std::sort(dev.begin(), dev.end());
    const double md = sorted_median(dev.data(), n_time);
    res.median_abs_dev[s] = std::isfinite(md) ? md : nan_v;
  }
}

}  // namespace

void compute_order_stats_row(std::vector<double> &work,
                             std::vector<double> &dev, std::vector<int> &hist,
                             int n_time, int bins, uint32_t mask,
                             OrderStatsResult &res, size_t s) {
  const double nan_v = quiet_nan();
  if (mask & ORDER_MAD) {
    compute_row_mad(work.data(), n_time, nan_v, res.mad[s]);
  }
  if (mask & ORDER_ENTROPY) {
    compute_row_entropy(work.data(), n_time, bins, nan_v, hist, res.entropy[s]);
  }
  if ((mask & (ORDER_MEDIAN | ORDER_MEDIAN_ABS_DEV | ORDER_IQR)) != 0u) {
    compute_row_sorted_stats(work, dev, n_time, mask, nan_v, res, s);
  }
}

/// @brief Initialize a power-of-two Cooley-Tukey radix-2 FFT plan.
void Radix2FftPlan::init(int n_pow2) {
  if (n_pow2 <= 0 || (n_pow2 & (n_pow2 - 1)) != 0) {
    throw std::invalid_argument("Radix2FftPlan: N must be a power of 2");
  }
  if (n_pow2 > (1 << 29)) {
    throw std::invalid_argument(
        "Radix2FftPlan: N exceeds maximum supported length (2^29)");
  }
  N = n_pow2;
  const size_t n_sz = static_cast<size_t>(N);
  bitrev.resize(n_sz);
  int log_n = 0;
  while ((size_t{1} << log_n) < n_sz) ++log_n;
  bitrev[0] = 0;
  for (size_t i = 1; i < n_sz; ++i) {
    bitrev[i] = (bitrev[i >> 1] >> 1) | ((static_cast<int>(i) & 1) << (log_n - 1));
  }
  const size_t half_n = n_sz / 2u;
  tw_re.resize(half_n);
  tw_im.resize(half_n);
  for (size_t k = 0; k < half_n; ++k) {
    const double ang =
        -2.0 * TVB_M_PI * static_cast<double>(k) / static_cast<double>(N);
    tw_re[k] = std::cos(ang);
    tw_im[k] = std::sin(ang);
  }
}

/// @brief Execute an in-place forward or inverse radix-2 complex FFT.
void Radix2FftPlan::transform(double *re, double *im, bool inverse) const {
  if (N <= 1) return;
  const size_t n_sz = static_cast<size_t>(N);
  for (size_t i = 0; i < n_sz; ++i) {
    const size_t j = static_cast<size_t>(bitrev[i]);
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  const double sign = inverse ? -1.0 : 1.0;
  for (size_t len = 2u; len <= n_sz; len <<= 1u) {
    const size_t half = len >> 1u;
    const size_t step = n_sz / len;
    for (size_t i = 0; i < n_sz; i += len) {
      for (size_t j = 0; j < half; ++j) {
        const size_t tw_idx = j * step;
        const double wr = tw_re[tw_idx];
        const double wi = sign * tw_im[tw_idx];
        const size_t i0 = i + j;
        const size_t i1 = i0 + half;
        const double ur = re[i0];
        const double ui = im[i0];
        const double vr = re[i1] * wr - im[i1] * wi;
        const double vi = re[i1] * wi + im[i1] * wr;
        re[i0] = ur + vr;
        im[i0] = ui + vi;
        re[i1] = ur - vr;
        im[i1] = ui - vi;
      }
    }
  }
  if (inverse) {
    const double inv_n = 1.0 / static_cast<double>(N);
    for (size_t i = 0; i < n_sz; ++i) {
      re[i] *= inv_n;
      im[i] *= inv_n;
    }
  }
}

/// @brief Initialize an arbitrary-length real/complex DFT plan (using Bluestein when non-power-of-two).
void ArbitraryRealDftPlan::init(int len) {
  if (len <= 0) {
    throw std::invalid_argument("ArbitraryRealDftPlan: len must be > 0");
  }
  if (len > (1 << 28)) {
    throw std::invalid_argument(
        "ArbitraryRealDftPlan: len exceeds maximum supported length (2^28)");
  }
  M = len;
  const size_t m_sz = static_cast<size_t>(M);
  is_pow2 = (M & (M - 1)) == 0;
  if (is_pow2) {
    L = M;
    fft.init(L);
    buf_re.resize(m_sz);
    buf_im.resize(m_sz);
    return;
  }
  size_t l_sz = 1u;
  const size_t target = 2u * m_sz - 1u;
  while (l_sz < target) l_sz <<= 1u;
  L = static_cast<int>(l_sz);
  fft.init(L);
  chirp_re.resize(m_sz);
  chirp_im.resize(m_sz);
  const uint64_t two_m = 2ull * static_cast<uint64_t>(M);
  for (size_t k = 0; k < m_sz; ++k) {
    const uint64_t kk =
        (static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % two_m;
    const double ang =
        TVB_M_PI * static_cast<double>(kk) / static_cast<double>(M);
    chirp_re[k] = std::cos(ang);
    chirp_im[k] = -std::sin(ang);
  }
  B_re.assign(l_sz, 0.0);
  B_im.assign(l_sz, 0.0);
  B_re[0] = 1.0;
  for (size_t k = 1; k < m_sz; ++k) {
    const double br = chirp_re[k];
    const double bi = -chirp_im[k];
    B_re[k] = br;
    B_im[k] = bi;
    B_re[l_sz - k] = br;
    B_im[l_sz - k] = bi;
  }
  fft.transform(B_re.data(), B_im.data(), false);
  buf_re.resize(l_sz);
  buf_im.resize(l_sz);
}

/// @brief Compute a real-input one-sided DFT into `(out_re, out_im)`.
void ArbitraryRealDftPlan::rfft(const double *in, double *out_re,
                                double *out_im) {
  const int n_freq = M / 2 + 1;
  if (is_pow2) {
    for (int i = 0; i < M; ++i) {
      buf_re[static_cast<size_t>(i)] = in[i];
      buf_im[static_cast<size_t>(i)] = 0.0;
    }
    fft.transform(buf_re.data(), buf_im.data(), false);
    for (int k = 0; k < n_freq; ++k) {
      out_re[k] = buf_re[static_cast<size_t>(k)];
      out_im[k] = buf_im[static_cast<size_t>(k)];
    }
    return;
  }
  for (int i = 0; i < M; ++i) {
    buf_re[static_cast<size_t>(i)] = in[i] * chirp_re[static_cast<size_t>(i)];
    buf_im[static_cast<size_t>(i)] = in[i] * chirp_im[static_cast<size_t>(i)];
  }
  std::fill(buf_re.begin() + M, buf_re.end(), 0.0);
  std::fill(buf_im.begin() + M, buf_im.end(), 0.0);
  fft.transform(buf_re.data(), buf_im.data(), false);
  for (int i = 0; i < L; ++i) {
    const double ar = buf_re[static_cast<size_t>(i)];
    const double ai = buf_im[static_cast<size_t>(i)];
    const double br = B_re[static_cast<size_t>(i)];
    const double bi = B_im[static_cast<size_t>(i)];
    buf_re[static_cast<size_t>(i)] = ar * br - ai * bi;
    buf_im[static_cast<size_t>(i)] = ar * bi + ai * br;
  }
  fft.transform(buf_re.data(), buf_im.data(), true);
  for (int k = 0; k < n_freq; ++k) {
    const double cr = buf_re[static_cast<size_t>(k)];
    const double ci = buf_im[static_cast<size_t>(k)];
    const double wr = chirp_re[static_cast<size_t>(k)];
    const double wi = chirp_im[static_cast<size_t>(k)];
    out_re[k] = cr * wr - ci * wi;
    out_im[k] = cr * wi + ci * wr;
  }
}

/// @brief Compute a full complex DFT from `(in_re, in_im)` into `(out_re, out_im)`.
void ArbitraryRealDftPlan::cfft(const double *in_re, const double *in_im,
                                double *out_re, double *out_im, bool inverse) {
  if (is_pow2) {
    for (int i = 0; i < M; ++i) {
      buf_re[static_cast<size_t>(i)] = in_re[i];
      buf_im[static_cast<size_t>(i)] = in_im[i];
    }
    fft.transform(buf_re.data(), buf_im.data(), inverse);
    for (int i = 0; i < M; ++i) {
      out_re[i] = buf_re[static_cast<size_t>(i)];
      out_im[i] = buf_im[static_cast<size_t>(i)];
    }
    return;
  }
  const double im_sign = inverse ? -1.0 : 1.0;
  for (int i = 0; i < M; ++i) {
    const double xr = in_re[i];
    const double xi = im_sign * in_im[i];
    const double wr = chirp_re[static_cast<size_t>(i)];
    const double wi = chirp_im[static_cast<size_t>(i)];
    buf_re[static_cast<size_t>(i)] = xr * wr - xi * wi;
    buf_im[static_cast<size_t>(i)] = xr * wi + xi * wr;
  }
  std::fill(buf_re.begin() + M, buf_re.end(), 0.0);
  std::fill(buf_im.begin() + M, buf_im.end(), 0.0);
  fft.transform(buf_re.data(), buf_im.data(), false);
  for (int i = 0; i < L; ++i) {
    const double ar = buf_re[static_cast<size_t>(i)];
    const double ai = buf_im[static_cast<size_t>(i)];
    const double br = B_re[static_cast<size_t>(i)];
    const double bi = B_im[static_cast<size_t>(i)];
    buf_re[static_cast<size_t>(i)] = ar * br - ai * bi;
    buf_im[static_cast<size_t>(i)] = ar * bi + ai * br;
  }
  fft.transform(buf_re.data(), buf_im.data(), true);
  const double inv_m = inverse ? (1.0 / static_cast<double>(M)) : 1.0;
  for (int n = 0; n < M; ++n) {
    const double cr = buf_re[static_cast<size_t>(n)];
    const double ci = buf_im[static_cast<size_t>(n)];
    const double wr = chirp_re[static_cast<size_t>(n)];
    const double wi = chirp_im[static_cast<size_t>(n)];
    out_re[n] = (cr * wr - ci * wi) * inv_m;
    out_im[n] = im_sign * (cr * wi + ci * wr) * inv_m;
  }
}

/// @brief Initialize an STFT plan for window size, hop length, sampling rate, and max frequency.
void StftPlan::init(int n_win_, int n_hop_, double fs_, double f_max_hz_) {
  if (n_win_ < 2) throw std::invalid_argument("StftPlan: n_win must be >= 2");
  if (n_hop_ < 1) throw std::invalid_argument("StftPlan: n_hop must be >= 1");
  if (!(fs_ > 0.0) || !std::isfinite(fs_)) {
    throw std::invalid_argument("StftPlan: fs must be finite and > 0");
  }
  if (!(f_max_hz_ > 0.0) || !std::isfinite(f_max_hz_)) {
    throw std::invalid_argument("StftPlan: f_max_hz must be finite and > 0");
  }
  n_win = n_win_;
  n_hop = n_hop_;
  fs = fs_;
  f_max_hz = f_max_hz_;
  n_freq_full = n_win / 2 + 1;
  const double df = fs / static_cast<double>(n_win);
  freqs.clear();
  for (int k = 0; k < n_freq_full; ++k) {
    const double fk = static_cast<double>(k) * df;
    if (fk <= f_max_hz + 1e-12) freqs.push_back(fk);
  }
  if (freqs.empty() && n_freq_full > 0) freqs.push_back(0.0);
  n_f_tok = static_cast<int>(freqs.size());

  win.resize(static_cast<size_t>(n_win));
  double sum_w2 = 0.0;
  for (int j = 0; j < n_win; ++j) {
    const double w =
        0.5 - 0.5 * std::cos(2.0 * TVB_M_PI * static_cast<double>(j) /
                             static_cast<double>(n_win));
    win[static_cast<size_t>(j)] = w;
    sum_w2 += w * w;
  }
  scale = 1.0 / (fs * sum_w2);
  seg_buf.resize(static_cast<size_t>(n_win));
  spec_re.resize(static_cast<size_t>(n_freq_full));
  spec_im.resize(static_cast<size_t>(n_freq_full));
  dft.init(n_win);
}

/// @brief Compute magnitude STFT token frames for a single 1D time series.
void StftPlan::compute_series(const double *series, int n_time, double *out_base,
                              size_t out_tok_stride) {
  const int n_tok = num_tokens(n_time);
  const int last_two_sided =
      ((n_win & 1) == 0) ? (n_freq_full - 1) : n_freq_full;
  constexpr double kPsdFloor = 1e-12;
  for (int ti = 0; ti < n_tok; ++ti) {
    const int start = ti * n_hop;
    for (int j = 0; j < n_win; ++j) {
      seg_buf[static_cast<size_t>(j)] =
          series[start + j] * win[static_cast<size_t>(j)];
    }
    dft.rfft(seg_buf.data(), spec_re.data(), spec_im.data());
    double *dst = out_base + static_cast<size_t>(ti) * out_tok_stride;
    for (int k = 0; k < n_f_tok; ++k) {
      const double re = spec_re[static_cast<size_t>(k)];
      const double im = spec_im[static_cast<size_t>(k)];
      const double mult = (k == 0 || k >= last_two_sided) ? scale : (2.0 * scale);
      const double psd = (re * re + im * im) * mult;
      dst[static_cast<size_t>(k)] =
          std::log10(psd > kPsdFloor ? psd : kPsdFloor);
    }
  }
}

/// @brief Initialize a Welch periodogram PSD plan for the given signal length and segment parameters.
void WelchPlan::init(int n_time, double fs_, int req_nperseg,
                     int req_noverlap, int req_nfft) {
  if (n_time <= 0) {
    throw std::invalid_argument("WelchPlan: n_time must be > 0");
  }
  if (!(fs_ > 0.0) || !std::isfinite(fs_)) {
    throw std::invalid_argument("WelchPlan: fs must be finite and > 0");
  }
  fs = fs_;
  const std::pair<int, int> eff_win =
      resolve_welch_window(n_time, req_nperseg, req_noverlap);
  nperseg = eff_win.first;
  noverlap = eff_win.second;
  step = nperseg - noverlap;
  if (step < 1) step = 1;
  nfft = (req_nfft > nperseg) ? req_nfft : nperseg;
  n_freq = nfft / 2 + 1;

  freqs.resize(static_cast<size_t>(n_freq));
  const double df = fs / static_cast<double>(nfft);
  for (int k = 0; k < n_freq; ++k) {
    freqs[static_cast<size_t>(k)] = static_cast<double>(k) * df;
  }

  win.resize(static_cast<size_t>(nperseg));
  if (nperseg == 1) {
    win[0] = 1.0;
  } else {
    for (int j = 0; j < nperseg; ++j) {
      win[static_cast<size_t>(j)] =
          0.5 - 0.5 * std::cos(2.0 * TVB_M_PI * static_cast<double>(j) /
                               static_cast<double>(nperseg));
    }
  }
  double sum_w2 = 0.0;
  for (int j = 0; j < nperseg; ++j) {
    sum_w2 += win[static_cast<size_t>(j)] * win[static_cast<size_t>(j)];
  }
  scale = 1.0 / (fs * sum_w2);

  seg_buf.assign(static_cast<size_t>(nfft), 0.0);
  spec_re.resize(static_cast<size_t>(n_freq));
  spec_im.resize(static_cast<size_t>(n_freq));
  dft.init(nfft);
}

/// @brief Compute Welch PSD estimate for a single 1D time series.
void WelchPlan::compute_series(const double *series, int n_time,
                               double *psd_out) {
  std::fill(psd_out, psd_out + n_freq, 0.0);
  const int eff_nfft = (nfft > 0) ? nfft : nperseg;
  int n_seg = 0;
  for (int start = 0; start + nperseg <= n_time; start += step) {
    double seg_mean = 0.0;
    if (detrend_mean) {
      for (int j = 0; j < nperseg; ++j) seg_mean += series[start + j];
      seg_mean /= static_cast<double>(nperseg);
    }
    for (int j = 0; j < nperseg; ++j) {
      seg_buf[static_cast<size_t>(j)] =
          (series[start + j] - seg_mean) * win[static_cast<size_t>(j)];
    }
    if (eff_nfft > nperseg) {
      std::fill(seg_buf.begin() + nperseg, seg_buf.end(), 0.0);
    }
    dft.rfft(seg_buf.data(), spec_re.data(), spec_im.data());

    psd_out[0] +=
        (spec_re[0] * spec_re[0] + spec_im[0] * spec_im[0]) * scale;
    const int last_two_sided =
        ((eff_nfft & 1) == 0) ? (n_freq - 1) : n_freq;
    for (int k = 1; k < last_two_sided; ++k) {
      const double re = spec_re[static_cast<size_t>(k)];
      const double im = spec_im[static_cast<size_t>(k)];
      psd_out[k] += (re * re + im * im) * (2.0 * scale);
    }
    if ((eff_nfft & 1) == 0 && n_freq > 1) {
      const int last = n_freq - 1;
      const double re = spec_re[static_cast<size_t>(last)];
      const double im = spec_im[static_cast<size_t>(last)];
      psd_out[last] += (re * re + im * im) * scale;
    }
    ++n_seg;
  }
  if (n_seg > 1) {
    const double inv_seg = 1.0 / static_cast<double>(n_seg);
    for (int k = 0; k < n_freq; ++k) {
      psd_out[k] *= inv_seg;
    }
  }
}

/// @brief Return frequency bin indices within the requested band `[lo, hi]`.
std::vector<int> WelchPlan::selected_freq_indices(bool has_band, double lo,
                                                  double hi) const {
  std::vector<int> sel;
  if (!has_band) {
    sel.resize(static_cast<size_t>(n_freq));
    for (int k = 0; k < n_freq; ++k) sel[static_cast<size_t>(k)] = k;
    return sel;
  }
  for (int k = 0; k < n_freq; ++k) {
    const double fk = freqs[static_cast<size_t>(k)];
    if (fk >= lo - 1e-12 && fk <= hi + 1e-12) sel.push_back(k);
  }
  return sel;
}

/// @brief Compute pairwise Welch spectral coherence across all lower-triangular node pairs.
void compute_welch_coherence_group(const double *node_traces, int n_space,
                                   int n_time, WelchPlan &wp,
                                   const std::vector<int> &sel,
                                   double *out_coh_sel) {
  const double nan_v = quiet_nan();
  const size_t n_pairs = pair_count_tril(n_space);
  const size_t n_sel = sel.size();
  const size_t out_elems =
      checked_mul(n_sel, n_pairs, "compute_welch_coherence_group: out_elems");
  std::fill(out_coh_sel, out_coh_sel + out_elems, nan_v);
  if (n_space < 2 || n_time < 1 || n_sel == 0u || wp.nperseg > n_time) {
    return;
  }
  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const int n_seg = (n_time - wp.nperseg) / wp.step + 1;
  if (n_seg < 1) return;
  const size_t nf_sel = n_sel;
  const size_t N = static_cast<size_t>(n_space);
  const size_t n_nf =
      checked_mul(N, nf_sel, "compute_welch_coherence_group: seg spec");
  const size_t np_nf =
      checked_mul(n_pairs, nf_sel, "compute_welch_coherence_group: pxy");
  std::vector<double> seg_re(n_nf, 0.0);
  std::vector<double> seg_im(n_nf, 0.0);
  std::vector<double> pxx(n_nf, 0.0);
  std::vector<double> pxy_re(np_nf, 0.0);
  std::vector<double> pxy_im(np_nf, 0.0);

  const int eff_nfft = (wp.nfft > 0) ? wp.nfft : wp.nperseg;
  std::vector<double> chan_max_abs(N, 0.0);
  std::vector<uint8_t> chan_is_const(N, 1u);
  for (int c = 0; c < n_space; ++c) {
    const double *row =
        node_traces + static_cast<size_t>(c) * static_cast<size_t>(n_time);
    const double x0 = row[0];
    double mx = 0.0;
    bool is_const = true;
    for (int t = 0; t < n_time; ++t) {
      const double v = row[t];
      if (v != x0) is_const = false;
      const double av = std::fabs(v);
      if (av > mx) mx = av;
    }
    chan_max_abs[static_cast<size_t>(c)] = mx;
    chan_is_const[static_cast<size_t>(c)] = (is_const || !(mx > 0.0)) ? 1u : 0u;
  }

  for (int s = 0; s < n_seg; ++s) {
    const int t0 = s * wp.step;
    for (int c = 0; c < n_space; ++c) {
      if (chan_is_const[static_cast<size_t>(c)]) continue;
      const double *src =
          node_traces + static_cast<size_t>(c) * static_cast<size_t>(n_time) + t0;
      const double scale_c = chan_max_abs[static_cast<size_t>(c)];
      double *s_re = seg_re.data() + static_cast<size_t>(c) * nf_sel;
      double *s_im = seg_im.data() + static_cast<size_t>(c) * nf_sel;
      bool seg_const = true;
      const double x0 = src[0];
      double seg_mean = 0.0;
      if (wp.detrend_mean) {
        for (int j = 0; j < wp.nperseg; ++j) {
          if (src[j] != x0) seg_const = false;
          seg_mean += src[j] / scale_c;
        }
        seg_mean /= static_cast<double>(wp.nperseg);
      } else {
        seg_const = false;
      }
      if (seg_const) {
        std::fill(s_re, s_re + nf_sel, 0.0);
        std::fill(s_im, s_im + nf_sel, 0.0);
        continue;
      }
      for (int j = 0; j < wp.nperseg; ++j) {
        wp.seg_buf[static_cast<size_t>(j)] =
            (src[j] / scale_c - seg_mean) * wp.win[static_cast<size_t>(j)];
      }
      if (eff_nfft > wp.nperseg) {
        std::fill(wp.seg_buf.begin() + wp.nperseg, wp.seg_buf.end(), 0.0);
      }
      wp.dft.rfft(wp.seg_buf.data(), wp.spec_re.data(), wp.spec_im.data());
      double *pxx_c = pxx.data() + static_cast<size_t>(c) * nf_sel;
      for (size_t ci = 0; ci < nf_sel; ++ci) {
        const size_t k = static_cast<size_t>(sel[ci]);
        const double re = wp.spec_re[k];
        const double im = wp.spec_im[k];
        s_re[ci] = re;
        s_im[ci] = im;
        pxx_c[ci] += re * re + im * im;
      }
    }
    size_t p = 0u;
    for (int i = 1; i < n_space; ++i) {
      const double *ri_row = seg_re.data() + static_cast<size_t>(i) * nf_sel;
      const double *ii_row = seg_im.data() + static_cast<size_t>(i) * nf_sel;
      const bool skip_i = chan_is_const[static_cast<size_t>(i)] != 0u;
      for (int j = 0; j < i; ++j, ++p) {
        if (skip_i || chan_is_const[static_cast<size_t>(j)]) continue;
        const double *rj_row = seg_re.data() + static_cast<size_t>(j) * nf_sel;
        const double *ij_row = seg_im.data() + static_cast<size_t>(j) * nf_sel;
        double *pre_row = pxy_re.data() + p * nf_sel;
        double *pim_row = pxy_im.data() + p * nf_sel;
        for (size_t ci = 0; ci < nf_sel; ++ci) {
          const double ri = ri_row[ci], ii = ii_row[ci];
          const double rj = rj_row[ci], ij = ij_row[ci];
          pre_row[ci] += ri * rj + ii * ij;
          pim_row[ci] += ii * rj - ri * ij;
        }
      }
    }
  }

  std::vector<double> pxx_total(N, 0.0);
  for (size_t c = 0; c < N; ++c) {
    const double *pxx_c = pxx.data() + c * nf_sel;
    double tot = 0.0;
    for (size_t ci = 0; ci < nf_sel; ++ci) tot += pxx_c[ci];
    pxx_total[c] = tot;
  }

  constexpr double kRelEps2 = 1e-24;
  size_t p = 0u;
  for (int i = 1; i < n_space; ++i) {
    const double *pxx_i = pxx.data() + static_cast<size_t>(i) * nf_sel;
    const double eps_i = pxx_total[static_cast<size_t>(i)] * kRelEps2;
    for (int j = 0; j < i; ++j, ++p) {
      const double *pxx_j = pxx.data() + static_cast<size_t>(j) * nf_sel;
      const double eps_j = pxx_total[static_cast<size_t>(j)] * kRelEps2;
      const double *pre_row = pxy_re.data() + p * nf_sel;
      const double *pim_row = pxy_im.data() + p * nf_sel;
      for (size_t ci = 0; ci < nf_sel; ++ci) {
        const double pi_raw = pxx_i[ci];
        const double pj_raw = pxx_j[ci];
        if (!(pi_raw > 0.0 && pj_raw > 0.0 && eps_i > 0.0 && eps_j > 0.0)) {
          out_coh_sel[ci * n_pairs + p] = 0.0;
          continue;
        }
        const double re_acc = pre_row[ci];
        const double im_acc = pim_row[ci];
        const double num = re_acc * re_acc + im_acc * im_acc;
        const double pi_reg = pi_raw + eps_i;
        const double pj_reg = pj_raw + eps_j;
        double coh = num / (pi_reg * pj_reg);
        if (coh > 1.0) coh = 1.0;
        if (coh < 0.0) coh = 0.0;
        out_coh_sel[ci * n_pairs + p] = std::isfinite(coh) ? coh : 0.0;
      }
    }
  }
}

/// @brief Compute strict lower-triangular Pearson correlation FC matrix for a time slice.
void compute_fc_tril_slice(const double *node_traces, int n_space, int stride_t,
                           int start_t, int len_t, double *out_tril) {
  const size_t n_pairs = pair_count_tril(n_space);
  const double nan_v = quiet_nan();
  if (n_space < 2 || len_t < 2) {
    std::fill(out_tril, out_tril + n_pairs, nan_v);
    return;
  }
  const size_t N = static_cast<size_t>(n_space);
  const size_t T = static_cast<size_t>(len_t);
  std::vector<double> row_max_abs(N, 0.0);
  std::vector<double> mu_s(N, 0.0);
  std::vector<double> dev_max(N, 0.0);
  std::vector<double> M2(N, 0.0);
  std::vector<double> C_tril(n_pairs, 0.0);
  std::vector<uint8_t> is_const(N, 0u);
  const double inv_t = 1.0 / static_cast<double>(len_t);

  for (size_t i = 0; i < N; ++i) {
    const double *row = node_traces + i * static_cast<size_t>(stride_t) +
                        static_cast<size_t>(start_t);
    const double x0 = row[0];
    double mx = 0.0;
    bool all_eq = true;
    for (size_t dt = 0; dt < T; ++dt) {
      const double x = row[dt];
      if (!std::isfinite(x)) {
        std::fill(out_tril, out_tril + n_pairs, nan_v);
        return;
      }
      if (x != x0) all_eq = false;
      const double ax = std::fabs(x);
      if (ax > mx) mx = ax;
    }
    row_max_abs[i] = mx;
    if (all_eq || !(mx > 0.0)) {
      is_const[i] = 1u;
      continue;
    }
    double m = 0.0;
    for (size_t dt = 0; dt < T; ++dt) m += row[dt] / mx;
    m *= inv_t;
    mu_s[i] = m;
    double dm = 0.0;
    for (size_t dt = 0; dt < T; ++dt) {
      const double d = std::fabs(row[dt] / mx - m);
      if (d > dm) dm = d;
    }
    if (!(dm > 0.0) || !std::isfinite(dm)) {
      is_const[i] = 1u;
      continue;
    }
    dev_max[i] = dm;
  }

  constexpr size_t kMaxBufferedElems = size_t{16u} * 1024u * 1024u;
  constexpr size_t kTileN = 128u;
  std::vector<double> Cblk(kTileN * kTileN, 0.0);

  auto scatter_cblk = [&](size_t i0, size_t mi, size_t j0, size_t nj) {
    if (i0 == j0) {
      for (size_t li = 1u; li < mi; ++li) {
        const size_t gi = i0 + li;
        const size_t base_p = gi * (gi - 1u) / 2u + j0;
        const double *crow = Cblk.data() + li * nj;
        for (size_t lj = 0u; lj < li; ++lj) {
          C_tril[base_p + lj] = crow[lj];
        }
      }
    } else {
      for (size_t li = 0u; li < mi; ++li) {
        const size_t gi = i0 + li;
        const size_t base_p = gi * (gi - 1u) / 2u + j0;
        const double *crow = Cblk.data() + li * nj;
        for (size_t lj = 0u; lj < nj; ++lj) {
          C_tril[base_p + lj] = crow[lj];
        }
      }
    }
  };

  if (N <= kMaxBufferedElems / T &&
      T <= static_cast<size_t>(std::numeric_limits<int>::max())) {
    std::vector<double> Z(N * T, 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (is_const[i]) continue;
      const double *row = node_traces + i * static_cast<size_t>(stride_t) +
                          static_cast<size_t>(start_t);
      double *zi = Z.data() + i * T;
      const double mx = row_max_abs[i];
      const double m = mu_s[i];
      const double dm = dev_max[i];
      double m2 = 0.0;
      for (size_t dt = 0; dt < T; ++dt) {
        const double v = (row[dt] / mx - m) / dm;
        zi[dt] = v;
        m2 += v * v;
      }
      M2[i] = m2;
    }
    const int k_dim = static_cast<int>(T);
    for (size_t i0 = 0; i0 < N; i0 += kTileN) {
      const size_t mi = std::min(kTileN, N - i0);
      for (size_t j0 = 0; j0 <= i0; j0 += kTileN) {
        const size_t nj = std::min(kTileN, N - j0);
        tvb::cde::linalg::gemm_nt<double>(
            static_cast<int>(mi), static_cast<int>(nj), k_dim,
            Z.data() + i0 * T, k_dim, Z.data() + j0 * T, k_dim, Cblk.data(),
            static_cast<int>(nj), 1.0, 0.0);
        scatter_cblk(i0, mi, j0, nj);
      }
    }
  } else {
    // Tiled time-and-row BLAS path avoids recomputing row normalization inside
    // an O(N^2 * T) scalar inner loop, eliminating the N*T > 16M perf cliff.
    constexpr size_t kTileT = 4096u;
    std::vector<double> Zi(kTileN * std::min(T, kTileT), 0.0);
    std::vector<double> Zj(kTileN * std::min(T, kTileT), 0.0);

    auto fill_norm_tile = [&](size_t r0, size_t mr, size_t t0, size_t tlen,
                              double *dst, bool accum_m2) {
      for (size_t lr = 0; lr < mr; ++lr) {
        const size_t gi = r0 + lr;
        double *zrow = dst + lr * tlen;
        if (is_const[gi]) {
          std::fill(zrow, zrow + tlen, 0.0);
          continue;
        }
        const double *row = node_traces + gi * static_cast<size_t>(stride_t) +
                            static_cast<size_t>(start_t) + t0;
        const double mx = row_max_abs[gi];
        const double m = mu_s[gi];
        const double dm = dev_max[gi];
        double m2_part = 0.0;
        for (size_t dt = 0; dt < tlen; ++dt) {
          const double v = (row[dt] / mx - m) / dm;
          zrow[dt] = v;
          m2_part += v * v;
        }
        if (accum_m2) M2[gi] += m2_part;
      }
    };

    for (size_t i0 = 0; i0 < N; i0 += kTileN) {
      const size_t mi = std::min(kTileN, N - i0);
      for (size_t j0 = 0; j0 <= i0; j0 += kTileN) {
        const size_t nj = std::min(kTileN, N - j0);
        const bool diag = (i0 == j0);
        for (size_t t0 = 0; t0 < T; t0 += kTileT) {
          const size_t tlen = std::min(kTileT, T - t0);
          const int k_dim = static_cast<int>(tlen);
          fill_norm_tile(i0, mi, t0, tlen, Zi.data(), diag);
          const double *b_ptr = Zi.data();
          if (!diag) {
            fill_norm_tile(j0, nj, t0, tlen, Zj.data(), false);
            b_ptr = Zj.data();
          }
          tvb::cde::linalg::gemm_nt<double>(
              static_cast<int>(mi), static_cast<int>(nj), k_dim, Zi.data(),
              k_dim, b_ptr, k_dim, Cblk.data(), static_cast<int>(nj), 1.0,
              (t0 == 0u) ? 0.0 : 1.0);
        }
        scatter_cblk(i0, mi, j0, nj);
      }
    }
  }
  compute_fc_tril_from_cov(n_space, static_cast<uint64_t>(len_t), M2.data(),
                           C_tril.data(), 0u, out_tril);
}

/// @brief Compute sliding-window functional connectivity dynamics (FCD) summary statistics.
void compute_fcd_summary_group(const double *node_traces, int n_space,
                               int n_time, int win_samples, int step_samples,
                               double *out_5) {
  const double nan_v = quiet_nan();
  for (int c = 0; c < 5; ++c) out_5[c] = nan_v;
  if (n_space < 3 || n_time < win_samples || win_samples < 2 ||
      step_samples < 1) {
    return;
  }
  const int n_win = (n_time - win_samples) / step_samples + 1;
  if (n_win < 2) return;

  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const size_t n_pairs =
      static_cast<size_t>(n_space) * static_cast<size_t>(n_space - 1) / 2u;
  if (n_pairs < 2u) return;

  std::vector<double> fc_vecs(static_cast<size_t>(n_win) * n_pairs);
  const double inv_p = 1.0 / static_cast<double>(n_pairs);
  int n_valid = 0;

  for (int wk = 0; wk < n_win; ++wk) {
    double *v = fc_vecs.data() + static_cast<size_t>(n_valid) * n_pairs;
    compute_fc_tril_slice(node_traces, n_space, n_time, wk * step_samples,
                          win_samples, v);
    double mu = 0.0;
    bool ok = true;
    for (size_t p = 0; p < n_pairs; ++p) {
      if (!std::isfinite(v[p])) {
        ok = false;
        break;
      }
      mu += v[p];
    }
    if (!ok) continue;
    mu *= inv_p;
    double ss = 0.0;
    for (size_t p = 0; p < n_pairs; ++p) {
      const double d = v[p] - mu;
      v[p] = d;
      ss += d * d;
    }
    const double floor_ss =
        static_cast<double>(n_pairs) * std::max(1e-30, 1e-26 * mu * mu);
    if (!(ss > floor_ss) || !std::isfinite(ss)) continue;
    const double inv_norm = 1.0 / std::sqrt(ss);
    for (size_t p = 0; p < n_pairs; ++p) v[p] *= inv_norm;
    ++n_valid;
  }

  if (n_valid < 2) return;
  if (n_pairs > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_fcd_summary_group: n_pairs exceeds INT_MAX");
  }

  const size_t n_fcd =
      static_cast<size_t>(n_valid) * static_cast<size_t>(n_valid - 1) / 2u;
  std::vector<double> fcd_vals;
  fcd_vals.reserve(n_fcd);

  constexpr int kFcdTile = 256;
  const int tile_dim = std::min(kFcdTile, n_valid);
  std::vector<double> corr_blk(
      static_cast<size_t>(tile_dim) * static_cast<size_t>(tile_dim), 0.0);
  const int k_dim = static_cast<int>(n_pairs);
  for (int a0 = 0; a0 < n_valid; a0 += kFcdTile) {
    const int ma = std::min(kFcdTile, n_valid - a0);
    const double *ua = fc_vecs.data() + static_cast<size_t>(a0) * n_pairs;
    for (int b0 = 0; b0 <= a0; b0 += kFcdTile) {
      const int nb = std::min(kFcdTile, n_valid - b0);
      const double *ub = fc_vecs.data() + static_cast<size_t>(b0) * n_pairs;
      tvb::cde::linalg::gemm_nt<double>(ma, nb, k_dim, ua, k_dim, ub, k_dim,
                                        corr_blk.data(), nb, 1.0, 0.0);
      const bool diag = (a0 == b0);
      for (int la = (diag ? 1 : 0); la < ma; ++la) {
        const int lb_end = diag ? la : nb;
        const double *crow = corr_blk.data() + static_cast<size_t>(la) * nb;
        for (int lb = 0; lb < lb_end; ++lb) {
          double r = crow[lb];
          if (r > 1.0) r = 1.0;
          if (r < -1.0) r = -1.0;
          fcd_vals.push_back(r);
        }
      }
    }
  }

  double mean = 0.0;
  for (double d : fcd_vals) mean += d;
  mean /= static_cast<double>(fcd_vals.size());
  double var = 0.0;
  for (double d : fcd_vals) {
    const double dv = d - mean;
    var += dv * dv;
  }
  var /= static_cast<double>(fcd_vals.size());

  const size_t nf_sz = fcd_vals.size();
  double p25 = nan_v, p50 = nan_v, p75 = nan_v;
  if (nf_sz <= 16u) {
    std::sort(fcd_vals.begin(), fcd_vals.end());
    const int nf_int = static_cast<int>(nf_sz);
    p25 = sorted_percentile_linear(fcd_vals.data(), nf_int, 25.0);
    p50 = sorted_median(fcd_vals.data(), nf_int);
    p75 = sorted_percentile_linear(fcd_vals.data(), nf_int, 75.0);
  } else {
    auto nth_q = [&](size_t start, double p, size_t &next_start) -> double {
      const double idx = (p / 100.0) * static_cast<double>(nf_sz - 1u);
      const size_t lo = static_cast<size_t>(std::floor(idx));
      const size_t hi = static_cast<size_t>(std::ceil(idx));
      const double frac = idx - static_cast<double>(lo);
      std::nth_element(fcd_vals.begin() + static_cast<std::ptrdiff_t>(start),
                       fcd_vals.begin() + static_cast<std::ptrdiff_t>(lo),
                       fcd_vals.end());
      const double vlo = fcd_vals[lo];
      if (hi == lo) {
        next_start = lo + 1u;
        return vlo;
      }
      auto hi_it = std::min_element(
          fcd_vals.begin() + static_cast<std::ptrdiff_t>(lo + 1u),
          fcd_vals.end());
      std::iter_swap(fcd_vals.begin() + static_cast<std::ptrdiff_t>(hi), hi_it);
      next_start = hi + 1u;
      return vlo * (1.0 - frac) + fcd_vals[hi] * frac;
    };
    size_t next_start = 0u;
    p25 = nth_q(next_start, 25.0, next_start);
    p50 = nth_q(next_start, 50.0, next_start);
    p75 = nth_q(next_start, 75.0, next_start);
  }

  const double floor_v = std::max(1e-30, 1e-26 * mean * mean);
  out_5[0] = mean;
  out_5[1] = (var > floor_v) ? std::sqrt(var) : 0.0;
  out_5[2] = p25;
  out_5[3] = p50;
  out_5[4] = p75;
}

/// @brief Compute Kuramoto order-parameter mean and variance via Hilbert analytic phase.
void compute_kuramoto_group(const double *node_traces, int n_space, int n_time,
                            ArbitraryRealDftPlan &dft_plan, double *out_2) {
  const double nan_v = quiet_nan();
  out_2[0] = nan_v;
  out_2[1] = nan_v;
  if (n_space < 2 || n_time < 2) return;

  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const size_t T = static_cast<size_t>(n_time);
  const int n_freq = n_time / 2 + 1;
  std::vector<double> centered(T);
  std::vector<double> spec_re(static_cast<size_t>(n_freq));
  std::vector<double> spec_im(static_cast<size_t>(n_freq));
  std::vector<double> H_re(T, 0.0);
  std::vector<double> H_im(T, 0.0);
  std::vector<double> ana_re(T);
  std::vector<double> ana_im(T);
  std::vector<double> sum_cos(T, 0.0);
  std::vector<double> sum_sin(T, 0.0);

  const double inv_t = 1.0 / static_cast<double>(n_time);
  const int half_exclusive =
      ((n_time & 1) == 0) ? (n_time / 2) : ((n_time + 1) / 2);

  for (int i = 0; i < n_space; ++i) {
    const double *row = node_traces + static_cast<size_t>(i) * T;
    const double x0 = row[0];
    double row_max_abs = 0.0;
    bool all_eq = true;
    for (int t = 0; t < n_time; ++t) {
      const double v = row[t];
      if (v != x0) all_eq = false;
      const double av = std::fabs(v);
      if (av > row_max_abs) row_max_abs = av;
    }
    if (all_eq || !(row_max_abs > 0.0)) return;
    double mu_s = 0.0;
    for (int t = 0; t < n_time; ++t) mu_s += row[t] / row_max_abs;
    mu_s *= inv_t;
    double energy_s = 0.0;
    double dev_max = 0.0;
    for (int t = 0; t < n_time; ++t) {
      const double dv = row[t] / row_max_abs - mu_s;
      centered[static_cast<size_t>(t)] = dv;
      energy_s += dv * dv;
      const double adv = std::fabs(dv);
      if (adv > dev_max) dev_max = adv;
    }
    const double thresh_s = 1e-30 * static_cast<double>(n_time) * mu_s * mu_s;
    if (!(energy_s > 0.0) || !(energy_s > thresh_s) || !(dev_max > 0.0) ||
        !std::isfinite(energy_s)) {
      return;
    }
    for (int t = 0; t < n_time; ++t) {
      centered[static_cast<size_t>(t)] /= dev_max;
    }
    dft_plan.rfft(centered.data(), spec_re.data(), spec_im.data());

    std::fill(H_re.begin(), H_re.end(), 0.0);
    std::fill(H_im.begin(), H_im.end(), 0.0);
    H_re[0] = spec_re[0];
    H_im[0] = 0.0;
    for (int k = 1; k < half_exclusive; ++k) {
      H_re[static_cast<size_t>(k)] = 2.0 * spec_re[static_cast<size_t>(k)];
      H_im[static_cast<size_t>(k)] = 2.0 * spec_im[static_cast<size_t>(k)];
    }
    if ((n_time & 1) == 0) {
      const int nyq = n_time / 2;
      H_re[static_cast<size_t>(nyq)] = spec_re[static_cast<size_t>(nyq)];
      H_im[static_cast<size_t>(nyq)] = 0.0;
    }
    dft_plan.cfft(H_re.data(), H_im.data(), ana_re.data(), ana_im.data(), true);

    for (size_t t = 0; t < T; ++t) {
      const double phi = std::atan2(ana_im[t], ana_re[t]);
      sum_cos[t] += std::cos(phi);
      sum_sin[t] += std::sin(phi);
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n_space);
  double mean_r = 0.0;
  std::vector<double> R(T);
  for (size_t t = 0; t < T; ++t) {
    const double rt = std::hypot(sum_cos[t], sum_sin[t]) * inv_n;
    R[t] = rt;
    mean_r += rt;
  }
  mean_r *= inv_t;
  double var_r = 0.0;
  for (size_t t = 0; t < T; ++t) {
    const double dr = R[t] - mean_r;
    var_r += dr * dr;
  }
  var_r *= inv_t;
  out_2[0] = mean_r;
  out_2[1] = std::sqrt(var_r > 0.0 ? var_r : 0.0);
}

namespace {

void validate_and_classify_features(const FeatureParams &params,
                                    size_t n_pairs_eff,
                                    BatchFeaturePlan &plan) {
  for (const auto &name : plan.names) {
    if (!is_known_feature(name)) {
      throw std::invalid_argument("compute_batch_features_nd: unknown feature '" +
                                  name + "'");
    }
    if (name == "moments" && params.order > 4) {
      throw std::invalid_argument(
          "compute_batch_features_nd: moments order must be <= 4");
    }
    if (name == "spectrum_moments" && params.order > 64) {
      throw std::invalid_argument(
          "compute_batch_features_nd: spectrum_moments order must be <= 64");
    }
    if (name == "entropy" && params.bins <= 0) {
      throw std::invalid_argument(
          "compute_batch_features_nd: entropy bins must be > 0");
    }
    if ((is_welch_feature(name) || is_coherence_feature(name) ||
         name == "stft_tokens") &&
        (!(params.fs > 0.0) || !std::isfinite(params.fs))) {
      throw std::invalid_argument(
          "compute_batch_features_nd: spectral/stft features require fs > 0");
    }
    if (name == "fc_sc_corr" && !params.sc_tril.empty() && n_pairs_eff > 0u &&
        params.sc_tril.size() != n_pairs_eff) {
      throw std::invalid_argument(
          "compute_batch_features_nd: sc_tril size does not match "
          "n_space * (n_space - 1) / 2");
    }

    if (OnlineFeatureAccum<1>::is_online_feature(name)) {
      plan.need_t1 = true;
    } else if (is_peak_feature(name)) {
      plan.need_peaks = true;
    } else if (is_fc_feature(name)) {
      plan.need_fc = true;
    } else if (name == "median") {
      plan.order_mask |= ORDER_MEDIAN;
    } else if (name == "mad") {
      plan.order_mask |= ORDER_MAD;
    } else if (name == "median_abs_dev") {
      plan.order_mask |= ORDER_MEDIAN_ABS_DEV;
    } else if (name == "iqr") {
      plan.order_mask |= ORDER_IQR;
    } else if (name == "entropy") {
      plan.order_mask |= ORDER_ENTROPY;
    } else if (is_welch_feature(name)) {
      plan.need_welch_psd = true;
    } else if (is_coherence_feature(name)) {
      plan.need_coh = true;
    } else if (name == "fcd_summary") {
      plan.need_fcd = true;
    } else if (name == "kuramoto_sync") {
      plan.need_kura = true;
    } else if (name == "stft_tokens") {
      plan.need_stft = true;
    }
  }
  plan.need_welch = plan.need_welch_psd || plan.need_coh;
}

void build_window_indices(int n_time, const FeatureParams &params,
                          const double *times_ms, BatchFeaturePlan &plan) {
  plan.win_indices.resize(static_cast<size_t>(plan.n_win));
  plan.win_times.resize(static_cast<size_t>(plan.n_win));
  const double dt_ms =
      (std::isfinite(params.fs) && params.fs > 0.0) ? (1000.0 / params.fs) : 1.0;
  for (int w = 0; w < plan.n_win; ++w) {
    const double start_ms =
        plan.has_windows
            ? std::max(params.burn_in_ms,
                       params.windows_ms[static_cast<size_t>(w)].first)
            : params.burn_in_ms;
    const double end_ms =
        plan.has_windows ? params.windows_ms[static_cast<size_t>(w)].second
                         : std::numeric_limits<double>::infinity();
    for (int t = 0; t < n_time; ++t) {
      const double tm =
          (times_ms != nullptr) ? times_ms[t] : (static_cast<double>(t) * dt_ms);
      if (tm >= start_ms && tm < end_ms) {
        plan.win_indices[static_cast<size_t>(w)].push_back(t);
        plan.win_times[static_cast<size_t>(w)].push_back(tm);
      }
    }
  }
}

void init_spectral_and_stft_plans(const FeatureParams &params,
                                  BatchFeaturePlan &plan) {
  plan.win_welch_sel.resize(static_cast<size_t>(plan.n_win));
  if (plan.need_welch) {
    // First pass: find the maximum effective segment length across all windows
    // so shorter windows are zero-padded to the shared master FFT grid
    // (preserving per-window Hann energy U while aligning every frequency bin).
    for (int w = 0; w < plan.n_win; ++w) {
      const int T_w =
          static_cast<int>(plan.win_indices[static_cast<size_t>(w)].size());
      if (T_w <= 0) continue;
      const int eff_np =
          resolve_welch_window(T_w, params.welch_nperseg, params.welch_noverlap)
              .first;
      if (eff_np > plan.max_welch_nfft) {
        plan.max_welch_nfft = eff_np;
      }
    }
    for (int w = 0; w < plan.n_win; ++w) {
      const int T_w =
          static_cast<int>(plan.win_indices[static_cast<size_t>(w)].size());
      if (T_w <= 0) continue;
      WelchPlan wp;
      wp.init(T_w, params.fs, params.welch_nperseg, params.welch_noverlap,
              plan.max_welch_nfft);
      if (wp.n_freq > plan.max_welch_nfreq) {
        plan.max_welch_nfreq = wp.n_freq;
        plan.master_welch_freqs = wp.freqs;
      }
      auto sel = wp.selected_freq_indices(params.has_band, params.lo, params.hi);
      if (static_cast<int>(sel.size()) > plan.max_welch_nsel) {
        plan.max_welch_nsel = static_cast<int>(sel.size());
        plan.master_welch_sel_freqs.clear();
        plan.master_welch_sel_freqs.reserve(sel.size());
        for (int k : sel) {
          plan.master_welch_sel_freqs.push_back(wp.freqs[static_cast<size_t>(k)]);
        }
      }
      plan.win_welch_sel[static_cast<size_t>(w)] = std::move(sel);
    }
  }

  if (plan.need_stft) {
    plan.stft_plan.init(params.stft_win_samples, params.stft_hop_samples,
                        params.fs, params.stft_f_max_hz);
    plan.stft_n_f_tok = plan.stft_plan.n_f_tok;
    plan.stft_freqs = plan.stft_plan.freqs;
    for (int w = 0; w < plan.n_win; ++w) {
      const int T_w =
          static_cast<int>(plan.win_indices[static_cast<size_t>(w)].size());
      const int nt = plan.stft_plan.num_tokens(T_w);
      if (nt > plan.max_stft_tokens) plan.max_stft_tokens = nt;
    }
  }

  const size_t d_tok_sz = checked_mul(
      plan.ns_eff, static_cast<size_t>(std::max(0, plan.stft_n_f_tok)),
      "compute_batch_features_nd: d_tok");
  if (d_tok_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_batch_features_nd: d_tok exceeds INT_MAX");
  }
  plan.d_tok = static_cast<int>(d_tok_sz);
}

void allocate_batch_feature_outputs(const BatchFeaturePlan &plan,
                                    const FeatureParams &params,
                                    std::vector<size_t> &win_strides,
                                    std::vector<BatchFeatureOutput> &outs) {
  const double nan_v = quiet_nan();
  outs.resize(plan.names.size());
  win_strides.assign(plan.names.size(), 0u);
  for (size_t fi = 0; fi < plan.names.size(); ++fi) {
    const std::string &name = plan.names[fi];
    BatchFeatureOutput &out = outs[fi];
    out.name = name;
    out.has_windows = plan.has_windows;
    out.n_windows = plan.n_win;
    const FeatureLayout fl = resolve_feature_layout(
        name, params.order, plan.n_sp_eff, plan.n_pairs_eff, plan.ns_eff,
        plan.ng, plan.max_welch_nfreq, plan.max_welch_nsel, plan.stft_n_f_tok,
        plan.max_stft_tokens, plan.d_tok);
    out.is_multi_component = fl.is_multi_component;
    out.is_stft_tokens = fl.is_stft_tokens;
    out.is_pair_feature = fl.is_pair_feature;
    out.n_components = fl.n_components;
    out.n_freq = fl.n_freq;
    out.n_space_out = fl.n_space_out;
    out.n_tokens = fl.n_tokens;
    out.d_tok = fl.d_tok;
    if (fl.is_psd_raw) {
      out.freqs = plan.master_welch_freqs;
    } else if (name == "welch_psd" || name == "spectral_coherence") {
      out.freqs = plan.master_welch_sel_freqs;
    } else if (fl.is_stft_tokens) {
      out.freqs = plan.stft_freqs;
    }
    win_strides[fi] = fl.per_win;
    const size_t total_elems = checked_mul(
        static_cast<size_t>(plan.n_win), fl.per_win,
        "compute_batch_features_nd: output elems");
    out.data.assign(total_elems, nan_v);
  }
}

struct WindowTier1Scratch {
  static constexpr uint16_t kNfInput = 1u;
  static constexpr uint16_t kNfSsq = 2u;
  static constexpr uint16_t kNfM2 = 4u;
  static constexpr uint16_t kNfM3 = 8u;
  static constexpr uint16_t kNfM4 = 16u;
  static constexpr uint16_t kNfTrapz = 32u;
  static constexpr uint16_t kNfMean = 64u;
  static constexpr uint16_t kNfAbs = 128u;
  static constexpr uint16_t kNfTx = 256u;
  std::vector<double> mean, M2, M3, M4, min, max, abs, sq, tx, zc, trapz;
  std::vector<double> scale, dev_scale, mu_s, scaled_sq, sM2, sM3, sM4;
  std::vector<uint16_t> nf;
};

struct WindowPeakScratch {
  std::vector<double> first, last;
  std::vector<int64_t> count;
  std::vector<uint8_t> nf;
};

void compute_window_tier1_moments(const double *wptr, size_t ns_eff, int T_w,
                                  double half_dt, WindowTier1Scratch &sc) {
  sc.mean.assign(ns_eff, 0.0);
  sc.M2.assign(ns_eff, 0.0);
  sc.M3.assign(ns_eff, 0.0);
  sc.M4.assign(ns_eff, 0.0);
  sc.min.assign(ns_eff, 0.0);
  sc.max.assign(ns_eff, 0.0);
  sc.abs.assign(ns_eff, 0.0);
  sc.sq.assign(ns_eff, 0.0);
  sc.tx.assign(ns_eff, 0.0);
  sc.zc.assign(ns_eff, 0.0);
  sc.trapz.assign(ns_eff, 0.0);
  sc.scale.assign(ns_eff, 0.0);
  sc.dev_scale.assign(ns_eff, 0.0);
  sc.mu_s.assign(ns_eff, 0.0);
  sc.scaled_sq.assign(ns_eff, 0.0);
  sc.sM2.assign(ns_eff, 0.0);
  sc.sM3.assign(ns_eff, 0.0);
  sc.sM4.assign(ns_eff, 0.0);
  sc.nf.assign(ns_eff, 0u);
  const double inv_n = 1.0 / static_cast<double>(T_w);
  for (size_t si = 0; si < ns_eff; ++si) {
    const double *row = wptr + si * static_cast<size_t>(T_w);
    const double x0 = row[0];
    uint16_t nf =
        !std::isfinite(x0) ? WindowTier1Scratch::kNfInput : uint16_t{0};
    double mn = x0, mx = x0, sab = std::fabs(x0);
    double max_abs = std::fabs(x0);
    bool all_eq = true;
    double stx = 0.0, zc = 0.0, trapz = 0.0, px = x0;
    int8_t prev_nz = (x0 > 0.0) ? int8_t{1} : ((x0 < 0.0) ? int8_t{-1} : int8_t{0});
    for (int t = 1; t < T_w; ++t) {
      const double x = row[t];
      if (!std::isfinite(x)) {
        nf |= WindowTier1Scratch::kNfInput;
        continue;
      }
      if (x != x0) all_eq = false;
      const double ax = std::fabs(x);
      if (ax > max_abs) max_abs = ax;
      if (x < mn) mn = x;
      if (x > mx) mx = x;
      sab += ax;
      stx += static_cast<double>(t) * x;
      const int8_t sgn = (x > 0.0) ? int8_t{1} : ((x < 0.0) ? int8_t{-1} : int8_t{0});
      if (sgn != 0) {
        if (prev_nz != 0 && prev_nz != sgn) zc += 1.0;
        prev_nz = sgn;
      }
      trapz += (px + x) * half_dt;
      px = x;
    }
    if (!std::isfinite(sab)) nf |= WindowTier1Scratch::kNfAbs;
    if (!std::isfinite(stx)) nf |= WindowTier1Scratch::kNfTx;
    if (!std::isfinite(trapz)) nf |= WindowTier1Scratch::kNfTrapz;

    double mu = 0.0, mu_s = 0.0, ssq = 0.0, scaled_sq = 0.0;
    double d_max = 0.0, sm2 = 0.0, sm3 = 0.0, sm4 = 0.0;
    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    if ((nf & WindowTier1Scratch::kNfInput) == 0u && max_abs > 0.0) {
      for (int t = 0; t < T_w; ++t) {
        const double xs = row[t] / max_abs;
        mu_s += xs;
        scaled_sq += xs * xs;
      }
      mu_s *= inv_n;
      mu = mu_s * max_abs;
      ssq = (scaled_sq * max_abs) * max_abs;
      if (!std::isfinite(mu)) {
        nf |= (WindowTier1Scratch::kNfMean | WindowTier1Scratch::kNfM2 |
               WindowTier1Scratch::kNfM3 | WindowTier1Scratch::kNfM4);
      }
      if (!std::isfinite(ssq)) nf |= WindowTier1Scratch::kNfSsq;
      if (!all_eq) {
        for (int t = 0; t < T_w; ++t) {
          const double d = std::fabs(row[t] / max_abs - mu_s);
          if (d > d_max) d_max = d;
        }
        if (d_max > 0.0 && std::isfinite(d_max)) {
          for (int t = 0; t < T_w; ++t) {
            const double u = (row[t] / max_abs - mu_s) / d_max;
            const double u2 = u * u;
            sm2 += u2;
            sm3 += u2 * u;
            sm4 += u2 * u2;
          }
          const double sd = max_abs * d_max;
          m2 = (sm2 * sd) * sd;
          m3 = ((sm3 * sd) * sd) * sd;
          m4 = (((sm4 * sd) * sd) * sd) * sd;
          if (!std::isfinite(m2)) nf |= WindowTier1Scratch::kNfM2;
          if (!std::isfinite(m3)) nf |= WindowTier1Scratch::kNfM3;
          if (!std::isfinite(m4)) nf |= WindowTier1Scratch::kNfM4;
        } else {
          d_max = 0.0;
        }
      }
    }

    sc.nf[si] = nf;
    sc.mean[si] = mu;
    sc.M2[si] = m2;
    sc.M3[si] = m3;
    sc.M4[si] = m4;
    sc.min[si] = mn;
    sc.max[si] = mx;
    sc.abs[si] = sab;
    sc.sq[si] = ssq;
    sc.tx[si] = stx;
    sc.zc[si] = zc;
    sc.trapz[si] = trapz;
    sc.scale[si] = max_abs;
    sc.dev_scale[si] = d_max;
    sc.mu_s[si] = mu_s;
    sc.scaled_sq[si] = scaled_sq;
    sc.sM2[si] = sm2;
    sc.sM3[si] = sm3;
    sc.sM4[si] = sm4;
  }
}

void compute_window_peaks(const double *wptr, const std::vector<double> &wtms,
                          size_t ns_eff, int T_w, const FeatureParams &params,
                          WindowPeakScratch &pk) {
  const double nan_v = quiet_nan();
  pk.count.assign(ns_eff, 0);
  pk.first.assign(ns_eff, nan_v);
  pk.last.assign(ns_eff, nan_v);
  pk.nf.assign(ns_eff, 0u);
  for (size_t si = 0; si < ns_eff; ++si) {
    const double *row = wptr + si * static_cast<size_t>(T_w);
    uint8_t nf = 0u;
    for (int t = 0; t < T_w; ++t) {
      if (!std::isfinite(row[t]) || !std::isfinite(wtms[static_cast<size_t>(t)])) {
        nf = 1u;
        break;
      }
    }
    pk.nf[si] = nf;
    if (nf || T_w < 3) continue;
    for (int t = 2; t < T_w; ++t) {
      const double xm2 = row[t - 2];
      const double xm1 = row[t - 1];
      const double x = row[t];
      if (xm2 < xm1 && xm1 >= x && xm1 >= params.peak_threshold) {
        const double tp = wtms[static_cast<size_t>(t - 1)];
        if (pk.count[si] == 0) {
          pk.count[si] = 1;
          pk.first[si] = tp;
          pk.last[si] = tp;
        } else if (tp - pk.last[si] >= params.peak_min_distance_ms) {
          pk.count[si] += 1;
          pk.last[si] = tp;
        }
      }
    }
  }
}

void gather_group_traces(const double *wptr, int o, int m, int n_sp_eff,
                         int n_modes, int T_w, double *dst) {
  for (int i = 0; i < n_sp_eff; ++i) {
    const size_t s =
        (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
         static_cast<size_t>(i)) *
            static_cast<size_t>(n_modes) +
        static_cast<size_t>(m);
    std::memcpy(dst + static_cast<size_t>(i) * static_cast<size_t>(T_w),
                wptr + s * static_cast<size_t>(T_w),
                static_cast<size_t>(T_w) * sizeof(double));
  }
}

void compute_window_fc_tril(const double *wptr, int n_outer, int n_sp_eff,
                            int n_modes, int T_w, size_t ng, size_t n_pairs_eff,
                            std::vector<double> &group_traces,
                            std::vector<double> &all_fc_tril) {
  all_fc_tril.assign(ng * n_pairs_eff, quiet_nan());
  group_traces.resize(static_cast<size_t>(n_sp_eff) * static_cast<size_t>(T_w));
  for (int o = 0; o < n_outer; ++o) {
    for (int m = 0; m < n_modes; ++m) {
      gather_group_traces(wptr, o, m, n_sp_eff, n_modes, T_w,
                          group_traces.data());
      const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                       static_cast<size_t>(m);
      compute_fc_tril_slice(group_traces.data(), n_sp_eff, T_w, 0, T_w,
                            all_fc_tril.data() + g * n_pairs_eff);
    }
  }
}

void compute_window_welch_coherence(const double *wptr, int n_outer,
                                    int n_sp_eff, int n_modes, int T_w,
                                    size_t ng, size_t n_pairs_eff,
                                    const FeatureParams &params,
                                    const std::vector<int> &sel_w,
                                    int req_nfft,
                                    std::vector<double> &group_traces,
                                    std::vector<double> &all_coh_grp) {
  WelchPlan coh_wp;
  coh_wp.init(T_w, params.fs, params.welch_nperseg, params.welch_noverlap,
              req_nfft);
  const size_t n_sel_w = sel_w.size();
  const size_t grp_coh_elems = checked_mul(
      n_sel_w, n_pairs_eff, "compute_batch_features_nd: grp_coh_elems");
  all_coh_grp.assign(
      checked_mul(ng, grp_coh_elems,
                  "compute_batch_features_nd: all_coh_grp"),
      quiet_nan());
  group_traces.resize(checked_mul(
      static_cast<size_t>(n_sp_eff), static_cast<size_t>(T_w),
      "compute_batch_features_nd: coh group_traces"));
  for (int o = 0; o < n_outer; ++o) {
    for (int m = 0; m < n_modes; ++m) {
      gather_group_traces(wptr, o, m, n_sp_eff, n_modes, T_w,
                          group_traces.data());
      const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                       static_cast<size_t>(m);
      compute_welch_coherence_group(group_traces.data(), n_sp_eff, T_w, coh_wp,
                                    sel_w,
                                    all_coh_grp.data() + g * grp_coh_elems);
    }
  }
}

bool check_psd_row_finite(const double *p, int nf) {
  for (int k = 0; k < nf; ++k) {
    if (!std::isfinite(p[k])) return false;
  }
  return true;
}

void write_tier1_moments_output(const std::string &name,
                                const WindowTier1Scratch &sc, size_t ns_eff,
                                double inv_n, int T_w,
                                const FeatureParams &params, double *w_out) {
  constexpr double kSciPyRes = 1e-15;
  if (name == "temporal_moments") {
    // Preserve pinned kEps2 = 1e-12 (eps = 1e-6) parity with features.py:299
    // and tvb_features_ad.hpp:715, while using scaled moments when sd > 1.0
    // so extreme-magnitude signals (1e100..1e200) never overflow to NaN.
    constexpr double kEps2 = 1e-12;
    constexpr double kEps = 1e-6;
    for (size_t i = 0; i < ns_eff; ++i) {
      const uint16_t nf = sc.nf[i];
      const bool bad_x = (nf & WindowTier1Scratch::kNfInput) != 0u;
      const bool bad_mean = bad_x || ((nf & WindowTier1Scratch::kNfMean) != 0u);
      const bool bad_ssq = bad_x || ((nf & WindowTier1Scratch::kNfSsq) != 0u);
      if (!bad_mean) {
        w_out[i] = sc.mean[i];
        const double sd = sc.scale[i] * sc.dev_scale[i];
        if (sd > 1.0 && std::isfinite(sd)) {
          const double v_s = sc.sM2[i] * inv_n;
          const double eps_rat = kEps / sd;
          const double v_reg_s = v_s + eps_rat * eps_rat;
          const double sig_s = std::sqrt(v_reg_s);
          const double sig = sd * sig_s;
          if (std::isfinite(sig)) w_out[ns_eff + i] = sig;
          w_out[2 * ns_eff + i] = (sc.sM3[i] * inv_n) / (v_reg_s * sig_s);
          w_out[3 * ns_eff + i] =
              (sc.sM4[i] * inv_n) / (v_reg_s * v_reg_s) - 3.0;
        } else {
          const bool bad_m2 = (nf & WindowTier1Scratch::kNfM2) != 0u;
          const bool bad_m3 = bad_m2 || ((nf & WindowTier1Scratch::kNfM3) != 0u);
          const bool bad_m4 = bad_m2 || ((nf & WindowTier1Scratch::kNfM4) != 0u);
          if (!bad_m2) {
            const double m2 = sc.M2[i] * inv_n;
            const double v_reg = m2 + kEps2;
            const double sig = std::sqrt(v_reg);
            w_out[ns_eff + i] = sig;
            if (!bad_m3) {
              w_out[2 * ns_eff + i] = (sc.M3[i] * inv_n) / (v_reg * sig);
            }
            if (!bad_m4) {
              w_out[3 * ns_eff + i] =
                  (sc.M4[i] * inv_n) / (v_reg * v_reg) - 3.0;
            }
          }
        }
      }
      if (!bad_x) {
        if (!bad_ssq) {
          w_out[4 * ns_eff + i] = std::log(sc.sq[i] * inv_n + kEps2);
        } else if (sc.scaled_sq[i] > 0.0 && sc.scale[i] > 0.0) {
          w_out[4 * ns_eff + i] =
              std::log(sc.scaled_sq[i] * inv_n) + 2.0 * std::log(sc.scale[i]);
        }
      }
    }
  } else if (name == "moments") {
    for (size_t i = 0; i < ns_eff; ++i) {
      const uint16_t nf = sc.nf[i];
      const bool bad_x = (nf & WindowTier1Scratch::kNfInput) != 0u;
      const bool bad_mean = bad_x || ((nf & WindowTier1Scratch::kNfMean) != 0u);
      const bool bad_m2 = bad_mean || ((nf & WindowTier1Scratch::kNfM2) != 0u);
      const bool bad_m3 = bad_m2 || ((nf & WindowTier1Scratch::kNfM3) != 0u);
      const bool bad_m4 = bad_m2 || ((nf & WindowTier1Scratch::kNfM4) != 0u);
      if (bad_mean) continue;
      w_out[i] = 1.0;
      if (params.order >= 1) w_out[ns_eff + i] = 0.0;
      if (params.order >= 2 && !bad_m2) w_out[2 * ns_eff + i] = sc.M2[i] * inv_n;
      if (params.order >= 3 && !bad_m3) w_out[3 * ns_eff + i] = sc.M3[i] * inv_n;
      if (params.order >= 4 && !bad_m4) w_out[4 * ns_eff + i] = sc.M4[i] * inv_n;
    }
  } else if (name == "skewness" && T_w > 1) {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] &
           (WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfMean)) != 0u) {
        continue;
      }
      const double d_max = sc.dev_scale[i];
      const double sm2 = sc.sM2[i] * inv_n;
      if (!(d_max > 0.0) || !(sm2 > 0.0)) continue;
      const double sd_s = d_max * std::sqrt(sm2);
      if (sd_s > kSciPyRes * std::fabs(sc.mu_s[i])) {
        w_out[i] = (sc.sM3[i] * inv_n) / (sm2 * std::sqrt(sm2));
      }
    }
  } else if (name == "kurtosis" && T_w > 1) {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] &
           (WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfMean)) != 0u) {
        continue;
      }
      const double d_max = sc.dev_scale[i];
      const double sm2 = sc.sM2[i] * inv_n;
      if (!(d_max > 0.0) || !(sm2 > 0.0)) continue;
      const double sd_s = d_max * std::sqrt(sm2);
      if (sd_s > kSciPyRes * std::fabs(sc.mu_s[i])) {
        w_out[i] = (sc.sM4[i] * inv_n) / (sm2 * sm2) - 3.0;
      }
    }
  }
}

void write_tier1_stats_output(const std::string &name,
                              const WindowTier1Scratch &sc, size_t ns_eff,
                              double inv_n, double *w_out) {
  constexpr uint16_t kBadMean =
      WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfMean;
  constexpr uint16_t kBadM2 = kBadMean | WindowTier1Scratch::kNfM2;
  if (name == "mean" || name == "auc") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & kBadMean) == 0u) w_out[i] = sc.mean[i];
  } else if (name == "var") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & kBadM2) == 0u) w_out[i] = sc.M2[i] * inv_n;
  } else if (name == "std") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] & kBadMean) == 0u) {
        const double v = sc.scale[i] * sc.dev_scale[i] *
                         std::sqrt(std::max(0.0, sc.sM2[i] * inv_n));
        if (std::isfinite(v)) w_out[i] = v;
      }
    }
  } else if (name == "min") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & WindowTier1Scratch::kNfInput) == 0u) w_out[i] = sc.min[i];
  } else if (name == "max") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & WindowTier1Scratch::kNfInput) == 0u) w_out[i] = sc.max[i];
  } else if (name == "burstiness") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] & kBadMean) == 0u) {
        const double mu_s = sc.mu_s[i];
        const double sig_s = sc.dev_scale[i] *
                             std::sqrt(std::max(0.0, sc.sM2[i] * inv_n));
        const double den = mu_s + sig_s;
        w_out[i] = (den == 0.0) ? 0.0 : (sig_s - mu_s) / den;
      }
    }
  }
}

void write_tier1_energy_output(const std::string &name,
                               const WindowTier1Scratch &sc, size_t ns_eff,
                               double inv_n, double *w_out) {
  constexpr uint16_t kBadSsq =
      WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfSsq;
  constexpr uint16_t kBadTrapz =
      WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfTrapz;
  constexpr uint16_t kBadCentroid =
      WindowTier1Scratch::kNfInput | WindowTier1Scratch::kNfAbs |
      WindowTier1Scratch::kNfTx;
  if (name == "rms") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] & WindowTier1Scratch::kNfInput) == 0u) {
        const double v = sc.scale[i] *
                         std::sqrt(std::max(0.0, sc.scaled_sq[i] * inv_n));
        if (std::isfinite(v)) w_out[i] = v;
      }
    }
  } else if (name == "abs_energy") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & kBadSsq) == 0u) w_out[i] = sc.sq[i];
  } else if (name == "average_power") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & kBadSsq) == 0u) w_out[i] = sc.sq[i] * inv_n;
  } else if (name == "log_power") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] & kBadSsq) == 0u) {
        w_out[i] = std::log(sc.sq[i] * inv_n + 1e-12);
      } else if ((sc.nf[i] & WindowTier1Scratch::kNfInput) == 0u &&
                 sc.scaled_sq[i] > 0.0 && sc.scale[i] > 0.0) {
        w_out[i] =
            std::log(sc.scaled_sq[i] * inv_n) + 2.0 * std::log(sc.scale[i]);
      }
    }
  } else if (name == "auc_trapz") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & kBadTrapz) == 0u) w_out[i] = sc.trapz[i];
  } else if (name == "zero_crossing") {
    for (size_t i = 0; i < ns_eff; ++i)
      if ((sc.nf[i] & WindowTier1Scratch::kNfInput) == 0u) w_out[i] = sc.zc[i];
  } else if (name == "centroid" || name == "temporal_centroid") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if ((sc.nf[i] & kBadCentroid) == 0u) {
        const double sabs = sc.abs[i];
        w_out[i] = (sabs == 0.0) ? 0.0 : (sc.tx[i] / sabs);
      }
    }
  }
}

void write_tier1_feature_output(const std::string &name,
                                const WindowTier1Scratch &sc, size_t ns_eff,
                                int T_w, const FeatureParams &params,
                                double *w_out) {
  if (ns_eff == 0u) return;
  const double inv_n = 1.0 / static_cast<double>(T_w);
  if (name == "temporal_moments" || name == "moments" ||
      name == "skewness" || name == "kurtosis") {
    write_tier1_moments_output(name, sc, ns_eff, inv_n, T_w, params, w_out);
  } else if (name == "mean" || name == "auc" || name == "var" ||
             name == "std" || name == "min" || name == "max" ||
             name == "burstiness") {
    write_tier1_stats_output(name, sc, ns_eff, inv_n, w_out);
  } else {
    write_tier1_energy_output(name, sc, ns_eff, inv_n, w_out);
  }
}

void write_peak_feature_output(const std::string &name,
                               const WindowPeakScratch &pk, size_t ns_eff,
                               double *w_out) {
  if (name == "n_peaks") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if (!pk.nf[i]) w_out[i] = static_cast<double>(pk.count[i]);
    }
  } else if (name == "first_peak_time") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if (!pk.nf[i] && pk.count[i] >= 1) w_out[i] = pk.first[i];
    }
  } else if (name == "mean_ibi") {
    for (size_t i = 0; i < ns_eff; ++i) {
      if (!pk.nf[i] && pk.count[i] >= 2) {
        w_out[i] =
            (pk.last[i] - pk.first[i]) / static_cast<double>(pk.count[i] - 1);
      }
    }
  }
}

void write_fc_feature_output(const std::string &name,
                             const std::vector<double> &all_fc_tril,
                             int n_outer, int n_sp_eff, int n_modes, size_t ng,
                             size_t n_pairs_eff, const FeatureParams &params,
                             double *w_out) {
  if (n_pairs_eff == 0u) return;
  if (name == "fc_tril") {
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        const double *src = all_fc_tril.data() + g * n_pairs_eff;
        for (size_t p = 0; p < n_pairs_eff; ++p) {
          w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = src[p];
        }
      }
    }
  } else if (name == "fc_fisher_z") {
    std::vector<double> z_tmp(n_pairs_eff);
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        fc_tril_to_fisher_z(all_fc_tril.data() + g * n_pairs_eff, n_pairs_eff,
                            z_tmp.data(), params.fc_shrinkage);
        for (size_t p = 0; p < n_pairs_eff; ++p) {
          w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = z_tmp[p];
        }
      }
    }
  } else if (name == "fc_eigenspectrum") {
    if (n_sp_eff < 2) return;
    std::vector<double> eig_tmp(static_cast<size_t>(n_sp_eff));
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        fc_tril_to_eigenspectrum(n_sp_eff, all_fc_tril.data() + g * n_pairs_eff,
                                 eig_tmp.data());
        for (int i = 0; i < n_sp_eff; ++i) {
          w_out[(static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                 static_cast<size_t>(i)) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = eig_tmp[static_cast<size_t>(i)];
        }
      }
    }
  } else if (name == "fc_summary") {
    for (size_t g = 0; g < ng; ++g) {
      double sum5[5];
      fc_tril_to_summary(n_sp_eff, all_fc_tril.data() + g * n_pairs_eff, sum5);
      for (int c = 0; c < 5; ++c) {
        w_out[static_cast<size_t>(c) * ng + g] = sum5[c];
      }
    }
  } else if (name == "fc_sc_corr") {
    for (size_t g = 0; g < ng; ++g) {
      w_out[g] = fc_tril_sc_corr(n_sp_eff, all_fc_tril.data() + g * n_pairs_eff,
                                 params.sc_tril);
    }
  }
}

void write_order_feature_output(const std::string &name,
                                const OrderStatsResult &ord_res, size_t ns_eff,
                                double *w_out) {
  if (ns_eff == 0u) return;
  if (name == "median") {
    std::memcpy(w_out, ord_res.median.data(), ns_eff * sizeof(double));
  } else if (name == "mad") {
    std::memcpy(w_out, ord_res.mad.data(), ns_eff * sizeof(double));
  } else if (name == "median_abs_dev") {
    std::memcpy(w_out, ord_res.median_abs_dev.data(), ns_eff * sizeof(double));
  } else if (name == "iqr") {
    std::memcpy(w_out, ord_res.iqr.data(), ns_eff * sizeof(double));
  } else if (name == "entropy") {
    std::memcpy(w_out, ord_res.entropy.data(), ns_eff * sizeof(double));
  }
}

void write_welch_band_selected(const std::string &name,
                               const WelchPsdResult &welch_res,
                               const std::vector<int> &sel_w, size_t ns_eff,
                               const FeatureParams &params, double *w_out) {
  if (sel_w.empty()) return;
  const int nf = welch_res.n_freq;
  if (name == "welch_psd") {
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
      if (!check_psd_row_finite(p, nf)) continue;
      for (size_t ci = 0; ci < sel_w.size(); ++ci) {
        const double pv = p[static_cast<size_t>(sel_w[ci])];
        w_out[ci * ns_eff + s] = params.welch_log ? std::log(pv + 1e-12) : pv;
      }
    }
  } else if (name == "spectral_centroid") {
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
      if (!check_psd_row_finite(p, nf)) continue;
      double max_full_p = 0.0;
      for (int k = 0; k < nf; ++k) max_full_p = std::max(max_full_p, p[k]);
      double total = 0.0, fsum = 0.0;
      for (int k : sel_w) {
        const double pk = p[static_cast<size_t>(k)];
        total += pk;
        fsum += welch_res.freqs[static_cast<size_t>(k)] * pk;
      }
      if (!std::isfinite(total) || !std::isfinite(fsum)) continue;
      // Guard zero-power and FFT-rounding-leakage-only flat bands relative to full-spectrum peak.
      const double flat_floor = max_full_p * 1e-24;
      const double val = (total <= flat_floor) ? 0.0 : (fsum / total);
      if (std::isfinite(val)) w_out[s] = val;
    }
  } else if (name == "soft_peak_freq") {
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
      if (!check_psd_row_finite(p, nf)) continue;
      double max_p = p[static_cast<size_t>(sel_w[0])];
      for (size_t ci = 1; ci < sel_w.size(); ++ci) {
        max_p = std::max(max_p, p[static_cast<size_t>(sel_w[ci])]);
      }
      // Normalize in log-power space with a peak-relative floor so micro-scale
      // spectra (e.g., 1e-8..1.0 sines at temp=1.0) stay scale-invariant and
      // never collapse to the band midpoint.
      const double log_floor =
          std::max(max_p * 1e-12, std::numeric_limits<double>::min());
      const double log_max = std::log(std::max(max_p, 0.0) + log_floor);
      double w_sum = 0.0, f_sum = 0.0;
      for (int k : sel_w) {
        const double pk = std::max(p[static_cast<size_t>(k)], 0.0);
        const double lp = std::log(pk + log_floor);
        const double wk = std::exp((lp - log_max) / params.soft_peak_temp);
        w_sum += wk;
        f_sum += wk * welch_res.freqs[static_cast<size_t>(k)];
      }
      if (w_sum > 0.0 && std::isfinite(f_sum)) w_out[s] = f_sum / w_sum;
    }
  }
}

void write_welch_spectrum_stats_output(const WelchPsdResult &welch_res,
                                       const std::vector<int> &sel_w,
                                       size_t ns_eff, double *w_out) {
  if (sel_w.empty()) return;
  const int nf = welch_res.n_freq;
  for (size_t s = 0; s < ns_eff; ++s) {
    const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
    if (!check_psd_row_finite(p, nf)) continue;
    double total = 0.0, fsum = 0.0;
    int peak_k = sel_w[0];
    double peak_v = p[static_cast<size_t>(peak_k)];
    for (int k : sel_w) {
      const double pk = p[static_cast<size_t>(k)];
      total += pk;
      fsum += welch_res.freqs[static_cast<size_t>(k)] * pk;
      if (pk > peak_v) {
        peak_v = pk;
        peak_k = k;
      }
    }
    if (!std::isfinite(total) || !std::isfinite(fsum)) continue;
    const double denom = (total == 0.0) ? 1.0 : total;
    const double mean_f = fsum / denom;
    if (!std::isfinite(mean_f)) continue;
    w_out[s] = mean_f;
    w_out[ns_eff + s] = welch_res.freqs[static_cast<size_t>(peak_k)];
    w_out[2 * ns_eff + s] = total;
  }
}

void write_welch_spectrum_moments_output(const WelchPsdResult &welch_res,
                                         const std::vector<int> &sel_w,
                                         size_t ns_eff, int order,
                                         double *w_out) {
  if (sel_w.empty()) return;
  const int nf = welch_res.n_freq;
  const size_t n_sel = sel_w.size();
  std::vector<double> fpow(n_sel, 1.0);
  std::vector<double> mom_tmp(static_cast<size_t>(order + 1), quiet_nan());
  for (size_t s = 0; s < ns_eff; ++s) {
    const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
    if (!check_psd_row_finite(p, nf)) continue;
    double total = 0.0;
    for (int k : sel_w) total += p[static_cast<size_t>(k)];
    if (!std::isfinite(total)) continue;
    mom_tmp[0] = total;
    const double denom = (total == 0.0) ? 1.0 : total;
    std::fill(fpow.begin(), fpow.end(), 1.0);
    bool moms_ok = true;
    for (int m = 1; m <= order; ++m) {
      double acc = 0.0;
      for (size_t ci = 0; ci < n_sel; ++ci) {
        const size_t k = static_cast<size_t>(sel_w[ci]);
        fpow[ci] *= welch_res.freqs[k];
        acc += fpow[ci] * p[k];
      }
      const double val = acc / denom;
      if (!std::isfinite(val)) {
        moms_ok = false;
        break;
      }
      mom_tmp[static_cast<size_t>(m)] = val;
    }
    if (!moms_ok) continue;
    for (int m = 0; m <= order; ++m) {
      w_out[static_cast<size_t>(m) * ns_eff + s] =
          mom_tmp[static_cast<size_t>(m)];
    }
  }
}

void write_welch_feature_output(const std::string &name,
                                const WelchPsdResult &welch_res,
                                const std::vector<int> &sel_w, size_t ns_eff,
                                int max_welch_nfreq,
                                const FeatureParams &params, double *w_out) {
  const int nf = welch_res.n_freq;
  if (nf <= 0 || ns_eff == 0u) return;

  if (name == "psd_raw") {
    const int copy_nf = std::min(nf, max_welch_nfreq);
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
      if (!check_psd_row_finite(p, nf)) continue;
      std::memcpy(w_out + s * static_cast<size_t>(max_welch_nfreq), p,
                  static_cast<size_t>(copy_nf) * sizeof(double));
    }
  } else if (name == "welch_psd" || name == "spectral_centroid" ||
             name == "soft_peak_freq") {
    write_welch_band_selected(name, welch_res, sel_w, ns_eff, params, w_out);
  } else if (name == "spectrum_stats") {
    write_welch_spectrum_stats_output(welch_res, sel_w, ns_eff, w_out);
  } else if (name == "spectrum_auc") {
    if (params.has_band &&
        (!std::isfinite(params.lo) || !std::isfinite(params.hi) ||
         params.lo > params.hi)) {
      return;
    }
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
      if (!check_psd_row_finite(p, nf)) continue;
      double total = 0.0;
      size_t n_matched = 0u;
      for (int k = 0; k < nf; ++k) {
        const double fk = welch_res.freqs[static_cast<size_t>(k)];
        if (!params.has_band ||
            (fk >= params.lo - 1e-12 && fk <= params.hi + 1e-12)) {
          total += p[k];
          ++n_matched;
        }
      }
      if (n_matched > 0u && std::isfinite(total)) w_out[s] = total;
    }
  } else if (name == "spectrum_moments") {
    write_welch_spectrum_moments_output(welch_res, sel_w, ns_eff, params.order,
                                        w_out);
  }
}

void write_coherence_feature_output(const std::string &name,
                                    const std::vector<double> &all_coh_grp,
                                    int n_outer, int n_modes, size_t ng,
                                    size_t n_pairs_eff, size_t n_sel_w,
                                    double *w_out) {
  if (n_pairs_eff == 0u || n_sel_w == 0u || all_coh_grp.empty()) return;
  if (name == "spectral_coherence") {
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        const double *src = all_coh_grp.data() + g * (n_sel_w * n_pairs_eff);
        for (size_t ci = 0; ci < n_sel_w; ++ci) {
          for (size_t p = 0; p < n_pairs_eff; ++p) {
            w_out[ci * (ng * n_pairs_eff) +
                  (static_cast<size_t>(o) * n_pairs_eff + p) *
                      static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m)] = src[ci * n_pairs_eff + p];
          }
        }
      }
    }
  } else if (name == "band_coherence") {
    const double inv_sel = 1.0 / static_cast<double>(n_sel_w);
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        const double *src = all_coh_grp.data() + g * (n_sel_w * n_pairs_eff);
        for (size_t p = 0; p < n_pairs_eff; ++p) {
          bool ok = true;
          double acc = 0.0;
          for (size_t ci = 0; ci < n_sel_w; ++ci) {
            const double v = src[ci * n_pairs_eff + p];
            if (!std::isfinite(v)) {
              ok = false;
              break;
            }
            acc += v;
          }
          if (ok) {
            w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                      static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m)] = acc * inv_sel;
          }
        }
      }
    }
  }
}

void write_fcd_kuramoto_stft_output(
    const std::string &name, const double *wptr, int n_outer, int n_sp_eff,
    int n_modes, int T_w, size_t ng, size_t ns_eff, const FeatureParams &params,
    ArbitraryRealDftPlan &kura_plan, StftPlan &stft_plan, int stft_n_f_tok,
    int d_tok, std::vector<double> &group_traces, double *w_out) {
  if (name == "fcd_summary") {
    if (n_sp_eff < 3 || T_w < params.fcd_win_samples) return;
    group_traces.resize(static_cast<size_t>(n_sp_eff) *
                        static_cast<size_t>(T_w));
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        gather_group_traces(wptr, o, m, n_sp_eff, n_modes, T_w,
                            group_traces.data());
        double sum5[5];
        compute_fcd_summary_group(group_traces.data(), n_sp_eff, T_w,
                                  params.fcd_win_samples,
                                  params.fcd_step_samples, sum5);
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        for (int c = 0; c < 5; ++c) w_out[static_cast<size_t>(c) * ng + g] = sum5[c];
      }
    }
  } else if (name == "kuramoto_sync") {
    if (n_sp_eff < 2 || T_w < 2) return;
    group_traces.resize(static_cast<size_t>(n_sp_eff) *
                        static_cast<size_t>(T_w));
    for (int o = 0; o < n_outer; ++o) {
      for (int m = 0; m < n_modes; ++m) {
        gather_group_traces(wptr, o, m, n_sp_eff, n_modes, T_w,
                            group_traces.data());
        double out2[2];
        compute_kuramoto_group(group_traces.data(), n_sp_eff, T_w, kura_plan,
                               out2);
        const size_t g = static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        w_out[g] = out2[0];
        w_out[ng + g] = out2[1];
      }
    }
  } else if (name == "stft_tokens") {
    const int n_tok_w = stft_plan.num_tokens(T_w);
    if (n_tok_w <= 0 || d_tok <= 0) return;
    for (size_t s = 0; s < ns_eff; ++s) {
      const double *row = wptr + s * static_cast<size_t>(T_w);
      bool all_fin = true;
      for (int t = 0; t < T_w; ++t) {
        if (!std::isfinite(row[t])) {
          all_fin = false;
          break;
        }
      }
      if (!all_fin) continue;
      stft_plan.compute_series(row, T_w,
                               w_out + s * static_cast<size_t>(stft_n_f_tok),
                               static_cast<size_t>(d_tok));
    }
  }
}

}  // namespace

BatchFeaturePlan prepare_batch_feature_plan(
    int n_outer, int n_space, int n_modes, int n_time,
    const std::vector<std::string> &raw_names, const FeatureParams &params,
    const double *times_ms, std::vector<size_t> &win_strides,
    std::vector<BatchFeatureOutput> &outs) {
  BatchFeaturePlan plan;
  plan.names.reserve(raw_names.size());
  for (const auto &raw_name : raw_names) {
    plan.names.push_back(
        tvb::ir::FeatureRegistry::instance().canonicalize(raw_name));
  }
  if (n_outer < 0 || n_space < 0 || n_modes <= 0 || n_time < 0) {
    throw std::invalid_argument(
        "compute_batch_features_nd: invalid dimensions");
  }
  if (params.order < 0) {
    throw std::invalid_argument(
        "compute_batch_features_nd: order must be >= 0");
  }
  validate_feature_params(params, n_space);

  plan.n_outer = n_outer;
  plan.n_space = n_space;
  plan.n_modes = n_modes;
  plan.n_sp_eff = effective_spatial_count(params, n_space);
  plan.n_pairs_eff = pair_count_tril(plan.n_sp_eff);

  validate_and_classify_features(params, plan.n_pairs_eff, plan);
  if ((plan.need_fc || plan.need_coh || plan.need_fcd) &&
      plan.n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_batch_features_nd: n_pairs_eff exceeds INT_MAX");
  }

  plan.has_windows = !params.windows_ms.empty();
  plan.n_win =
      plan.has_windows ? static_cast<int>(params.windows_ms.size()) : 1;
  plan.ns_eff = checked_mul(
      checked_mul(static_cast<size_t>(n_outer),
                  static_cast<size_t>(plan.n_sp_eff),
                  "compute_batch_features_nd: ns_eff"),
      static_cast<size_t>(n_modes), "compute_batch_features_nd: ns_eff");
  plan.ng = checked_mul(static_cast<size_t>(n_outer),
                        static_cast<size_t>(n_modes),
                        "compute_batch_features_nd: ng");

  build_window_indices(n_time, params, times_ms, plan);
  init_spectral_and_stft_plans(params, plan);
  allocate_batch_feature_outputs(plan, params, win_strides, outs);
  return plan;
}

void compute_window_features(BatchFeaturePlan &plan, int w, const double *wptr,
                             const FeatureParams &params,
                             const std::vector<size_t> &win_strides,
                             std::vector<BatchFeatureOutput> &outs) {
  const auto &widx = plan.win_indices[static_cast<size_t>(w)];
  const auto &wtms = plan.win_times[static_cast<size_t>(w)];
  const int T_w = static_cast<int>(widx.size());
  if (T_w == 0) return;

  const double dt_samp =
      (std::isfinite(params.fs) && params.fs > 0.0) ? (1.0 / params.fs) : 1.0;
  const double half_dt = 0.5 * dt_samp;

  WindowTier1Scratch t1;
  if (plan.need_t1 && plan.ns_eff > 0u) {
    compute_window_tier1_moments(wptr, plan.ns_eff, T_w, half_dt, t1);
  }

  WindowPeakScratch pk;
  if (plan.need_peaks && plan.ns_eff > 0u) {
    compute_window_peaks(wptr, wtms, plan.ns_eff, T_w, params, pk);
  }

  std::vector<double> group_traces;
  std::vector<double> all_fc_tril;
  if (plan.need_fc && plan.ng > 0u && plan.n_pairs_eff > 0u) {
    compute_window_fc_tril(wptr, plan.n_outer, plan.n_sp_eff, plan.n_modes, T_w,
                           plan.ng, plan.n_pairs_eff, group_traces,
                           all_fc_tril);
  }

  OrderStatsResult ord_res;
  if (plan.order_mask != 0u && plan.ns_eff > 0u) {
    ord_res = compute_order_stats(wptr, static_cast<int>(plan.ns_eff), T_w,
                                  params.bins, plan.order_mask);
  }

  WelchPsdResult welch_res;
  if (plan.need_welch_psd && plan.ns_eff > 0u) {
    welch_res = compute_welch_psd(wptr, static_cast<int>(plan.ns_eff), T_w,
                                  params.fs, params.welch_nperseg,
                                  params.welch_noverlap, plan.max_welch_nfft);
  }

  const auto &sel_w = plan.win_welch_sel[static_cast<size_t>(w)];
  std::vector<double> all_coh_grp;
  if (plan.need_coh && plan.n_sp_eff >= 2 && plan.n_pairs_eff > 0u &&
      !sel_w.empty()) {
    compute_window_welch_coherence(wptr, plan.n_outer, plan.n_sp_eff,
                                   plan.n_modes, T_w, plan.ng, plan.n_pairs_eff,
                                   params, sel_w, plan.max_welch_nfft,
                                   group_traces, all_coh_grp);
  }

  ArbitraryRealDftPlan kura_plan;
  if (plan.need_kura && T_w >= 2 && plan.n_sp_eff >= 2) {
    kura_plan.init(T_w);
  }

  for (size_t fi = 0; fi < plan.names.size(); ++fi) {
    const std::string &name = plan.names[fi];
    double *w_out =
        outs[fi].data.data() + static_cast<size_t>(w) * win_strides[fi];
    if (name == "temporal_moments" || name == "moments" ||
        OnlineFeatureAccum<1>::is_online_feature(name)) {
      write_tier1_feature_output(name, t1, plan.ns_eff, T_w, params, w_out);
    } else if (is_peak_feature(name)) {
      write_peak_feature_output(name, pk, plan.ns_eff, w_out);
    } else if (is_fc_feature(name)) {
      write_fc_feature_output(name, all_fc_tril, plan.n_outer, plan.n_sp_eff,
                              plan.n_modes, plan.ng, plan.n_pairs_eff, params,
                              w_out);
    } else if (is_order_feature(name)) {
      write_order_feature_output(name, ord_res, plan.ns_eff, w_out);
    } else if (is_welch_feature(name)) {
      write_welch_feature_output(name, welch_res, sel_w, plan.ns_eff,
                                 plan.max_welch_nfreq, params, w_out);
    } else if (is_coherence_feature(name)) {
      write_coherence_feature_output(name, all_coh_grp, plan.n_outer,
                                     plan.n_modes, plan.ng, plan.n_pairs_eff,
                                     sel_w.size(), w_out);
    } else {
      write_fcd_kuramoto_stft_output(
          name, wptr, plan.n_outer, plan.n_sp_eff, plan.n_modes, T_w, plan.ng,
          plan.ns_eff, params, kura_plan, plan.stft_plan, plan.stft_n_f_tok,
          plan.d_tok, group_traces, w_out);
    }
  }
}

PipelineEntryMeta validate_pipeline_entry(const PipelineBatchEntry &e,
                                          int64_t n_sims) {
  if (e.n_sims != n_sims) {
    throw std::invalid_argument(
        "extract_pipeline_batch: entry n_sims mismatch");
  }
  if (e.n_time < 0 || e.n_voi < 0 || e.n_space < 0 || e.n_modes < 1) {
    throw std::invalid_argument(
        "extract_pipeline_batch: invalid entry dimensions");
  }
  if (e.voi_indices.size() >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "extract_pipeline_batch: voi_indices size exceeds INT_MAX");
  }
  for (int32_t v : e.voi_indices) {
    if (v < 0 || v >= e.n_voi) {
      throw std::out_of_range(
          "extract_pipeline_batch: voi_indices entry out of [0, n_voi) range");
    }
  }
  const int V_eff =
      e.voi_indices.empty() ? e.n_voi : static_cast<int>(e.voi_indices.size());
  if (e.data_f64 != nullptr && e.data_f32 != nullptr) {
    throw std::invalid_argument(
        "extract_pipeline_batch: specify at most one of data_f64 or data_f32");
  }
  if (n_sims > 0 && V_eff > 0 && e.n_time > 0 && e.n_space > 0 &&
      (e.data_f64 != nullptr) == (e.data_f32 != nullptr)) {
    throw std::invalid_argument(
        "extract_pipeline_batch: non-empty entry requires exactly one of "
        "data_f64 or data_f32");
  }

  PipelineEntryMeta meta;
  meta.V_eff = V_eff;
  meta.sm = checked_mul(static_cast<size_t>(e.n_space),
                        static_cast<size_t>(e.n_modes),
                        "extract_pipeline_batch: sm");
  meta.vsm = checked_mul(static_cast<size_t>(e.n_voi), meta.sm,
                         "extract_pipeline_batch: vsm");
  meta.row_stride = checked_mul(static_cast<size_t>(e.n_time), meta.vsm,
                                "extract_pipeline_batch: row_stride");
  meta.work_elems = checked_mul(
      static_cast<size_t>(V_eff),
      checked_mul(meta.sm, static_cast<size_t>(e.n_time),
                  "extract_pipeline_batch: sm*n_time"),
      "extract_pipeline_batch: work_elems");
  const size_t n_sims_sz =
      checked_i64_to_size(n_sims, "extract_pipeline_batch: n_sims");
  if (n_sims > 0 && (e.data_f64 != nullptr || e.data_f32 != nullptr)) {
    (void)checked_mul(n_sims_sz, meta.row_stride,
                      "extract_pipeline_batch: total input elems");
  }
  if (n_sims > 0 && !e.times_shared && e.times_ms != nullptr) {
    (void)checked_mul(n_sims_sz, static_cast<size_t>(e.n_time),
                      "extract_pipeline_batch: total times_ms elems");
  }

  if (!e.check_only_finiteness) {
    if (e.feature_names.empty()) {
      throw std::invalid_argument(
          "extract_pipeline_batch: feature_names must not be empty");
    }
    if (e.params.order < 0) {
      throw std::invalid_argument(
          "extract_pipeline_batch: order must be >= 0");
    }
    validate_feature_params(e.params, e.n_space);
    const int n_sp_eff = effective_spatial_count(e.params, e.n_space);
    const size_t n_pairs_eff = pair_count_tril(n_sp_eff);
    bool need_pairs = false;
    for (const auto &raw_name : e.feature_names) {
      const std::string name =
          tvb::ir::FeatureRegistry::instance().canonicalize(raw_name);
      if (is_fc_feature(name) || is_coherence_feature(name) ||
          name == "fcd_summary") {
        need_pairs = true;
      }
      if (!is_known_feature(name)) {
        throw std::invalid_argument(
            "extract_pipeline_batch: unknown feature '" + raw_name + "'");
      }
      if (name == "moments" && e.params.order > 4) {
        throw std::invalid_argument(
            "extract_pipeline_batch: moments order must be <= 4");
      }
      if (name == "spectrum_moments" && e.params.order > 64) {
        throw std::invalid_argument(
            "extract_pipeline_batch: spectrum_moments order must be <= 64");
      }
      if (name == "entropy" && e.params.bins <= 0) {
        throw std::invalid_argument(
            "extract_pipeline_batch: entropy bins must be > 0");
      }
      if ((is_welch_feature(name) || is_coherence_feature(name) ||
           name == "stft_tokens") &&
          (!(e.params.fs > 0.0) || !std::isfinite(e.params.fs))) {
        throw std::invalid_argument(
            "extract_pipeline_batch: spectral/stft features require fs > 0");
      }
      if (name == "fc_sc_corr" && !e.params.sc_tril.empty() &&
          n_pairs_eff > 0u && e.params.sc_tril.size() != n_pairs_eff) {
        throw std::invalid_argument(
            "extract_pipeline_batch: sc_tril size does not match "
            "n_space * (n_space - 1) / 2");
      }
    }
    if (need_pairs &&
        n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "extract_pipeline_batch: n_pairs_eff exceeds INT_MAX");
    }
  }
  return meta;
}

bool check_entry_row_finiteness(const PipelineBatchEntry &e,
                                const PipelineEntryMeta &meta,
                                int64_t row_idx) {
  if (meta.V_eff <= 0 || e.n_time <= 0 || meta.sm == 0u) return true;
  const size_t offset = static_cast<size_t>(row_idx) * meta.row_stride;
  if (e.data_f64 != nullptr) {
    return check_row_finiteness_typed<double>(e.data_f64 + offset, e, meta);
  }
  return check_row_finiteness_typed<float>(e.data_f32 + offset, e, meta);
}

bool transpose_entry_row_to_4d(const PipelineBatchEntry &e,
                               const PipelineEntryMeta &meta, int64_t row_idx,
                               std::vector<double> &work_4d) {
  work_4d.resize(meta.work_elems);
  if (meta.work_elems == 0u) return true;
  const size_t offset = static_cast<size_t>(row_idx) * meta.row_stride;
  if (e.data_f64 != nullptr) {
    return transpose_row_typed<double>(e.data_f64 + offset, e, meta,
                                       work_4d.data());
  }
  return transpose_row_typed<float>(e.data_f32 + offset, e, meta,
                                    work_4d.data());
}

std::vector<BatchFeatureOutput> compute_pipeline_entry_row(
    const PipelineBatchEntry &e, const PipelineEntryMeta &meta, int64_t row_idx,
    std::vector<double> &work_4d, bool &row_finite) {
  if (e.check_only_finiteness) {
    if (!check_entry_row_finiteness(e, meta, row_idx)) {
      row_finite = false;
    }
    return {};
  }
  if (!transpose_entry_row_to_4d(e, meta, row_idx, work_4d)) {
    row_finite = false;
  }
  const double *row_t = entry_row_times_ptr(e, row_idx);
  if (!e.times_shared && !e.params.fs_explicit && row_t != nullptr &&
      e.n_time >= 2) {
    FeatureParams row_params = e.params;
    row_params.fs = infer_fs_hz_from_times_ms_vec(
        row_t, static_cast<size_t>(e.n_time), row_params.fs);
    return compute_batch_features_nd<double>(
        work_4d.empty() ? nullptr : work_4d.data(), meta.V_eff, e.n_space,
        e.n_modes, e.n_time, e.feature_names, row_params, row_t);
  }
  return compute_batch_features_nd<double>(
      work_4d.empty() ? nullptr : work_4d.data(), meta.V_eff, e.n_space,
      e.n_modes, e.n_time, e.feature_names, e.params, row_t);
}

}  // namespace detail

/// @brief Extract requested summary features from float32 time series `(n_series, n_time)`.
std::vector<BatchFeatureOutput> compute_batch_features(
    const float *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names) {
  FeatureParams p;
  p.fs = fs;
  return compute_batch_features<float>(ts, n_series, n_time, names, p);
}

/// @brief Extract requested summary features from float64 time series `(n_series, n_time)`.
std::vector<BatchFeatureOutput> compute_batch_features(
    const double *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names) {
  FeatureParams p;
  p.fs = fs;
  return compute_batch_features<double>(ts, n_series, n_time, names, p);
}

/// @brief Extract requested features across a heterogeneous batch of pipeline entries.
PipelineBatchResult extract_pipeline_batch(
    const std::vector<PipelineBatchEntry> &entries, int64_t n_sims,
    bool has_nan_fill, float nan_fill_value, int n_threads) {
  if (n_sims < 0) {
    throw std::invalid_argument(
        "extract_pipeline_batch: n_sims must be >= 0");
  }
  if (n_threads < 0) {
    throw std::invalid_argument(
        "extract_pipeline_batch: n_threads must be >= 0");
  }

  const size_t n_sims_sz =
      detail::checked_i64_to_size(n_sims, "extract_pipeline_batch: n_sims");

  const size_t n_entries = entries.size();
  std::vector<detail::PipelineEntryMeta> metas;
  metas.reserve(n_entries);
  for (size_t ei = 0; ei < n_entries; ++ei) {
    metas.push_back(detail::validate_pipeline_entry(entries[ei], n_sims));
  }

  PipelineBatchResult out;
  out.n_sims = n_sims;
  out.entry_offsets.assign(n_entries, 0);
  out.entry_dims.assign(n_entries, 0);
  out.entry_feature_widths.resize(n_entries);

  if (n_sims == 0) {
    return out;
  }

  out.sim_finite.assign(n_sims_sz, uint8_t{0});

  std::vector<double> work_4d;
  std::vector<float> row0_buf;
  int64_t running_offset = 0;
  bool row0_finite = true;

  for (size_t ei = 0; ei < n_entries; ++ei) {
    const PipelineBatchEntry &e = entries[ei];
    out.entry_offsets[ei] = running_offset;

    const std::vector<BatchFeatureOutput> bos =
        detail::compute_pipeline_entry_row(e, metas[ei], 0, work_4d,
                                           row0_finite);
    if (e.check_only_finiteness) {
      out.entry_dims[ei] = 0;
      continue;
    }
    if (bos.size() != e.feature_names.size()) {
      throw std::runtime_error(
          "extract_pipeline_batch: unexpected BatchFeatureOutput count");
    }

    int64_t e_dim = 0;
    out.entry_feature_widths[ei].resize(bos.size());
    for (size_t fi = 0; fi < bos.size(); ++fi) {
      const BatchFeatureOutput &bo = bos[fi];
      if (bo.data.size() >
          static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error(
            "extract_pipeline_batch: feature width exceeds INT64_MAX");
      }
      const int64_t w = static_cast<int64_t>(bo.data.size());
      if (running_offset > std::numeric_limits<int64_t>::max() - w) {
        throw std::overflow_error(
            "extract_pipeline_batch: feature_dim exceeds INT64_MAX");
      }
      out.entry_feature_widths[ei][fi] = w;
      e_dim += w;
      running_offset += w;
      const size_t new_row0_sz = detail::checked_i64_to_size(
          running_offset, "extract_pipeline_batch: feature_dim");

      if (bo.is_stft_tokens && !bo.has_windows) {
        if (out.has_stft_token_shape &&
            (out.stft_token_shape.first != bo.n_tokens ||
             out.stft_token_shape.second != bo.d_tok)) {
          throw std::invalid_argument(
              "extract_pipeline_batch: mismatched stft_token_shape across entries");
        }
        out.stft_token_shape = {bo.n_tokens, bo.d_tok};
        out.has_stft_token_shape = true;
      }
      if (w == 1) {
        out.feature_names.push_back(bo.name);
      } else {
        for (int64_t k = 0; k < w; ++k) {
          out.feature_names.push_back(bo.name + "_" + std::to_string(k));
        }
      }
      const size_t prev_sz = row0_buf.size();
      row0_buf.resize(new_row0_sz);
      for (size_t k = 0; k < bo.data.size(); ++k) {
        row0_buf[prev_sz + k] = detail::narrow_double_to_float(bo.data[k]);
      }
    }
    out.entry_dims[ei] = e_dim;
  }

  out.feature_dim = running_offset;
  const size_t feature_dim_sz = detail::checked_i64_to_size(
      out.feature_dim, "extract_pipeline_batch: feature_dim");
  const size_t total_out_elems = detail::checked_mul(
      n_sims_sz, feature_dim_sz, "extract_pipeline_batch: features");
  out.features.resize(total_out_elems);

  if (out.feature_dim > 0) {
    std::memcpy(out.features.data(), row0_buf.data(),
                row0_buf.size() * sizeof(float));
  }
  out.sim_finite[0] = row0_finite ? uint8_t{1} : uint8_t{0};
  if (has_nan_fill && row0_finite && out.feature_dim > 0) {
    detail::apply_nan_fill_row(out.features.data(), out.feature_dim,
                               nan_fill_value);
  }

  if (n_sims <= 1) {
    return out;
  }

  detail::parallel_for_rows_with_work(
      1, n_sims, n_threads, work_4d,
      [&](int64_t i, std::vector<double> &thr_work_4d) {
        float *out_row =
            (out.feature_dim > 0)
                ? (out.features.data() + static_cast<size_t>(i) * feature_dim_sz)
                : nullptr;
        bool row_finite = true;

        for (size_t ei = 0; ei < n_entries; ++ei) {
          const PipelineBatchEntry &e = entries[ei];
          const std::vector<BatchFeatureOutput> bos =
              detail::compute_pipeline_entry_row(e, metas[ei], i, thr_work_4d,
                                                 row_finite);
          if (e.check_only_finiteness) {
            continue;
          }
          const auto &exp_widths = out.entry_feature_widths[ei];
          if (bos.size() != exp_widths.size()) {
            throw std::invalid_argument(
                "Inconsistent feature width across rows");
          }
          int64_t col = out.entry_offsets[ei];
          for (size_t fi = 0; fi < bos.size(); ++fi) {
            const BatchFeatureOutput &bo = bos[fi];
            const int64_t expected_w = exp_widths[fi];
            if (bo.data.size() >
                    static_cast<size_t>(
                        std::numeric_limits<int64_t>::max()) ||
                static_cast<int64_t>(bo.data.size()) != expected_w) {
              throw std::invalid_argument(
                  "Inconsistent feature width across rows");
            }
            if (expected_w > 0) {
              float *dst = out_row + static_cast<size_t>(col);
              for (size_t k = 0; k < bo.data.size(); ++k) {
                dst[k] = detail::narrow_double_to_float(bo.data[k]);
              }
              col += expected_w;
            }
          }
        }

        out.sim_finite[static_cast<size_t>(i)] =
            row_finite ? uint8_t{1} : uint8_t{0};
        if (has_nan_fill && row_finite && out.feature_dim > 0) {
          detail::apply_nan_fill_row(out_row, out.feature_dim, nan_fill_value);
        }
      });

  return out;
}

}  // namespace tvb
