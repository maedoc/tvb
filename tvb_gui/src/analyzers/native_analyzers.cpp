// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#include "native_analyzers.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <limits>
#include <numeric>

#include <tvb/core/tvb_linalg.hpp>
#include <tvb/sim/tvb_features.hpp>

namespace tvb_gui {
namespace analyzers {

namespace {

constexpr double kPi = 3.14159265358979323846;

double sample_rate_hz(const TimeSeriesData& ts) {
  const double sp = (std::isfinite(ts.sample_period) && ts.sample_period > 0.0)
                        ? ts.sample_period
                        : 1.0;
  std::string unit = ts.sample_period_unit;
  for (char& c : unit) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (unit == "s" || unit == "sec" || unit == "second" || unit == "seconds") {
    return 1.0 / std::max(1e-9, sp);
  }
  return 1000.0 / std::max(1e-6, sp);
}

// Extract [C x T] series slice for selected (voi, mode)
void extract_channels_by_time(const TimeSeriesData& ts, int voi, int mode,
                              std::vector<double>& out_ct,
                              int64_t& out_c, int64_t& out_t) {
  const int64_t T = std::max<int64_t>(0, ts.shape[0]);
  const int64_t V = std::max<int64_t>(1, ts.shape[1]);
  const int64_t C = std::max<int64_t>(1, ts.shape[2]);
  const int64_t M = std::max<int64_t>(1, ts.shape[3]);
  const int64_t v = std::clamp<int64_t>(voi, 0, V - 1);
  const int64_t m = std::clamp<int64_t>(mode, 0, M - 1);
  out_c = C;
  out_t = T;
  out_ct.assign(static_cast<size_t>(C * T), 0.0);
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t c = 0; c < C; ++c) {
      const size_t idx = static_cast<size_t>((((t * V + v) * C + c) * M) + m);
      if (idx < ts.data.size()) {
        const double val = static_cast<double>(ts.data[idx]);
        out_ct[static_cast<size_t>(c * T + t)] = std::isfinite(val) ? val : 0.0;
      }
    }
  }
}

void compute_corr_window(const double* ct, int64_t C, int64_t T_total,
                         int64_t t0, int64_t tlen, std::vector<double>& out_cc) {
  out_cc.assign(static_cast<size_t>(C * C), 0.0);
  if (tlen <= 1 || C <= 0) return;
  std::vector<double> mean(static_cast<size_t>(C), 0.0);
  std::vector<double> stdv(static_cast<size_t>(C), 0.0);

  for (int64_t c = 0; c < C; ++c) {
    const double* row = ct + static_cast<size_t>(c * T_total + t0);
    double s = 0.0;
    for (int64_t t = 0; t < tlen; ++t) s += row[t];
    const double mu = s / static_cast<double>(tlen);
    mean[static_cast<size_t>(c)] = mu;
    double ss = 0.0;
    for (int64_t t = 0; t < tlen; ++t) {
      const double d = row[t] - mu;
      ss += d * d;
    }
    stdv[static_cast<size_t>(c)] = std::sqrt(ss);
  }

  for (int64_t i = 0; i < C; ++i) {
    out_cc[static_cast<size_t>(i * C + i)] = 1.0;
    const double* ri = ct + static_cast<size_t>(i * T_total + t0);
    const double si = stdv[static_cast<size_t>(i)];
    for (int64_t j = i + 1; j < C; ++j) {
      const double* rj = ct + static_cast<size_t>(j * T_total + t0);
      const double sj = stdv[static_cast<size_t>(j)];
      double corr = 0.0;
      if (si > 1e-12 && sj > 1e-12) {
        double cov = 0.0;
        const double mi = mean[static_cast<size_t>(i)];
        const double mj = mean[static_cast<size_t>(j)];
        for (int64_t t = 0; t < tlen; ++t) {
          cov += (ri[t] - mi) * (rj[t] - mj);
        }
        const double raw = cov / (si * sj);
        corr = std::isfinite(raw) ? std::clamp(raw, -1.0, 1.0) : 0.0;
      }
      out_cc[static_cast<size_t>(i * C + j)] = corr;
      out_cc[static_cast<size_t>(j * C + i)] = corr;
    }
  }
}

void complex_dft(const std::vector<double>& x, std::vector<std::complex<double>>& X) {
  const size_t N = x.size();
  X.assign(N / 2 + 1, {0.0, 0.0});
  for (size_t k = 0; k <= N / 2; ++k) {
    const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(N);
    double re = 0.0, im = 0.0;
    for (size_t n = 0; n < N; ++n) {
      const double a = ang * static_cast<double>(n);
      re += x[n] * std::cos(a);
      im += x[n] * std::sin(a);
    }
    X[k] = {re, im};
  }
}

}  // namespace

MatrixAnalysisData compute_pearson_fc(const TimeSeriesData& ts, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  MatrixAnalysisData out;
  out.analysis_kind = "CorrelationCoefficients";
  out.title = "FC (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.connectivity_gid = ts.connectivity_gid;
  out.sample_period = ts.sample_period;
  out.labels = ts.space_labels;
  out.shape = {C, C};
  compute_corr_window(ct.data(), C, T, 0, T, out.array_data);
  return out;
}

MatrixAnalysisData compute_fcd(const TimeSeriesData& ts, int window_samples,
                               int step_samples, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  // Cap sliding window count so long simulations (e.g. 60s @ 5ms -> T=12,000 or Raw T=120,000)
  // never explode O(W^2) memory or runtime (300x300 = 720 KB, 200ms resolution over 60s).
  constexpr int64_t kMaxFcdWindows = 300;
  int64_t win = std::clamp<int64_t>(window_samples, 2, std::max<int64_t>(2, T));
  int64_t step = std::max<int64_t>(1, step_samples);
  if (T > win) {
    const int64_t est_w = (T - win) / step + 1;
    if (est_w > kMaxFcdWindows) {
      step = std::max<int64_t>(1, (T - win + (kMaxFcdWindows - 2)) / (kMaxFcdWindows - 1));
      // Ensure overlapping windows on very long traces when the user passed a tiny default window.
      win = std::min<int64_t>(T, std::max<int64_t>(win, step * 2));
      if (T > win) {
        step = std::max<int64_t>(1, (T - win + (kMaxFcdWindows - 2)) / (kMaxFcdWindows - 1));
      }
    }
  }

  std::vector<std::vector<double>> upper_vecs;
  std::vector<uint8_t> vec_valid;
  std::vector<double> t_centers;
  const size_t n_pairs = static_cast<size_t>((C * (C - 1)) / 2);

  std::vector<double> fc_tmp;
  for (int64_t t0 = 0; t0 + win <= T; t0 += step) {
    compute_corr_window(ct.data(), C, T, t0, win, fc_tmp);
    std::vector<double> u(n_pairs);
    size_t idx = 0;
    double mean = 0.0;
    for (int64_t i = 0; i < C; ++i) {
      for (int64_t j = i + 1; j < C; ++j) {
        const double v = fc_tmp[static_cast<size_t>(i * C + j)];
        u[idx++] = v;
        mean += v;
      }
    }
    // Pre-normalize to zero-mean unit-L2 vector so the W x W correlation loop is a pure dot product.
    uint8_t ok = 0;
    if (n_pairs > 0) {
      mean /= static_cast<double>(n_pairs);
      double ss = 0.0;
      for (double& x : u) {
        x -= mean;
        ss += x * x;
      }
      const double norm = std::sqrt(ss);
      if (norm > 1e-12 && std::isfinite(norm)) {
        const double inv = 1.0 / norm;
        for (double& x : u) x *= inv;
        ok = 1;
      }
    }
    upper_vecs.push_back(std::move(u));
    vec_valid.push_back(ok);
    t_centers.push_back(ts.start_time + (static_cast<double>(t0) + 0.5 * static_cast<double>(win)) * ts.sample_period);
  }
  if (upper_vecs.empty()) {
    upper_vecs.push_back(std::vector<double>(n_pairs, 0.0));
    vec_valid.push_back(0);
    t_centers.push_back(ts.start_time);
  }

  const int64_t W = static_cast<int64_t>(upper_vecs.size());
  MatrixAnalysisData out;
  out.analysis_kind = "FcdMatrix";
  out.title = "FCD (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.sample_period = ts.sample_period;
  out.segment_length = static_cast<double>(win) * ts.sample_period;
  out.time_axis = std::move(t_centers);
  out.shape = {W, W};
  out.array_data.assign(static_cast<size_t>(W * W), 1.0);

  for (int64_t a = 0; a < W; ++a) {
    const auto& va = upper_vecs[static_cast<size_t>(a)];
    const bool va_ok = (vec_valid[static_cast<size_t>(a)] != 0);
    for (int64_t b = a + 1; b < W; ++b) {
      double r = 0.0;
      if (va_ok && vec_valid[static_cast<size_t>(b)] != 0) {
        const auto& vb = upper_vecs[static_cast<size_t>(b)];
        double dot = 0.0;
        for (size_t k = 0; k < n_pairs; ++k) dot += va[k] * vb[k];
        r = std::isfinite(dot) ? std::clamp(dot, -1.0, 1.0) : 0.0;
      }
      out.array_data[static_cast<size_t>(a * W + b)] = r;
      out.array_data[static_cast<size_t>(b * W + a)] = r;
    }
  }
  return out;
}

MatrixAnalysisData compute_cross_correlation(const TimeSeriesData& ts,
                                             int max_lag_samples,
                                             int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  const int max_lag = std::clamp(max_lag_samples, 0, static_cast<int>(std::max<int64_t>(0, T - 2)));
  const int64_t L = 2 * max_lag + 1;

  std::vector<double> mean(static_cast<size_t>(C), 0.0);
  std::vector<double> denom(static_cast<size_t>(C), 0.0);
  for (int64_t c = 0; c < C; ++c) {
    const double* row = ct.data() + static_cast<size_t>(c * T);
    double s = 0.0;
    for (int64_t t = 0; t < T; ++t) s += row[t];
    mean[static_cast<size_t>(c)] = (T > 0) ? s / static_cast<double>(T) : 0.0;
    double ss = 0.0;
    for (int64_t t = 0; t < T; ++t) ss += (row[t] - mean[static_cast<size_t>(c)]) *
                                          (row[t] - mean[static_cast<size_t>(c)]);
    denom[static_cast<size_t>(c)] = std::sqrt(ss);
  }

  MatrixAnalysisData out;
  out.analysis_kind = "CrossCorrelation";
  out.title = "CrossCorr (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.labels = ts.space_labels;
  out.sample_period = ts.sample_period;
  out.shape = {L, C, C};
  out.time_axis.resize(static_cast<size_t>(L));
  out.array_data.assign(static_cast<size_t>(L * C * C), 0.0);

  for (int li = 0; li < L; ++li) {
    const int lag = li - max_lag;
    out.time_axis[static_cast<size_t>(li)] = static_cast<double>(lag) * ts.sample_period;
    for (int64_t i = 0; i < C; ++i) {
      const double* ri = ct.data() + static_cast<size_t>(i * T);
      for (int64_t j = 0; j < C; ++j) {
        const double* rj = ct.data() + static_cast<size_t>(j * T);
        const double d = denom[static_cast<size_t>(i)] * denom[static_cast<size_t>(j)];
        if (d <= 1e-12) continue;
        double cov = 0.0;
        const int64_t t_start = std::max<int64_t>(0, -lag);
        const int64_t t_end = std::min<int64_t>(T, T - lag);
        for (int64_t t = t_start; t < t_end; ++t) {
          cov += (ri[t] - mean[static_cast<size_t>(i)]) *
                 (rj[t + lag] - mean[static_cast<size_t>(j)]);
        }
        const double val = cov / d;
        out.array_data[static_cast<size_t>((li * C + i) * C + j)] = std::isfinite(val) ? val : 0.0;
      }
    }
  }
  return out;
}

MatrixAnalysisData compute_fourier_spectrum(const TimeSeriesData& ts, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  const double fs_hz = sample_rate_hz(ts);
  auto welch = tvb::compute_welch_psd(ct.data(), static_cast<int>(C), static_cast<int>(T), fs_hz);

  MatrixAnalysisData out;
  out.analysis_kind = "FourierSpectrum";
  out.title = "Welch PSD (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.sample_period = ts.sample_period;
  out.labels = ts.space_labels;
  out.frequencies = std::move(welch.freqs);
  out.shape = {C, static_cast<int64_t>(std::max(1, welch.n_freq))};
  if (welch.psd.empty()) {
    out.array_data.assign(static_cast<size_t>(C), 0.0);
    out.frequencies = {0.0};
  } else {
    out.array_data = std::move(welch.psd);
    if (out.frequencies.size() >= 2) {
      out.freq_step = out.frequencies[1] - out.frequencies[0];
      out.max_freq = out.frequencies.back();
    }
  }
  out.segment_length = static_cast<double>(std::min<int64_t>(256, T)) * ts.sample_period;
  return out;
}

MatrixAnalysisData compute_coherence_spectrum(const TimeSeriesData& ts,
                                              int nperseg, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  const double fs_hz = sample_rate_hz(ts);
  MatrixAnalysisData out;
  out.analysis_kind = "CoherenceSpectrum";
  out.title = "Coherence (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.sample_period = ts.sample_period;
  out.labels = ts.space_labels;
  if (T < 2) {
    out.shape = {1, C, C};
    out.frequencies = {0.0};
    out.freq_step = 0.0;
    out.max_freq = 0.0;
    out.array_data.assign(static_cast<size_t>(C * C), 0.0);
    return out;
  }

  const int min_seg = (T >= 8) ? 8 : 2;
  const int seg = std::clamp(nperseg, min_seg, static_cast<int>(T));
  const int hop = std::max(1, seg / 2);
  const int n_freq = seg / 2 + 1;

  std::vector<double> hann(static_cast<size_t>(seg));
  for (int i = 0; i < seg; ++i) {
    hann[static_cast<size_t>(i)] = 0.5 * (1.0 - std::cos(2.0 * kPi * i / std::max(1, seg - 1)));
  }

  std::vector<double> pxx(static_cast<size_t>(C * n_freq), 0.0);
  std::vector<std::complex<double>> pxy(static_cast<size_t>(n_freq * C * C), {0.0, 0.0});
  std::vector<double> win_buf(static_cast<size_t>(seg));
  std::vector<std::vector<std::complex<double>>> seg_dft(static_cast<size_t>(C));

  int n_segs = 0;
  for (int64_t t0 = 0; t0 + seg <= T; t0 += hop) {
    for (int64_t c = 0; c < C; ++c) {
      double mu = 0.0;
      const double* row = ct.data() + static_cast<size_t>(c * T + t0);
      for (int i = 0; i < seg; ++i) mu += row[i];
      mu /= static_cast<double>(seg);
      for (int i = 0; i < seg; ++i) {
        win_buf[static_cast<size_t>(i)] = (row[i] - mu) * hann[static_cast<size_t>(i)];
      }
      complex_dft(win_buf, seg_dft[static_cast<size_t>(c)]);
    }
    for (int k = 0; k < n_freq; ++k) {
      for (int64_t i = 0; i < C; ++i) {
        const auto& Xi = seg_dft[static_cast<size_t>(i)][static_cast<size_t>(k)];
        pxx[static_cast<size_t>(i * n_freq + k)] += std::norm(Xi);
        for (int64_t j = 0; j < C; ++j) {
          const auto& Xj = seg_dft[static_cast<size_t>(j)][static_cast<size_t>(k)];
          pxy[static_cast<size_t>((k * C + i) * C + j)] += Xi * std::conj(Xj);
        }
      }
    }
    ++n_segs;
  }

  out.shape = {n_freq, C, C};
  out.frequencies.resize(static_cast<size_t>(n_freq));
  out.freq_step = fs_hz / static_cast<double>(seg);
  for (int k = 0; k < n_freq; ++k) out.frequencies[static_cast<size_t>(k)] = k * out.freq_step;
  out.max_freq = out.frequencies.empty() ? 0.0 : out.frequencies.back();
  out.array_data.assign(static_cast<size_t>(n_freq * C * C), 0.0);

  if (n_segs > 0) {
    for (int k = 0; k < n_freq; ++k) {
      for (int64_t i = 0; i < C; ++i) {
        const double pi = pxx[static_cast<size_t>(i * n_freq + k)];
        for (int64_t j = 0; j < C; ++j) {
          const double pj = pxx[static_cast<size_t>(j * n_freq + k)];
          const double den = pi * pj;
          double coh = 0.0;
          if (std::isfinite(den) && den > 1e-24) {
            const double raw = std::norm(pxy[static_cast<size_t>((k * C + i) * C + j)]) / den;
            coh = std::isfinite(raw) ? std::clamp(raw, 0.0, 1.0) : 0.0;
          }
          out.array_data[static_cast<size_t>((k * C + i) * C + j)] = coh;
        }
      }
    }
  }
  return out;
}

MatrixAnalysisData compute_wavelet_scalogram(const TimeSeriesData& ts,
                                             double f_min_hz, double f_max_hz,
                                             int n_freqs, double w0,
                                             int max_time_bins, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  const double fs_hz = sample_rate_hz(ts);
  const double nyq_hi = 0.48 * fs_hz;
  const double safe_fmax = std::isfinite(f_max_hz) ? f_max_hz : nyq_hi;
  const double safe_fmin = std::isfinite(f_min_hz) ? f_min_hz : 0.01;
  const double f_hi = std::max(1e-4, std::min(std::max(safe_fmin, safe_fmax), nyq_hi));
  double f_lo = std::max(1e-4, std::min(safe_fmin, f_hi));
  f_lo = std::min(f_lo, 0.5 * f_hi);
  const double safe_w0 = std::isfinite(w0) ? std::max(0.5, w0) : 6.0;
  const int F = std::max(4, n_freqs);
  const int64_t T_out = std::min<int64_t>(T, std::max(16, max_time_bins));

  MatrixAnalysisData out;
  out.analysis_kind = "WaveletCoefficients";
  out.title = "Morlet Wavelet (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.sample_period = ts.sample_period;
  out.labels = ts.space_labels;
  out.shape = {F, T_out, C};
  out.frequencies.resize(static_cast<size_t>(F));
  out.time_axis.resize(static_cast<size_t>(T_out));
  out.array_data.assign(static_cast<size_t>(F * T_out * C), 0.0);

  for (int fi = 0; fi < F; ++fi) {
    out.frequencies[static_cast<size_t>(fi)] =
        f_lo + (f_hi - f_lo) * static_cast<double>(fi) / static_cast<double>(std::max(1, F - 1));
  }
  for (int64_t tb = 0; tb < T_out; ++tb) {
    const int64_t t_src = (tb * T) / std::max<int64_t>(1, T_out);
    out.time_axis[static_cast<size_t>(tb)] = ts.start_time + static_cast<double>(t_src) * ts.sample_period;
  }
  if (T_out <= 0) return out;

  for (int fi = 0; fi < F; ++fi) {
    const double f = out.frequencies[static_cast<size_t>(fi)];
    const double sigma_t = safe_w0 / (2.0 * kPi * f);
    const double hw_d = std::ceil(3.0 * sigma_t * fs_hz);
    const int max_hw = static_cast<int>(std::max<int64_t>(2, T / 2));
    const int half_w = (!std::isfinite(hw_d) || hw_d >= static_cast<double>(max_hw))
                           ? max_hw
                           : std::clamp(static_cast<int>(hw_d), 2, max_hw);
    std::vector<std::complex<double>> psi(static_cast<size_t>(2 * half_w + 1));
    double norm_s = 0.0;
    for (int k = -half_w; k <= half_w; ++k) {
      const double tau = static_cast<double>(k) / fs_hz;
      const double env = std::exp(-0.5 * (tau * tau) / (sigma_t * sigma_t));
      psi[static_cast<size_t>(k + half_w)] = {
          env * std::cos(2.0 * kPi * f * tau),
          env * std::sin(2.0 * kPi * f * tau)};
      norm_s += env * env;
    }
    const double inv_norm = 1.0 / std::sqrt(std::max(1e-12, norm_s));

    for (int64_t tb = 0; tb < T_out; ++tb) {
      const int64_t tc = (tb * T) / std::max<int64_t>(1, T_out);
      for (int64_t c = 0; c < C; ++c) {
        const double* row = ct.data() + static_cast<size_t>(c * T);
        double re = 0.0, im = 0.0;
        for (int k = -half_w; k <= half_w; ++k) {
          const int64_t idx = tc + k;
          if (idx >= 0 && idx < T) {
            const auto& p = psi[static_cast<size_t>(k + half_w)];
            re += row[idx] * p.real();
            im += row[idx] * p.imag();
          }
        }
        const double mag = std::sqrt(re * re + im * im) * inv_norm;
        out.array_data[static_cast<size_t>((fi * T_out + tb) * C + c)] =
            std::isfinite(mag) ? mag : 0.0;
      }
    }
  }
  return out;
}

MatrixAnalysisData compute_pca(const TimeSeriesData& ts, int voi, int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  std::vector<double> mean(static_cast<size_t>(C), 0.0);
  for (int64_t c = 0; c < C; ++c) {
    double s = 0.0;
    for (int64_t t = 0; t < T; ++t) s += ct[static_cast<size_t>(c * T + t)];
    mean[static_cast<size_t>(c)] = (T > 0) ? s / static_cast<double>(T) : 0.0;
  }

  std::vector<double> cov(static_cast<size_t>(C * C), 0.0);
  const double inv_t = 1.0 / static_cast<double>(std::max<int64_t>(1, T - 1));
  for (int64_t i = 0; i < C; ++i) {
    for (int64_t j = i; j < C; ++j) {
      double s = 0.0;
      for (int64_t t = 0; t < T; ++t) {
        s += (ct[static_cast<size_t>(i * T + t)] - mean[static_cast<size_t>(i)]) *
             (ct[static_cast<size_t>(j * T + t)] - mean[static_cast<size_t>(j)]);
      }
      cov[static_cast<size_t>(i * C + j)] = s * inv_t;
      cov[static_cast<size_t>(j * C + i)] = s * inv_t;
    }
  }

  bool cov_finite = true;
  for (double& v : cov) {
    if (!std::isfinite(v)) {
      v = 0.0;
      cov_finite = false;
    }
  }

  MatrixAnalysisData out;
  out.analysis_kind = "PrincipalComponents";
  out.title = "PCA (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.labels = ts.space_labels;
  out.shape = {C, C};
  out.frequencies.assign(static_cast<size_t>(C), 0.0);
  out.time_axis.assign(static_cast<size_t>(C), 0.0);
  out.array_data.assign(static_cast<size_t>(C * C), 0.0);

  if (cov_finite && C > 0) {
    tvb::cde::linalg::symmetric_jacobi_eigen_desc(
        static_cast<int>(C), cov.data(), out.frequencies.data(), out.array_data.data());
  }
  double sum_ev = 0.0;
  for (double& ev : out.frequencies) {
    ev = std::isfinite(ev) ? std::max(0.0, ev) : 0.0;
    sum_ev += ev;
  }
  for (int64_t c = 0; c < C; ++c) {
    out.time_axis[static_cast<size_t>(c)] =
        (std::isfinite(sum_ev) && sum_ev > 1e-18) ? out.frequencies[static_cast<size_t>(c)] / sum_ev : 0.0;
  }
  return out;
}

MatrixAnalysisData compute_graph_metrics(const ConnectivityData& conn) {
  const size_t N = static_cast<size_t>(std::max<int64_t>(0, conn.number_of_regions));
  MatrixAnalysisData out;
  out.analysis_kind = "ConnectivityMeasure";
  out.title = "Graph Metrics (" + conn.title + ")";
  out.connectivity_gid = conn.gid;
  out.labels = conn.region_labels;
  out.shape = {5, static_cast<int64_t>(N)};
  out.array_data.assign(5 * N, 0.0);
  out.frequencies.assign(3, 0.0);  // [global_efficiency, mean_clustering, density]
  if (N == 0 || conn.weights.size() != N * N) return out;

  auto safe_w = [&](size_t i, size_t j) -> double {
    const double raw = conn.weights[i * N + j];
    return std::isfinite(raw) ? raw : 0.0;
  };

  double w_max = 0.0;
  int64_t edges = 0;
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      if (i == j) continue;
      const double w = std::fabs(safe_w(i, j));
      if (w > 0.0) {
        w_max = std::max(w_max, w);
        ++edges;
      }
    }
  }
  if (!std::isfinite(w_max) || w_max <= 0.0) w_max = 1.0;

  // Row 0: in_strength, Row 1: out_strength, Row 2: degree (all excluding self-loops)
  for (size_t i = 0; i < N; ++i) {
    double in_s = 0.0;
    double out_s = 0.0;
    int deg = 0;
    for (size_t j = 0; j < N; ++j) {
      if (i == j) continue;
      const double wij = safe_w(i, j);
      const double wji = safe_w(j, i);
      in_s += wij;
      out_s += wji;
      if (std::fabs(wij) > 0.0 || std::fabs(wji) > 0.0) {
        ++deg;
      }
    }
    out.array_data[0 * N + i] = in_s;
    out.array_data[1 * N + i] = out_s;
    out.array_data[2 * N + i] = static_cast<double>(deg);
  }

  // Row 3: Onnela weighted clustering coefficient on symmetrized normalized W^(1/3)
  std::vector<double> w_sym(N * N, 0.0);
  std::vector<int> k_bin(N, 0);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      if (i == j) continue;
      const double w = 0.5 * (std::fabs(safe_w(i, j)) + std::fabs(safe_w(j, i))) / w_max;
      if (std::isfinite(w) && w > 0.0) {
        w_sym[i * N + j] = std::cbrt(w);
        ++k_bin[i];
      }
    }
  }

  double sum_c = 0.0;
  for (size_t i = 0; i < N; ++i) {
    const int k = k_bin[i];
    if (k < 2) {
      out.array_data[3 * N + i] = 0.0;
      continue;
    }
    double tri = 0.0;
    for (size_t j = 0; j < N; ++j) {
      const double wij = w_sym[i * N + j];
      if (wij <= 0.0) continue;
      for (size_t h = 0; h < N; ++h) {
        tri += wij * w_sym[i * N + h] * w_sym[j * N + h];
      }
    }
    const double ci = tri / static_cast<double>(k * (k - 1));
    out.array_data[3 * N + i] = std::isfinite(ci) ? ci : 0.0;
    sum_c += out.array_data[3 * N + i];
  }

  // Row 4: Nodal shortest-path efficiency via Floyd-Warshall on inverse weights (w_max / w)
  const double kInf = std::numeric_limits<double>::infinity();
  std::vector<double> dist(N * N, kInf);
  for (size_t i = 0; i < N; ++i) {
    dist[i * N + i] = 0.0;
    for (size_t j = 0; j < N; ++j) {
      if (i == j) continue;
      const double aw = std::fabs(safe_w(i, j));
      if (aw > 0.0) {
        const double inv_w = w_max / aw;
        if (std::isfinite(inv_w)) dist[i * N + j] = inv_w;
      }
    }
  }
  for (size_t k = 0; k < N; ++k) {
    for (size_t i = 0; i < N; ++i) {
      const double dik = dist[i * N + k];
      if (!std::isfinite(dik)) continue;
      for (size_t j = 0; j < N; ++j) {
        const double dkj = dist[k * N + j];
        if (!std::isfinite(dkj)) continue;
        const double d = dik + dkj;
        if (d < dist[i * N + j]) dist[i * N + j] = d;
      }
    }
  }

  double sum_eff = 0.0;
  for (size_t i = 0; i < N; ++i) {
    double nodal = 0.0;
    for (size_t j = 0; j < N; ++j) {
      if (i != j && std::isfinite(dist[i * N + j]) && dist[i * N + j] > 0.0) {
        nodal += 1.0 / dist[i * N + j];
      }
    }
    const double e_i = (N > 1) ? nodal / static_cast<double>(N - 1) : 0.0;
    out.array_data[4 * N + i] = std::isfinite(e_i) ? e_i : 0.0;
    sum_eff += out.array_data[4 * N + i];
  }

  out.frequencies[0] = (N > 0) ? sum_eff / static_cast<double>(N) : 0.0;
  out.frequencies[1] = (N > 0) ? sum_c / static_cast<double>(N) : 0.0;
  out.frequencies[2] = (N > 1)
      ? static_cast<double>(edges) / static_cast<double>(N * (N - 1))
      : 0.0;
  return out;
}

MatrixAnalysisData compute_mse(const TimeSeriesData& ts,
                               int max_scale,
                               int m,
                               double r_factor,
                               int voi,
                               int mode) {
  std::vector<double> ct;
  int64_t C = 0, T = 0;
  extract_channels_by_time(ts, voi, mode, ct, C, T);

  const int emb = std::clamp(m, 1, 4);
  const int n_scales = std::clamp(max_scale, 1, std::max(1, static_cast<int>(T / std::max(4, emb + 2))));
  const double rf = std::clamp(r_factor, 0.05, 1.0);

  MatrixAnalysisData out;
  out.analysis_kind = "MultiscaleEntropy";
  out.title = "MSE (" + (ts.title.empty() ? "TimeSeries" : ts.title) + ")";
  out.source_gid = ts.gid;
  out.labels = ts.space_labels;
  out.shape = {C, static_cast<int64_t>(n_scales)};
  out.frequencies.resize(static_cast<size_t>(n_scales));
  for (int s = 0; s < n_scales; ++s) out.frequencies[static_cast<size_t>(s)] = static_cast<double>(s + 1);
  out.array_data.assign(static_cast<size_t>(C * n_scales), 0.0);

  const int64_t max_cg_len = 256;  // keep O(N^2) sample-entropy fast on mobile
  std::vector<double> cg;
  cg.reserve(static_cast<size_t>(max_cg_len));

  for (int64_t c = 0; c < C; ++c) {
    const double* x = ct.data() + static_cast<size_t>(c * T);
    double sum = 0.0, sq = 0.0;
    for (int64_t t = 0; t < T; ++t) { sum += x[t]; sq += x[t] * x[t]; }
    const double mean = (T > 0) ? sum / static_cast<double>(T) : 0.0;
    const double sd = std::sqrt(std::max(0.0, ((T > 0) ? sq / static_cast<double>(T) : 0.0) - mean * mean));
    const double tol = rf * sd;
    if (tol <= 1e-12) continue;

    for (int s = 1; s <= n_scales; ++s) {
      const int64_t N_raw = T / s;
      const int64_t N = std::min(N_raw, max_cg_len);
      if (N <= emb + 2) continue;
      cg.resize(static_cast<size_t>(N));
      for (int64_t i = 0; i < N; ++i) {
        double acc = 0.0;
        for (int k = 0; k < s; ++k) acc += x[i * s + k];
        cg[static_cast<size_t>(i)] = acc / static_cast<double>(s);
      }

      uint64_t match_m = 0, match_m1 = 0;
      const int64_t lim = N - emb;
      for (int64_t i = 0; i < lim; ++i) {
        for (int64_t j = i + 1; j < lim; ++j) {
          bool ok = true;
          for (int k = 0; k < emb; ++k) {
            if (std::fabs(cg[static_cast<size_t>(i + k)] - cg[static_cast<size_t>(j + k)]) > tol) {
              ok = false;
              break;
            }
          }
          if (ok) {
            ++match_m;
            if (std::fabs(cg[static_cast<size_t>(i + emb)] - cg[static_cast<size_t>(j + emb)]) <= tol) {
              ++match_m1;
            }
          }
        }
      }
      double sampen = 0.0;
      if (match_m > 0 && match_m1 > 0) {
        sampen = -std::log(static_cast<double>(match_m1) / static_cast<double>(match_m));
      }
      out.array_data[static_cast<size_t>(c * n_scales + (s - 1))] = std::isfinite(sampen) ? sampen : 0.0;
    }
  }
  return out;
}

}  // namespace analyzers
}  // namespace tvb_gui
