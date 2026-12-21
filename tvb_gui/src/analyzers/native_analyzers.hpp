// -*- coding: utf-8 -*-
// TheVirtualBrain-Native-GUI ("tvb-studio").
// Copyright (C) 2012-2025 Baycrest Centre for Geriatric Care and others.
// Licensed under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

#pragma once

#include <string>
#include <vector>

#include "../core/datatypes.hpp"

namespace tvb_gui {
namespace analyzers {

// 1. Pearson Functional Connectivity: [S x S] correlation matrix (averaged/collapsed across modes/VOIs).
MatrixAnalysisData compute_pearson_fc(const TimeSeriesData& ts, int voi = 0, int mode = 0);

// 2. Functional Connectivity Dynamics: sliding window upper-tri FC Pearson correlation [W x W].
MatrixAnalysisData compute_fcd(const TimeSeriesData& ts,
                               int window_samples = 20,
                               int step_samples = 4,
                               int voi = 0,
                               int mode = 0);

// 3. Lagged Cross-Correlation: [2*max_lag+1, S, S].
MatrixAnalysisData compute_cross_correlation(const TimeSeriesData& ts,
                                             int max_lag_samples = 25,
                                             int voi = 0,
                                             int mode = 0);

// 4. Welch Power Spectral Density (via tvb::compute_welch_psd): [S, n_freq].
MatrixAnalysisData compute_fourier_spectrum(const TimeSeriesData& ts,
                                            int voi = 0,
                                            int mode = 0);

// 5. Magnitude-Squared Coherence (Welch cross-spectral estimate): [n_freq, S, S].
MatrixAnalysisData compute_coherence_spectrum(const TimeSeriesData& ts,
                                              int nperseg = 128,
                                              int voi = 0,
                                              int mode = 0);

// 6. Morlet Continuous Wavelet Transform: [n_freq, T_sub, S].
MatrixAnalysisData compute_wavelet_scalogram(const TimeSeriesData& ts,
                                             double f_min_hz = 1.0,
                                             double f_max_hz = 60.0,
                                             int n_freqs = 32,
                                             double w0 = 6.0,
                                             int max_time_bins = 256,
                                             int voi = 0,
                                             int mode = 0);

// 7. Principal Component Analysis (via tvb::cde::linalg::symmetric_jacobi_eigen_desc):
//    Eigenvalues in `frequencies`, eigenvectors [S x S] in `array_data`, variance ratios in `time_axis`.
MatrixAnalysisData compute_pca(const TimeSeriesData& ts, int voi = 0, int mode = 0);

// 8. Structural Graph / BCT Metrics on Connectivity:
//    Returns [5 x N] metrics matrix:
//      row 0: in_strength
//      row 1: out_strength
//      row 2: degree (in + out binary)
//      row 3: Onnela weighted clustering coefficient
//      row 4: nodal shortest-path efficiency
//    plus scalar `frequencies[0] = global_efficiency`, `frequencies[1] = mean_clustering`, `frequencies[2] = density`.
MatrixAnalysisData compute_graph_metrics(const ConnectivityData& conn);

// 9. Multiscale Sample Entropy (Costa MSE):
//    Returns [C x n_scales] matrix of Sample Entropy across coarse-graining scales 1..max_scale
//    (scale factors stored in `frequencies`).
MatrixAnalysisData compute_mse(const TimeSeriesData& ts,
                               int max_scale = 10,
                               int m = 2,
                               double r_factor = 0.2,
                               int voi = 0,
                               int mode = 0);

// 10. Kuramoto Synchrony & Metastability (FFT-Hilbert analytic phase):
//     `array_data`: [S x S] pairwise Phase-Locking Value (PLV) matrix.
//     `time_axis`: instantaneous Kuramoto order parameter R(t) (length T_sub).
//     `frequencies`: [0] = mean R (synchrony), [1] = std R (metastability), [2] = mean PLV.
MatrixAnalysisData compute_kuramoto_metastability(const TimeSeriesData& ts,
                                                  int voi = 0,
                                                  int mode = 0);

// 11. Evoked / Spatiotemporal Complexity (LZc & PCIst):
//     `array_data`: [S x T_sub] binarized z-score activity raster (0/1).
//     `frequencies`: cumulative SVD state-transition PCIst contribution per component.
//     `time_axis`: [0] = normalized Lempel-Ziv complexity (LZc), [1] = PCIst score, [2] = n_components.
MatrixAnalysisData compute_evoked_complexity(const TimeSeriesData& ts,
                                             double z_thresh = 2.0,
                                             int voi = 0,
                                             int mode = 0);

}  // namespace analyzers
}  // namespace tvb_gui
