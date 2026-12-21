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

/// @file tvb_core.cpp
/// @brief Core ABI helpers, active ISA reporting, and CBLAS/dlopen GEMM dispatch.

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/execution_context.hpp"
#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/core/tvb_isa_probe.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/core/tvb_rng.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#elif (defined(__linux__) || defined(__unix__) || defined(__APPLE__)) && \
    !defined(__EMSCRIPTEN__)
#define TVB_DLOPEN_CBLAS 1
#include <dlfcn.h>
#include <mutex>
#endif

namespace tvb::cde::linalg::detail {

namespace {

#if defined(TVB_DLOPEN_CBLAS)
enum : int {
  kCblasRowMajor = 101,
  kCblasNoTrans = 111,
  kCblasTrans = 112,
};

using CblasSgemmFn = void (*)(int, int, int, int, int, int, float,
                              const float *, int, const float *, int, float,
                              float *, int);
using CblasDgemmFn = void (*)(int, int, int, int, int, int, double,
                              const double *, int, const double *, int, double,
                              double *, int);

struct DynamicCblasTable {
  CblasSgemmFn sgemm = nullptr;
  CblasDgemmFn dgemm = nullptr;
};

bool dlopen_cblas_disabled() noexcept {
  const char *env = std::getenv("TVB_DISABLE_DLOPEN_CBLAS");
  if (env == nullptr || env[0] == '\0') return false;
  return (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
          std::strcmp(env, "TRUE") == 0 || std::strcmp(env, "yes") == 0);
}

bool try_load_cblas_pair(void *handle, const char *s_sym, const char *d_sym,
                         DynamicCblasTable &out) noexcept {
  void *sp = ::dlsym(handle, s_sym);
  void *dp = ::dlsym(handle, d_sym);
  if (sp != nullptr && dp != nullptr) {
    out.sgemm = reinterpret_cast<CblasSgemmFn>(sp);
    out.dgemm = reinterpret_cast<CblasDgemmFn>(dp);
    return true;
  }
  return false;
}

/// @brief Lazily resolve `cblas_sgemm`/`cblas_dgemm` at runtime via `dlopen`.
///
/// Probes `RTLD_DEFAULT` first so already-loaded OpenBLAS/MKL/SciPy libraries
/// are reused without initializing a duplicate BLAS thread pool.
const DynamicCblasTable &resolve_dynamic_cblas() noexcept {
  static DynamicCblasTable table{};
  static std::once_flag once;
  std::call_once(once, []() noexcept {
    if (dlopen_cblas_disabled()) return;
    // Reuse already-loaded symbols first (e.g. NumPy/SciPy OpenBLAS).
    if (try_load_cblas_pair(RTLD_DEFAULT, "cblas_sgemm", "cblas_dgemm",
                            table) ||
        try_load_cblas_pair(RTLD_DEFAULT, "scipy_cblas_sgemm",
                            "scipy_cblas_dgemm", table)) {
      return;
    }
#ifdef __APPLE__
    static constexpr const char *kCandidates[] = {
        "/System/Library/Frameworks/Accelerate.framework/Accelerate",
        "libopenblas.dylib",
        "libblas.dylib",
    };
#else
    static constexpr const char *kCandidates[] = {
        "libopenblas.so.0",
        "libblas.so.3",
        "libopenblas.so",
        "libblas.so",
    };
#endif
    for (const char *lib : kCandidates) {
      void *h = ::dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
      if (h == nullptr) continue;
      if (try_load_cblas_pair(h, "cblas_sgemm", "cblas_dgemm", table) ||
          try_load_cblas_pair(h, "scipy_cblas_sgemm", "scipy_cblas_dgemm",
                              table)) {
        return;
      }
      ::dlclose(h);
    }
  });
  return table;
}
#endif

template <typename T>
void fallback_gemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                             T alpha, const T *A, int lda, const T *B, int ldb,
                             T beta, T *C, int ldc) noexcept {
  if (M <= 0 || N <= 0) return;
  for (int i = 0; i < M; ++i) {
    T *c_row = C + static_cast<size_t>(i) * ldc;
    if (beta == T(0)) {
      #pragma omp simd
      for (int j = 0; j < N; ++j) c_row[j] = T(0);
    } else if (beta != T(1)) {
      #pragma omp simd
      for (int j = 0; j < N; ++j) c_row[j] *= beta;
    }
  }
  if (K <= 0 || alpha == T(0)) return;
  for (int i = 0; i < M; ++i) {
    T *c_row = C + static_cast<size_t>(i) * ldc;
    for (int j = 0; j < N; ++j) {
      T acc = T(0);
      for (int k = 0; k < K; ++k) {
        const T av = trans_a ? A[static_cast<size_t>(k) * lda + i]
                             : A[static_cast<size_t>(i) * lda + k];
        const T bv = trans_b ? B[static_cast<size_t>(j) * ldb + k]
                             : B[static_cast<size_t>(k) * ldb + j];
        acc += av * bv;
      }
      c_row[j] += alpha * acc;
    }
  }
}

}  // namespace

/// @brief Row-major single-precision GEMM dispatching to compile-time CBLAS, runtime `dlopen` CBLAS, or fallback loop.
void cblas_sgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           float alpha, const float *A, int lda,
                           const float *B, int ldb, float beta, float *C,
                           int ldc) noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  ::cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, M, N, K, alpha, A, lda, B,
                ldb, beta, C, ldc);
#elif defined(TVB_DLOPEN_CBLAS)
  const DynamicCblasTable &tbl = resolve_dynamic_cblas();
  if (tbl.sgemm != nullptr) {
    tbl.sgemm(kCblasRowMajor, trans_a ? kCblasTrans : kCblasNoTrans,
              trans_b ? kCblasTrans : kCblasNoTrans, M, N, K, alpha, A, lda, B,
              ldb, beta, C, ldc);
    return;
  }
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#else
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#endif
}

/// @brief Row-major double-precision GEMM dispatching to compile-time CBLAS, runtime `dlopen` CBLAS, or fallback loop.
void cblas_dgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           double alpha, const double *A, int lda,
                           const double *B, int ldb, double beta, double *C,
                           int ldc) noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  ::cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, M, N, K, alpha, A, lda, B,
                ldb, beta, C, ldc);
#elif defined(TVB_DLOPEN_CBLAS)
  const DynamicCblasTable &tbl = resolve_dynamic_cblas();
  if (tbl.dgemm != nullptr) {
    tbl.dgemm(kCblasRowMajor, trans_a ? kCblasTrans : kCblasNoTrans,
              trans_b ? kCblasTrans : kCblasNoTrans, M, N, K, alpha, A, lda, B,
              ldb, beta, C, ldc);
    return;
  }
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#else
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#endif
}

}  // namespace tvb::cde::linalg::detail

namespace tvb::cde::linalg {

/// @brief Return `true` when GEMM dispatches to compile-time or runtime-loaded CBLAS.
bool has_cblas_dispatch() noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  return true;
#elif defined(TVB_DLOPEN_CBLAS)
  const detail::DynamicCblasTable &tbl = detail::resolve_dynamic_cblas();
  return tbl.sgemm != nullptr && tbl.dgemm != nullptr;
#else
  return false;
#endif
}

}  // namespace tvb::cde::linalg

namespace tvb::core {

/// @brief Return the TVB IR binary ABI version compiled into `tvb::core`.
uint32_t core_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

/// @brief Return the active runtime SIMD ISA kernel label (e.g. `"avx2"`, `"sse4.2"`, `"portable"`).
const char *core_active_isa_name() {
  return ::tvb::active_isa_name();
}

}  // namespace tvb::core
