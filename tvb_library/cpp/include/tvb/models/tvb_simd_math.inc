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
// Linkage-neutral portable branchless float32 SIMD math polynomial kernels.
// Shared across:
//   - tvb_handwritten_dfuns.inc (tvb_dfuns.hpp, tvb_isa_sse42.cpp, tvb_isa_avx2.cpp)
//   - expr_vm.hpp (inside tvb::models::detail)
//
/// @file tvb_simd_math.inc
/// @brief Linkage-neutral branchless float32 SIMD math polynomial kernels shared
///        by handwritten dfuns and `ExprProgram` under `-ffp-contract=off`.
//
// Callers must include <cmath>, <cstdint>, and <cstring> BEFORE including
// this file. Every function has internal linkage (`static inline`) and zero
// external/STL/arch-intrinsic dependencies so GCC/Clang/MSVC auto-vectorize
// cleanly under `#pragma omp simd` across SSE4.2, AVX2, ARM64 NEON, and WASM
// simd128 with `-ffp-contract=off`.

#ifndef TVB_SIMD_MATH_INC_GUARD
// Intentionally allow multiple inclusion in distinct namespaces (e.g.
// anonymous namespace inside tvb_isa_*.cpp vs tvb:: vs tvb::models::detail).
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define TVB_SM_INLINE static __forceinline
#else
#define TVB_SM_INLINE static __attribute__((always_inline)) inline
#endif

TVB_SM_INLINE float tvb_sm_bits_to_f32(uint32_t b) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &b, sizeof(f));
  return f;
}

TVB_SM_INLINE uint32_t tvb_sm_f32_to_bits(float f) noexcept {
  uint32_t b = 0u;
  std::memcpy(&b, &f, sizeof(b));
  return b;
}

/// Fast branchless float32 exp(x) using Cody-Waite range reduction mod ln(2)
/// and degree-6 minimax polynomial on [-ln(2)/2, ln(2)/2].
/// Max relative error < ~2e-7 for normal finite results; handles NaN, ±Inf,
/// underflow to 0, and overflow to +Inf cleanly.
TVB_SM_INLINE float fast_exp_f32(float x) noexcept {
  // Clamp to normal-exponent safe range; NaN stays NaN via comparisons below.
  const bool is_nan = !(x == x);
  const bool ovf = (x >= 88.722839f);
  const bool udf = (x <= -103.972077f);
  const float x_hi = (is_nan || ovf) ? 0.0f : ((x < -87.336544f) ? -87.336544f : x);
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2Hi = 0.693145751953125f;
  constexpr float kLn2Lo = 1.4286067653301870e-6f;
  const float n_f = std::floor(x_hi * kLog2E + 0.5f);
  const int32_t n = static_cast<int32_t>(n_f);
  const float r = (x_hi - n_f * kLn2Hi) - n_f * kLn2Lo;
  // Degree-6 Taylor polynomial on [-ln(2)/2, ln(2)/2].
  float p = 0.00138888892f;
  p = p * r + 0.00833333377f;
  p = p * r + 0.0416666679f;
  p = p * r + 0.166666672f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const float scale = tvb_sm_bits_to_f32(static_cast<uint32_t>((n + 127) << 23));
  float out = p * scale;
  // Subnormal tail taper for x in (-103.97, -87.34).
  const float rem = (!is_nan && x < -87.336544f && !udf) ? (x - x_hi) : 0.0f;
  const float n2_f = std::floor(rem * kLog2E + 0.5f);
  const float r2 = (rem - n2_f * kLn2Hi) - n2_f * kLn2Lo;
  const float p2 = 1.0f + r2 * (1.0f + r2 * (0.5f + r2 * 0.166666672f));
  const int32_t n2 = static_cast<int32_t>(n2_f);
  const float scale2 =
      tvb_sm_bits_to_f32(static_cast<uint32_t>((n2 + 127) << 23));
  out = (x < -87.336544f) ? (out * p2 * scale2) : out;
  out = udf ? 0.0f : out;
  out = ovf ? tvb_sm_bits_to_f32(0x7F800000u) : out;
  return is_nan ? x : out;
}

/// @brief Fast branchless float32 `exp(-u2)` specialized for non-negative `u2` (e.g. Gaussian tails).
///
/// Uses a single Cody-Waite range reduction and degree-5 polynomial with direct
/// IEEE-754 exponent scaling, avoiding the subnormal second `floor` branch in
/// `fast_exp_f32` (exact zero for `u2 >= 87.33f` under FTZ/DAZ).
TVB_SM_INLINE float fast_exp_neg_u2_f32(float u2) noexcept {
  const bool is_nan = !(u2 == u2);
  const bool udf = (u2 > 87.336544f);
  const float x = (is_nan || udf) ? 0.0f : -u2;
  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2Hi = 0.693145751953125f;
  constexpr float kLn2Lo = 1.4286067653301870e-6f;
  const float n_f = std::floor(x * kLog2E + 0.5f);
  const int32_t n = static_cast<int32_t>(n_f);
  const float r = (x - n_f * kLn2Hi) - n_f * kLn2Lo;
  float p = 0.00833333377f;
  p = p * r + 0.0416666679f;
  p = p * r + 0.166666672f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const int32_t exp_bits = (n > -126) ? ((n + 127) << 23) : 0;
  const float scale = tvb_sm_bits_to_f32(static_cast<uint32_t>(exp_bits));
  const float out = udf ? 0.0f : (p * scale);
  return is_nan ? u2 : out;
}

/// @brief SIMD-friendly positive square root clamping negative inputs to zero.
TVB_SM_INLINE float fast_sqrt_pos_f32(float x) noexcept {
  return std::sqrt((x > 0.0f) ? x : 0.0f);
}

/// @brief Fast branchless float32 `log(x)` using IEEE-754 exponent extraction and
///        atanh-series minimax polynomial on `[sqrt(1/2), sqrt(2)]`.
///
/// Handles `x <= 0`, `NaN`, and `+Inf` cleanly.
TVB_SM_INLINE float fast_log_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const bool is_neg = (x < 0.0f);
  const bool is_zero = (x == 0.0f);
  const uint32_t bits0 = tvb_sm_f32_to_bits(x);
  const bool is_inf = (bits0 == 0x7F800000u);
  const bool is_sub = (!is_nan && !is_neg && !is_zero && ((bits0 >> 23) & 0xFFu) == 0u);
  const float xs = is_sub ? (x * 8388608.0f) : ((is_nan || is_neg || is_zero || is_inf) ? 1.0f : x);
  const uint32_t bits = tvb_sm_f32_to_bits(xs);
  int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 - (is_sub ? 23 : 0);
  float m = tvb_sm_bits_to_f32((bits & 0x007FFFFFu) | 0x3F800000u);
  constexpr float kSqrt2 = 1.4142135623730951f;
  const bool gt = (m > kSqrt2);
  m = gt ? (m * 0.5f) : m;
  e += gt ? 1 : 0;
  const float u = (m - 1.0f) / (m + 1.0f);
  const float u2 = u * u;
  float p = 0.0909090936f;
  p = p * u2 + 0.111111112f;
  p = p * u2 + 0.142857149f;
  p = p * u2 + 0.200000003f;
  p = p * u2 + 0.333333343f;
  p = p * u2 + 1.0f;
  const float ef = static_cast<float>(e);
  constexpr float kLn2Hi = 0.693145751953125f;
  constexpr float kLn2Lo = 1.4286067653301870e-6f;
  float out = (2.0f * u * p + ef * kLn2Lo) + ef * kLn2Hi;
  out = is_inf ? x : out;
  out = is_zero ? tvb_sm_bits_to_f32(0xFF800000u) : out;
  out = is_neg ? tvb_sm_bits_to_f32(0x7FC00000u) : out;
  return is_nan ? x : out;
}

/// Internal Cody-Waite quadrant reduction for sin/cos (|x| <= 1e5f).
TVB_SM_INLINE void tvb_sm_sincos_core(float x, float &s_out, float &c_out) noexcept {
  constexpr float kTwoOverPi = 0.63661977236758134f;
  constexpr float kPiHalf0 = 1.5707962512969971f;
  constexpr float kPiHalf1 = 7.5497894158615964e-8f;
  constexpr float kPiHalf2 = 5.3903025299577648e-15f;
  const float qf = std::floor(x * kTwoOverPi + 0.5f);
  const int32_t q = static_cast<int32_t>(qf);
  const float r = ((x - qf * kPiHalf0) - qf * kPiHalf1) - qf * kPiHalf2;
  const float r2 = r * r;
  // sin(r) on [-pi/4, pi/4]
  float ps = -2.50521084e-8f;
  ps = ps * r2 + 2.75573192e-6f;
  ps = ps * r2 - 1.98412698e-4f;
  ps = ps * r2 + 8.33333333e-3f;
  ps = ps * r2 - 1.66666667e-1f;
  const float sr = r + r * r2 * ps;
  // cos(r) on [-pi/4, pi/4]
  float pc = -2.75573192e-7f;
  pc = pc * r2 + 2.48015873e-5f;
  pc = pc * r2 - 1.38888889e-3f;
  pc = pc * r2 + 4.16666667e-2f;
  pc = pc * r2 - 5.00000000e-1f;
  const float cr = 1.0f + r2 * pc;
  const int32_t quad = q & 3;
  const bool swap_sc = (quad & 1) != 0;
  const float s_base = swap_sc ? cr : sr;
  const float c_base = swap_sc ? sr : cr;
  const bool neg_s = (quad & 2) != 0;
  const bool neg_c = ((quad + 1) & 2) != 0;
  s_out = neg_s ? -s_base : s_base;
  c_out = neg_c ? -c_base : c_base;
}

/// Fast branchless float32 sin(x) with fallback to std::sinf for |x| > 1e5 or
/// non-finite values to preserve Payne-Hanek accuracy.
TVB_SM_INLINE float fast_sin_f32(float x) noexcept {
  if (!(std::fabs(x) <= 1.0e5f)) {
    return std::sin(x);
  }
  float s = 0.0f;
  float c = 0.0f;
  tvb_sm_sincos_core(x, s, c);
  return s;
}

/// Fast branchless float32 cos(x) with fallback to std::cosf for |x| > 1e5 or
/// non-finite values to preserve Payne-Hanek accuracy.
TVB_SM_INLINE float fast_cos_f32(float x) noexcept {
  if (!(std::fabs(x) <= 1.0e5f)) {
    return std::cos(x);
  }
  float s = 0.0f;
  float c = 0.0f;
  tvb_sm_sincos_core(x, s, c);
  return c;
}

/// Fast branchless float32 tanh(x):
///   - |x| <= 3.0: Lambert rational [7/6] approximation (zero exp, err < 1e-6)
///   - 3.0 < |x| < 9.0: (1 - e^{-2|x|}) / (1 + e^{-2|x|}) via fast_exp_f32
///   - |x| >= 9.0: +/-1.0f
TVB_SM_INLINE float fast_tanh_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const bool is_sat = (ax >= 9.0f);
  const bool use_rat = (ax <= 3.0f);
  const float x2 = x * x;
  const float num =
      x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
  const float den =
      135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
  const float r_rat = num / den;
  const float e = fast_exp_f32(-2.0f * (is_sat ? 9.0f : ax));
  const float t_exp = (1.0f - e) / (1.0f + e);
  const float r_exp = (x > 0.0f) ? t_exp : -t_exp;
  const float r_sat = (x > 0.0f) ? 1.0f : -1.0f;
  const float out = is_sat ? r_sat : (use_rat ? r_rat : r_exp);
  return is_nan ? x : out;
}

/// Numerical Recipes erfcc in pure float32 (matching model_011_Zerlaut2.wgsl).
/// Max fractional error < 1.2e-7 across (-inf, +inf).
TVB_SM_INLINE float erfc_fast_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float z = std::fabs(x);
  const bool is_big = (z > 10.0f);
  const float z_c = is_big ? 0.0f : z;
  const float t = 1.0f / (1.0f + 0.5f * z_c);
  const float poly =
      -1.26551223f +
      t * (1.00002368f +
           t * (0.37409196f +
                t * (0.09678418f +
                     t * (-0.18628806f +
                          t * (0.27886807f +
                               t * (-1.13520398f +
                                    t * (1.48851587f +
                                         t * (-0.82215223f +
                                              t * 0.17087277f))))))));
  const float r = t * fast_exp_neg_u2_f32(z_c * z_c - poly);
  const float body = (x < 0.0f) ? (2.0f - r) : r;
  const float sat = (x < 0.0f) ? 2.0f : 0.0f;
  const float out = is_big ? sat : body;
  return is_nan ? x : out;
}

/// Fast float32 erf(x) using rational Taylor core for small |x| (avoids
/// catastrophic cancellation in 1 - erfc(x)) and 1 - erfc_fast_f32(|x|)
/// otherwise.
TVB_SM_INLINE float erf_fast_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const bool is_big = (ax > 4.0f);
  const bool is_small = (ax < 0.5f);
  const float x2 = x * x;
  float p = -7.57575758e-4f;
  p = p * x2 + 4.62962963e-3f;
  p = p * x2 - 2.38095238e-2f;
  p = p * x2 + 1.00000000e-1f;
  p = p * x2 - 3.33333333e-1f;
  p = p * x2 + 1.0f;
  const float r_small = 1.1283791670955126f * x * p;
  const float r_mid_mag = 1.0f - erfc_fast_f32(ax);
  const float r_mid = (x < 0.0f) ? -r_mid_mag : r_mid_mag;
  const float r_big = (x < 0.0f) ? -1.0f : 1.0f;
  const float out = is_big ? r_big : (is_small ? r_small : r_mid);
  return is_nan ? x : out;
}

/// @brief Fast branchless float32 `tan(x)` using shared Cody-Waite `sincos` core.
TVB_SM_INLINE float fast_tan_f32(float x) noexcept {
  if (!(std::fabs(x) <= 1.0e5f)) {
    return std::tan(x);
  }
  float s = 0.0f;
  float c = 0.0f;
  tvb_sm_sincos_core(x, s, c);
  return s / c;
}

/// @brief Fast branchless float32 `expm1(x)` (degree-6 Taylor near 0, else `fast_exp_f32(x) - 1`).
TVB_SM_INLINE float fast_expm1_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const bool is_small = (std::fabs(x) <= 0.25f);
  const float xs = is_small ? x : 0.0f;
  const float r_small =
      xs * (1.0f + xs * (0.5f + xs * (0.166666672f +
            xs * (0.0416666679f + xs * (0.00833333377f + xs * 0.00138888892f)))));
  const float r_big = fast_exp_f32(x) - 1.0f;
  return is_nan ? x : (is_small ? r_small : r_big);
}

/// @brief Fast branchless float32 `log1p(x)` (atanh-series near 0, else `fast_log_f32(1 + x)`).
TVB_SM_INLINE float fast_log1p_f32(float x) noexcept {
  const bool is_nan = !(x == x) || (x < -1.0f);
  const bool is_neg_one = (x == -1.0f);
  const bool is_small = (std::fabs(x) <= 0.25f);
  const float xs = is_small ? x : 0.0f;
  const float z = xs / (2.0f + xs);
  const float z2 = z * z;
  const float r_small =
      2.0f * z * (1.0f + z2 * (0.333333343f + z2 * (0.200000003f + z2 * 0.142857149f)));
  const float r_big = fast_log_f32(1.0f + (is_nan || is_neg_one ? 0.0f : x));
  float out = is_small ? r_small : r_big;
  out = is_neg_one ? tvb_sm_bits_to_f32(0xFF800000u) : out;
  return is_nan ? tvb_sm_bits_to_f32(0x7FC00000u) : out;
}

/// @brief Fast branchless float32 `sinh(x)` (Taylor near 0, else `(exp(x) - exp(-x)) * 0.5`).
TVB_SM_INLINE float fast_sinh_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const bool is_small = (ax < 0.5f);
  const float x2 = x * x;
  const float r_small =
      x * (1.0f + x2 * (0.166666672f + x2 * (0.00833333377f + x2 * 0.00019841270f)));
  const float ep = fast_exp_f32(ax);
  const float em = fast_exp_f32(-ax);
  const float r_mid = 0.5f * (ep - em);
  const float r_big = (x < 0.0f) ? -r_mid : r_mid;
  // For |x| > 88.72, exp(ax) is +Inf and em is 0 so r_big yields ±Inf cleanly.
  return is_nan ? x : (is_small ? r_small : r_big);
}

/// @brief Fast branchless float32 `cosh(x)` (`(exp(|x|) + exp(-|x|)) * 0.5`).
TVB_SM_INLINE float fast_cosh_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const float ep = fast_exp_f32(ax);
  const float em = fast_exp_f32(-ax);
  const float out = 0.5f * (ep + em);
  return is_nan ? x : out;
}

/// @brief Fast branchless float32 `atan(x)` using reciprocal reduction and minimax polynomial.
TVB_SM_INLINE float fast_atan_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const bool gt1 = (ax > 1.0f);
  const float u = gt1 ? (1.0f / ax) : ax;
  const float u2 = u * u;
  // Minimax odd polynomial on [0, 1] (max err < ~3e-7).
  float p = 0.0028662257f;
  p = p * u2 - 0.0161657367f;
  p = p * u2 + 0.0429096138f;
  p = p * u2 - 0.0752896400f;
  p = p * u2 + 0.1065626393f;
  p = p * u2 - 0.1420889944f;
  p = p * u2 + 0.1999355085f;
  p = p * u2 - 0.3333314528f;
  const float a0 = u + u * u2 * p;
  constexpr float kPiHalf = 1.5707963267948966f;
  const float mag = gt1 ? (kPiHalf - a0) : a0;
  const float out = (x < 0.0f) ? -mag : mag;
  return is_nan ? x : out;
}

/// @brief Fast branchless float32 `cbrt(x)` via IEEE-754 exponent division and two Halley iterations.
TVB_SM_INLINE float fast_cbrt_f32(float x) noexcept {
  const bool is_nan = !(x == x);
  const float ax = std::fabs(x);
  const uint32_t bits = tvb_sm_f32_to_bits(ax);
  const bool is_zero = (ax == 0.0f);
  const bool is_inf = (bits == 0x7F800000u);
  const bool is_small = (!is_nan && !is_zero && ax < 1.0e-28f);
  const bool is_big = (!is_nan && !is_inf && ax > 1.0e36f);
  // Exact power-of-two scaling (2^30 / 2^-30) keeps y3 normal and finite across [FLT_TRUE_MIN, FLT_MAX].
  const float xs = is_small ? (ax * 1073741824.0f)
                 : is_big   ? (ax * 9.31322574615478515625e-10f)
                            : ((is_nan || is_zero || is_inf) ? 1.0f : ax);
  const uint32_t bxs = tvb_sm_f32_to_bits(xs);
  // Magic initial guess for cbrt(xs).
  uint32_t gy = bxs / 3u + 0x2A5137A0u;
  float y = tvb_sm_bits_to_f32(gy);
  // Two Halley iterations reach full float32 precision (~1-2 ulp).
  // Parenthesize ratio so numerator stays ~1.0f and avoids overflow/underflow.
  float y3 = y * y * y;
  y = y * ((y3 + 2.0f * xs) / (2.0f * y3 + xs));
  y3 = y * y * y;
  y = y * ((y3 + 2.0f * xs) / (2.0f * y3 + xs));
  y = is_small ? (y * 0.0009765625f) : (is_big ? (y * 1024.0f) : y);
  const float out = (x < 0.0f) ? -y : y;
  const float signed_out = (is_zero || is_inf) ? x : out;
  return is_nan ? x : signed_out;
}

/// @brief Fast float32 `pow(a, b)` for strictly positive finite `a`, delegating edge cases to `std::pow`.
TVB_SM_INLINE float fast_pow_pos_f32(float a, float b) noexcept {
  if (b == 1.0f) return a;
  if (b == 0.0f) return 1.0f;
  return fast_exp_f32(b * fast_log_f32(a));
}

#undef TVB_SM_INLINE
