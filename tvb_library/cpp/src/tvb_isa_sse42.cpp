// SSE4.2 multi-ISA kernel translation unit for TVB C++ backend.
// Compiled with -O3 -msse4.2 -mno-fma -ffp-contract=off -fno-lto (GCC/Clang)
// or /O2 /fp:precise /GL- (MSVC).
//
// CRITICAL B15 INVARIANT:
//   - NEVER include tvb_abi.hpp, tvb_isa_probe.hpp, tvb_dfuns.hpp, <complex>,
//     <string>, <stdexcept>, or <vector>.
//   - All standard headers are included at file scope BEFORE `namespace {`.
//   - All C++ helpers and generated template kernels live inside an anonymous
//     namespace (100% internal linkage, zero COMDAT / weak-symbol merging with
//     baseline or AVX2 TUs).
//   - Export ONLY plain extern "C" entry points.

/// @file tvb_isa_sse42.cpp
/// @brief Isolated SSE4.2 multi-ISA kernel translation unit exporting plain C entry points.

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#define TVB_ISA_ISOLATED_TU 1

#include "tvb/models/tvb_neural_ode_desc.hpp"

struct tvb_expr_instr_pod {
  uint8_t op;
  uint32_t dst;
  uint32_t a;
  uint32_t b;
  uint32_t c;
};

struct tvb_expr_vm_desc {
  const tvb_expr_instr_pod *instrs;
  const float *consts_f32;
  const uint32_t *out_regs;
  int n_instrs;
  int n_const_instrs;
  int n_parm_instrs;
  int n_parm_compute_end;
  int n_svar;
  int n_regs;
  int n_consts;
  int strict_ieee;
};

static_assert(std::is_standard_layout_v<tvb_expr_instr_pod>,
              "tvb_expr_instr_pod must be standard-layout");
static_assert(std::is_trivially_copyable_v<tvb_expr_instr_pod>,
              "tvb_expr_instr_pod must be trivially copyable");
static_assert(std::is_standard_layout_v<tvb_expr_vm_desc>,
              "tvb_expr_vm_desc must be standard-layout");
static_assert(std::is_trivially_copyable_v<tvb_expr_vm_desc>,
              "tvb_expr_vm_desc must be trivially copyable");

namespace {

#include "tvb/core/tvb_dual.hpp"

#ifdef TVB_HAVE_GEN_KERNELS_HPP
#include "models_kernels_gen.hpp"
#endif

#include "tvb/models/tvb_handwritten_dfuns.inc"
#include "tvb/models/tvb_neural_ode_kernel.inc"

template <int W>
int dfun_dispatch_all(int model_id, int n_node, int n_modes, int n_parm,
                      int n_svar, int n_cvar, const float *x, const float *c,
                      const float *p, const float *derived, const float *lc,
                      int n_lc, float *dx) {
  (void)n_svar;
  (void)n_lc;
  if (model_id >= 100) {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        if (!tvb::gen::dfun_gen_dispatch<W>(model_id, dx, x, j, m, n_node,
                                            n_modes, c, p, n_parm, derived,
                                            lc)) {
          return 0;
        }
      }
    }
    return 1;
#else
    (void)n_node;
    (void)n_modes;
    (void)n_parm;
    (void)n_cvar;
    (void)x;
    (void)c;
    (void)p;
    (void)derived;
    (void)lc;
    (void)dx;
    return 0;
#endif
  }
  switch (model_id) {
    case 0:
#ifdef TVB_HAVE_GEN_KERNELS_HPP
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_mpr_legacy<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, n_cvar,
                             lc);
        }
      }
      return 1;
#else
      return 0;
#endif
    case 10:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut1<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case 11:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut2<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case 12:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_crbl<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm);
        }
      }
      return 1;
    default:
      return 0;
  }
}

float dot_probe_impl(const float *a, const float *b, size_t n) {
  float acc = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float prod = a[i] * b[i];
    acc += prod;
  }
  return acc;
}

template <int W>
int heun_fused_dispatch_all(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
  return heun_fused_mpr_kionex<W>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
#else
  (void)model_id; (void)n_node; (void)n_parm; (void)n_svar; (void)n_cvar;
  (void)dt; (void)n_sub; (void)H_cap; (void)ring_slot0; (void)n_hc;
  (void)hist_cvars; (void)store_mid_xi; (void)sv_lo; (void)sv_hi;
  (void)n_clamp; (void)clamp_idx; (void)clamp_val; (void)x; (void)xi_mid;
  (void)c0; (void)c1; (void)p; (void)nz0; (void)nz1; (void)ring;
  (void)lane_nonfinite; (void)substep_policy;
  return 0;
#endif
}

template <int TileW>
void expr_eval_reg_tile(const tvb_expr_instr_pod *__restrict instrs,
                        float *__restrict reg, int start_idx, int end_idx,
                        int lw, int strict_ieee, double t_ms) {
  const size_t lw_s = static_cast<size_t>(lw);
  for (int idx = start_idx; idx < end_idx; ++idx) {
    const tvb_expr_instr_pod &ins = instrs[idx];
    float *dst = reg + static_cast<size_t>(ins.dst) * lw_s;
    const float *a = reg + static_cast<size_t>(ins.a) * lw_s;
    const float *b = reg + static_cast<size_t>(ins.b) * lw_s;
    const float *c = reg + static_cast<size_t>(ins.c) * lw_s;
    switch (ins.op) {
      case 5: { // Neg
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = -a[l];
        break;
      }
      case 6: { // Not
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] == 0.0f) ? 1.0f : 0.0f;
        break;
      }
      case 7: { // Sqr
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = a[l] * a[l];
        break;
      }
      case 8: { // Exp
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_exp_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::exp(a[l]);
        }
        break;
      }
      case 9: { // Log
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_log_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::log(a[l]);
        }
        break;
      }
      case 10: { // Log10
        if (!strict_ieee) {
          constexpr float kInvLn10 = 0.43429448190325182f;
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_log_f32(a[l]) * kInvLn10;
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::log10(a[l]);
        }
        break;
      }
      case 11: { // Log1p
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_log1p_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::log1p(a[l]);
        }
        break;
      }
      case 12: { // Expm1
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_expm1_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::expm1(a[l]);
        }
        break;
      }
      case 13: { // Sqrt
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::sqrt(a[l]);
        break;
      }
      case 14: { // Cbrt
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_cbrt_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::cbrt(a[l]);
        }
        break;
      }
      case 15: { // Sin
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_sin_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::sin(a[l]);
        }
        break;
      }
      case 16: { // Cos
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_cos_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::cos(a[l]);
        }
        break;
      }
      case 17: { // Tan
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_tan_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::tan(a[l]);
        }
        break;
      }
      case 18: { // Tanh
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_tanh_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::tanh(a[l]);
        }
        break;
      }
      case 19: { // Sinh
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_sinh_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::sinh(a[l]);
        }
        break;
      }
      case 20: { // Cosh
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_cosh_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::cosh(a[l]);
        }
        break;
      }
      case 21: { // Atan
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = fast_atan_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::atan(a[l]);
        }
        break;
      }
      case 22: { // Asin
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::asin(a[l]);
        break;
      }
      case 23: { // Acos
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::acos(a[l]);
        break;
      }
      case 24: { // Abs
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::fabs(a[l]);
        break;
      }
      case 25: { // Floor
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::floor(a[l]);
        break;
      }
      case 26: { // Ceil
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::ceil(a[l]);
        break;
      }
      case 27: { // Sign
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) {
          const float v = a[l];
          dst[l] = std::isnan(v) ? v : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f));
        }
        break;
      }
      case 28: { // Erf
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = erf_fast_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::erf(a[l]);
        }
        break;
      }
      case 29: { // Erfc
        if (!strict_ieee) {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = erfc_fast_f32(a[l]);
        } else {
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = std::erfc(a[l]);
        }
        break;
      }
      case 30: { // Isnan
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::isnan(a[l]) ? 1.0f : 0.0f;
        break;
      }
      case 31: { // Isinf
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::isinf(a[l]) ? 1.0f : 0.0f;
        break;
      }
      case 32: { // Isfinite
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::isfinite(a[l]) ? 1.0f : 0.0f;
        break;
      }
      case 33: { // Add
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = a[l] + b[l];
        break;
      }
      case 34: { // Sub
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = a[l] - b[l];
        break;
      }
      case 35: { // Mul
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = a[l] * b[l];
        break;
      }
      case 36: { // Div
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = a[l] / b[l];
        break;
      }
      case 37: { // Pow
        const float b0 = b[0];
        bool ub = (TileW > 0);
        for (int l = 1; l < TileW; ++l) { if (b[l] != b0) { ub = false; break; } }
        if (ub && std::isfinite(b0)) {
          if (b0 == 0.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = 1.0f;
            break;
          }
          if (b0 == 1.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = a[l];
            break;
          }
          if (b0 == 2.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = a[l] * a[l];
            break;
          }
          if (b0 == 3.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = a[l] * a[l] * a[l];
            break;
          }
          if (b0 == -1.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = 1.0f / a[l];
            break;
          }
          if (b0 == -2.0f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = 1.0f / (a[l] * a[l]);
            break;
          }
          if (b0 == 0.5f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) {
              const float v = a[l];
              dst[l] = (v == 0.0f) ? 0.0f : ((v == -HUGE_VALF) ? HUGE_VALF : std::sqrt(v));
            }
            break;
          }
          if (b0 == -0.5f) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) {
              const float v = a[l];
              dst[l] = (v == 0.0f) ? HUGE_VALF : ((v == -HUGE_VALF) ? 0.0f : (1.0f / std::sqrt(v)));
            }
            break;
          }
          if (std::fabs(b0) <= 16.0f && std::floor(b0) == b0) {
            const int en = static_cast<int>(std::fabs(b0));
            const bool neg = (b0 < 0.0f);
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) {
              float base = a[l], res = 1.0f;
              int e = en;
              while (e > 0) { if (e & 1) res *= base; base *= base; e >>= 1; }
              dst[l] = neg ? (1.0f / res) : res;
            }
            break;
          }
        }
        if (!strict_ieee) {
          bool ap = true;
          for (int l = 0; l < TileW; ++l) {
            if (!(a[l] > 0.0f && std::isfinite(a[l]) && std::isfinite(b[l]))) { ap = false; break; }
          }
          if (ap) {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = fast_pow_pos_f32(a[l], b[l]);
            break;
          }
        }
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::pow(a[l], b[l]);
        break;
      }
      case 38: { // Fmod
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::fmod(a[l], b[l]);
        break;
      }
      case 39: { // Atan2
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::atan2(a[l], b[l]);
        break;
      }
      case 40: { // Copysign
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::copysign(a[l], b[l]);
        break;
      }
      case 41: { // Hypot
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = std::hypot(a[l], b[l]);
        break;
      }
      case 42: { // Min
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) {
          dst[l] = (std::isnan(a[l]) || std::isnan(b[l]))
                       ? __builtin_nanf("")
                       : ((a[l] < b[l]) ? a[l] : b[l]);
        }
        break;
      }
      case 43: { // Max
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) {
          dst[l] = (std::isnan(a[l]) || std::isnan(b[l]))
                       ? __builtin_nanf("")
                       : ((a[l] > b[l]) ? a[l] : b[l]);
        }
        break;
      }
      case 44: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] < b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 45: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] <= b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 46: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] > b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 47: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] >= b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 48: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] == b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 49: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] != b[l]) ? 1.0f : 0.0f;
        break;
      }
      case 50: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] != 0.0f && b[l] != 0.0f) ? 1.0f : 0.0f;
        break;
      }
      case 51: {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] != 0.0f || b[l] != 0.0f) ? 1.0f : 0.0f;
        break;
      }
      case 52: { // Where
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = (a[l] != 0.0f) ? b[l] : c[l];
        break;
      }
      case 53: { // Clip
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) {
          if (std::isnan(a[l]) || std::isnan(b[l]) || std::isnan(c[l])) {
            dst[l] = __builtin_nanf("");
          } else {
            const float clo = (a[l] > b[l]) ? a[l] : b[l];
            dst[l] = (clo < c[l]) ? clo : c[l];
          }
        }
        break;
      }
      case 54: { // Time
        const float tv = static_cast<float>(t_ms);
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = tv;
        break;
      }
      case 55: { // TimeMod
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) {
          const double per = static_cast<double>(a[l]);
          const double onset = static_cast<double>(b[l]);
          if (per > 0.0 && std::isfinite(per) && std::isfinite(onset)) {
            const double dt_rel = t_ms - onset;
            dst[l] = static_cast<float>(dt_rel - std::floor(dt_rel / per) * per);
          } else {
            dst[l] = 0.0f;
          }
        }
        break;
      }
      default: break;
    }
  }
}

template <int TileW>
void expr_eval_w1_tile(const tvb_expr_vm_desc *desc, float *__restrict reg,
                       float *dx, const float *x, size_t nm0, size_t nm_total,
                       int n_modes, const float *__restrict c,
                       const float *__restrict p, int n_parm,
                       const float *__restrict lc, int n_lc, int n_cvar,
                       size_t &node_cur, int &mode_cur, double t_ms) {
  constexpr int kRegStride = 16;
  constexpr size_t kRegStrideS = 16u;
  const int parm_end = desc->n_const_instrs + desc->n_parm_instrs;
  const int total_instrs = desc->n_instrs;
  size_t tile_p_base[TileW]{};
  if (p != nullptr && desc->n_parm_instrs > 0) {
    const size_t n_parm_s = static_cast<size_t>(n_parm);
    if (n_modes == 1) {
      for (int l = 0; l < TileW; ++l) tile_p_base[l] = (nm0 + static_cast<size_t>(l)) * n_parm_s;
    } else {
      for (int l = 0; l < TileW; ++l) {
        tile_p_base[l] = node_cur * n_parm_s;
        if (++mode_cur == n_modes) { mode_cur = 0; ++node_cur; }
      }
    }
  }
  for (int idx = desc->n_const_instrs; idx < parm_end; ++idx) {
    const tvb_expr_instr_pod &ins = desc->instrs[idx];
    const int pk = static_cast<int>(ins.a);
    float *__restrict dst = reg + static_cast<size_t>(ins.dst) * kRegStrideS;
    if (p != nullptr && pk < n_parm) {
      const size_t pk_s = static_cast<size_t>(pk);
      for (int l = 0; l < TileW; ++l) dst[l] = p[tile_p_base[l] + pk_s];
    } else {
      #pragma omp simd
      for (int l = 0; l < TileW; ++l) dst[l] = 0.0f;
    }
  }
  // Start at parm_end (not n_parm_compute_end / body_start) because lanes in a
  // W=1 node tile may belong to distinct nodes, so Tier 2b must execute per tile.
  for (int idx = parm_end; idx < total_instrs;) {
    const tvb_expr_instr_pod &ins = desc->instrs[idx];
    if (ins.op == 1 || ins.op == 2 || ins.op == 4) {
      float *__restrict dst = reg + static_cast<size_t>(ins.dst) * kRegStrideS;
      if (ins.op == 1) {
        const float *__restrict src = x + static_cast<size_t>(ins.a) * nm_total + nm0;
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = src[l];
      } else if (ins.op == 2 && c != nullptr && static_cast<int>(ins.a) < n_cvar) {
        const float *__restrict src = c + static_cast<size_t>(ins.a) * nm_total + nm0;
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = src[l];
      } else if (ins.op == 4 && lc != nullptr && static_cast<int>(ins.a) < n_lc) {
        const float *__restrict src = lc + static_cast<size_t>(ins.a) * nm_total + nm0;
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = src[l];
      } else {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = 0.0f;
      }
      ++idx;
      continue;
    }
    int run_end = idx + 1;
    while (run_end < total_instrs) {
      const uint8_t op = desc->instrs[run_end].op;
      if (op == 1 || op == 2 || op == 4) break;
      ++run_end;
    }
    expr_eval_reg_tile<TileW>(desc->instrs, reg, idx, run_end, kRegStride,
                              desc->strict_ieee, t_ms);
    idx = run_end;
  }
  for (int sv = 0; sv < desc->n_svar; ++sv) {
    const float *__restrict src = reg + static_cast<size_t>(desc->out_regs[sv]) * kRegStrideS;
    float *__restrict dst = dx + static_cast<size_t>(sv) * nm_total + nm0;
    #pragma omp simd
    for (int l = 0; l < TileW; ++l) dst[l] = src[l];
  }
}

template <int W>
int expr_vm_eval_simd_w(const tvb_expr_vm_desc *desc, float *dx, const float *x,
                        int n_node, int n_modes, const float *c, const float *p,
                        int n_parm, const float *lc, int n_lc, int n_cvar,
                        double t_ms) {
  if (desc == nullptr || desc->instrs == nullptr || desc->out_regs == nullptr) {
    return 0;
  }
  // Phase-order invariant: Const (0) and Parm (3) must precede parm_end, all
  // opcodes past parm_end must be valid [1..55] excluding Const/Parm, and
  // Tier 2b [parm_end, body_start) must exclude Time (54) / TimeMod (55).
  const int parm_end_chk = desc->n_const_instrs + desc->n_parm_instrs;
  if (desc->n_const_instrs < 0 || desc->n_parm_instrs < 0 ||
      parm_end_chk > desc->n_instrs) {
    return 0;
  }
  for (int idx = parm_end_chk; idx < desc->n_instrs; ++idx) {
    const uint8_t op = desc->instrs[idx].op;
    if (op == 0 || op == 3 || op > 55) return 0;
  }
  const int tier2b_end_chk = (desc->n_parm_compute_end > parm_end_chk)
                                 ? std::min(desc->n_parm_compute_end, desc->n_instrs)
                                 : parm_end_chk;
  for (int idx = parm_end_chk; idx < tier2b_end_chk; ++idx) {
    const uint8_t op = desc->instrs[idx].op;
    if (op == 54 || op == 55) return 0;
  }
  if (n_node <= 0 || n_modes <= 0) return 1;
  const int stride = (W == 1) ? 16 : W;
  const size_t stride_s = static_cast<size_t>(stride);
  constexpr size_t kStackFloats = 4096u;
  alignas(64) float stack_buf[kStackFloats];
  const size_t need = static_cast<size_t>(desc->n_regs > 0 ? desc->n_regs : 1) * stride_s;
  float *heap_buf = nullptr;
  float *reg = stack_buf;
  if (need > kStackFloats) {
    heap_buf = static_cast<float *>(std::malloc(need * sizeof(float)));
    if (heap_buf == nullptr) return 0;
    reg = heap_buf;
  }
  for (int idx = 0; idx < desc->n_const_instrs; ++idx) {
    const tvb_expr_instr_pod &ins = desc->instrs[idx];
    const float cv = desc->consts_f32[ins.a];
    float *__restrict dst = reg + static_cast<size_t>(ins.dst) * stride_s;
    #pragma omp simd
    for (size_t l = 0; l < stride_s; ++l) dst[l] = cv;
  }
  if constexpr (W == 1) {
    const size_t nm_total = static_cast<size_t>(n_node) * static_cast<size_t>(n_modes);
    size_t nm0 = 0u, node_cur = 0u;
    int mode_cur = 0;
    for (; nm0 + 16u <= nm_total; nm0 += 16u) {
      expr_eval_w1_tile<16>(desc, reg, dx, x, nm0, nm_total, n_modes, c, p,
                            n_parm, lc, n_lc, n_cvar, node_cur, mode_cur, t_ms);
    }
    for (; nm0 + 4u <= nm_total; nm0 += 4u) {
      expr_eval_w1_tile<4>(desc, reg, dx, x, nm0, nm_total, n_modes, c, p,
                           n_parm, lc, n_lc, n_cvar, node_cur, mode_cur, t_ms);
    }
    for (; nm0 < nm_total; ++nm0) {
      expr_eval_w1_tile<1>(desc, reg, dx, x, nm0, nm_total, n_modes, c, p,
                           n_parm, lc, n_lc, n_cvar, node_cur, mode_cur, t_ms);
    }
  } else {
    const size_t nm = static_cast<size_t>(n_modes);
    const size_t nm_stride = static_cast<size_t>(n_node) * nm * stride_s;
    const int parm_end = desc->n_const_instrs + desc->n_parm_instrs;
    const int body_start = (desc->n_parm_compute_end > parm_end)
                               ? desc->n_parm_compute_end
                               : parm_end;
    const int total_instrs = desc->n_instrs;
    for (int node = 0; node < n_node; ++node) {
      for (int idx = desc->n_const_instrs; idx < parm_end; ++idx) {
        const tvb_expr_instr_pod &ins = desc->instrs[idx];
        const int pk = static_cast<int>(ins.a);
        float *__restrict dst = reg + static_cast<size_t>(ins.dst) * stride_s;
        if (p != nullptr && pk < n_parm) {
          const float *__restrict src =
              p + (static_cast<size_t>(node) * static_cast<size_t>(n_parm) +
                   static_cast<size_t>(pk)) * stride_s;
          #pragma omp simd
          for (int l = 0; l < W; ++l) dst[l] = src[l];
        } else {
          #pragma omp simd
          for (int l = 0; l < W; ++l) dst[l] = 0.0f;
        }
      }
      if (body_start > parm_end) {
        // Tier 2b hoists pure Const+Parm ops (is_tier2b_op excludes Time/TimeMod), so t_ms = 0.0 is unused.
        expr_eval_reg_tile<W>(desc->instrs, reg, parm_end, body_start, W,
                              desc->strict_ieee, 0.0);
      }
      for (int mode = 0; mode < n_modes; ++mode) {
        const size_t nm_off =
            (static_cast<size_t>(node) * nm + static_cast<size_t>(mode)) * stride_s;
        for (int idx = body_start; idx < total_instrs;) {
          const tvb_expr_instr_pod &ins = desc->instrs[idx];
          if (ins.op == 1 || ins.op == 2 || ins.op == 4) {
            float *__restrict dst = reg + static_cast<size_t>(ins.dst) * stride_s;
            if (ins.op == 1) {
              const float *__restrict src = x + static_cast<size_t>(ins.a) * nm_stride + nm_off;
              #pragma omp simd
              for (int l = 0; l < W; ++l) dst[l] = src[l];
            } else if (ins.op == 2 && c != nullptr && static_cast<int>(ins.a) < n_cvar) {
              const float *__restrict src = c + static_cast<size_t>(ins.a) * nm_stride + nm_off;
              #pragma omp simd
              for (int l = 0; l < W; ++l) dst[l] = src[l];
            } else if (ins.op == 4 && lc != nullptr && static_cast<int>(ins.a) < n_lc) {
              const float *__restrict src = lc + static_cast<size_t>(ins.a) * nm_stride + nm_off;
              #pragma omp simd
              for (int l = 0; l < W; ++l) dst[l] = src[l];
            } else {
              #pragma omp simd
              for (int l = 0; l < W; ++l) dst[l] = 0.0f;
            }
            ++idx;
            continue;
          }
          int run_end = idx + 1;
          while (run_end < total_instrs) {
            const uint8_t op = desc->instrs[run_end].op;
            if (op == 1 || op == 2 || op == 4) break;
            ++run_end;
          }
          expr_eval_reg_tile<W>(desc->instrs, reg, idx, run_end, W,
                                desc->strict_ieee, t_ms);
          idx = run_end;
        }
        for (int sv = 0; sv < desc->n_svar; ++sv) {
          const float *__restrict src = reg + static_cast<size_t>(desc->out_regs[sv]) * stride_s;
          float *__restrict dst = dx + static_cast<size_t>(sv) * nm_stride + nm_off;
          #pragma omp simd
          for (int l = 0; l < W; ++l) dst[l] = src[l];
        }
      }
    }
  }
  if (heap_buf != nullptr) std::free(heap_buf);
  return 1;
}

}  // namespace

extern "C" {

/// @brief Compute a non-FMA single-precision dot product under SSE4.2 codegen.
float tvb_isa_dot_probe_sse42(const float *a, const float *b, size_t n) {
  return dot_probe_impl(a, b, n);
}

/// @brief Dispatch model dfun evaluation with SIMD width 1 (SSE4.2 TU).
int tvb_dfun_dispatch_w1_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<1>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

/// @brief Dispatch model dfun evaluation with SIMD width 4 (SSE4.2 TU).
int tvb_dfun_dispatch_w4_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<4>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

/// @brief Dispatch model dfun evaluation with SIMD width 8 (SSE4.2 TU).
int tvb_dfun_dispatch_w8_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<8>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

/// @brief Dispatch model dfun evaluation with SIMD width 16 (SSE4.2 TU).
int tvb_dfun_dispatch_w16_sse42(int model_id, int n_node, int n_modes,
                                int n_parm, int n_svar, int n_cvar,
                                const float *x, const float *c, const float *p,
                                const float *derived, const float *lc, int n_lc,
                                float *dx) {
  return dfun_dispatch_all<16>(model_id, n_node, n_modes, n_parm, n_svar,
                               n_cvar, x, c, p, derived, lc, n_lc, dx);
}

/// @brief Dispatch fused Heun stepping with SIMD width 1 (SSE4.2 TU).
int tvb_heun_fused_w1_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<1>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

/// @brief Dispatch fused Heun stepping with SIMD width 4 (SSE4.2 TU).
int tvb_heun_fused_w4_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<4>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

/// @brief Dispatch fused Heun stepping with SIMD width 8 (SSE4.2 TU).
int tvb_heun_fused_w8_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<8>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

/// @brief Dispatch fused Heun stepping with SIMD width 16 (SSE4.2 TU).
int tvb_heun_fused_w16_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<16>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

/// @brief Evaluate Neural ODE dfun with SIMD width 1 (SSE4.2 TU).
void tvb_neural_ode_dfun_w1_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<1>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

/// @brief Evaluate Neural ODE dfun with SIMD width 4 (SSE4.2 TU).
void tvb_neural_ode_dfun_w4_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<4>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

/// @brief Evaluate Neural ODE dfun with SIMD width 8 (SSE4.2 TU).
void tvb_neural_ode_dfun_w8_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<8>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

/// @brief Evaluate Neural ODE dfun with SIMD width 16 (SSE4.2 TU).
void tvb_neural_ode_dfun_w16_sse42(const tvb_neural_ode_desc *desc,
                                   const float *weights, int n_node,
                                   int n_modes, const float *x, const float *c,
                                   const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<16>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

/// @brief Evaluate ExprProgram with SIMD width 1 (SSE4.2 TU, node-parallel TileW=16).
int tvb_expr_vm_eval_w1_sse42(const tvb_expr_vm_desc *desc, float *dx,
                              const float *x, int n_node, int n_modes,
                              const float *c, const float *p, int n_parm,
                              const float *lc, int n_lc, int n_cvar,
                              double t_ms) {
  return expr_vm_eval_simd_w<1>(desc, dx, x, n_node, n_modes, c, p, n_parm,
                                lc, n_lc, n_cvar, t_ms);
}

/// @brief Evaluate ExprProgram with SIMD width 4 (SSE4.2 TU).
int tvb_expr_vm_eval_w4_sse42(const tvb_expr_vm_desc *desc, float *dx,
                              const float *x, int n_node, int n_modes,
                              const float *c, const float *p, int n_parm,
                              const float *lc, int n_lc, int n_cvar,
                              double t_ms) {
  return expr_vm_eval_simd_w<4>(desc, dx, x, n_node, n_modes, c, p, n_parm,
                                lc, n_lc, n_cvar, t_ms);
}

/// @brief Evaluate ExprProgram with SIMD width 8 (SSE4.2 TU).
int tvb_expr_vm_eval_w8_sse42(const tvb_expr_vm_desc *desc, float *dx,
                              const float *x, int n_node, int n_modes,
                              const float *c, const float *p, int n_parm,
                              const float *lc, int n_lc, int n_cvar,
                              double t_ms) {
  return expr_vm_eval_simd_w<8>(desc, dx, x, n_node, n_modes, c, p, n_parm,
                                lc, n_lc, n_cvar, t_ms);
}

/// @brief Evaluate ExprProgram with SIMD width 16 (SSE4.2 TU).
int tvb_expr_vm_eval_w16_sse42(const tvb_expr_vm_desc *desc, float *dx,
                               const float *x, int n_node, int n_modes,
                               const float *c, const float *p, int n_parm,
                               const float *lc, int n_lc, int n_cvar,
                               double t_ms) {
  return expr_vm_eval_simd_w<16>(desc, dx, x, n_node, n_modes, c, p, n_parm,
                                 lc, n_lc, n_cvar, t_ms);
}

}  // extern "C"
