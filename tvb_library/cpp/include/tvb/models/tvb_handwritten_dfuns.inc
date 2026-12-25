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
// Linkage-neutral hand-written dfun kernels shared across:
//   - tvb_dfuns.hpp       (included inside `namespace tvb`)
//   - tvb_isa_sse42.cpp   (included inside anonymous `namespace`)
//   - tvb_isa_avx2.cpp    (included inside anonymous `namespace`)
//
/// @file tvb_handwritten_dfuns.inc
/// @brief Linkage-neutral hand-written SIMD/AD `dfun` kernels and fused Heun
///        loops shared by `tvb_dfuns.hpp` and multi-ISA translation units.
//
// Every helper and template here has internal linkage (`static`) so including
// this file inside anonymous multi-ISA TUs leaks zero external/COMDAT symbols.
// Callers must include <cmath> and <cstddef> (and models_kernels_gen.hpp when
// TVB_HAVE_GEN_KERNELS_HPP is defined) prior to including this file.

#if defined(_MSC_VER) && !defined(__clang__)
#define TVB_HW_INLINE static __forceinline
#define TVB_HW_NOINLINE
#else
#define TVB_HW_INLINE static __attribute__((always_inline)) inline
#define TVB_HW_NOINLINE __attribute__((noinline))
#endif

#define TVB_HW_XOFF(sv)                                                    \
  (((size_t)(sv) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)
#define TVB_HW_COFF(cv)                                                    \
  (((size_t)(cv) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)
#define TVB_HW_LCOFF(ch)                                                   \
  (((size_t)(ch) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)

#include "tvb_simd_math.inc"

static inline bool tvb_hw_strict_ieee() noexcept {
  static const bool kStrict = []() noexcept -> bool {
    const char *env = ::getenv("TVB_STRICT_IEEE_DENORMALS");
    return (env != nullptr && env[0] == '1' && env[1] == '\0');
  }();
  return kStrict;
}

// ---- Analytical 2nd-order Taylor jet for Zerlaut TF (f32 fast SIMD tier) ----
// Mirrors model_011_Zerlaut2.wgsl (ZJet2F): 2 erfc calls total instead of 34
// finite-difference evaluations, zero 1e-7 cancellation, auto-vectorizes across W.
struct ZJet2F {
  float v, de, di, hee, hei, hii;
};

TVB_HW_INLINE ZJet2F zjf_const(float c) noexcept {
  return ZJet2F{c, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}
TVB_HW_INLINE ZJet2F zjf_add(const ZJet2F &a, const ZJet2F &b) noexcept {
  return ZJet2F{a.v + b.v, a.de + b.de, a.di + b.di,
                a.hee + b.hee, a.hei + b.hei, a.hii + b.hii};
}
TVB_HW_INLINE ZJet2F zjf_sub(const ZJet2F &a, const ZJet2F &b) noexcept {
  return ZJet2F{a.v - b.v, a.de - b.de, a.di - b.di,
                a.hee - b.hee, a.hei - b.hei, a.hii - b.hii};
}
TVB_HW_INLINE ZJet2F zjf_scale(const ZJet2F &a, float s) noexcept {
  return ZJet2F{a.v * s, a.de * s, a.di * s, a.hee * s, a.hei * s, a.hii * s};
}
TVB_HW_INLINE ZJet2F zjf_mul(const ZJet2F &a, const ZJet2F &b) noexcept {
  return ZJet2F{
      a.v * b.v,
      a.v * b.de + a.de * b.v,
      a.v * b.di + a.di * b.v,
      a.v * b.hee + a.hee * b.v + 2.0f * a.de * b.de,
      a.v * b.hei + a.hei * b.v + a.de * b.di + a.di * b.de,
      a.v * b.hii + a.hii * b.v + 2.0f * a.di * b.di};
}
TVB_HW_INLINE ZJet2F zjf_div(const ZJet2F &a, const ZJet2F &b) noexcept {
  const float inv = 1.0f / b.v;
  const float inv2 = inv * inv;
  const float rv = a.v * inv;
  const float rde = (a.de * b.v - a.v * b.de) * inv2;
  const float rdi = (a.di * b.v - a.v * b.di) * inv2;
  return ZJet2F{
      rv,
      rde,
      rdi,
      (a.hee - (2.0f * rde * b.de + rv * b.hee)) * inv,
      (a.hei - (rde * b.di + rdi * b.de + rv * b.hei)) * inv,
      (a.hii - (2.0f * rdi * b.di + rv * b.hii)) * inv};
}
/// @brief Second-order Taylor jet paired with mean membrane potential `muV`.
struct Z2TfOutF {
  ZJet2F tf;
  float muV;
};

/// @brief Scalar float32 transfer-function output paired with mean membrane potential `muV`.
struct Z1TfOutF {
  float tf;
  float muV;
};

TVB_HW_INLINE ZJet2F zjf_sqrt(const ZJet2F &a) noexcept {
  const float sv = fast_sqrt_pos_f32(a.v);
  // Guard d1/d2 below 1e-25f so d2 = -0.25 / a.v^(3/2) cannot overflow float32.
  const bool deriv_ok = (a.v > 1.0e-25f);
  const float d1 = deriv_ok ? (0.5f / sv) : 0.0f;
  const float d2 = deriv_ok ? (-d1 / (2.0f * a.v)) : 0.0f;
  return ZJet2F{
      sv,
      deriv_ok ? (d1 * a.de) : 0.0f,
      deriv_ok ? (d1 * a.di) : 0.0f,
      deriv_ok ? (d1 * a.hee + d2 * a.de * a.de) : 0.0f,
      deriv_ok ? (d1 * a.hei + d2 * a.de * a.di) : 0.0f,
      deriv_ok ? (d1 * a.hii + d2 * a.di * a.di) : 0.0f};
}
TVB_HW_INLINE ZJet2F zjf_erfc(const ZJet2F &u) noexcept {
  const bool is_nan = !(u.v == u.v);
  const float z = std::fabs(u.v);
  const bool is_big = (z > 10.0f);
  const float z_c = is_big ? 0.0f : z;
  const float u2 = z_c * z_c;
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
  const float r = t * fast_exp_neg_u2_f32(u2 - poly);
  const float body = (u.v < 0.0f) ? (2.0f - r) : r;
  const float sat = (u.v < 0.0f) ? 2.0f : 0.0f;
  const float val = is_nan ? u.v : (is_big ? sat : body);
  // Guard against 0 * ±inf = NaN when |u.v| is in the saturated tail.
  const bool big = is_big || (!is_nan && (u2 > 80.0f));
  const float d1 = big ? 0.0f : (-1.1283791670955126f * fast_exp_neg_u2_f32(u2));
  const float d2 = big ? 0.0f : (-2.0f * u.v * d1);
  return ZJet2F{
      val,
      big ? 0.0f : (d1 * u.de),
      big ? 0.0f : (d1 * u.di),
      big ? 0.0f : (d1 * u.hee + d2 * u.de * u.de),
      big ? 0.0f : (d1 * u.hei + d2 * u.de * u.di),
      big ? 0.0f : (d1 * u.hii + d2 * u.di * u.di)};
}

/// @brief Evaluate Zerlaut second-order transfer-function jet using register-resident polynomial coefficients.
TVB_HW_INLINE Z2TfOutF z2_TF_jet_f32(
    float gL, float Cm, float Qe, float te, float Ee, float Qi, float ti,
    float Ei, float ke_fac, float ki_fac, float Ke, float Ki,
    float Fe0, float Fi0, float Fe_ext, float Fi_ext, float wad, float E_L,
    float P0, float P1, float P2, float P3, float P4,
    float P5, float P6, float P7, float P8, float P9) noexcept {
  // Intentional upstream TVB-AdEx compatibility scaling (R456-BUG-V2-51):
  // matches zerlaut.py (`2*df*1e3`, `(df*1e3)^2`) and upstream
  // tvb_model_reference/src/Zerlaut.py:719-740, Zerlaut_gK_gNa.py:764-785,
  // Zerlaut_trial.py:742-763, which all Zerlaut2 demos/tests calibrate against.
  constexpr float kInvQ = 1.0e-3f;
  constexpr float kEps = 1.0e-6f;
  const ZJet2F Fe{Fe0, kInvQ, 0.0f, 0.0f, 0.0f, 0.0f};
  const ZJet2F Fi{Fi0, 0.0f, kInvQ, 0.0f, 0.0f, 0.0f};

  const ZJet2F fe = zjf_add(zjf_scale(zjf_add(Fe, zjf_const(kEps)), ke_fac),
                            zjf_const(Fe_ext * Ke));
  const ZJet2F fi = zjf_add(zjf_scale(zjf_add(Fi, zjf_const(kEps)), ki_fac),
                            zjf_const(Fi_ext * Ki));
  const ZJet2F muGe = zjf_scale(fe, Qe * te);
  const ZJet2F muGi = zjf_scale(fi, Qi * ti);
  const ZJet2F muG = zjf_add(zjf_const(gL), zjf_add(muGe, muGi));
  const ZJet2F inv_muG = zjf_div(zjf_const(1.0f), muG);
  const ZJet2F Tm = zjf_scale(inv_muG, Cm);
  const ZJet2F numV = zjf_sub(
      zjf_add(zjf_scale(muGe, Ee),
              zjf_add(zjf_scale(muGi, Ei), zjf_const(gL * E_L))),
      zjf_const(wad));
  const ZJet2F muV = zjf_mul(numV, inv_muG);

  const ZJet2F Ue =
      zjf_mul(zjf_scale(inv_muG, Qe), zjf_sub(zjf_const(Ee), muV));
  const ZJet2F Ui =
      zjf_mul(zjf_scale(inv_muG, Qi), zjf_sub(zjf_const(Ei), muV));
  const ZJet2F uete = zjf_scale(Ue, te);
  const ZJet2F uiti = zjf_scale(Ui, ti);
  const ZJet2F fe_ue2 = zjf_mul(fe, zjf_mul(uete, uete));
  const ZJet2F fi_ui2 = zjf_mul(fi, zjf_mul(uiti, uiti));
  const ZJet2F q_e = zjf_div(fe_ue2, zjf_add(zjf_const(te), Tm));
  const ZJet2F q_i = zjf_div(fi_ui2, zjf_add(zjf_const(ti), Tm));
  const ZJet2F sum_q = zjf_add(q_e, q_i);
  const ZJet2F sigV = zjf_sqrt(zjf_scale(sum_q, 0.5f));
  const ZJet2F tvn = zjf_add(fe_ue2, fi_ui2);
  const ZJet2F tV_div = zjf_div(tvn, sum_q);
  const bool tvd_nz = (sum_q.v != 0.0f);
  const ZJet2F tV = tvd_nz ? tV_div : zjf_const(1.0f);

  const ZJet2F TvN = zjf_scale(tV, gL / Cm);
  const ZJet2F V = zjf_scale(zjf_add(muV, zjf_const(60.0f)), 0.1f);
  const ZJet2F S = zjf_scale(zjf_sub(sigV, zjf_const(4.0f)), 1.0f / 6.0f);
  const ZJet2F T = zjf_sub(TvN, zjf_const(0.5f));

  ZJet2F Vth = zjf_const(P0);
  Vth = zjf_add(Vth, zjf_scale(V, P1));
  Vth = zjf_add(Vth, zjf_scale(S, P2));
  Vth = zjf_add(Vth, zjf_scale(T, P3));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, V), P4));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(S, S), P5));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(T, T), P6));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, S), P7));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, T), P8));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(S, T), P9));
  Vth = zjf_scale(Vth, 1000.0f);

  const ZJet2F diff = zjf_sub(Vth, muV);
  const bool zero_sig = (sigV.v <= 0.0f);
  const ZJet2F arg =
      zero_sig ? zjf_const(0.0f)
               : zjf_div(diff, zjf_scale(sigV, 1.4142135623730951f));
  const float sat =
      std::isnan(diff.v)
          ? diff.v
          : ((diff.v > 0.0f) ? 0.0f : ((diff.v < 0.0f) ? 2.0f : 1.0f));
  const ZJet2F erfc_v = zero_sig ? zjf_const(sat) : zjf_erfc(arg);
  return Z2TfOutF{zjf_div(erfc_v, zjf_scale(tV, 2.0f)), muV.v};
}

// ---- Analytical 2nd-order Taylor jet in double (strict IEEE / ds64 tier) ----
struct ZJet2D {
  double v, de, di, hee, hei, hii;
};

TVB_HW_INLINE ZJet2D zjd_const(double c) noexcept {
  return ZJet2D{c, 0.0, 0.0, 0.0, 0.0, 0.0};
}
TVB_HW_INLINE ZJet2D zjd_add(const ZJet2D &a, const ZJet2D &b) noexcept {
  return ZJet2D{a.v + b.v, a.de + b.de, a.di + b.di,
                a.hee + b.hee, a.hei + b.hei, a.hii + b.hii};
}
TVB_HW_INLINE ZJet2D zjd_sub(const ZJet2D &a, const ZJet2D &b) noexcept {
  return ZJet2D{a.v - b.v, a.de - b.de, a.di - b.di,
                a.hee - b.hee, a.hei - b.hei, a.hii - b.hii};
}
TVB_HW_INLINE ZJet2D zjd_scale(const ZJet2D &a, double s) noexcept {
  return ZJet2D{a.v * s, a.de * s, a.di * s, a.hee * s, a.hei * s, a.hii * s};
}
TVB_HW_INLINE ZJet2D zjd_mul(const ZJet2D &a, const ZJet2D &b) noexcept {
  return ZJet2D{
      a.v * b.v,
      a.v * b.de + a.de * b.v,
      a.v * b.di + a.di * b.v,
      a.v * b.hee + a.hee * b.v + 2.0 * a.de * b.de,
      a.v * b.hei + a.hei * b.v + a.de * b.di + a.di * b.de,
      a.v * b.hii + a.hii * b.v + 2.0 * a.di * b.di};
}
TVB_HW_INLINE ZJet2D zjd_div(const ZJet2D &a, const ZJet2D &b) noexcept {
  const double inv = 1.0 / b.v;
  const double inv2 = inv * inv;
  const double rv = a.v * inv;
  const double rde = (a.de * b.v - a.v * b.de) * inv2;
  const double rdi = (a.di * b.v - a.v * b.di) * inv2;
  return ZJet2D{
      rv,
      rde,
      rdi,
      (a.hee - (2.0 * rde * b.de + rv * b.hee)) * inv,
      (a.hei - (rde * b.di + rdi * b.de + rv * b.hei)) * inv,
      (a.hii - (2.0 * rdi * b.di + rv * b.hii)) * inv};
}
TVB_HW_INLINE ZJet2D zjd_sqrt(const ZJet2D &a) noexcept {
  const double sv = std::sqrt(a.v);
  // Guard d1/d2 below 1e-200 so d2 = -0.25 / a.v^(3/2) cannot overflow double.
  const bool deriv_ok = (a.v > 1.0e-200);
  const double d1 = deriv_ok ? (0.5 / sv) : 0.0;
  const double d2 = deriv_ok ? (-d1 / (2.0 * a.v)) : 0.0;
  return ZJet2D{
      sv,
      deriv_ok ? (d1 * a.de) : 0.0,
      deriv_ok ? (d1 * a.di) : 0.0,
      deriv_ok ? (d1 * a.hee + d2 * a.de * a.de) : 0.0,
      deriv_ok ? (d1 * a.hei + d2 * a.de * a.di) : 0.0,
      deriv_ok ? (d1 * a.hii + d2 * a.di * a.di) : 0.0};
}
TVB_HW_INLINE ZJet2D zjd_erfc(const ZJet2D &u) noexcept {
  const double val = std::erfc(u.v);
  const double u2 = u.v * u.v;
  // Guard against 0 * ±inf/NaN = NaN in the saturated tail.
  const bool big = (u2 > 700.0);
  const double d1 = big ? 0.0 : (-1.1283791670955126 * std::exp(-u2));
  const double d2 = big ? 0.0 : (-2.0 * u.v * d1);
  return ZJet2D{
      val,
      big ? 0.0 : (d1 * u.de),
      big ? 0.0 : (d1 * u.di),
      big ? 0.0 : (d1 * u.hee + d2 * u.de * u.de),
      big ? 0.0 : (d1 * u.hei + d2 * u.de * u.di),
      big ? 0.0 : (d1 * u.hii + d2 * u.di * u.di)};
}

TVB_HW_INLINE ZJet2D z2_TF_jet_f64(
    double gL, double Cm, double Qe, double te, double Ee, double Qi, double ti,
    double Ei, double ke_fac, double ki_fac, double Ke, double Ki,
    double Fe0, double Fi0, double Fe_ext, double Fi_ext, double wad, double E_L,
    const double P[10], double &muV0_out) noexcept {
  // Intentional upstream TVB-AdEx compatibility scaling (R456-BUG-V2-51):
  // matches zerlaut.py (`2*df*1e3`, `(df*1e3)^2`) and upstream
  // tvb_model_reference/src/Zerlaut.py:719-740, Zerlaut_gK_gNa.py:764-785,
  // Zerlaut_trial.py:742-763, which all Zerlaut2 demos/tests calibrate against.
  constexpr double kInvQ = 1.0e-3;
  constexpr double kEps = 1.0e-6;
  const ZJet2D Fe{Fe0, kInvQ, 0.0, 0.0, 0.0, 0.0};
  const ZJet2D Fi{Fi0, 0.0, kInvQ, 0.0, 0.0, 0.0};

  const ZJet2D fe = zjd_add(zjd_scale(zjd_add(Fe, zjd_const(kEps)), ke_fac),
                            zjd_const(Fe_ext * Ke));
  const ZJet2D fi = zjd_add(zjd_scale(zjd_add(Fi, zjd_const(kEps)), ki_fac),
                            zjd_const(Fi_ext * Ki));
  const ZJet2D muGe = zjd_scale(fe, Qe * te);
  const ZJet2D muGi = zjd_scale(fi, Qi * ti);
  const ZJet2D muG = zjd_add(zjd_const(gL), zjd_add(muGe, muGi));
  const ZJet2D Tm = zjd_div(zjd_const(Cm), muG);
  const ZJet2D numV = zjd_sub(
      zjd_add(zjd_scale(muGe, Ee),
              zjd_add(zjd_scale(muGi, Ei), zjd_const(gL * E_L))),
      zjd_const(wad));
  const ZJet2D muV = zjd_div(numV, muG);
  muV0_out = muV.v;

  const ZJet2D Ue =
      zjd_mul(zjd_div(zjd_const(Qe), muG), zjd_sub(zjd_const(Ee), muV));
  const ZJet2D Ui =
      zjd_mul(zjd_div(zjd_const(Qi), muG), zjd_sub(zjd_const(Ei), muV));
  const ZJet2D uete = zjd_scale(Ue, te);
  const ZJet2D uiti = zjd_scale(Ui, ti);
  const ZJet2D fe_ue2 = zjd_mul(fe, zjd_mul(uete, uete));
  const ZJet2D fi_ui2 = zjd_mul(fi, zjd_mul(uiti, uiti));
  const ZJet2D q_e = zjd_div(fe_ue2, zjd_add(zjd_const(te), Tm));
  const ZJet2D q_i = zjd_div(fi_ui2, zjd_add(zjd_const(ti), Tm));
  const ZJet2D sum_q = zjd_add(q_e, q_i);
  const ZJet2D sigV = zjd_sqrt(zjd_scale(sum_q, 0.5));
  const ZJet2D tvn = zjd_add(fe_ue2, fi_ui2);
  const ZJet2D tV = (sum_q.v != 0.0) ? zjd_div(tvn, sum_q) : zjd_const(1.0);

  const ZJet2D TvN = zjd_scale(tV, gL / Cm);
  const ZJet2D V = zjd_scale(zjd_add(muV, zjd_const(60.0)), 0.1);
  const ZJet2D S = zjd_scale(zjd_sub(sigV, zjd_const(4.0)), 1.0 / 6.0);
  const ZJet2D T = zjd_sub(TvN, zjd_const(0.5));

  ZJet2D Vth = zjd_const(P[0]);
  Vth = zjd_add(Vth, zjd_scale(V, P[1]));
  Vth = zjd_add(Vth, zjd_scale(S, P[2]));
  Vth = zjd_add(Vth, zjd_scale(T, P[3]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(V, V), P[4]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(S, S), P[5]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(T, T), P[6]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(V, S), P[7]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(V, T), P[8]));
  Vth = zjd_add(Vth, zjd_scale(zjd_mul(S, T), P[9]));
  Vth = zjd_scale(Vth, 1000.0);

  const ZJet2D diff = zjd_sub(Vth, muV);
  if (sigV.v <= 0.0) {
    const double sat =
        std::isnan(diff.v)
            ? diff.v
            : ((diff.v > 0.0) ? 0.0 : ((diff.v < 0.0) ? 2.0 : 1.0));
    return zjd_div(zjd_const(sat), zjd_scale(tV, 2.0));
  }
  const ZJet2D arg =
      zjd_div(diff, zjd_scale(sigV, 1.4142135623730951));
  return zjd_div(zjd_erfc(arg), zjd_scale(tV, 2.0));
}

/// @brief Evaluate Zerlaut first-order float32 transfer function using register-resident polynomial coefficients.
TVB_HW_INLINE Z1TfOutF z_TF_fast_f32(
    float gL, float Cm, float Qe, float te, float Ee, float Qi, float ti,
    float Ei, float ke_fac, float ki_fac, float Ke, float Ki,
    float Fe, float Fi, float Fe_ext, float Fi_ext, float wad, float E_L,
    float P0, float P1, float P2, float P3, float P4,
    float P5, float P6, float P7, float P8, float P9) noexcept {
  const float fe = (Fe + 1.0e-6f) * ke_fac + Fe_ext * Ke;
  const float fi = (Fi + 1.0e-6f) * ki_fac + Fi_ext * Ki;
  const float muGe = Qe * te * fe;
  const float muGi = Qi * ti * fi;
  const float muG = gL + muGe + muGi;
  const float Tm = Cm / muG;
  const float muV = (muGe * Ee + muGi * Ei + gL * E_L - wad) / muG;
  const float Ue = Qe / muG * (Ee - muV);
  const float Ui = Qi / muG * (Ei - muV);
  const float ue_te = Ue * te;
  const float ui_ti = Ui * ti;
  const float fe_ue2 = fe * ue_te * ue_te;
  const float fi_ui2 = fi * ui_ti * ui_ti;
  const float q_e = fe_ue2 / (te + Tm);
  const float q_i = fi_ui2 / (ti + Tm);
  const float tvd = q_e + q_i;
  const float sigV = fast_sqrt_pos_f32(0.5f * tvd);
  const float tV = (tvd != 0.0f) ? ((fe_ue2 + fi_ui2) / tvd) : 1.0f;
  const float TvN = tV * gL / Cm;
  const float V = (muV + 60.0f) * 0.1f;
  const float S = (sigV - 4.0f) * (1.0f / 6.0f);
  const float T = TvN - 0.5f;
  const float Vth =
      (P0 + P1 * V + P2 * S + P3 * T + P4 * V * V + P5 * S * S +
       P6 * T * T + P7 * V * S + P8 * V * T + P9 * S * T) *
      1000.0f;
  const float diff = Vth - muV;
  const bool zero_sig = (sigV <= 0.0f);
  const float safe_sig = zero_sig ? 1.0f : sigV;
  const float sat =
      std::isnan(diff) ? diff : ((diff > 0.0f) ? 0.0f : ((diff < 0.0f) ? 2.0f : 1.0f));
  const float erfc_v =
      zero_sig ? sat : erfc_fast_f32(diff / (1.4142135623730951f * safe_sig));
  return Z1TfOutF{erfc_v / (2.0f * tV), muV};
}

// ---- Zerlaut transfer-function pipeline (scalar double, per-lane) ----
TVB_HW_INLINE double z_fluct_muV(
    double gL, double Cm, double Qe, double te, double Ee, double Qi, double ti,
    double Ei, double Nt, double pce, double pci, double g, double Ke,
    double Ki, double Fe, double Fi, double Fe_ext, double Fi_ext, double wad,
    double E_L, double &muV, double &sigV, double &tV) {
  double fe = (Fe + 1.0e-6) * (1.0 - g) * pce * Nt + Fe_ext * Ke;
  double fi = (Fi + 1.0e-6) * g * pci * Nt + Fi_ext * Ki;
  double muGe = Qe * te * fe, muGi = Qi * ti * fi;
  double muG = gL + muGe + muGi;
  double Tm = Cm / muG;
  muV = (muGe * Ee + muGi * Ei + gL * E_L - wad) / muG;
  double Ue = Qe / muG * (Ee - muV);
  double Ui = Qi / muG * (Ei - muV);
  double ue_te = Ue * te;
  double ui_ti = Ui * ti;
  double ue_te2 = ue_te * ue_te;
  double ui_ti2 = ui_ti * ui_ti;
  sigV = std::sqrt(fe * ue_te2 / (2.0 * (te + Tm)) +
                   fi * ui_ti2 / (2.0 * (ti + Tm)));
  double tvn = fe * ue_te2 + fi * ui_ti2;
  double tvd = fe * ue_te2 / (te + Tm) + fi * ui_ti2 / (ti + Tm);
  tV = (tvd != 0.0) ? (tvn / tvd) : 1.0;
  return muV;
}

TVB_HW_INLINE double z_threshold(double muV, double sigV, double TvN,
                                 const double P[10]) {
  double V = (muV + 60.0) / 10.0;  // (muV - muV0)/DmuV0, muV0=-60, DmuV0=10
  double S = (sigV - 4.0) / 6.0;
  double T = (TvN - 0.5) / 1.0;
  return P[0] + P[1] * V + P[2] * S + P[3] * T + P[4] * V * V + P[5] * S * S +
         P[6] * T * T + P[7] * V * S + P[8] * V * T + P[9] * S * T;
}

TVB_HW_INLINE double z_TF(double gL, double Cm, double Qe, double te,
                          double Ee, double Qi, double ti, double Ei,
                          double Nt, double pce, double pci, double g,
                          double Ke, double Ki, double Fe, double Fi,
                          double Fe_ext, double Fi_ext, double wad, double E_L,
                          const double P[10]) {
  double muV, sigV, tV;
  z_fluct_muV(gL, Cm, Qe, te, Ee, Qi, ti, Ei, Nt, pce, pci, g, Ke, Ki, Fe, Fi,
              Fe_ext, Fi_ext, wad, E_L, muV, sigV, tV);
  double TvN = tV * gL / Cm;
  double Vth = z_threshold(muV, sigV, TvN, P) * 1000.0;  // V -> mV
  const double diff = Vth - muV;
  if (sigV <= 0.0) {
    const double sat =
        std::isnan(diff) ? diff : ((diff > 0.0) ? 0.0 : ((diff < 0.0) ? 2.0 : 1.0));
    return sat / (2.0 * tV);
  }
  return std::erfc(diff / (1.4142135623730951 * sigV)) / (2.0 * tV);
}

// ZerlautAdaptationFirstOrder (model_id 10): svars (E,I,W_e,W_i,ou_drift)
template <int W>
TVB_HW_NOINLINE static void dfun_zerlaut1(
    float *dx, const float *x, int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm, const float *lc = nullptr,
    bool force_ds64 = false) {
  const float *E0 = x + TVB_HW_XOFF(0), *I0 = x + TVB_HW_XOFF(1),
              *We0 = x + TVB_HW_XOFF(2), *Wi0 = x + TVB_HW_XOFF(3),
              *ou0 = x + TVB_HW_XOFF(4);
  float *dE0 = dx + TVB_HW_XOFF(0), *dI0 = dx + TVB_HW_XOFF(1),
        *dWe0 = dx + TVB_HW_XOFF(2), *dWi0 = dx + TVB_HW_XOFF(3),
        *dou0 = dx + TVB_HW_XOFF(4);
  const float *c0 = c + TVB_HW_COFF(0);
  const float *lcE = (lc != nullptr) ? (lc + TVB_HW_LCOFF(0)) : nullptr;
  const float *lcI = (lc != nullptr) ? (lc + TVB_HW_LCOFF(1)) : nullptr;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  if (!force_ds64 && !tvb_hw_strict_ieee()) {
#pragma omp simd
    for (int i = 0; i < W; i++) {
      const float gL = pk[0 * W + i], Cm = pk[3 * W + i],
                  Qe = pk[12 * W + i], te = pk[14 * W + i],
                  eE = pk[10 * W + i], Qi = pk[13 * W + i],
                  ti = pk[15 * W + i], eI = pk[11 * W + i],
                  Nt = pk[16 * W + i], pce = pk[17 * W + i],
                  pci = pk[18 * W + i], g = pk[19 * W + i],
                  Ke = pk[20 * W + i], Ki = pk[21 * W + i],
                  T = pk[22 * W + i], be = pk[4 * W + i],
                  ae = pk[5 * W + i], bi = pk[6 * W + i],
                  ai = pk[7 * W + i], tw_e = pk[8 * W + i],
                  tw_i = pk[9 * W + i], ELe = pk[1 * W + i],
                  ELi = pk[2 * W + i], exex = pk[23 * W + i],
                  exin = pk[24 * W + i], inex = pk[25 * W + i],
                  inin = pk[26 * W + i], tou = pk[27 * W + i],
                  wn = pk[28 * W + i];
      const float E = E0[i], I = I0[i], We = We0[i], Wi = Wi0[i], ou = ou0[i];
      const float lc_E = (lcE != nullptr) ? lcE[i] : 0.0f;
      const float lc_I = (lcI != nullptr) ? lcI[i] : 0.0f;
      // Note (BUG-V1-16): Z1 intentionally clips Fe_ext * Ke *before* adding
      // external_input_ex_ex/in_ex (matching zerlaut.py); Z2 clips *after*.
      float Fe_ext = c0[i] + lc_E + wn * ou;
      Fe_ext = (Fe_ext * Ke < 0.0f) ? 0.0f : Fe_ext;
      const float Fi_ext = lc_I;
      const float ke_fac = (1.0f - g) * pce * Nt;
      const float ki_fac = g * pci * Nt;
      const Z1TfOutF oe = z_TF_fast_f32(
          gL, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
          E, I, Fe_ext + exex, Fi_ext + exin, We, ELe,
          pk[29 * W + i], pk[30 * W + i], pk[31 * W + i], pk[32 * W + i],
          pk[33 * W + i], pk[34 * W + i], pk[35 * W + i], pk[36 * W + i],
          pk[37 * W + i], pk[38 * W + i]);
      const Z1TfOutF oi = z_TF_fast_f32(
          gL, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
          E, I, Fe_ext + inex, Fi_ext + inin, Wi, ELi,
          pk[39 * W + i], pk[40 * W + i], pk[41 * W + i], pk[42 * W + i],
          pk[43 * W + i], pk[44 * W + i], pk[45 * W + i], pk[46 * W + i],
          pk[47 * W + i], pk[48 * W + i]);
      const float inv_T = 1.0f / T;
      dE0[i] = (oe.tf - E) * inv_T;
      dI0[i] = (oi.tf - I) * inv_T;
      dWe0[i] = -We / tw_e + be * E + ae * (oe.muV - ELe) / tw_e;
      dWi0[i] = -Wi / tw_i + bi * I + ai * (oi.muV - ELi) / tw_i;
      dou0[i] = -ou / tou;
    }
    return;
  }
  for (int i = 0; i < W; i++) {
    double gL = (double)pk[0 * W + i], Cm = (double)pk[3 * W + i],
           Qe = (double)pk[12 * W + i], te = (double)pk[14 * W + i],
           eE = (double)pk[10 * W + i], Qi = (double)pk[13 * W + i],
           ti = (double)pk[15 * W + i], eI = (double)pk[11 * W + i],
           Nt = (double)pk[16 * W + i], pce = (double)pk[17 * W + i],
           pci = (double)pk[18 * W + i], g = (double)pk[19 * W + i],
           Ke = (double)pk[20 * W + i], Ki = (double)pk[21 * W + i],
           T = (double)pk[22 * W + i], be = (double)pk[4 * W + i],
           ae = (double)pk[5 * W + i], bi = (double)pk[6 * W + i],
           ai = (double)pk[7 * W + i], tw_e = (double)pk[8 * W + i],
           tw_i = (double)pk[9 * W + i], ELe = (double)pk[1 * W + i],
           ELi = (double)pk[2 * W + i], exex = (double)pk[23 * W + i],
           exin = (double)pk[24 * W + i], inex = (double)pk[25 * W + i],
           inin = (double)pk[26 * W + i], tou = (double)pk[27 * W + i],
           wn = (double)pk[28 * W + i];
    double Pe[10], Pi[10];
    for (int k = 0; k < 10; k++) {
      Pe[k] = (double)pk[(29 + k) * W + i];
      Pi[k] = (double)pk[(39 + k) * W + i];
    }
    double E = (double)E0[i], I = (double)I0[i], We = (double)We0[i],
           Wi = (double)Wi0[i], ou = (double)ou0[i];
    double lc_E = (lcE != nullptr) ? (double)lcE[i] : 0.0;
    double lc_I = (lcI != nullptr) ? (double)lcI[i] : 0.0;
    // Note (BUG-V1-16): Z1 clips Fe_ext * Ke *before* adding exex/inex; Z2 clips *after*.
    double Fe_ext = (double)c0[i] + lc_E + wn * ou;
    if (Fe_ext * Ke < 0.0) Fe_ext = 0.0;
    double Fi_ext = lc_I;
    double tf_e = z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                       E, I, Fe_ext + exex, Fi_ext + exin, We, ELe, Pe);
    double tf_i = z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                       E, I, Fe_ext + inex, Fi_ext + inin, Wi, ELi, Pi);
    dE0[i] = (float)((tf_e - E) / T);
    dI0[i] = (float)((tf_i - I) / T);
    double muV_e, muV_i, sig_d, tv_d;
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                Fe_ext + exex, Fi_ext + exin, We, ELe, muV_e, sig_d, tv_d);
    dWe0[i] = (float)(-We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                Fe_ext + inex, Fi_ext + inin, Wi, ELi, muV_i, sig_d, tv_d);
    dWi0[i] = (float)(-Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
    dou0[i] = (float)(-ou / tou);
  }
}

// ZerlautAdaptationSecondOrder (model_id 11): svars
// (E,I,C_ee,C_ei,C_ii,W_e,W_i,ou_drift)
template <int W>
TVB_HW_NOINLINE static void dfun_zerlaut2(
    float *dx, const float *x, int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm, const float *lc = nullptr,
    bool force_ds64 = false) {
  const float *E0 = x + TVB_HW_XOFF(0), *I0 = x + TVB_HW_XOFF(1),
              *Cee0 = x + TVB_HW_XOFF(2), *Cei0 = x + TVB_HW_XOFF(3),
              *Cii0 = x + TVB_HW_XOFF(4), *We0 = x + TVB_HW_XOFF(5),
              *Wi0 = x + TVB_HW_XOFF(6), *ou0 = x + TVB_HW_XOFF(7);
  float *dE0 = dx + TVB_HW_XOFF(0), *dI0 = dx + TVB_HW_XOFF(1),
        *dCee0 = dx + TVB_HW_XOFF(2), *dCei0 = dx + TVB_HW_XOFF(3),
        *dCii0 = dx + TVB_HW_XOFF(4), *dWe0 = dx + TVB_HW_XOFF(5),
        *dWi0 = dx + TVB_HW_XOFF(6), *dou0 = dx + TVB_HW_XOFF(7);
  const float *c0 = c + TVB_HW_COFF(0);
  const float *lcE = (lc != nullptr) ? (lc + TVB_HW_LCOFF(0)) : nullptr;
  const float *lcI = (lc != nullptr) ? (lc + TVB_HW_LCOFF(1)) : nullptr;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  if (!force_ds64 && !tvb_hw_strict_ieee()) {
#pragma omp simd
    for (int i = 0; i < W; i++) {
      const float gL = pk[0 * W + i], Cm = pk[3 * W + i],
                  Qe = pk[12 * W + i], te = pk[14 * W + i],
                  eE = pk[10 * W + i], Qi = pk[13 * W + i],
                  ti = pk[15 * W + i], eI = pk[11 * W + i],
                  Nt = pk[16 * W + i], pce = pk[17 * W + i],
                  pci = pk[18 * W + i], g = pk[19 * W + i],
                  Ke = pk[20 * W + i], Ki = pk[21 * W + i],
                  T = pk[22 * W + i], be = pk[4 * W + i],
                  ae = pk[5 * W + i], bi = pk[6 * W + i],
                  ai = pk[7 * W + i], tw_e = pk[8 * W + i],
                  tw_i = pk[9 * W + i], ELe = pk[1 * W + i],
                  ELi = pk[2 * W + i], exex = pk[23 * W + i],
                  exin = pk[24 * W + i], inex = pk[25 * W + i],
                  inin = pk[26 * W + i], tou = pk[27 * W + i],
                  wn = pk[28 * W + i], Si = pk[29 * W + i];
      const float Ne = Nt * (1.0f - g), Ni = Nt * g;
      const float ke_fac = (1.0f - g) * pce * Nt;
      const float ki_fac = g * pci * Nt;
      const float gLe_raw = (n_parm > 50) ? pk[50 * W + i] : 0.0f;
      const float gLi_raw = (n_parm > 51) ? pk[51 * W + i] : 0.0f;
      const float gLe = (gLe_raw > 0.05f) ? gLe_raw : gL;
      const float gLi = (gLi_raw > 0.05f) ? gLi_raw : gL;
      const float E = E0[i], I = I0[i], Cee = Cee0[i],
                  Cei = Cei0[i], Cii = Cii0[i];
      const float We = We0[i], Wi = Wi0[i], ou = ou0[i];
      const float c0_v = c0[i];
      const float lc_E = (lcE != nullptr) ? lcE[i] : 0.0f;
      const float lc_I = (lcI != nullptr) ? lcI[i] : 0.0f;
      // Note (BUG-V1-16): Z2 clips E_in_ex/I_in_ex *after* adding exex/inex (unlike Z1).
      float E_in_ex = c0_v + lc_E + exex + wn * ou;
      E_in_ex = (E_in_ex < 0.0f) ? 0.0f : E_in_ex;
      float I_in_ex = Si * c0_v + lc_E + inex + wn * ou;
      I_in_ex = (I_in_ex < 0.0f) ? 0.0f : I_in_ex;
      const float E_in_in = lc_I + exin;
      const float I_in_in = lc_I + inin;

      const Z2TfOutF oe = z2_TF_jet_f32(
          gLe, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
          E, I, E_in_ex, E_in_in, We, ELe,
          pk[30 * W + i], pk[31 * W + i], pk[32 * W + i], pk[33 * W + i],
          pk[34 * W + i], pk[35 * W + i], pk[36 * W + i], pk[37 * W + i],
          pk[38 * W + i], pk[39 * W + i]);
      const Z2TfOutF oi = z2_TF_jet_f32(
          gLi, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
          E, I, I_in_ex, I_in_in, Wi, ELi,
          pk[40 * W + i], pk[41 * W + i], pk[42 * W + i], pk[43 * W + i],
          pk[44 * W + i], pk[45 * W + i], pk[46 * W + i], pk[47 * W + i],
          pk[48 * W + i], pk[49 * W + i]);
      const ZJet2F je = oe.tf;
      const ZJet2F ji = oi.tf;
      const float muV_e = oe.muV;
      const float muV_i = oi.muV;

      const float inv_T = 1.0f / T;
      dE0[i] = (je.v - E + 0.5f * Cee * je.hee + Cei * je.hei +
                0.5f * Cii * je.hii) *
               inv_T;
      dI0[i] = (ji.v - I + 0.5f * Cee * ji.hee + Cei * ji.hei +
                0.5f * Cii * ji.hii) *
               inv_T;
      const float shot_e = (Ne > 0.0f) ? (je.v * (inv_T - je.v) / Ne) : 0.0f;
      const float shot_i = (Ni > 0.0f) ? (ji.v * (inv_T - ji.v) / Ni) : 0.0f;
      dCee0[i] = (shot_e + (je.v - E) * (je.v - E) +
                  2.0f * Cee * je.de + 2.0f * Cei * je.di - 2.0f * Cee) *
                 inv_T;
      // Matches zerlaut.py derivative[3] (upstream tvb-root#800).
      dCei0[i] = ((je.v - E) * (ji.v - I) + Cee * ji.de + Cei * je.de +
                  Cei * ji.di + Cii * je.di - 2.0f * Cei) *
                 inv_T;
      dCii0[i] = (shot_i + (ji.v - I) * (ji.v - I) +
                  2.0f * Cii * ji.di + 2.0f * Cei * ji.de - 2.0f * Cii) *
                 inv_T;
      dWe0[i] = -We / tw_e + be * E + ae * (muV_e - ELe) / tw_e;
      dWi0[i] = -Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i;
      dou0[i] = -ou / tou;
    }
    return;
  }
  for (int i = 0; i < W; i++) {
    double gL = (double)pk[0 * W + i], Cm = (double)pk[3 * W + i],
           Qe = (double)pk[12 * W + i], te = (double)pk[14 * W + i],
           eE = (double)pk[10 * W + i], Qi = (double)pk[13 * W + i],
           ti = (double)pk[15 * W + i], eI = (double)pk[11 * W + i],
           Nt = (double)pk[16 * W + i], pce = (double)pk[17 * W + i],
           pci = (double)pk[18 * W + i], g = (double)pk[19 * W + i],
           Ke = (double)pk[20 * W + i], Ki = (double)pk[21 * W + i],
           T = (double)pk[22 * W + i], be = (double)pk[4 * W + i],
           ae = (double)pk[5 * W + i], bi = (double)pk[6 * W + i],
           ai = (double)pk[7 * W + i], tw_e = (double)pk[8 * W + i],
           tw_i = (double)pk[9 * W + i], ELe = (double)pk[1 * W + i],
           ELi = (double)pk[2 * W + i], exex = (double)pk[23 * W + i],
           exin = (double)pk[24 * W + i], inex = (double)pk[25 * W + i],
           inin = (double)pk[26 * W + i], tou = (double)pk[27 * W + i],
           wn = (double)pk[28 * W + i], Si = (double)pk[29 * W + i];
    double Ne = Nt * (1.0 - g), Ni = Nt * g;
    double ke_fac = (1.0 - g) * pce * Nt, ki_fac = g * pci * Nt;
    double Pe[10], Pi[10];
    for (int k = 0; k < 10; k++) {
      Pe[k] = (double)pk[(30 + k) * W + i];
      Pi[k] = (double)pk[(40 + k) * W + i];
    }
    double gLe_raw = (n_parm > 50) ? (double)pk[50 * W + i] : 0.0;
    double gLi_raw = (n_parm > 51) ? (double)pk[51 * W + i] : 0.0;
    double gLe = (gLe_raw > 0.05) ? gLe_raw : gL;
    double gLi = (gLi_raw > 0.05) ? gLi_raw : gL;
    double E = (double)E0[i], I = (double)I0[i], Cee = (double)Cee0[i],
           Cei = (double)Cei0[i], Cii = (double)Cii0[i];
    double We = (double)We0[i], Wi = (double)Wi0[i], ou = (double)ou0[i];
    double c0_v = (double)c0[i];
    double lc_E = (lcE != nullptr) ? (double)lcE[i] : 0.0;
    double lc_I = (lcI != nullptr) ? (double)lcI[i] : 0.0;
    // Note (BUG-V1-16): Z2 clips E_in_ex/I_in_ex *after* adding exex/inex (unlike Z1).
    double E_in_ex = c0_v + lc_E + exex + wn * ou;
    if (E_in_ex < 0.0) E_in_ex = 0.0;
    double I_in_ex = Si * c0_v + lc_E + inex + wn * ou;
    if (I_in_ex < 0.0) I_in_ex = 0.0;
    double E_in_in = lc_I + exin;
    double I_in_in = lc_I + inin;

    double muV_e = 0.0, muV_i = 0.0;
    const ZJet2D je = z2_TF_jet_f64(
        gLe, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
        E, I, E_in_ex, E_in_in, We, ELe, Pe, muV_e);
    const ZJet2D ji = z2_TF_jet_f64(
        gLi, Cm, Qe, te, eE, Qi, ti, eI, ke_fac, ki_fac, Ke, Ki,
        E, I, I_in_ex, I_in_in, Wi, ELi, Pi, muV_i);

    const double inv_T = 1.0 / T;
    dE0[i] = (float)((je.v - E + 0.5 * Cee * je.hee + Cei * je.hei +
                      0.5 * Cii * je.hii) *
                     inv_T);
    dI0[i] = (float)((ji.v - I + 0.5 * Cee * ji.hee + Cei * ji.hei +
                      0.5 * Cii * ji.hii) *
                     inv_T);
    const double shot_e = (Ne > 0.0) ? (je.v * (inv_T - je.v) / Ne) : 0.0;
    const double shot_i = (Ni > 0.0) ? (ji.v * (inv_T - ji.v) / Ni) : 0.0;
    dCee0[i] =
        (float)((shot_e + (je.v - E) * (je.v - E) +
                 2.0 * Cee * je.de + 2.0 * Cei * je.di - 2.0 * Cee) *
                inv_T);
    dCei0[i] = (float)(((je.v - E) * (ji.v - I) + Cee * ji.de + Cei * je.de +
                        Cei * ji.di + Cii * je.di - 2.0 * Cei) *
                       inv_T);
    dCii0[i] =
        (float)((shot_i + (ji.v - I) * (ji.v - I) +
                 2.0 * Cii * ji.di + 2.0 * Cei * ji.de - 2.0 * Cii) *
                inv_T);
    dWe0[i] = (float)(-We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
    dWi0[i] = (float)(-Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
    dou0[i] = (float)(-ou / tou);
  }
}

// ---- CerebellarMF (model_id 12): svars (GrC, GoC, MLI, PC, noise);
//      cvars (mossy, parallel).
// Param order (see backend.py _MODEL_PARM_NAMES["CerebellarMF"]):
//   0..49   runtime scalars: g_L_*, E_L_*, C_m_*, E_e, E_i, Q_*, tau_*, K_*,
//           N_*, alpha_*, T
//   50..61  tau_OU, weight_noise, external_input_*, frac_*, mf_to_*, pf_to_*
//   62..66  P_grc[0..4]   67..71 P_goc[0..4]   72..76 P_mli[0..4]
//   77..81  P_pc[0..4]
//   82 use_legacy_goc_e_e   83 add_noise_mli_pc
#define TVB_HW_CRBL(p, k) ((double)(p)[(k) * W + i])

static inline double tvb_hw_sqd(double v) { return v * v; }

static inline double crbl_fluct_2d(
    double Fe, double Fi, double Fe_ext, double Fi_ext, double Q_e,
    double tau_e, double Ee, double Q_i, double tau_i, double Ei, double Gl,
    double Cm, double El, double Ke, double Ki, double *mu_V_out,
    double *sigma_V_out, double *T_V_out, double *muGn_out) {
  double fe = (Fe + 1.0e-6) + Fe_ext;
  double fi = (Fi + 1.0e-6) + Fi_ext;
  double mu_Ge = Q_e * tau_e * fe * Ke;
  double mu_Gi = Q_i * tau_i * fi * Ki;
  double mu_G = Gl + mu_Ge + mu_Gi;
  double mu_V =
      (2.718281828459045 * (mu_Ge * Ee + mu_Gi * Ei + Gl * El)) / mu_G;
  double muGn = mu_G / Gl;
  double Tm = Cm / mu_G;
  double Ue = Q_e / mu_G * (Ee - mu_V);
  double Ui = Q_i / mu_G * (Ei - mu_V);
  double sVe =
      (2.0 * Tm + tau_e) *
      tvb_hw_sqd((2.718281828459045 * Ue * tau_e) / (2.0 * (tau_e + Tm))) *
      Ke * fe;
  double sVi =
      (2.0 * Tm + tau_i) *
      tvb_hw_sqd((2.718281828459045 * Ui * tau_i) / (2.0 * (tau_i + Tm))) *
      Ki * fi;
  double sigma_V = std::sqrt(sVe + sVi);
  fe += 1.0e-9;
  fi += 1.0e-9;
  double Tv_num =
      (Ke * fe * Ue * Ue * tau_e * tau_e * 2.718281828459045 *
           2.718281828459045 +
       Ki * fi * Ui * Ui * tau_i * tau_i * 2.718281828459045 *
           2.718281828459045);
  double Tv_den = (sigma_V + 1.0e-20) * (sigma_V + 1.0e-20);
  double Tv = 0.5 * Tv_num / Tv_den;
  double T_V = Tv * Gl / Cm;
  *mu_V_out = mu_V;
  *sigma_V_out = sigma_V;
  *T_V_out = T_V;
  *muGn_out = muGn;
  return 0.0;
}

static inline double crbl_fluct_3d(
    double Fe, double Fi, double Fe_ext, double Qe_gr, double Te_gr, double Ee,
    double Qi, double Ti, double Ei, double Gl, double Cm, double El,
    double Ke_grc, double Ki, double Ke_ext, double Qe_ext, double Te_ext,
    double *mu_V_out, double *sigma_V_out, double *T_V_out, double *muGn_out) {
  double fe_g = Fe + 1.0e-6;
  double fe_m = Fe_ext;
  double fi = Fi + 1.0e-6;
  double muGe_g = Qe_gr * Ke_grc * Te_gr * fe_g;
  double muGe_m = Qe_ext * Ke_ext * Te_ext * fe_m;
  double muGi = Qi * Ki * Ti * fi;
  double mu_G = Gl + muGe_g + muGe_m + muGi;
  double mu_V =
      (2.718281828459045 *
       (muGe_g * Ee + muGe_m * Ee + muGi * Ei + Gl * El)) /
      mu_G;
  double muGn = mu_G / Gl;
  double Tm = Cm / mu_G;
  double Ue_g = Qe_gr / mu_G * (Ee - mu_V);
  double Ue_m = Qe_ext / mu_G * (Ee - mu_V);
  double Ui = Qi / mu_G * (Ei - mu_V);
  double sVe_g =
      (2.0 * Tm + Te_gr) *
      tvb_hw_sqd((2.718281828459045 * Ue_g * Te_gr) / (2.0 * (Te_gr + Tm))) *
      Ke_grc * fe_g;
  double sVe_m =
      (2.0 * Tm + Te_ext) *
      tvb_hw_sqd((2.718281828459045 * Ue_m * Te_ext) / (2.0 * (Te_ext + Tm))) *
      Ke_ext * fe_m;
  double sVi =
      (2.0 * Tm + Ti) *
      tvb_hw_sqd((2.718281828459045 * Ui * Ti) / (2.0 * (Ti + Tm))) * Ki * fi;
  double sigma_V = std::sqrt(sVe_g + sVe_m + sVi);
  fe_m += 1.0e-15;
  fe_g += 1.0e-15;
  fi += 1.0e-15;
  double Tv_num =
      (Ke_grc * fe_g * Ue_g * Ue_g * Te_gr * Te_gr * 2.718281828459045 *
           2.718281828459045 +
       Ke_ext * fe_m * Ue_m * Ue_m * Te_ext * Te_ext * 2.718281828459045 *
           2.718281828459045 +
       Ki * fi * Ui * Ui * Ti * Ti * 2.718281828459045 * 2.718281828459045);
  double Tv_den = (sigma_V + 1.0e-20) * (sigma_V + 1.0e-20);
  double Tv = 0.5 * Tv_num / Tv_den;
  double T_V = Tv * Gl / Cm;
  *mu_V_out = mu_V;
  *sigma_V_out = sigma_V;
  *T_V_out = T_V;
  *muGn_out = muGn;
  return 0.0;
}

static inline double crbl_threshold(double muV, double sigmaV, double TvN,
                                    double muGn, const double *P) {
  double V = (muV - (-60.0)) / 10.0;
  double S = (sigmaV - 4.0) / 6.0;
  double T = (TvN - 0.5) / 1.0;
  return P[0] + P[1] * V + P[2] * S + P[3] * T + P[4] * std::log(muGn);
}

static inline double crbl_firing_rate(double muV, double sigmaV, double TvN,
                                      double Vthre, double Gl, double Cm,
                                      double alpha) {
  const double diff = Vthre - muV;
  if (std::isnan(diff)) {
    return diff;
  }
  if (TvN <= 0.0) {
    return 0.0;
  }
  if (sigmaV <= 0.0) {
    const double sat = (diff > 0.0) ? 0.0 : ((diff < 0.0) ? 2.0 : 1.0);
    return sat * (0.5 / TvN) * (Gl / Cm) * alpha;
  }
  return 0.5 / TvN * Gl / Cm *
         std::erfc(diff / (1.4142135623730951 * sigmaV)) * alpha;
}

static inline double crbl_TF_2d(double Fe, double Fi, double Fe_ext,
                                double Fi_ext, double Q_e, double tau_e,
                                double Ee, double Q_i, double tau_i, double Ei,
                                double Gl, double Cm, double El, double Ke,
                                double Ki, double alpha, const double *P) {
  double mu_V, sigma_V, T_V, muGn;
  crbl_fluct_2d(Fe, Fi, Fe_ext, Fi_ext, Q_e, tau_e, Ee, Q_i, tau_i, Ei, Gl, Cm,
                El, Ke, Ki, &mu_V, &sigma_V, &T_V, &muGn);
  double V_thre = crbl_threshold(mu_V, sigma_V, T_V, muGn, P) * 1000.0;
  return crbl_firing_rate(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

static inline double crbl_TF_3d(double Fe, double Fi, double Fe_ext,
                                double Qe_gr, double Te_gr, double Ee,
                                double Qi, double Ti, double Ei, double Gl,
                                double Cm, double El, double Ke_grc, double Ki,
                                double Ke_ext, double Qe_ext, double Te_ext,
                                double alpha, const double *P) {
  double mu_V, sigma_V, T_V, muGn;
  crbl_fluct_3d(Fe, Fi, Fe_ext, Qe_gr, Te_gr, Ee, Qi, Ti, Ei, Gl, Cm, El,
                Ke_grc, Ki, Ke_ext, Qe_ext, Te_ext, &mu_V, &sigma_V, &T_V,
                &muGn);
  double V_thre = crbl_threshold(mu_V, sigma_V, T_V, muGn, P) * 1000.0;
  return crbl_firing_rate(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

TVB_HW_INLINE float crbl_TF_2d_f32(
    float Fe, float Fi, float Fe_ext, float Fi_ext, float Q_e, float tau_e,
    float Ee, float Q_i, float tau_i, float Ei, float Gl, float Cm, float El,
    float Ke, float Ki, float alpha, float P0, float P1, float P2, float P3,
    float P4) noexcept {
  constexpr float kE = 2.718281828459045f;
  constexpr float kE2 = kE * kE;
  float fe = (Fe + 1.0e-6f) + Fe_ext;
  float fi = (Fi + 1.0e-6f) + Fi_ext;
  const float mu_Ge = Q_e * tau_e * fe * Ke;
  const float mu_Gi = Q_i * tau_i * fi * Ki;
  const float mu_G = Gl + mu_Ge + mu_Gi;
  const float inv_mu_G = 1.0f / mu_G;
  const float mu_V = (kE * (mu_Ge * Ee + mu_Gi * Ei + Gl * El)) * inv_mu_G;
  const float muGn = mu_G / Gl;
  const float Tm = Cm * inv_mu_G;
  const float Ue = Q_e * inv_mu_G * (Ee - mu_V);
  const float Ui = Q_i * inv_mu_G * (Ei - mu_V);
  const float a_e = (kE * Ue * tau_e) / (2.0f * (tau_e + Tm));
  const float a_i = (kE * Ui * tau_i) / (2.0f * (tau_i + Tm));
  const float sVe = (2.0f * Tm + tau_e) * (a_e * a_e) * Ke * fe;
  const float sVi = (2.0f * Tm + tau_i) * (a_i * a_i) * Ki * fi;
  const float sigma_V = fast_sqrt_pos_f32(sVe + sVi);
  fe += 1.0e-9f;
  fi += 1.0e-9f;
  const float Tv_num = (Ke * fe * Ue * Ue * tau_e * tau_e +
                        Ki * fi * Ui * Ui * tau_i * tau_i) *
                       kE2;
  const float sd = sigma_V + 1.0e-20f;
  const float Tv = (0.5f * Tv_num / sd) / sd;
  const float T_V = Tv * Gl / Cm;
  const float V = (mu_V + 60.0f) * 0.1f;
  const float S = (sigma_V - 4.0f) * (1.0f / 6.0f);
  const float T = T_V - 0.5f;
  const float Vth = (P0 + P1 * V + P2 * S + P3 * T + P4 * fast_log_f32(muGn)) * 1000.0f;
  const float diff = Vth - mu_V;
  if (std::isnan(diff)) {
    return diff;
  }
  const bool zero_tv = (T_V <= 0.0f);
  const bool zero_sig = (sigma_V <= 0.0f);
  const float safe_tv = zero_tv ? 1.0f : T_V;
  const float safe_sig = zero_sig ? 1.0f : sigma_V;
  const float sat = (diff > 0.0f) ? 0.0f : ((diff < 0.0f) ? 2.0f : 1.0f);
  const float erfc_v =
      zero_sig ? sat : erfc_fast_f32(diff / (1.4142135623730951f * safe_sig));
  return zero_tv ? 0.0f : ((0.5f / safe_tv) * (Gl / Cm) * erfc_v * alpha);
}

TVB_HW_INLINE float crbl_TF_3d_f32(
    float Fe, float Fi, float Fe_ext, float Qe_gr, float Te_gr, float Ee,
    float Qi, float Ti, float Ei, float Gl, float Cm, float El, float Ke_grc,
    float Ki, float Ke_ext, float Qe_ext, float Te_ext, float alpha, float P0,
    float P1, float P2, float P3, float P4) noexcept {
  constexpr float kE = 2.718281828459045f;
  constexpr float kE2 = kE * kE;
  float fe_g = Fe + 1.0e-6f;
  float fe_m = Fe_ext;
  float fi = Fi + 1.0e-6f;
  const float muGe_g = Qe_gr * Ke_grc * Te_gr * fe_g;
  const float muGe_m = Qe_ext * Ke_ext * Te_ext * fe_m;
  const float muGi = Qi * Ki * Ti * fi;
  const float mu_G = Gl + muGe_g + muGe_m + muGi;
  const float inv_mu_G = 1.0f / mu_G;
  const float mu_V =
      (kE * (muGe_g * Ee + muGe_m * Ee + muGi * Ei + Gl * El)) * inv_mu_G;
  const float muGn = mu_G / Gl;
  const float Tm = Cm * inv_mu_G;
  const float Ue_g = Qe_gr * inv_mu_G * (Ee - mu_V);
  const float Ue_m = Qe_ext * inv_mu_G * (Ee - mu_V);
  const float Ui = Qi * inv_mu_G * (Ei - mu_V);
  const float a_eg = (kE * Ue_g * Te_gr) / (2.0f * (Te_gr + Tm));
  const float a_em = (kE * Ue_m * Te_ext) / (2.0f * (Te_ext + Tm));
  const float a_i = (kE * Ui * Ti) / (2.0f * (Ti + Tm));
  const float sVe_g = (2.0f * Tm + Te_gr) * (a_eg * a_eg) * Ke_grc * fe_g;
  const float sVe_m = (2.0f * Tm + Te_ext) * (a_em * a_em) * Ke_ext * fe_m;
  const float sVi = (2.0f * Tm + Ti) * (a_i * a_i) * Ki * fi;
  const float sigma_V = fast_sqrt_pos_f32(sVe_g + sVe_m + sVi);
  fe_m += 1.0e-15f;
  fe_g += 1.0e-15f;
  fi += 1.0e-15f;
  const float Tv_num = (Ke_grc * fe_g * Ue_g * Ue_g * Te_gr * Te_gr +
                        Ke_ext * fe_m * Ue_m * Ue_m * Te_ext * Te_ext +
                        Ki * fi * Ui * Ui * Ti * Ti) *
                       kE2;
  const float sd = sigma_V + 1.0e-20f;
  const float Tv = (0.5f * Tv_num / sd) / sd;
  const float T_V = Tv * Gl / Cm;
  const float V = (mu_V + 60.0f) * 0.1f;
  const float S = (sigma_V - 4.0f) * (1.0f / 6.0f);
  const float T = T_V - 0.5f;
  const float Vth = (P0 + P1 * V + P2 * S + P3 * T + P4 * fast_log_f32(muGn)) * 1000.0f;
  const float diff = Vth - mu_V;
  if (std::isnan(diff)) {
    return diff;
  }
  const bool zero_tv = (T_V <= 0.0f);
  const bool zero_sig = (sigma_V <= 0.0f);
  const float safe_tv = zero_tv ? 1.0f : T_V;
  const float safe_sig = zero_sig ? 1.0f : sigma_V;
  const float sat = (diff > 0.0f) ? 0.0f : ((diff < 0.0f) ? 2.0f : 1.0f);
  const float erfc_v =
      zero_sig ? sat : erfc_fast_f32(diff / (1.4142135623730951f * safe_sig));
  return zero_tv ? 0.0f : ((0.5f / safe_tv) * (Gl / Cm) * erfc_v * alpha);
}

template <int W>
TVB_HW_NOINLINE static void dfun_crbl(float *dx, const float *x, int node,
                                      int mode, int n_node, int n_modes,
                                      const float *c, const float *p,
                                      int n_parm, bool force_ds64 = false) {
  const float *GrC0 = x + TVB_HW_XOFF(0);
  const float *GoC0 = x + TVB_HW_XOFF(1);
  const float *MLI0 = x + TVB_HW_XOFF(2);
  const float *PC0 = x + TVB_HW_XOFF(3);
  const float *nz0 = x + TVB_HW_XOFF(4);
  float *dGrC = dx + TVB_HW_XOFF(0);
  float *dGoC = dx + TVB_HW_XOFF(1);
  float *dMLI = dx + TVB_HW_XOFF(2);
  float *dPC = dx + TVB_HW_XOFF(3);
  float *dnz = dx + TVB_HW_XOFF(4);
  const float *c_mossy = c + TVB_HW_COFF(0);
  const float *c_par = c + TVB_HW_COFF(1);
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  if (!force_ds64 && !tvb_hw_strict_ieee()) {
#pragma omp simd
    for (int i = 0; i < W; i++) {
      const float GrC = GrC0[i], GoC = GoC0[i], MLI = MLI0[i], PC = PC0[i],
                  noise = nz0[i];
      const float mossy = c_mossy[i], parallel = c_par[i];
      const bool legacy_ee = pk[82 * W + i] != 0.0f;
      const bool add_nz = pk[83 * W + i] != 0.0f;
      const float gL_grc = pk[0 * W + i], gL_goc = pk[1 * W + i],
                  gL_mli = pk[2 * W + i], gL_pc = pk[3 * W + i];
      const float EL_grc = pk[4 * W + i], EL_goc = pk[5 * W + i],
                  EL_mli = pk[6 * W + i], EL_pc = pk[7 * W + i];
      const float Cm_grc = pk[8 * W + i], Cm_goc = pk[9 * W + i],
                  Cm_mli = pk[10 * W + i], Cm_pc = pk[11 * W + i];
      const float E_e = pk[12 * W + i], E_i = pk[13 * W + i];
      const float Q_mf_grc = pk[14 * W + i], Q_mf_goc = pk[15 * W + i];
      const float Q_grc_goc = pk[16 * W + i], Q_grc_mli = pk[17 * W + i],
                  Q_grc_pc = pk[18 * W + i];
      const float Q_goc_grc = pk[19 * W + i], Q_goc_goc = pk[20 * W + i];
      const float Q_mli_mli = pk[21 * W + i], Q_mli_pc = pk[22 * W + i];
      const float tau_mf_grc = pk[23 * W + i], tau_mf_goc = pk[24 * W + i];
      const float tau_grc_goc = pk[25 * W + i], tau_grc_mli = pk[26 * W + i],
                  tau_grc_pc = pk[27 * W + i];
      const float tau_goc_grc = pk[28 * W + i], tau_goc_goc = pk[29 * W + i];
      const float tau_mli_mli = pk[30 * W + i], tau_mli_pc = pk[31 * W + i];
      const float K_mossy_grc = pk[32 * W + i], K_mossy_goc = pk[33 * W + i];
      const float K_grc_goc = pk[34 * W + i], K_grc_mli = pk[35 * W + i],
                  K_grc_pc = pk[36 * W + i];
      const float K_goc_goc = pk[37 * W + i], K_mli_mli = pk[38 * W + i],
                  K_mli_pc = pk[39 * W + i];
      const float alpha_grc = pk[45 * W + i], alpha_goc = pk[46 * W + i],
                  alpha_mli = pk[47 * W + i], alpha_pc = pk[48 * W + i];
      const float inv_T = 1.0f / pk[49 * W + i];
      const float tau_OU = pk[50 * W + i], weight_noise = pk[51 * W + i];
      const float eie = pk[52 * W + i], eiin = pk[53 * W + i],
                  ein_ex = pk[54 * W + i];
      const float fm = pk[55 * W + i], fp = pk[56 * W + i];
      const float mf_to_grc = pk[57 * W + i], mf_to_goc = pk[58 * W + i];
      const float pf_to_goc = pk[59 * W + i], pf_to_mli = pk[60 * W + i],
                  pf_to_pc = pk[61 * W + i];
      const float wn = weight_noise * noise;
      float Fe_tod1 = mossy * fm * mf_to_grc + wn;
      float Fe_tod2 = mossy * fm * mf_to_goc + parallel * fp * pf_to_goc + wn;
      const float nz_mli_pc = add_nz ? wn : 0.0f;
      float Fe_tod3 = parallel * fp * pf_to_mli + nz_mli_pc;
      float Fe_tod4 = parallel * fp * pf_to_pc + nz_mli_pc;
      Fe_tod1 = (Fe_tod1 * K_mossy_grc < 0.0f) ? 0.0f : Fe_tod1;
      Fe_tod2 = (Fe_tod2 * K_mossy_goc < 0.0f) ? 0.0f : Fe_tod2;
      Fe_tod3 = (Fe_tod3 * K_grc_mli < 0.0f) ? 0.0f : Fe_tod3;
      Fe_tod4 = (Fe_tod4 * K_grc_pc < 0.0f) ? 0.0f : Fe_tod4;
      const float goc_Ee = legacy_ee ? E_i : E_e;

      dGrC[i] = (crbl_TF_2d_f32(
                     Fe_tod1 + eie, GoC, 0.0f, eiin, Q_mf_grc, tau_mf_grc, E_e,
                     Q_goc_grc, tau_goc_grc, E_i, gL_grc, Cm_grc, EL_grc,
                     K_mossy_grc, K_mossy_goc, alpha_grc, pk[62 * W + i],
                     pk[63 * W + i], pk[64 * W + i], pk[65 * W + i],
                     pk[66 * W + i]) -
                 GrC) * inv_T;
      dGoC[i] = (crbl_TF_3d_f32(
                     GrC, GoC, Fe_tod2 + ein_ex, Q_grc_goc, tau_grc_goc, goc_Ee,
                     Q_goc_goc, tau_goc_goc, E_i, gL_goc, Cm_goc, EL_goc,
                     K_grc_goc, K_goc_goc, K_mossy_goc, Q_mf_goc, tau_mf_goc,
                     alpha_goc, pk[67 * W + i], pk[68 * W + i], pk[69 * W + i],
                     pk[70 * W + i], pk[71 * W + i]) -
                 GoC) * inv_T;
      dMLI[i] = (crbl_TF_2d_f32(
                     GrC, MLI, Fe_tod3, 0.0f, Q_grc_mli, tau_grc_mli, E_e,
                     Q_mli_mli, tau_mli_mli, E_i, gL_mli, Cm_mli, EL_mli,
                     K_grc_mli, K_mli_mli, alpha_mli, pk[72 * W + i],
                     pk[73 * W + i], pk[74 * W + i], pk[75 * W + i],
                     pk[76 * W + i]) -
                 MLI) * inv_T;
      dPC[i] = (crbl_TF_2d_f32(
                    GrC, MLI, Fe_tod4, 0.0f, Q_grc_pc, tau_grc_pc, E_e,
                    Q_mli_pc, tau_mli_pc, E_i, gL_pc, Cm_pc, EL_pc, K_grc_pc,
                    K_mli_pc, alpha_pc, pk[77 * W + i], pk[78 * W + i],
                    pk[79 * W + i], pk[80 * W + i], pk[81 * W + i]) -
                PC) * inv_T;
      dnz[i] = -noise / tau_OU;
    }
    return;
  }
  for (int i = 0; i < W; i++) {
    double GrC = GrC0[i], GoC = GoC0[i], MLI = MLI0[i], PC = PC0[i],
           noise = nz0[i];
    double mossy = c_mossy[i], parallel = c_par[i];
    bool legacy_ee = TVB_HW_CRBL(pk, 82) != 0.0;
    bool add_nz = TVB_HW_CRBL(pk, 83) != 0.0;
    double P_grc[5], P_goc[5], P_mli[5], P_pc[5];
    for (int k = 0; k < 5; k++) {
      P_grc[k] = TVB_HW_CRBL(pk, 62 + k);
      P_goc[k] = TVB_HW_CRBL(pk, 67 + k);
      P_mli[k] = TVB_HW_CRBL(pk, 72 + k);
      P_pc[k] = TVB_HW_CRBL(pk, 77 + k);
    }
    double gL_grc = TVB_HW_CRBL(pk, 0), gL_goc = TVB_HW_CRBL(pk, 1),
           gL_mli = TVB_HW_CRBL(pk, 2), gL_pc = TVB_HW_CRBL(pk, 3);
    double EL_grc = TVB_HW_CRBL(pk, 4), EL_goc = TVB_HW_CRBL(pk, 5),
           EL_mli = TVB_HW_CRBL(pk, 6), EL_pc = TVB_HW_CRBL(pk, 7);
    double Cm_grc = TVB_HW_CRBL(pk, 8), Cm_goc = TVB_HW_CRBL(pk, 9),
           Cm_mli = TVB_HW_CRBL(pk, 10), Cm_pc = TVB_HW_CRBL(pk, 11);
    double E_e = TVB_HW_CRBL(pk, 12), E_i = TVB_HW_CRBL(pk, 13);
    double Q_mf_grc = TVB_HW_CRBL(pk, 14), Q_mf_goc = TVB_HW_CRBL(pk, 15);
    double Q_grc_goc = TVB_HW_CRBL(pk, 16), Q_grc_mli = TVB_HW_CRBL(pk, 17),
           Q_grc_pc = TVB_HW_CRBL(pk, 18);
    double Q_goc_grc = TVB_HW_CRBL(pk, 19), Q_goc_goc = TVB_HW_CRBL(pk, 20);
    double Q_mli_mli = TVB_HW_CRBL(pk, 21), Q_mli_pc = TVB_HW_CRBL(pk, 22);
    double tau_mf_grc = TVB_HW_CRBL(pk, 23), tau_mf_goc = TVB_HW_CRBL(pk, 24);
    double tau_grc_goc = TVB_HW_CRBL(pk, 25), tau_grc_mli = TVB_HW_CRBL(pk, 26),
           tau_grc_pc = TVB_HW_CRBL(pk, 27);
    double tau_goc_grc = TVB_HW_CRBL(pk, 28), tau_goc_goc = TVB_HW_CRBL(pk, 29);
    double tau_mli_mli = TVB_HW_CRBL(pk, 30), tau_mli_pc = TVB_HW_CRBL(pk, 31);
    double K_mossy_grc = TVB_HW_CRBL(pk, 32), K_mossy_goc = TVB_HW_CRBL(pk, 33);
    double K_grc_goc = TVB_HW_CRBL(pk, 34), K_grc_mli = TVB_HW_CRBL(pk, 35),
           K_grc_pc = TVB_HW_CRBL(pk, 36);
    double K_goc_goc = TVB_HW_CRBL(pk, 37), K_mli_mli = TVB_HW_CRBL(pk, 38),
           K_mli_pc = TVB_HW_CRBL(pk, 39);
    double alpha_grc = TVB_HW_CRBL(pk, 45), alpha_goc = TVB_HW_CRBL(pk, 46),
           alpha_mli = TVB_HW_CRBL(pk, 47), alpha_pc = TVB_HW_CRBL(pk, 48);
    double T = TVB_HW_CRBL(pk, 49);
    double tau_OU = TVB_HW_CRBL(pk, 50), weight_noise = TVB_HW_CRBL(pk, 51);
    double eie = TVB_HW_CRBL(pk, 52), eiin = TVB_HW_CRBL(pk, 53),
           ein_ex = TVB_HW_CRBL(pk, 54);
    double fm = TVB_HW_CRBL(pk, 55), fp = TVB_HW_CRBL(pk, 56);
    double mf_to_grc = TVB_HW_CRBL(pk, 57), mf_to_goc = TVB_HW_CRBL(pk, 58);
    double pf_to_goc = TVB_HW_CRBL(pk, 59), pf_to_mli = TVB_HW_CRBL(pk, 60),
           pf_to_pc = TVB_HW_CRBL(pk, 61);

    double wn = weight_noise * noise;
    double Fe_tod1 = mossy * fm * mf_to_grc + wn;
    double Fe_tod2 = mossy * fm * mf_to_goc + parallel * fp * pf_to_goc + wn;
    double nz_mli_pc = add_nz ? wn : 0.0;
    double Fe_tod3 = parallel * fp * pf_to_mli + nz_mli_pc;
    double Fe_tod4 = parallel * fp * pf_to_pc + nz_mli_pc;

    if (Fe_tod1 * K_mossy_grc < 0.0) Fe_tod1 = 0.0;
    if (Fe_tod2 * K_mossy_goc < 0.0) Fe_tod2 = 0.0;
    if (Fe_tod3 * K_grc_mli < 0.0) Fe_tod3 = 0.0;
    if (Fe_tod4 * K_grc_pc < 0.0) Fe_tod4 = 0.0;

    double Fi_ext = 0.0;
    double goc_Ee = legacy_ee ? E_i : E_e;

    dGrC[i] = (float)((crbl_TF_2d(
                           Fe_tod1 + eie, GoC, 0.0, Fi_ext + eiin, Q_mf_grc,
                           tau_mf_grc, E_e, Q_goc_grc, tau_goc_grc, E_i, gL_grc,
                           Cm_grc, EL_grc, K_mossy_grc, K_mossy_goc, alpha_grc,
                           P_grc) -
                       GrC) /
                      T);
    dGoC[i] = (float)((crbl_TF_3d(
                           GrC, GoC, Fe_tod2 + ein_ex, Q_grc_goc, tau_grc_goc,
                           goc_Ee, Q_goc_goc, tau_goc_goc, E_i, gL_goc, Cm_goc,
                           EL_goc, K_grc_goc, K_goc_goc, K_mossy_goc, Q_mf_goc,
                           tau_mf_goc, alpha_goc, P_goc) -
                       GoC) /
                      T);
    dMLI[i] = (float)((crbl_TF_2d(
                           GrC, MLI, Fe_tod3, Fi_ext, Q_grc_mli, tau_grc_mli,
                           E_e, Q_mli_mli, tau_mli_mli, E_i, gL_mli, Cm_mli,
                           EL_mli, K_grc_mli, K_mli_mli, alpha_mli, P_mli) -
                       MLI) /
                      T);
    dPC[i] = (float)((crbl_TF_2d(GrC, MLI, Fe_tod4, Fi_ext, Q_grc_pc,
                                 tau_grc_pc, E_e, Q_mli_pc, tau_mli_pc, E_i,
                                 gL_pc, Cm_pc, EL_pc, K_grc_pc, K_mli_pc,
                                 alpha_pc, P_pc) -
                      PC) /
                     T);
    dnz[i] = (float)(-noise / tau_OU);
  }
}

#ifdef TVB_HAVE_GEN_KERNELS_HPP
// Legacy MontbrioPazoRoxin adapter (model_id 0): adapts legacy parameter order
// (tau, I, Delta, J, eta, cr[, cv]) and optional n_cvar == 1 to generated
// MontbrioPazoRoxin parameter order (tau, Delta, eta, J, I, cr, cv) with
// n_cvar == 2.
template <int W>
static inline void dfun_mpr_legacy(float *dx, const float *x, int node,
                                   int mode, int n_node, int n_modes,
                                   const float *c, const float *p, int n_parm,
                                   int n_cvar, const float *lc = nullptr) {
  float x_tmp[2 * W];
  float dx_tmp[2 * W];
  float c_tmp[2 * W];
  float p_tmp[7 * W];
  const size_t sw = (size_t)n_modes * (size_t)W;
  const size_t nb = ((size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)W;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  for (int i = 0; i < W; ++i) {
    x_tmp[0 * W + i] = x[(size_t)0 * (size_t)n_node * sw + nb + i];
    x_tmp[1 * W + i] = x[(size_t)1 * (size_t)n_node * sw + nb + i];
    c_tmp[0 * W + i] = c[(size_t)0 * (size_t)n_node * sw + nb + i];
    c_tmp[1 * W + i] =
        (n_cvar >= 2) ? c[(size_t)1 * (size_t)n_node * sw + nb + i] : 0.0f;
    p_tmp[0 * W + i] = pk[0 * W + i];                         // tau
    p_tmp[1 * W + i] = pk[2 * W + i];                         // Delta
    p_tmp[2 * W + i] = pk[4 * W + i];                         // eta
    p_tmp[3 * W + i] = pk[3 * W + i];                         // J
    p_tmp[4 * W + i] = pk[1 * W + i];                         // I
    p_tmp[5 * W + i] = pk[5 * W + i];                         // cr
    p_tmp[6 * W + i] = (n_parm >= 7) ? pk[6 * W + i] : 0.0f;  // cv
  }
  tvb::gen::dfun_MontbrioPazoRoxin_w<W>(dx_tmp, x_tmp, 0, 0, 1, 1, c_tmp, p_tmp,
                                        7, nullptr, lc);
  for (int i = 0; i < W; ++i) {
    dx[(size_t)0 * (size_t)n_node * sw + nb + i] = dx_tmp[0 * W + i];
    dx[(size_t)1 * (size_t)n_node * sw + nb + i] = dx_tmp[1 * W + i];
  }
}

// Fused per-node 1-step / 2-step Heun + bounds + non-finite check + ring push
// specialized per model_id and fixed kMaxSv so loops unroll into registers.
template <int W, int kModelId, int kMaxSv>
static inline void heun_fused_model_loop(
    int n_node, int n_parm, int n_cvar, float dt, int n_sub, uint32_t H_cap,
    uint32_t ring_slot0, int n_hc, const int *hist_cvars, int store_mid_xi,
    const float *sv_lo, const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *__restrict x, float *__restrict xi_mid,
    const float *__restrict c0, const float *__restrict c1,
    const float *__restrict p, const float *__restrict nz0,
    const float *__restrict nz1, float *__restrict ring,
    uint8_t *__restrict lane_nonfinite) {
  bool has_lo[kMaxSv]{};
  bool has_hi[kMaxSv]{};
  float lo_v[kMaxSv]{};
  float hi_v[kMaxSv]{};
  if (sv_lo != nullptr && sv_hi != nullptr) {
    for (int sv = 0; sv < kMaxSv; ++sv) {
      lo_v[sv] = sv_lo[sv];
      hi_v[sv] = sv_hi[sv];
      has_lo[sv] = std::isfinite(lo_v[sv]);
      has_hi[sv] = std::isfinite(hi_v[sv]);
    }
  }
  const float dt_half = dt * 0.5f;
  const uint32_t Hm1 = H_cap - 1u;

  auto apply_loc_bounds = [&](float *__restrict st, int j) {
    if constexpr (kModelId == 0) {
      for (int l = 0; l < W; ++l) {
        if (st[l] < 0.0f) st[l] = 0.0f;
      }
    }
    if (sv_lo != nullptr && sv_hi != nullptr) {
      for (int sv = 0; sv < kMaxSv; ++sv) {
        const bool hl = has_lo[sv];
        const bool hh = has_hi[sv];
        if (!hl && !hh) continue;
        const float lv = lo_v[sv];
        const float hv = hi_v[sv];
        float *base = st + (size_t)sv * (size_t)W;
        for (int l = 0; l < W; ++l) {
          float v = base[l];
          if (hl && v < lv) v = lv;
          if (hh && v > hv) v = hv;
          base[l] = v;
        }
      }
    }
    for (int ci = 0; ci < n_clamp; ++ci) {
      const int sv = clamp_idx[ci];
      const float cv = clamp_val[(size_t)ci * (size_t)n_node + (size_t)j];
      float *base = st + (size_t)sv * (size_t)W;
      for (int l = 0; l < W; ++l) base[l] = cv;
    }
  };

  auto eval_loc_dfun = [&](float *__restrict dx_loc,
                           const float *__restrict x_loc,
                           const float *__restrict c_loc,
                           const float *__restrict p_node) {
    if constexpr (kModelId == 0) {
      dfun_mpr_legacy<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc, p_node, n_parm,
                         n_cvar, nullptr);
    } else if constexpr (kModelId == 2) {
      tvb::gen::dfun_KIonEx_w<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc, p_node,
                                 n_parm, nullptr, nullptr);
    } else if constexpr (kModelId == 11) {
      dfun_zerlaut2<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc, p_node, n_parm,
                       nullptr);
    } else {
      tvb::gen::dfun_MontbrioPazoRoxin_w<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc,
                                            p_node, n_parm, nullptr, nullptr);
    }
  };

  for (int j = 0; j < n_node; ++j) {
    float x_loc[kMaxSv * W];
    float xi_loc[kMaxSv * W];
    float dx1_loc[kMaxSv * W];
    float dx2_loc[kMaxSv * W];
    float c_loc[2 * W];
    const float *p_node = p + (size_t)j * (size_t)n_parm * (size_t)W;

    for (int sv = 0; sv < kMaxSv; ++sv) {
      const float *src_x =
          x + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
      float *dst_x = x_loc + (size_t)sv * (size_t)W;
#pragma omp simd
      for (int l = 0; l < W; ++l) dst_x[l] = src_x[l];
    }

    for (int sub = 0; sub < n_sub; ++sub) {
      const float *c_cur = (sub == 0) ? c0 : c1;
      for (int cv = 0; cv < n_cvar; ++cv) {
        const float *src_c =
            c_cur + ((size_t)cv * (size_t)n_node + (size_t)j) * (size_t)W;
        float *dst_c = c_loc + (size_t)cv * (size_t)W;
#pragma omp simd
        for (int l = 0; l < W; ++l) dst_c[l] = src_c[l];
      }

      const float *nz_cur = (sub == 0) ? nz0 : nz1;
      eval_loc_dfun(dx1_loc, x_loc, c_loc, p_node);

      if (nz_cur != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const size_t off = (size_t)sv * (size_t)W;
          const float *nzw =
              nz_cur + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            xi_loc[off + (size_t)l] =
                x_loc[off + (size_t)l] + dt * dx1_loc[off + (size_t)l] + nzw[l];
          }
        }
      } else {
        constexpr size_t nw = (size_t)kMaxSv * (size_t)W;
#pragma omp simd
        for (size_t k = 0; k < nw; ++k) {
          xi_loc[k] = x_loc[k] + dt * dx1_loc[k];
        }
      }
      apply_loc_bounds(xi_loc, j);

      eval_loc_dfun(dx2_loc, xi_loc, c_loc, p_node);

      if (nz_cur != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const size_t off = (size_t)sv * (size_t)W;
          const float *nzw =
              nz_cur + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            x_loc[off + (size_t)l] +=
                dt_half * (dx1_loc[off + (size_t)l] + dx2_loc[off + (size_t)l]) +
                nzw[l];
          }
        }
      } else {
        constexpr size_t nw = (size_t)kMaxSv * (size_t)W;
#pragma omp simd
        for (size_t k = 0; k < nw; ++k) {
          x_loc[k] += dt_half * (dx1_loc[k] + dx2_loc[k]);
        }
      }
      apply_loc_bounds(x_loc, j);

      for (int sv = 0; sv < kMaxSv; ++sv) {
        const float *xv = x_loc + (size_t)sv * (size_t)W;
        for (int l = 0; l < W; ++l) {
          if (!std::isfinite(xv[l])) lane_nonfinite[l] = 1u;
        }
      }

      if (n_hc > 0) {
        const uint32_t slot = (ring_slot0 + static_cast<uint32_t>(sub)) & Hm1;
        for (int hc = 0; hc < n_hc; ++hc) {
          const int sv = hist_cvars[hc];
          const float *src_r = x_loc + (size_t)sv * (size_t)W;
          float *dst_r =
              ring + (((size_t)hc * (size_t)n_node + (size_t)j) *
                          (size_t)H_cap +
                      (size_t)slot) *
                         (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) dst_r[l] = src_r[l];
        }
      }

      if (n_sub == 2 && sub == 0 && store_mid_xi != 0 && xi_mid != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const float *src_m = x_loc + (size_t)sv * (size_t)W;
          float *dst_m =
              xi_mid + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) dst_m[l] = src_m[l];
        }
      }
    }

    for (int sv = 0; sv < kMaxSv; ++sv) {
      const float *src_x = x_loc + (size_t)sv * (size_t)W;
      float *dst_x = x + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
      for (int l = 0; l < W; ++l) dst_x[l] = src_x[l];
    }
  }
}

template <int W>
static inline int heun_fused_mpr_kionex(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *__restrict x, float *__restrict xi_mid,
    const float *__restrict c0, const float *__restrict c1,
    const float *__restrict p, const float *__restrict nz0,
    const float *__restrict nz1, float *__restrict ring,
    uint8_t *__restrict lane_nonfinite, int substep_policy = -1) {
  if (n_cvar <= 0 || n_cvar > 2 || (n_sub != 1 && n_sub != 2)) return 0;
  if (model_id == 0 && n_svar == 2) {
    heun_fused_model_loop<W, 0, 2>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  if (substep_policy == 1 && n_svar == 2) {
    heun_fused_model_loop<W, 1, 2>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  if (substep_policy == 2 && n_svar == 5) {
    heun_fused_model_loop<W, 2, 5>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  if (model_id == 11 && n_svar == 8 && n_cvar == 1) {
    heun_fused_model_loop<W, 11, 8>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  (void)substep_policy;
  return 0;
}
#endif

// ---------------------------------------------------------------------------
// Templated AD kernels for handwritten models (ids 0, 10, 11, 12)
// Active when src/tvb_dual.hpp is included beforehand.
// ---------------------------------------------------------------------------
#ifdef TVB_HAS_DUAL_HPP

template <typename S>
TVB_HW_INLINE S z_fluct_muV_ad(
    const S &gL, const S &Cm, const S &Qe, const S &te, const S &Ee,
    const S &Qi, const S &ti, const S &Ei, const S &Nt, const S &pce,
    const S &pci, const S &g, const S &Ke, const S &Ki, const S &Fe,
    const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &wad, const S &E_L,
    S &muV, S &sigV, S &tV) {
  const S fe = (Fe + S(1.0e-6)) * (S(1.0) - g) * pce * Nt + Fe_ext * Ke;
  const S fi = (Fi + S(1.0e-6)) * g * pci * Nt + Fi_ext * Ki;
  const S muGe = Qe * te * fe;
  const S muGi = Qi * ti * fi;
  const S muG = gL + muGe + muGi;
  const S Tm = Cm / muG;
  muV = (muGe * Ee + muGi * Ei + gL * E_L - wad) / muG;
  const S Ue = Qe / muG * (Ee - muV);
  const S Ui = Qi / muG * (Ei - muV);
  const S ue_te = Ue * te;
  const S ui_ti = Ui * ti;
  const S ue_te2 = ue_te * ue_te;
  const S ui_ti2 = ui_ti * ui_ti;
  sigV = tvb::ad::tvb_ad_sqrt(fe * ue_te2 / (S(2.0) * (te + Tm)) +
                              fi * ui_ti2 / (S(2.0) * (ti + Tm)));
  const S tvn = fe * ue_te2 + fi * ui_ti2;
  const S tvd = fe * ue_te2 / (te + Tm) + fi * ui_ti2 / (ti + Tm);
  tV = (tvb::ad::tvb_primal(tvd) != 0.0) ? (tvn / tvd) : S(1.0);
  return muV;
}

template <typename S>
TVB_HW_INLINE S z_threshold_ad(const S &muV, const S &sigV, const S &TvN,
                               const S P[10]) {
  const S V = (muV + S(60.0)) / S(10.0);
  const S S_n = (sigV - S(4.0)) / S(6.0);
  const S T_n = (TvN - S(0.5)) / S(1.0);
  return P[0] + P[1] * V + P[2] * S_n + P[3] * T_n + P[4] * V * V +
         P[5] * S_n * S_n + P[6] * T_n * T_n + P[7] * V * S_n + P[8] * V * T_n +
         P[9] * S_n * T_n;
}

template <typename S>
TVB_HW_INLINE S z_make_nan_ad(double nan_v) noexcept {
  if constexpr (tvb::ad::DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T nv = z_make_nan_ad<T>(nan_v);
    S r;
    r.val = nv;
    for (int k = 0; k < S::width; ++k) r.dot[k] = nv;
    return r;
  } else {
    return static_cast<S>(nan_v);
  }
}

template <typename S>
TVB_HW_INLINE S z_TF_ad(
    const S &gL, const S &Cm, const S &Qe, const S &te, const S &Ee,
    const S &Qi, const S &ti, const S &Ei, const S &Nt, const S &pce,
    const S &pci, const S &g, const S &Ke, const S &Ki, const S &Fe,
    const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &wad, const S &E_L,
    const S P[10]) {
  S muV, sigV, tV;
  z_fluct_muV_ad(gL, Cm, Qe, te, Ee, Qi, ti, Ei, Nt, pce, pci, g, Ke, Ki, Fe, Fi,
                 Fe_ext, Fi_ext, wad, E_L, muV, sigV, tV);
  const S TvN = tV * gL / Cm;
  const S Vth = z_threshold_ad(muV, sigV, TvN, P) * S(1000.0);
  const S diff = Vth - muV;
  const double sig_p = static_cast<double>(tvb::ad::tvb_primal(sigV));
  if (sig_p <= 0.0) {
    // Zero-variance limit: avoid 0/0 or 0 * ±inf/NaN in tvb_ad_erfc.
    const double d_p = static_cast<double>(tvb::ad::tvb_primal(diff));
    if (std::isnan(d_p)) {
      return z_make_nan_ad<S>(d_p);
    }
    const double sat = (d_p > 0.0) ? 0.0 : ((d_p < 0.0) ? 2.0 : 1.0);
    return S(sat) / (S(2.0) * tV);
  }
  const S arg = diff / (S(1.4142135623730951) * sigV);
  const double arg_p = static_cast<double>(tvb::ad::tvb_primal(arg));
  if (arg_p * arg_p > 700.0) {
    // Saturated erfc tail: zero derivatives instead of 0 * ±inf/NaN.
    const double sat = (arg_p > 0.0) ? 0.0 : 2.0;
    return S(sat) / (S(2.0) * tV);
  }
  return tvb::ad::tvb_ad_erfc(arg) / (S(2.0) * tV);
}

template <typename Scalar>
static inline void dfun_zerlaut1_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm,
    const Scalar *__restrict lc = nullptr) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;

  auto rd = [&](const Scalar &v) { return tvb::ad::tvb_cast_scalar<Inner>(v); };
  const Inner gL = rd(pk[0]), ELe = rd(pk[1]), ELi = rd(pk[2]), Cm = rd(pk[3]),
              be = rd(pk[4]), ae = rd(pk[5]), bi = rd(pk[6]), ai = rd(pk[7]),
              tw_e = rd(pk[8]), tw_i = rd(pk[9]), eE = rd(pk[10]), eI = rd(pk[11]),
              Qe = rd(pk[12]), Qi = rd(pk[13]), te = rd(pk[14]), ti = rd(pk[15]),
              Nt = rd(pk[16]), pce = rd(pk[17]), pci = rd(pk[18]), g = rd(pk[19]),
              Ke = rd(pk[20]), Ki = rd(pk[21]), T = rd(pk[22]),
              exex = rd(pk[23]), exin = rd(pk[24]), inex = rd(pk[25]),
              inin = rd(pk[26]), tou = rd(pk[27]), wn = rd(pk[28]);
  Inner Pe[10], Pi[10];
  for (int k = 0; k < 10; ++k) {
    Pe[k] = rd(pk[29 + k]);
    Pi[k] = rd(pk[39 + k]);
  }
  const Inner E = rd(x[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner I = rd(x[(size_t)1 * (size_t)n_node * sw + nb]);
  const Inner We = rd(x[(size_t)2 * (size_t)n_node * sw + nb]);
  const Inner Wi = rd(x[(size_t)3 * (size_t)n_node * sw + nb]);
  const Inner ou = rd(x[(size_t)4 * (size_t)n_node * sw + nb]);
  const Inner lc_E =
      (lc != nullptr) ? rd(lc[(size_t)0 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner lc_I =
      (lc != nullptr) ? rd(lc[(size_t)1 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner c0_v = rd(c[(size_t)0 * (size_t)n_node * sw + nb]);
  Inner Fe_ext = c0_v + lc_E + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_ext * Ke)) < 0.0) {
    Fe_ext = Inner(0.0);
  }
  const Inner Fi_ext = lc_I;
  const Inner tf_e = z_TF_ad<Inner>(
      gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
      Fe_ext + exex, Fi_ext + exin, We, ELe, Pe);
  const Inner tf_i = z_TF_ad<Inner>(
      gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
      Fe_ext + inex, Fi_ext + inin, Wi, ELi, Pi);
  Inner muV_e, sig_d, tv_d;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, Fe_ext + exex, Fi_ext + exin, We, ELe, muV_e,
                        sig_d, tv_d);
  Inner muV_i;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, Fe_ext + inex, Fi_ext + inin, Wi, ELi, muV_i,
                        sig_d, tv_d);
  dx[(size_t)0 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>((tf_e - E) / T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>((tf_i - I) / T);
  dx[(size_t)2 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-We / tw_e + be * E +
                                       ae * (muV_e - ELe) / tw_e);
  dx[(size_t)3 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-Wi / tw_i + bi * I +
                                       ai * (muV_i - ELi) / tw_i);
  dx[(size_t)4 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-ou / tou);
}

// Analytical nested-2nd-order dual ZerlautAdaptationSecondOrder AD kernel:
// replaces finite differences (df=1e-7) with exact Dual<Dual<Inner, 2>, 2>
// evaluations so second derivatives carry clean gradients wrt params/state.
template <typename Scalar>
static inline void dfun_zerlaut2_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm,
    const Scalar *__restrict lc = nullptr) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  using D1 = tvb::ad::Dual<Inner, 2>;
  using D2 = tvb::ad::Dual<D1, 2>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;

  auto rd = [&](const Scalar &v) { return tvb::ad::tvb_cast_scalar<Inner>(v); };
  const Inner gL = rd(pk[0]), ELe = rd(pk[1]), ELi = rd(pk[2]), Cm = rd(pk[3]),
              be = rd(pk[4]), ae = rd(pk[5]), bi = rd(pk[6]), ai = rd(pk[7]),
              tw_e = rd(pk[8]), tw_i = rd(pk[9]), eE = rd(pk[10]), eI = rd(pk[11]),
              Qe = rd(pk[12]), Qi = rd(pk[13]), te = rd(pk[14]), ti = rd(pk[15]),
              Nt = rd(pk[16]), pce = rd(pk[17]), pci = rd(pk[18]), g = rd(pk[19]),
              Ke = rd(pk[20]), Ki = rd(pk[21]), T = rd(pk[22]),
              exex = rd(pk[23]), exin = rd(pk[24]), inex = rd(pk[25]),
              inin = rd(pk[26]), tou = rd(pk[27]), wn = rd(pk[28]), Si = rd(pk[29]);
  const Inner Ne = Nt * (Inner(1.0) - g);
  const Inner Ni = Nt * g;
  D2 Pe[10], Pi[10];
  for (int k = 0; k < 10; ++k) {
    Pe[k] = D2(D1(rd(pk[30 + k])));
    Pi[k] = D2(D1(rd(pk[40 + k])));
  }
  const Inner gLe_raw = (n_parm > 50) ? rd(pk[50]) : Inner(0.0);
  const Inner gLi_raw = (n_parm > 51) ? rd(pk[51]) : Inner(0.0);
  const Inner gLe = (static_cast<double>(tvb::ad::tvb_primal(gLe_raw)) > 0.05) ? gLe_raw : gL;
  const Inner gLi = (static_cast<double>(tvb::ad::tvb_primal(gLi_raw)) > 0.05) ? gLi_raw : gL;

  const Inner E = rd(x[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner I = rd(x[(size_t)1 * (size_t)n_node * sw + nb]);
  const Inner Cee = rd(x[(size_t)2 * (size_t)n_node * sw + nb]);
  const Inner Cei = rd(x[(size_t)3 * (size_t)n_node * sw + nb]);
  const Inner Cii = rd(x[(size_t)4 * (size_t)n_node * sw + nb]);
  const Inner We = rd(x[(size_t)5 * (size_t)n_node * sw + nb]);
  const Inner Wi = rd(x[(size_t)6 * (size_t)n_node * sw + nb]);
  const Inner ou = rd(x[(size_t)7 * (size_t)n_node * sw + nb]);
  const Inner c0_v = rd(c[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner lc_E =
      (lc != nullptr) ? rd(lc[(size_t)0 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner lc_I =
      (lc != nullptr) ? rd(lc[(size_t)1 * (size_t)n_node * sw + nb]) : Inner(0.0);

  Inner E_in_ex = c0_v + lc_E + exex + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(E_in_ex)) < 0.0) E_in_ex = Inner(0.0);
  Inner I_in_ex = Si * c0_v + lc_E + inex + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(I_in_ex)) < 0.0) I_in_ex = Inner(0.0);
  const Inner E_in_in = lc_I + exin;
  const Inner I_in_in = lc_I + inin;

  // Intentional upstream TVB-AdEx compatibility scaling (R456-BUG-V2-51):
  // derivatives of z_TF are divided by q = 1e3, matching zerlaut.py and
  // upstream tvb_model_reference/src/Zerlaut.py:719-740,
  // Zerlaut_gK_gNa.py:764-785, Zerlaut_trial.py:742-763.
  const Inner inv_q = Inner(1.0e-3);
  D2 fe_d, fi_d;
  fe_d.val.val = E;
  fe_d.val.dot[0] = inv_q;
  fe_d.dot[0].val = inv_q;
  fi_d.val.val = I;
  fi_d.val.dot[1] = inv_q;
  fi_d.dot[1].val = inv_q;

  auto lift = [](const Inner &v) { return D2(D1(v)); };
  const D2 tf_e2 = z_TF_ad<D2>(
      lift(gLe), lift(Cm), lift(Qe), lift(te), lift(eE), lift(Qi), lift(ti),
      lift(eI), lift(Nt), lift(pce), lift(pci), lift(g), lift(Ke), lift(Ki),
      fe_d, fi_d, lift(E_in_ex), lift(E_in_in), lift(We), lift(ELe), Pe);
  const D2 tf_i2 = z_TF_ad<D2>(
      lift(gLi), lift(Cm), lift(Qe), lift(te), lift(eE), lift(Qi), lift(ti),
      lift(eI), lift(Nt), lift(pce), lift(pci), lift(g), lift(Ke), lift(Ki),
      fe_d, fi_d, lift(I_in_ex), lift(I_in_in), lift(Wi), lift(ELi), Pi);

  const Inner _TF_e = tf_e2.val.val;
  const Inner dfe_TF_e = tf_e2.val.dot[0];
  const Inner dfi_TF_e = tf_e2.val.dot[1];
  const Inner d2fefe_e = tf_e2.dot[0].dot[0];
  const Inner d2fefi_e = tf_e2.dot[1].dot[0];
  const Inner d2fife_e = tf_e2.dot[0].dot[1];
  const Inner d2fifi_e = tf_e2.dot[1].dot[1];

  const Inner _TF_i = tf_i2.val.val;
  const Inner dfe_TF_i = tf_i2.val.dot[0];
  const Inner dfi_TF_i = tf_i2.val.dot[1];
  const Inner d2fefe_i = tf_i2.dot[0].dot[0];
  const Inner d2fefi_i = tf_i2.dot[1].dot[0];
  const Inner d2fife_i = tf_i2.dot[0].dot[1];
  const Inner d2fifi_i = tf_i2.dot[1].dot[1];

  Inner muV_e, sig_d, tv_d;
  z_fluct_muV_ad<Inner>(gLe, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, E_in_ex, E_in_in, We, ELe, muV_e, sig_d, tv_d);
  Inner muV_i;
  z_fluct_muV_ad<Inner>(gLi, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, I_in_ex, I_in_in, Wi, ELi, muV_i, sig_d, tv_d);

  dx[(size_t)0 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_e - E + Inner(0.5) * Cee * d2fefe_e + Inner(0.5) * Cei * d2fefi_e +
       Inner(0.5) * Cei * d2fife_e + Inner(0.5) * Cii * d2fifi_e) /
      T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_i - I + Inner(0.5) * Cee * d2fefe_i + Inner(0.5) * Cei * d2fefi_i +
       Inner(0.5) * Cei * d2fife_i + Inner(0.5) * Cii * d2fifi_i) /
      T);
  const Inner shot_e =
      (static_cast<double>(tvb::ad::tvb_primal(Ne)) > 0.0)
          ? (_TF_e * (Inner(1.0) / T - _TF_e) / Ne)
          : Inner(0.0);
  const Inner shot_i =
      (static_cast<double>(tvb::ad::tvb_primal(Ni)) > 0.0)
          ? (_TF_i * (Inner(1.0) / T - _TF_i) / Ni)
          : Inner(0.0);
  dx[(size_t)2 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (shot_e + (_TF_e - E) * (_TF_e - E) +
       Inner(2.0) * Cee * dfe_TF_e + Inner(2.0) * Cei * dfi_TF_e -
       Inner(2.0) * Cee) /
      T);
  dx[(size_t)3 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      ((_TF_e - E) * (_TF_i - I) + Cee * dfe_TF_i + Cei * dfe_TF_e +
       Cei * dfi_TF_i + Cii * dfi_TF_e - Inner(2.0) * Cei) /
      T);
  dx[(size_t)4 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (shot_i + (_TF_i - I) * (_TF_i - I) +
       Inner(2.0) * Cii * dfi_TF_i + Inner(2.0) * Cei * dfe_TF_i -
       Inner(2.0) * Cii) /
      T);
  dx[(size_t)5 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      -We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
  dx[(size_t)6 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      -Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
  dx[(size_t)7 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-ou / tou);
}

template <typename S>
TVB_HW_INLINE void crbl_fluct_2d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &Q_e,
    const S &tau_e, const S &Ee, const S &Q_i, const S &tau_i, const S &Ei,
    const S &Gl, const S &Cm, const S &El, const S &Ke, const S &Ki,
    S &mu_V_out, S &sigma_V_out, S &T_V_out, S &muGn_out) {
  constexpr double kE = 2.718281828459045;
  S fe = (Fe + S(1.0e-6)) + Fe_ext;
  S fi = (Fi + S(1.0e-6)) + Fi_ext;
  const S mu_Ge = Q_e * tau_e * fe * Ke;
  const S mu_Gi = Q_i * tau_i * fi * Ki;
  const S mu_G = Gl + mu_Ge + mu_Gi;
  const S mu_V = (S(kE) * (mu_Ge * Ee + mu_Gi * Ei + Gl * El)) / mu_G;
  const S muGn = mu_G / Gl;
  const S Tm = Cm / mu_G;
  const S Ue = Q_e / mu_G * (Ee - mu_V);
  const S Ui = Q_i / mu_G * (Ei - mu_V);
  const S t_e = (S(kE) * Ue * tau_e) / (S(2.0) * (tau_e + Tm));
  const S t_i = (S(kE) * Ui * tau_i) / (S(2.0) * (tau_i + Tm));
  const S sVe = (S(2.0) * Tm + tau_e) * (t_e * t_e) * Ke * fe;
  const S sVi = (S(2.0) * Tm + tau_i) * (t_i * t_i) * Ki * fi;
  const S sigma_V = tvb::ad::tvb_ad_sqrt(sVe + sVi);
  fe += S(1.0e-9);
  fi += S(1.0e-9);
  const S Tv_num =
      Ke * fe * Ue * Ue * tau_e * tau_e * S(kE * kE) +
      Ki * fi * Ui * Ui * tau_i * tau_i * S(kE * kE);
  const S sv_eps = sigma_V + S(1.0e-20);
  const S Tv = ((S(0.5) * Tv_num) / sv_eps) / sv_eps;
  mu_V_out = mu_V;
  sigma_V_out = sigma_V;
  T_V_out = Tv * Gl / Cm;
  muGn_out = muGn;
}

template <typename S>
TVB_HW_INLINE void crbl_fluct_3d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Qe_gr, const S &Te_gr,
    const S &Ee, const S &Qi, const S &Ti, const S &Ei, const S &Gl,
    const S &Cm, const S &El, const S &Ke_grc, const S &Ki, const S &Ke_ext,
    const S &Qe_ext, const S &Te_ext, S &mu_V_out, S &sigma_V_out, S &T_V_out,
    S &muGn_out) {
  constexpr double kE = 2.718281828459045;
  S fe_g = Fe + S(1.0e-6);
  S fe_m = Fe_ext;
  S fi = Fi + S(1.0e-6);
  const S muGe_g = Qe_gr * Ke_grc * Te_gr * fe_g;
  const S muGe_m = Qe_ext * Ke_ext * Te_ext * fe_m;
  const S muGi = Qi * Ki * Ti * fi;
  const S mu_G = Gl + muGe_g + muGe_m + muGi;
  const S mu_V = (S(kE) * (muGe_g * Ee + muGe_m * Ee + muGi * Ei + Gl * El)) /
                 mu_G;
  const S muGn = mu_G / Gl;
  const S Tm = Cm / mu_G;
  const S Ue_g = Qe_gr / mu_G * (Ee - mu_V);
  const S Ue_m = Qe_ext / mu_G * (Ee - mu_V);
  const S Ui = Qi / mu_G * (Ei - mu_V);
  const S tg = (S(kE) * Ue_g * Te_gr) / (S(2.0) * (Te_gr + Tm));
  const S tm = (S(kE) * Ue_m * Te_ext) / (S(2.0) * (Te_ext + Tm));
  const S ti = (S(kE) * Ui * Ti) / (S(2.0) * (Ti + Tm));
  const S sVe_g = (S(2.0) * Tm + Te_gr) * (tg * tg) * Ke_grc * fe_g;
  const S sVe_m = (S(2.0) * Tm + Te_ext) * (tm * tm) * Ke_ext * fe_m;
  const S sVi = (S(2.0) * Tm + Ti) * (ti * ti) * Ki * fi;
  const S sigma_V = tvb::ad::tvb_ad_sqrt(sVe_g + sVe_m + sVi);
  fe_m += S(1.0e-15);
  fe_g += S(1.0e-15);
  fi += S(1.0e-15);
  const S Tv_num =
      Ke_grc * fe_g * Ue_g * Ue_g * Te_gr * Te_gr * S(kE * kE) +
      Ke_ext * fe_m * Ue_m * Ue_m * Te_ext * Te_ext * S(kE * kE) +
      Ki * fi * Ui * Ui * Ti * Ti * S(kE * kE);
  const S sv_eps = sigma_V + S(1.0e-20);
  const S Tv = ((S(0.5) * Tv_num) / sv_eps) / sv_eps;
  mu_V_out = mu_V;
  sigma_V_out = sigma_V;
  T_V_out = Tv * Gl / Cm;
  muGn_out = muGn;
}

template <typename S>
TVB_HW_INLINE S crbl_threshold_ad(const S &muV, const S &sigmaV, const S &TvN,
                                  const S &muGn, const S P[5]) {
  const S V = (muV + S(60.0)) / S(10.0);
  const S S_n = (sigmaV - S(4.0)) / S(6.0);
  const S T_n = TvN - S(0.5);
  return P[0] + P[1] * V + P[2] * S_n + P[3] * T_n +
         P[4] * tvb::ad::tvb_ad_log(muGn);
}

template <typename S>
TVB_HW_INLINE S crbl_firing_rate_ad(const S &muV, const S &sigmaV, const S &TvN,
                                    const S &Vthre, const S &Gl, const S &Cm,
                                    const S &alpha) {
  const S diff = Vthre - muV;
  const double d_p = static_cast<double>(tvb::ad::tvb_primal(diff));
  if (std::isnan(d_p)) {
    return z_make_nan_ad<S>(d_p);
  }
  const double tv_p = static_cast<double>(tvb::ad::tvb_primal(TvN));
  if (tv_p <= 0.0) {
    return S(0.0);
  }
  const double sig_p = static_cast<double>(tvb::ad::tvb_primal(sigmaV));
  if (sig_p <= 0.0) {
    const double sat = (d_p > 0.0) ? 0.0 : ((d_p < 0.0) ? 2.0 : 1.0);
    return S(sat) * (S(0.5) / TvN) * (Gl / Cm) * alpha;
  }
  return S(0.5) / TvN * Gl / Cm *
         tvb::ad::tvb_ad_erfc(diff / (S(1.4142135623730951) * sigmaV)) *
         alpha;
}

template <typename S>
TVB_HW_INLINE S crbl_TF_2d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &Q_e,
    const S &tau_e, const S &Ee, const S &Q_i, const S &tau_i, const S &Ei,
    const S &Gl, const S &Cm, const S &El, const S &Ke, const S &Ki,
    const S &alpha, const S P[5]) {
  S mu_V, sigma_V, T_V, muGn;
  crbl_fluct_2d_ad(Fe, Fi, Fe_ext, Fi_ext, Q_e, tau_e, Ee, Q_i, tau_i, Ei, Gl,
                   Cm, El, Ke, Ki, mu_V, sigma_V, T_V, muGn);
  const S V_thre = crbl_threshold_ad(mu_V, sigma_V, T_V, muGn, P) * S(1000.0);
  return crbl_firing_rate_ad(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

template <typename S>
TVB_HW_INLINE S crbl_TF_3d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Qe_gr, const S &Te_gr,
    const S &Ee, const S &Qi, const S &Ti, const S &Ei, const S &Gl,
    const S &Cm, const S &El, const S &Ke_grc, const S &Ki, const S &Ke_ext,
    const S &Qe_ext, const S &Te_ext, const S &alpha, const S P[5]) {
  S mu_V, sigma_V, T_V, muGn;
  crbl_fluct_3d_ad(Fe, Fi, Fe_ext, Qe_gr, Te_gr, Ee, Qi, Ti, Ei, Gl, Cm, El,
                   Ke_grc, Ki, Ke_ext, Qe_ext, Te_ext, mu_V, sigma_V, T_V,
                   muGn);
  const S V_thre = crbl_threshold_ad(mu_V, sigma_V, T_V, muGn, P) * S(1000.0);
  return crbl_firing_rate_ad(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

template <typename Scalar>
static inline void dfun_crbl_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;
  auto rd = [&](int k) { return tvb::ad::tvb_cast_scalar<Inner>(pk[k]); };
  auto rx = [&](int sv) {
    return tvb::ad::tvb_cast_scalar<Inner>(
        x[(size_t)sv * (size_t)n_node * sw + nb]);
  };
  const Inner GrC = rx(0), GoC = rx(1), MLI = rx(2), PC = rx(3), noise = rx(4);
  const Inner mossy =
      tvb::ad::tvb_cast_scalar<Inner>(c[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner parallel =
      tvb::ad::tvb_cast_scalar<Inner>(c[(size_t)1 * (size_t)n_node * sw + nb]);
  const bool legacy_ee =
      static_cast<double>(tvb::ad::tvb_primal(pk[82])) != 0.0;
  const bool add_nz =
      static_cast<double>(tvb::ad::tvb_primal(pk[83])) != 0.0;
  Inner P_grc[5], P_goc[5], P_mli[5], P_pc[5];
  for (int k = 0; k < 5; ++k) {
    P_grc[k] = rd(62 + k);
    P_goc[k] = rd(67 + k);
    P_mli[k] = rd(72 + k);
    P_pc[k] = rd(77 + k);
  }
  const Inner gL_grc = rd(0), gL_goc = rd(1), gL_mli = rd(2), gL_pc = rd(3);
  const Inner EL_grc = rd(4), EL_goc = rd(5), EL_mli = rd(6), EL_pc = rd(7);
  const Inner Cm_grc = rd(8), Cm_goc = rd(9), Cm_mli = rd(10), Cm_pc = rd(11);
  const Inner E_e = rd(12), E_i = rd(13);
  const Inner Q_mf_grc = rd(14), Q_mf_goc = rd(15), Q_grc_goc = rd(16),
              Q_grc_mli = rd(17), Q_grc_pc = rd(18), Q_goc_grc = rd(19),
              Q_goc_goc = rd(20), Q_mli_mli = rd(21), Q_mli_pc = rd(22);
  const Inner tau_mf_grc = rd(23), tau_mf_goc = rd(24), tau_grc_goc = rd(25),
              tau_grc_mli = rd(26), tau_grc_pc = rd(27), tau_goc_grc = rd(28),
              tau_goc_goc = rd(29), tau_mli_mli = rd(30), tau_mli_pc = rd(31);
  const Inner K_mossy_grc = rd(32), K_mossy_goc = rd(33), K_grc_goc = rd(34),
              K_grc_mli = rd(35), K_grc_pc = rd(36), K_goc_goc = rd(37),
              K_mli_mli = rd(38), K_mli_pc = rd(39);
  const Inner alpha_grc = rd(45), alpha_goc = rd(46), alpha_mli = rd(47),
              alpha_pc = rd(48);
  const Inner T = rd(49), tau_OU = rd(50), weight_noise = rd(51);
  const Inner eie = rd(52), eiin = rd(53), ein_ex = rd(54);
  const Inner fm = rd(55), fp = rd(56), mf_to_grc = rd(57), mf_to_goc = rd(58),
              pf_to_goc = rd(59), pf_to_mli = rd(60), pf_to_pc = rd(61);

  const Inner wn = weight_noise * noise;
  Inner Fe_tod1 = mossy * fm * mf_to_grc + wn;
  Inner Fe_tod2 = mossy * fm * mf_to_goc + parallel * fp * pf_to_goc + wn;
  const Inner nz_mli_pc = add_nz ? wn : Inner(0.0);
  Inner Fe_tod3 = parallel * fp * pf_to_mli + nz_mli_pc;
  Inner Fe_tod4 = parallel * fp * pf_to_pc + nz_mli_pc;

  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod1 * K_mossy_grc)) < 0.0)
    Fe_tod1 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod2 * K_mossy_goc)) < 0.0)
    Fe_tod2 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod3 * K_grc_mli)) < 0.0)
    Fe_tod3 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod4 * K_grc_pc)) < 0.0)
    Fe_tod4 = Inner(0.0);

  const Inner Fi_ext(0.0);
  const Inner goc_Ee = legacy_ee ? E_i : E_e;

  dx[(size_t)0 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(Fe_tod1 + eie, GoC, Inner(0.0), Fi_ext + eiin, Q_mf_grc,
                     tau_mf_grc, E_e, Q_goc_grc, tau_goc_grc, E_i, gL_grc,
                     Cm_grc, EL_grc, K_mossy_grc, K_mossy_goc, alpha_grc,
                     P_grc) -
       GrC) /
      T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_3d_ad(GrC, GoC, Fe_tod2 + ein_ex, Q_grc_goc, tau_grc_goc,
                     goc_Ee, Q_goc_goc, tau_goc_goc, E_i, gL_goc, Cm_goc,
                     EL_goc, K_grc_goc, K_goc_goc, K_mossy_goc, Q_mf_goc,
                     tau_mf_goc, alpha_goc, P_goc) -
       GoC) /
      T);
  dx[(size_t)2 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(GrC, MLI, Fe_tod3, Fi_ext, Q_grc_mli, tau_grc_mli, E_e,
                     Q_mli_mli, tau_mli_mli, E_i, gL_mli, Cm_mli, EL_mli,
                     K_grc_mli, K_mli_mli, alpha_mli, P_mli) -
       MLI) /
      T);
  dx[(size_t)3 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(GrC, MLI, Fe_tod4, Fi_ext, Q_grc_pc, tau_grc_pc, E_e,
                     Q_mli_pc, tau_mli_pc, E_i, gL_pc, Cm_pc, EL_pc, K_grc_pc,
                     K_mli_pc, alpha_pc, P_pc) -
       PC) /
      T);
  dx[(size_t)4 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-noise / tau_OU);
}

#ifdef TVB_HAVE_GEN_KERNELS_HPP
template <typename Scalar>
static inline void dfun_mpr_legacy_ad(
    Scalar *dx, const Scalar *x, int node, int mode, int n_node, int n_modes,
    const Scalar *c, const Scalar *p, int n_parm, int n_cvar,
    const Scalar *lc = nullptr) {
  Scalar x_tmp[2];
  Scalar dx_tmp[2];
  Scalar c_tmp[2];
  Scalar p_tmp[7];
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;
  x_tmp[0] = x[(size_t)0 * (size_t)n_node * sw + nb];
  x_tmp[1] = x[(size_t)1 * (size_t)n_node * sw + nb];
  c_tmp[0] = c[(size_t)0 * (size_t)n_node * sw + nb];
  c_tmp[1] =
      (n_cvar >= 2) ? c[(size_t)1 * (size_t)n_node * sw + nb] : Scalar(0.0);
  p_tmp[0] = pk[0];
  p_tmp[1] = pk[2];
  p_tmp[2] = pk[4];
  p_tmp[3] = pk[3];
  p_tmp[4] = pk[1];
  p_tmp[5] = pk[5];
  p_tmp[6] = (n_parm >= 7) ? pk[6] : Scalar(0.0);
  tvb::gen::ad::dfun_MontbrioPazoRoxin_ad<Scalar>(dx_tmp, x_tmp, 0, 0, 1, 1,
                                                  c_tmp, p_tmp, 7, nullptr, lc);
  dx[(size_t)0 * (size_t)n_node * sw + nb] = dx_tmp[0];
  dx[(size_t)1 * (size_t)n_node * sw + nb] = dx_tmp[1];
}
#endif

#endif  // TVB_HAS_DUAL_HPP

#undef TVB_HW_CRBL
#undef TVB_HW_XOFF
#undef TVB_HW_COFF
#undef TVB_HW_LCOFF
#undef TVB_HW_INLINE
#undef TVB_HW_NOINLINE
