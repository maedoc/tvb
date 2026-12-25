// @include "common/tvb_dfun_common.wgsl"

// Handwritten WGSL model_id 11: ZerlautAdaptationSecondOrder
// Evaluates exact analytical 2nd-order Taylor jet of z_TF (eliminating the
// 1e-8 finite-difference cancellation denominator).
//   ubo.flags.w bit 1 (0x2): when set (:ds64), run emulated double-single ZJet2;
//   otherwise run native f32 ZJet2F (~6-7 digits accuracy, >2x lower register pressure).
// Optional per-population leak conductances: slots 50 (g_L_e), 51 (g_L_i) (> 0.05 overrides g_L).

struct ZJet2F {
  v: f32,
  de: f32,
  di: f32,
  hee: f32,
  hei: f32,
  hii: f32,
};

fn zjf_const(c: f32) -> ZJet2F {
  return ZJet2F(c, 0.0, 0.0, 0.0, 0.0, 0.0);
}

fn zjf_add(a: ZJet2F, b: ZJet2F) -> ZJet2F {
  return ZJet2F(a.v + b.v, a.de + b.de, a.di + b.di, a.hee + b.hee, a.hei + b.hei, a.hii + b.hii);
}

fn zjf_sub(a: ZJet2F, b: ZJet2F) -> ZJet2F {
  return ZJet2F(a.v - b.v, a.de - b.de, a.di - b.di, a.hee - b.hee, a.hei - b.hei, a.hii - b.hii);
}

fn zjf_mul(a: ZJet2F, b: ZJet2F) -> ZJet2F {
  return ZJet2F(
    a.v * b.v,
    a.v * b.de + a.de * b.v,
    a.v * b.di + a.di * b.v,
    a.v * b.hee + a.hee * b.v + 2.0 * a.de * b.de,
    a.v * b.hei + a.hei * b.v + a.de * b.di + a.di * b.de,
    a.v * b.hii + a.hii * b.v + 2.0 * a.di * b.di
  );
}

fn zjf_scale(a: ZJet2F, s: f32) -> ZJet2F {
  return ZJet2F(a.v * s, a.de * s, a.di * s, a.hee * s, a.hei * s, a.hii * s);
}

fn zjf_div(a: ZJet2F, b: ZJet2F) -> ZJet2F {
  let inv: f32 = 1.0 / b.v;
  let inv2: f32 = inv * inv;
  let rv: f32 = a.v * inv;
  let rde: f32 = (a.de * b.v - a.v * b.de) * inv2;
  let rdi: f32 = (a.di * b.v - a.v * b.di) * inv2;
  return ZJet2F(
    rv,
    rde,
    rdi,
    (a.hee - (2.0 * rde * b.de + rv * b.hee)) * inv,
    (a.hei - (rde * b.di + rdi * b.de + rv * b.hei)) * inv,
    (a.hii - (2.0 * rdi * b.di + rv * b.hii)) * inv
  );
}

fn zjf_sqrt(a: ZJet2F) -> ZJet2F {
  let nonpos: bool = a.v <= 0.0;
  let no_deriv: bool = a.v <= 1.0e-25;
  let safe_v: f32 = select(a.v, 1.0, no_deriv);
  let s_safe: f32 = sqrt(select(a.v, 1.0, nonpos));
  let sv: f32 = select(s_safe, 0.0, nonpos);
  let d1: f32 = select(0.5 / sqrt(safe_v), 0.0, no_deriv);
  let d2: f32 = select(-d1 / (2.0 * safe_v), 0.0, no_deriv);
  return ZJet2F(
    sv,
    select(d1 * a.de, 0.0, no_deriv),
    select(d1 * a.di, 0.0, no_deriv),
    select(d1 * a.hee + d2 * a.de * a.de, 0.0, no_deriv),
    select(d1 * a.hei + d2 * a.de * a.di, 0.0, no_deriv),
    select(d1 * a.hii + d2 * a.di * a.di, 0.0, no_deriv)
  );
}

// Numerical Recipes erfcc in pure f32: max fractional error < 1.2e-7 on (-inf, +inf).
fn erfc_fast_f32(x: f32) -> f32 {
  let z: f32 = abs(x);
  if (z > 10.0) {
    return select(0.0, 2.0, x < 0.0);
  }
  let t: f32 = 1.0 / (1.0 + 0.5 * z);
  let poly: f32 = -1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
      t * (-0.82215223 + t * 0.17087277))))))));
  let r: f32 = t * exp(-z * z + poly);
  return select(r, 2.0 - r, x < 0.0);
}

fn zjf_erfc(u: ZJet2F) -> ZJet2F {
  let val: f32 = erfc_fast_f32(u.v);
  let u2: f32 = u.v * u.v;
  let big: bool = u2 > 80.0;
  let safe_u2: f32 = select(u2, 0.0, big);
  let d1: f32 = select(-1.1283791670955126 * exp(-safe_u2), 0.0, big);
  let d2: f32 = select(-2.0 * u.v * d1, 0.0, big);
  return ZJet2F(
    val,
    select(d1 * u.de, 0.0, big),
    select(d1 * u.di, 0.0, big),
    select(d1 * u.hee + d2 * u.de * u.de, 0.0, big),
    select(d1 * u.hei + d2 * u.de * u.di, 0.0, big),
    select(d1 * u.hii + d2 * u.di * u.di, 0.0, big)
  );
}

fn z2_TF_jet_f32(
    gL: f32, Cm: f32, Qe: f32, te: f32, Ee: f32, Qi: f32, ti: f32, Ei: f32,
    Nt: f32, pce: f32, pci: f32, g: f32, Ke: f32, Ki: f32,
    Fe0: f32, Fi0: f32, Fe_ext: f32, Fi_ext: f32, wad: f32, E_L: f32,
    P: array<f32, 10>, muV0_out: ptr<function, f32>) -> ZJet2F {
  // Intentional upstream TVB-AdEx compatibility scaling (R456-BUG-V2-51):
  // matches zerlaut.py (`2*df*1e3`, `(df*1e3)^2`) and upstream
  // tvb_model_reference/src/Zerlaut.py:719-740, Zerlaut_gK_gNa.py:764-785,
  // Zerlaut_trial.py:742-763, which all Zerlaut2 demos/tests calibrate against.
  let inv_q: f32 = 1.0e-3;
  let Fe: ZJet2F = ZJet2F(Fe0, inv_q, 0.0, 0.0, 0.0, 0.0);
  let Fi: ZJet2F = ZJet2F(Fi0, 0.0, inv_q, 0.0, 0.0, 0.0);

  let eps: f32 = 1.0e-6;
  let ke_fac: f32 = (1.0 - g) * pce * Nt;
  let ki_fac: f32 = g * pci * Nt;
  let fe: ZJet2F = zjf_add(zjf_scale(zjf_add(Fe, zjf_const(eps)), ke_fac), zjf_const(Fe_ext * Ke));
  let fi: ZJet2F = zjf_add(zjf_scale(zjf_add(Fi, zjf_const(eps)), ki_fac), zjf_const(Fi_ext * Ki));

  let muGe: ZJet2F = zjf_scale(fe, Qe * te);
  let muGi: ZJet2F = zjf_scale(fi, Qi * ti);
  let muG: ZJet2F = zjf_add(zjf_const(gL), zjf_add(muGe, muGi));
  let Tm: ZJet2F = zjf_div(zjf_const(Cm), muG);
  let numV: ZJet2F = zjf_sub(
    zjf_add(zjf_scale(muGe, Ee), zjf_add(zjf_scale(muGi, Ei), zjf_const(gL * E_L))),
    zjf_const(wad)
  );
  let muV: ZJet2F = zjf_div(numV, muG);
  *muV0_out = muV.v;

  let Ue: ZJet2F = zjf_mul(zjf_div(zjf_const(Qe), muG), zjf_sub(zjf_const(Ee), muV));
  let Ui: ZJet2F = zjf_mul(zjf_div(zjf_const(Qi), muG), zjf_sub(zjf_const(Ei), muV));
  let uete: ZJet2F = zjf_scale(Ue, te);
  let uiti: ZJet2F = zjf_scale(Ui, ti);
  let fe_ue2: ZJet2F = zjf_mul(fe, zjf_mul(uete, uete));
  let fi_ui2: ZJet2F = zjf_mul(fi, zjf_mul(uiti, uiti));
  let den_e: ZJet2F = zjf_add(zjf_const(te), Tm);
  let den_i: ZJet2F = zjf_add(zjf_const(ti), Tm);
  let q_e: ZJet2F = zjf_div(fe_ue2, den_e);
  let q_i: ZJet2F = zjf_div(fi_ui2, den_i);

  let sigV: ZJet2F = zjf_sqrt(zjf_scale(zjf_add(q_e, q_i), 0.5));
  let tvn: ZJet2F = zjf_add(fe_ue2, fi_ui2);
  let tvd: ZJet2F = zjf_add(q_e, q_i);
  var tV: ZJet2F = zjf_const(1.0);
  if (tvd.v != 0.0) {
    tV = zjf_div(tvn, tvd);
  }

  let TvN: ZJet2F = zjf_scale(tV, gL / Cm);
  let V: ZJet2F = zjf_scale(zjf_add(muV, zjf_const(60.0)), 0.1);
  let S: ZJet2F = zjf_scale(zjf_sub(sigV, zjf_const(4.0)), 1.0 / 6.0);
  let T: ZJet2F = zjf_sub(TvN, zjf_const(0.5));

  var Vth: ZJet2F = zjf_const(P[0]);
  Vth = zjf_add(Vth, zjf_scale(V, P[1]));
  Vth = zjf_add(Vth, zjf_scale(S, P[2]));
  Vth = zjf_add(Vth, zjf_scale(T, P[3]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, V), P[4]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(S, S), P[5]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(T, T), P[6]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, S), P[7]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(V, T), P[8]));
  Vth = zjf_add(Vth, zjf_scale(zjf_mul(S, T), P[9]));
  Vth = zjf_scale(Vth, 1000.0);

  let diff: ZJet2F = zjf_sub(Vth, muV);
  if (sigV.v <= 0.0) {
    if (f32_isnan(diff.v)) {
      return zjf_const(diff.v);
    }
    let sat: f32 = select(select(1.0, 2.0, diff.v < 0.0), 0.0, diff.v > 0.0);
    return zjf_div(zjf_const(sat), zjf_scale(tV, 2.0));
  }
  let arg: ZJet2F = zjf_div(diff, zjf_scale(sigV, 1.4142135623730951));
  return zjf_div(zjf_erfc(arg), zjf_scale(tV, 2.0));
}

struct ZJet2 {
  v: fp64,
  de: fp64,
  di: fp64,
  hee: fp64,
  hei: fp64,
  hii: fp64,
};

fn zj_const(c: fp64) -> ZJet2 {
  var r: ZJet2;
  r.v = c;
  r.de = FP64_ZERO;
  r.di = FP64_ZERO;
  r.hee = FP64_ZERO;
  r.hei = FP64_ZERO;
  r.hii = FP64_ZERO;
  return r;
}

fn zj_add(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_add(a.v, b.v);
  r.de = fp64_add(a.de, b.de);
  r.di = fp64_add(a.di, b.di);
  r.hee = fp64_add(a.hee, b.hee);
  r.hei = fp64_add(a.hei, b.hei);
  r.hii = fp64_add(a.hii, b.hii);
  return r;
}

fn zj_sub(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_sub(a.v, b.v);
  r.de = fp64_sub(a.de, b.de);
  r.di = fp64_sub(a.di, b.di);
  r.hee = fp64_sub(a.hee, b.hee);
  r.hei = fp64_sub(a.hei, b.hei);
  r.hii = fp64_sub(a.hii, b.hii);
  return r;
}

fn zj_mul(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_mul(a.v, b.v);
  r.de = fp64_add(fp64_mul(a.v, b.de), fp64_mul(a.de, b.v));
  r.di = fp64_add(fp64_mul(a.v, b.di), fp64_mul(a.di, b.v));
  r.hee = fp64_add(fp64_add(fp64_mul(a.v, b.hee), fp64_mul(a.hee, b.v)),
                   fp64_mul(FP64_TWO, fp64_mul(a.de, b.de)));
  r.hei = fp64_add(fp64_add(fp64_mul(a.v, b.hei), fp64_mul(a.hei, b.v)),
                   fp64_add(fp64_mul(a.de, b.di), fp64_mul(a.di, b.de)));
  r.hii = fp64_add(fp64_add(fp64_mul(a.v, b.hii), fp64_mul(a.hii, b.v)),
                   fp64_mul(FP64_TWO, fp64_mul(a.di, b.di)));
  return r;
}

fn zj_div(a: ZJet2, b: ZJet2) -> ZJet2 {
  let inv: fp64 = fp64_div(FP64_ONE, b.v);
  let inv2: fp64 = fp64_sq(inv);
  var r: ZJet2;
  r.v = fp64_mul(a.v, inv);
  r.de = fp64_mul(fp64_sub(fp64_mul(a.de, b.v), fp64_mul(a.v, b.de)), inv2);
  r.di = fp64_mul(fp64_sub(fp64_mul(a.di, b.v), fp64_mul(a.v, b.di)), inv2);
  r.hee = fp64_div(fp64_sub(a.hee, fp64_add(fp64_mul(FP64_TWO, fp64_mul(r.de, b.de)),
                                            fp64_mul(r.v, b.hee))), b.v);
  r.hei = fp64_div(fp64_sub(a.hei, fp64_add(fp64_add(fp64_mul(r.de, b.di), fp64_mul(r.di, b.de)),
                                            fp64_mul(r.v, b.hei))), b.v);
  r.hii = fp64_div(fp64_sub(a.hii, fp64_add(fp64_mul(FP64_TWO, fp64_mul(r.di, b.di)),
                                            fp64_mul(r.v, b.hii))), b.v);
  return r;
}

fn zj_sqrt(a: ZJet2) -> ZJet2 {
  let nonpos: bool = fp64_le(a.v, FP64_ZERO);
  let no_deriv: bool = fp64_le(a.v, vec2<f32>(1.0e-25, 0.0));
  let safe_v: fp64 = select(a.v, FP64_ONE, no_deriv);
  let s_safe: fp64 = fp64_sqrt(select(a.v, FP64_ONE, nonpos));
  let sv: fp64 = select(s_safe, FP64_ZERO, nonpos);
  let d1: fp64 = select(fp64_div(FP64_HALF, fp64_sqrt(safe_v)), FP64_ZERO, no_deriv);
  let d2: fp64 = select(fp64_neg(fp64_div(d1, fp64_mul(FP64_TWO, safe_v))), FP64_ZERO, no_deriv);
  var r: ZJet2;
  r.v = sv;
  r.de = select(fp64_mul(d1, a.de), FP64_ZERO, no_deriv);
  r.di = select(fp64_mul(d1, a.di), FP64_ZERO, no_deriv);
  r.hee = select(fp64_add(fp64_mul(d1, a.hee), fp64_mul(d2, fp64_sq(a.de))), FP64_ZERO, no_deriv);
  r.hei = select(fp64_add(fp64_mul(d1, a.hei), fp64_mul(d2, fp64_mul(a.de, a.di))), FP64_ZERO, no_deriv);
  r.hii = select(fp64_add(fp64_mul(d1, a.hii), fp64_mul(d2, fp64_sq(a.di))), FP64_ZERO, no_deriv);
  return r;
}

fn zj_erfc(u: ZJet2) -> ZJet2 {
  let val: fp64 = fp64_erfc(u.v);
  let u2: fp64 = fp64_sq(u.v);
  let big: bool = fp64_gt(u2, vec2<f32>(700.0, 0.0));
  let safe_u2: fp64 = select(u2, FP64_ZERO, big);
  let two_over_sqrt_pi: fp64 = fp64_mul(FP64_TWO, FP64_INV_SQRT_PI);
  let d1: fp64 = select(fp64_neg(fp64_mul(two_over_sqrt_pi, fp64_exp(fp64_neg(safe_u2)))), FP64_ZERO, big);
  let d2: fp64 = select(fp64_mul(fp64_neg(fp64_mul(FP64_TWO, u.v)), d1), FP64_ZERO, big);
  var r: ZJet2;
  r.v = val;
  r.de = select(fp64_mul(d1, u.de), FP64_ZERO, big);
  r.di = select(fp64_mul(d1, u.di), FP64_ZERO, big);
  r.hee = select(fp64_add(fp64_mul(d1, u.hee), fp64_mul(d2, fp64_sq(u.de))), FP64_ZERO, big);
  r.hei = select(fp64_add(fp64_mul(d1, u.hei), fp64_mul(d2, fp64_mul(u.de, u.di))), FP64_ZERO, big);
  r.hii = select(fp64_add(fp64_mul(d1, u.hii), fp64_mul(d2, fp64_sq(u.di))), FP64_ZERO, big);
  return r;
}

fn z2_TF_jet(
    gL: fp64, Cm: fp64, Qe: fp64, te: fp64, Ee: fp64, Qi: fp64, ti: fp64, Ei: fp64,
    Nt: fp64, pce: fp64, pci: fp64, g: fp64, Ke: fp64, Ki: fp64,
    Fe0: fp64, Fi0: fp64, Fe_ext: fp64, Fi_ext: fp64, wad: fp64, E_L: fp64,
    P: array<fp64, 10>, muV0_out: ptr<function, fp64>) -> ZJet2 {
  // Intentional upstream TVB-AdEx compatibility scaling (R456-BUG-V2-51):
  // matches zerlaut.py (`2*df*1e3`, `(df*1e3)^2`) and upstream
  // tvb_model_reference/src/Zerlaut.py:719-740, Zerlaut_gK_gNa.py:764-785,
  // Zerlaut_trial.py:742-763, which all Zerlaut2 demos/tests calibrate against.
  let inv_q: fp64 = vec2<f32>(0.00100000005, -4.74974504e-11);
  var Fe: ZJet2 = zj_const(Fe0);
  Fe.de = inv_q;
  var Fi: ZJet2 = zj_const(Fi0);
  Fi.di = inv_q;

  let eps: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  let fe: ZJet2 = zj_add(zj_mul(zj_add(Fe, zj_const(eps)), zj_const(fp64_mul(fp64_sub(FP64_ONE, g), fp64_mul(pce, Nt)))),
                         zj_const(fp64_mul(Fe_ext, Ke)));
  let fi: ZJet2 = zj_add(zj_mul(zj_add(Fi, zj_const(eps)), zj_const(fp64_mul(g, fp64_mul(pci, Nt)))),
                         zj_const(fp64_mul(Fi_ext, Ki)));

  let muGe: ZJet2 = zj_mul(fe, zj_const(fp64_mul(Qe, te)));
  let muGi: ZJet2 = zj_mul(fi, zj_const(fp64_mul(Qi, ti)));
  let muG: ZJet2 = zj_add(zj_const(gL), zj_add(muGe, muGi));
  let Tm: ZJet2 = zj_div(zj_const(Cm), muG);
  let numV: ZJet2 = zj_sub(zj_add(zj_mul(muGe, zj_const(Ee)),
                                  zj_add(zj_mul(muGi, zj_const(Ei)), zj_const(fp64_mul(gL, E_L)))),
                           zj_const(wad));
  let muV: ZJet2 = zj_div(numV, muG);
  *muV0_out = muV.v;

  let Ue: ZJet2 = zj_mul(zj_div(zj_const(Qe), muG), zj_sub(zj_const(Ee), muV));
  let Ui: ZJet2 = zj_mul(zj_div(zj_const(Qi), muG), zj_sub(zj_const(Ei), muV));
  let uete: ZJet2 = zj_mul(Ue, zj_const(te));
  let uiti: ZJet2 = zj_mul(Ui, zj_const(ti));
  let uete2: ZJet2 = zj_mul(uete, uete);
  let uiti2: ZJet2 = zj_mul(uiti, uiti);
  let den_e: ZJet2 = zj_add(zj_const(te), Tm);
  let den_i: ZJet2 = zj_add(zj_const(ti), Tm);
  let fe_ue2: ZJet2 = zj_mul(fe, uete2);
  let fi_ui2: ZJet2 = zj_mul(fi, uiti2);

  let sigV: ZJet2 = zj_sqrt(zj_add(zj_div(fe_ue2, zj_mul(zj_const(FP64_TWO), den_e)),
                                   zj_div(fi_ui2, zj_mul(zj_const(FP64_TWO), den_i))));
  let tvn: ZJet2 = zj_add(fe_ue2, fi_ui2);
  let tvd: ZJet2 = zj_add(zj_div(fe_ue2, den_e), zj_div(fi_ui2, den_i));
  var tV: ZJet2;
  if (fp64_ne(tvd.v, FP64_ZERO)) {
    tV = zj_div(tvn, tvd);
  } else {
    tV = zj_const(FP64_ONE);
  }

  let TvN: ZJet2 = zj_mul(tV, zj_const(fp64_div(gL, Cm)));
  let V: ZJet2 = zj_div(zj_add(muV, zj_const(vec2<f32>(60.0, 0.0))),
                        zj_const(vec2<f32>(10.0, 0.0)));
  let S: ZJet2 = zj_div(zj_sub(sigV, zj_const(vec2<f32>(4.0, 0.0))),
                        zj_const(vec2<f32>(6.0, 0.0)));
  let T: ZJet2 = zj_sub(TvN, zj_const(FP64_HALF));

  var Vth: ZJet2 = zj_const(P[0]);
  Vth = zj_add(Vth, zj_mul(zj_const(P[1]), V));
  Vth = zj_add(Vth, zj_mul(zj_const(P[2]), S));
  Vth = zj_add(Vth, zj_mul(zj_const(P[3]), T));
  Vth = zj_add(Vth, zj_mul(zj_const(P[4]), zj_mul(V, V)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[5]), zj_mul(S, S)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[6]), zj_mul(T, T)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[7]), zj_mul(V, S)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[8]), zj_mul(V, T)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[9]), zj_mul(S, T)));
  Vth = zj_mul(Vth, zj_const(vec2<f32>(1000.0, 0.0)));

  let diff: ZJet2 = zj_sub(Vth, muV);
  if (fp64_le(sigV.v, FP64_ZERO)) {
    if (fp64_isnan(diff.v)) {
      return zj_const(diff.v);
    }
    let sat: fp64 = select(select(FP64_ONE, FP64_TWO, fp64_lt(diff.v, FP64_ZERO)),
                           FP64_ZERO, fp64_gt(diff.v, FP64_ZERO));
    return zj_div(zj_const(sat), zj_mul(zj_const(FP64_TWO), tV));
  }
  let arg: ZJet2 = zj_div(diff, zj_mul(zj_const(FP64_SQRT2), sigV));
  return zj_div(zj_erfc(arg), zj_mul(zj_const(FP64_TWO), tV));
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let stage: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);
  let has_lc: u32 = sn_desc(s, 15u);
  let n_lc: u32 = sn_desc(s, 14u);

  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let p_base: u32 = sn_desc(s, 55u);
  let lc_base: u32 = sn_desc(s, 58u);

  let nm_total: u32 = n_nodes * n_modes;
  let total: u32 = nm_total * B_batch;
  let step_g: u32 = nwg.x * 64u;
  let force_ds64: bool = (ubo.flags.w & 2u) != 0u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;

    let gL_f: f32   = sim_f32(pk + 0u * B_stride);
    let ELe_f: f32  = sim_f32(pk + 1u * B_stride);
    let ELi_f: f32  = sim_f32(pk + 2u * B_stride);
    let Cm_f: f32   = sim_f32(pk + 3u * B_stride);
    let be_f: f32   = sim_f32(pk + 4u * B_stride);
    let ae_f: f32   = sim_f32(pk + 5u * B_stride);
    let bi_f: f32   = sim_f32(pk + 6u * B_stride);
    let ai_f: f32   = sim_f32(pk + 7u * B_stride);
    let tw_e_f: f32 = sim_f32(pk + 8u * B_stride);
    let tw_i_f: f32 = sim_f32(pk + 9u * B_stride);
    let eE_f: f32   = sim_f32(pk + 10u * B_stride);
    let eI_f: f32   = sim_f32(pk + 11u * B_stride);
    let Qe_f: f32   = sim_f32(pk + 12u * B_stride);
    let Qi_f: f32   = sim_f32(pk + 13u * B_stride);
    let te_f: f32   = sim_f32(pk + 14u * B_stride);
    let ti_f: f32   = sim_f32(pk + 15u * B_stride);
    let Nt_f: f32   = sim_f32(pk + 16u * B_stride);
    let pce_f: f32  = sim_f32(pk + 17u * B_stride);
    let pci_f: f32  = sim_f32(pk + 18u * B_stride);
    let g_f: f32    = sim_f32(pk + 19u * B_stride);
    let Ke_f: f32   = sim_f32(pk + 20u * B_stride);
    let Ki_f: f32   = sim_f32(pk + 21u * B_stride);
    let T_f: f32    = sim_f32(pk + 22u * B_stride);
    let exex_f: f32 = sim_f32(pk + 23u * B_stride);
    let exin_f: f32 = sim_f32(pk + 24u * B_stride);
    let inex_f: f32 = sim_f32(pk + 25u * B_stride);
    let inin_f: f32 = sim_f32(pk + 26u * B_stride);
    let tou_f: f32  = sim_f32(pk + 27u * B_stride);
    let wn_f: f32   = sim_f32(pk + 28u * B_stride);
    let Si_f: f32   = sim_f32(pk + 29u * B_stride);
    var gLe_raw_f: f32 = 0.0;
    var gLi_raw_f: f32 = 0.0;
    if (n_parm > 50u) { gLe_raw_f = sim_f32(pk + 50u * B_stride); }
    if (n_parm > 51u) { gLi_raw_f = sim_f32(pk + 51u * B_stride); }
    let gLe_f: f32 = select(gL_f, gLe_raw_f, gLe_raw_f > 0.05);
    let gLi_f: f32 = select(gL_f, gLi_raw_f, gLi_raw_f > 0.05);

    let E_f: f32   = sim_f32(x_base + 0u * stride_sv + nb);
    let I_f: f32   = sim_f32(x_base + 1u * stride_sv + nb);
    let Cee_f: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let Cei_f: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let Cii_f: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let We_f: f32  = sim_f32(x_base + 5u * stride_sv + nb);
    let Wi_f: f32  = sim_f32(x_base + 6u * stride_sv + nb);
    let ou_f: f32  = sim_f32(x_base + 7u * stride_sv + nb);

    let c0_f: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    var lc_E_f: f32 = 0.0;
    if (has_lc != 0u && n_lc >= 1u) { lc_E_f = sim_f32(lc_base + 0u * stride_sv + nb); }
    var lc_I_f: f32 = 0.0;
    if (has_lc != 0u && n_lc >= 2u) { lc_I_f = sim_f32(lc_base + 1u * stride_sv + nb); }

    if (!force_ds64) {
      let Ne_f: f32 = Nt_f * (1.0 - g_f);
      let Ni_f: f32 = Nt_f * g_f;
      var Pe_f: array<f32, 10>;
      var Pi_f: array<f32, 10>;
      for (var k: u32 = 0u; k < 10u; k += 1u) {
        Pe_f[k] = sim_f32(pk + (30u + k) * B_stride);
        Pi_f[k] = sim_f32(pk + (40u + k) * B_stride);
      }
      let E_in_ex_f: f32 = max(c0_f + lc_E_f + exex_f + wn_f * ou_f, 0.0);
      let I_in_ex_f: f32 = max(Si_f * c0_f + lc_E_f + inex_f + wn_f * ou_f, 0.0);
      let E_in_in_f: f32 = lc_I_f + exin_f;
      let I_in_in_f: f32 = lc_I_f + inin_f;
      var muV_e_f: f32 = 0.0;
      var muV_i_f: f32 = 0.0;
      let te_jf: ZJet2F = z2_TF_jet_f32(
          gLe_f, Cm_f, Qe_f, te_f, eE_f, Qi_f, ti_f, eI_f, Nt_f, pce_f, pci_f, g_f, Ke_f, Ki_f,
          E_f, I_f, E_in_ex_f, E_in_in_f, We_f, ELe_f, Pe_f, &muV_e_f);
      let ti_jf: ZJet2F = z2_TF_jet_f32(
          gLi_f, Cm_f, Qe_f, te_f, eE_f, Qi_f, ti_f, eI_f, Nt_f, pce_f, pci_f, g_f, Ke_f, Ki_f,
          E_f, I_f, I_in_ex_f, I_in_in_f, Wi_f, ELi_f, Pi_f, &muV_i_f);
      let invT_f: f32 = 1.0 / T_f;
      let dE_f: f32 = ((te_jf.v - E_f) + 0.5 * Cee_f * te_jf.hee + Cei_f * te_jf.hei + 0.5 * Cii_f * te_jf.hii) * invT_f;
      let dI_f: f32 = ((ti_jf.v - I_f) + 0.5 * Cee_f * ti_jf.hee + Cei_f * ti_jf.hei + 0.5 * Cii_f * ti_jf.hii) * invT_f;
      var shot_e_f: f32 = 0.0;
      if (Ne_f > 0.0) {
        shot_e_f = te_jf.v * (invT_f - te_jf.v) / Ne_f;
      }
      var shot_i_f: f32 = 0.0;
      if (Ni_f > 0.0) {
        shot_i_f = ti_jf.v * (invT_f - ti_jf.v) / Ni_f;
      }
      let dCee_f: f32 = (shot_e_f + (te_jf.v - E_f) * (te_jf.v - E_f) +
                         2.0 * Cee_f * te_jf.de + 2.0 * Cei_f * te_jf.di - 2.0 * Cee_f) * invT_f;
      let dCei_f: f32 = ((te_jf.v - E_f) * (ti_jf.v - I_f) + Cee_f * ti_jf.de + Cei_f * te_jf.de +
                         Cei_f * ti_jf.di + Cii_f * te_jf.di - 2.0 * Cei_f) * invT_f;
      let dCii_f: f32 = (shot_i_f + (ti_jf.v - I_f) * (ti_jf.v - I_f) +
                         2.0 * Cii_f * ti_jf.di + 2.0 * Cei_f * ti_jf.de - 2.0 * Cii_f) * invT_f;
      let dWe_f: f32 = -We_f / tw_e_f + be_f * E_f + ae_f * (muV_e_f - ELe_f) / tw_e_f;
      let dWi_f: f32 = -Wi_f / tw_i_f + bi_f * I_f + ai_f * (muV_i_f - ELi_f) / tw_i_f;
      sim_store_f32(dx_base + 0u * stride_sv + nb, dE_f);
      sim_store_f32(dx_base + 1u * stride_sv + nb, dI_f);
      sim_store_f32(dx_base + 2u * stride_sv + nb, dCee_f);
      sim_store_f32(dx_base + 3u * stride_sv + nb, dCei_f);
      sim_store_f32(dx_base + 4u * stride_sv + nb, dCii_f);
      sim_store_f32(dx_base + 5u * stride_sv + nb, dWe_f);
      sim_store_f32(dx_base + 6u * stride_sv + nb, dWi_f);
      sim_store_f32(dx_base + 7u * stride_sv + nb, -ou_f / tou_f);
      continue;
    }

    let gLe: fp64  = fp64_from_float(gLe_f);
    let gLi: fp64  = fp64_from_float(gLi_f);
    let ELe: fp64  = fp64_from_float(ELe_f);
    let ELi: fp64  = fp64_from_float(ELi_f);
    let Cm: fp64   = fp64_from_float(Cm_f);
    let be: fp64   = fp64_from_float(be_f);
    let ae: fp64   = fp64_from_float(ae_f);
    let bi: fp64   = fp64_from_float(bi_f);
    let ai: fp64   = fp64_from_float(ai_f);
    let tw_e: fp64 = fp64_from_float(tw_e_f);
    let tw_i: fp64 = fp64_from_float(tw_i_f);
    let eE: fp64   = fp64_from_float(eE_f);
    let eI: fp64   = fp64_from_float(eI_f);
    let Qe: fp64   = fp64_from_float(Qe_f);
    let Qi: fp64   = fp64_from_float(Qi_f);
    let te: fp64   = fp64_from_float(te_f);
    let ti: fp64   = fp64_from_float(ti_f);
    let Nt: fp64   = fp64_from_float(Nt_f);
    let pce: fp64  = fp64_from_float(pce_f);
    let pci: fp64  = fp64_from_float(pci_f);
    let g: fp64    = fp64_from_float(g_f);
    let Ke: fp64   = fp64_from_float(Ke_f);
    let Ki: fp64   = fp64_from_float(Ki_f);
    let T: fp64    = fp64_from_float(T_f);
    let exex: fp64 = fp64_from_float(exex_f);
    let exin: fp64 = fp64_from_float(exin_f);
    let inex: fp64 = fp64_from_float(inex_f);
    let inin: fp64 = fp64_from_float(inin_f);
    let tou: fp64  = fp64_from_float(tou_f);
    let wn: fp64   = fp64_from_float(wn_f);
    let Si: fp64   = fp64_from_float(Si_f);
    let Ne: fp64   = fp64_mul(Nt, fp64_sub(FP64_ONE, g));
    let Ni: fp64   = fp64_mul(Nt, g);

    var Pe: array<fp64, 10>;
    var Pi: array<fp64, 10>;
    for (var k: u32 = 0u; k < 10u; k += 1u) {
      Pe[k] = fp64_from_float(sim_f32(pk + (30u + k) * B_stride));
      Pi[k] = fp64_from_float(sim_f32(pk + (40u + k) * B_stride));
    }

    let E: fp64   = fp64_from_float(E_f);
    let I: fp64   = fp64_from_float(I_f);
    let Cee: fp64 = fp64_from_float(Cee_f);
    let Cei: fp64 = fp64_from_float(Cei_f);
    let Cii: fp64 = fp64_from_float(Cii_f);
    let We: fp64  = fp64_from_float(We_f);
    let Wi: fp64  = fp64_from_float(Wi_f);
    let ou: fp64  = fp64_from_float(ou_f);

    let c0_v: fp64 = fp64_from_float(c0_f);
    let lc_E: fp64 = fp64_from_float(lc_E_f);
    let lc_I: fp64 = fp64_from_float(lc_I_f);

    var E_in_ex: fp64 = fp64_add(fp64_add(c0_v, lc_E), fp64_add(exex, fp64_mul(wn, ou)));
    if (fp64_lt(E_in_ex, FP64_ZERO)) {
      E_in_ex = FP64_ZERO;
    }
    var I_in_ex: fp64 = fp64_add(fp64_add(fp64_mul(Si, c0_v), lc_E), fp64_add(inex, fp64_mul(wn, ou)));
    if (fp64_lt(I_in_ex, FP64_ZERO)) {
      I_in_ex = FP64_ZERO;
    }
    let E_in_in: fp64 = fp64_add(lc_I, exin);
    let I_in_in: fp64 = fp64_add(lc_I, inin);

    var muV_e: fp64 = FP64_ZERO;
    var muV_i: fp64 = FP64_ZERO;
    var te_j: ZJet2;
    var ti_j: ZJet2;
    for (var pass_idx: u32 = 0u; pass_idx < 2u; pass_idx += 1u) {
      var P_cur: array<fp64, 10>;
      var in_ex: fp64;
      var in_in: fp64;
      var w_cur: fp64;
      var el_cur: fp64;
      var gL_cur: fp64 = gLe;
      if (pass_idx == 0u) {
        for (var k: u32 = 0u; k < 10u; k += 1u) {
          P_cur[k] = Pe[k];
        }
        in_ex = E_in_ex;
        in_in = E_in_in;
        w_cur = We;
        el_cur = ELe;
        gL_cur = gLe;
      } else {
        for (var k: u32 = 0u; k < 10u; k += 1u) {
          P_cur[k] = Pi[k];
        }
        in_ex = I_in_ex;
        in_in = I_in_in;
        w_cur = Wi;
        el_cur = ELi;
        gL_cur = gLi;
      }
      var muV_tmp: fp64 = FP64_ZERO;
      let j_cur: ZJet2 = z2_TF_jet(
          gL_cur, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
          E, I, in_ex, in_in, w_cur, el_cur, P_cur, &muV_tmp);
      if (pass_idx == 0u) {
        te_j = j_cur;
        muV_e = muV_tmp;
      } else {
        ti_j = j_cur;
        muV_i = muV_tmp;
      }
    }

    var dE: fp64 = fp64_add(fp64_sub(te_j.v, E),
                            fp64_add(fp64_mul(FP64_HALF, fp64_mul(Cee, te_j.hee)),
                                     fp64_add(fp64_mul(Cei, te_j.hei),
                                              fp64_mul(FP64_HALF, fp64_mul(Cii, te_j.hii)))));
    dE = fp64_div(dE, T);

    var dI: fp64 = fp64_add(fp64_sub(ti_j.v, I),
                            fp64_add(fp64_mul(FP64_HALF, fp64_mul(Cee, ti_j.hee)),
                                     fp64_add(fp64_mul(Cei, ti_j.hei),
                                              fp64_mul(FP64_HALF, fp64_mul(Cii, ti_j.hii)))));
    dI = fp64_div(dI, T);

    let invT: fp64 = fp64_div(FP64_ONE, T);
    var shot_e: fp64 = FP64_ZERO;
    if (fp64_gt(Ne, FP64_ZERO)) {
      shot_e = fp64_div(fp64_mul(te_j.v, fp64_sub(invT, te_j.v)), Ne);
    }
    var shot_i: fp64 = FP64_ZERO;
    if (fp64_gt(Ni, FP64_ZERO)) {
      shot_i = fp64_div(fp64_mul(ti_j.v, fp64_sub(invT, ti_j.v)), Ni);
    }
    var dCee: fp64 = fp64_add(shot_e,
                              fp64_add(fp64_sq(fp64_sub(te_j.v, E)),
                                       fp64_sub(fp64_add(fp64_mul(FP64_TWO, fp64_mul(Cee, te_j.de)),
                                                         fp64_mul(FP64_TWO, fp64_mul(Cei, te_j.di))),
                                                fp64_mul(FP64_TWO, Cee))));
    dCee = fp64_div(dCee, T);

    var dCei: fp64 = fp64_add(fp64_mul(fp64_sub(te_j.v, E), fp64_sub(ti_j.v, I)),
                              fp64_add(fp64_mul(Cee, ti_j.de),
                                       fp64_add(fp64_mul(Cei, te_j.de),
                                                fp64_add(fp64_mul(Cei, ti_j.di),
                                                         fp64_sub(fp64_mul(Cii, te_j.di),
                                                                  fp64_mul(FP64_TWO, Cei))))));
    dCei = fp64_div(dCei, T);

    var dCii: fp64 = fp64_add(shot_i,
                              fp64_add(fp64_sq(fp64_sub(ti_j.v, I)),
                                       fp64_sub(fp64_add(fp64_mul(FP64_TWO, fp64_mul(Cii, ti_j.di)),
                                                         fp64_mul(FP64_TWO, fp64_mul(Cei, ti_j.de))),
                                                fp64_mul(FP64_TWO, Cii))));
    dCii = fp64_div(dCii, T);

    let dWe: fp64 = fp64_add(fp64_div(fp64_neg(We), tw_e),
                             fp64_add(fp64_mul(be, E), fp64_div(fp64_mul(ae, fp64_sub(muV_e, ELe)), tw_e)));
    let dWi: fp64 = fp64_add(fp64_div(fp64_neg(Wi), tw_i),
                             fp64_add(fp64_mul(bi, I), fp64_div(fp64_mul(ai, fp64_sub(muV_i, ELi)), tw_i)));

    sim_store_f32(dx_base + 0u * stride_sv + nb, fp64_to_float(dE));
    sim_store_f32(dx_base + 1u * stride_sv + nb, fp64_to_float(dI));
    sim_store_f32(dx_base + 2u * stride_sv + nb, fp64_to_float(dCee));
    sim_store_f32(dx_base + 3u * stride_sv + nb, fp64_to_float(dCei));
    sim_store_f32(dx_base + 4u * stride_sv + nb, fp64_to_float(dCii));
    sim_store_f32(dx_base + 5u * stride_sv + nb, fp64_to_float(dWe));
    sim_store_f32(dx_base + 6u * stride_sv + nb, fp64_to_float(dWi));
    sim_store_f32(dx_base + 7u * stride_sv + nb, fp64_to_float(fp64_div(fp64_neg(ou), tou)));
  }
}
