// @include "dl_common.wgsl"

// DL shader 18: Policy-gradient likelihood + entropy loss (one thread per batch row).
// L = -adv * log(pi[act]) - ent_coef * (-sum_a pi[a] * log(pi[a])).
// pc.v0 = (mode_acc, ologits, oact_adv, oout_or_odout),
// pc.v1 = (odlogits, B, A, ent_coef_bits),
// pc.v2 = (scale_bits, 0, 0, 0).
// act_adv[b] = (action, advantage) as 2 f32s.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let ologits = pc.v0.y;
  let oact_adv = pc.v0.z;
  let oout_or_odout = pc.v0.w;
  let odlogits = pc.v1.x;
  let A = pc.v1.z;
  let ent_coef = F(pc.v1.w);
  let sc = F(pc.v2.x);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (A == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var b: u32 = gid.x; b < total; b += step_g) {
    let base = b * A;
    let act_f = S(oact_adv + 2u * b);
    var act_u: u32 = 0u;
    var act_valid = false;
    let a_f = f32(A);
    if (dl_isfinite(act_f) && act_f >= -0.5 && act_f < a_f + 0.5) {
      let ar = round(act_f);
      if (ar >= 0.0 && ar < a_f) {
        let au = u32(ar);
        if (au < A) {
          act_u = au;
          act_valid = true;
        }
      }
    }
    let adv = S(oact_adv + 2u * b + 1u);

    var mx: f32 = S(ologits + base);
    var has_nan = dl_isnan(mx);
    if (!has_nan) {
      for (var a: u32 = 1u; a < A; a += 1u) {
        let v = S(ologits + base + a);
        if (dl_isnan(v)) {
          mx = v;
          has_nan = true;
          break;
        }
        if (v > mx) {
          mx = v;
        }
      }
    }

    if (has_nan) {
      if (mode == 0u) {
        W_acc(oout_or_odout + b, mx, acc);
      } else {
        for (var a: u32 = 0u; a < A; a += 1u) {
          W_acc(odlogits + base + a, mx, acc);
        }
      }
      continue;
    }

    if (dl_is_neginf(mx)) {
      let uni_p = 1.0 / a_f;
      let uni_lp = -log(a_f);
      let ent = -uni_lp;
      if (mode == 0u) {
        let chosen_lp = select(0.0, uni_lp, act_valid);
        W_acc(oout_or_odout + b, sc * (-adv * chosen_lp - ent_coef * ent), acc);
      } else {
        let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
        let w = dout * sc;
        let d_ent = ent_coef * uni_p * (uni_lp + ent);
        for (var a: u32 = 0u; a < A; a += 1u) {
          let ind = select(0.0, 1.0, act_valid && act_u == a);
          W_acc(odlogits + base + a, w * (adv * (uni_p - ind) + d_ent), acc);
        }
      }
      continue;
    }

    if (dl_is_posinf(mx)) {
      var n_inf: u32 = 0u;
      for (var a: u32 = 0u; a < A; a += 1u) {
        if (dl_is_posinf(S(ologits + base + a))) {
          n_inf += 1u;
        }
      }
      let denom = f32(max(1u, n_inf));
      let p_inf = 1.0 / denom;
      let lp_inf = -log(denom);
      let ent = -lp_inf;
      if (mode == 0u) {
        var chosen_lp: f32 = 0.0;
        if (act_valid) {
          let act_is_pinf = dl_is_posinf(S(ologits + base + act_u));
          if (act_is_pinf) {
            chosen_lp = lp_inf;
          } else {
            // Explicit branch + uniform runtime-zero word pc.v2.y (0u) avoids
            // NVIDIA Vulkan miscompiling select(F(0xFF800000u), lp_inf, cond).
            chosen_lp = F(0xFF800000u | pc.v2.y);
          }
        }
        W_acc(oout_or_odout + b, sc * (-adv * chosen_lp - ent_coef * ent), acc);
      } else {
        let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
        let w = dout * sc;
        for (var a: u32 = 0u; a < A; a += 1u) {
          let is_pinf = dl_is_posinf(S(ologits + base + a));
          let p_a = select(0.0, p_inf, is_pinf);
          let ind = select(0.0, 1.0, act_valid && act_u == a);
          let d_ent = select(0.0, ent_coef * p_a * (lp_inf + ent), is_pinf);
          W_acc(odlogits + base + a, w * (adv * (p_a - ind) + d_ent), acc);
        }
      }
      continue;
    }

    var s: f32 = 0.0;
    for (var a: u32 = 0u; a < A; a += 1u) {
      s += exp(S(ologits + base + a) - mx);
    }
    if (!(s > 0.0) || !dl_isfinite(s)) {
      let uni_p = 1.0 / a_f;
      let uni_lp = -log(a_f);
      let ent = -uni_lp;
      if (mode == 0u) {
        let chosen_lp = select(0.0, uni_lp, act_valid);
        W_acc(oout_or_odout + b, sc * (-adv * chosen_lp - ent_coef * ent), acc);
      } else {
        let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
        let w = dout * sc;
        let d_ent = ent_coef * uni_p * (uni_lp + ent);
        for (var a: u32 = 0u; a < A; a += 1u) {
          let ind = select(0.0, 1.0, act_valid && act_u == a);
          W_acc(odlogits + base + a, w * (adv * (uni_p - ind) + d_ent), acc);
        }
      }
      continue;
    }

    let inv_s = 1.0 / s;
    let log_s = log(s);

    var ent: f32 = 0.0;
    for (var a: u32 = 0u; a < A; a += 1u) {
      let d = S(ologits + base + a) - mx;
      let p_a = exp(d) * inv_s;
      let log_p_a = d - log_s;
      if (p_a > 0.0 && dl_isfinite(log_p_a)) {
        ent -= p_a * log_p_a;
      }
    }

    if (mode == 0u) {
      var log_p_act: f32 = 0.0;
      if (act_valid) {
        log_p_act = (S(ologits + base + act_u) - mx) - log_s;
      }
      let loss_b = -adv * log_p_act - ent_coef * ent;
      W_acc(oout_or_odout + b, sc * loss_b, acc);
    } else {
      let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
      let w = dout * sc;
      for (var a: u32 = 0u; a < A; a += 1u) {
        let d = S(ologits + base + a) - mx;
        let p_a = exp(d) * inv_s;
        let log_p_a = d - log_s;
        let ind = select(0.0, 1.0, act_valid && act_u == a);
        let d_ent = select(0.0, ent_coef * p_a * (log_p_a + ent), p_a > 0.0 && dl_isfinite(log_p_a));
        let g = w * (adv * (p_a - ind) + d_ent);
        W_acc(odlogits + base + a, g, acc);
      }
    }
  }
}
