// @include "dl_common.wgsl"

// DL shader 15: Diagonal Gaussian KL divergence KL(N(mu, exp(lv)) || N(mu0, exp(lv0))).
// pc.v0 = (mode_acc, omu, olv, omu0),
// pc.v1 = (olv0, oout_or_odout, odmu, odlv),
// pc.v2 = (n, scale_bits, 0, 0).
// mode = mode_acc & 3u (0=fwd, 1=bwd wrt mu/lv, 2=bwd wrt mu0/lv0), acc = (mode_acc & 256u) != 0u.

fn kl_expm1(d: f32) -> f32 {
  if (abs(d) < 0.25) {
    return d * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 +
           d * (1.0 / 120.0 + d * (1.0 / 720.0 + d * (1.0 / 5040.0 +
           d * (1.0 / 40320.0))))))));
  }
  if (d <= -20.0) {
    return -1.0;
  }
  return exp(d) - 1.0;
}

fn kl_expm1_minus_x(d: f32) -> f32 {
  if (abs(d) < 0.25) {
    return d * d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 +
           d * (1.0 / 120.0 + d * (1.0 / 720.0 + d * (1.0 / 5040.0 +
           d * (1.0 / 40320.0)))))));
  }
  return exp(d) - 1.0 - d;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let omu = pc.v0.y;
  let olv = pc.v0.z;
  let omu0 = pc.v0.w;
  let olv0 = pc.v1.x;
  let oout_or_odout = pc.v1.y;
  let odmu = pc.v1.z;
  let odlv = pc.v1.w;
  let sc = F(pc.v2.y);

  let mode = mode_acc & 3u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      let mu = S(omu + i);
      let lv = S(olv + i);
      let mu0 = select(S(omu0 + i), 0.0, omu0 == 0xFFFFFFFFu);
      let lv0 = select(S(olv0 + i), 0.0, olv0 == 0xFFFFFFFFu);
      let dmu = mu - mu0;
      let d = lv - lv0;
      let inv_v0 = exp(-lv0);
      let dmu_sq_term = select(dmu * dmu * inv_v0, 0.0, dmu == 0.0 && dl_isfinite(lv0));
      let kl = 0.5 * (kl_expm1_minus_x(d) + dmu_sq_term);
      W_acc(oout_or_odout + i, sc * kl, acc);
    }
    return;
  }

  if (mode == 1u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      let mu = S(omu + i);
      let lv = S(olv + i);
      let mu0 = select(S(omu0 + i), 0.0, omu0 == 0xFFFFFFFFu);
      let lv0 = select(S(olv0 + i), 0.0, olv0 == 0xFFFFFFFFu);
      let dout = select(S(oout_or_odout + i), 1.0, oout_or_odout == 0xFFFFFFFFu);
      let w = dout * sc;
      if (odmu != 0xFFFFFFFFu) {
        let dmu = mu - mu0;
        let inv_v0 = exp(-lv0);
        let grad_mu = select(w * dmu * inv_v0, 0.0,
                             dmu == 0.0 && dl_isfinite(lv0) && dl_isfinite(w));
        W_acc(odmu + i, grad_mu, acc);
      }
      if (odlv != 0xFFFFFFFFu) {
        let d = lv - lv0;
        W_acc(odlv + i, 0.5 * w * kl_expm1(d), acc);
      }
    }
    return;
  }

  if (mode == 2u) {
    // Prior gradients: dKL/dmu0 = -(mu - mu0) * exp(-lv0),
    // dKL/dlv0 = -0.5 * (expm1(lv - lv0) + (mu - mu0)^2 * exp(-lv0)).
    for (var i: u32 = gid.x; i < total; i += step_g) {
      let mu = S(omu + i);
      let lv = S(olv + i);
      let mu0 = select(S(omu0 + i), 0.0, omu0 == 0xFFFFFFFFu);
      let lv0 = select(S(olv0 + i), 0.0, olv0 == 0xFFFFFFFFu);
      let dout = select(S(oout_or_odout + i), 1.0, oout_or_odout == 0xFFFFFFFFu);
      let w = dout * sc;
      let dmu = mu - mu0;
      let inv_v0 = exp(-lv0);
      if (odmu != 0xFFFFFFFFu) {
        let grad_mu0 = select(-(w * dmu * inv_v0), 0.0,
                              dmu == 0.0 && dl_isfinite(lv0) && dl_isfinite(w));
        W_acc(odmu + i, grad_mu0, acc);
      }
      if (odlv != 0xFFFFFFFFu) {
        let d = lv - lv0;
        let dmu_sq_term = select(dmu * dmu * inv_v0, 0.0, dmu == 0.0 && dl_isfinite(lv0));
        W_acc(odlv + i, -0.5 * w * (kl_expm1(d) + dmu_sq_term), acc);
      }
    }
  }
}
