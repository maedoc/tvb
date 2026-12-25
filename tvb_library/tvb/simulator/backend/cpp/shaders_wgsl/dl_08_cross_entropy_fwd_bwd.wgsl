// @include "dl_common.wgsl"

// DL shader 8: Softmax cross-entropy forward & scaled dlogits (one thread per row).
// pc.v0 = (ol, olab, odl, oloss), pc.v1 = (rows, cols, sc_bits, 0).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ol = pc.v0.x;
  let olab = pc.v0.y;
  let odl = pc.v0.z;
  let oloss = pc.v0.w;
  let cols = pc.v1.y;
  let sc = F(pc.v1.z);
  let total = pc.v3.x;
  if (cols == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    let lab_f = S(olab + r);
    var lab_u: u32 = 0u;
    var lab_valid = false;
    let cols_f = f32(cols);
    if (dl_isfinite(lab_f) && lab_f >= -0.5 && lab_f < cols_f + 0.5) {
      let lr = round(lab_f);
      if (lr >= 0.0 && lr < cols_f) {
        let lu = u32(lr);
        if (lu < cols) {
          lab_u = lu;
          lab_valid = true;
        }
      }
    }
    if (!lab_valid) {
      W(oloss + r, 0.0);
      for (var c: u32 = 0u; c < cols; c += 1u) {
        W(odl + b + c, 0.0);
      }
      continue;
    }
    var mx: f32 = S(ol + b);
    var has_nan = dl_isnan(mx);
    if (!has_nan) {
      for (var c: u32 = 1u; c < cols; c += 1u) {
        let v = S(ol + b + c);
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
      W(oloss + r, mx);
      for (var c: u32 = 0u; c < cols; c += 1u) {
        W(odl + b + c, mx);
      }
      continue;
    }
    if (dl_is_neginf(mx)) {
      let uni = 1.0 / cols_f;
      W(oloss + r, log(cols_f));
      for (var c: u32 = 0u; c < cols; c += 1u) {
        W(odl + b + c, (uni - select(0.0, 1.0, c == lab_u)) * sc);
      }
      continue;
    }
    if (dl_is_posinf(mx)) {
      var n_inf: u32 = 0u;
      for (var c: u32 = 0u; c < cols; c += 1u) {
        if (dl_is_posinf(S(ol + b + c))) {
          n_inf += 1u;
        }
      }
      let denom = f32(max(1u, n_inf));
      let w = 1.0 / denom;
      let lab_is_pinf = dl_is_posinf(S(ol + b + lab_u));
      W(oloss + r, select(F(0x7F800000u), log(denom), lab_is_pinf));
      for (var c: u32 = 0u; c < cols; c += 1u) {
        let p = select(0.0, w, dl_is_posinf(S(ol + b + c)));
        W(odl + b + c, (p - select(0.0, 1.0, c == lab_u)) * sc);
      }
      continue;
    }
    var s: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) {
      s += exp(S(ol + b + c) - mx);
    }
    if (!(s > 0.0) || !dl_isfinite(s)) {
      let uni = 1.0 / cols_f;
      W(oloss + r, log(cols_f));
      for (var c: u32 = 0u; c < cols; c += 1u) {
        W(odl + b + c, (uni - select(0.0, 1.0, c == lab_u)) * sc);
      }
      continue;
    }
    let inv_s = 1.0 / s;
    W(oloss + r, log(s) - (S(ol + b + lab_u) - mx));
    for (var c: u32 = 0u; c < cols; c += 1u) {
      var d = exp(S(ol + b + c) - mx) * inv_s;
      if (c == lab_u) {
        d = d - 1.0;
      }
      W(odl + b + c, d * sc);
    }
  }
}
