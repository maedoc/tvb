// @include "dl_common.wgsl"

// DL shader 7: Bulk transfers + embedding gather / deterministic scatter-add.
// pc.v0 = (mode, src_a, src_idx_or_dst, out_off),
// pc.v1 = (n_elems, table_V, dim_D, acc).
// mode 0: static_words[src_a + i] -> sim_words[out_off + i] (total = n_elems)
// mode 1: sim_words[src_a + i] -> out_words[out_off + i] (total = n_elems)
// mode 2: sim_words[src_a + i] -> sim_words[out_off + i] (+= if acc != 0, total = n_elems)
// mode 3: embedding gather table[V, D] at src_a, idx[n_elems] at src_idx_or_dst -> out_off
// mode 4: deterministic embedding scatter-add bwd (total = V * D)

var<workgroup> wg_tok: array<u32, 64>;
var<workgroup> wg_m0: atomic<u32>;
var<workgroup> wg_m1: atomic<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode = pc.v0.x;
  let src_a = pc.v0.y;
  let src_b = pc.v0.z;
  let out_off = pc.v0.w;
  let n_elems = pc.v1.x;
  let dim_D = pc.v1.z;
  let acc = pc.v1.w != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      sim_words[out_off + i] = static_words[src_a + i];
    }
    return;
  }
  if (mode == 1u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      out_words[out_off + i] = sim_words[src_a + i];
    }
    return;
  }
  if (mode == 2u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      if (acc) {
        W(out_off + i, S(out_off + i) + S(src_a + i));
      } else {
        sim_words[out_off + i] = sim_words[src_a + i];
      }
    }
    return;
  }
  if (dim_D == 0u || total == 0u) {
    return;
  }
  if (mode == 3u) {
    let table_V = pc.v1.y;
    let tv_f = f32(table_V);
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let k = tid / dim_D;
      let d = tid - k * dim_D;
      let idx_raw = S(src_b + k);
      var v: f32 = 0.0;
      if (dl_isfinite(idx_raw)) {
        let idx_r = round(idx_raw);
        if (idx_r >= 0.0 && idx_r < tv_f) {
          let idx_u = u32(idx_r);
          if (idx_u < table_V) {
            v = S(src_a + idx_u * dim_D + d);
          }
        }
      }
      W_acc(out_off + tid, v, acc);
    }
    return;
  }

  // mode == 4u: deterministic cooperative tiled embedding scatter-add bwd (total = V * D).
  // All 64 threads load each 64-index tile once, set a 64-bit match mask for rows in
  // [v_lo, v_hi], skip empty tiles immediately, and sum hits in exact ascending k order.
  let table_V = pc.v1.y;
  let tv_f = f32(table_V);
  for (var tid_base: u32 = wgid.x * 64u; tid_base < total; tid_base += step_g) {
    let tid = tid_base + lid;
    let is_active = tid < total;
    let v_lo = tid_base / dim_D;
    let v_hi = min(tid_base + 63u, total - 1u) / dim_D;
    let same_v = (v_lo == v_hi);
    var v: u32 = v_lo;
    var d: u32 = 0u;
    if (is_active) {
      v = tid / dim_D;
      d = tid - v * dim_D;
    }
    var sum_g: f32 = 0.0;
    for (var k_base: u32 = 0u; k_base < n_elems; k_base += 64u) {
      if (lid == 0u) {
        atomicStore(&wg_m0, 0u);
        atomicStore(&wg_m1, 0u);
      }
      workgroupBarrier();
      let k = k_base + lid;
      if (k < n_elems) {
        let idx_raw = S(src_b + k);
        if (dl_isfinite(idx_raw)) {
          let idx_r = round(idx_raw);
          if (idx_r >= 0.0 && idx_r < tv_f) {
            let tok = u32(idx_r);
            if (tok >= v_lo && tok <= v_hi) {
              if (!same_v) {
                wg_tok[lid] = tok;
              }
              if (lid < 32u) {
                atomicOr(&wg_m0, 1u << lid);
              } else {
                atomicOr(&wg_m1, 1u << (lid - 32u));
              }
            }
          }
        }
      }
      workgroupBarrier();
      var m0 = atomicLoad(&wg_m0);
      var m1 = atomicLoad(&wg_m1);
      if (is_active && (m0 != 0u || m1 != 0u)) {
        while (m0 != 0u) {
          let j = countTrailingZeros(m0);
          m0 = m0 & (m0 - 1u);
          if (same_v || wg_tok[j] == v) {
            sum_g += S(src_a + (k_base + j) * dim_D + d);
          }
        }
        while (m1 != 0u) {
          let j = countTrailingZeros(m1);
          m1 = m1 & (m1 - 1u);
          if (same_v || wg_tok[32u + j] == v) {
            sum_g += S(src_a + (k_base + 32u + j) * dim_D + d);
          }
        }
      }
      workgroupBarrier();
    }
    if (is_active) {
      W_acc(out_off + tid, sum_g, acc);
    }
  }
}
