// @include "dl_common.wgsl"

// DL shader 17: Expected RT from hazard logits via exact telescoping sum + reverse scan.
// E[RT] = t0 + dt_rt * sum_{m=1..T} S_m, where S_m = prod_{k=0..m-1} (1 - sigmoid(z_k)).
// pc.v0 = (mode_acc, oz, oout_or_odout, odz),
// pc.v1 = (B, T, t0_bits, dt_rt_bits).

const RT_BLK: u32 = 64u;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let oz = pc.v0.y;
  let oout_or_odout = pc.v0.z;
  let odz = pc.v0.w;
  let T = pc.v1.y;
  let t0 = F(pc.v1.z);
  let dt_rt = F(pc.v1.w);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var b: u32 = gid.x; b < total; b += step_g) {
      var surv: f32 = 1.0;
      var sum_s: f32 = 0.0;
      for (var t: u32 = 0u; t < T; t += 1u) {
        let q = sig_f(-S(oz + b * T + t));
        surv = surv * q;
        sum_s += surv;
      }
      W_acc(oout_or_odout + b, t0 + dt_rt * sum_s, acc);
    }
    return;
  }

  if (T == 0u) {
    return;
  }

  for (var b: u32 = gid.x; b < total; b += step_g) {
    let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
    let n_blk = (T + RT_BLK - 1u) / RT_BLK;
    var tail: f32 = 0.0;

    if (n_blk <= 64u) {
      var ckpt: array<f32, 64>;
      var s_buf: array<f32, 64>;
      var surv: f32 = 1.0;
      for (var blk: u32 = 0u; blk < n_blk; blk += 1u) {
        ckpt[blk] = surv;
        let end_t = min((blk + 1u) * RT_BLK, T);
        for (var t: u32 = blk * RT_BLK; t < end_t; t += 1u) {
          surv = surv * sig_f(-S(oz + b * T + t));
        }
      }

      var bi: u32 = n_blk;
      while (bi > 0u) {
        bi -= 1u;
        let start_t = bi * RT_BLK;
        let len = min(start_t + RT_BLK, T) - start_t;
        var blk_surv: f32 = ckpt[bi];
        for (var j: u32 = 0u; j < len; j += 1u) {
          blk_surv = blk_surv * sig_f(-S(oz + b * T + start_t + j));
          s_buf[j] = blk_surv;
        }
        var jj: u32 = len;
        while (jj > 0u) {
          jj -= 1u;
          let t = start_t + jj;
          tail += s_buf[jj];
          let h = sig_f(S(oz + b * T + t));
          W_acc(odz + b * T + t, -dout * dt_rt * h * tail, acc);
        }
      }
    } else {
      // Two-level hierarchical checkpointing: O(T) (3 scans) for all T <= 262,144
      // and bounded <= 64x64 block checkpoints beyond that.
      var ckpt: array<f32, 64>;
      var sub_ckpt: array<f32, 64>;
      var s_buf: array<f32, 64>;
      let l1_span_blk = max(64u, (n_blk + 63u) / 64u);
      let n_l1 = (n_blk + l1_span_blk - 1u) / l1_span_blk;
      var surv: f32 = 1.0;
      for (var l1: u32 = 0u; l1 < n_l1; l1 += 1u) {
        ckpt[l1] = surv;
        let end_t = min((l1 + 1u) * l1_span_blk * RT_BLK, T);
        for (var t: u32 = l1 * l1_span_blk * RT_BLK; t < end_t; t += 1u) {
          surv = surv * sig_f(-S(oz + b * T + t));
        }
      }

      var l1i: u32 = n_l1;
      while (l1i > 0u) {
        l1i -= 1u;
        let blk0 = l1i * l1_span_blk;
        let blk1 = min(blk0 + l1_span_blk, n_blk);
        let l1_nblk = blk1 - blk0;
        let l2_span_blk = (l1_nblk + 63u) / 64u;
        let n_l2 = (l1_nblk + l2_span_blk - 1u) / l2_span_blk;
        var s2: f32 = ckpt[l1i];
        for (var l2: u32 = 0u; l2 < n_l2; l2 += 1u) {
          sub_ckpt[l2] = s2;
          let b_start = blk0 + l2 * l2_span_blk;
          let b_end = min(b_start + l2_span_blk, blk1);
          let end_t = min(b_end * RT_BLK, T);
          for (var t: u32 = b_start * RT_BLK; t < end_t; t += 1u) {
            s2 = s2 * sig_f(-S(oz + b * T + t));
          }
        }

        var l2i: u32 = n_l2;
        while (l2i > 0u) {
          l2i -= 1u;
          let b_start = blk0 + l2i * l2_span_blk;
          let b_end = min(b_start + l2_span_blk, blk1);
          var bi: u32 = b_end;
          while (bi > b_start) {
            bi -= 1u;
            let start_t = bi * RT_BLK;
            let len = min(start_t + RT_BLK, T) - start_t;
            var blk_surv: f32 = sub_ckpt[l2i];
            if (bi > b_start) {
              for (var t: u32 = b_start * RT_BLK; t < start_t; t += 1u) {
                blk_surv = blk_surv * sig_f(-S(oz + b * T + t));
              }
            }
            for (var j: u32 = 0u; j < len; j += 1u) {
              blk_surv = blk_surv * sig_f(-S(oz + b * T + start_t + j));
              s_buf[j] = blk_surv;
            }
            var jj: u32 = len;
            while (jj > 0u) {
              jj -= 1u;
              let t = start_t + jj;
              tail += s_buf[jj];
              let h = sig_f(S(oz + b * T + t));
              W_acc(odz + b * T + t, -dout * dt_rt * h * tail, acc);
            }
          }
        }
      }
    }
  }
}
