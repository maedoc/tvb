// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 8 (SweepShaderId::MonPoint):
// Point monitors (Raw, SubSample [with optional anti_alias EMA], AfferentCoupling,
// and Window monitors in Point mode).
//   pc.idx0 = monitor index `mi`
//   pc.idx1 = emit_idx
//   pc.u0   = 0: anti-alias EMA update only, 1: emit (and EMA update if enabled)
//   pc.u1   = 1 on first monitor tick (s_1 = x_1), 0 on subsequent ticks

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let do_emit: bool = (pc.u0 != 0u);
  let is_first: bool = (pc.u1 != 0u);
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_voi: u32 = mn_desc(mi, 6u);
  let n_space: u32 = mn_desc(mi, 7u);
  let n_out_m: u32 = mn_desc(mi, 9u);
  let aa_on: bool = (mn_desc(mi, 31u) != 0u);
  let mf_off: u32 = mn_desc(mi, 42u);
  let n_elem: u32 = n_voi * n_space * n_out_m;
  let total: u32 = n_elem * B_batch;
  let step_g: u32 = nwg.x * 64u;

  if (aa_on) {
    let alpha: fp64 = st_fp64(ubo.tables_off.w + mi * K_MON_DESC_WORDS + 32u);
    let one_m_alpha: fp64 = fp64_sub(FP64_ONE, alpha);
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let m_out: u32 = e % n_out_m;
      let rem: u32 = e / n_out_m;
      let sp: u32 = rem % n_space;
      let v: u32 = rem / n_space;
      let x_val: fp64 = fp64_from_float(mon_eval_sample_elem(mi, v, sp, m_out, row, B_stride));
      let soff: u32 = mf_off + (e * B_stride + row) * 2u;
      var s_val: fp64;
      if (is_first) {
        s_val = x_val;
      } else {
        s_val = fp64_add(fp64_mul(one_m_alpha, mf_fp64(soff)), fp64_mul(alpha, x_val));
      }
      mf_store_fp64(soff, s_val);
      if (do_emit) {
        mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, fp64_to_float(s_val));
      }
    }
    return;
  }

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let e: u32 = tid / B_batch;
    let m_out: u32 = e % n_out_m;
    let rem: u32 = e / n_out_m;
    let sp: u32 = rem % n_space;
    let v: u32 = rem / n_space;
    let val: f32 = mon_eval_sample_elem(mi, v, sp, m_out, row, B_stride);
    mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, val);
  }
}
