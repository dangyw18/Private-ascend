"""单大核全手排流水 Dual-Cube 融合版 TileLang Mega mHC (v5.1 — 批量 L1 预取 + 向量清零 + Epilogue 双缓冲)。

基于 msprof op (`PipeUtilization.csv`) 对 v5.0 的精准诊断，v5.1 引入 4 项关键优化：
  1. 消除 101 us AIV 标量清零开销 (`aiv_scalar_time: 141.4 us -> ~25 us`):
     - Prologue `a_post_ub` 清零由标量循环改为 `T.SimdVF` 向量清零 (`S.vdup(0.0, T.float32)` × 17 向量)。
  2. 11× 减少 AIC MTE2 事务数 (`3810 -> 336`, `aic_mte2_active_bw: 41.9 -> ~70 GB/s`):
     - 参照 AscendC `mega_mhc.hpp`, 将每个 `st` 的 32 tokens 合并为 2 次大块连续 `GM -> L1`:
       `b_res_l1 (2, 128, 256)` BF16 (64 KB/stage) + `b_x_l1 (2, 32, 256)` BF16 (16 KB/stage)，
       并采用 2-stage 跨 `st` 异步预取（`st+1` 的 GM->L1 与 `st` 的 Cube 1 + AIV + Cube 2 100% 重叠）！
  3. 硬件随路量化 `FIX_L0C_TO_UB (F322BF16)` + 紧凑 `M=16, K=32` Post-MAD (`aic_cube_time = 69.5 us`):
     - `b_post_l0[p, 0:16, :]` 切片自 `b_res_l1[sp]`，`b_post_l0[p, 16:32, :]` 切片自 `b_x_l1[sp, s_id*16:(s_id+1)*16, :]`
       （16 行精确分形对齐，`post` 权重写入 `16 + pm*4 + t` 列，彻底消除 `x` 冗余读取与 tail NaN）。
  4. Epilogue 2-stage Ping-Pong 双缓冲:
     - `norm_in_row_ub (2, hidden)` (复用 `new_res_ub` 32 KB) + `y_bf16_ub (2, hidden)` + `y_fp8_ub (2, hidden)`，
       实现 Epilogue `MTE2 || SimdVF || MTE3` 三管重叠！
"""

from functools import lru_cache

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from kernel import (
    get_cast_output_config,
    get_sf_and_inv_simd,
    load_f32_pair,
    make_rstd_impl,
    store_pair,
)

_VEC = 64


@lru_cache(maxsize=64)
def get_mega_mhc_v5_kernel_asc(
    hidden: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_repeat: int,
    with_bf16: bool,
    with_fp8: bool,
    num_aic_cores: int,
    num_l0c_stages: int = 4,
):
    mhc = 4
    mhc_mult3 = 24
    block_n = 32
    block_m = 32
    half_m = 16
    pm_toks = 4                 # 每个 Post-MAD 处理 4 tokens (16 rows = 4 * 4)
    vf_toks = 8                 # 每个 VF block 处理 2 个 Post-MAD = 8 tokens (32 rows)
    m_post = 16                 # 4 tokens * 4 streams
    k_post = 32                 # 0..15: residual (16 rows), 16..31: aiv 的全部 16 tokens x!
    block_h = 256
    mad_k = 64
    num_mads = block_h // mad_k # 4
    nz_rows = half_m + 1        # 17
    a_nz_rows = m_post + 1      # 17
    sf_size = hidden // 32
    sf_size_pad = ((sf_size + _VEC - 1) // _VEC) * _VEC
    num_h_blocks = hidden // block_h
    rms_group_size = mhc * hidden

    assert hidden % 256 == 0, f'hidden 须为 256 的倍数，当前为 {hidden}'

    num_tokens = T.dynamic('num_tokens')
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # -------------------------------------------------------------------------
    # @T.macro 0: 2-split BF16 系数转换 + 向量清零 a_post_ub
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_split_coeff_16_macro(
        comb_ub, post_ub, comb_hi, comb_lo, post_hi, post_lo
    ):
        comb_flat = T.view(comb_ub, shape=(256,), dtype=T.float32)
        comb_hi_f = T.view(comb_hi, shape=(256,), dtype=T.bfloat16)
        comb_lo_f = T.view(comb_lo, shape=(256,), dtype=T.bfloat16)
        for idx in T.serial(4):
            v = S.vld(comb_flat[idx * 64])
            v_hi = S.vcvt(v, T.bfloat16)
            v_hi_f32 = S.vcvt(v_hi, T.float32, part=0)
            v_lo = S.vcvt(S.vsub(v, v_hi_f32), T.bfloat16)
            S.vsts(comb_hi_f[idx * 64], v_hi, dist='PK_B32')
            S.vsts(comb_lo_f[idx * 64], v_lo, dist='PK_B32')

        post_flat = T.view(post_ub, shape=(64,), dtype=T.float32)
        post_hi_f = T.view(post_hi, shape=(64,), dtype=T.bfloat16)
        post_lo_f = T.view(post_lo, shape=(64,), dtype=T.bfloat16)
        vp = S.vld(post_flat[0])
        vp_hi = S.vcvt(vp, T.bfloat16)
        vp_hi_f32 = S.vcvt(vp_hi, T.float32, part=0)
        vp_lo = S.vcvt(S.vsub(vp, vp_hi_f32), T.bfloat16)
        S.vsts(post_hi_f[0], vp_hi, dist='PK_B32')
        S.vsts(post_lo_f[0], vp_lo, dist='PK_B32')

    @T.macro
    def mhc_zero_a_post_macro(a_post_f32_view):
        # 2 * 18 * 32 bf16 = 1152 bf16 = 576 fp32 = 9 * 64!
        vz = S.vdup(T.float32(0.0), T.float32)
        for idx in T.unroll(9, explicit=True):
            S.vsts(a_post_f32_view[idx * 64], vz)

    # -------------------------------------------------------------------------
    # @T.macro 1: 极速 128-BF16 vintlv 解包 + hc_pre + sqr_sum + NZ pack (<= 14 VRs)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_pre_and_pack_vf_macro(
        new_res_ub,
        rbuf_idx,
        x_nz_ub,
        xbuf_idx,
        norm_tile_ub,
        prev_mix_ub,
        hc_sq_ub,
        stage_idx,
        vf_idx,
        h_blk_idx,
        actual_vf_m,
    ):
        mask32 = S.pset(32)
        zero_f32 = S.vdup(T.float32(0.0), T.float32, mask32)
        zero_bf16 = S.vdup(T.bfloat16(0.0), T.bfloat16)
        one_f32 = S.vdup(T.float32(1.0), T.float32, mask32)
        nz_stride = T.int32((nz_rows << 16) | (8 * nz_rows))
        row_indices = S.vci(T.float32(0), 'float32')
        current_row = S.alloc_local((1,), T.float32)
        current_row[0] = S.vdup(T.float32(vf_idx * vf_toks), T.float32, mask32)
        sqr_sums = S.alloc_local((1,), T.float32)
        sqr_sums[0] = zero_f32

        for r_vf in T.serial(vf_toks):
            row_nz = vf_idx * vf_toks + r_vf
            if r_vf < actual_vf_m:
                prev_v = S.alloc_local((4,), T.float32)
                for m in T.unroll(4, explicit=True):
                    prev_v[m] = S.vld(prev_mix_ub[stage_idx, row_nz, m], dist='BRC_B32')

                row_sq = S.alloc_local((2,), T.float32)
                row_sq[0] = zero_f32
                row_sq[1] = zero_f32
                pre_lo = S.alloc_local((1,), T.float32)
                pre_hi = S.alloc_local((1,), T.float32)

                nz_ptr0 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[xbuf_idx, 0, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr1 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[xbuf_idx, 1, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr2 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[xbuf_idx, 2, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr3 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[xbuf_idx, 3, row_nz, 0], 'w', 1, block_h), 'float32')

                for c2 in T.unroll(block_h // 128, explicit=True):
                    col = c2 * 128
                    pk0 = S.vld(new_res_ub[rbuf_idx, vf_idx, r_vf * 4 + 0, col])
                    lo0_b, hi0_b = S.vintlv(zero_bf16, pk0)
                    lo0, hi0 = T.reinterpret(lo0_b, 'float32x64'), T.reinterpret(hi0_b, 'float32x64')
                    nz_ptr0 = S.vsstb(lo0, nz_ptr0, nz_stride, mask32, update=True)
                    nz_ptr0 = S.vsstb(hi0, nz_ptr0, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo0, lo0)
                    S.vmula(row_sq[1], hi0, hi0)
                    pre_lo[0] = S.vmul(lo0, prev_v[0])
                    pre_hi[0] = S.vmul(hi0, prev_v[0])

                    pk1 = S.vld(new_res_ub[rbuf_idx, vf_idx, r_vf * 4 + 1, col])
                    lo1_b, hi1_b = S.vintlv(zero_bf16, pk1)
                    lo1, hi1 = T.reinterpret(lo1_b, 'float32x64'), T.reinterpret(hi1_b, 'float32x64')
                    nz_ptr1 = S.vsstb(lo1, nz_ptr1, nz_stride, mask32, update=True)
                    nz_ptr1 = S.vsstb(hi1, nz_ptr1, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo1, lo1)
                    S.vmula(row_sq[1], hi1, hi1)
                    S.vmula(pre_lo[0], lo1, prev_v[1])
                    S.vmula(pre_hi[0], hi1, prev_v[1])

                    pk2 = S.vld(new_res_ub[rbuf_idx, vf_idx, r_vf * 4 + 2, col])
                    lo2_b, hi2_b = S.vintlv(zero_bf16, pk2)
                    lo2, hi2 = T.reinterpret(lo2_b, 'float32x64'), T.reinterpret(hi2_b, 'float32x64')
                    nz_ptr2 = S.vsstb(lo2, nz_ptr2, nz_stride, mask32, update=True)
                    nz_ptr2 = S.vsstb(hi2, nz_ptr2, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo2, lo2)
                    S.vmula(row_sq[1], hi2, hi2)
                    S.vmula(pre_lo[0], lo2, prev_v[2])
                    S.vmula(pre_hi[0], hi2, prev_v[2])

                    pk3 = S.vld(new_res_ub[rbuf_idx, vf_idx, r_vf * 4 + 3, col])
                    lo3_b, hi3_b = S.vintlv(zero_bf16, pk3)
                    lo3, hi3 = T.reinterpret(lo3_b, 'float32x64'), T.reinterpret(hi3_b, 'float32x64')
                    nz_ptr3 = S.vsstb(lo3, nz_ptr3, nz_stride, mask32, update=True)
                    nz_ptr3 = S.vsstb(hi3, nz_ptr3, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo3, lo3)
                    S.vmula(row_sq[1], hi3, hi3)
                    S.vmula(pre_lo[0], lo3, prev_v[3])
                    S.vmula(pre_hi[0], hi3, prev_v[3])

                    S.vsts(norm_tile_ub[vf_idx, r_vf, col], S.vcvt(pre_lo[0], T.bfloat16), dist='PK_B32')
                    S.vsts(norm_tile_ub[vf_idx, r_vf, col + 64], S.vcvt(pre_hi[0], T.bfloat16), dist='PK_B32')

                tile_sq = S.vcadd(S.vadd(row_sq[0], row_sq[1]), mask32)
                row_sum_bcast = S.vdupv(tile_sq, mask32)
                row_mask = S.vcmp(row_indices, current_row[0], mask32, 'eq')
                sqr_sums[0] = S.vsel(row_sum_bcast, sqr_sums[0], row_mask)
            else:
                for m in T.unroll(4, explicit=True):
                    nz_ptr = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[xbuf_idx, m, row_nz, 0], 'w', 1, block_h), 'float32')
                    for _ in T.unroll(block_h // _VEC, explicit=True):
                        nz_ptr = S.vsstb(zero_f32, nz_ptr, nz_stride, mask32, update=True)
            current_row[0] = S.vadd(current_row[0], one_f32, mask32)

        if h_blk_idx != 0 or vf_idx != 0:
            prev_sq = S.vld(hc_sq_ub[stage_idx, 0])
            sqr_sums[0] = S.vadd(sqr_sums[0], prev_sq, mask32)
        S.vsts(hc_sq_ub[stage_idx, 0], sqr_sums[0], mask32)

    # -------------------------------------------------------------------------
    # @T.macro 2: HC RMS 缩放 + prev/post/comb 拆分 (16 tokens)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_rms_and_split_macro(
        out_mul_ub, hc_sq_ub, stage_idx, scale_ub, base_ub, new_prev_ub, new_post_ub, comb_in_ub, actual_aiv_m
    ):
        mask = S.pset(32)
        inv_group = T.float32(1.0 / rms_group_size)
        eps_hc = T.float32(hc_norm_eps)
        s0_v = S.vld(scale_ub[0], dist='BRC_B32')
        s1_v = S.vld(scale_ub[1], dist='BRC_B32')
        s2_v = S.vld(scale_ub[2], dist='BRC_B32')

        sq_vec = S.vld(hc_sq_ub[stage_idx, 0])
        mean_sq = S.vadds(S.vmuls(sq_vec, inv_group, mask), eps_hc, mask)
        ones_r = S.vdup(T.float32(1.0), T.float32, mask)
        inv_rms_vec = S.vdiv(ones_r, S.vsqrt(mean_sq, mask), mask)
        S.vsts(hc_sq_ub[stage_idx, 0], inv_rms_vec, mask, 'NORM_B32')
        S.mem_bar('VST_VLD')

        ones = S.vdup(T.float32(1.0), T.float32, mask)
        zeros = S.vdup(T.float32(0.0), T.float32, mask)
        mask16 = S.pset(32, 'PAT_VL16')
        lane_u = T.reinterpret(S.vci(T.int32(0), T.int32), 'uint32x64')
        idx_p4 = S.vadd(lane_u, S.vdup(T.uint32(4), T.uint32, mask), mask)
        idx_p8 = S.vadd(lane_u, S.vdup(T.uint32(8), T.uint32, mask), mask)
        lane_f = S.vci(T.float32(0), 'float32')
        b_all = S.vld(base_ub[0])
        b_pre = b_all
        b_post = S.vselr(b_all, idx_p4)
        b_comb = S.vselr(b_all, idx_p8)
        prev_pack = S.alloc_local((1,), T.float32)
        post_pack = S.alloc_local((1,), T.float32)
        prev_pack[0] = S.vdup(T.float32(0.0), T.float32, mask)
        post_pack[0] = S.vdup(T.float32(0.0), T.float32, mask)
        cur_lo = S.alloc_local((1,), T.float32)
        cur_lo[0] = S.vdup(T.float32(0.0), T.float32, mask)
        four_f = S.vdup(T.float32(4.0), T.float32, mask)
        sh_idx = S.vand(lane_u, S.vdup(T.uint32(3), T.uint32, mask), mask)
        for row in T.serial(half_m):
            if row < actual_aiv_m:
                ir_v = S.vld(hc_sq_ub[stage_idx, row], dist='BRC_B32')
                raw_all = S.vld(out_mul_ub[row, 0])

                v_pre = S.vadd(S.vmul(S.vmul(raw_all, ir_v, mask), s0_v, mask), b_pre, mask)
                sig_pre = S.vadds(S.vdiv(ones, S.vadd(ones, S.vexp(S.vsub(zeros, v_pre, mask), mask), mask), mask), T.float32(hc_pre_eps), mask)

                raw_post = S.vselr(raw_all, idx_p4)
                v_post = S.vadd(S.vmul(S.vmul(raw_post, ir_v, mask), s1_v, mask), b_post, mask)
                sig_post = S.vmuls(S.vdiv(ones, S.vadd(ones, S.vexp(S.vsub(zeros, v_post, mask), mask), mask), mask), T.float32(hc_post_scale), mask)

                hi_bound = S.vadd(cur_lo[0], four_f, mask)
                rmask = S.vand(S.vcmp(lane_f, cur_lo[0], mask, 'ge'), S.vcmp(lane_f, hi_bound, mask, 'lt'), mask)
                prev_pack[0] = S.vsel(S.vselr(sig_pre, sh_idx), prev_pack[0], rmask)
                post_pack[0] = S.vsel(S.vselr(sig_post, sh_idx), post_pack[0], rmask)

                raw_comb = S.vselr(raw_all, idx_p8)
                v_comb = S.vadd(S.vmul(S.vmul(raw_comb, ir_v, mask), s2_v, mask), b_comb, mask)
                S.vsts(comb_in_ub[row, 0], v_comb, mask16)
            cur_lo[0] = S.vadd(cur_lo[0], four_f, mask)
        S.vsts(new_prev_ub[0, 0], prev_pack[0], mask)
        S.vsts(new_post_ub[0, 0], post_pack[0], mask)

    def _sh_row_max(x, idx1, idx2, mask2):
        m1 = S.vmax(x, S.vselr(x, idx1), mask2)
        return S.vmax(m1, S.vselr(m1, idx2), mask2)

    def _sh_row_sum(x, idx1, idx2, mask2):
        s1 = S.vadd(x, S.vselr(x, idx1), mask2)
        return S.vadd(s1, S.vselr(s1, idx2), mask2)

    # -------------------------------------------------------------------------
    # @T.macro 3: 20 轮 Sinkhorn (4 个 VR 并行处理全部 16 个 token!)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_sinkhorn_16_macro(comb_in_ub, comb_out_ub):
        mask2 = S.pset(32)
        lane = T.reinterpret(S.vci(T.int32(0), T.int32), 'uint32x64')
        v1_u = S.vdup(T.uint32(1), T.uint32, mask2)
        v2_u = S.vdup(T.uint32(2), T.uint32, mask2)
        v3_u = S.vdup(T.uint32(3), T.uint32, mask2)
        v2_i = S.vdup(T.int32(2), T.int32, mask2)
        v4_i = S.vdup(T.int32(4), T.int32, mask2)
        idx1 = S.vxor(lane, v1_u, mask2)
        idx2 = S.vxor(lane, v2_u, mask2)
        t_idx = S.vadd(
            S.vadd(
                S.vmuls(S.vshr(lane, v4_i, mask2), T.uint32(16), mask2),
                S.vmuls(S.vand(lane, v3_u, mask2), T.uint32(4), mask2),
                mask2,
            ),
            S.vand(S.vshr(lane, v2_i, mask2), v3_u, mask2),
            mask2,
        )

        cur = S.alloc_local((4,), T.float32)
        for k in T.unroll(4, explicit=True):
            m = S.vld(comb_in_ub[k * 4, 0])
            m = S.vexpdif(m, _sh_row_max(m, idx1, idx2, mask2), mask2)
            cur[k] = S.vdiv(m, _sh_row_sum(m, idx1, idx2, mask2), mask2)

        for _ in T.serial(sinkhorn_repeat - 1):
            for k in T.unroll(4, explicit=True):
                mt = S.vselr(cur[k], t_idx)
                mt = S.vdiv(mt, _sh_row_sum(mt, idx1, idx2, mask2), mask2)
                m = S.vselr(mt, t_idx)
                cur[k] = S.vdiv(m, _sh_row_sum(m, idx1, idx2, mask2), mask2)

        for k in T.unroll(4, explicit=True):
            mt = S.vselr(cur[k], t_idx)
            mt = S.vdiv(mt, _sh_row_sum(mt, idx1, idx2, mask2), mask2)
            cur[k] = S.vselr(mt, t_idx)
            S.vsts(comb_out_ub[k * 4, 0], cur[k], mask2)

    # -------------------------------------------------------------------------
    # @T.macro 4: RMSNorm + FP8 UE8M0 量化 (2-stage ping-pong 槽位 ep_pp)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_norm_quant_row_macro(
        norm_in_rows_ub, weight_ub, y_fp8_rows_ub, sf_scratch_ub, y_sf_rows_ub, rstd_val_ub, ep_pp
    ):
        sums = S.alloc_local((4,), T.float32)
        for k in T.unroll(4, explicit=True):
            sums[k] = S.vdup(T.float32(0.0), T.float32)
        for tile in T.serial(T.uint16(hidden // 256)):
            col = tile * 256
            v0 = S.vld(norm_in_rows_ub[ep_pp, col])
            v1 = S.vld(norm_in_rows_ub[ep_pp, col + 128])
            S.vmula(sums[0], S.vcvt(v0, T.float32, part=0), S.vcvt(v0, T.float32, part=0))
            S.vmula(sums[1], S.vcvt(v0, T.float32, part=1), S.vcvt(v0, T.float32, part=1))
            S.vmula(sums[2], S.vcvt(v1, T.float32, part=0), S.vcvt(v1, T.float32, part=0))
            S.vmula(sums[3], S.vcvt(v1, T.float32, part=1), S.vcvt(v1, T.float32, part=1))
        sums[0] = S.vadd(S.vadd(sums[0], sums[1]), S.vadd(sums[2], sums[3]))
        S.vsts(rstd_val_ub[0], S.vcadd(sums[0]), dist='ONEPT_B32')
        S.mem_bar('VST_VLD')

        rstd_vec = compute_rstd(S.vld(rstd_val_ub[0]))
        inv_rms = S.vselr(rstd_vec, S.vdup(0, T.uint32))

        for pair in T.serial(T.uint16(hidden // 128)):
            col = pair * 128
            w0, w1 = load_f32_pair(weight_ub[col], weight_ub[col + 64])
            if rmsnorm_scale != 1.0:
                w0, w1 = S.vmuls(w0, rmsnorm_scale), S.vmuls(w1, rmsnorm_scale)
            x0, x1 = load_f32_pair(norm_in_rows_ub[ep_pp, col], norm_in_rows_ub[ep_pp, col + 64])
            y0, y1 = S.vmul(S.vmul(x0, inv_rms), w0), S.vmul(S.vmul(x1, inv_rms), w1)
            store_pair(norm_in_rows_ub[ep_pp, col], norm_in_rows_ub[ep_pp, col + 64], y0, y1)

        if with_fp8:
            S.mem_bar('VST_VLD')
            inverse_scales = T.Tensor((sf_size_pad,), T.bfloat16, sf_scratch_ub.data)
            store_mask = S.pset(32, 'PAT_VL8')
            abs_mask = S.vdup(0x7FFF, T.uint16)

            for tile in T.serial(T.uint16(hidden // 256)):
                col = tile * 256
                even, odd = S.vld2(norm_in_rows_ub[ep_pp, col], dist='DINTLV_B16')
                pairs = S.vmax(
                    S.vand(T.reinterpret(even, 'uint16x128'), abs_mask),
                    S.vand(T.reinterpret(odd, 'uint16x128'), abs_mask),
                )
                maxima = S.vcgmax(pairs)
                dense, _ = S.vintlv(S.vdup(0.0, T.bfloat16), T.reinterpret(maxima, 'bfloat16x128'))
                amax = T.reinterpret(dense, 'float32x64')
                S.vsts(sf_scratch_ub[tile * 8], amax, store_mask)
            S.mem_bar('VST_VLD')

            for group_tile in T.serial(T.uint16(sf_size_pad // _VEC)):
                group = group_tile * _VEC
                sf, inv = get_sf_and_inv_simd(S.vld(sf_scratch_ub[group]), out_config)
                S.vsts(inverse_scales[group], S.vcvt(inv, T.bfloat16), dist='PK_B32')
                S.vsts(y_sf_rows_ub[ep_pp, group], T.reinterpret(sf, 'uint8x256'), dist='PK4_B32')
            S.mem_bar('VST_VLD')

            for tile in T.serial(T.uint16(hidden // 256)):
                col = tile * 256
                even, odd = S.vld2(norm_in_rows_ub[ep_pp, col], dist='DINTLV_B16')
                inverse = S.vld(inverse_scales[tile * 8], dist='E2B_B16')
                even, odd = S.vmul(even, inverse), S.vmul(odd, inverse)
                parts = S.alloc_local((4,), T.float8_e4m3fn)
                parts[0] = S.vcvt(S.vcvt(even, T.float32, part=0), T.float8_e4m3fn, part=0)
                parts[2] = S.vcvt(S.vcvt(even, T.float32, part=1), T.float8_e4m3fn, part=2)
                parts[1] = S.vcvt(S.vcvt(odd, T.float32, part=0), T.float8_e4m3fn, part=1)
                parts[3] = S.vcvt(S.vcvt(odd, T.float32, part=1), T.float8_e4m3fn, part=3)
                even_bytes = S.vor(T.reinterpret(parts[0], 'uint8x256'), T.reinterpret(parts[2], 'uint8x256'))
                odd_bytes = S.vor(T.reinterpret(parts[1], 'uint8x256'), T.reinterpret(parts[3], 'uint8x256'))
                S.vsts(y_fp8_rows_ub[2 + ep_pp, col], T.reinterpret(S.vor(even_bytes, odd_bytes), 'float8_e4m3fnx256'), dist='NORM_B8')

    @T.macro
    def _prefetch_b_l1(residual_flat, x, b_res_l1, b_x_l1, sp_v, aic_t_v, h_off_v):
        act_t_v = T.max(T.min(num_tokens - aic_t_v, block_m), 0)
        T.ascend_wait_flag('MTE1_MTE2', 2 + sp_v)
        if act_t_v > 0:
            T.copy(
                residual_flat[aic_t_v * mhc : (aic_t_v + act_t_v) * mhc, h_off_v : h_off_v + block_h],
                b_res_l1[sp_v, 0 : act_t_v * mhc, 0:block_h],
            )
            T.copy(
                x[aic_t_v : aic_t_v + act_t_v, h_off_v : h_off_v + block_h],
                b_x_l1[sp_v, 0:act_t_v, 0:block_h],
            )
            if act_t_v < block_m:
                for pad_r in T.serial(act_t_v, block_m):
                    T.copy(
                        residual_flat[0:mhc, h_off_v : h_off_v + block_h],
                        b_res_l1[sp_v, pad_r * mhc : (pad_r + 1) * mhc, 0:block_h],
                    )
                    T.copy(
                        x[0:1, h_off_v : h_off_v + block_h],
                        b_x_l1[sp_v, pad_r : pad_r + 1, 0:block_h],
                    )
        T.ascend_set_flag('MTE2_MTE1', 2 + sp_v)

    @T.macro
    def _run_post_mad(
        b_res_l1, b_x_l1, a_post_l1,
        b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub,
        sp_v, st_v, vf_v, s_v, pm_v, pm_in_vf_v, p_v, res_off_v, load_bx_v,
    ):
        if pm_in_vf_v == 0:
            T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 4 + vf_v + s_v * 16)

        T.ascend_wait_flag('M_MTE1', p_v)
        T.copy(b_res_l1[sp_v, res_off_v : res_off_v + 16, :], b_res_l0[p_v, :, :])
        if load_bx_v == 1:
            T.copy(b_x_l1[sp_v, s_v * 16 : (s_v + 1) * 16, :], b_x_l0[s_v, :, :])
        T.copy(a_post_l1[st_v, s_v, pm_v, 0, :, 0:16], a_res_l0[p_v, 0, :, :])
        T.copy(a_post_l1[st_v, s_v, pm_v, 1, :, 0:16], a_res_l0[p_v, 1, :, :])
        T.copy(a_post_l1[st_v, s_v, pm_v, 0, :, 16:32], a_x_l0[p_v, 0, :, :])
        T.copy(a_post_l1[st_v, s_v, pm_v, 1, :, 16:32], a_x_l0[p_v, 1, :, :])
        T.ascend_set_flag('MTE1_M', p_v)

        T.ascend_wait_flag('MTE1_M', p_v)
        T.ascend_wait_flag('FIX_M', p_v)
        T.gemm(a_res_l0[p_v, 0, :, :], b_res_l0[p_v, :, :], c_post_l0[p_v, :, :], clear_accum=True)
        T.gemm(a_res_l0[p_v, 1, :, :], b_res_l0[p_v, :, :], c_post_l0[p_v, :, :], clear_accum=False)
        T.gemm(a_x_l0[p_v, 0, :, :], b_x_l0[s_v, :, :], c_post_l0[p_v, :, :], clear_accum=False)
        T.gemm(a_x_l0[p_v, 1, :, :], b_x_l0[s_v, :, :], c_post_l0[p_v, :, :], clear_accum=False)
        T.ascend_set_flag('M_MTE1', p_v)
        T.ascend_set_flag('M_FIX', p_v)

        T.ascend_wait_flag('M_FIX', p_v)
        T.copy(
            c_post_l0[p_v, :, :],
            new_res_ub[sp_v, vf_v, pm_in_vf_v * 16 : (pm_in_vf_v + 1) * 16, :],
            sub_blockid=s_v,
        )
        T.ascend_set_flag('FIX_M', p_v)

        if pm_in_vf_v == 1:
            T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 2 + vf_v + s_v * 16)

    @T.macro
    def _run_cube1_stage(
        b_res_l1, b_x_l1, a_post_l1,
        b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub,
        sp_v, st_v,
    ):
        T.ascend_wait_flag('MTE2_MTE1', 2 + sp_v)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 0, 0, 0, 0, 0, 0, 1)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 0, 0, 1, 1, 1, 16, 0)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 0, 1, 0, 0, 0, 64, 1)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 0, 1, 1, 1, 1, 80, 0)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 1, 0, 2, 0, 0, 32, 0)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 1, 0, 3, 1, 1, 48, 0)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 1, 1, 2, 0, 0, 96, 0)
        _run_post_mad(b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub, sp_v, st_v, 1, 1, 3, 1, 1, 112, 0)
        T.ascend_set_flag('MTE1_MTE2', 2 + sp_v)

    @tilelang.jit(pass_configs={'tl.enable_auto_schedule': False})
    def mega_mhc_v5_kernel(
        x: T.Tensor[(num_tokens, hidden), T.bfloat16],
        residual_flat: T.Tensor[(num_tokens * mhc, hidden), T.bfloat16],
        shifted_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        comb_mix: T.Tensor[(num_tokens, mhc * mhc), T.float32],
        fn: T.Tensor[(mhc_mult3, mhc * hidden), T.float32],
        mix_scales: T.Tensor[(3,), T.float32],
        mix_bases: T.Tensor[(mhc_mult3,), T.float32],
        rmsnorm_weight: T.Tensor[(hidden,), T.bfloat16],
        new_residual_flat: T.Tensor[(num_tokens * mhc, hidden), T.bfloat16],
        new_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_comb_mix: T.Tensor[(num_tokens, mhc * mhc), T.float32],
        y_bf16: T.Tensor[(num_tokens, hidden), T.bfloat16],
        y_fp8: T.Tensor[(num_tokens, hidden), T.float8_e4m3fn],
        y_sf: T.Tensor[(num_tokens, sf_size), T.uint8],
    ):
        with T.Kernel(num_aic_cores) as core_id:
            # --- AIV UB (~235 KB <= 248 KB) ---
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)                           # 14 KB
            sf_scratch_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.float32)
            y_sf_rows_ub = T.alloc_shared((2, sf_size_pad if with_fp8 else 64), T.uint8)

            # 4-slot 双缓冲 BF16 new_res_ub (64 KB): Epilogue 复用前 32 KB 为 norm_in_rows_ub[0..1], 后 32 KB 为 y_fp8_rows_ub[2..3]!
            new_res_ub = T.alloc_shared((2, 2, vf_toks * mhc, block_h), T.bfloat16)     # 64 KB
            norm_in_rows_ub = T.view(new_res_ub, shape=(4, vf_toks * mhc * block_h), dtype=T.bfloat16)
            y_fp8_rows_ub = T.view(new_res_ub, shape=(4, vf_toks * mhc * block_h * 2), dtype=T.float8_e4m3fn)
            norm_tile_ub = T.alloc_shared((2, vf_toks, block_h), T.bfloat16)            # 8 KB
            # 2-stage 双缓冲 x_nz_ub (136 KB), 彻底解耦 AIV V(st+1) 与 MTE3(st) dual_copy!
            x_nz_ub = T.alloc_shared((2, mhc, nz_rows, block_h), T.float32)             # 136 KB
            T.annotate_layout({x_nz_ub: make_ascend_compact_nz_layout(x_nz_ub)})

            # Compact-NZ a_post_ub (pad to 18 rows = 2*18*32 = 1152 bf16 = 9*64 fp32 for vector zeroing!)
            a_post_ub = T.alloc_shared((2, 18, k_post), T.bfloat16)                     # 2.25 KB
            T.annotate_layout({a_post_ub: make_ascend_compact_nz_layout(a_post_ub)})
            a_post_f32_view = T.view(a_post_ub, shape=(18 * k_post,), dtype=T.float32)  # 576 fp32 = 9 * 64!

            comb_hi_ub = T.alloc_shared((half_m, mhc * mhc), T.bfloat16)
            comb_lo_ub = T.alloc_shared((half_m, mhc * mhc), T.bfloat16)
            post_hi_ub = T.alloc_shared((half_m, mhc), T.bfloat16)
            post_lo_ub = T.alloc_shared((half_m, mhc), T.bfloat16)

            out_mul_ub = T.alloc_shared((half_m, block_n), T.float32)
            post_mix_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_mix_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            prev_mix_ub = T.alloc_shared((num_l0c_stages, half_m, mhc), T.float32)

            new_prev_ub = T.alloc_shared((half_m, mhc), T.float32)
            new_post_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_in_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            new_comb_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)

            scale_ub = T.alloc_shared((64,), T.float32)
            base_ub = T.alloc_shared((64,), T.float32)
            hc_sq_ub = T.alloc_shared((num_l0c_stages, 64), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            # --- AIC L1 (416 KB <= 512 KB) / L0A / L0B / L0C ---
            a_post_l1 = T.alloc_l1((num_l0c_stages, 2, 4, 2, m_post, k_post), T.bfloat16) # 64 KB
            b_res_l1 = T.alloc_l1((2, block_m * mhc, block_h), T.bfloat16)                # 128 KB (2-stage x 64 KB!)
            b_x_l1 = T.alloc_l1((2, block_m, block_h), T.bfloat16)                        # 32 KB (2-stage x 16 KB!)
            x_l1 = T.alloc_l1((2, block_m, block_h), T.float32)                           # 64 KB (2-stage!)
            fn_l1 = T.alloc_l1((mhc, block_n, block_h), T.float32)                        # 128 KB (1-stage, amortized 4x)

            a_res_l0 = T.alloc_l0a((2, 2, m_post, 16), T.bfloat16)                        # 2 KB
            a_x_l0 = T.alloc_l0a((2, 2, m_post, 16), T.bfloat16)                          # 2 KB
            b_res_l0 = T.alloc_l0b((2, 16, block_h), T.bfloat16)                          # 16 KB
            b_x_l0 = T.alloc_l0b((2, 16, block_h), T.bfloat16)                            # 16 KB
            x_l0 = T.alloc_l0a((2, block_m, mad_k), T.float32)                            # 16 KB
            fn_l0 = T.alloc_l0b((2, block_n, mad_k), T.float32)                           # 16 KB
            c_post_l0 = T.alloc_l0c((2, m_post, block_h), T.float32)                      # 32 KB
            out_mul_l0 = T.alloc_l0c((num_l0c_stages, block_m, block_n), T.float32)       # 16 KB

            num_token_blocks = T.ceildiv(num_tokens, block_m)
            num_tb_per_chunk = num_aic_cores * num_l0c_stages
            num_chunks = T.ceildiv(num_token_blocks, num_tb_per_chunk)

            # =================================================================
            # AIC (Cube) 全手排批量预取流水线程
            # =================================================================
            with T.Cube():
                T.set_hf32_mode('nearest_even')

                # 初始跨核空闲信号
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 1)   # a_post_l1 free -> aiv0
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 17)  # a_post_l1 free -> aiv1
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 8)   # x_l1[0] free -> aiv0
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 24)  # x_l1[0] free -> aiv1
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 9)   # x_l1[1] free -> aiv0
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 25)  # x_l1[1] free -> aiv1

                # AIC 内部空闲信号: fn_l1 (ev 0), b_res/b_x[0..1] (ev 2, 3), L0A/B/C
                T.ascend_set_flag('MTE1_MTE2', 0)
                T.ascend_set_flag('MTE1_MTE2', 2)
                T.ascend_set_flag('MTE1_MTE2', 3)
                T.ascend_set_flag('M_MTE1', 0)
                T.ascend_set_flag('M_MTE1', 1)
                T.ascend_set_flag('M_MTE1', 2)
                T.ascend_set_flag('M_MTE1', 3)
                T.ascend_set_flag('FIX_M', 0)
                T.ascend_set_flag('FIX_M', 1)

                for chunk_idx in T.serial(num_chunks):
                    tb_base = chunk_idx * num_tb_per_chunk + core_id
                    num_valid_stages = T.min(
                        num_l0c_stages,
                        T.max(T.ceildiv(num_token_blocks - tb_base, num_aic_cores), 0),
                    )

                    # 等待两个 AIV 完成本 chunk 的 a_post_l1 构造
                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 0)
                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 16)

                    # 连续跨 h_blk 流水 + 零整型除法 + K=32 完整 hc_post Cube 1 (F322BF16 随路量化!)
                    total_steps = num_h_blocks * num_valid_stages
                    if total_steps > 0:
                        _prefetch_b_l1(residual_flat, x, b_res_l1, b_x_l1, 0, tb_base * block_m, 0)

                        T.ascend_wait_flag('MTE1_MTE2', 0)
                        for m_idx in T.serial(mhc):
                            T.copy(fn[0:mhc_mult3, m_idx * hidden : m_idx * hidden + block_h], fn_l1[m_idx, 0:mhc_mult3, :])
                        T.ascend_set_flag('MTE2_MTE1', 0)

                        if total_steps > 1:
                            h1 = T.min(T.if_then_else(num_valid_stages > 1, 0, 1), num_h_blocks - 1)
                            st1 = T.if_then_else(num_valid_stages > 1, 1, 0)
                            _prefetch_b_l1(
                                residual_flat, x, b_res_l1, b_x_l1, 1,
                                (tb_base + st1 * num_aic_cores) * block_m, h1 * block_h,
                            )

                        _run_cube1_stage(
                            b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub,
                            0, 0,
                        )

                        for h_cur in T.serial(num_h_blocks):
                            for st_cur in T.serial(num_valid_stages):
                                step = h_cur * num_valid_stages + st_cur

                                if step + 1 < total_steps:
                                    sp_nxt = (step + 1) & 1
                                    st_nxt = T.max(
                                        T.min(
                                            T.if_then_else(st_cur + 1 < num_valid_stages, st_cur + 1, 0),
                                            num_l0c_stages - 1,
                                        ),
                                        0,
                                    )

                                    if step + 2 < total_steps:
                                        st_2_raw = st_cur + 2
                                        h_2 = T.min(
                                            T.if_then_else(
                                                st_2_raw < num_valid_stages, h_cur,
                                                T.if_then_else(st_2_raw < 2 * num_valid_stages, h_cur + 1, h_cur + 2),
                                            ),
                                            num_h_blocks - 1,
                                        )
                                        st_2 = T.if_then_else(
                                            st_2_raw < num_valid_stages, st_2_raw,
                                            T.if_then_else(st_2_raw < 2 * num_valid_stages, st_2_raw - num_valid_stages, st_2_raw - 2 * num_valid_stages),
                                        )
                                        _prefetch_b_l1(
                                            residual_flat, x, b_res_l1, b_x_l1, (step + 2) & 1,
                                            (tb_base + st_2 * num_aic_cores) * block_m, h_2 * block_h,
                                        )

                                    _run_cube1_stage(
                                        b_res_l1, b_x_l1, a_post_l1, b_res_l0, b_x_l0, a_res_l0, a_x_l0, c_post_l0, new_res_ub,
                                        sp_nxt, st_nxt,
                                    )

                                if st_cur == 0:
                                    T.ascend_wait_flag('MTE2_MTE1', 0)

                                # Cube 2: Prenorm TF32 GEMM (step)
                                for m_idx in T.serial(mhc):
                                    xp = m_idx & 1
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 6 + xp)
                                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE1', 22 + xp)

                                    for hm in T.serial(num_mads):
                                        lp = hm & 1
                                        T.ascend_wait_flag('M_MTE1', 2 + lp)
                                        T.copy(fn_l1[m_idx, 0:mhc_mult3, hm * mad_k : (hm + 1) * mad_k], fn_l0[lp, 0:mhc_mult3, :])
                                        T.copy(x_l1[xp, 0:block_m, hm * mad_k : (hm + 1) * mad_k], x_l0[lp, 0:block_m, :])
                                        if hm == num_mads - 1:
                                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 8 + xp)
                                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 24 + xp)
                                        T.ascend_set_flag('MTE1_M', 2 + lp)

                                        T.ascend_wait_flag('MTE1_M', 2 + lp)
                                        T.gemm(
                                            x_l0[lp, 0:block_m, :],
                                            fn_l0[lp, 0:mhc_mult3, :],
                                            out_mul_l0[st_cur, 0:block_m, 0:mhc_mult3],
                                            transpose_B=True,
                                            clear_accum=(h_cur == 0 and m_idx == 0 and hm == 0),
                                        )
                                        T.ascend_set_flag('M_MTE1', 2 + lp)

                                if st_cur == num_valid_stages - 1:
                                    T.ascend_set_flag('MTE1_MTE2', 0)
                                    if h_cur + 1 < num_h_blocks:
                                        h_nxt_off = (h_cur + 1) * block_h
                                        T.ascend_wait_flag('MTE1_MTE2', 0)
                                        for m_idx in T.serial(mhc):
                                            T.copy(
                                                fn[0:mhc_mult3, m_idx * hidden + h_nxt_off : m_idx * hidden + h_nxt_off + block_h],
                                                fn_l1[m_idx, 0:mhc_mult3, :],
                                            )
                                        T.ascend_set_flag('MTE2_MTE1', 0)

                    # 释放 a_post_l1 给下一 chunk
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 1)
                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE1', 17)

                    # Epilogue: 推送 out_mul_l0[0..num_valid_stages-1] 给两个 AIV
                    T.ascend_set_flag('M_FIX', 2)
                    T.ascend_wait_flag('M_FIX', 2)
                    for st in T.serial(num_valid_stages):
                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 11)
                        T.ascend_cross_core_wait_flag(4, 'PIPE_FIX', 27)
                        T.dual_copy(out_mul_l0[st, :, 0:mhc_mult3], out_mul_ub[:, 0:mhc_mult3])
                        T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 10)
                        T.ascend_cross_core_set_flag(4, 'PIPE_FIX', 26)

                # 排空初始信号
                T.ascend_wait_flag('MTE1_MTE2', 0)
                T.ascend_wait_flag('MTE1_MTE2', 2)
                T.ascend_wait_flag('MTE1_MTE2', 3)
                T.ascend_wait_flag('M_MTE1', 0)
                T.ascend_wait_flag('M_MTE1', 1)
                T.ascend_wait_flag('M_MTE1', 2)
                T.ascend_wait_flag('M_MTE1', 3)
                T.ascend_wait_flag('FIX_M', 0)
                T.ascend_wait_flag('FIX_M', 1)

            # =================================================================
            # AIV (Vector) 全手排流水线程
            # =================================================================
            with T.Vector() as aiv_id:
                T.copy(rmsnorm_weight[0:hidden], weight_ub[0:hidden])
                T.copy(mix_scales[0:3], scale_ub[0:3])
                T.copy(mix_bases[0:mhc_mult3], base_ub[0:mhc_mult3])
                T.ascend_set_flag('MTE2_V', 3)
                T.ascend_wait_flag('MTE2_V', 3)

                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4)  # new_res_ub[0, 0] free
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4)  # new_res_ub[1, 0] free
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 5)  # new_res_ub[0, 1] free
                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 5)  # new_res_ub[1, 1] free
                T.ascend_cross_core_set_flag(4, 'PIPE_V', 11)    # out_mul_ub free

                T.ascend_set_flag('MTE3_V', 0)  # norm_tile_ub[0] free
                T.ascend_set_flag('MTE3_V', 1)  # norm_tile_ub[1] free
                T.ascend_set_flag('MTE3_V', 2)  # x_nz_ub[0] free
                T.ascend_set_flag('MTE3_V', 3)  # x_nz_ub[1] free

                for chunk_idx in T.serial(num_chunks):
                    tb_base = chunk_idx * num_tb_per_chunk + core_id
                    num_valid_stages = T.min(
                        num_l0c_stages,
                        T.max(T.ceildiv(num_token_blocks - tb_base, num_aic_cores), 0),
                    )

                    # Chunk Prologue: 向量清零 + 构造 16x32 Compact-NZ 系数并直传 AIC L1!
                    T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 1)
                    for st in T.serial(num_valid_stages):
                        tb = tb_base + st * num_aic_cores
                        aiv_t = tb * block_m + aiv_id * half_m
                        act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)
                        if act_aiv > 0:
                            T.copy(shifted_prev_mix[aiv_t : aiv_t + act_aiv, 0:mhc], prev_mix_ub[st, 0:act_aiv, :])
                            T.copy(post_mix[aiv_t : aiv_t + act_aiv, 0:mhc], post_mix_ub[0:act_aiv, :])
                            T.copy(comb_mix[aiv_t : aiv_t + act_aiv, 0 : mhc * mhc], comb_mix_ub[0:act_aiv, :])
                        T.ascend_set_flag('MTE2_V', 0)
                        T.ascend_wait_flag('MTE2_V', 0)

                        with T.SimdVF():
                            mhc_split_coeff_16_macro(
                                comb_mix_ub, post_mix_ub, comb_hi_ub, comb_lo_ub, post_hi_ub, post_lo_ub
                            )

                        for pm in T.serial(4):
                            with T.SimdVF():
                                mhc_zero_a_post_macro(a_post_f32_view)
                            T.ascend_set_flag('V_S', 0)
                            T.ascend_wait_flag('V_S', 0)

                            pm_base = pm * pm_toks
                            act_pm = T.max(T.min(act_aiv - pm_base, pm_toks), 0)
                            for t in T.serial(act_pm):
                                t_loc = pm_base + t
                                for m in T.serial(mhc):
                                    r = t * mhc + m
                                    for i in T.serial(mhc):
                                        a_post_ub[0, r, t * mhc + i] = comb_hi_ub[t_loc, i * mhc + m]
                                        a_post_ub[1, r, t * mhc + i] = comb_lo_ub[t_loc, i * mhc + m]
                                    a_post_ub[0, r, 16 + t_loc] = post_hi_ub[t_loc, m]
                                    a_post_ub[1, r, 16 + t_loc] = post_lo_ub[t_loc, m]
                            T.ascend_set_flag('S_MTE3', 0)
                            T.ascend_wait_flag('S_MTE3', 0)
                            T.copy(a_post_ub[0, 0:m_post, 0:k_post], a_post_l1[st, aiv_id, pm, 0, :, :])
                            T.copy(a_post_ub[1, 0:m_post, 0:k_post], a_post_l1[st, aiv_id, pm, 1, :, :])
                            T.ascend_set_flag('MTE3_V', 6)
                            T.ascend_wait_flag('MTE3_V', 6)

                    T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 0)

                    # Main H-block loop (4-slot new_res_ub + 双缓冲 x_nz_ub + dual_copy 优先唤醒 Cube 2!)
                    for h_blk in T.serial(num_h_blocks):
                        h_off = h_blk * block_h

                        for st in T.serial(num_valid_stages):
                            tb = tb_base + st * num_aic_cores
                            aiv_t = tb * block_m + aiv_id * half_m
                            xbuf = (h_blk * num_valid_stages + st) & 1

                            # --- vf_blk = 0 (tokens 0..7) ---
                            act_vf0 = T.max(T.min(num_tokens - aiv_t, vf_toks), 0)
                            T.ascend_wait_flag('MTE3_V', 2 + xbuf)
                            T.ascend_wait_flag('MTE3_V', 0)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_V', 2)
                            with T.SimdVF():
                                mhc_pre_and_pack_vf_macro(
                                    new_res_ub, xbuf, x_nz_ub, xbuf, norm_tile_ub, prev_mix_ub, hc_sq_ub, st, 0, h_blk, act_vf0
                                )
                            T.ascend_set_flag('V_MTE3', 0)

                            T.ascend_wait_flag('V_MTE3', 0)
                            if act_vf0 > 0:
                                T.copy(
                                    new_res_ub[xbuf, 0, 0 : act_vf0 * mhc, :],
                                    new_residual_flat[aiv_t * mhc : (aiv_t + act_vf0) * mhc, h_off : h_off + block_h],
                                )
                                T.copy(
                                    norm_tile_ub[0, 0:act_vf0, :],
                                    y_bf16[aiv_t : aiv_t + act_vf0, h_off : h_off + block_h],
                                )
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 4)
                            T.ascend_set_flag('MTE3_V', 0)

                            # --- vf_blk = 1 (tokens 8..15) ---
                            vf1_t = aiv_t + vf_toks
                            act_vf1 = T.max(T.min(num_tokens - vf1_t, vf_toks), 0)
                            T.ascend_wait_flag('MTE3_V', 1)
                            T.ascend_cross_core_wait_flag(4, 'PIPE_V', 3)
                            with T.SimdVF():
                                mhc_pre_and_pack_vf_macro(
                                    new_res_ub, xbuf, x_nz_ub, xbuf, norm_tile_ub, prev_mix_ub, hc_sq_ub, st, 1, h_blk, act_vf1
                                )
                            T.ascend_set_flag('V_MTE3', 1)

                            T.ascend_wait_flag('V_MTE3', 1)
                            # 4-slot new_res_ub 下 Cube 1(step+1) 无需等待本 step 的 flag 5!
                            # 优先把 x_nz_ub[xbuf, 0..3] 送给 AIC Cube 2(step), 消除 flag 6 等待气泡!
                            for m_idx in T.serial(mhc):
                                xp = m_idx & 1
                                T.ascend_cross_core_wait_flag(4, 'PIPE_MTE3', 8 + xp)
                                T.dual_copy(x_nz_ub[xbuf, m_idx, 0:half_m, 0:block_h], x_l1[xp, 0:block_m, 0:block_h])
                                T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 6 + xp)
                            T.ascend_set_flag('MTE3_V', 2 + xbuf)

                            if act_vf1 > 0:
                                T.copy(
                                    new_res_ub[xbuf, 1, 0 : act_vf1 * mhc, :],
                                    new_residual_flat[vf1_t * mhc : (vf1_t + act_vf1) * mhc, h_off : h_off + block_h],
                                )
                                T.copy(
                                    norm_tile_ub[1, 0:act_vf1, :],
                                    y_bf16[vf1_t : vf1_t + act_vf1, h_off : h_off + block_h],
                                )
                            T.ascend_cross_core_set_flag(4, 'PIPE_MTE3', 5)
                            T.ascend_set_flag('MTE3_V', 1)

                    # 确保所有 y_bf16 写出完成再进 Epilogue
                    T.ascend_set_flag('MTE3_MTE2', 0)
                    T.ascend_wait_flag('MTE3_MTE2', 0)

                    # Epilogue 2-stage Ping-Pong 双缓冲 (原地 norm_in_rows_ub 省 28 KB UB!)
                    T.ascend_set_flag('MTE3_MTE2', 4)
                    T.ascend_set_flag('MTE3_MTE2', 5)
                    T.ascend_set_flag('MTE3_V', 4)
                    T.ascend_set_flag('MTE3_V', 5)

                    for st in T.serial(num_valid_stages):
                        tb = tb_base + st * num_aic_cores
                        aiv_t = tb * block_m + aiv_id * half_m
                        act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)

                        T.ascend_cross_core_wait_flag(4, 'PIPE_V', 10)
                        if act_aiv > 0:
                            with T.SimdVF():
                                mhc_rms_and_split_macro(
                                    out_mul_ub, hc_sq_ub, st, scale_ub, base_ub, new_prev_ub, new_post_ub, comb_in_ub, act_aiv
                                )
                            T.ascend_cross_core_set_flag(4, 'PIPE_V', 11)
                            with T.SimdVF():
                                mhc_sinkhorn_16_macro(comb_in_ub, new_comb_ub)
                            T.ascend_set_flag('V_MTE3', 3)
                            T.ascend_wait_flag('V_MTE3', 3)

                            T.copy(new_prev_ub[0:act_aiv, :], new_prev_mix[aiv_t : aiv_t + act_aiv, 0:mhc])
                            T.copy(new_post_ub[0:act_aiv, :], new_post_mix[aiv_t : aiv_t + act_aiv, 0:mhc])
                            T.copy(new_comb_ub[0:act_aiv, :], new_comb_mix[aiv_t : aiv_t + act_aiv, 0 : mhc * mhc])
                            T.ascend_set_flag('MTE3_V', 6)
                            T.ascend_wait_flag('MTE3_V', 6)

                            # Epilogue 预取 row=0
                            T.ascend_wait_flag('MTE3_MTE2', 4)
                            T.copy(y_bf16[aiv_t, 0:hidden], norm_in_rows_ub[0, 0:hidden])
                            T.ascend_set_flag('MTE2_V', 4)

                            for row in T.serial(act_aiv):
                                tok = aiv_t + row
                                ep = row & 1
                                ep_nxt = 1 - ep

                                # 预取 row+1 与当前 row 的 SimdVF + MTE3 重叠!
                                if row + 1 < act_aiv:
                                    T.ascend_wait_flag('MTE3_MTE2', 4 + ep_nxt)
                                    T.copy(y_bf16[tok + 1, 0:hidden], norm_in_rows_ub[ep_nxt, 0:hidden])
                                    T.ascend_set_flag('MTE2_V', 4 + ep_nxt)

                                T.ascend_wait_flag('MTE2_V', 4 + ep)
                                T.ascend_wait_flag('MTE3_V', 4 + ep)
                                with T.SimdVF():
                                    mhc_norm_quant_row_macro(
                                        norm_in_rows_ub, weight_ub, y_fp8_rows_ub, sf_scratch_ub, y_sf_rows_ub, rstd_val_ub, ep
                                    )
                                T.ascend_set_flag('V_MTE3', 4 + ep)

                                T.ascend_wait_flag('V_MTE3', 4 + ep)
                                if with_bf16:
                                    T.copy(norm_in_rows_ub[ep, 0:hidden], y_bf16[tok, 0:hidden])
                                if with_fp8:
                                    T.copy(y_fp8_rows_ub[2 + ep, 0:hidden], y_fp8[tok, 0:hidden])
                                    T.copy(y_sf_rows_ub[ep, 0:sf_size], y_sf[tok, 0:sf_size])
                                T.ascend_set_flag('MTE3_MTE2', 4 + ep)
                                T.ascend_set_flag('MTE3_V', 4 + ep)
                        else:
                            T.ascend_cross_core_set_flag(4, 'PIPE_V', 11)

                    T.ascend_wait_flag('MTE3_MTE2', 4)
                    T.ascend_wait_flag('MTE3_MTE2', 5)
                    T.ascend_wait_flag('MTE3_V', 4)
                    T.ascend_wait_flag('MTE3_V', 5)

                # 排空初始信号
                T.ascend_wait_flag('MTE3_V', 0)
                T.ascend_wait_flag('MTE3_V', 1)
                T.ascend_wait_flag('MTE3_V', 2)
                T.ascend_wait_flag('MTE3_V', 3)

    return mega_mhc_v5_kernel
