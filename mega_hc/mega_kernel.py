"""单大核 AIC+AIV 混合融合版 TileLang Mega mHC 内核集合（v2：融合 NZ 打包 + 2-stage 流水）。

相对 v1 的核心优化：
  1. 将 4 路 `mhc_pack_nz_stream_macro` 直接融进 `mhc_post_and_pre_tile_macro`，
     每个 `h_blk` 仅需 1 次 `T.SimdVF`（从 5 次降至 1 次），消除 `new_res_ub` 的 4 次 UB 重读；
  2. 对 `h_blk` 主循环启用 `T.Pipelined(num_h_blocks, num_stages=2)` 与 `x_ub`/`res_ub` 双缓冲；
  3. 保留完整的 4 个 `@T.macro` 算法模块边界与 `[算法改写点]` 注释，零外部依赖。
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

_VEC = 64  # Ascend 950DT 单个 FP32 向量寄存器宽度 (64 lanes = 256 Bytes)


@lru_cache(maxsize=64)
def get_mega_mhc_single_kernel_asc(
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
):
    mhc = 4
    mhc_mult3 = 24
    block_n = 32
    block_m = 16
    half_m = 8
    block_h = 256
    mad_k = 64
    num_mads = block_h // mad_k
    nz_rows = half_m + 1
    sf_size = hidden // 32
    sf_size_pad = ((sf_size + _VEC - 1) // _VEC) * _VEC
    num_h_blocks = hidden // block_h
    rms_group_size = mhc * hidden

    assert hidden % 256 == 0, f'hidden 须为 256 的倍数，当前为 {hidden}'
    assert hidden <= 7168, f'单大核 UB 常驻 norm_in_ub 要求 hidden <= 7168，当前为 {hidden}'

    num_tokens = T.dynamic('num_tokens')
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # -------------------------------------------------------------------------
    # @T.macro 1: hc_post + shifted hc_pre + hc_sqr_sum + Cube NZ 打包 —— [算法改写点 1 & 2]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_post_pre_pack_tile_macro(
        x_ub,
        res_ub,
        new_res_ub,
        x_nz_ub,
        norm_in_ub,
        post_mix_ub,
        comb_mix_ub,
        prev_mix_ub,
        hc_sq_ub,
        h_off,
        h_blk_idx,
        actual_aiv_m,
    ):
        """单次 SimdVF 完成当前 (half_m, 256) tile 的全部前向计算与 Cube NZ 打包：
          1) hc_post:      new_res[m, r, :] = bf16(x[r, :] * post[r, m] + sum_i res[r, i, :] * comb[r, i, m])
          2) Cube NZ pack: 将 bf16->f32(new_res[m, r, :]) 直接按紧凑 NZ 步长写入 x_nz_ub[m, r, :]
          3) hc_sqr_sum:   hc_sq[r] += sum_m sum_h nr_f32^2
          4) shifted pre:  norm_in[r, h_off:h_off+256] = bf16(sum_m prev[r, m] * nr_f32)
        """
        mask32 = S.pset(32)
        nz_stride = T.int32((nz_rows << 16) | (8 * nz_rows))
        zero_f32 = S.vdup(T.float32(0.0), T.float32, mask32)
        row_indices = S.vci(T.float32(0), 'float32')
        current_row = S.alloc_local((1,), T.float32)
        current_row[0] = S.vdup(T.float32(0), 'float32', mask32)
        one_f32 = S.vdup(T.float32(1), 'float32', mask32)
        sqr_sums = S.alloc_local((1,), T.float32)
        sqr_sums[0] = S.vdup(T.float32(0), 'float32', mask32)

        for row in T.serial(half_m):
            if row < actual_aiv_m:
                post_v = S.alloc_local((4,), T.float32)
                prev_v = S.alloc_local((4,), T.float32)
                comb_v = S.alloc_local((16,), T.float32)
                for m in T.unroll(4, explicit=True):
                    post_v[m] = S.vdup(post_mix_ub[row, m], T.float32)
                    prev_v[m] = S.vdup(prev_mix_ub[row, m], T.float32)
                for idx in T.unroll(16, explicit=True):
                    comb_v[idx] = S.vdup(comb_mix_ub[row, idx], T.float32)

                row_sq_acc = S.alloc_local((1,), T.float32)
                row_sq_acc[0] = S.vdup(0.0, T.float32)
                out_m = S.alloc_local((1,), T.float32)
                pre_acc = S.alloc_local((1,), T.float32)

                nz_ptr0 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[0, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr1 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[1, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr2 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[2, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr3 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[3, row, 0], 'w', 1, block_h), 'float32')

                for c in T.serial(block_h // _VEC):
                    x_f32 = S.vcvt(S.vld(x_ub[row, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
                    r_in = S.alloc_local((4,), T.float32)
                    for i in T.unroll(4, explicit=True):
                        r_in[i] = S.vcvt(S.vld(res_ub[row, i, c * _VEC], dist='UNPK_B16'), T.float32, part=0)

                    pre_acc[0] = S.vdup(0.0, T.float32)

                    # m = 0
                    out_m[0] = S.vmul(x_f32, post_v[0])
                    for i in T.unroll(4, explicit=True):
                        S.vmula(out_m[0], r_in[i], comb_v[i * 4 + 0])
                    bf16_0 = S.vcvt(out_m[0], T.bfloat16)
                    S.vsts(new_res_ub[0, row, c * _VEC], bf16_0, dist='PK_B32')
                    nr0 = S.vcvt(bf16_0, T.float32, part=0)
                    nz_ptr0 = S.vsstb(nr0, nz_ptr0, nz_stride, mask32, update=True)
                    S.vmula(row_sq_acc[0], nr0, nr0)
                    S.vmula(pre_acc[0], nr0, prev_v[0])

                    # m = 1
                    out_m[0] = S.vmul(x_f32, post_v[1])
                    for i in T.unroll(4, explicit=True):
                        S.vmula(out_m[0], r_in[i], comb_v[i * 4 + 1])
                    bf16_1 = S.vcvt(out_m[0], T.bfloat16)
                    S.vsts(new_res_ub[1, row, c * _VEC], bf16_1, dist='PK_B32')
                    nr1 = S.vcvt(bf16_1, T.float32, part=0)
                    nz_ptr1 = S.vsstb(nr1, nz_ptr1, nz_stride, mask32, update=True)
                    S.vmula(row_sq_acc[0], nr1, nr1)
                    S.vmula(pre_acc[0], nr1, prev_v[1])

                    # m = 2
                    out_m[0] = S.vmul(x_f32, post_v[2])
                    for i in T.unroll(4, explicit=True):
                        S.vmula(out_m[0], r_in[i], comb_v[i * 4 + 2])
                    bf16_2 = S.vcvt(out_m[0], T.bfloat16)
                    S.vsts(new_res_ub[2, row, c * _VEC], bf16_2, dist='PK_B32')
                    nr2 = S.vcvt(bf16_2, T.float32, part=0)
                    nz_ptr2 = S.vsstb(nr2, nz_ptr2, nz_stride, mask32, update=True)
                    S.vmula(row_sq_acc[0], nr2, nr2)
                    S.vmula(pre_acc[0], nr2, prev_v[2])

                    # m = 3
                    out_m[0] = S.vmul(x_f32, post_v[3])
                    for i in T.unroll(4, explicit=True):
                        S.vmula(out_m[0], r_in[i], comb_v[i * 4 + 3])
                    bf16_3 = S.vcvt(out_m[0], T.bfloat16)
                    S.vsts(new_res_ub[3, row, c * _VEC], bf16_3, dist='PK_B32')
                    nr3 = S.vcvt(bf16_3, T.float32, part=0)
                    nz_ptr3 = S.vsstb(nr3, nz_ptr3, nz_stride, mask32, update=True)
                    S.vmula(row_sq_acc[0], nr3, nr3)
                    S.vmula(pre_acc[0], nr3, prev_v[3])

                    S.vsts(norm_in_ub[row, h_off + c * _VEC], S.vcvt(pre_acc[0], T.bfloat16), dist='PK_B32')

                tile_sq = S.vcadd(row_sq_acc[0], mask32)
                row_sum_bcast = S.vdupv(tile_sq, mask32)
                row_mask = S.vcmp(row_indices, current_row[0], mask32, 'eq')
                sqr_sums[0] = S.vsel(row_sum_bcast, sqr_sums[0], row_mask)
            else:
                for m in T.unroll(4, explicit=True):
                    nz_ptr = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[m, row, 0], 'w', 1, block_h), 'float32')
                    for _ in T.serial(block_h // _VEC):
                        nz_ptr = S.vsstb(zero_f32, nz_ptr, nz_stride, mask32, update=True)
            current_row[0] = S.vadd(current_row[0], one_f32, mask32)

        if h_blk_idx != 0:
            prev_sq = S.vld(hc_sq_ub[0])
            sqr_sums[0] = S.vadd(sqr_sums[0], prev_sq, mask32)
        S.vsts(hc_sq_ub[0], sqr_sums[0], mask32)

    # -------------------------------------------------------------------------
    # @T.macro 2: HC RMSNorm + 24 维切分 + scale/base/sigmoid —— [算法改写点 4 & 5]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_rms_and_split_macro(
        out_mul_ub, hc_sq_ub, scale_ub, base_ub, new_prev_ub, new_post_ub, comb_in_ub, actual_aiv_m
    ):
        mask = S.pset(32)
        inv_group = T.float32(1.0 / rms_group_size)
        eps_hc = T.float32(hc_norm_eps)
        s0_v = S.vld(scale_ub[0], dist='BRC_B32')
        s1_v = S.vld(scale_ub[1], dist='BRC_B32')
        s2_v = S.vld(scale_ub[2], dist='BRC_B32')

        sq_vec = S.vld(hc_sq_ub[0])
        mean_sq = S.vadds(S.vmuls(sq_vec, inv_group, mask), eps_hc, mask)
        ones_r = S.vdup(T.float32(1.0), T.float32, mask)
        inv_rms_vec = S.vdiv(ones_r, S.vsqrt(mean_sq, mask), mask)
        S.vsts(hc_sq_ub[0], inv_rms_vec, mask, 'NORM_B32')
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
                ir_v = S.vld(hc_sq_ub[row], dist='BRC_B32')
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
        mask_vl32 = S.pset(32, 'PAT_VL32')
        S.vsts(new_prev_ub[0, 0], prev_pack[0], mask_vl32)
        S.vsts(new_post_ub[0, 0], post_pack[0], mask_vl32)

    def _sh_row_max(x, idx1, idx2, mask2):
        m1 = S.vmax(x, S.vselr(x, idx1), mask2)
        return S.vmax(m1, S.vselr(m1, idx2), mask2)

    def _sh_row_sum(x, idx1, idx2, mask2):
        s1 = S.vadd(x, S.vselr(x, idx1), mask2)
        return S.vadd(s1, S.vselr(s1, idx2), mask2)

    # -------------------------------------------------------------------------
    # @T.macro 3: 20 轮 Sinkhorn 双随机矩阵投影 —— [算法改写点 6]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_sinkhorn_macro(comb_in_ub, comb_out_ub):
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

        mat_a = S.vld(comb_in_ub[0, 0])
        mat_b = S.vld(comb_in_ub[4, 0])

        mat_a = S.vexpdif(mat_a, _sh_row_max(mat_a, idx1, idx2, mask2), mask2)
        mat_b = S.vexpdif(mat_b, _sh_row_max(mat_b, idx1, idx2, mask2), mask2)
        mat_a = S.vadds(S.vdiv(mat_a, _sh_row_sum(mat_a, idx1, idx2, mask2), mask2), T.float32(sinkhorn_eps), mask2)
        mat_b = S.vadds(S.vdiv(mat_b, _sh_row_sum(mat_b, idx1, idx2, mask2), mask2), T.float32(sinkhorn_eps), mask2)

        tr_a, tr_b = S.vselr(mat_a, t_idx), S.vselr(mat_b, t_idx)
        tr_a = S.vdiv(tr_a, S.vadds(_sh_row_sum(tr_a, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
        tr_b = S.vdiv(tr_b, S.vadds(_sh_row_sum(tr_b, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
        cur = S.alloc_local((2,), T.float32)
        cur[0] = S.vselr(tr_a, t_idx)
        cur[1] = S.vselr(tr_b, t_idx)

        for _ in T.serial(sinkhorn_repeat - 1):
            cur[0] = S.vdiv(cur[0], S.vadds(_sh_row_sum(cur[0], idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
            cur[1] = S.vdiv(cur[1], S.vadds(_sh_row_sum(cur[1], idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
            tr_a, tr_b = S.vselr(cur[0], t_idx), S.vselr(cur[1], t_idx)
            tr_a = S.vdiv(tr_a, S.vadds(_sh_row_sum(tr_a, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
            tr_b = S.vdiv(tr_b, S.vadds(_sh_row_sum(tr_b, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
            cur[0] = S.vselr(tr_a, t_idx)
            cur[1] = S.vselr(tr_b, t_idx)

        S.vsts(comb_out_ub[0, 0], cur[0], mask2, 'NORM_B32')
        S.vsts(comb_out_ub[4, 0], cur[1], mask2, 'NORM_B32')

    # -------------------------------------------------------------------------
    # @T.macro 4: 单行 RMSNorm + 可选 FP8 E4M3 量化 —— [算法改写点 3]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_norm_quant_row_macro(
        norm_in_ub, row_idx, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub
    ):
        sums = S.alloc_local((4,), T.float32)
        for i in T.unroll(4, explicit=True):
            sums[i] = S.vdup(0.0, T.float32)
        for pair_blk in T.serial(T.uint16(hidden // 256)):
            col0 = pair_blk * 256
            v0 = S.vld(norm_in_ub[row_idx, col0])
            v1 = S.vld(norm_in_ub[row_idx, col0 + 128])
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
            x0, x1 = load_f32_pair(norm_in_ub[row_idx, col], norm_in_ub[row_idx, col + 64])
            y0, y1 = S.vmul(S.vmul(x0, inv_rms), w0), S.vmul(S.vmul(x1, inv_rms), w1)
            store_pair(y_bf16_ub[col], y_bf16_ub[col + 64], y0, y1)

        if with_fp8:
            S.mem_bar('VST_VLD')
            inverse_scales = T.Tensor((sf_size_pad,), T.bfloat16, sf_scratch_ub.data)
            store_mask = S.pset(32, 'PAT_VL8')
            abs_mask = S.vdup(0x7FFF, T.uint16)

            for tile in T.serial(T.uint16(hidden // 256)):
                col = tile * 256
                even, odd = S.vld2(y_bf16_ub[col], dist='DINTLV_B16')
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
                S.vsts(y_sf_ub[group], T.reinterpret(sf, 'uint8x256'), dist='PK4_B32')
            S.mem_bar('VST_VLD')

            for tile in T.serial(T.uint16(hidden // 256)):
                col = tile * 256
                even, odd = S.vld2(y_bf16_ub[col], dist='DINTLV_B16')
                inverse = S.vld(inverse_scales[tile * 8], dist='E2B_B16')
                even, odd = S.vmul(even, inverse), S.vmul(odd, inverse)
                parts = S.alloc_local((4,), T.float8_e4m3fn)
                parts[0] = S.vcvt(S.vcvt(even, T.float32, part=0), T.float8_e4m3fn, part=0)
                parts[2] = S.vcvt(S.vcvt(even, T.float32, part=1), T.float8_e4m3fn, part=2)
                parts[1] = S.vcvt(S.vcvt(odd, T.float32, part=0), T.float8_e4m3fn, part=1)
                parts[3] = S.vcvt(S.vcvt(odd, T.float32, part=1), T.float8_e4m3fn, part=3)
                even_bytes = S.vor(T.reinterpret(parts[0], 'uint8x256'), T.reinterpret(parts[2], 'uint8x256'))
                odd_bytes = S.vor(T.reinterpret(parts[1], 'uint8x256'), T.reinterpret(parts[3], 'uint8x256'))
                S.vsts(y_fp8_ub[col], T.reinterpret(S.vor(even_bytes, odd_bytes), 'float8_e4m3fnx256'), dist='NORM_B8')

    @tilelang.jit
    def mega_mhc_single_kernel(
        x: T.Tensor[(num_tokens, hidden), T.bfloat16],
        residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16],
        shifted_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        comb_mix: T.Tensor[(num_tokens, mhc * mhc), T.float32],
        fn: T.Tensor[(mhc_mult3, mhc * hidden), T.float32],
        mix_scales: T.Tensor[(3,), T.float32],
        mix_bases: T.Tensor[(mhc_mult3,), T.float32],
        rmsnorm_weight: T.Tensor[(hidden,), T.bfloat16],
        new_residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16],
        new_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_comb_mix: T.Tensor[(num_tokens, mhc * mhc), T.float32],
        y_bf16: T.Tensor[(num_tokens, hidden), T.bfloat16],
        y_fp8: T.Tensor[(num_tokens, hidden), T.float8_e4m3fn],
        y_sf: T.Tensor[(num_tokens, sf_size), T.uint8],
    ):
        with T.MixedKernel(num_aic_cores) as (core_id, aiv_id):
            # --- AIV UB 分配（合计 ~224 KB <= 248 KB）---
            norm_in_ub = T.alloc_shared((half_m, hidden), T.bfloat16)
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_bf16_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_fp8_ub = T.alloc_shared((hidden if with_fp8 else 256,), T.float8_e4m3fn)
            sf_scratch_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.float32)
            y_sf_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.uint8)

            x_ub = T.alloc_shared((half_m, block_h), T.bfloat16)
            res_ub = T.alloc_shared((half_m, mhc, block_h), T.bfloat16)
            new_res_ub = T.alloc_shared((mhc, half_m, block_h), T.bfloat16)
            x_nz_ub = T.alloc_shared((mhc, nz_rows, block_h), T.float32)
            T.annotate_layout({x_nz_ub: make_ascend_compact_nz_layout(x_nz_ub)})

            out_mul_ub = T.alloc_shared((half_m, block_n), T.float32)
            post_mix_ub = T.alloc_shared((half_m, mhc), T.float32)
            prev_mix_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_mix_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            new_prev_ub = T.alloc_shared((half_m, mhc), T.float32)
            new_post_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_in_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            new_comb_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)

            scale_ub = T.alloc_shared((64,), T.float32)
            base_ub = T.alloc_shared((64,), T.float32)
            hc_sq_ub = T.alloc_shared((64,), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            # --- AIC L1 / L0 分配 ---
            x_l1 = T.alloc_l1((block_m, block_h), T.float32)
            fn_l1 = T.alloc_l1((block_n, block_h), T.float32)
            x_l0 = T.alloc_l0a((block_m, mad_k), T.float32)
            fn_l0 = T.alloc_l0b((num_mads, block_n, mad_k), T.float32)
            out_mul_l0 = T.alloc_l0c((block_m, block_n), T.float32)

            T.annotate_buffer_versions(
                {
                    x_ub: 2,
                    res_ub: 2,
                    x_l1: 4,
                    fn_l1: 4,
                    x_l0: 2,
                    fn_l0: 2,
                }
            )

            T.set_hf32_mode('nearest_even')

            T.copy(rmsnorm_weight[0:hidden], weight_ub[0:hidden])
            T.copy(mix_scales[0:3], scale_ub[0:3])
            T.copy(mix_bases[0:mhc_mult3], base_ub[0:mhc_mult3])

            num_token_blocks = T.ceildiv(num_tokens, block_m)
            num_tb_this_core = T.ceildiv(T.max(num_token_blocks - core_id, 0), num_aic_cores)

            for tb_idx in T.Serial(num_tb_this_core):
                token_block = core_id + tb_idx * num_aic_cores
                token_begin = token_block * block_m
                aiv_token_begin = token_begin + aiv_id * half_m
                actual_aiv_m = T.max(T.min(num_tokens - aiv_token_begin, half_m), 0)

                if actual_aiv_m > 0:
                    T.copy(post_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0:mhc], post_mix_ub[0:actual_aiv_m, :])
                    T.copy(shifted_prev_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0:mhc], prev_mix_ub[0:actual_aiv_m, :])
                    T.copy(comb_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0 : mhc * mhc], comb_mix_ub[0:actual_aiv_m, :])

                for h_blk in T.Pipelined(num_h_blocks, num_stages=2):
                    h_off = h_blk * block_h

                    if actual_aiv_m > 0:
                        T.copy(
                            x[aiv_token_begin : aiv_token_begin + actual_aiv_m, h_off : h_off + block_h],
                            x_ub[0:actual_aiv_m, :],
                        )
                        for j in T.Serial(mhc):
                            T.copy(
                                residual[aiv_token_begin : aiv_token_begin + actual_aiv_m, j, h_off : h_off + block_h],
                                res_ub[0:actual_aiv_m, j, :],
                            )

                    # 单次 SimdVF 完成 hc_post + hc_pre + hc_sqr_sum + 4 路 Cube NZ 打包
                    with T.SimdVF():
                        mhc_post_pre_pack_tile_macro(
                            x_ub,
                            res_ub,
                            new_res_ub,
                            x_nz_ub,
                            norm_in_ub,
                            post_mix_ub,
                            comb_mix_ub,
                            prev_mix_ub,
                            hc_sq_ub,
                            h_off,
                            h_blk,
                            actual_aiv_m,
                        )

                    # 4 路残差流写回 GM + 片上直传 AIC 做 GEMM（零额外 SimdVF！）
                    for m_idx in T.Serial(mhc):
                        fn_col = m_idx * hidden + h_off
                        T.copy(fn[0:mhc_mult3, fn_col : fn_col + block_h], fn_l1[0:mhc_mult3, :])
                        for hm in T.Serial(num_mads):
                            T.copy(
                                fn_l1[0:mhc_mult3, hm * mad_k : (hm + 1) * mad_k],
                                fn_l0[hm, 0:mhc_mult3, :],
                            )

                        if actual_aiv_m > 0:
                            T.copy(
                                new_res_ub[m_idx, 0:actual_aiv_m, :],
                                new_residual[aiv_token_begin : aiv_token_begin + actual_aiv_m, m_idx, h_off : h_off + block_h],
                            )

                        T.dual_copy(
                            x_nz_ub[m_idx, 0:half_m, 0:block_h],
                            x_l1[0:block_m, 0:block_h],
                        )

                        for hm in T.Serial(num_mads):
                            T.copy(
                                x_l1[0:block_m, hm * mad_k : (hm + 1) * mad_k],
                                x_l0[0:block_m, :],
                            )
                            T.gemm(
                                x_l0[0:block_m, :],
                                fn_l0[hm, 0:mhc_mult3, :],
                                out_mul_l0[0:block_m, 0:mhc_mult3],
                                transpose_B=True,
                                clear_accum=(h_blk == 0 and m_idx == 0 and hm == 0),
                                unit_flag_ctrl=T.Select(
                                    h_blk == num_h_blocks - 1 and m_idx == mhc - 1 and hm == num_mads - 1,
                                    3,
                                    2,
                                ),
                            )

                # Epilogue 1: AIC L0C -> AIV UB 片上直传 + HC RMS + Split + 20 轮 Sinkhorn
                T.dual_copy(out_mul_l0[:, 0:mhc_mult3], out_mul_ub[:, 0:mhc_mult3], unit_flag_ctrl=3)

                if actual_aiv_m > 0:
                    with T.SimdVF():
                        mhc_rms_and_split_macro(
                            out_mul_ub,
                            hc_sq_ub,
                            scale_ub,
                            base_ub,
                            new_prev_ub,
                            new_post_ub,
                            comb_in_ub,
                            actual_aiv_m,
                        )
                    with T.SimdVF():
                        mhc_sinkhorn_macro(comb_in_ub, new_comb_ub)

                    T.copy(new_prev_ub[0:actual_aiv_m, :], new_prev_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0:mhc])
                    T.copy(new_post_ub[0:actual_aiv_m, :], new_post_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0:mhc])
                    T.copy(new_comb_ub[0:actual_aiv_m, :], new_comb_mix[aiv_token_begin : aiv_token_begin + actual_aiv_m, 0 : mhc * mhc])

                    # Epilogue 2: 常驻 UB 的 norm_in_ub 执行 RMSNorm + 可选 FP8 量化
                    for row in T.Serial(actual_aiv_m):
                        tok = aiv_token_begin + row
                        with T.SimdVF():
                            mhc_norm_quant_row_macro(
                                norm_in_ub,
                                row,
                                weight_ub,
                                y_bf16_ub,
                                y_fp8_ub,
                                sf_scratch_ub,
                                y_sf_ub,
                                rstd_val_ub,
                            )
                        if with_bf16:
                            T.copy(y_bf16_ub[0:hidden], y_bf16[tok, 0:hidden])
                        if with_fp8:
                            T.copy(y_fp8_ub[0:hidden], y_fp8[tok, 0:hidden])
                            T.copy(y_sf_ub[0:sf_size], y_sf[tok, 0:sf_size])

    return mega_mhc_single_kernel
