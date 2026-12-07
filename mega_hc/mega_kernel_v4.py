"""单大核 Dual-Cube 高性能流水融合版 TileLang Mega mHC (v4 — 借鉴 AscendC mega_mhc.hpp 双 Cube 卸载策略)。

架构设计:
  1. 双 Cube 卸载 (Dual-Cube Offload, block_m=32, half_m=16, sub=0..1):
     - 在 v3 中, `PipeUtilization.csv` 显示 AIC 94% 空闲, AIV `PIPE_V` 占总耗时 80.5% (主要花在 `hc_post` 上)。
     - v4 参照 AscendC `run_post_comb_mix_gemm`, 将 `hc_post` (`residual @ comb + x * post`)
       构造为 2-split BF16 稀疏矩阵乘法 `[64, 96] @ [96, 256] -> [64, 256] (FP32)` 卸载到 AIC Cube!
     - 每个 32-token block 拆为 2 个 sub-tile (`sub=0`: aiv0 处理 0..7, aiv1 处理 16..23; `sub=1`: aiv0 处理 8..15, aiv1 处理 24..31):
       * `M_post = 64` (aiv0: 0..31, aiv1: 32..63), `K_post = 96` (0..31: aiv0 res, 32..63: aiv1 res, 64..79: aiv0 x, 80..95: aiv1 x — 全部 16 行分形对齐!)
       * `a_post_l1`: `(num_l0c_stages, 2, 2, 64, 96)` BF16 (192 KB, 每 chunk 仅在 prologue 构造一次, 常驻 L1 供 28 个 h_blk 复用!)
       * `b_post_l1`: `(96, 256)` BF16 (AIC 直接 GM->L1 读取 `residual` + `x`, 彻底解放 AIV MTE2!)
       * `c_post_l0 -> new_res_f32_ub`: `T.dual_copy(..., unit_flag_ctrl=3)` 片上直传 FP32 结果给 AIV!
  2. 极致轻量化 AIV Pass 1 (<= 10 VRs, Zero Spill, 零 ND2NZ 额外开销):
     - AIV 直接从 `new_res_f32_ub` 读取 FP32 `new_residual`, 一次遍历完成:
       * FP32 -> BF16 写 `new_res_bf16_ub` (1 次连续 32 行 MTE3 写回 `new_residual_flat`)
       * `S.vsstb` 直接按 NZ 布局写入 `x_nz_ub (4, 17, 256)` (无需 BF16->FP32 解包, 无需 UB->L1 ND2NZ scatter!)
       * `hc_pre` 加权求和 -> `norm_tile_ub` -> 写 L2 常驻 `y_bf16`
       * `hc_sq_ub` 平方和归约
  3. 4-Stage L0C 复用 `fn` (`num_l0c_stages = 4, block_m = 32`):
     - 每核每 chunk 处理 `4 * 32 = 128` tokens (36 核合计 `4608` tokens/chunk), `T=4096` 整批仅读 1 次 `fn`!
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
def get_mega_mhc_v4_kernel_asc(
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
    sub_m = 8                   # 每个 sub-tile 每 AIV 处理 8 tokens
    m_post = 64                 # 16 tokens * 4 streams
    half_post = 32              # 8 tokens * 4 streams per AIV
    k_post = 96                 # 0..31: res_aiv0, 32..63: res_aiv1, 64..79: x_aiv0, 80..95: x_aiv1
    block_h = 256
    mad_k = 64
    num_mads = block_h // mad_k # 4
    nz_rows = half_m + 1        # 17
    sf_size = hidden // 32
    sf_size_pad = ((sf_size + _VEC - 1) // _VEC) * _VEC
    num_h_blocks = hidden // block_h
    rms_group_size = mhc * hidden

    assert hidden % 256 == 0, f'hidden 须为 256 的倍数，当前为 {hidden}'

    num_tokens = T.dynamic('num_tokens')
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # -------------------------------------------------------------------------
    # @T.macro 0: 构造 2-split BF16 hc_post 系数矩阵 (仅在 chunk prologue 执行 1 次!)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_build_post_coeff_macro(
        comb_ub, post_ub, comb_hi, comb_lo, post_hi, post_lo, a_post_f32_view
    ):
        # Zero a_post_ub (2 * 32 * 96 bf16 = 3072 fp32 = 48 * 64)
        vz = S.vdup(T.float32(0.0), T.float32)
        for idx in T.serial(48):
            S.vsts(a_post_f32_view[idx * 64], vz)

        comb_flat = T.view(comb_ub, shape=(128,), dtype=T.float32)
        comb_hi_f = T.view(comb_hi, shape=(128,), dtype=T.bfloat16)
        comb_lo_f = T.view(comb_lo, shape=(128,), dtype=T.bfloat16)
        for idx in T.serial(2):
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

    # -------------------------------------------------------------------------
    # @T.macro 1: 极轻量 AIV Pass 1 (hc_pre + BF16 转换 + sqr_sum + NZ pack, <= 10 VRs)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_pre_and_pack_sub_macro(
        new_res_f32_buf,
        new_res_bf16_buf,
        x_nz_ub,
        norm_tile_buf,
        prev_mix_ub,
        hc_sq_ub,
        stage_idx,
        sub_idx,
        h_blk_idx,
        actual_sub_m,
    ):
        mask32 = S.pset(32)
        zero_f32 = S.vdup(T.float32(0.0), T.float32, mask32)
        one_f32 = S.vdup(T.float32(1.0), T.float32, mask32)
        nz_stride = T.int32((nz_rows << 16) | (8 * nz_rows))
        row_indices = S.vci(T.float32(0), 'float32')
        current_row = S.alloc_local((1,), T.float32)
        current_row[0] = S.vdup(T.float32(sub_idx * sub_m), T.float32, mask32)
        sqr_sums = S.alloc_local((1,), T.float32)
        sqr_sums[0] = zero_f32

        for r_sub in T.serial(sub_m):
            row_nz = sub_idx * sub_m + r_sub
            if r_sub < actual_sub_m:
                prev_v = S.alloc_local((4,), T.float32)
                for m in T.unroll(4, explicit=True):
                    prev_v[m] = S.vld(prev_mix_ub[stage_idx, row_nz, m], dist='BRC_B32')

                row_sq = S.alloc_local((1,), T.float32)
                row_sq[0] = zero_f32
                pre_acc = S.alloc_local((1,), T.float32)

                nz_ptr0 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[0, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr1 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[1, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr2 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[2, row_nz, 0], 'w', 1, block_h), 'float32')
                nz_ptr3 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[3, row_nz, 0], 'w', 1, block_h), 'float32')

                for c in T.serial(block_h // _VEC):
                    col = c * _VEC
                    r0 = S.vld(new_res_f32_buf[r_sub * 4 + 0, col])
                    S.vsts(new_res_bf16_buf[r_sub * 4 + 0, col], S.vcvt(r0, T.bfloat16), dist='PK_B32')
                    nz_ptr0 = S.vsstb(r0, nz_ptr0, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], r0, r0)
                    pre_acc[0] = S.vmul(r0, prev_v[0])

                    r1 = S.vld(new_res_f32_buf[r_sub * 4 + 1, col])
                    S.vsts(new_res_bf16_buf[r_sub * 4 + 1, col], S.vcvt(r1, T.bfloat16), dist='PK_B32')
                    nz_ptr1 = S.vsstb(r1, nz_ptr1, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], r1, r1)
                    S.vmula(pre_acc[0], r1, prev_v[1])

                    r2 = S.vld(new_res_f32_buf[r_sub * 4 + 2, col])
                    S.vsts(new_res_bf16_buf[r_sub * 4 + 2, col], S.vcvt(r2, T.bfloat16), dist='PK_B32')
                    nz_ptr2 = S.vsstb(r2, nz_ptr2, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], r2, r2)
                    S.vmula(pre_acc[0], r2, prev_v[2])

                    r3 = S.vld(new_res_f32_buf[r_sub * 4 + 3, col])
                    S.vsts(new_res_bf16_buf[r_sub * 4 + 3, col], S.vcvt(r3, T.bfloat16), dist='PK_B32')
                    nz_ptr3 = S.vsstb(r3, nz_ptr3, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], r3, r3)
                    S.vmula(pre_acc[0], r3, prev_v[3])

                    S.vsts(norm_tile_buf[r_sub, col], S.vcvt(pre_acc[0], T.bfloat16), dist='PK_B32')

                tile_sq = S.vcadd(row_sq[0], mask32)
                row_sum_bcast = S.vdupv(tile_sq, mask32)
                row_mask = S.vcmp(row_indices, current_row[0], mask32, 'eq')
                sqr_sums[0] = S.vsel(row_sum_bcast, sqr_sums[0], row_mask)
            else:
                for m in T.unroll(4, explicit=True):
                    nz_ptr = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[m, row_nz, 0], 'w', 1, block_h), 'float32')
                    for _ in T.unroll(block_h // _VEC, explicit=True):
                        nz_ptr = S.vsstb(zero_f32, nz_ptr, nz_stride, mask32, update=True)
            current_row[0] = S.vadd(current_row[0], one_f32, mask32)

        if h_blk_idx != 0 or sub_idx != 0:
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
    # @T.macro 4: RMSNorm + FP8 UE8M0 量化 (与 v3 / AscendC 完全同规格!)
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_norm_quant_row_macro(
        norm_in_row_ub, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub
    ):
        sums = S.alloc_local((4,), T.float32)
        for k in T.unroll(4, explicit=True):
            sums[k] = S.vdup(T.float32(0.0), T.float32)
        for tile in T.serial(T.uint16(hidden // 256)):
            col = tile * 256
            v0 = S.vld(norm_in_row_ub[col])
            v1 = S.vld(norm_in_row_ub[col + 128])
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
            x0, x1 = load_f32_pair(norm_in_row_ub[col], norm_in_row_ub[col + 64])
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
    def mega_mhc_v4_kernel(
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
        with T.MixedKernel(num_aic_cores) as (core_id, aiv_id):
            # --- AIV UB (~180 KB << 248 KB) ---
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_bf16_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_fp8_ub = T.alloc_shared((hidden if with_fp8 else 256,), T.float8_e4m3fn)
            sf_scratch_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.float32)
            y_sf_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.uint8)

            new_res_f32_ub_0 = T.alloc_shared((half_post, block_h), T.float32)  # 32 KB (independent sync flag A!)
            new_res_f32_ub_1 = T.alloc_shared((half_post, block_h), T.float32)  # 32 KB (independent sync flag B!)
            new_res_bf16_ub_0 = T.alloc_shared((half_post, block_h), T.bfloat16) # 16 KB
            new_res_bf16_ub_1 = T.alloc_shared((half_post, block_h), T.bfloat16) # 16 KB
            norm_in_row_ub = T.view(new_res_bf16_ub_0, shape=(half_post * block_h,), dtype=T.bfloat16)
            norm_tile_ub_0 = T.alloc_shared((sub_m, block_h), T.bfloat16)       # 4 KB
            norm_tile_ub_1 = T.alloc_shared((sub_m, block_h), T.bfloat16)       # 4 KB
            x_nz_ub = T.alloc_shared((mhc, nz_rows, block_h), T.float32)        # 68 KB (compact NZ, zero ND2NZ!)
            T.annotate_layout({x_nz_ub: make_ascend_compact_nz_layout(x_nz_ub)})

            a_post_ub = T.alloc_shared((2, half_post, k_post), T.bfloat16)     # 12 KB
            a_post_f32_view = T.view(a_post_ub, shape=(half_post * k_post,), dtype=T.float32)
            comb_hi_ub = T.alloc_shared((sub_m, mhc * mhc), T.bfloat16)
            comb_lo_ub = T.alloc_shared((sub_m, mhc * mhc), T.bfloat16)
            post_hi_ub = T.alloc_shared((16, mhc), T.bfloat16)
            post_lo_ub = T.alloc_shared((16, mhc), T.bfloat16)

            out_mul_ub = T.alloc_shared((half_m, block_n), T.float32)          # 2 KB
            post_mix_ub = T.alloc_shared((16, mhc), T.float32)
            comb_mix_ub = T.alloc_shared((sub_m, mhc * mhc), T.float32)
            prev_mix_ub = T.alloc_shared((num_l0c_stages, half_m, mhc), T.float32)

            new_prev_ub = T.alloc_shared((half_m, mhc), T.float32)
            new_post_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_in_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            new_comb_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)

            scale_ub = T.alloc_shared((64,), T.float32)
            base_ub = T.alloc_shared((64,), T.float32)
            hc_sq_ub = T.alloc_shared((num_l0c_stages, 64), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            # --- AIC L1 (~480 KB <= 512 KB) / L0A / L0B / L0C ---
            a_post_l1 = T.alloc_l1((num_l0c_stages, 2, 2, m_post, k_post), T.bfloat16)  # 192 KB
            b_post_l1_0 = T.alloc_l1((k_post, block_h), T.bfloat16)                     # 48 KB (independent sub=0)
            b_post_l1_1 = T.alloc_l1((k_post, block_h), T.bfloat16)                     # 48 KB (independent sub=1)
            x_l1 = T.alloc_l1((block_m, block_h), T.float32)                            # 32 KB (x2 = 64 KB)
            fn_l1 = T.alloc_l1((mhc, block_n, block_h), T.float32)                      # 128 KB

            a_post_l0 = T.alloc_l0a((2, m_post, k_post), T.bfloat16)                    # 24 KB
            b_post_l0 = T.alloc_l0b((k_post, block_h), T.bfloat16)                      # 48 KB
            x_l0 = T.alloc_l0a((block_m, mad_k), T.float32)                             # 8 KB
            fn_l0 = T.alloc_l0b((block_n, mad_k), T.float32)                            # 8 KB
            c_post_l0_0 = T.alloc_l0c((m_post, block_h), T.float32)                     # 64 KB
            c_post_l0_1 = T.alloc_l0c((m_post, block_h), T.float32)                     # 64 KB
            out_mul_l0 = T.alloc_l0c((num_l0c_stages, block_m, block_n), T.float32)     # 16 KB

            T.annotate_buffer_versions(
                {
                    x_l1: 2,
                    x_l0: 2,
                }
            )

            T.set_hf32_mode('nearest_even')

            T.copy(rmsnorm_weight[0:hidden], weight_ub[0:hidden])
            T.copy(mix_scales[0:3], scale_ub[0:3])
            T.copy(mix_bases[0:mhc_mult3], base_ub[0:mhc_mult3])

            num_token_blocks = T.ceildiv(num_tokens, block_m)
            num_tb_per_chunk = num_aic_cores * num_l0c_stages
            num_chunks = T.ceildiv(num_token_blocks, num_tb_per_chunk)

            for chunk_idx in T.Serial(num_chunks):
                tb_base = chunk_idx * num_tb_per_chunk + core_id
                num_valid_stages = T.min(
                    num_l0c_stages,
                    T.max(T.ceildiv(num_token_blocks - tb_base, num_aic_cores), 0),
                )

                # Chunk Prologue: 每 stage / sub 仅构建 1 次 2-split BF16 系数矩阵并直传 AIC L1!
                for st in T.Serial(num_valid_stages):
                    tb = tb_base + st * num_aic_cores
                    aiv_t = tb * block_m + aiv_id * half_m
                    act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)
                    if act_aiv > 0:
                        T.copy(shifted_prev_mix[aiv_t : aiv_t + act_aiv, 0:mhc], prev_mix_ub[st, 0:act_aiv, :])

                    for sub in T.Serial(2):
                        sub_t = aiv_t + sub * sub_m
                        act_sub = T.max(T.min(num_tokens - sub_t, sub_m), 0)
                        if act_sub > 0:
                            T.copy(post_mix[sub_t : sub_t + act_sub, 0:mhc], post_mix_ub[0:act_sub, :])
                            T.copy(comb_mix[sub_t : sub_t + act_sub, 0 : mhc * mhc], comb_mix_ub[0:act_sub, :])

                        with T.SimdVF():
                            mhc_build_post_coeff_macro(
                                comb_mix_ub, post_mix_ub, comb_hi_ub, comb_lo_ub, post_hi_ub, post_lo_ub, a_post_f32_view
                            )

                        for t in T.Serial(act_sub):
                            res_col_base = (aiv_id * sub_m + t) * mhc
                            x_col = 64 + aiv_id * 16 + t
                            for m in T.Serial(mhc):
                                r = t * mhc + m
                                for i in T.Serial(mhc):
                                    a_post_ub[0, r, res_col_base + i] = comb_hi_ub[t, i * mhc + m]
                                    a_post_ub[1, r, res_col_base + i] = comb_lo_ub[t, i * mhc + m]
                                a_post_ub[0, r, x_col] = post_hi_ub[t, m]
                                a_post_ub[1, r, x_col] = post_lo_ub[t, m]

                        T.dual_copy(a_post_ub[0, :, :], a_post_l1[st, sub, 0, :, :])
                        T.dual_copy(a_post_ub[1, :, :], a_post_l1[st, sub, 1, :, :])

                # Main H-block loop
                for h_blk in T.Serial(num_h_blocks):
                    h_off = h_blk * block_h
                    for m_idx in T.Serial(mhc):
                        fn_col = m_idx * hidden + h_off
                        T.copy(fn[0:mhc_mult3, fn_col : fn_col + block_h], fn_l1[m_idx, 0:mhc_mult3, :])

                    # --- 手动软件流水 Prologue: 预取 st=0, sub=0 到 b_post_l1_0 ---
                    if num_valid_stages > 0:
                        aic_t_p0 = tb_base * block_m
                        act0_p0 = T.max(T.min(num_tokens - aic_t_p0, sub_m), 0)
                        act1_p0 = T.max(T.min(num_tokens - (aic_t_p0 + half_m), sub_m), 0)
                        if act0_p0 > 0:
                            T.copy(
                                residual_flat[aic_t_p0 * mhc : (aic_t_p0 + act0_p0) * mhc, h_off : h_off + block_h],
                                b_post_l1_0[0 : act0_p0 * mhc, 0:block_h],
                            )
                            x0_r_p0 = T.Select(h_blk == 0, T.min(num_tokens - aic_t_p0, 16), act0_p0)
                            T.copy(
                                x[aic_t_p0 : aic_t_p0 + x0_r_p0, h_off : h_off + block_h],
                                b_post_l1_0[64 : 64 + x0_r_p0, 0:block_h],
                            )
                        if act1_p0 > 0:
                            T.copy(
                                residual_flat[(aic_t_p0 + half_m) * mhc : (aic_t_p0 + half_m + act1_p0) * mhc, h_off : h_off + block_h],
                                b_post_l1_0[32 : 32 + act1_p0 * mhc, 0:block_h],
                            )
                            x1_r_p0 = T.Select(h_blk == 0, T.min(num_tokens - (aic_t_p0 + half_m), 16), act1_p0)
                            T.copy(
                                x[aic_t_p0 + half_m : aic_t_p0 + half_m + x1_r_p0, h_off : h_off + block_h],
                                b_post_l1_0[80 : 80 + x1_r_p0, 0:block_h],
                            )

                    for st in T.Serial(num_valid_stages):
                        tb = tb_base + st * num_aic_cores
                        aic_t = tb * block_m
                        aiv_t = aic_t + aiv_id * half_m

                        # === 手动软件流水: MTE2(sub=1) 提前发射，与 MTE1+CUBE(sub=0) 100% 重叠! ===
                        aic_t0_1 = aic_t + sub_m
                        aic_t1_1 = aic_t + half_m + sub_m
                        act0_1 = T.max(T.min(num_tokens - aic_t0_1, sub_m), 0)
                        act1_1 = T.max(T.min(num_tokens - aic_t1_1, sub_m), 0)
                        if act0_1 > 0:
                            T.copy(
                                residual_flat[aic_t0_1 * mhc : (aic_t0_1 + act0_1) * mhc, h_off : h_off + block_h],
                                b_post_l1_1[0 : act0_1 * mhc, 0:block_h],
                            )
                            x0_rows_1 = T.Select(h_blk == 0 and st == 0, T.min(num_tokens - aic_t0_1, 16), act0_1)
                            T.copy(
                                x[aic_t0_1 : aic_t0_1 + x0_rows_1, h_off : h_off + block_h],
                                b_post_l1_1[64 : 64 + x0_rows_1, 0:block_h],
                            )
                        if act1_1 > 0:
                            T.copy(
                                residual_flat[aic_t1_1 * mhc : (aic_t1_1 + act1_1) * mhc, h_off : h_off + block_h],
                                b_post_l1_1[32 : 32 + act1_1 * mhc, 0:block_h],
                            )
                            x1_rows_1 = T.Select(h_blk == 0 and st == 0, T.min(num_tokens - aic_t1_1, 16), act1_1)
                            T.copy(
                                x[aic_t1_1 : aic_t1_1 + x1_rows_1, h_off : h_off + block_h],
                                b_post_l1_1[80 : 80 + x1_rows_1, 0:block_h],
                            )

                        # --- Step 1: AIC Cube 1 (sub=0, 读已预取的 b_post_l1_0 -> new_res_f32_ub_0) ---
                        T.copy(b_post_l1_0[:, :], b_post_l0[:, :])
                        T.copy(a_post_l1[st, 0, 0, :, :], a_post_l0[0, :, :])
                        T.gemm(a_post_l0[0, :, :], b_post_l0, c_post_l0_0, clear_accum=True)
                        T.copy(a_post_l1[st, 0, 1, :, :], a_post_l0[1, :, :])
                        T.gemm(a_post_l0[1, :, :], b_post_l0, c_post_l0_0, clear_accum=False)
                        T.dual_copy(c_post_l0_0, new_res_f32_ub_0)

                        # --- 预取下一个 stage (st+1, sub=0) 到 b_post_l1_0，与 sub=1 Cube + AIV + Cube 2 100% 重叠! ---
                        if st + 1 < num_valid_stages:
                            aic_t_n0 = (tb_base + (st + 1) * num_aic_cores) * block_m
                            act0_n0 = T.max(T.min(num_tokens - aic_t_n0, sub_m), 0)
                            act1_n0 = T.max(T.min(num_tokens - (aic_t_n0 + half_m), sub_m), 0)
                            if act0_n0 > 0:
                                T.copy(
                                    residual_flat[aic_t_n0 * mhc : (aic_t_n0 + act0_n0) * mhc, h_off : h_off + block_h],
                                    b_post_l1_0[0 : act0_n0 * mhc, 0:block_h],
                                )
                                T.copy(
                                    x[aic_t_n0 : aic_t_n0 + act0_n0, h_off : h_off + block_h],
                                    b_post_l1_0[64 : 64 + act0_n0, 0:block_h],
                                )
                            if act1_n0 > 0:
                                T.copy(
                                    residual_flat[(aic_t_n0 + half_m) * mhc : (aic_t_n0 + half_m + act1_n0) * mhc, h_off : h_off + block_h],
                                    b_post_l1_0[32 : 32 + act1_n0 * mhc, 0:block_h],
                                )
                                T.copy(
                                    x[aic_t_n0 + half_m : aic_t_n0 + half_m + act1_n0, h_off : h_off + block_h],
                                    b_post_l1_0[80 : 80 + act1_n0, 0:block_h],
                                )

                        # --- Step 2: AIC Cube 1 (sub=1 -> new_res_f32_ub_1) || AIV SimdVF+MTE3 (sub=0) 100% 并行! ---
                        T.copy(b_post_l1_1[:, :], b_post_l0[:, :])
                        T.copy(a_post_l1[st, 1, 0, :, :], a_post_l0[0, :, :])
                        T.gemm(a_post_l0[0, :, :], b_post_l0, c_post_l0_1, clear_accum=True)
                        T.copy(a_post_l1[st, 1, 1, :, :], a_post_l0[1, :, :])
                        T.gemm(a_post_l0[1, :, :], b_post_l0, c_post_l0_1, clear_accum=False)
                        T.dual_copy(c_post_l0_1, new_res_f32_ub_1)

                        # AIV sub=0 (runs concurrently with AIC sub=1!)
                        act_sub_0 = T.max(T.min(num_tokens - aiv_t, sub_m), 0)
                        with T.SimdVF():
                            mhc_pre_and_pack_sub_macro(
                                new_res_f32_ub_0,
                                new_res_bf16_ub_0,
                                x_nz_ub,
                                norm_tile_ub_0,
                                prev_mix_ub,
                                hc_sq_ub,
                                st,
                                0,
                                h_blk,
                                act_sub_0,
                            )
                        if act_sub_0 > 0:
                            T.copy(
                                new_res_bf16_ub_0[0 : act_sub_0 * mhc, :],
                                new_residual_flat[aiv_t * mhc : (aiv_t + act_sub_0) * mhc, h_off : h_off + block_h],
                            )
                            T.copy(
                                norm_tile_ub_0[0:act_sub_0, :],
                                y_bf16[aiv_t : aiv_t + act_sub_0, h_off : h_off + block_h],
                            )

                        # --- Step 3: AIV sub=1 -> 立即发 x_nz_ub 解锁 AIC Cube 2, 再并发写 GM! ---
                        sub_t_1 = aiv_t + sub_m
                        act_sub_1 = T.max(T.min(num_tokens - sub_t_1, sub_m), 0)
                        with T.SimdVF():
                            mhc_pre_and_pack_sub_macro(
                                new_res_f32_ub_1,
                                new_res_bf16_ub_1,
                                x_nz_ub,
                                norm_tile_ub_1,
                                prev_mix_ub,
                                hc_sq_ub,
                                st,
                                1,
                                h_blk,
                                act_sub_1,
                            )

                        # 先发 x_nz_ub -> x_l1 解锁 AIC Cube 2 (Prenorm GEMM) 与下一 stage 的 Cube 1!
                        for m_idx in T.Serial(mhc):
                            T.dual_copy(x_nz_ub[m_idx, 0:half_m, 0:block_h], x_l1[0:block_m, 0:block_h])
                            for hm in T.Serial(num_mads):
                                T.copy(fn_l1[m_idx, 0:mhc_mult3, hm * mad_k : (hm + 1) * mad_k], fn_l0[0:mhc_mult3, :])
                                T.copy(x_l1[0:block_m, hm * mad_k : (hm + 1) * mad_k], x_l0[0:block_m, :])
                                T.gemm(
                                    x_l0[0:block_m, :],
                                    fn_l0[0:mhc_mult3, :],
                                    out_mul_l0[st, 0:block_m, 0:mhc_mult3],
                                    transpose_B=True,
                                    clear_accum=(h_blk == 0 and m_idx == 0 and hm == 0),
                                    unit_flag_ctrl=T.Select(
                                        h_blk == num_h_blocks - 1 and m_idx == mhc - 1 and hm == num_mads - 1,
                                        3,
                                        2,
                                    ),
                                )

                        if act_sub_1 > 0:
                            T.copy(
                                new_res_bf16_ub_1[0 : act_sub_1 * mhc, :],
                                new_residual_flat[sub_t_1 * mhc : (sub_t_1 + act_sub_1) * mhc, h_off : h_off + block_h],
                            )
                            T.copy(
                                norm_tile_ub_1[0:act_sub_1, :],
                                y_bf16[sub_t_1 : sub_t_1 + act_sub_1, h_off : h_off + block_h],
                            )

                # Chunk Epilogue
                for st in T.Serial(num_valid_stages):
                    tb = tb_base + st * num_aic_cores
                    aiv_t = tb * block_m + aiv_id * half_m
                    act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)

                    T.dual_copy(out_mul_l0[st, :, 0:mhc_mult3], out_mul_ub[:, 0:mhc_mult3], unit_flag_ctrl=3)

                    if act_aiv > 0:
                        with T.SimdVF():
                            mhc_rms_and_split_macro(
                                out_mul_ub,
                                hc_sq_ub,
                                st,
                                scale_ub,
                                base_ub,
                                new_prev_ub,
                                new_post_ub,
                                comb_in_ub,
                                act_aiv,
                            )
                        with T.SimdVF():
                            mhc_sinkhorn_16_macro(comb_in_ub, new_comb_ub)

                        T.copy(new_prev_ub[0:act_aiv, :], new_prev_mix[aiv_t : aiv_t + act_aiv, 0:mhc])
                        T.copy(new_post_ub[0:act_aiv, :], new_post_mix[aiv_t : aiv_t + act_aiv, 0:mhc])
                        T.copy(new_comb_ub[0:act_aiv, :], new_comb_mix[aiv_t : aiv_t + act_aiv, 0 : mhc * mhc])

                        for row in T.Serial(act_aiv):
                            tok = aiv_t + row
                            T.copy(y_bf16[tok, 0:hidden], norm_in_row_ub[0:hidden])
                            with T.SimdVF():
                                mhc_norm_quant_row_macro(
                                    norm_in_row_ub,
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

    return mega_mhc_v4_kernel
