"""单大核 AIC+AIV 高性能流水融合版 TileLang Mega mHC (v3 — 借鉴 AscendC mega_mhc.hpp 调度策略)。

基于 `msprof op` (`PipeUtilization.csv` & `Memory.csv`) 对 v1/v2 的精准瓶颈定位，v3 引入 4 项核心架构重构：
  1. **Chunk 级 L0C 复用（`block_m=32, half_m=16, num_l0c_stages=4`）**：
     每个 AIC 核每轮处理 4 个 token_block（128 tokens，全芯片 36 核一次覆盖 4608 tokens），
     将 `fn` (2.75 MB) 读回次数从每核 8 次降至 **1 次**（`aic_mte2_time` 预计从 `236 us -> ~30 us`）；
  2. **借鉴 AscendC `mega_mhc.hpp` 的 L2 常驻 `y_bf16` 暂存**：
     Pass 1 将 `norm_in` 写出至 `y_bf16`（4K 仅 58.7 MB / 8K 仅 117.4 MB，完全落在 128 MB L2 内），
     释放 112 KB UB，使 `half_m` 翻倍至 16 并腾出双缓冲空间；同时 `new_residual`（235–470 MB）仍
     100% 片上 `UB -> L1 (T.dual_copy)` 直传 AIC，彻底消除 GM 重读；
  3. **消除 `PIPE_V` 标量停顿（根治 v1/v2 `aiv_vec_time = 809 us` 瓶颈）**：
     将 `post_mix`/`prev_mix`/`comb_mix` 加载全部改为纯 `PIPE_V` `S.vld(..., dist='BRC_B32')`，
     彻底消除 1792 次 `PIPE_S -> PIPE_V` 跨管线停顿；
  4. **手动 2-stage Ping-Pong 双缓冲（`T.annotate_manual_multi_buffer`）**：
     即使 Z3 调度器退化，仍通过显式 `stage = iter & 1` 双缓冲环保证 `MTE2 / PIPE_V / MTE3 / AIC` 重叠。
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
def get_mega_mhc_v3_kernel_asc(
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
    block_m = 32
    half_m = 16
    block_h = 256
    mad_k = 64
    num_mads = block_h // mad_k
    nz_rows = half_m + 1  # 17
    num_l0c_stages = 4    # 4 * 32 = 128 tokens/core/chunk -> 4608 tokens/chip/chunk!
    sf_size = hidden // 32
    sf_size_pad = ((sf_size + _VEC - 1) // _VEC) * _VEC
    num_h_blocks = hidden // block_h
    rms_group_size = mhc * hidden

    assert hidden % 256 == 0, f'hidden 须为 256 的倍数，当前为 {hidden}'

    num_tokens = T.dynamic('num_tokens')
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # -------------------------------------------------------------------------
    # @T.macro 1: hc_post + shifted hc_pre + hc_sqr_sum + Cube NZ 打包（纯 PIPE_V）
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_post_pre_pack_macro(
        x_ub,
        res_ub,
        pp_id,
        new_res_ub,
        x_nz_ub,
        norm_tile_ub,
        post_mix_ub,
        comb_mix_ub,
        prev_mix_ub,
        hc_sq_ub,
        stage_idx,
        h_blk_idx,
        actual_aiv_m,
    ):
        """零寄存器溢出双阶段 SimdVF（严格 <= 29 VRs，彻底消除 32-VR 寄存器溢出与 RAW 停顿）：
          - Phase A (hc_post): 仅常驻 post_v[4] + comb_v[16] + r_in[4] + out_reg[4] = 28 VRs，4 路交错无 RAW 停顿；
          - Phase B (pre + sqr_sum + Cube NZ 打包): 仅常驻 prev_v[4] + 少量累加器 <= 14 VRs，128-BF16 双宽解包！
        """
        # ---------------- Phase A: hc_post (<= 29 VRs, zero spill!) ----------------
        for row in T.serial(half_m):
            if row < actual_aiv_m:
                post_v = S.alloc_local((4,), T.float32)
                comb_v = S.alloc_local((16,), T.float32)
                for m in T.unroll(4, explicit=True):
                    post_v[m] = S.vld(post_mix_ub[stage_idx, row, m], dist='BRC_B32')
                for idx in T.unroll(16, explicit=True):
                    comb_v[idx] = S.vld(comb_mix_ub[stage_idx, row, idx], dist='BRC_B32')

                r_in = S.alloc_local((4,), T.float32)
                out_reg = S.alloc_local((4,), T.float32)
                for c in T.serial(block_h // _VEC):
                    x_f32 = S.vcvt(S.vld(x_ub[pp_id, row, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
                    for i in T.unroll(4, explicit=True):
                        r_in[i] = S.vcvt(S.vld(res_ub[pp_id, row, i, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
                    for m in T.unroll(4, explicit=True):
                        out_reg[m] = S.vmul(x_f32, post_v[m])
                    for i in T.unroll(4, explicit=True):
                        for m in T.unroll(4, explicit=True):
                            S.vmula(out_reg[m], r_in[i], comb_v[i * 4 + m])
                    for m in T.unroll(4, explicit=True):
                        S.vsts(new_res_ub[m, row, c * _VEC], S.vcvt(out_reg[m], T.bfloat16), dist='PK_B32')

        S.mem_bar('VST_VLD')

        # ---------------- Phase B: shifted hc_pre + hc_sqr_sum + Cube NZ pack (<= 14 VRs!) ----------------
        bf16_mask = S.pset(16)
        mask32 = S.pset(32)
        nz_stride = T.int32((nz_rows << 16) | (8 * nz_rows))
        zero_bf16 = S.vdup(T.bfloat16(0), 'bfloat16', bf16_mask)
        zero_f32 = S.vdup(T.float32(0.0), T.float32, mask32)
        row_indices = S.vci(T.float32(0), 'float32')
        current_row = S.alloc_local((1,), T.float32)
        current_row[0] = S.vdup(T.float32(0), 'float32', mask32)
        one_f32 = S.vdup(T.float32(1), 'float32', mask32)
        sqr_sums = S.alloc_local((1,), T.float32)
        sqr_sums[0] = S.vdup(T.float32(0), 'float32', mask32)

        for row in T.serial(half_m):
            if row < actual_aiv_m:
                prev_v = S.alloc_local((4,), T.float32)
                for m in T.unroll(4, explicit=True):
                    prev_v[m] = S.vld(prev_mix_ub[stage_idx, row, m], dist='BRC_B32')
                row_sq = S.alloc_local((2,), T.float32)
                row_sq[0] = S.vdup(0.0, T.float32)
                row_sq[1] = S.vdup(0.0, T.float32)
                pre_lo = S.alloc_local((1,), T.float32)
                pre_hi = S.alloc_local((1,), T.float32)

                nz_ptr0 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[0, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr1 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[1, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr2 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[2, row, 0], 'w', 1, block_h), 'float32')
                nz_ptr3 = S.make_ubuf_ptr(T.access_ptr(x_nz_ub[3, row, 0], 'w', 1, block_h), 'float32')

                # 每次 128 个 BF16（vintlv 双宽解包 -> lo 64 + hi 64，与 hc_prenorm.py 同速！）
                for p in T.serial(block_h // 128):
                    col = p * 128
                    # m = 0
                    pk0 = S.vld(new_res_ub[0, row, col])
                    lo0_b, hi0_b = S.vintlv(zero_bf16, pk0)
                    lo0, hi0 = T.reinterpret(lo0_b, 'float32x64'), T.reinterpret(hi0_b, 'float32x64')
                    nz_ptr0 = S.vsstb(lo0, nz_ptr0, nz_stride, mask32, update=True)
                    nz_ptr0 = S.vsstb(hi0, nz_ptr0, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo0, lo0)
                    S.vmula(row_sq[1], hi0, hi0)
                    pre_lo[0] = S.vmul(lo0, prev_v[0])
                    pre_hi[0] = S.vmul(hi0, prev_v[0])

                    # m = 1
                    pk1 = S.vld(new_res_ub[1, row, col])
                    lo1_b, hi1_b = S.vintlv(zero_bf16, pk1)
                    lo1, hi1 = T.reinterpret(lo1_b, 'float32x64'), T.reinterpret(hi1_b, 'float32x64')
                    nz_ptr1 = S.vsstb(lo1, nz_ptr1, nz_stride, mask32, update=True)
                    nz_ptr1 = S.vsstb(hi1, nz_ptr1, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo1, lo1)
                    S.vmula(row_sq[1], hi1, hi1)
                    S.vmula(pre_lo[0], lo1, prev_v[1])
                    S.vmula(pre_hi[0], hi1, prev_v[1])

                    # m = 2
                    pk2 = S.vld(new_res_ub[2, row, col])
                    lo2_b, hi2_b = S.vintlv(zero_bf16, pk2)
                    lo2, hi2 = T.reinterpret(lo2_b, 'float32x64'), T.reinterpret(hi2_b, 'float32x64')
                    nz_ptr2 = S.vsstb(lo2, nz_ptr2, nz_stride, mask32, update=True)
                    nz_ptr2 = S.vsstb(hi2, nz_ptr2, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo2, lo2)
                    S.vmula(row_sq[1], hi2, hi2)
                    S.vmula(pre_lo[0], lo2, prev_v[2])
                    S.vmula(pre_hi[0], hi2, prev_v[2])

                    # m = 3
                    pk3 = S.vld(new_res_ub[3, row, col])
                    lo3_b, hi3_b = S.vintlv(zero_bf16, pk3)
                    lo3, hi3 = T.reinterpret(lo3_b, 'float32x64'), T.reinterpret(hi3_b, 'float32x64')
                    nz_ptr3 = S.vsstb(lo3, nz_ptr3, nz_stride, mask32, update=True)
                    nz_ptr3 = S.vsstb(hi3, nz_ptr3, nz_stride, mask32, update=True)
                    S.vmula(row_sq[0], lo3, lo3)
                    S.vmula(row_sq[1], hi3, hi3)
                    S.vmula(pre_lo[0], lo3, prev_v[3])
                    S.vmula(pre_hi[0], hi3, prev_v[3])

                    S.vsts(norm_tile_ub[row, col], S.vcvt(pre_lo[0], T.bfloat16), dist='PK_B32')
                    S.vsts(norm_tile_ub[row, col + 64], S.vcvt(pre_hi[0], T.bfloat16), dist='PK_B32')

                tile_sq = S.vcadd(S.vadd(row_sq[0], row_sq[1]), mask32)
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
            prev_sq = S.vld(hc_sq_ub[stage_idx, 0])
            sqr_sums[0] = S.vadd(sqr_sums[0], prev_sq, mask32)
        S.vsts(hc_sq_ub[stage_idx, 0], sqr_sums[0], mask32)

    # -------------------------------------------------------------------------
    # @T.macro 2: HC RMSNorm + 24 维切分 + scale/base/sigmoid（支持 half_m=16）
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
        # 16 rows * 4 = 64 floats -> 1 个完整 64-lane VR 一次写出!
        S.vsts(new_prev_ub[0, 0], prev_pack[0], mask)
        S.vsts(new_post_ub[0, 0], post_pack[0], mask)

    def _sh_row_max(x, idx1, idx2, mask2):
        m1 = S.vmax(x, S.vselr(x, idx1), mask2)
        return S.vmax(m1, S.vselr(m1, idx2), mask2)

    def _sh_row_sum(x, idx1, idx2, mask2):
        s1 = S.vadd(x, S.vselr(x, idx1), mask2)
        return S.vadd(s1, S.vselr(s1, idx2), mask2)

    # -------------------------------------------------------------------------
    # @T.macro 3: 20 轮 Sinkhorn（4 个 VR 一次并行处理全部 16 个 token！）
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
            m = S.vadds(S.vdiv(m, _sh_row_sum(m, idx1, idx2, mask2), mask2), T.float32(sinkhorn_eps), mask2)
            tr = S.vselr(m, t_idx)
            tr = S.vdiv(tr, S.vadds(_sh_row_sum(tr, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
            cur[k] = S.vselr(tr, t_idx)

        for _ in T.serial(sinkhorn_repeat - 1):
            for k in T.unroll(4, explicit=True):
                cur[k] = S.vdiv(cur[k], S.vadds(_sh_row_sum(cur[k], idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
                tr = S.vselr(cur[k], t_idx)
                tr = S.vdiv(tr, S.vadds(_sh_row_sum(tr, idx1, idx2, mask2), T.float32(sinkhorn_eps), mask2), mask2)
                cur[k] = S.vselr(tr, t_idx)

        for k in T.unroll(4, explicit=True):
            S.vsts(comb_out_ub[k * 4, 0], cur[k], mask2, 'NORM_B32')

    # -------------------------------------------------------------------------
    # @T.macro 4: 单行 RMSNorm + 可选 FP8 E4M3 量化
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_norm_quant_row_macro(
        norm_in_row_ub, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub
    ):
        sums = S.alloc_local((4,), T.float32)
        for i in T.unroll(4, explicit=True):
            sums[i] = S.vdup(0.0, T.float32)
        for pair_blk in T.serial(T.uint16(hidden // 256)):
            col0 = pair_blk * 256
            v0 = S.vld(norm_in_row_ub[col0])
            v1 = S.vld(norm_in_row_ub[col0 + 128])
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
    def mega_mhc_v3_kernel(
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
            # --- AIV UB 分配（合计 ~212 KB <= 248 KB；norm_in 走 L2 常驻 y_bf16！）---
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)         # 14 KB
            # norm_in_row_ub 仅在 Epilogue 使用，复用 Pass 1 结束后空闲的 new_res_ub (32 KB) 节省 14 KB UB
            y_bf16_ub = T.alloc_shared((hidden,), T.bfloat16)         # 14 KB
            y_fp8_ub = T.alloc_shared((hidden if with_fp8 else 256,), T.float8_e4m3fn)  # 7 KB
            sf_scratch_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.float32)
            y_sf_ub = T.alloc_shared((sf_size_pad if with_fp8 else 64,), T.uint8)

            x_ub = T.alloc_shared((2, half_m, block_h), T.bfloat16)         # 16 KB (2-stage manual ping-pong)
            res_ub = T.alloc_shared((2, half_m, mhc, block_h), T.bfloat16)  # 64 KB (2-stage manual ping-pong)
            T.annotate_manual_multi_buffer({x_ub: 2, res_ub: 2})
            new_res_ub = T.alloc_shared((mhc, half_m, block_h), T.bfloat16) # 32 KB
            norm_in_row_ub = T.view(new_res_ub, shape=(mhc * half_m * block_h,), dtype=T.bfloat16)
            norm_tile_ub = T.alloc_shared((half_m, block_h), T.bfloat16)    # 8 KB
            x_nz_ub = T.alloc_shared((mhc, nz_rows, block_h), T.float32)    # 68 KB
            T.annotate_layout({x_nz_ub: make_ascend_compact_nz_layout(x_nz_ub)})

            out_mul_ub = T.alloc_shared((half_m, block_n), T.float32)       # 2 KB
            post_mix_ub = T.alloc_shared((num_l0c_stages, half_m, mhc), T.float32)
            prev_mix_ub = T.alloc_shared((num_l0c_stages, half_m, mhc), T.float32)
            comb_mix_ub = T.alloc_shared((num_l0c_stages, half_m, mhc * mhc), T.float32)
            new_prev_ub = T.alloc_shared((half_m, mhc), T.float32)
            new_post_ub = T.alloc_shared((half_m, mhc), T.float32)
            comb_in_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)
            new_comb_ub = T.alloc_shared((half_m, mhc * mhc), T.float32)

            scale_ub = T.alloc_shared((64,), T.float32)
            base_ub = T.alloc_shared((64,), T.float32)
            hc_sq_ub = T.alloc_shared((num_l0c_stages, 64), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            # --- AIC L1 / L0 分配（num_l0c_stages=4 复用 fn！）---
            x_l1 = T.alloc_l1((block_m, block_h), T.float32)
            fn_l1 = T.alloc_l1((mhc, block_n, block_h), T.float32)
            x_l0 = T.alloc_l0a((block_m, mad_k), T.float32)
            fn_l0 = T.alloc_l0b((num_mads, block_n, mad_k), T.float32)
            out_mul_l0 = T.alloc_l0c((num_l0c_stages, block_m, block_n), T.float32)

            T.annotate_buffer_versions(
                {
                    x_l1: 4,
                    fn_l1: 2,
                    x_l0: 2,
                    fn_l0: 2,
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

                # 预加载本 chunk 所有 stage 的每-token 混合系数（每 chunk 仅加载 1 次！）
                for st in T.Serial(num_valid_stages):
                    tb = tb_base + st * num_aic_cores
                    aiv_t = tb * block_m + aiv_id * half_m
                    act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)
                    if act_aiv > 0:
                        T.copy(post_mix[aiv_t : aiv_t + act_aiv, 0:mhc], post_mix_ub[st, 0:act_aiv, :])
                        T.copy(shifted_prev_mix[aiv_t : aiv_t + act_aiv, 0:mhc], prev_mix_ub[st, 0:act_aiv, :])
                        T.copy(comb_mix[aiv_t : aiv_t + act_aiv, 0 : mhc * mhc], comb_mix_ub[st, 0:act_aiv, :])

                # H 维外循环：每个 h_blk 的 4 路 fn 权重仅加载 1 次，复用于全部 num_valid_stages 个 token_block！
                for h_blk in T.Serial(num_h_blocks):
                    h_off = h_blk * block_h

                    # AIC 一次加载当前 h_blk 的全部 4 路 fn 到 L1（每 chunk 仅读 1 次 fn！）
                    for m_idx in T.Serial(mhc):
                        fn_col = m_idx * hidden + h_off
                        T.copy(fn[0:mhc_mult3, fn_col : fn_col + block_h], fn_l1[m_idx, 0:mhc_mult3, :])

                    for st in T.Serial(num_valid_stages):
                        tb = tb_base + st * num_aic_cores
                        aiv_t = tb * block_m + aiv_id * half_m
                        act_aiv = T.max(T.min(num_tokens - aiv_t, half_m), 0)
                        pp = st & 1
                        if act_aiv > 0:
                            T.copy(x[aiv_t : aiv_t + act_aiv, h_off : h_off + block_h], x_ub[pp, 0:act_aiv, :])
                            for j in T.Serial(mhc):
                                T.copy(residual[aiv_t : aiv_t + act_aiv, j, h_off : h_off + block_h], res_ub[pp, 0:act_aiv, j, :])

                        with T.SimdVF():
                            mhc_post_pre_pack_macro(
                                x_ub,
                                res_ub,
                                pp,
                                new_res_ub,
                                x_nz_ub,
                                norm_tile_ub,
                                post_mix_ub,
                                comb_mix_ub,
                                prev_mix_ub,
                                hc_sq_ub,
                                st,
                                h_blk,
                                act_aiv,
                            )

                        # 将 norm_in tile 写出至 L2 常驻的 y_bf16（释放 112 KB UB！）
                        if act_aiv > 0:
                            T.copy(norm_tile_ub[0:act_aiv, :], y_bf16[aiv_t : aiv_t + act_aiv, h_off : h_off + block_h])

                        # 4 路残差流写回 GM + 片上直传 AIC 做 Prenorm GEMM
                        for m_idx in T.Serial(mhc):
                            for hm in T.Serial(num_mads):
                                T.copy(fn_l1[m_idx, 0:mhc_mult3, hm * mad_k : (hm + 1) * mad_k], fn_l0[hm, 0:mhc_mult3, :])

                            if act_aiv > 0:
                                T.copy(
                                    new_res_ub[m_idx, 0:act_aiv, :],
                                    new_residual[aiv_t : aiv_t + act_aiv, m_idx, h_off : h_off + block_h],
                                )

                            T.dual_copy(x_nz_ub[m_idx, 0:half_m, 0:block_h], x_l1[0:block_m, 0:block_h])

                            for hm in T.Serial(num_mads):
                                T.copy(x_l1[0:block_m, hm * mad_k : (hm + 1) * mad_k], x_l0[0:block_m, :])
                                T.gemm(
                                    x_l0[0:block_m, :],
                                    fn_l0[hm, 0:mhc_mult3, :],
                                    out_mul_l0[st, 0:block_m, 0:mhc_mult3],
                                    transpose_B=True,
                                    clear_accum=(h_blk == 0 and m_idx == 0 and hm == 0),
                                    unit_flag_ctrl=T.Select(
                                        h_blk == num_h_blocks - 1 and m_idx == mhc - 1 and hm == num_mads - 1,
                                        3,
                                        2,
                                    ),
                                )

                # Epilogue: 对本 chunk 的每个 stage 依次执行 Mix Epilogue + L2-hit RMSNorm/FP8 Quant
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

                        # 从 L2 常驻的 y_bf16 读回 norm_in，执行 RMSNorm + FP8 Quant 并写回最终结果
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

    return mega_mhc_v3_kernel
