"""2-Kernel Modular Fused Ascend 950 TileLang Implementation for Shifted Mega mHC.

Architecture (designed for both high performance and easy algorithm customization):
  - Kernel A (`get_mhc_post_pre_norm_quant_fused_kernel_asc`, single AIV kernel):
      Fuses `hc_post` + `hc_pre(shifted)` + `hc_sqr_sum` + `RMSNorm` + optional `FP8 E4M3 Quant`.
      Internal algorithm logic is encapsulated in 3 independent `@T.macro` blocks:
        1. `mhc_post_tile_macro`       -- Modify here to change hc_post residual mixing / activation.
        2. `mhc_pre_apply_tile_macro`  -- Modify here to change hc_pre stream collapsing / HC norm stats.
        3. `mhc_norm_quant_tile_macro` -- Modify here to change RMSNorm / FP8 quantization.

  - Kernel B (`get_mhc_shifted_mix_epilogue_kernel_asc`, single AIV kernel paired with Prenorm GEMM):
      Fuses `reduce_partials_and_rmsnorm` + `pre_split_mixes` + `20-iter Sinkhorn` into 1 AIV kernel.
      Internal algorithm logic is encapsulated in 3 independent `@T.macro` blocks:
        1. `mhc_reduce_rms_macro`      -- Modify here to change split-K reduction or HC RMS normalization.
        2. `mhc_split_mixes_macro`     -- Modify here to change pre/post/comb scaling, bias, or activation.
        3. `mhc_sinkhorn_macro`        -- Modify here to change Sinkhorn iterations or doubly-stochastic projection.
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from kernel import (
    align,
    get_cast_output_config,
    get_sf_and_inv_simd,
    load_f32_pair,
    make_rstd_impl,
    store_pair,
)

_VEC = 64


def _u32_index(index_i32):
    return T.reinterpret(index_i32, 'uint32x64')


def _row_reduce(mat, mask_lo, mask_hi, bcast_idx2):
    return S.vsel(S.vselr(S.vcgadd(mat, mask_lo), bcast_idx2), S.vselr(S.vcgadd(mat, mask_hi), bcast_idx2), mask_lo)


def _row_max(mat, mask_lo, mask_hi, bcast_idx2):
    return S.vsel(S.vselr(S.vcgmax(mat, mask_lo), bcast_idx2), S.vselr(S.vcgmax(mat, mask_hi), bcast_idx2), mask_lo)


# =============================================================================
# Kernel A: Fused AIV Kernel (Post + PreApply + HC SqrSum + RMSNorm + FP8 Quant)
# =============================================================================

@tilelang.jit
def get_mhc_post_pre_norm_quant_fused_kernel_asc(
    hidden: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    with_bf16: bool,
    with_fp8: bool,
    h_blk: int,
    num_vec_cores: int,
):
    """Build fused Kernel A for a given `hidden` and output mode (`with_bf16`, `with_fp8`)."""
    assert hidden > 0 and hidden % 1024 == 0
    assert h_blk % 64 == 0 and hidden % h_blk == 0
    assert with_bf16 or with_fp8

    mhc = 4
    num_tokens = T.dynamic('num_tokens')
    num_h_tiles = hidden // h_blk
    chunks_per_tile = h_blk // _VEC
    sf_size = align(hidden // 32, 64)
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # @T.macro 1: hc_post (Modify here to change post-residual mixing / activation)
    @T.macro
    def mhc_post_tile_macro(res_ub, x_ub, new_res_ub, post_mix, comb_mix):
        for c in T.serial(chunks_per_tile):
            x_f32 = S.vcvt(S.vld(x_ub[c * _VEC], dist='UNPK_B16'), T.float32, part=0)
            res = S.alloc_local((4,), T.float32)
            for i in T.unroll(4, explicit=True):
                res[i] = S.vcvt(S.vld(res_ub[i, c * _VEC], dist='UNPK_B16'), T.float32, part=0)

            out_reg = S.alloc_local((4,), T.float32)
            for r in T.unroll(4, explicit=True):
                out_reg[r] = S.vmul(x_f32, post_mix[r])
            for i in T.unroll(4, explicit=True):
                for r in T.unroll(4, explicit=True):
                    S.vmula(out_reg[r], res[i], comb_mix[i * 4 + r])
            for r in T.unroll(4, explicit=True):
                S.vsts(new_res_ub[r, c * _VEC], S.vcvt(out_reg[r], T.bfloat16), dist='PK_B32')

    # @T.macro 2: hc_pre (shifted) + HC square-sum accumulation
    @T.macro
    def mhc_pre_apply_tile_macro(new_res_ub, prev_mix, norm_in_ub, h_off, hc_sq_acc):
        acc = S.alloc_local((1,), T.float32)
        for c in T.serial(chunks_per_tile):
            nr0 = S.vcvt(S.vld(new_res_ub[0, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
            S.vmula(hc_sq_acc[0], nr0, nr0)
            acc[0] = S.vmul(nr0, prev_mix[0])
            for r in T.unroll(1, 4, explicit=True):
                nr_r = S.vcvt(S.vld(new_res_ub[r, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
                S.vmula(hc_sq_acc[0], nr_r, nr_r)
                S.vmula(acc[0], nr_r, prev_mix[r])
            S.vsts(norm_in_ub[h_off + c * _VEC], S.vcvt(acc[0], T.bfloat16), dist='PK_B32')

    # @T.macro 3: RMSNorm + optional FP8 E4M3 per-32-channel quantization
    @T.macro
    def mhc_norm_quant_tile_macro(norm_in_ub, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub):
        sums = S.alloc_local((4,), T.float32)
        for i in T.unroll(4, explicit=True):
            sums[i] = S.vdup(0.0, T.float32)
        for pair_blk in T.serial(T.uint16(hidden // 256)):
            col0 = pair_blk * 256
            v0 = S.vld(norm_in_ub[col0])
            v1 = S.vld(norm_in_ub[col0 + 128])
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
            x0, x1 = load_f32_pair(norm_in_ub[col], norm_in_ub[col + 64])
            y0, y1 = S.vmul(S.vmul(x0, inv_rms), w0), S.vmul(S.vmul(x1, inv_rms), w1)
            store_pair(y_bf16_ub[col], y_bf16_ub[col + 64], y0, y1)

        if with_fp8:
            S.mem_bar('VST_VLD')
            inverse_scales = T.Tensor((sf_size,), T.bfloat16, sf_scratch_ub.data)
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
            for group_tile in T.serial(T.uint16(sf_size // _VEC)):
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

    @T.prim_func
    def mhc_post_pre_norm_quant_kernel(
        x: T.Tensor[(num_tokens, hidden), T.bfloat16],
        residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16],
        post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        comb_mix: T.Tensor[(num_tokens, mhc, mhc), T.float32],
        shifted_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        rmsnorm_weight: T.Tensor[(hidden,), T.bfloat16],
        new_residual: T.Tensor[(num_tokens, mhc, hidden), T.bfloat16],
        hc_sqr_sum: T.Tensor[(num_tokens,), T.float32],
        y_bf16: T.Tensor[(num_tokens, hidden), T.bfloat16],
        y_fp8: T.Tensor[(num_tokens, hidden), T.float8_e4m3fn],
        y_sf: T.Tensor[(num_tokens, hidden // 32), T.uint8],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)
            T.copy(rmsnorm_weight[0], weight_ub)

            comb_ub = T.alloc_shared((mhc, mhc), T.float32)
            post_ub = T.alloc_shared((8,), T.float32)
            prev_ub = T.alloc_shared((8,), T.float32)
            hc_sq_out_ub = T.alloc_shared((8,), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            res_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
            x_ub = T.alloc_shared((h_blk,), T.bfloat16)
            new_res_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)

            norm_in_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_bf16_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_fp8_ub = T.alloc_shared((hidden,), T.float8_e4m3fn)
            sf_scratch_ub = T.alloc_shared((sf_size,), T.float32)
            y_sf_ub = T.alloc_shared((sf_size,), T.uint8)

            T.annotate_buffer_versions({res_ub: 2, x_ub: 2, new_res_ub: 2})

            for tok in T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1):
                T.copy(comb_mix[tok, 0:mhc, 0:mhc], comb_ub)
                T.copy(post_mix[tok, 0:mhc], post_ub[0:mhc])
                T.copy(shifted_prev_mix[tok, 0:mhc], prev_ub[0:mhc])

                with T.SimdVF():
                    S.vsts(hc_sq_out_ub[0], S.vdup(0.0, T.float32), dist='ONEPT_B32')

                for tile_idx in T.serial(num_h_tiles):
                    h_off = tile_idx * h_blk
                    T.copy(residual[tok, 0:mhc, h_off : h_off + h_blk], res_ub)
                    T.copy(x[tok, h_off : h_off + h_blk], x_ub)
                    with T.SimdVF():
                        post_reg = S.alloc_local((4,), T.float32)
                        prev_reg = S.alloc_local((4,), T.float32)
                        comb_reg = S.alloc_local((16,), T.float32)
                        for i in T.unroll(4, explicit=True):
                            post_reg[i] = S.vld(post_ub[i], dist='BRC_B32')
                            prev_reg[i] = S.vld(prev_ub[i], dist='BRC_B32')
                        for i in T.unroll(4, explicit=True):
                            for j in T.unroll(4, explicit=True):
                                comb_reg[i * 4 + j] = S.vld(comb_ub[i, j], dist='BRC_B32')
                        hc_sq_acc = S.alloc_local((1,), T.float32)
                        hc_sq_acc[0] = S.vdup(0.0, T.float32)

                        mhc_post_tile_macro(res_ub, x_ub, new_res_ub, post_reg, comb_reg)
                        S.mem_bar('VST_VLD')
                        mhc_pre_apply_tile_macro(new_res_ub, prev_reg, norm_in_ub, h_off, hc_sq_acc)

                        tile_sq = S.vcadd(hc_sq_acc[0])
                        prev_sq = S.vld(hc_sq_out_ub[0], dist='BRC_B32')
                        S.vsts(hc_sq_out_ub[0], S.vadd(prev_sq, tile_sq), dist='ONEPT_B32')

                    T.copy(new_res_ub, new_residual[tok, 0:mhc, h_off : h_off + h_blk])

                T.copy(hc_sq_out_ub[0:1], hc_sqr_sum[tok : tok + 1])

                with T.SimdVF():
                    mhc_norm_quant_tile_macro(
                        norm_in_ub, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub
                    )

                if with_bf16:
                    T.copy(y_bf16_ub, y_bf16[tok, 0:hidden])
                if with_fp8:
                    T.copy(y_fp8_ub, y_fp8[tok, 0:hidden])
                    T.copy(y_sf_ub[0 : hidden // 32], y_sf[tok, 0 : hidden // 32])

    return mhc_post_pre_norm_quant_kernel


# =============================================================================
# Kernel B2: Fused Shifted Mix Epilogue (Reduce+RMS + SplitMixes + 20-step Sinkhorn)
# =============================================================================

@tilelang.jit
def get_mhc_shifted_mix_epilogue_kernel_asc(
    rms_group_size: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_repeat: int,
    n_splits: int,
    token_block: int,
    num_stages: int,
    num_vec_cores: int,
):
    """Build fused shifted Mix Epilogue: Reduce split-K GEMM partials + HC RMSNorm + SplitMixes + Sinkhorn."""
    num_tokens = T.dynamic('num_tokens')
    mhc = 4
    mhc2 = 16
    mhc3 = 24
    tb = token_block
    assert tb % 16 == 0
    inv_rms_group_size = T.float32(1.0 / rms_group_size)

    # @T.macro 1: Reduce split-K GEMM partials + HC RMS normalization
    @T.macro
    def mhc_reduce_rms_macro(mul_splits_flat_ub, sq_ub, mixes_flat_ub):
        mask = S.pset(32)
        ones = S.vdup(T.float32(1), T.float32, mask)
        zeros = S.vdup(T.float32(0), T.float32, mask)
        inv_group = S.vdup(inv_rms_group_size, T.float32, mask)
        lane_idx = S.vci(T.int32(0), T.int32)

        for vec_idx in T.unroll(tb * mhc3 // 64, explicit=True):
            m_vec = S.alloc_var(T.float32)
            m_vec = S.vld(mul_splits_flat_ub[0, vec_idx * 64])
            for sp in T.serial(1, n_splits):
                m_vec = S.vadd(m_vec, S.vld(mul_splits_flat_ub[sp, vec_idx * 64]), mask)
            rms_vec = S.alloc_var(T.float32)
            rms_vec = zeros
            elem_start = vec_idx * 64
            elem_end = elem_start + 64
            token_start = elem_start // mhc3
            token_end = (elem_end - 1) // mhc3
            for token_idx in range(token_start, token_end + 1):
                sq_val = S.vld(sq_ub[token_idx], dist='BRC_B32')
                rms_val = S.vdiv(
                    ones,
                    S.vsqrt(S.vadds(S.vmul(sq_val, inv_group, mask), T.float32(hc_norm_eps), mask), mask),
                    mask,
                )
                lane_start = token_idx * mhc3 - elem_start
                lane_end = lane_start + mhc3
                token_mask = S.pand(
                    S.vcmps(lane_idx, T.int32(lane_start), mask, 'ge'),
                    S.vcmps(lane_idx, T.int32(lane_end), mask, 'lt'),
                    mask,
                )
                rms_vec = S.vsel(rms_val, rms_vec, token_mask)
            S.vsts(mixes_flat_ub[vec_idx * 64], S.vmul(m_vec, rms_vec, mask), mask, 'NORM_B32')

    # @T.macro 2: Split mixes (scale + base + sigmoid for pre/post, raw for comb)
    @T.macro
    def mhc_split_mixes_macro(mixes_flat_ub, scale_ub, base_ub, pre_ub, post_ub, comb_in_ub):
        mask = S.pset(32)
        ones = S.vdup(T.float32(1), T.float32, mask)
        zeros = S.vdup(T.float32(0), T.float32, mask)
        idx = S.vci(T.int32(0), T.int32)
        col3 = S.vand(idx, S.vdup(T.int32(3), T.int32, mask), mask)
        col15 = S.vand(idx, S.vdup(T.int32(15), T.int32, mask), mask)
        scale0 = S.vld(scale_ub[0, 0], dist='BRC_B32')
        scale1 = S.vld(scale_ub[1, 0], dist='BRC_B32')
        scale2 = S.vld(scale_ub[2, 0], dist='BRC_B32')

        pre_base_vec = S.alloc_var(T.float32)
        post_base_vec = S.alloc_var(T.float32)
        comb_base_vec = S.alloc_var(T.float32)
        pre_base_vec = zeros
        post_base_vec = zeros
        comb_base_vec = zeros
        for base_id in range(mhc):
            base_mask = S.vcmps(col3, T.int32(base_id), mask, 'eq')
            pre_base_vec = S.vsel(S.vld(base_ub[base_id, 0], dist='BRC_B32'), pre_base_vec, base_mask)
            post_base_vec = S.vsel(S.vld(base_ub[base_id + mhc, 0], dist='BRC_B32'), post_base_vec, base_mask)
        for base_id in range(mhc2):
            base_mask = S.vcmps(col15, T.int32(base_id), mask, 'eq')
            comb_base_vec = S.vsel(S.vld(base_ub[base_id + mhc * 2, 0], dist='BRC_B32'), comb_base_vec, base_mask)

        for vec_id in range(tb // 16):
            token = S.vadd(S.vshrs(idx, T.int32(2), mask), S.vdup(T.int32(vec_id * 16), T.int32, mask), mask)
            token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
            pre_index = S.vadd(token_offset, col3, mask)
            post_index = S.vadds(pre_index, T.int32(4), mask)

            pre_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(pre_index), mask), scale0, mask), pre_base_vec, mask)
            pre_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, pre_val, mask), T.float32(1), mask), mask)
            S.vsts(pre_ub[vec_id * 16, 0], S.vadds(pre_sig, T.float32(hc_pre_eps), mask), mask, 'NORM_B32')

            post_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(post_index), mask), scale1, mask), post_base_vec, mask)
            post_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, post_val, mask), T.float32(1), mask), mask)
            S.vsts(post_ub[vec_id * 16, 0], S.vmuls(post_sig, T.float32(hc_post_scale), mask), mask, 'NORM_B32')

        for vec_id in range(tb // 4):
            token = S.vadd(S.vshrs(idx, T.int32(4), mask), S.vdup(T.int32(vec_id * 4), T.int32, mask), mask)
            token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
            comb_index = S.vadd(S.vadds(token_offset, T.int32(8), mask), col15, mask)
            comb_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(comb_index), mask), scale2, mask), comb_base_vec, mask)
            S.vsts(comb_in_ub[vec_id * 4, 0], comb_val, mask, 'NORM_B32')

    # @T.macro 3: Sinkhorn doubly-stochastic projection (4 tokens packed per VR)
    @T.macro
    def mhc_sinkhorn_macro(comb_in_ub, comb_out_ub):
        mask2 = S.pset(32)
        idx = S.vci(T.int32(0), T.int32)
        mod8 = S.vand(idx, S.vdup(T.int32(7), T.int32, mask2), mask2)
        mask_lo = S.vcmps(mod8, T.int32(4), mask2, 'lt')
        mask_hi = S.vcmps(mod8, T.int32(4), mask2, 'ge')

        two, three, four = T.int32(2), T.int32(3), T.int32(4)
        local = S.vand(idx, S.vdup(T.int32(15), T.int32, mask2), mask2)
        token2 = S.vshls(S.vshrs(idx, four, mask2), T.int32(1), mask2)
        bcast_idx2 = S.vadd(token2, S.vshrs(local, three, mask2), mask2)
        token_base_tidx = S.vshls(S.vshrs(idx, four, mask2), four, mask2)
        col = S.vand(idx, S.vdup(T.int32(3), T.int32, mask2), mask2)
        t_idx = S.vadd(S.vadd(token_base_tidx, S.vshls(col, two, mask2), mask2), S.vshrs(local, two, mask2), mask2)

        cur_a = S.alloc_var(T.float32)
        cur_b = S.alloc_var(T.float32)
        cur_c = S.alloc_var(T.float32)
        cur_d = S.alloc_var(T.float32)
        for g in range(tb // 16):
            g0 = 4 * g
            mat_a = S.vld(comb_in_ub[g0 * 4, 0])
            mat_b = S.vld(comb_in_ub[(g0 + 1) * 4, 0])
            mat_c = S.vld(comb_in_ub[(g0 + 2) * 4, 0])
            mat_d = S.vld(comb_in_ub[(g0 + 3) * 4, 0])

            mat_a = S.vexpdif(mat_a, _row_max(mat_a, mask_lo, mask_hi, bcast_idx2), mask2)
            mat_b = S.vexpdif(mat_b, _row_max(mat_b, mask_lo, mask_hi, bcast_idx2), mask2)
            mat_c = S.vexpdif(mat_c, _row_max(mat_c, mask_lo, mask_hi, bcast_idx2), mask2)
            mat_d = S.vexpdif(mat_d, _row_max(mat_d, mask_lo, mask_hi, bcast_idx2), mask2)
            mat_a = S.vadds(S.vdiv(mat_a, _row_reduce(mat_a, mask_lo, mask_hi, bcast_idx2), mask2), T.float32(sinkhorn_eps), mask2)
            mat_b = S.vadds(S.vdiv(mat_b, _row_reduce(mat_b, mask_lo, mask_hi, bcast_idx2), mask2), T.float32(sinkhorn_eps), mask2)
            mat_c = S.vadds(S.vdiv(mat_c, _row_reduce(mat_c, mask_lo, mask_hi, bcast_idx2), mask2), T.float32(sinkhorn_eps), mask2)
            mat_d = S.vadds(S.vdiv(mat_d, _row_reduce(mat_d, mask_lo, mask_hi, bcast_idx2), mask2), T.float32(sinkhorn_eps), mask2)

            tr_a, tr_b, tr_c, tr_d = S.vselr(mat_a, t_idx), S.vselr(mat_b, t_idx), S.vselr(mat_c, t_idx), S.vselr(mat_d, t_idx)
            tr_a = S.vdiv(tr_a, S.vadds(_row_reduce(tr_a, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
            tr_b = S.vdiv(tr_b, S.vadds(_row_reduce(tr_b, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
            tr_c = S.vdiv(tr_c, S.vadds(_row_reduce(tr_c, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
            tr_d = S.vdiv(tr_d, S.vadds(_row_reduce(tr_d, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
            cur_a, cur_b, cur_c, cur_d = S.vselr(tr_a, t_idx), S.vselr(tr_b, t_idx), S.vselr(tr_c, t_idx), S.vselr(tr_d, t_idx)

            for _ in T.serial(sinkhorn_repeat - 1):
                cur_a = S.vdiv(cur_a, S.vadds(_row_reduce(cur_a, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                cur_b = S.vdiv(cur_b, S.vadds(_row_reduce(cur_b, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                cur_c = S.vdiv(cur_c, S.vadds(_row_reduce(cur_c, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                cur_d = S.vdiv(cur_d, S.vadds(_row_reduce(cur_d, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                tr_a, tr_b, tr_c, tr_d = S.vselr(cur_a, t_idx), S.vselr(cur_b, t_idx), S.vselr(cur_c, t_idx), S.vselr(cur_d, t_idx)
                tr_a = S.vdiv(tr_a, S.vadds(_row_reduce(tr_a, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                tr_b = S.vdiv(tr_b, S.vadds(_row_reduce(tr_b, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                tr_c = S.vdiv(tr_c, S.vadds(_row_reduce(tr_c, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                tr_d = S.vdiv(tr_d, S.vadds(_row_reduce(tr_d, mask_lo, mask_hi, bcast_idx2), T.float32(sinkhorn_eps), mask2), mask2)
                cur_a, cur_b, cur_c, cur_d = S.vselr(tr_a, t_idx), S.vselr(tr_b, t_idx), S.vselr(tr_c, t_idx), S.vselr(tr_d, t_idx)

            S.vsts(comb_out_ub[g0 * 4, 0], cur_a, mask2, 'NORM_B32')
            S.vsts(comb_out_ub[(g0 + 1) * 4, 0], cur_b, mask2, 'NORM_B32')
            S.vsts(comb_out_ub[(g0 + 2) * 4, 0], cur_c, mask2, 'NORM_B32')
            S.vsts(comb_out_ub[(g0 + 3) * 4, 0], cur_d, mask2, 'NORM_B32')

    @T.prim_func
    def mhc_shifted_mix_epilogue_kernel(
        out_mul_splitted: T.Tensor[(n_splits, num_tokens, mhc3), T.float32],
        hc_sqr_sum: T.Tensor[(num_tokens,), T.float32],
        mhc_scale: T.Tensor[(3,), T.float32],
        mhc_base: T.Tensor[(mhc3,), T.float32],
        new_prev_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_post_mix: T.Tensor[(num_tokens, mhc), T.float32],
        new_comb_res_mix: T.Tensor[(num_tokens, mhc2), T.float32],
    ):
        with T.Kernel(num_vec_cores) as core_id:
            scale_ub = T.alloc_shared((3, 8), T.float32)
            base_ub = T.alloc_shared((mhc3, 8), T.float32)
            mul_splits_ub = T.alloc_shared((n_splits, tb, mhc3), T.float32)
            mixes_flat_ub = T.alloc_shared((tb * mhc3,), T.float32)
            sq_ub = T.alloc_shared((tb,), T.float32)
            pre_ub = T.alloc_shared((tb, mhc), T.float32)
            post_ub = T.alloc_shared((tb, mhc), T.float32)
            comb_in_ub = T.alloc_shared((tb, mhc2), T.float32)
            comb_out_ub = T.alloc_shared((tb, mhc2), T.float32)

            T.annotate_buffer_versions(
                {
                    mul_splits_ub: num_stages,
                    mixes_flat_ub: num_stages,
                    sq_ub: num_stages,
                    pre_ub: num_stages,
                    post_ub: num_stages,
                    comb_in_ub: num_stages,
                    comb_out_ub: num_stages,
                }
            )

            with T.SimtVF(threads=32):
                for i in T.Parallel(3):
                    scale_ub[i, 0] = mhc_scale[i]
                for i in T.Parallel(mhc3):
                    base_ub[i, 0] = mhc_base[i]

            for pid in T.Persistent([T.ceildiv(num_tokens, tb)], num_vec_cores, core_id, group_size=1, num_stages=num_stages):
                token_base = pid * tb
                for sp in T.serial(n_splits):
                    T.copy(out_mul_splitted[sp, token_base : token_base + tb, 0:mhc3], mul_splits_ub[sp, 0:tb, 0:mhc3])
                T.copy(hc_sqr_sum[token_base : token_base + tb], sq_ub)

                with T.SimdVF():
                    mhc_reduce_rms_macro(T.view(mul_splits_ub, (n_splits, tb * mhc3)), sq_ub, mixes_flat_ub)
                    S.mem_bar('VST_VLD')
                    mhc_split_mixes_macro(mixes_flat_ub, scale_ub, base_ub, pre_ub, post_ub, comb_in_ub)
                    S.mem_bar('VST_VLD')
                    mhc_sinkhorn_macro(comb_in_ub, comb_out_ub)

                T.copy(pre_ub, new_prev_mix[token_base : token_base + tb, 0:mhc])
                T.copy(post_ub, new_post_mix[token_base : token_base + tb, 0:mhc])
                T.copy(comb_out_ub, new_comb_res_mix[token_base : token_base + tb, 0:mhc2])

    return mhc_shifted_mix_epilogue_kernel


def mhc_shifted_mix_epilogue_asc(
    out_mul_splitted,
    hc_sqr_sum,
    mhc_scale,
    mhc_base,
    new_prev_mix,
    new_post_mix,
    new_comb_res_mix,
    rms_group_size: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    sinkhorn_repeat: int,
    n_splits: int,
    token_block: int,
    num_stages: int,
    num_vec_cores: int,
):
    kernel = get_mhc_shifted_mix_epilogue_kernel_asc(
        rms_group_size=rms_group_size,
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_scale=hc_post_scale,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_repeat=sinkhorn_repeat,
        n_splits=n_splits,
        token_block=token_block,
        num_stages=num_stages,
        num_vec_cores=num_vec_cores,
    )
    kernel(out_mul_splitted, hc_sqr_sum, mhc_scale, mhc_base, new_prev_mix, new_post_mix, new_comb_res_mix)
