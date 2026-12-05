"""2-Kernel Modular Fused Ascend 950 TileLang Implementation for Shifted Mega mHC.

=============================================================================
设计总览 (Architecture & Customization Guide)
=============================================================================
本文件实现 shifted Mega mHC 的 2 核模块化融合架构，核心目标是在获得接近手写
AscendC 性能的同时，通过 `@T.macro` 严格隔离各个算法组件，方便后续独立改写算子逻辑：

1. Kernel A (`get_mhc_post_pre_norm_quant_fused_kernel_asc`, 单 AIV 融合核)
   在一个 AIV 核内串行融合 4 个计算阶段，消除 `norm_input [T, H]` 的 GM 读写，
   并顺手在 UB 内完成 `hc_sqr_sum`（消灭独立的 Square + ReduceSum 核）：
     - `@T.macro 1: mhc_post_tile_macro`
         算法位置: 上一子层的 hc_post 残差更新
         公式: new_res[r] = bf16(x * post_mix[r] + sum_i(comb_mix[i, r] * res[i]))
         改写点: 若要修改 post 激活、残差混合矩阵作用方式或路由数，直接改此 macro。
     - `@T.macro 2: mhc_pre_apply_tile_macro`
         算法位置: 当前子层的 shifted hc_pre 流坍缩 + 全流平方和统计
         公式: norm_in = bf16(sum_r(shifted_prev_mix[r] * float(new_res[r])))
               hc_sqr_sum += sum_r(float(new_res[r])^2)
         改写点: 若要修改 hc_pre 坍缩方式或 HC RMS 统计口径，直接改此 macro。
     - `@T.macro 3: mhc_norm_quant_tile_macro`
         算法位置: 当前子层的 RMSNorm + 可选 FP8 E4M3 (per-32-ch, packed UE8M0) 量化
         公式: y_bf16 = bf16(norm_in * rsqrt(mean(norm_in^2) + eps) * (weight * scale))
               y_fp8, y_sf = quantize_e4m3_ue8m0(y_bf16)  # 注意: 基于先舍入到 BF16 的结果量化
         改写点: 若要修改 Norm 形式、缩放或量化格式，直接改此 macro。

   UB 内存预算 (Ascend 950 SIMD UB = 248 KB / AIV, 以 H=7168, h_blk=512 为例):
     - weight_ub   (H, BF16)          : 14 KB (每核只加载一次，常驻 UB)
     - norm_in_ub  (H, BF16)          : 14 KB (Pass 1 写入，Pass 2 直接在 UB 内读取，零 GM 往返)
     - y_bf16_ub   (H, BF16)          : 14 KB
     - y_fp8_ub    (H, FP8)           :  7 KB
     - res_ub/x_ub/new_res_ub (2级缓冲): 18 KB
     - 系数与临时 scratch              : ~2 KB
     - 合计                            : ~69 KB << 248 KB

2. Kernel B (`get_mhc_shifted_mix_epilogue_kernel_asc`, 单 AIV 融合核，配合 Prenorm GEMM)
   在一个 AIV 核内融合 `hc_mixes` 的全部后处理（替代原来 3 个独立 AIV 核）：
     - `@T.macro 1: mhc_reduce_rms_macro`
         算法位置: 归约 Prenorm GEMM 的 split-K partial 并乘 HC RMS rsqrt
         公式: mixes = (sum_s out_mul_splitted[s]) * rsqrt(hc_sqr_sum / (4*H) + hc_norm_eps)
     - `@T.macro 2: mhc_split_mixes_macro`
         算法位置: 切分 24 维 mixes 为 pre[4] / post[4] / comb[16]，施加 scale/base/sigmoid
         公式: new_prev = sigmoid(mixes[:4]   * scale[0] + base[:4])   + hc_pre_eps
               new_post = sigmoid(mixes[4:8]  * scale[1] + base[4:8])  * hc_post_scale
               comb_raw =         mixes[8:24] * scale[2] + base[8:24]
         改写点: 若要修改 pre/post 激活函数、映射系数或通道切分，直接改此 macro。
     - `@T.macro 3: mhc_sinkhorn_macro`
         算法位置: 对 4x4 comb_raw 执行 Sinkhorn 双随机矩阵投影（每 VR 打包 4 个 token）
         公式: 第 0 轮 row softmax + eps -> col normalize；后 repeat-1 轮交替 row/col normalize
         改写点: 若要替换 Sinkhorn 迭代或改用其他双随机/归一化约束，直接改此 macro。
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

# Ascend 950 SIMD FP32 向量寄存器宽度：64 lanes (256 Bytes)
_VEC = 64


def _u32_index(index_i32):
    """将 int32 索引向量重解释为 uint32x64，供 S.vgather2 查表指令使用。"""
    return T.reinterpret(index_i32, 'uint32x64')


def _row_reduce(mat, mask_lo, mask_hi, bcast_idx2):
    """对打包的 4x4 矩阵（4 个 token 共 64 lanes）做每行 4 元素求和并广播回行内。"""
    return S.vsel(S.vselr(S.vcgadd(mat, mask_lo), bcast_idx2), S.vselr(S.vcgadd(mat, mask_hi), bcast_idx2), mask_lo)


def _row_max(mat, mask_lo, mask_hi, bcast_idx2):
    """对打包的 4x4 矩阵（4 个 token 共 64 lanes）做每行 4 元素求最大值并广播回行内。"""
    return S.vsel(S.vselr(S.vcgmax(mat, mask_lo), bcast_idx2), S.vselr(S.vcgmax(mat, mask_hi), bcast_idx2), mask_lo)


# =============================================================================
# Kernel A: 单 AIV 融合核 (Post + PreApply + HC SqrSum + RMSNorm + FP8 Quant)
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
    """构建 Kernel A 的 JIT 编译模板。

    编译期常量参数：
      - hidden        : 隐藏维度 H（须为 1024 的正整数倍，如 5120 / 7168）
      - rmsnorm_eps   : 输出 RMSNorm 的 epsilon
      - rmsnorm_scale : 输出 RMSNorm 权重的标量缩放因子
      - with_bf16     : 是否写出 y_bf16
      - with_fp8      : 是否写出 y_fp8 与行主序打包 UE8M0 SF
      - h_blk         : Pass 1 沿 H 维分块大小（须为 64 的倍数且整除 hidden，默认 512）
      - num_vec_cores : 参与调度的 AIV 核数（950DT 为 72）
    """
    assert hidden > 0 and hidden % 1024 == 0
    assert h_blk % 64 == 0 and hidden % h_blk == 0
    assert with_bf16 or with_fp8

    mhc = 4
    num_tokens = T.dynamic('num_tokens')
    num_h_tiles = hidden // h_blk
    chunks_per_tile = h_blk // _VEC
    # 每 32 个 H 元素对应 1 个 uint8 UE8M0 scale；按 64 对齐以便向量化打包
    sf_size = align(hidden // 32, 64)
    out_config = get_cast_output_config('e4m3', (1, 32), False, True, True)
    # 与 TileKernels/DeepGEMM 精度一致的补偿 rsqrt 宏
    compute_rstd = make_rstd_impl(hidden, rmsnorm_eps)

    # -------------------------------------------------------------------------
    # @T.macro 1: hc_post —— [算法改写点 1]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_post_tile_macro(res_ub, x_ub, new_res_ub, post_mix, comb_mix):
        """对当前 (4, h_blk) tile 计算 hc_post 并以 BF16 写入 new_res_ub。

        输入:
          - res_ub     : UB [4, h_blk] BF16，上一子层输入前的 4 路残差流
          - x_ub       : UB [h_blk]    BF16，上一子层（Attn/FFN）输出
          - post_mix   : 4 个 FP32 广播向量寄存器，post_mix[r]
          - comb_mix   : 16 个 FP32 广播向量寄存器，comb_mix[i * 4 + r]（行主序 4x4）
        输出:
          - new_res_ub : UB [4, h_blk] BF16，更新后的 4 路残差流
        """
        for c in T.serial(chunks_per_tile):
            # 每次解包 64 个 BF16 元素到 1 个 FP32 向量寄存器 (UNPK_B16 -> part=0)
            x_f32 = S.vcvt(S.vld(x_ub[c * _VEC], dist='UNPK_B16'), T.float32, part=0)
            res = S.alloc_local((4,), T.float32)
            for i in T.unroll(4, explicit=True):
                res[i] = S.vcvt(S.vld(res_ub[i, c * _VEC], dist='UNPK_B16'), T.float32, part=0)

            # out[r] = x * post_mix[r] + sum_{i=0..3} (res[i] * comb_mix[i, r])
            out_reg = S.alloc_local((4,), T.float32)
            for r in T.unroll(4, explicit=True):
                out_reg[r] = S.vmul(x_f32, post_mix[r])
            for i in T.unroll(4, explicit=True):
                for r in T.unroll(4, explicit=True):
                    S.vmula(out_reg[r], res[i], comb_mix[i * 4 + r])

            # 舍入为 BF16 打包写回 new_res_ub（保证后续 pre_apply / hc_sqr_sum 看到精确的 BF16 值）
            for r in T.unroll(4, explicit=True):
                S.vsts(new_res_ub[r, c * _VEC], S.vcvt(out_reg[r], T.bfloat16), dist='PK_B32')

    # -------------------------------------------------------------------------
    # @T.macro 2: shifted hc_pre + HC 平方和统计 —— [算法改写点 2]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_pre_apply_tile_macro(new_res_ub, prev_mix, norm_in_ub, h_off, hc_sq_acc):
        """对 BF16 舍入后的 new_res_ub 执行 shifted hc_pre 坍缩，并同步累加 hc_sqr_sum。

        输入:
          - new_res_ub : UB [4, h_blk] BF16（由 mhc_post_tile_macro 刚刚写出，需先做 VST_VLD 屏障）
          - prev_mix   : 4 个 FP32 广播向量寄存器，来自上一子层的 shifted_prev_mix[r]
          - h_off      : 当前 tile 在整行 H 中的列起始偏移
        输出:
          - norm_in_ub[h_off : h_off + h_blk] : UB [H] BF16，坍缩后的单路子层输入（常驻 UB）
          - hc_sq_acc[0]                      : 局部 FP32 向量累加器，累加 sum(float(new_res)^2)
        """
        acc = S.alloc_local((1,), T.float32)
        for c in T.serial(chunks_per_tile):
            nr0 = S.vcvt(S.vld(new_res_ub[0, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
            S.vmula(hc_sq_acc[0], nr0, nr0)
            acc[0] = S.vmul(nr0, prev_mix[0])
            for r in T.unroll(1, 4, explicit=True):
                nr_r = S.vcvt(S.vld(new_res_ub[r, c * _VEC], dist='UNPK_B16'), T.float32, part=0)
                S.vmula(hc_sq_acc[0], nr_r, nr_r)
                S.vmula(acc[0], nr_r, prev_mix[r])
            # 舍入为 BF16 存入常驻 UB 的 norm_in_ub，供 Pass 2 直接做 RMSNorm
            S.vsts(norm_in_ub[h_off + c * _VEC], S.vcvt(acc[0], T.bfloat16), dist='PK_B32')

    # -------------------------------------------------------------------------
    # @T.macro 3: RMSNorm + 可选 FP8 E4M3 量化 —— [算法改写点 3]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_norm_quant_tile_macro(norm_in_ub, weight_ub, y_bf16_ub, y_fp8_ub, sf_scratch_ub, y_sf_ub, rstd_val_ub):
        """对常驻 UB 的 norm_in_ub 执行 RMSNorm，并按需量化为 FP8 E4M3 + 打包 UE8M0 SF。

        关键精度契约（与 DeepGEMM-Ascend mega_mhc 完全一致）：
          - 即使仅输出 y_fp8，也必须先将 RMSNorm 结果舍入为 BF16 存入 y_bf16_ub，
            再从 y_bf16_ub 计算每 32 元素的 amax 与 UE8M0 scale 并量化为 FP8 E4M3。
        """
        # Step 3a: 四路累加计算 norm_in_ub 的行平方和（每次处理 256 个 BF16 = 2x128）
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

        # 计算 rsqrt(sum(norm_in^2) / H + rmsnorm_eps) 并广播至全向量
        rstd_vec = compute_rstd(S.vld(rstd_val_ub[0]))
        inv_rms = S.vselr(rstd_vec, S.vdup(0, T.uint32))

        # Step 3b: 应用 RMSNorm 权重与 rmsnorm_scale，舍入为 BF16 写入 y_bf16_ub
        for pair in T.serial(T.uint16(hidden // 128)):
            col = pair * 128
            w0, w1 = load_f32_pair(weight_ub[col], weight_ub[col + 64])
            if rmsnorm_scale != 1.0:
                w0, w1 = S.vmuls(w0, rmsnorm_scale), S.vmuls(w1, rmsnorm_scale)
            x0, x1 = load_f32_pair(norm_in_ub[col], norm_in_ub[col + 64])
            y0, y1 = S.vmul(S.vmul(x0, inv_rms), w0), S.vmul(S.vmul(x1, inv_rms), w1)
            store_pair(y_bf16_ub[col], y_bf16_ub[col + 64], y0, y1)

        # Step 3c: 可选 FP8 E4M3 量化（每 32 通道共享 1 个 2^k UE8M0 scale）
        if with_fp8:
            S.mem_bar('VST_VLD')
            inverse_scales = T.Tensor((sf_size,), T.bfloat16, sf_scratch_ub.data)
            store_mask = S.pset(32, 'PAT_VL8')
            abs_mask = S.vdup(0x7FFF, T.uint16)

            # (1) 每 256 个 BF16（8 个 32-ch 组）求各组 absmax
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

            # (2) 计算 ceil_to_ue8m0(clamp_min(amax, 1e-4) / 448.0) 及其倒数
            for group_tile in T.serial(T.uint16(sf_size // _VEC)):
                group = group_tile * _VEC
                sf, inv = get_sf_and_inv_simd(S.vld(sf_scratch_ub[group]), out_config)
                S.vsts(inverse_scales[group], S.vcvt(inv, T.bfloat16), dist='PK_B32')
                S.vsts(y_sf_ub[group], T.reinterpret(sf, 'uint8x256'), dist='PK4_B32')
            S.mem_bar('VST_VLD')

            # (3) 利用 2 的幂次缩放对 BF16 精确的特性，直接 BF16 乘 inv_scale 后转 FP8 E4M3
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

    # -------------------------------------------------------------------------
    # Kernel A 调度骨架：仅负责 GM <-> UB 搬运、双缓冲与持久化 token 分配
    # -------------------------------------------------------------------------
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
            # 1. 常驻权重缓冲（每个 AIV 核启动时仅加载一次，跨 token 复用）
            weight_ub = T.alloc_shared((hidden,), T.bfloat16)
            T.copy(rmsnorm_weight[0], weight_ub)

            # 2. 单 token 系数与标量统计缓冲
            comb_ub = T.alloc_shared((mhc, mhc), T.float32)
            post_ub = T.alloc_shared((8,), T.float32)
            prev_ub = T.alloc_shared((8,), T.float32)
            hc_sq_out_ub = T.alloc_shared((8,), T.float32)
            rstd_val_ub = T.alloc_shared((64,), T.float32)

            # 3. Pass 1 的 H-tile 双缓冲（隐藏 MTE2/MTE3 访存延迟）
            res_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)
            x_ub = T.alloc_shared((h_blk,), T.bfloat16)
            new_res_ub = T.alloc_shared((mhc, h_blk), T.bfloat16)

            # 4. 整行常驻 UB 缓冲（norm_in_ub 彻底消除中间结果的 GM 读写）
            norm_in_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_bf16_ub = T.alloc_shared((hidden,), T.bfloat16)
            y_fp8_ub = T.alloc_shared((hidden,), T.float8_e4m3fn)
            sf_scratch_ub = T.alloc_shared((sf_size,), T.float32)
            y_sf_ub = T.alloc_shared((sf_size,), T.uint8)

            T.annotate_buffer_versions({res_ub: 2, x_ub: 2, new_res_ub: 2})

            # 持久化循环：72 个 AIV 核均分所有 token
            for tok in T.Persistent([num_tokens], num_vec_cores, core_id, group_size=1):
                T.copy(comb_mix[tok, 0:mhc, 0:mhc], comb_ub)
                T.copy(post_mix[tok, 0:mhc], post_ub[0:mhc])
                T.copy(shifted_prev_mix[tok, 0:mhc], prev_ub[0:mhc])

                with T.SimdVF():
                    S.vsts(hc_sq_out_ub[0], S.vdup(0.0, T.float32), dist='ONEPT_B32')

                # Pass 1: 沿 H 分块执行 hc_post -> shifted hc_pre -> 累加 hc_sqr_sum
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

                        # 调用宏 1: hc_post
                        mhc_post_tile_macro(res_ub, x_ub, new_res_ub, post_reg, comb_reg)
                        S.mem_bar('VST_VLD')
                        # 调用宏 2: shifted hc_pre + hc_sqr_sum
                        mhc_pre_apply_tile_macro(new_res_ub, prev_reg, norm_in_ub, h_off, hc_sq_acc)

                        # 将当前 tile 的 hc_sqr_sum 归约并累加到 token 总和
                        tile_sq = S.vcadd(hc_sq_acc[0])
                        prev_sq = S.vld(hc_sq_out_ub[0], dist='BRC_B32')
                        S.vsts(hc_sq_out_ub[0], S.vadd(prev_sq, tile_sq), dist='ONEPT_B32')

                    T.copy(new_res_ub, new_residual[tok, 0:mhc, h_off : h_off + h_blk])

                # 写出本 token 的全流平方和，供 Kernel B2 做 HC RMSNorm
                T.copy(hc_sq_out_ub[0:1], hc_sqr_sum[tok : tok + 1])

                # Pass 2: 直接对 UB 常驻的 norm_in_ub 执行 RMSNorm + 可选 FP8 量化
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
# Kernel B2: 单 AIV 融合核 (Split-K Reduce + HC RMS + SplitMixes + 20-step Sinkhorn)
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
    """构建 Kernel B2（Shifted Mix Epilogue）的 JIT 编译模板。

    与 TileKernels 中非移位的 `pre_big_fuse_asc.py` 不同：
      - 本核不做 `pre_apply`，而是完整写出 `new_prev_mix`、`new_post_mix`、`new_comb_res_mix`，
        供下一子层（shifted mHC）使用；
      - 直接复用 Kernel A 算好的 `hc_sqr_sum [T]`，支持任意 `n_splits >= 1` 的 split-K GEMM 输出。
    """
    num_tokens = T.dynamic('num_tokens')
    mhc = 4
    mhc2 = 16
    mhc3 = 24
    tb = token_block
    assert tb % 16 == 0, f'token_block 须为 16 的倍数（匹配 16 tokens/VR 的 pre/post 打包），当前={tb}'
    inv_rms_group_size = T.float32(1.0 / rms_group_size)

    # -------------------------------------------------------------------------
    # @T.macro 1: Split-K 归约 + HC RMSNorm —— [算法改写点 4]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_reduce_rms_macro(mul_splits_flat_ub, sq_ub, mixes_flat_ub):
        """将 n_splits 份 GEMM partial 求和，并乘以 rsqrt(hc_sqr_sum / (4*H) + hc_norm_eps)。

        向量布局: tb=16 tokens × 24 channels = 384 FP32 = 6 个 64-lane 向量寄存器。
        """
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

            # 为当前 64-lane 向量内覆盖到的每个 token 拼接对应的 rsqrt 值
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

    # -------------------------------------------------------------------------
    # @T.macro 2: 切分 24 维 mixes + scale/base + sigmoid —— [算法改写点 5]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_split_mixes_macro(mixes_flat_ub, scale_ub, base_ub, pre_ub, post_ub, comb_in_ub):
        """将 mixes [tb, 24] 切分并映射为:
          - pre_ub     [tb, 4]  = sigmoid(mixes[:, 0:4]  * scale[0] + base[0:4])  + hc_pre_eps
          - post_ub    [tb, 4]  = sigmoid(mixes[:, 4:8]  * scale[1] + base[4:8])  * hc_post_scale
          - comb_in_ub [tb, 16] =         mixes[:, 8:24] * scale[2] + base[8:24]
        """
        mask = S.pset(32)
        ones = S.vdup(T.float32(1), T.float32, mask)
        zeros = S.vdup(T.float32(0), T.float32, mask)
        idx = S.vci(T.int32(0), T.int32)
        col3 = S.vand(idx, S.vdup(T.int32(3), T.int32, mask), mask)
        col15 = S.vand(idx, S.vdup(T.int32(15), T.int32, mask), mask)
        scale0 = S.vld(scale_ub[0, 0], dist='BRC_B32')
        scale1 = S.vld(scale_ub[1, 0], dist='BRC_B32')
        scale2 = S.vld(scale_ub[2, 0], dist='BRC_B32')

        # 构造周期性重复的 base 偏置向量（pre/post 周期 4，comb 周期 16）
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

        # pre & post: 16 tokens / VR (每个 token 占 4 lanes)
        for vec_id in range(tb // 16):
            token = S.vadd(S.vshrs(idx, T.int32(2), mask), S.vdup(T.int32(vec_id * 16), T.int32, mask), mask)
            # token * 24 = (token << 4) + (token << 3)
            token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
            pre_index = S.vadd(token_offset, col3, mask)
            post_index = S.vadds(pre_index, T.int32(4), mask)

            pre_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(pre_index), mask), scale0, mask), pre_base_vec, mask)
            pre_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, pre_val, mask), T.float32(1), mask), mask)
            S.vsts(pre_ub[vec_id * 16, 0], S.vadds(pre_sig, T.float32(hc_pre_eps), mask), mask, 'NORM_B32')

            post_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(post_index), mask), scale1, mask), post_base_vec, mask)
            post_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, post_val, mask), T.float32(1), mask), mask)
            S.vsts(post_ub[vec_id * 16, 0], S.vmuls(post_sig, T.float32(hc_post_scale), mask), mask, 'NORM_B32')

        # comb_raw: 4 tokens / VR (每个 token 占 16 lanes)
        for vec_id in range(tb // 4):
            token = S.vadd(S.vshrs(idx, T.int32(4), mask), S.vdup(T.int32(vec_id * 4), T.int32, mask), mask)
            token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
            comb_index = S.vadd(S.vadds(token_offset, T.int32(8), mask), col15, mask)
            comb_val = S.vadd(S.vmul(S.vgather2(mixes_flat_ub[0], _u32_index(comb_index), mask), scale2, mask), comb_base_vec, mask)
            S.vsts(comb_in_ub[vec_id * 4, 0], comb_val, mask, 'NORM_B32')

    # -------------------------------------------------------------------------
    # @T.macro 3: 20 轮 Sinkhorn 双随机矩阵投影 —— [算法改写点 6]
    # -------------------------------------------------------------------------
    @T.macro
    def mhc_sinkhorn_macro(comb_in_ub, comb_out_ub):
        """对 comb_in_ub [tb, 16]（每 token 为 4x4 矩阵）执行 Sinkhorn 迭代归一化。

        并行策略: 每个 64-lane VR 打包 4 个 token 的 4x4 矩阵，一次展开 4 个 VR (16 tokens)
        以隐藏指令流水延迟；列归一化通过寄存器内 4x4 转置索引 `t_idx` 转为行归约完成。
        """
        mask2 = S.pset(32)
        idx = S.vci(T.int32(0), T.int32)
        mod8 = S.vand(idx, S.vdup(T.int32(7), T.int32, mask2), mask2)
        mask_lo = S.vcmps(mod8, T.int32(4), mask2, 'lt')
        mask_hi = S.vcmps(mod8, T.int32(4), mask2, 'ge')

        two, three, four = T.int32(2), T.int32(3), T.int32(4)
        local = S.vand(idx, S.vdup(T.int32(15), T.int32, mask2), mask2)
        token2 = S.vshls(S.vshrs(idx, four, mask2), T.int32(1), mask2)
        bcast_idx2 = S.vadd(token2, S.vshrs(local, three, mask2), mask2)
        # 4x4 矩阵寄存器内转置索引: (row, col) -> (col, row)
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

            # 第 0 轮: row softmax + eps -> col normalize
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

            # 第 1 .. repeat-1 轮: 交替 row normalize / col normalize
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

    # -------------------------------------------------------------------------
    # Kernel B2 调度骨架：多级流水加载 split-K partials -> 依次调用 3 个宏 -> 写出系数
    # -------------------------------------------------------------------------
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
            # 标量参数（3 个 scale + 24 个 base）按 32B 对齐存放在 UB 中，跨 token 块复用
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
                    # 调用宏 4: Split-K 归约 + HC RMSNorm
                    mhc_reduce_rms_macro(T.view(mul_splits_ub, (n_splits, tb * mhc3)), sq_ub, mixes_flat_ub)
                    S.mem_bar('VST_VLD')
                    # 调用宏 5: 切分 pre/post/comb + scale/base/sigmoid
                    mhc_split_mixes_macro(mixes_flat_ub, scale_ub, base_ub, pre_ub, post_ub, comb_in_ub)
                    S.mem_bar('VST_VLD')
                    # 调用宏 6: 20 轮 Sinkhorn 双随机投影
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
    """Kernel B2 的 Python 调用封装。"""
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
