"""单大核 AIC+AIV 混合融合版 TileLang Mega mHC 调用入口（与 deep_gemm.mega_mhc 接口完全一致）。

核心特性：
  - 完整 shifted Mega mHC 融合在 **1 个 `T.MixedKernel(36)`** 内完成（row-major 下仅 1 次核发射）；
  - 彻底消除 Stage-2 两核版中 `new_residual` 的二次 GM 读回（节省 235 MB @ T=4096, H=7168）；
  - 彻底消除 `y_bf16` 中间 scratch 读写与 `out_mul`/`hc_sqr_sum` workspace 分配；
  - 全部算法逻辑封装在 `mega_kernel.py` 的 5 个 `@T.macro` 中，零 `tile_kernels`/`deep_gemm` 依赖。
"""

from typing import Optional

import torch

from kernel import get_num_sms
from mega_kernel import get_mega_mhc_single_kernel_asc
from mega_mhc import _validate_mega_mhc_inputs


def tilelang_mega_mhc_single(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    new_residual: torch.Tensor,
    new_prev_mix: torch.Tensor,
    new_post_mix: torch.Tensor,
    new_comb_res_mix: torch.Tensor,
    y_bf16: Optional[torch.Tensor] = None,
    y_fp8: Optional[torch.Tensor] = None,
    y_gemm_sf: Optional[torch.Tensor] = None,
    y_routed_sf: Optional[torch.Tensor] = None,
    y_shared_sf: Optional[torch.Tensor] = None,
    shared_sf_block_m: int = 0,
) -> None:
    """使用单大核 AIC+AIV 融合版 TileLang 算子执行 shifted Mega mHC。"""
    num_tokens, hidden = _validate_mega_mhc_inputs(
        x=x,
        residual=residual,
        shifted_prev_mix=shifted_prev_mix,
        post_mix=post_mix,
        comb_res_mix=comb_res_mix,
        fn=fn,
        mix_scales=mix_scales,
        mix_bases=mix_bases,
        hc_mult=hc_mult,
        num_sinkhorn_iters=num_sinkhorn_iters,
        rmsnorm_weight=rmsnorm_weight,
        new_residual=new_residual,
        new_prev_mix=new_prev_mix,
        new_post_mix=new_post_mix,
        new_comb_res_mix=new_comb_res_mix,
        y_bf16=y_bf16,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
    )
    if num_tokens == 0:
        return

    device = x.device
    sf_size = hidden // 32
    with_bf16 = y_bf16 is not None
    with_fp8 = y_fp8 is not None

    # 确定 row-major SF 输出缓冲（行主序直写零拷贝；列主序先写临时缓冲再转置拷贝）
    need_sf_copy = False
    if with_fp8:
        if y_gemm_sf is not None and y_gemm_sf.is_contiguous() and y_gemm_sf.stride(-1) == 1:
            sf_u8_out = y_gemm_sf.view(torch.uint8)
        elif y_routed_sf is not None and y_routed_sf.is_contiguous() and y_routed_sf.stride(-1) == 1:
            sf_u8_out = y_routed_sf.view(torch.uint8)
        else:
            sf_u8_out = torch.empty((num_tokens, sf_size), dtype=torch.uint8, device=device)
            need_sf_copy = True
    else:
        sf_u8_out = torch.empty((num_tokens, sf_size), dtype=torch.uint8, device=device)

    bf16_arg = y_bf16 if with_bf16 else torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    fp8_arg = y_fp8 if with_fp8 else torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=device)

    num_aic_cores = get_num_sms()
    kernel = get_mega_mhc_single_kernel_asc(
        hidden=hidden,
        rmsnorm_eps=float(rmsnorm_eps),
        rmsnorm_scale=float(rmsnorm_scale),
        hc_norm_eps=float(hc_norm_eps),
        hc_pre_eps=float(hc_pre_eps),
        hc_post_scale=float(hc_post_scale),
        sinkhorn_eps=float(sinkhorn_eps),
        sinkhorn_repeat=int(num_sinkhorn_iters),
        with_bf16=with_bf16,
        with_fp8=with_fp8,
        num_aic_cores=num_aic_cores,
    )

    kernel(
        x,
        residual,
        shifted_prev_mix.view(num_tokens, hc_mult),
        post_mix.view(num_tokens, hc_mult),
        comb_res_mix.view(num_tokens, hc_mult * hc_mult),
        fn,
        mix_scales.view(3),
        mix_bases.view(hc_mult * hc_mult + 2 * hc_mult),
        rmsnorm_weight,
        new_residual,
        new_prev_mix.view(num_tokens, hc_mult),
        new_post_mix.view(num_tokens, hc_mult),
        new_comb_res_mix.view(num_tokens, hc_mult * hc_mult),
        bf16_arg,
        fp8_arg,
        sf_u8_out,
    )

    # 若要求 col-major / routed / shared SF，从行主序 sf_u8_out 分发（仅 ~0.9 MB @ T=4096, H=7168）
    if with_fp8:
        if y_gemm_sf is not None and (need_sf_copy or sf_u8_out.data_ptr() != y_gemm_sf.data_ptr()):
            y_gemm_sf.copy_(sf_u8_out.view(y_gemm_sf.dtype))
        if y_routed_sf is not None and sf_u8_out.data_ptr() != y_routed_sf.data_ptr():
            y_routed_sf.copy_(sf_u8_out.view(y_routed_sf.dtype))
        if y_shared_sf is not None:
            y_shared_sf[:num_tokens].copy_(sf_u8_out.view(y_shared_sf.dtype))
