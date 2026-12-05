"""2-Kernel Modular Fused TileLang Mega mHC Entry Point.

Execution flow (all algorithm modules cleanly isolated via `@T.macro` in `fused_kernel.py`):
  1. Kernel A (`get_mhc_post_pre_norm_quant_fused_kernel_asc`):
       Single AIV kernel performing `hc_post` + `hc_pre(shifted)` + `hc_sqr_sum` + `RMSNorm` + optional `FP8 Quant`.
  2. Kernel B (Mix branch):
       - B1: `tf32_hc_prenorm_gemm` (Cube+AIV TileLang kernel under CANN 9.3.0; auto-falls back to NPU FP32 matmul if unavailable).
       - B2: `mhc_shifted_mix_epilogue_asc` (Single AIV kernel fusing split-K reduction + HC RMSNorm + SplitMixes + 20-step Sinkhorn).
"""

import math
from typing import Callable, Optional

import torch

from fused_kernel import (
    get_mhc_post_pre_norm_quant_fused_kernel_asc,
    mhc_shifted_mix_epilogue_asc,
)
from kernel import get_num_sms, get_num_vec_cores
from mega_mhc import _validate_mega_mhc_inputs

_USE_TILELANG_PRENORM: Optional[bool] = None
_TF32_HC_PRENORM_FN = None


def _get_tf32_hc_prenorm():
    global _TF32_HC_PRENORM_FN
    if _TF32_HC_PRENORM_FN is None:
        try:
            from deep_gemm.tilelang_ops.hc_prenorm import tf32_hc_prenorm_gemm
            _TF32_HC_PRENORM_FN = tf32_hc_prenorm_gemm
        except Exception:
            _TF32_HC_PRENORM_FN = False
    return _TF32_HC_PRENORM_FN if _TF32_HC_PRENORM_FN else None


def _choose_prenorm_splits(num_tokens: int, hidden_k: int) -> int:
    num_aic_cores = get_num_sms()
    block_m = 64 if num_tokens <= 128 else 128
    num_m_blocks = math.ceil(num_tokens / block_m)
    max_splits = min(num_aic_cores, hidden_k // 256, 8)
    target = max(1, min(max_splits, num_aic_cores // max(1, num_m_blocks)))
    splits = 1
    while splits * 2 <= target:
        splits *= 2
    return splits


def tilelang_mega_mhc_fused(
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
    prenorm_gemm_fn: Optional[Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = None,
) -> None:
    """Execute shifted Mega mHC with the 2-kernel `@T.macro` fused TileLang architecture."""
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
    num_hc_outputs = hc_mult * (hc_mult + 2)
    hc_hidden = hc_mult * hidden
    with_bf16 = y_bf16 is not None
    with_fp8 = y_fp8 is not None

    # -------------------------------------------------------------------------
    # Kernel A: Fused AIV (hc_post + hc_pre + hc_sqr_sum + RMSNorm + FP8 Quant)
    # -------------------------------------------------------------------------
    hc_sqr_sum = torch.empty((num_tokens,), dtype=torch.float32, device=device)
    dummy_bf16 = y_bf16 if with_bf16 else torch.empty((1, hidden), dtype=torch.bfloat16, device=device)
    dummy_fp8 = y_fp8 if with_fp8 else torch.empty((1, hidden), dtype=torch.float8_e4m3fn, device=device)
    if with_fp8:
        if y_routed_sf is not None:
            sf_u8 = y_routed_sf.view(torch.uint8)
        else:
            sf_u8 = torch.empty((num_tokens, hidden // 32), dtype=torch.uint8, device=device)
    else:
        sf_u8 = torch.empty((1, hidden // 32), dtype=torch.uint8, device=device)

    kernel_a = get_mhc_post_pre_norm_quant_fused_kernel_asc(
        hidden=hidden,
        rmsnorm_eps=rmsnorm_eps,
        rmsnorm_scale=rmsnorm_scale,
        with_bf16=with_bf16,
        with_fp8=with_fp8,
        h_blk=512,
        num_vec_cores=get_num_vec_cores(),
    )
    kernel_a(
        x,
        residual,
        post_mix.squeeze(-1),
        comb_res_mix,
        shifted_prev_mix.squeeze(-1),
        rmsnorm_weight,
        new_residual,
        hc_sqr_sum,
        dummy_bf16,
        dummy_fp8,
        sf_u8,
    )
    if with_fp8 and y_gemm_sf is not None:
        y_gemm_sf.copy_(sf_u8.view(torch.int16))

    # -------------------------------------------------------------------------
    # Kernel B1: Prenorm GEMM (Cube+AIV TileLang under CANN 9.3.0, else NPU FP32 matmul)
    # -------------------------------------------------------------------------
    global _USE_TILELANG_PRENORM
    if prenorm_gemm_fn is not None:
        out_mul_splitted, _ = prenorm_gemm_fn(new_residual.view(num_tokens, hc_hidden), fn)
        n_splits = out_mul_splitted.shape[0]
    else:
        tl_prenorm = _get_tf32_hc_prenorm() if _USE_TILELANG_PRENORM is not False else None
        if tl_prenorm is not None:
            try:
                n_splits = _choose_prenorm_splits(num_tokens, hc_hidden)
                out_mul_splitted = torch.empty((n_splits, num_tokens, num_hc_outputs), dtype=torch.float32, device=device)
                sqrsum_tmp = torch.empty((n_splits, num_tokens), dtype=torch.float32, device=device)
                tl_prenorm(new_residual.view(num_tokens, hc_hidden), fn, out_mul_splitted, sqrsum_tmp, num_splits=n_splits)
                _USE_TILELANG_PRENORM = True
            except RuntimeError as e:
                if 'asc_set_gm2l1_nz_para' in str(e) or 'asc_quant_mode' in str(e):
                    _USE_TILELANG_PRENORM = False
                else:
                    raise
        else:
            _USE_TILELANG_PRENORM = False

        if _USE_TILELANG_PRENORM is False:
            n_splits = 1
            x_flat_f32 = new_residual.view(num_tokens, hc_hidden).float()
            old_allow_hf32 = torch.npu.matmul.allow_hf32
            torch.npu.matmul.allow_hf32 = False
            try:
                out_mul_splitted = (x_flat_f32 @ fn.mT).unsqueeze(0).contiguous()
            finally:
                torch.npu.matmul.allow_hf32 = old_allow_hf32

    # -------------------------------------------------------------------------
    # Kernel B2: Fused Shifted Mix Epilogue (Reduce + HC RMSNorm + Split + Sinkhorn)
    # -------------------------------------------------------------------------
    mhc_shifted_mix_epilogue_asc(
        out_mul_splitted,
        hc_sqr_sum,
        mix_scales,
        mix_bases,
        new_prev_mix.squeeze(-1),
        new_post_mix.squeeze(-1),
        new_comb_res_mix.view(num_tokens, hc_mult * hc_mult),
        rms_group_size=hc_hidden,
        hc_norm_eps=hc_norm_eps,
        hc_pre_eps=hc_pre_eps,
        hc_post_scale=hc_post_scale,
        sinkhorn_eps=sinkhorn_eps,
        sinkhorn_repeat=num_sinkhorn_iters,
        n_splits=n_splits,
        token_block=16,
        num_stages=2,
        num_vec_cores=get_num_vec_cores(),
    )
