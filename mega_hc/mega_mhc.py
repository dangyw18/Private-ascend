"""Standalone Stage-1 composed TileLang implementation of shifted Mega mHC for Ascend 950.

Reuses existing Ascend TileLang operators from TileKernels (`tile_kernels.mhc` and
`tile_kernels.quant`) without requiring `deep_gemm`, matching the API contract,
I/O layout, and numerical precision of `deep_gemm.mega_mhc`.
"""

import importlib.util
from pathlib import Path
import sys
from typing import Callable, Optional

import torch

if importlib.util.find_spec('tile_kernels') is None:
    _repo_parent = Path(__file__).resolve().parents[2]
    for _dir_name in ('TileKernels', 'tilekernels', 'TileKernels-ascend'):
        _candidate = _repo_parent / _dir_name
        if (_candidate / 'tile_kernels').is_dir():
            sys.path.insert(0, str(_candidate))
            break

from tile_kernels.mhc import (
    mhc_post_fwd,
    mhc_pre_apply_mix_fwd,
    mhc_pre_split_mixes_fwd,
    mhc_reduce_partials_and_rmsnorm_fwd,
    mhc_sinkhorn_fwd,
)
from tile_kernels.quant.norm_forward_kernel import (
    norm_forward,
    norm_forward_and_per_token_cast,
)


def _validate_mega_mhc_inputs(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_mult: int,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    new_residual: torch.Tensor,
    new_prev_mix: torch.Tensor,
    new_post_mix: torch.Tensor,
    new_comb_res_mix: torch.Tensor,
    y_bf16: Optional[torch.Tensor],
    y_fp8: Optional[torch.Tensor],
    y_gemm_sf: Optional[torch.Tensor],
    y_routed_sf: Optional[torch.Tensor],
    y_shared_sf: Optional[torch.Tensor],
    shared_sf_block_m: int,
) -> tuple[int, int]:
    if hc_mult != 4:
        raise RuntimeError(f'hc_mult must be 4, got {hc_mult}')
    if num_sinkhorn_iters <= 0:
        raise RuntimeError(f'num_sinkhorn_iters must be positive, got {num_sinkhorn_iters}')
    if y_bf16 is None and y_fp8 is None:
        raise RuntimeError('Must provide at least one of y_bf16 or y_fp8')
    if y_shared_sf is not None:
        raise RuntimeError('a separate y_shared_sf is unsupported on Ascend')
    if shared_sf_block_m != 0:
        raise RuntimeError(f'shared_sf_block_m must be 0, got {shared_sf_block_m}')
    if y_fp8 is not None:
        if (y_gemm_sf is None) == (y_routed_sf is None):
            if y_gemm_sf is not None and y_routed_sf is not None:
                raise RuntimeError('Must provide only one of y_gemm_sf or y_routed_sf')
            raise RuntimeError('y_fp8 requires exactly one of y_gemm_sf or y_routed_sf')
    else:
        if y_gemm_sf is not None or y_routed_sf is not None:
            raise RuntimeError('y_fp8 requires exactly one of y_gemm_sf or y_routed_sf')

    num_tokens, hidden = x.shape
    if hidden <= 0 or hidden % 1024 != 0:
        raise RuntimeError(f'hidden must be a positive multiple of 1024, got {hidden}')

    num_hc_outputs = hc_mult * (hc_mult + 2)
    expected_specs = [
        ('x', x, (num_tokens, hidden), torch.bfloat16),
        ('residual', residual, (num_tokens, hc_mult, hidden), torch.bfloat16),
        ('shifted_prev_mix', shifted_prev_mix, (num_tokens, hc_mult, 1), torch.float32),
        ('post_mix', post_mix, (num_tokens, hc_mult, 1), torch.float32),
        ('comb_res_mix', comb_res_mix, (num_tokens, hc_mult, hc_mult), torch.float32),
        ('fn', fn, (num_hc_outputs, hc_mult * hidden), torch.float32),
        ('mix_scales', mix_scales, (3,), torch.float32),
        ('mix_bases', mix_bases, (num_hc_outputs,), torch.float32),
        ('rmsnorm_weight', rmsnorm_weight, (hidden,), torch.bfloat16),
        ('new_residual', new_residual, (num_tokens, hc_mult, hidden), torch.bfloat16),
        ('new_prev_mix', new_prev_mix, (num_tokens, hc_mult, 1), torch.float32),
        ('new_post_mix', new_post_mix, (num_tokens, hc_mult, 1), torch.float32),
        ('new_comb_res_mix', new_comb_res_mix, (num_tokens, hc_mult, hc_mult), torch.float32),
    ]
    if y_bf16 is not None:
        expected_specs.append(('y_bf16', y_bf16, (num_tokens, hidden), torch.bfloat16))
    if y_fp8 is not None:
        expected_specs.append(('y_fp8', y_fp8, (num_tokens, hidden), torch.float8_e4m3fn))

    device = x.device
    if device.type != 'npu':
        raise RuntimeError('tilelang_mega_mhc requires NPU tensors')
    for name, tensor, shape, dtype in expected_specs:
        if tensor.dtype != dtype:
            raise RuntimeError(f'{name} has an unexpected dtype: {tensor.dtype} != {dtype}')
        if tuple(tensor.shape) != shape:
            raise RuntimeError(f'{name} has an unexpected shape: {tuple(tensor.shape)} != {shape}')
        if tensor.device != device:
            raise RuntimeError(f'{name} device mismatch: {tensor.device} != {device}')
        if not tensor.is_contiguous():
            raise RuntimeError(f'{name} must be contiguous')

    sf_cols = hidden // 64
    if y_routed_sf is not None:
        if y_routed_sf.dtype != torch.int16:
            raise RuntimeError(f'y_routed_sf has an unexpected dtype: {y_routed_sf.dtype}')
        if tuple(y_routed_sf.shape) != (num_tokens, sf_cols) or not y_routed_sf.is_contiguous():
            raise RuntimeError('y_routed_sf must be contiguous row-major')
    if y_gemm_sf is not None:
        if y_gemm_sf.dtype != torch.int16:
            raise RuntimeError(f'y_gemm_sf has an unexpected dtype: {y_gemm_sf.dtype}')
        if tuple(y_gemm_sf.shape) != (num_tokens, sf_cols):
            raise RuntimeError('y_gemm_sf must be column-major')
        if y_gemm_sf.stride(0) != 1 or y_gemm_sf.stride(1) < num_tokens or y_gemm_sf.stride(1) % 4 != 0:
            raise RuntimeError('y_gemm_sf must be column-major')

    return num_tokens, hidden


def tilelang_mega_mhc(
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
    """Execute shifted mHC using composed Ascend TileLang kernels (without deep_gemm)."""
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

    # 1. hc_post: (x, residual, post_mix, comb_res_mix) -> new_residual [T, 4, H] BF16
    mhc_post_fwd(
        x.unsqueeze(0),
        residual.unsqueeze(0),
        post_mix.unsqueeze(0),
        comb_res_mix.unsqueeze(0),
        out=new_residual.unsqueeze(0),
    )

    # 2. hc_pre (shifted): (new_residual, shifted_prev_mix) -> norm_input [T, H] BF16
    norm_input = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    mhc_pre_apply_mix_fwd(new_residual, shifted_prev_mix.squeeze(-1), norm_input)

    # 3. hc_mixes (Prenorm GEMM + sqrsum): new_residual.view(T, 4*H) @ fn.T
    if prenorm_gemm_fn is not None:
        out_mul_splitted, sqrsum_splitted = prenorm_gemm_fn(new_residual.view(num_tokens, hc_hidden), fn)
        n_splits = out_mul_splitted.shape[0]
    else:
        n_splits = 1
        x_flat_f32 = new_residual.view(num_tokens, hc_hidden).float()
        old_allow_hf32 = torch.npu.matmul.allow_hf32
        torch.npu.matmul.allow_hf32 = False
        try:
            out_mul_splitted = (x_flat_f32 @ fn.mT).unsqueeze(0).contiguous()
        finally:
            torch.npu.matmul.allow_hf32 = old_allow_hf32
        sqrsum_splitted = x_flat_f32.square().sum(dim=-1).unsqueeze(0).contiguous()

    # 4. Reduce split-K partials + HC RMSNorm -> mixes [T, 24] FP32
    out_mul = torch.empty((num_tokens, 1, num_hc_outputs), dtype=torch.float32, device=device)
    sqrsum = torch.empty((num_tokens, 1), dtype=torch.float32, device=device)
    mixes = torch.empty((num_tokens, num_hc_outputs), dtype=torch.float32, device=device)
    mhc_reduce_partials_and_rmsnorm_fwd(
        out_mul_splitted.unsqueeze(2),
        sqrsum_splitted.unsqueeze(2),
        out_mul,
        sqrsum,
        mixes,
        rms_group_size=hc_hidden,
        rms_eps=hc_norm_eps,
        n_splits=n_splits,
    )

    # 5. Split mixes (scale/base/sigmoid) + Sinkhorn -> new_prev_mix, new_post_mix, new_comb_res_mix
    comb_raw = torch.empty((num_tokens, hc_mult, hc_mult), dtype=torch.float32, device=device)
    mhc_pre_split_mixes_fwd(
        mixes,
        mix_scales,
        mix_bases,
        new_prev_mix.squeeze(-1),
        new_post_mix.squeeze(-1),
        comb_raw.view(num_tokens, hc_mult * hc_mult),
        hc_post_scale,
        hc_pre_eps,
    )
    mhc_sinkhorn_fwd(comb_raw, new_comb_res_mix, num_sinkhorn_iters, sinkhorn_eps)

    # 6. RMSNorm + optional FP8 E4M3 quantization (with BF16-rounded input & packed UE8M0 int16 SF)
    if y_fp8 is None:
        norm_forward(
            norm_input,
            rmsnorm_weight,
            rmsnorm_eps,
            out_scale=rmsnorm_scale,
            out=y_bf16,
        )
    elif y_routed_sf is not None:
        norm_forward_and_per_token_cast(
            norm_input,
            rmsnorm_weight,
            rmsnorm_eps,
            fmt='e4m3',
            num_per_channels=32,
            out_scale=rmsnorm_scale,
            use_tma_aligned_col_major_sf=False,
            round_sf=True,
            use_packed_ue8m0=True,
            with_out_bf16=(y_bf16 is not None),
            out=(y_fp8, y_routed_sf),
            out_bf16=y_bf16,
        )
    else:
        (_, col_sf), _, _, _ = norm_forward_and_per_token_cast(
            norm_input,
            rmsnorm_weight,
            rmsnorm_eps,
            fmt='e4m3',
            num_per_channels=32,
            out_scale=rmsnorm_scale,
            use_tma_aligned_col_major_sf=True,
            round_sf=True,
            use_packed_ue8m0=True,
            with_out_bf16=(y_bf16 is not None),
            out=(y_fp8, None),
            out_bf16=y_bf16,
        )
        y_gemm_sf.copy_(col_sf)
