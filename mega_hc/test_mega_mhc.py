"""Standalone PyTorch-reference accuracy & API contract tests for TileLang mega_mhc (no deep_gemm)."""

import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if '/home/sym/dyw/TileKernels' not in sys.path:
    sys.path.insert(0, '/home/sym/dyw/TileKernels')

import torch
import torch_npu  # noqa: F401

from mega_mhc import tilelang_mega_mhc


def ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    bits = x.abs().float().view(torch.int)
    exp = ((bits // 2**23) % 256) + (bits % 2**23).bool().int()
    return (exp.clamp(1, 254) << 23).view(torch.float)


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.float(), y.float()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return 0.0
    sim = 2 * (x * y).sum() / denominator
    return (1 - sim).item()


def quantize_fp8(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden = y.shape
    assert hidden % 128 == 0
    groups = y.float().reshape(num_tokens, hidden // 32, 32)
    sf = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 448.0)
    y_fp8 = (groups * sf.reciprocal().unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(y)
    packed_sf = (sf.contiguous().view(torch.int32) // 2**23).to(torch.uint8).view(torch.int16)
    return y_fp8, packed_sf


def _sinkhorn_reference(value: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    value = value.softmax(dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


@torch.no_grad()
def mhc_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    rmsnorm_weight: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    shifted_prev_mix: torch.Tensor,
    sf_layout: str = 'col',
) -> dict[str, torch.Tensor]:
    assert sf_layout in ('col', 'row')
    new_residual = x.float().unsqueeze(1) * post_mix
    new_residual += torch.einsum('tij,tih->tjh', comb_res_mix, residual.float())
    new_residual = new_residual.bfloat16()
    norm_input = (new_residual.float() * shifted_prev_mix).sum(dim=1).bfloat16()

    if x.device.type == 'npu':
        old_allow_hf32 = torch.npu.matmul.allow_hf32
        torch.npu.matmul.allow_hf32 = False
    try:
        mixes = new_residual.flatten(1).float() @ fn.mT
    finally:
        if x.device.type == 'npu':
            torch.npu.matmul.allow_hf32 = old_allow_hf32

    hc_sqr_sum = new_residual.float().square().sum((1, 2))
    mixes *= torch.rsqrt(hc_sqr_sum / (hc_mult * x.size(1)) + hc_norm_eps).unsqueeze(1)
    scales = torch.cat((
        mix_scales[0].expand(hc_mult),
        mix_scales[1].expand(hc_mult),
        mix_scales[2].expand(hc_mult * hc_mult),
    ))
    mixes = mixes * scales + mix_bases
    new_prev_mix = mixes[:, :hc_mult].sigmoid().unsqueeze(2) + hc_pre_eps
    new_post_mix = (mixes[:, hc_mult : 2 * hc_mult].sigmoid() * hc_post_scale).unsqueeze(2)
    new_comb_res_mix = _sinkhorn_reference(
        mixes[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult),
        num_sinkhorn_iters,
        sinkhorn_eps,
    )

    norm_input_float = norm_input.float()
    y_fp32 = (
        norm_input_float
        * torch.rsqrt(norm_input_float.square().mean(1) + rmsnorm_eps).unsqueeze(1)
        * (rmsnorm_weight.float() * rmsnorm_scale)
    )
    y_bf16 = y_fp32.bfloat16()
    y_fp8, y_fp8_sf = quantize_fp8(y_bf16)
    return {
        'new_residual': new_residual,
        'new_prev_mix': new_prev_mix,
        'new_post_mix': new_post_mix,
        'new_comb_res_mix': new_comb_res_mix,
        'y_bf16': y_bf16,
        'y_fp8': y_fp8,
        'y_sf': y_fp8_sf,
    }


def make_inputs(num_tokens: int, hidden: int, seed: int, *, device: str = 'npu'):
    hc_mult = 4
    num_hc_outputs = hc_mult * (hc_mult + 2)
    generator = torch.Generator(device=device).manual_seed(seed)

    def randn(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    inputs = dict(
        x=randn((num_tokens, hidden), torch.bfloat16),
        residual=randn((num_tokens, hc_mult, hidden), torch.bfloat16),
        post_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid(),
        comb_res_mix=torch.rand((num_tokens, hc_mult, hc_mult), device=device, generator=generator),
        shifted_prev_mix=randn((num_tokens, hc_mult, 1), torch.float).sigmoid(),
        fn=randn((num_hc_outputs, hc_mult * hidden), torch.float).mul_(1e-2),
        mix_scales=randn((3,), torch.float).mul_(0.1),
        mix_bases=randn((num_hc_outputs,), torch.float).mul_(0.1),
        rmsnorm_weight=randn((hidden,), torch.float).mul_(0.1).add_(1).bfloat16(),
        hc_mult=hc_mult,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=20,
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    for _ in range(3):
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-1, keepdim=True)
        inputs['comb_res_mix'] /= inputs['comb_res_mix'].sum(-2, keepdim=True)
    duplicates = tuple(i for i in (63, 64, 511, 512, num_tokens - 1) if 0 < i < num_tokens)
    for name in ('x', 'residual', 'post_mix', 'comb_res_mix', 'shifted_prev_mix'):
        if duplicates:
            inputs[name][list(set(duplicates))] = inputs[name][0].clone()
    return inputs, duplicates


def make_outputs(inputs, sf_layout: str, output_mode: str = 'both'):
    assert sf_layout in ('col', 'row') and output_mode in ('both', 'bf16', 'fp8')
    num_tokens, hidden = inputs['x'].shape
    outputs = dict(
        new_residual=torch.empty_like(inputs['residual']),
        new_prev_mix=torch.empty_like(inputs['shifted_prev_mix']),
        new_post_mix=torch.empty_like(inputs['post_mix']),
        new_comb_res_mix=torch.empty_like(inputs['comb_res_mix']),
        y_bf16=torch.empty_like(inputs['x']) if output_mode != 'fp8' else None,
        y_fp8=torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device=inputs['x'].device)
        if output_mode != 'bf16'
        else None,
    )
    if output_mode != 'bf16':
        outputs['y_routed_sf' if sf_layout == 'row' else 'y_gemm_sf'] = torch.empty_strided(
            (num_tokens, hidden // 64),
            (hidden // 64, 1) if sf_layout == 'row' else (1, (num_tokens + 3) // 4 * 4),
            dtype=torch.int16,
            device=inputs['x'].device,
        )
    return outputs


def logical_outputs(outputs):
    return {
        'y_sf' if name in ('y_gemm_sf', 'y_routed_sf') else name: tensor
        for name, tensor in outputs.items()
        if tensor is not None
    }


def assert_bitwise_equal(actual, expected, label):
    expected = logical_outputs(expected)
    for name, tensor in logical_outputs(actual).items():
        assert torch.equal(tensor.contiguous().view(torch.uint8), expected[name].contiguous().view(torch.uint8)), (
            label,
            name,
        )


def check_correctness(actual, reference, case):
    assert actual.keys() == reference.keys(), case
    diffs = []
    for name, tensor in actual.items():
        ref = reference[name]
        assert tensor.shape == ref.shape and tensor.dtype == ref.dtype, (case, name)
        if tensor.dtype == torch.int16:
            tensor, ref = tensor.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
        diff = float(calc_diff(tensor, ref))
        assert diff < (2e-4 if name == 'y_fp8' else 5e-5), (case, name, diff)
        diffs.append(diff)
    return diffs


@torch.no_grad()
def test_api_contract(device: str = 'npu') -> None:
    def expect_error(inputs, outputs, message, **overrides):
        try:
            tilelang_mega_mhc(**{**inputs, **outputs, **overrides})
        except (RuntimeError, TypeError) as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError(f'Expected error: {message}')

    inputs, _ = make_inputs(65, 5120, 2026, device=device)
    outputs = make_outputs(inputs, 'col')
    for overrides, message in (
        ({'y_bf16': None, 'y_fp8': None, 'y_gemm_sf': None}, 'provide at least one'),
        ({'y_fp8': None}, 'y_fp8 requires exactly one'),
        ({'y_gemm_sf': None}, 'y_fp8 requires exactly one'),
        ({'y_routed_sf': outputs['y_gemm_sf']}, 'provide only one'),
        ({'y_shared_sf': outputs['y_gemm_sf']}, 'a separate y_shared_sf is unsupported'),
        ({'shared_sf_block_m': 128}, 'shared_sf_block_m must be 0'),
        ({'hc_mult': 3}, 'hc_mult must be 4'),
        ({'num_sinkhorn_iters': 0}, 'num_sinkhorn_iters must be positive'),
    ):
        expect_error(inputs, outputs, message, **overrides)

    for output_mode in ('both', 'bf16', 'fp8'):
        before = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        col_out = make_outputs(inputs, 'col', output_mode)
        row_out = make_outputs(inputs, 'row', output_mode)
        tilelang_mega_mhc(**{**inputs, **col_out})
        tilelang_mega_mhc(**{**inputs, **row_out})
        torch.npu.synchronize()
        assert_bitwise_equal(col_out, logical_outputs(row_out), f'row/col SF {output_mode}')
        assert_bitwise_equal(before, inputs, f'input preservation {output_mode}')

    empty, _ = make_inputs(0, 5120, 2026, device=device)
    for sf_layout in ('col', 'row'):
        assert tilelang_mega_mhc(**{**empty, **make_outputs(empty, sf_layout)}) is None
    print('API contract: OK', flush=True)


@torch.no_grad()
def test_correctness(device: str = 'npu') -> None:
    print('=== Correctness Sweep (vs PyTorch Reference, No deep_gemm) ===', flush=True)
    cases = [
        (sf, T, H)
        for sf in ('row', 'col')
        for H in (5120, 7168)
        for T in (1, 64, 65, 128, 256, 1025, 4096)
    ]
    for idx, (sf_layout, T, H) in enumerate(cases):
        inputs, duplicates = make_inputs(T, H, 2026 + idx, device=device)
        outputs = make_outputs(inputs, sf_layout, 'both')
        ref = mhc_reference(**inputs, sf_layout=sf_layout)
        tilelang_mega_mhc(**{**inputs, **outputs})
        torch.npu.synchronize()
        actual = logical_outputs(outputs)
        diffs = check_correctness(actual, ref, (sf_layout, T, H))
        for tok in duplicates:
            assert_bitwise_equal(
                {k: v[tok] for k, v in actual.items()},
                {k: v[0] for k, v in actual.items()},
                f'dup tok {tok}',
            )
        print(f'PASS {sf_layout:3s} T={T:4d} H={H}: max_diff={max(diffs):.2e}', flush=True)
    print('ALL 28 ACCURACY TESTS PASSED!', flush=True)


if __name__ == '__main__':
    torch.npu.set_device(0)
    test_api_contract()
    test_correctness()
