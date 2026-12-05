"""2 核 `@T.macro` 融合版 TileLang Mega mHC 独立精度与契约测试脚本（对标 PyTorch 真值）。

特点：
  - 默认仅测试 API 契约与全量 28 组 shape 的数值精度（无需安装 `deep_gemm`）。
  - 复用 `test_mega_mhc.py` 中的 PyTorch 参考实现 `mhc_reference` 与验收阈值
    （`y_fp8 < 2e-4`，其余所有输出 `< 5e-5`）。
  - 如需同时运行冷 L2 FFTS 耗时测试，可加 `--bench` 参数（需环境中存在 Harness `torch_npu_measure.py`）。

用法：
  python3 test_mega_mhc_fused.py          # 仅测 API 契约 + 28 组精度（推荐日常开发回归）
  python3 test_mega_mhc_fused.py --bench  # 精度通过后追加冷 L2 FFTS 性能测试
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
import torch_npu  # noqa: F401

from mega_mhc_single import tilelang_mega_mhc_single as tilelang_mega_mhc_fused
from test_mega_mhc import (
    assert_bitwise_equal,
    check_correctness,
    logical_outputs,
    make_inputs,
    make_outputs,
    mhc_reference,
)


@torch.no_grad()
def test_api_contract(device: str = 'npu') -> None:
    """校验输入/输出契约、非法参数报错、三种输出模式（both/bf16/fp8）、row/col SF 一致性及 T==0。"""
    def expect_error(inputs, outputs, message, **overrides):
        try:
            tilelang_mega_mhc_fused(**{**inputs, **outputs, **overrides})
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

    # 校验 both / bf16 / fp8 三种模式：row 与 col SF 逻辑结果逐比特一致、且不篡改输入张量
    for output_mode in ('both', 'bf16', 'fp8'):
        before = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        col_out = make_outputs(inputs, 'col', output_mode)
        row_out = make_outputs(inputs, 'row', output_mode)
        tilelang_mega_mhc_fused(**{**inputs, **col_out})
        tilelang_mega_mhc_fused(**{**inputs, **row_out})
        torch.npu.synchronize()
        assert_bitwise_equal(col_out, logical_outputs(row_out), f'row/col SF {output_mode}')
        assert_bitwise_equal(before, inputs, f'input preservation {output_mode}')

    # 边界用例：T == 0 应直接返回 None
    empty, _ = make_inputs(0, 5120, 2026, device=device)
    for sf_layout in ('col', 'row'):
        assert tilelang_mega_mhc_fused(**{**empty, **make_outputs(empty, sf_layout)}) is None
    print('Fused API contract: OK', flush=True)


@torch.no_grad()
def test_correctness(device: str = 'npu') -> None:
    """全量 28 组 shape 精度扫测（对标 PyTorch mhc_reference，含重复 token 确定性校验）。"""
    print('=== 1-Big-Kernel MixedKernel TileLang mega_mhc Correctness (vs PyTorch Reference) ===', flush=True)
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
        tilelang_mega_mhc_fused(**{**inputs, **outputs})
        torch.npu.synchronize()
        actual = logical_outputs(outputs)
        diffs = check_correctness(actual, ref, (sf_layout, T, H))
        # 验证相同输入 token 在不同 batch 位置产生逐比特一致的输出
        for tok in duplicates:
            assert_bitwise_equal(
                {k: v[tok] for k, v in actual.items()},
                {k: v[0] for k, v in actual.items()},
                f'dup tok {tok}',
            )
        print(f'FUSED PASS {sf_layout:3s} T={T:4d} H={H}: max_diff={max(diffs):.2e}', flush=True)
    print('ALL 28 FUSED ACCURACY TESTS PASSED!', flush=True)


@torch.no_grad()
def bench_ffts(device: str = 'npu') -> None:
    """可选冷 L2 FFTS 性能采集（逐核耗时 + 设备总 span + 逻辑带宽）。"""
    import statistics
    import struct
    import tempfile
    from pathlib import Path

    harness_scripts = '/home/sym/dyw/DeepGEMM-Ascend/.agents/skills/harness-develop/scripts'
    if harness_scripts not in sys.path:
        sys.path.insert(0, harness_scripts)
    from torch_npu_measure import capture_profile
    from profile_parser import _resolve_kernel_names

    print('\n=== 1-Big-Kernel MixedKernel TileLang mega_mhc FFTS Benchmark (Cold L2) ===', flush=True)
    l2_flush = torch.empty((64 * 1024 * 1024,), dtype=torch.int32, device=device)
    for sf_layout, T, H in [
        ('row', 64, 5120),
        ('row', 256, 5120),
        ('row', 1025, 5120),
        ('row', 4096, 5120),
        ('row', 64, 7168),
        ('row', 4096, 7168),
        ('col', 4096, 7168),
    ]:
        inputs, _ = make_inputs(T, H, 2026, device=device)
        outputs = make_outputs(inputs, sf_layout, 'both')
        for _ in range(3):
            tilelang_mega_mhc_fused(**{**inputs, **outputs})
        torch.npu.synchronize()

        iter_totals, iter_spans, per_k = [], [], {}
        with tempfile.TemporaryDirectory(prefix='fused_mhc_') as tmpdir:
            for i in range(5):
                l2_flush.zero_()
                torch.npu.synchronize()
                out_dir = Path(tmpdir) / f'rep_{i}'
                with capture_profile(out_dir) as prof:
                    tilelang_mega_mhc_fused(**{**inputs, **outputs})
                    torch.npu.synchronize()
                    prof.step()
                seq_to_name = _resolve_kernel_names(out_dir)
                iter_k, min_ts, max_ts, sum_ns = {}, None, None, 0
                for path in out_dir.rglob('ffts_profile*'):
                    if path.name.endswith('.done') or path.stat().st_size == 0:
                        continue
                    data = path.read_bytes()
                    for off in range(0, len(data) - len(data) % 128, 128):
                        vals = struct.unpack_from('<16q', data, off)
                        if vals[1] == 0:
                            continue
                        t0, t1 = vals[14], vals[15]
                        if t1 < t0:
                            continue
                        seq = (vals[0] >> 32) & 65535
                        name = seq_to_name.get(seq, f'seq_{seq}')
                        iter_k[name] = iter_k.get(name, 0.0) + (t1 - t0) / 1000.0
                        sum_ns += t1 - t0
                        min_ts = t0 if min_ts is None else min(min_ts, t0)
                        max_ts = t1 if max_ts is None else max(max_ts, t1)
                iter_totals.append(sum_ns / 1000.0)
                iter_spans.append((max_ts - min_ts) / 1000.0 if min_ts is not None else 0.0)
                for k, v in iter_k.items():
                    per_k.setdefault(k, []).append(v)

        med_total = statistics.median(iter_totals)
        med_span = statistics.median(iter_spans)
        actual = logical_outputs(outputs)
        logical_bytes = sum(t.numel() * t.element_size() for t in [*inputs.values(), *actual.values()] if isinstance(t, torch.Tensor))
        bw_span = logical_bytes / (med_span * 1e-6) / 1e9 if med_span > 0 else 0.0
        print(f'\n[{sf_layout:3s} T={T:4d} H={H}] span={med_span:6.1f} us | kernel_sum={med_total:6.1f} us | span_BW={bw_span:6.1f} GB/s', flush=True)
        for k, vs in sorted(per_k.items(), key=lambda kv: -statistics.median(kv[1])):
            mv = statistics.median(vs)
            print(f'    {k:55s}: {mv:6.1f} us', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', action='store_true', help='Run cold-L2 FFTS benchmark after accuracy tests')
    args = parser.parse_args()

    torch.npu.set_device(0)
    test_api_contract()
    test_correctness()
    if args.bench:
        bench_ffts()
