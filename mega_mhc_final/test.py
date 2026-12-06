"""最简 Mega mHC 精度验证 + msprof op 性能测试与 BWU 解析脚本。

用法：
  1) 精度验证（默认 T=4096, H=7168）:
       python3 test.py --mode acc
  2) 供 msprof op 采集的极简调用（先冷 L2 刷清，再执行一次 mega_mhc_fused）:
       python3 test.py --mode prof --tokens 4096 --hidden 7168
  3) 解析 msprof op 输出目录，自动打印各核 Task Duration、物理 BWU 与逻辑有效 BWU:
       python3 test.py --parse-msprof ./msprof_out --tokens 4096 --hidden 7168
"""

import argparse
import csv
import glob
import os
import torch
import torch_npu  # noqa: F401

from mega_mhc_kernel import mega_mhc_fused


def calc_logical_hbm_bytes(T: int, H: int, M: int = 4) -> int:
    """计算 Mega mHC 算子输入输出的最小逻辑 HBM 访存字节数（不含中间 scratch 重读）。"""
    N = M * (M + 2)  # 24
    return (
        T * H * 2              # x (bf16, R)
        + T * M * H * 2        # residual (bf16, R)
        + H * 2                # rmsnorm_weight (bf16, R)
        + N * (M * H) * 4      # fn (fp32, R)
        + T * N * 4            # prev/post/comb mixes in (fp32, R)
        + T * M * H * 2        # new_residual (bf16, W)
        + T * H * 2            # y_bf16 (bf16, W)
        + T * H * 1            # y_fp8 (fp8, W)
        + T * (H // 32) * 1    # y_routed_sf (ue8m0 uint8, W)
        + T * N * 4            # new_prev/post/comb mixes out (fp32, W)
    )


def make_inputs_and_outputs(T: int, H: int, M: int = 4, seed: int = 2026, device: str = 'npu'):
    N = M * (M + 2)
    gen = torch.Generator(device=device).manual_seed(seed)
    randn = lambda shape, dtype: torch.randn(shape, dtype=dtype, device=device, generator=gen)

    comb = torch.rand((T, M, M), device=device, generator=gen)
    for _ in range(3):
        comb /= comb.sum(-1, keepdim=True)
        comb /= comb.sum(-2, keepdim=True)

    inputs = dict(
        x=randn((T, H), torch.bfloat16),
        residual=randn((T, M, H), torch.bfloat16),
        shifted_prev_mix=randn((T, M, 1), torch.float32).sigmoid(),
        post_mix=randn((T, M, 1), torch.float32).sigmoid(),
        comb_res_mix=comb,
        fn=randn((N, M * H), torch.float32).mul_(1e-2),
        mix_scales=randn((3,), torch.float32).mul_(0.1),
        mix_bases=randn((N,), torch.float32).mul_(0.1),
        hc_mult=M,
        hc_norm_eps=2e-5,
        hc_pre_eps=3e-4,
        hc_post_scale=1.25,
        sinkhorn_eps=2e-6,
        num_sinkhorn_iters=20,
        rmsnorm_weight=randn((H,), torch.float32).mul_(0.1).add_(1.0).bfloat16(),
        rmsnorm_eps=7e-6,
        rmsnorm_scale=1.25,
    )
    outputs = dict(
        new_residual=torch.empty_like(inputs['residual']),
        new_prev_mix=torch.empty_like(inputs['shifted_prev_mix']),
        new_post_mix=torch.empty_like(inputs['post_mix']),
        new_comb_res_mix=torch.empty_like(inputs['comb_res_mix']),
        y_bf16=torch.empty((T, H), dtype=torch.bfloat16, device=device),
        y_fp8=torch.empty((T, H), dtype=torch.float8_e4m3fn, device=device),
        y_routed_sf=torch.empty((T, H // 64), dtype=torch.int16, device=device),  # row-major packed UE8M0
    )
    return inputs, outputs


def torch_ref(inputs):
    """纯 PyTorch 参考实现，用于验证数值精度。"""
    x_f = inputs['x'].float()
    res_f = inputs['residual'].float()
    post = inputs['post_mix'].float()
    comb = inputs['comb_res_mix'].float()
    prev = inputs['shifted_prev_mix'].float()

    # 1. hc_post -> BF16
    new_res = (torch.einsum('tmh,tmn->tnh', res_f, comb) + post * x_f.unsqueeze(1)).bfloat16()
    nr_f = new_res.float()

    # 2. shifted hc_pre -> BF16 -> RMSNorm -> BF16
    norm_in = (prev * nr_f).sum(dim=1).bfloat16().float()
    rstd = torch.rsqrt(norm_in.square().mean(dim=-1, keepdim=True) + inputs['rmsnorm_eps'])
    y_bf16 = (norm_in * rstd * (inputs['rmsnorm_weight'].float() * inputs['rmsnorm_scale'])).bfloat16()

    # 3. FP8 E4M3 per-32 UE8M0 quantization
    y_g = y_bf16.float().view(y_bf16.shape[0], -1, 32)
    amax = y_g.abs().amax(dim=-1).clamp_min(1e-4) / 448.0
    bits = amax.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    sf_u8 = exp.clamp(0, 254).to(torch.uint8)
    scale = torch.ldexp(torch.ones_like(amax), exp - 127)
    y_fp8 = (y_g / scale.unsqueeze(-1)).reshape_as(y_bf16).to(torch.float8_e4m3fn)

    # 4. Prenorm GEMM + HC RMS + Split + 20-step Sinkhorn
    flat = nr_f.view(nr_f.shape[0], -1)
    hc_rstd = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + inputs['hc_norm_eps'])
    mixes = (flat @ inputs['fn'].float().T) * hc_rstd
    s = inputs['mix_scales'].float()
    b = inputs['mix_bases'].float()
    new_prev = (torch.sigmoid(mixes[:, 0:4] * s[0] + b[0:4]) + inputs['hc_pre_eps']).unsqueeze(-1)
    new_post = (torch.sigmoid(mixes[:, 4:8] * s[1] + b[4:8]) * inputs['hc_post_scale']).unsqueeze(-1)
    c = (mixes[:, 8:24] * s[2] + b[8:24]).view(-1, 4, 4)
    c = torch.softmax(c, dim=-1) + inputs['sinkhorn_eps']
    c = c / (c.sum(dim=-2, keepdim=True) + inputs['sinkhorn_eps'])
    for _ in range(inputs['num_sinkhorn_iters'] - 1):
        c = c / (c.sum(dim=-1, keepdim=True) + inputs['sinkhorn_eps'])
        c = c / (c.sum(dim=-2, keepdim=True) + inputs['sinkhorn_eps'])
    return dict(
        new_residual=new_res, new_prev_mix=new_prev, new_post_mix=new_post,
        new_comb_res_mix=c, y_bf16=y_bf16, y_fp8=y_fp8, y_routed_sf=sf_u8.view(torch.int16),
    )


@torch.no_grad()
def run_acc(T: int, H: int):
    print(f'[ACC] Testing mega_mhc_fused (T={T}, H={H}, hc_mult=4, row-major)...')
    inputs, outputs = make_inputs_and_outputs(T, H)
    ref = torch_ref(inputs)
    mega_mhc_fused(**inputs, **outputs)
    torch.npu.synchronize()

    all_ok = True
    for k in ('new_residual', 'new_prev_mix', 'new_post_mix', 'new_comb_res_mix', 'y_bf16', 'y_fp8', 'y_routed_sf'):
        a = outputs[k].view(torch.uint8).float() if k == 'y_routed_sf' else outputs[k].float()
        b = ref[k].view(torch.uint8).float() if k == 'y_routed_sf' else ref[k].float()
        max_diff = (a - b).abs().max().item()
        cos_diff = 1.0 - torch.nn.functional.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0, eps=1e-12).item()
        tol = 2e-4 if k == 'y_fp8' else 5e-5
        ok = (max_diff == 0.0) if k == 'y_routed_sf' else (cos_diff < tol)
        all_ok = all_ok and ok
        print(f'  {k:18s}: cos_diff = {cos_diff:.3e} | max_diff = {max_diff:.3e}  ({"PASS" if ok else "FAIL"})')
    assert all_ok, 'Accuracy check FAILED!'
    print('[ACC] ALL PASS!')


@torch.no_grad()
def run_prof(T: int, H: int, warmup: int = 1, iters: int = 1):
    inputs, outputs = make_inputs_and_outputs(T, H)
    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.float32, device='npu')

    # Warmup（确保 JIT 编译完成，不污染 msprof 采集）
    for _ in range(warmup):
        mega_mhc_fused(**inputs, **outputs)
    torch.npu.synchronize()

    # 正式运行（每次前刷清 256 MB L2 Cache）
    times_us = []
    for _ in range(iters):
        flush_buf.zero_()
        torch.npu.synchronize()
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        mega_mhc_fused(**inputs, **outputs)
        e.record()
        torch.npu.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)

    logical_mb = calc_logical_hbm_bytes(T, H) / 1e6
    med_us = sorted(times_us)[len(times_us) // 2]
    bw_gbps = (logical_mb / 1e3) / (med_us / 1e6)
    print(f'[PROF Event] T={T}, H={H} | Logical={logical_mb:.2f} MB | Event={med_us:.1f} us | Logical BW={bw_gbps:.1f} GB/s (Spec 4TB/s BWU={bw_gbps/4000*100:.1f}%)')


def _safe_float(v: str) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def parse_msprof(out_dir: str, T: int, H: int, spec_bw_gbps: float = 4000.0):
    """解析 msprof op 输出目录中的 OpBasicInfo_*.csv 与 Memory_*.csv 并计算 BWU。"""
    opprof_dirs = sorted(glob.glob(os.path.join(out_dir, 'OPPROF_*')))
    search_root = opprof_dirs[-1] if opprof_dirs else out_dir
    print(f'\n[MSPROF PARSE] Scanning: {search_root}')

    basic_files = sorted(glob.glob(os.path.join(search_root, '**', 'OpBasicInfo_*.csv'), recursive=True))
    if not basic_files:
        print('  [WARN] 未找到 OpBasicInfo_*.csv')
        return

    target_keywords = ('mhc_post_pre_norm_quant', 'tf32_hc_prenorm_gemm', 'mhc_shifted_mix_epilogue')
    latest = {}
    for bf in basic_files:
        with open(bf, newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                name = (row.get('Op Name') or row.get('Name') or '').strip()
                dur = _safe_float(row.get('Task Duration(us)') or row.get('Task Duration') or '0')
                for kw in target_keywords:
                    if kw in name and dur > 0:
                        latest[kw] = (name, dur, os.path.dirname(bf))

    if not latest:
        print('  [WARN] 未匹配到 mega_mhc 内核记录')
        return

    print('\n--- Per-Kernel msprof op (OpBasicInfo_*.csv + Memory_*.csv) ---')
    total_us = 0.0
    total_pmu_rd_kb = 0.0
    total_pmu_wr_kb = 0.0
    for kw in target_keywords:
        if kw not in latest:
            continue
        name, dur_us, kdir = latest[kw]
        total_us += dur_us
        rd_kb, wr_kb = 0.0, 0.0
        mcsvs = sorted(glob.glob(os.path.join(kdir, 'Memory_*.csv')))
        if mcsvs:
            with open(mcsvs[0], newline='', encoding='utf-8-sig') as mf:
                for mrow in csv.DictReader(mf):
                    rd_kb += _safe_float(mrow.get('read_main_memory_datas(KB)', '0'))
                    wr_kb += _safe_float(mrow.get('write_main_memory_datas(KB)', '0'))
        total_pmu_rd_kb += rd_kb
        total_pmu_wr_kb += wr_kb
        tot_mb = (rd_kb + wr_kb) / 1000.0
        kbw = (tot_mb / 1e3) / (dur_us / 1e6) if dur_us > 0 else 0.0
        print(f'  {name:46s} | {dur_us:7.2f} us | PMU R={rd_kb/1e3:6.1f} MB W={wr_kb/1e3:6.1f} MB | BW={kbw:7.1f} GB/s (Spec={kbw/spec_bw_gbps*100:4.1f}%)')

    logical_mb = calc_logical_hbm_bytes(T, H) / 1e6
    pmu_total_mb = (total_pmu_rd_kb + total_pmu_wr_kb) / 1000.0
    log_bw = (logical_mb / 1e3) / (total_us / 1e6)
    pmu_bw = (pmu_total_mb / 1e3) / (total_us / 1e6)

    print('\n--- Mega mHC End-to-End BWU Summary ---')
    print(f'  Shape:                      T={T}, H={H}, hc_mult=4 (row-major)')
    print(f'  Sum Task Duration:          {total_us:.2f} us')
    print(f'  [1] Logical HBM Total:      {logical_mb:6.1f} MB -> Effective BW = {log_bw:7.1f} GB/s | Spec BWU (4TB/s) = {log_bw/spec_bw_gbps*100:5.1f}%')
    print(f'  [2] PMU Memory.csv Total:   {pmu_total_mb:6.1f} MB -> Physical  BW = {pmu_bw:7.1f} GB/s | Spec BWU (4TB/s) = {pmu_bw/spec_bw_gbps*100:5.1f}%')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['acc', 'prof'], default='acc')
    ap.add_argument('--tokens', type=int, default=4096)
    ap.add_argument('--hidden', type=int, default=7168)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--iters', type=int, default=1)
    ap.add_argument('--parse-msprof', type=str, default='')
    args = ap.parse_args()

    if args.parse_msprof:
        parse_msprof(args.parse_msprof, args.tokens, args.hidden)
    elif args.mode == 'acc':
        run_acc(args.tokens, args.hidden)
    else:
        run_prof(args.tokens, args.hidden, warmup=args.warmup, iters=args.iters)
