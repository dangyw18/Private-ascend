"""8-Node (64-Card EP64) Full Decode Performance Matrix (3-Group RMSNorm + Roofline MFU/BWU):
  1) AscendC_URMA   : Native DeepGEMM-Ascend URMA (RMSNorm)
  2) TileLang_E2_B0 : TileLang Stage 4 E2 Base (32:32, RMSNorm)
  3) TileLang_E2_B3 : TileLang Stage 4 E2 + Scalar kDispatched + 16:48 Coop48 Blk0..1 (RMSNorm)

Default 10-shape matrix covering batch={1,2,4,8,16} x seq_len={4,6,8}:
  T in [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
Produces 10 x 3 = 30 performance results with Ascend 950DT (32-AIC) Roofline MFU% & BWU%
(exact formulas from tilelang-harness roofline catalog: peak_mxfp8=865 TFLOPS, hbm_bw=4000 GB/s):
  - ep64_matrix_results.json
  - ep64_matrix_results.csv
  - ep64_matrix_summary.md

Usage (via run_ep64_matrix.sh):
  DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma \
    NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_matrix.sh
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

DEFAULT_SHAPES = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
SHAPE_BS_LABEL = {
    4: "B1xS4",
    8: "B1xS8/B2xS4",
    12: "B2xS6",
    16: "B2xS8/B4xS4",
    24: "B4xS6",
    32: "B4xS8/B8xS4",
    48: "B8xS6",
    64: "B8xS8/B16xS4",
    96: "B16xS6",
    128: "B16xS8",
}

# Ascend 950DT 32-AIC hardware peaks (exact values from tilelang-harness/targets/ascend):
#   peaks.json : devices["950dt"]["32"]["cube"]["mxfp8"] = 865 TFLOPS (865,000 GFLOPS)
#   catalog.mjs: family === '950dt' ? 4000 GB/s nominal HBM bandwidth
ASCEND950DT_32_AIC_CORES = 32
ASCEND950DT_32_PEAK_MXFP8_GFLOPS = 865_000.0
ASCEND950DT_32_HBM_BW_GBPS = 4_000.0
ASCEND950DT_32_RIDGE_FLOP_PER_BYTE = ASCEND950DT_32_PEAK_MXFP8_GFLOPS / ASCEND950DT_32_HBM_BW_GBPS  # 216.25


def compute_megamoe_roofline(
    T: int,
    E_local: int,
    K: int,
    SH: int,
    H: int,
    I: int,
    duration_us: float,
    has_rms_norm: bool = True,
    peak_gflops: float = ASCEND950DT_32_PEAK_MXFP8_GFLOPS,
    hbm_bw_gbps: float = ASCEND950DT_32_HBM_BW_GBPS,
) -> dict:
    """Compute per-rank Mega-MoE Roofline MFU% and BWU% matching tilelang-harness catalog.mjs.

    - Useful arithmetic ops (per rank, uniform routing avg M_routed = T*K, M_shared = T):
        ops = 6 * T * (K + SH) * H * I
      (Routed L1 [M_r, H]x[H, 2I] + Routed L2 [M_r, I]x[I, H] + Shared L1/L2)
    - Minimum theoretical off-chip traffic (per rank, HBM read + write):
        routed_w_bytes = E_local * 3 * H * I * (17 / 32)   # MXFP4 (0.5B) + 1B/32 UE8M0 SF
        shared_w_bytes = SH      * 3 * H * I * (33 / 32)   # MXFP8 (1.0B) + 1B/32 UE8M0 SF
        io_bytes       = T * H * (33 / 32 + 2) + (2 * H if has_rms_norm else 0)
        bytes_moved    = routed_w_bytes + shared_w_bytes + io_bytes
    - tilelang-harness catalog.mjs exact formulas (duration_ms = duration_us / 1e3):
        achieved_gflops = ops / (duration_ms * 1e6)
        achieved_gbps   = bytes_moved / (duration_ms * 1e6)
        mfu_pct         = 100.0 * achieved_gflops / peak_gflops
        bwu_pct         = 100.0 * achieved_gbps   / hbm_bw_gbps
    """
    ops = 6 * T * (K + SH) * H * I
    routed_w_bytes = (E_local * 3 * H * I * 17) // 32
    shared_w_bytes = (SH * 3 * H * I * 33) // 32
    io_bytes = (T * H * 33) // 32 + T * H * 2 + (2 * H if has_rms_norm else 0)
    bytes_moved = int(routed_w_bytes + shared_w_bytes + io_bytes)

    ai = (ops / bytes_moved) if bytes_moved > 0 else 0.0
    ridge = peak_gflops / hbm_bw_gbps
    bottleneck = "compute" if ai >= ridge else "memory"
    theo_compute_us = ops / (peak_gflops * 1e3)
    theo_memory_us = bytes_moved / (hbm_bw_gbps * 1e3)
    theo_floor_us = max(theo_compute_us, theo_memory_us)

    if duration_us is None or duration_us <= 0.0:
        return {
            "ops": ops,
            "bytes_moved": bytes_moved,
            "arithmetic_intensity": round(ai, 2),
            "bottleneck": bottleneck,
            "theoretical_floor_us": round(theo_floor_us, 2),
            "achieved_tflops": 0.0,
            "achieved_gbps": 0.0,
            "mfu_pct": 0.0,
            "bwu_pct": 0.0,
        }

    duration_ms = duration_us / 1000.0
    achieved_gflops = ops / (duration_ms * 1e6)
    achieved_gbps = bytes_moved / (duration_ms * 1e6)
    mfu_pct = 100.0 * achieved_gflops / peak_gflops
    bwu_pct = 100.0 * achieved_gbps / hbm_bw_gbps
    return {
        "ops": ops,
        "bytes_moved": bytes_moved,
        "arithmetic_intensity": round(ai, 2),
        "bottleneck": bottleneck,
        "theoretical_floor_us": round(theo_floor_us, 2),
        "achieved_tflops": round(achieved_gflops / 1000.0, 2),
        "achieved_gbps": round(achieved_gbps, 2),
        "mfu_pct": round(mfu_pct, 2),
        "bwu_pct": round(bwu_pct, 2),
    }


def resolve_cap_buckets(shapes: list[int], per_shape_cap: bool) -> dict[int, int]:
    """Map each runtime T to its compiled workspace capacity.

    Default (per_shape_cap=False):
      - T <= 96  -> cap=96  (exact workspace match with T=96 baseline)
      - T > 96   -> cap=max(shapes) (e.g. 128)
    Compiles only 2 cap buckets per TileLang variant instead of 10.
    """
    if per_shape_cap:
        return {t: t for t in shapes}
    max_t = max(shapes)
    return {t: (96 if t <= 96 else max_t) for t in shapes}


def get_mode_cfg(mode: str, post_scale: float) -> dict:
    if mode == "rmsnorm":
        return dict(
            label="RMSNorm",
            has_rms_norm=True,
            soft_clamp=False,
            shared_routed_post_scale=None,
            low_latency=True,
            combine_urma=True,
            use_sentinel_combine=True,
            dispatch_urma=True,
            dispatch_urma_experts=2,
        )
    if mode == "sglang":
        return dict(
            label="SGLang_GLM",
            has_rms_norm=False,
            soft_clamp=True,
            shared_routed_post_scale=post_scale,
            low_latency=True,
            combine_urma=True,
            use_sentinel_combine=True,
            dispatch_urma=True,
            dispatch_urma_experts=2,
        )
    raise ValueError(f"Unsupported mode: {mode}")


def write_summary_artifacts(results: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ep64_matrix_results.json"
    csv_path = out_dir / "ep64_matrix_results.csv"
    md_path = out_dir / "ep64_matrix_summary.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Flat 30-row CSV (10 shapes x 3 groups)
    fieldnames = [
        "T", "batch_seq", "cap", "routing", "backend", "mode",
        "max_us", "mean_us", "min_us", "spread_us", "r0_us",
        "mfu_pct", "bwu_pct", "achieved_tflops", "achieved_gbps",
        "ops", "bytes_moved", "arithmetic_intensity", "bottleneck", "theoretical_floor_us",
        "r0_aic_mad_pct", "r0_aiv_vec_pct", "r0_aiv_mte3_pct",
        "det_neq", "nan", "urma_rows", "neq_vs_b0", "neq_vs_ac", "cos_fp32", "rel_l2_fp32",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results["rows"]:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    meta = results["meta"]
    rf_spec = meta["roofline_spec"]
    lines = [
        f"# EP64 Mega-MoE 10-Shape x 3-Group Performance Matrix ({meta['mode'].upper()}: AscendC {meta['ascendc_combine_mode']} vs E2_B0 vs E2_B3)",
        "",
        f"- **Cluster**: `{meta['num_nodes']} nodes x {meta['local_world_size']} NPUs = {meta['num_ranks']} ranks` (`EP64`, `32 AIC / 64 AIV` per NPU)",
        f"- **Model Spec**: `E={meta['E']} (E_local={meta['E_local']}), K={meta['K']}, SH={meta['SH']}, H={meta['H']}, I={meta['I']}` | `has_rms_norm={meta['has_rms_norm']}`",
        f"- **Routing**: `{meta['routing']}` | **Warmups/Tests**: `{meta['warmups']}/{meta['tests']}`",
        f"- **Groups**:",
        f"  1. `AscendC_{meta['ascendc_combine_mode']}` (`deep_gemm.fp8_fp4_mega_moe`, `rms_mode={meta['ascendc_rms_mode']}`, `_C={meta.get('ascendc_c_file', 'N/A')}`)",
        f"  2. `E2_B0` (`TileLang E2 Base`: `32:32`, `dispatch_urma=E<2`, `combine_urma=True`, `has_rms_norm={meta['has_rms_norm']}`)",
        f"  3. `E2_B3` (`TileLang E2 + ScalarDispPub + Coop48 16:48 Blk0..1`, `has_rms_norm={meta['has_rms_norm']}`)",
        f"- **Roofline Spec (`tilelang-harness` `ascend950dt-32`)**:",
        f"  - `Peak_MXFP8 = {rf_spec['peak_mxfp8_tflops']:.0f} TFLOPS`, `HBM_BW = {rf_spec['hbm_bw_gbps']:.0f} GB/s`, `Ridge = {rf_spec['ridge_flop_per_byte']:.2f} FLOP/B`",
        f"  - `ops = 6 * T * (K + SH) * H * I`, `bytes_moved = E_local*3HI*(17/32) + SH*3HI*(33/32) + T*H*(33/32 + 2) + 2H`",
        f"  - `MFU% = 100 * (ops / (max_us * 1e3)) / 865000`, `BWU% = 100 * (bytes_moved / (max_us * 1e3)) / 4000`",
        "",
        "## 10-Shape x 3-Group Summary (Max Latency, MFU%, BWU%, Speedups)",
        "",
        "| T | (B,s) | Bound (AI) | AC Max (us) | AC MFU% | AC BWU% | B0 Max (us) | B0 MFU% | B0 BWU% | B3 Max (us) | B3 MFU% | B3 BWU% | B3-B0 | AC/B3 | Status (B3) |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for item in results["matrix"]:
        ac = item["ascendc"]
        b0 = item["e2_b0"]
        b3 = item["e2_b3"]
        rf_b3 = b3["roofline"]
        bound_s = f"{rf_b3['bottleneck'][:3]} ({rf_b3['arithmetic_intensity']:.0f})"
        if ac.get("skipped") or ac["max_us"] <= 0:
            ac_max_s = ac_mfu_s = ac_bwu_s = spd_s = "N/A"
        else:
            ac_rf = ac["roofline"]
            ac_max_s = f"{ac['max_us']:.2f}"
            ac_mfu_s = f"{ac_rf['mfu_pct']:.1f}%"
            ac_bwu_s = f"{ac_rf['bwu_pct']:.1f}%"
            spd_s = f"{ac['max_us'] / b3['max_us']:.4f}x"
        b0_rf = b0["roofline"]
        d_b3_b0 = f"{b3['max_us'] - b0['max_us']:+.2f}u"
        lines.append(
            f"| {item['T']} | {item['batch_seq']} | {bound_s} "
            f"| {ac_max_s} | {ac_mfu_s} | {ac_bwu_s} "
            f"| {b0['max_us']:.2f} | {b0_rf['mfu_pct']:.1f}% | {b0_rf['bwu_pct']:.1f}% "
            f"| **{b3['max_us']:.2f}** | **{rf_b3['mfu_pct']:.1f}%** | **{rf_b3['bwu_pct']:.1f}%** "
            f"| {d_b3_b0} | {spd_s} "
            f"| det={b3['det_neq']} nan={b3['nan']} neqB0={b3.get('neq_vs_b0', 0)} |"
        )

    lines.extend([
        "",
        "## Detailed Per-Group Breakdown (Mean / Spread / MAD% / VEC% / Achieved TFLOPS & GB/s)",
        "",
        "| T | Group | Max (us) | Mean (us) | Min (us) | Spread | MAD% | VEC% | TFLOPS | GB/s | MFU% | BWU% | Floor (us) | Det / NaN / Neq |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ])
    for item in results["matrix"]:
        T = item["T"]
        for g_label, g_data in [
            (f"AscendC_{meta['ascendc_combine_mode']}", item["ascendc"]),
            ("TileLang_E2_B0", item["e2_b0"]),
            ("TileLang_E2_B3", item["e2_b3"]),
        ]:
            if g_data.get("skipped") or g_data["max_us"] <= 0:
                continue
            rf = g_data["roofline"]
            st = (
                f"nan={g_data['nan']}"
                if g_label.startswith("AscendC")
                else f"det={g_data['det_neq']} nan={g_data['nan']} neqB0={g_data.get('neq_vs_b0', 0)} neqAC={g_data.get('neq_vs_ac', -1)}"
            )
            lines.append(
                f"| {T} | `{g_label}` | {g_data['max_us']:.2f} | {g_data['mean_us']:.2f} | {g_data['min_us']:.2f} "
                f"| {g_data['spread_us']:.2f} | {g_data['r0_aic_mad']:.1f}% | {g_data['r0_aiv_vec']:.1f}% "
                f"| {rf['achieved_tflops']:.1f} | {rf['achieved_gbps']:.0f} | {rf['mfu_pct']:.2f}% | {rf['bwu_pct']:.2f}% "
                f"| {rf['theoretical_floor_us']:.1f} | {st} |"
            )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, md_path


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_gemm
    from tilelang_mega_moe_stage4 import (
        Stage4WorkspaceLayout,
        UrmaChannelManager,
        build_mega_moe_stage4,
        ensure_urma_lib,
        transform_weights_stage4,
    )
    from stage4_ep64_proxy_bench import make_npu_fp4, make_npu_fp8
    from bench_ep64_stage4 import (
        bench_kernel_timing,
        gather_stats,
        init_dist,
        init_seed,
        make_ep64_topk,
        sum_all,
    )
    from test_stage4_glm_sglang_parity import verify_sampled_reference

    torch.npu.set_device(local_rank)
    if args.init_file:
        ws = args.num_nodes * args.local_world_size
        rk = args.node_rank * args.local_world_size + local_rank
        store = dist.FileStore(args.init_file, ws)
        dist.init_process_group(backend="hccl", store=store, world_size=ws, rank=rk)
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device("npu")
        torch.npu.set_device(local_rank)
        init_seed(42)
        rank, num_ranks, group = dist.get_rank(), dist.get_world_size(), dist.distributed_c10d._get_default_group()
    else:
        os.environ["RANK"] = str(args.node_rank)
        os.environ["WORLD_SIZE"] = str(args.num_nodes)
        os.environ["MASTER_ADDR"] = args.master_addr
        os.environ["MASTER_PORT"] = str(args.master_port)
        rank, num_ranks, group = init_dist(local_rank, args.local_world_size, seed=42)

    _w = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_w, group=group)
    torch.npu.synchronize()

    H, I, K, SH = 7168, 3072, 8, 1
    E = 576
    e_loc = E // num_ranks
    assert E % num_ranks == 0, f"E={E} not divisible by num_ranks={num_ranks}"
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6
    POST_SCALE = 2.5

    shapes = sorted(set(args.shapes))
    cap_map = resolve_cap_buckets(shapes, args.per_shape_cap)
    unique_caps = sorted(set(cap_map.values()))
    max_cap = max(unique_caps)
    mode_cfg = get_mode_cfg(args.mode, POST_SCALE)

    if rank == 0:
        print(
            f"[EP64-MATRIX 3-GROUP] world_size={num_ranks} ({args.num_nodes}x{args.local_world_size}), "
            f"E={E} (E_local={e_loc}), H={H}, I={I}, K={K}, SH={SH}\n"
            f"                      shapes={shapes} ({len(shapes)}x3={len(shapes)*3} pts) | caps={unique_caps} | "
            f"mode={args.mode} (has_rms_norm={mode_cfg['has_rms_norm']}) | routing={args.routing}\n"
            f"                      Roofline: Ascend 950DT 32-AIC (Peak_MXFP8=865 TFLOPS, HBM_BW=4000 GB/s, Ridge=216.25 FLOP/B)",
            flush=True,
        )

    # NFS-safe two-stage serialization for libtl_urma_channels.so
    if rank == 0:
        ensure_urma_lib()
    dist.barrier(group)
    if local_rank == 0 and rank != 0:
        ensure_urma_lib()
    dist.barrier(group)
    if local_rank != 0:
        ensure_urma_lib()
    dist.barrier(group)

    # Weights
    w1_raw = make_npu_fp4((e_loc, 2 * I, H), 30000 + rank)
    w2_raw = make_npu_fp4((e_loc, H, I), 31000 + rank)
    w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
    w1_t = (
        w1_t[0].reshape(-1, w1_t[0].shape[-2], w1_t[0].shape[-1]).contiguous(),
        w1_t[1].reshape(-1, w1_t[1].shape[-2], w1_t[1].shape[-1]).contiguous(),
    )
    w2_t = (
        w2_t[0].reshape(-1, w2_t[0].shape[-2], w2_t[0].shape[-1]).contiguous(),
        w2_t[1].reshape(-1, w2_t[1].shape[-2], w2_t[1].shape[-1]).contiguous(),
    )
    sh1_raw = make_npu_fp8((2 * SH * I, H), 34000)
    sh2_raw = make_npu_fp8((H, SH * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)

    run_ascendc = (
        (not args.skip_ascendc)
        and hasattr(deep_gemm, "fp8_fp4_mega_moe")
        and hasattr(deep_gemm, "transform_weights_for_mega_moe")
    )
    w1_ac = w2_ac = sh1_ac = sh2_ac = None
    if run_ascendc:
        w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
        sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)

    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    # Compile TileLang E2_B0 and E2_B3 kernels for each capacity bucket (local_rank 0 first)
    tl_b0_kernels = {}
    tl_b3_kernels = {}
    t_c0 = time.time()
    base_build_kw = dict(
        has_rms_norm=mode_cfg["has_rms_norm"],
        low_latency=mode_cfg["low_latency"],
        combine_urma=mode_cfg["combine_urma"],
        dispatch_urma=mode_cfg["dispatch_urma"],
        dispatch_urma_experts=mode_cfg["dispatch_urma_experts"],
        use_sentinel_combine=mode_cfg["use_sentinel_combine"],
        soft_clamp=mode_cfg["soft_clamp"],
        shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
        early_shared_l2=False,
        trace_offset_bytes=0,
    )

    def _compile_all():
        for cap_v in unique_caps:
            tl_b0_kernels[cap_v] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                opt_scalar_disp_pub=False, opt_coop_disp_aiv0=0, opt_coop_disp_blks=0,
                **base_build_kw,
            )
            tl_b3_kernels[cap_v] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                opt_scalar_disp_pub=True, opt_coop_disp_aiv0=16, opt_coop_disp_blks=0,
                **base_build_kw,
            )

    if local_rank == 0:
        _compile_all()
    dist.barrier(group)
    if local_rank != 0:
        _compile_all()
    dist.barrier(group)
    if rank == 0:
        print(
            f"[EP64-MATRIX 3-GROUP] Compiled/loaded {len(unique_caps) * 2} TileLang kernels "
            f"(E2_B0 + E2_B3, caps={unique_caps}) in {time.time() - t_c0:.2f}s",
            flush=True,
        )

    # Detect AscendC URMA (both Python API kwargs and C++ auto-URMA in DeepGEMM-Ascend)
    ac_urma_kwargs: dict = {}
    ac_extra_kwargs: dict = {}
    ac_urma_supported = False
    ac_sb_urma_kwargs: dict = {}
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    ac_sig_info: dict = {}
    if run_ascendc:
        try:
            sig_mm = inspect.signature(deep_gemm.fp8_fp4_mega_moe)
            sig_params = sig_mm.parameters
            ac_sig_info["fp8_fp4_mega_moe"] = str(sig_mm)
            for k_u in ("combine_urma", "urma_combine", "use_urma", "enable_urma", "urma"):
                if k_u in sig_params:
                    ac_urma_kwargs[k_u] = True
                    ac_urma_supported = True
                    break
            if not ac_urma_supported and "combine_mode" in sig_params:
                ac_urma_kwargs["combine_mode"] = "urma"
                ac_urma_supported = True
            for k_h in ("rank_hosts", "host_ids", "hosts"):
                if k_h in sig_params:
                    ac_urma_kwargs[k_h] = rank_hosts
            if mode_cfg["soft_clamp"] and "soft_clamp" in sig_params:
                ac_extra_kwargs["soft_clamp"] = True
            if mode_cfg["shared_routed_post_scale"] is not None and "shared_routed_post_scale" in sig_params:
                ac_extra_kwargs["shared_routed_post_scale"] = mode_cfg["shared_routed_post_scale"]
        except Exception as e:
            ac_sig_info["fp8_fp4_mega_moe_err"] = str(e)
        try:
            sig_sb = inspect.signature(deep_gemm.SymmBuffer.__init__)
            sb_params = sig_sb.parameters
            ac_sig_info["SymmBuffer.__init__"] = str(sig_sb)
            for k_u in ("combine_urma", "urma_combine", "use_urma", "enable_urma", "urma"):
                if k_u in sb_params:
                    ac_sb_urma_kwargs[k_u] = True
                    ac_urma_supported = True
                    break
            for k_h in ("rank_hosts", "host_ids", "hosts"):
                if k_h in sb_params:
                    ac_sb_urma_kwargs[k_h] = rank_hosts
            if "ranks_per_host" in sb_params:
                ac_sb_urma_kwargs["ranks_per_host"] = args.local_world_size
            if "local_world_size" in sb_params:
                ac_sb_urma_kwargs["local_world_size"] = args.local_world_size
        except Exception as e:
            ac_sig_info["SymmBuffer_err"] = str(e)
        dg_c_file = getattr(getattr(deep_gemm, "_C", None), "__file__", "") or ""
        dg_urma_hpp = Path(deep_gemm.__file__).resolve().parent / "include" / "deep_gemm" / "comm" / "urma.hpp"
        c_has_urma_sym = False
        if dg_c_file and Path(dg_c_file).is_file():
            try:
                c_has_urma_sym = b"UrmaChannels" in Path(dg_c_file).read_bytes()
            except Exception:
                pass
        ac_sig_info["_C_file"] = dg_c_file
        ac_sig_info["cpp_auto_urma"] = bool(dg_urma_hpp.is_file() and c_has_urma_sym)
        if ac_sig_info["cpp_auto_urma"]:
            ac_urma_supported = True

    tl_max_layout = tl_b0_kernels[max_cap][1]
    ac_bytes_max = (
        deep_gemm._C.get_symm_buffer_size_for_mega_moe(num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH)[0]
        if run_ascendc
        else 0
    )
    req_bytes = max(ac_bytes_max, tl_max_layout.num_aligned_bytes + 4096)

    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = None
    _raw_host_passed = False
    try:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes, rank_hosts)
        _raw_host_passed = True
        ac_urma_supported = True
    except TypeError:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)

    _ac_urma_init_ok = False
    _ac_urma_init_msg = "auto-URMA in C++ (no Python init_urma)"
    if hasattr(raw_handle, "init_urma"):
        ac_urma_supported = True
        try:
            raw_handle.init_urma(32, rank_hosts)
            _ac_urma_init_ok = True
            _ac_urma_init_msg = "init_urma(32, rank_hosts) OK"
        except TypeError:
            try:
                raw_handle.init_urma(32)
                _ac_urma_init_ok = True
                _ac_urma_init_msg = "init_urma(32) OK"
            except Exception as e2:
                _ac_urma_init_msg = f"init_urma(32) FAILED: {e2}"
        except Exception as e1:
            _ac_urma_init_msg = f"init_urma(32, rank_hosts) FAILED: {e1}"

    ascendc_combine_mode = (
        "URMA"
        if (ac_urma_supported and (_ac_urma_init_ok or not hasattr(raw_handle, "init_urma")))
        else ("SKIPPED" if not run_ascendc else "MTE")
    )
    torch.npu.synchronize()
    dist.barrier(group)

    sb_by_cap = {}
    if run_ascendc:
        sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
        for cap_v in reversed(unique_caps):
            sb_by_cap[cap_v] = deep_gemm.SymmBuffer(
                group, E, cap_v, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_urma_kwargs
            )

    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    urma_mgr = UrmaChannelManager(
        hccl_group_name=comm_name,
        buf_u8=buf_u8,
        rank_idx=rank,
        num_ranks=num_ranks,
        rank_hosts=rank_hosts,
        buffer_name="tl_ep64_matrix_bench",
    )
    torch.npu.synchronize()
    dist.barrier(group)

    if rank == 0:
        print(
            f"[EP64-MATRIX 3-GROUP] AscendC Diagnostics:\n"
            f"  deep_gemm._C  = {ac_sig_info.get('_C_file', 'N/A')} | cpp_auto_urma={ac_sig_info.get('cpp_auto_urma', False)}\n"
            f"  combine_mode  = {ascendc_combine_mode} | init_urma={_ac_urma_init_msg} | host_passed={_raw_host_passed}",
            flush=True,
        )
        if run_ascendc and ascendc_combine_mode != "URMA":
            print(
                f"[EP64-MATRIX 3-GROUP] WARNING: AscendC is NOT in URMA mode (mode={ascendc_combine_mode})! "
                f"Set DEEP_GEMM_PATH=/home/d00957057/DeepGEMM-Ascend-urma.",
                flush=True,
            )
    if args.require_ascendc_urma and run_ascendc and ascendc_combine_mode != "URMA":
        raise RuntimeError(
            f"--require-ascendc-urma set, but AscendC URMA was not activated (mode={ascendc_combine_mode})"
        )

    ac_use_rms_w = rms_w if mode_cfg["has_rms_norm"] else None
    ac_rms_mode = "RMSNorm" if mode_cfg["has_rms_norm"] else "NoRMSNorm"
    if run_ascendc and ac_use_rms_w is None:
        t_probe = shapes[0]
        sb_p = sb_by_cap[cap_map[t_probe]]
        xp, xpsf = make_npu_fp8((t_probe, H), 91000 + rank)
        idxp, wp = make_ep64_topk(t_probe, K, E, rank, args.routing, seed_offset=999)
        sb_p.buffer.zero_()
        sb_p.x[:t_probe].copy_(xp)
        sb_p.x_sf[:t_probe].copy_(xpsf)
        sb_p.topk_idx[:t_probe].copy_(idxp)
        sb_p.topk_weights[:t_probe].copy_(wp)
        torch.npu.synchronize()
        dist.barrier(group)
        y_p = torch.empty((t_probe, H), dtype=torch.bfloat16, device="npu")
        cum_p = torch.zeros((e_loc,), dtype=torch.int32, device="npu")
        try:
            deep_gemm.fp8_fp4_mega_moe(
                y_p, w1_ac, w2_ac, sb_p,
                shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
                cumulative_local_expert_recv_stats=cum_p,
                activation_clamp=CLAMP, rms_weight=None, rms_eps=EPS, low_latency=True,
                **ac_urma_kwargs, **ac_extra_kwargs,
            )
            torch.npu.synchronize()
        except Exception as e:
            if rank == 0:
                print(f"[EP64-MATRIX] NOTE: deep_gemm rejected rms_weight=None ({e}); falling back to rms_weight=rms_w.", flush=True)
            ac_use_rms_w = rms_w
            ac_rms_mode = "RMSNorm(fallback)"
        dist.barrier(group)

    def run_tl_one(kern_dict, cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w):
        kern, layout = kern_dict[cap_v]
        ws_slice = buf_u8[: layout.num_aligned_bytes]
        torch.npu.synchronize()
        dist.barrier(group)
        layout.init_workspace(ws_slice, use_sentinel=True)
        torch.npu.synchronize()
        dist.barrier(group)
        views = layout.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(t_idx)
        views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)

        y_first = torch.full((cap_v, H), float("nan"), dtype=torch.bfloat16, device="npu")
        y_tmp = torch.full((cap_v, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch(out_t):
            kern(
                ws_slice, peer_offsets,
                views["in_x"], views["in_x_sf"],
                views["r_l1_x"], views["r_l1_sf"],
                views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                rms_w, out_t, cum, T, rank, CLAMP, EPS,
                urma_mgr.device_channels_addr, urma_mgr.urma_rows,
            )

        launch(y_first)
        torch.npu.synchronize()
        dist.barrier(group)
        urma_rows_sum = int(sum_all(float(urma_mgr.urma_rows.sum().item()), group))

        det_neq = 0
        for _ in range(args.det_runs):
            y_tmp.fill_(float("nan"))
            launch(y_tmp)
            torch.npu.synchronize()
            dist.barrier(group)
            det_neq += int((y_first[:T].view(torch.int16) != y_tmp[:T].view(torch.int16)).sum().item())
        det_tot = int(sum_all(float(det_neq), group))
        nan_tot = int(
            sum_all(
                float((torch.isnan(y_first[:T].float()).sum() + torch.isinf(y_first[:T].float()).sum()).item()),
                group,
            )
        )

        p = bench_kernel_timing(
            lambda: launch(y_first),
            kernel_names="kernel",
            num_warmups=args.warmups,
            num_tests=args.tests,
            group=group,
        )
        p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
        rf = compute_megamoe_roofline(T, e_loc, K, SH, H, I, p_max, has_rms_norm=mode_cfg["has_rms_norm"])
        info = {
            "max_us": round(p_max, 2),
            "mean_us": round(p_mean, 2),
            "min_us": round(p_min, 2),
            "spread_us": round(p_max - p_min, 2),
            "r0_us": round(p.dur_us, 2),
            "r0_aic_mad": round(p.aic_mad * 100, 2),
            "r0_aiv_vec": round(p.aiv_vec * 100, 2),
            "r0_aiv_mte3": round(p.aiv_mte3 * 100, 2),
            "det_neq": det_tot,
            "nan": nan_tot,
            "urma_rows": urma_rows_sum,
            "roofline": rf,
        }
        return y_first[:T].clone(), info

    def run_ac_one(cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w):
        if not run_ascendc:
            return None, {
                "max_us": 0.0, "mean_us": 0.0, "min_us": 0.0, "spread_us": 0.0,
                "r0_us": 0.0, "r0_aic_mad": 0.0, "r0_aiv_vec": 0.0, "r0_aiv_mte3": 0.0,
                "det_neq": 0, "nan": 0, "skipped": True,
                "roofline": compute_megamoe_roofline(T, e_loc, K, SH, H, I, 0.0, has_rms_norm=mode_cfg["has_rms_norm"]),
            }
        sb_use = sb_by_cap[cap_v]
        torch.npu.synchronize()
        dist.barrier(group)
        sb_use.buffer.zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        sb_use.x[:T].copy_(x_fp8)
        sb_use.x_sf[:T].copy_(x_sf)
        sb_use.topk_idx[:T].copy_(t_idx)
        sb_use.topk_weights[:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)
        y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_ac = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch_ac():
            deep_gemm.fp8_fp4_mega_moe(
                y_ac, w1_ac, w2_ac, sb_use,
                shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
                cumulative_local_expert_recv_stats=cum_ac,
                activation_clamp=CLAMP, rms_weight=ac_use_rms_w, rms_eps=EPS, low_latency=True,
                **ac_urma_kwargs, **ac_extra_kwargs,
            )

        for _ in range(2):
            launch_ac()
        torch.npu.synchronize()
        dist.barrier(group)
        y_ref = y_ac.clone()
        nan_tot = int(
            sum_all(
                float((torch.isnan(y_ref.float()).sum() + torch.isinf(y_ref.float()).sum()).item()),
                group,
            )
        )

        p = bench_kernel_timing(
            launch_ac,
            kernel_names="mega_moe_impl",
            num_warmups=args.warmups,
            num_tests=args.tests,
            group=group,
        )
        p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
        rf = compute_megamoe_roofline(T, e_loc, K, SH, H, I, p_max, has_rms_norm=(ac_use_rms_w is not None))
        info = {
            "max_us": round(p_max, 2),
            "mean_us": round(p_mean, 2),
            "min_us": round(p_min, 2),
            "spread_us": round(p_max - p_min, 2),
            "r0_us": round(p.dur_us, 2),
            "r0_aic_mad": round(p.aic_mad * 100, 2),
            "r0_aiv_vec": round(p.aiv_vec * 100, 2),
            "r0_aiv_mte3": round(p.aiv_mte3 * 100, 2),
            "det_neq": 0,
            "nan": nan_tot,
            "roofline": rf,
        }
        return y_ref, info

    results = {
        "meta": {
            "num_ranks": num_ranks,
            "num_nodes": args.num_nodes,
            "local_world_size": args.local_world_size,
            "E": E,
            "E_local": e_loc,
            "H": H,
            "I": I,
            "K": K,
            "SH": SH,
            "shapes": shapes,
            "caps": unique_caps,
            "mode": args.mode,
            "tl_label": mode_cfg["label"],
            "has_rms_norm": mode_cfg["has_rms_norm"],
            "soft_clamp": mode_cfg["soft_clamp"],
            "post_scale": mode_cfg["shared_routed_post_scale"],
            "routing": args.routing,
            "warmups": args.warmups,
            "tests": args.tests,
            "master_addr": args.master_addr,
            "ascendc_combine_mode": ascendc_combine_mode,
            "ascendc_rms_mode": ac_rms_mode,
            "ascendc_c_file": ac_sig_info.get("_C_file", ""),
            "ascendc_extra_kwargs": ac_extra_kwargs,
            "roofline_spec": {
                "device": "ascend950dt-32",
                "aic_cores": ASCEND950DT_32_AIC_CORES,
                "peak_mxfp8_tflops": ASCEND950DT_32_PEAK_MXFP8_GFLOPS / 1000.0,
                "hbm_bw_gbps": ASCEND950DT_32_HBM_BW_GBPS,
                "ridge_flop_per_byte": ASCEND950DT_32_RIDGE_FLOP_PER_BYTE,
            },
        },
        "matrix": [],
        "rows": [],
    }

    if rank == 0:
        print(
            f"\n=== [EP64 10-SHAPE x 3-GROUP MATRIX | {mode_cfg['label']}] "
            f"AscendC_{ascendc_combine_mode} vs E2_B0 vs E2_B3 (32-AIC Roofline MFU% / BWU%) ===",
            flush=True,
        )
        print(
            f"  {'T':>4s} | {'Group':<14s} | {'Max(us)':>8s} | {'Mean(us)':>8s} | {'Spr':>5s} | {'MAD%':>5s} | "
            f"{'MFU%':>6s} | {'BWU%':>6s} | {'Bound':>5s} | {'vsB0':>7s} | {'AC/TL':>7s} | Status",
            flush=True,
        )
        print("  " + "-" * 124, flush=True)

    for T in shapes:
        cap_v = cap_map[T]
        bs_lbl = SHAPE_BS_LABEL.get(T, f"T={T}")
        x_fp8, x_sf = make_npu_fp8((T, H), 45000 + T * 100 + rank)
        t_idx, t_w = make_ep64_topk(T, K, E, rank, args.routing, seed_offset=T)

        y_ac, ac_info = run_ac_one(cap_v, T, x_fp8, x_sf, t_idx, t_w)
        y_b0, b0_info = run_tl_one(tl_b0_kernels, cap_v, T, x_fp8, x_sf, t_idx, t_w)
        y_b3, b3_info = run_tl_one(tl_b3_kernels, cap_v, T, x_fp8, x_sf, t_idx, t_w)

        neq_b3_b0 = int(sum_all(float((y_b3.view(torch.int16) != y_b0.view(torch.int16)).sum().item()), group))
        neq_b0_ac = (
            int(sum_all(float((y_b0.view(torch.int16) != y_ac.view(torch.int16)).sum().item()), group))
            if y_ac is not None
            else -1
        )
        neq_b3_ac = (
            int(sum_all(float((y_b3.view(torch.int16) != y_ac.view(torch.int16)).sum().item()), group))
            if y_ac is not None
            else -1
        )

        cos_fp32 = rel_l2_fp32 = None
        if args.verify_fp32:
            cos_v, rel_v, _ = verify_sampled_reference(
                rank, num_ranks, group, x_fp8, x_sf, t_idx, t_w,
                w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_b3,
                has_rms_norm=mode_cfg["has_rms_norm"],
                soft_clamp=mode_cfg["soft_clamp"],
                shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
                sample_tokens=min(T, 16),
            )
            cos_fp32 = round(cos_v, 6)
            rel_l2_fp32 = rel_v
            b3_info["cos_fp32"] = cos_fp32
            b3_info["rel_l2_fp32"] = rel_l2_fp32

        b0_info["neq_vs_b0"] = 0
        b0_info["neq_vs_ac"] = neq_b0_ac
        b3_info["neq_vs_b0"] = neq_b3_b0
        b3_info["neq_vs_ac"] = neq_b3_ac
        ac_info["neq_vs_b0"] = neq_b0_ac
        ac_info["neq_vs_ac"] = 0

        results["matrix"].append({
            "T": T,
            "batch_seq": bs_lbl,
            "cap": cap_v,
            "ascendc": ac_info,
            "e2_b0": b0_info,
            "e2_b3": b3_info,
        })

        def _append_row(backend_name: str, mode_lbl: str, g: dict, cos_v=None, rel_v=None):
            rf = g["roofline"]
            results["rows"].append({
                "T": T,
                "batch_seq": bs_lbl,
                "cap": cap_v,
                "routing": args.routing,
                "backend": backend_name,
                "mode": mode_lbl,
                "max_us": g["max_us"],
                "mean_us": g["mean_us"],
                "min_us": g["min_us"],
                "spread_us": g["spread_us"],
                "r0_us": g["r0_us"],
                "mfu_pct": rf["mfu_pct"],
                "bwu_pct": rf["bwu_pct"],
                "achieved_tflops": rf["achieved_tflops"],
                "achieved_gbps": rf["achieved_gbps"],
                "ops": rf["ops"],
                "bytes_moved": rf["bytes_moved"],
                "arithmetic_intensity": rf["arithmetic_intensity"],
                "bottleneck": rf["bottleneck"],
                "theoretical_floor_us": rf["theoretical_floor_us"],
                "r0_aic_mad_pct": g["r0_aic_mad"],
                "r0_aiv_vec_pct": g["r0_aiv_vec"],
                "r0_aiv_mte3_pct": g["r0_aiv_mte3"],
                "det_neq": g["det_neq"],
                "nan": g["nan"],
                "urma_rows": g.get("urma_rows", ""),
                "neq_vs_b0": g.get("neq_vs_b0", ""),
                "neq_vs_ac": g.get("neq_vs_ac", ""),
                "cos_fp32": "" if cos_v is None else cos_v,
                "rel_l2_fp32": "" if rel_v is None else f"{rel_v:.4e}",
            })

        _append_row(f"AscendC_{ascendc_combine_mode}", ac_rms_mode, ac_info)
        _append_row("TileLang_E2_B0", mode_cfg["label"], b0_info)
        _append_row("TileLang_E2_B3", mode_cfg["label"], b3_info, cos_fp32, rel_l2_fp32)

        if rank == 0:
            ac_max = ac_info["max_us"] if (not ac_info.get("skipped") and ac_info["max_us"] > 0) else 0.0
            b0_max = b0_info["max_us"]
            for idx_g, (gname, g) in enumerate([
                (f"AscendC_{ascendc_combine_mode}", ac_info),
                ("TileLang_E2_B0", b0_info),
                ("TileLang_E2_B3", b3_info),
            ]):
                t_col = f"{T:4d}" if idx_g == 0 else "    "
                if g.get("skipped") or g["max_us"] <= 0:
                    print(f"  {t_col} | {gname:<14s} | {'SKIP':>8s} | {'SKIP':>8s} | {'-':>5s} | {'-':>5s} | {'-':>6s} | {'-':>6s} | {'-':>5s} | {'-':>7s} | {'-':>7s} | skipped", flush=True)
                    continue
                rf = g["roofline"]
                vs_b0_s = "(base)" if gname == "TileLang_E2_B0" else f"{g['max_us'] - b0_max:+6.2f}u"
                vs_ac_s = "1.000x" if gname.startswith("AscendC") else (f"{ac_max / g['max_us']:6.4f}x" if ac_max > 0 else "N/A")
                if gname.startswith("AscendC"):
                    st_s = f"nan={g['nan']} floor={rf['theoretical_floor_us']:.1f}u"
                else:
                    cos_s = f" cos={cos_fp32:.6f}" if (gname == "TileLang_E2_B3" and cos_fp32 is not None) else ""
                    st_s = f"det={g['det_neq']} nan={g['nan']} neqB0={g['neq_vs_b0']} neqAC={g['neq_vs_ac']}{cos_s}"
                print(
                    f"  {t_col} | {gname:<14s} | {g['max_us']:7.2f}u | {g['mean_us']:7.2f}u | {g['spread_us']:4.1f}u | "
                    f"{g['r0_aic_mad']:4.1f}% | {rf['mfu_pct']:5.1f}% | {rf['bwu_pct']:5.1f}% | "
                    f"{rf['bottleneck'][:5]:>5s} | {vs_b0_s:>7s} | {vs_ac_s:>7s} | {st_s}",
                    flush=True,
                )
            print("  " + "-" * 124, flush=True)

    if rank == 0:
        out_dir = Path(args.out_dir)
        jp, cp, mp_out = write_summary_artifacts(results, out_dir)
        print(f"\n[EP64-MATRIX 3-GROUP] Saved {len(shapes) * 3}-point matrix results:", flush=True)
        print(f"  JSON : {jp}", flush=True)
        print(f"  CSV  : {cp}", flush=True)
        print(f"  MD   : {mp_out}", flush=True)

    urma_mgr.destroy()
    for sb_v in sb_by_cap.values():
        sb_v.destroy()
    dist.barrier(group)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="EP64 10-shape x 3-group (AscendC URMA vs E2_B0 vs E2_B3) Mega-MoE Matrix with Roofline MFU/BWU")
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "8"))))
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "141.61.141.14"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29863")))
    p.add_argument("--init-file", type=str, default=os.environ.get("INIT_FILE", ""))
    p.add_argument("--shapes", type=int, nargs="+", default=DEFAULT_SHAPES,
                   help="List of token counts T to benchmark (default: 4 8 12 16 24 32 48 64 96 128).")
    p.add_argument("--mode", choices=["rmsnorm", "sglang"], default="rmsnorm",
                   help="rmsnorm (default): fused RMSNorm (has_rms_norm=True); sglang: SGLang+GLM no-RMSNorm.")
    p.add_argument("--routing", choices=["uniform", "skew"], default="uniform")
    p.add_argument("--per-shape-cap", action="store_true", default=False,
                   help="Compile a separate TileLang kernel with cap=T for each T (default: 2 buckets cap=96 & cap=max(T)).")
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--det-runs", type=int, default=2)
    p.add_argument("--verify-fp32", action="store_true", default=False,
                   help="Also run cross-rank FP32 reference check per shape (slower).")
    p.add_argument("--skip-ascendc", action="store_true", default=False,
                   help="Only run TileLang E2_B0 & E2_B3 and skip AscendC DeepGEMM.")
    p.add_argument("--require-ascendc-urma", action="store_true", default=False,
                   help="Abort immediately if AscendC deep_gemm does not activate URMA (prevents silent MTE fallback).")
    p.add_argument("--precompile-only", action="store_true", default=False,
                   help="CPU-only offline compile TileLang E2_B0 & E2_B3 kernels without touching NPUs.")
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "ep64_matrix_out"))
    args = p.parse_args()

    if args.precompile_only:
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
        sys.modules["torch_npu"] = None
        import tilelang  # noqa: F401
        from tvm.target import Target
        from tilelang_mega_moe_stage4 import build_mega_moe_stage4

        num_ranks = args.num_nodes * args.local_world_size
        E, H, I, K, SH = 576, 7168, 3072, 8, 1
        shapes = sorted(set(args.shapes))
        unique_caps = sorted(set(resolve_cap_buckets(shapes, args.per_shape_cap).values()))
        mode_cfg = get_mode_cfg(args.mode, 2.5)
        t0 = time.time()
        with Target("ascend"):
            for cap_v in unique_caps:
                for tag, sc, coop in [("E2_B0", False, 0), ("E2_B3", True, 16)]:
                    ts = time.time()
                    _, lay = build_mega_moe_stage4(
                        num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                        num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                        has_rms_norm=mode_cfg["has_rms_norm"],
                        low_latency=mode_cfg["low_latency"],
                        combine_urma=mode_cfg["combine_urma"],
                        dispatch_urma=mode_cfg["dispatch_urma"],
                        dispatch_urma_experts=mode_cfg["dispatch_urma_experts"],
                        use_sentinel_combine=mode_cfg["use_sentinel_combine"],
                        soft_clamp=mode_cfg["soft_clamp"],
                        shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
                        opt_scalar_disp_pub=sc,
                        opt_coop_disp_aiv0=coop,
                        opt_coop_disp_blks=0,
                        early_shared_l2=False,
                        trace_offset_bytes=0,
                    )
                    print(
                        f"[PRECOMPILE] {mode_cfg['label']}/{tag} cap={cap_v:<3d} OK in {time.time()-ts:5.2f}s "
                        f"(ws={lay.num_aligned_bytes:,} B)",
                        flush=True,
                    )
        print(f"[PRECOMPILE] All {len(unique_caps) * 2} kernels cached in {time.time()-t0:.2f}s -> {os.environ.get('TILELANG_CACHE_DIR')}", flush=True)
        return

    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
