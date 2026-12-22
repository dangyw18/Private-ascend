"""8-Node (64-Card EP64) Full Decode Performance Matrix:
TileLang Stage 4 Optimal E2 (208.47 us config) vs AscendC URMA (DeepGEMM-Ascend).

Default 10-shape matrix covering batch={1,2,4,8,16} x seq_len={4,6,8}:
  T in [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
Produces 10 x 2 = 20 performance results (TileLang E2 + AscendC) saved as:
  - ep64_matrix_results.json
  - ep64_matrix_results.csv
  - ep64_matrix_summary.md

Usage (via run_ep64_matrix.sh):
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

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import deep_gemm

try:
    from deep_gemm.testing import bench_msprof as _dg_bench_msprof
    from deep_gemm.testing.envs import init_dist as _dg_init_dist, init_seed as _dg_init_seed
    _HAS_DG_TESTING = True
except ImportError:
    _dg_bench_msprof = None
    _dg_init_dist = None
    _dg_init_seed = None
    _HAS_DG_TESTING = False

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


def resolve_cap_buckets(shapes: list[int], per_shape_cap: bool) -> dict[int, int]:
    """Map each runtime T to its compiled workspace capacity.

    Default (per_shape_cap=False):
      - T <= 96  -> cap=96  (exact workspace match with 208.47 us T=96 baseline)
      - T > 96   -> cap=max(shapes) (e.g. 128)
    This compiles only 2 TileLang kernels instead of 10 while keeping T=96 optimal.
    """
    if per_shape_cap:
        return {t: t for t in shapes}
    max_t = max(shapes)
    mapping = {}
    for t in shapes:
        if t <= 96:
            mapping[t] = 96
        else:
            mapping[t] = max_t
    return mapping


def get_mode_cfg(mode: str, post_scale: float) -> dict:
    if mode == "sglang":
        return dict(
            label="TileLang_E2_SGLang_GLM",
            has_rms_norm=False,
            soft_clamp=True,
            shared_routed_post_scale=post_scale,
            low_latency=True,
            combine_urma=True,
            use_sentinel_combine=True,
            dispatch_urma=True,
            dispatch_urma_experts=2,
        )
    if mode == "rmsnorm":
        return dict(
            label="TileLang_E2_RMSNorm",
            has_rms_norm=True,
            soft_clamp=False,
            shared_routed_post_scale=None,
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

    # Flat 20-row CSV (10 shapes x 2 backends)
    fieldnames = [
        "T", "batch_seq", "cap", "routing", "backend", "mode",
        "max_us", "mean_us", "min_us", "spread_us", "r0_us",
        "r0_aic_mad_pct", "r0_aiv_vec_pct", "r0_aiv_mte3_pct",
        "det_neq", "nan", "urma_rows", "neq_vs_other", "cos_fp32", "rel_l2_fp32",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results["rows"]:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    meta = results["meta"]
    lines = [
        f"# EP64 Mega-MoE Performance Matrix ({meta['tl_label']} vs AscendC {meta['ascendc_combine_mode']})",
        "",
        f"- **Cluster**: `{meta['num_nodes']} nodes x {meta['local_world_size']} NPUs = {meta['num_ranks']} ranks` (`EP64`)",
        f"- **Model Spec**: `E={meta['E']} (E_local={meta['E_local']}), K={meta['K']}, SH={meta['SH']}, H={meta['H']}, I={meta['I']}`",
        f"- **Routing**: `{meta['routing']}` | **Warmups/Tests**: `{meta['warmups']}/{meta['tests']}`",
        f"- **TileLang Config**: `{meta['tl_label']}` (`low_latency=True, combine_urma=True, use_sentinel_combine=True, dispatch_urma=True, dispatch_urma_experts=2, has_rms_norm={meta['has_rms_norm']}, soft_clamp={meta['soft_clamp']}, post_scale={meta['post_scale']}`)",
        f"- **AscendC DeepGEMM**: `combine_mode={meta['ascendc_combine_mode']}`, `rms_mode={meta['ascendc_rms_mode']}`, `extra_kwargs={meta['ascendc_extra_kwargs']}`",
        "",
        "## 10-Shape x 2-Backend Comparison (20 Results)",
        "",
        "| T | (B, s) | Cap | TL Max (us) | TL Mean (us) | TL Spread | TL MAD% | AC Max (us) | AC Mean (us) | AC Spread | AC MAD% | Delta (TL-AC) | Speedup (AC/TL) | TL det/nan |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for item in results["matrix"]:
        tl = item["tilelang"]
        ac = item["ascendc"]
        if ac.get("skipped") or ac["max_us"] <= 0:
            ac_max_s = ac_mean_s = ac_sp_s = ac_mad_s = delta_s = spd_s = "N/A"
        else:
            ac_max_s = f"{ac['max_us']:.2f}"
            ac_mean_s = f"{ac['mean_us']:.2f}"
            ac_sp_s = f"{ac['spread_us']:.2f}"
            ac_mad_s = f"{ac['r0_aic_mad']:.1f}%"
            delta_s = f"{tl['max_us'] - ac['max_us']:+.2f} us"
            spd_s = f"{ac['max_us'] / tl['max_us']:.4f}x"
        lines.append(
            f"| {item['T']} | {item['batch_seq']} | {item['cap']} "
            f"| **{tl['max_us']:.2f}** | {tl['mean_us']:.2f} | {tl['spread_us']:.2f} | {tl['r0_aic_mad']:.1f}% "
            f"| {ac_max_s} | {ac_mean_s} | {ac_sp_s} | {ac_mad_s} "
            f"| {delta_s} | {spd_s} | det={tl['det_neq']} nan={tl['nan']} |"
        )
        if "tilelang_hybrid_sharded" in item:
            hy = item["tilelang_hybrid_sharded"]
            d_hb = f"{hy['max_us'] - tl['max_us']:+.2f} us (vsBase)"
            hy_ac = f"{ac['max_us'] / hy['max_us']:.4f}x" if (not ac.get("skipped") and ac["max_us"] > 0) else "N/A"
            lines.append(
                f"| {item['T']} (+Hybrid) | {item['batch_seq']} | {item['cap']} "
                f"| **{hy['max_us']:.2f}** | {hy['mean_us']:.2f} | {hy['spread_us']:.2f} | {hy['r0_aic_mad']:.1f}% "
                f"| {ac_max_s} | {ac_mean_s} | {ac_sp_s} | {ac_mad_s} "
                f"| {d_hb} | {hy_ac} | det={hy['det_neq']} nan={hy['nan']} neq_base={hy.get('neq_vs_base', -1)} |"
            )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, md_path


def worker(local_rank: int, args):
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

    # Warm up HCCL before SymmBuffer / URMA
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
            f"[EP64-MATRIX] world_size={num_ranks} ({args.num_nodes}x{args.local_world_size}), "
            f"E={E} (E_local={e_loc}), H={H}, I={I}, K={K}, SH={SH}\n"
            f"              shapes={shapes} (10x2={len(shapes)*2} pts) | caps={unique_caps} | "
            f"mode={args.mode} ({mode_cfg['label']}) | routing={args.routing}",
            flush=True,
        )

    if local_rank == 0:
        ensure_urma_lib()
    dist.barrier(group)
    if local_rank != 0:
        ensure_urma_lib()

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

    # Compile TileLang E2 kernels for each capacity bucket (local_rank 0 first to populate node cache)
    tl_kernels = {}
    tl_hybrid_kernels = {}
    t_c0 = time.time()
    build_kw = dict(
        has_rms_norm=mode_cfg["has_rms_norm"],
        low_latency=mode_cfg["low_latency"],
        combine_urma=mode_cfg["combine_urma"],
        dispatch_urma=mode_cfg["dispatch_urma"],
        dispatch_urma_experts=mode_cfg["dispatch_urma_experts"],
        use_sentinel_combine=mode_cfg["use_sentinel_combine"],
        soft_clamp=mode_cfg["soft_clamp"],
        shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
        opt_hybrid_sharded_reduce=bool(args.hybrid_sharded and not args.compare_hybrid),
        early_shared_l2=False,
        trace_offset_bytes=0,
    )
    if local_rank == 0:
        for cap_v in unique_caps:
            tl_kernels[cap_v] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                **build_kw,
            )
            if args.compare_hybrid:
                tl_hybrid_kernels[cap_v] = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                    **{**build_kw, "opt_hybrid_sharded_reduce": True},
                )
    dist.barrier(group)
    if local_rank != 0:
        for cap_v in unique_caps:
            tl_kernels[cap_v] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                **build_kw,
            )
            if args.compare_hybrid:
                tl_hybrid_kernels[cap_v] = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                    **{**build_kw, "opt_hybrid_sharded_reduce": True},
                )
    dist.barrier(group)
    if rank == 0:
        n_comp = len(unique_caps) * (2 if args.compare_hybrid else 1)
        print(
            f"[EP64-MATRIX] Compiled/loaded {n_comp} TileLang E2 kernels (caps={unique_caps}, "
            f"hybrid_sharded={args.hybrid_sharded}, compare_hybrid={args.compare_hybrid}) in {time.time() - t_c0:.2f}s",
            flush=True,
        )

    # Detect AscendC URMA, host-ID, & optional SGLang/GLM kwargs (prevent silent fallback to MTE!)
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

    # Allocate ONE shared SymmBuffer base large enough for max_cap (both TileLang E2 and AscendC)
    tl_max_layout = tl_kernels[max_cap][1]
    ac_bytes_max = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
        num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH
    )[0]
    req_bytes = max(ac_bytes_max, tl_max_layout.num_aligned_bytes + 4096)

    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    # Try passing rank_hosts to _C.SymmBuffer if its binding accepts it (prevents host-mismatch MTE fallback!)
    raw_handle = None
    _raw_host_passed = False
    try:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes, rank_hosts)
        _raw_host_passed = True
        ac_urma_supported = True
    except TypeError:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)

    _ac_urma_init_ok = False
    _ac_urma_init_msg = "no init_urma method on _C.SymmBuffer"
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

    ascendc_combine_mode = "URMA" if (ac_urma_supported and (_ac_urma_init_ok or not hasattr(raw_handle, "init_urma"))) else ("SKIPPED" if not run_ascendc else "MTE")
    torch.npu.synchronize()
    dist.barrier(group)

    sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
    # Create SymmBuffer views from largest cap down to smallest so C++ latches max progress_blocks!
    sb_by_cap = {}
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
            f"[EP64-MATRIX] AscendC URMA Diagnostics:\n"
            f"  deep_gemm._C             = {ac_sig_info.get('_C_file', 'N/A')} | cpp_auto_urma={ac_sig_info.get('cpp_auto_urma', False)}\n"
            f"  _C.SymmBuffer host_passed={_raw_host_passed} | init_urma={_ac_urma_init_msg}\n"
            f"  SymmBuffer.__init__ sig  = {ac_sig_info.get('SymmBuffer.__init__', 'N/A')}\n"
            f"  fp8_fp4_mega_moe sig     = {ac_sig_info.get('fp8_fp4_mega_moe', 'N/A')}\n"
            f"  passed ac_sb_urma_kwargs = {list(ac_sb_urma_kwargs.keys())} | ac_urma_kwargs = {list(ac_urma_kwargs.keys())}",
            flush=True,
        )
        if run_ascendc and ascendc_combine_mode != "URMA":
            print(
                "[EP64-MATRIX] WARNING: AscendC deep_gemm is NOT confirmed in URMA mode (detected mode="
                f"{ascendc_combine_mode})! Check DEEP_GEMM_PATH or SymmBuffer host_ids/rank_hosts binding.",
                flush=True,
            )
    if args.require_ascendc_urma and run_ascendc and ascendc_combine_mode != "URMA":
        raise RuntimeError(
            f"--require-ascendc-urma set, but AscendC URMA was not activated (mode={ascendc_combine_mode}, init={_ac_urma_init_msg})"
        )

    # Decide AscendC rms_weight argument: match has_rms_norm if supported, else fallback to rms_w
    ac_use_rms_w = rms_w if mode_cfg["has_rms_norm"] else None
    ac_rms_mode = "RMSNorm" if mode_cfg["has_rms_norm"] else "NoRMSNorm"
    if run_ascendc and ac_use_rms_w is None:
        # Quick probe on smallest shape to confirm deep_gemm accepts rms_weight=None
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
                print(f"[EP64-MATRIX] NOTE: deep_gemm rejected rms_weight=None ({e}); falling back to rms_weight=rms_w for AscendC.", flush=True)
            ac_use_rms_w = rms_w
            ac_rms_mode = "RMSNorm(fallback)"
        dist.barrier(group)

    if rank == 0:
        print(
            f"[EP64-MATRIX] SymmBuffer ({req_bytes:,} B) + UrmaChannelManager ready | "
            f"AscendC={ascendc_combine_mode} ({ac_rms_mode}) extra={ac_extra_kwargs}",
            flush=True,
        )

    def run_tl_one(cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w, kern_dict=None):
        kern, layout = (tl_kernels if kern_dict is None else kern_dict)[cap_v]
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
        }
        return y_first[:T].clone(), info

    def run_ac_one(cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w):
        if not run_ascendc:
            return None, {
                "max_us": 0.0, "mean_us": 0.0, "min_us": 0.0, "spread_us": 0.0,
                "r0_us": 0.0, "r0_aic_mad": 0.0, "r0_aiv_vec": 0.0, "r0_aiv_mte3": 0.0,
                "det_neq": 0, "nan": 0, "skipped": True,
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
            "ascendc_extra_kwargs": ac_extra_kwargs,
        },
        "matrix": [],
        "rows": [],
    }

    if rank == 0:
        print(
            "\n=== [EP64 10-SHAPE x 2-BACKEND MATRIX] "
            f"{mode_cfg['label']} vs AscendC ({ascendc_combine_mode}, {ac_rms_mode}) ===",
            flush=True,
        )
        print(
            f"  {'T':>4s} | {'(B,s)':<12s} | {'Cap':>3s} | {'TL Max':>8s} | {'TL Mean':>8s} | {'TL Spr':>6s} | {'TL MAD':>6s} | "
            f"{'AC Max':>8s} | {'AC Mean':>8s} | {'Delta':>8s} | {'AC/TL':>7s} | Status",
            flush=True,
        )
        print(
            "  " + "-" * 118,
            flush=True,
        )

    for T in shapes:
        cap_v = cap_map[T]
        bs_lbl = SHAPE_BS_LABEL.get(T, f"T={T}")
        x_fp8, x_sf = make_npu_fp8((T, H), 45000 + T * 100 + rank)
        t_idx, t_w = make_ep64_topk(T, K, E, rank, args.routing, seed_offset=T)

        y_tl, tl_info = run_tl_one(cap_v, T, x_fp8, x_sf, t_idx, t_w)
        y_hyb = hyb_info = None
        neq_hyb_base = -1
        if args.compare_hybrid:
            y_hyb, hyb_info = run_tl_one(cap_v, T, x_fp8, x_sf, t_idx, t_w, kern_dict=tl_hybrid_kernels)
            neq_hyb_base = int(sum_all(float((y_tl.view(torch.int16) != y_hyb.view(torch.int16)).sum().item()), group))
            hyb_info["neq_vs_base"] = neq_hyb_base
        y_ac, ac_info = run_ac_one(cap_v, T, x_fp8, x_sf, t_idx, t_w)

        neq_vs_ac = -1
        if y_ac is not None:
            neq_vs_ac = int(sum_all(float((y_tl.view(torch.int16) != y_ac.view(torch.int16)).sum().item()), group))

        cos_fp32 = rel_l2_fp32 = None
        if args.verify_fp32:
            cos_v, rel_v, _ = verify_sampled_reference(
                rank, num_ranks, group, x_fp8, x_sf, t_idx, t_w,
                w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_tl,
                has_rms_norm=mode_cfg["has_rms_norm"],
                soft_clamp=mode_cfg["soft_clamp"],
                shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
                sample_tokens=min(T, 16),
            )
            cos_fp32 = round(cos_v, 6)
            rel_l2_fp32 = rel_v
            tl_info["cos_fp32"] = cos_fp32
            tl_info["rel_l2_fp32"] = rel_l2_fp32

        tl_info["neq_vs_ac"] = neq_vs_ac
        ac_info["neq_vs_tl"] = neq_vs_ac

        item_entry = {
            "T": T,
            "batch_seq": bs_lbl,
            "cap": cap_v,
            "tilelang": tl_info,
            "ascendc": ac_info,
        }
        if hyb_info is not None:
            item_entry["tilelang_hybrid_sharded"] = hyb_info
        results["matrix"].append(item_entry)
        results["rows"].append({
            "T": T,
            "batch_seq": bs_lbl,
            "cap": cap_v,
            "routing": args.routing,
            "backend": mode_cfg["label"],
            "mode": args.mode,
            "max_us": tl_info["max_us"],
            "mean_us": tl_info["mean_us"],
            "min_us": tl_info["min_us"],
            "spread_us": tl_info["spread_us"],
            "r0_us": tl_info["r0_us"],
            "r0_aic_mad_pct": tl_info["r0_aic_mad"],
            "r0_aiv_vec_pct": tl_info["r0_aiv_vec"],
            "r0_aiv_mte3_pct": tl_info["r0_aiv_mte3"],
            "det_neq": tl_info["det_neq"],
            "nan": tl_info["nan"],
            "urma_rows": tl_info["urma_rows"],
            "neq_vs_other": neq_vs_ac,
            "cos_fp32": "" if cos_fp32 is None else cos_fp32,
            "rel_l2_fp32": "" if rel_l2_fp32 is None else f"{rel_l2_fp32:.4e}",
        })
        if hyb_info is not None:
            results["rows"].append({
                "T": T,
                "batch_seq": bs_lbl,
                "cap": cap_v,
                "routing": args.routing,
                "backend": f"{mode_cfg['label']}_HybridSharded",
                "mode": args.mode,
                "max_us": hyb_info["max_us"],
                "mean_us": hyb_info["mean_us"],
                "min_us": hyb_info["min_us"],
                "spread_us": hyb_info["spread_us"],
                "r0_us": hyb_info["r0_us"],
                "r0_aic_mad_pct": hyb_info["r0_aic_mad"],
                "r0_aiv_vec_pct": hyb_info["r0_aiv_vec"],
                "r0_aiv_mte3_pct": hyb_info["r0_aiv_mte3"],
                "det_neq": hyb_info["det_neq"],
                "nan": hyb_info["nan"],
                "urma_rows": hyb_info["urma_rows"],
                "neq_vs_other": neq_hyb_base,
                "cos_fp32": "",
                "rel_l2_fp32": "",
            })
        results["rows"].append({
            "T": T,
            "batch_seq": bs_lbl,
            "cap": cap_v,
            "routing": args.routing,
            "backend": f"AscendC_{ascendc_combine_mode}",
            "mode": ac_rms_mode,
            "max_us": ac_info["max_us"],
            "mean_us": ac_info["mean_us"],
            "min_us": ac_info["min_us"],
            "spread_us": ac_info["spread_us"],
            "r0_us": ac_info["r0_us"],
            "r0_aic_mad_pct": ac_info["r0_aic_mad"],
            "r0_aiv_vec_pct": ac_info["r0_aiv_vec"],
            "r0_aiv_mte3_pct": ac_info["r0_aiv_mte3"],
            "det_neq": ac_info["det_neq"],
            "nan": ac_info["nan"],
            "urma_rows": "",
            "neq_vs_other": neq_vs_ac,
            "cos_fp32": "",
            "rel_l2_fp32": "",
        })

        if rank == 0:
            if ac_info.get("skipped") or ac_info["max_us"] <= 0:
                ac_max_s = f"{'SKIP':>8s}"
                ac_mean_s = f"{'SKIP':>8s}"
                delta_s = f"{'N/A':>8s}"
                spd_s = f"{'N/A':>7s}"
            else:
                ac_max_s = f"{ac_info['max_us']:7.2f}u"
                ac_mean_s = f"{ac_info['mean_us']:7.2f}u"
                delta_s = f"{tl_info['max_us'] - ac_info['max_us']:+7.2f}u"
                spd_s = f"{ac_info['max_us'] / tl_info['max_us']:6.4f}x"
            extra_st = f" cos={cos_fp32:.6f}" if cos_fp32 is not None else ""
            print(
                f"  {T:4d} | {bs_lbl:<12s} | {cap_v:3d} | {tl_info['max_us']:7.2f}u | {tl_info['mean_us']:7.2f}u | "
                f"{tl_info['spread_us']:5.2f}u | {tl_info['r0_aic_mad']:5.1f}% | "
                f"{ac_max_s} | {ac_mean_s} | {delta_s} | {spd_s} | "
                f"det={tl_info['det_neq']} nan={tl_info['nan']}{extra_st}",
                flush=True,
            )
            if hyb_info is not None:
                d_hb = hyb_info["max_us"] - tl_info["max_us"]
                d_hb_m = hyb_info["mean_us"] - tl_info["mean_us"]
                print(
                    f"  {'  +H':>4s} | {'HybridShard':<12s} | {cap_v:3d} | {hyb_info['max_us']:7.2f}u | {hyb_info['mean_us']:7.2f}u | "
                    f"{hyb_info['spread_us']:5.2f}u | {hyb_info['r0_aic_mad']:5.1f}% | "
                    f"{'vsBase:':>8s} | {d_hb_m:+7.2f}u | {d_hb:+7.2f}u | {'':>7s} | "
                    f"det={hyb_info['det_neq']} nan={hyb_info['nan']} neq_base={neq_hyb_base}",
                    flush=True,
                )

    if rank == 0:
        out_dir = Path(args.out_dir)
        jp, cp, mp_out = write_summary_artifacts(results, out_dir)
        print(f"\n[EP64-MATRIX] Saved 20-point matrix results:", flush=True)
        print(f"  JSON : {jp}", flush=True)
        print(f"  CSV  : {cp}", flush=True)
        print(f"  MD   : {mp_out}", flush=True)

    urma_mgr.destroy()
    for sb_v in sb_by_cap.values():
        sb_v.destroy()
    dist.barrier(group)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="EP64 10-shape x 2-backend Mega-MoE Performance Matrix")
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "8"))))
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "141.61.141.14"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29863")))
    p.add_argument("--init-file", type=str, default=os.environ.get("INIT_FILE", ""))
    p.add_argument("--shapes", type=int, nargs="+", default=DEFAULT_SHAPES,
                   help="List of token counts T to benchmark (default: 4 8 12 16 24 32 48 64 96 128).")
    p.add_argument("--mode", choices=["sglang", "rmsnorm"], default="sglang",
                   help="sglang: 208.47us optimal E2 (has_rms_norm=False, soft_clamp=True, post_scale=2.5); rmsnorm: 210.28us E2 (has_rms_norm=True).")
    p.add_argument("--routing", choices=["uniform", "skew"], default="uniform")
    p.add_argument("--per-shape-cap", action="store_true", default=False,
                   help="Compile a separate TileLang kernel with cap=T for each T (default: 2 buckets cap=96 for T<=96, cap=max(T) for T>96).")
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--det-runs", type=int, default=2)
    p.add_argument("--verify-fp32", action="store_true", default=False,
                   help="Also run cross-rank FP32 reference check per shape (slower).")
    p.add_argument("--hybrid-sharded", action="store_true", default=False,
                   help="Enable 8-shard hybrid dynamic tail reduce (opt_hybrid_sharded_reduce=True, applies to RMSNorm T>64).")
    p.add_argument("--compare-hybrid", action="store_true", default=False,
                   help="Run back-to-back A/B comparing TileLang E2 Base vs E2 + HybridSharded on each shape.")
    p.add_argument("--skip-ascendc", action="store_true", default=False,
                   help="Only run TileLang E2 and skip AscendC DeepGEMM.")
    p.add_argument("--require-ascendc-urma", action="store_true", default=False,
                   help="Abort immediately if AscendC deep_gemm does not activate URMA (prevents silent MTE fallback).")
    p.add_argument("--precompile-only", action="store_true", default=False,
                   help="Offline compile TileLang E2 kernels without touching NPUs.")
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "ep64_matrix_out"))
    args = p.parse_args()

    if args.precompile_only:
        from tvm.target import Target
        num_ranks = args.num_nodes * args.local_world_size
        E, H, I, K, SH = 576, 7168, 3072, 8, 1
        shapes = sorted(set(args.shapes))
        unique_caps = sorted(set(resolve_cap_buckets(shapes, args.per_shape_cap).values()))
        mode_cfg = get_mode_cfg(args.mode, 2.5)
        t0 = time.time()
        with Target("ascend"):
            for cap_v in unique_caps:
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
                    opt_hybrid_sharded_reduce=bool(args.hybrid_sharded and not args.compare_hybrid),
                    early_shared_l2=False,
                    trace_offset_bytes=0,
                )
                if args.compare_hybrid:
                    build_mega_moe_stage4(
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
                        opt_hybrid_sharded_reduce=True,
                        early_shared_l2=False,
                        trace_offset_bytes=0,
                    )
                print(
                    f"[PRECOMPILE] {mode_cfg['label']} cap={cap_v:<3d} OK in {time.time()-ts:5.2f}s (ws={lay.num_aligned_bytes:,} B)",
                    flush=True,
                )
        print(
            f"[PRECOMPILE] Cached {len(unique_caps)} kernels in {time.time()-t0:.2f}s -> {os.environ.get('TILELANG_CACHE_DIR')}",
            flush=True,
        )
        return

    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
