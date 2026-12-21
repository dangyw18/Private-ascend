"""8-Node (64-Card EP64) Same-Run A/B Benchmark for Head Dispatch Optimizations:
  - B0_E2_Base          : Production E2 baseline (32 AIV0 : 32 AIV1, Dispatch URMA E<2)
  - B1_E2_ScalarDispPub : B0 + Scalar kDispatched publication (no PIPE_MTE3 sync / DMA atomic)
  - B3_E2_Coop48_16Split: B1 + 48-AIV (16 AIV0 + 32 AIV1) Coop First-Wave Dispatch (Blk 0..1), then 32:32
  - B3b_E2_Coop48_Blk0  : B1 + 48-AIV (16 AIV0 + 32 AIV1) Coop Blk 0 Only (E0), then 32:32

Supports both SGLang+GLM (208.47 us optimal config) and RMSNorm (210.28 us config),
verifying bitwise determinism (det=0), zero NaN/Inf, bit-exact parity vs B0 (neq=0),
msprof 64-card max/mean/min/spread + PMU ratios, and 5-stage hardware cycle trace (meta / fw_wait / cmp / reduce).

Usage (green-zone 8x8 cluster):
  NODE_RANK=$RUN_NODE_ID MASTER_ADDR=141.61.141.14 bash run_ep64_head_opt.sh
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))


VARIANTS = [
    ("B0_E2_Base",           dict(opt_scalar_disp_pub=False, opt_coop_disp_aiv0=0,  opt_coop_disp_blks=0)),
    ("B1_E2_ScalarDispPub",  dict(opt_scalar_disp_pub=True,  opt_coop_disp_aiv0=0,  opt_coop_disp_blks=0)),
    ("B3_E2_Coop48_16Split", dict(opt_scalar_disp_pub=True,  opt_coop_disp_aiv0=16, opt_coop_disp_blks=0)),
    ("B3b_E2_Coop48_Blk0",   dict(opt_scalar_disp_pub=True,  opt_coop_disp_aiv0=16, opt_coop_disp_blks=1)),
]


def get_mode_list(mode_arg: str) -> list[tuple[str, dict]]:
    sglang_cfg = (
        "SGLang_GLM",
        dict(has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=2.5),
    )
    rmsnorm_cfg = (
        "RMSNorm",
        dict(has_rms_norm=True, soft_clamp=False, shared_routed_post_scale=None),
    )
    if mode_arg == "sglang":
        return [sglang_cfg]
    if mode_arg == "rmsnorm":
        return [rmsnorm_cfg]
    return [sglang_cfg, rmsnorm_cfg]


def write_outputs(results: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ep64_head_opt_results.json"
    md_path = out_dir / "ep64_head_opt_summary.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    meta = results["meta"]
    lines = [
        "# EP64 Head Optimization A/B Summary (B0 Base vs B1 ScalarDispPub vs B3 Coop48 Blk0..1 vs B3b Coop48 Blk0)",
        "",
        f"- **Cluster**: `{meta['num_nodes']} nodes x {meta['local_world_size']} NPUs = {meta['num_ranks']} ranks` (`EP64`)",
        f"- **Spec**: `T={meta['T']}, E={meta['E']} (E_local={meta['E_local']}), K={meta['K']}, SH={meta['SH']}, H={meta['H']}, I={meta['I']}` | `routing={meta['routing']}`",
        f"- **Warmups/Tests**: `{meta['warmups']}/{meta['tests']}` | **Dispatch URMA**: `True (E<2)` | **Combine URMA**: `True (Sentinel)`",
        "",
    ]
    for mlabel, mdata in results["modes"].items():
        lines.append(f"## Mode: `{mlabel}`")
        lines.append("")
        lines.append("| Variant | Max (us) | dMax | Mean (us) | dMean | Min (us) | Spread | R0 MAD% | R0 VEC% | meta | fw_wait | cmp | reduce | Status |")
        lines.append("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---|")
        b0 = mdata["B0_E2_Base"]
        for vname, _ in VARIANTS:
            d = mdata[vname]
            tr = d.get("trace", {})
            m_us = tr.get("T_meta_us", {}).get("max", 0.0)
            fw_us = tr.get("T_first_wave_wait_us", {}).get("max", 0.0)
            c_us = tr.get("T_compute_main_us", {}).get("max", 0.0)
            r_us = tr.get("T_final_reduce_us", {}).get("max", 0.0)
            lines.append(
                f"| `{vname}` | **{d['max_us']:.2f}** | {d['max_us']-b0['max_us']:+.2f} "
                f"| {d['mean_us']:.2f} | {d['mean_us']-b0['mean_us']:+.2f} "
                f"| {d['min_us']:.2f} | {d['spread_us']:.2f} "
                f"| {d['r0_aic_mad']:.2f}% | {d['r0_aiv_vec']:.2f}% "
                f"| {m_us:.1f} | {fw_us:.1f} | {c_us:.1f} | {r_us:.1f} "
                f"| det={d['det_neq']} nan={d['nan']} neq={d['neq_vs_b0']} |"
            )
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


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
        decode_trace_stages,
        gather_stats,
        init_dist,
        init_seed,
        make_ep64_topk,
        sum_all,
    )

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
    T = args.tokens
    cap = max(96, T)
    e_loc = E // num_ranks
    assert E % num_ranks == 0, f"E={E} not divisible by num_ranks={num_ranks}"
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6

    mode_list = get_mode_list(args.mode)
    if rank == 0:
        print(
            f"[EP64-HEAD-OPT] world_size={num_ranks} ({args.num_nodes}x{args.local_world_size}), "
            f"T={T} (cap={cap}), E={E} (E_local={e_loc}), routing={args.routing}, "
            f"modes={[m[0] for m in mode_list]}, variants={[v[0] for v in VARIANTS]}",
            flush=True,
        )

    if local_rank == 0:
        ensure_urma_lib()
    dist.barrier(group)
    if local_rank != 0:
        ensure_urma_lib()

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
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    lay_du = Stage4WorkspaceLayout(num_ranks, E, SH, cap, K, H, I, dispatch_urma=True)
    trace_off = lay_du.num_aligned_bytes
    req_bytes = trace_off + 4096

    # Compile all kernels on local_rank == 0 first to populate node-local cache
    kerns = {}
    t_c0 = time.time()
    trace_flags = (False, True) if not args.no_trace else (False,)

    def _compile_all():
        for mlabel, mkw in mode_list:
            for vname, vkw in VARIANTS:
                for is_tr in trace_flags:
                    kerns[(mlabel, vname, is_tr)] = build_mega_moe_stage4(
                        num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                        num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                        low_latency=True, combine_urma=True, use_sentinel_combine=True,
                        dispatch_urma=True, dispatch_urma_experts=2,
                        early_shared_l2=False,
                        trace_offset_bytes=trace_off if is_tr else 0,
                        **mkw,
                        **vkw,
                    )

    if local_rank == 0:
        _compile_all()
    dist.barrier(group)
    if local_rank != 0:
        _compile_all()
    dist.barrier(group)
    if rank == 0:
        print(f"[EP64-HEAD-OPT] Compiled/loaded {len(kerns)} kernels in {time.time()-t_c0:.2f}s", flush=True)

    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    torch.npu.synchronize()
    dist.barrier(group)
    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    urma_mgr = UrmaChannelManager(
        hccl_group_name=comm_name,
        buf_u8=buf_u8,
        rank_idx=rank,
        num_ranks=num_ranks,
        rank_hosts=rank_hosts,
        buffer_name="tl_ep64_head_opt_bench",
    )
    torch.npu.synchronize()
    dist.barrier(group)

    x_fp8, x_sf = make_npu_fp8((T, H), 42000 + rank)
    t_idx, t_w = make_ep64_topk(T, K, E, rank, args.routing, seed_offset=0)

    results = {
        "meta": {
            "num_ranks": num_ranks,
            "num_nodes": args.num_nodes,
            "local_world_size": args.local_world_size,
            "T": T,
            "cap": cap,
            "E": E,
            "E_local": e_loc,
            "H": H,
            "I": I,
            "K": K,
            "SH": SH,
            "routing": args.routing,
            "warmups": args.warmups,
            "tests": args.tests,
            "master_addr": args.master_addr,
        },
        "modes": {},
    }

    for mlabel, _ in mode_list:
        results["modes"][mlabel] = {}
        if rank == 0:
            print(f"\n=== [EP64 HEAD-OPT A/B | Mode={mlabel}] T={T} ({args.routing}, warmups={args.warmups}, tests={args.tests}) ===", flush=True)
            print(
                f"  {'Variant':<22s} | {'Max(us)':>8s} | {'dMax':>7s} | {'Mean(us)':>8s} | {'dMean':>7s} | "
                f"{'Spread':>6s} | {'MAD%':>6s} | {'VEC%':>6s} | {'meta':>5s} | {'fw_w':>5s} | {'cmp':>5s} | {'red':>5s} | Status",
                flush=True,
            )
            print("  " + "-" * 132, flush=True)

        y_ref_b0 = None
        b0_max = b0_mean = 0.0
        sys_freq_mhz = 1000.0

        for vname, _ in VARIANTS:
            kern, layout = kerns[(mlabel, vname, False)]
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

            y_first = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
            y_tmp = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
            cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

            def launch(k_obj, ws_obj, out_t):
                k_obj(
                    ws_obj, peer_offsets,
                    views["in_x"], views["in_x_sf"],
                    views["r_l1_x"], views["r_l1_sf"],
                    views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                    views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                    w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                    sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                    rms_w, out_t, cum, T, rank, CLAMP, EPS,
                    urma_mgr.device_channels_addr, urma_mgr.urma_rows,
                )

            launch(kern, ws_slice, y_first)
            torch.npu.synchronize()
            dist.barrier(group)
            urma_rows_sum = int(sum_all(float(urma_mgr.urma_rows.sum().item()), group))

            det_neq = 0
            for _ in range(3):
                y_tmp.fill_(float("nan"))
                launch(kern, ws_slice, y_tmp)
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
            if y_ref_b0 is None:
                y_ref_b0 = y_first[:T].clone()
                neq_b0 = 0
            else:
                neq_b0 = int(sum_all(float((y_first[:T].view(torch.int16) != y_ref_b0.view(torch.int16)).sum().item()), group))

            p = bench_kernel_timing(
                lambda: launch(kern, ws_slice, y_first),
                kernel_names="kernel",
                num_warmups=args.warmups,
                num_tests=args.tests,
                group=group,
            )
            p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
            if vname == "B0_E2_Base":
                b0_max, b0_mean = p_max, p_mean

            tr_agg = {}
            if not args.no_trace:
                kern_tr, _ = kerns[(mlabel, vname, True)]
                ws_tr = buf_u8[: trace_off + 4096]
                torch.npu.synchronize()
                dist.barrier(group)
                launch(kern_tr, ws_tr, y_tmp)
                launch(kern_tr, ws_tr, y_tmp)
                buf_u8[trace_off : trace_off + 4096].zero_()
                launch(kern_tr, ws_tr, y_tmp)
                torch.npu.synchronize()
                dist.barrier(group)
                tr_raw = buf_u8[trace_off : trace_off + 4096].view(torch.int64).reshape(32, 16).clone()
                if vname == "B0_E2_Base":
                    t0_v = tr_raw[:, 0].cpu().to(torch.int64)
                    t8_v = tr_raw[:, 8].cpu().to(torch.int64)
                    raw_cyc = float((t8_v[t8_v > 0].max() - t0_v[t0_v > 0].min()).item())
                    est_mhz = raw_cyc / max(p.dur_us, 1.0)
                    if 44.0 <= est_mhz <= 56.0:
                        sys_freq_mhz = 50.0
                    elif 880.0 <= est_mhz <= 1120.0:
                        sys_freq_mhz = 1000.0
                    else:
                        ft = torch.tensor([est_mhz], dtype=torch.float64, device="npu")
                        dist.broadcast(ft, src=0, group=group)
                        sys_freq_mhz = float(ft.item())
                st_loc = decode_trace_stages(tr_raw, sys_freq_mhz)
                for ks, vs in st_loc.items():
                    mx, mn, mi = gather_stats(vs, group, num_ranks)
                    tr_agg[ks] = {"max": round(mx, 2), "mean": round(mn, 2), "min": round(mi, 2)}

            entry = {
                "max_us": round(p_max, 2),
                "mean_us": round(p_mean, 2),
                "min_us": round(p_min, 2),
                "spread_us": round(p_max - p_min, 2),
                "r0_us": round(p.dur_us, 2),
                "r0_aic_mad": round(p.aic_mad * 100, 2),
                "r0_aiv_vec": round(p.aiv_vec * 100, 2),
                "det_neq": det_tot,
                "nan": nan_tot,
                "neq_vs_b0": neq_b0,
                "urma_rows": urma_rows_sum,
                "trace": tr_agg,
            }
            results["modes"][mlabel][vname] = entry

            if rank == 0:
                m_us = tr_agg.get("T_meta_us", {}).get("max", 0.0)
                fw_us = tr_agg.get("T_first_wave_wait_us", {}).get("max", 0.0)
                c_us = tr_agg.get("T_compute_main_us", {}).get("max", 0.0)
                r_us = tr_agg.get("T_final_reduce_us", {}).get("max", 0.0)
                print(
                    f"  {vname:<22s} | {p_max:8.2f} | {p_max-b0_max:+7.2f} | {p_mean:8.2f} | {p_mean-b0_mean:+7.2f} | "
                    f"{p_max-p_min:6.2f} | {p.aic_mad*100:5.2f}% | {p.aiv_vec*100:5.2f}% | "
                    f"{m_us:5.1f} | {fw_us:5.1f} | {c_us:5.1f} | {r_us:5.1f} | "
                    f"det={det_tot} nan={nan_tot} neq={neq_b0} wqe={urma_rows_sum}",
                    flush=True,
                )

    if rank == 0:
        jp, mp_out = write_outputs(results, Path(args.out_dir))
        print(f"\n[EP64-HEAD-OPT] Saved results -> {jp} | {mp_out}", flush=True)

    urma_mgr.destroy()
    dist.barrier(group)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="EP64 B0 vs B1 (ScalarDispPub) vs B3 (Coop48 Blk0..1) vs B3b (Coop48 Blk0) Head Optimization A/B")
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "8"))))
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "141.61.141.14"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29865")))
    p.add_argument("--init-file", type=str, default=os.environ.get("INIT_FILE", ""))
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--mode", choices=["both", "sglang", "rmsnorm"], default="both")
    p.add_argument("--routing", choices=["uniform", "skew"], default="uniform")
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--no-trace", action="store_true", default=False)
    p.add_argument("--precompile-only", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "ep64_head_opt_out"))
    args = p.parse_args()

    if args.precompile_only:
        # TileLang's device discovery tries to import torch_npu even when
        # PyTorch backend autoload is disabled. Block that optional runtime
        # import for this dedicated offline compiler process.
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
        sys.modules["torch_npu"] = None
        from tilelang_mega_moe_stage4 import Stage4WorkspaceLayout, build_mega_moe_stage4
        from tvm.target import Target
        num_ranks = args.num_nodes * args.local_world_size
        E, H, I, K, SH = 576, 7168, 3072, 8, 1
        cap = max(96, args.tokens)
        lay_du = Stage4WorkspaceLayout(num_ranks, E, SH, cap, K, H, I, dispatch_urma=True)
        trace_off = lay_du.num_aligned_bytes
        mode_list = get_mode_list(args.mode)
        trace_flags = (False, True) if not args.no_trace else (False,)
        t0 = time.time()
        with Target("ascend"):
            for mlabel, mkw in mode_list:
                for vname, vkw in VARIANTS:
                    for is_tr in trace_flags:
                        ts = time.time()
                        build_mega_moe_stage4(
                            num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                            num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                            low_latency=True, combine_urma=True, use_sentinel_combine=True,
                            dispatch_urma=True, dispatch_urma_experts=2,
                            early_shared_l2=False,
                            trace_offset_bytes=trace_off if is_tr else 0,
                            **mkw,
                            **vkw,
                        )
                        tag = f"{mlabel}/{vname}{'_tr' if is_tr else ''}"
                        print(f"[PRECOMPILE] {tag:<36s} OK in {time.time()-ts:5.2f}s", flush=True)
        print(f"[PRECOMPILE] All kernels cached in {time.time()-t0:.2f}s -> {os.environ.get('TILELANG_CACHE_DIR')}", flush=True)
        return

    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
