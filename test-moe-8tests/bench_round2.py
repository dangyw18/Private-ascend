"""Round-2 8-Way Single-Factor A/B Benchmark on B09 EP64 (T=96 Uniform) on top of 5eb3277:
  V0_Cur_5eb3277      : Committed V4 baseline (~206.87us)
  M1_MetaSendFirst    : Metadata: all-16-warp scan + UB topk_weights cache (zero GM reads in send wave)
  M2_MetaEarlyPull    : Metadata+Disp: core 0/1 publish kMetadataPrefixesReady before outgoing fast_src_metadata
  D1_HybridUrmaDisp   : Dispatch: Hybrid UBMEM (intra-node/fallback) + non-blocking URMA WRITE pre-push (Block 0/1)
  D2_DispOooFirstWave : Dispatch: Out-of-order ready-first Block 0/1 pull (eliminates HoL blocking)
  C1_UrmaEagerFlush   : Combine URMA: kPushRowsPerCall=8 + eager per-block jetty.submit(false)
  F1_Aiv1EarlyPreRed  : Final Reduce: extend lock-free FP32 Pre-Reduce to AIV1 after epilogue_done
  S1_Lookahead1_OnV4  : Scheduler: G1 lookahead 2 -> 1 on top of V4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from bench_ep64_stage4 import bench_kernel_timing, gather_stats, init_dist, make_ep64_topk, sum_all
from stage4_ep64_proxy_bench import make_npu_fp4, make_npu_fp8
from test_stage4_glm_sglang_parity import verify_sampled_reference
import tilelang_mega_moe_stage4 as opt_mod


ALL_VARIANTS = [
    ("V0_Cur_5eb3277", dict()),
    ("M1_MetaSendFirst", dict(r2_meta_send_opt=True)),
    ("M2_MetaEarlyPull", dict(r2_meta_early_pull=True)),
    ("D1_HybridUrmaDisp", dict(r2_hybrid_urma_disp=True)),
    ("D2_DispOooFirstWave", dict(r2_disp_ooo=True)),
    ("C1_UrmaEagerFlush", dict(r2_urma_eager=True)),
    ("F1_Aiv1EarlyPreRed", dict(r2_aiv1_prered=True)),
    ("S1_Lookahead1_OnV4", dict(r2_lookahead=1)),
    (
        "K1_Combo_SafeAll",
        dict(
            r2_meta_send_opt=True,
            r2_meta_early_pull=True,
            r2_disp_ooo=True,
            r2_urma_eager=True,
            r2_aiv1_prered=True,
        ),
    ),
    (
        "K2_Combo_FullUrmaLA1",
        dict(
            r2_meta_send_opt=True,
            r2_meta_early_pull=True,
            r2_hybrid_urma_disp=True,
            r2_urma_eager=True,
            r2_aiv1_prered=True,
            r2_lookahead=1,
        ),
    ),
]


def worker(local_rank: int, args):
    torch.npu.set_device(local_rank)
    os.environ["RANK"] = str(args.node_rank)
    os.environ["WORLD_SIZE"] = str(args.num_nodes)
    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    rank, num_ranks, group = init_dist(local_rank, args.local_world_size, seed=42)

    _w = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_w, group=group)
    torch.npu.synchronize()

    H, I, K, SH, E, T = 7168, 3072, 8, 1, 576, 96
    e_loc = E // num_ranks
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6

    if rank == 0:
        opt_mod.ensure_urma_lib()
    dist.barrier(group)
    if rank != 0:
        opt_mod.ensure_urma_lib()

    import deep_gemm

    w1_raw = make_npu_fp4((e_loc, 2 * I, H), 30000 + rank)
    w2_raw = make_npu_fp4((e_loc, H, I), 31000 + rank)
    w1_t, w2_t = opt_mod.transform_weights_stage4(w1_raw, w2_raw)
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
    sh1_t, sh2_t = opt_mod.transform_weights_stage4(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    sel_names = set(args.variants.split(",")) if args.variants else None
    variants = [v for v in ALL_VARIANTS if sel_names is None or v[0] in sel_names]

    def compile_all():
        built = {}
        for name, vkw in variants:
            built[name] = opt_mod.build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E,
                num_shared_experts=SH,
                num_max_tokens_per_rank=96,
                num_topk=K,
                hidden=H,
                intermediate_hidden=I,
                has_rms_norm=True,
                low_latency=True,
                combine_urma=True,
                use_sentinel_combine=True,
                opt_meta=True,
                opt_disp=True,
                opt_aiv0_prereduce=True,
                **vkw,
            )
        return built

    t_c0 = time.time()
    kernels = compile_all()
    dist.barrier(group)
    if rank == 0:
        print(
            f"[EP64-Round2] Loaded {len(variants)} cached variants across {args.num_nodes} nodes in {time.time()-t_c0:.2f}s",
            flush=True,
        )

    max_ws_bytes = max(kernels[name][1].num_aligned_bytes for name, _ in variants)
    ac_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(num_ranks, E, 96, K, H, I, "fp8xfp4", "swiglu", SH)[0]
    req_bytes = max(ac_bytes, max_ws_bytes + 4096)

    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    torch.npu.synchronize()
    dist.barrier(group)

    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    urma_mgr = opt_mod.UrmaChannelManager(
        hccl_group_name=comm_name,
        buf_u8=buf_u8,
        rank_idx=rank,
        num_ranks=num_ranks,
        rank_hosts=rank_hosts,
        buffer_name="tl_ep64_round2",
    )
    torch.npu.synchronize()
    dist.barrier(group)

    x96, x96_sf = make_npu_fp8((T, H), 42000 + rank)
    idx96, w96 = make_ep64_topk(T, K, E, rank, args.mode, seed_offset=0 if args.mode == "uniform" else 1)

    def run_one(kern_pair, det_runs: int = 2):
        kern, layout = kern_pair
        ws_slice = buf_u8[: layout.num_aligned_bytes]
        torch.npu.synchronize()
        dist.barrier(group)
        layout.init_workspace(ws_slice, use_sentinel=True)
        torch.npu.synchronize()
        dist.barrier(group)
        views = layout.slice_views(ws_slice)
        views["in_x"][:T].copy_(x96)
        views["in_x_sf"][:T].copy_(x96_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(idx96)
        views["topk_weights"][:T].copy_(w96)
        torch.npu.synchronize()
        dist.barrier(group)

        y0 = torch.full((96, H), float("nan"), dtype=torch.bfloat16, device="npu")
        yt = torch.full((96, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch(out_t):
            kern(
                ws_slice,
                peer_offsets,
                views["in_x"],
                views["in_x_sf"],
                views["r_l1_x"],
                views["r_l1_sf"],
                views["r_l2_x"],
                views["r_l2_sf"],
                views["r_out"],
                views["sh_l2_x"],
                views["sh_l2_sf"],
                views["sh_out"],
                w1_t[0],
                w1_t[1],
                w2_t[0],
                w2_t[1],
                sh1_t[0],
                sh1_t[1],
                sh2_t[0],
                sh2_t[1],
                rms_w,
                out_t,
                cum,
                T,
                rank,
                CLAMP,
                EPS,
                urma_mgr.device_channels_addr,
                urma_mgr.urma_rows,
            )

        launch(y0)
        torch.npu.synchronize()
        dist.barrier(group)
        det_neq = 0
        for _ in range(det_runs):
            yt.fill_(float("nan"))
            launch(yt)
            torch.npu.synchronize()
            dist.barrier(group)
            det_neq += int((y0[:T].view(torch.int16) != yt[:T].view(torch.int16)).sum().item())
        det_tot = int(sum_all(float(det_neq), group))
        nan_tot = int(
            sum_all(float((torch.isnan(y0[:T].float()).sum() + torch.isinf(y0[:T].float()).sum()).item()), group)
        )

        if args.timing_backend == "event":
            from types import SimpleNamespace
            for _ in range(max(args.warmups, 1)):
                launch(y0)
            torch.npu.synchronize()
            dist.barrier(group)
            samples_us = []
            for _ in range(max(args.tests, 1)):
                s_ev = torch.npu.Event(enable_timing=True)
                e_ev = torch.npu.Event(enable_timing=True)
                dist.barrier(group)
                s_ev.record()
                launch(y0)
                e_ev.record()
                torch.npu.synchronize()
                samples_us.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
            samples_us.sort()
            p = SimpleNamespace(dur_us=samples_us[len(samples_us) // 2], aic_mad=0.0, aiv_vec=0.0)
        else:
            p = bench_kernel_timing(
                lambda: launch(y0),
                kernel_names="kernel",
                num_warmups=args.warmups,
                num_tests=args.tests,
                group=group,
            )
        p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
        prof = {
            "max_us": round(p_max, 2),
            "mean_us": round(p_mean, 2),
            "min_us": round(p_min, 2),
            "spread_us": round(p_max - p_min, 2),
            "r0_us": round(p.dur_us, 2),
            "r0_aic_mad": round(p.aic_mad * 100, 2),
            "r0_aiv_vec": round(p.aiv_vec * 100, 2),
        }
        return y0[:T].clone(), det_tot, nan_tot, prof

    results = {}
    y_base = None
    base_prof = None
    best_name = None
    best_y = None
    best_max = 1e9

    for name, _ in variants:
        y_out, det_tot, nan_tot, prof = run_one(kernels[name], det_runs=2)
        if y_base is None:
            y_base = y_out
            base_prof = prof
            neq_base = 0
        else:
            neq_base = int(sum_all(float((y_out.view(torch.int16) != y_base.view(torch.int16)).sum().item()), group))
        if prof["max_us"] < best_max:
            best_max = prof["max_us"]
            best_name = name
            best_y = y_out
        results[name] = {**prof, "det": det_tot, "nan": nan_tot, "neq_base": neq_base}
        if rank == 0:
            d_max = prof["max_us"] - base_prof["max_us"]
            d_mean = prof["mean_us"] - base_prof["mean_us"]
            print(
                f"  [DONE] {name:<22} | max={prof['max_us']:7.2f} ({d_max:+6.2f}) | mean={prof['mean_us']:7.2f} ({d_mean:+6.2f}) | min={prof['min_us']:7.2f} | spr={prof['spread_us']:5.2f} | det={det_tot} neq={neq_base}",
                flush=True,
            )

    cos_best, rel_best, _ = verify_sampled_reference(
        rank,
        num_ranks,
        group,
        x96,
        x96_sf,
        idx96,
        w96,
        w1_raw,
        w2_raw,
        sh1_raw,
        sh2_raw,
        rms_w,
        EPS,
        CLAMP,
        best_y,
        has_rms_norm=True,
        soft_clamp=False,
        shared_routed_post_scale=None,
        sample_tokens=16,
    )

    if rank == 0:
        lines = [
            f"=== [ROUND-2 {len(variants)}-WAY A/B ON 5eb3277] EP64 T=96 ({args.mode}, warmups={args.warmups}, tests={args.tests}) ===",
            f"  Variant                | Max(us) | dMax    | Mean(us)| dMean   | Min(us) | Spread | R0 MAD | R0 VEC | Det / Neq",
            f"  -----------------------+---------+---------+---------+---------+---------+--------+--------+--------+-----------------",
        ]
        for name, _ in variants:
            r = results[name]
            d_max = r["max_us"] - base_prof["max_us"]
            d_mean = r["mean_us"] - base_prof["mean_us"]
            lines.append(
                f"  {name:<22} | {r['max_us']:7.2f} | {d_max:+7.2f} | {r['mean_us']:7.2f} | {d_mean:+7.2f} | {r['min_us']:7.2f} | {r['spread_us']:6.2f} | {r['r0_aic_mad']:5.2f}% | {r['r0_aiv_vec']:5.2f}% | det={r['det']} nan={r['nan']} neq={r['neq_base']}"
            )
        lines.append(
            f"  Best Variant: {best_name} ({best_max:.2f} us) | FP32 Check: cos={cos_best:.6f} rel_l2={rel_best:.4e}"
        )
        summary_txt = "\n".join(lines) + "\n"
        print("\n" + summary_txt, flush=True)
        out_dir = Path(args.out_dir)
        (out_dir / "summary.txt").write_text(summary_txt, encoding="utf-8")
        (out_dir / "results.json").write_text(
            json.dumps(
                {
                    "variants": results,
                    "best": {"variant": best_name, "max_us": best_max, "cos": round(cos_best, 6), "rel_l2": rel_best},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"[EP64-Round2] Saved summary -> {out_dir / 'summary.txt'}", flush=True)

    urma_mgr.destroy()
    dist.barrier(group)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", "0")))
    p.add_argument("--num-nodes", type=int, default=8)
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "172.27.9.101"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29885")))
    p.add_argument("--mode", type=str, default="uniform", choices=["uniform", "skew"])
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--variants", type=str, default="")
    p.add_argument("--timing-backend", type=str, default="msprof", choices=["msprof", "event"])
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "out"))
    args = p.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Pre-compile all variants BEFORE mp.spawn / HCCL init so no NPU barrier sits idle during ~100s CPU compile
    num_ranks = args.num_nodes * args.local_world_size
    sel_names = set(args.variants.split(",")) if args.variants else None
    variants = [v for v in ALL_VARIANTS if sel_names is None or v[0] in sel_names]
    t_pre = time.time()
    opt_mod.ensure_urma_lib()
    for name, vkw in variants:
        opt_mod.build_mega_moe_stage4(
            num_ranks=num_ranks,
            num_experts=576,
            num_shared_experts=1,
            num_max_tokens_per_rank=96,
            num_topk=8,
            hidden=7168,
            intermediate_hidden=3072,
            has_rms_norm=True,
            low_latency=True,
            combine_urma=True,
            use_sentinel_combine=True,
            opt_meta=True,
            opt_disp=True,
            opt_aiv0_prereduce=True,
            **vkw,
        )
    print(
        f"[EP64-Round2] Node {args.node_rank}: pre-compiled {len(variants)} variants in {time.time()-t_pre:.2f}s (before HCCL init)",
        flush=True,
    )
    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
